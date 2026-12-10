"""
bench_verify.py - M7 Phase A gates: the batched verify engine (NF4Decoder.verify + TwoStageCPUHead.forward_batch).

  [exact]   at each context (pinned KV, default 512 / 4,096 / 15,000 prompt tokens): 8 tokens (5 greedy, then 3 random)
            are fed one at a time with step() (the reference: hidden state, certified logits, argmax), then the cache
            is rewound and the same tokens go through one verify(M) for M = 4 and 8: hidden rows, logits rows
            (forward_batch, logits=True) and the tokens-only greedy path must all be bit-identical (max |diff| 0, KL 0).
  [latency] per context: GPU ms of one M = 1 decode replay and of one verify replay (M = 4, 8; first copies already
            queued, as in the pipeline), the CPU head ms (forward vs forward_batch, greedy), and the Exp 1 cost model
            (GPU verify = decode x (1 + 5 % per extra row) + 24 ms head) against the measured cost.
  VRAM: torch peak reserved; run under the GPU watcher for the nvidia-smi / WDDM spill numbers.
Run:  .\\run_with_msvc.bat bench_verify.py [--ctx 512 4096 15000] [--m 4 8]
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

from run_qwen3_nf4 import build_decoder, load_nf4_model


def prompt_ids(tok, n):
    text = open("PROJECT_HANDOFF.md", encoding="utf-8").read()
    ids = tok(text, return_tensors="pt").input_ids
    while ids.shape[1] < n:
        ids = torch.cat([ids, ids], dim=1)
    return ids[:, :n]


def kl(p_logits, q_logits):
    lp = F.log_softmax(p_logits.double(), -1)
    lq = F.log_softmax(q_logits.double(), -1)
    return float((lp.exp() * (lp - lq)).sum())


def gpu_ms(fn, n=5):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def cpu_ms(fn, n=6):
    fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[512, 4096, 15000])
    ap.add_argument("--m", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--out", default="logs/bench_verify.json")
    ap.add_argument("--mark-file", default="", help="touched once the engine is built (GPU watcher baseline)")
    args = ap.parse_args()
    torch.manual_seed(0)
    model, tok = load_nf4_model(verbose=False)
    head = model.lm_head
    head.set_sampling(temperature=0)
    dec = build_decoder(model, max_cache_len=args.max_ctx, verify_m=tuple(args.m))
    print(f"[verify] graphs M = {dec.verify_sizes}, capture "
          f"{', '.join(f'{m}: {dec._verify[m]['capture_s']:.1f}s' for m in dec.verify_sizes)}; "
          f"VRAM allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB, reserved "
          f"{torch.cuda.memory_reserved() / 2**20:.0f} MiB")
    head._batch_buffers(max(args.m))                  # pinned batch buffers before the watcher's shared baseline
    if args.mark_file:
        open(args.mark_file, "w").close()
    ids_all = prompt_ids(tok, max(args.ctx))
    res = {"ctx": {}, "m": args.m}
    ok = True
    v = head.weight.shape[0]
    for ctx in args.ctx:
        ids = ids_all[:, :ctx]
        torch.cuda.reset_peak_memory_stats()
        logits = dec.prefill(ids)
        p = dec.seq_len
        t0 = int(torch.argmax(logits[0]))
        # reference: 8 sequential steps (5 greedy continuations, then 3 random tokens)
        g = torch.Generator().manual_seed(ctx)
        toks, ref_h, ref_l = [t0], [], []
        for i in range(8):
            lo = dec.step(toks[i])
            ref_h.append(dec.out[0, 0].clone())
            ref_l.append(lo[0].float().cpu())
            toks.append(int(torch.argmax(lo[0])) if i < 4 else int(torch.randint(0, v, (1,), generator=g)))
        dec.drop_speculation()
        r = {}
        for M in args.m:
            dec.rewind(p)
            assert dec.can_verify(M), (ctx, M)
            hid = dec.verify(toks[:M])
            hcmp = hid.clone()
            lb = head.forward_batch(hid, logits=True).float().cpu()
            tk = head.forward_batch(hid, logits=False)
            dec.commit(M)
            dh = max(float((hcmp[i] - ref_h[i]).abs().max()) for i in range(M))
            n_h = sum(int((hcmp[i] != ref_h[i]).sum()) for i in range(M))
            dl = max(float((lb[i] - ref_l[i]).abs().max()) for i in range(M))
            kls = max(kl(ref_l[i], lb[i]) for i in range(M))
            am = [int(torch.argmax(ref_l[i])) for i in range(M)]
            arg_ok = [int(torch.argmax(lb[i])) for i in range(M)] == am and tk == am
            good = n_h == 0 and dl == 0 and arg_ok
            ok &= good
            r[M] = {"hidden_max_diff": dh, "hidden_diff_elems": n_h, "logits_max_diff": dl, "kl_max": kls,
                    "argmax_equal": arg_ok, "pass": good}
            print(f"[exact] ctx {ctx:5d} M={M}: hidden max|diff| {dh:.3g} ({n_h} elems), logits max|diff| {dl:.3g}, "
                  f"KL max {kls:.3g}, argmax + tokens-only equal {arg_ok} -> {'PASS' if good else 'FAIL'}")
        # latency
        lat = {}
        dec.rewind(p)

        def one_step():
            dec._launch(p, toks[0])

        def prep_step():
            dec.rewind(p)
            if dec.offload:
                dec._prefetch_next(p)
            torch.cuda.synchronize()

        ts = []
        for _ in range(5):
            prep_step()
            ts.append(gpu_ms(one_step, 1))
        ts.sort()
        lat[1] = {"gpu_ms": ts[2], "head_ms": cpu_ms(lambda: head(dec.out))}
        for M in args.m:
            ts = []
            for _ in range(5):
                dec.rewind(p)
                if dec.offload:
                    dec._prefetch(p, dec._plan(p + M))
                torch.cuda.synchronize()
                ts.append(gpu_ms(lambda: dec.verify(toks[:M]), 1))
                dec.commit(1)
            ts.sort()
            hid = dec._verify[M]["gout"][0]
            lat[M] = {"gpu_ms": ts[2], "head_ms": cpu_ms(lambda: head.forward_batch(hid, logits=False))}
        base = lat[1]["gpu_ms"]
        for M in sorted(lat):
            L = lat[M]
            L["total_ms"] = L["gpu_ms"] + L["head_ms"]
            L["model_ms"] = base * (1 + 0.05 * (M - 1)) + (24.0 if M > 1 else lat[1]["head_ms"])
            print(f"[latency] ctx {ctx:5d} M={M}: GPU {L['gpu_ms']:6.2f} ms ({L['gpu_ms'] / base:4.2f}x M=1) | CPU head "
                  f"{L['head_ms']:6.2f} ms | total {L['total_ms']:6.2f} ms | Exp 1 model {L['model_ms']:6.2f} ms | "
                  f"per token if all accepted {L['total_ms'] / M:6.2f} ms")
        dec.rewind(p)
        peak = torch.cuda.max_memory_reserved() / 2**20
        print(f"[vram] ctx {ctx}: torch peak reserved {peak:.0f} MiB")
        res["ctx"][ctx] = {"exact": r, "latency": lat, "torch_peak_reserved_mib": peak}
    os.makedirs("logs", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
