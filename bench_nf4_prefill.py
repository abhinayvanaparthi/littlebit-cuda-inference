"""
bench_nf4_prefill.py - tensor-core prefill (cuda_nf4_prefill.cu) vs the CUDA-core NF4 prefill (Upgrade B).

All paths run the same static-cache chunked prefill (NF4Decoder, 512-token chunks); only the NF4 linears differ
(set_prefill_tc): "old" = CUDA-core kernel, "fp16" = TC with x', W' rounded to fp16, "split3" = TC with hi + lo
fp16 pairs (~fp32 inputs). The first --paths entry is the reference. lm_head: plain FP16 CPU head for the parity
parts (every logit exact FP16), the default two-stage head for timing.
  1. Prompts: 3 eval chat prompts + held-out text cut to --lens tokens. Per prompt and path: prefill time, last-position
     logits max |diff| vs the reference, greedy next token equal, and a --cont-step greedy continuation (identical?).
  2. Held-out 32 x 512 through prefill_hidden with each path; fp32 lm_head on the GPU afterwards: KL(ref || path)
     at T=1 / 0.7, top-1 agreement, perplexity, max |logit diff|.
Run:  .\\run_with_msvc.bat bench_nf4_prefill.py [--paths old,split3,fp16] [--kv q8|fp16] [--cache-len 2176]
"""
import argparse
import json
import sys
import time

import torch

from bench_fp16_vs_nf4 import logits_fp32
from bench_nf4_graph import QUESTIONS, Tee
from bench_nf4_kv import compare_hidden, fmt, summarize
from calib_dataset import load_calibration
from cuda_nf4_hadamard_ops import PREFILL_TC, set_prefill_tc
from run_qwen3_int2 import CPUHeadWrapper
from run_qwen3_nf4 import NF4Decoder, load_nf4_model


def use_path(path):
    if path == "old":
        set_prefill_tc(enabled=False)
    else:
        set_prefill_tc(enabled=True, precision=path)


@torch.no_grad()
def run_prompt(dec, ids, cont):
    lg = dec.prefill(ids).clone()
    toks, t = [], int(lg.argmax())
    for _ in range(cont):
        toks.append(t)
        t = int(dec.step(t).argmax())
    return lg.float().cpu(), toks


@torch.no_grad()
def time_prefill(dec, ids, reps):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dec.prefill(ids)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="old,split3,fp16")
    ap.add_argument("--kv", default="q8", choices=["q8", "fp16"])
    ap.add_argument("--cache-len", type=int, default=2176)
    ap.add_argument("--lens", default="16,32,512,1536,2000")
    ap.add_argument("--cont", type=int, default=64)
    ap.add_argument("--skip-heldout", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    paths = args.paths.split(",")
    ref = paths[0]
    base = f"logs/bench_nf4_prefill{args.tag}"
    sys.stdout = Tee(base + ".log")
    torch.backends.cuda.matmul.allow_tf32 = False
    default_tc = dict(PREFILL_TC)
    res = {"args": vars(args), "prefill_tc_default": default_tc}
    model, tok = load_nf4_model("./qwen3-8b-nf4-hadamard")
    two = model.lm_head
    fp16_head = CPUHeadWrapper(two.weight.data)
    data = load_calibration(tok, verbose=False)
    ids, domains = data["heldout"], data["heldout_domains"]
    long_text = ids[:4].reshape(1, -1)
    prompts = [("chat%d" % (i + 1), tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                                                 add_generation_prompt=True, enable_thinking=False),
                                         return_tensors="pt").input_ids) for i, q in enumerate(QUESTIONS)]
    prompts += [("text%d" % n, long_text[:, :n]) for n in [int(v) for v in args.lens.split(",") if v]]

    # ---- 1. prompts ----
    dec = NF4Decoder(model, args.cache_len, mode="graph", kv_dtype=args.kv)
    for p in paths:                                               # warm-up (cuBLAS handle, allocator)
        use_path(p)
        dec.prefill(prompts[0][1])
    rows = []
    for name, p in prompts:
        out = {}
        for path in paths:
            use_path(path)
            model.lm_head = fp16_head
            out[path] = run_prompt(dec, p, args.cont)
            model.lm_head = two
            out[path + "_ms"] = time_prefill(dec, p, 2 if p.shape[1] >= 512 else 4)
        lr, tr = out[ref]
        top2 = torch.topk(lr[0], 2).values
        r = {"prompt": name, "tokens": int(p.shape[1]), "top1_margin_ref": (top2[0] - top2[1]).item()}
        line = f"[1] {name:9s} {r['tokens']:5d} tok (margin {r['top1_margin_ref']:5.2f}) |"
        for path in paths:
            ms = out[path + "_ms"]
            r[path] = {"ms": round(ms, 1), "tok_s": round(p.shape[1] / ms * 1e3, 1)}
            line += f" {path} {ms:7.1f} ms ({r[path]['tok_s']:6.1f} tok/s"
            if path != ref:
                lg, tk = out[path]
                div = next((i for i, (a, b) in enumerate(zip(tr, tk)) if a != b), None)
                r[path].update({"speedup": round(out[ref + "_ms"] / ms, 2), "logit_max_abs_diff": (lr - lg).abs().max().item(),
                                "next_token_equal": int(lr.argmax()) == int(lg.argmax()),
                                "continuation_identical_steps": div if div is not None else args.cont})
                line += (f", x{r[path]['speedup']:.2f}, max|dlogit| {r[path]['logit_max_abs_diff']:.4f}, next "
                         f"{'=' if r[path]['next_token_equal'] else '!='}, cont {r[path]['continuation_identical_steps']}"
                         f"/{args.cont}")
            line += ") |"
        rows.append(r)
        print(line)
    res["prompts"] = rows
    dec.free()
    del dec

    # ---- 2. held-out ----
    if not args.skip_heldout:
        t0 = time.perf_counter()
        hs = {}
        dec = NF4Decoder(model, ids.shape[1], mode="static", kv_dtype=args.kv)
        for path in paths:
            use_path(path)
            hs[path] = torch.cat([dec.prefill_hidden(ids[j:j + 1])[0].cpu() for j in range(ids.shape[0])])
        dec.free()
        del dec
        print(f"[2] held-out {tuple(ids.shape)} hidden states, {len(paths)} paths ({time.perf_counter() - t0:.0f}s)")
        w16 = two.weight.data
        del model, two, fp16_head
        torch.cuda.empty_cache()
        w16 = w16.cuda()
        tg = torch.cat([torch.cat([ids[j, 1:], torch.tensor([-100])]) for j in range(ids.shape[0])])
        valid = tg != -100
        dv = [d for d in domains for _ in range(ids.shape[1] - 1)]
        res["heldout"] = {}
        for path in paths[1:]:
            r = compare_hidden(hs[ref], hs[path], w16, tg.clamp_min(0))
            r = {k: v[valid] for k, v in r.items()}
            mx = 0.0
            for i in range(0, hs[ref].shape[0], 256):
                mx = max(mx, (logits_fp32(hs[ref][i:i + 256].cuda(), w16) -
                              logits_fp32(hs[path][i:i + 256].cuda(), w16)).abs().max().item())
            res["heldout"][path] = {"overall": summarize(r), "logit_max_abs_diff": mx}
            print(f"[2] {ref} vs {path}: {fmt(res['heldout'][path]['overall'])} | max|dlogit| {mx:.4f}")
            for d in sorted(set(domains)):
                res["heldout"][path][d] = summarize(r, torch.tensor([x == d for x in dv]))
                print(f"    {d:6s}: {fmt(res['heldout'][path][d])}")
    set_prefill_tc(**default_tc)
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"[done] -> {base}.json")


if __name__ == "__main__":
    main()
