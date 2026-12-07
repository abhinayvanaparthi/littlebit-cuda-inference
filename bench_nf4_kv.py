"""
bench_nf4_kv.py - INT8 (Q8) static KV cache vs the FP16 cache (Upgrade A).

--phase parity (default)
  1. Greedy, 3 eval prompts x --steps (EOS ignored), graph decoders at --cache-len: FP16 KV vs Q8 KV.
     Free-running: identical prefix length / first divergence per prompt. Teacher-forced: the Q8 decoder is
     forced on the FP16 tokens; argmax mismatches, plus the final hidden state at every step for KL.
  2. Held-out 32 x 512 (calib_dataset held-out split) through the static-cache prefill of each format.
  3. Long context: the held-out passages concatenated per domain into --long-len-token sequences, so positions
     up to --long-len attend to a long quantized cache.
  4. The model is freed, the FP16 lm_head goes to the GPU and every position's logits are computed in fp32
     (TF32 off) from the saved hidden states: KL(fp16-KV || q8-KV) at T=1 and T=0.7, top-1 agreement,
     perplexity of both, per domain.
--phase speed
  For each --configs entry (kv:len, ascending): graph capture, short-context decode, and a near-full-cache run
  (prefill len-80 tokens, then 64 decode steps); torch peaks and the Windows per-process GPU counters, sampled
  by a background thread during the config (Shared Usage growth above the post-load level = WDDM spill).

Run:  .\\run_with_msvc.bat bench_nf4_kv.py [--phase parity|speed] [--configs fp16:1024,q8:1024,q8:2048,q8:3072,q8:4096]
"""
import argparse
import json
import math
import os
import statistics
import sys
import threading
import time

import torch

from bench_fp16_vs_nf4 import logits_fp32
from bench_nf4_graph import QUESTIONS, Tee, gpu_counters, time_graph_forward, torch_mem
from calib_dataset import load_calibration
from run_qwen3_nf4 import NF4Decoder, load_nf4_model


class CounterSampler:
    """Background thread polling gpu_counters(); tracks max dedicated / shared per label."""

    def __init__(self):
        self.label, self.maxes, self.stop_ = None, {}, False
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self.stop_:
            label = self.label
            if label is None:                  # paused: no PowerShell process during decode timing
                time.sleep(0.1)
                continue
            c = gpu_counters()
            if label == self.label and "dedicated_mib" in c:
                m = self.maxes.setdefault(label, {"max_dedicated_mib": 0.0, "max_shared_mib": 0.0, "samples": 0})
                m["max_dedicated_mib"] = max(m["max_dedicated_mib"], c["dedicated_mib"])
                m["max_shared_mib"] = max(m["max_shared_mib"], c["shared_mib"])
                m["samples"] += 1
            time.sleep(0.3)

    def section(self, label):
        self.label = label
        time.sleep(2.5)                    # let at least one sample land in the previous / new label

    def close(self):
        self.stop_ = True


def chat_prompts(tok):
    return [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False), return_tensors="pt").input_ids for q in QUESTIONS]


@torch.no_grad()
def greedy(dec, ids, steps, forced=None):
    """Greedy decode (or teacher-forced on `forced`); returns tokens, the final hidden state of each step and the
    top-1 minus top-2 logit margin of each step."""
    lg = dec.prefill(ids)
    toks, hs, margins = [], [], []
    for s in range(steps):
        top2 = torch.topk(lg.float().flatten(), 2)
        t = int(top2.indices[0])
        toks.append(t)
        margins.append((top2.values[0] - top2.values[1]).item())
        lg = dec.step(forced[s] if forced is not None else t)
        hs.append(dec.out.view(1, -1).cpu().clone())
    return toks, torch.cat(hs), margins


def kl_stats(lp, lq, temps=(1.0, 0.7)):
    """lp, lq [N, V] fp32 logits (p = reference). Returns per-position KL(p||q) at each T, top-1 agreement."""
    out = {}
    for T in temps:
        a = torch.log_softmax(lp / T, -1)
        b = torch.log_softmax(lq / T, -1)
        out[T] = (a.exp() * (a - b)).sum(-1).clamp_min_(0)
    out["agree"] = lp.argmax(-1) == lq.argmax(-1)
    return out


@torch.no_grad()
def compare_hidden(h_ref, h_q8, w16, targets=None, chunk=128):
    """Per-position stats between two [N, D] hidden-state sets through the fp32 lm_head."""
    kl1, kl7, agree, nll_r, nll_q = [], [], [], [], []
    for i in range(0, h_ref.shape[0], chunk):
        lp = logits_fp32(h_ref[i:i + chunk].cuda(), w16)
        lq = logits_fp32(h_q8[i:i + chunk].cuda(), w16)
        st = kl_stats(lp, lq)
        kl1.append(st[1.0].cpu()), kl7.append(st[0.7].cpu()), agree.append(st["agree"].cpu())
        if targets is not None:
            tg = targets[i:i + chunk].cuda()
            nll_r.append(torch.nn.functional.cross_entropy(lp, tg, reduction="none").cpu())
            nll_q.append(torch.nn.functional.cross_entropy(lq, tg, reduction="none").cpu())
        del lp, lq
    r = {"kl1": torch.cat(kl1), "kl07": torch.cat(kl7), "agree": torch.cat(agree)}
    if targets is not None:
        r["nll_ref"], r["nll_q8"] = torch.cat(nll_r), torch.cat(nll_q)
    return r


def summarize(r, idx=None):
    sel = (lambda t: t[idx]) if idx is not None else (lambda t: t)
    kl1, kl7, ag = sel(r["kl1"]).double(), sel(r["kl07"]).double(), sel(r["agree"])
    out = {"positions": int(kl1.numel()), "kl_T1_mean": kl1.mean().item(), "kl_T1_p99": kl1.quantile(0.99).item(),
           "kl_T1_max": kl1.max().item(), "kl_T07_mean": kl7.mean().item(),
           "top1_agree_pct": 100.0 * ag.float().mean().item()}
    if "nll_ref" in r:
        pr, pq = math.exp(sel(r["nll_ref"]).double().mean().item()), math.exp(sel(r["nll_q8"]).double().mean().item())
        out.update({"ppl_ref": pr, "ppl_test": pq, "ppl_delta_pct": 100.0 * (pq / pr - 1)})
    return out


def fmt(d):
    s = (f"{d['positions']:6d} pos | KL T=1 mean {d['kl_T1_mean']:.2e} p99 {d['kl_T1_p99']:.2e} max {d['kl_T1_max']:.2e}"
         f" | KL T=0.7 mean {d['kl_T07_mean']:.2e} | top-1 agree {d['top1_agree_pct']:.2f}%")
    if "ppl_ref" in d:
        s += f" | PPL {d['ppl_ref']:.4f} -> {d['ppl_test']:.4f} ({d['ppl_delta_pct']:+.3f}%)"
    return s


def phase_parity(args, res):
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = load_nf4_model("./qwen3-8b-nf4-hadamard")
    prompts = chat_prompts(tok)
    data = load_calibration(tok, verbose=False)
    ids, domains = data["heldout"], data["heldout_domains"]
    if args.limit:                                # smoke runs: every n-th passage
        keep = list(range(0, ids.shape[0], ids.shape[0] // args.limit))[:args.limit]
        ids, domains = ids[keep], [domains[j] for j in keep]
    saved = {}

    # ---- 1. greedy ----
    t0 = time.perf_counter()
    gr = {}
    for kv in ("fp16", "q8"):
        dec = NF4Decoder(model, args.cache_len, mode="graph", kv_dtype=kv)
        gr[kv] = [greedy(dec, p, args.steps) for p in prompts]
        if kv == "q8":
            forced = [greedy(dec, p, args.steps, forced=ref[0]) for p, ref in zip(prompts, gr["fp16"])]
        dec.free()
        del dec
    free = []
    for i, ((ta, _, ma), (tb, _, mb)) in enumerate(zip(gr["fp16"], gr["q8"])):
        div = next((s for s, (a, b) in enumerate(zip(ta, tb)) if a != b), None)
        free.append({"prompt": i + 1, "identical_prefix": div if div is not None else len(ta), "first_divergence": div,
                     "fp16_margin_at_divergence": ma[div] if div is not None else None,
                     "fp16_min_margin": min(ma),
                     "tokens_equal_at_same_step": sum(a == b for a, b in zip(ta, tb))})
    tf_mism = [sum(a != b for a, b in zip(f[0], ref[0])) for f, ref in zip(forced, gr["fp16"])]
    res["greedy_free_running"] = free
    res["greedy_teacher_forced_argmax_mismatches"] = {"per_prompt": tf_mism, "total": sum(tf_mism),
                                                      "steps": args.steps * len(prompts)}
    print(f"[1] greedy {len(prompts)} x {args.steps} at cache {args.cache_len} ({time.perf_counter() - t0:.0f}s)")
    for f in free:
        print(f"    free-running prompt {f['prompt']}: identical for {f['identical_prefix']} / {args.steps} steps; "
              f"same token at same step {f['tokens_equal_at_same_step']} / {args.steps}; fp16 top-2 margin "
              + (f"at divergence {f['fp16_margin_at_divergence']:.4f}, " if f["first_divergence"] is not None else "")
              + f"min {f['fp16_min_margin']:.4f}")
    print(f"    teacher-forced (q8 forced on fp16 tokens): argmax mismatches {sum(tf_mism)} / {args.steps * len(prompts)} "
          f"{tf_mism}")
    for i, (a, b) in enumerate(zip(gr["fp16"], gr["q8"])):
        if a[0] != b[0]:
            print(f"    prompt {i + 1} fp16: {tok.decode(a[0][:120])!r}\n    prompt {i + 1} q8  : {tok.decode(b[0][:120])!r}")
    saved["greedy"] = (torch.cat([h for _, h, _ in gr["fp16"]]), torch.cat([h for _, h, _ in forced]), None)

    # ---- 2. held-out 32 x 512 through the static-cache prefill ----
    t0 = time.perf_counter()
    hs = {}
    for kv in ("fp16", "q8"):
        dec = NF4Decoder(model, ids.shape[1], mode="static", kv_dtype=kv)
        hs[kv] = torch.cat([dec.prefill_hidden(ids[j:j + 1])[0].cpu() for j in range(ids.shape[0])])
        dec.free()
        del dec
    tg = torch.cat([torch.cat([ids[j, 1:], torch.tensor([-100])]) for j in range(ids.shape[0])])
    saved["heldout"] = (hs["fp16"], hs["q8"], tg)
    print(f"[2] held-out {tuple(ids.shape)} prefill hidden states ({time.perf_counter() - t0:.0f}s)")

    # ---- 3. long context: passages of one domain concatenated ----
    t0 = time.perf_counter()
    per = args.long_len // ids.shape[1]
    long_seqs, long_dom = [], []
    for d in sorted(set(domains)):
        rows = [j for j, x in enumerate(domains) if x == d]
        for g in range(0, max(len(rows) - per + 1, 1 if args.limit else 0), per):
            long_seqs.append(torch.cat([ids[j] for j in rows[g:g + per]]).view(1, -1))
            long_dom.append(d)
    hl = {}
    for kv in ("fp16", "q8"):
        dec = NF4Decoder(model, args.long_len, mode="static", kv_dtype=kv)
        hl[kv] = torch.cat([dec.prefill_hidden(x)[0].cpu() for x in long_seqs])
        dec.free()
        del dec
    tgl = torch.cat([torch.cat([x[0, 1:], torch.tensor([-100])]) for x in long_seqs])
    saved["long"] = (hl["fp16"], hl["q8"], tgl)
    print(f"[3] long context: {len(long_seqs)} x {args.long_len} tokens ({', '.join(long_dom)}) "
          f"({time.perf_counter() - t0:.0f}s)")

    # ---- 4. metrics with the fp32 lm_head on the GPU ----
    w16 = model.lm_head.weight.data
    del model
    torch.cuda.empty_cache()
    w16 = w16.cuda()
    for name, (a, b, t) in saved.items():
        valid = None if t is None else (t != -100)
        r = compare_hidden(a, b, w16, None if t is None else t.clamp_min(0))
        if valid is not None:
            r = {k: v[valid] for k, v in r.items()}
        res[name] = {"overall": summarize(r)}
        print(f"[4] {name:8s} overall: {fmt(res[name]['overall'])}")
        if name == "heldout":
            dv = [d for d in domains for _ in range(ids.shape[1] - 1)]
            for d in sorted(set(domains)):
                idx = torch.tensor([x == d for x in dv])
                res[name][d] = summarize(r, idx)
                print(f"    {d:6s}: {fmt(res[name][d])}")
        if name == "long":
            L = args.long_len - 1
            posn = torch.arange(L).repeat(len(long_seqs))
            for lo, hi in ((0, 512), (512, 1024), (1024, L)):
                idx = (posn >= lo) & (posn < hi)
                if not idx.any():
                    continue
                res[name][f"pos_{lo}_{hi}"] = summarize(r, idx)
                print(f"    positions {lo:4d}-{hi:4d}: {fmt(res[name][f'pos_{lo}_{hi}'])}")


def phase_speed(args, res):
    model, tok = load_nf4_model("./qwen3-8b-nf4-hadamard")
    prompts = chat_prompts(tok)
    data = load_calibration(tok, verbose=False)
    long_text = data["heldout"][:8].reshape(1, -1)                       # 4096 real tokens
    sampler = CounterSampler()
    torch.cuda.synchronize()
    sampler.section("after_load")
    res["after_load"] = {**torch_mem(), **gpu_counters()}
    print(f"[mem] after load: {res['after_load']}")
    res["configs"] = {}

    @torch.no_grad()
    def decode_steps(dec, lg, steps):
        """Greedy decode timing with the counter sampler paused (its PowerShell polls compete with the CPU lm_head)."""
        label = sampler.label
        sampler.label = None
        t, ts = int(lg.argmax()), []
        for _ in range(steps):
            t0 = time.perf_counter()
            t = int(dec.step(t).argmax())
            ts.append(time.perf_counter() - t0)
        sampler.label = label
        ts = ts[3:]
        return {"ms_median": round(statistics.median(ts) * 1e3, 2), "tok_s": round(1.0 / statistics.mean(ts), 2)}

    @torch.no_grad()
    def prefill_timed(dec, ids):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lg = dec.prefill(ids)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return lg, {"tokens": int(ids.shape[1]), "prefill_ms": round(dt * 1e3, 1), "prefill_tok_s": round(ids.shape[1] / dt, 1)}

    for cfg in args.configs.split(","):
        kv, C = cfg.split(":")
        C = int(C)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sampler.section(cfg)
        dec = NF4Decoder(model, C, mode="graph", kv_dtype=kv)
        r = {"kv_mib": round(dec.kv_bytes / 1024 ** 2, 1), "capture_s": round(dec.capture_s, 1),
             "after_capture": torch_mem()}
        r["graph_forward_ms"] = {}
        for p_ in (32, C // 2, C - 2):
            dec.pos.fill_(p_)
            r["graph_forward_ms"][p_] = time_graph_forward(dec)
        lg, r["short"] = prefill_timed(dec, prompts[0])
        r["short"].update(decode_steps(dec, lg, args.speed_steps))
        lg, r["long"] = prefill_timed(dec, long_text[:, :C - 80])
        time.sleep(3)                                 # let the sampler see the post-prefill state
        r["long"].update(decode_steps(dec, lg, 64))
        r["torch_after_long"] = torch_mem()
        sampler.section(None)
        r["counters"] = sampler.maxes.get(cfg, {})
        print(f"[{cfg}] KV {r['kv_mib']} MiB | graph fwd ms {r['graph_forward_ms']}")
        print(f"    short {r['short']}")
        print(f"    long {r['long']}")
        print(f"    torch {r['torch_after_long']}")
        print(f"    counters {r['counters']}")
        res["configs"][cfg] = r
        dec.free()
        del dec
    sampler.close()
    res["after_load_counters"] = sampler.maxes.get("after_load", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="parity", choices=["parity", "speed"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--cache-len", type=int, default=1024)
    ap.add_argument("--long-len", type=int, default=2048)
    ap.add_argument("--speed-steps", type=int, default=128)
    ap.add_argument("--configs", default="fp16:1024,q8:1024,q8:2048,q8:3072,q8:4096")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0, help="smoke run: use this many held-out passages")
    args = ap.parse_args()
    base = f"logs/bench_nf4_kv_{args.phase}{args.tag}"
    sys.stdout = Tee(base + ".log")
    res = {"args": vars(args)}
    t0 = time.perf_counter()
    (phase_parity if args.phase == "parity" else phase_speed)(args, res)
    res["wall_s"] = round(time.perf_counter() - t0)
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"[done] {res['wall_s']}s -> {base}.json")


if __name__ == "__main__":
    main()
