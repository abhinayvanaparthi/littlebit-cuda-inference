"""
bench_nf4_head.py - two-stage CPU lm_head (INT8 scout + exact FP16 top-K re-score) vs the FP16 CPU lm_head.

  1. greedy, free-running: the 3 eval prompts x 300 steps (EOS ignored) through the CUDA-graph decoder with the
     FP16 head and with the two-stage head (K = 256, 512; default guard): token-for-token comparison
  2. the full-FP16 fallback is bit-identical to the FP16 head; then teacher-forced on the same 900 positions
     (hidden states recorded during the FP16 run, both heads applied to the identical hidden state): top-1
     agreement, logit diffs, KL, and the eval sampler's distribution
  3. held-out text (calib_dataset held-out split, disjoint from calibration: 2 sequences x 4 domains x 512 =
     4,096 positions): same metrics. "int8-only" = the scout's logits with no re-score, for contrast.
     Sampler = eval_nf4 / run_qwen3_nf4: softmax(logits / 0.7), keep the smallest prefix with mass >= 0.9.
     In 2 and 3 the heads run with the guard off and every guard in GUARDS is simulated per position (a position
     whose tail mass exceeds the guard takes the fallback, i.e. exactly the FP16 head's logits).
  4. speed: graph decode with each head (short prompt and a ~890-token prompt), per-call head split, VRAM counters
     (Windows dedicated / shared), CPU RAM
Run:  .\\run_with_msvc.bat bench_nf4_head.py   (logs/bench_nf4_head.{log,json})
"""
import argparse
import json
import sys
import time

import torch
import torch.nn as nn

from bench_nf4_graph import QUESTIONS, Tee, gpu_counters, time_decode, torch_mem
from calib_dataset import load_calibration
from cpu_lm_head_ops import TwoStageCPUHead
from run_qwen3_int2 import CPUHeadWrapper
from run_qwen3_nf4 import NF4Decoder, load_nf4_model
from transformers import DynamicCache

TEMP, TOP_P = 0.7, 0.9
GUARDS = (1e-1, 3e-2, 1e-2, 1e-3, 1e-4, 1e-5)


def cpu_ram():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return {"working_set_gib": round(mi.rss / 1024 ** 3, 2), "private_gib": round(mi.private / 1024 ** 3, 2),
                "peak_working_set_gib": round(mi.peak_wset / 1024 ** 3, 2)}
    except ImportError:
        return {}


class Recorder(nn.Module):
    """Wraps a head; keeps a copy of every hidden state it is given (last row)."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.h = inner, []

    def forward(self, x):
        self.h.append(x.reshape(-1, x.shape[-1])[-1:].detach().clone())
        return self.inner(x)


@torch.no_grad()
def greedy(dec, ids, steps):
    lg, toks = dec.prefill(ids), []
    for _ in range(steps):
        toks.append(int(lg.argmax()))
        lg = dec.step(toks[-1])
    return toks


def nucleus(logits):
    """The eval sampler's distribution: softmax(l / T), smallest sorted prefix with mass >= TOP_P, renormalized."""
    p = torch.softmax(logits.double() / TEMP, dim=-1)
    sp, si = torch.sort(p, descending=True)
    keep = (torch.cumsum(sp, -1) - sp) <= TOP_P
    q = torch.zeros_like(p)
    q[si[keep]] = sp[keep]
    return q / q.sum()


class Stats:
    def __init__(self):
        self.rows = []

    @torch.no_grad()
    def add(self, ref, new, tail=None):
        """ref, new: [V] fp16 logits (cuda); tail: the head's INT8-row softmax mass for this position."""
        r, n = ref.double(), new.double()
        row = {"top1": int(r.argmax()) == int(n.argmax()), "max_abs": (r - n).abs().max().item(), "tail": tail}
        for t in (TEMP, 1.0):
            lr, ln = torch.log_softmax(r / t, -1), torch.log_softmax(n / t, -1)
            row[f"kl_T{t}"] = max((lr.exp() * (lr - ln)).sum().item(), 0.0)
        qr, qn = nucleus(r), nucleus(n)
        sr, sn = qr > 0, qn > 0
        row["nucleus_same_set"] = bool(torch.equal(sr, sn))
        row["nucleus_size"] = int(sr.sum())
        row["nucleus_logits_exact"] = bool(torch.equal(ref[sr], new[sr]))
        row["tv_topp"] = 0.5 * (qr - qn).abs().sum().item()
        row["kl_topp"] = (qr[sr] * (qr[sr].log() - qn[sr].clamp_min(1e-300).log())).sum().item() if bool(sn[sr].all()) \
            else float("inf")
        self.rows.append(row)

    def summary(self):
        rs = self.rows
        n = len(rs)

        def col(k):
            return torch.tensor([r[k] for r in rs], dtype=torch.float64)

        out = {"positions": n, "top1_agree": f"{sum(r['top1'] for r in rs)}/{n}",
               "nucleus_same_set": f"{sum(r['nucleus_same_set'] for r in rs)}/{n}",
               "nucleus_logits_bit_exact": f"{sum(r['nucleus_logits_exact'] for r in rs)}/{n}",
               "nucleus_size_max": int(col("nucleus_size").max())}
        for k in ("kl_T0.7", "kl_T1.0", "kl_topp", "tv_topp", "max_abs"):
            c = col(k)
            out[k] = {"mean": float(f"{c.mean().item():.3g}"), "p99": float(f"{c.quantile(0.99).item():.3g}"),
                      "max": float(f"{c.max().item():.3g}")}
        if rs and rs[0]["tail"] is not None:
            t = col("tail")
            out["tail_mass"] = {"median": float(f"{t.median().item():.3g}"), "p99": float(f"{t.quantile(0.99).item():.3g}"),
                                "max": float(f"{t.max().item():.3g}")}
            # guard simulation: a position with tail > g falls back to the full FP16 head (bit-identical output)
            out["guard_sim"] = {}
            for g in GUARDS:
                kept = [r for r in rs if r["tail"] <= g]
                out["guard_sim"][f"{g:g}"] = {
                    "fallbacks": f"{n - len(kept)}/{n}", "top1_agree": f"{sum(r['top1'] for r in kept) + n - len(kept)}/{n}",
                    "nucleus_same_set": f"{sum(r['nucleus_same_set'] for r in kept) + n - len(kept)}/{n}",
                    "nucleus_logits_bit_exact": f"{sum(r['nucleus_logits_exact'] for r in kept) + n - len(kept)}/{n}",
                    "tv_topp_max": float(f"{max([r['tv_topp'] for r in kept], default=0.0):.3g}"),
                    "kl_T0.7_max": float(f"{max([r['kl_T0.7'] for r in kept], default=0.0):.3g}"),
                    "kl_T1.0_max": float(f"{max([r['kl_T1.0'] for r in kept], default=0.0):.3g}")}
        return out


@torch.no_grad()
def compare_heads(hiddens, fp16_head, two, ks, stats=None):
    """hiddens: list of [1, D] fp16 cuda. Heads run with the guard off (every position two-stage); the guard is
    simulated in Stats.summary. Returns / extends {name: Stats}."""
    if stats is None:
        stats = {f"two_stage_K{k}": Stats() for k in ks}
        stats["int8_only"] = Stats()
    guard, two.guard = two.guard, None
    for h in hiddens:
        x = h.view(1, 1, -1)
        ref = fp16_head(x).view(-1)
        for k in ks:
            two.topk = k
            new = two(x).view(-1)
            stats[f"two_stage_K{k}"].add(ref, new, two.last_tail)
        stats["int8_only"].add(ref, two.approx_tokens().to(torch.float16).to(ref.device))
    two.guard = guard
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--ks", default="256,512")
    ap.add_argument("--heldout-per-domain", type=int, default=2)
    ap.add_argument("--speed-steps", type=int, default=128)
    ap.add_argument("--cache-len", type=int, default=1024)
    ap.add_argument("--log", default="logs/bench_nf4_head.log")
    args = ap.parse_args()
    sys.stdout = Tee(args.log)
    ks = [int(k) for k in args.ks.split(",")]
    res = {"args": vars(args)}

    model, tok = load_nf4_model("./qwen3-8b-nf4-hadamard", head_topk=max(ks))      # default guard
    two = model.lm_head
    assert isinstance(two, TwoStageCPUHead)
    fp16 = CPUHeadWrapper(two.weight.data)                  # same storage: no second FP16 copy
    assert fp16.weight.data_ptr() == two.weight.data_ptr()
    res["cpu_features"] = two.features
    res["head_ram_gib"] = {"fp16": round(two.weight.numel() * 2 / 1024 ** 3, 3),
                           "int8_plus_scales": round((two.q.numel() + two.scale.numel() * 4) / 1024 ** 3, 3)}
    res["quantize_s"] = round(two.quantize_s, 2)
    res["after_load"] = {**torch_mem(), **gpu_counters(), **cpu_ram()}
    print(f"[load] SIMD {two.features}\n[load] head RAM {res['head_ram_gib']}, mem {res['after_load']}")

    dec = NF4Decoder(model, args.cache_len, mode="graph", kv_dtype="fp16")
    prompts = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False),
                   return_tensors="pt").input_ids for q in QUESTIONS]

    # ---- 1 + 2: greedy free-running, and teacher-forced on the FP16 run's hidden states ----
    t0 = time.perf_counter()
    rec = Recorder(fp16)
    model.lm_head = rec
    ref_toks = [greedy(dec, p, args.steps) for p in prompts]
    hid = rec.h
    print(f"\n[1] FP16-head greedy reference: {len(prompts)} x {args.steps} steps ({len(hid)} head calls) "
          f"in {time.perf_counter() - t0:.0f}s")
    res["greedy"] = {}
    model.lm_head = two
    for k in ks:
        two.topk = k
        mism = []
        for i, p in enumerate(prompts):
            toks = greedy(dec, p, args.steps)
            m = [s for s, (a, b) in enumerate(zip(toks, ref_toks[i])) if a != b]
            mism.append({"mismatches": len(m), "first": m[0] if m else None})
        tot = sum(m["mismatches"] for m in mism)
        res["greedy"][f"K{k}"] = {"total_mismatches": f"{tot}/{len(prompts) * args.steps}", "per_prompt": mism}
        print(f"    two-stage K={k}: greedy token mismatches vs FP16 head {tot}/{len(prompts) * args.steps} {mism}")
    for q, t in zip(QUESTIONS, ref_toks):
        print(f"    {q[:40]!r}: {tok.decode(t[:50])!r}")
    # prefill call + steps - 1 decode calls per prompt are the positions whose argmax picked each token
    tf = []
    per = len(hid) // len(prompts)
    for i in range(len(prompts)):
        tf += hid[i * per: i * per + args.steps]
    # the fallback path is bit-identical to the FP16 head (guard -1 -> every call falls back)
    guard, two.guard = two.guard, -1.0
    res["fallback_bit_identical"] = all(torch.equal(two(h.view(1, 1, -1)), fp16(h.view(1, 1, -1))) for h in tf[:32])
    two.guard = guard
    print(f"[2] full-FP16 fallback output bit-identical to the FP16 head (32 positions): {res['fallback_bit_identical']}")
    res["teacher_forced_greedy_positions"] = {k: v.summary() for k, v in compare_heads(tf, fp16, two, ks).items()}
    print(f"[2] teacher-forced, {len(tf)} greedy positions:")
    for name, s in res["teacher_forced_greedy_positions"].items():
        print(f"    {name:14s} {s}")

    # ---- 3: held-out text ----
    data = load_calibration(tok, verbose=False)
    sel, cnt = [], {}
    for i, d in enumerate(data["heldout_domains"]):
        if cnt.get(d, 0) < args.heldout_per_domain:
            cnt[d] = cnt.get(d, 0) + 1
            sel.append(i)
    print(f"\n[3] held-out sequences {sel} ({[data['heldout_domains'][i] for i in sel]})")
    t0 = time.perf_counter()
    model.lm_head = fp16
    agg = None
    for i in sel:
        ids = data["heldout"][i:i + 1]
        with torch.no_grad():
            hs = model.model(inputs_embeds=model.model.embed_tokens(ids), cache=DynamicCache(),
                             use_cache=True).last_hidden_state[0]
        agg = compare_heads([hs[j:j + 1] for j in range(hs.shape[0])], fp16, two, ks, agg)
        name = f"two_stage_K{max(ks)}"
        last = agg[name].rows[-hs.shape[0]:]
        print(f"    seq {i} ({data['heldout_domains'][i]}): {name} top1 {sum(r['top1'] for r in last)}/{len(last)}, "
              f"nucleus same set {sum(r['nucleus_same_set'] for r in last)}/{len(last)}, "
              f"max tail mass {max(r['tail'] for r in last):.2e}")
        del hs
    model.lm_head = two
    pooled = {k: v.summary() for k, v in agg.items()}
    res["heldout"] = {"sequences": sel, "pooled": pooled}
    print(f"    held-out pooled ({time.perf_counter() - t0:.0f}s), guard simulated at {GUARDS}:")
    for name, s in pooled.items():
        print(f"    {name:14s} {s}")

    # ---- 4: speed ----
    n_long = args.cache_len - args.speed_steps - 8          # longest prompt that still fits the static cache
    long_ids = data["heldout"][:2].reshape(1, -1)[:, :n_long]
    res["speed"] = {}
    for name, head, k in [("fp16", fp16, None)] + [(f"two_stage_K{k}", two, k) for k in ks]:
        model.lm_head = head
        if k:
            two.topk = k
        r = {}
        for label, ids in (("short", prompts[0]), (f"long_{n_long}", long_ids)):
            if k:
                two.reset_stats()
            r[label] = time_decode(dec, ids, args.speed_steps)
            if k:
                r[label]["head_split_ms"] = {kk: round(v, 2) for kk, v in two.mean_stats().items() if kk != "calls"}
        r["mem"] = {**torch_mem(), **gpu_counters()}
        res["speed"][name] = r
        print(f"[4] {name:14s} {r}")
    res["final_cpu_ram"] = cpu_ram()
    print(f"[mem] CPU RAM {res['final_cpu_ram']}")
    with open(args.log.replace(".log", ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
