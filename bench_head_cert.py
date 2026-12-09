"""
bench_head_cert.py - certified exact CPU lm_head (cpu_lm_head_ops.py) vs the full FP16 head, CPU only (no GPU).

Inputs: the Stage 4 held-out hidden states cached by bench_fp16_vs_nf4.py (calib_cache/heldout_hidden_nf4.pt,
post-final-norm, [32, 512, 4096] fp16; ids = calib_dataset held-out split). Default: the 8 sequences
bench_nf4_head.py uses (first 2 per domain) = 4,096 positions; --all: all 32 (16,384).

  [1] Gate 1 - per position and sampler, the head (certify + escalation ladder) vs the full FP16 head through the
      server's sampler (server_littlebit.sample: repetition penalty on the context tokens -> T -> top-k -> top-p,
      ties in the canonical order of cpu_lm_head_ops.topk_canonical), up to the probabilities: the active ids (in
      order), their logits and probabilities must be bit-identical. (With plain torch.topk, ~1 % of positions
      differ only in the ORDER of equal fp16 logits - and so, at a top-p cutoff inside a tie, in which tied token
      survives - for the FP16 head itself as much as for ours: topk's tie order depends on the whole vector.)
        greedy              T = 0 (argmax, no penalty: the benches / official suite)
        greedy_rep1.05      T = 0 with the server's default penalty
        t0.6_k20_p0.95      server thinking preset (repetition penalty 1.05)
        t0.7_k20_p0.8       server default (repetition penalty 1.05)
        mass_t0.7_p0.9      eval_nf4 / run_qwen3_nf4 sampler (top_k = 0, penalty 1.15): mass-guarded, NOT certified;
                            reported as nucleus same set / logits exact / max TV
      Escalation breakdown per sampler (rows re-scored: 512 / 4096 / 16384 / full) and head ms per call. Also the
      soundness of the bound on every row of every position: max |z_i - a_i| / (beta_i ||h||) (must be < 1).
  [2] Early-guess hit rates for the split hook (prep for overlapping the head with the next GPU step): guess = token
      of the argmax over the first N scout rows (token-frequency order), N = 4K / 8K / 16K / 32K, vs the final
      greedy token and vs seeded samples (T 0.6 thinking preset, T 0.7 default; seed per position); also the share
      of final tokens inside the first N rows (the ceiling).
Run:  .\\run_with_msvc.bat bench_head_cert.py [--all]    (logs/bench_head_cert.{log,json}, ~10 min for 4,096)
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")     # CPU only: no CUDA context, no pinned buffers

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from calib_dataset import CACHE_DIR, load_calibration
from cpu_lm_head_ops import TwoStageCPUHead, load_head_order, topk_canonical

CKPT = "./qwen3-8b-nf4-hadamard"
NS = (4096, 8192, 16384, 32768)
SAMPLERS = {
    "greedy": {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0},
    "greedy_rep1.05": {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.05},
    "t0.6_k20_p0.95": {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "repetition_penalty": 1.05},
    "t0.7_k20_p0.8": {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.05},
    "mass_t0.7_p0.9": {"temperature": 0.7, "top_k": 0, "top_p": 0.9, "repetition_penalty": 1.15},
}


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f, self.out = open(path, "w", encoding="utf-8"), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


@torch.no_grad()
def active(logits, p, seen):
    """server_littlebit.sample up to the probabilities: (ids, logits, probs) of the tokens it can draw."""
    x = logits.float()[None]
    if p["repetition_penalty"] != 1.0:
        r = p["repetition_penalty"]
        x = torch.where(seen[None], torch.where(x > 0, x / r, x * r), x)
    if p["temperature"] <= 0:
        i = x.argmax(dim=-1)
        return i, x[0, i], torch.ones(1)
    if 0 < p["top_k"] < x.shape[-1]:
        vals, idx = topk_canonical(x, p["top_k"])
    else:
        vals, idx = torch.sort(x, dim=-1, descending=True, stable=True)
    probs = torch.softmax(vals / p["temperature"], dim=-1)
    if p["top_p"] < 1.0:
        probs = probs.masked_fill(probs.cumsum(-1) - probs > p["top_p"], 0.0)
    keep = probs[0] > 0
    return idx[0][keep], vals[0][keep], probs[0][keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="all 32 held-out sequences (16,384 positions)")
    ap.add_argument("--log", default="logs/bench_head_cert.log")
    args = ap.parse_args()
    sys.stdout = Tee(args.log)
    res = {"args": vars(args)}

    tok = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)
    data = load_calibration(tok, verbose=False)
    ids_all, doms = data["heldout"], data["heldout_domains"]
    h_all, _ = torch.load(os.path.join(CACHE_DIR, "heldout_hidden_nf4.pt"))
    assert h_all.shape[:2] == ids_all.shape, (h_all.shape, ids_all.shape)
    if args.all:
        sel = list(range(ids_all.shape[0]))
    else:
        sel, cnt = [], {}
        for i, d in enumerate(doms):
            if cnt.get(d, 0) < 2:
                cnt[d] = cnt.get(d, 0) + 1
                sel.append(i)
    print(f"[data] held-out sequences {sel} ({[doms[i] for i in sel]}), {len(sel) * ids_all.shape[1]} positions")
    res["sequences"] = sel

    wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
    with safe_open(os.path.join(CKPT, wm["lm_head.weight"]), framework="pt", device="cpu") as f:
        W = f.get_tensor("lm_head.weight").to(torch.float16).contiguous()
    order = load_head_order(CKPT)
    assert order is not None, "run calibrate_head_order.py first"
    head = TwoStageCPUHead(W, order=order, guard=0.01)
    v = W.shape[0]
    beta_tok = head.beta[head.inv_perm]
    print(f"[head] levels {head.levels} then full FP16; {head.threads} threads; INT8 + beta built in {head.quantize_s:.1f}s")

    st = {name: {"positions": 0, "exact": 0, "levels": {}, "ms": 0.0, "mismatch": []} for name in SAMPLERS}
    mass = {"same_set": 0, "logits_exact": 0, "tv_max": 0.0}
    hits = {f"N{n}": {"greedy": 0, "t0.6": 0, "t0.7": 0, "in_prefix_greedy": 0} for n in NS}
    sound_max, n_pos = 0.0, 0
    t_start = time.perf_counter()
    for si in sel:
        seq = ids_all[si]
        seen = torch.zeros(v, dtype=torch.bool)
        for j in range(seq.shape[0]):
            seen[seq[j]] = True                                    # context = tokens 0..j (hidden j predicts j + 1)
            h16 = h_all[si, j:j + 1].contiguous()
            x = h16.view(1, 1, -1)
            ref = F.linear(h16, W)[0]
            finals = {}
            for name, p in SAMPLERS.items():
                head.set_sampling(seen=seen, **p)
                t0 = time.perf_counter()
                new = head(x).view(-1).clone()
                s = st[name]
                s["ms"] += (time.perf_counter() - t0) * 1e3
                lvl = head.level_names()[head.last_level]
                s["levels"][lvl] = s["levels"].get(lvl, 0) + 1
                s["positions"] += 1
                ri, rv, rp = active(ref, p, seen)
                ni, nv, npr = active(new, p, seen)
                same = torch.equal(ri, ni) and torch.equal(rv, nv) and torch.equal(rp, npr)
                if name.startswith("mass"):
                    same_set = set(ri.tolist()) == set(ni.tolist())
                    mass["same_set"] += same_set
                    mass["logits_exact"] += bool(torch.equal(ref[ri], new[ri]))
                    qr = torch.zeros(v, dtype=torch.float64)
                    qn = torch.zeros(v, dtype=torch.float64)
                    qr[ri] = rp.double() / rp.double().sum()
                    qn[ni] = npr.double() / npr.double().sum()
                    mass["tv_max"] = max(mass["tv_max"], 0.5 * (qr - qn).abs().sum().item())
                s["exact"] += same
                if not same and len(s["mismatch"]) < 10:
                    s["mismatch"].append([si, j, lvl])
                if name == "greedy":
                    finals["greedy"] = int(ri[0])
                    a_tok = head.approx_tokens()
                    hn = h16.float().double().norm().item()
                    sound_max = max(sound_max, ((ref.float() - a_tok).abs() / (beta_tok * hn)).max().item())
                    gs = {n: int(head.perm[int(torch.argmax(head.approx[:n]))]) for n in NS}
                if name in ("t0.6_k20_p0.95", "t0.7_k20_p0.8"):
                    g = torch.Generator().manual_seed(1000 * si + j)
                    finals[name[:4]] = int(ri[int(torch.multinomial(rp / rp.sum(), 1, generator=g))])
            for n in NS:
                hh = hits[f"N{n}"]
                hh["greedy"] += gs[n] == finals["greedy"]
                hh["t0.6"] += gs[n] == finals["t0.6"]
                hh["t0.7"] += gs[n] == finals["t0.7"]
                hh["in_prefix_greedy"] += int(head.inv_perm[finals["greedy"]]) < n
            n_pos += 1
        print(f"  seq {si} ({doms[si]}) done, {n_pos} positions, {time.perf_counter() - t_start:.0f}s; "
              + ", ".join(f"{k} {st[k]['exact']}/{st[k]['positions']}" for k in SAMPLERS), flush=True)

    print(f"\n[1] Gate 1, {n_pos} held-out positions (bit-identical active ids + logits + probs vs the FP16 head):")
    res["gate1"] = {}
    for name, s in st.items():
        row = {"exact": f"{s['exact']}/{s['positions']}", "levels": s["levels"],
               "head_ms_per_call": round(s["ms"] / max(s["positions"], 1), 2), "first_mismatches": s["mismatch"]}
        res["gate1"][name] = row
        print(f"    {name:16s} exact {row['exact']:>11s} | rows re-scored {s['levels']} | {row['head_ms_per_call']} ms/call"
              + (f" | mismatches {s['mismatch']}" if s["mismatch"] else ""))
    res["mass_t0.7_p0.9"] = {"nucleus_same_set": f"{mass['same_set']}/{n_pos}",
                             "nucleus_logits_exact": f"{mass['logits_exact']}/{n_pos}", "tv_max": mass["tv_max"]}
    print(f"    mass_t0.7_p0.9 (guarded, not certified): nucleus same set {mass['same_set']}/{n_pos}, logits exact "
          f"{mass['logits_exact']}/{n_pos}, max TV {mass['tv_max']:.3g}")
    res["bound_soundness_max_ratio"] = sound_max
    print(f"    bound soundness: max |z - a| / (beta ||h||) over every row of every position = {sound_max:.4f} (< 1)")
    gate = all(st[k]["exact"] == st[k]["positions"] for k in SAMPLERS if not k.startswith("mass")) and sound_max < 1
    res["gate1_pass"] = gate
    print(f"    GATE 1 {'PASS' if gate else 'FAIL'}")

    print(f"\n[2] early-guess hit rate (argmax of the first N scout rows == final token), {n_pos} positions:")
    res["guess"] = {}
    for n in NS:
        hh = hits[f"N{n}"]
        row = {k: round(100 * c / n_pos, 2) for k, c in hh.items()}
        res["guess"][f"N{n}"] = row
        print(f"    N = {n:5d}: greedy {row['greedy']:5.1f} % | T 0.6 (k20 p0.95) {row['t0.6']:5.1f} % | T 0.7 (k20 p0.8) "
              f"{row['t0.7']:5.1f} % | greedy token inside the first N rows {row['in_prefix_greedy']:5.1f} %")
    with open(args.log.replace(".log", ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("[done]")


if __name__ == "__main__":
    main()
