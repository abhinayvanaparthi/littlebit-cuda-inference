"""
bench_nf4_graph.py - Phase 1B Step 1 verification: CUDA-graph + static-KV decode vs the eager DynamicCache path.

  1. Repetition penalty: eval_nf4's vectorized form vs the old per-token Python loop (must be bit-identical).
  2. Prefill: the static-cache prefill (and last-position-only lm_head) vs the eager prefill logits.
  3. Parity: greedy reference from the eager path (3 eval prompts, N steps each, EOS ignored so every run
     crosses several 64-key attention pieces). The eager path's attention is math SDPA, which computes in fp32:
     it equals an all-fp32-attention reference exactly (check_nf4_attn_precision.py). Every candidate is teacher-forced on the reference tokens and must pick the
     same argmax at every step. Logit max/mean |diff| is logged. Graph replay vs the same body run eagerly must
     be bit-identical.
  4. Speed + VRAM for --max-cache-len 1024 and 2048: short-context and near-full-cache decode, torch peaks and
     the Windows per-process GPU counters (Dedicated / Shared usage; Shared growth = WDDM spill).

Run:  .\\run_with_msvc.bat bench_nf4_graph.py [--steps 300] [--json-out logs/bench_nf4_graph.json]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import torch

from run_qwen3_nf4 import NF4Decoder, load_nf4_model

QUESTIONS = [
    "Explain the difference between a CPU and a GPU in 3 short bullet points.",
    "Write a Python function to check if a word is a palindrome, and give one example.",
    "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left? Explain briefly.",
]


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


def gpu_counters():
    """Windows per-process GPU memory for the dGPU adapter instance: (dedicated MiB, shared MiB)."""
    pid = os.getpid()
    ps = ("(Get-Counter -Counter '\\GPU Process Memory(pid_%d_*)\\Dedicated Usage',"
          "'\\GPU Process Memory(pid_%d_*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | "
          "ForEach-Object { $_.InstanceName + '|' + $_.Path.Split('\\')[-1] + '|' + [int64]$_.CookedValue }") % (pid, pid)
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=90).stdout
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    inst = {}
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 3:
            d = inst.setdefault(parts[0], {})
            d["dedicated" if "dedicated" in parts[1].lower() else "shared"] = int(parts[2]) / 1024 ** 2
    if not inst:
        return {"error": "no counters"}
    name, d = max(inst.items(), key=lambda kv: kv[1].get("dedicated", 0))
    return {"dedicated_mib": round(d.get("dedicated", 0), 1), "shared_mib": round(d.get("shared", 0), 1)}


def torch_mem():
    free, total = torch.cuda.mem_get_info()
    return {"alloc_gib": round(torch.cuda.memory_allocated() / 1024 ** 3, 3),
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024 ** 3, 3),
            "driver_free_gib": round(free / 1024 ** 3, 3), "driver_total_gib": round(total / 1024 ** 3, 3)}


def penalty_loop(logits, ids, rp):
    for tok_id in set(ids):
        if logits[0, tok_id] > 0:
            logits[0, tok_id] /= rp
        else:
            logits[0, tok_id] *= rp


def penalty_vec(logits, seen, rp):  # copy of eval_nf4.apply_repetition_penalty_
    penalized = torch.where(logits > 0, logits / rp, logits * rp)
    logits.copy_(torch.where(seen, penalized, logits))


@torch.no_grad()
def reference(dec, ids, steps):
    pre = dec.prefill(ids).clone()
    toks, logits, lg = [], [], pre
    for _ in range(steps):
        t = int(lg.argmax())
        toks.append(t)
        lg = dec.step(t).clone()
        logits.append(lg.cpu())
    return pre.cpu(), toks, logits


@torch.no_grad()
def teacher_forced(dec, ids, ref_pre, ref_toks, ref_logits, keep=0):
    lg = dec.prefill(ids)
    pre_diff = (lg.float() - ref_pre.to(lg.device).float()).abs().max().item()
    mism, maxd, sumd, n, kept, min_margin = [], 0.0, 0.0, 0, [], float("inf")
    for s, t in enumerate(ref_toks):
        top2 = torch.topk(lg.float(), 2, dim=-1).values[0]
        min_margin = min(min_margin, (top2[0] - top2[1]).item())
        if int(lg.argmax()) != t:
            mism.append(s)
        lg = dec.step(t)
        d = (lg.float() - ref_logits[s].to(lg.device).float()).abs()
        maxd = max(maxd, d.max().item())
        sumd += d.mean().item()
        n += 1
        if s < keep:
            kept.append(lg.cpu().clone())
    return {"prefill_max_diff": pre_diff, "argmax_mismatches": len(mism), "first_mismatch": mism[0] if mism else None,
            "logit_max_abs_diff": maxd, "logit_mean_abs_diff": sumd / max(n, 1), "steps": n,
            "min_top1_margin": min_margin}, kept


@torch.no_grad()
def time_decode(dec, ids, steps, last_only=False):
    torch.cuda.synchronize()
    tp = time.perf_counter()
    lg = dec.prefill(ids, last_only=last_only)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - tp) * 1e3
    t, ts = int(lg.argmax()), []
    for _ in range(steps):
        t0 = time.perf_counter()
        lg = dec.step(t)
        t = int(lg.argmax())
        ts.append(time.perf_counter() - t0)
    ts = ts[3:]                       # drop the first steps (allocator / page-in)
    return {"ms_median": round(statistics.median(ts) * 1e3, 2), "ms_mean": round(statistics.mean(ts) * 1e3, 2),
            "tok_s": round(1.0 / statistics.mean(ts), 2), "start_pos": int(ids.shape[1]),
            "prefill_ms": round(prefill_ms, 1)}


@torch.no_grad()
def time_graph_forward(dec, reps=50):
    g = dec.graph
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / reps * 1e3, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--speed-steps", type=int, default=128)
    ap.add_argument("--cache-lens", default="1024,2048")
    ap.add_argument("--json-out", default="logs/bench_nf4_graph.json")
    ap.add_argument("--log", default="logs/bench_nf4_graph.log")
    args = ap.parse_args()
    sys.stdout = Tee(args.log)
    res = {"args": vars(args)}

    model, tok = load_nf4_model("./qwen3-8b-nf4-hadamard")
    res["after_load"] = {**torch_mem(), **gpu_counters()}
    print(f"[mem] after load: {res['after_load']}")
    prompts = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False),
                   return_tensors="pt").input_ids for q in QUESTIONS]
    from calib_dataset import load_calibration
    long_text = load_calibration(tok, verbose=False)["heldout"][:4].reshape(1, -1)      # 2048 real tokens

    # ---- 1. repetition penalty: vectorized == loop ----
    dyn = NF4Decoder(model, mode="dynamic")
    lg = dyn.prefill(prompts[0]).clone()
    ctx = prompts[0][0].tolist() + [int(i) for i in torch.randint(0, 151000, (200,))]
    a, b = lg.clone(), lg.clone()
    penalty_loop(a, ctx, 1.15)
    seen = torch.zeros_like(b, dtype=torch.bool)
    seen[0, torch.tensor(ctx, device=b.device)] = True
    penalty_vec(b, seen, 1.15)
    res["rep_penalty_bit_identical"] = bool(torch.equal(a, b))
    print(f"[1] repetition penalty vectorized == loop (fp16, {len(set(ctx))} ids): {res['rep_penalty_bit_identical']}")

    # ---- 2. prefill: full-position lm_head vs last-only (eager path) ----
    full = dyn.prefill(prompts[0]).clone()
    last = dyn.prefill(prompts[0], last_only=True).clone()
    res["prefill_last_only_max_diff"] = (full.float() - last.float()).abs().max().item()
    print(f"[2] prefill logits, lm_head on all positions vs last only: max |diff| = {res['prefill_last_only_max_diff']}")

    # ---- 3a. eager reference ----
    t0 = time.perf_counter()
    refs = [reference(dyn, p, args.steps) for p in prompts]
    print(f"[3] eager greedy reference: {len(prompts)} prompts x {args.steps} steps in {time.perf_counter() - t0:.0f}s")
    for q, (_, toks, _) in zip(QUESTIONS, refs):
        print(f"    {q[:40]!r}: {tok.decode(toks[:60])!r}")
    res["speed_eager_short"] = time_decode(dyn, prompts[0], args.speed_steps)
    print(f"[4] eager DynamicCache decode: short ctx {res['speed_eager_short']}")
    dyn.free()
    del dyn

    # ---- 3b. static eager body (graph-free) for replay exactness ----
    st = NF4Decoder(model, 1024, mode="static", kv_dtype="fp16")
    st_rep, st_kept = teacher_forced(st, prompts[0], *refs[0], keep=64)
    print(f"[3] static-eager vs eager reference (prompt 1): {st_rep}")
    res["parity_static_eager"] = st_rep
    st.free()
    del st

    res["configs"] = {}
    for C in [int(c) for c in args.cache_lens.split(",")]:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        dec = NF4Decoder(model, C, mode="graph", kv_dtype="fp16")
        r = {"capture_s": round(dec.capture_s, 1),
             "kv_mib": round(dec.kv_bytes / 1024 ** 2), "after_capture": torch_mem()}
        print(f"\n[graph C={C}] captured in {dec.capture_s:.1f}s, "
              f"KV {r['kv_mib']} MiB, mem {r['after_capture']}")
        par = []
        for i, (p, ref) in enumerate(zip(prompts, refs)):
            rep, kept = teacher_forced(dec, p, *ref, keep=64 if i == 0 else 0)
            if i == 0:
                rep["bit_identical_to_static_eager_64"] = all(torch.equal(x, y) for x, y in zip(kept, st_kept))
            par.append(rep)
            print(f"    parity prompt {i + 1}: {rep}")
        r["parity"] = par
        r["graph_forward_ms"] = {}
        for p_ in (32, C // 2, C - 2):
            dec.pos.fill_(p_)
            r["graph_forward_ms"][p_] = time_graph_forward(dec)
        print(f"    graph replay (36 layers + norm, no lm_head) ms at position: {r['graph_forward_ms']}")
        r["speed_short"] = time_decode(dec, prompts[0], args.speed_steps)
        print(f"    decode short ctx: {r['speed_short']}")
        torch.cuda.reset_peak_memory_stats()
        r["speed_long"] = time_decode(dec, long_text[:, :C - 80], 64, last_only=True)
        r["mem_after_long"] = {**torch_mem(), **gpu_counters()}
        print(f"    decode near-full cache (prefill {C - 80} tokens): {r['speed_long']}")
        print(f"    mem after long-context run: {r['mem_after_long']}")
        res["configs"][C] = r
        dec.free()
        del dec

    # ---- eager path with a long prompt, last (its math-SDPA prefill can spill; must not pollute the above) ----
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dyn = NF4Decoder(model, mode="dynamic")
    res["speed_eager_long"] = time_decode(dyn, long_text[:, :944], 32, last_only=True)
    res["mem_eager_long"] = {**torch_mem(), **gpu_counters()}
    print(f"\n[4] eager DynamicCache decode after a 944-token prompt: {res['speed_eager_long']}")
    print(f"    mem: {res['mem_eager_long']}")

    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"\n[done] -> {args.json_out}")


if __name__ == "__main__":
    main()
