"""
profile_nf4_decode.py - Where do the ~97 ms/token of Stage 4 decode go?

Replicates the run_qwen3_nf4.py / generate() decode step exactly (CPU embed -> 36 GPU blocks -> CPU lm_head
-> sample_next_token) for 5 warmup + 30 measured steps, in three passes on identical prompts / seeds:

  A. clean      : syncs only at stage boundaries -> authoritative ms/token per stage
  B. cpu        : exclusive host (Python + launch) time per category inside the GPU forward (perf_counter)
  C. gpu        : torch.profiler; every CUDA kernel is attributed to its innermost labelled region
                  -> GPU kernel ms/token per category, and GPU idle time inside the forward

Then measurement-only checks for candidate fixes (nothing in run_qwen3_nf4.py is changed):
  * eval_nf4.py's per-token Python rep-penalty loop vs the vectorized one
  * CPU lm_head GEMV: threads, dtype, achieved GB/s vs DDR4-3200 dual channel
  * INT8 (per-row absmax) lm_head: top-1 parity vs FP16 on held-out hidden states

Run:  .\\run_with_msvc.bat profile_nf4_decode.py [--checkpoint-dir ./qwen3-8b-nf4-hadamard]
"""

import argparse
import contextlib
import json
import os
import time
from collections import defaultdict

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen3 import modeling_qwen3 as mq

import cuda_nf4_hadamard_ops as ops
from run_qwen3_nf4 import load_nf4_model

DEV = "cuda:0"
WARMUP, STEPS = 5, 30
PROMPT = "Explain the difference between a CPU and a GPU in 3 short bullet points."
TEMP, TOP_P, REP = 0.7, 0.9, 1.18          # generate() defaults used for the 10.28 tok/s measurement
DDR_PEAK_GBPS = 51.2                        # DDR4-3200 x 2 channels

# ----------------------------------------------------------------------------------------------
# Region instrumentation (mode: off | cpu | prof)
# ----------------------------------------------------------------------------------------------
MODE = "off"
CPU_EXCL = defaultdict(float)
CPU_CALLS = defaultdict(int)
_STACK = []


@contextlib.contextmanager
def region(label):
    if MODE == "off":
        yield
    elif MODE == "prof":
        with torch.profiler.record_function(label):
            yield
    else:
        frame = [label, time.perf_counter(), 0.0]
        _STACK.append(frame)
        try:
            yield
        finally:
            _STACK.pop()
            el = time.perf_counter() - frame[1]
            CPU_EXCL[label] += el - frame[2]
            CPU_CALLS[label] += 1
            if _STACK:
                _STACK[-1][2] += el


def wrap_method(cls, name, label_fn):
    orig = getattr(cls, name)

    def wrapped(self, *a, **k):
        with region(label_fn(self)):
            return orig(self, *a, **k)
    setattr(cls, name, wrapped)


def install_instrumentation(model):
    for n, m in model.named_modules():
        if isinstance(m, ops.NF4HadamardLinear):
            m._plabel = "gpu.nf4." + n.split(".")[-1].replace("_proj", "")
    wrap_method(ops.NF4HadamardLinear, "forward", lambda s: s._plabel)
    wrap_method(mq.Qwen3RMSNorm, "forward", lambda s: "gpu.rmsnorm")
    wrap_method(ops.NF4Qwen3Attention, "forward", lambda s: "gpu.attn.reshape_split_misc")
    wrap_method(ops.NF4Qwen3MLP, "forward", lambda s: "gpu.mlp.misc")
    wrap_method(mq.Qwen3DecoderLayer, "forward", lambda s: "gpu.layer.residual_dispatch")
    wrap_method(mq.Qwen3RotaryEmbedding, "forward", lambda s: "gpu.rotary_emb(cos/sin)")
    wrap_method(mq.Qwen3Model, "forward", lambda s: "gpu.model.mask_cache_setup")
    wrap_method(DynamicCache, "update", lambda s: "gpu.kv_cache_update")

    rope = ops.apply_rotary_pos_emb

    def rope_w(*a, **k):
        with region("gpu.rope_apply"):
            return rope(*a, **k)
    ops.apply_rotary_pos_emb = rope_w

    real = ops.ALL_ATTENTION_FUNCTIONS

    class Shim:
        def get_interface(self, name, default):
            fn = real.get_interface(name, default)

            def attn_w(*a, **k):
                with region("gpu.attn.sdpa"):
                    return fn(*a, **k)
            return attn_w
    ops.ALL_ATTENTION_FUNCTIONS = Shim()


# ----------------------------------------------------------------------------------------------
# One decode step, split exactly like model(...) + generate()/sample_next_token()
# ----------------------------------------------------------------------------------------------
def timed(stage, T, sync):
    """Stage timer: optional device sync at the end so async GPU work is charged to its own stage."""
    class _T:
        def __enter__(self):
            self.t = time.perf_counter()
            self.r = region(stage)
            self.r.__enter__()

        def __exit__(self, *e):
            if sync:
                torch.cuda.synchronize()
            self.r.__exit__(None, None, None)
            T[stage] += time.perf_counter() - self.t
    return _T()


@torch.no_grad()
def decode_step(model, cache, token_id, context, T, sync=True):
    with timed("cpu.embed+h2d", T, sync):
        emb = model.model.embed_tokens(torch.tensor([[token_id]]))
    with timed("gpu.forward(36 blocks)", T, sync):
        h = model.model(inputs_embeds=emb, past_key_values=cache, use_cache=True).last_hidden_state
    head = model.lm_head
    with timed("lm_head.d2h", T, sync):
        h_cpu = h.cpu().to(head.dtype)
    with timed("lm_head.cpu_gemv", T, False):
        logits_cpu = F.linear(h_cpu, head.weight)
    with timed("lm_head.h2d", T, sync):
        logits = logits_cpu.to(DEV)[:, -1, :].clone()
    # --- sample_next_token (run_qwen3_int2.py), identical math, split into stages ---
    with timed("sample.rep_penalty", T, sync):
        logits = logits.to(torch.float32)
        t = torch.tensor(list(set(context)), dtype=torch.long, device=logits.device)
        vals = logits[0, t]
        logits[0, t] = torch.where(vals < 0, vals * REP, vals / REP)
    with timed("sample.softmax_sort_topp", T, sync):
        probs = F.softmax(logits / max(TEMP, 1e-4), dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        rm = torch.cumsum(sp, dim=-1) > TOP_P
        rm[:, 1:] = rm[:, :-1].clone()
        rm[:, 0] = False
        sp[rm] = 0.0
        ps = sp.sum(dim=-1, keepdim=True)
    with timed("sample.multinomial+item", T, sync):
        if ps.item() > 0:
            sp = sp / ps
            nxt = torch.gather(si, -1, torch.multinomial(sp, 1)).item()
        else:
            nxt = si[0, 0].item()
    return nxt, logits


def run_pass(model, tok, mode, sync=True):
    global MODE
    torch.manual_seed(1234)
    ids = tok(tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False), return_tensors="pt").input_ids
    cache = DynamicCache()
    with torch.no_grad():
        out = model(inputs_embeds=model.model.embed_tokens(ids), past_key_values=cache, use_cache=True)
    context = ids[0].tolist()
    nxt = int(out.logits[0, -1].float().argmax())
    context.append(nxt)
    T = defaultdict(float)
    for i in range(WARMUP):
        nxt, _ = decode_step(model, cache, nxt, context, defaultdict(float), sync)
        context.append(nxt)
    torch.cuda.synchronize()
    CPU_EXCL.clear(); CPU_CALLS.clear()
    MODE = mode
    prof = None
    if mode == "prof":
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                  torch.profiler.ProfilerActivity.CUDA])
        prof.__enter__()
    t0 = time.perf_counter()
    walls = []
    for i in range(STEPS):
        ts = time.perf_counter()
        nxt, logits = decode_step(model, cache, nxt, context, T, sync)
        tok.decode([nxt], skip_special_tokens=True)      # generate() decodes + prints every token
        context.append(nxt)
        walls.append(time.perf_counter() - ts)
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    if prof is not None:
        prof.__exit__(None, None, None)
    MODE = "off"
    return {k: v / STEPS * 1e3 for k, v in T.items()}, total / STEPS * 1e3, prof, context, logits, walls


def gpu_kernel_breakdown(prof):
    labels = set()
    agg = defaultdict(float)
    evts = prof.events()
    for e in evts:
        if e.name.startswith(("gpu.", "cpu.", "lm_head.", "sample.")):
            labels.add(e.name)
    from torch.autograd import DeviceType
    for e in evts:
        # Only real kernels launched directly by this CPU event (aten op, or a label region for the
        # pybind NF4 extension). Label events' self_device_time also carries the GPU-side user-annotation
        # span (idle gaps included), so it is not used.
        if e.device_type != DeviceType.CPU:
            continue
        sd = sum(k.duration for k in getattr(e, "kernels", []) if "annotation" not in k.name.lower())
        if not sd:
            continue
        p, lab = e, None
        while p is not None:
            if p.name in labels:
                lab = p.name
                break
            p = p.cpu_parent
        agg[lab or "(unlabelled)"] += sd
    # Kernels launched from the pybind NF4 extension are not linked to any CPU op in kineto's tree, so
    # read them straight off the GPU timeline. Per layer they are always launched qkv -> o -> gate_up -> down.
    nf4 = sorted((e for e in evts if e.device_type == DeviceType.CUDA and "nf4_hadamard" in e.name),
                 key=lambda e: e.time_range.start)
    names = ["gpu.nf4.qkv", "gpu.nf4.o", "gpu.nf4.gate_up", "gpu.nf4.down"]
    assert len(nf4) % 4 == 0, f"unexpected NF4 kernel count {len(nf4)}"
    for n in names:
        agg[n] = 0.0
    for i, e in enumerate(nf4):
        agg[names[i % 4]] += e.time_range.elapsed_us()
    out = {k: v / STEPS / 1e3 for k, v in agg.items()}     # us -> ms per token
    print(f"  (NF4 kernels on the GPU timeline: {len(nf4) / STEPS:.0f} per token)")
    return out


def bar(pct, width=30):
    n = int(round(pct / 100 * width))
    return "#" * n + "." * (width - n)


# ----------------------------------------------------------------------------------------------
# Candidate checks (measurement only)
# ----------------------------------------------------------------------------------------------
def eval_style_rep_penalty(logits, context, reps=10):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        lg = logits.clone()
        for tok_id in set(context):
            if lg[0, tok_id] > 0:
                lg[0, tok_id] /= REP
            else:
                lg[0, tok_id] *= REP
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


def bench_cpu(fn, reps=8):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps * 1e3


@torch.no_grad()
def lm_head_candidates(model, tok, results):
    W16 = model.lm_head.weight.data                     # [151936, 4096] fp16 on CPU
    V, H = W16.shape
    h16 = torch.randn(1, 1, H).half()
    nbytes16 = W16.numel() * 2
    rows = []
    default_threads = torch.get_num_threads()
    for th in sorted({1, 3, 6, 12, default_threads}):
        torch.set_num_threads(th)
        ms = bench_cpu(lambda: F.linear(h16, W16))
        rows.append((f"fp16 F.linear, {th:2d} threads", ms, nbytes16 / ms / 1e6))
    torch.set_num_threads(default_threads)
    Wb = W16.to(torch.bfloat16)
    ms = bench_cpu(lambda: F.linear(h16.to(torch.bfloat16), Wb))
    rows.append((f"bf16 F.linear, {default_threads} threads", ms, nbytes16 / ms / 1e6))
    del Wb
    # INT8 weight-only, per-row absmax scale (0.62 GB)
    scale = (W16.float().abs().amax(1) / 127.0).clamp(min=1e-8)
    W8 = torch.empty(V, H, dtype=torch.int8)
    for r in range(0, V, 8192):
        W8[r:r + 8192] = torch.round(W16[r:r + 8192].float() / scale[r:r + 8192, None]).clamp(-127, 127).to(torch.int8)
    int8_ms = None
    try:
        hb = h16.view(1, H).to(torch.bfloat16)
        sb = scale.to(torch.bfloat16)
        torch.ops.aten._weight_int8pack_mm(hb, W8, sb)
        int8_ms = bench_cpu(lambda: torch.ops.aten._weight_int8pack_mm(hb, W8, sb))
        rows.append(("int8 _weight_int8pack_mm (bf16 act)", int8_ms, W8.numel() / int8_ms / 1e6))
    except Exception as e:
        rows.append((f"int8 _weight_int8pack_mm: unavailable ({type(e).__name__})", float("nan"), float("nan")))
    results["lm_head_bench"] = [{"variant": r[0], "ms": r[1], "GBps": r[2]} for r in rows]

    # Top-1 parity INT8 vs FP16 on held-out hidden states (4 domains x 128 positions)
    from calib_dataset import load_calibration
    data = load_calibration(tok, verbose=False)
    ids = data["heldout"][::8, :128]
    hs = []
    for i in range(ids.shape[0]):
        x = model.model.embed_tokens(ids[i:i + 1])
        hs.append(model.model(inputs_embeds=x, use_cache=False).last_hidden_state[0].float().cpu())
    Hh = torch.cat(hs)                                  # [512, 4096]
    # logits are computed in vocab chunks to avoid a 2.5 GB fp32 copy of the head
    top_fp16 = torch.empty(Hh.shape[0], dtype=torch.long)
    top_int8 = torch.empty_like(top_fp16)
    best16 = torch.full((Hh.shape[0],), -float("inf"))
    best8 = best16.clone()
    max_rel = 0.0
    for r in range(0, V, 16384):
        w = W16[r:r + 16384].float()
        l16 = Hh @ w.T
        l8 = (Hh @ W8[r:r + 16384].float().T) * scale[r:r + 16384]
        max_rel = max(max_rel, ((l8 - l16).abs().max() / l16.abs().max()).item())
        v16, i16 = l16.max(1)
        v8, i8 = l8.max(1)
        m16, m8 = v16 > best16, v8 > best8
        best16 = torch.where(m16, v16, best16)
        top_fp16 = torch.where(m16, i16 + r, top_fp16)
        best8 = torch.where(m8, v8, best8)
        top_int8 = torch.where(m8, i8 + r, top_int8)
    parity = (top_fp16 == top_int8).float().mean().item() * 100
    results["int8_lm_head_top1_parity_pct"] = parity
    results["int8_lm_head_max_rel_logit_err"] = max_rel
    return rows, parity, max_rel, Hh.shape[0]


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", default="./qwen3-8b-nf4-hadamard")
    ap.add_argument("--skip-candidates", action="store_true")
    ap.add_argument("--json-out", default="logs/profile_nf4_decode.json")
    args = ap.parse_args()

    model, tok = load_nf4_model(args.checkpoint_dir, verbose=False)
    install_instrumentation(model)
    print(f"Profiling {args.checkpoint_dir}: {WARMUP} warmup + {STEPS} measured decode steps, "
          f"prompt '{PROMPT[:40]}...', torch threads {torch.get_num_threads()}")

    # A. no stage syncs at all -> true end-to-end ms/token (as generate() runs it)
    _, wall_nosync, *_ = run_pass(model, tok, "off", sync=False)
    # A. clean stage breakdown (boundary syncs)
    stA, wallA, _, context, logits, walls = run_pass(model, tok, "off", sync=True)
    # B. host-side exclusive time per category
    _, wallB, *_ = run_pass(model, tok, "cpu", sync=True)
    cpu_excl = {k: v / STEPS * 1e3 for k, v in CPU_EXCL.items()}
    calls = {k: v / STEPS for k, v in CPU_CALLS.items()}
    # C. GPU kernels per category
    _, wallC, prof, *_ = run_pass(model, tok, "prof", sync=True)
    gpu = gpu_kernel_breakdown(prof)

    res = {"wall_ms_per_token_nosync": wall_nosync, "stage_ms": stA, "wall_ms_clean": wallA,
           "cpu_excl_ms": cpu_excl, "calls_per_token": calls, "gpu_kernel_ms": gpu}

    print("\n" + "=" * 100)
    print(f"END-TO-END: {wall_nosync:.1f} ms/token ({1e3 / wall_nosync:.2f} tok/s) without instrumentation | "
          f"{wallA:.1f} ms/token with stage syncs (A)")
    print("=" * 100)
    print("\n[A] Stage breakdown (boundary syncs; each stage charged its own GPU time)")
    tot = sum(stA.values())
    for k, v in sorted(stA.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<28} {v:8.2f} ms  {v / tot * 100:5.1f}%  {bar(v / tot * 100)}")
    print(f"  {'(sum)':<28} {tot:8.2f} ms  + detokenize/loop {wallA - tot:.2f} ms")

    fwd = stA["gpu.forward(36 blocks)"]
    order = ["gpu.nf4.qkv", "gpu.nf4.o", "gpu.nf4.gate_up", "gpu.nf4.down", "gpu.attn.sdpa", "gpu.kv_cache_update",
             "gpu.rope_apply", "gpu.rotary_emb(cos/sin)", "gpu.rmsnorm", "gpu.attn.reshape_split_misc",
             "gpu.mlp.misc", "gpu.layer.residual_dispatch", "gpu.model.mask_cache_setup",
             "gpu.forward(36 blocks)"]
    gpu_fwd_total = sum(gpu.get(k, 0.0) for k in order)
    host_fwd_total = sum(cpu_excl.get(k, 0.0) for k in order)
    print(f"\n[B+C] Inside gpu.forward ({fwd:.2f} ms/token in A): host = Python+launch time (exclusive), "
          f"GPU = kernel time")
    print(f"  {'category':<30}{'calls/tok':>10}{'host ms':>10}{'GPU ms':>10}   GPU share of forward")
    for k in order:
        g = gpu.get(k, 0.0)
        print(f"  {k:<30}{calls.get(k, 0):>10.0f}{cpu_excl.get(k, 0.0):>10.2f}{g:>10.2f}   {bar(g / fwd * 100, 24)} {g / fwd * 100:5.1f}%")
    print(f"  {'TOTAL':<30}{sum(calls.get(k, 0) for k in order):>10.0f}{host_fwd_total:>10.2f}{gpu_fwd_total:>10.2f}")
    idle = fwd - gpu_fwd_total
    print(f"  GPU idle inside forward: {idle:.2f} ms/token ({idle / fwd * 100:.0f}% of the forward) -> "
          f"{'HOST-BOUND (Python/launch overhead)' if host_fwd_total > gpu_fwd_total else 'GPU-bound'}")
    print(f"  (host times measured with hooks: ~{sum(calls.get(k, 0) for k in order) * 1.5e-3:.1f} ms/token of that is "
          f"hook overhead; B wall {wallB:.1f} vs A {wallA:.1f} ms)")
    other = {k: v for k, v in gpu.items() if k not in order}
    if other:
        print("  GPU kernels outside the forward: " + ", ".join(f"{k} {v:.2f} ms" for k, v in sorted(other.items())))

    if not args.skip_candidates:
        print("\n[Candidates - measurement only]")
        ev = eval_style_rep_penalty(logits, context)
        print(f"  eval_nf4.py per-token Python rep-penalty loop ({len(set(context))} distinct ctx tokens): {ev:.1f} ms/token "
              f"vs vectorized {stA['sample.rep_penalty']:.2f} ms  (same math)")
        res["eval_style_rep_penalty_ms"] = ev
        rows, parity, max_rel, npos = lm_head_candidates(model, tok, res)
        print(f"  CPU lm_head GEMV [151936 x 4096] (DDR4-3200 dual-channel peak {DDR_PEAK_GBPS} GB/s):")
        for name, ms, gbps in rows:
            print(f"    {name:<40} {ms:8.2f} ms  {gbps:6.1f} GB/s")
        print(f"  INT8 per-row lm_head vs FP16: top-1 parity {parity:.2f}% on {npos} held-out positions "
              f"(max rel logit err {max_rel:.2e})")

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    json.dump(res, open(args.json_out, "w"), indent=2, default=float)
    print(f"\nSaved {args.json_out}")


if __name__ == "__main__":
    main()
