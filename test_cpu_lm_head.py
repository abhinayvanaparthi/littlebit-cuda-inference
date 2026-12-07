"""
test_cpu_lm_head.py - cpu_lm_head.cpp INT8 scout kernel + TwoStageCPUHead on the real lm_head (151936 x 4096).

  * CPUID / OS SIMD support and the ISA the kernel dispatches to
  * every supported ISA (avx512 / avx2 / scalar) vs an fp64 reference of the dequantized INT8 GEMV
  * Stage B: the K re-scored logits are bit-identical to the FP16 head (torch F.linear) on the same rows
  * latency: FP16 head, scout per ISA and thread count, topk, re-score, full two-stage forward
Run:  .\\run_with_msvc.bat test_cpu_lm_head.py
"""
import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

from cpu_lm_head_ops import TwoStageCPUHead, get_head_ext

CKPT = "./qwen3-8b-nf4-hadamard"


def load_head():
    wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
    with safe_open(os.path.join(CKPT, wm["lm_head.weight"]), framework="pt", device="cpu") as f:
        return f.get_tensor("lm_head.weight").to(torch.float16).contiguous()


def bench(fn, n=20):
    for _ in range(3):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1e3


def main():
    torch.manual_seed(0)
    ext = get_head_ext()
    feats = ext.cpu_features()
    print("CPU features:", feats)
    W = load_head()
    head = TwoStageCPUHead(W, topk=512)
    print(f"quantize: {head.quantize_s:.1f}s; RAM fp16 {W.numel() * 2 / 2**30:.2f} GiB + int8 "
          f"{head.q.numel() / 2**30:.2f} GiB + scales {head.scale.numel() * 4 / 2**20:.2f} MiB")
    ok = True
    v, d = W.shape
    # hidden states with the scale of Qwen3's final-norm output (a few large channels)
    hs = []
    for i in range(4):
        h = torch.randn(1, d) * (0.5 + i)
        h[0, torch.randint(0, d, (8,))] *= 20
        hs.append(h.half())

    # ---- kernel correctness per ISA ----
    isas = [i for i in (2, 1, 0) if i <= feats["isa_id"]]
    deq = None
    for h16 in hs[:2]:
        hf = h16.reshape(-1).float()
        ref = torch.empty(v, dtype=torch.float64)
        for s in range(0, v, 16384):                          # fp64 reference of the dequantized GEMV
            ref[s:s + 16384] = (head.q[s:s + 16384].double() @ hf.double()) * head.scale[s:s + 16384].double()
        for isa in isas:
            out = torch.empty(v, dtype=torch.float32)
            ext.int8_gemv(head.q, head.scale, hf, out, 0, head.idx, None, isa, 6, 0)
            err = (out.double() - ref).abs()
            rel = (err / ref.abs().clamp_min(1.0)).max().item()
            print(f"  isa {['scalar', 'avx2', 'avx512'][isa]:6s}: max|err| vs fp64 {err.max().item():.2e} (rel {rel:.2e})")
            ok &= rel < 1e-4

    # ---- Stage B exactness + scout error vs the FP16 head ----
    for k in (256, 512):
        head.topk = k
        for h16 in hs:
            full = F.linear(h16, W)[0]
            got = head(h16.view(1, 1, d)).view(-1)
            idx = head.idx.clone()
            ok &= set(idx.tolist()) == set(torch.topk(head.approx, k).indices.tolist())   # fused selection
            same = torch.equal(got[idx], full[idx])
            top1 = int(full.float().argmax()) in set(idx.tolist())
            ok &= same and top1 and int(got.float().argmax()) == int(full.float().argmax())
            tail = torch.ones(v, dtype=torch.bool)
            tail[idx] = False
            # kernel fp16 copy == torch .half(); tail mass == fp64 reference
            half_ok = torch.equal(head.out16[tail], head.approx.half()[tail])
            mixed = head.approx.double().clone()
            mixed[idx] = full[idx].double()
            pr = torch.softmax(mixed, 0)
            ref_tail = pr[tail].sum().item()
            tail_ok = abs(head.last_tail - ref_tail) <= 1e-6 + 1e-3 * ref_tail
            ok &= half_ok and tail_ok
            print(f"         kernel fp16 copy == torch .half(): {half_ok}; tail mass {head.last_tail:.3e} "
                  f"(fp64 ref {ref_tail:.3e})")
            terr = (got.float() - full.float()).abs()[tail]
            print(f"  K={k}: re-scored rows bit-identical={same}, exact top-1 in K={top1}, argmax equal="
                  f"{int(got.float().argmax()) == int(full.float().argmax())}, scout |err| on the rest: "
                  f"max {terr.max().item():.3f} mean {terr.mean().item():.4f}")

    # ---- latency ----
    h16 = hs[1]
    hf = h16.reshape(-1).float()
    print(f"\nFP16 head F.linear:             {bench(lambda: F.linear(h16, W)):6.2f} ms")
    out = torch.empty(v, dtype=torch.float32)
    for isa in isas:
        for th, pf in ((6, 0), (12, 0), (6, 1), (6, 2), (6, 4)):
            if isa == 0 and (th, pf) != (12, 0):
                continue
            ms = bench(lambda: ext.int8_gemv(head.q, head.scale, hf, out, 0, head.idx, None, isa, th, pf), n=5 if isa == 0 else 30)
            print(f"scout {['scalar', 'avx2', 'avx512'][isa]:6s} {th:2d} thr prefetch {pf}: {ms:6.2f} ms  "
                  f"({head.q.numel() / ms / 1e6:.1f} GB/s)")
    for k in (256, 512):
        idx = torch.empty(k, dtype=torch.long)
        print(f"torch.topk K={k}:              {bench(lambda: torch.topk(out, k, sorted=False)):6.3f} ms")
        print(f"scout + fused top-K K={k}:     {bench(lambda: ext.int8_gemv(head.q, head.scale, hf, out, k, idx, None, -1, 6, 0), n=30):6.2f} ms")
        print(f"re-score K={k}:                {bench(lambda: F.linear(h16, W.index_select(0, idx))):6.3f} ms")
    h_dev = h16.view(1, 1, d).cuda()
    head.threads = 6
    for k in (256, 512):
        head.topk = k
        head.reset_stats()
        ms = bench(lambda: head(h_dev), n=30)
        st = head.mean_stats()
        print(f"two-stage forward K={k}:       {ms:6.2f} ms  (d2h {st['d2h_ms']:.2f}, scout+top-K "
              f"{st['scout_ms']:.2f}, re-score+merge {st['rescore_ms']:.2f})")
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
