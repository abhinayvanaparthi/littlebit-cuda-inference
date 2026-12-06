"""
test_nf4_kernel.py - Strict unit test + latency benchmark for the fused Hadamard + NF4 CUDA kernel.

1) Correctness: kernel vs exact FP32 PyTorch math (rht_ref + dequant_ref) for all 4 fused Qwen3-8B
   projections, decode (M=1) and prefill (M = 2..128), plain and SwiGLU modes.
   Pass criterion per case: max_abs_err <= 1e-3 * max|ref| + fp16 output rounding (2^-11 * max|ref|).
2) Latency: one decoder layer's linear work at decode (M=1) and prefill (M=64):
     Stage 3 : 7 x Int2GroupLinear (G=16) + SiLU*mul         = 8 launches
     Stage 4 : qkv + o_proj + gate_up(SwiGLU) + down_proj    = 4 launches (Hadamard fused in)
Run:  .\\run_with_msvc.bat test_nf4_kernel.py
"""

import sys
import time

import torch
import torch.nn.functional as F

from cuda_nf4_hadamard_ops import (NF4_LEVELS, get_ext, linear_ref, pack_nf4, random_signs)

DEV = "cuda:0"
H, I, Q, KV = 4096, 12288, 4096, 1024
CASES = [  # name, K, rows, mode
    ("qkv_proj", H, Q + 2 * KV, 0),
    ("o_proj", Q, H, 0),
    ("gate_up(swiglu)", H, 2 * I, 1),
    ("down_proj", I, H, 0),
]


def make_weights(K, rows, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    codes = torch.randint(0, 16, (rows, K), generator=g, device=DEV)
    scales = (torch.rand(rows, K // 128, generator=g, device=DEV) * 0.04 + 0.01).half()
    signs = random_signs(K, seed).to(DEV).half()
    return pack_nf4(codes), scales, signs


@torch.no_grad()
def correctness():
    ext = get_ext()
    lut = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=DEV)
    ok_all = True
    print(f"{'case':<17}{'M':>5} {'max_abs_err':>12} {'max|ref|':>10} {'rel':>9}  verdict")
    worst = 0.0
    for name, K, rows, mode in CASES:
        qw, sc, sg = make_weights(K, rows, hash(name) % 1000)
        for M in (1, 2, 3, 4, 5, 8, 17, 64, 128):
            x = torch.randn(M, K, device=DEV).half()
            y = ext.nf4_hadamard_linear(x, qw, sc, sg, lut, mode).float()
            ref = linear_ref(x, qw, sc, sg, lut, mode)
            err = (y - ref).abs().max().item()
            mag = ref.abs().max().item()
            tol = 1e-3 * mag + mag * 2 ** -11
            ok = err <= tol and torch.isfinite(y).all().item()
            ok_all &= ok
            worst = max(worst, err / mag)
            if M in (1, 8, 128) or not ok:
                print(f"{name:<17}{M:>5} {err:12.3e} {mag:10.3f} {err / mag:9.2e}  {'PASS' if ok else 'FAIL'}")
    # 3-D input + non-multiple-of-8 token count through the module path
    x3 = torch.randn(2, 7, H, device=DEV).half()
    qw, sc, sg = make_weights(H, Q + 2 * KV, 7)
    y3 = ext.nf4_hadamard_linear(x3, qw, sc, sg, lut, 0).float()
    e3 = (y3 - linear_ref(x3, qw, sc, sg, lut, 0)).abs().max().item()
    print(f"{'3-D [2,7,4096]':<17}{14:>5} {e3:12.3e}")
    print(f"worst relative error across all cases: {worst:.2e}")
    return ok_all


def time_fn(fn, iters=300, warm=30):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


@torch.no_grad()
def latency():
    from cuda_int2_group_ops import unpack_int2_group_gemv
    ext = get_ext()
    lut = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=DEV)
    nf4 = {n: make_weights(K, rows, i) + (mode,) for i, (n, K, rows, mode) in enumerate(CASES)}
    # Stage 3 INT2 G=16 layer (random packed weights, correct shapes)
    s3 = {}
    for n, (K, N) in {"q": (H, Q), "k": (H, KV), "v": (H, KV), "o": (Q, H),
                      "gate": (H, I), "up": (H, I), "down": (I, H)}.items():
        s3[n] = (torch.randint(-2 ** 31, 2 ** 31 - 1, (N, K // 16), dtype=torch.int32, device=DEV),
                 (torch.rand(N, K // 16, device=DEV) * 0.01).half(), (torch.rand(N, K // 16, device=DEV) * -0.01).half())

    def stage3_layer(xh, xq, xi):
        for n in ("q", "k", "v"):
            unpack_int2_group_gemv(xh, *s3[n], 16)
        unpack_int2_group_gemv(xq, *s3["o"], 16)
        g = unpack_int2_group_gemv(xh, *s3["gate"], 16)
        u = unpack_int2_group_gemv(xh, *s3["up"], 16)
        a = F.silu(g) * u
        unpack_int2_group_gemv(a, *s3["down"], 16)

    def stage4_layer(xh, xq, xi):
        ext.nf4_hadamard_linear(xh, *nf4["qkv_proj"][:3], lut, 0)
        ext.nf4_hadamard_linear(xq, *nf4["o_proj"][:3], lut, 0)
        a = ext.nf4_hadamard_linear(xh, *nf4["gate_up(swiglu)"][:3], lut, 1)
        ext.nf4_hadamard_linear(a, *nf4["down_proj"][:3], lut, 0)

    n_w = (Q + 2 * KV) * H + Q * H + 2 * I * H + H * I
    bytes3, bytes4 = n_w * 4.0 / 8, n_w * 4.125 / 8
    print(f"\nPer-layer linear latency (random weights, Qwen3-8B shapes), CUDA events, mean of 300 runs")
    print(f"{'':<34}{'Stage 3 INT2 G16':>18}{'Stage 4 NF4+RHT':>18}{'speedup':>9}")
    res = {}
    for M in (1, 64):
        xh = torch.randn(M, H, device=DEV).half()
        xq = torch.randn(M, Q, device=DEV).half()
        xi = torch.randn(M, I, device=DEV).half()
        t3 = time_fn(lambda: stage3_layer(xh, xq, xi))
        t4 = time_fn(lambda: stage4_layer(xh, xq, xi))
        res[M] = (t3, t4)
        label = "decode M=1  (ms/layer)" if M == 1 else "prefill M=64 (ms/layer)"
        print(f"{label:<34}{t3:18.3f}{t4:18.3f}{t3 / t4:8.2f}x")
        if M == 1:
            print(f"{'  effective weight bandwidth GB/s':<34}{bytes3 / t3 / 1e6:18.1f}{bytes4 / t4 / 1e6:18.1f}")
            print(f"{'  x36 layers (ms/token, linears)':<34}{36 * t3:18.2f}{36 * t4:18.2f}")
    print(f"{'  launches per layer / per token':<34}{'8 / 288':>18}{'4 / 144':>18}")
    return res


if __name__ == "__main__":
    print(torch.cuda.get_device_name(0))
    t = time.perf_counter()
    get_ext()
    print(f"extension ready in {time.perf_counter() - t:.1f}s")
    ok = correctness()
    print("CORRECTNESS:", "ALL PASS" if ok else "FAILURES")
    latency()
    sys.exit(0 if ok else 1)
