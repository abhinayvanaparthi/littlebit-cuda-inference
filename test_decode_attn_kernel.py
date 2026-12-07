"""
test_decode_attn_kernel.py - cuda_decode_attn vs PyTorch fp32 math SDPA (the eager path's numerics).

Checks lengths around the 64-key piece boundaries and up to 2048, the share of fp16 outputs that are bit-equal
to the reference, the memory-efficient SDPA kernel's error for contrast, CUDA-graph replay at changing positions,
and latency. Run:  .\\run_with_msvc.bat test_decode_attn_kernel.py
"""
import time

import torch
import torch.nn.functional as F

from cuda_decode_attn_ops import DecodeAttnWorkspace, decode_attention, decode_attention_ref

H, KV, D, MAXL = 32, 8, 128, 2048
SCALE = D ** -0.5


def main():
    torch.manual_seed(0)
    dev = "cuda:0"
    # realistic-ish magnitudes: post-RMSNorm q/k (unit scale) plus a few large "sink" keys
    k = torch.randn(1, KV, MAXL, D, device=dev).half()
    k[:, :, 0] *= 4
    v = torch.randn(1, KV, MAXL, D, device=dev).half()
    ws = DecodeAttnWorkspace(H, MAXL)
    pos = torch.zeros(1, dtype=torch.long, device=dev)
    ok = True
    print(f"{'len':>5} {'max|err| kernel':>16} {'bit-equal':>10} {'max|err| mem-eff':>17}")
    for length in (1, 2, 63, 64, 65, 127, 128, 129, 300, 512, 1000, 1024, 1500, 2047, 2048):
        q = (torch.randn(1, H, 1, D, device=dev) * 1.5).half()
        pos.fill_(length - 1)
        out = decode_attention(q, k, v, pos, ws, SCALE)
        ref = decode_attention_ref(q, k, v, length, SCALE)
        err = (out.float() - ref.float()).abs().max().item()
        eq = (out == ref).float().mean().item()
        mask = (torch.arange(length, device=dev) >= 0).view(1, 1, 1, length)
        me = F.scaled_dot_product_attention(q.view(1, KV, H // KV, D), k[:, :, :length], v[:, :, :length],
                                            attn_mask=mask, scale=SCALE).reshape(H, D)
        me_err = (me.float() - ref.float()).abs().max().item()
        print(f"{length:5d} {err:16.2e} {eq:10.4f} {me_err:17.2e}")
        ok &= err <= 2e-3                         # <= 1 fp16 ulp at |out| < 2
    # CUDA graph: one capture, replay at changing positions
    q = torch.randn(1, H, 1, D, device=dev).half()
    pos.fill_(10)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        decode_attention(q, k, v, pos, ws, SCALE)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = decode_attention(q, k, v, pos, ws, SCALE)
    for length in (5, 700, 64, 2048):
        pos.fill_(length - 1)
        g.replay()
        e = (gout.float() - decode_attention_ref(q, k, v, length, SCALE).float()).abs().max().item()
        print(f"graph replay len {length:4d}: max|err| {e:.2e}")
        ok &= e <= 2e-3
    # latency (per layer call; 36 per token)
    for length in (32, 512, 1024, 2048):
        pos.fill_(length - 1)
        for _ in range(10):
            decode_attention(q, k, v, pos, ws, SCALE)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            decode_attention(q, k, v, pos, ws, SCALE)
        torch.cuda.synchronize()
        t_k = (time.perf_counter() - t0) / 200 * 1e6
        L = 256 if length <= 256 else (1024 if length <= 1024 else 2048)
        mask = (torch.arange(L, device=dev) < length).view(1, 1, 1, L)
        qq = q.view(1, KV, H // KV, D)
        for _ in range(10):
            F.scaled_dot_product_attention(qq, k[:, :, :L], v[:, :, :L], attn_mask=mask, scale=SCALE)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            F.scaled_dot_product_attention(qq, k[:, :, :L], v[:, :, :L], attn_mask=mask, scale=SCALE)
        torch.cuda.synchronize()
        t_m = (time.perf_counter() - t0) / 200 * 1e6
        print(f"latency len {length:4d}: kernel {t_k:6.1f} us   mem-efficient over {L} slots {t_m:6.1f} us  (eager launch incl.)")
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
