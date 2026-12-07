"""
test_kv_q8.py - unit test of the INT8 (Q8) KV cache kernels in cuda_decode_attn.cu.

  1. kv_store_q8 == quantize_kv_ref bit for bit (codes and fp16 scales), incl. an all-zero head; slots outside
     pos..pos+n-1 untouched.
  2. decode_attention on the q8 cache vs fp32 math SDPA on the dequantized cache (the kernel's own numerics),
     and the fp16-cache kernel vs fp32 SDPA (unchanged path), across lengths that cross 64-key pieces.
  3. Quantization error of the format itself on Qwen-like K/V (relative L2 error per vector).
  4. Latency: fp16 vs q8 attention at several live lengths for a 4096-slot cache.

Run:  .\\run_with_msvc.bat test_kv_q8.py
"""
import time

import torch

from cuda_decode_attn_ops import (DecodeAttnWorkspace, decode_attention, decode_attention_ref, dequantize_kv,
                                  fwht128, kv_store_q8, prep_keys_ref, quantize_kv_ref)
from cuda_nf4_hadamard_ops import sylvester_hadamard

dev = "cuda:0"
H, KV, D = 32, 8, 128
torch.manual_seed(0)
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")


print("1. kv_store_q8 vs reference")
L = 256
kq = torch.full((1, KV, L, D), 99, dtype=torch.int8, device=dev)
vq = torch.full_like(kq, 99)
ks = torch.full((1, KV, L), 7.0, dtype=torch.float16, device=dev)
vs = torch.full_like(ks, 7.0)
k = (torch.randn(1, KV, 37, D, device=dev) * 3).half()
v = (torch.randn(1, KV, 37, D, device=dev) * 0.2).half()
k[0, 3, 5] = 0
k[0, 2, 7, 11] = 40.0                                 # outlier channel
pos = torch.tensor([100], device=dev)
kv_store_q8(k, v, kq, ks, vq, vs, pos)
rk, rks = quantize_kv_ref(k)
rv, rvs = quantize_kv_ref(v)
check("K codes/scales exact", torch.equal(kq[:, :, 100:137], rk) and torch.equal(ks[:, :, 100:137], rks))
check("V codes/scales exact", torch.equal(vq[:, :, 100:137], rv) and torch.equal(vs[:, :, 100:137], rvs))
check("zero head -> scale 0, codes 0", ks[0, 3, 105].item() == 0 and kq[0, 3, 105].abs().max().item() == 0)
check("other slots untouched", (kq[:, :, :100] == 99).all().item() and (kq[:, :, 137:] == 99).all().item()
      and (ks[:, :, :100] == 7).all().item())
# non-contiguous input (transpose view, as produced by the decoder) gives the same result
kt = k.transpose(1, 2).contiguous().transpose(1, 2)
kq2, vq2, ks2, vs2 = kq.clone(), vq.clone(), ks.clone(), vs.clone()
kv_store_q8(kt, v, kq2, ks2, vq2, vs2, pos)
check("strided input", torch.equal(kq2, kq) and torch.equal(ks2, ks))
# centered + Hadamard-rotated keys (the decoder's Q8 key format)
x = torch.randn(64, 128, device=dev)
check("fwht128 == x @ H128 (fp32 tolerance), involution",
      torch.allclose(fwht128(x), x @ sylvester_hadamard().to(dev), atol=1e-5) and
      torch.allclose(fwht128(fwht128(x)), x, atol=1e-5))
mu = (torch.randn(KV, D, device=dev) * 2).float()
kv_store_q8(k, v, kq, ks, vq, vs, pos, mu, rot_k=True)
rk, rks = quantize_kv_ref(prep_keys_ref(k, mu))
check("centered+rotated K codes/scales exact", torch.equal(kq[:, :, 100:137], rk) and torch.equal(ks[:, :, 100:137], rks))
check("V unaffected by k_center/rot", torch.equal(vq[:, :, 100:137], rv) and torch.equal(vs[:, :, 100:137], rvs))

print("2. decode attention")
L = 1024
ws = DecodeAttnWorkspace(H, L, dev)
kf = (torch.randn(1, KV, L, D, device=dev)).half()
vf = (torch.randn(1, KV, L, D, device=dev)).half()
kq, ks = quantize_kv_ref(kf)
vq, vs = quantize_kv_ref(vf)
kd, vd = dequantize_kv(kq, ks), dequantize_kv(vq, vs)
scale = D ** -0.5
worst16, worst8 = 0.0, 0.0
for length in (1, 2, 63, 64, 65, 200, 513, 1024):
    q = (torch.randn(1, H, 1, D, device=dev) * 2).half()
    p = torch.tensor([length - 1], device=dev)
    o16 = decode_attention(q, kf, vf, p, ws, scale)
    o8 = decode_attention(q, kq, vq, p, ws, scale, ks, vs)
    r16 = decode_attention_ref(q, kf, vf, length, scale).float()
    r8 = decode_attention_ref(q, kd, vd, length, scale).float()
    worst16 = max(worst16, (o16.float() - r16).abs().max().item())
    worst8 = max(worst8, (o8.float() - r8).abs().max().item())
check("fp16 cache vs fp32 SDPA", worst16 <= 2e-3, f"max|diff| {worst16:.2e} (fp16 output rounding)")
check("q8 cache vs fp32 SDPA on dequantized cache", worst8 <= 2e-3, f"max|diff| {worst8:.2e}")
# rotated / centered keys. (a) kernel with rot_q == fp32 SDPA on (H q, dequantized rotated cache);
# (b) the transform itself is exact: SDPA(H q, H (k - mu)) == SDPA(q, k) in fp32 (no quantization)
mu = (torch.randn(KV, D, device=dev) * 3).float()
kqr, ksr = quantize_kv_ref(prep_keys_ref(kf, mu))
kdr = dequantize_kv(kqr, ksr)
worst_a, worst_b = 0.0, 0.0
for length in (1, 65, 700, 1024):
    q = (torch.randn(1, H, 1, D, device=dev) * 2).half()
    p = torch.tensor([length - 1], device=dev)
    o = decode_attention(q, kqr, vq, p, ws, scale, ksr, vs, rot_q=True)
    ref = decode_attention_ref(fwht128(q.float()), kdr, vd, length, scale).float()
    worst_a = max(worst_a, (o.float() - ref).abs().max().item())
    exact = decode_attention_ref(q, kf, vf, length, scale).float()
    trans = decode_attention_ref(fwht128(q.float()), prep_keys_ref(kf, mu), vf, length, scale).float()
    worst_b = max(worst_b, (trans - exact).abs().max().item())
check("q8 + rot_q vs fp32 SDPA on (H q, dequantized rotated cache)", worst_a <= 2e-3, f"max|diff| {worst_a:.2e}")
check("centering + rotation exact for attention (fp32, no quantization)", worst_b <= 2e-3,
      f"max|diff| {worst_b:.2e} (fp16 output rounding)")

print("3. format error on Qwen-like vectors (relative L2 per head vector)")
for name, x in (("gaussian", torch.randn(4096, D, device=dev)),
                ("outlier channels", torch.randn(4096, D, device=dev) * (1 + 15 * (torch.arange(D, device=dev) % 37 == 0)))):
    x = x.half()
    qx, sx = quantize_kv_ref(x)
    e = (dequantize_kv(qx, sx) - x.float()).norm(dim=-1) / x.float().norm(dim=-1)
    print(f"  {name:18s} mean {e.mean().item():.2e}  max {e.max().item():.2e}")

print("4. latency (4096-slot cache, 32 query heads)")
L = 4096
ws = DecodeAttnWorkspace(H, L, dev)
kf = torch.randn(1, KV, L, D, device=dev).half()
vf = torch.randn(1, KV, L, D, device=dev).half()
kq, ks = quantize_kv_ref(kf)
vq, vs = quantize_kv_ref(vf)
q = torch.randn(1, H, 1, D, device=dev).half()
def graph_time(fn, reps=50):
    """CUDA graph of 36 calls (one per layer), replayed: time per call without eager launch overhead."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(36):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3          # ms per 36 calls


for length in (128, 1024, 2048, 4096):
    p = torch.tensor([length - 1], device=dev)
    t16 = graph_time(lambda: decode_attention(q, kf, vf, p, ws, scale))
    t8 = graph_time(lambda: decode_attention(q, kq, vq, p, ws, scale, ks, vs, rot_q=True))
    print(f"  len {length:5d}: 36 layers fp16 {t16:.2f} ms, q8 {t8:.2f} ms")
st = torch.zeros(1, KV, 1, D, device=dev).half()
p = torch.tensor([5], device=dev)
mu = torch.zeros(KV, D, device=dev)
print(f"  kv_store_q8 (1 token) x36: {graph_time(lambda: kv_store_q8(st, st, kq, ks, vq, vs, p, mu, True)):.3f} ms; "
      f"fp16 index_copy_ x72: {2 * graph_time(lambda: kf.index_copy_(2, p, st)):.3f} ms")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
