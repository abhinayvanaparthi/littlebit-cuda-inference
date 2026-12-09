"""
test_kv_q8.py - unit test of the INT8 (Q8) KV cache kernels in cuda_decode_attn.cu (token-major record cache).

  1. kv_store_q8 == quantize_kv_ref bit for bit (codes and fp16 scales), incl. an all-zero head; slots outside
     pos..pos+n-1 untouched; the mapped pinned host mirror receives the same bytes (--kv-offload pinned).
  2. decode_attention_q8 on the record cache vs fp32 math SDPA on the dequantized cache (the kernel's own numerics),
     and the fp16-cache kernel vs fp32 SDPA (unchanged path), across lengths that cross 64-key pieces.
  3. Quantization error of the format itself on Qwen-like K/V (relative L2 error per vector).
  4. Latency: fp16 vs q8 attention at several live lengths for a 4096-slot cache; q8 in a 16384-slot cache
     (the pinned-RAM default: empty 64-key pieces exit at once).

Run:  .\\run_with_msvc.bat test_kv_q8.py
"""
import time

import torch

from cuda_decode_attn_ops import (DecodeAttnWorkspace, decode_attention, decode_attention_q8, decode_attention_q8_ptr,
                                  decode_attention_ref, dequantize_kv, fwht128, kv_store_q8, kv_store_q8_ptr,
                                  new_q8_cache, prep_keys_ref, q8_views, quantize_kv_ref)
from cuda_kv_offload_ops import alloc_pinned, get_offload_ext
from cuda_nf4_hadamard_ops import sylvester_hadamard

dev = "cuda:0"
H, KV, D = 32, 8, 128
torch.manual_seed(0)
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")


def heads(t):
    """[L, kv, ...] record view -> [1, kv, L, ...] (the reference functions' layout)."""
    return t.transpose(0, 1).unsqueeze(0)


def pack(kq, ks, vq, vs):
    """Head-major reference tensors [1, kv, L, 128] / [1, kv, L] -> record cache [L, kv * 260]."""
    cache = new_q8_cache(kq.shape[2], KV, dev)
    a, b, c, d = q8_views(cache, KV)
    a.copy_(kq[0].transpose(0, 1)); b.copy_(vq[0].transpose(0, 1))
    c.copy_(ks[0].transpose(0, 1)); d.copy_(vs[0].transpose(0, 1))
    return cache


print("1. kv_store_q8 vs reference")
L = 256
cache = torch.full((L, KV * 260), 99, dtype=torch.uint8, device=dev)
kq, vq, ks, vs = q8_views(cache, KV)
k = (torch.randn(1, KV, 37, D, device=dev) * 3).half()
v = (torch.randn(1, KV, 37, D, device=dev) * 0.2).half()
k[0, 3, 5] = 0
k[0, 2, 7, 11] = 40.0                                 # outlier channel
pos = torch.tensor([100], device=dev)
before = cache.clone()
kv_store_q8(k, v, cache, pos)
rk, rks = quantize_kv_ref(k)
rv, rvs = quantize_kv_ref(v)
check("K codes/scales exact", torch.equal(heads(kq[100:137]), rk) and torch.equal(heads(ks[100:137]), rks))
check("V codes/scales exact", torch.equal(heads(vq[100:137]), rv) and torch.equal(heads(vs[100:137]), rvs))
check("zero head -> scale 0, codes 0", ks[105, 3].item() == 0 and kq[105, 3].abs().max().item() == 0)
check("other slots untouched", torch.equal(cache[:100], before[:100]) and torch.equal(cache[137:], before[137:]))
# non-contiguous input (transpose view, as produced by the decoder) gives the same result
kt = k.transpose(1, 2).contiguous().transpose(1, 2)
cache2 = before.clone()
kv_store_q8(kt, v, cache2, pos)
check("strided input", torch.equal(cache2, cache))
# centered + Hadamard-rotated keys (the decoder's Q8 key format)
x = torch.randn(64, 128, device=dev)
check("fwht128 == x @ H128 (fp32 tolerance), involution",
      torch.allclose(fwht128(x), x @ sylvester_hadamard().to(dev), atol=1e-5) and
      torch.allclose(fwht128(fwht128(x)), x, atol=1e-5))
mu = (torch.randn(KV, D, device=dev) * 2).float()
kv_store_q8(k, v, cache, pos, mu, rot_k=True)
rk, rks = quantize_kv_ref(prep_keys_ref(k, mu))
check("centered+rotated K codes/scales exact", torch.equal(heads(kq[100:137]), rk) and torch.equal(heads(ks[100:137]), rks))
check("V unaffected by k_center/rot", torch.equal(heads(vq[100:137]), rv) and torch.equal(heads(vs[100:137]), rvs))
# mapped pinned host mirror (written through PCIe by the same launch)
host = alloc_pinned(L * KV * 260).view(L, KV * 260)
host.copy_(before.cpu())
cache3 = before.clone()
kv_store_q8(k, v, cache3, pos, mu, True, get_offload_ext().device_ptr(host))
torch.cuda.synchronize()
check("host mirror == GPU cache (all bytes)", torch.equal(host, cache3.cpu()) and torch.equal(cache3, cache))
# strided-view dequantization (prefill path) == dequantizing the head-major reference
check("q8_views dequant == reference", torch.equal(heads(dequantize_kv(kq[100:137], ks[100:137])).contiguous(),
                                                   dequantize_kv(rk, rks)))

print("2. decode attention")
L = 1024
ws = DecodeAttnWorkspace(H, L, dev)
kf = (torch.randn(1, KV, L, D, device=dev)).half()
vf = (torch.randn(1, KV, L, D, device=dev)).half()
kq, ks = quantize_kv_ref(kf)
vq, vs = quantize_kv_ref(vf)
c8 = pack(kq, ks, vq, vs)
kd, vd = dequantize_kv(kq, ks), dequantize_kv(vq, vs)
scale = D ** -0.5
worst16, worst8 = 0.0, 0.0
for length in (1, 2, 63, 64, 65, 200, 513, 1024):
    q = (torch.randn(1, H, 1, D, device=dev) * 2).half()
    p = torch.tensor([length - 1], device=dev)
    o16 = decode_attention(q, kf, vf, p, ws, scale)
    o8 = decode_attention_q8(q, c8, p, ws, scale)
    r16 = decode_attention_ref(q, kf, vf, length, scale).float()
    r8 = decode_attention_ref(q, kd, vd, length, scale).float()
    worst16 = max(worst16, (o16.float() - r16).abs().max().item())
    worst8 = max(worst8, (o8.float() - r8).abs().max().item())
check("fp16 cache vs fp32 SDPA", worst16 <= 2e-3, f"max|diff| {worst16:.2e} (fp16 output rounding)")
check("q8 cache vs fp32 SDPA on dequantized cache", worst8 <= 2e-3, f"max|diff| {worst8:.2e}")
# the same keys at slots 0..len-1 of a larger cache (unused slots hold garbage) give bit-identical outputs
big = torch.randint(0, 256, (4096, KV * 260), dtype=torch.uint8, device=dev)
big[:L] = c8
ws_big = DecodeAttnWorkspace(H, 4096, dev)
same = True
for length in (1, 65, 700, 1024):
    q = (torch.randn(1, H, 1, D, device=dev) * 2).half()
    p = torch.tensor([length - 1], device=dev)
    same &= torch.equal(decode_attention_q8(q, c8, p, ws, scale, True), decode_attention_q8(q, big, p, ws_big, scale, True))
check("output independent of max_len and of slots >= len (bit-equal)", same)
# pointer-table variants (decode graph of the pinned-RAM cache): same bytes, same outputs
table = torch.tensor([c8.data_ptr(), big.data_ptr()], dtype=torch.int64, device=dev)
same = True
for length in (1, 65, 1024):
    q = (torch.randn(1, H, 1, D, device=dev) * 2).half()
    p = torch.tensor([length - 1], device=dev)
    ref = decode_attention_q8(q, c8, p, ws, scale, True)
    same &= torch.equal(decode_attention_q8_ptr(q, table[0:1], L, KV, p, ws, scale, True), ref)
    same &= torch.equal(decode_attention_q8_ptr(q, table[1:2], 4096, KV, p, ws_big, scale, True), ref)
cp = before.clone()
tp = torch.tensor([cp.data_ptr()], dtype=torch.int64, device=dev)
kv_store_q8_ptr(k, v, tp, torch.tensor([100], device=dev), mu, True)
cref = before.clone()
kv_store_q8(k, v, cref, torch.tensor([100], device=dev), mu, True)
check("pointer-table attention / store == direct (bit-equal)", same and torch.equal(cp, cref))
# rotated / centered keys. (a) kernel with rot_q == fp32 SDPA on (H q, dequantized rotated cache);
# (b) the transform itself is exact: SDPA(H q, H (k - mu)) == SDPA(q, k) in fp32 (no quantization)
mu = (torch.randn(KV, D, device=dev) * 3).float()
kqr, ksr = quantize_kv_ref(prep_keys_ref(kf, mu))
kdr = dequantize_kv(kqr, ksr)
cr = pack(kqr, ksr, vq, vs)
worst_a, worst_b = 0.0, 0.0
for length in (1, 65, 700, 1024):
    q = (torch.randn(1, H, 1, D, device=dev) * 2).half()
    p = torch.tensor([length - 1], device=dev)
    o = decode_attention_q8(q, cr, p, ws, scale, rot_q=True)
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


print("4. latency (32 query heads, 36 calls per graph)")
L = 4096
ws = DecodeAttnWorkspace(H, L, dev)
kf = torch.randn(1, KV, L, D, device=dev).half()
vf = torch.randn(1, KV, L, D, device=dev).half()
kq, ks = quantize_kv_ref(kf)
vq, vs = quantize_kv_ref(vf)
c8 = pack(kq, ks, vq, vs)
L2 = 16384
c16k = torch.randint(0, 256, (L2, KV * 260), dtype=torch.uint8, device=dev)
a_, b_, c_, d_ = q8_views(c16k, KV)
c_.fill_(0.01); d_.fill_(0.01)
ws16k = DecodeAttnWorkspace(H, L2, dev)
q = torch.randn(1, H, 1, D, device=dev).half()
for length in (128, 1024, 2048, 4096, 8192, 16384):
    p = torch.tensor([length - 1], device=dev)
    t16 = graph_time(lambda: decode_attention(q, kf, vf, p, ws, scale)) if length <= L else float("nan")
    t8 = graph_time(lambda: decode_attention_q8(q, c8, p, ws, scale, rot_q=True)) if length <= L else float("nan")
    t8b = graph_time(lambda: decode_attention_q8(q, c16k, p, ws16k, scale, rot_q=True))
    print(f"  len {length:5d}: 36 layers fp16 {t16:.2f} ms, q8 {t8:.2f} ms (4096-slot cache), q8 {t8b:.2f} ms (16384-slot)")
st = torch.zeros(1, KV, 1, D, device=dev).half()
p = torch.tensor([5], device=dev)
mu = torch.zeros(KV, D, device=dev)
hm = alloc_pinned(L * KV * 260)
hp = get_offload_ext().device_ptr(hm)
print(f"  kv_store_q8 (1 token) x36: {graph_time(lambda: kv_store_q8(st, st, c8, p, mu, True)):.3f} ms, with host mirror "
      f"{graph_time(lambda: kv_store_q8(st, st, c8, p, mu, True, hp)):.3f} ms; "
      f"fp16 index_copy_ x72: {2 * graph_time(lambda: kf.index_copy_(2, p, st)):.3f} ms")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
