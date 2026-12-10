"""
cuda_decode_attn_ops.py - loader + helpers for cuda_decode_attn.cu (fp32 GQA decode attention, graph-safe).

  ws = DecodeAttnWorkspace(n_heads=32, max_len=1024)
  out = decode_attention(q, k_cache, v_cache, pos, ws, scale)          # fp16 cache, q [1,32,1,128] -> [32,128] fp16
  cache = new_q8_cache(max_len, n_kv)                                  # uint8 [max_len, n_kv * 260] token-major records
  out = decode_attention_q8(q, cache, pos, ws, scale, rot_q=True)      # int8 codes + fp16 per-(head, slot) scales
  kv_store_q8(k, v, cache, pos, k_center, rot_k=True, mirror_ptr=0)    # quantize [1,kv,n,128] into slots pos..pos+n-1
  kq, vq, ks, vs = q8_views(cache, n_kv)                               # strided views [L, kv, 128] int8 / [L, kv] fp16
  fwht128 / prep_keys_ref / quantize_kv_ref / dequantize_kv             # PyTorch copies of the int8 format (bit-exact)
  decode_attention_ref(...)                                            # PyTorch math SDPA in fp32 (the eager path's numerics)

Q8 key format: k' = H128 (k - k_center), per-head INT8 (exact for attention: see cuda_decode_attn.cu). One record per
slot: K int8 [kv][128] | V int8 [kv][128] | K scale fp16 [kv] | V scale fp16 [kv] (2,080 bytes for 8 kv heads), so a
layer's filled slots 0..n-1 are one contiguous n * 2,080-byte block (the unit the pinned-RAM cache streams).
"""
import os

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(CURRENT_DIR, "build_cuda_decode_attn")
_EXT = None


def get_attn_ext():
    global _EXT
    if _EXT is None:
        os.makedirs(BUILD_DIR, exist_ok=True)
        _EXT = load(
            name="cuda_decode_attn_ext",
            sources=[os.path.join(CURRENT_DIR, "cuda_decode_attn_binding.cpp"),
                     os.path.join(CURRENT_DIR, "cuda_decode_attn.cu")],
            build_directory=BUILD_DIR,
            extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_86,code=sm_86"],
            extra_cflags=["/O2"],
            verbose=False,
        )
    return _EXT


class DecodeAttnWorkspace:
    """Persistent fp32 partials (allocated outside any CUDA graph)."""

    def __init__(self, n_heads, max_len, device="cuda:0"):
        s = get_attn_ext().num_splits(max_len)
        self.part_m = torch.empty(n_heads * s, dtype=torch.float32, device=device)
        self.part_l = torch.empty(n_heads * s, dtype=torch.float32, device=device)
        self.part_acc = torch.empty(n_heads * s * 128, dtype=torch.float32, device=device)


def decode_attention(q, k, v, pos, ws, scale):
    """fp16 cache k, v [1, n_kv, max_len, 128]."""
    return get_attn_ext().decode_attention(q, k, v, pos, ws.part_m, ws.part_l, ws.part_acc, float(scale))


def decode_attention_q8(q, cache, pos, ws, scale, rot_q=False):
    """q8 record cache [max_len, n_kv * 260] uint8."""
    return get_attn_ext().decode_attention_q8(q, cache, pos, ws.part_m, ws.part_l, ws.part_acc, float(scale), rot_q)


def kv_store_q8(k, v, cache, pos, k_center=None, rot_k=False, mirror_ptr=0):
    get_attn_ext().kv_store_q8(k, v, cache, pos, k_center, rot_k, int(mirror_ptr))


def decode_attention_q8_ptr(q, ptr, max_len, n_kv, pos, ws, scale, rot_q=False):
    """decode_attention_q8 with the cache address read on the device from ptr (CUDA int64[1]): a CUDA graph can move
    a layer's cache by rewriting the pointer table. max_len (>= live length) only sizes the grid."""
    return get_attn_ext().decode_attention_q8_ptr(q, ptr, int(max_len), int(n_kv), pos, ws.part_m, ws.part_l,
                                                  ws.part_acc, float(scale), rot_q)


def kv_store_q8_ptr(k, v, ptr, pos, k_center=None, rot_k=False, mirror_ptr=0):
    get_attn_ext().kv_store_q8_ptr(k, v, ptr, pos, k_center, rot_k, int(mirror_ptr))


def decode_attention_q8_mq(q, ptr, max_len, n_kv, pos, vws, scale, rot_q=False):
    """Verify attention: q [mq, heads, 128] at positions pos .. pos + mq - 1 (query m attends to slots 0 .. pos + m),
    each query bit-identical to decode_attention_q8_ptr at its position. vws: CUDA int64[2] = (workspace address,
    partial stride num_splits >= the last query's live pieces); workspace = mq_ws_floats(mq, heads, num_splits) fp32."""
    return get_attn_ext().decode_attention_q8_mq(q, ptr, int(max_len), int(n_kv), pos, vws, float(scale), rot_q)


def mq_ws_floats(mq, n_heads, num_splits):
    return get_attn_ext().mq_ws_floats(int(mq), int(n_heads), int(num_splits))


def q8_mq_split_fn(mq):
    """Host stub address of the multi-query split kernel for mq queries (graph kernel-node lookup)."""
    return get_attn_ext().q8_mq_split_fn(int(mq))


def q8_split_fn():
    """Host stub address of the q8 split kernel: identifies its nodes in a captured CUDA graph."""
    return get_attn_ext().q8_split_fn()


def q8_rec_bytes(n_kv):
    return n_kv * 260


def new_q8_cache(max_len, n_kv, device="cuda:0"):
    return torch.zeros(max_len, q8_rec_bytes(n_kv), dtype=torch.uint8, device=device)


def q8_views(cache, n_kv):
    """Strided views of a q8 record cache [L, n_kv * 260] (or any [..., L, rec] block): K / V codes int8
    [..., L, n_kv, 128] and K / V scales fp16 [..., L, n_kv]."""
    w = n_kv * 128
    kq = cache[..., :w].view(torch.int8).unflatten(-1, (n_kv, 128))
    vq = cache[..., w:2 * w].view(torch.int8).unflatten(-1, (n_kv, 128))
    ks = cache[..., 2 * w:2 * w + 2 * n_kv].view(torch.float16)
    vs = cache[..., 2 * w + 2 * n_kv:2 * w + 4 * n_kv].view(torch.float16)
    return kq, vq, ks, vs


INV_SQRT128 = torch.tensor(0.08838834764831845, dtype=torch.float32).item()


def fwht128(x):
    """Orthonormal 128-point Hadamard (Sylvester order) over the last dim of fp32 x, with the kernels' butterfly
    order (strides 1, 2, ..., 64, one fp32 add per stage, then * fp32(1/sqrt(128))): bit-identical to fwht128_warp."""
    sh = x.shape
    y = x.float().reshape(-1, 128)
    for st in (1, 2, 4, 8, 16, 32, 64):
        y = y.view(-1, 128 // (2 * st), 2, st)
        a, b = y[:, :, 0], y[:, :, 1]
        y = torch.stack((a + b, a - b), dim=2)
    return (y.reshape(-1, 128) * INV_SQRT128).reshape(sh)


def prep_keys_ref(k, k_center=None, rot=True):
    """k [1, kv, n, 128] fp16 -> fp32 values the kernel quantizes: H128 (k - k_center[kv])."""
    x = k.float()
    if k_center is not None:
        x = x - k_center.view(1, -1, 1, 128)
    return fwht128(x) if rot else x


def quantize_kv_ref(x):
    """x [..., 128] fp16 -> (int8 [..., 128], fp16 scale [...]); the kv_store_q8 kernel's format."""
    xf = x.float()
    s16 = (xf.abs().amax(-1) / 127.0).half()
    s = s16.float()
    inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
    q = torch.round(xf * inv.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
    return q, s16


def dequantize_kv(q, s):
    """int8 [..., 128] + fp16 scale [...] -> fp32 [..., 128]."""
    return q.float() * s.float().unsqueeze(-1)


def decode_attention_ref(q, k, v, length, scale):
    """q [1, H, 1, D], k/v [1, KV, L, D]; attends to the first `length` slots. fp32 math SDPA, as the eager path."""
    rep = q.shape[1] // k.shape[1]
    kk = k[:, :, :length].repeat_interleave(rep, dim=1).float()
    vv = v[:, :, :length].repeat_interleave(rep, dim=1).float()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.MATH]):
        o = F.scaled_dot_product_attention(q.float(), kk, vv, scale=scale)
    return o.half().reshape(q.shape[1], q.shape[3])
