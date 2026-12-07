"""
cuda_decode_attn_ops.py - loader + helpers for cuda_decode_attn.cu (fp32 GQA decode attention, graph-safe).

  ws = DecodeAttnWorkspace(n_heads=32, max_len=1024)
  out = decode_attention(q, k_cache, v_cache, pos, ws, scale)   # q [1,32,1,128] -> [32,128] fp16
  decode_attention_ref(...)                                    # PyTorch math SDPA in fp32 (the eager path's numerics)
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
    return get_attn_ext().decode_attention(q, k, v, pos, ws.part_m, ws.part_l, ws.part_acc, float(scale))


def decode_attention_ref(q, k, v, length, scale):
    """q [1, H, 1, D], k/v [1, KV, L, D]; attends to the first `length` slots. fp32 math SDPA, as the eager path."""
    rep = q.shape[1] // k.shape[1]
    kk = k[:, :, :length].repeat_interleave(rep, dim=1).float()
    vv = v[:, :, :length].repeat_interleave(rep, dim=1).float()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.MATH]):
        o = F.scaled_dot_product_attention(q.float(), kk, vv, scale=scale)
    return o.half().reshape(q.shape[1], q.shape[3])
