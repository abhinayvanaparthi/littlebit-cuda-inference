"""
cuda_nf4_hadamard_ops.py - Stage 4 runtime: randomized block-128 Hadamard + NF4 (symmetric, G=128) weights.

Contents
  get_ext()                 JIT build of cuda_nf4_hadamard.cu (sm_86) into ./build_cuda_nf4_hadamard
  NF4_LEVELS                QLoRA NormalFloat-4 levels (the checkpoint stores its own copy as `nf4_lut`)
  BlockRHT                  x -> blockdiag(H128) (signs * x); W' = W R^T keeps W' (R x) == W x
  pack_nf4 / unpack_nf4     int4 codes <-> int32 words (8 codes per word, code of column 8w+i in bits 4i)
  rht_ref / dequant_ref / linear_ref   exact FP32 PyTorch reference of the fused kernel
  NF4HadamardLinear         one fused launch: mode 0 plain, mode 1 SwiGLU (gate rows then up rows);
                            M >= PREFILL_TC["min_m"] tokens: tensor-core path (get_prefill_ext, cuda_nf4_prefill.cu)
  set_prefill_tc(...)       enable / disable / tune the tensor-core prefill path
  NF4Qwen3Attention         Qwen3 attention with one fused Q+K+V launch + one o_proj launch
  NF4Qwen3MLP               one fused Gate+Up+SiLU*mul launch + one down_proj launch
Per decoder layer: 4 linear launches and 4 Hadamard transforms (fused into those launches).
"""

import math
import os
from collections.abc import Callable

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    Qwen3RMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(CURRENT_DIR, "build_cuda_nf4_hadamard")
HADAMARD_BLOCK = 128
GROUP_SIZE = 128

NF4_LEVELS = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
              -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
              0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
              0.7229568362236023, 1.0]

_EXT = None
_PREFILL_EXT = None
PREFILL_BUILD_DIR = os.path.join(CURRENT_DIR, "build_cuda_nf4_prefill")
# Tensor-core prefill (bench_nf4_prefill.py): weight unpacked into an fp16 scratch of <= tile_elems elements
# (4 Mi = 8 MiB: same prefill speed as 16 MiB, 24 MiB lower peak on a 3K prompt) per tile, cuBLAS fp16 GEMM with
# fp32 accumulation; used when a call has >= min_m tokens. min_m 17: whole-prompt crossover measured between
# M=16 (CUDA-core 217 / TC 242 ms) and M=20 (299 / 229 ms); 9-10x per linear at 512 (test_nf4_prefill_tc.py).
# precision: "fp16" (x', W' rounded to fp16 once) or "split3" (hi + lo fp16 pairs, ~fp32 inputs, 3x GEMM FLOPs).
PREFILL_TC = {"enabled": True, "min_m": 17, "tile_elems": 4 << 20, "precision": "fp16"}
_PRECISION = {"fp16": 0, "split3": 1}


def set_prefill_tc(enabled=None, min_m=None, tile_elems=None, precision=None):
    assert precision is None or precision in _PRECISION, precision
    for k, v in (("enabled", enabled), ("min_m", min_m), ("tile_elems", tile_elems), ("precision", precision)):
        if v is not None:
            PREFILL_TC[k] = v
    return dict(PREFILL_TC)


def get_prefill_ext():
    global _PREFILL_EXT
    if _PREFILL_EXT is None:
        os.makedirs(PREFILL_BUILD_DIR, exist_ok=True)
        _PREFILL_EXT = load(
            name="cuda_nf4_prefill_ext",
            sources=[os.path.join(CURRENT_DIR, "cuda_nf4_prefill_binding.cpp"),
                     os.path.join(CURRENT_DIR, "cuda_nf4_prefill.cu")],
            build_directory=PREFILL_BUILD_DIR,
            extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_86,code=sm_86"],
            extra_cflags=["/O2"],
            extra_ldflags=["cublas.lib"],
            verbose=False,
        )
    return _PREFILL_EXT


def get_ext():
    global _EXT
    if _EXT is None:
        os.makedirs(BUILD_DIR, exist_ok=True)
        _EXT = load(
            name="cuda_nf4_hadamard_ext",
            sources=[os.path.join(CURRENT_DIR, "cuda_nf4_hadamard_binding.cpp"),
                     os.path.join(CURRENT_DIR, "cuda_nf4_hadamard.cu")],
            build_directory=BUILD_DIR,
            extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_86,code=sm_86"],
            extra_cflags=["/O2"],
            verbose=False,
        )
    return _EXT


# ----------------------------------------------------------------------------------------------
# Rotation, packing, reference math
# ----------------------------------------------------------------------------------------------
def sylvester_hadamard(n=HADAMARD_BLOCK):
    H = torch.ones(1, 1, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(n)


def random_signs(dim, seed):
    g = torch.Generator().manual_seed(int(seed))
    return (torch.randint(0, 2, (dim,), generator=g) * 2 - 1).to(torch.float32)


class BlockRHT:
    """R = blockdiag(H_128) @ diag(signs), orthogonal."""

    def __init__(self, signs, block=HADAMARD_BLOCK):
        self.block = block
        self.signs = signs.float()
        self.Hb = sylvester_hadamard(block)

    def fwd(self, M):   # rows m -> R m
        s, Hb = self.signs.to(M.device), self.Hb.to(M.device)
        return ((M * s).reshape(-1, self.block) @ Hb).reshape(M.shape)

    def inv(self, M):   # rows m -> R^T m
        s, Hb = self.signs.to(M.device), self.Hb.to(M.device)
        return (M.reshape(-1, self.block) @ Hb).reshape(M.shape) * s

    def conj(self, H):  # R H R^T (H symmetric)
        A = self.fwd(H).T.contiguous()
        return self.fwd(A)


def pack_nf4(codes):
    N, K = codes.shape
    c = codes.to(torch.int64).reshape(N, K // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=codes.device)
    words = (c << shifts).sum(-1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words)
    return words.to(torch.int32)


def unpack_nf4(qweight):
    N, W = qweight.shape
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=qweight.device)
    return ((qweight.to(torch.int64) & 0xFFFFFFFF).unsqueeze(-1) >> shifts & 15).reshape(N, W * 8)


def dequant_ref(qweight, scales, lut):
    """Rotated-space FP32 weight [rows, K]."""
    codes = unpack_nf4(qweight)
    return lut.float()[codes] * scales.float().repeat_interleave(GROUP_SIZE, 1)


def rht_ref(x, signs):
    K = x.shape[-1]
    xf = x.float() * signs.float()
    return (xf.reshape(-1, HADAMARD_BLOCK) @ sylvester_hadamard().to(x.device)).reshape(*x.shape[:-1], K)


def linear_ref(x, qweight, scales, signs, lut, mode=0):
    y = rht_ref(x, signs) @ dequant_ref(qweight, scales, lut).T
    if mode == 1:
        g, u = y.chunk(2, dim=-1)
        y = torch.nn.functional.silu(g) * u
    return y


# ----------------------------------------------------------------------------------------------
# Modules
# ----------------------------------------------------------------------------------------------
class NF4HadamardLinear(nn.Module):
    def __init__(self, in_features, rows, mode=0, device="cuda:0"):
        super().__init__()
        assert in_features % 1024 == 0 and rows % 16 == 0
        self.in_features, self.rows, self.mode = in_features, rows, mode
        self.out_features = rows if mode == 0 else rows // 2
        self.register_buffer("qweight", torch.empty(rows, in_features // 8, dtype=torch.int32, device=device))
        self.register_buffer("scales", torch.empty(rows, in_features // GROUP_SIZE, dtype=torch.float16, device=device))
        self.register_buffer("signs", torch.empty(in_features, dtype=torch.float16, device=device))
        self.register_buffer("lut", torch.tensor(NF4_LEVELS, dtype=torch.float32, device=device))

    def forward(self, x):
        if x.dtype != torch.float16:
            x = x.half()
        if PREFILL_TC["enabled"] and x.numel() >= PREFILL_TC["min_m"] * self.in_features:
            return get_prefill_ext().nf4_hadamard_linear_tc(x, self.qweight, self.scales, self.signs, self.lut,
                                                            self.mode, PREFILL_TC["tile_elems"],
                                                            _PRECISION[PREFILL_TC["precision"]])
        return get_ext().nf4_hadamard_linear(x, self.qweight, self.scales, self.signs, self.lut, self.mode)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, mode={'swiglu' if self.mode else 'plain'}"


class NF4Qwen3Attention(nn.Module):
    """Same math as transformers' Qwen3Attention.forward, with Q/K/V from one fused launch."""

    def __init__(self, config, layer_idx, device="cuda:0"):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.q_size = config.num_attention_heads * self.head_dim
        self.kv_size = config.num_key_value_heads * self.head_dim
        self.qkv_proj = NF4HadamardLinear(config.hidden_size, self.q_size + 2 * self.kv_size, 0, device)
        self.o_proj = NF4HadamardLinear(self.q_size, config.hidden_size, 0, device)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps).to(device=device, dtype=torch.float16)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps).to(device=device, dtype=torch.float16)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if cache is None:
            cache = kwargs.pop("past_key_values", None)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q, k, v = self.qkv_proj(hidden_states).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        query_states = self.q_norm(q.reshape(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(k.reshape(hidden_shape)).transpose(1, 2)
        value_states = v.reshape(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward)
        attn_output, attn_weights = attention_interface(
            self, query_states, key_states, value_states, attention_mask,
            dropout=0.0, scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class NF4Qwen3MLP(nn.Module):
    def __init__(self, config, device="cuda:0"):
        super().__init__()
        self.gate_up_proj = NF4HadamardLinear(config.hidden_size, 2 * config.intermediate_size, 1, device)
        self.down_proj = NF4HadamardLinear(config.intermediate_size, config.hidden_size, 0, device)

    def forward(self, x):
        return self.down_proj(self.gate_up_proj(x))
