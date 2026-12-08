"""
littlebit_legacy.py - the original LittleBit Qwen3-8B 0.55 bpw engine (1-bit LittleBit factorization, cuda_ops.py
kernels, HF StaticCache + one captured decode CUDA graph), moved out of server_littlebit.py unchanged and wrapped in
the server's backend interface (load / prefill / step / unload) so it stays selectable as a fallback.
The Stage 4 backend lives in server_littlebit.py. This backend has no prefix reuse: every prefill starts from an
empty cache.
"""
from __future__ import annotations

import gc
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache

REPO_ID = "LittleBitLLM/littlebit-qwen3-8b-0.55bpw"
MAX_CACHE_LEN = 2048
CUDA_DEVICE = "cuda:0"


def littlebit_forward_cuda(x, layer):
    from cuda_ops import littlebit_forward_cuda as fwd     # JIT-builds the LittleBit kernels on first use
    return fwd(x, layer)


# 1. Model Components (CPUEmbeddingWrapper & PackedLittleBitLinear)
# ---------------------------------------------------------------------------

class CPUEmbeddingWrapper(nn.Module):
    def __init__(self, weight: torch.Tensor, device: str = CUDA_DEVICE, dtype: torch.dtype = torch.float16):
        super().__init__()
        self.weight = nn.Parameter(weight.to("cpu", dtype=dtype), requires_grad=False)
        self.target_device = device
        self.target_dtype = dtype

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_cpu = input_ids.to("cpu")
        embeds = F.embedding(ids_cpu, self.weight)
        return embeds.to(device=self.target_device, dtype=self.target_dtype)


class PackedLittleBitLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        split_dim: int,
        residual: bool = True,
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.split_dim = split_dim
        self.residual = residual
        self.has_bias = bias

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(f"Key '{key}' not found in PackedLittleBitLinear")

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def keys(self):
        return [k for k, _ in self.named_buffers()]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return littlebit_forward_cuda(x, self)


def build_packed_linear(
    f: safe_open,
    prefix: str,
    in_features: int,
    out_features: int,
    device: str = "cpu",
) -> PackedLittleBitLinear:
    split_dim_key = f"{prefix}._split_dim_final"
    if split_dim_key in f.keys():
        split_dim = int(f.get_tensor(split_dim_key).item())
    elif f"{prefix}.U_shape" in f.keys():
        split_dim = int(f.get_tensor(f"{prefix}.U_shape")[1].item())
    else:
        split_dim = int(f.get_tensor(f"{prefix}.V_packed").shape[0])

    has_residual = f"{prefix}.V_R_packed" in f.keys()
    has_bias = f"{prefix}.bias" in f.keys()

    layer = PackedLittleBitLinear(
        in_features=in_features,
        out_features=out_features,
        split_dim=split_dim,
        residual=has_residual,
        bias=has_bias,
    )

    layer.register_buffer("V_packed", f.get_tensor(f"{prefix}.V_packed").to(device=device))
    layer.register_buffer("U_packed", f.get_tensor(f"{prefix}.U_packed").to(device=device))
    layer.register_buffer("v2", f.get_tensor(f"{prefix}.v2").to(device=device, dtype=torch.float16))
    layer.register_buffer("v1", f.get_tensor(f"{prefix}.v1").to(device=device, dtype=torch.float16))
    layer.register_buffer("u2", f.get_tensor(f"{prefix}.u2").to(device=device, dtype=torch.float16))
    layer.register_buffer("u1", f.get_tensor(f"{prefix}.u1").to(device=device, dtype=torch.float16))

    if has_residual:
        layer.register_buffer("V_R_packed", f.get_tensor(f"{prefix}.V_R_packed").to(device=device))
        layer.register_buffer("U_R_packed", f.get_tensor(f"{prefix}.U_R_packed").to(device=device))
        layer.register_buffer("v2_R", f.get_tensor(f"{prefix}.v2_R").to(device=device, dtype=torch.float16))
        layer.register_buffer("v1_R", f.get_tensor(f"{prefix}.v1_R").to(device=device, dtype=torch.float16))
        layer.register_buffer("u2_R", f.get_tensor(f"{prefix}.u2_R").to(device=device, dtype=torch.float16))
        layer.register_buffer("u1_R", f.get_tensor(f"{prefix}.u1_R").to(device=device, dtype=torch.float16))

    if has_bias:
        layer.register_buffer("bias", f.get_tensor(f"{prefix}.bias").to(device=device, dtype=torch.float16))

    return layer


def load_littlebit_qwen3(repo_id: str = REPO_ID, cuda_device: str = CUDA_DEVICE):
    config = AutoConfig.from_pretrained(repo_id, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
    safetensors_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors", local_files_only=True)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)

    if hasattr(model.model, "rotary_emb") and model.model.rotary_emb is not None:
        rot_cls = type(model.model.rotary_emb)
        model.model.rotary_emb = rot_cls(config=config).to(cuda_device)

    num_layers = len(model.model.layers)
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        embed_weight = f.get_tensor("model.embed_tokens.weight").to(torch.float16)
        model.model.embed_tokens = CPUEmbeddingWrapper(embed_weight, device=cuda_device, dtype=torch.float16)

        for i in range(num_layers):
            layer = model.model.layers[i]
            prefix = f"model.layers.{i}"
            layer.self_attn.q_proj = build_packed_linear(f, f"{prefix}.self_attn.q_proj", config.hidden_size, config.hidden_size)
            layer.self_attn.k_proj = build_packed_linear(f, f"{prefix}.self_attn.k_proj", config.hidden_size, (config.hidden_size // config.num_attention_heads) * config.num_key_value_heads)
            layer.self_attn.v_proj = build_packed_linear(f, f"{prefix}.self_attn.v_proj", config.hidden_size, (config.hidden_size // config.num_attention_heads) * config.num_key_value_heads)
            layer.self_attn.o_proj = build_packed_linear(f, f"{prefix}.self_attn.o_proj", config.hidden_size, config.hidden_size)
            layer.self_attn.q_norm.weight = nn.Parameter(f.get_tensor(f"{prefix}.self_attn.q_norm.weight").to(torch.float16))
            layer.self_attn.k_norm.weight = nn.Parameter(f.get_tensor(f"{prefix}.self_attn.k_norm.weight").to(torch.float16))
            layer.mlp.gate_proj = build_packed_linear(f, f"{prefix}.mlp.gate_proj", config.hidden_size, config.intermediate_size)
            layer.mlp.up_proj = build_packed_linear(f, f"{prefix}.mlp.up_proj", config.hidden_size, config.intermediate_size)
            layer.mlp.down_proj = build_packed_linear(f, f"{prefix}.mlp.down_proj", config.intermediate_size, config.hidden_size)
            layer.input_layernorm.weight = nn.Parameter(f.get_tensor(f"{prefix}.input_layernorm.weight").to(torch.float16))
            layer.post_attention_layernorm.weight = nn.Parameter(f.get_tensor(f"{prefix}.post_attention_layernorm.weight").to(torch.float16))
            layer.to(cuda_device)

        model.model.norm.weight = nn.Parameter(f.get_tensor("model.norm.weight").to(torch.float16))
        model.model.norm.to(cuda_device)
        model.lm_head.weight = nn.Parameter(f.get_tensor("lm_head.weight").to(torch.float16).to(cuda_device))

    # Assert zero parameters or buffers remain on meta device
    meta_params = [name for name, p in model.named_parameters() if p.device.type == "meta"]
    meta_buffers = [name for name, b in model.named_buffers() if b.device.type == "meta"]
    for i in range(num_layers):
        assert model.model.layers[i].self_attn.q_norm.weight.device.type != "meta"
        assert model.model.layers[i].self_attn.k_norm.weight.device.type != "meta"
    assert len(meta_params) == 0 and len(meta_buffers) == 0

    torch.cuda.empty_cache()
    gc.collect()
    model.eval()
    return model, tokenizer


class LittleBitBackend:
    name = "littlebit"
    label = "LittleBit Qwen3-8B 0.55 bpw (legacy)"
    reuse = False

    def __init__(self, max_cache_len=MAX_CACHE_LEN):
        self.capacity = max_cache_len
        self.detail = f"1-bit LittleBit · HF StaticCache {max_cache_len} · CUDA graph · GPU lm_head"
        self.pos = 0

    @staticmethod
    def available():
        try:
            hf_hub_download(REPO_ID, "model.safetensors", local_files_only=True)
            return True
        except Exception:
            return False

    @torch.no_grad()
    def load(self):
        self.model, self.tokenizer = load_littlebit_qwen3(REPO_ID, cuda_device=CUDA_DEVICE)
        self.cache = StaticCache(config=self.model.config, max_cache_len=self.capacity)
        hidden_size = self.model.config.hidden_size
        self.static_embeds = torch.empty((1, 1, hidden_size), device=CUDA_DEVICE, dtype=torch.float16)
        self.static_cache_pos = torch.empty((1,), device=CUDA_DEVICE, dtype=torch.long)
        self.static_pos_ids = torch.empty((1, 1), device=CUDA_DEVICE, dtype=torch.long)
        self.static_cache_pos.fill_(16)
        self.static_pos_ids.fill_(16)
        self.static_embeds.copy_(self.model.model.embed_tokens(torch.tensor([[1]])))
        kw = dict(inputs_embeds=self.static_embeds, past_key_values=self.cache, cache_position=self.static_cache_pos,
                  position_ids=self.static_pos_ids, use_cache=True)
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(3):
                self.model(**kw)
        torch.cuda.current_stream().wait_stream(side_stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side_stream):
            self.static_logits = self.model(**kw).logits
        self.reset_cache()

    @torch.no_grad()
    def prefill(self, ids, start=0):
        """ids: list of token ids. Always recomputes from position 0 (start is ignored)."""
        self.reset_cache()
        n = len(ids)
        cache_pos = torch.arange(n, device=CUDA_DEVICE)
        out = self.model(inputs_embeds=self.model.model.embed_tokens(torch.tensor([ids])), past_key_values=self.cache,
                         cache_position=cache_pos, position_ids=cache_pos.unsqueeze(0), use_cache=True)
        self.pos = n
        return out.logits[:, -1, :]

    @torch.no_grad()
    def step(self, token_id):
        self.static_embeds.copy_(self.model.model.embed_tokens(torch.tensor([[int(token_id)]])))
        self.static_cache_pos.fill_(self.pos)
        self.static_pos_ids.fill_(self.pos)
        self.graph.replay()
        self.pos += 1
        return self.static_logits[:, -1, :]

    def unload(self):
        self.graph = None
        for k in ("static_logits", "static_embeds", "static_cache_pos", "static_pos_ids", "cache", "model"):
            setattr(self, k, None)
        gc.collect()
        torch.cuda.empty_cache()

    def reset_cache(self):
        if self.cache is None:
            return

        if hasattr(self.cache, "layers"):
            has_explicit_cache = False
            for layer in self.cache.layers:
                keys = getattr(layer, "keys", None)
                values = getattr(layer, "values", None)
                if keys is not None and values is not None:
                    has_explicit_cache = True
                    keys.zero_()
                    values.zero_()
                elif getattr(layer, "key_cache", None) is not None and getattr(layer, "value_cache", None) is not None:
                    has_explicit_cache = True
                    layer.key_cache.zero_()
                    layer.value_cache.zero_()

                if hasattr(layer, "cumulative_length"):
                    if isinstance(layer.cumulative_length, int):
                        layer.cumulative_length = 0
                    elif hasattr(layer.cumulative_length, "zero_"):
                        layer.cumulative_length.zero_()

            if not has_explicit_cache and hasattr(self.cache, "reset"):
                self.cache.reset()
        elif hasattr(self.cache, "key_cache") and hasattr(self.cache, "value_cache"):
            for k in self.cache.key_cache:
                if k is not None:
                    k.zero_()
            for v in self.cache.value_cache:
                if v is not None:
                    v.zero_()
        elif hasattr(self.cache, "reset"):
            self.cache.reset()
