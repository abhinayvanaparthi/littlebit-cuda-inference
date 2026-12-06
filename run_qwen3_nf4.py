"""
run_qwen3_nf4.py - Stage 4 inference for Qwen3-8B (randomized Hadamard + NF4 G=128, fused CUDA kernels).

  * embed_tokens and lm_head stay in CPU RAM (CPUEmbeddingWrapper / CPUHeadWrapper from run_qwen3_int2.py),
    tie_word_embeddings=False is verified (separate storage).
  * Every decoder layer runs 4 fused launches: Q+K+V, o_proj, Gate+Up(+SiLU*mul), down_proj; the 128-point
    Hadamard of each input happens inside those launches.
  * Uses the same manual cuda:0 prefill/decode loop as Stage 3 (generate() from run_qwen3_int2.py).
  * Loads partial checkpoints (e.g. the 2-layer smoke checkpoint) by reading num_layers_quantized.

Run:  .\\run_with_msvc.bat run_qwen3_nf4.py --prompt "..." --max-new-tokens 64
"""

import argparse
import json
import os

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding

from cuda_nf4_hadamard_ops import NF4HadamardLinear, NF4Qwen3Attention, NF4Qwen3MLP, get_ext
from run_qwen3_int2 import CPUEmbeddingWrapper, CPUHeadWrapper, generate

CUDA_DEVICE = "cuda:0"
DEFAULT_CKPT = "./qwen3-8b-nf4-hadamard"
FUSED = {"self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"}


def load_nf4_model(checkpoint_dir=DEFAULT_CKPT, lm_head_cuda=False, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    index = json.load(open(os.path.join(checkpoint_dir, "model.safetensors.index.json"), encoding="utf-8"))
    meta, weight_map = index["metadata"], index["weight_map"]
    assert meta.get("quantization") == "nf4_hadamard_g128_gptq", f"not a Stage 4 checkpoint: {meta.get('quantization')}"

    config = AutoConfig.from_pretrained(checkpoint_dir, local_files_only=True)
    config._attn_implementation = "sdpa"
    n_layers = int(meta["num_layers_quantized"])
    if n_layers != config.num_hidden_layers:
        log(f"[load] partial checkpoint: {n_layers} of {config.num_hidden_layers} layers")
        config.num_hidden_layers = n_layers
        if hasattr(config, "layer_types") and config.layer_types:
            config.layer_types = config.layer_types[:n_layers]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    get_ext()

    log(f"[load] {checkpoint_dir}: {n_layers} layers, format v{meta.get('format_version')}")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)

    # Real modules on cuda:0 (fused NF4 linears + norms) and rotary embedding
    with torch.device(CUDA_DEVICE):          # this transformers version has no device= kwarg
        model.model.rotary_emb = Qwen3RotaryEmbedding(config=config)
    assert model.model.rotary_emb.inv_freq.device.type == "cuda"
    for i, layer in enumerate(model.model.layers):
        layer.self_attn = NF4Qwen3Attention(config, i, device=CUDA_DEVICE)
        layer.mlp = NF4Qwen3MLP(config, device=CUDA_DEVICE)
        layer.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(CUDA_DEVICE, torch.float16)
        layer.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(CUDA_DEVICE, torch.float16)
    model.model.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(CUDA_DEVICE, torch.float16)

    lut = None
    loaded = 0
    for shard in sorted(set(weight_map.values())):
        with safe_open(os.path.join(checkpoint_dir, shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                loaded += 1
                if k == "model.embed_tokens.weight":
                    model.model.embed_tokens = CPUEmbeddingWrapper(t, device=CUDA_DEVICE)
                elif k == "lm_head.weight":
                    if lm_head_cuda:
                        model.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False).to(CUDA_DEVICE, torch.float16)
                        model.lm_head.weight.data.copy_(t)
                    else:
                        model.lm_head = CPUHeadWrapper(t, dtype=torch.float16)
                elif k == "model.norm.weight":
                    model.model.norm.weight.data.copy_(t)
                elif k == "nf4_lut":
                    lut = t.float()
                elif k.startswith("model.layers."):
                    parts = k.split(".")
                    li = int(parts[2])
                    layer = model.model.layers[li]
                    sub = ".".join(parts[3:-1])          # e.g. self_attn.qkv_proj / input_layernorm
                    leaf = parts[-1]
                    if sub in FUSED:
                        mod = layer.get_submodule(sub)
                        buf = getattr(mod, leaf)
                        assert buf.shape == t.shape, f"{k}: {tuple(t.shape)} vs {tuple(buf.shape)}"
                        buf.copy_(t.to(device=CUDA_DEVICE, dtype=buf.dtype))
                    else:
                        layer.get_submodule(sub).weight.data.copy_(t)
                else:
                    raise KeyError(f"unexpected tensor {k}")
    assert lut is not None, "checkpoint has no nf4_lut"
    for m in model.modules():
        if isinstance(m, NF4HadamardLinear):
            m.lut.copy_(lut)

    # ---- verification (same contract as the Stage 3 loader) ----
    metas = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    assert not metas, f"meta tensors left: {metas[:5]}"
    emb_w, head_w = model.model.embed_tokens.weight, model.lm_head.weight
    assert emb_w.shape == head_w.shape == (config.vocab_size, config.hidden_size)
    if not getattr(config, "tie_word_embeddings", False):
        assert emb_w.data_ptr() != head_w.data_ptr(), "embed_tokens and lm_head must not share storage"
    with torch.no_grad():
        e = model.model.embed_tokens(torch.tensor([[1, 2]], device=CUDA_DEVICE))
        assert e.shape == (1, 2, config.hidden_size) and e.dtype == torch.float16 and e.device.type == "cuda"
    log(f"[load] {loaded} tensors; embed_tokens / lm_head on {'CPU' if not lm_head_cuda else 'CPU / CUDA'} "
        f"(separate storage, tie_word_embeddings={getattr(config, 'tie_word_embeddings', False)})")
    log(f"[load] GPU VRAM allocated: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GiB / 4.00 GiB")
    model.eval()
    return model, tokenizer


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 4 NF4 + Hadamard Qwen3-8B inference")
    ap.add_argument("--checkpoint-dir", default=DEFAULT_CKPT)
    ap.add_argument("--prompt", default="Sub-1-bit and 2-bit quantization compresses large language models by")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.18)
    ap.add_argument("--lm-head-cuda", action="store_true")
    args = ap.parse_args()
    model, tok = load_nf4_model(args.checkpoint_dir, lm_head_cuda=args.lm_head_cuda)
    generate(model=model, tokenizer=tok, prompt=args.prompt, max_new_tokens=args.max_new_tokens,
             temperature=args.temperature, top_p=args.top_p, repetition_penalty=args.repetition_penalty)
