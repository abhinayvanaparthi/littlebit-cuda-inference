"""
run_qwen3_nf4.py - Stage 4 inference for Qwen3-8B (randomized Hadamard + NF4 G=128, fused CUDA kernels).

  * embed_tokens and lm_head stay in CPU RAM, tie_word_embeddings=False is verified (separate storage).
    lm_head is the two-stage TwoStageCPUHead (cpu_lm_head_ops.py): an INT8 scout GEMV over all rows (half the
    bytes of FP16) picks the top --head-topk rows, which are re-scored exactly with the FP16 rows, so the
    candidates carry the FP16 head's logits bit for bit; if the rows left with INT8 values hold more than
    --head-guard of the softmax mass, that token uses the full FP16 head. --fp16-head = plain FP16 CPUHeadWrapper.
  * Every decoder layer runs 4 fused launches: Q+K+V, o_proj, Gate+Up(+SiLU*mul), down_proj; the 128-point
    Hadamard of each input happens inside those launches.
  * Decode runs through NF4Decoder: a static KV cache (--max-cache-len slots) and one CUDA graph, so the
    ~1,500 small launches per token replay as a single graph; attention is the fp32 cuda_decode_attn kernel.
    Prefill is chunked into the static cache with fp32 attention (O(T) VRAM).
    --no-cuda-graph falls back to the eager DynamicCache loop.
  * Loads partial checkpoints (e.g. the 2-layer smoke checkpoint) by reading num_layers_quantized.

Run:  .\\run_with_msvc.bat run_qwen3_nf4.py --prompt "..." --max-new-tokens 64 [--max-cache-len 2048] [--no-cuda-graph]
                                     [--fp16-head] [--head-topk 512] [--head-guard 0.01]
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding, apply_rotary_pos_emb

from torch.nn.attention import SDPBackend, sdpa_kernel

from cpu_lm_head_ops import TwoStageCPUHead
from cuda_decode_attn_ops import DecodeAttnWorkspace, decode_attention
from cuda_nf4_hadamard_ops import NF4HadamardLinear, NF4Qwen3Attention, NF4Qwen3MLP, get_ext
from run_qwen3_int2 import CPUEmbeddingWrapper, CPUHeadWrapper, sample_next_token

CUDA_DEVICE = "cuda:0"
DEFAULT_CKPT = "./qwen3-8b-nf4-hadamard"
# 1024: no WDDM spill (Shared Usage flat) even with a 944-token prompt. 2048 (+144 MiB KV) reached 3955 MiB
# dedicated and spilled ~48 MiB to shared memory during a 1968-token prefill (bench_nf4_graph.py).
DEFAULT_MAX_CACHE_LEN = 1024
# rows of the INT8 scout re-scored with the exact FP16 lm_head rows (bench_nf4_head.py)
DEFAULT_HEAD_TOPK = 512
# full-FP16 fallback when the rows left with INT8 values hold more than this softmax mass (T = 1); at 0.01 the
# eval sampler's top-p set was identical with bit-exact logits on all 4,096 held-out positions (bench_nf4_head.py)
DEFAULT_HEAD_GUARD = 1e-2
FUSED = {"self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"}


def load_nf4_model(checkpoint_dir=DEFAULT_CKPT, lm_head_cuda=False, verbose=True, fp16_head=False,
                   head_topk=DEFAULT_HEAD_TOPK, head_guard=DEFAULT_HEAD_GUARD):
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
                    elif fp16_head:
                        model.lm_head = CPUHeadWrapper(t, dtype=torch.float16)
                    else:
                        model.lm_head = TwoStageCPUHead(t, topk=head_topk, guard=head_guard)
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
    if isinstance(model.lm_head, TwoStageCPUHead):
        hd = model.lm_head
        log(f"[load] lm_head: two-stage (INT8 scout {hd.features['isa']}, {hd.threads} threads, top-{hd.topk} FP16 "
            f"re-score, FP16 fallback if tail mass > {hd.guard:g}); INT8 copy built in {hd.quantize_s:.1f}s; CPU RAM {hd.ram_bytes() / 1024 ** 3:.2f} GiB")
    elif not lm_head_cuda:
        log("[load] lm_head: FP16 on CPU (--fp16-head)")
    log(f"[load] GPU VRAM allocated: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GiB / 4.00 GiB")
    model.eval()
    return model, tokenizer


# ----------------------------------------------------------------------------------------------
# Decoding: static KV cache + CUDA graphs
# ----------------------------------------------------------------------------------------------
class NF4Decoder:
    """Prefill + single-token decode for a model from load_nf4_model.

    mode="graph"   static KV cache [1, kv_heads, max_cache_len, head_dim] per layer; the 36 decoder layers and
                   the final norm are captured once as a CUDA graph and replayed per token. Attention is
                   cuda_decode_attn (fp32 scores / softmax / P.V like the eager path's math SDPA); it reads the
                   live length from self.pos, so the one graph serves every position.
    mode="static"  the same computation launched eagerly (used to check that graph replay is exact).
    mode="dynamic" the eager HF forward with a DynamicCache (the pre-graph path, --no-cuda-graph).

    Static-mode prefill runs the prompt in PREFILL_CHUNK-token chunks straight into the static cache; attention
    is math SDPA on fp32 inputs (what the eager path computes) in query blocks of <= PREFILL_SCORE_BUDGET scores,
    so memory is O(T). The HF path materializes all T x T scores at once (no flash attention in Windows torch
    builds: 1.2 GiB at T=1968) and spills past dedicated VRAM. Only the last position goes through the final
    norm and lm_head (bit-identical to slicing the full logits). lm_head and the embedding stay on the CPU.
    """

    PREFILL_CHUNK = 512
    PREFILL_SCORE_BUDGET = 1 << 22          # fp32 scores per attention block (16 MiB)

    def __init__(self, model, max_cache_len=DEFAULT_MAX_CACHE_LEN, mode="graph"):
        assert mode in ("graph", "static", "dynamic"), mode
        self.model, self.mode, self.max_cache_len = model, mode, max_cache_len
        self.seq_len = 0
        self.cache = None
        self.graph = None
        self.capture_s = 0.0
        if mode == "dynamic":
            return
        assert max_cache_len % 64 == 0 and max_cache_len >= 64, "--max-cache-len must be a multiple of 64"
        cfg = model.config
        a0 = model.model.layers[0].self_attn
        self.n_kv, self.head_dim = cfg.num_key_value_heads, a0.head_dim
        self.n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
        shape = (1, self.n_kv, max_cache_len, self.head_dim)
        kw = dict(dtype=torch.float16, device=CUDA_DEVICE)
        self.k = [torch.zeros(shape, **kw) for _ in model.model.layers]
        self.v = [torch.zeros(shape, **kw) for _ in model.model.layers]
        self.inp = torch.zeros(1, 1, cfg.hidden_size, **kw)
        self.out = torch.zeros(1, 1, cfg.hidden_size, **kw)
        self.pos = torch.zeros(1, dtype=torch.long, device=CUDA_DEVICE)
        self.pos_ids = self.pos.view(1, 1)
        self.slots = torch.arange(max_cache_len, device=CUDA_DEVICE)
        self.attn_ws = DecodeAttnWorkspace(cfg.num_attention_heads, max_cache_len, CUDA_DEVICE)
        self.kv_bytes = 2 * len(self.k) * self.k[0].numel() * 2
        if mode == "graph":
            self._capture()

    @property
    def capacity(self):
        return self.max_cache_len if self.mode != "dynamic" else None

    def _qkv(self, a, x, n, cos, sin):
        """Same ops as NF4Qwen3Attention.forward up to the cache update. x [1, n, hidden] -> q, k, v [1, heads, n, d]."""
        q, k, v = a.qkv_proj(x).split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        q = a.q_norm(q.reshape(1, n, -1, self.head_dim)).transpose(1, 2)
        k = a.k_norm(k.reshape(1, n, -1, self.head_dim)).transpose(1, 2)
        v = v.reshape(1, n, -1, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    # --- one decode step for the token in self.inp at position self.pos (attends to slots 0..pos) ---
    def _body(self):
        m = self.model.model
        h = self.inp
        cos, sin = m.rotary_emb(h, self.pos_ids)
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            residual = h
            q, k, v = self._qkv(a, layer.input_layernorm(h), 1, cos, sin)
            self.k[i].index_copy_(2, self.pos, k)
            self.v[i].index_copy_(2, self.pos, v)
            o = decode_attention(q, self.k[i], self.v[i], self.pos, self.attn_ws, a.scaling)   # [heads, d]
            h = residual + a.o_proj(o.reshape(1, 1, -1))
            residual = h
            h = residual + layer.mlp(layer.post_attention_layernorm(h))
        self.out.copy_(m.norm(h))

    @torch.no_grad()
    def _capture(self):
        t0 = time.perf_counter()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):          # warm-up: NF4 smem attributes, allocator
            for _ in range(2):
                self._body()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._body()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.capture_s = time.perf_counter() - t0

    def _embed(self, ids_cpu):
        return self.model.model.embed_tokens(ids_cpu)

    def _prefill_static(self, ids):
        m = self.model.model
        t_total = ids.shape[1]
        for s in range(0, t_total, self.PREFILL_CHUNK):
            e = min(t_total, s + self.PREFILL_CHUNK)
            n = e - s
            h = self._embed(ids[:, s:e])
            pos = torch.arange(s, e, device=CUDA_DEVICE)
            cos, sin = m.rotary_emb(h, pos.view(1, n))
            mask = (self.slots[:e].view(1, e) <= pos.view(n, 1)).view(1, 1, n, e)
            rows = max(16, self.PREFILL_SCORE_BUDGET // (self.n_kv * self.n_rep * e))
            for i, layer in enumerate(m.layers):
                a = layer.self_attn
                residual = h
                q, k, v = self._qkv(a, layer.input_layernorm(h), n, cos, sin)
                self.k[i][:, :, s:e].copy_(k)
                self.v[i][:, :, s:e].copy_(v)
                kk = self.k[i][:, :, :e].repeat_interleave(self.n_rep, dim=1).float()
                vv = self.v[i][:, :, :e].repeat_interleave(self.n_rep, dim=1).float()
                o = torch.empty_like(q)
                with sdpa_kernel([SDPBackend.MATH]):
                    for r in range(0, n, rows):
                        o[:, :, r:r + rows] = F.scaled_dot_product_attention(
                            q[:, :, r:r + rows].float(), kk, vv, attn_mask=mask[:, :, r:r + rows], scale=a.scaling)
                del kk, vv
                h = residual + a.o_proj(o.transpose(1, 2).reshape(1, n, -1))
                residual = h
                h = residual + layer.mlp(layer.post_attention_layernorm(h))
        return self.model.lm_head(m.norm(h[:, -1:]))[:, -1, :]

    @torch.no_grad()
    def prefill(self, input_ids, last_only=False):
        """input_ids [1, T] (CPU or CUDA). Returns last-position logits [1, vocab] (fp16, cuda).
        Dynamic mode: last_only=True runs lm_head on the last position only (logits_to_keep=1)."""
        ids = input_ids.cpu()
        t = ids.shape[1]
        if self.mode == "dynamic":
            self.cache = DynamicCache()
            out = self.model(inputs_embeds=self._embed(ids), past_key_values=self.cache, use_cache=True,
                             logits_to_keep=1 if last_only else 0)
            logits = out.logits[:, -1, :]
        else:
            if t >= self.max_cache_len:
                raise ValueError(f"prompt of {t} tokens does not fit --max-cache-len {self.max_cache_len}")
            logits = self._prefill_static(ids)
        self.seq_len = t
        return logits

    @torch.no_grad()
    def step(self, token_id):
        """Feeds one token (int) at position seq_len; returns its logits [1, vocab]."""
        ids = torch.tensor([[int(token_id)]])
        if self.mode == "dynamic":
            out = self.model(inputs_embeds=self._embed(ids), past_key_values=self.cache, use_cache=True)
            self.seq_len += 1
            return out.logits[:, -1, :]
        p = self.seq_len
        if p >= self.max_cache_len:
            raise RuntimeError(f"static KV cache full ({self.max_cache_len} tokens); raise --max-cache-len")
        self.inp.copy_(self._embed(ids))
        self.pos.fill_(p)
        if self.mode == "graph":
            self.graph.replay()
        else:
            self._body()
        self.seq_len = p + 1
        return self.model.lm_head(self.out)[:, -1, :]

    def free(self):
        self.graph = None
        for name in ("k", "v", "inp", "out", "cache", "attn_ws"):
            if hasattr(self, name):
                setattr(self, name, None)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def build_decoder(model, max_cache_len=DEFAULT_MAX_CACHE_LEN, cuda_graph=True, verbose=True):
    dec = NF4Decoder(model, max_cache_len, "graph" if cuda_graph else "dynamic")
    if verbose:
        if cuda_graph:
            print(f"[decode] CUDA graph: static KV cache {max_cache_len} tokens ({dec.kv_bytes / 1024 ** 2:.0f} MiB), "
                  f"captured in {dec.capture_s:.1f}s; "
                  f"VRAM allocated {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GiB, "
                  f"reserved {torch.cuda.memory_reserved() / 1024 ** 3:.2f} GiB")
        else:
            print("[decode] eager DynamicCache path (--no-cuda-graph)")
    return dec


def generate(model, tokenizer, decoder, prompt="Sub-1-bit and 2-bit quantization compresses large language models by",
             max_new_tokens=64, temperature=0.7, top_p=0.9, repetition_penalty=1.18):
    """Same prompt handling, sampler (run_qwen3_int2.sample_next_token) and report as Stage 3's generate()."""
    print("\n" + "=" * 80)
    print("RUNNING GENERATION BENCHMARK")
    print(f"Prompt: \"{prompt}\"")
    print(f"Sampling: temp={temperature}, top_p={top_p}, rep_penalty={repetition_penalty}, max_new_tokens={max_new_tokens}")
    print(f"Decode path: {decoder.mode}" + (f" (max cache {decoder.max_cache_len})" if decoder.capacity else ""))
    print("=" * 80)

    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    seq_len = input_ids.shape[-1]
    if decoder.capacity and seq_len + max_new_tokens > decoder.capacity:
        max_new_tokens = decoder.capacity - seq_len
        print(f"[decode] max_new_tokens clamped to {max_new_tokens} by --max-cache-len {decoder.capacity}")
    decoder.prefill(input_ids[:, :1])          # warm-up pass, as in Stage 3's generate()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if isinstance(model.lm_head, TwoStageCPUHead):
        model.lm_head.reset_stats()

    t_prefill_start = time.perf_counter()
    logits = decoder.prefill(input_ids).clone()
    torch.cuda.synchronize()
    prefill_time = time.perf_counter() - t_prefill_start
    prefill_tps = seq_len / max(prefill_time, 1e-6)

    context_tokens = input_ids[0].tolist()
    next_token_id = sample_next_token(logits, context_tokens, temperature, top_p, repetition_penalty)
    generated_tokens = [next_token_id]
    context_tokens.append(next_token_id)

    eos_token_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    print(f"\n[Prefill] {seq_len} tokens in {prefill_time * 1000.0:.1f} ms ({prefill_tps:.1f} tokens/sec)")
    print("[Decode] Streaming tokens: ", end="", flush=True)

    t_decode_start = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if next_token_id in eos_token_ids:
            break
        logits = decoder.step(next_token_id).clone()
        next_token_id = sample_next_token(logits, context_tokens, temperature, top_p, repetition_penalty)
        generated_tokens.append(next_token_id)
        context_tokens.append(next_token_id)
        print(tokenizer.decode([next_token_id], skip_special_tokens=True), end="", flush=True)

    torch.cuda.synchronize()
    decode_time = time.perf_counter() - t_decode_start
    num_generated = len(generated_tokens)
    decode_tps = (num_generated - 1) / max(decode_time, 1e-6) if num_generated > 1 else 1.0 / max(decode_time, 1e-6)

    print("\n\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)
    print(f"Generated text: \"{tokenizer.decode(generated_tokens, skip_special_tokens=True)}\"")
    print(f"Peak VRAM:          {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB allocated, "
          f"{torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GB reserved / 4.00 GB")
    print(f"Prefill Latency:    {prefill_time * 1000.0:.1f} ms ({prefill_tps:.1f} tokens/sec)")
    print(f"Decode Throughput:  {decode_tps:.2f} tokens/sec ({num_generated} tokens in {decode_time:.2f}s)")
    if isinstance(model.lm_head, TwoStageCPUHead):
        st = model.lm_head.mean_stats()
        print(f"lm_head per call:   {st['total_ms']:.2f} ms (GPU wait + D2H {st['d2h_ms']:.2f}, INT8 scout + top-K "
              f"{st['scout_ms']:.2f}, FP16 re-score {st['rescore_ms']:.2f}) over {st['calls']} calls, "
              f"{st['fallbacks']} full-FP16 fallbacks")
    print("=" * 80)
    return generated_tokens, decode_tps


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 4 NF4 + Hadamard Qwen3-8B inference")
    ap.add_argument("--checkpoint-dir", default=DEFAULT_CKPT)
    ap.add_argument("--prompt", default="Sub-1-bit and 2-bit quantization compresses large language models by")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.18)
    ap.add_argument("--lm-head-cuda", action="store_true")
    ap.add_argument("--max-cache-len", type=int, default=DEFAULT_MAX_CACHE_LEN,
                    help="static KV cache slots (prompt + generated tokens), multiple of 256")
    ap.add_argument("--no-cuda-graph", action="store_true", help="eager DynamicCache decode (pre-graph path)")
    ap.add_argument("--fp16-head", action="store_true", help="plain FP16 CPU lm_head (no INT8 scout)")
    ap.add_argument("--head-topk", type=int, default=DEFAULT_HEAD_TOPK, help="rows re-scored with the FP16 lm_head")
    ap.add_argument("--head-guard", type=float, default=DEFAULT_HEAD_GUARD,
                    help="full FP16 lm_head when the INT8-valued rows hold more softmax mass than this (1 = never)")
    args = ap.parse_args()
    model, tok = load_nf4_model(args.checkpoint_dir, lm_head_cuda=args.lm_head_cuda, fp16_head=args.fp16_head,
                                head_topk=args.head_topk, head_guard=args.head_guard)
    dec = build_decoder(model, args.max_cache_len, cuda_graph=not args.no_cuda_graph)
    generate(model, tok, dec, prompt=args.prompt, max_new_tokens=args.max_new_tokens,
             temperature=args.temperature, top_p=args.top_p, repetition_penalty=args.repetition_penalty)
