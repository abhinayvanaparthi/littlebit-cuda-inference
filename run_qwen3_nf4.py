"""
run_qwen3_nf4.py - Stage 4 inference for Qwen3-8B (randomized Hadamard + NF4 G=128, fused CUDA kernels).

  * embed_tokens and lm_head stay in CPU RAM, tie_word_embeddings=False is verified (separate storage). The
    checkpoint is read through read-only memory maps (ReadOnlySafetensors): both FP16 tables are zero-copy,
    file-backed views (no private commit; safetensors' copy-on-write maps cost 2.32 GiB), and layer tensors go
    straight from the map into their GPU buffers.
    lm_head is the two-stage TwoStageCPUHead (cpu_lm_head_ops.py): an INT8 scout GEMV over all rows (half the
    bytes of FP16, rows in token-frequency order from <ckpt>/lm_head_order.safetensors) picks the top --head-topk
    rows by a certified upper bound, which are re-scored exactly with the FP16 rows. Greedy and top-k sampling are
    certified bit-identical to the FP16 head (escalating 512 -> 4096 -> 16384 rows, then the full FP16 head);
    top_k = 0 sampling keeps a mass guard (--head-guard at the sampling temperature). --fp16-head = plain FP16 head.
  * Every decoder layer runs 4 fused launches: Q+K+V, o_proj, Gate+Up(+SiLU*mul), down_proj; the 128-point
    Hadamard of each input happens inside those launches.
  * Decode runs through NF4Decoder: a static KV cache (--max-ctx slots) and one CUDA graph, so the
    ~1,500 small launches per token replay as a single graph; attention is the fp32 cuda_decode_attn kernel.
    Prefill is chunked into the static cache (O(T) VRAM). Chunks attending to <= 1,024 keys use fp32 math SDPA;
    beyond that --prefill-attn flash (default) runs one fused fp16 memory-efficient SDPA call per kv head
    (167 -> 418-440 tok/s at 15K, KL vs fp32 at the recompute noise floor); --prefill-attn fp32 = the fp32 path.
  * KV cache (--kv-offload pinned, default): INT8 (Q8) records of all 36 layers in pinned host RAM (73.1 KiB/token,
    --max-ctx default 16384, up to 32768); the GPU pool is sized from --vram-budget-mib (default 3835: 129 MiB at
    16384): short fills keep every layer resident (36 at 512, 28 at 2K, 12 at 4K, 4 at 8K), the other layers cycle
    through --kv-ring 3 slots that a copy stream fills up to 2 layers ahead of the compute. Bit-identical to
    --kv-offload none (all layers on the GPU, default 2560 tokens). The decode attention grid follows the live
    length (--attn-grid live; full = A/B).
    --no-cuda-graph falls back to the eager DynamicCache loop.
  * Head / GPU overlap (--overlap-rows 16384 default, --no-overlap = A/B): the CPU head scores the first 16,384
    frequency-ordered scout rows (~1.9 ms), launches the next decode step on their argmax and finishes the certified
    head while the GPU runs. The caller's next step(token) reuses that launch when the token matches, otherwise the
    step is replayed with the actual token (same slot, rewritten in the GPU slot and the pinned host block). The
    speculative slot is never counted in seq_len, so outputs, RNG use and the KV cache are bit-identical to
    --no-overlap; a rolling guard pauses the overlap when the guesses keep missing.
  * Loads partial checkpoints (e.g. the 2-layer smoke checkpoint) by reading num_layers_quantized.

Run:  .\\run_with_msvc.bat run_qwen3_nf4.py --prompt "..." --max-new-tokens 64 [--max-ctx 16384] [--kv-offload pinned|none]
                                     [--kv-fp16] [--no-cuda-graph] [--fp16-head] [--head-topk 512] [--head-guard 0.01]
                                     [--overlap-rows 16384 | --no-overlap] [--prefill-attn flash|fp32]
                                     [--vram-budget-mib 3835] [--kv-ring 3] [--attn-grid live|full]
"""

import argparse
import collections
import json
import mmap
import os
import struct
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding, apply_rotary_pos_emb

from torch.nn.attention import SDPBackend, sdpa_kernel

from cpu_lm_head_ops import HEAD_ORDER_FILE, TwoStageCPUHead, load_head_order
from cuda_decode_attn_ops import (DecodeAttnWorkspace, decode_attention, decode_attention_q8, decode_attention_q8_mq,
                                  decode_attention_q8_ptr, dequantize_kv, fwht128, kv_store_q8, kv_store_q8_ptr,
                                  mq_ws_floats, new_q8_cache, q8_mq_split_fn, q8_rec_bytes, q8_split_fn, q8_views)
from cuda_kv_offload_ops import H2D, alloc_pinned, get_offload_ext
from cuda_nf4_hadamard_ops import NF4HadamardLinear, NF4Qwen3Attention, NF4Qwen3MLP, get_ext, set_prefill_tc
from run_qwen3_int2 import CPUEmbeddingWrapper, CPUHeadWrapper, sample_next_token

CUDA_DEVICE = "cuda:0"
DEFAULT_CKPT = "./qwen3-8b-nf4-hadamard"
# Q8 cache (bench_nf4_kv.py --phase speed, logs/bench_nf4_kv_speed.json; prompt = len - 80 tokens): Shared Usage
# flat at 2048 / 2560 / 3072 (max dedicated 3813 / 3853 / 3927 MiB), 4096 spilled (+12 MiB, 4016-token prefill 49 s).
# This GPU spilled from ~3930 MiB dedicated in other runs, so 3072 has ~3 MiB of headroom on a near-full prompt;
# 2560 keeps ~75 MiB. (FP16 cache, --kv-fp16: 1024; 2048 spilled.)
DEFAULT_MAX_CACHE_LEN = 2560
DEFAULT_MAX_CACHE_LEN_FP16 = 1024
# --kv-offload pinned: the Q8 cache of all 36 layers lives in pinned host RAM (73.1 KiB/token: 1.14 GiB at 16,384);
# the GPU holds a pool of layer regions (below) that a copy stream refills ahead of the compute (bench_pcie_overlap.py:
# 12.3 GB/s H2D, overlap 0.84-0.94 inside the decode graph).
DEFAULT_KV_OFFLOAD = "pinned"
DEFAULT_MAX_CTX_PINNED = 16384
# Pinned-mode GPU pool (PROJECT_HANDOFF §4n): sized from a VRAM budget instead of 2 x max_ctx. The budget is the target
# peak dedicated VRAM of the process (Windows / nvidia-smi); this GPU spills past ~3,930 MiB, 3,835 leaves ~95 MiB for
# the desktop. Pool = budget - (allocated at decoder build + POOL_OVERHEAD_MIB), at least DEFAULT_KV_RING x max_ctx
# records (the ring must hold full-context layers) and at most 36 x max_ctx. The extra regions keep more layers
# resident; the rotating layers cycle through DEFAULT_KV_RING slots, so the copy stream can run ring - 1 layers ahead.
DEFAULT_VRAM_BUDGET_MIB = 3835
# dedicated peak - allocated at build - pool: CUDA context, cuBLAS / graph / attention workspaces, prefill transients.
# Calibrated on the 2-slot pool (65 MiB at 16K): 3,767 MiB peak (15,360-token prefill) - 3,436 allocated - 65 = 266.
POOL_OVERHEAD_MIB = 270
DEFAULT_KV_RING = 3
# Decode attention grid (graph mode, Q8): "live" resizes the 36 attention kernel nodes to the plan capacity (512-token
# steps) before a replay, "full" keeps the captured max_ctx / 64 blocks per kv head (A/B). Same kernel: bit-identical.
DEFAULT_ATTN_GRID = "live"
MAX_CTX_LIMIT = 32768                       # decode-attention kernel: <= 512 pieces of 64 keys
# Head / GPU overlap (graph mode + TwoStageCPUHead): the CPU scores the first OVERLAP_ROWS frequency-ordered scout
# rows, launches the next decode step on their argmax and finishes the head while the GPU runs (PROJECT_HANDOFF §4j).
# Prefill attention once a chunk attends to > Q8_PER_HEAD_FROM keys: "flash" = one fp16 memory-efficient SDPA call per
# kv head (tensor cores, fp32 softmax / accumulation), "fp32" = fp32 math SDPA in query blocks (the reference; A/B).
# 15,360 tokens: 167 -> 440 tok/s, KL vs fp32 7.6e-5 (split3 control 1.0e-4), top-1 100 % (PROJECT_HANDOFF §4l).
DEFAULT_PREFILL_ATTN = "flash"
DEFAULT_OVERLAP_ROWS = 16384               # vs 8192: +1-2.6 tok/s on 300-token chat / code (hit rate +4-7 points)
# Prompt-lookup speculative decoding (PROJECT_HANDOFF §4s): when the last n tokens (n = 4, then 3, then 2) occurred
# earlier in the prompt + reply, the SPEC_K tokens that followed them are verified in one M = SPEC_K + 1 replay
# (§4r verify graph); every emitted token is bit-identical to plain decode. M = 4: the batched kernels meet their
# targets there (M = 8 costs 2.5x a decode step at 512 and a 2nd graph would cross the VRAM cap).
DEFAULT_SPECULATIVE = True
SPEC_K = 3
SPEC_NGRAMS = (4, 3, 2)


def default_cache_len(kv_dtype, kv_offload="none"):
    if kv_dtype != "q8":
        return DEFAULT_MAX_CACHE_LEN_FP16
    return DEFAULT_MAX_CTX_PINNED if kv_offload == "pinned" else DEFAULT_MAX_CACHE_LEN
# static KV cache format: "q8" = per-(kv head, slot) symmetric INT8 + fp16 scale (73 KiB/token), "fp16" (144 KiB/token)
DEFAULT_KV_DTYPE = "q8"
# per-(layer, kv head) post-RoPE key mean subtracted before the Q8 key rotation (calibrate_kv_center.py)
KV_CENTER_FILE = "kv_key_center.safetensors"
# rows of the INT8 scout re-scored with the exact FP16 lm_head rows (bench_nf4_head.py)
DEFAULT_HEAD_TOPK = 512
# top_k = 0 sampling only (full-vocabulary softmax): escalate / full FP16 while the rows left with INT8 values hold
# more than this softmax mass at the sampling temperature (default spec: T = 1, the former guard). Greedy and top-k
# sampling are certified exact instead (cpu_lm_head_ops.py, bench_head_cert.py).
DEFAULT_HEAD_GUARD = 1e-2
FUSED = {"self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"}


ST_DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.int8,
             "U8": torch.uint8, "I32": torch.int32, "I64": torch.int64}


class ReadOnlySafetensors:
    """A safetensors file through a read-only memory map (PROJECT_HANDOFF §4m).

    safetensors' safe_open maps the file copy-on-write (PAGE_WRITECOPY), and Windows charges the process commit for
    the WHOLE view while any tensor of it is alive: embed_tokens + lm_head kept 2.37 GB of private commit, and each
    layer shard added its full size during the load. A read-only view (ACCESS_READ) is file-backed: no commit charge,
    the pages count in the working set only once touched, and the OS can drop and re-read them. get_tensor returns
    zero-copy views into the map: they must never be written (an access violation)."""

    def __init__(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
            self.header.pop("__metadata__", None)
            self.mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.base = 8 + n

    def keys(self):
        return list(self.header)

    def get_tensor(self, k):
        h = self.header[k]
        s, e = h["data_offsets"]
        dt = ST_DTYPES[h["dtype"]]
        if e == s:
            return torch.empty(h["shape"], dtype=dt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # "The given buffer is not writable"
            t = torch.frombuffer(self.mm, dtype=dt, count=(e - s) // dt.itemsize, offset=self.base + s)
        return t.view(h["shape"])                         # frombuffer keeps the map alive


def load_nf4_model(checkpoint_dir=DEFAULT_CKPT, lm_head_cuda=False, verbose=True, fp16_head=False,
                   head_topk=DEFAULT_HEAD_TOPK, head_guard=DEFAULT_HEAD_GUARD, kv_center=True):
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
        # read-only maps: embed_tokens / lm_head stay file-backed views (no private commit); layer tensors are read
        # straight from the map into their GPU buffers (no CPU copy of the shard)
        f = ReadOnlySafetensors(os.path.join(checkpoint_dir, shard))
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
                    model.lm_head = TwoStageCPUHead(t, topk=head_topk, guard=head_guard,
                                                    order=load_head_order(checkpoint_dir))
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
        log(f"[load] lm_head: two-stage (INT8 scout {hd.features['isa']}, {hd.threads} threads, rows in "
            f"{'token-frequency' if hd.ordered else 'token-id (no ' + HEAD_ORDER_FILE + ')'} order; certified FP16 "
            f"re-score {' -> '.join(map(str, hd.levels))} rows, then the full FP16 head; top_k = 0 sampling: mass guard "
            f"{hd.guard:g}); INT8 copy built in {hd.quantize_s:.1f}s; CPU RAM {hd.ram_bytes() / 1024 ** 3:.2f} GiB")
    elif not lm_head_cuda:
        log("[load] lm_head: FP16 on CPU (--fp16-head)")
    # Q8 KV cache key centers (optional: without them the Q8 keys are only Hadamard-rotated)
    model.kv_key_center = None
    kc_path = os.path.join(checkpoint_dir, KV_CENTER_FILE)
    if kv_center and os.path.exists(kc_path):
        with safe_open(kc_path, framework="pt", device="cpu") as f:
            kc = f.get_tensor("k_center")
        assert kc.shape == (n_layers, config.num_key_value_heads, 128), f"{KV_CENTER_FILE}: {tuple(kc.shape)}"
        model.kv_key_center = kc.to(CUDA_DEVICE, torch.float32).contiguous()
        log(f"[load] Q8 KV key centers: {KV_CENTER_FILE}")
    elif kv_center:
        log(f"[load] no {KV_CENTER_FILE} (run calibrate_kv_center.py): Q8 keys are rotated but not centered")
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

    Q8 cache: per layer uint8 [max_cache_len, 2080] token-major records (cuda_decode_attn.cu).
    kv_offload="none"    all 36 layers on the GPU (73.1 KiB/token).
    kv_offload="pinned"  all 36 layers in one pinned host block; the GPU holds a pool sized from vram_budget_mib.
                   Prefill / eager decode use 2 slots of one layer each (layer i computes on slot i & 1 while a copy
                   stream fills slot (i + 1) & 1). The decode graph re-plans the pool by fill: layers 0..R-1 stay
                   resident, the others cycle through `ring` slots, and layer i's copy (its filled slots 0 .. n-1,
                   one contiguous cudaMemcpyAsync) waits until layer i - ring released that slot, so the copies run
                   up to ring - 1 layers ahead. kv_store_q8 writes each new token into the slot and, through the mapped
                   pointer, into the host block. Same bytes, same kernels: bit-identical to "none". In the CUDA graph
                   the copies are memcpy nodes re-pointed / resized before each replay (cudaGraphExecMemcpyNodeSetParams1D),
                   the kernels read each layer's cache address from a device pointer table.

    Static-mode prefill runs the prompt in PREFILL_CHUNK-token chunks straight into the static cache; attention
    is math SDPA on fp32 inputs (what the eager path computes) in query blocks of <= PREFILL_SCORE_BUDGET scores,
    so memory is O(T). The HF path materializes all T x T scores at once (no flash attention in Windows torch
    builds: 1.2 GiB at T=1968) and spills past dedicated VRAM. Only the last position goes through the final
    norm and lm_head (bit-identical to slicing the full logits). lm_head and the embedding stay on the CPU.
    """

    PREFILL_CHUNK = 512
    PREFILL_SCORE_BUDGET = 1 << 22          # fp32 scores per attention block (16 MiB), FP16 cache
    Q8_SCORE_BUDGET = 1 << 21               # fp32 scores per (kv head, query block) of the Q8 cache prefill (8 MiB)
    Q8_PER_HEAD_FROM = 1024                 # Q8 prefill attention per kv head once a chunk attends to > 1024 slots

    SPEC_WINDOW, SPEC_MIN_HIT, SPEC_PAUSE = 32, 0.4, 64   # overlap guard: hit rate over the last 32 guesses < 40 %
                                                          # -> plain steps for 64 tokens (doubling up to 1024 while
                                                          # the probes keep failing), then probe again

    def __init__(self, model, max_cache_len=None, mode="graph", kv_dtype=DEFAULT_KV_DTYPE, kv_offload=None,
                 overlap_rows=None, prefill_attn=None, vram_budget_mib=None, kv_ring=None, attn_grid=None,
                 verify_m=()):
        assert mode in ("graph", "static", "dynamic"), mode
        self.prefill_attn = prefill_attn or DEFAULT_PREFILL_ATTN
        self.attn_grid = attn_grid or DEFAULT_ATTN_GRID
        assert self.attn_grid in ("live", "full"), self.attn_grid
        assert self.prefill_attn in ("flash", "fp32"), self.prefill_attn
        # head / GPU overlap: 0 = off (--no-overlap); only the graph path with a TwoStageCPUHead speculates
        self.overlap_rows = DEFAULT_OVERLAP_ROWS if overlap_rows is None else int(overlap_rows)
        self._spec = None                     # (slot, token) of the step launched on the head's early guess
        self._spec_hist = collections.deque(maxlen=self.SPEC_WINDOW)
        self._spec_pause = self._spec_fails = 0
        self.reset_spec_stats()
        assert kv_dtype in ("q8", "fp16"), kv_dtype
        if kv_offload is None:
            kv_offload = DEFAULT_KV_OFFLOAD if (kv_dtype == "q8" and mode != "dynamic") else "none"
        assert kv_offload in ("none", "pinned"), kv_offload
        assert kv_offload == "none" or (kv_dtype == "q8" and mode != "dynamic"), "--kv-offload pinned needs the Q8 cache"
        max_cache_len = max_cache_len or default_cache_len(kv_dtype, kv_offload)
        self.model, self.mode, self.max_cache_len = model, mode, max_cache_len
        self.kv_dtype = kv_dtype if mode != "dynamic" else "fp16"
        self.kv_offload = kv_offload
        self.offload = kv_offload == "pinned"
        self.seq_len = 0
        self.cache = None
        self.graph = None
        self.capture_s = 0.0
        self.kv_bytes = self.host_bytes = 0
        self.ring = 2                           # pinned: rotating GPU slots of the decode graph (2 for prefill / eager)
        self._verify, self._vpending, self.guess_filter = {}, None, None
        if mode == "dynamic":
            return
        assert max_cache_len % 64 == 0 and 64 <= max_cache_len <= MAX_CTX_LIMIT, \
            f"--max-cache-len must be a multiple of 64 in [64, {MAX_CTX_LIMIT}]"
        cfg = model.config
        a0 = model.model.layers[0].self_attn
        n_layers = len(model.model.layers)
        self.n_kv, self.head_dim = cfg.num_key_value_heads, a0.head_dim
        self.n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
        kw = dict(dtype=torch.float16, device=CUDA_DEVICE)
        self.q8 = kv_dtype == "q8"
        if self.q8:          # token-major records: codes + per-(kv head, slot) fp16 scales; keys stored as H128 (k - center)
            self.rec = q8_rec_bytes(self.n_kv)
            if self.offload:
                ext = get_offload_ext()
                self.kv_host = alloc_pinned(n_layers * max_cache_len * self.rec).view(n_layers, max_cache_len, self.rec)
                self.kv_host.zero_()
                dev_base, host_base = ext.device_ptr(self.kv_host), self.kv_host.data_ptr()
                lay_bytes = max_cache_len * self.rec
                self.mirror = [dev_base + i * lay_bytes for i in range(n_layers)]      # kernels write through these
                self.host_src = [host_base + i * lay_bytes for i in range(n_layers)]   # H2D copy sources
                # GPU pool sized from the VRAM budget (>= ring x max_cache_len records). Prefill (and eager decode)
                # use its first 2 max_cache_len slots. The decode graph re-plans the pool by fill: capacity S, layers
                # 0..R-1 resident (only the new token is written), the others cycle through `ring` slots of S records
                # (_plan / _base)
                full = max_cache_len * self.rec
                ring = DEFAULT_KV_RING if kv_ring is None else int(kv_ring)
                assert 2 <= ring <= 8, "--kv-ring: 2..8 slots"
                self.vram_budget_mib = DEFAULT_VRAM_BUDGET_MIB if vram_budget_mib is None else int(vram_budget_mib)
                avail = (self.vram_budget_mib - POOL_OVERHEAD_MIB) * 2 ** 20 - torch.cuda.memory_allocated()
                pool = min(n_layers * full, max(2 * full, avail // self.rec * self.rec))
                self.ring = min(ring, pool // full)            # the ring must fit at full context (fixed graph waits)
                if self.ring < ring:
                    print(f"[decode] --vram-budget-mib {self.vram_budget_mib}: pool {pool / 2 ** 20:.0f} MiB holds "
                          f"{self.ring} full-context ring slots (asked {ring})")
                self.kv_pool = torch.zeros(pool, dtype=torch.uint8, device=CUDA_DEVICE)
                self.kv_slot = self.kv_pool[:2 * full].view(2, max_cache_len, self.rec)
                self.kv = [self.kv_slot[i & 1] for i in range(n_layers)]
                self.kv_ptr = torch.tensor([t.data_ptr() for t in self.kv], dtype=torch.int64, device=CUDA_DEVICE)
                self._plan_cur = (max_cache_len, 0)            # plan the pointer table / memcpy nodes hold
                self._res_plan, self._res_valid = None, 0      # resident regions: plan, tokens they hold
                self.copy_stream = torch.cuda.Stream()
                self.ev_copied = [torch.cuda.Event() for _ in range(n_layers)]
                self.ev_free = [torch.cuda.Event() for _ in range(n_layers)]
                self.ev_pref = torch.cuda.Event()
                self._pref = self._pref_plan = None    # graph mode: tokens / plan of the copies queued for the next step
                self.overlap_prefetch = True   # queue those copies inside the CPU lm_head (False: after it; A/B)
                self.host_bytes = self.kv_host.nbytes
                self.kv_bytes = self.kv_pool.nbytes
            else:
                self.kv = [new_q8_cache(max_cache_len, self.n_kv, CUDA_DEVICE) for _ in range(n_layers)]
                self.mirror = [0] * n_layers
                self.kv_bytes = sum(t.nbytes for t in self.kv)
            kc = getattr(model, "kv_key_center", None)
            self.kmu = [None if kc is None else kc[i] for i in range(n_layers)]
        else:
            shape = (1, self.n_kv, max_cache_len, self.head_dim)
            self.k = [torch.zeros(shape, **kw) for _ in range(n_layers)]
            self.v = [torch.zeros(shape, **kw) for _ in range(n_layers)]
            self.kv_bytes = 2 * sum(t.nbytes for t in self.k)
        self.inp = torch.zeros(1, 1, cfg.hidden_size, **kw)
        self.gout = torch.zeros(1, 1, cfg.hidden_size, **kw)    # written by the decode graph / body
        self.out = torch.zeros(1, 1, cfg.hidden_size, **kw)     # hidden state of the last committed step
        self.pos = torch.zeros(1, dtype=torch.long, device=CUDA_DEVICE)
        self.pos_ids = self.pos.view(1, 1)
        self.slots = torch.arange(max_cache_len, device=CUDA_DEVICE)
        self.attn_ws = DecodeAttnWorkspace(cfg.num_attention_heads, max_cache_len, CUDA_DEVICE)
        self._fetch_nodes = None          # graph mode + offload: memcpy node per layer 2..35, in layer order
        self._attn_nodes = None           # graph mode, q8, attn_grid "live": the 36 attention kernel nodes
        self._verify, self._vpending = {}, None     # multi-token verify graphs by M (speculative decoding)
        self.guess_filter = None          # Speculator: skip the overlap launch when the guess would start a draft
        if mode == "graph":
            self._capture()
            for vm in sorted(set(int(x) for x in verify_m)):
                self._capture_verify(vm)  # while the cache is empty: the warm-up writes slots 0 .. M - 1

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

    # --- pinned-RAM cache: copy-stream prefetch of one layer's filled slots into its GPU slot ---
    def _fork_fetch(self):
        """Copy stream starts after everything already queued on the compute stream (slots are free)."""
        self.copy_stream.wait_stream(torch.cuda.current_stream())

    def _fetch(self, i, n_tok, ring=2):
        """Slots 0..n_tok-1 of layer i: host block -> its GPU slot (prefill / eager: i & 1; the decode graph re-points
        the copy per plan), on the copy stream; waits until layer i - ring (the slot's previous user) finished its
        attention. Records ev_copied[i]."""
        cs = self.copy_stream
        with torch.cuda.stream(cs):
            if i >= ring:
                cs.wait_event(self.ev_free[i - ring])
            if n_tok > 0:
                get_offload_ext().memcpy_async(self.kv[i].data_ptr(), self.host_src[i], n_tok * self.rec, H2D)
            self.ev_copied[i].record(cs)

    def _join_fetch(self):
        torch.cuda.current_stream().wait_stream(self.copy_stream)

    PLAN_STEP = 512                         # decode pool capacity granularity (tokens)

    def _plan(self, n_slots):
        """Decode pool layout for a step that needs slots 0..n_slots-1: (S, R) = capacity S >= n_slots (multiple of
        PLAN_STEP), layers 0..R-1 resident in their own S-slot regions, the rest cycling through `ring` regions.
        R = pool / S - ring, or all layers when the pool holds every layer (PROJECT_HANDOFF §4n)."""
        S = min(self.max_cache_len, -(-n_slots // self.PLAN_STEP) * self.PLAN_STEP)
        regions = self.kv_pool.numel() // (S * self.rec)
        n = len(self.kv)
        R = n if regions >= n else max(0, regions - self.ring)
        return S, R

    def resident_summary(self, fills=(512, 2048, 4096, 8192, 16384)):
        """Resident layers per fill, e.g. '36 @512, 32 @2K, ...' (pinned mode)."""
        out = []
        for f in fills:
            if f <= self.max_cache_len:
                out.append(f"{self._plan(f)[1]} @{f // 1024}K" if f >= 1024 else f"{self._plan(f)[1]} @{f}")
        return ", ".join(out)

    def _base(self, plan, i):
        S, R = plan
        j = i if i < R else R + (i - R) % self.ring
        return self.kv_pool.data_ptr() + j * S * self.rec

    def _prefetch_next(self, n_tok):
        """Graph mode, before the replay that writes slot n_tok: on the copy stream, slots 0..n_tok-1 of the two
        first rotating layers (R, R + 1) and, if the resident regions do not hold those tokens under this plan, of
        the resident layers 0..R-1. step() queues this right after the lm_head's D2H, so it runs while the CPU
        computes the logits; the replay waits on ev_pref."""
        self._prefetch(n_tok, self._plan(n_tok + 1))

    def _pref_covers(self, p, need):
        """The queued prefetch serves a replay writing slots from p under a plan of capacity >= need[0]: it copied at
        least slots 0..p-1 (later slots are rewritten before they are read) under a plan at least that large (a
        larger plan is as valid, with fewer resident layers; verify() queues one for either next launch)."""
        return self._pref is not None and self._pref >= p and self._pref_plan[0] >= need[0]

    def _prefetch(self, n_tok, plan):
        """_prefetch_next under an explicit plan (capacity >= n_tok + the tokens of the next launch)."""
        S, R = plan
        # resident regions valid for slots 0..n_tok-1 under this plan (slots beyond are rewritten before any read)
        refetch = not (self._res_plan == plan and self._res_valid >= n_tok)
        layers = list(range(R)) if refetch else []
        layers += [i for i in (R, R + 1) if i < len(self.kv)]
        self._fork_fetch()
        cs = self.copy_stream
        with torch.cuda.stream(cs):
            if n_tok > 0:
                for i in layers:
                    get_offload_ext().memcpy_async(self._base(plan, i), self.host_src[i], n_tok * self.rec, H2D)
            self.ev_pref.record(cs)
        if refetch:
            self._res_plan, self._res_valid = plan, n_tok
        self._pref, self._pref_plan = n_tok, plan

    def _apply_plan(self, p, plan):
        """Point the graph at `plan` for the replay that writes slot p: pointer table (when the plan changed) and
        the memcpy nodes of layers 2..35 (re-pointed / resized every step: layers already in place copy one
        record, the same bytes again, since a node cannot copy 0 bytes)."""
        S, R = plan
        if plan != self._plan_cur:
            self.kv_ptr.copy_(torch.tensor([self._base(plan, i) for i in range(len(self.kv))], dtype=torch.int64))
            self._plan_cur = plan
        nodes = self._fetch_nodes
        sizes = [(1 if i < R + 2 else max(1, p)) * self.rec for i in range(2, len(self.kv))]
        get_offload_ext().set_memcpy_sizes(self._exec, [n[0] for n in nodes],
                                           [self._base(plan, i) for i in range(2, len(self.kv))],
                                           [n[2] for n in nodes], sizes, H2D)

    # --- one decode step for the token in self.inp at position self.pos (attends to slots 0..pos) ---
    def _body(self, fetch_tokens=0, prefetched=False):
        """fetch_tokens (offload): slots copied per layer = tokens already cached (eager: self.seq_len; graph capture:
        a placeholder, re-pointed / resized before every replay). prefetched (graph mode): layers 0 and 1 are in
        place before the replay (_prefetch_next); layers 2..35 are copied here, and the kernels read each layer's
        cache address from the pointer table kv_ptr, so _apply_plan can move layers between replays."""
        m = self.model.model
        h = self.inp
        cos, sin = m.rotary_emb(h, self.pos_ids)
        n_layers = len(m.layers)
        first = 2 if prefetched else 0                 # first layer copied inside the body
        use_ptr = self.offload and prefetched
        ring = self.ring if prefetched else 2          # graph: re-planned ring slots; eager: the 2 prefill slots
        ahead = ring - 1                               # layer i + ahead is fetched before layer i computes
        if self.offload:
            self._fork_fetch()
            for j in range(first, min(ahead, n_layers)):
                self._fetch(j, fetch_tokens, ring)
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            if self.offload and first <= i + ahead < n_layers:
                self._fetch(i + ahead, fetch_tokens, ring)
            residual = h
            q, k, v = self._qkv(a, layer.input_layernorm(h), 1, cos, sin)
            if self.q8:
                if self.offload and i >= first:
                    torch.cuda.current_stream().wait_event(self.ev_copied[i])
                if use_ptr:
                    ptr = self.kv_ptr[i:i + 1]
                    kv_store_q8_ptr(k, v, ptr, self.pos, self.kmu[i], True, self.mirror[i])
                    o = decode_attention_q8_ptr(q, ptr, self.max_cache_len, self.n_kv, self.pos, self.attn_ws,
                                                a.scaling, rot_q=True)                                 # [heads, d]
                else:
                    kv_store_q8(k, v, self.kv[i], self.pos, self.kmu[i], True, self.mirror[i])
                    o = decode_attention_q8(q, self.kv[i], self.pos, self.attn_ws, a.scaling, rot_q=True)
                if self.offload:
                    self.ev_free[i].record()
            else:
                self.k[i].index_copy_(2, self.pos, k)
                self.v[i].index_copy_(2, self.pos, v)
                o = decode_attention(q, self.k[i], self.v[i], self.pos, self.attn_ws, a.scaling)   # [heads, d]
            h = residual + a.o_proj(o.reshape(1, 1, -1))
            residual = h
            h = residual + layer.mlp(layer.post_attention_layernorm(h))
        self.gout.copy_(m.norm(h))
        if self.offload:
            self._join_fetch()

    @torch.no_grad()
    def _capture(self):
        t0 = time.perf_counter()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):          # warm-up: NF4 smem attributes, allocator
            for _ in range(2):
                self._body(fetch_tokens=1, prefetched=True)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        live_grid = self.q8 and self.attn_grid == "live"
        self.graph = torch.cuda.CUDAGraph(keep_graph=self.offload or live_grid)
        with torch.cuda.graph(self.graph):
            # memcpy nodes (layers 2..35) captured full-size, resized before each replay
            self._body(fetch_tokens=self.max_cache_len, prefetched=True)
        if self.offload or live_grid:
            self.graph.instantiate()
            self._exec = int(self.graph.raw_cuda_graph_exec())
        if live_grid:          # the 36 q8 attention launches: grid follows the plan capacity (_set_attn_grid)
            nodes = get_offload_ext().graph_kernel_nodes(int(self.graph.raw_cuda_graph()), q8_split_fn())
            assert len(nodes) == len(self.kv), f"expected one q8 attention node per layer, got {len(nodes)}"
            self._attn_nodes, self._attn_grid_cur = nodes, -(-self.max_cache_len // 64)
        if self.offload:
            ext = get_offload_ext()
            nodes = [n for n in ext.graph_memcpy_nodes(int(self.graph.raw_cuda_graph())) if n[4] == H2D]
            by_src = {n[2]: n for n in nodes}
            srcs = self.host_src[2:]
            assert len(nodes) == len(srcs) and all(s in by_src for s in srcs), \
                f"expected one H2D memcpy node per layer 2..{len(self.host_src) - 1}, got {len(nodes)}"
            self._fetch_nodes = [(by_src[s][0], by_src[s][1], s) for s in srcs]
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.capture_s = time.perf_counter() - t0


    def _embed(self, ids_cpu):
        return self.model.model.embed_tokens(ids_cpu)

    def _attend_q8(self, i, q, e, n, mask, scale):
        """Chunk attention on the int8 cache (slots 0..e-1 dequantized to fp32), math SDPA. The cached keys are
        H128 (k - center), so q is rotated by the same orthonormal Hadamard (fwht128: the kernel's butterfly order,
        bit-identical; the center needs no correction). e <= Q8_PER_HEAD_FROM: all kv heads at once (few launches,
        short prompts); longer: one kv head at a time with its n_rep query heads stacked (O(e) VRAM per head instead
        of fp32 copies of the whole cache)."""
        if e > self.Q8_PER_HEAD_FROM and self.prefill_attn == "flash":
            return self._attend_q8_flash(i, q, e, n, mask, scale)
        r_, d = self.n_rep, self.head_dim
        qg = q.unflatten(1, (self.n_kv, r_))                                     # [1, kv, rep, n, d] fp16 view
        kq, vq, ks, vs = q8_views(self.kv[i][:e], self.n_kv)                     # [e, kv, d] int8 / [e, kv] fp16
        o = torch.empty_like(q)
        with sdpa_kernel([SDPBackend.MATH]):
            if e <= self.Q8_PER_HEAD_FROM:
                kd = dequantize_kv(kq, ks).transpose(0, 1).unsqueeze(0).contiguous()   # [1, kv, e, d] fp32
                vd = dequantize_kv(vq, vs).transpose(0, 1).unsqueeze(0).contiguous()
                rows = max(16, self.PREFILL_SCORE_BUDGET // (self.n_kv * r_ * e))
                for r in range(0, n, rows):
                    rb = min(rows, n - r)
                    qb = fwht128(qg[:, :, :, r:r + rb].float()).reshape(1, self.n_kv, r_ * rb, d)
                    mb = mask[:, :, r:r + rb].expand(1, r_, rb, e).reshape(1, 1, r_ * rb, e)
                    ob = F.scaled_dot_product_attention(qb, kd, vd, attn_mask=mb, scale=scale)
                    o[:, :, r:r + rb] = ob.view(1, self.n_kv, r_, rb, d).flatten(1, 2)
                return o
            rows = max(16, self.Q8_SCORE_BUDGET // (r_ * e))
            for h in range(self.n_kv):
                kd = dequantize_kv(kq[:, h], ks[:, h]).contiguous().view(1, 1, e, d)     # [1, 1, e, d] fp32
                vd = dequantize_kv(vq[:, h], vs[:, h]).contiguous().view(1, 1, e, d)
                for r in range(0, n, rows):
                    rb = min(rows, n - r)
                    qb = fwht128(qg[:, h, :, r:r + rb].float()).reshape(1, 1, r_ * rb, d)
                    mb = mask[:, :, r:r + rb].expand(1, r_, rb, e).reshape(1, 1, r_ * rb, e)
                    ob = F.scaled_dot_product_attention(qb, kd, vd, attn_mask=mb, scale=scale)
                    o[:, h * r_:(h + 1) * r_, r:r + rb] = ob.view(1, r_, rb, d)
                del kd, vd
        return o

    def _attend_q8_flash(self, i, q, e, n, mask, scale):
        """--prefill-attn flash (chunks attending to > Q8_PER_HEAD_FROM keys): per kv head, the dequantized keys /
        values in fp16 (stride-0 expanded over its n_rep query heads) and the Hadamard-rotated queries in fp16 go
        through one memory-efficient SDPA call (fused QK^T / softmax / PV on tensor cores, fp32 softmax and
        accumulation, no score matrix in memory). Not bit-identical to the fp32 path: KL at the recompute noise floor."""
        r_, d = self.n_rep, self.head_dim
        qg = q.unflatten(1, (self.n_kv, r_))                                     # [1, kv, rep, n, d] fp16 view
        kq, vq, ks, vs = q8_views(self.kv[i][:e], self.n_kv)
        o = torch.empty_like(q)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            for h in range(self.n_kv):
                kd = dequantize_kv(kq[:, h], ks[:, h]).half().view(1, 1, e, d)
                vd = dequantize_kv(vq[:, h], vs[:, h]).half().view(1, 1, e, d)
                qb = fwht128(qg[:, h].float()).half()                            # [1, rep, n, d]
                ob = F.scaled_dot_product_attention(qb, kd.expand(1, r_, e, d), vd.expand(1, r_, e, d),
                                                    attn_mask=mask, scale=scale)
                o[:, h * r_:(h + 1) * r_] = ob.to(o.dtype)
                del kd, vd
        return o

    def _prefill_static(self, ids, all_positions=False, start=0):
        """Returns lm_head logits of the last position, or (all_positions=True) the final-norm hidden states of
        every position [1, T, hidden] (for held-out evaluation; no lm_head). start > 0: slots 0..start-1 already
        hold the KV of ids[:, :start] (prefix reuse); only positions start..T-1 are computed."""
        m = self.model.model
        t_total = ids.shape[1]
        outs = []
        self.drop_speculation()                # a pending speculative step's slot is overwritten / never committed
        if self.offload:                       # the chunks below reuse the pool as 2 max_cache_len slots
            self._pref, self._res_plan, self._res_valid = None, None, 0
        for s in range(start, t_total, self.PREFILL_CHUNK):
            e = min(t_total, s + self.PREFILL_CHUNK)
            n = e - s
            h = self._embed(ids[:, s:e])
            pos = torch.arange(s, e, device=CUDA_DEVICE)
            cos, sin = m.rotary_emb(h, pos.view(1, n))
            mask = (self.slots[:e].view(1, e) <= pos.view(n, 1)).view(1, 1, n, e)
            rows = max(16, self.PREFILL_SCORE_BUDGET // (self.n_kv * self.n_rep * e))
            start = pos[:1]
            if self.offload:                   # earlier chunks' slots 0..s-1 come from the host block
                self._fork_fetch()
                self._fetch(0, s)
            for i, layer in enumerate(m.layers):
                a = layer.self_attn
                if self.offload and i + 1 < len(m.layers):
                    self._fetch(i + 1, s)
                residual = h
                q, k, v = self._qkv(a, layer.input_layernorm(h), n, cos, sin)
                if self.q8:
                    if self.offload:
                        torch.cuda.current_stream().wait_event(self.ev_copied[i])
                    kv_store_q8(k, v, self.kv[i], start, self.kmu[i], True, self.mirror[i])
                    o = self._attend_q8(i, q, e, n, mask, a.scaling)
                    if self.offload:
                        self.ev_free[i].record()
                else:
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
            if self.offload:
                self._join_fetch()
            if all_positions:
                outs.append(m.norm(h))
            if e < t_total and e >= 1024:
                # the per-chunk attention buffers grow with e; drop the smaller cached blocks so the allocator's
                # reserved pool (what WDDM counts as dedicated VRAM) tracks the live peak on long prompts
                torch.cuda.empty_cache()
        if all_positions:
            return torch.cat(outs, dim=1)
        hl = m.norm(h[:, -1:])
        self.out.copy_(hl)                     # last prompt position's hidden state (prefix cache: full hits)
        return self.model.lm_head(hl)[:, -1, :]

    @torch.no_grad()
    def prefill_hidden(self, input_ids):
        """Static modes: runs the prompt through the cache like prefill() and returns the final-norm hidden
        states of every position [1, T, hidden] fp16 (teacher-forced evaluation of the cache format)."""
        assert self.mode != "dynamic"
        ids = input_ids.cpu()
        if ids.shape[1] > self.max_cache_len:
            raise ValueError(f"{ids.shape[1]} tokens do not fit --max-cache-len {self.max_cache_len}")
        hs = self._prefill_static(ids, all_positions=True)
        self.seq_len = ids.shape[1]
        return hs

    @torch.no_grad()
    def prefill(self, input_ids, last_only=False, start=0):
        """input_ids [1, T] (CPU or CUDA). Returns last-position logits [1, vocab] (fp16, cuda).
        Dynamic mode: last_only=True runs lm_head on the last position only (logits_to_keep=1).
        Static modes, start > 0 (multi-turn prefix reuse): the caller guarantees cache slots 0..start-1 hold the KV
        of input_ids[:, :start] (KV at a position depends only on the tokens up to it); 0 <= start < T."""
        ids = input_ids.cpu()
        t = ids.shape[1]
        if start:
            assert self.mode != "dynamic" and 0 < start < t, (self.mode, start, t)
        if self.mode == "dynamic":
            self.cache = DynamicCache()
            out = self.model(inputs_embeds=self._embed(ids), cache=self.cache, use_cache=True,
                             logits_to_keep=1 if last_only else 0)
            logits = out.logits[:, -1, :]
        else:
            if t >= self.max_cache_len:
                raise ValueError(f"prompt of {t} tokens does not fit --max-cache-len {self.max_cache_len}")
            logits = self._prefill_static(ids, start=start)
        self.seq_len = t
        return logits

    @torch.no_grad()
    def step(self, token_id):
        """Feeds one token (int) at position seq_len; returns its logits [1, vocab]."""
        ids = torch.tensor([[int(token_id)]])
        if self.mode == "dynamic":
            out = self.model(inputs_embeds=self._embed(ids), cache=self.cache, use_cache=True)
            self.seq_len += 1
            return out.logits[:, -1, :]
        p = self.seq_len
        if p >= self.max_cache_len:
            raise RuntimeError(f"static KV cache full ({self.max_cache_len} tokens); raise --max-cache-len")
        tok = int(token_id)
        spec, self._spec = self._spec, None
        if spec is not None:
            hit = spec == (p, tok)
            self._spec_hist.append(hit)
            self.spec_stats["hits" if hit else "misses"] += 1
            if not hit:
                self._unwind(spec[0])           # the guessed token's step ran at slot p: redo it with `tok`
        if spec is None or not hit:
            self._launch(p, tok)
        self.seq_len = p + 1
        return self._logits(p)

    # --- head / GPU overlap ---
    def reset_spec_stats(self):
        self.spec_stats = {"launched": 0, "hits": 0, "misses": 0, "dropped": 0, "paused_steps": 0}

    def _launch(self, p, tok):
        """Queue the decode step of token `tok` at slot p (writes slot p of every layer, self.out = its hidden)."""
        self.inp.copy_(self._embed(torch.tensor([[tok]])))
        self.pos.fill_(p)
        if self.mode != "graph":
            self._body(fetch_tokens=p)
            return
        if self.offload:
            if not self._pref_covers(p, self._plan(p + 1)):     # first step after a prefill (or a miss)
                self._prefetch_next(p)
            torch.cuda.current_stream().wait_event(self.ev_pref)
            self._apply_plan(p, self._pref_plan)
        if self._attn_nodes:
            self._set_attn_grid(p)
        self.graph.replay()
        if self.offload:
            self._pref = None                   # the replay reused the rotating slots
            self._res_valid = p + 1             # resident layers now hold slots 0..p

    def _set_attn_grid(self, p):
        """Attention grid for the replay that writes slot p: the plan capacity S / 64 pieces (S = slots 0..p rounded up
        to PLAN_STEP) instead of max_cache_len / 64, so short sequences do not schedule thousands of empty blocks. Same
        kernel and arguments (partials are indexed by num_splits): bit-identical. Changes once per 512 tokens."""
        S = min(self.max_cache_len, -(-(p + 1) // self.PLAN_STEP) * self.PLAN_STEP)
        g = -(-S // 64)
        if g != self._attn_grid_cur:
            get_offload_ext().set_kernel_grid_x(self._exec, self._attn_nodes, g)
            self._attn_grid_cur = g

    def _unwind(self, q):
        """A speculative step wrote slot q: slots 0..q-1 of the resident layers are intact (only slot q changed), the
        rotating slots are not. The slot itself is rewritten by the next step / prefill and is never committed."""
        if self.offload:
            self._pref = None
            if self._res_valid > q:
                self._res_valid = q

    def drop_speculation(self):
        """Forget a pending speculative step (generation ended: EOS / stop / max tokens, or a new prefill)."""
        if self._spec is not None:
            self._unwind(self._spec[0])
            self._spec = None
            self.spec_stats["dropped"] += 1

    # --- multi-token verify (speculative decoding, PROJECT_HANDOFF §4r) ---
    # verify(tokens) feeds M tokens at slots p .. p + M - 1 (p = seq_len) through one CUDA graph replay and returns the
    # M final-norm hidden states; row i is bit-identical to the hidden state step() leaves after feeding tokens[i]
    # behind tokens[:i]. Every op is row-exact against its M = 1 form: the NF4 multi-row GEMV (each weight block loaded
    # once for all rows, per-row fp32 order of the M = 1 kernel), the multi-query Q8 attention (each KV tile read once,
    # query m = the M = 1 kernel at position p + m), kv_store_q8 of M tokens (per-token quantization), and RMSNorm with
    # its fp32 mean taken row by row in the M = 1 shape (_rownorm). commit(n) keeps the first n tokens.

    def _rownorm(self, norm, x, M):
        """Qwen3RMSNorm of x [1, M, ...] row by row: equal to norm(x[:, i:i + 1]) for every i. torch picks its reduce
        configuration by shape (a [1, M, 4096] mean is not row-exact against [1, 1, 4096]), so each row's mean runs
        in the M = 1 shape; the elementwise ops are shape-independent and run batched."""
        xf = x.to(torch.float32)
        sq = xf.pow(2)
        var = torch.empty(sq.shape[:-1] + (1,), dtype=torch.float32, device=x.device)
        for i in range(M):
            torch.mean(sq[:, i:i + 1], -1, keepdim=True, out=var[:, i:i + 1])
        return norm.weight * (xf * torch.rsqrt(var + norm.variance_epsilon)).to(x.dtype)

    def _qkv_rows(self, a, x, M, cos, sin):
        """_qkv for M rows with row-exact norms. x [1, M, hidden] -> q, k, v [1, heads, M, d]."""
        q, k, v = a.qkv_proj(x).split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        q = self._rownorm(a.q_norm, q.reshape(1, M, -1, self.head_dim), M).transpose(1, 2)
        k = self._rownorm(a.k_norm, k.reshape(1, M, -1, self.head_dim), M).transpose(1, 2)
        v = v.reshape(1, M, -1, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    def _body_verify(self, st, fetch_tokens):
        """The decode body for st["M"] tokens at slots pos .. pos + M - 1. Pinned mode: rotating layers use a 2-slot
        ring (regions R, R + 1, prefetched like step()'s first two), the multi-query workspace the third ring region
        (_apply_verify_plan); layers 2..35 are copied here, the kernels read cache addresses from st["ptr"]."""
        m = self.model.model
        M = st["M"]
        h = st["inp"]
        pos_ids = (self.pos + st["ar"]).view(1, M)
        cos, sin = m.rotary_emb(h, pos_ids)
        n_layers = len(m.layers)
        if self.offload:
            self._fork_fetch()
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            if self.offload and 2 <= i + 1 < n_layers:
                self._fetch(i + 1, fetch_tokens, 2)
            residual = h
            q, k, v = self._qkv_rows(a, self._rownorm(layer.input_layernorm, h, M), M, cos, sin)
            if self.offload and i >= 2:
                torch.cuda.current_stream().wait_event(self.ev_copied[i])
            ptr = st["ptr"][i:i + 1]
            kv_store_q8_ptr(k, v, ptr, self.pos, self.kmu[i], True, self.mirror[i])
            o = decode_attention_q8_mq(q.transpose(1, 2)[0], ptr, self.max_cache_len, self.n_kv, self.pos, st["vws"],
                                       a.scaling, rot_q=True)                                        # [M, heads, d]
            if self.offload:
                self.ev_free[i].record()
            h = residual + a.o_proj(o.reshape(1, M, -1))
            residual = h
            h = residual + layer.mlp(self._rownorm(layer.post_attention_layernorm, h, M))
        st["gout"].copy_(self._rownorm(m.norm, h, M))
        if self.offload:
            self._join_fetch()

    @torch.no_grad()
    def _capture_verify(self, M):
        """Verify graph for M tokens (2..8). Called at build, while the cache is empty (the warm-up writes slots
        0 .. M - 1 of every layer)."""
        assert self.mode == "graph" and self.q8 and 2 <= M <= 8, "verify needs the graph mode, the Q8 cache, 2 <= M <= 8"
        t0 = time.perf_counter()
        cfg = self.model.config
        n = len(self.kv)
        dev = CUDA_DEVICE
        st = {"M": M, "inp": torch.zeros(1, M, cfg.hidden_size, dtype=torch.float16, device=dev),
              "gout": torch.zeros(1, M, cfg.hidden_size, dtype=torch.float16, device=dev),
              "ar": torch.arange(M, device=dev), "vws": torch.zeros(2, dtype=torch.long, device=dev),
              "ptr": torch.tensor([t.data_ptr() for t in self.kv], dtype=torch.int64, device=dev),
              "plan": None, "ws_cur": None, "grid": None}
        ns_full = self.max_cache_len // 64
        if self.offload:   # capture-time workspace (stride 1: only piece 0 is live at pos 0); replays use the pool
            st["ws_tmp"] = torch.zeros(mq_ws_floats(M, cfg.num_attention_heads, 1), dtype=torch.float32, device=dev)
            st["vws"].copy_(torch.tensor([st["ws_tmp"].data_ptr(), 1]))
        else:              # all-GPU cache: own workspace with the full stride
            st["ws"] = torch.zeros(mq_ws_floats(M, cfg.num_attention_heads, ns_full), dtype=torch.float32, device=dev)
            st["vws"].copy_(torch.tensor([st["ws"].data_ptr(), ns_full]))
        self.pos.zero_()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._body_verify(st, 1)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g):
            self._body_verify(st, self.max_cache_len)
        g.instantiate()
        st["graph"], st["exec"] = g, int(g.raw_cuda_graph_exec())
        ext = get_offload_ext()
        nodes = ext.graph_kernel_nodes(int(g.raw_cuda_graph()), q8_mq_split_fn(M))
        assert len(nodes) == n, f"expected one multi-query attention node per layer, got {len(nodes)}"
        st["attn_nodes"], st["grid"] = nodes, ns_full
        if self.offload:
            mc = [x for x in ext.graph_memcpy_nodes(int(g.raw_cuda_graph())) if x[4] == H2D]
            by_src = {x[2]: x for x in mc}
            srcs = self.host_src[2:]
            assert len(mc) == len(srcs) and all(x in by_src for x in srcs), \
                f"verify graph: expected one H2D memcpy node per layer 2..{n - 1}, got {len(mc)}"
            st["fetch_nodes"] = [(by_src[x][0], by_src[x][1], x) for x in srcs]
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        st["capture_s"] = time.perf_counter() - t0
        self._verify[M] = st

    @property
    def verify_sizes(self):
        """M values with a captured verify graph."""
        return tuple(sorted(self._verify))

    def _verify_ws(self, plan, M):
        """Pinned mode: pool offset of the multi-query workspace under plan (the region after the ring-2 regions, or
        after the resident layers when all are resident), or None if the pool has no room (verify unavailable)."""
        S, R = plan
        n = len(self.kv)
        off = ((R + 2) if R < n else n) * S * self.rec
        need = mq_ws_floats(M, self.model.config.num_attention_heads, S // 64) * 4
        return off if off + need <= self.kv_pool.numel() else None

    def can_verify(self, M):
        """A verify of M tokens can run now (graph captured, room in the cache and, pinned, for the workspace)."""
        p = self.seq_len
        if M not in self._verify or self.mode != "graph" or p + M > self.max_cache_len:
            return False
        return not self.offload or self._verify_ws(self._plan(p + M), M) is not None

    def _apply_verify_plan(self, st, p, plan):
        """Point the verify graph at plan: pointer table (ring-2 mapping), workspace address / stride, memcpy nodes of
        layers 2..35 (as _apply_plan), attention grid = S / 64 pieces (the partial stride)."""
        S, R = plan
        n = len(self.kv)
        base = self.kv_pool.data_ptr()
        ptrs = [base + (i if i < R else R + (i - R) % 2) * S * self.rec for i in range(n)]
        if st["plan"] != plan:
            st["ptr"].copy_(torch.tensor(ptrs, dtype=torch.int64))
            st["plan"] = plan
        ws = (base + self._verify_ws(plan, st["M"]), S // 64)
        if st["ws_cur"] != ws:
            st["vws"].copy_(torch.tensor(ws, dtype=torch.int64))
            st["ws_cur"] = ws
        sizes = [(1 if i < R + 2 else max(1, p)) * self.rec for i in range(2, n)]
        get_offload_ext().set_memcpy_sizes(st["exec"], [x[0] for x in st["fetch_nodes"]], ptrs[2:],
                                           [x[2] for x in st["fetch_nodes"]], sizes, H2D)
        if st["grid"] != S // 64:
            get_offload_ext().set_kernel_grid_x(st["exec"], st["attn_nodes"], S // 64)
            st["grid"] = S // 64

    @torch.no_grad()
    def verify(self, tokens):
        """Feeds the M = len(tokens) tokens at slots seq_len .. seq_len + M - 1 in one replay (can_verify(M) must
        hold) and returns their final-norm hidden states [M, hidden] (a view, valid until the next verify of this M).
        seq_len does not move: commit(n) keeps tokens[:n]. Afterwards (pinned) call prefetch_after_verify() while the
        CPU head scores the rows, so the next launch's first copies are queued."""
        M = len(tokens)
        st = self._verify[M]
        p = self.seq_len
        assert p + M <= self.max_cache_len, "verify past the cache"
        self.drop_speculation()
        st["inp"].copy_(self._embed(torch.tensor([list(tokens)])))
        self.pos.fill_(p)
        if self.offload:
            need = self._plan(p + M)
            if not self._pref_covers(p, need) or self._verify_ws(self._pref_plan, M) is None:
                self._prefetch(p, need)
            torch.cuda.current_stream().wait_event(self.ev_pref)
            self._apply_verify_plan(st, p, self._pref_plan)
        else:
            S = min(self.max_cache_len, -(-(p + M) // self.PLAN_STEP) * self.PLAN_STEP)
            if st["grid"] != S // 64:
                get_offload_ext().set_kernel_grid_x(st["exec"], st["attn_nodes"], S // 64)
                st["grid"] = S // 64
        st["graph"].replay()
        if self.offload:
            self._pref = None                   # the ring regions were reused
            self._res_valid = p + M             # resident regions: slots 0 .. p + M - 1 written under this plan
        self._vpending = (p, M, st)
        return st["gout"][0]

    def prefetch_after_verify(self):
        """Pinned mode, after verify() and its D2H: queue the next launch's first copies (slots 0 .. p + M - 1 of the
        two first rotating layers) under a plan that serves a step or a verify of up to M tokens at any accepted
        length, so they run while the CPU head scores the rows."""
        if not self.offload or self._vpending is None:
            return
        p, M, _ = self._vpending
        if p + M < self.max_cache_len:
            self._prefetch(p + M, self._plan(min(self.max_cache_len, p + 2 * M)))

    def commit(self, n):
        """Keep the first n (1..M) tokens of the last verify: seq_len = p + n, self.out = row n - 1. The slots of the
        rejected tokens are rewritten by the next launch before they are read."""
        p, M, st = self._vpending
        assert 1 <= n <= M, (n, M)
        self.seq_len = p + n
        self.out.copy_(st["gout"][:, n - 1:n])
        self._vpending = None

    def rewind(self, n):
        """Forget every slot from n on (seq_len = n <= seq_len): the next step / verify rewrites them (tests)."""
        assert self.mode != "dynamic" and 0 < n <= self.seq_len
        self.drop_speculation()
        self._vpending = None
        self.seq_len = n
        if self.offload:
            self._pref = None
            self._res_valid = min(self._res_valid, n)

    # --- prefix KV export / import (prefix_cache.py): the Q8 records, byte for byte ---
    @property
    def kv_layout(self):
        """(layers, record bytes) of the Q8 cache, None for the FP16 / dynamic caches."""
        return (len(self.kv), self.rec) if (self.mode != "dynamic" and self.q8) else None

    def export_kv(self, n):
        """Slots 0..n-1 of every layer: CPU uint8 [layers, n, rec] (a copy). Committed tokens only (n <= seq_len)."""
        assert self.kv_layout and 0 < n <= self.seq_len, (n, self.seq_len)
        torch.cuda.synchronize()               # every committed record has landed (kernels write the host mirror)
        if self.offload:
            return self.kv_host[:, :n].clone()
        return torch.stack([t[:n] for t in self.kv]).cpu()

    def import_kv(self, n, fill):
        """Overwrite slots 0..n-1 of every layer: fill(writer) calls writer(i) -> writable uint8 numpy array
        (n * rec bytes) for layer i and fills it. Afterwards seq_len = n (continue with prefill(start=n) / step())."""
        assert self.kv_layout and 0 < n <= self.max_cache_len
        self.drop_speculation()
        torch.cuda.synchronize()
        if self.offload:
            fill(lambda i: self.kv_host[i, :n].view(-1).numpy())
            self._pref, self._res_plan, self._res_valid = None, None, 0     # GPU slots: re-fetched from the host
        else:
            stage = torch.empty(len(self.kv), n * self.rec, dtype=torch.uint8)
            fill(lambda i: stage[i].numpy())
            for i, t in enumerate(self.kv):
                t[:n].view(-1).copy_(stage[i])
            torch.cuda.synchronize()
        self.seq_len = n

    def _spec_on(self):
        """Overlap guard: pause speculation for SPEC_PAUSE steps when the recent hit rate is below SPEC_MIN_HIT."""
        if self._spec_pause > 0:
            self._spec_pause -= 1
            self.spec_stats["paused_steps"] += 1
            if self._spec_pause == 0:
                self._spec_hist.clear()         # probe again with a fresh window
            return False
        h = self._spec_hist
        if len(h) == h.maxlen:
            if sum(h) < self.SPEC_MIN_HIT * len(h):        # pause; doubles after each failed probe (64 .. 1024)
                self._spec_pause = self.SPEC_PAUSE << min(self._spec_fails, 4)
                self._spec_fails += 1
                self.spec_stats["paused_steps"] += 1
                return False
            self._spec_fails = 0
        return True

    def _on_guess(self, q, guess):
        """Split hook: launch the next step on the early guess unless guess_filter declines it (the speculative
        decoder verifies drafted tokens instead when the guess would start a draft)."""
        if self.guess_filter is None or self.guess_filter(guess):
            self._speculate(q, guess)

    def _speculate(self, q, guess):
        """Split hook of the CPU head (runs while it scores the remaining rows): the next step on the early guess."""
        self._launch(q, guess)
        self._spec = (q, guess)
        self.spec_stats["launched"] += 1

    def _logits(self, p):
        """lm_head of the hidden state of slot p (self.out); queues the next step's KV prefetch (offload) and, when the
        overlap is on, the next step itself on the head's early guess."""
        self.out.copy_(self.gout)               # snapshot: a speculative replay overwrites gout
        head = self.model.lm_head
        prefetch = self.offload and self.mode == "graph"
        more = p + 1 < self.max_cache_len
        nxt = (lambda: self._prefetch_next(p + 1)) if (prefetch and more) else None
        if not hasattr(head, "after_d2h"):      # FP16 / CUDA head: prefetch after it
            logits = head(self.out)[:, -1, :]
            if nxt is not None:
                nxt()
            return logits
        spec = (self.mode == "graph" and more and self.overlap_rows > 0 and hasattr(head, "early_rows")
                and self._spec_on())
        if nxt is not None and not self.overlap_prefetch and not spec:
            logits = head(self.out)[:, -1, :]
            nxt()
            return logits
        head.after_d2h = nxt                    # queue the copies while the CPU computes the logits
        if spec:
            head.early_rows, head.on_guess = self.overlap_rows, (lambda g: self._on_guess(p + 1, g))
        try:
            return head(self.out)[:, -1, :]
        finally:
            head.after_d2h, head.early_rows, head.on_guess = None, 0, None

    def free(self):
        torch.cuda.synchronize()
        self._spec = None
        self.graph = None
        for name in ("k", "v", "kv", "kv_slot", "kv_pool", "kv_ptr", "kv_host", "kmu", "inp", "out", "gout", "cache",
                     "attn_ws"):
            if hasattr(self, name):
                setattr(self, name, None)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class PromptLookupDrafter:
    """n-gram prompt lookup: for the last n tokens (n = 4, then 3, then 2) the most recent earlier occurrence in the
    token history (prompt + reply) proposes the up to k tokens that followed it. One dict per n maps an n-gram to the
    index of the token after its latest occurrence; append() is O(len(ngrams)), draft() as well."""

    def __init__(self, ngrams=SPEC_NGRAMS, k=SPEC_K):
        self.ngrams, self.k = tuple(ngrams), int(k)
        self.reset([])

    def reset(self, ids):
        self.toks, self.index = [], {n: {} for n in self.ngrams}
        for t in ids:
            self.append(t)

    def sync(self, ids):
        """History = ids: extends when ids continue the current history (the next turn of a chat), else rebuilds."""
        ids = list(ids)
        if len(ids) >= len(self.toks) and ids[:len(self.toks)] == self.toks:
            for t in ids[len(self.toks):]:
                self.append(t)
        else:
            self.reset(ids)

    def append(self, t):
        toks, n_tok = self.toks, len(self.toks)
        for n in self.ngrams:                          # n-grams ending at the previous token now have a follower
            if n_tok >= n:
                self.index[n][tuple(toks[n_tok - n:])] = n_tok
        toks.append(int(t))

    def draft(self, extra=None):
        """(up to k proposed next tokens, n of the matching n-gram), or ([], 0). extra: a token not yet in the
        history, looked up as if appended (the overlap guess filter)."""
        n_max = max(self.ngrams)
        tail = self.toks[-n_max:] if extra is None else self.toks[-(n_max - 1):] + [int(extra)]
        n_tok = len(self.toks) + (extra is not None)
        for n in self.ngrams:
            if n_tok > n:
                j = self.index[n].get(tuple(tail[-n:]))
                if j is not None and j < len(self.toks):
                    return self.toks[j:j + self.k], n
        return [], 0


class Speculator:
    """Prompt-lookup speculative decoding on an NF4Decoder with a verify graph of M = k + 1 (PROJECT_HANDOFF §4s).

    The caller keeps its own token loop: it picks each token from logits() (or token() in greedy mode), processes
    it, and then calls feed(token), exactly where it would call decoder.step(token). Bit-identical to step():
      - feed(t): when a draft is pending and t equals its next token, t is already in the cache (nothing runs);
        otherwise the pending verify is committed up to the last matching token and t goes through a new verify
        (draft found, can_verify) or through decoder.step(t) (the overlapped M = 1 path).
      - verified rows are bit-identical to step()'s logits; the caller samples them in order with its own sampler
        and RNG, so seeded sampling draws the same numbers. Under a repetition penalty the head certifies row i with
        the penalty set plus the first i drafted tokens (what sequential decode would hold there).
      - finish(): commits the pending verify (seq_len = every fed token); call it before the turn ends.
    greedy_tokens=True (temperature 0 and no repetition penalty): the CPU head returns the certified argmax ids
    only (no logits); token() gives them.
    Cost gate (scheduling only, never the output): the speculator times its plain steps and its verifies (EMA of the
    wall time of feed(), so the head / GPU overlap and the context length are priced in) and tracks the tokens
    accepted per verify for each n-gram order. The plain step right after a verify has no overlapped launch to
    reuse, so it is timed separately (t_cold) and its extra cost is charged to the verify. A draft is verified only
    when (1 + expected accepted) x t_step > t_verify + (t_cold - t_step); nothing is drafted before a plain step was
    timed, and before the first verify t_verify = PRIOR_VERIFY x t_step. A gated order is probed after PROBE_EVERY
    skipped drafts so its estimate can recover; the interval doubles after each probe that does not pay (up to
    PROBE_MAX) and resets when one does.
    """

    EMA, PROBE_EVERY, PROBE_MAX = 0.3, 16, 256
    PRIOR_ACC = {4: 2.0, 3: 1.5, 2: 0.4}       # accepted tokens per verify before any evidence, by n-gram order
    PRIOR_VERIFY = 1.5                         # verify / step time before the first verify (§4r: 1.03-1.45 GPU)

    def __init__(self, decoder, head, k=SPEC_K, ngrams=SPEC_NGRAMS):
        self.dec, self.head, self.m = decoder, head, k + 1
        assert self.m in decoder.verify_sizes, f"decoder has no verify graph for M = {self.m}"
        self.drafter = PromptLookupDrafter(ngrams, k)
        self.vs = None
        self.greedy_tokens = False
        self.last_logits = None
        self.t_step = self.t_verify = self.t_cold = None       # EMA wall time: plain step / verify / step after one
        self.cold = False                                     # the last launch was a verify
        self.acc = {n: self.PRIOR_ACC.get(n, 1.0) for n in self.drafter.ngrams}   # EMA accepted per verify, by n
        self.skipped = {n: 0 for n in self.drafter.ngrams}
        self.probe_every = {n: self.PROBE_EVERY for n in self.drafter.ngrams}   # all reset by start()
        self.reset_stats()

    def reset_stats(self):
        self.stats = {"feeds": 0, "steps": 0, "verifies": 0, "drafted": 0, "accepted": 0, "skipped_guesses": 0,
                      "gated": 0, "by_n": {n: [0, 0] for n in self.drafter.ngrams}}     # n -> [verifies, accepted]

    def _ema(self, old, x):
        return x if old is None else old + self.EMA * (x - old)

    def _worth(self, n, probe=True):
        """Verify a draft from an n-gram of order n? (1 + E[accepted]) x step time vs verify time."""
        if self.t_step is None:
            return False                       # time a plain step first
        t_verify = self.t_verify if self.t_verify is not None else self.PRIOR_VERIFY * self.t_step
        extra = max(0.0, self.t_cold - self.t_step) if self.t_cold is not None else 0.0
        if (1.0 + self.acc[n]) * self.t_step > t_verify + extra:
            return True
        if probe:
            self.skipped[n] += 1
            if self.skipped[n] >= self.probe_every[n]:
                self.skipped[n] = 0
                return True
            self.stats["gated"] += 1
        return False

    def _paid(self, n, acc):
        """After a verify of order n kept acc drafted tokens: did it beat plain steps? (probe interval back-off)"""
        if self.t_step is None or self.t_verify is None:
            return True
        extra = max(0.0, self.t_cold - self.t_step) if self.t_cold is not None else 0.0
        return (1.0 + acc) * self.t_step > self.t_verify + extra

    def start(self, history, logits=None, greedy_tokens=False):
        """New generation: history = the prompt ids in the cache, logits = the prefill's last-position logits."""
        self.drafter.sync(history)
        self.vs, self.last_logits, self.greedy_tokens = None, logits, bool(greedy_tokens)
        self.cold = True                                      # the first step after a prefill has no overlap either
        # every estimate is per generation: acceptance depends on the prompt, step / verify times on the context
        # length and on the sampler (logits rows vs certified ids), so one request never gates the next
        self.t_step = self.t_verify = self.t_cold = None
        self.acc = {n: self.PRIOR_ACC.get(n, 1.0) for n in self.drafter.ngrams}
        self.skipped = {n: 0 for n in self.drafter.ngrams}
        self.probe_every = {n: self.PROBE_EVERY for n in self.drafter.ngrams}
        self.dec.guess_filter = self._guess_ok

    def _guess_ok(self, guess):
        """Overlap split hook: skip the speculative M = 1 launch when the guessed token would start a draft (the
        next feed verifies instead). Only a scheduling choice: outputs are unaffected."""
        d, n = self.drafter.draft(extra=guess)
        if d and self._worth(n, probe=False):
            self.stats["skipped_guesses"] += 1
            return False
        return True

    def logits(self):
        """[1, V] logits for the next pick (a verified row while a draft is pending)."""
        vs = self.vs
        if vs is not None:
            return vs["rows"][vs["i"]:vs["i"] + 1]
        return self.last_logits

    def token(self):
        """Greedy mode: the certified argmax of the next pick if a verify is pending, else None (use logits())."""
        vs = self.vs
        return vs["toks"][vs["i"]] if (vs is not None and vs["toks"] is not None) else None

    def feed(self, t, allow_draft=True):
        """t was picked and processed: put it in the cache (see the class doc). allow_draft=False: plain step
        (injected tokens follow, so a draft would not be used)."""
        t = int(t)
        st = self.stats
        st["feeds"] += 1
        self.drafter.append(t)
        vs = self.vs
        if vs is not None:
            i = vs["i"]
            if i < len(vs["draft"]) and t == vs["draft"][i]:
                vs["i"] = i + 1                        # already in the cache (verify slot p + i + 1)
                st["accepted"] += 1
                return
            self._resolve(i)                           # keep the verified tokens up to the previous pick
        draft, n = self.drafter.draft() if allow_draft else ([], 0)
        t0 = time.perf_counter()
        if draft and self.dec.can_verify(self.m) and self._worth(n):
            toks = [t] + draft + [draft[-1]] * (self.m - 1 - len(draft))
            hid = self.dec.verify(toks)
            out = self.head.forward_batch(hid, after_d2h=self.dec.prefetch_after_verify,
                                          logits=not self.greedy_tokens, extra_seen=toks[1:])
            self.vs = {"draft": draft, "n": n, "i": 0, "rows": None if self.greedy_tokens else out,
                       "toks": out if self.greedy_tokens else None}
            self.last_logits = None
            self.t_verify = self._ema(self.t_verify, time.perf_counter() - t0)
            self.cold = True
            st["verifies"] += 1
            st["drafted"] += len(draft)
            return
        self.last_logits = self.dec.step(t)
        dt = time.perf_counter() - t0
        if self.cold:
            self.t_cold = self._ema(self.t_cold, dt)
        else:
            self.t_step = self._ema(self.t_step, dt)
        self.cold = False
        st["steps"] += 1

    def _resolve(self, i):
        """The pending verify keeps its first i + 1 tokens; update the acceptance estimate of its n-gram order."""
        vs, self.vs = self.vs, None
        self.dec.commit(i + 1)
        n = vs["n"]
        self.acc[n] = self._ema(self.acc[n], float(i))
        if self._paid(n, float(i)):
            self.probe_every[n] = self.PROBE_EVERY
        else:
            self.probe_every[n] = min(self.PROBE_MAX, 2 * self.probe_every[n])
        bn = self.stats["by_n"][vs["n"]]
        bn[0] += 1
        bn[1] += i

    def finish(self):
        """End of the generation: commit a pending verify (seq_len = every fed token), unhook the overlap filter."""
        if self.vs is not None:
            self._resolve(self.vs["i"])
        self.dec.guess_filter = None

    def summary(self):
        st = self.stats
        v = st["verifies"]
        return (f"drafts {v} / {st['feeds']} feeds ({100 * v / max(st['feeds'], 1):.1f} %), accepted "
                f"{st['accepted']} / {st['drafted']} drafted ({st['accepted'] / max(v, 1):.2f} per verify), "
                f"{st['gated']} gated by cost")


def build_decoder(model, max_cache_len=None, cuda_graph=True, verbose=True, kv_dtype=DEFAULT_KV_DTYPE,
                  kv_offload=None, overlap_rows=None, prefill_attn=None, vram_budget_mib=None, kv_ring=None,
                  attn_grid=None, verify_m=()):
    dec = NF4Decoder(model, max_cache_len, "graph" if cuda_graph else "dynamic", kv_dtype=kv_dtype,
                     kv_offload=kv_offload if cuda_graph else "none", overlap_rows=overlap_rows,
                     prefill_attn=prefill_attn, vram_budget_mib=vram_budget_mib, kv_ring=kv_ring, attn_grid=attn_grid,
                     verify_m=verify_m if (cuda_graph and kv_dtype == "q8") else ())
    if verbose:
        if cuda_graph:
            where = (f"pinned RAM {dec.host_bytes / 1024 ** 2:.0f} MiB + GPU pool {dec.kv_bytes / 1024 ** 2:.0f} MiB "
                     f"(--vram-budget-mib {dec.vram_budget_mib}, ring {dec.ring}; resident layers "
                     f"{dec.resident_summary()})" if dec.offload else f"{dec.kv_bytes / 1024 ** 2:.0f} MiB")
            print(f"[decode] CUDA graph: static {'INT8 (Q8)' if dec.q8 else 'FP16'} KV cache {dec.max_cache_len} tokens "
                  f"({where}), "
                  f"captured in {dec.capture_s:.1f}s; head/GPU overlap "
                  f"{f'{dec.overlap_rows} rows' if dec.overlap_rows > 0 else 'off'}; "
                  f"prefill attention {dec.prefill_attn}; "
                  f"VRAM allocated {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GiB, "
                  f"reserved {torch.cuda.memory_reserved() / 1024 ** 3:.2f} GiB")
        else:
            print("[decode] eager DynamicCache path (--no-cuda-graph)")
    return dec


def add_kv_args(ap):
    """--max-ctx / --max-cache-len, --kv-offload, --kv-fp16 (shared by run_qwen3_nf4.py, eval_nf4.py, the server)."""
    ap.add_argument("--max-ctx", "--max-cache-len", dest="max_cache_len", type=int, default=None,
                    help=f"KV cache slots (prompt + generated tokens), multiple of 64, <= {MAX_CTX_LIMIT}; default "
                         f"{DEFAULT_MAX_CTX_PINNED} (Q8, --kv-offload pinned) / {DEFAULT_MAX_CACHE_LEN} (Q8, none) / "
                         f"{DEFAULT_MAX_CACHE_LEN_FP16} (--kv-fp16)")
    ap.add_argument("--kv-offload", choices=["none", "pinned"], default=None,
                    help=f"Q8 cache in pinned host RAM, streamed one layer ahead (pinned) or all on the GPU (none); "
                         f"default {DEFAULT_KV_OFFLOAD} (none with --kv-fp16)")
    ap.add_argument("--kv-fp16", action="store_true", help="FP16 static KV cache instead of INT8 (Q8), all on the GPU")
    ap.add_argument("--overlap-rows", type=int, default=DEFAULT_OVERLAP_ROWS,
                    help=f"head / GPU overlap: launch the next decode step on the argmax of the first N frequency-ordered "
                         f"scout rows while the CPU finishes the head (default {DEFAULT_OVERLAP_ROWS}; bit-identical)")
    ap.add_argument("--no-overlap", action="store_true", help="no head / GPU overlap (A/B)")
    ap.add_argument("--vram-budget-mib", type=int, default=DEFAULT_VRAM_BUDGET_MIB,
                    help=f"--kv-offload pinned: target peak dedicated VRAM; the GPU KV pool (resident layers + ring "
                         f"slots) fills it (default {DEFAULT_VRAM_BUDGET_MIB}; this GPU spills past ~3,930)")
    ap.add_argument("--kv-ring", type=int, default=DEFAULT_KV_RING,
                    help=f"--kv-offload pinned: rotating GPU slots of the decode graph (2..8, default {DEFAULT_KV_RING})")
    ap.add_argument("--attn-grid", choices=["live", "full"], default=DEFAULT_ATTN_GRID,
                    help="Q8 decode attention grid: follows the live length in 512-token steps (default) or the full "
                         "--max-ctx (A/B); bit-identical")
    ap.add_argument("--prefill-attn", choices=["flash", "fp32"], default=DEFAULT_PREFILL_ATTN,
                    help="Q8 prefill attention beyond 1,024 keys: fused fp16 memory-efficient SDPA (flash, default) "
                         "or the fp32 math path (A/B)")
    ap.add_argument("--speculative", dest="speculative", action="store_true", default=DEFAULT_SPECULATIVE,
                    help=f"prompt-lookup speculative decoding: n-gram drafts of {SPEC_K} tokens verified in one "
                         f"M = {SPEC_K + 1} replay, bit-identical output (Q8 graph decode; default "
                         f"{'on' if DEFAULT_SPECULATIVE else 'off'})")
    ap.add_argument("--no-speculative", dest="speculative", action="store_false",
                    help="plain one-token decode (A/B)")


def kv_kwargs(args):
    pool = {"vram_budget_mib": getattr(args, "vram_budget_mib", None), "kv_ring": getattr(args, "kv_ring", None),
            "attn_grid": getattr(args, "attn_grid", None)}
    if args.kv_fp16:
        assert args.kv_offload in (None, "none"), "--kv-fp16 has no pinned-RAM mode"
        return {"kv_dtype": "fp16", "kv_offload": "none", "overlap_rows": overlap_rows(args),
                "prefill_attn": getattr(args, "prefill_attn", None)}
    return {"kv_dtype": "q8", "kv_offload": args.kv_offload, "overlap_rows": overlap_rows(args),
            "prefill_attn": getattr(args, "prefill_attn", None),
            "verify_m": (SPEC_K + 1,) if getattr(args, "speculative", False) else (), **pool}


def overlap_rows(args):
    return 0 if getattr(args, "no_overlap", False) else getattr(args, "overlap_rows", DEFAULT_OVERLAP_ROWS)


def generate(model, tokenizer, decoder, prompt="Sub-1-bit and 2-bit quantization compresses large language models by",
             max_new_tokens=64, temperature=0.7, top_p=0.9, repetition_penalty=1.18, speculative=False):
    """Same prompt handling, sampler (run_qwen3_int2.sample_next_token) and report as Stage 3's generate().
    speculative: prompt-lookup drafts verified by the decoder's verify graph (Speculator); same tokens."""
    print("\n" + "=" * 80)
    print("RUNNING GENERATION BENCHMARK")
    print(f"Prompt: \"{prompt}\"")
    print(f"Sampling: temp={temperature}, top_p={top_p}, rep_penalty={repetition_penalty}, max_new_tokens={max_new_tokens}")
    print(f"Decode path: {decoder.mode}" + (f" ({decoder.kv_dtype} KV cache, max {decoder.max_cache_len})"
                                            if decoder.capacity else ""))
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
        # sample_next_token: full-vocabulary softmax (no top-k) -> the head's mass guard at this temperature
        model.lm_head.set_sampling(temperature=temperature, top_k=0, top_p=top_p,
                                   repetition_penalty=repetition_penalty)

    t_prefill_start = time.perf_counter()
    logits = decoder.prefill(input_ids).clone()
    torch.cuda.synchronize()
    prefill_time = time.perf_counter() - t_prefill_start
    prefill_tps = seq_len / max(prefill_time, 1e-6)

    context_tokens = input_ids[0].tolist()
    spec = None
    if speculative and decoder.verify_sizes and isinstance(model.lm_head, TwoStageCPUHead):
        spec = Speculator(decoder, model.lm_head)
        spec.start(context_tokens, logits)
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
        if spec is not None:
            spec.feed(next_token_id)
            logits = spec.logits().clone()
        else:
            logits = decoder.step(next_token_id).clone()
        next_token_id = sample_next_token(logits, context_tokens, temperature, top_p, repetition_penalty)
        generated_tokens.append(next_token_id)
        context_tokens.append(next_token_id)
        print(tokenizer.decode([next_token_id], skip_special_tokens=True), end="", flush=True)

    if spec is not None:
        spec.finish()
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
              f"{model.lm_head.mode_name()}, rows re-scored {st['levels']} ({st['fallbacks']} full-FP16 fallbacks)")
    if spec is not None:
        print(f"Speculative:        {spec.summary()}")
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
    add_kv_args(ap)
    ap.add_argument("--no-tc-prefill", action="store_true", help="CUDA-core NF4 prefill (no tensor-core GEMM path)")
    ap.add_argument("--no-cuda-graph", action="store_true", help="eager DynamicCache decode (pre-graph path)")
    ap.add_argument("--fp16-head", action="store_true", help="plain FP16 CPU lm_head (no INT8 scout)")
    ap.add_argument("--head-topk", type=int, default=DEFAULT_HEAD_TOPK, help="rows re-scored with the FP16 lm_head")
    ap.add_argument("--head-guard", type=float, default=DEFAULT_HEAD_GUARD,
                    help="top_k = 0 sampling: escalate (then full FP16) while the INT8-valued rows hold more softmax "
                         "mass than this at the sampling temperature (1 = never); greedy / top-k are certified exact")
    args = ap.parse_args()
    if args.no_tc_prefill:
        set_prefill_tc(enabled=False)
    model, tok = load_nf4_model(args.checkpoint_dir, lm_head_cuda=args.lm_head_cuda, fp16_head=args.fp16_head,
                                head_topk=args.head_topk, head_guard=args.head_guard)
    dec = build_decoder(model, args.max_cache_len, cuda_graph=not args.no_cuda_graph, **kv_kwargs(args))
    generate(model, tok, dec, prompt=args.prompt, max_new_tokens=args.max_new_tokens,
             temperature=args.temperature, top_p=args.top_p, repetition_penalty=args.repetition_penalty,
             speculative=args.speculative)
