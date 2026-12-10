# Project Handoff: Little Bit — Local Quantized Qwen3-8B Engine on 4 GB VRAM

> **STATUS (2026-12-08): Stage 5 (full-model damped GPTAQ) FAILED every gate and was deleted (§4d "Stage 5
> result"); Stage 4 (`./qwen3-8b-nf4-hadamard`) is final and the default everywhere. Phase 3: Stage 4 is served
> by `server_littlebit.py` + `web/index.html` (§4e: SSE streaming, multi-turn, thinking toggle, LittleBit fallback).
> Official lm-eval suite FP16 vs official Q4_K_M GGUF vs Stage 4: `bench_official_suite.py` (§4f), smoke-verified;
> the `--quick` / `--full` runs are user-run. Stage 4 runtime, Phase 1B–1C done (§4b, §4c): CUDA graph + two-stage CPU
> `lm_head` + Q8 KV cache (default 2560 tokens) + tensor-core prefill. Do not launch quantizations from Claude; do not
> `git push` without asking.**

## 1. What This Project Is About
**Little Bit** (this repository, branch `feat/int2-group-scales`) is a local-first, custom-quantized LLM inference engine built to run **Qwen3-8B** (normally ~16 GB in FP16) entirely offline on a **4.0 GB VRAM NVIDIA RTX 3050 Ti** laptop GPU (Intel i5 11th Gen, 16 GB RAM, Windows/PowerShell, compiled via Visual Studio 2022 `.\run_with_msvc.bat`).

The repository contains two tracks:
1. **Legacy 0.55 bpw 1-bit Track (`server_littlebit.py`)**: Uses low-rank binary (`±1`) `U × V` factors with per-row FP16 scales (~1.94 GB VRAM, ~20–22 tok/s), limited in expressiveness because pure `±1` lacks zero and multi-level magnitudes.
2. **INT2 (2-Bit) Track — Stage 3 (`run_qwen3_int2.py`, `quantize_qwen3_int2_gptq.py`, custom CUDA extension `cuda_int2_group`)**: Direct 2-bit weight quantization with fine-grained group scales (`group_size=16`) and second-order GPTQ error compensation. Kept as the comparison baseline.
3. **Stage 4 — Hadamard + NF4 Track (`quantize_qwen3_nf4_hadamard.py`, `run_qwen3_nf4.py`, CUDA extension `cuda_nf4_hadamard`)**: randomized block-128 Hadamard rotation + 4-bit NormalFloat (G=128) + GPTQ, fused kernels. **This is the active development focus** (§4).

---

## 2. How the INT2 Engine Works in Detail
- **2-Bit Packing**: Every weight is mapped to 2 bits (4 discrete levels: `00, 01, 10, 11`), packing **16 weights per `uint32`**.
- **Uniform Group-Wise Scales (`group_size=16`)**: All 7 linear projections per layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) across all 36 transformer blocks store an independent FP16 scale (`s`) and zero-point (`z`) for every 16 consecutive weights.
- **Custom CUDA Register-Unpack Kernel (`Int2GroupLinear`)**: Fetches packed `uint32` words from GDDR6, unpacks 2-bit codes directly inside GPU registers, applies the group's `(s, z)` dequantization, and accumulates dot products in **FP32** registers before writing FP16 outputs.
- **Hybrid GPU/CPU Memory Layout**:
  - **GPU VRAM (3.23 GB static / 3.28 GB peak)**: All 36 quantized transformer blocks (`W_packed`, `scales`, `zero_points`, norms, RoPE, KV cache). Leaves ~0.72 GB headroom under the 4.00 GB limit so Windows WDDM never spills into slow PCIe Shared GPU Memory.
  - **CPU RAM (`CPUEmbeddingWrapper`, `CPUHeadWrapper`)**: `model.embed_tokens.weight` (1.24 GB FP16) and `lm_head.weight` (1.24 GB FP16) remain on CPU RAM with `tie_word_embeddings=False` strictly preserved (verified distinct pointers).
- **Custom Autoregressive Decode Loop**: `run_qwen3_int2.py` and `eval_int2.py` use a manual `model(input_ids=..., use_cache=True)` loop keeping `input_ids` on `cuda:0`. Hugging Face's built-in `.generate()` fails with a device mismatch because it sees `CPUEmbeddingWrapper` on CPU and spawns `position_ids` on CPU while `Qwen3RotaryEmbedding` is on `cuda:0`.

---

## 3. What We Did, Why, and Exact Modifications

### Stage 2 Baseline (Uncalibrated RTN — Mixed `G=16` / `G=32`)
- **What it did**: Rounded weights naively (Round-To-Nearest) using `group_size=16` for attention and `group_size=32` for MLP (`down_proj` had `12288 / 32 = 384` scale columns). Static VRAM was `2.62 GB`.
- **Why it failed**: Without error compensation, tiny 2-bit rounding errors snowballed across 36 layers. Layer 35 activation standard deviation exploded to **42.89**, causing text generation to collapse into a repeating `'>'>>'>'` character loop.

### Stage 3 Upgrade (`quantize_qwen3_int2_gptq.py`, commit `23530c7`)
- **What & Why**: Built a custom layer-by-layer **Cholesky-damped Blocked GPTQ** quantizer with **uniform `group_size=16`** across all 7 projections to stop error accumulation and recover coherent intelligence.
- **How it was done on 4 GB VRAM**:
  - Kept layer input activations (`inps`, 256 MB FP16) in CPU RAM and streamed micro-batches of 4 sequences to GPU to accumulate float32 Hessians ($H = X^T X$) over **32,768 multi-domain calibration tokens** (64 sequences × 512 tokens). Peak quantization VRAM stayed capped at **392.4 MB** across a 52.8-minute run.
  - Applied activation-weighted clip/scale search ($\alpha \in [0.70, 1.00]$ minimizing $\sum a_j^2 (w_j - w_{q,j})^2$ where $a_j = \sqrt{\text{diag}(H)_j}$).
  - Applied Blocked GPTQ (`actorder=True`, `blocksize=128`, damped Cholesky $\text{damp} = 0.01 \cdot \overline{\text{diag}(H)}$) to propagate rounding errors to remaining columns via $H^{-1}$, then inverted column permutations back to canonical order before packing into 5 safetensors shards (`./qwen3-8b-int2-stage3/`, 1,155 tensors, ~5.95 GB on disk).
- **Measured Impact**:
  - Layer 15 activation std: `15.83 → 5.66` (**-64.2%**)
  - Layer 25 activation std: `16.74 → 7.92` (**-52.7%**)
  - Layer 35 activation std: `42.89 → 25.45` (**-40.7% std / >65% variance reduction**)

### Dynamic Group-Size Loader Fix (`run_qwen3_int2.py`, commit `2b8015e`)
- **Bug**: Loading Stage 3 failed with `RuntimeError: size of tensor a (384) must match tensor b (768)` because `load_int2_model` hardcoded `group_size=32` (`384` cols) for `down_proj` instead of Stage 3's `group_size=16` (`768` cols).
- **Modification**: Updated `load_int2_model` to inspect `*.group_size` scalars, `scales.shape`, or `metadata.uniform_g16` from `model.safetensors.index.json` upfront, added a buffer re-allocation guard, and defaulted `--checkpoint-dir` to `./qwen3-8b-int2-stage3` with fallback to Stage 2. Verified clean loads on both checkpoints.
- **Git Hygiene (commit `8abd0a7`)**: Added `qwen3-8b-int2-stage3/` to `.gitignore`.

### Current Benchmark & Ability Evaluation (`./qwen3-8b-int2-stage3`)
- **VRAM**: `3.23 GB` static / **`3.28 GB` peak** out of `4.00 GB`.
- **Speed**: `16.0 tok/s` prefill (`998.2 ms` for 16 tokens), **`7.71 tok/s`** pure decode (`~5.3–5.8 tok/s` end-to-end in chat eval).
- **Quality (`eval_int2.py`, `enable_thinking=False`)**:
  - Coherent technical completion (resolved Stage 2's repetition collapse).
  - Followed formatting constraints accurately (3-bullet CPU vs GPU summary).
  - Generated syntactically valid Python (`def is_palindrome`), with minor character-spelling noise in prose explanation.
  - Missed a trick word-math riddle ("17 sheep, all but 9") — expected at 2-bit uniform precision without `<think>` mode.

---

## 4. Stage 4: Hadamard + NF4 (G=128) + GPTQ — Step 1 Complete (2026-12-06)

### Why (Layer 0 shootout, `bench_layer0_formats.py`)
Stage 3's `G=16` with FP16 scale **and** zero spends 2 bits of metadata per weight (4.00 bpw total) for only 4 levels. Head-to-head on Layer 0 (same GPTQ setup):

| Format | bpw | Static / peak GiB | Weight SQNR | Layer 0 held-out SQNR* |
|---|---|---|---|---|
| Stage 3 INT2 G16 asym | 4.000 | 3.23 / 3.28 | 7.4 dB | 11.1 dB |
| **A: RHT + NF4 G128 (chosen)** | 4.125 | 3.34 / 3.39 | **17.9 dB** | **23.0 dB** |
| B: RHT + NF3 G128 | 3.125 | 2.53 / 2.58 | 11.7 dB | — |
| C: RHT + E8 lattice VQ 2-bit | 2.003 | 1.62 / 1.67 | 7.5 dB | — |

\*Block-update SQNR on the diverse held-out split, legacy calibration. Rotation = block-128 Walsh-Hadamard with random signs (`x' = H128·(s⊙x)`, `W' = W Rᵀ`), applied on each linear's input only.

### Step 1 deliverables (all verified)
1. **Diverse calibration (`calib_dataset.py`)**: 128 × 512 = 65,536 tokens from 206 documents (≤512 tokens each, no reuse), **8,907 distinct token ids** (old looped corpus: 652). Mix: prose 40 (wikitext-2 train), chat 40 (UltraChat, Qwen3 template, `enable_thinking=False`), Python 24 (MBPP), math 24 (GSM8K, chat template). Held-out split 32 × 512 (8/domain) from disjoint splits, 0 shared 32-grams. Cached in `calib_cache/` (gitignored), keyed by a tokenizer fingerprint. Needs `pyarrow` in `.venv` (installed).
   - **Layer 0 NF4 held-out SQNR: 23.0 dB (old calib) → 27.4 dB (diverse)**; calib-vs-held-out gap 15.5 dB → 1.7 dB (old set overfit).
2. **Fused kernel (`cuda_nf4_hadamard.cu`, `_binding.cpp`, `cuda_nf4_hadamard_ops.py`)**: 4 launches/layer (144/token vs 288): `qkv_proj` (6144 rows), `o_proj`, `gate_up_proj` (24576 rows, SiLU·mul epilogue → 12288 out), `down_proj`; the 128-pt FWHT (registers + `__shfl_xor`) is inside each launch. NF4 LUT in shared memory, 8 codes/`uint32`, FP16 scale per 128, FP32 accumulate.
   - Decode (M=1): persistent kernel, 1 block (1024 thr) per SM, whole rotated `x` in padded smem (≤55 KB), pipelined `uint4` loads. Prefill: tiled kernel, 4/8 tokens per block.
   - `test_nf4_kernel.py`: **all PASS**, worst rel. error 4.5e-4 (= FP16 output rounding) vs FP32 reference, M = 1..128 and 3-D inputs.
   - Per-layer linears: **decode 0.664 ms (150 GB/s) vs Stage 3 0.698 ms (1.05×)**; **prefill M=64 21.9 ms vs 39.4 ms (1.80×)**. Stage 3 kernels top out at ~133–152 GB/s on this GPU, so decode is near the practical ceiling.
3. **Quantizer (`quantize_qwen3_nf4_hadamard.py`)**: sequential layer-by-layer GPTQ (actorder, blocksize 128, 1% damping, clip search α∈[0.5,1]) on fused QKV / Gate+Up (identical math to per-projection, rows are independent). Signs: seed `base_seed + 1000·layer + slot`, stored as int8 per fused linear + in index metadata.
   - **Peak quantization VRAM 1.46 GiB (< 1.8 GB cap)**: FP16 layer parked in RAM during every solve; down_proj (K=12288) Cholesky chain runs on CPU (~10 s, GPU would need 1.69 GiB); dequant/pack chunked or on CPU. Per-phase peaks are logged in `layer_stats[].phase_peaks_gib`.
   - ~41 s/layer → **~25 min for 36 layers**; writes 8-layer shards + `model-embed-head.safetensors` (~6.1 GB) to `./qwen3-8b-nf4-hadamard/` (gitignored).
4. **Runner (`run_qwen3_nf4.py`) + `eval_nf4.py`**: CPU `embed_tokens`/`lm_head` wrappers and the Stage 3 `generate()` loop reused; `tie_word_embeddings=False` asserted. `eval_nf4.py` = `eval_int2.py` with only the loader swapped.
   - `test_nf4_smoke.py` on a 2-layer checkpoint (`./qwen3-8b-nf4-hadamard-smoke`): **ALL PASS** — runtime vs dequantized PyTorch reference 65 dB, KV-cache decode == full prefill (100% argmax), generate() loop OK. Layer 0/1 update SQNR 29.10 / 30.45 dB.

### Step 2 (done, user-run): full 36-layer quantization
Peak 3.40 GB / 4.00 GB, prefill 647 ms, pure decode 10.28 tok/s (~97 ms/token), chat eval 8.3–9.2 tok/s, all 3 eval answers correct (incl. the 17-sheep riddle).

---

## 4b. Phase 1B — Lossless Decode Speed (2026-12-07)

### Profile (`profile_nf4_decode.py`, 5 warm-up + 30 decode steps; logs/profile_nf4_decode*.{log,json})
~102 ms/token: GPU forward 63.4 ms (61%) · CPU `lm_head` 37.4 ms (37%, 1.24 GB/token at 33.9 GB/s = 66% of DDR4-3200 peak; 12 threads and bf16 no faster) · sampling 1.4 ms · transfers/embed 0.7 ms.
Inside the forward: **60.8 ms of Python/launch time vs 35.6 ms of GPU kernels (GPU idle 44%)**. NF4 linears = 28.6 ms GPU (144 launches); RMSNorm (21.7 ms host / 3.1 GPU), SDPA (14.7 / 2.4) and RoPE (9.0 / 1.2) were pure dispatch overhead. `eval_nf4.py`'s per-token Python repetition-penalty loop cost 4.9 ms/token and grew with context.

### Step 1: CUDA graph + static KV cache (`run_qwen3_nf4.py` `NF4Decoder`)
- Static KV cache `[1, 8, --max-cache-len, 128]` per layer; the 36 decoder layers + final norm are captured as **one CUDA graph** and replayed per token (`self.inp` / `self.pos` are the only per-token inputs). `--no-cuda-graph` = the old eager `DynamicCache` loop, unchanged.
- **Decode attention: new `cuda_decode_attn.cu`** (`_binding.cpp`, `cuda_decode_attn_ops.py`, `test_decode_attn_kernel.py`): flash-decoding split (64-key pieces, all 4 query heads of a KV head per block) + merge, **scores / softmax / P·V all fp32** like the eager path's math SDPA; reads the live length from `self.pos`, so one graph serves every position with no masked work. 99.5–100% of its fp16 outputs are bit-equal to fp32 math SDPA (rest: 1 ulp), 18–101 µs per call.
  - Rejected first: PyTorch's memory-efficient SDPA over masked static slots. Same argmax, but it rounds P to fp16 (2–16× larger attention error; logs/*_memeff.*).
- **Windows torch has no flash attention**: HF's `enable_gqa` SDPA call falls back to the math kernel, which materializes T×T fp32 scores (315 MiB at T=944, 1.2 GiB at T=1968). The old eager path therefore spills to shared memory on long prompts (decode 2.4 tok/s after a 944-token prompt, +216 MiB Shared Usage). Static prefill now runs in 512-token chunks straight into the cache, attention = fp32 math SDPA in query blocks of ≤16 MiB scores (O(T) VRAM), `lm_head` on the last position only (bit-identical to slicing the full logits). Prefill logits are **bit-identical** to the eager path on all eval prompts.
- `--max-cache-len` **default 1024**: no WDDM spill (Shared Usage flat at 76–78 MiB, dedicated 3859 MiB after a 944-token prompt). 2048 (+144 MiB KV) spilled +218 MiB during a 1968-token prompt (prefill 59 s, vs 10.9 s for 944 tokens at 1024); decode itself stayed 16.9 tok/s. Use `--max-cache-len 2048` only for short prompts with long outputs.

### Step 2: `eval_nf4.py` repetition penalty
`apply_repetition_penalty_`: `torch.where` over a device-side `seen` mask, no host syncs. Bit-identical to the old loop (fp16, 224 ids). `eval_nf4.py` also takes `--max-cache-len` / `--no-cuda-graph`.

### Verification (`bench_nf4_graph.py` → logs/bench_nf4_graph.{log,json}; `check_nf4_attn_precision.py`)
| | Eager (before) | Graph, cache 1024 |
|---|---|---|
| Pure decode, short ctx | 88–94 ms → 10.6–11.2 tok/s | **56.8 ms → 17.3 tok/s** |
| Decode after a 944-token prompt | 2.4 tok/s (spilled) | **17.3 tok/s** |
| GPU forward (36 layers + norm) | 63 ms | **24.0–24.7 ms** (any position) |
| `run_qwen3_nf4.py` (128 tokens) | 10.44 tok/s, prefill 545 ms | **15.82 tok/s, prefill 263 ms** |
| `eval_nf4.py` chat (incl. prefill + sampling) | 8.1–9.2 tok/s | **13.3–15.4 tok/s** |
| Peak VRAM (eval) | 3.40 GB alloc | 3.51 GB alloc / 3.54 reserved |
- Parity: 3 eval prompts × 300 greedy steps (EOS ignored), teacher-forced: **0 / 900 argmax mismatches** for both cache sizes; prefill logits diff 0.0; graph replay bit-identical to the same body run eagerly.
- Logit drift vs the eager path before EOS: max 0.06–0.16, mean |diff| 0.007–0.0095. **Control: eager with fp64 attention (strictly more precise) drifts by the same amount** (max 0.09–0.135, mean 0.007–0.011): this is the fp16 rounding noise floor of the network, not a precision loss. Note the eager math SDPA equals an all-fp32 attention reference exactly.
- All 3 eval answers correct on both paths (CPU/GPU bullets, palindrome function, **9 sheep**).

### Step 3: two-stage CPU `lm_head` — INT8 scout + exact FP16 top-K re-score (`cpu_lm_head.cpp`, `cpu_lm_head_ops.py`)
CPU = i5-11400H (6C/12T, AVX-512F/BW/VL + AVX512-VNNI, dual-channel DDR4-3200 = 51.2 GB/s peak; measured streaming
reads ~35–37 GB/s, so the FP16 head's 35 ms was already bandwidth-bound).
- **Stage A (scout)**: per-row symmetric INT8 copy of `lm_head` (0.58 GiB, built at load in ~1.7 s) × fp32 hidden,
  fp32 FMA accumulate (no activation quantization: VNNI would add error and the GEMV is memory-bound anyway).
  Runtime CPUID/XGETBV dispatch AVX-512 → AVX2+FMA → scalar (all three tested vs fp64). 6 threads (12 is slower),
  one contiguous row stream per thread; software prefetch measured no gain. The same OpenMP region also does the
  top-K selection (per-thread `nth_element` + merge: free, vs 1.6 ms for `torch.topk`), the fp16 copy (F16C, bit-equal
  to `.half()`) and the softmax normalizer (SVML exp, fp64 sums). ~17 ms (36 GB/s).
- **Stage B (judge)**: the top-K rows (default **K = 512**) are re-scored with torch FP16 `F.linear` on the original
  FP16 rows — **bit-identical** to the FP16 head's values for those rows (0.2–0.7 ms).
- **Guard**: tail = softmax mass (T = 1) of the rows left with INT8 values. If tail > `--head-guard` (default **0.01**),
  that token uses the full FP16 head (bit-identical, checked). Chat decoding: 0 fallbacks in 317 eval calls / 900 greedy
  positions; free-text prose: ~4–10 % of tokens.
- Torch's Intel-OpenMP pool spin-waits after a parallel op and slowed the next scout by ~5 ms when the guard first used
  full-vocab torch ops; everything vocab-sized now runs inside the extension's own OpenMP region.
- Flags (`run_qwen3_nf4.py`, `eval_nf4.py`): `--fp16-head` (plain FP16 head, A/B), `--head-topk 512`,
  `--head-guard 0.01` (1 = never fall back). `eval_nf4.py --seed N` seeds the sampler per question.

### Step 3 verification (`test_cpu_lm_head.py`, `bench_nf4_head.py` → logs/bench_nf4_head.{log,json})
| | FP16 head | Two-stage (K 512, guard 0.01) |
|---|---|---|
| Pure decode, short ctx (graph) | 60.7 ms → 16.5 tok/s | **42.0 ms → 23.8 tok/s** |
| Decode after an 888-token prose prompt (greedy) | 16.5 tok/s | **21.3 tok/s** (13/128 fallbacks) |
| `lm_head` per call | ~35 ms | **17.3 scout+top-K + 0.7 re-score** |
| `run_qwen3_nf4.py` (128 tokens, sampled free text) | 15.94 tok/s | **20.92 tok/s** (13 fallbacks) |
| `eval_nf4.py --seed 0` chat | 13.8–15.5 tok/s | **18.7–21.6 tok/s** |
| Peak VRAM / Windows counters | 3.51 GB alloc; 3742.7 MiB dedicated, shared 78 → 78 MiB | identical (head is CPU-only) |
| CPU RAM (eval, working set / private) | 2.61 / 8.28 GiB | 3.26 / 8.99 GiB (+0.58 INT8 + allocator) |
- Greedy free-running, 3 eval prompts × 300 steps (EOS ignored): **0 / 900 token mismatches** (K 256 and 512).
- Teacher-forced on those 900 positions: top-1 900/900, top-p(0.9)@T0.7 nucleus same set and **bit-exact logits
  900/900**, 0 fallbacks.
- Held-out (calib_dataset held-out split, 2 × prose/chat/code/math × 512 = 4,096 positions): with guard 0.01 →
  top-1, nucleus set and nucleus logits **4096/4096**, top-p TV ≤ 2e-16, full-softmax KL(T 0.7) ≤ 3.5e-7, 177
  fallbacks (4.3 %). Without a guard 8 high-entropy positions (nuclei up to 62k tokens) differed (TV ≤ 0.0067);
  INT8-only (no re-score) for contrast: top-1 4067/4096, TV up to 0.107.
- Seeded eval (`--seed 0`): sampled answers **byte-identical** to `--fp16-head`; all 3 correct (**9 sheep**).
- Per-token split now: GPU graph ~24–25 ms · scout 17 ms · re-score 0.7 ms · embed/sampling ~1.5 ms.

### Stage 4 vs the untouched model (`bench_fp16_vs_nf4.py` → logs/bench_fp16_vs_nf4.{log,json})
Held-out split (32 × 512: 8 each prose / chat / code / math; source rows disjoint from calibration), teacher-forced,
16,352 next-token predictions. Reference = original `Qwen/Qwen3-8B` streamed layer by layer (stock HF
`Qwen3DecoderLayer`, same mask / RoPE call as `Qwen3Model.forward`) in fp16, and natively in bf16 (its release
dtype) as a control; every model's final hidden state goes through the same original `lm_head` in fp32
(embed / lm_head / final norm of the Stage 4 checkpoint are bit-identical to the original).
| | PPL FP16 → NF4 | Δ PPL | KL(FP16‖NF4) mean / p99 / max (T=1) | top-1 agreement |
|---|---|---|---|---|
| overall | 5.940 → 5.928 | −0.21 % | 0.035 / 0.60 / 6.6 | 94.76 % |
| chat | 4.795 → 4.795 | −0.01 % | 0.020 / 0.21 / 2.3 | 94.91 % |
| code | 3.379 → 3.444 | **+1.95 %** | 0.035 / 0.69 / 6.6 | 96.06 % |
| math | 7.464 → 7.473 | +0.12 % | 0.014 / 0.20 / 2.0 | 97.38 % |
| prose | 10.296 → 10.005 | −2.83 % | **0.072** / 1.17 / 5.6 | 90.68 % |
- Control bf16 vs fp16 (same weights): KL 0.0003, top-1 agreement 99.44 %, Δ PPL −0.05 % → the fp16 reference is
  sound and NF4's divergence is ~115× the number-format noise floor.
- PPL alone hides the loss: prose PPL *drops* while it has the largest KL — GPTQ calibration includes wikitext-train
  and the quantized model drifted toward that style. KL / top-1 agreement are the fidelity numbers; code is the
  weakest domain by PPL (+1.95 %). Top-1 next-token accuracy: FP16 66.45 % vs NF4 66.54 %.
- These are the Phase 2 targets (outlier split, low-rank residual): reduce KL (esp. prose/code), not just PPL.

## 4c. Phase 1C — Q8 KV cache + tensor-core prefill (2026-12-07)

### Upgrade A: INT8 (Q8) static KV cache (`cuda_decode_attn.cu`, `run_qwen3_nf4.py`, `--kv-fp16` = A/B)
- Format: per (layer, kv head, slot) symmetric INT8 + one fp16 scale (`scale = fp16(max|x|/127)`), 73 KiB/token vs
  144 KiB (FP16). `kv_store_q8` kernel quantizes new tokens at the device-side position (graph-safe, 1 launch/layer
  replacing 2 `index_copy_`); the decode-attention kernel is templated on the format (fp16 path bit-identical to the
  previous kernel, 22/22 checks vs HEAD build) and gained register prefetch, compile-time `n_rep` and a staged merge
  (−25 % kernel time at long context). Q8 prefill attention (math SDPA on the dequantized cache, q rotated by `fwht128`,
  bit-identical to the kernel's butterfly): all kv heads at once while a chunk attends to ≤ 1024 slots (few
  launches — a per-head loop had made a 16-token prompt 497 ms vs 274 ms), one kv head at a time beyond (O(e) VRAM
  per head). A one-matmul rotation (equal in math, not in ulps) was tried and reverted: it moved the step-20 tie of
  greedy prompt 1 as well.
- **Plain per-head INT8 failed the bar**: held-out KL 1.1e-2, top-1 98.4 %, one chat position KL 20. Diagnosis
  (4 passages): K alone causes it (K-only 4.9e-3; V-only 4.1e-5) — Qwen3's post-RoPE keys carry a large per-channel
  bias (|mean| per head: median 15.6, max 175) and outlier channels, which set the single per-head scale.
- **Fix, exact in math**: keys are stored as `k' = H128 (k − μ)`. μ = fixed per-(layer, kv head) mean of the post-RoPE
  keys (`calibrate_kv_center.py`, 16 calibration-split passages, 8,192 tokens, ~2 min →
  `<ckpt>/kv_key_center.safetensors`, 147 KB); subtracting any fixed vector shifts every score of a query by the same
  constant (softmax unchanged). H128 = orthonormal Hadamard; the kernel rotates q the same way ((Hq)·(Hk) = q·k).
  V stays plain per-head INT8. Probe KL: rotation only 2.4e-4, centering only 5.1e-4, **both 1.1e-4**, per-32 groups
  8.9e-4. Without the μ file the loader falls back to rotation only (logged). `test_kv_q8.py`: kernel codes/scales
  bit-exact vs the PyTorch reference (incl. centering + rotation), attention vs fp32 SDPA, exactness of the transform.

| Parity, Q8 vs FP16 cache (`bench_nf4_kv.py` → logs/bench_nf4_kv_parity.{log,json}) | Result |
|---|---|
| Greedy 3 × 300 (EOS ignored), free-running | prompts 2, 3 **identical 300/300**; prompt 1 identical for 63 steps, splits at step 63 = the run's tightest tie (FP16 top-2 margin **0.0625**, a few fp16 ulps) |
| Teacher-forced argmax | **1 / 900 mismatches**, KL 3.8e-5 |
| Held-out 32 × 512 (16,352 pos) | **KL(T=1) 2.88e-4** (p99 1.4e-3, max 2.95 code), T=0.7 4.5e-4, top-1 99.69 %, PPL +0.040 % |
| Long context 8 × 2048 (16,376 pos) | KL 9.9e-5, top-1 99.77 %, PPL −0.003 %; positions 1024–2047: KL 9.2e-5 (no growth) |
- Final code (TC prefill on, logs/bench_nf4_kv_parity.{log,json}). With the old CUDA-core prefill the same bench gave
  300/300 on all 3, 0/900, held-out 1.43e-4 (max 0.57): Q8 vs FP16 compares two recomputes, and TC moves both by
  ulps. Isolated on prompt 1 (scratch diagnostic): FP16-KV old vs TC prefill identical 300/300; FP16 vs Q8 with old
  prefill identical 300/300; only Q8 + TC flips the 0.0625 tie at step 63. `set_prefill_tc(min_m=32)` would keep
  chat-length prompts on the old kernel (300/300 again) at the cost of the 1.7× chat prefill.
- Noise floor for scale: recomputing prefill with any non-bit-identical but equally accurate linear gives held-out KL
  ~6e-5 (FP16 cache) / ~3e-4 (Q8 cache) on the same split (§ Upgrade B); Q8 vs FP16 is 3.5× under the 1e-3 bar.

| Speed / VRAM (`bench_nf4_kv.py --phase speed`; long = prefill len−80 tokens then decode) | KV | Long prefill | Decode short / near-full | Max dedicated | Shared |
|---|---|---|---|---|---|
| FP16 1024 (old default) | 144 MiB | 944 tok | 22.9 / 19.2 tok/s | 3859 MiB | 78 flat |
| Q8 1024 | 73 MiB | 944 tok, 527 tok/s | 22.9 / 19.5 | 3743 | 78 flat |
| Q8 2048 | 146 MiB | 1968 tok, 478 tok/s | 22.9 / 16.7 | 3813 | 78 flat |
| **Q8 2560 (new default)** | 183 MiB | 2480 tok, 447 tok/s | 23.0 / 19.0 | 3853 | 78 flat |
| Q8 3072 | 219 MiB | 2992 tok, 423 tok/s | 23.1 / 19.2 | 3927 | 78 flat |
| Q8 4096 | 293 MiB | 4016 tok, **82 tok/s (spill)** | 23.1 / 16.6 | 3955 | **+12 MiB** |
- Near-full decode is lower mainly from prose `lm_head` fallbacks (same with FP16 at 1024) plus ~3 ms of attention at 3K.
- Default `--max-cache-len` **2560** (Q8) / 1024 (`--kv-fp16`): this GPU spilled from ~3930 MiB dedicated in other
  runs, so 3072 (3927 MiB on a 2992-token prompt) has ~3 MiB headroom; 2560 keeps ~75 MiB. 3072 is safe whenever the
  prompt stays below ~2.5K tokens (the risky peak is a near-full prefill). Spill fixes that got 3072 there: Q8 prefill
  attention per kv head + q rotated per block, 8 MiB score blocks, `empty_cache()` between long chunks (fragmentation),
  8 MiB TC weight tile. Rejected: `empty_cache()` per layer (−29 MiB but 3× slower prefill — WDDM malloc), 256-token
  late chunks (no peak change).

### Upgrade B: tensor-core prefill (`cuda_nf4_prefill.cu`, `cuda_nf4_prefill_binding.cpp`, `--no-tc-prefill` = A/B)
- The old prefill ran every NF4 linear through the decode-style CUDA-core kernel (~86 tok/s at any length). For calls
  with M ≥ `min_m` (17) tokens, `NF4HadamardLinear.forward` now: rotates x once (x' = H·(signs∘x), rounded to fp16,
  `nf4_rotate_x_kernel`); unpacks the weight in **row tiles** of ≤ 4 Mi fp16 elements (8 MiB single reusable
  scratch, W' = fp16(lut[code]·scale), `nf4_dequant_tile_kernel`); runs `cublasGemmEx` fp16 × fp16 with
  `CUBLAS_COMPUTE_32F` and reduced-precision reduction disallowed, writing fp16 straight into Y. gate_up uses a
  fused fp32 tile + SwiGLU epilogue. Token chunking (512) for attention is unchanged. Below 17 tokens the old kernel
  is still used (whole-prompt crossover measured between M=16 (old 217 / TC 242 ms) and M=20 (299 / 229 ms)).
- Precision: rel. RMS vs fp64 per linear (`test_nf4_prefill_tc.py`, layer 0 real weights): old kernel 2.07e-4,
  TC fp16 3.5e-4 (gate_up 4.4e-4), `split3` (hi+lo fp16 pairs, ≈fp32 inputs, 3× GEMM) 2.08e-4. Not bit-identical
  to the old path (different summation order + fp16 inputs).

| Per linear (`test_nf4_prefill_tc.py`) | old M=32 → TC | old M=512 → TC | speedup @512 | extra VRAM @512 |
|---|---|---|---|---|
| qkv_proj | 1.34 → 0.68 ms | 19.95 → 2.27 ms | 8.8× | +27 MiB |
| o_proj | 0.77 → 0.46 | 13.42 → 1.54 | 8.7× | +24 |
| gate_up_proj (+SwiGLU) | 4.78 → 2.78 | 80.59 → 8.58 | 9.4× | +36 |
| down_proj | 2.42 → 1.55 | 39.41 → 3.81 | 10.3× | +31 |

| Whole prefill, Q8 cache 2176 (`bench_nf4_prefill.py --paths old,fp16` → logs/bench_nf4_prefill.{log,json}) | Old | TC | Speedup | max \|Δlogit\| | Next token | 64-step greedy cont. |
|---|---|---|---|---|---|---|
| text 16 tok (below min_m, same kernel) | 224.9 ms | 225.5 ms | 1.00× | 0 | = | 64/64 |
| chat 29 / 30 / 39 tok | 391 / 392 / 492 ms | 239 / 234 / 258 ms | 1.64 / 1.67 / 1.91× | 0.19 / 0.10 / 0.24 | = = = | 20 / 64 / 64 |
| text 32 tok | 77.4 tok/s | 136.4 tok/s | 1.76× | 0.086 | = | 64/64 |
| text 512 tok | 84.1 tok/s | **565 tok/s** | 6.72× | 0.063 | = | 64/64 |
| text 1536 tok | 84.3 tok/s | **521 tok/s** | 6.18× | 0.066 | = | 64/64 |
| text 2000 tok | 83.1 tok/s | **479 tok/s** | 5.76× | 0.109 | = (margin 0.00!) | 60/64 |
- Run-to-run spread of these timings is ~±8 % (an earlier run of the same code family: 610 / 561 / 512 tok/s).
- Held-out 32 × 512 (16,352 pos), old vs TC, both Q8: KL(T=1) mean 5.1e-4 (p99 1.2e-3; per domain chat 6.8e-5,
  math 9.3e-5, prose 1.1e-4, code 1.8e-3 from a few outlier positions, max 3.4), top-1 99.62 %, PPL 5.9284 → 5.9317
  (+0.06 %; other runs of the same comparison: −0.04 %). **At the noise floor, not TC error**: same split, Q8, old vs
  `split3` (as accurate per linear as the old kernel) gives KL 3.3e-4, max 3.7, max |Δlogit| 10.9, code KL 1.05e-3,
  PPL −0.03 % (logs/bench_nf4_prefill_q8_split3.*); with the FP16 cache, old vs split3 6.2e-5 and old vs fp16 6.0e-5
  (identical, logs/bench_nf4_prefill_kvfp16.*). The Q8 cache turns any ulp-level change into occasional INT8 code
  flips that a few code positions amplify. Greedy continuation splits (chat1 step 20, margin 0.094; text2000 step 60)
  are at near-ties. TC fp16 is the precision of a standard FP16 linear (fp16 x and W, fp32 accumulate) — the same
  arithmetic the untouched FP16 model uses; `split3` exists as the ≈fp32-input control.
- Memory: one 8 MiB tile scratch + fp16 x' per call; long-prompt peaks/spill measured in the Upgrade A table
  (re-checked after the final attention change: Q8 2560 → 3855 MiB, 2480-token prefill 495 tok/s; Q8 3072 → 3927 MiB,
  465 tok/s; shared memory flat at 78 MiB).
- End-to-end, final code (`run_qwen3_nf4.py`, logs/run_nf4_q8tc_final.txt): 16-token prefill 289 ms (274 ms in
  logs/run_nf4_head.txt before Phase 1C; in-process A/B shows no gap: 16 tokens Q8 225 ms vs FP16 KV 220 ms), decode
  21.85 tok/s at 128 tokens (20.92 before), 3.55 GB peak allocated, 3,783 MiB max dedicated, shared flat at 78 MiB.
  `eval_nf4.py --seed 0` (logs/eval_nf4_q8tc.txt): chat 19.1–21.7 tok/s, 3,791 MiB max dedicated, answers correct.
- The `past_key_values` FutureWarning (HF 5.x) is gone: the dynamic path and profile/bench scripts pass `cache=`.

### Next
CPU head is at the DRAM bandwidth floor for INT8 (17 ms). Remaining decode levers: overlap is impossible (next
token depends on logits); a smaller scout (e.g. INT4 scout + larger K / guard) would trade more fallbacks for
~8 ms — needs the same parity bench. Long context: decode attention is latency-bound (~4.4 ms/token at 4K over 36
layers, same for FP16 and Q8 bytes) — a longer-CHUNK / more-warps kernel could halve it. 4096 context needs ~30 MiB
less prefill peak (or a smaller prefill chunk at 512 → measure).

---

## 4d. Phase 2 diagnostic — real tasks, KL blame, zero-VRAM recipe shootout (2026-12-08)

### Real-task scorecard (`eval_tasks_fp16_vs_nf4.py` → logs/eval_tasks.{log,json}, ~50 min)
Problems never seen by the quantizer (MBPP test / GSM8K test, minus the held-out split's documents). FP16 = exact
greedy output of the untouched model without 16 GB of VRAM: Stage 4 drafts, the layer-streamed original verifies
every drafted token in one batched prefill (~25 s/pass), the first FP16-disagreeing token is kept and Stage 4
redrafts (48-token window); 14 rounds until FP16 confirmed every answer. Answers stop at the first closed code block
/ final boxed answer for both models. MBPP scored by running its 3 asserts (`python -I`, 10 s timeout).

| | Stage 4 | FP16 | identical answers |
|---|---|---|---|
| MBPP, 20 problems, no thinking | 11/20 | 11/20 (1 discordant each way) | 3/20 |
| GSM8K, 10 problems, no thinking | 8/10 | 10/10 (both misses are reasoning slips; McNemar p = 0.5) | 1/10 |
| GSM8K, thinking (T 0.6 / top-p 0.95 / top-k 20) | 7/10 (mean 1,528 tokens, 20.6 tok/s) | — | — |
- The 3 thinking misses all hit the 2,300-token budget (cache 2560 − prompt); not loops (99–100 % unique text) —
  long deliberation on the same ambiguous problems Stage 4 missed without thinking. Answers diverge from FP16 early
  (median token ~15, often at a near-tie): task-level identity is not a useful bar, pass rates are.

### KL blame (`blame_nf4_layers.py` → logs/blame_nf4_layers.{log,json}, 17 min)
Fake-quant ablation (checkpoint NF4 weights, un-rotated, in stock HF layers; one streaming pass carries 44 residual
variants). "all" reproduces the runtime exactly: KL 0.0349, code PPL +1.96 %, prose −2.79 %.
- Projection types (all layers): gate 0.0095, down 0.0090, up 0.0066, o 0.0026, v 0.0022, q 0.0010, k 0.0008 → the
  MLP is ~75 %; code PPL: down +1.21 %, gate +0.86 %, up +0.53 %.
- Single layers: **layer 0 alone 0.0054 (15 % of all), almost all prose (prose KL 0.020, prose PPL −3.2 %)**; layers
  1–3 the same prose-only pattern; mid layers 9–15 and 24 ~0.001 each and carry the code KL. Quantizing layers 0–3
  *together* costs 0.0129 (2× the sum of their single-layer KLs): each GPTQ layer is fitted to the drifted inputs of
  the one before (target W X_q), so the drift compounds — this is the prose "PPL drops while KL is worst" anomaly.

### Recipe shootout (`shootout_nf4_recipes.py`, 4-layer subsets re-quantized, rest FP16; base reproduces the checkpoint bit-exactly)
| Recipe | Layers 0–3: KL (prose / C4-web*) | vs base | Layers 11–14: KL (code) | vs base | extra VRAM | decode |
|---|---|---|---|---|---|---|
| base (Stage 4) | 0.0178 (0.0495 / 0.0374) | — | 0.00353 (0.00433) | — | 0 | — |
| A broad calib (C4, code ×2, 256×512) | 0.0086 † | −33 % | 0.00401 (0.00474) | +13 % | 0 | 0 |
| B GPTAQ (target W X_fp) | 0.00078 (0.0010 / 0.00075) | −96 % | 0.00430 (0.00554) | **+22 %** | 0 | 0 |
| **Bd** GPTAQ, 10 % damping on the correction | 0.00068 (0.0009 / 0.00075) | −96 % | 0.00361 (0.00487) | +2 % | 0 | 0 |
| C1 fitted LUT per linear | 0.0071 † | −45 % | — | — | 0 (LUT buffer exists) | 0 |
| C2 CD polish + scale refit | 0.0039 † | −70 % | 0.00333 (0.00421) | −6 % | 0 | 0 |
| **BdC2** | **0.00058** (0.0009 / 0.00059) | **−97 %** | 0.00375 (0.00462) | +6 % | 0 | 0 |
| AB broad calib + GPTAQ | 0.0080 (0.0231 / 0.0155) | −55 % | — | — | 0 | 0 |
| ABC | 0.0015 † | −88 % | 0.00383 (0.00464) | +9 % | 0 | 0 |
| D down_proj G=64 | 0.0117 † | −9 % | 0.00368 (0.00459) | +4 % | **27 MiB** (> 25 cap) | ~−0.4 % bytes read, kernel change |
\* C4 validation shard 1 (8 × 512, never in any calibration), run `_L0-3_web`; † from the first L0-3 run (32-seq
held-out without C4; base there 0.01286). Mid-block differences under ±10 % are noise (D, strictly finer, scores worse).
- **GPTAQ fixes the early-layer drift on unseen web prose too** (web KL −98 %, web PPL −2.97 % → −0.04 %): general,
  not a wikitext artifact. Undamped it over-fits mid layers (+22 %); 10 % damping on W (C − H) H⁻¹ makes it neutral.
- Broader calibration loses in both blocks and blunts GPTAQ (AB 10× worse than B) — rejected.
- Mid/late layers (the code gap): nothing tested beats noise; the remaining error there is the NF4-G128 floor.
- Projection (linear, unverified): removing ~0.012 of the 0.035 → full-model KL ≈ 0.022–0.024, prose KL 0.071 →
  ~0.02–0.03, prose PPL anomaly gone, top-1 94.8 % → ~96 %; code PPL +1.96 % → ~+1.8 % (little change).

### Stage 5 prep (done; user decision: Bd only, no C2 / A / D)
- `quantize_qwen3_nf4_hadamard.py --gptaq --gptaq-damp 0.1 --out-dir ./qwen3-8b-nf4-stage5`: FP16 twin layer parked
  in CPU RAM + FP16 teacher stream; C = Σ x_fp x_qᵀ collected in its own pass per linear (twin on the GPU, both
  `down_proj`s parked for the 12288-wide pass); `gptaq_target` now lives in the quantizer (lower-peak, bit-identical to
  the shootout's version: `test_shootout_solvers.py` [5]) and the shootout imports it. Refuses to write into a
  directory that already holds a checkpoint (`--overwrite`). Metadata `gptaq: {enabled, damp: 0.1, recipe: Bd}`.
- 2-layer smoke (`--max-layers 2 --out-dir ./qwen3-8b-nf4-stage5-smoke`, logs/quant_stage5_smoke.log): 2.3 min,
  ~65 s/layer (Stage 4 ~37 s → full run ~40 min), peak **1.74 GiB** (fwd_C_down; other phases ≤ 1.46) < 1.8 cap.
  `shootout_nf4_recipes.py --layers 0,1 --recipes Bd --check-ckpt ./qwen3-8b-nf4-stage5-smoke`: all 8 fused linears
  **100.000 % bit-identical** to the shootout's Bd weights (rel. diff 0).
- Eval plumbing: `--checkpoint-dir` on `bench_fp16_vs_nf4.py` (NF4 hidden-state cache now per checkpoint, so `--reuse`
  only reuses the FP16/BF16 references), `eval_nf4.py`, `eval_tasks_fp16_vs_nf4.py` (+ `--fp16-from
  logs/eval_tasks.json`: reuse the FP16 answers, skip the ~14 min of FP16 streaming rounds (14 rounds); "identical" judged on
  text); `run_qwen3_nf4.py` / `calibrate_kv_center.py` already had it.
- Acceptance for promoting Stage 5 (then point `DEFAULT_CKPT` / the hard-coded bench paths at it): held-out KL below
  Stage 4's 0.0349 with no domain worse (code PPL not above +1.96 %), MBPP ≥ 11/20 and GSM8K ≥ 8/10 greedy,
  same VRAM (3.55 GB load, 2560 Q8 context) and decode tok/s, `eval_nf4.py` answers sane.

### Stage 5 result: FAILED — do not re-run full-model GPTAQ (user-run 2026-12-08; checkpoint deleted)
Full 36-layer Bd run (logs/quant_stage5.log), `calibrate_kv_center.py`, then the same benches as Stage 4
(logs/bench_fp16_vs_stage5.{log,json}, logs/eval_tasks_stage5.{log,json}, logs/eval_nf4_stage5.log):

| vs untouched FP16 (held-out 32 x 512) | Stage 4 | Stage 5 (Bd) |
|---|---|---|
| KL overall / top-1 | 0.0350 / 94.76 % | **0.0442 / 93.39 %** |
| chat KL / top-1 | 0.0198 / 94.91 % | **0.0410 / 92.88 %** |
| code KL / top-1 / ΔPPL | 0.0348 / 96.06 % / +1.95 % | 0.0514 / 94.84 % / +1.96 % |
| math KL / top-1 | 0.0137 / 97.38 % | 0.0231 / 95.82 % |
| prose KL / top-1 / ΔPPL | 0.0719 / 90.68 % / −2.83 % | 0.0615 / 90.02 % / **+4.74 %** |
| overall ΔPPL | −0.21 % | +1.95 % |
| MBPP greedy (FP16 11/20) | 11/20 | **9/20** |
| GSM8K greedy / thinking (FP16 10/10) | 8/10 / 7/10 | 8/10 / 6/10 |

Every gate failed except GSM8K greedy (tie). Why the shootout misled: it re-quantized 4-layer subsets with every
other layer FP16, so it never saw 36 layers of compounding. GPTAQ's correction W(C − H)H⁻¹ chases the FP16/quantized
input drift measured on 65 k calibration tokens; that drift (and the estimate's variance) grows with depth, and in
mid/deep layers the correction fits calibration noise (the L11–14 shootout already showed B +22 %, Bd +2 %: a
warning sign read as "noise"). Only prose KL improved, while its PPL flipped from −2.8 % to +4.7 %.
**Lessons:** (1) any recipe that uses teacher-stream statistics must be validated on the full model (fake-quant all
36 layers via `blame_nf4_layers.stream_eval`, ~20 min) before a full quantization; subset wins do not transfer.
(2) Stage 4 (`./qwen3-8b-nf4-hadamard`, plain GPTQ) stays the production checkpoint and the default everywhere.
(3) Early-layer-only GPTAQ (layers 0–3, where it measured −96 %) remains untested at full-model scale; low priority.

## 4e. Phase 3 — Stage 4 web chat server (2026-12-08)
`server_littlebit.py` (FastAPI + uvicorn, 127.0.0.1:8000) now serves Stage 4 by default; UI in `web/index.html`;
the legacy LittleBit 0.55 bpw engine moved unchanged into `littlebit_legacy.py` behind the same backend interface.
- **Backends** (`load / prefill(ids, start) / step(tok) / unload`): `Stage4Backend` = `load_nf4_model` +
  `build_decoder(q8, 2560)` (Q8 KV, TC prefill, CUDA graph, two-stage CPU head); `LittleBitBackend` (2048 ctx, no
  prefix reuse). UI selector → `POST /api/backend` does a full unload + load (~9 s each way; one model on the GPU;
  Stage 4 → LittleBit → Stage 4 returns to the same VRAM ± 8 MiB). All CUDA work runs on one worker thread.
- **Streaming**: `POST /api/chat` → SSE JSON events `meta` (prompt / reused / prefilled tokens, messages dropped,
  effective max_new_tokens) → `prefill` (ms, tok/s) → `delta` {channel think|answer, text} → `stats` every 0.4 s
  (tok/s, context used / 2560, allocator peak VRAM) → `done` (finish_reason stop|length|context|cancelled, answer,
  reasoning). Text goes through `text_stream.TokenTextStream` (whole characters only). `/api/stop` and client
  disconnect cancel at the next token; a second concurrent request gets 409. `/api/info` (nvidia-smi device VRAM:
  under WDDM `torch.cuda.mem_get_info` reports 0 free).
- **Multi-turn**: the browser keeps the conversation and sends it whole; the server renders the Qwen3 chat template
  (earlier turns' `<think>` dropped by the template) and drops the oldest exchanges until prompt + max_new_tokens
  ≤ 2560 (UI greys them out + banner); a single message that does not fit is a clean error. **Prefix KV reuse**:
  new `NF4Decoder.prefill(ids, start=k)` (default 0 = unchanged) continues from cached slots; the server reuses the
  longest common token prefix with the previous request (exact: greedy reply identical with and without reuse).
  Because the template re-renders the last answer without its empty think block, a follow-up re-prefills the last
  answer + the new message (typically 50–300 tokens, ~0.3 s).
- **Thinking toggle**: `enable_thinking` in the template; UI presets thinking T 0.6 / top-p 0.95 / top-k 20 /
  rep 1.0 / 1536 new tokens, non-thinking T 0.7 / top-p 0.8 / top-k 20 / rep 1.05 / 1024 (Qwen3 recommendations);
  `<think>`/`</think>` token ids route deltas into a collapsible "Reasoning" box (open while streaming, collapsed
  when done). Sampler: repetition penalty on prompt + reply ids, temperature, top-k, top-p, seeded generator.
- **Measured** (`test_server_api.py`, `test_web_ui.mjs`, both ALL PASS; logs/web_ui.png): decode 21–22 tok/s
  streamed (deltas arrive at ~22.5 tok/s), prefill 236 ms for a 29-token chat prompt and 495 tok/s at 2002 tokens
  (= `bench_nf4_prefill.py`), a 2002 + 220-token request peaks at 3706 MiB allocator / **3875 MiB nvidia-smi**
  (below the ~3930 MiB spill point). Load 12 s + sampler/graph warm-up (removes a ~0.3 s first-token stall from
  lazy CUDA kernel loading). Thinking mode on 17 × 23: 935–1252 tokens of (correct, verbose) reasoning → "391".
- Known: the first short prefill after a > 1024-token one is ~0.3 s slower (the long prefill releases cached
  blocks to keep WDDM's dedicated count low). Legacy LittleBit answers are low quality (0.55 bpw) — fallback only.

### Next
- Markdown rendering beyond code fences (lists/headers/math), per-message copy/regenerate, conversation export.
- Optional: stop strings, presence penalty, persistent conversations (localStorage).

## 4f. Official benchmark suite — FP16 vs official Q4_K_M vs Stage 4 (2026-12-08)
`bench_official_suite.py`: EleutherAI lm-evaluation-harness 0.4.13 task configs, same prompts / few-shot samples /
HF-tokenized ids / left-truncation to 2048 tokens / greedy decoding for all three; results per model in
`logs/official_suite_<model>.json` (+ `.log`), written after every task, resumable; each model runs in its own child
process; side-by-side Markdown table at the end (`--table` prints it from the JSONs).
- **Installs**: `lm-eval==0.4.13` (+ datasets 5.2, evaluate; torch 2.10 / transformers 5.24 unchanged),
  `llama-cpp-python==0.3.37` prebuilt CUDA wheel (`--index-url https://abetlen.github.io/llama-cpp-python/whl/cu124`,
  py3-none-win_amd64, uses the CUDA 12.8 toolkit DLLs). `models_gguf/Qwen3-8B-Q4_K_M.gguf` (5.03 GB, gitignored).
  GGUF tokenizer = HF tokenizer (checked), so token ids are fed to llama.cpp directly.
- **Tasks**: wikitext (WikiText-2 test, rolling 2048-token windows), arc_challenge 25-shot (all 1,172), mmlu 5-shot
  (`--quick` 10/subject = 570, `--full` 14,042), humaneval_instruct (164, chat template), gsm8k 5-shot (chat
  template, few-shot as multi-turn; `--quick` 250, `--full` 1,319). Loglikelihood tasks raw; generative tasks use
  the chat template with `enable_thinking=False`. HumanEval: HF `code_eval` refuses Windows → `WindowsCodeEval`
  (candidate + official tests in an isolated `python -I` subprocess, official 3 s timeout); "```" added to the stop
  strings (output-identical: the task's filter cuts at the first ```).
- **Stage 4 LM**: tensor-core prefill + Q8 KV with longest-common-prefix reuse (`_prefill_static(all_positions=True,
  start=k)`), exact log-softmax through the original FP16 `lm_head` streamed to the GPU in 4096-row chunks
  (`torch.mm(..., out_dtype=float32)`: fp32 accumulation, ~70 MB); generation = CUDA graph + two-stage head, greedy.
  Stage 4 sits ~50 MiB below the WDDM spill point: `trim_cuda_cache()` after each prefill keeps the allocator pool
  from fragmenting past it (before the fix MMLU ran at 10 s/question with VRAM paged out; after: 0.36 s).
- **Q4_K_M**: llama.cpp low-level batch API (per-token logits flags, `llama_memory_seq_rm` prefix reuse, logits
  reduced per 512-row batch), its own Q6_K output head. `-ngl` auto-tune (cached in
  `logs/official_suite_q4km_ngl.json`, `--retune-ngl`) under the scoring workload: ≥ 29 layers silently pages VRAM
  (31 layers: 119 tok/s prefill), **27 layers = 895 tok/s prefill / 13.0 tok/s decode**, 26: 870 / 12.1, 24: 821 /
  10.6. Its "shared GPU memory" includes llama.cpp's pinned 311 MB logits buffer (not a spill).
- **FP16**: layer-streamed stock HF `Qwen3DecoderLayer` (fp16, sdpa). Loglikelihood requests sharing a prefix are
  tree-packed (prefix once, branches attend to prefix + themselves via a boolean 4-D mask, positions continue after
  the prefix; memory-efficient SDPA kernel, ~50 MiB at 3,072 tokens): MMLU smoke 168K → 68K tokens. Packed ==
  unpacked up to the attention-kernel noise (max |Δ logprob| 0.043, identical to swapping is_causal for an explicit
  causal mask). One preallocated [tokens, D] buffer per pass (per-pack tensors fragmented to ~32 KB/token; now
  8 KB/token, `--fp16-pass-tokens 128000` ≈ 3.1 GB). Generation = draft-and-verify (Stage 4 drafts 48-token windows,
  one streaming pass verifies all pending answers; first drafts reused from the Stage 4 run via
  `logs/official_suite_drafts.json`): HumanEval smoke converged in 4 rounds, GSM8K in 5. bf16 (release dtype) vs
  fp16 on the WikiText smoke: 14.94 vs 14.82 word PPL → the fp16 reference is sound.
- **Smoke (`--smoke`, 5 per task / per MMLU subject), all 3 models end-to-end, zero crashes:**

| smoke | Original FP16 | Official Q4_K_M | Our Stage 4 |
|---|---|---|---|
| WikiText-2 word PPL (5 docs) | 14.822 | 13.617 | 13.731 |
| ARC-Challenge acc_norm (n=5) | 60.0 | 40.0 | 40.0 |
| MMLU acc (n=285) | 78.95 | 78.25 | 79.30 |
| HumanEval pass@1 (n=5) | 100 | 100 | 80 |
| GSM8K strict (n=5) | 80 | 100 | 100 |
| Size on disk | 16.38 GB | 5.03 GB | 6.07 GB |
| Prefill / decode tok/s @ 2048 ctx | streamed | 898 / 11.3 | 491 / 21.7 |
| Peak VRAM / process RAM | 3877 / 11132 MiB | 3953 / 7061 MiB | 3935 / 3834 MiB |
- WikiText PPL is **not** a fidelity measure here: both quantized builds score below the original (Stage 4's GPTQ
  calibration includes wikitext-train; cf. §4b prose PPL −2.8 %). Use MMLU / ARC / HumanEval / GSM8K.
- Rough wall-time estimates from the smoke rates: `--quick` ≈ 2 h stage4 + 2 h q4km + 4 h fp16 (GSM8K
  draft-and-verify dominates); `--full` ≈ 7 h + 8 h + 13 h.

### Next
- User runs `--quick` (then `--full`); fill the results table here. Paired per-question comparisons are possible
  from the `samples` stored in each JSON (doc_id → correct / pred).

## 4g. Sub-8-bit KV cache shootout (TurboQuant / PolarQuant style) — NEGATIVE, closed (2026-12-10)
Goal was 4,096–4,608 tokens on GPU via a rotated non-uniform 4-bit KV cache with near-zero accuracy loss.
Gates vs the Q8 cache: held-out KL < 3e-3 (overall and per domain), top-1 ≥ 98.5 %, needle-in-a-haystack 10/10 at
~3,800 tokens, MBPP ≥ 11/20, GSM8K ≥ 8/10. **Decision (user): no 4/5/6-bit KV kernel is built; Q8 stays untouched.**
- **Harness** (`shootout_kv_q4.py`, Python only, no runtime change): `SimKVDecoder` copies
  `NF4Decoder._prefill_static` / `_attend_q8` and passes every layer's K / V through a codec. Simulated Q8 vs the
  real decoder: KL 8e-8, identical needle and task scores → the numbers measure the formats, not the harness.
  Results: `logs/shootout_kv_q4.json` (32 × 512 held-out + 4 × 4096 long + needle + tasks) and
  `logs/shootout_kv_q4_blame.json` (8 passages, held-out only: recipe screen + per-layer blame).
- **Budget**: Q8 at 2,560 = 182.8 MiB. Q8 = 73.1 KiB/token; FP16 = 144.

| Config | n | KiB/tok | Max ctx in 183 MiB | KL vs Q8 | Top-1 % | Needle (single/multi) | MBPP / GSM8K |
|---|---|---|---|---|---|---|---|
| Q8 (current) | 32 | 73.1 | 2,560 | — | — | 10/10, 10/10 | 11/20, 8/10 |
| FP16 cache | 32 | 144 | 1,280 | 2.1e-4 | 99.69 | — | — |
| A: all 4-bit (Lloyd-Max, ls, rs) | 32 | 37.1 | 4,992 | 2.0e-2 | 95.85 | 10/10, 10/10 | 9/20, 9/10 |
| B: Q8 layers 0,1,34,35 + 4-bit | 32 | 41.1 | 4,544 | 1.6e-2 | 96.21 | 10/10, 10/10 | 11/20, 8/10 |
| C: B with group-32 NF4 | 32 | 44.1 | 4,224 | 1.2e-2 | 96.67 | 10/10, 10/10 | 9/20, 9/10 |
| D: K8 V4 | 32 | 55.1 | 3,392 | 5.1e-3 | 97.87 | 10/10, 10/10 | 11/20, 9/10 |
| all 4-bit + calibrated transform | 8 | 37.1 | 4,992 | 1.3e-2 | 96.60 | — | — |
| K8 V4 + transform | 8 | 55.1 | 3,392 | 3.5e-3 | 98.29 | — | — |
| K5 V5 + transform | 8 | 46.1 | 4,032 | 3.7e-3 | 98.36 | — | — |
| **K6 V5 + transform** (only pass) | 8 | 50.6 | 3,648 | 2.1e-3 | 98.87 | not run | not run |
| K6 V6 + transform | 8 | 55.1 | 3,392 | 1.7e-3 | 99.22 | — | — |

- **Why 4-bit fails**:
  - It is the codebook's information limit, not the recipe. After the randomized Hadamard every layer's K and V
    measure 20.3–21.0 dB SQNR, exactly the 16-level Lloyd-Max bound (Q8 ≈ 42–44 dB). NF4 vs Lloyd-Max,
    group-32 scales, least-squares rescale and value centering all move KL ≤ 1.5×. Reaching 3e-3 from 2e-2 needs
    ~8 dB more, which is beyond even the 4-bit rate-distortion bound.
  - Keys cause ~80 %: K4 V8 = 2.3e-2, K8 V4 = 5.3e-3 (Qwen3's large query norms amplify q·δk).
  - Error is spread over all layers: one-layer-at-a-time blame sums to 0.036 (L0 7e-3, L10 3e-3, the rest
    3e-4–1.7e-3), so keeping a few layers at Q8 cannot reach the gate.
  - The query/o_proj-aware transform (`qa`) helps ~1.7×, not enough at 4 bits.
  - Needle-in-a-haystack does not discriminate (all configs 10/10); A and C dropped MBPP to 9/20.
- **Why K6 V5 was rejected anyway**: passed KL / top-1 only on the 8-passage screen. Its 128 × 128 transform
  matrices cost ~18 MiB, leaving a net gain of only ~750 tokens over Q8 at 2,560, for 5/6-bit packing plus a
  per-head matrix multiply in the decode kernel. Not worth it under the zero-degradation rule.
- Note: the simulator stores 5/6-bit codes one per byte, so those configs used about as much VRAM as Q8 and the
  4,096-token passes spilled (~615 MiB shared). Don't re-run them without packing.

### Next
- Longer context, if wanted, must come from the Q8 path itself (prefill peak at 512-token chunks, §4c Next), not
  from fewer KV bits. → Done in §4h (pinned-RAM offload, 16,384 tokens).

---

## 4h. Pinned-RAM Q8 KV offload + 1-layer-ahead prefetch → 16,384-token context (2026-12-10)

Default is now `--kv-offload pinned` with `--max-ctx 16384` (limit 32768). `--kv-offload none` is the old all-GPU
path (default 2560). Weights untouched; output bit-identical to `none`.

### Step 1: PCIe sanity check (`bench_pcie_overlap.py` → logs/bench_pcie_overlap.{log,json})
- Pinned H2D: 11.6 GB/s at 1 MiB, **12.2–12.3 GB/s at 4–32 MiB**. Copies spread across the 1.17 GiB block of 36
  layers run at 11.1–11.3 GB/s (page translation). `asyncEngineCount = 1`: one copy engine.
- Overlap with the 36-layer NF4 GEMV graph (20.3 ms) on a separate stream: **0.93 / 0.99 / 1.00** at 4 / 8 / 16 MiB
  per layer; compute slows 4–7 % while copies run. Inside one graph (per-layer copy → compute events): 0.84 / 0.89 /
  0.94 at 1 / 4 / 8 MiB.
- `cudaGraphExecMemcpyNodeSetParams1D` re-sizes 36 memcpy nodes in 66 µs total, bytes verified.
- **Pinned host memory counts 1:1 as WDDM `Shared Usage`** (1 GiB pinned: 462 → 1,486 MiB). So "spill" = shared
  growth above the post-build baseline (pinned at 16K: 78 + 1,170 = 1,248 MiB).

### Design
- **Token-major Q8 record** (`cuda_decode_attn.cu`, `CacheLayout{hs, ts, ss}`): per layer uint8 `[L, 2080]`, one
  record per token = K int8 `[8][128]` | V int8 `[8][128]` | K scales fp16 `[8]` | V scales fp16 `[8]`. The filled
  prefix of a layer is one contiguous `seq_len × 2080` byte copy. FP16 cache stays head-major. `q8_views()` gives
  strided K/V/scale views for prefill.
- **Host**: all 36 layers in one `cudaHostAlloc` block (`cuda_kv_offload.cpp`, 1,170 MiB at 16K; torch's caching host
  allocator would round to 2 GiB). **GPU**: 2 layer slots `[2, L, 2080]` (65 MiB at 16K), layer i uses slot i & 1.
- **Write-back**: `kv_store_q8` writes the new token's record to the GPU slot and, through the UVA-mapped pointer, to
  the host mirror in the same kernel (+2 µs; no D2H copy).
- **Decode graph**: a copy stream fetches layer l (waits `ev_free[l-2]`), compute waits `ev_copied[l]`. Layers 2..35
  are H2D memcpy nodes in the captured graph, re-pointed and re-sized before each replay (`set_memcpy_sizes`).
  Layers 0–1 are prefetched during the CPU `lm_head` (`TwoStageCPUHead.after_d2h` hook).
- **Resident layers**: the 65 MiB slot pool is re-planned in 512-token steps; when the filled prefix is short, up to
  34 layers stay resident in the pool (34 at ≤ 512, 10 at 2K, 5 at 4K, 0 at 16K). Kernels read the cache base from a
  device pointer table (`decode_attention_q8_ptr` / `kv_store_q8_ptr`), so one graph serves every plan. Resident
  layers' copy nodes shrink to 1 record (a node can't copy 0 bytes).
- **Prefill**: already 512-token chunks; attention = fp32 math SDPA over bounded score blocks (≤ 8 MiB per kv head),
  never a 512 × 16384 matrix. With pinned, each chunk fetches the earlier tokens of each layer through the same
  copy-stream pipeline.

### Gates (`bench_kv_offload.py --phase ref|parity|speed|niah` → logs/bench_kv_offload_<phase>.{log,json})
1. **Bit-exact**: `none` (new layout) and `pinned` at C = 16384 vs the pre-change HEAD reference at chat512 and
   wiki2048: 64 greedy tokens identical, max |Δlogit| **0**, KL **0**, prompt hidden states bit-equal. A 480-token
   prompt + 64 steps across the 512-slot re-plan: pinned vs none also exact.
2. **Speed / VRAM** (wikitext prose, 64 decode steps with the head guard on; `nvidia-smi` sampled at 4 Hz except
   during timed decode, which it slows by 1–2 tok/s):

   | mode | tokens | prefill tok/s | decode tok/s (FP16 head fallbacks) | max dedicated MiB (nvidia-smi) | WDDM spill |
   |---|---|---|---|---|---|
   | pinned | 512 | 443 | 22.23 (0) | 3,759 (3,757) | 0 |
   | pinned | 2,048 | 488 | 20.05 (3) | 3,759 (3,757) | 0 |
   | pinned | 4,096 | 373 | 15.88 (14) | 3,761 (3,759) | 0 |
   | pinned | 8,192 | 251 | 12.58 (1) | 3,759 (3,757) | 0 |
   | pinned | 15,360 | 157 | 7.35 (8) | 3,767 (3,765) | 0 |
   | pinned | 15,500 | 153 | 7.42 (3) | 3,767 (3,765) | 0 |
   | none (C 2560) | 512 | 477 | 22.64 (0) | 3,889 (3,889) | 0 |
   | none (C 2560) | 2,048 | 468 | 20.23 (3) | 3,889 (3,889) | 0 |

   Fixed-fill decode, guard off, no polling (scratch diag): pinned 22.89 / 21.44 / 19.45 / 12.84 / 7.44 at
   512 / 2K / 4K / 8K / 16K vs none 23.34 / 22.08 / 21.07 at 512 / 2K / 4K. **~120 MiB less VRAM**, 6.4× context.
3. **NIAH** at 14,900 tokens, single needle, depths 0 / 25 / 50 / 75 / 100 %: **5/5**.
4. Server + UI default to 16,384 (`--max-ctx`, `--kv-offload`); `test_server_api.py` and `test_web_ui.mjs` ALL PASS
   (decode 21–22 tok/s in chat).

### Findings
- The CPU INT8 scout saturates DRAM, so DMA during the head is slow; only layers 0–1 are fetched there.
- In-graph copies add ~11–13 % of their own duration to GPU time (parallel unrelated copies don't), which is the
  pinned-vs-none gap at 4K (~19.5 vs 21 tok/s clean). At 4K the copy stream moves ~30 layers × 8.5 MB ≈ 260 MB per
  token (≈ 23 ms at 11.2 GB/s), ~0.76 ms per layer against ~0.83 ms of compute: a 1-layer-ahead, 2-slot pipeline has
  almost no slack, so any jitter stalls the compute.
- Borrowing the allocator's reserved-but-free cache (78–128 MiB, fragmented ≤ 20 MiB) for more resident layers:
  rejected (fragile).
- **Correction (2026-12-10): long-context decode at 8K–16K is PCIe-bound, not attention-bound.** Every token streams
  the filled prefix of every non-resident layer: 8K ≈ 35 layers × 17 MB ≈ 0.6 GB/token ≈ **53 ms** of the 79.5 ms
  step; 15,360 tokens = 36 × 15,360 × 2,080 B ≈ 1.15 GB/token ≈ **103 ms** of the 136 ms step (at 11.2 GB/s). The
  20.8 ms Q8 attention kernel (36 layers at 16K, `test_kv_q8.py`) runs hidden underneath those copies. (An earlier
  version of this note said the opposite.)

### Next
- Long-context decode: fewer PCIe bytes per token (multi-token verification amortizes one fetch over several tokens;
  more resident layers), not a faster attention kernel. Prefill attention is O(T²) → 153 tok/s at 15K.
- Close the 4K gap: more resident layers / deeper slot rotation if VRAM frees up elsewhere.

## 4i. Milestone 1 — certified exact CPU `lm_head` v2 + frequency-ordered scout (2026-12-10)
Goal: remove the head's full-FP16 fallbacks (14/64 at 4K prose = the 15.88 tok/s step), make greedy / top-k sampling
*provably* identical to the FP16 head, and prepare the head for overlap with the next GPU step. Weights and the GPU
decode path are untouched.

### Design (`cpu_lm_head.cpp`, `cpu_lm_head_ops.py`)
- **Per-row bound.** At quantization, `beta_i = ||e_i||·(1+1e-3) + 1e-3·s_i + γ·(s_i·||q_i|| + ||w_i||)·(1+1e-3)`
  (e = W − s·q, γ = D·2⁻²⁴/(1 − D·2⁻²⁴) covers fp32 accumulation). Then |z_i − a_i| ≤ beta_i·||h|| with
  `hn = ||h||_fp64·(1+1e-6)`. The scout writes `key_i = a_i + beta_i·hn` and picks the re-scored rows by **key**, not by
  approx. Empirical max |z − a| / bound = **0.0865** (4,096 positions × all 151,936 rows; must stay < 1).
- **Certification.** UB = the largest key among rows *not* re-scored. The callers declare their sampler with
  `head.set_sampling(temperature, top_k, top_p, repetition_penalty, seen)`. A repetition penalty only lowers logits,
  so UB stays valid.
  - greedy (k = 1): certified if t₁ > UB + |UB|·2⁻¹⁰ + 1e-5, where t₁ is the best exact logit after the penalty.
  - top-k (0 < k < V): the same test with t_k = the k-th exact value. Temperature and top-p only act inside the set, so
    the sampled distribution is exact.
  - `top_k = 0` (mass mode, `eval_nf4` / `run_qwen3_nf4`): not certifiable. It keeps the tail-mass guard (`--head-guard
    0.01`), now evaluated at the sampler's actual temperature (in-kernel `exp((a − max)/T)`). Without `set_sampling`
    the default is the old mass guard at T = 1.
- **Escalation ladder.** If not certified: 512 → 4,096 → 16,384 rows (`select_topk` on the keys; already re-scored
  rows are skipped), then the full 151,936-row FP16 head. The exact rows are `F.linear` on `index_select`, so they are
  bit-identical to the FP16 head.
- **Tie order (found by Gate 1).** fp16 logits tie often, and `torch.topk`'s order among ties depends on the whole
  vector, so the same set could sample differently. Top-p cutoffs inside a tie changed membership too (prose seq 0,
  pos 392: tokens 892 / 476, both 16.5). Fix: `cpu_lm_head_ops.topk_canonical` (value descending, then token id
  ascending), used by the server sampler and the bench. Other sorts of probabilities are `stable=True`. This changes
  the server's tie-breaking only.
- **Frequency-ordered scout** (`calibrate_head_order.py` → `<ckpt>/lm_head_order.safetensors`, ~21.9M calibration-side
  tokens): scout row r holds token `perm[r]`. `out16` is scattered back through `perm` in the kernel, and `inv_perm`
  maps back, so returned logits / ids are unchanged. Held-out coverage of the first N rows: 84.3 % (4K), 89.8 % (8K),
  94.1 % (16K), 98.1 % (32K). Scout cost unchanged (17.5 → 17.6 ms; key + scatter ≈ +0.1–0.2 ms).
- **Split hook** (prep, off by default): `head.early_rows = N` scores rows [0, N) (`int8_rows`), calls
  `head.on_guess(token)` with their argmax, then finishes rows [N, V) (`int8_gemv(row_start=N)`). The output is
  identical with and without the hook (`test_cpu_lm_head.py [cert]`).

### Gates
1. **Bit-exact on 4,096 held-out positions** (`bench_head_cert.py`, CPU only, 8 sequences × 512 →
   logs/bench_head_cert.{log,json}):

   | sampler | identical | levels (512 / 4096 / 16384 / full) | ms/call |
   |---|---|---|---|
   | greedy | 4096/4096 | 4096 / 0 / 0 / 0 | 18.8 |
   | greedy, rep 1.05 | 4096/4096 | 4096 / 0 / 0 / 0 | 18.8 |
   | T 0.6, top-k 20, top-p 0.95, rep 1.05 | 4096/4096 | 4096 / 0 / 0 / 0 | 18.8 |
   | T 0.7, top-k 20, top-p 0.8, rep 1.05 | 4096/4096 | 4096 / 0 / 0 / 0 | 19.0 |
   | mass T 0.7, top-p 0.9, rep 1.15 (guard 0.01) | nucleus set + logits 4096/4096, max TV 2.2e-8 | 4081 / 6 / 4 / 5 | — |

   The old T = 1 guard took 177 full-FP16 fallbacks on the same positions. Bound soundness 0.0865.
2. **Early-guess hit rates** (argmax of the first N scout rows equals the emitted token, same positions):

   | N | greedy | seeded T 0.6 | seeded T 0.7 |
   |---|---|---|---|
   | 4K | 86.4 % | 74.5 % | 75.2 % |
   | 8K | 90.0 % | 77.7 % | 78.2 % |
   | 16K | 94.1 % | 81.0 % | 81.7 % |
   | 32K | 97.7 % | 84.2 % | 84.8 % |

3. **Speed** (`bench_kv_offload.py --phase speed --offloads pinned`, same session; `--head-sampler legacy` = the mass
   guard at T = 1 with the new ladder → logs/bench_kv_offload_speed_head_{cert,legacy}.*):

   | prompt | before (§4h) | legacy + ladder | certified greedy | full-FP16 fallbacks |
   |---|---|---|---|---|
   | 512 | 22.23 tok/s | 22.34 | 22.27 | 0 |
   | 2,048 | 20.05 | 21.00 | 20.82 | 0 |
   | 4,096 | 15.88 (14/64 fallbacks) | 18.54 | **18.68** | 0 (was 14/64) |

   Peak dedicated 3,759–3,761 MiB, 0 spill. **The ≥ 19.0 tok/s 4K target is missed by ~0.3 tok/s (53.5 ms vs 52.6 ms
   per token).** The head is at its DRAM floor (18.3 ms per call, 17.6 ms of it the scout). The rest of the 4K step is
   the GPU graph + in-graph KV copies, which this milestone was not allowed to touch. Closing it is #2 (overlap).
4. `test_cpu_lm_head.py` ALL PASS; `test_server_api.py` ALL PASS; `node test_web_ui.mjs` ALL PASS (20.2 tok/s chat).

### Next
- **#2: overlap the head with the GPU.** Use the split hook with N ≈ 8K–16K: launch the next graph step on the guessed
  token (90–94 % greedy hit rate) while the CPU finishes the remaining rows and certifies, and discard it on a miss.
  The head's ~18 ms then mostly hides under the ~25–35 ms GPU step. For sampling (75–85 % hit rates), guess the
  sampled token from the first N rows with the same seed and an adaptive guard. → done in §4j.

## 4j. Milestone 2 — bit-exact CPU head / GPU graph overlap (2026-12-10)
Hide the ~18 ms CPU head under the next GPU step. Weights, the Q8 KV format and the graph itself are unchanged.

### Design (`run_qwen3_nf4.py` `NF4Decoder.step` / `_logits` / `_speculate` / `_unwind`)
- `step(tok)` commits token `tok` at slot p and returns its logits. In `_logits(p)` the head runs with the split hook
  (`early_rows = overlap_rows`). After the D2H it queues the next step's KV prefetch (`after_d2h`), scores scout rows
  [0, N) (~1.9 ms at N = 16,384) and calls `on_guess(g)`. The decoder then launches the step for `g` at slot p + 1
  (embed, pointer table / memcpy nodes, graph replay) and records `_spec = (p + 1, g)`. Meanwhile the CPU scores the
  remaining rows, certifies and returns the logits; the caller samples as before.
- Next `step(tok)`: if `(seq_len, tok) == _spec` (**hit**), the graph already ran: only the head runs. **Miss**:
  `_unwind`. The speculative replay wrote only slot p + 1 (GPU slot + pinned mirror), so the resident layers still hold
  slots 0..p (`_res_valid = p + 1`), and the rotating slots are re-fetched. The step is replayed with `tok` and
  overwrites that slot in both places. The CUDA stream orders everything; the copy stream waits on it.
- `seq_len` never counts the speculative slot. `drop_speculation()` (also called by every prefill) forgets it after
  EOS / stop / max tokens / cancel. The server calls it in `end_turn()`.
- The sampler, its RNG and `seen` are untouched (caller code). Its GPU ops simply queue behind the speculative replay,
  which the next head needs anyway.
- The graph writes a private `gout`; `dec.out` is a snapshot of the committed step taken before any speculative
  launch (`bench_nf4_kv.py` reads it).
- **Rolling guard**: hit rate over the last 32 guesses < 40 % → plain steps for 64 tokens (doubling up to 1,024 while
  probes keep failing). This triggers only on teacher-forced loops.
- N = 8,192 vs 16,384: within noise on speed (64-step wikitext: 8K +0.2–1.1 tok/s; 300-token chat / code: 16K
  +1–2.6 tok/s in one run, equal in the rerun). **16,384 locked** for its higher hit rate (greedy 92 % vs 85 % on
  chat / code).
- Flags: `--overlap-rows N` / `--no-overlap` on `run_qwen3_nf4.py`, `eval_nf4.py` (via `add_kv_args`) and
  `server_littlebit.py`.

### Gates
1. **Bit-exact** (`bench_overlap.py` → logs/bench_overlap_main.{log,json}; one pinned decoder, overlap off vs on):

   | run (300 tokens) | ids + every step's logits | off → on tok/s | hits |
   |---|---|---|---|
   | greedy chat / code / prose (450-token prompt crosses the 512-slot re-plan) | identical ×3 | 22.4–22.8 → 31.4–33.4 | 92–97 % |
   | T 0.6 / p 0.95 / k 20 (rep 1.05, seeded) chat / code / prose | identical ×3 | 20.7–21.7 → 23.6–30.9 | 67–91 % |
   | T 0.7 / p 0.8 / k 20 chat / code / prose | identical ×3 | 20.9–21.3 → 23.8–30.0 | 71–90 % |
   | turn ending on EOS, then turn 2 on the reused prefix (+64 greedy) | identical; seq_len 21 == committed 21 | | |
   | turn ending on max tokens (no explicit drop) + turn 2 | identical; seq_len 61 == committed 61 | | |
   | 200 teacher-forced random tokens (guard) | identical; paused 136 / 200 steps | 22.6 → 21.2 | 0 % |

   `bench_kv_offload.py --phase parity`: tokens identical and prompt hidden states bit-equal vs the stored reference;
   pinned vs none across the re-plan exact (Δ 0). The logits differ from `logs/kv_offload_ref.pt` by max 0.25 / KL ≤
   3.6e-6, **identically with `--no-overlap`**. This comes from §4i, not from the overlap: the reference was recorded
   with the old head, whose guard took the full FP16 head; the ladder now stops at 4,096 exact rows, so the other rows
   keep their INT8 approximations.
2. **Speed / VRAM** (`bench_kv_offload.py --phase speed --offloads pinned`, wikitext, 64 steps;
   logs/bench_kv_offload_speed_ov_{off,16k,8k}_{greedy,t06}.*):

   | prompt | greedy off | greedy on (hits) | T 0.6 off | T 0.6 on (hits) | max dedicated | spill |
   |---|---|---|---|---|---|---|
   | 512 | 22.29 | **33.81** (60/63) | 21.02 | 31.95 (60/63) | 3,759 | 0 |
   | 2,048 | 20.83 | **29.71** (61/63) | 19.93 | 23.55 (46/63) | 3,759 | 0 |
   | 4,096 | 18.08 | **22.06** (58/63) | 17.68 | 18.12 (47/63) | 3,761 | 0 |
   | 8,192 | 11.18 | **14.14** (63/63) | 12.23 | 12.27 (58/63) | 3,761 | 0 |

   Targets ≥ 28 tok/s at 512 and ≥ 22 at 4K: met (greedy). Sampling at 2K+ on prose gains less: 73–75 % hits there,
   and a miss replays a full (long) GPU step. 8K single runs vary ±8 ms. Chat in the server: **29.3–30.1 tok/s** (was
   20.2), hits 83–100 %.
3. `test_cpu_lm_head.py`, `test_server_api.py` (new checks: decoder `seq_len` == committed tokens after a turn and
   after a cancel, `/api/info` `kv_tokens`) and `node test_web_ui.mjs`: ALL PASS.

### Next
- Sampling hit rate at long context: guess with the sampler itself (same generator state) on the first N rows' top-k,
  or launch two guesses. Needs a cloned CUDA generator; not done.
- Long context stays PCIe-bound (§4h): at 8K the head is hidden, and the step is the ~0.6 GB/token KV stream.

## 4k. Milestone 3 — persistent prefix KV cache + OpenAI-compatible API + thinking budget (2026-12-10)

### Prefix KV cache (`prefix_cache.py`, `NF4Decoder.export_kv` / `import_kv` / `kv_layout`)
- Entry = the exact Q8 records of a token sequence, `[36, n, 2080]` uint8, copied byte for byte from the pinned
  host block (all-GPU mode: from / to the GPU cache), plus the final-norm hidden state of its last token (8 KB).
  Prefill now leaves that hidden state in `dec.out`.
- Key = sha256(fingerprint + token ids). The fingerprint covers the checkpoint's .json / .safetensors files (small
  ones by content, large ones by size + mtime), the record layout, `PREFILL_CHUNK`, `Q8_PER_HEAD_FROM`, the
  tensor-core prefill settings, the torch version and the GPU name. One folder per fingerprint.
- `lookup(ids)` returns the entry with the longest common token prefix m. KV at a slot depends only on the tokens up
  to it, so slots 0..m-1 are the KV of `ids[:m]`. `read_into` reads them per layer straight into the pinned block
  (RAM tier: memcpy).
  - Exact full match + stored hidden state: no prefill; the lm_head re-runs on the hidden state under the request's
    sampler. Stored logits would only be certified for the sampler that produced them.
  - Otherwise: `prefill(start = min(m, len - 1))`, which is the same path the live multi-turn reuse already uses.
- `put` happens after a turn of ≥ `--prefix-min-tokens 1024` committed tokens. The blob goes to the RAM tier (LRU,
  `--prefix-ram-gb 1`, pageable memory) and a writer thread persists it (tmp + rename; meta last, so half-written
  entries are never indexed). Entries that are a prefix of the new one are superseded and deleted. Disk LRU cap
  `--prefix-cache-gb 4` in gitignored `kv_cache/`.
- Server: `restore_prefix` runs before the prefill when the estimated saving is positive (400 tok/s prefill vs
  1.5 GB/s read). The `meta` / `done` events report `restored_tokens`, and `/api/info` reports `prefix_cache`.

### OpenAI-compatible API (`server_littlebit.py`)
- `GET /v1/models` and `POST /v1/chat/completions`, streaming (SSE chunks, `[DONE]`, `stream_options.include_usage`)
  and non-streaming.
- Parameters: `temperature`, `top_p`, `max_tokens` / `max_completion_tokens`, `stop` (≤ 4), `seed`, `logprobs` +
  `top_logprobs` (≤ 20). Extensions: `top_k`, `repetition_penalty`, `max_thinking_tokens`, `enable_thinking` /
  `chat_template_kwargs`.
- Defaults are the UI presets. Reasoning goes to `reasoning_content`. Usage carries `prompt_tokens_details.cached_tokens`
  (live + restored prefix) and `completion_tokens_details.reasoning_tokens`.
- `/api/chat` is unchanged apart from new optional fields; both endpoints share `start_generation` (busy → 409,
  cancel on disconnect).
- Stop strings act on the answer channel with hold-back of possible stop prefixes; the token that completes a stop
  string is not stepped (like a stop token).
- logprobs = log_softmax of the certified head's logits (T = 1, before the penalty).

### Thinking budget
`max_thinking_tokens` (API + `/api/chat` + a UI slider, 0 = no limit): after N tokens inside `<think>` the tokens of
`"</think>\n\n"` are injected. They are not sampled and use no RNG, and they are committed like generated tokens, so
the KV cache is exactly the cache of the visible text. A budget of 0 closes right after `<think>`.

### Gates
1. **Bit-exact restore** (`bench_prefix_cache.py` → logs/bench_prefix_cache.{log,json}; 8,192-token wikitext prompt):

   | step | result |
   |---|---|
   | fresh prefill (271 tok/s) | 30.3 s; export 0.14 s; disk write 0.60 s (585 MiB) |
   | new cache object on the same folder (restart), pinned block zeroed | 1 entry indexed, RAM tier empty |
   | restore from disk | **0.19 s**; **0 of 613,416,960 bytes differ** |
   | lm_head(restored hidden) vs fresh prefill logits | bit-identical |
   | 64 greedy steps after the restore (no prefill) | ids + logits identical to the fresh run |
   | partial hit: 6,000 restored + 13 prefilled vs live reuse | logits + 32 greedy steps identical |
   | RAM-tier restore of 6,000 tokens | 0.045 s |

   The disk read probably came from the Windows file cache (the entry had just been written). A cold NVMe read of
   585 MiB at ~1.5–3 GB/s would take ~0.2–0.4 s, still well under 2 s.
   `test_prefix_cache.py` (CPU only): LCP, superseding, RAM / disk LRU, restart re-index, orphan cleanup,
   fingerprint isolation, byte-exact reads: ALL PASS.
2. **API / budget** (`test_openai_api.py` against the server): `/v1/models`; non-streaming == streaming content
   (greedy); `stop` ends before ", 6" in both modes; top-5 logprobs sorted, greedy token = top-1; same seed → same
   text; budget 48 → exactly 48 reasoning tokens, then an answer, decoder `seq_len` == committed, and the follow-up
   turn is identical with and without prefix reuse; a 1,953-token prompt after `/api/reset` restored 1,952 tokens
   from the cache with an identical answer; device VRAM 3,741 MiB. ALL PASS. `test_server_api.py`, `node
   test_web_ui.mjs`: ALL PASS. `bench_kv_offload.py --phase speed` 512 / 4K: 33.94 / 22.88 tok/s, 3,759 MiB, 0 spill
   (no regression).

### Next
- Save cost scales with the context (an 8K turn writes ~600 MB). If disk wear matters, save only on idle or only
  for system prompts / long documents.

## 4l. Milestone 4 — fused long-context prefill attention (`--prefill-attn flash`, 2026-12-10)

### Profile (one prefill each, CUDA events around `_attend_q8`, pinned decoder)
| prompt | prefill | attention | rest (linears, copies) | attention by key range |
|---|---|---|---|---|
| 8,192 | 30.5 s (269 tok/s) | 20.1 s (**66 %**) | 10.4 s | 0–4K 5.2 s, 4–8K 14.8 s |
| 15,360 | 92.4 s (166 tok/s) | 72.4 s (**78 %**) | 20.0 s | 0–4K 5.3, 4–8K 14.8, 8–12K 25.4, 12–16K 26.9 s |

The fp32 math path runs ~120 small SDPA calls per layer and chunk at 15K (query blocks of 2M fp32 scores per kv head).

### Step 4a (decision: ship)
- Flash attention is not built into this Windows torch (2.10 + cu128). Memory-efficient SDPA works for fp32 / fp16 with
  masks, and cuDNN attention for fp16.
- `_attend_q8_flash`, used for chunks attending to > `Q8_PER_HEAD_FROM` (1,024) keys: per kv head, the Q8 keys /
  values are dequantized to fp16 (stride-0 expanded over the 4 query heads), the Hadamard-rotated queries go to fp16,
  and one `EFFICIENT_ATTENTION` call runs with the causal bool mask. The kernel keeps fp32 softmax / accumulation and
  never materializes scores.
- Chunks with ≤ 1,024 keys keep the fp32 math path, so chat-length prompts are bit-identical to before.
- Experiment at 15,360 tokens (896 positions ≥ 1,024, logits by the FP16 head, KL vs the fp32 path):

  | path | prefill | KL mean / max | top-1 |
  |---|---|---|---|
  | fp32 math (reference) | 91.7 s, 167 tok/s | — | — |
  | memory-efficient fp32 | 58.9 s, 261 tok/s | 7.0e-5 / 2.6e-3 | 99.67 % |
  | **memory-efficient fp16 (`flash`)** | **34.9 s, 440 tok/s** | **7.6e-5 / 1.3e-2** | **100 %** |
  | split3 linears, fp32 attention (noise control) | 135 s | 1.0e-4 / 1.1e-2 | 99.67 % |

  `flash` sits at the recompute noise floor (below the control's mean), meets the decision rule (≥ 280–300 tok/s,
  KL < 1e-3, top-1 ≥ 99.5 %), and needs no custom kernel.

### Gates
1. `bench_prefill_attn.py` (logs/bench_prefill_attn.{log,json}): 1,000-token prompt bit-identical flash vs fp32;
   15,360 tokens: flash 434 tok/s, KL mean 7.61e-5 (by depth 4.8e-5 / 5.9e-5 / 1.1e-4 / 8.5e-5 for 1–4K / 4–8K /
   8–12K / 12–15K), top-1 100 %; split3 control 1.03e-4, 99.67 %.
2. Speed / VRAM (`bench_kv_offload.py --phase speed --offloads pinned`, same session; logs/…_speed_attn_{flash,fp32}.*):

   | prompt | prefill fp32 → **flash** | decode (either) | max dedicated (flash / fp32) | spill |
   |---|---|---|---|---|
   | 4,096 | 374 → **551 tok/s** (10.9 → 7.4 s) | 25.6 tok/s | 3,759 / 3,741 MiB | 0 |
   | 8,192 | 254 → **512 tok/s** (32.2 → 16.0 s) | 16.7–17.0 | 3,745 / 3,759 MiB | 0 |
   | 15,360 | 157 → **418 tok/s** (97.8 → 36.7 s) | 8.7–8.8 | 3,761 / 3,767 MiB | 0 |

   This session's 4K decode was 25.6 tok/s with either path. It was 22.1 in the §4j session; that is run-to-run
   variance, probably thermal.
3. NIAH 5/5 at 14,900 tokens with flash (logs/bench_kv_offload_niah_attn_flash.*).
4. `bench_kv_offload.py --phase parity --prefill-attn fp32`: KV path unchanged (tokens identical, hidden states
   bit-equal, pinned vs none Δ 0). The stored reference predates flash, so the parity phase runs with fp32.
5. `test_server_api.py`, `test_openai_api.py`, `node test_web_ui.mjs`: ALL PASS (device VRAM 3,721 MiB).
- The prefix-cache fingerprint includes `prefill_attn` (the KV bytes beyond 1,024 keys depend on it).

### Next
- 15K prefill is now ~37 s; of that ~20 s is linears / copies and ~16 s attention. A custom split-precision kernel
  is no longer needed for the target. The fp32 path stays as `--prefill-attn fp32`.

## 4m. Milestone 5 — host RAM diet: read-only checkpoint maps (2026-12-10)

### Diagnosis (`bench_ram.py`, base = `5bacabb`, 16K pinned, steady = 512-token prompt + 64 greedy steps)
| stage | RSS | private commit | what it is |
|---|---|---|---|
| `import torch` | 480 MiB | 1,214 MiB | torch / CUDA DLLs |
| + CUDA context, cuBLAS | 894 | 1,763 | |
| + `load_nf4_model` | 3,118 | **9,141** (peak **11,423**) | see below |
| + `build_decoder` (16K pinned) | 4,404 | 10,585 | pinned `kv_host` 1,170 MiB + GPU KV slots |
| steady decode | 4,718 | 10,989 | |

- **safetensors 0.8 maps files copy-on-write** (`PAGE_WRITECOPY`, checked with `VirtualQuery`). Windows charges the
  process commit for the whole view while any tensor of it is alive. `embed_tokens` + `lm_head` kept all of
  `model-embed-head.safetensors` charged: **2,374 MiB**. Each layer shard (759 MiB) was charged in full while it was
  read, which made the 11.4 GiB load peak.
- **WDDM charges every `cudaMalloc` to the process commit** (1 GiB device allocation = +1,026 MiB private, untouched).
  The ~3.5 GiB of GPU weights + KV slots therefore show up as host private commit. This cannot be fixed on the
  host side.
- Other components: INT8 scout 593 MiB (read every token), pinned KV 1,170 MiB at 16K / 2,340 MiB at 32K (must
  stay pinned), and about 0.9 GiB of runtime overhead.

### Change (`run_qwen3_nf4.py`)
- `ReadOnlySafetensors` parses the safetensors header and maps the file with `mmap.ACCESS_READ`. `get_tensor`
  returns zero-copy `torch.frombuffer` views.
- `load_nf4_model` reads every shard through it:
  - `embed_tokens` and the FP16 `lm_head` (TwoStageCPUHead `.weight`, used for the exact re-score) are file-backed
    views with no commit charge;
  - layer tensors go from the map straight to their GPU buffers.
- The views are read-only. Nothing writes them: checked by grep, and a write would be an access violation.
- Values: all 730 model tensors (CPU and GPU, plus INT8 scout, scales, perm, KV centers) are sha256-identical to
  `5bacabb`.

### Rejected: trimming the FP16 head from the working set
`VirtualUnlock` on the mapped head after the INT8 scout is built moves its pages to standby. That saves RSS
−1.07 GiB, but the re-score then costs 3–6 ms per step instead of 0.75 ms, still 3–4 ms after 256 steps:
re-scored rows are spread out (19K distinct rows in 257 calls; the 16K most frequent tokens cover only 71 %). Decode
was −2–3 % at 512 and head time +4–5 ms per step, so it was rejected under the core rule. Re-warming the 16K most
frequent rows did not fix it. Mapping alone costs nothing: no trim = base timings in every 32-step window.

### Results (logs/bench_ram_m5_*.json, logs/m5_server_*.log)
| | RSS before → after | private commit before → after | system commit before → after |
|---|---|---|---|
| in-process, 16K pinned, steady | 4,712 → 4,719 MiB | **10,995 → 8,631 MiB (−2.31 GiB)** | 23.3 → 21.0 GiB |
| in-process, 32K pinned, steady | 5,892 → 5,888 | **12,271 → 9,881 (−2.33 GiB)** | 24.6 → 22.2 |
| load peak (private) | 3,877 → 3,114 | **11,423 → 6,770 (−4.5 GiB)** | |
| idle server, 16K pinned | 4,983 → 4,963 | **11,167 → 8,775 (−2.34 GiB)** | 23.4 → 21.0 |
| idle server, 32K pinned | 6,140 → 6,136 | **12,410 → 10,036 (−2.32 GiB)** | 24.6 → 22.3 |

- RSS is unchanged. The FP16 head is resident because the INT8 scout reads every row at load and the re-score
  needs it (see the rejected trim above). Its pages are now clean file-backed pages: under pressure Windows can
  drop them without writing the pagefile, and private pages are what get paged out.
- 32K initialization, system paging sampled with `Get-Counter '\Memory\Pages Output/sec'` across each run:
  - diet: 61 and 0 pagefile pages written, minimum available 1.88–1.92 GB;
  - base: 1,945 and 0 pages, minimum available 1.85–1.90 GB;
  - one earlier diet run saw a 95K-page burst during the same session in which base wrote 6.1K pages. Repeats
    were clean, so it was a system event.
  - The machine has ~5.5 GiB available before the model starts (browser, IDE). The first run after an idle period
    can still load slowly (40 s) on either build: cold file cache / standby repurposing.

### Gates
1. Exactness: 730 tensors bit-identical; greedy 3 × 300 (chat prompts, pinned 16K): tokens identical, max |Δlogit|
   0.0 vs `5bacabb`. `bench_kv_offload.py --phase parity --prefill-attn fp32`: identical to the §4l run (tokens
   identical, hidden states bit-equal, pinned vs none Δ 0; 0.246 / 0.256 vs the pre-§4i reference as in §4j).
2. Speed, `bench_kv_offload.py --phase speed --offloads pinned`, interleaved diet / base:

   | context | diet | base | max dedicated | spill |
   |---|---|---|---|---|
   | 512 | 34.34, 34.01 tok/s | 34.10, 34.12 | 3,759 MiB | 0 |
   | 4,096 | 22.68, 23.32, 23.09, 22.81 | 24.08, 23.34, 23.16, 22.76 | 3,759 MiB | 0 |

   Head time is identical (22.7 / 28.6–29.0 ms). Load is no slower (8.2 vs 8.4–8.7 s warm).
3. `test_cpu_lm_head.py`, `test_server_api.py` and `test_openai_api.py`: ALL PASS (device VRAM 3,721 MiB).
   `node test_web_ui.mjs`: ALL PASS on the first run. It has a **pre-existing race**: "text streams in while the
   cursor is shown" fails whenever the 10-token turn-1 answer finishes before the poll sees it mid-stream. It fails
   1 of 3 runs on the `5bacabb` server too, identically. The test is unchanged.

### Next
- The remaining reducible RSS is the FP16 head (1.19 GiB), and only at a speed cost. Alternatives: an INT8 scout
  cached in a derived file (so the FP16 rows are never all read at load), or an OS prefetch of the re-score rows
  (`PrefetchVirtualMemory`) right after the scout. Both need the speed gate.

## 4n. Milestone 6 — VRAM-budgeted resident KV pool + 3-slot ring + live attention grid (2026-12-10)

### Design (`run_qwen3_nf4.py` `NF4Decoder`, `cuda_kv_offload.cpp`, `cuda_decode_attn.cu`)
1. **Pool from a VRAM budget** (`--vram-budget-mib`, default 3,835 = ~95 MiB below the ~3,930 MiB spill point).
   - Formula: pool = budget − (`torch.cuda.memory_allocated()` at decoder build + `POOL_OVERHEAD_MIB` 270).
   - The overhead is calibrated on the old 2-slot pool: 3,767 MiB peak − 3,436 allocated − 65 = 266.
   - The pool is at least `ring` × max_ctx records and at most 36 × max_ctx. At 16K: **129 MiB** (was 65).
   - Prefill and eager decode still use its first 2 max_ctx slots.
2. **Ring of `--kv-ring` slots** (default 3) for the rotating layers.
   - Rotating layer L uses slot `R + (L − R) mod ring`.
   - Its in-graph copy waits on `ev_free[L − ring]` and is issued `ring − 1` layers ahead, so the copy stream can
     run 2 layers ahead (was 1).
   - The ring is fixed at build time, and the build checks that `ring` full-context slots fit: the graph's wait
     structure is captured once, so a plan may not use a shallower ring.
   - Plans: R = regions − ring, or all 36 layers resident when the pool holds them.
   - Resident layers at 512 / 2K / 4K / 8K / 16K fills: **36 / 28 / 12 / 4 / 0**, was 34 / 14 / 6 / 2 / 0 (at the
     bench's n + 64 fills: 36 / 22 / 11 / 4 / 1, was 30 / 10 / 5 / 1 / 0).
3. **Live attention grid** (`--attn-grid live`, `full` = A/B).
   - The graph keeps its template (`keep_graph=True`, also for `--kv-offload none`) and finds the 36 nodes of the
     q8 split kernel by its host stub (`decode_attn_q8_split_fn`, `graph_kernel_nodes`; nodes cuBLAS launches
     through the driver API are skipped).
   - Before a replay, `_set_attn_grid` sets their `gridDim.x` to the plan capacity / 64 (512-token steps, so it
     changes at most once per 512 tokens; `cudaGraphExecKernelNodeSetParams`).
   - The kernel indexes its partials by the `num_splits` argument, never `gridDim.x`. Same kernel, same arguments:
     bit-identical.
   - 36-layer attention at 512 tokens: 1.50 → 1.19 ms with a 16K cache, 1.81 → 1.19 ms with 32K. No change from
     4K up (the grid is ≈ the cache there).

### Rejected: attention "v2" (persistent blocks, q rotated once per block, char4 V loads)
- Implemented as a separate kernel running the unchanged v1 piece body inside a loop over pieces `s = x, x + G, …`.
- Bit-identical to v1: 2,448 outputs compared, 0 differences (cache 16K and 32K, lengths 1–32,768 incl. piece
  boundaries, G 1–4,096, both P.V variants, direct and pointer-table entries).
- Speed:
  - **Slower from 2K up**: 36 layers at 4K 5.61 → 6.20 ms (G 80), at 16K 21.0 → 22.6 ms.
  - Faster only at ≤ 512 tokens (1.09 → 0.87 ms).
  - It used 128 registers vs v1's 96. Capping it at 96 (`__launch_bounds__(128, 5)`, no spills) made it slower
    still (4K 7.2 ms): nvcc schedules the piece body worse inside a runtime loop.
  - The char4 P.V variant (one warp per head, 4 dims per lane) was slower in every case.
- Removed. The live grid above gets the short-context saving with the v1 kernel.

### Ring depth (4K / 8K / 2K greedy, same session)
| ring | 2K | 4K | 8K |
|---|---|---|---|
| 2 (one more resident layer) | 31.76 | 26.40 | 17.88 |
| **3 (default)** | 31.61, 31.36 | 26.73, 26.89 | 17.82, 17.75 |
| 4 (`--vram-budget-mib 3837`) | 31.56 | 26.78 | 17.57 |

Within ~1 %: the win is residency. Ring 3 is best at 4K and leaves the copy stream slack against jitter.

### Gates
1. **Bit-exact vs Milestone 5 (`5f1e898`)**:
   - greedy 3 × 300 chat: tokens identical, max |Δlogit| 0.0;
   - seeded server sampler t0.6 and t0.7 × 3 prompts × 200 steps (146 overlap misses replayed): tokens identical,
     logits 0.0;
   - 4K / 8K / 15,360-token wikitext prefill + 64 greedy steps: tokens, logits and hidden states identical (0.0);
   - `bench_kv_offload.py --phase parity --prefill-attn fp32` unchanged (pinned vs none Δ 0 across the re-plan);
   - `test_kv_q8.py` ALL PASS; `bench_overlap.py` ALL PASS (ids + logits identical to `--no-overlap`).
2. **Speed / VRAM** (`bench_kv_offload.py --phase speed --offloads pinned`, overlap on; M5 then M6 back to back;
   resident layers at the bench fill):

   | tokens | resident M5 → M6 | greedy M5 → M6 (tok/s) | T 0.6 M5 → M6 (tok/s) | max dedicated M5 → M6 | spill |
   |---|---|---|---|---|---|
   | 512 | 30 → 36 | 34.22 → **34.47** | 32.23 → **32.81** | 3,759 → 3,823 MiB | 0 |
   | 2,048 | 10 → 22 | 31.14 → **31.83** | 24.64 → **25.00** | 3,759 → 3,823 | 0 |
   | 4,096 | 5 → 11 | 25.36 → **26.56** (+4.7 %) | 22.10 → **23.07** (+4.4 %) | 3,763 → 3,829 | 0 |
   | 8,192 | 1 → 4 | 16.80 → **17.77** (+5.8 %) | 15.51 → **16.31** (+5.2 %) | 3,763 → 3,833 | 0 |
   | 15,360 | 0 → 1 | 8.67 → **8.94** | 7.46 → **7.67** | 3,757 → 3,831 | 0 |

   - Peak 3,833 MiB, within the 3,835 budget.
   - `--kv-offload none` (2,560 slots), 4 interleaved runs: 512 35.15 → 35.25, 2K 33.15 → 33.18 (the grid at 2,560
     is already small), VRAM unchanged at 3,865 MiB.
   - Absolute numbers vary between sessions (this session's 4K M5 is 25.4; §4j measured 22.1), so only same-session
     pairs are compared.
3. NIAH 5/5 at 14,900 tokens. `test_cpu_lm_head.py`, `test_server_api.py`, `node test_web_ui.mjs` and
   `test_openai_api.py`: ALL PASS.
   - `test_openai_api.py`'s "device VRAM < 3,820 MiB" check (written for the 65 MiB pool) failed at 3,821 MiB
     after the other suites had grown the allocator cache. It is now < 3,850 MiB (this milestone's gate); a fresh
     server shows 3,751 MiB.

### Next
- 8K–16K decode is still PCIe-bound: 4 / 1 resident layers at 8K / 16K. More VRAM headroom (or fewer bytes per
  token: multi-token verification, §4h Next / Milestone 7) is the remaining lever.

## 4o. Milestone 7 prep — multi-token verify feasibility (#6 prompt-lookup speculation; read-only, 2026-12-10)
A microbenchmark on `1cab904` (scratch script, no engine edits): the existing kernels and the eager
`_prefill_static(start=ctx)` path used as an M-token verify on the pinned 16K decoder.

1. **Linears are row-exact.** For every layer-0 and layer-35 linear (qkv, o, gate_up SwiGLU, down), 3 inputs each:
   - `nf4_hadamard_linear` at M = 2..8 (`launch_t<4,*>` for M ≤ 4, `launch_t<8,*>` for M 5..8) vs the M = 1 GEMV on
     each row gives **0 differing elements of 5.6 M, max |d| 0**.
   - Both kernels accumulate `fma(scale, dot32(tile), acc)` per 1,024-column tile, then reduce across the warp.
   - A batched verify can therefore reproduce decode's linears bit for bit.
2. **The tiled kernels are slow** (36-layer linears, CUDA events):

   | M | ms | ms/token |
   |---|---|---|
   | 1 (GEMV) | 20.7 | 20.7 |
   | 2 | 44.0 | 22.0 |
   | 4 | 46.6 | 11.7 |
   | 6 | 83.4 | 13.9 |
   | 8 | 87.7 | 11.0 |

   - `launch_t<T>` pads M up to T = 4 / 8 and is compute- / latency-bound, not weight-bandwidth-bound.
   - A verify of 4 (8) tokens must accept ≥ 2.3 (4.2) tokens just to tie on linears.
   - M7 needs a multi-row GEMV: the GEMV's weight stream with M accumulators in the same per-row order, so it stays
     row-exact, at ≈ 1× the M = 1 weight-read time.
3. **Full 36-layer verify via the eager prefill path** (per call):
   - "graph M=1" = one decode graph replay without the head.
   - "GPU" = profiler kernel + memcpy time.
   - "wall" includes Python launch overhead.

   | ctx | graph M=1 | M=1 wall / GPU | M=2 | M=4 | M=8 wall / GPU (ms/token) |
   |---|---|---|---|---|---|
   | 512 | 28.1 | 99.8 / 31.8 + 3.7 | 115 / 54.7 | 110 / 55.7 | 115 / 99.2 (14.3 / 12.4) |
   | 4,096 | 39.8 | 438 / 142 + 28 | 429 / 166 | 436 / 167 | 424 / 206 (53.0 / 25.7) |
   | 15,360 | 106.0 | 505 / 436 + 104 | 532 / 461 | 534 / 463 | 560 / 503 (70.0 / 62.9) |

   - The prefill attention dequantizes the cache per call, 3–4× the decode kernel's cost from 4K up, so long-context
     verify needs an M-query version of the Q8 split decode-attention kernel (K/V read once for M queries).
   - It also needs a graph capture: eager wall time is 2–3× GPU time at ≤ 4K.
4. **Path exactness** (the reason a verify must reuse decode's kernels):
   - Verify rows vs the graph decode steps: hidden **0/63 bit-identical** (max |d| 0.03–0.63, from attention / RoPE /
     norm on the prefill path, already at M = 1);
   - logits KL ≤ 5.9e-5, top-1 63/63.
   - Bit-exact speculation needs a verify graph that runs the decode attention kernel per query row.
5. Max dedicated during the run 3,927 MiB (eager 15K verify + profiler / CUPTI buffers; torch reserved peak 3,780).
   Spill was not measured: this is a microbenchmark path, not the serving engine.

### Verdict / M7 plan
Feasible, but not with the existing kernels:
- (a) a row-exact multi-row NF4 GEMV (M ≤ 8);
- (b) an M-query Q8 split-attention kernel that reproduces the M = 1 kernel per row;
- (c) a captured verify graph per M bucket on the pinned pool, whose PCIe copies are shared by all M tokens.

Expected long-context win: 8K–16K decode is PCIe-bound (~106 ms/step at 15K), so a verify of M tokens costs ≈ one
step. Short-context win depends on (a).

## 4p. Overnight go/no-go experiments on v1.0 (2026-12-10, untracked `experiments/v1_next/`)
One master runner (`experiments/v1_next/run_overnight.py`, ~126 min total, every engine run ≤ 3,857 MiB peak, 0
spill; report `experiments/v1_next/OVERNIGHT_REPORT.md`). No tracked file was changed by the run. The folder is
deliberately not committed.

### Exp 1 — prompt-lookup acceptance (simulation on real v1.0 outputs) → **M7 GO, with new kernels only**
- Workloads, 5 prompts each, 256 new tokens, greedy and seeded T 0.6:
  - code edit (~1.2K-token Python files from this repo, small refactors);
  - RAG (4K–12K-token slices of this handoff + a question);
  - JSON extraction (1.2K-token README slices);
  - open chat (control).
- Drafts: the most recent earlier occurrence of the last n tokens (n = 2 / 3 / 4) in prompt + output proposes K = 3
  or 7 tokens (verify window M = 4 / 8). Acceptance = the longest prefix matching the real output.
- Cost model: M7 kernels = graph M = 1 time × (1 + 0.05 (M − 1)) + 24 ms CPU head (not overlapped). "Today" uses
  the §4o eager verify times.
- Gated policy: speculate only when a draft fires.

| Workload (greedy) | Best | Draft fires | Accepted per verify | M7 kernels @ 512 / 4K / 15K | Today's kernels |
|---|---|---|---|---|---|
| code edit | n4 K7 | 31.8 % | 5.66 | +105 / +108 / +142 % | +37 / +6 / +28 % |
| RAG | n4 K7 | 17.4 % | 3.33 | +32 / +33 / +45 % | +1 / −16 / −4 % |
| JSON | n3 K7 | 35.9 % | 2.56 | +34 / +36 / +62 % | −12 / −32 / −18 % |
| chat | n4 K7 | 2.1 % | 2.12 | +2 / +2 / +3 % | −2 / −6 / −3 % |

- T 0.6 is close: code +100–134 %, RAG +25–40 %, JSON +23–49 %.
- **K = 7 (M = 8) wins on every workload.** Break-even accepted tokens per verify under the M7 model: 0.94 / 0.86 /
  0.30 (M4) and 1.14 / 1.07 / 0.49 (M8) at 512 / 4K / 15K.

### Exp 2 — sub-4-bit weights, all 36 layers, layer-streamed KL vs FP16 → **closed, NO-GO**
Each variant was re-quantized from BF16 with GPTQ (shared Hessians from 128 × 512 calibration tokens). It was scored
on the 32 × 512 held-out split with `blame_nf4_layers.score_variants`. GO rule: KL ≤ Stage 4 + max(0.002, method gap)
and top-1 ≥ Stage 4 − 0.3 pt.

| Variant | bpw | VRAM Δ | KL | top-1 | Verdict |
|---|---|---|---|---|---|
| Stage 4 (checkpoint, reproduced) | 4.125 | — | 0.0350 | 94.75 % | ref |
| NF4 re-quantized by this script (method control) | 4.125 | — | 0.0355 | — | gap +0.0005 |
| Stage 4 + 8-bit double-quantized scales (lin / log) | 4.064 | −51 MiB | 0.0355 / 0.0356 | 94.77 % | GO (not worth a format change) |
| NF3 / Lloyd-Max 3-bit LUT | 3.125 | −828 MiB | 0.120 / 0.120 | 89.7 % | NO-GO |
| 2D / 4D k-means VQ | 3.125 | −828 MiB | 0.099 / 0.097 | 90.4 % (4D) | NO-GO |
| mixed 3/4-bit (blame-ranked units) | 3.739 / 3.497 | −320 / −520 MiB | 0.062 / 0.081 | 92.7 / 91.5 % | NO-GO |

Every 3-bit option at least doubles KL. Sub-4-bit weights join the sub-8-bit KV cache (§4g) as closed.

### Exp 3 — v1.0 stress
- **5 facts in a ~14.2K-token document** (at 0 / 25 / 50 / 75 / 100 % depth, greedy, thinking off):
  all 5 recalled in 4 / 5 trials, insertion order 4 / 5, a 3-hop chain 0 / 5 (one trial named the right person but
  no code). Multi-hop reasoning over long context is weak without thinking.
- **Flash vs fp32 prefill**, median of 3:

  | Tokens | fp32 → flash tok/s | KL (positions ≥ 1,024) | top-1 |
  |---|---|---|---|
  | 1,024 | 514 → 536 | 0 (bit-identical) | 100 % |
  | 1,536 | 509 → 566 | 5.9e-5 | 99.61 % |
  | 2,048 | 479 → 566 | 6.9e-5 | 99.51 % |

- **Prefix-cache restore**, 3 runs each:

  | Tokens | Fresh prefill | Warm restore | Cold restore (`FILE_FLAG_NO_BUFFERING`) |
  |---|---|---|---|
  | 8K (585 MiB) | 16.3 s | 0.14 s | 0.23–0.30 s |
  | 15K (1,097 MiB) | 35.9 s | 0.27–0.30 s | 0.46–0.60 s |

  Restored bytes, logits and 8 greedy steps all matched exactly.

### Exp 4 — HumanEval on the v1.0 engine
- All 164 problems: **85.37 %** (140 / 164). All 164 completions are byte-identical to the 2026-12-08 suite run, so
  the post-suite engine changes kept greedy code generation exact. 30.0 tok/s, 3,829 MiB peak, 0 spill.
- FP16 reference (Stage 4 draft + layer-streamed FP16 verify) measured 76 s/problem, which projects to 3.5 h for
  all 164. It therefore ran the stratified 32-problem slice (0, 5, …, 155):
  - FP16 25 / 32 vs v1.0 29 / 32;
  - both pass 24, both fail 2, v1.0-only 5, FP16-only 1;
  - McNemar p = 0.22, not significant.
- The FP16 run's 186 MiB shared-memory growth is the drafter's pinned 2,560-slot KV cache (183 MiB), not spill.

## 4q. v1.1 — native OpenAI tool calling (2026-12-10)
### Design (`server_littlebit.py`)
- **Request:** `tools` + `tool_choice` on `/v1/chat/completions`.
  - Messages may carry assistant `tool_calls` (arguments as a JSON string or an object) and `role: "tool"` results
    (`tool_call_id`, `name`, `content`).
  - `ChatRequest` / `Message` gained `tools`, `tool_force`, `tool_calls`, `tool_call_id`, `name` and
    `reasoning_content`. The last message may now be a tool result.
- **Prompt:** `apply_chat_template(..., tools=...)` renders the schemas into the system turn (Qwen3 template).
  - They are therefore part of the token ids that the live-prefix reuse and the persistent prefix cache match.
  - A changed schema diverges at its first differing token, so stale KV is never reused.
  - The template drops turn 1's empty `<think>` block when it renders the assistant tool-call message in turn 2, so
    turn 2 reuses everything up to `<|im_start|>assistant\n` (235 of 239 tokens in the test).
- **tool_choice:**
  - `auto` is the default when tools are given.
  - `none` leaves the tools out of the prompt and parses nothing.
  - `required` and `{function: {name}}` inject `<tool_call>\n` (plus `{"name": "<fn>", "arguments":` for a named
    function) through the thinking-budget injection path: not sampled, no RNG use, committed like generated tokens.
  - Without thinking, the injection happens at the first answer token. With thinking, it happens after `</think>`
    (after the budget's injected `</think>\n\n` too).
  - The named prefix stops before the space, so the model's own BPE merge ` {"` follows.
- **Output:** `ToolCallParser` splits the answer text into content and `<tool_call>` blocks. Each block's JSON
  becomes an OpenAI call (`call_<24 hex>`, `type: function`, `arguments` as a JSON string).
  - Whitespace before a call and a tail that may begin `<tool_call>` are held back, so partial tags never reach
    `delta.content`.
  - Malformed JSON is returned as content, tags included.
  - A block cut off by `max_tokens` is parsed if its JSON is complete.
  - Streaming sends each call whole in one `delta.tool_calls` chunk with its `index`.
  - `finish_reason` is `tool_calls` when at least one call parsed and generation stopped on `<|im_end|>`.
  - `/api/chat` (web UI) is unchanged.

### Gates (server default flags, fresh start)
- `test_openai_api.py` ALL PASS, including the new [10a]–[10c]:
  - a greedy `get_weather` call, non-streaming and streamed identically;
  - 2-turn agent loop: 235 / 239 tokens reused, answer from the tool result, identical after `/api/reset`;
  - a renamed tool reused 64 / 239 tokens and called the new name;
  - a forced `read_file` call;
  - `tool_choice: none` + `max_thinking_tokens` 32: no call, 32 reasoning tokens.
- Ad hoc: `required` with thinking on (budgets 24 and 0) and with thinking off: all `tool_calls`.
- `test_server_api.py`, `node test_web_ui.mjs` and `test_cpu_lm_head.py`: ALL PASS.
- Device peak 3,829 MiB (nvidia-smi, 1 s polling across all suites), WDDM shared usage flat at the post-load
  baseline: **0 spill**.

## 4r. Milestone 7 Phase A — bit-exact batched verify engine (2026-12-10)
The three §4o kernels plus a captured verify graph and a batched certified CPU head. Every verified row is
bit-identical to sequential M = 1 decode: hidden state, logits and argmax.

### Design
- **Multi-row NF4 GEMV** (`cuda_nf4_hadamard.cu` `nf4_rotate_rows_kernel` + `nf4_gemv_multi_kernel`; used by
  `nf4_hadamard_linear` for every 2 ≤ M ≤ 8 call, including small prefill chunks).
  - Row-exact: each output keeps the M = 1 GEMV's per-lane 32-code `fmaf` chain, its per-tile `fmaf(scale, part,
    acc)` order and its xor reduction.
  - Each weight is read from DRAM once for all rows.
  - 512-thread persistent blocks: the block's rotated x rows live in dynamic shared memory (copied once, no further
    barriers) and the weights are software-pipelined one tile ahead.
  - "Token teams": when M · K · 4 B does not fit, S blocks on different SMs split the rows and walk the same weight
    rows, so the weights come from L2 for all but the first.
  - `set_multi(False)` restores the tiled kernel (A/B).
- **Multi-query Q8 attention** (`cuda_decode_attn.cu` `decode_attn_split_mq_kernel` / `decode_attn_merge_mq_kernel`,
  `decode_attention_q8_mq`).
  - Queries at pos .. pos + M − 1 read each 64-key KV tile once; query m sees its own live keys.
  - Warp w owns M query rows in registers and scores 8 keys per batch with a transposed butterfly (offsets 16, 8, 4
    halve the key set, then 2 and 1). Each key's sum pairs lanes in the M = 1 order, so scores are bit-identical.
  - Max / exp / P·V and the merge repeat the M = 1 arithmetic per query.
  - Workspace address and partial stride are read from the device (`vws`), so the graph can place them per plan.
- **Batched CPU head** (`cpu_lm_head.cpp` `int8_gemv_batch` / `rows_avx512_batch`,
  `TwoStageCPUHead.forward_batch`).
  - The INT8 scout streams once for M ≤ 8 rows: blocks of 8 rows, D tiles of 256 so the hidden tiles stay in L1,
    and each widened weight chunk feeds 4 queries (`batch_tile_1x4`).
  - The per-(row, query) accumulators keep the M = 1 two-accumulator order, parked exactly in L1 between tiles.
  - The 1 × 4 tile is written out by hand: MSVC does not unroll template loops, and without `/arch:AVX512` it
    allocates only zmm0–15. The first 2 × 4 version spilled to the stack (45 → 33 ms at M = 8).
  - Per-row post-processing (keys, fp16 scatter, local top-k) uses the M = 1 code on the same thread shares, so
    `idx` and every certification step match. Certification is the shared `_rescore` (now also used by `forward`).
  - `logits=False` (greedy only) returns the certified argmax ids: no fp16 scatter, no softmax sums, no H2D.
- **Verify graph** (`NF4Decoder._capture_verify` / `verify` / `commit` / `prefetch_after_verify` / `rewind`;
  `build_decoder(verify_m=(4,))`).
  - One graph per M, captured at build while the cache is empty.
  - The body is the decode body for M rows: per-row exact RMSNorm (`_rownorm`). torch picks its reduce
    configuration by shape, so a `[1, M, 4096]` mean is not row-exact; each row's fp32 mean runs in the M = 1 shape
    and the elementwise ops run batched. Then multi-row linears, `kv_store_q8` of M tokens, and multi-query attention.
  - Pinned: the rotating layers use a 2-slot ring. The multi-query workspace goes in the region the 3-slot M = 1
    ring leaves free (M · S · 260 B ≤ one S-slot region for M ≤ 8), or after the resident layers when all are resident.
  - `_prefetch(n, plan)` generalizes `_prefetch_next`. A queued prefetch serves any launch at p ≤ n under a plan of
    capacity ≥ the need, and the resident check is `_res_valid >= n`. Later slots are rewritten before any read.
    M = 1 flows are unchanged.
  - `verify()` leaves `seq_len`; `commit(n)` keeps n tokens and sets `self.out` to row n − 1.
  - `prefetch_after_verify()` queues the next launch's first copies (slots 0 .. p + M − 1, plan for p + 2M) while
    the CPU head runs.

### Microbenchmarks (RTX 3050 Ti, i5-11400H)
| | M = 1 | M = 2 | M = 4 | M = 8 | target |
|---|---|---|---|---|---|
| NF4 GEMM, 36 layers × 4 linears (`test_nf4_multi.py`) | 21.9 ms | 24.6 | **27.9** | 49.6 | ≤ 28 (M 4 / 8) |
| (old tiled kernel) | | | 46.6 | 87.7 | |
| Q8 attention, 36 calls, 512 / 4K / 16K keys (`test_decode_attn_mq.py`) | 1.2 / 7.0 / 22.3 | | 1.5 / 8.7 / 27.8 | 3.3 / 16.4 / 54.5 | |
| CPU head, greedy, certified (`forward_batch`) | 18.6–19.3 | 21–25 | **25.3–27.6** | 44–51 | ≤ 28 |
| (M × `forward`) | | 36–40 | 74–76 | 147–154 | |

- M = 8 misses both 28 ms targets:
  - GEMM: the shared-memory pipe (LUT + x loads per FMA) bounds it.
  - Head: compute-bound, 8 FMAs per widened chunk on one 512-bit FMA port.
  - Five GEMV layouts and three head layouts were tried (all bit-exact). M = 4 meets both and is the operating point.
- Exactness: `test_nf4_multi.py` 0 differing elements for every shape and M = 2..8 (multi and tiled vs per-row
  M = 1). `test_decode_attn_mq.py` 0 of 1,863,680 outputs differ per cache size (16K, 32K), 13 positions × mq 2..8.
  `test_cpu_lm_head.py` [batch]: `forward_batch` == M × `forward` for mass (T 1), greedy, top-20, mass T 0.6 with
  the 0.01 guard (escalations to the full head) and forced full head. Tokens-only path == argmax: ALL PASS.

### Gates (`bench_verify.py` → logs/bench_verify.json, logs/bench_verify_m4.json; pinned, 16K, PROJECT_HANDOFF prompt)
- **Exactness:** 8 tokens (5 greedy, then 3 random) via 8 × `step()` vs one `verify(M)` after a rewind, M = 4 and 8,
  at 512 / 4,096 / 15,000 context: hidden rows, logits rows and argmax are **bit-identical** (max |diff| 0, KL 0,
  0 mismatches). The tokens-only greedy path agrees.
- **Latency** (GPU = one replay, first copies already queued; CPU head = greedy `forward_batch`; Exp 1 model =
  decode × (1 + 0.05 (M − 1)) + 24 ms):

| ctx | M | GPU ms | × M = 1 | CPU head ms | total ms | Exp 1 model ms | ms / token if all accepted |
|---|---|---|---|---|---|---|---|
| 512 | 1 | 24.8 | 1.00 | 19.1 | 44.0 | — | 44.0 (29 with the §4j overlap) |
| 512 | 4 | 36.0 | 1.45 | 27.4 | 63.4 | 52.6 | **15.8** |
| 512 | 8 | 61.5 | 2.52 | 43.7 | 105.2 | 57.0 | 13.2 |
| 4K | 1 | 30.9 | 1.00 | 19.1 | 50.0 | — | 50.0 |
| 4K | 4 | 43.2 | 1.40 | 28.6 | 71.8 | 59.5 | **17.9** |
| 4K | 8 | 75.0 | 2.24 | 45.4 | 120.4 | 69.2 | 15.1 |
| 15K | 1 | 95.3 | 1.00 | 18.6 | 113.9 | — | 113.9 |
| 15K | 4 | 97.9 | 1.03 | 30.8 | 128.7 | 133.6 | **32.2** |
| 15K | 8 | 132.3 | 1.08 | 50.1 | 182.4 | 189.7 | 22.8 |

  (M = 8 rows from the first run, which captured both graphs; its M = 1 / 4 rows agree within run noise.)
- **Cost model:**
  - At 15K the model holds or is pessimistic: verify ≈ one PCIe-bound step.
  - At ≤ 4K it is optimistic. M = 4 costs +40–45 % GPU (model +15 %) and 27–29 ms of CPU head (model 24): measured
    totals are +20 % over the model.
  - M = 8 is 1.85× the model at 512. With M = 4, a verify still beats sequential decode once ≥ 2.2 tokens per
    verify are kept at 512 (≥ 1.4 at 4K, ≥ 1.2 at 15K).
- **VRAM:**
  - Each verify graph costs ~20 (M 4) / 24 (M 8) MiB of driver memory that torch does not track (≈ 2,900 nodes).
    Torch's own allocation grows by only ~2 MiB.
  - Engine config (M = 4 graph only): peak **3,841 MiB** (nvidia-smi), WDDM shared usage flat at the post-build
    baseline (**0 spill**).
  - Both graphs (M 4 + 8) peaked at 3,865 MiB, over the 3,860 cap, so the engine captures M = 4 only. The pool
    budget is unchanged.
- **Regressions:**
  - `bench_kv_offload.py --phase parity --prefill-attn fp32`: tokens + prompt hidden exact vs the reference, pinned
    vs none Δ 0 across the re-plan.
  - `bench_overlap.py` ALL PASS: greedy 33.4 / 32.0 / 32.0 tok/s, overlap on.
  - `test_kv_q8.py`, `test_cpu_lm_head.py` ALL PASS.

### Next
- ~~Phase B~~ — done (§4s).
- Fewer verify-graph nodes: a fused row-exact RMSNorm would cut ~1,400 nodes and part of the 20 MiB.

## 4s. Milestone 7 Phase B — prompt-lookup speculative decoding (2026-12-11)
Drafts come from the conversation itself: when the latest 4-, 3- or 2-gram of prompt + output occurred earlier, the 3
tokens that followed it are verified in one M = 4 replay of the §4r verify graph plus one batched certified head
call. Every emitted token and every seeded sample is bit-identical to plain decode. Default ON (`--speculative`);
`--no-speculative` (CLI, server) and per-request `"speculative": false` are the A/B.

### Design (`run_qwen3_nf4.py` `PromptLookupDrafter` / `Speculator`; `server_littlebit.py` `Engine.chat`)
- **Drafter:** one dict per n-gram order (4, 3, 2) from n-gram → index of the token after its latest occurrence,
  updated in O(1) per appended token. `draft()` tries n = 4, then 3, then 2 and returns up to K = 3 tokens
  (`SPEC_K`; M = 4 is the only verify graph captured, §4r). Short drafts are padded with their last token.
- **Lazy commit (`Speculator.feed`):** the caller keeps its own loop and calls `feed(t)` where it called
  `decoder.step(t)`. With a verify pending, a picked token equal to the next drafted token is already in the cache
  and costs nothing. A mismatch commits the verified prefix (`decoder.commit(i + 1)`) and processes `t` with a new
  verify or a plain overlapped step. `finish()` commits before the turn ends, so `seq_len` is exactly the fed tokens.
- **Exactness:**
  - Verified rows (hidden, logits, certified argmax) are bit-identical to sequential decode (§4r).
  - The caller samples them in order with its own RNG, so seeded sampling draws the same numbers. No rejection
    sampling is needed: the target distribution is evaluated exactly at every position.
  - Under a repetition penalty, row i is certified with the penalty set plus `draft[:i]`
    (`forward_batch(extra_seen=...)`), i.e. what sequential decode would hold there.
  - The tokens-only path (certified ids, no logits rows) is used only for temperature 0 with no penalty.
    Elsewhere the caller samples the logits rows: GPU torch applies the penalty divide via a reciprocal, so a CPU
    penalized argmax could differ.
- **Head / GPU overlap:** the §4j split hook skips its speculative M = 1 launch when the early guess would start a
  worthwhile draft (`guess_filter`), so the next feed verifies instead.
- **Cost gate** (scheduling only; outputs never change):
  - EMA (0.3) wall times of plain steps, verifies and the cold step right after a verify (no overlapped launch to
    reuse, so its extra time is charged to the verify), plus accepted tokens per verify for each n-gram order.
  - Verify when `(1 + E[accepted_n]) × t_step > t_verify + (t_cold − t_step)`. Nothing is drafted before a plain step
    was timed; before the first verify `t_verify = 1.5 × t_step`. Priors are 2.0 / 1.5 / 0.4 accepted for n = 4 / 3 / 2.
  - A gated order is probed every 16 skipped drafts; the interval doubles (up to 256) after each probe that does
    not pay and resets when one does.
  - **All estimates reset per generation** (`start()`). In the first full run they persisted across requests: after
    JSON / chat turns n = 4 was backed off, and the next seeded code-edit turn verified once in 256 tokens
    (−1.4 / −2.2 % instead of +96 %).
- **Server:** speculation runs for `/api/chat` and `/v1/chat/completions` (streaming, non-streaming, tool calls,
  thinking-budget injections, which feed with drafting off) except with `logprobs` (needs every step's logits). The
  `done` event carries `speculative` stats and the `[chat]` log line a summary.

### Gates (`bench_spec.py`; logs/bench_spec.json, logs/bench_spec_gate2.json, logs/bench_spec_15k.json)
Each case: one prefill, then plain → speculative → plain with the same prefill logits and seed. Plain = the v1.1
engine path. The plain rate is the mean of the two plain runs. Rates include the server sampler and Python loop,
so they sit below the pure-decode table (§4n).
- **Exactness:** ids identical in every case below (greedy 3 × 300, the 12 workload cases, 6 seeded server-sampler
  cases, NIAH). CLI `generate()` A/B identical on 6 runs (top-p without top-k at r 1.18, greedy, T 0.6 / r 1.05).
  Server: plain vs speculative vs speculative-streamed text identical (greedy and T 0.7 seed 5).
- **Greedy workloads, 256 new tokens** (RAG@512 / RAG@4K / JSON@512 end at 88 / 107 / 166 tokens):

| Workload | Prompt | v1.1 tok/s | M7 tok/s | Speedup | Draft fire | Accepted / verify |
|---|---|---|---|---|---|---|
| Code edit | 460 | 25.86 | **45.79** | +77.1 % | 22.0 % | 2.86 |
| Code edit | 4,024 | 20.43 | **38.77** | +89.8 % | 22.4 % | 2.82 |
| Code edit | 14,960 | 8.58 | **22.51** | +162.3 % | 23.1 % | 2.81 |
| RAG | 284 | 24.87 | 28.64 | +15.1 % | 13.6 % | 2.08 |
| RAG | 4,012 | 20.31 | 22.42 | +10.4 % | 10.3 % | 2.00 |
| RAG | 14,903 | 8.86 | 12.59 | +42.0 % | 14.1 % | 2.28 |
| JSON | 404 | 24.05 | 23.40 | −2.7 % | 2.4 % | 0.50 |
| JSON | 4,009 | 19.55 | 19.34 | −1.1 % | 2.4 % | 1.00 |
| JSON | 14,900 | 8.26 | 9.10 | +10.2 % | 9.0 % | 1.30 |
| Chat | 402 | 26.88 | 26.83 | −0.2 % | 0.8 % | 1.50 |
| Chat | 4,001 | 21.52 | 21.34 | −0.8 % | 0.4 % | 0.00 |
| Chat | 14,917 | 9.13 | 9.07 | −0.6 % | 0.4 % | 0.00 |

- **3 × 300 greedy** (bench_overlap prompts): chat −0.3 %, code +0.8 %, prose −3.4 %.
- **Seeded server samplers** (T 0.7 / p 0.8 / k 20 / r 1.05 and T 0.6 / p 0.95 / k 20 / r 1.05): code edit @4K
  +85.4 / +86.3 %, RAG @4K +11.1 / +10.5 %, chat @512 −0.8 / −1.5 %.
- **Server** (`/v1/chat/completions`, code edit, 884-token context): 29.8 → **53.2** tok/s greedy, 27.7 → **45.4**
  tok/s at T 0.7.
- **Noise:** single plain-vs-speculative pairs swing ±2–3 % (JSON@512 / 4K read +2.3 / +3.8 % in the previous run
  with the same drafts). Chat with speculation on averaged −0.7 % (11 chat-type pairs over two runs, −2.5 … +0.7 %),
  within the ≤ 1 % bar for default ON. The cost is the drafter / filter bookkeeping plus ~1 unprofitable probe verify
  per generation.
- **NIAH 15K:** 5/5 (drafts did not fire on the 1-token needle answers).
- **VRAM:** GPU watcher peaks 3,851 / 3,853 MiB (smi / dedicated; full run) and 3,847 / 3,849 (15K + NIAH run
  on the final gate), 0 MiB WDDM spill; server `/v1` test 3,843 MiB.
- **Tests:** `test_cpu_lm_head.py`, `test_server_api.py`, `test_openai_api.py`, `node test_web_ui.mjs` ALL PASS.

### Next
- Longer drafts where they pay: code edit accepts 2.8 of 3. An M = 8 graph costs 24 MiB of driver memory, so it
  only fits alongside M = 4 with a smaller GPU KV pool (§4r). Try it as a long-context-only option.
- Draft from a second source (the previous turn's answer is already in the history; a tool result is too).

---

## 5. Roadmap: Completed vs. Remaining Upgrades
**User Requirement**: Do NOT trade away accuracy or runtime performance; long upfront calibration runs (~50 min) or kernel rewrites are completely acceptable. Original order was Phase 1 (Speed) → Phase 2 (Accuracy) → Phase 3 (Web UI); the user chose to upgrade the weight format first (Stage 4) and build its runtime **fused from day 1**, which also delivers Phase 1 item 2.

### Completed
- [x] Upgrade 1-bit (`±1`) → 2-bit INT2 (4 levels, 16 weights per `uint32`).
- [x] Shrink coarse per-row scales → uniform `group_size=16` group-wise scales/zero-points.
- [x] Stage 3 Cholesky-damped Blocked GPTQ calibration (`./qwen3-8b-int2-stage3/`).
- [x] Backward-compatible dynamic `group_size` loader (`run_qwen3_int2.py`).
- [x] Layer 0 format shootout → Stage 4 = Hadamard + NF4 G128 (§4).
- [x] Diverse non-repeating calibration set + held-out split (`calib_dataset.py`).
- [x] Fused `Q+K+V` / `Gate+Up(+SwiGLU)` / `o_proj` / `down_proj` NF4 kernels, 144 launches/token (Phase 1 item 2).
- [x] Stage 4 quantizer, runner, eval script, 2-layer smoke test.
- [x] Full 36-layer Stage 4 quantization + end-to-end benchmark/eval (user-run, 10.28 tok/s).
- [x] Phase 1B profile (`profile_nf4_decode.py`) → host-bound forward + CPU `lm_head`.
- [x] Phase 1B Step 1–2: CUDA graph + static KV cache + fp32 decode-attention kernel + O(T) chunked prefill; vectorized eval repetition penalty → **17.3 tok/s pure decode, 13.3–15.4 tok/s chat** (§4b).
- [x] Stage 4 vs untouched Qwen3-8B on the held-out split: Δ PPL −0.21 %, KL 0.035, top-1 agreement 94.8 % (§4b).
- [x] Phase 1C Upgrade A: Q8 KV cache (centered + Hadamard-rotated keys, exact transform) → 73 KiB/token, default context 1024 → **2560** with zero WDDM spill, held-out KL 1.4e-4, greedy 900/900 identical (§4c).
- [x] Phase 1C Upgrade B: tensor-core prefill (tiled NF4 unpack into an 8 MiB scratch + cuBLAS fp16 GEMM, fp32 accumulate) → prefill **~84 → 480–610 tok/s** at 512–2000 tokens, 1.7–1.9× on chat-length prompts, next token identical on all prompts, held-out at the measured noise floor (§4c).
- [x] Phase 2 diagnostic (§4d): real-task scorecard (MBPP 11/20 = FP16, GSM8K 8/10 vs 10/10), KL blame, recipe shootout → Stage 5 = Bd.
- [x] Stage 5 quantizer path (`--gptaq --gptaq-damp 0.1`), 2-layer smoke 1.74 GiB peak, bit-identical to shootout Bd.
- [x] Stage 5 full run (user) → **failed** (KL 0.035 → 0.044, MBPP 11 → 9/20); deleted, Stage 4 locked in (§4d).
- [x] Phase 3: Stage 4 web chat server (`server_littlebit.py` + `web/index.html`), API + headless-browser tests pass (§4e).
- [x] Official lm-eval suite harness `bench_official_suite.py` (FP16 / official Q4_K_M GGUF / Stage 4), smoke-verified on all 3 (§4f).
- [x] Sub-8-bit KV shootout `shootout_kv_q4.py` → **negative**: 4-bit KV KL 1.2e-2–2.0e-2 vs Q8 (gate 3e-3); Q8 kept, no 4/5/6-bit KV kernel (§4g).
- [x] `eval_nf4.py` UTF-8-safe streaming (`text_stream.py`: whole-character incremental decode + UTF-8 console).
- [x] Pinned-RAM Q8 KV offload + 1-layer-ahead prefetch (§4h): context 2560 → **16,384** by default (≤ 32768), bit-identical to the all-GPU cache, ~120 MiB less VRAM (3,767 MiB peak), 0 spill, NIAH 5/5 at 14.9K, decode 22.2 / 20.1 tok/s at 512 / 2K.
- [x] Phase 1B Step 3: two-stage CPU `lm_head` (INT8 scout + exact FP16 top-512 re-score + full-FP16 guard) → **23.8 tok/s pure decode, 18.7–21.6 tok/s chat**, sampled output byte-identical to the FP16 head (§4b).
- [x] Milestone 1 (§4i): certified exact CPU head (per-row bound, escalation 512 → 4096 → 16384 → full) + frequency-ordered scout + split hook. Greedy / top-k bit-identical on 4,096 held-out positions, 4K fallbacks 14/64 → 0, 4K decode 15.88 → **18.68 tok/s** (target 19.0 missed by 0.3; the rest is GPU-side). §4h PCIe-bound correction.
- [x] Milestone 2 (§4j): bit-exact CPU head / GPU graph overlap (speculative next step on the early guess; replay on a miss). Greedy decode **22.3 → 33.8 tok/s at 512, 18.1 → 22.1 at 4K**, server chat 20 → **29–30 tok/s**; ids + logits identical to `--no-overlap` (greedy, seeded sampling, EOS / max-token turns), 0 spill.
- [x] Milestone 3 (§4k): persistent prefix KV cache (RAM + disk, LRU, byte-exact; 8K-token restore 0.19 s vs 30 s prefill), OpenAI-compatible `/v1/models` + `/v1/chat/completions` (stream / non-stream, stop, seed, logprobs), thinking budget `max_thinking_tokens` (API + UI).
- [x] Milestone 4 (§4l): fused fp16 memory-efficient prefill attention for > 1,024 keys (`--prefill-attn flash`, default; `fp32` = A/B). Prefill **157 → 418 tok/s at 15K** (254 → 512 at 8K, 374 → 551 at 4K), KL vs fp32 7.6e-5 (below the split3 noise control), top-1 100 %, NIAH 5/5, ≤ 3,767 MiB, 0 spill; ≤ 1,024-token prompts bit-identical.
- [x] Milestone 5 (§4m): read-only memory-mapped checkpoint (safetensors' copy-on-write maps were charged in full). Private commit **−2.3 GiB** (idle server 11.2 → 8.8 GiB at 16K, 12.4 → 10.0 at 32K), load peak 11.4 → 6.8 GiB, 32K pinned init without pagefile writes; weights / tokens / logits bit-identical, decode speed unchanged. RSS unchanged (head working-set trim rejected: −3 % decode).
- [x] Milestone 6 (§4n): GPU KV pool sized from `--vram-budget-mib 3835` (129 MiB at 16K, was 65): resident layers 36 / 28 / 12 / 4 at 512 / 2K / 4K / 8K, `--kv-ring 3` copy ring (2 layers ahead), decode attention grid resized to the live length in the graph. Bit-exact vs M5; greedy 4K **25.4 → 26.6**, 8K **16.8 → 17.8** tok/s (T 0.6 +4–5 %), ≤ 3,833 MiB, 0 spill. Persistent-block / char4 attention v2: bit-exact but slower from 2K, rejected.
- [x] Milestone 7 prep (§4o, read-only): tiled NF4 kernels at M = 2..8 are row-bit-identical to the M = 1 GEMV but 2.1–4.2× its time; the eager prefill path as verify is not bit-identical to graph decode (KL ≤ 5.9e-5) and is 3–4× slower at ≥ 4K. M7 needs a multi-row GEMV, an M-query split-attention kernel and a verify graph.
- [x] Overnight go/no-go experiments (§4p): prompt-lookup M7 GO with new kernels (best n4/n3, K 7 = M 8); sub-4-bit weights NO-GO (closed); HumanEval 85.37 % byte-identical to the suite run; cold prefix restore 0.23–0.60 s; flash prefill 566 tok/s at 1.5K–2K.
- [x] v1.1 (§4q): native OpenAI tool calling (`tools`, `tool_choice`, `tool_calls`, `role: tool`, streaming without leaked tags), Cline notes in the README.
- [x] Milestone 7 Phase A (§4r): bit-exact batched verify engine:
  - row-exact multi-row NF4 GEMV (M = 4: 27.9 ms for 36 layers vs 46.6 tiled);
  - multi-query Q8 attention (each KV tile read once);
  - batched AVX-512 certified CPU head (M = 4: 25–28 ms vs 74 sequential);
  - a captured verify graph on the pinned pool.

  At 512 / 4K / 15K, all M rows (hidden, logits, argmax) are bit-identical to sequential decode. An M = 4 verify
  costs 1.45 / 1.40 / 1.03 × a decode step on the GPU. Peak 3,841 MiB, 0 spill. M = 8 misses the 28 ms kernel targets.
- [x] Milestone 7 Phase B (§4s): prompt-lookup speculative decoding (n-gram 4 / 3 / 2 drafts of 3 tokens, one M = 4
  verify, per-request cost gate), default ON. Ids and seeded samples bit-identical to plain decode. Greedy code edit
  **+77 / +90 / +162 %** at 512 / 4K / 15K, RAG +10–42 %, chat within noise (mean −0.7 %); server code edit
  29.8 → 53.2 tok/s. NIAH 5/5, ≤ 3,853 MiB, 0 spill.

### Remaining — Speed
1. Long-context decode (PCIe-bound at 8K–16K: 0.6–1.15 GB/token ≈ 53–103 ms; the 20.8 ms attention kernel is hidden under the copies; budgeted pool + ring done, §4n) (prefill attention done: 418 tok/s at 15K, §4l) — §4h Next. 16K context itself is done (§4h). Not via a 4/5/6-bit KV cache: closed negative (§4g).
2. ~~Overlap the certified head with the next GPU step~~ — done (§4j). Next: better sampling guesses (§4j Next).
3. Optional INT4 scout for the CPU `lm_head` (§4b Next).

### Remaining — Accuracy & Representation
0. ~~Stage 5 full-model damped GPTAQ~~ — **failed** (§4d "Stage 5 result"); never re-run it on all layers. Any new
   recipe must pass a full-model fake-quant check (`blame_nf4_layers.stream_eval`) before a real quantization.
1. **Mixed-Precision Top ~0.5%–1% FP16 Outlier Split (SpQR / SqueezeLLM style)** — may matter less after Hadamard incoherence; measure first.
2. **Multi-Level Low-Rank Residual (`W ≈ W_q + U @ V`) + Layer-Wise Distillation**.
3. (Superseded: Stage 4 NF2/Lloyd-Max 4-level codebook — replaced by NF4 G128.)
4. ~~Sub-4-bit weights (NF3 / Lloyd-Max / 2D–4D VQ / mixed 3–4-bit)~~ — **closed, NO-GO** (§4p Exp 2: KL 0.062–0.120
   vs 0.035). Don't re-run that shootout.

### Remaining — Phase 3: Serving & Web UI
- [x] Stage 4 served by `server_littlebit.py` (SSE streaming, multi-turn with prefix KV reuse + trimming, thinking
  toggle with collapsible reasoning, live stats, LittleBit fallback selector) — §4e.
- [x] OpenAI-compatible API, persistent prefix KV cache, thinking budget (§4k).
- [ ] Richer markdown, regenerate/copy, persisted conversations (§4e Next).

---

## 6. Key Files & Commands
- `run_with_msvc.bat <script.py>`: Required wrapper to initialize Visual Studio 2022 `x64` toolchain for JIT CUDA compilation.
- `run_qwen3_int2.py`: Main INT2 loader and benchmark runner.
- `quantize_qwen3_int2_gptq.py`: Stage 3 GPTQ quantizer.
- `eval_int2.py`: 3-question chat-template ability test (Stage 3).
- Stage 4: `quantize_qwen3_nf4_hadamard.py` (full run, ~25 min; `--max-layers 2 --output-dir ./qwen3-8b-nf4-hadamard-smoke` for a smoke checkpoint; Stage 5: `--gptaq --gptaq-damp 0.1 --out-dir ./qwen3-8b-nf4-stage5`, ~40 min), `run_qwen3_nf4.py`, `eval_nf4.py`, `cuda_nf4_hadamard_ops.py` (+ `.cu`, `_binding.cpp`), `calib_dataset.py`.
- Stage 4 tests: `test_nf4_kernel.py` (kernel exactness + latency), `test_nf4_smoke.py` (2-layer end-to-end), `bench_layer0_formats.py --calib legacy|diverse` (format shootout).
- Phase 1B: `run_qwen3_nf4.py [--max-cache-len 1024] [--no-cuda-graph]`, `eval_nf4.py` (same flags); `cuda_decode_attn.cu` (+ `_binding.cpp`, `cuda_decode_attn_ops.py`, builds into `build_cuda_decode_attn/`); `test_decode_attn_kernel.py` (kernel vs fp32 SDPA, graph replay, latency); `bench_nf4_graph.py [--steps 300] [--cache-lens 1024,2048]` (parity + speed + Windows VRAM counters, ~7 min); `check_nf4_attn_precision.py` (vs fp32/fp64 attention); `profile_nf4_decode.py [--skip-candidates]` (per-category decode profile).
- Phase 1B Step 3: `cpu_lm_head.cpp` + `cpu_lm_head_ops.py` (`TwoStageCPUHead`, builds into `build_cpu_lm_head/`); `run_qwen3_nf4.py` / `eval_nf4.py` `[--fp16-head] [--head-topk 512] [--head-guard 0.01]` (`eval_nf4.py --seed N` for A/B); `test_cpu_lm_head.py` (CPUID, per-ISA kernel vs fp64, Stage B bit-identity, latency); `bench_nf4_head.py` (greedy + teacher-forced + 4,096 held-out positions, guard simulation, speed + VRAM counters, ~15 min).
- Certified head (§4i): `calibrate_head_order.py [--packed-only]` (writes `<ckpt>/lm_head_order.safetensors`, loaded by `load_head_order`); `bench_head_cert.py [--all]` (CPU only, 4,096 cached held-out positions, exactness per sampler + escalation + guess hit rates → logs/bench_head_cert.{log,json}); `bench_kv_offload.py --phase speed --head-sampler greedy|legacy --tag T`; API `head.set_sampling(...)`, `head.early_rows` / `head.on_guess`, `cpu_lm_head_ops.topk_canonical`.
- Head / GPU overlap (§4j): `--overlap-rows 16384` / `--no-overlap` (`add_kv_args`, server); `bench_overlap.py [--rows N] [--steps 300] [--skip greedy sampled turns guard]` (overlap off vs on bit-exactness, ~6 min → logs/bench_overlap.{log,json}); `bench_kv_offload.py --phase speed --sampler greedy|t0.6|t0.7 [--overlap-rows N | --no-overlap]`; `NF4Decoder.spec_stats`, `drop_speculation()`.
- Prefix cache / OpenAI API (§4k): `prefix_cache.py` (`PrefixKVCache`); server `--prefix-cache-dir kv_cache --prefix-cache-gb 4 --prefix-ram-gb 1 --prefix-min-tokens 1024 | --no-prefix-cache`; `bench_prefix_cache.py [--tokens 8192]` (GPU gate, ~3 min); `test_prefix_cache.py` (CPU unit test); `test_openai_api.py` (against a running server, ~3 min).
- KV pool / attention grid (§4n): `--vram-budget-mib 3835`, `--kv-ring 3`, `--attn-grid live|full` (`add_kv_args`, server, `bench_kv_offload.py`; speed rows print the resident layers / ring / pool); `NF4Decoder.resident_summary()`, `_plan`, `_set_attn_grid`; `cuda_kv_offload.cpp` `graph_kernel_nodes` / `set_kernel_grid_x`; `cuda_decode_attn_ops.q8_split_fn`.
- Verify engine (§4r): `NF4Decoder(verify_m=(4,))` / `build_decoder(..., verify_m=...)`, `verify(tokens)`, `commit(n)`, `prefetch_after_verify()`, `rewind(n)`, `can_verify(M)`; `TwoStageCPUHead.forward_batch(H, logits=False)`; kernels `decode_attention_q8_mq`, `int8_gemv_batch`, NF4 `set_multi(False)` (A/B); tests `test_nf4_multi.py`, `test_decode_attn_mq.py`, `test_cpu_lm_head.py` [batch]; gates `bench_verify.py [--ctx 512 4096 15000] [--m 4 8] [--mark-file F]` (exactness + latency, ~4 min).
- Speculative decoding (§4s): `--speculative` (default) / `--no-speculative` (`add_kv_args`, server), request field
  `speculative`; `SPEC_K`, `SPEC_NGRAMS`, `PromptLookupDrafter`, `Speculator` (`start` / `feed` / `logits` / `token` /
  `finish` / `summary`) in `run_qwen3_nf4.py`; `forward_batch(extra_seen=...)`; gate `bench_spec.py [--ctx 512 4096
  15000] [--workloads code_edit rag json chat] [--new 256] [--skip 3x300 workload sampled niah] [--mark-file F]`
  (exactness + speed, ~30 min full).
- RAM (§4m): `bench_ram.py [--max-ctx N] [--tag T]` (in-process stages, ~1 min) or `--attach-port 8000` (running server); `ReadOnlySafetensors` in `run_qwen3_nf4.py`.
- Prefill attention (§4l): `--prefill-attn flash|fp32` (`add_kv_args`, server; default flash, in the prefix-cache fingerprint); `NF4Decoder._attend_q8_flash`; `bench_prefill_attn.py` (1,000-token bit-identity + 15,360-token KL / top-1 vs fp32 and the split3 control, ~6 min → logs/bench_prefill_attn.{log,json}); `bench_kv_offload.py --prefill-attn fp32|flash` (the parity phase needs fp32).
- Phase 2 diagnostic: `eval_tasks_fp16_vs_nf4.py [--mbpp 20] [--gsm8k 10] [--no-think] [--checkpoint-dir D] [--fp16-from logs/eval_tasks.json]` (real tasks, exact FP16 greedy via Stage 4 draft + layer-streamed FP16 verify, ~50 min); `blame_nf4_layers.py` (per-layer / per-projection fake-quant KL, 17 min; also the `NF4Source` / `stream_eval` / `score_variants` library); `shootout_nf4_recipes.py --layers 0,1,2,3 --recipes base,Bd,BdC2,... [--extra-web 8] [--check-base] [--check-ckpt DIR]` (recipe switches A/B/Bd/C1/C2/D, ~5 min per recipe x 4 layers); `test_shootout_solvers.py`; `calib_dataset.BROAD_MIX`, `load_c4_heldout`.
- Phase 1C: Q8 KV — `cuda_decode_attn.cu` (`kv_store_q8`, q8 attention), `calibrate_kv_center.py` (writes `<ckpt>/kv_key_center.safetensors`, ~2 min), `test_kv_q8.py`, `bench_nf4_kv.py [--phase parity|speed]` (parity ~10 min, speed/VRAM sweep ~5 min); flags `--kv-fp16`, `--max-cache-len` (default 2560 Q8 / 1024 FP16). TC prefill — `cuda_nf4_prefill.cu` + `_binding.cpp` (cuBLAS, builds into `build_cuda_nf4_prefill/`), `set_prefill_tc()` in `cuda_nf4_hadamard_ops.py`, `test_nf4_prefill_tc.py` (per-linear error vs fp64 + latency), `bench_nf4_prefill.py [--paths old,split3,fp16] [--kv fp16]`; flag `--no-tc-prefill`.
- KV offload (§4h): `--kv-offload pinned|none` + `--max-ctx N` (alias `--max-cache-len`) on `run_qwen3_nf4.py`, `eval_nf4.py`, `server_littlebit.py` (`add_kv_args` / `kv_kwargs`); `cuda_kv_offload.cpp` + `cuda_kv_offload_ops.py` (pinned alloc, async memcpy, graph memcpy-node resize; builds into `build_cuda_kv_offload/`); `bench_pcie_overlap.py` (Step 1, ~10 s); `bench_kv_offload.py --phase ref|parity|speed|niah [--lens ...]` (ref must run first on the pre-change code; speed ~25 min, niah ~10 min); `test_kv_q8.py` (record layout, host mirror, pointer-table kernels).
- Phase 3 web UI: `server_littlebit.py [--backend stage4|littlebit] [--port 8000] [--max-ctx 16384] [--kv-offload pinned|none]` → open
  http://127.0.0.1:8000/ (UI `web/index.html`; legacy engine `littlebit_legacy.py`; streaming detokenizer
  `text_stream.py`); tests against a running server: `.venv\Scripts\python.exe test_server_api.py` (~3 min),
  `node test_web_ui.mjs` (headless Chrome/Edge via DevTools, screenshot to logs/web_ui.png, ~1 min).
- Official suite (§4f): `bench_official_suite.py --smoke | --quick | --full [--models stage4 q4km fp16] [--tasks wikitext arc_challenge mmlu humaneval gsm8k] [--table] [--force] [--ngl N | --retune-ngl] [--fp16-pass-tokens 128000] [--window 48]` → `logs/official_suite_<model>.{json,log}`; GGUF in `models_gguf/`.
- Sub-8-bit KV shootout (§4g, closed): `shootout_kv_q4.py --configs q8 q8sim all/lm128lsrs kv/<K>/<V> ... --stages heldout long niah tasks [--report]` → `logs/shootout_kv_q4<tag>.{json,log}`; calibration in `logs/kvq4_v_center.pt`, `logs/kvq4_stats.pt`.
- Quality vs the original: `bench_fp16_vs_nf4.py [--checkpoint-dir D] [--reuse] [--log L]` (FP16 + BF16 layer-streamed reference vs Stage 4 on 32 × 512 held-out: PPL, KL, top-1 agreement per domain; ~5 min, hidden states cached in `calib_cache/`).
- `ROADMAP_INT2.md`: Condensed project roadmap.