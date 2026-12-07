# Project Handoff: Little Bit — Local Quantized Qwen3-8B Engine on 4 GB VRAM

> **STATUS (2026-12-06): Stage 4 Step 1 is complete and verified (see §4). NEXT ACTION: the user runs the
> full 36-layer quantization in their own terminal (`.\run_with_msvc.bat quantize_qwen3_nf4_hadamard.py
> *> logs\quant_nf4_full.log`, ~25 min), then `run_qwen3_nf4.py` + `eval_nf4.py` vs Stage 3. Do not launch
> the 25-minute run from Claude; do not `git push` without asking.**

## 1. What This Project Is About
**Little Bit** (`D:\Personal Projects\Little Bit`, branch `feat/int2-group-scales`) is a local-first, custom-quantized LLM inference engine built to run **Qwen3-8B** (normally ~16 GB in FP16) entirely offline on a **4.0 GB VRAM NVIDIA RTX 3050 Ti** laptop GPU (Intel i5 11th Gen, 16 GB RAM, Windows/PowerShell, compiled via Visual Studio 2022 `.\run_with_msvc.bat`).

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

### Stage 3 Upgrade (`quantize_qwen3_int2_gptq.py`, commit `b19b18e`)
- **What & Why**: Built a custom layer-by-layer **Cholesky-damped Blocked GPTQ** quantizer with **uniform `group_size=16`** across all 7 projections to stop error accumulation and recover coherent intelligence.
- **How it was done on 4 GB VRAM**:
  - Kept layer input activations (`inps`, 256 MB FP16) in CPU RAM and streamed micro-batches of 4 sequences to GPU to accumulate float32 Hessians ($H = X^T X$) over **32,768 multi-domain calibration tokens** (64 sequences × 512 tokens). Peak quantization VRAM stayed capped at **392.4 MB** across a 52.8-minute run.
  - Applied activation-weighted clip/scale search ($\alpha \in [0.70, 1.00]$ minimizing $\sum a_j^2 (w_j - w_{q,j})^2$ where $a_j = \sqrt{\text{diag}(H)_j}$).
  - Applied Blocked GPTQ (`actorder=True`, `blocksize=128`, damped Cholesky $\text{damp} = 0.01 \cdot \overline{\text{diag}(H)}$) to propagate rounding errors to remaining columns via $H^{-1}$, then inverted column permutations back to canonical order before packing into 5 safetensors shards (`./qwen3-8b-int2-stage3/`, 1,155 tensors, ~5.95 GB on disk).
- **Measured Impact**:
  - Layer 15 activation std: `15.83 → 5.66` (**-64.2%**)
  - Layer 25 activation std: `16.74 → 7.92` (**-52.7%**)
  - Layer 35 activation std: `42.89 → 25.45` (**-40.7% std / >65% variance reduction**)

### Dynamic Group-Size Loader Fix (`run_qwen3_int2.py`, commit `70c66ac`)
- **Bug**: Loading Stage 3 failed with `RuntimeError: size of tensor a (384) must match tensor b (768)` because `load_int2_model` hardcoded `group_size=32` (`384` cols) for `down_proj` instead of Stage 3's `group_size=16` (`768` cols).
- **Modification**: Updated `load_int2_model` to inspect `*.group_size` scalars, `scales.shape`, or `metadata.uniform_g16` from `model.safetensors.index.json` upfront, added a buffer re-allocation guard, and defaulted `--checkpoint-dir` to `./qwen3-8b-int2-stage3` with fallback to Stage 2. Verified clean loads on both checkpoints.
- **Git Hygiene (commit `6e13f43`)**: Added `qwen3-8b-int2-stage3/` to `.gitignore`.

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

### Next
CPU head is at the DRAM bandwidth floor for INT8 (17 ms). Remaining decode levers: overlap is impossible (next
token depends on logits); a smaller scout (e.g. INT4 scout + larger K / guard) would trade more fallbacks for
~8 ms — needs the same parity bench. Long-prompt prefill is ~86 tok/s (NF4 tiled kernel is CUDA-core bound): a
dequant→tensor-core GEMM path for M ≥ 64 is the next prefill lever.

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
- [x] Phase 1B Step 3: two-stage CPU `lm_head` (INT8 scout + exact FP16 top-512 re-score + full-FP16 guard) → **23.8 tok/s pure decode, 18.7–21.6 tok/s chat**, sampled output byte-identical to the FP16 head (§4b).

### Remaining — Speed
1. **Prefill**: dequant → tensor-core GEMM for M ≥ 64 (long prompts run at ~86 tok/s).

### Remaining — Accuracy & Representation
1. **Mixed-Precision Top ~0.5%–1% FP16 Outlier Split (SpQR / SqueezeLLM style)** — may matter less after Hadamard incoherence; measure first.
2. **Multi-Level Low-Rank Residual (`W ≈ W_q + U @ V`) + Layer-Wise Distillation**.
3. (Superseded: Stage 4 NF2/Lloyd-Max 4-level codebook — replaced by NF4 G128.)

### Remaining — Phase 3: Serving & Web UI
- [ ] Add a selectable INT2 / Stage 4 backend in `server_littlebit.py` alongside the existing 0.55 bpw 1-bit model.

---

## 6. Key Files & Commands
- `run_with_msvc.bat <script.py>`: Required wrapper to initialize Visual Studio 2022 `x64` toolchain for JIT CUDA compilation.
- `run_qwen3_int2.py`: Main INT2 loader and benchmark runner.
- `quantize_qwen3_int2_gptq.py`: Stage 3 GPTQ quantizer.
- `eval_int2.py`: 3-question chat-template ability test (Stage 3).
- Stage 4: `quantize_qwen3_nf4_hadamard.py` (full run, ~25 min; `--max-layers 2 --output-dir ./qwen3-8b-nf4-hadamard-smoke` for a smoke checkpoint), `run_qwen3_nf4.py`, `eval_nf4.py`, `cuda_nf4_hadamard_ops.py` (+ `.cu`, `_binding.cpp`), `calib_dataset.py`.
- Stage 4 tests: `test_nf4_kernel.py` (kernel exactness + latency), `test_nf4_smoke.py` (2-layer end-to-end), `bench_layer0_formats.py --calib legacy|diverse` (format shootout).
- Phase 1B: `run_qwen3_nf4.py [--max-cache-len 1024] [--no-cuda-graph]`, `eval_nf4.py` (same flags); `cuda_decode_attn.cu` (+ `_binding.cpp`, `cuda_decode_attn_ops.py`, builds into `build_cuda_decode_attn/`); `test_decode_attn_kernel.py` (kernel vs fp32 SDPA, graph replay, latency); `bench_nf4_graph.py [--steps 300] [--cache-lens 1024,2048]` (parity + speed + Windows VRAM counters, ~7 min); `check_nf4_attn_precision.py` (vs fp32/fp64 attention); `profile_nf4_decode.py [--skip-candidates]` (per-category decode profile).
- Phase 1B Step 3: `cpu_lm_head.cpp` + `cpu_lm_head_ops.py` (`TwoStageCPUHead`, builds into `build_cpu_lm_head/`); `run_qwen3_nf4.py` / `eval_nf4.py` `[--fp16-head] [--head-topk 512] [--head-guard 0.01]` (`eval_nf4.py --seed N` for A/B); `test_cpu_lm_head.py` (CPUID, per-ISA kernel vs fp64, Stage B bit-identity, latency); `bench_nf4_head.py` (greedy + teacher-forced + 4,096 held-out positions, guard simulation, speed + VRAM counters, ~15 min).
- Quality vs the original: `bench_fp16_vs_nf4.py [--reuse]` (FP16 + BF16 layer-streamed reference vs Stage 4 on 32 × 512 held-out: PPL, KL, top-1 agreement per domain; ~5 min, hidden states cached in `calib_cache/`).
- `ROADMAP_INT2.md`: Condensed project roadmap.