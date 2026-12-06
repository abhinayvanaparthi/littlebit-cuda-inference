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

### Next (Step 2)
1. User runs the full quantization (command above), then `.\run_with_msvc.bat run_qwen3_nf4.py` (tok/s, peak VRAM) and `.\run_with_msvc.bat eval_nf4.py` vs `eval_int2.py`.
2. If quality/VRAM hold: profile end-to-end decode (CPU `lm_head` ~1.24 GB/token read is now the dominant cost; GPU linears ≈ 24 ms/token), then CUDA Graphs for the 36 blocks.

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
- [ ] **Full 36-layer Stage 4 quantization + end-to-end benchmark/eval (user to run).**

### Remaining — Speed
1. **Profile end-to-end decode** (GPU linears vs CPU `lm_head` vs attention/RMSNorm/dispatch).
2. **CPU `lm_head` & GPU Graph Optimization**: Tune CPU multi-threading / cache-friendly layout for `lm_head` (evaluate INT8 `lm_head` only if output parity holds) + CUDA Graphs for the 36 blocks.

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
- `ROADMAP_INT2.md`: Condensed project roadmap.