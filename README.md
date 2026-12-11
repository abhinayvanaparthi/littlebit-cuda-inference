# Little Bit — Qwen3-8B on a 4 GB laptop GPU

Little Bit is a single-model inference engine for **Qwen3-8B**. It was written from scratch for one machine: an RTX 3050 Ti Laptop GPU (4 GB, Windows WDDM), an i5-11400H (6C/12T, AVX-512) and 16 GB of DDR4-3200.

- **Weights:** the transformer layers are quantized offline to randomized-Hadamard NF4 with GPTQ (4.125 bpw, 3.34 GiB on the GPU).
- **Throughput:** greedy decode reaches **34.5 tok/s** at a 512-token context. Prefill runs at **418 tok/s** on a 15,360-token prompt.
- **Speculative decoding:** prompt-lookup drafts verified in one batched pass give **+77–162 %** on code edits and +10–42 % on RAG answers (512 → 15K context), with output bit-identical to plain decode.
- **Context:** **16,384 tokens** by default and up to 32,768, using an INT8 (Q8) KV cache that lives in pinned host RAM.
- **Memory:** peak dedicated VRAM is 3,833 MiB, with **0 MiB WDDM spill**.

"Bit-exact" in this README has a narrow meaning. Every runtime optimization was gated on producing identical tokens and logits to a slower reference path:
- the CPU `lm_head`, for greedy and top-k sampling;
- KV offload vs the all-GPU cache;
- CPU/GPU overlap;
- the VRAM pool and the decode attention grid;
- speculative decoding, for greedy and seeded sampling.

The quantized model itself is *not* identical to FP16 Qwen3-8B: mean KL 0.035 and 94.8 % top-1 agreement on held-out text (see [Limitations](#honest-limitations)).

---

## Headline benchmarks vs the official `Q4_K_M` GGUF

Both models ran on the same laptop through the same harness (`bench_official_suite.py`, lm-eval 0.4.13 task configs). They used identical prompts and few-shot samples, the same HF token ids, left-truncation to 2,048 tokens and greedy decoding.

| | **Little Bit (Stage 4)** | **Qwen3-8B `Q4_K_M` GGUF** (llama-cpp-python 0.3.37, CUDA) |
|---|---|---|
| Weights on disk | 6.07 GB: 3.58 GB NF4 layers + 2.49 GB FP16 `embed_tokens` / `lm_head` | 5.03 GB |
| Bits per weight | 4.125 on all transformer linears; 5.93 overall (FP16 embedding + head kept for the exact CPU head) | 4.91 overall (file size / 8.19 B params) |
| Placement | all 36 layers on the GPU; embedding + head in host RAM (read-only `mmap`) | 27 of 37 layers on the GPU (`-ngl 27`, auto-tuned; ≥ 29 paged VRAM) |
| Decode tok/s @ 2,048 ctx | 21.7 in the suite run¹ → **31.8** with the current engine² | 11.3 (13.0 during `-ngl` tuning) |
| Prefill tok/s @ 2,048 ctx | 491 | **898** |
| Context | **16,384** default, 32,768 max | 2,560 (suite `n_ctx`; larger not measured) |
| Peak dedicated VRAM | 3,833 MiB current² (3,947 in the suite run¹) | 3,953 MiB |
| WDDM shared memory | 78 MiB, flat at the idle baseline | 410–522 MiB, incl. llama.cpp's 311 MB pinned logits buffer (rest not attributed) |
| Process peak working set (suite) | 4,261 MiB¹ | 7,710 MiB |
| **ARC-Challenge** 25-shot, acc_norm (n = 1,172) | 66.72 | 67.49 |
| **MMLU** 5-shot, acc (n = 570, 10 per subject) | 78.42 | 77.54 |
| **HumanEval** (instruct) pass@1 (n = 164) | 85.37 | 82.32 |

**Notes:**
- **Accuracy differences are within noise.** Binomial standard errors are ±1.4 (ARC), ±1.7 (MMLU) and ±2.8 (HumanEval) points. Treat the two quantizations as statistically indistinguishable on these tasks.
- **This is the `--quick` tier.** MMLU is a 570-question subset of 14,042, GSM8K was not run at this tier, and the `--full` tier has not been run.
- **¹ The suite numbers come from the 2026-12-08 engine,** before the certified head, overlap, offload, flash prefill and VRAM pool work. That engine used an all-GPU Q8 cache of 2,560 tokens.
  - Decode-side changes since then are bit-exact for greedy decoding.
  - Flash prefill changes prompt KV beyond 1,024 keys at the 7.6e-5 KL noise floor, so scores were not re-measured.
- **² Current engine:** `bench_kv_offload.py --phase speed` (wikitext prompt, 64 greedy steps, pinned 16K cache). This is a different harness from the suite's 2,048-token telemetry.
- **No FP16 reference at this tier.** FP16 Qwen3-8B does not fit in 4 GB, so the suite runs it layer-streamed. That only completed the `--smoke` tier (5 items per task; MMLU n = 285: FP16 78.95 vs Stage 4 79.30 vs Q4_K_M 78.25), which is too small to rank.
- **Fidelity to FP16 Qwen3-8B** on a 32 × 512 held-out split (prose / chat / code / math): mean KL 0.035, top-1 agreement 94.76 %, ΔPPL −0.21 % overall, **+1.95 % on code** (the weakest domain).
- **WikiText perplexity is excluded.** The GPTQ calibration includes wikitext-train, so both quantized builds score *below* FP16 there.

---

## Speed, prefill and memory, 512 → 15,360 tokens

Configuration: pinned 16,384-token Q8 cache, `--vram-budget-mib 3835`, 3-slot ring, head/GPU overlap on.

| Prompt tokens | GPU-resident KV layers³ | Greedy decode tok/s | T = 0.6 decode tok/s⁴ | Prefill tok/s, fp32 → flash⁵ | Peak dedicated VRAM | WDDM spill |
|---|---|---|---|---|---|---|
| 512 | 36 / 36 | **34.47** | 32.81 | 443 (≤ 1,024 keys: same path) | 3,823 MiB | 0 |
| 2,048 | 22 / 36 | **31.83** | 25.00 | 479 → **566**⁶ | 3,823 MiB | 0 |
| 4,096 | 11 / 36 | **26.56** | 23.07 | 374 → **551** | 3,829 MiB | 0 |
| 8,192 | 4 / 36 | **17.77** | 16.31 | 254 → **512** | 3,833 MiB | 0 |
| 15,360 | 1 / 36 | **8.94** | 7.67 | 157 → **418** | 3,831 MiB | 0 |

### All-GPU cache and serving
| Item | Value |
|---|---|
| `--kv-offload none` (all-GPU cache, max 2,560 tokens) | 35.25 tok/s @ 512, 33.18 @ 2,048; 3,865 MiB |
| Server chat, streamed (incl. sampling and detokenization) | 29–30 tok/s |

### Prompt-lookup speculative decoding
Default on (`--no-speculative` or `"speculative": false` per request turns it off). Greedy, 256 new tokens, plain vs speculative from the same prefill; rates include the server sampler loop, so they sit below the pure-decode table above.

| Workload | Context | Plain (v1.1) tok/s | Speculative tok/s | Speedup | Drafts fired | Accepted / verify (max 3) |
|---|---|---|---|---|---|---|
| Code edit (rewrite a source file) | 460 | 25.9 | **45.8** | +77 % | 22 % | 2.86 |
| | 4,024 | 20.4 | **38.8** | +90 % | 22 % | 2.82 |
| | 14,960 | 8.6 | **22.5** | +162 % | 23 % | 2.81 |
| RAG (answer from a document) | 284 / 4,012 / 14,903 | 24.9 / 20.3 / 8.9 | 28.6 / 22.4 / 12.6 | +15 / +10 / +42 % | 10–14 % | 2.0–2.3 |
| JSON from notes | 404 / 4,009 / 14,900 | 24.1 / 19.6 / 8.3 | 23.4 / 19.3 / 9.1 | −2.7 / −1.1 / +10 % | 2–9 % | 0.5–1.3 |
| Open chat | 402 / 4,001 / 14,917 | 26.9 / 21.5 / 9.1 | 26.8 / 21.3 / 9.1 | −0.2 / −0.8 / −0.6 % | < 1 % | — |

- Seeded sampling (T 0.7, top-k 20, r 1.05): code edit @4K +85 %, RAG +11 %, chat −0.8 %; ids identical to plain decode.
- Server, code edit: 29.8 → **53.2 tok/s** greedy, 27.7 → 45.4 at T 0.7.
- Single pairs vary ±2–3 % run to run; chat averaged −0.7 % over 11 pairs. Peak 3,853 MiB, 0 spill, NIAH 5/5 at 15K.

### Prefix-cache restore
| Prompt | Fresh prefill (flash) | Warm restore (OS file cache) | **Cold restore** (unbuffered NVMe read) |
|---|---|---|---|
| 8,192 tokens (585 MiB of Q8 records) | 16.3 s | 0.14 s | **0.23–0.30 s** (≈ 2.5 GB/s, 70× faster than prefill) |
| 15,360 tokens (1,097 MiB) | 35.9 s | 0.27–0.30 s | **0.46–0.60 s** (≈ 2.4 GB/s, 78× faster than prefill) |

- Cold reads use `FILE_FLAG_NO_BUFFERING`, so the OS file cache cannot serve them. 3 runs each.
- Every restore was byte-identical to the fresh KV, and the logits and 8 greedy steps after it matched exactly.
- A RAM-tier hit (6,000 tokens) takes 0.045 s.

### Verified overnight (2026-12-10, v1.0 engine)
| Check | Result |
|---|---|
| HumanEval (instruct, n = 164) on the current engine | **85.37 %** (140 / 164); all 164 completions **byte-identical** to the 2026-12-08 suite run |
| Paired 32-problem slice (0, 5, …, 155) vs layer-streamed FP16 Qwen3-8B | v1.0 **29 / 32**, FP16 25 / 32; 24 both pass, 5 v1.0-only, 1 FP16-only; McNemar p = 0.22 (not significant) |
| Flash vs fp32 prefill at 1,024 / 1,536 / 2,048 tokens | 536 / **566** / **566** vs 514 / 509 / 479 tok/s; 1,024 bit-identical, beyond that KL ≤ 6.9e-5, top-1 ≥ 99.5 % |
| 5 facts in a ~14.2K-token document | all 5 recalled in 4 / 5 trials, order correct 4 / 5; a 3-hop chain over them 0 / 5 (thinking off) |

The FP16 slice is the reference model's own greedy output (Stage 4 draft + FP16 verify, so exact FP16 greedy). With 6 disagreements out of 32, the gap is within noise and does not show Stage 4 beating FP16. Peak VRAM ≤ 3,857 MiB and 0 spill on every engine run.

### Host memory (idle server)
| Item | 16K context | 32K context |
|---|---|---|
| Private commit | 8,775 MiB | 10,036 MiB |
| RSS | 4,963 MiB | 6,136 MiB |
| Pinned KV | 1,170 MiB | 2,340 MiB |

About 3.5 GiB of the private commit is WDDM's commit charge for GPU allocations. Under WDDM every `cudaMalloc` is charged to host commit, so this part is not host-reducible.

**Methodology:**
- Decode is `bench_kv_offload.py --phase speed --offloads pinned` (wikitext-test prompt + 64 decode steps), with `nvidia-smi` sampled at 4 Hz.
- "Spill" is WDDM *Shared Usage* growth above the post-build baseline. Pinned host RAM counts 1:1 as shared usage, so the baseline already includes the 1,170 MiB pinned cache.
- Rows are same-session pairs. Run-to-run variance on this laptop is several percent: 4K greedy measured 22.1–26.6 tok/s across sessions, mostly thermal and clock state.
- ³ Resident layers keep their whole KV in the GPU pool. The rest stream over PCIe every token.
- ⁴ T 0.6 / top-p 0.95 / top-k 20 / repetition 1.05, seeded. It is slower than greedy because the overlap's guess hits less often (67–91 % vs 92–97 %), and every miss replays a full GPU step.
- ⁵ Prefill rows were measured in different sessions from the decode rows.
- ⁶ Prefill at 2,048 tokens comes from the overnight flash-vs-fp32 check (median of 3 prefills each); the earlier fp32-only measurement was 488 tok/s.

---

## How it works

### Per-token decode pipeline
```text
 token id ──► FP16 embedding row (host, read-only mmap) ──► H2D 8 KB
                                                             │
 GPU: one CUDA-graph replay  ◄────────────────────────────────┘
   for each of 36 layers:
     RMSNorm → fused QKV NF4 GEMV (FWHT-128 inside) → q/k norm, RoPE
     → kv_store_q8: new token → GPU slot + pinned host mirror (UVA, same kernel)
     → Q8 split decode attention (fp32 scores / softmax / P·V; grid = live length)
     → o_proj → RMSNorm → gate_up NF4 GEMV + SwiGLU → down_proj
   copy stream (in the graph): non-resident layer L+2's KV prefix, pinned RAM → 3-slot GPU ring
   final RMSNorm ──► D2H hidden state (8 KB)
                         │
 CPU (AVX-512, 6 threads) ▼
   INT8 scout over 151,936 rows, frequency-ordered
     ├─ after the first 16,384 rows: argmax guess ──► launch the next GPU step now (speculative)
     └─ certify: exact FP16 re-score of the 512 rows with the largest upper bound;
        escalate 4,096 → 16,384 → full FP16 head if the bound does not separate the winner
   sampler ──► token
     guess hit  → the next step is already running;
     guess miss → unwind the one speculative KV slot and replay
```

### Weights: randomized Hadamard + NF4 + GPTQ
- **Format:** each linear's input is rotated by block-diagonal `H128 · diag(signs)` and the weights are quantized in the rotated space. That gives 16-level NormalFloat codes with one FP16 scale per 128 weights = **4.125 bpw**.
- **Quantizer:** layer-by-layer GPTQ (act-order, block 128, 1 % damping, clip search) on 65,536 calibration tokens (prose / chat / Python / math). Peak quantization VRAM is 1.46 GiB; a full run takes ~25 min on this GPU.
- **Kernels:** 4 launches per layer (fused QKV, `o_proj`, fused gate+up with a SwiGLU epilogue, `down_proj`), 144 per token. The 128-point FWHT runs inside each launch, in registers via `__shfl_xor`.
- **Decode GEMV:** a persistent kernel with 1 block of 1,024 threads per SM. The whole rotated `x` sits in shared memory, and `uint4` weight loads are software-pipelined.
  - The 36 layers' linears take **20.7 ms**, which is 3.58 GB at **~173 GB/s ≈ 90 %** of the GPU's 192 GB/s nominal bandwidth (128-bit GDDR6 at 12 Gbps).
- **Prefill (≥ 17 tokens):** NF4 tiles are dequantized into an 8 MiB scratch and run through cuBLAS FP16 GEMM with FP32 accumulation.

### KV cache: Q8 in pinned RAM, budgeted GPU pool, async copy ring
- **Format:** symmetric INT8 per (layer, KV head, token) with one FP16 scale. Keys are stored as `H128 (k − μ)`, where μ is a calibrated per-head mean of the post-RoPE keys.
  - Both transforms are exact for attention: a constant key shift doesn't change the softmax, and `(Hq)·(Hk) = q·k`. They remove the key outliers that broke plain INT8.
  - Each token is one 2,080-byte record (73 KiB per token across 36 layers).
  - vs an FP16 cache: held-out KL 2.9e-4, top-1 99.69 %.
- **Offload:** all 36 layers live in one `cudaHostAlloc` block (1,170 MiB at 16K). The decode kernel writes each new token to the GPU slot and to the pinned mirror in the same launch.
- **GPU pool:** sized from `--vram-budget-mib` (default 3,835; this GPU spills from ~3,930 MiB). At a 16K max context it is 129 MiB.
  - The pool holds as many layers resident as fit at the current length.
  - The remaining layers rotate through a 3-slot ring. Each copy is issued 2 layers ahead on a copy stream inside the graph and waits on per-layer events.
  - Plans change in 512-token steps. Kernels read each layer's cache address from a device pointer table, so one captured graph serves every plan.
- **Attention grid:** the q8 attention kernel nodes are resized to the live length before replay (`cudaGraphExecKernelNodeSetParams`). The kernel indexes partials by an argument, not `gridDim`, so this is bit-identical.

### Certified CPU `lm_head` + speculative overlap
- **Scout:** an INT8 copy of the 151,936 × 4,096 head (0.58 GiB) is scored in ~17.6 ms, at DRAM bandwidth (~36 GB/s).
- **Per-row bound:** each row carries a precomputed `beta_i` such that the exact FP16 logit satisfies `|z_i − a_i| ≤ beta_i · ||h||`.
  - `beta_i` comes from Cauchy–Schwarz on the quantization error, `|e_i · h| ≤ ||e_i|| · ||h||`, plus an FP32 rounding term.
  - The empirical worst-case ratio to the bound is 0.0865.
- **Certification:** rows are re-scored in exact FP16 in order of their upper bound `a_i + beta_i·||h||`. The result is certified once the k-th exact logit beats every unscored row's bound.
  - Greedy and top-k samplers are therefore bit-identical to the full FP16 head: 4,096 / 4,096 held-out positions per sampler, with 0 full-head fallbacks.
- **Frequency order:** rows are sorted by token frequency, so the first 16,384 rows hold the answer 92–97 % of the time in greedy chat / code.
  - Their argmax launches the next GPU step before the head finishes.
  - A miss rewrites only one KV slot and replays. Output is identical with `--no-overlap`.

### Prompt-lookup speculative decoding
- **Drafts:** the latest 4-, 3- or 2-gram of prompt + output is looked up in a per-order hash map; the 3 tokens that followed its last earlier occurrence are the draft.
- **Verify:** one CUDA-graph replay runs 4 positions with a multi-row NF4 GEMV and a multi-query Q8 attention kernel that reproduce the one-token kernels' arithmetic order. The certified CPU head scores the 4 rows in one AVX-512 pass. Every row is bit-identical to what sequential decode would compute.
- **Exact sampling:** the sampler walks the verified rows in order with its own RNG, so greedy and seeded sampling emit the same tokens as plain decode; a mismatch commits the verified prefix and continues. No rejection sampling is needed.
- **Cost gate:** per request, measured step / verify times and accepted tokens per n-gram order decide whether a draft is worth verifying, so chat without repeats stays on the overlapped one-token path.

### Prefill, prefix cache, loading
- **Prefill attention:** runs in 512-token chunks. Chunks attending to ≤ 1,024 keys use FP32 math SDPA (bit-identical to the original path).
  - Longer ones use fused FP16 memory-efficient SDPA per KV head, with FP32 softmax and accumulation and no score matrix in memory.
  - Its KL vs the FP32 path at 15K is 7.6e-5, below the 1.0e-4 recompute-noise control; top-1 is 100 %.
- **Persistent prefix KV cache:** the exact Q8 records of every turn of ≥ 1,024 tokens are kept in a 1 GiB RAM LRU and a 4 GiB disk LRU (`kv_cache/`).
  - Entries are keyed by `sha256(model/config fingerprint + token ids)` and matched by longest common prefix.
  - A restore is byte-exact, and the continuation is identical to a fresh prefill.
- **Read-only checkpoint maps:** the checkpoint is read through `mmap.ACCESS_READ` views instead of safetensors' copy-on-write maps. Windows charged those in full to private commit, so this saves −2.3 GiB of private commit and a 4.5 GiB lower load peak.

---

## Engineering decisions and negative results
- **Sub-8-bit KV cache: rejected.** 4-bit rotated KV (Lloyd-Max, NF4, TurboQuant-style transforms) measured KL 1.2e-2–2e-2 vs Q8 at ~96 % top-1. After the Hadamard rotation K and V already sit at the 16-level SQNR bound (20–21 dB), so no 4-bit recipe can reach the 3e-3 gate. K6/V5 passed a small screen but would add only ~750 tokens over the old all-GPU Q8 limit. Q8 stays.
- **Long-context decode is PCIe-bound, not attention-bound.** At 15K every token streams ~1.15 GB of KV at ~11.2 GB/s (one copy engine), ≈ 103 ms. The 21 ms attention kernel is hidden underneath. Further speedups need fewer bytes per token (residency, multi-token verification), not a faster kernel.
- **Attention "v2" rewrite: dropped.** Persistent blocks, q rotated once, char4 V loads. It was bit-identical to v1 (2,448 outputs) but slower from 2K up (36 layers at 4K: 5.61 → 6.20 ms; with a 96-register cap, 7.2 ms). It was only faster at ≤ 512 tokens. Resizing the graph's grid to the live length got that win with the old kernel.
- **Sub-4-bit weights: rejected.** All 36 layers re-quantized at once and scored against layer-streamed FP16 (KL on 32 × 512 held-out tokens; Stage 4 = 0.0350, top-1 94.75 %):
  - 3-bit scalar (NF3 or a fitted Lloyd-Max LUT, 3.125 bpw) → KL 0.120, top-1 89.7 %;
  - 3-bit vector codebooks (2D / 4D k-means, 3.125 bpw) → KL 0.099 / 0.097;
  - mixed 3/4-bit by layer sensitivity at 3.74 / 3.50 bpw → KL 0.062 / 0.081.

  Every option saves 320–828 MiB but at least doubles KL. 8-bit double-quantized scales pass (KL 0.0355) but save only 51 MiB.
- **Deeper ring: not worth it.** Ring 2 / 3 / 4 measured within ~1 %; the gain comes from residency.
- **Full-model GPTAQ ("Stage 5"): failed.** A 4-layer subset showed −96 % KL. On all 36 layers, KL rose 0.035 → 0.044 and MBPP fell 11 → 9 / 20, because the correction fits calibration noise as drift compounds with depth. The checkpoint was deleted; recipes are now validated with a full-model fake-quant pass first.
- **PyTorch memory-efficient SDPA for decode: rejected.** It rounds P to FP16, giving 2–16× the attention error of the FP32 decode kernel.
- **Trimming the FP16 head from the working set: rejected.** It saves 1.07 GiB RSS, but scattered re-score rows then page-fault, costing 3–6 ms per step (−2–3 % decode).
- **Speculative verify through the existing kernels: rejected.** The tiled NF4 kernels at M = 2–8 are row-for-row bit-identical to the M = 1 GEMV but take 2.1–4.2× as long, and the eager prefill path is not bit-identical to graph decode (KL ≤ 5.9e-5). Speculative decoding instead uses dedicated row-exact multi-row / multi-query kernels and a verify graph (M = 4 verify: 1.45 / 1.40 / 1.03 × a decode step at 512 / 4K / 15K).
- **Verify width 4, not 8.** Each captured verify graph costs ~20–24 MiB of driver memory; M = 4 + M = 8 together peaked at 3,865 MiB, over the 3,860 MiB budget.

---

## Quickstart

### Requirements
- Windows 11, NVIDIA Ampere GPU with ≥ 4 GB (built for `sm_86`; `run_with_msvc.bat` sets `TORCH_CUDA_ARCH_LIST=8.6`).
- Visual Studio 2022 (Build Tools or any edition) with MSVC, plus CUDA Toolkit 12.8.
- Python 3.13 venv in `./.venv` with the tested versions: `torch 2.10.0+cu128`, `transformers 5.24.0`, `safetensors 0.8.0`, `fastapi`, `uvicorn`, `ninja`, `datasets` + `pyarrow` (calibration data).
  - Optional: `lm-eval 0.4.13` and `llama-cpp-python 0.3.37` for the official suite.
  - Node.js (tested 24) for the headless UI test.
- 16 GB RAM, and ~23 GB disk (16.4 GB BF16 source + 6.1 GB checkpoint).
- A CPU with AVX-512 is what the numbers above assume. The head dispatches at runtime to AVX2+FMA or scalar code, which is slower.

All Python runs go through `run_with_msvc.bat`, which initializes the x64 MSVC environment. The CUDA/C++ extensions are JIT-compiled on first use and cached in `build_*/`.

### 1. Build the checkpoint (one time; not distributed)
```powershell
.\run_with_msvc.bat download_weights.py --qwen3-base      # Qwen/Qwen3-8B (~16 GB)
.\run_with_msvc.bat quantize_qwen3_nf4_hadamard.py        # -> ./qwen3-8b-nf4-hadamard (~25 min, ≤ 1.46 GiB VRAM)
.\run_with_msvc.bat calibrate_kv_center.py                # key centers for the Q8 cache (~2 min)
.\run_with_msvc.bat calibrate_head_order.py               # token-frequency row order for the CPU head
```

### 2. Run the server (web UI + OpenAI-compatible API)
```powershell
.\run_with_msvc.bat server_littlebit.py                   # http://127.0.0.1:8000/
```
Key flags:

| Flag | Default | Effect |
|---|---|---|
| `--max-ctx N` | 16384 (pinned) / 2560 (`none`) | KV slots, multiple of 64, ≤ 32,768 |
| `--kv-offload pinned\|none` | `pinned` | Q8 cache in pinned RAM + GPU pool, or all on the GPU |
| `--vram-budget-mib N` | 3835 | target peak dedicated VRAM; lower it if other apps use the GPU |
| `--prefill-attn flash\|fp32` | `flash` | long-chunk prefill attention (fp32 = reference path) |
| `--no-overlap` | off | disable the speculative head/GPU overlap (bit-identical, slower) |
| `--no-speculative` | speculative on | plain one-token decode instead of prompt-lookup drafts (bit-identical; per request: `"speculative": false`) |
| `--kv-ring K`, `--attn-grid live\|full` | 3, `live` | A/B switches for the ring depth and attention grid |
| `--no-prefix-cache`, `--prefix-cache-gb`, `--prefix-ram-gb` | on, 4, 1 | persistent prefix KV cache |
| `--host`, `--port` | 127.0.0.1, 8000 | bind address |

### 3. OpenAI-compatible API
`GET /v1/models` and `POST /v1/chat/completions` support streaming and non-streaming responses, plus `temperature`, `top_p`, `max_tokens`, `stop`, `seed` and `logprobs`/`top_logprobs`.

They also accept these extensions: `top_k`, `repetition_penalty`, `enable_thinking`, `max_thinking_tokens`. Reasoning is returned in `reasoning_content`. There is no authentication, so any API key string works. Only `n = 1` is supported.

**Native tool calling** (`tools` + `tool_choice`, streaming and non-streaming):
- The Qwen3 chat template renders the tool schemas into the system turn, and the model answers with `<tool_call>{"name": …, "arguments": {…}}</tool_call>` blocks. The server returns them as OpenAI `tool_calls` (`id: "call_…"`, `type: "function"`, JSON-string `arguments`) with `finish_reason: "tool_calls"`. Several calls per turn are supported.
- When streaming, each call arrives whole in one `delta.tool_calls` chunk. Text that could still become a tag is held back, so partial tags never appear in `delta.content`. A block whose JSON does not parse is returned as plain content instead of failing the request.
- `tool_choice`:
  - `auto` is the default when `tools` is given.
  - `none` leaves the tools out of the prompt.
  - `required` and `{"type": "function", "function": {"name": …}}` inject the opening of the call instead of sampling it. With thinking on, the injection happens right after `</think>`, so `max_thinking_tokens` still applies.
- Agent loops send back the assistant message with its `tool_calls` and one `role: "tool"` message per result.
  - The schemas are part of the prompt's token ids, so turn 2 reuses the KV cache of turn 1's whole prompt (system + tools + user).
  - A changed schema re-prefills from the first token that differs.

### Using with Cline
- **Provider:** OpenAI Compatible, base URL `http://127.0.0.1:8000/v1`, any API key, model id `littlebit-stage4`.
- **Context window:** set it to **16,384** to match the server's default `--max-ctx`. The server drops the oldest messages when a request does not fit.
- **Use Compact Prompt:** turn it on if your Cline version offers it. Cline's full system prompt is long, and the compact one leaves more of the 16K context for the task.
- **Auto-compact:** keep it on, so Cline summarizes the conversation before it outgrows the context.
- **Timeout:** raise Cline's request timeout to a few minutes. A first request with a long system prompt prefills at ~420–560 tok/s (a 12K-token prompt takes ~25 s), and long generations run at 9–35 tok/s depending on context length.
- **Later turns are fast:** the server reuses the KV of the shared prefix, from the live cache or the persistent prefix cache (cold restore 0.23–0.60 s at 8K–15K).
- **Tested live:** Cline created and deleted files in a workspace through the server's native tool calling.
- **Sampling tip:** set `max_tokens` ≥ 4096 and `temperature` 0.6 (cap `max_thinking_tokens` if thinking runs long). At `T = 0`, Qwen3-8B tends to truncate or loop.

```bash
# bash / Git Bash (in PowerShell, put the JSON in req.json and use: curl.exe -N ... -d "@req.json")
curl -N http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "littlebit-stage4",
  "messages": [{"role": "user", "content": "Is 391 prime? Answer briefly."}],
  "stream": true,
  "enable_thinking": true,
  "max_thinking_tokens": 256,
  "logprobs": true,
  "top_logprobs": 3,
  "max_tokens": 512
}'
```

Clients such as Continue, Open WebUI or aider can point at `http://127.0.0.1:8000/v1` as a custom OpenAI base URL. This repo tests the protocol with its own `test_openai_api.py`, not with those clients.

### 4. Verification
```powershell
.\run_with_msvc.bat test_cpu_lm_head.py                   # CPU head: ISA kernels vs fp64, exact re-score, certification
# with the server running:
.venv\Scripts\python.exe test_server_api.py               # /api/chat streaming, multi-turn reuse, cancel, seq_len
.venv\Scripts\python.exe test_openai_api.py               # /v1 endpoints, stop, seed, logprobs, thinking budget, tool calls, VRAM
node test_web_ui.mjs                                      # headless Chrome/Edge UI test
```
Each script prints `ALL PASS`. One `test_web_ui.mjs` check ("text streams in while the cursor is shown") is racy and occasionally fails when a 10-token answer completes before the poll. Re-run it if that is the only failure.

The deeper parity and speed benches each document their gate and expected runtime in the script header:
- `bench_kv_offload.py --phase parity|speed|niah`
- `bench_overlap.py`
- `bench_verify.py`, `bench_spec.py` (speculative decoding: exactness + speed)
- `bench_head_cert.py`
- `bench_prefill_attn.py`
- `bench_prefix_cache.py`
- `bench_ram.py`

---

## Repository map
| Path | What it is |
|---|---|
| `run_qwen3_nf4.py` | loader (read-only maps), `NF4Decoder` (CUDA graph, Q8 KV, offload pool / ring, overlap, verify graph, prefill), prompt-lookup `Speculator`, CLI runner |
| `cuda_nf4_hadamard.cu` / `cuda_nf4_prefill.cu` | NF4 + FWHT decode GEMV / tiled kernels; tensor-core prefill (cuBLAS) |
| `cuda_decode_attn.cu` | Q8/FP16 split decode attention, `kv_store_q8`, pointer-table variants |
| `cuda_kv_offload.cpp` | pinned host block, async copies, graph memcpy / kernel node updates |
| `cpu_lm_head.cpp`, `cpu_lm_head_ops.py` | AVX-512 / AVX2 INT8 scout, bounds, certification ladder, overlap hook |
| `server_littlebit.py`, `web/index.html` | FastAPI server (SSE `/api/chat`, `/v1/*`), chat UI |
| `prefix_cache.py`, `text_stream.py` | persistent prefix KV cache; UTF-8-safe streaming detokenizer |
| `quantize_qwen3_nf4_hadamard.py`, `calib_dataset.py`, `calibrate_*.py` | quantizer, calibration data, KV-center and head-order calibration |
| `bench_*.py`, `test_*.py` | gates and benchmarks (see each header) |
| `bench_official_suite.py` | lm-eval suite: FP16 (layer-streamed) vs `Q4_K_M` vs Stage 4 |
| `PROJECT_HANDOFF.md` | full engineering log: every measurement, gate and rejected experiment (§4–§4s) |
| `littlebit_legacy.py`, `run_qwen3_int2.py`, `cuda_unpack.cu`, `cuda_int2_*` | earlier tracks: 0.55 bpw LittleBit factorization, INT2 GPTQ (superseded) |

Checkpoints, `logs/`, `kv_cache/` and `calib_cache/` are gitignored. The numbers above come from runs recorded in `PROJECT_HANDOFF.md`.

## Honest limitations
- **One model, one machine class.** The engine targets Qwen3-8B's shapes (36 layers, GQA 32/8, head_dim 128) on an Ampere `sm_86` GPU with ~4 GB, a CPU with AVX-512, and Windows/MSVC. It is not a general multi-architecture runtime and does not replace llama.cpp.
- **Single user, batch 1.** One request runs at a time (a second gets HTTP 409). The server binds to localhost with no authentication or CORS.
- **Quantization error is real.** Mean KL 0.035 vs FP16 and code PPL +1.95 %. On 20 MBPP / 10 GSM8K problems, Stage 4 scored 11/20 / 8/10 vs FP16's 11/20 / 10/10.
- **Engine-level exactness has limits:**
  - Q8 KV vs an FP16 cache costs KL 2.9e-4.
  - Flash prefill beyond 1,024 keys differs from the FP32 path at KL 7.6e-5.
  - `top_k = 0` (pure top-p) sampling uses a tail-mass guard instead of a certificate.
  - API logprobs normalize with INT8 estimates for the unscored rows.
- **Long-context decode is bandwidth-bound:** 8.9 tok/s at 15K, set by PCIe, and prefill is slower than llama.cpp's at 2K (491 vs 898 tok/s).
- **VRAM headroom is ~95 MiB** below this GPU's spill point. Other GPU clients (browsers, games) can push it over; lower `--vram-budget-mib` if that happens.
- **No distributed weights.** You must quantize locally from `Qwen/Qwen3-8B`.
- **Benchmarks are single runs.** They were taken on a thermally variable laptop, and only same-session pairs are compared.
- **Speculative decoding helps only repetitive output.** Code edits, RAG answers and structured rewrites gain; open-ended chat drafts on < 1 % of tokens and runs within noise of plain decode (−0.7 % mean). It is off for requests with `logprobs`.

## Credits
- **Base model:** [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), Qwen Team (Apache 2.0).
- **Comparison baseline:** the official Qwen3-8B `Q4_K_M` GGUF, run with [llama.cpp](https://github.com/ggml-org/llama.cpp) via `llama-cpp-python`.
- **Benchmarks:** [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) task configs.
- **Legacy 0.55 bpw backend:** the LittleBit method by Samsung Research ([SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit), CC BY-NC 4.0) and the `LittleBitLLM/littlebit-qwen3-8b-0.55bpw` checkpoint. Weights are downloaded from the Hugging Face Hub, not bundled.
