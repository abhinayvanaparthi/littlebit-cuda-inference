# Little Bit — Workspace Rules
- Hardware: RTX 3050 Ti (4.0 GB VRAM ceiling), i5-11th Gen, 16 GB RAM, Windows/PowerShell.
- Branch: work on `feat/int2-group-scales`. Never commit `./qwen3-8b-int2-stage*` checkpoints (already gitignored), and never run `git push` without asking.
- Always run Python/CUDA scripts via `.\run_with_msvc.bat <script.py>` (initializes VS 2022 x64 MSVC for JIT CUDA builds).
- Active checkpoint: `./qwen3-8b-nf4-hadamard/` (Stage 4: randomized Hadamard + NF4 `G=128`), run by `run_qwen3_nf4.py` / `eval_nf4.py`; 3.51 GB peak VRAM. Decode = CUDA graph + static KV cache (`--max-cache-len 1024` default: 2048 spills to WDDM shared memory on long prompts) = 17.3 tok/s with the FP16 CPU `lm_head`; + two-stage CPU `lm_head` (INT8 scout, exact FP16 re-score of the top `--head-topk 512`, full-FP16 fallback above `--head-guard 0.01`) = 23.8 tok/s pure decode, 18.7–21.6 tok/s chat. A/B fallbacks: `--no-cuda-graph`, `--fp16-head`. Stage 3 (`./qwen3-8b-int2-stage3/`, `run_qwen3_int2.py`, 7.71 tok/s) is the previous baseline.
- Parity bar for any speed change: greedy 3 × 300 token-for-token + teacher-forced/held-out top-p checks (`bench_nf4_graph.py`, `bench_nf4_head.py`).
- Core rule: no accuracy or runtime speed regressions. Upfront calibration and rewrites are fine.
- Execution order: Phase 1 (Lossless Speed) -> Phase 2 (Accuracy/Representation) -> Phase 3 (Web UI).
- Keep terminal output short: pipe long logs through `| Select-Object -Last 30`.
- Full architecture, history, and roadmap live in `PROJECT_HANDOFF.md`. Read it only when starting a new phase or when you need architectural context, and update its Completed/Next section before a session ends.
