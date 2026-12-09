"""
cpu_lm_head_ops.py - two-stage CPU lm_head: INT8 scout over all rows + exact FP16 re-score of the top-K.

  Stage A (scout)  cpu_lm_head.cpp int8_gemv: per-row symmetric INT8 copy of lm_head (0.62 GB) x fp32 hidden,
                   fp32 accumulate -> approximate logits for all 151,936 rows (half the bytes of the FP16 pass).
  Stage B (judge)  top-K rows by approximate logit are re-scored with torch's FP16 F.linear on the original FP16
                   rows. Gathered-row F.linear is bit-identical to the same rows of the full FP16 F.linear
                   (checked in test_cpu_lm_head.py), so the K winners carry exactly the logits of the FP16 head.
  Output           fp16 logits [.., V]: exact FP16-head values on the K re-scored rows, INT8 scout values
                   (rounded to fp16) everywhere else. Inputs with more than one row (the eager path's full-prompt
                   prefill) use the plain FP16 head.
  Guard            tail = softmax mass (T = 1, scout values for the rows not re-scored, exact values for the K) of
                   the rows that were not re-scored. If tail > guard, the token falls back to the full FP16 head
                   (bit-identical output). Below it, the rows that still carry INT8 values hold < guard of the
                   probability mass together (at T = 1; less at T < 1), so each of them has probability < guard
                   and they move the softmax normalizer by < guard; every row above that carries its exact logit.

  head = TwoStageCPUHead(fp16_weight, topk=512)   # keeps .weight (fp16) like run_qwen3_int2.CPUHeadWrapper
"""
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(CURRENT_DIR, "build_cpu_lm_head")
_EXT = None


def get_head_ext():
    global _EXT
    if _EXT is None:
        os.makedirs(BUILD_DIR, exist_ok=True)
        _EXT = load(name="cpu_lm_head_ext", sources=[os.path.join(CURRENT_DIR, "cpu_lm_head.cpp")],
                    build_directory=BUILD_DIR, extra_cflags=["/O2", "/openmp"], verbose=False)
    return _EXT


@torch.no_grad()
def quantize_rows_int8(weight, chunk=1024):
    """Per-row symmetric INT8: scale = max|w| / 127, q = round(w / scale). weight fp16 [V, D] (CPU).
    Small chunks: the fp32 temporaries stay cached by the CPU allocator (8192 rows kept ~0.45 GiB more RAM)."""
    v, d = weight.shape
    q = torch.empty(v, d, dtype=torch.int8)
    scale = torch.empty(v, dtype=torch.float32)
    for s in range(0, v, chunk):
        w = weight[s:s + chunk].float()
        sc = w.abs().amax(dim=1) / 127.0
        sc = torch.where(sc > 0, sc, torch.ones_like(sc))
        q[s:s + chunk] = torch.round(w / sc[:, None]).clamp_(-127, 127).to(torch.int8)
        scale[s:s + chunk] = sc
    return q, scale


class TwoStageCPUHead(nn.Module):
    """INT8 scout + exact FP16 top-K re-score. Drop-in for run_qwen3_int2.CPUHeadWrapper."""

    def __init__(self, weight, topk=512, guard=None, threads=None, isa=-1, prefetch=0):
        super().__init__()
        self.weight = nn.Parameter(weight.cpu().to(torch.float16).contiguous(), requires_grad=False)
        self.ext = get_head_ext()
        self.features = self.ext.cpu_features()
        t0 = time.perf_counter()
        self.q, self.scale = quantize_rows_int8(self.weight.data)
        self.quantize_s = time.perf_counter() - t0
        # physical cores (torch's default intra-op count): hyper-threads only add contention on the memory bus
        self.threads = int(threads) if threads else torch.get_num_threads()
        self.isa, self.prefetch = int(isa), int(prefetch)
        self.topk = int(topk)
        self.guard = guard                                    # None: never fall back (tail mass still measured)
        self.last_tail = 0.0
        v = self.weight.shape[0]
        self.approx = torch.empty(v, dtype=torch.float32)
        self.idx = torch.empty(self.topk, dtype=torch.long)
        self.pinned = torch.cuda.is_available()
        self.out16 = torch.empty(v, dtype=torch.float16, pin_memory=self.pinned)
        self.h_cpu = torch.empty(1, weight.shape[1], dtype=torch.float16, pin_memory=self.pinned)
        self.copied = torch.cuda.Event() if self.pinned else None
        # called right after the hidden state reached the CPU, before the ~17 ms CPU GEMV: the pinned-RAM KV cache
        # queues the next step's first two layer copies there (the GPU is idle and its single copy engine free)
        self.after_d2h = None
        self.stats = {"calls": 0, "fallbacks": 0, "d2h_ms": 0.0, "scout_ms": 0.0, "rescore_ms": 0.0, "total_ms": 0.0}

    def scout(self, h16, k=0, out16=None):
        """Stage A: approximate logits fp32 [V] for one fp16 hidden row [1, D] (CPU); with k > 0 also the indices
        of the k largest (unordered, selected inside the GEMV threads); out16 gets the fp16 rounding.
        Returns approx, idx, (max(approx), sum exp(approx - max), the part of that sum outside idx)."""
        if k and self.idx.numel() != k:
            self.idx = torch.empty(k, dtype=torch.long)
        norm = self.ext.int8_gemv(self.q, self.scale, h16.reshape(-1).float(), self.approx, k, self.idx, out16,
                                  self.isa, self.threads, self.prefetch)
        return self.approx, (self.idx if k else None), norm

    @torch.no_grad()
    def forward(self, hidden_states):
        dev = hidden_states.device
        lead = hidden_states.shape[:-1]
        if hidden_states[..., 0].numel() != 1:               # multi-row (eager full-prompt prefill): FP16 head
            return F.linear(hidden_states.cpu().to(torch.float16), self.weight).to(dev)
        t0 = time.perf_counter()
        if self.copied is not None:
            self.copied.synchronize()                         # previous H2D of out16 / D2H into h_cpu finished
        h16 = self.h_cpu
        h16.copy_(hidden_states.reshape(1, -1))               # D2H (synchronous for the default stream)
        if self.after_d2h is not None:
            self.after_d2h()
        t1 = time.perf_counter()
        approx, idx, (mx, _, s_tail) = self.scout(h16, self.topk, self.out16)   # Stage A + top-K + fp16 copy
        t3 = time.perf_counter()
        exact = F.linear(h16, self.weight.index_select(0, idx))[0]   # bit-identical to the FP16 head's rows
        # tail mass: softmax (T = 1) share of the rows not re-scored (s_tail from the kernel; K-element ops here)
        s_k = (exact.double() - mx).exp_().sum().item()
        self.last_tail = s_tail / (s_tail + s_k)
        fallback = self.guard is not None and self.last_tail > self.guard
        if fallback:
            self.out16.copy_(F.linear(h16, self.weight)[0])   # full FP16 head
        else:
            self.out16.index_copy_(0, idx, exact)
        t4 = time.perf_counter()
        if dev.type == "cuda":
            out = torch.empty(self.out16.shape, dtype=torch.float16, device=dev)
            out.copy_(self.out16, non_blocking=self.pinned)
            if self.copied is not None:
                self.copied.record()
        else:
            out = self.out16.clone()
        st = self.stats
        st["calls"] += 1
        st["fallbacks"] += int(fallback)
        st["d2h_ms"] += (t1 - t0) * 1e3
        st["scout_ms"] += (t3 - t1) * 1e3
        st["rescore_ms"] += (t4 - t3) * 1e3
        st["total_ms"] += (time.perf_counter() - t0) * 1e3
        return out.view(*lead, -1)

    def reset_stats(self):
        for k in self.stats:
            self.stats[k] = 0 if k in ("calls", "fallbacks") else 0.0

    def mean_stats(self):
        n = max(self.stats["calls"], 1)
        return {k: (v / n if k not in ("calls", "fallbacks") else v) for k, v in self.stats.items()}

    def ram_bytes(self):
        return self.weight.numel() * 2 + self.q.numel() + self.scale.numel() * 4
