"""
cpu_lm_head_ops.py - two-stage CPU lm_head: INT8 scout over all rows + exact FP16 re-score of a certified top set.

  Stage A (scout)  cpu_lm_head.cpp int8_gemv: per-row symmetric INT8 copy of lm_head (0.62 GB) x fp32 hidden,
                   fp32 accumulate -> approximate logits a_i for all 151,936 rows (half the bytes of the FP16 pass).
                   Scout rows are stored in token-frequency order (perm: scout row -> token id, from
                   <ckpt>/lm_head_order.safetensors, calibrate_head_order.py), so a prefix of the rows holds the
                   likely tokens (the split hook below); the logits come back in token order.
  Stage B (judge)  the K rows with the largest certified upper bound are re-scored with torch's FP16 F.linear on the
                   original FP16 rows. Gathered-row F.linear is bit-identical to the same rows of the full FP16 F.linear
                   (test_cpu_lm_head.py), so the re-scored rows carry exactly the logits of the FP16 head.
  Output           fp16 logits [.., V]: exact FP16-head values on the re-scored rows, INT8 scout values (rounded to
                   fp16) everywhere else. Inputs with more than one row use the plain FP16 head.

  Certified bound  w_i = s_i q_i + e_i exactly (e_i = INT8 rounding residual, |e_ij| <= s_i / 2). For any hidden h:
                     |z_i - a_i| <= beta_i ||h||_2,   beta_i = ||e_i||_2 + gamma (s_i ||q_i|| + ||w_i||)
                   (Cauchy-Schwarz on e_i . h, plus fp32 accumulation error of the scout and of the FP16 head,
                   gamma = D u / (1 - D u), u = 2^-24), all inflated slightly; z_i is then rounded to fp16, covered
                   by a relative margin 2^-10 in the comparison. beta is precomputed at load (one fp32 per row).
                   key_i = a_i + beta_i ||h|| >= z_i for every row; selection is by key, so UB = the largest key of
                   the rows NOT re-scored bounds every unscored exact logit.
  Certification    (set_sampling tells the head how its logits will be used; the samplers of server_littlebit.py,
                   eval_nf4.py, run_qwen3_nf4.py: repetition penalty -> temperature -> top-k -> top-p)
                   * greedy (T <= 0) / top-k sampling (0 < top_k < V): the top-k set after the repetition penalty is
                     certified when the k-th largest penalized exact logit > UB (+ margin). The penalty only lowers
                     logits (x / p for x > 0, x * p otherwise), so unscored rows stay below UB; temperature and top-p
                     act only inside the top-k set, whose members and logits are then exact -> the sampler's active
                     set, logits and probabilities are bit-identical to the FP16 head's (k = 1: the argmax), given a
                     sampler whose tie order depends only on those values (topk_canonical below; plain torch.topk
                     orders equal fp16 logits by the whole vector, for the FP16 head as much as for this one).
                   * top_k = 0 (full-vocabulary softmax, eval_nf4 / run_qwen3_nf4): an exact full softmax needs every
                     logit, so this mode is mass-guarded, not certified: the INT8-valued rows' share of the softmax
                     at the ACTUAL temperature must be <= guard (default 0.01). For those (lowest) rows that share
                     only shrinks as T drops, so this is never weaker than the former T = 1 guard.
  Escalation       if a level does not certify: re-score K = 512 -> 4,096 -> 16,384 rows (top by key), and only then
                   the full FP16 head (bit-identical output). Default sampling spec (set_sampling() with no
                   arguments): the former behaviour, mass guard at T = 1.
  Split hook       early_rows = N (with on_guess): rows [0, N) of the scout run first, on_guess(token id of their
                   argmax) is called, then the remaining rows; identical output (prep for overlapping the head with
                   the next GPU step).

  head = TwoStageCPUHead(fp16_weight, topk=512, order=perm)   # keeps .weight (fp16) like run_qwen3_int2.CPUHeadWrapper
"""
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(CURRENT_DIR, "build_cpu_lm_head")
HEAD_ORDER_FILE = "lm_head_order.safetensors"
LADDER = (512, 4096, 16384)
REL_MARGIN = 2.0 ** -10                     # covers the fp16 rounding of the FP16 head's output (2^-11 relative)
ABS_MARGIN = 1e-5
_EXT = None


def get_head_ext():
    global _EXT
    if _EXT is None:
        os.makedirs(BUILD_DIR, exist_ok=True)
        _EXT = load(name="cpu_lm_head_ext", sources=[os.path.join(CURRENT_DIR, "cpu_lm_head.cpp")],
                    build_directory=BUILD_DIR, extra_cflags=["/O2", "/openmp"], verbose=False)
    return _EXT


@torch.no_grad()
def topk_canonical(x, k):
    """x [1, V] float -> (vals, idx) [1, k]: the k largest with ties broken by the lowest token id, ordered by (value
    desc, id asc). torch.topk's order (and, at the k-th value, its choice) among equal values depends on the whole
    vector; this result depends only on the values >= the k-th largest. fp16 logits tie often, so a sampler that
    must be reproducible (server_littlebit.sample, the certified head's bit-identity) uses this."""
    kth = torch.topk(x, k, dim=-1).values[..., -1:]
    gt = (x[0] > kth[0]).nonzero()[:, 0]
    eq = (x[0] == kth[0]).nonzero()[:, 0][: k - gt.numel()]       # nonzero is in ascending id order
    idx = torch.sort(torch.cat([gt, eq])).values                    # id asc ...
    vals = x[0, idx]
    o = torch.sort(vals, descending=True, stable=True).indices      # ... then value desc (stable keeps id asc)
    return vals[o][None], idx[o][None]


def load_head_order(checkpoint_dir):
    """perm int64 [V] (scout row -> token id, most frequent first) or None."""
    path = os.path.join(checkpoint_dir, HEAD_ORDER_FILE)
    if not os.path.exists(path):
        return None
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        return f.get_tensor("perm").long()


@torch.no_grad()
def quantize_rows_int8(weight, chunk=1024, order=None):
    """Per-row symmetric INT8: scale = max|w| / 127, q = round(w / scale), rows taken in `order` (scout row j = token
    order[j]; None = identity). Also the certified error coefficient beta [V] (see the module docstring).
    weight fp16 [V, D] (CPU). Small chunks: the fp32 temporaries stay cached by the CPU allocator."""
    v, d = weight.shape
    u = 2.0 ** -24
    gamma = d * u / (1 - d * u)
    q = torch.empty(v, d, dtype=torch.int8)
    scale = torch.empty(v, dtype=torch.float32)
    beta = torch.empty(v, dtype=torch.float32)
    for s in range(0, v, chunk):
        w = (weight[s:s + chunk] if order is None else weight.index_select(0, order[s:s + chunk])).float()
        sc = w.abs().amax(dim=1) / 127.0
        sc = torch.where(sc > 0, sc, torch.ones_like(sc))
        qq = torch.round(w / sc[:, None]).clamp_(-127, 127)
        e = w - sc[:, None] * qq
        # fp32 evaluation of e and of the norms: inflated by 1e-3 relative + 1e-3 * s absolute (rounding slack)
        b = e.norm(dim=1) * (1 + 1e-3) + 1e-3 * sc + gamma * (sc * qq.norm(dim=1) + w.norm(dim=1)) * (1 + 1e-3)
        q[s:s + chunk] = qq.to(torch.int8)
        scale[s:s + chunk] = sc
        beta[s:s + chunk] = b
    return q, scale, beta


class TwoStageCPUHead(nn.Module):
    """INT8 scout + certified exact FP16 re-score. Drop-in for run_qwen3_int2.CPUHeadWrapper."""

    def __init__(self, weight, topk=512, guard=None, threads=None, isa=-1, prefetch=0, order=None, ladder=None):
        super().__init__()
        self.weight = nn.Parameter(weight.cpu().to(torch.float16).contiguous(), requires_grad=False)
        self.ext = get_head_ext()
        self.features = self.ext.cpu_features()
        v = self.weight.shape[0]
        if order is not None:
            order = order.long().cpu()
            assert order.numel() == v and torch.equal(torch.sort(order).values, torch.arange(v)), "order: a permutation"
        self.perm = order if order is not None else torch.arange(v)           # scout row -> token id
        self.inv_perm = torch.empty(v, dtype=torch.long)                      # token id -> scout row
        self.inv_perm[self.perm] = torch.arange(v)
        self.perm32 = self.perm.to(torch.int32) if order is not None else None
        self.ordered = order is not None
        t0 = time.perf_counter()
        self.q, self.scale, self.beta = quantize_rows_int8(self.weight.data, order=order)
        self.quantize_s = time.perf_counter() - t0
        # physical cores (torch's default intra-op count): hyper-threads only add contention on the memory bus
        self.threads = int(threads) if threads else torch.get_num_threads()
        self.isa, self.prefetch = int(isa), int(prefetch)
        self.topk = int(topk)
        self._ladder = tuple(ladder) if ladder else LADDER    # escalation sizes after the first level (topk)
        self.guard = guard                                    # mass mode: None = never escalate; < 0 = always full
        self.last_tail, self.last_level, self.last_ub = 0.0, 0, float("-inf")
        self.approx = torch.empty(v, dtype=torch.float32)     # scout values, scout-row order
        self.key = torch.empty(v, dtype=torch.float32)        # certified upper bounds, scout-row order
        self.idx = torch.empty(self.topk, dtype=torch.long)   # scout rows re-scored at the first level
        self._mark = torch.zeros(v, dtype=torch.bool)
        self.pinned = torch.cuda.is_available()
        self.out16 = torch.empty(v, dtype=torch.float16, pin_memory=self.pinned)
        self.h_cpu = torch.empty(1, weight.shape[1], dtype=torch.float16, pin_memory=self.pinned)
        self.copied = torch.cuda.Event() if self.pinned else None
        # called right after the hidden state reached the CPU, before the ~17 ms CPU GEMV: the pinned-RAM KV cache
        # queues the next step's first two layer copies there (the GPU is idle and its single copy engine free)
        self.after_d2h = None
        # split hook (prep for overlapping the head with the next GPU step): 0 = one fused scout call
        self.early_rows, self.on_guess, self.last_guess = 0, None, None
        self.set_sampling()
        self.reset_stats()

    # ---- how the logits will be used ----
    def set_sampling(self, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0, seen=None):
        """Sampler of the caller: repetition penalty (on tokens where seen [V] bool, CPU, is True) -> temperature
        (<= 0: greedy) -> top-k (0 / >= V: off) -> top-p. No arguments: the default mass guard at T = 1."""
        v = self.weight.shape[0]
        if seen is not None:
            assert seen.device.type == "cpu" and seen.dtype == torch.bool and seen.numel() == v, "seen: CPU bool [V]"
            seen = seen.reshape(-1)
        if temperature is None or temperature <= 0:
            k = 1
        elif top_k and 0 < top_k < v:
            k = int(top_k)
        else:
            k = 0
        self.spec = {"k": k, "inv_t": 1.0 / temperature if k == 0 else 1.0,
                     "penalty": float(repetition_penalty or 1.0), "seen": seen, "top_p": top_p}

    def mode_name(self):
        k = self.spec["k"]
        return "greedy" if k == 1 else (f"top-{k}" if k else f"mass(T={1 / self.spec['inv_t']:g})")

    # ---- Stage A ----
    def scout(self, h16, k=0, out16=None, row_start=0):
        """Stage A for one fp16 hidden row [1, D] (CPU): approximate logits (scout-row order) into self.approx,
        certified keys into self.key, with k > 0 the k scout rows with the largest key; out16 gets the fp16 rounding
        in token order. Returns approx, idx (scout rows), (max(approx), S, S outside idx, UB) where S are the sums
        exp((approx - max) / T) at the current spec's temperature and UB the largest key outside idx."""
        if k and self.idx.numel() != k:
            self.idx = torch.empty(k, dtype=torch.long)
        hf = h16.reshape(-1).float()
        hn = float(torch.linalg.vector_norm(hf, dtype=torch.float64)) * (1 + 1e-6)
        res = self.ext.int8_gemv(self.q, self.scale, hf, self.approx, k, self.idx, out16, self.isa, self.threads,
                                 self.prefetch, self.beta, hn, self.key, self.perm32, self.spec["inv_t"], row_start)
        return self.approx, (self.idx if k else None), res

    def approx_tokens(self):
        """The last scout's approximate logits in token order."""
        return self.approx[self.inv_perm]

    def guess(self, h16, n_rows):
        """Split hook, first half: scout rows [0, n_rows) only; token id of their argmax (lowest row on ties)."""
        r, _ = self.ext.int8_rows(self.q, self.scale, h16.reshape(-1).float(), self.approx, 0, n_rows, self.isa,
                                  self.threads)
        return int(self.perm[int(r)])

    # ---- certification ----
    def _penalized(self, exact, ids):
        vals = exact.float()
        sp = self.spec
        if sp["penalty"] != 1.0 and sp["seen"] is not None:
            p = sp["penalty"]
            vals = torch.where(sp["seen"][ids], torch.where(vals > 0, vals / p, vals * p), vals)
        return vals

    def _tail(self, exact, gm, tail):
        if self.spec["k"] != 0:                               # certified modes never look at the mass
            return 0.0
        s_k = (exact.double() - gm).mul_(self.spec["inv_t"]).exp_().sum().item()
        return tail / (tail + s_k) if tail + s_k > 0 else 0.0

    def _certified(self, exact, ids, ub, frac):
        k = self.spec["k"]
        if k == 0:                                            # mass guard at the sampler's temperature
            return self.guard is None or frac <= self.guard
        if ub == float("-inf"):
            return True
        vals = self._penalized(exact, ids)
        if vals.numel() < k:
            return False
        tk = float(vals.max()) if k == 1 else float(vals.topk(k).values[-1])
        return tk > ub + abs(ub) * REL_MARGIN + ABS_MARGIN

    def _rescore(self, h16, idx, gm, tail, ub, approx, key, out16):
        """Certification of one row: exact FP16 re-score of the scout rows idx, escalation along the ladder until the
        sampler's decision is certified (else the full FP16 head); the exact rows go into out16 (token order).
        out16 None (greedy only): no logits, the token is the argmax. Returns (level, full, token or None)."""
        levels = self.levels
        rows = idx
        ids = self.perm[rows]
        exact = F.linear(h16, self.weight.index_select(0, ids))[0]   # bit-identical to the FP16 head's rows
        frac = self._tail(exact, gm, tail)
        force_full = self.guard is not None and self.guard < 0
        level, full = 0, force_full
        while not full and not self._certified(exact, ids, ub, frac):
            level += 1
            if level >= len(levels) or levels[level] >= self.weight.shape[0]:
                full = True
                break
            kk = levels[level]
            top = torch.empty(kk, dtype=torch.long)
            ub = self.ext.select_topk(key, kk, top, self.threads)
            self._mark[rows] = True
            extra = top[~self._mark[top]]
            self._mark[rows] = False
            if extra.numel():
                if self.spec["k"] == 0:
                    tail = max(tail - self.ext.expsum_t(approx[extra].contiguous(), gm, self.spec["inv_t"]), 0.0)
                eids = self.perm[extra]
                exact = torch.cat([exact, F.linear(h16, self.weight.index_select(0, eids))[0]])
                rows, ids = torch.cat([rows, extra]), torch.cat([ids, eids])
                frac = self._tail(exact, gm, tail)
        token = None
        if full:
            level = len(levels)
            logits = F.linear(h16, self.weight)[0]            # full FP16 head (bit-identical)
            if out16 is not None:
                out16.copy_(logits)
            else:
                token = int(torch.argmax(self._penalized(logits, slice(None))))
        elif out16 is not None:
            out16.index_copy_(0, ids, exact)
        else:                                                 # greedy without logits: argmax of the certified rows
            vals = self._penalized(exact, ids)                # (after the repetition penalty, as the sampler; lowest
            token = int(ids[vals == vals.max()].min())        # token id on ties, as argmax over the logits)
        self.last_tail, self.last_level, self.last_ub = frac, level, ub
        return level, full, token

    def _batch_buffers(self, m):
        v, d = self.weight.shape
        if getattr(self, "_bq", 0) < m:
            self._bq = m
            self.h_cpu_b = torch.empty(m, d, dtype=torch.float16, pin_memory=self.pinned)
            self.out16_b = torch.empty(m, v, dtype=torch.float16, pin_memory=self.pinned)
            self.approx_b = torch.empty(m, v, dtype=torch.float32)
            self.key_b = torch.empty(m, v, dtype=torch.float32)
            self.copied_b = torch.cuda.Event() if self.pinned else None

    @torch.no_grad()
    def forward_batch(self, hidden_states, after_d2h=None, logits=True, extra_seen=None):
        """Logits for M <= 8 hidden rows [M, D] (the verify of drafted tokens): the INT8 scout streams its weights
        once for all rows (int8_gemv_batch), then each row is certified as in forward(). Row m of the result is
        bit-identical to forward(hidden_states[m]) under the same sampling spec. Returns [M, V] fp16 on the input's
        device. after_d2h: called once the rows reached the CPU (as self.after_d2h in forward).
        logits=False (greedy spec only): no fp16 logits and no softmax sums; returns the M certified argmax token ids
        (a list), each equal to argmax(forward(row m)) after the repetition penalty.
        extra_seen (verify of drafted tokens under a repetition penalty): row m is certified with the penalty set the
        sequential decode would hold there, the spec's `seen` plus extra_seen[:m]."""
        dev = hidden_states.device
        m = hidden_states.shape[0]
        assert hidden_states.dim() == 2 and 1 <= m <= 8, "hidden_states: [M <= 8, D]"
        self._batch_buffers(m)
        t0 = time.perf_counter()
        if self.copied_b is not None:
            self.copied_b.synchronize()
        h16 = self.h_cpu_b[:m]
        h16.copy_(hidden_states)                              # D2H (synchronous for the default stream)
        if after_d2h is not None:
            after_d2h()
        t1 = time.perf_counter()
        k = self.levels[0]
        if getattr(self, "_bidx", None) is None or self._bidx.shape != (8, k):
            self._bidx = torch.empty(8, k, dtype=torch.long)
        hf = h16.float()
        hn = [float(torch.linalg.vector_norm(hf[i], dtype=torch.float64)) * (1 + 1e-6) for i in range(m)]
        if not logits:
            assert self.spec["k"] == 1, "logits=False needs the greedy spec (set_sampling(temperature=0))"
        res = self.ext.int8_gemv_batch(self.q, self.scale, hf, self.approx_b, k, self._bidx,
                                       self.out16_b if logits else None, self.isa, self.threads, self.beta, hn,
                                       self.key_b, self.perm32, self.spec["inv_t"], self.spec["k"] == 0)
        t3 = time.perf_counter()
        st = self.stats
        tokens = []
        seen0 = self.spec["seen"]
        grow = extra_seen is not None and seen0 is not None and self.spec["penalty"] != 1.0
        try:
            for i in range(m):
                if grow and i > 0:
                    if i == 1:
                        self.spec["seen"] = seen0.clone()
                    self.spec["seen"][int(extra_seen[i - 1])] = True
                gm, _, tail, ub = res[4 * i: 4 * i + 4]
                level, full, tok = self._rescore(h16[i:i + 1], self._bidx[i], gm, tail, ub, self.approx_b[i],
                                                 self.key_b[i], self.out16_b[i] if logits else None)
                tokens.append(tok)
                st["calls"] += 1
                st["fallbacks"] += int(full)
                name = "full" if full else str(self.levels[level])
                st["levels"][name] = st["levels"].get(name, 0) + 1
        finally:
            self.spec["seen"] = seen0
        t4 = time.perf_counter()
        if not logits:
            out = tokens
        elif dev.type == "cuda":
            out = torch.empty(m, self.out16_b.shape[1], dtype=torch.float16, device=dev)
            out.copy_(self.out16_b[:m], non_blocking=self.pinned)
            if self.copied_b is not None:
                self.copied_b.record()
        else:
            out = self.out16_b[:m].clone()
        st["batches"] = st.get("batches", 0) + 1
        st["d2h_ms"] += (t1 - t0) * 1e3
        st["scout_ms"] += (t3 - t1) * 1e3
        st["rescore_ms"] += (t4 - t3) * 1e3
        st["total_ms"] += (time.perf_counter() - t0) * 1e3
        return out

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
        row_start = 0
        if self.early_rows > 0:                               # split hook: early argmax guess, then the rest
            self.last_guess = self.guess(h16, self.early_rows)
            if self.on_guess is not None:
                self.on_guess(self.last_guess)
            row_start = self.early_rows
        levels = self.levels
        _, idx, (gm, _, tail, ub) = self.scout(h16, levels[0], self.out16, row_start)
        t3 = time.perf_counter()
        level, full, _ = self._rescore(h16, idx, gm, tail, ub, self.approx, self.key, self.out16)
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
        st["fallbacks"] += int(full)
        name = "full" if full else str(levels[level])
        st["levels"][name] = st["levels"].get(name, 0) + 1
        st["d2h_ms"] += (t1 - t0) * 1e3
        st["scout_ms"] += (t3 - t1) * 1e3
        st["rescore_ms"] += (t4 - t3) * 1e3
        st["total_ms"] += (time.perf_counter() - t0) * 1e3
        return out.view(*lead, -1)

    COUNTS = ("calls", "fallbacks", "levels")

    def reset_stats(self):
        self.stats = {"calls": 0, "fallbacks": 0, "levels": {},
                      "d2h_ms": 0.0, "scout_ms": 0.0, "rescore_ms": 0.0, "total_ms": 0.0}

    def mean_stats(self):
        n = max(self.stats["calls"], 1)
        return {k: (v / n if k not in self.COUNTS else v) for k, v in self.stats.items()}

    @property
    def levels(self):
        """Re-scored row counts tried in order: topk, then the larger ladder sizes (then the full FP16 head)."""
        return (self.topk,) + tuple(k for k in self._ladder if k > self.topk)

    def level_names(self):
        return [str(k) for k in self.levels] + ["full"]

    def ram_bytes(self):
        return self.weight.numel() * 2 + self.q.numel() + self.scale.numel() * 4 + self.beta.numel() * 4
