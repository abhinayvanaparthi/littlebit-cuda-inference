"""
shootout_kv_q4.py - Phase 1 of the 4-bit KV cache upgrade: full-36-layer Python accuracy shootout of rotated
non-uniform 4-bit KV formats against the current Q8 cache. Stage 4 weights untouched; nothing in the runtime changes.

RESULT (2026-12-10): NEGATIVE - no sub-8-bit KV format is built; the Q8 cache stays (PROJECT_HANDOFF.md section 4g).
Every 4-bit recipe sits at the 16-level scalar limit (~20.3 dB SQNR, uniform over all layers, K and V) and lands
at held-out KL 1.2e-2 - 2.7e-2 vs Q8 (gate 3e-3), top-1 ~96 % (gate 98.5 %); keys cause ~80 % of it. Only
kv/lm128b6lsrsqa/lm128b5lsrsqa (K6 V5 + calibrated transform, 50.6 KiB/token) passed, on 8 passages, and it nets
only ~750 tokens over Q8 at 2,560 after its ~18 MiB of 128x128 matrices - rejected for zero-degradation + complexity.

Simulator (SimKVDecoder): the Stage 4 modules, run through a copy of NF4Decoder._prefill_static / _attend_q8 (same
chunks, query blocks, per-head split, math SDPA in fp32) where every layer's K and V go through a codec:
  fp16   plain FP16 slots
  q8     the current format, bit-exact PyTorch copy of kv_store_q8 (keys H128 (k - center), values raw; INT8 +
         fp16 scale per (kv head, slot)). The "q8sim" config vs the real decoder checks the harness.
  q4     rotated 4-bit: keys y = R (k - center), values y = R v, R = H128 [diag(signs)]; 16-level codebook, packed
         2 codes / byte, fp16 scale per head (128) or per 32 coordinates. Attention uses q' = R q (scores exact)
         and o = R^T o' on the fp32 output before o_proj (Attn (V R^T) R = Attn V): no weight changes.
Q4 recipe string <codebook><group>[ls][rs]:
  lm128 / lm32   Lloyd-Max for one coordinate of a uniform unit vector in d = 128 / 32 dims, scaled by sqrt(d)
                 (density ~ (1 - u^2)^((d-3)/2)); fp16 scale = ||x_group|| / sqrt(d)   (TurboQuant-MSE style)
  nf4_128 / nf4_32  the checkpoint's NF4 LUT; fp16 scale = max |x_group|
  ls             least-squares rescale after coding: s = <x, c> / <c, c> (same storage, free at decode)
  rs             random +-1 signs before the Hadamard (per layer and K / V; randomized Hadamard)
  b5 / b6 ...    bit width (default 4; 2^b-level codebook, codes unpacked one per byte in the simulator)
  vc             subtract a calibrated per-head value center (logs/kvq4_v_center.pt), added back after attention
  qa / qd        calibrated error-shaping transform A = M^1/4 Sx^-1/2, M = Sx^1/2 Sw Sx^1/2 (full / diagonal; keys:
                 w = queries, q' = A^-T q; values: w = o_proj columns, o = A^-1 o'), exact in math; logs/kvq4_stats.pt
Configs: q8 (real NF4Decoder, the reference), fp16kv (real, held-out only), q8sim, fp16sim, all/<r> (36 x Q4),
hyb/<r> (Q8 layers 0, 1, 34, 35 + 32 x Q4), k8v4/<r> (Q8 keys, Q4 values), k4v8/<r>, one/<layer>/<r> (Q4 in one
layer only: blame sweep), q8L/<l1,l2>/<r> (listed layers Q8), q8LK/<layers>/<r> (listed Q8, else K8 V4),
kv/<K recipe>/<V recipe>, kvL/<q8 layers>/<K recipe>/<V recipe>.

Stages (resumable; hidden states in logs/kvq4_cache/, results in logs/shootout_kv_q4.json):
  heldout  32 x 512 held-out passages (chat / code / math / prose); per-layer K / V SQNR of the codec
  long     the held-out passages of each domain concatenated: 4 x 4096 tokens (KL by position bucket)
  niah     needle in a haystack, wikitext-test haystack ~3,800 tokens, 10 depths: single needle + multi-key
           (4 distractor needles); greedy 24 tokens, exact number match
  tasks    MBPP 20 + GSM8K 10 greedy, enable_thinking=False (the eval_tasks_fp16_vs_nf4.py problems / scoring);
           "q8" reuses the real-decoder answers stored in logs/eval_tasks.json
  score    (automatic) frees the model, fp32 lm_head on the GPU: KL(q8 || x) at T = 1 / 0.7, top-1 agreement, PPL

Run:  .\\run_with_msvc.bat shootout_kv_q4.py --configs q8 fp16kv q8sim all/lm128 all/nf4_128 --stages heldout long
      .\\run_with_msvc.bat shootout_kv_q4.py --report
"""
import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

from bench_fp16_vs_nf4 import logits_fp32
from calib_dataset import _wikitext_articles, load_calibration
from cuda_decode_attn_ops import dequantize_kv, fwht128, prep_keys_ref, quantize_kv_ref
from cuda_nf4_hadamard_ops import NF4HadamardLinear
from run_qwen3_nf4 import CUDA_DEVICE, DEFAULT_CKPT, NF4Decoder, load_nf4_model

OUT = "logs/shootout_kv_q4"
CACHE = "logs/kvq4_cache"
HYB_Q8_LAYERS = (0, 1, 34, 35)
DOMAINS = ("chat", "code", "math", "prose")
GATE_KL, GATE_TOP1 = 3e-3, 98.5


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.out.flush()


# ---------------------------------------------------------------------------------------------- codebooks
def lloyd_max_sphere(d, levels=16, grid=400001, iters=5000):
    """16-level Lloyd-Max quantizer for z = sqrt(d) u, u one coordinate of a uniform unit vector in R^d
    (density ~ (1 - u^2)^((d - 3) / 2)). Returns (levels ascending, MSE per coordinate of z)."""
    u = np.linspace(-1.0, 1.0, grid)[1:-1]
    w = np.exp((d - 3) / 2.0 * np.log1p(-u * u))
    w /= w.sum()
    z = u * math.sqrt(d)
    cdf = np.cumsum(w)
    c = np.interp((np.arange(levels) + 0.5) / levels, cdf, z)
    for _ in range(iters):
        idx = np.searchsorted((c[1:] + c[:-1]) / 2, z)
        c_new = np.bincount(idx, w * z, levels) / np.bincount(idx, w, levels)
        done = np.abs(c_new - c).max() < 1e-12
        c = c_new
        if done:
            break
    c = (c - c[::-1]) / 2                                     # exact symmetry
    idx = np.searchsorted((c[1:] + c[:-1]) / 2, z)
    return c, float((w * (z - c[idx]) ** 2).sum())


class Recipe:
    def __init__(self, s):
        m = re.fullmatch(r"(lm|nf4)_?(128|32)(?:b([2-8]))?(ls)?(rs)?(vc)?(qa|qd)?", s)
        assert m, f"bad Q4 recipe {s!r}"
        self.name, self.cb, self.group = s, m.group(1), int(m.group(2))
        self.bits = int(m.group(3) or 4)
        assert self.cb == "lm" or self.bits == 4, "NF4 is 4-bit only"
        self.ls, self.rs, self.vc, self.xf = bool(m.group(4)), bool(m.group(5)), bool(m.group(6)), m.group(7)

    def bytes_per_head(self):
        return 128 * self.bits // 8 + 2 * (128 // self.group)


CODEBOOKS = {}


def codebook(cb, group, nf4_lut, bits=4):
    key = (cb, group, bits)
    if key not in CODEBOOKS:
        if cb == "nf4":
            lut = nf4_lut.float().sort().values
        else:
            c, mse = lloyd_max_sphere(group, levels=2 ** bits)
            lut = torch.tensor(c, dtype=torch.float32)
            print(f"[codebook] Lloyd-Max d={group} {bits}-bit: MSE/coord {mse:.5f} ({-10 * math.log10(mse):.2f} dB); levels "
                  + " ".join(f"{x:+.4f}" for x in c[len(c) // 2:][:8]))
        lut = lut.to(CUDA_DEVICE)
        CODEBOOKS[key] = (lut, ((lut[1:] + lut[:-1]) / 2).contiguous(), lut.abs().max())
    return CODEBOOKS[key]


# ---------------------------------------------------------------------------------------------- KV codecs
class KVTensor:
    """One layer's K or V slots in one format. Values are kept in the codec's domain: load() returns that domain
    (fp32), q_in() maps queries into it (keys), out() maps an attention output back (values)."""

    def __init__(self, kind, is_key, n_kv, C, center=None, signs=None, nf4_lut=None, xform=None):
        self.kind, self.is_key, self.C = kind, is_key, C
        self.center, self.signs = center, None
        self.tf = self.tb = None              # calibrated transform: y = tf x; keys q' = tb q, values o = tb o'
        self.packed = True
        self.track = False
        self.err = torch.zeros((), dtype=torch.float64, device=CUDA_DEVICE)
        self.ref = torch.zeros((), dtype=torch.float64, device=CUDA_DEVICE)
        dev = CUDA_DEVICE
        if kind == "fp16":
            self.rot = False
            self.buf = torch.zeros(1, n_kv, C, 128, dtype=torch.float16, device=dev)
        elif kind == "q8":
            self.rot = is_key                                  # current format: keys H128 (k - center), values raw
            self.q = torch.zeros(1, n_kv, C, 128, dtype=torch.int8, device=dev)
            self.s = torch.zeros(1, n_kv, C, dtype=torch.float16, device=dev)
        else:
            r = kind
            self.rot = True
            self.signs = signs if r.rs else None
            if not is_key and not r.vc:
                self.center = None
            self.lut, self.bnd, self.lmax = codebook(r.cb, r.group, nf4_lut, r.bits)
            if r.xf:
                self.tf, self.tb = xform(r.xf, is_key, r.vc)
            self.packed = r.bits == 4                 # other widths: one code per byte (simulation only)
            self.p = torch.zeros(1, n_kv, C, 64 if self.packed else 128, dtype=torch.uint8, device=dev)
            self.s = torch.zeros(1, n_kv, C, 128 // r.group, dtype=torch.float16, device=dev)

    def nbytes(self):
        return sum(t.nbytes for t in (getattr(self, n, None) for n in ("buf", "q", "p", "s")) if t is not None)

    def _domain(self, x):
        """x [1, kv, n, 128] fp16 -> fp32 values that get quantized."""
        y = x.float()
        if self.center is not None:
            y = y - self.center.view(1, -1, 1, 128)
        if self.tf is not None:
            y = torch.einsum("bhnd,hed->bhne", y, self.tf)
        if self.signs is not None:
            y = y * self.signs
        return fwht128(y)

    def _q4_encode(self, y):
        r = self.kind
        g = r.group
        yg = y.reshape(*y.shape[:-1], 128 // g, g)
        if r.cb == "nf4":
            s = yg.abs().amax(-1) / self.lmax
        else:
            s = yg.norm(dim=-1) * (g ** -0.5)
        s = s.half().float()
        inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
        codes = torch.bucketize((yg * inv.unsqueeze(-1)).contiguous(), self.bnd)
        if r.ls:
            c = self.lut[codes]
            s = ((yg * c).sum(-1) / (c * c).sum(-1).clamp_min(1e-30)).half().float()
        return codes.to(torch.uint8).reshape(y.shape), s.half()

    def _q4_decode(self, p, s):
        codes = (torch.stack((p & 15, p >> 4), dim=-1).flatten(-2) if self.packed else p).long()
        g = self.kind.group
        v = self.lut[codes].unflatten(-1, (128 // g, g)) * s.float().unsqueeze(-1)
        return v.flatten(-2)

    def store(self, x, s0):
        n = x.shape[2]
        sl = slice(s0, s0 + n)
        if self.kind == "fp16":
            self.buf[:, :, sl] = x
            return
        if self.kind == "q8":
            y = prep_keys_ref(x, self.center, rot=True) if self.is_key else x
            q, sc = quantize_kv_ref(y)
            self.q[:, :, sl], self.s[:, :, sl] = q, sc
            if self.track:
                y = y.float()
                self.err += ((dequantize_kv(q, sc) - y) ** 2).sum(dtype=torch.float64)
                self.ref += (y * y).sum(dtype=torch.float64)
            return
        y = self._domain(x)
        codes, sc = self._q4_encode(y)
        self.p[:, :, sl] = (codes[..., 0::2] | (codes[..., 1::2] << 4)) if self.packed else codes
        self.s[:, :, sl] = sc
        if self.track:
            self.err += ((self._q4_decode(self.p[:, :, sl], sc) - y) ** 2).sum(dtype=torch.float64)
            self.ref += (y * y).sum(dtype=torch.float64)

    def load(self, h0, h1, e):
        if self.kind == "fp16":
            return self.buf[:, h0:h1, :e].float()
        if self.kind == "q8":
            return dequantize_kv(self.q[:, h0:h1, :e], self.s[:, h0:h1, :e])
        return self._q4_decode(self.p[:, h0:h1, :e], self.s[:, h0:h1, :e])

    def q_in(self, q, h0, h1):
        """fp32 queries [1, kv heads h0..h1-1, ..., 128] -> the key domain (centering needs no correction: a
        per-query constant; a transform A on keys takes A^-T on queries)."""
        if not self.rot:
            return q
        if self.tb is not None:
            q = torch.einsum("bh...d,hed->bh...e", q, self.tb[h0:h1])
        return fwht128(q * self.signs if self.signs is not None else q)

    def out(self, o, h0, h1):
        """fp32 attention output [1, heads h0..h1-1, rows, 128] in the value domain -> plain (R^T = diag(signs)
        H128); a value center comes back exactly (attention weights sum to 1)."""
        if not self.rot:
            return o
        o = fwht128(o)
        if self.signs is not None:
            o = o * self.signs
        if self.tb is not None:
            o = torch.einsum("bhnd,hed->bhne", o, self.tb[h0:h1])
        if self.center is not None:
            o = o + self.center[h0:h1].view(1, -1, 1, 128)
        return o


def layer_kinds(name, n_layers):
    """Config name -> per-layer (K kind, V kind)."""
    if name == "q8sim":
        return [("q8", "q8")] * n_layers
    if name == "fp16sim":
        return [("fp16", "fp16")] * n_layers
    parts = name.split("/")
    struct = parts[0]
    r = Recipe(parts[-1]) if struct not in ("kv", "kvL") else None
    if struct == "all":
        return [(r, r)] * n_layers
    if struct == "hyb":
        return [("q8", "q8") if i in HYB_Q8_LAYERS else (r, r) for i in range(n_layers)]
    if struct == "k8v4":
        return [("q8", r)] * n_layers
    if struct == "k4v8":
        return [(r, "q8")] * n_layers
    if struct == "one":                       # one/<layer>/<r>: Q4 only in that layer (blame sweep)
        li = int(parts[1])
        return [(r, r) if i == li else ("q8", "q8") for i in range(n_layers)]
    if struct == "q8L":                       # q8L/<l1,l2,..>/<r>: Q8 in the listed layers, Q4 elsewhere
        keep = {int(x) for x in parts[1].split(",") if x}
        return [("q8", "q8") if i in keep else (r, r) for i in range(n_layers)]
    if struct == "kv":                        # kv/<K recipe>/<V recipe>: all layers
        rk, rv = Recipe(parts[1]), Recipe(parts[2])
        return [(rk, rv)] * n_layers
    if struct == "kvL":                       # kvL/<q8 layers>/<K recipe>/<V recipe>
        keep = {int(x) for x in parts[1].split(",") if x}
        rk, rv = Recipe(parts[2]), Recipe(parts[3])
        return [("q8", "q8") if i in keep else (rk, rv) for i in range(n_layers)]
    if struct == "q8LK":                      # q8LK/<layers>/<r>: listed layers Q8; elsewhere K8 V4
        keep = {int(x) for x in parts[1].split(",") if x}
        return [("q8", "q8") if i in keep else ("q8", r) for i in range(n_layers)]
    raise ValueError(name)


def bytes_per_token(name, n_layers=36, n_kv=8):
    if name in ("q8", "q8sim"):
        return 2 * n_layers * n_kv * 130
    if name in ("fp16kv", "fp16sim"):
        return 2 * n_layers * n_kv * 256
    tot = 0
    for kk, vk in layer_kinds(name, n_layers):
        for k in (kk, vk):
            tot += n_kv * (130 if k == "q8" else 256 if k == "fp16" else k.bytes_per_head())
    return tot


# ---------------------------------------------------------------------------------------------- simulator
class SimKVDecoder:
    PREFILL_CHUNK = NF4Decoder.PREFILL_CHUNK
    PREFILL_SCORE_BUDGET = NF4Decoder.PREFILL_SCORE_BUDGET
    Q8_SCORE_BUDGET = NF4Decoder.Q8_SCORE_BUDGET
    PER_HEAD_FROM = NF4Decoder.Q8_PER_HEAD_FROM

    def __init__(self, model, C, name, sign_seed=777):
        cfg = model.config
        self.model, self.max_cache_len, self.name = model, C, name
        self.n_kv, self.head_dim = cfg.num_key_value_heads, 128
        self.n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
        nf4_lut = next(m.lut for m in model.modules() if isinstance(m, NF4HadamardLinear))
        kc = getattr(model, "kv_key_center", None)
        vc = getattr(model, "kv_value_center", None)
        self.K, self.V = [], []
        for i, (kk, vk) in enumerate(layer_kinds(name, len(model.model.layers))):
            sg = []
            for slot in (0, 1):
                g = torch.Generator().manual_seed(sign_seed + 1000 * i + slot)
                sg.append((torch.randint(0, 2, (128,), generator=g) * 2 - 1).float().to(CUDA_DEVICE))
            xf = lambda kind, is_key, centered, i=i: model.kv_xform(i, kind, is_key, centered)
            self.K.append(KVTensor(kk, True, self.n_kv, C, None if kc is None else kc[i], sg[0], nf4_lut, xf))
            self.V.append(KVTensor(vk, False, self.n_kv, C, None if vc is None else vc[i], sg[1], nf4_lut, xf))
        self.slots = torch.arange(C, device=CUDA_DEVICE)
        self.seq_len = 0
        self.kv_bytes = sum(t.nbytes() for t in self.K + self.V)

    def set_track(self, on):
        for t in self.K + self.V:
            t.track = on

    def sqnr_db(self):
        f = lambda t: (10 * math.log10(t.ref.item() / t.err.item())) if t.err.item() > 0 else float("inf")
        return [f(t) for t in self.K], [f(t) for t in self.V]

    _qkv = NF4Decoder._qkv

    def _attend(self, i, q, e, n, mask, scale):
        K, V = self.K[i], self.V[i]
        r_, d = self.n_rep, self.head_dim
        qg = q.unflatten(1, (self.n_kv, r_))
        o = torch.empty_like(q)
        with sdpa_kernel([SDPBackend.MATH]):
            if e <= self.PER_HEAD_FROM or n == 1:
                kd, vd = K.load(0, self.n_kv, e), V.load(0, self.n_kv, e)
                rows = max(16, self.PREFILL_SCORE_BUDGET // (self.n_kv * r_ * e))
                for r in range(0, n, rows):
                    rb = min(rows, n - r)
                    qb = K.q_in(qg[:, :, :, r:r + rb].float(), 0, self.n_kv).reshape(1, self.n_kv, r_ * rb, d)
                    mb = mask[:, :, r:r + rb].expand(1, r_, rb, e).reshape(1, 1, r_ * rb, e)
                    ob = F.scaled_dot_product_attention(qb, kd, vd, attn_mask=mb, scale=scale)
                    o[:, :, r:r + rb] = V.out(ob, 0, self.n_kv).view(1, self.n_kv, r_, rb, d).flatten(1, 2)
                return o
            rows = max(16, self.Q8_SCORE_BUDGET // (r_ * e))
            for h in range(self.n_kv):
                kd, vd = K.load(h, h + 1, e), V.load(h, h + 1, e)
                for r in range(0, n, rows):
                    rb = min(rows, n - r)
                    qb = K.q_in(qg[:, h:h + 1, :, r:r + rb].float(), h, h + 1).reshape(1, 1, r_ * rb, d)
                    mb = mask[:, :, r:r + rb].expand(1, r_, rb, e).reshape(1, 1, r_ * rb, e)
                    ob = F.scaled_dot_product_attention(qb, kd, vd, attn_mask=mb, scale=scale)
                    o[:, h * r_:(h + 1) * r_, r:r + rb] = V.out(ob, h, h + 1).view(1, r_, rb, d)
                del kd, vd
        return o

    def _run(self, ids, start=0, all_positions=False):
        """NF4Decoder._prefill_static with the codecs; returns the last hidden state [1, 1, D] or all [1, T, D]."""
        m = self.model.model
        t_total = ids.shape[1]
        outs = []
        for s in range(start, t_total, self.PREFILL_CHUNK):
            e = min(t_total, s + self.PREFILL_CHUNK)
            n = e - s
            h = m.embed_tokens(ids[:, s:e])
            pos = torch.arange(s, e, device=CUDA_DEVICE)
            cos, sin = m.rotary_emb(h, pos.view(1, n))
            mask = (self.slots[:e].view(1, e) <= pos.view(n, 1)).view(1, 1, n, e)
            for i, layer in enumerate(m.layers):
                a = layer.self_attn
                residual = h
                q, k, v = self._qkv(a, layer.input_layernorm(h), n, cos, sin)
                self.K[i].store(k, s)
                self.V[i].store(v, s)
                o = self._attend(i, q, e, n, mask, a.scaling)
                h = residual + a.o_proj(o.transpose(1, 2).reshape(1, n, -1))
                residual = h
                h = residual + layer.mlp(layer.post_attention_layernorm(h))
            if all_positions:
                outs.append(m.norm(h))
            if e < t_total and e >= 1024:
                torch.cuda.empty_cache()
        return torch.cat(outs, dim=1) if all_positions else m.norm(h[:, -1:])

    @torch.no_grad()
    def prefill_hidden(self, input_ids):
        ids = input_ids.cpu()
        assert ids.shape[1] <= self.max_cache_len
        hs = self._run(ids, all_positions=True)
        self.seq_len = ids.shape[1]
        return hs

    @torch.no_grad()
    def prefill(self, input_ids):
        ids = input_ids.cpu()
        assert ids.shape[1] < self.max_cache_len, (ids.shape, self.max_cache_len)
        h = self._run(ids)
        self.seq_len = ids.shape[1]
        return self.model.lm_head(h)[:, -1, :]

    @torch.no_grad()
    def step(self, token_id):
        p = self.seq_len
        assert p < self.max_cache_len
        ids = torch.zeros(1, p + 1, dtype=torch.long)
        ids[0, p] = int(token_id)
        h = self._run(ids, start=p)
        self.seq_len = p + 1
        return self.model.lm_head(h)[:, -1, :]

    def free(self):
        self.K = self.V = None
        gc.collect()
        torch.cuda.empty_cache()


def value_centers(model, data, per_domain=4):
    """Per-(layer, kv head) mean of v on the calibration split (calibrate_kv_center.py's passages), cached."""
    path = os.path.join("logs", "kvq4_v_center.pt")
    if os.path.exists(path):
        return torch.load(path).to(CUDA_DEVICE)
    ids, domains = data["calib"], data["calib_domains"]
    pick = []
    for d in sorted(set(domains)):
        pick += [j for j, x in enumerate(domains) if x == d][:per_domain]
    dec = NF4Decoder(model, ids.shape[1], mode="static", kv_dtype="fp16")
    total, T = None, ids.shape[1]
    for j in pick:
        dec.prefill_hidden(ids[j:j + 1])
        s = torch.stack([v[0, :, :T].double().sum(1) for v in dec.v])
        total = s if total is None else total + s
    free_decoder(dec)
    c = (total / (T * len(pick))).float().cpu().contiguous()
    torch.save(c, path)
    print(f"[v-center] {len(pick)} calibration passages -> {path}; |center| per head median {c.norm(dim=-1).median():.3f}")
    return c.to(CUDA_DEVICE)


def kv_stats(model, data, per_domain=4):
    """Second moments per (layer, kv head) on the calibration split (FP16 cache, post-RoPE): S_q (the kv head's
    queries), S_k (keys minus the key center), S_v (values), S_o = sum over the kv head's query heads of
    W_h^T W_h (W_h = that head's 128 columns of the effective o_proj). Cached in logs/kvq4_stats.pt."""
    path = os.path.join("logs", "kvq4_stats.pt")
    if os.path.exists(path):
        return torch.load(path)
    ids, domains = data["calib"], data["calib_domains"]
    pick = []
    for d in sorted(set(domains)):
        pick += [j for j, x in enumerate(domains) if x == d][:per_domain]
    L, KV = len(model.model.layers), model.config.num_key_value_heads
    rep = model.config.num_attention_heads // KV
    S = {n: torch.zeros(L, KV, 128, 128, dtype=torch.float64, device=CUDA_DEVICE) for n in ("q", "k", "v")}
    kc = model.kv_key_center

    class Cap(SimKVDecoder):
        def _attend(self, i, q, e, n, mask, scale):
            k = self.K[i].buf[0, :, e - n:e].double()
            if kc is not None:
                k = k - kc[i].double().view(KV, 1, 128)
            v = self.V[i].buf[0, :, e - n:e].double()
            qq = q[0].double().reshape(KV, rep * n, 128)
            S["q"][i] += torch.einsum("hnd,hne->hde", qq, qq) / rep
            S["k"][i] += torch.einsum("hnd,hne->hde", k, k)
            S["v"][i] += torch.einsum("hnd,hne->hde", v, v)
            return super()._attend(i, q, e, n, mask, scale)

    dec = Cap(model, ids.shape[1], "fp16sim")
    with torch.no_grad():
        for j in pick:
            dec.prefill_hidden(ids[j:j + 1])
        so = torch.zeros(L, KV, 128, 128, dtype=torch.float64)
        eye = torch.eye(model.config.num_attention_heads * 128, dtype=torch.float16, device=CUDA_DEVICE)
        for i, layer in enumerate(model.model.layers):
            W = layer.self_attn.o_proj(eye.unsqueeze(0))[0].double().T          # [out, in]: column c = o_proj(e_c)
            Wh = W.view(W.shape[0], KV, rep, 128)
            so[i] = torch.einsum("ohrd,ohre->hde", Wh, Wh).cpu()
    free_decoder(dec)
    T = ids.shape[1] * len(pick)
    st = {"q": (S["q"] / T).cpu(), "k": (S["k"] / T).cpu(), "v": (S["v"] / T).cpu(), "o": so, "tokens": T}
    torch.save(st, path)
    print(f"[kv-stats] {len(pick)} calibration passages ({T} tokens) -> {path}")
    return st


def _sqrtm(M, inv=False, p=0.5):
    w, U = torch.linalg.eigh(M)
    w = w.clamp_min(w.max(-1, keepdim=True).values * 1e-12)
    return (U * (w ** (-p if inv else p)).unsqueeze(-2)) @ U.transpose(-1, -2)


def make_xform(st, model):
    """Returns kv_xform(layer, kind, is_key) -> (tf, tb) fp32 [kv, 128, 128] on the GPU.
    Error-shaping transform for E[(w . dx)^2] with w ~ S_w (queries for keys, o_proj rows for values) and rotated,
    isotropic quantization error: x' = A x with A S_x A^T = A^-T S_w A^-1 (optimal: A = M^1/4 S_x^-1/2,
    M = S_x^1/2 S_w S_x^1/2); qa = full, qd = diagonal (a_c = (S_w,cc / S_x,cc)^1/4). Keys: tb = A^-T (queries);
    values: tb = A^-1 (output)."""
    vc = getattr(model, "kv_value_center", None)
    cache = {}

    def get(i, kind, is_key, centered=False):
        key = (i, kind, is_key, centered)
        if key not in cache:
            Sx = st["k"][i] if is_key else st["v"][i]
            if not is_key and centered:                             # centered values (vc recipes)
                mu = vc[i].double().cpu()
                Sx = Sx - torch.einsum("hd,he->hde", mu, mu)
            Sw = st["q"][i] if is_key else st["o"][i]
            eye = torch.eye(128, dtype=torch.float64)
            Sx = Sx + 1e-6 * Sx.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * eye
            Sw = Sw + 1e-6 * Sw.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * eye
            if kind == "qd":
                a = (Sw.diagonal(dim1=-2, dim2=-1) / Sx.diagonal(dim1=-2, dim2=-1)) ** 0.25
                A = torch.diag_embed(a)
            else:
                r = _sqrtm(Sx)
                A = _sqrtm(r @ Sw @ r, p=0.25) @ _sqrtm(Sx, inv=True)
            Ainv = torch.linalg.inv(A)
            tb = Ainv.transpose(-1, -2) if is_key else Ainv
            cache[key] = (A.float().to(CUDA_DEVICE), tb.float().contiguous().to(CUDA_DEVICE))
        return cache[key]
    return get


def make_decoder(model, name, C):
    if name in ("q8", "fp16kv"):
        return NF4Decoder(model, C, mode="static", kv_dtype="q8" if name == "q8" else "fp16")
    return SimKVDecoder(model, C, name)


def free_decoder(dec):
    dec.free()
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------- NIAH
NIAH_KEYS = ["Rosewood Harbor", "Copper Lantern", "Mount Kessel", "Ivy Station", "Blue Falcon", "Quartz Valley",
             "Amber Gate", "Silver Fern", "Orchid Bay", "Iron Meadow"]


def niah_cases(tok, total_tokens, n_depths, seed=7):
    """Returns [{kind, depth, number, prompt ids}] for single-needle and multi-key needles at n_depths depths."""
    rng = random.Random(seed)
    text = "\n\n".join(_wikitext_articles("test"))
    shell = lambda hay, q: tok.apply_chat_template(
        [{"role": "user", "content": "Below is a long document. Read it carefully and answer the question after it.\n\n"
                                     f"<document>\n{hay}\n</document>\n\n{q}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    budget = total_tokens - 160                                   # instructions, needles, question
    ids = tok.encode(text[:budget * 8], add_special_tokens=False)[:budget]
    hay = tok.decode(ids)
    hay = hay[:hay.rfind(".") + 1]
    bounds = [0] + [m.end() for m in re.finditer(r"\.\s", hay)] + [len(hay)]
    depths = [j / (n_depths - 1) for j in range(n_depths)]

    def insert(h, items):                       # items: [(depth, sentence)]; insert from the back
        for d, sent in sorted(items, key=lambda x: -x[0]):
            p = min(bounds, key=lambda b: abs(b - d * len(hay)))
            if p == 0:
                h = sent + " " + h
            elif p >= len(h):
                h = h + " " + sent
            else:
                h = h[:p] + sent + " " + h[p:]
        return h

    cases = []
    for j, d in enumerate(depths):
        num = rng.randint(1_000_000, 9_999_999)
        h = insert(hay, [(d, f"The special magic number is {num}.")])
        q = "What is the special magic number mentioned in the document? Answer with the number only."
        cases.append({"kind": "single", "depth": round(d, 3), "number": num, "prompt": tok.encode(shell(h, q),
                                                                                         add_special_tokens=False)})
    for j, d in enumerate(depths):
        keys = rng.sample(NIAH_KEYS, 5)
        nums = [rng.randint(1_000_000, 9_999_999) for _ in keys]
        items = [(d, f"The special magic number for {keys[0]} is {nums[0]}.")]
        for t, (k, x) in enumerate(zip(keys[1:], nums[1:])):
            items.append((depths[(j + 2 * (t + 1)) % n_depths], f"The special magic number for {k} is {x}."))
        q = f"What is the special magic number for {keys[0]} mentioned in the document? Answer with the number only."
        cases.append({"kind": "multikey", "depth": round(d, 3), "number": nums[0],
                      "prompt": tok.encode(shell(insert(hay, items), q), add_special_tokens=False)})
    return cases


@torch.no_grad()
def greedy(dec, prompt, max_new, eos, stop=None):
    lg = dec.prefill(torch.tensor([prompt]))
    out = []
    while len(out) < max_new:
        t = int(lg.argmax())
        out.append(t)
        if t in eos or (stop is not None and stop(out)):
            break
        lg = dec.step(t)
    return out


# ---------------------------------------------------------------------------------------------- stages
def safe(name):
    return name.replace("/", "_")


def stage_heldout(model, name, data, args):
    ids = data["heldout"]
    if args.limit:
        keep = list(range(0, ids.shape[0], ids.shape[0] // args.limit))[:args.limit]
        ids = ids[keep]
    dec = make_decoder(model, name, ids.shape[1])
    if isinstance(dec, SimKVDecoder):
        dec.set_track(True)
    hs = torch.cat([dec.prefill_hidden(ids[j:j + 1])[0].cpu() for j in range(ids.shape[0])])
    r = {"passages": int(ids.shape[0])}
    if isinstance(dec, SimKVDecoder):
        ks, vs = dec.sqnr_db()
        r["k_sqnr_db"], r["v_sqnr_db"] = [round(x, 2) for x in ks], [round(x, 2) for x in vs]
        worst = sorted(range(len(ks)), key=lambda i: min(ks[i], vs[i]))[:5]
        print(f"    SQNR K mean {np.mean(ks):.2f} dB (min {min(ks):.2f} @L{int(np.argmin(ks))}), V mean "
              f"{np.mean(vs):.2f} dB (min {min(vs):.2f} @L{int(np.argmin(vs))}); worst layers "
              + ", ".join(f"L{i} K {ks[i]:.1f}/V {vs[i]:.1f}" for i in worst))
    free_decoder(dec)
    torch.save(hs, os.path.join(CACHE, f"{safe(name)}_heldout.pt"))
    return r


def long_seqs(data, length):
    ids, doms = data["heldout"], data["heldout_domains"]
    per = length // ids.shape[1]
    seqs, sd = [], []
    for d in DOMAINS:
        rows = [j for j, x in enumerate(doms) if x == d][:per]
        seqs.append(torch.cat([ids[j] for j in rows]).view(1, -1))
        sd.append(d)
    return seqs, sd


def stage_long(model, name, data, args):
    seqs, sd = long_seqs(data, args.long_len)
    dec = make_decoder(model, name, args.long_len)
    hs = []
    for x in seqs:
        hs.append(dec.prefill_hidden(x)[0].cpu())
    free_decoder(dec)
    torch.save(torch.cat(hs), os.path.join(CACHE, f"{safe(name)}_long.pt"))
    return {"seqs": len(seqs), "len": args.long_len, "domains": sd}


def stage_niah(model, name, tok, args):
    cases = niah_cases(tok, args.niah_tokens, args.niah_depths)
    lens = [len(c["prompt"]) for c in cases]
    C = ((max(lens) + 32 + 63) // 64) * 64
    dec = make_decoder(model, name, C)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    out = {"prompt_tokens": [min(lens), max(lens)], "cache_len": C, "single": [], "multikey": []}
    for c in cases:
        ans = tok.decode(greedy(dec, c["prompt"], 24, eos), skip_special_tokens=True).strip()
        ok = str(c["number"]) in ans.replace(",", "")
        out[c["kind"]].append({"depth": c["depth"], "ok": ok, "answer": ans[:60], "number": c["number"]})
    free_decoder(dec)
    for k in ("single", "multikey"):
        out[f"{k}_score"] = sum(x["ok"] for x in out[k])
        print(f"    NIAH {k:8s} {out[f'{k}_score']}/{len(out[k])}: "
              + " ".join(("+" if x["ok"] else "-") + f"{x['depth']:.2f}" for x in out[k])
              + ("" if all(x["ok"] for x in out[k]) else
                 "  misses: " + "; ".join(f"{x['depth']:.2f} -> {x['answer']!r} (want {x['number']})"
                                          for x in out[k] if not x["ok"])))
    return out


def stage_tasks(model, name, tok, data, args):
    from eval_tasks_fp16_vs_nf4 import (extract_code, gsm8k_correct, gsm8k_prompt, make_stop, mbpp_prompt,
                                        run_mbpp, unused_rows)
    if name == "q8":
        old = json.load(open("logs/eval_tasks.json", encoding="utf-8"))
        assert old["args"]["mbpp"] == args.mbpp and old["args"]["gsm8k"] == args.gsm8k
        t = old["tasks"]
        return {"source": "logs/eval_tasks.json (real graph decoder)",
                "mbpp": sum(x["stage4_pass"] for x in t if x["kind"] == "mbpp"),
                "gsm8k": sum(x["stage4_pass"] for x in t if x["kind"] == "gsm8k"),
                "items": [{"kind": x["kind"], "id": str(x["id"]), "pass": x["stage4_pass"], "text": x["stage4_text"]}
                          for x in t]}
    mbpp, _ = unused_rows("mbpp", 2, "code/heldout", data, args.mbpp)
    gsm, _ = unused_rows("gsm8k", 3, "math/heldout", data, args.gsm8k)
    chat = lambda s: tok.encode(tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False,
                                                        add_generation_prompt=True, enable_thinking=False),
                                add_special_tokens=False)
    tasks = [("mbpp", r, chat(mbpp_prompt(r))) for r in mbpp] + [("gsm8k", r, chat(gsm8k_prompt(r))) for r in gsm]
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    C = 1536
    dec = make_decoder(model, name, C)
    items, toks, t0 = [], 0, time.perf_counter()
    for kind, r, p in tasks:
        g = greedy(dec, p, min(args.max_new, C - len(p) - 1), eos, stop=make_stop(tok, kind))
        toks += len(g)
        text = tok.decode(g, skip_special_tokens=True)
        ok = run_mbpp(extract_code(text), r) if kind == "mbpp" else gsm8k_correct(text, r)[0]
        items.append({"kind": kind, "id": str(r.get("task_id", len(items))), "pass": bool(ok), "text": text})
    free_decoder(dec)
    res = {"mbpp": sum(x["pass"] for x in items if x["kind"] == "mbpp"),
           "gsm8k": sum(x["pass"] for x in items if x["kind"] == "gsm8k"), "items": items,
           "gen_tokens": toks, "tok_s_sim": round(toks / (time.perf_counter() - t0), 2)}
    print(f"    MBPP {res['mbpp']}/{len(mbpp)}  GSM8K {res['gsm8k']}/{len(gsm)}  ({toks} tokens, {res['tok_s_sim']} tok/s sim)")
    return res


# ---------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def score(results, data, args, w16):
    """KL(q8 || x) (and KL(fp16kv || x) on held-out) per position, through the fp32 lm_head."""
    for stage in ("heldout", "long"):
        names = [n for n in results["configs"] if os.path.exists(os.path.join(CACHE, f"{safe(n)}_{stage}.pt"))]
        if "q8" not in names:
            continue
        H = {n: torch.load(os.path.join(CACHE, f"{safe(n)}_{stage}.pt")) for n in names}
        N = H["q8"].shape[0]
        names = [n for n in names if H[n].shape[0] == N]
        if stage == "heldout":
            ids = data["heldout"]
            if args.limit:
                ids = ids[list(range(0, ids.shape[0], ids.shape[0] // args.limit))[:args.limit]]
            L = ids.shape[1]
            doms = data["heldout_domains"]
            if args.limit:
                doms = [doms[j] for j in list(range(0, len(doms), len(doms) // args.limit))[:args.limit]]
            seqs = [ids[j] for j in range(ids.shape[0])]
        else:
            s_, doms = long_seqs(data, args.long_len)
            seqs, L = [x[0] for x in s_], args.long_len
        tg = torch.cat([torch.cat([x[1:], torch.tensor([-100])]) for x in seqs])
        dom_pos = [d for d in doms for _ in range(L)]
        posn = torch.arange(L).repeat(len(seqs))
        valid = tg != -100
        refs = ["q8"] + (["fp16kv"] if "fp16kv" in names and stage == "heldout" else [])
        acc = {(ref, n): {"kl1": [], "kl07": [], "agree": []} for ref in refs for n in names if n != ref}
        nll = {n: [] for n in names}
        for i in range(0, N, args.score_chunk):
            sl = slice(i, i + args.score_chunk)
            t = tg[sl].clamp_min(0).cuda()
            lsm = {}

            def logsm(n):
                lg = logits_fp32(H[n][sl].cuda(), w16)
                nll[n].append(F.cross_entropy(lg, t, reduction="none").cpu())
                return torch.log_softmax(lg, -1), torch.log_softmax(lg / 0.7, -1), lg.argmax(-1)
            for ref in refs:                     # only the references stay resident (2 x 78 MB per chunk each)
                lsm[ref] = logsm(ref)
            for n in names:
                b = lsm[n] if n in lsm else logsm(n)
                for ref in refs:
                    if n == ref:
                        continue
                    a1, a7, am = lsm[ref]
                    acc[(ref, n)]["kl1"].append((a1.exp() * (a1 - b[0])).sum(-1).clamp_min(0).cpu())
                    acc[(ref, n)]["kl07"].append((a7.exp() * (a7 - b[1])).sum(-1).clamp_min(0).cpu())
                    acc[(ref, n)]["agree"].append((am == b[2]).cpu())
                del b
            del lsm
        nll = {n: torch.cat(v)[valid] for n, v in nll.items()}
        for (ref, n), a in acc.items():
            a = {k: torch.cat(v)[valid] for k, v in a.items()}
            dp = [d for d, ok in zip(dom_pos, valid.tolist()) if ok]
            pn = posn[valid]

            def summ(idx=None):
                f = (lambda x: x[idx]) if idx is not None else (lambda x: x)
                k1, k7, ag = f(a["kl1"]).double(), f(a["kl07"]).double(), f(a["agree"])
                pr = math.exp(f(nll[ref]).double().mean().item())
                pt = math.exp(f(nll[n]).double().mean().item())
                return {"positions": int(k1.numel()), "kl_T1_mean": k1.mean().item(),
                        "kl_T1_p99": k1.quantile(0.99).item(), "kl_T1_max": k1.max().item(),
                        "kl_T07_mean": k7.mean().item(), "top1_agree_pct": 100.0 * ag.float().mean().item(),
                        "ppl_ref": pr, "ppl": pt, "ppl_delta_pct": 100.0 * (pt / pr - 1)}
            r = {"overall": summ()}
            for d in DOMAINS:
                idx = torch.tensor([x == d for x in dp])
                if idx.any():
                    r[d] = summ(idx)
            if stage == "long":
                for lo, hi in ((0, 1024), (1024, 2048), (2048, 3072), (3072, L)):
                    idx = (pn >= lo) & (pn < hi)
                    if idx.any():
                        r[f"pos_{lo}_{hi}"] = summ(idx)
            results["configs"][n].setdefault("metrics", {})[f"{stage}_vs_{ref}"] = r
        del H
        gc.collect()


# ---------------------------------------------------------------------------------------------- report
def report(results):
    C = results["configs"]
    print("\n## KV-cache 4-bit shootout (Stage 4 weights; KL / top-1 vs the real Q8 cache)\n")
    print("| config | KiB/tok | MiB @4096 | held-out KL(T=1) | worst domain | top-1 % | long KL 3072+ | long top-1 % "
          "| NIAH single | NIAH multi | MBPP | GSM8K | gates |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, c in C.items():
        b = bytes_per_token(n)
        m = c.get("metrics", {})
        h = m.get("heldout_vs_q8")
        lg = m.get("long_vs_q8")
        ni, ta = c.get("niah"), c.get("tasks")
        cells = [n, f"{b / 1024:.2f}", f"{b * 4096 / 2 ** 20:.1f}"]
        gates = []
        if h:
            wd = max(DOMAINS, key=lambda d: h[d]["kl_T1_mean"] if d in h else -1)
            cells += [f"{h['overall']['kl_T1_mean']:.2e}", f"{wd} {h[wd]['kl_T1_mean']:.2e}",
                      f"{h['overall']['top1_agree_pct']:.2f}"]
            gates.append(max(h[d]["kl_T1_mean"] for d in DOMAINS if d in h) < GATE_KL
                         and h["overall"]["kl_T1_mean"] < GATE_KL and h["overall"]["top1_agree_pct"] >= GATE_TOP1)
        else:
            cells += ["ref" if n == "q8" else "-"] * 3
        if lg:
            key = [k for k in lg if k.startswith("pos_3072")]
            cells += [f"{lg[key[0]]['kl_T1_mean']:.2e}" if key else "-", f"{lg['overall']['top1_agree_pct']:.2f}"]
        else:
            cells += ["ref" if n == "q8" else "-"] * 2
        if ni:
            cells += [f"{ni['single_score']}/{len(ni['single'])}", f"{ni['multikey_score']}/{len(ni['multikey'])}"]
            gates.append(ni["single_score"] >= len(ni["single"]) - 1)
        else:
            cells += ["-", "-"]
        if ta:
            cells += [f"{ta['mbpp']}/20", f"{ta['gsm8k']}/10"]
            gates.append(ta["mbpp"] >= 11 and ta["gsm8k"] >= 8)
        else:
            cells += ["-", "-"]
        cells.append("ref" if n in ("q8", "fp16kv") else ("PASS" if gates and all(gates) else
                                                           ("FAIL" if gates else "-")) + f" ({sum(gates)}/{len(gates)})")
        print("| " + " | ".join(cells) + " |")
    h0 = C.get("fp16kv", {}).get("metrics", {}).get("heldout_vs_q8")
    if h0:
        print(f"\nNoise floor: FP16 cache vs Q8, held-out KL {h0['overall']['kl_T1_mean']:.2e}, top-1 "
              f"{h0['overall']['top1_agree_pct']:.2f}%.")
    s = C.get("q8sim", {}).get("metrics", {}).get("heldout_vs_q8")
    if s:
        print(f"Harness check: simulated Q8 vs real Q8, held-out KL {s['overall']['kl_T1_mean']:.2e}, top-1 "
              f"{s['overall']['top1_agree_pct']:.2f}%.")
    print("\nPer-domain held-out KL(T=1) vs Q8 (and vs the FP16 cache):")
    for n, c in C.items():
        h, h16 = c.get("metrics", {}).get("heldout_vs_q8"), c.get("metrics", {}).get("heldout_vs_fp16kv")
        if h:
            print(f"  {n:16s} " + "  ".join(f"{d} {h[d]['kl_T1_mean']:.2e}" for d in DOMAINS if d in h)
                  + f"  | p99 {h['overall']['kl_T1_p99']:.2e} | PPL {h['overall']['ppl_delta_pct']:+.2f}%"
                  + (f"  | vs FP16 cache {h16['overall']['kl_T1_mean']:.2e}" if h16 else ""))
    print("\nLong context (4 x 4096) KL(T=1) vs Q8 by position:")
    for n, c in C.items():
        lg = c.get("metrics", {}).get("long_vs_q8")
        if lg:
            print(f"  {n:16s} " + "  ".join(f"{k[4:]} {v['kl_T1_mean']:.2e}" for k, v in lg.items() if k.startswith("pos_"))
                  + f"  | top-1 {lg['overall']['top1_agree_pct']:.2f}% | PPL {lg['overall']['ppl_delta_pct']:+.2f}%")


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["q8", "fp16kv", "q8sim"])
    ap.add_argument("--stages", nargs="+", default=["heldout", "long", "niah", "tasks"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true", help="print the table from the saved results only")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke: this many held-out passages")
    ap.add_argument("--long-len", type=int, default=4096)
    ap.add_argument("--niah-tokens", type=int, default=3800)
    ap.add_argument("--niah-depths", type=int, default=10)
    ap.add_argument("--mbpp", type=int, default=20)
    ap.add_argument("--gsm8k", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--score-chunk", type=int, default=128)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    from text_stream import console_utf8
    console_utf8()
    global OUT, CACHE
    OUT += args.tag
    CACHE += args.tag
    os.makedirs(CACHE, exist_ok=True)
    results = json.load(open(OUT + ".json", encoding="utf-8")) if os.path.exists(OUT + ".json") else {"configs": {}}
    save = lambda: json.dump(results, open(OUT + ".json", "w", encoding="utf-8"), indent=1)
    if args.report:
        report(results)
        return
    sys.stdout = Tee(OUT + ".log")
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} configs {args.configs} stages {args.stages}")
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = load_nf4_model(DEFAULT_CKPT, verbose=False)
    data = load_calibration(tok, verbose=False)
    model.kv_value_center = value_centers(model, data) if any("vc" in n for n in args.configs) else None
    model.kv_xform = None
    if any(re.search(r"q[ad](/|$)", n) for n in args.configs):
        model.kv_xform = make_xform(kv_stats(model, data), model)
    print(f"[load] VRAM allocated {torch.cuda.memory_allocated() / 2 ** 20:.0f} MiB; key centers "
          f"{'yes' if model.kv_key_center is not None else 'NO'}")
    t_all = time.perf_counter()
    for name in args.configs:
        c = results["configs"].setdefault(name, {})
        c["bytes_per_token"] = bytes_per_token(name)
        for st in args.stages:
            if st in ("niah", "tasks") and name == "fp16kv":
                continue
            if st == "long" and name == "fp16kv":
                continue
            if st in c and not args.force:
                print(f"[{name}] {st}: done already")
                continue
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            print(f"[{name}] {st} ...", flush=True)
            if st == "heldout":
                r = stage_heldout(model, name, data, args)
            elif st == "long":
                r = stage_long(model, name, data, args)
            elif st == "niah":
                r = stage_niah(model, name, tok, args)
            elif st == "tasks":
                r = stage_tasks(model, name, tok, data, args)
            else:
                raise ValueError(st)
            r["seconds"] = round(time.perf_counter() - t0, 1)
            r["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2 ** 20)
            c[st] = r
            save()
            print(f"[{name}] {st} done in {r['seconds']:.0f}s (peak reserved {r['peak_reserved_mib']} MiB)", flush=True)
    print(f"[collect] {time.perf_counter() - t_all:.0f}s")
    if args.no_score:
        return
    del model
    gc.collect()
    torch.cuda.empty_cache()
    idx = json.load(open(os.path.join(DEFAULT_CKPT, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
    with safe_open(os.path.join(DEFAULT_CKPT, idx["lm_head.weight"]), framework="pt", device="cpu") as f:
        w16 = f.get_tensor("lm_head.weight").to(CUDA_DEVICE, torch.float16)
    t0 = time.perf_counter()
    score(results, data, args, w16)
    save()
    print(f"[score] {time.perf_counter() - t0:.0f}s")
    report(results)


if __name__ == "__main__":
    main()
