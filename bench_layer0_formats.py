"""
bench_layer0_formats.py - Layer 0 weight-format shootout for the Little Bit Qwen3-8B engine.

Quantizes FP16 Qwen3-8B decoder layer 0 (all 7 projections, so the full-block test is meaningful)
with the Stage 3 calibration set (64 x 512 tokens) in each candidate format, then reports:
  * weight SQNR (dB) and projection-output MSE / SQNR on the real calibration activations
    (computed exactly from H = sum_t x_t x_t^T:  sum_t ||dW x_t||^2 = tr(dW H dW^T))
  * full Layer 0 block output error vs FP16 on calibration tokens and on the diverse held-out split
    (calib_dataset.py: 32 x 512 tokens of prose / chat / code / math never seen in calibration)
  --calib legacy  = Stage 3's 8-paragraph looped corpus (64 x 512); --calib diverse = calib_dataset.py (128 x 512)
  * projected 36-layer static VRAM, peak budget under 4.00 GB, KV-cache headroom
  * bandwidth floor for weight streaming and decode/kernel complexity on the RTX 3050 Ti

Formats:
  stage3-ckpt : Layer 0 exactly as shipped in ./qwen3-8b-int2-stage3 (unpacked, if present)
  baseline    : unrotated INT2 asymmetric G=16, FP16 scale + zero, GPTQ actorder (Stage 3 recipe)
  nf4-h128    : block-128 randomized Hadamard + NF4 symmetric G=128 (FP16 absmax scale) + GPTQ
  nf3-h128    : block-128 randomized Hadamard + NF3 symmetric G=128 (FP16 absmax scale) + GPTQ
  e8-h128     : block-128 randomized Hadamard + 2-bit E8-lattice VQ (65,536 lowest-norm E8 points,
                16 bits per 8 weights) + FP16 per-row scale + LDLQ (block GPTQ, 8 columns at a time)

Writes nothing except logs/bench_layer0_formats.json. Run:
  .\\run_with_msvc.bat bench_layer0_formats.py
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

from quantize_qwen3_int2_gptq import build_calibration_dataset, find_optimal_scales_and_zeros
from calib_dataset import load_calibration

DEV = "cuda:0"
GIB = 1024 ** 3
VRAM_LIMIT_GIB = 4.00
STAGE3_RUNTIME_OVERHEAD_GIB = 3.28 - 3.23   # measured Stage 3 peak minus static (PROJECT_HANDOFF.md)
GPU_BW_GBPS = 192.0                           # RTX 3050 Ti Laptop: 128-bit GDDR6 @ 12 Gbps

ALL_PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
REPORT_PROJS = ["q_proj", "o_proj", "gate_proj", "down_proj"]
H_SOURCE = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
            "gate_proj": "gate_up", "up_proj": "gate_up", "down_proj": "down"}
ROT_SEED = {"qkv": 101, "o": 102, "gate_up": 103, "down": 104}

def proj_module(layer, name):
    return getattr(layer.self_attn if name in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp, name)


def layer_out(out):
    return out[0] if isinstance(out, tuple) else out


# ----------------------------------------------------------------------------------------------
# Randomized block Hadamard transform (incoherence processing)
# ----------------------------------------------------------------------------------------------
def sylvester_hadamard(n):
    H = torch.ones(1, 1, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(n)


class BlockRHT:
    """R = blockdiag(H_128) @ diag(signs). Orthogonal, so W' = W R^T, x' = R x keeps W' x' == W x.
    At inference the kernel (or the preceding RMSNorm kernel) applies a 128-point FWHT to x."""

    def __init__(self, dim, seed, block=128):
        g = torch.Generator().manual_seed(seed)
        self.block = block
        self.signs = (torch.randint(0, 2, (dim,), generator=g) * 2 - 1).float()
        self.Hb = sylvester_hadamard(block)

    def fwd(self, M):  # every row-vector m -> R m
        s, Hb = self.signs.to(M.device), self.Hb.to(M.device)
        return ((M * s).reshape(-1, self.block) @ Hb).reshape(M.shape)

    def inv(self, M):  # every row-vector m -> R^T m
        s, Hb = self.signs.to(M.device), self.Hb.to(M.device)
        return (M.reshape(-1, self.block) @ Hb).reshape(M.shape) * s

    def conj(self, H):  # R H R^T for symmetric H
        A = self.fwd(H).T.contiguous()   # (H R^T)^T = R H
        return self.fwd(A)               # R H R^T


# ----------------------------------------------------------------------------------------------
# Generic Cholesky-damped blocked GPTQ / LDLQ (scalar step=1 or vector step=8)
# ----------------------------------------------------------------------------------------------
def inv_hessian_upper(H, perm):
    Hp = H.index_select(0, perm).index_select(1, perm) if perm is not None else H.clone()
    damp = 0.01 * Hp.diagonal().mean()
    eye_scale = 1.0
    while True:
        try:
            Hd = Hp.clone()
            Hd.diagonal().add_(damp * eye_scale)
            L = torch.linalg.cholesky(Hd)
            del Hd
            break
        except RuntimeError:
            eye_scale *= 10.0
            print(f"        (Cholesky failed, raising damping x{eye_scale:.0f})")
    del Hp
    Hinv = torch.cholesky_inverse(L)
    del L
    U = torch.linalg.cholesky(Hinv, upper=True)
    del Hinv
    return U


@torch.no_grad()
def gptq(W, H, quant_fn, step=1, actorder=True, blocksize=128):
    """W [N,K] fp32 (GPU), H [K,K] fp32 (GPU).
    quant_fn(cols [N,step], orig_col_idx LongTensor[step]) -> dequantized cols [N,step].
    Returns the dequantized weight in original column order."""
    N, K = W.shape
    perm = torch.argsort(H.diagonal(), descending=True) if actorder else None
    U = inv_hessian_upper(H, perm)
    Wp = W[:, perm].clone() if actorder else W.clone()
    order = perm if actorder else torch.arange(K, device=W.device)

    for i in range(0, K, blocksize):
        i_end = min(i + blocksize, K)
        cnt = i_end - i
        W1 = Wp[:, i:i_end]
        U1 = U[i:i_end, i:i_end]
        Err = torch.zeros_like(W1)
        for j in range(0, cnt, step):
            w = W1[:, j:j + step]
            q = quant_fn(w, order[i + j:i + j + step])
            if step == 1:
                E = (w - q) / U1[j, j]
            else:
                # E @ U_bb = w - q  (joint LDLQ feedback for the 8-column vector block)
                E = torch.linalg.solve_triangular(U1[j:j + step, j:j + step], w - q, upper=True, left=False)
            W1[:, j:] -= E @ U1[j:j + step, j:]
            W1[:, j:j + step] = q
            Err[:, j:j + step] = E
        if i_end < K:
            Wp[:, i_end:] -= Err @ U[i:i_end, i_end:]

    del U
    if actorder:
        Wp = Wp[:, torch.argsort(perm)]
    return Wp


# ----------------------------------------------------------------------------------------------
# Quantizers
# ----------------------------------------------------------------------------------------------
def build_int2_asym_g16(W, Hdiag):
    """Stage 3 recipe: activation-weighted clip search, asymmetric 4-level grid, FP16 scale+zero per 16."""
    G = 16
    ss, zz = [], []
    for r in range(0, W.shape[0], 2048):
        s, z = find_optimal_scales_and_zeros(W[r:r + 2048], Hdiag, group_size=G)
        ss.append(s)
        zz.append(z)
    s = torch.cat(ss).half().float()
    z = torch.cat(zz).half().float()

    def qfn(w, idx):
        g = idx // G
        sc, zc = s[:, g], z[:, g]
        return sc * torch.clamp(torch.round((w - zc) / sc), 0, 3) + zc

    return qfn


def nf_levels(bits):
    """QLoRA NormalFloat construction (exact zero, 2^(b-1) positive / 2^(b-1)-1 negative quantiles)."""
    offset = 0.5 * ((1 - 1 / (2 * (2 ** bits - 1))) + (1 - 1 / (2 * 2 ** bits)))
    n = 2 ** (bits - 1)
    pos = torch.special.ndtri(torch.linspace(offset, 0.5, n + 1, dtype=torch.float64)[:-1])
    neg = -torch.special.ndtri(torch.linspace(offset, 0.5, n, dtype=torch.float64)[:-1])
    v = torch.cat([pos, torch.zeros(1, dtype=torch.float64), neg]).sort().values
    return (v / v.abs().max()).float()


def build_nf_sym(W, Hdiag, levels, G=128):
    """Symmetric absmax G=128 FP16 scale with activation-weighted clip search; nearest NF level."""
    N, K = W.shape
    ng = K // G
    levels = levels.to(W.device)
    mids = (levels[1:] + levels[:-1]) / 2
    a2 = Hdiag.clamp(min=1e-8).view(1, ng, G)
    alphas = torch.linspace(0.50, 1.00, 11).tolist()
    best_s = torch.empty(N, ng, device=W.device)
    for r in range(0, N, 1024):
        Wg = W[r:r + 1024].reshape(-1, ng, G)
        amax = Wg.abs().amax(-1).clamp(min=1e-8)
        best_loss = torch.full_like(amax, float("inf"))
        bs = torch.empty_like(amax)
        for a in alphas:
            s = (amax * a).half().float()
            q = levels[torch.bucketize(Wg / s.unsqueeze(-1), mids)] * s.unsqueeze(-1)
            loss = ((Wg - q).pow(2) * a2).sum(-1)
            m = loss < best_loss
            best_loss = torch.where(m, loss, best_loss)
            bs = torch.where(m, s, bs)
        best_s[r:r + 1024] = bs

    def qfn(w, idx):
        sc = best_s[:, idx // G]
        return levels[torch.bucketize(w / sc, mids)] * sc

    return qfn


def e8_codebook(size=65536):
    """The `size` lowest-norm points of the E8 lattice (D8 u D8+1/2, even coordinate sum).
    Shells (norm^2): 0:1, 2:240, 4:2160, 6:6720, 8:17520, 10:30240 (cum 56,881), 12: first 8,655 of 60,480."""
    def enum(n_vals, to_doubled):
        idx = torch.arange(n_vals ** 8, dtype=torch.int64)
        digits = torch.stack([(idx // n_vals ** p) % n_vals for p in range(8)], 1).to(torch.int32)
        return to_doubled(digits)  # doubled coordinates (2x) as integers

    pts = []
    for d2 in (enum(7, lambda d: 2 * (d - 3)), enum(6, lambda d: 2 * d - 5)):
        n2 = (d2 * d2).sum(1)            # = 4 * ||x||^2
        ok = (n2 <= 48) & (d2.sum(1) % 4 == 0)
        pts.append(d2[ok])
        del d2, n2, ok
    pts = torch.cat(pts)
    norm2 = (pts * pts).sum(1)
    order = torch.sort(norm2, stable=True).indices
    pts, norm2 = pts[order], norm2[order]
    assert int((norm2 <= 40).sum()) == 56881, "E8 shell enumeration mismatch"
    return pts[:size].float() / 2.0


class E8VQ:
    def __init__(self):
        self.C = e8_codebook().to(DEV)
        self.CT = self.C.T.contiguous()
        self.Cn = (self.C ** 2).sum(1).unsqueeze(0)

    def nearest(self, X, chunk=1024):
        out = torch.empty(X.shape[0], dtype=torch.long, device=X.device)
        for r in range(0, X.shape[0], chunk):
            d = torch.addmm(self.Cn, X[r:r + chunk], self.CT, alpha=-2.0)
            out[r:r + chunk] = d.argmin(1)
        return out

    def quant(self, X):
        return self.C[self.nearest(X)]


def build_e8(W, vq, seed=0):
    """FP16 per-row scale s = rms(row)/beta; beta picked by RTN MSE on a 32-row sample."""
    N, K = W.shape
    rms = W.pow(2).mean(1).sqrt().clamp(min=1e-8)
    g = torch.Generator().manual_seed(seed)
    rows = torch.randperm(N, generator=g)[:32].to(W.device)
    sub, rsub = W[rows], rms[rows]
    best_beta, best_err = None, float("inf")
    for beta in torch.arange(0.6, 1.85, 0.1).tolist():
        s = (rsub / beta).unsqueeze(1)
        X = (sub / s).reshape(-1, 8)
        err = ((vq.quant(X).reshape(sub.shape) * s - sub) ** 2).sum().item()
        if err < best_err:
            best_beta, best_err = beta, err
    s = (rms / best_beta).half().float().unsqueeze(1)

    def qfn(w, idx):
        return vq.quant(w / s) * s

    return qfn, best_beta


# ----------------------------------------------------------------------------------------------
# Format table: bits accounting + decode/kernel notes
# ----------------------------------------------------------------------------------------------
FORMATS = {
    "stage3-ckpt": dict(label="Stage 3 ckpt (shipped)", rotate=False),
    "baseline": dict(label="Baseline INT2 G16 asym", rotate=False),
    "nf4-h128": dict(label="A: RHT + NF4 G128", rotate=True),
    "nf3-h128": dict(label="B: RHT + NF3 G128", rotate=True),
    "e8-h128": dict(label="C: RHT + E8 VQ 2-bit", rotate=True),
}


def format_bits(fmt, N, K):
    if fmt in ("baseline", "stage3-ckpt"):
        return N * K * 2 + (N * K // 16) * 32          # 2-bit codes + FP16 scale + FP16 zero per 16
    if fmt == "nf4-h128":
        return N * K * 4 + (N * K // 128) * 16 + K      # 4-bit codes + FP16 scale per 128 + sign bits
    if fmt == "nf3-h128":
        return N * K * 3 + (N * K // 128) * 16 + K      # dense 3-bit (32 codes in 3 uint32)
    if fmt == "e8-h128":
        return N * K * 2 + N * 16 + K                   # 16-bit index per 8 weights + FP16 row scale
    raise KeyError(fmt)


KERNEL_NOTES = {
    "stage3-ckpt": ("same as baseline", "existing"),
    "baseline": ("2 ops/w: shift&mask, FMA(q*s+z); 2 FP16 loads per 16 w", "LOW (have it)"),
    "nf4-h128": ("3 ops/w: shift&mask, 16-entry LUT (regs/prmt or smem), FMUL; FWHT-128 on x", "LOW-MED"),
    "nf3-h128": ("4-5 ops/w: 3-bit codes straddle uint32 words, 8-entry LUT, FMUL; FWHT-128 on x", "MEDIUM"),
    "e8-h128": ("16-bit idx -> 8-dim codeword: needs E8P-style factored table (smem) + sign/parity "
                "decode; FWHT-128 on x", "HIGH"),
}


def proj_shapes(cfg):
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    H, I = cfg.hidden_size, cfg.intermediate_size
    return {
        "q_proj": (cfg.num_attention_heads * hd, H),
        "k_proj": (cfg.num_key_value_heads * hd, H),
        "v_proj": (cfg.num_key_value_heads * hd, H),
        "o_proj": (H, cfg.num_attention_heads * hd),
        "gate_proj": (I, H),
        "up_proj": (I, H),
        "down_proj": (H, I),
    }, hd


def vram_projection(fmt, cfg):
    shapes, hd = proj_shapes(cfg)
    L = cfg.num_hidden_layers
    bits = sum(format_bits(fmt, N, K) for N, K in shapes.values())
    n_weights = sum(N * K for N, K in shapes.values())
    norm_bytes = (2 * cfg.hidden_size + 2 * hd) * 2
    static = L * (bits / 8 + norm_bytes) / GIB
    peak = static + STAGE3_RUNTIME_OVERHEAD_GIB
    kv_per_tok = 2 * L * cfg.num_key_value_heads * hd * 2
    headroom = VRAM_LIMIT_GIB - peak
    return dict(
        bpw=bits / n_weights,
        static_gib=static,
        peak_gib=peak,
        headroom_gib=headroom,
        kv_tokens=int(max(headroom, 0) * GIB / kv_per_tok),
        weight_ms_floor=L * bits / 8 / (GPU_BW_GBPS * 1e9) * 1e3,
    )


# ----------------------------------------------------------------------------------------------
# Stage 3 checkpoint unpack (Layer 0)
# ----------------------------------------------------------------------------------------------
def load_stage3_layer0(ckpt_dir):
    idx_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        return None
    wmap = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
    out = {}
    for name in ALL_PROJS:
        sub = "self_attn" if name in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        pre = f"model.layers.0.{sub}.{name}"
        with safe_open(os.path.join(ckpt_dir, wmap[f"{pre}.W_packed"]), framework="pt", device="cpu") as f:
            P = f.get_tensor(f"{pre}.W_packed").to(DEV)
            s = f.get_tensor(f"{pre}.scales").float().to(DEV)
            z = f.get_tensor(f"{pre}.zero_points").float().to(DEV)
        N = P.shape[0]
        K = P.shape[1] * 16
        gs = K // s.shape[1]
        shifts = torch.arange(0, 32, 2, dtype=torch.int32, device=DEV)
        codes = ((P.unsqueeze(-1) >> shifts) & 3).reshape(N, K).float()
        out[name] = (codes * s.repeat_interleave(gs, 1) + z.repeat_interleave(gs, 1)).half().cpu()
    return out


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Layer 0 weight-format shootout")
    ap.add_argument("--repo-id", default="Qwen/Qwen3-8B")
    ap.add_argument("--stage3-dir", default="./qwen3-8b-int2-stage3")
    ap.add_argument("--num-sequences", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--formats", default="stage3-ckpt,baseline,nf4-h128,nf3-h128,e8-h128")
    ap.add_argument("--calib", choices=["legacy", "diverse"], default="diverse")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()

    cfg = AutoConfig.from_pretrained(args.repo_id, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(args.repo_id, local_files_only=True)
    shapes, _ = proj_shapes(cfg)

    print("=" * 100)
    print("LAYER 0 WEIGHT-FORMAT SHOOTOUT - Qwen3-8B (FP16 reference) on", torch.cuda.get_device_name(0))
    print("=" * 100)

    # ---- calibration + held-out tokens -> layer-0 inputs (embeddings) ----
    data = load_calibration(tok, seq_len=args.seq_len, verbose=False)
    if args.calib == "legacy":
        calib = build_calibration_dataset(tok, args.num_sequences, args.seq_len)
    else:
        calib = data["calib"]
    uniq = len(torch.unique(calib))
    held = data["heldout"]
    held_domains = data["heldout_domains"]
    args.json_out = args.json_out or f"logs/bench_layer0_formats_{args.calib}.json"
    print(f"[1/5] Calibration [{args.calib}]: {calib.shape[0]} x {calib.shape[1]} = {calib.numel()} tokens "
          f"({uniq} distinct token ids); held-out: {held.shape[0]} x {held.shape[1]} tokens "
          f"{ {d: held_domains.count(d) for d in dict.fromkeys(held_domains)} }")

    index_file = hf_hub_download(args.repo_id, "model.safetensors.index.json", local_files_only=True)
    wmap = json.load(open(index_file, encoding="utf-8"))["weight_map"]
    with safe_open(hf_hub_download(args.repo_id, wmap["model.embed_tokens.weight"], local_files_only=True),
                   framework="pt", device="cpu") as f:
        emb = f.get_tensor("model.embed_tokens.weight").to(torch.float16)
    inps = F.embedding(calib, emb)            # [S, T, H] fp16 CPU
    held_inp = F.embedding(held, emb)
    del emb

    # ---- FP16 layer 0 ----
    layer = Qwen3DecoderLayer(cfg, layer_idx=0).to(device=DEV, dtype=torch.float16).eval()
    prefix = "model.layers.0."
    for sf in {wmap[k] for k in wmap if k.startswith(prefix)}:
        with safe_open(hf_hub_download(args.repo_id, sf, local_files_only=True), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    mod = layer
                    parts = k[len(prefix):].split(".")
                    for p in parts[:-1]:
                        mod = getattr(mod, p)
                    getattr(mod, parts[-1]).data.copy_(f.get_tensor(k).to(DEV, torch.float16))
    W16 = {n: proj_module(layer, n).weight.data.clone().cpu() for n in ALL_PROJS}

    rope = Qwen3RotaryEmbedding(cfg).to(DEV)

    def run_layer(x):
        pos = torch.arange(x.shape[1], device=DEV).unsqueeze(0)
        pe = rope(x, pos)
        return layer_out(layer(x, attention_mask=None, position_embeddings=pe, position_ids=pos))

    # ---- Hessians + FP16 reference outputs in one pass ----
    dims = {"qkv": cfg.hidden_size, "o": shapes["o_proj"][1], "gate_up": cfg.hidden_size,
            "down": cfg.intermediate_size}
    Hs = {k: torch.zeros(d, d, device=DEV) for k, d in dims.items()}
    hooks = []
    for src, name in (("qkv", "q_proj"), ("o", "o_proj"), ("gate_up", "gate_proj"), ("down", "down_proj")):
        def pre_hook(mod, a, _src=src):
            x = a[0].reshape(-1, a[0].shape[-1]).float()
            Hs[_src].addmm_(x.T, x)
        hooks.append(proj_module(layer, name).register_forward_pre_hook(pre_hook))
    ref = torch.empty_like(inps)
    mb = args.micro_batch
    for b in range(0, inps.shape[0], mb):
        ref[b:b + mb] = run_layer(inps[b:b + mb].to(DEV)).cpu()
    for h in hooks:
        h.remove()
    held_ref = torch.cat([run_layer(held_inp[b:b + mb].to(DEV)).cpu() for b in range(0, held_inp.shape[0], mb)])
    T = inps.shape[0] * inps.shape[1]
    Hs = {k: v.cpu() for k, v in Hs.items()}
    del layer
    torch.cuda.empty_cache()
    print(f"[2/5] Hessians captured over {T} tokens: " +
          ", ".join(f"{k} {tuple(v.shape)}" for k, v in Hs.items()))

    # ---- rotations (shared per input space) ----
    rots = {k: BlockRHT(d, ROT_SEED[k]) for k, d in dims.items()}
    Hrot_cache = {}
    vq = None
    nf4, nf3 = nf_levels(4), nf_levels(3)
    print(f"      NF4 levels: {[round(v, 4) for v in nf4.tolist()]}")
    print(f"      NF3 levels: {[round(v, 4) for v in nf3.tolist()]}")

    # ---- quantize ----
    print("[3/5] Quantizing layer 0 in each format (GPTQ / LDLQ on calibration Hessians)...")
    shipped = load_stage3_layer0(args.stage3_dir) if "stage3-ckpt" in formats else None
    if "stage3-ckpt" in formats and shipped is None:
        print(f"      {args.stage3_dir} not found - skipping stage3-ckpt row")
        formats.remove("stage3-ckpt")

    results, What = {}, {}
    for fmt in formats:
        tf = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        results[fmt] = {"proj": {}}
        What[fmt] = {}
        notes = []
        for name in ALL_PROJS:
            src = H_SOURCE[name]
            W = W16[name].to(DEV).float()
            if fmt == "stage3-ckpt":
                Wq = shipped[name].to(DEV).float()
            elif fmt == "baseline":
                H = Hs[src].to(DEV)
                Wq = gptq(W, H, build_int2_asym_g16(W, H.diagonal()), step=1, actorder=True)
                del H
            else:
                rot = rots[src]
                if src not in Hrot_cache:
                    Hrot_cache[src] = rot.conj(Hs[src])          # CPU fp32
                Hr = Hrot_cache[src].to(DEV)
                Wr = rot.fwd(W)
                if fmt == "nf4-h128":
                    Wq = gptq(Wr, Hr, build_nf_sym(Wr, Hr.diagonal(), nf4), step=1, actorder=True)
                elif fmt == "nf3-h128":
                    Wq = gptq(Wr, Hr, build_nf_sym(Wr, Hr.diagonal(), nf3), step=1, actorder=True)
                elif fmt == "e8-h128":
                    vq = vq or E8VQ()
                    qfn, beta = build_e8(Wr, vq)
                    notes.append(f"{name}:beta={beta:.1f}")
                    Wq = gptq(Wr, Hr, qfn, step=8, actorder=False)
                del Hr, Wr
                Wq = rot.inv(Wq)

            # metrics in original space with original Hessian
            H = Hs[src].to(DEV)
            D = Wq - W
            wsq = 10 * math.log10(W.double().pow(2).sum().item() / max(D.double().pow(2).sum().item(), 1e-30))
            noise = ((D @ H) * D).double().sum().item()
            signal = ((W @ H) * W).double().sum().item()
            results[fmt]["proj"][name] = dict(
                weight_sqnr_db=wsq,
                out_mse=noise / (T * W.shape[0]),
                out_sqnr_db=10 * math.log10(signal / max(noise, 1e-30)),
                w_sq=W.double().pow(2).sum().item(),
                d_sq=D.double().pow(2).sum().item(),
            )
            What[fmt][name] = Wq.half().cpu()
            del W, Wq, D, H
            torch.cuda.empty_cache()
        dt = time.perf_counter() - tf
        results[fmt]["quant_seconds"] = dt
        results[fmt]["quant_peak_vram_gib"] = torch.cuda.max_memory_allocated() / GIB
        r = results[fmt]["proj"]
        print(f"      {FORMATS[fmt]['label']:<24} {dt:6.1f}s  peak {results[fmt]['quant_peak_vram_gib']:.2f} GiB  "
              + "  ".join(f"{n.split('_')[0]}={r[n]['weight_sqnr_db']:.2f}dB" for n in ALL_PROJS)
              + (f"  [{', '.join(notes)}]" if notes else ""))

    # ---- full block evaluation ----
    print("[4/5] Full Layer 0 block forward (all 7 projections quantized) vs FP16...")
    layer = Qwen3DecoderLayer(cfg, layer_idx=0).to(device=DEV, dtype=torch.float16).eval()
    for sf in {wmap[k] for k in wmap if k.startswith(prefix)}:
        with safe_open(hf_hub_download(args.repo_id, sf, local_files_only=True), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    mod = layer
                    parts = k[len(prefix):].split(".")
                    for p in parts[:-1]:
                        mod = getattr(mod, p)
                    getattr(mod, parts[-1]).data.copy_(f.get_tensor(k).to(DEV, torch.float16))
    for fmt in formats:
        for name in ALL_PROJS:
            proj_module(layer, name).weight.data.copy_(What[fmt][name].to(DEV))
        mse_sum = upd_sig = 0.0
        for b in range(0, inps.shape[0], mb):
            x = inps[b:b + mb].to(DEV)
            y = run_layer(x).float()
            r_ = ref[b:b + mb].to(DEV).float()
            mse_sum += (y - r_).pow(2).double().sum().item()
            upd_sig += (r_ - x.float()).pow(2).double().sum().item()
        dom_noise, dom_sig = {}, {}
        for b in range(0, held_inp.shape[0], mb):
            xh = held_inp[b:b + mb].to(DEV)
            yh = run_layer(xh).float()
            rh = held_ref[b:b + mb].to(DEV).float()
            for i in range(xh.shape[0]):
                d = held_domains[b + i]
                dom_noise[d] = dom_noise.get(d, 0.0) + (yh[i] - rh[i]).pow(2).double().sum().item()
                dom_sig[d] = dom_sig.get(d, 0.0) + (rh[i] - xh[i].float()).pow(2).double().sum().item()
        h_noise, h_sig = sum(dom_noise.values()), sum(dom_sig.values())
        tot = sum(v["w_sq"] for v in results[fmt]["proj"].values())
        err = sum(v["d_sq"] for v in results[fmt]["proj"].values())
        results[fmt]["block"] = dict(
            calib_mse=mse_sum / ref.numel(),
            calib_update_sqnr_db=10 * math.log10(upd_sig / max(mse_sum, 1e-30)),
            heldout_mse=h_noise / held_ref.numel(),
            heldout_domain_update_sqnr_db={d: 10 * math.log10(dom_sig[d] / max(dom_noise[d], 1e-30)) for d in dom_noise},
            heldout_update_sqnr_db=10 * math.log10(h_sig / max(h_noise, 1e-30)),
            weight_sqnr_all7_db=10 * math.log10(tot / err),
        )
        results[fmt]["vram"] = vram_projection(fmt, cfg)
    del layer
    torch.cuda.empty_cache()

    # ---- report ----
    print("[5/5] Results\n")
    lbl = lambda f: FORMATS[f]["label"]
    w = 24
    print(f"TABLE 1 - Per-projection accuracy on {T:,} real calibration tokens "
          "(wSQNR = weight SQNR dB; oSQNR = output SQNR dB; MSE = mean squared output error)")
    hdr = f"{'Format':<{w}}" + "".join(f"| {n:^30}" for n in REPORT_PROJS)
    sub = f"{'':<{w}}" + "".join(f"| {'wSQNR':>6} {'oSQNR':>6} {'out MSE':>15} " for _ in REPORT_PROJS)
    print(hdr)
    print(sub)
    print("-" * len(sub))
    for fmt in formats:
        row = f"{lbl(fmt):<{w}}"
        for n in REPORT_PROJS:
            p = results[fmt]["proj"][n]
            row += f"| {p['weight_sqnr_db']:6.2f} {p['out_sqnr_db']:6.2f} {p['out_mse']:15.4e} "
        print(row)

    print("\nTABLE 2 - Full Layer 0 block (all 7 projections quantized) vs exact FP16 block output")
    print(f"{'Format':<{w}}| {'wSQNR all7':>10} | {'calib MSE':>11} | {'calib updSQNR':>13} | "
          f"{'held-out MSE':>12} | {'held updSQNR':>12} | {'quant time':>10}")
    print("-" * 104)
    for fmt in formats:
        b = results[fmt]["block"]
        print(f"{lbl(fmt):<{w}}| {b['weight_sqnr_all7_db']:8.2f}dB | {b['calib_mse']:11.4e} | "
              f"{b['calib_update_sqnr_db']:11.2f}dB | {b['heldout_mse']:12.4e} | "
              f"{b['heldout_update_sqnr_db']:10.2f}dB | {results[fmt]['quant_seconds']:8.1f}s")
    print("  held-out updSQNR by domain:")
    for fmt in formats:
        dd = results[fmt]["block"]["heldout_domain_update_sqnr_db"]
        print(f"    {lbl(fmt):<24}" + "  ".join(f"{d}={v:6.2f}dB" for d, v in dd.items()))
    print("  updSQNR = ||FP16 block update (out - x)||^2 / ||quantized out - FP16 out||^2 "
          "(the residual stream x itself is excluded from the signal)")

    print(f"\nTABLE 3 - Projected 36-layer VRAM (GiB, the unit behind the 3.23/3.28 figures) and RTX 3050 Ti decode cost")
    print(f"{'Format':<{w}}| {'bpw':>5} | {'static':>6} | {'peak':>6} | {'headroom':>8} | {'KV ctx':>7} | "
          f"{'wt ms/tok':>9} | {'complexity':<13}| decode work per weight")
    print("-" * 150)
    for fmt in formats:
        v = results[fmt]["vram"]
        ops, cx = KERNEL_NOTES[fmt]
        print(f"{lbl(fmt):<{w}}| {v['bpw']:5.3f} | {v['static_gib']:6.2f} | {v['peak_gib']:6.2f} | "
              f"{v['headroom_gib']:8.2f} | {v['kv_tokens']:7d} | {v['weight_ms_floor']:9.1f} | {cx:<13}| {ops}")
    print(f"  peak = static + {STAGE3_RUNTIME_OVERHEAD_GIB:.2f} GiB measured Stage 3 runtime overhead; KV ctx = extra "
          f"context tokens (FP16 KV, {2 * cfg.num_hidden_layers * cfg.num_key_value_heads * proj_shapes(cfg)[1] * 2 // 1024} KiB/token) "
          f"that fit in the headroom")
    print(f"  wt ms/tok = time to stream every quantized weight once at {GPU_BW_GBPS:.0f} GB/s (theoretical floor). "
          f"Stage 3 measures ~130 ms/token today, so per-token time is dominated by the CPU lm_head and launch overhead, not weight bytes.")

    os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.json_out}  |  total wall time {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
