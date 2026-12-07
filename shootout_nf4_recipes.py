"""
shootout_nf4_recipes.py - head-to-head of zero-extra-VRAM Stage 4 quantization recipes on a layer subset.

For each recipe the decoder layers in --layers are re-quantized from the original FP16 weights (same rotation seeds,
same GPTQ core as quantize_qwen3_nf4_hadamard.py); every other layer stays FP16. The held-out split (32 x 512, 8 per
domain) is pushed through the quantized subset, then the remaining original layers are streamed once for all recipes
(blame_nf4_layers.stream_eval) and each recipe is scored against the untouched model: KL(P_fp16 || P_recipe), per
domain, top-1 agreement, perplexity change (overall / code / prose).

Recipes (combinable switches):
  base  current Stage 4: diverse 128 x 512 calibration, GPTQ target W X_q (inputs from the quantized upstream),
        QLoRA NF4 LUT, activation-weighted clip search, G=128.
  A     broader calibration (calib_dataset.BROAD_MIX: 256 x 512, C4 web prose instead of wikitext, MBPP + Python
        instruction chats, UltraChat, GSM8K).
  B     GPTAQ-style asymmetric target: minimise ||W_q X_q - W X_fp||^2 (X_fp = inputs the untouched model sees).
        Closed form: W* = W C H^-1 with H = X_q X_q^T, C = X_fp X_q^T (both damped like GPTQ), then ordinary GPTQ of
        W* on H.  Same runtime format.
  C1    per-linear fitted 16-level LUT (Lloyd-Max on the Hessian-diagonal-weighted normalised rotated weights,
        alternated with the clip search; 64 bytes per fused linear, the kernel already reads a per-module LUT).
  C2    post-GPTQ polish: coordinate descent on the codes against the full Hessian objective (W - Q) H (W - Q)^T,
        then a per-row least-squares refit of the group scales (fp16), 2 rounds; a row keeps the result only if
        its objective improved.
  D     G=64 groups for one fused linear type (--d-target), costing extra scale bytes (reported).
Writes logs/shootout_nf4_recipes{tag}.{log,json}. GPU: one FP16 layer (+ its FP16 twin for B) + solver, < 3 GB.
Run:  .\\run_with_msvc.bat shootout_nf4_recipes.py [--layers 0,1,2,3] [--recipes base,A,B,C1,C2,ABC,D]
      .\\run_with_msvc.bat shootout_nf4_recipes.py --layers 0,1 --recipes Bd --check-ckpt ./qwen3-8b-nf4-stage5-smoke
      (Stage 5 smoke: the quantizer's --gptaq --gptaq-damp 0.1 output must reproduce recipe Bd)
"""
import argparse
import json
import math
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

from bench_fp16_vs_nf4 import DEV, REPO, FP16Source
from bench_nf4_graph import Tee
from blame_nf4_layers import NF4Source, Variant, fmt_row, score_variants, stream_eval
from calib_dataset import BROAD_MIX, load_c4_heldout, load_calibration
from cuda_nf4_hadamard_ops import NF4_LEVELS, BlockRHT, random_signs, unpack_nf4
from quantize_qwen3_nf4_hadamard import CPU_CHOLESKY_ABOVE_K, gptaq_target, sign_seed  # noqa: F401

BASE_SEED = 20261206
CHECK = {}
PREFIX = {}
FUSED = ["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"]
RECIPES = {
    "base": {},
    "A": {"calib": "broad"},
    "B": {"gptaq": True},
    "C1": {"lut": "fit"},
    "C2": {"polish": True},
    "C": {"lut": "fit", "polish": True},
    "BC": {"gptaq": True, "lut": "fit", "polish": True},
    "BC2": {"gptaq": True, "polish": True},
    "Bd": {"gptaq": True, "gptaq_damp": 0.1},
    "BdC2": {"gptaq": True, "gptaq_damp": 0.1, "polish": True},
    "AB": {"calib": "broad", "gptaq": True},
    "ABC": {"calib": "broad", "gptaq": True, "lut": "fit", "polish": True},
    "D": {"g64": True},
}


# ---------------------------------------------------------------------------------------------- quantizer core
def mids_of(lut):
    return (lut[1:] + lut[:-1]) / 2


@torch.no_grad()
def scale_search(W_cpu, hdiag, lut, g, chunk=1024):
    """Per-group scale = alpha * absmax, alpha in linspace(0.5, 1, 11) minimising the hdiag-weighted error (fp16)."""
    N, K = W_cpu.shape
    ng = K // g
    mids = mids_of(lut)
    a2 = hdiag.clamp(min=1e-8).to(DEV).view(1, ng, g)
    out = torch.empty(N, ng, device=DEV)
    top = lut.abs().max()
    for r in range(0, N, chunk):
        Wg = W_cpu[r:r + chunk].to(DEV).reshape(-1, ng, g)
        amax = (Wg.abs().amax(-1) / top).clamp(min=1e-8)
        best_loss = torch.full_like(amax, float("inf"))
        best = torch.empty_like(amax)
        for a in torch.linspace(0.50, 1.00, 11).tolist():
            s = (amax * a).half().float()
            q = lut[torch.bucketize(Wg / s.unsqueeze(-1), mids)] * s.unsqueeze(-1)
            loss = ((Wg - q).pow(2) * a2).sum(-1)
            m = loss < best_loss
            best_loss = torch.where(m, loss, best_loss)
            best = torch.where(m, s, best)
        out[r:r + chunk] = best
    return out


@torch.no_grad()
def fit_lut(W_cpu, hdiag, g, iters=4, chunk=2048):
    """Lloyd-Max 16-level LUT for this linear: alternate clip search and weighted centroid update.
    Weight of an element = hdiag[col] * scale^2 (its error in weight units, as the clip search measures it)."""
    lut = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=DEV)
    N, K = W_cpu.shape
    hd = hdiag.to(DEV).clamp(min=1e-8)
    for _ in range(iters):
        sc = scale_search(W_cpu, hdiag, lut, g)
        mids = mids_of(lut)
        num = torch.zeros(16, dtype=torch.float64, device=DEV)
        den = torch.zeros(16, dtype=torch.float64, device=DEV)
        for r in range(0, N, chunk):
            s = sc[r:r + chunk].repeat_interleave(g, 1)
            z = W_cpu[r:r + chunk].to(DEV) / s
            c = torch.bucketize(z, mids)
            a = hd.view(1, K) * s * s
            num.index_add_(0, c.flatten(), (a * z).flatten().double())
            den.index_add_(0, c.flatten(), a.flatten().double())
        new = torch.where(den > 0, num / den.clamp(min=1e-30), lut.double()).float()
        lut = torch.sort(new).values
    return lut


@torch.no_grad()
def gptq(W_cpu, Hr_cpu, lut, g, scales, blocksize=128, damp_ratio=0.01):
    """GPTQ (actorder, Cholesky-damped) with fixed per-group scales; identical to quantize_qwen3_nf4_hadamard.gptq_nf4
    for g=128 and the NF4 LUT. Returns codes uint8 [N, K] (GPU)."""
    N, K = W_cpu.shape
    mids = mids_of(lut)
    diag_cpu = Hr_cpu.diagonal().clone()
    perm = torch.argsort(diag_cpu, descending=True)
    invperm = torch.argsort(perm)
    Hp = Hr_cpu.index_select(0, perm).index_select(1, perm)
    Hp.diagonal().add_(damp_ratio * diag_cpu.mean())
    Hp = Hp.to("cpu" if K > CPU_CHOLESKY_ABOVE_K else DEV)
    for attempt in range(4):
        L, info = torch.linalg.cholesky_ex(Hp)
        if int(info) == 0:
            break
        Hp.diagonal().add_(damp_ratio * diag_cpu.mean() * (10 ** attempt))
    del Hp
    Hinv = torch.cholesky_inverse(L)
    del L
    U = torch.linalg.cholesky(Hinv, upper=True).to(DEV)
    del Hinv
    torch.cuda.empty_cache()
    W = W_cpu.index_select(1, perm).to(DEV)
    group_of = (perm // g).tolist()
    codes = torch.empty(N, K, dtype=torch.uint8, device=DEV)
    for i in range(0, K, blocksize):
        i_end = min(i + blocksize, K)
        W1 = W[:, i:i_end]
        U1 = U[i:i_end, i:i_end]
        Err = torch.empty_like(W1)
        for j in range(i_end - i):
            s = scales[:, group_of[i + j]]
            w = W1[:, j]
            c = torch.bucketize(w / s, mids)
            codes[:, i + j] = c.to(torch.uint8)
            err = (w - lut[c] * s) / U1[j, j]
            W1[:, j:] -= err.unsqueeze(1) * U1[j, j:].unsqueeze(0)
            Err[:, j] = err
        if i_end < K:
            W[:, i_end:] -= Err @ U[i:i_end, i_end:]
    del U, W
    return codes[:, invperm.to(DEV)]


@torch.no_grad()
def hloss_rows(E, H, chunk=2048):
    """Per-row e H e^T (fp64) for E [N, K] on the GPU."""
    out = torch.empty(E.shape[0], dtype=torch.float64, device=DEV)
    for r in range(0, E.shape[0], chunk):
        e = E[r:r + chunk]
        out[r:r + chunk] = ((e @ H) * e).sum(-1).double()
    return out


@torch.no_grad()
def refit_scales(W, H, codes, lut, scales, g, chunk=512, ridge=1e-6):
    """Per row: group scales s minimising (w - sum_g s_g c_g) H (...)^T with the codes fixed (fp16-rounded);
    rows whose objective does not improve keep their old scales."""
    N, K = W.shape
    ng = K // g
    new = scales.clone()
    for r in range(0, N, chunk):
        c = lut[codes[r:r + chunk].long()]                                  # [n, K] unit-scale values
        n = c.shape[0]
        A = torch.empty(n, ng, ng, device=DEV)
        for h in range(ng):
            Yh = c[:, h * g:(h + 1) * g] @ H[h * g:(h + 1) * g, :]            # [n, K]
            A[:, :, h] = (c * Yh).view(n, ng, g).sum(-1)
        b = (c * (W[r:r + chunk] @ H)).view(n, ng, g).sum(-1)
        A.diagonal(dim1=1, dim2=2).add_(ridge * A.diagonal(dim1=1, dim2=2).mean(-1, keepdim=True).clamp(min=1e-12))
        s = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1).clamp(min=1e-8).half().float()
        old = scales[r:r + chunk]
        e_old = W[r:r + chunk] - c * old.repeat_interleave(g, 1)
        e_new = W[r:r + chunk] - c * s.repeat_interleave(g, 1)
        better = hloss_rows(e_new, H) < hloss_rows(e_old, H)
        new[r:r + chunk] = torch.where(better.unsqueeze(1), s, old)
    return new


@torch.no_grad()
def polish(W_cpu, Hr_cpu, codes, scales, lut, g, rounds=2, blk=128):
    """Coordinate descent on codes for the exact objective (W - Q) H (W - Q)^T + scale refit. Returns
    (codes, scales, objective before, after)."""
    W = W_cpu.to(DEV)
    H = Hr_cpu.to(DEV)
    N, K = W.shape
    mids = mids_of(lut)
    hdiag = H.diagonal().clamp(min=1e-12)

    def deq():
        return lut[codes.long()] * scales.repeat_interleave(g, 1)

    before = hloss_rows(W - deq(), H).sum().item()
    for _ in range(rounds):
        E = W - deq()
        G = E @ H
        for i in range(0, K, blk):
            j1 = min(i + blk, K)
            D = torch.zeros(N, j1 - i, device=DEV)
            for j in range(i, j1):
                r = G[:, j] - hdiag[j] * E[:, j]
                s = scales[:, j // g]
                c = torch.bucketize((W[:, j] + r / hdiag[j]) / s, mids)
                e_new = W[:, j] - lut[c] * s
                d = e_new - E[:, j]
                E[:, j] = e_new
                codes[:, j] = c.to(torch.uint8)
                G[:, i:j1] += d.unsqueeze(1) * H[j, i:j1].unsqueeze(0)
                D[:, j - i] = d
            if j1 < K:
                G[:, j1:] += D @ H[i:j1, j1:]
        del E, G
        scales = refit_scales(W, H, codes, lut, scales, g)
    after = hloss_rows(W - deq(), H).sum().item()
    del W, H
    torch.cuda.empty_cache()
    return codes, scales, before, after


@torch.no_grad()
def quantize_linear(W_orig, H, seed, rc, g, C=None):
    """Rotate + (optional GPTAQ target, fitted LUT) + GPTQ + (optional polish). Returns (W_hat fp16 original space on
    the GPU, LUT, metrics)."""
    signs = random_signs(W_orig.shape[1], seed)
    rot = BlockRHT(signs)
    W_t = gptaq_target(W_orig, H, C, rc.get("gptaq_damp", 0.01)) if (rc.get("gptaq") and C is not None) else W_orig
    Hr = rot.conj(H)
    Wr = rot.fwd(W_t)
    hdiag = Hr.diagonal().clone()
    lut = fit_lut(Wr, hdiag, g) if rc.get("lut") == "fit" else torch.tensor(NF4_LEVELS, dtype=torch.float32,
                                                                              device=DEV)
    scales = scale_search(Wr, hdiag, lut, g)
    codes = gptq(Wr, Hr, lut, g, scales)
    m = {}
    if rc.get("polish"):
        codes, scales, b, a = polish(Wr, Hr, codes, scales, lut, g)
        m["polish_obj_gain_db"] = 10 * math.log10(b / max(a, 1e-30))
    N = W_orig.shape[0]
    W_hat = torch.empty(N, W_orig.shape[1], dtype=torch.float16, device=DEV)
    sig = noise = 0.0
    Hd = H.to(DEV)
    for r in range(0, N, 2048):
        w = rot.inv(lut[codes[r:r + 2048].long()] * scales[r:r + 2048].repeat_interleave(g, 1))
        d = W_orig[r:r + 2048].to(DEV) - w
        wo = W_orig[r:r + 2048].to(DEV)
        sig += ((wo @ Hd) * wo).double().sum().item()
        noise += ((d @ Hd) * d).double().sum().item()
        W_hat[r:r + 2048] = w.half()
    del Hd, codes
    m["out_sqnr_db"] = 10 * math.log10(sig / max(noise, 1e-30))
    m["lut"] = [round(v, 4) for v in lut.tolist()] if rc.get("lut") == "fit" else "nf4"
    return W_hat, m


# ---------------------------------------------------------------------------------------------- per-layer driver
def load_layer(cfg, src, li):
    layer = Qwen3DecoderLayer(cfg, layer_idx=li).to(device=DEV, dtype=torch.float16).eval()
    pre = f"model.layers.{li}."
    layer.load_state_dict({k[len(pre):]: src.get(k).to(torch.float16) for k in src.wmap if k.startswith(pre)},
                          strict=True)
    return layer


@torch.no_grad()
def run_recipe(name, rc, args, cfg, src, calib_ids, held_emb, d_target):
    """Quantizes args.layers with recipe rc. Returns (held-out residual at layer max+1 input, per-layer stats)."""
    T = calib_ids.shape[1]
    mb = args.micro_batch
    pos = torch.arange(T, device=DEV).unsqueeze(0)
    pe = Qwen3RotaryEmbedding(cfg).to(DEV)(torch.empty(1, T, cfg.hidden_size, device=DEV, dtype=torch.float16), pos)
    start, last = min(args.layers), max(args.layers)
    key = (calib_ids.data_ptr(), start)
    if key not in PREFIX:                       # untouched layers 0..start-1: computed once per calibration set
        emb = src.get("model.embed_tokens.weight").to(torch.float16)
        xq, hq = F.embedding(calib_ids, emb), held_emb.clone()
        del emb
        for li in range(start):
            lyr = load_layer(cfg, src, li)
            for t in (xq, hq):
                for b in range(0, t.shape[0], mb):
                    o = lyr(t[b:b + mb].to(DEV), attention_mask=None, position_embeddings=pe, position_ids=pos)
                    t[b:b + mb] = (o[0] if isinstance(o, tuple) else o).cpu()
            del lyr
            torch.cuda.empty_cache()

        PREFIX[key] = (xq, hq)
    xq, hq = PREFIX[key][0].clone(), PREFIX[key][1].clone()                 # calibration stream (quantized model)
    xf = xq.clone() if rc.get("gptaq") else None                            # FP16 teacher stream
    S = xq.shape[0]
    stats = []
    for li in range(start, last + 1):
        t0 = time.perf_counter()
        layer = load_layer(cfg, src, li)

        def fwd(lyr, x):
            out = lyr(x, attention_mask=None, position_embeddings=pe, position_ids=pos)
            return out[0] if isinstance(out, tuple) else out

        if li not in args.layers:                                           # FP16 pass-through
            for b in range(0, S, mb):
                xq[b:b + mb] = fwd(layer, xq[b:b + mb].to(DEV)).cpu()
                if xf is not None:
                    xf[b:b + mb] = fwd(layer, xf[b:b + mb].to(DEV)).cpu()
            for b in range(0, hq.shape[0], mb):
                hq[b:b + mb] = fwd(layer, hq[b:b + mb].to(DEV)).cpu()
            del layer
            torch.cuda.empty_cache()
            continue
        fp = load_layer(cfg, src, li) if xf is not None else None           # untouched twin (teacher path)
        attn, mlp = layer.self_attn, layer.mlp
        st = {"layer": li}

        def collect(target_fn, dim):
            """H = sum x_q x_q^T over the calibration set at a linear's input; C = sum x_fp x_q^T (GPTAQ)."""
            H = torch.zeros(dim, dim, device=DEV)
            C = torch.zeros(dim, dim, device=DEV) if fp is not None else None
            for b in range(0, S, mb):
                a = target_fn(layer, xq[b:b + mb].to(DEV)).reshape(-1, dim).float()
                H.addmm_(a.T, a)
                if C is not None:
                    f = target_fn(fp, xf[b:b + mb].to(DEV)).reshape(-1, dim).float()
                    C.addmm_(f.T, a)
                    del f
                del a
            Hc = H.cpu()
            Cc = C.cpu() if C is not None else None
            del H, C
            torch.cuda.empty_cache()
            return Hc, Cc

        def cap(mod_path):
            def fn(lyr, x):
                box = {}
                h = lyr.get_submodule(mod_path).register_forward_pre_hook(lambda m, a: box.__setitem__("x", a[0]))
                fwd(lyr, x)
                h.remove()
                return box["x"]
            return fn

        def attn_out(lyr, x):
            return lyr.self_attn(hidden_states=lyr.input_layernorm(x), attention_mask=None, position_embeddings=pe,
                                 position_ids=pos)[0]

        def gu_in(lyr, x):
            return lyr.post_attention_layernorm(x + attn_out(lyr, x))

        def quant(fused, parts, H, C):
            W = torch.cat([layer.get_submodule(p).weight.data for p in parts], 0).float().cpu()
            g = 64 if (rc.get("g64") and fused == d_target) else 128
            layer.to("cpu")
            if fp is not None:
                fp.to("cpu")
            torch.cuda.empty_cache()
            W_hat, m = quantize_linear(W, H, sign_seed(BASE_SEED, li, fused), rc, g, C)
            if CHECK and name in CHECK["recipes"]:                          # reimplementation == checkpoint?
                ref = CHECK["nf4"].layer(li)
                parts_short = [x for x, _ in CHECK["nf4"].layout[fused]]
                Wr = torch.cat([ref[x] for x in parts_short], 0)
                m["checkpoint_equal_pct"] = 100 * (Wr == W_hat).float().mean().item()
                m["checkpoint_rel_diff"] = ((Wr.float() - W_hat.float()).norm() / Wr.float().norm()).item()
                print(f"      [check] {fused}: {m['checkpoint_equal_pct']:.3f}% of weights identical to the "
                      f"checkpoint, rel. diff {m['checkpoint_rel_diff']:.2e}", flush=True)
                del ref, Wr
            layer.to(DEV)
            if fp is not None:
                fp.to(DEV)
            r0 = 0
            for p in parts:
                mod = layer.get_submodule(p)
                n = mod.weight.shape[0]
                mod.weight.data.copy_(W_hat[r0:r0 + n])
                r0 += n
            del W_hat, W
            torch.cuda.empty_cache()
            return m

        hs, ln = cfg.hidden_size, "input_layernorm"
        st["qkv"] = quant("self_attn.qkv_proj", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                          *collect(lambda lyr, x: lyr.input_layernorm(x), hs))
        st["o"] = quant("self_attn.o_proj", ["self_attn.o_proj"], *collect(cap("self_attn.o_proj"),
                                                                           cfg.num_attention_heads * cfg.head_dim))
        st["gate_up"] = quant("mlp.gate_up_proj", ["mlp.gate_proj", "mlp.up_proj"], *collect(gu_in, hs))
        st["down"] = quant("mlp.down_proj", ["mlp.down_proj"], *collect(cap("mlp.down_proj"), cfg.intermediate_size))
        # advance the streams; held-out error of this layer's output vs the untouched layer on the same input
        sig = noise = 0.0
        ref = load_layer(cfg, src, li) if fp is None else fp
        for b in range(0, hq.shape[0], mb):
            x = hq[b:b + mb].to(DEV)
            yq, yf = fwd(layer, x), fwd(ref, x)
            noise += (yq.float() - yf.float()).pow(2).double().sum().item()
            sig += (yf.float() - x.float()).pow(2).double().sum().item()
            hq[b:b + mb] = yq.cpu()
        st["heldout_update_sqnr_db"] = 10 * math.log10(sig / max(noise, 1e-30))
        for b in range(0, S, mb):
            if xf is not None:
                xf[b:b + mb] = fwd(fp, xf[b:b + mb].to(DEV)).cpu()
            xq[b:b + mb] = fwd(layer, xq[b:b + mb].to(DEV)).cpu()
        st["seconds"] = round(time.perf_counter() - t0, 1)
        stats.append(st)
        print(f"  [{name}] layer {li:2d} | {st['seconds']:5.1f}s | held-out update SQNR "
              f"{st['heldout_update_sqnr_db']:.2f} dB | oSQNR qkv/o/gu/down {st['qkv']['out_sqnr_db']:.2f}/"
              f"{st['o']['out_sqnr_db']:.2f}/{st['gate_up']['out_sqnr_db']:.2f}/{st['down']['out_sqnr_db']:.2f} dB"
              + (f" | polish gain {st['qkv']['polish_obj_gain_db']:.2f}/{st['o']['polish_obj_gain_db']:.2f}/"
                 f"{st['gate_up']['polish_obj_gain_db']:.2f}/{st['down']['polish_obj_gain_db']:.2f} dB"
                 if rc.get("polish") else ""), flush=True)
        del layer, fp, ref
        torch.cuda.empty_cache()
    return hq, stats


def extra_vram_mib(cfg, rc, d_target):
    """Extra device bytes vs Stage 4 for all 36 layers (LUTs: 64 B per fused linear; G=64: one more fp16 scale per
    64 weights of the target linear)."""
    L = cfg.num_hidden_layers
    q, kv, ff, hs = (cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim,
                     cfg.intermediate_size, cfg.hidden_size)
    shape = {"self_attn.qkv_proj": (q + 2 * kv, hs), "self_attn.o_proj": (hs, q), "mlp.gate_up_proj": (2 * ff, hs),
             "mlp.down_proj": (hs, ff)}
    extra = 0.0
    if rc.get("lut") == "fit":
        extra += 0.0                               # the runtime already holds a 64-byte LUT buffer per fused linear
    if rc.get("g64"):
        n, k = shape[d_target]
        extra += L * n * (k // 64 - k // 128) * 2
    return extra / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,1,2,3")
    ap.add_argument("--recipes", default="base,A,B,C1,C2,C,ABC,D")
    ap.add_argument("--d-target", default="mlp.down_proj", choices=FUSED)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--check-base", action="store_true", help="compare the base recipe's weights with Stage 4")
    ap.add_argument("--check-ckpt", default=None,
                    help="compare every recipe's dequantized weights with this checkpoint (e.g. a quantizer smoke run)")
    ap.add_argument("--extra-web", type=int, default=0,
                    help="append N x 512 held-out C4 sequences (validation shard 1, domain 'web') to the held-out set")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    args.layers = sorted(int(x) for x in args.layers.split(","))
    base = f"logs/shootout_nf4_recipes{args.tag}"
    sys.stdout = Tee(base + ".log")
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = AutoConfig.from_pretrained(REPO, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(REPO, local_files_only=True)
    data = load_calibration(tok, verbose=False)
    broad = load_calibration(tok, mix=BROAD_MIX, verbose=False)
    ids, domains = data["heldout"], list(data["heldout_domains"])
    if args.extra_web:
        ids = torch.cat([ids, load_c4_heldout(tok, args.extra_web)])
        domains += ["web"] * args.extra_web
    src = FP16Source(REPO)
    emb = src.get("model.embed_tokens.weight").to(torch.float16)
    held_emb = F.embedding(ids, emb)
    del emb
    if args.check_ckpt:
        CHECK["nf4"], CHECK["recipes"] = NF4Source(cfg, args.check_ckpt), set(args.recipes.split(","))
    elif args.check_base:
        CHECK["nf4"], CHECK["recipes"] = NF4Source(cfg), {"base"}
    res = {"args": vars(args), "recipes": {}}
    hid_at = {}
    t_all = time.perf_counter()
    for name in args.recipes.split(","):
        rc = RECIPES[name]
        calib = broad["calib"] if rc.get("calib") == "broad" else data["calib"]
        print(f"[{name}] {rc or 'current Stage 4 recipe'}; calibration {tuple(calib.shape)}; layers {args.layers}",
              flush=True)
        t0 = time.perf_counter()
        hid_at[name], stats = run_recipe(name, rc, args, cfg, src, calib, held_emb, args.d_target)
        res["recipes"][name] = {"switches": rc, "layer_stats": stats, "quant_seconds": round(time.perf_counter() - t0),
                                "extra_vram_mib": extra_vram_mib(cfg, rc, args.d_target)}
    # FP16 reference + all recipes through the remaining original layers in one stream
    first = max(args.layers) + 1
    print(f"[eval] streaming layers {first}-{cfg.num_hidden_layers - 1} for {len(hid_at)} recipes + fp16", flush=True)
    fp_first = held_emb.clone()
    if first > 0:                                   # fp16 residual at `first`: stream 0..first-1 with no variants
        fp_first, _ = stream_eval(ids, [], cfg, src, last=first)
        fp_first = fp_first["fp16"]
    variants = []
    for name, h in hid_at.items():
        v = Variant(name, first, lambda li: {})
        v.h = h
        variants.append(v)
    hid, _ = stream_eval(ids, variants, cfg, src, first=first, h_first=fp_first)
    scores = score_variants(ids, domains, hid, src)
    print(f"\n[result] layers {args.layers} re-quantized per recipe, all other layers FP16 "
          f"({time.perf_counter() - t_all:.0f}s total)")
    b = scores.get("base")
    for name in hid_at:
        r = scores[name]
        res["recipes"][name]["score"] = r
        rel = f" | KL vs base {100 * (r['kl'] / b['kl'] - 1):+.1f}%" if b and name != "base" else ""
        print("  " + fmt_row(name, r) + rel)
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"[done] -> {base}.json")


if __name__ == "__main__":
    main()
