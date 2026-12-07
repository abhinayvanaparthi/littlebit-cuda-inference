"""
blame_nf4_layers.py - where does Stage 4's divergence from the untouched model come from?

Fake-quant ablation on the held-out split (32 x 512, 8 per domain, teacher-forced): the original Qwen3-8B is
streamed layer by layer (stock HF Qwen3DecoderLayer, fp16, as bench_fp16_vs_nf4.py) while several variants of the
residual stream are carried through the same pass. A variant replaces some projections with the Stage 4 weights
(the checkpoint's NF4 codes x scales, un-rotated: W = R^T W', exactly what the runtime multiplies by), so one
streaming pass scores all of them:
  fp16      reference (nothing quantized)
  all       every projection of every layer quantized (should reproduce bench_fp16_vs_nf4's KL 0.035)
  P:<proj>  one projection type quantized in all 36 layers (q, k, v, o, gate, up, down)
  L:<i>     only decoder layer i quantized (all 7 projections)
Metrics per variant vs fp16: KL(P_fp16 || P_variant) at T=1 (overall + per domain), top-1 agreement, perplexity
change (overall + code). Two passes keep the CPU copies of the residual streams under ~3.5 GB RAM.

Library use (shootout_nf4_recipes.py): NF4Source (dequantized checkpoint weights), stream_eval (generic multi-variant
layer-streamed evaluation), score_variants.
Run:  .\\run_with_msvc.bat blame_nf4_layers.py   (logs/blame_nf4_layers.{log,json})
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

from bench_fp16_vs_nf4 import DEV, REPO, FP16Source, causal_mask, logits_fp32
from bench_nf4_graph import Tee
from calib_dataset import load_calibration
from cuda_nf4_hadamard_ops import BlockRHT, GROUP_SIZE, unpack_nf4

NF4_CKPT = "./qwen3-8b-nf4-hadamard"
PROJS = ["q", "k", "v", "o", "gate", "up", "down"]
HF_NAME = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
           "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def fused_layout(cfg):
    q, kv, ff = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim, cfg.intermediate_size
    return {"self_attn.qkv_proj": [("q", q), ("k", kv), ("v", kv)], "self_attn.o_proj": [("o", cfg.hidden_size)],
            "mlp.gate_up_proj": [("gate", ff), ("up", ff)], "mlp.down_proj": [("down", cfg.hidden_size)]}


@torch.no_grad()
def dequant_unrotate(qweight, scales, signs, lut, chunk=4096):
    """Original-space fp16 weight [rows, K] on the GPU: R^T (lut[codes] * scale)."""
    rows, k = qweight.shape[0], qweight.shape[1] * 8
    rot = BlockRHT(signs.float())
    out = torch.empty(rows, k, dtype=torch.float16, device=DEV)
    for r in range(0, rows, chunk):
        w = lut[unpack_nf4(qweight[r:r + chunk].to(DEV))] * scales[r:r + chunk].to(DEV).float().repeat_interleave(
            GROUP_SIZE, 1)
        out[r:r + chunk] = rot.inv(w).half()
    return out


class NF4Source:
    """Dequantized Stage 4 projections, original space, keyed by short projection name (q, k, ..., down)."""

    def __init__(self, cfg, ckpt=NF4_CKPT):
        self.ckpt, self.layout = ckpt, fused_layout(cfg)
        self.wmap = json.load(open(os.path.join(ckpt, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
        self.lut = self._get("nf4_lut").float().to(DEV)

    def _get(self, key):
        with safe_open(os.path.join(self.ckpt, self.wmap[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def layer(self, li, need=None):
        out = {}
        for fused, parts in self.layout.items():
            if need is not None and not any(p in need for p, _ in parts):
                continue
            pre = f"model.layers.{li}.{fused}."
            w = dequant_unrotate(self._get(pre + "qweight"), self._get(pre + "scales"), self._get(pre + "signs"),
                                 self.lut)
            r0 = 0
            for p, n in parts:
                out[p] = w[r0:r0 + n]
                r0 += n
        return out


class Variant:
    """name; start = first layer where it differs from fp16; weights(li) -> {proj: fp16 cuda tensor} overrides."""

    def __init__(self, name, start, weights):
        self.name, self.start, self.weights, self.h = name, start, weights, None


@torch.no_grad()
def stream_eval(ids, variants, cfg, src, first=0, last=None, h_first=None, bs=8, keep_fp16_at=None, log_every=6):
    """Streams the original layers first..last-1 once and carries every variant's residual stream through it.
    h_first: fp16 residual at layer `first` input (CPU [S, T, D]); None = embeddings (first must be 0).
    Returns (final-norm hidden per variant name incl. 'fp16' on CPU, {layer: fp16 residual snapshot})."""
    last = cfg.num_hidden_layers if last is None else last
    s_n, t_n = ids.shape
    if h_first is None:
        emb = src.get("model.embed_tokens.weight").to(torch.float16)
        h_first = F.embedding(ids, emb)
        del emb
    h_fp = h_first.clone()
    pos = torch.arange(t_n, device=DEV).unsqueeze(0)
    rope = Qwen3RotaryEmbedding(config=cfg).to(DEV)
    pe = rope(torch.empty(1, t_n, cfg.hidden_size, device=DEV, dtype=torch.float16), pos)
    mask = causal_mask(cfg, torch.empty(1, t_n, cfg.hidden_size, device=DEV, dtype=torch.float16), pos)
    snaps = {}
    t0 = time.perf_counter()
    for li in range(first, last):
        if keep_fp16_at is not None and li in keep_fp16_at:
            snaps[li] = h_fp.clone()
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(cfg, layer_idx=li)
        pre = f"model.layers.{li}."
        sd = {k[len(pre):]: src.get(k).to(DEV, torch.float16) for k in src.wmap if k.startswith(pre)}
        layer.load_state_dict(sd, strict=True, assign=True)
        layer = layer.eval()
        orig = {p: layer.get_submodule(HF_NAME[p]).weight.data for p in PROJS}
        for v in variants:                                     # a variant forks from fp16 at its start layer
            if v.h is None and v.start <= li:                  # (or arrives with its own residual preset)
                v.h = h_fp.clone()
        runs = [(v, v.weights(li)) for v in variants if v.h is not None] + [(None, {})]
        for v, over in runs:
            h = h_fp if v is None else v.h
            for p, w in over.items():
                layer.get_submodule(HF_NAME[p]).weight.data = w
            for b in range(0, s_n, bs):
                x = h[b:b + bs].to(DEV)
                out = layer(x, attention_mask=mask, position_embeddings=pe, position_ids=pos, use_cache=False)
                h[b:b + bs] = (out[0] if isinstance(out, tuple) else out).cpu()
            for p in over:
                layer.get_submodule(HF_NAME[p]).weight.data = orig[p]
            del over
        del layer, sd, orig, runs
        torch.cuda.empty_cache()
        if (li + 1 - first) % log_every == 0 or li == last - 1:
            print(f"    [stream] layer {li + 1}/{last} ({time.perf_counter() - t0:.0f}s, "
                  f"{sum(v.h is not None for v in variants)} variants live)", flush=True)
    if last < cfg.num_hidden_layers:
        return {"fp16": h_fp, **{v.name: v.h for v in variants}}, snaps
    norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(DEV, torch.float16)
    norm.weight.data.copy_(src.get("model.norm.weight"))
    outs = {}
    for name, h in [("fp16", h_fp)] + [(v.name, v.h) for v in variants]:
        for b in range(0, s_n, bs):
            h[b:b + bs] = norm(h[b:b + bs].to(DEV)).cpu()
        outs[name] = h
    for v in variants:
        v.h = None
    return outs, snaps


@torch.no_grad()
def score_variants(ids, domains, hid, src, ref="fp16", chunk=256):
    """KL(P_ref || P_v) T=1, top-1 agreement and NLL per position for every variant -> summary dicts."""
    w16 = src.get("lm_head.weight").to(DEV, torch.float16)
    s_n, t_n = ids.shape
    names = [n for n in hid if n != ref]
    kl = {n: torch.empty(s_n, t_n - 1, dtype=torch.float64) for n in names}
    ag = {n: torch.empty(s_n, t_n - 1, dtype=torch.bool) for n in names}
    nll = {n: torch.empty(s_n, t_n - 1, dtype=torch.float64) for n in [ref] + names}
    for s in range(s_n):
        y = ids[s, 1:].to(DEV)
        for a in range(0, t_n - 1, chunk):
            b = min(t_n - 1, a + chunk)
            lr = torch.log_softmax(logits_fp32(hid[ref][s, a:b].to(DEV), w16), -1)
            nll[ref][s, a:b] = -lr.gather(-1, y[a:b, None])[:, 0].double().cpu()
            top_r = lr.argmax(-1)
            pr = lr.exp()
            for n in names:
                lq = torch.log_softmax(logits_fp32(hid[n][s, a:b].to(DEV), w16), -1)
                kl[n][s, a:b] = (pr * (lr - lq)).sum(-1).clamp_min(0).double().cpu()
                ag[n][s, a:b] = (lq.argmax(-1) == top_r).cpu()
                nll[n][s, a:b] = -lq.gather(-1, y[a:b, None])[:, 0].double().cpu()
                del lq
            del lr, pr
    del w16
    torch.cuda.empty_cache()
    out = {}
    doms = sorted(set(domains))
    for n in names:
        r = {"kl": kl[n].mean().item(), "top1_agree_pct": 100 * ag[n].double().mean().item(),
             "ppl_delta_pct": 100 * ((nll[n].mean() - nll[ref].mean()).exp().item() - 1)}
        for d in doms:
            rows = [i for i, x in enumerate(domains) if x == d]
            r[f"kl_{d}"] = kl[n][rows].mean().item()
            r[f"ppl_delta_{d}_pct"] = 100 * ((nll[n][rows].mean() - nll[ref][rows].mean()).exp().item() - 1)
        out[n] = r
    return out


def fmt_row(name, r):
    web = (f" web {r['kl_web']:.5f}" if "kl_web" in r else "")
    webp = (f", web {r['ppl_delta_web_pct']:+.2f}%" if "kl_web" in r else "")
    return (f"{name:9s} KL {r['kl']:.5f} | prose {r['kl_prose']:.5f} chat {r['kl_chat']:.5f} code {r['kl_code']:.5f} "
            f"math {r['kl_math']:.5f}{web} | top-1 {r['top1_agree_pct']:.2f}% | dPPL {r['ppl_delta_pct']:+.2f}% "
            f"(code {r['ppl_delta_code_pct']:+.2f}%, prose {r['ppl_delta_prose_pct']:+.2f}%{webp})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-at", type=int, default=18, help="layer-only variants >= this run in a second pass")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    base = f"logs/blame_nf4_layers{args.tag}"
    sys.stdout = Tee(base + ".log")
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = AutoConfig.from_pretrained(REPO, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(REPO, local_files_only=True)
    data = load_calibration(tok, verbose=False)
    ids, domains = data["heldout"], data["heldout_domains"]
    src, nf4 = FP16Source(REPO), NF4Source(cfg)
    L = cfg.num_hidden_layers
    cache = {}

    def q_layer(li, need):
        key = (li, tuple(sorted(need)))
        if cache.get("li") != li:
            cache.clear()
            cache["li"] = li
            cache["w"] = nf4.layer(li)
        return {p: cache["w"][p] for p in need}

    def only_layer(i):
        return lambda li: q_layer(li, PROJS) if li == i else {}

    def proj_all(p):
        return lambda li: q_layer(li, [p])

    t0 = time.perf_counter()
    v1 = [Variant("all", 0, lambda li: q_layer(li, PROJS))] + [Variant(f"P:{p}", 0, proj_all(p)) for p in PROJS]
    v1 += [Variant(f"L:{i}", i, only_layer(i)) for i in range(args.split_at)]
    print(f"[pass 1] {len(v1)} variants over layers 0-{L - 1}")
    hid, snaps = stream_eval(ids, v1, cfg, src, keep_fp16_at={args.split_at})
    res = score_variants(ids, domains, hid, src)
    del hid
    print(f"[pass 1] done ({time.perf_counter() - t0:.0f}s)")
    v2 = [Variant(f"L:{i}", i, only_layer(i)) for i in range(args.split_at, L)]
    print(f"[pass 2] {len(v2)} variants over layers {args.split_at}-{L - 1}")
    hid, _ = stream_eval(ids, v2, cfg, src, first=args.split_at, h_first=snaps[args.split_at])
    res.update(score_variants(ids, domains, hid, src))
    del hid
    print(f"[pass 2] done ({time.perf_counter() - t0:.0f}s)")

    print("\n[all / per projection type]")
    for n in ["all"] + [f"P:{p}" for p in PROJS]:
        print("  " + fmt_row(n, res[n]))
    lay = sorted(range(L), key=lambda i: -res[f"L:{i}"]["kl"])
    tot = sum(res[f"L:{i}"]["kl"] for i in range(L))
    print(f"\n[per layer] sum of single-layer KLs {tot:.5f} vs all-layers {res['all']['kl']:.5f}; ranked:")
    for i in lay:
        print("  " + fmt_row(f"L:{i}", res[f"L:{i}"]))
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"[done] {time.perf_counter() - t0:.0f}s -> {base}.json")


if __name__ == "__main__":
    main()
