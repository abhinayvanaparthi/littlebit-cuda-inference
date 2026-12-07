"""
bench_fp16_vs_nf4.py - Stage 4 (Hadamard + NF4 G128) vs the untouched FP16 Qwen3-8B on the held-out split.

Held-out = calib_dataset's held-out split (32 x 512 tokens: 8 each prose / chat / code / math, source rows
disjoint from the calibration set). Teacher-forced, every position: 32 x 511 next-token predictions.

  * FP16 reference: the original Qwen/Qwen3-8B safetensors (HF cache), streamed one decoder layer at a time onto
    the GPU (16 GB of weights never fit 4 GB VRAM or comfortably 16 GB RAM). Each layer is a stock HF
    Qwen3DecoderLayer (fp16, sdpa) called exactly as Qwen3Model.forward calls it (same create_causal_mask, rotary
    embedding, position ids); each sequence runs alone (batch 1), all 32 hidden states stay on the GPU.
  * Stage 4: load_nf4_model + the HF full-sequence forward (the eager path; the production chunked prefill gives
    bit-identical last-position logits and the CUDA-graph decode differs at the fp16 noise floor).
  * Both final hidden states go through the same original FP16 lm_head in fp32 (vocab-chunked fp32 matmul), so
    the comparison isolates the 36 quantized layers (embed_tokens / final norm / lm_head are checked identical).

Control: the same original model run natively in bf16 (its released dtype). bf16 vs fp16 shows the noise floor
of the number format alone, and checks that running the original in fp16 does not degrade it.
Metrics: perplexity (FP16, BF16, Stage 4), KL(P_ref || P_cand) at T = 1 and T = 0.7, top-1 agreement, top-1
next-token accuracy of each; overall and per domain. Hidden states are cached in calib_cache/ (--reuse).
Run:  .\\run_with_msvc.bat bench_fp16_vs_nf4.py   (logs/bench_fp16_vs_nf4.{log,json})
"""
import argparse
import gc
import json
import os
import sys
import time

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

from bench_nf4_graph import Tee
from calib_dataset import CACHE_DIR, load_calibration

DEV = "cuda:0"
REPO = "Qwen/Qwen3-8B"
NF4_CKPT = "./qwen3-8b-nf4-hadamard"


class FP16Source:
    """Tensor access to the original HF checkpoint (one safe_open per shard, tensors copied on demand)."""

    def __init__(self, repo):
        idx = hf_hub_download(repo, "model.safetensors.index.json", local_files_only=True)
        self.wmap = json.load(open(idx, encoding="utf-8"))["weight_map"]
        self.repo, self.files = repo, {}

    def get(self, name):
        shard = self.wmap[name]
        if shard not in self.files:
            self.files[shard] = safe_open(hf_hub_download(self.repo, shard, local_files_only=True),
                                          framework="pt", device="cpu")
        return self.files[shard].get_tensor(name)


def causal_mask(cfg, h, pos):
    """What Qwen3Model.forward builds for a fresh DynamicCache and no padding mask."""
    return create_causal_mask(config=cfg, inputs_embeds=h, attention_mask=None, cache=DynamicCache(config=cfg),
                              position_ids=pos)


@torch.no_grad()
def fp16_hidden(ids, cfg, dtype=torch.float16):
    """Final-norm hidden states [S, T, D] (CPU) of the untouched model run in `dtype`, layer-streamed."""
    src = FP16Source(REPO)
    s_n, t_n = ids.shape
    emb = src.get("model.embed_tokens.weight").to(dtype)
    h = torch.nn.functional.embedding(ids, emb).to(DEV)              # [S, T, D] on the GPU (128 MiB)
    del emb
    pos = torch.arange(t_n, device=DEV).unsqueeze(0)
    rope = Qwen3RotaryEmbedding(config=cfg).to(DEV)
    pe = rope(h[:1], pos)
    mask = causal_mask(cfg, h[:1], pos)
    print(f"[fp16] causal mask passed to the layers: {type(mask).__name__}"
          f"{'' if mask is None else tuple(mask.shape)}")
    t0 = time.perf_counter()
    for li in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(cfg, layer_idx=li)
        pre = f"model.layers.{li}."
        sd = {k[len(pre):]: src.get(k).to(DEV, dtype) for k in src.wmap if k.startswith(pre)}
        layer.load_state_dict(sd, strict=True, assign=True)       # original bf16 weights (-> fp16, as the runtime)
        layer = layer.eval()
        del sd
        for s in range(s_n):
            out = layer(h[s:s + 1], attention_mask=mask, position_embeddings=pe, position_ids=pos, use_cache=False)
            h[s:s + 1] = out[0] if isinstance(out, tuple) else out
        del layer
        torch.cuda.empty_cache()
        if li % 6 == 5 or li == cfg.num_hidden_layers - 1:
            print(f"[{dtype}] layer {li + 1}/{cfg.num_hidden_layers} ({time.perf_counter() - t0:.0f}s)")
    norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(DEV, dtype)
    norm.weight.data.copy_(src.get("model.norm.weight"))
    out = torch.stack([norm(h[s:s + 1])[0] for s in range(s_n)]).cpu()
    del h
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def nf4_hidden(ids):
    """Final-norm hidden states [S, T, D] (fp16, CPU) of the Stage 4 checkpoint (HF full-sequence forward)."""
    from run_qwen3_nf4 import load_nf4_model
    model, _ = load_nf4_model(NF4_CKPT, fp16_head=True)
    outs = []
    for s in range(ids.shape[0]):
        outs.append(model.model(inputs_embeds=model.model.embed_tokens(ids[s:s + 1]), cache=DynamicCache(),
                                use_cache=True).last_hidden_state[0].cpu())
    tied = {}
    src = FP16Source(REPO)
    nf4_files = json.load(open(os.path.join(NF4_CKPT, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
    for k in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"):
        with safe_open(os.path.join(NF4_CKPT, nf4_files[k]), framework="pt", device="cpu") as f:
            tied[k] = bool(torch.equal(f.get_tensor(k).to(torch.float16), src.get(k).to(torch.float16)))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return torch.stack(outs), tied


@torch.no_grad()
def logits_fp32(h, w16, vchunk=16384):
    """h [N, D] (cuda) -> [N, V] fp32 logits; the fp16 lm_head is upcast one vocab chunk at a time."""
    hf = h.float()
    out = torch.empty(h.shape[0], w16.shape[0], dtype=torch.float32, device=h.device)
    for v in range(0, w16.shape[0], vchunk):
        torch.mm(hf, w16[v:v + vchunk].float().T, out=out[:, v:v + vchunk])
    return out


def main():
    global NF4_CKPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", default=NF4_CKPT, help="NF4 checkpoint to score (e.g. ./qwen3-8b-nf4-stage5)")
    ap.add_argument("--reuse", action="store_true", help="reuse cached hidden states in calib_cache/ (the NF4 cache "
                                                         "is per checkpoint; fp16/bf16 are shared)")
    ap.add_argument("--pos-chunk", type=int, default=256)
    ap.add_argument("--log", default="logs/bench_fp16_vs_nf4.log")
    args = ap.parse_args()
    NF4_CKPT = args.checkpoint_dir
    sys.stdout = Tee(args.log)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = AutoConfig.from_pretrained(REPO, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(REPO, local_files_only=True)
    data = load_calibration(tok, verbose=False)
    ids, domains = data["heldout"], data["heldout_domains"]
    print(f"[data] held-out {tuple(ids.shape)}; domains {sorted(set(domains))}")
    res = {"heldout_shape": list(ids.shape)}

    cache = {n: os.path.join(CACHE_DIR, f"heldout_hidden_{n}.pt") for n in ("fp16", "bf16", "nf4")}
    ck = os.path.basename(os.path.normpath(NF4_CKPT))
    if ck != "qwen3-8b-nf4-hadamard":                  # Stage 4 keeps the original file name
        cache["nf4"] = os.path.join(CACHE_DIR, f"heldout_hidden_nf4_{ck}.pt")
    print(f"[nf4] checkpoint {NF4_CKPT}")
    res["checkpoint"] = NF4_CKPT
    t0 = time.perf_counter()
    if args.reuse and os.path.exists(cache["nf4"]):
        h_q, res["identical_unquantized_tensors"] = torch.load(cache["nf4"])
    else:
        h_q, tied = nf4_hidden(ids)
        res["identical_unquantized_tensors"] = tied
        torch.save((h_q, tied), cache["nf4"])
    print(f"[nf4] hidden states {tuple(h_q.shape)} ({time.perf_counter() - t0:.0f}s); embed / lm_head / norm "
          f"identical to the original: {res['identical_unquantized_tensors']}")
    hid = {"nf4": h_q}
    for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        t0 = time.perf_counter()
        if args.reuse and os.path.exists(cache[name]):
            hid[name] = torch.load(cache[name])
        else:
            hid[name] = fp16_hidden(ids, cfg, dt)
            torch.save(hid[name], cache[name])
        print(f"[{name}] reference hidden states {tuple(hid[name].shape)} ({time.perf_counter() - t0:.0f}s)")

    w16 = FP16Source(REPO).get("lm_head.weight").to(DEV, torch.float16)
    s_n, t_n = ids.shape
    # (name, reference, candidate): KL(P_ref || P_cand), agreement, perplexity of both
    pairs = (("nf4_vs_fp16", "fp16", "nf4"), ("nf4_vs_bf16", "bf16", "nf4"), ("control_fp16_vs_bf16", "bf16", "fp16"))
    nll = {m: torch.empty(s_n, t_n - 1, dtype=torch.float64) for m in hid}
    acc = {m: torch.empty(s_n, t_n - 1, dtype=torch.float64) for m in hid}
    pm = {p[0]: {k: torch.empty(s_n, t_n - 1, dtype=torch.float64) for k in ("kl1", "kl07", "agree")} for p in pairs}
    t0 = time.perf_counter()
    for s in range(s_n):
        tgt = ids[s, 1:].to(DEV)
        for a in range(0, t_n - 1, args.pos_chunk):
            b = min(t_n - 1, a + args.pos_chunk)
            y = tgt[a:b]
            lg = {m: logits_fp32(h[s, a:b].to(DEV), w16) for m, h in hid.items()}
            top = {m: l.argmax(-1) for m, l in lg.items()}
            for m, l in lg.items():
                nll[m][s, a:b] = -torch.log_softmax(l, -1).gather(-1, y[:, None])[:, 0].double().cpu()
                acc[m][s, a:b] = (top[m] == y).double().cpu()
            for name, r, c in pairs:
                pm[name]["agree"][s, a:b] = (top[r] == top[c]).double().cpu()
                for key, t in (("kl1", 1.0), ("kl07", 0.7)):
                    pr, pc = torch.log_softmax(lg[r] / t, -1), torch.log_softmax(lg[c] / t, -1)
                    pm[name][key][s, a:b] = (pr.exp() * (pr - pc)).sum(-1).clamp_min(0).double().cpu()
                    del pr, pc
            del lg
    print(f"[metrics] {s_n * (t_n - 1)} positions in {time.perf_counter() - t0:.0f}s")

    def summarize(rows):
        out = {"positions": len(rows) * (t_n - 1)}
        ppl = {m: nll[m][rows].mean().exp().item() for m in hid}
        for m in ("fp16", "bf16", "nf4"):
            out[f"ppl_{m}"] = round(ppl[m], 4)
            out[f"top1_acc_{m}_pct"] = round(100 * acc[m][rows].mean().item(), 2)
        for name, r, c in pairs:
            g = {k: v[rows].reshape(-1) for k, v in pm[name].items()}
            out[name] = {"ppl_delta_pct": round(100 * (ppl[c] / ppl[r] - 1), 2),
                         "kl_T1_mean": float(f"{g['kl1'].mean().item():.4g}"),
                         "kl_T1_p99": float(f"{g['kl1'].quantile(0.99).item():.4g}"),
                         "kl_T1_max": float(f"{g['kl1'].max().item():.4g}"),
                         "kl_T0.7_mean": float(f"{g['kl07'].mean().item():.4g}"),
                         "top1_agreement_pct": round(100 * g["agree"].mean().item(), 2)}
        return out

    res["overall"] = summarize(list(range(s_n)))
    res["per_domain"] = {d: summarize([i for i, x in enumerate(domains) if x == d]) for d in sorted(set(domains))}
    for d, r in [("overall", res["overall"])] + list(res["per_domain"].items()):
        print(f"\n[{d}] ppl fp16 {r['ppl_fp16']} / bf16 {r['ppl_bf16']} / nf4 {r['ppl_nf4']}; top-1 acc fp16 "
              f"{r['top1_acc_fp16_pct']} / bf16 {r['top1_acc_bf16_pct']} / nf4 {r['top1_acc_nf4_pct']} %")
        for name, _, _ in pairs:
            print(f"    {name:22s} {r[name]}")
    with open(args.log.replace(".log", ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
