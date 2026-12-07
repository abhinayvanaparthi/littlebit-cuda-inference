"""
check_nf4_attn_precision.py - Which decode path is closer to exact attention?

The graph path (cuda_decode_attn over the static cache) and the eager path (HF SDPA with enable_gqa -> math
kernel on Windows builds, which upcasts to fp32) differ only in the decode attention kernel. Gold reference: the
eager path with every SDPA call computed in fp32 (inputs upcast). Control: the eager path with fp64 attention
(strictly more precise) shows the fp16 rounding noise floor that any change of attention summation order
produces. All are teacher-forced on the same token sequence (the eager greedy output, EOS ignored), and each is
compared to gold per step. (logs/check_nf4_attn_precision_memeff.log: the earlier mem-efficient SDPA variant.)

Run:  .\\run_with_msvc.bat check_nf4_attn_precision.py [--steps 300] [--cache-len 1024]
"""
import argparse
import json
import sys

import torch
import torch.nn.functional as F

from bench_nf4_graph import QUESTIONS, Tee
from run_qwen3_nf4 import NF4Decoder, load_nf4_model

_orig_sdpa = F.scaled_dot_product_attention


def _sdpa_upcast(dtype):
    def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        return _orig_sdpa(q.to(dtype), k.to(dtype), v.to(dtype), attn_mask=attn_mask, dropout_p=dropout_p,
                          is_causal=is_causal, scale=scale, enable_gqa=enable_gqa).to(q.dtype)
    return sdpa


def _run_patched(dec, ids, toks, dtype):
    F.scaled_dot_product_attention = _sdpa_upcast(dtype)
    try:
        return run(dec, ids, toks)
    finally:
        F.scaled_dot_product_attention = _orig_sdpa


@torch.no_grad()
def run(dec, ids, toks):
    """Teacher-forced: logits before each token of toks (prefill logits first), as fp32 CPU."""
    out = [dec.prefill(ids).float().cpu()]
    for t in toks[:-1]:
        out.append(dec.step(t).float().cpu())
    return out


def summarize(name, cand, gold, toks, eos_step):
    d = torch.stack([(c - g).abs().max() for c, g in zip(cand, gold)])
    agree = sum(int(c.argmax()) == int(g.argmax()) for c, g in zip(cand, gold))
    pre = d[: eos_step] if eos_step else d
    r = {"max": d.max().item(), "max_step": int(d.argmax()), "mean_of_step_max": d.mean().item(),
         "max_before_eos": pre.max().item() if len(pre) else None, "argmax_agree_with_gold": f"{agree}/{len(d)}",
         "mean_abs": torch.stack([(c - g).abs().mean() for c, g in zip(cand, gold)]).mean().item()}
    print(f"    {name:22s} vs fp32-attention gold: {r}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--cache-len", type=int, default=1024)
    ap.add_argument("--log", default="logs/check_nf4_attn_precision.log")
    args = ap.parse_args()
    sys.stdout = Tee(args.log)
    model, tok = load_nf4_model("./qwen3-8b-nf4-hadamard")
    eos = {tok.eos_token_id, 151643, 151645}
    graph = NF4Decoder(model, args.cache_len, mode="graph", kv_dtype="fp16")
    dyn = NF4Decoder(model, mode="dynamic")
    res = {}
    for qi, q in enumerate(QUESTIONS, 1):
        ids = tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False), return_tensors="pt").input_ids
        with torch.no_grad():                       # greedy token sequence from the eager path
            lg, toks = dyn.prefill(ids), []
            for _ in range(args.steps):
                toks.append(int(lg.argmax()))
                lg = dyn.step(toks[-1])
        eos_step = next((i for i, t in enumerate(toks) if t in eos), None)
        eager = run(dyn, ids, toks)
        g = run(graph, ids, toks)
        gold = _run_patched(dyn, ids, toks, torch.float32)
        f64 = _run_patched(dyn, ids, toks, torch.float64)
        print(f"\n[prompt {qi}] {args.steps} steps, first EOS at step {eos_step}")
        res[qi] = {"eos_step": eos_step,
                   "eager_math_sdpa": summarize("eager (math SDPA)", eager, gold, toks, eos_step),
                   "graph_decode_attn": summarize("graph (fp32 kernel)", g, gold, toks, eos_step),
                   "control_fp64_attention": summarize("control: fp64 attention", f64, gold, toks, eos_step)}
    with open(args.log.replace(".log", ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
