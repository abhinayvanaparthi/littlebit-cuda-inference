"""
calibrate_head_order.py - token-frequency order of the CPU lm_head's INT8 scout rows (cpu_lm_head_ops.py).

Counts token ids over the CALIBRATION side only (calib_dataset DEFAULT_MIX + BROAD_MIX packed calibration sequences
and every calibration-side source document: wikitext-train, the ultrachat calibration half, mbpp / gsm8k train, C4
shard 0, Python instructions; the held-out split stays unseen, so the early-guess hit rates measured on it in
bench_head_cert.py are honest) and writes
<ckpt>/lm_head_order.safetensors: perm int32 [V] = token ids by descending count (ties / unseen ids by id; Qwen's
BPE ids already follow merge frequency), counts int64 [V].

The order changes no logit: the scout's rows are independent dot products, so it only decides which rows a prefix of
the scan covers (the split hook: an early argmax guess after the first N rows). CPU only, cached data, ~2 min.
Run:  .\\run_with_msvc.bat calibrate_head_order.py [--checkpoint-dir ./qwen3-8b-nf4-hadamard]
"""
import argparse
import json
import os

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer

from calib_dataset import BROAD_MIX, _documents, load_calibration
from cpu_lm_head_ops import HEAD_ORDER_FILE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", default="./qwen3-8b-nf4-hadamard")
    ap.add_argument("--packed-only", action="store_true", help="count only the packed 512-token calibration sequences")
    args = ap.parse_args()
    cfg = AutoConfig.from_pretrained(args.checkpoint_dir, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(args.checkpoint_dir, local_files_only=True)
    v = cfg.vocab_size
    parts, sources = [], []
    for name, mix in (("default", None), ("broad", BROAD_MIX)):
        d = load_calibration(tok, mix=mix, verbose=False)
        parts.append(d["calib"].reshape(-1))
        sources.append(f"{name}: {d['calib'].shape[0]} x {d['calib'].shape[1]}")
        if name == "default":
            held = d["heldout"].reshape(-1)
    if not args.packed_only:
        # every calibration-side document (same seed -> the same calibration half of ultrachat as load_calibration)
        for domain in ("prose", "chat", "code", "web", "codechat", "math"):
            docs, _ = _documents(domain, "calib", tok, 1234)
            enc = tok(docs, add_special_tokens=False)["input_ids"]
            t = torch.tensor([i for e in enc for i in e], dtype=torch.long)
            parts.append(t)
            sources.append(f"{domain} docs: {len(docs)} ({t.numel():,} tokens)")
            print(f"[order] {sources[-1]}", flush=True)
    ids = torch.cat(parts)
    counts = torch.bincount(ids, minlength=v)[:v]
    perm = torch.sort(-counts, stable=True).indices            # descending count, ties by token id
    rank = torch.empty(v, dtype=torch.long)
    rank[perm] = torch.arange(v)
    print(f"[order] {ids.numel():,} calibration tokens ({'; '.join(sources)}), {int((counts > 0).sum()):,} distinct ids")
    cover = {}
    for n in (1024, 4096, 8192, 16384, 32768):
        c_cal = (rank[ids] < n).float().mean().item()
        c_held = (rank[held] < n).float().mean().item()
        cover[n] = {"calib": round(c_cal, 4), "heldout": round(c_held, 4)}
        print(f"[order] first {n:6d} rows hold {100 * c_cal:5.1f} % of calibration tokens, {100 * c_held:5.1f} % of "
              f"held-out tokens")
    out = os.path.join(args.checkpoint_dir, HEAD_ORDER_FILE)
    save_file({"perm": perm.to(torch.int32).contiguous(), "counts": counts.contiguous()}, out,
              metadata={"sources": json.dumps(sources), "tokens": str(ids.numel()), "coverage": json.dumps(cover)})
    print(f"[order] wrote {out}")


if __name__ == "__main__":
    main()
