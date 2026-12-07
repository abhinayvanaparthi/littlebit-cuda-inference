"""
calibrate_kv_center.py - per-(layer, kv head) mean of the post-RoPE keys for the Q8 KV cache.

The Q8 cache stores keys as H128 (k - k_center). Subtracting any fixed vector from every key of a head shifts all
scores of a query by the same constant, so attention is unchanged; using the keys' mean removes their channel
bias, which would otherwise set the per-head INT8 scale (bench_nf4_kv.py: held-out KL 4.99e-3 -> 1.08e-4 on a
4-passage probe, together with the Hadamard rotation). Calibration text: the calibration split of
calib_dataset.py (never the held-out split), --per-domain passages of 512 tokens per domain, FP16 static cache.

Writes <checkpoint>/kv_key_center.safetensors: k_center fp32 [num_layers, num_kv_heads, 128].
Run:  .\\run_with_msvc.bat calibrate_kv_center.py [--per-domain 4]
"""
import argparse
import json
import os
import time

import torch
from safetensors.torch import save_file

from calib_dataset import load_calibration
from run_qwen3_nf4 import DEFAULT_CKPT, KV_CENTER_FILE, NF4Decoder, load_nf4_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", default=DEFAULT_CKPT)
    ap.add_argument("--per-domain", type=int, default=4)
    args = ap.parse_args()
    t0 = time.perf_counter()
    model, tok = load_nf4_model(args.checkpoint_dir, fp16_head=True, kv_center=False)
    data = load_calibration(tok, verbose=False)
    ids, domains = data["calib"], data["calib_domains"]
    pick = []
    for d in sorted(set(domains)):
        pick += [j for j, x in enumerate(domains) if x == d][:args.per_domain]
    dec = NF4Decoder(model, ids.shape[1], mode="static", kv_dtype="fp16")
    total, count = None, 0
    for j in pick:
        dec.prefill_hidden(ids[j:j + 1])
        T = ids.shape[1]
        s = torch.stack([k[0, :, :T].double().sum(1) for k in dec.k])      # [L, kv, 128]
        total = s if total is None else total + s
        count += T
    center = (total / count).float().cpu().contiguous()
    out = os.path.join(args.checkpoint_dir, KV_CENTER_FILE)
    meta = {"source": "calib_dataset calibration split", "passages": json.dumps(pick), "tokens": str(count),
            "domains": json.dumps(sorted(set(domains[j] for j in pick)))}
    save_file({"k_center": center}, out, metadata=meta)
    norms = center.norm(dim=-1)
    print(f"[kv-center] {len(pick)} passages, {count} tokens -> {out} {tuple(center.shape)}; |center| per head: "
          f"median {norms.median():.2f}, max {norms.max():.2f} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
