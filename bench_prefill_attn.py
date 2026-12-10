"""
bench_prefill_attn.py - accuracy / speed gate of --prefill-attn flash vs the fp32 path (PROJECT_HANDOFF §4l).

  [short]  a 1,000-token prompt (every chunk attends to <= 1,024 keys: the unchanged path): final hidden states of
           all positions bit-identical between flash and fp32.
  [long]   one --tokens (default 15,360) wikitext-test prompt per mode (fp32 = reference, flash, and the split3 control:
           fp32 attention with split3 linears = a non-bit-identical recompute, the noise floor). Final hidden states of
           every 16th position >= 1,024 are captured chunk by chunk (hooks on the last layer); logits by the FP16
           lm_head on the CPU. KL(fp32 || x), top-1 agreement, by context depth; prefill time per mode.

Run:  .\\run_with_msvc.bat bench_prefill_attn.py [--tokens 15360] [--modes fp32 flash split3]
      (logs/bench_prefill_attn.{log,json}, ~6 min at 15,360)
"""
import argparse
import json
import os
import sys
import time

import torch

import cuda_nf4_hadamard_ops as ops
from bench_kv_offload import long_ids
from bench_nf4_graph import Tee, gpu_counters
from run_qwen3_nf4 import NF4Decoder, load_nf4_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=15360)
    ap.add_argument("--modes", nargs="+", default=["fp32", "flash", "split3"])
    args = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    sys.stdout = Tee("logs/bench_prefill_attn.log")
    model, tok = load_nf4_model(verbose=False)
    m = model.model
    W = model.lm_head.weight.data                                    # CPU fp16 [V, D]
    dec = NF4Decoder(model, 16384, mode="graph", kv_dtype="q8", kv_offload="pinned")
    res = {"tokens": args.tokens}
    ok = True

    # [short] unchanged path below 1,024 keys
    ids_s = long_ids(tok, 1000, offset=500000)
    hs = {}
    for mode in ("fp32", "flash"):
        dec.prefill_attn = mode
        hs[mode] = dec.prefill_hidden(ids_s).cpu()
    same = torch.equal(hs["fp32"], hs["flash"])
    ok &= same
    res["short_bit_identical"] = same
    print(f"[short] 1,000-token prompt (<= 1,024 keys per chunk): hidden states bit-identical flash vs fp32: {same}")

    T = args.tokens
    pos = torch.arange(1024, T, 16)
    cap = {"res": None, "chunk0": 0, "rows": []}
    last = m.layers[-1]

    def pre_hook(_mod, a):
        cap["res"] = a[0]

    def mlp_hook(_mod, _a, out):
        h = cap["res"] + out
        n, s = h.shape[1], cap["chunk0"]
        sel = pos[(pos >= s) & (pos < s + n)] - s
        if sel.numel():
            cap["rows"].append(m.norm(h[:, sel.to(h.device)]).float().cpu()[0])
        cap["chunk0"] = s + n

    hooks = [last.post_attention_layernorm.register_forward_pre_hook(pre_hook), last.mlp.register_forward_hook(mlp_hook)]
    ids = long_ids(tok, T)

    def logits_of(h):
        return torch.cat([h @ W[s:s + 16384].float().T for s in range(0, W.shape[0], 16384)], 1)

    lg = {}
    for mode in args.modes:
        dec.prefill_attn = "fp32" if mode == "split3" else mode
        ops.set_prefill_tc(precision="split3" if mode == "split3" else "fp16")
        cap["chunk0"], cap["rows"] = 0, []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        dec.prefill(ids)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        c = gpu_counters()
        lg[mode] = logits_of(torch.cat(cap["rows"]))
        res.setdefault("prefill", {})[mode] = {"s": round(dt, 1), "tok_s": round(T / dt, 1),
                                               "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20),
                                               "dedicated_after_mib": c.get("dedicated_mib")}
        print(f"[long] {mode:6s} {T} tokens: prefill {dt:6.1f} s ({T / dt:5.0f} tok/s) | torch peak reserved "
              f"{torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MiB", flush=True)
    ops.set_prefill_tc(precision="fp16")
    dec.prefill_attn = "flash"
    for h in hooks:
        h.remove()
    if "fp32" in lg:
        lp = torch.log_softmax(lg["fp32"], -1)
        for mode, x in lg.items():
            if mode == "fp32":
                continue
            lq = torch.log_softmax(x, -1)
            kl = (lp.exp() * (lp - lq)).sum(-1)
            top1 = (lg["fp32"].argmax(-1) == x.argmax(-1)).float().mean().item()
            depth = {f"{a // 1024}-{b // 1024}K": round(kl[(pos >= a) & (pos < b)].mean().item(), 7)
                     for a, b in ((1024, 4096), (4096, 8192), (8192, 12288), (12288, T)) if a < T}
            res.setdefault("kl_vs_fp32", {})[mode] = {"kl_mean": kl.mean().item(), "kl_max": kl.max().item(),
                                                      "top1": top1, "by_depth": depth, "positions": len(pos)}
            print(f"[kl] {mode:6s} vs fp32 ({len(pos)} positions >= 1,024): KL mean {kl.mean():.2e} max {kl.max():.2e} | "
                  f"top-1 {100 * top1:.2f} % | by depth " + ", ".join(f"{k} {v:.1e}" for k, v in depth.items()), flush=True)
    dec.free()
    res["all_pass"] = ok
    json.dump(res, open("logs/bench_prefill_attn.json", "w"), indent=1)
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
