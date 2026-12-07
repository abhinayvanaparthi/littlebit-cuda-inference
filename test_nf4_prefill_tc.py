"""
test_nf4_prefill_tc.py - the tensor-core NF4 prefill linear (cuda_nf4_prefill.cu) on layer 0's real weights.

For qkv_proj, o_proj, gate_up_proj (SwiGLU) and down_proj, and M tokens in --ms:
  * relative RMS error against an fp64 reference (rotation, dequant, matmul, SwiGLU all in fp64) of the current
    CUDA-core kernel, the TC path in "fp16" precision (x', W' rounded once) and in "split3" precision (hi + lo pairs)
  * latency (CUDA events, median) of each, and the TC paths' extra peak VRAM
Run:  .\\run_with_msvc.bat test_nf4_prefill_tc.py
"""
import argparse
import json
import os
import statistics

import torch
from safetensors import safe_open

from cuda_nf4_hadamard_ops import (NF4HadamardLinear, dequant_ref, get_ext, get_prefill_ext, set_prefill_tc,
                                   sylvester_hadamard)

CK = "./qwen3-8b-nf4-hadamard"
dev = "cuda:0"


def load_layer0():
    wm = json.load(open(os.path.join(CK, "model.safetensors.index.json")))["weight_map"]
    mods = {}
    spec = {"self_attn.qkv_proj": (4096, 6144, 0), "self_attn.o_proj": (4096, 4096, 0),
            "mlp.gate_up_proj": (4096, 2 * 12288, 1), "mlp.down_proj": (12288, 4096, 0)}
    with safe_open(os.path.join(CK, wm["nf4_lut"]), framework="pt", device="cpu") as f:
        lut = f.get_tensor("nf4_lut").float()
    for name, (k, rows, mode) in spec.items():
        m = NF4HadamardLinear(k, rows, mode, dev)
        for leaf in ("qweight", "scales", "signs"):
            key = f"model.layers.0.{name}.{leaf}"
            with safe_open(os.path.join(CK, wm[key]), framework="pt", device="cpu") as f:
                getattr(m, leaf).copy_(f.get_tensor(key))
        m.lut.copy_(lut)
        mods[name] = m
    return mods


def ref64(m, x):
    xd = x.double() * m.signs.double()
    xr = (xd.reshape(-1, 128) @ sylvester_hadamard().double().to(dev)).reshape(x.shape)
    W = dequant_ref(m.qweight, m.scales, m.lut).double()
    y = xr @ W.T
    if m.mode == 1:
        g, u = y.chunk(2, dim=-1)
        y = g / (1 + torch.exp(-g)) * u
    return y


def timed(fn, reps=10):
    for _ in range(2):
        fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="2,8,16,32,64,128,256,512")
    args = ap.parse_args()
    torch.manual_seed(0)
    mods = load_layer0()
    old, tc = get_ext(), get_prefill_ext()
    tile = 8 << 20
    ok = True
    print(f"{'linear':20s} {'M':>4s} | relRMS err vs fp64: {'old':>8s} {'TC fp16':>8s} {'split3':>8s} | "
          f"{'old ms':>7s} {'fp16 ms':>7s} {'split ms':>8s} | x old/fp16/split | extra MiB fp16/split")
    res = []
    for name, m in mods.items():
        for M in [int(v) for v in args.ms.split(",")]:
            x = (torch.randn(M, m.in_features, device=dev) * (0.5 if name != "mlp.down_proj" else 0.2)).half()
            r = ref64(m, x)
            rel = lambda y: ((y.double() - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()
            row = {"linear": name, "M": M}
            f_old = lambda: old.nf4_hadamard_linear(x, m.qweight, m.scales, m.signs, m.lut, m.mode)
            row["rel_rms_old"], row["old_ms"] = rel(f_old()), timed(f_old)
            for prec, key in ((0, "fp16"), (1, "split3")):
                f = lambda: tc.nf4_hadamard_linear_tc(x, m.qweight, m.scales, m.signs, m.lut, m.mode, tile, prec)
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                y = f()
                torch.cuda.synchronize()
                row[f"extra_mib_{key}"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
                ok &= bool(torch.isfinite(y).all())
                row[f"rel_rms_{key}"], row[f"{key}_ms"] = rel(y), timed(f)
            ok &= row["rel_rms_fp16"] < 2e-3 and row["rel_rms_split3"] < 1.1 * row["rel_rms_old"]
            res.append(row)
            print(f"{name:20s} {M:4d} | {'':19s} {row['rel_rms_old']:8.2e} {row['rel_rms_fp16']:8.2e} "
                  f"{row['rel_rms_split3']:8.2e} | {row['old_ms']:7.2f} {row['fp16_ms']:7.2f} {row['split3_ms']:8.2f} | "
                  f"{row['old_ms'] / row['fp16_ms']:5.2f} {row['old_ms'] / row['split3_ms']:5.2f} | "
                  f"{row['extra_mib_fp16']:5.1f} / {row['extra_mib_split3']:5.1f}")
    # dispatch: module forward picks the TC path at >= min_m tokens and the CUDA-core kernel below
    m = mods["self_attn.o_proj"]
    x = torch.randn(1, 100, 4096, device=dev).half()
    set_prefill_tc(enabled=True, min_m=64)
    a = m(x)
    set_prefill_tc(enabled=False)
    b = m(x)
    set_prefill_tc(enabled=True)
    disp = torch.equal(a, tc.nf4_hadamard_linear_tc(x, m.qweight, m.scales, m.signs, m.lut, 0, tile, 0)) and \
        torch.equal(b, old.nf4_hadamard_linear(x, m.qweight, m.scales, m.signs, m.lut, 0))
    ok &= disp
    print(f"dispatch (3D input, M=100): TC when enabled, CUDA-core kernel when disabled: {disp}")
    os.makedirs("logs", exist_ok=True)
    json.dump(res, open("logs/test_nf4_prefill_tc.json", "w"), indent=1)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
