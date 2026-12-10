"""
test_nf4_multi.py - multi-row NF4 decode GEMV (M = 2..8, speculative verify; PROJECT_HANDOFF §4r).

  [1] exactness: for the 4 Qwen3-8B linear shapes (qkv 4096 -> 6144, o 4096 -> 4096, gate_up SwiGLU 4096 -> 2 x 12288,
      down 12288 -> 4096) with random NF4 codes / fp16 scales / signs, M = 2..8 rows through the multi-row kernel vs the
      M = 1 GEMV on each row: every output bit-identical (0 differing elements); also the tiled kernels (set_multi(False))
  [2] latency: one layer's 4 linears x 36 (CUDA events, weights re-read from DRAM), M = 1 / 2 / 4 / 8, multi vs tiled
Run:  .\\run_with_msvc.bat test_nf4_multi.py [--iters 20]          (prints ALL PASS)
"""
import argparse
import sys

import torch

from cuda_nf4_hadamard_ops import NF4HadamardLinear, get_ext

SHAPES = [("qkv", 4096, 6144, 0), ("o", 4096, 4096, 0), ("gate_up", 4096, 2 * 12288, 1), ("down", 12288, 4096, 0)]


def rand_linear(k, rows, mode, g):
    lin = NF4HadamardLinear(k, rows, mode)
    lin.qweight.copy_(torch.randint(-2 ** 31, 2 ** 31 - 1, lin.qweight.shape, generator=g, dtype=torch.int64)
                      .to(torch.int32))
    lin.scales.copy_((torch.rand(lin.scales.shape, generator=g) * 0.04 + 0.005).half())
    lin.signs.copy_((torch.randint(0, 2, (k,), generator=g) * 2 - 1).half())
    return lin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    ext = get_ext()
    lins = {name: rand_linear(k, rows, mode, g) for name, k, rows, mode in SHAPES}
    ok = True
    print("[1] exactness vs the M = 1 GEMV per row")
    for name, k, rows, mode in SHAPES:
        lin = lins[name]
        worst = 0
        for trial in range(3):
            x = (torch.randn(8, k, generator=g) * (0.3 + 3 * torch.rand(8, 1, generator=g))).half().cuda()
            ref = torch.cat([lin(x[t:t + 1]) for t in range(8)])
            for m in range(2, 9):
                for multi in (True, False):
                    ext.set_multi(multi)
                    y = lin(x[:m])
                    nd = int((y != ref[:m]).sum())
                    worst = max(worst, nd)
                    if nd:
                        print(f"  FAIL {name} M={m} {'multi' if multi else 'tiled'} trial {trial}: {nd} elements differ, "
                              f"max |d| {float((y.float() - ref[:m].float()).abs().max()):.3e}")
            ext.set_multi(True)
        print(f"  {'PASS' if worst == 0 else 'FAIL'} {name}: M = 2..8 multi + tiled, 3 inputs, "
              f"{worst} differing elements (worst case)")
        ok &= worst == 0

    print(f"[2] 36 layers x 4 linears, CUDA events, {args.iters} iterations")
    res = {}
    for multi in (True, False):
        ext.set_multi(multi)
        for m in (1, 2, 4, 8):
            if not multi and m == 1:
                continue
            xs = {name: torch.randn(m, k).half().cuda() for name, k, _, _ in SHAPES}
            for _ in range(3):
                for name, *_ in SHAPES:
                    lins[name](xs[name])
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(args.iters):
                for name, *_ in SHAPES:
                    lins[name](xs[name])
            ev1.record()
            torch.cuda.synchronize()
            ms = ev0.elapsed_time(ev1) / args.iters * 36
            res[(multi, m)] = ms
            print(f"  {'multi' if multi or m == 1 else 'tiled'} M={m}: {ms:6.1f} ms per 36 layers "
                  f"({ms / m:5.1f} ms/token)")
    ext.set_multi(True)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
