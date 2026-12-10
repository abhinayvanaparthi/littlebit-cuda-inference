"""
test_decode_attn_mq.py - multi-query (speculative verify) Q8 decode attention (PROJECT_HANDOFF §4r).

  [1] exactness: a 16K / 32K q8 record cache filled with random K / V (kv_store_q8, centered + rotated keys); for
      positions around 64-key piece boundaries and long lengths, mq = 2..8 queries at pos .. pos + mq - 1 vs the M = 1
      kernel (decode_attention_q8_ptr) at each position: every output bit-identical
  [2] latency: 36 calls (one per layer) at 512 / 4K / 16K live tokens, mq = 1 (M = 1 kernel), 4, 8
Run:  .\\run_with_msvc.bat test_decode_attn_mq.py           (prints ALL PASS)
"""
import sys

import torch

from cuda_decode_attn_ops import (DecodeAttnWorkspace, decode_attention_q8_mq, decode_attention_q8_ptr,
                                  get_attn_ext, kv_store_q8, mq_ws_floats, new_q8_cache)

N_KV, HEADS, SCALE = 8, 32, 128 ** -0.5


def filled_cache(max_len, g):
    cache = new_q8_cache(max_len, N_KV)
    kmu = torch.randn(N_KV, 128, generator=g).cuda() * 0.5
    for s in range(0, max_len, 4096):
        n = min(4096, max_len - s)
        k = (torch.randn(1, N_KV, n, 128, generator=g) * 2).half().cuda()
        v = torch.randn(1, N_KV, n, 128, generator=g).half().cuda()
        kv_store_q8(k, v, cache, torch.tensor([s], device="cuda"), kmu, True)
    return cache


def main():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(3)
    ok = True
    print("[1] exactness vs the M = 1 kernel per query")
    for max_len in (16384, 32768):
        cache = filled_cache(max_len, g)
        ptr = torch.tensor([cache.data_ptr()], dtype=torch.int64, device="cuda")
        ws1 = DecodeAttnWorkspace(HEADS, max_len)
        ns = get_attn_ext().num_splits(max_len)
        wsm = torch.empty(mq_ws_floats(8, HEADS, ns), dtype=torch.float32, device="cuda")
        vws = torch.tensor([wsm.data_ptr(), ns], dtype=torch.int64, device="cuda")
        poss = [0, 1, 56, 60, 63, 64, 120, 127, 1000, 4090, 8191, max_len - 9, max_len - 8]
        worst, n_out = 0, 0
        for p in poss:
            q = (torch.randn(8, HEADS, 128, generator=g) * 3).half().cuda()
            ref = torch.stack([decode_attention_q8_ptr(q[m], ptr, max_len, N_KV, torch.tensor([p + m], device="cuda"),
                                                       ws1, SCALE, rot_q=True) for m in range(8)])
            for mq in range(2, 9):
                if p + mq > max_len:
                    continue
                out = decode_attention_q8_mq(q[:mq], ptr, max_len, N_KV, torch.tensor([p], device="cuda"), vws, SCALE,
                                             rot_q=True)
                nd = int((out != ref[:mq].view_as(out)).sum())
                n_out += out.numel()
                worst = max(worst, nd)
                if nd:
                    print(f"  FAIL max_len {max_len} pos {p} mq {mq}: {nd} differ, max |d| "
                          f"{float((out.float() - ref[:mq].view_as(out).float()).abs().max()):.3e}")
        print(f"  {'PASS' if worst == 0 else 'FAIL'} cache {max_len}: {len(poss)} positions x mq 2..8, "
              f"{n_out:,} outputs, {worst} differing (worst case)")
        ok &= worst == 0
        del cache, ws1, wsm

    print("[2] 36 layers (one call each), CUDA events")
    max_len = 16384
    cache = filled_cache(max_len, g)
    ptr = torch.tensor([cache.data_ptr()], dtype=torch.int64, device="cuda")
    ws1 = DecodeAttnWorkspace(HEADS, max_len)
    for live in (512, 4096, 16000):
        ns = -(-live // 512) * 512 // 64              # plan-capacity stride (live grid)
        wsm = torch.empty(mq_ws_floats(8, HEADS, ns), dtype=torch.float32, device="cuda")
        vws = torch.tensor([wsm.data_ptr(), ns], dtype=torch.int64, device="cuda")
        grid_len = ns * 64
        row = []
        for mq in (1, 4, 8):
            q = torch.randn(mq, HEADS, 128).half().cuda()
            pos = torch.tensor([live - mq], device="cuda")
            f = (lambda: decode_attention_q8_ptr(q[0], ptr, grid_len, N_KV, pos, ws1, SCALE, True)) if mq == 1 else \
                (lambda: decode_attention_q8_mq(q, ptr, grid_len, N_KV, pos, vws, SCALE, True))
            for _ in range(3):
                f()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(36 * 5):
                f()
            e1.record()
            torch.cuda.synchronize()
            row.append(f"mq {mq}: {e0.elapsed_time(e1) / 5:6.2f} ms")
        print(f"  {live:>6} tokens: " + " | ".join(row))
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
