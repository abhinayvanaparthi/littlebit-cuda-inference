"""
test_cpu_lm_head.py - cpu_lm_head.cpp INT8 scout kernel + TwoStageCPUHead on the real lm_head (151936 x 4096).

  * CPUID / OS SIMD support and the ISA the kernel dispatches to
  * every supported ISA (avx512 / avx2 / scalar) vs an fp64 reference of the dequantized INT8 GEMV
  * Stage B: the K re-scored logits are bit-identical to the FP16 head (torch F.linear) on the same rows
  * certified bound |z_i - a_i| <= beta_i ||h|| on every row; token-frequency scout order gives identical logits;
    the split hook (early_rows) gives identical logits and the argmax of the first N rows; greedy / top-20 exact
  * latency: FP16 head, scout per ISA and thread count, topk, re-score, full two-stage forward
Run:  .\\run_with_msvc.bat test_cpu_lm_head.py
"""
import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

from cpu_lm_head_ops import TwoStageCPUHead, get_head_ext, load_head_order

CKPT = "./qwen3-8b-nf4-hadamard"


def load_head():
    wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
    with safe_open(os.path.join(CKPT, wm["lm_head.weight"]), framework="pt", device="cpu") as f:
        return f.get_tensor("lm_head.weight").to(torch.float16).contiguous()


def bench(fn, n=20):
    for _ in range(3):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1e3


def main():
    torch.manual_seed(0)
    ext = get_head_ext()
    feats = ext.cpu_features()
    print("CPU features:", feats)
    W = load_head()
    head = TwoStageCPUHead(W, topk=512)
    print(f"quantize: {head.quantize_s:.1f}s; RAM fp16 {W.numel() * 2 / 2**30:.2f} GiB + int8 "
          f"{head.q.numel() / 2**30:.2f} GiB + scales {head.scale.numel() * 4 / 2**20:.2f} MiB")
    ok = True
    v, d = W.shape
    # hidden states with the scale of Qwen3's final-norm output (a few large channels)
    hs = []
    for i in range(4):
        h = torch.randn(1, d) * (0.5 + i)
        h[0, torch.randint(0, d, (8,))] *= 20
        hs.append(h.half())

    # ---- kernel correctness per ISA ----
    isas = [i for i in (2, 1, 0) if i <= feats["isa_id"]]
    deq = None
    for h16 in hs[:2]:
        hf = h16.reshape(-1).float()
        ref = torch.empty(v, dtype=torch.float64)
        for s in range(0, v, 16384):                          # fp64 reference of the dequantized GEMV
            ref[s:s + 16384] = (head.q[s:s + 16384].double() @ hf.double()) * head.scale[s:s + 16384].double()
        for isa in isas:
            out = torch.empty(v, dtype=torch.float32)
            ext.int8_gemv(head.q, head.scale, hf, out, 0, head.idx, None, isa, 6, 0)
            err = (out.double() - ref).abs()
            rel = (err / ref.abs().clamp_min(1.0)).max().item()
            print(f"  isa {['scalar', 'avx2', 'avx512'][isa]:6s}: max|err| vs fp64 {err.max().item():.2e} (rel {rel:.2e})")
            ok &= rel < 1e-4

    # ---- Stage B exactness + scout error vs the FP16 head ----
    for k in (256, 512):
        head.topk = k
        for h16 in hs:
            full = F.linear(h16, W)[0]
            got = head(h16.view(1, 1, d)).view(-1)
            idx = head.idx.clone()
            ok &= set(idx.tolist()) == set(torch.topk(head.key, k).indices.tolist())   # fused selection (by bound)
            same = torch.equal(got[idx], full[idx])
            top1 = int(full.float().argmax()) in set(idx.tolist())
            ok &= same and top1 and int(got.float().argmax()) == int(full.float().argmax())
            tail = torch.ones(v, dtype=torch.bool)
            tail[idx] = False
            # kernel fp16 copy == torch .half(); tail mass == fp64 reference
            half_ok = torch.equal(head.out16[tail], head.approx.half()[tail])
            mixed = head.approx.double().clone()
            mixed[idx] = full[idx].double()
            pr = torch.softmax(mixed, 0)
            ref_tail = pr[tail].sum().item()
            tail_ok = abs(head.last_tail - ref_tail) <= 1e-6 + 1e-3 * ref_tail
            ok &= half_ok and tail_ok
            print(f"         kernel fp16 copy == torch .half(): {half_ok}; tail mass {head.last_tail:.3e} "
                  f"(fp64 ref {ref_tail:.3e})")
            terr = (got.float() - full.float()).abs()[tail]
            print(f"  K={k}: re-scored rows bit-identical={same}, exact top-1 in K={top1}, argmax equal="
                  f"{int(got.float().argmax()) == int(full.float().argmax())}, scout |err| on the rest: "
                  f"max {terr.max().item():.3f} mean {terr.mean().item():.4f}")

    # ---- certified bound, token-frequency order, split hook, sampler-aware certification ----
    order = load_head_order(CKPT)
    print(f"\n[cert] scout order file: {'found' if order is not None else 'MISSING (identity order)'}")
    oh = TwoStageCPUHead(W, topk=512, order=order) if order is not None else head
    for i, h16 in enumerate(hs):
        x = h16.view(1, 1, d)
        full = F.linear(h16, W)[0]
        head.set_sampling()
        oh.set_sampling()
        a = head(x).view(-1).clone()
        hn = h16.float().double().norm().item()
        # soundness of the bound on every row: |z_i - a_i| <= beta_i ||h||
        ratio = ((full.float() - head.approx).abs() / (head.beta * hn)).max().item()
        b = oh(x).view(-1).clone()
        same_order = torch.equal(a, b)
        ok &= ratio < 1.0 and same_order
        # split hook: identical output, guess = argmax of the first N scout rows
        n_early = 8192
        oh.early_rows, got = n_early, []
        oh.on_guess = got.append
        c = oh(x).view(-1).clone()
        oh.early_rows, oh.on_guess = 0, None
        ref_guess = int(oh.perm[int(torch.argmax(oh.approx[:n_early]))])
        split_ok = torch.equal(b, c) and got == [ref_guess]
        # certification modes: greedy and top-20 active sets equal the FP16 head's
        for spec in ({"temperature": 0}, {"temperature": 0.7, "top_k": 20, "top_p": 0.8}):
            oh.set_sampling(**spec)
            g = oh(x).view(-1)
            if spec["temperature"] == 0:
                mode_ok = int(g.float().argmax()) == int(full.float().argmax())
            else:
                rv, ri = torch.topk(full.float(), 20)
                gv, gi = torch.topk(g.float(), 20)
                mode_ok = torch.equal(rv, gv) and set(ri.tolist()) == set(gi.tolist())
            split_ok &= mode_ok and oh.last_level == 0
        oh.set_sampling()
        ok &= split_ok
        print(f"  h{i}: max |z - a| / bound {ratio:.4f} (< 1); frequency order == token order {same_order}; split hook "
              f"identical + guess {split_ok}")

    # ---- batched head (verify of drafted tokens): row m == forward(row m), every sampler, escalation included ----
    print("\n[batch] forward_batch(H[M, D]) vs M x forward, per row bit-identical")
    hb = torch.cat([hs[i % 4] * (1 + 0.05 * i) for i in range(8)]).half()
    hb[3] = (hb[2].float() * 0.02).half()                 # a low-norm row: wide bounds -> escalation
    oh.threads = 6
    for spec, guard in (({}, None), ({"temperature": 0}, None), ({"temperature": 0.7, "top_k": 20}, None),
                        ({"temperature": 0.6}, 0.01), ({"temperature": 0.6}, -1)):
        oh.set_sampling(**spec)
        oh.guard = guard
        for m in (1, 2, 4, 5, 8):
            ref, lv = [], []
            for i in range(m):
                ref.append(oh(hb[i].view(1, 1, d)).view(-1).clone())
                lv.append(oh.last_level)
            got = oh.forward_batch(hb[:m])
            same = all(torch.equal(got[i], ref[i]) for i in range(m))
            if oh.spec["k"] == 1 or guard == -1:              # tokens-only greedy path (escalated / full rows too)
                k_save = oh.spec
                oh.set_sampling(temperature=0)
                g0 = oh.guard
                ref_t = [int(torch.argmax(oh(hb[i].view(1, 1, d)).view(-1))) for i in range(m)]
                same &= oh.forward_batch(hb[:m], logits=False) == ref_t
                oh.spec, oh.guard = k_save, g0
            ok &= same
            if m == 8:
                print(f"  {oh.mode_name():12s} guard {str(guard):5s} M=1,2,4,5,8 identical {same}; levels {lv}")
    oh.set_sampling()
    oh.guard = None
    h_dev8 = hb.cuda()
    oh.set_sampling(temperature=0)
    for m in (1, 2, 4, 8):
        hm = h_dev8[:m]
        ms_b = bench(lambda: oh.forward_batch(hm), n=20)
        ms_s = bench(lambda: [oh(hm[i].view(1, 1, d)) for i in range(m)], n=10)
        print(f"  greedy M={m}: forward_batch {ms_b:6.2f} ms | {m} x forward {ms_s:6.2f} ms")
    for m in (4, 8):
        hfm = hb[:m].float()
        outb = torch.empty(m, v, dtype=torch.float32)
        ms = bench(lambda: ext.int8_gemv_batch(oh.q, oh.scale, hfm, outb, 0, oh.idx, None, -1, 6), n=20)
        print(f"  scout-only batch M={m}: {ms:6.2f} ms")
    oh.set_sampling()

    # ---- latency ----
    h16 = hs[1]
    hf = h16.reshape(-1).float()
    print(f"\nFP16 head F.linear:             {bench(lambda: F.linear(h16, W)):6.2f} ms")
    out = torch.empty(v, dtype=torch.float32)
    for isa in isas:
        for th, pf in ((6, 0), (12, 0), (6, 1), (6, 2), (6, 4)):
            if isa == 0 and (th, pf) != (12, 0):
                continue
            ms = bench(lambda: ext.int8_gemv(head.q, head.scale, hf, out, 0, head.idx, None, isa, th, pf), n=5 if isa == 0 else 30)
            print(f"scout {['scalar', 'avx2', 'avx512'][isa]:6s} {th:2d} thr prefetch {pf}: {ms:6.2f} ms  "
                  f"({head.q.numel() / ms / 1e6:.1f} GB/s)")
    for k in (256, 512):
        idx = torch.empty(k, dtype=torch.long)
        print(f"torch.topk K={k}:              {bench(lambda: torch.topk(out, k, sorted=False)):6.3f} ms")
        print(f"scout + fused top-K K={k}:     {bench(lambda: ext.int8_gemv(head.q, head.scale, hf, out, k, idx, None, -1, 6, 0), n=30):6.2f} ms")
        print(f"re-score K={k}:                {bench(lambda: F.linear(h16, W.index_select(0, idx))):6.3f} ms")
    h_dev = h16.view(1, 1, d).cuda()
    head.threads = 6
    for k in (256, 512):
        head.topk = k
        head.reset_stats()
        ms = bench(lambda: head(h_dev), n=30)
        st = head.mean_stats()
        print(f"two-stage forward K={k}:       {ms:6.2f} ms  (d2h {st['d2h_ms']:.2f}, scout+top-K "
              f"{st['scout_ms']:.2f}, re-score+merge {st['rescore_ms']:.2f})")
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
