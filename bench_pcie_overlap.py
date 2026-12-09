"""
bench_pcie_overlap.py - Step 1 of the pinned-RAM Q8 KV offload: can this GPU stream KV over PCIe while it decodes?

  1. Pinned H2D bandwidth (cudaMemcpyAsync from a cudaHostAlloc block) for 1 / 4 / 8 / 16 / 32 MiB transfers.
  2. Stream overlap: a CUDA graph of NF4 GEMVs (one decoder layer's 4 fused launches x 36, the real kernels at the
     real shapes, random weights) on a compute stream vs H2D copies on a copy stream; alone and concurrently.
     overlap = (T_compute + T_copy - T_both) / min(T_compute, T_copy): 1 = fully hidden, 0 = serialized.
  3. The decode pipeline inside ONE CUDA graph: per layer, copy layer l into slot l & 1 on a forked copy stream
     (waits until layer l - 2 released that slot), the layer's GEMVs wait for their copy. Then the memcpy nodes are
     resized in the instantiated graph (cudaGraphExecMemcpyNodeSetParams1D) and the copied bytes are checked.
  4. Windows per-process counters before / after pinning 1 GiB (does page-locked RAM show up as "Shared Usage"?).

Run:  .\\run_with_msvc.bat bench_pcie_overlap.py      -> logs/bench_pcie_overlap.{log,json}
"""
import json
import os
import sys
import time

import torch

from bench_nf4_graph import Tee, gpu_counters
from cuda_kv_offload_ops import H2D, alloc_pinned, get_offload_ext
from cuda_nf4_hadamard_ops import NF4HadamardLinear, get_ext

DEV = "cuda:0"
MiB = 1 << 20
N_LAYERS = 36


def timed(fn, reps):
    """Mean ms per call of fn() on the current stream (one warm-up)."""
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def make_layer():
    """The 4 fused NF4 launches of one Qwen3-8B decoder layer, random codes (kernel time depends only on shape)."""
    lins = [NF4HadamardLinear(4096, 6144), NF4HadamardLinear(4096, 4096),
            NF4HadamardLinear(4096, 24576, mode=1), NF4HadamardLinear(12288, 4096)]
    g = torch.Generator(device=DEV).manual_seed(0)
    for m in lins:
        m.qweight.copy_(torch.randint(-2 ** 31, 2 ** 31 - 1, m.qweight.shape, dtype=torch.int32, device=DEV, generator=g))
        m.scales.fill_(0.01)
        m.signs.copy_(torch.where(torch.rand(m.in_features, device=DEV, generator=g) < 0.5, -1.0, 1.0).half())
    x = torch.randn(1, 1, 4096, device=DEV, dtype=torch.float16)
    return lins, x


def run_layer(lins, x, between=None):
    qkv, o, gu, dn = lins
    qkv(x)
    if between is not None:
        between()
    o(x)
    return dn(gu(x))


def main():
    log_path = "logs/bench_pcie_overlap.log"
    sys.stdout = Tee(log_path)
    res = {}
    ext = get_offload_ext()
    get_ext()
    print(f"[gpu] {torch.cuda.get_device_name(0)}, torch {torch.__version__}, CUDA {torch.version.cuda}")

    # ---- 1. bandwidth ----
    host = alloc_pinned(64 * MiB)
    host.copy_(torch.randint(0, 256, (64 * MiB,), dtype=torch.uint8))
    dbuf = torch.empty(64 * MiB, dtype=torch.uint8, device=DEV)
    hp, dp = host.data_ptr(), dbuf.data_ptr()
    bw = {}
    for size in (1, 4, 8, 16, 32):
        ms = timed(lambda: ext.memcpy_async(dp, hp, size * MiB, H2D), reps=max(8, 256 // size))
        bw[size] = size * MiB / (ms / 1e3) / 1e9
        print(f"[bw] H2D {size:>2} MiB: {ms:.3f} ms = {bw[size]:.2f} GB/s")
    assert torch.equal(dbuf[:32 * MiB].cpu(), host[:32 * MiB])
    res["h2d_gbps"] = {f"{k}MiB": round(v, 2) for k, v in bw.items()}

    # ---- 2. stream overlap ----
    lins, x = make_layer()
    for _ in range(2):
        run_layer(lins, x)
    torch.cuda.synchronize()
    comp = torch.cuda.Stream()
    copy = torch.cuda.Stream()
    gc_ = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gc_):
        for _ in range(N_LAYERS):
            run_layer(lins, x)
    t_comp = timed(gc_.replay, 10)
    print(f"[compute] 36 x (qkv, o, gate_up, down) GEMV graph: {t_comp:.2f} ms")
    res["compute_ms"] = round(t_comp, 3)
    ov = {}
    for size in (4, 8, 16):
        n_copies = N_LAYERS

        def copies():
            for l in range(n_copies):
                ext.memcpy_async(dp + (l % 2) * 32 * MiB, hp, size * MiB, H2D)

        with torch.cuda.stream(copy):
            t_copy = timed(copies, 5)
        # concurrent: both streams start after one event, end joined on the default stream
        def both():
            s0 = torch.cuda.Event()
            s0.record()
            comp.wait_event(s0)
            copy.wait_event(s0)
            ec, ex = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            st = torch.cuda.Event(enable_timing=True)
            st.record()
            with torch.cuda.stream(comp):
                gc_.replay()
                ec.record()
            with torch.cuda.stream(copy):
                copies()
                ex.record()
            torch.cuda.current_stream().wait_stream(comp)
            torch.cuda.current_stream().wait_stream(copy)
            return st, ec, ex
        both()
        torch.cuda.synchronize()
        tb, tc_in = [], []
        for _ in range(5):
            st, ec, ex = both()
            torch.cuda.synchronize()
            tb.append(max(st.elapsed_time(ec), st.elapsed_time(ex)))
            tc_in.append(st.elapsed_time(ec))
        t_both, t_c2 = sum(tb) / len(tb), sum(tc_in) / len(tc_in)
        ratio = (t_comp + t_copy - t_both) / min(t_comp, t_copy)
        ov[size] = {"copy_ms": round(t_copy, 2), "both_ms": round(t_both, 2), "compute_in_both_ms": round(t_c2, 2),
                    "overlap": round(ratio, 3), "copy_gbps_alone": round(36 * size * MiB / (t_copy / 1e3) / 1e9, 2)}
        print(f"[streams] 36 x {size:>2} MiB copies {t_copy:6.2f} ms alone | compute {t_comp:.2f} ms alone | "
              f"concurrent {t_both:6.2f} ms (compute finishes at {t_c2:.2f}) -> overlap {ratio:.2f}")
    res["stream_overlap"] = ov

    # ---- 3. the 1-layer-ahead pipeline as one CUDA graph + memcpy node resize ----
    slots = torch.zeros(2, 32 * MiB, dtype=torch.uint8, device=DEV)
    hostkv = alloc_pinned(N_LAYERS * MiB * 8 + 32 * MiB)            # 36 "layers" at a 8 MiB stride (+ slack)
    hostkv.copy_(torch.randint(0, 256, (hostkv.numel(),), dtype=torch.uint8))
    hk = hostkv.data_ptr()
    stride = 8 * MiB

    def capture(nbytes, with_copy=True, with_comp=True):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        done = [torch.cuda.Event() for _ in range(N_LAYERS)]
        copied = [torch.cuda.Event() for _ in range(N_LAYERS)]
        with torch.cuda.graph(g):
            main_s = torch.cuda.current_stream()
            fork = torch.cuda.Event()
            fork.record(main_s)
            copy.wait_event(fork)
            for l in range(N_LAYERS):
                if with_copy:
                    with torch.cuda.stream(copy):
                        if l >= 2:
                            copy.wait_event(done[l - 2])
                        ext.memcpy_async(slots[l & 1].data_ptr(), hk + l * stride, nbytes, H2D)
                        copied[l].record(copy)
                if with_comp:
                    run_layer(lins, x, between=(lambda l=l: main_s.wait_event(copied[l])) if with_copy else None)
                elif with_copy:
                    main_s.wait_event(copied[l])
                done[l].record(main_s)
            main_s.wait_stream(copy)
        g.instantiate()
        return g

    pipe = {}
    t_c_graph = None
    g_c = capture(MiB, with_copy=False)
    t_c_graph = timed(g_c.replay, 10)
    for size in (1, 4, 8):
        g_x = capture(size * MiB, with_comp=False)
        g_b = capture(size * MiB)
        t_x, t_b = timed(g_x.replay, 10), timed(g_b.replay, 10)
        ratio = (t_c_graph + t_x - t_b) / min(t_c_graph, t_x)
        pipe[size] = {"copy_only_ms": round(t_x, 2), "pipeline_ms": round(t_b, 2), "overlap": round(ratio, 3),
                      "slowdown_vs_compute": round(t_b / t_c_graph, 3)}
        print(f"[graph] per-layer {size} MiB: compute {t_c_graph:.2f} ms, copies {t_x:.2f} ms, pipelined "
              f"{t_b:.2f} ms ({t_b / t_c_graph:.3f}x compute) -> overlap {ratio:.2f}")
        del g_x
    # resize the 36 memcpy nodes of the last pipeline graph (8 MiB) to 3 MiB + 4 KiB and check what landed
    graph_h, exec_h = g_b.raw_cuda_graph(), g_b.raw_cuda_graph_exec()
    nodes = ext.graph_memcpy_nodes(int(graph_h))
    assert len(nodes) == N_LAYERS and all(n[3] == 8 * MiB for n in nodes), [n[3] for n in nodes]
    new = 3 * MiB + 4096
    t0 = time.perf_counter()
    ext.set_memcpy_sizes(int(exec_h), [n[0] for n in nodes], [n[1] for n in nodes], [n[2] for n in nodes],
                         [new] * len(nodes), H2D)
    t_upd = (time.perf_counter() - t0) * 1e6
    slots.zero_()
    g_b.replay()
    torch.cuda.synchronize()
    # layers 34 / 35 are the last writers of slots 0 / 1
    ok = all(torch.equal(slots[s, :new].cpu(), hostkv[(34 + s) * stride:(34 + s) * stride + new]) for s in (0, 1))
    ok = ok and int(slots[:, new:].count_nonzero()) == 0
    t_small = timed(g_b.replay, 10)
    print(f"[graph] resized 36 memcpy nodes 8 MiB -> {new} B in {t_upd:.0f} us total; bytes correct: {ok}; "
          f"replay {t_small:.2f} ms")
    res["graph_pipeline"] = {str(k): v for k, v in pipe.items()}
    res["graph_compute_ms"] = round(t_c_graph, 3)
    res["memcpy_resize"] = {"ok": ok, "us_for_36_nodes": round(t_upd, 1), "replay_ms_after": round(t_small, 2)}
    assert ok

    # ---- 4. does pinned RAM count as WDDM shared usage? ----
    del g_b, g_c
    torch.cuda.synchronize()
    c0 = gpu_counters()
    big = alloc_pinned(1024 * MiB)
    big.fill_(1)
    c1 = gpu_counters()
    del big
    c2 = gpu_counters()
    print(f"[counters] before {c0} | 1 GiB pinned {c1} | freed {c2}")
    res["counters_pinned_1gib"] = {"before": c0, "pinned": c1, "freed": c2}
    json.dump(res, open("logs/bench_pcie_overlap.json", "w"), indent=1)
    print("[done] logs/bench_pcie_overlap.json")


if __name__ == "__main__":
    main()
