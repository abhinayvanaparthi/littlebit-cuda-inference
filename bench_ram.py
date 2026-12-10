"""Host RAM profile of the Stage 4 runtime (Milestone 5, PROJECT_HANDOFF §4m).

Per stage: working set (RSS), Windows private commit (PrivateBytes = psutil `private`), their peaks, the system
commit charge / limit and available physical RAM (GetPerformanceInfo), and torch's reserved GPU memory. Under WDDM
every cudaMalloc is also charged to the process commit (1 GiB of device memory = +1 GiB private), so ~3.5 GiB of the
private commit is the GPU weights + KV slots and cannot be removed on the host side.

  .\\run_with_msvc.bat bench_ram.py [--max-ctx 16384|32768] [--kv-offload pinned] [--tag T]   # in-process, ~1 min
  .venv\\Scripts\\python.exe bench_ram.py --attach-port 8000 [--tag T]                          # a running server

Stages: cuda (context + cuBLAS) -> load (load_nf4_model) -> build (build_decoder) -> steady (512-token wikitext-test
prefill + 64 greedy steps, greedy head sampler as in bench_kv_offload). Lists the model's CPU tensors with their
backing (VirtualQuery: private / read-only file mapping / copy-on-write mapping, which Windows charges to commit).
System paging is not per-process on Windows: sample it alongside, e.g.
  Get-Counter '\\Memory\\Pages Output/sec','\\Memory\\Available MBytes' -SampleInterval 1 -Continuous
(pagefile writes summed over the run; PROJECT_HANDOFF §4m).
Writes logs/bench_ram_<tag>.json.
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import time

import psutil

torch_mod = None
GIB = 1024 ** 3
MIB = 1024 ** 2


class PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                ("HandleCount", wt.DWORD), ("ProcessCount", wt.DWORD), ("ThreadCount", wt.DWORD)]


class MBI(ctypes.Structure):
    _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p), ("AllocationProtect", wt.DWORD),
                ("PartitionId", wt.WORD), ("RegionSize", ctypes.c_size_t), ("State", wt.DWORD),
                ("Protect", wt.DWORD), ("Type", wt.DWORD)]


def mem_kind(ptr):
    """VirtualQuery: private / mapped read-only / mapped copy-on-write (charged to commit) / image."""
    m = MBI()
    ctypes.windll.kernel32.VirtualQuery(ctypes.c_void_p(ptr), ctypes.byref(m), ctypes.sizeof(m))
    if m.Type == 0x40000:
        return "mapped copy-on-write (commit charged)" if m.Protect in (0x08, 0x80) else "mapped read-only (file-backed)"
    return {0x20000: "private", 0x1000000: "image"}.get(m.Type, hex(m.Type))


def system_mem():
    pi = PERFORMANCE_INFORMATION()
    pi.cb = ctypes.sizeof(pi)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb)
    ps = pi.PageSize
    return {"commit_gib": pi.CommitTotal * ps / GIB, "commit_limit_gib": pi.CommitLimit * ps / GIB,
            "phys_avail_gib": pi.PhysicalAvailable * ps / GIB, "phys_total_gib": pi.PhysicalTotal * ps / GIB}


def proc_mem(p):
    m = p.memory_info()
    return {"rss_mib": m.rss / MIB, "private_mib": m.private / MIB, "peak_rss_mib": m.peak_wset / MIB,
            "peak_private_mib": m.peak_pagefile / MIB, "page_faults": m.num_page_faults}


def snap(p, stage, rows):
    r = {"stage": stage, **proc_mem(p), **system_mem()}
    if torch_mod is not None and p.pid == os.getpid():
        r["gpu_reserved_mib"] = torch_mod.cuda.memory_reserved() / MIB
    rows.append(r)
    print(f"[{stage:>7}] RSS {r['rss_mib']:7.0f} MiB  private {r['private_mib']:7.0f} MiB  (peak RSS "
          f"{r['peak_rss_mib']:6.0f} / private {r['peak_private_mib']:6.0f})  system commit {r['commit_gib']:5.2f} / "
          f"{r['commit_limit_gib']:5.2f} GiB  avail {r['phys_avail_gib']:5.2f} GiB"
          + (f"  GPU reserved {r['gpu_reserved_mib']:.0f} MiB" if "gpu_reserved_mib" in r else ""), flush=True)
    return r


def cpu_tensors(model):
    """CPU tensors >= 1 MiB reachable from the model (and its lm_head), with mmap / private storage."""
    import torch
    seen, out = set(), []
    objs = list(model.named_parameters()) + list(model.named_buffers())
    head = model.lm_head
    for name in ("q", "scale", "beta", "perm", "perm32", "approx", "key", "out16"):
        t = getattr(head, name, None)
        if isinstance(t, torch.Tensor):
            objs.append((f"lm_head.{name}", t))
    for name, t in objs:
        if t.device.type != "cpu" or t.nbytes < MIB:
            continue
        st = t.untyped_storage()
        if st.data_ptr() in seen:
            continue
        seen.add(st.data_ptr())
        out.append({"name": name, "mib": st.nbytes() / MIB, "dtype": str(t.dtype).replace("torch.", ""),
                    "kind": mem_kind(st.data_ptr())})
    return out


def find_server_pid(port):
    for c in psutil.net_connections(kind="tcp"):
        if c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN and c.pid:
            return c.pid
    raise SystemExit(f"no process listening on port {port}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attach-port", type=int, default=0, help="measure a running server instead")
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--kv-offload", default="pinned")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--prompt", type=int, default=512, help="wikitext-test prompt tokens for the steady stage")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rows = []
    tag = args.tag or (f"server{args.attach_port}" if args.attach_port else f"{args.kv_offload}_{args.max_ctx}")
    out = {"tag": tag, "args": vars(args)}

    if args.attach_port:
        p = psutil.Process(find_server_pid(args.attach_port))
        print(f"server pid {p.pid}: {' '.join(p.cmdline()[-6:])}")
        snap(p, "server", rows)
    else:
        global torch_mod
        p = psutil.Process()
        import torch
        torch_mod = torch
        snap(p, "import", rows)
        torch.ones(64, 64, device="cuda").half() @ torch.ones(64, 64, device="cuda").half()
        torch.cuda.synchronize()
        snap(p, "cuda", rows)
        from run_qwen3_nf4 import build_decoder, load_nf4_model
        t0 = time.perf_counter()
        model, tok = load_nf4_model(verbose=False)
        out["load_s"] = time.perf_counter() - t0
        snap(p, "load", rows)
        out["cpu_tensors"] = cpu_tensors(model)
        for t in out["cpu_tensors"]:
            print(f"    {t['name']:<36} {t['mib']:7.1f} MiB {t['dtype']:<8} {t['kind']}")
        t0 = time.perf_counter()
        dec = build_decoder(model, max_cache_len=args.max_ctx, kv_offload=args.kv_offload, verbose=False)
        out["build_s"] = time.perf_counter() - t0
        snap(p, "build", rows)
        from calib_dataset import _wikitext_articles         # the bench_kv_offload gate text, greedy sampler
        text = "\n\n".join(_wikitext_articles("test"))
        ids = torch.tensor([tok.encode(text[:20000], add_special_tokens=False)[:args.prompt]])
        head = model.lm_head
        if hasattr(head, "set_sampling"):
            head.set_sampling(temperature=0)
            head.reset_stats()
        with torch.no_grad():
            logits = dec.prefill(ids)
            t = int(logits.argmax())
            t0 = time.perf_counter()
            for _ in range(args.steps):
                t = int(dec.step(t).argmax())
            torch.cuda.synchronize()
        out["decode_tok_s"] = args.steps / (time.perf_counter() - t0)
        snap(p, "steady", rows)
        if hasattr(head, "mean_stats"):
            out["head_levels"] = head.mean_stats()["levels"]
            print(f"head re-score levels {out['head_levels']} (a 'full' fallback reads the whole mapped FP16 head)")
        out["vram_alloc_peak_mib"] = torch.cuda.max_memory_allocated() / MIB
        print(f"decode {out['decode_tok_s']:.2f} tok/s (sanity only), load {out['load_s']:.1f} s, build "
              f"{out['build_s']:.1f} s")
        dec.free() if hasattr(dec, "free") else None
    out["rows"] = rows
    os.makedirs("logs", exist_ok=True)
    with open(f"logs/bench_ram_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"-> logs/bench_ram_{tag}.json")


if __name__ == "__main__":
    main()
