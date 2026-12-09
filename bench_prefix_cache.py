"""
bench_prefix_cache.py - gate of the persistent prefix KV cache (prefix_cache.py, PROJECT_HANDOFF §4k).

  1. Fresh: prefill an N-token wikitext prompt (default 8,192) -> logits L0, last hidden state, 64 greedy steps
     (ids + logits). Right after the prefill its KV (slots 0..N-1, all 36 layers) goes to the prefix cache -> disk.
  2. Clear: zero the whole pinned KV block, drop the cache object (RAM tier), open a NEW cache on the same folder
     (as after a server restart).
  3. Restore from disk: lookup(prompt) -> full hit; import_kv -> the restored bytes must equal the saved ones
     (0 bytes differ); restore time; the lm_head on the restored hidden state must give L0 bit for bit, and the 64
     greedy steps must repeat ids + logits bit for bit (no prefill at all).
  4. Partial hit: prompt2 = prompt[:M] + new text. Live prefix reuse (prefill(prompt2, start=M) on the live cache) vs
     restore-from-disk of M tokens + the same prefill(start=M): logits + 32 greedy steps bit-identical.
  5. RAM-tier restore time (same entry, blob resident).
The test folder (kv_cache/bench_*) is deleted at the end.

Run:  .\\run_with_msvc.bat bench_prefix_cache.py [--tokens 8192]   (logs/bench_prefix_cache.{log,json}, ~3 min)
"""
import argparse
import json
import os
import shutil
import sys
import time

import torch

from bench_kv_offload import long_ids
from bench_nf4_graph import Tee
from prefix_cache import PrefixKVCache
from run_qwen3_nf4 import NF4Decoder, load_nf4_model

STEPS = 64


def greedy(dec, logits, steps, buf):
    toks = []
    for i in range(steps):
        buf[i].copy_(logits[0], non_blocking=True)
        t = int(logits.argmax(-1))
        toks.append(t)
        logits = dec.step(t)
    torch.cuda.synchronize()
    return toks, buf[:steps].clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--partial", type=int, default=6000, help="M: shared prefix of the partial-hit prompt")
    ap.add_argument("--max-ctx", type=int, default=16384)
    args = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    sys.stdout = Tee("logs/bench_prefix_cache.log")
    root = os.path.join("kv_cache", f"bench_{os.getpid()}")
    res = {"tokens": args.tokens}
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(("  PASS " if cond else "  FAIL ") + msg, flush=True)

    model, tok = load_nf4_model(verbose=False)
    head = model.lm_head
    head.set_sampling(temperature=0)
    dec = NF4Decoder(model, args.max_ctx, mode="graph", kv_dtype="q8", kv_offload="pinned")
    layers, rec = dec.kv_layout
    fp = "bench-" + str(args.tokens)
    vocab = head.weight.shape[0]
    buf = torch.empty(STEPS, vocab, dtype=torch.float16, pin_memory=True)
    ids = long_ids(tok, args.tokens, offset=300000)[0].tolist()
    dec.prefill(torch.tensor([ids[:40]]))
    dec.step(5)

    # 1. fresh prefill, save, reference continuation
    t0 = time.perf_counter()
    l0 = dec.prefill(torch.tensor([ids])).clone()
    torch.cuda.synchronize()
    t_pre = time.perf_counter() - t0
    hid0 = dec.out.detach().cpu().clone()
    cache = PrefixKVCache(root, fp, layers, rec, disk_cap_bytes=4 << 30, ram_cap_bytes=1 << 30, min_tokens=512)
    t0 = time.perf_counter()
    blob = dec.export_kv(len(ids))
    t_export = time.perf_counter() - t0
    saved = blob.clone()
    cache.put(ids, blob, hid0)
    t0 = time.perf_counter()
    cache.flush()
    t_write = time.perf_counter() - t0
    ref_toks, ref_logits = greedy(dec, l0, STEPS, buf)
    print(f"[fresh] {len(ids)}-token prefill {t_pre:.1f} s ({len(ids) / t_pre:.0f} tok/s); export {t_export:.2f} s, "
          f"disk write {t_write:.2f} s ({saved.numel() / 2 ** 20:.0f} MiB); greedy {ref_toks[:8]} ...", flush=True)

    # 2. clear everything
    del cache
    dec.kv_host.zero_()
    dec.seq_len = 0
    cache = PrefixKVCache(root, fp, layers, rec, disk_cap_bytes=4 << 30, ram_cap_bytes=1 << 30, min_tokens=512)
    check(len(cache.entries) == 1 and cache.ram_bytes() == 0, "new cache object: 1 entry indexed from disk, RAM tier empty")

    # 3. restore from disk, full hit
    e, m = cache.lookup(ids)
    check(e is not None and m == len(ids), f"lookup: full hit (m = {m})")
    t0 = time.perf_counter()
    dec.import_kv(m, lambda w: cache.read_into(e, m, w))
    t_restore = time.perf_counter() - t0
    hid = cache.hidden(e)
    same = torch.equal(dec.kv_host[:, :m], saved)
    nd = int((dec.kv_host[:, :m] != saved).sum())
    check(same and nd == 0, f"restored KV: {nd} bytes differ of {saved.numel():,}")
    check(t_restore < 2.0, f"restore of {m} tokens from disk: {t_restore:.2f} s ({saved.numel() / 2 ** 20 / t_restore:.0f} "
                           f"MiB/s; target < 2 s)")
    check(torch.equal(hid, hid0), "last hidden state restored bit-exact")
    l1 = head(hid.cuda())[:, -1, :].clone()
    check(torch.equal(l1, l0), "lm_head(restored hidden) == fresh prefill logits (bit-exact)")
    toks1, logits1 = greedy(dec, l1, STEPS, buf)
    check(toks1 == ref_toks and torch.equal(logits1, ref_logits),
          f"{STEPS} greedy steps after the restore: ids + logits identical to the fresh prefill run")
    res.update(prefill_s=round(t_pre, 2), export_s=round(t_export, 3), disk_write_s=round(t_write, 2),
               restore_disk_s=round(t_restore, 3), mib=round(saved.numel() / 2 ** 20), bytes_differ=nd)

    # 4. partial hit: live prefix reuse vs restore-from-disk of M tokens, both + prefill(start=M)
    M = args.partial
    extra = tok.encode("\n\nQuestion: summarize the passage above in three sentences.\nAnswer:", add_special_tokens=False)
    ids2 = ids[:M] + extra
    dec.import_kv(len(ids), lambda w: cache.read_into(e, len(ids), w))      # live cache = the prompt again
    la = dec.prefill(torch.tensor([ids2]), start=M).clone()
    ta, lga = greedy(dec, la, 32, buf)
    dec.kv_host.zero_()
    e2, m2 = cache.lookup(ids2)
    check(e2 is e and m2 == M, f"partial lookup: LCP {m2} == {M}")
    dec.import_kv(m2, lambda w: cache.read_into(e2, m2, w))
    lb = dec.prefill(torch.tensor([ids2]), start=m2).clone()
    tb, lgb = greedy(dec, lb, 32, buf)
    check(torch.equal(la, lb) and ta == tb and torch.equal(lga, lgb),
          f"partial hit ({M} restored + {len(extra)} prefilled): logits + 32 greedy steps identical to live reuse")

    # 5. RAM tier
    blob2 = dec.export_kv(M)
    cache2 = PrefixKVCache(root + "_ram", fp, layers, rec, min_tokens=512)
    e3 = cache2.put(ids[:M], blob2, None)
    t0 = time.perf_counter()
    dec.import_kv(M, lambda w: cache2.read_into(e3, M, w))
    t_ram = time.perf_counter() - t0
    print(f"[ram] restore of {M} tokens from the RAM tier: {t_ram:.3f} s")
    res["restore_ram_s_partial"] = round(t_ram, 3)
    cache2.flush()

    dec.free()
    del cache, cache2
    for r in (root, root + "_ram"):
        shutil.rmtree(r, ignore_errors=True)
    res["all_pass"] = ok
    json.dump(res, open("logs/bench_prefix_cache.json", "w"), indent=1)
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
