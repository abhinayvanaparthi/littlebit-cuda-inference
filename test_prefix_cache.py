"""
test_prefix_cache.py - CPU-only unit test of prefix_cache.PrefixKVCache (tiny synthetic layout, temp folder):
longest-common-prefix lookup, superseded prefixes, RAM tier LRU, disk cap LRU, restart re-index, orphan cleanup,
hidden-state round trip, fingerprint isolation, byte-exact reads from RAM and from disk.

Run:  .venv\\Scripts\\python.exe test_prefix_cache.py      (prints ALL PASS)
"""
import os
import shutil
import tempfile

import numpy as np
import torch

from prefix_cache import PrefixKVCache

L, REC = 3, 16
ok = True


def check(cond, msg):
    global ok
    ok &= bool(cond)
    print(("  PASS " if cond else "  FAIL ") + msg, flush=True)


def blob_for(tokens):
    g = torch.Generator().manual_seed(int(sum(tokens)) % 100000 + len(tokens))
    return torch.randint(0, 256, (L, len(tokens), REC), generator=g, dtype=torch.uint8)


def read(cache, e, m):
    out = np.zeros((L, m * REC), dtype=np.uint8)
    cache.read_into(e, m, lambda i: out[i])
    return torch.from_numpy(out).view(L, m, REC)


def main():
    root = tempfile.mkdtemp(prefix="pkv_")
    try:
        nb = L * REC                                   # bytes per token
        c = PrefixKVCache(root, "fp-A", L, REC, disk_cap_bytes=600 * nb, ram_cap_bytes=250 * nb, min_tokens=4,
                          verbose=False)
        a = list(range(100, 200))                      # 100 tokens
        ba = blob_for(a)
        h = torch.randn(1, 1, 8).half()
        c.put(a, ba.clone(), h)
        e, m = c.lookup(a[:60] + [7, 8, 9])
        check(e is not None and m == 60, f"LCP lookup (m = {m})")
        check(torch.equal(read(c, e, 60), ba[:, :60]), "read 60 slots from the RAM tier: byte-exact")
        c.flush()
        check(os.path.getsize(c._paths(e.key)[0]) == ba.numel(), "entry persisted (size)")
        e.blob = None                                  # force the disk path
        check(torch.equal(read(c, e, 100), ba), "read 100 slots from disk: byte-exact")
        check(torch.equal(c.hidden(e), h), "hidden state round trip")
        check(c.put(a[:3], blob_for(a[:3])) is None, "shorter than min_tokens: not cached")

        b = a + list(range(500, 550))                  # extends a: a is superseded
        c.put(b, blob_for(b))
        c.flush()
        check(len(c.entries) == 1 and c.lookup(a)[1] == 100, "prefix entry superseded by its extension")
        check(not os.path.exists(c._paths(e.key)[0]), "superseded entry's files deleted")

        d1 = list(range(1000, 1200))                   # 200 tokens: total 350 > ram cap 250 -> b's blob leaves RAM
        c.put(d1, blob_for(d1))
        c.flush()
        check(c.ram_bytes() <= 250 * nb, f"RAM tier within cap ({c.ram_bytes() // nb} <= 250 tokens)")
        eb, mb = c.lookup(b)
        check(torch.equal(read(c, eb, 150), blob_for(b)), "evicted-from-RAM entry still exact from disk")

        d2 = list(range(3000, 3300))                   # 300 tokens: 650 > disk cap 600 -> LRU (b) evicted
        c.lookup(d1)
        c.read_into(c.lookup(d1)[0], 10, lambda i: np.zeros(10 * REC, dtype=np.uint8))   # d1 recently used
        c.put(d2, blob_for(d2))
        c.flush()
        keys = {x.n for x in c.entries.values()}
        check(keys == {200, 300} and c.disk_bytes() <= 600 * nb, f"disk cap LRU: kept {sorted(keys)} tokens")

        # restart: re-index from disk; orphans removed; another fingerprint sees nothing
        open(os.path.join(c.dir, "deadbeef.kv"), "wb").write(b"x" * 10)
        open(os.path.join(c.dir, "cafe.kv.tmp"), "wb").write(b"x" * 10)
        del c
        c2 = PrefixKVCache(root, "fp-A", L, REC, disk_cap_bytes=600 * nb, min_tokens=4, verbose=False)
        check(sorted(x.n for x in c2.entries.values()) == [200, 300], "restart: entries re-indexed from disk")
        check(not os.path.exists(os.path.join(c2.dir, "deadbeef.kv")) and
              not os.path.exists(os.path.join(c2.dir, "cafe.kv.tmp")), "orphan / partial files removed")
        e2, m2 = c2.lookup(d2)
        check(m2 == 300 and torch.equal(read(c2, e2, 300), blob_for(d2)), "after restart: byte-exact from disk")
        c3 = PrefixKVCache(root, "fp-B", L, REC, min_tokens=4, verbose=False)
        check(c3.lookup(d2) == (None, 0), "other fingerprint: no hit")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
