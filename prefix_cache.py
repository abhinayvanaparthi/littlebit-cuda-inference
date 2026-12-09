"""
prefix_cache.py - persistent prefix KV cache (RAM + disk) for the Stage 4 Q8 KV cache (PROJECT_HANDOFF §4k).

An entry is the exact KV of a token sequence: Q8 records [layers, n, rec] uint8 (rec = 2,080 B, the token-major
format of cuda_decode_attn.cu, copied byte for byte from the decoder) + optionally the final-norm hidden state of its
last token (a full hit then needs no prefill: the caller re-runs only the lm_head, under its current sampler). Keys hash the exact token ids together with a fingerprint of the
model / KV configuration, so an entry is only ever restored into the configuration that wrote it.

  lookup(ids)        -> (entry, m): the entry sharing the longest common token prefix m with ids. KV at a position
                        depends only on the tokens up to it, so slots 0..m-1 of the entry are the KV of ids[:m].
  read_into(e, m, w) -> copies slots 0..m-1 of every layer to w(layer) (a writable uint8 numpy view of m * rec bytes):
                        from the RAM tier if the entry is resident, else straight from its file (one read per layer).
  put(ids, blob, h)  -> new entry; entries whose tokens are a prefix of ids are superseded and removed. The blob stays
                        in the RAM tier (LRU, --prefix-ram-gb) and a writer thread persists it (tmp file + rename;
                        the .json meta is written last, so a half-written entry is never indexed).
Disk tier: <root>/<fingerprint[:16]>/<key>.{kv,json[,hidden]}, LRU by last use (file mtime), capped (--prefix-cache-gb).
"""
import hashlib
import json
import os
import queue
import threading
import time

import numpy as np
import torch

FORMAT = "q8-token-major-v1"


def fingerprint(parts):
    """Hash of everything the KV bytes depend on (model files, KV centers, record layout, prefill path)."""
    h = hashlib.sha256(FORMAT.encode())
    for p in parts:
        h.update(repr(p).encode() if not isinstance(p, bytes) else p)
    return h.hexdigest()


def file_fingerprint(path):
    """Cheap identity of a large file: size + mtime (+ the bytes of small files)."""
    st = os.stat(path)
    if st.st_size <= (1 << 20):
        return open(path, "rb").read()
    return f"{os.path.basename(path)}:{st.st_size}:{int(st.st_mtime)}"


class Entry:
    __slots__ = ("key", "tokens", "n", "layers", "rec", "last_used", "blob", "hidden", "on_disk", "nbytes",
                 "has_hidden")

    def __init__(self, key, tokens, layers, rec):
        self.key, self.tokens = key, np.asarray(tokens, dtype=np.int32)
        self.n, self.layers, self.rec = len(self.tokens), layers, rec
        self.nbytes = self.layers * self.n * self.rec
        self.last_used = time.time()
        self.blob = self.hidden = None
        self.on_disk = self.has_hidden = False


class PrefixKVCache:
    def __init__(self, root, fp, layers, rec, disk_cap_bytes=4 << 30, ram_cap_bytes=1 << 30, min_tokens=512,
                 verbose=True):
        self.fp, self.layers, self.rec = fp, layers, rec
        self.dir = os.path.join(root, fp[:16])
        os.makedirs(self.dir, exist_ok=True)
        self.disk_cap, self.ram_cap, self.min_tokens = int(disk_cap_bytes), int(ram_cap_bytes), int(min_tokens)
        self.lock = threading.RLock()
        self.entries = {}
        self.stats = {"lookups": 0, "hits": 0, "restored_tokens": 0, "puts": 0, "written": 0, "evicted": 0}
        self._q = queue.Queue()
        self._load_index()
        self._writer = threading.Thread(target=self._write_loop, daemon=True, name="prefix-kv-writer")
        self._writer.start()
        if verbose:
            print(f"[prefix-cache] {self.dir}: {len(self.entries)} entries, {self.disk_bytes() / 2 ** 20:.0f} MiB on "
                  f"disk (cap {self.disk_cap / 2 ** 30:.1f} GiB, RAM tier {self.ram_cap / 2 ** 30:.1f} GiB)")

    # ---- index ----
    def key(self, tokens):
        return hashlib.sha256(self.fp.encode() + np.asarray(tokens, dtype=np.int32).tobytes()).hexdigest()[:40]

    def _paths(self, key):
        b = os.path.join(self.dir, key)
        return b + ".kv", b + ".json", b + ".hidden"

    def _load_index(self):
        for name in os.listdir(self.dir):
            if not name.endswith(".json"):
                continue
            kv, meta, lg = self._paths(name[:-5])
            try:
                m = json.load(open(meta))
                assert m["fingerprint"] == self.fp and m["layers"] == self.layers and m["rec"] == self.rec
                e = Entry(m["key"], m["tokens"], self.layers, self.rec)
                assert os.path.getsize(kv) == e.nbytes
                e.on_disk, e.has_hidden = True, bool(m.get("has_hidden")) and os.path.exists(lg)
                e.last_used = os.path.getmtime(kv)
                self.entries[e.key] = e
            except Exception:  # noqa: BLE001 - incomplete / foreign entry: remove it
                for p in (kv, meta, lg, kv + ".tmp"):
                    if os.path.exists(p):
                        os.remove(p)
        for name in os.listdir(self.dir):                       # orphans of an interrupted write
            if name.endswith(".tmp") or (name.endswith(".kv") and name[:-3] not in self.entries):
                os.remove(os.path.join(self.dir, name))

    def disk_bytes(self):
        with self.lock:
            return sum(e.nbytes for e in self.entries.values() if e.on_disk)

    def ram_bytes(self):
        with self.lock:
            return sum(e.nbytes for e in self.entries.values() if e.blob is not None)

    # ---- lookup / restore ----
    def lookup(self, tokens):
        """(entry, m) with the longest common prefix m >= 1 between tokens and an entry, else (None, 0)."""
        t = np.asarray(tokens, dtype=np.int32)
        best, best_m = None, 0
        with self.lock:
            self.stats["lookups"] += 1
            for e in self.entries.values():
                n = min(e.n, len(t))
                if n <= best_m:
                    continue
                diff = np.flatnonzero(e.tokens[:n] != t[:n])
                m = int(diff[0]) if diff.size else n
                if m > best_m:
                    best, best_m = e, m
        return best, best_m

    def read_into(self, e, m, writer):
        """Slots 0..m-1 of every layer of entry e -> writer(layer) (uint8 numpy array of m * rec bytes)."""
        assert 0 < m <= e.n
        nb = m * self.rec
        with self.lock:
            blob = e.blob
            e.last_used = time.time()
        if blob is not None:
            src = blob.numpy()
            for i in range(self.layers):
                writer(i)[:] = src[i, :m].reshape(-1)
        else:
            kv = self._paths(e.key)[0]
            with open(kv, "rb", buffering=0) as f:
                for i in range(self.layers):
                    f.seek(i * e.n * self.rec)
                    dst = writer(i)
                    got = f.readinto(memoryview(dst))
                    assert got == nb, (got, nb)
            os.utime(kv)
        with self.lock:
            self.stats["hits"] += 1
            self.stats["restored_tokens"] += m

    def hidden(self, e):
        """fp16 final-norm hidden state [1, 1, D] of the entry's last token (CPU), or None."""
        with self.lock:
            if e.hidden is not None:
                return e.hidden
            if not e.has_hidden:
                return None
        raw = np.fromfile(self._paths(e.key)[2], dtype=np.float16)
        return torch.from_numpy(raw).view(1, 1, -1)

    # ---- insert ----
    def put(self, tokens, blob, hidden=None):
        """tokens: the n committed ids; blob: CPU uint8 [layers, n, rec] (ownership passes to the cache);
        hidden: fp16 final-norm hidden state [1, 1, D] of the last token or None. Returns the entry (None if shorter than min_tokens)."""
        n = len(tokens)
        if n < self.min_tokens:
            return None
        assert blob.dtype == torch.uint8 and tuple(blob.shape) == (self.layers, n, self.rec), tuple(blob.shape)
        key = self.key(tokens)
        with self.lock:
            self.stats["puts"] += 1
            old = self.entries.get(key)
            if old is not None:                                  # same sequence: refresh the hidden state / recency only
                old.last_used = time.time()
                if hidden is not None and old.hidden is None and not old.has_hidden:
                    old.hidden = hidden.detach().to("cpu", torch.float16).contiguous()
                    self._q.put(("hidden", old))
                return old
            e = Entry(key, tokens, self.layers, self.rec)
            if e.nbytes > self.disk_cap:
                return None
            e.blob = blob.contiguous()
            e.hidden = None if hidden is None else hidden.detach().to("cpu", torch.float16).contiguous()
            t = e.tokens
            for o in list(self.entries.values()):                # superseded: a prefix of the new sequence
                if o.n <= e.n and np.array_equal(o.tokens, t[:o.n]):
                    self._drop(o)
            self.entries[key] = e
            self._trim_ram(keep=e)
        self._q.put(("write", e))
        return e

    def _drop(self, e):
        self.entries.pop(e.key, None)
        e.blob = None
        self._q.put(("delete", e))

    def _trim_ram(self, keep=None):
        """RAM tier LRU (entries already on disk lose their blob; unwritten ones keep it until written)."""
        res = sorted((x for x in self.entries.values() if x.blob is not None and x is not keep and x.on_disk),
                     key=lambda x: x.last_used)
        total = self.ram_bytes()
        for x in res:
            if total <= self.ram_cap:
                break
            x.blob = None
            total -= x.nbytes

    def _trim_disk(self):
        with self.lock:
            on = sorted((x for x in self.entries.values() if x.on_disk), key=lambda x: x.last_used)
            total = sum(x.nbytes for x in on)
            victims = []
            for x in on:
                if total <= self.disk_cap:
                    break
                victims.append(x)
                total -= x.nbytes
                self.entries.pop(x.key, None)
                x.blob = None
                self.stats["evicted"] += 1
        for x in victims:
            self._remove_files(x)

    def _remove_files(self, e):
        for p in self._paths(e.key):
            for q in (p, p + ".tmp"):
                if os.path.exists(q):
                    os.remove(q)

    # ---- writer thread ----
    def _write_loop(self):
        while True:
            op, e = self._q.get()
            try:
                if op == "delete":
                    self._remove_files(e)
                elif op == "hidden":
                    kv, meta, lg = self._paths(e.key)
                    if e.hidden is not None and os.path.exists(meta):
                        e.hidden.numpy().tofile(lg + ".tmp")
                        os.replace(lg + ".tmp", lg)
                        self._write_meta(e, True)
                        e.has_hidden = True
                elif op == "write":
                    with self.lock:
                        blob, alive = e.blob, e.key in self.entries
                    if not alive or blob is None:
                        continue
                    kv, meta, lg = self._paths(e.key)
                    with open(kv + ".tmp", "wb") as f:
                        f.write(memoryview(blob.numpy()).cast("B"))
                    os.replace(kv + ".tmp", kv)
                    if e.hidden is not None:
                        e.hidden.numpy().tofile(lg + ".tmp")
                        os.replace(lg + ".tmp", lg)
                    self._write_meta(e, e.hidden is not None)
                    with self.lock:
                        if e.key not in self.entries:                 # superseded while writing
                            self._remove_files(e)
                            continue
                        e.on_disk, e.has_hidden = True, e.hidden is not None
                        self.stats["written"] += 1
                        self._trim_ram()
                    self._trim_disk()
            except Exception as ex:  # noqa: BLE001 - the cache is an optimization: never take the server down
                print(f"[prefix-cache] writer: {type(ex).__name__}: {ex}", flush=True)
            finally:
                self._q.task_done()

    def _write_meta(self, e, has_hidden):
        kv, meta, lg = self._paths(e.key)
        m = {"key": e.key, "fingerprint": self.fp, "layers": self.layers, "rec": self.rec, "n": e.n,
             "tokens": e.tokens.tolist(), "has_hidden": has_hidden, "created": time.time(), "format": FORMAT}
        with open(meta + ".tmp", "w") as f:
            json.dump(m, f)
        os.replace(meta + ".tmp", meta)

    def flush(self):
        """Wait until every queued write / delete is on disk."""
        self._q.join()

    def drop_ram(self):
        """Forget the RAM tier (tests: force restores from disk)."""
        self.flush()
        with self.lock:
            for e in self.entries.values():
                if e.on_disk:
                    e.blob = None
                    if e.has_hidden:
                        e.hidden = None
