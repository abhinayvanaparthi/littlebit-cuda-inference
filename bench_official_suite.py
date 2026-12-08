"""
bench_official_suite.py - official EleutherAI lm-evaluation-harness tasks, three Qwen3-8B builds head-to-head on this
laptop (RTX 3050 Ti 4 GB), identical prompts / few-shot samples / tokenization / truncation / greedy decoding:

  fp16    the untouched Qwen/Qwen3-8B (HF cache), run exactly in fp16 without 16 GB of VRAM:
            * loglikelihood: layer-streamed stock HF Qwen3DecoderLayers (one layer on the GPU at a time). Requests
              that share a prefix (MMLU's 5-shot block, ARC's options) are packed as a tree: one copy of the prefix,
              each branch attends to the prefix and itself (boolean 4-D mask, branch positions continue after it).
            * generate_until: draft-and-verify. Stage 4 drafts, one streaming pass verifies every pending answer; the
              first token where FP16's argmax differs is replaced by FP16's token, Stage 4 redrafts from there. The
              result is FP16's own greedy output token for token. Stage 4's answers from its own run are reused as
              the first drafts (logs/official_suite_drafts.json).
  q4km    the official Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf in llama.cpp (llama-cpp-python CUDA wheel), GPU offload
          (-ngl) auto-tuned for the 4 GB card, KV prefix reuse, its own Q6_K output head.
  stage4  our engine (./qwen3-8b-nf4-hadamard): tensor-core prefill + Q8 KV cache with prefix reuse for
          loglikelihood, CUDA-graph decode for generate_until. The runtime is used unmodified.

Scoring is identical for all three: inputs are tokenized once with the HF Qwen3 tokenizer (the GGUF vocabulary is
the same; token ids are fed to llama.cpp directly), contexts are left-truncated to --max-length (2048) like HFLM,
loglikelihoods use the exact full-vocabulary log-softmax (fp16 / Stage 4: the original FP16 lm_head with fp32
accumulation, streamed to the GPU in vocab chunks; q4km: llama.cpp's logits). Generation is greedy (temperature 0).

Tasks (lm-eval 0.4.13 task configs, unmodified unless noted):
  wikitext       WikiText-2 test, loglikelihood_rolling, 2048-token windows -> word / byte perplexity, bits per byte
                 (Stage 4's calibration set includes wikitext-train: its PPL is not a fidelity measure)
  arc_challenge  25-shot, all 1,172 test questions -> acc, acc_norm
  mmlu           5-shot; --quick 10 per subject (570), --full all 14,042 -> acc
  humaneval      humaneval_instruct, 164 problems, chat template (enable_thinking=False) -> pass@1 by running the
                 official unit tests. HF `code_eval` refuses to run on Windows, so each program + tests runs in an
                 isolated `python -I` subprocess with the official 3 s timeout. "```" is added to the stop strings:
                 output-identical (the task's own filter cuts every answer at the first ```), it only skips the
                 prose after the code block.
  gsm8k          5-shot, chat template (enable_thinking=False, few-shot as multi-turn); --quick first 250,
                 --full all 1,319 -> exact match (strict "#### N" and flexible last-number)
Modes: --smoke (5 items per task / per MMLU subject), --quick (default), --full.
Telemetry (stage4, q4km): model size on disk, peak VRAM (nvidia-smi, whole GPU) and process RAM (peak working set)
over the whole run, prefill tok/s of a 2048-token prompt, greedy decode tok/s of 128 tokens after it.

Results: logs/official_suite_<model>.json, written after every task (re-running skips finished tasks; ARC, WikiText
and HumanEval are shared between --quick and --full). Each model runs in its own child process (clean GPU, per-model
RAM peak). A side-by-side Markdown table is printed at the end (and by --table).
Run:  .\\run_with_msvc.bat bench_official_suite.py --smoke
      .\\run_with_msvc.bat bench_official_suite.py --quick [--models stage4 q4km fp16] [--tasks mmlu gsm8k]
      .\\run_with_msvc.bat bench_official_suite.py --table [--quick|--full]
"""
import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import psutil
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = "Qwen/Qwen3-8B"
NF4_CKPT = "./qwen3-8b-nf4-hadamard"
GGUF = "./models_gguf/Qwen3-8B-Q4_K_M.gguf"
DEV = "cuda:0"
MODELS = ("fp16", "q4km", "stage4")
LABELS = {"fp16": "Original FP16", "q4km": "Official Q4_K_M", "stage4": "Our Stage 4"}
IM_END, ENDOFTEXT = 151645, 151643
EOS_IDS = (IM_END, ENDOFTEXT)
SPILL_MIB = 3930                    # WDDM starts paging dedicated VRAM to system memory past this (PROJECT_HANDOFF)
HUMANEVAL_UNTIL = ["\nclass", "\ndef", "\n#", "\nif", "\nprint", "```"]

TASKS = {   # key: (lm-eval task, num_fewshot, chat template, gen_kwargs override)
    "wikitext": ("wikitext", None, False, None),
    "arc_challenge": ("arc_challenge", 25, False, None),
    "mmlu": ("mmlu", 5, False, None),
    "humaneval": ("humaneval_instruct", 0, True, {"until": HUMANEVAL_UNTIL}),
    "gsm8k": ("gsm8k", 5, True, None),
}
LIMITS = {"smoke": {k: 5 for k in TASKS}, "quick": {"mmlu": 10, "gsm8k": 250}, "full": {}}


def log(*a):
    print(*a, flush=True)


def lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f, self.out = open(path, "a", encoding="utf-8"), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()

    def isatty(self):
        return False


class Progress:
    def __init__(self, what, total, every=60.0):
        self.what, self.total, self.every = what, total, every
        self.t0 = self.last = time.perf_counter()

    def __call__(self, done, extra=""):
        now = time.perf_counter()
        if now - self.last < self.every and done < self.total:
            return
        self.last = now
        el = now - self.t0
        eta = el / max(done, 1) * (self.total - done)
        log(f"    [{self.what}] {done}/{self.total} ({el / 60:.1f} min, ETA {eta / 60:.1f} min){extra}")


# ============================================================================================ telemetry
class VramPoller:
    """Whole-GPU memory.used peak from one long-running `nvidia-smi -lms` process."""

    def __init__(self, interval_ms=1000):
        self.peak, self.last, self.proc = 0, 0, None
        self.interval_ms = interval_ms

    def start(self):
        try:
            self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                          f"-lms={self.interval_ms}"], stdout=subprocess.PIPE, text=True,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            return self
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.last = int(line.strip())
                self.peak = max(self.peak, self.last)
            except ValueError:
                pass

    def reset(self):
        self.run_peak = max(getattr(self, "run_peak", 0), self.peak)
        self.peak = self.last
        return self

    def overall(self):
        return max(getattr(self, "run_peak", 0), self.peak)

    def stop(self):
        if self.proc:
            self.proc.terminate()
            self.proc = None


def trim_cuda_cache(slack_mib=96):
    """Stage 4 runs ~50 MiB below the WDDM spill point: prefills of different lengths fragment the caching
    allocator's pool (what WDDM counts), and once WDDM pages VRAM out to system RAM it stays slow. Give unused
    cached blocks back whenever they exceed slack_mib."""
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > slack_mib << 20:
        torch.cuda.empty_cache()


def gpu_shared_mib():
    """This process's Windows 'GPU Process Memory / Shared Usage' (MiB): > ~250 MiB means VRAM was paged out."""
    if os.name != "nt":
        return None
    ps = (r"(Get-Counter -Counter '\GPU Process Memory(pid_%d_*)\Shared Usage' -ErrorAction SilentlyContinue)"
          ".CounterSamples | ForEach-Object { [int64]$_.CookedValue }") % os.getpid()
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=60).stdout.split()
        return round(max(int(x) for x in out) / 2 ** 20) if out else None
    except Exception:  # noqa: BLE001
        return None


def ram_peak_mib():
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 20)


def smi_used():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception:  # noqa: BLE001
        return None


# ============================================================================================ exact lm_head
class ExactHead:
    """Full-vocabulary log-softmax of fp16 final-norm hidden rows through an fp16 lm_head [V, D] kept in CPU RAM.
    The head is streamed to the GPU in vocab chunks and evaluated in fp32 (no TF32): target log-prob + argmax.
    Rows are queued and evaluated in batches (one 1.2 GB head sweep per flush). Products are fp16 x fp16 (exact in
    fp32) with fp32 accumulation (torch.mm out_dtype=float32; no TF32), ~70 MB of extra VRAM."""

    def __init__(self, w16_cpu, chunk=4096, max_rows=2048):
        self.w, self.chunk, self.max_rows = w16_cpu, chunk, max_rows
        self.h, self.t, self.out = [], [], []          # pending GPU rows / targets; out: (logprob, argmax) per row
        self.n_pending = 0
        self.secs, self.sweeps = 0.0, 0

    def add(self, h, targets):
        """h [n, D] fp16 cuda, targets: n ints (-1 = none). Returns the index of the first result row."""
        first = len(self.out) + self.n_pending
        self.h.append(h.clone())                          # a slice would pin the whole [T, D] hidden state
        self.t += list(targets)
        self.n_pending += h.shape[0]
        if self.n_pending >= self.max_rows:
            self.flush()
        return first

    @torch.no_grad()
    def flush(self):
        if not self.n_pending:
            return
        t0 = time.perf_counter()
        H = torch.cat(self.h).half()
        self.h = []
        tg = torch.tensor(self.t, device=H.device)
        n = H.shape[0]
        m = torch.full((n,), -math.inf, device=H.device)
        s = torch.zeros(n, device=H.device)
        tl = torch.zeros(n, device=H.device)
        best = torch.full((n,), -math.inf, device=H.device)
        arg = torch.zeros(n, dtype=torch.long, device=H.device)
        rows = torch.arange(n, device=H.device)
        for v0 in range(0, self.w.shape[0], self.chunk):
            W = self.w[v0:v0 + self.chunk].to(H.device)
            L = torch.mm(H, W.T, out_dtype=torch.float32)       # fp16 products, fp32 accumulation and output
            del W
            cmax, carg = L.max(1)
            up = cmax > best
            best = torch.where(up, cmax, best)
            arg = torch.where(up, carg + v0, arg)
            inside = (tg >= v0) & (tg < v0 + L.shape[1])
            if inside.any():
                tl[inside] = L[rows[inside], tg[inside] - v0]
            nm = torch.maximum(m, cmax)
            s = s * torch.exp(m - nm) + L.sub_(nm[:, None]).exp_().sum(1)
            m = nm
            del L
        lp = (tl - (m + torch.log(s))).tolist()
        am = arg.tolist()
        self.out += [(lp[i] if self.t[i] >= 0 else 0.0, am[i]) for i in range(n)]
        self.h, self.t, self.n_pending = [], [], 0
        del H
        torch.cuda.empty_cache()                          # Stage 4 runs ~50 MiB below the WDDM spill point
        self.secs += time.perf_counter() - t0
        self.sweeps += 1

    def take(self):
        self.flush()
        out, self.out = self.out, []
        return out


def finish_items(items, starts, rows):
    """items: (tokens, first, targets); starts[i]: first result row of item i -> per item (logprobs, argmaxes)."""
    res = []
    for (tokens, first, targets), r0 in zip(items, starts):
        n = len(tokens) - first
        sl = rows[r0:r0 + n]
        res.append(([x[0] for x in sl], [x[1] for x in sl]))
    return res


# ============================================================================================ stop rules
class StopRule:
    """HFLM semantics: stop at an EOS token, max_gen_toks, or once the decoded continuation contains an `until`
    string; the returned text is cut at the first EOS / until string (decoded with skip_special_tokens=True)."""

    def __init__(self, tok, until, max_new):
        self.tok, self.until, self.max_new = tok, [u for u in until if u], max_new

    def done(self, gen):
        if not gen:
            return False
        if gen[-1] in EOS_IDS or len(gen) >= self.max_new:
            return True
        tail = self.tok.decode(gen[-24:], skip_special_tokens=False)
        return any(u in tail for u in self.until)

    def trim(self, gen):
        gen = gen[:self.max_new]
        for i, t in enumerate(gen):
            if t in EOS_IDS:
                return gen[:i + 1]
        return gen

    def text(self, gen):
        gen = self.trim(gen)
        s = self.tok.decode([t for t in gen if t not in EOS_IDS], skip_special_tokens=True)
        for u in self.until:
            s = s.split(u)[0]
        return s


def gen_key(prompt, until, max_new):
    h = hashlib.sha1(json.dumps([prompt, sorted(until), max_new]).encode()).hexdigest()
    return h


# ============================================================================================ Stage 4
class Stage4Engine:
    name = "stage4"

    def __init__(self, ckpt=NF4_CKPT, cache_len=2560, reuse=True):
        self.ckpt, self.cache_len, self.reuse = ckpt, cache_len, reuse
        self.model = self.dec = self.head = None
        self.cached = []
        self.stats = {"prefill_tokens": 0, "reused_tokens": 0, "decode_tokens": 0, "decode_s": 0.0, "head_s": 0.0}
        self.gen_log = {}

    def load(self):
        if self.dec is not None:
            return
        from run_qwen3_nf4 import NF4Decoder, load_nf4_model
        t0 = time.perf_counter()
        self.model, _ = load_nf4_model(self.ckpt, verbose=False)
        self.dec = NF4Decoder(self.model, self.cache_len, mode="graph", kv_dtype="q8")
        self.head = ExactHead(self.model.lm_head.weight.data)
        self.cached = []
        with torch.no_grad():                                   # warm the prefill / decode kernels
            lg = self.dec.prefill(torch.arange(100, 140).view(1, -1))
            for _ in range(4):
                lg = self.dec.step(int(lg.argmax()))
        torch.cuda.synchronize()
        self.load_s = time.perf_counter() - t0

    def unload(self):
        if self.dec is not None:
            self.dec.free()
        self.dec = self.model = self.head = None
        self.cached = []
        gc.collect()
        torch.cuda.empty_cache()

    def _start(self, tokens, need_from):
        s = lcp_len(self.cached, tokens) if self.reuse else 0
        s = min(s, need_from, len(tokens) - 1)
        self.stats["prefill_tokens"] += len(tokens) - s
        self.stats["reused_tokens"] += s
        return s

    @torch.no_grad()
    def score(self, items):
        self.load()
        order = sorted(range(len(items)), key=lambda i: items[i][0])
        starts = [0] * len(items)
        prog = Progress("stage4 loglikelihood", len(items))
        head_before = -self.head.secs
        prev = last_hs = last_s = None
        for k, i in enumerate(order):
            tokens, first, targets = items[i]
            if prev is not None and items[prev][0] == tokens and items[prev][1] == first:
                hs, s = last_hs, last_s                          # same forward (e.g. MMLU's A/B/C/D)
            else:
                s = self._start(tokens, first)
                ids = torch.tensor([tokens])
                hs = self.dec._prefill_static(ids, all_positions=True, start=s)[0]
                self.cached = list(tokens)
                trim_cuda_cache()
                last_hs, last_s = hs, s
            prev = i
            tg = list(targets) + [-1] * (len(tokens) - first - len(targets))
            starts[i] = self.head.add(hs[first - s:], tg)
            prog(k + 1)
        rows = self.head.take()
        self.stats["head_s"] += self.head.secs + head_before        # head time of this call (incl. auto-flushes)
        return finish_items(items, starts, rows)

    @torch.no_grad()
    def generate(self, prompt, prefix, rule, window=None):
        """Greedy continuation of prompt + prefix; stops by `rule` on prefix + new tokens (or after `window` new)."""
        self.load()
        seq = list(prompt) + list(prefix)
        s = self._start(seq, len(seq) - 1)
        lg = self.dec.prefill(torch.tensor([seq]), start=s) if s else self.dec.prefill(torch.tensor([seq]))
        self.cached = list(seq)
        trim_cuda_cache()
        out = list(prefix)
        t0 = time.perf_counter()
        n0 = len(out)
        while True:
            t = int(lg.argmax())
            out.append(t)
            if rule.done(out) or (window is not None and len(out) - n0 >= window):
                break
            lg = self.dec.step(t)
            self.cached.append(t)
        torch.cuda.synchronize()
        self.stats["decode_s"] += time.perf_counter() - t0
        self.stats["decode_tokens"] += len(out) - n0
        return out[len(prefix):]

    def generate_batch(self, reqs):
        order = sorted(range(len(reqs)), key=lambda i: reqs[i][0])
        res = [None] * len(reqs)
        prog = Progress("stage4 generate", len(reqs))
        for k, i in enumerate(order):
            prompt, rule = reqs[i]
            res[i] = self.generate(prompt, [], rule)
            self.gen_log[gen_key(prompt, rule.until, rule.max_new)] = res[i]
            prog(k + 1, f", {self.stats['decode_tokens'] / max(self.stats['decode_s'], 1e-9):.1f} tok/s")
        return res

    @torch.no_grad()
    def telemetry(self, poller, prompt_len=2048, n_decode=128):
        self.load()
        ids = torch.randint(1000, 100000, (1, prompt_len), generator=torch.Generator().manual_seed(0))
        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lg = self.dec.prefill(ids)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for _ in range(n_decode):
            lg = self.dec.step(int(lg.argmax()))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        poller.reset()
        time.sleep(1.2)
        lg = self.dec.prefill(ids)
        for _ in range(16):
            lg = self.dec.step(int(lg.argmax()))
        torch.cuda.synchronize()
        time.sleep(1.2)
        self.cached = []
        size = sum(os.path.getsize(os.path.join(self.ckpt, f)) for f in os.listdir(self.ckpt)
                   if f.endswith(".safetensors"))
        return {"model_size_gb": round(size / 1e9, 2), "prefill_tok_s_2048": round(prompt_len / sorted(times)[1], 1),
                "decode_tok_s_2048": round(n_decode / dt, 2), "vram_peak_2048_mib": poller.peak,
                "config": f"Q8 KV cache {self.cache_len}, CUDA graph, TC prefill, two-stage CPU lm_head"}


# ============================================================================================ llama.cpp (Q4_K_M)
class GGUFEngine:
    name = "q4km"

    def __init__(self, path, ngl, n_ctx=2560, n_batch=512, reuse=True):
        import llama_cpp
        from llama_cpp import Llama
        self.L, self.path, self.ngl, self.n_ctx, self.n_batch, self.reuse = llama_cpp, path, ngl, n_ctx, n_batch, reuse
        t0 = time.perf_counter()
        self.llm = Llama(path, n_gpu_layers=ngl, n_ctx=n_ctx, n_batch=n_batch, n_ubatch=n_batch, flash_attn=True,
                         logits_all=False, verbose=False)
        self.load_s = time.perf_counter() - t0
        self.ctx = self.llm._ctx.ctx
        self.mem = llama_cpp.llama_get_memory(self.ctx)
        self.nv = self.llm.n_vocab()
        self.batch = llama_cpp.llama_batch_init(n_batch, 0, 1)
        self.cached = []
        self.stats = {"prefill_tokens": 0, "reused_tokens": 0, "decode_tokens": 0, "decode_s": 0.0}

    def close(self):
        if self.llm is not None:
            self.L.llama_batch_free(self.batch)
            self.llm.close()
            self.llm = None
            gc.collect()

    def _eval(self, tokens, p0, want_from, targets=None):
        """Decodes tokens at positions p0.. (KV of 0..p0-1 must be valid). For every absolute position >= want_from
        returns (log-prob of targets[k] or 0.0, argmax); logits are reduced per n_batch chunk (never [T, V] at once)."""
        import numpy as np
        lps, ams = [], []
        b = self.batch
        for c in range(0, len(tokens), self.n_batch):
            chunk = tokens[c:c + self.n_batch]
            n_out = 0
            b.n_tokens = len(chunk)
            for j, t in enumerate(chunk):
                p = p0 + c + j
                b.token[j], b.pos[j], b.n_seq_id[j] = t, p, 1
                b.seq_id[j][0] = 0
                b.logits[j] = p >= want_from
                n_out += p >= want_from
            rc = self.L.llama_decode(self.ctx, b)
            if rc != 0:
                raise RuntimeError(f"llama_decode returned {rc}")
            if not n_out:
                continue
            x = torch.from_numpy(np.ctypeslib.as_array(self.L.llama_get_logits(self.ctx), shape=(n_out, self.nv)))
            ams += x.argmax(1).tolist()
            if targets is not None:
                k0 = len(lps)
                tg = targets[k0:k0 + n_out]
                lse = torch.logsumexp(x[:len(tg)].double(), 1)
                lps += (x[torch.arange(len(tg)), torch.tensor(tg, dtype=torch.long)].double() - lse).tolist()
                lps += [0.0] * (n_out - len(tg))
        return lps, ams

    def _prefill(self, tokens, need_from, targets=None):
        s = lcp_len(self.cached, tokens) if self.reuse else 0
        s = min(s, need_from, len(tokens) - 1)
        self.L.llama_memory_seq_rm(self.mem, 0, s, -1)
        self.stats["prefill_tokens"] += len(tokens) - s
        self.stats["reused_tokens"] += s
        out = self._eval(tokens[s:], s, need_from, targets)
        self.cached = list(tokens)
        return out

    def score(self, items):
        order = sorted(range(len(items)), key=lambda i: items[i][0])
        res = [None] * len(items)
        prog = Progress("q4km loglikelihood", len(items))
        prev = None
        for k, i in enumerate(order):
            tokens, first, targets = items[i]
            if prev is not None and items[prev][0] == tokens and items[prev][1] == first and len(targets) == 1 \
                    and len(items[prev][2]) == 1:
                # same forward, single-token continuation (MMLU's A/B/C/D): re-read the last logits row
                x = torch.from_numpy(__import__("numpy").ctypeslib.as_array(
                    self.L.llama_get_logits_ith(self.ctx, -1), shape=(self.nv,)))
                lp = [float(x[targets[0]].double() - torch.logsumexp(x.double(), 0))]
                res[i] = (lp, [int(x.argmax())])
            else:
                res[i] = self._prefill(tokens, first, list(targets))
            prev = i
            prog(k + 1)
        return res

    def generate(self, prompt, rule):
        _, am = self._prefill(list(prompt), len(prompt) - 1)
        out = []
        t0 = time.perf_counter()
        nxt = am[-1]
        while True:
            out.append(nxt)
            if rule.done(out):
                break
            pos = len(self.cached)
            nxt = self._eval([nxt], pos, pos)[1][0]
            self.cached.append(out[-1])
        self.stats["decode_s"] += time.perf_counter() - t0
        self.stats["decode_tokens"] += len(out)
        return out

    def generate_batch(self, reqs):
        order = sorted(range(len(reqs)), key=lambda i: reqs[i][0])
        res = [None] * len(reqs)
        prog = Progress("q4km generate", len(reqs))
        for k, i in enumerate(order):
            res[i] = self.generate(*reqs[i])
            prog(k + 1, f", {self.stats['decode_tokens'] / max(self.stats['decode_s'], 1e-9):.1f} tok/s")
        return res

    def bench(self, prompt_len=2048, n_decode=128, reps=3):
        """(median prefill s of a prompt_len prompt, decode s of n_decode greedy tokens after it)."""
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(1000, 100000, (prompt_len,), generator=g).tolist()
        times = []
        for _ in range(reps):
            self.L.llama_memory_seq_rm(self.mem, 0, 0, -1)
            t0 = time.perf_counter()
            _, am = self._eval(ids, 0, prompt_len - 1)
            times.append(time.perf_counter() - t0)
        nxt = am[-1]
        t0 = time.perf_counter()
        for p in range(prompt_len, prompt_len + n_decode):
            nxt = self._eval([nxt], p, p)[1][0]
        dt = time.perf_counter() - t0
        self.cached = []
        self.L.llama_memory_seq_rm(self.mem, 0, 0, -1)
        return sorted(times)[len(times) // 2], dt

    def telemetry(self, poller, prompt_len=2048, n_decode=128):
        pf, dt = self.bench(prompt_len, n_decode)
        poller.reset()
        time.sleep(1.2)
        self.bench(prompt_len, 16, reps=1)
        time.sleep(1.2)
        return {"model_size_gb": round(os.path.getsize(self.path) / 1e9, 2),
                "prefill_tok_s_2048": round(prompt_len / pf, 1), "decode_tok_s_2048": round(n_decode / dt, 2),
                "vram_peak_2048_mib": poller.peak,
                "config": f"llama.cpp CUDA, -ngl {self.ngl}/37, n_ctx {self.n_ctx}, n_batch {self.n_batch}, flash-attn"}


def autotune_ngl(path, n_ctx, n_batch, cache_file, retune=False):
    """Fastest -ngl (2048-token prefill + 64 greedy tokens) whose whole-GPU nvidia-smi peak stays below the WDDM
    spill point while also running the heaviest scoring workload (a 2048-token window with logits for every
    position: n_batch output rows per decode call). Too many layers do not crash: the driver silently pages VRAM to
    system RAM and speed collapses (all 37 layers: 112 tok/s prefill, 4.2 tok/s decode), so speed is the criterion
    and the VRAM cap the hard guard. The 4.68 GiB of Q4_K_M weights cannot all fit, so the search starts at 31.
    Cached in cache_file (--retune-ngl to redo)."""
    key = f"v2|{os.path.getsize(path)}|{n_ctx}|{n_batch}"
    if os.path.exists(cache_file) and not retune:
        c = json.load(open(cache_file, encoding="utf-8"))
        if c.get("key") == key:
            log(f"[q4km] -ngl {c['best']} (cached auto-tune, {cache_file}; --retune-ngl to redo)")
            return c["best"], c
    trials = []
    poller = VramPoller(250).start()
    best = None
    for ngl in (31, 30, 29, 28, 27, 26, 25, 24, 22, 20):
        base = smi_used() or 0
        poller.reset()
        try:
            eng = GGUFEngine(path, ngl, n_ctx, n_batch)
            pf, dt = eng.bench(2048, 64, reps=1)
            pf, dt = eng.bench(2048, 64, reps=1)
            ids = torch.randint(1000, 100000, (2048,), generator=torch.Generator().manual_seed(1)).tolist()
            eng.L.llama_memory_seq_rm(eng.mem, 0, 0, -1)
            eng._eval(ids, 0, 1)                                # wikitext-style window: logits at every position
            eng.close()
        except Exception as e:  # noqa: BLE001
            log(f"[q4km tune] -ngl {ngl}: failed ({e})")
            trials.append({"ngl": ngl, "error": str(e)})
            continue
        time.sleep(0.6)
        peak = poller.peak
        tr = {"ngl": ngl, "prefill_tok_s": round(2048 / pf, 1), "decode_tok_s": round(64 / dt, 2),
              "total_s": round(pf + dt, 2), "vram_peak_mib": peak, "vram_before_mib": base, "fits": peak < SPILL_MIB}
        trials.append(tr)
        log(f"[q4km tune] -ngl {ngl:2d}: prefill {tr['prefill_tok_s']:6.1f} tok/s, decode {tr['decode_tok_s']:5.2f} "
            f"tok/s, VRAM peak {peak} MiB{'' if tr['fits'] else ' (over the spill point)'}")
        if tr["fits"]:
            if best is None or tr["total_s"] < best["total_s"]:
                best = tr
            elif tr["total_s"] > 1.15 * best["total_s"]:
                break                                           # past the optimum: fewer layers only get slower
    poller.stop()
    if best is None:
        raise RuntimeError("no -ngl setting fits below the VRAM spill point")
    c = {"key": key, "best": best["ngl"], "trials": trials}
    json.dump(c, open(cache_file, "w", encoding="utf-8"), indent=1)
    log(f"[q4km] auto-tuned -ngl {best['ngl']} -> {cache_file}")
    return best["ngl"], c


# ============================================================================================ FP16 reference
class FP16Engine:
    """Untouched Qwen3-8B, fp16, layer-streamed (stock HF Qwen3DecoderLayer, sdpa), tree-packed shared prefixes."""
    name = "fp16"

    def __init__(self, pass_tokens=128_000, pack_tokens=3072, min_share=64, window=48, max_rounds=200,
                 drafts=None, stage4_ckpt=NF4_CKPT, dtype=torch.float16):
        from transformers import AutoConfig
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding

        from bench_fp16_vs_nf4 import FP16Source
        self.cfg = AutoConfig.from_pretrained(REPO, local_files_only=True)
        self.cfg._attn_implementation = "sdpa"
        self.src = FP16Source(REPO)
        self.dtype = dtype                                       # bf16 = the release dtype (diagnostic)
        self.emb = self.src.get("model.embed_tokens.weight").to(dtype)
        self.head = ExactHead(self.src.get("lm_head.weight").to(torch.float16))
        self.rope = Qwen3RotaryEmbedding(config=self.cfg).to(DEV)
        self.norm = Qwen3RMSNorm(self.cfg.hidden_size, eps=self.cfg.rms_norm_eps).to(DEV, dtype)
        self.norm.weight.data.copy_(self.src.get("model.norm.weight"))
        self.pass_tokens, self.pack_tokens, self.min_share = pass_tokens, pack_tokens, min_share
        self.window, self.max_rounds, self.drafts = window, max_rounds, drafts or {}
        self.drafter = Stage4Engine(stage4_ckpt)
        self.stats = {"passes": 0, "pass_s": 0.0, "tokens": 0, "rounds": 0, "draft_tokens_reused": 0,
                      "stage4_draft_tokens": 0, "unconverged": 0}

    # ---- packing
    def _packs(self, seqs):
        """seqs: list of (tokens, first). Sorted, greedily grouped by a shared prefix of >= min_share tokens into
        packs of <= pack_tokens. Returns packs: (prefix_len, [seq index]); a pack's tokens are prefix + each
        member's tail."""
        order = sorted(range(len(seqs)), key=lambda i: seqs[i][0])
        packs, cur, P = [], [], 0
        for i in order:
            t = seqs[i][0]
            if cur:
                p2 = min(P, lcp_len(seqs[cur[0]][0], t))
                tot = p2 + sum(len(seqs[j][0]) - p2 for j in cur) + len(t) - p2
                if p2 >= self.min_share and tot <= self.pack_tokens:
                    cur.append(i)
                    P = p2
                    continue
                packs.append((P, cur))
            cur, P = [i], len(t)
        if cur:
            packs.append((P, cur))
        return packs

    @torch.no_grad()
    def _pack_inputs(self, P, members, seqs):
        """-> tokens, position ids [1, T], segment ids (None = plain causal; -1 = shared prefix, b = branch b),
        branch start offsets."""
        if len(members) == 1:
            t = seqs[members[0]][0]
            return t, torch.arange(len(t), device=DEV).view(1, -1), None, [0]
        toks, pos, seg, offs = list(seqs[members[0]][0][:P]), list(range(P)), [-1] * P, []
        for b, j in enumerate(members):
            tail = seqs[j][0][P:]
            offs.append(len(toks))
            toks += tail
            pos += range(P, P + len(tail))
            seg += [b] * len(tail)
        return toks, torch.tensor(pos, device=DEV).view(1, -1), torch.tensor(seg, device=DEV), offs

    @staticmethod
    def _mask(seg):
        """Tree mask (True = attend): causal in pack order, and a branch sees only the prefix and itself."""
        if seg is None:
            return None
        ar = torch.arange(seg.shape[0], device=seg.device)
        m = (ar[:, None] >= ar[None, :]) & ((seg[None, :] == -1) | (seg[None, :] == seg[:, None]))
        return m.view(1, 1, *m.shape)

    @torch.no_grad()
    def forward_rows(self, seqs, sink):
        """seqs: list of (tokens, first). After each streaming pass, sink(j, rows) receives the final-norm hidden
        rows [len - first, D] (fp16, cuda) of every sequence j of that pass; self.head is flushed after each pass."""
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
        packs = self._packs(seqs)
        passes, cur, n = [], [], 0
        for pk in packs:
            T = pk[0] + sum(len(seqs[j][0]) - pk[0] for j in pk[1])
            if cur and n + T > self.pass_tokens:
                passes.append(cur)
                cur, n = [], 0
            cur.append(pk)
            n += T
        if cur:
            passes.append(cur)
        tot_tok = sum(len(s[0]) for s in seqs)
        log(f"    [fp16] {len(seqs)} sequences ({tot_tok:,} tokens) -> {len(packs)} packs "
            f"({sum(pk[0] + sum(len(seqs[j][0]) - pk[0] for j in pk[1]) for pk in packs):,} tokens), "
            f"{len(passes)} streaming pass(es)")
        for pi, ps in enumerate(passes):
            t0 = time.perf_counter()
            # one preallocated [tokens, D] buffer for every pack of the pass; each layer's output is copied back
            # into its slice (per-pack tensors of varying sizes fragmented the allocator to ~32 KB per token)
            built = [self._pack_inputs(P, members, seqs) for P, members in ps]
            ntok = sum(len(b[0]) for b in built)
            buf = torch.empty(ntok, self.cfg.hidden_size, dtype=self.dtype, device=DEV)
            meta, a = [], 0
            for (toks, pos, seg, offs), (P, members) in zip(built, ps):
                n = len(toks)
                buf[a:a + n] = torch.nn.functional.embedding(torch.tensor(toks), self.emb).to(DEV)
                meta.append((a, n, pos, self.rope(buf[a:a + n].unsqueeze(0), pos), seg, offs, P, members))
                a += n
            del built
            for li in range(self.cfg.num_hidden_layers):
                with torch.device("meta"):
                    layer = Qwen3DecoderLayer(self.cfg, layer_idx=li)
                pre = f"model.layers.{li}."
                sd = {k[len(pre):]: self.src.get(k).to(DEV, self.dtype) for k in self.src.wmap if k.startswith(pre)}
                layer.load_state_dict(sd, strict=True, assign=True)
                layer = layer.eval()
                del sd
                for a, n, pos, pe, seg, _, _, _ in meta:
                    out = layer(buf[a:a + n].unsqueeze(0), attention_mask=self._mask(seg), position_embeddings=pe,
                                position_ids=pos, use_cache=False)
                    buf[a:a + n] = (out[0] if isinstance(out, tuple) else out)[0]
                    del out
                del layer
            for a, n, pos, pe, seg, offs, P, members in meta:
                hn = self.norm(buf[a:a + n])
                for b, j in enumerate(members):
                    tokens, first = seqs[j]
                    idx = [p if seg is None or p < P else offs[b] + p - P for p in range(first, len(tokens))]
                    sink(j, hn[torch.tensor(idx, device=DEV)])
                del hn
            del buf
            del meta
            self.head.flush()
            torch.cuda.empty_cache()
            dt = time.perf_counter() - t0
            self.stats["passes"] += 1
            self.stats["pass_s"] += dt
            self.stats["tokens"] += ntok
            log(f"    [fp16] pass {pi + 1}/{len(passes)}: {ntok:,} tokens in {dt:.0f}s ({ntok / dt:.0f} tok/s), "
                f"torch peak reserved {torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MiB")

    def score(self, items):
        """items: (tokens, first, targets) -> per item (logprobs, argmaxes). Identical token sequences share one
        forward (MMLU's four options); each item's rows go through the exact head with its own targets."""
        uniq, users = {}, []
        for i, (tokens, first, targets) in enumerate(items):
            key = tuple(tokens)
            if key not in uniq:
                uniq[key] = len(users)
                users.append([])
            users[uniq[key]].append(i)
        seqs = [(list(key), min(items[i][1] for i in users[u])) for key, u in uniq.items()]
        starts = [0] * len(items)

        def sink(u, rows):
            for i in users[u]:
                tokens, first, targets = items[i]
                tg = list(targets) + [-1] * (len(tokens) - first - len(targets))
                starts[i] = self.head.add(rows[first - seqs[u][1]:], tg)
        self.forward_rows(seqs, sink)
        return finish_items(items, starts, self.head.take())

    # ---- generation: draft and verify
    def generate_batch(self, reqs):
        st = []
        for prompt, rule in reqs:
            d = self.drafts.get(gen_key(prompt, rule.until, rule.max_new))
            st.append({"prompt": prompt, "rule": rule, "ver": [], "draft": None if d is None else list(d)})
            if d is not None:
                self.stats["draft_tokens_reused"] += len(d)
        pending = list(range(len(st)))
        log(f"    [fp16] draft-and-verify: {len(st)} prompts, {sum(s['draft'] is not None for s in st)} first drafts "
            f"reused from the Stage 4 run")
        rnd = 0
        while pending and rnd < self.max_rounds:
            rnd += 1
            t0 = time.perf_counter()
            need = [i for i in pending if st[i]["draft"] is None]
            if need:
                for i in sorted(need, key=lambda i: st[i]["prompt"]):
                    s = st[i]
                    new = self.drafter.generate(s["prompt"], s["ver"], s["rule"], window=self.window)
                    self.stats["stage4_draft_tokens"] += len(new)
                    s["draft"] = s["ver"] + new
                self.drafter.unload()
            t1 = time.perf_counter()
            items = []
            for i in pending:
                s = st[i]
                k0 = len(s["ver"])
                items.append((s["prompt"] + s["draft"], len(s["prompt"]) + k0 - 1, []))
            outs = self.score(items)
            nxt, fixed = [], 0
            for i, (_, am) in zip(pending, outs):
                s = st[i]
                d, k0 = s["draft"], len(s["ver"])
                j = next((k for k in range(len(d) - k0) if d[k0 + k] != am[k]), None)
                if j is None:
                    new = d + [am[len(d) - k0]]
                else:
                    fixed += 1
                    new = d[:k0 + j] + [am[j]]
                s["ver"], s["draft"] = s["rule"].trim(new), None
                if not s["rule"].done(s["ver"]):
                    nxt.append(i)
            log(f"    [fp16] round {rnd}: {len(pending)} answers verified ({t1 - t0:.0f}s drafting, "
                f"{time.perf_counter() - t1:.0f}s FP16), {fixed} corrected, {len(nxt)} continue")
            pending = nxt
        self.stats["rounds"] += rnd
        self.stats["unconverged"] += len(pending)
        return [s["ver"] for s in st]


# ============================================================================================ lm-eval wrapper
def make_lm(engine, tok, max_length):
    from lm_eval.api.model import TemplateLM
    from lm_eval.models.utils import handle_stop_sequences
    from lm_eval.utils import get_rolling_token_windows, make_disjoint_window

    class SuiteLM(TemplateLM):
        def __init__(self):
            super().__init__()
            self.engine, self.tokenizer, self.max_length = engine, tok, max_length
            self.truncated = 0

        @property
        def eot_token_id(self):
            return IM_END

        @property
        def prefix_token_id(self):
            return ENDOFTEXT

        @property
        def tokenizer_name(self):
            return REPO.replace("/", "__")

        def tok_encode(self, string, add_special_tokens=None, **kw):
            return tok.encode(string, add_special_tokens=False)

        def apply_chat_template(self, chat_history, add_generation_prompt=True):
            return tok.apply_chat_template(chat_history, tokenize=False, add_generation_prompt=add_generation_prompt,
                                           continue_final_message=not add_generation_prompt, enable_thinking=False)

        def _items(self, pairs):
            items = []
            for ctx, cont in pairs:
                full = (ctx + cont)[-(self.max_length + 1):]
                self.truncated += len(ctx) + len(cont) > self.max_length + 1
                inp = full[:-1]
                items.append((inp, len(inp) - len(cont), cont))
            return items

        def _loglikelihood_tokens(self, requests, disable_tqdm=False, **kw):
            items = self._items([(c, x) for _, c, x in requests])
            outs = self.engine.score(items)
            return [(sum(lp[:len(it[2])]), all(a == t for a, t in zip(am, it[2]))) for it, (lp, am) in zip(items, outs)]

        def loglikelihood_rolling(self, requests, disable_tqdm=False):
            pairs, owner = [], []
            for r, (string,) in enumerate(req.args for req in requests):
                for ctx, cont in map(make_disjoint_window, get_rolling_token_windows(
                        token_list=self.tok_encode(string), prefix_token=self.prefix_token_id,
                        max_seq_len=self.max_length, context_len=1)):
                    pairs.append((ctx, cont))
                    owner.append(r)
            items = self._items(pairs)
            log(f"    [wikitext] {len(requests)} documents -> {len(items)} windows of <= {self.max_length} tokens "
                f"({sum(len(c) for _, c in pairs):,} predicted tokens)")
            outs = self.engine.score(items)
            tot = [0.0] * len(requests)
            for r, it, (lp, _) in zip(owner, items, outs):
                tot[r] += sum(lp[:len(it[2])])
            return tot

        def generate_until(self, requests, disable_tqdm=False):
            reqs = []
            for req in requests:
                context, gk = req.args
                gk = dict(gk)
                until = handle_stop_sequences(gk.pop("until", None), eos="<|im_end|>")
                max_new = int(gk.pop("max_gen_toks", 256))
                assert not gk.get("do_sample", False) and not gk.get("temperature", 0), gk
                ids = self.tok_encode(context)
                if len(ids) > self.max_length - max_new:
                    self.truncated += 1
                    ids = ids[-(self.max_length - max_new):]
                reqs.append((ids, StopRule(tok, until, max_new)))
            outs = self.engine.generate_batch(reqs)
            return [rule.text(g) for (_, rule), g in zip(reqs, outs)]

    return SuiteLM()


# ============================================================================================ HumanEval on Windows
class WindowsCodeEval:
    """Drop-in for HF `code_eval` (which refuses Windows): program = candidate + "\\n" + test, run in an isolated
    `python -I` subprocess in a temp dir, passed iff it exits 0 within the official 3.0 s timeout."""

    def compute(self, references, predictions, k=(1,), num_workers=4, timeout=3.0):
        jobs = [(i, c, references[i]) for i, cands in enumerate(predictions) for c in cands]

        def run(job):
            i, cand, test = job
            with tempfile.TemporaryDirectory() as d:
                f = os.path.join(d, "prog.py")
                with open(f, "w", encoding="utf-8") as fh:
                    fh.write(cand + "\n" + test + "\n")
                try:
                    r = subprocess.run([sys.executable, "-I", f], cwd=d, capture_output=True, timeout=timeout,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    return i, r.returncode == 0
                except subprocess.TimeoutExpired:
                    return i, False
        with ThreadPoolExecutor(num_workers) as ex:
            res = list(ex.map(run, jobs))
        n = [len(c) for c in predictions]
        c = [0] * len(predictions)
        for i, ok in res:
            c[i] += ok

        def est(n_, c_, k_):
            if n_ - c_ < k_:
                return 1.0
            return 1.0 - math.prod(1.0 - k_ / x for x in range(n_ - c_ + 1, n_ + 1))
        return {f"pass@{kk}": sum(est(a, b, kk) for a, b in zip(n, c)) / len(n) for kk in k if all(x >= kk for x in n)}, res


def patch_code_eval():
    import evaluate
    real = evaluate.load

    def load(path, *a, **kw):
        if path == "code_eval" and os.name == "nt":
            return WindowsCodeEval()
        return real(path, *a, **kw)
    evaluate.load = load


# ============================================================================================ running tasks
def task_sig(key, limit, max_length):
    return f"{key}|limit={limit}|maxlen={max_length}"


def compact_samples(key, samples):
    out = {}
    for sub, rows in samples.items():
        keep = []
        for r in rows:
            e = {"doc_id": r["doc_id"]}
            for m, v in r.items():
                if m not in ("doc_id", "doc", "target") and isinstance(v, (int, float)) and not isinstance(v, bool):
                    e[m] = v
            if key in ("arc_challenge", "mmlu"):
                lls = [float(x[0]) for x in r["filtered_resps"]]
                e["pred"] = max(range(len(lls)), key=lambda i: lls[i])
            if key in ("gsm8k", "humaneval"):
                resp = r["resps"]
                while isinstance(resp, (list, tuple)):
                    resp = resp[0]
                filt = r["filtered_resps"]
                while isinstance(filt, (list, tuple)):
                    filt = filt[0]
                e["resp"], e["filtered"] = resp, filt
            keep.append(e)
        out[sub] = keep
    return out


def headline(key, metrics):
    m = metrics.get({"mmlu": "mmlu", "humaneval": "humaneval_instruct"}.get(key, key), {})
    pick = {"wikitext": [("word_perplexity,none", "word PPL"), ("byte_perplexity,none", "byte PPL"),
                         ("bits_per_byte,none", "bits/byte")],
            "arc_challenge": [("acc_norm,none", "acc_norm"), ("acc,none", "acc")],
            "mmlu": [("acc,none", "acc")],
            "humaneval": [("pass@1,create_test", "pass@1")],
            "gsm8k": [("exact_match,strict-match", "strict"), ("exact_match,flexible-extract", "flexible")]}[key]
    return {name: m.get(k) for k, name in pick}


def run_worker(args, model):
    out_path = os.path.join(ROOT, "logs", f"official_suite_{model}.json")
    sys.stdout = Tee(os.path.join(ROOT, "logs", f"official_suite_{model}.log"))
    log(f"\n===== {LABELS[model]} ({model}) | mode {args.mode} | {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    res = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    res.setdefault("model", model)
    res.setdefault("label", LABELS[model])
    res.setdefault("tasks", {})

    def save():
        res["ram_peak_mib"] = max(res.get("ram_peak_mib", 0), ram_peak_mib())
        res["vram_peak_mib"] = max(res.get("vram_peak_mib", 0), poller.overall())
        tmp = out_path + ".tmp"
        json.dump(res, open(tmp, "w", encoding="utf-8"), indent=1)
        os.replace(tmp, out_path)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REPO, local_files_only=True)
    poller = VramPoller(1000).start()
    drafts_path = os.path.join(ROOT, "logs", "official_suite_drafts.json")
    drafts = json.load(open(drafts_path, encoding="utf-8")) if os.path.exists(drafts_path) else {}

    if model == "stage4":
        engine = Stage4Engine(args.checkpoint_dir, args.cache_len, reuse=not args.no_prefix_reuse)
    elif model == "q4km":
        ngl = args.ngl if args.ngl is not None else autotune_ngl(
            args.gguf, args.n_ctx, args.n_batch, os.path.join(ROOT, "logs", "official_suite_q4km_ngl.json"),
            args.retune_ngl)[0]
        engine = GGUFEngine(args.gguf, ngl, args.n_ctx, args.n_batch, reuse=not args.no_prefix_reuse)
        log(f"[q4km] {args.gguf}: -ngl {ngl}, loaded in {engine.load_s:.1f}s")
    else:
        engine = FP16Engine(args.fp16_pass_tokens, args.fp16_pack_tokens, window=args.window, drafts=drafts,
                            stage4_ckpt=args.checkpoint_dir)

    if model != "fp16" and (args.telemetry_only or "telemetry" not in res or args.redo_telemetry):
        log("[telemetry] 2048-token prefill + 128-token greedy decode")
        res["telemetry"] = engine.telemetry(poller)
        res["telemetry"]["gpu_shared_mib"] = gpu_shared_mib()
        log(f"[telemetry] {json.dumps(res['telemetry'])}")
        save()
    if args.telemetry_only:
        poller.stop()
        return

    patch_code_eval()
    import lm_eval
    from lm_eval.tasks import TaskManager
    tm = TaskManager()
    lm = make_lm(engine, tok, args.max_length)
    for key in args.tasks:
        task, fewshot, chat, gk = TASKS[key]
        limit = LIMITS[args.mode].get(key)
        sig = task_sig(key, limit, args.max_length)
        if sig in res["tasks"] and not args.force:
            log(f"[{key}] done already ({sig}): {headline(key, res['tasks'][sig]['metrics'])}")
            continue
        log(f"[{key}] lm-eval task {task}, {fewshot or 0}-shot, limit {limit}, chat template {chat}")
        lm.truncated = 0
        poller.reset()
        st0 = dict(engine.stats)
        t0 = time.perf_counter()
        out = lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=fewshot, limit=limit,
                                      apply_chat_template=chat, fewshot_as_multiturn=chat, gen_kwargs=gk,
                                      confirm_run_unsafe_code=True, log_samples=True, bootstrap_iters=1000,
                                      task_manager=tm, verbosity="WARNING")
        dt = time.perf_counter() - t0
        metrics = {k: {m: v for m, v in d.items() if isinstance(v, (int, float, str)) and m != "alias"}
                   for k, d in out["results"].items()}
        n = sum(int(v.get("effective", v.get("original", 0))) if isinstance(v, dict) else int(v)
                for k, v in out.get("n-samples", {}).items())
        stats = {k: (round(v - st0.get(k, 0), 2) if isinstance(v, float) else v - st0.get(k, 0))
                 for k, v in engine.stats.items()}
        res["tasks"][sig] = {"task": task, "key": key, "limit": limit, "num_fewshot": fewshot, "chat_template": chat,
                             "n": n, "seconds": round(dt, 1), "metrics": metrics, "truncated_inputs": lm.truncated,
                             "engine_stats": stats, "vram_peak_mib": poller.peak, "gpu_shared_mib": gpu_shared_mib(),
                             "samples": compact_samples(key, out.get("samples", {}))}
        r = res["tasks"][sig]
        log(f"[{key}] {headline(key, metrics)} | n {n} | {dt / 60:.1f} min | {lm.truncated} inputs left-truncated | "
            f"GPU peak {r['vram_peak_mib']} MiB, shared {r['gpu_shared_mib']} MiB | {json.dumps(stats)}")
        # baseline shared usage: Stage 4 ~80 MiB of pinned buffers; llama.cpp adds its pinned host logits buffer
        # (n_batch x 151,936 x 4 B = 311 MB at n_batch 512), which is not paged-out VRAM
        spill_shared = {"stage4": 400, "q4km": 400 + args.n_batch * 151936 * 4 // 2 ** 20}.get(model, 1 << 30)
        if r["gpu_shared_mib"] and r["gpu_shared_mib"] > spill_shared:
            log(f"[{key}] WARNING: {r['gpu_shared_mib']} MiB of this process's GPU memory is in shared system memory "
                f"(WDDM spill): timings of this task are not representative")
        if model == "stage4" and getattr(engine, "gen_log", None):
            drafts.update(engine.gen_log)
            json.dump(drafts, open(drafts_path, "w", encoding="utf-8"))
        save()
    save()
    poller.stop()
    log(f"[done] {out_path} | process peak RAM {res['ram_peak_mib']} MiB, GPU peak {res['vram_peak_mib']} MiB")


# ============================================================================================ table
def fmt(v, kind):
    if v is None:
        return "—"
    if kind == "pct":
        return f"{100 * v:.2f}"
    if kind == "ppl":
        return f"{v:.3f}"
    return str(v)


def table(args):
    data = {}
    for m in MODELS:
        p = os.path.join(ROOT, "logs", f"official_suite_{m}.json")
        if os.path.exists(p):
            data[m] = json.load(open(p, encoding="utf-8"))
    cols = [m for m in ("fp16", "q4km", "stage4") if m in data]
    if not cols:
        log("(no results yet)")
        return
    lines = [f"| {args.mode} | " + " | ".join(LABELS[m] for m in cols) + " |", "|---|" + "---|" * len(cols)]

    def get(m, key):
        sig = task_sig(key, LIMITS[args.mode].get(key), args.max_length)
        r = data[m]["tasks"].get(sig)
        return None if r is None else (headline(key, r["metrics"]), r)
    rows = [("WikiText-2 word PPL ↓", "wikitext", "word PPL", "ppl"),
            ("WikiText-2 bits/byte ↓", "wikitext", "bits/byte", "ppl"),
            ("ARC-Challenge acc_norm, 25-shot (%)", "arc_challenge", "acc_norm", "pct"),
            ("ARC-Challenge acc (%)", "arc_challenge", "acc", "pct"),
            ("MMLU acc, 5-shot (%)", "mmlu", "acc", "pct"),
            ("HumanEval pass@1 (%)", "humaneval", "pass@1", "pct"),
            ("GSM8K strict-match, 5-shot (%)", "gsm8k", "strict", "pct"),
            ("GSM8K flexible-extract (%)", "gsm8k", "flexible", "pct")]
    for name, key, metric, kind in rows:
        cells, ns = [], set()
        for m in cols:
            g = get(m, key)
            cells.append(fmt(None if g is None else g[0].get(metric), kind))
            if g is not None:
                ns.add(g[1]["n"])
        lines.append(f"| {name}{f' (n={min(ns)})' if len(ns) == 1 else ''} | " + " | ".join(cells) + " |")
    tel = [("Model size on disk (GB)", "model_size_gb"), ("Prefill tok/s @ 2,048 ctx", "prefill_tok_s_2048"),
           ("Decode tok/s @ 2,048 ctx", "decode_tok_s_2048"), ("Peak VRAM @ 2,048 ctx (MiB)", "vram_peak_2048_mib")]
    for name, k in tel:
        cells = []
        for m in cols:
            t = data[m].get("telemetry")
            if m == "fp16":
                cells.append({"model_size_gb": "16.38"}.get(k, "n/a (streamed)"))
            else:
                cells.append(fmt(None if t is None else t.get(k), "raw"))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("| Peak VRAM / RAM over the run (MiB) | " + " | ".join(
        f"{data[m].get('vram_peak_mib', '—')} / {data[m].get('ram_peak_mib', '—')}" for m in cols) + " |")
    secs = []
    for m in cols:
        s = sum(get(m, k)[1]["seconds"] for k in TASKS if get(m, k) is not None)
        secs.append(f"{s / 3600:.2f} h")
    lines.append("| Wall time of these tasks | " + " | ".join(secs) + " |")
    log("\n" + "\n".join(lines))
    if "q4km" in data and data["q4km"].get("telemetry"):
        log(f"\nq4km: {data['q4km']['telemetry'].get('config')}")
    if "stage4" in data and data["stage4"].get("telemetry"):
        log(f"stage4: {data['stage4']['telemetry'].get('config')}")
    log("WikiText-2 perplexity is not a fidelity measure here: Stage 4's GPTQ calibration includes wikitext-train "
        "(and lower PPL than the original appears for both quantized builds). The original in bf16 (release dtype) "
        "scores the same as fp16 (smoke: 14.94 vs 14.82). Generation: greedy, chat template with enable_thinking=False; "
        "contexts left-truncated to the same 2,048 tokens for every model.")


# ============================================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", dest="mode", action="store_const", const="smoke")
    g.add_argument("--quick", dest="mode", action="store_const", const="quick")
    g.add_argument("--full", dest="mode", action="store_const", const="full")
    ap.set_defaults(mode="quick")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--table", action="store_true", help="only print the comparison table from the JSON logs")
    ap.add_argument("--force", action="store_true", help="re-run tasks that already have results")
    ap.add_argument("--telemetry-only", action="store_true")
    ap.add_argument("--redo-telemetry", action="store_true")
    ap.add_argument("--max-length", type=int, default=2048, help="context window for every model (HFLM-style)")
    ap.add_argument("--checkpoint-dir", default=NF4_CKPT)
    ap.add_argument("--cache-len", type=int, default=2560, help="Stage 4 Q8 KV cache")
    ap.add_argument("--no-prefix-reuse", action="store_true", help="stage4 / q4km: always prefill from position 0")
    ap.add_argument("--gguf", default=GGUF)
    ap.add_argument("--ngl", type=int, default=None, help="q4km GPU layers (default: auto-tune, cached)")
    ap.add_argument("--retune-ngl", action="store_true")
    ap.add_argument("--n-ctx", type=int, default=2560)
    ap.add_argument("--n-batch", type=int, default=512)
    ap.add_argument("--fp16-pass-tokens", type=int, default=128_000,
                    help="tokens resident per FP16 streaming pass (8 KB each on the GPU; 128K ~ 3.1 GB nvidia-smi)")
    ap.add_argument("--fp16-pack-tokens", type=int, default=3072, help="max tokens of one prefix-shared pack")
    ap.add_argument("--window", type=int, default=48, help="Stage 4 redraft length per FP16 verify round")
    ap.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.chdir(ROOT)
    from text_stream import console_utf8
    console_utf8()                                              # cp1252 consoles cannot print the table
    if args.worker:
        run_worker(args, args.worker)
        return
    if args.table:
        table(args)
        return
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    fails = []
    for m in [m for m in ("stage4", "q4km", "fp16") if m in args.models]:   # stage4 first: its answers seed fp16
        t0 = time.perf_counter()
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--worker", m])
        log(f"[suite] {m} finished with exit code {rc} after {(time.perf_counter() - t0) / 60:.1f} min")
        if rc:
            fails.append(m)
    table(args)
    if fails:
        log(f"[suite] FAILED: {fails} (see logs/official_suite_<model>.log)")
        sys.exit(1)


if __name__ == "__main__":
    main()
