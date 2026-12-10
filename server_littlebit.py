"""
server_littlebit.py - Little Bit web chat server (Phase 3). Default backend: Stage 4 Qwen3-8B
(./qwen3-8b-nf4-hadamard: randomized Hadamard + NF4 G128, Q8 KV cache in pinned host RAM with 16,384 tokens of
context (--kv-offload none: all on the GPU, 2,560), tensor-core prefill, CUDA-graph decode, certified two-stage CPU lm_head: greedy / top-k sampling bit-identical to the FP16 head). Fallback: the legacy LittleBit 0.55 bpw model
(littlebit_legacy.py), switchable from the UI (full unload + load, one model on the GPU at a time).

Endpoints
  GET  /              chat UI (web/index.html)
  GET  /api/info      backend, context capacity, VRAM, available backends
  POST /api/chat      {messages: [{role, content}], thinking, temperature, top_p, top_k, repetition_penalty,
                      max_new_tokens, seed?, stop?: [str], logprobs?, top_logprobs?, max_thinking_tokens?}
                      -> text/event-stream of JSON events:
                        meta    prompt / reused (live cache + prefix cache) / restored (prefix cache) / prefilled
                                tokens, messages trimmed to fit, effective max_new_tokens
                        prefill prefill_ms, prefill_tok_s
                        delta   {channel: "think" | "answer", text}   (whole characters only, see text_stream.py)
                        logprob {channel, id, token, logprob, top: [[id, token, logprob]]}   (logprobs: true)
                        stats   tokens, decode_tok_s, context_used / capacity, VRAM peak (every ~0.4 s)
                        done    finish_reason (stop | length | context | cancelled), final stats, answer, reasoning,
                                prompt / reused / restored / thinking token counts
                        error   message
  POST /api/stop      cancel the running generation (also happens when the client disconnects)
  POST /api/backend   {name: "stage4" | "littlebit"} switch models
  POST /api/reset     forget the cached conversation prefix (the persistent prefix KV cache stays)
  GET  /v1/models                OpenAI-compatible model list (the loaded backend)
  POST /v1/chat/completions      OpenAI-compatible chat (stream / non-stream, temperature, top_p, max_tokens /
                                 max_completion_tokens, stop, seed, logprobs + top_logprobs, stream_options.include_usage;
                                 extensions top_k, repetition_penalty, max_thinking_tokens, enable_thinking /
                                 chat_template_kwargs.enable_thinking). Reasoning goes to message.reasoning_content.
                                 Tool calling: tools + tool_choice (auto / none / required / {function}); messages
                                 may carry assistant tool_calls and role "tool" results. The Qwen3 template renders
                                 the schemas into the system turn; <tool_call> blocks in the answer become
                                 message.tool_calls / streamed delta.tool_calls with finish_reason "tool_calls"
                                 (partial tags are held back while streaming; malformed JSON stays content).
                                 tool_choice none leaves the tools out of the prompt; required / {function} inject
                                 the opening of the call (after </think> when thinking) instead of sampling it.

Thinking budget: after max_thinking_tokens tokens inside <think>, the tokens of "</think>\n\n" are injected (not
sampled, no RNG use) and committed like generated tokens, so the KV cache stays the exact cache of the visible text.
Stop strings apply to the answer channel; text that could begin one is held back until decided.
logprobs = log_softmax of the certified CPU head's logits (T = 1, before the repetition penalty); the top rows are
exact FP16, the normalizer includes the INT8-scout estimates of the remaining rows (its error is at most a fraction
of the small probability mass outside the re-scored rows).

Persistent prefix KV cache (prefix_cache.py; --prefix-cache-dir kv_cache, --prefix-cache-gb 4, --prefix-ram-gb 1,
--prefix-min-tokens 1024, --no-prefix-cache): after every turn of >= 1024 committed tokens the Q8 KV records and the
last hidden state are saved (RAM tier + background disk write, LRU). Before a prefill, the entry with the longest
common token prefix is restored byte for byte when that is cheaper than prefilling it; an exact full match needs no
prefill (the lm_head re-runs on the stored hidden state under the request's sampler).

Conversation state lives in the browser; every request carries the whole message list. The server renders it with
the Qwen3 chat template (enable_thinking from the toggle; earlier turns' <think> blocks are dropped by the template),
drops the oldest exchanges until prompt + max_new_tokens fits the context window (reported to the UI), and reuses
the KV cache of the longest token prefix shared with the previous request (exact: KV at a position depends only on
the tokens up to it), so a new turn only prefills the new tokens. All GPU work runs on one worker thread.

Run:  .\\run_with_msvc.bat server_littlebit.py [--backend stage4|littlebit] [--port 8000] [--max-ctx 16384]
                                          [--kv-offload pinned|none] [--overlap-rows 16384 | --no-overlap]
                                          [--prefix-cache-gb 4 | --no-prefix-cache] [--prefill-attn flash|fp32]
                                          [--vram-budget-mib 3835] [--kv-ring 3] [--attn-grid live|full]
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import uuid
from typing import List, Optional, Union

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from text_stream import TokenTextStream, console_utf8  # noqa: E402
from cpu_lm_head_ops import topk_canonical  # noqa: E402

UI_FILE = os.path.join(_DIR, "web", "index.html")
MIB = 1024 ** 2
SERVER_T0 = int(time.time())
MIN_REPLY_TOKENS = 32
STATS_EVERY_S = 0.4


# ----------------------------------------------------------------------------------------------- backends
class Stage4Backend:
    name = "stage4"
    label = "Qwen3-8B Stage 4 (Hadamard + NF4 G128)"
    reuse = True                                   # NF4Decoder.prefill(start=...) continues a cached prefix

    def __init__(self, checkpoint_dir, max_cache_len=None, kv_offload=None, overlap_rows=None, prefix_opts=None,
                 prefill_attn=None, pool_opts=None, speculative=False):
        self.prefill_attn, self.pool_opts = prefill_attn, pool_opts or {}
        self.speculative, self.speculator = bool(speculative), None
        self.ckpt, self.req_len, self.kv_offload, self.overlap_rows = checkpoint_dir, max_cache_len, kv_offload, overlap_rows
        self.prefix_opts, self.prefix = prefix_opts, None

    @staticmethod
    def available(checkpoint_dir):
        return os.path.exists(os.path.join(checkpoint_dir, "model.safetensors.index.json"))

    def load(self):
        from run_qwen3_nf4 import SPEC_K, Speculator, build_decoder, load_nf4_model
        self.model, self.tokenizer = load_nf4_model(self.ckpt)
        self.decoder = build_decoder(self.model, self.req_len, cuda_graph=True, kv_dtype="q8",
                                     kv_offload=self.kv_offload, overlap_rows=self.overlap_rows,
                                     prefill_attn=self.prefill_attn,
                                     verify_m=(SPEC_K + 1,) if self.speculative else (), **self.pool_opts)
        if self.speculative and self.decoder.verify_sizes and hasattr(self.model.lm_head, "forward_batch"):
            self.speculator = Speculator(self.decoder, self.model.lm_head)
            self.model.lm_head._batch_buffers(SPEC_K + 1)            # pinned buffers allocated up front
        self.capacity = self.decoder.capacity
        self.decoder.prefill(torch.arange(1000, 1040).view(1, -1))       # warm-up: tensor-core prefill path
        where = (f"pinned RAM {self.decoder.host_bytes / MIB:,.0f} MiB" if self.decoder.offload else "on the GPU")
        self.detail = (f"Q8 KV cache {self.capacity} ({where}) · tensor-core prefill · CUDA-graph decode · "
                       f"certified CPU lm_head" + (" overlapped with the GPU" if self.decoder.overlap_rows > 0 else "")
                       + (f" · prompt-lookup speculative decoding (M = {SPEC_K + 1})" if self.speculator else ""))
        if self.prefix_opts and self.decoder.kv_layout:
            from prefix_cache import PrefixKVCache
            o = self.prefix_opts
            layers, rec = self.decoder.kv_layout
            self.prefix = PrefixKVCache(o["dir"], self.kv_fingerprint(), layers, rec,
                                        disk_cap_bytes=int(o["disk_gb"] * 2 ** 30), ram_cap_bytes=int(o["ram_gb"] * 2 ** 30),
                                        min_tokens=o["min_tokens"])
            self.detail += f" · prefix KV cache ({o['disk_gb']:g} GiB disk)"

    def kv_fingerprint(self):
        """Everything the cached KV bytes depend on: checkpoint files, key centers, record layout, prefill path."""
        from cuda_nf4_hadamard_ops import PREFILL_TC
        from prefix_cache import file_fingerprint, fingerprint
        from run_qwen3_nf4 import NF4Decoder
        files = sorted(f for f in os.listdir(self.ckpt) if f.endswith((".json", ".safetensors")))
        parts = [file_fingerprint(os.path.join(self.ckpt, f)) for f in files]
        parts += [self.decoder.kv_layout, NF4Decoder.PREFILL_CHUNK, NF4Decoder.Q8_PER_HEAD_FROM, sorted(PREFILL_TC.items()),
                  "prefill_attn=" + self.decoder.prefill_attn,
                  torch.__version__, torch.cuda.get_device_name(0)]
        return fingerprint(parts)

    # --- persistent prefix KV cache ---
    RESTORE_TOK_S, RESTORE_BYTES_S = 400.0, 1.5e9          # prefill speed vs cache read speed (restore pays off?)

    def restore_prefix(self, ids, start):
        """Before a prefill whose live cache already holds ids[:start]: restore a longer prefix from the cache when
        that is cheaper than prefilling it. Returns (new start, logits or None); logits = full hit (no prefill)."""
        if self.prefix is None:
            return start, None
        e, m = self.prefix.lookup(ids)
        if e is None:
            return start, None
        full = m == len(ids) == e.n
        hidden = self.prefix.hidden(e) if full else None
        if hidden is None:
            m = min(m, len(ids) - 1)                           # the last prompt position must run for its logits
        gain = (m - start) / self.RESTORE_TOK_S - m * self.decoder.kv_layout[0] * self.decoder.kv_layout[1] / self.RESTORE_BYTES_S
        if m <= start or (hidden is None and gain < 0.05):
            return start, None
        self.decoder.import_kv(m, lambda w: self.prefix.read_into(e, m, w))
        if hidden is None:
            return m, None
        h = hidden.to(self.decoder.out.device)
        self.decoder.out.copy_(h)
        return m, self.model.lm_head(h)[:, -1, :]

    def save_prefix(self, ids):
        """After a turn: the committed sequence (prompt + reply) and its last hidden state -> the prefix cache."""
        if self.prefix is None or len(ids) < self.prefix.min_tokens or self.decoder.seq_len != len(ids):
            return
        self.prefix.put(list(ids), self.decoder.export_kv(len(ids)), self.decoder.out.detach().cpu())

    def prefill(self, ids, start=0):
        return self.decoder.prefill(torch.tensor([ids]), start=start)

    def step(self, token_id):
        return self.decoder.step(token_id)

    def end_turn(self):
        """Generation ended (stop token / max tokens / cancel): drop the step speculatively launched on the head's
        early guess; it never entered the committed sequence (decoder.seq_len)."""
        self.decoder.drop_speculation()

    @property
    def kv_tokens(self):
        return self.decoder.seq_len

    def spec_stats(self):
        return dict(self.decoder.spec_stats)

    @property
    def vocab_size(self):
        return self.model.lm_head.weight.shape[0]

    def set_sampling(self, p, seen):
        """Tell the certified CPU lm_head how its logits are sampled (sample() below): greedy / top-k are certified
        bit-identical to the FP16 head; seen = CPU bool [V] of the repetition-penalty tokens (updated in place)."""
        head = self.model.lm_head
        if hasattr(head, "set_sampling"):
            head.set_sampling(temperature=p.temperature, top_k=p.top_k, top_p=p.top_p,
                              repetition_penalty=p.repetition_penalty, seen=seen)

    def unload(self):
        self.speculator = None
        self.decoder.free()
        self.decoder = self.model = None


def make_backend(name, args):
    if name == "stage4":
        prefix = None
        if not getattr(args, "no_prefix_cache", True):
            prefix = {"dir": args.prefix_cache_dir, "disk_gb": args.prefix_cache_gb, "ram_gb": args.prefix_ram_gb,
                      "min_tokens": args.prefix_min_tokens}
        return Stage4Backend(args.checkpoint_dir, args.max_cache_len, args.kv_offload,
                             0 if getattr(args, "no_overlap", False) else getattr(args, "overlap_rows", None), prefix,
                             getattr(args, "prefill_attn", None),
                             {"vram_budget_mib": getattr(args, "vram_budget_mib", None),
                              "kv_ring": getattr(args, "kv_ring", None), "attn_grid": getattr(args, "attn_grid", None)},
                             getattr(args, "speculative", False))
    from littlebit_legacy import LittleBitBackend
    return LittleBitBackend()


def backend_choices(args):
    from littlebit_legacy import LittleBitBackend
    return [{"name": "stage4", "label": Stage4Backend.label, "available": Stage4Backend.available(args.checkpoint_dir)},
            {"name": "littlebit", "label": LittleBitBackend.label, "available": LittleBitBackend.available()}]


_SMI = {"t": 0.0, "v": (None, None)}


def device_vram_mib():
    """(used, total) MiB of the whole GPU from nvidia-smi (under WDDM torch.cuda.mem_get_info reports 0 free);
    cached for 2 s; (None, None) if nvidia-smi is unavailable."""
    if time.monotonic() - _SMI["t"] > 2.0:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.splitlines()[0]
            _SMI["v"] = tuple(int(x) for x in out.split(","))
        except Exception:
            _SMI["v"] = (None, None)
        _SMI["t"] = time.monotonic()
    return _SMI["v"]


# ----------------------------------------------------------------------------------------------- sampling
@torch.no_grad()
def sample(logits, seen, p, gen):
    """logits [1, V]; repetition penalty on every id in `seen` (prompt + reply), then temperature / top-k / top-p."""
    x = logits.float()
    if p.repetition_penalty != 1.0:
        x = torch.where(seen, torch.where(x > 0, x / p.repetition_penalty, x * p.repetition_penalty), x)
    if p.temperature <= 0:
        return int(x.argmax(dim=-1))
    # ties (frequent among fp16 logits) in a fixed order: value desc, then lowest token id
    if 0 < p.top_k < x.shape[-1]:
        vals, idx = topk_canonical(x, p.top_k)
    else:
        vals, idx = torch.sort(x, dim=-1, descending=True, stable=True)
    probs = torch.softmax(vals / p.temperature, dim=-1)
    if p.top_p < 1.0:
        probs = probs.masked_fill(probs.cumsum(-1) - probs > p.top_p, 0.0)
    return int(idx.gather(-1, torch.multinomial(probs, 1, generator=gen)))


# ----------------------------------------------------------------------------------------------- API models
class Message(BaseModel):
    role: str                                     # system / user / assistant / tool
    content: str = ""
    tool_calls: Optional[List[dict]] = None       # assistant: [{id, type, function: {name, arguments}}]
    tool_call_id: Optional[str] = None            # tool result
    name: Optional[str] = None
    reasoning_content: Optional[str] = None       # assistant: the template keeps it after the last user query


class ChatRequest(BaseModel):
    messages: List[Message]
    tools: Optional[List[dict]] = None            # OpenAI function tools, rendered by the Qwen3 chat template
    tool_force: Optional[str] = None              # "" = a tool call must follow (tool_choice required), or its name
    thinking: bool = False
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.8, gt=0.0, le=1.0)
    top_k: int = Field(20, ge=0)
    repetition_penalty: float = Field(1.05, ge=1.0, le=2.0)
    max_new_tokens: int = Field(1024, ge=1)
    seed: Optional[int] = None
    stop: Optional[List[str]] = None              # answer-channel stop strings (not included in the output)
    logprobs: bool = False                        # per-token log-probabilities (log_softmax of the head's logits)
    top_logprobs: int = Field(0, ge=0, le=20)
    max_thinking_tokens: Optional[int] = Field(None, ge=0)   # then "</think>\n\n" is injected
    speculative: Optional[bool] = None            # prompt-lookup speculation: None = server default, False = plain (A/B)


class BackendRequest(BaseModel):
    name: str


# ----------------------------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, args):
        self.args = args
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")   # every CUDA call runs here
        self.backend = None
        self.status = "starting"
        self.cached: List[int] = []           # token ids whose KV is in the cache (prefix-reuse bookkeeping)
        self.busy = False
        self.cancel = threading.Event()
        self.load_s = 0.0

    # --- runs on the GPU thread ---
    def load(self, name):
        self.status = f"loading {name}"
        if self.backend is not None:
            self.backend.unload()
            self.backend = None
            gc.collect()
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        b = make_backend(name, self.args)
        b.load()
        tok = b.tokenizer
        self.stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
        if tok.eos_token_id is not None:
            self.stop_ids.add(tok.eos_token_id)
        self.think_open = tok.convert_tokens_to_ids("<think>")
        self.think_close = tok.convert_tokens_to_ids("</think>")
        self.think_close_ids = tok.encode("</think>\n\n", add_special_tokens=False)   # thinking budget
        # warm-up: CUDA loads kernels lazily on first use (sampler top-k / softmax / multinomial, the decode graph's
        # first replays), which otherwise lands on the first chat as ~0.3 s before its first token
        warm = ChatRequest(messages=[Message(role="user", content="hi")])
        gen = torch.Generator(device="cuda")
        logits = b.prefill(list(range(1000, 1024)), 0)
        seen = torch.zeros(1, logits.shape[-1], dtype=torch.bool, device=logits.device)
        for _ in range(4):
            logits = b.step(sample(logits, seen, warm, gen))
        if hasattr(b, "end_turn"):
            b.end_turn()
        torch.cuda.synchronize()
        self.backend, self.cached = b, []
        self.load_s = time.perf_counter() - t0
        self.status = "ready"
        print(f"[server] backend {name} ready in {self.load_s:.0f}s: {b.detail}; VRAM allocated "
              f"{torch.cuda.memory_allocated() / MIB:.0f} MiB", flush=True)

    def info(self):
        b = self.backend
        used, total = device_vram_mib()
        return {"status": self.status, "busy": self.busy,
                "backend": b.name if b else None, "label": b.label if b else None,
                "detail": b.detail if b else None, "capacity": b.capacity if b else None,
                "prefix_reuse": bool(b and b.reuse), "cached_tokens": len(self.cached),
                "speculative": bool(getattr(b, "speculator", None)) if b else None,
                "kv_tokens": getattr(b, "kv_tokens", None) if b else None,
                "prefix_cache": None if not getattr(b, "prefix", None) else {
                    "entries": len(b.prefix.entries), "disk_mib": round(b.prefix.disk_bytes() / MIB),
                    "ram_mib": round(b.prefix.ram_bytes() / MIB), **b.prefix.stats},
                "vram_allocated_mib": round(torch.cuda.memory_allocated() / MIB),
                "vram_device_used_mib": used, "vram_total_mib": total,
                "backends": backend_choices(self.args)}

    def build_prompt(self, req):
        """Qwen3 chat template; drops the oldest exchanges until prompt + max_new_tokens fits the context window.
        Returns (ids, messages_dropped, max_new_tokens)."""
        tok, cap = self.backend.tokenizer, self.backend.capacity
        msgs = []
        for m in req.messages:
            d = {"role": m.role, "content": m.content}
            if m.tool_calls:
                d["tool_calls"] = [{"id": c.get("id"), "type": "function",
                                    "function": {"name": c.get("function", {}).get("name", ""),
                                                 "arguments": c.get("function", {}).get("arguments", "{}")}}
                                   for c in m.tool_calls]
            if m.reasoning_content is not None:
                d["reasoning_content"] = m.reasoning_content
            if m.name is not None:
                d["name"] = m.name
            msgs.append(d)
        if not msgs or msgs[-1]["role"] not in ("user", "tool"):
            raise ValueError("the last message must be from the user (or a tool result)")
        if any(m["role"] not in ("system", "user", "assistant", "tool") for m in msgs):
            raise ValueError("roles must be system / user / assistant / tool")
        system = msgs[:1] if msgs[0]["role"] == "system" else []
        convo = msgs[len(system):]
        want = min(req.max_new_tokens, cap)
        dropped = 0
        while True:
            # tool schemas are rendered into the system turn, so they are part of the token ids (live / prefix KV
            # reuse matches them like any other prompt text; a changed schema never reuses stale KV)
            text = tok.apply_chat_template(system + convo, tools=req.tools or None, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=req.thinking)
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) + want <= cap or len(convo) <= 1:
                break
            convo, dropped = convo[1:], dropped + 1              # oldest message, then up to the next user turn
            while len(convo) > 1 and convo[0]["role"] != "user":
                convo, dropped = convo[1:], dropped + 1
        room = cap - len(ids)
        if room < MIN_REPLY_TOKENS:
            raise ValueError(f"the prompt needs {len(ids)} tokens but the context window holds {cap} "
                             f"(at least {MIN_REPLY_TOKENS} must stay free for the reply); shorten the message")
        return ids, dropped, min(want, room)

    def chat(self, req, emit, cancel):
        b = self.backend
        tok = b.tokenizer
        ids, dropped, max_new = self.build_prompt(req)
        cap = b.capacity
        start = 0
        if b.reuse and self.cached:
            n = min(len(self.cached), len(ids))
            lcp = next((i for i in range(n) if self.cached[i] != ids[i]), n)
            start = min(lcp, len(ids) - 1)               # at least one position must run to produce logits
        torch.cuda.reset_peak_memory_stats()
        seen_cpu = None                                  # the head's copy of `seen` (certification under the penalty)
        if hasattr(b, "set_sampling"):
            seen_cpu = torch.zeros(b.vocab_size, dtype=torch.bool)
            seen_cpu[torch.tensor(ids)] = True
            b.set_sampling(req, seen_cpu)
        t0 = time.perf_counter()
        self.cached = []                                 # invalid until the prefill completes
        live, logits = start, None
        if hasattr(b, "restore_prefix"):                 # persistent prefix KV cache (RAM / disk)
            start, logits = b.restore_prefix(ids, start)
        restored = start - live if start > live else 0
        full_hit = logits is not None                    # whole prompt restored: no prefill at all
        emit({"type": "meta", "prompt_tokens": len(ids), "reused_tokens": start, "restored_tokens": restored,
              "prefill_tokens": len(ids) - start if logits is None else 0, "messages_dropped": dropped,
              "max_new_tokens": max_new, "capacity": cap, "thinking": req.thinking})
        if logits is None:
            logits = b.prefill(ids, start)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        self.cached = list(ids)
        prefilled = 0 if full_hit else len(ids) - start
        emit({"type": "prefill", "prefill_ms": round(prefill_s * 1000, 1),
              "prefill_tok_s": round(prefilled / max(prefill_s, 1e-6), 1)})

        gen = torch.Generator(device=logits.device)
        gen.manual_seed(req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "little"))
        # prompt-lookup speculation (bit-identical; not with logprobs, which read every step's logits)
        spec = getattr(b, "speculator", None)
        if spec is not None and (req.speculative is False or req.logprobs):
            spec = None
            b.decoder.guess_filter = None                # no overlap filter left from an aborted speculative turn
        if spec is not None:
            spec.reset_stats()
            spec.start(ids, logits, greedy_tokens=req.temperature <= 0 and req.repetition_penalty == 1.0)
        seen = torch.zeros(1, logits.shape[-1], dtype=torch.bool, device=logits.device)
        seen[0, torch.tensor(ids, device=logits.device)] = True
        channel, stream = "answer", TokenTextStream(tok)
        parts = {"think": [], "answer": []}
        stops = [s for s in (req.stop or []) if s]
        held = [""]                                      # answer text held back: it may begin a stop string
        stop_hit = [False]

        def emit_text(text, ch):
            if text:
                parts[ch].append(text)
                emit({"type": "delta", "channel": ch, "text": text})

        def out(text, final=False):
            """Text of the current channel. Answer text is checked against the stop strings; the longest tail that
            could begin one is held back until it can be decided."""
            if channel != "answer" or not stops:
                emit_text(text, channel)
                return
            s = held[0] + (text or "")
            cut = [s.find(x) for x in stops if x in s]
            if cut:
                emit_text(s[:min(cut)], "answer")
                held[0], stop_hit[0] = "", True
                return
            keep = 0 if final else max((k for x in stops for k in range(1, len(x)) if s.endswith(x[:k])), default=0)
            emit_text(s[:len(s) - keep], "answer")
            held[0] = s[len(s) - keep:]

        def stats(final=False):
            el = time.perf_counter() - t_dec
            return {"type": "done" if final else "stats", "tokens": n,
                    "decode_tok_s": round(steps / el, 2) if steps and el > 0 else None,
                    "context_used": len(self.cached), "capacity": cap,
                    "vram_peak_mib": round(torch.cuda.max_memory_allocated() / MIB),
                    "vram_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB)}

        budget = req.max_thinking_tokens
        forced = []                                      # injected token ids (thinking budget), not sampled
        # tool_choice required / a named function: the answer must open with a tool call. Its first tokens are
        # injected like the thinking budget's (no sampling): right away without thinking, else after "</think>".
        tool_force = []
        if req.tool_force is not None:
            # ends before the space: the model's own BPE merges ' {"' (as the template renders tool calls)
            head = "<tool_call>\n" + (json.dumps({"name": req.tool_force}, ensure_ascii=False)[:-1] + ', "arguments":'
                                      if req.tool_force else "")
            tool_force = tok.encode(head, add_special_tokens=False)
            if not req.thinking:
                forced, tool_force = list(tool_force), []
        n = steps = think_n = 0
        finish = "length"
        spec0 = b.spec_stats() if hasattr(b, "spec_stats") else None
        t_dec = last = time.perf_counter()
        while True:
            if cancel.is_set():
                finish = "cancelled"
                break
            if forced:
                tok_id = forced.pop(0)
            elif spec is not None and spec.token() is not None:
                tok_id = spec.token()                    # greedy: the verified row's certified argmax
            else:
                tok_id = sample(spec.logits() if spec is not None else logits, seen, req, gen)
            if req.logprobs and tok_id not in self.stop_ids:
                lp = torch.log_softmax(logits.float(), dim=-1)[0]
                top = torch.topk(lp, req.top_logprobs) if req.top_logprobs else None
                in_think = channel == "think" or tok_id in (self.think_open, self.think_close)
                emit({"type": "logprob", "channel": "think" if in_think else "answer", "id": tok_id, "token": tok.decode([tok_id]), "logprob": float(lp[tok_id]),
                      "top": [] if top is None else [[int(i), tok.decode([int(i)]), float(v)]
                                                     for v, i in zip(top.values.tolist(), top.indices.tolist())]})
            if tok_id in self.stop_ids:
                finish = "stop"
                break
            n += 1
            seen[0, tok_id] = True
            if seen_cpu is not None:
                seen_cpu[tok_id] = True
            if tok_id in (self.think_open, self.think_close):
                out(stream.flush(), final=True)
                channel, stream = ("think" if tok_id == self.think_open else "answer"), TokenTextStream(tok)
                if channel == "think" and budget == 0 and not forced:
                    forced = list(self.think_close_ids)
                if channel == "answer" and tool_force:   # after "</think>" (+ the budget's pending "\n\n")
                    forced = (forced or list(self.think_close_ids[1:])) + tool_force
                    tool_force = []
            else:
                out(stream.push(tok_id))
                if channel == "think":
                    think_n += 1
                    if budget is not None and think_n >= budget and not forced:
                        forced = list(self.think_close_ids)     # "</think>\n\n": answer from here on
            if stop_hit[0]:
                finish = "stop"
                break
            if n >= max_new:
                finish = "length" if max_new == min(req.max_new_tokens, cap) else "context"
                break
            if spec is not None:
                spec.feed(tok_id, allow_draft=not forced)   # a pending verified token costs nothing
            else:
                logits = b.step(tok_id)
            self.cached.append(tok_id)
            steps += 1
            if time.perf_counter() - last >= STATS_EVERY_S:
                last = time.perf_counter()
                emit(stats())
        if not stop_hit[0]:
            out(stream.flush(), final=True)
        if spec is not None:
            spec.finish()                                # the cache holds exactly the fed tokens
        if hasattr(b, "end_turn"):
            b.end_turn()                                 # no speculative token stays behind
        torch.cuda.synchronize()
        done = stats(final=True)
        answer, reasoning = "".join(parts["answer"]), "".join(parts["think"])
        done.update(finish_reason=finish, answer=answer.lstrip("\n"), reasoning=reasoning.strip("\n"),
                    prefill_ms=round(prefill_s * 1000, 1), prompt_tokens=len(ids), reused_tokens=start,
                    restored_tokens=restored, thinking_tokens=think_n,
                    speculative=dict(spec.stats) if spec is not None else None)
        emit(done)
        if hasattr(b, "save_prefix"):                    # after the reply went out: persist the conversation's KV
            try:
                b.save_prefix(self.cached)
            except Exception as e:  # noqa: BLE001 - the cache is an optimization
                print(f"[prefix-cache] save failed: {type(e).__name__}: {e}", flush=True)
        ov = ""
        if spec0 is not None:
            s1 = b.spec_stats()
            hits, miss = s1["hits"] - spec0["hits"], s1["misses"] - spec0["misses"]
            ov = f" | overlap hits {hits}/{hits + miss}"
        if spec is not None:
            ov += f" | speculative {spec.summary()}"
        print(f"[chat] {b.name} | prompt {len(ids)} tok (reused {start}{f', {restored} from the prefix cache' if restored else ''}, "
              f"prefilled {prefilled} in "
              f"{prefill_s * 1000:.0f} ms) | {n} tok at {done['decode_tok_s']} tok/s | {finish} | context "
              f"{len(self.cached)}/{cap} | dropped {dropped} msgs | peak {done['vram_peak_mib']} MiB{ov}", flush=True)

ARGS = None
engine: Optional[Engine] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not available")
    engine = Engine(ARGS)
    await asyncio.get_running_loop().run_in_executor(engine.pool, engine.load, ARGS.backend)
    print(f"[server] open http://{ARGS.host}:{ARGS.port}/", flush=True)
    yield
    engine.cancel.set()


app = FastAPI(title="Little Bit chat server", lifespan=lifespan)


@app.get("/")
async def ui():
    return FileResponse(UI_FILE, media_type="text/html")


@app.get("/api/info")
async def api_info():
    return engine.info()                         # memory queries only: answered even while a generation runs


def start_generation(req):
    """Run engine.chat(req) on the GPU thread. Returns (asyncio queue of events, ending with None; cancel event).
    Raises HTTPException 503 (model not ready) / 409 (a generation is already running)."""
    if engine.backend is None or engine.status != "ready":
        raise HTTPException(503, f"model not ready ({engine.status})")
    if engine.busy:
        raise HTTPException(409, "a generation is already running")
    engine.busy = True
    cancel = engine.cancel = threading.Event()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def emit(ev):
        loop.call_soon_threadsafe(queue.put_nowait, ev)

    def work():
        try:
            engine.chat(req, emit, cancel)
        except ValueError as e:
            emit({"type": "error", "message": str(e), "status": 400})
        except Exception as e:                                   # keep the server alive; report to the client
            traceback.print_exc()
            engine.cached = []
            emit({"type": "error", "message": f"{type(e).__name__}: {e}", "status": 500})
        finally:
            engine.busy = False
            emit(None)

    loop.run_in_executor(engine.pool, work)
    return queue, cancel


@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    queue, cancel = start_generation(req)

    async def events():
        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        finally:
            cancel.set()                         # client disconnected or finished: stop at the next token

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------------------------------------- OpenAI API
class OAIMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Optional[Union[str, List[dict]]] = None


class OAIChatRequest(BaseModel):
    """POST /v1/chat/completions. Extensions: top_k, repetition_penalty, max_thinking_tokens, enable_thinking (also
    chat_template_kwargs.enable_thinking). Unsupported OpenAI fields are accepted and ignored; n must be 1."""
    model_config = ConfigDict(extra="allow")
    model: Optional[str] = None
    messages: List[OAIMessage]
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(None, gt=0.0, le=1.0)
    top_k: Optional[int] = Field(None, ge=0)
    repetition_penalty: Optional[float] = Field(None, ge=1.0, le=2.0)
    max_tokens: Optional[int] = Field(None, ge=1)
    max_completion_tokens: Optional[int] = Field(None, ge=1)
    stream: bool = False
    stream_options: Optional[dict] = None
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[int] = None
    logprobs: bool = False
    top_logprobs: Optional[int] = Field(None, ge=0, le=20)
    n: int = 1
    max_thinking_tokens: Optional[int] = Field(None, ge=0)
    enable_thinking: Optional[bool] = None
    speculative: Optional[bool] = None            # extension: prompt-lookup speculation (None = server default)
    chat_template_kwargs: Optional[dict] = None
    tools: Optional[List[dict]] = None
    tool_choice: Optional[Union[str, dict]] = None


def oai_tools(o: OAIChatRequest):
    """(tools rendered into the prompt or None, tool_force for ChatRequest, parse <tool_call> blocks?).
    tool_choice: auto (default with tools) / none (tools left out of the prompt, nothing parsed) / required /
    {"type": "function", "function": {"name": ...}} (the answer opens with a call to that function)."""
    tools = o.tools or None
    if tools is not None:
        for t in tools:
            f = t.get("function") if isinstance(t, dict) else None
            if t.get("type", "function") != "function" or not isinstance(f, dict) or not f.get("name"):
                raise ValueError("tools must be [{type: 'function', function: {name, description?, parameters?}}]")
    choice = o.tool_choice if o.tool_choice is not None else ("auto" if tools else "none")
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        if choice.get("type", "function") != "function" or not name:
            raise ValueError("tool_choice object must be {type: 'function', function: {name}}")
        if not tools or name not in [t["function"]["name"] for t in tools]:
            raise ValueError(f"tool_choice names function {name!r}, which is not in tools")
        return tools, name, True
    if choice not in ("auto", "none", "required"):
        raise ValueError("tool_choice must be auto / none / required or a function object")
    if choice == "none" or not tools:
        if choice == "required":
            raise ValueError("tool_choice required needs tools")
        return None, None, False
    return tools, ("" if choice == "required" else None), True


class ToolCallParser:
    """Splits the answer text into content and Qwen3 <tool_call>{"name": ..., "arguments": {...}}</tool_call> blocks.
    push(text) / finish() return [("content", text) | ("tool_call", openai_call)]. Text that may still become a
    tag (a tail that is a prefix of "<tool_call>") and whitespace that may precede one are held back, so no partial
    tag ever reaches the content; a block whose JSON does not parse is returned as content, tags included."""
    OPEN, CLOSE = "<tool_call>", "</tool_call>"

    def __init__(self):
        self.buf, self.inside, self.calls, self.content_seen = "", False, 0, False

    def _call(self, body):
        try:
            d = json.loads(body.strip())
            name, args = d["name"], d.get("arguments", {})
            if not isinstance(name, str) or not name:
                raise ValueError("name")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            else:
                json.loads(args)
        except Exception:  # noqa: BLE001 - malformed: hand the raw block back as text
            return "content", self.OPEN + body + self.CLOSE
        self.calls += 1
        return "tool_call", {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                             "function": {"name": name, "arguments": args}}

    def _content(self, text, out):
        if not self.content_seen:
            text = text.lstrip()
        if text:
            self.content_seen = True
            out.append(("content", text))

    def push(self, text):
        self.buf += text
        out = []
        while True:
            if self.inside:
                j = self.buf.find(self.CLOSE)
                if j < 0:
                    return out
                out.append(self._call(self.buf[:j]))
                if out[-1][0] == "content":
                    self.content_seen = True
                self.buf, self.inside = self.buf[j + len(self.CLOSE):], False
                continue
            i = self.buf.find(self.OPEN)
            if i >= 0:
                self._content(self.buf[:i].rstrip(), out)          # the separator before a call is not content
                self.buf, self.inside = self.buf[i + len(self.OPEN):], True
                continue
            keep = max((k for k in range(1, len(self.OPEN)) if self.buf.endswith(self.OPEN[:k])), default=0)
            body = self.buf[:len(self.buf) - keep]
            ws = len(body) - len(body.rstrip())                      # may separate content from a coming call
            self._content(body[:len(body) - ws], out)
            self.buf = self.buf[len(body) - ws:]
            return out

    def finish(self):
        out = []
        if self.inside:                                              # cut off inside a block (length / stop)
            kind, val = self._call(self.buf)
            out.append((kind, val) if kind == "tool_call" else ("content", self.OPEN + self.buf))
        elif not self.calls or self.buf.strip():
            self._content(self.buf if self.content_seen else self.buf.strip(), out)
        self.buf, self.inside = "", False
        return out


def oai_error(status, message, kind="invalid_request_error"):
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, "code": status}})


def oai_model_id():
    b = engine.backend if engine else None
    return f"littlebit-{b.name if b else ARGS.backend}"


def oai_to_chat(o: OAIChatRequest) -> ChatRequest:
    if o.n != 1:
        raise ValueError("only n = 1 is supported")
    think = o.enable_thinking
    if think is None:
        think = bool((o.chat_template_kwargs or {}).get("enable_thinking", False))
    # Qwen3 recommended presets (the web UI's): thinking T 0.6 / p 0.95, else T 0.7 / p 0.8; top-k 20
    t, p, k, rep, mx = (0.6, 0.95, 20, 1.0, 1536) if think else (0.7, 0.8, 20, 1.05, 1024)
    msgs = []
    for m in o.messages:
        c = m.content
        if isinstance(c, list):
            c = "".join(part.get("text", "") for part in c if part.get("type", "text") == "text")
        role = "system" if m.role == "developer" else m.role
        extra = m.model_extra or {}
        calls = extra.get("tool_calls") if role == "assistant" else None
        if calls:
            fixed = []
            for tc in calls:
                f = dict(tc.get("function") or {})
                if not isinstance(f.get("arguments", "{}"), str):
                    f["arguments"] = json.dumps(f["arguments"], ensure_ascii=False)
                fixed.append({"id": tc.get("id"), "type": "function", "function": f})
            calls = fixed
        rc = extra.get("reasoning_content")
        msgs.append(Message(role=role, content=c or "", tool_calls=calls or None,
                            tool_call_id=extra.get("tool_call_id"), name=extra.get("name"),
                            reasoning_content=rc if isinstance(rc, str) else None))
    stop = [o.stop] if isinstance(o.stop, str) else (o.stop or None)
    if stop and len(stop) > 4:
        raise ValueError("at most 4 stop sequences")
    tools, force, _ = oai_tools(o)
    return ChatRequest(messages=msgs, tools=tools, tool_force=force, thinking=think,
                       temperature=t if o.temperature is None else o.temperature,
                       top_p=p if o.top_p is None else o.top_p, top_k=k if o.top_k is None else o.top_k,
                       repetition_penalty=rep if o.repetition_penalty is None else o.repetition_penalty,
                       max_new_tokens=o.max_completion_tokens or o.max_tokens or mx, seed=o.seed, stop=stop,
                       logprobs=o.logprobs, top_logprobs=(o.top_logprobs or 0) if o.logprobs else 0,
                       max_thinking_tokens=o.max_thinking_tokens, speculative=o.speculative)


def oai_logprob(ev):
    def item(tok, lp):
        return {"token": tok, "logprob": lp, "bytes": list(tok.encode("utf-8"))}
    d = item(ev["token"], ev["logprob"])
    d["top_logprobs"] = [item(t, lp) for _, t, lp in ev["top"]]
    return d


FINISH = {"stop": "stop", "length": "length", "context": "length", "cancelled": "stop"}


def oai_usage(done):
    pt, ct = done.get("prompt_tokens", 0), done.get("tokens", 0)
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
            "prompt_tokens_details": {"cached_tokens": done.get("reused_tokens", 0)},
            "completion_tokens_details": {"reasoning_tokens": done.get("thinking_tokens", 0)}}


@app.get("/v1/models")
async def oai_models():
    return {"object": "list", "data": [{"id": oai_model_id(), "object": "model", "created": SERVER_T0,
                                        "owned_by": "littlebit"}]}


@app.post("/v1/chat/completions")
async def oai_chat(o: OAIChatRequest):
    try:
        req = oai_to_chat(o)
        parse_tools = oai_tools(o)[2]
        queue, cancel = start_generation(req)
    except ValueError as e:
        return oai_error(400, str(e))
    except HTTPException as e:
        return oai_error(e.status_code, e.detail, "server_busy" if e.status_code == 409 else "server_error")
    cid, created, model = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time()), o.model or oai_model_id()

    def finish_reason(done, n_calls):
        f = FINISH.get(done["finish_reason"], "stop")
        return "tool_calls" if n_calls and done["finish_reason"] == "stop" else f

    if not o.stream:
        answer, reasoning, lps, done, err = [], [], [], None, None
        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                kind = ev["type"]
                if kind == "delta":
                    (answer if ev["channel"] == "answer" else reasoning).append(ev["text"])
                elif kind == "logprob" and ev["channel"] == "answer":
                    lps.append(oai_logprob(ev))
                elif kind == "done":
                    done = ev
                elif kind == "error":
                    err = ev
        finally:
            cancel.set()
        if err is not None:
            return oai_error(err.get("status", 500), err["message"])
        msg = {"role": "assistant", "content": "".join(answer).lstrip("\n")}
        calls = []
        if parse_tools:
            p = ToolCallParser()
            parts = p.push(msg["content"]) + p.finish()
            calls = [v for k, v in parts if k == "tool_call"]
            text = "".join(v for k, v in parts if k == "content")
            msg["content"] = text if (text or not calls) else None
            if calls:
                msg["tool_calls"] = calls
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning).strip("\n")
        return {"id": cid, "object": "chat.completion", "created": created, "model": model,
                "choices": [{"index": 0, "message": msg, "logprobs": {"content": lps} if o.logprobs else None,
                             "finish_reason": finish_reason(done, len(calls))}],
                "usage": oai_usage(done)}

    def chunk(delta, finish=None, logprobs=None, **extra):
        c = {"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish}
        return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                      "model": model, "choices": [c], **extra}, ensure_ascii=False) + "\n\n"

    async def events():
        pending, started = [], False                 # answer logprobs not yet attached; leading newlines stripped
        parser, n_calls = (ToolCallParser() if parse_tools else None), 0

        def parsed(parts):
            nonlocal pending, n_calls
            for k, v in parts:
                if k == "content":
                    yield chunk({"content": v}, logprobs={"content": pending} if o.logprobs else None)
                    pending = []
                else:
                    yield chunk({"tool_calls": [{"index": n_calls, **v}]})
                    n_calls += 1
        try:
            yield chunk({"role": "assistant", "content": ""})
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                kind = ev["type"]
                if kind == "logprob" and ev["channel"] == "answer":
                    pending.append(oai_logprob(ev))
                elif kind == "delta" and ev["channel"] == "think":
                    yield chunk({"reasoning_content": ev["text"]})
                elif kind == "delta" and parser is not None:
                    for c in parsed(parser.push(ev["text"])):
                        yield c
                elif kind == "delta":
                    text = ev["text"] if started else ev["text"].lstrip("\n")
                    if text:
                        started = True
                        yield chunk({"content": text}, logprobs={"content": pending} if o.logprobs else None)
                        pending = []
                elif kind == "done":
                    if parser is not None:
                        for c in parsed(parser.finish()):
                            yield c
                    yield chunk({}, finish_reason(ev, n_calls),
                                logprobs={"content": pending} if (o.logprobs and pending) else None)
                    if (o.stream_options or {}).get("include_usage"):
                        yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                                     "model": model, "choices": [], "usage": oai_usage(ev)}) + "\n\n"
                elif kind == "error":
                    yield "data: " + json.dumps({"error": {"message": ev["message"], "type": "server_error",
                                                           "code": ev.get("status", 500)}}) + "\n\n"
            yield "data: [DONE]\n\n"
        finally:
            cancel.set()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/stop")
async def api_stop():
    engine.cancel.set()
    return {"stopping": engine.busy}


@app.post("/api/reset")
async def api_reset():
    engine.cached = [] if not engine.busy else engine.cached
    return {"cached_tokens": len(engine.cached)}


@app.post("/api/backend")
async def api_backend(req: BackendRequest):
    if req.name not in ("stage4", "littlebit"):
        raise HTTPException(400, "unknown backend")
    if engine.busy or engine.status != "ready":
        raise HTTPException(409, f"busy ({engine.status})")
    if engine.backend and engine.backend.name == req.name:
        return await api_info()
    engine.busy = True
    try:
        await asyncio.get_running_loop().run_in_executor(engine.pool, engine.load, req.name)
    except Exception as e:
        traceback.print_exc()
        engine.status = "ready" if engine.backend else "error"
        if engine.backend is None:                # fall back to Stage 4 so the server stays usable
            await asyncio.get_running_loop().run_in_executor(engine.pool, engine.load, "stage4")
        raise HTTPException(500, f"could not load {req.name}: {type(e).__name__}: {e}")
    finally:
        engine.busy = False
    return await api_info()


def main():
    global ARGS
    console_utf8()
    ap = argparse.ArgumentParser(description="Little Bit chat server")
    ap.add_argument("--backend", default="stage4", choices=["stage4", "littlebit"])
    ap.add_argument("--checkpoint-dir", default="./qwen3-8b-nf4-hadamard")
    ap.add_argument("--max-ctx", "--max-cache-len", dest="max_cache_len", type=int, default=None,
                    help="Stage 4 context, multiple of 64, <= 32768 (default 16384 with --kv-offload pinned, 2560 with none)")
    ap.add_argument("--kv-offload", choices=["pinned", "none"], default=None,
                    help="Q8 KV cache in pinned host RAM streamed per layer (default) or all on the GPU")
    ap.add_argument("--overlap-rows", type=int, default=16384,
                    help="head / GPU overlap: next decode step launched on the argmax of the first N frequency-ordered "
                         "scout rows (bit-identical; default 16384)")
    ap.add_argument("--no-overlap", action="store_true", help="no head / GPU overlap (A/B)")
    from run_qwen3_nf4 import DEFAULT_SPECULATIVE, SPEC_K
    ap.add_argument("--speculative", dest="speculative", action="store_true", default=DEFAULT_SPECULATIVE,
                    help=f"prompt-lookup speculative decoding: n-gram drafts of {SPEC_K} tokens verified in one "
                         f"M = {SPEC_K + 1} replay, bit-identical (default {'on' if DEFAULT_SPECULATIVE else 'off'}; "
                         f"per request: \"speculative\": false)")
    ap.add_argument("--no-speculative", dest="speculative", action="store_false", help="plain one-token decode (A/B)")
    ap.add_argument("--prefill-attn", choices=["flash", "fp32"], default="flash",
                    help="Q8 prefill attention beyond 1,024 keys: fused fp16 memory-efficient SDPA (default) or fp32")
    ap.add_argument("--vram-budget-mib", type=int, default=None,
                    help="--kv-offload pinned: target peak dedicated VRAM filled by the GPU KV pool (default 3835)")
    ap.add_argument("--kv-ring", type=int, default=None,
                    help="--kv-offload pinned: rotating GPU KV slots of the decode graph (default 3)")
    ap.add_argument("--attn-grid", choices=["live", "full"], default=None,
                    help="Q8 decode attention grid: live length (default) or full --max-ctx (A/B)")
    ap.add_argument("--prefix-cache-dir", default=os.path.join(_DIR, "kv_cache"),
                    help="persistent prefix KV cache folder (gitignored kv_cache/)")
    ap.add_argument("--prefix-cache-gb", type=float, default=4.0, help="disk cap of the prefix KV cache (LRU)")
    ap.add_argument("--prefix-ram-gb", type=float, default=1.0, help="RAM tier of the prefix KV cache (LRU)")
    ap.add_argument("--prefix-min-tokens", type=int, default=1024, help="cache conversations of at least N tokens")
    ap.add_argument("--no-prefix-cache", action="store_true", help="no persistent prefix KV cache")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ARGS = ap.parse_args()
    uvicorn.run(app, host=ARGS.host, port=ARGS.port, log_level="warning")


if __name__ == "__main__":
    main()
