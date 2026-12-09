"""
server_littlebit.py - Little Bit web chat server (Phase 3). Default backend: Stage 4 Qwen3-8B
(./qwen3-8b-nf4-hadamard: randomized Hadamard + NF4 G128, Q8 KV cache in pinned host RAM with 16,384 tokens of
context (--kv-offload none: all on the GPU, 2,560), tensor-core prefill, CUDA-graph decode, certified two-stage CPU lm_head: greedy / top-k sampling bit-identical to the FP16 head). Fallback: the legacy LittleBit 0.55 bpw model
(littlebit_legacy.py), switchable from the UI (full unload + load, one model on the GPU at a time).

Endpoints
  GET  /              chat UI (web/index.html)
  GET  /api/info      backend, context capacity, VRAM, available backends
  POST /api/chat      {messages: [{role, content}], thinking, temperature, top_p, top_k, repetition_penalty,
                      max_new_tokens, seed?} -> text/event-stream of JSON events:
                        meta    prompt/reused/prefilled tokens, messages trimmed to fit, effective max_new_tokens
                        prefill prefill_ms, prefill_tok_s
                        delta   {channel: "think" | "answer", text}   (whole characters only, see text_stream.py)
                        stats   tokens, decode_tok_s, context_used / capacity, VRAM peak (every ~0.4 s)
                        done    finish_reason (stop | length | context | cancelled), final stats, answer, reasoning
                        error   message
  POST /api/stop      cancel the running generation (also happens when the client disconnects)
  POST /api/backend   {name: "stage4" | "littlebit"} switch models
  POST /api/reset     forget the cached conversation prefix

Conversation state lives in the browser; every request carries the whole message list. The server renders it with
the Qwen3 chat template (enable_thinking from the toggle; earlier turns' <think> blocks are dropped by the template),
drops the oldest exchanges until prompt + max_new_tokens fits the context window (reported to the UI), and reuses
the KV cache of the longest token prefix shared with the previous request (exact: KV at a position depends only on
the tokens up to it), so a new turn only prefills the new tokens. All GPU work runs on one worker thread.

Run:  .\\run_with_msvc.bat server_littlebit.py [--backend stage4|littlebit] [--port 8000] [--max-ctx 16384]
                                          [--kv-offload pinned|none]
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
from typing import List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from text_stream import TokenTextStream, console_utf8  # noqa: E402
from cpu_lm_head_ops import topk_canonical  # noqa: E402

UI_FILE = os.path.join(_DIR, "web", "index.html")
MIB = 1024 ** 2
MIN_REPLY_TOKENS = 32
STATS_EVERY_S = 0.4


# ----------------------------------------------------------------------------------------------- backends
class Stage4Backend:
    name = "stage4"
    label = "Qwen3-8B Stage 4 (Hadamard + NF4 G128)"
    reuse = True                                   # NF4Decoder.prefill(start=...) continues a cached prefix

    def __init__(self, checkpoint_dir, max_cache_len=None, kv_offload=None, overlap_rows=None):
        self.ckpt, self.req_len, self.kv_offload, self.overlap_rows = checkpoint_dir, max_cache_len, kv_offload, overlap_rows

    @staticmethod
    def available(checkpoint_dir):
        return os.path.exists(os.path.join(checkpoint_dir, "model.safetensors.index.json"))

    def load(self):
        from run_qwen3_nf4 import build_decoder, load_nf4_model
        self.model, self.tokenizer = load_nf4_model(self.ckpt)
        self.decoder = build_decoder(self.model, self.req_len, cuda_graph=True, kv_dtype="q8",
                                     kv_offload=self.kv_offload, overlap_rows=self.overlap_rows)
        self.capacity = self.decoder.capacity
        self.decoder.prefill(torch.arange(1000, 1040).view(1, -1))       # warm-up: tensor-core prefill path
        where = (f"pinned RAM {self.decoder.host_bytes / MIB:,.0f} MiB" if self.decoder.offload else "on the GPU")
        self.detail = (f"Q8 KV cache {self.capacity} ({where}) · tensor-core prefill · CUDA-graph decode · "
                       f"certified CPU lm_head" + (" overlapped with the GPU" if self.decoder.overlap_rows > 0 else ""))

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
        self.decoder.free()
        self.decoder = self.model = None


def make_backend(name, args):
    if name == "stage4":
        return Stage4Backend(args.checkpoint_dir, args.max_cache_len, args.kv_offload,
                             0 if getattr(args, "no_overlap", False) else getattr(args, "overlap_rows", None))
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
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]
    thinking: bool = False
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.8, gt=0.0, le=1.0)
    top_k: int = Field(20, ge=0)
    repetition_penalty: float = Field(1.05, ge=1.0, le=2.0)
    max_new_tokens: int = Field(1024, ge=1)
    seed: Optional[int] = None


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
                "kv_tokens": getattr(b, "kv_tokens", None) if b else None,
                "vram_allocated_mib": round(torch.cuda.memory_allocated() / MIB),
                "vram_device_used_mib": used, "vram_total_mib": total,
                "backends": backend_choices(self.args)}

    def build_prompt(self, req):
        """Qwen3 chat template; drops the oldest exchanges until prompt + max_new_tokens fits the context window.
        Returns (ids, messages_dropped, max_new_tokens)."""
        tok, cap = self.backend.tokenizer, self.backend.capacity
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        if not msgs or msgs[-1]["role"] != "user":
            raise ValueError("the last message must be from the user")
        if any(m["role"] not in ("system", "user", "assistant") for m in msgs):
            raise ValueError("roles must be system / user / assistant")
        system = msgs[:1] if msgs[0]["role"] == "system" else []
        convo = msgs[len(system):]
        want = min(req.max_new_tokens, cap)
        dropped = 0
        while True:
            text = tok.apply_chat_template(system + convo, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=req.thinking)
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
        ids, dropped, max_new = self.build_prompt(req)
        cap = b.capacity
        start = 0
        if b.reuse and self.cached:
            n = min(len(self.cached), len(ids))
            lcp = next((i for i in range(n) if self.cached[i] != ids[i]), n)
            start = min(lcp, len(ids) - 1)               # at least one position must run to produce logits
        emit({"type": "meta", "prompt_tokens": len(ids), "reused_tokens": start, "prefill_tokens": len(ids) - start,
              "messages_dropped": dropped, "max_new_tokens": max_new, "capacity": cap, "thinking": req.thinking})
        torch.cuda.reset_peak_memory_stats()
        seen_cpu = None                                  # the head's copy of `seen` (certification under the penalty)
        if hasattr(b, "set_sampling"):
            seen_cpu = torch.zeros(b.vocab_size, dtype=torch.bool)
            seen_cpu[torch.tensor(ids)] = True
            b.set_sampling(req, seen_cpu)
        t0 = time.perf_counter()
        self.cached = []                                 # invalid until the prefill completes
        logits = b.prefill(ids, start)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        self.cached = list(ids)
        emit({"type": "prefill", "prefill_ms": round(prefill_s * 1000, 1),
              "prefill_tok_s": round((len(ids) - start) / max(prefill_s, 1e-6), 1)})

        gen = torch.Generator(device=logits.device)
        gen.manual_seed(req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "little"))
        seen = torch.zeros(1, logits.shape[-1], dtype=torch.bool, device=logits.device)
        seen[0, torch.tensor(ids, device=logits.device)] = True
        channel, stream = "answer", TokenTextStream(b.tokenizer)
        parts = {"think": [], "answer": []}

        def out(text):
            if text:
                parts[channel].append(text)
                emit({"type": "delta", "channel": channel, "text": text})

        def stats(final=False):
            el = time.perf_counter() - t_dec
            return {"type": "done" if final else "stats", "tokens": n,
                    "decode_tok_s": round(steps / el, 2) if steps and el > 0 else None,
                    "context_used": len(self.cached), "capacity": cap,
                    "vram_peak_mib": round(torch.cuda.max_memory_allocated() / MIB),
                    "vram_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB)}

        n = steps = 0
        finish = "length"
        spec0 = b.spec_stats() if hasattr(b, "spec_stats") else None
        t_dec = last = time.perf_counter()
        while True:
            if cancel.is_set():
                finish = "cancelled"
                break
            tok_id = sample(logits, seen, req, gen)
            if tok_id in self.stop_ids:
                finish = "stop"
                break
            n += 1
            seen[0, tok_id] = True
            if seen_cpu is not None:
                seen_cpu[tok_id] = True
            if tok_id in (self.think_open, self.think_close):
                out(stream.flush())
                channel, stream = ("think" if tok_id == self.think_open else "answer"), TokenTextStream(b.tokenizer)
            else:
                out(stream.push(tok_id))
            if n >= max_new:
                finish = "length" if max_new == min(req.max_new_tokens, cap) else "context"
                break
            logits = b.step(tok_id)
            self.cached.append(tok_id)
            steps += 1
            if time.perf_counter() - last >= STATS_EVERY_S:
                last = time.perf_counter()
                emit(stats())
        out(stream.flush())
        if hasattr(b, "end_turn"):
            b.end_turn()                                 # no speculative token stays behind
        torch.cuda.synchronize()
        done = stats(final=True)
        answer, reasoning = "".join(parts["answer"]), "".join(parts["think"])
        done.update(finish_reason=finish, answer=answer.lstrip("\n"), reasoning=reasoning.strip("\n"),
                    prefill_ms=round(prefill_s * 1000, 1))
        emit(done)
        ov = ""
        if spec0 is not None:
            s1 = b.spec_stats()
            hits, miss = s1["hits"] - spec0["hits"], s1["misses"] - spec0["misses"]
            ov = f" | overlap hits {hits}/{hits + miss}"
        print(f"[chat] {b.name} | prompt {len(ids)} tok (reused {start}, prefilled {len(ids) - start} in "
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


@app.post("/api/chat")
async def api_chat(req: ChatRequest):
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
            emit({"type": "error", "message": str(e)})
        except Exception as e:                                   # keep the server alive; report to the UI
            traceback.print_exc()
            engine.cached = []
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            engine.busy = False
            emit(None)

    loop.run_in_executor(engine.pool, work)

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
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ARGS = ap.parse_args()
    uvicorn.run(app, host=ARGS.host, port=ARGS.port, log_level="warning")


if __name__ == "__main__":
    main()
