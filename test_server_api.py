"""
test_server_api.py - end-to-end API checks of a running server_littlebit.py (start it first; ~1-3 min of generation).
  1. /api/info and GET / (UI served)
  2. streamed non-thinking turn: deltas arrive incrementally, text is clean UTF-8 (no U+FFFD), done + stats
  3. second turn with history: KV prefix reuse (reused_tokens > 0, only the new tokens prefilled)
  4. prefix reuse is exact: greedy turn 2 with reuse == greedy turn 2 after /api/reset (fresh prefill)
  5. thinking mode: <think> streamed on the "think" channel, then an answer
  6. trimming: an oversize history drops the oldest messages so prompt + max_new_tokens <= capacity
  7. /api/stop mid-generation -> finish_reason "cancelled"; a concurrent request gets HTTP 409
Run:  .venv\\Scripts\\python.exe test_server_api.py [--url http://127.0.0.1:8000]
"""
import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8000"


def get(path):
    with urllib.request.urlopen(URL + path, timeout=30) as r:
        return r.read().decode("utf-8"), r.headers.get("content-type")


def post(path, body=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def chat(messages, on_event=None, **kw):
    """Returns (events, arrival_times). Streams the SSE response line by line."""
    body = {"messages": messages, **kw}
    req = urllib.request.Request(URL + "/api/chat", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    events, times = [], []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8").rstrip("\n")
            if line.startswith("data: "):
                ev = json.loads(line[6:])
                events.append(ev)
                times.append(time.perf_counter())
                if on_event:
                    on_event(ev)
    return events, times


def summary(events):
    meta = next(e for e in events if e["type"] == "meta")
    pre = next(e for e in events if e["type"] == "prefill")
    done = next(e for e in events if e["type"] == "done")
    think = "".join(e["text"] for e in events if e["type"] == "delta" and e["channel"] == "think")
    ans = "".join(e["text"] for e in events if e["type"] == "delta" and e["channel"] == "answer")
    return meta, pre, done, think, ans


def main():
    global URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    URL = ap.parse_args().url
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(("  PASS " if cond else "  FAIL ") + msg, flush=True)

    info = json.loads(get("/api/info")[0])
    html, ctype = get("/")
    print(f"[1] backend {info['backend']} | {info['detail']} | capacity {info['capacity']} | "
          f"VRAM allocated {info['vram_allocated_mib']} MiB, device {info['vram_device_used_mib']} MiB")
    check(info["status"] == "ready" and info["backend"] == "stage4" and info["capacity"] == 16384
          and "pinned RAM" in info["detail"], "Stage 4 ready, 16,384 ctx (pinned-RAM Q8 KV cache)")
    check("text/html" in ctype and "Thinking mode" in html, "UI served at /")

    q1 = "In two sentences, what is a GPU good for? End with one fitting emoji."
    ev, ts = chat([{"role": "user", "content": q1}], temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05,
                  max_new_tokens=120, seed=1)
    meta, pre, done, think, a1 = summary(ev)
    deltas = [t for e, t in zip(ev, ts) if e["type"] == "delta"]
    print(f"[2] {meta['prompt_tokens']} prompt tok, prefill {pre['prefill_ms']} ms; {done['tokens']} tok at "
          f"{done['decode_tok_s']} tok/s, {len(deltas)} deltas over {deltas[-1] - deltas[0]:.1f}s; peak VRAM "
          f"{done['vram_peak_mib']} MiB; {done['finish_reason']}\n    A: {a1!r}")
    check(len(deltas) >= 10 and deltas[-1] - deltas[0] > 1.0, "tokens streamed incrementally")
    check("�" not in a1 and a1.strip() == done["answer"].strip(), "clean UTF-8, deltas == final answer")
    check(any(e["type"] == "stats" for e in ev), "live stats events")
    check(done["decode_tok_s"] and done["decode_tok_s"] > 15, f"decode speed {done['decode_tok_s']} tok/s")

    hist = [{"role": "user", "content": q1}, {"role": "assistant", "content": done["answer"]},
            {"role": "user", "content": "Now say the same thing about a CPU, in one sentence."}]
    ev2, _ = chat(hist, temperature=0, max_new_tokens=60, repetition_penalty=1.0)
    meta2, pre2, done2, _, a2 = summary(ev2)
    print(f"[3] turn 2: prompt {meta2['prompt_tokens']} tok, reused {meta2['reused_tokens']}, prefilled "
          f"{meta2['prefill_tokens']} in {pre2['prefill_ms']} ms\n    A: {a2!r}")
    check(meta2["reused_tokens"] > meta["prompt_tokens"] // 2, "KV prefix reused across turns")
    inf = json.loads(get("/api/info")[0])
    check(inf.get("kv_tokens") == inf["cached_tokens"] > 0,
          f"decoder holds exactly the committed tokens ({inf.get('kv_tokens')} == {inf['cached_tokens']}, "
          f"no speculative token left behind)")

    post("/api/reset")
    ev3, _ = chat(hist, temperature=0, max_new_tokens=60, repetition_penalty=1.0)
    meta3, pre3, done3, _, a3 = summary(ev3)
    print(f"[4] after /api/reset: reused {meta3['reused_tokens']}, prefilled {meta3['prefill_tokens']} in "
          f"{pre3['prefill_ms']} ms")
    check(meta3["reused_tokens"] == 0, "reset forces a full prefill")
    check(a3 == a2, "greedy reply identical with and without prefix reuse")

    ev4, _ = chat([{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], thinking=True,
                  temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.0, max_new_tokens=1536, seed=3)
    meta4, pre4, done4, th4, a4 = summary(ev4)
    print(f"[5] thinking: {len(th4)} reasoning chars, {done4['tokens']} tok at {done4['decode_tok_s']} tok/s, "
          f"{done4['finish_reason']}\n    reasoning: {th4[:160]!r}...\n    A: {a4.strip()!r}")
    check(len(th4) > 20 and "391" in a4 and "<think>" not in a4, "reasoning on the think channel, answer 391")

    filler = ("Background notes: " + "the quick brown fox jumps over the lazy dog; " * 60).strip()
    long_hist = []
    for i in range(4):
        long_hist += [{"role": "user", "content": f"Note {i}: {filler}"}, {"role": "assistant", "content": f"Noted {i}."}]
    long_hist.append({"role": "user", "content": "Reply with the single word OK."})
    # ~2.4K prompt tokens + a reply budget of capacity - 1000 cannot fit: the oldest notes must go
    ev5, _ = chat(long_hist, temperature=0, max_new_tokens=info["capacity"] - 1000)
    meta5, _, done5, _, a5 = summary(ev5)
    print(f"[6] oversize history: dropped {meta5['messages_dropped']} msgs, prompt {meta5['prompt_tokens']} + max new "
          f"{meta5['max_new_tokens']} <= {meta5['capacity']}; A: {a5.strip()!r}")
    check(meta5["messages_dropped"] > 0 and meta5["prompt_tokens"] + meta5["max_new_tokens"] <= meta5["capacity"],
          "oldest turns trimmed to fit")

    got = {}

    def stopper(ev):
        if ev["type"] == "delta" and "stop" not in got:
            got["stop"] = True
            try:
                chat([{"role": "user", "content": "hi"}], max_new_tokens=5)
                got["concurrent"] = "accepted"
            except urllib.error.HTTPError as e:
                got["concurrent"] = e.code
            threading.Timer(1.0, lambda: post("/api/stop")).start()
    ev6, _ = chat([{"role": "user", "content": "Count from 1 to 300, separated by commas."}], max_new_tokens=900,
                  temperature=0, on_event=stopper)
    done6 = next(e for e in ev6 if e["type"] == "done")
    print(f"[7] stop: {done6['finish_reason']} after {done6['tokens']} tokens; concurrent request -> {got.get('concurrent')}")
    check(done6["finish_reason"] == "cancelled" and done6["tokens"] < 200, "stop ends the generation")
    check(got.get("concurrent") == 409, "concurrent request rejected with 409")
    info = json.loads(get("/api/info")[0])
    check(info["status"] == "ready" and not info["busy"], "server idle and healthy afterwards")
    check(info.get("kv_tokens") == info["cached_tokens"], "cancelled turn: decoder seq_len == committed tokens")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
