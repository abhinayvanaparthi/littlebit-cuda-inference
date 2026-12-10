"""
test_openai_api.py - checks the OpenAI-compatible API, the thinking budget and the persistent prefix KV cache of a
RUNNING server_littlebit.py (default http://127.0.0.1:8000, Stage 4 backend, default flags):

  [1] GET /v1/models
  [2] POST /v1/chat/completions, non-streaming, greedy: message, finish_reason, usage
  [3] the same request streamed (SSE chunks, role first, [DONE], include_usage): same content as [2]
  [4] stop sequences (non-streaming and streaming): output ends before the stop string, finish_reason stop
  [5] logprobs + top_logprobs (greedy: the chosen token is the top-1 alternative, log-probabilities <= 0)
  [6] seed: two sampled requests with the same seed give the same text
  [7] max_thinking_tokens: reasoning capped at the budget, "</think>" injected, an answer follows; afterwards the
      decoder holds exactly the committed tokens, and a follow-up turn on the reused prefix equals the same turn after
      /api/reset (the injected tokens left the KV cache consistent)
  [8] prefix KV cache: a ~1.6K-token prompt, /api/reset (live cache forgotten), the same prompt again -> restored from
      the prefix cache (usage.prompt_tokens_details.cached_tokens), identical greedy answer
  [9] device VRAM < 3,850 MiB (the pinned GPU KV pool fills --vram-budget-mib 3835; PROJECT_HANDOFF §4n)
Run:  .venv\\Scripts\\python.exe test_openai_api.py [--url http://127.0.0.1:8000]      (~3 min, prints ALL PASS)
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8000"


def http(path, body=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data=data, method=method or ("POST" if body is not None else "GET"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return r.read().decode("utf-8")


def complete(**body):
    return json.loads(http("/v1/chat/completions", body))


def stream(**body):
    body["stream"] = True
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    chunks, done = [], False
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                done = True
                break
            chunks.append(json.loads(line[6:]))
    return chunks, done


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

    def user(text):
        return [{"role": "user", "content": text}]

    m = json.loads(http("/v1/models"))
    mid = m["data"][0]["id"] if m.get("data") else None
    print(f"[1] /v1/models: {mid}")
    check(m.get("object") == "list" and mid and mid.startswith("littlebit-"), "model list")

    q = user("Reply with exactly this sentence: The capital of France is Paris.")
    r = complete(model=mid, messages=q, temperature=0, max_tokens=30)
    c = r["choices"][0]
    u = r["usage"]
    print(f"[2] non-streaming: {c['message']['content']!r} | {c['finish_reason']} | usage {u}")
    check(r["object"] == "chat.completion" and c["message"]["role"] == "assistant" and "Paris" in c["message"]["content"],
          "chat.completion with the answer")
    check(c["finish_reason"] == "stop" and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] > 0,
          "finish_reason + usage")

    chunks, done = stream(model=mid, messages=q, temperature=0, max_tokens=30, stream_options={"include_usage": True})
    text = "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks if ch.get("choices"))
    fin = [ch["choices"][0]["finish_reason"] for ch in chunks if ch.get("choices") and ch["choices"][0]["finish_reason"]]
    usage = [ch["usage"] for ch in chunks if ch.get("usage")]
    print(f"[3] streaming: {len(chunks)} chunks, {text!r}, finish {fin}, usage chunk {bool(usage)}")
    check(done and chunks[0]["choices"][0]["delta"].get("role") == "assistant" and
          all(ch["object"] == "chat.completion.chunk" for ch in chunks), "SSE chunks, role first, [DONE]")
    check(text == c["message"]["content"] and fin == ["stop"], "streamed content == non-streaming content (greedy)")
    check(usage and usage[0]["completion_tokens"] == u["completion_tokens"], "include_usage chunk")

    qs = user("Count from 1 to 20, separated by commas and spaces. Output only the numbers.")
    r = complete(messages=qs, temperature=0, max_tokens=80, stop=[", 6"])
    t4 = r["choices"][0]["message"]["content"]
    chunks, _ = stream(messages=qs, temperature=0, max_tokens=80, stop=", 6")
    t4s = "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks if ch.get("choices"))
    print(f"[4] stop ', 6': {t4!r} (streamed {t4s!r}), {r['choices'][0]['finish_reason']}")
    check(", 6" not in t4 and t4.rstrip().endswith("5") and r["choices"][0]["finish_reason"] == "stop",
          "output ends right before the stop sequence")
    check(t4s == t4, "streaming stop == non-streaming stop")

    r = complete(messages=user("Name three primary colors."), temperature=0, max_tokens=16, logprobs=True,
                 top_logprobs=5)
    lp = r["choices"][0]["logprobs"]["content"]
    good = all(len(x["top_logprobs"]) == 5 and x["logprob"] <= 0 and x["top_logprobs"][0]["token"] == x["token"]
               and abs(x["top_logprobs"][0]["logprob"] - x["logprob"]) < 1e-5 and
               all(a["logprob"] >= b["logprob"] for a, b in zip(x["top_logprobs"], x["top_logprobs"][1:])) for x in lp)
    print(f"[5] logprobs: {len(lp)} tokens, first {lp[0]['token']!r} {lp[0]['logprob']:.4f}, "
          f"top {[(a['token'], round(a['logprob'], 3)) for a in lp[0]['top_logprobs'][:3]]}")
    check(len(lp) >= 3 and good, "top_logprobs: 5 sorted alternatives, greedy token = top-1, logprob <= 0")
    check("".join(x["token"] for x in lp).strip() == r["choices"][0]["message"]["content"].strip(),
          "logprob tokens spell the content")

    qa = user("Write one short sentence about the sea.")
    a1 = complete(messages=qa, temperature=0.9, top_p=0.95, max_tokens=40, seed=7)["choices"][0]["message"]["content"]
    a2 = complete(messages=qa, temperature=0.9, top_p=0.95, max_tokens=40, seed=7)["choices"][0]["message"]["content"]
    print(f"[6] seed 7 twice: {a1!r}")
    check(a1 == a2, "same seed -> same sampled text")

    qt = user("What is 17 * 23? Answer with just the number.")
    r = complete(messages=qt, enable_thinking=True, max_thinking_tokens=48, max_tokens=400, seed=3)
    c = r["choices"][0]
    rt = r["usage"]["completion_tokens_details"]["reasoning_tokens"]
    print(f"[7] thinking budget 48: {rt} reasoning tokens, reasoning {c['message'].get('reasoning_content', '')[:80]!r}..., "
          f"answer {c['message']['content'][:60]!r}, {c['finish_reason']}")
    check(0 < rt <= 48 and c["message"].get("reasoning_content"), "reasoning capped at the budget")
    check(c["message"]["content"].strip() and "think>" not in c["message"]["content"] and c["finish_reason"] == "stop",
          "</think> injected, then an answer")
    info = json.loads(http("/api/info"))
    check(info["kv_tokens"] == info["cached_tokens"], f"decoder holds the committed tokens ({info['kv_tokens']})")
    hist = qt + [{"role": "assistant", "content": c["message"]["content"]},
                 {"role": "user", "content": "Now double that number. Answer with just the number."}]
    r1 = complete(messages=hist, temperature=0, max_tokens=20)
    http("/api/reset", {})
    r2 = complete(messages=hist, temperature=0, max_tokens=20)
    print(f"[7] follow-up: reused {r1['usage']['prompt_tokens_details']['cached_tokens']} -> "
          f"{r1['choices'][0]['message']['content']!r}; after reset -> {r2['choices'][0]['message']['content']!r}")
    check(r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"],
          "follow-up identical with and without prefix reuse (KV consistent)")

    lines = [f"Item {i}: a {['red', 'green', 'blue', 'amber'][i % 4]} box holding {i * 7} marbles was stored on shelf "
             f"{i % 9} in room {100 + i}." for i in range(1, 70)]
    ql = [{"role": "system", "content": "You answer questions about the inventory below.\n" + "\n".join(lines)},
          {"role": "user", "content": "How many marbles are in the box of item 41? Answer with just the number."}]
    r1 = complete(messages=ql, temperature=0, max_tokens=12)
    http("/api/reset", {})
    r2 = complete(messages=ql, temperature=0, max_tokens=12)
    p1, p2 = r1["usage"], r2["usage"]
    print(f"[8] prefix cache: prompt {p1['prompt_tokens']} tok; first reused {p1['prompt_tokens_details']['cached_tokens']}"
          f" -> {r1['choices'][0]['message']['content']!r}; after reset reused "
          f"{p2['prompt_tokens_details']['cached_tokens']} -> {r2['choices'][0]['message']['content']!r}")
    check(p1["prompt_tokens"] >= 1024 and p2["prompt_tokens_details"]["cached_tokens"] >= p2["prompt_tokens"] - 1,
          "second request restored the prompt from the prefix cache")
    check(r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"],
          "identical greedy answer after the restore")

    info = json.loads(http("/api/info"))
    print(f"[9] device VRAM {info['vram_device_used_mib']} MiB; {info['detail']}")
    check(info["vram_device_used_mib"] is None or info["vram_device_used_mib"] < 3850, "device VRAM < 3,850 MiB")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
