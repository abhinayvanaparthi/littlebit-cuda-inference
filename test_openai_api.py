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
  [10] tool calling: (a) a get_weather call, non-streaming and streamed (valid JSON arguments, no leaked tag,
       finish_reason tool_calls); (b) 2-turn agent loop: turn 2 (assistant tool_calls + tool result) reuses turn 1's
       prompt KV, answers from the result, equals the same turn after /api/reset; a renamed tool re-prefills and calls
       the new name; (c) tool_choice {function} forces that call; tool_choice none + max_thinking_tokens
  [11] device VRAM < 3,850 MiB (the pinned GPU KV pool fills --vram-budget-mib 3835; PROJECT_HANDOFF §4n)
Run:  .venv\\Scripts\\python.exe test_openai_api.py [--url http://127.0.0.1:8000]      (~4 min, prints ALL PASS)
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

    # ---- native tool calling (Qwen3 <tool_call> blocks -> OpenAI tool_calls)
    tools = [{"type": "function", "function": {
                "name": "get_weather", "description": "Get the current weather for a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                               "required": ["city"]}}},
             {"type": "function", "function": {
                "name": "read_file", "description": "Read a text file from the workspace.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    qw = [{"role": "system", "content": "You are a helpful assistant. Use the tools when they help."},
          {"role": "user", "content": "What is the weather in Paris right now?"}]
    r = complete(messages=qw, tools=tools, temperature=0, max_tokens=200)
    c = r["choices"][0]
    calls = c["message"].get("tool_calls") or []
    args = [json.loads(x["function"]["arguments"]) for x in calls]
    print(f"[10a] tool call: {[(x['function']['name'], x['function']['arguments']) for x in calls]}, content "
          f"{c['message']['content']!r}, {c['finish_reason']}")
    check(len(calls) >= 1 and calls[0]["function"]["name"] == "get_weather" and "paris" in args[0].get("city", "").lower()
          and calls[0]["id"].startswith("call_") and calls[0]["type"] == "function", "non-streaming tool call, JSON args")
    check(c["finish_reason"] == "tool_calls" and "tool_call" not in (c["message"]["content"] or ""),
          "finish_reason tool_calls, no tag in content")
    chunks, done = stream(messages=qw, tools=tools, temperature=0, max_tokens=200)
    scont = "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks if ch.get("choices"))
    scalls = [tc for ch in chunks if ch.get("choices") for tc in ch["choices"][0]["delta"].get("tool_calls") or []]
    sfin = [ch["choices"][0]["finish_reason"] for ch in chunks if ch.get("choices") and ch["choices"][0]["finish_reason"]]
    print(f"[10a] streamed: {len(chunks)} chunks, content {scont!r}, calls "
          f"{[(x['index'], x['function']['name'], x['function']['arguments']) for x in scalls]}, finish {sfin}")
    check(done and sfin == ["tool_calls"] and "<" not in scont and
          [(x["function"]["name"], x["function"]["arguments"]) for x in scalls] ==
          [(x["function"]["name"], x["function"]["arguments"]) for x in calls] and
          [x["index"] for x in scalls] == list(range(len(scalls))), "streamed tool calls == non-streaming, no leaked tag")

    # 2-turn agent loop: turn 2 reuses the KV of turn 1's prompt (system + tools + user)
    p1 = r["usage"]["prompt_tokens"]
    hist = qw + [{"role": "assistant", "content": None, "tool_calls": calls[:1]},
                 {"role": "tool", "tool_call_id": calls[0]["id"] if calls else "call_0", "name": "get_weather",
                  "content": json.dumps({"city": "Paris", "temperature_c": 18, "sky": "light rain"})}]
    r2 = complete(messages=hist, tools=tools, temperature=0, max_tokens=120)
    c2, u2 = r2["choices"][0], r2["usage"]
    http("/api/reset", {})
    r3 = complete(messages=hist, tools=tools, temperature=0, max_tokens=120)
    print(f"[10b] turn 2: prompt {u2['prompt_tokens']} tok, reused {u2['prompt_tokens_details']['cached_tokens']} "
          f"(turn 1 prompt {p1}) -> {c2['message']['content']!r}, {c2['finish_reason']}")
    check(u2["prompt_tokens_details"]["cached_tokens"] >= p1 - 8, "turn 2 hit the KV of turn 1's prompt")
    check("18" in (c2["message"]["content"] or "") and c2["finish_reason"] == "stop" and not c2["message"].get("tool_calls"),
          "turn 2 answers from the tool result")
    check(c2["message"]["content"] == r3["choices"][0]["message"]["content"], "turn 2 identical without prefix reuse")
    renamed = [dict(tools[0], function=dict(tools[0]["function"], name="weather_now")), tools[1]]
    r4 = complete(messages=qw, tools=renamed, temperature=0, max_tokens=200)
    c4 = r4["choices"][0]
    print(f"[10b] changed schema: reused {r4['usage']['prompt_tokens_details']['cached_tokens']} of "
          f"{r4['usage']['prompt_tokens']} -> {[x['function']['name'] for x in c4['message'].get('tool_calls') or []]}")
    check(r4["usage"]["prompt_tokens_details"]["cached_tokens"] < r4["usage"]["prompt_tokens"] - 50 and
          [x["function"]["name"] for x in c4["message"].get("tool_calls") or []][:1] == ["weather_now"],
          "a changed tool schema re-prefills from the change and calls the new name")

    # tool_choice: named function forces a call; none + thinking budget = plain reasoning + answer
    r5 = complete(messages=[{"role": "user", "content": "Show me what is in notes.txt."}], tools=tools,
                  tool_choice={"type": "function", "function": {"name": "read_file"}}, temperature=0, max_tokens=80)
    c5 = r5["choices"][0]
    calls5 = c5["message"].get("tool_calls") or []
    print(f"[10c] forced read_file: {[(x['function']['name'], x['function']['arguments']) for x in calls5]}, {c5['finish_reason']}")
    check(calls5 and calls5[0]["function"]["name"] == "read_file" and "path" in json.loads(calls5[0]["function"]["arguments"])
          and c5["finish_reason"] == "tool_calls", "tool_choice {function: read_file} -> that call")
    r6 = complete(messages=qw, tools=tools, tool_choice="none", enable_thinking=True, max_thinking_tokens=32,
                  max_tokens=200, seed=5)
    c6 = r6["choices"][0]
    rt6 = r6["usage"]["completion_tokens_details"]["reasoning_tokens"]
    print(f"[10c] tool_choice none + thinking budget 32: {rt6} reasoning tokens, content "
          f"{(c6['message']['content'] or '')[:80]!r}, {c6['finish_reason']}")
    check(not c6["message"].get("tool_calls") and 0 < rt6 <= 32 and (c6["message"]["content"] or "").strip() and
          "tool_call" not in c6["message"]["content"] and "think>" not in c6["message"]["content"] and
          c6["finish_reason"] in ("stop", "length"), "tool_choice none + max_thinking_tokens: no call, capped reasoning")

    info = json.loads(http("/api/info"))
    print(f"[11] device VRAM {info['vram_device_used_mib']} MiB; {info['detail']}")
    check(info["vram_device_used_mib"] is None or info["vram_device_used_mib"] < 3850, "device VRAM < 3,850 MiB")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
