"""
bench_overlap.py - bit-exactness gate of the head / GPU overlap (NF4Decoder overlap_rows, PROJECT_HANDOFF §4j).

One pinned-KV decoder (16,384 slots); every run is repeated with the overlap off (overlap_rows = 0, the reference)
and on (--rows, default 16384), and the two must agree bit for bit:
  [greedy]   3 prompts (chat / code / 450-token prose that crosses the 512-slot pool re-plan) x 300 steps: token ids and
             every step's logits (fp16 [V], streamed to pinned host buffers without extra syncs, so the timing of the
             overlapped loop is the real one).
  [sampled]  the same prompts with the server sampler (server_littlebit.sample, repetition penalty 1.05, seeded CUDA
             generator): T 0.6 / top-p 0.95 / top-k 20 and T 0.7 / top-p 0.8 / top-k 20; ids + logits.
  [turns]    server-style turns: generate until a stop token (EOS case) or max tokens, then check that the decoder
             holds exactly the committed tokens (seq_len), then a 2nd turn on the reused prefix (prefill start = LCP)
             + 64 greedy steps: ids + logits again.
  [guard]    200 teacher-forced random tokens (the guesses miss): logits identical, the rolling guard pauses the overlap.
Prints the overlap hit rate of every run.

Run:  .\\run_with_msvc.bat bench_overlap.py [--rows 16384] [--steps 300]   (logs/bench_overlap.{log,json}, ~6 min)
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

from bench_kv_offload import long_ids
from bench_nf4_graph import Tee
from run_qwen3_nf4 import NF4Decoder, load_nf4_model

PRESETS = {"t0.6_p0.95_k20": SimpleNamespace(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05),
           "t0.7_p0.8_k20": SimpleNamespace(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05)}
GREEDY = SimpleNamespace(temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0)


def chat_ids(tok, messages, thinking=False):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    return tok.encode(text, add_special_tokens=False)


def prompts(tok):
    code = ("Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals and returns "
            "them sorted. Include a docstring and three doctests.")
    return {
        "chat": chat_ids(tok, [{"role": "user", "content": "Explain in a few paragraphs why the sky is blue and why "
                                                           "sunsets are red."}]),
        "code": chat_ids(tok, [{"role": "user", "content": code}]),
        "prose": long_ids(tok, 450, offset=200000)[0].tolist(),
    }


class Run:
    """One generation; logits of every step go to a pinned host buffer (non-blocking D2H, no extra sync)."""

    def __init__(self, dec, head, vocab, steps):
        self.dec, self.head = dec, head
        self.buf = torch.empty(steps + 1, vocab, dtype=torch.float16, pin_memory=True)

    def generate(self, ids, steps, p, seed=1234, stop_ids=(), start=0):
        from server_littlebit import sample
        dec, head = self.dec, self.head
        v = self.buf.shape[1]
        seen_cpu = torch.zeros(v, dtype=torch.bool)
        seen_cpu[torch.tensor(ids)] = True
        head.set_sampling(temperature=p.temperature, top_k=p.top_k, top_p=p.top_p,
                          repetition_penalty=p.repetition_penalty, seen=seen_cpu)
        dec.reset_spec_stats()
        logits = dec.prefill(torch.tensor([ids]), start=start)
        seen = torch.zeros(1, v, dtype=torch.bool, device=logits.device)
        seen[0, torch.tensor(ids, device=logits.device)] = True
        gen = torch.Generator(device=logits.device)
        gen.manual_seed(seed)
        toks, n_log = [], 0
        t0 = time.perf_counter()
        for i in range(steps):
            self.buf[n_log].copy_(logits[0], non_blocking=True)
            n_log += 1
            t = sample(logits, seen, p, gen)
            toks.append(t)
            if t in stop_ids:
                break
            seen[0, t] = True
            seen_cpu[t] = True
            if i == steps - 1:                          # max tokens: like the server, no step for the last token
                break
            logits = dec.step(t)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        st = dict(dec.spec_stats)
        return {"tokens": toks, "logits": self.buf[:n_log].clone(), "s": dt, "spec": st}


def compare(a, b):
    same_tok = a["tokens"] == b["tokens"]
    same_log = a["logits"].shape == b["logits"].shape and torch.equal(a["logits"].view(torch.int16),
                                                                    b["logits"].view(torch.int16))
    return same_tok, same_log


def hit_rate(st):
    n = st["hits"] + st["misses"]
    return f"{st['hits']}/{n} ({100 * st['hits'] / max(n, 1):.1f} %)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--skip", nargs="*", default=[], choices=["greedy", "sampled", "turns", "guard"])
    args = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    sys.stdout = Tee("logs/bench_overlap.log")
    model, tok = load_nf4_model(verbose=False)
    head = model.lm_head
    dec = NF4Decoder(model, args.max_ctx, mode="graph", kv_dtype="q8", kv_offload="pinned", overlap_rows=0)
    vocab = head.weight.shape[0]
    runner = Run(dec, head, vocab, args.steps)
    stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    res = {"rows": args.rows, "steps": args.steps}
    ok_all = True
    dec.prefill(torch.arange(1000, 1040).view(1, -1))
    dec.step(5)
    torch.cuda.synchronize()

    def both(label, fn):
        nonlocal ok_all
        out = {}
        for mode, rows in (("off", 0), ("on", args.rows)):
            dec.overlap_rows = rows
            out[mode] = fn()
        st, sl = compare(out["off"], out["on"])
        ok = st and sl
        ok_all &= ok
        row = {"tokens_identical": st, "logits_identical": sl, "n": len(out["on"]["tokens"]),
               "off_s": round(out["off"]["s"], 2), "on_s": round(out["on"]["s"], 2), "hit_rate": hit_rate(out["on"]["spec"]),
               "spec_on": out["on"]["spec"], "spec_off": out["off"]["spec"]}
        res[label] = row
        n = row["n"]
        print(f"[{label}] {n} tokens: ids identical {st} | logits bit-identical {sl} | off {n / out['off']['s']:.1f} "
              f"tok/s, on {n / out['on']['s']:.1f} tok/s | hits {row['hit_rate']} | spec {out['on']['spec']} "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
        return out, ok

    P = prompts(tok)
    print(f"[prompts] " + ", ".join(f"{k} {len(v)} tok" for k, v in P.items()))
    if "greedy" not in args.skip:
        for name, ids in P.items():
            both(f"greedy/{name}", lambda: runner.generate(ids, args.steps, GREEDY))
    if "sampled" not in args.skip:
        for pname, p in PRESETS.items():
            for name, ids in P.items():
                both(f"{pname}/{name}", lambda: runner.generate(ids, args.steps, p, seed=4321))

    if "turns" not in args.skip:
        # turn 1 ends on a stop token (EOS) / on max tokens; turn 2 continues the cached prefix
        cases = [("eos", "Reply with exactly one word: hello.", 200, True),
                 ("max_tokens", "Write a long story about a lighthouse keeper.", 40, False)]
        for label, msg, max_new, explicit_drop in cases:
            def turn():
                m1 = [{"role": "user", "content": msg}]
                ids1 = chat_ids(tok, m1)
                r1 = runner.generate(ids1, max_new, GREEDY, stop_ids=stop_ids)
                committed = ids1 + r1["tokens"][:-1]          # the last sampled token never ran through the model
                if explicit_drop:
                    dec.drop_speculation()                    # what the server's end_turn() does
                seq1 = dec.seq_len
                reply = tok.decode([t for t in r1["tokens"] if t not in stop_ids])
                m2 = m1 + [{"role": "assistant", "content": reply}, {"role": "user", "content": "Now say it in French."}]
                ids2 = chat_ids(tok, m2)
                n = min(len(committed), len(ids2))
                lcp = next((i for i in range(n) if committed[i] != ids2[i]), n)
                start = min(lcp, len(ids2) - 1)
                r2 = runner.generate(ids2, 64, GREEDY, start=start)   # prefill drops any pending speculation
                return {"tokens": r1["tokens"] + [-1] + r2["tokens"],
                        "logits": torch.cat([r1["logits"], r2["logits"]]), "s": r1["s"] + r2["s"],
                        "spec": r2["spec"], "seq_len_after_turn1": seq1, "committed": len(committed),
                        "start": start, "finish": "stop" if r1["tokens"][-1] in stop_ids else "length"}

            out, ok = both(f"turns/{label}", turn)
            for mode in ("off", "on"):
                o = out[mode]
                good = o["seq_len_after_turn1"] == o["committed"]
                ok_all &= good
                res[f"turns/{label}"][f"seq_len_{mode}"] = [o["seq_len_after_turn1"], o["committed"], o["finish"],
                                                           o["start"]]
                print(f"[turns/{label}] overlap {mode}: turn 1 finish {o['finish']}, decoder seq_len "
                      f"{o['seq_len_after_turn1']} == committed {o['committed']}: {good}; turn 2 reused {o['start']}")
    if "guard" not in args.skip:
        # teacher-forced random tokens: the guesses miss, the rolling guard must pause the overlap; still exact
        forced = torch.randint(1000, 30000, (200,), generator=torch.Generator().manual_seed(7)).tolist()

        def forced_run():
            head.set_sampling(temperature=0)
            dec.reset_spec_stats()
            logits = dec.prefill(torch.tensor([P["chat"]]))
            t0 = time.perf_counter()
            for i, t in enumerate(forced):
                runner.buf[i].copy_(logits[0], non_blocking=True)
                logits = dec.step(t)
            runner.buf[len(forced)].copy_(logits[0], non_blocking=True)
            torch.cuda.synchronize()
            return {"tokens": forced, "logits": runner.buf[:len(forced) + 1].clone(), "s": time.perf_counter() - t0,
                    "spec": dict(dec.spec_stats)}

        out, ok = both("guard/teacher_forced", forced_run)
        st = out["on"]["spec"]
        good = st["paused_steps"] > 0 and st["launched"] < len(forced) // 2
        ok_all &= good
        print(f"[guard] overlap paused for {st['paused_steps']} of {len(forced)} steps, {st['launched']} launches: "
              f"{'PASS' if good else 'FAIL'}")
    dec.free()
    res["all_pass"] = ok_all
    json.dump(res, open("logs/bench_overlap.json", "w"), indent=1)
    print("ALL PASS" if ok_all else "FAIL")


if __name__ == "__main__":
    main()
