"""
bench_spec.py - M7 Phase B gates: prompt-lookup speculative decoding (run_qwen3_nf4.Speculator) vs plain decode.

One pinned decoder (16,384 slots) with the M = 4 verify graph; each case runs plain (decoder.step, the v1.1 path with
the head / GPU overlap), speculative, then plain again from the same prefill (plain tok/s = mean of the two plain runs),
with the server's sampler (server_littlebit.sample); ~30 min for the full run:
  [3x300]    bench_overlap's chat / code / prose prompts, greedy, 300 tokens: ids identical.
  [workload] code edit (repo files + "add type hints to the first file, output it"), RAG (PROJECT_HANDOFF slice +
             question), JSON (README / handoff slice -> JSON array), chat (unrelated notes + an open question) at
             ~512 / 4K / 15K prompt tokens, greedy, 256 tokens: ids identical, decode tok/s plain vs speculative,
             draft fire rate, accepted tokens per verify.
  [sampled]  the server default sampler (T 0.7, top-p 0.8, top-k 20, repetition penalty 1.05) and T 0.6 / top-p 0.95,
             seeded: ids identical.
  [niah]     15K needle-in-a-haystack (5 depths) with speculation: 5/5.
Run:  .\\run_with_msvc.bat bench_spec.py [--new 256] [--ctx 512 4096 15000] [--mark-file F]   (logs/bench_spec.json)
"""
import argparse
import json
import os
import re
import time
from types import SimpleNamespace

import torch

from bench_overlap import prompts as overlap_prompts
from run_qwen3_nf4 import SPEC_K, Speculator, build_decoder, load_nf4_model
from server_littlebit import sample

GREEDY = SimpleNamespace(temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
SAMPLED = {"t0.7_p0.8_k20_r1.05": SimpleNamespace(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05),
           "t0.6_p0.95_k20_r1.05": SimpleNamespace(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05)}
FILES = ["text_stream.py", "prefix_cache.py", "calib_dataset.py", "kernel_ref.py", "cuda_decode_attn_ops.py",
         "cpu_lm_head_ops.py", "cuda_nf4_hadamard_ops.py", "bench_overlap.py", "run_qwen3_nf4.py"]


def chat_ids(tok, user):
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    return tok.encode(text, add_special_tokens=False)


def clip(tok, text, n):
    """The first ~n tokens of text, cut at a line boundary."""
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= n:
        return text
    s = tok.decode(ids[:n])
    return s[:s.rfind("\n")] if "\n" in s else s


def build(tok, wl, ctx):
    budget = ctx - 60
    if wl == "code_edit":
        task = ("Add precise Python type hints to every function and method signature in the FIRST file above, "
                "changing nothing else. Output the complete updated first file in a single ```python block.")
        parts, used = [], 0
        for i, fn in enumerate(FILES):
            src = open(fn, encoding="utf-8").read()
            room = budget - used - 40
            if room < 200:
                break
            body = clip(tok, src, min(room, 900 if i == 0 else room))   # the edited file stays short (256 new tokens)
            part = f"File `{fn}`:\n```python\n{body}\n```\n"
            parts.append(part)
            used += len(tok.encode(part, add_special_tokens=False))
        user = "\n".join(parts) + "\n" + task
    elif wl == "rag":
        doc = clip(tok, open("PROJECT_HANDOFF.md", encoding="utf-8").read()[8000:], budget - 70)
        heads = [ln.strip("# ").strip() for ln in doc.split("\n") if ln.startswith("#")]
        q = (f'According to the document, what does the section "{heads[len(heads) // 2]}" report? Answer in one '
             f"paragraph and quote the exact figures from the document." if heads else
             "What are the three most important measured results in the document? Quote the exact figures.")
        user = f"Answer the question using only the document below.\n\n<document>\n{doc}\n</document>\n\nQuestion: {q}"
    elif wl == "json":
        text = open("README.md", encoding="utf-8").read() + "\n\n" + open("PROJECT_HANDOFF.md", encoding="utf-8").read()
        doc = clip(tok, text, budget - 80)
        user = ("Extract every quantitative measurement from the text below into a JSON array. Each element must be an "
                'object {"metric": string, "value": number, "unit": string, "condition": string}. Output only the '
                f"JSON array, no prose.\n\n<text>\n{doc}\n</text>")
    else:
        notes = clip(tok, open("PROJECT_HANDOFF.md", encoding="utf-8").read()[30000:], budget - 70)
        user = (f"My project notes, for context only (no need to comment on them):\n\n{notes}\n\nUnrelated question: "
                "write a short story (about 200 words) about a lighthouse keeper who finds a message in a bottle.")
    return chat_ids(tok, user)


class Gen:
    def __init__(self, dec, head, eos):
        self.dec, self.head, self.eos = dec, head, set(eos)
        self.spec = Speculator(dec, head)

    def run(self, ids, n_new, p, speculative, seed=1234, logits0=None):
        """Server-style loop from a fresh prefill (or the given prefill logits after a rewind). Returns ids, decode
        tok/s (tokens after the first / decode time), speculator stats."""
        dec, head = self.dec, self.head
        v = head.weight.shape[0]
        seen_cpu = torch.zeros(v, dtype=torch.bool)
        seen_cpu[torch.tensor(ids)] = True
        head.set_sampling(temperature=p.temperature, top_k=p.top_k, top_p=p.top_p,
                          repetition_penalty=p.repetition_penalty, seen=seen_cpu)
        if logits0 is None:
            logits = dec.prefill(torch.tensor([ids]))
        else:
            dec.rewind(len(ids))
            logits = logits0
        logits0 = logits.clone()
        gen = torch.Generator(device="cuda")
        gen.manual_seed(seed)
        seen = torch.zeros(1, v, dtype=torch.bool, device="cuda")
        seen[0, torch.tensor(ids, device="cuda")] = True
        spec = self.spec if speculative else None
        if spec is not None:
            spec.reset_stats()
            spec.start(ids, logits, greedy_tokens=p.temperature <= 0 and p.repetition_penalty == 1.0)
        out, fed = [], 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        t1 = None
        while True:
            if spec is not None and spec.token() is not None:
                t = spec.token()
            else:
                t = sample(spec.logits() if spec is not None else logits, seen, p, gen)
            if t1 is None:
                t1 = time.perf_counter()
            if t in self.eos:
                break
            out.append(t)
            seen[0, t] = True
            seen_cpu[t] = True
            if len(out) >= n_new:
                break
            if spec is not None:
                spec.feed(t)
            else:
                logits = dec.step(t)
            fed += 1
        if spec is not None:
            spec.finish()
        dec.drop_speculation()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        assert dec.seq_len == len(ids) + fed, (dec.seq_len, len(ids), fed)    # the cache holds exactly the fed tokens
        return out, (len(out) - 1) / max(dt, 1e-9), (dict(spec.stats) if spec is not None else None), logits0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--ctx", type=int, nargs="+", default=[512, 4096, 15000])
    ap.add_argument("--workloads", nargs="+", default=["code_edit", "rag", "json", "chat"])
    ap.add_argument("--skip", nargs="*", default=[], choices=["3x300", "workload", "sampled", "niah"])
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--mark-file", default="")
    ap.add_argument("--out", default="logs/bench_spec.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    model, tok = load_nf4_model(verbose=False)
    head = model.lm_head
    dec = build_decoder(model, max_cache_len=args.max_ctx, verify_m=(SPEC_K + 1,))
    head._batch_buffers(SPEC_K + 1)
    eos = (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"))
    g = Gen(dec, head, eos)
    g.run(list(range(1000, 1040)), 8, GREEDY, True)                  # warm-up (kernels, sampler, verify)
    g.run(list(range(1000, 1040)), 8, GREEDY, False)
    if args.mark_file:
        open(args.mark_file, "w").close()
    res, ok = {"workload": {}, "3x300": {}, "sampled": {}}, True

    def pair(name, ids, n_new, p, seed=1234):
        # plain -> speculative -> plain from one prefill: the plain rate is the mean of both (CPU clocks drift)
        a, ra1, _, l0 = g.run(ids, n_new, p, False, seed)
        b, rb, st, _ = g.run(ids, n_new, p, True, seed, logits0=l0)
        a2, ra2, _, _ = g.run(ids, n_new, p, False, seed, logits0=l0)
        ra = (ra1 + ra2) / 2
        same = a == b == a2
        fire = 100 * st["verifies"] / max(st["feeds"], 1)
        acc = st["accepted"] / max(st["verifies"], 1)
        row = {"prompt_tokens": len(ids), "new_tokens": len(a), "identical": same, "plain_tok_s": round(ra, 2),
               "spec_tok_s": round(rb, 2), "speedup_pct": round(100 * (rb / ra - 1), 1), "draft_fire_pct": round(fire, 1),
               "accepted_per_verify": round(acc, 2), "stats": st}
        print(f"  {name:24s} {len(ids):6d} tok: ids identical {same} ({len(a)} new) | plain {ra:6.2f} -> spec "
              f"{rb:6.2f} tok/s ({row['speedup_pct']:+.1f} %) | drafts {fire:4.1f} % of feeds, accepted "
              f"{acc:.2f} / verify | by n {st['by_n']} | gated {st['gated']}", flush=True)
        return row, same

    if "3x300" not in args.skip:
        print("[3x300] greedy, 300 tokens")
        for name, ids in overlap_prompts(tok).items():
            row, same = pair(name, ids, 300, GREEDY)
            res["3x300"][name] = row
            ok &= same
    if "workload" not in args.skip:
        print(f"[workload] greedy, {args.new} tokens")
        for wl in args.workloads:
            for ctx in args.ctx:
                ids = build(tok, wl, ctx)
                row, same = pair(f"{wl}@{ctx}", ids, args.new, GREEDY)
                res["workload"][f"{wl}@{ctx}"] = row
                ok &= same
    if "sampled" not in args.skip:
        print("[sampled] seeded server sampler")
        for pname, p in SAMPLED.items():
            for wl, ctx in (("code_edit", 4096), ("rag", 4096), ("chat", 512)):
                ids = build(tok, wl, ctx)
                row, same = pair(f"{wl}@{ctx} {pname}", ids, args.new, p, seed=7)
                res["sampled"][f"{wl}@{ctx} {pname}"] = row
                ok &= same
    if "niah" not in args.skip:
        from shootout_kv_q4 import niah_cases
        cases = [c for c in niah_cases(tok, 15000, 5) if c["kind"] == "single"]
        hits = 0
        for c in cases:
            out, _, st, _ = g.run(c["prompt"], 24, GREEDY, True)
            text = tok.decode(out)
            hit = str(c["number"]) in re.sub(r"[,\s]", "", text)
            hits += hit
            print(f"[niah] depth {c['depth']:.2f}: {len(c['prompt'])} tokens, needle {c['number']} -> {text!r} "
                  f"{'PASS' if hit else 'FAIL'} (verifies {st['verifies']})")
        res["niah"] = f"{hits}/{len(cases)}"
        ok &= hits == len(cases)
        print(f"[niah] {hits}/{len(cases)}")
    res["torch_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2 ** 20
    os.makedirs("logs", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
