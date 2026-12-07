"""
eval_tasks_fp16_vs_nf4.py - real-task scorecard: untouched FP16 Qwen3-8B vs Stage 4 (NF4 runtime, Q8 KV, TC prefill).

Problems (never seen by the quantizer: calibration uses MBPP train/validation/prompt and GSM8K train; the documents
the held-out split packed from MBPP test / GSM8K test are excluded too):
  * MBPP test: --mbpp problems; the model writes a function, scored by actually running the 3 unit-test asserts
    (python -I subprocess in a temp dir, 10 s timeout).
  * GSM8K test: --gsm8k problems; last \\boxed{} (else last number) compared with the gold answer.
Modes: Stage 4 greedy with enable_thinking=False, FP16 greedy with enable_thinking=False, and Stage 4 with
enable_thinking=True (GSM8K; Qwen3's recommended sampling T=0.6 / top-p 0.95 / top-k 20, seeded, because greedy
thinking is documented to loop).

FP16 greedy without 16 GB of VRAM: Stage 4 drafts each answer, the original model (layer-streamed, stock HF
Qwen3DecoderLayer in fp16, ~40 s per pass) verifies every drafted token of every problem in one batched prefill.
At the first position where FP16's argmax differs, the FP16 token is kept and Stage 4 redrafts from there; repeat
until FP16 confirms the whole answer. The result is exactly FP16's own greedy output (each token is FP16's argmax
given the preceding tokens), at a cost of one streaming pass per round.
Answers end at EOS or at the first closed ```python block (MBPP) / \\boxed{} (GSM8K), for both models alike.
Run:  .\\run_with_msvc.bat eval_tasks_fp16_vs_nf4.py [--mbpp 20] [--gsm8k 10] [--max-new 768] [--window 48]
      .\\run_with_msvc.bat eval_tasks_fp16_vs_nf4.py --checkpoint-dir ./qwen3-8b-nf4-stage5 --fp16-from logs/eval_tasks.json
      --tag _stage5   (FP16's greedy answers do not depend on the drafting model: --fp16-from reuses the FP16 texts of
      an earlier run with the same --mbpp/--gsm8k/--max-new and skips the FP16 streaming rounds; "identical" is then
      judged on the decoded text)
"""
import argparse
import gc
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time

import psutil
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

from bench_fp16_vs_nf4 import DEV, REPO, FP16Source, causal_mask, logits_fp32
from bench_nf4_graph import Tee
from calib_dataset import _rows, load_calibration

NF4_CKPT = "./qwen3-8b-nf4-hadamard"


# ---------------------------------------------------------------------------------------------- problems
def unused_rows(source, domain_index, docs_used_key, data, n, seed=0, base_seed=1234):
    """Rows of the test split that the held-out packer did not use (same shuffle as calib_dataset._pack)."""
    rows = _rows(source, "test")
    idx = list(range(len(rows)))
    random.Random(base_seed + 31 * domain_index + 1).shuffle(idx)
    used = set(idx[:data["docs_used"][docs_used_key]])
    free = [i for i in range(len(rows)) if i not in used]
    random.Random(seed).shuffle(free)
    return [rows[i] for i in free[:n]], len(used)


def mbpp_prompt(r):
    tests = "\n".join(r["test_list"])
    return (f"{r['text'].strip()}\nYour code should pass these tests:\n\n{tests}\n\n"
            "Write the Python function in a single ```python code block.")


def gsm8k_prompt(r):
    return f"{r['question'].strip()}\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def extract_code(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return m[0] if m else text


def run_mbpp(code, r, timeout=10):
    prog = (r.get("test_setup_code") or "") + "\n" + code + "\n\n" + "\n".join(r["test_list"]) + "\n"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "prog.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(prog)
        try:
            res = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, timeout=timeout,
                                 stdin=subprocess.DEVNULL)
            return res.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def _num(s):
    s = s.replace(",", "").replace("$", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


def gsm8k_correct(text, r):
    gold = _num(r["answer"].split("####")[-1])
    if "<think>" in text and "</think>" not in text:
        return False, None                                     # thinking never finished
    ans = text.split("</think>")[-1]
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", ans)
    pred = _num(boxed[-1]) if boxed else _num(ans)
    return pred is not None and gold is not None and abs(pred - gold) < 1e-6, pred


def make_stop(tok, kind):
    """Deterministic end of the scored part of an answer, applied identically to Stage 4 and FP16: MBPP = first
    closed ```python block, GSM8K = first closed \\boxed{} after the thinking block (if any)."""
    def stop(ids):
        last = tok.decode(ids[-1:])
        if kind == "mbpp":
            if "`" not in last:
                return False
            return re.search(r"```(?:python|py)?\s*\n.*?```", tok.decode(ids), re.S) is not None
        if "}" not in last:
            return False
        text = tok.decode(ids)
        if "<think>" in text and "</think>" not in text:
            return False
        return re.search(r"\\boxed\{(?:[^{}]|\{[^{}]*\})*\}", text.split("</think>")[-1]) is not None
    return stop


# ---------------------------------------------------------------------------------------------- Stage 4
class Stage4:
    ckpt = NF4_CKPT

    def __init__(self, cache_len):
        self.cache_len = cache_len
        self.model = self.dec = None
        self.unpark()
        self.steps, self.secs = 0, 0.0

    def unpark(self):
        from run_qwen3_nf4 import NF4Decoder, load_nf4_model
        self.model, _ = load_nf4_model(self.ckpt)
        self.dec = NF4Decoder(self.model, self.cache_len, mode="graph", kv_dtype="q8")

    def park(self):
        """Unload completely (GPU + CPU) so the FP16 streamer gets the GPU and the page cache; reload ~12 s.
        (Moving the layers to CPU RAM instead leaked a 3.3 GB copy per round.)"""
        self.dec.free()
        self.dec = self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def generate(self, prompt, prefix, max_new, eos, sample_seed=None, stop=None, window=None):
        out = list(prefix)
        if window is not None:
            max_new = min(max_new, len(out) + window)
        lg = self.dec.prefill(torch.tensor([prompt + out]))
        g = None if sample_seed is None else torch.Generator(device="cpu").manual_seed(sample_seed)
        t0 = time.perf_counter()
        n0 = len(out)
        while len(out) < max_new:
            if g is None:
                t = int(lg.argmax())
            else:                                               # Qwen3 thinking defaults: T 0.6, top-k 20, top-p 0.95
                v, i = torch.topk(lg.float().flatten(), 20)
                p = torch.softmax(v / 0.6, -1)
                keep = (torch.cumsum(p, -1) - p) < 0.95
                p = (p * keep).cpu()
                t = int(i[int(torch.multinomial(p / p.sum(), 1, generator=g))])
            out.append(t)
            if t in eos or len(out) >= max_new or (stop is not None and stop(out)):
                break
            lg = self.dec.step(t)
        torch.cuda.synchronize()
        self.secs += time.perf_counter() - t0
        self.steps += len(out) - n0
        return out

    def close(self):
        if self.dec is not None:
            self.dec.free()
        self.dec = self.model = None
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------- FP16 verifier
@torch.no_grad()
def fp16_argmax(seqs, starts, cfg, src):
    """seqs: list of token lists (prompt + answer), starts: prompt lengths. Layer-streamed original model (fp16).
    Returns per sequence (argmax tokens, top-1 minus top-2 margins) for positions start-1 .. len-1."""
    emb = src.get("model.embed_tokens.weight").to(torch.float16)
    hs = [F.embedding(torch.tensor(s), emb).unsqueeze(0).to(DEV) for s in seqs]
    del emb
    rope = Qwen3RotaryEmbedding(config=cfg).to(DEV)
    meta = []
    for h in hs:
        pos = torch.arange(h.shape[1], device=DEV).unsqueeze(0)
        meta.append((pos, rope(h, pos), causal_mask(cfg, h, pos)))
    for li in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(cfg, layer_idx=li)
        pre = f"model.layers.{li}."
        sd = {k[len(pre):]: src.get(k).to(DEV, torch.float16) for k in src.wmap if k.startswith(pre)}
        layer.load_state_dict(sd, strict=True, assign=True)
        layer = layer.eval()
        del sd
        for i, (pos, pe, mask) in enumerate(meta):
            out = layer(hs[i], attention_mask=mask, position_embeddings=pe, position_ids=pos, use_cache=False)
            hs[i] = out[0] if isinstance(out, tuple) else out
        del layer
        torch.cuda.empty_cache()
    norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(DEV, torch.float16)
    norm.weight.data.copy_(src.get("model.norm.weight"))
    w16 = src.get("lm_head.weight").to(DEV, torch.float16)
    res = []
    for h, p in zip(hs, starts):
        hn = norm(h)[0, p - 1:]
        toks, margins = [], []
        for a in range(0, hn.shape[0], 256):
            top = torch.topk(logits_fp32(hn[a:a + 256], w16), 2, dim=-1)
            toks += top.indices[:, 0].tolist()
            margins += (top.values[:, 0] - top.values[:, 1]).tolist()
        res.append((toks, margins))
    del hs, w16, norm
    torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbpp", type=int, default=20)
    ap.add_argument("--gsm8k", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--think-max-new", type=int, default=2300)
    ap.add_argument("--cache-len", type=int, default=2560)
    ap.add_argument("--max-rounds", type=int, default=80)
    ap.add_argument("--window", type=int, default=48, help="Stage 4 redraft length per FP16 round")
    ap.add_argument("--no-think", action="store_true", help="skip the Stage 4 thinking-mode run")
    ap.add_argument("--checkpoint-dir", default=NF4_CKPT, help="NF4 checkpoint under test (e.g. ./qwen3-8b-nf4-stage5)")
    ap.add_argument("--fp16-from", default=None, help="reuse the FP16 answers of an earlier run's JSON")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    Stage4.ckpt = args.checkpoint_dir
    base = f"logs/eval_tasks{args.tag}"
    sys.stdout = Tee(base + ".log")
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = AutoConfig.from_pretrained(REPO, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(REPO, local_files_only=True)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    data = load_calibration(tok, verbose=False)
    mbpp, nu_m = unused_rows("mbpp", 2, "code/heldout", data, args.mbpp)
    gsm, nu_g = unused_rows("gsm8k", 3, "math/heldout", data, args.gsm8k)
    print(f"[data] MBPP test {len(mbpp)} problems (task_ids {[r['task_id'] for r in mbpp]}; {nu_m} held-out docs "
          f"excluded), GSM8K test {len(gsm)} problems ({nu_g} held-out docs excluded)")

    def chat(text, think):
        return tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=think),
                          add_special_tokens=False)

    tasks = [{"kind": "mbpp", "row": r, "prompt": chat(mbpp_prompt(r), False)} for r in mbpp]
    tasks += [{"kind": "gsm8k", "row": r, "prompt": chat(gsm8k_prompt(r), False)} for r in gsm]
    res = {"args": vars(args), "tasks": []}
    print(f"[nf4] checkpoint {args.checkpoint_dir}")
    prev = None
    if args.fp16_from:
        old = json.load(open(args.fp16_from, encoding="utf-8"))
        for k in ("mbpp", "gsm8k", "max_new"):
            assert old["args"][k] == getattr(args, k), f"--fp16-from was run with --{k} {old['args'][k]}"
        prev = {(x["kind"], str(x["id"])): x for x in old["tasks"]}

    def score(t, ids):
        text = tok.decode(ids, skip_special_tokens=True)
        if t["kind"] == "mbpp":
            return run_mbpp(extract_code(text), t["row"]), text
        ok, _ = gsm8k_correct(text, t["row"])
        return ok, text

    # ---- round 0: Stage 4 greedy (its own answers) + thinking-mode GSM8K ----
    t0 = time.perf_counter()
    for t in tasks:
        t["stop"] = make_stop(tok, t["kind"])
    s4 = Stage4(args.cache_len)
    for t in tasks:
        t["draft"] = s4.generate(t["prompt"], [], args.max_new, eos, stop=t["stop"])
        t["s4"] = list(t["draft"])
    s4_rate = s4.steps / s4.secs
    print(f"[stage4] {len(tasks)} greedy answers ({time.perf_counter() - t0:.0f}s, {s4_rate:.1f} tok/s)", flush=True)
    think = []
    if not args.no_think:
        steps0, secs0 = s4.steps, s4.secs
        stop_g = make_stop(tok, "gsm8k")
        for i, r in enumerate(gsm):
            p = chat(gsm8k_prompt(r), True)
            out = s4.generate(p, [], min(args.think_max_new, args.cache_len - len(p) - 1), eos, sample_seed=1000 + i,
                              stop=stop_g)
            text = tok.decode(out, skip_special_tokens=False)
            ok, pred = gsm8k_correct(text, r)
            think.append({"tokens": len(out), "correct": ok, "pred": pred, "text": text})
            print(f"[think] gsm8k {i}: {len(out)} tokens, {'PASS' if ok else 'fail'} (pred {pred})", flush=True)
        think_rate = (s4.steps - steps0) / (s4.secs - secs0)

    # ---- FP16 exact greedy via draft + verify rounds ----
    src = FP16Source(REPO)
    pending = list(range(len(tasks))) if prev is None else []
    rounds = []
    for rnd in range(args.max_rounds):
        if not pending:
            break
        s4.park()
        t1 = time.perf_counter()
        out = fp16_argmax([tasks[i]["prompt"] + tasks[i]["draft"] for i in pending],
                          [len(tasks[i]["prompt"]) for i in pending], cfg, src)
        t_fp = time.perf_counter() - t1
        s4.unpark()
        nxt, fixed, accepted = [], 0, 0
        for i, (pred, margin) in zip(pending, out):
            t = tasks[i]
            g, stop = t["draft"], t["stop"]
            j = next((k for k in range(t["verified"] if "verified" in t else 0, len(g)) if g[k] != pred[k]), None)
            if j is None:
                if g[-1] in eos or len(g) >= args.max_new or stop(g):
                    t["fp16"] = g
                    accepted += len(g) - t.get("verified", 0)
                    continue
                prefix = g + [pred[len(g)]]                    # whole window confirmed: FP16's next token is free
            else:
                fixed += 1
                t.setdefault("fp16_fix_margins", []).append(margin[j])
                prefix = g[:j] + [pred[j]]
            accepted += len(prefix) - t.get("verified", 0)
            t["verified"] = len(prefix)
            if prefix[-1] in eos or len(prefix) >= args.max_new or stop(prefix):
                t["fp16"] = prefix
                continue
            t["draft"] = s4.generate(t["prompt"], prefix, args.max_new, eos, stop=stop, window=args.window)
            nxt.append(i)
        rounds.append({"round": rnd + 1, "verified": len(pending), "corrected": fixed, "tokens_accepted": accepted,
                       "fp16_pass_s": round(t_fp, 1), "total_s": round(time.perf_counter() - t1, 1)})
        priv = psutil.Process().memory_info().private / 2 ** 30
        print(f"[fp16] round {rnd + 1}: {len(pending)} answers checked in {t_fp:.0f}s, {fixed} corrected, {accepted} "
              f"tokens final, {len(nxt)} redrafted ({time.perf_counter() - t1:.0f}s; process private {priv:.1f} GiB)",
              flush=True)
        pending = nxt
    s4.close()
    if prev is not None:
        print(f"[fp16] answers reused from {args.fp16_from} (no FP16 streaming rounds)")
    res["rounds"] = rounds
    res["unconverged"] = len(pending)

    # ---- scoring ----
    sums = {"mbpp": {"s4": 0, "fp16": 0, "n": 0, "same": 0}, "gsm8k": {"s4": 0, "fp16": 0, "n": 0, "same": 0}}
    for k, t in enumerate(tasks):
        ok4, txt4 = score(t, t["s4"])
        rid = t["row"].get("task_id", k - len(mbpp))
        s = sums[t["kind"]]
        if prev is None:
            okf, txtf = score(t, t["fp16"]) if "fp16" in t else (False, "")
            same = t["s4"] == t.get("fp16")
            div = next((a for a, (x, y) in enumerate(zip(t["s4"], t.get("fp16", []))) if x != y), None)
        else:
            p = prev[(t["kind"], str(rid))]
            txtf, okf = p["fp16_text"], p["fp16_pass"]
            same, div = txt4 == txtf, None
            t["fp16"] = tok.encode(txtf, add_special_tokens=False)        # length report only
        s["n"] += 1
        s["s4"] += ok4
        s["fp16"] += okf
        s["same"] += same
        print(f"  {t['kind']:5s} {rid!s:>4}: stage4 {'PASS' if ok4 else 'fail'} ({len(t['s4'])} tok) | fp16 "
              f"{'PASS' if okf else 'fail'} ({len(t.get('fp16', []))} tok) | "
              + ("identical" if same else f"first divergence at token {div}" if div is not None else "differs"))
        res["tasks"].append({"kind": t["kind"], "id": rid, "stage4_pass": ok4, "fp16_pass": okf, "identical": same,
                             "first_divergence": div, "fp16_fix_margins": t.get("fp16_fix_margins", []),
                             "stage4_text": txt4, "fp16_text": txtf})
    for kind, s in sums.items():
        print(f"[score] {kind:5s}: Stage 4 {s['s4']}/{s['n']} | FP16 {s['fp16']}/{s['n']} | identical answers "
              f"{s['same']}/{s['n']}")
    res["summary"] = sums
    res["stage4_greedy_tok_s"] = s4_rate
    if think:
        nt = sum(x["correct"] for x in think)
        print(f"[score] gsm8k Stage 4 thinking: {nt}/{len(think)} (mean {sum(x['tokens'] for x in think) / len(think):.0f}"
              f" tokens, {think_rate:.1f} tok/s)")
        res["think"] = {"correct": nt, "n": len(think), "tok_s": think_rate, "items": think}
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"[done] -> {base}.json")


if __name__ == "__main__":
    main()
