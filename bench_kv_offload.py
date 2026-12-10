"""
bench_kv_offload.py - gates for the pinned-RAM Q8 KV cache (run_qwen3_nf4.py --kv-offload pinned).

--phase ref     run on the PRE-offload code (commit 77bf493, head-major all-GPU Q8 cache): for a 512-token held-out chat
                passage and a 2,048-token wikitext-test passage: prefill logits, 64 greedy steps (tokens + logits of
                every step) and the final hidden state of every prompt position -> logs/kv_offload_ref.pt
--phase parity  the same for --kv-offload none (token-major all-GPU cache) and pinned; both vs the reference:
                identical tokens, max |d logit|, KL(ref || x) over every logit row, hidden states bit-equal
--phase speed   per context (512 / 2,048 / 4,096 / 8,192 / 15,360 by default): prefill tok/s, decode tok/s (64 greedy
                steps after the prompt), torch peaks, Windows per-process counters sampled during the run.
                Pinned RAM is counted by WDDM as Shared Usage, so spill = shared growth above the level measured right
                after the decoder (and its pinned cache) was built.
                --sampler greedy|t0.6|t0.7 picks the decode loop's sampler (t0.x = the server sampler, seeded, top-k 20);
                --overlap-rows N / --no-overlap set the head / GPU overlap (the row prints the overlap hit rate).
                --vram-budget-mib N / --kv-ring K / --attn-grid live|full set the pinned GPU pool (the row prints
                the resident layers of the decode plan, the ring and the pool size).
--phase niah    single needle, 5 depths (0 / 25 / 50 / 75 / 100 %) in a ~15,000-token wikitext-test haystack.

Run:  .\\run_with_msvc.bat bench_kv_offload.py --phase ref|parity|speed|niah   -> logs/bench_kv_offload_<phase>.{log,json}
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

import torch

from bench_nf4_graph import Tee, gpu_counters, torch_mem
from calib_dataset import _wikitext_articles, load_calibration
from run_qwen3_nf4 import NF4Decoder, load_nf4_model

REF_PATH = "logs/kv_offload_ref.pt"
STEPS = 64


def gate_prompts(tok):
    data = load_calibration(tok, verbose=False)
    chat = [i for i, d in enumerate(data["heldout_domains"]) if d == "chat"][0]
    text = "\n\n".join(_wikitext_articles("test"))
    ids2k = torch.tensor([tok.encode(text[:40000], add_special_tokens=False)[:2048]])
    return {"chat512": data["heldout"][chat:chat + 1].clone(), "wiki2048": ids2k}


OVERLAP_ROWS = None                                          # head / GPU overlap (None: the decoder default)
PREFILL_ATTN = None                                          # prefill attention (None: the decoder default)
POOL_OPTS = {}                                               # --vram-budget-mib / --kv-ring (pinned pool)


def make_decoder(model, cache_len, offload, mode="graph"):
    if offload in (None, "head"):                            # pre-offload code (ref phase / speed baseline)
        return NF4Decoder(model, cache_len, mode=mode, kv_dtype="q8", overlap_rows=OVERLAP_ROWS,
                          prefill_attn=PREFILL_ATTN)
    if offload == "none":
        return NF4Decoder(model, cache_len, mode=mode, kv_dtype="q8", kv_offload="none", overlap_rows=OVERLAP_ROWS,
                          prefill_attn=PREFILL_ATTN, attn_grid=POOL_OPTS.get("attn_grid"))
    return NF4Decoder(model, cache_len, mode=mode, kv_dtype="q8", kv_offload=offload, overlap_rows=OVERLAP_ROWS,
                      prefill_attn=PREFILL_ATTN, **POOL_OPTS)


SAMPLERS = {"t0.6": dict(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05),
            "t0.7": dict(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05)}


class DecodeSampler:
    """Speed phase decode loop sampler: greedy argmax, or the server sampler (seeded) for a SAMPLERS preset."""

    def __init__(self, name, head, vocab, ids, seed=1234):
        self.name = name
        if name == "greedy":
            return
        from types import SimpleNamespace
        from server_littlebit import sample
        self.sample, self.p = sample, SimpleNamespace(**SAMPLERS[name])
        self.seen_cpu = torch.zeros(vocab, dtype=torch.bool)
        self.seen_cpu[ids[0]] = True
        self.seen = self.seen_cpu.view(1, -1).cuda()
        self.gen = torch.Generator(device="cuda")
        self.gen.manual_seed(seed)
        if hasattr(head, "set_sampling"):
            head.set_sampling(**SAMPLERS[name], seen=self.seen_cpu)

    def __call__(self, logits):
        if self.name == "greedy":
            return int(logits.argmax(-1))
        t = self.sample(logits, self.seen, self.p, self.gen)
        self.seen[0, t] = True
        self.seen_cpu[t] = True
        return t


@torch.no_grad()
def run_gate(dec, ids):
    out = {"ids": ids}
    logits = [dec.prefill(ids).float().cpu()]
    toks = []
    for _ in range(STEPS):
        t = int(logits[-1].argmax(-1))
        toks.append(t)
        logits.append(dec.step(t).float().cpu())
    out["tokens"] = toks
    out["logits"] = torch.cat(logits).half()                   # [STEPS + 1, vocab]
    out["hidden"] = dec.prefill_hidden(ids).cpu()              # [1, T, hidden]
    return out


def kl_rows(ref, x):
    lp, lq = torch.log_softmax(ref.float(), -1), torch.log_softmax(x.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def phase_ref(args, model, tok, res):
    ref = {}
    for name, ids in gate_prompts(tok).items():
        dec = make_decoder(model, 2560, None)
        ref[name] = run_gate(dec, ids)
        dec.free()
        print(f"[ref] {name}: {ids.shape[1]} tokens, greedy {ref[name]['tokens'][:12]} ...")
    torch.save(ref, REF_PATH)
    res["ref"] = {k: {"tokens": v["tokens"]} for k, v in ref.items()}
    print(f"[ref] -> {REF_PATH}")


def phase_parity(args, model, tok, res):
    ref = torch.load(REF_PATH)
    for offload, C in (("none", 2560), ("pinned", args.max_ctx)):
        for name, r in ref.items():
            dec = make_decoder(model, C, offload)
            x = run_gate(dec, r["ids"])
            dec.free()
            kl = kl_rows(r["logits"], x["logits"])
            same_tok = x["tokens"] == r["tokens"]
            d_logit = (x["logits"].float() - r["logits"].float()).abs().max().item()
            hid_eq = torch.equal(x["hidden"], r["hidden"])
            d_hid = (x["hidden"].float() - r["hidden"].float()).abs().max().item()
            row = {"cache_len": C, "tokens_identical": same_tok, "max_abs_dlogit": d_logit,
                   "kl_max": kl.max().item(), "kl_mean": kl.mean().item(), "hidden_bit_equal": hid_eq,
                   "max_abs_dhidden": d_hid}
            res.setdefault("parity", {}).setdefault(offload, {})[name] = row
            print(f"[parity] {offload:<6} C={C:<5} {name:<8}: tokens identical {same_tok} ({STEPS} steps) | max|dlogit| "
                  f"{d_logit:.3g} | KL max {kl.max().item():.3g} | prompt hidden states bit-equal {hid_eq} "
                  f"(max |d| {d_hid:.3g})")
    # decode across a pool re-plan (pinned: S 512 -> 1024, resident layers 34 -> 30 at slot 512): pinned vs none live
    ids = ref["chat512"]["ids"][:, :480]
    runs = {}
    for offload, C in (("none", 2560), ("pinned", args.max_ctx)):
        dec = make_decoder(model, C, offload)
        runs[offload] = run_gate(dec, ids)
        dec.free()
    a, b = runs["none"], runs["pinned"]
    row = {"tokens_identical": a["tokens"] == b["tokens"],
           "max_abs_dlogit": (a["logits"].float() - b["logits"].float()).abs().max().item(),
           "kl_max": kl_rows(a["logits"], b["logits"]).max().item()}
    res.setdefault("parity", {})["replan480_pinned_vs_none"] = row
    print(f"[parity] pinned vs none, 480-token prompt + {STEPS} steps across the 512-slot re-plan: tokens identical "
          f"{row['tokens_identical']} | max|dlogit| {row['max_abs_dlogit']:.3g} | KL max {row['kl_max']:.3g}")


class Sampler:
    """Polls the per-process counters in a background thread while armed; keeps the maxima."""

    def __init__(self):
        self.on, self.stop, self.max_d, self.max_s, self.max_smi, self.n = False, False, 0.0, 0.0, 0.0, 0
        self.smi_on = True     # nvidia-smi queries stall WDDM decode by ~1-2 tok/s: paused while decode is timed
        threading.Thread(target=self.run, daemon=True).start()
        threading.Thread(target=self.run_smi, daemon=True).start()

    def run(self):
        while not self.stop:
            if self.on:
                c = gpu_counters()
                if self.on and "dedicated_mib" in c:
                    self.max_d, self.max_s = max(self.max_d, c["dedicated_mib"]), max(self.max_s, c["shared_mib"])
                    self.n += 1
            time.sleep(0.2)

    def run_smi(self):
        """nvidia-smi memory.used (whole device) at ~4 Hz."""
        while not self.stop:
            if self.on and self.smi_on:
                try:
                    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                         capture_output=True, text=True, timeout=10).stdout
                    self.max_smi = max(self.max_smi, float(out.strip().splitlines()[0]))
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.25)

    def arm(self):
        self.max_d = self.max_s = self.max_smi = 0.0
        self.n = 0
        self.on = True

    def disarm(self):
        time.sleep(1.0)
        self.on = False
        return self.max_d, self.max_s, self.n


def long_ids(tok, n, offset=0):
    text = "\n\n".join(_wikitext_articles("test"))
    ids = tok.encode(text[offset:offset + n * 6], add_special_tokens=False)
    assert len(ids) >= n, (len(ids), n)
    return torch.tensor([ids[:n]])


@torch.no_grad()
def phase_speed(args, model, tok, res):
    smp = Sampler()
    out = res.setdefault("speed", {})
    for offload in args.offloads:
        C = args.max_ctx if offload == "pinned" else 2560
        dec = make_decoder(model, C, offload)
        dec.prefill(long_ids(tok, 600, offset=900000))           # warm-up (cuBLAS / TC prefill / allocator)
        dec.step(0)
        torch.cuda.synchronize()
        time.sleep(1.5)
        base = gpu_counters()
        print(f"[speed] {offload} C={C}: after build {base} | {torch_mem()}")
        for n in args.lens:
            if n + STEPS > C:
                print(f"[speed] {offload}: {n} tokens do not fit C={C}, skipped")
                continue
            ids = long_ids(tok, n)
            torch.cuda.reset_peak_memory_stats()
            smp.arm()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = dec.prefill(ids)
            torch.cuda.synchronize()
            t_pre = time.perf_counter() - t0
            head = model.lm_head
            pick = DecodeSampler(args.sampler, head, logits.shape[-1], ids)
            t = pick(logits)
            logits = dec.step(t)                                # first step (graph memcpy resize, warm caches)
            torch.cuda.synchronize()
            if hasattr(head, "reset_stats"):
                head.reset_stats()
            smp.smi_on = False
            time.sleep(0.5)
            dec.reset_spec_stats()
            t0 = time.perf_counter()
            for _ in range(STEPS - 1):
                t = pick(logits)
                logits = dec.step(t)
            torch.cuda.synchronize()
            t_dec = time.perf_counter() - t0
            smp.smi_on = True
            hs = head.mean_stats() if hasattr(head, "mean_stats") else {}
            sp = dict(dec.spec_stats)
            hit = f"{sp['hits']}/{sp['hits'] + sp['misses']}" if sp["launched"] else "off"
            max_d, max_s, ns = smp.disarm()
            row = {"prefill_tok_s": round(n / t_pre, 1), "prefill_s": round(t_pre, 2),
                   "decode_tok_s": round((STEPS - 1) / t_dec, 2), "decode_ms": round(t_dec / (STEPS - 1) * 1e3, 2),
                   "head_ms": round(hs.get("total_ms", 0.0), 2), "head_fallbacks": hs.get("fallbacks"),
                   "head_levels": hs.get("levels"), "sampler": args.sampler, "overlap_rows": dec.overlap_rows,
                   "overlap_hits": hit, "spec": sp,
                   "resident_layers": dec._plan(n + 1)[1] if dec.offload else len(dec.kv),
                   "kv_ring": dec.ring if dec.offload else None, "gpu_pool_mib": round(dec.kv_bytes / 2 ** 20, 1),
                   "max_dedicated_mib": max_d, "max_nvidia_smi_mib": smp.max_smi,
                   "max_shared_mib": max_s, "base_shared_mib": base.get("shared_mib"),
                   "spill_mib": round(max_s - base.get("shared_mib", 0.0), 1), "samples": ns,
                   "torch_peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20),
                   "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20)}
            out.setdefault(offload, {})[str(n)] = row
            print(f"[speed] {offload:<6} {n:>6} tok: prefill {row['prefill_tok_s']:7.1f} tok/s ({t_pre:6.1f} s) | decode "
                  f"{row['decode_tok_s']:5.2f} tok/s ({row['decode_ms']:.1f} ms: head {row['head_ms']:.1f}, "
                  f"{row['head_fallbacks']} FP16 fallbacks, rows {row['head_levels']}; overlap hits {hit}) | "
                  f"resident {row['resident_layers']} ring {row['kv_ring']} pool {row['gpu_pool_mib']:.0f} MiB | "
                  f"max dedicated {max_d:7.1f} MiB (nvidia-smi "
                  f"{smp.max_smi:.0f}) | shared {max_s:.1f} "
                  f"(spill {row['spill_mib']:+.1f}) | torch peak {row['torch_peak_alloc_mib']} / "
                  f"{row['torch_peak_reserved_mib']} MiB")
            json.dump(res, open(args.json, "w"), indent=1)
        dec.free()
        del dec
        torch.cuda.empty_cache()
    smp.stop = True


@torch.no_grad()
def phase_niah(args, model, tok, res):
    from shootout_kv_q4 import niah_cases
    cases = [c for c in niah_cases(tok, args.niah_tokens, 5) if c["kind"] == "single"]
    dec = make_decoder(model, args.max_ctx, "pinned")
    rows, ok = [], 0
    for c in cases:
        ids = torch.tensor([c["prompt"]])
        logits = dec.prefill(ids)
        out = []
        for _ in range(24):
            t = int(logits.argmax(-1))
            if t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
                break
            out.append(t)
            logits = dec.step(t)
        text = tok.decode(out)
        hit = str(c["number"]) in re.sub(r"[,\s]", "", text)
        ok += hit
        rows.append({"depth": c["depth"], "tokens": ids.shape[1], "number": c["number"], "answer": text, "pass": hit})
        print(f"[niah] depth {c['depth']:.2f}: {ids.shape[1]} tokens, needle {c['number']} -> {text!r} "
              f"{'PASS' if hit else 'FAIL'}")
    res["niah"] = {"score": f"{ok}/{len(cases)}", "cases": rows}
    print(f"[niah] {ok}/{len(cases)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["ref", "parity", "speed", "niah"], required=True)
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--offloads", nargs="+", default=["pinned", "none"])
    ap.add_argument("--lens", type=int, nargs="+", default=[512, 2048, 4096, 8192, 15360])
    ap.add_argument("--niah-tokens", type=int, default=15000)
    ap.add_argument("--head-sampler", choices=["greedy", "legacy"], default="greedy",
                    help="speed phase: tell the certified lm_head that decoding is greedy (default), or keep the "
                         "default mass guard at T = 1 (legacy, the behaviour before the certified head)")
    ap.add_argument("--sampler", choices=["greedy"] + list(SAMPLERS), default="greedy",
                    help="speed phase decode loop: greedy argmax, or the server sampler (seeded) at T 0.6 / 0.7 with "
                         "top-k 20 (the head is told; overrides --head-sampler)")
    ap.add_argument("--overlap-rows", type=int, default=None, help="head / GPU overlap rows (default: decoder default)")
    ap.add_argument("--no-overlap", action="store_true", help="head / GPU overlap off")
    ap.add_argument("--prefill-attn", choices=["flash", "fp32"], default=None,
                    help="prefill attention beyond 1,024 keys (default: the decoder default, flash); the parity "
                         "phase's stored reference was recorded with the fp32 path")
    ap.add_argument("--vram-budget-mib", type=int, default=None, help="pinned GPU pool budget (default: decoder default)")
    ap.add_argument("--kv-ring", type=int, default=None, help="pinned ring slots (default: decoder default)")
    ap.add_argument("--attn-grid", choices=["live", "full"], default=None, help="decode attention grid (A/B)")
    ap.add_argument("--tag", default="", help="suffix of the log / json names")
    args = ap.parse_args()
    global OVERLAP_ROWS, PREFILL_ATTN, POOL_OPTS
    POOL_OPTS = {"vram_budget_mib": args.vram_budget_mib, "kv_ring": args.kv_ring, "attn_grid": args.attn_grid}
    OVERLAP_ROWS = 0 if args.no_overlap else args.overlap_rows
    PREFILL_ATTN = args.prefill_attn
    os.makedirs("logs", exist_ok=True)
    name = f"logs/bench_kv_offload_{args.phase}{'_' + args.tag if args.tag else ''}"
    sys.stdout = Tee(f"{name}.log")
    args.json = f"{name}.json"
    res = {"args": {k: v for k, v in vars(args).items() if k != "json"}}
    model, tok = load_nf4_model(verbose=False)
    if (args.phase == "speed" and args.head_sampler == "greedy" and args.sampler == "greedy"
            and hasattr(model.lm_head, "set_sampling")):
        model.lm_head.set_sampling(temperature=0)               # every step below picks the argmax
    {"ref": phase_ref, "parity": phase_parity, "speed": phase_speed, "niah": phase_niah}[args.phase](args, model, tok, res)
    json.dump(res, open(args.json, "w"), indent=1)
    print(f"[done] {args.json}")


if __name__ == "__main__":
    main()
