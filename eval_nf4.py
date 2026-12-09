# eval_nf4.py - Stage 4 (Hadamard + NF4) copy of eval_int2.py: same 3 questions and sampling,
# so answers and tok/s compare directly with Stage 3.
# Run:  .\run_with_msvc.bat eval_nf4.py [--checkpoint-dir ./qwen3-8b-nf4-stage5] [--max-cache-len 2560] [--kv-fp16] [--no-tc-prefill] [--no-cuda-graph] [--fp16-head]
#       [--head-topk 512] [--seed 0]
import argparse
import time
import torch
from cuda_nf4_hadamard_ops import set_prefill_tc
from run_qwen3_nf4 import DEFAULT_HEAD_GUARD, DEFAULT_HEAD_TOPK, add_kv_args, build_decoder, kv_kwargs, load_nf4_model
from text_stream import TokenTextStream, console_utf8

console_utf8()          # a cp1252 Windows console cannot print emoji / U+FFFD

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint-dir", default="./qwen3-8b-nf4-hadamard")
add_kv_args(ap)                       # --max-ctx / --max-cache-len, --kv-offload, --kv-fp16
ap.add_argument("--no-tc-prefill", action="store_true", help="CUDA-core NF4 prefill instead of the tensor-core path")
ap.add_argument("--no-cuda-graph", action="store_true")
ap.add_argument("--fp16-head", action="store_true")
ap.add_argument("--head-topk", type=int, default=DEFAULT_HEAD_TOPK)
ap.add_argument("--head-guard", type=float, default=DEFAULT_HEAD_GUARD)
ap.add_argument("--seed", type=int, default=None, help="seed the sampler per question (seed + question index)")
args = ap.parse_args()

model, tokenizer = load_nf4_model(args.checkpoint_dir, fp16_head=args.fp16_head, head_topk=args.head_topk,
                                   head_guard=args.head_guard)
model.eval()
if args.no_tc_prefill:
    set_prefill_tc(enabled=False)
decoder = build_decoder(model, args.max_cache_len, cuda_graph=not args.no_cuda_graph, **kv_kwargs(args))

questions = [
    "Explain the difference between a CPU and a GPU in 3 short bullet points.",
    "Write a Python function to check if a word is a palindrome, and give one example.",
    "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left? Explain briefly."
]

stop_ids = {tokenizer.eos_token_id, 151643, 151645}


def apply_repetition_penalty_(logits, seen, rep_penalty):
    """In place, on the GPU, no host sync. For every id already in the context: logit / rep_penalty if the
    logit is > 0, else logit * rep_penalty -- the same fp16 ops as the old per-token Python loop."""
    penalized = torch.where(logits > 0, logits / rep_penalty, logits * rep_penalty)
    logits.copy_(torch.where(seen, penalized, logits))


def generate_reply(prompt_text, max_new_tokens=160, temperature=0.7, top_p=0.9, rep_penalty=1.15):
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids
    generated = input_ids[0].tolist()
    if decoder.capacity:
        max_new_tokens = min(max_new_tokens, decoder.capacity - len(generated))
    t0 = time.perf_counter()
    stream = TokenTextStream(tokenizer)          # emits whole characters only (multi-token UTF-8 sequences)
    if hasattr(model.lm_head, "set_sampling"):   # full-vocabulary softmax (no top-k): the head's mass guard at T
        model.lm_head.set_sampling(temperature=temperature, top_k=0, top_p=top_p, repetition_penalty=rep_penalty)

    with torch.no_grad():
        logits = decoder.prefill(input_ids)
        seen = torch.zeros_like(logits, dtype=torch.bool)
        seen[0, input_ids[0].to(seen.device)] = True

        for _ in range(max_new_tokens):
            apply_repetition_penalty_(logits, seen, rep_penalty)

            probs = torch.softmax(logits / temperature, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, stable=True)   # ties: lowest id first
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = cum_probs - sorted_probs > top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            next_tok = sorted_idx.gather(-1, torch.multinomial(sorted_probs, 1))

            tok_id = next_tok.item()
            if tok_id in stop_ids:
                break
            generated.append(tok_id)
            seen[0, tok_id] = True
            text = stream.push(tok_id)
            if text:
                print(text, end="", flush=True)

            logits = decoder.step(tok_id)

    print(stream.flush(), end="", flush=True)
    elapsed = time.perf_counter() - t0
    new_tokens = len(generated) - input_ids.shape[1]
    return new_tokens, elapsed


for i, q in enumerate(questions, 1):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": q}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print(f"\n[{i}] Q: {q}\n    A: ", end="", flush=True)
    if args.seed is not None:
        torch.manual_seed(args.seed + i)
    n_tok, dt = generate_reply(prompt)
    print(f"\n    ({n_tok} tokens in {dt:.1f}s -> {n_tok / max(dt, 1e-6):.2f} tok/s)\n" + "-" * 70)

print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB allocated, "
      f"{torch.cuda.max_memory_reserved() / (1024**3):.2f} GB reserved / 4.00 GB")
if hasattr(model.lm_head, "mean_stats"):
    st = model.lm_head.mean_stats()
    print(f"lm_head per call: {st['total_ms']:.2f} ms (GPU wait + D2H {st['d2h_ms']:.2f}, INT8 scout + top-K "
          f"{st['scout_ms']:.2f}, FP16 re-score {st['rescore_ms']:.2f}) over {st['calls']} calls, "
          f"{model.lm_head.mode_name()}, rows re-scored {st['levels']} ({st['fallbacks']} full-FP16 fallbacks)")
try:
    import psutil
    mi = psutil.Process().memory_info()
    print(f"CPU RAM: {mi.rss / 1024 ** 3:.2f} GiB working set, {mi.private / 1024 ** 3:.2f} GiB private, "
          f"peak working set {mi.peak_wset / 1024 ** 3:.2f} GiB")
except ImportError:
    pass
