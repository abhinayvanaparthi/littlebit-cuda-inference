"""
calib_dataset.py - Diverse, non-repeating calibration set + disjoint held-out split for Qwen3-8B quantization.

Domains (calibration split / held-out split never share source rows):
  prose : wikitext-2-raw-v1 articles            (train  / test)
  chat  : UltraChat-200k dialogues, Qwen3 chat template, enable_thinking=False
          (test_sft shard, seeded disjoint 50/50 row partition)
  code  : MBPP Python problems: docstring + solution + asserts   (train+validation+prompt / test)
  math  : GSM8K step-by-step reasoning, Qwen3 chat template      (train / test)

Each domain's documents are shuffled (seeded), tokenized, joined with <|endoftext|> (raw text) or the chat
template's own <|im_end|> terminators, and cut into consecutive seq_len windows: every token is used at most
once, so no sequence repeats. Each document contributes at most MAX_DOC_TOKENS tokens. Tokenized tensors are cached in ./calib_cache/ (gitignored); the parquet
downloads live in the normal Hugging Face cache.

Usage:
  from calib_dataset import load_calibration
  data = load_calibration(tokenizer)          # data["calib"] [128, 512], data["heldout"] [32, 512]
  python calib_dataset.py                     # build + print stats
"""

import hashlib
import json
import os
import random
import re

import torch

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_cache")
FORMAT_VERSION = 2
MAX_DOC_TOKENS = 512   # cap per document so long articles/dialogues cannot dominate a domain

# sequences per domain (calibration, held-out)
DEFAULT_MIX = {"prose": (40, 8), "chat": (40, 8), "code": (24, 8), "math": (24, 8)}
# Broader calibration candidate (shootout_nf4_recipes.py, "Option A"): 256 x 512, web prose (C4) instead of
# wikitext, and code doubled with Python instruction chats. Calibration only (held-out stays DEFAULT_MIX's).
BROAD_MIX = {"web": (64, 0), "chat": (64, 0), "code": (32, 0), "codechat": (32, 0), "math": (64, 0)}

SOURCES = {
    "wikitext": ("Salesforce/wikitext", {"train": ["wikitext-2-raw-v1/train-00000-of-00001.parquet"],
                                         "test": ["wikitext-2-raw-v1/test-00000-of-00001.parquet"]}),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", {"all": ["data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"]}),
    "mbpp": ("google-research-datasets/mbpp", {"train": ["full/train-00000-of-00001.parquet",
                                                          "full/validation-00000-of-00001.parquet",
                                                          "full/prompt-00000-of-00001.parquet"],
                                                "test": ["full/test-00000-of-00001.parquet"]}),
    "gsm8k": ("openai/gsm8k", {"train": ["main/train-00000-of-00001.parquet"],
                               "test": ["main/test-00000-of-00001.parquet"]}),
    "pycode": ("iamtarun/python_code_instructions_18k_alpaca",
               {"train": ["data/train-00000-of-00001-8b6e212f3e1ece96.parquet"]}),
}
C4_SHARD = ("allenai/c4", "en/c4-validation.00000-of-00008.json.gz")


def _rows(source, split):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    repo, splits = SOURCES[source]
    rows = []
    for fn in splits[split]:
        path = hf_hub_download(repo, fn, repo_type="dataset")
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def _c4_docs(limit=20000):
    import gzip
    from huggingface_hub import hf_hub_download
    docs = []
    with gzip.open(hf_hub_download(C4_SHARD[0], C4_SHARD[1], repo_type="dataset"), "rt", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            if len(t) > 200:
                docs.append(t)
            if len(docs) >= limit:
                break
    return docs


def load_c4_heldout(tokenizer, n_seqs, seq_len=512, seed=4321):
    """n_seqs x seq_len of C4 web text from validation shard 1 (calibration's BROAD_MIX uses shard 0): a general-prose
    held-out set that no calibration set has seen."""
    import gzip
    from huggingface_hub import hf_hub_download
    docs = []
    with gzip.open(hf_hub_download("allenai/c4", "en/c4-validation.00001-of-00008.json.gz", repo_type="dataset"),
                   "rt", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            if len(t) > 200:
                docs.append(t)
            if len(docs) >= 4000:
                break
    return _pack(docs, False, tokenizer, n_seqs, seq_len, seed)[0]


def _wikitext_articles(split):
    articles, cur = [], []
    for r in _rows("wikitext", split):
        line = r["text"]
        if re.match(r"^ = [^=].* = \n$", line) and cur:
            articles.append("".join(cur).strip())
            cur = []
        cur.append(line)
    if cur:
        articles.append("".join(cur).strip())
    return [a for a in articles if len(a) > 200]


def _chat(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)


def _documents(domain, split, tok, seed):
    """Returns (list_of_text_docs, is_chat)."""
    if domain == "prose":
        return _wikitext_articles("train" if split == "calib" else "test"), False
    if domain == "chat":
        rows = _rows("ultrachat", "all")
        idx = list(range(len(rows)))
        random.Random(seed + 7).shuffle(idx)
        half = len(idx) // 2
        part = idx[:half] if split == "calib" else idx[half:]
        return [_chat(tok, [{"role": m["role"], "content": m["content"]} for m in rows[i]["messages"]])
                for i in part[:4000]], True
    if domain == "code":
        rows = _rows("mbpp", "train" if split == "calib" else "test")
        docs = []
        for r in rows:
            tests = "\n".join(r["test_list"])
            docs.append(f'"""\n{r["text"].strip()}\n"""\n\n{r["code"].strip()}\n\n\n{tests}\n')
        return docs, False
    if domain == "web":
        assert split == "calib"
        return _c4_docs(), False
    if domain == "codechat":
        assert split == "calib"
        docs = []
        for r in _rows("pycode", "train"):
            inp = (r["input"] or "").strip()
            q = r["instruction"].strip() + (f"\n\nInput: {inp}" if inp else "")
            docs.append(_chat(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": r["output"]}]))
        return docs, True
    if domain == "math":
        rows = _rows("gsm8k", "train" if split == "calib" else "test")
        return [_chat(tok, [{"role": "user", "content": r["question"]},
                            {"role": "assistant", "content": r["answer"]}]) for r in rows], True
    raise KeyError(domain)


def _pack(docs, is_chat, tok, n_seqs, seq_len, seed):
    docs = list(docs)
    random.Random(seed).shuffle(docs)
    sep = [] if is_chat else [tok.convert_tokens_to_ids("<|endoftext|>")]
    need = n_seqs * seq_len
    stream, used = [], 0
    for d in docs:
        stream.extend(tok.encode(d, add_special_tokens=False)[:MAX_DOC_TOKENS] + sep)
        used += 1
        if len(stream) >= need:
            break
    if len(stream) < need:
        raise RuntimeError(f"not enough tokens: have {len(stream)}, need {need}")
    return torch.tensor(stream[:need], dtype=torch.long).view(n_seqs, seq_len), used


def _ngram_overlap(a, b, n=32):
    def grams(t):
        s = set()
        for row in t.tolist():
            for i in range(0, len(row) - n + 1, 8):
                s.add(hash(tuple(row[i:i + n])))
        return s
    return len(grams(a) & grams(b))


def _tokenizer_fingerprint(tok):
    """Stable across load paths (HF cache vs a checkpoint folder holding the same tokenizer files)."""
    probe = "Calibration probe: def f(x): return x**2  # 数学 <|im_start|>user\nHi<|im_end|>"
    return hashlib.sha1(json.dumps([len(tok), tok.encode(probe, add_special_tokens=False)]).encode()).hexdigest()[:12]


def load_calibration(tokenizer, mix=None, seq_len=512, seed=1234, verbose=True):
    mix = mix or DEFAULT_MIX
    key = json.dumps({"v": FORMAT_VERSION, "max_doc_tokens": MAX_DOC_TOKENS, "tok": _tokenizer_fingerprint(tokenizer),
                      "vocab": len(tokenizer),
                      "mix": mix, "seq_len": seq_len, "seed": seed}, sort_keys=True)
    tag = hashlib.sha1(key.encode()).hexdigest()[:10]
    path = os.path.join(CACHE_DIR, f"calib_{tag}.pt")
    if os.path.exists(path):
        data = torch.load(path)
        if verbose:
            print(f"[calib] loaded cached dataset {path}")
            print_stats(data)
        return data

    os.makedirs(CACHE_DIR, exist_ok=True)
    out = {"calib": [], "heldout": [], "calib_domains": [], "heldout_domains": [], "docs_used": {}}
    for di, (domain, (n_cal, n_held)) in enumerate(mix.items()):
        for split, n in (("calib", n_cal), ("heldout", n_held)):
            if n == 0:
                continue
            docs, is_chat = _documents(domain, split, tokenizer, seed)
            t, used = _pack(docs, is_chat, tokenizer, n, seq_len, seed + 31 * di + (0 if split == "calib" else 1))
            out[split].append(t)
            out[f"{split}_domains"].extend([domain] * n)
            out["docs_used"][f"{domain}/{split}"] = used
            if verbose:
                print(f"[calib] {domain:<5} {split:<7}: {n:3d} x {seq_len} tokens from {used} documents")
    out["calib"] = torch.cat(out["calib"])
    out["heldout"] = torch.cat(out["heldout"]) if out["heldout"] else None
    if out["heldout"] is None:                       # calibration-only mix: check against the default held-out
        out["heldout"] = load_calibration(tokenizer, verbose=False)["heldout"]
        out["heldout_domains"] = load_calibration(tokenizer, verbose=False)["heldout_domains"]
    out["meta"] = json.loads(key)
    out["meta"]["ngram32_overlap_calib_heldout"] = _ngram_overlap(out["calib"], out["heldout"])
    torch.save(out, path)
    if verbose:
        print(f"[calib] cached -> {path}")
        print_stats(out)
    return out


def print_stats(data):
    for split in ("calib", "heldout"):
        t = data[split]
        doms = data[f"{split}_domains"]
        counts = {d: doms.count(d) for d in dict.fromkeys(doms)}
        print(f"[calib] {split:<7}: {t.shape[0]} x {t.shape[1]} = {t.numel():,} tokens, "
              f"{len(torch.unique(t)):,} distinct token ids, mix {counts}")
    print(f"[calib] 32-gram windows shared between calib and held-out: "
          f"{data['meta']['ngram32_overlap_calib_heldout']}")


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
    d = load_calibration(tok)
    print(tok.decode(d["calib"][d["calib_domains"].index("chat")][:120]))
