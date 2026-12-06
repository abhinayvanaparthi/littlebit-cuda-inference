"""
quantize_qwen3_nf4_hadamard.py - Stage 4 quantizer for Qwen3-8B:
  randomized block-128 Hadamard incoherence rotation + NF4 (symmetric, FP16 scale per 128) + Blocked GPTQ.

Recipe (per decoder layer, sequential like Stage 3 so each Hessian sees already-quantized upstream weights):
  1. FP16 reference pass  -> reference outputs (for the per-layer report) + H_qkv
  2. quantize fused QKV   [6144 x 4096]  (q, k, v share input -> one Hessian, one sign vector)
  3. H_o   -> quantize o_proj     [4096 x 4096]
  4. H_gu  -> quantize fused Gate+Up [24576 x 4096] (gate rows then up rows)
  5. H_down-> quantize down_proj  [4096 x 12288]
  6. quantized pass -> next layer inputs + update SQNR vs the FP16 reference
GPTQ: Cholesky-damped (1% mean diag), actorder, blocksize 128, static groups (scales searched up front with
activation-weighted clip search over alpha in [0.5, 1.0]); everything in the rotated space
W' = W R^T, H' = R H R^T, R = blockdiag(H_128) diag(signs).

VRAM: the FP16 layer is parked in CPU RAM during every GPTQ solve and Hessians are permuted/damped on CPU,
so the peak (down_proj Cholesky: 2 x 576 MiB + W) stays under the 1.8 GB cap; it is measured per layer.
RAM: calibration activations (128 x 512 x 4096 FP16 = 512 MB) x3 + one 8-layer shard buffer.

Output ./qwen3-8b-nf4-hadamard/ (gitignored): model-layers-XX-YY.safetensors shards, model-embed-head.safetensors,
model.safetensors.index.json (metadata: format, seeds, calibration, per-layer stats) + config/tokenizer files.

Run:  .\\run_with_msvc.bat quantize_qwen3_nf4_hadamard.py                (all 36 layers)
      .\\run_with_msvc.bat quantize_qwen3_nf4_hadamard.py --max-layers 2 --output-dir ./qwen3-8b-nf4-hadamard-smoke
"""

import argparse
import json
import math
import os
import shutil
import time

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

from calib_dataset import load_calibration
from cuda_nf4_hadamard_ops import (GROUP_SIZE, HADAMARD_BLOCK, NF4_LEVELS, BlockRHT, pack_nf4, random_signs)

DEV = "cuda:0"
MIB = 1024 ** 2
CPU_CHOLESKY_ABOVE_K = 8192
FORMAT = "nf4_hadamard_g128_gptq"
FORMAT_VERSION = 1
SIGN_SLOTS = {"self_attn.qkv_proj": 0, "self_attn.o_proj": 1, "mlp.gate_up_proj": 2, "mlp.down_proj": 3}


def sign_seed(base_seed, layer_idx, name):
    return base_seed + 1000 * layer_idx + SIGN_SLOTS[name]


# ----------------------------------------------------------------------------------------------
# NF4 GPTQ (rotated space)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def nf4_scale_search(W_cpu, Hdiag, lut, mids, chunk=1024):
    """Per-group FP16 absmax scale with activation-weighted clip search (rows streamed from CPU).
    Returns fp32 [N, K/128] on GPU."""
    N, K = W_cpu.shape
    ng = K // GROUP_SIZE
    a2 = Hdiag.clamp(min=1e-8).view(1, ng, GROUP_SIZE)
    out = torch.empty(N, ng, device=DEV)
    for r in range(0, N, chunk):
        Wg = W_cpu[r:r + chunk].to(DEV).reshape(-1, ng, GROUP_SIZE)
        amax = Wg.abs().amax(-1).clamp(min=1e-8)
        best_loss = torch.full_like(amax, float("inf"))
        best = torch.empty_like(amax)
        for a in torch.linspace(0.50, 1.00, 11).tolist():
            s = (amax * a).half().float()
            q = lut[torch.bucketize(Wg / s.unsqueeze(-1), mids)] * s.unsqueeze(-1)
            loss = ((Wg - q).pow(2) * a2).sum(-1)
            m = loss < best_loss
            best_loss = torch.where(m, loss, best_loss)
            best = torch.where(m, s, best)
        out[r:r + chunk] = best
    return out


@torch.no_grad()
def gptq_nf4(W_cpu, Hr_cpu, lut, blocksize=128, damp_ratio=0.01):
    """W_cpu: rotated FP32 weight [N, K] in CPU RAM. Hr_cpu: rotated FP32 Hessian [K, K] in CPU RAM.
    GPU residency is staged: Cholesky factors first (no weights on GPU), then U + one permuted weight copy.
    Returns (codes uint8 [N, K] on GPU, scales fp32 [N, K/128] on GPU, exactly FP16-representable)."""
    N, K = W_cpu.shape
    mids = (lut[1:] + lut[:-1]) / 2
    diag_cpu = Hr_cpu.diagonal().clone()
    scales = nf4_scale_search(W_cpu, diag_cpu.to(DEV), lut, mids)

    perm = torch.argsort(diag_cpu, descending=True)
    invperm = torch.argsort(perm)
    Hp = Hr_cpu.index_select(0, perm).index_select(1, perm)
    Hp.diagonal().add_(damp_ratio * diag_cpu.mean())
    # The Cholesky chain keeps 3 K x K matrices alive (1.69 GiB for down_proj's K = 12288), so large K
    # is factored on the CPU (~10 s) and only U is uploaded; K = 4096 (64 MiB each) runs on the GPU.
    chol_dev = "cpu" if K > CPU_CHOLESKY_ABOVE_K else DEV
    Hp = Hp.to(chol_dev)
    for attempt in range(4):
        L, info = torch.linalg.cholesky_ex(Hp)
        if int(info) == 0:
            break
        Hp.diagonal().add_(damp_ratio * diag_cpu.mean() * (10 ** attempt))
        print(f"        Cholesky retry {attempt + 1}: raised damping")
    del Hp
    Hinv = torch.cholesky_inverse(L)
    del L
    U = torch.linalg.cholesky(Hinv, upper=True)
    del Hinv
    U = U.to(DEV)
    torch.cuda.empty_cache()

    W = W_cpu.index_select(1, perm).to(DEV)
    group_of = (perm // GROUP_SIZE).tolist()
    codes = torch.empty(N, K, dtype=torch.uint8, device=DEV)
    for i in range(0, K, blocksize):
        i_end = min(i + blocksize, K)
        W1 = W[:, i:i_end]
        U1 = U[i:i_end, i:i_end]
        Err = torch.empty_like(W1)
        for j in range(i_end - i):
            s = scales[:, group_of[i + j]]
            w = W1[:, j]
            c = torch.bucketize(w / s, mids)
            q = lut[c] * s
            codes[:, i + j] = c.to(torch.uint8)
            err = (w - q) / U1[j, j]
            W1[:, j:] -= err.unsqueeze(1) * U1[j, j:].unsqueeze(0)
            Err[:, j] = err
        if i_end < K:
            W[:, i_end:] -= Err @ U[i:i_end, i_end:]
    del U, W
    codes = codes[:, invperm.to(DEV)]
    return codes, scales


@torch.no_grad()
def finalize_weight(codes, scales, lut, rot, W_orig_cpu, H_cpu, chunk=1024):
    """Dequantize + un-rotate in row chunks (bounded VRAM). Returns (W_hat fp16 GPU [N, K], metrics)."""
    N, K = codes.shape
    Hd = H_cpu.to(DEV)
    W_hat = torch.empty(N, K, dtype=torch.float16, device=DEV)
    acc = dict(w2=0.0, d2=0.0, sig=0.0, noise=0.0)
    for r in range(0, N, chunk):
        w = rot.inv(lut[codes[r:r + chunk].long()] * scales[r:r + chunk].repeat_interleave(GROUP_SIZE, 1))
        wo = W_orig_cpu[r:r + chunk].to(DEV)
        d = wo - w
        acc["w2"] += wo.double().pow(2).sum().item()
        acc["d2"] += d.double().pow(2).sum().item()
        acc["sig"] += ((wo @ Hd) * wo).double().sum().item()
        acc["noise"] += ((d @ Hd) * d).double().sum().item()
        W_hat[r:r + chunk] = w.half()
        del w, wo, d
    del Hd
    return W_hat, {"weight_sqnr_db": 10 * math.log10(acc["w2"] / max(acc["d2"], 1e-30)),
                   "out_sqnr_db": 10 * math.log10(acc["sig"] / max(acc["noise"], 1e-30))}


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Stage 4 NF4 + Hadamard GPTQ quantizer for Qwen3-8B")
    ap.add_argument("--repo-id", default="Qwen/Qwen3-8B")
    ap.add_argument("--output-dir", default="./qwen3-8b-nf4-hadamard")
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--blocksize", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261206, help="base seed for the per-layer sign vectors")
    ap.add_argument("--layers-per-shard", type=int, default=8)
    ap.add_argument("--vram-cap-gb", type=float, default=1.8)
    args = ap.parse_args()

    t_start = time.perf_counter()
    os.makedirs(args.output_dir, exist_ok=True)
    print("=" * 96)
    print("STAGE 4 QUANTIZER: randomized Hadamard(128) + NF4 G=128 + Blocked GPTQ (actorder)")
    print(f"Output: {os.path.abspath(args.output_dir)}")
    print("=" * 96)

    for fn in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
               "vocab.json", "merges.txt"]:
        try:
            shutil.copy(hf_hub_download(args.repo_id, fn, local_files_only=True), os.path.join(args.output_dir, fn))
        except Exception as e:
            print(f"  note: {fn}: {e}")
    cfg = AutoConfig.from_pretrained(args.repo_id, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(args.repo_id, local_files_only=True)
    n_layers = cfg.num_hidden_layers if args.max_layers is None else min(args.max_layers, cfg.num_hidden_layers)
    lut = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=DEV)

    # ---- calibration ----
    data = load_calibration(tok, seq_len=512, verbose=True)
    calib = data["calib"]
    S, T = calib.shape
    index_file = hf_hub_download(args.repo_id, "model.safetensors.index.json", local_files_only=True)
    wmap = json.load(open(index_file, encoding="utf-8"))["weight_map"]
    with safe_open(hf_hub_download(args.repo_id, wmap["model.embed_tokens.weight"], local_files_only=True),
                   framework="pt", device="cpu") as f:
        emb = f.get_tensor("model.embed_tokens.weight").to(torch.float16)
    inps = F.embedding(calib, emb)
    del emb
    print(f"[calib] layer-0 inputs {tuple(inps.shape)} ({inps.numel() * 2 / MIB:.0f} MiB CPU)")

    rope = Qwen3RotaryEmbedding(cfg).to(DEV)
    mb = args.micro_batch
    pos = torch.arange(T, device=DEV).unsqueeze(0)
    pe = rope(torch.empty(1, T, cfg.hidden_size, device=DEV, dtype=torch.float16), pos)

    def batches():
        for b in range(0, S, mb):
            yield b, inps[b:b + mb].to(DEV, non_blocking=True)

    hd = cfg.head_dim
    q_rows, kv_rows = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd
    layer_stats, shard_buf, weight_map = [], {}, {}
    shard_first = 0

    def flush_shard(last_layer):
        nonlocal shard_buf, shard_first
        if not shard_buf:
            return
        name = f"model-layers-{shard_first:02d}-{last_layer:02d}.safetensors"
        save_file(shard_buf, os.path.join(args.output_dir, name))
        for k in shard_buf:
            weight_map[k] = name
        print(f"      wrote {name} ({sum(t.numel() * t.element_size() for t in shard_buf.values()) / MIB:.0f} MiB)")
        shard_buf, shard_first = {}, last_layer + 1

    def quantize_into(layer, li, name, W_parts, H_cpu, out_prefix):
        """Rotate + GPTQ a (possibly fused) weight, store packed tensors, write dequantized weights back.
        H_cpu: Hessian in CPU RAM (callers move it off the GPU first)."""
        seed = sign_seed(args.seed, li, name)
        signs = random_signs(W_parts[0][1].weight.shape[1], seed)
        rot = BlockRHT(signs)
        W_orig = torch.cat([p.weight.data for _, p in W_parts], 0).float().cpu()
        layer.to("cpu")                                    # park the FP16 layer for the whole solve
        torch.cuda.empty_cache()
        Hr = rot.conj(H_cpu)                               # CPU
        Wr = rot.fwd(W_orig)                               # CPU
        codes, scales = gptq_nf4(Wr, Hr, lut, blocksize=args.blocksize)
        del Wr, Hr
        W_hat, metrics = finalize_weight(codes, scales, lut, rot, W_orig, H_cpu)   # original space, fp16
        del W_orig
        torch.cuda.empty_cache()
        layer.to(DEV)
        r0 = 0
        for _, p in W_parts:
            n = p.weight.shape[0]
            p.weight.data.copy_(W_hat[r0:r0 + n])
            r0 += n
        shard_buf[f"{out_prefix}.qweight"] = pack_nf4(codes.cpu())     # int64 widening stays in CPU RAM
        shard_buf[f"{out_prefix}.scales"] = scales.half().cpu()
        shard_buf[f"{out_prefix}.signs"] = signs.to(torch.int8)
        del codes, scales, W_hat
        torch.cuda.empty_cache()
        return {**metrics, "seed": seed}

    print(f"\n[quant] {n_layers} layers, {S} x {T} calibration tokens, micro-batch {mb}, "
          f"VRAM cap {args.vram_cap_gb:.1f} GB")
    for li in range(n_layers):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        layer = Qwen3DecoderLayer(cfg, layer_idx=li).to(device=DEV, dtype=torch.float16).eval()
        prefix = f"model.layers.{li}."
        for sf in sorted({wmap[k] for k in wmap if k.startswith(prefix)}):
            with safe_open(hf_hub_download(args.repo_id, sf, local_files_only=True), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith(prefix):
                        mod = layer
                        parts = k[len(prefix):].split(".")
                        for p in parts[:-1]:
                            mod = getattr(mod, p)
                        getattr(mod, parts[-1]).data.copy_(f.get_tensor(k).to(DEV, torch.float16))
        attn, mlp = layer.self_attn, layer.mlp
        stats = {"layer": li}
        Hbox = {}
        phase_peaks = {}

        def mark(phase):
            phase_peaks[phase] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
            torch.cuda.reset_peak_memory_stats()

        def new_H(dim):
            Hbox["H"] = torch.zeros(dim, dim, device=DEV)
            return Hbox["H"]

        def acc_H(m, a):
            x2 = a[0].reshape(-1, a[0].shape[-1]).float()
            Hbox["H"].addmm_(x2.T, x2)

        def to_cpu():
            h = Hbox.pop("H").cpu()
            torch.cuda.empty_cache()
            return h

        def attn_fwd(x):
            return attn(hidden_states=layer.input_layernorm(x), attention_mask=None,
                        position_embeddings=pe, position_ids=pos)[0]

        # 1) FP16 reference outputs + H_qkv
        new_H(cfg.hidden_size)
        hk = attn.q_proj.register_forward_pre_hook(acc_H)
        ref = torch.empty_like(inps)
        for b, x in batches():
            out = layer(x, attention_mask=None, position_embeddings=pe, position_ids=pos)
            ref[b:b + mb] = (out[0] if isinstance(out, tuple) else out).cpu()
        hk.remove()
        mark("fwd_ref_Hqkv")
        stats["qkv"] = quantize_into(layer, li, "self_attn.qkv_proj",
                                     [("q", attn.q_proj), ("k", attn.k_proj), ("v", attn.v_proj)], to_cpu(),
                                     f"model.layers.{li}.self_attn.qkv_proj")
        mark("gptq_qkv")

        # 2) H_o (after quantized qkv)
        new_H(q_rows)
        hk = attn.o_proj.register_forward_pre_hook(acc_H)
        for b, x in batches():
            attn_fwd(x)
        hk.remove()
        mark("fwd_Ho")
        stats["o"] = quantize_into(layer, li, "self_attn.o_proj", [("o", attn.o_proj)], to_cpu(),
                                   f"model.layers.{li}.self_attn.o_proj")
        mark("gptq_o")

        # 3) H_gate_up (after quantized attention)
        H = new_H(cfg.hidden_size)
        for b, x in batches():
            h = layer.post_attention_layernorm(x + attn_fwd(x)).reshape(-1, cfg.hidden_size).float()
            H.addmm_(h.T, h)
        del H, h
        mark("fwd_Hgu")
        stats["gate_up"] = quantize_into(layer, li, "mlp.gate_up_proj", [("gate", mlp.gate_proj), ("up", mlp.up_proj)],
                                         to_cpu(), f"model.layers.{li}.mlp.gate_up_proj")
        mark("gptq_gate_up")

        # 4) H_down (after quantized gate/up)
        new_H(cfg.intermediate_size)
        hk = mlp.down_proj.register_forward_pre_hook(acc_H)
        for b, x in batches():
            mlp(layer.post_attention_layernorm(x + attn_fwd(x)))
        hk.remove()
        mark("fwd_Hdown")
        stats["down"] = quantize_into(layer, li, "mlp.down_proj", [("down", mlp.down_proj)], to_cpu(),
                                      f"model.layers.{li}.mlp.down_proj")
        mark("gptq_down")
        torch.cuda.empty_cache()

        # 5) quantized pass -> next inputs, update SQNR vs FP16 reference
        noise = sig = 0.0
        for b, x in batches():
            out = layer(x, attention_mask=None, position_embeddings=pe, position_ids=pos)
            out = out[0] if isinstance(out, tuple) else out
            r = ref[b:b + mb].to(DEV).float()
            noise += (out.float() - r).pow(2).double().sum().item()
            sig += (r - x.float()).pow(2).double().sum().item()
            inps[b:b + mb] = out.cpu()
        del ref
        for nm in ("input_layernorm", "post_attention_layernorm"):
            shard_buf[f"model.layers.{li}.{nm}.weight"] = getattr(layer, nm).weight.data.cpu().clone()
        shard_buf[f"model.layers.{li}.self_attn.q_norm.weight"] = attn.q_norm.weight.data.cpu().clone()
        shard_buf[f"model.layers.{li}.self_attn.k_norm.weight"] = attn.k_norm.weight.data.cpu().clone()

        mark("fwd_final")
        peak = max(phase_peaks.values())
        stats["phase_peaks_gib"] = phase_peaks
        stats.update(update_sqnr_db=10 * math.log10(sig / max(noise, 1e-30)), out_std=inps.float().std().item(),
                     peak_vram_gib=peak, seconds=time.perf_counter() - t0)
        layer_stats.append(stats)
        flag = "" if peak < args.vram_cap_gb else f"  !! over {args.vram_cap_gb} GB cap: {phase_peaks}"
        print(f"  layer {li:2d} | {stats['seconds']:5.1f}s | updSQNR {stats['update_sqnr_db']:6.2f} dB | "
              f"oSQNR qkv/o/gu/down {stats['qkv']['out_sqnr_db']:.1f}/{stats['o']['out_sqnr_db']:.1f}/"
              f"{stats['gate_up']['out_sqnr_db']:.1f}/{stats['down']['out_sqnr_db']:.1f} dB | "
              f"out std {stats['out_std']:.3f} | peak {peak:.2f} GiB{flag}", flush=True)
        del layer, attn, mlp
        torch.cuda.empty_cache()
        if (li + 1) % args.layers_per_shard == 0 or li == n_layers - 1:
            flush_shard(li)

    # ---- embeddings / head / final norm / LUT ----
    tail = {"nf4_lut": torch.tensor(NF4_LEVELS, dtype=torch.float32)}
    for k in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"):
        with safe_open(hf_hub_download(args.repo_id, wmap[k], local_files_only=True), framework="pt", device="cpu") as f:
            tail[k] = f.get_tensor(k).to(torch.float16)
    save_file(tail, os.path.join(args.output_dir, "model-embed-head.safetensors"))
    for k in tail:
        weight_map[k] = "model-embed-head.safetensors"
    del tail

    metadata = {
        "quantization": FORMAT,
        "format_version": FORMAT_VERSION,
        "num_layers_quantized": n_layers,
        "group_size": GROUP_SIZE,
        "hadamard_block": HADAMARD_BLOCK,
        "packing": "qweight int32 [rows, K/8]; code of column 8w+i in bits 4i..4i+3 (rotated space)",
        "fused_layout": {"self_attn.qkv_proj": [q_rows, kv_rows, kv_rows],
                         "mlp.gate_up_proj": [cfg.intermediate_size, cfg.intermediate_size]},
        "rotation": "x' = blockdiag(H128/sqrt(128)) (signs * x); W' = W R^T; signs int8 per fused linear",
        "sign_seed": f"base_seed + 1000 * layer + slot {SIGN_SLOTS}",
        "base_seed": args.seed,
        "gptq": {"actorder": True, "blocksize": args.blocksize, "damp": 0.01, "clip_alphas": "linspace(0.5,1,11)"},
        "calibration": {**data["meta"], "sequences": S, "seq_len": T,
                        "distinct_tokens": int(len(torch.unique(calib))),
                        "mix": {d: data["calib_domains"].count(d) for d in dict.fromkeys(data["calib_domains"])}},
        "layer_stats": layer_stats,
        "total_seconds": time.perf_counter() - t_start,
    }
    with open(os.path.join(args.output_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "weight_map": weight_map}, f, indent=2)
    with open(os.path.join(args.output_dir, "quant_config.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in metadata.items() if k != "layer_stats"}, f, indent=2)

    tot = time.perf_counter() - t_start
    peak_all = max(s["peak_vram_gib"] for s in layer_stats)
    print("=" * 96)
    print(f"DONE: {n_layers} layers in {tot / 60:.1f} min | max per-layer peak VRAM {peak_all:.2f} GiB | "
          f"mean updSQNR {sum(s['update_sqnr_db'] for s in layer_stats) / n_layers:.2f} dB")
    print("=" * 96)


if __name__ == "__main__":
    main()
