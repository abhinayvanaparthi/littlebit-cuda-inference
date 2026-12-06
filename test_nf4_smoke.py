"""
test_nf4_smoke.py - 2-layer end-to-end smoke test of the Stage 4 runtime.

Needs the smoke checkpoint:
  .\\run_with_msvc.bat quantize_qwen3_nf4_hadamard.py --max-layers 2 --output-dir ./qwen3-8b-nf4-hadamard-smoke
Then:
  .\\run_with_msvc.bat test_nf4_smoke.py

Checks
  A. runtime == reference : fused-kernel model vs plain PyTorch FP16 Qwen3 layers built from the SAME
                            dequantized checkpoint weights (isolates kernel / loader / fusion bugs)
  B. quantization quality : both vs the original FP16 layers (update SQNR on held-out text)
  C. KV-cache decode      : prefill(n) + 8 single-token decode steps == prefill(n + 8)
  D. generate() loop      : the Stage 3 prefill/decode loop runs end to end (2 layers -> gibberish text expected)
"""

import json
import math
import os
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

from calib_dataset import load_calibration
from cuda_nf4_hadamard_ops import BlockRHT, dequant_ref
from run_qwen3_int2 import generate
from run_qwen3_nf4 import load_nf4_model

DEV = "cuda:0"
CKPT = sys.argv[1] if len(sys.argv) > 1 else "./qwen3-8b-nf4-hadamard-smoke"


def sqnr(sig, noise):
    return 10 * math.log10(sig / max(noise, 1e-30))


def build_reference_layers(model, cfg, n_layers, dequantized):
    """Plain transformers Qwen3DecoderLayer stack: dequantized NF4 weights (True) or original FP16 (False)."""
    layers = []
    index = json.load(open(hf_hub_download("Qwen/Qwen3-8B", "model.safetensors.index.json", local_files_only=True)))
    wmap = index["weight_map"]
    for li in range(n_layers):
        ref = Qwen3DecoderLayer(cfg, li).to(DEV, torch.float16).eval()
        src = model.model.layers[li]
        ref.input_layernorm.weight.data.copy_(src.input_layernorm.weight)
        ref.post_attention_layernorm.weight.data.copy_(src.post_attention_layernorm.weight)
        ref.self_attn.q_norm.weight.data.copy_(src.self_attn.q_norm.weight)
        ref.self_attn.k_norm.weight.data.copy_(src.self_attn.k_norm.weight)
        if dequantized:
            def deq(m):
                return BlockRHT(m.signs.float()).inv(dequant_ref(m.qweight, m.scales, m.lut)).half()
            qkv = deq(src.self_attn.qkv_proj)
            q, k, v = qkv.split([src.self_attn.q_size, src.self_attn.kv_size, src.self_attn.kv_size], 0)
            g, u = deq(src.mlp.gate_up_proj).chunk(2, 0)
            for mod, w in ((ref.self_attn.q_proj, q), (ref.self_attn.k_proj, k), (ref.self_attn.v_proj, v),
                           (ref.self_attn.o_proj, deq(src.self_attn.o_proj)), (ref.mlp.gate_proj, g),
                           (ref.mlp.up_proj, u), (ref.mlp.down_proj, deq(src.mlp.down_proj))):
                mod.weight.data.copy_(w)
        else:
            pre = f"model.layers.{li}."
            for sf in {wmap[k] for k in wmap if k.startswith(pre)}:
                with safe_open(hf_hub_download("Qwen/Qwen3-8B", sf, local_files_only=True), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k.startswith(pre) and k.endswith("proj.weight"):
                            ref.get_submodule(k[len(pre):-len(".weight")]).weight.data.copy_(f.get_tensor(k))
        layers.append(ref)
    return layers


@torch.no_grad()
def run_reference(layers, model, x):
    pos = torch.arange(x.shape[1], device=DEV).unsqueeze(0)
    pe = model.model.rotary_emb(x, pos)
    for layer in layers:
        out = layer(x, attention_mask=None, position_embeddings=pe, position_ids=pos)
        x = out[0] if isinstance(out, tuple) else out
    return model.model.norm(x)


@torch.no_grad()
def main():
    if not os.path.exists(os.path.join(CKPT, "model.safetensors.index.json")):
        sys.exit(f"missing {CKPT}; run the 2-layer quantization first")
    model, tok = load_nf4_model(CKPT)
    cfg = model.config
    n = cfg.num_hidden_layers
    ok = True

    data = load_calibration(tok, verbose=False)
    ids = data["heldout"][::8, :256].to(DEV)          # 4 held-out sequences (one per domain) x 256 tokens
    x = model.model.embed_tokens(ids)

    # ---- A + B ----
    h_rt = model.model(inputs_embeds=x, use_cache=False).last_hidden_state.float()
    deq_layers = build_reference_layers(model, cfg, n, dequantized=True)
    h_deq = run_reference(deq_layers, model, x).float()
    del deq_layers
    fp_layers = build_reference_layers(model, cfg, n, dequantized=False)
    h_fp = run_reference(fp_layers, model, x).float()
    del fp_layers
    torch.cuda.empty_cache()

    err_a = (h_rt - h_deq).abs().max().item()
    sq_a = sqnr(h_deq.pow(2).sum().item(), (h_rt - h_deq).pow(2).sum().item())
    sq_rt = sqnr(h_fp.pow(2).sum().item(), (h_rt - h_fp).pow(2).sum().item())
    sq_deq = sqnr(h_fp.pow(2).sum().item(), (h_deq - h_fp).pow(2).sum().item())
    passA = sq_a > 40.0
    ok &= passA
    print(f"\nA. runtime vs dequantized PyTorch reference ({n} layers, 4 x 256 held-out tokens, after final norm)")
    print(f"   max_abs_err {err_a:.3e} | SQNR {sq_a:.1f} dB | max|h| {h_deq.abs().max().item():.1f}  -> {'PASS' if passA else 'FAIL'} (> 40 dB)")
    print(f"B. vs original FP16 layers: runtime {sq_rt:.2f} dB, dequantized reference {sq_deq:.2f} dB "
          f"(difference {abs(sq_rt - sq_deq):.2f} dB = kernel rounding vs quantization error)")
    passB = abs(sq_rt - sq_deq) < 0.5
    ok &= passB

    # ---- C ----
    seq = ids[:1, :40]
    full = model(input_ids=seq, use_cache=False).logits.float()[0, -8:]
    cache = DynamicCache()
    out = model(input_ids=seq[:, :32], past_key_values=cache, use_cache=True)
    steps = []
    for t in range(32, 40):
        out = model(input_ids=seq[:, t:t + 1], past_key_values=cache, use_cache=True)
        steps.append(out.logits.float()[0, -1])
    inc = torch.stack(steps)
    err_c = (inc - full).abs().max().item()
    agree = (inc.argmax(-1) == full.argmax(-1)).float().mean().item()
    passC = err_c < 0.05 * full.abs().max().item() and agree == 1.0
    ok &= passC
    print(f"C. KV-cache decode vs full prefill (8 steps): max |dlogit| {err_c:.3e} "
          f"(max|logit| {full.abs().max().item():.1f}), argmax agreement {agree * 100:.0f}% -> {'PASS' if passC else 'FAIL'}")

    # ---- D ----
    print("D. generate() loop (2-layer model: text is expected to be gibberish):")
    generate(model=model, tokenizer=tok, prompt="The capital of France is", max_new_tokens=16)

    print("\nSMOKE TEST:", "ALL PASS" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
