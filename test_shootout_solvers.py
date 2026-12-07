"""
test_shootout_solvers.py - fast synthetic checks of the shootout_nf4_recipes.py solver pieces (seconds, < 50 MB VRAM).
  1. gptq() with the NF4 LUT and G=128 == quantize_qwen3_nf4_hadamard.gptq_nf4 (the Stage 4 quantizer), bit-exact codes
  2. gptaq_target: C = H returns W exactly; with C != H it lowers ||W* X_q - W X_fp|| vs plain W
  3. fit_lut: lower Hessian-diagonal-weighted rounding error than NF4 on the same data
  4. polish: objective (W - Q) H (W - Q)^T never increases and the codes stay in 0..15
  5. gptaq_target (now in quantize_qwen3_nf4_hadamard, lower peak memory) == the formula the shootout's Bd ran with,
     bit-exact, at damp 0.01 and 0.1
Run:  .\\run_with_msvc.bat test_shootout_solvers.py
"""
import torch

from cuda_nf4_hadamard_ops import NF4_LEVELS
from quantize_qwen3_nf4_hadamard import gptq_nf4
from shootout_nf4_recipes import DEV, fit_lut, gptaq_target, gptq, hloss_rows, mids_of, polish, scale_search


def main():
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    N, K, T = 96, 512, 4096
    mix = torch.randn(K, K) / K ** 0.5 + torch.eye(K)
    Xq = torch.randn(T, K) @ mix
    Xf = Xq + 0.05 * torch.randn(T, K)
    H = Xq.T @ Xq
    C = Xf.T @ Xq
    W = torch.randn(N, K) * (1 + 3 * (torch.rand(N, 1) < 0.1))
    lut = torch.tensor(NF4_LEVELS, device=DEV)
    ok = True

    codes_ref, scales_ref = gptq_nf4(W.clone(), H.clone(), lut)
    sc = scale_search(W, H.diagonal().clone(), lut, 128)
    codes = gptq(W.clone(), H.clone(), lut, 128, sc)
    same = (codes == codes_ref).float().mean().item()
    sc_same = torch.equal(sc, scales_ref)
    print(f"[1] gptq vs Stage 4 gptq_nf4: codes identical {100 * same:.3f}%, scales identical {sc_same}")
    ok &= same == 1.0 and sc_same

    Ws = gptaq_target(W, H, H.clone())
    exact = torch.equal(Ws, W)
    Wg = gptaq_target(W, H, C)
    e_plain = (W @ Xq.T - W @ Xf.T).norm().item()
    e_star = (Wg @ Xq.T - W @ Xf.T).norm().item()
    print(f"[2] gptaq C=H returns W exactly: {exact}; ||W X_q - W X_fp|| {e_plain:.2f} -> ||W* X_q - W X_fp|| {e_star:.2f}")
    ok &= exact and e_star < e_plain

    hd = H.diagonal().clone()
    fl = fit_lut(W, hd, 128)

    def werr(lu):
        s = scale_search(W, hd, lu, 128).repeat_interleave(128, 1)
        Wd = W.to(DEV)
        q = lu[torch.bucketize(Wd / s, mids_of(lu))] * s
        return ((Wd - q).pow(2) * hd.to(DEV)).sum().item()
    e_nf4, e_fit = werr(lut), werr(fl)
    print(f"[3] fitted LUT {[round(v, 3) for v in fl.tolist()]}\n    weighted rounding error NF4 {e_nf4:.4g} -> "
          f"fitted {e_fit:.4g} ({100 * (e_fit / e_nf4 - 1):+.1f}%)")
    ok &= e_fit <= e_nf4 * 1.0001

    c2, s2, before, after = polish(W, H, codes.clone(), sc.clone(), lut, 128)
    Hd = H.to(DEV)
    obj = hloss_rows(W.to(DEV) - lut[c2.long()] * s2.repeat_interleave(128, 1), Hd).sum().item()
    print(f"[4] polish objective {before:.4g} -> {after:.4g} ({100 * (after / before - 1):+.2f}%), recomputed {obj:.4g}, "
          f"codes in range {int(c2.max()) <= 15}")
    ok &= after <= before * (1 + 1e-6) and abs(obj - after) <= 1e-3 * after and int(c2.max()) <= 15

    def gptaq_shootout(W_cpu, H_cpu, C_cpu, damp_ratio):          # verbatim shootout_nf4_recipes version (K <= 8192)
        Hd = H_cpu.clone()
        Hd.diagonal().add_(damp_ratio * Hd.diagonal().mean())
        L = torch.linalg.cholesky(Hd.to(DEV))
        Wd = W_cpu.to(DEV)
        WD = Wd @ (C_cpu - H_cpu).to(DEV)
        X = torch.cholesky_solve(WD.T.contiguous(), L)
        return (Wd + X.T).cpu()
    same5 = all(torch.equal(gptaq_target(W, H, C, d), gptaq_shootout(W, H, C, d)) for d in (0.01, 0.1))
    print(f"[5] gptaq_target bit-identical to the shootout formula (damp 0.01, 0.1): {same5}")
    ok &= same5
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
