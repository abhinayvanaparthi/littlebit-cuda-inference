// cuda_nf4_prefill_binding.cpp - host loop of the tensor-core NF4 prefill linear (kernels in cuda_nf4_prefill.cu).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" void launch_nf4_rotate_x(const __half* X, const __half* signs, __half* Xr, int M, int K, int split,
                                    cudaStream_t s);
extern "C" void launch_nf4_dequant_tile(const uint32_t* Wq, const __half* scales, const float* lut, __half* Wt,
                                        int K, int r0, int r, int nr, int second_off, int split, cudaStream_t s);
extern "C" void launch_swiglu_epilogue(const float* C, __half* Y, int M, int r, int r0, int n_out, cudaStream_t s);

static void cublas_check(cublasStatus_t st, const char* what) {
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, what, " failed with cuBLAS status ", (int)st);
}

// Rows of W' unpacked per tile: tile_elems / Kg (MODE 1: per half), rounded down to a multiple of 64, >= 64.
// Kg = GEMM depth (K, or 3K for split precision).
static int64_t tile_rows(int64_t tile_elems, int64_t Kg, int64_t n_out, int64_t mode) {
    int64_t rt = tile_elems / (Kg * (mode == 1 ? 2 : 1));
    rt = std::max<int64_t>(64, rt / 64 * 64);
    return std::min(rt, n_out);
}

// x [..., K] fp16; qweight int32 [rows, K/8]; scales fp16 [rows, K/128]; signs fp16 [K]; lut fp32 [16].
// mode 0: y = x' W'^T (rows == n_out); mode 1 (SwiGLU): rows == 2 n_out, y = silu(x' Wg'^T) * (x' Wu'^T).
// tile_elems bounds the fp16 weight scratch (elements); peak extra VRAM = scratch + x' (+ fp32 gate|up for mode 1).
// precision 0: fp16 x', W' (one rounding each); 1: split3 (hi + lo pairs, GEMM depth 3K; see cuda_nf4_prefill.cu).
torch::Tensor nf4_hadamard_linear_tc(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales, torch::Tensor signs,
                                     torch::Tensor lut, int64_t mode, int64_t tile_elems, int64_t precision)
{
    TORCH_CHECK(precision == 0 || precision == 1, "precision must be 0 (fp16) or 1 (split3)");
    const int split = (int)precision;
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda() && signs.is_cuda() && lut.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 && qweight.scalar_type() == torch::kInt32 &&
                scales.scalar_type() == torch::kFloat16 && signs.scalar_type() == torch::kFloat16 &&
                lut.scalar_type() == torch::kFloat32 && lut.numel() == 16, "dtype mismatch");
    TORCH_CHECK(mode == 0 || mode == 1, "mode must be 0 (plain) or 1 (swiglu)");
    const int64_t K = qweight.size(1) * 8, rows = qweight.size(0);
    TORCH_CHECK(x.size(-1) == K && K % 128 == 0, "x inner dim must equal K (multiple of 128)");
    TORCH_CHECK(scales.size(0) == rows && scales.size(1) == K / 128 && signs.numel() == K, "scales / signs shape");
    const int64_t n_out = mode == 0 ? rows : rows / 2;
    TORCH_CHECK(n_out % 8 == 0, "n_out must be a multiple of 8");

    auto xc = x.contiguous();
    auto wc = qweight.contiguous();
    auto sc = scales.contiguous();
    auto gc = signs.contiguous();
    auto lc = lut.contiguous();
    const int64_t M = xc.numel() / K;
    auto out_shape = x.sizes().vec();
    out_shape.back() = n_out;
    auto y = torch::empty(out_shape, x.options());
    if (M == 0) return y;

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t Kg = split ? 3 * K : K;                          // GEMM depth
    auto xr = torch::empty({M, Kg}, x.options());
    launch_nf4_rotate_x(reinterpret_cast<const __half*>(xc.data_ptr<at::Half>()),
                        reinterpret_cast<const __half*>(gc.data_ptr<at::Half>()),
                        reinterpret_cast<__half*>(xr.data_ptr<at::Half>()), (int)M, (int)K, split, stream);

    const int64_t rt = tile_rows(tile_elems, Kg, n_out, mode);
    const int64_t halves = mode == 1 ? 2 : 1;
    auto wt = torch::empty({halves * rt, Kg}, x.options());
    torch::Tensor cbuf;
    if (mode == 1) cbuf = torch::empty({M, 2 * rt}, x.options().dtype(torch::kFloat32));

    cublasHandle_t h = at::cuda::getCurrentCUDABlasHandle();      // bound to the current stream by ATen
    cublasMath_t old_mode;
    cublas_check(cublasGetMathMode(h, &old_mode), "cublasGetMathMode");
    // fp32 accumulation and fp32 split-K reductions (never in the fp16 output type)
    cublas_check(cublasSetMathMode(h, (cublasMath_t)(CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)),
                 "cublasSetMathMode");
    const float alpha = 1.f, beta = 0.f;
    const __half* xr_p = reinterpret_cast<const __half*>(xr.data_ptr<at::Half>());
    __half* wt_p = reinterpret_cast<__half*>(wt.data_ptr<at::Half>());
    __half* y_p = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
    for (int64_t r0 = 0; r0 < n_out && st == CUBLAS_STATUS_SUCCESS; r0 += rt) {
        const int64_t r = std::min(rt, n_out - r0);
        const int64_t nr = halves * r;
        launch_nf4_dequant_tile(reinterpret_cast<const uint32_t*>(wc.data_ptr<int32_t>()),
                                reinterpret_cast<const __half*>(sc.data_ptr<at::Half>()), lc.data_ptr<float>(), wt_p,
                                (int)K, (int)r0, (int)r, (int)nr, mode == 1 ? (int)n_out : -1, split, stream);
        // column-major view: C (nr x M) = Wt^T (nr x Kg) * Xr (Kg x M); Wt / Xr are row-major [.., Kg] (ld = Kg)
        if (mode == 0) {
            st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)r, (int)M, (int)Kg, &alpha, wt_p, CUDA_R_16F, (int)Kg,
                              xr_p, CUDA_R_16F, (int)Kg, &beta, y_p + r0, CUDA_R_16F, (int)n_out,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        } else {
            st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)nr, (int)M, (int)Kg, &alpha, wt_p, CUDA_R_16F, (int)Kg,
                              xr_p, CUDA_R_16F, (int)Kg, &beta, cbuf.data_ptr<float>(), CUDA_R_32F, (int)nr,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st == CUBLAS_STATUS_SUCCESS)
                launch_swiglu_epilogue(cbuf.data_ptr<float>(), y_p, (int)M, (int)r, (int)r0, (int)n_out, stream);
        }
    }
    cublasSetMathMode(h, old_mode);
    cublas_check(st, "cublasGemmEx");
    return y;
}

int64_t prefill_tile_rows(int64_t tile_elems, int64_t Kg, int64_t n_out, int64_t mode) {
    return tile_rows(tile_elems, Kg, n_out, mode);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nf4_hadamard_linear_tc", &nf4_hadamard_linear_tc,
          "NF4 + Hadamard linear for M > 1: tiled fp16 unpack + cuBLAS tensor-core GEMM (fp32 accumulate)");
    m.def("tile_rows", &prefill_tile_rows, "weight rows unpacked per tile");
}
