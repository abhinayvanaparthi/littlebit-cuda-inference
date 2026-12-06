#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" void launch_nf4_hadamard_linear(
    const __half* X, const uint32_t* Wq, const __half* scales, const __half* signs, const float* lut,
    __half* Y, int M, int K, int n_out, int mode, cudaStream_t stream);

static torch::Tensor aligned16(torch::Tensor t) {
    t = t.contiguous();
    if (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 != 0) t = t.clone();
    return t;
}

// x [..., K] fp16, qweight int32 [rows, K/8], scales fp16 [rows, K/128], signs fp16 [K], lut fp32 [16]
// mode 0: rows == n_out ; mode 1 (swiglu): rows == 2 * n_out
torch::Tensor nf4_hadamard_linear(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales,
                                  torch::Tensor signs, torch::Tensor lut, int64_t mode) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda() && signs.is_cuda() && lut.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16, "x must be float16");
    TORCH_CHECK(qweight.scalar_type() == torch::kInt32, "qweight must be int32");
    TORCH_CHECK(scales.scalar_type() == torch::kFloat16, "scales must be float16");
    TORCH_CHECK(signs.scalar_type() == torch::kFloat16, "signs must be float16");
    TORCH_CHECK(lut.scalar_type() == torch::kFloat32 && lut.numel() == 16, "lut must be float32[16]");
    TORCH_CHECK(mode == 0 || mode == 1, "mode must be 0 (plain) or 1 (swiglu)");

    const int64_t K = qweight.size(1) * 8;
    const int64_t rows = qweight.size(0);
    TORCH_CHECK(x.size(-1) == K, "x inner dim ", x.size(-1), " != K ", K);
    TORCH_CHECK(K % 1024 == 0, "K must be a multiple of 1024");
    TORCH_CHECK(scales.size(0) == rows && scales.size(1) == K / 128, "scales must be [rows, K/128]");
    TORCH_CHECK(signs.numel() == K, "signs must have K elements");
    const int64_t n_out = mode == 0 ? rows : rows / 2;
    TORCH_CHECK(mode == 0 ? (rows % 16 == 0) : (rows % 16 == 0), "rows must be a multiple of 16");

    auto xc = aligned16(x);
    auto wc = aligned16(qweight);
    auto sc = scales.contiguous();
    auto gc = aligned16(signs);
    auto lc = lut.contiguous();
    const int64_t M = xc.numel() / K;

    auto out_shape = x.sizes().vec();
    out_shape.back() = n_out;
    auto y = torch::empty(out_shape, x.options());
    if (M == 0) return y;

    launch_nf4_hadamard_linear(
        reinterpret_cast<const __half*>(xc.data_ptr<at::Half>()),
        reinterpret_cast<const uint32_t*>(wc.data_ptr<int32_t>()),
        reinterpret_cast<const __half*>(sc.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gc.data_ptr<at::Half>()),
        lc.data_ptr<float>(),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        (int)M, (int)K, (int)n_out, (int)mode, at::cuda::getCurrentCUDAStream());
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nf4_hadamard_linear", &nf4_hadamard_linear,
          "Fused randomized-Hadamard(128) + NF4 G=128 linear (mode 0 plain, mode 1 SwiGLU gate+up)");
}
