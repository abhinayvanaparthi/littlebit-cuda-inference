#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" int decode_attn_num_splits(int max_len);
extern "C" void launch_decode_attention(
    const __half* q, const __half* K, const __half* V, const int64_t* pos, float* part_m, float* part_l,
    float* part_acc, __half* out, int n_heads, int n_kv, int max_len, float scale, cudaStream_t stream);

// q: n_heads x 128 fp16 (any shape, made contiguous); k, v: [1, n_kv, max_len, 128] fp16 contiguous;
// pos: int64[1] on device (attends to slots 0..pos); workspaces from decode_attention_workspace().
// Returns [n_heads, 128] fp16.
torch::Tensor decode_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor pos,
                               torch::Tensor part_m, torch::Tensor part_l, torch::Tensor part_acc, double scale)
{
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && pos.is_cuda(), "all inputs must be CUDA");
    TORCH_CHECK(q.scalar_type() == torch::kFloat16 && k.scalar_type() == torch::kFloat16 &&
                v.scalar_type() == torch::kFloat16, "q, k, v must be float16");
    TORCH_CHECK(pos.scalar_type() == torch::kInt64 && pos.numel() == 1, "pos must be int64[1]");
    TORCH_CHECK(k.dim() == 4 && k.size(0) == 1 && k.size(3) == 128 && k.is_contiguous(), "k must be [1, n_kv, L, 128] contiguous");
    TORCH_CHECK(v.sizes() == k.sizes() && v.is_contiguous(), "v must match k");
    TORCH_CHECK(q.numel() % 128 == 0, "q must hold n_heads x 128 values");
    const int n_heads = (int)(q.numel() / 128), n_kv = (int)k.size(1), max_len = (int)k.size(2);
    TORCH_CHECK(n_heads % n_kv == 0 && n_heads / n_kv <= 8, "n_heads / n_kv must be an integer <= 8");
    const int splits = decode_attn_num_splits(max_len);
    TORCH_CHECK(part_m.scalar_type() == torch::kFloat32 && part_m.numel() >= (int64_t)n_heads * splits, "part_m too small");
    TORCH_CHECK(part_l.scalar_type() == torch::kFloat32 && part_l.numel() >= (int64_t)n_heads * splits, "part_l too small");
    TORCH_CHECK(part_acc.scalar_type() == torch::kFloat32 && part_acc.numel() >= (int64_t)n_heads * splits * 128,
                "part_acc too small");
    auto qc = q.contiguous();
    auto out = torch::empty({n_heads, 128}, q.options());
    launch_decode_attention(
        reinterpret_cast<const __half*>(qc.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),
        pos.data_ptr<int64_t>(), part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_acc.data_ptr<float>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n_heads, n_kv, max_len, (float)scale,
        at::cuda::getCurrentCUDAStream());
    return out;
}

int num_splits(int64_t max_len) { return decode_attn_num_splits((int)max_len); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode_attention", &decode_attention, "fp32 GQA decode attention over a static KV cache (flash-decoding)");
    m.def("num_splits", &num_splits, "number of 64-key pieces for a cache of max_len slots");
}
