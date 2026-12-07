#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" int decode_attn_num_splits(int max_len);
extern "C" void launch_decode_attention(
    const __half* q, const void* K, const void* V, const __half* Ks, const __half* Vs, int q8,
    const int64_t* pos, float* part_m, float* part_l, float* part_acc, __half* out, int n_heads, int n_kv,
    int max_len, float scale, int rot_q, cudaStream_t stream);
extern "C" void launch_kv_store_q8(
    const __half* k, const __half* v, int8_t* Kq, __half* Ks, int8_t* Vq, __half* Vs, const int64_t* pos,
    const float* kmu, int rot_k, int n, int n_kv, int max_len, cudaStream_t stream);

static void check_cache(const torch::Tensor& k, const torch::Tensor& v, const c10::optional<torch::Tensor>& ks,
                        const c10::optional<torch::Tensor>& vs, bool* q8) {
    TORCH_CHECK(k.is_cuda() && v.is_cuda(), "k, v must be CUDA");
    TORCH_CHECK(k.dim() == 4 && k.size(0) == 1 && k.size(3) == 128 && k.is_contiguous(), "k must be [1, n_kv, L, 128] contiguous");
    TORCH_CHECK(v.sizes() == k.sizes() && v.is_contiguous() && v.scalar_type() == k.scalar_type(), "v must match k");
    *q8 = k.scalar_type() == torch::kInt8;
    TORCH_CHECK(*q8 || k.scalar_type() == torch::kFloat16, "cache must be float16 or int8");
    if (*q8) {
        TORCH_CHECK(ks.has_value() && vs.has_value(), "int8 cache needs k_scale and v_scale");
        for (const auto* s : {&ks.value(), &vs.value()}) {
            TORCH_CHECK(s->is_cuda() && s->scalar_type() == torch::kFloat16 && s->is_contiguous() &&
                        s->dim() == 3 && s->size(0) == 1 && s->size(1) == k.size(1) && s->size(2) == k.size(2),
                        "scales must be fp16 [1, n_kv, L] contiguous");
        }
    }
}

// q: n_heads x 128 fp16 (any shape, made contiguous); k, v: [1, n_kv, max_len, 128] fp16, or int8 with fp16
// k_scale / v_scale [1, n_kv, max_len]; pos: int64[1] on device (attends to slots 0..pos); workspaces from
// DecodeAttnWorkspace. Returns [n_heads, 128] fp16.
torch::Tensor decode_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor pos,
                               torch::Tensor part_m, torch::Tensor part_l, torch::Tensor part_acc, double scale,
                               c10::optional<torch::Tensor> k_scale, c10::optional<torch::Tensor> v_scale,
                               bool rot_q)
{
    bool q8;
    check_cache(k, v, k_scale, v_scale, &q8);
    TORCH_CHECK(q.is_cuda() && pos.is_cuda(), "q, pos must be CUDA");
    TORCH_CHECK(q.scalar_type() == torch::kFloat16, "q must be float16");
    TORCH_CHECK(pos.scalar_type() == torch::kInt64 && pos.numel() == 1, "pos must be int64[1]");
    TORCH_CHECK(q.numel() % 128 == 0, "q must hold n_heads x 128 values");
    const int n_heads = (int)(q.numel() / 128), n_kv = (int)k.size(1), max_len = (int)k.size(2);
    TORCH_CHECK(n_heads % n_kv == 0 && n_heads / n_kv <= 8, "n_heads / n_kv must be an integer <= 8");
    const int splits = decode_attn_num_splits(max_len);
    TORCH_CHECK(splits <= 512, "max_len must be <= 32768");
    TORCH_CHECK(part_m.scalar_type() == torch::kFloat32 && part_m.numel() >= (int64_t)n_heads * splits, "part_m too small");
    TORCH_CHECK(part_l.scalar_type() == torch::kFloat32 && part_l.numel() >= (int64_t)n_heads * splits, "part_l too small");
    TORCH_CHECK(part_acc.scalar_type() == torch::kFloat32 && part_acc.numel() >= (int64_t)n_heads * splits * 128,
                "part_acc too small");
    auto qc = q.contiguous();
    auto out = torch::empty({n_heads, 128}, q.options());
    launch_decode_attention(
        reinterpret_cast<const __half*>(qc.data_ptr<at::Half>()), k.data_ptr(), v.data_ptr(),
        q8 ? reinterpret_cast<const __half*>(k_scale->data_ptr<at::Half>()) : nullptr,
        q8 ? reinterpret_cast<const __half*>(v_scale->data_ptr<at::Half>()) : nullptr, q8 ? 1 : 0,
        pos.data_ptr<int64_t>(), part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_acc.data_ptr<float>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n_heads, n_kv, max_len, (float)scale, rot_q ? 1 : 0,
        at::cuda::getCurrentCUDAStream());
    return out;
}

// Quantizes k_new, v_new [1, n_kv, n, 128] fp16 into the int8 cache at slots pos[0] .. pos[0] + n - 1
// (pos: int64[1] on device, so the decode step is CUDA-graph safe). Keys: minus k_center [n_kv, 128] fp32
// (optional), then Hadamard-rotated if rot_k.
void kv_store_q8(torch::Tensor k_new, torch::Tensor v_new, torch::Tensor kq, torch::Tensor ks, torch::Tensor vq,
                 torch::Tensor vs, torch::Tensor pos, c10::optional<torch::Tensor> k_center, bool rot_k)
{
    bool q8;
    check_cache(kq, vq, ks, vs, &q8);
    TORCH_CHECK(q8, "kv_store_q8 needs an int8 cache");
    TORCH_CHECK(k_new.is_cuda() && v_new.is_cuda() && k_new.scalar_type() == torch::kFloat16 &&
                v_new.scalar_type() == torch::kFloat16, "k_new, v_new must be CUDA float16");
    TORCH_CHECK(k_new.dim() == 4 && k_new.size(0) == 1 && k_new.size(1) == kq.size(1) && k_new.size(3) == 128 &&
                v_new.sizes() == k_new.sizes(), "k_new, v_new must be [1, n_kv, n, 128]");
    TORCH_CHECK(pos.is_cuda() && pos.scalar_type() == torch::kInt64 && pos.numel() == 1, "pos must be int64[1] on device");
    const float* kmu = nullptr;
    if (k_center.has_value()) {
        TORCH_CHECK(k_center->is_cuda() && k_center->scalar_type() == torch::kFloat32 && k_center->is_contiguous() &&
                    k_center->numel() == kq.size(1) * 128, "k_center must be fp32 [n_kv, 128] contiguous");
        kmu = k_center->data_ptr<float>();
    }
    auto kc = k_new.contiguous(), vc = v_new.contiguous();
    const int n = (int)kc.size(2);
    if (n == 0) return;
    launch_kv_store_q8(
        reinterpret_cast<const __half*>(kc.data_ptr<at::Half>()), reinterpret_cast<const __half*>(vc.data_ptr<at::Half>()),
        kq.data_ptr<int8_t>(), reinterpret_cast<__half*>(ks.data_ptr<at::Half>()),
        vq.data_ptr<int8_t>(), reinterpret_cast<__half*>(vs.data_ptr<at::Half>()),
        pos.data_ptr<int64_t>(), kmu, rot_k ? 1 : 0, n, (int)kq.size(1), (int)kq.size(2),
        at::cuda::getCurrentCUDAStream());
}

int num_splits(int64_t max_len) { return decode_attn_num_splits((int)max_len); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode_attention", &decode_attention, "fp32 GQA decode attention over a static fp16 or int8 KV cache",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("pos"), py::arg("part_m"), py::arg("part_l"),
          py::arg("part_acc"), py::arg("scale"), py::arg("k_scale") = py::none(), py::arg("v_scale") = py::none(),
          py::arg("rot_q") = false);
    m.def("kv_store_q8", &kv_store_q8, "quantize new K/V tokens into the int8 cache (per-head symmetric, fp16 scale)",
          py::arg("k_new"), py::arg("v_new"), py::arg("kq"), py::arg("ks"), py::arg("vq"), py::arg("vs"), py::arg("pos"),
          py::arg("k_center") = py::none(), py::arg("rot_k") = false);
    m.def("num_splits", &num_splits, "number of 64-key pieces for a cache of max_len slots");
}
