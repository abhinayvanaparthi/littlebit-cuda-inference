#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" int decode_attn_num_splits(int max_len);
extern "C" const void* decode_attn_q8_split_fn();
extern "C" const void* decode_attn_q8_mq_split_fn(int mq);
extern "C" size_t decode_attn_mq_ws_floats(int mq, int n_heads, int num_splits);
extern "C" void launch_decode_attention_q8_mq(
    const __half* q, const int64_t* pp, const int64_t* pos, const int64_t* vws, __half* out, int mq, int n_heads,
    int n_kv, int grid_splits, float scale, int rot_q, cudaStream_t stream);
extern "C" void launch_decode_attention(
    const __half* q, const void* K, const void* V, const int64_t* pos, float* part_m, float* part_l,
    float* part_acc, __half* out, int n_heads, int n_kv, int max_len, float scale, cudaStream_t stream);
extern "C" void launch_decode_attention_q8(
    const __half* q, const uint8_t* cache, const int64_t* pp, const int64_t* pos, float* part_m, float* part_l,
    float* part_acc, __half* out, int n_heads, int n_kv, int max_len, float scale, int rot_q, cudaStream_t stream);
extern "C" void launch_kv_store_q8(
    const __half* k, const __half* v, uint8_t* cache, const int64_t* pp, uint8_t* mirror, const int64_t* pos,
    const float* kmu, int rot_k, int n, int n_kv, cudaStream_t stream);

static void check_ptr(const torch::Tensor& p) {
    TORCH_CHECK(p.is_cuda() && p.scalar_type() == torch::kInt64 && p.numel() == 1,
                "ptr must be a CUDA int64[1] holding the cache's device address");
}

// q8 record cache: uint8 [max_len, n_kv * 260] contiguous (see cuda_decode_attn.cu)
static int check_q8_cache(const torch::Tensor& c) {
    TORCH_CHECK(c.is_cuda() && c.scalar_type() == torch::kUInt8 && c.dim() == 2 && c.is_contiguous(),
                "q8 cache must be CUDA uint8 [max_len, n_kv * 260] contiguous");
    TORCH_CHECK(c.size(1) % 260 == 0, "q8 cache rows must be n_kv * 260 bytes");
    return (int)(c.size(1) / 260);
}

static void check_ws(const torch::Tensor& q, const torch::Tensor& pos, const torch::Tensor& part_m,
                     const torch::Tensor& part_l, const torch::Tensor& part_acc, int n_heads, int max_len) {
    TORCH_CHECK(q.is_cuda() && pos.is_cuda(), "q, pos must be CUDA");
    TORCH_CHECK(q.scalar_type() == torch::kFloat16, "q must be float16");
    TORCH_CHECK(pos.scalar_type() == torch::kInt64 && pos.numel() == 1, "pos must be int64[1]");
    const int splits = decode_attn_num_splits(max_len);
    TORCH_CHECK(splits <= 512, "max_len must be <= 32768");
    TORCH_CHECK(part_m.scalar_type() == torch::kFloat32 && part_m.numel() >= (int64_t)n_heads * splits, "part_m too small");
    TORCH_CHECK(part_l.scalar_type() == torch::kFloat32 && part_l.numel() >= (int64_t)n_heads * splits, "part_l too small");
    TORCH_CHECK(part_acc.scalar_type() == torch::kFloat32 && part_acc.numel() >= (int64_t)n_heads * splits * 128,
                "part_acc too small");
}

// q: n_heads x 128 fp16 (any shape, made contiguous); k, v: fp16 [1, n_kv, max_len, 128]; pos: int64[1] on device
// (attends to slots 0..pos); workspaces from DecodeAttnWorkspace. Returns [n_heads, 128] fp16.
torch::Tensor decode_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor pos,
                               torch::Tensor part_m, torch::Tensor part_l, torch::Tensor part_acc, double scale)
{
    TORCH_CHECK(k.is_cuda() && v.is_cuda() && k.scalar_type() == torch::kFloat16, "k, v must be CUDA float16 "
                "(the int8 cache uses decode_attention_q8)");
    TORCH_CHECK(k.dim() == 4 && k.size(0) == 1 && k.size(3) == 128 && k.is_contiguous(), "k must be [1, n_kv, L, 128] contiguous");
    TORCH_CHECK(v.sizes() == k.sizes() && v.is_contiguous() && v.scalar_type() == k.scalar_type(), "v must match k");
    TORCH_CHECK(q.numel() % 128 == 0, "q must hold n_heads x 128 values");
    const int n_heads = (int)(q.numel() / 128), n_kv = (int)k.size(1), max_len = (int)k.size(2);
    TORCH_CHECK(n_heads % n_kv == 0 && n_heads / n_kv <= 8, "n_heads / n_kv must be an integer <= 8");
    check_ws(q, pos, part_m, part_l, part_acc, n_heads, max_len);
    auto qc = q.contiguous();
    auto out = torch::empty({n_heads, 128}, q.options());
    launch_decode_attention(
        reinterpret_cast<const __half*>(qc.data_ptr<at::Half>()), k.data_ptr(), v.data_ptr(), pos.data_ptr<int64_t>(),
        part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_acc.data_ptr<float>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n_heads, n_kv, max_len, (float)scale,
        at::cuda::getCurrentCUDAStream());
    return out;
}

// Same over the q8 record cache [max_len, n_kv * 260]; rot_q: keys are stored Hadamard-rotated.
torch::Tensor decode_attention_q8(torch::Tensor q, torch::Tensor cache, torch::Tensor pos, torch::Tensor part_m,
                                  torch::Tensor part_l, torch::Tensor part_acc, double scale, bool rot_q)
{
    const int n_kv = check_q8_cache(cache);
    TORCH_CHECK(q.numel() % 128 == 0, "q must hold n_heads x 128 values");
    const int n_heads = (int)(q.numel() / 128), max_len = (int)cache.size(0);
    TORCH_CHECK(n_heads % n_kv == 0 && n_heads / n_kv <= 8, "n_heads / n_kv must be an integer <= 8");
    check_ws(q, pos, part_m, part_l, part_acc, n_heads, max_len);
    auto qc = q.contiguous();
    auto out = torch::empty({n_heads, 128}, q.options());
    launch_decode_attention_q8(
        reinterpret_cast<const __half*>(qc.data_ptr<at::Half>()), cache.data_ptr<uint8_t>(), nullptr,
        pos.data_ptr<int64_t>(), part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_acc.data_ptr<float>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n_heads, n_kv, max_len, (float)scale, rot_q ? 1 : 0,
        at::cuda::getCurrentCUDAStream());
    return out;
}

// Same, but the cache base address is read on the device from ptr (int64[1]); max_len only sizes the grid (the
// kernel stops at pos), so it must be >= pos + 1.
torch::Tensor decode_attention_q8_ptr(torch::Tensor q, torch::Tensor ptr, int64_t max_len, int64_t n_kv,
                                      torch::Tensor pos, torch::Tensor part_m, torch::Tensor part_l,
                                      torch::Tensor part_acc, double scale, bool rot_q)
{
    check_ptr(ptr);
    TORCH_CHECK(q.numel() % 128 == 0, "q must hold n_heads x 128 values");
    const int n_heads = (int)(q.numel() / 128);
    TORCH_CHECK(n_kv > 0 && n_heads % n_kv == 0 && n_heads / n_kv <= 8, "n_heads / n_kv must be an integer <= 8");
    check_ws(q, pos, part_m, part_l, part_acc, n_heads, (int)max_len);
    auto qc = q.contiguous();
    auto out = torch::empty({n_heads, 128}, q.options());
    launch_decode_attention_q8(
        reinterpret_cast<const __half*>(qc.data_ptr<at::Half>()), nullptr, ptr.data_ptr<int64_t>(),
        pos.data_ptr<int64_t>(), part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_acc.data_ptr<float>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n_heads, (int)n_kv, (int)max_len, (float)scale,
        rot_q ? 1 : 0, at::cuda::getCurrentCUDAStream());
    return out;
}

// Quantizes k_new, v_new [1, n_kv, n, 128] fp16 into the q8 record cache at slots pos[0] .. pos[0] + n - 1
// (pos: int64[1] on device, so the decode step is CUDA-graph safe). Keys: minus k_center [n_kv, 128] fp32
// (optional), then Hadamard-rotated if rot_k. mirror_ptr != 0: device address of a second copy of the cache
// (mapped pinned host memory, same layout) that receives the same bytes.
static void kv_store_impl(torch::Tensor k_new, torch::Tensor v_new, uint8_t* cache, const int64_t* pp, int n_kv,
                          torch::Tensor pos, c10::optional<torch::Tensor> k_center, bool rot_k, int64_t mirror_ptr);

void kv_store_q8(torch::Tensor k_new, torch::Tensor v_new, torch::Tensor cache, torch::Tensor pos,
                 c10::optional<torch::Tensor> k_center, bool rot_k, int64_t mirror_ptr)
{
    const int n_kv = check_q8_cache(cache);
    kv_store_impl(k_new, v_new, cache.data_ptr<uint8_t>(), nullptr, n_kv, pos, k_center, rot_k, mirror_ptr);
}

// Same, cache base address read on the device from ptr (int64[1]).
void kv_store_q8_ptr(torch::Tensor k_new, torch::Tensor v_new, torch::Tensor ptr, torch::Tensor pos,
                     c10::optional<torch::Tensor> k_center, bool rot_k, int64_t mirror_ptr)
{
    check_ptr(ptr);
    kv_store_impl(k_new, v_new, nullptr, ptr.data_ptr<int64_t>(), (int)k_new.size(1), pos, k_center, rot_k, mirror_ptr);
}

static void kv_store_impl(torch::Tensor k_new, torch::Tensor v_new, uint8_t* cache, const int64_t* pp, int n_kv,
                          torch::Tensor pos, c10::optional<torch::Tensor> k_center, bool rot_k, int64_t mirror_ptr)
{
    TORCH_CHECK(k_new.is_cuda() && v_new.is_cuda() && k_new.scalar_type() == torch::kFloat16 &&
                v_new.scalar_type() == torch::kFloat16, "k_new, v_new must be CUDA float16");
    TORCH_CHECK(k_new.dim() == 4 && k_new.size(0) == 1 && k_new.size(1) == n_kv && k_new.size(3) == 128 &&
                v_new.sizes() == k_new.sizes(), "k_new, v_new must be [1, n_kv, n, 128]");
    TORCH_CHECK(pos.is_cuda() && pos.scalar_type() == torch::kInt64 && pos.numel() == 1, "pos must be int64[1] on device");
    const float* kmu = nullptr;
    if (k_center.has_value()) {
        TORCH_CHECK(k_center->is_cuda() && k_center->scalar_type() == torch::kFloat32 && k_center->is_contiguous() &&
                    k_center->numel() == n_kv * 128, "k_center must be fp32 [n_kv, 128] contiguous");
        kmu = k_center->data_ptr<float>();
    }
    auto kc = k_new.contiguous(), vc = v_new.contiguous();
    const int n = (int)kc.size(2);
    if (n == 0) return;
    launch_kv_store_q8(
        reinterpret_cast<const __half*>(kc.data_ptr<at::Half>()), reinterpret_cast<const __half*>(vc.data_ptr<at::Half>()),
        cache, pp, reinterpret_cast<uint8_t*>((uintptr_t)mirror_ptr), pos.data_ptr<int64_t>(), kmu,
        rot_k ? 1 : 0, n, n_kv, at::cuda::getCurrentCUDAStream());
}

int num_splits(int64_t max_len) { return decode_attn_num_splits((int)max_len); }
int64_t q8_split_fn() { return (int64_t)(uintptr_t)decode_attn_q8_split_fn(); }

// Multi-query verify attention (PROJECT_HANDOFF §4r): q [mq, n_heads, 128] fp16 at positions pos .. pos + mq - 1;
// cache base read from ptr (int64[1]); vws (CUDA int64[2]) = {workspace float* address, partial stride num_splits}.
// max_len only sizes the grid (>= the last query's live pieces; a graph may resize it). Returns out [mq, n_heads, 128].
torch::Tensor decode_attention_q8_mq(torch::Tensor q, torch::Tensor ptr, int64_t max_len, int64_t n_kv,
                                     torch::Tensor pos, torch::Tensor vws, double scale, bool rot_q)
{
    check_ptr(ptr);
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kFloat16 && q.dim() == 3 && q.size(2) == 128,
                "q must be CUDA fp16 [mq, n_heads, 128]");
    const int mq = (int)q.size(0), n_heads = (int)q.size(1);
    TORCH_CHECK(mq >= 2 && mq <= 8, "mq must be 2..8");
    TORCH_CHECK(n_kv > 0 && n_heads == 4 * n_kv, "the multi-query kernel needs n_rep == 4");
    TORCH_CHECK(pos.is_cuda() && pos.scalar_type() == torch::kInt64 && pos.numel() == 1, "pos must be int64[1] on device");
    TORCH_CHECK(vws.is_cuda() && vws.scalar_type() == torch::kInt64 && vws.numel() == 2, "vws must be int64[2] on device");
    TORCH_CHECK(max_len > 0 && max_len <= 32768, "max_len out of range");
    auto qc = q.contiguous();
    auto out = torch::empty({mq, n_heads, 128}, q.options());
    launch_decode_attention_q8_mq(
        reinterpret_cast<const __half*>(qc.data_ptr<at::Half>()), ptr.data_ptr<int64_t>(), pos.data_ptr<int64_t>(),
        vws.data_ptr<int64_t>(), reinterpret_cast<__half*>(out.data_ptr<at::Half>()), mq, n_heads, (int)n_kv,
        decode_attn_num_splits((int)max_len), (float)scale, rot_q ? 1 : 0, at::cuda::getCurrentCUDAStream());
    return out;
}

int64_t q8_mq_split_fn(int64_t mq) { return (int64_t)(uintptr_t)decode_attn_q8_mq_split_fn((int)mq); }
int64_t mq_ws_floats(int64_t mq, int64_t n_heads, int64_t num_splits)
{
    return (int64_t)decode_attn_mq_ws_floats((int)mq, (int)n_heads, (int)num_splits);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode_attention_q8_mq", &decode_attention_q8_mq, "multi-query (verify) q8 decode attention, per-query exact");
    m.def("q8_mq_split_fn", &q8_mq_split_fn, "host stub address of the multi-query split kernel for mq queries");
    m.def("mq_ws_floats", &mq_ws_floats, "multi-query attention workspace size in floats");
    m.def("decode_attention", &decode_attention, "fp32 GQA decode attention over a static fp16 KV cache",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("pos"), py::arg("part_m"), py::arg("part_l"),
          py::arg("part_acc"), py::arg("scale"));
    m.def("decode_attention_q8", &decode_attention_q8, "fp32 GQA decode attention over the q8 record cache",
          py::arg("q"), py::arg("cache"), py::arg("pos"), py::arg("part_m"), py::arg("part_l"), py::arg("part_acc"),
          py::arg("scale"), py::arg("rot_q") = false);
    m.def("kv_store_q8", &kv_store_q8, "quantize new K/V tokens into the q8 record cache (+ optional host mirror)",
          py::arg("k_new"), py::arg("v_new"), py::arg("cache"), py::arg("pos"), py::arg("k_center") = py::none(),
          py::arg("rot_k") = false, py::arg("mirror_ptr") = 0);
    m.def("decode_attention_q8_ptr", &decode_attention_q8_ptr, "decode_attention_q8, cache address read from ptr",
          py::arg("q"), py::arg("ptr"), py::arg("max_len"), py::arg("n_kv"), py::arg("pos"), py::arg("part_m"),
          py::arg("part_l"), py::arg("part_acc"), py::arg("scale"), py::arg("rot_q") = false);
    m.def("kv_store_q8_ptr", &kv_store_q8_ptr, "kv_store_q8, cache address read from ptr",
          py::arg("k_new"), py::arg("v_new"), py::arg("ptr"), py::arg("pos"), py::arg("k_center") = py::none(),
          py::arg("rot_k") = false, py::arg("mirror_ptr") = 0);
    m.def("q8_split_fn", &q8_split_fn, "host stub address of the q8 (n_rep 4) split kernel (graph kernel-node lookup)");
    m.def("num_splits", &num_splits, "number of 64-key pieces for a cache of max_len slots");
}
