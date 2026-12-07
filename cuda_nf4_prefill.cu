// cuda_nf4_prefill.cu - tensor-core prefill path for the Stage 4 NF4 + Hadamard linears (M > 1 tokens).
//
//   y = x' W'^T,  x' = blockdiag(H_128) (signs (.) x)  (fp32 butterflies, rounded once to fp16)
//                 W'[o, k] = fp16(lut[code(o, k)] * scale[o, k / 128])
//
// The NF4 kernel in cuda_nf4_hadamard.cu does this on CUDA cores (FP32 FMA), which is right for decode (M = 1,
// memory bound) but leaves prefill compute bound (~86 tok/s). Here the weight is unpacked tile by tile (a few
// thousand output rows at a time) into one fp16 scratch buffer and multiplied with cuBLAS on the tensor cores
// (fp16 inputs, fp32 accumulation). The host loop lives in cuda_nf4_prefill_binding.cpp.
//
// split = 1 ("split3" precision): x' and W' are each kept as an fp16 pair hi + lo (lo = fp16(v - hi)), laid out
// along K as Xr = [xh | xl | xh] and Wt = [wh | wh | wl], so ONE GEMM over 3K accumulates wh.xh + wh.xl + wl.xh in
// fp32 with a single output rounding: the inputs carry ~22 bits instead of 11 (3x the tensor-core FLOPs).
//
//   nf4_rotate_x_kernel       X [M, K] fp16 -> Xr [M, K] fp16 (one warp per 128-column block, same butterflies
//                             and 1/sqrt(128) as the NF4 kernels)
//   nf4_dequant_tile_kernel   rows r0 .. r0+r-1 (and, for SwiGLU, the matching up rows n_out + r0 ..) -> Wt [nr, K]
//   swiglu_epilogue_kernel    C fp32 [M, 2r] (gate | up per token) -> Y[:, r0 : r0 + r] = silu(g) * u (fp16),
//                             the NF4 kernel's g / (1 + __expf(-g)) * u
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#define INV_SQRT128 0.08838834764831845f

__global__ void __launch_bounds__(256) nf4_rotate_x_kernel(
    const __half* __restrict__ X, const __half* __restrict__ signs, __half* __restrict__ Xr, int M, int K, int split)
{
    const int lane = threadIdx.x & 31;
    const long long w = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);   // global warp = (token, 128-block)
    const int blocks = K >> 7;
    if (w >= (long long)M * blocks) return;
    const int t = (int)(w / blocks), c = (int)(w % blocks);
    const int col = c * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(X + (size_t)t * K + col);
    const uint2 sr  = *reinterpret_cast<const uint2*>(signs + col);
    const float2 a  = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 b  = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 sa = __half22float2(*reinterpret_cast<const __half2*>(&sr.x));
    const float2 sb = __half22float2(*reinterpret_cast<const __half2*>(&sr.y));
    float v[4] = {a.x * sa.x, a.y * sa.y, b.x * sb.x, b.y * sb.y};
    float p0 = v[0] + v[1], p1 = v[0] - v[1], p2 = v[2] + v[3], p3 = v[2] - v[3];
    v[0] = p0 + p2; v[2] = p0 - p2; v[1] = p1 + p3; v[3] = p1 - p3;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= INV_SQRT128;
    __half2 o01 = __floats2half2_rn(v[0], v[1]);
    __half2 o23 = __floats2half2_rn(v[2], v[3]);
    uint2 st;
    st.x = *reinterpret_cast<uint32_t*>(&o01);
    st.y = *reinterpret_cast<uint32_t*>(&o23);
    if (!split) {
        *reinterpret_cast<uint2*>(Xr + (size_t)t * K + col) = st;
        return;
    }
    const float2 h01 = __half22float2(o01), h23 = __half22float2(o23);
    __half2 l01 = __floats2half2_rn(v[0] - h01.x, v[1] - h01.y);
    __half2 l23 = __floats2half2_rn(v[2] - h23.x, v[3] - h23.y);
    uint2 lo;
    lo.x = *reinterpret_cast<uint32_t*>(&l01);
    lo.y = *reinterpret_cast<uint32_t*>(&l23);
    __half* row = Xr + (size_t)t * 3 * K;
    *reinterpret_cast<uint2*>(row + col) = st;
    *reinterpret_cast<uint2*>(row + K + col) = lo;
    *reinterpret_cast<uint2*>(row + 2 * K + col) = st;
}

// One thread per int32 word (8 codes) of the tile; tile row i < r is weight row r0 + i, row r + i (SwiGLU,
// second_off >= 0) is weight row second_off + r0 + i.
__global__ void __launch_bounds__(256) nf4_dequant_tile_kernel(
    const uint32_t* __restrict__ Wq, const __half* __restrict__ scales, const float* __restrict__ lut_g,
    __half* __restrict__ Wt, int K, int r0, int r, int nr, int second_off, int split)
{
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = lut_g[threadIdx.x];
    __syncthreads();
    const int words = K >> 3;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)nr * words) return;
    const int i = (int)(idx / words), wd = (int)(idx % words);
    const int row = i < r ? r0 + i : second_off + r0 + (i - r);
    const uint32_t w = __ldg(Wq + (size_t)row * words + wd);
    const float s = __half2float(scales[(size_t)row * (K >> 7) + (wd >> 4)]);
    __half2 h[4], l[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float a = lut[(w >> (8 * j)) & 15] * s, b = lut[(w >> (8 * j + 4)) & 15] * s;
        h[j] = __floats2half2_rn(a, b);
        const float2 hf = __half22float2(h[j]);
        l[j] = __floats2half2_rn(a - hf.x, b - hf.y);
    }
    if (!split) {
        *reinterpret_cast<uint4*>(Wt + (size_t)i * K + (size_t)wd * 8) = *reinterpret_cast<uint4*>(h);
        return;
    }
    __half* dst = Wt + (size_t)i * 3 * K + (size_t)wd * 8;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(h);
    *reinterpret_cast<uint4*>(dst + K) = *reinterpret_cast<uint4*>(h);
    *reinterpret_cast<uint4*>(dst + 2 * K) = *reinterpret_cast<uint4*>(l);
}

__global__ void __launch_bounds__(256) swiglu_epilogue_kernel(
    const float* __restrict__ C, __half* __restrict__ Y, int M, int r, int r0, int n_out)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)M * r) return;
    const int t = (int)(idx / r), i = (int)(idx % r);
    const float g = C[(size_t)t * 2 * r + i];
    const float u = C[(size_t)t * 2 * r + r + i];
    Y[(size_t)t * n_out + r0 + i] = __float2half(g / (1.f + __expf(-g)) * u);
}

extern "C" void launch_nf4_rotate_x(const __half* X, const __half* signs, __half* Xr, int M, int K, int split,
                                    cudaStream_t s)
{
    const long long warps = (long long)M * (K >> 7);
    nf4_rotate_x_kernel<<<(unsigned)((warps + 7) / 8), 256, 0, s>>>(X, signs, Xr, M, K, split);
}

extern "C" void launch_nf4_dequant_tile(const uint32_t* Wq, const __half* scales, const float* lut, __half* Wt,
                                        int K, int r0, int r, int nr, int second_off, int split, cudaStream_t s)
{
    const long long n = (long long)nr * (K >> 3);
    nf4_dequant_tile_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(Wq, scales, lut, Wt, K, r0, r, nr, second_off,
                                                                         split);
}

extern "C" void launch_swiglu_epilogue(const float* C, __half* Y, int M, int r, int r0, int n_out, cudaStream_t s)
{
    const long long n = (long long)M * r;
    swiglu_epilogue_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(C, Y, M, r, r0, n_out);
}
