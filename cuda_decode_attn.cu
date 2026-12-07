// cuda_decode_attn.cu - single-token GQA decode attention over a static KV cache, fp32 end to end.
//
// Matches PyTorch's math SDPA (which upcasts fp16 q/k/v to fp32): scores, softmax and P.V are all fp32,
// only the output is rounded to fp16. Flash-decoding layout: kernel 1 splits the live keys into CHUNK-key
// pieces (one block per (piece, kv head), all n_rep query heads of that kv head together) and writes a
// partial (max, sum, acc[D]); kernel 2 merges the pieces. The live length (pos + 1) is read from device
// memory, so one CUDA graph serves every position and no work is spent on empty cache slots.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define HEAD_DIM 128
#define CHUNK 64
#define MAX_REP 8
#define THREADS 128

__global__ void __launch_bounds__(THREADS) decode_attn_split_kernel(
    const __half* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V,
    const int64_t* __restrict__ pos, float* __restrict__ part_m, float* __restrict__ part_l,
    float* __restrict__ part_acc, int n_rep, int max_len, int num_splits, float scale)
{
    const int s = blockIdx.x, kvh = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int len = (int)(*pos) + 1;
    const int j0 = s * CHUNK;
    const int head0 = kvh * n_rep;

    if (j0 >= len) {                                   // empty piece: weight 0 in the merge
        if (tid < n_rep) {
            const int idx = (head0 + tid) * num_splits + s;
            part_m[idx] = -INFINITY;
            part_l[idx] = 0.f;
        }
        return;
    }
    const int j1 = min(j0 + CHUNK, len);
    const int nj = j1 - j0;

    __shared__ float qs[MAX_REP][HEAD_DIM];
    __shared__ float sc[MAX_REP][CHUNK];
    __shared__ float mh[MAX_REP], lh[MAX_REP];

    for (int i = tid; i < n_rep * HEAD_DIM; i += THREADS)
        qs[i / HEAD_DIM][i % HEAD_DIM] = __half2float(q[head0 * HEAD_DIM + i]);
    __syncthreads();

    // scores: one warp per key, each lane owns 4 of the 128 dims
    const __half* Kh = K + (size_t)kvh * max_len * HEAD_DIM;
    for (int j = j0 + warp; j < j1; j += THREADS / 32) {
        const __half2* kp = reinterpret_cast<const __half2*>(Kh + (size_t)j * HEAD_DIM + lane * 4);
        const float2 a = __half22float2(kp[0]);
        const float2 b = __half22float2(kp[1]);
        for (int h = 0; h < n_rep; ++h) {
            const float* qh = &qs[h][lane * 4];
            float d = qh[0] * a.x + qh[1] * a.y + qh[2] * b.x + qh[3] * b.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) sc[h][j - j0] = d * scale;
        }
    }
    __syncthreads();

    // per head: max and sum of exp over this piece (one warp per head)
    for (int h = warp; h < n_rep; h += THREADS / 32) {
        float m = -INFINITY;
        for (int j = lane; j < nj; j += 32) m = fmaxf(m, sc[h][j]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float l = 0.f;
        for (int j = lane; j < nj; j += 32) {
            const float p = expf(sc[h][j] - m);
            sc[h][j] = p;
            l += p;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (lane == 0) { mh[h] = m; lh[h] = l; }
    }
    __syncthreads();

    // P.V: thread = output dim
    float acc[MAX_REP];
#pragma unroll
    for (int h = 0; h < MAX_REP; ++h) acc[h] = 0.f;
    const __half* Vh = V + (size_t)kvh * max_len * HEAD_DIM;
    for (int j = 0; j < nj; ++j) {
        const float v = __half2float(Vh[(size_t)(j0 + j) * HEAD_DIM + tid]);
#pragma unroll
        for (int h = 0; h < MAX_REP; ++h)
            if (h < n_rep) acc[h] += sc[h][j] * v;
    }
#pragma unroll
    for (int h = 0; h < MAX_REP; ++h) {
        if (h < n_rep) {
            const int idx = (head0 + h) * num_splits + s;
            part_acc[(size_t)idx * HEAD_DIM + tid] = acc[h];
            if (tid == 0) { part_m[idx] = mh[h]; part_l[idx] = lh[h]; }
        }
    }
}

__global__ void __launch_bounds__(THREADS) decode_attn_merge_kernel(
    const int64_t* __restrict__ pos, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ part_acc, __half* __restrict__ out, int num_splits)
{
    const int h = blockIdx.x, tid = threadIdx.x;
    const int live = ((int)(*pos) + CHUNK) / CHUNK;    // pieces holding at least one key
    const int base = h * num_splits;
    float M = -INFINITY;
    for (int s = 0; s < live; ++s) M = fmaxf(M, part_m[base + s]);
    float L = 0.f, acc = 0.f;
    for (int s = 0; s < live; ++s) {
        const float w = expf(part_m[base + s] - M);
        L += part_l[base + s] * w;
        acc += part_acc[(size_t)(base + s) * HEAD_DIM + tid] * w;
    }
    out[h * HEAD_DIM + tid] = __float2half(acc / L);
}

extern "C" int decode_attn_num_splits(int max_len) { return (max_len + CHUNK - 1) / CHUNK; }

extern "C" void launch_decode_attention(
    const __half* q, const __half* K, const __half* V, const int64_t* pos, float* part_m, float* part_l,
    float* part_acc, __half* out, int n_heads, int n_kv, int max_len, float scale, cudaStream_t stream)
{
    const int n_rep = n_heads / n_kv;
    const int num_splits = decode_attn_num_splits(max_len);
    decode_attn_split_kernel<<<dim3(num_splits, n_kv), THREADS, 0, stream>>>(
        q, K, V, pos, part_m, part_l, part_acc, n_rep, max_len, num_splits, scale);
    decode_attn_merge_kernel<<<n_heads, THREADS, 0, stream>>>(pos, part_m, part_l, part_acc, out, num_splits);
}
