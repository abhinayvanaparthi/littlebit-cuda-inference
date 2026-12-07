// cuda_decode_attn.cu - single-token GQA decode attention over a static KV cache, fp32 end to end.
//
// Matches PyTorch's math SDPA (which upcasts fp16 q/k/v to fp32): scores, softmax and P.V are all fp32,
// only the output is rounded to fp16. Flash-decoding layout: kernel 1 splits the live keys into CHUNK-key
// pieces (one block per (piece, kv head), all n_rep query heads of that kv head together) and writes a
// partial (max, sum, acc[D]); kernel 2 merges the pieces. The live length (pos + 1) is read from device
// memory, so one CUDA graph serves every position and no work is spent on empty cache slots.
//
// Two cache formats:
//   fp16  K, V [1, n_kv, L, 128] __half
//   q8    K, V [1, n_kv, L, 128] int8 + per-(head, slot) fp16 scale [1, n_kv, L]  (symmetric per-head INT8:
//         scale = fp16(max|x| / 127), q = clamp(round(x / scale), -127, 127)). kv_store_q8 quantizes new tokens
//         into the cache; the attention kernel computes score = (q . k_int) * scale_k and P.V with p * scale_v.
//         Keys are stored as k' = H128 (k - mu): mu is a fixed per-(layer, kv head) vector (calibrated mean of the
//         post-RoPE keys) and H128 the orthonormal 128-point Hadamard transform. Both are exact for attention:
//         q.(k - mu) = q.k - q.mu shifts every score of a query by the same constant (softmax unchanged), and
//         (H q).(H k) = q.k. They remove the keys' channel bias / outlier channels, which otherwise set the
//         per-head scale and dominate the INT8 error. The kernel rotates q the same way (rot_q).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define HEAD_DIM 128
#define CHUNK 64
#define MAX_REP 8
#define THREADS 128
#define INV_SQRT128 0.08838834764831845f

// In-warp 128-point Hadamard (natural / Sylvester order, orthonormal): lane holds elements 4*lane .. 4*lane+3.
// Butterfly stages of stride 1, 2 (in lane) then 4 .. 64 (lanes xor 1 .. 16): a, b -> a + b, a - b.
__device__ __forceinline__ void fwht128_warp(float v[4], int lane) {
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
}

// NREP > 0: compile-time n_rep (all head loops unrolled, so the per-key shuffle reductions of the heads and keys
// interleave instead of running as one serial chain); NREP == 0: runtime n_rep.
template <bool Q8, int NREP>
__global__ void __launch_bounds__(THREADS) decode_attn_split_kernel(
    const __half* __restrict__ q, const void* __restrict__ Kp, const void* __restrict__ Vp,
    const __half* __restrict__ Ks, const __half* __restrict__ Vs,
    const int64_t* __restrict__ pos, float* __restrict__ part_m, float* __restrict__ part_l,
    float* __restrict__ part_acc, int n_rep_rt, int max_len, int num_splits, float scale, int rot_q)
{
    const int n_rep = NREP > 0 ? NREP : n_rep_rt;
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
    __shared__ float vsc[CHUNK];

    for (int i = tid; i < n_rep * HEAD_DIM; i += THREADS)
        qs[i / HEAD_DIM][i % HEAD_DIM] = __half2float(q[head0 * HEAD_DIM + i]);
    if (Q8 && tid < nj) vsc[tid] = __half2float(Vs[(size_t)kvh * max_len + j0 + tid]);
    __syncthreads();
    if (Q8 && rot_q) {                                 // keys are stored Hadamard-rotated: rotate q the same way
        for (int h = warp; h < n_rep; h += THREADS / 32) {
            float r[4] = {qs[h][lane * 4], qs[h][lane * 4 + 1], qs[h][lane * 4 + 2], qs[h][lane * 4 + 3]};
            fwht128_warp(r, lane);
#pragma unroll
            for (int j = 0; j < 4; j++) qs[h][lane * 4 + j] = r[j];
        }
        __syncthreads();
    }

    // scores: one warp per key, each lane owns 4 of the 128 dims. All KPW keys of a warp are loaded into
    // registers first, so their DRAM round trips overlap (the arithmetic per key is unchanged).
    constexpr int KPW = CHUNK / (THREADS / 32);
    float4 kr[KPW];
    float ksr[KPW];
#pragma unroll
    for (int u = 0; u < KPW; ++u) {
        const int j = j0 + warp + u * (THREADS / 32);
        kr[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        ksr[u] = 1.f;
        if (j < j1) {
            if constexpr (Q8) {
                const int8_t* Kh = static_cast<const int8_t*>(Kp) + (size_t)kvh * max_len * HEAD_DIM;
                const char4 kc = __ldg(reinterpret_cast<const char4*>(Kh + (size_t)j * HEAD_DIM + lane * 4));
                kr[u] = make_float4((float)kc.x, (float)kc.y, (float)kc.z, (float)kc.w);
                ksr[u] = __half2float(Ks[(size_t)kvh * max_len + j]);
            } else {
                const __half* Kh = static_cast<const __half*>(Kp) + (size_t)kvh * max_len * HEAD_DIM;
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(Kh + (size_t)j * HEAD_DIM + lane * 4));
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                kr[u] = make_float4(a.x, a.y, b.x, b.y);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < KPW; ++u) {
        const int j = j0 + warp + u * (THREADS / 32);
        if (j >= j1) continue;
        const float k0 = kr[u].x, k1 = kr[u].y, k2 = kr[u].z, k3 = kr[u].w;
#pragma unroll
        for (int h = 0; h < (NREP > 0 ? NREP : MAX_REP); ++h) {
            if (NREP == 0 && h >= n_rep) break;
            const float* qh = &qs[h][lane * 4];
            float d = qh[0] * k0 + qh[1] * k1 + qh[2] * k2 + qh[3] * k3;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) {
                if constexpr (Q8) sc[h][j - j0] = d * ksr[u] * scale;
                else              sc[h][j - j0] = d * scale;
            }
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
            sc[h][j] = Q8 ? p * vsc[j] : p;            // q8: fold the V scale into the P.V weight
            l += p;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (lane == 0) { mh[h] = m; lh[h] = l; }
    }
    __syncthreads();

    // P.V: thread = output dim; VB rows of V are loaded into registers before they are used
    float acc[MAX_REP];
#pragma unroll
    for (int h = 0; h < MAX_REP; ++h) acc[h] = 0.f;
    constexpr int VB = 16;
    for (int jb = 0; jb < nj; jb += VB) {
        float vr[VB];
#pragma unroll
        for (int u = 0; u < VB; ++u) {
            const size_t off = ((size_t)kvh * max_len + j0 + jb + u) * HEAD_DIM + tid;
            if (jb + u < nj) {
                if constexpr (Q8) vr[u] = (float)__ldg(static_cast<const int8_t*>(Vp) + off);
                else vr[u] = __half2float(__ldg(static_cast<const __half*>(Vp) + off));
            } else {
                vr[u] = 0.f;
            }
        }
#pragma unroll
        for (int u = 0; u < VB; ++u) {
            if (jb + u < nj) {
#pragma unroll
                for (int h = 0; h < MAX_REP; ++h)
                    if (h < n_rep) acc[h] += sc[h][jb + u] * vr[u];
            }
        }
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

#define MAX_SPLITS 512                                  // max_len <= 32768

// One block per query head, thread = output dim. The piece maxima / sums are staged in shared memory and
// the part_acc loads are independent (unrolled), so the loop is not a chain of dependent DRAM round trips.
// Summation order (s = 0, 1, ...) is the same sequential fp32 order as a plain loop.
__global__ void __launch_bounds__(THREADS) decode_attn_merge_kernel(
    const int64_t* __restrict__ pos, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ part_acc, __half* __restrict__ out, int num_splits)
{
    __shared__ float pm[MAX_SPLITS], pw[MAX_SPLITS];
    __shared__ float Ms;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int live = ((int)(*pos) + CHUNK) / CHUNK;    // pieces holding at least one key
    const int base = h * num_splits;
    for (int s = tid; s < live; s += THREADS) pm[s] = part_m[base + s];
    __syncthreads();
    if (tid == 0) {
        float M = -INFINITY;
        for (int s = 0; s < live; ++s) M = fmaxf(M, pm[s]);
        Ms = M;
    }
    __syncthreads();
    const float M = Ms;
    for (int s = tid; s < live; s += THREADS) pw[s] = expf(pm[s] - M);
    __syncthreads();
    float L = 0.f, acc = 0.f;
#pragma unroll 8
    for (int s = 0; s < live; ++s) L += part_l[base + s] * pw[s];
#pragma unroll 8
    for (int s = 0; s < live; ++s) acc += part_acc[(size_t)(base + s) * HEAD_DIM + tid] * pw[s];
    out[h * HEAD_DIM + tid] = __float2half(acc / L);
}

// Quantize n new tokens of K and V ([1, n_kv, n, 128] fp16, contiguous) into the q8 cache at slots
// pos[0] + t. Block = 8 warps; warp w of block (t, kv, g) handles head g * 8 + w of K (kv = 0) or V (kv = 1).
// Keys: x = k - kmu[head] (kmu fp32 [n_kv, 128] or null), then H128 x if rot_k; values as is.
__global__ void __launch_bounds__(256) kv_store_q8_kernel(
    const __half* __restrict__ k, const __half* __restrict__ v, int8_t* __restrict__ Kq, __half* __restrict__ Ks,
    int8_t* __restrict__ Vq, __half* __restrict__ Vs, const int64_t* __restrict__ pos, const float* __restrict__ kmu,
    int rot_k, int n, int n_kv, int max_len)
{
    const int t = blockIdx.x, which = blockIdx.y;
    const int h = blockIdx.z * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (h >= n_kv) return;
    const __half* src = (which == 0 ? k : v) + ((size_t)h * n + t) * HEAD_DIM + lane * 4;
    const float2 a = __half22float2(reinterpret_cast<const __half2*>(src)[0]);
    const float2 b = __half22float2(reinterpret_cast<const __half2*>(src)[1]);
    float x[4] = {a.x, a.y, b.x, b.y};
    if (which == 0) {
        if (kmu != nullptr) {
            const float4 m = *reinterpret_cast<const float4*>(kmu + h * HEAD_DIM + lane * 4);
            x[0] -= m.x; x[1] -= m.y; x[2] -= m.z; x[3] -= m.w;
        }
        if (rot_k) fwht128_warp(x, lane);
    }
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half s16 = __float2half_rn(amax / 127.f);
    const float s = __half2float(s16);
    const float inv = s > 0.f ? 1.f / s : 0.f;
    auto qz = [&](float y) { return (signed char)max(-127, min(127, __float2int_rn(y * inv))); };
    const size_t slot = (size_t)(*pos) + t;
    int8_t* dq = (which == 0 ? Kq : Vq) + ((size_t)h * max_len + slot) * HEAD_DIM + lane * 4;
    *reinterpret_cast<char4*>(dq) = make_char4(qz(x[0]), qz(x[1]), qz(x[2]), qz(x[3]));
    if (lane == 0) (which == 0 ? Ks : Vs)[(size_t)h * max_len + slot] = s16;
}

extern "C" int decode_attn_num_splits(int max_len) { return (max_len + CHUNK - 1) / CHUNK; }

extern "C" void launch_decode_attention(
    const __half* q, const void* K, const void* V, const __half* Ks, const __half* Vs, int q8,
    const int64_t* pos, float* part_m, float* part_l, float* part_acc, __half* out, int n_heads, int n_kv,
    int max_len, float scale, int rot_q, cudaStream_t stream)
{
    const int n_rep = n_heads / n_kv;
    const int num_splits = decode_attn_num_splits(max_len);
    const dim3 grid(num_splits, n_kv);
#define SPLIT(Q, R) decode_attn_split_kernel<Q, R><<<grid, THREADS, 0, stream>>>( \
        q, K, V, Ks, Vs, pos, part_m, part_l, part_acc, n_rep, max_len, num_splits, scale, rot_q)
    if (q8) { if (n_rep == 4) SPLIT(true, 4);  else SPLIT(true, 0); }
    else    { if (n_rep == 4) SPLIT(false, 4); else SPLIT(false, 0); }
#undef SPLIT
    decode_attn_merge_kernel<<<n_heads, THREADS, 0, stream>>>(pos, part_m, part_l, part_acc, out, num_splits);
}

extern "C" void launch_kv_store_q8(
    const __half* k, const __half* v, int8_t* Kq, __half* Ks, int8_t* Vq, __half* Vs, const int64_t* pos,
    const float* kmu, int rot_k, int n, int n_kv, int max_len, cudaStream_t stream)
{
    kv_store_q8_kernel<<<dim3(n, 2, (n_kv + 7) / 8), 256, 0, stream>>>(
        k, v, Kq, Ks, Vq, Vs, pos, kmu, rot_k, n, n_kv, max_len);
}
