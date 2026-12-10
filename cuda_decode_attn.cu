// cuda_decode_attn.cu - single-token GQA decode attention over a static KV cache, fp32 end to end.
//
// Matches PyTorch's math SDPA (which upcasts fp16 q/k/v to fp32): scores, softmax and P.V are all fp32,
// only the output is rounded to fp16. Flash-decoding layout: kernel 1 splits the live keys into CHUNK-key
// pieces (one block per (piece, kv head), all n_rep query heads of that kv head together) and writes a
// partial (max, sum, acc[D]); kernel 2 merges the pieces. The live length (pos + 1) is read from device
// memory, so one CUDA graph serves every position and no work is spent on empty cache slots.
//
// Two cache formats:
//   fp16  K, V [1, n_kv, L, 128] __half (head-major)
//   q8    token-major records, one per slot: uint8 [L, REC], REC = n_kv * 260 bytes (2,080 for 8 kv heads):
//           K int8 [n_kv][128] | V int8 [n_kv][128] | K scale fp16 [n_kv] | V scale fp16 [n_kv]
//         so the filled prefix of a layer (slots 0 .. n-1) is one contiguous n * REC block: the pinned-RAM cache
//         (run_qwen3_nf4.py --kv-offload pinned) streams exactly that block to the GPU per layer. Symmetric
//         per-(head, slot) INT8: scale = fp16(max|x| / 127), q = clamp(round(x / scale), -127, 127).
//         kv_store_q8 quantizes new tokens into the cache (and optionally into a mapped host mirror); the
//         attention kernel computes score = (q . k_int) * scale_k and P.V with p * scale_v. The layout only
//         changes addresses: the arithmetic and its order are those of the former head-major q8 kernel.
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

// Cache addressing (elements of the K / V type; scales in __half): element d of key j of kv head h is
// K[h * hs + j * ts + d], its scale Ks[h + j * ss] (q8 only). fp16: hs = L * 128, ts = 128. q8: hs = 128, ts = REC,
// ss = REC / 2.
struct CacheLayout { size_t hs, ts, ss; };

// NREP > 0: compile-time n_rep (all head loops unrolled, so the per-key shuffle reductions of the heads and keys
// interleave instead of running as one serial chain); NREP == 0: runtime n_rep.
// q8 only: pp != null -> the record cache base is read from device memory (*pp) instead of Kp: a CUDA graph whose
// layers move between buffers (pinned-RAM cache, resident layers) patches a pointer table, not kernel parameters.
template <bool Q8, int NREP>
__global__ void __launch_bounds__(THREADS) decode_attn_split_kernel(
    const __half* __restrict__ q, const void* Kp, const void* Vp, const __half* Ks, const __half* Vs,
    const CacheLayout lay, const uint8_t* const* __restrict__ pp,
    const int64_t* __restrict__ pos, float* __restrict__ part_m, float* __restrict__ part_l,
    float* __restrict__ part_acc, int n_rep_rt, int num_splits, float scale, int rot_q)
{
    if (Q8 && pp != nullptr) {
        const int n_kv = gridDim.y;
        const uint8_t* base = *pp;
        Kp = base;
        Vp = base + (size_t)n_kv * HEAD_DIM;
        Ks = reinterpret_cast<const __half*>(base + (size_t)2 * n_kv * HEAD_DIM);
        Vs = Ks + n_kv;
    }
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
    if (Q8 && tid < nj) vsc[tid] = __half2float(Vs[(size_t)kvh + (size_t)(j0 + tid) * lay.ss]);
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
                const int8_t* Kh = static_cast<const int8_t*>(Kp) + (size_t)kvh * lay.hs;
                const char4 kc = __ldg(reinterpret_cast<const char4*>(Kh + (size_t)j * lay.ts + lane * 4));
                kr[u] = make_float4((float)kc.x, (float)kc.y, (float)kc.z, (float)kc.w);
                ksr[u] = __half2float(Ks[(size_t)kvh + (size_t)j * lay.ss]);
            } else {
                const __half* Kh = static_cast<const __half*>(Kp) + (size_t)kvh * lay.hs;
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(Kh + (size_t)j * lay.ts + lane * 4));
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
            const size_t off = (size_t)kvh * lay.hs + (size_t)(j0 + jb + u) * lay.ts + tid;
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

// Quantize n new tokens of K and V ([1, n_kv, n, 128] fp16, contiguous) into the q8 record cache at slots
// pos[0] + t, and the same bytes into `mirror` if non-null (a mapped pinned host copy of the layer: the GPU
// writes it through PCIe, so the pinned-RAM cache needs no separate D2H copy). Block = 8 warps; warp w of block
// (t, kv, g) handles head g * 8 + w of K (kv = 0) or V (kv = 1).
// Keys: x = k - kmu[head] (kmu fp32 [n_kv, 128] or null), then H128 x if rot_k; values as is.
__global__ void __launch_bounds__(256) kv_store_q8_kernel(
    const __half* __restrict__ k, const __half* __restrict__ v, uint8_t* cache, uint8_t* const* __restrict__ pp,
    uint8_t* __restrict__ mirror, const int64_t* __restrict__ pos, const float* __restrict__ kmu,
    int rot_k, int n, int n_kv)
{
    if (pp != nullptr) cache = *pp;                    // cache base from a device pointer table (graph-patchable)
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
    const size_t rec = (size_t)n_kv * 260;
    const size_t base = ((size_t)(*pos) + t) * rec;
    const size_t code = base + (size_t)which * n_kv * HEAD_DIM + (size_t)h * HEAD_DIM + lane * 4;
    const size_t sc = base + (size_t)2 * n_kv * HEAD_DIM + ((size_t)which * n_kv + h) * 2;
    const char4 c4 = make_char4(qz(x[0]), qz(x[1]), qz(x[2]), qz(x[3]));
    *reinterpret_cast<char4*>(cache + code) = c4;
    if (lane == 0) *reinterpret_cast<__half*>(cache + sc) = s16;
    if (mirror != nullptr) {
        *reinterpret_cast<char4*>(mirror + code) = c4;
        if (lane == 0) *reinterpret_cast<__half*>(mirror + sc) = s16;
    }
}

extern "C" int decode_attn_num_splits(int max_len) { return (max_len + CHUNK - 1) / CHUNK; }

// Host stub of the q8 / n_rep 4 split kernel: the decode graph finds its 36 kernel nodes by this function and resizes
// their grid to the live plan capacity (cuda_kv_offload.cpp set_kernel_grid_x). The kernel reads its partial-slot
// stride from num_splits, never gridDim.x, so any grid >= the live pieces computes the same bits (PROJECT_HANDOFF §4n).
extern "C" const void* decode_attn_q8_split_fn() { return (const void*)decode_attn_split_kernel<true, 4>; }

static void launch_split(bool q8, int n_rep, dim3 grid, cudaStream_t stream, const __half* q, const void* K,
                         const void* V, const __half* Ks, const __half* Vs, CacheLayout lay, const uint8_t* const* pp,
                         const int64_t* pos, float* part_m, float* part_l, float* part_acc, int num_splits,
                         float scale, int rot_q)
{
#define SPLIT(Q, R) decode_attn_split_kernel<Q, R><<<grid, THREADS, 0, stream>>>( \
        q, K, V, Ks, Vs, lay, pp, pos, part_m, part_l, part_acc, n_rep, num_splits, scale, rot_q)
    if (q8) { if (n_rep == 4) SPLIT(true, 4);  else SPLIT(true, 0); }
    else    { if (n_rep == 4) SPLIT(false, 4); else SPLIT(false, 0); }
#undef SPLIT
}

// fp16 head-major cache K, V [1, n_kv, max_len, 128]
extern "C" void launch_decode_attention(
    const __half* q, const void* K, const void* V, const int64_t* pos, float* part_m, float* part_l,
    float* part_acc, __half* out, int n_heads, int n_kv, int max_len, float scale, cudaStream_t stream)
{
    const int num_splits = decode_attn_num_splits(max_len);
    const CacheLayout lay{(size_t)max_len * HEAD_DIM, HEAD_DIM, 0};
    launch_split(false, n_heads / n_kv, dim3(num_splits, n_kv), stream, q, K, V, nullptr, nullptr, lay, nullptr,
                 pos, part_m, part_l, part_acc, num_splits, scale, 0);
    decode_attn_merge_kernel<<<n_heads, THREADS, 0, stream>>>(pos, part_m, part_l, part_acc, out, num_splits);
}

// q8 record cache uint8 [max_len, n_kv * 260] at `cache`, or (pp != null) at the address stored in *pp
extern "C" void launch_decode_attention_q8(
    const __half* q, const uint8_t* cache, const int64_t* pp, const int64_t* pos, float* part_m, float* part_l,
    float* part_acc, __half* out, int n_heads, int n_kv, int max_len, float scale, int rot_q, cudaStream_t stream)
{
    const int num_splits = decode_attn_num_splits(max_len);
    const size_t rec = (size_t)n_kv * 260;
    const CacheLayout lay{HEAD_DIM, rec, rec / 2};
    const __half* ks = cache ? reinterpret_cast<const __half*>(cache + (size_t)2 * n_kv * HEAD_DIM) : nullptr;
    launch_split(true, n_heads / n_kv, dim3(num_splits, n_kv), stream, q, cache,
                 cache ? cache + (size_t)n_kv * HEAD_DIM : nullptr, ks, ks ? ks + n_kv : nullptr, lay,
                 reinterpret_cast<const uint8_t* const*>(pp), pos, part_m, part_l, part_acc, num_splits, scale, rot_q);
    decode_attn_merge_kernel<<<n_heads, THREADS, 0, stream>>>(pos, part_m, part_l, part_acc, out, num_splits);
}

// ---------------------------------------------------------------------------------------------------------------
// Multi-query decode attention for speculative verify (PROJECT_HANDOFF §4r): MQ <= 8 consecutive queries at positions
// pos .. pos + MQ - 1 over the q8 record cache (n_rep 4). Query m attends to slots 0 .. pos + m (causal). One block per
// (64-key piece, kv head) loads the piece's K / V once for all MQ queries; for every query it repeats the M = 1 split
// kernel's arithmetic over that query's live keys of the piece (same per-key dot product, same max / exp-sum, same
// in-order P.V), and the merge repeats decode_attn_merge_kernel per query with its own live piece count, so query m's
// output is bit-identical to the M = 1 decode attention at position pos + m.
// Workspace and partial stride come from device memory (vws[0] = float* base, vws[1] = num_splits): the verify graph
// places them in the KV pool's spare region of the current plan and sizes the stride to the plan capacity.
// Workspace layout: part_m [MQ * heads * ns] | part_l [MQ * heads * ns] | part_acc [MQ * heads * ns * 128].
// ---------------------------------------------------------------------------------------------------------------
#define MQ_REP 4
template <int MQ>
__global__ void __launch_bounds__(THREADS) decode_attn_split_mq_kernel(
    const __half* __restrict__ q, const uint8_t* const* __restrict__ pp, const int64_t* __restrict__ pos,
    const int64_t* __restrict__ vws, int n_heads, float scale, int rot_q)
{
    constexpr int ROWS = MQ * MQ_REP;
    const int n_kv = gridDim.y;
    const uint8_t* base = *pp;
    const int8_t* Kp = reinterpret_cast<const int8_t*>(base);
    const int8_t* Vp = reinterpret_cast<const int8_t*>(base + (size_t)n_kv * HEAD_DIM);
    const __half* Ks = reinterpret_cast<const __half*>(base + (size_t)2 * n_kv * HEAD_DIM);
    const __half* Vs = Ks + n_kv;
    const size_t ts = (size_t)n_kv * 260, ss = ts / 2;           // record bytes, record halves
    float* ws = reinterpret_cast<float*>(vws[0]);
    const int ns = (int)vws[1];
    float* part_m = ws;
    float* part_l = ws + (size_t)MQ * n_heads * ns;
    float* part_acc = ws + (size_t)2 * MQ * n_heads * ns;

    const int s = blockIdx.x, kvh = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p0 = (int)(*pos);
    const int j0 = s * CHUNK;
    const int head0 = kvh * MQ_REP;
    if (j0 >= p0 + MQ) {                               // empty for every query (outside every live length)
        return;                                        // (merges read pieces < live only)
    }
    const int nj_max = min(j0 + CHUNK, p0 + MQ) - j0;   // keys of the piece visible to the last query
    auto nj_of = [&](int m) { return max(0, min(CHUNK, p0 + m + 1 - j0)); };

    __shared__ float qs[ROWS][HEAD_DIM];
    __shared__ __align__(16) float sc[ROWS][CHUNK];
    __shared__ float mh[ROWS], lh[ROWS];
    __shared__ float vsc[CHUNK];

    for (int i = tid; i < ROWS * HEAD_DIM; i += THREADS) {
        const int row = i / HEAD_DIM, d = i % HEAD_DIM, m = row / MQ_REP, h = row % MQ_REP;
        qs[row][d] = __half2float(q[((size_t)m * n_heads + head0 + h) * HEAD_DIM + d]);
    }
    if (tid < nj_max) vsc[tid] = __half2float(Vs[(size_t)kvh + (size_t)(j0 + tid) * ss]);
    __syncthreads();
    if (rot_q) {
        for (int r = warp; r < ROWS; r += THREADS / 32) {
            float v4[4] = {qs[r][lane * 4], qs[r][lane * 4 + 1], qs[r][lane * 4 + 2], qs[r][lane * 4 + 3]};
            fwht128_warp(v4, lane);
#pragma unroll
            for (int j = 0; j < 4; j++) qs[r][lane * 4 + j] = v4[j];
        }
        __syncthreads();
    }

    // scores. Warp w owns rows w * MQ .. w * MQ + MQ - 1 (q in registers) and walks all keys of the piece in batches of
    // 8. Per row, each lane forms its 4-dim partial for 8 keys (the M = 1 expression), then a transposed butterfly
    // reduces the 8 keys across lanes: offsets 16, 8, 4 halve the key set while summing lane pairs (l, l ^ off), then
    // offsets 2 and 1 add as in the M = 1 kernel. Every key's sum pairs lanes in the M = 1 order (16, 8, 4, 2, 1), and
    // fp32 addition is commutative, so each score is bit-identical to the M = 1 kernel's xor-shuffle reduction.
    __shared__ float ksh[CHUNK];
    if (tid < CHUNK) ksh[tid] = tid < nj_max ? __half2float(Ks[(size_t)kvh + (size_t)(j0 + tid) * ss]) : 0.f;
    float qr[MQ][4];
#pragma unroll
    for (int i = 0; i < MQ; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) qr[i][c] = qs[warp * MQ + i][lane * 4 + c];
    __syncthreads();                                   // ksh published
    const int b4 = (lane >> 4) & 1, b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
    const int kslot = b4 * 4 + b3 * 2 + b2;            // key of the batch this lane holds after the transpose
    const int8_t* Kh = Kp + (size_t)kvh * HEAD_DIM + lane * 4;
    for (int kb = 0; kb < nj_max; kb += 8) {
        float4 kf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = j0 + kb + i;
            if (kb + i < nj_max) {
                const char4 kc = __ldg(reinterpret_cast<const char4*>(Kh + (size_t)j * ts));
                kf[i] = make_float4((float)kc.x, (float)kc.y, (float)kc.z, (float)kc.w);
            } else {
                kf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
#pragma unroll
        for (int i = 0; i < MQ; ++i) {
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                v[k] = qr[i][0] * kf[k].x + qr[i][1] * kf[k].y + qr[i][2] * kf[k].z + qr[i][3] * kf[k].w;
            float w4[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {              // offset 16: keep keys 4 b4 .. +3
                const float send = b4 ? v[k] : v[k + 4];
                const float keep = b4 ? v[k + 4] : v[k];
                w4[k] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
            }
            float w2[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {              // offset 8
                const float send = b3 ? w4[k] : w4[k + 2];
                const float keep = b3 ? w4[k + 2] : w4[k];
                w2[k] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
            }
            float d;
            {                                          // offset 4
                const float send = b2 ? w2[0] : w2[1];
                const float keep = b2 ? w2[1] : w2[0];
                d = keep + __shfl_xor_sync(0xffffffffu, send, 4);
            }
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if ((lane & 3) == 0 && kb + kslot < nj_max) sc[warp * MQ + i][kb + kslot] = d * ksh[kb + kslot] * scale;
        }
    }
    __syncthreads();

    for (int r = warp; r < ROWS; r += THREADS / 32) {
        const int nj = nj_of(r / MQ_REP);
        float m = -INFINITY;
        for (int j = lane; j < nj; j += 32) m = fmaxf(m, sc[r][j]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float l = 0.f;
        for (int j = lane; j < nj; j += 32) {
            const float p = expf(sc[r][j] - m);
            sc[r][j] = p * vsc[j];
            l += p;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (lane == 0) { mh[r] = m; lh[r] = l; }
    }
    __syncthreads();

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
    int njr[MQ];
#pragma unroll
    for (int m = 0; m < MQ; ++m) njr[m] = nj_of(m);
    constexpr int VB = 16;
    for (int jb = 0; jb < nj_max; jb += VB) {
        float vr[VB];
#pragma unroll
        for (int u = 0; u < VB; ++u) {
            const size_t off = (size_t)kvh * HEAD_DIM + (size_t)(j0 + jb + u) * ts + tid;
            vr[u] = jb + u < nj_max ? (float)__ldg(Vp + off) : 0.f;
        }
#pragma unroll
        for (int u4 = 0; u4 < VB; u4 += 4) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4 p4 = *reinterpret_cast<const float4*>(&sc[r][jb + u4]);
                const int nj = njr[r / MQ_REP];
                if (jb + u4 + 0 < nj) acc[r] += p4.x * vr[u4 + 0];
                if (jb + u4 + 1 < nj) acc[r] += p4.y * vr[u4 + 1];
                if (jb + u4 + 2 < nj) acc[r] += p4.z * vr[u4 + 2];
                if (jb + u4 + 3 < nj) acc[r] += p4.w * vr[u4 + 3];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int m = r / MQ_REP;
        if (njr[m] == 0) continue;                     // piece beyond query m's live length: never merged
        const int idx = (m * n_heads + head0 + r % MQ_REP) * ns + s;
        part_acc[(size_t)idx * HEAD_DIM + tid] = acc[r];
        if (tid == 0) { part_m[idx] = mh[r]; part_l[idx] = lh[r]; }
    }
}

// grid (n_heads, MQ): query m's merge = decode_attn_merge_kernel at position pos + m
template <int MQ>
__global__ void __launch_bounds__(THREADS) decode_attn_merge_mq_kernel(
    const int64_t* __restrict__ pos, const int64_t* __restrict__ vws, __half* __restrict__ out, int n_heads)
{
    __shared__ float pm[MAX_SPLITS], pw[MAX_SPLITS];
    __shared__ float Ms;
    const int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    const float* ws = reinterpret_cast<const float*>(vws[0]);
    const int ns = (int)vws[1];
    const float* part_m = ws;
    const float* part_l = ws + (size_t)MQ * n_heads * ns;
    const float* part_acc = ws + (size_t)2 * MQ * n_heads * ns;
    const int live = ((int)(*pos) + m + CHUNK) / CHUNK;
    const int base = (m * n_heads + h) * ns;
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
    out[((size_t)m * n_heads + h) * HEAD_DIM + tid] = __float2half(acc / L);
}

extern "C" size_t decode_attn_mq_ws_floats(int mq, int n_heads, int num_splits)
{
    return (size_t)mq * n_heads * num_splits * (2 + HEAD_DIM);
}

extern "C" const void* decode_attn_q8_mq_split_fn(int mq)
{
    switch (mq) {
        case 2: return (const void*)decode_attn_split_mq_kernel<2>;
        case 3: return (const void*)decode_attn_split_mq_kernel<3>;
        case 4: return (const void*)decode_attn_split_mq_kernel<4>;
        case 5: return (const void*)decode_attn_split_mq_kernel<5>;
        case 6: return (const void*)decode_attn_split_mq_kernel<6>;
        case 7: return (const void*)decode_attn_split_mq_kernel<7>;
        default: return (const void*)decode_attn_split_mq_kernel<8>;
    }
}

// q [mq, n_heads, 128] fp16; cache base read from *pp; grid_splits >= live pieces of the last query (graph-resizable)
extern "C" void launch_decode_attention_q8_mq(
    const __half* q, const int64_t* pp, const int64_t* pos, const int64_t* vws, __half* out, int mq, int n_heads,
    int n_kv, int grid_splits, float scale, int rot_q, cudaStream_t stream)
{
    const dim3 grid(grid_splits, n_kv);
    const uint8_t* const* p = reinterpret_cast<const uint8_t* const*>(pp);
#define MQK(MM) do { decode_attn_split_mq_kernel<MM><<<grid, THREADS, 0, stream>>>(q, p, pos, vws, n_heads, scale, rot_q); \
                     decode_attn_merge_mq_kernel<MM><<<dim3(n_heads, MM), THREADS, 0, stream>>>(pos, vws, out, n_heads); } while (0)
    switch (mq) {
        case 2: MQK(2); break;
        case 3: MQK(3); break;
        case 4: MQK(4); break;
        case 5: MQK(5); break;
        case 6: MQK(6); break;
        case 7: MQK(7); break;
        default: MQK(8); break;
    }
#undef MQK
}

extern "C" void launch_kv_store_q8(
    const __half* k, const __half* v, uint8_t* cache, const int64_t* pp, uint8_t* mirror, const int64_t* pos,
    const float* kmu, int rot_k, int n, int n_kv, cudaStream_t stream)
{
    kv_store_q8_kernel<<<dim3(n, 2, (n_kv + 7) / 8), 256, 0, stream>>>(
        k, v, cache, reinterpret_cast<uint8_t* const*>(pp), mirror, pos, kmu, rot_k, n, n_kv);
}
