// cuda_nf4_hadamard.cu - Fused randomized-Hadamard + NF4 (G=128) linear for the Little Bit Stage 4 runtime.
//
//   y[t, o] = sum_k  W'[o, k] * x'[t, k],    x' = blockdiag(H_128) * (signs (.) x[t])   (H_128 orthonormal)
//   W'[o, k] = lut[code(o, k)] * scale[o, k / 128]
//
// Weight layout (rotated space):  qweight int32 [rows, K/8], code of column 8w+i in bits 4i..4i+3
//                                 scales  fp16  [rows, K/128]
// Modes:  MODE 0  plain   : rows == n_out, y[t, o] = acc(o)
//         MODE 1  swiglu  : rows == 2*n_out (gate rows then up rows), y[t, o] = silu(acc(o)) * acc(n_out + o)
//
// Block = 256 threads (8 warps). Each warp owns 2 weight rows (MODE 0: o, o+1 / MODE 1: gate o, up o).
// K is processed in 1024-column tiles:
//   1) the 8 warps rotate the tile of x for all T tokens of the block into shared memory
//      (128-point FWHT: 4 values per lane, 2 in-register stages + 5 __shfl_xor stages)
//   2) every lane streams one uint4 (32 NF4 codes, all in one 128-col scale group) per row, decodes them
//      through a 16-entry shared-memory LUT (16 distinct banks -> conflict free) and FMAs in FP32.
//   x tile is stored padded (+4 floats every 32) so the per-lane float4 reads are bank-conflict free.
// Prefill (M > 1) uses this tiled kernel with T = 4 / 8 tokens per block (each weight decoded once per T tokens).
// Decode (M == 1) uses nf4_hadamard_gemv_kernel below: persistent, x rotated once per block, pipelined loads.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#define TILE_COLS 1024
#define TILE_WORDS (TILE_COLS / 8)          // 128 uint32 per row per tile
#define PADDED_TILE (TILE_COLS + TILE_COLS / 8) // 1152 floats: +4 per 32
#define WARPS 8
#ifndef GEMV_BATCH
#define GEMV_BATCH 1
#endif

__device__ __forceinline__ int pad_idx(int p) { return p + ((p >> 5) << 2); }

template <int T, int MODE>
__global__ void __launch_bounds__(256)
nf4_hadamard_linear_kernel(
    const __half*   __restrict__ X,       // [M, K]
    const uint32_t* __restrict__ Wq,      // [rows, K/8]
    const __half*   __restrict__ scales,  // [rows, K/128]
    const __half*   __restrict__ signs,   // [K]
    const float*    __restrict__ lut_g,   // [16]
    __half*         __restrict__ Y,       // [M, n_out]
    int M, int K, int n_out)
{
    __shared__ __align__(16) float xs[T][PADDED_TILE];
    __shared__ float lut[16];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 16) lut[threadIdx.x] = lut_g[threadIdx.x];

    int row_a, row_b;
    if (MODE == 0) { row_a = (blockIdx.x * WARPS + warp) * 2; row_b = row_a + 1; }
    else           { row_a = blockIdx.x * WARPS + warp;      row_b = n_out + row_a; }
    const bool row_ok = (MODE == 0) ? (row_a < n_out) : (row_a < n_out);

    const int words_per_row  = K >> 3;
    const int groups_per_row = K >> 7;
    const int tok0 = blockIdx.y * T;

    float acc[2][T];
    #pragma unroll
    for (int r = 0; r < 2; r++)
        #pragma unroll
        for (int t = 0; t < T; t++) acc[r][t] = 0.f;

    const float inv_sqrt128 = 0.08838834764831845f;
    const int n_tiles = K / TILE_COLS;

    for (int tile = 0; tile < n_tiles; tile++) {
        const int col0 = tile * TILE_COLS;

        // Issue this tile's weight + scale loads first so their DRAM latency overlaps the Hadamard stage.
        uint4 wv[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
        float sv[2] = {0.f, 0.f};
        if (row_ok) {
            const int word_off = tile * TILE_WORDS + lane * 4;
            const int grp      = (col0 >> 7) + (lane >> 2);
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                const int row = r == 0 ? row_a : row_b;
                wv[r] = __ldg(reinterpret_cast<const uint4*>(Wq + (size_t)row * words_per_row + word_off));
                sv[r] = __half2float(scales[(size_t)row * groups_per_row + grp]);
            }
        }
        __syncthreads();   // previous tile fully consumed (also publishes lut on first pass)

        // ---- 1) Hadamard-rotate the x tile for all T tokens into shared memory ----
        for (int c = warp; c < T * 8; c += WARPS) {
            const int t  = c >> 3;
            const int ch = c & 7;
            const int tok = tok0 + t;
            const int col = col0 + ch * 128 + lane * 4;
            float v[4];
            if (tok < M) {
                const uint2 raw = *reinterpret_cast<const uint2*>(X + (size_t)tok * K + col);
                const uint2 sr  = *reinterpret_cast<const uint2*>(signs + col);
                const __half2 x01 = *reinterpret_cast<const __half2*>(&raw.x);
                const __half2 x23 = *reinterpret_cast<const __half2*>(&raw.y);
                const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
                const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
                const float2 a = __half22float2(x01), b = __half22float2(x23);
                const float2 sa = __half22float2(s01), sb = __half22float2(s23);
                v[0] = a.x * sa.x; v[1] = a.y * sa.y; v[2] = b.x * sb.x; v[3] = b.y * sb.y;
            } else {
                v[0] = v[1] = v[2] = v[3] = 0.f;
            }
            // stride 1 and 2 inside the lane
            float p0 = v[0] + v[1], p1 = v[0] - v[1], p2 = v[2] + v[3], p3 = v[2] - v[3];
            v[0] = p0 + p2; v[2] = p0 - p2; v[1] = p1 + p3; v[3] = p1 - p3;
            // strides 4..64 across lanes
            #pragma unroll
            for (int m = 1; m < 32; m <<= 1) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
                    v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
                }
            }
            const int p = ch * 128 + lane * 4;      // 4 consecutive -> same 32-block, contiguous after padding
            float4 st = make_float4(v[0] * inv_sqrt128, v[1] * inv_sqrt128, v[2] * inv_sqrt128, v[3] * inv_sqrt128);
            *reinterpret_cast<float4*>(&xs[t][pad_idx(p)]) = st;
        }
        __syncthreads();

        // ---- 2) NF4 decode + FP32 dot products ----
        if (row_ok) {
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                const float s = sv[r];
                const uint32_t words[4] = {wv[r].x, wv[r].y, wv[r].z, wv[r].w};
                float part[T];
                #pragma unroll
                for (int t = 0; t < T; t++) part[t] = 0.f;
                #pragma unroll
                for (int q = 0; q < 8; q++) {               // 8 float4 groups = 32 weights
                    const uint32_t w = words[q >> 1] >> ((q & 1) * 16);
                    const float w0 = lut[(w      ) & 15];
                    const float w1 = lut[(w >>  4) & 15];
                    const float w2 = lut[(w >>  8) & 15];
                    const float w3 = lut[(w >> 12) & 15];
                    #pragma unroll
                    for (int t = 0; t < T; t++) {
                        const float4 xv = reinterpret_cast<const float4*>(&xs[t][0])[lane * 9 + q];
                        part[t] = fmaf(w0, xv.x, part[t]);
                        part[t] = fmaf(w1, xv.y, part[t]);
                        part[t] = fmaf(w2, xv.z, part[t]);
                        part[t] = fmaf(w3, xv.w, part[t]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < T; t++) acc[r][t] = fmaf(s, part[t], acc[r][t]);
            }
        }
    }

    // ---- warp reduction + epilogue ----
    #pragma unroll
    for (int r = 0; r < 2; r++)
        #pragma unroll
        for (int t = 0; t < T; t++)
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1)
                acc[r][t] += __shfl_xor_sync(0xffffffffu, acc[r][t], m);

    if (lane == 0 && row_ok) {
        #pragma unroll
        for (int t = 0; t < T; t++) {
            const int tok = tok0 + t;
            if (tok >= M) break;
            if (MODE == 0) {
                Y[(size_t)tok * n_out + row_a] = __float2half(acc[0][t]);
                Y[(size_t)tok * n_out + row_b] = __float2half(acc[1][t]);
            } else {
                const float g = acc[0][t];
                Y[(size_t)tok * n_out + row_a] = __float2half(g / (1.f + __expf(-g)) * acc[1][t]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Decode (M == 1) persistent kernel: one 1024-thread block per SM.
//   1) the block rotates the WHOLE x (K <= 12288) into padded shared memory once (<= 55.3 KB)
//   2) warps grid-stride over output units (MODE 0: one row, MODE 1: gate row + up row) with no
//      barriers; each lane keeps 4 uint4 weight loads per row in flight (4 x 1024-col tiles).
// Removes the per-tile __syncthreads, the per-block Hadamard redundancy and the wave tail of the
// tiled kernel for the small o_proj / qkv launches.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float nf4_dot32(uint4 wv, const float* __restrict__ lut, const float4* __restrict__ xv) {
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    float part = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; q++) {
        const uint32_t w = words[q >> 1] >> ((q & 1) * 16);
        const float4 x = xv[q];
        part = fmaf(lut[(w      ) & 15], x.x, part);
        part = fmaf(lut[(w >>  4) & 15], x.y, part);
        part = fmaf(lut[(w >>  8) & 15], x.z, part);
        part = fmaf(lut[(w >> 12) & 15], x.w, part);
    }
    return part;
}

template <int MODE>
__global__ void __launch_bounds__(1024, 1)
nf4_hadamard_gemv_kernel(
    const __half*   __restrict__ X,       // [K]
    const uint32_t* __restrict__ Wq,      // [rows, K/8]
    const __half*   __restrict__ scales,  // [rows, K/128]
    const __half*   __restrict__ signs,   // [K]
    const float*    __restrict__ lut_g,   // [16]
    __half*         __restrict__ Y,       // [n_out]
    int K, int n_out)
{
    extern __shared__ __align__(16) float smem[];
    float* lut = smem;          // 16 floats (64 B keeps xs 16-B aligned)
    float* xs  = smem + 16;     // padded rotated x

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    if (threadIdx.x < 16) lut[threadIdx.x] = lut_g[threadIdx.x];

    const int words_per_row  = K >> 3;
    const int groups_per_row = K >> 7;
    const int n_tiles = K / TILE_COLS;
    const int total_warps = gridDim.x * nwarps;

    // Software-pipelined stream of (unit, tile-batch) work items: the loads of item i+1 are issued
    // before item i is computed, so DRAM latency is hidden across tile batches AND across rows.
    // The very first load is issued before the Hadamard prologue (weights do not depend on x).
    constexpr int B = (MODE == 0) ? GEMV_BATCH : 1;     // 1024-col tiles per work item
    const int nb = (n_tiles + B - 1) / B;
    int u = blockIdx.x * nwarps + warp;

    uint4 cw0[B], cw1[B], nw0[B], nw1[B];
    float cs0[B], cs1[B], ns0[B], ns1[B];

    auto load = [&](int uu, int bb, uint4* w0, uint4* w1, float* s0, float* s1) {
        const uint32_t* w0p = Wq + (size_t)uu * words_per_row + lane * 4;
        const __half*   s0p = scales + (size_t)uu * groups_per_row + (lane >> 2);
        const uint32_t* w1p = Wq + (size_t)(n_out + uu) * words_per_row + lane * 4;
        const __half*   s1p = scales + (size_t)(n_out + uu) * groups_per_row + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < B; j++) {
            const int tb = bb * B + j;
            if (tb < n_tiles) {
                w0[j] = __ldg(reinterpret_cast<const uint4*>(w0p + tb * TILE_WORDS));
                s0[j] = __half2float(s0p[tb * 8]);
                if (MODE == 1) {
                    w1[j] = __ldg(reinterpret_cast<const uint4*>(w1p + tb * TILE_WORDS));
                    s1[j] = __half2float(s1p[tb * 8]);
                }
            }
        }
    };
    if (u < n_out) load(u, 0, cw0, cw1, cs0, cs1);

    const float inv_sqrt128 = 0.08838834764831845f;
    for (int c = warp; c < (K >> 7); c += nwarps) {
        const int col = c * 128 + lane * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(X + col);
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
        *reinterpret_cast<float4*>(&xs[pad_idx(col)]) =
            make_float4(v[0] * inv_sqrt128, v[1] * inv_sqrt128, v[2] * inv_sqrt128, v[3] * inv_sqrt128);
    }
    __syncthreads();

    if (u >= n_out) return;                             // no barriers below
    int b = 0;
    float acc0 = 0.f, acc1 = 0.f;
    while (true) {
        int nu = u, nbb = b + 1;
        if (nbb == nb) { nbb = 0; nu = u + total_warps; }
        const bool has_next = nu < n_out;
        if (has_next) load(nu, nbb, nw0, nw1, ns0, ns1);

        #pragma unroll
        for (int j = 0; j < B; j++) {
            const int tb = b * B + j;
            if (tb < n_tiles) {
                const float4* xv = reinterpret_cast<const float4*>(xs + tb * PADDED_TILE) + lane * 9;
                acc0 = fmaf(cs0[j], nf4_dot32(cw0[j], lut, xv), acc0);
                if (MODE == 1) acc1 = fmaf(cs1[j], nf4_dot32(cw1[j], lut, xv), acc1);
            }
        }
        if (b == nb - 1) {
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
                if (MODE == 1) acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
            }
            if (lane == 0) {
                if (MODE == 0) Y[u] = __float2half(acc0);
                else           Y[u] = __float2half(acc0 / (1.f + __expf(-acc0)) * acc1);
            }
            acc0 = acc1 = 0.f;
        }
        if (!has_next) break;
        #pragma unroll
        for (int j = 0; j < B; j++) { cw0[j] = nw0[j]; cw1[j] = nw1[j]; cs0[j] = ns0[j]; cs1[j] = ns1[j]; }
        u = nu;
        b = nbb;
    }
}

// ---------------------------------------------------------------------------------------------
// Multi-row decode GEMV (M = 2..8, speculative verify; PROJECT_HANDOFF §4r). Row-exact: every output (t, o) is
// computed with the M = 1 GEMV's arithmetic and order - per lane l (columns tile*1024 + 32 l .. + 31 of each
// 1024-column tile) part = the 32-code fmaf chain (nf4_dot32 order), acc = fmaf(scale, part, acc) over the tiles in
// order, then the same xor warp reduction and epilogue - so y[t] is bit-identical to launching the GEMV on x[t].
// Each weight is read from DRAM once for all M rows:
//   1) nf4_rotate_rows_kernel: x [M, K] fp16 -> xr fp32 [M, K/1024, 8, 32] float4 (the GEMV's rotation, verbatim,
//      stored lane-interleaved)
//   2) nf4_gemv_multi_kernel: persistent blocks of 16 warps; a warp owns R_ROWS weight rows (MODE 0: R_ROWS outputs;
//      MODE 1: R_ROWS / 2 gate/up pairs) for the block's TB tokens; the block copies their whole rotated x into
//      shared memory once (no further barriers), the weights are software-pipelined one tile ahead, and each x float4
//      read serves all of the warp's rows. Token teams (below) split larger M * K over blocks sharing weight rows.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
nf4_rotate_rows_kernel(const __half* __restrict__ X, const __half* __restrict__ signs, float* __restrict__ xr,
                       int M, int K)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int chunks = K >> 7;
    if (warp >= M * chunks) return;
    const int t = warp / chunks, c = warp % chunks;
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
    const float inv_sqrt128 = 0.08838834764831845f;
    const int tile = col / TILE_COLS, p = col % TILE_COLS;
    const float4 val = make_float4(v[0] * inv_sqrt128, v[1] * inv_sqrt128, v[2] * inv_sqrt128, v[3] * inv_sqrt128);
    // lane-interleaved: float4 q (columns 4q..4q+3) of GEMV lane l at ((t, tile) * 8 + q) * 32 + l -> a warp's reads
    // of one q are 512 contiguous bytes
    const int gl = p >> 5, q = (p & 31) >> 2;
    reinterpret_cast<float4*>(xr)[(((size_t)t * (K / TILE_COLS) + tile) * 8 + q) * 32 + gl] = val;
}

#define MULTI_THREADS 512
#define MULTI_SMEM_MAX 101376       // sm_86: 99 KB of dynamic shared memory per block
// Token teams: x of TB rows (TB * K fp32) lives in shared memory. When M * K * 4 B does not fit, the M rows are split
// over a team of S = ceil(M / TB) blocks on S SMs that walk the same weight rows in the same order: the weights come
// from DRAM once (first block) and from L2 for the team's other blocks. Block b: team b / S, token share b % S.
template <int TB, int MODE, int R_ROWS>
__global__ void __launch_bounds__(MULTI_THREADS, 1)
nf4_gemv_multi_kernel(
    const float*    __restrict__ xr,      // [M, K/1024, 8, 32] float4, lane-interleaved rotated x
    const uint32_t* __restrict__ Wq,      // [rows, K/8]
    const __half*   __restrict__ scales,  // [rows, K/128]
    const float*    __restrict__ lut_g,   // [16]
    __half*         __restrict__ Y,       // [M, n_out]
    int K, int n_out, int M, int S)
{
    constexpr int NW = MULTI_THREADS / 32;
    constexpr int UNITS = MODE == 0 ? R_ROWS : R_ROWS / 2;   // outputs per warp
    extern __shared__ __align__(16) float msm[];
    float* lut = msm;                                // 16 floats, then x of this block's TB rows
    const float4* xv4 = reinterpret_cast<const float4*>(msm + 16);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int team = blockIdx.x / S, n_teams = gridDim.x / S;
    const int tok0 = (blockIdx.x % S) * TB;
    const int cnt = min(TB, M - tok0);               // rows of this block (the rest of x is zero, outputs skipped)
    if (threadIdx.x < 16) lut[threadIdx.x] = lut_g[threadIdx.x];
    {
        const int n4 = TB * K / 4, live4 = cnt * K / 4;
        const float4* src = reinterpret_cast<const float4*>(xr) + (size_t)tok0 * K / 4;
        float4* dst = reinterpret_cast<float4*>(msm + 16);
        for (int i = threadIdx.x; i < n4; i += MULTI_THREADS)
            dst[i] = i < live4 ? src[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();                                 // lut + x published; no barrier below
    const int words_per_row = K >> 3, groups_per_row = K >> 7, n_tiles = K / TILE_COLS;
    const int per_block = NW * UNITS;
    const int n_groups = (n_out + per_block - 1) / per_block;

    // weights of (group, tile) work items, software-pipelined: item i + 1's loads are issued before item i computes
    int row[R_ROWS];
    bool ok[R_ROWS];
    auto rows_of = [&](int g) {
        const int u0 = g * per_block + warp * UNITS;
        #pragma unroll
        for (int r = 0; r < R_ROWS; r++) {
            const int u = u0 + (MODE == 0 ? r : (r >> 1));
            ok[r] = u < n_out;
            row[r] = MODE == 0 ? u : ((r & 1) ? n_out + u : u);
        }
    };
    uint4 nw[R_ROWS];
    float ns[R_ROWS];
    auto load = [&](int tile) {
        #pragma unroll
        for (int r = 0; r < R_ROWS; r++) {
            if (ok[r]) {
                nw[r] = __ldg(reinterpret_cast<const uint4*>(Wq + (size_t)row[r] * words_per_row +
                                                             tile * TILE_WORDS + lane * 4));
                ns[r] = __half2float(scales[(size_t)row[r] * groups_per_row + tile * 8 + (lane >> 2)]);
            } else {
                nw[r] = make_uint4(0, 0, 0, 0);
                ns[r] = 0.f;
            }
        }
    };
    if (cnt <= 0) return;
    int g = team;
    if (g >= n_groups) return;                       // uniform per block
    rows_of(g);
    load(0);

    for (; g < n_groups; g += n_teams) {
        float acc[R_ROWS][TB];
        #pragma unroll
        for (int r = 0; r < R_ROWS; r++)
            #pragma unroll
            for (int t = 0; t < TB; t++) acc[r][t] = 0.f;
        bool ok_cur[R_ROWS];
        int row_cur[R_ROWS];
        #pragma unroll
        for (int r = 0; r < R_ROWS; r++) { ok_cur[r] = ok[r]; row_cur[r] = row[r]; }

        for (int tile = 0; tile < n_tiles; tile++) {
            uint4 wv[R_ROWS];
            float sv[R_ROWS];
            #pragma unroll
            for (int r = 0; r < R_ROWS; r++) { wv[r] = nw[r]; sv[r] = ns[r]; }
            if (tile + 1 < n_tiles) {
                load(tile + 1);
            } else if (g + n_teams < n_groups) {
                rows_of(g + n_teams);
                load(0);
            }
            float part[R_ROWS][TB];
            #pragma unroll
            for (int r = 0; r < R_ROWS; r++)
                #pragma unroll
                for (int t = 0; t < TB; t++) part[r][t] = 0.f;
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                float wl[R_ROWS][4];
                #pragma unroll
                for (int r = 0; r < R_ROWS; r++) {
                    const uint32_t words[4] = {wv[r].x, wv[r].y, wv[r].z, wv[r].w};
                    const uint32_t w = words[q >> 1] >> ((q & 1) * 16);
                    wl[r][0] = lut[(w      ) & 15];
                    wl[r][1] = lut[(w >>  4) & 15];
                    wl[r][2] = lut[(w >>  8) & 15];
                    wl[r][3] = lut[(w >> 12) & 15];
                }
                #pragma unroll
                for (int t = 0; t < TB; t++) {
                    const float4 x = xv4[((t * n_tiles + tile) * 8 + q) * 32 + lane];
                    #pragma unroll
                    for (int r = 0; r < R_ROWS; r++) {
                        part[r][t] = fmaf(wl[r][0], x.x, part[r][t]);
                        part[r][t] = fmaf(wl[r][1], x.y, part[r][t]);
                        part[r][t] = fmaf(wl[r][2], x.z, part[r][t]);
                        part[r][t] = fmaf(wl[r][3], x.w, part[r][t]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R_ROWS; r++)
                #pragma unroll
                for (int t = 0; t < TB; t++) acc[r][t] = fmaf(sv[r], part[r][t], acc[r][t]);
        }
        #pragma unroll
        for (int r = 0; r < R_ROWS; r++)
            #pragma unroll
            for (int t = 0; t < TB; t++)
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) acc[r][t] += __shfl_xor_sync(0xffffffffu, acc[r][t], m);
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < R_ROWS; r += (MODE == 0 ? 1 : 2)) {
                if (!ok_cur[r]) continue;
                const int u = row_cur[r];                // MODE 1: the gate row index == the output index
                #pragma unroll
                for (int t = 0; t < TB; t++) {
                    if (t >= cnt) break;
                    if (MODE == 0) {
                        Y[(size_t)(tok0 + t) * n_out + u] = __float2half(acc[r][t]);
                    } else {
                        const float a0 = acc[r][t], a1 = acc[r + 1][t];
                        Y[(size_t)(tok0 + t) * n_out + u] = __float2half(a0 / (1.f + __expf(-a0)) * a1);
                    }
                }
            }
        }
    }
}

static int g_num_sms = 0;
static int g_multi_enabled = 1;

template <int TB, int MODE>
static void launch_multi_t(const float* xr, const uint32_t* Wq, const __half* scales, const float* lut, __half* Y,
                           int M, int K, int n_out, cudaStream_t stream)
{
    constexpr int R = 4;
    const int S = (M + TB - 1) / TB;
    const int per_block = (MULTI_THREADS / 32) * (MODE == 0 ? R : R / 2);
    const int groups = (n_out + per_block - 1) / per_block;
    int teams = g_num_sms / S;
    if (teams > groups) teams = groups;
    if (teams < 1) teams = 1;
    const int smem = (16 + TB * K) * (int)sizeof(float);
    static int configured = 0;
    if (!configured) {
        cudaFuncSetAttribute(nf4_gemv_multi_kernel<TB, MODE, R>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MULTI_SMEM_MAX);
        configured = 1;
    }
    nf4_gemv_multi_kernel<TB, MODE, R><<<teams * S, MULTI_THREADS, smem, stream>>>(xr, Wq, scales, lut, Y, K, n_out,
                                                                                   M, S);
}

extern "C" void nf4_set_multi(int enabled) { g_multi_enabled = enabled; }
extern "C" int nf4_multi_enabled() { return g_multi_enabled; }

// x [M, K] fp16 (2 <= M <= 8), xr workspace fp32 [M * K] (nf4_multi_workspace_floats)
extern "C" void launch_nf4_hadamard_linear_multi(
    const __half* X, const uint32_t* Wq, const __half* scales, const __half* signs, const float* lut, float* xr,
    __half* Y, int M, int K, int n_out, int mode, cudaStream_t stream)
{
    if (g_num_sms == 0) {
        int dev; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
    }
    const int warps = M * (K >> 7);
    nf4_rotate_rows_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(X, signs, xr, M, K);
    // rows per block: as many as fit in shared memory, then split evenly over the team
    int fit = (MULTI_SMEM_MAX / (int)sizeof(float) - 16) / K;
    if (fit > 6) fit = 6;
    const int S = (M + fit - 1) / fit;
    const int TB = (M + S - 1) / S;
#define MULTI(TT) do { if (mode == 0) launch_multi_t<TT, 0>(xr, Wq, scales, lut, Y, M, K, n_out, stream); \
                       else           launch_multi_t<TT, 1>(xr, Wq, scales, lut, Y, M, K, n_out, stream); } while (0)
    switch (TB) {
        case 1: MULTI(1); break;
        case 2: MULTI(2); break;
        case 3: MULTI(3); break;
        case 4: MULTI(4); break;
        case 5: MULTI(5); break;
        default: MULTI(6); break;
    }
#undef MULTI
}

extern "C" int nf4_multi_workspace_floats(int M, int K) { return M * K; }

template <int MODE>
static void launch_gemv(const __half* X, const uint32_t* Wq, const __half* scales, const __half* signs,
                        const float* lut, __half* Y, int K, int n_out, cudaStream_t stream)
{
    static int configured_smem = 0;
    if (g_num_sms == 0) {
        int dev; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
    }
    const int smem = (16 + (K / TILE_COLS) * PADDED_TILE) * (int)sizeof(float);
    if (smem > configured_smem) {
        cudaFuncSetAttribute(nf4_hadamard_gemv_kernel<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        configured_smem = smem;
    }
    nf4_hadamard_gemv_kernel<MODE><<<g_num_sms, 1024, smem, stream>>>(X, Wq, scales, signs, lut, Y, K, n_out);
}

template <int T, int MODE>
static void launch_t(const __half* X, const uint32_t* Wq, const __half* scales, const __half* signs,
                     const float* lut, __half* Y, int M, int K, int n_out, cudaStream_t stream)
{
    const int outs_per_block = (MODE == 0) ? WARPS * 2 : WARPS;
    dim3 grid((n_out + outs_per_block - 1) / outs_per_block, (M + T - 1) / T);
    nf4_hadamard_linear_kernel<T, MODE><<<grid, 256, 0, stream>>>(X, Wq, scales, signs, lut, Y, M, K, n_out);
}

extern "C" void launch_nf4_hadamard_linear(
    const __half* X, const uint32_t* Wq, const __half* scales, const __half* signs, const float* lut,
    __half* Y, int M, int K, int n_out, int mode, cudaStream_t stream)
{
    if (M == 1 && K <= 12288) {
        if (mode == 0) launch_gemv<0>(X, Wq, scales, signs, lut, Y, K, n_out, stream);
        else           launch_gemv<1>(X, Wq, scales, signs, lut, Y, K, n_out, stream);
    } else if (M == 1) {
        if (mode == 0) launch_t<1, 0>(X, Wq, scales, signs, lut, Y, M, K, n_out, stream);
        else           launch_t<1, 1>(X, Wq, scales, signs, lut, Y, M, K, n_out, stream);
    } else if (M <= 4) {
        if (mode == 0) launch_t<4, 0>(X, Wq, scales, signs, lut, Y, M, K, n_out, stream);
        else           launch_t<4, 1>(X, Wq, scales, signs, lut, Y, M, K, n_out, stream);
    } else {
        if (mode == 0) launch_t<8, 0>(X, Wq, scales, signs, lut, Y, M, K, n_out, stream);
        else           launch_t<8, 1>(X, Wq, scales, signs, lut, Y, M, K, n_out, stream);
    }
}
