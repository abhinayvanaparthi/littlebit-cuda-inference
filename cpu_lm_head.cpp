// cpu_lm_head.cpp - INT8 "scout" GEMV for the CPU lm_head (Stage A of the two-stage head in cpu_lm_head_ops.py).
//
//   out[r] = scale[r] * sum_j float(q[r, j]) * h[j]        q: int8 [V, D] (per-row symmetric), h: fp32 [D]
//
// Weights stay int8 in RAM (0.62 GB instead of 1.24 GB of fp16), so the GEMV streams half the bytes; the
// activation stays fp32 (no activation quantization), each int8 weight is widened to fp32 in registers and
// accumulated with FMA in fp32. The CPU is memory-bound here, so VNNI (int8 x int8) would add activation error
// without saving time; it is reported by cpu_features() but not used.
//
// ISA is picked at runtime from CPUID + XGETBV: AVX-512F/BW (16 lanes), AVX2+FMA (8 lanes), or scalar.
// MSVC allows these intrinsics without /arch, so one translation unit holds all three paths; only the one the
// CPU and OS support is ever called. Rows are split across OpenMP threads in contiguous ranges (one
// sequential stream per thread for the hardware prefetchers).
#include <torch/extension.h>

#include <immintrin.h>
#include <intrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {

struct CpuFeatures {
    bool avx2 = false, fma = false, avx512f = false, avx512bw = false, avx512vl = false, avx512_vnni = false,
         avx_vnni = false, os_avx = false, os_avx512 = false;
};

CpuFeatures detect() {
    CpuFeatures f;
    int r[4];
    __cpuid(r, 0);
    const int max_leaf = r[0];
    __cpuid(r, 1);
    const bool osxsave = (r[2] >> 27) & 1;
    f.fma = (r[2] >> 12) & 1;
    if (osxsave) {
        const unsigned long long xcr0 = _xgetbv(0);
        f.os_avx = (xcr0 & 0x6) == 0x6;                  // XMM + YMM state
        f.os_avx512 = (xcr0 & 0xE6) == 0xE6;             // + opmask, ZMM_Hi256, Hi16_ZMM
    }
    if (max_leaf >= 7) {
        __cpuidex(r, 7, 0);
        f.avx2 = (r[1] >> 5) & 1;
        f.avx512f = (r[1] >> 16) & 1;
        f.avx512bw = (r[1] >> 30) & 1;
        f.avx512vl = (r[1] >> 31) & 1;
        f.avx512_vnni = (r[2] >> 11) & 1;
        __cpuidex(r, 7, 1);
        f.avx_vnni = (r[0] >> 4) & 1;
    }
    return f;
}

const CpuFeatures& features() {
    static const CpuFeatures f = detect();
    return f;
}

enum Isa { SCALAR = 0, AVX2 = 1, AVX512 = 2 };

Isa best_isa() {
    const CpuFeatures& f = features();
    if (f.avx512f && f.avx512bw && f.os_avx512) return AVX512;
    if (f.avx2 && f.fma && f.os_avx) return AVX2;
    return SCALAR;
}

const char* isa_name(int isa) { return isa == AVX512 ? "avx512" : isa == AVX2 ? "avx2" : "scalar"; }

// ---- row kernels: out[r] for r in [r0, r1) ----

void rows_scalar(const int8_t* q, const float* s, const float* h, float* out, int64_t r0, int64_t r1, int64_t d) {
    for (int64_t r = r0; r < r1; ++r) {
        const int8_t* w = q + r * d;
        float acc = 0.f;
        for (int64_t j = 0; j < d; ++j) acc += float(w[j]) * h[j];
        out[r] = acc * s[r];
    }
}

inline __m512 widen16(const int8_t* p) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
}

void rows_avx512(const int8_t* q, const float* s, const float* h, float* out, int64_t r0, int64_t r1, int64_t d,
                 int pf) {
    // d % 64 == 0 (checked by the caller). 4 rows at a time, 2 accumulators per row (hides FMA latency).
    // pf > 0: while a 4-row block is processed, software-prefetch the block pf blocks ahead (4 lines per step).
    int64_t r = r0;
    const int64_t blk = 4 * d;
    for (; r + 4 <= r1; r += 4) {
        const int8_t* w0 = q + r * d;
        const int8_t* w1 = w0 + d;
        const int8_t* w2 = w1 + d;
        const int8_t* w3 = w2 + d;
        const int8_t* nb = (pf > 0 && r + 4 * (pf + 1) <= r1) ? w0 + pf * blk : nullptr;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
        for (int64_t j = 0; j < d; j += 64) {
            if (nb) {
                const char* p = reinterpret_cast<const char*>(nb + 4 * j);
                _mm_prefetch(p, _MM_HINT_T0);
                _mm_prefetch(p + 64, _MM_HINT_T0);
                _mm_prefetch(p + 128, _MM_HINT_T0);
                _mm_prefetch(p + 192, _MM_HINT_T0);
            }
            const __m512 x0 = _mm512_loadu_ps(h + j), x1 = _mm512_loadu_ps(h + j + 16);
            const __m512 x2 = _mm512_loadu_ps(h + j + 32), x3 = _mm512_loadu_ps(h + j + 48);
            a0 = _mm512_fmadd_ps(widen16(w0 + j), x0, a0);
            a1 = _mm512_fmadd_ps(widen16(w1 + j), x0, a1);
            a2 = _mm512_fmadd_ps(widen16(w2 + j), x0, a2);
            a3 = _mm512_fmadd_ps(widen16(w3 + j), x0, a3);
            b0 = _mm512_fmadd_ps(widen16(w0 + j + 16), x1, b0);
            b1 = _mm512_fmadd_ps(widen16(w1 + j + 16), x1, b1);
            b2 = _mm512_fmadd_ps(widen16(w2 + j + 16), x1, b2);
            b3 = _mm512_fmadd_ps(widen16(w3 + j + 16), x1, b3);
            a0 = _mm512_fmadd_ps(widen16(w0 + j + 32), x2, a0);
            a1 = _mm512_fmadd_ps(widen16(w1 + j + 32), x2, a1);
            a2 = _mm512_fmadd_ps(widen16(w2 + j + 32), x2, a2);
            a3 = _mm512_fmadd_ps(widen16(w3 + j + 32), x2, a3);
            b0 = _mm512_fmadd_ps(widen16(w0 + j + 48), x3, b0);
            b1 = _mm512_fmadd_ps(widen16(w1 + j + 48), x3, b1);
            b2 = _mm512_fmadd_ps(widen16(w2 + j + 48), x3, b2);
            b3 = _mm512_fmadd_ps(widen16(w3 + j + 48), x3, b3);
        }
        out[r + 0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0)) * s[r + 0];
        out[r + 1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1)) * s[r + 1];
        out[r + 2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2)) * s[r + 2];
        out[r + 3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3)) * s[r + 3];
    }
    for (; r < r1; ++r) {
        const int8_t* w = q + r * d;
        __m512 a = _mm512_setzero_ps(), b = _mm512_setzero_ps();
        for (int64_t j = 0; j < d; j += 32) {
            a = _mm512_fmadd_ps(widen16(w + j), _mm512_loadu_ps(h + j), a);
            b = _mm512_fmadd_ps(widen16(w + j + 16), _mm512_loadu_ps(h + j + 16), b);
        }
        out[r] = _mm512_reduce_add_ps(_mm512_add_ps(a, b)) * s[r];
    }
}

// Batched scout (verify of M drafted tokens): out[m * ostride + r] for queries m < mq and rows r in [r0, r1), each
// bit-identical to rows_avx512 with h = H + m * d: per (row, query) the same two accumulators (a: 16-chunks at
// j % 32 == 0, b: at j % 32 == 16) fed in the same j order, then the same reduce and scale. The weights stream from
// RAM once for all queries: blocks of 8 rows, D in tiles of 256 so the queries' hidden tiles stay in L1, each row's
// widened chunks reused by up to 4 queries at a time; the accumulators are parked in an L1 buffer between tiles
// (exact stores / reloads), so the per-accumulator FMA sequence is unchanged.
constexpr int BATCH_RB = 8, BATCH_TD = 256, BATCH_MAXQ = 8;

template <int R, int G>
inline void batch_tile(const int8_t* const* w, const float* const* x, __m512* acc, int64_t j0, int64_t j1) {
    // acc layout: [row][query][a, b] for this (row group, query group), contiguous R * G * 2
    __m512 a[R][G], b[R][G];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int g = 0; g < G; ++g) { a[r][g] = acc[(r * G + g) * 2]; b[r][g] = acc[(r * G + g) * 2 + 1]; }
    for (int64_t j = j0; j < j1; j += 32) {
        __m512 wa[R], wb[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { wa[r] = widen16(w[r] + j); wb[r] = widen16(w[r] + j + 16); }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const __m512 xa = _mm512_loadu_ps(x[g] + j), xb = _mm512_loadu_ps(x[g] + j + 16);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                a[r][g] = _mm512_fmadd_ps(wa[r], xa, a[r][g]);
                b[r][g] = _mm512_fmadd_ps(wb[r], xb, b[r][g]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int g = 0; g < G; ++g) { acc[(r * G + g) * 2] = a[r][g]; acc[(r * G + g) * 2 + 1] = b[r][g]; }
}

// The hot case (1 row x 4 queries) written out by hand: MSVC does not unroll the template's loops (its __m512 arrays
// would live on the stack), and without /arch:AVX512 it allocates only zmm0-15: 8 accumulators + 2 widened weight
// chunks + 2 hidden chunks = 12 registers, no spills. Same per-accumulator FMA sequence as batch_tile<1, 4>.
inline void batch_tile_1x4(const int8_t* w0, const float* const* x, __m512* acc, int64_t j0, int64_t j1) {
    __m512 a0 = acc[0], b0 = acc[1], a1 = acc[2], b1 = acc[3], a2 = acc[4], b2 = acc[5], a3 = acc[6], b3 = acc[7];
    const float* x0 = x[0];
    const float* x1 = x[1];
    const float* x2 = x[2];
    const float* x3 = x[3];
    for (int64_t j = j0; j < j1; j += 32) {
        const __m512 wa = widen16(w0 + j), wb = widen16(w0 + j + 16);
        a0 = _mm512_fmadd_ps(wa, _mm512_loadu_ps(x0 + j), a0);
        b0 = _mm512_fmadd_ps(wb, _mm512_loadu_ps(x0 + j + 16), b0);
        a1 = _mm512_fmadd_ps(wa, _mm512_loadu_ps(x1 + j), a1);
        b1 = _mm512_fmadd_ps(wb, _mm512_loadu_ps(x1 + j + 16), b1);
        a2 = _mm512_fmadd_ps(wa, _mm512_loadu_ps(x2 + j), a2);
        b2 = _mm512_fmadd_ps(wb, _mm512_loadu_ps(x2 + j + 16), b2);
        a3 = _mm512_fmadd_ps(wa, _mm512_loadu_ps(x3 + j), a3);
        b3 = _mm512_fmadd_ps(wb, _mm512_loadu_ps(x3 + j + 16), b3);
    }
    acc[0] = a0; acc[1] = b0; acc[2] = a1; acc[3] = b1; acc[4] = a2; acc[5] = b2; acc[6] = a3; acc[7] = b3;
}

template <int R>
inline void batch_group(int g, const int8_t* const* w, const float* const* x, __m512* acc, int64_t j0, int64_t j1) {
    switch (g) {
        case 1: batch_tile<R, 1>(w, x, acc, j0, j1); break;
        case 2: batch_tile<R, 2>(w, x, acc, j0, j1); break;
        case 3: batch_tile<R, 3>(w, x, acc, j0, j1); break;
        default: batch_tile<R, 4>(w, x, acc, j0, j1); break;
    }
}

void rows_avx512_batch(const int8_t* q, const float* s, const float* H, int mq, float* out, int64_t ostride,
                       int64_t r0, int64_t r1, int64_t d) {
    alignas(64) __m512 acc[BATCH_RB * BATCH_MAXQ * 2];
    const float* xq[BATCH_MAXQ];
    for (int m = 0; m < mq; ++m) xq[m] = H + m * d;
    for (int64_t rb = r0; rb < r1; rb += BATCH_RB) {
        const int nr = static_cast<int>(std::min<int64_t>(BATCH_RB, r1 - rb));
        for (int i = 0; i < nr * mq * 2; ++i) acc[i] = _mm512_setzero_ps();
        for (int64_t j0 = 0; j0 < d; j0 += BATCH_TD) {
            const int64_t j1 = std::min<int64_t>(j0 + BATCH_TD, d);
            for (int p = 0; p < nr; ++p) {
                const int8_t* w = q + (rb + p) * d;
                for (int m0 = 0; m0 < mq; m0 += 4) {
                    const int G = std::min(4, mq - m0);
                    __m512* ab = acc + (static_cast<int64_t>(p) * mq + m0) * 2;   // row p, queries m0..m0+G-1
                    if (G == 4) batch_tile_1x4(w, xq + m0, ab, j0, j1);
                    else batch_group<1>(G, &w, xq + m0, ab, j0, j1);
                }
            }
        }
        for (int p = 0; p < nr; ++p) {
            const int64_t row = rb + p;
            const __m512* ab = acc + static_cast<int64_t>(p) * mq * 2;
            for (int m = 0; m < mq; ++m)
                out[m * ostride + row] = _mm512_reduce_add_ps(_mm512_add_ps(ab[m * 2], ab[m * 2 + 1])) * s[row];
        }
    }
}

inline __m256 widen8(const int8_t* p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
}

inline float hsum256(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

void rows_avx2(const int8_t* q, const float* s, const float* h, float* out, int64_t r0, int64_t r1, int64_t d,
               int pf) {
    int64_t r = r0;
    const int64_t blk = 4 * d;
    for (; r + 4 <= r1; r += 4) {
        const int8_t* w0 = q + r * d;
        const int8_t* w1 = w0 + d;
        const int8_t* w2 = w1 + d;
        const int8_t* w3 = w2 + d;
        const int8_t* nb = (pf > 0 && r + 4 * (pf + 1) <= r1) ? w0 + pf * blk : nullptr;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int64_t j = 0; j < d; j += 16) {
            if (nb) _mm_prefetch(reinterpret_cast<const char*>(nb + 4 * j), _MM_HINT_T0);
            const __m256 x = _mm256_loadu_ps(h + j);
            const __m256 y = _mm256_loadu_ps(h + j + 8);
            a0 = _mm256_fmadd_ps(widen8(w0 + j), x, a0);
            a1 = _mm256_fmadd_ps(widen8(w1 + j), x, a1);
            a2 = _mm256_fmadd_ps(widen8(w2 + j), x, a2);
            a3 = _mm256_fmadd_ps(widen8(w3 + j), x, a3);
            b0 = _mm256_fmadd_ps(widen8(w0 + j + 8), y, b0);
            b1 = _mm256_fmadd_ps(widen8(w1 + j + 8), y, b1);
            b2 = _mm256_fmadd_ps(widen8(w2 + j + 8), y, b2);
            b3 = _mm256_fmadd_ps(widen8(w3 + j + 8), y, b3);
        }
        out[r + 0] = hsum256(_mm256_add_ps(a0, b0)) * s[r + 0];
        out[r + 1] = hsum256(_mm256_add_ps(a1, b1)) * s[r + 1];
        out[r + 2] = hsum256(_mm256_add_ps(a2, b2)) * s[r + 2];
        out[r + 3] = hsum256(_mm256_add_ps(a3, b3)) * s[r + 3];
    }
    for (; r < r1; ++r) {
        const int8_t* w = q + r * d;
        __m256 a = _mm256_setzero_ps(), b = _mm256_setzero_ps();
        for (int64_t j = 0; j < d; j += 16) {
            a = _mm256_fmadd_ps(widen8(w + j), _mm256_loadu_ps(h + j), a);
            b = _mm256_fmadd_ps(widen8(w + j + 8), _mm256_loadu_ps(h + j + 8), b);
        }
        out[r] = hsum256(_mm256_add_ps(a, b)) * s[r];
    }
}

}  // namespace

// sum_i exp((p[i] - m) * it) accumulated in fp64 (it = 1 / T; it == 1 multiplies by 1.0, exact, so T = 1 gives the
// same terms as a plain exp(p[i] - m)). Every element goes through the same vector exp (masked tail lanes read -inf
// -> exp = 0), so two calls over overlapping values give identical per-element terms and their difference cancels.
double expsum(const float* p, int64_t n, float m, int isa, float it = 1.f) {
    double acc = 0.0;
    if (isa == AVX512) {
        const __m512 mv = _mm512_set1_ps(m), tv = _mm512_set1_ps(it);
        const __m512 ninf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        for (int64_t i = 0; i < n; i += 16) {
            const int64_t left = n - i;
            const __mmask16 mk = left >= 16 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << left) - 1);
            const __m512 e = _mm512_exp_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_mask_loadu_ps(ninf, mk, p + i), mv), tv));
            a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
            a1 = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm256_castsi256_ps(
                     _mm512_extracti64x4_epi64(_mm512_castps_si512(e), 1))));
        }
        acc = _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
    } else if (isa == AVX2) {
        const __m256 mv = _mm256_set1_ps(m), tv = _mm256_set1_ps(it);
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        int64_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 e = _mm256_exp_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p + i), mv), tv));
            a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
            a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
        }
        if (i < n) {                                     // pad the last partial vector with -inf
            alignas(32) float buf[8];
            for (int j = 0; j < 8; ++j) buf[j] = i + j < n ? p[i + j] : -std::numeric_limits<float>::infinity();
            const __m256 e = _mm256_exp_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(buf), mv), tv));
            a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
            a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
        }
        alignas(32) double t[4];
        _mm256_store_pd(t, _mm256_add_pd(a0, a1));
        acc = t[0] + t[1] + t[2] + t[3];
    } else {
        for (int64_t i = 0; i < n; ++i) acc += static_cast<double>(std::exp((p[i] - m) * it));
    }
    return acc;
}

// out16[perm[r]] = fp16(src[r]) for r in [0, n) (src / perm already offset to the range start)
void to_half_scatter(const float* src, const int32_t* perm, at::Half* dst, int64_t n, bool f16c) {
    int64_t i = 0;
    if (f16c) {
        alignas(16) uint16_t buf[8];
        for (; i + 8 <= n; i += 8) {
            _mm_store_si128(reinterpret_cast<__m128i*>(buf), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
            for (int j = 0; j < 8; ++j) dst[perm[i + j]] = c10::Half(buf[j], c10::Half::from_bits());
        }
    }
    for (; i < n; ++i) dst[perm[i]] = static_cast<at::Half>(src[i]);
}

// Row r's GEMV for r in [r0, r1) with the chosen ISA.
void gemv_rows(int use, const int8_t* qp, const float* sp, const float* hp, float* op, int64_t r0, int64_t r1, int64_t d,
               int pf) {
    if (r0 >= r1) return;
    if (use == AVX512) rows_avx512(qp, sp, hp, op, r0, r1, d, pf);
    else if (use == AVX2) rows_avx2(qp, sp, hp, op, r0, r1, d, pf);
    else rows_scalar(qp, sp, hp, op, r0, r1, d);
}

// contiguous share [r0, r1) of rows [lo, hi) for thread t of n, aligned to 4-row blocks relative to lo
inline void share(int64_t lo, int64_t hi, int t, int n, int64_t& r0, int64_t& r1) {
    const int64_t blocks = (hi - lo + 3) / 4;
    const int64_t b0 = blocks * t / n, b1 = blocks * (t + 1) / n;
    r0 = lo + b0 * 4;
    r1 = lo + b1 * 4 < hi ? lo + b1 * 4 : hi;
}

constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

// Per-thread part of a top-k selection over sel[r], r in [r0, r1): the thread's top min(k, n) rows go to cand[t*k..],
// and the largest sel[] of its remaining rows to rej[t] (nth_element while those values are still in its cache).
void local_topk(const float* sel, int64_t r0, int64_t r1, int64_t k, int t, std::vector<int32_t>& cand,
                std::vector<int64_t>& ncand, std::vector<float>& rej) {
    const auto desc = [sel](int32_t a, int32_t b) { return sel[a] > sel[b]; };
    std::vector<int32_t> loc(static_cast<size_t>(r1 - r0));
    std::iota(loc.begin(), loc.end(), static_cast<int32_t>(r0));
    const int64_t m = std::min<int64_t>(k, r1 - r0);
    if (m < r1 - r0) std::nth_element(loc.begin(), loc.begin() + m, loc.end(), desc);
    std::copy(loc.begin(), loc.begin() + m, cand.begin() + static_cast<size_t>(t) * k);
    ncand[t] = m;
    float rj = NEG_INF;
    for (size_t i = static_cast<size_t>(m); i < loc.size(); ++i) rj = sel[loc[i]] > rj ? sel[loc[i]] : rj;
    rej[t] = rj;
}

// Merge of the per-thread candidates: the k rows with the largest sel[] go to ip (unordered); returns the largest
// sel[] over every row NOT selected (the (k+1)-th largest value; -inf if all rows are selected).
float merge_topk(const float* sel, int64_t k, int nt, const std::vector<int32_t>& cand, const std::vector<int64_t>& ncand,
                 const std::vector<float>& rej, int64_t* ip) {
    std::vector<int32_t> all;
    all.reserve(cand.size());
    for (int t = 0; t < nt; ++t)
        all.insert(all.end(), cand.begin() + static_cast<size_t>(t) * k, cand.begin() + static_cast<size_t>(t) * k + ncand[t]);
    TORCH_CHECK(static_cast<int64_t>(all.size()) >= k, "not enough candidates");
    const auto desc = [sel](int32_t a, int32_t b) { return sel[a] > sel[b]; };
    if (static_cast<int64_t>(all.size()) > k) std::nth_element(all.begin(), all.begin() + k, all.end(), desc);
    float ub = NEG_INF;
    for (int t = 0; t < nt; ++t) ub = rej[t] > ub ? rej[t] : ub;
    for (size_t i = static_cast<size_t>(k); i < all.size(); ++i) ub = sel[all[i]] > ub ? sel[all[i]] : ub;
    for (int64_t i = 0; i < k; ++i) ip[i] = all[i];
    return ub;
}


// fp32 -> fp16, round to nearest even (as torch's .to(torch.float16)); F16C on AVX2/AVX-512 CPUs.
void to_half(const float* src, at::Half* dst, int64_t n, bool f16c) {
    int64_t i = 0;
    if (f16c)
        for (; i + 8 <= n; i += 8)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                             _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; ++i) dst[i] = static_cast<at::Half>(src[i]);
}

// q int8 [V, D] contiguous, scale fp32 [V], h fp32 [D], out fp32 [V] (written in place). Rows are "scout rows": the
// caller may store them in any order (TwoStageCPUHead: token-frequency order) and passes perm [V] (scout row -> token
// id) so that out16 comes back in token order.
// k > 0: also selects the k rows with the largest selection value into idx (int64 [k], unordered scout rows): every
// thread picks the top k of its own row range (nth_element while those values are still in its cache), then one
// thread picks the top k of the n*k candidates. Ties at the k-th value may be resolved either way.
//   selection value = out[r], or, with beta (fp32 [V]), the certified upper bound key[r] = out[r] + beta[r] * hn
//   (written to key, fp32 [V]); hn = ||h||_2 (see cpu_lm_head_ops.py for the bound).
// out16 (fp16 [V], optional): out[] rounded to fp16, at out16[perm[r]] (or out16[r] without perm).
// row_start > 0: rows [0, row_start) of out were already computed (int8_rows, the split hook); only the rest is
// multiplied, everything else (max, keys, fp16, selection, sums) covers all rows.
// Returns {M, S, Tail, UB}: M = max(out), S = sum_r exp((out[r] - M) * inv_t) in fp64 (the scout's softmax
// normalizer at T = 1 / inv_t), Tail = the part of S from rows not in idx (0 when k == 0), UB = the largest
// selection value over the rows NOT in idx (k == 0: over all rows; -inf if every row is selected).
// Everything runs inside one OpenMP region on this extension's threads, so no torch (Intel OpenMP) parallel op
// runs between two calls.
// isa: -1 = best available; threads: <= 0 = OpenMP default; pf: software-prefetch distance in 4-row blocks.
std::vector<double> int8_gemv(torch::Tensor q, torch::Tensor scale, torch::Tensor h, torch::Tensor out, int64_t k,
                              torch::Tensor idx, c10::optional<torch::Tensor> out16, int64_t isa, int64_t threads,
                              int64_t pf, c10::optional<torch::Tensor> beta, double hn, c10::optional<torch::Tensor> key,
                              c10::optional<torch::Tensor> perm, double inv_t, int64_t row_start) {
    TORCH_CHECK(q.device().is_cpu() && q.dtype() == torch::kInt8 && q.dim() == 2 && q.is_contiguous(), "q: int8 [V, D] CPU");
    const int64_t v = q.size(0), d = q.size(1);
    TORCH_CHECK(d % 64 == 0, "hidden size must be a multiple of 64");
    TORCH_CHECK(scale.dtype() == torch::kFloat32 && scale.is_contiguous() && scale.numel() == v, "scale: fp32 [V]");
    TORCH_CHECK(h.dtype() == torch::kFloat32 && h.is_contiguous() && h.numel() == d, "h: fp32 [D]");
    TORCH_CHECK(out.dtype() == torch::kFloat32 && out.is_contiguous() && out.numel() == v, "out: fp32 [V]");
    TORCH_CHECK(k >= 0 && k <= v, "k out of range");
    TORCH_CHECK(row_start >= 0 && row_start <= v, "row_start out of range");
    if (k > 0)
        TORCH_CHECK(idx.dtype() == torch::kInt64 && idx.is_contiguous() && idx.numel() == k, "idx: int64 [k]");
    at::Half* hp16 = nullptr;
    if (out16.has_value() && out16->defined()) {
        TORCH_CHECK(out16->dtype() == torch::kFloat16 && out16->is_contiguous() && out16->numel() == v, "out16: fp16 [V]");
        hp16 = out16->data_ptr<at::Half>();
    }
    const float* bp = nullptr;
    float* kp = nullptr;
    if (beta.has_value() && beta->defined()) {
        TORCH_CHECK(beta->dtype() == torch::kFloat32 && beta->is_contiguous() && beta->numel() == v, "beta: fp32 [V]");
        TORCH_CHECK(key.has_value() && key->defined() && key->dtype() == torch::kFloat32 && key->is_contiguous() &&
                    key->numel() == v, "key: fp32 [V] (required with beta)");
        bp = beta->data_ptr<float>();
        kp = key->data_ptr<float>();
    }
    const int32_t* pp = nullptr;
    if (perm.has_value() && perm->defined()) {
        TORCH_CHECK(perm->dtype() == torch::kInt32 && perm->is_contiguous() && perm->numel() == v, "perm: int32 [V]");
        pp = perm->data_ptr<int32_t>();
    }
    const Isa best = best_isa();
    const Isa use = isa < 0 ? best : static_cast<Isa>(isa);
    TORCH_CHECK(use <= best, "requested ISA ", isa_name(use), " is not supported here (best: ", isa_name(best), ")");
    const bool f16c = best >= AVX2;
    const int8_t* qp = q.data_ptr<int8_t>();
    const float* sp = scale.data_ptr<float>();
    const float* hp = h.data_ptr<float>();
    float* op = out.data_ptr<float>();
    const float* sel = bp ? kp : op;
    const float hnf = static_cast<float>(hn), itf = static_cast<float>(inv_t);
    const int nt = threads > 0 ? static_cast<int>(threads) : omp_get_max_threads();
    std::vector<int32_t> cand(k > 0 ? static_cast<size_t>(nt) * k : 0);
    std::vector<int64_t> ncand(nt, 0);
    std::vector<float> tmax(nt, NEG_INF), rej(nt, NEG_INF);
    std::vector<double> tsum(nt, 0.0);
#pragma omp parallel num_threads(nt)
    {
        const int t = omp_get_thread_num(), n = omp_get_num_threads();
        int64_t g0, g1, r0, r1;
        share(row_start, v, t, n, g0, g1);              // rows this thread multiplies
        gemv_rows(use, qp, sp, hp, op, g0, g1, d, static_cast<int>(pf));
        share(0, v, t, n, r0, r1);                      // rows it post-processes (== g0, g1 when row_start == 0)
        if (row_start > 0) {
#pragma omp barrier
        }
        if (r0 < r1) {
            float lm = NEG_INF;
            for (int64_t r = r0; r < r1; ++r) lm = op[r] > lm ? op[r] : lm;
            tmax[t] = lm;
            if (bp)
                for (int64_t r = r0; r < r1; ++r) kp[r] = op[r] + bp[r] * hnf;
            if (hp16) {
                if (pp) to_half_scatter(op + r0, pp + r0, hp16, r1 - r0, f16c);
                else to_half(op + r0, hp16 + r0, r1 - r0, f16c);
            }
            if (k > 0) {
                local_topk(sel, r0, r1, k, t, cand, ncand, rej);
            } else {
                float lk = NEG_INF;
                for (int64_t r = r0; r < r1; ++r) lk = sel[r] > lk ? sel[r] : lk;
                rej[t] = lk;
            }
        }
#pragma omp barrier
        float gm = NEG_INF;
        for (int i = 0; i < nt; ++i) gm = tmax[i] > gm ? tmax[i] : gm;
        tsum[t] = r0 < r1 ? expsum(op + r0, r1 - r0, gm, use, itf) : 0.0;
    }
    float gm = NEG_INF;
    double total = 0.0;
    for (int i = 0; i < nt; ++i) {
        gm = tmax[i] > gm ? tmax[i] : gm;
        total += tsum[i];
    }
    if (k > 0) {
        int64_t* ip = idx.data_ptr<int64_t>();
        const float ub = merge_topk(sel, k, nt, cand, ncand, rej, ip);
        std::vector<float> chosen(static_cast<size_t>(k));
        for (int64_t i = 0; i < k; ++i) chosen[i] = op[ip[i]];
        const double s_sel = expsum(chosen.data(), k, gm, use, itf);
        return {static_cast<double>(gm), total, total - s_sel > 0.0 ? total - s_sel : 0.0, static_cast<double>(ub)};
    }
    float ub = NEG_INF;
    for (int i = 0; i < nt; ++i) ub = rej[i] > ub ? rej[i] : ub;
    return {static_cast<double>(gm), total, 0.0, static_cast<double>(ub)};
}

// Batched int8_gemv for mq <= 8 hidden rows (the verify of drafted tokens): H fp32 [mq, D], out / key fp32 [mq, V],
// idx int64 [mq, k], out16 fp16 [mq, V] (optional), hn fp64 per row. Every per-row result (out, key, out16, idx in
// the same order, and the 4 returned values) is bit-identical to int8_gemv(row_start = 0) on that row with the same
// thread count: the GEMV values are per (row, query) identical (rows_avx512_batch), and each query's post-processing
// runs the same code on the same thread shares. Returns 4 * mq doubles {M, S, Tail, UB} per query.
// sums = false skips the softmax sums (S = Tail = 0; only the mass-guard sampler reads them).
std::vector<double> int8_gemv_batch(torch::Tensor q, torch::Tensor scale, torch::Tensor H, torch::Tensor out, int64_t k,
                                    torch::Tensor idx, c10::optional<torch::Tensor> out16, int64_t isa, int64_t threads,
                                    c10::optional<torch::Tensor> beta, std::vector<double> hn,
                                    c10::optional<torch::Tensor> key, c10::optional<torch::Tensor> perm, double inv_t,
                                    bool sums) {
    TORCH_CHECK(q.device().is_cpu() && q.dtype() == torch::kInt8 && q.dim() == 2 && q.is_contiguous(), "q: int8 [V, D] CPU");
    const int64_t v = q.size(0), d = q.size(1);
    TORCH_CHECK(d % 64 == 0, "hidden size must be a multiple of 64");
    TORCH_CHECK(H.dtype() == torch::kFloat32 && H.is_contiguous() && H.dim() == 2 && H.size(1) == d, "H: fp32 [mq, D]");
    const int mq = static_cast<int>(H.size(0));
    TORCH_CHECK(mq >= 1 && mq <= BATCH_MAXQ, "1 <= mq <= 8");
    TORCH_CHECK(scale.dtype() == torch::kFloat32 && scale.is_contiguous() && scale.numel() == v, "scale: fp32 [V]");
    TORCH_CHECK(out.dtype() == torch::kFloat32 && out.is_contiguous() && out.numel() >= mq * v, "out: fp32 [mq, V]");
    TORCH_CHECK(k >= 0 && k <= v, "k out of range");
    if (k > 0)
        TORCH_CHECK(idx.dtype() == torch::kInt64 && idx.is_contiguous() && idx.numel() >= mq * k, "idx: int64 [mq, k]");
    at::Half* hp16 = nullptr;
    if (out16.has_value() && out16->defined()) {
        TORCH_CHECK(out16->dtype() == torch::kFloat16 && out16->is_contiguous() && out16->numel() >= mq * v,
                    "out16: fp16 [mq, V]");
        hp16 = out16->data_ptr<at::Half>();
    }
    const float* bp = nullptr;
    float* kp = nullptr;
    if (beta.has_value() && beta->defined()) {
        TORCH_CHECK(beta->dtype() == torch::kFloat32 && beta->is_contiguous() && beta->numel() == v, "beta: fp32 [V]");
        TORCH_CHECK(key.has_value() && key->defined() && key->dtype() == torch::kFloat32 && key->is_contiguous() &&
                    key->numel() >= mq * v, "key: fp32 [mq, V] (required with beta)");
        TORCH_CHECK(static_cast<int>(hn.size()) >= mq, "hn: one norm per row");
        bp = beta->data_ptr<float>();
        kp = key->data_ptr<float>();
    }
    const int32_t* pp = nullptr;
    if (perm.has_value() && perm->defined()) {
        TORCH_CHECK(perm->dtype() == torch::kInt32 && perm->is_contiguous() && perm->numel() == v, "perm: int32 [V]");
        pp = perm->data_ptr<int32_t>();
    }
    const Isa best = best_isa();
    const Isa use = isa < 0 ? best : static_cast<Isa>(isa);
    TORCH_CHECK(use <= best, "requested ISA ", isa_name(use), " is not supported here (best: ", isa_name(best), ")");
    const bool f16c = best >= AVX2;
    const int8_t* qp = q.data_ptr<int8_t>();
    const float* sp = scale.data_ptr<float>();
    const float* Hp = H.data_ptr<float>();
    float* op = out.data_ptr<float>();
    const float itf = static_cast<float>(inv_t);
    const int nt = threads > 0 ? static_cast<int>(threads) : omp_get_max_threads();
    std::vector<std::vector<int32_t>> cand(mq, std::vector<int32_t>(k > 0 ? static_cast<size_t>(nt) * k : 0));
    std::vector<std::vector<int64_t>> ncand(mq, std::vector<int64_t>(nt, 0));
    std::vector<std::vector<float>> rej(mq, std::vector<float>(nt, NEG_INF));
    std::vector<float> tmax(static_cast<size_t>(mq) * nt, NEG_INF);
    std::vector<double> tsum(static_cast<size_t>(mq) * nt, 0.0);
#pragma omp parallel num_threads(nt)
    {
        const int t = omp_get_thread_num(), n = omp_get_num_threads();
        int64_t r0, r1;
        share(0, v, t, n, r0, r1);
        if (r0 < r1) {
            if (use == AVX512) rows_avx512_batch(qp, sp, Hp, mq, op, v, r0, r1, d);
            else
                for (int m = 0; m < mq; ++m) gemv_rows(use, qp, sp, Hp + m * d, op + m * v, r0, r1, d, 0);
            for (int m = 0; m < mq; ++m) {
                const float* om = op + m * v;
                float* km = kp ? kp + m * v : nullptr;
                const float* sel = km ? km : om;
                float lm = NEG_INF;
                for (int64_t r = r0; r < r1; ++r) lm = om[r] > lm ? om[r] : lm;
                tmax[m * nt + t] = lm;
                if (bp) {
                    const float hnf = static_cast<float>(hn[m]);
                    for (int64_t r = r0; r < r1; ++r) km[r] = om[r] + bp[r] * hnf;
                }
                if (hp16) {
                    if (pp) to_half_scatter(om + r0, pp + r0, hp16 + m * v, r1 - r0, f16c);
                    else to_half(om + r0, hp16 + m * v + r0, r1 - r0, f16c);
                }
                if (k > 0) {
                    local_topk(sel, r0, r1, k, t, cand[m], ncand[m], rej[m]);
                } else {
                    float lk = NEG_INF;
                    for (int64_t r = r0; r < r1; ++r) lk = sel[r] > lk ? sel[r] : lk;
                    rej[m][t] = lk;
                }
            }
        }
#pragma omp barrier
        for (int m = 0; m < mq && sums; ++m) {
            float gm = NEG_INF;
            for (int i = 0; i < nt; ++i) gm = tmax[m * nt + i] > gm ? tmax[m * nt + i] : gm;
            tsum[m * nt + t] = r0 < r1 ? expsum(op + m * v + r0, r1 - r0, gm, use, itf) : 0.0;
        }
    }
    std::vector<double> res;
    res.reserve(static_cast<size_t>(mq) * 4);
    for (int m = 0; m < mq; ++m) {
        const float* om = op + m * v;
        const float* sel = kp ? kp + m * v : om;
        float gm = NEG_INF;
        double total = 0.0;
        for (int i = 0; i < nt; ++i) {
            gm = tmax[m * nt + i] > gm ? tmax[m * nt + i] : gm;
            total += tsum[m * nt + i];
        }
        if (k > 0) {
            int64_t* ip = idx.data_ptr<int64_t>() + m * k;
            const float ub = merge_topk(sel, k, nt, cand[m], ncand[m], rej[m], ip);
            std::vector<float> chosen(static_cast<size_t>(k));
            for (int64_t i = 0; i < k; ++i) chosen[i] = om[ip[i]];
            const double s_sel = sums ? expsum(chosen.data(), k, gm, use, itf) : 0.0;
            res.insert(res.end(), {static_cast<double>(gm), total, total - s_sel > 0.0 ? total - s_sel : 0.0,
                                   static_cast<double>(ub)});
        } else {
            float ub = NEG_INF;
            for (int i = 0; i < nt; ++i) ub = rej[m][i] > ub ? rej[m][i] : ub;
            res.insert(res.end(), {static_cast<double>(gm), total, 0.0, static_cast<double>(ub)});
        }
    }
    return res;
}

// Split hook, first half: out[r] for scout rows r in [r0, r1) only (same arithmetic as int8_gemv). Returns
// {argmax row, its value} over that range (lowest row on ties). int8_gemv(..., row_start = r1) finishes the rest.
std::vector<double> int8_rows(torch::Tensor q, torch::Tensor scale, torch::Tensor h, torch::Tensor out, int64_t r0,
                              int64_t r1, int64_t isa, int64_t threads) {
    TORCH_CHECK(q.dtype() == torch::kInt8 && q.dim() == 2 && q.is_contiguous(), "q: int8 [V, D]");
    const int64_t v = q.size(0), d = q.size(1);
    TORCH_CHECK(d % 64 == 0 && out.numel() == v && out.dtype() == torch::kFloat32 && h.numel() == d &&
                h.dtype() == torch::kFloat32 && scale.numel() == v, "shapes / dtypes");
    TORCH_CHECK(0 <= r0 && r0 < r1 && r1 <= v, "row range");
    const Isa best = best_isa();
    const Isa use = isa < 0 ? best : static_cast<Isa>(isa);
    TORCH_CHECK(use <= best, "ISA not supported here");
    const int8_t* qp = q.data_ptr<int8_t>();
    const float* sp = scale.data_ptr<float>();
    const float* hp = h.data_ptr<float>();
    float* op = out.data_ptr<float>();
    const int nt = threads > 0 ? static_cast<int>(threads) : omp_get_max_threads();
    std::vector<float> bv(nt, NEG_INF);
    std::vector<int64_t> br(nt, -1);
#pragma omp parallel num_threads(nt)
    {
        const int t = omp_get_thread_num(), n = omp_get_num_threads();
        int64_t a, b;
        share(r0, r1, t, n, a, b);
        gemv_rows(use, qp, sp, hp, op, a, b, d, 0);
        for (int64_t r = a; r < b; ++r)
            if (op[r] > bv[t]) { bv[t] = op[r]; br[t] = r; }
    }
    float best_v = NEG_INF;
    int64_t best_r = -1;
    for (int i = 0; i < nt; ++i)                         // shares are in row order: strict > keeps the lowest row
        if (br[i] >= 0 && bv[i] > best_v) { best_v = bv[i]; best_r = br[i]; }
    return {static_cast<double>(best_r), static_cast<double>(best_v)};
}

// Escalation: the k rows with the largest vals[] (fp32 [V]) into idx (int64 [k], unordered); returns the largest
// vals[] over the rows not selected (the (k+1)-th largest; -inf if k == V).
double select_topk(torch::Tensor vals, int64_t k, torch::Tensor idx, int64_t threads) {
    TORCH_CHECK(vals.dtype() == torch::kFloat32 && vals.is_contiguous(), "vals: fp32 [V]");
    const int64_t v = vals.numel();
    TORCH_CHECK(k > 0 && k <= v && idx.dtype() == torch::kInt64 && idx.is_contiguous() && idx.numel() == k, "idx: int64 [k]");
    const float* sel = vals.data_ptr<float>();
    const int nt = threads > 0 ? static_cast<int>(threads) : omp_get_max_threads();
    std::vector<int32_t> cand(static_cast<size_t>(nt) * k);
    std::vector<int64_t> ncand(nt, 0);
    std::vector<float> rej(nt, NEG_INF);
#pragma omp parallel num_threads(nt)
    {
        const int t = omp_get_thread_num(), n = omp_get_num_threads();
        int64_t r0, r1;
        share(0, v, t, n, r0, r1);
        if (r0 < r1) local_topk(sel, r0, r1, k, t, cand, ncand, rej);
    }
    return static_cast<double>(merge_topk(sel, k, nt, cand, ncand, rej, idx.data_ptr<int64_t>()));
}

// sum exp((vals[i] - m) * inv_t) in fp64 with the same per-element vector exp as int8_gemv's sums
double expsum_t(torch::Tensor vals, double m, double inv_t) {
    TORCH_CHECK(vals.dtype() == torch::kFloat32 && vals.is_contiguous(), "vals: fp32");
    return expsum(vals.data_ptr<float>(), vals.numel(), static_cast<float>(m), best_isa(), static_cast<float>(inv_t));
}

py::dict cpu_features() {
    const CpuFeatures& f = features();
    py::dict d;
    d["avx2"] = f.avx2;
    d["fma"] = f.fma;
    d["avx512f"] = f.avx512f;
    d["avx512bw"] = f.avx512bw;
    d["avx512vl"] = f.avx512vl;
    d["avx512_vnni"] = f.avx512_vnni;
    d["avx_vnni"] = f.avx_vnni;
    d["os_avx"] = f.os_avx;
    d["os_avx512"] = f.os_avx512;
    d["isa"] = isa_name(best_isa());
    d["isa_id"] = static_cast<int>(best_isa());
    d["omp_max_threads"] = omp_get_max_threads();
    return d;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_gemv", &int8_gemv, "per-row INT8 x fp32 GEMV (fp32 accumulate) + optional top-k row selection "
          "(by value or certified upper bound), fp16 copy (optionally permuted) and softmax sums; returns "
          "[max, sum exp((out - max) / T), unselected part, largest unselected selection value]",
          py::arg("q"), py::arg("scale"), py::arg("h"), py::arg("out"), py::arg("k"), py::arg("idx"),
          py::arg("out16") = py::none(), py::arg("isa") = -1, py::arg("threads") = 0, py::arg("pf") = 0,
          py::arg("beta") = py::none(), py::arg("hn") = 0.0, py::arg("key") = py::none(), py::arg("perm") = py::none(),
          py::arg("inv_t") = 1.0, py::arg("row_start") = 0);
    m.def("int8_gemv_batch", &int8_gemv_batch, "int8_gemv for mq <= 8 hidden rows, weights streamed once; per row "
          "bit-identical to int8_gemv; returns 4 values per row", py::arg("q"), py::arg("scale"), py::arg("H"),
          py::arg("out"), py::arg("k"), py::arg("idx"), py::arg("out16") = py::none(), py::arg("isa") = -1,
          py::arg("threads") = 0, py::arg("beta") = py::none(), py::arg("hn") = std::vector<double>{},
          py::arg("key") = py::none(), py::arg("perm") = py::none(), py::arg("inv_t") = 1.0, py::arg("sums") = true);
    m.def("int8_rows", &int8_rows, "split hook: scout rows [r0, r1) only; returns [argmax row, value]",
          py::arg("q"), py::arg("scale"), py::arg("h"), py::arg("out"), py::arg("r0"), py::arg("r1"),
          py::arg("isa") = -1, py::arg("threads") = 0);
    m.def("select_topk", &select_topk, "top-k rows of vals into idx; returns the (k+1)-th largest value",
          py::arg("vals"), py::arg("k"), py::arg("idx"), py::arg("threads") = 0);
    m.def("expsum_t", &expsum_t, "sum exp((vals - m) * inv_t) in fp64", py::arg("vals"), py::arg("m"), py::arg("inv_t"));
    m.def("cpu_features", &cpu_features, "CPUID / XGETBV SIMD support and the ISA int8_gemv uses");
}
