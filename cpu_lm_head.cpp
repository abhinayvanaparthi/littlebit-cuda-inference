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

// sum_i exp(p[i] - m) accumulated in fp64. Every element goes through the same vector exp (masked tail lanes
// read -inf -> exp = 0), so two calls over overlapping values give identical per-element terms and their
// difference cancels exactly.
double expsum(const float* p, int64_t n, float m, int isa) {
    double acc = 0.0;
    if (isa == AVX512) {
        const __m512 mv = _mm512_set1_ps(m), ninf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        for (int64_t i = 0; i < n; i += 16) {
            const int64_t left = n - i;
            const __mmask16 mk = left >= 16 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << left) - 1);
            const __m512 e = _mm512_exp_ps(_mm512_sub_ps(_mm512_mask_loadu_ps(ninf, mk, p + i), mv));
            a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
            a1 = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm256_castsi256_ps(
                     _mm512_extracti64x4_epi64(_mm512_castps_si512(e), 1))));
        }
        acc = _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
    } else if (isa == AVX2) {
        const __m256 mv = _mm256_set1_ps(m);
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        int64_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 e = _mm256_exp_ps(_mm256_sub_ps(_mm256_loadu_ps(p + i), mv));
            a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
            a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
        }
        if (i < n) {                                     // pad the last partial vector with -inf
            alignas(32) float buf[8];
            for (int j = 0; j < 8; ++j) buf[j] = i + j < n ? p[i + j] : -std::numeric_limits<float>::infinity();
            const __m256 e = _mm256_exp_ps(_mm256_sub_ps(_mm256_load_ps(buf), mv));
            a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
            a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
        }
        alignas(32) double t[4];
        _mm256_store_pd(t, _mm256_add_pd(a0, a1));
        acc = t[0] + t[1] + t[2] + t[3];
    } else {
        for (int64_t i = 0; i < n; ++i) acc += static_cast<double>(std::exp(p[i] - m));
    }
    return acc;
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

// q int8 [V, D] contiguous, scale fp32 [V], h fp32 [D], out fp32 [V] (written in place).
// k > 0: also selects the k rows with the largest out[] into idx (int64 [k], unordered): every thread picks the
// top k of its own row range (nth_element while those values are still in its cache), then one thread picks
// the top k of the n*k candidates. Ties at the k-th value may be resolved either way.
// out16 (fp16 [V], optional): out[] rounded to fp16.
// Returns {M, S, T}: M = max(out), S = sum_r exp(out[r] - M) in fp64 (the scout's softmax normalizer at T = 1),
// T = the part of S from rows not in idx (0 when k == 0).
// Everything runs inside one OpenMP region on this extension's threads, so no torch (Intel OpenMP) parallel op
// runs between two calls.
// isa: -1 = best available; threads: <= 0 = OpenMP default; pf: software-prefetch distance in 4-row blocks.
std::vector<double> int8_gemv(torch::Tensor q, torch::Tensor scale, torch::Tensor h, torch::Tensor out, int64_t k,
                              torch::Tensor idx, c10::optional<torch::Tensor> out16, int64_t isa, int64_t threads,
                              int64_t pf) {
    TORCH_CHECK(q.device().is_cpu() && q.dtype() == torch::kInt8 && q.dim() == 2 && q.is_contiguous(), "q: int8 [V, D] CPU");
    const int64_t v = q.size(0), d = q.size(1);
    TORCH_CHECK(d % 64 == 0, "hidden size must be a multiple of 64");
    TORCH_CHECK(scale.dtype() == torch::kFloat32 && scale.is_contiguous() && scale.numel() == v, "scale: fp32 [V]");
    TORCH_CHECK(h.dtype() == torch::kFloat32 && h.is_contiguous() && h.numel() == d, "h: fp32 [D]");
    TORCH_CHECK(out.dtype() == torch::kFloat32 && out.is_contiguous() && out.numel() == v, "out: fp32 [V]");
    TORCH_CHECK(k >= 0 && k <= v, "k out of range");
    if (k > 0)
        TORCH_CHECK(idx.dtype() == torch::kInt64 && idx.is_contiguous() && idx.numel() == k, "idx: int64 [k]");
    at::Half* hp16 = nullptr;
    if (out16.has_value() && out16->defined()) {
        TORCH_CHECK(out16->dtype() == torch::kFloat16 && out16->is_contiguous() && out16->numel() == v, "out16: fp16 [V]");
        hp16 = out16->data_ptr<at::Half>();
    }
    const Isa best = best_isa();
    const Isa use = isa < 0 ? best : static_cast<Isa>(isa);
    TORCH_CHECK(use <= best, "requested ISA ", isa_name(use), " is not supported here (best: ", isa_name(best), ")");
    const bool f16c = best >= AVX2;
    const int8_t* qp = q.data_ptr<int8_t>();
    const float* sp = scale.data_ptr<float>();
    const float* hp = h.data_ptr<float>();
    float* op = out.data_ptr<float>();
    const int nt = threads > 0 ? static_cast<int>(threads) : omp_get_max_threads();
    std::vector<int32_t> cand(k > 0 ? static_cast<size_t>(nt) * k : 0);
    std::vector<int64_t> ncand(nt, 0);
    std::vector<float> tmax(nt, -std::numeric_limits<float>::infinity());
    std::vector<double> tsum(nt, 0.0);
    const auto desc = [op](int32_t a, int32_t b) { return op[a] > op[b]; };
#pragma omp parallel num_threads(nt)
    {
        const int t = omp_get_thread_num(), n = omp_get_num_threads();
        // contiguous row range per thread, aligned to 4-row blocks
        const int64_t blocks = (v + 3) / 4;
        const int64_t b0 = blocks * t / n, b1 = blocks * (t + 1) / n;
        const int64_t r0 = b0 * 4, r1 = b1 * 4 < v ? b1 * 4 : v;
        if (r0 < r1) {
            if (use == AVX512) rows_avx512(qp, sp, hp, op, r0, r1, d, static_cast<int>(pf));
            else if (use == AVX2) rows_avx2(qp, sp, hp, op, r0, r1, d, static_cast<int>(pf));
            else rows_scalar(qp, sp, hp, op, r0, r1, d);
            float lm = tmax[t];
            for (int64_t r = r0; r < r1; ++r) lm = op[r] > lm ? op[r] : lm;
            tmax[t] = lm;
            if (hp16) to_half(op + r0, hp16 + r0, r1 - r0, f16c);
            if (k > 0) {
                std::vector<int32_t> loc(static_cast<size_t>(r1 - r0));
                std::iota(loc.begin(), loc.end(), static_cast<int32_t>(r0));
                const int64_t m = std::min<int64_t>(k, r1 - r0);
                if (m < r1 - r0) std::nth_element(loc.begin(), loc.begin() + m, loc.end(), desc);
                std::copy(loc.begin(), loc.begin() + m, cand.begin() + static_cast<size_t>(t) * k);
                ncand[t] = m;
            }
        }
#pragma omp barrier
        float gm = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < nt; ++i) gm = tmax[i] > gm ? tmax[i] : gm;
        tsum[t] = r0 < r1 ? expsum(op + r0, r1 - r0, gm, use) : 0.0;
    }
    float gm = -std::numeric_limits<float>::infinity();
    double total = 0.0;
    for (int i = 0; i < nt; ++i) {
        gm = tmax[i] > gm ? tmax[i] : gm;
        total += tsum[i];
    }
    if (k > 0) {
        std::vector<int32_t> all;
        all.reserve(cand.size());
        for (int t = 0; t < nt; ++t)
            all.insert(all.end(), cand.begin() + static_cast<size_t>(t) * k, cand.begin() + static_cast<size_t>(t) * k + ncand[t]);
        TORCH_CHECK(static_cast<int64_t>(all.size()) >= k, "not enough candidates");
        if (static_cast<int64_t>(all.size()) > k) std::nth_element(all.begin(), all.begin() + k, all.end(), desc);
        int64_t* ip = idx.data_ptr<int64_t>();
        std::vector<float> sel(static_cast<size_t>(k));
        for (int64_t i = 0; i < k; ++i) {
            ip[i] = all[i];
            sel[i] = op[all[i]];
        }
        const double s_sel = expsum(sel.data(), k, gm, use);
        return {static_cast<double>(gm), total, total - s_sel > 0.0 ? total - s_sel : 0.0};
    }
    return {static_cast<double>(gm), total, 0.0};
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
    m.def("int8_gemv", &int8_gemv, "per-row INT8 x fp32 GEMV (fp32 accumulate) + optional top-k row selection, "
          "fp16 copy and softmax normalizer; returns [max, sum exp(out - max)]",
          py::arg("q"), py::arg("scale"), py::arg("h"), py::arg("out"), py::arg("k"), py::arg("idx"),
          py::arg("out16") = py::none(), py::arg("isa") = -1, py::arg("threads") = 0, py::arg("pf") = 0);
    m.def("cpu_features", &cpu_features, "CPUID / XGETBV SIMD support and the ISA int8_gemv uses");
}
