// vx_act.hpp - int8 activation quantization for the CPU expert kernels (AVX2; the scalar twin is in vx_kernels_scalar.hpp).
//
// Symmetric per block: d = amax / 127, q = round_nearest_even(x / d). Q8_64P additionally permutes each 64-value
// block into the Q2_0 kernel's unpack order and stores the block sum (the Q2_0 code offset of -1 is applied as
// sum(code * q) - sum(q)).
#pragma once
#include "vx_formats.hpp"

#include <immintrin.h>

#include <cstdlib>
#include <new>

namespace vx::cpu {

struct ActQ {
    ActKind kind = ActKind::Q8_256;
    int T = 0, n = 0, blk = 256;
    int8_t* q = nullptr;     // row t at q + t * n
    float* d = nullptr;      // row t at d + t * (n / blk)
    int32_t* bs = nullptr;   // Q8_64P: row t at bs + t * (n / 64) * 8; lane 0 of each 8 is the block sum, lanes 1-7 zero

    const int8_t* row(int t) const { return q + size_t(t) * n; }
    const float* scales(int t) const { return d + size_t(t) * (n / blk); }
    const int32_t* bsums(int t) const { return bs + size_t(t) * (n / 64) * 8; }
    // rows [t0, t0 + tc) as an ActQ of tc rows over the same storage (the row kernels take 1..4 rows per call)
    ActQ slice(int t0, int tc) const {
        ActQ v = *this;
        v.T = tc;
        v.q = q + size_t(t0) * n;
        v.d = d + size_t(t0) * (n / blk);
        if (bs) v.bs = bs + size_t(t0) * (n / 64) * 8;
        return v;
    }
};

// Fixed-capacity owner of an ActQ's storage (64-byte aligned).
struct ActBuf {
    ActQ a;
    int tmax = 0, nmax = 0;
    ActBuf(int tmax_, int nmax_) : tmax(tmax_), nmax(nmax_) {
#if defined(_MSC_VER)
        auto al = [](size_t n) { return _aligned_malloc((n + 127) / 64 * 64, 64); };
        auto fr = [](void* p) { _aligned_free(p); };
#else
        auto al = [](size_t n) { return std::aligned_alloc(64, (n + 127) / 64 * 64); };
        auto fr = [](void* p) { std::free(p); };
#endif
        a.q = static_cast<int8_t*>(al(size_t(tmax) * nmax));
        a.d = static_cast<float*>(al(size_t(tmax) * (nmax / 32) * 4));
        a.bs = static_cast<int32_t*>(al(size_t(tmax) * (nmax / 64) * 32));
        if (!a.q || !a.d || !a.bs) {
            fr(a.q); fr(a.d); fr(a.bs);
            a.q = nullptr; a.d = nullptr; a.bs = nullptr;
            throw std::bad_alloc();
        }
    }
#if defined(_MSC_VER)
    ~ActBuf() { _aligned_free(a.q); _aligned_free(a.d); _aligned_free(a.bs); }
#else
    ~ActBuf() { std::free(a.q); std::free(a.d); std::free(a.bs); }
#endif
    ActBuf(const ActBuf&) = delete;
    ActBuf& operator=(const ActBuf&) = delete;
};

// AVX2 region: functions below carry target("avx2,fma,f16c") so a baseline-x86-64 build can include them and pick
// them at run time (vx_dispatch.hpp). No system header may be included inside the region.
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

namespace detail {

inline float hmax8(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

// 32 floats * id -> 32 int8 in natural order.
inline __m256i q8x32(const float* x, __m256 id) {
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 0), id));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 8), id));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 16), id));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 24), id));
    const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
    return _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

inline float block_scale(const float* x, int len, __m256* id_out) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 m = _mm256_setzero_ps();
    for (int i = 0; i < len; i += 8) m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(x + i), absmask));
    const float amax = hmax8(m);
    *id_out = _mm256_set1_ps(amax > 0.f ? 127.f / amax : 0.f);
    return amax / 127.f;
}

}  // namespace detail

// x: T rows of n floats, row stride ldx. a must have capacity (T, n).
inline void quantize_act(const float* x, int ldx, int T, int n, ActKind kind, ActQ& a) {
    using namespace detail;
    a.kind = kind;
    a.T = T;
    a.n = n;
    a.blk = act_blk(kind);
    const int nb = n / a.blk;
    for (int t = 0; t < T; ++t) {
        const float* xr = x + size_t(t) * ldx;
        int8_t* q = a.q + size_t(t) * n;
        float* d = a.d + size_t(t) * nb;
        for (int b = 0; b < nb; ++b) {
            const float* xb = xr + b * a.blk;
            __m256 id;
            d[b] = block_scale(xb, a.blk, &id);
            if (kind != ActKind::Q8_64P) {
                for (int i = 0; i < a.blk; i += 32)
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + b * a.blk + i), q8x32(xb + i, id));
            } else {
                // natural order n0 = values 0-31, n1 = 32-63 -> kernel order [g0 | g2], [g1 | g3], g_j = values 4i+j.
                const __m256i grp = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                                     0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                const __m256i il = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                const __m256i n0 = _mm256_shuffle_epi8(q8x32(xb, id), grp);
                const __m256i n1 = _mm256_shuffle_epi8(q8x32(xb + 32, id), grp);
                const __m256i u = _mm256_permutevar8x32_epi32(n0, il);
                const __m256i v = _mm256_permutevar8x32_epi32(n1, il);
                const __m256i lo = _mm256_unpacklo_epi64(u, v);
                const __m256i hi = _mm256_unpackhi_epi64(u, v);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + b * 64), lo);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + b * 64 + 32), hi);
                const __m256i ones8 = _mm256_set1_epi8(1);
                const __m256i ones16 = _mm256_set1_epi16(1);
                __m256i s = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, lo), ones16),
                                             _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, hi), ones16));
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
                int32_t* bs = a.bs + (size_t(t) * nb + b) * 8;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bs), _mm256_setr_epi32(_mm_cvtsi128_si32(s4), 0, 0, 0, 0, 0, 0, 0));
            }
        }
    }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

// Scalar inverse for the references: the float value each int8 activation stands for, in NATURAL order.
inline void dequant_act_row(const ActQ& a, int t, float* out) {
    const int8_t* q = a.row(t);
    const float* d = a.scales(t);
    for (int i = 0; i < a.n; ++i) {
        const int b = i / a.blk;
        int src = i;
        if (a.kind == ActKind::Q8_64P) {
            const int k = i % 64, j = k % 4, idx = k / 4;   // value k of the block is 4*idx + j
            const int pos = (j == 0 ? 0 : j == 2 ? 16 : j == 1 ? 32 : 48) + idx;
            src = b * 64 + pos;
        }
        out[i] = float(q[src]) * d[b];
    }
}

}  // namespace vx::cpu
