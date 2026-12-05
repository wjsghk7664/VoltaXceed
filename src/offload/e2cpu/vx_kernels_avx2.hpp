// vx_kernels_avx2.hpp - expert weight rows x T activation rows, straight from the GGUF blocks
// (AVX2 + FMA + F16C baseline, with runtime-dispatched force-inlined AVX-VNNI, AVX512-VNNI 64B ZMM, and AVX512-VBMI).
//
// y[t * ldy + r] = sum_c W[r, c] * a_t[c]  for r in [0, nrows), t in [0, T), W row r at W + r * rb.
//
// Note: no `#pragma once` at line 1 because this header self-includes its per-ISA kernel template block four times
// (`VX_K_ISA` = 0..3) under matching GCC/Clang target pragmas so every inner `vpdpbusd` / `vpermb` helper shares its
// caller's exact target attributes and is 100% force-inlined with 0 `CALL/RET` inside any K-loop.
#ifndef VX_OFFLOAD_E2CPU_VX_KERNELS_AVX2_HPP_
#define VX_OFFLOAD_E2CPU_VX_KERNELS_AVX2_HPP_

#include "vx_act.hpp"
#include "vx_formats.hpp"
#include "vx_iq_tables.hpp"
#include "quant/ggml_tables.h"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <cpuid.h>
#endif
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER)
#define VX_E2_FINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define VX_E2_FINLINE inline __attribute__((always_inline))
#else
#define VX_E2_FINLINE inline
#endif

namespace vx::cpu::avx2 {

namespace detail_cpuid {

inline uint64_t read_xcr0() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    return _xgetbv(0);
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#else
    return 0;
#endif
}

inline void cpuid_leaf(int leaf, int subleaf, uint32_t out[4]) noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {};
    __cpuidex(regs, leaf, subleaf);
    out[0] = static_cast<uint32_t>(regs[0]);
    out[1] = static_cast<uint32_t>(regs[1]);
    out[2] = static_cast<uint32_t>(regs[2]);
    out[3] = static_cast<uint32_t>(regs[3]);
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    __cpuid_count(static_cast<unsigned int>(leaf), static_cast<unsigned int>(subleaf),
                  out[0], out[1], out[2], out[3]);
#else
    (void)leaf;
    (void)subleaf;
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

// Hardware ISA level probe with full CPUID leaf 1 + leaf 7 (subleaf 0 & 1) + OS XGETBV YMM/ZMM state checks:
//   0 = AVX2 + FMA + F16C
//   1 = AVX-VNNI (256-bit VEX vpdpbusd; CPUID.7.1:EAX[4] + XCR0 YMM 0x6)
//   2 = AVX512-VNNI (512-bit EVEX vpdpbusd; CPUID.7.0:EBX[16,30,31] + ECX[11] + XCR0 ZMM 0xE6)
//   3 = AVX512-VNNI + AVX512-VBMI (adds 512-bit vpermb; CPUID.7.0:ECX[1] + XCR0 ZMM 0xE6)
inline int hw_vnni_isa_level() noexcept {
    uint32_t l0[4] = {};
    cpuid_leaf(0, 0, l0);
    if (l0[0] < 7u) return 0;

    uint32_t l1[4] = {};
    cpuid_leaf(1, 0, l1);
    const bool fma = (l1[2] & (1u << 12)) != 0;
    const bool osxsave = (l1[2] & (1u << 27)) != 0;
    const bool avx = (l1[2] & (1u << 28)) != 0;
    const bool f16c = (l1[2] & (1u << 29)) != 0;
    if (!(osxsave && avx && fma && f16c)) return 0;

    const uint64_t xcr0 = read_xcr0();
    const bool ymm_ok = (xcr0 & 0x6ull) == 0x6ull;
    const bool zmm_ok = (xcr0 & 0xE6ull) == 0xE6ull;
    if (!ymm_ok) return 0;

    uint32_t l7_0[4] = {};
    cpuid_leaf(7, 0, l7_0);
    const bool avx2 = (l7_0[1] & (1u << 5)) != 0;
    if (!avx2) return 0;

    const bool avx512f = (l7_0[1] & (1u << 16)) != 0;
    const bool avx512dq = (l7_0[1] & (1u << 17)) != 0;
    const bool avx512bw = (l7_0[1] & (1u << 30)) != 0;
    const bool avx512vl = (l7_0[1] & (1u << 31)) != 0;
    const bool avx512vbmi = (l7_0[2] & (1u << 1)) != 0;
    const bool avx512vnni = (l7_0[2] & (1u << 11)) != 0;
    if (zmm_ok && avx512f && avx512dq && avx512bw && avx512vl && avx512vnni) {
        return avx512vbmi ? 3 : 2;
    }

    if (l7_0[0] >= 1u) {
        uint32_t l7_1[4] = {};
        cpuid_leaf(7, 1, l7_1);
        const bool avxvnni = (l7_1[0] & (1u << 4)) != 0;
        if (avxvnni) return 1;
    }
    return 0;
}

inline int parse_isa_cap(const char* e, int hw) noexcept {
    if (!e || !e[0] || std::strcmp(e, "auto") == 0) return 0;  // default to verified AVX2; AVX-VNNI / AVX-512 require explicit VX_CPU_ISA
    int req = hw;
    if (e[0] == '0' || std::strcmp(e, "avx2") == 0 || std::strcmp(e, "scalar") == 0) req = 0;
    else if (e[0] == '1' || std::strcmp(e, "avxvnni") == 0) req = 1;
    else if (e[0] == '2' || std::strcmp(e, "avx512vnni") == 0) req = 2;
    else if (e[0] == '3' || std::strcmp(e, "avx512") == 0 || std::strcmp(e, "avx512vbmi") == 0) req = 3;
    return req < hw ? req : hw;  // never exceed hardware/OS XSAVE capability
}

}  // namespace detail_cpuid

inline int vnni_isa_level() noexcept {
    static const int lvl = []() noexcept -> int {
        const char* v = std::getenv("VX_VNNI");
        if (v && (v[0] == '0' || std::strcmp(v, "off") == 0)) return 0;
        return detail_cpuid::parse_isa_cap(std::getenv("VX_CPU_ISA"), detail_cpuid::hw_vnni_isa_level());
    }();
    return lvl;
}

template <int T>
struct Rows {
    const int8_t* aq[T];
    const float* ad[T];
    const int32_t* abs_[T];
    explicit Rows(const ActQ& a) {
        for (int tk = 0; tk < T; ++tk) {
            aq[tk] = a.row(tk);
            ad[tk] = a.scales(tk);
            abs_[tk] = a.kind == ActKind::Q8_64P ? a.bsums(tk) : nullptr;
        }
    }
};

// IQ2_S scale byte -> 16 int16: lanes 0-7 = 2*(s & 15) + 1 (values 0-15), lanes 8-15 = 2*(s >> 4) + 1 (values 16-31)
struct alignas(32) Sc16 {
    int16_t v[16];
};
struct Sc2Table {
    Sc16 t[256];
};
constexpr Sc2Table make_sc2() {
    Sc2Table r{};
    for (int s = 0; s < 256; ++s)
        for (int i = 0; i < 16; ++i) r.t[s].v[i] = static_cast<int16_t>(2 * (i < 8 ? (s & 15) : (s >> 4)) + 1);
    return r;
}
alignas(64) inline constexpr Sc2Table kSc2 = make_sc2();

// Decode variants for the grid formats (IQ3_XXS, IQ3_S, IQ2_S); other formats have one kernel.
enum Var : int {
    kV1 = 0,         // byte index loads, insert/unpack merge (ggml-style scalar lookups)
    kV1Gather = 1,   // vpgatherdd / vpgatherdq
    kV2 = 2,         // wide index loads split in integer registers, broadcast + blend merge (default)
    kV2Set = 3,      // v2 indices, insert/unpack merge
    kV3 = 4,         // IQ3_XXS: byte index loads + blend merge + spilled sign/scale; IQ3_S: spilled u16 index loads
    kBest = 5,       // per-format fastest default variant: IQ3_XXS kV1, IQ3_S kV2Set, IQ2_S kV2Set
    kDsTile = 7,     // IQ4_NL / Q8_0: row x token tiles (R = 4 / 2 / 1 rows for T <= 2 / <= 4 / more)
    kDsTilePf = 8,   // kDsTile + software prefetch 1024 B ahead every 4 blocks
};
constexpr int kDefaultVar = kBest;
constexpr int best_var(QType qt) { return qt == QType::IQ3_XXS ? kV1 : kV2Set; }

}  // namespace vx::cpu::avx2

// ---- Instantiate the 4 force-inlined ISA namespaces --------------------------------------------------------------

// Pass 0: AVX2 + FMA + F16C
#define VX_K_ISA 0
#define VX_K_NS isa_avx2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif
#include "vx_kernels_avx2.hpp"
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#undef VX_K_NS
#undef VX_K_ISA

// Pass 1: AVX2 + FMA + F16C + AVX-VNNI (256-bit VEX vpdpbusd)
#define VX_K_ISA 1
#define VX_K_NS isa_avxvnni
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avxvnni"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c,avxvnni")
#endif
#include "vx_kernels_avx2.hpp"
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#undef VX_K_NS
#undef VX_K_ISA

// Pass 2: AVX512-VNNI (512-bit ZMM vpdpbusd)
#define VX_K_ISA 2
#define VX_K_NS isa_avx512vnni
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,fma,f16c")
#endif
#include "vx_kernels_avx2.hpp"
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#undef VX_K_NS
#undef VX_K_ISA

// Pass 3: AVX512-VNNI + AVX512-VBMI (512-bit ZMM vpdpbusd + vpermb)
#define VX_K_ISA 3
#define VX_K_NS isa_avx512vbmi
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,f16c")
#endif
#include "vx_kernels_avx2.hpp"
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#undef VX_K_NS
#undef VX_K_ISA

// ---- Public AVX2 + outer-dispatched entry points -----------------------------------------------------------------
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

namespace vx::cpu::avx2 {

using isa_avx2::bcast128;
using isa_avx2::h2f;
using isa_avx2::hsum8;
using isa_avx2::merge4_u64;
using isa_avx2::merge8_u32;
using isa_avx2::pf_row;
using isa_avx2::row_store;
using isa_avx2::sgn_vec;
using isa_avx512vnni::dpbusd_64_avx512vnni;

VX_E2_FINLINE __m256i dpbusd_32(__m256i u, __m256i s) {
    return isa_avx2::dpbusd_32(u, s);
}

// fp32 activations for IQ4_NL / Q8_0 (down projection)
template <int T, bool NL>
inline void rows_b32_f32(const uint8_t* W, size_t rb, int nrows, int ncols, const float* x, int ldx, float* y, int ldy) {
    const int nb = ncols / 32;
    constexpr int BB = NL ? 18 : 34;
    [[maybe_unused]] const __m256i KV = bcast128(reinterpret_cast<const uint8_t*>(tbl::kvalues_iq4nl));
    [[maybe_unused]] const __m256i sh04 = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    [[maybe_unused]] const __m256i m4 = _mm256_set1_epi8(0x0f);
    auto block = [&](const uint8_t* b, int bi, __m256* acc) {
        __m256i w;
        if constexpr (NL) w = _mm256_shuffle_epi8(KV, _mm256_and_si256(_mm256_srlv_epi32(bcast128(b + 2), sh04), m4));
        else w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2));
        const __m128i lo = _mm256_castsi256_si128(w), hi = _mm256_extracti128_si256(w, 1);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        const __m256 dw = _mm256_set1_ps(h2f(b));
        for (int tk = 0; tk < T; ++tk) {
            const float* xt = x + static_cast<size_t>(tk) * static_cast<size_t>(ldx) + static_cast<size_t>(bi) * 32;
            __m256 s = _mm256_mul_ps(f0, _mm256_loadu_ps(xt));
            s = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xt + 8), s);
            s = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xt + 16), s);
            s = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xt + 24), s);
            acc[tk] = _mm256_fmadd_ps(s, dw, acc[tk]);
        }
    };
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        __m256 acc0[T], acc1[T];
        for (int tk = 0; tk < T; ++tk) acc0[tk] = acc1[tk] = _mm256_setzero_ps();
        int bi = 0;
        for (; bi + 1 < nb; bi += 2) {
            block(row + static_cast<size_t>(bi) * BB, bi, acc0);
            block(row + static_cast<size_t>(bi + 1) * BB, bi + 1, acc1);
        }
        if (bi < nb) block(row + static_cast<size_t>(bi) * BB, bi, acc0);
        for (int tk = 0; tk < T; ++tk) acc0[tk] = _mm256_add_ps(acc0[tk], acc1[tk]);
        row_store<T>(acc0, y, ldy, r);
    }
}

template <int T, bool GATHER>
inline void rows_iq3xxs(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_iq3xxs<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
        case 2: isa_avx512vnni::rows_iq3xxs<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
        case 1: isa_avxvnni::rows_iq3xxs<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
        default: isa_avx2::rows_iq3xxs<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
    }
}

template <int T, bool GATHER>
inline void rows_iq3s(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_iq3s<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
        case 2: isa_avx512vnni::rows_iq3s<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
        case 1: isa_avxvnni::rows_iq3s<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
        default: isa_avx2::rows_iq3s<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
    }
}

template <int T, bool GATHER>
inline void rows_iq2s(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_iq2s<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
        case 2: isa_avx512vnni::rows_iq2s<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
        case 1: isa_avxvnni::rows_iq2s<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
        default: isa_avx2::rows_iq2s<T, GATHER>(W, rb, nrows, ncols, a, y, ldy); break;
    }
}

template <int T, bool BLEND, bool BYTEIDX = false>
inline void rows_iq3xxs_v2(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_iq3xxs_v2<T, BLEND, BYTEIDX>(W, rb, nrows, ncols, a, y, ldy); break;
        case 2: isa_avx512vnni::rows_iq3xxs_v2<T, BLEND, BYTEIDX>(W, rb, nrows, ncols, a, y, ldy); break;
        case 1: isa_avxvnni::rows_iq3xxs_v2<T, BLEND, BYTEIDX>(W, rb, nrows, ncols, a, y, ldy); break;
        default: isa_avx2::rows_iq3xxs_v2<T, BLEND, BYTEIDX>(W, rb, nrows, ncols, a, y, ldy); break;
    }
}

template <int T, bool BLEND = true, bool WORD = false>
inline void rows_iq3s_v2(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_iq3s_v2<T, BLEND, WORD>(W, rb, nrows, ncols, a, y, ldy); break;
        case 2: isa_avx512vnni::rows_iq3s_v2<T, BLEND, WORD>(W, rb, nrows, ncols, a, y, ldy); break;
        case 1: isa_avxvnni::rows_iq3s_v2<T, BLEND, WORD>(W, rb, nrows, ncols, a, y, ldy); break;
        default: isa_avx2::rows_iq3s_v2<T, BLEND, WORD>(W, rb, nrows, ncols, a, y, ldy); break;
    }
}

template <int T, bool BLEND = true>
inline void rows_iq2s_v2(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_iq2s_v2<T, BLEND>(W, rb, nrows, ncols, a, y, ldy); break;
        case 2: isa_avx512vnni::rows_iq2s_v2<T, BLEND>(W, rb, nrows, ncols, a, y, ldy); break;
        case 1: isa_avxvnni::rows_iq2s_v2<T, BLEND>(W, rb, nrows, ncols, a, y, ldy); break;
        default: isa_avx2::rows_iq2s_v2<T, BLEND>(W, rb, nrows, ncols, a, y, ldy); break;
    }
}

template <int T>
inline void rows_iq4xs(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_iq4xs<T>(W, rb, nrows, ncols, a, y, ldy); break;
        case 2: isa_avx512vnni::rows_iq4xs<T>(W, rb, nrows, ncols, a, y, ldy); break;
        case 1: isa_avxvnni::rows_iq4xs<T>(W, rb, nrows, ncols, a, y, ldy); break;
        default: isa_avx2::rows_iq4xs<T>(W, rb, nrows, ncols, a, y, ldy); break;
    }
}

template <int T, bool NL>
inline void rows_b32(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy, int pf = 0) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_b32<T, NL>(W, rb, nrows, ncols, a, y, ldy, pf); break;
        case 2: isa_avx512vnni::rows_b32<T, NL>(W, rb, nrows, ncols, a, y, ldy, pf); break;
        case 1: isa_avxvnni::rows_b32<T, NL>(W, rb, nrows, ncols, a, y, ldy, pf); break;
        default: isa_avx2::rows_b32<T, NL>(W, rb, nrows, ncols, a, y, ldy, pf); break;
    }
}

template <int T, int R, bool NL, int PF>
inline void rows_b32_tile(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_b32_tile<T, R, NL, PF>(W, rb, nrows, ncols, a, y, ldy); break;
        case 2: isa_avx512vnni::rows_b32_tile<T, R, NL, PF>(W, rb, nrows, ncols, a, y, ldy); break;
        case 1: isa_avxvnni::rows_b32_tile<T, R, NL, PF>(W, rb, nrows, ncols, a, y, ldy); break;
        default: isa_avx2::rows_b32_tile<T, R, NL, PF>(W, rb, nrows, ncols, a, y, ldy); break;
    }
}

template <int T>
inline void rows_q2_0(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy, int pf = 0) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_q2_0<T>(W, rb, nrows, ncols, a, y, ldy, pf); break;
        case 2: isa_avx512vnni::rows_q2_0<T>(W, rb, nrows, ncols, a, y, ldy, pf); break;
        case 1: isa_avxvnni::rows_q2_0<T>(W, rb, nrows, ncols, a, y, ldy, pf); break;
        default: isa_avx2::rows_q2_0<T>(W, rb, nrows, ncols, a, y, ldy, pf); break;
    }
}

// Dispatched once at expert/matrix entry via CPUID + OS XGETBV (`vnni_isa_level()`): 0 inner-loop CALL/RET.
template <int T>
inline void rows_dot_t(QType qt, int var, const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy, int pf = 0) {
    switch (vnni_isa_level()) {
        case 3: isa_avx512vbmi::rows_dot_t<T>(qt, var, W, rb, nrows, ncols, a, y, ldy, pf); break;
        case 2: isa_avx512vnni::rows_dot_t<T>(qt, var, W, rb, nrows, ncols, a, y, ldy, pf); break;
        case 1: isa_avxvnni::rows_dot_t<T>(qt, var, W, rb, nrows, ncols, a, y, ldy, pf); break;
        default: isa_avx2::rows_dot_t<T>(qt, var, W, rb, nrows, ncols, a, y, ldy, pf); break;
    }
}

inline void rows_dot(QType qt, int var, const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy, int pf = 0) {
    switch (a.T) {
        case 0: break;
        case 1: rows_dot_t<1>(qt, var, W, rb, nrows, ncols, a, y, ldy, pf); break;
        case 2: rows_dot_t<2>(qt, var, W, rb, nrows, ncols, a, y, ldy, pf); break;
        case 3: rows_dot_t<3>(qt, var, W, rb, nrows, ncols, a, y, ldy, pf); break;
        case 4: rows_dot_t<4>(qt, var, W, rb, nrows, ncols, a, y, ldy, pf); break;
        default:
            if (a.T < 0) std::abort();
            for (int t0 = 0; t0 < a.T; t0 += 4)
                rows_dot(qt, var, W, rb, nrows, ncols, a.slice(t0, a.T - t0 < 4 ? a.T - t0 : 4),
                         y + static_cast<size_t>(t0) * static_cast<size_t>(ldy), ldy, pf);
            break;
    }
}

inline bool has_f32_path(QType qt) { return qt == QType::IQ4_NL || qt == QType::Q8_0; }

inline bool rows_dot_f32(QType qt, const uint8_t* W, size_t rb, int nrows, int ncols, const float* x, int ldx, int T, float* y, int ldy) {
    if (!has_f32_path(qt)) return false;
    const bool nl = qt == QType::IQ4_NL;
    switch (T) {
        case 1: nl ? rows_b32_f32<1, true>(W, rb, nrows, ncols, x, ldx, y, ldy) : rows_b32_f32<1, false>(W, rb, nrows, ncols, x, ldx, y, ldy); break;
        case 2: nl ? rows_b32_f32<2, true>(W, rb, nrows, ncols, x, ldx, y, ldy) : rows_b32_f32<2, false>(W, rb, nrows, ncols, x, ldx, y, ldy); break;
        case 3: nl ? rows_b32_f32<3, true>(W, rb, nrows, ncols, x, ldx, y, ldy) : rows_b32_f32<3, false>(W, rb, nrows, ncols, x, ldx, y, ldy); break;
        case 4: nl ? rows_b32_f32<4, true>(W, rb, nrows, ncols, x, ldx, y, ldy) : rows_b32_f32<4, false>(W, rb, nrows, ncols, x, ldx, y, ldy); break;
        default: return false;
    }
    return true;
}

}  // namespace vx::cpu::avx2

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

// ===================================================================================================================
// Per-ISA kernel instantiation body (self-included 4 times with VX_K_ISA = 0, 1, 2, 3)
// ===================================================================================================================
#elif defined(VX_K_ISA)

namespace vx::cpu::avx2::VX_K_NS {

#if defined(_MSC_VER)
VX_E2_FINLINE float h2f(const uint8_t* p) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(rd16(p)))); }
#else
VX_E2_FINLINE float h2f(const uint8_t* p) { return _cvtsh_ss(rd16(p)); }
#endif

VX_E2_FINLINE float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

VX_E2_FINLINE __m256i bcast128(const uint8_t* p) {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

VX_E2_FINLINE void pf_row(const uint8_t* row, size_t bytes) {
    if (bytes == 0) return;
    _mm_prefetch(reinterpret_cast<const char*>(row), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + bytes - 1), _MM_HINT_T0);
}

// 32 sign bits -> 32 bytes of +1 / -1 (bit i set -> value i negative).
VX_E2_FINLINE __m256i sgn_vec(uint32_t m) {
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                          2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i sel = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    __m256i x = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(m)), shuf);
    x = _mm256_cmpeq_epi8(_mm256_and_si256(x, sel), sel);
    return _mm256_or_si256(x, _mm256_set1_epi8(1));
}

VX_E2_FINLINE __m256i dpbusd_32(__m256i u, __m256i s) {
#if VX_K_ISA == 0
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#elif VX_K_ISA == 1
#if defined(_MSC_VER) && !defined(__clang__)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#endif
#else
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#endif
}

// 32-value superblock chunk: `sc` holds duplicated int16 scales per 32-bit lane (valid for groups of >= 4 bytes).
template <int T>
VX_E2_FINLINE void chunk_sb(__m256i g, __m256i s, __m256i sc, const Rows<T>& R, int off, __m256i* acc) {
#if VX_K_ISA == 0
    for (int tk = 0; tk < T; ++tk) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.aq[tk] + off));
        acc[tk] = _mm256_add_epi32(acc[tk], _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(a, s)), sc));
    }
#else
    const __m256i sc32 = _mm256_srai_epi32(sc, 16);
    for (int tk = 0; tk < T; ++tk) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.aq[tk] + off));
        const __m256i dot = dpbusd_32(g, _mm256_sign_epi8(a, s));
        acc[tk] = _mm256_add_epi32(acc[tk], _mm256_mullo_epi32(dot, sc32));
    }
#endif
}

template <int T>
VX_E2_FINLINE void chunk_sb_scalar(__m256i g, __m256i s, int m0, const Rows<T>& R, int off, __m256i* acc) {
#if VX_K_ISA == 0
    const __m256i sc = _mm256_set1_epi16(static_cast<int16_t>(m0));
    for (int tk = 0; tk < T; ++tk) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.aq[tk] + off));
        acc[tk] = _mm256_add_epi32(acc[tk], _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(a, s)), sc));
    }
#else
    const __m256i vm = _mm256_set1_epi32(m0);
    for (int tk = 0; tk < T; ++tk) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.aq[tk] + off));
        const __m256i dot = dpbusd_32(g, _mm256_sign_epi8(a, s));
        acc[tk] = _mm256_add_epi32(acc[tk], _mm256_mullo_epi32(dot, vm));
    }
#endif
}

#if VX_K_ISA >= 2
// Full 64-byte (2 x 32 elements simultaneously) ZMM AVX512-VNNI dot product + AVX512-VBMI LUT helpers.
VX_E2_FINLINE __m512i dpbusd_64_avx512vnni(__m512i u64, __m512i s64) {
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), u64, s64);
}

VX_E2_FINLINE __m512i pack256i(__m256i lo, __m256i hi) {
    return _mm512_inserti32x8(_mm512_zextsi256_si512(lo), hi, 1);
}

VX_E2_FINLINE __m512i sign_epi8_512(__m512i a64, __m512i s64) {
    return _mm512_mask_sub_epi8(a64, _mm512_movepi8_mask(s64), _mm512_setzero_si512(), a64);
}

VX_E2_FINLINE __m512i lut64_16(__m512i tbl512, __m512i idx64) {
#if VX_K_ISA >= 3
    return _mm512_permutexvar_epi8(idx64, tbl512);
#else
    return _mm512_shuffle_epi8(tbl512, idx64);
#endif
}

// Unpack two adjacent 16-byte nibble blocks (low 128b = blk0, high 128b = blk1) into 64 4-bit indices:
// [blk0_lo16, blk0_hi16, blk1_lo16, blk1_hi16].
VX_E2_FINLINE __m512i unpack_nib64(__m256i v32) {
    const __m512i zv = _mm512_zextsi256_si512(v32);
#if VX_K_ISA >= 3
    const __m512i perm = _mm512_setr_epi32(0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c,
                                           0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c,
                                           0x13121110, 0x17161514, 0x1b1a1918, 0x1f1e1d1c,
                                           0x13121110, 0x17161514, 0x1b1a1918, 0x1f1e1d1c);
    const __m512i rep = _mm512_permutexvar_epi8(perm, zv);
#else
    const __m512i rep = _mm512_shuffle_i32x4(zv, zv, 0x50);
#endif
    const __m512i sh04 = _mm512_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4, 0, 0, 0, 0, 4, 4, 4, 4);
    return _mm512_and_si512(_mm512_srlv_epi32(rep, sh04), _mm512_set1_epi8(0x0f));
}

template <int T>
VX_E2_FINLINE void chunk_sb_mask64(__m512i g64, __mmask64 neg_mask, __m512i sc32_64, const Rows<T>& R, int off, __m512i* acc512) {
    const __m512i zero = _mm512_setzero_si512();
    for (int tk = 0; tk < T; ++tk) {
        const __m512i a64 = _mm512_loadu_si512(R.aq[tk] + off);
        const __m512i as64 = _mm512_mask_sub_epi8(a64, neg_mask, zero, a64);
        const __m512i dot64 = dpbusd_64_avx512vnni(g64, as64);
        acc512[tk] = _mm512_add_epi32(acc512[tk], _mm512_mullo_epi32(dot64, sc32_64));
    }
}

template <int T>
VX_E2_FINLINE void chunk_sb_64(__m512i g64, __m512i s64, __m512i sc32_64, const Rows<T>& R, int off, __m512i* acc512) {
    chunk_sb_mask64<T>(g64, _mm512_movepi8_mask(s64), sc32_64, R, off, acc512);
}

template <int T>
VX_E2_FINLINE void chunk_sb_scalar_mask64(__m512i g64, __mmask64 neg_mask, int m0, int m1, const Rows<T>& R, int off, __m512i* acc512) {
    chunk_sb_mask64<T>(g64, neg_mask, pack256i(_mm256_set1_epi32(m0), _mm256_set1_epi32(m1)), R, off, acc512);
}

template <int T>
VX_E2_FINLINE void sb_finish_64(const __m512i* acc512, float dw, const Rows<T>& R, int sb, __m256* accf) {
    for (int tk = 0; tk < T; ++tk) {
        const __m256i sum256 = _mm256_add_epi32(_mm512_castsi512_si256(acc512[tk]),
                                                _mm512_extracti32x8_epi32(acc512[tk], 1));
        accf[tk] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum256), _mm256_set1_ps(dw * R.ad[tk][sb]), accf[tk]);
    }
}
#endif  // VX_K_ISA >= 2

template <int T>
VX_E2_FINLINE void sb_finish(const __m256i* acc, float dw, const Rows<T>& R, int sb, __m256* accf) {
    for (int tk = 0; tk < T; ++tk)
        accf[tk] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[tk]), _mm256_set1_ps(dw * R.ad[tk][sb]), accf[tk]);
}

template <int T>
VX_E2_FINLINE void row_store(const __m256* accf, float* y, int ldy, int r) {
    for (int tk = 0; tk < T; ++tk) y[static_cast<size_t>(tk) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] = hsum8(accf[tk]);
}

// 8 u32 grid words -> lanes 0..7
VX_E2_FINLINE __m256i merge8_u32(const uint32_t* G, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3, uint32_t i4,
                                 uint32_t i5, uint32_t i6, uint32_t i7) {
    const __m256i t01 = _mm256_blend_epi32(_mm256_set1_epi32(static_cast<int>(G[i0])), _mm256_set1_epi32(static_cast<int>(G[i1])), 0xAA);
    const __m256i t23 = _mm256_blend_epi32(_mm256_set1_epi32(static_cast<int>(G[i2])), _mm256_set1_epi32(static_cast<int>(G[i3])), 0xAA);
    const __m256i t45 = _mm256_blend_epi32(_mm256_set1_epi32(static_cast<int>(G[i4])), _mm256_set1_epi32(static_cast<int>(G[i5])), 0xAA);
    const __m256i t67 = _mm256_blend_epi32(_mm256_set1_epi32(static_cast<int>(G[i6])), _mm256_set1_epi32(static_cast<int>(G[i7])), 0xAA);
    return _mm256_blend_epi32(_mm256_blend_epi32(t01, t23, 0xCC), _mm256_blend_epi32(t45, t67, 0xCC), 0xF0);
}

// 4 u64 grid words -> qwords 0..3
VX_E2_FINLINE __m256i merge4_u64(const uint64_t* G, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    const __m256i t01 = _mm256_blend_epi32(_mm256_set1_epi64x(static_cast<long long>(G[i0])),
                                           _mm256_set1_epi64x(static_cast<long long>(G[i1])), 0xCC);
    const __m256i t23 = _mm256_blend_epi32(_mm256_set1_epi64x(static_cast<long long>(G[i2])),
                                           _mm256_set1_epi64x(static_cast<long long>(G[i3])), 0xCC);
    return _mm256_blend_epi32(t01, t23, 0xF0);
}

// ---------------------------------------------------------------- IQ3_XXS
template <int T, bool GATHER>
inline void rows_iq3xxs(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    const Rows<T> R(a);
    const int nsb = ncols / 256;
    const uint32_t* G = tbl::iq3xxs_grid;
    auto dec32 = [&](const uint8_t* qs, int ib) -> __m256i {
        const uint8_t* q = qs + 8 * ib;
        if constexpr (GATHER) {
            const __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q)));
            return _mm256_i32gather_epi32(reinterpret_cast<const int*>(G), idx, 4);
        } else {
            return _mm256_set_epi32(static_cast<int>(G[q[7]]), static_cast<int>(G[q[6]]),
                                    static_cast<int>(G[q[5]]), static_cast<int>(G[q[4]]),
                                    static_cast<int>(G[q[3]]), static_cast<int>(G[q[2]]),
                                    static_cast<int>(G[q[1]]), static_cast<int>(G[q[0]]));
        }
    };
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        __m256 accf[T];
        for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * 98;
            const uint8_t* qs = b + 2;
            const __m256i aux = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 66));
            __m256i s = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(aux, _mm256_set1_epi32(0x7f)),
                                _mm256_and_si256(_mm256_slli_epi32(aux, 1), _mm256_set1_epi32(0x7f00))),
                _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(aux, 2), _mm256_set1_epi32(0x7f0000)),
                                _mm256_and_si256(_mm256_slli_epi32(aux, 3), _mm256_set1_epi32(0x7f000000))));
            __m256i p = _mm256_xor_si256(s, _mm256_srli_epi32(s, 4));
            p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 2));
            p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 1));
            s = _mm256_or_si256(s, _mm256_slli_epi32(_mm256_and_si256(p, _mm256_set1_epi32(0x01010101)), 7));
            __m256i sc = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(aux, 28), 1), _mm256_set1_epi32(1));
            sc = _mm256_or_si256(sc, _mm256_slli_epi32(sc, 16));
            alignas(32) uint32_t sw[8], scw[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(sw), s);
            _mm256_store_si256(reinterpret_cast<__m256i*>(scw), sc);
#if VX_K_ISA >= 2
            __m512i acc512[T];
            for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int ib = 0; ib < 8; ib += 2) {
                const __mmask64 km = static_cast<__mmask64>((static_cast<uint64_t>(sw[ib + 1]) << 32) | sw[ib]);
                chunk_sb_scalar_mask64<T>(pack256i(dec32(qs, ib), dec32(qs, ib + 1)), km,
                                          static_cast<int>(scw[ib] & 0xffff), static_cast<int>(scw[ib + 1] & 0xffff),
                                          R, sb * 256 + ib * 32, acc512);
            }
            sb_finish_64<T>(acc512, h2f(b) * 0.25f, R, sb, accf);
#else
            __m256i acc[T];
            for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
            for (int ib = 0; ib < 8; ++ib) {
                chunk_sb_scalar<T>(dec32(qs, ib), sgn_vec(sw[ib]), static_cast<int>(scw[ib] & 0xffff),
                                   R, sb * 256 + ib * 32, acc);
            }
            sb_finish<T>(acc, h2f(b) * 0.25f, R, sb, accf);
#endif
        }
        row_store<T>(accf, y, ldy, r);
    }
}

// ---------------------------------------------------------------- IQ3_S
template <int T, bool GATHER>
inline void rows_iq3s(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    const Rows<T> R(a);
    const int nsb = ncols / 256;
    const uint32_t* G = tbl::iq3s_grid;
    auto dec32 = [&](const uint8_t* qs, const uint8_t* qh, int ib) -> __m256i {
        const uint8_t* q = qs + 8 * ib;
        const uint32_t h = qh[ib];
        if constexpr (GATHER) {
            const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q)));
            const __m256i hb = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(h)),
                                                                  _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)),
                                                _mm256_set1_epi32(256));
            return _mm256_i32gather_epi32(reinterpret_cast<const int*>(G), _mm256_or_si256(lo, hb), 4);
        } else {
            return _mm256_set_epi32(static_cast<int>(G[q[7] | ((h << 1) & 256)]), static_cast<int>(G[q[6] | ((h << 2) & 256)]),
                                    static_cast<int>(G[q[5] | ((h << 3) & 256)]), static_cast<int>(G[q[4] | ((h << 4) & 256)]),
                                    static_cast<int>(G[q[3] | ((h << 5) & 256)]), static_cast<int>(G[q[2] | ((h << 6) & 256)]),
                                    static_cast<int>(G[q[1] | ((h << 7) & 256)]), static_cast<int>(G[q[0] | ((h << 8) & 256)]));
        }
    };
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        __m256 accf[T];
        for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * 110;
            const uint8_t* qs = b + 2;
            const uint8_t* qh = b + 66;
            const uint8_t* sg = b + 74;
            __m256i sc = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd32(b + 106))),
                                                            _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                                          _mm256_set1_epi32(15));
            sc = _mm256_or_si256(_mm256_slli_epi32(sc, 1), _mm256_set1_epi32(1));
            sc = _mm256_or_si256(sc, _mm256_slli_epi32(sc, 16));
            alignas(32) uint32_t scw[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(scw), sc);
#if VX_K_ISA >= 2
            __m512i acc512[T];
            for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int ib = 0; ib < 8; ib += 2) {
                const __mmask64 km = static_cast<__mmask64>(rd64(sg + 4 * ib));
                chunk_sb_scalar_mask64<T>(pack256i(dec32(qs, qh, ib), dec32(qs, qh, ib + 1)), km,
                                          static_cast<int>(scw[ib] & 0xffff), static_cast<int>(scw[ib + 1] & 0xffff),
                                          R, sb * 256 + ib * 32, acc512);
            }
            sb_finish_64<T>(acc512, h2f(b), R, sb, accf);
#else
            __m256i acc[T];
            for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
            for (int ib = 0; ib < 8; ++ib) {
                chunk_sb_scalar<T>(dec32(qs, qh, ib), sgn_vec(rd32(sg + 4 * ib)),
                                   static_cast<int>(scw[ib] & 0xffff), R, sb * 256 + ib * 32, acc);
            }
            sb_finish<T>(acc, h2f(b), R, sb, accf);
#endif
        }
        row_store<T>(accf, y, ldy, r);
    }
}

// ---------------------------------------------------------------- IQ2_S
template <int T, bool GATHER>
inline void rows_iq2s(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    const Rows<T> R(a);
    const int nsb = ncols / 256;
    const uint64_t* G = tbl::iq2s_grid;
    auto dec32 = [&](const uint8_t* qs, const uint8_t* qh, int ib) -> __m256i {
        const uint8_t* q = qs + 4 * ib;
        const uint32_t h = qh[ib];
        if constexpr (GATHER) {
            const __m128i lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(rd32(q))));
            const __m128i hb = _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(static_cast<int>(h)), _mm_setr_epi32(8, 6, 4, 2)),
                                             _mm_set1_epi32(0x300));
            return _mm256_i32gather_epi64(reinterpret_cast<const long long*>(G), _mm_or_si128(lo, hb), 8);
        } else {
            return _mm256_set_epi64x(static_cast<long long>(G[q[3] | ((h << 2) & 0x300)]),
                                     static_cast<long long>(G[q[2] | ((h << 4) & 0x300)]),
                                     static_cast<long long>(G[q[1] | ((h << 6) & 0x300)]),
                                     static_cast<long long>(G[q[0] | ((h << 8) & 0x300)]));
        }
    };
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        __m256 accf[T];
        for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * 82;
            const uint8_t* qs = b + 2;
            const uint8_t* sg = b + 34;
            const uint8_t* qh = b + 66;
            const uint8_t* scl = b + 74;
#if VX_K_ISA >= 2
            __m512i acc512[T];
            for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int ib = 0; ib < 8; ib += 2) {
                const __m256i sc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSc2.t[scl[ib]].v));
                const __m256i sc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSc2.t[scl[ib + 1]].v));
                const __mmask64 km = static_cast<__mmask64>(rd64(sg + 4 * ib));
                chunk_sb_mask64<T>(pack256i(dec32(qs, qh, ib), dec32(qs, qh, ib + 1)), km,
                                   _mm512_srai_epi32(pack256i(sc0, sc1), 16), R, sb * 256 + ib * 32, acc512);
            }
            sb_finish_64<T>(acc512, h2f(b) * 0.125f, R, sb, accf);
#else
            __m256i acc[T];
            for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
            for (int ib = 0; ib < 8; ++ib) {
                const int s0 = 2 * (scl[ib] & 15) + 1, s1 = 2 * (scl[ib] >> 4) + 1;
                const __m256i sc = _mm256_set_m128i(_mm_set1_epi16(static_cast<short>(s1)), _mm_set1_epi16(static_cast<short>(s0)));
                chunk_sb<T>(dec32(qs, qh, ib), sgn_vec(rd32(sg + 4 * ib)), sc, R, sb * 256 + ib * 32, acc);
            }
            sb_finish<T>(acc, h2f(b) * 0.125f, R, sb, accf);
#endif
        }
        row_store<T>(accf, y, ldy, r);
    }
}

// ---------------------------------------------------------------- v2 decodes
template <int T, bool BLEND, bool BYTEIDX = false>
inline void rows_iq3xxs_v2(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    const Rows<T> R(a);
    const int nsb = ncols / 256;
    const uint32_t* G = tbl::iq3xxs_grid;
    auto dec32 = [&](const uint8_t* qs, int ib) -> __m256i {
        if constexpr (BYTEIDX) {
            const uint8_t* q = qs + 8 * ib;
            return merge8_u32(G, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
        } else {
            const uint64_t q = rd64(qs + 8 * ib);
            const uint32_t i0 = static_cast<uint32_t>(q & 255), i1 = static_cast<uint32_t>((q >> 8) & 255),
                           i2 = static_cast<uint32_t>((q >> 16) & 255), i3 = static_cast<uint32_t>((q >> 24) & 255),
                           i4 = static_cast<uint32_t>((q >> 32) & 255), i5 = static_cast<uint32_t>((q >> 40) & 255),
                           i6 = static_cast<uint32_t>((q >> 48) & 255), i7 = static_cast<uint32_t>(q >> 56);
            if constexpr (BLEND) return merge8_u32(G, i0, i1, i2, i3, i4, i5, i6, i7);
            else return _mm256_setr_epi32(static_cast<int>(G[i0]), static_cast<int>(G[i1]), static_cast<int>(G[i2]),
                                          static_cast<int>(G[i3]), static_cast<int>(G[i4]), static_cast<int>(G[i5]),
                                          static_cast<int>(G[i6]), static_cast<int>(G[i7]));
        }
    };
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        __m256 accf[T];
        for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * 98;
            const uint8_t* qs = b + 2;
            const __m256i aux = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 66));
            __m256i s = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(aux, _mm256_set1_epi32(0x7f)),
                                _mm256_and_si256(_mm256_slli_epi32(aux, 1), _mm256_set1_epi32(0x7f00))),
                _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(aux, 2), _mm256_set1_epi32(0x7f0000)),
                                _mm256_and_si256(_mm256_slli_epi32(aux, 3), _mm256_set1_epi32(0x7f000000))));
            __m256i p = _mm256_xor_si256(s, _mm256_srli_epi32(s, 4));
            p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 2));
            p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 1));
            s = _mm256_or_si256(s, _mm256_slli_epi32(_mm256_and_si256(p, _mm256_set1_epi32(0x01010101)), 7));
            __m256i sc = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(aux, 28), 1), _mm256_set1_epi32(1));
            sc = _mm256_or_si256(sc, _mm256_slli_epi32(sc, 16));
            alignas(32) uint32_t sw[8], scw[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(sw), s);
            _mm256_store_si256(reinterpret_cast<__m256i*>(scw), sc);
#if VX_K_ISA >= 2
            __m512i acc512[T];
            for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int ib = 0; ib < 8; ib += 2) {
                const uint32_t sw0 = BYTEIDX ? *reinterpret_cast<volatile const uint32_t*>(sw + ib) : sw[ib];
                const uint32_t sw1 = BYTEIDX ? *reinterpret_cast<volatile const uint32_t*>(sw + ib + 1) : sw[ib + 1];
                const uint32_t sc0 = BYTEIDX ? *reinterpret_cast<volatile const uint32_t*>(scw + ib) : scw[ib];
                const uint32_t sc1 = BYTEIDX ? *reinterpret_cast<volatile const uint32_t*>(scw + ib + 1) : scw[ib + 1];
                const __mmask64 km = static_cast<__mmask64>((static_cast<uint64_t>(sw1) << 32) | sw0);
                chunk_sb_scalar_mask64<T>(pack256i(dec32(qs, ib), dec32(qs, ib + 1)), km,
                                          static_cast<int>(sc0 & 0xffff), static_cast<int>(sc1 & 0xffff),
                                          R, sb * 256 + ib * 32, acc512);
            }
            sb_finish_64<T>(acc512, h2f(b) * 0.25f, R, sb, accf);
#else
            __m256i acc[T];
            for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t swv = BYTEIDX ? *reinterpret_cast<volatile const uint32_t*>(sw + ib) : sw[ib];
                const uint32_t scv = BYTEIDX ? *reinterpret_cast<volatile const uint32_t*>(scw + ib) : scw[ib];
                chunk_sb_scalar<T>(dec32(qs, ib), sgn_vec(swv), static_cast<int>(scv & 0xffff),
                                   R, sb * 256 + ib * 32, acc);
            }
            sb_finish<T>(acc, h2f(b) * 0.25f, R, sb, accf);
#endif
        }
        row_store<T>(accf, y, ldy, r);
    }
}

template <int T, bool BLEND = true, bool WORD = false>
inline void rows_iq3s_v2(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    const Rows<T> R(a);
    const int nsb = ncols / 256;
    const uint32_t* G = tbl::iq3s_grid;
    const __m256i c0 = _mm256_setr_epi8(0, -128, 0, -128, 0, -128, 0, -128, 0, -128, 0, -128, 0, -128, 0, -128,
                                        1, -128, 1, -128, 1, -128, 1, -128, 1, -128, 1, -128, 1, -128, 1, -128);
    const __m256i bitk = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i mulk = _mm256_setr_epi16(256, 128, 64, 32, 16, 8, 4, 2, 256, 128, 64, 32, 16, 8, 4, 2);
    auto dec32 = [&](const uint16_t* ix, int ib) -> __m256i {
        if constexpr (WORD) {
            const uint16_t* q = ix + 8 * ib;
            return _mm256_setr_epi32(static_cast<int>(G[q[0]]), static_cast<int>(G[q[1]]),
                                     static_cast<int>(G[q[2]]), static_cast<int>(G[q[3]]),
                                     static_cast<int>(G[q[4]]), static_cast<int>(G[q[5]]),
                                     static_cast<int>(G[q[6]]), static_cast<int>(G[q[7]]));
        } else {
            const uint64_t w0 = rd64(reinterpret_cast<const uint8_t*>(ix + 8 * ib));
            const uint64_t w1 = rd64(reinterpret_cast<const uint8_t*>(ix + 8 * ib + 4));
            const uint32_t i0 = static_cast<uint32_t>(w0 & 0xffff), i1 = static_cast<uint32_t>((w0 >> 16) & 0xffff),
                           i2 = static_cast<uint32_t>((w0 >> 32) & 0xffff), i3 = static_cast<uint32_t>(w0 >> 48),
                           i4 = static_cast<uint32_t>(w1 & 0xffff), i5 = static_cast<uint32_t>((w1 >> 16) & 0xffff),
                           i6 = static_cast<uint32_t>((w1 >> 32) & 0xffff), i7 = static_cast<uint32_t>(w1 >> 48);
            if constexpr (BLEND) return merge8_u32(G, i0, i1, i2, i3, i4, i5, i6, i7);
            else return _mm256_setr_epi32(static_cast<int>(G[i0]), static_cast<int>(G[i1]), static_cast<int>(G[i2]),
                                          static_cast<int>(G[i3]), static_cast<int>(G[i4]), static_cast<int>(G[i5]),
                                          static_cast<int>(G[i6]), static_cast<int>(G[i7]));
        }
    };
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        __m256 accf[T];
        for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * 110;
            const uint8_t* qs = b + 2;
            const uint8_t* sg = b + 74;
            alignas(32) uint16_t ix[64];
            const __m256i bq = _mm256_set1_epi64x(static_cast<long long>(rd64(b + 66)));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int j = 0; j < 4; ++j) {
                const __m256i lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16 * j)));
                const __m256i h = _mm256_shuffle_epi8(bq, _mm256_add_epi8(c0, _mm256_set1_epi8(static_cast<char>(2 * j))));
                const __m256i hb = _mm256_mullo_epi16(_mm256_and_si256(h, bitk), mulk);
                _mm256_store_si256(reinterpret_cast<__m256i*>(ix + 16 * j), _mm256_or_si256(lo, hb));
            }
            __m256i sc = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd32(b + 106))),
                                                            _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                                          _mm256_set1_epi32(15));
            sc = _mm256_or_si256(_mm256_slli_epi32(sc, 1), _mm256_set1_epi32(1));
            sc = _mm256_or_si256(sc, _mm256_slli_epi32(sc, 16));
            alignas(32) uint32_t scw[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(scw), sc);
#if VX_K_ISA >= 2
            __m512i acc512[T];
            for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int ib = 0; ib < 8; ib += 2) {
                const __mmask64 km = static_cast<__mmask64>(rd64(sg + 4 * ib));
                chunk_sb_scalar_mask64<T>(pack256i(dec32(ix, ib), dec32(ix, ib + 1)), km,
                                          static_cast<int>(scw[ib] & 0xffff), static_cast<int>(scw[ib + 1] & 0xffff),
                                          R, sb * 256 + ib * 32, acc512);
            }
            sb_finish_64<T>(acc512, h2f(b), R, sb, accf);
#else
            __m256i acc[T];
            for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
            for (int ib = 0; ib < 8; ++ib) {
                chunk_sb_scalar<T>(dec32(ix, ib), sgn_vec(rd32(sg + 4 * ib)),
                                   static_cast<int>(scw[ib] & 0xffff), R, sb * 256 + ib * 32, acc);
            }
            sb_finish<T>(acc, h2f(b), R, sb, accf);
#endif
        }
        row_store<T>(accf, y, ldy, r);
    }
}

template <int T, bool BLEND = true>
inline void rows_iq2s_v2(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    const Rows<T> R(a);
    const int nsb = ncols / 256;
    const uint64_t* G = tbl::iq2s_grid;
    const __m256i cA = _mm256_setr_epi8(0, -128, 0, -128, 0, -128, 0, -128, 1, -128, 1, -128, 1, -128, 1, -128,
                                        2, -128, 2, -128, 2, -128, 2, -128, 3, -128, 3, -128, 3, -128, 3, -128);
    const __m256i cB = _mm256_add_epi8(cA, _mm256_set1_epi8(4));
    const __m256i mk = _mm256_setr_epi16(3, 12, 48, 192, 3, 12, 48, 192, 3, 12, 48, 192, 3, 12, 48, 192);
    const __m256i ml = _mm256_setr_epi16(256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4);
    auto dec32 = [&](uint64_t w) -> __m256i {
        const uint32_t i0 = static_cast<uint32_t>(w & 0xffff), i1 = static_cast<uint32_t>((w >> 16) & 0xffff),
                       i2 = static_cast<uint32_t>((w >> 32) & 0xffff), i3 = static_cast<uint32_t>(w >> 48);
        if constexpr (BLEND) return merge4_u64(G, i0, i1, i2, i3);
        else return _mm256_setr_epi64x(static_cast<long long>(G[i0]), static_cast<long long>(G[i1]),
                                       static_cast<long long>(G[i2]), static_cast<long long>(G[i3]));
    };
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        __m256 accf[T];
        for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * 82;
            const uint8_t* qs = b + 2;
            const uint8_t* sg = b + 34;
            const uint8_t* scl = b + 74;
            alignas(32) uint64_t ix[8];
            const __m256i bq = _mm256_set1_epi64x(static_cast<long long>(rd64(b + 66)));
            const __m256i loA = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs)));
            const __m256i loB = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16)));
            const __m256i hA = _mm256_mullo_epi16(_mm256_and_si256(_mm256_shuffle_epi8(bq, cA), mk), ml);
            const __m256i hB = _mm256_mullo_epi16(_mm256_and_si256(_mm256_shuffle_epi8(bq, cB), mk), ml);
            _mm256_store_si256(reinterpret_cast<__m256i*>(ix), _mm256_or_si256(loA, hA));
            _mm256_store_si256(reinterpret_cast<__m256i*>(ix + 4), _mm256_or_si256(loB, hB));
#if VX_K_ISA >= 2
            __m512i acc512[T];
            for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int ib = 0; ib < 8; ib += 2) {
                const __m256i sc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSc2.t[scl[ib]].v));
                const __m256i sc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSc2.t[scl[ib + 1]].v));
                const __mmask64 km = static_cast<__mmask64>(rd64(sg + 4 * ib));
                chunk_sb_mask64<T>(pack256i(dec32(ix[ib]), dec32(ix[ib + 1])), km,
                                   _mm512_srai_epi32(pack256i(sc0, sc1), 16), R, sb * 256 + ib * 32, acc512);
            }
            sb_finish_64<T>(acc512, h2f(b) * 0.125f, R, sb, accf);
#else
            __m256i acc[T];
            for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
            for (int ib = 0; ib < 8; ++ib) {
                const __m256i sc = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSc2.t[scl[ib]].v));
                chunk_sb<T>(dec32(ix[ib]), sgn_vec(rd32(sg + 4 * ib)), sc, R, sb * 256 + ib * 32, acc);
            }
            sb_finish<T>(acc, h2f(b) * 0.125f, R, sb, accf);
#endif
        }
        row_store<T>(accf, y, ldy, r);
    }
}

// ---------------------------------------------------------------- IQ4_XS: d | scales_h u16 | scales_l[4] | qs[128]
template <int T>
inline void rows_iq4xs(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    const Rows<T> R(a);
    const int nsb = ncols / 256;
#if VX_K_ISA >= 2
    const __m512i KV512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl::kvalues_iq4nl)));
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        __m256 accf[T];
        for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * 136;
            const uint32_t shi = rd16(b + 2);
            const uint8_t* sl = b + 4;
            const uint8_t* qs = b + 8;
            __m512i acc512[T];
            for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int p = 0; p < 4; ++p) {
                const int ls0 = static_cast<int>((sl[p] & 0xf) | (((shi >> (4 * p)) & 3u) << 4));
                const int ls1 = static_cast<int>((sl[p] >> 4) | (((shi >> (4 * p + 2)) & 3u) << 4));
                const __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * p));
                const __m512i w64 = lut64_16(KV512, unpack_nib64(raw32));
                const __m512i sc32_64 = pack256i(_mm256_set1_epi32(ls0 - 32), _mm256_set1_epi32(ls1 - 32));
                chunk_sb_64<T>(_mm512_abs_epi8(w64), w64, sc32_64, R, sb * 256 + 64 * p, acc512);
            }
            sb_finish_64<T>(acc512, h2f(b), R, sb, accf);
        }
        row_store<T>(accf, y, ldy, r);
    }
#else
    const __m256i KV = bcast128(reinterpret_cast<const uint8_t*>(tbl::kvalues_iq4nl));
    const __m256i sh04 = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        __m256 accf[T];
        for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * 136;
            const uint32_t shi = rd16(b + 2);
            const uint8_t* sl = b + 4;
            const uint8_t* qs = b + 8;
            __m256i acc[T];
            for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = static_cast<int>(((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((shi >> (2 * ib)) & 3u) << 4));
                const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(bcast128(qs + 16 * ib), sh04), m4);
                const __m256i w = _mm256_shuffle_epi8(KV, nib);
                chunk_sb_scalar<T>(_mm256_abs_epi8(w), w, ls - 32, R, sb * 256 + ib * 32, acc);
            }
            sb_finish<T>(acc, h2f(b), R, sb, accf);
        }
        row_store<T>(accf, y, ldy, r);
    }
#endif
}

// ---------------------------------------------------------------- 32-value blocks with an fp16 scale: IQ4_NL, Q8_0
template <int T, bool NL>
inline void rows_b32(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy, int pf = 0) {
    const Rows<T> R(a);
    const int nb = ncols / 32;
    constexpr int BB = NL ? 18 : 34;
    [[maybe_unused]] const __m256i KV = bcast128(reinterpret_cast<const uint8_t*>(tbl::kvalues_iq4nl));
    [[maybe_unused]] const __m256i sh04 = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    [[maybe_unused]] const __m256i m4 = _mm256_set1_epi8(0x0f);
    auto block = [&](const uint8_t* b, int bi, __m256* acc) {
        __m256i w;
        if constexpr (NL) w = _mm256_shuffle_epi8(KV, _mm256_and_si256(_mm256_srlv_epi32(bcast128(b + 2), sh04), m4));
        else w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2));
        const __m256i g = _mm256_abs_epi8(w);
        const __m256 dw = _mm256_set1_ps(h2f(b));
        for (int tk = 0; tk < T; ++tk) {
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.aq[tk] + bi * 32));
            const __m256i i32 = dpbusd_32(g, _mm256_sign_epi8(av, w));
            acc[tk] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_mul_ps(dw, _mm256_set1_ps(R.ad[tk][bi])), acc[tk]);
        }
    };
#if VX_K_ISA >= 2
    [[maybe_unused]] const __m512i KV512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl::kvalues_iq4nl)));
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        if (pf > 0 && pf < nrows - r) pf_row(row + static_cast<size_t>(pf) * rb, static_cast<size_t>(nb) * BB);
        __m512 acc01[T];
        for (int tk = 0; tk < T; ++tk) acc01[tk] = _mm512_setzero_ps();
        int bi = 0;
        for (; bi + 1 < nb; bi += 2) {
            const uint8_t* b0 = row + static_cast<size_t>(bi) * BB;
            const uint8_t* b1 = b0 + BB;
            __m512i w64;
            if constexpr (NL) {
                const __m256i pair16 = _mm256_set_m128i(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 2)),
                                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 2)));
                w64 = lut64_16(KV512, unpack_nib64(pair16));
            } else {
                w64 = pack256i(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2)),
                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 2)));
            }
            const __m512i g64 = _mm512_abs_epi8(w64);
            const __m512 dw01 = _mm512_insertf32x8(_mm512_zextps256_ps512(_mm256_set1_ps(h2f(b0))),
                                                   _mm256_set1_ps(h2f(b1)), 1);
            for (int tk = 0; tk < T; ++tk) {
                const __m512i av64 = _mm512_loadu_si512(R.aq[tk] + bi * 32);
                const __m512i i32_64 = dpbusd_64_avx512vnni(g64, sign_epi8_512(av64, w64));
                const __m512 ad01 = _mm512_insertf32x8(_mm512_zextps256_ps512(_mm256_set1_ps(R.ad[tk][bi])),
                                                       _mm256_set1_ps(R.ad[tk][bi + 1]), 1);
                acc01[tk] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i32_64), _mm512_mul_ps(dw01, ad01), acc01[tk]);
            }
        }
        __m256 acc0[T], acc1[T];
        for (int tk = 0; tk < T; ++tk) {
            acc0[tk] = _mm512_castps512_ps256(acc01[tk]);
            acc1[tk] = _mm512_extractf32x8_ps(acc01[tk], 1);
        }
        if (bi < nb) block(row + static_cast<size_t>(bi) * BB, bi, acc0);
        for (int tk = 0; tk < T; ++tk) acc0[tk] = _mm256_add_ps(acc0[tk], acc1[tk]);
        row_store<T>(acc0, y, ldy, r);
    }
#else
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        if (pf > 0 && pf < nrows - r) pf_row(row + static_cast<size_t>(pf) * rb, static_cast<size_t>(nb) * BB);
        __m256 acc0[T], acc1[T];
        for (int tk = 0; tk < T; ++tk) acc0[tk] = acc1[tk] = _mm256_setzero_ps();
        int bi = 0;
        for (; bi + 1 < nb; bi += 2) {
            block(row + static_cast<size_t>(bi) * BB, bi, acc0);
            block(row + static_cast<size_t>(bi + 1) * BB, bi + 1, acc1);
        }
        if (bi < nb) block(row + static_cast<size_t>(bi) * BB, bi, acc0);
        for (int tk = 0; tk < T; ++tk) acc0[tk] = _mm256_add_ps(acc0[tk], acc1[tk]);
        row_store<T>(acc0, y, ldy, r);
    }
#endif
}

// ---------------------------------------------------------------- IQ4_NL / Q8_0 row tiles
template <int T, int R, bool NL, int PF>
inline void rows_b32_tile(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy) {
    constexpr int MAXNB = 2560 / 32 + 8;
    constexpr int BB = NL ? 18 : 34;
    const int nb = ncols / 32;
    const Rows<T> Rw(a);
    [[maybe_unused]] const __m256i KV = bcast128(reinterpret_cast<const uint8_t*>(tbl::kvalues_iq4nl));
    [[maybe_unused]] const __m128i m4 = _mm_set1_epi8(0x0f);
#if VX_K_ISA >= 2
    [[maybe_unused]] const __m512i KV512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl::kvalues_iq4nl)));
#endif
    alignas(32) float dwdx[R][T][MAXNB];
    alignas(16) uint16_t h16[MAXNB] = {};
    alignas(32) float dw[MAXNB];
    for (int r0 = 0; r0 < nrows; r0 += R) {
        const int nr = nrows - r0 < R ? nrows - r0 : R;
        const uint8_t* q[R];
        for (int i = 0; i < R; ++i) {
            q[i] = W + static_cast<size_t>(r0 + (i < nr ? i : nr - 1)) * rb;
            for (int b = 0; b < nb; ++b) h16[b] = rd16(q[i] + static_cast<size_t>(b) * BB);
            for (int b = 0; b < nb; b += 8)
                _mm256_store_ps(dw + b, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(h16 + b))));
            for (int tk = 0; tk < T; ++tk) {
                const float* dx = Rw.ad[tk];
                int b = 0;
                for (; b + 8 <= nb; b += 8) _mm256_store_ps(&dwdx[i][tk][b], _mm256_mul_ps(_mm256_load_ps(dw + b), _mm256_loadu_ps(dx + b)));
                for (; b < nb; ++b) dwdx[i][tk][b] = dw[b] * dx[b];
            }
        }
        __m256 acc[R][T];
        for (int i = 0; i < R; ++i)
            for (int tk = 0; tk < T; ++tk) acc[i][tk] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            if constexpr (PF > 0)
                if ((b & 3) == 0)
                    for (int i = 0; i < R; ++i) _mm_prefetch(reinterpret_cast<const char*>(q[i] + static_cast<size_t>(b) * BB + PF), _MM_HINT_T0);
            __m256i xv[T];
            for (int tk = 0; tk < T; ++tk) xv[tk] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Rw.aq[tk] + b * 32));
            int i = 0;
#if VX_K_ISA >= 2
            [[maybe_unused]] __m512i xv512[T];
            if constexpr (R >= 2) {
                for (int tk = 0; tk < T; ++tk) xv512[tk] = _mm512_broadcast_i32x8(xv[tk]);
            }
            for (; i + 1 < R; i += 2) {
                const uint8_t* blk0 = q[i] + static_cast<size_t>(b) * BB + 2;
                const uint8_t* blk1 = q[i + 1] + static_cast<size_t>(b) * BB + 2;
                __m512i w64;
                if constexpr (NL) {
                    const __m256i pair16 = _mm256_set_m128i(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1)),
                                                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0)));
                    w64 = lut64_16(KV512, unpack_nib64(pair16));
                } else {
                    w64 = pack256i(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0)),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1)));
                }
                const __m512i aw64 = _mm512_abs_epi8(w64);
                for (int tk = 0; tk < T; ++tk) {
                    const __m512i d64 = dpbusd_64_avx512vnni(aw64, sign_epi8_512(xv512[tk], w64));
                    const __m256i d0 = _mm512_castsi512_si256(d64);
                    const __m256i d1 = _mm512_extracti32x8_epi32(d64, 1);
                    acc[i][tk] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_broadcast_ss(&dwdx[i][tk][b]), acc[i][tk]);
                    acc[i + 1][tk] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_broadcast_ss(&dwdx[i + 1][tk][b]), acc[i + 1][tk]);
                }
            }
#endif
            for (; i < R; ++i) {
                const uint8_t* blk = q[i] + static_cast<size_t>(b) * BB + 2;
                __m256i w;
                if constexpr (NL) {
                    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
                    w = _mm256_shuffle_epi8(KV, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m4), _mm_and_si128(v, m4)));
                } else {
                    w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
                }
                const __m256i aw = _mm256_abs_epi8(w);
                for (int tk = 0; tk < T; ++tk) {
                    const __m256i d = dpbusd_32(aw, _mm256_sign_epi8(xv[tk], w));
                    acc[i][tk] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_broadcast_ss(&dwdx[i][tk][b]), acc[i][tk]);
                }
            }
        }
        for (int i = 0; i < nr; ++i)
            for (int tk = 0; tk < T; ++tk)
                y[static_cast<size_t>(tk) * static_cast<size_t>(ldy) + static_cast<size_t>(r0 + i)] = hsum8(acc[i][tk]);
    }
}

// ---------------------------------------------------------------- Q2_0: d | qs[16], 64 values, (code - 1) * d
template <int T>
inline void rows_q2_0(const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy, int pf = 0) {
    const Rows<T> R(a);
    const int nb = ncols / 64;
    const __m256i shA = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i shB = _mm256_setr_epi32(2, 2, 2, 2, 6, 6, 6, 6);
    const __m256i m2 = _mm256_set1_epi8(3);
#if VX_K_ISA == 0
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    auto block = [&](const uint8_t* b, int bi, __m256* acc) {
        const __m256i bc = bcast128(b + 2);
        const __m256i A = _mm256_and_si256(_mm256_srlv_epi32(bc, shA), m2);
        const __m256i B = _mm256_and_si256(_mm256_srlv_epi32(bc, shB), m2);
        const __m256 dw = _mm256_set1_ps(h2f(b));
#if VX_K_ISA >= 2
        const __m512i AB64 = pack256i(A, B);
        for (int tk = 0; tk < T; ++tk) {
            const __m512i a01_64 = _mm512_loadu_si512(R.aq[tk] + bi * 64);
            const __m512i d64 = dpbusd_64_avx512vnni(AB64, a01_64);
            const __m256i sum32 = _mm256_add_epi32(_mm512_castsi512_si256(d64), _mm512_extracti32x8_epi32(d64, 1));
            const __m256i i32 = _mm256_sub_epi32(sum32, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.abs_[tk] + bi * 8)));
            acc[tk] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_mul_ps(dw, _mm256_set1_ps(R.ad[tk][bi])), acc[tk]);
        }
#elif VX_K_ISA == 1
        for (int tk = 0; tk < T; ++tk) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.aq[tk] + bi * 64));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.aq[tk] + bi * 64 + 32));
#if defined(_MSC_VER) && !defined(__clang__)
            const __m256i sum32 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), A, a0), B, a1);
#else
            const __m256i sum32 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), A, a0), B, a1);
#endif
            const __m256i i32 = _mm256_sub_epi32(sum32, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.abs_[tk] + bi * 8)));
            acc[tk] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_mul_ps(dw, _mm256_set1_ps(R.ad[tk][bi])), acc[tk]);
        }
#else
        for (int tk = 0; tk < T; ++tk) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.aq[tk] + bi * 64));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.aq[tk] + bi * 64 + 32));
            const __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(A, a0), _mm256_maddubs_epi16(B, a1));
            const __m256i i32 = _mm256_sub_epi32(_mm256_madd_epi16(p, ones16),
                                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R.abs_[tk] + bi * 8)));
            acc[tk] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_mul_ps(dw, _mm256_set1_ps(R.ad[tk][bi])), acc[tk]);
        }
#endif
    };
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * rb;
        if (pf > 0 && pf < nrows - r) pf_row(row + static_cast<size_t>(pf) * rb, static_cast<size_t>(nb) * 18);
        __m256 acc0[T], acc1[T];
        for (int tk = 0; tk < T; ++tk) acc0[tk] = acc1[tk] = _mm256_setzero_ps();
        int bi = 0;
        for (; bi + 1 < nb; bi += 2) {
            block(row + static_cast<size_t>(bi) * 18, bi, acc0);
            block(row + static_cast<size_t>(bi + 1) * 18, bi + 1, acc1);
        }
        if (bi < nb) block(row + static_cast<size_t>(bi) * 18, bi, acc0);
        for (int tk = 0; tk < T; ++tk) acc0[tk] = _mm256_add_ps(acc0[tk], acc1[tk]);
        row_store<T>(acc0, y, ldy, r);
    }
}

// ---------------------------------------------------------------- per-ISA rows_dot_t
template <int T>
inline void rows_dot_t(QType qt, int var, const uint8_t* W, size_t rb, int nrows, int ncols, const ActQ& a, float* y, int ldy, int pf = 0) {
    if (var == kBest) var = best_var(qt);
    switch (qt) {
        case QType::IQ2_XXS: {
            const Rows<T> R(a);
            const int nsb = ncols / 256;
            const uint64_t* G = ::vx::quant::iq2xxs_grid;
            for (int r = 0; r < nrows; ++r) {
                const uint8_t* row = W + static_cast<size_t>(r) * rb;
                __m256 accf[T];
                for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* b = row + static_cast<size_t>(sb) * 66;
                    const uint8_t* qs = b + 2;
#if VX_K_ISA >= 2
                    __m512i acc512[T];
                    for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
                    for (int ib = 0; ib < 8; ib += 2) {
                        const uint8_t* aux0 = qs + 8 * ib;
                        const uint8_t* aux1 = qs + 8 * (ib + 1);
                        const uint32_t a1_0 = rd32(aux0 + 4), a1_1 = rd32(aux1 + 4);
                        const __m256i g0 = merge4_u64(G, aux0[0], aux0[1], aux0[2], aux0[3]);
                        const __m256i g1 = merge4_u64(G, aux1[0], aux1[1], aux1[2], aux1[3]);
                        const uint32_t sw0 = static_cast<uint32_t>(tbl::ksigns_iq2xs[a1_0 & 127]) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[(a1_0 >> 7) & 127]) << 8) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[(a1_0 >> 14) & 127]) << 16) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[(a1_0 >> 21) & 127]) << 24);
                        const uint32_t sw1 = static_cast<uint32_t>(tbl::ksigns_iq2xs[a1_1 & 127]) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[(a1_1 >> 7) & 127]) << 8) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[(a1_1 >> 14) & 127]) << 16) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[(a1_1 >> 21) & 127]) << 24);
                        const __mmask64 km = static_cast<__mmask64>((static_cast<uint64_t>(sw1) << 32) | sw0);
                        chunk_sb_scalar_mask64<T>(pack256i(g0, g1), km,
                                                  2 * static_cast<int>(a1_0 >> 28) + 1,
                                                  2 * static_cast<int>(a1_1 >> 28) + 1,
                                                  R, sb * 256 + ib * 32, acc512);
                    }
                    sb_finish_64<T>(acc512, h2f(b) * 0.125f, R, sb, accf);
#else
                    __m256i acc[T];
                    for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint8_t* aux8 = qs + 8 * ib;
                        const uint32_t a1 = rd32(qs + 8 * ib + 4);
                        const __m256i g = merge4_u64(G, aux8[0], aux8[1], aux8[2], aux8[3]);
                        const uint32_t sw = static_cast<uint32_t>(tbl::ksigns_iq2xs[a1 & 127]) |
                                            (static_cast<uint32_t>(tbl::ksigns_iq2xs[(a1 >> 7) & 127]) << 8) |
                                            (static_cast<uint32_t>(tbl::ksigns_iq2xs[(a1 >> 14) & 127]) << 16) |
                                            (static_cast<uint32_t>(tbl::ksigns_iq2xs[(a1 >> 21) & 127]) << 24);
                        const int sc = 2 * static_cast<int>(a1 >> 28) + 1;
                        chunk_sb_scalar<T>(g, sgn_vec(sw), sc, R, sb * 256 + ib * 32, acc);
                    }
                    sb_finish<T>(acc, h2f(b) * 0.125f, R, sb, accf);
#endif
                }
                row_store<T>(accf, y, ldy, r);
            }
            break;
        }
        case QType::IQ2_XS: {
            const Rows<T> R(a);
            const int nsb = ncols / 256;
            const uint64_t* G = ::vx::quant::iq2xs_grid;
            for (int r = 0; r < nrows; ++r) {
                const uint8_t* row = W + static_cast<size_t>(r) * rb;
                __m256 accf[T];
                for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* b = row + static_cast<size_t>(sb) * 74;
                    const uint8_t* q8 = b + 2;
                    const uint8_t* scl = b + 66;
#if VX_K_ISA >= 2
                    __m512i acc512[T];
                    for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
                    for (int ib = 0; ib < 8; ib += 2) {
                        const uint64_t qw0 = rd64(q8 + 8 * ib), qw1 = rd64(q8 + 8 * (ib + 1));
                        const uint32_t q00 = static_cast<uint32_t>(qw0 & 0xffff), q01 = static_cast<uint32_t>((qw0 >> 16) & 0xffff),
                                       q02 = static_cast<uint32_t>((qw0 >> 32) & 0xffff), q03 = static_cast<uint32_t>(qw0 >> 48);
                        const uint32_t q10 = static_cast<uint32_t>(qw1 & 0xffff), q11 = static_cast<uint32_t>((qw1 >> 16) & 0xffff),
                                       q12 = static_cast<uint32_t>((qw1 >> 32) & 0xffff), q13 = static_cast<uint32_t>(qw1 >> 48);
                        const __m256i g0 = merge4_u64(G, q00 & 511, q01 & 511, q02 & 511, q03 & 511);
                        const __m256i g1 = merge4_u64(G, q10 & 511, q11 & 511, q12 & 511, q13 & 511);
                        const uint32_t sw0 = static_cast<uint32_t>(tbl::ksigns_iq2xs[q00 >> 9]) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[q01 >> 9]) << 8) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[q02 >> 9]) << 16) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[q03 >> 9]) << 24);
                        const uint32_t sw1 = static_cast<uint32_t>(tbl::ksigns_iq2xs[q10 >> 9]) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[q11 >> 9]) << 8) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[q12 >> 9]) << 16) |
                                             (static_cast<uint32_t>(tbl::ksigns_iq2xs[q13 >> 9]) << 24);
                        const __m256i sc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSc2.t[scl[ib]].v));
                        const __m256i sc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSc2.t[scl[ib + 1]].v));
                        const __mmask64 km = static_cast<__mmask64>((static_cast<uint64_t>(sw1) << 32) | sw0);
                        chunk_sb_mask64<T>(pack256i(g0, g1), km, _mm512_srai_epi32(pack256i(sc0, sc1), 16),
                                           R, sb * 256 + ib * 32, acc512);
                    }
                    sb_finish_64<T>(acc512, h2f(b) * 0.125f, R, sb, accf);
#else
                    __m256i acc[T];
                    for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint64_t qw = rd64(q8 + 8 * ib);
                        const uint32_t q0 = static_cast<uint32_t>(qw & 0xffff), q1 = static_cast<uint32_t>((qw >> 16) & 0xffff),
                                       q2 = static_cast<uint32_t>((qw >> 32) & 0xffff), q3 = static_cast<uint32_t>(qw >> 48);
                        const __m256i g = merge4_u64(G, q0 & 511, q1 & 511, q2 & 511, q3 & 511);
                        const uint32_t sw = static_cast<uint32_t>(tbl::ksigns_iq2xs[q0 >> 9]) |
                                            (static_cast<uint32_t>(tbl::ksigns_iq2xs[q1 >> 9]) << 8) |
                                            (static_cast<uint32_t>(tbl::ksigns_iq2xs[q2 >> 9]) << 16) |
                                            (static_cast<uint32_t>(tbl::ksigns_iq2xs[q3 >> 9]) << 24);
                        const __m256i sc = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSc2.t[scl[ib]].v));
                        chunk_sb<T>(g, sgn_vec(sw), sc, R, sb * 256 + ib * 32, acc);
                    }
                    sb_finish<T>(acc, h2f(b) * 0.125f, R, sb, accf);
#endif
                }
                row_store<T>(accf, y, ldy, r);
            }
            break;
        }
        case QType::IQ3_XXS:
            if (var == kV1Gather) rows_iq3xxs<T, true>(W, rb, nrows, ncols, a, y, ldy);
            else if (var == kV1) rows_iq3xxs<T, false>(W, rb, nrows, ncols, a, y, ldy);
            else if (var == kV2Set) rows_iq3xxs_v2<T, false>(W, rb, nrows, ncols, a, y, ldy);
            else if (var == kV3) rows_iq3xxs_v2<T, true, true>(W, rb, nrows, ncols, a, y, ldy);
            else rows_iq3xxs_v2<T, true>(W, rb, nrows, ncols, a, y, ldy);
            break;
        case QType::IQ3_S:
            if (var == kV1Gather) rows_iq3s<T, true>(W, rb, nrows, ncols, a, y, ldy);
            else if (var == kV1) rows_iq3s<T, false>(W, rb, nrows, ncols, a, y, ldy);
            else if (var == kV2Set) rows_iq3s_v2<T, false>(W, rb, nrows, ncols, a, y, ldy);
            else if (var == kV3) rows_iq3s_v2<T, false, true>(W, rb, nrows, ncols, a, y, ldy);
            else rows_iq3s_v2<T>(W, rb, nrows, ncols, a, y, ldy);
            break;
        case QType::IQ2_S:
            if (var == kV1Gather) rows_iq2s<T, true>(W, rb, nrows, ncols, a, y, ldy);
            else if (var == kV1) rows_iq2s<T, false>(W, rb, nrows, ncols, a, y, ldy);
            else if (var == kV2Set) rows_iq2s_v2<T, false>(W, rb, nrows, ncols, a, y, ldy);
            else rows_iq2s_v2<T>(W, rb, nrows, ncols, a, y, ldy);
            break;
        case QType::IQ4_XS: rows_iq4xs<T>(W, rb, nrows, ncols, a, y, ldy); break;
        case QType::IQ4_NL:
        case QType::Q8_0: {
            const bool nl = qt == QType::IQ4_NL;
            constexpr int RT = T <= 2 ? 4 : T <= 4 ? 2 : 1;
            const bool can_tile = (ncols / 32) <= 88;
            if (can_tile && var == kDsTile) nl ? rows_b32_tile<T, RT, true, 0>(W, rb, nrows, ncols, a, y, ldy) : rows_b32_tile<T, RT, false, 0>(W, rb, nrows, ncols, a, y, ldy);
            else if (can_tile && var == kDsTilePf) nl ? rows_b32_tile<T, RT, true, 1024>(W, rb, nrows, ncols, a, y, ldy) : rows_b32_tile<T, RT, false, 1024>(W, rb, nrows, ncols, a, y, ldy);
            else nl ? rows_b32<T, true>(W, rb, nrows, ncols, a, y, ldy, pf) : rows_b32<T, false>(W, rb, nrows, ncols, a, y, ldy, pf);
            break;
        }
        case QType::Q2_0: rows_q2_0<T>(W, rb, nrows, ncols, a, y, ldy, pf); break;
        case QType::NL3_32:
        case QType::NL3_16:
        case QType::NL3_8: {
            if (ncols != 2560 || nrows <= 0 || (nrows & 3) != 0) std::abort();
            const Rows<T> R(a);
            const int nsb = ncols / 256;
            const int type = static_cast<int>(qt);
            const __m256i lut_abs = type == 51
                ? _mm256_setr_epi8(108, 68, 38, 12, 12, 38, 68, 108, 0, 0, 0, 0, 0, 0, 0, 0,
                                   108, 68, 38, 12, 12, 38, 68, 108, 0, 0, 0, 0, 0, 0, 0, 0)
                : type == 52
                ? _mm256_setr_epi8(113, 72, 41, 13, 13, 41, 72, 113, 0, 0, 0, 0, 0, 0, 0, 0,
                                   113, 72, 41, 13, 13, 41, 72, 113, 0, 0, 0, 0, 0, 0, 0, 0)
                : _mm256_setr_epi8(115, 75, 43, 14, 14, 43, 75, 115, 0, 0, 0, 0, 0, 0, 0, 0,
                                   115, 75, 43, 14, 14, 43, 75, 115, 0, 0, 0, 0, 0, 0, 0, 0);
            const __m256i shuf_nib = _mm256_setr_epi8(
                0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15,
                0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
            const __m256i m3 = _mm256_set1_epi8(3), m4 = _mm256_set1_epi8(4), m1 = _mm256_set1_epi8(1);
#if VX_K_ISA >= 2
            const __m512i lut_abs512 = _mm512_broadcast_i32x8(lut_abs);
#endif
            auto dec_nl3 = [&](const uint8_t* pL_base, const uint8_t* pH_base, int pH_stride, int ib,
                               __m256i& codes_out, __m256i& s_out) {
                const uint8_t* pL = pL_base + ib * 16;
                const uint8_t* pH = pH_base + ib * pH_stride;
                const uint32_t L0 = rd32(pL), L1 = rd32(pL + 4), H = rd32(pH);
                const uint64_t q0 = static_cast<uint64_t>(L0) | (static_cast<uint64_t>(L0 >> 4) << 32);
                const uint64_t q1 = static_cast<uint64_t>(L0 >> 2) | (static_cast<uint64_t>(L0 >> 6) << 32);
                const uint64_t q2 = static_cast<uint64_t>(L1) | (static_cast<uint64_t>(L1 >> 4) << 32);
                const uint64_t q3 = static_cast<uint64_t>(L1 >> 2) | (static_cast<uint64_t>(L1 >> 6) << 32);
                const __m256i q_vec = _mm256_setr_epi64x(static_cast<long long>(q0), static_cast<long long>(q1),
                                                         static_cast<long long>(q2), static_cast<long long>(q3));
                const __m256i vl = _mm256_and_si256(_mm256_shuffle_epi8(q_vec, shuf_nib), m3);
                const uint64_t h0 = static_cast<uint64_t>(H << 2) | (static_cast<uint64_t>(H >> 2) << 32);
                const uint64_t h1 = static_cast<uint64_t>(H << 1) | (static_cast<uint64_t>(H >> 3) << 32);
                const uint64_t h2 = static_cast<uint64_t>(H) | (static_cast<uint64_t>(H >> 4) << 32);
                const uint64_t h3 = static_cast<uint64_t>(H >> 1) | (static_cast<uint64_t>(H >> 5) << 32);
                const __m256i h_vec = _mm256_setr_epi64x(static_cast<long long>(h0), static_cast<long long>(h1),
                                                         static_cast<long long>(h2), static_cast<long long>(h3));
                const __m256i vh = _mm256_and_si256(_mm256_shuffle_epi8(h_vec, shuf_nib), m4);
                codes_out = _mm256_or_si256(vl, vh);
                s_out = _mm256_sub_epi8(_mm256_srli_epi16(vh, 1), m1);
            };
            static constexpr int kJMap[5] = {0, 3, 1, 4, 2};
            for (int r = 0; r < nrows; ++r) {
                const uint8_t* gb = W + (static_cast<size_t>(r >> 2) * 4) * rb;
                const int i = r & 3;
                const uint8_t* cc = gb + 3920;
                __m256 accf[T];
                for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const int j = kJMap[sb >> 1];
                    const int t_hi = (sb & 1) << 3;
                    const uint8_t* dp = gb + 3840 + i * 20 + (sb & 1) * 10 + 2 * j;
                    const uint8_t* pL_base = gb + ((i * 3 + (j >> 1)) * 16 + t_hi) * 16 + ((j & 1) * 8);
                    const int oH = 40 + 4 * j;
                    const uint8_t* pH_base = oH < 48 ? gb + ((i * 3 + 2) * 16 + t_hi) * 16 + (oH & 15)
                                           : oH < 56 ? gb + 3072 + i * 128 + 8 * t_hi + (oH - 48)
                                                     : gb + 3584 + i * 64 + 4 * t_hi;
                    const int pH_stride = oH < 48 ? 16 : oH < 56 ? 8 : 4;
#if VX_K_ISA >= 2
                    __m512i acc512[T];
                    for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
                    for (int ib = 0; ib < 8; ib += 2) {
                        __m256i c0v, s0v, c1v, s1v;
                        dec_nl3(pL_base, pH_base, pH_stride, ib, c0v, s0v);
                        dec_nl3(pL_base, pH_base, pH_stride, ib + 1, c1v, s1v);
                        const __m512i g64 = lut64_16(lut_abs512, pack256i(c0v, c1v));
                        const __m512i s64 = pack256i(s0v, s1v);
                        const int t0 = t_hi | ib, t1 = t_hi | (ib + 1);
                        if (type == 51) {
                            const uint8_t mb = cc[i * 40 + (4 * (sb & 1) + (ib >> 1)) * 5 + j];
                            const int m0 = 1 + 2 * (mb & 15), m1v = 1 + 2 * (mb >> 4);
                            chunk_sb_64<T>(g64, s64, pack256i(_mm256_set1_epi32(m0), _mm256_set1_epi32(m1v)),
                                           R, sb * 256 + ib * 32, acc512);
                        } else if (type == 52) {
                            const uint8_t mb0 = cc[i * 80 + 5 * t0 + j], mb1 = cc[i * 80 + 5 * t1 + j];
                            const int a0 = 1 + 2 * (mb0 & 15), a1 = 1 + 2 * (mb0 >> 4);
                            const int b0 = 1 + 2 * (mb1 & 15), b1 = 1 + 2 * (mb1 >> 4);
                            const __m512i sc32_64 = _mm512_setr_epi32(a0, a0, a0, a0, a1, a1, a1, a1,
                                                                      b0, b0, b0, b0, b1, b1, b1, b1);
                            chunk_sb_64<T>(g64, s64, sc32_64, R, sb * 256 + ib * 32, acc512);
                        } else {
                            const uint8_t m00 = cc[i * 160 + 10 * t0 + 2 * j], m01 = cc[i * 160 + 10 * t0 + 2 * j + 1];
                            const uint8_t m10 = cc[i * 160 + 10 * t1 + 2 * j], m11 = cc[i * 160 + 10 * t1 + 2 * j + 1];
                            const int a0 = 1 + 2 * (m00 & 15), a1 = 1 + 2 * (m00 >> 4), a2 = 1 + 2 * (m01 & 15), a3 = 1 + 2 * (m01 >> 4);
                            const int b0 = 1 + 2 * (m10 & 15), b1 = 1 + 2 * (m10 >> 4), b2 = 1 + 2 * (m11 & 15), b3 = 1 + 2 * (m11 >> 4);
                            const __m512i sc32_64 = _mm512_setr_epi32(a0, a0, a1, a1, a2, a2, a3, a3,
                                                                      b0, b0, b1, b1, b2, b2, b3, b3);
                            chunk_sb_64<T>(g64, s64, sc32_64, R, sb * 256 + ib * 32, acc512);
                        }
                    }
                    sb_finish_64<T>(acc512, h2f(dp) * (1.0f / 127.0f), R, sb, accf);
#else
                    __m256i acc[T];
                    for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
                    for (int ib = 0; ib < 8; ++ib) {
                        __m256i codes, s;
                        dec_nl3(pL_base, pH_base, pH_stride, ib, codes, s);
                        const __m256i g = _mm256_shuffle_epi8(lut_abs, codes);
                        const int t_sub = t_hi | ib;
                        if (type == 51) {
                            const uint8_t mb = cc[i * 40 + (4 * (sb & 1) + (ib >> 1)) * 5 + j];
                            const int m0 = 1 + 2 * ((ib & 1) ? (mb >> 4) : (mb & 15));
                            chunk_sb_scalar<T>(g, s, m0, R, sb * 256 + ib * 32, acc);
                        } else if (type == 52) {
                            const uint8_t mb = cc[i * 80 + 5 * t_sub + j];
                            const int m0 = 1 + 2 * (mb & 15), m1v = 1 + 2 * (mb >> 4);
                            const int p0 = m0 | (m0 << 16), p1 = m1v | (m1v << 16);
                            const __m256i sc = _mm256_setr_epi32(p0, p0, p0, p0, p1, p1, p1, p1);
                            chunk_sb<T>(g, s, sc, R, sb * 256 + ib * 32, acc);
                        } else {
                            const uint8_t mb0 = cc[i * 160 + 10 * t_sub + 2 * j], mb1 = cc[i * 160 + 10 * t_sub + 2 * j + 1];
                            const int m0 = 1 + 2 * (mb0 & 15), m1v = 1 + 2 * (mb0 >> 4);
                            const int m2 = 1 + 2 * (mb1 & 15), m3v = 1 + 2 * (mb1 >> 4);
                            const int p0 = m0 | (m0 << 16), p1 = m1v | (m1v << 16), p2 = m2 | (m2 << 16), p3 = m3v | (m3v << 16);
                            const __m256i sc = _mm256_setr_epi32(p0, p0, p1, p1, p2, p2, p3, p3);
                            chunk_sb<T>(g, s, sc, R, sb * 256 + ib * 32, acc);
                        }
                    }
                    sb_finish<T>(acc, h2f(dp) * (1.0f / 127.0f), R, sb, accf);
#endif
                }
                row_store<T>(accf, y, ldy, r);
            }
            break;
        }
        case QType::NL4_32:
        case QType::NL4_16: {
            if (ncols != 2560 || nrows <= 0 || (nrows & 3) != 0) std::abort();
            const Rows<T> R(a);
            const int nsb = ncols / 256;
            const int type = static_cast<int>(qt);
            const __m256i lut_abs = _mm256_setr_epi8(
                127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113,
                127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113);
            const __m256i lut_sgn = _mm256_setr_epi8(
                -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1,
                -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1);
            const __m128i m0f = _mm_set1_epi8(0x0f);
#if VX_K_ISA >= 2
            const __m512i lut_abs512 = _mm512_broadcast_i32x8(lut_abs);
#endif
            auto dec_nl4 = [&](const uint8_t* pW_base, int ib, __m256i& codes_out, __m256i& s_out) {
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pW_base + ib * 16));
                const __m128i lo = _mm_and_si128(raw16, m0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), m0f);
                codes_out = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                s_out = _mm256_shuffle_epi8(lut_sgn, codes_out);
            };
            static constexpr int kJMap[5] = {0, 3, 1, 4, 2};
            for (int r = 0; r < nrows; ++r) {
                const uint8_t* gb = W + (static_cast<size_t>(r >> 2) * 4) * rb;
                const int i = r & 3;
                const uint8_t* cc = gb + 5200;
                __m256 accf[T];
                for (int tk = 0; tk < T; ++tk) accf[tk] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const int j = kJMap[sb >> 1];
                    const int t_hi = (sb & 1) << 3;
                    const uint8_t* dp = gb + 5120 + i * 20 + (sb & 1) * 10 + 2 * j;
                    const uint8_t* pW_base = gb + ((i * 5 + j) * 16 + t_hi) * 16;
#if VX_K_ISA >= 2
                    __m512i acc512[T];
                    for (int tk = 0; tk < T; ++tk) acc512[tk] = _mm512_setzero_si512();
                    for (int ib = 0; ib < 8; ib += 2) {
                        __m256i c0v, s0v, c1v, s1v;
                        dec_nl4(pW_base, ib, c0v, s0v);
                        dec_nl4(pW_base, ib + 1, c1v, s1v);
                        const __m512i g64 = lut64_16(lut_abs512, pack256i(c0v, c1v));
                        const __m512i s64 = pack256i(s0v, s1v);
                        const int t0 = t_hi | ib, t1 = t_hi | (ib + 1);
                        if (type == 56) {
                            const uint8_t mb = cc[i * 40 + (4 * (sb & 1) + (ib >> 1)) * 5 + j];
                            const int m0 = 1 + 2 * (mb & 15), m1v = 1 + 2 * (mb >> 4);
                            chunk_sb_64<T>(g64, s64, pack256i(_mm256_set1_epi32(m0), _mm256_set1_epi32(m1v)),
                                           R, sb * 256 + ib * 32, acc512);
                        } else {
                            const uint8_t mb0 = cc[i * 80 + 5 * t0 + j], mb1 = cc[i * 80 + 5 * t1 + j];
                            const int a0 = 1 + 2 * (mb0 & 15), a1 = 1 + 2 * (mb0 >> 4);
                            const int b0 = 1 + 2 * (mb1 & 15), b1 = 1 + 2 * (mb1 >> 4);
                            const __m512i sc32_64 = _mm512_setr_epi32(a0, a0, a0, a0, a1, a1, a1, a1,
                                                                      b0, b0, b0, b0, b1, b1, b1, b1);
                            chunk_sb_64<T>(g64, s64, sc32_64, R, sb * 256 + ib * 32, acc512);
                        }
                    }
                    sb_finish_64<T>(acc512, h2f(dp) * (1.0f / 127.0f), R, sb, accf);
#else
                    __m256i acc[T];
                    for (int tk = 0; tk < T; ++tk) acc[tk] = _mm256_setzero_si256();
                    for (int ib = 0; ib < 8; ++ib) {
                        __m256i codes, s;
                        dec_nl4(pW_base, ib, codes, s);
                        const __m256i g = _mm256_shuffle_epi8(lut_abs, codes);
                        const int t_sub = t_hi | ib;
                        if (type == 56) {
                            const uint8_t mb = cc[i * 40 + (4 * (sb & 1) + (ib >> 1)) * 5 + j];
                            const int m0 = 1 + 2 * ((ib & 1) ? (mb >> 4) : (mb & 15));
                            chunk_sb_scalar<T>(g, s, m0, R, sb * 256 + ib * 32, acc);
                        } else {
                            const uint8_t mb = cc[i * 80 + 5 * t_sub + j];
                            const int m0 = 1 + 2 * (mb & 15), m1v = 1 + 2 * (mb >> 4);
                            const int p0 = m0 | (m0 << 16), p1 = m1v | (m1v << 16);
                            const __m256i sc = _mm256_setr_epi32(p0, p0, p0, p0, p1, p1, p1, p1);
                            chunk_sb<T>(g, s, sc, R, sb * 256 + ib * 32, acc);
                        }
                    }
                    sb_finish<T>(acc, h2f(dp) * (1.0f / 127.0f), R, sb, accf);
#endif
                }
                row_store<T>(accf, y, ldy, r);
            }
            break;
        }
        default: std::abort();
    }
}

}  // namespace vx::cpu::avx2::VX_K_NS

#endif  // VX_OFFLOAD_E2CPU_VX_KERNELS_AVX2_HPP_ / VX_K_ISA
