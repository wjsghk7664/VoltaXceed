#include "kern/cpu_fitq2_avx2.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "core/error.h"
#include "fitq/fitq2_codec.h"
#include "platform/platform.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define VX_FQ2_X86 1
#if defined(__GNUC__) || defined(__clang__)
#define VX_FQ2_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define VX_FQ2_AVX2_TARGET
#endif
#else
#define VX_FQ2_X86 0
#define VX_FQ2_AVX2_TARGET
#endif

namespace vx::dense_fitq2_cpu {
namespace {

using vx::fitq2::Fitq2Code;
using vx::fitq2::Fitq2CodeSpec;
using vx::fitq2::Fitq2Family;

inline void cpu_spin_pause() noexcept {
#if VX_FQ2_X86
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}

inline int resolve_b_a8(int K, int manifest_block_size) noexcept {
  if (K <= 0) return 128;
  const int64_t b = vx::fitq2::effective_a8_block_size(static_cast<int64_t>(K), manifest_block_size);
  return static_cast<int>(b > 0 ? b : K);
}

inline float f16_bits_to_f32_host(uint16_t bits) noexcept {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exp = (bits >> 10) & 0x1Fu;
  const uint32_t mant = bits & 0x03FFu;
  uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline void fwht_inplace_f32_scalar(float* data, int n, int b) {
  if (b <= 1) return;
  const float inv_s = 1.0f / std::sqrt(static_cast<float>(b));
  for (int blk = 0; blk < n; blk += b) {
    float* p = data + blk;
    for (int h = 1; h < b; h <<= 1) {
      const int step = h << 1;
      for (int i = 0; i < b; i += step) {
        for (int j = 0; j < h; ++j) {
          const float a = p[i + j];
          const float c = p[i + j + h];
          p[i + j] = a + c;
          p[i + j + h] = a - c;
        }
      }
    }
    for (int i = 0; i < b; ++i) p[i] *= inv_s;
  }
}

#if VX_FQ2_X86
VX_FQ2_AVX2_TARGET inline __m256 fwht8_reg_avx2(__m256 v) {
  const __m256 sign1 = _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f);
  v = _mm256_add_ps(_mm256_mul_ps(v, sign1), _mm256_permute_ps(v, 0xB1));
  const __m256 sign2 = _mm256_setr_ps(1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f);
  v = _mm256_add_ps(_mm256_mul_ps(v, sign2), _mm256_permute_ps(v, 0x4E));
  const __m256 swapped = _mm256_permute2f128_ps(v, v, 0x01);
  const __m256 sign4 = _mm256_setr_ps(1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f);
  return _mm256_add_ps(_mm256_mul_ps(v, sign4), swapped);
}

VX_FQ2_AVX2_TARGET inline __m256 apply_signs8_avx2(__m256 v, const uint32_t* signs, int idx0) {
  if (!signs) return v;
  const uint32_t byte8 = (signs[idx0 >> 5] >> (idx0 & 31)) & 0xFFu;
  const __m256i m = _mm256_set1_epi32(static_cast<int>(byte8));
  const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const __m256i cmp = _mm256_cmpeq_epi32(_mm256_and_si256(m, bit), bit);
  const __m256 sbit = _mm256_castsi256_ps(_mm256_slli_epi32(cmp, 31));
  return _mm256_xor_ps(v, sbit);
}

VX_FQ2_AVX2_TARGET void fwht_inplace_f32_avx2(float* data, int n, int b) {
  if (b <= 1) return;
  if (b < 8) {
    fwht_inplace_f32_scalar(data, n, b);
    return;
  }
  const float inv_s = 1.0f / std::sqrt(static_cast<float>(b));
  const __m256 vinv = _mm256_set1_ps(inv_s);
  for (int blk = 0; blk < n; blk += b) {
    float* p = data + blk;
    for (int i = 0; i < b; i += 8) {
      _mm256_storeu_ps(p + i, fwht8_reg_avx2(_mm256_loadu_ps(p + i)));
    }
    for (int h = 8; h < b; h <<= 1) {
      const int step = h << 1;
      for (int i = 0; i < b; i += step) {
        for (int j = 0; j < h; j += 8) {
          const __m256 a = _mm256_loadu_ps(p + i + j);
          const __m256 c = _mm256_loadu_ps(p + i + j + h);
          _mm256_storeu_ps(p + i + j, _mm256_add_ps(a, c));
          _mm256_storeu_ps(p + i + j + h, _mm256_sub_ps(a, c));
        }
      }
    }
    for (int i = 0; i < b; i += 8) {
      _mm256_storeu_ps(p + i, _mm256_mul_ps(_mm256_loadu_ps(p + i), vinv));
    }
  }
}

VX_FQ2_AVX2_TARGET inline int32_t hsum_epi32_avx2(__m256i v) {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  return _mm_cvtsi128_si32(s);
}

VX_FQ2_AVX2_TARGET inline float hmax_ps_avx2(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

// Quantize one Block-`b_a8` of rotated floats into `int8` with ties-to-even rounding + `1e-8f` floor.
VX_FQ2_AVX2_TARGET void quantize_a8_blocks_avx2(const float* x, int n_blks, int b_a8,
                                                int8_t* a_out, float* sc_out,
                                                int32_t* sum_out, float* wsum_out) {
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256 vmin = _mm256_set1_ps(-127.0f);
  const __m256 vmax = _mm256_set1_ps(127.0f);
  double wsum = 0.0;

  for (int blk = 0; blk < n_blks; ++blk) {
    const float* xb = x + static_cast<size_t>(blk) * static_cast<size_t>(b_a8);
    int8_t* ab = a_out + static_cast<size_t>(blk) * static_cast<size_t>(b_a8);
    __m256 vmx = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= b_a8; i += 8) {
      vmx = _mm256_max_ps(vmx, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i)));
    }
    float amax = hmax_ps_avx2(vmx);
    for (; i < b_a8; ++i) amax = std::max(amax, std::fabs(xb[i]));
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    const float sc = amax / 127.0f;
    sc_out[blk] = sc;

    const __m256 vinv = _mm256_set1_ps(s_inv);
    __m256i vsum = _mm256_setzero_si256();
    i = 0;
    for (; i + 32 <= b_a8; i += 32) {
      const __m256 r0 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_round_ps(
          _mm256_mul_ps(_mm256_loadu_ps(xb + i + 0), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
      const __m256 r1 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_round_ps(
          _mm256_mul_ps(_mm256_loadu_ps(xb + i + 8), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
      const __m256 r2 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_round_ps(
          _mm256_mul_ps(_mm256_loadu_ps(xb + i + 16), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
      const __m256 r3 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_round_ps(
          _mm256_mul_ps(_mm256_loadu_ps(xb + i + 24), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
      const __m256i q0 = _mm256_cvtps_epi32(r0);
      const __m256i q1 = _mm256_cvtps_epi32(r1);
      const __m256i q2 = _mm256_cvtps_epi32(r2);
      const __m256i q3 = _mm256_cvtps_epi32(r3);
      vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
      const __m256i s16_0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
      const __m256i s16_1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
      const __m256i s8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(s16_0, s16_1), 0xD8);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(ab + i), s8);
    }
    for (; i + 8 <= b_a8; i += 8) {
      __m256 r = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + i), vinv),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      r = _mm256_min_ps(vmax, _mm256_max_ps(vmin, r));
      const __m256i qi = _mm256_cvtps_epi32(r);
      vsum = _mm256_add_epi32(vsum, qi);
      alignas(32) int32_t qbuf[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(qbuf), qi);
      for (int k = 0; k < 8; ++k) ab[i + k] = static_cast<int8_t>(qbuf[k]);
    }
    int32_t bsum = hsum_epi32_avx2(vsum);
    for (; i < b_a8; ++i) {
      float r = std::nearbyintf(xb[i] * s_inv);
      if (r < -127.0f) r = -127.0f;
      if (r > 127.0f) r = 127.0f;
      const int8_t q = static_cast<int8_t>(static_cast<int>(r));
      ab[i] = q;
      bsum += static_cast<int32_t>(q);
    }
    if (sum_out) sum_out[blk] = bsum;
    wsum += static_cast<double>(sc) * static_cast<double>(bsum);
  }
  if (wsum_out) *wsum_out = static_cast<float>(wsum);
}

// ============================================================================
// 8-Way AVX2 SIMD Parallel FITQ 2.0 Ring Decoder + Fused Dot Product
// ============================================================================
// For all 10 `V == 4` codes (`fq1p75..fq6`), a full 256-weight (16x16) tile has `ns = 64` steps
// = `8` groups of `8` steps (`g = 0..7`). One 256-bit YMM register holds 8 consecutive steps
// = 32 bytes = EXACTLY 2 contiguous 16-byte rows (`row 2*g` in lo128, `row 2*g+1` in hi128),
// requiring ZERO transpose!
// For all 12 codes with `q_max <= 127` (`fq0p5..fq4p5`, max `q = 57`), `2 * 57 * 127 = 14,478 <= 32,767`,
// so `_mm256_maddubs_epi16(vq, vx2)` is 100% overflow-free and saturation-free!

struct V4GroupPlan {
  int base = 0;
  int idx_hi[8] = {};
  int idx_lo[8] = {};
  int sh_l[8] = {};
  int sh_r[8] = {};
};

template <Fitq2Code CODE, int G>
constexpr V4GroupPlan make_v4_group_plan() {
  constexpr Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(CODE);
  constexpr int kS_c = sp.kS_c;
  constexpr int L = sp.L;
  constexpr int w_c = vx::fitq2::ring_word_counts(64, sp).w_c;
  constexpr int B = 64 * kS_c;
  static_assert(sp.V == 4 && B == 32 * w_c && w_c >= 4, "V==4 full tile invariant");

  V4GroupPlan p{};
  if constexpr (G == 0) {
    p.base = 0;
    for (int i = 0; i < 8; ++i) {
      int s0 = ((i + 1) * kS_c - L) % B;
      if (s0 < 0) s0 += B;
      const int j = s0 >> 5;
      const int off = s0 & 31;
      const int j_lo = (j + 1 == w_c) ? 0 : (j + 1);
      auto map0 = [](int idx) constexpr -> int {
        return (idx == w_c - 1) ? 0 : (idx + 1);
      };
      p.sh_l[i] = off;
      p.sh_r[i] = (L == 24 && off <= 8) ? 32 : (32 - off);
      p.idx_hi[i] = map0(j);
      p.idx_lo[i] = (p.sh_r[i] >= 32) ? p.idx_hi[i] : map0(j_lo);
    }
  } else {
    const int s0_first = ((8 * G + 1) * kS_c - L) % B;
    const int j_min = s0_first >> 5;
    p.base = (j_min <= w_c - 4) ? j_min : (w_c - 4);
    for (int i = 0; i < 8; ++i) {
      const int t = 8 * G + i;
      int s0 = ((t + 1) * kS_c - L) % B;
      if (s0 < 0) s0 += B;
      const int j = s0 >> 5;
      const int off = s0 & 31;
      const int j_lo = (j + 1 == w_c) ? 0 : (j + 1);
      p.sh_l[i] = off;
      p.sh_r[i] = (L == 24 && off <= 8) ? 32 : (32 - off);
      p.idx_hi[i] = j - p.base;
      p.idx_lo[i] = (p.sh_r[i] >= 32) ? p.idx_hi[i] : (j_lo - p.base);
    }
  }
  return p;
}

template <Fitq2Code CODE, int G>
constexpr bool validate_v4_group_plan() {
  constexpr Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(CODE);
  constexpr int w_c = vx::fitq2::ring_word_counts(64, sp).w_c;
  constexpr V4GroupPlan p = make_v4_group_plan<CODE, G>();
  if (p.base < 0 || p.base + 4 > w_c) return false;
  for (int i = 0; i < 8; ++i) {
    if (p.idx_hi[i] < 0 || p.idx_hi[i] > 3) return false;
    if (p.idx_lo[i] < 0 || p.idx_lo[i] > 3) return false;
    if (p.sh_l[i] < 0 || p.sh_l[i] > 31) return false;
    if (p.sh_r[i] < 1 || p.sh_r[i] > 32) return false;
  }
  return true;
}

template <Fitq2Code CODE, int G>
VX_FQ2_AVX2_TARGET inline __m256i decode_8steps_v4_avx2(
    const uint32_t* words, const uint32_t* wf,
    const __m256i vK0, const __m256i vK1, const __m256i v0F) {
  constexpr Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(CODE);
  constexpr int w_c = vx::fitq2::ring_word_counts(64, sp).w_c;
  constexpr V4GroupPlan P = make_v4_group_plan<CODE, G>();
  static_assert(validate_v4_group_plan<CODE, G>(), "V4GroupPlan out of bounds");

  __m128i v4;
  if constexpr (G == 0) {
    v4 = _mm_setr_epi32(static_cast<int>(words[w_c - 1]),
                        static_cast<int>(words[0]),
                        static_cast<int>(words[1]),
                        static_cast<int>(words[2]));
  } else {
    v4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(words + P.base));
  }
  const __m256i vw = _mm256_broadcastsi128_si256(v4);
  constexpr auto make_shuf_b = [](const int (&idx)[8]) constexpr {
    std::array<uint8_t, 32> m{};
    for (int lane = 0; lane < 8; ++lane) {
      const uint8_t b0 = static_cast<uint8_t>(idx[lane] * 4);
      m[static_cast<size_t>(lane * 4 + 0)] = b0;
      m[static_cast<size_t>(lane * 4 + 1)] = static_cast<uint8_t>(b0 + 1);
      m[static_cast<size_t>(lane * 4 + 2)] = static_cast<uint8_t>(b0 + 2);
      m[static_cast<size_t>(lane * 4 + 3)] = static_cast<uint8_t>(b0 + 3);
    }
    return m;
  };
  constexpr auto m_hi = make_shuf_b(P.idx_hi);
  constexpr auto m_lo = make_shuf_b(P.idx_lo);
  alignas(32) static constexpr uint8_t kShufHi[32] = {
      m_hi[0],  m_hi[1],  m_hi[2],  m_hi[3],  m_hi[4],  m_hi[5],  m_hi[6],  m_hi[7],
      m_hi[8],  m_hi[9],  m_hi[10], m_hi[11], m_hi[12], m_hi[13], m_hi[14], m_hi[15],
      m_hi[16], m_hi[17], m_hi[18], m_hi[19], m_hi[20], m_hi[21], m_hi[22], m_hi[23],
      m_hi[24], m_hi[25], m_hi[26], m_hi[27], m_hi[28], m_hi[29], m_hi[30], m_hi[31]};
  alignas(32) static constexpr uint8_t kShufLo[32] = {
      m_lo[0],  m_lo[1],  m_lo[2],  m_lo[3],  m_lo[4],  m_lo[5],  m_lo[6],  m_lo[7],
      m_lo[8],  m_lo[9],  m_lo[10], m_lo[11], m_lo[12], m_lo[13], m_lo[14], m_lo[15],
      m_lo[16], m_lo[17], m_lo[18], m_lo[19], m_lo[20], m_lo[21], m_lo[22], m_lo[23],
      m_lo[24], m_lo[25], m_lo[26], m_lo[27], m_lo[28], m_lo[29], m_lo[30], m_lo[31]};
  alignas(32) static constexpr int kShL[8] = {
      P.sh_l[0], P.sh_l[1], P.sh_l[2], P.sh_l[3], P.sh_l[4], P.sh_l[5], P.sh_l[6], P.sh_l[7]};
  alignas(32) static constexpr int kShR[8] = {
      P.sh_r[0], P.sh_r[1], P.sh_r[2], P.sh_r[3], P.sh_r[4], P.sh_r[5], P.sh_r[6], P.sh_r[7]};

  const __m256i vhi = _mm256_shuffle_epi8(vw, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShufHi)));
  const __m256i vlo = _mm256_shuffle_epi8(vw, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShufLo)));
  const __m256i v_shl = _mm256_load_si256(reinterpret_cast<const __m256i*>(kShL));
  const __m256i v_shr = _mm256_load_si256(reinterpret_cast<const __m256i*>(kShR));
  __m256i vst = _mm256_or_si256(_mm256_sllv_epi32(vhi, v_shl), _mm256_srlv_epi32(vlo, v_shr));
  if constexpr (sp.L == 24) {
    vst = _mm256_srli_epi32(vst, 8);
  }

  const __m256i vA = _mm256_mullo_epi32(vst, vK0);
  const __m256i vQ2 = _mm256_add_epi8(_mm256_and_si256(vA, v0F),
                                      _mm256_and_si256(_mm256_srli_epi32(vA, 4), v0F));
  __m256i vcw;
  if constexpr (sp.family == Fitq2Family::Q2) {
    (void)vK1;
    vcw = vQ2;
  } else if constexpr (sp.family == Fitq2Family::Q3) {
    const __m256i vB = _mm256_mullo_epi32(vst, vK1);
    vcw = _mm256_add_epi8(vQ2, _mm256_and_si256(vB, v0F));
  } else {  // Q4
    const __m256i vB = _mm256_mullo_epi32(vst, vK1);
    const __m256i vB2 = _mm256_add_epi8(_mm256_and_si256(vB, v0F),
                                        _mm256_and_si256(_mm256_srli_epi32(vB, 4), v0F));
    vcw = _mm256_add_epi8(vQ2, vB2);
  }

  if constexpr (sp.f_bits == 0) {
    (void)wf;
    return vcw;
  } else if constexpr (sp.f_bits == 1) {
    const __m256i vsh = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i vfw = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(wf[G])), vsh),
                                         _mm256_set1_epi32(0x01010101));
    return _mm256_add_epi32(vcw, _mm256_slli_epi32(vfw, 3));  // sc=1, delta=8
  } else if constexpr (sp.f_bits == 2) {
    const int u0 = static_cast<int>(wf[2 * G + 0]);
    const int u1 = static_cast<int>(wf[2 * G + 1]);
    const __m256i vwf = _mm256_setr_epi32(u0, u0, u0, u0, u1, u1, u1, u1);
    const __m256i vsh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i vfw = _mm256_and_si256(_mm256_srlv_epi32(vwf, vsh), _mm256_set1_epi32(0x03030303));
    return _mm256_add_epi32(vcw, _mm256_slli_epi32(vfw, 2));  // sc=1, delta=4
  } else if constexpr (sp.f_bits == 3) {
    const uint32_t u0 = wf[3 * G + 0];
    const uint32_t u1 = wf[3 * G + 1];
    const uint32_t u2 = wf[3 * G + 2];
    const __m256i vfw = _mm256_setr_epi32(
        static_cast<int>(u0 & 0x07070707u),
        static_cast<int>((u0 >> 3) & 0x07070707u),
        static_cast<int>(u1 & 0x07070707u),
        static_cast<int>((u1 >> 3) & 0x07070707u),
        static_cast<int>(u2 & 0x07070707u),
        static_cast<int>((u2 >> 3) & 0x07070707u),
        static_cast<int>(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u)),
        static_cast<int>(((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u)));
    const __m256i v7f = _mm256_sub_epi32(_mm256_slli_epi32(vfw, 3), vfw);
    return _mm256_add_epi32(_mm256_slli_epi32(vcw, 2), v7f);  // sc=4, delta=7
  } else {  // f_bits == 4 (fq5p5, fq6: sc=3, delta=4)
    const int u0 = static_cast<int>(wf[4 * G + 0]);
    const int u1 = static_cast<int>(wf[4 * G + 1]);
    const int u2 = static_cast<int>(wf[4 * G + 2]);
    const int u3 = static_cast<int>(wf[4 * G + 3]);
    const __m256i vwf = _mm256_setr_epi32(u0, u0, u1, u1, u2, u2, u3, u3);
    const __m256i vsh = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
    const __m256i vfw = _mm256_and_si256(_mm256_srlv_epi32(vwf, vsh), v0F);
    const __m256i v3c = _mm256_add_epi32(_mm256_slli_epi32(vcw, 1), vcw);
    return _mm256_add_epi32(v3c, _mm256_slli_epi32(vfw, 2));  // sc=3, delta=4
  }
}

// Reduces 4 row-pairs `p0=(r0,r1), p1=(r2,r3), p2=(r4,r5), p3=(r6,r7)` (each holding 4 int32s/lane)
// into a single 8-lane int32 vector `[r0, r1, r2, r3, r4, r5, r6, r7]`.
VX_FQ2_AVX2_TARGET inline __m256i reduce_4pairs_to_8rows_avx2(
    __m256i p0, __m256i p1, __m256i p2, __m256i p3, __m256i v_interleave) {
  const __m256i h01 = _mm256_hadd_epi32(p0, p1);
  const __m256i h23 = _mm256_hadd_epi32(p2, p3);
  const __m256i s = _mm256_hadd_epi32(h01, h23);  // [r0, r2, r4, r6 | r1, r3, r5, r7]
  return _mm256_permutevar8x32_epi32(s, v_interleave);
}

// Computes exact int32 partial sums `(lo128 = row 2g, hi128 = row 2g+1)` for 2 rows in `vq`.
template <bool XOR128>
VX_FQ2_AVX2_TARGET inline __m256i dot_2rows_avx2(
    __m256i vq, __m256i vx_bcast, __m256i x16_i16, __m256i v_ones, __m256i v80) {
  if constexpr (!XOR128) {
    (void)x16_i16;
    (void)v80;
    const __m256i p16 = _mm256_maddubs_epi16(vq, vx_bcast);
    return _mm256_madd_epi16(p16, v_ones);
  } else {
    (void)vx_bcast;
    (void)v_ones;
    const __m256i vqs = _mm256_xor_si256(vq, v80);
    const __m256i plo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(vqs)), x16_i16);
    const __m256i phi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(vqs, 1)), x16_i16);
    const __m128i slo = _mm_add_epi32(_mm256_castsi256_si128(plo), _mm256_extracti128_si256(plo, 1));
    const __m128i shi = _mm_add_epi32(_mm256_castsi256_si128(phi), _mm256_extracti128_si256(phi, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(slo), shi, 1);
  }
}

// Decode all 16 rows (8 YMM vectors) of one 16x16 FITQ 2.0 tile directly into registers.
template <Fitq2Code CODE>
VX_FQ2_AVX2_TARGET inline void decode_tile_8ymm_avx2(
    const uint32_t* w_ptr, __m256i (&vq)[8],
    const __m256i vK0, const __m256i vK1, const __m256i v0F) {
  constexpr Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(CODE);
  if constexpr (sp.V == 4) {
    constexpr int w_c = vx::fitq2::ring_word_counts(64, sp).w_c;
    const uint32_t* wf = w_ptr + w_c;
    vq[0] = decode_8steps_v4_avx2<CODE, 0>(w_ptr, wf, vK0, vK1, v0F);
    vq[1] = decode_8steps_v4_avx2<CODE, 1>(w_ptr, wf, vK0, vK1, v0F);
    vq[2] = decode_8steps_v4_avx2<CODE, 2>(w_ptr, wf, vK0, vK1, v0F);
    vq[3] = decode_8steps_v4_avx2<CODE, 3>(w_ptr, wf, vK0, vK1, v0F);
    vq[4] = decode_8steps_v4_avx2<CODE, 4>(w_ptr, wf, vK0, vK1, v0F);
    vq[5] = decode_8steps_v4_avx2<CODE, 5>(w_ptr, wf, vK0, vK1, v0F);
    vq[6] = decode_8steps_v4_avx2<CODE, 6>(w_ptr, wf, vK0, vK1, v0F);
    vq[7] = decode_8steps_v4_avx2<CODE, 7>(w_ptr, wf, vK0, vK1, v0F);
  } else {
    (void)vK0;
    (void)vK1;
    (void)v0F;
    alignas(32) uint8_t tile_q[256];
    vx::fitq2::decode_ring(w_ptr, 256, sp, tile_q);
    for (int g = 0; g < 8; ++g) {
      vq[g] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tile_q + g * 32));
    }
  }
}

// High-throughput sequential `input_major` (`kt` outer, `nt` inner within L1-resident chunks) AVX2 GEMV/GEMM.
// Supports both full-matrix streams (`stream_nt == N/16, dst_nt_base == 0`) AND NUMA-local packed stripes
// (`stream_nt == stripe_tiles, dst_nt_base == stripe_nt0`, `nt0..nt1` in `[0, stream_nt)`).
template <Fitq2Code CODE>
VX_FQ2_AVX2_TARGET void packed_linear_slice_code_avx2(
    const uint32_t* streams, const float* s_row, float unit, int b_a8,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    int M, int N, int K, int stream_nt, int dst_nt_base, int nt0, int nt1, bool add_to_y, float* y_out) {
  constexpr Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(CODE);
  constexpr bool kXor128 = sp.needs_xor_128();
  constexpr float kEffCentre = kXor128 ? (sp.centre - 128.0f) : sp.centre;
  constexpr int kW = sp.W;
  constexpr int kNtChunk = 16;  // 16 tiles = 256 output rows -> 1 KiB int32 + 2 KiB f64 in L1D!

  const int NT = stream_nt;
  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 / 16;

  std::vector<double> ws_buf;
  if (!x_wsum && x_sum) {
    ws_buf.resize(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
      ws_buf[static_cast<size_t>(m)] = vx::fitq2::compute_weighted_sum_a_f64(
          x_scale + static_cast<size_t>(m) * static_cast<size_t>(n_blks),
          x_sum + static_cast<size_t>(m) * static_cast<size_t>(n_blks), n_blks);
    }
  }

  const __m256i vK0 = _mm256_setr_epi32(
      static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu),
      static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u),
      static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu),
      static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u));
  const __m256i vK1 = _mm256_setr_epi32(
      static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u),
      static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u),
      static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u),
      static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u));
  const __m256i v0F = _mm256_set1_epi32(0x0F0F0F0F);
  const __m256i v_ones = _mm256_set1_epi16(1);
  const __m256i v80 = _mm256_set1_epi8(static_cast<char>(0x80));
  const __m256i v_interleave = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

  if (M == 1) {
    alignas(32) double facc[kNtChunk * 16];
    alignas(32) int32_t acc_blk[kNtChunk * 16];
    const double ws = x_wsum ? static_cast<double>(x_wsum[0])
                             : (!ws_buf.empty() ? ws_buf[0] : 0.0);
    const double c_ws = static_cast<double>(kEffCentre) * ws;

    for (int ntc = nt0; ntc < nt1; ntc += kNtChunk) {
      const int n_cnt = std::min(kNtChunk, nt1 - ntc);
      const int rows_here = n_cnt * 16;
      std::memset(facc, 0, static_cast<size_t>(rows_here) * sizeof(double));

      for (int blk = 0; blk < n_blks; ++blk) {
        std::memset(acc_blk, 0, static_cast<size_t>(rows_here) * sizeof(int32_t));
        const int kt0 = blk * kt_per_blk;
        for (int dt = 0; dt < kt_per_blk; ++dt) {
          const int kt = kt0 + dt;
          const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_i8 + kt * 16));
          const __m256i vx_bcast = _mm256_broadcastsi128_si256(xv);
          const __m256i x16_i16 = kXor128 ? _mm256_cvtepi8_epi16(xv) : _mm256_setzero_si256();
          const uint32_t* w_row_base = streams + (static_cast<size_t>(kt) * static_cast<size_t>(NT) +
                                                  static_cast<size_t>(ntc)) * static_cast<size_t>(kW);

          for (int ti = 0; ti < n_cnt; ++ti) {
            const uint32_t* w_ptr = w_row_base + static_cast<size_t>(ti) * static_cast<size_t>(kW);
            if (ti + 2 < n_cnt) {
              _mm_prefetch(reinterpret_cast<const char*>(w_ptr + 2 * kW), _MM_HINT_T0);
              _mm_prefetch(reinterpret_cast<const char*>(w_ptr + 2 * kW + 16), _MM_HINT_T0);
            }
            if constexpr (sp.V == 4) {
              constexpr int w_c = vx::fitq2::ring_word_counts(64, sp).w_c;
              const uint32_t* wf = w_ptr + w_c;
              int32_t* dst_a = acc_blk + ti * 16;

              const __m256i p0 = dot_2rows_avx2<kXor128>(
                  decode_8steps_v4_avx2<CODE, 0>(w_ptr, wf, vK0, vK1, v0F), vx_bcast, x16_i16, v_ones, v80);
              const __m256i p1 = dot_2rows_avx2<kXor128>(
                  decode_8steps_v4_avx2<CODE, 1>(w_ptr, wf, vK0, vK1, v0F), vx_bcast, x16_i16, v_ones, v80);
              const __m256i h01 = _mm256_hadd_epi32(p0, p1);
              const __m256i p2 = dot_2rows_avx2<kXor128>(
                  decode_8steps_v4_avx2<CODE, 2>(w_ptr, wf, vK0, vK1, v0F), vx_bcast, x16_i16, v_ones, v80);
              const __m256i p3 = dot_2rows_avx2<kXor128>(
                  decode_8steps_v4_avx2<CODE, 3>(w_ptr, wf, vK0, vK1, v0F), vx_bcast, x16_i16, v_ones, v80);
              const __m256i h23 = _mm256_hadd_epi32(p2, p3);
              const __m256i r_lo = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(h01, h23), v_interleave);
              _mm256_store_si256(reinterpret_cast<__m256i*>(dst_a + 0),
                                 _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst_a + 0)), r_lo));

              const __m256i p4 = dot_2rows_avx2<kXor128>(
                  decode_8steps_v4_avx2<CODE, 4>(w_ptr, wf, vK0, vK1, v0F), vx_bcast, x16_i16, v_ones, v80);
              const __m256i p5 = dot_2rows_avx2<kXor128>(
                  decode_8steps_v4_avx2<CODE, 5>(w_ptr, wf, vK0, vK1, v0F), vx_bcast, x16_i16, v_ones, v80);
              const __m256i h45 = _mm256_hadd_epi32(p4, p5);
              const __m256i p6 = dot_2rows_avx2<kXor128>(
                  decode_8steps_v4_avx2<CODE, 6>(w_ptr, wf, vK0, vK1, v0F), vx_bcast, x16_i16, v_ones, v80);
              const __m256i p7 = dot_2rows_avx2<kXor128>(
                  decode_8steps_v4_avx2<CODE, 7>(w_ptr, wf, vK0, vK1, v0F), vx_bcast, x16_i16, v_ones, v80);
              const __m256i h67 = _mm256_hadd_epi32(p6, p7);
              const __m256i r_hi = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(h45, h67), v_interleave);
              _mm256_store_si256(reinterpret_cast<__m256i*>(dst_a + 8),
                                 _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst_a + 8)), r_hi));
            } else {
              __m256i vq[8];
              decode_tile_8ymm_avx2<CODE>(w_ptr, vq, vK0, vK1, v0F);

              const __m256i p0 = dot_2rows_avx2<kXor128>(vq[0], vx_bcast, x16_i16, v_ones, v80);
              const __m256i p1 = dot_2rows_avx2<kXor128>(vq[1], vx_bcast, x16_i16, v_ones, v80);
              const __m256i p2 = dot_2rows_avx2<kXor128>(vq[2], vx_bcast, x16_i16, v_ones, v80);
              const __m256i p3 = dot_2rows_avx2<kXor128>(vq[3], vx_bcast, x16_i16, v_ones, v80);
              const __m256i r_lo = reduce_4pairs_to_8rows_avx2(p0, p1, p2, p3, v_interleave);

              const __m256i p4 = dot_2rows_avx2<kXor128>(vq[4], vx_bcast, x16_i16, v_ones, v80);
              const __m256i p5 = dot_2rows_avx2<kXor128>(vq[5], vx_bcast, x16_i16, v_ones, v80);
              const __m256i p6 = dot_2rows_avx2<kXor128>(vq[6], vx_bcast, x16_i16, v_ones, v80);
              const __m256i p7 = dot_2rows_avx2<kXor128>(vq[7], vx_bcast, x16_i16, v_ones, v80);
              const __m256i r_hi = reduce_4pairs_to_8rows_avx2(p4, p5, p6, p7, v_interleave);

              int32_t* dst_a = acc_blk + ti * 16;
              _mm256_store_si256(reinterpret_cast<__m256i*>(dst_a + 0),
                                 _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst_a + 0)), r_lo));
              _mm256_store_si256(reinterpret_cast<__m256i*>(dst_a + 8),
                                 _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst_a + 8)), r_hi));
            }
          }
        }
        const __m256d vsc = _mm256_set1_pd(static_cast<double>(x_scale[blk]));
        for (int r = 0; r < rows_here; r += 4) {
          const __m128i ai = _mm_load_si128(reinterpret_cast<const __m128i*>(acc_blk + r));
          const __m256d ad = _mm256_cvtepi32_pd(ai);
          const __m256d f = _mm256_fmadd_pd(vsc, ad, _mm256_load_pd(facc + r));
          _mm256_store_pd(facc + r, f);
        }
      }

      const int r0 = (dst_nt_base + ntc) * 16;
      const double u_d = static_cast<double>(unit);
      for (int r = 0; r < rows_here; ++r) {
        const double v = static_cast<double>(s_row[r0 + r]) * u_d * (facc[r] - c_ws);
        y_out[r0 + r] = add_to_y ? (y_out[r0 + r] + static_cast<float>(v)) : static_cast<float>(v);
      }
    }
    return;
  }

  // Batched path (`M > 1`): tile up to 4 tokens per pass to amortize weight decode 4x!
  alignas(32) double facc[4][kNtChunk * 16];
  alignas(32) int32_t acc_blk[4][kNtChunk * 16];

  for (int m0 = 0; m0 < M; m0 += 4) {
    const int mlen = std::min(4, M - m0);
    for (int ntc = nt0; ntc < nt1; ntc += kNtChunk) {
      const int n_cnt = std::min(kNtChunk, nt1 - ntc);
      const int rows_here = n_cnt * 16;
      for (int tm = 0; tm < mlen; ++tm) {
        std::memset(facc[tm], 0, static_cast<size_t>(rows_here) * sizeof(double));
      }

      for (int blk = 0; blk < n_blks; ++blk) {
        for (int tm = 0; tm < mlen; ++tm) {
          std::memset(acc_blk[tm], 0, static_cast<size_t>(rows_here) * sizeof(int32_t));
        }
        const int kt0 = blk * kt_per_blk;
        for (int dt = 0; dt < kt_per_blk; ++dt) {
          const int kt = kt0 + dt;
          __m256i vx_bcast[4];
          __m256i x16_i16[4];
          for (int tm = 0; tm < mlen; ++tm) {
            const int8_t* xp = x_i8 + static_cast<size_t>(m0 + tm) * static_cast<size_t>(K) + static_cast<size_t>(kt) * 16u;
            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp));
            vx_bcast[tm] = _mm256_broadcastsi128_si256(xv);
            x16_i16[tm] = kXor128 ? _mm256_cvtepi8_epi16(xv) : _mm256_setzero_si256();
          }
          const uint32_t* w_row_base = streams + (static_cast<size_t>(kt) * static_cast<size_t>(NT) +
                                                  static_cast<size_t>(ntc)) * static_cast<size_t>(kW);

          for (int ti = 0; ti < n_cnt; ++ti) {
            const uint32_t* w_ptr = w_row_base + static_cast<size_t>(ti) * static_cast<size_t>(kW);
            if (ti + 2 < n_cnt) {
              _mm_prefetch(reinterpret_cast<const char*>(w_ptr + 2 * kW), _MM_HINT_T0);
            }
            __m256i vq[8];
            decode_tile_8ymm_avx2<CODE>(w_ptr, vq, vK0, vK1, v0F);

            for (int tm = 0; tm < mlen; ++tm) {
              const __m256i p0 = dot_2rows_avx2<kXor128>(vq[0], vx_bcast[tm], x16_i16[tm], v_ones, v80);
              const __m256i p1 = dot_2rows_avx2<kXor128>(vq[1], vx_bcast[tm], x16_i16[tm], v_ones, v80);
              const __m256i p2 = dot_2rows_avx2<kXor128>(vq[2], vx_bcast[tm], x16_i16[tm], v_ones, v80);
              const __m256i p3 = dot_2rows_avx2<kXor128>(vq[3], vx_bcast[tm], x16_i16[tm], v_ones, v80);
              const __m256i r_lo = reduce_4pairs_to_8rows_avx2(p0, p1, p2, p3, v_interleave);

              const __m256i p4 = dot_2rows_avx2<kXor128>(vq[4], vx_bcast[tm], x16_i16[tm], v_ones, v80);
              const __m256i p5 = dot_2rows_avx2<kXor128>(vq[5], vx_bcast[tm], x16_i16[tm], v_ones, v80);
              const __m256i p6 = dot_2rows_avx2<kXor128>(vq[6], vx_bcast[tm], x16_i16[tm], v_ones, v80);
              const __m256i p7 = dot_2rows_avx2<kXor128>(vq[7], vx_bcast[tm], x16_i16[tm], v_ones, v80);
              const __m256i r_hi = reduce_4pairs_to_8rows_avx2(p4, p5, p6, p7, v_interleave);

              int32_t* dst_a = acc_blk[tm] + ti * 16;
              _mm256_store_si256(reinterpret_cast<__m256i*>(dst_a + 0),
                                 _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst_a + 0)), r_lo));
              _mm256_store_si256(reinterpret_cast<__m256i*>(dst_a + 8),
                                 _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst_a + 8)), r_hi));
            }
          }
        }
        for (int tm = 0; tm < mlen; ++tm) {
          const __m256d vsc = _mm256_set1_pd(
              static_cast<double>(x_scale[static_cast<size_t>(m0 + tm) * static_cast<size_t>(n_blks) + blk]));
          for (int r = 0; r < rows_here; r += 4) {
            const __m128i ai = _mm_load_si128(reinterpret_cast<const __m128i*>(acc_blk[tm] + r));
            const __m256d ad = _mm256_cvtepi32_pd(ai);
            _mm256_store_pd(facc[tm] + r, _mm256_fmadd_pd(vsc, ad, _mm256_load_pd(facc[tm] + r)));
          }
        }
      }

      const int r0 = (dst_nt_base + ntc) * 16;
      const double u_d = static_cast<double>(unit);
      for (int tm = 0; tm < mlen; ++tm) {
        const double ws = x_wsum ? static_cast<double>(x_wsum[m0 + tm])
                                 : (!ws_buf.empty() ? ws_buf[static_cast<size_t>(m0 + tm)] : 0.0);
        const double c_ws = static_cast<double>(kEffCentre) * ws;
        float* ym = y_out + static_cast<size_t>(m0 + tm) * static_cast<size_t>(N) + r0;
        for (int r = 0; r < rows_here; ++r) {
          const double v = static_cast<double>(s_row[r0 + r]) * u_d * (facc[tm][r] - c_ws);
          ym[r] = add_to_y ? (ym[r] + static_cast<float>(v)) : static_cast<float>(v);
        }
      }
    }
  }
}

void dispatch_packed_slice_avx2(
    Fitq2Code code, const uint32_t* streams, const float* s_row, float unit, int b_a8,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    int M, int N, int K, int stream_nt, int dst_nt_base, int nt0, int nt1, bool add_to_y, float* y_out) {
  switch (code) {
    case Fitq2Code::FQ0P5:  packed_linear_slice_code_avx2<Fitq2Code::FQ0P5>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ0P75: packed_linear_slice_code_avx2<Fitq2Code::FQ0P75>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ1:    packed_linear_slice_code_avx2<Fitq2Code::FQ1>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ1P25: packed_linear_slice_code_avx2<Fitq2Code::FQ1P25>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ1P5:  packed_linear_slice_code_avx2<Fitq2Code::FQ1P5>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ1P75: packed_linear_slice_code_avx2<Fitq2Code::FQ1P75>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ2:    packed_linear_slice_code_avx2<Fitq2Code::FQ2>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ2P5:  packed_linear_slice_code_avx2<Fitq2Code::FQ2P5>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ3:    packed_linear_slice_code_avx2<Fitq2Code::FQ3>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ3P5:  packed_linear_slice_code_avx2<Fitq2Code::FQ3P5>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ4:    packed_linear_slice_code_avx2<Fitq2Code::FQ4>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ4P5:  packed_linear_slice_code_avx2<Fitq2Code::FQ4P5>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ5:    packed_linear_slice_code_avx2<Fitq2Code::FQ5>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ5P5:  packed_linear_slice_code_avx2<Fitq2Code::FQ5P5>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    case Fitq2Code::FQ6:    packed_linear_slice_code_avx2<Fitq2Code::FQ6>(streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, add_to_y, y_out); return;
    default: vx::fail("cpu_fitq2: unsupported FITQ 2.0 code {}", static_cast<int>(code));
  }
}

VX_FQ2_AVX2_TARGET void plain8_linear_slice_avx2(
    const uint8_t* u8_w, const float* s_row, int b_a8,
    const int8_t* x_i8, const float* x_scale,
    int M, int N, int K, int r0, int r1, bool add_to_y, float* y_out) {
  const int n_blks = K / b_a8;
  const __m128i vxor = _mm_set1_epi8(static_cast<char>(0x80));
  for (int r = r0; r < r1; ++r) {
    const uint8_t* wr = u8_w + static_cast<size_t>(r) * K;
    const double sr = static_cast<double>(s_row[r]);
    for (int m = 0; m < M; ++m) {
      const int8_t* xm = x_i8 + static_cast<size_t>(m) * K;
      const float* sm = x_scale + static_cast<size_t>(m) * n_blks;
      double total = 0.0;
      for (int blk = 0; blk < n_blks; ++blk) {
        const int c0 = blk * b_a8;
        __m256i vacc = _mm256_setzero_si256();
        int c = 0;
        for (; c + 16 <= b_a8; c += 16) {
          const __m128i wv = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c0 + c)), vxor);
          const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xm + c0 + c));
          const __m256i w16 = _mm256_cvtepi8_epi16(wv);
          const __m256i x16 = _mm256_cvtepi8_epi16(xv);
          vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(w16, x16));
        }
        int32_t acc = hsum_epi32_avx2(vacc);
        for (; c < b_a8; ++c) {
          const int8_t ws = static_cast<int8_t>(wr[c0 + c] ^ 0x80u);
          acc += static_cast<int32_t>(ws) * static_cast<int32_t>(xm[c0 + c]);
        }
        total += static_cast<double>(sm[blk]) * static_cast<double>(acc);
      }
      float& dst = y_out[static_cast<size_t>(m) * N + r];
      const float val = static_cast<float>(total * sr);
      dst = add_to_y ? (dst + val) : val;
    }
  }
}

VX_FQ2_AVX2_TARGET void inv_rot_out_range_avx2(
    float* y_inout, const uint32_t* out_signs, int col0, int n_cols, int rot_out) {
  if (rot_out <= 1 || n_cols <= 0) return;
  fwht_inplace_f32_avx2(y_inout, n_cols, rot_out);
  if (!out_signs) return;
  int i = 0;
  if ((col0 & 7) == 0) {
    for (; i + 8 <= n_cols; i += 8) {
      const __m256 v = _mm256_loadu_ps(y_inout + i);
      _mm256_storeu_ps(y_inout + i, apply_signs8_avx2(v, out_signs, col0 + i));
    }
  }
  for (; i < n_cols; ++i) {
    const int g = col0 + i;
    if (((out_signs[g >> 5] >> (g & 31)) & 1u) != 0u) y_inout[i] = -y_inout[i];
  }
}
#endif  // VX_FQ2_X86

void packed_linear_slice_scalar(
    const Fitq2CodeSpec& sp, const uint32_t* streams, const float* s_row,
    float unit, float eff_centre, int b_a8,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    int M, int N, int K, int stream_nt, int dst_nt_base, int nt0, int nt1, bool add_to_y, float* y_out) {
  const int NT = stream_nt;
  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 / 16;
  const bool xor128 = vx::fitq2::needs_xor_128(sp);

  std::vector<double> ws_buf;
  if (!x_wsum && x_sum) {
    ws_buf.resize(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
      ws_buf[static_cast<size_t>(m)] = vx::fitq2::compute_weighted_sum_a_f64(
          x_scale + static_cast<size_t>(m) * n_blks,
          x_sum + static_cast<size_t>(m) * n_blks, n_blks);
    }
  }

  uint8_t tile_q[256];
  std::vector<double> facc(static_cast<size_t>(M) * 16u);
  std::vector<int32_t> acc_blk(static_cast<size_t>(M) * 16u);

  for (int nt = nt0; nt < nt1; ++nt) {
    std::fill(facc.begin(), facc.end(), 0.0);
    for (int blk = 0; blk < n_blks; ++blk) {
      std::fill(acc_blk.begin(), acc_blk.end(), 0);
      const int kt0 = blk * kt_per_blk;
      for (int dt = 0; dt < kt_per_blk; ++dt) {
        const int kt = kt0 + dt;
        const uint32_t* w_ptr = streams + (static_cast<size_t>(kt) * NT + nt) * sp.W;
        vx::fitq2::decode_ring(w_ptr, 256, sp, tile_q);
        const int k_off = kt * 16;
        for (int m = 0; m < M; ++m) {
          const int8_t* xm = x_i8 + static_cast<size_t>(m) * K + k_off;
          int32_t* am = acc_blk.data() + static_cast<size_t>(m) * 16u;
          for (int lr = 0; lr < 16; ++lr) {
            const uint8_t* qr = tile_q + lr * 16;
            int32_t s = 0;
            for (int c = 0; c < 16; ++c) {
              const int8_t qs = vx::fitq2::q_to_s8(qr[c], xor128);
              s += static_cast<int32_t>(qs) * static_cast<int32_t>(xm[c]);
            }
            am[lr] += s;
          }
        }
      }
      for (int m = 0; m < M; ++m) {
        const double sc = static_cast<double>(x_scale[static_cast<size_t>(m) * n_blks + blk]);
        const int32_t* am = acc_blk.data() + static_cast<size_t>(m) * 16u;
        double* fm = facc.data() + static_cast<size_t>(m) * 16u;
        for (int lr = 0; lr < 16; ++lr) fm[lr] += sc * static_cast<double>(am[lr]);
      }
    }
    const int r0 = (dst_nt_base + nt) * 16;
    for (int m = 0; m < M; ++m) {
      const double ws = x_wsum ? static_cast<double>(x_wsum[m])
                               : (!ws_buf.empty() ? ws_buf[static_cast<size_t>(m)] : 0.0);
      const double* fm = facc.data() + static_cast<size_t>(m) * 16u;
      float* ym = y_out + static_cast<size_t>(m) * N + r0;
      for (int lr = 0; lr < 16; ++lr) {
        const double v = static_cast<double>(s_row[r0 + lr]) * static_cast<double>(unit) *
                         (fm[lr] - static_cast<double>(eff_centre) * ws);
        ym[lr] = add_to_y ? (ym[lr] + static_cast<float>(v)) : static_cast<float>(v);
      }
    }
  }
}

void plain8_linear_slice_scalar(
    const uint8_t* u8_w, const float* s_row, int b_a8,
    const int8_t* x_i8, const float* x_scale,
    int M, int N, int K, int r0, int r1, bool add_to_y, float* y_out) {
  const int n_blks = K / b_a8;
  for (int r = r0; r < r1; ++r) {
    const uint8_t* wr = u8_w + static_cast<size_t>(r) * K;
    const double sr = static_cast<double>(s_row[r]);
    for (int m = 0; m < M; ++m) {
      const int8_t* xm = x_i8 + static_cast<size_t>(m) * K;
      const float* sm = x_scale + static_cast<size_t>(m) * n_blks;
      double total = 0.0;
      for (int blk = 0; blk < n_blks; ++blk) {
        const int c0 = blk * b_a8;
        int32_t acc = 0;
        for (int c = 0; c < b_a8; ++c) {
          const int8_t ws = static_cast<int8_t>(wr[c0 + c] ^ 0x80u);
          acc += static_cast<int32_t>(ws) * static_cast<int32_t>(xm[c0 + c]);
        }
        total += static_cast<double>(sm[blk]) * static_cast<double>(acc);
      }
      float& dst = y_out[static_cast<size_t>(m) * N + r];
      const float val = static_cast<float>(total * sr);
      dst = add_to_y ? (dst + val) : val;
    }
  }
}

inline float host_glu_elem(float g, float u, bool is_geglu) noexcept {
  if (is_geglu) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (g + kCoeff * g * g * g);
    return (0.5f * g * (1.0f + std::tanh(inner))) * u;
  }
  return (g / (1.0f + std::exp(-g))) * u;
}

// Builds physical-core thread pin targets GROUPED CONTIGUOUSLY by active NUMA node
// (so workers on node `s` occupy a contiguous `[node_begin[s], node_begin[s] + node_count[s])` range
// and process ONLY node `s`'s local `MPOL_BIND` packed weight stripe with 0% cross-socket traffic!).
struct NumaPinPlan {
  std::vector<vx::platform::LogicalCpu> targets;
  std::vector<int> node_ids;
  std::vector<int> worker_node_slot;  // worker tid -> index in `node_ids`
  std::vector<int> worker_local_id;   // worker tid -> 0..node_count[s]-1
  std::vector<int> node_worker_count; // node index s -> number of workers pinned to node s
};

NumaPinPlan build_numa_pin_plan(int n_threads, const std::vector<int>& active_numa_nodes) {
  NumaPinPlan plan;
  const auto ci = vx::platform::cpu_info();
  const auto allowed = vx::platform::allowed_cpu_ids();
  std::unordered_set<int> allowed_set(allowed.begin(), allowed.end());
  std::unordered_set<int> seen_core;
  std::vector<vx::platform::LogicalCpu> phys;
  phys.reserve(ci.cpus.size());
  for (const auto& c : ci.cpus) {
    if (!allowed_set.empty() && allowed_set.find(c.id) == allowed_set.end()) continue;
    const int core_key = (c.package >= 0 && c.core >= 0) ? ((c.package << 16) | (c.core & 0xFFFF)) : c.id;
    if (seen_core.insert(core_key).second) {
      phys.push_back(c);
    }
  }
  if (phys.empty()) return plan;

  std::vector<int> nodes = active_numa_nodes;
  if (nodes.empty()) {
    std::unordered_set<int> ns;
    for (const auto& c : phys) {
      if (ns.insert(c.numa_node).second) nodes.push_back(c.numa_node);
    }
    std::sort(nodes.begin(), nodes.end());
  }
  std::vector<std::vector<vx::platform::LogicalCpu>> by_node(nodes.size());
  for (const auto& c : phys) {
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (c.numa_node == nodes[i]) {
        by_node[i].push_back(c);
        break;
      }
    }
  }

  // First decide how many threads each node gets (balanced across nodes), then emit them grouped by node!
  std::vector<int> take(nodes.size(), 0);
  int assigned = 0;
  bool progress = true;
  while (assigned < n_threads && progress) {
    progress = false;
    for (size_t ni = 0; ni < nodes.size() && assigned < n_threads; ++ni) {
      if (take[ni] < static_cast<int>(by_node[ni].size())) {
        ++take[ni];
        ++assigned;
        progress = true;
      }
    }
  }

  plan.node_ids = nodes;
  plan.node_worker_count = take;
  plan.targets.reserve(static_cast<size_t>(assigned));
  plan.worker_node_slot.reserve(static_cast<size_t>(assigned));
  plan.worker_local_id.reserve(static_cast<size_t>(assigned));
  for (size_t ni = 0; ni < nodes.size(); ++ni) {
    for (int k = 0; k < take[ni]; ++k) {
      plan.targets.push_back(by_node[ni][static_cast<size_t>(k)]);
      plan.worker_node_slot.push_back(static_cast<int>(ni));
      plan.worker_local_id.push_back(k);
    }
  }
  return plan;
}

struct alignas(64) PaddedAtomicU64 {
  std::atomic<uint64_t> v{0};
};

struct alignas(64) PaddedAtomicInt {
  std::atomic<int> v{0};
};

}  // namespace

CpuIsa select_cpu_isa() {
  if (const char* env = std::getenv("VX_CPU_ISA"); env && *env) {
    if (std::strcmp(env, "scalar") == 0) return CpuIsa::Scalar;
#if VX_FQ2_X86
    if (std::strcmp(env, "avx2") == 0) return CpuIsa::Avx2;
#endif
  }
#if VX_FQ2_X86
  const auto flags = vx::platform::isa_flags();
  if (flags.avx2 && flags.fma && flags.f16c) {
    return CpuIsa::Avx2;
  }
#endif
  return CpuIsa::Scalar;
}

const char* cpu_isa_name(CpuIsa isa) {
  return (isa == CpuIsa::Avx2) ? "avx2" : "scalar";
}

int default_cpu_threads() {
  if (const char* env = std::getenv("VX_M5_CPU_THREADS"); env && *env) {
    const int n = std::atoi(env);
    if (n > 0) return std::clamp(n, 1, 128);
  }
  const auto ci = vx::platform::cpu_info();
  if (ci.physical_cores > 0) return std::clamp(ci.physical_cores, 1, 64);
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  if (hw <= 2) return 1;
  return std::clamp(hw / 2, 1, 64);
}

void rot_a8_cpu(const float* x, const uint32_t* sign_in,
                int M, int K, int rot_in, int a8_block_size,
                int8_t* x_i8, float* x_scale, int32_t* x_sum, float* x_wsum,
                CpuIsa isa) {
  if (M <= 0 || K <= 0) return;
  if (rot_in > 1 && (rot_in > K || (K % rot_in) != 0 || (rot_in & (rot_in - 1)) != 0)) {
    vx::fail("cpu_fitq2::rot_a8_cpu: invalid rot_in={} for K={}", rot_in, K);
  }
  const int b_a8 = resolve_b_a8(K, a8_block_size);
  const int n_blks = K / b_a8;
  std::vector<float> tmp(static_cast<size_t>(K));

  for (int m = 0; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * K;
    for (int c = 0; c < K; ++c) {
      float v = xm[c];
      if (sign_in && (((sign_in[c >> 5] >> (c & 31)) & 1u) != 0u)) v = -v;
      tmp[static_cast<size_t>(c)] = v;
    }
    if (rot_in > 1) {
#if VX_FQ2_X86
      if (isa == CpuIsa::Avx2) {
        fwht_inplace_f32_avx2(tmp.data(), K, rot_in);
      } else {
        fwht_inplace_f32_scalar(tmp.data(), K, rot_in);
      }
#else
      (void)isa;
      fwht_inplace_f32_scalar(tmp.data(), K, rot_in);
#endif
    }

    int8_t* dst_i8 = x_i8 + static_cast<size_t>(m) * K;
    float* dst_sc = x_scale + static_cast<size_t>(m) * n_blks;
    int32_t* dst_su = x_sum ? (x_sum + static_cast<size_t>(m) * n_blks) : nullptr;
    float* dst_ws = x_wsum ? (x_wsum + m) : nullptr;

#if VX_FQ2_X86
    if (isa == CpuIsa::Avx2) {
      quantize_a8_blocks_avx2(tmp.data(), n_blks, b_a8, dst_i8, dst_sc, dst_su, dst_ws);
      continue;
    }
#endif
    std::vector<int32_t> local_sum(static_cast<size_t>(n_blks));
    vx::fitq2::quantize_a8_blocks(tmp.data(), K, b_a8, dst_i8, dst_sc, local_sum.data());
    if (dst_su) std::memcpy(dst_su, local_sum.data(), static_cast<size_t>(n_blks) * sizeof(int32_t));
    if (dst_ws) {
      *dst_ws = static_cast<float>(vx::fitq2::compute_weighted_sum_a_f64(dst_sc, local_sum.data(), n_blks));
    }
  }
}

void inv_rot_out_cpu(const float* y_tilde, const uint32_t* out_signs,
                     int M, int N, int rot_out, bool add_to_y, float* y_out) {
  if (M <= 0 || N <= 0 || rot_out <= 1) return;
  if (rot_out > N || (N % rot_out) != 0 || (rot_out & (rot_out - 1)) != 0) {
    vx::fail("cpu_fitq2::inv_rot_out_cpu: invalid rot_out={} for N={}", rot_out, N);
  }
#if VX_FQ2_X86
  const bool use_avx2 = (select_cpu_isa() == CpuIsa::Avx2) && (rot_out >= 8);
#endif
  if (y_tilde == y_out && !add_to_y) {
    for (int m = 0; m < M; ++m) {
      float* dst = y_out + static_cast<size_t>(m) * N;
#if VX_FQ2_X86
      if (use_avx2) {
        inv_rot_out_range_avx2(dst, out_signs, 0, N, rot_out);
        continue;
      }
#endif
      fwht_inplace_f32_scalar(dst, N, rot_out);
      if (out_signs) {
        for (int r = 0; r < N; ++r) {
          if (((out_signs[r >> 5] >> (r & 31)) & 1u) != 0u) dst[r] = -dst[r];
        }
      }
    }
    return;
  }
  std::vector<float> tmp(static_cast<size_t>(N));
  for (int m = 0; m < M; ++m) {
    const float* src = y_tilde + static_cast<size_t>(m) * N;
    float* dst = y_out + static_cast<size_t>(m) * N;
    std::memcpy(tmp.data(), src, static_cast<size_t>(N) * sizeof(float));
#if VX_FQ2_X86
    if (use_avx2) {
      inv_rot_out_range_avx2(tmp.data(), out_signs, 0, N, rot_out);
    } else {
      fwht_inplace_f32_scalar(tmp.data(), N, rot_out);
      if (out_signs) {
        for (int r = 0; r < N; ++r) {
          if (((out_signs[r >> 5] >> (r & 31)) & 1u) != 0u) tmp[static_cast<size_t>(r)] = -tmp[static_cast<size_t>(r)];
        }
      }
    }
#else
    fwht_inplace_f32_scalar(tmp.data(), N, rot_out);
    if (out_signs) {
      for (int r = 0; r < N; ++r) {
        if (((out_signs[r >> 5] >> (r & 31)) & 1u) != 0u) tmp[static_cast<size_t>(r)] = -tmp[static_cast<size_t>(r)];
      }
    }
#endif
    for (int r = 0; r < N; ++r) {
      const float v = tmp[static_cast<size_t>(r)];
      dst[r] = add_to_y ? (dst[r] + v) : v;
    }
  }
}

void packed_linear_a8_cpu(uint8_t code_v2, const uint32_t* streams, const float* s_row,
                          const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                          const float* x_wsum,
                          int M, int N, int K, bool add_to_y, float* y_out,
                          CpuIsa isa, int n_threads) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const Fitq2Code code = static_cast<Fitq2Code>(code_v2);
  const Fitq2CodeSpec* spp = vx::fitq2::fitq2_code_spec(code);
  if (!spp) vx::fail("cpu_fitq2: unsupported FITQ 2.0 code {}", static_cast<int>(code_v2));
  const Fitq2CodeSpec sp = *spp;
  const float eff_centre = vx::fitq2::effective_centre_s8(sp);
  const int b_a8 = resolve_b_a8(K, a8_block_size);
  const int NT = N / 16;

  const bool need_rot_out = (rot_out > 1);
  std::vector<float> y_tmp;
  float* raw_dst = y_out;
  bool raw_add = add_to_y;
  if (need_rot_out && add_to_y) {
    y_tmp.resize(static_cast<size_t>(M) * N);
    raw_dst = y_tmp.data();
    raw_add = false;
  }

  auto run_range = [&](int nt0, int nt1) {
#if VX_FQ2_X86
    if (isa == CpuIsa::Avx2) {
      dispatch_packed_slice_avx2(code, streams, s_row, unit, b_a8,
                                 x_i8, x_scale, x_sum, x_wsum, M, N, K, NT, 0, nt0, nt1, raw_add, raw_dst);
      return;
    }
#else
    (void)isa;
#endif
    packed_linear_slice_scalar(sp, streams, s_row, unit, eff_centre, b_a8,
                               x_i8, x_scale, x_sum, x_wsum, M, N, K, NT, 0, nt0, nt1, raw_add, raw_dst);
  };

  const int eff_t = std::clamp(n_threads, 1, std::max(1, NT));
  if (eff_t <= 1) {
    run_range(0, NT);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(eff_t - 1));
    for (int t = 1; t < eff_t; ++t) {
      const int a = (NT * t) / eff_t;
      const int b = (NT * (t + 1)) / eff_t;
      workers.emplace_back([&, a, b]() { run_range(a, b); });
    }
    run_range(0, NT / eff_t);
    for (auto& w : workers) w.join();
  }

  if (need_rot_out) {
    inv_rot_out_cpu(raw_dst, out_signs, M, N, rot_out, add_to_y, y_out);
  }
}

void plain8_linear_a8_cpu(const uint8_t* u8_w, const float* s_row,
                          const uint32_t* out_signs, int rot_out, int a8_block_size,
                          const int8_t* x_i8, const float* x_scale,
                          int M, int N, int K, bool add_to_y, float* y_out,
                          CpuIsa isa, int n_threads) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const int b_a8 = resolve_b_a8(K, a8_block_size);
  const bool need_rot_out = (rot_out > 1);
  std::vector<float> y_tmp;
  float* raw_dst = y_out;
  bool raw_add = add_to_y;
  if (need_rot_out && add_to_y) {
    y_tmp.resize(static_cast<size_t>(M) * N);
    raw_dst = y_tmp.data();
    raw_add = false;
  }

  auto run_range = [&](int r0, int r1) {
#if VX_FQ2_X86
    if (isa == CpuIsa::Avx2) {
      plain8_linear_slice_avx2(u8_w, s_row, b_a8, x_i8, x_scale, M, N, K, r0, r1, raw_add, raw_dst);
      return;
    }
#else
    (void)isa;
#endif
    plain8_linear_slice_scalar(u8_w, s_row, b_a8, x_i8, x_scale, M, N, K, r0, r1, raw_add, raw_dst);
  };

  const int eff_t = std::clamp(n_threads, 1, std::max(1, N));
  if (eff_t <= 1) {
    run_range(0, N);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(eff_t - 1));
    for (int t = 1; t < eff_t; ++t) {
      const int a = (N * t) / eff_t;
      const int b = (N * (t + 1)) / eff_t;
      workers.emplace_back([&, a, b]() { run_range(a, b); });
    }
    run_range(0, N / eff_t);
    for (auto& w : workers) w.join();
  }

  if (need_rot_out) {
    inv_rot_out_cpu(raw_dst, out_signs, M, N, rot_out, add_to_y, y_out);
  }
}

void decode_packedrow_row_cpu(uint8_t code_v2, const uint32_t* streams, const uint16_t* scales_f16,
                              float unit, int64_t row_idx, int d,
                              float* out_f32, float embd_scale) {
  const Fitq2CodeSpec* spp = vx::fitq2::fitq2_code_spec(static_cast<Fitq2Code>(code_v2));
  if (!spp) vx::fail("cpu_fitq2: unsupported packedrow code {}", static_cast<int>(code_v2));
  const Fitq2CodeSpec sp = *spp;
  const int rw = vx::fitq2::row_words(d, sp);
  const float scale = f16_bits_to_f32_host(scales_f16[row_idx]) * unit * embd_scale;
  const uint32_t* w = streams + row_idx * rw;
  const int nfull = d / 256;
  const int rem = d % 256;
  std::vector<uint8_t> q(static_cast<size_t>(d));
  if (nfull > 0) vx::fitq2::decode_rings(w, static_cast<size_t>(nfull), 256, sp, q.data());
  if (rem > 0) vx::fitq2::decode_ring(w + nfull * sp.W, rem, sp, q.data() + nfull * 256);
  for (int c = 0; c < d; ++c) {
    out_f32[c] = (static_cast<float>(q[static_cast<size_t>(c)]) - sp.centre) * scale;
  }
}

void decode_int8row_row_cpu(const uint8_t* u8, const uint16_t* scales_f16,
                            int64_t row_idx, int d,
                            float* out_f32, float embd_scale) {
  const float scale = f16_bits_to_f32_host(scales_f16[row_idx]) * embd_scale;
  const uint8_t* src = u8 + row_idx * d;
  for (int c = 0; c < d; ++c) {
    out_f32[c] = (static_cast<float>(src[c]) - 128.0f) * scale;
  }
}

// ============================================================================
// Persistent NUMA-Pinned Spin-Then-Park FITQ 2.0 Dense FFN Offload Pool
// ============================================================================

struct Fitq2DenseFfnCpuPool::Impl {
  int n_threads = 1;
  CpuIsa isa = CpuIsa::Scalar;
  NumaPinPlan pin_plan;

  // Outer job doorbell (GPU main thread -> runner thread)
  std::mutex mtx;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  std::atomic<bool> stop_flag{false};
  PaddedAtomicU64 job_gen;
  PaddedAtomicInt runner_sleeping;
  PaddedAtomicU64 done_gen;
  PaddedAtomicInt waiter_sleeping;
  bool busy = false;

  // Inner zero-contention spin-then-park barrier (per-worker padded done_gen -> 0 cross-socket atomic write bounce!)
  std::mutex work_mtx;
  std::condition_variable work_cv_go;
  std::atomic<bool> work_stop{false};
  PaddedAtomicU64 work_gen;
  PaddedAtomicInt work_sleeping;
  std::array<PaddedAtomicU64, 128> worker_done{};
  int work_active_threads = 1;
  const std::function<void(int)>* work_tid_fn = nullptr;
  std::vector<std::thread> workers;

  DenseFfnJob2 cur_job{};
  std::vector<float> gate_buf;
  std::vector<float> up_buf;
  std::vector<float> mid_buf;
  std::vector<int8_t> mid_i8;
  std::vector<float> mid_sc;
  std::vector<int32_t> mid_sum;
  std::vector<float> mid_wsum;
  std::chrono::steady_clock::time_point t_start;
  double last_ms = 0.0;

  std::thread runner;

  static int resolve_pool_threads(int nt) {
    if (nt > 0) return std::clamp(nt, 1, 128);
    return default_cpu_threads();
  }

  Impl(int nt, CpuIsa i, const std::vector<int>& active_numa_nodes)
      : n_threads(resolve_pool_threads(nt)),
        isa(i),
        pin_plan(build_numa_pin_plan(n_threads, active_numa_nodes)) {
    workers.reserve(static_cast<size_t>(std::max(0, n_threads - 1)));
    for (int t = 1; t < n_threads; ++t) {
      workers.emplace_back([this, t]() { worker_loop(t); });
    }
    runner = std::thread([this]() { loop(); });
  }

  ~Impl() {
    stop_flag.store(true, std::memory_order_seq_cst);
    {
      std::lock_guard<std::mutex> lk(mtx);
    }
    cv_start.notify_all();
    if (runner.joinable()) runner.join();

    work_stop.store(true, std::memory_order_seq_cst);
    {
      std::lock_guard<std::mutex> lk(work_mtx);
    }
    work_cv_go.notify_all();
    for (auto& w : workers) {
      if (w.joinable()) w.join();
    }
  }

  void worker_loop(int tid) {
    if (tid < static_cast<int>(pin_plan.targets.size())) {
      (void)vx::platform::pin_current_thread(pin_plan.targets[static_cast<size_t>(tid)]);
    }
    uint64_t seen = 0;
    for (;;) {
      if (work_gen.v.load(std::memory_order_acquire) == seen && !work_stop.load(std::memory_order_acquire)) {
        const auto spin_t0 = std::chrono::steady_clock::now();
        for (;;) {
          bool ready = false;
          for (int sp = 0; sp < 256; ++sp) {
            if (work_gen.v.load(std::memory_order_acquire) != seen || work_stop.load(std::memory_order_acquire)) {
              ready = true;
              break;
            }
            cpu_spin_pause();
          }
          if (ready) break;
          if (std::chrono::steady_clock::now() - spin_t0 >= std::chrono::milliseconds(2)) break;
        }
      }
      if (work_gen.v.load(std::memory_order_acquire) == seen && !work_stop.load(std::memory_order_acquire)) {
        work_sleeping.v.fetch_add(1, std::memory_order_seq_cst);
        {
          std::unique_lock<std::mutex> lk(work_mtx);
          work_cv_go.wait(lk, [&]() {
            return work_stop.load(std::memory_order_seq_cst) ||
                   work_gen.v.load(std::memory_order_seq_cst) != seen;
          });
        }
        work_sleeping.v.fetch_sub(1, std::memory_order_seq_cst);
      }
      if (work_stop.load(std::memory_order_acquire)) return;
      seen = work_gen.v.load(std::memory_order_acquire);

      const int eff_t = work_active_threads;
      const auto* fn = work_tid_fn;
      if (tid < eff_t && fn) {
        (*fn)(tid);
      }
      worker_done[static_cast<size_t>(tid)].v.store(seen, std::memory_order_release);
    }
  }

  void parallel_by_tid(int eff_t, const std::function<void(int)>& fn) {
    eff_t = std::clamp(eff_t, 1, n_threads);
    if (eff_t <= 1 || workers.empty()) {
      fn(0);
      return;
    }
    work_active_threads = eff_t;
    work_tid_fn = &fn;
    const uint64_t next_gen = work_gen.v.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (work_sleeping.v.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(work_mtx);
      work_cv_go.notify_all();
    }
    fn(0);
    const int n_w = static_cast<int>(workers.size());
    for (int t = 1; t <= n_w; ++t) {
      while (worker_done[static_cast<size_t>(t)].v.load(std::memory_order_acquire) < next_gen) {
        cpu_spin_pause();
      }
    }
    work_tid_fn = nullptr;
  }

  void parallel_range(int total_items, const std::function<void(int, int)>& fn, int max_threads = 128) {
    if (total_items <= 0) return;
    const int eff_t = std::clamp(std::min(n_threads, max_threads), 1, total_items);
    if (eff_t <= 1 || workers.empty()) {
      fn(0, total_items);
      return;
    }
    std::function<void(int)> tid_fn = [&](int tid) {
      const int a = (total_items * tid) / eff_t;
      const int b = (total_items * (tid + 1)) / eff_t;
      if (a < b) fn(a, b);
    };
    parallel_by_tid(eff_t, tid_fn);
  }

  void run_inv_rot_out_pool(float* y_inout, const uint32_t* out_signs, int M, int N, int rot_out) {
    if (rot_out <= 1 || M <= 0 || N <= 0) return;
    const int n_blks = N / rot_out;
    const int total = M * n_blks;
    std::function<void(int, int)> fn = [&](int b0, int b1) {
      for (int bi = b0; bi < b1; ++bi) {
        const int m = bi / n_blks;
        const int blk = bi - m * n_blks;
        const int col0 = blk * rot_out;
        float* ptr = y_inout + static_cast<size_t>(m) * static_cast<size_t>(N) + col0;
#if VX_FQ2_X86
        if (isa == CpuIsa::Avx2 && rot_out >= 8) {
          inv_rot_out_range_avx2(ptr, out_signs, col0, rot_out, rot_out);
          continue;
        }
#endif
        fwht_inplace_f32_scalar(ptr, rot_out, rot_out);
        if (out_signs) {
          for (int i = 0; i < rot_out; ++i) {
            const int g = col0 + i;
            if (((out_signs[g >> 5] >> (g & 31)) & 1u) != 0u) ptr[i] = -ptr[i];
          }
        }
      }
    };
    parallel_range(total, fn);
  }

  void run_packed_linear_slice(uint8_t code_v2, const uint32_t* streams, const float* s_row,
                               float unit, int a8_block_size,
                               const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
                               int M, int N, int K, int stream_nt, int dst_nt_base, int nt0, int nt1, float* y_out) {
    const Fitq2Code code = static_cast<Fitq2Code>(code_v2);
    const Fitq2CodeSpec* spp = vx::fitq2::fitq2_code_spec(code);
    if (!spp) vx::fail("cpu_fitq2: unsupported FITQ 2.0 code {}", static_cast<int>(code_v2));
    const Fitq2CodeSpec sp = *spp;
    const float eff_centre = vx::fitq2::effective_centre_s8(sp);
    const int b_a8 = resolve_b_a8(K, a8_block_size);
#if VX_FQ2_X86
    if (isa == CpuIsa::Avx2) {
      dispatch_packed_slice_avx2(code, streams, s_row, unit, b_a8,
                                 x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, false, y_out);
      return;
    }
#endif
    packed_linear_slice_scalar(sp, streams, s_row, unit, eff_centre, b_a8,
                               x_i8, x_scale, x_sum, x_wsum, M, N, K, stream_nt, dst_nt_base, nt0, nt1, false, y_out);
  }

  void run_packed_linear_pool(uint8_t code_v2, const uint32_t* streams, const float* s_row,
                              const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
                              const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
                              int M, int N, int K, float* y_out) {
    const int NT = N / 16;
    // Unstriped fallback: cap at 32 threads on >4-node dual-socket boxes to avoid cross-socket xGMI congestion.
    const int max_t = (pin_plan.node_ids.size() > 4) ? 32 : 128;
    std::function<void(int, int)> slice_fn = [&](int nt0, int nt1) {
      run_packed_linear_slice(code_v2, streams, s_row, unit, a8_block_size,
                              x_i8, x_scale, x_sum, x_wsum, M, N, K, NT, 0, nt0, nt1, y_out);
    };
    parallel_range(NT, slice_fn, max_t);

    if (rot_out > 1) {
      run_inv_rot_out_pool(y_out, out_signs, M, N, rot_out);
    }
  }

  bool can_use_numa_stripes(const DenseFfnJob2& job) const {
    if (!job.numa_stripes || job.num_numa_stripes <= 0) return false;
    if (static_cast<int>(pin_plan.worker_node_slot.size()) != n_threads) return false;
    if (static_cast<int>(pin_plan.node_ids.size()) != job.num_numa_stripes) return false;
    for (int s = 0; s < job.num_numa_stripes; ++s) {
      if (pin_plan.node_ids[static_cast<size_t>(s)] != job.numa_stripes[s].numa_node) return false;
      if (pin_plan.node_worker_count[static_cast<size_t>(s)] <= 0) return false;
    }
    return true;
  }

  void execute_job(const DenseFfnJob2& job) {
    const int R = job.R;
    const int K = job.n_embd;
    const int F = job.n_cpu;
    if (R <= 0 || K <= 0 || F <= 0) return;

    const size_t rf = static_cast<size_t>(R) * static_cast<size_t>(F);
    up_buf.resize(rf);
    if (job.has_gate) gate_buf.resize(rf);
    mid_buf.resize(rf);

    const bool use_stripes = can_use_numa_stripes(job);

    // Phase 1: Up (+ Gate) — NUMA-local 0%-remote striped path OR unstriped fallback!
    if (use_stripes) {
      std::function<void(int)> p1_tid_fn = [&](int tid) {
        const int s = pin_plan.worker_node_slot[static_cast<size_t>(tid)];
        const int loc_id = pin_plan.worker_local_id[static_cast<size_t>(tid)];
        const int loc_n = pin_plan.node_worker_count[static_cast<size_t>(s)];
        const Fitq2NumaPackedStripe& st = job.numa_stripes[s];
        const int n_tiles = st.p1_nt1 - st.p1_nt0;
        const int a = (n_tiles * loc_id) / loc_n;
        const int b = (n_tiles * (loc_id + 1)) / loc_n;
        if (a >= b) return;
        run_packed_linear_slice(job.up_code, st.up_streams, job.up_s_row, job.up_unit, job.a8_block_size,
                                job.x_i8, job.x_scale, job.x_sum, job.x_wsum,
                                R, F, K, n_tiles, st.p1_nt0, a, b, up_buf.data());
        if (job.has_gate) {
          run_packed_linear_slice(job.gate_code, st.gate_streams, job.gate_s_row, job.gate_unit, job.a8_block_size,
                                  job.x_i8, job.x_scale, job.x_sum, job.x_wsum,
                                  R, F, K, n_tiles, st.p1_nt0, a, b, gate_buf.data());
        }
      };
      parallel_by_tid(n_threads, p1_tid_fn);
      if (job.up_rot_out > 1) run_inv_rot_out_pool(up_buf.data(), job.up_out_signs, R, F, job.up_rot_out);
      if (job.has_gate && job.gate_rot_out > 1) {
        run_inv_rot_out_pool(gate_buf.data(), job.gate_out_signs, R, F, job.gate_rot_out);
      }
    } else {
      run_packed_linear_pool(job.up_code, job.up_streams, job.up_s_row, job.up_out_signs,
                             job.up_unit, job.up_rot_out, job.a8_block_size,
                             job.x_i8, job.x_scale, job.x_sum, job.x_wsum,
                             R, F, K, up_buf.data());
      if (job.has_gate) {
        run_packed_linear_pool(job.gate_code, job.gate_streams, job.gate_s_row, job.gate_out_signs,
                               job.gate_unit, job.gate_rot_out, job.a8_block_size,
                               job.x_i8, job.x_scale, job.x_sum, job.x_wsum,
                               R, F, K, gate_buf.data());
      }
    }

    // Phase 2: Parallel Bias + SwiGLU / GeGLU + Down input rotation + Block-`b_a8` A8 quant
    const int b_dn = resolve_b_a8(F, job.a8_block_size);
    const int n_blks_dn = F / b_dn;
    mid_i8.resize(rf);
    mid_sc.resize(static_cast<size_t>(R) * static_cast<size_t>(n_blks_dn));
    mid_sum.resize(static_cast<size_t>(R) * static_cast<size_t>(n_blks_dn));
    mid_wsum.resize(static_cast<size_t>(R));

    const int dn_rot = (job.dn_rot_in > 1) ? static_cast<int>(job.dn_rot_in) : 1;
    const int chunk_sz = std::max(b_dn, dn_rot);
    if ((F % chunk_sz) == 0 && (chunk_sz % b_dn) == 0 && (chunk_sz % dn_rot) == 0) {
      const int n_chunks = F / chunk_sz;
      const int blks_per_chunk = chunk_sz / b_dn;
      std::function<void(int, int)> p2_fn = [&](int c0, int c1) {
        for (int ci = c0; ci < c1; ++ci) {
          const int m = ci / n_chunks;
          const int ch = ci - m * n_chunks;
          const int off = ch * chunk_sz;
          float* ub = up_buf.data() + static_cast<size_t>(m) * F + off;
          float* mb = mid_buf.data() + static_cast<size_t>(m) * F + off;
          if (job.has_gate) {
            float* gb = gate_buf.data() + static_cast<size_t>(m) * F + off;
            for (int c = 0; c < chunk_sz; ++c) {
              const float g = job.b_gate ? (gb[c] + job.b_gate[off + c]) : gb[c];
              const float u = job.b_up ? (ub[c] + job.b_up[off + c]) : ub[c];
              float v = host_glu_elem(g, u, job.is_geglu);
              if (job.dn_sign_in && (((job.dn_sign_in[(off + c) >> 5] >> ((off + c) & 31)) & 1u) != 0u)) v = -v;
              mb[c] = v;
            }
          } else {
            for (int c = 0; c < chunk_sz; ++c) {
              float v = job.b_up ? (ub[c] + job.b_up[off + c]) : ub[c];
              if (job.dn_sign_in && (((job.dn_sign_in[(off + c) >> 5] >> ((off + c) & 31)) & 1u) != 0u)) v = -v;
              mb[c] = v;
            }
          }
          if (dn_rot > 1) {
#if VX_FQ2_X86
            if (isa == CpuIsa::Avx2) fwht_inplace_f32_avx2(mb, chunk_sz, dn_rot);
            else fwht_inplace_f32_scalar(mb, chunk_sz, dn_rot);
#else
            fwht_inplace_f32_scalar(mb, chunk_sz, dn_rot);
#endif
          }
          int8_t* dst_i8 = mid_i8.data() + static_cast<size_t>(m) * F + off;
          float* dst_sc = mid_sc.data() + static_cast<size_t>(m) * n_blks_dn + ch * blks_per_chunk;
          int32_t* dst_su = mid_sum.data() + static_cast<size_t>(m) * n_blks_dn + ch * blks_per_chunk;
#if VX_FQ2_X86
          if (isa == CpuIsa::Avx2) {
            quantize_a8_blocks_avx2(mb, blks_per_chunk, b_dn, dst_i8, dst_sc, dst_su, nullptr);
            continue;
          }
#endif
          vx::fitq2::quantize_a8_blocks(mb, chunk_sz, b_dn, dst_i8, dst_sc, dst_su);
        }
      };
      parallel_range(R * n_chunks, p2_fn);
      for (int m = 0; m < R; ++m) {
        mid_wsum[static_cast<size_t>(m)] = static_cast<float>(vx::fitq2::compute_weighted_sum_a_f64(
            mid_sc.data() + static_cast<size_t>(m) * n_blks_dn,
            mid_sum.data() + static_cast<size_t>(m) * n_blks_dn, n_blks_dn));
      }
    } else {
      for (int m = 0; m < R; ++m) {
        float* ub = up_buf.data() + static_cast<size_t>(m) * F;
        float* mb = mid_buf.data() + static_cast<size_t>(m) * F;
        if (job.b_up) {
          for (int c = 0; c < F; ++c) ub[c] += job.b_up[c];
        }
        if (job.has_gate) {
          float* gb = gate_buf.data() + static_cast<size_t>(m) * F;
          if (job.b_gate) {
            for (int c = 0; c < F; ++c) gb[c] += job.b_gate[c];
          }
          for (int c = 0; c < F; ++c) mb[c] = host_glu_elem(gb[c], ub[c], job.is_geglu);
        } else {
          std::memcpy(mb, ub, static_cast<size_t>(F) * sizeof(float));
        }
      }
      rot_a8_cpu(mid_buf.data(), job.dn_sign_in, R, F, job.dn_rot_in, job.a8_block_size,
                 mid_i8.data(), mid_sc.data(), mid_sum.data(), mid_wsum.data(), isa);
    }

    // Phase 3: Down projection (`[n_embd, n_cpu]`) — NUMA-local 0%-remote striped path OR unstriped fallback!
    const int eff_rot_out = job.apply_dn_rot_out ? static_cast<int>(job.dn_rot_out) : 1;
    if (use_stripes) {
      std::function<void(int)> p3_tid_fn = [&](int tid) {
        const int s = pin_plan.worker_node_slot[static_cast<size_t>(tid)];
        const int loc_id = pin_plan.worker_local_id[static_cast<size_t>(tid)];
        const int loc_n = pin_plan.node_worker_count[static_cast<size_t>(s)];
        const Fitq2NumaPackedStripe& st = job.numa_stripes[s];
        const int n_tiles = st.p2_nt1 - st.p2_nt0;
        const int a = (n_tiles * loc_id) / loc_n;
        const int b = (n_tiles * (loc_id + 1)) / loc_n;
        if (a >= b) return;
        run_packed_linear_slice(job.dn_code, st.dn_streams, job.dn_s_row, job.dn_unit, job.a8_block_size,
                                mid_i8.data(), mid_sc.data(), mid_sum.data(), mid_wsum.data(),
                                R, K, F, n_tiles, st.p2_nt0, a, b, job.y_out);
      };
      parallel_by_tid(n_threads, p3_tid_fn);
      if (eff_rot_out > 1) {
        run_inv_rot_out_pool(job.y_out, job.apply_dn_rot_out ? job.dn_out_signs : nullptr, R, K, eff_rot_out);
      }
    } else {
      run_packed_linear_pool(job.dn_code, job.dn_streams, job.dn_s_row,
                             job.apply_dn_rot_out ? job.dn_out_signs : nullptr,
                             job.dn_unit, eff_rot_out, job.a8_block_size,
                             mid_i8.data(), mid_sc.data(), mid_sum.data(), mid_wsum.data(),
                             R, K, F, job.y_out);
    }
  }

  void loop() {
    if (!pin_plan.targets.empty()) {
      (void)vx::platform::pin_current_thread(pin_plan.targets[0]);
    }
    uint64_t seen = 0;
    for (;;) {
      if (job_gen.v.load(std::memory_order_acquire) == seen && !stop_flag.load(std::memory_order_acquire)) {
        const auto spin_t0 = std::chrono::steady_clock::now();
        for (;;) {
          bool ready = false;
          for (int sp = 0; sp < 256; ++sp) {
            if (job_gen.v.load(std::memory_order_acquire) != seen || stop_flag.load(std::memory_order_acquire)) {
              ready = true;
              break;
            }
            cpu_spin_pause();
          }
          if (ready) break;
          if (std::chrono::steady_clock::now() - spin_t0 >= std::chrono::milliseconds(2)) break;
        }
      }
      if (job_gen.v.load(std::memory_order_acquire) == seen && !stop_flag.load(std::memory_order_acquire)) {
        runner_sleeping.v.fetch_add(1, std::memory_order_seq_cst);
        {
          std::unique_lock<std::mutex> lk(mtx);
          cv_start.wait(lk, [&]() {
            return stop_flag.load(std::memory_order_seq_cst) ||
                   job_gen.v.load(std::memory_order_seq_cst) != seen;
          });
        }
        runner_sleeping.v.fetch_sub(1, std::memory_order_seq_cst);
      }
      if (stop_flag.load(std::memory_order_acquire)) return;
      seen = job_gen.v.load(std::memory_order_acquire);
      const DenseFfnJob2 job = cur_job;

      execute_job(job);
      const auto t_end = std::chrono::steady_clock::now();
      last_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
      done_gen.v.store(seen, std::memory_order_seq_cst);
      if (waiter_sleeping.v.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mtx);
        cv_done.notify_all();
      }
    }
  }
};

Fitq2DenseFfnCpuPool::Fitq2DenseFfnCpuPool(int n_threads, CpuIsa isa, const std::vector<int>& active_numa_nodes)
    : impl_(std::make_unique<Impl>(n_threads, isa, active_numa_nodes)) {}

Fitq2DenseFfnCpuPool::~Fitq2DenseFfnCpuPool() = default;

int Fitq2DenseFfnCpuPool::num_threads() const { return impl_->n_threads; }
CpuIsa Fitq2DenseFfnCpuPool::isa() const { return impl_->isa; }

void Fitq2DenseFfnCpuPool::submit(const DenseFfnJob2& job) {
  if (impl_->busy) vx::fail("Fitq2DenseFfnCpuPool::submit: previous job still in flight");
  impl_->cur_job = job;
  impl_->t_start = std::chrono::steady_clock::now();
  impl_->busy = true;
  impl_->job_gen.v.fetch_add(1, std::memory_order_seq_cst);
  if (impl_->runner_sleeping.v.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->cv_start.notify_one();
  }
}

double Fitq2DenseFfnCpuPool::wait() {
  if (!impl_->busy) return impl_->last_ms;
  const uint64_t target = impl_->job_gen.v.load(std::memory_order_acquire);
  if (impl_->done_gen.v.load(std::memory_order_acquire) != target) {
    const auto spin_t0 = std::chrono::steady_clock::now();
    for (;;) {
      bool ready = false;
      for (int sp = 0; sp < 256; ++sp) {
        if (impl_->done_gen.v.load(std::memory_order_acquire) == target) {
          ready = true;
          break;
        }
        cpu_spin_pause();
      }
      if (ready) break;
      if (std::chrono::steady_clock::now() - spin_t0 >= std::chrono::milliseconds(1)) break;
    }
  }
  if (impl_->done_gen.v.load(std::memory_order_acquire) != target) {
    impl_->waiter_sleeping.v.fetch_add(1, std::memory_order_seq_cst);
    {
      std::unique_lock<std::mutex> lk(impl_->mtx);
      impl_->cv_done.wait(lk, [&]() {
        return impl_->done_gen.v.load(std::memory_order_seq_cst) == target;
      });
    }
    impl_->waiter_sleeping.v.fetch_sub(1, std::memory_order_seq_cst);
  }
  impl_->busy = false;
  return impl_->last_ms;
}

}  // namespace vx::dense_fitq2_cpu
