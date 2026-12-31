#include "ds41/ds41_cpu_moe.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef __linux__
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__AVX2__) && (defined(_MSC_VER) || (defined(__FMA__) && defined(__F16C__)))
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define VXDS_HAVE_AVX2 1
#else
#define VXDS_HAVE_AVX2 0
#endif

#include "quant/nl3.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace vx::ds41 {

namespace {

// Precomputed L1-resident scale LUTs (exact bit-for-bit match to vx::quant::nvfp & vx::quant::vtq::sign64_word)
struct ScaleLuts {
  alignas(64) float ue8m0_half[256];
  alignas(64) float e4m3_div64[256];
  alignas(32) uint32_t vtq_sign64_bits[8][8];
  ScaleLuts() {
    for (int i = 0; i < 256; ++i) {
      ue8m0_half[i] = vx::quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>(i));
      e4m3_div64[i] = vx::quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(i)) * vx::quant::nvfp::kNvfp3InvScale;
    }
    for (int k = 0; k < 8; ++k) {
      const uint32_t sw = vx::quant::vtq::sign64_word(k >> 2);
      for (int j = 0; j < 8; ++j) {
        const int b = (k & 3) * 8 + j;
        vtq_sign64_bits[k][j] = ((sw >> b) & 1u) ? 0x80000000u : 0u;
      }
    }
  }
};

const ScaleLuts& scale_luts() {
  static const ScaleLuts kLuts;
  return kLuts;
}

struct alignas(64) Q8Data32 {
  int8_t q[32];
  uint8_t a[32];  // |q[i]| precomputed for 0-ULP branchless maddubs(a, sign(w, q))
};

// 14-bit magnitude+sign split-INT8: q14 = sgn * (128*hi + lo), hi in [0..126], lo in [0..127], sgn in {-1, 0, +1}.
// Sharing a single `sgn` across `hi` and `lo` replaces `abs(w) + sign(hi, w) + sign(lo, w)` (3 ops)
// with a single `sign(w, sgn)` (1 op) inside every W2 Q14 inner loop with 0-ULP bit-exact equivalence!
struct alignas(32) Q14Split32 {
  uint8_t hi[32];
  uint8_t lo[32];
  int8_t sgn[32];
};

// L1-resident AVX2 signed-int8 codebook LUTs for all 6 VTQ 1.0 tiers (|sv| <= 123 -> 2*123*127 = 31242 < 32767)
struct alignas(32) VtqAvx2Tables {
  int8_t b2[32];
  int8_t b3_s01[32];
  int8_t b3_s23[32];
  int8_t b4[4][32];
  int8_t b5[4][2][32];
  alignas(32) int64_t sb1_mask[16][4];
  alignas(32) int64_t sgn_mask[16][4];
  alignas(32) int64_t s0_or_mask[16][4];
  alignas(32) int64_t s1_or_mask[16][4];
};

constexpr VtqAvx2Tables make_vtq_avx2_tables() {
  VtqAvx2Tables t{};
  for (int s = 0; s < 4; ++s) {
    const int eb = s * 2;
    for (int u = 0; u < 4; ++u) {
      const uint32_t m = (vx::quant::vtq::kVtqHostB2[eb] >> (8 * u)) & 0xFFu;
      const int8_t sv = static_cast<int8_t>(static_cast<int>(m) - 128);
      t.b2[s * 4 + u] = sv;
      t.b2[16 + s * 4 + u] = sv;
    }
    for (int u = 0; u < 8; ++u) {
      const uint32_t m = (vx::quant::vtq::kVtqHostB3[eb][u >> 2] >> (8 * (u & 3))) & 0xFFu;
      const int8_t sv = static_cast<int8_t>(static_cast<int>(m) - 128);
      if (s < 2) {
        t.b3_s01[s * 8 + u] = sv;
        t.b3_s01[16 + s * 8 + u] = sv;
      } else {
        t.b3_s23[(s - 2) * 8 + u] = sv;
        t.b3_s23[16 + (s - 2) * 8 + u] = sv;
      }
    }
    for (int u = 0; u < 16; ++u) {
      const uint32_t m = (vx::quant::vtq::kVtqHostB4[eb][u >> 2] >> (8 * (u & 3))) & 0xFFu;
      const int8_t sv = static_cast<int8_t>(static_cast<int>(m) - 128);
      t.b4[s][u] = sv;
      t.b4[s][16 + u] = sv;
    }
    for (int u = 0; u < 32; ++u) {
      const uint32_t m = (vx::quant::vtq::kVtqHostB5[eb][u >> 2] >> (8 * (u & 3))) & 0xFFu;
      const int8_t sv = static_cast<int8_t>(static_cast<int>(m) - 128);
      t.b5[s][u >> 4][u & 15] = sv;
      t.b5[s][u >> 4][16 + (u & 15)] = sv;
    }
  }
  for (int m = 0; m < 16; ++m) {
    for (int q = 0; q < 4; ++q) {
      t.sb1_mask[m][q] = ((m >> q) & 1) ? -1LL : 0LL;
      t.sgn_mask[m][q] = ((m >> q) & 1) ? -1LL : 0x0101010101010101LL;
      t.s0_or_mask[m][q] = ((m >> q) & 1) ? 0x0404040404040404LL : 0LL;
      t.s1_or_mask[m][q] = ((m >> q) & 1) ? 0x0808080808080808LL : 0LL;
    }
  }
  return t;
}

inline constexpr VtqAvx2Tables kVtqAvx2Tab = make_vtq_avx2_tables();

#if VXDS_HAVE_AVX2

static inline float hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(s);
  s = _mm_add_ps(s, shuf);
  shuf = _mm_movehl_ps(shuf, s);
  s = _mm_add_ss(s, shuf);
  return _mm_cvtss_f32(s);
}

static inline float f16_ptr_to_f32(const uint8_t* p) {
  const uint16_t h = vx::quant::vtq::rd_u16_le(p);
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

static inline __m256i pack_i32x32_to_i8(__m256i i0, __m256i i1, __m256i i2, __m256i i3) {
  __m256i p01 = _mm256_packs_epi32(i0, i1);
  __m256i p23 = _mm256_packs_epi32(i2, i3);
  p01 = _mm256_permute4x64_epi64(p01, 0xD8);
  p23 = _mm256_permute4x64_epi64(p23, 0xD8);
  __m256i q32 = _mm256_packs_epi16(p01, p23);
  return _mm256_permute4x64_epi64(q32, 0xD8);
}

static inline float max_abs_4x8_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 m0 = _mm256_and_ps(v0, abs_mask);
  const __m256 m1 = _mm256_and_ps(v1, abs_mask);
  const __m256 m2 = _mm256_and_ps(v2, abs_mask);
  const __m256 m3 = _mm256_and_ps(v3, abs_mask);
  const __m256 mx = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
  const __m128 lo = _mm256_castps256_ps128(mx);
  const __m128 hi = _mm256_extractf128_ps(mx, 1);
  __m128 mm = _mm_max_ps(lo, hi);
  mm = _mm_max_ps(mm, _mm_movehl_ps(mm, mm));
  mm = _mm_max_ss(mm, _mm_movehdup_ps(mm));
  return _mm_cvtss_f32(mm);
}

static inline void quantize_f32_regs_to_q8_block(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
                                                 DType dtype, Q8Data32* dst_q, float* dst_sc) {
  const float amax = max_abs_4x8_ps(v0, v1, v2, v3);
  if (!(amax > 0.0f)) {
    *dst_sc = 0.0f;
    const __m256i z = _mm256_setzero_si256();
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->q), z);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->a), z);
    return;
  }
  *dst_sc = amax * (1.0f / 127.0f);
  const __m256 vinv = _mm256_set1_ps(127.0f / amax);
  const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
  const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
  const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv));
  const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv));
  __m256i q32 = _mm256_max_epi8(pack_i32x32_to_i8(i0, i1, i2, i3), _mm256_set1_epi8(-127));
  if (dtype == DType::NVFP3_BLK32) {
    const __m256i perm = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15));
    q32 = _mm256_shuffle_epi8(q32, perm);
  }
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->q), q32);
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->a), _mm256_abs_epi8(q32));
}

static inline void quantize_f32_to_q8_blocks(const float* src, int n_blocks, DType dtype,
                                             Q8Data32* dst_q, float* dst_sc) {
  for (int b = 0; b < n_blocks; ++b) {
    const float* xb = src + b * 32;
    quantize_f32_regs_to_q8_block(_mm256_loadu_ps(xb + 0), _mm256_loadu_ps(xb + 8),
                                  _mm256_loadu_ps(xb + 16), _mm256_loadu_ps(xb + 24),
                                  dtype, dst_q + b, dst_sc + b);
  }
}

static inline void quantize_f32_regs_to_q14_block(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
                                                  DType dtype, Q14Split32* dst_q, float* dst_sc) {
  const float amax = max_abs_4x8_ps(v0, v1, v2, v3);
  if (!(amax > 0.0f)) {
    *dst_sc = 0.0f;
    const __m256i z = _mm256_setzero_si256();
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->hi), z);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->lo), z);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->sgn), z);
    return;
  }
  *dst_sc = amax * (1.0f / 16128.0f);
  const __m256 vinv = _mm256_set1_ps(16128.0f / amax);
  const __m256i vmax = _mm256_set1_epi32(16128);
  const __m256i vmin = _mm256_set1_epi32(-16128);
  const __m256i m127 = _mm256_set1_epi32(127);
  const __m256i ones32 = _mm256_set1_epi32(1);
  auto clamp14 = [&](__m256i v) { return _mm256_min_epi32(_mm256_max_epi32(v, vmin), vmax); };
  const __m256i q0 = clamp14(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv)));
  const __m256i q1 = clamp14(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv)));
  const __m256i q2 = clamp14(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv)));
  const __m256i q3 = clamp14(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv)));

  const __m256i a0 = _mm256_abs_epi32(q0);
  const __m256i a1 = _mm256_abs_epi32(q1);
  const __m256i a2 = _mm256_abs_epi32(q2);
  const __m256i a3 = _mm256_abs_epi32(q3);

  const __m256i h0 = _mm256_srli_epi32(a0, 7);
  const __m256i h1 = _mm256_srli_epi32(a1, 7);
  const __m256i h2 = _mm256_srli_epi32(a2, 7);
  const __m256i h3 = _mm256_srli_epi32(a3, 7);

  const __m256i l0 = _mm256_and_si256(a0, m127);
  const __m256i l1 = _mm256_and_si256(a1, m127);
  const __m256i l2 = _mm256_and_si256(a2, m127);
  const __m256i l3 = _mm256_and_si256(a3, m127);

  const __m256i s0 = _mm256_sign_epi32(ones32, q0);
  const __m256i s1 = _mm256_sign_epi32(ones32, q1);
  const __m256i s2 = _mm256_sign_epi32(ones32, q2);
  const __m256i s3 = _mm256_sign_epi32(ones32, q3);

  __m256i qhi = pack_i32x32_to_i8(h0, h1, h2, h3);
  __m256i qlo = pack_i32x32_to_i8(l0, l1, l2, l3);
  __m256i qsgn = pack_i32x32_to_i8(s0, s1, s2, s3);
  if (dtype == DType::NVFP3_BLK32) {
    const __m256i perm = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15));
    qhi = _mm256_shuffle_epi8(qhi, perm);
    qlo = _mm256_shuffle_epi8(qlo, perm);
    qsgn = _mm256_shuffle_epi8(qsgn, perm);
  }
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->hi), qhi);
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->lo), qlo);
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->sgn), qsgn);
}

static inline void quantize_f32_to_q14_block(const float* xb, DType dtype,
                                             Q14Split32* dst_q, float* dst_sc) {
  quantize_f32_regs_to_q14_block(_mm256_loadu_ps(xb + 0), _mm256_loadu_ps(xb + 8),
                                 _mm256_loadu_ps(xb + 16), _mm256_loadu_ps(xb + 24),
                                 dtype, dst_q, dst_sc);
}

// 0-ULP IEEE-754 bit-exact in-register AVX2 R_64 forward transform (matches vx::quant::vtq::rot128_2x64_fwd bit-for-bit!)
static inline void rot64_fwd_avx2(__m256 (&r)[8], const uint32_t (&sign64_bits)[8][8]) {
  for (int k = 0; k < 8; ++k) {
    const __m256 sm = _mm256_castsi256_ps(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(sign64_bits[k])));
    r[k] = _mm256_xor_ps(r[k], sm);
  }
  const __m256 s1 = _mm256_castsi256_ps(_mm256_setr_epi32(
      0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u),
      0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u)));
  const __m256 s2 = _mm256_castsi256_ps(_mm256_setr_epi32(
      0, 0, static_cast<int>(0x80000000u), static_cast<int>(0x80000000u),
      0, 0, static_cast<int>(0x80000000u), static_cast<int>(0x80000000u)));
  const __m256 s4 = _mm256_castsi256_ps(_mm256_setr_epi32(
      0, 0, 0, 0,
      static_cast<int>(0x80000000u), static_cast<int>(0x80000000u),
      static_cast<int>(0x80000000u), static_cast<int>(0x80000000u)));
  for (int k = 0; k < 8; ++k) {
    __m256 x = _mm256_add_ps(_mm256_moveldup_ps(r[k]), _mm256_xor_ps(_mm256_movehdup_ps(r[k]), s1));
    x = _mm256_add_ps(_mm256_shuffle_ps(x, x, 0x44), _mm256_xor_ps(_mm256_shuffle_ps(x, x, 0xEE), s2));
    x = _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x00), _mm256_xor_ps(_mm256_permute2f128_ps(x, x, 0x11), s4));
    r[k] = x;
  }
  for (int k = 0; k < 8; k += 2) {
    const __m256 a = r[k], b = r[k + 1];
    r[k] = _mm256_add_ps(a, b);
    r[k + 1] = _mm256_sub_ps(a, b);
  }
  for (int base = 0; base < 8; base += 4) {
    for (int i = 0; i < 2; ++i) {
      const __m256 a = r[base + i], b = r[base + i + 2];
      r[base + i] = _mm256_add_ps(a, b);
      r[base + i + 2] = _mm256_sub_ps(a, b);
    }
  }
  const __m256 scale = _mm256_set1_ps(vx::quant::vtq::kInvSqrt64);
  for (int i = 0; i < 4; ++i) {
    const __m256 a = r[i], b = r[i + 4];
    r[i] = _mm256_mul_ps(_mm256_add_ps(a, b), scale);
    r[i + 4] = _mm256_mul_ps(_mm256_sub_ps(a, b), scale);
  }
}

static inline void quantize_f16_to_q8_blocks(const uint16_t* src, int n_blocks, DType dtype,
                                             Q8Data32* dst_q, float* dst_sc) {
  if (is_vtq_dtype(dtype)) {
    const auto& s64 = scale_luts().vtq_sign64_bits;
    const int n_vtq = n_blocks / 4;
    for (int b = 0; b < n_vtq; ++b) {
      const uint16_t* hb = src + b * 128;
      for (int half = 0; half < 2; ++half) {
        __m256 r[8];
        for (int k = 0; k < 8; ++k) {
          r[k] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hb + half * 64 + k * 8)));
        }
        rot64_fwd_avx2(r, s64);
        quantize_f32_regs_to_q8_block(r[0], r[2], r[4], r[6], DType::MXFP4_BLK32,
                                      dst_q + b * 4 + half * 2 + 0, dst_sc + b * 4 + half * 2 + 0);
        quantize_f32_regs_to_q8_block(r[1], r[3], r[5], r[7], DType::MXFP4_BLK32,
                                      dst_q + b * 4 + half * 2 + 1, dst_sc + b * 4 + half * 2 + 1);
      }
    }
    return;
  }
  for (int b = 0; b < n_blocks; ++b) {
    const uint16_t* hb = src + b * 32;
    quantize_f32_regs_to_q8_block(
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hb + 0))),
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hb + 8))),
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hb + 16))),
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hb + 24))),
        dtype, dst_q + b, dst_sc + b);
  }
}

static inline void quantize_vtq_mid128_block(const float* src128, bool use_q8,
                                             Q14Split32* dst_q14, Q8Data32* dst_q8, float* dst_sc) {
  const auto& s64 = scale_luts().vtq_sign64_bits;
  for (int half = 0; half < 2; ++half) {
    __m256 r[8];
    const float* hp = src128 + half * 64;
    for (int k = 0; k < 8; ++k) r[k] = _mm256_loadu_ps(hp + k * 8);
    rot64_fwd_avx2(r, s64);
    if (use_q8) {
      quantize_f32_regs_to_q8_block(r[0], r[2], r[4], r[6], DType::MXFP4_BLK32,
                                    dst_q8 + half * 2 + 0, dst_sc + half * 2 + 0);
      quantize_f32_regs_to_q8_block(r[1], r[3], r[5], r[7], DType::MXFP4_BLK32,
                                    dst_q8 + half * 2 + 1, dst_sc + half * 2 + 1);
    } else {
      quantize_f32_regs_to_q14_block(r[0], r[2], r[4], r[6], DType::MXFP4_BLK32,
                                     dst_q14 + half * 2 + 0, dst_sc + half * 2 + 0);
      quantize_f32_regs_to_q14_block(r[1], r[3], r[5], r[7], DType::MXFP4_BLK32,
                                     dst_q14 + half * 2 + 1, dst_sc + half * 2 + 1);
    }
  }
}

// ---- VTQ 1.0 (T2..T5) 32-way AVX2 INT8 Trellis Unpack + _mm256_maddubs_epi16 (32 MACs/inst!) -----------------------

template <int B>
static inline __m256i vtq_unpack4_b_avx2(__m256i x) {
  x = _mm256_and_si256(x, _mm256_set1_epi32((1 << (4 * B)) - 1));
  if constexpr (B == 2) {
    const __m256i t = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 12)), _mm256_set1_epi32(0x000F000F));
    return _mm256_and_si256(_mm256_or_si256(t, _mm256_slli_epi32(t, 6)), _mm256_set1_epi32(0x03030303));
  } else if constexpr (B == 3) {
    const __m256i t = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 10)), _mm256_set1_epi32(0x003F003F));
    return _mm256_and_si256(_mm256_or_si256(t, _mm256_slli_epi32(t, 5)), _mm256_set1_epi32(0x07070707));
  } else if constexpr (B == 4) {
    const __m256i t = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 8)), _mm256_set1_epi32(0x00FF00FF));
    return _mm256_and_si256(_mm256_or_si256(t, _mm256_slli_epi32(t, 4)), _mm256_set1_epi32(0x0F0F0F0F));
  } else {
    const __m256i u0 = _mm256_and_si256(x, _mm256_set1_epi32(0x0000001F));
    const __m256i u1 = _mm256_and_si256(_mm256_slli_epi32(x, 3), _mm256_set1_epi32(0x00001F00));
    const __m256i u2 = _mm256_and_si256(_mm256_slli_epi32(x, 6), _mm256_set1_epi32(0x001F0000));
    const __m256i u3 = _mm256_and_si256(_mm256_slli_epi32(x, 9), _mm256_set1_epi32(0x1F000000));
    return _mm256_or_si256(_mm256_or_si256(u0, u1), _mm256_or_si256(u2, u3));
  }
}

static inline __m256i vtq_lut_b2_avx2(__m256i u_vec, __m256i sb0, __m256i sb1, bool step0) {
  const __m256i tab = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  __m256i idx = _mm256_and_si256(u_vec, _mm256_set1_epi8(0x03));
  if (!step0) {
    idx = _mm256_or_si256(idx, _mm256_or_si256(_mm256_and_si256(sb0, _mm256_set1_epi8(0x04)),
                                               _mm256_and_si256(sb1, _mm256_set1_epi8(0x08))));
  }
  return _mm256_shuffle_epi8(tab, idx);
}

static inline __m256i vtq_lut_b3_avx2(__m256i u_vec, __m256i sb0, __m256i sb1, bool step0) {
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  __m256i idx = _mm256_and_si256(u_vec, _mm256_set1_epi8(0x07));
  if (step0) return _mm256_shuffle_epi8(t01, idx);
  idx = _mm256_or_si256(idx, _mm256_and_si256(sb0, _mm256_set1_epi8(0x08)));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  return _mm256_blendv_epi8(_mm256_shuffle_epi8(t01, idx), _mm256_shuffle_epi8(t23, idx), sb1);
}

static inline __m256i vtq_lut_b4_avx2(__m256i u_vec, __m256i sb0, __m256i sb1, bool step0) {
  const __m256i idx = _mm256_and_si256(u_vec, _mm256_set1_epi8(0x0F));
  const __m256i p0 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b4[0])), idx);
  if (step0) return p0;
  const __m256i p1 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b4[1])), idx);
  const __m256i p2 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b4[2])), idx);
  const __m256i p3 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b4[3])), idx);
  return _mm256_blendv_epi8(_mm256_blendv_epi8(p0, p1, sb0), _mm256_blendv_epi8(p2, p3, sb0), sb1);
}

static inline __m256i vtq_lut_b5_avx2(__m256i u_vec, __m256i sb0, __m256i sb1, bool step0) {
  const __m256i idx5 = _mm256_and_si256(u_vec, _mm256_set1_epi8(0x1F));
  const __m256i bit4_to_7 = _mm256_slli_epi16(_mm256_and_si256(idx5, _mm256_set1_epi8(0x10)), 3);
  const __m256i ilo = _mm256_or_si256(idx5, bit4_to_7);
  const __m256i ihi = _mm256_xor_si256(ilo, _mm256_set1_epi8(static_cast<char>(0x80)));
  auto look1 = [&](int s) -> __m256i {
    const __m256i a = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b5[s][0])), ilo);
    const __m256i b = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b5[s][1])), ihi);
    return _mm256_or_si256(a, b);
  };
  const __m256i p0 = look1(0);
  if (step0) return p0;
  return _mm256_blendv_epi8(_mm256_blendv_epi8(p0, look1(1), sb0), _mm256_blendv_epi8(look1(2), look1(3), sb0), sb1);
}

// ---- VTQ_T3 0-ULP Fast (72 B Pre-Decoded) & Compact (50 B Canonical In-Register) AVX2 Policies --------------------

struct Vtq3FastPolicy {
  static constexpr size_t kBlkStride = 64ULL;
  static constexpr int kPrefetchDist = 2;

  struct RowView {
    const uint8_t* nib_base;
    const Vtq3FastMeta* meta;
    RowView(const uint8_t* row, int n_vtq)
        : nib_base(row),
          meta(reinterpret_cast<const Vtq3FastMeta*>(row + static_cast<size_t>(n_vtq) * 64ULL)) {}
    inline void prefetch(int b, int n_vtq) const {
      if (b + kPrefetchDist < n_vtq) {
        _mm_prefetch(reinterpret_cast<const char*>(nib_base + static_cast<size_t>(b + kPrefetchDist) * 64ULL),
                     _MM_HINT_T0);
      }
      if (((b & 3) == 0) && (b + 4 < n_vtq)) {
        _mm_prefetch(reinterpret_cast<const char*>(meta + b + 4), _MM_HINT_T0);
      }
    }
  };

  struct BlkState {
    const uint8_t* nib;
    float d;
    uint32_t sb1;
    uint32_t sgn;
  };

  static inline BlkState load_blk(const RowView& rv, int b) {
    const Vtq3FastMeta& mt = rv.meta[b];
    return {rv.nib_base + static_cast<size_t>(b) * 64ULL, mt.d_half, mt.sb1, mt.sgn};
  }

  template <int ST>
  static inline __m256i decode_st(const BlkState& bs, __m256i t01, __m256i t23) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bs.nib + ((ST >= 2) ? 32 : 0)));
    const __m256i idx = ((ST & 1) == 0)
                            ? _mm256_and_si256(raw, m0f)
                            : _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
    const __m256i sm = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(kVtqAvx2Tab.sgn_mask[(bs.sgn >> (4 * ST)) & 15u]));
    if constexpr (ST == 0) {
      (void)t23;
      return _mm256_sign_epi8(_mm256_shuffle_epi8(t01, idx), sm);
    } else {
      const __m256i bm = _mm256_load_si256(
          reinterpret_cast<const __m256i*>(kVtqAvx2Tab.sb1_mask[(bs.sb1 >> (4 * ST)) & 15u]));
      const __m256i w = _mm256_blendv_epi8(_mm256_shuffle_epi8(t01, idx), _mm256_shuffle_epi8(t23, idx), bm);
      return _mm256_sign_epi8(w, sm);
    }
  }
};

// 50 B canonical VTQ_T3 pure-YMM in-register decoder:
// - 2 vector loads (32B lo16 + 16B hi8 via vpmovzxdq) directly into the 4 64-bit slice lanes (ZERO GPR->YMM stalls!)
// - Zero serial trellis dependency across ST=0..3 (state bits live directly in lo_all bits 1 & 4 of prev step!)
// - Single-instruction vpsadbw XOR-parity computation
struct Vtq3CanonPolicy {
  static constexpr size_t kBlkStride = 50ULL;
  static constexpr int kPrefetchDist = 2;

  struct RowView {
    const uint8_t* base;
    RowView(const uint8_t* row, int /*n_vtq*/) : base(row) {}
    inline void prefetch(int b, int n_vtq) const {
      if (b + kPrefetchDist < n_vtq) {
        _mm_prefetch(reinterpret_cast<const char*>(base + static_cast<size_t>(b + kPrefetchDist) * 50ULL),
                     _MM_HINT_T0);
      }
    }
  };

  struct BlkState {
    __m256i lo_all;
    __m256i hi_all;
    float d;
  };

  static inline BlkState load_blk(const RowView& rv, int b) {
    const uint8_t* blk = rv.base + static_cast<size_t>(b) * 50ULL;
    const uint8_t* pay = blk + 2;
    return {
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay)),
        _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pay + 32))),
        0.5f * f16_ptr_to_f32(blk),
    };
  }

  template <int ST>
  static inline __m256i decode_st(const BlkState& bs, __m256i t01, __m256i t23) {
    const __m256i lo_all = bs.lo_all;
    const __m256i hi_all = bs.hi_all;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one64 = _mm256_set1_epi64x(1LL);

    __m256i lo_cur;
    if constexpr (ST == 0) lo_cur = lo_all;
    else lo_cur = _mm256_srli_epi64(lo_all, 16 * ST);
    __m256i hi_s;
    if constexpr (ST == 0) hi_s = _mm256_slli_epi64(hi_all, 16);
    else if constexpr (ST == 1) hi_s = _mm256_slli_epi64(hi_all, 8);
    else if constexpr (ST == 2) hi_s = hi_all;
    else hi_s = _mm256_srli_epi64(hi_all, 8);

    const __m256i vw = _mm256_or_si256(
        _mm256_and_si256(lo_cur, _mm256_set1_epi64x(0xFFFFLL)),
        _mm256_and_si256(hi_s, _mm256_set1_epi64x(0xFF0000LL)));
    const __m256i vinv = _mm256_sub_epi64(zero, _mm256_and_si256(lo_cur, one64));
    const __m256i vsign8 = _mm256_or_si256(vinv, _mm256_set1_epi8(1));
    const __m256i vn = _mm256_xor_si256(vw, vinv);

    const __m256i vlo = _mm256_srli_epi64(vn, 1);
    const __m256i vhi = _mm256_slli_epi64(vn, 19);
    const __m256i x = _mm256_and_si256(_mm256_blend_epi32(vlo, vhi, 0xAA), _mm256_set1_epi32(0xFFF));
    const __m256i t = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 10)), _mm256_set1_epi32(0x003F003F));
    const __m256i u = _mm256_and_si256(_mm256_or_si256(t, _mm256_slli_epi32(t, 5)), _mm256_set1_epi32(0x07070707));

    const __m256i u7_hi = _mm256_and_si256(_mm256_slli_epi64(u, 1), _mm256_set1_epi64x(0x0600000000000000LL));
    const __m256i u_base = _mm256_or_si256(_mm256_and_si256(u, _mm256_set1_epi64x(0x00FFFFFFFFFFFFFFLL)), u7_hi);
    const __m256i b0 = _mm256_and_si256(u_base, _mm256_set1_epi64x(0x0001010101010101LL));
    const __m256i par = _mm256_and_si256(
        _mm256_slli_epi64(_mm256_sad_epu8(b0, zero), 56),
        _mm256_set1_epi64x(0x0100000000000000LL));
    __m256i idx = _mm256_or_si256(u_base, par);

    if constexpr (ST == 0) {
      (void)t23;
      return _mm256_sign_epi8(_mm256_shuffle_epi8(t01, idx), vsign8);
    } else {
      __m256i lo_prev;
      if constexpr (ST == 1) lo_prev = lo_all;
      else lo_prev = _mm256_srli_epi64(lo_all, 16 * (ST - 1));
      const __m256i sb0 = _mm256_sub_epi64(zero, _mm256_and_si256(_mm256_srli_epi64(lo_prev, 1), one64));
      const __m256i sb1 = _mm256_sub_epi64(zero, _mm256_and_si256(_mm256_srli_epi64(lo_prev, 4), one64));
      idx = _mm256_or_si256(idx, _mm256_and_si256(sb0, _mm256_set1_epi8(0x08)));
      const __m256i s_even = _mm256_blendv_epi8(_mm256_shuffle_epi8(t01, idx), _mm256_shuffle_epi8(t23, idx), sb1);
      return _mm256_sign_epi8(s_even, vsign8);
    }
  }
};

static inline void vtq3_canon_decode_blk_i8_avx2(const uint8_t* blk, __m256i (&qs)[4]) {
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const uint8_t* pay = blk + 2;
  const Vtq3CanonPolicy::BlkState bs{
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay)),
      _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pay + 32))),
      0.0f,
  };
  qs[0] = Vtq3CanonPolicy::decode_st<0>(bs, t01, t23);
  qs[1] = Vtq3CanonPolicy::decode_st<1>(bs, t01, t23);
  qs[2] = Vtq3CanonPolicy::decode_st<2>(bs, t01, t23);
  qs[3] = Vtq3CanonPolicy::decode_st<3>(bs, t01, t23);
}

// ---- VTQ_T2 0-ULP Fast40 (40 B Pre-Decoded) & Compact (34 B Canonical Zero-Trellis) AVX2 Policies -----------------

struct Vtq2FastPolicy {
  static constexpr size_t kBlkStride = 32ULL;
  static constexpr int kPrefetchDist = 4;

  struct RowView {
    const uint8_t* codes_base;
    const Vtq2FastMeta* meta;
    RowView(const uint8_t* row, int n_vtq)
        : codes_base(row),
          meta(reinterpret_cast<const Vtq2FastMeta*>(row + static_cast<size_t>(n_vtq) * 32ULL)) {}
    inline void prefetch(int b, int n_vtq) const {
      if (b + kPrefetchDist < n_vtq) {
        _mm_prefetch(reinterpret_cast<const char*>(codes_base + static_cast<size_t>(b + kPrefetchDist) * 32ULL),
                     _MM_HINT_T0);
      }
      if (b + 8 < n_vtq) {
        _mm_prefetch(reinterpret_cast<const char*>(meta + b + 8), _MM_HINT_T0);
      }
    }
  };

  struct BlkState {
    const uint8_t* codes;
    float d;
    uint32_t s0;
    uint32_t s1;
    uint32_t sgn;
  };

  static inline BlkState load_blk(const RowView& rv, int b) {
    const Vtq2FastMeta& mt = rv.meta[b];
    const float d = 0.5f * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(mt.d_f16))));
    return {rv.codes_base + static_cast<size_t>(b) * 32ULL, d, mt.s0_bits, mt.s1_bits, mt.sgn_bits};
  }

  template <int ST>
  static inline __m256i decode_st(const BlkState& bs, __m256i tb2) {
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bs.codes));
    __m256i idx;
    if constexpr (ST == 0) {
      idx = _mm256_and_si256(raw, m03);
    } else {
      idx = _mm256_and_si256(_mm256_srli_epi16(raw, 2 * ST), m03);
      const __m256i s0m = _mm256_load_si256(
          reinterpret_cast<const __m256i*>(kVtqAvx2Tab.s0_or_mask[(bs.s0 >> (4 * ST)) & 15u]));
      const __m256i s1m = _mm256_load_si256(
          reinterpret_cast<const __m256i*>(kVtqAvx2Tab.s1_or_mask[(bs.s1 >> (4 * ST)) & 15u]));
      idx = _mm256_or_si256(_mm256_or_si256(idx, s0m), s1m);
    }
    const __m256i sm = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(kVtqAvx2Tab.sgn_mask[(bs.sgn >> (4 * ST)) & 15u]));
    return _mm256_sign_epi8(_mm256_shuffle_epi8(tb2, idx), sm);
  }
};

// 34 B canonical VTQ_T2 pure-YMM zero-trellis streaming decoder:
// - Single 32B vector load directly into the 4 64-bit slice lanes (ZERO GPR->YMM stalls!)
// - Zero serial trellis dependency across ST=0..3: sb0=(lo_prev>>1)&1, sb1=(lo_prev>>3)&1!
// - Single vpshufb lookup covering all 4 states (ZERO blendv!)
struct Vtq2CanonPolicy {
  static constexpr size_t kBlkStride = 34ULL;
  static constexpr int kPrefetchDist = 3;

  struct RowView {
    const uint8_t* base;
    RowView(const uint8_t* row, int /*n_vtq*/) : base(row) {}
    inline void prefetch(int b, int n_vtq) const {
      if (b + kPrefetchDist < n_vtq) {
        _mm_prefetch(reinterpret_cast<const char*>(base + static_cast<size_t>(b + kPrefetchDist) * 34ULL),
                     _MM_HINT_T0);
      }
    }
  };

  struct BlkState {
    __m256i lo_all;
    float d;
  };

  static inline BlkState load_blk(const RowView& rv, int b) {
    const uint8_t* blk = rv.base + static_cast<size_t>(b) * 34ULL;
    return {
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2)),
        0.5f * f16_ptr_to_f32(blk),
    };
  }

  template <int ST>
  static inline __m256i decode_st(const BlkState& bs, __m256i tb2) {
    const __m256i lo_all = bs.lo_all;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one64 = _mm256_set1_epi64x(1LL);

    __m256i lo_cur;
    if constexpr (ST == 0) lo_cur = lo_all;
    else lo_cur = _mm256_srli_epi64(lo_all, 16 * ST);

    const __m256i vinv = _mm256_sub_epi64(zero, _mm256_and_si256(lo_cur, one64));
    const __m256i vsign8 = _mm256_or_si256(vinv, _mm256_set1_epi8(1));
    const __m256i vn = _mm256_xor_si256(lo_cur, vinv);

    const __m256i vlo = _mm256_srli_epi64(vn, 1);
    const __m256i vhi = _mm256_slli_epi64(vn, 23);
    const __m256i x = _mm256_and_si256(_mm256_blend_epi32(vlo, vhi, 0xAA), _mm256_set1_epi32(0xFF));
    const __m256i t = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 12)), _mm256_set1_epi32(0x000F000F));
    const __m256i u = _mm256_and_si256(_mm256_or_si256(t, _mm256_slli_epi32(t, 6)), _mm256_set1_epi32(0x03030303));

    const __m256i u7_hi = _mm256_and_si256(_mm256_slli_epi64(u, 1), _mm256_set1_epi64x(0x0200000000000000LL));
    const __m256i u_base = _mm256_or_si256(_mm256_and_si256(u, _mm256_set1_epi64x(0x00FFFFFFFFFFFFFFLL)), u7_hi);
    const __m256i b0 = _mm256_and_si256(u_base, _mm256_set1_epi64x(0x0001010101010101LL));
    const __m256i par = _mm256_and_si256(
        _mm256_slli_epi64(_mm256_sad_epu8(b0, zero), 56),
        _mm256_set1_epi64x(0x0100000000000000LL));
    __m256i idx = _mm256_or_si256(u_base, par);

    if constexpr (ST > 0) {
      __m256i lo_prev;
      if constexpr (ST == 1) lo_prev = lo_all;
      else lo_prev = _mm256_srli_epi64(lo_all, 16 * (ST - 1));
      const __m256i sb0 = _mm256_sub_epi64(zero, _mm256_and_si256(_mm256_srli_epi64(lo_prev, 1), one64));
      const __m256i sb1 = _mm256_sub_epi64(zero, _mm256_and_si256(_mm256_srli_epi64(lo_prev, 3), one64));
      idx = _mm256_or_si256(
          idx,
          _mm256_or_si256(_mm256_and_si256(sb0, _mm256_set1_epi8(0x04)),
                          _mm256_and_si256(sb1, _mm256_set1_epi8(0x08))));
    }
    return _mm256_sign_epi8(_mm256_shuffle_epi8(tb2, idx), vsign8);
  }
};

static inline void vtq2_canon_decode_blk_i8_avx2(const uint8_t* blk, __m256i (&qs)[4]) {
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const Vtq2CanonPolicy::BlkState bs{
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2)),
      0.0f,
  };
  qs[0] = Vtq2CanonPolicy::decode_st<0>(bs, tb2);
  qs[1] = Vtq2CanonPolicy::decode_st<1>(bs, tb2);
  qs[2] = Vtq2CanonPolicy::decode_st<2>(bs, tb2);
  qs[3] = Vtq2CanonPolicy::decode_st<3>(bs, tb2);
}

template <int TYPE>
static inline void vtq_decode_blk_i8_avx2(const uint8_t* blk, __m256i (&qs)[4]) {
  if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
    vtq3_canon_decode_blk_i8_avx2(blk, qs);
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
    vtq2_canon_decode_blk_i8_avx2(blk, qs);
  } else {
    const uint8_t* pay = blk + 2;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one64 = _mm256_set1_epi64x(1LL);
    __m256i sb0 = zero;
    __m256i sb1 = zero;

    // Wave E.3.2: Pure-AVX2 block loads & 4x4 u32 transpose (ZERO scalar rd_u16_le/rd_u32_le and ZERO GPR->YMM crossings!)
    __m256i lo_all = zero;
    __m256i hi16_all = zero;
    __m256i hi32_all = zero;
    __m128i w32_st[4] = {};
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
      lo_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      lo_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
      hi16_all = _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pay + 32)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      lo_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
      hi32_all = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pay + 32)));
      hi16_all = _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pay + 48)));
    } else {
      const __m256i p01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
      const __m256i p23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay + 32));
      const __m256i t01 = _mm256_unpacklo_epi32(p01, p23);
      const __m256i t23 = _mm256_unpackhi_epi32(p01, p23);
      const __m128i r0 = _mm256_castsi256_si128(t01);
      const __m128i r1 = _mm256_extracti128_si256(t01, 1);
      const __m128i r2 = _mm256_castsi256_si128(t23);
      const __m128i r3 = _mm256_extracti128_si256(t23, 1);
      w32_st[0] = _mm_unpacklo_epi32(r0, r1);
      w32_st[1] = _mm_unpackhi_epi32(r0, r1);
      w32_st[2] = _mm_unpacklo_epi32(r2, r3);
      w32_st[3] = _mm_unpackhi_epi32(r2, r3);
      if constexpr (TYPE == vx::quant::vtq::kVTQ_T5) {
        hi32_all = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pay + 64)));
      }
    }
    (void)lo_all;
    (void)hi16_all;
    (void)hi32_all;
    (void)w32_st;

    constexpr int kBaseB = (TYPE == vx::quant::vtq::kVTQ_T2 || TYPE == vx::quant::vtq::kVTQ_T2P5) ? 2
                         : (TYPE == vx::quant::vtq::kVTQ_T3P5)                                    ? 3
                         : (TYPE == vx::quant::vtq::kVTQ_T4)                                      ? 4
                                                                                                  : 5;
    constexpr int kHiShift = 1 + 4 * kBaseB;
    constexpr uint64_t kU7HiMask = ((1ull << kBaseB) - 2ull) << 56;

    auto decode_step = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      __m256i vw;
      if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
        __m256i lo_cur;
        if constexpr (ST == 0) lo_cur = lo_all;
        else lo_cur = _mm256_srli_epi64(lo_all, 16 * ST);
        vw = _mm256_and_si256(lo_cur, _mm256_set1_epi64x(0xFFFFLL));
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
        __m256i lo_cur;
        if constexpr (ST == 0) lo_cur = lo_all;
        else lo_cur = _mm256_srli_epi64(lo_all, 16 * ST);
        const __m256i hi_s = _mm256_slli_epi64(hi16_all, 16 - 4 * ST);
        vw = _mm256_or_si256(
            _mm256_and_si256(lo_cur, _mm256_set1_epi64x(0xFFFFLL)),
            _mm256_and_si256(hi_s, _mm256_set1_epi64x(0xF0000LL)));
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
        __m256i lo_cur;
        if constexpr (ST == 0) lo_cur = lo_all;
        else lo_cur = _mm256_srli_epi64(lo_all, 16 * ST);
        __m256i mid_s;
        if constexpr (ST == 0) mid_s = _mm256_slli_epi64(hi32_all, 16);
        else if constexpr (ST == 1) mid_s = _mm256_slli_epi64(hi32_all, 8);
        else if constexpr (ST == 2) mid_s = hi32_all;
        else mid_s = _mm256_srli_epi64(hi32_all, 8);
        const __m256i hi_s = _mm256_slli_epi64(hi16_all, 24 - 4 * ST);
        vw = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_and_si256(lo_cur, _mm256_set1_epi64x(0xFFFFLL)),
                _mm256_and_si256(mid_s, _mm256_set1_epi64x(0xFF0000LL))),
            _mm256_and_si256(hi_s, _mm256_set1_epi64x(0xF000000LL)));
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) {
        vw = _mm256_cvtepu32_epi64(w32_st[ST]);
      } else {
        const __m256i hi_s = _mm256_slli_epi64(hi32_all, 32 - 8 * ST);
        vw = _mm256_or_si256(
            _mm256_cvtepu32_epi64(w32_st[ST]),
            _mm256_and_si256(hi_s, _mm256_set1_epi64x(static_cast<long long>(0xFF00000000ULL))));
      }

      const __m256i vc = _mm256_and_si256(vw, one64);
      const __m256i vinv = _mm256_sub_epi64(zero, vc);
      const __m256i vsign8 = _mm256_or_si256(vinv, _mm256_set1_epi8(1));
      const __m256i vn = _mm256_xor_si256(vw, vinv);

      const __m256i vlo = _mm256_srli_epi64(vn, 1);
      const __m256i vhi = _mm256_slli_epi64(_mm256_srli_epi64(vn, kHiShift), 32);
      __m256i u_vec = vtq_unpack4_b_avx2<kBaseB>(_mm256_blend_epi32(vlo, vhi, 0xAA));

      if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
        const __m256i h4 = _mm256_and_si256(_mm256_srli_epi32(vn, 16), _mm256_set1_epi32(0xF));
        const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_mullo_epi32(h4, _mm256_set1_epi32(0x00204081)),
                                                              _mm256_set1_epi32(0x01010101)),
                                             2);
        u_vec = _mm256_or_si256(u_vec, _mm256_and_si256(hb, _mm256_set1_epi64x(0x0000000004040404LL)));
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
        const __m256i h4 = _mm256_and_si256(_mm256_srli_epi32(vn, 24), _mm256_set1_epi32(0xF));
        const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_mullo_epi32(h4, _mm256_set1_epi32(0x00204081)),
                                                              _mm256_set1_epi32(0x01010101)),
                                             3);
        u_vec = _mm256_or_si256(u_vec, _mm256_and_si256(hb, _mm256_set1_epi64x(0x0000000008080808LL)));
      }

      const __m256i u7_hi = _mm256_and_si256(_mm256_slli_epi64(u_vec, 1),
                                             _mm256_set1_epi64x(static_cast<long long>(kU7HiMask)));
      const __m256i u_base = _mm256_or_si256(_mm256_and_si256(u_vec, _mm256_set1_epi64x(0x00FFFFFFFFFFFFFFLL)), u7_hi);
      const __m256i b0 = _mm256_and_si256(u_base, _mm256_set1_epi64x(0x0001010101010101LL));
      const __m256i par = _mm256_and_si256(
          _mm256_slli_epi64(_mm256_sad_epu8(b0, zero), 56),
          _mm256_set1_epi64x(0x0100000000000000LL));
      u_vec = _mm256_or_si256(u_base, par);

      constexpr bool step0 = (ST == 0);
      __m256i s_even;
      if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
        s_even = vtq_lut_b2_avx2(u_vec, sb0, sb1, step0);
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
        s_even = _mm256_blend_epi32(vtq_lut_b3_avx2(u_vec, sb0, sb1, step0),
                                    vtq_lut_b2_avx2(u_vec, sb0, sb1, step0), 0xAA);
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
        s_even = _mm256_blend_epi32(vtq_lut_b4_avx2(u_vec, sb0, sb1, step0),
                                    vtq_lut_b3_avx2(u_vec, sb0, sb1, step0), 0xAA);
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) {
        s_even = vtq_lut_b4_avx2(u_vec, sb0, sb1, step0);
      } else {
        s_even = vtq_lut_b5_avx2(u_vec, sb0, sb1, step0);
      }

      qs[ST] = _mm256_sign_epi8(s_even, vsign8);
      if constexpr (ST < 3) {
        const __m256i u_raw = _mm256_xor_si256(u_vec, vinv);
        sb0 = _mm256_sub_epi64(zero, _mm256_and_si256(u_raw, one64));
        sb1 = _mm256_sub_epi64(zero, _mm256_and_si256(_mm256_srli_epi64(u_raw, 8), one64));
      }
    };
    decode_step(std::integral_constant<int, 0>{});
    decode_step(std::integral_constant<int, 1>{});
    decode_step(std::integral_constant<int, 2>{});
    decode_step(std::integral_constant<int, 3>{});
  }
}

template <int TYPE>
static inline void dot_vtq_w1w3_q8_2rows_nt1(const uint8_t* r1_0, const uint8_t* r1_1,
                                             const uint8_t* r3_0, const uint8_t* r3_1,
                                             const Q8Data32* qx_arr, const float* sx_arr,
                                             int n_sub_blocks, float& g0, float& u0, float& g1, float& u1) {
  constexpr size_t BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int n_vtq = n_sub_blocks / 4;
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 ag0 = _mm256_setzero_ps(), au0 = _mm256_setzero_ps();
  __m256 ag1 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    const size_t off = static_cast<size_t>(b) * BB;
    if (b + 2 < n_vtq) {
      const size_t poff = static_cast<size_t>(b + 2) * BB;
      _mm_prefetch(reinterpret_cast<const char*>(r1_0 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r1_1 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r3_0 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r3_1 + poff), _MM_HINT_T0);
    }
    const __m256i qxv[4] = {
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].q)),
    };
    const __m256i qxa[4] = {
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].a)),
    };
    const float sx[4] = {sx_arr[b * 4 + 0], sx_arr[b * 4 + 1], sx_arr[b * 4 + 2], sx_arr[b * 4 + 3]};

    auto accum_blk = [&](const uint8_t* blk, __m256& acc) {
      const float d = 0.5f * f16_ptr_to_f32(blk);
      __m256i qs[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk, qs);
      for (int st = 0; st < 4; ++st) {
        const __m256i prod = _mm256_madd_epi16(
            _mm256_maddubs_epi16(qxa[st], _mm256_sign_epi8(qs[st], qxv[st])), ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(d * sx[st]), acc);
      }
    };
    accum_blk(r1_0 + off, ag0);
    accum_blk(r1_1 + off, ag1);
    accum_blk(r3_0 + off, au0);
    accum_blk(r3_1 + off, au1);
  }
  g0 = hsum256_ps(ag0);
  u0 = hsum256_ps(au0);
  g1 = hsum256_ps(ag1);
  u1 = hsum256_ps(au1);
}

template <int TYPE, int NT>
static inline void dot_vtq_w1w3_q8_nt(const uint8_t* r1, const uint8_t* r3,
                                      const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                      int n_sub_blocks, float* out_g, float* out_u) {
  constexpr size_t BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int n_vtq = n_sub_blocks / 4;
  const __m256i ones16 = _mm256_set1_epi16(1);

  auto run_mat = [&](const uint8_t* row, float* out) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < n_vtq; ++b) {
      const uint8_t* blk = row + static_cast<size_t>(b) * BB;
      const float d = 0.5f * f16_ptr_to_f32(blk);
      __m256i qs[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk, qs);
      for (int st = 0; st < 4; ++st) {
        const int sb = b * 4 + st;
        for (int t = 0; t < NT; ++t) {
          const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
          const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
          const __m256i pg = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs[st], qx)), ones16);
          acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_set1_ps(d * s_ptrs[t][sb]), acc[t]);
        }
      }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
  };
  run_mat(r1, out_g);
  run_mat(r3, out_u);
}

template <int TYPE>
static inline void dot_vtq_w2_q14_2rows_nt1(const uint8_t* row0, const uint8_t* row1,
                                            const Q14Split32* qx_arr, const float* sx_arr,
                                            int n_sub_blocks, float& out0, float& out1) {
  constexpr size_t BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int n_vtq = n_sub_blocks / 4;
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i c128_16 = _mm256_set1_epi16(128);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    const size_t off = static_cast<size_t>(b) * BB;
    if (b + 2 < n_vtq) {
      const size_t poff = static_cast<size_t>(b + 2) * BB;
      _mm_prefetch(reinterpret_cast<const char*>(row0 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(row1 + poff), _MM_HINT_T0);
    }
    const uint8_t* b0 = row0 + off;
    const uint8_t* b1 = row1 + off;
    const float d0 = 0.5f * f16_ptr_to_f32(b0);
    const float d1 = 0.5f * f16_ptr_to_f32(b1);
    __m256i qs0[4], qs1[4];
    vtq_decode_blk_i8_avx2<TYPE>(b0, qs0);
    vtq_decode_blk_i8_avx2<TYPE>(b1, qs1);

    for (int st = 0; st < 4; ++st) {
      const int sb = b * 4 + st;
      const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].hi));
      const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].lo));
      const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].sgn));
      const float sx = sx_arr[sb];

      const __m256i ws0 = _mm256_sign_epi8(qs0[st], qsgn);
      const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), c128_16);
      const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
      const __m256i p0 = _mm256_add_epi32(ph0, pl0);
      acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0);

      const __m256i ws1 = _mm256_sign_epi8(qs1[st], qsgn);
      const __m256i ph1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws1), c128_16);
      const __m256i pl1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws1), ones16);
      const __m256i p1 = _mm256_add_epi32(ph1, pl1);
      acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1);
    }
  }
  out0 = hsum256_ps(acc0);
  out1 = hsum256_ps(acc1);
}

template <int TYPE, int NT>
static inline void dot_vtq_w2_q14_nt(const uint8_t* row,
                                     const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                     int n_sub_blocks, float* out) {
  constexpr size_t BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int n_vtq = n_sub_blocks / 4;
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i c128_16 = _mm256_set1_epi16(128);
  __m256 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * BB;
    const float d = 0.5f * f16_ptr_to_f32(blk);
    __m256i qs[4];
    vtq_decode_blk_i8_avx2<TYPE>(blk, qs);
    for (int st = 0; st < 4; ++st) {
      const int sb = b * 4 + st;
      for (int t = 0; t < NT; ++t) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
        const __m256i ws = _mm256_sign_epi8(qs[st], qsgn);
        const __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws), c128_16);
        const __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws), ones16);
        const __m256i p14 = _mm256_add_epi32(ph, pl);
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p14), _mm256_set1_ps(d * s_ptrs[t][sb]), acc[t]);
      }
    }
  }
  for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
}

template <int TYPE>
static inline void dot_vtq_w2_q8_2rows_nt1(const uint8_t* row0, const uint8_t* row1,
                                           const Q8Data32* qx_arr, const float* sx_arr,
                                           int n_sub_blocks, float& out0, float& out1) {
  constexpr size_t BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int n_vtq = n_sub_blocks / 4;
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    const size_t off = static_cast<size_t>(b) * BB;
    if (b + 2 < n_vtq) {
      const size_t poff = static_cast<size_t>(b + 2) * BB;
      _mm_prefetch(reinterpret_cast<const char*>(row0 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(row1 + poff), _MM_HINT_T0);
    }
    const uint8_t* b0 = row0 + off;
    const uint8_t* b1 = row1 + off;
    const float d0 = 0.5f * f16_ptr_to_f32(b0);
    const float d1 = 0.5f * f16_ptr_to_f32(b1);
    __m256i qs0[4], qs1[4];
    vtq_decode_blk_i8_avx2<TYPE>(b0, qs0);
    vtq_decode_blk_i8_avx2<TYPE>(b1, qs1);

    for (int st = 0; st < 4; ++st) {
      const int sb = b * 4 + st;
      const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].q));
      const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].a));
      const float sx = sx_arr[sb];
      const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs0[st], qx)), ones16);
      const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs1[st], qx)), ones16);
      acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1);
    }
  }
  out0 = hsum256_ps(acc0);
  out1 = hsum256_ps(acc1);
}

template <int TYPE, int NT>
static inline void dot_vtq_w2_q8_nt(const uint8_t* row,
                                    const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                    int n_sub_blocks, float* out) {
  constexpr size_t BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int n_vtq = n_sub_blocks / 4;
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * BB;
    const float d = 0.5f * f16_ptr_to_f32(blk);
    __m256i qs[4];
    vtq_decode_blk_i8_avx2<TYPE>(blk, qs);
    for (int st = 0; st < 4; ++st) {
      const int sb = b * 4 + st;
      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs[st], qx)), ones16);
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * s_ptrs[t][sb]), acc[t]);
      }
    }
  }
  for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
}

// ---- Unified VTQ_T3 0-ULP AVX2 Kernels (Vtq3FastPolicy [72 B] & Vtq3CanonPolicy [50 B], Zero-Spill Per-Step!) -------

template <typename Policy>
static inline void dot_vtq3_w1w3_q8_2rows_nt1(const uint8_t* r1_0, const uint8_t* r1_1,
                                              const uint8_t* r3_0, const uint8_t* r3_1,
                                              const Q8Data32* qx_arr, const float* sx_arr,
                                              int n_sub_blocks, float& g0, float& u0, float& g1, float& u1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView v1_0(r1_0, n_vtq);
  const typename Policy::RowView v1_1(r1_1, n_vtq);
  const typename Policy::RowView v3_0(r3_0, n_vtq);
  const typename Policy::RowView v3_1(r3_1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 ag0 = _mm256_setzero_ps(), au0 = _mm256_setzero_ps();
  __m256 ag1 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    v1_0.prefetch(b, n_vtq);
    v1_1.prefetch(b, n_vtq);
    v3_0.prefetch(b, n_vtq);
    v3_1.prefetch(b, n_vtq);
    const __m256i qxv[4] = {
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].q)),
    };
    const __m256i qxa[4] = {
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].a)),
    };
    const float sx[4] = {sx_arr[b * 4 + 0], sx_arr[b * 4 + 1], sx_arr[b * 4 + 2], sx_arr[b * 4 + 3]};

    auto accum_blk = [&](const typename Policy::RowView& rv, __m256& acc) {
      const auto bs = Policy::load_blk(rv, b);
      const float d = bs.d;
      auto do_st = [&](auto st_c) {
        constexpr int ST = decltype(st_c)::value;
        const __m256i qs = Policy::template decode_st<ST>(bs, t01, t23);
        const __m256i prod = _mm256_madd_epi16(
            _mm256_maddubs_epi16(qxa[ST], _mm256_sign_epi8(qs, qxv[ST])), ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(d * sx[ST]), acc);
      };
      do_st(std::integral_constant<int, 0>{});
      do_st(std::integral_constant<int, 1>{});
      do_st(std::integral_constant<int, 2>{});
      do_st(std::integral_constant<int, 3>{});
    };
    accum_blk(v1_0, ag0);
    accum_blk(v1_1, ag1);
    accum_blk(v3_0, au0);
    accum_blk(v3_1, au1);
  }
  g0 = hsum256_ps(ag0);
  u0 = hsum256_ps(au0);
  g1 = hsum256_ps(ag1);
  u1 = hsum256_ps(au1);
}

// 2-row fused W1/W3 kernel for NT = 2, 3, 4 (W1 then W3 sequentially keeps <= 8 accumulators -> ZERO YMM spills!)
template <typename Policy, int NT>
static inline void dot_vtq3_w1w3_q8_2rows_nt(const uint8_t* r1_0, const uint8_t* r1_1,
                                             const uint8_t* r3_0, const uint8_t* r3_1,
                                             const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                             int n_sub_blocks,
                                             float* out_g0, float* out_u0, float* out_g1, float* out_u1) {
  const int n_vtq = n_sub_blocks / 4;
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i ones16 = _mm256_set1_epi16(1);

  auto run_2rows = [&](const uint8_t* row0, const uint8_t* row1, float* out0, float* out1) {
    const typename Policy::RowView rv0(row0, n_vtq);
    const typename Policy::RowView rv1(row1, n_vtq);
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
      acc0[t] = _mm256_setzero_ps();
      acc1[t] = _mm256_setzero_ps();
    }
    for (int b = 0; b < n_vtq; ++b) {
      rv0.prefetch(b, n_vtq);
      rv1.prefetch(b, n_vtq);
      const auto bs0 = Policy::load_blk(rv0, b);
      const auto bs1 = Policy::load_blk(rv1, b);
      const float d0 = bs0.d;
      const float d1 = bs1.d;
      auto do_st = [&](auto st_c) {
        constexpr int ST = decltype(st_c)::value;
        const __m256i qs0 = Policy::template decode_st<ST>(bs0, t01, t23);
        const __m256i qs1 = Policy::template decode_st<ST>(bs1, t01, t23);
        const int sb = b * 4 + ST;
        for (int t = 0; t < NT; ++t) {
          const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
          const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
          const float sx = s_ptrs[t][sb];
          const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs0, qx)), ones16);
          const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs1, qx)), ones16);
          acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0[t]);
          acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1[t]);
        }
      };
      do_st(std::integral_constant<int, 0>{});
      do_st(std::integral_constant<int, 1>{});
      do_st(std::integral_constant<int, 2>{});
      do_st(std::integral_constant<int, 3>{});
    }
    for (int t = 0; t < NT; ++t) {
      out0[t] = hsum256_ps(acc0[t]);
      out1[t] = hsum256_ps(acc1[t]);
    }
  };
  run_2rows(r1_0, r1_1, out_g0, out_g1);
  run_2rows(r3_0, r3_1, out_u0, out_u1);
}

template <typename Policy, int NT>
static inline void dot_vtq3_w1w3_q8_nt(const uint8_t* r1, const uint8_t* r3,
                                       const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                       int n_sub_blocks, float* out_g, float* out_u) {
  const int n_vtq = n_sub_blocks / 4;
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i ones16 = _mm256_set1_epi16(1);

  auto run_mat = [&](const uint8_t* row, float* out) {
    const typename Policy::RowView rv(row, n_vtq);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < n_vtq; ++b) {
      rv.prefetch(b, n_vtq);
      const auto bs = Policy::load_blk(rv, b);
      const float d = bs.d;
      auto do_st = [&](auto st_c) {
        constexpr int ST = decltype(st_c)::value;
        const __m256i qs = Policy::template decode_st<ST>(bs, t01, t23);
        const int sb = b * 4 + ST;
        for (int t = 0; t < NT; ++t) {
          const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
          const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
          const __m256i pg = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs, qx)), ones16);
          acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_set1_ps(d * s_ptrs[t][sb]), acc[t]);
        }
      };
      do_st(std::integral_constant<int, 0>{});
      do_st(std::integral_constant<int, 1>{});
      do_st(std::integral_constant<int, 2>{});
      do_st(std::integral_constant<int, 3>{});
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
  };
  run_mat(r1, out_g);
  run_mat(r3, out_u);
}

template <typename Policy>
static inline void dot_vtq3_w2_q14_2rows_nt1(const uint8_t* row0, const uint8_t* row1,
                                             const Q14Split32* qx_arr, const float* sx_arr,
                                             int n_sub_blocks, float& out0, float& out1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv0(row0, n_vtq);
  const typename Policy::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i c128_16 = _mm256_set1_epi16(128);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = Policy::load_blk(rv0, b);
    const auto bs1 = Policy::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = Policy::template decode_st<ST>(bs0, t01, t23);
      const __m256i qs1 = Policy::template decode_st<ST>(bs1, t01, t23);
      const int sb = b * 4 + ST;
      const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].hi));
      const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].lo));
      const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].sgn));
      const float sx = sx_arr[sb];

      const __m256i ws0 = _mm256_sign_epi8(qs0, qsgn);
      const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), c128_16);
      const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
      const __m256i p0 = _mm256_add_epi32(ph0, pl0);
      acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0);

      const __m256i ws1 = _mm256_sign_epi8(qs1, qsgn);
      const __m256i ph1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws1), c128_16);
      const __m256i pl1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws1), ones16);
      const __m256i p1 = _mm256_add_epi32(ph1, pl1);
      acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1);
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  out0 = hsum256_ps(acc0);
  out1 = hsum256_ps(acc1);
}

// 2-row fused W2 Q14 kernel for NT = 2, 3, 4 (1-sign Q14Split32 + per-step streaming decode -> ZERO spills!)
template <typename Policy, int NT>
static inline void dot_vtq3_w2_q14_2rows_nt(const uint8_t* row0, const uint8_t* row1,
                                            const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                            int n_sub_blocks, float* out0, float* out1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv0(row0, n_vtq);
  const typename Policy::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i c128_16 = _mm256_set1_epi16(128);
  __m256 acc0[NT], acc1[NT];
  for (int t = 0; t < NT; ++t) {
    acc0[t] = _mm256_setzero_ps();
    acc1[t] = _mm256_setzero_ps();
  }

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = Policy::load_blk(rv0, b);
    const auto bs1 = Policy::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = Policy::template decode_st<ST>(bs0, t01, t23);
      const __m256i qs1 = Policy::template decode_st<ST>(bs1, t01, t23);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
        const float sx = s_ptrs[t][sb];

        const __m256i ws0 = _mm256_sign_epi8(qs0, qsgn);
        const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), c128_16);
        const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
        const __m256i p0 = _mm256_add_epi32(ph0, pl0);
        acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0[t]);

        const __m256i ws1 = _mm256_sign_epi8(qs1, qsgn);
        const __m256i ph1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws1), c128_16);
        const __m256i pl1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws1), ones16);
        const __m256i p1 = _mm256_add_epi32(ph1, pl1);
        acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) {
    out0[t] = hsum256_ps(acc0[t]);
    out1[t] = hsum256_ps(acc1[t]);
  }
}

template <typename Policy, int NT>
static inline void dot_vtq3_w2_q14_nt(const uint8_t* row,
                                      const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                      int n_sub_blocks, float* out) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv(row, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i c128_16 = _mm256_set1_epi16(128);
  __m256 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv.prefetch(b, n_vtq);
    const auto bs = Policy::load_blk(rv, b);
    const float d = bs.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs = Policy::template decode_st<ST>(bs, t01, t23);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
        const __m256i ws = _mm256_sign_epi8(qs, qsgn);
        const __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws), c128_16);
        const __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws), ones16);
        const __m256i p14 = _mm256_add_epi32(ph, pl);
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p14), _mm256_set1_ps(d * s_ptrs[t][sb]), acc[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
}

template <typename Policy>
static inline void dot_vtq3_w2_q8_2rows_nt1(const uint8_t* row0, const uint8_t* row1,
                                            const Q8Data32* qx_arr, const float* sx_arr,
                                            int n_sub_blocks, float& out0, float& out1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv0(row0, n_vtq);
  const typename Policy::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = Policy::load_blk(rv0, b);
    const auto bs1 = Policy::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = Policy::template decode_st<ST>(bs0, t01, t23);
      const __m256i qs1 = Policy::template decode_st<ST>(bs1, t01, t23);
      const int sb = b * 4 + ST;
      const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].q));
      const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].a));
      const float sx = sx_arr[sb];
      const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs0, qx)), ones16);
      const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs1, qx)), ones16);
      acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1);
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  out0 = hsum256_ps(acc0);
  out1 = hsum256_ps(acc1);
}

// 2-row fused W2 Q8 kernel for NT = 2, 3, 4 (per-step streaming decode -> ZERO spills!)
template <typename Policy, int NT>
static inline void dot_vtq3_w2_q8_2rows_nt(const uint8_t* row0, const uint8_t* row1,
                                           const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                           int n_sub_blocks, float* out0, float* out1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv0(row0, n_vtq);
  const typename Policy::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0[NT], acc1[NT];
  for (int t = 0; t < NT; ++t) {
    acc0[t] = _mm256_setzero_ps();
    acc1[t] = _mm256_setzero_ps();
  }

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = Policy::load_blk(rv0, b);
    const auto bs1 = Policy::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = Policy::template decode_st<ST>(bs0, t01, t23);
      const __m256i qs1 = Policy::template decode_st<ST>(bs1, t01, t23);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
        const float sx = s_ptrs[t][sb];
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs0, qx)), ones16);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs1, qx)), ones16);
        acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0[t]);
        acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) {
    out0[t] = hsum256_ps(acc0[t]);
    out1[t] = hsum256_ps(acc1[t]);
  }
}

template <typename Policy, int NT>
static inline void dot_vtq3_w2_q8_nt(const uint8_t* row,
                                     const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                     int n_sub_blocks, float* out) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv(row, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv.prefetch(b, n_vtq);
    const auto bs = Policy::load_blk(rv, b);
    const float d = bs.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs = Policy::template decode_st<ST>(bs, t01, t23);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs, qx)), ones16);
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * s_ptrs[t][sb]), acc[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
}

// ---- Unified VTQ_T2 0-ULP AVX2 Kernels (Vtq2FastPolicy [40 B] & Vtq2CanonPolicy [34 B], Zero-Spill Per-Step!) -------

template <typename Policy>
static inline void dot_vtq2_w1w3_q8_2rows_nt1(const uint8_t* r1_0, const uint8_t* r1_1,
                                              const uint8_t* r3_0, const uint8_t* r3_1,
                                              const Q8Data32* qx_arr, const float* sx_arr,
                                              int n_sub_blocks, float& g0, float& u0, float& g1, float& u1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView v1_0(r1_0, n_vtq);
  const typename Policy::RowView v1_1(r1_1, n_vtq);
  const typename Policy::RowView v3_0(r3_0, n_vtq);
  const typename Policy::RowView v3_1(r3_1, n_vtq);
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 ag0 = _mm256_setzero_ps(), au0 = _mm256_setzero_ps();
  __m256 ag1 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    v1_0.prefetch(b, n_vtq);
    v1_1.prefetch(b, n_vtq);
    v3_0.prefetch(b, n_vtq);
    v3_1.prefetch(b, n_vtq);
    const __m256i qxv[4] = {
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].q)),
    };
    const __m256i qxa[4] = {
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].a)),
    };
    const float sx[4] = {sx_arr[b * 4 + 0], sx_arr[b * 4 + 1], sx_arr[b * 4 + 2], sx_arr[b * 4 + 3]};

    auto accum_blk = [&](const typename Policy::RowView& rv, __m256& acc) {
      const auto bs = Policy::load_blk(rv, b);
      const float d = bs.d;
      auto do_st = [&](auto st_c) {
        constexpr int ST = decltype(st_c)::value;
        const __m256i qs = Policy::template decode_st<ST>(bs, tb2);
        const __m256i prod = _mm256_madd_epi16(
            _mm256_maddubs_epi16(qxa[ST], _mm256_sign_epi8(qs, qxv[ST])), ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(d * sx[ST]), acc);
      };
      do_st(std::integral_constant<int, 0>{});
      do_st(std::integral_constant<int, 1>{});
      do_st(std::integral_constant<int, 2>{});
      do_st(std::integral_constant<int, 3>{});
    };
    accum_blk(v1_0, ag0);
    accum_blk(v1_1, ag1);
    accum_blk(v3_0, au0);
    accum_blk(v3_1, au1);
  }
  g0 = hsum256_ps(ag0);
  u0 = hsum256_ps(au0);
  g1 = hsum256_ps(ag1);
  u1 = hsum256_ps(au1);
}

template <typename Policy, int NT>
static inline void dot_vtq2_w1w3_q8_2rows_nt(const uint8_t* r1_0, const uint8_t* r1_1,
                                             const uint8_t* r3_0, const uint8_t* r3_1,
                                             const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                             int n_sub_blocks,
                                             float* out_g0, float* out_u0, float* out_g1, float* out_u1) {
  const int n_vtq = n_sub_blocks / 4;
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const __m256i ones16 = _mm256_set1_epi16(1);

  auto run_2rows = [&](const uint8_t* row0, const uint8_t* row1, float* out0, float* out1) {
    const typename Policy::RowView rv0(row0, n_vtq);
    const typename Policy::RowView rv1(row1, n_vtq);
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
      acc0[t] = _mm256_setzero_ps();
      acc1[t] = _mm256_setzero_ps();
    }
    for (int b = 0; b < n_vtq; ++b) {
      rv0.prefetch(b, n_vtq);
      rv1.prefetch(b, n_vtq);
      const auto bs0 = Policy::load_blk(rv0, b);
      const auto bs1 = Policy::load_blk(rv1, b);
      const float d0 = bs0.d;
      const float d1 = bs1.d;
      auto do_st = [&](auto st_c) {
        constexpr int ST = decltype(st_c)::value;
        const __m256i qs0 = Policy::template decode_st<ST>(bs0, tb2);
        const __m256i qs1 = Policy::template decode_st<ST>(bs1, tb2);
        const int sb = b * 4 + ST;
        for (int t = 0; t < NT; ++t) {
          const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
          const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
          const float sx = s_ptrs[t][sb];
          const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs0, qx)), ones16);
          const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs1, qx)), ones16);
          acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0[t]);
          acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1[t]);
        }
      };
      do_st(std::integral_constant<int, 0>{});
      do_st(std::integral_constant<int, 1>{});
      do_st(std::integral_constant<int, 2>{});
      do_st(std::integral_constant<int, 3>{});
    }
    for (int t = 0; t < NT; ++t) {
      out0[t] = hsum256_ps(acc0[t]);
      out1[t] = hsum256_ps(acc1[t]);
    }
  };
  run_2rows(r1_0, r1_1, out_g0, out_g1);
  run_2rows(r3_0, r3_1, out_u0, out_u1);
}

template <typename Policy, int NT>
static inline void dot_vtq2_w1w3_q8_nt(const uint8_t* r1, const uint8_t* r3,
                                       const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                       int n_sub_blocks, float* out_g, float* out_u) {
  const int n_vtq = n_sub_blocks / 4;
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const __m256i ones16 = _mm256_set1_epi16(1);

  auto run_mat = [&](const uint8_t* row, float* out) {
    const typename Policy::RowView rv(row, n_vtq);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < n_vtq; ++b) {
      rv.prefetch(b, n_vtq);
      const auto bs = Policy::load_blk(rv, b);
      const float d = bs.d;
      auto do_st = [&](auto st_c) {
        constexpr int ST = decltype(st_c)::value;
        const __m256i qs = Policy::template decode_st<ST>(bs, tb2);
        const int sb = b * 4 + ST;
        for (int t = 0; t < NT; ++t) {
          const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
          const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
          const __m256i pg = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs, qx)), ones16);
          acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_set1_ps(d * s_ptrs[t][sb]), acc[t]);
        }
      };
      do_st(std::integral_constant<int, 0>{});
      do_st(std::integral_constant<int, 1>{});
      do_st(std::integral_constant<int, 2>{});
      do_st(std::integral_constant<int, 3>{});
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
  };
  run_mat(r1, out_g);
  run_mat(r3, out_u);
}

template <typename Policy>
static inline void dot_vtq2_w2_q14_2rows_nt1(const uint8_t* row0, const uint8_t* row1,
                                             const Q14Split32* qx_arr, const float* sx_arr,
                                             int n_sub_blocks, float& out0, float& out1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv0(row0, n_vtq);
  const typename Policy::RowView rv1(row1, n_vtq);
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = Policy::load_blk(rv0, b);
    const auto bs1 = Policy::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = Policy::template decode_st<ST>(bs0, tb2);
      const __m256i qs1 = Policy::template decode_st<ST>(bs1, tb2);
      const int sb = b * 4 + ST;
      const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].hi));
      const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].lo));
      const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].sgn));
      const float sx = sx_arr[sb];

      const __m256i ws0 = _mm256_sign_epi8(qs0, qsgn);
      const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), ones16);
      const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
      const __m256i p0 = _mm256_add_epi32(_mm256_slli_epi32(ph0, 7), pl0);
      acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0);

      const __m256i ws1 = _mm256_sign_epi8(qs1, qsgn);
      const __m256i ph1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws1), ones16);
      const __m256i pl1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws1), ones16);
      const __m256i p1 = _mm256_add_epi32(_mm256_slli_epi32(ph1, 7), pl1);
      acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1);
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  out0 = hsum256_ps(acc0);
  out1 = hsum256_ps(acc1);
}

template <typename Policy, int NT>
static inline void dot_vtq2_w2_q14_2rows_nt(const uint8_t* row0, const uint8_t* row1,
                                            const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                            int n_sub_blocks, float* out0, float* out1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv0(row0, n_vtq);
  const typename Policy::RowView rv1(row1, n_vtq);
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0[NT], acc1[NT];
  for (int t = 0; t < NT; ++t) {
    acc0[t] = _mm256_setzero_ps();
    acc1[t] = _mm256_setzero_ps();
  }

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = Policy::load_blk(rv0, b);
    const auto bs1 = Policy::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = Policy::template decode_st<ST>(bs0, tb2);
      const __m256i qs1 = Policy::template decode_st<ST>(bs1, tb2);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
        const float sx = s_ptrs[t][sb];

        const __m256i ws0 = _mm256_sign_epi8(qs0, qsgn);
        const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), ones16);
        const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
        const __m256i p0 = _mm256_add_epi32(_mm256_slli_epi32(ph0, 7), pl0);
        acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0[t]);

        const __m256i ws1 = _mm256_sign_epi8(qs1, qsgn);
        const __m256i ph1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws1), ones16);
        const __m256i pl1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws1), ones16);
        const __m256i p1 = _mm256_add_epi32(_mm256_slli_epi32(ph1, 7), pl1);
        acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) {
    out0[t] = hsum256_ps(acc0[t]);
    out1[t] = hsum256_ps(acc1[t]);
  }
}

template <typename Policy, int NT>
static inline void dot_vtq2_w2_q14_nt(const uint8_t* row,
                                      const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                      int n_sub_blocks, float* out) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv(row, n_vtq);
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv.prefetch(b, n_vtq);
    const auto bs = Policy::load_blk(rv, b);
    const float d = bs.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs = Policy::template decode_st<ST>(bs, tb2);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
        const __m256i ws = _mm256_sign_epi8(qs, qsgn);
        const __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws), ones16);
        const __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws), ones16);
        const __m256i p14 = _mm256_add_epi32(_mm256_slli_epi32(ph, 7), pl);
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p14), _mm256_set1_ps(d * s_ptrs[t][sb]), acc[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
}

template <typename Policy>
static inline void dot_vtq2_w2_q8_2rows_nt1(const uint8_t* row0, const uint8_t* row1,
                                            const Q8Data32* qx_arr, const float* sx_arr,
                                            int n_sub_blocks, float& out0, float& out1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv0(row0, n_vtq);
  const typename Policy::RowView rv1(row1, n_vtq);
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = Policy::load_blk(rv0, b);
    const auto bs1 = Policy::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = Policy::template decode_st<ST>(bs0, tb2);
      const __m256i qs1 = Policy::template decode_st<ST>(bs1, tb2);
      const int sb = b * 4 + ST;
      const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].q));
      const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].a));
      const float sx = sx_arr[sb];
      const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs0, qx)), ones16);
      const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs1, qx)), ones16);
      acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1);
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  out0 = hsum256_ps(acc0);
  out1 = hsum256_ps(acc1);
}

template <typename Policy, int NT>
static inline void dot_vtq2_w2_q8_2rows_nt(const uint8_t* row0, const uint8_t* row1,
                                           const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                           int n_sub_blocks, float* out0, float* out1) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv0(row0, n_vtq);
  const typename Policy::RowView rv1(row1, n_vtq);
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0[NT], acc1[NT];
  for (int t = 0; t < NT; ++t) {
    acc0[t] = _mm256_setzero_ps();
    acc1[t] = _mm256_setzero_ps();
  }

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = Policy::load_blk(rv0, b);
    const auto bs1 = Policy::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = Policy::template decode_st<ST>(bs0, tb2);
      const __m256i qs1 = Policy::template decode_st<ST>(bs1, tb2);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
        const float sx = s_ptrs[t][sb];
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs0, qx)), ones16);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs1, qx)), ones16);
        acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0[t]);
        acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) {
    out0[t] = hsum256_ps(acc0[t]);
    out1[t] = hsum256_ps(acc1[t]);
  }
}

template <typename Policy, int NT>
static inline void dot_vtq2_w2_q8_nt(const uint8_t* row,
                                     const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                     int n_sub_blocks, float* out) {
  const int n_vtq = n_sub_blocks / 4;
  const typename Policy::RowView rv(row, n_vtq);
  const __m256i tb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv.prefetch(b, n_vtq);
    const auto bs = Policy::load_blk(rv, b);
    const float d = bs.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs = Policy::template decode_st<ST>(bs, tb2);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(qs, qx)), ones16);
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * s_ptrs[t][sb]), acc[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
}

// ---- L1d-Resident Decode-Once w_panel[4][128] Micro-Kernels (Wave B.5: T=5..64 across ALL VTQ_T2..T5 + VTQ_T3!) ---
// Decodes 4 VTQ superblocks (512 weights) per row ONCE into an L1d-hot 1 KiB panel (`w0_panel[4][128]` + `w1_panel[4][128]`)
// and sweeps 4 tokens x 2 rows in 8 YMM accumulators (ZERO register spills, 2x fewer activation loads, 1x weight decode
// regardless of nt=5..64, reading precomputed cached `q_ptrs[t][sb].a`).
// Templated on PanelPolicy so Vtq3FastPolicy (72B) and Vtq3CanonPolicy (50B) execute identical FP order (0-ULP parity!).

template <typename Policy>
struct Vtq3PanelPolicy {
  struct RowState {
    typename Policy::RowView rv;
    __m256i t01;
    __m256i t23;
    int n_vtq;
    RowState(const uint8_t* row, int nv)
        : rv(row, nv),
          t01(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01))),
          t23(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23))),
          n_vtq(nv) {}
    inline void decode_blk(int b, int8_t* dst128, float* out_d) const {
      rv.prefetch(b, n_vtq);
      const auto bs = Policy::load_blk(rv, b);
      *out_d = bs.d;
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 0),  Policy::template decode_st<0>(bs, t01, t23));
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 32), Policy::template decode_st<1>(bs, t01, t23));
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 64), Policy::template decode_st<2>(bs, t01, t23));
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 96), Policy::template decode_st<3>(bs, t01, t23));
    }
  };
};

template <typename Policy>
struct Vtq2PanelPolicy {
  struct RowState {
    typename Policy::RowView rv;
    __m256i tb2;
    int n_vtq;
    RowState(const uint8_t* row, int nv)
        : rv(row, nv),
          tb2(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2))),
          n_vtq(nv) {}
    inline void decode_blk(int b, int8_t* dst128, float* out_d) const {
      rv.prefetch(b, n_vtq);
      const auto bs = Policy::load_blk(rv, b);
      *out_d = bs.d;
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 0),  Policy::template decode_st<0>(bs, tb2));
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 32), Policy::template decode_st<1>(bs, tb2));
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 64), Policy::template decode_st<2>(bs, tb2));
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 96), Policy::template decode_st<3>(bs, tb2));
    }
  };
};

template <int TYPE>
struct VtqGenericPanelPolicy {
  static constexpr size_t kBlkStride = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  struct RowState {
    const uint8_t* base;
    int n_vtq;
    RowState(const uint8_t* row, int nv) : base(row), n_vtq(nv) {}
    inline void decode_blk(int b, int8_t* dst128, float* out_d) const {
      if (b + 2 < n_vtq) {
        _mm_prefetch(reinterpret_cast<const char*>(base + static_cast<size_t>(b + 2) * kBlkStride), _MM_HINT_T0);
      }
      const uint8_t* blk = base + static_cast<size_t>(b) * kBlkStride;
      *out_d = 0.5f * f16_ptr_to_f32(blk);
      __m256i qs[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk, qs);
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 0),  qs[0]);
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 32), qs[1]);
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 64), qs[2]);
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst128 + 96), qs[3]);
    }
  };
};

static constexpr int kVtqPanelMaxT = 64;

template <int REM>
static inline void sweep_vtq_q8_2rows_panel(const int8_t (&w0_panel)[4][128], const int8_t (&w1_panel)[4][128],
                                            const float (&d0_panel)[4], const float (&d1_panel)[4],
                                            const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                            int b0, int nb, bool first_k, bool last_k,
                                            float (*acc0_buf)[16], float (*acc1_buf)[16],
                                            float* out0, float* out1) {
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 a0[REM], a1[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm256_setzero_ps();
      a1[k] = _mm256_setzero_ps();
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm256_load_ps(acc0_buf[k]);
      a1[k] = _mm256_load_ps(acc1_buf[k]);
    }
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const float d1 = d1_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int st = 0; st < 4; ++st) {
      const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0_panel[bk] + st * 32));
      const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w1_panel[bk] + st * 32));
      const int sb = sb_base + st;
      for (int k = 0; k < REM; ++k) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].a));
        const float sx = s_ptrs[k][sb];
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(w0, qx)), ones16);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(w1, qx)), ones16);
        a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), a0[k]);
        a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), a1[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) {
      out0[k] = hsum256_ps(a0[k]);
      out1[k] = hsum256_ps(a1[k]);
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      _mm256_store_ps(acc0_buf[k], a0[k]);
      _mm256_store_ps(acc1_buf[k], a1[k]);
    }
  }
}

template <int REM>
static inline void sweep_vtq_q8_1row_panel(const int8_t (&w0_panel)[4][128], const float (&d0_panel)[4],
                                           const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                           int b0, int nb, bool first_k, bool last_k,
                                           float (*acc0_buf)[16], float* out0) {
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 a0[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) a0[k] = _mm256_setzero_ps();
  } else {
    for (int k = 0; k < REM; ++k) a0[k] = _mm256_load_ps(acc0_buf[k]);
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int st = 0; st < 4; ++st) {
      const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0_panel[bk] + st * 32));
      const int sb = sb_base + st;
      for (int k = 0; k < REM; ++k) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].a));
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(w0, qx)), ones16);
        a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * s_ptrs[k][sb]), a0[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) out0[k] = hsum256_ps(a0[k]);
  } else {
    for (int k = 0; k < REM; ++k) _mm256_store_ps(acc0_buf[k], a0[k]);
  }
}

#if VXDS_HAVE_AVX2
inline bool cpu_supports_avx512_vnni_ds41() {
  static const bool kHas = []() -> bool {
    if (const char* env = std::getenv("VXDS_CPU_VNNI"); env && *env && std::atoi(env) == 0) {
      return false;
    }
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl");
#elif defined(_MSC_VER)
    int r[4] = {};
    __cpuidex(r, 0, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 1, 0);
    if ((r[2] & (1 << 27)) == 0) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;
    __cpuidex(r, 7, 0);
    return ((r[1] & (1 << 16)) != 0) && ((r[1] & (1 << 31)) != 0) && ((r[2] & (1 << 11)) != 0);
#else
    return false;
#endif
  }();
  return kHas;
}

inline bool cpu_supports_avx512_zmm_fast_ds41() {
  static const bool kHas = []() -> bool {
    if (const char* env = std::getenv("VXDS_CPU_VNNI"); env && *env && std::atoi(env) == 0) {
      return false;
    }
    bool force_zmm = false;
    if (const char* env = std::getenv("VXDS_CPU_ZMM"); env && *env) {
      if (std::atoi(env) == 0) return false;
      force_zmm = true;
    }
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    const bool base_ok = __builtin_cpu_supports("avx512f") &&
                         __builtin_cpu_supports("avx512bw") &&
                         __builtin_cpu_supports("avx512vl") &&
                         __builtin_cpu_supports("avx512vnni");
    if (!base_ok) return false;
    if (force_zmm) return true;
#if (defined(__clang__) && __clang_major__ >= 11) || (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 10)
    return __builtin_cpu_supports("avx512bf16");
#else
    return false;
#endif
#elif defined(_MSC_VER)
    int r[4] = {};
    __cpuidex(r, 0, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 1, 0);
    if ((static_cast<unsigned int>(r[2]) & (1u << 27)) == 0u) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;
    __cpuidex(r, 7, 0);
    const unsigned int max_subleaf = static_cast<unsigned int>(r[0]);
    const unsigned int ebx7 = static_cast<unsigned int>(r[1]);
    const unsigned int ecx7 = static_cast<unsigned int>(r[2]);
    const bool base_ok = ((ebx7 & (1u << 16)) != 0u) &&
                         ((ebx7 & (1u << 30)) != 0u) &&
                         ((ebx7 & (1u << 31)) != 0u) &&
                         ((ecx7 & (1u << 11)) != 0u);
    if (!base_ok) return false;
    if (force_zmm) return true;
    if (max_subleaf < 1u) return false;
    __cpuidex(r, 7, 1);
    return (static_cast<unsigned int>(r[0]) & (1u << 5)) != 0u;
#else
    (void)force_zmm;
    return false;
#endif
  }();
  return kHas;
}

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")
#endif

// Pack #DS2: Target-matched inline helpers & VTQ_T3 decoders so GCC/Clang inline 100% of load_blk/decode_st/hsum
// inside AVX-512 VNNI+VL kernels with ZERO cross-target out-of-line function calls!
static inline float hsum256_ps_vnni(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(s);
  s = _mm_add_ps(s, shuf);
  shuf = _mm_movehl_ps(shuf, s);
  s = _mm_add_ss(s, shuf);
  return _mm_cvtss_f32(s);
}

static inline float f16_ptr_to_f32_vnni(const uint8_t* p) {
  uint16_t h = 0;
  std::memcpy(&h, p, 2);
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

struct Vtq3FastPolicyVnni {
  static constexpr size_t kBlkStride = 64ULL;
  static constexpr int kPrefetchDist = 2;
  struct RowView {
    const uint8_t* nib_base;
    const Vtq3FastMeta* meta;
    RowView(const uint8_t* row, int n_vtq)
        : nib_base(row),
          meta(reinterpret_cast<const Vtq3FastMeta*>(row + static_cast<size_t>(n_vtq) * 64ULL)) {}
    inline void prefetch(int b, int n_vtq) const {
      if (b + kPrefetchDist < n_vtq) {
        _mm_prefetch(reinterpret_cast<const char*>(nib_base + static_cast<size_t>(b + kPrefetchDist) * 64ULL),
                     _MM_HINT_T0);
      }
      if (((b & 3) == 0) && (b + 4 < n_vtq)) {
        _mm_prefetch(reinterpret_cast<const char*>(meta + b + 4), _MM_HINT_T0);
      }
    }
  };
  struct BlkState { const uint8_t* nib; float d; uint32_t sb1; uint32_t sgn; };
  static inline BlkState load_blk(const RowView& rv, int b) {
    const Vtq3FastMeta& mt = rv.meta[b];
    return {rv.nib_base + static_cast<size_t>(b) * 64ULL, mt.d_half, mt.sb1, mt.sgn};
  }
  template <int ST>
  static inline __m256i decode_st(const BlkState& bs, __m256i t01, __m256i t23) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bs.nib + ((ST >= 2) ? 32 : 0)));
    const __m256i idx = ((ST & 1) == 0)
                            ? _mm256_and_si256(raw, m0f)
                            : _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
    const __m256i sm = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(kVtqAvx2Tab.sgn_mask[(bs.sgn >> (4 * ST)) & 15u]));
    if constexpr (ST == 0) {
      (void)t23;
      return _mm256_sign_epi8(_mm256_shuffle_epi8(t01, idx), sm);
    } else {
      const __m256i bm = _mm256_load_si256(
          reinterpret_cast<const __m256i*>(kVtqAvx2Tab.sb1_mask[(bs.sb1 >> (4 * ST)) & 15u]));
      const __m256i w = _mm256_blendv_epi8(_mm256_shuffle_epi8(t01, idx), _mm256_shuffle_epi8(t23, idx), bm);
      return _mm256_sign_epi8(w, sm);
    }
  }
};

struct Vtq3CanonPolicyVnni {
  static constexpr size_t kBlkStride = 50ULL;
  static constexpr int kPrefetchDist = 2;
  struct RowView {
    const uint8_t* base;
    RowView(const uint8_t* row, int /*n_vtq*/) : base(row) {}
    inline void prefetch(int b, int n_vtq) const {
      if (b + kPrefetchDist < n_vtq) {
        _mm_prefetch(reinterpret_cast<const char*>(base + static_cast<size_t>(b + kPrefetchDist) * 50ULL),
                     _MM_HINT_T0);
      }
    }
  };
  struct BlkState { __m256i lo_all; __m256i hi_all; float d; };
  static inline BlkState load_blk(const RowView& rv, int b) {
    const uint8_t* blk = rv.base + static_cast<size_t>(b) * 50ULL;
    const uint8_t* pay = blk + 2;
    return {
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay)),
        _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pay + 32))),
        0.5f * f16_ptr_to_f32_vnni(blk),
    };
  }
  template <int ST>
  static inline __m256i decode_st(const BlkState& bs, __m256i t01, __m256i t23) {
    const __m256i lo_all = bs.lo_all;
    const __m256i hi_all = bs.hi_all;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one64 = _mm256_set1_epi64x(1LL);
    __m256i lo_cur;
    if constexpr (ST == 0) lo_cur = lo_all;
    else lo_cur = _mm256_srli_epi64(lo_all, 16 * ST);
    __m256i hi_s;
    if constexpr (ST == 0) hi_s = _mm256_slli_epi64(hi_all, 16);
    else if constexpr (ST == 1) hi_s = _mm256_slli_epi64(hi_all, 8);
    else if constexpr (ST == 2) hi_s = hi_all;
    else hi_s = _mm256_srli_epi64(hi_all, 8);
    const __m256i vw = _mm256_or_si256(
        _mm256_and_si256(lo_cur, _mm256_set1_epi64x(0xFFFFLL)),
        _mm256_and_si256(hi_s, _mm256_set1_epi64x(0xFF0000LL)));
    const __m256i vinv = _mm256_sub_epi64(zero, _mm256_and_si256(lo_cur, one64));
    const __m256i vsign8 = _mm256_or_si256(vinv, _mm256_set1_epi8(1));
    const __m256i vn = _mm256_xor_si256(vw, vinv);
    const __m256i vlo = _mm256_srli_epi64(vn, 1);
    const __m256i vhi = _mm256_slli_epi64(vn, 19);
    const __m256i x = _mm256_and_si256(_mm256_blend_epi32(vlo, vhi, 0xAA), _mm256_set1_epi32(0xFFF));
    const __m256i t = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 10)), _mm256_set1_epi32(0x003F003F));
    const __m256i u = _mm256_and_si256(_mm256_or_si256(t, _mm256_slli_epi32(t, 5)), _mm256_set1_epi32(0x07070707));
    const __m256i u7_hi = _mm256_and_si256(_mm256_slli_epi64(u, 1), _mm256_set1_epi64x(0x0600000000000000LL));
    const __m256i u_base = _mm256_or_si256(_mm256_and_si256(u, _mm256_set1_epi64x(0x00FFFFFFFFFFFFFFLL)), u7_hi);
    const __m256i b0 = _mm256_and_si256(u_base, _mm256_set1_epi64x(0x0001010101010101LL));
    const __m256i par = _mm256_and_si256(
        _mm256_slli_epi64(_mm256_sad_epu8(b0, zero), 56),
        _mm256_set1_epi64x(0x0100000000000000LL));
    __m256i idx = _mm256_or_si256(u_base, par);
    if constexpr (ST == 0) {
      (void)t23;
      return _mm256_sign_epi8(_mm256_shuffle_epi8(t01, idx), vsign8);
    } else {
      __m256i lo_prev;
      if constexpr (ST == 1) lo_prev = lo_all;
      else lo_prev = _mm256_srli_epi64(lo_all, 16 * (ST - 1));
      const __m256i sb0 = _mm256_sub_epi64(zero, _mm256_and_si256(_mm256_srli_epi64(lo_prev, 1), one64));
      const __m256i sb1 = _mm256_sub_epi64(zero, _mm256_and_si256(_mm256_srli_epi64(lo_prev, 4), one64));
      idx = _mm256_or_si256(idx, _mm256_and_si256(sb0, _mm256_set1_epi8(0x08)));
      const __m256i s_even = _mm256_blendv_epi8(_mm256_shuffle_epi8(t01, idx), _mm256_shuffle_epi8(t23, idx), sb1);
      return _mm256_sign_epi8(s_even, vsign8);
    }
  }
};

template <typename Policy>
using VnniPolicyOf = std::conditional_t<std::is_same_v<Policy, Vtq3FastPolicy>, Vtq3FastPolicyVnni, Vtq3CanonPolicyVnni>;

// Pack #DS1: 0-ULP bit-exact 256-bit AVX-512 VNNI+VL (`vpdpbusd ymm`) VTQ panel sweeps!
// Zero ZMM downclocking, zero horizontal hadd, collapses maddubs+madd_epi16 -> 1 inst (and Q14 5 -> 3 insts!).
template <int REM>
static void sweep_vtq_q8_2rows_panel_vnni(const int8_t (&w0_panel)[4][128], const int8_t (&w1_panel)[4][128],
                                          const float (&d0_panel)[4], const float (&d1_panel)[4],
                                          const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                          int b0, int nb, bool first_k, bool last_k,
                                          float (*acc0_buf)[16], float (*acc1_buf)[16],
                                          float* out0, float* out1) {
  const __m256i z256 = _mm256_setzero_si256();
  __m256 a0[REM], a1[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm256_setzero_ps();
      a1[k] = _mm256_setzero_ps();
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm256_load_ps(acc0_buf[k]);
      a1[k] = _mm256_load_ps(acc1_buf[k]);
    }
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const float d1 = d1_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int st = 0; st < 4; ++st) {
      const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0_panel[bk] + st * 32));
      const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w1_panel[bk] + st * 32));
      const int sb = sb_base + st;
      for (int k = 0; k < REM; ++k) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].a));
        const float sx = s_ptrs[k][sb];
        const __m256i p0 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(w0, qx));
        const __m256i p1 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(w1, qx));
        a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), a0[k]);
        a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), a1[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) {
      out0[k] = hsum256_ps_vnni(a0[k]);
      out1[k] = hsum256_ps_vnni(a1[k]);
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      _mm256_store_ps(acc0_buf[k], a0[k]);
      _mm256_store_ps(acc1_buf[k], a1[k]);
    }
  }
}

template <int REM>
static void sweep_vtq_q8_1row_panel_vnni(const int8_t (&w0_panel)[4][128], const float (&d0_panel)[4],
                                         const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                         int b0, int nb, bool first_k, bool last_k,
                                         float (*acc0_buf)[16], float* out0) {
  const __m256i z256 = _mm256_setzero_si256();
  __m256 a0[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) a0[k] = _mm256_setzero_ps();
  } else {
    for (int k = 0; k < REM; ++k) a0[k] = _mm256_load_ps(acc0_buf[k]);
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int st = 0; st < 4; ++st) {
      const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0_panel[bk] + st * 32));
      const int sb = sb_base + st;
      for (int k = 0; k < REM; ++k) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].a));
        const __m256i p0 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(w0, qx));
        a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * s_ptrs[k][sb]), a0[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) out0[k] = hsum256_ps_vnni(a0[k]);
  } else {
    for (int k = 0; k < REM; ++k) _mm256_store_ps(acc0_buf[k], a0[k]);
  }
}

template <int REM>
static void sweep_vtq_q14_2rows_panel_vnni(const int8_t (&w0_panel)[4][128], const int8_t (&w1_panel)[4][128],
                                           const float (&d0_panel)[4], const float (&d1_panel)[4],
                                           const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                           int b0, int nb, bool first_k, bool last_k,
                                           float (*acc0_buf)[16], float (*acc1_buf)[16],
                                           float* out0, float* out1) {
  const __m256i z256 = _mm256_setzero_si256();
  __m256 a0[REM], a1[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm256_setzero_ps();
      a1[k] = _mm256_setzero_ps();
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm256_load_ps(acc0_buf[k]);
      a1[k] = _mm256_load_ps(acc1_buf[k]);
    }
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const float d1 = d1_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int st = 0; st < 4; ++st) {
      const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0_panel[bk] + st * 32));
      const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w1_panel[bk] + st * 32));
      const int sb = sb_base + st;
      for (int k = 0; k < REM; ++k) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].sgn));
        const float sx = s_ptrs[k][sb];

        const __m256i ws0 = _mm256_sign_epi8(w0, qsgn);
        const __m256i ph0 = _mm256_dpbusd_epi32(z256, qhi, ws0);
        const __m256i p0 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph0, 7), qlo, ws0);
        a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), a0[k]);

        const __m256i ws1 = _mm256_sign_epi8(w1, qsgn);
        const __m256i ph1 = _mm256_dpbusd_epi32(z256, qhi, ws1);
        const __m256i p1 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph1, 7), qlo, ws1);
        a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), a1[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) {
      out0[k] = hsum256_ps_vnni(a0[k]);
      out1[k] = hsum256_ps_vnni(a1[k]);
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      _mm256_store_ps(acc0_buf[k], a0[k]);
      _mm256_store_ps(acc1_buf[k], a1[k]);
    }
  }
}

template <int REM>
static void sweep_vtq_q14_1row_panel_vnni(const int8_t (&w0_panel)[4][128], const float (&d0_panel)[4],
                                          const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                          int b0, int nb, bool first_k, bool last_k,
                                          float (*acc0_buf)[16], float* out0) {
  const __m256i z256 = _mm256_setzero_si256();
  __m256 a0[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) a0[k] = _mm256_setzero_ps();
  } else {
    for (int k = 0; k < REM; ++k) a0[k] = _mm256_load_ps(acc0_buf[k]);
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int st = 0; st < 4; ++st) {
      const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0_panel[bk] + st * 32));
      const int sb = sb_base + st;
      for (int k = 0; k < REM; ++k) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].sgn));
        const __m256i ws0 = _mm256_sign_epi8(w0, qsgn);
        const __m256i ph0 = _mm256_dpbusd_epi32(z256, qhi, ws0);
        const __m256i p0 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph0, 7), qlo, ws0);
        a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * s_ptrs[k][sb]), a0[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) out0[k] = hsum256_ps_vnni(a0[k]);
  } else {
    for (int k = 0; k < REM; ++k) _mm256_store_ps(acc0_buf[k], a0[k]);
  }
}

// Pack #DS1B+#DS2: 0-ULP bit-exact 256-bit AVX-512 VNNI+VL (`vpdpbusd ymm`) VTQ_T3 kernels for nt=1..4 (100% inlined!).
template <typename Policy>
static void dot_vtq3_w1w3_q8_2rows_nt1_vnni(const uint8_t* r1_0, const uint8_t* r1_1,
                                            const uint8_t* r3_0, const uint8_t* r3_1,
                                            const Q8Data32* qx_arr, const float* sx_arr,
                                            int n_sub_blocks, float& g0, float& u0, float& g1, float& u1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView v1_0(r1_0, n_vtq);
  const typename P::RowView v1_1(r1_1, n_vtq);
  const typename P::RowView v3_0(r3_0, n_vtq);
  const typename P::RowView v3_1(r3_1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i z256 = _mm256_setzero_si256();
  __m256 ag0 = _mm256_setzero_ps(), au0 = _mm256_setzero_ps();
  __m256 ag1 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    v1_0.prefetch(b, n_vtq);
    v1_1.prefetch(b, n_vtq);
    v3_0.prefetch(b, n_vtq);
    v3_1.prefetch(b, n_vtq);
    const __m256i qxv[4] = {
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].q)),
    };
    const __m256i qxa[4] = {
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].a)),
    };
    const float sx[4] = {sx_arr[b * 4 + 0], sx_arr[b * 4 + 1], sx_arr[b * 4 + 2], sx_arr[b * 4 + 3]};

    auto accum_blk = [&](const typename P::RowView& rv, __m256& acc) {
      const auto bs = P::load_blk(rv, b);
      const float d = bs.d;
      auto do_st = [&](auto st_c) {
        constexpr int ST = decltype(st_c)::value;
        const __m256i qs = P::template decode_st<ST>(bs, t01, t23);
        const __m256i prod = _mm256_dpbusd_epi32(z256, qxa[ST], _mm256_sign_epi8(qs, qxv[ST]));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(d * sx[ST]), acc);
      };
      do_st(std::integral_constant<int, 0>{});
      do_st(std::integral_constant<int, 1>{});
      do_st(std::integral_constant<int, 2>{});
      do_st(std::integral_constant<int, 3>{});
    };
    accum_blk(v1_0, ag0);
    accum_blk(v1_1, ag1);
    accum_blk(v3_0, au0);
    accum_blk(v3_1, au1);
  }
  g0 = hsum256_ps_vnni(ag0);
  u0 = hsum256_ps_vnni(au0);
  g1 = hsum256_ps_vnni(ag1);
  u1 = hsum256_ps_vnni(au1);
}

template <typename Policy, int NT>
static void dot_vtq3_w1w3_q8_2rows_nt_vnni(const uint8_t* r1_0, const uint8_t* r1_1,
                                           const uint8_t* r3_0, const uint8_t* r3_1,
                                           const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                           int n_sub_blocks,
                                           float* out_g0, float* out_u0, float* out_g1, float* out_u1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i z256 = _mm256_setzero_si256();

  auto run_2rows = [&](const uint8_t* row0, const uint8_t* row1, float* out0, float* out1) {
    const typename P::RowView rv0(row0, n_vtq);
    const typename P::RowView rv1(row1, n_vtq);
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
      acc0[t] = _mm256_setzero_ps();
      acc1[t] = _mm256_setzero_ps();
    }
    for (int b = 0; b < n_vtq; ++b) {
      rv0.prefetch(b, n_vtq);
      rv1.prefetch(b, n_vtq);
      const auto bs0 = P::load_blk(rv0, b);
      const auto bs1 = P::load_blk(rv1, b);
      const float d0 = bs0.d;
      const float d1 = bs1.d;
      auto do_st = [&](auto st_c) {
        constexpr int ST = decltype(st_c)::value;
        const __m256i qs0 = P::template decode_st<ST>(bs0, t01, t23);
        const __m256i qs1 = P::template decode_st<ST>(bs1, t01, t23);
        const int sb = b * 4 + ST;
        for (int t = 0; t < NT; ++t) {
          const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
          const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
          const float sx = s_ptrs[t][sb];
          const __m256i p0 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(qs0, qx));
          const __m256i p1 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(qs1, qx));
          acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0[t]);
          acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1[t]);
        }
      };
      do_st(std::integral_constant<int, 0>{});
      do_st(std::integral_constant<int, 1>{});
      do_st(std::integral_constant<int, 2>{});
      do_st(std::integral_constant<int, 3>{});
    }
    for (int t = 0; t < NT; ++t) {
      out0[t] = hsum256_ps_vnni(acc0[t]);
      out1[t] = hsum256_ps_vnni(acc1[t]);
    }
  };
  run_2rows(r1_0, r1_1, out_g0, out_g1);
  run_2rows(r3_0, r3_1, out_u0, out_u1);
}

template <typename Policy>
static void dot_vtq3_w2_q14_2rows_nt1_vnni(const uint8_t* row0, const uint8_t* row1,
                                           const Q14Split32* qx_arr, const float* sx_arr,
                                           int n_sub_blocks, float& out0, float& out1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView rv0(row0, n_vtq);
  const typename P::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i z256 = _mm256_setzero_si256();
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = P::load_blk(rv0, b);
    const auto bs1 = P::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = P::template decode_st<ST>(bs0, t01, t23);
      const __m256i qs1 = P::template decode_st<ST>(bs1, t01, t23);
      const int sb = b * 4 + ST;
      const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].hi));
      const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].lo));
      const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].sgn));
      const float sx = sx_arr[sb];

      const __m256i ws0 = _mm256_sign_epi8(qs0, qsgn);
      const __m256i ph0 = _mm256_dpbusd_epi32(z256, qhi, ws0);
      const __m256i p0 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph0, 7), qlo, ws0);
      acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0);

      const __m256i ws1 = _mm256_sign_epi8(qs1, qsgn);
      const __m256i ph1 = _mm256_dpbusd_epi32(z256, qhi, ws1);
      const __m256i p1 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph1, 7), qlo, ws1);
      acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1);
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  out0 = hsum256_ps_vnni(acc0);
  out1 = hsum256_ps_vnni(acc1);
}

template <typename Policy, int NT>
static void dot_vtq3_w2_q14_2rows_nt_vnni(const uint8_t* row0, const uint8_t* row1,
                                          const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                          int n_sub_blocks, float* out0, float* out1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView rv0(row0, n_vtq);
  const typename P::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i z256 = _mm256_setzero_si256();
  __m256 acc0[NT], acc1[NT];
  for (int t = 0; t < NT; ++t) {
    acc0[t] = _mm256_setzero_ps();
    acc1[t] = _mm256_setzero_ps();
  }

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = P::load_blk(rv0, b);
    const auto bs1 = P::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = P::template decode_st<ST>(bs0, t01, t23);
      const __m256i qs1 = P::template decode_st<ST>(bs1, t01, t23);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
        const float sx = s_ptrs[t][sb];

        const __m256i ws0 = _mm256_sign_epi8(qs0, qsgn);
        const __m256i ph0 = _mm256_dpbusd_epi32(z256, qhi, ws0);
        const __m256i p0 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph0, 7), qlo, ws0);
        acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0[t]);

        const __m256i ws1 = _mm256_sign_epi8(qs1, qsgn);
        const __m256i ph1 = _mm256_dpbusd_epi32(z256, qhi, ws1);
        const __m256i p1 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph1, 7), qlo, ws1);
        acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) {
    out0[t] = hsum256_ps_vnni(acc0[t]);
    out1[t] = hsum256_ps_vnni(acc1[t]);
  }
}

template <typename Policy>
static void dot_vtq3_w2_q8_2rows_nt1_vnni(const uint8_t* row0, const uint8_t* row1,
                                          const Q8Data32* qx_arr, const float* sx_arr,
                                          int n_sub_blocks, float& out0, float& out1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView rv0(row0, n_vtq);
  const typename P::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i z256 = _mm256_setzero_si256();
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = P::load_blk(rv0, b);
    const auto bs1 = P::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = P::template decode_st<ST>(bs0, t01, t23);
      const __m256i qs1 = P::template decode_st<ST>(bs1, t01, t23);
      const int sb = b * 4 + ST;
      const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].q));
      const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb].a));
      const float sx = sx_arr[sb];
      const __m256i p0 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(qs0, qx));
      const __m256i p1 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(qs1, qx));
      acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1);
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  out0 = hsum256_ps_vnni(acc0);
  out1 = hsum256_ps_vnni(acc1);
}

template <typename Policy, int NT>
static void dot_vtq3_w2_q8_2rows_nt_vnni(const uint8_t* row0, const uint8_t* row1,
                                         const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                         int n_sub_blocks, float* out0, float* out1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView rv0(row0, n_vtq);
  const typename P::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m256i z256 = _mm256_setzero_si256();
  __m256 acc0[NT], acc1[NT];
  for (int t = 0; t < NT; ++t) {
    acc0[t] = _mm256_setzero_ps();
    acc1[t] = _mm256_setzero_ps();
  }

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = P::load_blk(rv0, b);
    const auto bs1 = P::load_blk(rv1, b);
    const float d0 = bs0.d;
    const float d1 = bs1.d;
    auto do_st = [&](auto st_c) {
      constexpr int ST = decltype(st_c)::value;
      const __m256i qs0 = P::template decode_st<ST>(bs0, t01, t23);
      const __m256i qs1 = P::template decode_st<ST>(bs1, t01, t23);
      const int sb = b * 4 + ST;
      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
        const float sx = s_ptrs[t][sb];
        const __m256i p0 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(qs0, qx));
        const __m256i p1 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(qs1, qx));
        acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), acc0[t]);
        acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), acc1[t]);
      }
    };
    do_st(std::integral_constant<int, 0>{});
    do_st(std::integral_constant<int, 1>{});
    do_st(std::integral_constant<int, 2>{});
    do_st(std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) {
    out0[t] = hsum256_ps_vnni(acc0[t]);
    out1[t] = hsum256_ps_vnni(acc1[t]);
  }
}

// 512-bit ZMM AVX-512 VNNI helpers (strictly AVX512F+BW+VL+VNNI, zero AVX512DQ dependency).
static inline __m512i concat256_si_zmm(__m256i lo, __m256i hi) {
  return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static inline __m512 make_pair_scale_zmm(float s0, float s1) {
  return _mm512_castpd_ps(_mm512_insertf64x4(
      _mm512_castps_pd(_mm512_castps256_ps512(_mm256_set1_ps(s0))),
      _mm256_castps_pd(_mm256_set1_ps(s1)), 1));
}

static inline float hsum512_ps_zmm(__m512 v) {
  const __m256 lo = _mm512_castps512_ps256(v);
  const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
  return hsum256_ps_vnni(_mm256_add_ps(lo, hi));
}

// 512-bit ZMM AVX-512 VNNI (`vpdpbusd zmm`, 64 int8 MACs/inst) VTQ panel sweeps for zero-downclock CPUs
// (Sapphire Rapids / Emerald Rapids / Granite Rapids / Zen 4 / Zen 5).
// Exact sign equivalence: VTQ decoded weights satisfy |w| <= 123 (never -128), and Q8Data32/Q14Split32
// both have magnitude==0 whenever sign==0, so _mm512_mask_sub_epi8(w, _mm512_movepi8_mask(sgn), 0, w)
// produces the exact bit-identical int32 dot product as _mm256_sign_epi8(w, sgn).
template <int REM>
static void sweep_vtq_q8_2rows_panel_zmm(const int8_t (&w0_panel)[4][128], const int8_t (&w1_panel)[4][128],
                                         const float (&d0_panel)[4], const float (&d1_panel)[4],
                                         const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                         int b0, int nb, bool first_k, bool last_k,
                                         float (*acc0_buf)[16], float (*acc1_buf)[16],
                                         float* out0, float* out1) {
  const __m512i z512 = _mm512_setzero_si512();
  __m512 a0[REM], a1[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm512_setzero_ps();
      a1[k] = _mm512_setzero_ps();
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm512_load_ps(acc0_buf[k]);
      a1[k] = _mm512_load_ps(acc1_buf[k]);
    }
  }
  for (int bk = 0; bk < nb; ++bk) {
    const __m512 vd0 = _mm512_set1_ps(d0_panel[bk]);
    const __m512 vd1 = _mm512_set1_ps(d1_panel[bk]);
    const int sb_base = (b0 + bk) * 4;
    for (int stp = 0; stp < 2; ++stp) {
      const __m512i w0 = _mm512_load_si512(reinterpret_cast<const void*>(w0_panel[bk] + stp * 64));
      const __m512i w1 = _mm512_load_si512(reinterpret_cast<const void*>(w1_panel[bk] + stp * 64));
      const int sb0 = sb_base + stp * 2;
      const int sb1 = sb0 + 1;
      for (int k = 0; k < REM; ++k) {
        const __m512i qx = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].q)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].q)));
        const __m512i qa = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].a)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].a)));
        const __mmask64 neg = _mm512_movepi8_mask(qx);
        const __m512 sx01 = make_pair_scale_zmm(s_ptrs[k][sb0], s_ptrs[k][sb1]);
        const __m512i p0 = _mm512_dpbusd_epi32(z512, qa, _mm512_mask_sub_epi8(w0, neg, z512, w0));
        const __m512i p1 = _mm512_dpbusd_epi32(z512, qa, _mm512_mask_sub_epi8(w1, neg, z512, w1));
        a0[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_mul_ps(vd0, sx01), a0[k]);
        a1[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_mul_ps(vd1, sx01), a1[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) {
      out0[k] = hsum512_ps_zmm(a0[k]);
      out1[k] = hsum512_ps_zmm(a1[k]);
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      _mm512_store_ps(acc0_buf[k], a0[k]);
      _mm512_store_ps(acc1_buf[k], a1[k]);
    }
  }
}

template <int REM>
static void sweep_vtq_q8_1row_panel_zmm(const int8_t (&w0_panel)[4][128], const float (&d0_panel)[4],
                                        const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                        int b0, int nb, bool first_k, bool last_k,
                                        float (*acc0_buf)[16], float* out0) {
  const __m512i z512 = _mm512_setzero_si512();
  __m512 a0[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) a0[k] = _mm512_setzero_ps();
  } else {
    for (int k = 0; k < REM; ++k) a0[k] = _mm512_load_ps(acc0_buf[k]);
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int stp = 0; stp < 2; ++stp) {
      const __m512i w0 = _mm512_load_si512(reinterpret_cast<const void*>(w0_panel[bk] + stp * 64));
      const int sb0 = sb_base + stp * 2;
      const int sb1 = sb0 + 1;
      for (int k = 0; k < REM; ++k) {
        const __m512i qx = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].q)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].q)));
        const __m512i qa = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].a)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].a)));
        const __mmask64 neg = _mm512_movepi8_mask(qx);
        const __m512i p0 = _mm512_dpbusd_epi32(z512, qa, _mm512_mask_sub_epi8(w0, neg, z512, w0));
        const __m512 sc0 = make_pair_scale_zmm(d0 * s_ptrs[k][sb0], d0 * s_ptrs[k][sb1]);
        a0[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), sc0, a0[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) out0[k] = hsum512_ps_zmm(a0[k]);
  } else {
    for (int k = 0; k < REM; ++k) _mm512_store_ps(acc0_buf[k], a0[k]);
  }
}

template <int REM>
static void sweep_vtq_q14_2rows_panel_zmm(const int8_t (&w0_panel)[4][128], const int8_t (&w1_panel)[4][128],
                                          const float (&d0_panel)[4], const float (&d1_panel)[4],
                                          const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                          int b0, int nb, bool first_k, bool last_k,
                                          float (*acc0_buf)[16], float (*acc1_buf)[16],
                                          float* out0, float* out1) {
  const __m512i z512 = _mm512_setzero_si512();
  __m512 a0[REM], a1[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm512_setzero_ps();
      a1[k] = _mm512_setzero_ps();
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm512_load_ps(acc0_buf[k]);
      a1[k] = _mm512_load_ps(acc1_buf[k]);
    }
  }
  for (int bk = 0; bk < nb; ++bk) {
    const __m512 vd0 = _mm512_set1_ps(d0_panel[bk]);
    const __m512 vd1 = _mm512_set1_ps(d1_panel[bk]);
    const int sb_base = (b0 + bk) * 4;
    for (int stp = 0; stp < 2; ++stp) {
      const __m512i w0 = _mm512_load_si512(reinterpret_cast<const void*>(w0_panel[bk] + stp * 64));
      const __m512i w1 = _mm512_load_si512(reinterpret_cast<const void*>(w1_panel[bk] + stp * 64));
      const int sb0 = sb_base + stp * 2;
      const int sb1 = sb0 + 1;
      for (int k = 0; k < REM; ++k) {
        const __m512i qhi = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].hi)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].hi)));
        const __m512i qlo = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].lo)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].lo)));
        const __m512i qsgn = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].sgn)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].sgn)));
        const __mmask64 neg = _mm512_movepi8_mask(qsgn);
        const __m512 sx01 = make_pair_scale_zmm(s_ptrs[k][sb0], s_ptrs[k][sb1]);

        const __m512i ws0 = _mm512_mask_sub_epi8(w0, neg, z512, w0);
        const __m512i ph0 = _mm512_dpbusd_epi32(z512, qhi, ws0);
        const __m512i p0 = _mm512_dpbusd_epi32(_mm512_slli_epi32(ph0, 7), qlo, ws0);
        a0[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_mul_ps(vd0, sx01), a0[k]);

        const __m512i ws1 = _mm512_mask_sub_epi8(w1, neg, z512, w1);
        const __m512i ph1 = _mm512_dpbusd_epi32(z512, qhi, ws1);
        const __m512i p1 = _mm512_dpbusd_epi32(_mm512_slli_epi32(ph1, 7), qlo, ws1);
        a1[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_mul_ps(vd1, sx01), a1[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) {
      out0[k] = hsum512_ps_zmm(a0[k]);
      out1[k] = hsum512_ps_zmm(a1[k]);
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      _mm512_store_ps(acc0_buf[k], a0[k]);
      _mm512_store_ps(acc1_buf[k], a1[k]);
    }
  }
}

template <int REM>
static void sweep_vtq_q14_1row_panel_zmm(const int8_t (&w0_panel)[4][128], const float (&d0_panel)[4],
                                         const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                         int b0, int nb, bool first_k, bool last_k,
                                         float (*acc0_buf)[16], float* out0) {
  const __m512i z512 = _mm512_setzero_si512();
  __m512 a0[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) a0[k] = _mm512_setzero_ps();
  } else {
    for (int k = 0; k < REM; ++k) a0[k] = _mm512_load_ps(acc0_buf[k]);
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int stp = 0; stp < 2; ++stp) {
      const __m512i w0 = _mm512_load_si512(reinterpret_cast<const void*>(w0_panel[bk] + stp * 64));
      const int sb0 = sb_base + stp * 2;
      const int sb1 = sb0 + 1;
      for (int k = 0; k < REM; ++k) {
        const __m512i qhi = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].hi)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].hi)));
        const __m512i qlo = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].lo)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].lo)));
        const __m512i qsgn = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb0].sgn)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb1].sgn)));
        const __mmask64 neg = _mm512_movepi8_mask(qsgn);
        const __m512i ws0 = _mm512_mask_sub_epi8(w0, neg, z512, w0);
        const __m512i ph0 = _mm512_dpbusd_epi32(z512, qhi, ws0);
        const __m512i p0 = _mm512_dpbusd_epi32(_mm512_slli_epi32(ph0, 7), qlo, ws0);
        const __m512 sc0 = make_pair_scale_zmm(d0 * s_ptrs[k][sb0], d0 * s_ptrs[k][sb1]);
        a0[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), sc0, a0[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) out0[k] = hsum512_ps_zmm(a0[k]);
  } else {
    for (int k = 0; k < REM; ++k) _mm512_store_ps(acc0_buf[k], a0[k]);
  }
}

// 512-bit ZMM AVX-512 VNNI VTQ_T3 kernels for nt=1..4 (100% inlined decode_st, zero register spills).
template <typename Policy>
static void dot_vtq3_w1w3_q8_2rows_nt1_zmm(const uint8_t* r1_0, const uint8_t* r1_1,
                                           const uint8_t* r3_0, const uint8_t* r3_1,
                                           const Q8Data32* qx_arr, const float* sx_arr,
                                           int n_sub_blocks, float& g0, float& u0, float& g1, float& u1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView v1_0(r1_0, n_vtq);
  const typename P::RowView v1_1(r1_1, n_vtq);
  const typename P::RowView v3_0(r3_0, n_vtq);
  const typename P::RowView v3_1(r3_1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m512i z512 = _mm512_setzero_si512();
  __m512 ag0 = _mm512_setzero_ps(), au0 = _mm512_setzero_ps();
  __m512 ag1 = _mm512_setzero_ps(), au1 = _mm512_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    v1_0.prefetch(b, n_vtq);
    v1_1.prefetch(b, n_vtq);
    v3_0.prefetch(b, n_vtq);
    v3_1.prefetch(b, n_vtq);
    const __m512i qxv01 = concat256_si_zmm(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].q)));
    const __m512i qxv23 = concat256_si_zmm(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].q)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].q)));
    const __mmask64 neg01 = _mm512_movepi8_mask(qxv01);
    const __mmask64 neg23 = _mm512_movepi8_mask(qxv23);
    const __m512i qxa01 = concat256_si_zmm(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 0].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 1].a)));
    const __m512i qxa23 = concat256_si_zmm(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 2].a)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b * 4 + 3].a)));
    const __m512 sx01 = make_pair_scale_zmm(sx_arr[b * 4 + 0], sx_arr[b * 4 + 1]);
    const __m512 sx23 = make_pair_scale_zmm(sx_arr[b * 4 + 2], sx_arr[b * 4 + 3]);

    auto accum_blk = [&](const typename P::RowView& rv, __m512& acc) {
      const auto bs = P::load_blk(rv, b);
      const __m512 vd = _mm512_set1_ps(bs.d);
      const __m512i w01 = concat256_si_zmm(P::template decode_st<0>(bs, t01, t23),
                                           P::template decode_st<1>(bs, t01, t23));
      const __m512i p01 = _mm512_dpbusd_epi32(z512, qxa01, _mm512_mask_sub_epi8(w01, neg01, z512, w01));
      acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p01), _mm512_mul_ps(vd, sx01), acc);

      const __m512i w23 = concat256_si_zmm(P::template decode_st<2>(bs, t01, t23),
                                           P::template decode_st<3>(bs, t01, t23));
      const __m512i p23 = _mm512_dpbusd_epi32(z512, qxa23, _mm512_mask_sub_epi8(w23, neg23, z512, w23));
      acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p23), _mm512_mul_ps(vd, sx23), acc);
    };
    accum_blk(v1_0, ag0);
    accum_blk(v1_1, ag1);
    accum_blk(v3_0, au0);
    accum_blk(v3_1, au1);
  }
  g0 = hsum512_ps_zmm(ag0);
  u0 = hsum512_ps_zmm(au0);
  g1 = hsum512_ps_zmm(ag1);
  u1 = hsum512_ps_zmm(au1);
}

template <typename Policy, int NT>
static void dot_vtq3_w1w3_q8_2rows_nt_zmm(const uint8_t* r1_0, const uint8_t* r1_1,
                                          const uint8_t* r3_0, const uint8_t* r3_1,
                                          const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                          int n_sub_blocks,
                                          float* out_g0, float* out_u0, float* out_g1, float* out_u1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m512i z512 = _mm512_setzero_si512();

  auto run_2rows = [&](const uint8_t* row0, const uint8_t* row1, float* out0, float* out1) {
    const typename P::RowView rv0(row0, n_vtq);
    const typename P::RowView rv1(row1, n_vtq);
    __m512 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
      acc0[t] = _mm512_setzero_ps();
      acc1[t] = _mm512_setzero_ps();
    }
    for (int b = 0; b < n_vtq; ++b) {
      rv0.prefetch(b, n_vtq);
      rv1.prefetch(b, n_vtq);
      const auto bs0 = P::load_blk(rv0, b);
      const auto bs1 = P::load_blk(rv1, b);
      const __m512 vd0 = _mm512_set1_ps(bs0.d);
      const __m512 vd1 = _mm512_set1_ps(bs1.d);
      auto do_pair = [&](auto st0_c, auto st1_c) {
        constexpr int ST0 = decltype(st0_c)::value;
        constexpr int ST1 = decltype(st1_c)::value;
        const __m512i w0 = concat256_si_zmm(P::template decode_st<ST0>(bs0, t01, t23),
                                            P::template decode_st<ST1>(bs0, t01, t23));
        const __m512i w1 = concat256_si_zmm(P::template decode_st<ST0>(bs1, t01, t23),
                                            P::template decode_st<ST1>(bs1, t01, t23));
        const int sb0 = b * 4 + ST0;
        const int sb1 = b * 4 + ST1;
        for (int t = 0; t < NT; ++t) {
          const __m512i qx = concat256_si_zmm(
              _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb0].q)),
              _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb1].q)));
          const __m512i qa = concat256_si_zmm(
              _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb0].a)),
              _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb1].a)));
          const __mmask64 neg = _mm512_movepi8_mask(qx);
          const __m512 sx01 = make_pair_scale_zmm(s_ptrs[t][sb0], s_ptrs[t][sb1]);
          const __m512i p0 = _mm512_dpbusd_epi32(z512, qa, _mm512_mask_sub_epi8(w0, neg, z512, w0));
          const __m512i p1 = _mm512_dpbusd_epi32(z512, qa, _mm512_mask_sub_epi8(w1, neg, z512, w1));
          acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_mul_ps(vd0, sx01), acc0[t]);
          acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_mul_ps(vd1, sx01), acc1[t]);
        }
      };
      do_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
      do_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
    }
    for (int t = 0; t < NT; ++t) {
      out0[t] = hsum512_ps_zmm(acc0[t]);
      out1[t] = hsum512_ps_zmm(acc1[t]);
    }
  };
  run_2rows(r1_0, r1_1, out_g0, out_g1);
  run_2rows(r3_0, r3_1, out_u0, out_u1);
}

template <typename Policy>
static void dot_vtq3_w2_q14_2rows_nt1_zmm(const uint8_t* row0, const uint8_t* row1,
                                          const Q14Split32* qx_arr, const float* sx_arr,
                                          int n_sub_blocks, float& out0, float& out1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView rv0(row0, n_vtq);
  const typename P::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m512i z512 = _mm512_setzero_si512();
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = P::load_blk(rv0, b);
    const auto bs1 = P::load_blk(rv1, b);
    const __m512 vd0 = _mm512_set1_ps(bs0.d);
    const __m512 vd1 = _mm512_set1_ps(bs1.d);
    auto do_pair = [&](auto st0_c, auto st1_c) {
      constexpr int ST0 = decltype(st0_c)::value;
      constexpr int ST1 = decltype(st1_c)::value;
      const __m512i w0 = concat256_si_zmm(P::template decode_st<ST0>(bs0, t01, t23),
                                          P::template decode_st<ST1>(bs0, t01, t23));
      const __m512i w1 = concat256_si_zmm(P::template decode_st<ST0>(bs1, t01, t23),
                                          P::template decode_st<ST1>(bs1, t01, t23));
      const int sb0 = b * 4 + ST0;
      const int sb1 = b * 4 + ST1;
      const __m512i qhi = concat256_si_zmm(
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb0].hi)),
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb1].hi)));
      const __m512i qlo = concat256_si_zmm(
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb0].lo)),
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb1].lo)));
      const __m512i qsgn = concat256_si_zmm(
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb0].sgn)),
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb1].sgn)));
      const __mmask64 neg = _mm512_movepi8_mask(qsgn);
      const __m512 sx01 = make_pair_scale_zmm(sx_arr[sb0], sx_arr[sb1]);

      const __m512i ws0 = _mm512_mask_sub_epi8(w0, neg, z512, w0);
      const __m512i ph0 = _mm512_dpbusd_epi32(z512, qhi, ws0);
      const __m512i p0 = _mm512_dpbusd_epi32(_mm512_slli_epi32(ph0, 7), qlo, ws0);
      acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_mul_ps(vd0, sx01), acc0);

      const __m512i ws1 = _mm512_mask_sub_epi8(w1, neg, z512, w1);
      const __m512i ph1 = _mm512_dpbusd_epi32(z512, qhi, ws1);
      const __m512i p1 = _mm512_dpbusd_epi32(_mm512_slli_epi32(ph1, 7), qlo, ws1);
      acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_mul_ps(vd1, sx01), acc1);
    };
    do_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    do_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
  }
  out0 = hsum512_ps_zmm(acc0);
  out1 = hsum512_ps_zmm(acc1);
}

template <typename Policy, int NT>
static void dot_vtq3_w2_q14_2rows_nt_zmm(const uint8_t* row0, const uint8_t* row1,
                                         const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                         int n_sub_blocks, float* out0, float* out1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView rv0(row0, n_vtq);
  const typename P::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m512i z512 = _mm512_setzero_si512();
  __m512 acc0[NT], acc1[NT];
  for (int t = 0; t < NT; ++t) {
    acc0[t] = _mm512_setzero_ps();
    acc1[t] = _mm512_setzero_ps();
  }

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = P::load_blk(rv0, b);
    const auto bs1 = P::load_blk(rv1, b);
    const __m512 vd0 = _mm512_set1_ps(bs0.d);
    const __m512 vd1 = _mm512_set1_ps(bs1.d);
    auto do_pair = [&](auto st0_c, auto st1_c) {
      constexpr int ST0 = decltype(st0_c)::value;
      constexpr int ST1 = decltype(st1_c)::value;
      const __m512i w0 = concat256_si_zmm(P::template decode_st<ST0>(bs0, t01, t23),
                                          P::template decode_st<ST1>(bs0, t01, t23));
      const __m512i w1 = concat256_si_zmm(P::template decode_st<ST0>(bs1, t01, t23),
                                          P::template decode_st<ST1>(bs1, t01, t23));
      const int sb0 = b * 4 + ST0;
      const int sb1 = b * 4 + ST1;
      for (int t = 0; t < NT; ++t) {
        const __m512i qhi = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb0].hi)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb1].hi)));
        const __m512i qlo = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb0].lo)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb1].lo)));
        const __m512i qsgn = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb0].sgn)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb1].sgn)));
        const __mmask64 neg = _mm512_movepi8_mask(qsgn);
        const __m512 sx01 = make_pair_scale_zmm(s_ptrs[t][sb0], s_ptrs[t][sb1]);

        const __m512i ws0 = _mm512_mask_sub_epi8(w0, neg, z512, w0);
        const __m512i ph0 = _mm512_dpbusd_epi32(z512, qhi, ws0);
        const __m512i p0 = _mm512_dpbusd_epi32(_mm512_slli_epi32(ph0, 7), qlo, ws0);
        acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_mul_ps(vd0, sx01), acc0[t]);

        const __m512i ws1 = _mm512_mask_sub_epi8(w1, neg, z512, w1);
        const __m512i ph1 = _mm512_dpbusd_epi32(z512, qhi, ws1);
        const __m512i p1 = _mm512_dpbusd_epi32(_mm512_slli_epi32(ph1, 7), qlo, ws1);
        acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_mul_ps(vd1, sx01), acc1[t]);
      }
    };
    do_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    do_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) {
    out0[t] = hsum512_ps_zmm(acc0[t]);
    out1[t] = hsum512_ps_zmm(acc1[t]);
  }
}

template <typename Policy>
static void dot_vtq3_w2_q8_2rows_nt1_zmm(const uint8_t* row0, const uint8_t* row1,
                                         const Q8Data32* qx_arr, const float* sx_arr,
                                         int n_sub_blocks, float& out0, float& out1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView rv0(row0, n_vtq);
  const typename P::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m512i z512 = _mm512_setzero_si512();
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = P::load_blk(rv0, b);
    const auto bs1 = P::load_blk(rv1, b);
    const __m512 vd0 = _mm512_set1_ps(bs0.d);
    const __m512 vd1 = _mm512_set1_ps(bs1.d);
    auto do_pair = [&](auto st0_c, auto st1_c) {
      constexpr int ST0 = decltype(st0_c)::value;
      constexpr int ST1 = decltype(st1_c)::value;
      const __m512i w0 = concat256_si_zmm(P::template decode_st<ST0>(bs0, t01, t23),
                                          P::template decode_st<ST1>(bs0, t01, t23));
      const __m512i w1 = concat256_si_zmm(P::template decode_st<ST0>(bs1, t01, t23),
                                          P::template decode_st<ST1>(bs1, t01, t23));
      const int sb0 = b * 4 + ST0;
      const int sb1 = b * 4 + ST1;
      const __m512i qx = concat256_si_zmm(
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb0].q)),
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb1].q)));
      const __m512i qa = concat256_si_zmm(
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb0].a)),
          _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[sb1].a)));
      const __mmask64 neg = _mm512_movepi8_mask(qx);
      const __m512 sx01 = make_pair_scale_zmm(sx_arr[sb0], sx_arr[sb1]);
      const __m512i p0 = _mm512_dpbusd_epi32(z512, qa, _mm512_mask_sub_epi8(w0, neg, z512, w0));
      const __m512i p1 = _mm512_dpbusd_epi32(z512, qa, _mm512_mask_sub_epi8(w1, neg, z512, w1));
      acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_mul_ps(vd0, sx01), acc0);
      acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_mul_ps(vd1, sx01), acc1);
    };
    do_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    do_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
  }
  out0 = hsum512_ps_zmm(acc0);
  out1 = hsum512_ps_zmm(acc1);
}

template <typename Policy, int NT>
static void dot_vtq3_w2_q8_2rows_nt_zmm(const uint8_t* row0, const uint8_t* row1,
                                        const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                        int n_sub_blocks, float* out0, float* out1) {
  using P = VnniPolicyOf<Policy>;
  const int n_vtq = n_sub_blocks / 4;
  const typename P::RowView rv0(row0, n_vtq);
  const typename P::RowView rv1(row1, n_vtq);
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  const __m512i z512 = _mm512_setzero_si512();
  __m512 acc0[NT], acc1[NT];
  for (int t = 0; t < NT; ++t) {
    acc0[t] = _mm512_setzero_ps();
    acc1[t] = _mm512_setzero_ps();
  }

  for (int b = 0; b < n_vtq; ++b) {
    rv0.prefetch(b, n_vtq);
    rv1.prefetch(b, n_vtq);
    const auto bs0 = P::load_blk(rv0, b);
    const auto bs1 = P::load_blk(rv1, b);
    const __m512 vd0 = _mm512_set1_ps(bs0.d);
    const __m512 vd1 = _mm512_set1_ps(bs1.d);
    auto do_pair = [&](auto st0_c, auto st1_c) {
      constexpr int ST0 = decltype(st0_c)::value;
      constexpr int ST1 = decltype(st1_c)::value;
      const __m512i w0 = concat256_si_zmm(P::template decode_st<ST0>(bs0, t01, t23),
                                          P::template decode_st<ST1>(bs0, t01, t23));
      const __m512i w1 = concat256_si_zmm(P::template decode_st<ST0>(bs1, t01, t23),
                                          P::template decode_st<ST1>(bs1, t01, t23));
      const int sb0 = b * 4 + ST0;
      const int sb1 = b * 4 + ST1;
      for (int t = 0; t < NT; ++t) {
        const __m512i qx = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb0].q)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb1].q)));
        const __m512i qa = concat256_si_zmm(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb0].a)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb1].a)));
        const __mmask64 neg = _mm512_movepi8_mask(qx);
        const __m512 sx01 = make_pair_scale_zmm(s_ptrs[t][sb0], s_ptrs[t][sb1]);
        const __m512i p0 = _mm512_dpbusd_epi32(z512, qa, _mm512_mask_sub_epi8(w0, neg, z512, w0));
        const __m512i p1 = _mm512_dpbusd_epi32(z512, qa, _mm512_mask_sub_epi8(w1, neg, z512, w1));
        acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_mul_ps(vd0, sx01), acc0[t]);
        acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_mul_ps(vd1, sx01), acc1[t]);
      }
    };
    do_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    do_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
  }
  for (int t = 0; t < NT; ++t) {
    out0[t] = hsum512_ps_zmm(acc0[t]);
    out1[t] = hsum512_ps_zmm(acc1[t]);
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif

template <typename PanelPolicy>
static inline void dot_vtq_q8_panel_2rows(const uint8_t* row0, const uint8_t* row1,
                                          const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                          int nt, int n_sub_blocks, float* out0, float* out1) {
  const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
  const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
  const int n_vtq = n_sub_blocks / 4;
  const typename PanelPolicy::RowState rs0(row0, n_vtq);
  const typename PanelPolicy::RowState rs1(row1, n_vtq);
  alignas(64) int8_t w0_panel[4][128];
  alignas(64) int8_t w1_panel[4][128];
  float d0_panel[4], d1_panel[4];
  alignas(64) float acc0_buf[kVtqPanelMaxT][16];
  alignas(64) float acc1_buf[kVtqPanelMaxT][16];

  for (int b0 = 0; b0 < n_vtq; b0 += 4) {
    const int nb = (n_vtq - b0 < 4) ? (n_vtq - b0) : 4;
    for (int bk = 0; bk < nb; ++bk) {
      rs0.decode_blk(b0 + bk, w0_panel[bk], &d0_panel[bk]);
      rs1.decode_blk(b0 + bk, w1_panel[bk], &d1_panel[bk]);
    }
    const bool first_k = (b0 == 0);
    const bool last_k = (b0 + nb == n_vtq);
    int t = 0;
    for (; t + 4 <= nt; t += 4) {
      if (zmm) {
        sweep_vtq_q8_2rows_panel_zmm<4>(w0_panel, w1_panel, d0_panel, d1_panel,
                                        q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k,
                                        acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      } else if (vnni) {
        sweep_vtq_q8_2rows_panel_vnni<4>(w0_panel, w1_panel, d0_panel, d1_panel,
                                         q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k,
                                         acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      } else {
        sweep_vtq_q8_2rows_panel<4>(w0_panel, w1_panel, d0_panel, d1_panel,
                                    q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k,
                                    acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      }
    }
    const int rem = nt - t;
    if (rem == 3) {
      if (zmm)       sweep_vtq_q8_2rows_panel_zmm<3>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else if (vnni) sweep_vtq_q8_2rows_panel_vnni<3>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else           sweep_vtq_q8_2rows_panel<3>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
    } else if (rem == 2) {
      if (zmm)       sweep_vtq_q8_2rows_panel_zmm<2>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else if (vnni) sweep_vtq_q8_2rows_panel_vnni<2>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else           sweep_vtq_q8_2rows_panel<2>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
    } else if (rem == 1) {
      if (zmm)       sweep_vtq_q8_2rows_panel_zmm<1>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else if (vnni) sweep_vtq_q8_2rows_panel_vnni<1>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else           sweep_vtq_q8_2rows_panel<1>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
    }
  }
}

template <typename PanelPolicy>
static inline void dot_vtq_q8_panel_1row(const uint8_t* row0,
                                         const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                         int nt, int n_sub_blocks, float* out0) {
  const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
  const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
  const int n_vtq = n_sub_blocks / 4;
  const typename PanelPolicy::RowState rs0(row0, n_vtq);
  alignas(64) int8_t w0_panel[4][128];
  float d0_panel[4];
  alignas(64) float acc0_buf[kVtqPanelMaxT][16];

  for (int b0 = 0; b0 < n_vtq; b0 += 4) {
    const int nb = (n_vtq - b0 < 4) ? (n_vtq - b0) : 4;
    for (int bk = 0; bk < nb; ++bk) {
      rs0.decode_blk(b0 + bk, w0_panel[bk], &d0_panel[bk]);
    }
    const bool first_k = (b0 == 0);
    const bool last_k = (b0 + nb == n_vtq);
    int t = 0;
    for (; t + 4 <= nt; t += 4) {
      if (zmm)       sweep_vtq_q8_1row_panel_zmm<4>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else if (vnni) sweep_vtq_q8_1row_panel_vnni<4>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else           sweep_vtq_q8_1row_panel<4>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
    }
    const int rem = nt - t;
    if (rem == 3) {
      if (zmm)       sweep_vtq_q8_1row_panel_zmm<3>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else if (vnni) sweep_vtq_q8_1row_panel_vnni<3>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else           sweep_vtq_q8_1row_panel<3>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
    } else if (rem == 2) {
      if (zmm)       sweep_vtq_q8_1row_panel_zmm<2>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else if (vnni) sweep_vtq_q8_1row_panel_vnni<2>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else           sweep_vtq_q8_1row_panel<2>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
    } else if (rem == 1) {
      if (zmm)       sweep_vtq_q8_1row_panel_zmm<1>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else if (vnni) sweep_vtq_q8_1row_panel_vnni<1>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else           sweep_vtq_q8_1row_panel<1>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
    }
  }
}

template <int REM>
static inline void sweep_vtq_q14_2rows_panel(const int8_t (&w0_panel)[4][128], const int8_t (&w1_panel)[4][128],
                                             const float (&d0_panel)[4], const float (&d1_panel)[4],
                                             const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                             int b0, int nb, bool first_k, bool last_k,
                                             float (*acc0_buf)[16], float (*acc1_buf)[16],
                                             float* out0, float* out1) {
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i c128_16 = _mm256_set1_epi16(128);
  __m256 a0[REM], a1[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm256_setzero_ps();
      a1[k] = _mm256_setzero_ps();
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      a0[k] = _mm256_load_ps(acc0_buf[k]);
      a1[k] = _mm256_load_ps(acc1_buf[k]);
    }
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const float d1 = d1_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int st = 0; st < 4; ++st) {
      const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0_panel[bk] + st * 32));
      const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w1_panel[bk] + st * 32));
      const int sb = sb_base + st;
      for (int k = 0; k < REM; ++k) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].sgn));
        const float sx = s_ptrs[k][sb];

        const __m256i ws0 = _mm256_sign_epi8(w0, qsgn);
        const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), c128_16);
        const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
        const __m256i p0 = _mm256_add_epi32(ph0, pl0);
        a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), a0[k]);

        const __m256i ws1 = _mm256_sign_epi8(w1, qsgn);
        const __m256i ph1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws1), c128_16);
        const __m256i pl1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws1), ones16);
        const __m256i p1 = _mm256_add_epi32(ph1, pl1);
        a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), a1[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) {
      out0[k] = hsum256_ps(a0[k]);
      out1[k] = hsum256_ps(a1[k]);
    }
  } else {
    for (int k = 0; k < REM; ++k) {
      _mm256_store_ps(acc0_buf[k], a0[k]);
      _mm256_store_ps(acc1_buf[k], a1[k]);
    }
  }
}

template <int REM>
static inline void sweep_vtq_q14_1row_panel(const int8_t (&w0_panel)[4][128], const float (&d0_panel)[4],
                                            const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                            int b0, int nb, bool first_k, bool last_k,
                                            float (*acc0_buf)[16], float* out0) {
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i c128_16 = _mm256_set1_epi16(128);
  __m256 a0[REM];
  if (first_k) {
    for (int k = 0; k < REM; ++k) a0[k] = _mm256_setzero_ps();
  } else {
    for (int k = 0; k < REM; ++k) a0[k] = _mm256_load_ps(acc0_buf[k]);
  }
  for (int bk = 0; bk < nb; ++bk) {
    const float d0 = d0_panel[bk];
    const int sb_base = (b0 + bk) * 4;
    for (int st = 0; st < 4; ++st) {
      const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0_panel[bk] + st * 32));
      const int sb = sb_base + st;
      for (int k = 0; k < REM; ++k) {
        const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].hi));
        const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].lo));
        const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[k][sb].sgn));
        const __m256i ws0 = _mm256_sign_epi8(w0, qsgn);
        const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), c128_16);
        const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
        const __m256i p0 = _mm256_add_epi32(ph0, pl0);
        a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * s_ptrs[k][sb]), a0[k]);
      }
    }
  }
  if (last_k) {
    for (int k = 0; k < REM; ++k) out0[k] = hsum256_ps(a0[k]);
  } else {
    for (int k = 0; k < REM; ++k) _mm256_store_ps(acc0_buf[k], a0[k]);
  }
}

template <typename PanelPolicy>
static inline void dot_vtq_q14_panel_2rows(const uint8_t* row0, const uint8_t* row1,
                                           const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                           int nt, int n_sub_blocks, float* out0, float* out1) {
  const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
  const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
  const int n_vtq = n_sub_blocks / 4;
  const typename PanelPolicy::RowState rs0(row0, n_vtq);
  const typename PanelPolicy::RowState rs1(row1, n_vtq);
  alignas(64) int8_t w0_panel[4][128];
  alignas(64) int8_t w1_panel[4][128];
  float d0_panel[4], d1_panel[4];
  alignas(64) float acc0_buf[kVtqPanelMaxT][16];
  alignas(64) float acc1_buf[kVtqPanelMaxT][16];

  for (int b0 = 0; b0 < n_vtq; b0 += 4) {
    const int nb = (n_vtq - b0 < 4) ? (n_vtq - b0) : 4;
    for (int bk = 0; bk < nb; ++bk) {
      rs0.decode_blk(b0 + bk, w0_panel[bk], &d0_panel[bk]);
      rs1.decode_blk(b0 + bk, w1_panel[bk], &d1_panel[bk]);
    }
    const bool first_k = (b0 == 0);
    const bool last_k = (b0 + nb == n_vtq);
    int t = 0;
    for (; t + 4 <= nt; t += 4) {
      if (zmm)       sweep_vtq_q14_2rows_panel_zmm<4>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else if (vnni) sweep_vtq_q14_2rows_panel_vnni<4>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else           sweep_vtq_q14_2rows_panel<4>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
    }
    const int rem = nt - t;
    if (rem == 3) {
      if (zmm)       sweep_vtq_q14_2rows_panel_zmm<3>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else if (vnni) sweep_vtq_q14_2rows_panel_vnni<3>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else           sweep_vtq_q14_2rows_panel<3>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
    } else if (rem == 2) {
      if (zmm)       sweep_vtq_q14_2rows_panel_zmm<2>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else if (vnni) sweep_vtq_q14_2rows_panel_vnni<2>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else           sweep_vtq_q14_2rows_panel<2>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
    } else if (rem == 1) {
      if (zmm)       sweep_vtq_q14_2rows_panel_zmm<1>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else if (vnni) sweep_vtq_q14_2rows_panel_vnni<1>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
      else           sweep_vtq_q14_2rows_panel<1>(w0_panel, w1_panel, d0_panel, d1_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, acc1_buf + t, out0 + t, out1 + t);
    }
  }
}

template <typename PanelPolicy>
static inline void dot_vtq_q14_panel_1row(const uint8_t* row0,
                                          const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                          int nt, int n_sub_blocks, float* out0) {
  const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
  const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
  const int n_vtq = n_sub_blocks / 4;
  const typename PanelPolicy::RowState rs0(row0, n_vtq);
  alignas(64) int8_t w0_panel[4][128];
  float d0_panel[4];
  alignas(64) float acc0_buf[kVtqPanelMaxT][16];

  for (int b0 = 0; b0 < n_vtq; b0 += 4) {
    const int nb = (n_vtq - b0 < 4) ? (n_vtq - b0) : 4;
    for (int bk = 0; bk < nb; ++bk) {
      rs0.decode_blk(b0 + bk, w0_panel[bk], &d0_panel[bk]);
    }
    const bool first_k = (b0 == 0);
    const bool last_k = (b0 + nb == n_vtq);
    int t = 0;
    for (; t + 4 <= nt; t += 4) {
      if (zmm)       sweep_vtq_q14_1row_panel_zmm<4>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else if (vnni) sweep_vtq_q14_1row_panel_vnni<4>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else           sweep_vtq_q14_1row_panel<4>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
    }
    const int rem = nt - t;
    if (rem == 3) {
      if (zmm)       sweep_vtq_q14_1row_panel_zmm<3>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else if (vnni) sweep_vtq_q14_1row_panel_vnni<3>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else           sweep_vtq_q14_1row_panel<3>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
    } else if (rem == 2) {
      if (zmm)       sweep_vtq_q14_1row_panel_zmm<2>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else if (vnni) sweep_vtq_q14_1row_panel_vnni<2>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else           sweep_vtq_q14_1row_panel<2>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
    } else if (rem == 1) {
      if (zmm)       sweep_vtq_q14_1row_panel_zmm<1>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else if (vnni) sweep_vtq_q14_1row_panel_vnni<1>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
      else           sweep_vtq_q14_1row_panel<1>(w0_panel, d0_panel, q_ptrs + t, s_ptrs + t, b0, nb, first_k, last_k, acc0_buf + t, out0 + t);
    }
  }
}

// ---- MXFP4_BLK32 AVX2 INT8 (_mm256_maddubs_epi16: 32 MACs / instruction!) -----------------------------------------

template <int NT>
static inline void dot_mxfp4_w1w3_q8_nt(const uint8_t* r1, const uint8_t* r3,
                                        const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                        int n_blocks, float* out_g, float* out_u) {
  const float* lut_d = scale_luts().ue8m0_half;
  const __m256i mag_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
  const __m256i sgn_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones16 = _mm256_set1_epi16(1);

  if constexpr (NT >= 3) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < n_blocks; ++b) {
      const uint8_t* b1 = r1 + static_cast<size_t>(b) * 17;
      const float d1 = lut_d[b1[0]];
      const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 1));
      const __m256i nib1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw1, 4), raw1), mask0f);
      const __m256i mag1 = _mm256_shuffle_epi8(mag_lut, nib1);
      const __m256i sgn1 = _mm256_shuffle_epi8(sgn_lut, nib1);
      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].q));
        const __m256i pg = _mm256_madd_epi16(_mm256_maddubs_epi16(mag1, _mm256_sign_epi8(qx, sgn1)), ones16);
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_set1_ps(d1 * s_ptrs[t][b]), acc[t]);
      }
    }
    for (int t = 0; t < NT; ++t) {
      out_g[t] = hsum256_ps(acc[t]);
      acc[t] = _mm256_setzero_ps();
    }
    for (int b = 0; b < n_blocks; ++b) {
      const uint8_t* b3 = r3 + static_cast<size_t>(b) * 17;
      const float d3 = lut_d[b3[0]];
      const __m128i raw3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + 1));
      const __m256i nib3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw3, 4), raw3), mask0f);
      const __m256i mag3 = _mm256_shuffle_epi8(mag_lut, nib3);
      const __m256i sgn3 = _mm256_shuffle_epi8(sgn_lut, nib3);
      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].q));
        const __m256i pu = _mm256_madd_epi16(_mm256_maddubs_epi16(mag3, _mm256_sign_epi8(qx, sgn3)), ones16);
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu), _mm256_set1_ps(d3 * s_ptrs[t][b]), acc[t]);
      }
    }
    for (int t = 0; t < NT; ++t) out_u[t] = hsum256_ps(acc[t]);
  } else {
    __m256 acc_g[NT], acc_u[NT];
    for (int t = 0; t < NT; ++t) {
      acc_g[t] = _mm256_setzero_ps();
      acc_u[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b < n_blocks; ++b) {
      const uint8_t* b1 = r1 + static_cast<size_t>(b) * 17;
      const uint8_t* b3 = r3 + static_cast<size_t>(b) * 17;
      const float d1 = lut_d[b1[0]];
      const float d3 = lut_d[b3[0]];

      const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 1));
      const __m256i nib1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw1, 4), raw1), mask0f);
      const __m256i mag1 = _mm256_shuffle_epi8(mag_lut, nib1);
      const __m256i sgn1 = _mm256_shuffle_epi8(sgn_lut, nib1);

      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].q));
        const __m256i pg = _mm256_madd_epi16(_mm256_maddubs_epi16(mag1, _mm256_sign_epi8(qx, sgn1)), ones16);
        acc_g[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_set1_ps(d1 * s_ptrs[t][b]), acc_g[t]);
      }

      const __m128i raw3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + 1));
      const __m256i nib3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw3, 4), raw3), mask0f);
      const __m256i mag3 = _mm256_shuffle_epi8(mag_lut, nib3);
      const __m256i sgn3 = _mm256_shuffle_epi8(sgn_lut, nib3);

      for (int t = 0; t < NT; ++t) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].q));
        const __m256i pu = _mm256_madd_epi16(_mm256_maddubs_epi16(mag3, _mm256_sign_epi8(qx, sgn3)), ones16);
        acc_u[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu), _mm256_set1_ps(d3 * s_ptrs[t][b]), acc_u[t]);
      }
    }
    for (int t = 0; t < NT; ++t) {
      out_g[t] = hsum256_ps(acc_g[t]);
      out_u[t] = hsum256_ps(acc_u[t]);
    }
  }
}

static inline void dot_mxfp4_w1w3_q8_2rows_nt1(const uint8_t* r1_0, const uint8_t* r1_1,
                                               const uint8_t* r3_0, const uint8_t* r3_1,
                                               const Q8Data32* qx_arr, const float* sx_arr,
                                               int n_blocks, float& g0, float& u0, float& g1, float& u1) {
  const float* lut_d = scale_luts().ue8m0_half;
  const __m256i mag_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
  const __m256i sgn_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones16 = _mm256_set1_epi16(1);

  __m256 ag0 = _mm256_setzero_ps(), au0 = _mm256_setzero_ps();
  __m256 ag1 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();

  for (int b = 0; b < n_blocks; ++b) {
    const size_t off = static_cast<size_t>(b) * 17;
    if (b + 4 < n_blocks) {
      const size_t poff = static_cast<size_t>(b + 4) * 17;
      _mm_prefetch(reinterpret_cast<const char*>(r1_0 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r1_1 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r3_0 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r3_1 + poff), _MM_HINT_T0);
    }
    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b].q));
    const float sx = sx_arr[b];

    const uint8_t* p10 = r1_0 + off;
    const __m128i raw10 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p10 + 1));
    const __m256i nib10 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw10, 4), raw10), mask0f);
    const __m256i pg0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(mag_lut, nib10),
                                                               _mm256_sign_epi8(qx, _mm256_shuffle_epi8(sgn_lut, nib10))), ones16);
    ag0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg0), _mm256_set1_ps(lut_d[p10[0]] * sx), ag0);

    const uint8_t* p11 = r1_1 + off;
    const __m128i raw11 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p11 + 1));
    const __m256i nib11 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw11, 4), raw11), mask0f);
    const __m256i pg1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(mag_lut, nib11),
                                                               _mm256_sign_epi8(qx, _mm256_shuffle_epi8(sgn_lut, nib11))), ones16);
    ag1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg1), _mm256_set1_ps(lut_d[p11[0]] * sx), ag1);

    const uint8_t* p30 = r3_0 + off;
    const __m128i raw30 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p30 + 1));
    const __m256i nib30 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw30, 4), raw30), mask0f);
    const __m256i pu0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(mag_lut, nib30),
                                                               _mm256_sign_epi8(qx, _mm256_shuffle_epi8(sgn_lut, nib30))), ones16);
    au0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu0), _mm256_set1_ps(lut_d[p30[0]] * sx), au0);

    const uint8_t* p31 = r3_1 + off;
    const __m128i raw31 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p31 + 1));
    const __m256i nib31 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw31, 4), raw31), mask0f);
    const __m256i pu1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(mag_lut, nib31),
                                                               _mm256_sign_epi8(qx, _mm256_shuffle_epi8(sgn_lut, nib31))), ones16);
    au1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu1), _mm256_set1_ps(lut_d[p31[0]] * sx), au1);
  }
  g0 = hsum256_ps(ag0);
  u0 = hsum256_ps(au0);
  g1 = hsum256_ps(ag1);
  u1 = hsum256_ps(au1);
}

static inline void dot_mxfp4_w2_q14_2rows_nt1(const uint8_t* row0, const uint8_t* row1,
                                              const Q14Split32* qx_arr, const float* sx_arr,
                                              int n_blocks, float& out0, float& out1) {
  const float* lut_d = scale_luts().ue8m0_half;
  const __m256i val_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_blocks; ++b) {
    const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b].hi));
    const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b].lo));
    const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b].sgn));
    const float sx = sx_arr[b];

    const uint8_t* b0 = row0 + static_cast<size_t>(b) * 17;
    const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 1));
    const __m256i nib0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw0, 4), raw0), mask0f);
    const __m256i ws0 = _mm256_sign_epi8(_mm256_shuffle_epi8(val_lut, nib0), qsgn);
    const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), ones16);
    const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
    const __m256i p0 = _mm256_add_epi32(_mm256_slli_epi32(ph0, 7), pl0);
    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(lut_d[b0[0]] * sx), acc0);

    const uint8_t* b1 = row1 + static_cast<size_t>(b) * 17;
    const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 1));
    const __m256i nib1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw1, 4), raw1), mask0f);
    const __m256i ws1 = _mm256_sign_epi8(_mm256_shuffle_epi8(val_lut, nib1), qsgn);
    const __m256i ph1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws1), ones16);
    const __m256i pl1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws1), ones16);
    const __m256i p1 = _mm256_add_epi32(_mm256_slli_epi32(ph1, 7), pl1);
    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(lut_d[b1[0]] * sx), acc1);
  }
  out0 = hsum256_ps(acc0);
  out1 = hsum256_ps(acc1);
}

template <int NT>
static inline void dot_mxfp4_w2_q14_nt(const uint8_t* row,
                                       const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                       int n_blocks, float* out) {
  const float* lut_d = scale_luts().ue8m0_half;
  const __m256i val_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

  for (int b = 0; b < n_blocks; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 17;
    const float d = lut_d[blk[0]];
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask0f);
    const __m256i w = _mm256_shuffle_epi8(val_lut, nib);

    for (int t = 0; t < NT; ++t) {
      const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].hi));
      const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].lo));
      const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].sgn));
      const __m256i ws = _mm256_sign_epi8(w, qsgn);
      const __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws), ones16);
      const __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws), ones16);
      const __m256i p14 = _mm256_add_epi32(_mm256_slli_epi32(ph, 7), pl);
      acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p14), _mm256_set1_ps(d * s_ptrs[t][b]), acc[t]);
    }
  }
  for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
}

static inline void dot_mxfp4_w2_q8_2rows_nt1(const uint8_t* row0, const uint8_t* row1,
                                             const Q8Data32* qx_arr, const float* sx_arr,
                                             int n_blocks, float& out0, float& out1) {
  const float* lut_d = scale_luts().ue8m0_half;
  const __m256i mag_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
  const __m256i sgn_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_blocks; ++b) {
    const size_t off = static_cast<size_t>(b) * 17;
    if (b + 4 < n_blocks) {
      const size_t poff = static_cast<size_t>(b + 4) * 17;
      _mm_prefetch(reinterpret_cast<const char*>(row0 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(row1 + poff), _MM_HINT_T0);
    }
    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b].q));
    const float sx = sx_arr[b];

    const uint8_t* b0 = row0 + off;
    const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 1));
    const __m256i nib0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw0, 4), raw0), mask0f);
    const __m256i mag0 = _mm256_shuffle_epi8(mag_lut, nib0);
    const __m256i sgn0 = _mm256_shuffle_epi8(sgn_lut, nib0);
    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag0, _mm256_sign_epi8(qx, sgn0)), ones16);
    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(lut_d[b0[0]] * sx), acc0);

    const uint8_t* b1 = row1 + off;
    const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 1));
    const __m256i nib1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw1, 4), raw1), mask0f);
    const __m256i mag1 = _mm256_shuffle_epi8(mag_lut, nib1);
    const __m256i sgn1 = _mm256_shuffle_epi8(sgn_lut, nib1);
    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag1, _mm256_sign_epi8(qx, sgn1)), ones16);
    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(lut_d[b1[0]] * sx), acc1);
  }
  out0 = hsum256_ps(acc0);
  out1 = hsum256_ps(acc1);
}

static inline void dot_mxfp4_w2_q8_2rows_nt2(const uint8_t* row0, const uint8_t* row1,
                                             const Q8Data32* qx0_arr, const Q8Data32* qx1_arr,
                                             const float* sx0_arr, const float* sx1_arr,
                                             int n_blocks, float& o00, float& o01, float& o10, float& o11) {
  const float* lut_d = scale_luts().ue8m0_half;
  const __m256i mag_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
  const __m256i sgn_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
  __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();

  for (int b = 0; b < n_blocks; ++b) {
    const size_t off = static_cast<size_t>(b) * 17;
    if (b + 4 < n_blocks) {
      _mm_prefetch(reinterpret_cast<const char*>(row0 + static_cast<size_t>(b + 4) * 17), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(row1 + static_cast<size_t>(b + 4) * 17), _MM_HINT_T0);
    }
    const __m256i qx0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx0_arr[b].q));
    const __m256i qx1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx1_arr[b].q));
    const float sx0 = sx0_arr[b];
    const float sx1 = sx1_arr[b];

    const uint8_t* b0 = row0 + off;
    const float d0 = lut_d[b0[0]];
    const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 1));
    const __m256i nib0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw0, 4), raw0), mask0f);
    const __m256i mag0 = _mm256_shuffle_epi8(mag_lut, nib0);
    const __m256i sgn0 = _mm256_shuffle_epi8(sgn_lut, nib0);
    const __m256i p00 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag0, _mm256_sign_epi8(qx0, sgn0)), ones16);
    const __m256i p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag0, _mm256_sign_epi8(qx1, sgn0)), ones16);
    a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00), _mm256_set1_ps(d0 * sx0), a00);
    a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01), _mm256_set1_ps(d0 * sx1), a01);

    const uint8_t* b1 = row1 + off;
    const float d1 = lut_d[b1[0]];
    const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 1));
    const __m256i nib1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw1, 4), raw1), mask0f);
    const __m256i mag1 = _mm256_shuffle_epi8(mag_lut, nib1);
    const __m256i sgn1 = _mm256_shuffle_epi8(sgn_lut, nib1);
    const __m256i p10 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag1, _mm256_sign_epi8(qx0, sgn1)), ones16);
    const __m256i p11 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag1, _mm256_sign_epi8(qx1, sgn1)), ones16);
    a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10), _mm256_set1_ps(d1 * sx0), a10);
    a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11), _mm256_set1_ps(d1 * sx1), a11);
  }
  o00 = hsum256_ps(a00);
  o01 = hsum256_ps(a01);
  o10 = hsum256_ps(a10);
  o11 = hsum256_ps(a11);
}

template <int NT>
static inline void dot_mxfp4_w2_q8_nt(const uint8_t* row,
                                      const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                      int n_blocks, float* out) {
  const float* lut_d = scale_luts().ue8m0_half;
  const __m256i mag_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
  const __m256i sgn_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

  for (int b = 0; b < n_blocks; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 17;
    const float d = lut_d[blk[0]];
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask0f);
    const __m256i mag = _mm256_shuffle_epi8(mag_lut, nib);
    const __m256i sgn = _mm256_shuffle_epi8(sgn_lut, nib);
    for (int t = 0; t < NT; ++t) {
      const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].q));
      const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(mag, _mm256_sign_epi8(qx, sgn)), ones16);
      acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * s_ptrs[t][b]), acc[t]);
    }
  }
  for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
}

// ---- NVFP3_BLK32 AVX2 INT8 (W1/W3) + 14-bit Split-maddubs (W2) ----------------------------------------------------

static inline void decode_nvfp3_block_q8(const uint8_t* blk, const float* lut_s,
                                         const __m256i& mag_lut, const __m256i& sgn_lut,
                                         const __m256i& m3, const __m256i& m1,
                                         const __m256i& perm_L, const __m256i& sh_L, const __m256i& sh_H,
                                         __m256i& mag, __m256i& sgn, __m256& vs01) {
  vs01 = _mm256_set_m128(_mm_set1_ps(lut_s[blk[1]]), _mm_set1_ps(lut_s[blk[0]]));
  const __m128i l01 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 2));
  const __m256i vL = _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(_mm256_castsi128_si256(l01), perm_L), sh_L);
  uint32_t H;
  std::memcpy(&H, blk + 10, 4);
  const __m256i vH = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(H)), sh_H);
  const __m256i code = _mm256_or_si256(_mm256_and_si256(vL, m3), _mm256_slli_epi16(_mm256_and_si256(vH, m1), 2));
  mag = _mm256_shuffle_epi8(mag_lut, code);
  sgn = _mm256_shuffle_epi8(sgn_lut, code);
}

template <int NT>
static inline void dot_nvfp3_w1w3_q8_nt(const uint8_t* r1, const uint8_t* r3,
                                        const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                        int n_blocks, float* out_g, float* out_u) {
  const float* lut_s = scale_luts().e4m3_div64;
  const __m256i mag_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(113, 72, 41, 13, 13, 41, 72, 113, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i sgn_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1, -1, -1, -1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i m3 = _mm256_set1_epi8(0x03);
  const __m256i m1 = _mm256_set1_epi8(0x01);
  const __m256i perm_L = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
  const __m256i sh_L = _mm256_setr_epi32(0, 4, 2, 6, 0, 4, 2, 6);
  const __m256i sh_H = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i ones16 = _mm256_set1_epi16(1);

  __m256 acc_g[NT], acc_u[NT];
  for (int t = 0; t < NT; ++t) {
    acc_g[t] = _mm256_setzero_ps();
    acc_u[t] = _mm256_setzero_ps();
  }

  for (int b = 0; b < n_blocks; ++b) {
    __m256i mag1, sgn1, mag3, sgn3;
    __m256 vs1, vs3;
    decode_nvfp3_block_q8(r1 + static_cast<size_t>(b) * 14, lut_s, mag_lut, sgn_lut, m3, m1, perm_L, sh_L, sh_H, mag1, sgn1, vs1);
    decode_nvfp3_block_q8(r3 + static_cast<size_t>(b) * 14, lut_s, mag_lut, sgn_lut, m3, m1, perm_L, sh_L, sh_H, mag3, sgn3, vs3);

    for (int t = 0; t < NT; ++t) {
      const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].q));
      const __m256 vsx = _mm256_set1_ps(s_ptrs[t][b]);
      const __m256i pg = _mm256_madd_epi16(_mm256_maddubs_epi16(mag1, _mm256_sign_epi8(qx, sgn1)), ones16);
      const __m256i pu = _mm256_madd_epi16(_mm256_maddubs_epi16(mag3, _mm256_sign_epi8(qx, sgn3)), ones16);
      acc_g[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_mul_ps(vs1, vsx), acc_g[t]);
      acc_u[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu), _mm256_mul_ps(vs3, vsx), acc_u[t]);
    }
  }
  for (int t = 0; t < NT; ++t) {
    out_g[t] = hsum256_ps(acc_g[t]);
    out_u[t] = hsum256_ps(acc_u[t]);
  }
}

static inline void decode_nvfp3_block_i8(const uint8_t* blk, const float* lut_s,
                                         const __m256i& val_lut,
                                         const __m256i& m3, const __m256i& m1,
                                         const __m256i& perm_L, const __m256i& sh_L, const __m256i& sh_H,
                                         __m256i& val, __m256& vs01) {
  vs01 = _mm256_set_m128(_mm_set1_ps(lut_s[blk[1]]), _mm_set1_ps(lut_s[blk[0]]));
  const __m128i l01 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 2));
  const __m256i vL = _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(_mm256_castsi128_si256(l01), perm_L), sh_L);
  uint32_t H;
  std::memcpy(&H, blk + 10, 4);
  const __m256i vH = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(H)), sh_H);
  const __m256i code = _mm256_or_si256(_mm256_and_si256(vL, m3), _mm256_slli_epi16(_mm256_and_si256(vH, m1), 2));
  val = _mm256_shuffle_epi8(val_lut, code);
}

static inline void dot_nvfp3_w2_q14_2rows_nt1(const uint8_t* row0, const uint8_t* row1,
                                              const Q14Split32* qx_arr, const float* sx_arr,
                                              int n_blocks, float& out0, float& out1) {
  const float* lut_s = scale_luts().e4m3_div64;
  const __m256i val_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-113, -72, -41, -13, 13, 41, 72, 113, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i m3 = _mm256_set1_epi8(0x03);
  const __m256i m1 = _mm256_set1_epi8(0x01);
  const __m256i perm_L = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
  const __m256i sh_L = _mm256_setr_epi32(0, 4, 2, 6, 0, 4, 2, 6);
  const __m256i sh_H = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

  for (int b = 0; b < n_blocks; ++b) {
    const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b].hi));
    const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b].lo));
    const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_arr[b].sgn));
    const __m256 vsx = _mm256_set1_ps(sx_arr[b]);
    __m256i val0, val1;
    __m256 vs0, vs1;
    decode_nvfp3_block_i8(row0 + static_cast<size_t>(b) * 14, lut_s, val_lut, m3, m1, perm_L, sh_L, sh_H, val0, vs0);
    decode_nvfp3_block_i8(row1 + static_cast<size_t>(b) * 14, lut_s, val_lut, m3, m1, perm_L, sh_L, sh_H, val1, vs1);

    const __m256i ws0 = _mm256_sign_epi8(val0, qsgn);
    const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), ones16);
    const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
    const __m256i p0 = _mm256_add_epi32(_mm256_slli_epi32(ph0, 7), pl0);
    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(vs0, vsx), acc0);

    const __m256i ws1 = _mm256_sign_epi8(val1, qsgn);
    const __m256i ph1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws1), ones16);
    const __m256i pl1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws1), ones16);
    const __m256i p1 = _mm256_add_epi32(_mm256_slli_epi32(ph1, 7), pl1);
    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(vs1, vsx), acc1);
  }
  out0 = hsum256_ps(acc0);
  out1 = hsum256_ps(acc1);
}

template <int NT>
static inline void dot_nvfp3_w2_q14_nt(const uint8_t* row,
                                       const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                       int n_blocks, float* out) {
  const float* lut_s = scale_luts().e4m3_div64;
  const __m256i val_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-113, -72, -41, -13, 13, 41, 72, 113, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i m3 = _mm256_set1_epi8(0x03);
  const __m256i m1 = _mm256_set1_epi8(0x01);
  const __m256i perm_L = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
  const __m256i sh_L = _mm256_setr_epi32(0, 4, 2, 6, 0, 4, 2, 6);
  const __m256i sh_H = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

  for (int b = 0; b < n_blocks; ++b) {
    __m256i val;
    __m256 vs01;
    decode_nvfp3_block_i8(row + static_cast<size_t>(b) * 14, lut_s, val_lut, m3, m1, perm_L, sh_L, sh_H, val, vs01);
    for (int t = 0; t < NT; ++t) {
      const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].hi));
      const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].lo));
      const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][b].sgn));
      const __m256i ws = _mm256_sign_epi8(val, qsgn);
      const __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws), ones16);
      const __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws), ones16);
      const __m256i p14 = _mm256_add_epi32(_mm256_slli_epi32(ph, 7), pl);
      acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p14), _mm256_mul_ps(vs01, _mm256_set1_ps(s_ptrs[t][b])), acc[t]);
    }
  }
  for (int t = 0; t < NT; ++t) out[t] = hsum256_ps(acc[t]);
}

#else  // Scalar fallback (non-AVX2 builds)

static inline void quantize_f32_to_q8_blocks(const float* src, int n_blocks, DType dtype,
                                             Q8Data32* dst_q, float* dst_sc) {
  static constexpr int kNv3Perm[16] = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15};
  for (int b = 0; b < n_blocks; ++b) {
    const float* xb = src + b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
    if (!(amax > 0.0f)) {
      dst_sc[b] = 0.0f;
      std::memset(dst_q[b].q, 0, 32);
      std::memset(dst_q[b].a, 0, 32);
      continue;
    }
    dst_sc[b] = amax / 127.0f;
    const float inv = 127.0f / amax;
    int8_t tmp[32];
    for (int i = 0; i < 32; ++i) {
      int q = static_cast<int>(std::lround(xb[i] * inv));
      tmp[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
    if (dtype == DType::NVFP3_BLK32) {
      for (int i = 0; i < 16; ++i) {
        dst_q[b].q[i] = tmp[kNv3Perm[i]];
        dst_q[b].q[16 + i] = tmp[16 + kNv3Perm[i]];
      }
    } else {
      std::memcpy(dst_q[b].q, tmp, 32);
    }
    for (int i = 0; i < 32; ++i) {
      dst_q[b].a[i] = static_cast<uint8_t>(dst_q[b].q[i] < 0 ? -dst_q[b].q[i] : dst_q[b].q[i]);
    }
  }
}

static inline void quantize_f32_to_q14_block(const float* xb, DType dtype,
                                             Q14Split32* dst_q, float* dst_sc) {
  static constexpr int kNv3Perm[16] = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15};
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
  if (!(amax > 0.0f)) {
    *dst_sc = 0.0f;
    std::memset(dst_q->hi, 0, 32);
    std::memset(dst_q->lo, 0, 32);
    std::memset(dst_q->sgn, 0, 32);
    return;
  }
  *dst_sc = amax / 16128.0f;
  const float inv = 16128.0f / amax;
  uint8_t hi_t[32], lo_t[32];
  int8_t sgn_t[32];
  for (int i = 0; i < 32; ++i) {
    int q14 = static_cast<int>(std::lround(xb[i] * inv));
    q14 = std::max(-16128, std::min(16128, q14));
    const int av = (q14 < 0) ? -q14 : q14;
    hi_t[i] = static_cast<uint8_t>(av >> 7);
    lo_t[i] = static_cast<uint8_t>(av & 127);
    sgn_t[i] = static_cast<int8_t>((q14 > 0) ? 1 : ((q14 < 0) ? -1 : 0));
  }
  if (dtype == DType::NVFP3_BLK32) {
    for (int i = 0; i < 16; ++i) {
      dst_q->hi[i] = hi_t[kNv3Perm[i]];
      dst_q->lo[i] = lo_t[kNv3Perm[i]];
      dst_q->sgn[i] = sgn_t[kNv3Perm[i]];
      dst_q->hi[16 + i] = hi_t[16 + kNv3Perm[i]];
      dst_q->lo[16 + i] = lo_t[16 + kNv3Perm[i]];
      dst_q->sgn[16 + i] = sgn_t[16 + kNv3Perm[i]];
    }
  } else {
    std::memcpy(dst_q->hi, hi_t, 32);
    std::memcpy(dst_q->lo, lo_t, 32);
    std::memcpy(dst_q->sgn, sgn_t, 32);
  }
}

static inline void quantize_f16_to_q8_blocks(const uint16_t* src, int n_blocks, DType dtype,
                                             Q8Data32* dst_q, float* dst_sc) {
  if (is_vtq_dtype(dtype)) {
    const int n_vtq = n_blocks / 4;
    float tmp[128], rot_sub[32];
    for (int b = 0; b < n_vtq; ++b) {
      for (int i = 0; i < 128; ++i) tmp[i] = vx::quant::vtq::f16_to_f32(src[b * 128 + i]);
      vx::quant::vtq::rot128_2x64_fwd(tmp);
      for (int st = 0; st < 4; ++st) {
        for (int q = 0; q < 4; ++q) {
          const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
          std::memcpy(rot_sub + q * 8, tmp + col, 8 * sizeof(float));
        }
        quantize_f32_to_q8_blocks(rot_sub, 1, DType::MXFP4_BLK32, dst_q + b * 4 + st, dst_sc + b * 4 + st);
      }
    }
    return;
  }
  float tmp[32];
  for (int b = 0; b < n_blocks; ++b) {
    for (int i = 0; i < 32; ++i) tmp[i] = vx::quant::vtq::f16_to_f32(src[b * 32 + i]);
    quantize_f32_to_q8_blocks(tmp, 1, dtype, dst_q + b, dst_sc + b);
  }
}

static inline void quantize_vtq_mid128_block(const float* src128, bool use_q8,
                                             Q14Split32* dst_q14, Q8Data32* dst_q8, float* dst_sc) {
  float tmp[128], rot_sub[32];
  std::memcpy(tmp, src128, sizeof(tmp));
  vx::quant::vtq::rot128_2x64_fwd(tmp);
  for (int st = 0; st < 4; ++st) {
    for (int q = 0; q < 4; ++q) {
      const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
      std::memcpy(rot_sub + q * 8, tmp + col, 8 * sizeof(float));
    }
    if (use_q8) {
      quantize_f32_to_q8_blocks(rot_sub, 1, DType::MXFP4_BLK32, dst_q8 + st, dst_sc + st);
    } else {
      quantize_f32_to_q14_block(rot_sub, DType::MXFP4_BLK32, dst_q14 + st, dst_sc + st);
    }
  }
}

template <int TYPE, int NT>
static inline void dot_vtq_w1w3_q8_nt(const uint8_t* r1, const uint8_t* r3,
                                      const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                      int n_sub_blocks, float* out_g, float* out_u) {
  constexpr size_t BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int n_vtq = n_sub_blocks / 4;
  float w1_rot[128], w3_rot[128];
  for (int t = 0; t < NT; ++t) { out_g[t] = 0.0f; out_u[t] = 0.0f; }
  for (int b = 0; b < n_vtq; ++b) {
    vx::quant::vtq::decode_block_rot<TYPE>(r1 + static_cast<size_t>(b) * BB, w1_rot);
    vx::quant::vtq::decode_block_rot<TYPE>(r3 + static_cast<size_t>(b) * BB, w3_rot);
    for (int st = 0; st < 4; ++st) {
      const int sb = b * 4 + st;
      for (int q = 0; q < 4; ++q) {
        const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
        for (int k = 0; k < 8; ++k) {
          const int j = q * 8 + k;
          for (int t = 0; t < NT; ++t) {
            const float xv = static_cast<float>(q_ptrs[t][sb].q[j]) * s_ptrs[t][sb];
            out_g[t] += w1_rot[col + k] * xv;
            out_u[t] += w3_rot[col + k] * xv;
          }
        }
      }
    }
  }
}

template <int TYPE, int NT>
static inline void dot_vtq_w2_q14_nt(const uint8_t* row,
                                     const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                     int n_sub_blocks, float* out) {
  constexpr size_t BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int n_vtq = n_sub_blocks / 4;
  float w_rot[128];
  for (int t = 0; t < NT; ++t) out[t] = 0.0f;
  for (int b = 0; b < n_vtq; ++b) {
    vx::quant::vtq::decode_block_rot<TYPE>(row + static_cast<size_t>(b) * BB, w_rot);
    for (int st = 0; st < 4; ++st) {
      const int sb = b * 4 + st;
      for (int q = 0; q < 4; ++q) {
        const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
        for (int k = 0; k < 8; ++k) {
          const int j = q * 8 + k;
          for (int t = 0; t < NT; ++t) {
            const int qv = static_cast<int>(q_ptrs[t][sb].sgn[j]) *
                           ((static_cast<int>(q_ptrs[t][sb].hi[j]) << 7) + static_cast<int>(q_ptrs[t][sb].lo[j]));
            const float xv = static_cast<float>(qv) * s_ptrs[t][sb];
            out[t] += w_rot[col + k] * xv;
          }
        }
      }
    }
  }
}

template <int TYPE, int NT>
static inline void dot_vtq_w2_q8_nt(const uint8_t* row,
                                    const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                    int n_sub_blocks, float* out) {
  constexpr size_t BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int n_vtq = n_sub_blocks / 4;
  float w_rot[128];
  for (int t = 0; t < NT; ++t) out[t] = 0.0f;
  for (int b = 0; b < n_vtq; ++b) {
    vx::quant::vtq::decode_block_rot<TYPE>(row + static_cast<size_t>(b) * BB, w_rot);
    for (int st = 0; st < 4; ++st) {
      const int sb = b * 4 + st;
      for (int q = 0; q < 4; ++q) {
        const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
        for (int k = 0; k < 8; ++k) {
          const int j = q * 8 + k;
          for (int t = 0; t < NT; ++t) {
            const float xv = static_cast<float>(q_ptrs[t][sb].q[j]) * s_ptrs[t][sb];
            out[t] += w_rot[col + k] * xv;
          }
        }
      }
    }
  }
}

template <int NT>
static inline void dot_mxfp4_w1w3_q8_nt(const uint8_t* r1, const uint8_t* r3,
                                        const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                        int n_blocks, float* out_g, float* out_u) {
  for (int t = 0; t < NT; ++t) { out_g[t] = 0.0f; out_u[t] = 0.0f; }
  for (int b = 0; b < n_blocks; ++b) {
    const uint8_t* b1 = r1 + static_cast<size_t>(b) * 17;
    const uint8_t* b3 = r3 + static_cast<size_t>(b) * 17;
    const float d1 = scale_luts().ue8m0_half[b1[0]];
    const float d3 = scale_luts().ue8m0_half[b3[0]];
    for (int t = 0; t < NT; ++t) {
      int32_t sg = 0, su = 0;
      for (int j = 0; j < 16; ++j) {
        sg += vx::quant::nvfp::kMxfp4Val2[b1[1 + j] & 0x0f] * q_ptrs[t][b].q[j];
        sg += vx::quant::nvfp::kMxfp4Val2[b1[1 + j] >> 4] * q_ptrs[t][b].q[j + 16];
        su += vx::quant::nvfp::kMxfp4Val2[b3[1 + j] & 0x0f] * q_ptrs[t][b].q[j];
        su += vx::quant::nvfp::kMxfp4Val2[b3[1 + j] >> 4] * q_ptrs[t][b].q[j + 16];
      }
      out_g[t] += static_cast<float>(sg) * (d1 * s_ptrs[t][b]);
      out_u[t] += static_cast<float>(su) * (d3 * s_ptrs[t][b]);
    }
  }
}

template <int NT>
static inline void dot_mxfp4_w2_q14_nt(const uint8_t* row,
                                       const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                       int n_blocks, float* out) {
  for (int t = 0; t < NT; ++t) out[t] = 0.0f;
  for (int b = 0; b < n_blocks; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 17;
    const float d = scale_luts().ue8m0_half[blk[0]];
    for (int t = 0; t < NT; ++t) {
      int32_t s = 0;
      for (int j = 0; j < 16; ++j) {
        const int w0 = vx::quant::nvfp::kMxfp4Val2[blk[1 + j] & 0x0f];
        const int w1 = vx::quant::nvfp::kMxfp4Val2[blk[1 + j] >> 4];
        const int q0 = static_cast<int>(q_ptrs[t][b].sgn[j]) *
                       ((static_cast<int>(q_ptrs[t][b].hi[j]) << 7) + static_cast<int>(q_ptrs[t][b].lo[j]));
        const int q1 = static_cast<int>(q_ptrs[t][b].sgn[j + 16]) *
                       ((static_cast<int>(q_ptrs[t][b].hi[j + 16]) << 7) + static_cast<int>(q_ptrs[t][b].lo[j + 16]));
        s += w0 * q0 + w1 * q1;
      }
      out[t] += static_cast<float>(s) * (d * s_ptrs[t][b]);
    }
  }
}

template <int NT>
static inline void dot_mxfp4_w2_q8_nt(const uint8_t* row,
                                      const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                      int n_blocks, float* out) {
  for (int t = 0; t < NT; ++t) out[t] = 0.0f;
  for (int b = 0; b < n_blocks; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 17;
    const float d = scale_luts().ue8m0_half[blk[0]];
    for (int t = 0; t < NT; ++t) {
      int32_t s = 0;
      for (int j = 0; j < 16; ++j) {
        s += vx::quant::nvfp::kMxfp4Val2[blk[1 + j] & 0x0f] * q_ptrs[t][b].q[j];
        s += vx::quant::nvfp::kMxfp4Val2[blk[1 + j] >> 4] * q_ptrs[t][b].q[j + 16];
      }
      out[t] += static_cast<float>(s) * (d * s_ptrs[t][b]);
    }
  }
}

template <int NT>
static inline void dot_nvfp3_w1w3_q8_nt(const uint8_t* r1, const uint8_t* r3,
                                        const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                        int n_blocks, float* out_g, float* out_u) {
  static constexpr int kInv[16] = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15};
  float dq1[32], dq3[32];
  for (int t = 0; t < NT; ++t) { out_g[t] = 0.0f; out_u[t] = 0.0f; }
  for (int b = 0; b < n_blocks; ++b) {
    vx::quant::nvfp::dequant_block_nvfp3(r1 + static_cast<size_t>(b) * 14, dq1);
    vx::quant::nvfp::dequant_block_nvfp3(r3 + static_cast<size_t>(b) * 14, dq3);
    for (int t = 0; t < NT; ++t) {
      float g = 0.0f, u = 0.0f;
      const float sx = s_ptrs[t][b];
      for (int i = 0; i < 16; ++i) {
        g += dq1[kInv[i]] * q_ptrs[t][b].q[i] * sx + dq1[16 + kInv[i]] * q_ptrs[t][b].q[16 + i] * sx;
        u += dq3[kInv[i]] * q_ptrs[t][b].q[i] * sx + dq3[16 + kInv[i]] * q_ptrs[t][b].q[16 + i] * sx;
      }
      out_g[t] += g;
      out_u[t] += u;
    }
  }
}

template <int NT>
static inline void dot_nvfp3_w2_q14_nt(const uint8_t* row,
                                       const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                       int n_blocks, float* out) {
  static constexpr int kInv[16] = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15};
  float dq[32];
  for (int t = 0; t < NT; ++t) out[t] = 0.0f;
  for (int b = 0; b < n_blocks; ++b) {
    vx::quant::nvfp::dequant_block_nvfp3(row + static_cast<size_t>(b) * 14, dq);
    for (int t = 0; t < NT; ++t) {
      float s = 0.0f;
      const float sx = s_ptrs[t][b];
      for (int i = 0; i < 16; ++i) {
        const int q0 = static_cast<int>(q_ptrs[t][b].sgn[i]) *
                       ((static_cast<int>(q_ptrs[t][b].hi[i]) << 7) + static_cast<int>(q_ptrs[t][b].lo[i]));
        const int q1 = static_cast<int>(q_ptrs[t][b].sgn[16 + i]) *
                       ((static_cast<int>(q_ptrs[t][b].hi[16 + i]) << 7) + static_cast<int>(q_ptrs[t][b].lo[16 + i]));
        const float v0 = static_cast<float>(q0) * sx;
        const float v1 = static_cast<float>(q1) * sx;
        s += dq[kInv[i]] * v0 + dq[16 + kInv[i]] * v1;
      }
      out[t] += s;
    }
  }
}
#endif

template <int TYPE>
static inline void eval_vtq_w1w3_row_t(const uint8_t* r1, const uint8_t* r3,
                                       const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                       int n_tok, int n_blocks, float* out_g, float* out_u) {
  int t = 0;
  while (t < n_tok) {
    const int rem = n_tok - t;
    if (rem >= 4) { dot_vtq_w1w3_q8_nt<TYPE, 4>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 4; }
    else if (rem == 3) { dot_vtq_w1w3_q8_nt<TYPE, 3>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 3; }
    else if (rem == 2) { dot_vtq_w1w3_q8_nt<TYPE, 2>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 2; }
    else { dot_vtq_w1w3_q8_nt<TYPE, 1>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 1; }
  }
}

static inline void eval_w1w3_row(const uint8_t* r1, const uint8_t* r3, DType dtype,
                                 const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                 int n_tok, int n_blocks, float* out_g, float* out_u) {
  switch (dtype) {
    case DType::VTQ_T2:  eval_vtq_w1w3_row_t<vx::quant::vtq::kVTQ_T2>(r1, r3, q_ptrs, s_ptrs, n_tok, n_blocks, out_g, out_u); return;
    case DType::VTQ_T25: eval_vtq_w1w3_row_t<vx::quant::vtq::kVTQ_T2P5>(r1, r3, q_ptrs, s_ptrs, n_tok, n_blocks, out_g, out_u); return;
    case DType::VTQ_T3:  eval_vtq_w1w3_row_t<vx::quant::vtq::kVTQ_T3>(r1, r3, q_ptrs, s_ptrs, n_tok, n_blocks, out_g, out_u); return;
    case DType::VTQ_T35: eval_vtq_w1w3_row_t<vx::quant::vtq::kVTQ_T3P5>(r1, r3, q_ptrs, s_ptrs, n_tok, n_blocks, out_g, out_u); return;
    case DType::VTQ_T4:  eval_vtq_w1w3_row_t<vx::quant::vtq::kVTQ_T4>(r1, r3, q_ptrs, s_ptrs, n_tok, n_blocks, out_g, out_u); return;
    case DType::VTQ_T5:  eval_vtq_w1w3_row_t<vx::quant::vtq::kVTQ_T5>(r1, r3, q_ptrs, s_ptrs, n_tok, n_blocks, out_g, out_u); return;
    default: break;
  }
  int t = 0;
  while (t < n_tok) {
    const int rem = n_tok - t;
    if (dtype == DType::MXFP4_BLK32) {
      if (rem >= 4) { dot_mxfp4_w1w3_q8_nt<4>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 4; }
      else if (rem == 3) { dot_mxfp4_w1w3_q8_nt<3>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 3; }
      else if (rem == 2) { dot_mxfp4_w1w3_q8_nt<2>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 2; }
      else { dot_mxfp4_w1w3_q8_nt<1>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 1; }
    } else {
      if (rem >= 4) { dot_nvfp3_w1w3_q8_nt<4>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 4; }
      else if (rem == 3) { dot_nvfp3_w1w3_q8_nt<3>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 3; }
      else if (rem == 2) { dot_nvfp3_w1w3_q8_nt<2>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 2; }
      else { dot_nvfp3_w1w3_q8_nt<1>(r1, r3, q_ptrs + t, s_ptrs + t, n_blocks, out_g + t, out_u + t); t += 1; }
    }
  }
}

template <int TYPE>
static inline void eval_vtq_w2_row_q14_t(const uint8_t* row,
                                         const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                                         int n_tok, int n_blocks, float* out) {
  int t = 0;
  while (t < n_tok) {
    const int rem = n_tok - t;
    if (rem >= 4) { dot_vtq_w2_q14_nt<TYPE, 4>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 4; }
    else if (rem == 3) { dot_vtq_w2_q14_nt<TYPE, 3>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 3; }
    else if (rem == 2) { dot_vtq_w2_q14_nt<TYPE, 2>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 2; }
    else { dot_vtq_w2_q14_nt<TYPE, 1>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 1; }
  }
}

static inline void eval_w2_row(const uint8_t* row, DType dtype,
                               const Q14Split32* const* q_ptrs, const float* const* s_ptrs,
                               int n_tok, int n_blocks, float* out) {
  switch (dtype) {
    case DType::VTQ_T2:  eval_vtq_w2_row_q14_t<vx::quant::vtq::kVTQ_T2>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T25: eval_vtq_w2_row_q14_t<vx::quant::vtq::kVTQ_T2P5>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T3:  eval_vtq_w2_row_q14_t<vx::quant::vtq::kVTQ_T3>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T35: eval_vtq_w2_row_q14_t<vx::quant::vtq::kVTQ_T3P5>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T4:  eval_vtq_w2_row_q14_t<vx::quant::vtq::kVTQ_T4>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T5:  eval_vtq_w2_row_q14_t<vx::quant::vtq::kVTQ_T5>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    default: break;
  }
  int t = 0;
  while (t < n_tok) {
    const int rem = n_tok - t;
    if (dtype == DType::MXFP4_BLK32) {
      if (rem >= 4) { dot_mxfp4_w2_q14_nt<4>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 4; }
      else if (rem == 3) { dot_mxfp4_w2_q14_nt<3>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 3; }
      else if (rem == 2) { dot_mxfp4_w2_q14_nt<2>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 2; }
      else { dot_mxfp4_w2_q14_nt<1>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 1; }
    } else {
      if (rem >= 4) { dot_nvfp3_w2_q14_nt<4>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 4; }
      else if (rem == 3) { dot_nvfp3_w2_q14_nt<3>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 3; }
      else if (rem == 2) { dot_nvfp3_w2_q14_nt<2>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 2; }
      else { dot_nvfp3_w2_q14_nt<1>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 1; }
    }
  }
}

template <int TYPE>
static inline void eval_vtq_w2_row_q8_t(const uint8_t* row,
                                        const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                        int n_tok, int n_blocks, float* out) {
  int t = 0;
  while (t < n_tok) {
    const int rem = n_tok - t;
    if (rem >= 4) { dot_vtq_w2_q8_nt<TYPE, 4>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 4; }
    else if (rem == 3) { dot_vtq_w2_q8_nt<TYPE, 3>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 3; }
    else if (rem == 2) { dot_vtq_w2_q8_nt<TYPE, 2>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 2; }
    else { dot_vtq_w2_q8_nt<TYPE, 1>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 1; }
  }
}

static inline void eval_w2_row_q8(const uint8_t* row, DType dtype,
                                  const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                  int n_tok, int n_blocks, float* out) {
  switch (dtype) {
    case DType::VTQ_T2:  eval_vtq_w2_row_q8_t<vx::quant::vtq::kVTQ_T2>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T25: eval_vtq_w2_row_q8_t<vx::quant::vtq::kVTQ_T2P5>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T3:  eval_vtq_w2_row_q8_t<vx::quant::vtq::kVTQ_T3>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T35: eval_vtq_w2_row_q8_t<vx::quant::vtq::kVTQ_T3P5>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T4:  eval_vtq_w2_row_q8_t<vx::quant::vtq::kVTQ_T4>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    case DType::VTQ_T5:  eval_vtq_w2_row_q8_t<vx::quant::vtq::kVTQ_T5>(row, q_ptrs, s_ptrs, n_tok, n_blocks, out); return;
    default: break;
  }
  int t = 0;
  while (t < n_tok) {
    const int rem = n_tok - t;
    if (rem >= 4) { dot_mxfp4_w2_q8_nt<4>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 4; }
    else if (rem == 3) { dot_mxfp4_w2_q8_nt<3>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 3; }
    else if (rem == 2) { dot_mxfp4_w2_q8_nt<2>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 2; }
    else { dot_mxfp4_w2_q8_nt<1>(row, q_ptrs + t, s_ptrs + t, n_blocks, out + t); t += 1; }
  }
}

#if VXDS_HAVE_AVX2
static inline void dot_any_w1w3_2rows_nt1(DType dtype,
                                          const uint8_t* r1_0, const uint8_t* r1_1,
                                          const uint8_t* r3_0, const uint8_t* r3_1,
                                          const Q8Data32* qx_arr, const float* sx_arr,
                                          int n_blocks, float& g0, float& u0, float& g1, float& u1) {
  switch (dtype) {
    case DType::VTQ_T2:  dot_vtq_w1w3_q8_2rows_nt1<vx::quant::vtq::kVTQ_T2>(r1_0, r1_1, r3_0, r3_1, qx_arr, sx_arr, n_blocks, g0, u0, g1, u1); return;
    case DType::VTQ_T25: dot_vtq_w1w3_q8_2rows_nt1<vx::quant::vtq::kVTQ_T2P5>(r1_0, r1_1, r3_0, r3_1, qx_arr, sx_arr, n_blocks, g0, u0, g1, u1); return;
    case DType::VTQ_T3:  dot_vtq_w1w3_q8_2rows_nt1<vx::quant::vtq::kVTQ_T3>(r1_0, r1_1, r3_0, r3_1, qx_arr, sx_arr, n_blocks, g0, u0, g1, u1); return;
    case DType::VTQ_T35: dot_vtq_w1w3_q8_2rows_nt1<vx::quant::vtq::kVTQ_T3P5>(r1_0, r1_1, r3_0, r3_1, qx_arr, sx_arr, n_blocks, g0, u0, g1, u1); return;
    case DType::VTQ_T4:  dot_vtq_w1w3_q8_2rows_nt1<vx::quant::vtq::kVTQ_T4>(r1_0, r1_1, r3_0, r3_1, qx_arr, sx_arr, n_blocks, g0, u0, g1, u1); return;
    case DType::VTQ_T5:  dot_vtq_w1w3_q8_2rows_nt1<vx::quant::vtq::kVTQ_T5>(r1_0, r1_1, r3_0, r3_1, qx_arr, sx_arr, n_blocks, g0, u0, g1, u1); return;
    default:             dot_mxfp4_w1w3_q8_2rows_nt1(r1_0, r1_1, r3_0, r3_1, qx_arr, sx_arr, n_blocks, g0, u0, g1, u1); return;
  }
}

static inline void dot_any_w2_q14_2rows_nt1(DType dtype, const uint8_t* row0, const uint8_t* row1,
                                            const Q14Split32* qx_arr, const float* sx_arr,
                                            int n_blocks, float& out0, float& out1) {
  switch (dtype) {
    case DType::VTQ_T2:        dot_vtq_w2_q14_2rows_nt1<vx::quant::vtq::kVTQ_T2>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T25:       dot_vtq_w2_q14_2rows_nt1<vx::quant::vtq::kVTQ_T2P5>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T3:        dot_vtq_w2_q14_2rows_nt1<vx::quant::vtq::kVTQ_T3>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T35:       dot_vtq_w2_q14_2rows_nt1<vx::quant::vtq::kVTQ_T3P5>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T4:        dot_vtq_w2_q14_2rows_nt1<vx::quant::vtq::kVTQ_T4>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T5:        dot_vtq_w2_q14_2rows_nt1<vx::quant::vtq::kVTQ_T5>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::MXFP4_BLK32:   dot_mxfp4_w2_q14_2rows_nt1(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    default:                   dot_nvfp3_w2_q14_2rows_nt1(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
  }
}

static inline void dot_any_w2_q8_2rows_nt1(DType dtype, const uint8_t* row0, const uint8_t* row1,
                                           const Q8Data32* qx_arr, const float* sx_arr,
                                           int n_blocks, float& out0, float& out1) {
  switch (dtype) {
    case DType::VTQ_T2:  dot_vtq_w2_q8_2rows_nt1<vx::quant::vtq::kVTQ_T2>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T25: dot_vtq_w2_q8_2rows_nt1<vx::quant::vtq::kVTQ_T2P5>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T3:  dot_vtq_w2_q8_2rows_nt1<vx::quant::vtq::kVTQ_T3>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T35: dot_vtq_w2_q8_2rows_nt1<vx::quant::vtq::kVTQ_T3P5>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T4:  dot_vtq_w2_q8_2rows_nt1<vx::quant::vtq::kVTQ_T4>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    case DType::VTQ_T5:  dot_vtq_w2_q8_2rows_nt1<vx::quant::vtq::kVTQ_T5>(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
    default:             dot_mxfp4_w2_q8_2rows_nt1(row0, row1, qx_arr, sx_arr, n_blocks, out0, out1); return;
  }
}
#endif

static std::atomic<int> g_runtime_w2_q8{-1};

static inline bool cpu_use_w2_q8() {
  return ::vx::ds41::get_runtime_w2_q8();
}

// ---- Linux NUMA Topology & Strict MPOL_BIND Allocation Helpers ----------------------------------------------------

struct NumaNodeInfo {
  int os_node_id = 0;
  std::vector<int> phys_cpus;
};

#ifdef __linux__
static std::vector<int> parse_cpu_list_file(const std::string& path) {
  std::vector<int> out;
  std::ifstream ifs(path);
  std::string line;
  if (!std::getline(ifs, line)) return out;
  std::stringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    const size_t dash = tok.find('-');
    if (dash == std::string::npos) {
      out.push_back(std::atoi(tok.c_str()));
    } else {
      const int a = std::atoi(tok.substr(0, dash).c_str());
      const int b = std::atoi(tok.substr(dash + 1).c_str());
      for (int c = a; c <= b; ++c) out.push_back(c);
    }
  }
  return out;
}

static int primary_core_sibling(int cpu) {
  const auto sibs = parse_cpu_list_file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
  if (sibs.empty()) return cpu;
  return *std::min_element(sibs.begin(), sibs.end());
}

static std::vector<NumaNodeInfo> detect_numa_nodes() {
  std::vector<NumaNodeInfo> nodes;
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  const bool have_aff = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
  for (int nid = 0; nid < 64 && static_cast<int>(nodes.size()) < kMaxNumaShards; ++nid) {
    const auto cpus = parse_cpu_list_file("/sys/devices/system/node/node" + std::to_string(nid) + "/cpulist");
    if (cpus.empty()) continue;
    std::set<int> seen_cores;
    NumaNodeInfo info;
    info.os_node_id = nid;
    for (int c : cpus) {
      if (c < 0 || c >= CPU_SETSIZE) continue;
      if (have_aff && !CPU_ISSET(c, &allowed)) continue;
      const int core_id = primary_core_sibling(c);
      if (seen_cores.insert(core_id).second) {
        info.phys_cpus.push_back(c);
      }
    }
    if (!info.phys_cpus.empty()) nodes.push_back(std::move(info));
  }
  if (nodes.empty()) {
    nodes.push_back({0, {}});
    return nodes;
  }
  size_t pow2 = 1;
  while ((pow2 << 1) <= nodes.size() && (pow2 << 1) <= static_cast<size_t>(kMaxNumaShards)) pow2 <<= 1;
  nodes.resize(pow2);
  return nodes;
}

static int linux_cgroup_cpu_quota_cores_ds41() {
  int quota_cores = 0;
  {
    std::ifstream f("/sys/fs/cgroup/cpu.max");
    std::string q_str;
    int64_t period = 0;
    if (f >> q_str >> period && q_str != "max" && period > 0) {
      const int64_t q = std::atoll(q_str.c_str());
      if (q > 0) quota_cores = static_cast<int>(std::max<int64_t>(1, q / period));
    }
  }
  if (quota_cores <= 0) {
    std::ifstream fq("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
    std::ifstream fp("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
    int64_t q = 0, period = 0;
    if ((fq >> q) && (fp >> period) && q > 0 && period > 0) {
      quota_cores = static_cast<int>(std::max<int64_t>(1, q / period));
    }
  }
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
    const int aff = CPU_COUNT(&mask);
    if (aff > 0) quota_cores = (quota_cores > 0) ? std::min(quota_cores, aff) : aff;
  }
  return quota_cores;
}
#else
static std::vector<NumaNodeInfo> detect_numa_nodes() {
  return {{0, {}}};
}
#endif

// ---- Persistent NUMA-Local Work-Stealing Threadpool ---------------------------------------------------------------
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // structure padded due to alignas(64) cache-line isolation
#endif
class CpuMoePool {
 public:
  static CpuMoePool& instance() {
    static CpuMoePool pool;
    return pool;
  }

  int num_threads() const { return n_threads_; }
  int num_numa_nodes() const { return n_shards_; }
  int numa_node_id(int shard_idx) const {
    return (shard_idx >= 0 && shard_idx < n_shards_) ? node_ids_[shard_idx] : 0;
  }

  void run_batch(const uint16_t* x_f16_host, int M,
                 const CpuColdExpertJob* jobs, int n_jobs,
                 DType dtype, int dim, int inter_dim, float swiglu_limit,
                 float* y_f32_out, bool accumulate = false,
                 double* imp_mid_accum = nullptr,
                 bool reuse_x_prequant = false,
                 bool mixed_vtq = false) {
    if (n_jobs <= 0 || M <= 0) return;

    // Serialize concurrent multi-replica callers against shared scratch buffers, WorkCtx, and shard barriers.
    std::lock_guard<std::mutex> exec_lock(exec_mu_);

    const bool is_vtq = mixed_vtq || is_vtq_dtype(dtype);
    const DType eff_batch_dtype = mixed_vtq ? DType::VTQ_T3 : dtype;
    const int dim_blks = dim / 32;
    const int inter_blks = inter_dim / 32;

    // 1. Quantize (& for VTQ, R_64-rotate) [M, dim] FP16 -> per-32-subblock Q8 once per layer
    const size_t x_blks = static_cast<size_t>(M) * static_cast<size_t>(dim_blks);
    const bool skip_p0 = reuse_x_prequant && is_vtq && last_x_is_vtq_ &&
                         (x_f16_host == last_x_ptr_) && (M == last_x_M_) &&
                         (dim == last_x_dim_) && (x_q8_.size() >= x_blks);
    if (x_q8_.size() < x_blks) {
      x_q8_.resize(x_blks);
      x_sc_.resize(x_blks);
    }

    // 2. Size FP32 mid + Q14Split32 / Q8 buffers for Phase 2 W2
    job_tok_off_.resize(static_cast<size_t>(n_jobs));
    int total_toks = 0;
    for (int j = 0; j < n_jobs; ++j) {
      job_tok_off_[static_cast<size_t>(j)] = total_toks;
      total_toks += jobs[j].n_tok;
    }
    const size_t mid_elems = static_cast<size_t>(total_toks) * static_cast<size_t>(inter_dim);
    const size_t mid_blks = static_cast<size_t>(total_toks) * static_cast<size_t>(inter_blks);
    if (mid_buf_.size() < mid_elems) mid_buf_.resize(mid_elems);
    if (mid_q14_.size() < mid_blks) {
      mid_q14_.resize(mid_blks);
      mid_q8_.resize(mid_blks);
      mid_sc_.resize(mid_blks);
    }

    ctx_.x_f16 = x_f16_host;
    ctx_.M = M;
    ctx_.jobs = jobs;
    ctx_.n_jobs = n_jobs;
    ctx_.total_toks = total_toks;
    ctx_.dtype = eff_batch_dtype;
    ctx_.is_vtq = is_vtq;
    ctx_.mixed_vtq = mixed_vtq;
    ctx_.dim = dim;
    ctx_.inter_dim = inter_dim;
    ctx_.swiglu_limit = swiglu_limit;
    ctx_.accumulate = accumulate;
    ctx_.use_w2_q8 = ((eff_batch_dtype == DType::MXFP4_BLK32 || is_vtq) && cpu_use_w2_q8());
    ctx_.x_q8 = x_q8_.data();
    ctx_.x_sc = x_sc_.data();
    ctx_.mid_buf = mid_buf_.data();
    ctx_.mid_q14 = mid_q14_.data();
    ctx_.mid_q8 = mid_q8_.data();
    ctx_.mid_sc = mid_sc_.data();
    ctx_.job_tok_off = job_tok_off_.data();
    ctx_.y_out = y_f32_out;
    ctx_.dim_blks = dim_blks;
    ctx_.inter_blks = inter_blks;
    if (is_vtq) {
      const size_t vbb = vtq_block_bytes_for(eff_batch_dtype);
      ctx_.w1_row_bytes = static_cast<size_t>(dim / 128) * vbb;
      ctx_.w2_row_bytes = static_cast<size_t>(inter_dim / 128) * vbb;
    } else {
      const size_t nbb = (eff_batch_dtype == DType::MXFP4_BLK32) ? vx::quant::nvfp::kMxfp4BlockBytes
                                                                 : vx::quant::nvfp::kNvfp3BlockBytes;
      ctx_.w1_row_bytes = static_cast<size_t>(dim_blks) * nbb;
      ctx_.w2_row_bytes = static_cast<size_t>(inter_blks) * nbb;
    }
    ctx_.sz_w1 = static_cast<size_t>(inter_dim) * ctx_.w1_row_bytes;
    ctx_.n_shards = n_shards_;
    ctx_.row_tile = (is_vtq && n_jobs <= 3) ? 16 : 32;
    if (is_vtq && n_shards_ > 1 && (inter_dim % (ctx_.row_tile * n_shards_) != 0)) {
      if (inter_dim % (16 * n_shards_) == 0) ctx_.row_tile = 16;
      else if (inter_dim % (8 * n_shards_) == 0) ctx_.row_tile = 8;
    }
    ctx_.n_row_tiles = (inter_dim + ctx_.row_tile - 1) / ctx_.row_tile;
    ctx_.dim_tile = (n_jobs <= 2) ? 8 : 16;
    if (n_shards_ > 1 && ctx_.dim_tile == 16 && (dim % (16 * n_shards_) != 0) && (dim % (8 * n_shards_) == 0)) {
      ctx_.dim_tile = 8;
    }
    ctx_.n_dim_tiles = (dim + ctx_.dim_tile - 1) / ctx_.dim_tile;
    ctx_.stripe_ok = (n_shards_ <= 1) ||
                     ((inter_dim == ctx_.n_row_tiles * ctx_.row_tile) &&
                      (ctx_.n_row_tiles % n_shards_ == 0) &&
                      (dim == ctx_.n_dim_tiles * ctx_.dim_tile) &&
                      (ctx_.n_dim_tiles % n_shards_ == 0));

    // Phase 0 tiling: split across (m, 512-elem cacheline-aligned subblock tile) when M < n_threads_
    // so M=2..15 (including DSpark M=8 verify!) utilizes all active NUMA shards & cores with zero false sharing!
    const int p0_unit_sub = is_vtq ? 4 : 1;
    const int p0_n_units = dim_blks / p0_unit_sub;
    int p0_unit_tile = p0_n_units;
    if (M < n_threads_ && p0_n_units > 4) {
      const int min_units = is_vtq ? 4 : 16;  // 16 subblocks = 64B cache line of x_sc -> zero false sharing
      const int want_tiles_per_tok = std::max(1, (n_threads_ + M - 1) / M);
      p0_unit_tile = std::max(min_units, (p0_n_units + want_tiles_per_tok - 1) / want_tiles_per_tok);
    }
    ctx_.p0_sub_tile = p0_unit_tile * p0_unit_sub;
    ctx_.p0_tiles_per_tok = (dim_blks + ctx_.p0_sub_tile - 1) / ctx_.p0_sub_tile;
    const int p0_total = M * ctx_.p0_tiles_per_tok;

    // Phase 3 tiling: split across (row, vtq_blk_tile) when total_toks < n_threads_
    // so total_toks=2..31 (every decode/verify round!) fans out across all active NUMA shards & cores!
    const int inter_vtq = is_vtq ? (inter_dim / 128) : 0;
    int p3_vtq_tile = std::max(1, inter_vtq);
    if (is_vtq && total_toks > 0 && total_toks < n_threads_ && inter_vtq > 2) {
      const int want_tiles_per_row = std::max(1, (n_threads_ + total_toks - 1) / total_toks);
      p3_vtq_tile = std::max(2, (inter_vtq + want_tiles_per_row - 1) / want_tiles_per_row);
    }
    ctx_.p3_vtq_tile = p3_vtq_tile;
    ctx_.p3_tiles_per_row = (inter_vtq > 0) ? ((inter_vtq + p3_vtq_tile - 1) / p3_vtq_tile) : 1;
    const int p3_total = is_vtq ? (total_toks * ctx_.p3_tiles_per_row) : 0;

    for (int s = 0; s < n_shards_; ++s) {
      ctx_.p0_begin[s] = (s * p0_total) / n_shards_;
      ctx_.p0_end[s] = ((s + 1) * p0_total) / n_shards_;
      ctx_.p0_tasks[s] = ctx_.p0_end[s] - ctx_.p0_begin[s];
      ctx_.rt_begin[s] = (s * ctx_.n_row_tiles) / n_shards_;
      ctx_.rt_end[s] = ((s + 1) * ctx_.n_row_tiles) / n_shards_;
      ctx_.dt_begin[s] = (s * ctx_.n_dim_tiles) / n_shards_;
      ctx_.dt_end[s] = ((s + 1) * ctx_.n_dim_tiles) / n_shards_;
      ctx_.p1_tasks[s] = n_jobs * (ctx_.rt_end[s] - ctx_.rt_begin[s]);
      ctx_.p2_tasks[s] = ctx_.dt_end[s] - ctx_.dt_begin[s];
      ctx_.p3_begin[s] = (s * p3_total) / n_shards_;
      ctx_.p3_end[s] = ((s + 1) * p3_total) / n_shards_;
      ctx_.p3_tasks[s] = ctx_.p3_end[s] - ctx_.p3_begin[s];
    }

    // Phase 0: Parallel FP16 -> Q8 (+ R_64 rotation) for all M >= 2 across active NUMA shards; inline only for M == 1.
    // Skipped automatically when `reuse_x_prequant == true` across consecutive mixed-VTQ dtype buckets on the same layer.
    if (!skip_p0) {
      if (M >= 2 && n_threads_ > 1 && !workers_.empty()) {
        dispatch_phase(0);
      } else {
        for (int m = 0; m < M; ++m) {
          quantize_f16_to_q8_blocks(x_f16_host + static_cast<size_t>(m) * dim, dim_blks, eff_batch_dtype,
                                    x_q8_.data() + static_cast<size_t>(m) * dim_blks,
                                    x_sc_.data() + static_cast<size_t>(m) * dim_blks);
        }
      }
      last_x_ptr_ = x_f16_host;
      last_x_M_ = M;
      last_x_dim_ = dim;
      last_x_is_vtq_ = is_vtq;
    }

    // Phase 1: W1 + W3 (AVX2 INT8 maddubs) + clamped SwiGLU
    dispatch_phase(1);

    // Phase 3: For VTQ (128-elem R_64 rotation), rotate & quantize mid_buf [total_toks, inter_dim] in parallel for total_toks >= 2!
    if (is_vtq && total_toks > 0) {
      if (total_toks >= 2 && n_threads_ > 1 && !workers_.empty()) {
        dispatch_phase(3);
      } else {
        for (int row = 0; row < total_toks; ++row) {
          const float* mr = mid_buf_.data() + static_cast<size_t>(row) * static_cast<size_t>(inter_dim);
          const size_t qoff = static_cast<size_t>(row) * static_cast<size_t>(inter_blks);
          for (int b = 0; b < inter_vtq; ++b) {
            quantize_vtq_mid128_block(mr + b * 128, ctx_.use_w2_q8,
                                      mid_q14_.data() + qoff + b * 4,
                                      mid_q8_.data() + qoff + b * 4,
                                      mid_sc_.data() + qoff + b * 4);
          }
        }
      }
    }

    if (imp_mid_accum != nullptr) {
      for (int row = 0; row < total_toks; ++row) {
        const float* mr = mid_buf_.data() + static_cast<size_t>(row) * static_cast<size_t>(inter_dim);
        for (int c = 0; c < inter_dim; ++c) {
          const double v = static_cast<double>(mr[c]);
          if (std::isfinite(v)) imp_mid_accum[c] += v * v;
        }
      }
    }

    // Phase 2: W2 down-projection (AVX2 14-bit split-maddubs / Q8 maddubs, 100% NUMA-local)
    dispatch_phase(2);
  }

 private:
  struct WorkCtx {
    const uint16_t* x_f16 = nullptr;
    int M = 0;
    const CpuColdExpertJob* jobs = nullptr;
    int n_jobs = 0;
    int total_toks = 0;
    DType dtype = DType::MXFP4_BLK32;
    bool is_vtq = false;
    bool mixed_vtq = false;
    int dim = 0;
    int inter_dim = 0;
    float swiglu_limit = 0.0f;
    bool accumulate = false;
    bool use_w2_q8 = false;
    Q8Data32* x_q8 = nullptr;
    float* x_sc = nullptr;
    float* mid_buf = nullptr;
    Q14Split32* mid_q14 = nullptr;
    Q8Data32* mid_q8 = nullptr;
    float* mid_sc = nullptr;
    const int* job_tok_off = nullptr;
    float* y_out = nullptr;
    size_t w1_row_bytes = 0;
    size_t w2_row_bytes = 0;
    int dim_blks = 0;
    int inter_blks = 0;
    size_t sz_w1 = 0;
    int row_tile = 32;
    int n_row_tiles = 0;
    int dim_tile = 32;
    int n_dim_tiles = 0;
    int n_shards = 1;
    bool stripe_ok = true;
    int p0_sub_tile = 0;
    int p0_tiles_per_tok = 1;
    int p0_begin[kMaxNumaShards] = {};
    int p0_end[kMaxNumaShards] = {};
    int p0_tasks[kMaxNumaShards] = {};
    int rt_begin[kMaxNumaShards] = {};
    int rt_end[kMaxNumaShards] = {};
    int dt_begin[kMaxNumaShards] = {};
    int dt_end[kMaxNumaShards] = {};
    int p1_tasks[kMaxNumaShards] = {};
    int p2_tasks[kMaxNumaShards] = {};
    int p3_vtq_tile = 1;
    int p3_tiles_per_row = 1;
    int p3_begin[kMaxNumaShards] = {};
    int p3_end[kMaxNumaShards] = {};
    int p3_tasks[kMaxNumaShards] = {};
  };

  struct TaskScratch {
    std::vector<const Q8Data32*> q8_ptrs;
    std::vector<const Q14Split32*> q14_ptrs;
    std::vector<const float*> s_ptrs;
    std::vector<float> gv;
    std::vector<float> uv;
    std::vector<float> out;
  };

  struct alignas(64) ShardSync {
    alignas(64) std::atomic<int> next_task{0};
    alignas(64) std::atomic<int> tasks_done{0};
    alignas(64) std::atomic<uint64_t> state{0};
    int total_tasks = 0;
    int n_workers = 0;
    int n_threads = 1;
  };

  CpuMoePool() {
    (void)scale_luts();
    auto nodes = detect_numa_nodes();
    int total_phys = 0;
    int min_phys_per_node = 1 << 20;
    for (const auto& nd : nodes) {
      const int c = static_cast<int>(nd.phys_cpus.size());
      total_phys += c;
      if (c > 0 && c < min_phys_per_node) min_phys_per_node = c;
    }

    unsigned hw = std::thread::hardware_concurrency();
    int def_t = (total_phys > 0) ? total_phys
                                 : ((hw >= 32) ? static_cast<int>(hw / 2) : static_cast<int>(std::max(1u, hw)));
    if (nodes.size() > 1 && min_phys_per_node >= 4 && min_phys_per_node < (1 << 20)) {
      // On >=4-NUMA servers (e.g. 8-NUMA Dual EPYC 7452, 8 phys/node), reserving 1 core/node leaves
      // cpus[0] free on EVERY node (8 reserved physical cores total -> zero helper collision with
      // TpepLaunchPool/Engram) while unlocking 56 vs 48 balanced AVX2+FMA worker cores (+16.7%)!
      const int reserve = (min_phys_per_node >= 8 && nodes.size() < 4) ? 2 : 1;
      def_t = static_cast<int>(nodes.size()) * (min_phys_per_node - reserve);
    }
#ifdef __linux__
    // Pack #DS1: Respect container cgroup v1/v2 CFS CPU quota (e.g., Vast.ai cpu.max) so spin-barrier workers
    // NEVER oversubscribe the container quota and CFS-freeze during DeepSeek-V4.1 CPU cold MoE!
    const int cg_cores = linux_cgroup_cpu_quota_cores_ds41();
    if (cg_cores > 0 && cg_cores < def_t) {
      const int slack = (cg_cores >= 32) ? std::max(10, cg_cores / 6)
                                         : ((cg_cores >= 8) ? 2 : ((cg_cores >= 4) ? 1 : 0));
      def_t = std::max(1, cg_cores - slack);
      if (nodes.size() > 1 && def_t > 2) {
        def_t -= (def_t % static_cast<int>(nodes.size()));
      }
    }
#endif
    if (const char* env = std::getenv("VXDS_CPU_THREADS")) {
      int v = std::atoi(env);
      if (v >= 0) def_t = v;
    }
    n_threads_ = def_t;
    n_shards_ = static_cast<int>(nodes.size());
    for (int s = 0; s < n_shards_; ++s) node_ids_[s] = nodes[static_cast<size_t>(s)].os_node_id;

    if (n_threads_ <= 1) {
      n_shards_ = 1;
      return;
    }
    while (n_shards_ > 1 && n_threads_ < n_shards_) n_shards_ >>= 1;

    if (n_shards_ == 1) {
      caller_helps_shard0_ = true;
      const int n_workers = n_threads_ - 1;
      shards_[0].n_workers = n_workers;
      shards_[0].n_threads = n_threads_;
      workers_.reserve(static_cast<size_t>(n_workers));
      const auto& cpus = nodes[0].phys_cpus;
      for (int w = 0; w < n_workers; ++w) {
        std::vector<int> wcpus;
        if (!cpus.empty()) wcpus.push_back(cpus[static_cast<size_t>(w + 1) % cpus.size()]);
        workers_.emplace_back([this, wcpus = std::move(wcpus)]() { worker_loop(0, wcpus); });
      }
    } else {
      caller_helps_shard0_ = false;
      workers_.reserve(static_cast<size_t>(n_threads_));
      const bool domain_mask = (std::getenv("VXDS_CPU_DOMAIN_MASK") != nullptr &&
                                std::atoi(std::getenv("VXDS_CPU_DOMAIN_MASK")) != 0);
      for (int s = 0; s < n_shards_; ++s) {
        const int cnt = (n_threads_ / n_shards_) + (s < (n_threads_ % n_shards_) ? 1 : 0);
        shards_[s].n_workers = cnt;
        shards_[s].n_threads = cnt;
        const auto& cpus = nodes[static_cast<size_t>(s)].phys_cpus;
        const size_t ncpu = cpus.size();
        const size_t half = ncpu / 2;
        std::vector<int> dom_cpus;
        if (ncpu > 1 && static_cast<size_t>(cnt) < ncpu) {
          dom_cpus.assign(cpus.begin() + 1, cpus.end());
        } else {
          dom_cpus = cpus;
        }
        for (int j = 0; j < cnt; ++j) {
          std::vector<int> wcpus;
          if (!domain_mask && ncpu > 0) {
            const size_t jj = static_cast<size_t>(j) % ncpu;
            if (ncpu >= 4 && (ncpu & 1u) == 0u) {
              const size_t k = jj >> 1;
              const size_t idx = ((jj & 1u) == 0u) ? (ncpu - 1 - k) : (half - 1 - k);
              wcpus.push_back(cpus[idx]);
            } else {
              wcpus.push_back(cpus[ncpu - 1 - jj]);
            }
          } else {
            wcpus = dom_cpus;
          }
          workers_.emplace_back([this, s, wcpus = std::move(wcpus)]() { worker_loop(s, wcpus); });
        }
      }
    }
  }

  ~CpuMoePool() {
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_seq_cst);
        gen_.fetch_add(1, std::memory_order_seq_cst);
      }
      cv_.notify_all();
      for (auto& th : workers_) {
        if (th.joinable()) th.join();
      }
    }
  }

  void execute_phase0_task(int shard_s, int local_tid) {
    const int gtid = ctx_.p0_begin[shard_s] + local_tid;
    const int m = gtid / ctx_.p0_tiles_per_tok;
    const int tile = gtid % ctx_.p0_tiles_per_tok;
    const int sub0 = tile * ctx_.p0_sub_tile;
    const int sub1 = std::min(sub0 + ctx_.p0_sub_tile, ctx_.dim_blks);
    const int n_sub = sub1 - sub0;
    quantize_f16_to_q8_blocks(
        ctx_.x_f16 + static_cast<size_t>(m) * static_cast<size_t>(ctx_.dim) + static_cast<size_t>(sub0) * 32ULL,
        n_sub, ctx_.dtype,
        ctx_.x_q8 + static_cast<size_t>(m) * static_cast<size_t>(ctx_.dim_blks) + static_cast<size_t>(sub0),
        ctx_.x_sc + static_cast<size_t>(m) * static_cast<size_t>(ctx_.dim_blks) + static_cast<size_t>(sub0));
  }

  void execute_phase3_task(int shard_s, int local_tid) {
    const int gtid = ctx_.p3_begin[shard_s] + local_tid;
    const int row = gtid / ctx_.p3_tiles_per_row;
    const int tile = gtid % ctx_.p3_tiles_per_row;
    const int inter_vtq = ctx_.inter_dim / 128;
    const int b0 = tile * ctx_.p3_vtq_tile;
    const int b1 = std::min(b0 + ctx_.p3_vtq_tile, inter_vtq);
    const float* mr = ctx_.mid_buf + static_cast<size_t>(row) * static_cast<size_t>(ctx_.inter_dim);
    const size_t qoff = static_cast<size_t>(row) * static_cast<size_t>(ctx_.inter_blks);
    for (int b = b0; b < b1; ++b) {
      quantize_vtq_mid128_block(mr + b * 128, ctx_.use_w2_q8,
                                ctx_.mid_q14 + qoff + b * 4,
                                ctx_.mid_q8 + qoff + b * 4,
                                ctx_.mid_sc + qoff + b * 4);
    }
  }

#if VXDS_HAVE_AVX2
  template <typename Policy, int NT, typename SwigluStore>
  void run_p1_vtq3_2rows_nt(const uint8_t* w1_base, const uint8_t* w3_base,
                            int r0, int r1, int r_base, size_t row_bytes,
                            const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                            SwigluStore&& swiglu_store) {
    const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
    const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
    float g0[NT], u0[NT], g1[NT], u1[NT];
    int r = r0;
    for (; r + 1 < r1; r += 2) {
      const size_t roff0 = static_cast<size_t>(r - r_base) * row_bytes;
      const size_t roff1 = static_cast<size_t>(r + 1 - r_base) * row_bytes;
      if (zmm) {
        dot_vtq3_w1w3_q8_2rows_nt_zmm<Policy, NT>(w1_base + roff0, w1_base + roff1,
                                                  w3_base + roff0, w3_base + roff1,
                                                  q_ptrs, s_ptrs, ctx_.dim_blks, g0, u0, g1, u1);
      } else if (vnni) {
        dot_vtq3_w1w3_q8_2rows_nt_vnni<Policy, NT>(w1_base + roff0, w1_base + roff1,
                                                   w3_base + roff0, w3_base + roff1,
                                                   q_ptrs, s_ptrs, ctx_.dim_blks, g0, u0, g1, u1);
      } else {
        dot_vtq3_w1w3_q8_2rows_nt<Policy, NT>(w1_base + roff0, w1_base + roff1,
                                              w3_base + roff0, w3_base + roff1,
                                              q_ptrs, s_ptrs, ctx_.dim_blks, g0, u0, g1, u1);
      }
      for (int t = 0; t < NT; ++t) {
        swiglu_store(t, r, g0[t], u0[t]);
        swiglu_store(t, r + 1, g1[t], u1[t]);
      }
    }
    if (r < r1) {
      const size_t roff = static_cast<size_t>(r - r_base) * row_bytes;
      dot_vtq3_w1w3_q8_nt<Policy, NT>(w1_base + roff, w3_base + roff,
                                      q_ptrs, s_ptrs, ctx_.dim_blks, g0, u0);
      for (int t = 0; t < NT; ++t) swiglu_store(t, r, g0[t], u0[t]);
    }
  }

  template <typename PanelPolicy, typename SwigluStore>
  void run_p1_vtq_panel_tile(const uint8_t* w1_base, const uint8_t* w3_base,
                             int r0, int r1, int r_base, size_t row_bytes, int nt,
                             const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                             SwigluStore&& swiglu_store) {
    float g0[kVtqPanelMaxT], g1[kVtqPanelMaxT], u0[kVtqPanelMaxT], u1[kVtqPanelMaxT];
    for (int t_base = 0; t_base < nt; t_base += kVtqPanelMaxT) {
      const int tc = std::min(kVtqPanelMaxT, nt - t_base);
      const Q8Data32* const* qp = q_ptrs + t_base;
      const float* const* sp = s_ptrs + t_base;
      int r = r0;
      for (; r + 1 < r1; r += 2) {
        const size_t roff0 = static_cast<size_t>(r - r_base) * row_bytes;
        const size_t roff1 = static_cast<size_t>(r + 1 - r_base) * row_bytes;
        dot_vtq_q8_panel_2rows<PanelPolicy>(w1_base + roff0, w1_base + roff1, qp, sp, tc, ctx_.dim_blks, g0, g1);
        dot_vtq_q8_panel_2rows<PanelPolicy>(w3_base + roff0, w3_base + roff1, qp, sp, tc, ctx_.dim_blks, u0, u1);
        for (int k = 0; k < tc; ++k) {
          swiglu_store(t_base + k, r, g0[k], u0[k]);
          swiglu_store(t_base + k, r + 1, g1[k], u1[k]);
        }
      }
      if (r < r1) {
        const size_t roff = static_cast<size_t>(r - r_base) * row_bytes;
        dot_vtq_q8_panel_1row<PanelPolicy>(w1_base + roff, qp, sp, tc, ctx_.dim_blks, g0);
        dot_vtq_q8_panel_1row<PanelPolicy>(w3_base + roff, qp, sp, tc, ctx_.dim_blks, u0);
        for (int k = 0; k < tc; ++k) swiglu_store(t_base + k, r, g0[k], u0[k]);
      }
    }
  }

  template <typename SwigluStore>
  void run_p1_vtq_generic_panel(DType dtype, const uint8_t* w1_base, const uint8_t* w3_base,
                                int r0, int r1, int r_base, size_t row_bytes, int nt,
                                const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                                SwigluStore&& swiglu_store) {
    switch (dtype) {
      case DType::VTQ_T2:  run_p1_vtq_panel_tile<Vtq2PanelPolicy<Vtq2CanonPolicy>>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt, q_ptrs, s_ptrs, swiglu_store); return;
      case DType::VTQ_T25: run_p1_vtq_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T2P5>>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt, q_ptrs, s_ptrs, swiglu_store); return;
      case DType::VTQ_T35: run_p1_vtq_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T3P5>>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt, q_ptrs, s_ptrs, swiglu_store); return;
      case DType::VTQ_T4:  run_p1_vtq_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T4>>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt, q_ptrs, s_ptrs, swiglu_store); return;
      case DType::VTQ_T5:  run_p1_vtq_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T5>>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt, q_ptrs, s_ptrs, swiglu_store); return;
      default:             run_p1_vtq_panel_tile<Vtq3PanelPolicy<Vtq3CanonPolicy>>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt, q_ptrs, s_ptrs, swiglu_store); return;
    }
  }

  template <typename Policy, int NT, typename SwigluStore>
  void run_p1_vtq2_2rows_nt(const uint8_t* w1_base, const uint8_t* w3_base,
                            int r0, int r1, int r_base, size_t row_bytes,
                            const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                            SwigluStore&& swiglu_store) {
    float g0[NT], u0[NT], g1[NT], u1[NT];
    int r = r0;
    for (; r + 1 < r1; r += 2) {
      const size_t roff0 = static_cast<size_t>(r - r_base) * row_bytes;
      const size_t roff1 = static_cast<size_t>(r + 1 - r_base) * row_bytes;
      dot_vtq2_w1w3_q8_2rows_nt<Policy, NT>(w1_base + roff0, w1_base + roff1,
                                            w3_base + roff0, w3_base + roff1,
                                            q_ptrs, s_ptrs, ctx_.dim_blks, g0, u0, g1, u1);
      for (int t = 0; t < NT; ++t) {
        swiglu_store(t, r, g0[t], u0[t]);
        swiglu_store(t, r + 1, g1[t], u1[t]);
      }
    }
    if (r < r1) {
      const size_t roff = static_cast<size_t>(r - r_base) * row_bytes;
      dot_vtq2_w1w3_q8_nt<Policy, NT>(w1_base + roff, w3_base + roff,
                                      q_ptrs, s_ptrs, ctx_.dim_blks, g0, u0);
      for (int t = 0; t < NT; ++t) swiglu_store(t, r, g0[t], u0[t]);
    }
  }

  template <typename Policy, typename SwigluStore>
  void run_p1_vtq2_tile(const uint8_t* w1_base, const uint8_t* w3_base,
                        int r0, int r1, int r_base, size_t row_bytes, int nt,
                        const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                        float* gv, float* uv, SwigluStore&& swiglu_store) {
    if (nt == 1) {
      const Q8Data32* qp0 = q_ptrs[0];
      const float* sp0 = s_ptrs[0];
      int r = r0;
      for (; r + 1 < r1; r += 2) {
        const size_t roff0 = static_cast<size_t>(r - r_base) * row_bytes;
        const size_t roff1 = static_cast<size_t>(r + 1 - r_base) * row_bytes;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        dot_vtq2_w1w3_q8_2rows_nt1<Policy>(w1_base + roff0, w1_base + roff1,
                                           w3_base + roff0, w3_base + roff1,
                                           qp0, sp0, ctx_.dim_blks, g0, u0, g1, u1);
        swiglu_store(0, r, g0, u0);
        swiglu_store(0, r + 1, g1, u1);
      }
      if (r < r1) {
        const size_t roff = static_cast<size_t>(r - r_base) * row_bytes;
        dot_vtq2_w1w3_q8_nt<Policy, 1>(w1_base + roff, w3_base + roff, q_ptrs, s_ptrs, ctx_.dim_blks, gv, uv);
        swiglu_store(0, r, gv[0], uv[0]);
      }
    } else if (nt == 2) {
      run_p1_vtq2_2rows_nt<Policy, 2>(w1_base, w3_base, r0, r1, r_base, row_bytes, q_ptrs, s_ptrs, swiglu_store);
    } else if (nt == 3) {
      run_p1_vtq2_2rows_nt<Policy, 3>(w1_base, w3_base, r0, r1, r_base, row_bytes, q_ptrs, s_ptrs, swiglu_store);
    } else if (nt == 4) {
      run_p1_vtq2_2rows_nt<Policy, 4>(w1_base, w3_base, r0, r1, r_base, row_bytes, q_ptrs, s_ptrs, swiglu_store);
    } else {
      run_p1_vtq_panel_tile<Vtq2PanelPolicy<Policy>>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt,
                                                     q_ptrs, s_ptrs, swiglu_store);
    }
  }

  template <typename Policy, typename SwigluStore>
  void run_p1_vtq3_tile(const uint8_t* w1_base, const uint8_t* w3_base,
                        int r0, int r1, int r_base, size_t row_bytes, int nt,
                        const Q8Data32* const* q_ptrs, const float* const* s_ptrs,
                        float* gv, float* uv, SwigluStore&& swiglu_store) {
    if (nt == 1) {
      const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
      const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
      const Q8Data32* qp0 = q_ptrs[0];
      const float* sp0 = s_ptrs[0];
      int r = r0;
      for (; r + 1 < r1; r += 2) {
        const size_t roff0 = static_cast<size_t>(r - r_base) * row_bytes;
        const size_t roff1 = static_cast<size_t>(r + 1 - r_base) * row_bytes;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        if (zmm) {
          dot_vtq3_w1w3_q8_2rows_nt1_zmm<Policy>(w1_base + roff0, w1_base + roff1,
                                                 w3_base + roff0, w3_base + roff1,
                                                 qp0, sp0, ctx_.dim_blks, g0, u0, g1, u1);
        } else if (vnni) {
          dot_vtq3_w1w3_q8_2rows_nt1_vnni<Policy>(w1_base + roff0, w1_base + roff1,
                                                  w3_base + roff0, w3_base + roff1,
                                                  qp0, sp0, ctx_.dim_blks, g0, u0, g1, u1);
        } else {
          dot_vtq3_w1w3_q8_2rows_nt1<Policy>(w1_base + roff0, w1_base + roff1,
                                             w3_base + roff0, w3_base + roff1,
                                             qp0, sp0, ctx_.dim_blks, g0, u0, g1, u1);
        }
        swiglu_store(0, r, g0, u0);
        swiglu_store(0, r + 1, g1, u1);
      }
      if (r < r1) {
        const size_t roff = static_cast<size_t>(r - r_base) * row_bytes;
        dot_vtq3_w1w3_q8_nt<Policy, 1>(w1_base + roff, w3_base + roff, q_ptrs, s_ptrs, ctx_.dim_blks, gv, uv);
        swiglu_store(0, r, gv[0], uv[0]);
      }
    } else if (nt == 2) {
      run_p1_vtq3_2rows_nt<Policy, 2>(w1_base, w3_base, r0, r1, r_base, row_bytes, q_ptrs, s_ptrs, swiglu_store);
    } else if (nt == 3) {
      run_p1_vtq3_2rows_nt<Policy, 3>(w1_base, w3_base, r0, r1, r_base, row_bytes, q_ptrs, s_ptrs, swiglu_store);
    } else if (nt == 4) {
      run_p1_vtq3_2rows_nt<Policy, 4>(w1_base, w3_base, r0, r1, r_base, row_bytes, q_ptrs, s_ptrs, swiglu_store);
    } else {
      run_p1_vtq_panel_tile<Vtq3PanelPolicy<Policy>>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt,
                                                     q_ptrs, s_ptrs, swiglu_store);
    }
  }

  template <typename PanelPolicy>
  void run_p2_vtq_q8_panel_tile(const uint8_t* w2_base, int d0, int d1, int d_off, size_t rb2,
                                const CpuColdExpertJob& job, int base_off) {
    const int nt = job.n_tok;
    const Q8Data32* q_ptrs[kVtqPanelMaxT];
    const float* s_ptrs[kVtqPanelMaxT];
    float* yrows[kVtqPanelMaxT];
    float o0[kVtqPanelMaxT], o1[kVtqPanelMaxT];
    for (int t_base = 0; t_base < nt; t_base += kVtqPanelMaxT) {
      const int tc = std::min(kVtqPanelMaxT, nt - t_base);
      for (int k = 0; k < tc; ++k) {
        const size_t moff = static_cast<size_t>(base_off + t_base + k) * static_cast<size_t>(ctx_.inter_blks);
        q_ptrs[k] = ctx_.mid_q8 + moff;
        s_ptrs[k] = ctx_.mid_sc + moff;
        yrows[k] = ctx_.y_out + static_cast<size_t>(job.toks[t_base + k]) * static_cast<size_t>(ctx_.dim);
      }
      int d = d0;
      for (; d + 1 < d1; d += 2) {
        dot_vtq_q8_panel_2rows<PanelPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                            w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                            q_ptrs, s_ptrs, tc, ctx_.inter_blks, o0, o1);
        for (int k = 0; k < tc; ++k) {
          yrows[k][d] += o0[k];
          yrows[k][d + 1] += o1[k];
        }
      }
      if (d < d1) {
        dot_vtq_q8_panel_1row<PanelPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                           q_ptrs, s_ptrs, tc, ctx_.inter_blks, o0);
        for (int k = 0; k < tc; ++k) yrows[k][d] += o0[k];
      }
    }
  }

  void run_p2_vtq_generic_q8_panel(DType dtype, const uint8_t* w2_base, int d0, int d1, int d_off, size_t rb2,
                                   const CpuColdExpertJob& job, int base_off) {
    switch (dtype) {
      case DType::VTQ_T2:  run_p2_vtq_q8_panel_tile<Vtq2PanelPolicy<Vtq2CanonPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      case DType::VTQ_T25: run_p2_vtq_q8_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T2P5>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      case DType::VTQ_T35: run_p2_vtq_q8_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T3P5>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      case DType::VTQ_T4:  run_p2_vtq_q8_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T4>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      case DType::VTQ_T5:  run_p2_vtq_q8_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T5>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      default:             run_p2_vtq_q8_panel_tile<Vtq3PanelPolicy<Vtq3CanonPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
    }
  }

  template <typename PanelPolicy>
  void run_p2_vtq_q14_panel_tile(const uint8_t* w2_base, int d0, int d1, int d_off, size_t rb2,
                                 const CpuColdExpertJob& job, int base_off) {
    const int nt = job.n_tok;
    const Q14Split32* q_ptrs[kVtqPanelMaxT];
    const float* s_ptrs[kVtqPanelMaxT];
    float* yrows[kVtqPanelMaxT];
    float o0[kVtqPanelMaxT], o1[kVtqPanelMaxT];
    for (int t_base = 0; t_base < nt; t_base += kVtqPanelMaxT) {
      const int tc = std::min(kVtqPanelMaxT, nt - t_base);
      for (int k = 0; k < tc; ++k) {
        const size_t moff = static_cast<size_t>(base_off + t_base + k) * static_cast<size_t>(ctx_.inter_blks);
        q_ptrs[k] = ctx_.mid_q14 + moff;
        s_ptrs[k] = ctx_.mid_sc + moff;
        yrows[k] = ctx_.y_out + static_cast<size_t>(job.toks[t_base + k]) * static_cast<size_t>(ctx_.dim);
      }
      int d = d0;
      for (; d + 1 < d1; d += 2) {
        dot_vtq_q14_panel_2rows<PanelPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                             w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                             q_ptrs, s_ptrs, tc, ctx_.inter_blks, o0, o1);
        for (int k = 0; k < tc; ++k) {
          yrows[k][d] += o0[k];
          yrows[k][d + 1] += o1[k];
        }
      }
      if (d < d1) {
        dot_vtq_q14_panel_1row<PanelPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                            q_ptrs, s_ptrs, tc, ctx_.inter_blks, o0);
        for (int k = 0; k < tc; ++k) yrows[k][d] += o0[k];
      }
    }
  }

  void run_p2_vtq_generic_q14_panel(DType dtype, const uint8_t* w2_base, int d0, int d1, int d_off, size_t rb2,
                                    const CpuColdExpertJob& job, int base_off) {
    switch (dtype) {
      case DType::VTQ_T2:  run_p2_vtq_q14_panel_tile<Vtq2PanelPolicy<Vtq2CanonPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      case DType::VTQ_T25: run_p2_vtq_q14_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T2P5>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      case DType::VTQ_T35: run_p2_vtq_q14_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T3P5>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      case DType::VTQ_T4:  run_p2_vtq_q14_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T4>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      case DType::VTQ_T5:  run_p2_vtq_q14_panel_tile<VtqGenericPanelPolicy<vx::quant::vtq::kVTQ_T5>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
      default:             run_p2_vtq_q14_panel_tile<Vtq3PanelPolicy<Vtq3CanonPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off); return;
    }
  }

  template <typename Policy, int NT>
  void run_p2_vtq3_q8_2rows_nt(const uint8_t* w2_base, int d0, int d1, int d_off, size_t rb2,
                               const CpuColdExpertJob& job, int base_off) {
    const Q8Data32* q_ptrs[NT];
    const float* s_ptrs[NT];
    float* yrows[NT];
    for (int t = 0; t < NT; ++t) {
      const size_t moff = static_cast<size_t>(base_off + t) * static_cast<size_t>(ctx_.inter_blks);
      q_ptrs[t] = ctx_.mid_q8 + moff;
      s_ptrs[t] = ctx_.mid_sc + moff;
      yrows[t] = ctx_.y_out + static_cast<size_t>(job.toks[t]) * static_cast<size_t>(ctx_.dim);
    }
    const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
    const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
    float o0[NT], o1[NT];
    int d = d0;
    for (; d + 1 < d1; d += 2) {
      if (zmm) {
        dot_vtq3_w2_q8_2rows_nt_zmm<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                                w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                                q_ptrs, s_ptrs, ctx_.inter_blks, o0, o1);
      } else if (vnni) {
        dot_vtq3_w2_q8_2rows_nt_vnni<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                                 w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                                 q_ptrs, s_ptrs, ctx_.inter_blks, o0, o1);
      } else {
        dot_vtq3_w2_q8_2rows_nt<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                            w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                            q_ptrs, s_ptrs, ctx_.inter_blks, o0, o1);
      }
      for (int t = 0; t < NT; ++t) {
        yrows[t][d] += o0[t];
        yrows[t][d + 1] += o1[t];
      }
    }
    if (d < d1) {
      dot_vtq3_w2_q8_nt<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                    q_ptrs, s_ptrs, ctx_.inter_blks, o0);
      for (int t = 0; t < NT; ++t) yrows[t][d] += o0[t];
    }
  }

  template <typename Policy, int NT>
  void run_p2_vtq3_q14_2rows_nt(const uint8_t* w2_base, int d0, int d1, int d_off, size_t rb2,
                                const CpuColdExpertJob& job, int base_off) {
    const Q14Split32* q_ptrs[NT];
    const float* s_ptrs[NT];
    float* yrows[NT];
    for (int t = 0; t < NT; ++t) {
      const size_t moff = static_cast<size_t>(base_off + t) * static_cast<size_t>(ctx_.inter_blks);
      q_ptrs[t] = ctx_.mid_q14 + moff;
      s_ptrs[t] = ctx_.mid_sc + moff;
      yrows[t] = ctx_.y_out + static_cast<size_t>(job.toks[t]) * static_cast<size_t>(ctx_.dim);
    }
    const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
    const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
    float o0[NT], o1[NT];
    int d = d0;
    for (; d + 1 < d1; d += 2) {
      if (zmm) {
        dot_vtq3_w2_q14_2rows_nt_zmm<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                                 w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                                 q_ptrs, s_ptrs, ctx_.inter_blks, o0, o1);
      } else if (vnni) {
        dot_vtq3_w2_q14_2rows_nt_vnni<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                                  w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                                  q_ptrs, s_ptrs, ctx_.inter_blks, o0, o1);
      } else {
        dot_vtq3_w2_q14_2rows_nt<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                             w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                             q_ptrs, s_ptrs, ctx_.inter_blks, o0, o1);
      }
      for (int t = 0; t < NT; ++t) {
        yrows[t][d] += o0[t];
        yrows[t][d + 1] += o1[t];
      }
    }
    if (d < d1) {
      dot_vtq3_w2_q14_nt<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                     q_ptrs, s_ptrs, ctx_.inter_blks, o0);
      for (int t = 0; t < NT; ++t) yrows[t][d] += o0[t];
    }
  }

  template <typename Policy, int NT>
  void run_p2_vtq2_q8_2rows_nt(const uint8_t* w2_base, int d0, int d1, int d_off, size_t rb2,
                               const CpuColdExpertJob& job, int base_off) {
    const Q8Data32* q_ptrs[NT];
    const float* s_ptrs[NT];
    float* yrows[NT];
    for (int t = 0; t < NT; ++t) {
      const size_t moff = static_cast<size_t>(base_off + t) * static_cast<size_t>(ctx_.inter_blks);
      q_ptrs[t] = ctx_.mid_q8 + moff;
      s_ptrs[t] = ctx_.mid_sc + moff;
      yrows[t] = ctx_.y_out + static_cast<size_t>(job.toks[t]) * static_cast<size_t>(ctx_.dim);
    }
    float o0[NT], o1[NT];
    int d = d0;
    for (; d + 1 < d1; d += 2) {
      dot_vtq2_w2_q8_2rows_nt<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                          w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                          q_ptrs, s_ptrs, ctx_.inter_blks, o0, o1);
      for (int t = 0; t < NT; ++t) {
        yrows[t][d] += o0[t];
        yrows[t][d + 1] += o1[t];
      }
    }
    if (d < d1) {
      dot_vtq2_w2_q8_nt<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                    q_ptrs, s_ptrs, ctx_.inter_blks, o0);
      for (int t = 0; t < NT; ++t) yrows[t][d] += o0[t];
    }
  }

  template <typename Policy, int NT>
  void run_p2_vtq2_q14_2rows_nt(const uint8_t* w2_base, int d0, int d1, int d_off, size_t rb2,
                                const CpuColdExpertJob& job, int base_off) {
    const Q14Split32* q_ptrs[NT];
    const float* s_ptrs[NT];
    float* yrows[NT];
    for (int t = 0; t < NT; ++t) {
      const size_t moff = static_cast<size_t>(base_off + t) * static_cast<size_t>(ctx_.inter_blks);
      q_ptrs[t] = ctx_.mid_q14 + moff;
      s_ptrs[t] = ctx_.mid_sc + moff;
      yrows[t] = ctx_.y_out + static_cast<size_t>(job.toks[t]) * static_cast<size_t>(ctx_.dim);
    }
    float o0[NT], o1[NT];
    int d = d0;
    for (; d + 1 < d1; d += 2) {
      dot_vtq2_w2_q14_2rows_nt<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                           w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                           q_ptrs, s_ptrs, ctx_.inter_blks, o0, o1);
      for (int t = 0; t < NT; ++t) {
        yrows[t][d] += o0[t];
        yrows[t][d + 1] += o1[t];
      }
    }
    if (d < d1) {
      dot_vtq2_w2_q14_nt<Policy, NT>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                     q_ptrs, s_ptrs, ctx_.inter_blks, o0);
      for (int t = 0; t < NT; ++t) yrows[t][d] += o0[t];
    }
  }
#endif

  void execute_phase1_task(int shard_s, int local_tid) {
    const int rt_cnt = ctx_.rt_end[shard_s] - ctx_.rt_begin[shard_s];
    const int j = local_tid / rt_cnt;
    const int local_rt = local_tid % rt_cnt;
    const int rt = ctx_.rt_begin[shard_s] + local_rt;
    const int r0 = rt * ctx_.row_tile;
    const int r1 = std::min(r0 + ctx_.row_tile, ctx_.inter_dim);

    const auto& job = ctx_.jobs[j];
    const int nt = job.n_tok;
    if (nt <= 0) return;

    const DType job_dt = ctx_.mixed_vtq ? job.dtype : ctx_.dtype;
    size_t canon_w1_rb = ctx_.w1_row_bytes;
    size_t sz_w1_j = ctx_.sz_w1;
    if (ctx_.mixed_vtq) {
      const size_t vbb = vtq_block_bytes_for(job_dt);
      canon_w1_rb = static_cast<size_t>(ctx_.dim / 128) * vbb;
      sz_w1_j = static_cast<size_t>(ctx_.inter_dim) * canon_w1_rb;
    }
    const bool use_str = ctx_.stripe_ok && (job.striped != nullptr && job.striped->n_shards == ctx_.n_shards);
#if VXDS_HAVE_AVX2
    const bool use_vtq3_fast = use_str && job.striped->vtq3_fast && (job_dt == DType::VTQ_T3);
    const bool use_vtq3_canon = !use_vtq3_fast && (job_dt == DType::VTQ_T3);
    const bool use_vtq2_fast = use_str && job.striped->vtq2_fast && (job_dt == DType::VTQ_T2);
    const bool use_vtq2_canon = !use_vtq2_fast && (job_dt == DType::VTQ_T2);
#else
    const bool use_vtq3_fast = false;
    const bool use_vtq2_fast = false;
#endif
    const uint8_t* w1_base = use_str ? job.striped->w1[shard_s] : job.slab;
    const uint8_t* w3_base = use_str ? job.striped->w3[shard_s] : (job.slab + sz_w1_j);
    const int r_base = use_str ? (ctx_.rt_begin[shard_s] * ctx_.row_tile) : 0;
    const size_t row_bytes = use_vtq3_fast ? vtq3_fast_row_bytes(ctx_.dim)
                                           : (use_vtq2_fast ? vtq2_fast_row_bytes(ctx_.dim) : canon_w1_rb);

    constexpr int kStackNt = 64;
    const Q8Data32* q_ptrs_stack[kStackNt];
    const float* s_ptrs_stack[kStackNt];
    float g_stack[kStackNt], u_stack[kStackNt];
    const Q8Data32** q_ptrs = q_ptrs_stack;
    const float** s_ptrs = s_ptrs_stack;
    float* gv = g_stack;
    float* uv = u_stack;
    if (nt > kStackNt) {
      thread_local TaskScratch tls;
      const size_t need = static_cast<size_t>(nt);
      if (tls.q8_ptrs.size() < need) {
        tls.q8_ptrs.resize(need);
        tls.s_ptrs.resize(need);
        tls.gv.resize(need);
        tls.uv.resize(need);
      }
      q_ptrs = tls.q8_ptrs.data();
      s_ptrs = tls.s_ptrs.data();
      gv = tls.gv.data();
      uv = tls.uv.data();
    }
    for (int t = 0; t < nt; ++t) {
      const size_t toff = static_cast<size_t>(job.toks[t]) * static_cast<size_t>(ctx_.dim_blks);
      q_ptrs[t] = ctx_.x_q8 + toff;
      s_ptrs[t] = ctx_.x_sc + toff;
    }

    const int base_off = ctx_.job_tok_off[j];
    const float lim = ctx_.swiglu_limit;
    auto swiglu_store = [&](int t_idx, int r_idx, float g, float u) {
      if (lim > 0.0f) {
        if (u > lim) u = lim;
        else if (u < -lim) u = -lim;
        if (g > lim) g = lim;
      }
      const float silu = g / (1.0f + std::exp(-g));
      ctx_.mid_buf[static_cast<size_t>(base_off + t_idx) * static_cast<size_t>(ctx_.inter_dim) + static_cast<size_t>(r_idx)] =
          silu * u * job.wts[t_idx];
    };
#if VXDS_HAVE_AVX2
    if (use_vtq3_fast) {
      run_p1_vtq3_tile<Vtq3FastPolicy>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt,
                                       q_ptrs, s_ptrs, gv, uv, swiglu_store);
    } else if (use_vtq3_canon) {
      run_p1_vtq3_tile<Vtq3CanonPolicy>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt,
                                        q_ptrs, s_ptrs, gv, uv, swiglu_store);
    } else if (use_vtq2_fast) {
      run_p1_vtq2_tile<Vtq2FastPolicy>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt,
                                       q_ptrs, s_ptrs, gv, uv, swiglu_store);
    } else if (use_vtq2_canon) {
      run_p1_vtq2_tile<Vtq2CanonPolicy>(w1_base, w3_base, r0, r1, r_base, row_bytes, nt,
                                        q_ptrs, s_ptrs, gv, uv, swiglu_store);
    } else if (ctx_.is_vtq && nt >= 2) {
      run_p1_vtq_generic_panel(job_dt, w1_base, w3_base, r0, r1, r_base, row_bytes, nt,
                               q_ptrs, s_ptrs, swiglu_store);
    } else if (nt == 1 && (job_dt == DType::MXFP4_BLK32 || ctx_.is_vtq)) {
      const Q8Data32* qp0 = q_ptrs[0];
      const float* sp0 = s_ptrs[0];
      int r = r0;
      for (; r + 1 < r1; r += 2) {
        const size_t roff0 = static_cast<size_t>(r - r_base) * row_bytes;
        const size_t roff1 = static_cast<size_t>(r + 1 - r_base) * row_bytes;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        dot_any_w1w3_2rows_nt1(job_dt, w1_base + roff0, w1_base + roff1, w3_base + roff0, w3_base + roff1,
                               qp0, sp0, ctx_.dim_blks, g0, u0, g1, u1);
        swiglu_store(0, r, g0, u0);
        swiglu_store(0, r + 1, g1, u1);
      }
      if (r < r1) {
        const size_t roff = static_cast<size_t>(r - r_base) * row_bytes;
        eval_w1w3_row(w1_base + roff, w3_base + roff, job_dt, q_ptrs, s_ptrs, 1, ctx_.dim_blks, gv, uv);
        swiglu_store(0, r, gv[0], uv[0]);
      }
    } else
#endif
    for (int r = r0; r < r1; ++r) {
      const size_t roff = static_cast<size_t>(r - r_base) * row_bytes;
      eval_w1w3_row(w1_base + roff, w3_base + roff, job_dt, q_ptrs, s_ptrs, nt, ctx_.dim_blks, gv, uv);
      for (int t = 0; t < nt; ++t) {
        swiglu_store(t, r, gv[t], uv[t]);
      }
    }

    if (!ctx_.is_vtq) {
      for (int t = 0; t < nt; ++t) {
        const float* msrc = ctx_.mid_buf + static_cast<size_t>(base_off + t) * static_cast<size_t>(ctx_.inter_dim) + r0;
        const size_t qidx = static_cast<size_t>(base_off + t) * static_cast<size_t>(ctx_.inter_blks) + rt;
        if (ctx_.use_w2_q8) {
          quantize_f32_to_q8_blocks(msrc, 1, ctx_.dtype, ctx_.mid_q8 + qidx, ctx_.mid_sc + qidx);
        } else {
          quantize_f32_to_q14_block(msrc, ctx_.dtype, ctx_.mid_q14 + qidx, ctx_.mid_sc + qidx);
        }
      }
    }
  }

  void execute_phase2_task(int shard_s, int local_tid) {
    const int dt = ctx_.dt_begin[shard_s] + local_tid;
    const int d0 = dt * ctx_.dim_tile;
    const int d1 = std::min(d0 + ctx_.dim_tile, ctx_.dim);
    const size_t span = static_cast<size_t>(d1 - d0);
    const int d_base_str = ctx_.dt_begin[shard_s] * ctx_.dim_tile;

    if (!ctx_.accumulate) {
      for (int m = 0; m < ctx_.M; ++m) {
        std::memset(ctx_.y_out + static_cast<size_t>(m) * static_cast<size_t>(ctx_.dim) + static_cast<size_t>(d0),
                    0, span * sizeof(float));
      }
    }

    constexpr int kStackNt = 64;
    const size_t row_bytes = ctx_.w2_row_bytes;
    const Q8Data32* q8_stack[kStackNt];
    const Q14Split32* q14_stack[kStackNt];
    const float* s_ptrs_stack[kStackNt];
    float out_stack[kStackNt];

    for (int j = 0; j < ctx_.n_jobs; ++j) {
      const auto& job = ctx_.jobs[j];
      const int nt = job.n_tok;
      if (nt <= 0) continue;

      const DType job_dt = ctx_.mixed_vtq ? job.dtype : ctx_.dtype;
      size_t canon_w2_rb = row_bytes;
      size_t sz_w1_j = ctx_.sz_w1;
      if (ctx_.mixed_vtq) {
        const size_t vbb = vtq_block_bytes_for(job_dt);
        const size_t canon_w1_rb = static_cast<size_t>(ctx_.dim / 128) * vbb;
        canon_w2_rb = static_cast<size_t>(ctx_.inter_dim / 128) * vbb;
        sz_w1_j = static_cast<size_t>(ctx_.inter_dim) * canon_w1_rb;
      }
      const bool use_str = ctx_.stripe_ok && (job.striped != nullptr && job.striped->n_shards == ctx_.n_shards);
#if VXDS_HAVE_AVX2
      const bool use_vtq3_fast = use_str && job.striped->vtq3_fast && (job_dt == DType::VTQ_T3);
      const bool use_vtq3_canon = !use_vtq3_fast && (job_dt == DType::VTQ_T3);
      const bool use_vtq2_fast = use_str && job.striped->vtq2_fast && (job_dt == DType::VTQ_T2);
      const bool use_vtq2_canon = !use_vtq2_fast && (job_dt == DType::VTQ_T2);
#else
      const bool use_vtq3_fast = false;
      const bool use_vtq2_fast = false;
#endif
      const uint8_t* w2_base = use_str ? job.striped->w2[shard_s] : (job.slab + 2 * sz_w1_j);
      const int d_off = use_str ? d_base_str : 0;
      const int base_off = ctx_.job_tok_off[j];
      const size_t rb2 = use_vtq3_fast ? vtq3_fast_row_bytes(ctx_.inter_dim)
                                       : (use_vtq2_fast ? vtq2_fast_row_bytes(ctx_.inter_dim) : canon_w2_rb);

      if (ctx_.use_w2_q8) {
#if VXDS_HAVE_AVX2
        if (nt == 1) {
          const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
          const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
          const size_t moff = static_cast<size_t>(base_off) * static_cast<size_t>(ctx_.inter_blks);
          const Q8Data32* qp0 = ctx_.mid_q8 + moff;
          const float* sp0 = ctx_.mid_sc + moff;
          float* yrow = ctx_.y_out + static_cast<size_t>(job.toks[0]) * static_cast<size_t>(ctx_.dim);
          int d = d0;
          for (; d + 1 < d1; d += 2) {
            float v0 = 0.0f, v1 = 0.0f;
            if (use_vtq3_fast) {
              if (zmm)       dot_vtq3_w2_q8_2rows_nt1_zmm<Vtq3FastPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
              else if (vnni) dot_vtq3_w2_q8_2rows_nt1_vnni<Vtq3FastPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
              else           dot_vtq3_w2_q8_2rows_nt1<Vtq3FastPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
            } else if (use_vtq3_canon) {
              if (zmm)       dot_vtq3_w2_q8_2rows_nt1_zmm<Vtq3CanonPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
              else if (vnni) dot_vtq3_w2_q8_2rows_nt1_vnni<Vtq3CanonPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
              else           dot_vtq3_w2_q8_2rows_nt1<Vtq3CanonPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
            } else if (use_vtq2_fast) {
              dot_vtq2_w2_q8_2rows_nt1<Vtq2FastPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                                       w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                                       qp0, sp0, ctx_.inter_blks, v0, v1);
            } else if (use_vtq2_canon) {
              dot_vtq2_w2_q8_2rows_nt1<Vtq2CanonPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                                        w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                                        qp0, sp0, ctx_.inter_blks, v0, v1);
            } else {
              dot_any_w2_q8_2rows_nt1(job_dt,
                                      w2_base + static_cast<size_t>(d - d_off) * rb2,
                                      w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                      qp0, sp0, ctx_.inter_blks, v0, v1);
            }
            yrow[d] += v0;
            yrow[d + 1] += v1;
          }
          if (d < d1) {
            float v0 = 0.0f;
            const Q8Data32* q1[1] = {qp0};
            const float* s1[1] = {sp0};
            if (use_vtq3_fast) {
              dot_vtq3_w2_q8_nt<Vtq3FastPolicy, 1>(w2_base + static_cast<size_t>(d - d_off) * rb2, q1, s1, ctx_.inter_blks, &v0);
            } else if (use_vtq3_canon) {
              dot_vtq3_w2_q8_nt<Vtq3CanonPolicy, 1>(w2_base + static_cast<size_t>(d - d_off) * rb2, q1, s1, ctx_.inter_blks, &v0);
            } else if (use_vtq2_fast) {
              dot_vtq2_w2_q8_nt<Vtq2FastPolicy, 1>(w2_base + static_cast<size_t>(d - d_off) * rb2, q1, s1, ctx_.inter_blks, &v0);
            } else if (use_vtq2_canon) {
              dot_vtq2_w2_q8_nt<Vtq2CanonPolicy, 1>(w2_base + static_cast<size_t>(d - d_off) * rb2, q1, s1, ctx_.inter_blks, &v0);
            } else {
              eval_w2_row_q8(w2_base + static_cast<size_t>(d - d_off) * rb2, job_dt, q1, s1, 1, ctx_.inter_blks, &v0);
            }
            yrow[d] += v0;
          }
          continue;
        }
        if (use_vtq3_fast) {
          if (nt == 2) run_p2_vtq3_q8_2rows_nt<Vtq3FastPolicy, 2>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else if (nt == 3) run_p2_vtq3_q8_2rows_nt<Vtq3FastPolicy, 3>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else if (nt == 4) run_p2_vtq3_q8_2rows_nt<Vtq3FastPolicy, 4>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else run_p2_vtq_q8_panel_tile<Vtq3PanelPolicy<Vtq3FastPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off);
          continue;
        }
        if (use_vtq3_canon) {
          if (nt == 2) run_p2_vtq3_q8_2rows_nt<Vtq3CanonPolicy, 2>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else if (nt == 3) run_p2_vtq3_q8_2rows_nt<Vtq3CanonPolicy, 3>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else if (nt == 4) run_p2_vtq3_q8_2rows_nt<Vtq3CanonPolicy, 4>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else run_p2_vtq_q8_panel_tile<Vtq3PanelPolicy<Vtq3CanonPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off);
          continue;
        }
        if (use_vtq2_fast) {
          if (nt == 2) run_p2_vtq2_q8_2rows_nt<Vtq2FastPolicy, 2>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else if (nt == 3) run_p2_vtq2_q8_2rows_nt<Vtq2FastPolicy, 3>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else if (nt == 4) run_p2_vtq2_q8_2rows_nt<Vtq2FastPolicy, 4>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else run_p2_vtq_q8_panel_tile<Vtq2PanelPolicy<Vtq2FastPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off);
          continue;
        }
        if (use_vtq2_canon) {
          if (nt == 2) run_p2_vtq2_q8_2rows_nt<Vtq2CanonPolicy, 2>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else if (nt == 3) run_p2_vtq2_q8_2rows_nt<Vtq2CanonPolicy, 3>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else if (nt == 4) run_p2_vtq2_q8_2rows_nt<Vtq2CanonPolicy, 4>(w2_base, d0, d1, d_off, rb2, job, base_off);
          else run_p2_vtq_q8_panel_tile<Vtq2PanelPolicy<Vtq2CanonPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off);
          continue;
        }
        if (ctx_.is_vtq && nt >= 2) {
          run_p2_vtq_generic_q8_panel(job_dt, w2_base, d0, d1, d_off, rb2, job, base_off);
          continue;
        }
        if (nt == 2 && job_dt == DType::MXFP4_BLK32) {
          const size_t moff0 = static_cast<size_t>(base_off + 0) * static_cast<size_t>(ctx_.inter_blks);
          const size_t moff1 = static_cast<size_t>(base_off + 1) * static_cast<size_t>(ctx_.inter_blks);
          const Q8Data32* qp0 = ctx_.mid_q8 + moff0;
          const Q8Data32* qp1 = ctx_.mid_q8 + moff1;
          const float* sp0 = ctx_.mid_sc + moff0;
          const float* sp1 = ctx_.mid_sc + moff1;
          float* yrow0 = ctx_.y_out + static_cast<size_t>(job.toks[0]) * static_cast<size_t>(ctx_.dim);
          float* yrow1 = ctx_.y_out + static_cast<size_t>(job.toks[1]) * static_cast<size_t>(ctx_.dim);
          int d = d0;
          for (; d + 1 < d1; d += 2) {
            float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
            dot_mxfp4_w2_q8_2rows_nt2(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                      w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                      qp0, qp1, sp0, sp1, ctx_.inter_blks, o00, o01, o10, o11);
            yrow0[d] += o00;
            yrow1[d] += o01;
            yrow0[d + 1] += o10;
            yrow1[d + 1] += o11;
          }
          if (d < d1) {
            const Q8Data32* q2[2] = {qp0, qp1};
            const float* s2[2] = {sp0, sp1};
            float ov2[2] = {};
            eval_w2_row_q8(w2_base + static_cast<size_t>(d - d_off) * rb2, job_dt, q2, s2, 2, ctx_.inter_blks, ov2);
            yrow0[d] += ov2[0];
            yrow1[d] += ov2[1];
          }
          continue;
        }
#endif
        const Q8Data32** q8_ptrs = q8_stack;
        const float** s_ptrs = s_ptrs_stack;
        float* ov = out_stack;
        if (nt > kStackNt) {
          thread_local TaskScratch tls;
          const size_t need = static_cast<size_t>(nt);
          if (tls.q8_ptrs.size() < need) tls.q8_ptrs.resize(need);
          if (tls.s_ptrs.size() < need) tls.s_ptrs.resize(need);
          if (tls.out.size() < need) tls.out.resize(need);
          q8_ptrs = tls.q8_ptrs.data();
          s_ptrs = tls.s_ptrs.data();
          ov = tls.out.data();
        }
        for (int t = 0; t < nt; ++t) {
          const size_t moff = static_cast<size_t>(base_off + t) * static_cast<size_t>(ctx_.inter_blks);
          q8_ptrs[t] = ctx_.mid_q8 + moff;
          s_ptrs[t] = ctx_.mid_sc + moff;
        }
        for (int d = d0; d < d1; ++d) {
          eval_w2_row_q8(w2_base + static_cast<size_t>(d - d_off) * rb2, job_dt, q8_ptrs, s_ptrs, nt, ctx_.inter_blks, ov);
          for (int t = 0; t < nt; ++t) {
            ctx_.y_out[static_cast<size_t>(job.toks[t]) * static_cast<size_t>(ctx_.dim) + static_cast<size_t>(d)] += ov[t];
          }
        }
        continue;
      }

#if VXDS_HAVE_AVX2
      if (nt == 1) {
        const bool zmm = cpu_supports_avx512_zmm_fast_ds41();
        const bool vnni = !zmm && cpu_supports_avx512_vnni_ds41();
        const size_t moff = static_cast<size_t>(base_off) * static_cast<size_t>(ctx_.inter_blks);
        const Q14Split32* qp0 = ctx_.mid_q14 + moff;
        const float* sp0 = ctx_.mid_sc + moff;
        float* yrow = ctx_.y_out + static_cast<size_t>(job.toks[0]) * static_cast<size_t>(ctx_.dim);
        int d = d0;
        for (; d + 1 < d1; d += 2) {
          float v0 = 0.0f, v1 = 0.0f;
          if (use_vtq3_fast) {
            if (zmm)       dot_vtq3_w2_q14_2rows_nt1_zmm<Vtq3FastPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
            else if (vnni) dot_vtq3_w2_q14_2rows_nt1_vnni<Vtq3FastPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
            else           dot_vtq3_w2_q14_2rows_nt1<Vtq3FastPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
          } else if (use_vtq3_canon) {
            if (zmm)       dot_vtq3_w2_q14_2rows_nt1_zmm<Vtq3CanonPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
            else if (vnni) dot_vtq3_w2_q14_2rows_nt1_vnni<Vtq3CanonPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
            else           dot_vtq3_w2_q14_2rows_nt1<Vtq3CanonPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2, w2_base + static_cast<size_t>(d + 1 - d_off) * rb2, qp0, sp0, ctx_.inter_blks, v0, v1);
          } else if (use_vtq2_fast) {
            dot_vtq2_w2_q14_2rows_nt1<Vtq2FastPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                                      w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                                      qp0, sp0, ctx_.inter_blks, v0, v1);
          } else if (use_vtq2_canon) {
            dot_vtq2_w2_q14_2rows_nt1<Vtq2CanonPolicy>(w2_base + static_cast<size_t>(d - d_off) * rb2,
                                                       w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                                       qp0, sp0, ctx_.inter_blks, v0, v1);
          } else {
            dot_any_w2_q14_2rows_nt1(job_dt,
                                     w2_base + static_cast<size_t>(d - d_off) * rb2,
                                     w2_base + static_cast<size_t>(d + 1 - d_off) * rb2,
                                     qp0, sp0, ctx_.inter_blks, v0, v1);
          }
          yrow[d] += v0;
          yrow[d + 1] += v1;
        }
        if (d < d1) {
          float v0 = 0.0f;
          const Q14Split32* q1[1] = {qp0};
          const float* s1[1] = {sp0};
          if (use_vtq3_fast) {
            dot_vtq3_w2_q14_nt<Vtq3FastPolicy, 1>(w2_base + static_cast<size_t>(d - d_off) * rb2, q1, s1, ctx_.inter_blks, &v0);
          } else if (use_vtq3_canon) {
            dot_vtq3_w2_q14_nt<Vtq3CanonPolicy, 1>(w2_base + static_cast<size_t>(d - d_off) * rb2, q1, s1, ctx_.inter_blks, &v0);
          } else if (use_vtq2_fast) {
            dot_vtq2_w2_q14_nt<Vtq2FastPolicy, 1>(w2_base + static_cast<size_t>(d - d_off) * rb2, q1, s1, ctx_.inter_blks, &v0);
          } else if (use_vtq2_canon) {
            dot_vtq2_w2_q14_nt<Vtq2CanonPolicy, 1>(w2_base + static_cast<size_t>(d - d_off) * rb2, q1, s1, ctx_.inter_blks, &v0);
          } else {
            eval_w2_row(w2_base + static_cast<size_t>(d - d_off) * rb2, job_dt, q1, s1, 1, ctx_.inter_blks, &v0);
          }
          yrow[d] += v0;
        }
        continue;
      }
      if (use_vtq3_fast) {
        if (nt == 2) run_p2_vtq3_q14_2rows_nt<Vtq3FastPolicy, 2>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else if (nt == 3) run_p2_vtq3_q14_2rows_nt<Vtq3FastPolicy, 3>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else if (nt == 4) run_p2_vtq3_q14_2rows_nt<Vtq3FastPolicy, 4>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else run_p2_vtq_q14_panel_tile<Vtq3PanelPolicy<Vtq3FastPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off);
        continue;
      }
      if (use_vtq3_canon) {
        if (nt == 2) run_p2_vtq3_q14_2rows_nt<Vtq3CanonPolicy, 2>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else if (nt == 3) run_p2_vtq3_q14_2rows_nt<Vtq3CanonPolicy, 3>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else if (nt == 4) run_p2_vtq3_q14_2rows_nt<Vtq3CanonPolicy, 4>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else run_p2_vtq_q14_panel_tile<Vtq3PanelPolicy<Vtq3CanonPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off);
        continue;
      }
      if (use_vtq2_fast) {
        if (nt == 2) run_p2_vtq2_q14_2rows_nt<Vtq2FastPolicy, 2>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else if (nt == 3) run_p2_vtq2_q14_2rows_nt<Vtq2FastPolicy, 3>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else if (nt == 4) run_p2_vtq2_q14_2rows_nt<Vtq2FastPolicy, 4>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else run_p2_vtq_q14_panel_tile<Vtq2PanelPolicy<Vtq2FastPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off);
        continue;
      }
      if (use_vtq2_canon) {
        if (nt == 2) run_p2_vtq2_q14_2rows_nt<Vtq2CanonPolicy, 2>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else if (nt == 3) run_p2_vtq2_q14_2rows_nt<Vtq2CanonPolicy, 3>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else if (nt == 4) run_p2_vtq2_q14_2rows_nt<Vtq2CanonPolicy, 4>(w2_base, d0, d1, d_off, rb2, job, base_off);
        else run_p2_vtq_q14_panel_tile<Vtq2PanelPolicy<Vtq2CanonPolicy>>(w2_base, d0, d1, d_off, rb2, job, base_off);
        continue;
      }
      if (ctx_.is_vtq && nt >= 2) {
        run_p2_vtq_generic_q14_panel(job_dt, w2_base, d0, d1, d_off, rb2, job, base_off);
        continue;
      }
#endif
      const Q14Split32** q_ptrs = q14_stack;
      const float** s_ptrs = s_ptrs_stack;
      float* ov = out_stack;
      if (nt > kStackNt) {
        thread_local TaskScratch tls;
        const size_t need = static_cast<size_t>(nt);
        if (tls.q14_ptrs.size() < need) tls.q14_ptrs.resize(need);
        if (tls.s_ptrs.size() < need) tls.s_ptrs.resize(need);
        if (tls.out.size() < need) tls.out.resize(need);
        q_ptrs = tls.q14_ptrs.data();
        s_ptrs = tls.s_ptrs.data();
        ov = tls.out.data();
      }
      for (int t = 0; t < nt; ++t) {
        const size_t moff = static_cast<size_t>(base_off + t) * static_cast<size_t>(ctx_.inter_blks);
        q_ptrs[t] = ctx_.mid_q14 + moff;
        s_ptrs[t] = ctx_.mid_sc + moff;
      }
      for (int d = d0; d < d1; ++d) {
        eval_w2_row(w2_base + static_cast<size_t>(d - d_off) * rb2, job_dt, q_ptrs, s_ptrs, nt, ctx_.inter_blks, ov);
        for (int t = 0; t < nt; ++t) {
          ctx_.y_out[static_cast<size_t>(job.toks[t]) * static_cast<size_t>(ctx_.dim) + static_cast<size_t>(d)] += ov[t];
        }
      }
    }
  }

  void run_phase_work(int shard_s, int phase, int total_tasks) {
#if VXDS_HAVE_AVX2
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
    const int chunk = ((phase == 1 || phase == 0 || phase == 3) && total_tasks >= shards_[shard_s].n_threads * 8) ? 2 : 1;
    auto& cursor = shards_[shard_s].next_task;
    auto& done_tasks = shards_[shard_s].tasks_done;
    while (true) {
      const int base = cursor.fetch_add(chunk, std::memory_order_relaxed);
      if (base >= total_tasks) break;
      const int end = std::min(base + chunk, total_tasks);
      for (int tid = base; tid < end; ++tid) {
        if (phase == 0) execute_phase0_task(shard_s, tid);
        else if (phase == 1) execute_phase1_task(shard_s, tid);
        else if (phase == 2) execute_phase2_task(shard_s, tid);
        else execute_phase3_task(shard_s, tid);
      }
      done_tasks.fetch_add(end - base, std::memory_order_release);
    }
  }

  int phase_tasks_for_shard(int phase, int s) const {
    if (phase == 0) return ctx_.p0_tasks[s];
    if (phase == 1) return ctx_.p1_tasks[s];
    if (phase == 2) return ctx_.p2_tasks[s];
    return ctx_.p3_tasks[s];
  }

  void dispatch_phase(int phase) {
    if (n_threads_ <= 1 || workers_.empty()) {
      const int tot = phase_tasks_for_shard(phase, 0);
      for (int tid = 0; tid < tot; ++tid) {
        if (phase == 0) execute_phase0_task(0, tid);
        else if (phase == 1) execute_phase1_task(0, tid);
        else if (phase == 2) execute_phase2_task(0, tid);
        else execute_phase3_task(0, tid);
      }
      return;
    }

    active_phase_ = phase;
    uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
    uint32_t g32 = static_cast<uint32_t>(next_gen);
    if (g32 == 0u) {
      ++next_gen;
      g32 = 1u;
    }
    const uint64_t open_state = static_cast<uint64_t>(g32) << 32;
    bool any_work = false;
    for (int s = 0; s < n_shards_; ++s) {
      const int tot = phase_tasks_for_shard(phase, s);
      shards_[s].total_tasks = tot;
      if (tot > 0) {
        any_work = true;
        shards_[s].next_task.store(0, std::memory_order_relaxed);
        shards_[s].tasks_done.store(0, std::memory_order_relaxed);
        shards_[s].state.store(open_state, std::memory_order_release);
      } else if (shards_[s].state.load(std::memory_order_relaxed) != 0ULL) {
        shards_[s].state.store(0ULL, std::memory_order_release);
      }
    }
    if (!any_work) return;

    gen_.store(next_gen, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }

    if (caller_helps_shard0_ && shards_[0].total_tasks > 0) {
      run_phase_work(0, phase, shards_[0].total_tasks);
    }

    for (int s = 0; s < n_shards_; ++s) {
      const int tot = shards_[s].total_tasks;
      if (tot <= 0) continue;
      while (shards_[s].tasks_done.load(std::memory_order_acquire) < tot) {
#if VXDS_HAVE_AVX2
        _mm_pause();
#else
        std::this_thread::yield();
#endif
      }
      uint64_t st = shards_[s].state.load(std::memory_order_acquire);
      while ((st >> 32) != 0ULL) {
        if (shards_[s].state.compare_exchange_weak(st, st & 0xFFFFFFFFULL,
                                                   std::memory_order_acq_rel, std::memory_order_acquire)) {
          break;
        }
      }
    }
    for (int s = 0; s < n_shards_; ++s) {
      if (shards_[s].total_tasks <= 0) continue;
      while ((shards_[s].state.load(std::memory_order_acquire) & 0xFFFFFFFFULL) != 0ULL) {
#if VXDS_HAVE_AVX2
        _mm_pause();
#else
        std::this_thread::yield();
#endif
      }
    }
  }

  void worker_loop(int shard_s, const std::vector<int>& allowed_cpus) {
#ifdef __linux__
    if (!allowed_cpus.empty()) {
      cpu_set_t cs;
      CPU_ZERO(&cs);
      for (int c : allowed_cpus) {
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &cs);
      }
      (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
#else
    (void)allowed_cpus;
#endif
#if VXDS_HAVE_AVX2
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
    static const int64_t kSpinNs = []() -> int64_t {
      if (const char* env = std::getenv("VXDS_CPU_SPIN_MS")) {
        int ms = std::atoi(env);
        return (ms > 0) ? static_cast<int64_t>(ms) * 1000000LL : 0LL;
      }
#ifdef __linux__
      if (linux_cgroup_cpu_quota_cores_ds41() > 0) {
        return 2LL * 1000000LL;
      }
#endif
      return 25LL * 1000000LL;
    }();
    uint64_t my_gen = 0;
    uint32_t last_entered_g32 = 0;
    while (true) {
      bool got_work = false;
      if (kSpinNs > 0) {
        for (int spin = 0; spin < 4096; ++spin) {
          if (gen_.load(std::memory_order_acquire) != my_gen || stop_.load(std::memory_order_acquire)) {
            got_work = true;
            break;
          }
#if VXDS_HAVE_AVX2
          _mm_pause();
#else
          std::this_thread::yield();
#endif
        }
        if (!got_work) {
          const auto t_spin0 = std::chrono::steady_clock::now();
          while (true) {
            for (int spin = 0; spin < 4096; ++spin) {
              if (gen_.load(std::memory_order_acquire) != my_gen || stop_.load(std::memory_order_acquire)) {
                got_work = true;
                break;
              }
#if VXDS_HAVE_AVX2
              _mm_pause();
#else
              std::this_thread::yield();
#endif
            }
            if (got_work) break;
            const auto elapsed_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_spin0).count();
            if (elapsed_ns >= kSpinNs) break;
          }
        }
      }
      if (!got_work) {
        std::unique_lock<std::mutex> lk(mu_);
        sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
        cv_.wait(lk, [&]() {
          return stop_.load(std::memory_order_seq_cst) || gen_.load(std::memory_order_seq_cst) != my_gen;
        });
        sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
      }
      if (stop_.load(std::memory_order_acquire)) return;
      my_gen = gen_.load(std::memory_order_acquire);
      if (stop_.load(std::memory_order_acquire)) return;

      uint64_t st = shards_[shard_s].state.load(std::memory_order_acquire);
      bool entered = false;
      uint32_t cur_g32 = 0u;
      while (true) {
        cur_g32 = static_cast<uint32_t>(st >> 32);
        if (cur_g32 == 0u || cur_g32 == last_entered_g32) break;
        if (shards_[shard_s].state.compare_exchange_weak(st, st + 1ULL,
                                                         std::memory_order_acq_rel, std::memory_order_acquire)) {
          entered = true;
          break;
        }
      }
      if (entered) {
        last_entered_g32 = cur_g32;
        run_phase_work(shard_s, active_phase_, shards_[shard_s].total_tasks);
        shards_[shard_s].state.fetch_sub(1ULL, std::memory_order_release);
      }
    }
  }

  int n_threads_ = 1;
  int n_shards_ = 1;
  bool caller_helps_shard0_ = true;
  int node_ids_[kMaxNumaShards] = {};
  std::mutex exec_mu_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<bool> stop_{false};
  alignas(64) std::atomic<uint64_t> gen_{0};
  alignas(64) std::atomic<int> sleeping_workers_{0};
  ShardSync shards_[kMaxNumaShards];
  int active_phase_ = 0;

  WorkCtx ctx_;
  const uint16_t* last_x_ptr_ = nullptr;
  int last_x_M_ = 0;
  int last_x_dim_ = 0;
  bool last_x_is_vtq_ = false;
  std::vector<Q8Data32> x_q8_;
  std::vector<float> x_sc_;
  std::vector<float> mid_buf_;
  std::vector<Q14Split32> mid_q14_;
  std::vector<Q8Data32> mid_q8_;
  std::vector<float> mid_sc_;
  std::vector<int> job_tok_off_;
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

}  // namespace

int cpu_moe_num_threads() {
  return CpuMoePool::instance().num_threads();
}

int cpu_moe_num_numa_nodes() {
  return CpuMoePool::instance().num_numa_nodes();
}

int cpu_moe_numa_node_id(int shard_idx) {
  return CpuMoePool::instance().numa_node_id(shard_idx);
}

int cpu_moe_detect_pci_numa_node(const char* pci_bus_id) {
#ifdef __linux__
  if (!pci_bus_id || !*pci_bus_id) return -1;
  std::string bdf(pci_bus_id);
  for (char& ch : bdf) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  std::ifstream f("/sys/bus/pci/devices/" + bdf + "/numa_node");
  int nid = -1;
  if (f && (f >> nid) && nid >= 0 && nid < 64) return nid;
  return -1;
#else
  (void)pci_bus_id;
  return -1;
#endif
}

int cpu_moe_socket_numa_nodes(int base_numa_node, int* out_nodes, int max_nodes) {
  if (!out_nodes || max_nodes <= 0 || base_numa_node < 0 || base_numa_node >= 64) return 0;
#ifdef __linux__
  std::ifstream f("/sys/devices/system/node/node" + std::to_string(base_numa_node) + "/distance");
  int cnt = 0;
  if (f) {
    int dist = 0;
    int nid = 0;
    while (f >> dist) {
      // On NPS4 Dual EPYC (e.g. 7452), same-socket NUMA nodes have SLIT distance 10..12
      // while cross-socket xGMI hops have distance 32. Group all nodes with distance <= 16!
      if (dist > 0 && dist <= 16 && cnt < max_nodes) {
        out_nodes[cnt++] = nid;
      }
      ++nid;
    }
  }
  if (cnt > 0) return cnt;
#endif
  out_nodes[0] = base_numa_node;
  return 1;
}

#ifdef __linux__
static const std::pair<bool, cpu_set_t>& ds41_proc_allowed_cpuset() {
  static const std::pair<bool, cpu_set_t> kProcAllowed = []() {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    const bool ok = (sched_getaffinity(0, sizeof(cs), &cs) == 0);
    return std::make_pair(ok, cs);
  }();
  return kProcAllowed;
}
#endif

bool cpu_moe_pin_current_thread_to_numa(int numa_node_id) {
#ifdef __linux__
  const auto& proc_aff = ds41_proc_allowed_cpuset();
  if (numa_node_id < 0) {
    if (!proc_aff.first) return false;
    cpu_set_t cs = proc_aff.second;
    return pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) == 0;
  }
  if (numa_node_id >= 64) return false;
  const auto cpus = parse_cpu_list_file(
      "/sys/devices/system/node/node" + std::to_string(numa_node_id) + "/cpulist");
  if (cpus.empty()) return false;
  cpu_set_t target;
  CPU_ZERO(&target);
  int count = 0;
  for (int c : cpus) {
    if (c < 0 || c >= CPU_SETSIZE) continue;
    if (proc_aff.first && !CPU_ISSET(c, &proc_aff.second)) continue;
    CPU_SET(c, &target);
    ++count;
  }
  if (count <= 0) return false;
  return pthread_setaffinity_np(pthread_self(), sizeof(target), &target) == 0;
#else
  (void)numa_node_id;
  return false;
#endif
}

bool cpu_moe_pin_current_thread_to_numa_smt_or_any(int numa_node_id) {
#ifdef __linux__
  if (numa_node_id < 0 || numa_node_id >= 64) return false;
  const auto cpus = parse_cpu_list_file(
      "/sys/devices/system/node/node" + std::to_string(numa_node_id) + "/cpulist");
  if (cpus.empty()) return false;
  const auto& proc_aff = ds41_proc_allowed_cpuset();
  // Prefer the upper half (SMT siblings) + cpus[0] (reserved free physical core) on the target NUMA node
  // so ColdCopyPool staging threads never preempt active CpuMoePool physical workers!
  std::vector<int> avail;
  for (int c : cpus) {
    if (c < 0 || c >= CPU_SETSIZE) continue;
    if (proc_aff.first && !CPU_ISSET(c, &proc_aff.second)) continue;
    avail.push_back(c);
  }
  if (avail.empty()) return false;
  cpu_set_t target;
  CPU_ZERO(&target);
  int count = 0;
  if (avail.size() >= 8) {
    CPU_SET(avail[0], &target);
    ++count;
    const size_t half = avail.size() / 2;
    for (size_t i = half; i < avail.size(); ++i) {
      CPU_SET(avail[i], &target);
      ++count;
    }
  } else {
    for (int c : avail) {
      CPU_SET(c, &target);
      ++count;
    }
  }
  if (count <= 0) return false;
  return pthread_setaffinity_np(pthread_self(), sizeof(target), &target) == 0;
#else
  (void)numa_node_id;
  return false;
#endif
}

void cpu_moe_memcpy_nt(void* dst_v, const void* src_v, size_t n) {
  if (n == 0 || !dst_v || !src_v) return;
#if VXDS_HAVE_AVX2
  // Non-temporal AVX2 streaming copy for large (>= 256 KiB) pinned staging slabs:
  // eliminates cache-line RFO reads on stage_host_ (~2x write BW) and prevents L2/L3 cache
  // eviction of active CpuMoePool workers running concurrently during prefill!
  if (n >= (256ULL << 10)) {
    uint8_t* dst = static_cast<uint8_t*>(dst_v);
    const uint8_t* src = static_cast<const uint8_t*>(src_v);
    size_t i = 0;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    const size_t mis = addr & 31ULL;
    if (mis != 0) {
      const size_t head = 32ULL - mis;
      std::memcpy(dst, src, head);
      i = head;
    }
    for (; i + 128ULL <= n; i += 128ULL) {
      const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0));
      const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
      const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
      const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
    }
    for (; i + 32ULL <= n; i += 32ULL) {
      const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    }
    _mm_sfence();
    if (i < n) std::memcpy(dst + i, src + i, n - i);
    return;
  }
#endif
  std::memcpy(dst_v, src_v, n);
}

#ifdef __linux__
static bool read_numa_node_meminfo_bytes(int numa_node_id, uint64_t* out_free_b, uint64_t* out_avail_b) {
  if (numa_node_id < 0) return false;
  std::ifstream f("/sys/devices/system/node/node" + std::to_string(numa_node_id) + "/meminfo");
  if (!f.is_open()) return false;
  uint64_t mem_free_kb = 0, act_file_kb = 0, inact_file_kb = 0, sreclaim_kb = 0;
  bool got_free = false;
  std::string line;
  while (std::getline(f, line)) {
    unsigned long long kb = 0;
    if (line.find("MemFree:") != std::string::npos) {
      const size_t p = line.find("MemFree:");
      if (std::sscanf(line.c_str() + p + 8, "%llu", &kb) == 1) { mem_free_kb = kb; got_free = true; }
    } else if (line.find("Active(file):") != std::string::npos) {
      const size_t p = line.find("Active(file):");
      if (std::sscanf(line.c_str() + p + 13, "%llu", &kb) == 1) act_file_kb = kb;
    } else if (line.find("Inactive(file):") != std::string::npos) {
      const size_t p = line.find("Inactive(file):");
      if (std::sscanf(line.c_str() + p + 15, "%llu", &kb) == 1) inact_file_kb = kb;
    } else if (line.find("SReclaimable:") != std::string::npos) {
      const size_t p = line.find("SReclaimable:");
      if (std::sscanf(line.c_str() + p + 13, "%llu", &kb) == 1) sreclaim_kb = kb;
    }
  }
  if (!got_free) return false;
  if (out_free_b) *out_free_b = mem_free_kb << 10;
  if (out_avail_b) *out_avail_b = (mem_free_kb + act_file_kb + inact_file_kb + sreclaim_kb) << 10;
  return true;
}

static int cpu_moe_thp_mode() {
  // 0 = disabled, 1 = auto (upfront MADV_HUGEPAGE only if node MemFree has headroom, else deferred post-fault so
  //     Linux defrag=[madvise] never stalls in synchronous order-9 direct compaction), 2 = force upfront MADV_HUGEPAGE.
  static const int mode = []() -> int {
    if (const char* e = std::getenv("VXDS_CPU_THP"); e && *e) {
      int v = std::atoi(e);
      if (v <= 0) return 0;
      return (v >= 2) ? 2 : 1;
    }
    return 1;
  }();
  return mode;
}
#endif

void* cpu_moe_alloc_numa(size_t bytes, int numa_node_id) {
  if (bytes == 0) return nullptr;
  const size_t aligned = (bytes + 4095ULL) & ~4095ULL;
#ifdef __linux__
  void* p = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return nullptr;
  uint64_t node_free_b = 0, node_avail_b = 0;
  const bool have_node_info = read_numa_node_meminfo_bytes(numa_node_id, &node_free_b, &node_avail_b);
  if (numa_node_id >= 0 && numa_node_id < 64) {
    unsigned long mask = 1UL << numa_node_id;
    // Wave E.3.1: Strict MPOL_BIND (2) keeps every cold shard 100% NUMA-local when the target node has sufficient
    // reclaimable RAM (`MemFree + Active(file) + Inactive(file) + SReclaimable >= aligned + 4 GiB`); otherwise fall
    // back to MPOL_PREFERRED (1) so tmpfs/Shmem-heavy nodes never deadlock in direct reclaim.
    static const bool use_mpol_bind = []() {
      if (const char* e = std::getenv("VXDS_CPU_MPOL_BIND"); e && *e) return std::atoi(e) != 0;
      return true;
    }();
    const bool node_fits_bind = !have_node_info || (node_avail_b >= aligned + (4ULL << 30));
    if (use_mpol_bind && node_fits_bind) {
      if (syscall(SYS_mbind, p, aligned, 2, &mask, 64, 0) != 0) {
        (void)syscall(SYS_mbind, p, aligned, 1, &mask, 64, 0);
      }
    } else {
      if (use_mpol_bind && !node_fits_bind) {
        std::fprintf(stderr,
                     "[ds41 numa] node %d avail=%.1f GiB < shard=%.1f GiB + 4 GiB; using MPOL_PREFERRED\n",
                     numa_node_id, static_cast<double>(node_avail_b) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(aligned) / (1024.0 * 1024.0 * 1024.0));
      }
      (void)syscall(SYS_mbind, p, aligned, 1, &mask, 64, 0);
    }
  }
#ifdef MADV_HUGEPAGE
  const int thp_mode = cpu_moe_thp_mode();
  if (thp_mode > 0 && aligned >= (2ULL << 20)) {
    const bool free_ok = (thp_mode >= 2) || (have_node_info && node_free_b >= aligned + (4ULL << 30));
    if (free_ok) {
      (void)madvise(p, aligned, MADV_HUGEPAGE);
    }
  }
#endif
  return p;
#elif defined(_WIN32)
  (void)numa_node_id;
  return _aligned_malloc(aligned, 4096);
#else
  (void)numa_node_id;
  void* p = nullptr;
  if (posix_memalign(&p, 4096, aligned) != 0) return nullptr;
  return p;
#endif
}

void cpu_moe_enable_thp_deferred(void* ptr, size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (!ptr || bytes < (2ULL << 20)) return;
  if (cpu_moe_thp_mode() <= 0) return;
  const size_t aligned = (bytes + 4095ULL) & ~4095ULL;
  (void)madvise(ptr, aligned, MADV_HUGEPAGE);
#else
  (void)ptr;
  (void)bytes;
#endif
}

void cpu_moe_free_numa(void* ptr, size_t bytes) {
  if (!ptr || bytes == 0) return;
#ifdef __linux__
  const size_t aligned = (bytes + 4095ULL) & ~4095ULL;
  munmap(ptr, aligned);
#elif defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

int cpu_moe_max_nt() {
  static const int cached = []() -> int {
    int def_v = 24;
    if (const char* env = std::getenv("VXDS_CPU_COLD_MAX_NT")) {
      def_v = std::atoi(env);
    }
    if (cpu_moe_num_threads() <= 0) def_v = 0;
    return def_v;
  }();
  return cached;
}

bool cpu_moe_supports_vtq3_fast() {
#if VXDS_HAVE_AVX2
  return true;
#else
  return false;
#endif
}

bool cpu_moe_supports_vtq2_fast() {
#if VXDS_HAVE_AVX2
  return true;
#else
  return false;
#endif
}

bool cpu_moe_supports_avx512_zmm_fast() {
#if VXDS_HAVE_AVX2
  return cpu_supports_avx512_zmm_fast_ds41();
#else
  return false;
#endif
}

bool cpu_moe_use_vtq3_compact() {
  static const bool cached = []() -> bool {
    if (const char* env = std::getenv("VXDS_CPU_VTQ3_COMPACT")) {
      return std::atoi(env) != 0;
    }
    return true;
  }();
  return cached;
}

void pack_vtq3_canon_rows_to_fast(const uint8_t* src_canon, uint8_t* dst_fast, int n_rows, int k_dim) {
  using vx::quant::vtq::f16_to_f32;
  using vx::quant::vtq::rd_u16_le;
  using vx::quant::vtq::rd_u32_le;
  constexpr size_t kCanonBB = vx::quant::vtq::Traits<vx::quant::vtq::kVTQ_T3>::kBlockBytes;  // 50 B
  const int n_vtq = k_dim / 128;
  const size_t src_rb = static_cast<size_t>(n_vtq) * kCanonBB;
  const size_t dst_rb = vtq3_fast_row_bytes(k_dim);
  const size_t meta_off = static_cast<size_t>(n_vtq) * 64ULL;

  for (int r = 0; r < n_rows; ++r) {
    const uint8_t* srow = src_canon + static_cast<size_t>(r) * src_rb;
    uint8_t* drow = dst_fast + static_cast<size_t>(r) * dst_rb;
    auto* dmeta = reinterpret_cast<Vtq3FastMeta*>(drow + meta_off);

    for (int b = 0; b < n_vtq; ++b) {
      const uint8_t* blk = srow + static_cast<size_t>(b) * kCanonBB;
      const uint8_t* pay = blk + 2;
      const float d_half = 0.5f * f16_to_f32(rd_u16_le(blk));

      uint32_t hi32_q[4];
      for (int q = 0; q < 4; ++q) hi32_q[q] = rd_u32_le(pay + 32 + q * 4);

      uint8_t state_q[4] = {0, 0, 0, 0};
      uint8_t idx4[4][32];
      uint16_t sb1_bits = 0;
      uint16_t sgn_bits = 0;

      for (int st = 0; st < 4; ++st) {
        for (int q = 0; q < 4; ++q) {
          const uint32_t w = static_cast<uint32_t>(rd_u16_le(pay + q * 8 + 2 * st)) |
                             (((hi32_q[q] >> (8 * st)) & 0xFFu) << 16);
          const uint32_t c = w & 1u;
          const uint32_t inv = c ? 0xFFFFFFFFu : 0u;
          const uint32_t n = w ^ inv;

          uint8_t u[8];
          u[0] = static_cast<uint8_t>((n >> 1) & 7u);
          u[1] = static_cast<uint8_t>((n >> 4) & 7u);
          u[2] = static_cast<uint8_t>((n >> 7) & 7u);
          u[3] = static_cast<uint8_t>((n >> 10) & 7u);
          u[4] = static_cast<uint8_t>((n >> 13) & 7u);
          u[5] = static_cast<uint8_t>((n >> 16) & 7u);
          u[6] = static_cast<uint8_t>((n >> 19) & 7u);
          const uint8_t u7_hi = static_cast<uint8_t>(((n >> 22) << 1) & 6u);
          const uint8_t parity = static_cast<uint8_t>((u[0] ^ u[1] ^ u[2] ^ u[3] ^ u[4] ^ u[5] ^ u[6]) & 1u);
          u[7] = static_cast<uint8_t>(u7_hi | parity);

          const uint8_t s0 = (st == 0) ? 0u : static_cast<uint8_t>(state_q[q] & 1u);
          const uint8_t s1 = (st == 0) ? 0u : static_cast<uint8_t>((state_q[q] >> 1) & 1u);
          if (s1) sb1_bits = static_cast<uint16_t>(sb1_bits | (1u << (4 * st + q)));
          if (c) sgn_bits = static_cast<uint16_t>(sgn_bits | (1u << (4 * st + q)));

          const uint8_t s0_bit = static_cast<uint8_t>(s0 << 3);
          for (int k = 0; k < 8; ++k) {
            idx4[st][q * 8 + k] = static_cast<uint8_t>(u[k] | s0_bit);
          }

          if (st < 3) {
            const uint8_t ns0 = static_cast<uint8_t>((u[0] ^ c) & 1u);
            const uint8_t ns1 = static_cast<uint8_t>((u[1] ^ c) & 1u);
            state_q[q] = static_cast<uint8_t>(ns0 | (ns1 << 1));
          }
        }
      }

      uint8_t* nib = drow + static_cast<size_t>(b) * 64ULL;
      for (int i = 0; i < 32; ++i) {
        nib[i] = static_cast<uint8_t>(idx4[0][i] | (idx4[1][i] << 4));
        nib[32 + i] = static_cast<uint8_t>(idx4[2][i] | (idx4[3][i] << 4));
      }
      dmeta[b] = Vtq3FastMeta{d_half, sb1_bits, sgn_bits};
    }
  }
}

void pack_vtq2_canon_rows_to_fast(const uint8_t* src_canon, uint8_t* dst_fast, int n_rows, int k_dim) {
  using vx::quant::vtq::rd_u16_le;
  constexpr size_t kCanonBB = vx::quant::vtq::Traits<vx::quant::vtq::kVTQ_T2>::kBlockBytes;  // 34 B
  const int n_vtq = k_dim / 128;
  const size_t src_rb = static_cast<size_t>(n_vtq) * kCanonBB;
  const size_t dst_rb = vtq2_fast_row_bytes(k_dim);
  const size_t meta_off = static_cast<size_t>(n_vtq) * 32ULL;

  for (int r = 0; r < n_rows; ++r) {
    const uint8_t* srow = src_canon + static_cast<size_t>(r) * src_rb;
    uint8_t* drow = dst_fast + static_cast<size_t>(r) * dst_rb;
    auto* dmeta = reinterpret_cast<Vtq2FastMeta*>(drow + meta_off);

    for (int b = 0; b < n_vtq; ++b) {
      const uint8_t* blk = srow + static_cast<size_t>(b) * kCanonBB;
      const uint8_t* pay = blk + 2;
      const uint16_t d_f16 = rd_u16_le(blk);

      uint8_t state_q[4] = {0, 0, 0, 0};
      uint8_t u_blk[4][32];
      uint16_t s0_bits = 0;
      uint16_t s1_bits = 0;
      uint16_t sgn_bits = 0;

      for (int st = 0; st < 4; ++st) {
        for (int q = 0; q < 4; ++q) {
          const uint32_t w = static_cast<uint32_t>(rd_u16_le(pay + q * 8 + 2 * st));
          const uint32_t c = w & 1u;
          const uint32_t inv = c ? 0xFFFFu : 0u;
          const uint32_t n = w ^ inv;

          uint8_t u[8];
          u[0] = static_cast<uint8_t>((n >> 1) & 3u);
          u[1] = static_cast<uint8_t>((n >> 3) & 3u);
          u[2] = static_cast<uint8_t>((n >> 5) & 3u);
          u[3] = static_cast<uint8_t>((n >> 7) & 3u);
          u[4] = static_cast<uint8_t>((n >> 9) & 3u);
          u[5] = static_cast<uint8_t>((n >> 11) & 3u);
          u[6] = static_cast<uint8_t>((n >> 13) & 3u);
          const uint8_t u7_hi = static_cast<uint8_t>(((n >> 15) << 1) & 2u);
          const uint8_t parity = static_cast<uint8_t>((u[0] ^ u[1] ^ u[2] ^ u[3] ^ u[4] ^ u[5] ^ u[6]) & 1u);
          u[7] = static_cast<uint8_t>(u7_hi | parity);

          const uint8_t s0 = (st == 0) ? 0u : static_cast<uint8_t>(state_q[q] & 1u);
          const uint8_t s1 = (st == 0) ? 0u : static_cast<uint8_t>((state_q[q] >> 1) & 1u);
          if (s0) s0_bits = static_cast<uint16_t>(s0_bits | (1u << (4 * st + q)));
          if (s1) s1_bits = static_cast<uint16_t>(s1_bits | (1u << (4 * st + q)));
          if (c) sgn_bits = static_cast<uint16_t>(sgn_bits | (1u << (4 * st + q)));

          for (int k = 0; k < 8; ++k) {
            u_blk[st][q * 8 + k] = u[k];
          }

          if (st < 3) {
            const uint8_t ns0 = static_cast<uint8_t>((u[0] ^ c) & 1u);
            const uint8_t ns1 = static_cast<uint8_t>((u[1] ^ c) & 1u);
            state_q[q] = static_cast<uint8_t>(ns0 | (ns1 << 1));
          }
        }
      }

      uint8_t* codes = drow + static_cast<size_t>(b) * 32ULL;
      for (int i = 0; i < 32; ++i) {
        codes[i] = static_cast<uint8_t>(u_blk[0][i] | (u_blk[1][i] << 2) | (u_blk[2][i] << 4) | (u_blk[3][i] << 6));
      }
      dmeta[b] = Vtq2FastMeta{d_f16, s0_bits, s1_bits, sgn_bits};
    }
  }
}

void run_cold_experts_cpu_avx2(const uint16_t* x_f16_host, int M,
                               const CpuColdExpertJob* jobs, int n_jobs,
                               DType dtype, int dim, int inter_dim, float swiglu_limit,
                               float* y_f32_out, bool accumulate, double* imp_mid_accum,
                               bool reuse_x_prequant) {
  CpuMoePool::instance().run_batch(x_f16_host, M, jobs, n_jobs, dtype, dim, inter_dim, swiglu_limit,
                                   y_f32_out, accumulate, imp_mid_accum, reuse_x_prequant, /*mixed_vtq=*/false);
}

void run_cold_experts_mixed_vtq_cpu_avx2(const uint16_t* x_f16_host, int M,
                                         const CpuColdExpertJob* jobs, int n_jobs,
                                         int dim, int inter_dim, float swiglu_limit,
                                         float* y_f32_out, bool accumulate, double* imp_mid_accum,
                                         bool reuse_x_prequant) {
  if (n_jobs <= 0 || M <= 0 || !jobs) return;
  bool all_vtq = true;
  for (int j = 0; j < n_jobs; ++j) {
    if (!is_vtq_dtype(jobs[j].dtype)) {
      all_vtq = false;
      break;
    }
  }
  if (!all_vtq) {
    bool acc = accumulate;
    for (int j = 0; j < n_jobs; ++j) {
      CpuMoePool::instance().run_batch(x_f16_host, M, jobs + j, 1, jobs[j].dtype, dim, inter_dim, swiglu_limit,
                                       y_f32_out, acc, imp_mid_accum, false, /*mixed_vtq=*/false);
      acc = true;
    }
    return;
  }
  CpuMoePool::instance().run_batch(x_f16_host, M, jobs, n_jobs, DType::VTQ_T3, dim, inter_dim, swiglu_limit,
                                   y_f32_out, accumulate, imp_mid_accum, reuse_x_prequant, /*mixed_vtq=*/true);
}

void set_runtime_w2_q8(int enabled) {
  g_runtime_w2_q8.store(enabled != 0 ? 1 : 0, std::memory_order_relaxed);
}

bool get_runtime_w2_q8() {
  int v = g_runtime_w2_q8.load(std::memory_order_relaxed);
  if (v < 0) {
    int init_v = 0;
    if (const char* env = std::getenv("VXDS_W2_Q8")) init_v = (std::atoi(env) != 0) ? 1 : 0;
    if (g_runtime_w2_q8.compare_exchange_strong(v, init_v, std::memory_order_relaxed)) {
      return init_v != 0;
    }
  }
  return v != 0;
}

void vec_add_f32_avx2(float* dst, const float* src, size_t n) {
  size_t i = 0;
#if VXDS_HAVE_AVX2
  for (; i + 16 <= n; i += 16) {
    __m256 a0 = _mm256_loadu_ps(dst + i);
    __m256 b0 = _mm256_loadu_ps(src + i);
    __m256 a1 = _mm256_loadu_ps(dst + i + 8);
    __m256 b1 = _mm256_loadu_ps(src + i + 8);
    _mm256_storeu_ps(dst + i, _mm256_add_ps(a0, b0));
    _mm256_storeu_ps(dst + i + 8, _mm256_add_ps(a1, b1));
  }
  for (; i + 8 <= n; i += 8) {
    __m256 a0 = _mm256_loadu_ps(dst + i);
    __m256 b0 = _mm256_loadu_ps(src + i);
    _mm256_storeu_ps(dst + i, _mm256_add_ps(a0, b0));
  }
#endif
  for (; i < n; ++i) dst[i] += src[i];
}

namespace {

// Lightweight lazy persistent worker pool (up to 8 threads, 0% idle CPU) for large prefill FP32 sums (>= 4 MiB).
// Used on both epyc2 (`ds41-aux-worker`) and epyc-server (`run_super_chunk_prefill` / `RemoteAuxClient`).
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
class VecAddPool {
 public:
  static VecAddPool& instance() {
    static VecAddPool pool;
    return pool;
  }

  void run_add(float* dst, const float* src, size_t n) {
    if (n_threads_ <= 1 || workers_.empty()) {
      vec_add_f32_avx2(dst, src, n);
      return;
    }
    std::lock_guard<std::mutex> run_lk(run_mu_);
    cur_dst_ = dst;
    cur_src_ = src;
    cur_n_ = n;
    done_cnt_.store(0, std::memory_order_relaxed);
    const uint64_t next_g = gen_.load(std::memory_order_relaxed) + 1;
    gen_.store(next_g, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
    // Caller processes chunk 0 directly; workers process chunks 1 .. n_threads_-1.
    run_slice(0);
    const int n_workers = static_cast<int>(workers_.size());
    while (done_cnt_.load(std::memory_order_acquire) < n_workers) {
#if VXDS_HAVE_AVX2
      _mm_pause();
#else
      std::this_thread::yield();
#endif
    }
  }

 private:
  VecAddPool() {
    const unsigned hw = std::thread::hardware_concurrency();
    const int want = static_cast<int>(std::min<unsigned>(8u, std::max<unsigned>(1u, hw / 2u)));
    n_threads_ = want;
    if (n_threads_ <= 1) return;
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) {
      workers_.emplace_back([this, t]() { worker_loop(t); });
    }
  }

  ~VecAddPool() {
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_seq_cst);
        gen_.fetch_add(1, std::memory_order_seq_cst);
      }
      cv_.notify_all();
      for (auto& th : workers_) {
        if (th.joinable()) th.join();
      }
    }
  }

  void run_slice(int tid) {
    const size_t n = cur_n_;
    const size_t nt = static_cast<size_t>(n_threads_);
    const size_t raw_beg = (n * static_cast<size_t>(tid)) / nt;
    const size_t raw_end = (n * static_cast<size_t>(tid + 1)) / nt;
    // Align inner boundaries to 16 floats (64B cache line) so threads have zero false sharing.
    const size_t beg = (tid == 0) ? 0ULL : (raw_beg & ~15ULL);
    const size_t end = (tid + 1 == n_threads_) ? n : (raw_end & ~15ULL);
    if (end > beg) {
      vec_add_f32_avx2(cur_dst_ + beg, cur_src_ + beg, end - beg);
    }
  }

  void worker_loop(int tid) {
    uint64_t my_g = 0;
    while (true) {
      bool got = false;
      for (int spin = 0; spin < 4096; ++spin) {
        if (gen_.load(std::memory_order_acquire) != my_g || stop_.load(std::memory_order_acquire)) {
          got = true;
          break;
        }
#if VXDS_HAVE_AVX2
        _mm_pause();
#else
        std::this_thread::yield();
#endif
      }
      if (!got) {
        const auto t0 = std::chrono::steady_clock::now();
        while (!got) {
          for (int spin = 0; spin < 2048; ++spin) {
            if (gen_.load(std::memory_order_acquire) != my_g || stop_.load(std::memory_order_acquire)) {
              got = true;
              break;
            }
#if VXDS_HAVE_AVX2
            _mm_pause();
#else
            std::this_thread::yield();
#endif
          }
          if (got) break;
          if (std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0).count() >= 10) {
            break;
          }
        }
      }
      if (!got) {
        std::unique_lock<std::mutex> lk(mu_);
        sleeping_.fetch_add(1, std::memory_order_seq_cst);
        cv_.wait(lk, [&]() {
          return stop_.load(std::memory_order_seq_cst) || gen_.load(std::memory_order_seq_cst) != my_g;
        });
        sleeping_.fetch_sub(1, std::memory_order_relaxed);
      }
      if (stop_.load(std::memory_order_acquire)) return;
      my_g = gen_.load(std::memory_order_acquire);
      if (stop_.load(std::memory_order_acquire)) return;
      run_slice(tid);
      done_cnt_.fetch_add(1, std::memory_order_release);
    }
  }

  int n_threads_ = 1;
  std::mutex run_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<std::thread> workers_;
  std::atomic<bool> stop_{false};
  alignas(64) std::atomic<uint64_t> gen_{0};
  alignas(64) std::atomic<int> done_cnt_{0};
  alignas(64) std::atomic<int> sleeping_{0};
  float* cur_dst_ = nullptr;
  const float* cur_src_ = nullptr;
  size_t cur_n_ = 0;
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

}  // namespace

void vec_add_f32_avx2_mt(float* dst, const float* src, size_t n) {
  if (n < (1ULL << 20)) {
    vec_add_f32_avx2(dst, src, n);
    return;
  }
  VecAddPool::instance().run_add(dst, src, n);
}

void vec_f32_to_f16_avx2(const float* src, uint16_t* dst, size_t n) {
  size_t i = 0;
#if VXDS_HAVE_AVX2
  for (; i + 8 <= n; i += 8) {
    __m256 v = _mm256_loadu_ps(src + i);
#if defined(_MSC_VER)
    __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
#else
    __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#endif
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
  }
#endif
  for (; i < n; ++i) {
    dst[i] = vx::quant::nl3::float_half(src[i]);
  }
}

void vec_f16_to_f32_avx2(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
#if VXDS_HAVE_AVX2
  for (; i + 8 <= n; i += 8) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    __m256 v = _mm256_cvtph_ps(h);
    _mm256_storeu_ps(dst + i, v);
  }
#endif
  for (; i < n; ++i) {
    dst[i] = vx::quant::vtq::f16_to_f32(src[i]);
  }
}

void vec_add_f16_to_f32_avx2(float* dst, const uint16_t* src, size_t n) {
  size_t i = 0;
#if VXDS_HAVE_AVX2
  for (; i + 8 <= n; i += 8) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    __m256 v = _mm256_cvtph_ps(h);
    __m256 a = _mm256_loadu_ps(dst + i);
    _mm256_storeu_ps(dst + i, _mm256_add_ps(a, v));
  }
#endif
  for (; i < n; ++i) {
    dst[i] += vx::quant::vtq::f16_to_f32(src[i]);
  }
}

}  // namespace vx::ds41
