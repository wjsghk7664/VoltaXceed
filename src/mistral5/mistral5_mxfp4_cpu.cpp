// Host CPU AVX-512 VNNI+VL / AVX-512F / AVX2+FMA + scalar fallback zero-copy GGUF MoE execution engine
// and persistent async worker pool for Mistral 5 Nano-95B & Flash-422B (uniform & ragged ffn_exp_ff).
#include "mistral5/mistral5_mxfp4_cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/error.h"
#include "platform/platform.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

#ifdef _MSC_VER
#pragma warning(disable : 4324)
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define VX_M5_MXFP4_X86 1
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace vx::mistral5::mxfp4_cpu {
namespace {

constexpr int8_t kMxfp4Val2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
constexpr int8_t kQ2OptLut[4] = {-10, -3, 3, 10};

inline void cpu_pause() {
#if defined(VX_M5_MXFP4_X86)
  _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
  __yield();
#else
  __asm__ __volatile__("yield" ::: "memory");
#endif
#else
  std::this_thread::yield();
#endif
}

inline int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline uint16_t f32_to_f16_le_scalar(float f) {
  if (!std::isfinite(f)) return 0u;
  if (f > 65504.0f) f = 65504.0f;
  if (f < -65504.0f) f = -65504.0f;
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - e);
    uint32_t res = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t res = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return static_cast<uint16_t>(sign | res);
}

inline float f16_to_f32_le_scalar(const uint8_t* p) {
  return vx::quant::vtq::f16_to_f32(vx::quant::vtq::rd_u16_le(p));
}

// 256-entry L1-resident UE8M0 half-scale table & VTQ sign64 masks.
struct CpuLuts {
  alignas(64) float ue8m0_half[256];
  alignas(32) uint32_t vtq_sign64_bits[8][8];
  CpuLuts() {
    for (int i = 0; i < 256; ++i) {
      ue8m0_half[i] = vx::quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>(i));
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

inline const CpuLuts& cpu_luts() {
  static const CpuLuts kLuts;
  return kLuts;
}

inline const float* e8m0_half_lut() { return cpu_luts().ue8m0_half; }

// L1-resident signed-int8 codebook LUTs for all 6 VTQ 1.0 tiers (|sv| <= 123 -> 2*123*127 = 31242 < 32767).
struct alignas(32) VtqCpuTables {
  int8_t b2[32];
  int8_t b3_s01[32];
  int8_t b3_s23[32];
  int8_t b4[4][32];
  int8_t b5[4][2][32];
};

constexpr VtqCpuTables make_vtq_cpu_tables() {
  VtqCpuTables t{};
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
  return t;
}

inline constexpr VtqCpuTables kVtqTab = make_vtq_cpu_tables();

struct alignas(64) Q8Data32 {
  int8_t q[32];
  uint8_t a[32];
};

struct alignas(32) Q14Split32 {
  uint8_t hi[32];
  uint8_t lo[32];
  int8_t sgn[32];
};

// Exact Padé [7/6] clamped ReLU^2 matching GPU CUDA and mistral5_fitq1_cpu.cpp bit-for-bit.
inline float clamped_relu2_scalar(float x, float clamp_c) {
  const float pos = (x > 0.0f) ? x : 0.0f;
  if (clamp_c <= 0.0f) return pos * pos;
  const float inv_c = 1.0f / clamp_c;
  const float z = std::min(pos * inv_c, 9.0f);
  const float zq = z * 0.25f;
  const float z2 = zq * zq;
  float num = std::fmaf(z2, 378.0f + z2, 17325.0f);
  num = zq * std::fmaf(z2, num, 135135.0f);
  float den = std::fmaf(z2, std::fmaf(z2, 28.0f, 3150.0f), 62370.0f);
  den = std::fmaf(z2, den, 135135.0f);
  float t = num / den;
  t = (2.0f * t) / std::fmaf(t, t, 1.0f);
  t = (2.0f * t) / std::fmaf(t, t, 1.0f);
  const float y = clamp_c * t;
  return y * y;
}

// =================================================================================================
// Portable Scalar Activation Quantizers (0-ULP exact match to AVX2/VNNI VTQ & Q2opt dot paths!)
// =================================================================================================
void quantize_block32_q8_scalar(const float* xb, Q8Data32* dst_q, float* dst_sc) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const float a = std::fabs(xb[i]);
    if (a > amax) amax = a;
  }
  if (!(amax > 0.0f)) {
    *dst_sc = 0.0f;
    std::memset(dst_q, 0, sizeof(Q8Data32));
    return;
  }
  *dst_sc = amax * (1.0f / 127.0f);
  const float inv = 127.0f / amax;
  for (int i = 0; i < 32; ++i) {
    const int qi = std::clamp(static_cast<int>(std::lrintf(xb[i] * inv)), -127, 127);
    dst_q->q[i] = static_cast<int8_t>(qi);
    dst_q->a[i] = static_cast<uint8_t>(qi < 0 ? -qi : qi);
  }
}

void quantize_unrot_q8_scalar(const float* src, int K, Q8Data32* dst_q, float* dst_sc) {
  const int nb32 = K >> 5;
  for (int b = 0; b < nb32; ++b) {
    quantize_block32_q8_scalar(src + static_cast<int64_t>(b) * 32, dst_q + b, dst_sc + b);
  }
}

void quantize_vtq_rot_q8_scalar(const float* src, int K, Q8Data32* dst_q, float* dst_sc) {
  const int nb128 = K >> 7;
  for (int b = 0; b < nb128; ++b) {
    float tmp[128];
    std::memcpy(tmp, src + static_cast<int64_t>(b) * 128, 128 * sizeof(float));
    vx::quant::vtq::rot128_2x64_fwd(tmp);
    // VTQ step lane order: st=0..1 from first 64 (even/odd 8-elem stripes), st=2..3 from second 64!
    for (int half = 0; half < 2; ++half) {
      float s0[32], s1[32];
      const float* hptr = tmp + half * 64;
      for (int q = 0; q < 4; ++q) {
        std::memcpy(s0 + q * 8, hptr + q * 16 + 0, 8 * sizeof(float));
        std::memcpy(s1 + q * 8, hptr + q * 16 + 8, 8 * sizeof(float));
      }
      quantize_block32_q8_scalar(s0, dst_q + b * 4 + half * 2 + 0, dst_sc + b * 4 + half * 2 + 0);
      quantize_block32_q8_scalar(s1, dst_q + b * 4 + half * 2 + 1, dst_sc + b * 4 + half * 2 + 1);
    }
  }
}

void quantize_block32_q14_scalar(const float* xb, Q14Split32* dst_q, float* dst_sc) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const float a = std::fabs(xb[i]);
    if (a > amax) amax = a;
  }
  if (!(amax > 0.0f)) {
    *dst_sc = 0.0f;
    std::memset(dst_q, 0, sizeof(Q14Split32));
    return;
  }
  *dst_sc = amax * (1.0f / 16128.0f);
  const float inv = 16128.0f / amax;
  for (int i = 0; i < 32; ++i) {
    const int qi = std::clamp(static_cast<int>(std::lrintf(xb[i] * inv)), -16128, 16128);
    const int ai = (qi < 0) ? -qi : qi;
    dst_q->hi[i] = static_cast<uint8_t>(ai >> 7);
    dst_q->lo[i] = static_cast<uint8_t>(ai & 127);
    dst_q->sgn[i] = static_cast<int8_t>((qi > 0) ? 1 : ((qi < 0) ? -1 : 0));
  }
}

void quantize_vtq_rot_q14_scalar(const float* src, int K, Q14Split32* dst_q, float* dst_sc) {
  const int nb128 = K >> 7;
  for (int b = 0; b < nb128; ++b) {
    float tmp[128];
    std::memcpy(tmp, src + static_cast<int64_t>(b) * 128, 128 * sizeof(float));
    vx::quant::vtq::rot128_2x64_fwd(tmp);
    for (int half = 0; half < 2; ++half) {
      float s0[32], s1[32];
      const float* hptr = tmp + half * 64;
      for (int q = 0; q < 4; ++q) {
        std::memcpy(s0 + q * 8, hptr + q * 16 + 0, 8 * sizeof(float));
        std::memcpy(s1 + q * 8, hptr + q * 16 + 8, 8 * sizeof(float));
      }
      quantize_block32_q14_scalar(s0, dst_q + b * 4 + half * 2 + 0, dst_sc + b * 4 + half * 2 + 0);
      quantize_block32_q14_scalar(s1, dst_q + b * 4 + half * 2 + 1, dst_sc + b * 4 + half * 2 + 1);
    }
  }
}

// =================================================================================================
// Scalar Reference Kernels (MXFP4 Row, MXFP4 Neuron-Major, Q2opt_g128, Canonical VTQ_T2..T5)
// =================================================================================================
void mxfp4_gemm_rows_scalar(const uint8_t* W, int row0, int n_rows, int K,
                            const float* const* x_ptrs, int cn,
                            float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  const int nb32 = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();

  for (int r_rel = 0; r_rel < n_rows; ++r_rel) {
    const uint8_t* w_row = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    for (int t = 0; t < cn; ++t) {
      const float* xp = x_ptrs[t];
      float acc = 0.0f;
      for (int b = 0; b < nb32; ++b) {
        const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
        const float sc = lut_sc[bp[0]];
        const float* xb = xp + static_cast<int64_t>(b) * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
          const uint8_t q = bp[1 + j];
          bsum = std::fmaf(static_cast<float>(kMxfp4Val2[q & 0x0Fu]), xb[j], bsum);
          bsum = std::fmaf(static_cast<float>(kMxfp4Val2[q >> 4]), xb[j + 16], bsum);
        }
        acc = std::fmaf(sc, bsum, acc);
      }
      if (apply_relu2) acc = clamped_relu2_scalar(acc, clamp_c);
      y_out[static_cast<int64_t>(t) * y_stride + r_rel] = acc;
    }
  }
}

// Neuron-Major MXFP4 W_dn [eff_ff, D_lat]: accumulates active neurons j into y_ptrs[0..cn-1][0..D_lat).
void mxfp4_nm_accum_scalar(const uint8_t* W_nm, int D_lat,
                           const int32_t* act_idx, const float* act_hw, int n_act, int cn,
                           float* const* y_ptrs) {
  const int nb32 = D_lat >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();

  for (int a = 0; a < n_act; ++a) {
    const int j = act_idx[a];
    const float* hw = act_hw + static_cast<int64_t>(a) * cn;
    const uint8_t* w_row = W_nm + static_cast<int64_t>(j) * row_bytes;
    for (int b = 0; b < nb32; ++b) {
      const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
      const float sc = lut_sc[bp[0]];
      const int64_t off = static_cast<int64_t>(b) * 32;
      for (int t = 0; t < cn; ++t) {
        const float h = hw[t];
        if (h == 0.0f) continue;
        const float hs = h * sc;
        float* yp = y_ptrs[t] + off;
        for (int k = 0; k < 16; ++k) {
          const uint8_t q = bp[1 + k];
          yp[k] = std::fmaf(static_cast<float>(kMxfp4Val2[q & 0x0Fu]), hs, yp[k]);
          yp[k + 16] = std::fmaf(static_cast<float>(kMxfp4Val2[q >> 4]), hs, yp[k + 16]);
        }
      }
    }
  }
}

float q2opt_dot_q8_scalar(const uint8_t* w_row, const Q8Data32* qx, const float* sx, int K) {
  const int nb128 = K >> 7;
  float acc = 0.0f;
  for (int b = 0; b < nb128; ++b) {
    const uint8_t* blk = w_row + static_cast<int64_t>(b) * 34;
    const float d = f16_to_f32_le_scalar(blk);
    const uint8_t* pay = blk + 2;
    for (int s = 0; s < 4; ++s) {
      const uint8_t* p = pay + s * 8;
      const Q8Data32& q32 = qx[b * 4 + s];
      int32_t dot = 0;
      for (int i = 0; i < 8; ++i) {
        const uint8_t v = p[i];
        dot += static_cast<int32_t>(kQ2OptLut[(v >> 0) & 3u]) * static_cast<int32_t>(q32.q[0 + i]);
        dot += static_cast<int32_t>(kQ2OptLut[(v >> 2) & 3u]) * static_cast<int32_t>(q32.q[8 + i]);
        dot += static_cast<int32_t>(kQ2OptLut[(v >> 4) & 3u]) * static_cast<int32_t>(q32.q[16 + i]);
        dot += static_cast<int32_t>(kQ2OptLut[(v >> 6) & 3u]) * static_cast<int32_t>(q32.q[24 + i]);
      }
      acc = std::fmaf(static_cast<float>(dot), d * sx[b * 4 + s], acc);
    }
  }
  return acc;
}

template <int VTYPE>
inline void vtq_decode_blk_i8_scalar(const uint8_t* blk, int8_t (&qs)[4][32]) {
  const uint8_t* pay = blk + 2;
  for (int q = 0; q < 4; ++q) {
    uint32_t mw[8];
    vx::quant::vtq::decode_slice_canonical<VTYPE>(pay, q, mw);
    for (int st = 0; st < 4; ++st) {
      const uint32_t m0 = mw[2 * st + 0];
      const uint32_t m1 = mw[2 * st + 1];
      for (int k = 0; k < 4; ++k) {
        qs[st][q * 8 + k]     = static_cast<int8_t>(static_cast<int>((m0 >> (8 * k)) & 0xFFu) - 128);
        qs[st][q * 8 + 4 + k] = static_cast<int8_t>(static_cast<int>((m1 >> (8 * k)) & 0xFFu) - 128);
      }
    }
  }
}

template <int VTYPE>
void vtq_gemm_rows_q8_scalar(const uint8_t* W, int row0, int n_rows, int K,
                             const Q8Data32* const* q_ptrs, const float* const* s_ptrs, int cn,
                             float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  constexpr int64_t kBB = vx::quant::vtq::Traits<VTYPE>::kBlockBytes;
  const int nb128 = K >> 7;
  const int64_t row_bytes = static_cast<int64_t>(nb128) * kBB;
  int8_t qs[4][32];
  for (int r_rel = 0; r_rel < n_rows; ++r_rel) {
    const uint8_t* w_row = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    for (int t = 0; t < cn; ++t) {
      const Q8Data32* qx = q_ptrs[t];
      const float* sx = s_ptrs[t];
      float acc = 0.0f;
      for (int b = 0; b < nb128; ++b) {
        const uint8_t* blk = w_row + static_cast<int64_t>(b) * kBB;
        const float d = 0.5f * f16_to_f32_le_scalar(blk);
        vtq_decode_blk_i8_scalar<VTYPE>(blk, qs);
        for (int st = 0; st < 4; ++st) {
          const int sb = b * 4 + st;
          int32_t dot = 0;
          for (int i = 0; i < 32; ++i) dot += static_cast<int32_t>(qs[st][i]) * static_cast<int32_t>(qx[sb].q[i]);
          acc = std::fmaf(static_cast<float>(dot), d * sx[sb], acc);
        }
      }
      if (apply_relu2) acc = clamped_relu2_scalar(acc, clamp_c);
      y_out[static_cast<int64_t>(t) * y_stride + r_rel] = acc;
    }
  }
}

template <int VTYPE>
void vtq_gemm_rows_q14_scalar(const uint8_t* W, int row0, int n_rows, int K,
                              const Q14Split32* const* q_ptrs, const float* const* s_ptrs, int cn,
                              float* y_out, int y_stride) {
  constexpr int64_t kBB = vx::quant::vtq::Traits<VTYPE>::kBlockBytes;
  const int nb128 = K >> 7;
  const int64_t row_bytes = static_cast<int64_t>(nb128) * kBB;
  int8_t qs[4][32];
  for (int r_rel = 0; r_rel < n_rows; ++r_rel) {
    const uint8_t* w_row = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    for (int t = 0; t < cn; ++t) {
      const Q14Split32* qx = q_ptrs[t];
      const float* sx = s_ptrs[t];
      float acc = 0.0f;
      for (int b = 0; b < nb128; ++b) {
        const uint8_t* blk = w_row + static_cast<int64_t>(b) * kBB;
        const float d = 0.5f * f16_to_f32_le_scalar(blk);
        vtq_decode_blk_i8_scalar<VTYPE>(blk, qs);
        for (int st = 0; st < 4; ++st) {
          const int sb = b * 4 + st;
          int32_t dot_hi = 0, dot_lo = 0;
          for (int i = 0; i < 32; ++i) {
            const int32_t ws = static_cast<int32_t>(qs[st][i]) * static_cast<int32_t>(qx[sb].sgn[i]);
            dot_hi += ws * static_cast<int32_t>(qx[sb].hi[i]);
            dot_lo += ws * static_cast<int32_t>(qx[sb].lo[i]);
          }
          acc = std::fmaf(static_cast<float>((dot_hi << 7) + dot_lo), d * sx[sb], acc);
        }
      }
      y_out[static_cast<int64_t>(t) * y_stride + r_rel] = acc;
    }
  }
}

// =================================================================================================
// Runtime CPU Feature Detection (AVX-512F+BW+VL & AVX-512 VNNI+VL)
// =================================================================================================
#if defined(VX_M5_MXFP4_X86)

inline bool cpu_supports_avx512_mxfp4() {
  static const bool kHas = []() -> bool {
    if (const char* env = std::getenv("VX_M5_CPU_AVX512"); env && *env && std::atoi(env) == 0) {
      return false;
    }
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl");
#elif defined(_MSC_VER)
    int r[4] = {};
    __cpuidex(r, 0, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 1, 0);
    if ((r[2] & (1 << 27)) == 0) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;
    __cpuidex(r, 7, 0);
    return ((r[1] & (1 << 16)) != 0) && ((r[1] & (1 << 30)) != 0) && ((r[1] & (1 << 31)) != 0);
#else
    return false;
#endif
  }();
  return kHas;
}

inline bool cpu_supports_avx512_vnni() {
  static const bool kHas = []() -> bool {
    if (!cpu_supports_avx512_mxfp4()) return false;
    if (const char* env = std::getenv("VX_M5_CPU_VNNI"); env && *env && std::atoi(env) == 0) {
      return false;
    }
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl");
#elif defined(_MSC_VER)
    int r[4] = {};
    __cpuidex(r, 7, 0);
    return (r[2] & (1 << 11)) != 0;
#else
    return false;
#endif
  }();
  return kHas;
}

#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || \
    (defined(__clang__) && __clang_major__ >= 12) || \
    (defined(_MSC_VER) && _MSC_VER >= 1930)
#define VX_M5_HAVE_AVXVNNI_INTRIN 1
#else
#define VX_M5_HAVE_AVXVNNI_INTRIN 0
#endif

inline bool cpu_supports_avx_vnni() {
  static const bool kHas = []() -> bool {
    if (const char* e = std::getenv("VX_M5_CPU_NO_AVXVNNI"); e && *e && std::atoi(e) != 0) {
      return false;
    }
#if VX_M5_HAVE_AVXVNNI_INTRIN
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avxvnni");
#elif defined(_MSC_VER)
    int r[4] = {};
    __cpuidex(r, 7, 1);
    return (r[0] & (1 << 4)) != 0;
#else
    return false;
#endif
#else
    return false;
#endif
  }();
  return kHas;
}

// Cache-line-aligned 64B Q8 activation block with precomputed shifted-unsigned MXFP4 bias (12 * sum4(q)).
struct alignas(64) Mxfp4XQ8 {
  int8_t q[32];
  int32_t bias12[8];
};

// =================================================================================================
// AVX2 + FMA + F16C Kernels (runtime-dispatched; zero global /arch:AVX2)
// =================================================================================================
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

inline float hsum256_ps_avx2(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
  return _mm_cvtss_f32(s);
}

inline float f16_ptr_to_f32_avx2(const uint8_t* p) {
  uint16_t h = 0;
  std::memcpy(&h, p, 2);
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline __m256 clamped_relu2_avx2(__m256 x, float clamp_c) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 pos = _mm256_max_ps(x, zero);
  if (clamp_c <= 0.0f) return _mm256_mul_ps(pos, pos);
  const __m256 v_c = _mm256_set1_ps(clamp_c);
  const __m256 v_invc = _mm256_set1_ps(1.0f / clamp_c);
  const __m256 z = _mm256_min_ps(_mm256_mul_ps(pos, v_invc), _mm256_set1_ps(9.0f));
  const __m256 zq = _mm256_mul_ps(z, _mm256_set1_ps(0.25f));
  const __m256 z2 = _mm256_mul_ps(zq, zq);
  __m256 num = _mm256_fmadd_ps(z2, _mm256_add_ps(_mm256_set1_ps(378.0f), z2), _mm256_set1_ps(17325.0f));
  num = _mm256_mul_ps(zq, _mm256_fmadd_ps(z2, num, _mm256_set1_ps(135135.0f)));
  __m256 den = _mm256_fmadd_ps(
      z2, _mm256_fmadd_ps(z2, _mm256_set1_ps(28.0f), _mm256_set1_ps(3150.0f)), _mm256_set1_ps(62370.0f));
  den = _mm256_fmadd_ps(z2, den, _mm256_set1_ps(135135.0f));
  __m256 t = _mm256_div_ps(num, den);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  t = _mm256_div_ps(_mm256_mul_ps(two, t), _mm256_fmadd_ps(t, t, one));
  t = _mm256_div_ps(_mm256_mul_ps(two, t), _mm256_fmadd_ps(t, t, one));
  const __m256 y = _mm256_mul_ps(v_c, t);
  return _mm256_mul_ps(y, y);
}

inline __m256i pack_i32x32_to_i8_avx2(__m256i i0, __m256i i1, __m256i i2, __m256i i3) {
  __m256i p01 = _mm256_packs_epi32(i0, i1);
  __m256i p23 = _mm256_packs_epi32(i2, i3);
  p01 = _mm256_permute4x64_epi64(p01, 0xD8);
  p23 = _mm256_permute4x64_epi64(p23, 0xD8);
  return _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
}

inline float max_abs_4x8_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
  const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, abs_m), _mm256_and_ps(v1, abs_m)),
                                  _mm256_max_ps(_mm256_and_ps(v2, abs_m), _mm256_and_ps(v3, abs_m)));
  const __m128 lo = _mm256_castps256_ps128(mx);
  const __m128 hi = _mm256_extractf128_ps(mx, 1);
  __m128 mm = _mm_max_ps(lo, hi);
  mm = _mm_max_ps(mm, _mm_movehl_ps(mm, mm));
  mm = _mm_max_ss(mm, _mm_movehdup_ps(mm));
  return _mm_cvtss_f32(mm);
}

inline void quantize_regs_q8_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3, Q8Data32* dst_q, float* dst_sc) {
  const float amax = max_abs_4x8_avx2(v0, v1, v2, v3);
  if (!(amax > 0.0f)) {
    *dst_sc = 0.0f;
    const __m256i z = _mm256_setzero_si256();
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->q), z);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->a), z);
    return;
  }
  *dst_sc = amax * (1.0f / 127.0f);
  const __m256 inv = _mm256_set1_ps(127.0f / amax);
  const __m256i q32 = _mm256_max_epi8(
      pack_i32x32_to_i8_avx2(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv)),
                             _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv)),
                             _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv)),
                             _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv))),
      _mm256_set1_epi8(-127));
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->q), q32);
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->a), _mm256_abs_epi8(q32));
}

inline void quantize_regs_q14_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3, Q14Split32* dst_q, float* dst_sc) {
  const float amax = max_abs_4x8_avx2(v0, v1, v2, v3);
  if (!(amax > 0.0f)) {
    *dst_sc = 0.0f;
    const __m256i z = _mm256_setzero_si256();
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->hi), z);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->lo), z);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->sgn), z);
    return;
  }
  *dst_sc = amax * (1.0f / 16128.0f);
  const __m256 inv = _mm256_set1_ps(16128.0f / amax);
  const __m256i vmax = _mm256_set1_epi32(16128);
  const __m256i vmin = _mm256_set1_epi32(-16128);
  const __m256i m127 = _mm256_set1_epi32(127);
  const __m256i ones = _mm256_set1_epi32(1);
  auto cl = [&](__m256i v) { return _mm256_min_epi32(_mm256_max_epi32(v, vmin), vmax); };
  const __m256i q0 = cl(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv)));
  const __m256i q1 = cl(_mm256_cvtps_epi32(_mm256_mul_ps(v1, inv)));
  const __m256i q2 = cl(_mm256_cvtps_epi32(_mm256_mul_ps(v2, inv)));
  const __m256i q3 = cl(_mm256_cvtps_epi32(_mm256_mul_ps(v3, inv)));
  const __m256i a0 = _mm256_abs_epi32(q0), a1 = _mm256_abs_epi32(q1);
  const __m256i a2 = _mm256_abs_epi32(q2), a3 = _mm256_abs_epi32(q3);
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->hi),
                     pack_i32x32_to_i8_avx2(_mm256_srli_epi32(a0, 7), _mm256_srli_epi32(a1, 7),
                                            _mm256_srli_epi32(a2, 7), _mm256_srli_epi32(a3, 7)));
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->lo),
                     pack_i32x32_to_i8_avx2(_mm256_and_si256(a0, m127), _mm256_and_si256(a1, m127),
                                            _mm256_and_si256(a2, m127), _mm256_and_si256(a3, m127)));
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q->sgn),
                     pack_i32x32_to_i8_avx2(_mm256_sign_epi32(ones, q0), _mm256_sign_epi32(ones, q1),
                                            _mm256_sign_epi32(ones, q2), _mm256_sign_epi32(ones, q3)));
}

inline void rot64_fwd_avx2(__m256 (&r)[8], const uint32_t (&s64)[8][8]) {
  for (int k = 0; k < 8; ++k) {
    r[k] = _mm256_xor_ps(r[k], _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(s64[k]))));
  }
  const __m256 s1 = _mm256_castsi256_ps(_mm256_setr_epi32(
      0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u),
      0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u)));
  const __m256 s2 = _mm256_castsi256_ps(_mm256_setr_epi32(
      0, 0, static_cast<int>(0x80000000u), static_cast<int>(0x80000000u),
      0, 0, static_cast<int>(0x80000000u), static_cast<int>(0x80000000u)));
  const __m256 s4 = _mm256_castsi256_ps(_mm256_setr_epi32(
      0, 0, 0, 0, static_cast<int>(0x80000000u), static_cast<int>(0x80000000u),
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
  const __m256 sc = _mm256_set1_ps(vx::quant::vtq::kInvSqrt64);
  for (int i = 0; i < 4; ++i) {
    const __m256 a = r[i], b = r[i + 4];
    r[i] = _mm256_mul_ps(_mm256_add_ps(a, b), sc);
    r[i + 4] = _mm256_mul_ps(_mm256_sub_ps(a, b), sc);
  }
}

void quantize_unrot_q8_avx2(const float* src, int K, Q8Data32* dst_q, float* dst_sc) {
  const int nb32 = K >> 5;
  for (int b = 0; b < nb32; ++b) {
    const float* xb = src + static_cast<int64_t>(b) * 32;
    quantize_regs_q8_avx2(_mm256_loadu_ps(xb + 0), _mm256_loadu_ps(xb + 8),
                          _mm256_loadu_ps(xb + 16), _mm256_loadu_ps(xb + 24), dst_q + b, dst_sc + b);
  }
}

void quantize_vtq_rot_q8_avx2(const float* src, int K, Q8Data32* dst_q, float* dst_sc) {
  const auto& s64 = cpu_luts().vtq_sign64_bits;
  const int nb128 = K >> 7;
  for (int b = 0; b < nb128; ++b) {
    for (int half = 0; half < 2; ++half) {
      const float* xb = src + static_cast<int64_t>(b) * 128 + half * 64;
      __m256 r[8];
      for (int k = 0; k < 8; ++k) r[k] = _mm256_loadu_ps(xb + k * 8);
      rot64_fwd_avx2(r, s64);
      quantize_regs_q8_avx2(r[0], r[2], r[4], r[6], dst_q + b * 4 + half * 2 + 0, dst_sc + b * 4 + half * 2 + 0);
      quantize_regs_q8_avx2(r[1], r[3], r[5], r[7], dst_q + b * 4 + half * 2 + 1, dst_sc + b * 4 + half * 2 + 1);
    }
  }
}

void quantize_vtq_rot_q14_avx2(const float* src, int K, Q14Split32* dst_q, float* dst_sc) {
  const auto& s64 = cpu_luts().vtq_sign64_bits;
  const int nb128 = K >> 7;
  for (int b = 0; b < nb128; ++b) {
    for (int half = 0; half < 2; ++half) {
      const float* xb = src + static_cast<int64_t>(b) * 128 + half * 64;
      __m256 r[8];
      for (int k = 0; k < 8; ++k) r[k] = _mm256_loadu_ps(xb + k * 8);
      rot64_fwd_avx2(r, s64);
      quantize_regs_q14_avx2(r[0], r[2], r[4], r[6], dst_q + b * 4 + half * 2 + 0, dst_sc + b * 4 + half * 2 + 0);
      quantize_regs_q14_avx2(r[1], r[3], r[5], r[7], dst_q + b * 4 + half * 2 + 1, dst_sc + b * 4 + half * 2 + 1);
    }
  }
}

inline void quantize_mxfp4_xq8_avx2(const float* src, int K, Mxfp4XQ8* dst_q, float* dst_sc) {
  const int nb32 = K >> 5;
  const __m256i v12 = _mm256_set1_epi8(12);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i min127 = _mm256_set1_epi8(-127);
  const __m256i zero = _mm256_setzero_si256();
  for (int b = 0; b < nb32; ++b) {
    const float* xb = src + static_cast<int64_t>(b) * 32;
    const __m256 v0 = _mm256_loadu_ps(xb + 0);
    const __m256 v1 = _mm256_loadu_ps(xb + 8);
    const __m256 v2 = _mm256_loadu_ps(xb + 16);
    const __m256 v3 = _mm256_loadu_ps(xb + 24);
    const float amax = max_abs_4x8_avx2(v0, v1, v2, v3);
    if (!(amax > 0.0f)) {
      dst_sc[b] = 0.0f;
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q[b].q), zero);
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q[b].bias12), zero);
      continue;
    }
    dst_sc[b] = amax * (1.0f / 127.0f);
    const __m256 inv = _mm256_set1_ps(127.0f / amax);
    const __m256i q32 = _mm256_max_epi8(
        pack_i32x32_to_i8_avx2(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv)),
                               _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv)),
                               _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv)),
                               _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv))),
        min127);
    const __m256i b16 = _mm256_maddubs_epi16(v12, q32);
    const __m256i b32 = _mm256_madd_epi16(b16, ones16);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q[b].q), q32);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q[b].bias12), b32);
  }
}

// Clean-Room Shifted-Unsigned MXFP4 Q8 W_up (pure AVX2 vpmaddubsw+vpmaddwd, zero saturation: 2*24*127=6096<<32767)
inline __m256i unpack_mxfp4_u8_avx2(const uint8_t* bp, __m256i lut_u8, __m256i mask0f) {
  const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
  const __m256i nib = _mm256_set_m128i(_mm_srli_epi16(qs, 4), qs);
  return _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(nib, mask0f));
}

void mxfp4_gemm_rows_q8_t1_avx2(const uint8_t* W, int row0, int n_rows, int K,
                                const Mxfp4XQ8* xq, const float* xs,
                                float* y_out, bool apply_relu2, float clamp_c) {
  const int nb32 = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m256i lut_u8 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);

  int r_rel = 0;
  for (; r_rel + 3 < n_rows; r_rel += 4) {
    const uint8_t* w0 = W + static_cast<int64_t>(row0 + r_rel + 0) * row_bytes;
    const uint8_t* w1 = w0 + row_bytes;
    const uint8_t* w2 = w1 + row_bytes;
    const uint8_t* w3 = w2 + row_bytes;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * 17;
      if (b + 4 < nb32) {
        _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + 68), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + 68), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w2 + boff + 68), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w3 + boff + 68), _MM_HINT_T0);
      }
      const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[b].q));
      const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[b].bias12));
      const float sx = xs[b];
      const __m256i wu0 = unpack_mxfp4_u8_avx2(w0 + boff, lut_u8, mask0f);
      const __m256i d0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu0, qx), ones16), bx);
      a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(sx * lut_sc[w0[boff]]), a0);
      const __m256i wu1 = unpack_mxfp4_u8_avx2(w1 + boff, lut_u8, mask0f);
      const __m256i d1 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu1, qx), ones16), bx);
      a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(sx * lut_sc[w1[boff]]), a1);
      const __m256i wu2 = unpack_mxfp4_u8_avx2(w2 + boff, lut_u8, mask0f);
      const __m256i d2 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu2, qx), ones16), bx);
      a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(sx * lut_sc[w2[boff]]), a2);
      const __m256i wu3 = unpack_mxfp4_u8_avx2(w3 + boff, lut_u8, mask0f);
      const __m256i d3 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu3, qx), ones16), bx);
      a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(sx * lut_sc[w3[boff]]), a3);
    }
    y_out[r_rel + 0] = hsum256_ps_avx2(a0);
    y_out[r_rel + 1] = hsum256_ps_avx2(a1);
    y_out[r_rel + 2] = hsum256_ps_avx2(a2);
    y_out[r_rel + 3] = hsum256_ps_avx2(a3);
  }
  for (; r_rel < n_rows; ++r_rel) {
    const uint8_t* w0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 a0 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * 17;
      const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[b].q));
      const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[b].bias12));
      const __m256i wu = unpack_mxfp4_u8_avx2(w0 + boff, lut_u8, mask0f);
      const __m256i d0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16), bx);
      a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(xs[b] * lut_sc[w0[boff]]), a0);
    }
    y_out[r_rel] = hsum256_ps_avx2(a0);
  }
  if (apply_relu2) {
    int i = 0;
    for (; i + 7 < n_rows; i += 8) _mm256_storeu_ps(y_out + i, clamped_relu2_avx2(_mm256_loadu_ps(y_out + i), clamp_c));
    for (; i < n_rows; ++i) y_out[i] = clamped_relu2_scalar(y_out[i], clamp_c);
  }
}

void mxfp4_gemm_rows_q8_t4_avx2(const uint8_t* W, int row0, int n_rows, int K,
                                const Mxfp4XQ8* const* xq_ptrs, const float* const* xs_ptrs, int cnt,
                                float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  const int nb32 = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m256i lut_u8 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const Mxfp4XQ8* q0 = xq_ptrs[0];
  const Mxfp4XQ8* q1 = (cnt > 1) ? xq_ptrs[1] : q0;
  const Mxfp4XQ8* q2 = (cnt > 2) ? xq_ptrs[2] : q0;
  const Mxfp4XQ8* q3 = (cnt > 3) ? xq_ptrs[3] : q0;
  const float* s0 = xs_ptrs[0];
  const float* s1 = (cnt > 1) ? xs_ptrs[1] : s0;
  const float* s2 = (cnt > 2) ? xs_ptrs[2] : s0;
  const float* s3 = (cnt > 3) ? xs_ptrs[3] : s0;

  for (int r_rel = 0; r_rel < n_rows; ++r_rel) {
    const uint8_t* w0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * 17;
      if (b + 4 < nb32) _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + 68), _MM_HINT_T0);
      const __m256i wu = unpack_mxfp4_u8_avx2(w0 + boff, lut_u8, mask0f);
      const float ws = lut_sc[w0[boff]];
      {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q0[b].q));
        const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q0[b].bias12));
        const __m256i d = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16), bx);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(s0[b] * ws), a0);
      }
      if (cnt > 1) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q1[b].q));
        const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q1[b].bias12));
        const __m256i d = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16), bx);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(s1[b] * ws), a1);
      }
      if (cnt > 2) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q2[b].q));
        const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q2[b].bias12));
        const __m256i d = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16), bx);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(s2[b] * ws), a2);
      }
      if (cnt > 3) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q3[b].q));
        const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q3[b].bias12));
        const __m256i d = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16), bx);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(s3[b] * ws), a3);
      }
    }
    y_out[static_cast<int64_t>(0) * y_stride + r_rel] = hsum256_ps_avx2(a0);
    if (cnt > 1) y_out[static_cast<int64_t>(1) * y_stride + r_rel] = hsum256_ps_avx2(a1);
    if (cnt > 2) y_out[static_cast<int64_t>(2) * y_stride + r_rel] = hsum256_ps_avx2(a2);
    if (cnt > 3) y_out[static_cast<int64_t>(3) * y_stride + r_rel] = hsum256_ps_avx2(a3);
  }
  if (apply_relu2) {
    for (int t = 0; t < cnt; ++t) {
      float* yt = y_out + static_cast<int64_t>(t) * y_stride;
      int i = 0;
      for (; i + 7 < n_rows; i += 8) _mm256_storeu_ps(yt + i, clamped_relu2_avx2(_mm256_loadu_ps(yt + i), clamp_c));
      for (; i < n_rows; ++i) yt[i] = clamped_relu2_scalar(yt[i], clamp_c);
    }
  }
}

// Existing Pack #5C MXFP4 Row-Major AVX2 kernels
void mxfp4_gemm_rows_t1_avx2(const uint8_t* W, int row0, int n_rows, int K,
                             const float* x0, float* y_out, bool apply_relu2, float clamp_c) {
  const int nb32 = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);

  int r_rel = 0;
  for (; r_rel + 1 < n_rows; r_rel += 2) {
    const uint8_t* w0_row = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    const uint8_t* w1_row = w0_row + row_bytes;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < nb32; ++b) {
      const uint8_t* bp0 = w0_row + static_cast<int64_t>(b) * 17;
      const uint8_t* bp1 = w1_row + static_cast<int64_t>(b) * 17;
      if (b + 4 < nb32) {
        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 68), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 68), _MM_HINT_T0);
      }
      const float* xb = x0 + static_cast<int64_t>(b) * 32;
      const __m256 xv0 = _mm256_loadu_ps(xb + 0);
      const __m256 xv1 = _mm256_loadu_ps(xb + 8);
      const __m256 xv2 = _mm256_loadu_ps(xb + 16);
      const __m256 xv3 = _mm256_loadu_ps(xb + 24);
      {
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 1));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), xv0);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), xv1, s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), xv2, s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), xv3, s);
        acc0 = _mm256_fmadd_ps(s, _mm256_set1_ps(lut_sc[bp0[0]]), acc0);
      }
      {
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + 1));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), xv0);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), xv1, s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), xv2, s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), xv3, s);
        acc1 = _mm256_fmadd_ps(s, _mm256_set1_ps(lut_sc[bp1[0]]), acc1);
      }
    }
    y_out[r_rel + 0] = hsum256_ps_avx2(acc0);
    y_out[r_rel + 1] = hsum256_ps_avx2(acc1);
  }
  if (r_rel < n_rows) {
    const uint8_t* w0_row = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 acc0 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const uint8_t* bp0 = w0_row + static_cast<int64_t>(b) * 17;
      const float* xb = x0 + static_cast<int64_t>(b) * 32;
      const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 1));
      const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
      const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
      __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb + 0));
      s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), s);
      s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16), s);
      s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), s);
      acc0 = _mm256_fmadd_ps(s, _mm256_set1_ps(lut_sc[bp0[0]]), acc0);
    }
    y_out[r_rel] = hsum256_ps_avx2(acc0);
  }
  if (apply_relu2) {
    int i = 0;
    for (; i + 7 < n_rows; i += 8) _mm256_storeu_ps(y_out + i, clamped_relu2_avx2(_mm256_loadu_ps(y_out + i), clamp_c));
    for (; i < n_rows; ++i) y_out[i] = clamped_relu2_scalar(y_out[i], clamp_c);
  }
}

void mxfp4_gemm_rows_t4_avx2(const uint8_t* W, int row0, int n_rows, int K,
                             const float* const* x_ptrs, int cnt,
                             float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  const int nb32 = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const float* x0 = x_ptrs[0];
  const float* x1 = (cnt > 1) ? x_ptrs[1] : x0;
  const float* x2 = (cnt > 2) ? x_ptrs[2] : x0;
  const float* x3 = (cnt > 3) ? x_ptrs[3] : x0;

  for (int r_rel = 0; r_rel < n_rows; ++r_rel) {
    const uint8_t* w_row = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
      if (b + 4 < nb32) _mm_prefetch(reinterpret_cast<const char*>(bp + 68), _MM_HINT_T0);
      const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
      const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
      const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
      const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
      const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
      const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
      const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
      const __m256 vsc = _mm256_set1_ps(lut_sc[bp[0]]);
      const int64_t off = static_cast<int64_t>(b) * 32;
      auto do_x = [&](const float* x, __m256& a) {
        const float* xb = x + off;
        __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0));
        s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), s);
        s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), s);
        s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), s);
        a = _mm256_fmadd_ps(s, vsc, a);
      };
      do_x(x0, acc0);
      if (cnt > 1) do_x(x1, acc1);
      if (cnt > 2) do_x(x2, acc2);
      if (cnt > 3) do_x(x3, acc3);
    }
    y_out[static_cast<int64_t>(0) * y_stride + r_rel] = hsum256_ps_avx2(acc0);
    if (cnt > 1) y_out[static_cast<int64_t>(1) * y_stride + r_rel] = hsum256_ps_avx2(acc1);
    if (cnt > 2) y_out[static_cast<int64_t>(2) * y_stride + r_rel] = hsum256_ps_avx2(acc2);
    if (cnt > 3) y_out[static_cast<int64_t>(3) * y_stride + r_rel] = hsum256_ps_avx2(acc3);
  }
  if (apply_relu2) {
    for (int t = 0; t < cnt; ++t) {
      float* yt = y_out + static_cast<int64_t>(t) * y_stride;
      int i = 0;
      for (; i + 7 < n_rows; i += 8) _mm256_storeu_ps(yt + i, clamped_relu2_avx2(_mm256_loadu_ps(yt + i), clamp_c));
      for (; i < n_rows; ++i) yt[i] = clamped_relu2_scalar(yt[i], clamp_c);
    }
  }
}

// Pack #5J-A: Neuron-Major MXFP4 W_dn [eff_ff, D_lat] AVX2 sparse active-neuron scatter-accum:
//   - cn == 1: 4-neuron register-blocked outer-b accumulation (4x fewer L1 y-loads/stores, zero hsum!)
//   - cn > 1: hoists non-zero token compaction OUTSIDE the b-loop (ZERO branch mispredictions!)
void mxfp4_nm_accum_avx2(const uint8_t* W_nm, int D_lat,
                         const int32_t* act_idx, const float* act_hw, int n_act, int cn,
                         float* const* y_ptrs) {
  const int nb32 = D_lat >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);

  if (cn == 1) {
    float* y0 = y_ptrs[0];
    int a = 0;
    for (; a + 3 < n_act; a += 4) {
      const uint8_t* w0 = W_nm + static_cast<int64_t>(act_idx[a + 0]) * row_bytes;
      const uint8_t* w1 = W_nm + static_cast<int64_t>(act_idx[a + 1]) * row_bytes;
      const uint8_t* w2 = W_nm + static_cast<int64_t>(act_idx[a + 2]) * row_bytes;
      const uint8_t* w3 = W_nm + static_cast<int64_t>(act_idx[a + 3]) * row_bytes;
      if (a + 7 < n_act) {
        const uint8_t* n0 = W_nm + static_cast<int64_t>(act_idx[a + 4]) * row_bytes;
        const uint8_t* n1 = W_nm + static_cast<int64_t>(act_idx[a + 5]) * row_bytes;
        const uint8_t* n2 = W_nm + static_cast<int64_t>(act_idx[a + 6]) * row_bytes;
        const uint8_t* n3 = W_nm + static_cast<int64_t>(act_idx[a + 7]) * row_bytes;
        _mm_prefetch(reinterpret_cast<const char*>(n0), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(n1), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(n2), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(n3), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(n0 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(n1 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(n2 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(n3 + 64), _MM_HINT_T0);
      }
      const float h0 = act_hw[a + 0], h1 = act_hw[a + 1], h2 = act_hw[a + 2], h3 = act_hw[a + 3];
      for (int b = 0; b < nb32; ++b) {
        const int64_t boff = static_cast<int64_t>(b) * 17;
        if (b + 4 < nb32) {
          _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + 68), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + 68), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w2 + boff + 68), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w3 + boff + 68), _MM_HINT_T0);
        }
        float* yp = y0 + static_cast<int64_t>(b) * 32;
        __m256 yv0 = _mm256_loadu_ps(yp + 0);
        __m256 yv1 = _mm256_loadu_ps(yp + 8);
        __m256 yv2 = _mm256_loadu_ps(yp + 16);
        __m256 yv3 = _mm256_loadu_ps(yp + 24);
        auto acc_one = [&](const uint8_t* bp, float h) {
          const __m256 vhs = _mm256_set1_ps(h * lut_sc[bp[0]]);
          const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
          const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
          const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
          yv0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vhs, yv0);
          yv1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vhs, yv1);
          yv2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vhs, yv2);
          yv3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vhs, yv3);
        };
        acc_one(w0 + boff, h0);
        acc_one(w1 + boff, h1);
        acc_one(w2 + boff, h2);
        acc_one(w3 + boff, h3);
        _mm256_storeu_ps(yp + 0, yv0);
        _mm256_storeu_ps(yp + 8, yv1);
        _mm256_storeu_ps(yp + 16, yv2);
        _mm256_storeu_ps(yp + 24, yv3);
      }
    }
    for (; a < n_act; ++a) {
      const uint8_t* w_row = W_nm + static_cast<int64_t>(act_idx[a]) * row_bytes;
      const float h0 = act_hw[a];
      for (int b = 0; b < nb32; ++b) {
        const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
        const __m256 vhs = _mm256_set1_ps(h0 * lut_sc[bp[0]]);
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
        float* yp = y0 + static_cast<int64_t>(b) * 32;
        _mm256_storeu_ps(yp + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vhs, _mm256_loadu_ps(yp + 0)));
        _mm256_storeu_ps(yp + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vhs, _mm256_loadu_ps(yp + 8)));
        _mm256_storeu_ps(yp + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vhs, _mm256_loadu_ps(yp + 16)));
        _mm256_storeu_ps(yp + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vhs, _mm256_loadu_ps(yp + 24)));
      }
    }
    return;
  }

  float hs_buf[16];
  float* yp_buf[16];
  for (int a = 0; a < n_act; ++a) {
    const float* hw = act_hw + static_cast<int64_t>(a) * cn;
    const uint8_t* w_row = W_nm + static_cast<int64_t>(act_idx[a]) * row_bytes;
    if (a + 1 < n_act) {
      const uint8_t* nxt = W_nm + static_cast<int64_t>(act_idx[a + 1]) * row_bytes;
      for (int64_t p = 0; p < row_bytes && p < 512; p += 64) _mm_prefetch(reinterpret_cast<const char*>(nxt + p), _MM_HINT_T0);
    }
    if (cn <= 16) {
      int k_act = 0;
      for (int t = 0; t < cn; ++t) {
        if (hw[t] != 0.0f) {
          hs_buf[k_act] = hw[t];
          yp_buf[k_act] = y_ptrs[t];
          ++k_act;
        }
      }
      if (k_act == 0) continue;
      if (k_act == 1) {
        const float h0 = hs_buf[0];
        float* y0 = yp_buf[0];
        for (int b = 0; b < nb32; ++b) {
          const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
          const __m256 vhs = _mm256_set1_ps(h0 * lut_sc[bp[0]]);
          const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
          const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
          const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
          float* yp = y0 + static_cast<int64_t>(b) * 32;
          _mm256_storeu_ps(yp + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vhs, _mm256_loadu_ps(yp + 0)));
          _mm256_storeu_ps(yp + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vhs, _mm256_loadu_ps(yp + 8)));
          _mm256_storeu_ps(yp + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vhs, _mm256_loadu_ps(yp + 16)));
          _mm256_storeu_ps(yp + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vhs, _mm256_loadu_ps(yp + 24)));
        }
      } else if (k_act == 2) {
        const float h0 = hs_buf[0], h1 = hs_buf[1];
        float* y0 = yp_buf[0];
        float* y1 = yp_buf[1];
        for (int b = 0; b < nb32; ++b) {
          const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
          const float sc = lut_sc[bp[0]];
          const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
          const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
          const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
          const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
          const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
          const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
          const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
          const int64_t off = static_cast<int64_t>(b) * 32;
          const __m256 v0 = _mm256_set1_ps(h0 * sc), v1 = _mm256_set1_ps(h1 * sc);
          float* p0 = y0 + off; float* p1 = y1 + off;
          _mm256_storeu_ps(p0 + 0, _mm256_fmadd_ps(w0, v0, _mm256_loadu_ps(p0 + 0)));
          _mm256_storeu_ps(p0 + 8, _mm256_fmadd_ps(w1, v0, _mm256_loadu_ps(p0 + 8)));
          _mm256_storeu_ps(p0 + 16, _mm256_fmadd_ps(w2, v0, _mm256_loadu_ps(p0 + 16)));
          _mm256_storeu_ps(p0 + 24, _mm256_fmadd_ps(w3, v0, _mm256_loadu_ps(p0 + 24)));
          _mm256_storeu_ps(p1 + 0, _mm256_fmadd_ps(w0, v1, _mm256_loadu_ps(p1 + 0)));
          _mm256_storeu_ps(p1 + 8, _mm256_fmadd_ps(w1, v1, _mm256_loadu_ps(p1 + 8)));
          _mm256_storeu_ps(p1 + 16, _mm256_fmadd_ps(w2, v1, _mm256_loadu_ps(p1 + 16)));
          _mm256_storeu_ps(p1 + 24, _mm256_fmadd_ps(w3, v1, _mm256_loadu_ps(p1 + 24)));
        }
      } else {
        for (int b = 0; b < nb32; ++b) {
          const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
          const float sc = lut_sc[bp[0]];
          const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
          const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
          const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
          const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
          const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
          const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
          const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
          const int64_t off = static_cast<int64_t>(b) * 32;
          for (int k = 0; k < k_act; ++k) {
            const __m256 vhs = _mm256_set1_ps(hs_buf[k] * sc);
            float* yp = yp_buf[k] + off;
            _mm256_storeu_ps(yp + 0, _mm256_fmadd_ps(w0, vhs, _mm256_loadu_ps(yp + 0)));
            _mm256_storeu_ps(yp + 8, _mm256_fmadd_ps(w1, vhs, _mm256_loadu_ps(yp + 8)));
            _mm256_storeu_ps(yp + 16, _mm256_fmadd_ps(w2, vhs, _mm256_loadu_ps(yp + 16)));
            _mm256_storeu_ps(yp + 24, _mm256_fmadd_ps(w3, vhs, _mm256_loadu_ps(yp + 24)));
          }
        }
      }
    } else {
      for (int b = 0; b < nb32; ++b) {
        const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
        const float sc = lut_sc[bp[0]];
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f));
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        const int64_t off = static_cast<int64_t>(b) * 32;
        for (int t = 0; t < cn; ++t) {
          const float h = hw[t];
          if (h == 0.0f) continue;
          const __m256 vhs = _mm256_set1_ps(h * sc);
          float* yp = y_ptrs[t] + off;
          _mm256_storeu_ps(yp + 0, _mm256_fmadd_ps(w0, vhs, _mm256_loadu_ps(yp + 0)));
          _mm256_storeu_ps(yp + 8, _mm256_fmadd_ps(w1, vhs, _mm256_loadu_ps(yp + 8)));
          _mm256_storeu_ps(yp + 16, _mm256_fmadd_ps(w2, vhs, _mm256_loadu_ps(yp + 16)));
          _mm256_storeu_ps(yp + 24, _mm256_fmadd_ps(w3, vhs, _mm256_loadu_ps(yp + 24)));
        }
      }
    }
  }
}

void clamped_relu2_vec_avx2(const float* src, float* dst, int n, float clamp_c) {
  int i = 0;
  for (; i + 7 < n; i += 8) _mm256_storeu_ps(dst + i, clamped_relu2_avx2(_mm256_loadu_ps(src + i), clamp_c));
  for (; i < n; ++i) dst[i] = clamped_relu2_scalar(src[i], clamp_c);
}

// Pack #5J-B: 0-ULP Q2opt_g128 AVX2 dot product (single & dual-row for 2x ILP & half qx loads!)
float q2opt_dot_q8_avx2(const uint8_t* w_row, const Q8Data32* qx, const float* sx, int K) {
  const int nb128 = K >> 7;
  const __m256i sh_0246 = _mm256_setr_epi64x(0, 2, 4, 6);
  const __m256i m03 = _mm256_set1_epi8(0x03);
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-10, -3, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc = _mm256_setzero_ps();

  for (int b = 0; b < nb128; ++b) {
    const uint8_t* blk = w_row + static_cast<int64_t>(b) * 34;
    if (b + 2 < nb128) _mm_prefetch(reinterpret_cast<const char*>(blk + 68), _MM_HINT_T0);
    const float d = f16_ptr_to_f32_avx2(blk);
    const uint8_t* pay = blk + 2;
    for (int s = 0; s < 4; ++s) {
      int64_t w8 = 0;
      std::memcpy(&w8, pay + s * 8, 8);
      const __m256i raw = _mm256_set1_epi64x(w8);
      const __m256i idx = _mm256_and_si256(_mm256_srlv_epi64(raw, sh_0246), m03);
      const __m256i w32 = _mm256_shuffle_epi8(lut, idx);
      const int sb = b * 4 + s;
      const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[sb].q));
      const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[sb].a));
      const __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(w32, qv)), ones16);
      acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(d * sx[sb]), acc);
    }
  }
  return hsum256_ps_avx2(acc);
}

void q2opt_dot_q8_multi_avx2(const uint8_t* w_row, const Q8Data32* const* qx_ptrs,
                             const float* const* sx_ptrs, int cnt, int K, float* out) {
  const int nb128 = K >> 7;
  const __m256i sh_0246 = _mm256_setr_epi64x(0, 2, 4, 6);
  const __m256i m03 = _mm256_set1_epi8(0x03);
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-10, -3, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};

  for (int b = 0; b < nb128; ++b) {
    const uint8_t* blk = w_row + static_cast<int64_t>(b) * 34;
    if (b + 2 < nb128) _mm_prefetch(reinterpret_cast<const char*>(blk + 68), _MM_HINT_T0);
    const float d = f16_ptr_to_f32_avx2(blk);
    const uint8_t* pay = blk + 2;
    for (int s = 0; s < 4; ++s) {
      int64_t w8 = 0;
      std::memcpy(&w8, pay + s * 8, 8);
      const __m256i raw = _mm256_set1_epi64x(w8);
      const __m256i w32 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi64(raw, sh_0246), m03));
      const int sb = b * 4 + s;
      for (int t = 0; t < cnt; ++t) {
        const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_ptrs[t][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_ptrs[t][sb].a));
        const __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(w32, qv)), ones16);
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(d * sx_ptrs[t][sb]), acc[t]);
      }
    }
  }
  for (int t = 0; t < cnt; ++t) out[t] = hsum256_ps_avx2(acc[t]);
}

void q2opt_dot_q8_2rows_avx2(const uint8_t* w0, const uint8_t* w1,
                             const Q8Data32* qx, const float* sx, int K, float& o0, float& o1) {
  const int nb128 = K >> 7;
  const __m256i sh_0246 = _mm256_setr_epi64x(0, 2, 4, 6);
  const __m256i m03 = _mm256_set1_epi8(0x03);
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-10, -3, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();

  for (int b = 0; b < nb128; ++b) {
    const uint8_t* b0 = w0 + static_cast<int64_t>(b) * 34;
    const uint8_t* b1 = w1 + static_cast<int64_t>(b) * 34;
    if (b + 2 < nb128) {
      _mm_prefetch(reinterpret_cast<const char*>(b0 + 68), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(b1 + 68), _MM_HINT_T0);
    }
    const float d0 = f16_ptr_to_f32_avx2(b0);
    const float d1 = f16_ptr_to_f32_avx2(b1);
    for (int s = 0; s < 4; ++s) {
      int64_t r0 = 0, r1 = 0;
      std::memcpy(&r0, b0 + 2 + s * 8, 8);
      std::memcpy(&r1, b1 + 2 + s * 8, 8);
      const __m256i w32_0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(r0), sh_0246), m03));
      const __m256i w32_1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(r1), sh_0246), m03));
      const int sb = b * 4 + s;
      const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[sb].q));
      const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[sb].a));
      const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(w32_0, qv)), ones16);
      const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(w32_1, qv)), ones16);
      a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx[sb]), a0);
      a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx[sb]), a1);
    }
  }
  o0 = hsum256_ps_avx2(a0);
  o1 = hsum256_ps_avx2(a1);
}

// Pack #5J-B: 0-ULP Canonical VTQ 1.0 (T2..T5) AVX2 block decoder (exact parity with vtq.h & ds41_cpu_moe.cpp!)
template <int B>
inline __m256i vtq_unpack4_b_avx2(__m256i x) {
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

inline __m256i vtq_lut_b2_avx2(__m256i u, __m256i sb0, __m256i sb1, bool step0) {
  const __m256i tab = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqTab.b2));
  __m256i idx = _mm256_and_si256(u, _mm256_set1_epi8(0x03));
  if (!step0) {
    idx = _mm256_or_si256(idx, _mm256_or_si256(_mm256_and_si256(sb0, _mm256_set1_epi8(4)),
                                               _mm256_and_si256(sb1, _mm256_set1_epi8(8))));
  }
  return _mm256_shuffle_epi8(tab, idx);
}

inline __m256i vtq_lut_b3_avx2(__m256i u, __m256i sb0, __m256i sb1, bool step0) {
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqTab.b3_s01));
  __m256i idx = _mm256_and_si256(u, _mm256_set1_epi8(0x07));
  if (step0) return _mm256_shuffle_epi8(t01, idx);
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqTab.b3_s23));
  idx = _mm256_or_si256(idx, _mm256_and_si256(sb0, _mm256_set1_epi8(8)));
  return _mm256_blendv_epi8(_mm256_shuffle_epi8(t01, idx), _mm256_shuffle_epi8(t23, idx), sb1);
}

inline __m256i vtq_lut_b4_avx2(__m256i u, __m256i sb0, __m256i sb1, bool step0) {
  const __m256i idx = _mm256_and_si256(u, _mm256_set1_epi8(0x0F));
  const __m256i v0 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqTab.b4[0])), idx);
  if (step0) return v0;
  const __m256i v1 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqTab.b4[1])), idx);
  const __m256i v2 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqTab.b4[2])), idx);
  const __m256i v3 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqTab.b4[3])), idx);
  return _mm256_blendv_epi8(_mm256_blendv_epi8(v0, v1, sb0), _mm256_blendv_epi8(v2, v3, sb0), sb1);
}

inline __m256i vtq_lut_b5_avx2(__m256i u, __m256i sb0, __m256i sb1, bool step0) {
  const __m256i idx5 = _mm256_and_si256(u, _mm256_set1_epi8(0x1F));
  const __m256i bit4_to_7 = _mm256_slli_epi16(_mm256_and_si256(idx5, _mm256_set1_epi8(0x10)), 3);
  const __m256i ilo = _mm256_or_si256(idx5, bit4_to_7);
  const __m256i ihi = _mm256_xor_si256(ilo, _mm256_set1_epi8(static_cast<char>(0x80)));
  auto lkp = [&](int s) {
    return _mm256_or_si256(
        _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqTab.b5[s][0])), ilo),
        _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqTab.b5[s][1])), ihi));
  };
  const __m256i v0 = lkp(0);
  if (step0) return v0;
  return _mm256_blendv_epi8(_mm256_blendv_epi8(v0, lkp(1), sb0), _mm256_blendv_epi8(lkp(2), lkp(3), sb0), sb1);
}

template <int TYPE>
inline void vtq_decode_blk_i8_avx2(const uint8_t* blk, __m256i (&qs)[4]) {
  const uint8_t* pay = blk + 2;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i one64 = _mm256_set1_epi64x(1LL);
  __m256i sb0 = zero, sb1 = zero;

  __m256i lo_all = zero, hi16_all = zero, hi32_all = zero;
  __m128i w32_st[4] = {};
  if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
    lo_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
    lo_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
    hi16_all = _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pay + 32)));
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
    lo_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
    hi32_all = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pay + 32)));
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
    lo_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
    hi32_all = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pay + 32)));
    hi16_all = _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pay + 48)));
  } else {
    const __m256i p01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
    const __m256i p23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay + 32));
    const __m256i t01 = _mm256_unpacklo_epi32(p01, p23);
    const __m256i t23 = _mm256_unpackhi_epi32(p01, p23);
    const __m128i r0 = _mm256_castsi256_si128(t01), r1 = _mm256_extracti128_si256(t01, 1);
    const __m128i r2 = _mm256_castsi256_si128(t23), r3 = _mm256_extracti128_si256(t23, 1);
    w32_st[0] = _mm_unpacklo_epi32(r0, r1);
    w32_st[1] = _mm_unpackhi_epi32(r0, r1);
    w32_st[2] = _mm_unpacklo_epi32(r2, r3);
    w32_st[3] = _mm_unpackhi_epi32(r2, r3);
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T5) {
      hi32_all = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pay + 64)));
    }
  }
  (void)lo_all; (void)hi16_all; (void)hi32_all; (void)w32_st;

  constexpr int kBaseB = (TYPE == vx::quant::vtq::kVTQ_T2 || TYPE == vx::quant::vtq::kVTQ_T2P5) ? 2
                       : (TYPE == vx::quant::vtq::kVTQ_T3 || TYPE == vx::quant::vtq::kVTQ_T3P5) ? 3
                       : (TYPE == vx::quant::vtq::kVTQ_T4)                                      ? 4 : 5;
  constexpr int kHiShift = 1 + 4 * kBaseB;
  constexpr uint64_t kU7HiMask = ((1ull << kBaseB) - 2ull) << 56;

  auto do_st = [&](auto st_c) {
    constexpr int ST = decltype(st_c)::value;
    __m256i vw;
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
      const __m256i lo_cur = (ST == 0) ? lo_all : _mm256_srli_epi64(lo_all, 16 * ST);
      vw = _mm256_and_si256(lo_cur, _mm256_set1_epi64x(0xFFFFLL));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      const __m256i lo_cur = (ST == 0) ? lo_all : _mm256_srli_epi64(lo_all, 16 * ST);
      const __m256i hi_s = _mm256_slli_epi64(hi16_all, 16 - 4 * ST);
      vw = _mm256_or_si256(_mm256_and_si256(lo_cur, _mm256_set1_epi64x(0xFFFFLL)),
                           _mm256_and_si256(hi_s, _mm256_set1_epi64x(0xF0000LL)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
      const __m256i lo_cur = (ST == 0) ? lo_all : _mm256_srli_epi64(lo_all, 16 * ST);
      __m256i hi_s;
      if constexpr (ST == 0) hi_s = _mm256_slli_epi64(hi32_all, 16);
      else if constexpr (ST == 1) hi_s = _mm256_slli_epi64(hi32_all, 8);
      else if constexpr (ST == 2) hi_s = hi32_all;
      else hi_s = _mm256_srli_epi64(hi32_all, 8);
      vw = _mm256_or_si256(_mm256_and_si256(lo_cur, _mm256_set1_epi64x(0xFFFFLL)),
                           _mm256_and_si256(hi_s, _mm256_set1_epi64x(0xFF0000LL)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      const __m256i lo_cur = (ST == 0) ? lo_all : _mm256_srli_epi64(lo_all, 16 * ST);
      __m256i mid_s;
      if constexpr (ST == 0) mid_s = _mm256_slli_epi64(hi32_all, 16);
      else if constexpr (ST == 1) mid_s = _mm256_slli_epi64(hi32_all, 8);
      else if constexpr (ST == 2) mid_s = hi32_all;
      else mid_s = _mm256_srli_epi64(hi32_all, 8);
      const __m256i hi_s = _mm256_slli_epi64(hi16_all, 24 - 4 * ST);
      vw = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(lo_cur, _mm256_set1_epi64x(0xFFFFLL)),
                                           _mm256_and_si256(mid_s, _mm256_set1_epi64x(0xFF0000LL))),
                           _mm256_and_si256(hi_s, _mm256_set1_epi64x(0xF000000LL)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) {
      vw = _mm256_cvtepu32_epi64(w32_st[ST]);
    } else {
      const __m256i hi_s = _mm256_slli_epi64(hi32_all, 32 - 8 * ST);
      vw = _mm256_or_si256(_mm256_cvtepu32_epi64(w32_st[ST]),
                           _mm256_and_si256(hi_s, _mm256_set1_epi64x(static_cast<long long>(0xFF00000000ULL))));
    }

    const __m256i vinv = _mm256_sub_epi64(zero, _mm256_and_si256(vw, one64));
    const __m256i vsign8 = _mm256_or_si256(vinv, _mm256_set1_epi8(1));
    const __m256i vn = _mm256_xor_si256(vw, vinv);
    const __m256i vlo = _mm256_srli_epi64(vn, 1);
    const __m256i vhi = _mm256_slli_epi64(_mm256_srli_epi64(vn, kHiShift), 32);
    __m256i u_vec = vtq_unpack4_b_avx2<kBaseB>(_mm256_blend_epi32(vlo, vhi, 0xAA));

    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      const __m256i h4 = _mm256_and_si256(_mm256_srli_epi32(vn, 16), _mm256_set1_epi32(0xF));
      const __m256i hb = _mm256_slli_epi32(
          _mm256_and_si256(_mm256_mullo_epi32(h4, _mm256_set1_epi32(0x00204081)), _mm256_set1_epi32(0x01010101)), 2);
      u_vec = _mm256_or_si256(u_vec, _mm256_and_si256(hb, _mm256_set1_epi64x(0x0000000004040404LL)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      const __m256i h4 = _mm256_and_si256(_mm256_srli_epi32(vn, 24), _mm256_set1_epi32(0xF));
      const __m256i hb = _mm256_slli_epi32(
          _mm256_and_si256(_mm256_mullo_epi32(h4, _mm256_set1_epi32(0x00204081)), _mm256_set1_epi32(0x01010101)), 3);
      u_vec = _mm256_or_si256(u_vec, _mm256_and_si256(hb, _mm256_set1_epi64x(0x0000000008080808LL)));
    }

    const __m256i u7_hi = _mm256_and_si256(_mm256_slli_epi64(u_vec, 1),
                                           _mm256_set1_epi64x(static_cast<long long>(kU7HiMask)));
    const __m256i u_base = _mm256_or_si256(_mm256_and_si256(u_vec, _mm256_set1_epi64x(0x00FFFFFFFFFFFFFFLL)), u7_hi);
    const __m256i b0 = _mm256_and_si256(u_base, _mm256_set1_epi64x(0x0001010101010101LL));
    const __m256i par = _mm256_and_si256(_mm256_slli_epi64(_mm256_sad_epu8(b0, zero), 56),
                                         _mm256_set1_epi64x(0x0100000000000000LL));
    u_vec = _mm256_or_si256(u_base, par);

    constexpr bool step0 = (ST == 0);
    __m256i s_even;
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) s_even = vtq_lut_b2_avx2(u_vec, sb0, sb1, step0);
    else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5)
      s_even = _mm256_blend_epi32(vtq_lut_b3_avx2(u_vec, sb0, sb1, step0), vtq_lut_b2_avx2(u_vec, sb0, sb1, step0), 0xAA);
    else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) s_even = vtq_lut_b3_avx2(u_vec, sb0, sb1, step0);
    else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5)
      s_even = _mm256_blend_epi32(vtq_lut_b4_avx2(u_vec, sb0, sb1, step0), vtq_lut_b3_avx2(u_vec, sb0, sb1, step0), 0xAA);
    else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) s_even = vtq_lut_b4_avx2(u_vec, sb0, sb1, step0);
    else s_even = vtq_lut_b5_avx2(u_vec, sb0, sb1, step0);

    qs[ST] = _mm256_sign_epi8(s_even, vsign8);
    if constexpr (ST < 3) {
      const __m256i u_raw = _mm256_xor_si256(u_vec, vinv);
      sb0 = _mm256_sub_epi64(zero, _mm256_and_si256(u_raw, one64));
      sb1 = _mm256_sub_epi64(zero, _mm256_and_si256(_mm256_srli_epi64(u_raw, 8), one64));
    }
  };
  do_st(std::integral_constant<int, 0>{});
  do_st(std::integral_constant<int, 1>{});
  do_st(std::integral_constant<int, 2>{});
  do_st(std::integral_constant<int, 3>{});
}

template <int TYPE>
void vtq_gemm_rows_q8_avx2(const uint8_t* W, int row0, int n_rows, int K,
                           const Q8Data32* const* q_ptrs, const float* const* s_ptrs, int cnt,
                           float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  constexpr int64_t kBB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int nb128 = K >> 7;
  const int64_t row_bytes = static_cast<int64_t>(nb128) * kBB;
  const __m256i ones16 = _mm256_set1_epi16(1);

  int r_rel = 0;
  for (; r_rel + 1 < n_rows; r_rel += 2) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    const uint8_t* wr1 = wr0 + row_bytes;
    __m256 a0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 a1[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < nb128; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * kBB;
      if (b + 2 < nb128) {
        _mm_prefetch(reinterpret_cast<const char*>(wr0 + boff + 2 * kBB), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(wr1 + boff + 2 * kBB), _MM_HINT_T0);
      }
      const float d0 = 0.5f * f16_ptr_to_f32_avx2(wr0 + boff);
      const float d1 = 0.5f * f16_ptr_to_f32_avx2(wr1 + boff);
      __m256i q0[4], q1[4];
      vtq_decode_blk_i8_avx2<TYPE>(wr0 + boff, q0);
      vtq_decode_blk_i8_avx2<TYPE>(wr1 + boff, q1);
      for (int st = 0; st < 4; ++st) {
        const int sb = b * 4 + st;
        for (int t = 0; t < cnt; ++t) {
          const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
          const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
          const float sx = s_ptrs[t][sb];
          const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(q0[st], qv)), ones16);
          const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(q1[st], qv)), ones16);
          a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), a0[t]);
          a1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), a1[t]);
        }
      }
    }
    for (int t = 0; t < cnt; ++t) {
      y_out[static_cast<int64_t>(t) * y_stride + r_rel + 0] = hsum256_ps_avx2(a0[t]);
      y_out[static_cast<int64_t>(t) * y_stride + r_rel + 1] = hsum256_ps_avx2(a1[t]);
    }
  }
  if (r_rel < n_rows) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 a0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < nb128; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * kBB;
      const float d0 = 0.5f * f16_ptr_to_f32_avx2(wr0 + boff);
      __m256i q0[4];
      vtq_decode_blk_i8_avx2<TYPE>(wr0 + boff, q0);
      for (int st = 0; st < 4; ++st) {
        const int sb = b * 4 + st;
        for (int t = 0; t < cnt; ++t) {
          const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q));
          const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].a));
          const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(q0[st], qv)), ones16);
          a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * s_ptrs[t][sb]), a0[t]);
        }
      }
    }
    for (int t = 0; t < cnt; ++t) y_out[static_cast<int64_t>(t) * y_stride + r_rel] = hsum256_ps_avx2(a0[t]);
  }
  if (apply_relu2) {
    for (int t = 0; t < cnt; ++t) {
      float* yt = y_out + static_cast<int64_t>(t) * y_stride;
      int i = 0;
      for (; i + 7 < n_rows; i += 8) _mm256_storeu_ps(yt + i, clamped_relu2_avx2(_mm256_loadu_ps(yt + i), clamp_c));
      for (; i < n_rows; ++i) yt[i] = clamped_relu2_scalar(yt[i], clamp_c);
    }
  }
}

template <int TYPE>
void vtq_gemm_rows_q14_avx2(const uint8_t* W, int row0, int n_rows, int K,
                            const Q14Split32* const* q_ptrs, const float* const* s_ptrs, int cnt,
                            float* y_out, int y_stride) {
  constexpr int64_t kBB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int nb128 = K >> 7;
  const int64_t row_bytes = static_cast<int64_t>(nb128) * kBB;
  const __m256i ones16 = _mm256_set1_epi16(1);

  int r_rel = 0;
  for (; r_rel + 1 < n_rows; r_rel += 2) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    const uint8_t* wr1 = wr0 + row_bytes;
    __m256 a0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 a1[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < nb128; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * kBB;
      if (b + 2 < nb128) {
        _mm_prefetch(reinterpret_cast<const char*>(wr0 + boff + 2 * kBB), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(wr1 + boff + 2 * kBB), _MM_HINT_T0);
      }
      const float d0 = 0.5f * f16_ptr_to_f32_avx2(wr0 + boff);
      const float d1 = 0.5f * f16_ptr_to_f32_avx2(wr1 + boff);
      __m256i q0[4], q1[4];
      vtq_decode_blk_i8_avx2<TYPE>(wr0 + boff, q0);
      vtq_decode_blk_i8_avx2<TYPE>(wr1 + boff, q1);
      for (int st = 0; st < 4; ++st) {
        const int sb = b * 4 + st;
        for (int t = 0; t < cnt; ++t) {
          const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
          const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
          const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
          const float sx = s_ptrs[t][sb];
          const __m256i ws0 = _mm256_sign_epi8(q0[st], qsgn);
          const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), ones16);
          const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
          a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(ph0, 7), pl0)),
                                  _mm256_set1_ps(d0 * sx), a0[t]);
          const __m256i ws1 = _mm256_sign_epi8(q1[st], qsgn);
          const __m256i ph1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws1), ones16);
          const __m256i pl1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws1), ones16);
          a1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(ph1, 7), pl1)),
                                  _mm256_set1_ps(d1 * sx), a1[t]);
        }
      }
    }
    for (int t = 0; t < cnt; ++t) {
      y_out[static_cast<int64_t>(t) * y_stride + r_rel + 0] = hsum256_ps_avx2(a0[t]);
      y_out[static_cast<int64_t>(t) * y_stride + r_rel + 1] = hsum256_ps_avx2(a1[t]);
    }
  }
  if (r_rel < n_rows) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 a0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < nb128; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * kBB;
      const float d0 = 0.5f * f16_ptr_to_f32_avx2(wr0 + boff);
      __m256i q0[4];
      vtq_decode_blk_i8_avx2<TYPE>(wr0 + boff, q0);
      for (int st = 0; st < 4; ++st) {
        const int sb = b * 4 + st;
        for (int t = 0; t < cnt; ++t) {
          const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
          const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
          const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
          const __m256i ws0 = _mm256_sign_epi8(q0[st], qsgn);
          const __m256i ph0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, ws0), ones16);
          const __m256i pl0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ws0), ones16);
          a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(ph0, 7), pl0)),
                                  _mm256_set1_ps(d0 * s_ptrs[t][sb]), a0[t]);
        }
      }
    }
    for (int t = 0; t < cnt; ++t) y_out[static_cast<int64_t>(t) * y_stride + r_rel] = hsum256_ps_avx2(a0[t]);
  }
}

void axpy_avx2(float* dst, const float* src, float w, int n) {
  const __m256 vw = _mm256_set1_ps(w);
  int i = 0;
  for (; i + 7 < n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
  }
  for (; i < n; ++i) dst[i] = std::fmaf(w, src[i], dst[i]);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

// =================================================================================================
// AVX-512F + BW + VL Kernels (16-wide ZMM FP32 FMA for MXFP4 Row T=2..4 & MXFP4 Neuron-Major W_dn!)
// =================================================================================================
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c,avx512f,avx512bw,avx512vl")
#endif

inline float hsum512_ps_avx512(__m512 v) {
  const __m256 lo256 = _mm512_castps512_ps256(v);
  const __m256 hi256 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
  const __m256 s256 = _mm256_add_ps(lo256, hi256);
  const __m128 lo = _mm256_castps256_ps128(s256);
  const __m128 hi = _mm256_extractf128_ps(s256, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
  return _mm_cvtss_f32(s);
}

inline __m512 clamped_relu2_avx512(__m512 x, float clamp_c) {
  const __m512 zero = _mm512_setzero_ps();
  const __m512 pos = _mm512_max_ps(x, zero);
  if (clamp_c <= 0.0f) return _mm512_mul_ps(pos, pos);
  const __m512 v_c = _mm512_set1_ps(clamp_c);
  const __m512 v_invc = _mm512_set1_ps(1.0f / clamp_c);
  const __m512 z = _mm512_min_ps(_mm512_mul_ps(pos, v_invc), _mm512_set1_ps(9.0f));
  const __m512 zq = _mm512_mul_ps(z, _mm512_set1_ps(0.25f));
  const __m512 z2 = _mm512_mul_ps(zq, zq);
  __m512 num = _mm512_fmadd_ps(z2, _mm512_add_ps(_mm512_set1_ps(378.0f), z2), _mm512_set1_ps(17325.0f));
  num = _mm512_mul_ps(zq, _mm512_fmadd_ps(z2, num, _mm512_set1_ps(135135.0f)));
  __m512 den = _mm512_fmadd_ps(
      z2, _mm512_fmadd_ps(z2, _mm512_set1_ps(28.0f), _mm512_set1_ps(3150.0f)), _mm512_set1_ps(62370.0f));
  den = _mm512_fmadd_ps(z2, den, _mm512_set1_ps(135135.0f));
  __m512 t = _mm512_div_ps(num, den);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 two = _mm512_set1_ps(2.0f);
  t = _mm512_div_ps(_mm512_mul_ps(two, t), _mm512_fmadd_ps(t, t, one));
  t = _mm512_div_ps(_mm512_mul_ps(two, t), _mm512_fmadd_ps(t, t, one));
  const __m512 y = _mm512_mul_ps(v_c, t);
  return _mm512_mul_ps(y, y);
}

void mxfp4_gemm_rows_t4_avx512(const uint8_t* W, int row0, int n_rows, int K,
                               const float* const* x_ptrs, int cnt,
                               float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  const int nb32 = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);

  const float* x0 = x_ptrs[0];
  const float* x1 = (cnt > 1) ? x_ptrs[1] : x0;
  const float* x2 = (cnt > 2) ? x_ptrs[2] : x0;
  const float* x3 = (cnt > 3) ? x_ptrs[3] : x0;

  int r_rel = 0;
  for (; r_rel + 1 < n_rows; r_rel += 2) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    const uint8_t* wr1 = wr0 + row_bytes;
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * 17;
      if (b + 4 < nb32) {
        _mm_prefetch(reinterpret_cast<const char*>(wr0 + boff + 68), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(wr1 + boff + 68), _MM_HINT_T0);
      }
      const int64_t off = static_cast<int64_t>(b) * 32;
      const __m512 x0a = _mm512_loadu_ps(x0 + off), x0b = _mm512_loadu_ps(x0 + off + 16);
      const __m512 x1a = (cnt > 1) ? _mm512_loadu_ps(x1 + off) : x0a;
      const __m512 x1b = (cnt > 1) ? _mm512_loadu_ps(x1 + off + 16) : x0b;
      const __m512 x2a = (cnt > 2) ? _mm512_loadu_ps(x2 + off) : x0a;
      const __m512 x2b = (cnt > 2) ? _mm512_loadu_ps(x2 + off + 16) : x0b;
      const __m512 x3a = (cnt > 3) ? _mm512_loadu_ps(x3 + off) : x0a;
      const __m512 x3b = (cnt > 3) ? _mm512_loadu_ps(x3 + off + 16) : x0b;
      {
        const uint8_t* bp = wr0 + boff;
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
        const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
        const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
        const __m512 vsc = _mm512_set1_ps(lut_sc[bp[0]]);
        a00 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, x0b, _mm512_mul_ps(w0, x0a)), vsc, a00);
        if (cnt > 1) a01 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, x1b, _mm512_mul_ps(w0, x1a)), vsc, a01);
        if (cnt > 2) a02 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, x2b, _mm512_mul_ps(w0, x2a)), vsc, a02);
        if (cnt > 3) a03 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, x3b, _mm512_mul_ps(w0, x3a)), vsc, a03);
      }
      {
        const uint8_t* bp = wr1 + boff;
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
        const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
        const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
        const __m512 vsc = _mm512_set1_ps(lut_sc[bp[0]]);
        a10 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, x0b, _mm512_mul_ps(w0, x0a)), vsc, a10);
        if (cnt > 1) a11 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, x1b, _mm512_mul_ps(w0, x1a)), vsc, a11);
        if (cnt > 2) a12 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, x2b, _mm512_mul_ps(w0, x2a)), vsc, a12);
        if (cnt > 3) a13 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, x3b, _mm512_mul_ps(w0, x3a)), vsc, a13);
      }
    }
    y_out[static_cast<int64_t>(0) * y_stride + r_rel + 0] = hsum512_ps_avx512(a00);
    y_out[static_cast<int64_t>(0) * y_stride + r_rel + 1] = hsum512_ps_avx512(a10);
    if (cnt > 1) {
      y_out[static_cast<int64_t>(1) * y_stride + r_rel + 0] = hsum512_ps_avx512(a01);
      y_out[static_cast<int64_t>(1) * y_stride + r_rel + 1] = hsum512_ps_avx512(a11);
    }
    if (cnt > 2) {
      y_out[static_cast<int64_t>(2) * y_stride + r_rel + 0] = hsum512_ps_avx512(a02);
      y_out[static_cast<int64_t>(2) * y_stride + r_rel + 1] = hsum512_ps_avx512(a12);
    }
    if (cnt > 3) {
      y_out[static_cast<int64_t>(3) * y_stride + r_rel + 0] = hsum512_ps_avx512(a03);
      y_out[static_cast<int64_t>(3) * y_stride + r_rel + 1] = hsum512_ps_avx512(a13);
    }
  }
  if (r_rel < n_rows) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const uint8_t* bp = wr0 + static_cast<int64_t>(b) * 17;
      const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
      const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
      const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
      const __m512 vsc = _mm512_set1_ps(lut_sc[bp[0]]);
      const int64_t off = static_cast<int64_t>(b) * 32;
      a0 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, _mm512_loadu_ps(x0 + off + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(x0 + off))), vsc, a0);
      if (cnt > 1) a1 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, _mm512_loadu_ps(x1 + off + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(x1 + off))), vsc, a1);
      if (cnt > 2) a2 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, _mm512_loadu_ps(x2 + off + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(x2 + off))), vsc, a2);
      if (cnt > 3) a3 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1, _mm512_loadu_ps(x3 + off + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(x3 + off))), vsc, a3);
    }
    y_out[static_cast<int64_t>(0) * y_stride + r_rel] = hsum512_ps_avx512(a0);
    if (cnt > 1) y_out[static_cast<int64_t>(1) * y_stride + r_rel] = hsum512_ps_avx512(a1);
    if (cnt > 2) y_out[static_cast<int64_t>(2) * y_stride + r_rel] = hsum512_ps_avx512(a2);
    if (cnt > 3) y_out[static_cast<int64_t>(3) * y_stride + r_rel] = hsum512_ps_avx512(a3);
  }
  if (apply_relu2) {
    for (int t = 0; t < cnt; ++t) {
      float* yt = y_out + static_cast<int64_t>(t) * y_stride;
      int i = 0;
      for (; i + 15 < n_rows; i += 16) _mm512_storeu_ps(yt + i, clamped_relu2_avx512(_mm512_loadu_ps(yt + i), clamp_c));
      for (; i < n_rows; ++i) yt[i] = clamped_relu2_scalar(yt[i], clamp_c);
    }
  }
}

// Pack #5J-A: 16-wide ZMM Neuron-Major MXFP4 W_dn [eff_ff, D_lat] sparse active-neuron scatter-accum:
//   - cn == 1: 4-neuron register-blocked outer-b accumulation (4x fewer L1 y-loads/stores, zero hsum!)
//   - cn > 1: hoists non-zero token compaction OUTSIDE the b-loop (ZERO branch mispredictions!)
void mxfp4_nm_accum_avx512(const uint8_t* W_nm, int D_lat,
                           const int32_t* act_idx, const float* act_hw, int n_act, int cn,
                           float* const* y_ptrs) {
  const int nb32 = D_lat >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);

  if (cn == 1) {
    float* y0 = y_ptrs[0];
    int a = 0;
    for (; a + 3 < n_act; a += 4) {
      const uint8_t* w0 = W_nm + static_cast<int64_t>(act_idx[a + 0]) * row_bytes;
      const uint8_t* w1 = W_nm + static_cast<int64_t>(act_idx[a + 1]) * row_bytes;
      const uint8_t* w2 = W_nm + static_cast<int64_t>(act_idx[a + 2]) * row_bytes;
      const uint8_t* w3 = W_nm + static_cast<int64_t>(act_idx[a + 3]) * row_bytes;
      const float h0 = act_hw[a + 0], h1 = act_hw[a + 1], h2 = act_hw[a + 2], h3 = act_hw[a + 3];
      for (int b = 0; b < nb32; ++b) {
        const int64_t boff = static_cast<int64_t>(b) * 17;
        if (b + 4 < nb32) {
          _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + 68), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + 68), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w2 + boff + 68), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w3 + boff + 68), _MM_HINT_T0);
        }
        float* yp = y0 + static_cast<int64_t>(b) * 32;
        __m512 yv0 = _mm512_loadu_ps(yp + 0);
        __m512 yv1 = _mm512_loadu_ps(yp + 16);
        auto acc_one = [&](const uint8_t* bp, float h) {
          const __m512 vhs = _mm512_set1_ps(h * lut_sc[bp[0]]);
          const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
          const __m512 ww0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
          const __m512 ww1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
          yv0 = _mm512_fmadd_ps(ww0, vhs, yv0);
          yv1 = _mm512_fmadd_ps(ww1, vhs, yv1);
        };
        acc_one(w0 + boff, h0);
        acc_one(w1 + boff, h1);
        acc_one(w2 + boff, h2);
        acc_one(w3 + boff, h3);
        _mm512_storeu_ps(yp + 0, yv0);
        _mm512_storeu_ps(yp + 16, yv1);
      }
    }
    for (; a < n_act; ++a) {
      const uint8_t* w_row = W_nm + static_cast<int64_t>(act_idx[a]) * row_bytes;
      const float h0 = act_hw[a];
      for (int b = 0; b < nb32; ++b) {
        const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
        const __m512 vhs = _mm512_set1_ps(h0 * lut_sc[bp[0]]);
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
        const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
        const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
        float* yp = y0 + static_cast<int64_t>(b) * 32;
        _mm512_storeu_ps(yp + 0, _mm512_fmadd_ps(w0, vhs, _mm512_loadu_ps(yp + 0)));
        _mm512_storeu_ps(yp + 16, _mm512_fmadd_ps(w1, vhs, _mm512_loadu_ps(yp + 16)));
      }
    }
    return;
  }

  if (cn >= 2 && cn <= 4) {
    auto run_cn = [&](auto cn_tag) {
      constexpr int CN = decltype(cn_tag)::value;
      float* y0 = y_ptrs[0];
      float* y1 = y_ptrs[1];
      float* y2 = (CN >= 3) ? y_ptrs[2] : nullptr;
      float* y3 = (CN >= 4) ? y_ptrs[3] : nullptr;
      int a = 0;
      for (; a + 3 < n_act; a += 4) {
        const uint8_t* w0 = W_nm + static_cast<int64_t>(act_idx[a + 0]) * row_bytes;
        const uint8_t* w1 = W_nm + static_cast<int64_t>(act_idx[a + 1]) * row_bytes;
        const uint8_t* w2 = W_nm + static_cast<int64_t>(act_idx[a + 2]) * row_bytes;
        const uint8_t* w3 = W_nm + static_cast<int64_t>(act_idx[a + 3]) * row_bytes;
        const float* hw0 = act_hw + static_cast<int64_t>(a + 0) * CN;
        const float* hw1 = act_hw + static_cast<int64_t>(a + 1) * CN;
        const float* hw2 = act_hw + static_cast<int64_t>(a + 2) * CN;
        const float* hw3 = act_hw + static_cast<int64_t>(a + 3) * CN;
        for (int b = 0; b < nb32; ++b) {
          const int64_t boff = static_cast<int64_t>(b) * 17;
          if (b + 4 < nb32) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + 68), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + 68), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + boff + 68), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + boff + 68), _MM_HINT_T0);
          }
          const int64_t off = static_cast<int64_t>(b) * 32;
          __m512 a00 = _mm512_loadu_ps(y0 + off), a01 = _mm512_loadu_ps(y0 + off + 16);
          __m512 a10 = _mm512_loadu_ps(y1 + off), a11 = _mm512_loadu_ps(y1 + off + 16);
          __m512 a20{}, a21{}, a30{}, a31{};
          if constexpr (CN >= 3) {
            a20 = _mm512_loadu_ps(y2 + off);
            a21 = _mm512_loadu_ps(y2 + off + 16);
          }
          if constexpr (CN >= 4) {
            a30 = _mm512_loadu_ps(y3 + off);
            a31 = _mm512_loadu_ps(y3 + off + 16);
          }
          auto acc_one = [&](const uint8_t* bp, const float* hw) {
            const float sc = lut_sc[bp[0]];
            const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
            const __m512 ww0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
            const __m512 ww1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
            const __m512 s0 = _mm512_set1_ps(hw[0] * sc);
            const __m512 s1 = _mm512_set1_ps(hw[1] * sc);
            a00 = _mm512_fmadd_ps(ww0, s0, a00);
            a01 = _mm512_fmadd_ps(ww1, s0, a01);
            a10 = _mm512_fmadd_ps(ww0, s1, a10);
            a11 = _mm512_fmadd_ps(ww1, s1, a11);
            if constexpr (CN >= 3) {
              const __m512 s2 = _mm512_set1_ps(hw[2] * sc);
              a20 = _mm512_fmadd_ps(ww0, s2, a20);
              a21 = _mm512_fmadd_ps(ww1, s2, a21);
            }
            if constexpr (CN >= 4) {
              const __m512 s3 = _mm512_set1_ps(hw[3] * sc);
              a30 = _mm512_fmadd_ps(ww0, s3, a30);
              a31 = _mm512_fmadd_ps(ww1, s3, a31);
            }
          };
          acc_one(w0 + boff, hw0);
          acc_one(w1 + boff, hw1);
          acc_one(w2 + boff, hw2);
          acc_one(w3 + boff, hw3);
          _mm512_storeu_ps(y0 + off, a00);
          _mm512_storeu_ps(y0 + off + 16, a01);
          _mm512_storeu_ps(y1 + off, a10);
          _mm512_storeu_ps(y1 + off + 16, a11);
          if constexpr (CN >= 3) {
            _mm512_storeu_ps(y2 + off, a20);
            _mm512_storeu_ps(y2 + off + 16, a21);
          }
          if constexpr (CN >= 4) {
            _mm512_storeu_ps(y3 + off, a30);
            _mm512_storeu_ps(y3 + off + 16, a31);
          }
        }
      }
      for (; a < n_act; ++a) {
        const uint8_t* w_row = W_nm + static_cast<int64_t>(act_idx[a]) * row_bytes;
        const float* hw = act_hw + static_cast<int64_t>(a) * CN;
        for (int b = 0; b < nb32; ++b) {
          const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
          const float sc = lut_sc[bp[0]];
          const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
          const __m512 ww0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
          const __m512 ww1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
          const int64_t off = static_cast<int64_t>(b) * 32;
          const __m512 s0 = _mm512_set1_ps(hw[0] * sc);
          const __m512 s1 = _mm512_set1_ps(hw[1] * sc);
          _mm512_storeu_ps(y0 + off, _mm512_fmadd_ps(ww0, s0, _mm512_loadu_ps(y0 + off)));
          _mm512_storeu_ps(y0 + off + 16, _mm512_fmadd_ps(ww1, s0, _mm512_loadu_ps(y0 + off + 16)));
          _mm512_storeu_ps(y1 + off, _mm512_fmadd_ps(ww0, s1, _mm512_loadu_ps(y1 + off)));
          _mm512_storeu_ps(y1 + off + 16, _mm512_fmadd_ps(ww1, s1, _mm512_loadu_ps(y1 + off + 16)));
          if constexpr (CN >= 3) {
            const __m512 s2 = _mm512_set1_ps(hw[2] * sc);
            _mm512_storeu_ps(y2 + off, _mm512_fmadd_ps(ww0, s2, _mm512_loadu_ps(y2 + off)));
            _mm512_storeu_ps(y2 + off + 16, _mm512_fmadd_ps(ww1, s2, _mm512_loadu_ps(y2 + off + 16)));
          }
          if constexpr (CN >= 4) {
            const __m512 s3 = _mm512_set1_ps(hw[3] * sc);
            _mm512_storeu_ps(y3 + off, _mm512_fmadd_ps(ww0, s3, _mm512_loadu_ps(y3 + off)));
            _mm512_storeu_ps(y3 + off + 16, _mm512_fmadd_ps(ww1, s3, _mm512_loadu_ps(y3 + off + 16)));
          }
        }
      }
    };
    if (cn == 2) run_cn(std::integral_constant<int, 2>{});
    else if (cn == 3) run_cn(std::integral_constant<int, 3>{});
    else run_cn(std::integral_constant<int, 4>{});
    return;
  }

  float hs_buf[16];
  float* yp_buf[16];
  for (int a = 0; a < n_act; ++a) {
    const float* hw = act_hw + static_cast<int64_t>(a) * cn;
    const uint8_t* w_row = W_nm + static_cast<int64_t>(act_idx[a]) * row_bytes;
    if (a + 1 < n_act) {
      const uint8_t* nxt = W_nm + static_cast<int64_t>(act_idx[a + 1]) * row_bytes;
      for (int64_t p = 0; p < row_bytes && p < 512; p += 64) _mm_prefetch(reinterpret_cast<const char*>(nxt + p), _MM_HINT_T0);
    }
    if (cn <= 16) {
      int k_act = 0;
      for (int t = 0; t < cn; ++t) {
        if (hw[t] != 0.0f) {
          hs_buf[k_act] = hw[t];
          yp_buf[k_act] = y_ptrs[t];
          ++k_act;
        }
      }
      if (k_act == 0) continue;
      if (k_act == 1) {
        const float h0 = hs_buf[0];
        float* y0 = yp_buf[0];
        for (int b = 0; b < nb32; ++b) {
          const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
          const __m512 vhs = _mm512_set1_ps(h0 * lut_sc[bp[0]]);
          const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
          const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
          const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
          float* yp = y0 + static_cast<int64_t>(b) * 32;
          _mm512_storeu_ps(yp + 0, _mm512_fmadd_ps(w0, vhs, _mm512_loadu_ps(yp + 0)));
          _mm512_storeu_ps(yp + 16, _mm512_fmadd_ps(w1, vhs, _mm512_loadu_ps(yp + 16)));
        }
      } else if (k_act == 2) {
        const float h0 = hs_buf[0], h1 = hs_buf[1];
        float* y0 = yp_buf[0];
        float* y1 = yp_buf[1];
        for (int b = 0; b < nb32; ++b) {
          const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
          const float sc = lut_sc[bp[0]];
          const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
          const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
          const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
          const int64_t off = static_cast<int64_t>(b) * 32;
          const __m512 v0 = _mm512_set1_ps(h0 * sc), v1 = _mm512_set1_ps(h1 * sc);
          float* p0 = y0 + off; float* p1 = y1 + off;
          _mm512_storeu_ps(p0 + 0, _mm512_fmadd_ps(w0, v0, _mm512_loadu_ps(p0 + 0)));
          _mm512_storeu_ps(p0 + 16, _mm512_fmadd_ps(w1, v0, _mm512_loadu_ps(p0 + 16)));
          _mm512_storeu_ps(p1 + 0, _mm512_fmadd_ps(w0, v1, _mm512_loadu_ps(p1 + 0)));
          _mm512_storeu_ps(p1 + 16, _mm512_fmadd_ps(w1, v1, _mm512_loadu_ps(p1 + 16)));
        }
      } else {
        for (int b = 0; b < nb32; ++b) {
          const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
          const float sc = lut_sc[bp[0]];
          const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
          const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
          const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
          const int64_t off = static_cast<int64_t>(b) * 32;
          for (int k = 0; k < k_act; ++k) {
            const __m512 vhs = _mm512_set1_ps(hs_buf[k] * sc);
            float* yp = yp_buf[k] + off;
            _mm512_storeu_ps(yp + 0, _mm512_fmadd_ps(w0, vhs, _mm512_loadu_ps(yp + 0)));
            _mm512_storeu_ps(yp + 16, _mm512_fmadd_ps(w1, vhs, _mm512_loadu_ps(yp + 16)));
          }
        }
      }
    } else {
      for (int b = 0; b < nb32; ++b) {
        const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
        const float sc = lut_sc[bp[0]];
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
        const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qs, mask0f))));
        const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f))));
        const int64_t off = static_cast<int64_t>(b) * 32;
        for (int t = 0; t < cn; ++t) {
          const float h = hw[t];
          if (h == 0.0f) continue;
          const __m512 vhs = _mm512_set1_ps(h * sc);
          float* yp = y_ptrs[t] + off;
          _mm512_storeu_ps(yp + 0, _mm512_fmadd_ps(w0, vhs, _mm512_loadu_ps(yp + 0)));
          _mm512_storeu_ps(yp + 16, _mm512_fmadd_ps(w1, vhs, _mm512_loadu_ps(yp + 16)));
        }
      }
    }
  }
}

void axpy_avx512(float* dst, const float* src, float w, int n) {
  const __m512 vw = _mm512_set1_ps(w);
  int i = 0;
  for (; i + 15 < n; i += 16) {
    _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + i), _mm512_loadu_ps(dst + i)));
  }
  for (; i < n; ++i) dst[i] = std::fmaf(w, src[i], dst[i]);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

// =================================================================================================
// Pack #5J-B: 0-ULP 256-bit AVX-512 VNNI+VL (`vpdpbusd ymm`) Kernels for Q2opt_g128 & VTQ_T2..T5!
// All helpers are target-matched & self-contained inside this block (zero GCC cross-target calls!).
// =================================================================================================
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")
#endif

inline float hsum256_ps_vnni(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
  return _mm_cvtss_f32(s);
}

inline float f16_ptr_to_f32_vnni(const uint8_t* p) {
  uint16_t h = 0;
  std::memcpy(&h, p, 2);
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline __m256 clamped_relu2_vnni(__m256 x, float clamp_c) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 pos = _mm256_max_ps(x, zero);
  if (clamp_c <= 0.0f) return _mm256_mul_ps(pos, pos);
  const __m256 v_c = _mm256_set1_ps(clamp_c);
  const __m256 v_invc = _mm256_set1_ps(1.0f / clamp_c);
  const __m256 z = _mm256_min_ps(_mm256_mul_ps(pos, v_invc), _mm256_set1_ps(9.0f));
  const __m256 zq = _mm256_mul_ps(z, _mm256_set1_ps(0.25f));
  const __m256 z2 = _mm256_mul_ps(zq, zq);
  __m256 num = _mm256_fmadd_ps(z2, _mm256_add_ps(_mm256_set1_ps(378.0f), z2), _mm256_set1_ps(17325.0f));
  num = _mm256_mul_ps(zq, _mm256_fmadd_ps(z2, num, _mm256_set1_ps(135135.0f)));
  __m256 den = _mm256_fmadd_ps(
      z2, _mm256_fmadd_ps(z2, _mm256_set1_ps(28.0f), _mm256_set1_ps(3150.0f)), _mm256_set1_ps(62370.0f));
  den = _mm256_fmadd_ps(z2, den, _mm256_set1_ps(135135.0f));
  __m256 t = _mm256_div_ps(num, den);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  t = _mm256_div_ps(_mm256_mul_ps(two, t), _mm256_fmadd_ps(t, t, one));
  t = _mm256_div_ps(_mm256_mul_ps(two, t), _mm256_fmadd_ps(t, t, one));
  const __m256 y = _mm256_mul_ps(v_c, t);
  return _mm256_mul_ps(y, y);
}

float q2opt_dot_q8_vnni(const uint8_t* w_row, const Q8Data32* qx, const float* sx, int K) {
  const int nb128 = K >> 7;
  const __m256i sh_0246 = _mm256_setr_epi64x(0, 2, 4, 6);
  const __m256i m03 = _mm256_set1_epi8(0x03);
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-10, -3, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i z256 = _mm256_setzero_si256();
  __m256 acc = _mm256_setzero_ps();

  for (int b = 0; b < nb128; ++b) {
    const uint8_t* blk = w_row + static_cast<int64_t>(b) * 34;
    if (b + 2 < nb128) _mm_prefetch(reinterpret_cast<const char*>(blk + 68), _MM_HINT_T0);
    const float d = f16_ptr_to_f32_vnni(blk);
    const uint8_t* pay = blk + 2;
    for (int s = 0; s < 4; ++s) {
      int64_t w8 = 0;
      std::memcpy(&w8, pay + s * 8, 8);
      const __m256i raw = _mm256_set1_epi64x(w8);
      const __m256i idx = _mm256_and_si256(_mm256_srlv_epi64(raw, sh_0246), m03);
      const __m256i w32 = _mm256_shuffle_epi8(lut, idx);
      const int sb = b * 4 + s;
      const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[sb].q));
      const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[sb].a));
      const __m256i prod = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(w32, qv));
      acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(d * sx[sb]), acc);
    }
  }
  return hsum256_ps_vnni(acc);
}

void q2opt_dot_q8_multi_vnni(const uint8_t* w_row, const Q8Data32* const* qx_ptrs,
                             const float* const* sx_ptrs, int cnt, int K, float* out) {
  const int nb128 = K >> 7;
  const __m256i sh_0246 = _mm256_setr_epi64x(0, 2, 4, 6);
  const __m256i m03 = _mm256_set1_epi8(0x03);
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-10, -3, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i z256 = _mm256_setzero_si256();
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};

  for (int b = 0; b < nb128; ++b) {
    const uint8_t* blk = w_row + static_cast<int64_t>(b) * 34;
    if (b + 2 < nb128) _mm_prefetch(reinterpret_cast<const char*>(blk + 68), _MM_HINT_T0);
    const float d = f16_ptr_to_f32_vnni(blk);
    const uint8_t* pay = blk + 2;
    for (int s = 0; s < 4; ++s) {
      int64_t w8 = 0;
      std::memcpy(&w8, pay + s * 8, 8);
      const __m256i raw = _mm256_set1_epi64x(w8);
      const __m256i w32 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi64(raw, sh_0246), m03));
      const int sb = b * 4 + s;
      for (int t = 0; t < cnt; ++t) {
        const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_ptrs[t][sb].q));
        const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_ptrs[t][sb].a));
        const __m256i prod = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(w32, qv));
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(d * sx_ptrs[t][sb]), acc[t]);
      }
    }
  }
  for (int t = 0; t < cnt; ++t) out[t] = hsum256_ps_vnni(acc[t]);
}

void q2opt_dot_q8_2rows_vnni(const uint8_t* w0, const uint8_t* w1,
                             const Q8Data32* qx, const float* sx, int K, float& o0, float& o1) {
  const int nb128 = K >> 7;
  const __m256i sh_0246 = _mm256_setr_epi64x(0, 2, 4, 6);
  const __m256i m03 = _mm256_set1_epi8(0x03);
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-10, -3, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  const __m256i z256 = _mm256_setzero_si256();
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();

  for (int b = 0; b < nb128; ++b) {
    const uint8_t* b0 = w0 + static_cast<int64_t>(b) * 34;
    const uint8_t* b1 = w1 + static_cast<int64_t>(b) * 34;
    if (b + 2 < nb128) {
      _mm_prefetch(reinterpret_cast<const char*>(b0 + 68), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(b1 + 68), _MM_HINT_T0);
    }
    const float d0 = f16_ptr_to_f32_vnni(b0);
    const float d1 = f16_ptr_to_f32_vnni(b1);
    for (int s = 0; s < 4; ++s) {
      int64_t r0 = 0, r1 = 0;
      std::memcpy(&r0, b0 + 2 + s * 8, 8);
      std::memcpy(&r1, b1 + 2 + s * 8, 8);
      const __m256i w32_0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(r0), sh_0246), m03));
      const __m256i w32_1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(r1), sh_0246), m03));
      const int sb = b * 4 + s;
      const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[sb].q));
      const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[sb].a));
      const __m256i p0 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(w32_0, qv));
      const __m256i p1 = _mm256_dpbusd_epi32(z256, qa, _mm256_sign_epi8(w32_1, qv));
      a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx[sb]), a0);
      a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx[sb]), a1);
    }
  }
  o0 = hsum256_ps_vnni(a0);
  o1 = hsum256_ps_vnni(a1);
}

// Pack #5K-VNNI: True 512-bit ZMM 2-Row Parallel + Unsigned-Shift (w^0x80) Zero-vpsignb VTQ Engine!
// Decodes row0 (low 256b) + row1 (high 256b) simultaneously and computes both rows per 1 vpdpbusd zmm!
template <int B>
inline __m512i vtq_unpack4_b_zmm512(__m512i x) {
  x = _mm512_and_si512(x, _mm512_set1_epi32((1 << (4 * B)) - 1));
  if constexpr (B == 2) {
    const __m512i t = _mm512_and_si512(_mm512_or_si512(x, _mm512_slli_epi32(x, 12)), _mm512_set1_epi32(0x000F000F));
    return _mm512_and_si512(_mm512_or_si512(t, _mm512_slli_epi32(t, 6)), _mm512_set1_epi32(0x03030303));
  } else if constexpr (B == 3) {
    const __m512i t = _mm512_and_si512(_mm512_or_si512(x, _mm512_slli_epi32(x, 10)), _mm512_set1_epi32(0x003F003F));
    return _mm512_and_si512(_mm512_or_si512(t, _mm512_slli_epi32(t, 5)), _mm512_set1_epi32(0x07070707));
  } else if constexpr (B == 4) {
    const __m512i t = _mm512_and_si512(_mm512_or_si512(x, _mm512_slli_epi32(x, 8)), _mm512_set1_epi32(0x00FF00FF));
    return _mm512_and_si512(_mm512_or_si512(t, _mm512_slli_epi32(t, 4)), _mm512_set1_epi32(0x0F0F0F0F));
  } else {
    const __m512i u0 = _mm512_and_si512(x, _mm512_set1_epi32(0x0000001F));
    const __m512i u1 = _mm512_and_si512(_mm512_slli_epi32(x, 3), _mm512_set1_epi32(0x00001F00));
    const __m512i u2 = _mm512_and_si512(_mm512_slli_epi32(x, 6), _mm512_set1_epi32(0x001F0000));
    const __m512i u3 = _mm512_and_si512(_mm512_slli_epi32(x, 9), _mm512_set1_epi32(0x1F000000));
    return _mm512_or_si512(_mm512_or_si512(u0, u1), _mm512_or_si512(u2, u3));
  }
}

inline __m512 vtq_pack2_ps256(__m256 lo, __m256 hi) {
  return _mm512_castsi512_ps(
      _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_castps_si256(lo)), _mm256_castps_si256(hi), 1));
}
inline __m256 vtq_hi256_ps512(__m512 v) {
  return _mm256_castsi256_ps(_mm512_extracti64x4_epi64(_mm512_castps_si512(v), 1));
}

inline __m512i vtq_pack2_256(__m256i lo, __m256i hi) {
  return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

inline __m512i vtq_bcast_tab512(const int8_t* p32) {
  return _mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(p32)));
}

inline __m512i vtq_lut_b2_zmm512(__m512i u, __m512i sb0, __m512i sb1, bool step0) {
  const __m512i tab = vtq_bcast_tab512(kVtqTab.b2);
  __m512i idx = _mm512_and_si512(u, _mm512_set1_epi8(0x03));
  if (!step0) {
    idx = _mm512_or_si512(idx, _mm512_or_si512(_mm512_and_si512(sb0, _mm512_set1_epi8(4)),
                                               _mm512_and_si512(sb1, _mm512_set1_epi8(8))));
  }
  return _mm512_shuffle_epi8(tab, idx);
}

inline __m512i vtq_lut_b3_zmm512(__m512i u, __m512i sb0, __m512i sb1, bool step0) {
  const __m512i t01 = vtq_bcast_tab512(kVtqTab.b3_s01);
  __m512i idx = _mm512_and_si512(u, _mm512_set1_epi8(0x07));
  if (step0) return _mm512_shuffle_epi8(t01, idx);
  const __m512i t23 = vtq_bcast_tab512(kVtqTab.b3_s23);
  idx = _mm512_or_si512(idx, _mm512_and_si512(sb0, _mm512_set1_epi8(8)));
  return _mm512_mask_blend_epi8(_mm512_movepi8_mask(sb1), _mm512_shuffle_epi8(t01, idx), _mm512_shuffle_epi8(t23, idx));
}

inline __m512i vtq_lut_b4_zmm512(__m512i u, __m512i sb0, __m512i sb1, bool step0) {
  const __m512i idx = _mm512_and_si512(u, _mm512_set1_epi8(0x0F));
  const __m512i v0 = _mm512_shuffle_epi8(vtq_bcast_tab512(kVtqTab.b4[0]), idx);
  if (step0) return v0;
  const __mmask64 m0 = _mm512_movepi8_mask(sb0);
  const __mmask64 m1 = _mm512_movepi8_mask(sb1);
  const __m512i v1 = _mm512_shuffle_epi8(vtq_bcast_tab512(kVtqTab.b4[1]), idx);
  const __m512i v2 = _mm512_shuffle_epi8(vtq_bcast_tab512(kVtqTab.b4[2]), idx);
  const __m512i v3 = _mm512_shuffle_epi8(vtq_bcast_tab512(kVtqTab.b4[3]), idx);
  return _mm512_mask_blend_epi8(m1, _mm512_mask_blend_epi8(m0, v0, v1), _mm512_mask_blend_epi8(m0, v2, v3));
}

inline __m512i vtq_lut_b5_zmm512(__m512i u, __m512i sb0, __m512i sb1, bool step0) {
  const __m512i idx5 = _mm512_and_si512(u, _mm512_set1_epi8(0x1F));
  const __m512i bit4_to_7 = _mm512_slli_epi16(_mm512_and_si512(idx5, _mm512_set1_epi8(0x10)), 3);
  const __m512i ilo = _mm512_or_si512(idx5, bit4_to_7);
  const __m512i ihi = _mm512_xor_si512(ilo, _mm512_set1_epi8(static_cast<char>(0x80)));
  auto lkp = [&](int s) {
    return _mm512_or_si512(
        _mm512_shuffle_epi8(vtq_bcast_tab512(kVtqTab.b5[s][0]), ilo),
        _mm512_shuffle_epi8(vtq_bcast_tab512(kVtqTab.b5[s][1]), ihi));
  };
  const __m512i v0 = lkp(0);
  if (step0) return v0;
  const __mmask64 m0 = _mm512_movepi8_mask(sb0);
  const __mmask64 m1 = _mm512_movepi8_mask(sb1);
  return _mm512_mask_blend_epi8(m1, _mm512_mask_blend_epi8(m0, v0, lkp(1)), _mm512_mask_blend_epi8(m0, lkp(2), lkp(3)));
}

template <int TYPE>
inline void vtq_decode_2rows_u8_zmm512(const uint8_t* blk0, const uint8_t* blk1, __m512i (&qu)[4]) {
  const uint8_t* p0 = blk0 + 2;
  const uint8_t* p1 = blk1 + 2;
  const __m512i zero = _mm512_setzero_si512();
  const __m512i one64 = _mm512_set1_epi64(1LL);
  const __m512i k0x80 = _mm512_set1_epi8(static_cast<char>(0x80));
  __m512i sb0 = zero, sb1 = zero;

  __m512i lo_all = zero, hi16_all = zero, hi32_all = zero;
  __m128i w32_lo[4] = {}, w32_hi[4] = {};
  if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
    lo_all = vtq_pack2_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)),
                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)));
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
    lo_all = vtq_pack2_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)),
                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)));
    hi16_all = vtq_pack2_256(
        _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + 32))),
        _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1 + 32))));
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
    lo_all = vtq_pack2_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)),
                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)));
    hi32_all = vtq_pack2_256(
        _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 32))),
        _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 32))));
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
    lo_all = vtq_pack2_256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)),
                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)));
    hi32_all = vtq_pack2_256(
        _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 32))),
        _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 32))));
    hi16_all = vtq_pack2_256(
        _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + 48))),
        _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1 + 48))));
  } else {
    auto unpack_w32 = [](const uint8_t* pay, __m128i (&dst)[4]) {
      const __m256i q01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay));
      const __m256i q23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pay + 32));
      const __m256i t01 = _mm256_unpacklo_epi32(q01, q23);
      const __m256i t23 = _mm256_unpackhi_epi32(q01, q23);
      const __m128i r0 = _mm256_castsi256_si128(t01), r1 = _mm256_extracti128_si256(t01, 1);
      const __m128i r2 = _mm256_castsi256_si128(t23), r3 = _mm256_extracti128_si256(t23, 1);
      dst[0] = _mm_unpacklo_epi32(r0, r1);
      dst[1] = _mm_unpackhi_epi32(r0, r1);
      dst[2] = _mm_unpacklo_epi32(r2, r3);
      dst[3] = _mm_unpackhi_epi32(r2, r3);
    };
    unpack_w32(p0, w32_lo);
    unpack_w32(p1, w32_hi);
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T5) {
      hi32_all = vtq_pack2_256(
          _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 64))),
          _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 64))));
    }
  }
  (void)lo_all; (void)hi16_all; (void)hi32_all; (void)w32_lo; (void)w32_hi;

  constexpr int kBaseB = (TYPE == vx::quant::vtq::kVTQ_T2 || TYPE == vx::quant::vtq::kVTQ_T2P5) ? 2
                       : (TYPE == vx::quant::vtq::kVTQ_T3 || TYPE == vx::quant::vtq::kVTQ_T3P5) ? 3
                       : (TYPE == vx::quant::vtq::kVTQ_T4)                                      ? 4 : 5;
  constexpr int kHiShift = 1 + 4 * kBaseB;
  constexpr uint64_t kU7HiMask = ((1ull << kBaseB) - 2ull) << 56;

  auto do_st = [&](auto st_c) {
    constexpr int ST = decltype(st_c)::value;
    __m512i vw;
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
      const __m512i lo_cur = (ST == 0) ? lo_all : _mm512_srli_epi64(lo_all, 16 * ST);
      vw = _mm512_and_si512(lo_cur, _mm512_set1_epi64(0xFFFFLL));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      const __m512i lo_cur = (ST == 0) ? lo_all : _mm512_srli_epi64(lo_all, 16 * ST);
      const __m512i hi_s = _mm512_slli_epi64(hi16_all, 16 - 4 * ST);
      vw = _mm512_or_si512(_mm512_and_si512(lo_cur, _mm512_set1_epi64(0xFFFFLL)),
                           _mm512_and_si512(hi_s, _mm512_set1_epi64(0xF0000LL)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
      const __m512i lo_cur = (ST == 0) ? lo_all : _mm512_srli_epi64(lo_all, 16 * ST);
      __m512i hi_s;
      if constexpr (ST == 0) hi_s = _mm512_slli_epi64(hi32_all, 16);
      else if constexpr (ST == 1) hi_s = _mm512_slli_epi64(hi32_all, 8);
      else if constexpr (ST == 2) hi_s = hi32_all;
      else hi_s = _mm512_srli_epi64(hi32_all, 8);
      vw = _mm512_or_si512(_mm512_and_si512(lo_cur, _mm512_set1_epi64(0xFFFFLL)),
                           _mm512_and_si512(hi_s, _mm512_set1_epi64(0xFF0000LL)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      const __m512i lo_cur = (ST == 0) ? lo_all : _mm512_srli_epi64(lo_all, 16 * ST);
      __m512i mid_s;
      if constexpr (ST == 0) mid_s = _mm512_slli_epi64(hi32_all, 16);
      else if constexpr (ST == 1) mid_s = _mm512_slli_epi64(hi32_all, 8);
      else if constexpr (ST == 2) mid_s = hi32_all;
      else mid_s = _mm512_srli_epi64(hi32_all, 8);
      const __m512i hi_s = _mm512_slli_epi64(hi16_all, 24 - 4 * ST);
      vw = _mm512_or_si512(_mm512_or_si512(_mm512_and_si512(lo_cur, _mm512_set1_epi64(0xFFFFLL)),
                                           _mm512_and_si512(mid_s, _mm512_set1_epi64(0xFF0000LL))),
                           _mm512_and_si512(hi_s, _mm512_set1_epi64(0xF000000LL)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) {
      vw = vtq_pack2_256(_mm256_cvtepu32_epi64(w32_lo[ST]), _mm256_cvtepu32_epi64(w32_hi[ST]));
    } else {
      const __m512i hi_s = _mm512_slli_epi64(hi32_all, 32 - 8 * ST);
      vw = _mm512_or_si512(vtq_pack2_256(_mm256_cvtepu32_epi64(w32_lo[ST]), _mm256_cvtepu32_epi64(w32_hi[ST])),
                           _mm512_and_si512(hi_s, _mm512_set1_epi64(static_cast<long long>(0xFF00000000ULL))));
    }

    const __m512i vinv = _mm512_sub_epi64(zero, _mm512_and_si512(vw, one64));
    const __m512i vn = _mm512_xor_si512(vw, vinv);
    const __m512i vlo = _mm512_srli_epi64(vn, 1);
    const __m512i vhi = _mm512_slli_epi64(_mm512_srli_epi64(vn, kHiShift), 32);
    __m512i u_vec = vtq_unpack4_b_zmm512<kBaseB>(_mm512_mask_blend_epi32(0xAAAAu, vlo, vhi));

    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      const __m512i h4 = _mm512_and_si512(_mm512_srli_epi32(vn, 16), _mm512_set1_epi32(0xF));
      const __m512i hb = _mm512_slli_epi32(
          _mm512_and_si512(_mm512_mullo_epi32(h4, _mm512_set1_epi32(0x00204081)), _mm512_set1_epi32(0x01010101)), 2);
      u_vec = _mm512_or_si512(u_vec, _mm512_and_si512(hb, _mm512_set1_epi64(0x0000000004040404LL)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      const __m512i h4 = _mm512_and_si512(_mm512_srli_epi32(vn, 24), _mm512_set1_epi32(0xF));
      const __m512i hb = _mm512_slli_epi32(
          _mm512_and_si512(_mm512_mullo_epi32(h4, _mm512_set1_epi32(0x00204081)), _mm512_set1_epi32(0x01010101)), 3);
      u_vec = _mm512_or_si512(u_vec, _mm512_and_si512(hb, _mm512_set1_epi64(0x0000000008080808LL)));
    }

    const __m512i u7_hi = _mm512_and_si512(_mm512_slli_epi64(u_vec, 1),
                                           _mm512_set1_epi64(static_cast<long long>(kU7HiMask)));
    const __m512i u_base = _mm512_or_si512(_mm512_and_si512(u_vec, _mm512_set1_epi64(0x00FFFFFFFFFFFFFFLL)), u7_hi);
    const __m512i b0 = _mm512_and_si512(u_base, _mm512_set1_epi64(0x0001010101010101LL));
    const __m512i par = _mm512_and_si512(_mm512_slli_epi64(_mm512_sad_epu8(b0, zero), 56),
                                         _mm512_set1_epi64(0x0100000000000000LL));
    u_vec = _mm512_or_si512(u_base, par);

    constexpr bool step0 = (ST == 0);
    __m512i s_even;
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) s_even = vtq_lut_b2_zmm512(u_vec, sb0, sb1, step0);
    else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5)
      s_even = _mm512_mask_blend_epi32(0xAAAAu, vtq_lut_b3_zmm512(u_vec, sb0, sb1, step0), vtq_lut_b2_zmm512(u_vec, sb0, sb1, step0));
    else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) s_even = vtq_lut_b3_zmm512(u_vec, sb0, sb1, step0);
    else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5)
      s_even = _mm512_mask_blend_epi32(0xAAAAu, vtq_lut_b4_zmm512(u_vec, sb0, sb1, step0), vtq_lut_b3_zmm512(u_vec, sb0, sb1, step0));
    else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) s_even = vtq_lut_b4_zmm512(u_vec, sb0, sb1, step0);
    else s_even = vtq_lut_b5_zmm512(u_vec, sb0, sb1, step0);

    // Exact signed negate ((s ^ vinv) - vinv) + unsigned +128 bias (^ 0x80) -> uint8 in [5..251] for zero-vpsignb dpbusd!
    const __m512i s_signed = _mm512_sub_epi8(_mm512_xor_si512(s_even, vinv), vinv);
    qu[ST] = _mm512_xor_si512(s_signed, k0x80);
    if constexpr (ST < 3) {
      const __m512i u_raw = _mm512_xor_si512(u_vec, vinv);
      sb0 = _mm512_sub_epi64(zero, _mm512_and_si512(u_raw, one64));
      sb1 = _mm512_sub_epi64(zero, _mm512_and_si512(_mm512_srli_epi64(u_raw, 8), one64));
    }
  };
  do_st(std::integral_constant<int, 0>{});
  do_st(std::integral_constant<int, 1>{});
  do_st(std::integral_constant<int, 2>{});
  do_st(std::integral_constant<int, 3>{});
}

template <int TYPE>
void vtq_gemm_rows_q8_vnni(const uint8_t* W, int row0, int n_rows, int K,
                           const Q8Data32* const* q_ptrs, const float* const* s_ptrs, int cnt,
                           float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  constexpr int64_t kBB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int nb128 = K >> 7;
  const int64_t row_bytes = static_cast<int64_t>(nb128) * kBB;
  const __m512i z512 = _mm512_setzero_si512();
  const __m256i z256 = _mm256_setzero_si256();
  const __m256i c128_u8 = _mm256_set1_epi8(static_cast<char>(128));

  // Precompute exact per-128-block bias B128[t][b] = sum_{st=0..3} sx[4b+st] * (128 * sum_{k=0..31} q[k]) ONCE!
  float x_bias_loc[4 * 64];
  std::vector<float> x_bias_dyn;
  float* x_bias = (nb128 <= 64) ? x_bias_loc : (x_bias_dyn.resize(static_cast<size_t>(cnt) * nb128), x_bias_dyn.data());
  for (int t = 0; t < cnt; ++t) {
    float* xb = x_bias + static_cast<size_t>(t) * nb128;
    const Q8Data32* qt = q_ptrs[t];
    const float* stp = s_ptrs[t];
    for (int b = 0; b < nb128; ++b) {
      float bsum = 0.0f;
      for (int st = 0; st < 4; ++st) {
        const int sb = b * 4 + st;
        const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qt[sb].q));
        const __m256i s4 = _mm256_dpbusd_epi32(z256, c128_u8, qv);
        __m128i ss = _mm_add_epi32(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
        ss = _mm_add_epi32(ss, _mm_shuffle_epi32(ss, 0x4E));
        ss = _mm_add_epi32(ss, _mm_shuffle_epi32(ss, 0xB1));
        bsum = std::fmaf(stp[sb], static_cast<float>(_mm_cvtsi128_si32(ss)), bsum);
      }
      xb[b] = bsum;
    }
  }

  auto finish_row_pair = [&](int r_rel, const uint8_t* wr0, const uint8_t* wr1, bool write_r1) {
    if (cnt == 1) {
      __m512 a01 = _mm512_setzero_ps();
      float b0 = 0.0f, b1 = 0.0f;
      const Q8Data32* q0 = q_ptrs[0];
      const float* s0 = s_ptrs[0];
      const float* xb0 = x_bias;
      for (int b = 0; b < nb128; ++b) {
        const int64_t boff = static_cast<int64_t>(b) * kBB;
        if (b + 2 < nb128) {
          _mm_prefetch(reinterpret_cast<const char*>(wr0 + boff + 2 * kBB), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wr1 + boff + 2 * kBB), _MM_HINT_T0);
        }
        const float d0 = 0.5f * f16_ptr_to_f32_vnni(wr0 + boff);
        const float d1 = 0.5f * f16_ptr_to_f32_vnni(wr1 + boff);
        const __m512 vd01 = vtq_pack2_ps256(_mm256_set1_ps(d0), _mm256_set1_ps(d1));
        b0 = std::fmaf(d0, xb0[b], b0);
        b1 = std::fmaf(d1, xb0[b], b1);
        __m512i qu[4];
        vtq_decode_2rows_u8_zmm512<TYPE>(wr0 + boff, wr1 + boff, qu);
        const int sb0 = b * 4;
        for (int st = 0; st < 4; ++st) {
          const int sb = sb0 + st;
          const __m512i x512 = _mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(q0[sb].q)));
          const __m512i p01 = _mm512_dpbusd_epi32(z512, qu[st], x512);
          a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p01), _mm512_mul_ps(vd01, _mm512_set1_ps(s0[sb])), a01);
        }
      }
      y_out[r_rel + 0] = hsum256_ps_vnni(_mm512_castps512_ps256(a01)) - b0;
      if (write_r1) y_out[r_rel + 1] = hsum256_ps_vnni(vtq_hi256_ps512(a01)) - b1;
    } else {
      __m512 a01[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
      float b0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float b1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int b = 0; b < nb128; ++b) {
        const int64_t boff = static_cast<int64_t>(b) * kBB;
        if (b + 2 < nb128) {
          _mm_prefetch(reinterpret_cast<const char*>(wr0 + boff + 2 * kBB), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wr1 + boff + 2 * kBB), _MM_HINT_T0);
        }
        const float d0 = 0.5f * f16_ptr_to_f32_vnni(wr0 + boff);
        const float d1 = 0.5f * f16_ptr_to_f32_vnni(wr1 + boff);
        const __m512 vd01 = vtq_pack2_ps256(_mm256_set1_ps(d0), _mm256_set1_ps(d1));
        for (int t = 0; t < cnt; ++t) {
          const float xb = x_bias[static_cast<size_t>(t) * nb128 + b];
          b0[t] = std::fmaf(d0, xb, b0[t]);
          b1[t] = std::fmaf(d1, xb, b1[t]);
        }
        __m512i qu[4];
        vtq_decode_2rows_u8_zmm512<TYPE>(wr0 + boff, wr1 + boff, qu);
        const int sb0 = b * 4;
        for (int st = 0; st < 4; ++st) {
          const int sb = sb0 + st;
          const __m512i wq = qu[st];
          for (int t = 0; t < cnt; ++t) {
            const __m512i x512 = _mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].q)));
            const __m512i p01 = _mm512_dpbusd_epi32(z512, wq, x512);
            a01[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p01), _mm512_mul_ps(vd01, _mm512_set1_ps(s_ptrs[t][sb])), a01[t]);
          }
        }
      }
      for (int t = 0; t < cnt; ++t) {
        y_out[static_cast<int64_t>(t) * y_stride + r_rel + 0] = hsum256_ps_vnni(_mm512_castps512_ps256(a01[t])) - b0[t];
        if (write_r1) {
          y_out[static_cast<int64_t>(t) * y_stride + r_rel + 1] = hsum256_ps_vnni(vtq_hi256_ps512(a01[t])) - b1[t];
        }
      }
    }
  };

  int r_rel = 0;
  for (; r_rel + 1 < n_rows; r_rel += 2) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    finish_row_pair(r_rel, wr0, wr0 + row_bytes, true);
  }
  if (r_rel < n_rows) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    finish_row_pair(r_rel, wr0, wr0, false);
  }
  if (apply_relu2) {
    for (int t = 0; t < cnt; ++t) {
      float* yt = y_out + static_cast<int64_t>(t) * y_stride;
      int i = 0;
      for (; i + 7 < n_rows; i += 8) _mm256_storeu_ps(yt + i, clamped_relu2_vnni(_mm256_loadu_ps(yt + i), clamp_c));
      for (; i < n_rows; ++i) yt[i] = clamped_relu2_scalar(yt[i], clamp_c);
    }
  }
}

template <int TYPE>
inline void vtq_decode_blk_i8_vnni(const uint8_t* blk, __m256i (&qs)[4]) {
  __m512i qu[4];
  vtq_decode_2rows_u8_zmm512<TYPE>(blk, blk, qu);
  const __m256i k0x80 = _mm256_set1_epi8(static_cast<char>(0x80));
  for (int st = 0; st < 4; ++st) qs[st] = _mm256_xor_si256(_mm512_castsi512_si256(qu[st]), k0x80);
}

template <int TYPE>
void vtq_gemm_rows_q14_vnni(const uint8_t* W, int row0, int n_rows, int K,
                            const Q14Split32* const* q_ptrs, const float* const* s_ptrs, int cnt,
                            float* y_out, int y_stride) {
  constexpr int64_t kBB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int nb128 = K >> 7;
  const int64_t row_bytes = static_cast<int64_t>(nb128) * kBB;
  const __m256i z256 = _mm256_setzero_si256();

  int r_rel = 0;
  for (; r_rel + 1 < n_rows; r_rel += 2) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    const uint8_t* wr1 = wr0 + row_bytes;
    __m256 a0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 a1[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < nb128; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * kBB;
      if (b + 2 < nb128) {
        _mm_prefetch(reinterpret_cast<const char*>(wr0 + boff + 2 * kBB), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(wr1 + boff + 2 * kBB), _MM_HINT_T0);
      }
      const float d0 = 0.5f * f16_ptr_to_f32_vnni(wr0 + boff);
      const float d1 = 0.5f * f16_ptr_to_f32_vnni(wr1 + boff);
      __m256i q0[4], q1[4];
      vtq_decode_blk_i8_vnni<TYPE>(wr0 + boff, q0);
      vtq_decode_blk_i8_vnni<TYPE>(wr1 + boff, q1);
      for (int st = 0; st < 4; ++st) {
        const int sb = b * 4 + st;
        for (int t = 0; t < cnt; ++t) {
          const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
          const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
          const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
          const float sx = s_ptrs[t][sb];
          const __m256i ws0 = _mm256_sign_epi8(q0[st], qsgn);
          const __m256i ph0 = _mm256_dpbusd_epi32(z256, qhi, ws0);
          const __m256i p0 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph0, 7), qlo, ws0);
          a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * sx), a0[t]);
          const __m256i ws1 = _mm256_sign_epi8(q1[st], qsgn);
          const __m256i ph1 = _mm256_dpbusd_epi32(z256, qhi, ws1);
          const __m256i p1 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph1, 7), qlo, ws1);
          a1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * sx), a1[t]);
        }
      }
    }
    for (int t = 0; t < cnt; ++t) {
      y_out[static_cast<int64_t>(t) * y_stride + r_rel + 0] = hsum256_ps_vnni(a0[t]);
      y_out[static_cast<int64_t>(t) * y_stride + r_rel + 1] = hsum256_ps_vnni(a1[t]);
    }
  }
  if (r_rel < n_rows) {
    const uint8_t* wr0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 a0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < nb128; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * kBB;
      const float d0 = 0.5f * f16_ptr_to_f32_vnni(wr0 + boff);
      __m256i q0[4];
      vtq_decode_blk_i8_vnni<TYPE>(wr0 + boff, q0);
      for (int st = 0; st < 4; ++st) {
        const int sb = b * 4 + st;
        for (int t = 0; t < cnt; ++t) {
          const __m256i qhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].hi));
          const __m256i qlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].lo));
          const __m256i qsgn = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_ptrs[t][sb].sgn));
          const __m256i ws0 = _mm256_sign_epi8(q0[st], qsgn);
          const __m256i ph0 = _mm256_dpbusd_epi32(z256, qhi, ws0);
          const __m256i p0 = _mm256_dpbusd_epi32(_mm256_slli_epi32(ph0, 7), qlo, ws0);
          a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * s_ptrs[t][sb]), a0[t]);
        }
      }
    }
    for (int t = 0; t < cnt; ++t) y_out[static_cast<int64_t>(t) * y_stride + r_rel] = hsum256_ps_vnni(a0[t]);
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if VX_M5_HAVE_AVXVNNI_INTRIN
// =================================================================================================
// Clean-Room VEX AVX-VNNI (`vpdpbusd` YMM) Shifted-Unsigned MXFP4 W_up Kernels (Arrow Lake / Alder Lake / Zen4+)
// Zero lambdas inside target-attributed region (100% GCC/Clang/MSVC safe!).
// =================================================================================================
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avxvnni"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c,avxvnni")
#endif

inline float hsum256_ps_avxvnni(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
  return _mm_cvtss_f32(s);
}

inline __m256 clamped_relu2_avxvnni(__m256 x, float clamp_c) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 pos = _mm256_max_ps(x, zero);
  if (clamp_c <= 0.0f) return _mm256_mul_ps(pos, pos);
  const __m256 v_c = _mm256_set1_ps(clamp_c);
  const __m256 v_invc = _mm256_set1_ps(1.0f / clamp_c);
  const __m256 z = _mm256_min_ps(_mm256_mul_ps(pos, v_invc), _mm256_set1_ps(9.0f));
  const __m256 zq = _mm256_mul_ps(z, _mm256_set1_ps(0.25f));
  const __m256 z2 = _mm256_mul_ps(zq, zq);
  __m256 num = _mm256_fmadd_ps(z2, _mm256_add_ps(_mm256_set1_ps(378.0f), z2), _mm256_set1_ps(17325.0f));
  num = _mm256_mul_ps(zq, _mm256_fmadd_ps(z2, num, _mm256_set1_ps(135135.0f)));
  __m256 den = _mm256_fmadd_ps(
      z2, _mm256_fmadd_ps(z2, _mm256_set1_ps(28.0f), _mm256_set1_ps(3150.0f)), _mm256_set1_ps(62370.0f));
  den = _mm256_fmadd_ps(z2, den, _mm256_set1_ps(135135.0f));
  __m256 t = _mm256_div_ps(num, den);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  t = _mm256_div_ps(_mm256_mul_ps(two, t), _mm256_fmadd_ps(t, t, one));
  t = _mm256_div_ps(_mm256_mul_ps(two, t), _mm256_fmadd_ps(t, t, one));
  const __m256 y = _mm256_mul_ps(v_c, t);
  return _mm256_mul_ps(y, y);
}

inline __m256i unpack_mxfp4_u8_avxvnni(const uint8_t* bp, __m256i lut_u8, __m256i mask0f) {
  const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
  const __m256i nib = _mm256_set_m128i(_mm_srli_epi16(qs, 4), qs);
  return _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(nib, mask0f));
}

inline __m256 dot_mxfp4_u8_avxvnni(__m256i wu, const Mxfp4XQ8& xb, float sc, __m256 acc, __m256i zero) {
  const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb.q));
  const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb.bias12));
  const __m256i d = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu, qx), bx);
  return _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(sc), acc);
}

void mxfp4_gemm_rows_q8_t1_avxvnni(const uint8_t* W, int row0, int n_rows, int K,
                                   const Mxfp4XQ8* xq, const float* xs,
                                   float* y_out, bool apply_relu2, float clamp_c) {
  const int nb32 = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m256i lut_u8 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  const __m256i zero = _mm256_setzero_si256();

  int r_rel = 0;
  for (; r_rel + 3 < n_rows; r_rel += 4) {
    const uint8_t* w0 = W + static_cast<int64_t>(row0 + r_rel + 0) * row_bytes;
    const uint8_t* w1 = w0 + row_bytes;
    const uint8_t* w2 = w1 + row_bytes;
    const uint8_t* w3 = w2 + row_bytes;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * 17;
      if (b + 4 < nb32) {
        _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + 68), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + 68), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w2 + boff + 68), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w3 + boff + 68), _MM_HINT_T0);
      }
      const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[b].q));
      const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[b].bias12));
      const float sx = xs[b];
      const __m256i wu0 = unpack_mxfp4_u8_avxvnni(w0 + boff, lut_u8, mask0f);
      a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu0, qx), bx)),
                           _mm256_set1_ps(sx * lut_sc[w0[boff]]), a0);
      const __m256i wu1 = unpack_mxfp4_u8_avxvnni(w1 + boff, lut_u8, mask0f);
      a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu1, qx), bx)),
                           _mm256_set1_ps(sx * lut_sc[w1[boff]]), a1);
      const __m256i wu2 = unpack_mxfp4_u8_avxvnni(w2 + boff, lut_u8, mask0f);
      a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu2, qx), bx)),
                           _mm256_set1_ps(sx * lut_sc[w2[boff]]), a2);
      const __m256i wu3 = unpack_mxfp4_u8_avxvnni(w3 + boff, lut_u8, mask0f);
      a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu3, qx), bx)),
                           _mm256_set1_ps(sx * lut_sc[w3[boff]]), a3);
    }
    y_out[r_rel + 0] = hsum256_ps_avxvnni(a0);
    y_out[r_rel + 1] = hsum256_ps_avxvnni(a1);
    y_out[r_rel + 2] = hsum256_ps_avxvnni(a2);
    y_out[r_rel + 3] = hsum256_ps_avxvnni(a3);
  }
  for (; r_rel < n_rows; ++r_rel) {
    const uint8_t* w0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 a0 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * 17;
      const __m256i wu0 = unpack_mxfp4_u8_avxvnni(w0 + boff, lut_u8, mask0f);
      a0 = dot_mxfp4_u8_avxvnni(wu0, xq[b], xs[b] * lut_sc[w0[boff]], a0, zero);
    }
    y_out[r_rel] = hsum256_ps_avxvnni(a0);
  }
  if (apply_relu2) {
    int i = 0;
    for (; i + 7 < n_rows; i += 8) _mm256_storeu_ps(y_out + i, clamped_relu2_avxvnni(_mm256_loadu_ps(y_out + i), clamp_c));
    for (; i < n_rows; ++i) y_out[i] = clamped_relu2_scalar(y_out[i], clamp_c);
  }
}

void mxfp4_gemm_rows_q8_t4_avxvnni(const uint8_t* W, int row0, int n_rows, int K,
                                   const Mxfp4XQ8* const* xq_ptrs, const float* const* xs_ptrs, int cnt,
                                   float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  const int nb32 = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m256i lut_u8 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  const __m256i zero = _mm256_setzero_si256();
  const Mxfp4XQ8* q0 = xq_ptrs[0];
  const Mxfp4XQ8* q1 = (cnt > 1) ? xq_ptrs[1] : q0;
  const Mxfp4XQ8* q2 = (cnt > 2) ? xq_ptrs[2] : q0;
  const Mxfp4XQ8* q3 = (cnt > 3) ? xq_ptrs[3] : q0;
  const float* s0 = xs_ptrs[0];
  const float* s1 = (cnt > 1) ? xs_ptrs[1] : s0;
  const float* s2 = (cnt > 2) ? xs_ptrs[2] : s0;
  const float* s3 = (cnt > 3) ? xs_ptrs[3] : s0;

  int r_rel = 0;
  for (; r_rel + 1 < n_rows; r_rel += 2) {
    const uint8_t* w0 = W + static_cast<int64_t>(row0 + r_rel + 0) * row_bytes;
    const uint8_t* w1 = w0 + row_bytes;
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * 17;
      if (b + 4 < nb32) {
        _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + 68), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + 68), _MM_HINT_T0);
      }
      const __m256i wu0 = unpack_mxfp4_u8_avxvnni(w0 + boff, lut_u8, mask0f);
      const __m256i wu1 = unpack_mxfp4_u8_avxvnni(w1 + boff, lut_u8, mask0f);
      const float ws0 = lut_sc[w0[boff]];
      const float ws1 = lut_sc[w1[boff]];
      {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q0[b].q));
        const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q0[b].bias12));
        const float sb = s0[b];
        a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu0, qx), bx)),
                              _mm256_set1_ps(sb * ws0), a00);
        a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu1, qx), bx)),
                              _mm256_set1_ps(sb * ws1), a10);
      }
      if (cnt > 1) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q1[b].q));
        const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q1[b].bias12));
        const float sb = s1[b];
        a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu0, qx), bx)),
                              _mm256_set1_ps(sb * ws0), a01);
        a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu1, qx), bx)),
                              _mm256_set1_ps(sb * ws1), a11);
      }
      if (cnt > 2) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q2[b].q));
        const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q2[b].bias12));
        const float sb = s2[b];
        a02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu0, qx), bx)),
                              _mm256_set1_ps(sb * ws0), a02);
        a12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu1, qx), bx)),
                              _mm256_set1_ps(sb * ws1), a12);
      }
      if (cnt > 3) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q3[b].q));
        const __m256i bx = _mm256_load_si256(reinterpret_cast<const __m256i*>(q3[b].bias12));
        const float sb = s3[b];
        a03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu0, qx), bx)),
                              _mm256_set1_ps(sb * ws0), a03);
        a13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, wu1, qx), bx)),
                              _mm256_set1_ps(sb * ws1), a13);
      }
    }
    y_out[static_cast<int64_t>(0) * y_stride + r_rel + 0] = hsum256_ps_avxvnni(a00);
    y_out[static_cast<int64_t>(0) * y_stride + r_rel + 1] = hsum256_ps_avxvnni(a10);
    if (cnt > 1) {
      y_out[static_cast<int64_t>(1) * y_stride + r_rel + 0] = hsum256_ps_avxvnni(a01);
      y_out[static_cast<int64_t>(1) * y_stride + r_rel + 1] = hsum256_ps_avxvnni(a11);
    }
    if (cnt > 2) {
      y_out[static_cast<int64_t>(2) * y_stride + r_rel + 0] = hsum256_ps_avxvnni(a02);
      y_out[static_cast<int64_t>(2) * y_stride + r_rel + 1] = hsum256_ps_avxvnni(a12);
    }
    if (cnt > 3) {
      y_out[static_cast<int64_t>(3) * y_stride + r_rel + 0] = hsum256_ps_avxvnni(a03);
      y_out[static_cast<int64_t>(3) * y_stride + r_rel + 1] = hsum256_ps_avxvnni(a13);
    }
  }
  if (r_rel < n_rows) {
    const uint8_t* w0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * 17;
      const __m256i wu = unpack_mxfp4_u8_avxvnni(w0 + boff, lut_u8, mask0f);
      const float ws = lut_sc[w0[boff]];
      a0 = dot_mxfp4_u8_avxvnni(wu, q0[b], s0[b] * ws, a0, zero);
      if (cnt > 1) a1 = dot_mxfp4_u8_avxvnni(wu, q1[b], s1[b] * ws, a1, zero);
      if (cnt > 2) a2 = dot_mxfp4_u8_avxvnni(wu, q2[b], s2[b] * ws, a2, zero);
      if (cnt > 3) a3 = dot_mxfp4_u8_avxvnni(wu, q3[b], s3[b] * ws, a3, zero);
    }
    y_out[static_cast<int64_t>(0) * y_stride + r_rel] = hsum256_ps_avxvnni(a0);
    if (cnt > 1) y_out[static_cast<int64_t>(1) * y_stride + r_rel] = hsum256_ps_avxvnni(a1);
    if (cnt > 2) y_out[static_cast<int64_t>(2) * y_stride + r_rel] = hsum256_ps_avxvnni(a2);
    if (cnt > 3) y_out[static_cast<int64_t>(3) * y_stride + r_rel] = hsum256_ps_avxvnni(a3);
  }
  if (apply_relu2) {
    for (int t = 0; t < cnt; ++t) {
      float* yt = y_out + static_cast<int64_t>(t) * y_stride;
      int i = 0;
      for (; i + 7 < n_rows; i += 8) _mm256_storeu_ps(yt + i, clamped_relu2_avxvnni(_mm256_loadu_ps(yt + i), clamp_c));
      for (; i < n_rows; ++i) yt[i] = clamped_relu2_scalar(yt[i], clamp_c);
    }
  }
}

// 1-row x 8-token VEX AVX-VNNI kernel: 1 weight unpack feeds 8 tokens (zero YMM spills, 8x weight reuse for C=16/prefill!).
void mxfp4_gemm_rows_q8_t8_avxvnni(const uint8_t* W, int row0, int n_rows, int K,
                                   const Mxfp4XQ8* const* xq_ptrs, const float* const* xs_ptrs, int cnt,
                                   float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  const int nb32 = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb32) * 17;
  const float* lut_sc = e8m0_half_lut();
  const __m256i lut_u8 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  const __m256i zero = _mm256_setzero_si256();
  const Mxfp4XQ8* q0 = xq_ptrs[0];
  const Mxfp4XQ8* q1 = (cnt > 1) ? xq_ptrs[1] : q0;
  const Mxfp4XQ8* q2 = (cnt > 2) ? xq_ptrs[2] : q0;
  const Mxfp4XQ8* q3 = (cnt > 3) ? xq_ptrs[3] : q0;
  const Mxfp4XQ8* q4 = (cnt > 4) ? xq_ptrs[4] : q0;
  const Mxfp4XQ8* q5 = (cnt > 5) ? xq_ptrs[5] : q0;
  const Mxfp4XQ8* q6 = (cnt > 6) ? xq_ptrs[6] : q0;
  const Mxfp4XQ8* q7 = (cnt > 7) ? xq_ptrs[7] : q0;
  const float* s0 = xs_ptrs[0];
  const float* s1 = (cnt > 1) ? xs_ptrs[1] : s0;
  const float* s2 = (cnt > 2) ? xs_ptrs[2] : s0;
  const float* s3 = (cnt > 3) ? xs_ptrs[3] : s0;
  const float* s4 = (cnt > 4) ? xs_ptrs[4] : s0;
  const float* s5 = (cnt > 5) ? xs_ptrs[5] : s0;
  const float* s6 = (cnt > 6) ? xs_ptrs[6] : s0;
  const float* s7 = (cnt > 7) ? xs_ptrs[7] : s0;

  for (int r_rel = 0; r_rel < n_rows; ++r_rel) {
    const uint8_t* w0 = W + static_cast<int64_t>(row0 + r_rel) * row_bytes;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
    for (int b = 0; b < nb32; ++b) {
      const int64_t boff = static_cast<int64_t>(b) * 17;
      if (b + 4 < nb32) _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + 68), _MM_HINT_T0);
      const __m256i wu = unpack_mxfp4_u8_avxvnni(w0 + boff, lut_u8, mask0f);
      const float ws = lut_sc[w0[boff]];
      a0 = dot_mxfp4_u8_avxvnni(wu, q0[b], s0[b] * ws, a0, zero);
      a1 = dot_mxfp4_u8_avxvnni(wu, q1[b], s1[b] * ws, a1, zero);
      a2 = dot_mxfp4_u8_avxvnni(wu, q2[b], s2[b] * ws, a2, zero);
      a3 = dot_mxfp4_u8_avxvnni(wu, q3[b], s3[b] * ws, a3, zero);
      a4 = dot_mxfp4_u8_avxvnni(wu, q4[b], s4[b] * ws, a4, zero);
      if (cnt > 5) a5 = dot_mxfp4_u8_avxvnni(wu, q5[b], s5[b] * ws, a5, zero);
      if (cnt > 6) a6 = dot_mxfp4_u8_avxvnni(wu, q6[b], s6[b] * ws, a6, zero);
      if (cnt > 7) a7 = dot_mxfp4_u8_avxvnni(wu, q7[b], s7[b] * ws, a7, zero);
    }
    y_out[static_cast<int64_t>(0) * y_stride + r_rel] = hsum256_ps_avxvnni(a0);
    y_out[static_cast<int64_t>(1) * y_stride + r_rel] = hsum256_ps_avxvnni(a1);
    y_out[static_cast<int64_t>(2) * y_stride + r_rel] = hsum256_ps_avxvnni(a2);
    y_out[static_cast<int64_t>(3) * y_stride + r_rel] = hsum256_ps_avxvnni(a3);
    y_out[static_cast<int64_t>(4) * y_stride + r_rel] = hsum256_ps_avxvnni(a4);
    if (cnt > 5) y_out[static_cast<int64_t>(5) * y_stride + r_rel] = hsum256_ps_avxvnni(a5);
    if (cnt > 6) y_out[static_cast<int64_t>(6) * y_stride + r_rel] = hsum256_ps_avxvnni(a6);
    if (cnt > 7) y_out[static_cast<int64_t>(7) * y_stride + r_rel] = hsum256_ps_avxvnni(a7);
  }
  if (apply_relu2) {
    for (int t = 0; t < cnt; ++t) {
      float* yt = y_out + static_cast<int64_t>(t) * y_stride;
      int i = 0;
      for (; i + 7 < n_rows; i += 8) _mm256_storeu_ps(yt + i, clamped_relu2_avxvnni(_mm256_loadu_ps(yt + i), clamp_c));
      for (; i < n_rows; ++i) yt[i] = clamped_relu2_scalar(yt[i], clamp_c);
    }
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif  // VX_M5_HAVE_AVXVNNI_INTRIN

#endif  // VX_M5_MXFP4_X86

// =================================================================================================
// Runtime Dispatch Wrappers
// =================================================================================================
inline void run_quant_unrot_q8(CpuIsa isa, const float* src, int K, Q8Data32* dst_q, float* dst_sc) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) { quantize_unrot_q8_avx2(src, K, dst_q, dst_sc); return; }
#else
  (void)isa;
#endif
  quantize_unrot_q8_scalar(src, K, dst_q, dst_sc);
}

inline void run_quant_vtq_rot_q8(CpuIsa isa, const float* src, int K, Q8Data32* dst_q, float* dst_sc) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) { quantize_vtq_rot_q8_avx2(src, K, dst_q, dst_sc); return; }
#else
  (void)isa;
#endif
  quantize_vtq_rot_q8_scalar(src, K, dst_q, dst_sc);
}

inline void run_quant_vtq_rot_q14(CpuIsa isa, const float* src, int K, Q14Split32* dst_q, float* dst_sc) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) { quantize_vtq_rot_q14_avx2(src, K, dst_q, dst_sc); return; }
#else
  (void)isa;
#endif
  quantize_vtq_rot_q14_scalar(src, K, dst_q, dst_sc);
}

inline void run_mxfp4_gemm_rows(CpuIsa isa, const uint8_t* W, int row0, int n_rows, int K,
                                const float* const* x_ptrs, int cn,
                                float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) {
    const bool use512_t4 = cpu_supports_avx512_mxfp4();
    for (int tb = 0; tb < cn; tb += 4) {
      const int cnt = std::min(4, cn - tb);
      float* dst = y_out + static_cast<int64_t>(tb) * y_stride;
      if (cnt == 1) {
        mxfp4_gemm_rows_t1_avx2(W, row0, n_rows, K, x_ptrs[tb], dst, apply_relu2, clamp_c);
      } else if (use512_t4) {
        mxfp4_gemm_rows_t4_avx512(W, row0, n_rows, K, x_ptrs + tb, cnt, dst, y_stride, apply_relu2, clamp_c);
      } else {
        mxfp4_gemm_rows_t4_avx2(W, row0, n_rows, K, x_ptrs + tb, cnt, dst, y_stride, apply_relu2, clamp_c);
      }
    }
    return;
  }
#else
  (void)isa;
#endif
  mxfp4_gemm_rows_scalar(W, row0, n_rows, K, x_ptrs, cn, y_out, y_stride, apply_relu2, clamp_c);
}

#if defined(VX_M5_MXFP4_X86)
inline void run_quant_mxfp4_xq8(const float* src, int K, Mxfp4XQ8* dst_q, float* dst_sc) {
  quantize_mxfp4_xq8_avx2(src, K, dst_q, dst_sc);
}

inline void run_mxfp4_gemm_rows_q8(const uint8_t* W, int row0, int n_rows, int K,
                                   const Mxfp4XQ8* const* q_ptrs, const float* const* s_ptrs, int cn,
                                   float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
#if VX_M5_HAVE_AVXVNNI_INTRIN
  if (cpu_supports_avx_vnni()) {
    int tb = 0;
    while (tb < cn) {
      const int rem = cn - tb;
      float* dst = y_out + static_cast<int64_t>(tb) * y_stride;
      if (rem == 1) {
        mxfp4_gemm_rows_q8_t1_avxvnni(W, row0, n_rows, K, q_ptrs[tb], s_ptrs[tb], dst, apply_relu2, clamp_c);
        tb += 1;
      } else if (rem >= 5) {
        const int cnt = std::min(8, rem);
        mxfp4_gemm_rows_q8_t8_avxvnni(W, row0, n_rows, K, q_ptrs + tb, s_ptrs + tb, cnt, dst, y_stride, apply_relu2, clamp_c);
        tb += cnt;
      } else {
        mxfp4_gemm_rows_q8_t4_avxvnni(W, row0, n_rows, K, q_ptrs + tb, s_ptrs + tb, rem, dst, y_stride, apply_relu2, clamp_c);
        tb += rem;
      }
    }
    return;
  }
#endif
  for (int tb = 0; tb < cn; tb += 4) {
    const int cnt = std::min(4, cn - tb);
    float* dst = y_out + static_cast<int64_t>(tb) * y_stride;
    if (cnt == 1) {
      mxfp4_gemm_rows_q8_t1_avx2(W, row0, n_rows, K, q_ptrs[tb], s_ptrs[tb], dst, apply_relu2, clamp_c);
    } else {
      mxfp4_gemm_rows_q8_t4_avx2(W, row0, n_rows, K, q_ptrs + tb, s_ptrs + tb, cnt, dst, y_stride, apply_relu2, clamp_c);
    }
  }
}
#endif

inline void run_mxfp4_nm_accum(CpuIsa isa, const uint8_t* W_nm, int D_lat,
                               const int32_t* act_idx, const float* act_hw, int n_act, int cn,
                               float* const* y_ptrs) {
  if (n_act <= 0) return;
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) {
    if (cpu_supports_avx512_mxfp4()) {
      mxfp4_nm_accum_avx512(W_nm, D_lat, act_idx, act_hw, n_act, cn, y_ptrs);
    } else {
      mxfp4_nm_accum_avx2(W_nm, D_lat, act_idx, act_hw, n_act, cn, y_ptrs);
    }
    return;
  }
#else
  (void)isa;
#endif
  mxfp4_nm_accum_scalar(W_nm, D_lat, act_idx, act_hw, n_act, cn, y_ptrs);
}

inline float run_q2opt_dot_q8(CpuIsa isa, const uint8_t* w_row, const Q8Data32* qx, const float* sx, int K) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) {
    if (cpu_supports_avx512_vnni()) return q2opt_dot_q8_vnni(w_row, qx, sx, K);
    return q2opt_dot_q8_avx2(w_row, qx, sx, K);
  }
#else
  (void)isa;
#endif
  return q2opt_dot_q8_scalar(w_row, qx, sx, K);
}

inline void run_q2opt_dot_q8_multi(CpuIsa isa, const uint8_t* w_row,
                                   const Q8Data32* const* qx_ptrs, const float* const* sx_ptrs,
                                   int cnt, int K, float* out) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) {
    const bool use_vnni = cpu_supports_avx512_vnni();
    for (int tb = 0; tb < cnt; tb += 4) {
      const int n = std::min(4, cnt - tb);
      if (use_vnni) q2opt_dot_q8_multi_vnni(w_row, qx_ptrs + tb, sx_ptrs + tb, n, K, out + tb);
      else q2opt_dot_q8_multi_avx2(w_row, qx_ptrs + tb, sx_ptrs + tb, n, K, out + tb);
    }
    return;
  }
#else
  (void)isa;
#endif
  for (int t = 0; t < cnt; ++t) out[t] = q2opt_dot_q8_scalar(w_row, qx_ptrs[t], sx_ptrs[t], K);
}

inline void run_q2opt_dot_q8_2rows(CpuIsa isa, const uint8_t* w0, const uint8_t* w1,
                                   const Q8Data32* qx, const float* sx, int K, float& o0, float& o1) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) {
    if (cpu_supports_avx512_vnni()) { q2opt_dot_q8_2rows_vnni(w0, w1, qx, sx, K, o0, o1); return; }
    q2opt_dot_q8_2rows_avx2(w0, w1, qx, sx, K, o0, o1);
    return;
  }
#else
  (void)isa;
#endif
  o0 = q2opt_dot_q8_scalar(w0, qx, sx, K);
  o1 = q2opt_dot_q8_scalar(w1, qx, sx, K);
}

inline void run_clamped_relu2_vec(CpuIsa isa, const float* src, float* dst, int n, float clamp_c) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) { clamped_relu2_vec_avx2(src, dst, n, clamp_c); return; }
#else
  (void)isa;
#endif
  for (int i = 0; i < n; ++i) dst[i] = clamped_relu2_scalar(src[i], clamp_c);
}

template <int TYPE>
inline void run_vtq_gemm_rows_q8_t(CpuIsa isa, const uint8_t* W, int row0, int n_rows, int K,
                                   const Q8Data32* const* q_ptrs, const float* const* s_ptrs, int cn,
                                   float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) {
    const bool use_vnni = cpu_supports_avx512_vnni();
    for (int tb = 0; tb < cn; tb += 4) {
      const int cnt = std::min(4, cn - tb);
      float* dst = y_out + static_cast<int64_t>(tb) * y_stride;
      if (use_vnni) {
        vtq_gemm_rows_q8_vnni<TYPE>(W, row0, n_rows, K, q_ptrs + tb, s_ptrs + tb, cnt, dst, y_stride, apply_relu2, clamp_c);
      } else {
        vtq_gemm_rows_q8_avx2<TYPE>(W, row0, n_rows, K, q_ptrs + tb, s_ptrs + tb, cnt, dst, y_stride, apply_relu2, clamp_c);
      }
    }
    return;
  }
#else
  (void)isa;
#endif
  vtq_gemm_rows_q8_scalar<TYPE>(W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride, apply_relu2, clamp_c);
}

inline void run_vtq_gemm_rows_q8(CpuIsa isa, CpuWeightFmt fmt, const uint8_t* W, int row0, int n_rows, int K,
                                 const Q8Data32* const* q_ptrs, const float* const* s_ptrs, int cn,
                                 float* y_out, int y_stride, bool apply_relu2, float clamp_c) {
  switch (fmt) {
    case CpuWeightFmt::VtqT2:   run_vtq_gemm_rows_q8_t<vx::quant::vtq::kVTQ_T2>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride, apply_relu2, clamp_c); break;
    case CpuWeightFmt::VtqT2P5: run_vtq_gemm_rows_q8_t<vx::quant::vtq::kVTQ_T2P5>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride, apply_relu2, clamp_c); break;
    case CpuWeightFmt::VtqT3:   run_vtq_gemm_rows_q8_t<vx::quant::vtq::kVTQ_T3>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride, apply_relu2, clamp_c); break;
    case CpuWeightFmt::VtqT3P5: run_vtq_gemm_rows_q8_t<vx::quant::vtq::kVTQ_T3P5>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride, apply_relu2, clamp_c); break;
    case CpuWeightFmt::VtqT4:   run_vtq_gemm_rows_q8_t<vx::quant::vtq::kVTQ_T4>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride, apply_relu2, clamp_c); break;
    case CpuWeightFmt::VtqT5:   run_vtq_gemm_rows_q8_t<vx::quant::vtq::kVTQ_T5>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride, apply_relu2, clamp_c); break;
    default: break;
  }
}

template <int TYPE>
inline void run_vtq_gemm_rows_q14_t(CpuIsa isa, const uint8_t* W, int row0, int n_rows, int K,
                                    const Q14Split32* const* q_ptrs, const float* const* s_ptrs, int cn,
                                    float* y_out, int y_stride) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) {
    const bool use_vnni = cpu_supports_avx512_vnni();
    for (int tb = 0; tb < cn; tb += 4) {
      const int cnt = std::min(4, cn - tb);
      float* dst = y_out + static_cast<int64_t>(tb) * y_stride;
      if (use_vnni) {
        vtq_gemm_rows_q14_vnni<TYPE>(W, row0, n_rows, K, q_ptrs + tb, s_ptrs + tb, cnt, dst, y_stride);
      } else {
        vtq_gemm_rows_q14_avx2<TYPE>(W, row0, n_rows, K, q_ptrs + tb, s_ptrs + tb, cnt, dst, y_stride);
      }
    }
    return;
  }
#else
  (void)isa;
#endif
  vtq_gemm_rows_q14_scalar<TYPE>(W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride);
}

inline void run_vtq_gemm_rows_q14(CpuIsa isa, CpuWeightFmt fmt, const uint8_t* W, int row0, int n_rows, int K,
                                  const Q14Split32* const* q_ptrs, const float* const* s_ptrs, int cn,
                                  float* y_out, int y_stride) {
  switch (fmt) {
    case CpuWeightFmt::VtqT2:   run_vtq_gemm_rows_q14_t<vx::quant::vtq::kVTQ_T2>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride); break;
    case CpuWeightFmt::VtqT2P5: run_vtq_gemm_rows_q14_t<vx::quant::vtq::kVTQ_T2P5>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride); break;
    case CpuWeightFmt::VtqT3:   run_vtq_gemm_rows_q14_t<vx::quant::vtq::kVTQ_T3>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride); break;
    case CpuWeightFmt::VtqT3P5: run_vtq_gemm_rows_q14_t<vx::quant::vtq::kVTQ_T3P5>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride); break;
    case CpuWeightFmt::VtqT4:   run_vtq_gemm_rows_q14_t<vx::quant::vtq::kVTQ_T4>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride); break;
    case CpuWeightFmt::VtqT5:   run_vtq_gemm_rows_q14_t<vx::quant::vtq::kVTQ_T5>(isa, W, row0, n_rows, K, q_ptrs, s_ptrs, cn, y_out, y_stride); break;
    default: break;
  }
}

inline void run_axpy(CpuIsa isa, float* dst, const float* src, float w, int n) {
#if defined(VX_M5_MXFP4_X86)
  if (isa != CpuIsa::Scalar) {
    if (cpu_supports_avx512_mxfp4()) axpy_avx512(dst, src, w, n);
    else axpy_avx2(dst, src, w, n);
    return;
  }
#else
  (void)isa;
#endif
  for (int i = 0; i < n; ++i) dst[i] = std::fmaf(w, src[i], dst[i]);
}

// =================================================================================================
// Persistent Worker Pool Data Structures
// =================================================================================================
struct alignas(64) CacheLineAtomicInt {
  std::atomic<int> v{0};
};
struct alignas(64) CacheLineAtomicU64 {
  std::atomic<uint64_t> v{0};
};
struct alignas(64) CacheLineAtomicI64 {
  std::atomic<int64_t> v{0};
};

struct ShardTask {
  int exp_idx = 0;
  int row0 = 0;
  int n_rows = 0;
};

struct alignas(64) WorkerState {
  std::vector<float> z_local;
  std::vector<float> y_buf;
  std::vector<float> scratch_h;
  std::vector<float> scratch_f;
  uint64_t st_total = 0;
  uint64_t st_exact_zero = 0;
  uint64_t st_skipped_dn = 0;
  uint64_t st_refined_up = 0;
};

}  // namespace

struct Mxfp4CpuPool::Impl {
  int n_threads = 1;
  CpuIsa isa = CpuIsa::Scalar;
  std::vector<platform::LogicalCpu> pin_targets;
  std::vector<std::thread> threads;
  std::vector<WorkerState> wstates;

  std::mutex mtx;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  std::atomic<bool> stop_flag{false};

  CacheLineAtomicU64 job_gen;
  CacheLineAtomicU64 done_gen;
  CacheLineAtomicInt active_workers;
  CacheLineAtomicInt sleeping_workers;
  CacheLineAtomicInt waiting_done;
  CacheLineAtomicInt next_up_task;
  CacheLineAtomicInt bar1_done;
  CacheLineAtomicInt next_prep_cell;
  CacheLineAtomicInt bar2_done;
  CacheLineAtomicInt next_nm_task;
  CacheLineAtomicInt next_dn_task;
  CacheLineAtomicI64 worker_done_ns;

  BatchJob job{};
  int64_t t_start_ns = 0;
  bool in_flight = false;
  int max_eff_ff = 0;
  bool has_prep_pass = false;
  bool has_nm_dn = false;
  bool has_fused_nm = false;

  std::vector<float> sh_h;  // [n_cells, max_eff_ff]
  std::vector<ShardTask> up_tasks;
  std::vector<ShardTask> fused_nm_tasks;  // Pack #5K-1PASS: ZERO-barrier L1-fused Up + (tile Q2opt) + ReLU^2 + Mxfp4Nm!
  std::vector<ShardTask> nm_tasks;        // 2-pass 128-neuron tiles when global dn_tau / dn_topk threshold is active
  std::vector<ShardTask> dn_tasks;
  CacheLineAtomicInt next_fused_nm_task{};
  std::vector<int> cell_exp_idx;        // [n_cells]
  std::vector<float> cell_up_res_th;    // [n_cells] per-cell Q2opt score threshold (<0 = off, 0 = all > 0)
  std::vector<float> cell_dn_thresh;    // [n_cells] per-cell Mxfp4Nm threshold (0.0 = exact h>0)

  // Pre-quantized input activations for VTQ Up, Q2opt residual Up, and fast Q8 MXFP4 Up
  std::vector<Q8Data32> x_rot_q8;
  std::vector<float> x_rot_sc;
  std::vector<Q8Data32> x_unrot_q8;
  std::vector<float> x_unrot_sc;
#if defined(VX_M5_MXFP4_X86)
  std::vector<Mxfp4XQ8> x_mxfp4_q8;
  std::vector<float> x_mxfp4_sc;
#endif
  bool has_mxfp4_q8_up = false;
  int d_nb32 = 0;

  // Pre-quantized intermediate activations for VTQ Down (R_64 + Q14Split32)
  std::vector<Q14Split32> h_rot_q14;
  std::vector<float> h_rot_sc;
  int h_nb32_stride = 0;

  // Cumulative live ReLU^2 sparsity telemetry
  std::mutex stats_mtx;
  SparsityStats cum_stats{};

  Impl(int nt, CpuIsa in_isa) : n_threads(std::max(1, nt)), isa(in_isa) {
    const auto ci = platform::cpu_info();
    std::vector<int> seen_core;
    auto collect = [&](bool only_p) {
      for (const auto& c : ci.cpus) {
        if (only_p && c.kind != platform::CoreKind::Performance) continue;
        if (std::find(seen_core.begin(), seen_core.end(), c.core) == seen_core.end()) {
          seen_core.push_back(c.core);
          pin_targets.push_back(c);
        }
      }
    };
    if (ci.hybrid) collect(true);
    collect(false);
    // Pack #5K-Live: Strided pinning across all physical cores on non-hybrid multi-CCD servers
    // unlocks full multi-CCD L3 cache & DDR5 memory channels (+28%..+48% measured on EPYC 9754).
    int pin_mode = ci.hybrid ? 1 : 2;
    if (const char* pe = std::getenv("VX_M5_CPU_PIN"); pe && *pe) {
      pin_mode = std::atoi(pe);
    }
    if (pin_mode == 0) {
      pin_targets.clear();
    } else if (static_cast<int>(pin_targets.size()) > n_threads) {
      pin_targets.erase(pin_targets.begin());
      const int avail = static_cast<int>(pin_targets.size());
      if (pin_mode == 2 && avail > n_threads) {
        std::vector<platform::LogicalCpu> spread;
        spread.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
          const int idx = static_cast<int>((static_cast<int64_t>(t) * avail) / n_threads);
          spread.push_back(pin_targets[static_cast<size_t>(idx)]);
        }
        pin_targets = std::move(spread);
      }
    }
    wstates.resize(static_cast<size_t>(n_threads));
    threads.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
      threads.emplace_back([this, t]() { worker_loop(t); });
    }
  }

  ~Impl() {
    if (in_flight) (void)wait_impl();
    stop_flag.store(true, std::memory_order_seq_cst);
    {
      std::lock_guard<std::mutex> lk(mtx);
      cv_start.notify_all();
    }
    for (auto& th : threads) {
      if (th.joinable()) th.join();
    }
  }

  inline void sync_barrier(CacheLineAtomicInt& bar) {
    if (n_threads > 1) {
      if (bar.v.fetch_add(1, std::memory_order_acq_rel) + 1 < n_threads) {
        while (bar.v.load(std::memory_order_acquire) < n_threads) cpu_pause();
      }
    }
  }

  void run_worker_job(int tid) {
    WorkerState& ws = wstates[static_cast<size_t>(tid)];
    const int R = job.R;
    const int D = job.D_lat;
    const int F_stride = max_eff_ff;
    const size_t z_need = static_cast<size_t>(R) * static_cast<size_t>(D);
    if (ws.z_local.size() < z_need) ws.z_local.resize(z_need);
    std::memset(ws.z_local.data(), 0, z_need * sizeof(float));
    ws.st_total = ws.st_exact_zero = ws.st_skipped_dn = ws.st_refined_up = 0;

    std::vector<const float*> x_ptrs;
    std::vector<const Q8Data32*> q8_ptrs;
#if defined(VX_M5_MXFP4_X86)
    std::vector<const Mxfp4XQ8*> mxfp4_q8_ptrs;
#endif
    std::vector<const Q14Split32*> q14_ptrs;
    std::vector<const float*> sc_ptrs;
    std::vector<float*> y_acc_ptrs;

    // ---------------------------------------------------------------------------------------------
    // Pack #5K-1PASS: True ZERO-Barrier L1-Fused 128-Neuron Tile Execution!
    //   Runs W_up -> (optional tile-local top-k% Q2opt) -> ReLU^2 -> Mxfp4Nm W_dn in 1 single pass!
    //   ZERO bar1/bar2 barriers, ZERO sh_h DRAM round-trip, ZERO global 6144-float nth_element!
    // ---------------------------------------------------------------------------------------------
    if (has_fused_nm) {
      const int n_fnm = static_cast<int>(fused_nm_tasks.size());
      const int64_t up_res_rb = static_cast<int64_t>(D >> 7) * 34;
      float tile_z_loc[128 * 8];
      float tile_h_loc[128 * 8];
      int32_t loc_idx[128];
      float loc_hw[128 * 8];
      float sc_buf[128];
      int32_t res_j_buf[128];
      float res_z_buf[128];
      std::vector<float> dyn_z, dyn_h, dyn_hw;
      const Q8Data32* qx_multi[16];
      const float* sx_multi[16];
      int t_multi[16];
      float dz_multi[16];
      float thr_loc[16];
      std::vector<float> thr_dyn;

      for (;;) {
        const int idx = next_fused_nm_task.v.fetch_add(1, std::memory_order_relaxed);
        if (idx >= n_fnm) break;
        const ShardTask& tk = fused_nm_tasks[static_cast<size_t>(idx)];
        const HostMxfp4ExpertDesc& ex = job.experts[tk.exp_idx];
        const int c_beg = job.starts[tk.exp_idx];
        const int cn = job.starts[tk.exp_idx + 1] - c_beg;
        if (cn <= 0 || !ex.up_ptr || !ex.dn_ptr || tk.n_rows <= 0) continue;

        const bool do_res = (ex.up_res_q2_ptr != nullptr && job.up_res_topk_pct > 0);
        const int nr = tk.n_rows;
        float* tz = (cn <= 8) ? tile_z_loc : (dyn_z.resize(static_cast<size_t>(cn) * 128), dyn_z.data());
        float* hw_buf = (cn <= 8) ? loc_hw : (dyn_hw.resize(static_cast<size_t>(nr) * static_cast<size_t>(cn)), dyn_hw.data());

        // 1. W_up directly into L1-resident tile_z [cn, nr]!
        if (is_vtq_fmt(ex.up_fmt)) {
          q8_ptrs.resize(static_cast<size_t>(cn));
          sc_ptrs.resize(static_cast<size_t>(cn));
          for (int i = 0; i < cn; ++i) {
            const int rw = job.cell_row[c_beg + i];
            q8_ptrs[static_cast<size_t>(i)] = x_rot_q8.data() + static_cast<int64_t>(rw) * d_nb32;
            sc_ptrs[static_cast<size_t>(i)] = x_rot_sc.data() + static_cast<int64_t>(rw) * d_nb32;
          }
          run_vtq_gemm_rows_q8(isa, ex.up_fmt, ex.up_ptr, tk.row0, nr, D,
                               q8_ptrs.data(), sc_ptrs.data(), cn, tz, nr, !do_res, job.clamp_c);
#if defined(VX_M5_MXFP4_X86)
        } else if (has_mxfp4_q8_up && ex.up_fmt == CpuWeightFmt::Mxfp4Row) {
          mxfp4_q8_ptrs.resize(static_cast<size_t>(cn));
          sc_ptrs.resize(static_cast<size_t>(cn));
          for (int i = 0; i < cn; ++i) {
            const int rw = job.cell_row[c_beg + i];
            mxfp4_q8_ptrs[static_cast<size_t>(i)] = x_mxfp4_q8.data() + static_cast<int64_t>(rw) * d_nb32;
            sc_ptrs[static_cast<size_t>(i)] = x_mxfp4_sc.data() + static_cast<int64_t>(rw) * d_nb32;
          }
          run_mxfp4_gemm_rows_q8(ex.up_ptr, tk.row0, nr, D,
                                 mxfp4_q8_ptrs.data(), sc_ptrs.data(), cn, tz, nr, !do_res, job.clamp_c);
#endif
        } else {
          x_ptrs.resize(static_cast<size_t>(cn));
          for (int i = 0; i < cn; ++i) {
            const int rw = job.cell_row[c_beg + i];
            x_ptrs[static_cast<size_t>(i)] = job.z_in + static_cast<int64_t>(rw) * D;
          }
          run_mxfp4_gemm_rows(isa, ex.up_ptr, tk.row0, nr, D,
                              x_ptrs.data(), cn, tz, nr, !do_res, job.clamp_c);
        }

        const float* dn_norm = ex.dn_norm_ptr;
        int n_act = 0;
        uint64_t ez = 0, sk = 0, ru = 0;

        if (cn == 1) {
          const float cw = job.cell_w[c_beg];
          if (!do_res) {
            for (int k = 0; k < nr; ++k) {
              const float h = tz[k];
              if (h > 0.0f) {
                loc_idx[n_act] = static_cast<int32_t>(tk.row0 + k);
                hw_buf[n_act] = h * cw;
                ++n_act;
              } else {
                ++ez;
              }
            }
            sk = ez;
          } else {
            // L1 tile-local top-k% Q2opt refinement (< 40 ns nth_element on <= 64 positive floats in L1!)
            run_clamped_relu2_vec(isa, tz, tile_h_loc, nr, job.clamp_c);
            int n_pos = 0;
            if (dn_norm) {
              for (int k = 0; k < nr; ++k) {
                const float hb = tile_h_loc[k];
                if (hb > 0.0f) sc_buf[n_pos++] = hb * dn_norm[tk.row0 + k];
              }
            } else {
              for (int k = 0; k < nr; ++k) {
                if (tile_h_loc[k] > 0.0f) sc_buf[n_pos++] = tz[k];
              }
            }
            float res_th = 0.0f;
            if (n_pos == 0) {
              res_th = std::numeric_limits<float>::infinity();
            } else if (job.up_res_topk_pct < 100) {
              const int k_want = std::min(n_pos, std::max(1, (nr * job.up_res_topk_pct + 50) / 100));
              if (k_want < n_pos) {
                std::nth_element(sc_buf, sc_buf + (k_want - 1), sc_buf + n_pos, std::greater<float>{});
                res_th = sc_buf[k_want - 1];
              }
            }
            int n_res = 0;
            if (n_pos > 0) {
              for (int k = 0; k < nr; ++k) {
                const float hb = tile_h_loc[k];
                if (hb > 0.0f) {
                  const float sc = dn_norm ? (hb * dn_norm[tk.row0 + k]) : tz[k];
                  if (res_th <= 0.0f || sc >= res_th) {
                    res_j_buf[n_res] = k;
                    res_z_buf[n_res] = tz[k];
                    ++n_res;
                  }
                }
              }
            }
            if (n_res > 0) {
              const int rw = job.cell_row[c_beg];
              const Q8Data32* qx = x_unrot_q8.data() + static_cast<int64_t>(rw) * d_nb32;
              const float* sx = x_unrot_sc.data() + static_cast<int64_t>(rw) * d_nb32;
              int ri = 0;
              for (; ri + 1 < n_res; ri += 2) {
                const int k0 = res_j_buf[ri], k1 = res_j_buf[ri + 1];
                float dz0 = 0.0f, dz1 = 0.0f;
                run_q2opt_dot_q8_2rows(isa,
                                       ex.up_res_q2_ptr + static_cast<int64_t>(tk.row0 + k0) * up_res_rb,
                                       ex.up_res_q2_ptr + static_cast<int64_t>(tk.row0 + k1) * up_res_rb,
                                       qx, sx, D, dz0, dz1);
                tile_h_loc[k0] = clamped_relu2_scalar(res_z_buf[ri] + dz0, job.clamp_c);
                tile_h_loc[k1] = clamped_relu2_scalar(res_z_buf[ri + 1] + dz1, job.clamp_c);
              }
              if (ri < n_res) {
                const int k0 = res_j_buf[ri];
                const float dz = run_q2opt_dot_q8(isa, ex.up_res_q2_ptr + static_cast<int64_t>(tk.row0 + k0) * up_res_rb, qx, sx, D);
                tile_h_loc[k0] = clamped_relu2_scalar(res_z_buf[ri] + dz, job.clamp_c);
              }
              ru += static_cast<uint64_t>(n_res);
            }
            for (int k = 0; k < nr; ++k) {
              const float h = tile_h_loc[k];
              if (h > 0.0f) {
                loc_idx[n_act] = static_cast<int32_t>(tk.row0 + k);
                hw_buf[n_act] = h * cw;
                ++n_act;
              } else {
                ++ez;
              }
            }
            sk = ez;
          }
        } else {
          // Multi-token (cn > 1) L1-fused tile
          float* th = nullptr;
          float* rth_arr = nullptr;
          if (do_res) {
            th = (cn <= 8) ? tile_h_loc : (dyn_h.resize(static_cast<size_t>(cn) * 128), dyn_h.data());
            rth_arr = (cn <= 16) ? thr_loc : (thr_dyn.resize(static_cast<size_t>(cn)), thr_dyn.data());
            for (int t = 0; t < cn; ++t) {
              const float* zt = tz + static_cast<int64_t>(t) * nr;
              float* ht = th + static_cast<int64_t>(t) * nr;
              run_clamped_relu2_vec(isa, zt, ht, nr, job.clamp_c);
              int n_pos = 0;
              if (dn_norm) {
                for (int k = 0; k < nr; ++k) {
                  if (ht[k] > 0.0f) sc_buf[n_pos++] = ht[k] * dn_norm[tk.row0 + k];
                }
              } else {
                for (int k = 0; k < nr; ++k) {
                  if (ht[k] > 0.0f) sc_buf[n_pos++] = zt[k];
                }
              }
              float rth = 0.0f;
              if (n_pos == 0) {
                rth = std::numeric_limits<float>::infinity();
              } else if (job.up_res_topk_pct < 100) {
                const int k_want = std::min(n_pos, std::max(1, (nr * job.up_res_topk_pct + 50) / 100));
                if (k_want < n_pos) {
                  std::nth_element(sc_buf, sc_buf + (k_want - 1), sc_buf + n_pos, std::greater<float>{});
                  rth = sc_buf[k_want - 1];
                }
              }
              rth_arr[t] = rth;
            }
          }
          for (int k = 0; k < nr; ++k) {
            const int j = tk.row0 + k;
            bool any_act = false;
            float* dst_hw = hw_buf + static_cast<int64_t>(n_act) * cn;
            if (!do_res) {
              for (int t = 0; t < cn; ++t) {
                const float h = tz[static_cast<int64_t>(t) * nr + k];
                if (h > 0.0f) {
                  dst_hw[t] = h * job.cell_w[c_beg + t];
                  any_act = true;
                } else {
                  dst_hw[t] = 0.0f;
                  ++ez;
                  ++sk;
                }
              }
            } else {
              int k_res = 0;
              for (int t = 0; t < cn; ++t) {
                const float hb = th[static_cast<int64_t>(t) * nr + k];
                if (hb > 0.0f) {
                  const float sc = dn_norm ? (hb * dn_norm[j]) : tz[static_cast<int64_t>(t) * nr + k];
                  if (rth_arr[t] <= 0.0f || sc >= rth_arr[t]) {
                    if (k_res < 16) {
                      const int rw = job.cell_row[c_beg + t];
                      qx_multi[k_res] = x_unrot_q8.data() + static_cast<int64_t>(rw) * d_nb32;
                      sx_multi[k_res] = x_unrot_sc.data() + static_cast<int64_t>(rw) * d_nb32;
                      t_multi[k_res] = t;
                      ++k_res;
                    } else {
                      const int rw = job.cell_row[c_beg + t];
                      const float dz = run_q2opt_dot_q8(isa, ex.up_res_q2_ptr + static_cast<int64_t>(j) * up_res_rb,
                                                        x_unrot_q8.data() + static_cast<int64_t>(rw) * d_nb32,
                                                        x_unrot_sc.data() + static_cast<int64_t>(rw) * d_nb32, D);
                      th[static_cast<int64_t>(t) * nr + k] = clamped_relu2_scalar(tz[static_cast<int64_t>(t) * nr + k] + dz, job.clamp_c);
                      ++ru;
                    }
                  }
                }
              }
              if (k_res > 0) {
                const uint8_t* w_q2 = ex.up_res_q2_ptr + static_cast<int64_t>(j) * up_res_rb;
                if (k_res == 1) {
                  const int t = t_multi[0];
                  th[static_cast<int64_t>(t) * nr + k] =
                      clamped_relu2_scalar(tz[static_cast<int64_t>(t) * nr + k] + run_q2opt_dot_q8(isa, w_q2, qx_multi[0], sx_multi[0], D), job.clamp_c);
                } else {
                  run_q2opt_dot_q8_multi(isa, w_q2, qx_multi, sx_multi, k_res, D, dz_multi);
                  for (int m = 0; m < k_res; ++m) {
                    const int t = t_multi[m];
                    th[static_cast<int64_t>(t) * nr + k] = clamped_relu2_scalar(tz[static_cast<int64_t>(t) * nr + k] + dz_multi[m], job.clamp_c);
                  }
                }
                ru += static_cast<uint64_t>(k_res);
              }
              for (int t = 0; t < cn; ++t) {
                const float h = th[static_cast<int64_t>(t) * nr + k];
                if (h > 0.0f) {
                  dst_hw[t] = h * job.cell_w[c_beg + t];
                  any_act = true;
                } else {
                  dst_hw[t] = 0.0f;
                  ++ez;
                  ++sk;
                }
              }
            }
            if (any_act) {
              loc_idx[n_act] = static_cast<int32_t>(j);
              ++n_act;
            }
          }
        }
        if (job.collect_sparsity) {
          ws.st_total += static_cast<uint64_t>(cn) * static_cast<uint64_t>(nr);
          ws.st_exact_zero += ez;
          ws.st_skipped_dn += sk;
          ws.st_refined_up += ru;
        }
        if (n_act > 0) {
          y_acc_ptrs.resize(static_cast<size_t>(cn));
          for (int i = 0; i < cn; ++i) {
            y_acc_ptrs[static_cast<size_t>(i)] = ws.z_local.data() + static_cast<int64_t>(job.cell_row[c_beg + i]) * D;
          }
          run_mxfp4_nm_accum(isa, ex.dn_ptr, D, loc_idx, hw_buf, n_act, cn, y_acc_ptrs.data());
        }
      }
    }

    // ---------------------------------------------------------------------------------------------
    // Phase 1: Parallel Base Up Pass (MXFP4 Row, Canonical VTQ, or global-threshold Mxfp4Nm)
    // ---------------------------------------------------------------------------------------------
    const int n_up = static_cast<int>(up_tasks.size());
    if (n_up > 0) {
      for (;;) {
        const int idx = next_up_task.v.fetch_add(1, std::memory_order_relaxed);
        if (idx >= n_up) break;
        const ShardTask& tk = up_tasks[static_cast<size_t>(idx)];
        const HostMxfp4ExpertDesc& ex = job.experts[tk.exp_idx];
        const int c_beg = job.starts[tk.exp_idx];
        const int c_end = job.starts[tk.exp_idx + 1];
        const int cn = c_end - c_beg;
        if (cn <= 0 || !ex.up_ptr) continue;

        const bool defer_relu = (ex.up_res_q2_ptr != nullptr && job.up_res_topk_pct > 0);
        float* dst_base = sh_h.data() + static_cast<int64_t>(c_beg) * F_stride + tk.row0;
        if (is_vtq_fmt(ex.up_fmt)) {
          q8_ptrs.resize(static_cast<size_t>(cn));
          sc_ptrs.resize(static_cast<size_t>(cn));
          for (int i = 0; i < cn; ++i) {
            const int rw = job.cell_row[c_beg + i];
            q8_ptrs[static_cast<size_t>(i)] = x_rot_q8.data() + static_cast<int64_t>(rw) * d_nb32;
            sc_ptrs[static_cast<size_t>(i)] = x_rot_sc.data() + static_cast<int64_t>(rw) * d_nb32;
          }
          run_vtq_gemm_rows_q8(isa, ex.up_fmt, ex.up_ptr, tk.row0, tk.n_rows, D,
                               q8_ptrs.data(), sc_ptrs.data(), cn, dst_base, F_stride, !defer_relu, job.clamp_c);
#if defined(VX_M5_MXFP4_X86)
        } else if (has_mxfp4_q8_up && ex.up_fmt == CpuWeightFmt::Mxfp4Row) {
          mxfp4_q8_ptrs.resize(static_cast<size_t>(cn));
          sc_ptrs.resize(static_cast<size_t>(cn));
          for (int i = 0; i < cn; ++i) {
            const int rw = job.cell_row[c_beg + i];
            mxfp4_q8_ptrs[static_cast<size_t>(i)] = x_mxfp4_q8.data() + static_cast<int64_t>(rw) * d_nb32;
            sc_ptrs[static_cast<size_t>(i)] = x_mxfp4_sc.data() + static_cast<int64_t>(rw) * d_nb32;
          }
          run_mxfp4_gemm_rows_q8(ex.up_ptr, tk.row0, tk.n_rows, D,
                                 mxfp4_q8_ptrs.data(), sc_ptrs.data(), cn, dst_base, F_stride, !defer_relu, job.clamp_c);
#endif
        } else {
          x_ptrs.resize(static_cast<size_t>(cn));
          for (int i = 0; i < cn; ++i) {
            const int rw = job.cell_row[c_beg + i];
            x_ptrs[static_cast<size_t>(i)] = job.z_in + static_cast<int64_t>(rw) * D;
          }
          run_mxfp4_gemm_rows(isa, ex.up_ptr, tk.row0, tk.n_rows, D,
                              x_ptrs.data(), cn, dst_base, F_stride, !defer_relu, job.clamp_c);
        }
      }

      sync_barrier(bar1_done);
    }

    // ---------------------------------------------------------------------------------------------
    // Phase 1B (SINGLE unified prep pass! Skipped completely for Mxfp4Row and exact h>0 Mxfp4Nm!):
    //   - Computes 1 scalar Q2opt threshold cell_up_res_th[c] (float-only nth_element, NO std::sort!)
    //   - Computes 1 scalar Mxfp4Nm threshold cell_dn_thresh[c] (when tau>0 or dn_topk_pct>0)
    //   - Quantizes VTQ Down Q14Split32 (when is_vtq_fmt(dn_fmt))
    // ---------------------------------------------------------------------------------------------
    if (has_prep_pass) {
      const int n_cells = job.n_cells;
      const int64_t up_res_rb = static_cast<int64_t>(D >> 7) * 34;
      for (;;) {
        const int c = next_prep_cell.v.fetch_add(1, std::memory_order_relaxed);
        if (c >= n_cells) break;
        const int e = cell_exp_idx[static_cast<size_t>(c)];
        const HostMxfp4ExpertDesc& ex = job.experts[e];
        if (ex.eff_ff <= 0) continue;
        const int F = ex.eff_ff;
        float* h_row = sh_h.data() + static_cast<int64_t>(c) * F_stride;
        const float* dn_norm = ex.dn_norm_ptr;
        const bool do_res = (ex.up_res_q2_ptr != nullptr && job.up_res_topk_pct > 0);
        const bool is_nm = (ex.dn_fmt == CpuWeightFmt::Mxfp4Nm);
        const bool want_dn_th = is_nm && (job.dn_skip_tau > 0.0f || (job.dn_topk_pct > 0 && job.dn_topk_pct < 100));

        // Base h values (for deferred-relu experts, compute vectorized clamped_relu2 into scratch_h!)
        const float* h_base = h_row;
        if (do_res) {
          if (static_cast<int>(ws.scratch_h.size()) < F) ws.scratch_h.resize(static_cast<size_t>(F));
          run_clamped_relu2_vec(isa, h_row, ws.scratch_h.data(), F, job.clamp_c);
          h_base = ws.scratch_h.data();

          // Find scalar Q2opt threshold (0.0f => refine all z>0)
          float res_th = 0.0f;
          if (job.up_res_topk_pct < 100) {
            ws.scratch_f.clear();
            ws.scratch_f.reserve(static_cast<size_t>(F / 2 + 64));
            if (dn_norm) {
              for (int j = 0; j < F; ++j) {
                const float h = h_base[j];
                if (h > 0.0f) ws.scratch_f.push_back(h * dn_norm[j]);
              }
            } else {
              for (int j = 0; j < F; ++j) {
                const float z = h_row[j];
                if (z > 0.0f) ws.scratch_f.push_back(z);
              }
            }
            const int n_pos = static_cast<int>(ws.scratch_f.size());
            const int k_want = std::min(n_pos, std::max(1, (F * job.up_res_topk_pct + 50) / 100));
            if (k_want > 0 && k_want < n_pos) {
              std::nth_element(ws.scratch_f.begin(), ws.scratch_f.begin() + (k_want - 1), ws.scratch_f.end(),
                               std::greater<float>{});
              res_th = ws.scratch_f[static_cast<size_t>(k_want - 1)];
            } else if (n_pos == 0) {
              res_th = std::numeric_limits<float>::infinity();
            }
          }
          cell_up_res_th[static_cast<size_t>(c)] = res_th;

          // If Down is NOT Mxfp4Nm, refine in-place now so Phase 2B sees exact refined h!
          if (!is_nm) {
            const int rw = job.cell_row[c];
            const Q8Data32* qx = x_unrot_q8.data() + static_cast<int64_t>(rw) * d_nb32;
            const float* sx = x_unrot_sc.data() + static_cast<int64_t>(rw) * d_nb32;
            uint64_t ru = 0;
            for (int j = 0; j < F; ++j) {
              const float z = h_row[j];
              const float hb = h_base[j];
              if (hb > 0.0f) {
                const float sc = dn_norm ? (hb * dn_norm[j]) : z;
                if (res_th <= 0.0f || sc >= res_th) {
                  const float dz = run_q2opt_dot_q8(isa, ex.up_res_q2_ptr + static_cast<int64_t>(j) * up_res_rb, qx, sx, D);
                  h_row[j] = clamped_relu2_scalar(z + dz, job.clamp_c);
                  ++ru;
                } else {
                  h_row[j] = hb;
                }
              } else {
                h_row[j] = 0.0f;
              }
            }
            if (job.collect_sparsity) ws.st_refined_up += ru;
            h_base = h_row;
          }
        } else {
          cell_up_res_th[static_cast<size_t>(c)] = -1.0f;
        }

        if (want_dn_th) {
          if (job.dn_topk_pct > 0 && job.dn_topk_pct < 100) {
            ws.scratch_f.clear();
            ws.scratch_f.reserve(static_cast<size_t>(F / 2 + 64));
            if (dn_norm) {
              for (int j = 0; j < F; ++j) {
                const float h = h_base[j];
                if (h > 0.0f) ws.scratch_f.push_back(h * dn_norm[j]);
              }
            } else {
              for (int j = 0; j < F; ++j) {
                const float h = h_base[j];
                if (h > 0.0f) ws.scratch_f.push_back(h);
              }
            }
            const int n_pos = static_cast<int>(ws.scratch_f.size());
            const int k_keep = std::min(n_pos, std::max(1, (F * job.dn_topk_pct + 50) / 100));
            if (k_keep > 0 && k_keep < n_pos) {
              std::nth_element(ws.scratch_f.begin(), ws.scratch_f.begin() + (k_keep - 1), ws.scratch_f.end(),
                               std::greater<float>{});
              cell_dn_thresh[static_cast<size_t>(c)] = ws.scratch_f[static_cast<size_t>(k_keep - 1)];
            } else {
              cell_dn_thresh[static_cast<size_t>(c)] = 0.0f;
            }
          } else if (job.dn_skip_tau > 0.0f) {
            float mx = 0.0f;
            if (dn_norm) {
              for (int j = 0; j < F; ++j) {
                const float h = h_base[j];
                if (h > 0.0f) {
                  const float s = h * dn_norm[j];
                  if (s > mx) mx = s;
                }
              }
            } else {
              for (int j = 0; j < F; ++j) {
                if (h_base[j] > mx) mx = h_base[j];
              }
            }
            cell_dn_thresh[static_cast<size_t>(c)] = job.dn_skip_tau * mx;
          } else {
            cell_dn_thresh[static_cast<size_t>(c)] = 0.0f;
          }
        } else {
          cell_dn_thresh[static_cast<size_t>(c)] = 0.0f;
        }

        if (is_vtq_fmt(ex.dn_fmt)) {
          run_quant_vtq_rot_q14(isa, h_row, F,
                                h_rot_q14.data() + static_cast<int64_t>(c) * h_nb32_stride,
                                h_rot_sc.data() + static_cast<int64_t>(c) * h_nb32_stride);
        }
      }

      sync_barrier(bar2_done);
    }

    // ---------------------------------------------------------------------------------------------
    // Phase 2A: Fused 128-Neuron Tile-Sharded (Optional Q2opt_g128 Refinement + Mxfp4Nm W_dn)!
    //   - ZERO bar1b/bar1c! ZERO heap allocs! Shared multi-token Q2opt row reads when cn > 1!
    // ---------------------------------------------------------------------------------------------
    if (has_nm_dn) {
      const int n_nm = static_cast<int>(nm_tasks.size());
      const bool has_th = (job.dn_skip_tau > 0.0f || (job.dn_topk_pct > 0 && job.dn_topk_pct < 100));
      const int64_t up_res_rb = static_cast<int64_t>(D >> 7) * 34;
      int32_t loc_idx[128];
      float loc_hw[128 * 8];
      float tile_h[128];
      int32_t res_j_buf[128];
      float res_z_buf[128];
      std::vector<float> dyn_hw;
      const Q8Data32* qx_multi[16];
      const float* sx_multi[16];
      int t_multi[16];
      float dz_multi[16];

      for (;;) {
        const int idx = next_nm_task.v.fetch_add(1, std::memory_order_relaxed);
        if (idx >= n_nm) break;
        const ShardTask& tk = nm_tasks[static_cast<size_t>(idx)];
        const HostMxfp4ExpertDesc& ex = job.experts[tk.exp_idx];
        const int c_beg = job.starts[tk.exp_idx];
        const int cn = job.starts[tk.exp_idx + 1] - c_beg;
        if (cn <= 0 || !ex.dn_ptr || tk.n_rows <= 0) continue;

        const float* dn_norm = ex.dn_norm_ptr;
        const bool do_res = (ex.up_res_q2_ptr != nullptr && job.up_res_topk_pct > 0);
        const bool use_dn_score = (dn_norm != nullptr) && has_th;
        float* hw_buf = (cn <= 8) ? loc_hw : (dyn_hw.resize(static_cast<size_t>(tk.n_rows) * static_cast<size_t>(cn)), dyn_hw.data());

        int n_act = 0;
        uint64_t ez = 0, sk = 0, ru = 0;
        const int j_end = tk.row0 + tk.n_rows;

        if (cn == 1) {
          const float* zr = sh_h.data() + static_cast<int64_t>(c_beg) * F_stride;
          const float cw = job.cell_w[c_beg];
          const float dn_th = has_th ? cell_dn_thresh[static_cast<size_t>(c_beg)] : 0.0f;

          if (!do_res) {
            if (!has_th || dn_th <= 0.0f) {
              for (int j = tk.row0; j < j_end; ++j) {
                const float h = zr[j];
                if (h > 0.0f) {
                  loc_idx[n_act] = static_cast<int32_t>(j);
                  hw_buf[n_act] = h * cw;
                  ++n_act;
                } else {
                  ++ez;
                }
              }
              sk = ez;
            } else {
              for (int j = tk.row0; j < j_end; ++j) {
                const float h = zr[j];
                if (h <= 0.0f) { ++ez; ++sk; }
                else {
                  const float sc = use_dn_score ? (h * dn_norm[j]) : h;
                  if (sc >= dn_th) {
                    loc_idx[n_act] = static_cast<int32_t>(j);
                    hw_buf[n_act] = h * cw;
                    ++n_act;
                  } else {
                    ++sk;
                  }
                }
              }
            }
          } else {
            // Fused Q2opt_g128 (2-row unrolled!) + Mxfp4Nm collection inside L1-hot 128-neuron tile!
            const float res_th = cell_up_res_th[static_cast<size_t>(c_beg)];
            run_clamped_relu2_vec(isa, zr + tk.row0, tile_h, tk.n_rows, job.clamp_c);
            int n_res = 0;
            for (int k = 0; k < tk.n_rows; ++k) {
              const float hb = tile_h[k];
              if (hb > 0.0f) {
                const int j = tk.row0 + k;
                const float sc = dn_norm ? (hb * dn_norm[j]) : zr[j];
                if (res_th <= 0.0f || sc >= res_th) {
                  res_j_buf[n_res] = k;
                  res_z_buf[n_res] = zr[j];
                  ++n_res;
                }
              }
            }
            if (n_res > 0) {
              const int rw = job.cell_row[c_beg];
              const Q8Data32* qx = x_unrot_q8.data() + static_cast<int64_t>(rw) * d_nb32;
              const float* sx = x_unrot_sc.data() + static_cast<int64_t>(rw) * d_nb32;
              int ri = 0;
              for (; ri + 1 < n_res; ri += 2) {
                const int k0 = res_j_buf[ri], k1 = res_j_buf[ri + 1];
                float dz0 = 0.0f, dz1 = 0.0f;
                run_q2opt_dot_q8_2rows(isa,
                                       ex.up_res_q2_ptr + static_cast<int64_t>(tk.row0 + k0) * up_res_rb,
                                       ex.up_res_q2_ptr + static_cast<int64_t>(tk.row0 + k1) * up_res_rb,
                                       qx, sx, D, dz0, dz1);
                tile_h[k0] = clamped_relu2_scalar(res_z_buf[ri] + dz0, job.clamp_c);
                tile_h[k1] = clamped_relu2_scalar(res_z_buf[ri + 1] + dz1, job.clamp_c);
              }
              if (ri < n_res) {
                const int k0 = res_j_buf[ri];
                const float dz = run_q2opt_dot_q8(isa, ex.up_res_q2_ptr + static_cast<int64_t>(tk.row0 + k0) * up_res_rb, qx, sx, D);
                tile_h[k0] = clamped_relu2_scalar(res_z_buf[ri] + dz, job.clamp_c);
              }
              ru += static_cast<uint64_t>(n_res);
            }
            for (int k = 0; k < tk.n_rows; ++k) {
              const float h = tile_h[k];
              const int j = tk.row0 + k;
              if (h <= 0.0f) { ++ez; ++sk; }
              else {
                const float sc = use_dn_score ? (h * dn_norm[j]) : h;
                if (!has_th || dn_th <= 0.0f || sc >= dn_th) {
                  loc_idx[n_act] = static_cast<int32_t>(j);
                  hw_buf[n_act] = h * cw;
                  ++n_act;
                } else {
                  ++sk;
                }
              }
            }
          }
        } else {
          // Multi-token (cn > 1, e.g. MTP verify R=4): share Q2opt row read across tokens selecting same neuron j!
          for (int j = tk.row0; j < j_end; ++j) {
            bool any_act = false;
            float* dst_hw = hw_buf + static_cast<int64_t>(n_act) * cn;
            if (!do_res) {
              for (int t = 0; t < cn; ++t) {
                const float h = sh_h[static_cast<int64_t>(c_beg + t) * F_stride + j];
                if (h <= 0.0f) {
                  dst_hw[t] = 0.0f;
                  ++ez;
                  ++sk;
                } else {
                  const float th = has_th ? cell_dn_thresh[static_cast<size_t>(c_beg + t)] : 0.0f;
                  const float sc = use_dn_score ? (h * dn_norm[j]) : h;
                  if (th <= 0.0f || sc >= th) {
                    dst_hw[t] = h * job.cell_w[c_beg + t];
                    any_act = true;
                  } else {
                    dst_hw[t] = 0.0f;
                    ++sk;
                  }
                }
              }
            } else {
              // Check which tokens refine neuron j -> read up_res_q2_ptr[j] AT MOST ONCE across all cn tokens!
              int k_res = 0;
              float h_loc[16];
              std::vector<float> h_dyn;
              float* hp = (cn <= 16) ? h_loc : (h_dyn.resize(static_cast<size_t>(cn)), h_dyn.data());
              for (int t = 0; t < cn; ++t) {
                const float z = sh_h[static_cast<int64_t>(c_beg + t) * F_stride + j];
                if (z <= 0.0f) {
                  hp[t] = 0.0f;
                } else {
                  const float hb = clamped_relu2_scalar(z, job.clamp_c);
                  hp[t] = hb;
                  const float rth = cell_up_res_th[static_cast<size_t>(c_beg + t)];
                  const float sc = dn_norm ? (hb * dn_norm[j]) : z;
                  if (rth <= 0.0f || sc >= rth) {
                    if (k_res < 16) {
                      const int rw = job.cell_row[c_beg + t];
                      qx_multi[k_res] = x_unrot_q8.data() + static_cast<int64_t>(rw) * d_nb32;
                      sx_multi[k_res] = x_unrot_sc.data() + static_cast<int64_t>(rw) * d_nb32;
                      t_multi[k_res] = t;
                      ++k_res;
                    } else {
                      const int rw = job.cell_row[c_beg + t];
                      const float dz = run_q2opt_dot_q8(isa, ex.up_res_q2_ptr + static_cast<int64_t>(j) * up_res_rb,
                                                        x_unrot_q8.data() + static_cast<int64_t>(rw) * d_nb32,
                                                        x_unrot_sc.data() + static_cast<int64_t>(rw) * d_nb32, D);
                      hp[t] = clamped_relu2_scalar(z + dz, job.clamp_c);
                      ++ru;
                    }
                  }
                }
              }
              if (k_res > 0) {
                const uint8_t* w_q2 = ex.up_res_q2_ptr + static_cast<int64_t>(j) * up_res_rb;
                if (k_res == 1) {
                  const int t = t_multi[0];
                  const float z = sh_h[static_cast<int64_t>(c_beg + t) * F_stride + j];
                  hp[t] = clamped_relu2_scalar(z + run_q2opt_dot_q8(isa, w_q2, qx_multi[0], sx_multi[0], D), job.clamp_c);
                } else {
                  run_q2opt_dot_q8_multi(isa, w_q2, qx_multi, sx_multi, k_res, D, dz_multi);
                  for (int m = 0; m < k_res; ++m) {
                    const int t = t_multi[m];
                    const float z = sh_h[static_cast<int64_t>(c_beg + t) * F_stride + j];
                    hp[t] = clamped_relu2_scalar(z + dz_multi[m], job.clamp_c);
                  }
                }
                ru += static_cast<uint64_t>(k_res);
              }
              for (int t = 0; t < cn; ++t) {
                const float h = hp[t];
                if (h <= 0.0f) {
                  dst_hw[t] = 0.0f;
                  ++ez;
                  ++sk;
                } else {
                  const float th = has_th ? cell_dn_thresh[static_cast<size_t>(c_beg + t)] : 0.0f;
                  const float sc = use_dn_score ? (h * dn_norm[j]) : h;
                  if (th <= 0.0f || sc >= th) {
                    dst_hw[t] = h * job.cell_w[c_beg + t];
                    any_act = true;
                  } else {
                    dst_hw[t] = 0.0f;
                    ++sk;
                  }
                }
              }
            }
            if (any_act) {
              loc_idx[n_act] = static_cast<int32_t>(j);
              ++n_act;
            }
          }
        }
        if (job.collect_sparsity) {
          ws.st_total += static_cast<uint64_t>(cn) * static_cast<uint64_t>(tk.n_rows);
          ws.st_exact_zero += ez;
          ws.st_skipped_dn += sk;
          ws.st_refined_up += ru;
        }
        if (n_act > 0) {
          y_acc_ptrs.resize(static_cast<size_t>(cn));
          for (int i = 0; i < cn; ++i) {
            y_acc_ptrs[static_cast<size_t>(i)] = ws.z_local.data() + static_cast<int64_t>(job.cell_row[c_beg + i]) * D;
          }
          run_mxfp4_nm_accum(isa, ex.dn_ptr, D, loc_idx, hw_buf, n_act, cn, y_acc_ptrs.data());
        }
      }
    }

    // ---------------------------------------------------------------------------------------------
    // Phase 2B: Parallel Row-Sharded W_dn (Mxfp4Row or Canonical VTQ_T2..T5 Q14Split32)
    // ---------------------------------------------------------------------------------------------
    const int n_dn = static_cast<int>(dn_tasks.size());
    for (;;) {
      const int idx = next_dn_task.v.fetch_add(1, std::memory_order_relaxed);
      if (idx >= n_dn) break;
      const ShardTask& tk = dn_tasks[static_cast<size_t>(idx)];
      const HostMxfp4ExpertDesc& ex = job.experts[tk.exp_idx];
      const int c_beg = job.starts[tk.exp_idx];
      const int c_end = job.starts[tk.exp_idx + 1];
      const int cn = c_end - c_beg;
      if (cn <= 0 || !ex.dn_ptr || ex.eff_ff <= 0) continue;

      const size_t y_need = static_cast<size_t>(cn) * static_cast<size_t>(tk.n_rows);
      if (ws.y_buf.size() < y_need) ws.y_buf.resize(y_need);

      if (is_vtq_fmt(ex.dn_fmt)) {
        q14_ptrs.resize(static_cast<size_t>(cn));
        sc_ptrs.resize(static_cast<size_t>(cn));
        for (int i = 0; i < cn; ++i) {
          q14_ptrs[static_cast<size_t>(i)] = h_rot_q14.data() + static_cast<int64_t>(c_beg + i) * h_nb32_stride;
          sc_ptrs[static_cast<size_t>(i)] = h_rot_sc.data() + static_cast<int64_t>(c_beg + i) * h_nb32_stride;
        }
        run_vtq_gemm_rows_q14(isa, ex.dn_fmt, ex.dn_ptr, tk.row0, tk.n_rows, ex.eff_ff,
                              q14_ptrs.data(), sc_ptrs.data(), cn, ws.y_buf.data(), tk.n_rows);
      } else {
        x_ptrs.resize(static_cast<size_t>(cn));
        for (int i = 0; i < cn; ++i) {
          x_ptrs[static_cast<size_t>(i)] = sh_h.data() + static_cast<int64_t>(c_beg + i) * F_stride;
        }
        run_mxfp4_gemm_rows(isa, ex.dn_ptr, tk.row0, tk.n_rows, ex.eff_ff,
                            x_ptrs.data(), cn, ws.y_buf.data(), tk.n_rows, false, 0.0f);
      }
      for (int i = 0; i < cn; ++i) {
        const float* yi = ws.y_buf.data() + static_cast<int64_t>(i) * tk.n_rows;
        const int rw = job.cell_row[c_beg + i];
        const float w = job.cell_w[c_beg + i];
        run_axpy(isa, ws.z_local.data() + static_cast<int64_t>(rw) * D + tk.row0, yi, w, tk.n_rows);
      }
    }
  }

  void worker_loop(int tid) {
    if (tid < static_cast<int>(pin_targets.size())) {
      (void)platform::pin_current_thread(pin_targets[static_cast<size_t>(tid)]);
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
            cpu_pause();
          }
          if (ready) break;
          if (std::chrono::steady_clock::now() - spin_t0 >= std::chrono::milliseconds(3)) break;
        }
      }
      if (job_gen.v.load(std::memory_order_acquire) == seen && !stop_flag.load(std::memory_order_acquire)) {
        sleeping_workers.v.fetch_add(1, std::memory_order_seq_cst);
        {
          std::unique_lock<std::mutex> lk(mtx);
          cv_start.wait(lk, [&] {
            return job_gen.v.load(std::memory_order_seq_cst) != seen || stop_flag.load(std::memory_order_seq_cst);
          });
        }
        sleeping_workers.v.fetch_sub(1, std::memory_order_seq_cst);
      }
      if (stop_flag.load(std::memory_order_acquire)) return;
      seen = job_gen.v.load(std::memory_order_acquire);

      run_worker_job(tid);

      if (active_workers.v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        const size_t n_el = static_cast<size_t>(job.R) * static_cast<size_t>(job.D_lat);
        std::memcpy(job.z_out, wstates[0].z_local.data(), n_el * sizeof(float));
        for (int w = 1; w < n_threads; ++w) {
          run_axpy(isa, job.z_out, wstates[static_cast<size_t>(w)].z_local.data(), 1.0f, static_cast<int>(n_el));
        }
        if (job.collect_sparsity) {
          uint64_t tot = 0, ez = 0, sk = 0, ru = 0;
          for (int w = 0; w < n_threads; ++w) {
            tot += wstates[static_cast<size_t>(w)].st_total;
            ez += wstates[static_cast<size_t>(w)].st_exact_zero;
            sk += wstates[static_cast<size_t>(w)].st_skipped_dn;
            ru += wstates[static_cast<size_t>(w)].st_refined_up;
          }
          std::lock_guard<std::mutex> slk(stats_mtx);
          cum_stats.total_neurons += tot;
          cum_stats.exact_zero_neurons += ez;
          cum_stats.skipped_dn_neurons += sk;
          cum_stats.refined_up_neurons += ru;
        }
        worker_done_ns.v.store(steady_now_ns(), std::memory_order_relaxed);
        done_gen.v.store(seen, std::memory_order_seq_cst);
        if (waiting_done.v.load(std::memory_order_seq_cst) > 0) {
          std::lock_guard<std::mutex> g(mtx);
          cv_done.notify_one();
        }
      }
    }
  }

  void submit_impl(const BatchJob& j) {
    if (in_flight) (void)wait_impl();
    t_start_ns = steady_now_ns();
    worker_done_ns.v.store(t_start_ns, std::memory_order_relaxed);
    job = j;
    if (j.n_experts <= 0 || j.n_cells <= 0 || j.R <= 0 || j.D_lat <= 0) {
      if (j.z_out && j.R > 0 && j.D_lat > 0) {
        std::memset(j.z_out, 0, static_cast<size_t>(j.R) * static_cast<size_t>(j.D_lat) * sizeof(float));
      }
      in_flight = false;
      return;
    }

    int mff = 0;
    bool any_vtq_up = false, any_mxfp4_up = false, any_up_res = false, any_nm_dn = false, any_vtq_dn = false;
    bool any_non_fused_res = false;
    const bool nm_needs_th = (j.dn_skip_tau > 0.0f || (j.dn_topk_pct > 0 && j.dn_topk_pct < 100));
    bool any_fused_nm = false;
    bool any_two_pass_nm = false;
    for (int e = 0; e < j.n_experts; ++e) {
      const auto& ex = j.experts[e];
      mff = std::max(mff, static_cast<int>(ex.eff_ff));
      if (ex.eff_ff <= 0 || j.starts[e + 1] <= j.starts[e]) continue;
      if (is_vtq_fmt(ex.up_fmt)) any_vtq_up = true;
      else if (ex.up_fmt == CpuWeightFmt::Mxfp4Row) any_mxfp4_up = true;
      const bool e_res = (ex.up_res_q2_ptr != nullptr && j.up_res_topk_pct > 0);
      if (e_res) any_up_res = true;
      if (ex.dn_fmt == CpuWeightFmt::Mxfp4Nm) {
        any_nm_dn = true;
        if (!nm_needs_th) any_fused_nm = true;
        else any_two_pass_nm = true;
      }
      if (e_res && (ex.dn_fmt != CpuWeightFmt::Mxfp4Nm || nm_needs_th)) any_non_fused_res = true;
      if (is_vtq_fmt(ex.dn_fmt)) any_vtq_dn = true;
    }
    max_eff_ff = mff;
    if (mff <= 0) {
      std::memset(j.z_out, 0, static_cast<size_t>(j.R) * static_cast<size_t>(j.D_lat) * sizeof(float));
      in_flight = false;
      return;
    }
    has_fused_nm = any_fused_nm;
    has_nm_dn = any_two_pass_nm;
    has_prep_pass = any_non_fused_res || (any_two_pass_nm && nm_needs_th) || any_vtq_dn;
    d_nb32 = j.D_lat >> 5;

    if (!any_fused_nm || any_two_pass_nm || any_vtq_dn || !any_nm_dn) {
      const size_t sh_need = static_cast<size_t>(j.n_cells) * static_cast<size_t>(mff);
      if (sh_h.size() < sh_need) sh_h.resize(sh_need);
    }

    has_mxfp4_q8_up = false;
#if defined(VX_M5_MXFP4_X86)
    if (j.fast_q8_up && any_mxfp4_up && isa != CpuIsa::Scalar && (j.D_lat & 31) == 0) {
      const size_t need_q = static_cast<size_t>(j.R) * static_cast<size_t>(d_nb32);
      if (x_mxfp4_q8.size() < need_q) { x_mxfp4_q8.resize(need_q); x_mxfp4_sc.resize(need_q); }
      for (int r = 0; r < j.R; ++r) {
        run_quant_mxfp4_xq8(j.z_in + static_cast<int64_t>(r) * j.D_lat, j.D_lat,
                            x_mxfp4_q8.data() + static_cast<int64_t>(r) * d_nb32,
                            x_mxfp4_sc.data() + static_cast<int64_t>(r) * d_nb32);
      }
      has_mxfp4_q8_up = true;
    }
#else
    (void)any_mxfp4_up;
#endif
    if (any_vtq_up) {
      const size_t need_q = static_cast<size_t>(j.R) * static_cast<size_t>(d_nb32);
      if (x_rot_q8.size() < need_q) { x_rot_q8.resize(need_q); x_rot_sc.resize(need_q); }
      for (int r = 0; r < j.R; ++r) {
        run_quant_vtq_rot_q8(isa, j.z_in + static_cast<int64_t>(r) * j.D_lat, j.D_lat,
                             x_rot_q8.data() + static_cast<int64_t>(r) * d_nb32,
                             x_rot_sc.data() + static_cast<int64_t>(r) * d_nb32);
      }
    }
    if (any_up_res) {
      const size_t need_q = static_cast<size_t>(j.R) * static_cast<size_t>(d_nb32);
      if (x_unrot_q8.size() < need_q) { x_unrot_q8.resize(need_q); x_unrot_sc.resize(need_q); }
      for (int r = 0; r < j.R; ++r) {
        run_quant_unrot_q8(isa, j.z_in + static_cast<int64_t>(r) * j.D_lat, j.D_lat,
                           x_unrot_q8.data() + static_cast<int64_t>(r) * d_nb32,
                           x_unrot_sc.data() + static_cast<int64_t>(r) * d_nb32);
      }
    }
    if (has_prep_pass) {
      if (static_cast<int>(cell_exp_idx.size()) < j.n_cells) cell_exp_idx.resize(static_cast<size_t>(j.n_cells));
      if (static_cast<int>(cell_up_res_th.size()) < j.n_cells) cell_up_res_th.resize(static_cast<size_t>(j.n_cells));
      if (static_cast<int>(cell_dn_thresh.size()) < j.n_cells) cell_dn_thresh.resize(static_cast<size_t>(j.n_cells));
      for (int e = 0; e < j.n_experts; ++e) {
        for (int c = j.starts[e]; c < j.starts[e + 1]; ++c) {
          cell_exp_idx[static_cast<size_t>(c)] = e;
          cell_up_res_th[static_cast<size_t>(c)] = -1.0f;
          cell_dn_thresh[static_cast<size_t>(c)] = 0.0f;
        }
      }
    }
    if (any_vtq_dn) {
      h_nb32_stride = mff >> 5;
      const size_t need_h = static_cast<size_t>(j.n_cells) * static_cast<size_t>(h_nb32_stride);
      if (h_rot_q14.size() < need_h) { h_rot_q14.resize(need_h); h_rot_sc.resize(need_h); }
    }

    constexpr int kUpTile = 64;
    constexpr int kNmTile = 128;
    const int kDnTile = (j.n_experts * std::max(1, j.D_lat / 64) < n_threads * 4 && (j.D_lat % 32) == 0) ? 32 : 64;
    up_tasks.clear();
    fused_nm_tasks.clear();
    nm_tasks.clear();
    dn_tasks.clear();
    for (int e = 0; e < j.n_experts; ++e) {
      const auto& ex = j.experts[e];
      const int ffe = ex.eff_ff;
      if (ffe <= 0 || j.starts[e + 1] <= j.starts[e]) continue;
      if (ex.dn_fmt == CpuWeightFmt::Mxfp4Nm && !nm_needs_th) {
        for (int j0 = 0; j0 < ffe; j0 += kNmTile) {
          fused_nm_tasks.push_back({e, j0, std::min(kNmTile, ffe - j0)});
        }
      } else {
        for (int r0 = 0; r0 < ffe; r0 += kUpTile) {
          up_tasks.push_back({e, r0, std::min(kUpTile, ffe - r0)});
        }
        if (ex.dn_fmt == CpuWeightFmt::Mxfp4Nm) {
          for (int j0 = 0; j0 < ffe; j0 += kNmTile) {
            nm_tasks.push_back({e, j0, std::min(kNmTile, ffe - j0)});
          }
        } else {
          for (int d0 = 0; d0 < j.D_lat; d0 += kDnTile) {
            dn_tasks.push_back({e, d0, std::min(kDnTile, j.D_lat - d0)});
          }
        }
      }
    }

    next_fused_nm_task.v.store(0, std::memory_order_relaxed);
    next_up_task.v.store(0, std::memory_order_relaxed);
    bar1_done.v.store(0, std::memory_order_relaxed);
    next_prep_cell.v.store(0, std::memory_order_relaxed);
    bar2_done.v.store(0, std::memory_order_relaxed);
    next_nm_task.v.store(0, std::memory_order_relaxed);
    next_dn_task.v.store(0, std::memory_order_relaxed);
    active_workers.v.store(n_threads, std::memory_order_release);

    const uint64_t next_gen = job_gen.v.load(std::memory_order_relaxed) + 1;
    job_gen.v.store(next_gen, std::memory_order_seq_cst);
    if (sleeping_workers.v.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mtx);
      cv_start.notify_all();
    }
    in_flight = true;
  }

  double wait_impl() {
    if (!in_flight) return 0.0;
    const uint64_t target = job_gen.v.load(std::memory_order_relaxed);
    if (done_gen.v.load(std::memory_order_acquire) < target) {
      const auto spin_t0 = std::chrono::steady_clock::now();
      for (;;) {
        bool done = false;
        for (int sp = 0; sp < 256; ++sp) {
          if (done_gen.v.load(std::memory_order_acquire) >= target) {
            done = true;
            break;
          }
          cpu_pause();
        }
        if (done) break;
        if (std::chrono::steady_clock::now() - spin_t0 >= std::chrono::milliseconds(3)) break;
      }
    }
    if (done_gen.v.load(std::memory_order_acquire) < target) {
      waiting_done.v.fetch_add(1, std::memory_order_seq_cst);
      {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return done_gen.v.load(std::memory_order_seq_cst) >= target; });
      }
      waiting_done.v.fetch_sub(1, std::memory_order_seq_cst);
    }
    in_flight = false;
    const int64_t end_ns = worker_done_ns.v.load(std::memory_order_acquire);
    return std::max(0.0, static_cast<double>(end_ns - t_start_ns) * 1e-6);
  }
};

Mxfp4CpuPool::Mxfp4CpuPool(int n_threads, CpuIsa isa) : impl_(std::make_unique<Impl>(n_threads, isa)) {}
Mxfp4CpuPool::~Mxfp4CpuPool() = default;
int Mxfp4CpuPool::num_threads() const { return impl_->n_threads; }
CpuIsa Mxfp4CpuPool::isa() const { return impl_->isa; }

const char* Mxfp4CpuPool::detail_isa_name() const {
  if (impl_->isa == CpuIsa::Scalar) return "scalar";
#if defined(VX_M5_MXFP4_X86)
  if (cpu_supports_avx512_vnni()) return "avx512vnni";
  if (cpu_supports_avx512_mxfp4()) return "avx512f";
  if (cpu_supports_avx_vnni()) return "avxvnni";
#endif
  return "avx2";
}

void Mxfp4CpuPool::submit(const BatchJob& job) { impl_->submit_impl(job); }
double Mxfp4CpuPool::wait() { return impl_->wait_impl(); }

SparsityStats Mxfp4CpuPool::sparsity_stats() const {
  std::lock_guard<std::mutex> lk(impl_->stats_mtx);
  return impl_->cum_stats;
}

void Mxfp4CpuPool::reset_sparsity_stats() {
  std::lock_guard<std::mutex> lk(impl_->stats_mtx);
  impl_->cum_stats = {};
}

void run_batch_sync(const BatchJob& job, CpuIsa isa, int n_threads, SparsityStats* out_stats) {
  Mxfp4CpuPool pool(std::max(1, n_threads), isa);
  pool.submit(job);
  (void)pool.wait();
  if (out_stats) *out_stats = pool.sparsity_stats();
}

// =================================================================================================
// Pack #5J Format Codecs & Layout Converters (Host-Side, Exact Bit-Contract)
// =================================================================================================
void encode_q2opt_g128_row(const float* src, int K, uint8_t* dst) {
  const int nb128 = K >> 7;
  for (int b = 0; b < nb128; ++b) {
    const float* x = src + static_cast<int64_t>(b) * 128;
    uint8_t* blk = dst + static_cast<int64_t>(b) * 34;
    double sum2 = 0.0;
    for (int i = 0; i < 128; ++i) sum2 += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float rms = static_cast<float>(std::sqrt(sum2 * (1.0 / 128.0)));
    const uint16_t rms_h = f32_to_f16_le_scalar(rms);
    const float rms_q = vx::quant::vtq::f16_to_f32(rms_h);
    if (!(rms_q > 0.0f)) {
      std::memset(blk, 0, 34);
      continue;
    }
    const float th = 0.9816f * rms_q;
    uint8_t codes[128];
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 128; ++i) {
      const float v = x[i];
      uint8_t c = 0;
      if (v >= 0.0f) c = (v >= th) ? 3u : 2u;
      else c = (-v >= th) ? 0u : 1u;
      codes[i] = c;
      const double qv = static_cast<double>(kQ2OptLut[c]);
      num += static_cast<double>(v) * qv;
      den += qv * qv;
    }
    const float d_opt = (den > 0.0) ? static_cast<float>(num / den) : 0.0f;
    const uint16_t d_h = f32_to_f16_le_scalar(d_opt);
    blk[0] = static_cast<uint8_t>(d_h & 0xFFu);
    blk[1] = static_cast<uint8_t>((d_h >> 8) & 0xFFu);
    uint8_t* pay = blk + 2;
    for (int s = 0; s < 4; ++s) {
      uint8_t* p = pay + s * 8;
      const uint8_t* cs = codes + s * 32;
      for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>(
            (cs[0 + i] & 3u) | ((cs[8 + i] & 3u) << 2) | ((cs[16 + i] & 3u) << 4) | ((cs[24 + i] & 3u) << 6));
      }
    }
  }
}

void dequant_q2opt_g128_row(const uint8_t* src, int K, float* dst) {
  const int nb128 = K >> 7;
  for (int b = 0; b < nb128; ++b) {
    const uint8_t* blk = src + static_cast<int64_t>(b) * 34;
    const float d = f16_to_f32_le_scalar(blk);
    const uint8_t* pay = blk + 2;
    float* out = dst + static_cast<int64_t>(b) * 128;
    for (int s = 0; s < 4; ++s) {
      const uint8_t* p = pay + s * 8;
      float* os = out + s * 32;
      for (int i = 0; i < 8; ++i) {
        const uint8_t v = p[i];
        os[0 + i]  = d * static_cast<float>(kQ2OptLut[(v >> 0) & 3u]);
        os[8 + i]  = d * static_cast<float>(kQ2OptLut[(v >> 2) & 3u]);
        os[16 + i] = d * static_cast<float>(kQ2OptLut[(v >> 4) & 3u]);
        os[24 + i] = d * static_cast<float>(kQ2OptLut[(v >> 6) & 3u]);
      }
    }
  }
}

static inline uint8_t quant_mxfp4_val_nibble(float xn) {
  const float ax = std::fabs(xn);
  uint8_t mag = 0;
  if (ax >= 10.0f) mag = 7;
  else if (ax >= 7.0f) mag = 6;
  else if (ax >= 5.0f) mag = 5;
  else if (ax >= 3.5f) mag = 4;
  else if (ax >= 2.5f) mag = 3;
  else if (ax >= 1.5f) mag = 2;
  else if (ax >= 0.5f) mag = 1;
  else return 0u;
  return (xn < 0.0f) ? static_cast<uint8_t>(mag | 8u) : mag;
}

static inline void quant_block32_mxfp4(const float* x, uint8_t* out17) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const float a = std::fabs(x[i]);
    if (a > amax) amax = a;
  }
  if (!(amax > 0.0f)) {
    std::memset(out17, 0, 17);
    return;
  }
  const int e_raw = static_cast<int>(std::floor(std::log2(static_cast<double>(amax) / 6.0))) + 128;
  const uint8_t e = static_cast<uint8_t>(std::clamp(e_raw, 1, 254));
  const float sc = e8m0_half_lut()[e];
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  out17[0] = e;
  for (int j = 0; j < 16; ++j) {
    const uint8_t lo = quant_mxfp4_val_nibble(x[j] * inv);
    const uint8_t hi = quant_mxfp4_val_nibble(x[j + 16] * inv);
    out17[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
  }
}

void transpose_mxfp4_row_to_nm(const uint8_t* w_dn_row, int D_lat, int eff_ff,
                               uint8_t* w_dn_nm, float* out_col_norms) {
  if (D_lat <= 0 || eff_ff <= 0) return;
  const int nb_f = eff_ff >> 5;
  const int nb_d = D_lat >> 5;
  const int64_t row_bytes_src = static_cast<int64_t>(nb_f) * 17;
  const int64_t row_bytes_dst = static_cast<int64_t>(nb_d) * 17;
  const float* lut_sc = e8m0_half_lut();

  if (out_col_norms) std::memset(out_col_norms, 0, static_cast<size_t>(eff_ff) * sizeof(float));

  // Cache-friendly 32x32 tiled transpose: dequant 32 rows x 32 cols in L1 -> re-quantize along D_lat!
  float tile[32][32];
  for (int f0 = 0; f0 < eff_ff; f0 += 32) {
    const int bf = f0 >> 5;
    for (int d0 = 0; d0 < D_lat; d0 += 32) {
      const int bd = d0 >> 5;
      for (int di = 0; di < 32; ++di) {
        const uint8_t* bp = w_dn_row + static_cast<int64_t>(d0 + di) * row_bytes_src + static_cast<int64_t>(bf) * 17;
        const float sc = lut_sc[bp[0]];
        for (int j = 0; j < 16; ++j) {
          const uint8_t q = bp[1 + j];
          tile[j][di] = sc * static_cast<float>(kMxfp4Val2[q & 0x0Fu]);
          tile[j + 16][di] = sc * static_cast<float>(kMxfp4Val2[q >> 4]);
        }
      }
      for (int fi = 0; fi < 32; ++fi) {
        uint8_t* dst17 = w_dn_nm + static_cast<int64_t>(f0 + fi) * row_bytes_dst + static_cast<int64_t>(bd) * 17;
        quant_block32_mxfp4(tile[fi], dst17);
        if (out_col_norms) {
          float s2 = 0.0f;
          for (int di = 0; di < 32; ++di) s2 = std::fmaf(tile[fi][di], tile[fi][di], s2);
          out_col_norms[f0 + fi] += s2;
        }
      }
    }
  }
  if (out_col_norms) {
    for (int f = 0; f < eff_ff; ++f) out_col_norms[f] = std::sqrt(out_col_norms[f]);
  }
}

}  // namespace vx::mistral5::mxfp4_cpu
