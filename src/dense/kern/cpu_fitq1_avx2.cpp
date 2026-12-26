// Host CPU AVX2/FMA/F16C + scalar fallback FITQ 1.0 MoE execution engine and low-latency async worker pool.
#include "kern/cpu_fitq1_avx2.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "platform/platform.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define VX_M5_X86 1
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace vx::dense_fitq1_cpu {
namespace {

enum CodeId : uint8_t {
  kCodeNone = 0,
  kCodeT2 = 1,
  kCodeT2P5 = 2,
  kCodeT3 = 3,
  kCodeT3P5 = 4,
  kCodeT4 = 5,
  kCodeT5 = 6,
  kCodeT6 = 7,
};

constexpr uint32_t kSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constexpr uint32_t kFitqK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t kFitqK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

constexpr int kMaxChunkT = 64;

template <int CODE>
struct CodeTraits;

template <> struct CodeTraits<kCodeT2> {
  static constexpr int W = 16, kS = 8, L = 32, W_c = 16;
  static constexpr bool is_split = false;
#if defined(VX_M5_X86)
  static constexpr bool safe_maddubs = false;
#endif
};
template <> struct CodeTraits<kCodeT2P5> {
  static constexpr int W = 20, kS = 10, L = 32, W_c = 20;
  static constexpr bool is_split = false;
#if defined(VX_M5_X86)
  static constexpr bool safe_maddubs = false;
#endif
};
template <> struct CodeTraits<kCodeT3> {
  static constexpr int W = 24, kS = 12, L = 32, W_c = 24;
  static constexpr bool is_split = false;
#if defined(VX_M5_X86)
  static constexpr bool safe_maddubs = false;
#endif
};
template <> struct CodeTraits<kCodeT3P5> {
  static constexpr int W = 28, kS = 6, L = 24, W_c = 12;
  static constexpr bool is_split = true, is_q2 = true;
#if defined(VX_M5_X86)
  static constexpr bool safe_maddubs = true;
#endif
  static constexpr int f_bits = 2, sc = 1, delta = 4;
};
template <> struct CodeTraits<kCodeT4> {
  static constexpr int W = 32, kS = 8, L = 32, W_c = 16;
  static constexpr bool is_split = true, is_q2 = false;
#if defined(VX_M5_X86)
  static constexpr bool safe_maddubs = true;
#endif
  static constexpr int f_bits = 2, sc = 1, delta = 4;
};
template <> struct CodeTraits<kCodeT5> {
  static constexpr int W = 40, kS = 8, L = 32, W_c = 16;
  static constexpr bool is_split = true, is_q2 = false;
#if defined(VX_M5_X86)
  static constexpr bool safe_maddubs = false;
#endif
  static constexpr int f_bits = 3, sc = 4, delta = 7;
};
template <> struct CodeTraits<kCodeT6> {
  static constexpr int W = 48, kS = 8, L = 32, W_c = 16;
  static constexpr bool is_split = true, is_q2 = false;
#if defined(VX_M5_X86)
  static constexpr bool safe_maddubs = false;
#endif
  static constexpr int f_bits = 4, sc = 4, delta = 3;
};

inline bool code_needs_i16(uint8_t code) {
  return code != kCodeT3P5 && code != kCodeT4;
}

inline float fp16_to_fp32_scalar(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// IEEE-754 bit-exact doubled-angle Pade [7/6] clamped_relu2 (max abs err <= 3.05e-8 vs exact tanh).
// Bit-identical across GPU CUDA, CPU AVX2, and CPU scalar so hybrid GPU+CPU MoE has zero A8 tie drift!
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

inline float fitq1_epilogue_scale(int32_t acc, int32_t sum_a, int32_t c256, float x_scale, float sr_unit) {
  const int64_t centered =
      256LL * static_cast<int64_t>(acc) - static_cast<int64_t>(c256) * static_cast<int64_t>(sum_a);
  return static_cast<float>(centered) * (1.0f / 256.0f) * x_scale * sr_unit;
}

inline void cpu_pause() {
#if defined(VX_M5_X86)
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

// =================================================================================================
// Scalar Reference Implementation (all 7 FITQ 1.0 codes, exact parity with GPU CUDA kernels)
// =================================================================================================

template <int CODE>
inline uint32_t decode_tile_step_scalar(const uint32_t* tile, int step) {
  using T = CodeTraits<CODE>;
  constexpr int B_c = 64 * T::kS;
  int s0 = (step + 1) * T::kS - T::L;
  if (s0 < 0) s0 += B_c;
  const int j = s0 >> 5;
  const int off = s0 & 31;
  const int j1 = (j + 1 == T::W_c) ? 0 : (j + 1);
  const uint32_t w_hi = tile[j];
  const uint32_t w_lo = tile[j1];
  uint32_t state = (off == 0) ? w_hi : ((w_hi << off) | (w_lo >> (32 - off)));
  if constexpr (T::L == 24) state >>= 8;

  if constexpr (!T::is_split) {
    const uint32_t r1 = state * kSyAvK[step & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
  } else {
    const uint32_t* wf = tile + T::W_c;
    uint32_t f = 0;
    if constexpr (T::f_bits == 2) {
      f = (wf[step >> 2] >> (2 * (step & 3))) & 0x03030303u;
    } else if constexpr (T::f_bits == 4) {
      f = (wf[step >> 1] >> (4 * (step & 1))) & 0x0F0F0F0Fu;
    } else {
      const int g = step >> 3;
      const int s = step & 7;
      const uint32_t w0 = wf[3 * g];
      const uint32_t w1 = wf[3 * g + 1];
      const uint32_t w2 = wf[3 * g + 2];
      if (s == 0) f = w0 & 0x07070707u;
      else if (s == 1) f = (w0 >> 3) & 0x07070707u;
      else if (s == 2) f = w1 & 0x07070707u;
      else if (s == 3) f = (w1 >> 3) & 0x07070707u;
      else if (s == 4) f = w2 & 0x07070707u;
      else if (s == 5) f = (w2 >> 3) & 0x07070707u;
      else if (s == 6) f = ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
      else f = ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
    }
    const uint32_t A = state * kFitqK0[step & 3];
    uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if constexpr (!T::is_q2) {
      const uint32_t B_ = state * kFitqK1[step & 3];
      c += (B_ & 0x0F0F0F0Fu);
    }
    return static_cast<uint32_t>(T::sc) * c + static_cast<uint32_t>(T::delta) * f;
  }
}

void fwht_scalar(float* x, int b) {
  if (b <= 1) return;
  for (int h = 1; h < b; h <<= 1) {
    for (int i = 0; i < b; i += (h << 1)) {
      for (int j = 0; j < h; ++j) {
        const float a = x[i + j];
        const float c = x[i + j + h];
        x[i + j] = a + c;
        x[i + j + h] = a - c;
      }
    }
  }
  const float inv_s = 1.0f / std::sqrt(static_cast<float>(b));
  for (int i = 0; i < b; ++i) x[i] *= inv_s;
}

void inv_rot_out_range_scalar(float* y, const uint32_t* out_signs, int row0, int n_rows, int rot_out) {
  if (rot_out <= 1) return;
  for (int off = 0; off < n_rows; off += rot_out) {
    fwht_scalar(y + off, rot_out);
    if (out_signs) {
      for (int i = 0; i < rot_out; ++i) {
        const int idx = row0 + off + i;
        if ((out_signs[idx >> 5] >> (idx & 31)) & 1u) {
          y[off + i] = -y[off + i];
        }
      }
    }
  }
}

void rot_in_range_scalar(float* h, const uint32_t* sign_in, int col0, int n_cols, int rot_in) {
  if (rot_in <= 1) return;
  if (sign_in) {
    for (int i = 0; i < n_cols; ++i) {
      const int idx = col0 + i;
      if ((sign_in[idx >> 5] >> (idx & 31)) & 1u) h[i] = -h[i];
    }
  }
  for (int off = 0; off < n_cols; off += rot_in) {
    fwht_scalar(h + off, rot_in);
  }
}

void relu2_rot_in_range_scalar(float* h, const uint32_t* sign_in, int col0, int n_cols, int rot_in, float clamp_c) {
  for (int i = 0; i < n_cols; ++i) {
    float v = clamped_relu2_scalar(h[i], clamp_c);
    if (rot_in > 1 && sign_in) {
      const int idx = col0 + i;
      if ((sign_in[idx >> 5] >> (idx & 31)) & 1u) v = -v;
    }
    h[i] = v;
  }
  if (rot_in > 1) {
    for (int off = 0; off < n_cols; off += rot_in) {
      fwht_scalar(h + off, rot_in);
    }
  }
}

void quantize_a8_row_scalar(const float* src, int K, int8_t* dst_i8, int16_t* dst_i16, float& out_scale,
                            int32_t& out_sum) {
  float amax = 0.0f;
  for (int i = 0; i < K; ++i) {
    const float a = std::fabs(src[i]);
    if (a > amax) amax = a;
  }
  if (amax < 1e-8f) amax = 1e-8f;
  const float inv_s = 127.0f / amax;
  int32_t sum = 0;
  for (int i = 0; i < K; ++i) {
    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[i] * inv_s))));
    dst_i8[i] = static_cast<int8_t>(q);
    if (dst_i16) dst_i16[i] = static_cast<int16_t>(q);
    sum += q;
  }
  out_scale = amax * (1.0f / 127.0f);
  out_sum = sum;
}

template <int CODE>
void gemm_rows_scalar(const uint32_t* streams, const uint16_t* s_row, float unit, int32_t c256,
                      int row0, int n_rows, int K,
                      const int8_t* const* x_ptrs, const float* x_scales, const int32_t* x_sums,
                      int T, float* y_out, int ld_y) {
  using TTraits = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  const int tr0 = row0 >> 4;
  const int tr_n = n_rows >> 4;
  std::vector<int32_t> acc(static_cast<size_t>(T) * 16u);
  uint8_t qtile[16][16];

  for (int t_rel = 0; t_rel < tr_n; ++t_rel) {
    const int tr = tr0 + t_rel;
    std::fill(acc.begin(), acc.end(), 0);
    const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * TTraits::W;
    for (int tc = 0; tc < tc_n; ++tc) {
      const uint32_t* tile = row_tiles + static_cast<int64_t>(tc) * TTraits::W;
      for (int lr = 0; lr < 16; ++lr) {
        for (int g = 0; g < 4; ++g) {
          const uint32_t q = decode_tile_step_scalar<CODE>(tile, lr * 4 + g);
          qtile[lr][g * 4 + 0] = static_cast<uint8_t>(q & 0xFFu);
          qtile[lr][g * 4 + 1] = static_cast<uint8_t>((q >> 8) & 0xFFu);
          qtile[lr][g * 4 + 2] = static_cast<uint8_t>((q >> 16) & 0xFFu);
          qtile[lr][g * 4 + 3] = static_cast<uint8_t>((q >> 24) & 0xFFu);
        }
      }
      const int col0 = tc << 4;
      for (int t = 0; t < T; ++t) {
        const int8_t* xp = x_ptrs[t] + col0;
        int32_t* ap = acc.data() + static_cast<size_t>(t) * 16u;
        for (int lr = 0; lr < 16; ++lr) {
          int32_t s = 0;
          for (int c = 0; c < 16; ++c) {
            s += static_cast<int32_t>(qtile[lr][c]) * static_cast<int32_t>(xp[c]);
          }
          ap[lr] += s;
        }
      }
    }
    const int base_row = tr << 4;
    for (int lr = 0; lr < 16; ++lr) {
      const float sr_u = fp16_to_fp32_scalar(s_row[base_row + lr]) * unit;
      for (int t = 0; t < T; ++t) {
        y_out[static_cast<size_t>(t) * static_cast<size_t>(ld_y) + static_cast<size_t>(t_rel * 16 + lr)] =
            fitq1_epilogue_scale(acc[static_cast<size_t>(t) * 16u + static_cast<size_t>(lr)],
                                 x_sums[t], c256, x_scales[t], sr_u);
      }
    }
  }
}

void dispatch_gemm_rows_scalar(uint8_t code, const uint32_t* streams, const uint16_t* s_row, float unit, int32_t c256,
                               int row0, int n_rows, int K,
                               const int8_t* const* x_ptrs, const float* x_scales, const int32_t* x_sums,
                               int T, float* y_out, int ld_y) {
  switch (code) {
    case kCodeT2:   gemm_rows_scalar<kCodeT2>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT2P5: gemm_rows_scalar<kCodeT2P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT3:   gemm_rows_scalar<kCodeT3>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT3P5: gemm_rows_scalar<kCodeT3P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT4:   gemm_rows_scalar<kCodeT4>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT5:   gemm_rows_scalar<kCodeT5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT6:   gemm_rows_scalar<kCodeT6>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    default: break;
  }
}

// =================================================================================================
// AVX2 + FMA + F16C High-Performance Implementation (runtime-dispatched; zero global /arch:AVX2)
// =================================================================================================
#if defined(VX_M5_X86)
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

// Helper: load tile coarse words into circular stack buffer ONLY for kS==10 (t2p5) / kS==12 (t3).
// For t2/t3p5/t4/t5/t6, decode_tile_rowpair_avx2 reads directly from `tile` with ZERO stack copy!
template <int CODE>
inline void load_tile_circular_avx2(const uint32_t* tile, uint32_t* tmp) {
  using T = CodeTraits<CODE>;
  if constexpr ((T::kS == 8 && T::L == 32) || (T::kS == 6 && T::L == 24)) {
    (void)tile;
    (void)tmp;
  } else {
    tmp[0] = tile[T::W_c - 1];
    std::memcpy(tmp + 1, tile, static_cast<size_t>(T::W_c) * sizeof(uint32_t));
    tmp[T::W_c + 1] = tile[0];
    tmp[T::W_c + 2] = 0;
  }
}

// Decode 2 consecutive rows (8 steps = 32 uint8 weights: row 2*r2 in low 128b, row 2*r2+1 in high 128b).
template <int CODE>
inline __m256i decode_tile_rowpair_avx2(const uint32_t* tile, const uint32_t* tmp, int r2) {
  using T = CodeTraits<CODE>;
  __m256i state;
  if constexpr (T::kS == 8 && T::L == 32) {
    (void)tmp;
    // Verified 64/64 exact single-shuffle direct-from-tile extraction for t2, t4, t5, t6 (ZERO copy!)
    const __m256i kShuf = _mm256_setr_epi8(
        7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
        11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11);
    __m128i raw;
    if (r2 == 0) {
      raw = _mm_setr_epi32(static_cast<int>(tile[15]), static_cast<int>(tile[0]), static_cast<int>(tile[1]), 0);
    } else {
      if constexpr (T::W == T::W_c) {
        if (r2 == 7) {
          raw = _mm_setr_epi32(static_cast<int>(tile[13]), static_cast<int>(tile[14]), static_cast<int>(tile[15]), 0);
        } else {
          raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + (r2 << 1) - 1));
        }
      } else {
        raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + (r2 << 1) - 1));
      }
    }
    state = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(raw), kShuf);
  } else if constexpr (T::kS == 6 && T::L == 24) {
    (void)tmp;
    // Verified 64/64 exact 3-cycle direct-from-tile shuffle + shift for t3p5 (ZERO copy!)
    const int k = r2 >> 1;
    const int p = r2 & 1;
    __m128i raw;
    if (r2 == 0) {
      raw = _mm_setr_epi32(static_cast<int>(tile[11]), static_cast<int>(tile[0]),
                           static_cast<int>(tile[1]), static_cast<int>(tile[2]));
    } else if (r2 == 7) {
      raw = _mm_setr_epi32(static_cast<int>(tile[9]), static_cast<int>(tile[10]),
                           static_cast<int>(tile[11]), static_cast<int>(tile[0]));
    } else {
      raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + 3 * k + p - 1));
    }
    const __m256i kShufE = _mm256_setr_epi8(
        7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
        4, 5, 6, 7, 11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4);
    const __m256i kShufO = _mm256_setr_epi8(
        5, 6, 7, 0, 4, 5, 6, 7, 11, 4, 5, 6, 10, 11, 4, 5,
        10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11, 15, 8, 9, 10);
    const __m256i kShift = _mm256_setr_epi32(2, 4, 6, 8, 2, 4, 6, 8);
    const __m256i v = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(raw), p ? kShufO : kShufE);
    state = _mm256_and_si256(_mm256_srlv_epi32(v, kShift), _mm256_set1_epi32(0x00FFFFFF));
  } else {
    // kS == 10 (t2p5) or kS == 12 (t3): exact tmp[rb>>5] extraction for 8 steps
    alignas(32) uint32_t st_arr[8];
    const int base_step = r2 << 3;
    for (int s = 0; s < 8; ++s) {
      const int rb = (base_step + s + 1) * T::kS;
      const int w = rb >> 5;
      const int off = rb & 31;
      const uint32_t w_hi = tmp[w];
      const uint32_t w_lo = tmp[w + 1];
      st_arr[s] = (off == 0) ? w_hi : ((w_hi << off) | (w_lo >> (32 - off)));
    }
    state = _mm256_load_si256(reinterpret_cast<const __m256i*>(st_arr));
  }

  if constexpr (!T::is_split) {
    const __m256i kK = _mm256_setr_epi32(
        static_cast<int>(kSyAvK[0]), static_cast<int>(kSyAvK[1]),
        static_cast<int>(kSyAvK[2]), static_cast<int>(kSyAvK[3]),
        static_cast<int>(kSyAvK[0]), static_cast<int>(kSyAvK[1]),
        static_cast<int>(kSyAvK[2]), static_cast<int>(kSyAvK[3]));
    const __m256i r1 = _mm256_mullo_epi32(state, kK);
    const __m256i m = _mm256_and_si256(r1, _mm256_set1_epi32(static_cast<int>(0x87878787u)));
    return _mm256_add_epi32(_mm256_mullo_epi32(m, _mm256_set1_epi32(0x11)), r1);
  } else {
    const uint32_t* wf = tile + T::W_c;
    __m256i f;
    if constexpr (T::f_bits == 2) {
      const __m128i lo = _mm_set1_epi32(static_cast<int>(wf[2 * r2]));
      const __m128i hi = _mm_set1_epi32(static_cast<int>(wf[2 * r2 + 1]));
      const __m256i fw = _mm256_set_m128i(hi, lo);
      const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
      f = _mm256_and_si256(_mm256_srlv_epi32(fw, sh), _mm256_set1_epi32(0x03030303));
    } else if constexpr (T::f_bits == 4) {
      const __m128i v4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wf + 4 * r2));
      const __m128i lo = _mm_unpacklo_epi32(v4, v4);
      const __m128i hi = _mm_unpackhi_epi32(v4, v4);
      const __m256i fw = _mm256_set_m128i(hi, lo);
      const __m256i sh = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
      f = _mm256_and_si256(_mm256_srlv_epi32(fw, sh), _mm256_set1_epi32(0x0F0F0F0F));
    } else {
      const uint32_t w0 = wf[3 * r2];
      const uint32_t w1 = wf[3 * r2 + 1];
      const uint32_t w2 = wf[3 * r2 + 2];
      alignas(32) uint32_t fa[8] = {
          w0 & 0x07070707u,
          (w0 >> 3) & 0x07070707u,
          w1 & 0x07070707u,
          (w1 >> 3) & 0x07070707u,
          w2 & 0x07070707u,
          (w2 >> 3) & 0x07070707u,
          ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u),
          ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u),
      };
      f = _mm256_load_si256(reinterpret_cast<const __m256i*>(fa));
    }

    const __m256i kK0 = _mm256_setr_epi32(
        static_cast<int>(kFitqK0[0]), static_cast<int>(kFitqK0[1]),
        static_cast<int>(kFitqK0[2]), static_cast<int>(kFitqK0[3]),
        static_cast<int>(kFitqK0[0]), static_cast<int>(kFitqK0[1]),
        static_cast<int>(kFitqK0[2]), static_cast<int>(kFitqK0[3]));
    const __m256i kNib = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i A = _mm256_mullo_epi32(state, kK0);
    __m256i c = _mm256_add_epi8(_mm256_and_si256(A, kNib), _mm256_and_si256(_mm256_srli_epi32(A, 4), kNib));
    if constexpr (!T::is_q2) {
      const __m256i kK1 = _mm256_setr_epi32(
          static_cast<int>(kFitqK1[0]), static_cast<int>(kFitqK1[1]),
          static_cast<int>(kFitqK1[2]), static_cast<int>(kFitqK1[3]),
          static_cast<int>(kFitqK1[0]), static_cast<int>(kFitqK1[1]),
          static_cast<int>(kFitqK1[2]), static_cast<int>(kFitqK1[3]));
      const __m256i B_ = _mm256_mullo_epi32(state, kK1);
      c = _mm256_add_epi8(c, _mm256_and_si256(B_, kNib));
    }

    if constexpr (T::sc == 1 && T::delta == 4) {
      // f <= 3 so f<<2 never bleeds across bytes; c <= 45, q <= 57
      const __m256i f4 = _mm256_add_epi8(_mm256_add_epi8(f, f), _mm256_add_epi8(f, f));
      return _mm256_add_epi8(c, f4);
    } else if constexpr (T::sc == 4 && T::delta == 7) {
      // c <= 45 -> 4*c <= 180; f <= 7 -> 7*f <= 49; sum <= 229
      const __m256i c2 = _mm256_add_epi8(c, c);
      const __m256i c4 = _mm256_add_epi8(c2, c2);
      const __m256i f2 = _mm256_add_epi8(f, f);
      const __m256i f4 = _mm256_add_epi8(f2, f2);
      const __m256i f7 = _mm256_sub_epi8(_mm256_add_epi8(f4, f4), f);
      return _mm256_add_epi8(c4, f7);
    } else {
      // sc == 4, delta == 3 (t6): 4*c <= 180, 3*f <= 45, sum <= 225
      const __m256i c2 = _mm256_add_epi8(c, c);
      const __m256i c4 = _mm256_add_epi8(c2, c2);
      const __m256i f3 = _mm256_add_epi8(_mm256_add_epi8(f, f), f);
      return _mm256_add_epi8(c4, f3);
    }
  }
}

// Horizontal sum of two 128-bit lanes of 4x int32 each -> out0 (low lane sum), out1 (high lane sum).
inline void hsum_2x4_epi32_avx2(__m256i v, int32_t& out0, int32_t& out1) {
  const __m256i h1 = _mm256_hadd_epi32(v, v);
  const __m256i h2 = _mm256_hadd_epi32(h1, h1);
  out0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(h2));
  out1 = _mm_cvtsi128_si32(_mm256_extracti128_si256(h2, 1));
}

inline int32_t hsum_8_epi32_avx2(__m256i v) {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

// Fast T=1 zero-buffer streaming AVX2 GEMM: keeps ALL 16 rows of a tile-row in 8 YMM registers across K!
template <int CODE>
void gemm_rows_t1_avx2(const uint32_t* streams, const uint16_t* s_row, float unit, int32_t c256,
                       int row0, int n_rows, int K,
                       const int8_t* x_i8, const int16_t* x_i16, float x_scale, int32_t x_sum,
                       float* y_out) {
  using T = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  const int tr0 = row0 >> 4;
  const int tr_n = n_rows >> 4;
  const __m256i ones16 = _mm256_set1_epi16(1);
  alignas(32) uint32_t tmp[T::W_c + 4];

  for (int t_rel = 0; t_rel < tr_n; ++t_rel) {
    const int tr = tr0 + t_rel;
    const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
    if (t_rel + 1 < tr_n) {
      _mm_prefetch(reinterpret_cast<const char*>(row_tiles + static_cast<int64_t>(tc_n) * T::W), _MM_HINT_T0);
    }

    if constexpr (T::safe_maddubs) {
      // t3p5 & t4: max pair product = 14,478 -> 2 tiles = 28,956 <= 32,767 (ZERO saturation, 2x madd_epi16 savings!)
      __m256i acc0 = _mm256_setzero_si256();
      __m256i acc1 = _mm256_setzero_si256();
      __m256i acc2 = _mm256_setzero_si256();
      __m256i acc3 = _mm256_setzero_si256();
      __m256i acc4 = _mm256_setzero_si256();
      __m256i acc5 = _mm256_setzero_si256();
      __m256i acc6 = _mm256_setzero_si256();
      __m256i acc7 = _mm256_setzero_si256();

      int tc = 0;
      for (; tc + 1 < tc_n; tc += 2) {
        const uint32_t* t0 = row_tiles + static_cast<int64_t>(tc) * T::W;
        const uint32_t* t1 = t0 + T::W;
        if (tc + 5 < tc_n) {
          _mm_prefetch(reinterpret_cast<const char*>(t0 + 4 * T::W), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(t0 + 4 * T::W + 16), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(t1 + 4 * T::W), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(t1 + 4 * T::W + 16), _MM_HINT_T0);
        }
        const __m256i xv0 = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_i8 + (tc << 4))));
        const __m256i xv1 = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_i8 + ((tc + 1) << 4))));

        alignas(32) uint32_t tmp1[T::W_c + 4];
        load_tile_circular_avx2<CODE>(t0, tmp);
        load_tile_circular_avx2<CODE>(t1, tmp1);

        auto step_pair = [&](int r2, __m256i& acc) {
          const __m256i q0 = decode_tile_rowpair_avx2<CODE>(t0, tmp, r2);
          const __m256i q1 = decode_tile_rowpair_avx2<CODE>(t1, tmp1, r2);
          const __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(q0, xv0), _mm256_maddubs_epi16(q1, xv1));
          acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones16));
        };
        step_pair(0, acc0);
        step_pair(1, acc1);
        step_pair(2, acc2);
        step_pair(3, acc3);
        step_pair(4, acc4);
        step_pair(5, acc5);
        step_pair(6, acc6);
        step_pair(7, acc7);
      }
      if (tc < tc_n) {
        const uint32_t* t0 = row_tiles + static_cast<int64_t>(tc) * T::W;
        const __m256i xv0 = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_i8 + (tc << 4))));
        load_tile_circular_avx2<CODE>(t0, tmp);
        auto step_one = [&](int r2, __m256i& acc) {
          const __m256i q0 = decode_tile_rowpair_avx2<CODE>(t0, tmp, r2);
          acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, xv0), ones16));
        };
        step_one(0, acc0);
        step_one(1, acc1);
        step_one(2, acc2);
        step_one(3, acc3);
        step_one(4, acc4);
        step_one(5, acc5);
        step_one(6, acc6);
        step_one(7, acc7);
      }

      int32_t sums[16];
      hsum_2x4_epi32_avx2(acc0, sums[0], sums[1]);
      hsum_2x4_epi32_avx2(acc1, sums[2], sums[3]);
      hsum_2x4_epi32_avx2(acc2, sums[4], sums[5]);
      hsum_2x4_epi32_avx2(acc3, sums[6], sums[7]);
      hsum_2x4_epi32_avx2(acc4, sums[8], sums[9]);
      hsum_2x4_epi32_avx2(acc5, sums[10], sums[11]);
      hsum_2x4_epi32_avx2(acc6, sums[12], sums[13]);
      hsum_2x4_epi32_avx2(acc7, sums[14], sums[15]);

      const int base_row = tr << 4;
      const __m256 sr0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row))),
                                       _mm256_set1_ps(unit));
      const __m256 sr1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row + 8))),
                                       _mm256_set1_ps(unit));
      alignas(32) float sr_arr[16];
      _mm256_store_ps(sr_arr, sr0);
      _mm256_store_ps(sr_arr + 8, sr1);
      float* dst = y_out + static_cast<size_t>(t_rel) * 16u;
      for (int lr = 0; lr < 16; ++lr) {
        dst[lr] = fitq1_epilogue_scale(sums[lr], x_sum, c256, x_scale, sr_arr[lr]);
      }
    } else {
      // t2 / t2p5 / t3 / t5 / t6: exact zero-saturation u8->u16 * i16 -> i32 via madd_epi16
      alignas(32) __m256i acc[16];
      for (int lr = 0; lr < 16; ++lr) acc[lr] = _mm256_setzero_si256();
      for (int tc = 0; tc < tc_n; ++tc) {
        const uint32_t* t0 = row_tiles + static_cast<int64_t>(tc) * T::W;
        if (tc + 3 < tc_n) {
          _mm_prefetch(reinterpret_cast<const char*>(t0 + 3 * T::W), _MM_HINT_T0);
        }
        const __m256i xv16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_i16 + (tc << 4)));
        load_tile_circular_avx2<CODE>(t0, tmp);
        for (int r2 = 0; r2 < 8; ++r2) {
          const __m256i q = decode_tile_rowpair_avx2<CODE>(t0, tmp, r2);
          const __m256i q0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(q));
          const __m256i q1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(q, 1));
          acc[2 * r2 + 0] = _mm256_add_epi32(acc[2 * r2 + 0], _mm256_madd_epi16(q0, xv16));
          acc[2 * r2 + 1] = _mm256_add_epi32(acc[2 * r2 + 1], _mm256_madd_epi16(q1, xv16));
        }
      }
      const int base_row = tr << 4;
      const __m256 sr0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row))),
                                       _mm256_set1_ps(unit));
      const __m256 sr1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row + 8))),
                                       _mm256_set1_ps(unit));
      alignas(32) float sr_arr[16];
      _mm256_store_ps(sr_arr, sr0);
      _mm256_store_ps(sr_arr + 8, sr1);
      float* dst = y_out + static_cast<size_t>(t_rel) * 16u;
      for (int lr = 0; lr < 16; ++lr) {
        dst[lr] = fitq1_epilogue_scale(hsum_8_epi32_avx2(acc[lr]), x_sum, c256, x_scale, sr_arr[lr]);
      }
    }
  }
}

// High-reuse multi-token AVX2 GEMM (T in [2..64]):
// Decodes kSubTiles = 16 consecutive 16x16 tiles ONCE into 4 KB L1D q_buf[8][16][32], then reuses them across
// ALL T tokens via 2-row-pair x 4-token register blocking (2x fewer x loads) and vector acc_v across ALL K
// (hsum runs ONLY ONCE at the end of K -> 32x fewer horizontal reductions!).
constexpr int kSubTiles = 16;

template <int CODE>
void gemm_rows_multi_avx2(const uint32_t* streams, const uint16_t* s_row, float unit, int32_t c256,
                          int row0, int n_rows, int K,
                          const int8_t* const* x_ptrs, const int16_t* const* x16_ptrs,
                          const float* x_scales, const int32_t* x_sums,
                          int T, float* y_out, int ld_y) {
  using TTraits = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  const int tr0 = row0 >> 4;
  const int tr_n = n_rows >> 4;
  const __m256i ones16 = _mm256_set1_epi16(1);

  alignas(32) uint32_t tmp[TTraits::W_c + 4];
  alignas(32) uint8_t q_buf[8][kSubTiles][32];   // 4 KB in L1D: [r2][k_sub][32 bytes]
  alignas(32) __m256i acc_v[kMaxChunkT][8];      // vector int32 accumulators kept across full K (zero mid-K hsum!)
  alignas(32) int32_t acc_s[kMaxChunkT][16];     // used for non-safe_maddubs codes

  for (int t_rel = 0; t_rel < tr_n; ++t_rel) {
    const int tr = tr0 + t_rel;
    const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * TTraits::W;
    if constexpr (TTraits::safe_maddubs) {
      std::memset(acc_v, 0, static_cast<size_t>(T) * 8u * sizeof(__m256i));
    } else {
      std::memset(acc_s, 0, static_cast<size_t>(T) * 16u * sizeof(int32_t));
    }

    for (int tc0 = 0; tc0 < tc_n; tc0 += kSubTiles) {
      const int kn = (tc_n - tc0 < kSubTiles) ? (tc_n - tc0) : kSubTiles;
      if (tc0 + kSubTiles < tc_n) {
        _mm_prefetch(reinterpret_cast<const char*>(row_tiles + static_cast<int64_t>(tc0 + kSubTiles) * TTraits::W),
                     _MM_HINT_T0);
      }

      // 1. Decode `kn` 16x16 tiles ONCE into L1D `q_buf[r2][k][32]`.
      for (int k = 0; k < kn; ++k) {
        const uint32_t* tile = row_tiles + static_cast<int64_t>(tc0 + k) * TTraits::W;
        load_tile_circular_avx2<CODE>(tile, tmp);
        for (int r2 = 0; r2 < 8; ++r2) {
          const __m256i q = decode_tile_rowpair_avx2<CODE>(tile, tmp, r2);
          _mm256_store_si256(reinterpret_cast<__m256i*>(q_buf[r2][k]), q);
        }
      }

      const int col_base = tc0 << 4;

      if constexpr (TTraits::safe_maddubs) {
        // 2. Register-blocked 2-row-pair (4 output rows) x 4-token microkernel (8 YMM accs, 2x fewer x loads, 0 mid-K hsum!)
        int t0 = 0;
        for (; t0 + 4 <= T; t0 += 4) {
          const int8_t* xp0 = x_ptrs[t0 + 0] + col_base;
          const int8_t* xp1 = x_ptrs[t0 + 1] + col_base;
          const int8_t* xp2 = x_ptrs[t0 + 2] + col_base;
          const int8_t* xp3 = x_ptrs[t0 + 3] + col_base;

          for (int r2p = 0; r2p < 4; ++r2p) {
            const int ra = r2p << 1;
            const int rb = ra + 1;
            __m256i a0 = acc_v[t0 + 0][ra];
            __m256i a1 = acc_v[t0 + 1][ra];
            __m256i a2 = acc_v[t0 + 2][ra];
            __m256i a3 = acc_v[t0 + 3][ra];
            __m256i b0 = acc_v[t0 + 0][rb];
            __m256i b1 = acc_v[t0 + 1][rb];
            __m256i b2 = acc_v[t0 + 2][rb];
            __m256i b3 = acc_v[t0 + 3][rb];

            int k = 0;
            for (; k + 1 < kn; k += 2) {
              const __m256i qa0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[ra][k]));
              const __m256i qa1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[ra][k + 1]));
              const __m256i qb0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[rb][k]));
              const __m256i qb1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[rb][k + 1]));
              const int off0 = k << 4;
              const int off1 = (k + 1) << 4;
              auto mac_dual = [&](const int8_t* xp, __m256i& aa, __m256i& ab) {
                // Keep live YMMs <= 16 (8 acc + 4 q + 1 ones16 + 3 temps): x0 dies before x1 loads, pa dies before pb!
                const __m256i x0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + off0)));
                __m256i pa = _mm256_maddubs_epi16(qa0, x0);
                __m256i pb = _mm256_maddubs_epi16(qb0, x0);
                const __m256i x1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + off1)));
                pa = _mm256_add_epi16(pa, _mm256_maddubs_epi16(qa1, x1));
                aa = _mm256_add_epi32(aa, _mm256_madd_epi16(pa, ones16));
                pb = _mm256_add_epi16(pb, _mm256_maddubs_epi16(qb1, x1));
                ab = _mm256_add_epi32(ab, _mm256_madd_epi16(pb, ones16));
              };
              mac_dual(xp0, a0, b0);
              mac_dual(xp1, a1, b1);
              mac_dual(xp2, a2, b2);
              mac_dual(xp3, a3, b3);
            }
            if (k < kn) {
              const __m256i qa0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[ra][k]));
              const __m256i qb0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[rb][k]));
              const int off0 = k << 4;
              auto mac_dual1 = [&](const int8_t* xp, __m256i& aa, __m256i& ab) {
                const __m256i x0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + off0)));
                aa = _mm256_add_epi32(aa, _mm256_madd_epi16(_mm256_maddubs_epi16(qa0, x0), ones16));
                ab = _mm256_add_epi32(ab, _mm256_madd_epi16(_mm256_maddubs_epi16(qb0, x0), ones16));
              };
              mac_dual1(xp0, a0, b0);
              mac_dual1(xp1, a1, b1);
              mac_dual1(xp2, a2, b2);
              mac_dual1(xp3, a3, b3);
            }
            acc_v[t0 + 0][ra] = a0;
            acc_v[t0 + 1][ra] = a1;
            acc_v[t0 + 2][ra] = a2;
            acc_v[t0 + 3][ra] = a3;
            acc_v[t0 + 0][rb] = b0;
            acc_v[t0 + 1][rb] = b1;
            acc_v[t0 + 2][rb] = b2;
            acc_v[t0 + 3][rb] = b3;
          }
        }
        for (; t0 < T; ++t0) {
          const int8_t* xp = x_ptrs[t0] + col_base;
          __m256i a0 = acc_v[t0][0], a1 = acc_v[t0][1], a2 = acc_v[t0][2], a3 = acc_v[t0][3];
          __m256i a4 = acc_v[t0][4], a5 = acc_v[t0][5], a6 = acc_v[t0][6], a7 = acc_v[t0][7];
          int k = 0;
          for (; k + 1 < kn; k += 2) {
            const __m256i x0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + (k << 4))));
            const __m256i x1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + ((k + 1) << 4))));
            auto step2 = [&](int r2, __m256i& a) {
              const __m256i q0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[r2][k]));
              const __m256i q1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[r2][k + 1]));
              const __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(q0, x0), _mm256_maddubs_epi16(q1, x1));
              a = _mm256_add_epi32(a, _mm256_madd_epi16(p, ones16));
            };
            step2(0, a0); step2(1, a1); step2(2, a2); step2(3, a3);
            step2(4, a4); step2(5, a5); step2(6, a6); step2(7, a7);
          }
          if (k < kn) {
            const __m256i x0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + (k << 4))));
            auto step1 = [&](int r2, __m256i& a) {
              const __m256i q0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[r2][k]));
              a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), ones16));
            };
            step1(0, a0); step1(1, a1); step1(2, a2); step1(3, a3);
            step1(4, a4); step1(5, a5); step1(6, a6); step1(7, a7);
          }
          acc_v[t0][0] = a0; acc_v[t0][1] = a1; acc_v[t0][2] = a2; acc_v[t0][3] = a3;
          acc_v[t0][4] = a4; acc_v[t0][5] = a5; acc_v[t0][6] = a6; acc_v[t0][7] = a7;
        }
      } else {
        // Zero-saturation u8->u16 * i16 -> i32 path for t2 / t2p5 / t3 / t5 / t6 (T_BLK=4)
        int t0 = 0;
        for (; t0 + 4 <= T; t0 += 4) {
          const int16_t* xp0 = x16_ptrs[t0 + 0] + col_base;
          const int16_t* xp1 = x16_ptrs[t0 + 1] + col_base;
          const int16_t* xp2 = x16_ptrs[t0 + 2] + col_base;
          const int16_t* xp3 = x16_ptrs[t0 + 3] + col_base;
          for (int r2 = 0; r2 < 8; ++r2) {
            __m256i a0_lo = _mm256_setzero_si256(), a0_hi = _mm256_setzero_si256();
            __m256i a1_lo = _mm256_setzero_si256(), a1_hi = _mm256_setzero_si256();
            __m256i a2_lo = _mm256_setzero_si256(), a2_hi = _mm256_setzero_si256();
            __m256i a3_lo = _mm256_setzero_si256(), a3_hi = _mm256_setzero_si256();
            for (int k = 0; k < kn; ++k) {
              const __m256i q = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[r2][k]));
              const __m256i qlo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(q));
              const __m256i qhi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(q, 1));
              const int off = k << 4;
              const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp0 + off));
              const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp1 + off));
              const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp2 + off));
              const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp3 + off));
              a0_lo = _mm256_add_epi32(a0_lo, _mm256_madd_epi16(qlo, x0));
              a0_hi = _mm256_add_epi32(a0_hi, _mm256_madd_epi16(qhi, x0));
              a1_lo = _mm256_add_epi32(a1_lo, _mm256_madd_epi16(qlo, x1));
              a1_hi = _mm256_add_epi32(a1_hi, _mm256_madd_epi16(qhi, x1));
              a2_lo = _mm256_add_epi32(a2_lo, _mm256_madd_epi16(qlo, x2));
              a2_hi = _mm256_add_epi32(a2_hi, _mm256_madd_epi16(qhi, x2));
              a3_lo = _mm256_add_epi32(a3_lo, _mm256_madd_epi16(qlo, x3));
              a3_hi = _mm256_add_epi32(a3_hi, _mm256_madd_epi16(qhi, x3));
            }
            acc_s[t0 + 0][2 * r2 + 0] += hsum_8_epi32_avx2(a0_lo);
            acc_s[t0 + 0][2 * r2 + 1] += hsum_8_epi32_avx2(a0_hi);
            acc_s[t0 + 1][2 * r2 + 0] += hsum_8_epi32_avx2(a1_lo);
            acc_s[t0 + 1][2 * r2 + 1] += hsum_8_epi32_avx2(a1_hi);
            acc_s[t0 + 2][2 * r2 + 0] += hsum_8_epi32_avx2(a2_lo);
            acc_s[t0 + 2][2 * r2 + 1] += hsum_8_epi32_avx2(a2_hi);
            acc_s[t0 + 3][2 * r2 + 0] += hsum_8_epi32_avx2(a3_lo);
            acc_s[t0 + 3][2 * r2 + 1] += hsum_8_epi32_avx2(a3_hi);
          }
        }
        for (; t0 < T; ++t0) {
          const int16_t* xp = x16_ptrs[t0] + col_base;
          for (int r2 = 0; r2 < 8; ++r2) {
            __m256i alo = _mm256_setzero_si256(), ahi = _mm256_setzero_si256();
            for (int k = 0; k < kn; ++k) {
              const __m256i q = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[r2][k]));
              const __m256i qlo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(q));
              const __m256i qhi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(q, 1));
              const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + (k << 4)));
              alo = _mm256_add_epi32(alo, _mm256_madd_epi16(qlo, xv));
              ahi = _mm256_add_epi32(ahi, _mm256_madd_epi16(qhi, xv));
            }
            acc_s[t0][2 * r2 + 0] += hsum_8_epi32_avx2(alo);
            acc_s[t0][2 * r2 + 1] += hsum_8_epi32_avx2(ahi);
          }
        }
      }
    }

    const int base_row = tr << 4;
    const __m256 sr0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row))),
                                     _mm256_set1_ps(unit));
    const __m256 sr1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row + 8))),
                                     _mm256_set1_ps(unit));
    alignas(32) float sr_arr[16];
    _mm256_store_ps(sr_arr, sr0);
    _mm256_store_ps(sr_arr + 8, sr1);

    for (int t = 0; t < T; ++t) {
      float* dst = y_out + static_cast<size_t>(t) * static_cast<size_t>(ld_y) + static_cast<size_t>(t_rel) * 16u;
      const float xs = x_scales[t];
      const int32_t xa = x_sums[t];
      if constexpr (TTraits::safe_maddubs) {
        int32_t s16[16];
        for (int r2 = 0; r2 < 8; ++r2) {
          hsum_2x4_epi32_avx2(acc_v[t][r2], s16[2 * r2], s16[2 * r2 + 1]);
        }
        for (int lr = 0; lr < 16; ++lr) {
          dst[lr] = fitq1_epilogue_scale(s16[lr], xa, c256, xs, sr_arr[lr]);
        }
      } else {
        for (int lr = 0; lr < 16; ++lr) {
          dst[lr] = fitq1_epilogue_scale(acc_s[t][lr], xa, c256, xs, sr_arr[lr]);
        }
      }
    }
  }
}

void dispatch_gemm_rows_avx2(uint8_t code, const uint32_t* streams, const uint16_t* s_row, float unit, int32_t c256,
                             int row0, int n_rows, int K,
                             const int8_t* const* x_ptrs, const int16_t* const* x16_ptrs,
                             const float* x_scales, const int32_t* x_sums,
                             int T, float* y_out, int ld_y) {
  if (T == 1) {
    switch (code) {
      case kCodeT2:   gemm_rows_t1_avx2<kCodeT2>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x16_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT2P5: gemm_rows_t1_avx2<kCodeT2P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x16_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT3:   gemm_rows_t1_avx2<kCodeT3>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x16_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT3P5: gemm_rows_t1_avx2<kCodeT3P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x16_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT4:   gemm_rows_t1_avx2<kCodeT4>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x16_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT5:   gemm_rows_t1_avx2<kCodeT5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x16_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT6:   gemm_rows_t1_avx2<kCodeT6>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x16_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      default: break;
    }
    return;
  }
  switch (code) {
    case kCodeT2:   gemm_rows_multi_avx2<kCodeT2>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT2P5: gemm_rows_multi_avx2<kCodeT2P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT3:   gemm_rows_multi_avx2<kCodeT3>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT3P5: gemm_rows_multi_avx2<kCodeT3P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT4:   gemm_rows_multi_avx2<kCodeT4>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT5:   gemm_rows_multi_avx2<kCodeT5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT6:   gemm_rows_multi_avx2<kCodeT6>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    default: break;
  }
}

// Fast AVX2 8-element in-register butterfly (h = 1, 2, 4).
inline __m256 fwht8_reg_avx2(__m256 v) {
  // h = 1: pairs (0,1), (2,3), (4,5), (6,7)
  const __m256 sign1 = _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f);
  v = _mm256_add_ps(_mm256_mul_ps(v, sign1), _mm256_permute_ps(v, 0xB1));
  // h = 2: pairs (0,2), (1,3), (4,6), (5,7)
  const __m256 sign2 = _mm256_setr_ps(1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f);
  v = _mm256_add_ps(_mm256_mul_ps(v, sign2), _mm256_permute_ps(v, 0x4E));
  // h = 4: 128-bit lanes
  const __m256 swapped = _mm256_permute2f128_ps(v, v, 0x01);
  const __m256 sign4 = _mm256_setr_ps(1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f);
  return _mm256_add_ps(_mm256_mul_ps(v, sign4), swapped);
}

// Fast AVX2 FWHT for any power-of-2 block size b >= 8 (specialized register stages for b == 128 and general loop for b > 8).
void fwht_avx2(float* x, int b) {
  if (b <= 1) return;
  if (b < 8) {
    fwht_scalar(x, b);
    return;
  }
  // Stages h = 1, 2, 4 in registers across all 8-wide chunks
  for (int i = 0; i < b; i += 8) {
    const __m256 v = _mm256_loadu_ps(x + i);
    _mm256_storeu_ps(x + i, fwht8_reg_avx2(v));
  }
  // Stages h = 8, 16, ..., b/2
  for (int h = 8; h < b; h <<= 1) {
    for (int i = 0; i < b; i += (h << 1)) {
      for (int j = 0; j < h; j += 8) {
        const __m256 a = _mm256_loadu_ps(x + i + j);
        const __m256 c = _mm256_loadu_ps(x + i + j + h);
        _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, c));
        _mm256_storeu_ps(x + i + j + h, _mm256_sub_ps(a, c));
      }
    }
  }
  const __m256 inv_s = _mm256_set1_ps(1.0f / std::sqrt(static_cast<float>(b)));
  for (int i = 0; i < b; i += 8) {
    _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv_s));
  }
}

// Apply bit-packed sign mask (짹1) to 8 contiguous floats starting at global index `idx0` (idx0 % 8 == 0).
inline __m256 apply_signs8_avx2(__m256 v, const uint32_t* signs, int idx0) {
  if (!signs) return v;
  const uint32_t byte8 = (signs[idx0 >> 5] >> (idx0 & 31)) & 0xFFu;
  const __m256i m = _mm256_set1_epi32(static_cast<int>(byte8));
  const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const __m256i cmp = _mm256_cmpeq_epi32(_mm256_and_si256(m, bit), bit);
  const __m256 sbit = _mm256_castsi256_ps(_mm256_slli_epi32(cmp, 31));
  return _mm256_xor_ps(v, sbit);
}

void inv_rot_out_range_avx2(float* y, const uint32_t* out_signs, int row0, int n_rows, int rot_out) {
  if (rot_out <= 1) return;
  if (rot_out < 8 || (row0 & 7) != 0) {
    inv_rot_out_range_scalar(y, out_signs, row0, n_rows, rot_out);
    return;
  }
  for (int off = 0; off < n_rows; off += rot_out) {
    fwht_avx2(y + off, rot_out);
    if (out_signs) {
      for (int i = 0; i < rot_out; i += 8) {
        const __m256 v = _mm256_loadu_ps(y + off + i);
        _mm256_storeu_ps(y + off + i, apply_signs8_avx2(v, out_signs, row0 + off + i));
      }
    }
  }
}

// Branchless AVX2 clamped_relu2 with doubled-angle Pad챕 [7/6] tanh (max abs err <= 3.05e-8 across [0, inf)!).
inline __m256 clamped_relu2_avx2(__m256 x, __m256 v_clamp, __m256 v_inv_clamp, bool has_clamp) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 pos = _mm256_max_ps(x, zero);
  if (!has_clamp) {
    return _mm256_mul_ps(pos, pos);
  }
  const __m256 z = _mm256_min_ps(_mm256_mul_ps(pos, v_inv_clamp), _mm256_set1_ps(9.0f));
  const __m256 zq = _mm256_mul_ps(z, _mm256_set1_ps(0.25f));
  const __m256 z2 = _mm256_mul_ps(zq, zq);
  // Pade [7/6] on zq in [0, 2.25]
  __m256 num = _mm256_fmadd_ps(z2, _mm256_add_ps(_mm256_set1_ps(378.0f), z2), _mm256_set1_ps(17325.0f));
  num = _mm256_mul_ps(zq, _mm256_fmadd_ps(z2, num, _mm256_set1_ps(135135.0f)));
  __m256 den = _mm256_fmadd_ps(z2, _mm256_fmadd_ps(z2, _mm256_set1_ps(28.0f), _mm256_set1_ps(3150.0f)),
                               _mm256_set1_ps(62370.0f));
  den = _mm256_fmadd_ps(z2, den, _mm256_set1_ps(135135.0f));
  __m256 t = _mm256_div_ps(num, den);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  t = _mm256_div_ps(_mm256_mul_ps(two, t), _mm256_fmadd_ps(t, t, one));
  t = _mm256_div_ps(_mm256_mul_ps(two, t), _mm256_fmadd_ps(t, t, one));
  const __m256 y = _mm256_mul_ps(v_clamp, t);
  return _mm256_mul_ps(y, y);
}

void rot_in_range_avx2(float* h, const uint32_t* sign_in, int col0, int n_cols, int rot_in) {
  if (rot_in <= 1) return;
  if ((col0 & 7) != 0 || (n_cols & 7) != 0) {
    rot_in_range_scalar(h, sign_in, col0, n_cols, rot_in);
    return;
  }
  if (sign_in) {
    for (int i = 0; i < n_cols; i += 8) {
      const __m256 v = _mm256_loadu_ps(h + i);
      _mm256_storeu_ps(h + i, apply_signs8_avx2(v, sign_in, col0 + i));
    }
  }
  for (int off = 0; off < n_cols; off += rot_in) {
    fwht_avx2(h + off, rot_in);
  }
}

void relu2_rot_in_range_avx2(float* h, const uint32_t* sign_in, int col0, int n_cols, int rot_in, float clamp_c) {
  if ((col0 & 7) != 0 || (n_cols & 7) != 0) {
    relu2_rot_in_range_scalar(h, sign_in, col0, n_cols, rot_in, clamp_c);
    return;
  }
  const bool has_clamp = (clamp_c > 0.0f);
  const __m256 v_clamp = _mm256_set1_ps(clamp_c);
  const __m256 v_inv_clamp = _mm256_set1_ps(has_clamp ? (1.0f / clamp_c) : 0.0f);
  const bool apply_s = (rot_in > 1 && sign_in != nullptr);
  for (int i = 0; i < n_cols; i += 8) {
    __m256 v = clamped_relu2_avx2(_mm256_loadu_ps(h + i), v_clamp, v_inv_clamp, has_clamp);
    if (apply_s) v = apply_signs8_avx2(v, sign_in, col0 + i);
    _mm256_storeu_ps(h + i, v);
  }
  if (rot_in > 1) {
    for (int off = 0; off < n_cols; off += rot_in) {
      fwht_avx2(h + off, rot_in);
    }
  }
}

void quantize_a8_row_avx2(const float* src, int K, int8_t* dst_i8, int16_t* dst_i16, float& out_scale,
                          int32_t& out_sum) {
  if ((K & 15) != 0) {
    quantize_a8_row_scalar(src, K, dst_i8, dst_i16, out_scale, out_sum);
    return;
  }
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  __m256 vmax = _mm256_setzero_ps();
  for (int i = 0; i < K; i += 8) {
    vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(src + i), abs_mask));
  }
  __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
  m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
  m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
  float amax = _mm_cvtss_f32(m128);
  if (amax < 1e-8f) amax = 1e-8f;

  const __m256 v_inv = _mm256_set1_ps(127.0f / amax);
  const __m256i v_lo = _mm256_set1_epi32(-127);
  const __m256i v_hi = _mm256_set1_epi32(127);
  __m256i vsum = _mm256_setzero_si256();

  for (int i = 0; i < K; i += 16) {
    const __m256i q0 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i), v_inv))));
    const __m256i q1 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 8), v_inv))));
    vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(q0, q1));
    // Pack 2x8 int32 -> 16 int16 in lane order
    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    if (dst_i16) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_i16 + i), p16);
    }
    const __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_i8 + i), p8);
  }

  out_scale = amax * (1.0f / 127.0f);
  out_sum = hsum_8_epi32_avx2(vsum);
}

void widen_i8_to_i16_avx2(const int8_t* src, int16_t* dst, int K) {
  int i = 0;
  for (; i + 16 <= K; i += 16) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepi8_epi16(v));
  }
  for (; i < K; ++i) dst[i] = static_cast<int16_t>(src[i]);
}

void axpy_f32_avx2(float* dst, const float* src, float w, int n) {
  const __m256 vw = _mm256_set1_ps(w);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 d = _mm256_loadu_ps(dst + i);
    const __m256 s = _mm256_loadu_ps(src + i);
    _mm256_storeu_ps(dst + i, _mm256_add_ps(d, _mm256_mul_ps(vw, s)));
  }
  for (; i < n; ++i) dst[i] += w * src[i];
}

void scale_store_f32_avx2(float* dst, const float* src, float w, int n) {
  const __m256 vw = _mm256_set1_ps(w);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(vw, _mm256_loadu_ps(src + i)));
  }
  for (; i < n; ++i) dst[i] = w * src[i];
}

void add_f32_avx2(float* dst, const float* src, int n) {
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
  }
  for (; i < n; ++i) dst[i] += src[i];
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif  // VX_M5_X86

// =================================================================================================
// Unified ISA-Dispatched Helpers
// =================================================================================================

inline void run_gemm_rows(CpuIsa isa, uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                          float unit, int32_t c256, int row0, int n_rows, int K,
                          const int8_t* const* x_ptrs, const int16_t* const* x16_ptrs,
                          const float* x_scales, const int32_t* x_sums,
                          int T, float* y_out, int ld_y) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    dispatch_gemm_rows_avx2(code, streams, s_row, unit, c256, row0, n_rows, K,
                            x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y);
    return;
  }
#else
  (void)isa;
  (void)x16_ptrs;
#endif
  dispatch_gemm_rows_scalar(code, streams, s_row, unit, c256, row0, n_rows, K,
                            x_ptrs, x_scales, x_sums, T, y_out, ld_y);
}

inline void run_inv_rot_out(CpuIsa isa, float* y, const uint32_t* out_signs, int row0, int n_rows, int rot_out) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    inv_rot_out_range_avx2(y, out_signs, row0, n_rows, rot_out);
    return;
  }
#else
  (void)isa;
#endif
  inv_rot_out_range_scalar(y, out_signs, row0, n_rows, rot_out);
}

inline void run_rot_in(CpuIsa isa, float* h, const uint32_t* sign_in, int col0, int n_cols, int rot_in) {
  if (rot_in <= 1) return;
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    rot_in_range_avx2(h, sign_in, col0, n_cols, rot_in);
    return;
  }
#else
  (void)isa;
#endif
  rot_in_range_scalar(h, sign_in, col0, n_cols, rot_in);
}

inline void run_relu2_rot_in(CpuIsa isa, float* h, const uint32_t* sign_in, int col0, int n_cols,
                             int rot_in, float clamp_c) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    relu2_rot_in_range_avx2(h, sign_in, col0, n_cols, rot_in, clamp_c);
    return;
  }
#else
  (void)isa;
#endif
  relu2_rot_in_range_scalar(h, sign_in, col0, n_cols, rot_in, clamp_c);
}

inline void run_quantize_a8(CpuIsa isa, const float* src, int K, int8_t* dst_i8, int16_t* dst_i16,
                            float& out_scale, int32_t& out_sum) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    quantize_a8_row_avx2(src, K, dst_i8, dst_i16, out_scale, out_sum);
    return;
  }
#else
  (void)isa;
#endif
  quantize_a8_row_scalar(src, K, dst_i8, dst_i16, out_scale, out_sum);
}

inline void run_widen_i8(CpuIsa isa, const int8_t* src, int16_t* dst, int K) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    widen_i8_to_i16_avx2(src, dst, K);
    return;
  }
#else
  (void)isa;
#endif
  for (int i = 0; i < K; ++i) dst[i] = static_cast<int16_t>(src[i]);
}

inline void run_axpy(CpuIsa isa, float* dst, const float* src, float w, int n) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    axpy_f32_avx2(dst, src, w, n);
    return;
  }
#else
  (void)isa;
#endif
  for (int i = 0; i < n; ++i) dst[i] += w * src[i];
}

inline void run_scale_store(CpuIsa isa, float* dst, const float* src, float w, int n) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    scale_store_f32_avx2(dst, src, w, n);
    return;
  }
#else
  (void)isa;
#endif
  for (int i = 0; i < n; ++i) dst[i] = w * src[i];
}

inline void run_add(CpuIsa isa, float* dst, const float* src, int n) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    add_f32_avx2(dst, src, n);
    return;
  }
#else
  (void)isa;
#endif
  for (int i = 0; i < n; ++i) dst[i] += src[i];
}

constexpr int kRowLockStripes = 64;
struct PaddedSpinLock {
  std::atomic_flag flag = ATOMIC_FLAG_INIT;
  uint8_t pad_[63] = {};
  void lock() {
    while (flag.test_and_set(std::memory_order_acquire)) cpu_pause();
  }
  void unlock() { flag.clear(std::memory_order_release); }
};

struct PaddedAtomicInt {
  std::atomic<int> v{0};
  uint8_t pad_[60] = {};
};

struct PaddedAtomicU64 {
  std::atomic<uint64_t> v{0};
  uint8_t pad_[56] = {};
};

struct WorkerScratch {
  std::vector<float> h_buf;
  std::vector<int8_t> h_i8;
  std::vector<int16_t> h_i16;
  std::vector<float> y_buf;
  std::vector<float> z_local;
};

struct ShardedTask {
  int exp_idx = 0;
  int row0 = 0;
  int n_rows = 0;
};

}  // namespace

// =================================================================================================
// Runtime ISA & Core Selection
// =================================================================================================

CpuIsa select_cpu_isa() {
  const char* env = std::getenv("VX_CPU_ISA");
  if (env && *env) {
    std::string s(env);
    for (char& c : s) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (s == "scalar" || s == "0" || s == "off") return CpuIsa::Scalar;
  }
#if defined(VX_M5_X86)
  const auto isa = platform::isa_flags();
  if (isa.avx2 && isa.fma && isa.f16c) return CpuIsa::Avx2;
#endif
  return CpuIsa::Scalar;
}

const char* cpu_isa_name(CpuIsa isa) {
  return (isa == CpuIsa::Avx2) ? "avx2" : "scalar";
}

int default_cpu_threads() {
  if (const char* env = std::getenv("VX_M5_CPU_THREADS"); env && *env) {
    const int v = std::atoi(env);
    if (v > 0) return std::min(v, 128);
  }
  const auto ci = platform::cpu_info();
  int p_cores = 0;
  if (!ci.cpus.empty()) {
    std::vector<int> seen_p, seen_all;
    for (const auto& c : ci.cpus) {
      if (std::find(seen_all.begin(), seen_all.end(), c.core) == seen_all.end()) {
        seen_all.push_back(c.core);
      }
      if (c.kind == platform::CoreKind::Performance) {
        if (std::find(seen_p.begin(), seen_p.end(), c.core) == seen_p.end()) {
          seen_p.push_back(c.core);
        }
      }
    }
    p_cores = !seen_p.empty() ? static_cast<int>(seen_p.size()) : static_cast<int>(seen_all.size());
  }
  if (p_cores <= 0) {
    p_cores = ci.physical_cores > 0 ? ci.physical_cores
                                    : std::max(1, static_cast<int>(std::thread::hardware_concurrency() / 2));
  }
  // Leave 1 physical core free for GPU driver/main submission loop on >= 6-core machines.
  if (p_cores >= 6) return std::min(p_cores - 1, 32);
  return std::max(1, p_cores);
}

// =================================================================================================
// Persistent Spin-Hybrid Async Worker Pool
// =================================================================================================

struct Fitq1CpuPool::Impl {
  int n_threads = 1;
  CpuIsa isa = CpuIsa::Scalar;

  std::vector<std::thread> workers;
  std::vector<WorkerScratch> scratch;
  std::vector<platform::LogicalCpu> pin_targets;

  // Synchronization state (cache-line separated to eliminate NUMA false sharing!)
  std::mutex mtx;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  PaddedAtomicU64 job_gen;
  PaddedAtomicU64 done_gen;
  PaddedAtomicInt active_workers;
  PaddedAtomicInt sleeping_workers;
  PaddedAtomicInt waiting_done;
  PaddedAtomicU64 worker_done_ns;
  std::atomic<bool> stop_flag{false};
  bool in_flight = false;
  uint64_t cur_gen = 0;
  uint64_t t_start_ns = 0;
  double last_ms = 0.0;

  static uint64_t steady_now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  // Active job state (read-only by workers during a job)
  BatchJob job{};
  bool use_sharded = false;
  bool use_local_z = false;
  bool need_z_i16 = false;
  std::vector<int16_t> z_i16_buf;  // [R, D_lat] only when any up expert needs i16

  // Dynamic work-stealing counters & barriers (each on its own 64B cache line!)
  PaddedAtomicInt next_exp;
  PaddedAtomicInt next_up_task;
  PaddedAtomicInt next_q_cell;
  PaddedAtomicInt next_dn_task;
  PaddedAtomicInt bar1_done;
  PaddedAtomicInt bar2_done;

  // Sharded decode/verify metadata & persistent scratch
  std::vector<ShardedTask> up_tasks;
  std::vector<ShardedTask> dn_tasks;
  std::vector<int> sh_cell_exp;
  std::vector<float> sh_h_rot;
  std::vector<int8_t> sh_h_i8;
  std::vector<int16_t> sh_h_i16;
  std::vector<float> sh_h_scale;
  std::vector<int32_t> sh_h_sum;
  bool any_dn_i16 = false;

  PaddedSpinLock row_locks[kRowLockStripes];

  Impl(int nt, CpuIsa is) : n_threads(std::max(1, nt)), isa(is) {
    scratch.resize(static_cast<size_t>(n_threads));
    // Collect physical cores (one logical CPU per physical core, P-cores first) for optional pinning.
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

    workers.reserve(static_cast<size_t>(n_threads));
    try {
      for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([this, t] { worker_loop(t); });
      }
    } catch (...) {
      stop_flag.store(true, std::memory_order_seq_cst);
      {
        std::lock_guard<std::mutex> g(mtx);
        job_gen.v.fetch_add(1, std::memory_order_seq_cst);
      }
      cv_start.notify_all();
      for (auto& th : workers) {
        if (th.joinable()) th.join();
      }
      throw;
    }
  }

  ~Impl() {
    if (in_flight) wait_impl();
    stop_flag.store(true, std::memory_order_seq_cst);
    {
      std::lock_guard<std::mutex> g(mtx);
      job_gen.v.fetch_add(1, std::memory_order_seq_cst);
    }
    cv_start.notify_all();
    for (auto& th : workers) {
      if (th.joinable()) th.join();
    }
  }

  void run_whole_expert_worker(int tid) {
    WorkerScratch& ws = scratch[static_cast<size_t>(tid)];
    const int D = job.D_lat;
    const int F = job.exp_ff;
    const int R = job.R;

    const size_t h_need = static_cast<size_t>(kMaxChunkT) * static_cast<size_t>(F);
    if (ws.h_buf.size() < h_need) ws.h_buf.resize(h_need);
    if (ws.h_i8.size() < h_need) ws.h_i8.resize(h_need);
    if (ws.y_buf.size() < static_cast<size_t>(kMaxChunkT) * static_cast<size_t>(D)) {
      ws.y_buf.resize(static_cast<size_t>(kMaxChunkT) * static_cast<size_t>(D));
    }
    if (use_local_z) {
      const size_t z_need = static_cast<size_t>(R) * static_cast<size_t>(D);
      if (ws.z_local.size() < z_need) ws.z_local.resize(z_need);
      std::memset(ws.z_local.data(), 0, z_need * sizeof(float));
    }

    const int8_t* z_ptrs[kMaxChunkT];
    const int16_t* z16_ptrs[kMaxChunkT];
    float z_sc[kMaxChunkT];
    int32_t z_su[kMaxChunkT];

    const int8_t* h_ptrs[kMaxChunkT];
    const int16_t* h16_ptrs[kMaxChunkT];
    float h_sc[kMaxChunkT];
    int32_t h_su[kMaxChunkT];

    for (;;) {
      const int e = next_exp.v.fetch_add(1, std::memory_order_relaxed);
      if (e >= job.n_experts) break;
      const HostExpertDesc& ex = job.experts[e];
      const int c_beg = job.starts[e];
      const int c_end = job.starts[e + 1];
      if (c_beg >= c_end) continue;

      const bool dn_i16 = (isa == CpuIsa::Avx2) && code_needs_i16(ex.dn_code);
      if (dn_i16 && ws.h_i16.size() < h_need) ws.h_i16.resize(h_need);

      for (int c0 = c_beg; c0 < c_end; c0 += kMaxChunkT) {
        const int cn = std::min(kMaxChunkT, c_end - c0);
        for (int i = 0; i < cn; ++i) {
          const int rw = job.cell_row[c0 + i];
          z_ptrs[i] = job.z_i8 + static_cast<size_t>(rw) * static_cast<size_t>(D);
          z16_ptrs[i] = need_z_i16 ? (z_i16_buf.data() + static_cast<size_t>(rw) * static_cast<size_t>(D)) : nullptr;
          z_sc[i] = job.z_scale[rw];
          z_su[i] = job.z_sum[rw];
        }

        // 1. Up GEMM [cn, F]
        run_gemm_rows(isa, ex.up_code, ex.up_streams, ex.up_s_row, ex.up_unit, ex.up_c256,
                      0, F, D, z_ptrs, z16_ptrs, z_sc, z_su, cn, ws.h_buf.data(), F);

        // 2. Per-cell: inv_rot_out -> clamped_relu2 -> sign_in_down + FWHT(dn_rot_in) -> A8 quant
        for (int i = 0; i < cn; ++i) {
          float* hi = ws.h_buf.data() + static_cast<size_t>(i) * static_cast<size_t>(F);
          run_inv_rot_out(isa, hi, ex.up_out_signs, 0, F, static_cast<int>(ex.up_rot_out));
          run_relu2_rot_in(isa, hi, ex.dn_sign_in, 0, F, static_cast<int>(ex.dn_rot_in), job.clamp_c);
          int8_t* h8 = ws.h_i8.data() + static_cast<size_t>(i) * static_cast<size_t>(F);
          int16_t* h16 = dn_i16 ? (ws.h_i16.data() + static_cast<size_t>(i) * static_cast<size_t>(F)) : nullptr;
          run_quantize_a8(isa, hi, F, h8, h16, h_sc[i], h_su[i]);
          h_ptrs[i] = h8;
          h16_ptrs[i] = h16;
        }

        // 3. Down GEMM [cn, D]
        run_gemm_rows(isa, ex.dn_code, ex.dn_streams, ex.dn_s_row, ex.dn_unit, ex.dn_c256,
                      0, D, F, h_ptrs, h16_ptrs, h_sc, h_su, cn, ws.y_buf.data(), D);

        // 4. Per-cell: inv_rot_out + weighted scatter into z_out
        for (int i = 0; i < cn; ++i) {
          float* yi = ws.y_buf.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
          run_inv_rot_out(isa, yi, ex.dn_out_signs, 0, D, static_cast<int>(ex.dn_rot_out));
          const int rw = job.cell_row[c0 + i];
          const float w = job.cell_w[c0 + i];
          if (job.cell_out) {
            run_scale_store(isa, job.cell_out + static_cast<size_t>(c0 + i) * static_cast<size_t>(D), yi, w, D);
          } else if (use_local_z) {
            run_axpy(isa, ws.z_local.data() + static_cast<size_t>(rw) * static_cast<size_t>(D), yi, w, D);
          } else {
            PaddedSpinLock& lk = row_locks[rw & (kRowLockStripes - 1)];
            lk.lock();
            run_axpy(isa, job.z_out + static_cast<size_t>(rw) * static_cast<size_t>(D), yi, w, D);
            lk.unlock();
          }
        }
      }
    }
  }

  void run_sharded_worker(int tid) {
    WorkerScratch& ws = scratch[static_cast<size_t>(tid)];
    const int D = job.D_lat;
    const int F = job.exp_ff;
    const int R = job.R;
    if (use_local_z) {
      const size_t z_need = static_cast<size_t>(R) * static_cast<size_t>(D);
      if (ws.z_local.size() < z_need) ws.z_local.resize(z_need);
      std::memset(ws.z_local.data(), 0, z_need * sizeof(float));
    }

    const int8_t* x_ptrs[kMaxChunkT];
    const int16_t* x16_ptrs[kMaxChunkT];
    float x_sc[kMaxChunkT];
    int32_t x_su[kMaxChunkT];

    // Phase 1: Up shards [row0 .. row0 + n_rows) -> inv_rot_out -> clamped_relu2 -> sign_in + FWHT(dn_rot_in)
    const int n_up = static_cast<int>(up_tasks.size());
    for (;;) {
      const int idx = next_up_task.v.fetch_add(1, std::memory_order_relaxed);
      if (idx >= n_up) break;
      const ShardedTask& tk = up_tasks[static_cast<size_t>(idx)];
      const HostExpertDesc& ex = job.experts[tk.exp_idx];
      const int c_beg = job.starts[tk.exp_idx];
      const int c_end = job.starts[tk.exp_idx + 1];
      const int cn = c_end - c_beg;
      if (cn <= 0) continue;

      for (int i = 0; i < cn; ++i) {
        const int rw = job.cell_row[c_beg + i];
        x_ptrs[i] = job.z_i8 + static_cast<size_t>(rw) * static_cast<size_t>(D);
        x16_ptrs[i] = need_z_i16 ? (z_i16_buf.data() + static_cast<size_t>(rw) * static_cast<size_t>(D)) : nullptr;
        x_sc[i] = job.z_scale[rw];
        x_su[i] = job.z_sum[rw];
      }
      float* dst_base = sh_h_rot.data() + static_cast<size_t>(c_beg) * static_cast<size_t>(F) +
                        static_cast<size_t>(tk.row0);
      run_gemm_rows(isa, ex.up_code, ex.up_streams, ex.up_s_row, ex.up_unit, ex.up_c256,
                    tk.row0, tk.n_rows, D, x_ptrs, x16_ptrs, x_sc, x_su, cn, dst_base, F);
      for (int i = 0; i < cn; ++i) {
        float* hi = dst_base + static_cast<size_t>(i) * static_cast<size_t>(F);
        run_inv_rot_out(isa, hi, ex.up_out_signs, tk.row0, tk.n_rows, static_cast<int>(ex.up_rot_out));
        run_relu2_rot_in(isa, hi, nullptr, tk.row0, tk.n_rows, 1, job.clamp_c);
      }
    }

    // Barrier 1: wait for all Up shards to finish before dn_sign_in + FWHT(dn_rot_in) + A8 quantizing full rows
    if (bar1_done.v.fetch_add(1, std::memory_order_acq_rel) + 1 < n_threads) {
      while (bar1_done.v.load(std::memory_order_acquire) < n_threads) cpu_pause();
    }

    // Phase 2a: Apply Down input rotation (in L1D while hot!) and A8-quantize full rows [0..F) per cell
    for (;;) {
      const int cell = next_q_cell.v.fetch_add(1, std::memory_order_relaxed);
      if (cell >= job.n_cells) break;
      const HostExpertDesc& ex = job.experts[sh_cell_exp[static_cast<size_t>(cell)]];
      float* src = sh_h_rot.data() + static_cast<size_t>(cell) * static_cast<size_t>(F);
      run_rot_in(isa, src, ex.dn_sign_in, 0, F, static_cast<int>(ex.dn_rot_in));
      int8_t* dst8 = sh_h_i8.data() + static_cast<size_t>(cell) * static_cast<size_t>(F);
      int16_t* dst16 = any_dn_i16 ? (sh_h_i16.data() + static_cast<size_t>(cell) * static_cast<size_t>(F)) : nullptr;
      run_quantize_a8(isa, src, F, dst8, dst16, sh_h_scale[static_cast<size_t>(cell)],
                      sh_h_sum[static_cast<size_t>(cell)]);
    }

    // Barrier 2: wait for all cells to be quantized before Down shards
    if (bar2_done.v.fetch_add(1, std::memory_order_acq_rel) + 1 < n_threads) {
      while (bar2_done.v.load(std::memory_order_acquire) < n_threads) cpu_pause();
    }

    // Phase 2b: Down shards [row0 .. row0 + n_rows) -> inv_rot_out -> weighted accumulate into worker z_local
    const size_t y_need = static_cast<size_t>(kMaxChunkT) * static_cast<size_t>(D);
    if (ws.y_buf.size() < y_need) ws.y_buf.resize(y_need);
    const int n_dn = static_cast<int>(dn_tasks.size());
    for (;;) {
      const int idx = next_dn_task.v.fetch_add(1, std::memory_order_relaxed);
      if (idx >= n_dn) break;
      const ShardedTask& tk = dn_tasks[static_cast<size_t>(idx)];
      const HostExpertDesc& ex = job.experts[tk.exp_idx];
      const int c_beg = job.starts[tk.exp_idx];
      const int c_end = job.starts[tk.exp_idx + 1];
      const int cn = c_end - c_beg;
      if (cn <= 0) continue;

      const bool dn_i16 = any_dn_i16 && code_needs_i16(ex.dn_code);
      for (int i = 0; i < cn; ++i) {
        const int cell = c_beg + i;
        x_ptrs[i] = sh_h_i8.data() + static_cast<size_t>(cell) * static_cast<size_t>(F);
        x16_ptrs[i] = dn_i16 ? (sh_h_i16.data() + static_cast<size_t>(cell) * static_cast<size_t>(F)) : nullptr;
        x_sc[i] = sh_h_scale[static_cast<size_t>(cell)];
        x_su[i] = sh_h_sum[static_cast<size_t>(cell)];
      }
      run_gemm_rows(isa, ex.dn_code, ex.dn_streams, ex.dn_s_row, ex.dn_unit, ex.dn_c256,
                    tk.row0, tk.n_rows, F, x_ptrs, x16_ptrs, x_sc, x_su, cn, ws.y_buf.data(), tk.n_rows);
      for (int i = 0; i < cn; ++i) {
        float* yi = ws.y_buf.data() + static_cast<size_t>(i) * static_cast<size_t>(tk.n_rows);
        run_inv_rot_out(isa, yi, ex.dn_out_signs, tk.row0, tk.n_rows, static_cast<int>(ex.dn_rot_out));
        const float w = job.cell_w[c_beg + i];
        if (job.cell_out) {
          run_scale_store(isa, job.cell_out + static_cast<size_t>(c_beg + i) * static_cast<size_t>(D) + tk.row0,
                          yi, w, tk.n_rows);
        } else {
          const int rw = job.cell_row[c_beg + i];
          run_axpy(isa, ws.z_local.data() + static_cast<size_t>(rw) * static_cast<size_t>(D) + tk.row0,
                   yi, w, tk.n_rows);
        }
      }
    }
  }

  void worker_loop(int tid) {
    if (tid < static_cast<int>(pin_targets.size())) {
      (void)platform::pin_current_thread(pin_targets[static_cast<size_t>(tid)]);
    }
    uint64_t seen = 0;
    for (;;) {
      // Wall-clock 3 ms spin-then-sleep (immune to Zen+ 5-cycle pause vs Skylake 140-cycle pause!)
      // Guarantees < 1 us lock-free layer-to-layer wakeup during active inference and 0% CPU when idle.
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

      if (use_sharded) {
        run_sharded_worker(tid);
      } else {
        run_whole_expert_worker(tid);
      }

      if (active_workers.v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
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
    if (in_flight) wait_impl();
    t_start_ns = steady_now_ns();
    worker_done_ns.v.store(t_start_ns, std::memory_order_relaxed);
    job = j;
    last_ms = 0.0;
    if (job.R <= 0 || job.D_lat <= 0 || (!job.z_out && !job.cell_out)) return;
    if (!job.cell_out && job.z_out) {
      std::memset(job.z_out, 0, static_cast<size_t>(job.R) * static_cast<size_t>(job.D_lat) * sizeof(float));
    }
    if (job.n_experts <= 0 || job.n_cells <= 0) return;

    // Pre-widen z_i8 -> z_i16 once if any expert's Up code requires u16*i16 exact AVX2 path (t2/t2p5/t3/t5/t6).
    need_z_i16 = false;
    any_dn_i16 = false;
    if (isa == CpuIsa::Avx2) {
      for (int e = 0; e < job.n_experts; ++e) {
        if (code_needs_i16(job.experts[e].up_code)) need_z_i16 = true;
        if (code_needs_i16(job.experts[e].dn_code)) any_dn_i16 = true;
      }
    }
    if (need_z_i16) {
      const size_t n = static_cast<size_t>(job.R) * static_cast<size_t>(job.D_lat);
      if (z_i16_buf.size() < n) z_i16_buf.resize(n);
      run_widen_i8(isa, job.z_i8, z_i16_buf.data(), static_cast<int>(n));
    }

    // Decide 2-phase sub-expert sharding (for decode/verify with fewer experts than cores) vs whole-expert stealing.
    bool can_shard = (n_threads > 1 && job.n_experts < 2 * n_threads && job.n_cells <= 128 && job.R <= 64);
    if (can_shard) {
      for (int e = 0; e < job.n_experts; ++e) {
        if (job.starts[e + 1] - job.starts[e] > kMaxChunkT) {
          can_shard = false;
          break;
        }
      }
    }
    use_sharded = can_shard;
    use_local_z = (!job.cell_out) && (use_sharded || (job.R <= 64));

    if (use_sharded) {
      up_tasks.clear();
      dn_tasks.clear();
      sh_cell_exp.assign(static_cast<size_t>(job.n_cells), 0);
      const int want_s = std::max(1, (n_threads + job.n_experts - 1) / job.n_experts);
      for (int e = 0; e < job.n_experts; ++e) {
        const int c_beg = job.starts[e];
        const int c_end = job.starts[e + 1];
        if (c_end <= c_beg) continue;
        for (int c = c_beg; c < c_end && c < job.n_cells; ++c) sh_cell_exp[static_cast<size_t>(c)] = e;
        const HostExpertDesc& ex = job.experts[e];
        // Up shards only need alignment to up_rot_out (128) since dn_rot_in (1024) runs per-cell in Phase 2a!
        const int up_align = std::max(16, static_cast<int>(ex.up_rot_out));
        int n_us = 1;
        if (job.exp_ff % up_align == 0) {
          const int max_us = job.exp_ff / up_align;
          n_us = std::min({max_us, 8, std::max(2, want_s)});
          while (n_us > 1 && (job.exp_ff % (n_us * up_align)) != 0) --n_us;
        }
        const int up_step = job.exp_ff / n_us;
        for (int s = 0; s < n_us; ++s) {
          up_tasks.push_back({e, s * up_step, up_step});
        }

        const int dn_align = std::max(16, static_cast<int>(ex.dn_rot_out));
        int n_ds = 1;
        if (job.D_lat % dn_align == 0) {
          const int max_ds = job.D_lat / dn_align;
          n_ds = std::min({max_ds, 6, want_s});
          while (n_ds > 1 && (job.D_lat % (n_ds * dn_align)) != 0) --n_ds;
        }
        const int dn_step = job.D_lat / n_ds;
        for (int s = 0; s < n_ds; ++s) {
          dn_tasks.push_back({e, s * dn_step, dn_step});
        }
      }

      const size_t h_tot = static_cast<size_t>(job.n_cells) * static_cast<size_t>(job.exp_ff);
      if (sh_h_rot.size() < h_tot) sh_h_rot.resize(h_tot);
      if (sh_h_i8.size() < h_tot) sh_h_i8.resize(h_tot);
      if (any_dn_i16 && sh_h_i16.size() < h_tot) sh_h_i16.resize(h_tot);
      if (sh_h_scale.size() < static_cast<size_t>(job.n_cells)) sh_h_scale.resize(static_cast<size_t>(job.n_cells));
      if (sh_h_sum.size() < static_cast<size_t>(job.n_cells)) sh_h_sum.resize(static_cast<size_t>(job.n_cells));

      next_up_task.v.store(0, std::memory_order_relaxed);
      next_q_cell.v.store(0, std::memory_order_relaxed);
      next_dn_task.v.store(0, std::memory_order_relaxed);
      bar1_done.v.store(0, std::memory_order_relaxed);
      bar2_done.v.store(0, std::memory_order_relaxed);
    } else {
      next_exp.v.store(0, std::memory_order_relaxed);
    }

    active_workers.v.store(n_threads, std::memory_order_release);
    in_flight = true;
    cur_gen = job_gen.v.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (sleeping_workers.v.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> g(mtx);
      cv_start.notify_all();
    }
  }

  double wait_impl() {
    if (!in_flight) return last_ms;
    // Wall-clock 3 ms spin before sleeping so active decode/prefill joins with < 1 us jitter and zero mutex lock!
    if (done_gen.v.load(std::memory_order_acquire) != cur_gen) {
      const auto spin_t0 = std::chrono::steady_clock::now();
      for (;;) {
        bool done = false;
        for (int sp = 0; sp < 256; ++sp) {
          if (done_gen.v.load(std::memory_order_acquire) == cur_gen) {
            done = true;
            break;
          }
          cpu_pause();
        }
        if (done) break;
        if (std::chrono::steady_clock::now() - spin_t0 >= std::chrono::milliseconds(3)) break;
      }
    }
    if (done_gen.v.load(std::memory_order_acquire) != cur_gen) {
      waiting_done.v.fetch_add(1, std::memory_order_seq_cst);
      {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return done_gen.v.load(std::memory_order_seq_cst) == cur_gen; });
      }
      waiting_done.v.fetch_sub(1, std::memory_order_seq_cst);
    }
    double reduce_ms = 0.0;
    if (use_local_z && job.R > 0 && job.D_lat > 0 && job.z_out) {
      const uint64_t r0_ns = steady_now_ns();
      const int n_elems = job.R * job.D_lat;
      for (int t = 0; t < n_threads; ++t) {
        run_add(isa, job.z_out, scratch[static_cast<size_t>(t)].z_local.data(), n_elems);
      }
      const uint64_t r1_ns = steady_now_ns();
      if (r1_ns > r0_ns) reduce_ms = static_cast<double>(r1_ns - r0_ns) * 1e-6;
    }
    in_flight = false;
    const uint64_t done_ns = worker_done_ns.v.load(std::memory_order_acquire);
    const double work_ms = (done_ns > t_start_ns) ? (static_cast<double>(done_ns - t_start_ns) * 1e-6) : 0.0;
    last_ms = work_ms + reduce_ms;
    return last_ms;
  }
};

Fitq1CpuPool::Fitq1CpuPool(int n_threads, CpuIsa isa)
    : impl_(std::make_unique<Impl>(n_threads, isa)) {}

Fitq1CpuPool::~Fitq1CpuPool() = default;

int Fitq1CpuPool::num_threads() const { return impl_->n_threads; }

CpuIsa Fitq1CpuPool::isa() const { return impl_->isa; }

void Fitq1CpuPool::submit(const BatchJob& job) { impl_->submit_impl(job); }

double Fitq1CpuPool::wait() { return impl_->wait_impl(); }

void run_batch_sync(const BatchJob& job, CpuIsa isa, int n_threads) {
  Fitq1CpuPool pool(std::max(1, n_threads), isa);
  pool.submit(job);
  (void)pool.wait();
}

void packed_linear_a8_cpu(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                          const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                          int R, int M, int K, float* y_out, CpuIsa isa) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool need_i16 = (isa == CpuIsa::Avx2) && code_needs_i16(code);
  std::vector<int16_t> x16;
  if (need_i16) {
    x16.resize(static_cast<size_t>(R) * static_cast<size_t>(K));
    run_widen_i8(isa, x_i8, x16.data(), R * K);
  }
  const int8_t* xp[kMaxChunkT];
  const int16_t* x16p[kMaxChunkT];
  for (int r0 = 0; r0 < R; r0 += kMaxChunkT) {
    const int rn = std::min(kMaxChunkT, R - r0);
    for (int i = 0; i < rn; ++i) {
      xp[i] = x_i8 + static_cast<size_t>(r0 + i) * static_cast<size_t>(K);
      x16p[i] = need_i16 ? (x16.data() + static_cast<size_t>(r0 + i) * static_cast<size_t>(K)) : nullptr;
    }
    float* yo = y_out + static_cast<size_t>(r0) * static_cast<size_t>(M);
    run_gemm_rows(isa, code, streams, s_row, unit, c256, 0, M, K,
                  xp, x16p, x_scale + r0, x_sum + r0, rn, yo, M);
    if (rot_out > 1) {
      for (int i = 0; i < rn; ++i) {
        run_inv_rot_out(isa, yo + static_cast<size_t>(i) * static_cast<size_t>(M), out_signs, 0, M, rot_out);
      }
    }
  }
}

// =================================================================================================
// Dense FITQ 1.0 Horizontal 3-Way FFN CPU Worker Pool (NUMA 12P/24P Dynamic Physical-Core Pinned)
// =================================================================================================

namespace {

inline void run_rot_in_only(CpuIsa isa, float* h, const uint32_t* sign_in, int col0, int n_cols, int rot_in) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2) {
    rot_in_range_avx2(h, sign_in, col0, n_cols, rot_in);
    return;
  }
#else
  (void)isa;
#endif
  rot_in_range_scalar(h, sign_in, col0, n_cols, rot_in);
}

inline float act_glu_scalar(float g, bool is_geglu) {
  if (is_geglu) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + kCoeff * g * g * g)));
  }
  return g / (1.0f + std::exp(-g));
}

#if defined(VX_M5_X86)
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

template <int CODE>
void unpack_packed_rows_avx2(const uint32_t* streams, int tr0, int tr1, int K, uint8_t* dst_u8, int dst_row0 = 0) {
  using T = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  alignas(32) uint32_t tmp[T::W_c + 4];
  alignas(32) uint8_t pair_buf[32];
  for (int tr = tr0; tr < tr1; ++tr) {
    const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
    const int base_row = (tr << 4) - dst_row0;
    for (int tc = 0; tc < tc_n; ++tc) {
      const uint32_t* tile = row_tiles + static_cast<int64_t>(tc) * T::W;
      load_tile_circular_avx2<CODE>(tile, tmp);
      const int col0 = tc << 4;
      for (int r2 = 0; r2 < 8; ++r2) {
        const __m256i q = decode_tile_rowpair_avx2<CODE>(tile, tmp, r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(pair_buf), q);
        std::memcpy(dst_u8 + static_cast<size_t>(base_row + 2 * r2 + 0) * static_cast<size_t>(K) + col0, pair_buf, 16);
        std::memcpy(dst_u8 + static_cast<size_t>(base_row + 2 * r2 + 1) * static_cast<size_t>(K) + col0, pair_buf + 16, 16);
      }
    }
  }
}

// Zero-decode, L1D-blocked, zero-spill (<= 14 YMM) AVX2 GEMM on pre-unpacked row-major `uint8_t[M, K]`:
//   - `w_u8_rows` points directly to row `row0` (`[n_rows, K]` contiguous; supports NUMA-striped slices with 0 offset math).
//   - `safe_maddubs` (`t3p5`/`t4`): 32 MACs/inst via `vpmaddubsw` (`MR=2` for T=1; `R_TILE=16 x K_BLK=1024` for T>=2).
//   - General `u8` (`t2/t2p5/t3/t5/t6`): 100% bit-exact zero-saturation `vpmovzxbw + vpmaddwd` (`MR=2` for T=1;
//     `R_TILE=16 x K_BLK=512` for T>=2, unpacking `wa, wb -> int16[512]` ONCE per K-block across all T tokens so
//     `x16[T][512] + wa16 + wb16` stays 100% L1D-resident with 4x fewer `vpmovzxbw` and 1.0x weight reads!).
template <bool SAFE_MADDUBS>
void gemm_rows_unpacked_u8_avx2(const uint8_t* w_u8_rows, const uint16_t* s_row, float unit, int32_t c256,
                                int row0, int n_rows, int K,
                                const int8_t* const* x_ptrs, const int16_t* const* x16_ptrs,
                                const float* x_scales, const int32_t* x_sums,
                                int T, float* y_out, int ld_y) {
  const __m256i ones16 = _mm256_set1_epi16(1);

  if (T == 1) {
    const int8_t* x8 = x_ptrs[0];
    const int16_t* x16 = x16_ptrs[0];
    const float xs = x_scales[0];
    const int32_t xsum = x_sums[0];
    int r = 0;
    for (; r + 2 <= n_rows; r += 2) {
      const int row_a = row0 + r;
      const int row_b = row_a + 1;
      const uint8_t* wa = w_u8_rows + static_cast<size_t>(r) * static_cast<size_t>(K);
      const uint8_t* wb = w_u8_rows + static_cast<size_t>(r + 1) * static_cast<size_t>(K);
      __m256i acc_a = _mm256_setzero_si256();
      __m256i acc_b = _mm256_setzero_si256();
      if constexpr (SAFE_MADDUBS) {
        int k = 0;
        for (; k + 64 <= K; k += 64) {
          _mm_prefetch(reinterpret_cast<const char*>(wa + k + 256), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wb + k + 256), _MM_HINT_T0);
          const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k));
          const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k + 32));
          const __m256i pa = _mm256_add_epi16(
              _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + k)), xv0),
              _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + k + 32)), xv1));
          const __m256i pb = _mm256_add_epi16(
              _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + k)), xv0),
              _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + k + 32)), xv1));
          acc_a = _mm256_add_epi32(acc_a, _mm256_madd_epi16(pa, ones16));
          acc_b = _mm256_add_epi32(acc_b, _mm256_madd_epi16(pb, ones16));
        }
        for (; k + 32 <= K; k += 32) {
          const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k));
          acc_a = _mm256_add_epi32(acc_a, _mm256_madd_epi16(
              _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + k)), xv0), ones16));
          acc_b = _mm256_add_epi32(acc_b, _mm256_madd_epi16(
              _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + k)), xv0), ones16));
        }
      } else {
        int k = 0;
        for (; k + 32 <= K; k += 32) {
          _mm_prefetch(reinterpret_cast<const char*>(wa + k + 256), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wb + k + 256), _MM_HINT_T0);
          const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x16 + k));
          const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x16 + k + 16));
          const __m256i wa0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wa + k)));
          const __m256i wa1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wa + k + 16)));
          const __m256i wb0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + k)));
          const __m256i wb1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + k + 16)));
          acc_a = _mm256_add_epi32(acc_a, _mm256_add_epi32(_mm256_madd_epi16(wa0, xv0), _mm256_madd_epi16(wa1, xv1)));
          acc_b = _mm256_add_epi32(acc_b, _mm256_add_epi32(_mm256_madd_epi16(wb0, xv0), _mm256_madd_epi16(wb1, xv1)));
        }
        for (; k + 16 <= K; k += 16) {
          const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x16 + k));
          acc_a = _mm256_add_epi32(acc_a, _mm256_madd_epi16(
              _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wa + k))), xv0));
          acc_b = _mm256_add_epi32(acc_b, _mm256_madd_epi16(
              _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + k))), xv0));
        }
      }
      const float sra = fp16_to_fp32_scalar(s_row[row_a]) * unit;
      const float srb = fp16_to_fp32_scalar(s_row[row_b]) * unit;
      y_out[r] = fitq1_epilogue_scale(hsum_8_epi32_avx2(acc_a), xsum, c256, xs, sra);
      y_out[r + 1] = fitq1_epilogue_scale(hsum_8_epi32_avx2(acc_b), xsum, c256, xs, srb);
    }
    return;
  }

  // Multi-token path (T in [2..kMaxChunkT]): L1D-resident R_TILE=16 x K_BLK blocking (100% bit-exact int32 sum!).
  constexpr int kRTile = 16;
  constexpr int kBlkK = SAFE_MADDUBS ? 1024 : 512;
  int32_t acc_tile[kRTile][kMaxChunkT];

  for (int r_base = 0; r_base < n_rows; r_base += kRTile) {
    const int r_cnt = std::min(kRTile, n_rows - r_base);
    for (int r = 0; r < r_cnt; ++r) {
      std::memset(acc_tile[r], 0, static_cast<size_t>(T) * sizeof(int32_t));
    }

    for (int kb = 0; kb < K; kb += kBlkK) {
      const int klen = std::min(kBlkK, K - kb);
      for (int r = 0; r + 2 <= r_cnt; r += 2) {
        const uint8_t* wa = w_u8_rows + static_cast<size_t>(r_base + r) * static_cast<size_t>(K) + kb;
        const uint8_t* wb = w_u8_rows + static_cast<size_t>(r_base + r + 1) * static_cast<size_t>(K) + kb;
        int32_t* acc_a_row = acc_tile[r];
        int32_t* acc_b_row = acc_tile[r + 1];

        if constexpr (SAFE_MADDUBS) {
          int t0 = 0;
          for (; t0 + 4 <= T; t0 += 4) {
            __m256i a0 = _mm256_setzero_si256(), b0 = _mm256_setzero_si256();
            __m256i a1 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), b2 = _mm256_setzero_si256();
            __m256i a3 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();
            const int8_t* xp0 = x_ptrs[t0 + 0] + kb;
            const int8_t* xp1 = x_ptrs[t0 + 1] + kb;
            const int8_t* xp2 = x_ptrs[t0 + 2] + kb;
            const int8_t* xp3 = x_ptrs[t0 + 3] + kb;
            int k = 0;
            for (; k + 64 <= klen; k += 64) {
              const __m256i wa0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + k));
              const __m256i wa1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + k + 32));
              const __m256i wb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + k));
              const __m256i wb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + k + 32));
              auto mac2 = [&](const int8_t* xp, __m256i& aa, __m256i& ab) {
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + k));
                __m256i pa = _mm256_maddubs_epi16(wa0, x0);
                __m256i pb = _mm256_maddubs_epi16(wb0, x0);
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + k + 32));
                pa = _mm256_add_epi16(pa, _mm256_maddubs_epi16(wa1, x1));
                aa = _mm256_add_epi32(aa, _mm256_madd_epi16(pa, ones16));
                pb = _mm256_add_epi16(pb, _mm256_maddubs_epi16(wb1, x1));
                ab = _mm256_add_epi32(ab, _mm256_madd_epi16(pb, ones16));
              };
              mac2(xp0, a0, b0);
              mac2(xp1, a1, b1);
              mac2(xp2, a2, b2);
              mac2(xp3, a3, b3);
            }
            for (; k + 32 <= klen; k += 32) {
              const __m256i wa0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + k));
              const __m256i wb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + k));
              auto mac1 = [&](const int8_t* xp, __m256i& aa, __m256i& ab) {
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + k));
                aa = _mm256_add_epi32(aa, _mm256_madd_epi16(_mm256_maddubs_epi16(wa0, x0), ones16));
                ab = _mm256_add_epi32(ab, _mm256_madd_epi16(_mm256_maddubs_epi16(wb0, x0), ones16));
              };
              mac1(xp0, a0, b0);
              mac1(xp1, a1, b1);
              mac1(xp2, a2, b2);
              mac1(xp3, a3, b3);
            }
            acc_a_row[t0 + 0] += hsum_8_epi32_avx2(a0);
            acc_b_row[t0 + 0] += hsum_8_epi32_avx2(b0);
            acc_a_row[t0 + 1] += hsum_8_epi32_avx2(a1);
            acc_b_row[t0 + 1] += hsum_8_epi32_avx2(b1);
            acc_a_row[t0 + 2] += hsum_8_epi32_avx2(a2);
            acc_b_row[t0 + 2] += hsum_8_epi32_avx2(b2);
            acc_a_row[t0 + 3] += hsum_8_epi32_avx2(a3);
            acc_b_row[t0 + 3] += hsum_8_epi32_avx2(b3);
          }
          for (; t0 < T; ++t0) {
            __m256i a0 = _mm256_setzero_si256(), b0 = _mm256_setzero_si256();
            const int8_t* xp = x_ptrs[t0] + kb;
            int k = 0;
            for (; k + 64 <= klen; k += 64) {
              const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + k));
              const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + k + 32));
              const __m256i pa = _mm256_add_epi16(
                  _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + k)), x0),
                  _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + k + 32)), x1));
              const __m256i pb = _mm256_add_epi16(
                  _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + k)), x0),
                  _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + k + 32)), x1));
              a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(pa, ones16));
              b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(pb, ones16));
            }
            for (; k + 32 <= klen; k += 32) {
              const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + k));
              a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + k)), x0), ones16));
              b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + k)), x0), ones16));
            }
            acc_a_row[t0] += hsum_8_epi32_avx2(a0);
            acc_b_row[t0] += hsum_8_epi32_avx2(b0);
          }
        } else {
          // Unpack wa[0..klen) and wb[0..klen) to int16 ONCE per K_BLK -> reused across ALL T tokens from L1D!
          alignas(32) int16_t wa16[kBlkK];
          alignas(32) int16_t wb16[kBlkK];
          for (int k = 0; k + 32 <= klen; k += 32) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(wa16 + k),
                               _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wa + k))));
            _mm256_store_si256(reinterpret_cast<__m256i*>(wa16 + k + 16),
                               _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wa + k + 16))));
            _mm256_store_si256(reinterpret_cast<__m256i*>(wb16 + k),
                               _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + k))));
            _mm256_store_si256(reinterpret_cast<__m256i*>(wb16 + k + 16),
                               _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + k + 16))));
          }
          int t0 = 0;
          for (; t0 + 4 <= T; t0 += 4) {
            __m256i a0 = _mm256_setzero_si256(), b0 = _mm256_setzero_si256();
            __m256i a1 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), b2 = _mm256_setzero_si256();
            __m256i a3 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();
            const int16_t* xp0 = x16_ptrs[t0 + 0] + kb;
            const int16_t* xp1 = x16_ptrs[t0 + 1] + kb;
            const int16_t* xp2 = x16_ptrs[t0 + 2] + kb;
            const int16_t* xp3 = x16_ptrs[t0 + 3] + kb;
            for (int k = 0; k + 32 <= klen; k += 32) {
              const __m256i wa0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wa16 + k));
              const __m256i wb0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wb16 + k));
              const __m256i x00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp0 + k));
              a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(wa0, x00));
              b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(wb0, x00));
              const __m256i x10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp1 + k));
              a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(wa0, x10));
              b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(wb0, x10));
              const __m256i x20 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp2 + k));
              a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(wa0, x20));
              b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(wb0, x20));
              const __m256i x30 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp3 + k));
              a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(wa0, x30));
              b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(wb0, x30));

              const __m256i wa1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wa16 + k + 16));
              const __m256i wb1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wb16 + k + 16));
              const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp0 + k + 16));
              a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(wa1, x01));
              b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(wb1, x01));
              const __m256i x11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp1 + k + 16));
              a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(wa1, x11));
              b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(wb1, x11));
              const __m256i x21 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp2 + k + 16));
              a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(wa1, x21));
              b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(wb1, x21));
              const __m256i x31 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp3 + k + 16));
              a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(wa1, x31));
              b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(wb1, x31));
            }
            acc_a_row[t0 + 0] += hsum_8_epi32_avx2(a0);
            acc_b_row[t0 + 0] += hsum_8_epi32_avx2(b0);
            acc_a_row[t0 + 1] += hsum_8_epi32_avx2(a1);
            acc_b_row[t0 + 1] += hsum_8_epi32_avx2(b1);
            acc_a_row[t0 + 2] += hsum_8_epi32_avx2(a2);
            acc_b_row[t0 + 2] += hsum_8_epi32_avx2(b2);
            acc_a_row[t0 + 3] += hsum_8_epi32_avx2(a3);
            acc_b_row[t0 + 3] += hsum_8_epi32_avx2(b3);
          }
          for (; t0 < T; ++t0) {
            __m256i a0 = _mm256_setzero_si256(), b0 = _mm256_setzero_si256();
            const int16_t* xp = x16_ptrs[t0] + kb;
            for (int k = 0; k + 16 <= klen; k += 16) {
              const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + k));
              a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(
                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wa16 + k)), xv));
              b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(
                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wb16 + k)), xv));
            }
            acc_a_row[t0] += hsum_8_epi32_avx2(a0);
            acc_b_row[t0] += hsum_8_epi32_avx2(b0);
          }
        }
      }
    }

    for (int r = 0; r < r_cnt; ++r) {
      const float sr = fp16_to_fp32_scalar(s_row[row0 + r_base + r]) * unit;
      const int32_t* arow = acc_tile[r];
      for (int ti = 0; ti < T; ++ti) {
        y_out[static_cast<size_t>(ti) * static_cast<size_t>(ld_y) + (r_base + r)] =
            fitq1_epilogue_scale(arow[ti], x_sums[ti], c256, x_scales[ti], sr);
      }
    }
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif  // VX_M5_X86

inline void run_gemm_rows_opt_u8(CpuIsa isa, uint8_t code, const uint32_t* streams,
                                 const uint8_t* w_u8_rows,
                                 const uint16_t* s_row, float unit, int32_t c256,
                                 int row0, int n_rows, int K,
                                 const int8_t* const* x_ptrs, const int16_t* const* x16_ptrs,
                                 const float* x_scales, const int32_t* x_sums,
                                 int T, float* y_out, int ld_y) {
#if defined(VX_M5_X86)
  if (isa == CpuIsa::Avx2 && w_u8_rows != nullptr && (n_rows & 1) == 0 && (K & 31) == 0) {
    if (!code_needs_i16(code)) {
      gemm_rows_unpacked_u8_avx2<true>(w_u8_rows, s_row, unit, c256, row0, n_rows, K,
                                       x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y);
    } else {
      gemm_rows_unpacked_u8_avx2<false>(w_u8_rows, s_row, unit, c256, row0, n_rows, K,
                                        x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y);
    }
    return;
  }
#else
  (void)w_u8_rows;
#endif
  run_gemm_rows(isa, code, streams, s_row, unit, c256, row0, n_rows, K,
                x_ptrs, x16_ptrs, x_scales, x_sums, T, y_out, ld_y);
}

}  // namespace

struct Fitq1DenseFfnCpuPool::Impl {
  int n_threads = 1;
  int n_dram_threads = 1;
  CpuIsa isa = CpuIsa::Scalar;

  std::vector<std::thread> workers;
  std::vector<platform::LogicalCpu> pin_targets;

  std::mutex mtx;
  std::condition_variable cv_dram;
  std::condition_variable cv_extra;
  std::condition_variable cv_done;
  PaddedAtomicU64 dram_gen;
  PaddedAtomicU64 extra_gen;
  PaddedAtomicU64 done_gen;
  PaddedAtomicInt active_workers;
  PaddedAtomicInt sleeping_dram;
  PaddedAtomicInt sleeping_extra;
  PaddedAtomicInt waiting_done;
  PaddedAtomicU64 worker_done_ns;
  std::atomic<bool> stop_flag{false};
  bool in_flight = false;
  uint64_t cur_gen = 0;
  uint64_t t_start_ns = 0;
  double last_ms = 0.0;

  static constexpr int kMaxNumaStripes = 8;

  // Per-job read-only state
  DenseFfnJob job{};
  int eff_threads = 1;
  bool need_x_i16 = false;
  bool need_h_i16 = false;
  bool use_fused_p1 = false;
  bool use_stripes = false;
  int active_stripes = 0;
  int p1_chunk = 16;
  int n_g_tasks = 0;
  int n_p1_tasks = 0;
  int glu_chunk = 128;
  int n_glu_blocks = 0;
  int n_glu_tasks = 0;
  int p2_chunk = 128;
  int n_p2_tasks = 0;
  int stripe_p1_g_tasks[kMaxNumaStripes] = {};
  int stripe_p1_total_tasks[kMaxNumaStripes] = {};
  int stripe_p2_tasks[kMaxNumaStripes] = {};
  std::vector<int> worker_home_stripe;

  std::vector<int16_t> x_i16_buf;
  std::vector<float> gate_full_buf;  // [R, n_cpu]
  std::vector<float> up_full_buf;    // [R, n_cpu]
  std::vector<float> h_rot_buf;      // [R, n_cpu]
  std::vector<int8_t> h_i8_buf;      // [R, n_cpu]
  std::vector<int16_t> h_i16_buf;    // [R, n_cpu]
  std::vector<float> h_scale_buf;    // [R]
  std::vector<int32_t> h_sum_buf;    // [R]

  PaddedAtomicInt next_p1;
  PaddedAtomicInt next_glu;
  PaddedAtomicInt next_q;
  PaddedAtomicInt next_p2;
  PaddedAtomicInt next_p1_s[kMaxNumaStripes];
  PaddedAtomicInt next_p2_s[kMaxNumaStripes];
  PaddedAtomicInt bar1;
  PaddedAtomicInt bar1b;
  PaddedAtomicInt bar2;

  static uint64_t steady_now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  Impl(int requested_threads, const std::vector<int>& active_numa_nodes, CpuIsa is) : isa(is) {
    const auto ci = platform::cpu_info();
    std::vector<int> seen_core;
    std::vector<platform::LogicalCpu> dram_cores;
    std::vector<platform::LogicalCpu> other_cores;

    auto is_dram_node = [&](int node) {
      if (active_numa_nodes.empty()) return true;
      return std::find(active_numa_nodes.begin(), active_numa_nodes.end(), node) != active_numa_nodes.end();
    };
    auto collect = [&](bool only_p) {
      for (const auto& c : ci.cpus) {
        if (only_p && c.kind != platform::CoreKind::Performance) continue;
        const int core_key = (c.core >= 0) ? (c.package * 65536 + c.core) : c.id;
        if (std::find(seen_core.begin(), seen_core.end(), core_key) != seen_core.end()) continue;
        seen_core.push_back(core_key);
        if (is_dram_node(c.numa_node)) dram_cores.push_back(c);
        else other_cores.push_back(c);
      }
    };
    if (ci.hybrid) collect(true);
    collect(false);

    // Leave 1 physical core free on DRAM dies (for main thread + CUDA WDDM driver!) and 1 on compute dies when >=16 cores
    // so Windows scheduler NEVER preempts a spin-barrier worker for a 15.6 ms quantum convoy!
    const int all_phys = static_cast<int>(dram_cores.size() + other_cores.size());
    if (requested_threads <= 0 && all_phys >= 6) {
      if (dram_cores.size() >= 6) dram_cores.pop_back();
      if (all_phys >= 16 && other_cores.size() >= 4) other_cores.pop_back();
    }

    // Order DRAM-owning physical cores FIRST (`0 .. n_dram_threads-1`) so M<=2 stays 100% DRAM-local,
    // and compute-only dies next (`n_dram_threads .. n_threads-1`) for Wide SpecTree M>=3!
    pin_targets.insert(pin_targets.end(), dram_cores.begin(), dram_cores.end());
    pin_targets.insert(pin_targets.end(), other_cores.begin(), other_cores.end());

    const int max_phys = std::max(1, static_cast<int>(pin_targets.size()));
    if (requested_threads > 0) {
      n_threads = std::min(requested_threads, max_phys);
      n_dram_threads = std::min(n_threads, std::max(1, static_cast<int>(dram_cores.size())));
    } else {
      n_threads = std::min(max_phys, 32);
      n_dram_threads = std::min(n_threads, std::max(1, static_cast<int>(dram_cores.size())));
    }

    worker_home_stripe.assign(static_cast<size_t>(n_threads), 0);
    workers.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
      workers.emplace_back([this, t] { worker_loop(t); });
    }
  }

  ~Impl() {
    if (in_flight) wait_impl();
    stop_flag.store(true, std::memory_order_seq_cst);
    {
      std::lock_guard<std::mutex> g(mtx);
      dram_gen.v.fetch_add(1, std::memory_order_seq_cst);
      extra_gen.v.fetch_add(1, std::memory_order_seq_cst);
    }
    cv_dram.notify_all();
    cv_extra.notify_all();
    for (auto& th : workers) {
      if (th.joinable()) th.join();
    }
  }

  void run_dense_worker(int tid) {
    const int R = job.R;
    const int K = job.n_embd;
    const int F = job.n_cpu;
    const int ld_y = (job.ld_y > 0) ? job.ld_y : K;

    const int8_t* xp[kMaxChunkT];
    const int16_t* x16p[kMaxChunkT];
    const int8_t* hp[kMaxChunkT];
    const int16_t* h16p[kMaxChunkT];

    auto wait_bar = [&](PaddedAtomicInt& b) {
      b.v.fetch_add(1, std::memory_order_acq_rel);
      int sp = 0;
      while (b.v.load(std::memory_order_acquire) < eff_threads) {
        if (++sp > 500000) {
          std::this_thread::yield();
          sp = 0;
        } else {
          cpu_pause();
        }
      }
    };

    // Phase 1A: Fine-grained 16/32-row dynamic Gate & Up GEMMs across ALL `eff_threads`.
    // When NUMA-local stripes are active, each worker drains its home DRAM stripe FIRST (100% local DDR4!)
    // before work-stealing any straggler tasks from remote stripes.
    if (use_stripes) {
      const int home = worker_home_stripe[static_cast<size_t>(tid)];
      for (int off = 0; off < active_stripes; ++off) {
        const int s = (home + off) % active_stripes;
        const DenseFfnNumaStripe& ns = job.u8_stripes[s];
        const int g_tasks = stripe_p1_g_tasks[s];
        const int tot_tasks = stripe_p1_total_tasks[s];
        for (;;) {
          const int tk = next_p1_s[s].v.fetch_add(1, std::memory_order_relaxed);
          if (tk >= tot_tasks) break;
          const bool is_up = (tk >= g_tasks);
          const int local_r = (is_up ? (tk - g_tasks) : tk) * p1_chunk;
          const int c0 = ns.p1_r0 + local_r;
          const int clen = std::min(p1_chunk, ns.p1_r1 - c0);
          if (clen <= 0) continue;

          const uint8_t code = is_up ? job.up_code : job.gate_code;
          const uint32_t* st = is_up ? job.up_streams : job.gate_streams;
          const uint8_t* base_u8 = is_up ? ns.up_u8 : ns.gate_u8;
          const uint8_t* wu8_rows = base_u8 ? (base_u8 + static_cast<size_t>(local_r) * static_cast<size_t>(K)) : nullptr;
          const uint16_t* sr = is_up ? job.up_s_row : job.gate_s_row;
          const float unit = is_up ? job.up_unit : job.gate_unit;
          const int32_t c256 = is_up ? job.up_c256 : job.gate_c256;
          float* dst_full = is_up ? up_full_buf.data() : gate_full_buf.data();

          for (int r0 = 0; r0 < R; r0 += kMaxChunkT) {
            const int rn = std::min(kMaxChunkT, R - r0);
            for (int i = 0; i < rn; ++i) {
              xp[i] = job.x_i8 + static_cast<size_t>(r0 + i) * static_cast<size_t>(K);
              x16p[i] = need_x_i16 ? (x_i16_buf.data() + static_cast<size_t>(r0 + i) * static_cast<size_t>(K)) : nullptr;
            }
            run_gemm_rows_opt_u8(isa, code, st, wu8_rows, sr, unit, c256, c0, clen, K,
                                 xp, x16p, job.x_scale + r0, job.x_sum + r0, rn,
                                 dst_full + static_cast<size_t>(r0) * static_cast<size_t>(F) + c0, F);
          }
        }
      }
    } else {
      for (;;) {
        const int tk = next_p1.v.fetch_add(1, std::memory_order_relaxed);
        if (tk >= n_p1_tasks) break;
        const bool is_up = (tk >= n_g_tasks);
        const int c0 = (is_up ? (tk - n_g_tasks) : tk) * p1_chunk;
        const int clen = std::min(p1_chunk, F - c0);
        if (clen <= 0) continue;

        const uint8_t code = is_up ? job.up_code : job.gate_code;
        const uint32_t* st = is_up ? job.up_streams : job.gate_streams;
        const uint8_t* base_u8 = is_up ? job.up_u8 : job.gate_u8;
        const uint8_t* wu8_rows = base_u8 ? (base_u8 + static_cast<size_t>(c0) * static_cast<size_t>(K)) : nullptr;
        const uint16_t* sr = is_up ? job.up_s_row : job.gate_s_row;
        const float unit = is_up ? job.up_unit : job.gate_unit;
        const int32_t c256 = is_up ? job.up_c256 : job.gate_c256;
        float* dst_full = is_up ? up_full_buf.data() : gate_full_buf.data();

        for (int r0 = 0; r0 < R; r0 += kMaxChunkT) {
          const int rn = std::min(kMaxChunkT, R - r0);
          for (int i = 0; i < rn; ++i) {
            xp[i] = job.x_i8 + static_cast<size_t>(r0 + i) * static_cast<size_t>(K);
            x16p[i] = need_x_i16 ? (x_i16_buf.data() + static_cast<size_t>(r0 + i) * static_cast<size_t>(K)) : nullptr;
          }
          run_gemm_rows_opt_u8(isa, code, st, wu8_rows, sr, unit, c256, c0, clen, K,
                               xp, x16p, job.x_scale + r0, job.x_sum + r0, rn,
                               dst_full + static_cast<size_t>(r0) * static_cast<size_t>(F) + c0, F);
        }
      }
    }

    wait_bar(bar1);

    if (use_fused_p1) {
      // L1-hot single-pass Phase 1B (inv_rot_out + GLU + dn_rot_in + A8 quantize per row `r`): eliminates `bar1b`!
      for (;;) {
        const int r = next_glu.v.fetch_add(1, std::memory_order_relaxed);
        if (r >= R) break;
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(F);
        float* g_row = gate_full_buf.data() + row_off;
        float* u_row = up_full_buf.data() + row_off;
        float* h_row = h_rot_buf.data() + row_off;
        if (job.gate_rot_out > 1) run_inv_rot_out(isa, g_row, job.gate_out_signs, 0, F, job.gate_rot_out);
        if (job.up_rot_out > 1) run_inv_rot_out(isa, u_row, job.up_out_signs, 0, F, job.up_rot_out);
        for (int j = 0; j < F; ++j) {
          h_row[j] = act_glu_scalar(g_row[j], job.is_geglu) * u_row[j];
        }
        if (job.dn_rot_in > 1) {
          run_rot_in_only(isa, h_row, job.dn_sign_in, 0, F, job.dn_rot_in);
        }
        run_quantize_a8(isa, h_row, F,
                        h_i8_buf.data() + row_off,
                        need_h_i16 ? (h_i16_buf.data() + row_off) : nullptr,
                        h_scale_buf[static_cast<size_t>(r)],
                        h_sum_buf[static_cast<size_t>(r)]);
      }
    } else {
      // Phase 1B-i: Parallel `inv_rot_out` (`rot_out=128`) + GLU activation into `h_rot_buf [R, F]`
      for (;;) {
        const int tk = next_glu.v.fetch_add(1, std::memory_order_relaxed);
        if (tk >= n_glu_tasks) break;
        const int r = tk / n_glu_blocks;
        const int b = tk - r * n_glu_blocks;
        const int c0 = b * glu_chunk;
        const int clen = std::min(glu_chunk, F - c0);
        if (clen <= 0) continue;
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(F) + static_cast<size_t>(c0);
        float* g_ptr = gate_full_buf.data() + row_off;
        float* u_ptr = up_full_buf.data() + row_off;
        float* h_ptr = h_rot_buf.data() + row_off;
        if (job.gate_rot_out > 1) run_inv_rot_out(isa, g_ptr, job.gate_out_signs, c0, clen, job.gate_rot_out);
        if (job.up_rot_out > 1) run_inv_rot_out(isa, u_ptr, job.up_out_signs, c0, clen, job.up_rot_out);
        for (int j = 0; j < clen; ++j) {
          h_ptr[j] = act_glu_scalar(g_ptr[j], job.is_geglu) * u_ptr[j];
        }
      }

      wait_bar(bar1b);

      // Phase 1B-ii: Down `rot_in` (`512`) + A8 quantize across `R` rows
      for (;;) {
        const int r = next_q.v.fetch_add(1, std::memory_order_relaxed);
        if (r >= R) break;
        float* h_row = h_rot_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(F);
        if (job.dn_rot_in > 1) {
          run_rot_in_only(isa, h_row, job.dn_sign_in, 0, F, job.dn_rot_in);
        }
        run_quantize_a8(isa, h_row, F,
                        h_i8_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(F),
                        need_h_i16 ? (h_i16_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(F)) : nullptr,
                        h_scale_buf[static_cast<size_t>(r)],
                        h_sum_buf[static_cast<size_t>(r)]);
      }
    }

    wait_bar(bar2);

    // Phase 2: Dynamic work-stealing Down projection directly into zero-copy mapped host `job.y_out`
    // (NUMA-local stripe first, then cross-stripe stealing so fast DRAM cores never stall on compute-only dies!).
    if (use_stripes) {
      const int home = worker_home_stripe[static_cast<size_t>(tid)];
      for (int off = 0; off < active_stripes; ++off) {
        const int s = (home + off) % active_stripes;
        const DenseFfnNumaStripe& ns = job.u8_stripes[s];
        const int tot_p2 = stripe_p2_tasks[s];
        for (;;) {
          const int tk = next_p2_s[s].v.fetch_add(1, std::memory_order_relaxed);
          if (tk >= tot_p2) break;
          const int local_o = tk * p2_chunk;
          const int o0 = ns.p2_r0 + local_o;
          const int olen = std::min(p2_chunk, ns.p2_r1 - o0);
          if (olen <= 0) continue;

          const uint8_t* dn_u8_rows = ns.dn_u8 ? (ns.dn_u8 + static_cast<size_t>(local_o) * static_cast<size_t>(F)) : nullptr;
          for (int r0 = 0; r0 < R; r0 += kMaxChunkT) {
            const int rn = std::min(kMaxChunkT, R - r0);
            for (int i = 0; i < rn; ++i) {
              hp[i] = h_i8_buf.data() + static_cast<size_t>(r0 + i) * static_cast<size_t>(F);
              h16p[i] = need_h_i16 ? (h_i16_buf.data() + static_cast<size_t>(r0 + i) * static_cast<size_t>(F)) : nullptr;
            }
            float* y_tile = job.y_out + static_cast<size_t>(r0) * static_cast<size_t>(ld_y) + o0;
            run_gemm_rows_opt_u8(isa, job.dn_code, job.dn_streams, dn_u8_rows, job.dn_s_row, job.dn_unit, job.dn_c256,
                                 o0, olen, F, hp, h16p, h_scale_buf.data() + r0, h_sum_buf.data() + r0, rn, y_tile, ld_y);
            if (job.dn_rot_out > 1) {
              for (int i = 0; i < rn; ++i) {
                run_inv_rot_out(isa, y_tile + static_cast<size_t>(i) * static_cast<size_t>(ld_y),
                                job.dn_out_signs, o0, olen, job.dn_rot_out);
              }
            }
          }
        }
      }
    } else {
      for (;;) {
        const int tk = next_p2.v.fetch_add(1, std::memory_order_relaxed);
        if (tk >= n_p2_tasks) break;
        const int o0 = tk * p2_chunk;
        const int olen = std::min(p2_chunk, K - o0);
        if (olen <= 0) continue;

        const uint8_t* dn_u8_rows = job.dn_u8 ? (job.dn_u8 + static_cast<size_t>(o0) * static_cast<size_t>(F)) : nullptr;
        for (int r0 = 0; r0 < R; r0 += kMaxChunkT) {
          const int rn = std::min(kMaxChunkT, R - r0);
          for (int i = 0; i < rn; ++i) {
            hp[i] = h_i8_buf.data() + static_cast<size_t>(r0 + i) * static_cast<size_t>(F);
            h16p[i] = need_h_i16 ? (h_i16_buf.data() + static_cast<size_t>(r0 + i) * static_cast<size_t>(F)) : nullptr;
          }
          float* y_tile = job.y_out + static_cast<size_t>(r0) * static_cast<size_t>(ld_y) + o0;
          run_gemm_rows_opt_u8(isa, job.dn_code, job.dn_streams, dn_u8_rows, job.dn_s_row, job.dn_unit, job.dn_c256,
                               o0, olen, F, hp, h16p, h_scale_buf.data() + r0, h_sum_buf.data() + r0, rn, y_tile, ld_y);
          if (job.dn_rot_out > 1) {
            for (int i = 0; i < rn; ++i) {
              run_inv_rot_out(isa, y_tile + static_cast<size_t>(i) * static_cast<size_t>(ld_y),
                              job.dn_out_signs, o0, olen, job.dn_rot_out);
            }
          }
        }
      }
    }
  }

  void worker_loop(int tid) {
    if (tid < static_cast<int>(pin_targets.size())) {
      (void)platform::pin_current_thread(pin_targets[static_cast<size_t>(tid)]);
    }
    const bool is_dram = (tid < n_dram_threads);
    auto& my_gen = is_dram ? dram_gen.v : extra_gen.v;
    auto& my_sleep = is_dram ? sleeping_dram.v : sleeping_extra.v;
    auto& my_cv = is_dram ? cv_dram : cv_extra;

    uint64_t seen = 0;
    for (;;) {
      uint64_t cur = my_gen.load(std::memory_order_acquire);
      if (cur == seen) {
        // Stay hot for up to 6 ms across inter-layer GPU/DMA windows (~2-4 ms/layer) with zero OS wakeups!
        const auto spin_t0 = std::chrono::steady_clock::now();
        for (;;) {
          for (int sp = 0; sp < 4096; ++sp) {
            cur = my_gen.load(std::memory_order_acquire);
            if (cur != seen) break;
            cpu_pause();
          }
          if (cur != seen) break;
          if (std::chrono::steady_clock::now() - spin_t0 >= std::chrono::milliseconds(6)) break;
        }
      }
      if (cur == seen) {
        my_sleep.fetch_add(1, std::memory_order_seq_cst);
        {
          std::unique_lock<std::mutex> lk(mtx);
          my_cv.wait(lk, [&] { return stop_flag.load(std::memory_order_seq_cst) ||
                                      my_gen.load(std::memory_order_seq_cst) != seen; });
        }
        my_sleep.fetch_sub(1, std::memory_order_seq_cst);
        cur = my_gen.load(std::memory_order_acquire);
      }
      if (stop_flag.load(std::memory_order_acquire)) break;
      if (cur == seen) continue;
      seen = cur;

      run_dense_worker(tid);

      if (active_workers.v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        worker_done_ns.v.store(steady_now_ns(), std::memory_order_release);
        done_gen.v.store(cur_gen, std::memory_order_seq_cst);
        if (waiting_done.v.load(std::memory_order_seq_cst) > 0) {
          std::lock_guard<std::mutex> g(mtx);
          cv_done.notify_one();
        }
      }
    }
  }

  void submit_impl(const DenseFfnJob& j) {
    if (in_flight) wait_impl();
    t_start_ns = steady_now_ns();
    worker_done_ns.v.store(t_start_ns, std::memory_order_relaxed);
    job = j;
    last_ms = 0.0;
    if (job.R <= 0 || job.n_embd <= 0 || job.n_cpu <= 0 || !job.y_out) return;

    eff_threads = (job.R <= 2) ? n_dram_threads : n_threads;
    need_x_i16 = (isa == CpuIsa::Avx2) && (code_needs_i16(job.gate_code) || code_needs_i16(job.up_code));
    need_h_i16 = (isa == CpuIsa::Avx2) && code_needs_i16(job.dn_code);
    if (need_x_i16) {
      const size_t n = static_cast<size_t>(job.R) * static_cast<size_t>(job.n_embd);
      if (x_i16_buf.size() < n) x_i16_buf.resize(n);
      run_widen_i8(isa, job.x_i8, x_i16_buf.data(), static_cast<int>(n));
    }

    const size_t h_tot = static_cast<size_t>(job.R) * static_cast<size_t>(job.n_cpu);
    if (gate_full_buf.size() < h_tot) gate_full_buf.resize(h_tot);
    if (up_full_buf.size() < h_tot) up_full_buf.resize(h_tot);
    if (h_rot_buf.size() < h_tot) h_rot_buf.resize(h_tot);
    if (h_i8_buf.size() < h_tot) h_i8_buf.resize(h_tot);
    if (need_h_i16 && h_i16_buf.size() < h_tot) h_i16_buf.resize(h_tot);
    if (h_scale_buf.size() < static_cast<size_t>(job.R)) h_scale_buf.resize(static_cast<size_t>(job.R));
    if (h_sum_buf.size() < static_cast<size_t>(job.R)) h_sum_buf.resize(static_cast<size_t>(job.R));

    p1_chunk = (job.n_cpu >= 2048) ? 32 : 16;
    n_g_tasks = (job.n_cpu + p1_chunk - 1) / p1_chunk;
    n_p1_tasks = 2 * n_g_tasks;

    glu_chunk = std::max({128, static_cast<int>(job.gate_rot_out), static_cast<int>(job.up_rot_out)});
    n_glu_blocks = (job.n_cpu + glu_chunk - 1) / glu_chunk;
    n_glu_tasks = job.R * n_glu_blocks;
    use_fused_p1 = (job.R >= 16);  // Fused row-parallel Phase 1B (inv_rot + GLU + dn_rot_in + quantize_a8), saves bar1b!

    p2_chunk = std::max(128, static_cast<int>(job.dn_rot_out));
    n_p2_tasks = (job.n_embd + p2_chunk - 1) / p2_chunk;

    use_stripes = (job.u8_stripes != nullptr && job.num_u8_stripes > 0 &&
                   job.num_u8_stripes <= kMaxNumaStripes && isa == CpuIsa::Avx2);
    active_stripes = use_stripes ? job.num_u8_stripes : 0;
    if (use_stripes) {
      for (int s = 0; s < active_stripes; ++s) {
        const DenseFfnNumaStripe& ns = job.u8_stripes[s];
        const int p1_len = std::max(0, ns.p1_r1 - ns.p1_r0);
        const int p2_len = std::max(0, ns.p2_r1 - ns.p2_r0);
        stripe_p1_g_tasks[s] = (p1_len + p1_chunk - 1) / p1_chunk;
        stripe_p1_total_tasks[s] = 2 * stripe_p1_g_tasks[s];
        stripe_p2_tasks[s] = (p2_len + p2_chunk - 1) / p2_chunk;
        next_p1_s[s].v.store(0, std::memory_order_relaxed);
        next_p2_s[s].v.store(0, std::memory_order_relaxed);
      }
      int rr_remote = 0;
      for (int t = 0; t < eff_threads; ++t) {
        int found = -1;
        if (t < static_cast<int>(pin_targets.size())) {
          const int node = pin_targets[static_cast<size_t>(t)].numa_node;
          for (int s = 0; s < active_stripes; ++s) {
            if (job.u8_stripes[s].numa_node == node) {
              found = s;
              break;
            }
          }
        }
        worker_home_stripe[static_cast<size_t>(t)] = (found >= 0) ? found : ((rr_remote++) % active_stripes);
      }
    }

    next_p1.v.store(0, std::memory_order_relaxed);
    next_glu.v.store(0, std::memory_order_relaxed);
    next_q.v.store(0, std::memory_order_relaxed);
    next_p2.v.store(0, std::memory_order_relaxed);
    bar1.v.store(0, std::memory_order_relaxed);
    bar1b.v.store(0, std::memory_order_relaxed);
    bar2.v.store(0, std::memory_order_relaxed);

    active_workers.v.store(eff_threads, std::memory_order_release);
    in_flight = true;
    ++cur_gen;
    dram_gen.v.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_dram.v.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> g(mtx);
      cv_dram.notify_all();
    }
    if (eff_threads > n_dram_threads) {
      extra_gen.v.fetch_add(1, std::memory_order_seq_cst);
      if (sleeping_extra.v.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> g(mtx);
        cv_extra.notify_all();
      }
    }
  }

  double wait_impl() {
    if (!in_flight) return last_ms;
    if (done_gen.v.load(std::memory_order_acquire) != cur_gen) {
      const auto spin_t0 = std::chrono::steady_clock::now();
      for (;;) {
        bool done = false;
        for (int sp = 0; sp < 256; ++sp) {
          if (done_gen.v.load(std::memory_order_acquire) == cur_gen) {
            done = true;
            break;
          }
          cpu_pause();
        }
        if (done) break;
        if (std::chrono::steady_clock::now() - spin_t0 >= std::chrono::milliseconds(5)) break;
      }
    }
    if (done_gen.v.load(std::memory_order_acquire) != cur_gen) {
      waiting_done.v.fetch_add(1, std::memory_order_seq_cst);
      {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return done_gen.v.load(std::memory_order_seq_cst) == cur_gen; });
      }
      waiting_done.v.fetch_sub(1, std::memory_order_seq_cst);
    }
    in_flight = false;
    const uint64_t done_ns = worker_done_ns.v.load(std::memory_order_acquire);
    last_ms = (done_ns > t_start_ns) ? (static_cast<double>(done_ns - t_start_ns) * 1e-6) : 0.0;
    return last_ms;
  }
};

Fitq1DenseFfnCpuPool::Fitq1DenseFfnCpuPool(int requested_threads, const std::vector<int>& active_numa_nodes, CpuIsa isa)
    : impl_(std::make_unique<Impl>(requested_threads, active_numa_nodes, isa)) {}

Fitq1DenseFfnCpuPool::~Fitq1DenseFfnCpuPool() = default;

int Fitq1DenseFfnCpuPool::num_threads() const { return impl_->n_threads; }
int Fitq1DenseFfnCpuPool::num_dram_threads() const { return impl_->n_dram_threads; }
CpuIsa Fitq1DenseFfnCpuPool::isa() const { return impl_->isa; }
void Fitq1DenseFfnCpuPool::submit(const DenseFfnJob& job) { impl_->submit_impl(job); }
double Fitq1DenseFfnCpuPool::wait() { return impl_->wait_impl(); }

template <int CODE>
inline void decode_tile_256_scalar(const uint32_t* tile, uint8_t* dst256) {
  for (int lr = 0; lr < 16; ++lr) {
    for (int g = 0; g < 4; ++g) {
      const uint32_t q = decode_tile_step_scalar<CODE>(tile, lr * 4 + g);
      dst256[lr * 16 + g * 4 + 0] = static_cast<uint8_t>(q & 0xFFu);
      dst256[lr * 16 + g * 4 + 1] = static_cast<uint8_t>((q >> 8) & 0xFFu);
      dst256[lr * 16 + g * 4 + 2] = static_cast<uint8_t>((q >> 16) & 0xFFu);
      dst256[lr * 16 + g * 4 + 3] = static_cast<uint8_t>((q >> 24) & 0xFFu);
    }
  }
}

void unpack_packed_rows_to_u8_mt(uint8_t code, const uint32_t* streams, int row0, int n_rows, int K,
                                 uint8_t* dst_u8, CpuIsa isa, int n_threads) {
  if (!streams || !dst_u8 || row0 < 0 || n_rows <= 0 || K <= 0 ||
      (row0 & 15) != 0 || (n_rows & 15) != 0 || (K & 15) != 0) {
    return;
  }
  const int tr_base = row0 >> 4;
  const int tr_count = n_rows >> 4;
  int nt = (n_threads > 0) ? n_threads : default_cpu_threads();
  nt = std::clamp(nt, 1, std::max(1, tr_count));

  auto run_range = [&](int lo, int hi) {
    const int tr0 = tr_base + lo;
    const int tr1 = tr_base + hi;
#if defined(VX_M5_X86)
    if (isa == CpuIsa::Avx2) {
      switch (code) {
        case kCodeT2:   unpack_packed_rows_avx2<kCodeT2>(streams, tr0, tr1, K, dst_u8, row0); return;
        case kCodeT2P5: unpack_packed_rows_avx2<kCodeT2P5>(streams, tr0, tr1, K, dst_u8, row0); return;
        case kCodeT3:   unpack_packed_rows_avx2<kCodeT3>(streams, tr0, tr1, K, dst_u8, row0); return;
        case kCodeT3P5: unpack_packed_rows_avx2<kCodeT3P5>(streams, tr0, tr1, K, dst_u8, row0); return;
        case kCodeT4:   unpack_packed_rows_avx2<kCodeT4>(streams, tr0, tr1, K, dst_u8, row0); return;
        case kCodeT5:   unpack_packed_rows_avx2<kCodeT5>(streams, tr0, tr1, K, dst_u8, row0); return;
        case kCodeT6:   unpack_packed_rows_avx2<kCodeT6>(streams, tr0, tr1, K, dst_u8, row0); return;
        default: break;
      }
    }
#else
    (void)isa;
#endif
    const int tc_n = K >> 4;
    uint8_t tile_q[256];
    auto dec_tile = [&](const uint32_t* tile) {
      switch (code) {
        case kCodeT2:   decode_tile_256_scalar<kCodeT2>(tile, tile_q); break;
        case kCodeT2P5: decode_tile_256_scalar<kCodeT2P5>(tile, tile_q); break;
        case kCodeT3:   decode_tile_256_scalar<kCodeT3>(tile, tile_q); break;
        case kCodeT3P5: decode_tile_256_scalar<kCodeT3P5>(tile, tile_q); break;
        case kCodeT4:   decode_tile_256_scalar<kCodeT4>(tile, tile_q); break;
        case kCodeT5:   decode_tile_256_scalar<kCodeT5>(tile, tile_q); break;
        case kCodeT6:   decode_tile_256_scalar<kCodeT6>(tile, tile_q); break;
        default: std::memset(tile_q, 0, sizeof(tile_q)); break;
      }
    };
    int w_tile = 16;
    switch (code) {
      case kCodeT2: w_tile = 16; break; case kCodeT2P5: w_tile = 20; break; case kCodeT3: w_tile = 24; break;
      case kCodeT3P5: w_tile = 28; break; case kCodeT4: w_tile = 32; break; case kCodeT5: w_tile = 40; break;
      case kCodeT6: w_tile = 48; break; default: break;
    }
    for (int tr = tr0; tr < tr1; ++tr) {
      const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * w_tile;
      const int local_base = (tr << 4) - row0;
      for (int tc = 0; tc < tc_n; ++tc) {
        dec_tile(row_tiles + static_cast<int64_t>(tc) * w_tile);
        for (int lr = 0; lr < 16; ++lr) {
          std::memcpy(dst_u8 + static_cast<size_t>(local_base + lr) * static_cast<size_t>(K) + (tc << 4),
                      tile_q + lr * 16, 16);
        }
      }
    }
  };

  if (nt == 1) {
    run_range(0, tr_count);
    return;
  }
  std::vector<std::thread> ths;
  ths.reserve(static_cast<size_t>(nt));
  for (int t = 0; t < nt; ++t) {
    const int lo = (tr_count * t) / nt;
    const int hi = (tr_count * (t + 1)) / nt;
    if (lo < hi) ths.emplace_back([&, lo, hi] { run_range(lo, hi); });
  }
  for (auto& th : ths) th.join();
}

void unpack_packed_to_u8_mt(uint8_t code, const uint32_t* streams, int M, int K,
                            uint8_t* dst_u8, CpuIsa isa, int n_threads) {
  unpack_packed_rows_to_u8_mt(code, streams, 0, M, K, dst_u8, isa, n_threads);
}

}  // namespace vx::dense_fitq1_cpu
