#include "kern/cpu_fitq_avx2.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/fitq.h"

namespace axd::kern::cpu {

bool host_has_avx2_fma() {
  const auto isa = vx::platform::isa_flags();
  return isa.avx2 && isa.fma;
}

uint8_t* alloc_numa_bytes(size_t nbytes, int numa_node) {
  if (nbytes == 0) return nullptr;
#if defined(_WIN32)
  GROUP_AFFINITY prev_ga{};
  bool pinned_ga = false;
  if (numa_node >= 0) {
    GROUP_AFFINITY node_ga{};
    if (GetNumaNodeProcessorMaskEx(static_cast<USHORT>(numa_node), &node_ga) && node_ga.Mask != 0) {
      if (SetThreadGroupAffinity(GetCurrentThread(), &node_ga, &prev_ga)) {
        pinned_ga = true;
      }
    }
  }
  void* p = nullptr;
  if (numa_node >= 0) {
    p = VirtualAllocExNuma(GetCurrentProcess(), nullptr, nbytes,
                           MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE,
                           static_cast<DWORD>(numa_node));
  }
  if (!p) {
    p = VirtualAlloc(nullptr, nbytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  }
  if (p) {
    // First-touch fault every physical 4 KB page WHILE pinned to `numa_node` so Windows `MmAccessFault`
    // physically backs the allocation on `numa_node`'s local quad-channel DRAM controller!
    std::memset(p, 0, nbytes);
  }
  if (pinned_ga) {
    (void)SetThreadGroupAffinity(GetCurrentThread(), &prev_ga, nullptr);
  }
  if (!p) vx::fail("alloc_numa_bytes: VirtualAlloc failed for {} bytes (node={})", nbytes, numa_node);
  return static_cast<uint8_t*>(p);
#else
  (void)numa_node;
  uint8_t* p = static_cast<uint8_t*>(vx::platform::aligned_bytes(nbytes, 64));
  if (p) std::memset(p, 0, nbytes);
  return p;
#endif
}

void free_numa_bytes(uint8_t* ptr, size_t nbytes) {
  (void)nbytes;
  if (!ptr) return;
#if defined(_WIN32)
  (void)VirtualFree(ptr, 0, MEM_RELEASE);
#else
  vx::platform::free_aligned_bytes(ptr);
#endif
}

namespace {

inline void cpu_spin_pause() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}

inline uint32_t rd32(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline float h2f(const uint8_t* p) {
  uint16_t h = 0;
  std::memcpy(&h, p, sizeof(h));
  return vx::quant::fp16_to_fp32(h);
}

#if defined(__AVX2__) || defined(_MSC_VER)

inline float hsum8(__m256 v) {
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  const __m128 lo = _mm256_castps256_ps128(v);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

inline int32_t hsum8_epi32(__m256i v) {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

inline float hmax8_abs(__m256 v) {
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  const __m128 lo = _mm256_castps256_ps128(v);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

void fitq_prepare_x_fp32_avx2(const float* x, int ldx, int M, int ncols, float* x_rot, float* x_sum) {
  const int nb = ncols / 128;
  for (int r = 0; r < M; ++r) {
    const float* xt = x + static_cast<size_t>(r) * ldx;
    float* xr = x_rot + static_cast<size_t>(r) * ncols;
    float* xs = x_sum + static_cast<size_t>(r) * nb;
    for (int b = 0; b < nb; ++b) {
      float tmp[128];
      std::memcpy(tmp, xt + static_cast<size_t>(b) * 128, sizeof(tmp));
      vx::quant::fitq::rot128_fwd(tmp);
      std::memcpy(xr + static_cast<size_t>(b) * 128, tmp, sizeof(tmp));
      __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
      for (int i = 0; i < 128; i += 16) {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(tmp + i));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(tmp + i + 8));
      }
      xs[b] = hsum8(_mm256_add_ps(s0, s1));
    }
  }
}

// Fast rotated INT8 activation preparer on flat block range `[job0, job1)` of `M * nb` blocks.
// Called in parallel across all workers between Phase 1 and Phase 2 while `h_mid_` is L1/L2-hot!
void fitq_prepare_x_i8_range_avx2(const float* x, int ldx, int M, int ncols,
                                  int job0, int job1,
                                  int8_t* x_q8, float* x_d8, float* x_sum,
                                  int32_t* x_qsum = nullptr) {
  (void)M;
  const int nb = ncols / 128;
  const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 v_min = _mm256_set1_ps(-127.0f);
  const __m256 v_max = _mm256_set1_ps(127.0f);

  for (int job = job0; job < job1; ++job) {
    const int r = job / nb;
    const int b = job - r * nb;
    const float* xt = x + static_cast<size_t>(r) * ldx;
    int8_t* dst_q = x_q8 + static_cast<size_t>(r) * ncols;
    float* dst_d = x_d8 + static_cast<size_t>(r) * nb;
    float* dst_s = x_sum ? (x_sum + static_cast<size_t>(r) * nb) : nullptr;
    int32_t* dst_qs = x_qsum ? (x_qsum + static_cast<size_t>(r) * nb) : nullptr;

    alignas(32) float tmp[128];
    std::memcpy(tmp, xt + static_cast<size_t>(b) * 128, sizeof(tmp));
    vx::quant::fitq::rot128_fwd(tmp);

    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
      const __m256 v0 = _mm256_load_ps(tmp + i);
      const __m256 v1 = _mm256_load_ps(tmp + i + 8);
      s0 = _mm256_add_ps(s0, v0);
      s1 = _mm256_add_ps(s1, v1);
      m0 = _mm256_max_ps(m0, _mm256_and_ps(v0, sign_mask));
      m1 = _mm256_max_ps(m1, _mm256_and_ps(v1, sign_mask));
    }
    if (dst_s) dst_s[b] = hsum8(_mm256_add_ps(s0, s1));
    const float amax = hmax8_abs(_mm256_max_ps(m0, m1));
    const float dx = amax / 127.0f;
    const float inv_dx = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    dst_d[b] = dx;

    const __m256 v_inv = _mm256_set1_ps(inv_dx);
    __m256i qsum_v = _mm256_setzero_si256();
    int8_t* qblk = dst_q + static_cast<size_t>(b) * 128;
    for (int j = 0; j < 4; ++j) {
      const float* src = tmp + j * 32;
      const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_load_ps(src + 0), v_inv))));
      const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_load_ps(src + 8), v_inv))));
      const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_load_ps(src + 16), v_inv))));
      const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_load_ps(src + 24), v_inv))));
      if (dst_qs) {
        qsum_v = _mm256_add_epi32(qsum_v, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
      }
      const __m256i s16_0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
      const __m256i s16_1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
      const __m256i s8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(s16_0, s16_1), 0xD8);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(qblk + j * 32), s8);
    }
    if (dst_qs) {
      const __m128i lo = _mm256_castsi256_si128(qsum_v);
      const __m128i hi = _mm256_extracti128_si256(qsum_v, 1);
      __m128i s4 = _mm_add_epi32(lo, hi);
      s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
      s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
      dst_qs[b] = _mm_cvtsi128_si32(s4);
    }
  }
}

void fitq_prepare_x_i8_avx2(const float* x, int ldx, int M, int ncols,
                            int8_t* x_q8, float* x_d8, float* x_sum,
                            int32_t* x_qsum = nullptr) {
  const int nb = ncols / 128;
  fitq_prepare_x_i8_range_avx2(x, ldx, M, ncols, 0, M * nb, x_q8, x_d8, x_sum, x_qsum);
}

// Fast AVX2 de-interleaver from GPU-written `CpuPreQuantAct128[M * nb]` into L2-cached contiguous arrays (< 10 us!).
void fitq_unpack_gpu_prequant_avx2(const CpuPreQuantAct128* src, int M, int ncols,
                                   int8_t* x_q8, float* x_d8, int32_t* x_qsum, float* x_sum) {
  const int nb = ncols / 128;
  const int total = M * nb;
  for (int idx = 0; idx < total; ++idx) {
    const CpuPreQuantAct128& a = src[idx];
    x_d8[idx] = a.scale;
    const int32_t qsum = static_cast<int32_t>(std::lrintf(a.sum_a));
    x_qsum[idx] = qsum;
    if (x_sum) x_sum[idx] = a.scale * a.sum_a;
    const __m256i* s = reinterpret_cast<const __m256i*>(a.qs);
    __m256i* d = reinterpret_cast<__m256i*>(x_q8 + static_cast<size_t>(idx) * 128);
    _mm256_storeu_si256(d + 0, _mm256_loadu_si256(s + 0));
    _mm256_storeu_si256(d + 1, _mm256_loadu_si256(s + 1));
    _mm256_storeu_si256(d + 2, _mm256_loadu_si256(s + 2));
    _mm256_storeu_si256(d + 3, _mm256_loadu_si256(s + 3));
  }
}

template <int TYPE>
inline constexpr bool is_fast_u8_fitq() {
  // FITQ_T3P5 (`q in [0..42]`) & FITQ_T4 (`q in [0..57]`): `4 * 57 * 127 = 28,956 <= 32,767`,
  // 100% saturation-free for paired `vpaddw(vpmaddubsw)` with ZERO runtime `v_bias8` addition!
  return (TYPE == vx::quant::fitq::kFITQ_T3P5) || (TYPE == vx::quant::fitq::kFITQ_T4);
}

template <int TYPE>
inline void fitq_decode_blk_i8_avx2(const uint8_t* blk, __m256i (&qs)[4]) {
  using Tr = vx::quant::fitq::Traits<TYPE>;
  const __m256i v_bias8 = _mm256_set1_epi8(static_cast<char>(Tr::kBiasInt));
  const __m256i vK_syav = _mm256_setr_epi32(
      static_cast<int>(0x229C08B7u), static_cast<int>(0x1721C301u), static_cast<int>(0x1CBE79B1u), static_cast<int>(0xEF93FDEDu),
      static_cast<int>(0x229C08B7u), static_cast<int>(0x1721C301u), static_cast<int>(0x1CBE79B1u), static_cast<int>(0xEF93FDEDu));
  const __m256i vK0 = _mm256_setr_epi32(
      static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu), static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u),
      static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu), static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u));
  const __m256i vK1 = _mm256_setr_epi32(
      static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u), static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u),
      static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u), static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u));
  const __m256i v87 = _mm256_set1_epi32(static_cast<int>(0x87878787u));
  const __m256i v0F = _mm256_set1_epi32(0x0F0F0F0F);
  const __m256i v03 = _mm256_set1_epi32(0x03030303);
  const __m256i vsh_f2 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
  (void)vK_syav; (void)vK0; (void)vK1; (void)v87; (void)v0F; (void)v03; (void)vsh_f2;

  if constexpr (TYPE == vx::quant::fitq::kFITQ_T2 || TYPE == vx::quant::fitq::kFITQ_T4 || TYPE == vx::quant::fitq::kFITQ_T5) {
    const __m256i vsh_l = _mm256_setr_epi32(8, 16, 24, 0, 8, 16, 24, 0);
    const __m256i vsh_r = _mm256_setr_epi32(24, 16, 8, 32, 24, 16, 8, 32);
    const __m256i idx_wi[4] = {
        _mm256_setr_epi32(7, 7, 7, 0, 0, 0, 0, 1),
        _mm256_setr_epi32(1, 1, 1, 2, 2, 2, 2, 3),
        _mm256_setr_epi32(3, 3, 3, 4, 4, 4, 4, 5),
        _mm256_setr_epi32(5, 5, 5, 6, 6, 6, 6, 7),
    };
    const __m256i idx_wn[4] = {
        _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 1, 2),
        _mm256_setr_epi32(2, 2, 2, 3, 3, 3, 3, 4),
        _mm256_setr_epi32(4, 4, 4, 5, 5, 5, 5, 6),
        _mm256_setr_epi32(6, 6, 6, 7, 7, 7, 7, 0),
    };
    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    for (int j = 0; j < 4; ++j) {
      const __m256i vx_hi = _mm256_permutevar8x32_epi32(vw, idx_wi[j]);
      const __m256i vx_lo = _mm256_permutevar8x32_epi32(vw, idx_wn[j]);
      const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, vsh_l), _mm256_srlv_epi32(vx_lo, vsh_r));
      __m256i vq;
      if constexpr (TYPE == vx::quant::fitq::kFITQ_T2) {
        const __m256i vr1 = _mm256_mullo_epi32(vx, vK_syav);
        const __m256i vm = _mm256_and_si256(vr1, v87);
        vq = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vm, 4), vm), vr1);
      } else {
        const __m256i vA = _mm256_mullo_epi32(vx, vK0);
        const __m256i vB = _mm256_mullo_epi32(vx, vK1);
        const __m256i vAh = _mm256_and_si256(_mm256_srli_epi32(vA, 4), v0F);
        const __m256i v15 = _mm256_sub_epi32(_mm256_slli_epi32(vAh, 4), vAh);
        const __m256i vcv = _mm256_add_epi32(_mm256_sub_epi32(vA, v15), _mm256_and_si256(vB, v0F));
        if constexpr (TYPE == vx::quant::fitq::kFITQ_T4) {
          const int wf0 = static_cast<int>(rd32(blk + 34 + 8 * j));
          const int wf1 = static_cast<int>(rd32(blk + 34 + 8 * j + 4));
          const __m256i vwf = _mm256_setr_epi32(wf0, wf0, wf0, wf0, wf1, wf1, wf1, wf1);
          const __m256i vfv = _mm256_and_si256(_mm256_srlv_epi32(vwf, vsh_f2), v03);
          vq = _mm256_add_epi32(vcv, _mm256_slli_epi32(vfv, 2));
        } else {
          const uint32_t u0 = rd32(blk + 34 + 12 * j);
          const uint32_t u1 = rd32(blk + 34 + 12 * j + 4);
          const uint32_t u2 = rd32(blk + 34 + 12 * j + 8);
          const __m256i vfv = _mm256_setr_epi32(
              static_cast<int>(u0 & 0x07070707u),
              static_cast<int>((u0 >> 3) & 0x07070707u),
              static_cast<int>(u1 & 0x07070707u),
              static_cast<int>((u1 >> 3) & 0x07070707u),
              static_cast<int>(u2 & 0x07070707u),
              static_cast<int>((u2 >> 3) & 0x07070707u),
              static_cast<int>(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u)),
              static_cast<int>(((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u)));
          const __m256i v7 = _mm256_sub_epi32(_mm256_slli_epi32(vfv, 3), vfv);
          vq = _mm256_add_epi32(_mm256_slli_epi32(vcv, 2), v7);
        }
      }
      qs[j] = _mm256_sub_epi8(vq, v_bias8);
    }
  } else if constexpr (TYPE == vx::quant::fitq::kFITQ_T3P5) {
    const __m256i vsh_l[2] = {
        _mm256_setr_epi32(14, 20, 26, 0, 6, 12, 18, 24),
        _mm256_setr_epi32(30, 4, 10, 16, 22, 28, 2, 8),
    };
    const __m256i vsh_r[2] = {
        _mm256_setr_epi32(18, 12, 6, 32, 26, 20, 14, 8),
        _mm256_setr_epi32(2, 28, 22, 16, 10, 4, 30, 24),
    };
    const __m256i idx_wi[4] = {
        _mm256_setr_epi32(5, 5, 5, 0, 0, 0, 0, 0),
        _mm256_setr_epi32(0, 1, 1, 1, 1, 1, 2, 2),
        _mm256_setr_epi32(2, 2, 2, 3, 3, 3, 3, 3),
        _mm256_setr_epi32(3, 4, 4, 4, 4, 4, 5, 5),
    };
    const __m256i idx_wn[4] = {
        _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 1, 1),
        _mm256_setr_epi32(1, 2, 2, 2, 2, 2, 3, 3),
        _mm256_setr_epi32(3, 3, 3, 4, 4, 4, 4, 4),
        _mm256_setr_epi32(4, 5, 5, 5, 5, 5, 0, 0),
    };
    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    for (int j = 0; j < 4; ++j) {
      const __m256i vx_hi = _mm256_permutevar8x32_epi32(vw, idx_wi[j]);
      const __m256i vx_lo = _mm256_permutevar8x32_epi32(vw, idx_wn[j]);
      const __m256i vxtop = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, vsh_l[j & 1]),
                                            _mm256_srlv_epi32(vx_lo, vsh_r[j & 1]));
      const __m256i vx = _mm256_srli_epi32(vxtop, 8);
      const __m256i vA = _mm256_mullo_epi32(vx, vK0);
      const __m256i vAh = _mm256_and_si256(_mm256_srli_epi32(vA, 4), v0F);
      const __m256i v15 = _mm256_sub_epi32(_mm256_slli_epi32(vAh, 4), vAh);
      const __m256i vcv = _mm256_sub_epi32(vA, v15);
      const int wf0 = static_cast<int>(rd32(blk + 26 + 8 * j));
      const int wf1 = static_cast<int>(rd32(blk + 26 + 8 * j + 4));
      const __m256i vwf = _mm256_setr_epi32(wf0, wf0, wf0, wf0, wf1, wf1, wf1, wf1);
      const __m256i vfv = _mm256_and_si256(_mm256_srlv_epi32(vwf, vsh_f2), v03);
      qs[j] = _mm256_sub_epi8(_mm256_add_epi32(vcv, _mm256_slli_epi32(vfv, 2)), v_bias8);
    }
  } else if constexpr (TYPE == vx::quant::fitq::kFITQ_T2P5) {
    const __m256i vsh_l0 = _mm256_setr_epi32(10, 20, 30, 8, 18, 28, 6, 16);
    const __m256i vsh_r0 = _mm256_setr_epi32(22, 12, 2, 24, 14, 4, 26, 16);
    const __m256i vsh_l1 = _mm256_setr_epi32(26, 4, 14, 24, 2, 12, 22, 0);
    const __m256i vsh_r1 = _mm256_setr_epi32(6, 28, 18, 8, 30, 20, 10, 32);
    const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 10));
    auto syav = [&](const __m256i vx_hi, const __m256i vx_lo, const __m256i sl, const __m256i sr) -> __m256i {
      const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, sl), _mm256_srlv_epi32(vx_lo, sr));
      const __m256i vr1 = _mm256_mullo_epi32(vx, vK_syav);
      const __m256i vm = _mm256_and_si256(vr1, v87);
      const __m256i vq = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vm, 4), vm), vr1);
      return _mm256_sub_epi8(vq, v_bias8);
    };
    qs[0] = syav(_mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 1, 1)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(7, 7, 7, 0, 0, 0, 0, 0)), 0x07),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2)), vsh_l0, vsh_r0);
    qs[1] = syav(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(1, 2, 2, 2, 3, 3, 3, 4)),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5)), vsh_l1, vsh_r1);
    qs[2] = syav(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(4, 4, 4, 5, 5, 5, 6, 6)),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(5, 5, 5, 6, 6, 6, 7, 7)), vsh_l0, vsh_r0);
    qs[3] = syav(_mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(6, 7, 7, 7, 0, 0, 0, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(0, 0, 0, 0, 6, 6, 6, 7)), 0xF0),
                 _mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(7, 0, 0, 0, 0, 0, 0, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(0, 6, 6, 6, 7, 7, 7, 0)), 0x7E),
                 vsh_l1, vsh_r1);
  } else {
    const __m256i vsh_l = _mm256_setr_epi32(12, 24, 4, 16, 28, 8, 20, 0);
    const __m256i vsh_r = _mm256_setr_epi32(20, 8, 28, 16, 4, 24, 12, 32);
    const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 18));
    auto syav = [&](const __m256i vx_hi, const __m256i vx_lo) -> __m256i {
      const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, vsh_l), _mm256_srlv_epi32(vx_lo, vsh_r));
      const __m256i vr1 = _mm256_mullo_epi32(vx, vK_syav);
      const __m256i vm = _mm256_and_si256(vr1, v87);
      const __m256i vq = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vm, 4), vm), vr1);
      return _mm256_sub_epi8(vq, v_bias8);
    };
    qs[0] = syav(_mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 0, 0, 0, 1, 1, 2)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(7, 7, 0, 0, 0, 0, 0, 0)), 0x03),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 1, 1, 1, 2, 2, 3)));
    qs[1] = syav(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(2, 2, 3, 3, 3, 4, 4, 5)),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(3, 3, 4, 4, 4, 5, 5, 6)));
    qs[2] = syav(_mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, 4)), 0x80),
                 _mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(6, 6, 7, 7, 7, 0, 0, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(0, 0, 0, 0, 0, 4, 4, 5)), 0xE0));
    qs[3] = syav(_mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(4, 4, 5, 5, 5, 6, 6, 7)),
                 _mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 0)), 0x7F));
  }
}

// Fast v0.2.1 `vpmaddubsw` INT8 AVX2 Multi-Row FITQ Dot Product (`M = 1..32`, strict bit-identical invariance!).
// Accumulates 8-wide `__m256` partial sums across all `nb` blocks and runs `hsum8` ONLY ONCE at the end of the row!
template <int TYPE>
inline void fitq_dot_row_multi_i8_avx2(const uint8_t* row, int nb,
                                       const int8_t* x_q8, int ncols,
                                       const float* x_d8, const float* x_sum,
                                       int M, float* out_f) {
  using Tr = vx::quant::fitq::Traits<TYPE>;
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 v_acc[32];
  float c_acc[32];
  for (int r = 0; r < M; ++r) {
    v_acc[r] = _mm256_setzero_ps();
    c_acc[r] = 0.0f;
  }

  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * Tr::kBlockBytes;
    const float d = h2f(blk);
    __m256i qs[4];
    fitq_decode_blk_i8_avx2<TYPE>(blk, qs);
    const __m256i uw0 = _mm256_abs_epi8(qs[0]);
    const __m256i uw1 = _mm256_abs_epi8(qs[1]);
    const __m256i uw2 = _mm256_abs_epi8(qs[2]);
    const __m256i uw3 = _mm256_abs_epi8(qs[3]);

    const size_t xoff = static_cast<size_t>(b) * 128;
    for (int r = 0; r < M; ++r) {
      const __m256i* xq = reinterpret_cast<const __m256i*>(x_q8 + static_cast<size_t>(r) * ncols + xoff);
      const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw0, _mm256_sign_epi8(_mm256_loadu_si256(xq + 0), qs[0])), ones16);
      const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw1, _mm256_sign_epi8(_mm256_loadu_si256(xq + 1), qs[1])), ones16);
      const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw2, _mm256_sign_epi8(_mm256_loadu_si256(xq + 2), qs[2])), ones16);
      const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw3, _mm256_sign_epi8(_mm256_loadu_si256(xq + 3), qs[3])), ones16);
      const __m256 v_dot = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
      const float d_xd = d * x_d8[static_cast<size_t>(r) * nb + b];
      v_acc[r] = _mm256_fmadd_ps(v_dot, _mm256_set1_ps(d_xd), v_acc[r]);
      if constexpr (Tr::kCentreRem != 0.0f) {
        if (x_sum) c_acc[r] += d * x_sum[static_cast<size_t>(r) * nb + b];
      }
    }
  }
  for (int r = 0; r < M; ++r) {
    float res = hsum8(v_acc[r]);
    if constexpr (Tr::kCentreRem != 0.0f) res -= Tr::kCentreRem * c_acc[r];
    out_f[r] = res;
  }
}

// Extreme MR=2 x NR=4 Register-Blocked Zero-Bias-Add `uint8_t` AVX2 Micro-Kernel for `FITQ_T3P5` & `FITQ_T4` (`M = 1..32`):
//   - Pre-unpacked weights are stored directly as bias-free `uint8_t q_u8` (`[0..42]` for T3P5, `[0..57]` for T4) -> ZERO `vpaddb(v_bias8)`!
//   - Computes 2 weight rows (`w_a`, `w_b`) simultaneously against each loaded `x[r]` -> 2x fewer activation L1 loads & 2x `vpmaddubsw` ILP!
//   - `kBTile = 16` keeps both weight rows (`4 KB`) + 4 token rows (`8 KB`) = `12 KB < 32 KB` L1D cache across `r0 = 0, 4, ..., M`!
template <int TYPE>
inline void unpacked_dot_2rows_multi_u8_avx2(const int8_t* w_a_row, const float* wd_a_row,
                                             const int8_t* w_b_row, const float* wd_b_row,
                                             int nb,
                                             const int8_t* x_q8, int ncols,
                                             const float* x_d8, const float* x_sum,
                                             int M, float* out_a, float* out_b,
                                             const int32_t* x_qsum) {
  using Tr = vx::quant::fitq::Traits<TYPE>;
  constexpr int kBTile = 16;
  const __m256i ones16 = _mm256_set1_epi16(1);
  const bool have_x_sum = (x_sum != nullptr);

  float sum_a[32] = {};
  float sum_b[32] = {};
  float c_a[32] = {};
  float c_b[32] = {};

  for (int b0 = 0; b0 < nb; b0 += kBTile) {
    const int b_end = std::min(nb, b0 + kBTile);
    const int b_len = b_end - b0;
    int r0 = 0;

    for (; r0 + 3 < M; r0 += 4) {
      // Zero-spill schedule (`15 <= 16` YMM registers: 8 float accs + 1 ones16 + 6 scratch YMM!).
      __m256 aa0 = _mm256_setzero_ps(), aa1 = _mm256_setzero_ps(), aa2 = _mm256_setzero_ps(), aa3 = _mm256_setzero_ps();
      __m256 ab0 = _mm256_setzero_ps(), ab1 = _mm256_setzero_ps(), ab2 = _mm256_setzero_ps(), ab3 = _mm256_setzero_ps();
      float ba0 = 0.0f, ba1 = 0.0f, ba2 = 0.0f, ba3 = 0.0f;
      float bb0 = 0.0f, bb1 = 0.0f, bb2 = 0.0f, bb3 = 0.0f;
      float ca0 = 0.0f, ca1 = 0.0f, ca2 = 0.0f, ca3 = 0.0f;
      float cb0 = 0.0f, cb1 = 0.0f, cb2 = 0.0f, cb3 = 0.0f;

      const int8_t* xrow0 = x_q8 + static_cast<size_t>(r0 + 0) * ncols;
      const int8_t* xrow1 = x_q8 + static_cast<size_t>(r0 + 1) * ncols;
      const int8_t* xrow2 = x_q8 + static_cast<size_t>(r0 + 2) * ncols;
      const int8_t* xrow3 = x_q8 + static_cast<size_t>(r0 + 3) * ncols;
      const float* xd0 = x_d8 + static_cast<size_t>(r0 + 0) * nb;
      const float* xd1 = x_d8 + static_cast<size_t>(r0 + 1) * nb;
      const float* xd2 = x_d8 + static_cast<size_t>(r0 + 2) * nb;
      const float* xd3 = x_d8 + static_cast<size_t>(r0 + 3) * nb;
      const float* xs0 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 0) * nb) : nullptr;
      const float* xs1 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 1) * nb) : nullptr;
      const float* xs2 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 2) * nb) : nullptr;
      const float* xs3 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 3) * nb) : nullptr;
      const int32_t* xqs0 = x_qsum + static_cast<size_t>(r0 + 0) * nb;
      const int32_t* xqs1 = x_qsum + static_cast<size_t>(r0 + 1) * nb;
      const int32_t* xqs2 = x_qsum + static_cast<size_t>(r0 + 2) * nb;
      const int32_t* xqs3 = x_qsum + static_cast<size_t>(r0 + 3) * nb;

      // Precompute `xd[r][b] * x_qsum[r][b]` once for this 16-block tile (eliminates int->float + 2 muls per row pair!).
      float xdq0[kBTile], xdq1[kBTile], xdq2[kBTile], xdq3[kBTile];
      for (int bi = 0; bi < b_len; ++bi) {
        const int b = b0 + bi;
        xdq0[bi] = xd0[b] * static_cast<float>(xqs0[b]);
        xdq1[bi] = xd1[b] * static_cast<float>(xqs1[b]);
        xdq2[bi] = xd2[b] * static_cast<float>(xqs2[b]);
        xdq3[bi] = xd3[b] * static_cast<float>(xqs3[b]);
      }

      for (int bi = 0; bi < b_len; ++bi) {
        const int b = b0 + bi;
        const float da = wd_a_row[b];
        const float db = wd_b_row[b];
        const size_t xoff = static_cast<size_t>(b) * 128;
        const __m256i* wa = reinterpret_cast<const __m256i*>(w_a_row + xoff);
        const __m256i* wb = reinterpret_cast<const __m256i*>(w_b_row + xoff);

        auto step2 = [&](const int8_t* xrow, float xd_b, float xdq_b, float xs_b,
                         __m256& acc_a, __m256& acc_b, float& bsub_a, float& bsub_b, float& ca, float& cb) {
          (void)xs_b; (void)ca; (void)cb;
          const __m256i* xq = reinterpret_cast<const __m256i*>(xrow + xoff);
          __m256i xv = _mm256_loadu_si256(xq + 0);
          __m256i ma = _mm256_maddubs_epi16(_mm256_loadu_si256(wa + 0), xv);
          __m256i mb = _mm256_maddubs_epi16(_mm256_loadu_si256(wb + 0), xv);
          xv = _mm256_loadu_si256(xq + 1);
          ma = _mm256_add_epi16(ma, _mm256_maddubs_epi16(_mm256_loadu_si256(wa + 1), xv));
          mb = _mm256_add_epi16(mb, _mm256_maddubs_epi16(_mm256_loadu_si256(wb + 1), xv));
          __m256i pa = _mm256_madd_epi16(ma, ones16);
          __m256i pb = _mm256_madd_epi16(mb, ones16);

          xv = _mm256_loadu_si256(xq + 2);
          ma = _mm256_maddubs_epi16(_mm256_loadu_si256(wa + 2), xv);
          mb = _mm256_maddubs_epi16(_mm256_loadu_si256(wb + 2), xv);
          xv = _mm256_loadu_si256(xq + 3);
          ma = _mm256_add_epi16(ma, _mm256_maddubs_epi16(_mm256_loadu_si256(wa + 3), xv));
          mb = _mm256_add_epi16(mb, _mm256_maddubs_epi16(_mm256_loadu_si256(wb + 3), xv));
          pa = _mm256_add_epi32(pa, _mm256_madd_epi16(ma, ones16));
          pb = _mm256_add_epi32(pb, _mm256_madd_epi16(mb, ones16));

          acc_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pa), _mm256_set1_ps(da * xd_b), acc_a);
          acc_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pb), _mm256_set1_ps(db * xd_b), acc_b);
          bsub_a += da * xdq_b;
          bsub_b += db * xdq_b;
          if constexpr (Tr::kCentreRem != 0.0f) {
            if (have_x_sum) {
              ca += da * xs_b;
              cb += db * xs_b;
            }
          }
        };

        step2(xrow0, xd0[b], xdq0[bi], xs0 ? xs0[b] : 0.0f, aa0, ab0, ba0, bb0, ca0, cb0);
        step2(xrow1, xd1[b], xdq1[bi], xs1 ? xs1[b] : 0.0f, aa1, ab1, ba1, bb1, ca1, cb1);
        step2(xrow2, xd2[b], xdq2[bi], xs2 ? xs2[b] : 0.0f, aa2, ab2, ba2, bb2, ca2, cb2);
        step2(xrow3, xd3[b], xdq3[bi], xs3 ? xs3[b] : 0.0f, aa3, ab3, ba3, bb3, ca3, cb3);
      }

      const float bmul = have_x_sum ? static_cast<float>(Tr::kBiasInt) : Tr::kCentre;
      sum_a[r0 + 0] += (hsum8(aa0) - bmul * ba0); sum_a[r0 + 1] += (hsum8(aa1) - bmul * ba1);
      sum_a[r0 + 2] += (hsum8(aa2) - bmul * ba2); sum_a[r0 + 3] += (hsum8(aa3) - bmul * ba3);
      sum_b[r0 + 0] += (hsum8(ab0) - bmul * bb0); sum_b[r0 + 1] += (hsum8(ab1) - bmul * bb1);
      sum_b[r0 + 2] += (hsum8(ab2) - bmul * bb2); sum_b[r0 + 3] += (hsum8(ab3) - bmul * bb3);
      if constexpr (Tr::kCentreRem != 0.0f) {
        if (have_x_sum) {
          c_a[r0 + 0] += ca0; c_a[r0 + 1] += ca1; c_a[r0 + 2] += ca2; c_a[r0 + 3] += ca3;
          c_b[r0 + 0] += cb0; c_b[r0 + 1] += cb1; c_b[r0 + 2] += cb2; c_b[r0 + 3] += cb3;
        }
      }
    }

    for (; r0 < M; ++r0) {
      __m256 aa0 = _mm256_setzero_ps(), ab0 = _mm256_setzero_ps();
      float ba0 = 0.0f, bb0 = 0.0f, ca0 = 0.0f, cb0 = 0.0f;
      const int8_t* xrow0 = x_q8 + static_cast<size_t>(r0) * ncols;
      const float* xd0 = x_d8 + static_cast<size_t>(r0) * nb;
      const float* xs0 = have_x_sum ? (x_sum + static_cast<size_t>(r0) * nb) : nullptr;
      const int32_t* xqs0 = x_qsum + static_cast<size_t>(r0) * nb;
      for (int b = b0; b < b_end; ++b) {
        const float da = wd_a_row[b];
        const float db = wd_b_row[b];
        const size_t xoff = static_cast<size_t>(b) * 128;
        const __m256i* wa = reinterpret_cast<const __m256i*>(w_a_row + xoff);
        const __m256i* wb = reinterpret_cast<const __m256i*>(w_b_row + xoff);
        const __m256i* xq = reinterpret_cast<const __m256i*>(xrow0 + xoff);
        const __m256i xv0 = _mm256_loadu_si256(xq + 0), xv1 = _mm256_loadu_si256(xq + 1);
        const __m256i xv2 = _mm256_loadu_si256(xq + 2), xv3 = _mm256_loadu_si256(xq + 3);
        const __m256i ma01 = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(wa + 0), xv0),
                                              _mm256_maddubs_epi16(_mm256_loadu_si256(wa + 1), xv1));
        const __m256i mb01 = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(wb + 0), xv0),
                                              _mm256_maddubs_epi16(_mm256_loadu_si256(wb + 1), xv1));
        const __m256i ma23 = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(wa + 2), xv2),
                                              _mm256_maddubs_epi16(_mm256_loadu_si256(wa + 3), xv3));
        const __m256i mb23 = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(wb + 2), xv2),
                                              _mm256_maddubs_epi16(_mm256_loadu_si256(wb + 3), xv3));
        const __m256i pa = _mm256_add_epi32(_mm256_madd_epi16(ma01, ones16), _mm256_madd_epi16(ma23, ones16));
        const __m256i pb = _mm256_add_epi32(_mm256_madd_epi16(mb01, ones16), _mm256_madd_epi16(mb23, ones16));
        const float da_xd = da * xd0[b];
        const float db_xd = db * xd0[b];
        aa0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pa), _mm256_set1_ps(da_xd), aa0);
        ab0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pb), _mm256_set1_ps(db_xd), ab0);
        if (have_x_sum) {
          const float bq = static_cast<float>(Tr::kBiasInt * xqs0[b]);
          ba0 += da_xd * bq;
          bb0 += db_xd * bq;
          if constexpr (Tr::kCentreRem != 0.0f) {
            ca0 += da * xs0[b];
            cb0 += db * xs0[b];
          }
        } else {
          const float cq = Tr::kCentre * static_cast<float>(xqs0[b]);
          ba0 += da_xd * cq;
          bb0 += db_xd * cq;
        }
      }
      sum_a[r0] += (hsum8(aa0) - ba0);
      sum_b[r0] += (hsum8(ab0) - bb0);
      if constexpr (Tr::kCentreRem != 0.0f) {
        if (have_x_sum) { c_a[r0] += ca0; c_b[r0] += cb0; }
      }
    }
  }

  for (int r = 0; r < M; ++r) {
    float ra = sum_a[r];
    float rb = sum_b[r];
    if constexpr (Tr::kCentreRem != 0.0f) {
      if (have_x_sum) {
        ra -= Tr::kCentreRem * c_a[r];
        rb -= Tr::kCentreRem * c_b[r];
      }
    }
    out_a[r] = ra;
    out_b[r] = rb;
  }
}

// Zero-Decode Pre-Unpacked INT8 (`w_u8[128]` for T3P5/T4, `w_s8[128]` for T2/T2P5/T3/T5 + `float w_d`) Multi-Row Dot (`M = 1..32`):
template <int TYPE>
inline void unpacked_dot_row_multi_i8_avx2(const int8_t* w_s8_row, const float* w_d_row, int nb,
                                           const int8_t* x_q8, int ncols,
                                           const float* x_d8, const float* x_sum,
                                           int M, float* out_f,
                                           const int32_t* x_qsum = nullptr) {
  using Tr = vx::quant::fitq::Traits<TYPE>;
  constexpr int kBTile = 16;
  const __m256i ones16 = _mm256_set1_epi16(1);
  constexpr bool kFastU8 = is_fast_u8_fitq<TYPE>();
  const bool use_fast_u8 = kFastU8 && (x_qsum != nullptr);
  const bool have_x_sum = (x_sum != nullptr);

  float sum_f[32] = {};
  float c_f[32] = {};

  for (int b0 = 0; b0 < nb; b0 += kBTile) {
    const int b_end = std::min(nb, b0 + kBTile);
    int r0 = 0;

    if (use_fast_u8) {
      for (; r0 + 3 < M; r0 += 4) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        float bsub0 = 0.0f, bsub1 = 0.0f, bsub2 = 0.0f, bsub3 = 0.0f;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

        const int8_t* xrow0 = x_q8 + static_cast<size_t>(r0 + 0) * ncols;
        const int8_t* xrow1 = x_q8 + static_cast<size_t>(r0 + 1) * ncols;
        const int8_t* xrow2 = x_q8 + static_cast<size_t>(r0 + 2) * ncols;
        const int8_t* xrow3 = x_q8 + static_cast<size_t>(r0 + 3) * ncols;
        const float* xd0 = x_d8 + static_cast<size_t>(r0 + 0) * nb;
        const float* xd1 = x_d8 + static_cast<size_t>(r0 + 1) * nb;
        const float* xd2 = x_d8 + static_cast<size_t>(r0 + 2) * nb;
        const float* xd3 = x_d8 + static_cast<size_t>(r0 + 3) * nb;
        const float* xs0 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 0) * nb) : nullptr;
        const float* xs1 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 1) * nb) : nullptr;
        const float* xs2 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 2) * nb) : nullptr;
        const float* xs3 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 3) * nb) : nullptr;
        const int32_t* xqs0 = x_qsum + static_cast<size_t>(r0 + 0) * nb;
        const int32_t* xqs1 = x_qsum + static_cast<size_t>(r0 + 1) * nb;
        const int32_t* xqs2 = x_qsum + static_cast<size_t>(r0 + 2) * nb;
        const int32_t* xqs3 = x_qsum + static_cast<size_t>(r0 + 3) * nb;

        for (int b = b0; b < b_end; ++b) {
          const float d = w_d_row[b];
          const size_t xoff = static_cast<size_t>(b) * 128;
          const __m256i* wq = reinterpret_cast<const __m256i*>(w_s8_row + xoff);
          const __m256i uq0 = _mm256_loadu_si256(wq + 0);
          const __m256i uq1 = _mm256_loadu_si256(wq + 1);
          const __m256i uq2 = _mm256_loadu_si256(wq + 2);
          const __m256i uq3 = _mm256_loadu_si256(wq + 3);

          auto step_row = [&](const int8_t* xrow, float xd_b, float xs_b, int32_t xqs_b,
                              __m256& acc, float& bsub, float& cacc) {
            (void)xs_b;
            (void)cacc;
            const __m256i* xq = reinterpret_cast<const __m256i*>(xrow + xoff);
            const __m256i m01 = _mm256_add_epi16(_mm256_maddubs_epi16(uq0, _mm256_loadu_si256(xq + 0)),
                                                 _mm256_maddubs_epi16(uq1, _mm256_loadu_si256(xq + 1)));
            const __m256i m23 = _mm256_add_epi16(_mm256_maddubs_epi16(uq2, _mm256_loadu_si256(xq + 2)),
                                                 _mm256_maddubs_epi16(uq3, _mm256_loadu_si256(xq + 3)));
            const __m256i p32 = _mm256_add_epi32(_mm256_madd_epi16(m01, ones16),
                                                 _mm256_madd_epi16(m23, ones16));
            const float d_xd = d * xd_b;
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d_xd), acc);
            if (have_x_sum) {
              bsub += d_xd * static_cast<float>(Tr::kBiasInt * xqs_b);
              if constexpr (Tr::kCentreRem != 0.0f) cacc += d * xs_b;
            } else {
              bsub += d_xd * (Tr::kCentre * static_cast<float>(xqs_b));
            }
          };

          step_row(xrow0, xd0[b], xs0 ? xs0[b] : 0.0f, xqs0[b], acc0, bsub0, c0);
          step_row(xrow1, xd1[b], xs1 ? xs1[b] : 0.0f, xqs1[b], acc1, bsub1, c1);
          step_row(xrow2, xd2[b], xs2 ? xs2[b] : 0.0f, xqs2[b], acc2, bsub2, c2);
          step_row(xrow3, xd3[b], xs3 ? xs3[b] : 0.0f, xqs3[b], acc3, bsub3, c3);
        }

        sum_f[r0 + 0] += (hsum8(acc0) - bsub0);
        sum_f[r0 + 1] += (hsum8(acc1) - bsub1);
        sum_f[r0 + 2] += (hsum8(acc2) - bsub2);
        sum_f[r0 + 3] += (hsum8(acc3) - bsub3);
        if constexpr (Tr::kCentreRem != 0.0f) {
          if (have_x_sum) { c_f[r0 + 0] += c0; c_f[r0 + 1] += c1; c_f[r0 + 2] += c2; c_f[r0 + 3] += c3; }
        }
      }

      for (; r0 < M; ++r0) {
        __m256 acc0 = _mm256_setzero_ps();
        float bsub0 = 0.0f, c0 = 0.0f;
        const int8_t* xrow0 = x_q8 + static_cast<size_t>(r0) * ncols;
        const float* xd0 = x_d8 + static_cast<size_t>(r0) * nb;
        const float* xs0 = have_x_sum ? (x_sum + static_cast<size_t>(r0) * nb) : nullptr;
        const int32_t* xqs0 = x_qsum + static_cast<size_t>(r0) * nb;
        for (int b = b0; b < b_end; ++b) {
          const float d = w_d_row[b];
          const size_t xoff = static_cast<size_t>(b) * 128;
          const __m256i* wq = reinterpret_cast<const __m256i*>(w_s8_row + xoff);
          const __m256i* xq = reinterpret_cast<const __m256i*>(xrow0 + xoff);
          const __m256i uq0 = _mm256_loadu_si256(wq + 0);
          const __m256i uq1 = _mm256_loadu_si256(wq + 1);
          const __m256i uq2 = _mm256_loadu_si256(wq + 2);
          const __m256i uq3 = _mm256_loadu_si256(wq + 3);
          const __m256i m01 = _mm256_add_epi16(_mm256_maddubs_epi16(uq0, _mm256_loadu_si256(xq + 0)),
                                               _mm256_maddubs_epi16(uq1, _mm256_loadu_si256(xq + 1)));
          const __m256i m23 = _mm256_add_epi16(_mm256_maddubs_epi16(uq2, _mm256_loadu_si256(xq + 2)),
                                               _mm256_maddubs_epi16(uq3, _mm256_loadu_si256(xq + 3)));
          const __m256i p32 = _mm256_add_epi32(_mm256_madd_epi16(m01, ones16),
                                               _mm256_madd_epi16(m23, ones16));
          const float d_xd = d * xd0[b];
          acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d_xd), acc0);
          if (have_x_sum) {
            bsub0 += d_xd * static_cast<float>(Tr::kBiasInt * xqs0[b]);
            if constexpr (Tr::kCentreRem != 0.0f) c0 += d * xs0[b];
          } else {
            bsub0 += d_xd * (Tr::kCentre * static_cast<float>(xqs0[b]));
          }
        }
        sum_f[r0] += (hsum8(acc0) - bsub0);
        if constexpr (Tr::kCentreRem != 0.0f) {
          if (have_x_sum) c_f[r0] += c0;
        }
      }
      continue;
    }

    const __m256i v_bias8 = _mm256_set1_epi8(static_cast<char>(Tr::kBiasInt));
    for (; r0 + 3 < M; r0 += 4) {
      __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
      __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

      const int8_t* xrow0 = x_q8 + static_cast<size_t>(r0 + 0) * ncols;
      const int8_t* xrow1 = x_q8 + static_cast<size_t>(r0 + 1) * ncols;
      const int8_t* xrow2 = x_q8 + static_cast<size_t>(r0 + 2) * ncols;
      const int8_t* xrow3 = x_q8 + static_cast<size_t>(r0 + 3) * ncols;
      const float* xd0 = x_d8 + static_cast<size_t>(r0 + 0) * nb;
      const float* xd1 = x_d8 + static_cast<size_t>(r0 + 1) * nb;
      const float* xd2 = x_d8 + static_cast<size_t>(r0 + 2) * nb;
      const float* xd3 = x_d8 + static_cast<size_t>(r0 + 3) * nb;
      const float* xs0 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 0) * nb) : nullptr;
      const float* xs1 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 1) * nb) : nullptr;
      const float* xs2 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 2) * nb) : nullptr;
      const float* xs3 = have_x_sum ? (x_sum + static_cast<size_t>(r0 + 3) * nb) : nullptr;

      for (int b = b0; b < b_end; ++b) {
        const float d = w_d_row[b];
        const size_t xoff = static_cast<size_t>(b) * 128;
        const __m256i* wq = reinterpret_cast<const __m256i*>(w_s8_row + xoff);
        const __m256i q0 = kFastU8 ? _mm256_sub_epi8(_mm256_loadu_si256(wq + 0), v_bias8) : _mm256_loadu_si256(wq + 0);
        const __m256i q1 = kFastU8 ? _mm256_sub_epi8(_mm256_loadu_si256(wq + 1), v_bias8) : _mm256_loadu_si256(wq + 1);
        const __m256i q2 = kFastU8 ? _mm256_sub_epi8(_mm256_loadu_si256(wq + 2), v_bias8) : _mm256_loadu_si256(wq + 2);
        const __m256i q3 = kFastU8 ? _mm256_sub_epi8(_mm256_loadu_si256(wq + 3), v_bias8) : _mm256_loadu_si256(wq + 3);
        const __m256i uw0 = _mm256_abs_epi8(q0);
        const __m256i uw1 = _mm256_abs_epi8(q1);
        const __m256i uw2 = _mm256_abs_epi8(q2);
        const __m256i uw3 = _mm256_abs_epi8(q3);

        auto step_s8 = [&](const int8_t* xrow, float xd_b, float xs_b, __m256& acc, float& cacc) {
          (void)xs_b;
          (void)cacc;
          const __m256i* xq = reinterpret_cast<const __m256i*>(xrow + xoff);
          const __m256i s01 = _mm256_add_epi32(
              _mm256_madd_epi16(_mm256_maddubs_epi16(uw0, _mm256_sign_epi8(_mm256_loadu_si256(xq + 0), q0)), ones16),
              _mm256_madd_epi16(_mm256_maddubs_epi16(uw1, _mm256_sign_epi8(_mm256_loadu_si256(xq + 1), q1)), ones16));
          const __m256i s23 = _mm256_add_epi32(
              _mm256_madd_epi16(_mm256_maddubs_epi16(uw2, _mm256_sign_epi8(_mm256_loadu_si256(xq + 2), q2)), ones16),
              _mm256_madd_epi16(_mm256_maddubs_epi16(uw3, _mm256_sign_epi8(_mm256_loadu_si256(xq + 3), q3)), ones16));
          acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(s01, s23)), _mm256_set1_ps(d * xd_b), acc);
          if constexpr (Tr::kCentreRem != 0.0f) cacc += d * xs_b;
        };

        step_s8(xrow0, xd0[b], xs0 ? xs0[b] : 0.0f, acc0, c0);
        step_s8(xrow1, xd1[b], xs1 ? xs1[b] : 0.0f, acc1, c1);
        step_s8(xrow2, xd2[b], xs2 ? xs2[b] : 0.0f, acc2, c2);
        step_s8(xrow3, xd3[b], xs3 ? xs3[b] : 0.0f, acc3, c3);
      }
      sum_f[r0 + 0] += hsum8(acc0);
      sum_f[r0 + 1] += hsum8(acc1);
      sum_f[r0 + 2] += hsum8(acc2);
      sum_f[r0 + 3] += hsum8(acc3);
      if constexpr (Tr::kCentreRem != 0.0f) {
        c_f[r0 + 0] += c0; c_f[r0 + 1] += c1; c_f[r0 + 2] += c2; c_f[r0 + 3] += c3;
      }
    }

    for (; r0 < M; ++r0) {
      __m256 acc0 = _mm256_setzero_ps();
      float c0 = 0.0f;
      const int8_t* xrow0 = x_q8 + static_cast<size_t>(r0) * ncols;
      const float* xd0 = x_d8 + static_cast<size_t>(r0) * nb;
      const float* xs0 = have_x_sum ? (x_sum + static_cast<size_t>(r0) * nb) : nullptr;
      for (int b = b0; b < b_end; ++b) {
        const float d = w_d_row[b];
        const size_t xoff = static_cast<size_t>(b) * 128;
        const __m256i* wq = reinterpret_cast<const __m256i*>(w_s8_row + xoff);
        const __m256i* xq = reinterpret_cast<const __m256i*>(xrow0 + xoff);
        const __m256i q0 = kFastU8 ? _mm256_sub_epi8(_mm256_loadu_si256(wq + 0), v_bias8) : _mm256_loadu_si256(wq + 0);
        const __m256i q1 = kFastU8 ? _mm256_sub_epi8(_mm256_loadu_si256(wq + 1), v_bias8) : _mm256_loadu_si256(wq + 1);
        const __m256i q2 = kFastU8 ? _mm256_sub_epi8(_mm256_loadu_si256(wq + 2), v_bias8) : _mm256_loadu_si256(wq + 2);
        const __m256i q3 = kFastU8 ? _mm256_sub_epi8(_mm256_loadu_si256(wq + 3), v_bias8) : _mm256_loadu_si256(wq + 3);
        const __m256i s01 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q0), _mm256_sign_epi8(_mm256_loadu_si256(xq + 0), q0)), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q1), _mm256_sign_epi8(_mm256_loadu_si256(xq + 1), q1)), ones16));
        const __m256i s23 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q2), _mm256_sign_epi8(_mm256_loadu_si256(xq + 2), q2)), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q3), _mm256_sign_epi8(_mm256_loadu_si256(xq + 3), q3)), ones16));
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(s01, s23)), _mm256_set1_ps(d * xd0[b]), acc0);
        if constexpr (Tr::kCentreRem != 0.0f) {
          if (xs0) c0 += d * xs0[b];
        }
      }
      sum_f[r0] += hsum8(acc0);
      if constexpr (Tr::kCentreRem != 0.0f) c_f[r0] += c0;
    }
  }

  for (int r = 0; r < M; ++r) {
    float res = sum_f[r];
    if constexpr (Tr::kCentreRem != 0.0f) {
      if (have_x_sum) res -= Tr::kCentreRem * c_f[r];
    }
    out_f[r] = res;
  }
}

template <int TYPE>
inline void unpacked_saxpy_rot_row_avx2(const int8_t* w_s8_row, const float* w_d_row, int nb, int n_embd,
                                        const float* h_vals, int M,
                                        float* y_rot_acc, float* bias_acc) {
  using Tr = vx::quant::fitq::Traits<TYPE>;
  if (M == 1) {
    const float h0 = h_vals[0];
    if (h0 == 0.0f) return;
    for (int b = 0; b < nb; ++b) {
      const float hd = h0 * w_d_row[b];
      if (hd == 0.0f) continue;
      if constexpr (Tr::kCentreRem != 0.0f) {
        bias_acc[b] += hd * Tr::kCentreRem;
      }
      const __m256 vhd = _mm256_set1_ps(hd);
      const size_t boff = static_cast<size_t>(b) * 128;
      const int8_t* ws = w_s8_row + boff;
      float* dst = y_rot_acc + boff;
      for (int j = 0; j < 4; ++j) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws + j * 32));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws + j * 32 + 16));
        const __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0));
        const __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8)));
        const __m256 wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1));
        const __m256 wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8)));
        float* d32 = dst + j * 32;
        _mm256_storeu_ps(d32 + 0,  _mm256_fmadd_ps(vhd, wf0, _mm256_loadu_ps(d32 + 0)));
        _mm256_storeu_ps(d32 + 8,  _mm256_fmadd_ps(vhd, wf1, _mm256_loadu_ps(d32 + 8)));
        _mm256_storeu_ps(d32 + 16, _mm256_fmadd_ps(vhd, wf2, _mm256_loadu_ps(d32 + 16)));
        _mm256_storeu_ps(d32 + 24, _mm256_fmadd_ps(vhd, wf3, _mm256_loadu_ps(d32 + 24)));
      }
    }
    return;
  }
  for (int b = 0; b < nb; ++b) {
    const float d = w_d_row[b];
    const size_t boff = static_cast<size_t>(b) * 128;
    const int8_t* ws = w_s8_row + boff;
    for (int j = 0; j < 4; ++j) {
      const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws + j * 32));
      const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws + j * 32 + 16));
      const __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0));
      const __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8)));
      const __m256 wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1));
      const __m256 wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8)));
      for (int r = 0; r < M; ++r) {
        const float hd = h_vals[r] * d;
        if (hd == 0.0f) continue;
        if (j == 0) {
          if constexpr (Tr::kCentreRem != 0.0f) {
            bias_acc[static_cast<size_t>(r) * nb + b] += hd * Tr::kCentreRem;
          }
        }
        const __m256 vhd = _mm256_set1_ps(hd);
        float* d32 = y_rot_acc + static_cast<size_t>(r) * n_embd + boff + j * 32;
        _mm256_storeu_ps(d32 + 0,  _mm256_fmadd_ps(vhd, wf0, _mm256_loadu_ps(d32 + 0)));
        _mm256_storeu_ps(d32 + 8,  _mm256_fmadd_ps(vhd, wf1, _mm256_loadu_ps(d32 + 8)));
        _mm256_storeu_ps(d32 + 16, _mm256_fmadd_ps(vhd, wf2, _mm256_loadu_ps(d32 + 16)));
        _mm256_storeu_ps(d32 + 24, _mm256_fmadd_ps(vhd, wf3, _mm256_loadu_ps(d32 + 24)));
      }
    }
  }
}

// Exact FP32 rotated AVX2 Multi-Row FITQ Dot Product (used when `exact_fp32 == true`).
template <int TYPE>
inline void fitq_dot_row_multi_fp32_avx2(const uint8_t* row, int nb, const float* x_rot, int ncols,
                                         const float* x_sum, int M, float* out_f) {
  using Tr = vx::quant::fitq::Traits<TYPE>;
  double sum_d[32] = {};
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * Tr::kBlockBytes;
    const float d = h2f(blk);
    __m256i qs[4];
    fitq_decode_blk_i8_avx2<TYPE>(blk, qs);

    alignas(32) float w128[128];
    for (int j = 0; j < 4; ++j) {
      const __m128i lo = _mm256_castsi256_si128(qs[j]);
      const __m128i hi = _mm256_extracti128_si256(qs[j], 1);
      _mm256_store_ps(w128 + j * 32 + 0,  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)));
      _mm256_store_ps(w128 + j * 32 + 8,  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))));
      _mm256_store_ps(w128 + j * 32 + 16, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)));
      _mm256_store_ps(w128 + j * 32 + 24, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))));
    }

    const int xoff = b * 128;
    int r = 0;
    for (; r + 3 < M; r += 4) {
      __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
      __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
      __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
      __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
      const float* xr0 = x_rot + static_cast<size_t>(r + 0) * ncols + xoff;
      const float* xr1 = x_rot + static_cast<size_t>(r + 1) * ncols + xoff;
      const float* xr2 = x_rot + static_cast<size_t>(r + 2) * ncols + xoff;
      const float* xr3 = x_rot + static_cast<size_t>(r + 3) * ncols + xoff;
      for (int k = 0; k < 128; k += 16) {
        const __m256 fw0 = _mm256_load_ps(w128 + k);
        const __m256 fw1 = _mm256_load_ps(w128 + k + 8);
        a00 = _mm256_fmadd_ps(fw0, _mm256_loadu_ps(xr0 + k), a00);
        a01 = _mm256_fmadd_ps(fw1, _mm256_loadu_ps(xr0 + k + 8), a01);
        a10 = _mm256_fmadd_ps(fw0, _mm256_loadu_ps(xr1 + k), a10);
        a11 = _mm256_fmadd_ps(fw1, _mm256_loadu_ps(xr1 + k + 8), a11);
        a20 = _mm256_fmadd_ps(fw0, _mm256_loadu_ps(xr2 + k), a20);
        a21 = _mm256_fmadd_ps(fw1, _mm256_loadu_ps(xr2 + k + 8), a21);
        a30 = _mm256_fmadd_ps(fw0, _mm256_loadu_ps(xr3 + k), a30);
        a31 = _mm256_fmadd_ps(fw1, _mm256_loadu_ps(xr3 + k + 8), a31);
      }
      float d0 = hsum8(_mm256_add_ps(a00, a01));
      float d1 = hsum8(_mm256_add_ps(a10, a11));
      float d2 = hsum8(_mm256_add_ps(a20, a21));
      float d3 = hsum8(_mm256_add_ps(a30, a31));
      if constexpr (Tr::kCentreRem != 0.0f) {
        d0 -= Tr::kCentreRem * x_sum[static_cast<size_t>(r + 0) * nb + b];
        d1 -= Tr::kCentreRem * x_sum[static_cast<size_t>(r + 1) * nb + b];
        d2 -= Tr::kCentreRem * x_sum[static_cast<size_t>(r + 2) * nb + b];
        d3 -= Tr::kCentreRem * x_sum[static_cast<size_t>(r + 3) * nb + b];
      }
      sum_d[r + 0] += static_cast<double>(d * d0);
      sum_d[r + 1] += static_cast<double>(d * d1);
      sum_d[r + 2] += static_cast<double>(d * d2);
      sum_d[r + 3] += static_cast<double>(d * d3);
    }
    for (; r < M; ++r) {
      __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
      const float* xr = x_rot + static_cast<size_t>(r) * ncols + xoff;
      for (int k = 0; k < 128; k += 16) {
        a0 = _mm256_fmadd_ps(_mm256_load_ps(w128 + k), _mm256_loadu_ps(xr + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(w128 + k + 8), _mm256_loadu_ps(xr + k + 8), a1);
      }
      float db = hsum8(_mm256_add_ps(a0, a1));
      if constexpr (Tr::kCentreRem != 0.0f) db -= Tr::kCentreRem * x_sum[static_cast<size_t>(r) * nb + b];
      sum_d[r] += static_cast<double>(d * db);
    }
  }
  for (int r = 0; r < M; ++r) out_f[r] = static_cast<float>(sum_d[r]);
}

// Rotated-domain SAXPY (`y_rot[m, 0..n_embd-1] += h[m] * decode_rot(w_down_col)`) for Sparse GeGLU transposed W_down^T!
// Defers `kCentreRem` subtraction to `bias_acc[m * nb + b]` AND defers `rot128_inv` to a single pass at layer exit!
template <int TYPE>
inline void fitq_saxpy_rot_row_avx2(const uint8_t* row, int nb, int n_embd,
                                    const float* h_vals, int M,
                                    float* y_rot_acc, float* bias_acc) {
  using Tr = vx::quant::fitq::Traits<TYPE>;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * Tr::kBlockBytes;
    const float d = h2f(blk);
    __m256i qs[4];
    fitq_decode_blk_i8_avx2<TYPE>(blk, qs);

    __m256 wf[16];
    for (int j = 0; j < 4; ++j) {
      const __m128i lo = _mm256_castsi256_si128(qs[j]);
      const __m128i hi = _mm256_extracti128_si256(qs[j], 1);
      wf[j * 4 + 0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
      wf[j * 4 + 1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
      wf[j * 4 + 2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
      wf[j * 4 + 3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
    }

    const size_t boff = static_cast<size_t>(b) * 128;
    for (int r = 0; r < M; ++r) {
      const float hd = h_vals[r] * d;
      if (hd == 0.0f) continue;
      if constexpr (Tr::kCentreRem != 0.0f) {
        bias_acc[static_cast<size_t>(r) * nb + b] += hd * Tr::kCentreRem;
      }
      const __m256 vhd = _mm256_set1_ps(hd);
      float* dst = y_rot_acc + static_cast<size_t>(r) * n_embd + boff;
      for (int u = 0; u < 16; ++u) {
        _mm256_storeu_ps(dst + u * 8, _mm256_fmadd_ps(vhd, wf[u], _mm256_loadu_ps(dst + u * 8)));
      }
    }
  }
}

template <int TYPE>
void fitq_linear_range_fp32_avx2(const uint8_t* weight, size_t rb, int r0, int r1, int y_row_offset, int ncols,
                                 const float* x_rot, const float* x_sum, int M,
                                 float* y, int ldy, bool accumulate) {
  const int nb = ncols / 128;
  for (int m0 = 0; m0 < M; m0 += 32) {
    const int mn = std::min(32, M - m0);
    const float* xr = x_rot + static_cast<size_t>(m0) * ncols;
    const float* xs = x_sum + static_cast<size_t>(m0) * nb;
    for (int i = r0; i < r1; ++i) {
      if (i + 2 < r1) {
#if defined(_MSC_VER)
        _mm_prefetch(reinterpret_cast<const char*>(weight + static_cast<size_t>(i + 2) * rb), _MM_HINT_T0);
#else
        __builtin_prefetch(weight + static_cast<size_t>(i + 2) * rb, 0, 3);
#endif
      }
      float vals[32];
      fitq_dot_row_multi_fp32_avx2<TYPE>(weight + static_cast<size_t>(i) * rb, nb, xr, ncols, xs, mn, vals);
      const int out_col = y_row_offset + i;
      if (accumulate) {
        for (int r = 0; r < mn; ++r) y[static_cast<size_t>(m0 + r) * ldy + out_col] += vals[r];
      } else {
        for (int r = 0; r < mn; ++r) y[static_cast<size_t>(m0 + r) * ldy + out_col] = vals[r];
      }
    }
  }
}

template <int TYPE>
void fitq_linear_range_i8_avx2(const uint8_t* weight, size_t rb, int r0, int r1, int y_row_offset, int ncols,
                               const int8_t* x_q8, const float* x_d8, const float* x_sum, int M,
                               float* y, int ldy, bool accumulate) {
  const int nb = ncols / 128;
  for (int m0 = 0; m0 < M; m0 += 32) {
    const int mn = std::min(32, M - m0);
    const int8_t* xq = x_q8 + static_cast<size_t>(m0) * ncols;
    const float* xd = x_d8 + static_cast<size_t>(m0) * nb;
    const float* xs = x_sum + static_cast<size_t>(m0) * nb;
    for (int i = r0; i < r1; ++i) {
      if (i + 3 < r1) {
#if defined(_MSC_VER)
        _mm_prefetch(reinterpret_cast<const char*>(weight + static_cast<size_t>(i + 3) * rb), _MM_HINT_T0);
#else
        __builtin_prefetch(weight + static_cast<size_t>(i + 3) * rb, 0, 3);
#endif
      }
      float vals[32];
      fitq_dot_row_multi_i8_avx2<TYPE>(weight + static_cast<size_t>(i) * rb, nb, xq, ncols, xd, xs, mn, vals);
      const int out_col = y_row_offset + i;
      if (accumulate) {
        for (int r = 0; r < mn; ++r) y[static_cast<size_t>(m0 + r) * ldy + out_col] += vals[r];
      } else {
        for (int r = 0; r < mn; ++r) y[static_cast<size_t>(m0 + r) * ldy + out_col] = vals[r];
      }
    }
  }
}

template <int TYPE>
void unpacked_linear_range_i8_avx2(const int8_t* w_s8, const float* w_d,
                                   int r0, int r1, int y_row_offset, int ncols,
                                   const int8_t* x_q8, const float* x_d8, const float* x_sum,
                                   const int32_t* x_qsum, int M,
                                   float* y, int ldy, bool accumulate) {
  const int nb = ncols / 128;
  constexpr bool kUse2Row = is_fast_u8_fitq<TYPE>();
  for (int m0 = 0; m0 < M; m0 += 32) {
    const int mn = std::min(32, M - m0);
    const int8_t* xq = x_q8 + static_cast<size_t>(m0) * ncols;
    const float* xd = x_d8 + static_cast<size_t>(m0) * nb;
    const float* xs = x_sum ? (x_sum + static_cast<size_t>(m0) * nb) : nullptr;
    const int32_t* xqs = x_qsum ? (x_qsum + static_cast<size_t>(m0) * nb) : nullptr;
    int i = r0;
    if constexpr (kUse2Row) {
      if (xqs != nullptr) {
        for (; i + 1 < r1; i += 2) {
          if (i + 3 < r1) {
#if defined(_MSC_VER)
            _mm_prefetch(reinterpret_cast<const char*>(w_s8 + static_cast<size_t>(i + 2) * ncols), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w_s8 + static_cast<size_t>(i + 3) * ncols), _MM_HINT_T0);
#else
            __builtin_prefetch(w_s8 + static_cast<size_t>(i + 2) * ncols, 0, 3);
            __builtin_prefetch(w_s8 + static_cast<size_t>(i + 3) * ncols, 0, 3);
#endif
          }
          float va[32], vb[32];
          unpacked_dot_2rows_multi_u8_avx2<TYPE>(
              w_s8 + static_cast<size_t>(i) * ncols, w_d + static_cast<size_t>(i) * nb,
              w_s8 + static_cast<size_t>(i + 1) * ncols, w_d + static_cast<size_t>(i + 1) * nb,
              nb, xq, ncols, xd, xs, mn, va, vb, xqs);
          const int c0 = y_row_offset + i;
          const int c1 = c0 + 1;
          if (accumulate) {
            for (int r = 0; r < mn; ++r) {
              float* yr = y + static_cast<size_t>(m0 + r) * ldy;
              yr[c0] += va[r];
              yr[c1] += vb[r];
            }
          } else {
            for (int r = 0; r < mn; ++r) {
              float* yr = y + static_cast<size_t>(m0 + r) * ldy;
              yr[c0] = va[r];
              yr[c1] = vb[r];
            }
          }
        }
      }
    }
    for (; i < r1; ++i) {
      if (i + 2 < r1) {
#if defined(_MSC_VER)
        _mm_prefetch(reinterpret_cast<const char*>(w_s8 + static_cast<size_t>(i + 2) * ncols), _MM_HINT_T0);
#else
        __builtin_prefetch(w_s8 + static_cast<size_t>(i + 2) * ncols, 0, 3);
#endif
      }
      float vals[32];
      unpacked_dot_row_multi_i8_avx2<TYPE>(w_s8 + static_cast<size_t>(i) * ncols,
                                           w_d + static_cast<size_t>(i) * nb,
                                           nb, xq, ncols, xd, xs, mn, vals, xqs);
      const int out_col = y_row_offset + i;
      if (accumulate) {
        for (int r = 0; r < mn; ++r) y[static_cast<size_t>(m0 + r) * ldy + out_col] += vals[r];
      } else {
        for (int r = 0; r < mn; ++r) y[static_cast<size_t>(m0 + r) * ldy + out_col] = vals[r];
      }
    }
  }
}

template <int TYPE>
void fitq_gu_range_avx2(model::ActKind act,
                        const uint8_t* gate_base, const uint8_t* up_base,
                        const int8_t* gate_s8, const float* gate_d,
                        const int8_t* up_s8, const float* up_d,
                        size_t rb_gu, int n_embd, int local_r0, int local_r1, int global_col_offset,
                        const float* precomputed_gate_act, int n_cpu_total, const float* gate_thr_per_m,
                        bool exact_fp32,
                        const int8_t* x_q8, const float* x_d8,
                        const float* x_rot, const float* x_sum,
                        const int32_t* x_qsum,
                        int M, float* h, int ldh) {
  const int nb = n_embd / 128;
  constexpr bool kUse2Row = is_fast_u8_fitq<TYPE>();
  for (int m0 = 0; m0 < M; m0 += 32) {
    const int mn = std::min(32, M - m0);
    const int8_t* xq = x_q8 ? (x_q8 + static_cast<size_t>(m0) * n_embd) : nullptr;
    const float* xd = x_d8 ? (x_d8 + static_cast<size_t>(m0) * nb) : nullptr;
    const float* xr = x_rot ? (x_rot + static_cast<size_t>(m0) * n_embd) : nullptr;
    const float* xs = x_sum ? (x_sum + static_cast<size_t>(m0) * nb) : nullptr;
    const int32_t* xqs = x_qsum ? (x_qsum + static_cast<size_t>(m0) * nb) : nullptr;

    for (int i = local_r0; i < local_r1; ++i) {
      const int g_idx = global_col_offset + i;
      if (precomputed_gate_act && gate_thr_per_m) {
        bool any_active = false;
        for (int r = 0; r < mn; ++r) {
          if (std::fabs(precomputed_gate_act[static_cast<size_t>(m0 + r) * n_cpu_total + g_idx]) >=
              gate_thr_per_m[m0 + r]) {
            any_active = true;
            break;
          }
        }
        if (!any_active) {
          for (int r = 0; r < mn; ++r) {
            h[static_cast<size_t>(m0 + r) * ldh + g_idx] = 0.0f;
          }
          continue;
        }
      }
      float gv[32], uv[32];
      if (!exact_fp32 && up_s8) {
        if (i + 2 < local_r1) {
#if defined(_MSC_VER)
          if (gate_s8 && !precomputed_gate_act) {
            _mm_prefetch(reinterpret_cast<const char*>(gate_s8 + static_cast<size_t>(i + 2) * n_embd), _MM_HINT_T0);
          }
          _mm_prefetch(reinterpret_cast<const char*>(up_s8 + static_cast<size_t>(i + 2) * n_embd), _MM_HINT_T0);
#endif
        }
        if constexpr (kUse2Row) {
          if (!precomputed_gate_act && gate_s8 && xqs) {
            // Fused MR=2 `[gate[i], up[i]]`: loads `x` ONCE per block for BOTH gate & up (2x fewer L1 loads, 0 v_bias8!)
            unpacked_dot_2rows_multi_u8_avx2<TYPE>(
                gate_s8 + static_cast<size_t>(i) * n_embd, gate_d + static_cast<size_t>(i) * nb,
                up_s8 + static_cast<size_t>(i) * n_embd, up_d + static_cast<size_t>(i) * nb,
                nb, xq, n_embd, xd, xs, mn, gv, uv, xqs);
          } else {
            if (!precomputed_gate_act) {
              unpacked_dot_row_multi_i8_avx2<TYPE>(gate_s8 + static_cast<size_t>(i) * n_embd,
                                                   gate_d + static_cast<size_t>(i) * nb,
                                                   nb, xq, n_embd, xd, xs, mn, gv, xqs);
            }
            unpacked_dot_row_multi_i8_avx2<TYPE>(up_s8 + static_cast<size_t>(i) * n_embd,
                                                 up_d + static_cast<size_t>(i) * nb,
                                                 nb, xq, n_embd, xd, xs, mn, uv, xqs);
          }
        } else {
          if (!precomputed_gate_act) {
            unpacked_dot_row_multi_i8_avx2<TYPE>(gate_s8 + static_cast<size_t>(i) * n_embd,
                                                 gate_d + static_cast<size_t>(i) * nb,
                                                 nb, xq, n_embd, xd, xs, mn, gv, xqs);
          }
          unpacked_dot_row_multi_i8_avx2<TYPE>(up_s8 + static_cast<size_t>(i) * n_embd,
                                               up_d + static_cast<size_t>(i) * nb,
                                               nb, xq, n_embd, xd, xs, mn, uv, xqs);
        }
      } else if (exact_fp32) {
        if (!precomputed_gate_act) {
          fitq_dot_row_multi_fp32_avx2<TYPE>(gate_base + static_cast<size_t>(i) * rb_gu, nb, xr, n_embd, xs, mn, gv);
        }
        fitq_dot_row_multi_fp32_avx2<TYPE>(up_base + static_cast<size_t>(i) * rb_gu, nb, xr, n_embd, xs, mn, uv);
      } else {
        if (!precomputed_gate_act) {
          fitq_dot_row_multi_i8_avx2<TYPE>(gate_base + static_cast<size_t>(i) * rb_gu, nb, xq, n_embd, xd, xs, mn, gv);
        }
        fitq_dot_row_multi_i8_avx2<TYPE>(up_base + static_cast<size_t>(i) * rb_gu, nb, xq, n_embd, xd, xs, mn, uv);
      }
      if (precomputed_gate_act) {
        for (int r = 0; r < mn; ++r) {
          const float ga = precomputed_gate_act[static_cast<size_t>(m0 + r) * n_cpu_total + g_idx];
          const float thr_r = gate_thr_per_m ? gate_thr_per_m[m0 + r] : 0.0f;
          h[static_cast<size_t>(m0 + r) * ldh + g_idx] = (std::fabs(ga) >= thr_r) ? (ga * uv[r]) : 0.0f;
        }
      } else {
        for (int r = 0; r < mn; ++r) {
          h[static_cast<size_t>(m0 + r) * ldh + g_idx] = apply_glu_gate(act, gv[r], uv[r]);
        }
      }
    }
  }
}

template <int TYPE>
void fitq_sparse_geglu_range_avx2(const uint8_t* up_base, const uint8_t* down_T_base,
                                  const int8_t* up_s8, const float* up_d,
                                  const int8_t* down_T_s8, const float* down_T_d,
                                  size_t rb_gu, int n_embd,
                                  int local_r0, int local_r1, int global_col_offset,
                                  const float* gate_act, int n_cpu_total, const float* gate_thr_per_m,
                                  bool exact_fp32,
                                  const int8_t* x_q8, const float* x_d8,
                                  const float* x_rot, const float* x_sum,
                                  int M, float* y_rot_thread) {
  const int nb = n_embd / 128;
  using Tr = vx::quant::fitq::Traits<TYPE>;
  // Tile by `m0 += 4` (`<= 84 KB` `y_sub` working set < `512 KB` private L2 cache per Zen+ physical core, matching
  // `NR = 4` single-pass `unpacked_dot_row_multi_i8_avx2` with 0 RMW thrash and batch-invariant per-token GeGLU skip!).
  for (int m0 = 0; m0 < M; m0 += 4) {
    const int mn = std::min(4, M - m0);
    float* y_sub = y_rot_thread + static_cast<size_t>(m0) * n_embd;
    std::memset(y_sub, 0, static_cast<size_t>(mn) * n_embd * sizeof(float));

    const size_t bias_elems = static_cast<size_t>(mn) * nb;
    alignas(32) float bias_stack[512];
    std::vector<float> bias_heap;
    float* bias_ptr = bias_stack;
    if (bias_elems <= 512) {
      std::memset(bias_stack, 0, bias_elems * sizeof(float));
    } else {
      bias_heap.assign(bias_elems, 0.0f);
      bias_ptr = bias_heap.data();
    }

    for (int i = local_r0; i < local_r1; ++i) {
      const int g_idx = global_col_offset + i;
      if (gate_thr_per_m) {
        bool any_active = false;
        for (int r = 0; r < mn; ++r) {
          if (std::fabs(gate_act[static_cast<size_t>(m0 + r) * n_cpu_total + g_idx]) >= gate_thr_per_m[m0 + r]) {
            any_active = true;
            break;
          }
        }
        if (!any_active) continue;
      }

      float uv[4], hv[4];
      if (!exact_fp32 && up_s8 && down_T_s8) {
        unpacked_dot_row_multi_i8_avx2<TYPE>(up_s8 + static_cast<size_t>(i) * n_embd,
                                             up_d + static_cast<size_t>(i) * nb, nb,
                                             x_q8 + static_cast<size_t>(m0) * n_embd, n_embd,
                                             x_d8 + static_cast<size_t>(m0) * nb,
                                             x_sum + static_cast<size_t>(m0) * nb, mn, uv);
        for (int r = 0; r < mn; ++r) {
          const float ga = gate_act[static_cast<size_t>(m0 + r) * n_cpu_total + g_idx];
          const float thr_r = gate_thr_per_m ? gate_thr_per_m[m0 + r] : 0.0f;
          hv[r] = (std::fabs(ga) >= thr_r) ? (ga * uv[r]) : 0.0f;
        }
        unpacked_saxpy_rot_row_avx2<TYPE>(down_T_s8 + static_cast<size_t>(i) * n_embd,
                                          down_T_d + static_cast<size_t>(i) * nb, nb, n_embd,
                                          hv, mn, y_sub, bias_ptr);
      } else {
        if (exact_fp32) {
          fitq_dot_row_multi_fp32_avx2<TYPE>(up_base + static_cast<size_t>(i) * rb_gu, nb,
                                             x_rot + static_cast<size_t>(m0) * n_embd, n_embd,
                                             x_sum + static_cast<size_t>(m0) * nb, mn, uv);
        } else {
          fitq_dot_row_multi_i8_avx2<TYPE>(up_base + static_cast<size_t>(i) * rb_gu, nb,
                                           x_q8 + static_cast<size_t>(m0) * n_embd, n_embd,
                                           x_d8 + static_cast<size_t>(m0) * nb,
                                           x_sum + static_cast<size_t>(m0) * nb, mn, uv);
        }
        for (int r = 0; r < mn; ++r) {
          const float ga = gate_act[static_cast<size_t>(m0 + r) * n_cpu_total + g_idx];
          const float thr_r = gate_thr_per_m ? gate_thr_per_m[m0 + r] : 0.0f;
          hv[r] = (std::fabs(ga) >= thr_r) ? (ga * uv[r]) : 0.0f;
        }
        fitq_saxpy_rot_row_avx2<TYPE>(down_T_base + static_cast<size_t>(i) * rb_gu, nb, n_embd,
                                      hv, mn, y_sub, bias_ptr);
      }
    }

    if constexpr (Tr::kCentreRem != 0.0f) {
      for (int r = 0; r < mn; ++r) {
        for (int b = 0; b < nb; ++b) {
          const float sub = bias_ptr[static_cast<size_t>(r) * nb + b];
          if (sub == 0.0f) continue;
          const __m256 vsub = _mm256_set1_ps(sub);
          float* dst = y_sub + static_cast<size_t>(r) * n_embd + static_cast<size_t>(b) * 128;
          for (int u = 0; u < 16; ++u) {
            _mm256_storeu_ps(dst + u * 8, _mm256_sub_ps(_mm256_loadu_ps(dst + u * 8), vsub));
          }
        }
      }
    }
  }
}

template <int TYPE>
void unpack_fitq_rows_typed_avx2(const uint8_t* src, size_t src_rb, int nrows, int ncols,
                                 int8_t* dst_s8, float* dst_d) {
  using Tr = vx::quant::fitq::Traits<TYPE>;
  const int nb = ncols / 128;
  const __m256i v_bias8 = _mm256_set1_epi8(static_cast<char>(Tr::kBiasInt));
  for (int r = 0; r < nrows; ++r) {
    const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
    int8_t* drow_q = dst_s8 + static_cast<size_t>(r) * ncols;
    float* drow_d = dst_d + static_cast<size_t>(r) * nb;
    for (int b = 0; b < nb; ++b) {
      const uint8_t* blk = srow + static_cast<size_t>(b) * Tr::kBlockBytes;
      drow_d[b] = h2f(blk);
      __m256i qs[4];
      fitq_decode_blk_i8_avx2<TYPE>(blk, qs);
      __m256i* qdst = reinterpret_cast<__m256i*>(drow_q + static_cast<size_t>(b) * 128);
      if constexpr (is_fast_u8_fitq<TYPE>()) {
        // Store raw unsigned `q_u8` (`[0..42]` for T3P5, `[0..57]` for T4) -> ZERO runtime `vpaddb(v_bias8)`!
        _mm256_storeu_si256(qdst + 0, _mm256_add_epi8(qs[0], v_bias8));
        _mm256_storeu_si256(qdst + 1, _mm256_add_epi8(qs[1], v_bias8));
        _mm256_storeu_si256(qdst + 2, _mm256_add_epi8(qs[2], v_bias8));
        _mm256_storeu_si256(qdst + 3, _mm256_add_epi8(qs[3], v_bias8));
      } else {
        _mm256_storeu_si256(qdst + 0, qs[0]);
        _mm256_storeu_si256(qdst + 1, qs[1]);
        _mm256_storeu_si256(qdst + 2, qs[2]);
        _mm256_storeu_si256(qdst + 3, qs[3]);
      }
    }
  }
}

#endif  // AVX2

void generic_linear_range_scalar(uint32_t type, const uint8_t* weight, size_t rb,
                                 int r0, int r1, int y_row_offset, int ncols,
                                 const float* x, int ldx, int M,
                                 float* y, int ldy, bool accumulate, float scale2 = 1.0f) {
  std::vector<float> w_row(static_cast<size_t>(ncols));
  for (int i = r0; i < r1; ++i) {
    vx::quant::dequant_row_scaled(type, weight + static_cast<size_t>(i) * rb, ncols, scale2, w_row.data());
    const int out_col = y_row_offset + i;
    for (int r = 0; r < M; ++r) {
      const float* xr = x + static_cast<size_t>(r) * ldx;
      double acc = 0.0;
      for (int k = 0; k < ncols; ++k) acc += static_cast<double>(w_row[k]) * xr[k];
      if (accumulate) y[static_cast<size_t>(r) * ldy + out_col] += static_cast<float>(acc);
      else y[static_cast<size_t>(r) * ldy + out_col] = static_cast<float>(acc);
    }
  }
}

}  // namespace

void unpack_fitq_rows_to_i8(uint32_t type, const uint8_t* src, size_t src_rb,
                            int nrows, int ncols,
                            int8_t* dst_s8, float* dst_d) {
  if (nrows <= 0 || ncols <= 0) return;
#if defined(__AVX2__) || defined(_MSC_VER)
  if (host_has_avx2_fma() && (ncols % 128 == 0)) {
    switch (type) {
      case vx::quant::fitq::kFITQ_T2:   unpack_fitq_rows_typed_avx2<vx::quant::fitq::kFITQ_T2>(src, src_rb, nrows, ncols, dst_s8, dst_d); return;
      case vx::quant::fitq::kFITQ_T2P5: unpack_fitq_rows_typed_avx2<vx::quant::fitq::kFITQ_T2P5>(src, src_rb, nrows, ncols, dst_s8, dst_d); return;
      case vx::quant::fitq::kFITQ_T3:   unpack_fitq_rows_typed_avx2<vx::quant::fitq::kFITQ_T3>(src, src_rb, nrows, ncols, dst_s8, dst_d); return;
      case vx::quant::fitq::kFITQ_T3P5: unpack_fitq_rows_typed_avx2<vx::quant::fitq::kFITQ_T3P5>(src, src_rb, nrows, ncols, dst_s8, dst_d); return;
      case vx::quant::fitq::kFITQ_T4:   unpack_fitq_rows_typed_avx2<vx::quant::fitq::kFITQ_T4>(src, src_rb, nrows, ncols, dst_s8, dst_d); return;
      case vx::quant::fitq::kFITQ_T5:   unpack_fitq_rows_typed_avx2<vx::quant::fitq::kFITQ_T5>(src, src_rb, nrows, ncols, dst_s8, dst_d); return;
      default: break;
    }
  }
#endif
  vx::fail("unpack_fitq_rows_to_i8: requires AVX2 and FITQ-128 type");
}

void dequant_fitq_matrix_mt(uint32_t type, const uint8_t* src, size_t src_rb,
                            int nrows, int ncols, float* dst_f32, int n_threads) {
  if (nrows <= 0 || ncols <= 0) return;
  const int nt = std::clamp(n_threads, 1, std::min(nrows, 16));
  auto worker = [&](int t) {
    const int r0 = (nrows * t) / nt;
    const int r1 = (nrows * (t + 1)) / nt;
    for (int r = r0; r < r1; ++r) {
      vx::quant::dequant_row(type,
                             src + static_cast<size_t>(r) * src_rb,
                             ncols,
                             dst_f32 + static_cast<size_t>(r) * ncols);
    }
  };
  if (nt == 1) {
    worker(0);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt - 1));
  for (int t = 1; t < nt; ++t) pool.emplace_back(worker, t);
  worker(0);
  for (auto& th : pool) th.join();
}

void transpose_f32_to_rot_i8_mt(uint32_t type, const float* src_f32, int n_embd, int n_cpu,
                                int row_t_begin, int row_t_len,
                                int8_t* dst_T_s8, float* dst_T_d, int n_threads) {
  if (row_t_len <= 0 || n_embd <= 0) return;
  if ((n_embd % 128) != 0) vx::fail("transpose_f32_to_rot_i8_mt: n_embd must be a multiple of 128");

  float centre_rem = 0.0f;
  switch (type) {
    case vx::quant::fitq::kFITQ_T2:   centre_rem = vx::quant::fitq::Traits<vx::quant::fitq::kFITQ_T2>::kCentreRem; break;
    case vx::quant::fitq::kFITQ_T2P5: centre_rem = vx::quant::fitq::Traits<vx::quant::fitq::kFITQ_T2P5>::kCentreRem; break;
    case vx::quant::fitq::kFITQ_T3:   centre_rem = vx::quant::fitq::Traits<vx::quant::fitq::kFITQ_T3>::kCentreRem; break;
    case vx::quant::fitq::kFITQ_T3P5: centre_rem = vx::quant::fitq::Traits<vx::quant::fitq::kFITQ_T3P5>::kCentreRem; break;
    case vx::quant::fitq::kFITQ_T4:   centre_rem = vx::quant::fitq::Traits<vx::quant::fitq::kFITQ_T4>::kCentreRem; break;
    case vx::quant::fitq::kFITQ_T5:   centre_rem = vx::quant::fitq::Traits<vx::quant::fitq::kFITQ_T5>::kCentreRem; break;
    default: break;
  }

  const int nb_embd = n_embd / 128;
  const int nt = std::clamp(n_threads, 1, std::min((row_t_len + 31) / 32, 16));
  auto worker = [&](int t) {
    const int j_beg = (row_t_len * t) / nt;
    const int j_end = (row_t_len * (t + 1)) / nt;
    alignas(32) float tile[32][128];

    for (int j0 = j_beg; j0 < j_end; j0 += 32) {
      const int jn = std::min(32, j_end - j0);
      for (int b = 0; b < nb_embd; ++b) {
        for (int ii = 0; ii < 128; ++ii) {
          const float* srow = src_f32 + static_cast<size_t>(b * 128 + ii) * n_cpu + (row_t_begin + j0);
          for (int jj = 0; jj < jn; ++jj) {
            tile[jj][ii] = srow[jj];
          }
        }
        for (int jj = 0; jj < jn; ++jj) {
          vx::quant::fitq::rot128_fwd(tile[jj]);
          float amax = 0.0f;
          for (int k = 0; k < 128; ++k) amax = std::max(amax, std::fabs(tile[jj][k]));
          const float d = (amax > 1e-16f) ? (amax / 126.0f) : 0.0f;
          const float inv_d = (amax > 1e-16f) ? (126.0f / amax) : 0.0f;
          dst_T_d[static_cast<size_t>(j0 + jj) * nb_embd + b] = d;
          int8_t* qdst = dst_T_s8 + static_cast<size_t>(j0 + jj) * n_embd + static_cast<size_t>(b) * 128;
          for (int k = 0; k < 128; ++k) {
            const int q = static_cast<int>(std::lrintf(tile[jj][k] * inv_d + centre_rem));
            qdst[k] = static_cast<int8_t>(std::clamp(q, -127, 127));
          }
        }
      }
    }
  };

  if (nt == 1) {
    worker(0);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt - 1));
  for (int t = 1; t < nt; ++t) pool.emplace_back(worker, t);
  worker(0);
  for (auto& th : pool) th.join();
}

void dense_linear_cpu(uint32_t type, const uint8_t* weight, size_t rb,
                      int row_begin, int row_end, int ncols,
                      const float* x, int ldx, int M,
                      float* y, int ldy, bool accumulate,
                      bool exact_fp32, float scale2) {
  if (row_begin >= row_end || M <= 0) return;
#if defined(__AVX2__) || defined(_MSC_VER)
  if (host_has_avx2_fma() && vx::quant::fitq::is_fitq(static_cast<int>(type)) && (ncols % 128 == 0) && scale2 == 1.0f) {
    const int nb = ncols / 128;
    if (exact_fp32) {
      std::vector<float> x_rot(static_cast<size_t>(M) * ncols);
      std::vector<float> x_sum(static_cast<size_t>(M) * nb);
      fitq_prepare_x_fp32_avx2(x, ldx, M, ncols, x_rot.data(), x_sum.data());
      switch (type) {
        case vx::quant::fitq::kFITQ_T2:   fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T2>(weight, rb, row_begin, row_end, 0, ncols, x_rot.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T2P5: fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T2P5>(weight, rb, row_begin, row_end, 0, ncols, x_rot.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T3:   fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T3>(weight, rb, row_begin, row_end, 0, ncols, x_rot.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T3P5: fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T3P5>(weight, rb, row_begin, row_end, 0, ncols, x_rot.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T4:   fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T4>(weight, rb, row_begin, row_end, 0, ncols, x_rot.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T5:   fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T5>(weight, rb, row_begin, row_end, 0, ncols, x_rot.data(), x_sum.data(), M, y, ldy, accumulate); return;
        default: break;
      }
    } else {
      std::vector<int8_t> x_q8(static_cast<size_t>(M) * ncols);
      std::vector<float> x_d8(static_cast<size_t>(M) * nb);
      std::vector<float> x_sum(static_cast<size_t>(M) * nb);
      fitq_prepare_x_i8_avx2(x, ldx, M, ncols, x_q8.data(), x_d8.data(), x_sum.data());
      switch (type) {
        case vx::quant::fitq::kFITQ_T2:   fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T2>(weight, rb, row_begin, row_end, 0, ncols, x_q8.data(), x_d8.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T2P5: fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T2P5>(weight, rb, row_begin, row_end, 0, ncols, x_q8.data(), x_d8.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T3:   fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T3>(weight, rb, row_begin, row_end, 0, ncols, x_q8.data(), x_d8.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T3P5: fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T3P5>(weight, rb, row_begin, row_end, 0, ncols, x_q8.data(), x_d8.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T4:   fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T4>(weight, rb, row_begin, row_end, 0, ncols, x_q8.data(), x_d8.data(), x_sum.data(), M, y, ldy, accumulate); return;
        case vx::quant::fitq::kFITQ_T5:   fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T5>(weight, rb, row_begin, row_end, 0, ncols, x_q8.data(), x_d8.data(), x_sum.data(), M, y, ldy, accumulate); return;
        default: break;
      }
    }
  }
#endif
  generic_linear_range_scalar(type, weight, rb, row_begin, row_end, 0, ncols, x, ldx, M, y, ldy, accumulate, scale2);
}

CpuFfnPool::CpuFfnPool(int num_threads, const std::vector<int>& active_numa_nodes, bool exact_fp32)
    : exact_fp32_(exact_fp32) {
  use_avx2_ = host_has_avx2_fma();
  const auto ci = vx::platform::cpu_info();
  const auto mi = vx::platform::memory_info();

  // 1. Determine memory-controller DRAM NUMA nodes for weight striping (e.g. Nodes {0, 2} on Threadripper 2970WX):
  if (!active_numa_nodes.empty()) {
    stripe_nodes_ = active_numa_nodes;
  } else {
    for (const auto& n : mi.nodes) {
      if (std::max(n.mem_total, n.mem_free) > (256ull * 1024 * 1024) && !n.cpus.empty()) {
        stripe_nodes_.push_back(n.id);
      }
    }
    if (stripe_nodes_.empty()) stripe_nodes_.push_back(-1);
  }

  std::unordered_set<int> dram_node_set;
  for (int nid : stripe_nodes_) {
    if (nid >= 0) dram_node_set.insert(nid);
  }

  // 2. Collect 1 logical processor per physical core:
  //    (a) DRAM-local physical cores (`stripe_cpus[s]`, used for bandwidth-bound M <= 2),
  //    (b) Additional compute-die physical cores (`extra_cpus`, e.g. Nodes {1, 3} on 2970WX -> woken at M >= 3
  //        where DFlash-2 SpecDecode is 100% AVX2 compute-bound, DOUBLING M=8..32 throughput to 24 physical cores!).
  std::vector<std::vector<vx::platform::LogicalCpu>> stripe_cpus(stripe_nodes_.size());
  std::vector<vx::platform::LogicalCpu> extra_cpus;
  std::unordered_set<int> seen_cores;
  for (size_t s = 0; s < stripe_nodes_.size(); ++s) {
    const int target_node = stripe_nodes_[s];
    for (const auto& lc : ci.cpus) {
      if (lc.kind == vx::platform::CoreKind::Efficiency) continue;
      if (target_node >= 0 && lc.numa_node != target_node) continue;
      const int core_key = (lc.core >= 0) ? (lc.package * 65536 + lc.core) : lc.id;
      if (seen_cores.insert(core_key).second) {
        stripe_cpus[s].push_back(lc);
      }
    }
  }
  if (!dram_node_set.empty()) {
    for (const auto& lc : ci.cpus) {
      if (lc.kind == vx::platform::CoreKind::Efficiency) continue;
      if (dram_node_set.count(lc.numa_node) != 0) continue;
      const int core_key = (lc.core >= 0) ? (lc.package * 65536 + lc.core) : lc.id;
      if (seen_cores.insert(core_key).second) {
        extra_cpus.push_back(lc);
      }
    }
  }

  int total_local_cores = 0;
  for (const auto& v : stripe_cpus) total_local_cores += static_cast<int>(v.size());
  const int total_all_cores = total_local_cores + static_cast<int>(extra_cpus.size());

  const bool auto_threads = (num_threads <= 0);
  if (auto_threads) {
    if (total_all_cores > 0) {
      num_threads_ = total_all_cores;
      local_threads_ = (total_local_cores > 0) ? total_local_cores : num_threads_;
    } else {
      num_threads_ = std::max(1, ci.physical_cores > 1 ? (ci.physical_cores - 1) : 1);
      local_threads_ = num_threads_;
    }
  } else {
    num_threads_ = std::max(1, num_threads);
    local_threads_ = (total_local_cores > 0) ? std::min(num_threads_, total_local_cores) : num_threads_;
  }
  active_threads_ = local_threads_;

  // Guarantee every NUMA stripe has at least one local worker thread; on
  // high-NUMA servers (e.g. 8-NUMA dual-socket EPYC) with explicit low thread
  // count (`--threads 4`), keeping > local_threads_ stripes leaves tail stripes
  // with 0 workers and silently drops their FFN neurons.
  if (static_cast<int>(stripe_nodes_.size()) > local_threads_) {
    stripe_nodes_.resize(static_cast<size_t>(std::max(1, local_threads_)));
    stripe_cpus.resize(stripe_nodes_.size());
  }

  // 3. Assign workers `0 .. local_threads_-1` round-robin to DRAM stripes, then workers `local_threads_ .. num_threads_-1`
  //    from compute-only dies round-robin across stripes (contiguous ranks in BOTH `local_threads_` and `num_threads_` modes!).
  std::vector<vx::platform::LogicalCpu> pin_targets(static_cast<size_t>(num_threads_));
  std::vector<bool> has_pin(static_cast<size_t>(num_threads_), false);
  thread_stripe_.resize(static_cast<size_t>(num_threads_), 0);
  thread_rank_in_stripe_.resize(static_cast<size_t>(num_threads_), 0);
  stripe_thread_count_.assign(stripe_nodes_.size(), 0);
  stripe_local_count_.assign(stripe_nodes_.size(), 0);

  const int n_stripes = static_cast<int>(stripe_nodes_.size());
  for (int t = 0; t < local_threads_; ++t) {
    const int s = t % n_stripes;
    const int rank = stripe_thread_count_[static_cast<size_t>(s)]++;
    stripe_local_count_[static_cast<size_t>(s)]++;
    thread_stripe_[static_cast<size_t>(t)] = s;
    thread_rank_in_stripe_[static_cast<size_t>(t)] = rank;
    if (!stripe_cpus[static_cast<size_t>(s)].empty()) {
      pin_targets[static_cast<size_t>(t)] =
          stripe_cpus[static_cast<size_t>(s)][static_cast<size_t>(rank) % stripe_cpus[static_cast<size_t>(s)].size()];
      has_pin[static_cast<size_t>(t)] = true;
    }
  }
  for (int t = local_threads_; t < num_threads_; ++t) {
    const int ei = t - local_threads_;
    int s = ei % n_stripes;
    if (!extra_cpus.empty()) {
      const auto& ec = extra_cpus[static_cast<size_t>(ei) % extra_cpus.size()];
      // Pair adjacent NUMA compute die to closest DRAM die (e.g. Node 1 -> Stripe 0 [Node 0], Node 3 -> Stripe 1 [Node 2]):
      if (ec.numa_node >= 0 && n_stripes > 1) {
        int best_s = s;
        int best_dist = 1000000;
        for (int cs = 0; cs < n_stripes; ++cs) {
          const int d = std::abs(ec.numa_node - stripe_nodes_[static_cast<size_t>(cs)]);
          if (d < best_dist || (d == best_dist && stripe_thread_count_[static_cast<size_t>(cs)] < stripe_thread_count_[static_cast<size_t>(best_s)])) {
            best_dist = d;
            best_s = cs;
          }
        }
        s = best_s;
      }
      pin_targets[static_cast<size_t>(t)] = ec;
      has_pin[static_cast<size_t>(t)] = true;
    }
    const int rank = stripe_thread_count_[static_cast<size_t>(s)]++;
    thread_stripe_[static_cast<size_t>(t)] = s;
    thread_rank_in_stripe_[static_cast<size_t>(t)] = rank;
  }

  workers_.reserve(static_cast<size_t>(num_threads_));
  for (int t = 0; t < num_threads_; ++t) {
    const auto cpu = pin_targets[static_cast<size_t>(t)];
    const bool do_pin = has_pin[static_cast<size_t>(t)] && (num_threads_ <= std::max(1, total_all_cores));
    workers_.emplace_back([this, t, cpu, do_pin]() {
      // Exact 1:1 physical-core pinning prevents Windows scheduler from double-booking two workers onto SMT siblings!
      if (do_pin) (void)vx::platform::pin_current_thread(cpu);
      worker_loop(t);
    });
  }
}

CpuFfnPool::~CpuFfnPool() {
  wait();
  stop_.store(true, std::memory_order_seq_cst);
  {
    std::lock_guard<std::mutex> lk(mu_);
    cv_start_.notify_all();
  }
  for (auto& th : workers_) {
    if (th.joinable()) th.join();
  }
}

void CpuFfnPool::launch_async(model::ActKind act, const CpuFfnSlice& slice,
                              const float* x_in, int ldx, int M,
                              float* y_out, int ldy) {
  wait();
  if (slice.n_cpu <= 0 || M <= 0) {
    for (int r = 0; r < M; ++r) {
      std::memset(y_out + static_cast<size_t>(r) * ldy, 0, static_cast<size_t>(slice.n_embd) * sizeof(float));
    }
    return;
  }

  job_act_ = act;
  job_slice_ = slice;
  job_x_ = x_in;
  job_ldx_ = ldx;
  job_M_ = M;
  job_y_ = y_out;
  job_ldy_ = ldy;

  const uint32_t g_type = slice.gate_type ? slice.gate_type : slice.type;
  const uint32_t u_type = slice.up_type ? slice.up_type : slice.type;
  const uint32_t d_type = slice.down_type ? slice.down_type : slice.type;
  const bool homog_fitq = slice.has_gate && (g_type == slice.type) && (u_type == slice.type) && (d_type == slice.type) &&
                          (slice.b_gate == nullptr) && (slice.b_up == nullptr);
  const bool fitq_avx2_ok = use_avx2_ && homog_fitq && vx::quant::fitq::is_fitq(static_cast<int>(slice.type)) &&
                            ((slice.n_embd % 128) == 0) && ((slice.n_cpu % 128) == 0);
  const bool has_down_T = (slice.num_stripes > 0 && slice.stripes &&
                           (slice.stripes[0].down_transposed != nullptr || slice.stripes[0].down_T_s8 != nullptr));
  const bool has_down_s8 = (slice.num_stripes > 0 && slice.stripes && slice.stripes[0].down_s8 != nullptr);
  job_sparse_mode_ = (fitq_avx2_ok &&
                      slice.gate_act_in != nullptr && has_down_T && (M <= 2 || !has_down_s8));
  job_gate_thr_ = 0.0f;
  job_gate_thr_per_m_.clear();

  if (slice.gate_act_in != nullptr && slice.skip_ratio > 0.0f && fitq_avx2_ok) {
    // Compute strict PER-TOKEN `skip_ratio` quantile (`job_gate_thr_per_m_[m]`) so EVERY token in an `M = 16`
    // speculative window retains its exact `1 - skip_ratio` (40%) active neurons with 100% M=1 vs M=16 invariance!
    const float sr = std::clamp(slice.skip_ratio, 0.0f, 0.90f);
    const int step = (slice.n_cpu > 1024) ? 4 : 1;
    job_gate_thr_per_m_.assign(static_cast<size_t>(M), 0.0f);
    gate_score_scratch_.reserve(static_cast<size_t>((slice.n_cpu + step - 1) / step));
    for (int m = 0; m < M; ++m) {
      gate_score_scratch_.clear();
      const float* gm = slice.gate_act_in + static_cast<size_t>(m) * slice.n_cpu;
      for (int j = 0; j < slice.n_cpu; j += step) {
        gate_score_scratch_.push_back(std::fabs(gm[j]));
      }
      if (!gate_score_scratch_.empty()) {
        const size_t kth = std::min(gate_score_scratch_.size() - 1,
                                    static_cast<size_t>(sr * static_cast<float>(gate_score_scratch_.size())));
        std::nth_element(gate_score_scratch_.begin(),
                         gate_score_scratch_.begin() + static_cast<std::ptrdiff_t>(kth),
                         gate_score_scratch_.end());
        job_gate_thr_per_m_[static_cast<size_t>(m)] = gate_score_scratch_[kth];
      }
    }
    job_gate_thr_ = job_gate_thr_per_m_[0];
  }

  // Dynamic core scaling: DRAM-local cores for bandwidth-bound `M <= 2`, ALL physical cores (24C on 2970WX!) for
  // compute-bound speculative batches (`M >= 3`)!
  active_threads_ = (M >= 3 && !job_sparse_mode_ && num_threads_ > local_threads_) ? num_threads_ : local_threads_;
  job_parallel_p1_quant_ = false;
  job_has_x_sum_ = true;

  if (job_sparse_mode_) {
    sparse_y_rot_.resize(static_cast<size_t>(active_threads_) * M * slice.n_embd);
  } else {
    h_mid_.resize(static_cast<size_t>(M) * slice.n_cpu);
  }

#if defined(__AVX2__) || defined(_MSC_VER)
  if (fitq_avx2_ok) {
    const int nb_x = slice.n_embd / 128;
    const int nb_h = slice.n_cpu / 128;
    if (exact_fp32_) {
      x_sum_.resize(static_cast<size_t>(M) * nb_x);
      x_rot_.resize(static_cast<size_t>(M) * slice.n_embd);
      if (!job_sparse_mode_) {
        h_rot_.resize(static_cast<size_t>(M) * slice.n_cpu);
        h_sum_.resize(static_cast<size_t>(M) * nb_h);
      }
      fitq_prepare_x_fp32_avx2(x_in, ldx, M, slice.n_embd, x_rot_.data(), x_sum_.data());
    } else {
      x_q8_.resize(static_cast<size_t>(M) * slice.n_embd);
      x_d8_.resize(static_cast<size_t>(M) * nb_x);
      x_qsum_.resize(static_cast<size_t>(M) * nb_x);
      x_sum_.resize(static_cast<size_t>(M) * nb_x);
      if (!job_sparse_mode_) {
        h_q8_.resize(static_cast<size_t>(M) * slice.n_cpu);
        h_d8_.resize(static_cast<size_t>(M) * nb_h);
        h_qsum_.resize(static_cast<size_t>(M) * nb_h);
        h_sum_.resize(static_cast<size_t>(M) * nb_h);
        job_parallel_p1_quant_ = true;
      }
      if (slice.prequant_x != nullptr) {
        // Zero-FWHT GPU pre-quantized path (`< 10 us` AVX2 copy into L2 cache, 0.00 ms CPU Phase-0 quant!)
        fitq_unpack_gpu_prequant_avx2(slice.prequant_x, M, slice.n_embd,
                                      x_q8_.data(), x_d8_.data(), x_qsum_.data(), x_sum_.data());
        job_has_x_sum_ = false;
      } else {
        fitq_prepare_x_i8_avx2(x_in, ldx, M, slice.n_embd, x_q8_.data(), x_d8_.data(), x_sum_.data(), x_qsum_.data());
      }
    }
  }
#endif

  p1_done_.store(0, std::memory_order_relaxed);
  q_done_.store(0, std::memory_order_relaxed);
  p2_done_.store(0, std::memory_order_relaxed);
  busy_flag_.store(true, std::memory_order_release);
  epoch_.fetch_add(1, std::memory_order_seq_cst);
  if (parked_workers_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard<std::mutex> lk(mu_);
    cv_start_.notify_all();
  }
}

void CpuFfnPool::wait() {
  if (!busy_flag_.load(std::memory_order_acquire)) return;
  for (int spin = 0; spin < 400000; ++spin) {
    if (!busy_flag_.load(std::memory_order_acquire)) return;
    cpu_spin_pause();
  }
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [this] { return !busy_flag_.load(std::memory_order_acquire); });
}

void CpuFfnPool::compute_sync(model::ActKind act, const CpuFfnSlice& slice,
                              const float* x_in, int ldx, int M,
                              float* y_out, int ldy) {
  launch_async(act, slice, x_in, ldx, M, y_out, ldy);
  wait();
}

void CpuFfnPool::run_phase1_worker(int tid) {
  const uint8_t* gate_ptr = nullptr;
  const uint8_t* up_ptr = nullptr;
#if defined(__AVX2__) || defined(_MSC_VER)
  const int8_t* gate_s8 = nullptr;
  const float* gate_d = nullptr;
  const int8_t* up_s8 = nullptr;
  const float* up_d = nullptr;
#endif
  int local_r0 = 0, local_r1 = 0, global_off = 0;

  if (job_slice_.num_stripes > 0 && job_slice_.stripes) {
    const int s = thread_stripe_[static_cast<size_t>(tid)] % job_slice_.num_stripes;
    const int rank = thread_rank_in_stripe_[static_cast<size_t>(tid)];
    const int cnt = std::max(1, (active_threads_ == local_threads_) ? stripe_local_count_[static_cast<size_t>(s)]
                                                                    : stripe_thread_count_[static_cast<size_t>(s)]);
    const auto& st = job_slice_.stripes[s];
    const int len = st.p1_r1 - st.p1_r0;
    local_r0 = (len * rank) / cnt;
    local_r1 = (len * (rank + 1)) / cnt;
    global_off = st.p1_r0;
    gate_ptr = st.gate;
    up_ptr = st.up;
#if defined(__AVX2__) || defined(_MSC_VER)
    gate_s8 = st.gate_s8;
    gate_d = st.gate_d;
    up_s8 = st.up_s8;
    up_d = st.up_d;
#endif
  } else {
    local_r0 = (job_slice_.n_cpu * tid) / active_threads_;
    local_r1 = (job_slice_.n_cpu * (tid + 1)) / active_threads_;
    global_off = 0;
    gate_ptr = job_slice_.gate;
    up_ptr = job_slice_.up;
  }

  if (local_r0 >= local_r1) return;

  const uint32_t g_type = job_slice_.gate_type ? job_slice_.gate_type : job_slice_.type;
  const uint32_t u_type = job_slice_.up_type ? job_slice_.up_type : job_slice_.type;
  const size_t rb_g = job_slice_.rb_gate ? job_slice_.rb_gate : job_slice_.rb_gu;
  const size_t rb_u = job_slice_.rb_up ? job_slice_.rb_up : job_slice_.rb_gu;
#if defined(__AVX2__) || defined(_MSC_VER)
  const uint32_t d_type = job_slice_.down_type ? job_slice_.down_type : job_slice_.type;
  const bool homog_fitq = job_slice_.has_gate && (g_type == job_slice_.type) && (u_type == job_slice_.type) &&
                          (d_type == job_slice_.type) && !job_slice_.b_gate && !job_slice_.b_up &&
                          job_slice_.gate_scale2 == 1.0f && job_slice_.up_scale2 == 1.0f && job_slice_.down_scale2 == 1.0f;
  if (use_avx2_ && homog_fitq && vx::quant::fitq::is_fitq(static_cast<int>(job_slice_.type)) &&
      ((job_slice_.n_embd % 128) == 0) && ((job_slice_.n_cpu % 128) == 0)) {
    const int8_t* xq = exact_fp32_ ? nullptr : x_q8_.data();
    const float* xd = exact_fp32_ ? nullptr : x_d8_.data();
    const int32_t* xqs = exact_fp32_ ? nullptr : x_qsum_.data();
    const float* xr = exact_fp32_ ? x_rot_.data() : nullptr;
    // Packed FITQ path (`!up_s8`) has no `x_qsum` parameter and always requires `x_sum_`
    // (which `fitq_unpack_gpu_prequant_avx2` already populates as `scale * sum_a`).
    const float* xs = (exact_fp32_ || job_has_x_sum_ || !up_s8) ? x_sum_.data() : nullptr;
    const float* thr_ptr = job_gate_thr_per_m_.empty() ? nullptr : job_gate_thr_per_m_.data();
    switch (job_slice_.type) {
      case vx::quant::fitq::kFITQ_T2:
        fitq_gu_range_avx2<vx::quant::fitq::kFITQ_T2>(job_act_, gate_ptr, up_ptr, gate_s8, gate_d, up_s8, up_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, global_off, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, xs, xqs, job_M_, h_mid_.data(), job_slice_.n_cpu);
        return;
      case vx::quant::fitq::kFITQ_T2P5:
        fitq_gu_range_avx2<vx::quant::fitq::kFITQ_T2P5>(job_act_, gate_ptr, up_ptr, gate_s8, gate_d, up_s8, up_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, global_off, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, xs, xqs, job_M_, h_mid_.data(), job_slice_.n_cpu);
        return;
      case vx::quant::fitq::kFITQ_T3:
        fitq_gu_range_avx2<vx::quant::fitq::kFITQ_T3>(job_act_, gate_ptr, up_ptr, gate_s8, gate_d, up_s8, up_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, global_off, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, xs, xqs, job_M_, h_mid_.data(), job_slice_.n_cpu);
        return;
      case vx::quant::fitq::kFITQ_T3P5:
        fitq_gu_range_avx2<vx::quant::fitq::kFITQ_T3P5>(job_act_, gate_ptr, up_ptr, gate_s8, gate_d, up_s8, up_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, global_off, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, xs, xqs, job_M_, h_mid_.data(), job_slice_.n_cpu);
        return;
      case vx::quant::fitq::kFITQ_T4:
        fitq_gu_range_avx2<vx::quant::fitq::kFITQ_T4>(job_act_, gate_ptr, up_ptr, gate_s8, gate_d, up_s8, up_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, global_off, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, xs, xqs, job_M_, h_mid_.data(), job_slice_.n_cpu);
        return;
      case vx::quant::fitq::kFITQ_T5:
        fitq_gu_range_avx2<vx::quant::fitq::kFITQ_T5>(job_act_, gate_ptr, up_ptr, gate_s8, gate_d, up_s8, up_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, global_off, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, xs, xqs, job_M_, h_mid_.data(), job_slice_.n_cpu);
        return;
      default: break;
    }
  }
#endif
  std::vector<float> wg(static_cast<size_t>(job_slice_.n_embd));
  std::vector<float> wu(static_cast<size_t>(job_slice_.n_embd));
  for (int i = local_r0; i < local_r1; ++i) {
    if (job_slice_.has_gate && !job_slice_.gate_act_in && gate_ptr) {
      vx::quant::dequant_row_scaled(g_type, gate_ptr + static_cast<size_t>(i) * rb_g,
                                    job_slice_.n_embd, job_slice_.gate_scale2, wg.data());
    }
    vx::quant::dequant_row_scaled(u_type, up_ptr + static_cast<size_t>(i) * rb_u,
                                  job_slice_.n_embd, job_slice_.up_scale2, wu.data());
    const int g_idx = global_off + i;
    const float bg = job_slice_.b_gate ? job_slice_.b_gate[g_idx] : 0.0f;
    const float bu = job_slice_.b_up ? job_slice_.b_up[g_idx] : 0.0f;
    for (int r = 0; r < job_M_; ++r) {
      const float* xr = job_x_ + static_cast<size_t>(r) * job_ldx_;
      double dg = 0.0, du = 0.0;
      for (int k = 0; k < job_slice_.n_embd; ++k) {
        if (job_slice_.has_gate && !job_slice_.gate_act_in) dg += static_cast<double>(wg[k]) * xr[k];
        du += static_cast<double>(wu[k]) * xr[k];
      }
      const float u_val = static_cast<float>(du) + bu;
      if (!job_slice_.has_gate) {
        h_mid_[static_cast<size_t>(r) * job_slice_.n_cpu + g_idx] = apply_act(job_act_, u_val);
      } else if (job_slice_.gate_act_in) {
        h_mid_[static_cast<size_t>(r) * job_slice_.n_cpu + g_idx] =
            job_slice_.gate_act_in[static_cast<size_t>(r) * job_slice_.n_cpu + g_idx] * u_val;
      } else {
        h_mid_[static_cast<size_t>(r) * job_slice_.n_cpu + g_idx] =
            apply_glu_gate(job_act_, static_cast<float>(dg) + bg, u_val);
      }
    }
  }
}

void CpuFfnPool::run_phase2_worker(int tid) {
  const uint8_t* down_ptr = nullptr;
#if defined(__AVX2__) || defined(_MSC_VER)
  const int8_t* down_s8 = nullptr;
  const float* down_d = nullptr;
#endif
  int local_r0 = 0, local_r1 = 0, y_off = 0;

  if (job_slice_.num_stripes > 0 && job_slice_.stripes) {
    const int s = thread_stripe_[static_cast<size_t>(tid)] % job_slice_.num_stripes;
    const int rank = thread_rank_in_stripe_[static_cast<size_t>(tid)];
    const int cnt = std::max(1, (active_threads_ == local_threads_) ? stripe_local_count_[static_cast<size_t>(s)]
                                                                    : stripe_thread_count_[static_cast<size_t>(s)]);
    const auto& st = job_slice_.stripes[s];
    const int len = st.p2_r1 - st.p2_r0;
    local_r0 = (len * rank) / cnt;
    local_r1 = (len * (rank + 1)) / cnt;
    y_off = st.p2_r0;
    down_ptr = st.down;
#if defined(__AVX2__) || defined(_MSC_VER)
    down_s8 = st.down_s8;
    down_d = st.down_d;
#endif
  } else {
    local_r0 = (job_slice_.n_embd * tid) / active_threads_;
    local_r1 = (job_slice_.n_embd * (tid + 1)) / active_threads_;
    y_off = 0;
    down_ptr = job_slice_.down;
  }

  if (local_r0 >= local_r1) return;

  const uint32_t d_type = job_slice_.down_type ? job_slice_.down_type : job_slice_.type;
#if defined(__AVX2__) || defined(_MSC_VER)
  const uint32_t g_type = job_slice_.gate_type ? job_slice_.gate_type : job_slice_.type;
  const uint32_t u_type = job_slice_.up_type ? job_slice_.up_type : job_slice_.type;
  const bool homog_fitq = job_slice_.has_gate && (g_type == job_slice_.type) && (u_type == job_slice_.type) &&
                          (d_type == job_slice_.type) && !job_slice_.b_gate && !job_slice_.b_up &&
                          job_slice_.gate_scale2 == 1.0f && job_slice_.up_scale2 == 1.0f && job_slice_.down_scale2 == 1.0f;
  if (use_avx2_ && homog_fitq && vx::quant::fitq::is_fitq(static_cast<int>(job_slice_.type)) &&
      ((job_slice_.n_embd % 128) == 0) && ((job_slice_.n_cpu % 128) == 0)) {
    if (!exact_fp32_ && down_s8) {
      switch (job_slice_.type) {
        case vx::quant::fitq::kFITQ_T2:   unpacked_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T2>(down_s8, down_d, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), h_qsum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T2P5: unpacked_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T2P5>(down_s8, down_d, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), h_qsum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T3:   unpacked_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T3>(down_s8, down_d, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), h_qsum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T3P5: unpacked_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T3P5>(down_s8, down_d, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), h_qsum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T4:   unpacked_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T4>(down_s8, down_d, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), h_qsum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T5:   unpacked_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T5>(down_s8, down_d, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), h_qsum_.data(), job_M_, job_y_, job_ldy_, false); return;
        default: break;
      }
    } else if (exact_fp32_) {
      switch (job_slice_.type) {
        case vx::quant::fitq::kFITQ_T2:   fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T2>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_rot_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T2P5: fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T2P5>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_rot_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T3:   fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T3>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_rot_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T3P5: fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T3P5>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_rot_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T4:   fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T4>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_rot_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T5:   fitq_linear_range_fp32_avx2<vx::quant::fitq::kFITQ_T5>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_rot_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        default: break;
      }
    } else {
      switch (job_slice_.type) {
        case vx::quant::fitq::kFITQ_T2:   fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T2>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T2P5: fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T2P5>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T3:   fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T3>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T3P5: fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T3P5>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T4:   fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T4>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        case vx::quant::fitq::kFITQ_T5:   fitq_linear_range_i8_avx2<vx::quant::fitq::kFITQ_T5>(down_ptr, job_slice_.rb_down, local_r0, local_r1, y_off, job_slice_.n_cpu, h_q8_.data(), h_d8_.data(), h_sum_.data(), job_M_, job_y_, job_ldy_, false); return;
        default: break;
      }
    }
  }
#endif
  generic_linear_range_scalar(d_type, down_ptr, job_slice_.rb_down,
                              local_r0, local_r1, y_off, job_slice_.n_cpu, h_mid_.data(), job_slice_.n_cpu,
                              job_M_, job_y_, job_ldy_, false, job_slice_.down_scale2);
}

void CpuFfnPool::run_sparse_geglu_worker(int tid) {
#if defined(__AVX2__) || defined(_MSC_VER)
  const int s = thread_stripe_[static_cast<size_t>(tid)] % job_slice_.num_stripes;
  const int rank = thread_rank_in_stripe_[static_cast<size_t>(tid)];
  const int cnt = std::max(1, (active_threads_ == local_threads_) ? stripe_local_count_[static_cast<size_t>(s)]
                                                                  : stripe_thread_count_[static_cast<size_t>(s)]);
  const auto& st = job_slice_.stripes[s];
  const int len = st.p1_r1 - st.p1_r0;
  const int local_r0 = (len * rank) / cnt;
  const int local_r1 = (len * (rank + 1)) / cnt;
  float* y_rot_t = sparse_y_rot_.data() + static_cast<size_t>(tid) * job_M_ * job_slice_.n_embd;

  if (local_r0 >= local_r1) {
    std::memset(y_rot_t, 0, static_cast<size_t>(job_M_) * job_slice_.n_embd * sizeof(float));
    return;
  }

  const int8_t* xq = exact_fp32_ ? nullptr : x_q8_.data();
  const float* xd = exact_fp32_ ? nullptr : x_d8_.data();
  const float* xr = exact_fp32_ ? x_rot_.data() : nullptr;

  const float* thr_ptr = job_gate_thr_per_m_.empty() ? nullptr : job_gate_thr_per_m_.data();
  switch (job_slice_.type) {
    case vx::quant::fitq::kFITQ_T2:
      fitq_sparse_geglu_range_avx2<vx::quant::fitq::kFITQ_T2>(st.up, st.down_transposed, st.up_s8, st.up_d, st.down_T_s8, st.down_T_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, st.p1_r0, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, x_sum_.data(), job_M_, y_rot_t);
      return;
    case vx::quant::fitq::kFITQ_T2P5:
      fitq_sparse_geglu_range_avx2<vx::quant::fitq::kFITQ_T2P5>(st.up, st.down_transposed, st.up_s8, st.up_d, st.down_T_s8, st.down_T_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, st.p1_r0, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, x_sum_.data(), job_M_, y_rot_t);
      return;
    case vx::quant::fitq::kFITQ_T3:
      fitq_sparse_geglu_range_avx2<vx::quant::fitq::kFITQ_T3>(st.up, st.down_transposed, st.up_s8, st.up_d, st.down_T_s8, st.down_T_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, st.p1_r0, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, x_sum_.data(), job_M_, y_rot_t);
      return;
    case vx::quant::fitq::kFITQ_T3P5:
      fitq_sparse_geglu_range_avx2<vx::quant::fitq::kFITQ_T3P5>(st.up, st.down_transposed, st.up_s8, st.up_d, st.down_T_s8, st.down_T_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, st.p1_r0, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, x_sum_.data(), job_M_, y_rot_t);
      return;
    case vx::quant::fitq::kFITQ_T4:
      fitq_sparse_geglu_range_avx2<vx::quant::fitq::kFITQ_T4>(st.up, st.down_transposed, st.up_s8, st.up_d, st.down_T_s8, st.down_T_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, st.p1_r0, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, x_sum_.data(), job_M_, y_rot_t);
      return;
    case vx::quant::fitq::kFITQ_T5:
      fitq_sparse_geglu_range_avx2<vx::quant::fitq::kFITQ_T5>(st.up, st.down_transposed, st.up_s8, st.up_d, st.down_T_s8, st.down_T_d, job_slice_.rb_gu, job_slice_.n_embd, local_r0, local_r1, st.p1_r0, job_slice_.gate_act_in, job_slice_.n_cpu, thr_ptr, exact_fp32_, xq, xd, xr, x_sum_.data(), job_M_, y_rot_t);
      return;
    default: break;
  }
#else
  (void)tid;
#endif
}

void CpuFfnPool::worker_loop(int tid) {
  uint64_t seen_epoch = 0;
  while (true) {
    // 1. Hybrid ~80 ns Spin-Then-Park Doorbell (`seq_cst` Dekker protocol):
    bool woke = false;
    for (int spin = 0; spin < 250000; ++spin) {
      if (stop_.load(std::memory_order_acquire)) return;
      const uint64_t cur = epoch_.load(std::memory_order_acquire);
      if (cur != seen_epoch) {
        seen_epoch = cur;
        woke = true;
        break;
      }
      cpu_spin_pause();
    }
    if (!woke) {
      parked_workers_.fetch_add(1, std::memory_order_seq_cst);
      if (!stop_.load(std::memory_order_seq_cst) &&
          epoch_.load(std::memory_order_seq_cst) == seen_epoch) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&] {
          return stop_.load(std::memory_order_acquire) ||
                 epoch_.load(std::memory_order_acquire) != seen_epoch;
        });
      }
      parked_workers_.fetch_sub(1, std::memory_order_relaxed);
      if (stop_.load(std::memory_order_acquire)) return;
      seen_epoch = epoch_.load(std::memory_order_acquire);
    }
    if (stop_.load(std::memory_order_acquire)) return;

    const uint64_t target_p2 = seen_epoch;
    const int n_act = active_threads_;
    if (tid >= n_act) {
      // Extra compute-die core sleeping cleanly during bandwidth-bound `M <= 2` steps.
      continue;
    }

    if (job_sparse_mode_) {
      // Sparse GeGLU single-pass `[W_up | W_down^T]` + parallel single `rot128_inv` reduction!
      run_sparse_geglu_worker(tid);
      if (p1_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_act) {
        p2_epoch_.store(target_p2, std::memory_order_release);
      } else {
        while (p2_epoch_.load(std::memory_order_acquire) < target_p2) {
          cpu_spin_pause();
        }
      }

      const int nb = job_slice_.n_embd / 128;
      const int b0 = (nb * tid) / n_act;
      const int b1 = (nb * (tid + 1)) / n_act;
      for (int m = 0; m < job_M_; ++m) {
        for (int b = b0; b < b1; ++b) {
          alignas(32) float blk128[128] = {};
          const size_t boff = static_cast<size_t>(m) * job_slice_.n_embd + static_cast<size_t>(b) * 128;
          for (int t = 0; t < n_act; ++t) {
            const float* src = sparse_y_rot_.data() + static_cast<size_t>(t) * job_M_ * job_slice_.n_embd + boff;
            for (int k = 0; k < 128; ++k) blk128[k] += src[k];
          }
          vx::quant::fitq::rot128_inv(blk128);
          std::memcpy(job_y_ + static_cast<size_t>(m) * job_ldy_ + static_cast<size_t>(b) * 128,
                      blk128, sizeof(blk128));
        }
      }
    } else {
      // Standard lossless 2-Phase NUMA-local FFN with PARALLEL Phase-1->2 Quantization across all `n_act` cores!
      run_phase1_worker(tid);
      if (job_parallel_p1_quant_) {
        if (p1_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_act) {
          q_epoch_.store(target_p2, std::memory_order_release);
        } else {
          while (q_epoch_.load(std::memory_order_acquire) < target_p2) {
            cpu_spin_pause();
          }
        }
#if defined(__AVX2__) || defined(_MSC_VER)
        const int tot_q = job_M_ * (job_slice_.n_cpu / 128);
        const int q0 = (tot_q * tid) / n_act;
        const int q1 = (tot_q * (tid + 1)) / n_act;
        if (q0 < q1) {
          fitq_prepare_x_i8_range_avx2(h_mid_.data(), job_slice_.n_cpu, job_M_, job_slice_.n_cpu,
                                       q0, q1, h_q8_.data(), h_d8_.data(), h_sum_.data(), h_qsum_.data());
        }
#endif
        if (q_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_act) {
          p2_epoch_.store(target_p2, std::memory_order_release);
        } else {
          while (p2_epoch_.load(std::memory_order_acquire) < target_p2) {
            cpu_spin_pause();
          }
        }
      } else {
        if (p1_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_act) {
#if defined(__AVX2__) || defined(_MSC_VER)
          const uint32_t g_type = job_slice_.gate_type ? job_slice_.gate_type : job_slice_.type;
          const uint32_t u_type = job_slice_.up_type ? job_slice_.up_type : job_slice_.type;
          const uint32_t d_type = job_slice_.down_type ? job_slice_.down_type : job_slice_.type;
          const bool homog_fitq = job_slice_.has_gate && (g_type == job_slice_.type) && (u_type == job_slice_.type) &&
                                  (d_type == job_slice_.type) && !job_slice_.b_gate && !job_slice_.b_up;
          if (use_avx2_ && homog_fitq && vx::quant::fitq::is_fitq(static_cast<int>(job_slice_.type)) &&
              ((job_slice_.n_embd % 128) == 0) && ((job_slice_.n_cpu % 128) == 0)) {
            if (exact_fp32_) {
              fitq_prepare_x_fp32_avx2(h_mid_.data(), job_slice_.n_cpu, job_M_, job_slice_.n_cpu,
                                       h_rot_.data(), h_sum_.data());
            } else {
              fitq_prepare_x_i8_avx2(h_mid_.data(), job_slice_.n_cpu, job_M_, job_slice_.n_cpu,
                                     h_q8_.data(), h_d8_.data(), h_sum_.data(), h_qsum_.data());
            }
          }
#endif
          p2_epoch_.store(target_p2, std::memory_order_release);
        } else {
          while (p2_epoch_.load(std::memory_order_acquire) < target_p2) {
            cpu_spin_pause();
          }
        }
      }

      run_phase2_worker(tid);
    }

    if (p2_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_act) {
      busy_flag_.store(false, std::memory_order_release);
      std::lock_guard<std::mutex> lk(mu_);
      cv_done_.notify_all();
    }
  }
}

}  // namespace axd::kern::cpu
