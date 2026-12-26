// High-performance AVX2 CPU MoE expert execution module for VoltaXceed's Mistral 5
// (NemoChonk-Nano-95B) S3 offload engine. See mistral5_cpu_moe.h.
#include "mistral5/mistral5_cpu_moe.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/error.h"
#include "mistral5/mistral5_env.h"
#include "platform/platform.h"
#include "quant/vtq.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define VX_M5_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define VX_M5_ARM64 1
#endif

#if defined(__linux__)
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace vx::mistral5 {
namespace {

inline void m5_cpu_pause() noexcept {
#if defined(VX_M5_X86)
  _mm_pause();
#elif defined(VX_M5_ARM64)
#if defined(_MSC_VER)
  __yield();
#else
  __asm__ __volatile__("yield" ::: "memory");
#endif
#endif
}

inline uint16_t rd16(const uint8_t* p) noexcept {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t rd32(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline float clamped_relu2_scalar(float x, float clamp_c) noexcept {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    const float y = clamp_c * std::tanh(x / clamp_c);
    return y * y;
  }
  return x * x;
}

// 64-byte aligned reusable buffer (zero heap allocations in steady-state execute()).
template <typename T>
class AlignedBuf {
 public:
  AlignedBuf() = default;
  ~AlignedBuf() { reset(); }

  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;

  void ensure(size_t count) {
    if (count <= cap_) return;
    reset();
    const size_t bytes = count * sizeof(T);
    ptr_ = static_cast<T*>(vx::platform::aligned_bytes(bytes, 64));
    cap_ = count;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  size_t capacity() const noexcept { return cap_; }

 private:
  void reset() noexcept {
    if (ptr_) {
      vx::platform::free_aligned_bytes(ptr_);
      ptr_ = nullptr;
    }
    cap_ = 0;
  }

  T* ptr_ = nullptr;
  size_t cap_ = 0;
};

// ============================================================================================================
// Portable Scalar VTQ 1.0 Fallback (exact parity with AVX2 path; used on non-AVX2 / ARM64 hosts)
// ============================================================================================================

inline bool vtq_prepare_block_i8_scalar(const float* src, int8_t* dst_q, float* dst_d, bool zero_q_if_zero) noexcept {
  bool any_nz = false;
  for (int i = 0; i < 128; ++i) {
    if (src[i] != 0.0f) {
      any_nz = true;
      break;
    }
  }
  if (!any_nz) {
    *dst_d = 0.0f;
    if (zero_q_if_zero) std::memset(dst_q, 0, 128);
    return false;
  }
  float tmp[128];
  std::memcpy(tmp, src, sizeof(tmp));
  vx::quant::vtq::rot128_2x64_fwd(tmp);
  float amax = 0.0f;
  for (int i = 0; i < 128; ++i) {
    const float a = std::fabs(tmp[i]);
    if (a > amax) amax = a;
  }
  const float d = (amax > 0.0f && std::isfinite(amax)) ? (amax / 127.0f) : 0.0f;
  *dst_d = d;
  if (d <= 0.0f) {
    if (zero_q_if_zero) std::memset(dst_q, 0, 128);
    return false;
  }
  const float inv = 1.0f / d;
  for (int st = 0; st < 4; ++st) {
    for (int q = 0; q < 4; ++q) {
      const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
      int8_t* dst = dst_q + (st * 4 + q) * 8;
      for (int k = 0; k < 8; ++k) {
        const long v = std::lrint(tmp[col + k] * inv);
        const int clamped = static_cast<int>(std::clamp<long>(v, -127L, 127L));
        dst[k] = static_cast<int8_t>(clamped);
      }
    }
  }
  return true;
}

inline bool vtq_prepare_block_f32_scalar(const float* src, float* dst_rot, bool zero_if_zero) noexcept {
  bool any_nz = false;
  for (int i = 0; i < 128; ++i) {
    if (src[i] != 0.0f) {
      any_nz = true;
      break;
    }
  }
  if (!any_nz) {
    if (zero_if_zero) std::memset(dst_rot, 0, 128 * sizeof(float));
    return false;
  }
  float tmp[128];
  std::memcpy(tmp, src, sizeof(tmp));
  vx::quant::vtq::rot128_2x64_fwd(tmp);
  for (int st = 0; st < 4; ++st) {
    for (int q = 0; q < 4; ++q) {
      const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
      std::memcpy(dst_rot + (st * 4 + q) * 8, tmp + col, 8 * sizeof(float));
    }
  }
  return true;
}

template <int VTYPE>
inline void vtq_decode_blk_ord_scalar(const uint8_t* blk, int8_t qs[128]) noexcept {
  const uint8_t* pay = blk + 2;
  for (int q = 0; q < 4; ++q) {
    uint32_t mw[8];
    vx::quant::vtq::decode_slice_canonical<VTYPE>(pay, q, mw);
    for (int st = 0; st < 4; ++st) {
      int8_t* dst = qs + (st * 4 + q) * 8;
      const uint32_t mlo = mw[2 * st];
      const uint32_t mhi = mw[2 * st + 1];
      for (int k = 0; k < 4; ++k) {
        dst[k]     = static_cast<int8_t>(static_cast<int>((mlo >> (8 * k)) & 0xFFu) - 128);
        dst[4 + k] = static_cast<int8_t>(static_cast<int>((mhi >> (8 * k)) & 0xFFu) - 128);
      }
    }
  }
}

template <int VTYPE>
void run_up_chunk_scalar(const CpuMoeTask& task,
                         int b_start, int b_end, int D_lat, int exp_ff, float clamp_c, bool use_i8,
                         const int32_t* cell_rows,
                         const int8_t* x_q_all, const float* x_d_all, const float* x_rot_all,
                         int8_t* h_q_task, float* h_d_task, float* h_rot_task, uint8_t* nz_task) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<VTYPE>::kBlockBytes;
  const int nb_lat = D_lat / 128;
  const int nb_ff = exp_ff / 128;
  const size_t row_bytes = static_cast<size_t>(nb_lat) * BB;
  const int nc = task.cell_end - task.cell_start;

  for (int b = b_start; b < b_end; ++b) {
    const int row0 = b * 128;
    uint8_t blk_any_nz = 0;
    for (int c0 = 0; c0 < nc; c0 += 4) {
      const int tn = std::min(4, nc - c0);
      float h_blk[4][128];
      int in_r[4] = {};
      for (int r = 0; r < tn; ++r) in_r[r] = cell_rows[task.cell_start + c0 + r];

      for (int m = 0; m < 128; ++m) {
        const uint8_t* row = task.up_raw + static_cast<size_t>(row0 + m) * row_bytes;
        if (use_i8) {
          float acc[4] = {};
          for (int kb = 0; kb < nb_lat; ++kb) {
            const uint8_t* blk = row + static_cast<size_t>(kb) * BB;
            const float d = 0.5f * vx::quant::vtq::f16_to_f32(rd16(blk));
            int8_t qs[128];
            vtq_decode_blk_ord_scalar<VTYPE>(blk, qs);
            for (int r = 0; r < tn; ++r) {
              const int8_t* xq = x_q_all + static_cast<size_t>(in_r[r]) * D_lat + static_cast<size_t>(kb) * 128;
              int32_t dot = 0;
              for (int k = 0; k < 128; ++k) dot += static_cast<int32_t>(qs[k]) * static_cast<int32_t>(xq[k]);
              acc[r] += d * (static_cast<float>(dot) * x_d_all[static_cast<size_t>(in_r[r]) * nb_lat + kb]);
            }
          }
          for (int r = 0; r < tn; ++r) h_blk[r][m] = acc[r];
        } else {
          double acc[4] = {};
          for (int kb = 0; kb < nb_lat; ++kb) {
            const uint8_t* blk = row + static_cast<size_t>(kb) * BB;
            const float d = 0.5f * vx::quant::vtq::f16_to_f32(rd16(blk));
            int8_t qs[128];
            vtq_decode_blk_ord_scalar<VTYPE>(blk, qs);
            for (int r = 0; r < tn; ++r) {
              const float* xr = x_rot_all + static_cast<size_t>(in_r[r]) * D_lat + static_cast<size_t>(kb) * 128;
              float dot = 0.0f;
              for (int k = 0; k < 128; ++k) dot += static_cast<float>(qs[k]) * xr[k];
              acc[r] += static_cast<double>(d * dot);
            }
          }
          for (int r = 0; r < tn; ++r) h_blk[r][m] = static_cast<float>(acc[r]);
        }
      }

      for (int r = 0; r < tn; ++r) {
        bool nz = false;
        for (int m = 0; m < 128; ++m) {
          const float v = clamped_relu2_scalar(h_blk[r][m], clamp_c);
          h_blk[r][m] = v;
          if (v != 0.0f) nz = true;
        }
        const size_t slot = static_cast<size_t>(c0 + r);
        if (task.w_dn_neuron_major) {
          float* dst_h = h_rot_task + slot * exp_ff + static_cast<size_t>(b) * 128;
          std::memcpy(dst_h, h_blk[r], 128 * sizeof(float));
          h_d_task[slot * nb_ff + b] = nz ? 1.0f : 0.0f;
          if (nz) blk_any_nz = 1;
        } else if (!nz) {
          h_d_task[slot * nb_ff + b] = 0.0f;
        } else if (use_i8) {
          if (vtq_prepare_block_i8_scalar(h_blk[r], h_q_task + slot * exp_ff + static_cast<size_t>(b) * 128,
                                          &h_d_task[slot * nb_ff + b], false)) {
            blk_any_nz = 1;
          }
        } else {
          if (vtq_prepare_block_f32_scalar(h_blk[r], h_rot_task + slot * exp_ff + static_cast<size_t>(b) * 128, false)) {
            h_d_task[slot * nb_ff + b] = 1.0f;
            blk_any_nz = 1;
          } else {
            h_d_task[slot * nb_ff + b] = 0.0f;
          }
        }
      }
    }
    nz_task[b] = blk_any_nz;
  }
}

template <int VTYPE>
void run_down_chunk_scalar(const CpuMoeTask& task, int cell_base,
                           int d0, int d1, int D_lat, int exp_ff, bool use_i8,
                           const float* cell_w,
                           const int8_t* h_q_task, const float* h_d_task, const float* h_rot_task,
                           const uint8_t* nz_task, float* cell_out) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<VTYPE>::kBlockBytes;
  const int nb_ff = exp_ff / 128;
  const size_t row_bytes = static_cast<size_t>(nb_ff) * BB;
  const int nc = task.cell_end - task.cell_start;

  int nz_idx_stack[128];
  uint8_t nz_rmask_stack[128];
  std::vector<int> nz_idx_heap;
  std::vector<uint8_t> nz_rmask_heap;
  int* nz_idx = nz_idx_stack;
  uint8_t* nz_rmask = nz_rmask_stack;
  if (nb_ff > 128) {
    nz_idx_heap.resize(static_cast<size_t>(nb_ff));
    nz_rmask_heap.resize(static_cast<size_t>(nb_ff));
    nz_idx = nz_idx_heap.data();
    nz_rmask = nz_rmask_heap.data();
  }

  for (int c0 = 0; c0 < nc; c0 += 4) {
    const int tn = std::min(4, nc - c0);
    int n_nz = 0;
    for (int b = 0; b < nb_ff; ++b) {
      if (!nz_task[b]) continue;
      uint8_t rm = 0;
      for (int r = 0; r < tn; ++r) {
        if (h_d_task[static_cast<size_t>(c0 + r) * nb_ff + b] > 0.0f) {
          rm |= static_cast<uint8_t>(1u << r);
        }
      }
      if (rm != 0) {
        nz_idx[n_nz] = b;
        nz_rmask[n_nz] = rm;
        ++n_nz;
      }
    }

    if (n_nz == 0) {
      const size_t span = static_cast<size_t>(d1 - d0) * sizeof(float);
      for (int r = 0; r < tn; ++r) {
        std::memset(cell_out + static_cast<size_t>(cell_base + c0 + r) * D_lat + d0, 0, span);
      }
      continue;
    }

    float w_c[4] = {};
    float* out_p[4] = {};
    for (int r = 0; r < tn; ++r) {
      w_c[r] = cell_w[task.cell_start + c0 + r];
      out_p[r] = cell_out + static_cast<size_t>(cell_base + c0 + r) * D_lat;
    }

    for (int i = d0; i < d1; ++i) {
      const uint8_t* row = task.down_raw + static_cast<size_t>(i) * row_bytes;
      if (use_i8) {
        float acc[4] = {};
        for (int k = 0; k < n_nz; ++k) {
          const int b = nz_idx[k];
          const uint8_t rm = nz_rmask[k];
          const uint8_t* blk = row + static_cast<size_t>(b) * BB;
          const float d = 0.5f * vx::quant::vtq::f16_to_f32(rd16(blk));
          int8_t qs[128];
          vtq_decode_blk_ord_scalar<VTYPE>(blk, qs);
          for (int r = 0; r < tn; ++r) {
            if (!(rm & (1u << r))) continue;
            const size_t slot = static_cast<size_t>(c0 + r);
            const int8_t* hq = h_q_task + slot * exp_ff + static_cast<size_t>(b) * 128;
            int32_t dot = 0;
            for (int e = 0; e < 128; ++e) dot += static_cast<int32_t>(qs[e]) * static_cast<int32_t>(hq[e]);
            acc[r] += d * (static_cast<float>(dot) * h_d_task[slot * nb_ff + b]);
          }
        }
        for (int r = 0; r < tn; ++r) out_p[r][i] = w_c[r] * acc[r];
      } else {
        double acc[4] = {};
        for (int k = 0; k < n_nz; ++k) {
          const int b = nz_idx[k];
          const uint8_t rm = nz_rmask[k];
          const uint8_t* blk = row + static_cast<size_t>(b) * BB;
          const float d = 0.5f * vx::quant::vtq::f16_to_f32(rd16(blk));
          int8_t qs[128];
          vtq_decode_blk_ord_scalar<VTYPE>(blk, qs);
          for (int r = 0; r < tn; ++r) {
            if (!(rm & (1u << r))) continue;
            const size_t slot = static_cast<size_t>(c0 + r);
            const float* hr = h_rot_task + slot * exp_ff + static_cast<size_t>(b) * 128;
            float dot = 0.0f;
            for (int e = 0; e < 128; ++e) dot += static_cast<float>(qs[e]) * hr[e];
            acc[r] += static_cast<double>(d * dot);
          }
        }
        for (int r = 0; r < tn; ++r) out_p[r][i] = w_c[r] * static_cast<float>(acc[r]);
      }
    }
  }
}

// Wave 6C-2: Neuron-Major VTQ_NM CPU sparse Down pass (skips every ReLU^2 zero neuron row across active cells,
// accumulates in R_64 rotated domain, and applies ONE rot128_2x64_inv per 128-dim output block!).
template <int VTYPE>
void run_down_chunk_nm_scalar(const CpuMoeTask& task, int cell_base,
                              int d0, int d1, int D_lat, int exp_ff,
                              const float* cell_w,
                              const float* h_d_task, const float* h_act_task,
                              const uint8_t* nz_task, float* cell_out) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<VTYPE>::kBlockBytes;
  const int nb_ff = exp_ff / 128;
  const int nb_out = D_lat / 128;
  const size_t nm_row_bytes = static_cast<size_t>(nb_out) * BB;
  const int nc = task.cell_end - task.cell_start;
  const int b_out0 = d0 / 128;
  const int b_out1 = d1 / 128;

  for (int c0 = 0; c0 < nc; c0 += 4) {
    const int tn = std::min(4, nc - c0);
    float w_c[4] = {};
    float* out_p[4] = {};
    for (int r = 0; r < tn; ++r) {
      w_c[r] = cell_w[task.cell_start + c0 + r];
      out_p[r] = cell_out + static_cast<size_t>(cell_base + c0 + r) * D_lat;
    }

    for (int bo = b_out0; bo < b_out1; ++bo) {
      float y_rot[4][128];
      for (int r = 0; r < tn; ++r) std::memset(y_rot[r], 0, 128 * sizeof(float));

      for (int b = 0; b < nb_ff; ++b) {
        if (!nz_task[b]) continue;
        uint8_t rm = 0;
        for (int r = 0; r < tn; ++r) {
          if (h_d_task[static_cast<size_t>(c0 + r) * nb_ff + b] > 0.0f) {
            rm |= static_cast<uint8_t>(1u << r);
          }
        }
        if (rm == 0) continue;

        const int n_base = b * 128;
        for (int m = 0; m < 128; ++m) {
          const int n = n_base + m;
          float a[4] = {};
          bool any_a = false;
          for (int r = 0; r < tn; ++r) {
            if (rm & (1u << r)) {
              const float v = h_act_task[static_cast<size_t>(c0 + r) * exp_ff + n];
              a[r] = v;
              if (v > 0.0f) any_a = true;
            }
          }
          if (!any_a) continue;

          float w_rot[128];
          const uint8_t* blk = task.down_raw + static_cast<size_t>(n) * nm_row_bytes + static_cast<size_t>(bo) * BB;
          vx::quant::vtq::decode_block_rot<VTYPE>(blk, w_rot);
          for (int r = 0; r < tn; ++r) {
            const float ar = a[r];
            if (ar > 0.0f) {
              float* yr = y_rot[r];
              for (int k = 0; k < 128; ++k) yr[k] += ar * w_rot[k];
            }
          }
        }
      }

      for (int r = 0; r < tn; ++r) {
        vx::quant::vtq::rot128_2x64_inv(y_rot[r]);
        const float wc = w_c[r];
        float* dst = out_p[r] + static_cast<size_t>(bo) * 128;
        for (int k = 0; k < 128; ++k) dst[k] = wc * y_rot[r][k];
      }
    }
  }
}

void reduce_cells_scalar(const float* cell_out, const int32_t* compact_rows, int total_cells,
                         int R, int D_lat, int d0, int d1, float* z_out, bool zero_z) noexcept {
  if (zero_z) {
    const size_t span = static_cast<size_t>(d1 - d0) * sizeof(float);
    for (int r = 0; r < R; ++r) {
      std::memset(z_out + static_cast<size_t>(r) * D_lat + d0, 0, span);
    }
  }
  for (int s = 0; s < total_cells; ++s) {
    float* dst = z_out + static_cast<size_t>(compact_rows[s]) * D_lat + d0;
    const float* src = cell_out + static_cast<size_t>(s) * D_lat + d0;
    const int n = d1 - d0;
    for (int i = 0; i < n; ++i) dst[i] += src[i];
  }
}

// ============================================================================================================
// High-Performance AVX2 / FMA / F16C Path (x86_64)
// Exact VTQ 1.0 decode tables & overflow-free INT8 (VPSIGNB + VPMADDUBSW + VPMADDWD) / FP32 FMA kernels
// ============================================================================================================
#if defined(VX_M5_X86)

struct alignas(32) VtqAvx2Tables {
  int8_t b2[32];
  int8_t b3_s01[32];
  int8_t b3_s23[32];
  int8_t b4[4][32];
  int8_t b5[4][2][32];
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
  return t;
}

inline constexpr VtqAvx2Tables kVtqAvx2Tab = make_vtq_avx2_tables();

struct alignas(32) Sign64Avx2Table {
  uint32_t mask[8][8];
};

constexpr Sign64Avx2Table make_sign64_avx2_table() {
  constexpr uint32_t kSign64Words[2] = {0xD4B26E19u, 0x71E8A34Du};  // matches vx::quant::vtq::sign64_word
  Sign64Avx2Table t{};
  for (int k = 0; k < 8; ++k) {
    for (int j = 0; j < 8; ++j) {
      const int idx = k * 8 + j;
      const uint32_t w = kSign64Words[idx >> 5];
      t.mask[k][j] = ((w >> (idx & 31)) & 1u) ? 0x80000000u : 0u;
    }
  }
  return t;
}

inline constexpr Sign64Avx2Table kSign64Avx2Tab = make_sign64_avx2_table();

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

inline float h2f_avx2(const uint8_t* p) noexcept {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(rd16(p)))));
}

inline float hsum8_avx2(__m256 v) noexcept {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

inline float hmax8_avx2(__m256 v) noexcept {
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_movehdup_ps(m));
  return _mm_cvtss_f32(m);
}

inline int32_t hsum8_i32_avx2(__m256i v) noexcept {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

[[maybe_unused]] static void nt_memcpy_avx2_impl(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
  size_t i = 0;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  const size_t head = (32u - (addr & 31u)) & 31u;
  if (head > 0 && head <= n) {
    std::memcpy(dst, src, head);
    i = head;
  }
  for (; i + 128u <= n; i += 128u) {
    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
  }
  for (; i + 32u <= n; i += 32u) {
    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
  }
  if (i < n) std::memcpy(dst + i, src + i, n - i);
  _mm_sfence();
}

inline void pf_bytes_avx2(const uint8_t* p, size_t n) noexcept {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{63};
  const uintptr_t e = reinterpret_cast<uintptr_t>(p) + n;
  for (uintptr_t q = a; q < e; q += 64) {
    _mm_prefetch(reinterpret_cast<const char*>(q), _MM_HINT_T0);
  }
}

inline void pf_vtq_blk_avx2(const uint8_t* p, int bb) noexcept {
  const uintptr_t off = reinterpret_cast<uintptr_t>(p) & 63u;
  _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
  if (off + static_cast<uintptr_t>(bb) > 64u) {
    _mm_prefetch(reinterpret_cast<const char*>(p + 64), _MM_HINT_T0);
  }
  if (off + static_cast<uintptr_t>(bb) > 128u) {
    _mm_prefetch(reinterpret_cast<const char*>(p + 128), _MM_HINT_T0);
  }
}

// Bit-exact in-register AVX2 R_64 = (1/8) * H_64 * D(s_64) forward transform.
// Exact same IEEE-754 operation tree as vx::quant::vtq::rot128_2x64_fwd.
inline void rot64_fwd_avx2(__m256 (&r)[8]) noexcept {
  const __m256 m1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
  const __m256 m2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
  const __m256 m4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
  for (int k = 0; k < 8; ++k) {
    const __m256 sm = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(kSign64Avx2Tab.mask[k])));
    __m256 v = _mm256_xor_ps(r[k], sm);
    // stride = 1
    v = _mm256_add_ps(_mm256_moveldup_ps(v), _mm256_xor_ps(_mm256_movehdup_ps(v), m1));
    // stride = 2
    v = _mm256_add_ps(_mm256_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 1, 0)),
                      _mm256_xor_ps(_mm256_shuffle_ps(v, v, _MM_SHUFFLE(3, 2, 3, 2)), m2));
    // stride = 4
    v = _mm256_add_ps(_mm256_permute2f128_ps(v, v, 0x00),
                      _mm256_xor_ps(_mm256_permute2f128_ps(v, v, 0x11), m4));
    r[k] = v;
  }
  // stride = 8
  for (int k = 0; k < 8; k += 2) {
    const __m256 a = r[k], b = r[k + 1];
    r[k]     = _mm256_add_ps(a, b);
    r[k + 1] = _mm256_sub_ps(a, b);
  }
  // stride = 16
  for (int base = 0; base < 8; base += 4) {
    for (int i = 0; i < 2; ++i) {
      const __m256 a = r[base + i], b = r[base + i + 2];
      r[base + i]     = _mm256_add_ps(a, b);
      r[base + i + 2] = _mm256_sub_ps(a, b);
    }
  }
  // stride = 32 + scale by 1/8 (exact 2^-3)
  const __m256 v_scale = _mm256_set1_ps(vx::quant::vtq::kInvSqrt64);
  for (int i = 0; i < 4; ++i) {
    const __m256 a = r[i], b = r[i + 4];
    r[i]     = _mm256_mul_ps(_mm256_add_ps(a, b), v_scale);
    r[i + 4] = _mm256_mul_ps(_mm256_sub_ps(a, b), v_scale);
  }
}

inline void quant32_to_i8_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
                               __m256 v_inv, __m256i v_min127, int8_t* dst) noexcept {
  const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, v_inv));
  const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, v_inv));
  const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, v_inv));
  const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, v_inv));
  const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
  const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
  const __m256i q32 = _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8), v_min127);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), q32);
}

// Per-128-block 2xR_64 rotation + VTQ [st][q][8] reorder + symmetric int8 quantization [-127..+127].
// Returns true iff block is nonzero (*dst_d > 0.0f).
inline bool vtq_prepare_block_i8_avx2(const float* src, int8_t* dst_q, float* dst_d, bool zero_q_if_zero) noexcept {
  const __m256i v_abs_mask_i = _mm256_set1_epi32(0x7FFFFFFF);
  const __m256 v_abs_mask = _mm256_castsi256_ps(v_abs_mask_i);
  __m256 r[8], s[8];
  __m256 or0 = _mm256_setzero_ps(), or1 = _mm256_setzero_ps();
  for (int k = 0; k < 8; ++k) {
    r[k] = _mm256_loadu_ps(src + k * 8);
    s[k] = _mm256_loadu_ps(src + 64 + k * 8);
    or0 = _mm256_or_ps(or0, r[k]);
    or1 = _mm256_or_ps(or1, s[k]);
  }
  if (_mm256_testz_si256(_mm256_castps_si256(_mm256_or_ps(or0, or1)), v_abs_mask_i)) {
    *dst_d = 0.0f;
    if (zero_q_if_zero) {
      const __m256i z = _mm256_setzero_si256();
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + 0), z);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + 32), z);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + 64), z);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + 96), z);
    }
    return false;
  }

  rot64_fwd_avx2(r);
  rot64_fwd_avx2(s);

  __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
  for (int k = 0; k < 8; ++k) {
    m0 = _mm256_max_ps(m0, _mm256_and_ps(r[k], v_abs_mask));
    m1 = _mm256_max_ps(m1, _mm256_and_ps(s[k], v_abs_mask));
  }
  const float amax = hmax8_avx2(_mm256_max_ps(m0, m1));
  const float d = (amax > 0.0f && std::isfinite(amax)) ? (amax / 127.0f) : 0.0f;
  *dst_d = d;
  if (d <= 0.0f) {
    if (zero_q_if_zero) {
      const __m256i z = _mm256_setzero_si256();
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + 0), z);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + 32), z);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + 64), z);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + 96), z);
    }
    return false;
  }
  const __m256 v_inv = _mm256_set1_ps(1.0f / d);
  const __m256i v_min127 = _mm256_set1_epi8(-127);
  // Exact [st][q][8] layout:
  //   st=0: r[0], r[2], r[4], r[6];  st=1: r[1], r[3], r[5], r[7]
  //   st=2: s[0], s[2], s[4], s[6];  st=3: s[1], s[3], s[5], s[7]
  quant32_to_i8_avx2(r[0], r[2], r[4], r[6], v_inv, v_min127, dst_q + 0);
  quant32_to_i8_avx2(r[1], r[3], r[5], r[7], v_inv, v_min127, dst_q + 32);
  quant32_to_i8_avx2(s[0], s[2], s[4], s[6], v_inv, v_min127, dst_q + 64);
  quant32_to_i8_avx2(s[1], s[3], s[5], s[7], v_inv, v_min127, dst_q + 96);
  return true;
}

// Per-128-block exact FP32 2xR_64 rotation + VTQ [st][q][8] reorder.
// Returns true iff block is nonzero.
inline bool vtq_prepare_block_f32_avx2(const float* src, float* dst_rot, bool zero_if_zero) noexcept {
  const __m256i v_abs_mask_i = _mm256_set1_epi32(0x7FFFFFFF);
  __m256 r[8], s[8];
  __m256 or0 = _mm256_setzero_ps(), or1 = _mm256_setzero_ps();
  for (int k = 0; k < 8; ++k) {
    r[k] = _mm256_loadu_ps(src + k * 8);
    s[k] = _mm256_loadu_ps(src + 64 + k * 8);
    or0 = _mm256_or_ps(or0, r[k]);
    or1 = _mm256_or_ps(or1, s[k]);
  }
  if (_mm256_testz_si256(_mm256_castps_si256(_mm256_or_ps(or0, or1)), v_abs_mask_i)) {
    if (zero_if_zero) {
      const __m256 z = _mm256_setzero_ps();
      for (int k = 0; k < 16; ++k) _mm256_storeu_ps(dst_rot + k * 8, z);
    }
    return false;
  }

  rot64_fwd_avx2(r);
  rot64_fwd_avx2(s);

  _mm256_storeu_ps(dst_rot + 0,   r[0]);
  _mm256_storeu_ps(dst_rot + 8,   r[2]);
  _mm256_storeu_ps(dst_rot + 16,  r[4]);
  _mm256_storeu_ps(dst_rot + 24,  r[6]);
  _mm256_storeu_ps(dst_rot + 32,  r[1]);
  _mm256_storeu_ps(dst_rot + 40,  r[3]);
  _mm256_storeu_ps(dst_rot + 48,  r[5]);
  _mm256_storeu_ps(dst_rot + 56,  r[7]);
  _mm256_storeu_ps(dst_rot + 64,  s[0]);
  _mm256_storeu_ps(dst_rot + 72,  s[2]);
  _mm256_storeu_ps(dst_rot + 80,  s[4]);
  _mm256_storeu_ps(dst_rot + 88,  s[6]);
  _mm256_storeu_ps(dst_rot + 96,  s[1]);
  _mm256_storeu_ps(dst_rot + 104, s[3]);
  _mm256_storeu_ps(dst_rot + 112, s[5]);
  _mm256_storeu_ps(dst_rot + 120, s[7]);
  return true;
}

// High-accuracy (< 2e-7 rel error across (0, +inf)) AVX2 clamped_relu2(x, clamp_c) on 128 floats.
// Returns true iff at least one output element is nonzero.
inline bool clamped_relu2_128_avx2(float* h, float clamp_c) noexcept {
  const __m256 zero = _mm256_setzero_ps();
  const __m256i abs_mask_i = _mm256_set1_epi32(0x7FFFFFFF);
  __m256 any_or = zero;

  if (clamp_c <= 0.0f) {
    for (int i = 0; i < 128; i += 8) {
      const __m256 x = _mm256_loadu_ps(h + i);
      const __m256 pos = _mm256_max_ps(x, zero);
      const __m256 y2 = _mm256_mul_ps(pos, pos);
      _mm256_storeu_ps(h + i, y2);
      any_or = _mm256_or_ps(any_or, y2);
    }
    return !_mm256_testz_si256(_mm256_castps_si256(any_or), abs_mask_i);
  }

  const __m256 vc = _mm256_set1_ps(clamp_c);
  const __m256 vinv_c = _mm256_set1_ps(1.0f / clamp_c);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 neg2 = _mm256_set1_ps(-2.0f);
  const __m256 t_min = _mm256_set1_ps(-20.0f);
  // Cody-Waite exp(t) constants for t in [-20, -1]
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 cw1 = _mm256_set1_ps(-0.693359375f);
  const __m256 cw2 = _mm256_set1_ps(2.12194440e-4f);
  const __m256 ep0 = _mm256_set1_ps(1.9875691500e-4f);
  const __m256 ep1 = _mm256_set1_ps(1.3981999507e-3f);
  const __m256 ep2 = _mm256_set1_ps(8.3334519073e-3f);
  const __m256 ep3 = _mm256_set1_ps(4.1665795894e-2f);
  const __m256 ep4 = _mm256_set1_ps(1.6666665459e-1f);
  const __m256 ep5 = _mm256_set1_ps(5.0000001201e-1f);
  const __m256i exp_bias = _mm256_set1_epi32(0x7f);
  // Odd Taylor polynomial for tanh(u) on [0, 0.5] (error < 1e-8)
  const __m256 tc1 = _mm256_set1_ps(-0.3333333333333333f);
  const __m256 tc2 = _mm256_set1_ps(0.1333333333333333f);
  const __m256 tc3 = _mm256_set1_ps(-0.05396825396825397f);
  const __m256 tc4 = _mm256_set1_ps(0.02186948853615520f);
  const __m256 tc5 = _mm256_set1_ps(-0.008863235529902197f);
  const __m256 tc6 = _mm256_set1_ps(0.003592128036572481f);
  const __m256 tc7 = _mm256_set1_ps(-0.001455834387051318f);

  for (int i = 0; i < 128; i += 8) {
    const __m256 vx = _mm256_loadu_ps(h + i);
    const __m256 gt0 = _mm256_cmp_ps(vx, zero, _CMP_GT_OQ);
    if (_mm256_testz_ps(gt0, gt0)) {
      _mm256_storeu_ps(h + i, zero);
      continue;
    }
    const __m256 u = _mm256_and_ps(gt0, _mm256_mul_ps(vx, vinv_c));
    // Branch 1 (u <= 0.5): polynomial tanh(u) = u + u^3 * P(u^2)
    const __m256 u2 = _mm256_mul_ps(u, u);
    __m256 p = _mm256_fmadd_ps(tc7, u2, tc6);
    p = _mm256_fmadd_ps(p, u2, tc5);
    p = _mm256_fmadd_ps(p, u2, tc4);
    p = _mm256_fmadd_ps(p, u2, tc3);
    p = _mm256_fmadd_ps(p, u2, tc2);
    p = _mm256_fmadd_ps(p, u2, tc1);
    const __m256 tanh_lo = _mm256_fmadd_ps(_mm256_mul_ps(u, u2), p, u);

    // Branch 2 (u > 0.5): tanh(u) = (1 - exp(-2u)) / (1 + exp(-2u))
    const __m256 t = _mm256_max_ps(t_min, _mm256_mul_ps(neg2, u));
    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(t, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 rem = _mm256_fmadd_ps(fx, cw2, _mm256_fmadd_ps(fx, cw1, t));
    __m256 e = _mm256_fmadd_ps(ep0, rem, ep1);
    e = _mm256_fmadd_ps(e, rem, ep2);
    e = _mm256_fmadd_ps(e, rem, ep3);
    e = _mm256_fmadd_ps(e, rem, ep4);
    e = _mm256_fmadd_ps(e, rem, ep5);
    e = _mm256_fmadd_ps(e, _mm256_mul_ps(rem, rem), _mm256_add_ps(rem, one));
    const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), exp_bias), 23));
    e = _mm256_mul_ps(e, pow2n);
    const __m256 tanh_hi = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));

    const __m256 th = _mm256_blendv_ps(tanh_hi, tanh_lo, _mm256_cmp_ps(u, half, _CMP_LE_OQ));
    const __m256 y = _mm256_mul_ps(vc, th);
    const __m256 y2 = _mm256_and_ps(gt0, _mm256_mul_ps(y, y));
    _mm256_storeu_ps(h + i, y2);
    any_or = _mm256_or_ps(any_or, y2);
  }
  return !_mm256_testz_si256(_mm256_castps_si256(any_or), abs_mask_i);
}

// Exact VTQ 1.0 AVX2 trellis decoders (reused verbatim from offload/cpu_kernels.cpp)
template <int B>
inline __m256i vtq_unpack4_b_avx2(__m256i x) noexcept {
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

inline __m256i vtq_lut_b2_avx2(__m256i u_vec, __m256i sb0, __m256i sb1, bool step0) noexcept {
  const __m256i tab = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b2));
  __m256i idx = _mm256_and_si256(u_vec, _mm256_set1_epi8(0x03));
  if (!step0) {
    idx = _mm256_or_si256(idx, _mm256_or_si256(_mm256_and_si256(sb0, _mm256_set1_epi8(0x04)),
                                               _mm256_and_si256(sb1, _mm256_set1_epi8(0x08))));
  }
  return _mm256_shuffle_epi8(tab, idx);
}

inline __m256i vtq_lut_b3_avx2(__m256i u_vec, __m256i sb0, __m256i sb1, bool step0) noexcept {
  const __m256i t01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s01));
  __m256i idx = _mm256_and_si256(u_vec, _mm256_set1_epi8(0x07));
  if (step0) return _mm256_shuffle_epi8(t01, idx);
  idx = _mm256_or_si256(idx, _mm256_and_si256(sb0, _mm256_set1_epi8(0x08)));
  const __m256i t23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b3_s23));
  return _mm256_blendv_epi8(_mm256_shuffle_epi8(t01, idx), _mm256_shuffle_epi8(t23, idx), sb1);
}

inline __m256i vtq_lut_b4_avx2(__m256i u_vec, __m256i sb0, __m256i sb1, bool step0) noexcept {
  const __m256i idx = _mm256_and_si256(u_vec, _mm256_set1_epi8(0x0F));
  const __m256i p0 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b4[0])), idx);
  if (step0) return p0;
  const __m256i p1 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b4[1])), idx);
  const __m256i p2 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b4[2])), idx);
  const __m256i p3 = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b4[3])), idx);
  return _mm256_blendv_epi8(_mm256_blendv_epi8(p0, p1, sb0), _mm256_blendv_epi8(p2, p3, sb0), sb1);
}

inline __m256i vtq_lut_b5_avx2(__m256i u_vec, __m256i sb0, __m256i sb1, bool step0) noexcept {
  const __m256i idx5 = _mm256_and_si256(u_vec, _mm256_set1_epi8(0x1F));
  const __m256i bit4_to_7 = _mm256_slli_epi16(_mm256_and_si256(idx5, _mm256_set1_epi8(0x10)), 3);
  const __m256i ilo = _mm256_or_si256(idx5, bit4_to_7);
  const __m256i ihi = _mm256_xor_si256(ilo, _mm256_set1_epi8(static_cast<char>(-128)));
  auto look1 = [&](int s) -> __m256i {
    const __m256i a = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b5[s][0])), ilo);
    const __m256i b = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVtqAvx2Tab.b5[s][1])), ihi);
    return _mm256_or_si256(a, b);
  };
  const __m256i p0 = look1(0);
  if (step0) return p0;
  return _mm256_blendv_epi8(_mm256_blendv_epi8(p0, look1(1), sb0), _mm256_blendv_epi8(look1(2), look1(3), sb0), sb1);
}

template <int TYPE>
inline void vtq_decode_blk_i8_avx2(const uint8_t* blk, __m256i (&qs)[4]) noexcept {
  const uint8_t* pay = blk + 2;
  __m256i sb0 = _mm256_setzero_si256();
  __m256i sb1 = _mm256_setzero_si256();

  uint16_t hi16_q[4] = {};
  uint32_t hi32_q[4] = {};
  (void)hi16_q;
  (void)hi32_q;
  if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
    for (int q = 0; q < 4; ++q) hi16_q[q] = rd16(pay + 32 + q * 2);
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
    for (int q = 0; q < 4; ++q) hi32_q[q] = rd32(pay + 32 + q * 4);
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
    for (int q = 0; q < 4; ++q) {
      hi32_q[q] = rd32(pay + 32 + q * 4);
      hi16_q[q] = rd16(pay + 48 + q * 2);
    }
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T5) {
    for (int q = 0; q < 4; ++q) hi32_q[q] = rd32(pay + 64 + q * 4);
  }

  for (int st = 0; st < 4; ++st) {
    uint64_t wq[4];
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
      for (int q = 0; q < 4; ++q) wq[q] = rd16(pay + q * 8 + 2 * st);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      for (int q = 0; q < 4; ++q)
        wq[q] = static_cast<uint64_t>(rd16(pay + q * 8 + 2 * st)) |
                (static_cast<uint64_t>((hi16_q[q] >> (4 * st)) & 0xFu) << 16);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
      for (int q = 0; q < 4; ++q)
        wq[q] = static_cast<uint64_t>(rd16(pay + q * 8 + 2 * st)) |
                (static_cast<uint64_t>((hi32_q[q] >> (8 * st)) & 0xFFu) << 16);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      for (int q = 0; q < 4; ++q)
        wq[q] = static_cast<uint64_t>(rd16(pay + q * 8 + 2 * st)) |
                (static_cast<uint64_t>((hi32_q[q] >> (8 * st)) & 0xFFu) << 16) |
                (static_cast<uint64_t>((hi16_q[q] >> (4 * st)) & 0xFu) << 24);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) {
      for (int q = 0; q < 4; ++q) wq[q] = rd32(pay + q * 16 + 4 * st);
    } else {
      for (int q = 0; q < 4; ++q)
        wq[q] = static_cast<uint64_t>(rd32(pay + q * 16 + 4 * st)) |
                (static_cast<uint64_t>((hi32_q[q] >> (8 * st)) & 0xFFu) << 32);
    }

    const __m256i vw = _mm256_setr_epi64x(static_cast<long long>(wq[0]), static_cast<long long>(wq[1]),
                                          static_cast<long long>(wq[2]), static_cast<long long>(wq[3]));
    const __m256i vc = _mm256_and_si256(vw, _mm256_set1_epi64x(1));
    const __m256i vinv = _mm256_sub_epi64(_mm256_setzero_si256(), vc);
    const __m256i vsign8 = _mm256_or_si256(vinv, _mm256_set1_epi8(1));
    const __m256i vn = _mm256_xor_si256(vw, vinv);

    constexpr int kBaseB = (TYPE == vx::quant::vtq::kVTQ_T2 || TYPE == vx::quant::vtq::kVTQ_T2P5)   ? 2
                         : (TYPE == vx::quant::vtq::kVTQ_T3 || TYPE == vx::quant::vtq::kVTQ_T3P5)   ? 3
                         : (TYPE == vx::quant::vtq::kVTQ_T4)                                        ? 4
                                                                                                    : 5;
    constexpr int kHiShift = 1 + 4 * kBaseB;
    constexpr uint64_t kU7HiMask = ((1ull << kBaseB) - 2ull) << 56;

    const __m256i vlo = _mm256_srli_epi64(vn, 1);
    const __m256i vhi = _mm256_slli_epi64(_mm256_srli_epi64(vn, kHiShift), 32);
    __m256i u_vec = vtq_unpack4_b_avx2<kBaseB>(_mm256_blend_epi32(vlo, vhi, 0xAA));

    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      const __m256i h4 = _mm256_and_si256(_mm256_srli_epi32(vn, 16), _mm256_set1_epi32(0xF));
      const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_mullo_epi32(h4, _mm256_set1_epi32(0x00204081)),
                                                            _mm256_set1_epi32(0x01010101)),
                                           2);
      u_vec = _mm256_or_si256(u_vec, _mm256_and_si256(hb, _mm256_set1_epi64x(0x0000000004040404ll)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      const __m256i h4 = _mm256_and_si256(_mm256_srli_epi32(vn, 24), _mm256_set1_epi32(0xF));
      const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_mullo_epi32(h4, _mm256_set1_epi32(0x00204081)),
                                                            _mm256_set1_epi32(0x01010101)),
                                           3);
      u_vec = _mm256_or_si256(u_vec, _mm256_and_si256(hb, _mm256_set1_epi64x(0x0000000008080808ll)));
    }

    const __m256i u7_hi = _mm256_and_si256(_mm256_slli_epi64(u_vec, 1),
                                           _mm256_set1_epi64x(static_cast<long long>(kU7HiMask)));
    const __m256i u_base = _mm256_or_si256(_mm256_and_si256(u_vec, _mm256_set1_epi64x(0x00FFFFFFFFFFFFFFll)), u7_hi);
    const __m256i b0 = _mm256_and_si256(u_base, _mm256_set1_epi64x(0x0001010101010101ll));
    __m256i p = _mm256_xor_si256(b0, _mm256_slli_epi64(b0, 32));
    p = _mm256_xor_si256(p, _mm256_slli_epi64(p, 16));
    p = _mm256_xor_si256(p, _mm256_slli_epi64(p, 8));
    u_vec = _mm256_or_si256(u_base, _mm256_and_si256(p, _mm256_set1_epi64x(0x0100000000000000ll)));

    const bool step0 = (st == 0);
    __m256i s_even;
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
      s_even = vtq_lut_b2_avx2(u_vec, sb0, sb1, step0);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      s_even = _mm256_blend_epi32(vtq_lut_b3_avx2(u_vec, sb0, sb1, step0),
                                  vtq_lut_b2_avx2(u_vec, sb0, sb1, step0), 0xAA);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
      s_even = vtq_lut_b3_avx2(u_vec, sb0, sb1, step0);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      s_even = _mm256_blend_epi32(vtq_lut_b4_avx2(u_vec, sb0, sb1, step0),
                                  vtq_lut_b3_avx2(u_vec, sb0, sb1, step0), 0xAA);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) {
      s_even = vtq_lut_b4_avx2(u_vec, sb0, sb1, step0);
    } else {
      s_even = vtq_lut_b5_avx2(u_vec, sb0, sb1, step0);
    }

    qs[st] = _mm256_sign_epi8(s_even, vsign8);
    if (st < 3) {
      const __m256i u_raw = _mm256_xor_si256(u_vec, vinv);
      sb0 = _mm256_sub_epi64(_mm256_setzero_si256(), _mm256_and_si256(u_raw, _mm256_set1_epi64x(1)));
      sb1 = _mm256_sub_epi64(_mm256_setzero_si256(),
                             _mm256_and_si256(_mm256_srli_epi64(u_raw, 8), _mm256_set1_epi64x(1)));
    }
  }
}

// Phase 1 inner kernel (INT8): 128 output rows of `up` x T cells (T in 1..4), 2 rows per pass.
template <int TYPE, int T>
inline void up_blk128_i8_avx2(const uint8_t* up_blk_base, size_t row_bytes, int nb_lat,
                              const int8_t* const xq_ptrs[T], const float* const xd_ptrs[T],
                              float (*h_blk)[128]) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const __m256i v_ones = _mm256_set1_epi16(1);
  for (int m = 0; m < 128; m += 2) {
    if (m + 5 < 128) {
      pf_bytes_avx2(up_blk_base + static_cast<size_t>(m + 4) * row_bytes, 2 * row_bytes);
    }
    const uint8_t* row0 = up_blk_base + static_cast<size_t>(m) * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    float s0f[T], s1f[T];
    for (int r = 0; r < T; ++r) s0f[r] = s1f[r] = 0.0f;

    for (int b = 0; b < nb_lat; ++b) {
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const uint8_t* blk1 = row1 + static_cast<size_t>(b) * BB;
      const float d0 = 0.5f * h2f_avx2(blk0);
      const float d1 = 0.5f * h2f_avx2(blk1);
      __m256i q0[4], q1[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk0, q0);
      vtq_decode_blk_i8_avx2<TYPE>(blk1, q1);
      __m256i a0[T], a1[T];
      for (int r = 0; r < T; ++r) a0[r] = a1[r] = _mm256_setzero_si256();
      for (int j = 0; j < 4; ++j) {
        const __m256i aw0 = _mm256_abs_epi8(q0[j]);
        const __m256i aw1 = _mm256_abs_epi8(q1[j]);
        const int xoff = b * 128 + j * 32;
        for (int r = 0; r < T; ++r) {
          const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_ptrs[r] + xoff));
          const __m256i sx0 = _mm256_sign_epi8(xv, q0[j]);
          const __m256i sx1 = _mm256_sign_epi8(xv, q1[j]);
          a0[r] = _mm256_add_epi32(a0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sx0), v_ones));
          a1[r] = _mm256_add_epi32(a1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sx1), v_ones));
        }
      }
      for (int r = 0; r < T; ++r) {
        const float xd = xd_ptrs[r][b];
        s0f[r] += d0 * (static_cast<float>(hsum8_i32_avx2(a0[r])) * xd);
        s1f[r] += d1 * (static_cast<float>(hsum8_i32_avx2(a1[r])) * xd);
      }
    }
    for (int r = 0; r < T; ++r) {
      h_blk[r][m]     = s0f[r];
      h_blk[r][m + 1] = s1f[r];
    }
  }
}

// Phase 1 decode-once multi-cell kernel (INT8): 128 output rows of `up` x tn cells (tn in 5..32).
// Decodes each VTQ weight block ONCE per row and reuses it across 8-cell YMM-register tiles
// (up to 8x fewer VTQ trellis decodes & DDR4 reads vs T=4 during prefill and multi-slot batches).
template <int TYPE>
inline void up_blk128_i8_multi_avx2(const uint8_t* up_blk_base, size_t row_bytes, int nb_lat,
                                    const int8_t* const* xq_ptrs, const float* const* xd_ptrs,
                                    int tn, float (*h_blk)[128]) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const __m256i v_ones = _mm256_set1_epi16(1);
  for (int m = 0; m < 128; ++m) {
    if (m + 4 < 128) {
      pf_bytes_avx2(up_blk_base + static_cast<size_t>(m + 4) * row_bytes, row_bytes);
    }
    const uint8_t* row0 = up_blk_base + static_cast<size_t>(m) * row_bytes;
    float sf[32];
    for (int r = 0; r < tn; ++r) sf[r] = 0.0f;

    for (int b = 0; b < nb_lat; ++b) {
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const float d0 = 0.5f * h2f_avx2(blk0);
      __m256i q0[4], aw0[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk0, q0);
      for (int j = 0; j < 4; ++j) aw0[j] = _mm256_abs_epi8(q0[j]);

      for (int c0 = 0; c0 < tn; c0 += 8) {
        const int cn = std::min(8, tn - c0);
        if (cn == 8) {
          __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
          __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
          __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
          __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
          for (int j = 0; j < 4; ++j) {
            const __m256i qv = q0[j];
            const __m256i aw = aw0[j];
            const int xoff = b * 128 + j * 32;
            auto dot1 = [&](const int8_t* xp, __m256i& acc) noexcept {
              const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + xoff));
              acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, qv)), v_ones));
            };
            dot1(xq_ptrs[c0 + 0], a0);
            dot1(xq_ptrs[c0 + 1], a1);
            dot1(xq_ptrs[c0 + 2], a2);
            dot1(xq_ptrs[c0 + 3], a3);
            dot1(xq_ptrs[c0 + 4], a4);
            dot1(xq_ptrs[c0 + 5], a5);
            dot1(xq_ptrs[c0 + 6], a6);
            dot1(xq_ptrs[c0 + 7], a7);
          }
          sf[c0 + 0] += d0 * (static_cast<float>(hsum8_i32_avx2(a0)) * xd_ptrs[c0 + 0][b]);
          sf[c0 + 1] += d0 * (static_cast<float>(hsum8_i32_avx2(a1)) * xd_ptrs[c0 + 1][b]);
          sf[c0 + 2] += d0 * (static_cast<float>(hsum8_i32_avx2(a2)) * xd_ptrs[c0 + 2][b]);
          sf[c0 + 3] += d0 * (static_cast<float>(hsum8_i32_avx2(a3)) * xd_ptrs[c0 + 3][b]);
          sf[c0 + 4] += d0 * (static_cast<float>(hsum8_i32_avx2(a4)) * xd_ptrs[c0 + 4][b]);
          sf[c0 + 5] += d0 * (static_cast<float>(hsum8_i32_avx2(a5)) * xd_ptrs[c0 + 5][b]);
          sf[c0 + 6] += d0 * (static_cast<float>(hsum8_i32_avx2(a6)) * xd_ptrs[c0 + 6][b]);
          sf[c0 + 7] += d0 * (static_cast<float>(hsum8_i32_avx2(a7)) * xd_ptrs[c0 + 7][b]);
        } else {
          for (int k = 0; k < cn; ++k) {
            __m256i acc = _mm256_setzero_si256();
            const int8_t* xp = xq_ptrs[c0 + k] + b * 128;
            for (int j = 0; j < 4; ++j) {
              const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + j * 32));
              acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0[j], _mm256_sign_epi8(xv, q0[j])), v_ones));
            }
            sf[c0 + k] += d0 * (static_cast<float>(hsum8_i32_avx2(acc)) * xd_ptrs[c0 + k][b]);
          }
        }
      }
    }
    for (int r = 0; r < tn; ++r) h_blk[r][m] = sf[r];
  }
}

// Phase 1 inner kernel (Exact FP32 FMA): 128 output rows of `up` x T cells (T in 1..4), 2 rows per pass.
template <int TYPE, int T>
inline void up_blk128_f32_avx2(const uint8_t* up_blk_base, size_t row_bytes, int nb_lat,
                               const float* const xr_ptrs[T],
                               float (*h_blk)[128]) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  for (int m = 0; m < 128; m += 2) {
    if (m + 5 < 128) {
      pf_bytes_avx2(up_blk_base + static_cast<size_t>(m + 4) * row_bytes, 2 * row_bytes);
    }
    const uint8_t* row0 = up_blk_base + static_cast<size_t>(m) * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    double s0d[T], s1d[T];
    for (int r = 0; r < T; ++r) s0d[r] = s1d[r] = 0.0;

    for (int b = 0; b < nb_lat; ++b) {
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const uint8_t* blk1 = row1 + static_cast<size_t>(b) * BB;
      const float d0 = 0.5f * h2f_avx2(blk0);
      const float d1 = 0.5f * h2f_avx2(blk1);
      __m256i q0[4], q1[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk0, q0);
      vtq_decode_blk_i8_avx2<TYPE>(blk1, q1);
      __m256 a0[T], a1[T], b0[T], b1[T];
      for (int r = 0; r < T; ++r) {
        a0[r] = a1[r] = _mm256_setzero_ps();
        b0[r] = b1[r] = _mm256_setzero_ps();
      }
      for (int j = 0; j < 4; ++j) {
        const __m128i lo0 = _mm256_castsi256_si128(q0[j]);
        const __m128i hi0 = _mm256_extracti128_si256(q0[j], 1);
        const __m128i lo1 = _mm256_castsi256_si128(q1[j]);
        const __m128i hi1 = _mm256_extracti128_si256(q1[j], 1);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8)));
        const __m256 g0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1));
        const __m256 g1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8)));
        const __m256 g2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1));
        const __m256 g3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8)));
        const int xoff = b * 128 + j * 32;
        for (int r = 0; r < T; ++r) {
          const float* xr = xr_ptrs[r] + xoff;
          const __m256 x0 = _mm256_loadu_ps(xr);
          const __m256 x1 = _mm256_loadu_ps(xr + 8);
          const __m256 x2 = _mm256_loadu_ps(xr + 16);
          const __m256 x3 = _mm256_loadu_ps(xr + 24);
          a0[r] = _mm256_fmadd_ps(f0, x0, a0[r]);
          b0[r] = _mm256_fmadd_ps(g0, x0, b0[r]);
          a1[r] = _mm256_fmadd_ps(f1, x1, a1[r]);
          b1[r] = _mm256_fmadd_ps(g1, x1, b1[r]);
          a0[r] = _mm256_fmadd_ps(f2, x2, a0[r]);
          b0[r] = _mm256_fmadd_ps(g2, x2, b0[r]);
          a1[r] = _mm256_fmadd_ps(f3, x3, a1[r]);
          b1[r] = _mm256_fmadd_ps(g3, x3, b1[r]);
        }
      }
      for (int r = 0; r < T; ++r) {
        s0d[r] += static_cast<double>(d0 * hsum8_avx2(_mm256_add_ps(a0[r], a1[r])));
        s1d[r] += static_cast<double>(d1 * hsum8_avx2(_mm256_add_ps(b0[r], b1[r])));
      }
    }
    for (int r = 0; r < T; ++r) {
      h_blk[r][m]     = static_cast<float>(s0d[r]);
      h_blk[r][m + 1] = static_cast<float>(s1d[r]);
    }
  }
}

template <int TYPE>
void run_up_chunk_avx2(const CpuMoeTask& task,
                       int b_start, int b_end, int D_lat, int exp_ff, float clamp_c, bool use_i8,
                       const int32_t* cell_rows,
                       const int8_t* x_q_all, const float* x_d_all, const float* x_rot_all,
                       int8_t* h_q_task, float* h_d_task, float* h_rot_task, uint8_t* nz_task) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int nb_lat = D_lat / 128;
  const int nb_ff = exp_ff / 128;
  const size_t row_bytes = static_cast<size_t>(nb_lat) * BB;
  const int nc = task.cell_end - task.cell_start;

  for (int b = b_start; b < b_end; ++b) {
    const uint8_t* up_blk_base = task.up_raw + static_cast<size_t>(b * 128) * row_bytes;
    uint8_t blk_any_nz = 0;

    if (use_i8) {
      const int step_c = (nc >= 5) ? 32 : 4;
      alignas(32) float h_blk[32][128];
      for (int c0 = 0; c0 < nc; c0 += step_c) {
        const int tn = std::min(step_c, nc - c0);
        const int8_t* xq_ptrs[32] = {};
        const float* xd_ptrs[32] = {};
        for (int r = 0; r < tn; ++r) {
          const size_t in_r = static_cast<size_t>(cell_rows[task.cell_start + c0 + r]);
          xq_ptrs[r] = x_q_all + in_r * D_lat;
          xd_ptrs[r] = x_d_all + in_r * nb_lat;
        }
        if (tn >= 5) {
          up_blk128_i8_multi_avx2<TYPE>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, tn, h_blk);
        } else {
          switch (tn) {
            case 1: up_blk128_i8_avx2<TYPE, 1>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, h_blk); break;
            case 2: up_blk128_i8_avx2<TYPE, 2>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, h_blk); break;
            case 3: up_blk128_i8_avx2<TYPE, 3>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, h_blk); break;
            default: up_blk128_i8_avx2<TYPE, 4>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, h_blk); break;
          }
        }
        for (int r = 0; r < tn; ++r) {
          const size_t slot = static_cast<size_t>(c0 + r);
          const bool nz = clamped_relu2_128_avx2(h_blk[r], clamp_c);
          if (task.w_dn_neuron_major) {
            std::memcpy(h_rot_task + slot * exp_ff + static_cast<size_t>(b) * 128, h_blk[r], 128 * sizeof(float));
            h_d_task[slot * nb_ff + b] = nz ? 1.0f : 0.0f;
            if (nz) blk_any_nz = 1;
          } else if (!nz) {
            // Exact ReLU^2 zero-block skip: skip rot128 + quant completely!
            h_d_task[slot * nb_ff + b] = 0.0f;
          } else if (vtq_prepare_block_i8_avx2(h_blk[r], h_q_task + slot * exp_ff + static_cast<size_t>(b) * 128,
                                               &h_d_task[slot * nb_ff + b], false)) {
            blk_any_nz = 1;
          }
        }
      }
    } else {
      alignas(32) float h_blk[4][128];
      for (int c0 = 0; c0 < nc; c0 += 4) {
        const int tn = std::min(4, nc - c0);
        const float* xr_ptrs[4] = {};
        for (int r = 0; r < tn; ++r) {
          const size_t in_r = static_cast<size_t>(cell_rows[task.cell_start + c0 + r]);
          xr_ptrs[r] = x_rot_all + in_r * D_lat;
        }
        switch (tn) {
          case 1: up_blk128_f32_avx2<TYPE, 1>(up_blk_base, row_bytes, nb_lat, xr_ptrs, h_blk); break;
          case 2: up_blk128_f32_avx2<TYPE, 2>(up_blk_base, row_bytes, nb_lat, xr_ptrs, h_blk); break;
          case 3: up_blk128_f32_avx2<TYPE, 3>(up_blk_base, row_bytes, nb_lat, xr_ptrs, h_blk); break;
          default: up_blk128_f32_avx2<TYPE, 4>(up_blk_base, row_bytes, nb_lat, xr_ptrs, h_blk); break;
        }
        for (int r = 0; r < tn; ++r) {
          bool nz = false;
          for (int m = 0; m < 128; ++m) {
            const float v = clamped_relu2_scalar(h_blk[r][m], clamp_c);
            h_blk[r][m] = v;
            if (v != 0.0f) nz = true;
          }
          const size_t slot = static_cast<size_t>(c0 + r);
          if (task.w_dn_neuron_major) {
            std::memcpy(h_rot_task + slot * exp_ff + static_cast<size_t>(b) * 128, h_blk[r], 128 * sizeof(float));
            h_d_task[slot * nb_ff + b] = nz ? 1.0f : 0.0f;
            if (nz) blk_any_nz = 1;
          } else if (!nz) {
            h_d_task[slot * nb_ff + b] = 0.0f;
          } else if (vtq_prepare_block_f32_avx2(h_blk[r], h_rot_task + slot * exp_ff + static_cast<size_t>(b) * 128,
                                                false)) {
            h_d_task[slot * nb_ff + b] = 1.0f;
            blk_any_nz = 1;
          } else {
            h_d_task[slot * nb_ff + b] = 0.0f;
          }
        }
      }
    }
    nz_task[b] = blk_any_nz;
  }
}

// Phase 2 inner kernel (INT8): `down` rows [d0, d1) x T cells with exact block-level & per-cell zero skipping.
template <int TYPE, int T>
inline void down_rows_i8_avx2(const uint8_t* down_raw, size_t row_bytes, int d0, int d1,
                              const int* nz_idx, const uint32_t* nz_rmask, int n_nz,
                              const int8_t* const hq_ptrs[T], const float* const hd_ptrs[T],
                              const float w_c[T], float* const out_ptrs[T]) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  constexpr uint32_t kFullMask = (1u << T) - 1u;
  const __m256i v_ones = _mm256_set1_epi16(1);
  const int pf_rows = (n_nz <= 8) ? 4 : 2;

  int i = d0;
  for (; i + 1 < d1; i += 2) {
    if (i + pf_rows + 1 < d1) {
      const uint8_t* pfr0 = down_raw + static_cast<size_t>(i + pf_rows) * row_bytes;
      const uint8_t* pfr1 = pfr0 + row_bytes;
      for (int k = 0; k < n_nz; ++k) {
        const size_t boff = static_cast<size_t>(nz_idx[k]) * BB;
        pf_vtq_blk_avx2(pfr0 + boff, BB);
        pf_vtq_blk_avx2(pfr1 + boff, BB);
      }
    }
    const uint8_t* row0 = down_raw + static_cast<size_t>(i) * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    float s0f[T], s1f[T];
    for (int r = 0; r < T; ++r) s0f[r] = s1f[r] = 0.0f;

    for (int k = 0; k < n_nz; ++k) {
      const int b = nz_idx[k];
      const uint32_t rm = nz_rmask[k];
      (void)rm;
      (void)kFullMask;
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const uint8_t* blk1 = row1 + static_cast<size_t>(b) * BB;
      const float d0_s = 0.5f * h2f_avx2(blk0);
      const float d1_s = 0.5f * h2f_avx2(blk1);
      __m256i q0[4], q1[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk0, q0);
      vtq_decode_blk_i8_avx2<TYPE>(blk1, q1);

      auto dot_all_cells = [&]() noexcept {
        __m256i a0[T], a1[T];
        for (int r = 0; r < T; ++r) a0[r] = a1[r] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
          const __m256i aw0 = _mm256_abs_epi8(q0[j]);
          const __m256i aw1 = _mm256_abs_epi8(q1[j]);
          const int xoff = b * 128 + j * 32;
          for (int r = 0; r < T; ++r) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hq_ptrs[r] + xoff));
            const __m256i sx0 = _mm256_sign_epi8(xv, q0[j]);
            const __m256i sx1 = _mm256_sign_epi8(xv, q1[j]);
            a0[r] = _mm256_add_epi32(a0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sx0), v_ones));
            a1[r] = _mm256_add_epi32(a1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sx1), v_ones));
          }
        }
        for (int r = 0; r < T; ++r) {
          const float hd = hd_ptrs[r][b];
          s0f[r] += d0_s * (static_cast<float>(hsum8_i32_avx2(a0[r])) * hd);
          s1f[r] += d1_s * (static_cast<float>(hsum8_i32_avx2(a1[r])) * hd);
        }
      };

      if constexpr (T == 1) {
        dot_all_cells();
      } else if (rm == kFullMask) {
        dot_all_cells();
      } else {
        __m256i aw0[4], aw1[4];
        for (int j = 0; j < 4; ++j) {
          aw0[j] = _mm256_abs_epi8(q0[j]);
          aw1[j] = _mm256_abs_epi8(q1[j]);
        }
        for (int r = 0; r < T; ++r) {
          if (!(rm & (1u << r))) continue;
          __m256i a0 = _mm256_setzero_si256();
          __m256i a1 = _mm256_setzero_si256();
          const int8_t* xqr = hq_ptrs[r] + b * 128;
          for (int j = 0; j < 4; ++j) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqr + j * 32));
            const __m256i sx0 = _mm256_sign_epi8(xv, q0[j]);
            const __m256i sx1 = _mm256_sign_epi8(xv, q1[j]);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0[j], sx0), v_ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw1[j], sx1), v_ones));
          }
          const float hd = hd_ptrs[r][b];
          s0f[r] += d0_s * (static_cast<float>(hsum8_i32_avx2(a0)) * hd);
          s1f[r] += d1_s * (static_cast<float>(hsum8_i32_avx2(a1)) * hd);
        }
      }
    }

    for (int r = 0; r < T; ++r) {
      out_ptrs[r][i]     = w_c[r] * s0f[r];
      out_ptrs[r][i + 1] = w_c[r] * s1f[r];
    }
  }

  if (i < d1) {
    const uint8_t* row0 = down_raw + static_cast<size_t>(i) * row_bytes;
    float s0f[T];
    for (int r = 0; r < T; ++r) s0f[r] = 0.0f;
    for (int k = 0; k < n_nz; ++k) {
      const int b = nz_idx[k];
      const uint32_t rm = nz_rmask[k];
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const float d0_s = 0.5f * h2f_avx2(blk0);
      __m256i q0[4], aw0[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk0, q0);
      for (int j = 0; j < 4; ++j) aw0[j] = _mm256_abs_epi8(q0[j]);
      for (int r = 0; r < T; ++r) {
        if (!(rm & (1u << r))) continue;
        __m256i a0 = _mm256_setzero_si256();
        const int8_t* xqr = hq_ptrs[r] + b * 128;
        for (int j = 0; j < 4; ++j) {
          const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqr + j * 32));
          a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0[j], _mm256_sign_epi8(xv, q0[j])), v_ones));
        }
        s0f[r] += d0_s * (static_cast<float>(hsum8_i32_avx2(a0)) * hd_ptrs[r][b]);
      }
    }
    for (int r = 0; r < T; ++r) out_ptrs[r][i] = w_c[r] * s0f[r];
  }
}

// Phase 2 decode-once multi-cell kernel (INT8): `down` rows [d0, d1) x tn cells (tn in 5..32).
// Decodes each non-zero VTQ block ONCE across up to 32 cells with bit-scan skipping & 8-cell YMM tiles.
template <int TYPE>
inline void down_rows_i8_multi_avx2(const uint8_t* down_raw, size_t row_bytes, int d0, int d1,
                                    const int* nz_idx, const uint32_t* nz_rmask, int n_nz,
                                    const int8_t* const* hq_ptrs, const float* const* hd_ptrs,
                                    const float* w_c, float* const* out_ptrs, int tn) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const uint32_t full_mask = (tn == 32) ? 0xFFFFFFFFu : ((1u << tn) - 1u);
  const __m256i v_ones = _mm256_set1_epi16(1);
  const int pf_rows = (n_nz <= 8) ? 4 : 2;

  for (int i = d0; i < d1; ++i) {
    if (i + pf_rows < d1) {
      const uint8_t* pfr = down_raw + static_cast<size_t>(i + pf_rows) * row_bytes;
      for (int k = 0; k < n_nz; ++k) pf_vtq_blk_avx2(pfr + static_cast<size_t>(nz_idx[k]) * BB, BB);
    }
    const uint8_t* row0 = down_raw + static_cast<size_t>(i) * row_bytes;
    float sf[32];
    for (int r = 0; r < tn; ++r) sf[r] = 0.0f;

    for (int k = 0; k < n_nz; ++k) {
      const int b = nz_idx[k];
      const uint32_t rm = nz_rmask[k];
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const float d0_s = 0.5f * h2f_avx2(blk0);
      __m256i q0[4], aw0[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk0, q0);
      for (int j = 0; j < 4; ++j) aw0[j] = _mm256_abs_epi8(q0[j]);

      if (rm == full_mask) {
        for (int c0 = 0; c0 < tn; c0 += 8) {
          const int cn = std::min(8, tn - c0);
          if (cn == 8) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
            __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
              const __m256i qv = q0[j];
              const __m256i aw = aw0[j];
              const int xoff = b * 128 + j * 32;
              auto dot1 = [&](const int8_t* xp, __m256i& acc) noexcept {
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + xoff));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, qv)), v_ones));
              };
              dot1(hq_ptrs[c0 + 0], a0);
              dot1(hq_ptrs[c0 + 1], a1);
              dot1(hq_ptrs[c0 + 2], a2);
              dot1(hq_ptrs[c0 + 3], a3);
              dot1(hq_ptrs[c0 + 4], a4);
              dot1(hq_ptrs[c0 + 5], a5);
              dot1(hq_ptrs[c0 + 6], a6);
              dot1(hq_ptrs[c0 + 7], a7);
            }
            sf[c0 + 0] += d0_s * (static_cast<float>(hsum8_i32_avx2(a0)) * hd_ptrs[c0 + 0][b]);
            sf[c0 + 1] += d0_s * (static_cast<float>(hsum8_i32_avx2(a1)) * hd_ptrs[c0 + 1][b]);
            sf[c0 + 2] += d0_s * (static_cast<float>(hsum8_i32_avx2(a2)) * hd_ptrs[c0 + 2][b]);
            sf[c0 + 3] += d0_s * (static_cast<float>(hsum8_i32_avx2(a3)) * hd_ptrs[c0 + 3][b]);
            sf[c0 + 4] += d0_s * (static_cast<float>(hsum8_i32_avx2(a4)) * hd_ptrs[c0 + 4][b]);
            sf[c0 + 5] += d0_s * (static_cast<float>(hsum8_i32_avx2(a5)) * hd_ptrs[c0 + 5][b]);
            sf[c0 + 6] += d0_s * (static_cast<float>(hsum8_i32_avx2(a6)) * hd_ptrs[c0 + 6][b]);
            sf[c0 + 7] += d0_s * (static_cast<float>(hsum8_i32_avx2(a7)) * hd_ptrs[c0 + 7][b]);
          } else {
            for (int m = 0; m < cn; ++m) {
              __m256i acc = _mm256_setzero_si256();
              const int8_t* xqr = hq_ptrs[c0 + m] + b * 128;
              for (int j = 0; j < 4; ++j) {
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqr + j * 32));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0[j], _mm256_sign_epi8(xv, q0[j])), v_ones));
              }
              sf[c0 + m] += d0_s * (static_cast<float>(hsum8_i32_avx2(acc)) * hd_ptrs[c0 + m][b]);
            }
          }
        }
      } else {
        uint32_t mask_bits = rm;
        while (mask_bits) {
          const int r = std::countr_zero(mask_bits);
          mask_bits &= (mask_bits - 1u);
          __m256i acc = _mm256_setzero_si256();
          const int8_t* xqr = hq_ptrs[r] + b * 128;
          for (int j = 0; j < 4; ++j) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqr + j * 32));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0[j], _mm256_sign_epi8(xv, q0[j])), v_ones));
          }
          sf[r] += d0_s * (static_cast<float>(hsum8_i32_avx2(acc)) * hd_ptrs[r][b]);
        }
      }
    }

    for (int r = 0; r < tn; ++r) out_ptrs[r][i] = w_c[r] * sf[r];
  }
}

// Phase 2 inner kernel (Exact FP32 FMA): `down` rows [d0, d1) x T cells with exact zero-block & per-cell skipping.
template <int TYPE, int T>
inline void down_rows_f32_avx2(const uint8_t* down_raw, size_t row_bytes, int d0, int d1,
                               const int* nz_idx, const uint32_t* nz_rmask, int n_nz,
                               const float* const hrot_ptrs[T],
                               const float w_c[T], float* const out_ptrs[T]) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  constexpr uint32_t kFullMask = (1u << T) - 1u;
  const int pf_rows = (n_nz <= 8) ? 4 : 2;

  int i = d0;
  for (; i + 1 < d1; i += 2) {
    if (i + pf_rows + 1 < d1) {
      const uint8_t* pfr0 = down_raw + static_cast<size_t>(i + pf_rows) * row_bytes;
      const uint8_t* pfr1 = pfr0 + row_bytes;
      for (int k = 0; k < n_nz; ++k) {
        const size_t boff = static_cast<size_t>(nz_idx[k]) * BB;
        pf_vtq_blk_avx2(pfr0 + boff, BB);
        pf_vtq_blk_avx2(pfr1 + boff, BB);
      }
    }
    const uint8_t* row0 = down_raw + static_cast<size_t>(i) * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    double s0d[T], s1d[T];
    for (int r = 0; r < T; ++r) s0d[r] = s1d[r] = 0.0;

    for (int k = 0; k < n_nz; ++k) {
      const int b = nz_idx[k];
      const uint32_t rm = nz_rmask[k];
      (void)rm;
      (void)kFullMask;
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const uint8_t* blk1 = row1 + static_cast<size_t>(b) * BB;
      const float d0_s = 0.5f * h2f_avx2(blk0);
      const float d1_s = 0.5f * h2f_avx2(blk1);
      __m256i q0[4], q1[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk0, q0);
      vtq_decode_blk_i8_avx2<TYPE>(blk1, q1);
      __m256 a0[T], a1[T], b0[T], b1[T];
      for (int r = 0; r < T; ++r) {
        a0[r] = a1[r] = _mm256_setzero_ps();
        b0[r] = b1[r] = _mm256_setzero_ps();
      }
      for (int j = 0; j < 4; ++j) {
        const __m128i lo0 = _mm256_castsi256_si128(q0[j]);
        const __m128i hi0 = _mm256_extracti128_si256(q0[j], 1);
        const __m128i lo1 = _mm256_castsi256_si128(q1[j]);
        const __m128i hi1 = _mm256_extracti128_si256(q1[j], 1);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8)));
        const __m256 g0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1));
        const __m256 g1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8)));
        const __m256 g2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1));
        const __m256 g3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8)));
        const int xoff = b * 128 + j * 32;
        auto fma_cell = [&](int r) noexcept {
          const float* hr = hrot_ptrs[r] + xoff;
          const __m256 x0 = _mm256_loadu_ps(hr);
          const __m256 x1 = _mm256_loadu_ps(hr + 8);
          const __m256 x2 = _mm256_loadu_ps(hr + 16);
          const __m256 x3 = _mm256_loadu_ps(hr + 24);
          a0[r] = _mm256_fmadd_ps(f0, x0, a0[r]);
          b0[r] = _mm256_fmadd_ps(g0, x0, b0[r]);
          a1[r] = _mm256_fmadd_ps(f1, x1, a1[r]);
          b1[r] = _mm256_fmadd_ps(g1, x1, b1[r]);
          a0[r] = _mm256_fmadd_ps(f2, x2, a0[r]);
          b0[r] = _mm256_fmadd_ps(g2, x2, b0[r]);
          a1[r] = _mm256_fmadd_ps(f3, x3, a1[r]);
          b1[r] = _mm256_fmadd_ps(g3, x3, b1[r]);
        };
        if constexpr (T == 1) {
          fma_cell(0);
        } else if (rm == kFullMask) {
          for (int r = 0; r < T; ++r) fma_cell(r);
        } else {
          for (int r = 0; r < T; ++r) {
            if (rm & (1u << r)) fma_cell(r);
          }
        }
      }
      if constexpr (T == 1) {
        s0d[0] += static_cast<double>(d0_s * hsum8_avx2(_mm256_add_ps(a0[0], a1[0])));
        s1d[0] += static_cast<double>(d1_s * hsum8_avx2(_mm256_add_ps(b0[0], b1[0])));
      } else {
        for (int r = 0; r < T; ++r) {
          if (rm & (1u << r)) {
            s0d[r] += static_cast<double>(d0_s * hsum8_avx2(_mm256_add_ps(a0[r], a1[r])));
            s1d[r] += static_cast<double>(d1_s * hsum8_avx2(_mm256_add_ps(b0[r], b1[r])));
          }
        }
      }
    }

    for (int r = 0; r < T; ++r) {
      out_ptrs[r][i]     = w_c[r] * static_cast<float>(s0d[r]);
      out_ptrs[r][i + 1] = w_c[r] * static_cast<float>(s1d[r]);
    }
  }

  if (i < d1) {
    const uint8_t* row0 = down_raw + static_cast<size_t>(i) * row_bytes;
    double s0d[T];
    for (int r = 0; r < T; ++r) s0d[r] = 0.0;
    for (int k = 0; k < n_nz; ++k) {
      const int b = nz_idx[k];
      const uint32_t rm = nz_rmask[k];
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const float d0_s = 0.5f * h2f_avx2(blk0);
      __m256i q0[4];
      vtq_decode_blk_i8_avx2<TYPE>(blk0, q0);
      __m256 a0[T], a1[T];
      for (int r = 0; r < T; ++r) a0[r] = a1[r] = _mm256_setzero_ps();
      for (int j = 0; j < 4; ++j) {
        const __m128i lo0 = _mm256_castsi256_si128(q0[j]);
        const __m128i hi0 = _mm256_extracti128_si256(q0[j], 1);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8)));
        const int xoff = b * 128 + j * 32;
        for (int r = 0; r < T; ++r) {
          if (!(rm & (1u << r))) continue;
          const float* hr = hrot_ptrs[r] + xoff;
          a0[r] = _mm256_fmadd_ps(f0, _mm256_loadu_ps(hr), a0[r]);
          a1[r] = _mm256_fmadd_ps(f1, _mm256_loadu_ps(hr + 8), a1[r]);
          a0[r] = _mm256_fmadd_ps(f2, _mm256_loadu_ps(hr + 16), a0[r]);
          a1[r] = _mm256_fmadd_ps(f3, _mm256_loadu_ps(hr + 24), a1[r]);
        }
      }
      for (int r = 0; r < T; ++r) {
        if (rm & (1u << r)) s0d[r] += static_cast<double>(d0_s * hsum8_avx2(_mm256_add_ps(a0[r], a1[r])));
      }
    }
    for (int r = 0; r < T; ++r) out_ptrs[r][i] = w_c[r] * static_cast<float>(s0d[r]);
  }
}

template <int TYPE>
void run_down_chunk_avx2(const CpuMoeTask& task, int cell_base,
                         int d0, int d1, int D_lat, int exp_ff, bool use_i8,
                         const float* cell_w,
                         const int8_t* h_q_task, const float* h_d_task, const float* h_rot_task,
                         const uint8_t* nz_task, float* cell_out,
                         int* nz_idx, uint32_t* nz_rmask) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int nb_ff = exp_ff / 128;
  const size_t row_bytes = static_cast<size_t>(nb_ff) * BB;
  const int nc = task.cell_end - task.cell_start;

  const int step_c = (use_i8 && nc >= 5) ? 32 : 4;
  for (int c0 = 0; c0 < nc; c0 += step_c) {
    const int tn = std::min(step_c, nc - c0);
    int n_nz = 0;
    for (int b = 0; b < nb_ff; ++b) {
      if (!nz_task[b]) continue;
      uint32_t rm = 0;
      for (int r = 0; r < tn; ++r) {
        if (h_d_task[static_cast<size_t>(c0 + r) * nb_ff + b] > 0.0f) {
          rm |= (1u << r);
        }
      }
      if (rm != 0) {
        nz_idx[n_nz] = b;
        nz_rmask[n_nz] = rm;
        ++n_nz;
      }
    }

    if (n_nz == 0) {
      const size_t span = static_cast<size_t>(d1 - d0) * sizeof(float);
      for (int r = 0; r < tn; ++r) {
        std::memset(cell_out + static_cast<size_t>(cell_base + c0 + r) * D_lat + d0, 0, span);
      }
      continue;
    }

    float w_c[32] = {};
    float* out_ptrs[32] = {};
    for (int r = 0; r < tn; ++r) {
      w_c[r] = cell_w[task.cell_start + c0 + r];
      out_ptrs[r] = cell_out + static_cast<size_t>(cell_base + c0 + r) * D_lat;
    }

    if (use_i8) {
      const int8_t* hq_ptrs[32] = {};
      const float* hd_ptrs[32] = {};
      for (int r = 0; r < tn; ++r) {
        const size_t slot = static_cast<size_t>(c0 + r);
        hq_ptrs[r] = h_q_task + slot * exp_ff;
        hd_ptrs[r] = h_d_task + slot * nb_ff;
      }
      if (tn >= 5) {
        down_rows_i8_multi_avx2<TYPE>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz,
                                      hq_ptrs, hd_ptrs, w_c, out_ptrs, tn);
      } else {
        switch (tn) {
          case 1: down_rows_i8_avx2<TYPE, 1>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs); break;
          case 2: down_rows_i8_avx2<TYPE, 2>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs); break;
          case 3: down_rows_i8_avx2<TYPE, 3>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs); break;
          default: down_rows_i8_avx2<TYPE, 4>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs); break;
        }
      }
    } else {
      const float* hrot_ptrs[4] = {};
      for (int r = 0; r < tn; ++r) {
        const size_t slot = static_cast<size_t>(c0 + r);
        hrot_ptrs[r] = h_rot_task + slot * exp_ff;
      }
      switch (tn) {
        case 1: down_rows_f32_avx2<TYPE, 1>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hrot_ptrs, w_c, out_ptrs); break;
        case 2: down_rows_f32_avx2<TYPE, 2>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hrot_ptrs, w_c, out_ptrs); break;
        case 3: down_rows_f32_avx2<TYPE, 3>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hrot_ptrs, w_c, out_ptrs); break;
        default: down_rows_f32_avx2<TYPE, 4>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hrot_ptrs, w_c, out_ptrs); break;
      }
    }
  }
}

// ============================================================================================================
// Cycle 3 AVX-512BW (avx512f, avx512bw, avx512vl) 2-Row-Packed 512-bit VTQ INT8 Kernels (Clean-Room MIT)
// - Decodes TWO rows simultaneously in 1 zmm (low 256b = row0, high 256b = row1) with 1 vpshufb!
// - Eliminates BOTH _mm256_sign_epi8 on weights AND _mm256_abs_epi8 completely: keeps unsigned [0..127]
//   magnitudes + raw 64-bit __mmask64 sign negation (_mm512_mask_sub_epi8) -> ~2.2x faster on Xeon Silver 4114!
// ============================================================================================================
#if defined(__GNUC__) || defined(__clang__)
#define VX_M5_AVX512BW_TARGET __attribute__((target("avx512f,avx512bw,avx512vl")))
#else
#define VX_M5_AVX512BW_TARGET
#endif

#if defined(__GNUC__) || defined(__clang__)
template <int B>
VX_M5_AVX512BW_TARGET inline __m512i vtq_unpack4_b_avx512(__m512i x) noexcept {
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

VX_M5_AVX512BW_TARGET inline __m512i vtq_lut_b2_avx512(__m512i u_vec, __m512i sb0, __m512i sb1, bool step0) noexcept {
  const __m512i tab = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kVtqAvx2Tab.b2)));
  __m512i idx = _mm512_and_si512(u_vec, _mm512_set1_epi8(0x03));
  if (!step0) {
    idx = _mm512_or_si512(idx, _mm512_or_si512(_mm512_and_si512(sb0, _mm512_set1_epi8(0x04)),
                                               _mm512_and_si512(sb1, _mm512_set1_epi8(0x08))));
  }
  return _mm512_shuffle_epi8(tab, idx);
}

VX_M5_AVX512BW_TARGET inline __m512i vtq_lut_b3_avx512(__m512i u_vec, __m512i sb0, __m512i sb1, bool step0) noexcept {
  const __m512i t01 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kVtqAvx2Tab.b3_s01)));
  __m512i idx = _mm512_and_si512(u_vec, _mm512_set1_epi8(0x07));
  if (step0) return _mm512_shuffle_epi8(t01, idx);
  idx = _mm512_or_si512(idx, _mm512_and_si512(sb0, _mm512_set1_epi8(0x08)));
  const __m512i t23 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kVtqAvx2Tab.b3_s23)));
  return _mm512_mask_blend_epi8(_mm512_movepi8_mask(sb1), _mm512_shuffle_epi8(t01, idx), _mm512_shuffle_epi8(t23, idx));
}

VX_M5_AVX512BW_TARGET inline __m512i vtq_lut_b4_avx512(__m512i u_vec, __m512i sb0, __m512i sb1, bool step0) noexcept {
  const __m512i idx = _mm512_and_si512(u_vec, _mm512_set1_epi8(0x0F));
  const __m512i p0 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kVtqAvx2Tab.b4[0]))), idx);
  if (step0) return p0;
  const __m512i p1 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kVtqAvx2Tab.b4[1]))), idx);
  const __m512i p2 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kVtqAvx2Tab.b4[2]))), idx);
  const __m512i p3 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kVtqAvx2Tab.b4[3]))), idx);
  const __mmask64 m0 = _mm512_movepi8_mask(sb0);
  const __mmask64 m1 = _mm512_movepi8_mask(sb1);
  return _mm512_mask_blend_epi8(m1, _mm512_mask_blend_epi8(m0, p0, p1), _mm512_mask_blend_epi8(m0, p2, p3));
}

VX_M5_AVX512BW_TARGET inline __m512i vtq_lut_b5_avx512(__m512i u_vec, __m512i sb0, __m512i sb1, bool step0) noexcept {
  const __m512i idx5 = _mm512_and_si512(u_vec, _mm512_set1_epi8(0x1F));
  const __m512i bit4_to_7 = _mm512_slli_epi16(_mm512_and_si512(idx5, _mm512_set1_epi8(0x10)), 3);
  const __m512i ilo = _mm512_or_si512(idx5, bit4_to_7);
  const __m512i ihi = _mm512_xor_si512(ilo, _mm512_set1_epi8(static_cast<char>(-128)));
  auto look1 = [&](int s) -> __m512i {
    const __m512i a = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kVtqAvx2Tab.b5[s][0]))), ilo);
    const __m512i b = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kVtqAvx2Tab.b5[s][1]))), ihi);
    return _mm512_or_si512(a, b);
  };
  const __m512i p0 = look1(0);
  if (step0) return p0;
  const __mmask64 m0 = _mm512_movepi8_mask(sb0);
  const __mmask64 m1 = _mm512_movepi8_mask(sb1);
  return _mm512_mask_blend_epi8(m1, _mm512_mask_blend_epi8(m0, p0, look1(1)), _mm512_mask_blend_epi8(m0, look1(2), look1(3)));
}

// Decodes TWO VTQ blocks (blk0 -> low 256b, blk1 -> high 256b) into unsigned magnitudes u8[0..127] + 64-bit sign masks!
template <int TYPE>
VX_M5_AVX512BW_TARGET inline void vtq_decode_2blks_u8_avx512(
    const uint8_t* blk0, const uint8_t* blk1, __m512i (&mag)[4], __mmask64 (&neg_m)[4]) noexcept {
  const uint8_t* pay0 = blk0 + 2;
  const uint8_t* pay1 = blk1 + 2;
  __m512i sb0 = _mm512_setzero_si512();
  __m512i sb1 = _mm512_setzero_si512();

  uint16_t hi16_0[4] = {}, hi16_1[4] = {};
  uint32_t hi32_0[4] = {}, hi32_1[4] = {};
  (void)hi16_0; (void)hi16_1; (void)hi32_0; (void)hi32_1;
  if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
    for (int q = 0; q < 4; ++q) { hi16_0[q] = rd16(pay0 + 32 + q * 2); hi16_1[q] = rd16(pay1 + 32 + q * 2); }
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
    for (int q = 0; q < 4; ++q) { hi32_0[q] = rd32(pay0 + 32 + q * 4); hi32_1[q] = rd32(pay1 + 32 + q * 4); }
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
    for (int q = 0; q < 4; ++q) {
      hi32_0[q] = rd32(pay0 + 32 + q * 4); hi16_0[q] = rd16(pay0 + 48 + q * 2);
      hi32_1[q] = rd32(pay1 + 32 + q * 4); hi16_1[q] = rd16(pay1 + 48 + q * 2);
    }
  } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T5) {
    for (int q = 0; q < 4; ++q) { hi32_0[q] = rd32(pay0 + 64 + q * 4); hi32_1[q] = rd32(pay1 + 64 + q * 4); }
  }

  for (int st = 0; st < 4; ++st) {
    uint64_t wq[8];
    auto load_half = [&](const uint8_t* pay, const uint16_t (&h16)[4], const uint32_t (&h32)[4], int off) {
      if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
        for (int q = 0; q < 4; ++q) wq[off + q] = rd16(pay + q * 8 + 2 * st);
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
        for (int q = 0; q < 4; ++q)
          wq[off + q] = static_cast<uint64_t>(rd16(pay + q * 8 + 2 * st)) |
                        (static_cast<uint64_t>((h16[q] >> (4 * st)) & 0xFu) << 16);
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
        for (int q = 0; q < 4; ++q)
          wq[off + q] = static_cast<uint64_t>(rd16(pay + q * 8 + 2 * st)) |
                        (static_cast<uint64_t>((h32[q] >> (8 * st)) & 0xFFu) << 16);
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
        for (int q = 0; q < 4; ++q)
          wq[off + q] = static_cast<uint64_t>(rd16(pay + q * 8 + 2 * st)) |
                        (static_cast<uint64_t>((h32[q] >> (8 * st)) & 0xFFu) << 16) |
                        (static_cast<uint64_t>((h16[q] >> (4 * st)) & 0xFu) << 24);
      } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) {
        for (int q = 0; q < 4; ++q) wq[off + q] = rd32(pay + q * 16 + 4 * st);
      } else {
        for (int q = 0; q < 4; ++q)
          wq[off + q] = static_cast<uint64_t>(rd32(pay + q * 16 + 4 * st)) |
                        (static_cast<uint64_t>((h32[q] >> (8 * st)) & 0xFFu) << 32);
      }
    };
    load_half(pay0, hi16_0, hi32_0, 0);
    load_half(pay1, hi16_1, hi32_1, 4);

    const __m512i vw = _mm512_setr_epi64(
        static_cast<long long>(wq[0]), static_cast<long long>(wq[1]),
        static_cast<long long>(wq[2]), static_cast<long long>(wq[3]),
        static_cast<long long>(wq[4]), static_cast<long long>(wq[5]),
        static_cast<long long>(wq[6]), static_cast<long long>(wq[7]));
    const __m512i vc = _mm512_and_si512(vw, _mm512_set1_epi64(1));
    const __m512i vinv = _mm512_sub_epi64(_mm512_setzero_si512(), vc);
    const __m512i vn = _mm512_xor_si512(vw, vinv);

    constexpr int kBaseB = (TYPE == vx::quant::vtq::kVTQ_T2 || TYPE == vx::quant::vtq::kVTQ_T2P5)   ? 2
                         : (TYPE == vx::quant::vtq::kVTQ_T3 || TYPE == vx::quant::vtq::kVTQ_T3P5)   ? 3
                         : (TYPE == vx::quant::vtq::kVTQ_T4)                                        ? 4
                                                                                                    : 5;
    constexpr int kHiShift = 1 + 4 * kBaseB;
    constexpr uint64_t kU7HiMask = ((1ull << kBaseB) - 2ull) << 56;

    const __m512i vlo = _mm512_srli_epi64(vn, 1);
    const __m512i vhi = _mm512_slli_epi64(_mm512_srli_epi64(vn, kHiShift), 32);
    __m512i u_vec = vtq_unpack4_b_avx512<kBaseB>(_mm512_mask_blend_epi32(0xAAAAu, vlo, vhi));

    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      const __m512i h4 = _mm512_and_si512(_mm512_srli_epi32(vn, 16), _mm512_set1_epi32(0xF));
      const __m512i hb = _mm512_slli_epi32(_mm512_and_si512(_mm512_mullo_epi32(h4, _mm512_set1_epi32(0x00204081)),
                                                            _mm512_set1_epi32(0x01010101)), 2);
      u_vec = _mm512_or_si512(u_vec, _mm512_and_si512(hb, _mm512_set1_epi64(0x0000000004040404ll)));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      const __m512i h4 = _mm512_and_si512(_mm512_srli_epi32(vn, 24), _mm512_set1_epi32(0xF));
      const __m512i hb = _mm512_slli_epi32(_mm512_and_si512(_mm512_mullo_epi32(h4, _mm512_set1_epi32(0x00204081)),
                                                            _mm512_set1_epi32(0x01010101)), 3);
      u_vec = _mm512_or_si512(u_vec, _mm512_and_si512(hb, _mm512_set1_epi64(0x0000000008080808ll)));
    }

    const __m512i u7_hi = _mm512_and_si512(_mm512_slli_epi64(u_vec, 1),
                                           _mm512_set1_epi64(static_cast<long long>(kU7HiMask)));
    const __m512i u_base = _mm512_or_si512(_mm512_and_si512(u_vec, _mm512_set1_epi64(0x00FFFFFFFFFFFFFFll)), u7_hi);
    const __m512i b0 = _mm512_and_si512(u_base, _mm512_set1_epi64(0x0001010101010101ll));
    __m512i p = _mm512_xor_si512(b0, _mm512_slli_epi64(b0, 32));
    p = _mm512_xor_si512(p, _mm512_slli_epi64(p, 16));
    p = _mm512_xor_si512(p, _mm512_slli_epi64(p, 8));
    u_vec = _mm512_or_si512(u_base, _mm512_and_si512(p, _mm512_set1_epi64(0x0100000000000000ll)));

    const bool step0 = (st == 0);
    __m512i s_even;
    if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
      s_even = vtq_lut_b2_avx512(u_vec, sb0, sb1, step0);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T2P5) {
      s_even = _mm512_mask_blend_epi32(0xAAAAu, vtq_lut_b3_avx512(u_vec, sb0, sb1, step0),
                                                vtq_lut_b2_avx512(u_vec, sb0, sb1, step0));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3) {
      s_even = vtq_lut_b3_avx512(u_vec, sb0, sb1, step0);
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T3P5) {
      s_even = _mm512_mask_blend_epi32(0xAAAAu, vtq_lut_b4_avx512(u_vec, sb0, sb1, step0),
                                                vtq_lut_b3_avx512(u_vec, sb0, sb1, step0));
    } else if constexpr (TYPE == vx::quant::vtq::kVTQ_T4) {
      s_even = vtq_lut_b4_avx512(u_vec, sb0, sb1, step0);
    } else {
      s_even = vtq_lut_b5_avx512(u_vec, sb0, sb1, step0);
    }

    mag[st] = _mm512_abs_epi8(s_even);
    neg_m[st] = _mm512_movepi8_mask(s_even) ^ _mm512_movepi8_mask(vinv);
    if (st < 3) {
      const __m512i u_raw = _mm512_xor_si512(u_vec, vinv);
      sb0 = _mm512_sub_epi64(_mm512_setzero_si512(), _mm512_and_si512(u_raw, _mm512_set1_epi64(1)));
      sb1 = _mm512_sub_epi64(_mm512_setzero_si512(),
                             _mm512_and_si512(_mm512_srli_epi64(u_raw, 8), _mm512_set1_epi64(1)));
    }
  }
}

template <int TYPE, int T>
VX_M5_AVX512BW_TARGET inline void up_blk128_i8_avx512(
    const uint8_t* up_blk_base, size_t row_bytes, int nb_lat,
    const int8_t* const xq_ptrs[T], const float* const xd_ptrs[T],
    float (*h_blk)[128]) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const __m512i v_ones = _mm512_set1_epi16(1);
  const __m512i v_zero = _mm512_setzero_si512();
  for (int m = 0; m < 128; m += 2) {
    if (m + 5 < 128) {
      pf_bytes_avx2(up_blk_base + static_cast<size_t>(m + 4) * row_bytes, 2 * row_bytes);
    }
    const uint8_t* row0 = up_blk_base + static_cast<size_t>(m) * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    float s0f[T], s1f[T];
    for (int r = 0; r < T; ++r) s0f[r] = s1f[r] = 0.0f;

    for (int b = 0; b < nb_lat; ++b) {
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const uint8_t* blk1 = row1 + static_cast<size_t>(b) * BB;
      const float d0 = 0.5f * h2f_avx2(blk0);
      const float d1 = 0.5f * h2f_avx2(blk1);
      __m512i mag[4];
      __mmask64 neg_m[4];
      vtq_decode_2blks_u8_avx512<TYPE>(blk0, blk1, mag, neg_m);

      __m512i acc[T];
      for (int r = 0; r < T; ++r) acc[r] = v_zero;
      for (int j = 0; j < 4; ++j) {
        const __m512i mv = mag[j];
        const __mmask64 nm = neg_m[j];
        const int xoff = b * 128 + j * 32;
        for (int r = 0; r < T; ++r) {
          const __m512i xv = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_ptrs[r] + xoff)));
          const __m512i sx = _mm512_mask_sub_epi8(xv, nm, v_zero, xv);
          acc[r] = _mm512_add_epi32(acc[r], _mm512_madd_epi16(_mm512_maddubs_epi16(mv, sx), v_ones));
        }
      }
      for (int r = 0; r < T; ++r) {
        const float xd = xd_ptrs[r][b];
        const int32_t sum0 = hsum8_i32_avx2(_mm512_castsi512_si256(acc[r]));
        const int32_t sum1 = hsum8_i32_avx2(_mm512_extracti64x4_epi64(acc[r], 1));
        s0f[r] += d0 * (static_cast<float>(sum0) * xd);
        s1f[r] += d1 * (static_cast<float>(sum1) * xd);
      }
    }
    for (int r = 0; r < T; ++r) {
      h_blk[r][m]     = s0f[r];
      h_blk[r][m + 1] = s1f[r];
    }
  }
}

template <int TYPE>
VX_M5_AVX512BW_TARGET inline void up_blk128_i8_multi_avx512(
    const uint8_t* up_blk_base, size_t row_bytes, int nb_lat,
    const int8_t* const* xq_ptrs, const float* const* xd_ptrs,
    int tn, float (*h_blk)[128]) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const __m512i v_ones = _mm512_set1_epi16(1);
  const __m512i v_zero = _mm512_setzero_si512();
  for (int m = 0; m < 128; m += 2) {
    if (m + 5 < 128) {
      pf_bytes_avx2(up_blk_base + static_cast<size_t>(m + 4) * row_bytes, 2 * row_bytes);
    }
    const uint8_t* row0 = up_blk_base + static_cast<size_t>(m) * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    float s0f[32], s1f[32];
    for (int r = 0; r < tn; ++r) s0f[r] = s1f[r] = 0.0f;

    for (int b = 0; b < nb_lat; ++b) {
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const uint8_t* blk1 = row1 + static_cast<size_t>(b) * BB;
      const float d0 = 0.5f * h2f_avx2(blk0);
      const float d1 = 0.5f * h2f_avx2(blk1);
      __m512i mag[4];
      __mmask64 neg_m[4];
      vtq_decode_2blks_u8_avx512<TYPE>(blk0, blk1, mag, neg_m);

      for (int c0 = 0; c0 < tn; c0 += 8) {
        const int cn = std::min(8, tn - c0);
        __m512i acc[8];
        for (int k = 0; k < cn; ++k) acc[k] = v_zero;
        for (int j = 0; j < 4; ++j) {
          const __m512i mv = mag[j];
          const __mmask64 nm = neg_m[j];
          const int xoff = b * 128 + j * 32;
          for (int k = 0; k < cn; ++k) {
            const __m512i xv = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_ptrs[c0 + k] + xoff)));
            const __m512i sx = _mm512_mask_sub_epi8(xv, nm, v_zero, xv);
            acc[k] = _mm512_add_epi32(acc[k], _mm512_madd_epi16(_mm512_maddubs_epi16(mv, sx), v_ones));
          }
        }
        for (int k = 0; k < cn; ++k) {
          const float xd = xd_ptrs[c0 + k][b];
          s0f[c0 + k] += d0 * (static_cast<float>(hsum8_i32_avx2(_mm512_castsi512_si256(acc[k]))) * xd);
          s1f[c0 + k] += d1 * (static_cast<float>(hsum8_i32_avx2(_mm512_extracti64x4_epi64(acc[k], 1))) * xd);
        }
      }
    }
    for (int r = 0; r < tn; ++r) {
      h_blk[r][m]     = s0f[r];
      h_blk[r][m + 1] = s1f[r];
    }
  }
}

template <int TYPE>
VX_M5_AVX512BW_TARGET void run_up_chunk_avx512(
    const CpuMoeTask& task, int b_start, int b_end, int D_lat, int exp_ff, float clamp_c, bool use_i8,
    const int32_t* cell_rows, const int8_t* x_q_all, const float* x_d_all, const float* x_rot_all,
    int8_t* h_q_task, float* h_d_task, float* h_rot_task, uint8_t* nz_task) noexcept {
  if (!use_i8) {
    run_up_chunk_avx2<TYPE>(task, b_start, b_end, D_lat, exp_ff, clamp_c, use_i8,
                            cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task, h_rot_task, nz_task);
    return;
  }
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int nb_lat = D_lat / 128;
  const int nb_ff = exp_ff / 128;
  const size_t row_bytes = static_cast<size_t>(nb_lat) * BB;
  const int nc = task.cell_end - task.cell_start;

  for (int b = b_start; b < b_end; ++b) {
    const uint8_t* up_blk_base = task.up_raw + static_cast<size_t>(b * 128) * row_bytes;
    uint8_t any_nz = 0;
    const int step_c = (nc >= 5) ? 32 : 4;
    for (int c0 = 0; c0 < nc; c0 += step_c) {
      const int tn = std::min(step_c, nc - c0);
      alignas(64) float h_blk[32][128];
      const int8_t* xq_ptrs[32] = {};
      const float* xd_ptrs[32] = {};
      for (int r = 0; r < tn; ++r) {
        const size_t row = static_cast<size_t>(cell_rows[task.cell_start + c0 + r]);
        xq_ptrs[r] = x_q_all + row * D_lat;
        xd_ptrs[r] = x_d_all + row * nb_lat;
      }
      if (tn >= 5) {
        up_blk128_i8_multi_avx512<TYPE>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, tn, h_blk);
      } else {
        switch (tn) {
          case 1: up_blk128_i8_avx512<TYPE, 1>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, h_blk); break;
          case 2: up_blk128_i8_avx512<TYPE, 2>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, h_blk); break;
          case 3: up_blk128_i8_avx512<TYPE, 3>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, h_blk); break;
          default: up_blk128_i8_avx512<TYPE, 4>(up_blk_base, row_bytes, nb_lat, xq_ptrs, xd_ptrs, h_blk); break;
        }
      }
      for (int r = 0; r < tn; ++r) {
        const size_t cell_slot = static_cast<size_t>(c0 + r);
        const bool nz = clamped_relu2_128_avx2(h_blk[r], clamp_c);
        if (nz) {
          any_nz = 1;
          if (task.w_dn_neuron_major) {
            std::memcpy(h_rot_task + cell_slot * exp_ff + static_cast<size_t>(b) * 128, h_blk[r], 128 * sizeof(float));
            h_d_task[cell_slot * nb_ff + b] = 1.0f;
          } else {
            (void)vtq_prepare_block_i8_avx2(h_blk[r],
                                            h_q_task + cell_slot * exp_ff + static_cast<size_t>(b) * 128,
                                            &h_d_task[cell_slot * nb_ff + b], true);
          }
        } else {
          h_d_task[cell_slot * nb_ff + b] = 0.0f;
          if (task.w_dn_neuron_major) {
            std::memset(h_rot_task + cell_slot * exp_ff + static_cast<size_t>(b) * 128, 0, 128 * sizeof(float));
          } else {
            std::memset(h_q_task + cell_slot * exp_ff + static_cast<size_t>(b) * 128, 0, 128);
          }
        }
      }
    }
    nz_task[b] = any_nz;
  }
}

template <int TYPE, int T>
VX_M5_AVX512BW_TARGET inline void down_rows_i8_avx512(
    const uint8_t* down_raw, size_t row_bytes, int d0, int d1,
    const int* nz_idx, const uint32_t* nz_rmask, int n_nz,
    const int8_t* const hq_ptrs[T], const float* const hd_ptrs[T],
    const float w_c[T], float* const out_ptrs[T]) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  constexpr uint32_t kFullMask = (1u << T) - 1u;
  const __m512i v_ones = _mm512_set1_epi16(1);
  const __m512i v_zero = _mm512_setzero_si512();
  const int pf_rows = (n_nz <= 8) ? 4 : 2;

  int i = d0;
  for (; i + 1 < d1; i += 2) {
    if (i + pf_rows + 1 < d1) {
      const uint8_t* pfr0 = down_raw + static_cast<size_t>(i + pf_rows) * row_bytes;
      const uint8_t* pfr1 = pfr0 + row_bytes;
      for (int k = 0; k < n_nz; ++k) {
        const size_t boff = static_cast<size_t>(nz_idx[k]) * BB;
        pf_vtq_blk_avx2(pfr0 + boff, BB);
        pf_vtq_blk_avx2(pfr1 + boff, BB);
      }
    }
    const uint8_t* row0 = down_raw + static_cast<size_t>(i) * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    float s0f[T], s1f[T];
    for (int r = 0; r < T; ++r) s0f[r] = s1f[r] = 0.0f;

    for (int k = 0; k < n_nz; ++k) {
      const int b = nz_idx[k];
      const uint32_t rm = nz_rmask[k];
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const uint8_t* blk1 = row1 + static_cast<size_t>(b) * BB;
      const float d0_s = 0.5f * h2f_avx2(blk0);
      const float d1_s = 0.5f * h2f_avx2(blk1);
      __m512i mag[4];
      __mmask64 neg_m[4];
      vtq_decode_2blks_u8_avx512<TYPE>(blk0, blk1, mag, neg_m);

      if (T == 1 || rm == kFullMask) {
        __m512i acc[T];
        for (int r = 0; r < T; ++r) acc[r] = v_zero;
        for (int j = 0; j < 4; ++j) {
          const __m512i mv = mag[j];
          const __mmask64 nm = neg_m[j];
          const int xoff = b * 128 + j * 32;
          for (int r = 0; r < T; ++r) {
            const __m512i xv = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hq_ptrs[r] + xoff)));
            const __m512i sx = _mm512_mask_sub_epi8(xv, nm, v_zero, xv);
            acc[r] = _mm512_add_epi32(acc[r], _mm512_madd_epi16(_mm512_maddubs_epi16(mv, sx), v_ones));
          }
        }
        for (int r = 0; r < T; ++r) {
          const float hd = hd_ptrs[r][b];
          s0f[r] += d0_s * (static_cast<float>(hsum8_i32_avx2(_mm512_castsi512_si256(acc[r]))) * hd);
          s1f[r] += d1_s * (static_cast<float>(hsum8_i32_avx2(_mm512_extracti64x4_epi64(acc[r], 1))) * hd);
        }
      } else {
        for (int r = 0; r < T; ++r) {
          if (!(rm & (1u << r))) continue;
          __m512i acc = v_zero;
          const int8_t* xqr = hq_ptrs[r] + b * 128;
          for (int j = 0; j < 4; ++j) {
            const __m512i xv = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqr + j * 32)));
            const __m512i sx = _mm512_mask_sub_epi8(xv, neg_m[j], v_zero, xv);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(mag[j], sx), v_ones));
          }
          const float hd = hd_ptrs[r][b];
          s0f[r] += d0_s * (static_cast<float>(hsum8_i32_avx2(_mm512_castsi512_si256(acc))) * hd);
          s1f[r] += d1_s * (static_cast<float>(hsum8_i32_avx2(_mm512_extracti64x4_epi64(acc, 1))) * hd);
        }
      }
    }
    for (int r = 0; r < T; ++r) {
      out_ptrs[r][i]     = w_c[r] * s0f[r];
      out_ptrs[r][i + 1] = w_c[r] * s1f[r];
    }
  }
  if (i < d1) {
    down_rows_i8_avx2<TYPE, T>(down_raw, row_bytes, i, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs);
  }
}

template <int TYPE>
VX_M5_AVX512BW_TARGET inline void down_rows_i8_multi_avx512(
    const uint8_t* down_raw, size_t row_bytes, int d0, int d1,
    const int* nz_idx, const uint32_t* nz_rmask, int n_nz,
    const int8_t* const* hq_ptrs, const float* const* hd_ptrs,
    const float* w_c, float* const* out_ptrs, int tn) noexcept {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const uint32_t full_mask = (tn == 32) ? 0xFFFFFFFFu : ((1u << tn) - 1u);
  const __m512i v_ones = _mm512_set1_epi16(1);
  const __m512i v_zero = _mm512_setzero_si512();
  const int pf_rows = (n_nz <= 8) ? 4 : 2;

  int i = d0;
  for (; i + 1 < d1; i += 2) {
    if (i + pf_rows + 1 < d1) {
      const uint8_t* pfr0 = down_raw + static_cast<size_t>(i + pf_rows) * row_bytes;
      const uint8_t* pfr1 = pfr0 + row_bytes;
      for (int k = 0; k < n_nz; ++k) {
        const size_t boff = static_cast<size_t>(nz_idx[k]) * BB;
        pf_vtq_blk_avx2(pfr0 + boff, BB);
        pf_vtq_blk_avx2(pfr1 + boff, BB);
      }
    }
    const uint8_t* row0 = down_raw + static_cast<size_t>(i) * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    float s0f[32], s1f[32];
    for (int r = 0; r < tn; ++r) s0f[r] = s1f[r] = 0.0f;

    for (int k = 0; k < n_nz; ++k) {
      const int b = nz_idx[k];
      const uint32_t rm = nz_rmask[k];
      const uint8_t* blk0 = row0 + static_cast<size_t>(b) * BB;
      const uint8_t* blk1 = row1 + static_cast<size_t>(b) * BB;
      const float d0_s = 0.5f * h2f_avx2(blk0);
      const float d1_s = 0.5f * h2f_avx2(blk1);
      __m512i mag[4];
      __mmask64 neg_m[4];
      vtq_decode_2blks_u8_avx512<TYPE>(blk0, blk1, mag, neg_m);

      if (rm == full_mask) {
        for (int c0 = 0; c0 < tn; c0 += 8) {
          const int cn = std::min(8, tn - c0);
          __m512i acc[8];
          for (int q = 0; q < cn; ++q) acc[q] = v_zero;
          for (int j = 0; j < 4; ++j) {
            const __m512i mv = mag[j];
            const __mmask64 nm = neg_m[j];
            const int xoff = b * 128 + j * 32;
            for (int q = 0; q < cn; ++q) {
              const __m512i xv = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hq_ptrs[c0 + q] + xoff)));
              const __m512i sx = _mm512_mask_sub_epi8(xv, nm, v_zero, xv);
              acc[q] = _mm512_add_epi32(acc[q], _mm512_madd_epi16(_mm512_maddubs_epi16(mv, sx), v_ones));
            }
          }
          for (int q = 0; q < cn; ++q) {
            const float hd = hd_ptrs[c0 + q][b];
            s0f[c0 + q] += d0_s * (static_cast<float>(hsum8_i32_avx2(_mm512_castsi512_si256(acc[q]))) * hd);
            s1f[c0 + q] += d1_s * (static_cast<float>(hsum8_i32_avx2(_mm512_extracti64x4_epi64(acc[q], 1))) * hd);
          }
        }
      } else {
        uint32_t m = rm;
        while (m) {
          const int r = __builtin_ctz(m);
          m &= (m - 1u);
          __m512i acc = v_zero;
          const int8_t* xqr = hq_ptrs[r] + b * 128;
          for (int j = 0; j < 4; ++j) {
            const __m512i xv = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqr + j * 32)));
            const __m512i sx = _mm512_mask_sub_epi8(xv, neg_m[j], v_zero, xv);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(mag[j], sx), v_ones));
          }
          const float hd = hd_ptrs[r][b];
          s0f[r] += d0_s * (static_cast<float>(hsum8_i32_avx2(_mm512_castsi512_si256(acc))) * hd);
          s1f[r] += d1_s * (static_cast<float>(hsum8_i32_avx2(_mm512_extracti64x4_epi64(acc, 1))) * hd);
        }
      }
    }
    for (int r = 0; r < tn; ++r) {
      out_ptrs[r][i]     = w_c[r] * s0f[r];
      out_ptrs[r][i + 1] = w_c[r] * s1f[r];
    }
  }
  if (i < d1) {
    down_rows_i8_multi_avx2<TYPE>(down_raw, row_bytes, i, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs, tn);
  }
}

template <int TYPE>
VX_M5_AVX512BW_TARGET void run_down_chunk_avx512(
    const CpuMoeTask& task, int cell_base, int d0, int d1, int D_lat, int exp_ff, bool use_i8,
    const float* cell_w, const int8_t* h_q_task, const float* h_d_task, const float* h_rot_task,
    const uint8_t* nz_task, float* cell_out, int* nz_idx, uint32_t* nz_rmask) noexcept {
  if (!use_i8) {
    run_down_chunk_avx2<TYPE>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                              cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out, nz_idx, nz_rmask);
    return;
  }
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  const int nb_ff = exp_ff / 128;
  const size_t row_bytes = static_cast<size_t>(nb_ff) * BB;
  const int nc = task.cell_end - task.cell_start;

  const int step_c = (nc >= 5) ? 32 : 4;
  for (int c0 = 0; c0 < nc; c0 += step_c) {
    const int tn = std::min(step_c, nc - c0);
    int n_nz = 0;
    for (int b = 0; b < nb_ff; ++b) {
      if (!nz_task[b]) continue;
      uint32_t rm = 0;
      for (int r = 0; r < tn; ++r) {
        if (h_d_task[static_cast<size_t>(c0 + r) * nb_ff + b] > 0.0f) rm |= (1u << r);
      }
      if (rm != 0) {
        nz_idx[n_nz] = b;
        nz_rmask[n_nz] = rm;
        ++n_nz;
      }
    }
    if (n_nz == 0) {
      const size_t span = static_cast<size_t>(d1 - d0) * sizeof(float);
      for (int r = 0; r < tn; ++r) {
        std::memset(cell_out + static_cast<size_t>(cell_base + c0 + r) * D_lat + d0, 0, span);
      }
      continue;
    }
    float w_c[32] = {};
    float* out_ptrs[32] = {};
    const int8_t* hq_ptrs[32] = {};
    const float* hd_ptrs[32] = {};
    for (int r = 0; r < tn; ++r) {
      w_c[r] = cell_w[task.cell_start + c0 + r];
      out_ptrs[r] = cell_out + static_cast<size_t>(cell_base + c0 + r) * D_lat;
      const size_t slot = static_cast<size_t>(c0 + r);
      hq_ptrs[r] = h_q_task + slot * exp_ff;
      hd_ptrs[r] = h_d_task + slot * nb_ff;
    }
    if (tn >= 5) {
      down_rows_i8_multi_avx512<TYPE>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz,
                                      hq_ptrs, hd_ptrs, w_c, out_ptrs, tn);
    } else {
      switch (tn) {
        case 1: down_rows_i8_avx512<TYPE, 1>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs); break;
        case 2: down_rows_i8_avx512<TYPE, 2>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs); break;
        case 3: down_rows_i8_avx512<TYPE, 3>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs); break;
        default: down_rows_i8_avx512<TYPE, 4>(task.down_raw, row_bytes, d0, d1, nz_idx, nz_rmask, n_nz, hq_ptrs, hd_ptrs, w_c, out_ptrs); break;
      }
    }
  }
}
#endif

void prepare_x_row_avx2(const float* src_row, int D_lat, bool use_i8,
                        int8_t* dst_q, float* dst_d, float* dst_rot) noexcept {
  const int nb = D_lat / 128;
  if (use_i8) {
    for (int b = 0; b < nb; ++b) {
      vtq_prepare_block_i8_avx2(src_row + static_cast<size_t>(b) * 128,
                                dst_q + static_cast<size_t>(b) * 128, &dst_d[b], true);
    }
  } else {
    for (int b = 0; b < nb; ++b) {
      vtq_prepare_block_f32_avx2(src_row + static_cast<size_t>(b) * 128,
                                 dst_rot + static_cast<size_t>(b) * 128, true);
    }
  }
}

void reduce_cells_avx2(const float* cell_out, const int32_t* compact_rows, int total_cells,
                       int R, int D_lat, int d0, int d1, float* z_out, bool zero_z) noexcept {
  const int n = d1 - d0;
  if (zero_z) {
    const __m256 z = _mm256_setzero_ps();
    for (int r = 0; r < R; ++r) {
      float* dst = z_out + static_cast<size_t>(r) * D_lat + d0;
      int i = 0;
      for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i, z);
        _mm256_storeu_ps(dst + i + 8, z);
      }
      for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, z);
      for (; i < n; ++i) dst[i] = 0.0f;
    }
  }
  for (int s = 0; s < total_cells; ++s) {
    float* dst = z_out + static_cast<size_t>(compact_rows[s]) * D_lat + d0;
    const float* src = cell_out + static_cast<size_t>(s) * D_lat + d0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
      _mm256_storeu_ps(dst + i + 0,  _mm256_add_ps(_mm256_loadu_ps(dst + i + 0),  _mm256_loadu_ps(src + i + 0)));
      _mm256_storeu_ps(dst + i + 8,  _mm256_add_ps(_mm256_loadu_ps(dst + i + 8),  _mm256_loadu_ps(src + i + 8)));
      _mm256_storeu_ps(dst + i + 16, _mm256_add_ps(_mm256_loadu_ps(dst + i + 16), _mm256_loadu_ps(src + i + 16)));
      _mm256_storeu_ps(dst + i + 24, _mm256_add_ps(_mm256_loadu_ps(dst + i + 24), _mm256_loadu_ps(src + i + 24)));
    }
    for (; i + 8 <= n; i += 8) {
      _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif  // defined(VX_M5_X86)

void prepare_x_row_scalar(const float* src_row, int D_lat, bool use_i8,
                          int8_t* dst_q, float* dst_d, float* dst_rot) noexcept {
  const int nb = D_lat / 128;
  if (use_i8) {
    for (int b = 0; b < nb; ++b) {
      vtq_prepare_block_i8_scalar(src_row + static_cast<size_t>(b) * 128,
                                  dst_q + static_cast<size_t>(b) * 128, &dst_d[b], true);
    }
  } else {
    for (int b = 0; b < nb; ++b) {
      vtq_prepare_block_f32_scalar(src_row + static_cast<size_t>(b) * 128,
                                   dst_rot + static_cast<size_t>(b) * 128, true);
    }
  }
}

inline bool m5_has_avx512bw_runtime() noexcept {
#if defined(VX_M5_X86) && (defined(__GNUC__) || defined(__clang__))
  static const bool on = []() {
    if (const char* e = std::getenv("VX_M5_CPU_AVX512"); e && *e && std::atoi(e) == 0) return false;
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
  }();
  return on;
#else
  return false;
#endif
}

void dispatch_up_chunk(bool use_avx2, const CpuMoeTask& task,
                       int b_start, int b_end, int D_lat, int exp_ff, float clamp_c, bool use_i8,
                       const int32_t* cell_rows,
                       const int8_t* x_q_all, const float* x_d_all, const float* x_rot_all,
                       int8_t* h_q_task, float* h_d_task, float* h_rot_task, uint8_t* nz_task) noexcept {
#if defined(VX_M5_X86)
#if defined(__GNUC__) || defined(__clang__)
  if (use_avx2 && use_i8 && m5_has_avx512bw_runtime()) {
    switch (task.vtype_up) {
      case vx::quant::vtq::kVTQ_T2:   run_up_chunk_avx512<vx::quant::vtq::kVTQ_T2>(task, b_start, b_end, D_lat, exp_ff, clamp_c, use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task, h_rot_task, nz_task); return;
      case vx::quant::vtq::kVTQ_T2P5: run_up_chunk_avx512<vx::quant::vtq::kVTQ_T2P5>(task, b_start, b_end, D_lat, exp_ff, clamp_c, use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task, h_rot_task, nz_task); return;
      case vx::quant::vtq::kVTQ_T3:   run_up_chunk_avx512<vx::quant::vtq::kVTQ_T3>(task, b_start, b_end, D_lat, exp_ff, clamp_c, use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task, h_rot_task, nz_task); return;
      case vx::quant::vtq::kVTQ_T3P5: run_up_chunk_avx512<vx::quant::vtq::kVTQ_T3P5>(task, b_start, b_end, D_lat, exp_ff, clamp_c, use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task, h_rot_task, nz_task); return;
      case vx::quant::vtq::kVTQ_T4:   run_up_chunk_avx512<vx::quant::vtq::kVTQ_T4>(task, b_start, b_end, D_lat, exp_ff, clamp_c, use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task, h_rot_task, nz_task); return;
      case vx::quant::vtq::kVTQ_T5:   run_up_chunk_avx512<vx::quant::vtq::kVTQ_T5>(task, b_start, b_end, D_lat, exp_ff, clamp_c, use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task, h_rot_task, nz_task); return;
      default: return;
    }
  }
#endif
  if (use_avx2) {
    switch (task.vtype_up) {
      case vx::quant::vtq::kVTQ_T2:
        run_up_chunk_avx2<vx::quant::vtq::kVTQ_T2>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                   use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                   h_rot_task, nz_task);
        return;
      case vx::quant::vtq::kVTQ_T2P5:
        run_up_chunk_avx2<vx::quant::vtq::kVTQ_T2P5>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                     use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                     h_rot_task, nz_task);
        return;
      case vx::quant::vtq::kVTQ_T3:
        run_up_chunk_avx2<vx::quant::vtq::kVTQ_T3>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                   use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                   h_rot_task, nz_task);
        return;
      case vx::quant::vtq::kVTQ_T3P5:
        run_up_chunk_avx2<vx::quant::vtq::kVTQ_T3P5>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                     use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                     h_rot_task, nz_task);
        return;
      case vx::quant::vtq::kVTQ_T4:
        run_up_chunk_avx2<vx::quant::vtq::kVTQ_T4>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                   use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                   h_rot_task, nz_task);
        return;
      case vx::quant::vtq::kVTQ_T5:
        run_up_chunk_avx2<vx::quant::vtq::kVTQ_T5>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                   use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                   h_rot_task, nz_task);
        return;
      default:
        return;
    }
  }
#else
  (void)use_avx2;
#endif
  switch (task.vtype_up) {
    case vx::quant::vtq::kVTQ_T2:
      run_up_chunk_scalar<vx::quant::vtq::kVTQ_T2>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                   use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                   h_rot_task, nz_task);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      run_up_chunk_scalar<vx::quant::vtq::kVTQ_T2P5>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                     use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                     h_rot_task, nz_task);
      break;
    case vx::quant::vtq::kVTQ_T3:
      run_up_chunk_scalar<vx::quant::vtq::kVTQ_T3>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                   use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                   h_rot_task, nz_task);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      run_up_chunk_scalar<vx::quant::vtq::kVTQ_T3P5>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                     use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                     h_rot_task, nz_task);
      break;
    case vx::quant::vtq::kVTQ_T4:
      run_up_chunk_scalar<vx::quant::vtq::kVTQ_T4>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                   use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                   h_rot_task, nz_task);
      break;
    case vx::quant::vtq::kVTQ_T5:
      run_up_chunk_scalar<vx::quant::vtq::kVTQ_T5>(task, b_start, b_end, D_lat, exp_ff, clamp_c,
                                                   use_i8, cell_rows, x_q_all, x_d_all, x_rot_all, h_q_task, h_d_task,
                                                   h_rot_task, nz_task);
      break;
    default:
      break;
  }
}

void dispatch_down_chunk(bool use_avx2, const CpuMoeTask& task, int cell_base,
                         int d0, int d1, int D_lat, int exp_ff, bool use_i8,
                         const float* cell_w,
                         const int8_t* h_q_task, const float* h_d_task, const float* h_rot_task,
                         const uint8_t* nz_task, float* cell_out) noexcept {
  if (task.w_dn_neuron_major) {
    switch (task.vtype_down) {
      case vx::quant::vtq::kVTQ_T2:
        run_down_chunk_nm_scalar<vx::quant::vtq::kVTQ_T2>(task, cell_base, d0, d1, D_lat, exp_ff,
                                                          cell_w, h_d_task, h_rot_task, nz_task, cell_out);
        return;
      case vx::quant::vtq::kVTQ_T2P5:
        run_down_chunk_nm_scalar<vx::quant::vtq::kVTQ_T2P5>(task, cell_base, d0, d1, D_lat, exp_ff,
                                                            cell_w, h_d_task, h_rot_task, nz_task, cell_out);
        return;
      case vx::quant::vtq::kVTQ_T3:
        run_down_chunk_nm_scalar<vx::quant::vtq::kVTQ_T3>(task, cell_base, d0, d1, D_lat, exp_ff,
                                                          cell_w, h_d_task, h_rot_task, nz_task, cell_out);
        return;
      case vx::quant::vtq::kVTQ_T3P5:
        run_down_chunk_nm_scalar<vx::quant::vtq::kVTQ_T3P5>(task, cell_base, d0, d1, D_lat, exp_ff,
                                                            cell_w, h_d_task, h_rot_task, nz_task, cell_out);
        return;
      case vx::quant::vtq::kVTQ_T4:
        run_down_chunk_nm_scalar<vx::quant::vtq::kVTQ_T4>(task, cell_base, d0, d1, D_lat, exp_ff,
                                                          cell_w, h_d_task, h_rot_task, nz_task, cell_out);
        return;
      case vx::quant::vtq::kVTQ_T5:
        run_down_chunk_nm_scalar<vx::quant::vtq::kVTQ_T5>(task, cell_base, d0, d1, D_lat, exp_ff,
                                                          cell_w, h_d_task, h_rot_task, nz_task, cell_out);
        return;
      default:
        return;
    }
  }
#if defined(VX_M5_X86)
  if (use_avx2) {
    const int nb_ff = exp_ff / 128;
    int nz_idx_stack[256];
    uint32_t nz_rmask_stack[256];
    thread_local std::vector<int> nz_idx_heap;
    thread_local std::vector<uint32_t> nz_rmask_heap;
    int* nz_idx = nz_idx_stack;
    uint32_t* nz_rmask = nz_rmask_stack;
    if (nb_ff > 256) {
      nz_idx_heap.resize(static_cast<size_t>(nb_ff));
      nz_rmask_heap.resize(static_cast<size_t>(nb_ff));
      nz_idx = nz_idx_heap.data();
      nz_rmask = nz_rmask_heap.data();
    }
#if defined(__GNUC__) || defined(__clang__)
    if (use_i8 && m5_has_avx512bw_runtime()) {
      switch (task.vtype_down) {
        case vx::quant::vtq::kVTQ_T2:   run_down_chunk_avx512<vx::quant::vtq::kVTQ_T2>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8, cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out, nz_idx, nz_rmask); return;
        case vx::quant::vtq::kVTQ_T2P5: run_down_chunk_avx512<vx::quant::vtq::kVTQ_T2P5>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8, cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out, nz_idx, nz_rmask); return;
        case vx::quant::vtq::kVTQ_T3:   run_down_chunk_avx512<vx::quant::vtq::kVTQ_T3>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8, cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out, nz_idx, nz_rmask); return;
        case vx::quant::vtq::kVTQ_T3P5: run_down_chunk_avx512<vx::quant::vtq::kVTQ_T3P5>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8, cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out, nz_idx, nz_rmask); return;
        case vx::quant::vtq::kVTQ_T4:   run_down_chunk_avx512<vx::quant::vtq::kVTQ_T4>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8, cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out, nz_idx, nz_rmask); return;
        case vx::quant::vtq::kVTQ_T5:   run_down_chunk_avx512<vx::quant::vtq::kVTQ_T5>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8, cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out, nz_idx, nz_rmask); return;
        default: return;
      }
    }
#endif
    switch (task.vtype_down) {
      case vx::quant::vtq::kVTQ_T2:
        run_down_chunk_avx2<vx::quant::vtq::kVTQ_T2>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                     cell_w, h_q_task, h_d_task, h_rot_task, nz_task,
                                                     cell_out, nz_idx, nz_rmask);
        return;
      case vx::quant::vtq::kVTQ_T2P5:
        run_down_chunk_avx2<vx::quant::vtq::kVTQ_T2P5>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                       cell_w, h_q_task, h_d_task, h_rot_task, nz_task,
                                                       cell_out, nz_idx, nz_rmask);
        return;
      case vx::quant::vtq::kVTQ_T3:
        run_down_chunk_avx2<vx::quant::vtq::kVTQ_T3>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                     cell_w, h_q_task, h_d_task, h_rot_task, nz_task,
                                                     cell_out, nz_idx, nz_rmask);
        return;
      case vx::quant::vtq::kVTQ_T3P5:
        run_down_chunk_avx2<vx::quant::vtq::kVTQ_T3P5>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                       cell_w, h_q_task, h_d_task, h_rot_task, nz_task,
                                                       cell_out, nz_idx, nz_rmask);
        return;
      case vx::quant::vtq::kVTQ_T4:
        run_down_chunk_avx2<vx::quant::vtq::kVTQ_T4>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                     cell_w, h_q_task, h_d_task, h_rot_task, nz_task,
                                                     cell_out, nz_idx, nz_rmask);
        return;
      case vx::quant::vtq::kVTQ_T5:
        run_down_chunk_avx2<vx::quant::vtq::kVTQ_T5>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                     cell_w, h_q_task, h_d_task, h_rot_task, nz_task,
                                                     cell_out, nz_idx, nz_rmask);
        return;
      default:
        return;
    }
  }
#else
  (void)use_avx2;
#endif
  switch (task.vtype_down) {
    case vx::quant::vtq::kVTQ_T2:
      run_down_chunk_scalar<vx::quant::vtq::kVTQ_T2>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                     cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      run_down_chunk_scalar<vx::quant::vtq::kVTQ_T2P5>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                       cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out);
      break;
    case vx::quant::vtq::kVTQ_T3:
      run_down_chunk_scalar<vx::quant::vtq::kVTQ_T3>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                     cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      run_down_chunk_scalar<vx::quant::vtq::kVTQ_T3P5>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                       cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out);
      break;
    case vx::quant::vtq::kVTQ_T4:
      run_down_chunk_scalar<vx::quant::vtq::kVTQ_T4>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                     cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out);
      break;
    case vx::quant::vtq::kVTQ_T5:
      run_down_chunk_scalar<vx::quant::vtq::kVTQ_T5>(task, cell_base, d0, d1, D_lat, exp_ff, use_i8,
                                                     cell_w, h_q_task, h_d_task, h_rot_task, nz_task, cell_out);
      break;
    default:
      break;
  }
}

// ============================================================================================================
// Physical Core & NUMA Topology Discovery (Linux sysfs + portable platform::cpu_info fallback)
// ============================================================================================================

struct WorkerCore {
  int cpu_id = -1;
  int package = 0;
  int numa_node = 0;
#if !defined(__linux__)
  vx::platform::LogicalCpu platform_cpu{};
#endif
};

// Reorder a list of physical cores round-robin across their NUMA nodes for balanced memory bandwidth.
#if defined(__linux__)
inline int read_l3_domain_key_linux(int cpu_id) {
  if (cpu_id < 0) return cpu_id;
  std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/cache/index3/shared_cpu_list");
  std::string line;
  if (!f.good() || !std::getline(f, line) || line.empty()) return cpu_id;
  int first = cpu_id;
  size_t pos = 0;
  while (pos < line.size() && !std::isdigit(static_cast<unsigned char>(line[pos]))) ++pos;
  if (pos < line.size()) {
    first = std::atoi(line.c_str() + pos);
  }
  return first;
}
#endif

std::vector<WorkerCore> round_robin_by_numa(const std::vector<WorkerCore>& in) {
  std::map<int, std::vector<WorkerCore>> by_node;
  for (const auto& c : in) by_node[c.numa_node].push_back(c);
  for (auto& [nd, vec] : by_node) {
    (void)nd;
    std::sort(vec.begin(), vec.end(), [](const WorkerCore& a, const WorkerCore& b) { return a.cpu_id < b.cpu_id; });
#if defined(__linux__)
    // Spread cores round-robin across L3 cache / CCD domains so sub-full pools (e.g. cgroup-capped 56t on
    // 128-core EPYC) and reserved copy-pool cores saturate ALL CCD->IOD GMI2 links & L3 slices (+78% DDR4 BW!).
    std::map<int, std::vector<WorkerCore>> by_l3;
    for (const auto& c : vec) by_l3[read_l3_domain_key_linux(c.cpu_id)].push_back(c);
    if (by_l3.size() >= 2) {
      std::vector<int> keys;
      keys.reserve(by_l3.size());
      for (const auto& kv : by_l3) keys.push_back(kv.first);
      if (keys.size() >= 8) {
        // On multi-CCX-per-CCD topologies (e.g. EPYC Rome 2 CCXs/CCD), visit even domains first so the
        // first 4 reserved cores and initial workers span distinct physical CCDs before doubling up.
        std::vector<int> reord;
        reord.reserve(keys.size());
        for (size_t i = 0; i < keys.size(); i += 2) reord.push_back(keys[i]);
        for (size_t i = 1; i < keys.size(); i += 2) reord.push_back(keys[i]);
        keys = std::move(reord);
      }
      std::vector<WorkerCore> spread;
      spread.reserve(vec.size());
      size_t kidx = 0;
      bool kany = true;
      while (kany) {
        kany = false;
        for (int k : keys) {
          const auto& gv = by_l3[k];
          if (kidx < gv.size()) {
            spread.push_back(gv[kidx]);
            kany = true;
          }
        }
        ++kidx;
      }
      vec = std::move(spread);
    }
#endif
  }
  std::vector<WorkerCore> out;
  out.reserve(in.size());
  size_t idx = 0;
  bool any = true;
  while (any) {
    any = false;
    for (auto& [nd, vec] : by_node) {
      (void)nd;
      if (idx < vec.size()) {
        out.push_back(vec[idx]);
        any = true;
      }
    }
    ++idx;
  }
  return out;
}

#if defined(__linux__)

std::string read_sysfs_text(const std::filesystem::path& p) {
  std::ifstream f(p);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  std::string s = ss.str();
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  return s;
}

int read_sysfs_int(const std::filesystem::path& p, int dflt) {
  const std::string s = read_sysfs_text(p);
  if (s.empty()) return dflt;
  char* end = nullptr;
  const long v = std::strtol(s.c_str(), &end, 10);
  if (end == s.c_str()) return dflt;
  return static_cast<int>(v);
}

std::vector<int> parse_linux_cpulist(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    const size_t dash = tok.find('-');
    if (dash == std::string::npos) {
      out.push_back(std::atoi(tok.c_str()));
    } else {
      const int a = std::atoi(tok.substr(0, dash).c_str());
      const int b = std::atoi(tok.substr(dash + 1).c_str());
      if (a <= b && (b - a) < 4096) {
        for (int c = a; c <= b; ++c) out.push_back(c);
      }
    }
  }
  return out;
}

std::vector<WorkerCore> discover_physical_cores_linux(int& current_pkg_out,
                                                     std::vector<WorkerCore>* smt_sibs_out = nullptr) {
  namespace fs = std::filesystem;
  current_pkg_out = -1;

  // 1. Read NUMA node -> CPU mapping from /sys/devices/system/node/node*/cpulist
  std::map<int, int> cpu_to_node;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/sys/devices/system/node",
                                                  fs::directory_options::skip_permission_denied, ec)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("node", 0) != 0 || name.size() < 5 || !std::isdigit(static_cast<unsigned char>(name[4]))) continue;
    const int nd = std::atoi(name.c_str() + 4);
    for (int cpu : parse_linux_cpulist(read_sysfs_text(entry.path() / "cpulist"))) {
      cpu_to_node[cpu] = nd;
    }
  }

  // 2. Intersect online CPUs with current process affinity mask
  std::set<int> allowed;
  {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
      for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask)) allowed.insert(c);
      }
    }
  }
  std::vector<int> online = parse_linux_cpulist(read_sysfs_text("/sys/devices/system/cpu/online"));
  std::vector<int> candidates;
  if (!online.empty()) {
    for (int c : online) {
      if (allowed.empty() || allowed.count(c)) candidates.push_back(c);
    }
  } else {
    candidates.assign(allowed.begin(), allowed.end());
  }
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

  const int cur_cpu = ::sched_getcpu();
  const fs::path cpu_base = "/sys/devices/system/cpu";

  // 3. Deduplicate SMT siblings using thread_siblings_list (first allowed sibling per physical core)
  std::set<int> seen_sibling_key;
  std::set<std::pair<int, int>> seen_pkg_core;
  std::vector<WorkerCore> phys;
  for (int id : candidates) {
    const fs::path topo = cpu_base / ("cpu" + std::to_string(id)) / "topology";
    const int pkg = read_sysfs_int(topo / "physical_package_id", 0);
    if (id == cur_cpu) current_pkg_out = pkg;

    WorkerCore wc;
    wc.cpu_id = id;
    wc.package = pkg;
    wc.numa_node = cpu_to_node.count(id) ? cpu_to_node[id] : 0;

    bool is_smt = false;
    const std::vector<int> sibs = parse_linux_cpulist(read_sysfs_text(topo / "thread_siblings_list"));
    if (!sibs.empty()) {
      const int min_sib = *std::min_element(sibs.begin(), sibs.end());
      if (!seen_sibling_key.insert(min_sib).second) is_smt = true;
    } else {
      const int core_id = read_sysfs_int(topo / "core_id", id);
      if (!seen_pkg_core.insert({pkg, core_id}).second) is_smt = true;
    }
    if (is_smt) {
      if (smt_sibs_out) smt_sibs_out->push_back(wc);
      continue;
    }
    phys.push_back(wc);
  }
  return phys;
}

#else

std::vector<WorkerCore> discover_physical_cores_portable(int& current_pkg_out) {
  current_pkg_out = 0;
  const vx::platform::CpuInfo ci = vx::platform::cpu_info();
  std::set<int> seen_core;
  std::vector<WorkerCore> phys;
  // Prefer Performance cores first on hybrid CPUs
  for (int pass = 0; pass < 2; ++pass) {
    for (const auto& lc : ci.cpus) {
      const bool is_e = (lc.kind == vx::platform::CoreKind::Efficiency);
      if ((pass == 0 && is_e) || (pass == 1 && !is_e)) continue;
      if (!seen_core.insert(lc.core).second) continue;
      WorkerCore wc;
      wc.cpu_id = lc.id;
      wc.package = (lc.package >= 0) ? lc.package : 0;
      wc.numa_node = (lc.numa_node >= 0) ? lc.numa_node : 0;
      wc.platform_cpu = lc;
      phys.push_back(wc);
    }
  }
  return phys;
}

#endif

void select_worker_topology(int gpu_numa_node, int n_threads_req, bool reserve_copy_cores,
                            std::vector<WorkerCore>& selected_out,
                            std::vector<int>& numa_nodes_out,
                            std::vector<int>& reserved_cpus_out) {
  reserved_cpus_out.clear();
  int cur_pkg = -1;
  std::vector<WorkerCore> smt_sibs;
#if defined(__linux__)
  std::vector<WorkerCore> phys = discover_physical_cores_linux(cur_pkg, &smt_sibs);
#else
  std::vector<WorkerCore> phys = discover_physical_cores_portable(cur_pkg);
#endif

  int env_threads = 0;
  if (const auto env_s = vx::platform::env_utf8("VX_M5_CPU_THREADS"); env_s && !env_s->empty()) {
    if (const auto parsed = parse_m5_auto_positive_int_env("VX_M5_CPU_THREADS", env_s->c_str(),
                                                           /*allow_zero_as_auto=*/true)) {
      env_threads = *parsed;
    }
  }
  const int explicit_threads = (env_threads > 0) ? env_threads : n_threads_req;

  if (phys.empty()) {
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int want = (explicit_threads > 0) ? std::min(explicit_threads, hw) : std::min(32, hw);
    selected_out.clear();
    selected_out.reserve(static_cast<size_t>(want));
    const int fallback_nd = (gpu_numa_node >= 0) ? gpu_numa_node : 0;
    for (int i = 0; i < want; ++i) {
      WorkerCore wc;
      wc.cpu_id = -1;
      wc.package = 0;
      wc.numa_node = fallback_nd;
      selected_out.push_back(wc);
    }
    numa_nodes_out = {fallback_nd};
    return;
  }

  // Determine preferred socket (package) from gpu_numa_node, falling back to calling thread's socket.
  int target_pkg = -1;
  if (gpu_numa_node >= 0) {
    for (const auto& c : phys) {
      if (c.numa_node == gpu_numa_node) {
        target_pkg = c.package;
        break;
      }
    }
  }
  if (target_pkg < 0) {
    if (cur_pkg >= 0) {
      for (const auto& c : phys) {
        if (c.package == cur_pkg) {
          target_pkg = cur_pkg;
          break;
        }
      }
    }
    if (target_pkg < 0) target_pkg = phys[0].package;
  }

  std::vector<WorkerCore> local_all, remote_all;
  for (const auto& c : phys) {
    if (c.package == target_pkg) local_all.push_back(c);
    else remote_all.push_back(c);
  }
  local_all = round_robin_by_numa(local_all);

  // Reserve 2 cores on the GPU's NUMA node for CUDA / main thread when local socket has >= 16 physical cores.
  int reserve_node = local_all[0].numa_node;
  if (gpu_numa_node >= 0) {
    for (const auto& c : local_all) {
      if (c.numa_node == gpu_numa_node) {
        reserve_node = gpu_numa_node;
        break;
      }
    }
  }

  const int total_phys = static_cast<int>(phys.size());
  const int n_reserve = reserve_copy_cores
                            ? ((total_phys >= 32) ? 4 : ((local_all.size() >= 16) ? 2 : 0))
                            : 0;
  std::vector<WorkerCore> local_reserved, local_usable;
  for (const auto& c : local_all) {
    if (static_cast<int>(local_reserved.size()) < n_reserve && c.numa_node == reserve_node) {
      local_reserved.push_back(c);
    } else {
      local_usable.push_back(c);
    }
  }
  // If reserve_node had fewer than n_reserve cores, complete reservation from other local cores.
  while (static_cast<int>(local_reserved.size()) < n_reserve && local_usable.size() > 1) {
    local_reserved.push_back(local_usable.front());
    local_usable.erase(local_usable.begin());
  }

  local_usable = round_robin_by_numa(local_usable);
  remote_all = round_robin_by_numa(remote_all);

  const int local_cnt = static_cast<int>(local_all.size());
  const int total_logical = total_phys + static_cast<int>(smt_sibs.size());
  std::set<int> pkg_set;
  for (const auto& c : phys) pkg_set.insert(c.package);
  const int n_pkgs = static_cast<int>(pkg_set.size());
  // On dual-socket low-core-count Xeons (e.g. 2x Xeon Silver 4114: 20 phys / 40 log, 12 DDR4 ch),
  // 20 physical cores lack enough LFBs to saturate all 12 DDR4 channels; 32 threads (20 phys + 12 SMT)
  // jumps measured DDR4 read bandwidth from 84.9 GB/s to 120.3 GB/s (+42%) while leaving 8 SMT threads for CUDA!
  int smt_auto = (n_pkgs >= 2 && total_phys <= 24 && !smt_sibs.empty()) ? 1 : 0;
  if (const auto e_smt = vx::platform::env_utf8("VX_M5_CPU_SMT"); e_smt && !e_smt->empty()) {
    smt_auto = (std::atoi(e_smt->c_str()) != 0) ? 1 : 0;
  }

  int cg_quota_cores = 0;
#if defined(__linux__)
  {
    auto read_first_line = [](const char* path) -> std::string {
      std::ifstream ifs(path);
      std::string line;
      if (ifs.good()) std::getline(ifs, line);
      return line;
    };
    const std::string c2 = read_first_line("/sys/fs/cgroup/cpu.max");
    if (!c2.empty() && c2.rfind("max", 0) != 0) {
      std::istringstream iss(c2);
      long long q = 0, p = 0;
      if ((iss >> q >> p) && q > 0 && p > 0) {
        cg_quota_cores = static_cast<int>(q / p);
      }
    }
    if (cg_quota_cores <= 0) {
      const std::string q1 = read_first_line("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
      const std::string p1 = read_first_line("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
      if (!q1.empty() && !p1.empty()) {
        const long long q = std::atoll(q1.c_str());
        const long long p = std::atoll(p1.c_str());
        if (q > 0 && p > 0) cg_quota_cores = static_cast<int>(q / p);
      }
    }
  }
#endif

  int want = 0;
  if (explicit_threads > 0) {
    const int cap = (smt_auto || explicit_threads > total_phys) ? std::min(64, total_logical) : total_phys;
    want = std::clamp(explicit_threads, 1, cap);
  } else if (cg_quota_cores > 0 && cg_quota_cores < total_phys) {
    // Respect Linux cgroup v1/v2 CFS bandwidth quota with headroom for CUDA driver / main / copy / promo threads
    // so spin-waiting workers never trigger 50ms CFS throttle stalls!
    const int cg_res = std::clamp(cg_quota_cores / 12, 3, 6);
    int safe = std::clamp(cg_quota_cores - cg_res, 1, 64);
    if (!remote_all.empty() && safe >= 4 && (safe & 1) != 0) --safe;  // even split across dual-socket NUMA nodes
    want = std::min(safe, total_phys);
  } else if (smt_auto) {
    want = std::clamp(std::min(32, total_logical - 8), total_phys, std::min(64, total_logical));
    if (cg_quota_cores > 0) {
      const int cg_res = std::clamp(cg_quota_cores / 12, 3, 6);
      want = std::min(want, std::max(1, cg_quota_cores - cg_res));
    }
  } else {
    // Use all available physical cores across sockets (reserving GPU-local cores for CUDA/main/promo)
    // to unlock full multi-socket DDR4 bandwidth (e.g. 60 cores / 16 DDR4 channels on dual EPYC 7452).
    want = std::clamp(total_phys - n_reserve, 1, 64);
  }

  smt_sibs = round_robin_by_numa(smt_sibs);
  selected_out.clear();
  selected_out.reserve(static_cast<size_t>(want));
  auto append_up_to = [&](const std::vector<WorkerCore>& src) {
    for (const auto& c : src) {
      if (static_cast<int>(selected_out.size()) >= want) break;
      selected_out.push_back(c);
    }
  };

  (void)local_cnt;
  if (!remote_all.empty()) {
    // Interleave 1:1 across local and remote sockets so per-socket NUMA-local work-stealing
    // saturates ALL DDR4/DDR5 channels across both NUMA nodes with zero CFS throttling!
    const size_t max_len = std::max(local_usable.size(), remote_all.size());
    for (size_t i = 0; i < max_len && static_cast<int>(selected_out.size()) < want; ++i) {
      if (i < local_usable.size() && static_cast<int>(selected_out.size()) < want) {
        selected_out.push_back(local_usable[i]);
      }
      if (i < remote_all.size() && static_cast<int>(selected_out.size()) < want) {
        selected_out.push_back(remote_all[i]);
      }
    }
    append_up_to(local_reserved);
    append_up_to(smt_sibs);
  } else {
    append_up_to(local_usable);
    append_up_to(local_reserved);
    append_up_to(smt_sibs);
  }

  if (selected_out.empty()) selected_out.push_back(phys[0]);

  std::set<int> used_cpus;
  for (const auto& c : selected_out) {
    if (c.cpu_id >= 0) used_cpus.insert(c.cpu_id);
  }
  for (const auto& c : local_reserved) {
    if (c.cpu_id >= 0 && !used_cpus.count(c.cpu_id)) {
      reserved_cpus_out.push_back(c.cpu_id);
    }
  }

  std::set<int> nd_set;
  for (const auto& c : selected_out) nd_set.insert(c.numa_node);
  numa_nodes_out.assign(nd_set.begin(), nd_set.end());
  if (numa_nodes_out.empty()) numa_nodes_out.push_back(gpu_numa_node >= 0 ? gpu_numa_node : 0);
}

void pin_worker_thread(const WorkerCore& wc, int tid) noexcept {
#if defined(__linux__)
  char tname[32];
  std::snprintf(tname, sizeof(tname), "m5-moe-%d", tid);
  tname[15] = '\0';
  (void)::prctl(PR_SET_NAME, tname, 0UL, 0UL, 0UL);
  if (wc.cpu_id >= 0 && wc.cpu_id < CPU_SETSIZE) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(wc.cpu_id, &set);
    if (::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) != 0) {
      (void)::sched_setaffinity(0, sizeof(set), &set);
    }
  }
#else
  (void)tid;
  if (wc.cpu_id >= 0) (void)vx::platform::pin_current_thread(wc.platform_cpu);
#endif
}

}  // namespace

// ============================================================================================================
// M5CpuMoePool::Impl — Persistent Lock-Free Spin-Wait + Futex Thread Pool & 2-Phase Sub-Expert Executor
// ============================================================================================================

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif

struct M5CpuMoePool::Impl {
  static constexpr uint64_t kSpinNs = 10'000'000ull;  // ~10 ms spin before parking (covers MTP draft & dense layers)

  struct UpJob {
    int task_id = 0;
    int b_start = 0;
    int b_end = 0;
  };

  struct DownJob {
    int task_id = 0;
    int d_start = 0;
    int d_end = 0;
  };

  struct alignas(64) SyncLine {
    std::atomic<uint32_t> phase_gen{0};
    std::atomic<uint32_t> waiters{0};
    std::atomic<bool> stop{false};
  };
  static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "futex requires 32-bit atomic");

  static constexpr int kMaxNumaBuckets = 16;

  struct alignas(64) NumaBucketQueue {
    std::atomic<int32_t> next_item{0};
    int32_t beg = 0;
    int32_t end = 0;
  };

  struct alignas(64) WorkLine {
    std::atomic<int32_t> next_item{0};
    std::atomic<int32_t> active_workers{0};
    int32_t total_items = 0;
    int32_t phase_kind = 0;  // 0 = prep_x, 1 = phase1_up, 2 = phase2_down, 3 = phase3_reduce
    bool use_numa_queues = false;
  };

  struct ExecCtx {
    const CpuMoeTask* tasks = nullptr;
    int n_tasks = 0;
    const int32_t* cell_rows = nullptr;
    const float* cell_w = nullptr;
    const float* z_in = nullptr;
    float* z_out = nullptr;
    int R = 0;
    int D_lat = 0;
    int exp_ff = 0;
    int total_cells = 0;
    float clamp_c = 0.0f;
    bool use_i8 = true;
    int reduce_strip = 16;
  };

  bool has_avx2 = false;
  bool numa_sched_enabled = true;
  std::vector<WorkerCore> cores;
  std::vector<int> numa_nodes;
  std::vector<std::vector<int>> pkg_numa_groups;
  std::vector<int> reserved_cpus;
  int n_workers = 1;
  int n_buckets = 1;
  int node_to_bucket[64];
  std::vector<std::vector<int>> worker_steal_order;
  std::vector<int32_t> numa_order;

  SyncLine sync{};
  WorkLine work{};
  NumaBucketQueue numa_q[kMaxNumaBuckets];
#if !defined(__linux__)
  std::mutex cv_mu;
  std::condition_variable cv;
#endif

  std::mutex exec_mu;
  ExecCtx ctx{};

  // Reusable 64B-aligned scratch buffers (zero heap allocations in steady state)
  AlignedBuf<int8_t> x_q;
  AlignedBuf<float> x_d;
  AlignedBuf<float> x_rot;
  AlignedBuf<int8_t> h_q;
  AlignedBuf<float> h_d;
  AlignedBuf<float> h_rot;
  AlignedBuf<uint8_t> nz_blk;
  AlignedBuf<float> cell_out;

  std::vector<int> task_cell_off;
  std::vector<int> task_ff;
  std::vector<size_t> task_h_off;
  std::vector<size_t> task_blk_off;
  std::vector<int32_t> compact_rows;
  std::vector<UpJob> up_jobs;
  std::vector<DownJob> down_jobs;

  std::vector<std::thread> workers;

  Impl(int gpu_numa_node, int n_threads, bool reserve_copy_cores) {
#if defined(VX_M5_X86)
    const auto isa = vx::platform::isa_flags();
    has_avx2 = isa.avx2 && isa.fma && isa.f16c;
#else
    has_avx2 = false;
#endif
    select_worker_topology(gpu_numa_node, n_threads, reserve_copy_cores, cores, numa_nodes, reserved_cpus);
    n_workers = static_cast<int>(cores.size());
    numa_sched_enabled = (parse_m5_tristate_env("VX_M5_NUMA_SCHED", std::getenv("VX_M5_NUMA_SCHED")) != M5TriState::Off);
    const bool no_cross_sock_steal =
        (parse_m5_tristate_env("VX_M5_NO_CROSS_SOCKET_STEAL", std::getenv("VX_M5_NO_CROSS_SOCKET_STEAL")) == M5TriState::On);
    for (int i = 0; i < 64; ++i) node_to_bucket[i] = -1;
    n_buckets = 0;
    std::vector<int> bucket_pkg;
    std::map<int, std::vector<int>> pkg_to_nodes;
    for (int nd : numa_nodes) {
      if (nd >= 0 && nd < 64 && node_to_bucket[nd] < 0 && n_buckets < kMaxNumaBuckets) {
        node_to_bucket[nd] = n_buckets++;
        int pkg = 0;
        for (const auto& c : cores) {
          if (c.numa_node == nd) { pkg = c.package; break; }
        }
        bucket_pkg.push_back(pkg);
        pkg_to_nodes[pkg].push_back(nd);
      }
    }
    pkg_numa_groups.clear();
    for (auto& kv : pkg_to_nodes) {
      if (!kv.second.empty()) pkg_numa_groups.push_back(std::move(kv.second));
    }
    if (n_buckets <= 0) {
      n_buckets = 1;
      bucket_pkg.push_back(0);
    }
    worker_steal_order.resize(static_cast<size_t>(n_workers));
    for (int tid = 0; tid < n_workers; ++tid) {
      const int my_nd = cores[static_cast<size_t>(tid)].numa_node;
      const int my_pkg = cores[static_cast<size_t>(tid)].package;
      const int my_b = (my_nd >= 0 && my_nd < 64 && node_to_bucket[my_nd] >= 0) ? node_to_bucket[my_nd] : 0;
      auto& ord = worker_steal_order[static_cast<size_t>(tid)];
      ord.reserve(static_cast<size_t>(n_buckets));
      ord.push_back(my_b);
      for (int off = 1; off < n_buckets; ++off) {
        const int b = (my_b + off) % n_buckets;
        if (bucket_pkg[static_cast<size_t>(b)] == my_pkg) ord.push_back(b);
      }
      if (!no_cross_sock_steal || pkg_numa_groups.size() < 2) {
        for (int off = 1; off < n_buckets; ++off) {
          const int b = (my_b + off) % n_buckets;
          if (bucket_pkg[static_cast<size_t>(b)] != my_pkg) ord.push_back(b);
        }
      }
    }
    workers.reserve(static_cast<size_t>(n_workers));
    try {
      for (int tid = 0; tid < n_workers; ++tid) {
        workers.emplace_back([this, tid] { worker_loop(tid); });
      }
    } catch (...) {
      shutdown();
      throw;
    }
  }

  ~Impl() { shutdown(); }

  void wake_all_workers() noexcept {
#if defined(__linux__)
    (void)::syscall(SYS_futex, &sync.phase_gen, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
#else
    {
      std::lock_guard<std::mutex> lk(cv_mu);
    }
    cv.notify_all();
#endif
  }

  void shutdown() noexcept {
    if (workers.empty()) return;
    sync.stop.store(true, std::memory_order_seq_cst);
    sync.phase_gen.fetch_add(1u, std::memory_order_seq_cst);
    wake_all_workers();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    workers.clear();
  }

  void run_phase_item(int phase_kind, int item_idx) noexcept {
    if (phase_kind == 0) {
      const int r = item_idx;
      const int nb_lat = ctx.D_lat / 128;
      const float* src = ctx.z_in + static_cast<size_t>(r) * ctx.D_lat;
      int8_t* dst_q = ctx.use_i8 ? (x_q.data() + static_cast<size_t>(r) * ctx.D_lat) : nullptr;
      float* dst_d = ctx.use_i8 ? (x_d.data() + static_cast<size_t>(r) * nb_lat) : nullptr;
      float* dst_rot = ctx.use_i8 ? nullptr : (x_rot.data() + static_cast<size_t>(r) * ctx.D_lat);
#if defined(VX_M5_X86)
      if (has_avx2) {
        prepare_x_row_avx2(src, ctx.D_lat, ctx.use_i8, dst_q, dst_d, dst_rot);
        return;
      }
#endif
      prepare_x_row_scalar(src, ctx.D_lat, ctx.use_i8, dst_q, dst_d, dst_rot);
    } else if (phase_kind == 1) {
      const UpJob& job = up_jobs[static_cast<size_t>(item_idx)];
      const size_t t = static_cast<size_t>(job.task_id);
      const size_t h_off = task_h_off[t];
      const bool need_h_rot = !ctx.use_i8 || ctx.tasks[t].w_dn_neuron_major;
      dispatch_up_chunk(has_avx2, ctx.tasks[t],
                        job.b_start, job.b_end, ctx.D_lat, task_ff[t], ctx.clamp_c, ctx.use_i8, ctx.cell_rows,
                        x_q.data(), x_d.data(), x_rot.data(),
                        (ctx.use_i8 && !ctx.tasks[t].w_dn_neuron_major) ? (h_q.data() + h_off) : nullptr,
                        h_d.data() + (h_off >> 7),
                        need_h_rot ? (h_rot.data() + h_off) : nullptr,
                        nz_blk.data() + task_blk_off[t]);
    } else if (phase_kind == 2) {
      const DownJob& job = down_jobs[static_cast<size_t>(item_idx)];
      const size_t t = static_cast<size_t>(job.task_id);
      const size_t h_off = task_h_off[t];
      const bool need_h_rot = !ctx.use_i8 || ctx.tasks[t].w_dn_neuron_major;
      dispatch_down_chunk(has_avx2, ctx.tasks[t],
                          task_cell_off[t],
                          job.d_start, job.d_end, ctx.D_lat, task_ff[t], ctx.use_i8,
                          ctx.cell_w,
                          (ctx.use_i8 && !ctx.tasks[t].w_dn_neuron_major) ? (h_q.data() + h_off) : nullptr,
                          h_d.data() + (h_off >> 7),
                          need_h_rot ? (h_rot.data() + h_off) : nullptr,
                          nz_blk.data() + task_blk_off[t], cell_out.data());
    } else {
      const int d0 = item_idx * ctx.reduce_strip;
      const int d1 = std::min(ctx.D_lat, d0 + ctx.reduce_strip);
#if defined(VX_M5_X86)
      if (has_avx2) {
        reduce_cells_avx2(cell_out.data(), compact_rows.data(), ctx.total_cells,
                          ctx.R, ctx.D_lat, d0, d1, ctx.z_out, true);
        return;
      }
#endif
      reduce_cells_scalar(cell_out.data(), compact_rows.data(), ctx.total_cells,
                          ctx.R, ctx.D_lat, d0, d1, ctx.z_out, true);
    }
  }

  void worker_loop(int tid) noexcept {
    pin_worker_thread(cores[static_cast<size_t>(tid)], tid);
    uint32_t my_gen = 0;

    while (true) {
      // Wait for next generation (spin ~2 ms with _mm_pause(), then park in futex / condvar)
      uint32_t g = sync.phase_gen.load(std::memory_order_acquire);
      while (g == my_gen && !sync.stop.load(std::memory_order_acquire)) {
        const uint64_t t0 = vx::platform::now_ns();
        uint32_t iters = 0;
        while (true) {
          g = sync.phase_gen.load(std::memory_order_acquire);
          if (g != my_gen || sync.stop.load(std::memory_order_acquire)) break;
          m5_cpu_pause();
          if ((++iters & 255u) == 0u) {
            if (vx::platform::now_ns() - t0 >= kSpinNs) break;
          }
        }
        if (g != my_gen || sync.stop.load(std::memory_order_acquire)) break;

        sync.waiters.fetch_add(1u, std::memory_order_seq_cst);
#if defined(__linux__)
        g = sync.phase_gen.load(std::memory_order_seq_cst);
        if (g == my_gen && !sync.stop.load(std::memory_order_seq_cst)) {
          (void)::syscall(SYS_futex, &sync.phase_gen, FUTEX_WAIT_PRIVATE, my_gen, nullptr, nullptr, 0);
        }
#else
        {
          std::unique_lock<std::mutex> lk(cv_mu);
          cv.wait(lk, [&] {
            return sync.phase_gen.load(std::memory_order_seq_cst) != my_gen ||
                   sync.stop.load(std::memory_order_seq_cst);
          });
        }
#endif
        sync.waiters.fetch_sub(1u, std::memory_order_relaxed);
        g = sync.phase_gen.load(std::memory_order_acquire);
      }

      if (sync.stop.load(std::memory_order_acquire)) break;
      my_gen = g;

      const int total = work.total_items;
      const int kind = work.phase_kind;
      if (work.use_numa_queues) {
        const auto& ord = worker_steal_order[static_cast<size_t>(tid)];
        for (int b : ord) {
          const int b_end = numa_q[b].end;
          while (true) {
            const int p = numa_q[b].next_item.fetch_add(1, std::memory_order_relaxed);
            if (p >= b_end) break;
            run_phase_item(kind, numa_order[static_cast<size_t>(p)]);
          }
        }
      } else {
        while (true) {
          const int idx = work.next_item.fetch_add(1, std::memory_order_relaxed);
          if (idx >= total) break;
          run_phase_item(kind, idx);
        }
      }
      work.active_workers.fetch_sub(1, std::memory_order_release);
    }
  }

  void dispatch_phase(int phase_kind, int total_items) noexcept {
    if (total_items <= 0) return;
    if (total_items == 1 || n_workers <= 1) {
      for (int i = 0; i < total_items; ++i) run_phase_item(phase_kind, i);
      return;
    }
    work.use_numa_queues = false;
    work.next_item.store(0, std::memory_order_relaxed);
    work.total_items = total_items;
    work.phase_kind = phase_kind;
    work.active_workers.store(n_workers, std::memory_order_relaxed);

    sync.phase_gen.fetch_add(1u, std::memory_order_seq_cst);
    if (sync.waiters.load(std::memory_order_seq_cst) > 0u) {
      wake_all_workers();
    }

    uint32_t spins = 0;
    while (work.active_workers.load(std::memory_order_acquire) != 0) {
      m5_cpu_pause();
      if (++spins > 1000000u) {
        std::this_thread::yield();
        spins = 0;
      }
    }
  }

  void execute(const CpuMoeTask* tasks, int n_tasks,
               const int32_t* cell_rows, const float* cell_w,
               const float* z_in, int R, int D_lat, int exp_ff,
               float clamp_c, bool use_i8, bool det_order,
               float* z_out) {
    (void)det_order;  // cell_out reduction is always deterministic in strict task index order (0..n_tasks-1)
    std::lock_guard<std::mutex> exec_lock(exec_mu);

    if (R <= 0 || D_lat <= 0 || !z_out) return;
    if (n_tasks <= 0 || !tasks || !z_in) {
      std::memset(z_out, 0, static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float));
      return;
    }
    if ((D_lat % 128) != 0 || exp_ff < 0 || (exp_ff % 128) != 0) {
      vx::fail("mistral5_cpu_moe: D_lat ({}) must be a positive multiple of 128 and exp_ff ({}) a non-negative multiple of 128",
               D_lat, exp_ff);
    }

    // Validate tasks and build compact ragged cell/intermediate tables on calling thread before waking workers.
    task_cell_off.resize(static_cast<size_t>(n_tasks));
    task_ff.resize(static_cast<size_t>(n_tasks));
    task_h_off.resize(static_cast<size_t>(n_tasks));
    task_blk_off.resize(static_cast<size_t>(n_tasks));
    compact_rows.clear();
    int active_tasks = 0;
    int total_cells = 0;
    size_t total_h_elems = 0;
    size_t total_blk_elems = 0;
    for (int t = 0; t < n_tasks; ++t) {
      const size_t ti = static_cast<size_t>(t);
      task_cell_off[ti] = total_cells;
      task_h_off[ti] = total_h_elems;
      task_blk_off[ti] = total_blk_elems;
      task_ff[ti] = 0;
      const CpuMoeTask& tk = tasks[t];
      if (tk.cell_start < 0 || tk.cell_end < tk.cell_start) {
        vx::fail("mistral5_cpu_moe: invalid cell range [{}, {}) in task {}", tk.cell_start, tk.cell_end, t);
      }
      const int nc = tk.cell_end - tk.cell_start;
      if (nc == 0) continue;
      const int tk_ff = (tk.exp_ff > 0) ? tk.exp_ff : exp_ff;
      if (tk.exp_ff < 0 || tk_ff <= 0 || (tk_ff % 128) != 0) {
        vx::fail("mistral5_cpu_moe: invalid exp_ff ({}, default {}) in task {}", tk.exp_ff, exp_ff, t);
      }
      if (nc > std::numeric_limits<int>::max() - total_cells) {
        vx::fail("mistral5_cpu_moe: total_cells overflow at task {}", t);
      }
      if (!cell_rows || !cell_w) {
        vx::fail("mistral5_cpu_moe: null cell_rows/cell_w for non-empty task {}", t);
      }
      if (!tk.up_raw || !tk.down_raw) {
        vx::fail("mistral5_cpu_moe: null weight pointer in task {}", t);
      }
      if (!vx::quant::vtq::is_vtq(tk.vtype_up) || !vx::quant::vtq::is_vtq(tk.vtype_down)) {
        vx::fail("mistral5_cpu_moe: unsupported VTQ types (up={}, down={}) in task {}",
                 tk.vtype_up, tk.vtype_down, t);
      }
      for (int c = tk.cell_start; c < tk.cell_end; ++c) {
        const int32_t row = cell_rows[c];
        if (row < 0 || row >= R) {
          vx::fail("mistral5_cpu_moe: cell_rows[{}]={} out of range [0, {})", c, row, R);
        }
        compact_rows.push_back(row);
      }
      const size_t h_add = static_cast<size_t>(nc) * static_cast<size_t>(tk_ff);
      const size_t blk_add = static_cast<size_t>(tk_ff / 128);
      if (h_add > std::numeric_limits<size_t>::max() - total_h_elems ||
          blk_add > std::numeric_limits<size_t>::max() - total_blk_elems) {
        vx::fail("mistral5_cpu_moe: scratch size overflow at task {}", t);
      }
      task_ff[ti] = tk_ff;
      total_cells += nc;
      total_h_elems += h_add;
      total_blk_elems += blk_add;
      ++active_tasks;
    }

    if (total_cells == 0) {
      std::memset(z_out, 0, static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float));
      return;
    }

    const int nb_lat = D_lat / 128;

    // Ensure reusable 64B-aligned scratch capacity (zero allocs in steady state)
    bool any_w_dn_nm = false;
    for (int t = 0; t < n_tasks; ++t) {
      if (task_ff[static_cast<size_t>(t)] > 0 && tasks[t].w_dn_neuron_major) {
        any_w_dn_nm = true;
        break;
      }
    }
    if (use_i8) {
      x_q.ensure(static_cast<size_t>(R) * static_cast<size_t>(D_lat));
      x_d.ensure(static_cast<size_t>(R) * static_cast<size_t>(nb_lat));
      h_q.ensure(total_h_elems);
      if (any_w_dn_nm) h_rot.ensure(total_h_elems);
    } else {
      x_rot.ensure(static_cast<size_t>(R) * static_cast<size_t>(D_lat));
      h_rot.ensure(total_h_elems);
    }
    h_d.ensure(total_h_elems >> 7);
    nz_blk.ensure(total_blk_elems);
    cell_out.ensure(static_cast<size_t>(total_cells) * static_cast<size_t>(D_lat));

    ctx.tasks = tasks;
    ctx.n_tasks = n_tasks;
    ctx.cell_rows = cell_rows;
    ctx.cell_w = cell_w;
    ctx.z_in = z_in;
    ctx.z_out = z_out;
    ctx.R = R;
    ctx.D_lat = D_lat;
    ctx.exp_ff = exp_ff;
    ctx.total_cells = total_cells;
    ctx.clamp_c = clamp_c;
    ctx.use_i8 = use_i8;
    ctx.reduce_strip = 16;

    // Step 0: Pre-prepare z_in [R, D_lat] ONCE for all R rows.
    if (R <= 8 || n_workers <= 1) {
      for (int r = 0; r < R; ++r) run_phase_item(0, r);
    } else {
      dispatch_phase(0, R);
    }

    // Phase 1: Sub-expert `up` + `clamped_relu2` + `h` prepare + exact ReLU^2 zero-block mask.
    // 4-block work-stealing chunks minimize atomic overhead during 1x/2x decode while T=32 decode-once
    // multi-cell AVX2 INT8 kernels eliminate up to 8x redundant VTQ trellis decodes during prefill.
    const int up_blk_chunk = (active_tasks <= 16) ? 1 : ((active_tasks <= 32) ? 2 : 4);
    up_jobs.clear();
      for (int t = 0; t < n_tasks; ++t) {
        const int tk_ff = task_ff[static_cast<size_t>(t)];
        if (tk_ff <= 0) continue;
        const int nb_ff_t = tk_ff / 128;
        for (int b0 = 0; b0 < nb_ff_t; b0 += up_blk_chunk) {
          up_jobs.push_back({t, b0, std::min(nb_ff_t, b0 + up_blk_chunk)});
        }
      }
    auto dispatch_numa_aware = [&](int phase_kind, int total_items, auto&& get_task_id) {
      if (total_items <= 1 || n_workers <= 1 || n_buckets <= 1 || !numa_sched_enabled) {
        dispatch_phase(phase_kind, total_items);
        return;
      }
      int cnt[kMaxNumaBuckets] = {};
      bool any_mapped = false;
      for (int i = 0; i < total_items; ++i) {
        const int nd = tasks[get_task_id(i)].numa_node;
        const int b = (nd >= 0 && nd < 64 && node_to_bucket[nd] >= 0) ? node_to_bucket[nd] : -1;
        if (b >= 0) {
          ++cnt[b];
          any_mapped = true;
        } else {
          ++cnt[i % n_buckets];
        }
      }
      if (!any_mapped) {
        dispatch_phase(phase_kind, total_items);
        return;
      }
      int cur[kMaxNumaBuckets] = {};
      int pos = 0;
      for (int b = 0; b < n_buckets; ++b) {
        numa_q[b].beg = pos;
        cur[b] = pos;
        pos += cnt[b];
        numa_q[b].end = pos;
        numa_q[b].next_item.store(numa_q[b].beg, std::memory_order_relaxed);
      }
      numa_order.resize(static_cast<size_t>(total_items));
      for (int i = 0; i < total_items; ++i) {
        const int nd = tasks[get_task_id(i)].numa_node;
        const int b = (nd >= 0 && nd < 64 && node_to_bucket[nd] >= 0) ? node_to_bucket[nd] : (i % n_buckets);
        numa_order[static_cast<size_t>(cur[b]++)] = i;
      }
      work.use_numa_queues = true;
      work.total_items = total_items;
      work.phase_kind = phase_kind;
      work.active_workers.store(n_workers, std::memory_order_relaxed);
      sync.phase_gen.fetch_add(1u, std::memory_order_seq_cst);
      if (sync.waiters.load(std::memory_order_seq_cst) > 0u) wake_all_workers();
      uint32_t spins = 0;
      while (work.active_workers.load(std::memory_order_acquire) != 0) {
        m5_cpu_pause();
        if (++spins > 1000000u) {
          std::this_thread::yield();
          spins = 0;
        }
      }
    };

    dispatch_numa_aware(1, static_cast<int>(up_jobs.size()),
                        [&](int i) { return up_jobs[static_cast<size_t>(i)].task_id; });

    // Phase 2: Sub-expert `down` with exact zero-block skipping and T=32 decode-once multi-cell AVX2 INT8.
    int down_chunk = 128;
    if (active_tasks <= 12 && D_lat >= 256) down_chunk = 32;
    else if (active_tasks <= 24 && D_lat >= 256) down_chunk = 64;
    down_jobs.clear();
      for (int t = 0; t < n_tasks; ++t) {
        if (task_ff[static_cast<size_t>(t)] <= 0) continue;
        // Neuron-Major VTQ_NM requires 128-element aligned output blocks for inverse R_64 transform.
        const int eff_chunk = tasks[t].w_dn_neuron_major ? 128 : down_chunk;
        for (int d0 = 0; d0 < D_lat; d0 += eff_chunk) {
          down_jobs.push_back({t, d0, std::min(D_lat, d0 + eff_chunk)});
        }
      }
    dispatch_numa_aware(2, static_cast<int>(down_jobs.size()),
                        [&](int i) { return down_jobs[static_cast<size_t>(i)].task_id; });

    // Final Reduce: sum compact cell_out[0..total_cells) into z_out in strict task index order (0..n_tasks-1).
    const size_t reduce_elems = static_cast<size_t>(total_cells) * static_cast<size_t>(D_lat);
    if (reduce_elems <= 65536u || n_workers <= 1) {
#if defined(VX_M5_X86)
      if (has_avx2) {
        reduce_cells_avx2(cell_out.data(), compact_rows.data(), total_cells, R, D_lat, 0, D_lat, z_out, true);
      } else {
        reduce_cells_scalar(cell_out.data(), compact_rows.data(), total_cells, R, D_lat, 0, D_lat, z_out, true);
      }
#else
      reduce_cells_scalar(cell_out.data(), compact_rows.data(), total_cells, R, D_lat, 0, D_lat, z_out, true);
#endif
    } else {
      const int n_strips = (D_lat + ctx.reduce_strip - 1) / ctx.reduce_strip;
      dispatch_phase(3, n_strips);
    }
  }
};

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

// ============================================================================================================
// Public API
// ============================================================================================================

M5ScopedNumaPin::M5ScopedNumaPin(int node_id) noexcept {
#if defined(__linux__)
  static_assert(sizeof(cpu_set_t) <= sizeof(saved_mask_), "cpu_set_t exceeds M5ScopedNumaPin buffer");
  if (node_id < 0) return;
  const std::vector<int> node_cpus =
      parse_linux_cpulist(read_sysfs_text("/sys/devices/system/node/node" + std::to_string(node_id) + "/cpulist"));
  if (node_cpus.empty()) return;
  cpu_set_t cur_mask;
  CPU_ZERO(&cur_mask);
  if (::sched_getaffinity(0, sizeof(cur_mask), &cur_mask) != 0) return;
  cpu_set_t tgt_mask;
  CPU_ZERO(&tgt_mask);
  int cnt = 0;
  for (int c : node_cpus) {
    if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &cur_mask)) {
      CPU_SET(c, &tgt_mask);
      ++cnt;
    }
  }
  if (cnt <= 0) return;
  std::memcpy(saved_mask_, &cur_mask, sizeof(cur_mask));
  if (::sched_setaffinity(0, sizeof(tgt_mask), &tgt_mask) == 0) {
    active_ = true;
  }
#else
  (void)node_id;
#endif
}

M5ScopedNumaPin::~M5ScopedNumaPin() noexcept {
#if defined(__linux__)
  if (active_) {
    cpu_set_t old_mask;
    std::memcpy(&old_mask, saved_mask_, sizeof(old_mask));
    (void)::sched_setaffinity(0, sizeof(old_mask), &old_mask);
    active_ = false;
  }
#endif
}

M5CpuMoePool::M5CpuMoePool(int gpu_numa_node, int n_threads, bool reserve_copy_cores)
    : impl_(std::make_unique<Impl>(gpu_numa_node, n_threads, reserve_copy_cores)) {}

M5CpuMoePool::~M5CpuMoePool() = default;

int M5CpuMoePool::num_threads() const { return impl_->n_workers; }

const std::vector<int>& M5CpuMoePool::numa_nodes() const { return impl_->numa_nodes; }

const std::vector<std::vector<int>>& M5CpuMoePool::package_numa_groups() const { return impl_->pkg_numa_groups; }

const std::vector<int>& M5CpuMoePool::reserved_cpus() const { return impl_->reserved_cpus; }

void M5CpuMoePool::execute(const CpuMoeTask* tasks, int n_tasks,
                           const int32_t* cell_rows, const float* cell_w,
                           const float* z_in, int R, int D_lat, int exp_ff,
                           float clamp_c, bool use_i8, bool det_order,
                           float* z_out) {
  impl_->execute(tasks, n_tasks, cell_rows, cell_w, z_in, R, D_lat, exp_ff,
                 clamp_c, use_i8, det_order, z_out);
}

uint8_t* M5CpuMoePool::alloc_numa_interleaved(size_t bytes, const std::vector<int>& nodes) {
  if (bytes == 0) return nullptr;
#if defined(__linux__)
  void* ptr = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (ptr == MAP_FAILED) {
    vx::fail("mistral5_cpu_moe: mmap of {} bytes failed (errno={})", bytes, errno);
  }
#if defined(SYS_mbind)
  if (!nodes.empty()) {
    constexpr size_t kMaskWords = 16;
    constexpr size_t kBitsPerWord = sizeof(unsigned long) * 8;
    constexpr int kMaxNodes = static_cast<int>(kMaskWords * kBitsPerWord);
    unsigned long mask[kMaskWords] = {};
    int max_node_id = -1;
    int node_cnt = 0;
    for (int nd : nodes) {
      if (nd >= 0 && nd < kMaxNodes) {
        const size_t w = static_cast<size_t>(nd) / kBitsPerWord;
        const size_t b = static_cast<size_t>(nd) % kBitsPerWord;
        if ((mask[w] & (1ul << b)) == 0ul) {
          mask[w] |= (1ul << b);
          if (nd > max_node_id) max_node_id = nd;
          ++node_cnt;
        }
      }
    }
    if (node_cnt > 0 && max_node_id + 2 <= kMaxNodes) {
      const long page_sz_l = ::sysconf(_SC_PAGESIZE);
      const size_t page_sz = (page_sz_l > 0) ? static_cast<size_t>(page_sz_l) : 4096u;
      const size_t aligned_len = (bytes + page_sz - 1u) & ~(page_sz - 1u);
      const int mode = (node_cnt >= 2) ? 3 /* MPOL_INTERLEAVE */ : 2 /* MPOL_BIND */;
      const unsigned long maxnode = static_cast<unsigned long>(max_node_id + 2);
      (void)::syscall(SYS_mbind, ptr, aligned_len, mode, mask, maxnode, 0ul);
    }
  }
#else
  (void)nodes;
#endif
#if defined(MADV_HUGEPAGE)
  // Auto-enable 2 MB THP on high-RAM Linux hosts with abundant MemAvailable (>= 4x alloc + 64 GiB)
  // where zero compaction stalls occur, cutting 128 GB expert dTLB misses 512x (VX_M5_THP=0 disables).
  const M5TriState thp_req = parse_m5_tristate_env("VX_M5_THP", std::getenv("VX_M5_THP"));
  bool use_thp = (thp_req == M5TriState::On);
  if (thp_req == M5TriState::Auto && bytes >= (8ULL << 20)) {
    std::ifstream mi("/proc/meminfo");
    std::string k;
    unsigned long long kb = 0;
    while (mi >> k >> kb) {
      if (k == "MemAvailable:") {
        const size_t avail_b = static_cast<size_t>(kb) * 1024ULL;
        if (avail_b >= bytes * 4ULL + (64ULL << 30)) use_thp = true;
        break;
      }
      mi.ignore(256, '\n');
    }
  }
  if (use_thp) {
    (void)::madvise(ptr, bytes, MADV_HUGEPAGE);
  }
#endif
  return static_cast<uint8_t*>(ptr);
#else
  (void)nodes;
  return static_cast<uint8_t*>(vx::platform::aligned_bytes(bytes, 64));
#endif
}

void M5CpuMoePool::bind_numa_range(void* base, size_t offset, size_t bytes, int numa_node) {
  if (!base || bytes == 0 || numa_node < 0) return;
#if defined(__linux__) && defined(SYS_mbind)
  constexpr size_t kMaskWords = 16;
  constexpr size_t kBitsPerWord = sizeof(unsigned long) * 8;
  constexpr int kMaxNodes = static_cast<int>(kMaskWords * kBitsPerWord);
  if (numa_node >= kMaxNodes - 1) return;
  const long page_sz_l = ::sysconf(_SC_PAGESIZE);
  const size_t page_sz = (page_sz_l > 0) ? static_cast<size_t>(page_sz_l) : 4096u;
  const uintptr_t raw0 = reinterpret_cast<uintptr_t>(base) + offset;
  const uintptr_t raw1 = raw0 + bytes;
  const uintptr_t p0 = (raw0 + page_sz - 1u) & ~(page_sz - 1u);
  const uintptr_t p1 = raw1 & ~(page_sz - 1u);
  if (p1 <= p0) return;
  unsigned long mask[kMaskWords] = {};
  mask[static_cast<size_t>(numa_node) / kBitsPerWord] = 1ul << (static_cast<size_t>(numa_node) % kBitsPerWord);
  const unsigned long maxnode = static_cast<unsigned long>(numa_node + 2);
  (void)::syscall(SYS_mbind, reinterpret_cast<void*>(p0), static_cast<size_t>(p1 - p0),
                  2 /* MPOL_BIND */, mask, maxnode, 0ul);
#else
  (void)offset;
#endif
}

void M5CpuMoePool::bind_numa_interleaved_range(void* base, size_t offset, size_t bytes, const std::vector<int>& nodes) {
  if (!base || bytes == 0 || nodes.empty()) return;
#if defined(__linux__) && defined(SYS_mbind)
  constexpr size_t kMaskWords = 16;
  constexpr size_t kBitsPerWord = sizeof(unsigned long) * 8;
  constexpr int kMaxNodes = static_cast<int>(kMaskWords * kBitsPerWord);
  const long page_sz_l = ::sysconf(_SC_PAGESIZE);
  const size_t page_sz = (page_sz_l > 0) ? static_cast<size_t>(page_sz_l) : 4096u;
  const uintptr_t raw0 = reinterpret_cast<uintptr_t>(base) + offset;
  const uintptr_t raw1 = raw0 + bytes;
  const uintptr_t p0 = (raw0 + page_sz - 1u) & ~(page_sz - 1u);
  const uintptr_t p1 = raw1 & ~(page_sz - 1u);
  if (p1 <= p0) return;
  unsigned long mask[kMaskWords] = {};
  int max_nd = -1;
  for (int nd : nodes) {
    if (nd >= 0 && nd < kMaxNodes - 1) {
      mask[static_cast<size_t>(nd) / kBitsPerWord] |= (1ul << (static_cast<size_t>(nd) % kBitsPerWord));
      if (nd > max_nd) max_nd = nd;
    }
  }
  if (max_nd < 0) return;
  const unsigned long maxnode = static_cast<unsigned long>(max_nd + 2);
  (void)::syscall(SYS_mbind, reinterpret_cast<void*>(p0), static_cast<size_t>(p1 - p0),
                  3 /* MPOL_INTERLEAVE */, mask, maxnode, 0ul);
#else
  (void)offset;
#endif
}

void M5CpuMoePool::free_numa_interleaved(uint8_t* ptr, size_t bytes) {
  if (!ptr || bytes == 0) return;
#if defined(__linux__)
  (void)::munmap(ptr, bytes);
#else
  (void)bytes;
  vx::platform::free_aligned_bytes(ptr);
#endif
}

void M5CpuMoePool::nt_memcpy(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
  if (!dst || !src || bytes == 0) return;
#if defined(VX_M5_X86) && (defined(__GNUC__) || defined(__clang__))
  static const bool kHasAvx2 = __builtin_cpu_supports("avx2");
  if (kHasAvx2 && bytes >= 4096u) {
    nt_memcpy_avx2_impl(dst, src, bytes);
    return;
  }
#endif
  std::memcpy(dst, src, bytes);
}

}  // namespace vx::mistral5
