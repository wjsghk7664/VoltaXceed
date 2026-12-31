#pragma once
// Full Standard GGML GGUF Quantization Dequantizers & Ampere sm_80 / sm_86 (and sm_70 / sm_75) Linear Kernels.
//
// Supports all 28 standard GGML GGUF weight formats + MXFP4 with bit-exact formula parity against CPU `dequant.cpp`
// (MIT License (c) 2023-2026 The ggml authors):
//   F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q1_0, Q2_0,
//   Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
//   IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4.
//
// Two execution tiers on Ampere sm_80 / sm_86 (RTX 30xx / A100 / A40 / A10):
//   1. Prefill (M >= 16, Tensor Core): vectorized strip dequant to FP16 + cuBLAS `gemm_f16_tn_f32`
//      (handles both pre-cast raw `d_x_f16` and auto-carving `[d_x_f16 | d_w_f16]` out of scratch when `d_x_f16 == nullptr`).
//   2. Decode / Speculative Verify (M = 1..15 or exact_fp32): warp-per-row L2-streaming GEMV reusing
//      decoded weights across up to 4 tokens per tile.
//
// Note: Zero function-local `constexpr` arrays in `__device__` code (safe under CUDA 12.8+/13.5 cicc -O3
//       and MSVC 19.44). Shared per-device `GgmlIqLutBlob*` avoids `static __device__` ODR/COMDAT issues.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "core/ggml_types.h"
#include "kern/arch_policy.cuh"
#include "kern/cublas_loader.h"
#include "quant/ggml_tables.h"

namespace axd::kern::gpu::ggml_gpu {

enum : int {
  T_F32 = 0,
  T_F16 = 1,
  T_Q4_0 = 2,
  T_Q4_1 = 3,
  T_Q5_0 = 6,
  T_Q5_1 = 7,
  T_Q8_0 = 8,
  T_Q8_1 = 9,
  T_Q2_K = 10,
  T_Q3_K = 11,
  T_Q4_K = 12,
  T_Q5_K = 13,
  T_Q6_K = 14,
  T_Q8_K = 15,
  T_IQ2_XXS = 16,
  T_IQ2_XS = 17,
  T_IQ3_XXS = 18,
  T_IQ1_S = 19,
  T_IQ4_NL = 20,
  T_IQ3_S = 21,
  T_IQ2_S = 22,
  T_IQ4_XS = 23,
  T_IQ1_M = 29,
  T_BF16 = 30,
  T_TQ1_0 = 34,
  T_TQ2_0 = 35,
  T_MXFP4 = 39,
  T_GGML_NVFP4 = 40,
  T_Q1_0 = 41,
  T_Q2_0 = 42,
};

template <int T> struct Fmt;
template <> struct Fmt<T_F32> { static constexpr int BE = 32, BB = 128; };
template <> struct Fmt<T_F16> { static constexpr int BE = 32, BB = 64; };
template <> struct Fmt<T_BF16> { static constexpr int BE = 32, BB = 64; };
template <> struct Fmt<T_Q4_0> { static constexpr int BE = 32, BB = 18; };
template <> struct Fmt<T_Q4_1> { static constexpr int BE = 32, BB = 20; };
template <> struct Fmt<T_Q5_0> { static constexpr int BE = 32, BB = 22; };
template <> struct Fmt<T_Q5_1> { static constexpr int BE = 32, BB = 24; };
template <> struct Fmt<T_Q8_0> { static constexpr int BE = 32, BB = 34; };
template <> struct Fmt<T_Q8_1> { static constexpr int BE = 32, BB = 36; };
template <> struct Fmt<T_IQ4_NL> { static constexpr int BE = 32, BB = 18; };
template <> struct Fmt<T_MXFP4> { static constexpr int BE = 32, BB = 17; };
template <> struct Fmt<T_GGML_NVFP4> { static constexpr int BE = 64, BB = 36; };
template <> struct Fmt<T_Q1_0> { static constexpr int BE = 128, BB = 18; };
template <> struct Fmt<T_Q2_0> { static constexpr int BE = 64, BB = 18; };
template <> struct Fmt<T_Q2_K> { static constexpr int BE = 256, BB = 84; };
template <> struct Fmt<T_Q3_K> { static constexpr int BE = 256, BB = 110; };
template <> struct Fmt<T_IQ4_XS> { static constexpr int BE = 256, BB = 136; };
template <> struct Fmt<T_Q4_K> { static constexpr int BE = 256, BB = 144; };
template <> struct Fmt<T_Q5_K> { static constexpr int BE = 256, BB = 176; };
template <> struct Fmt<T_Q6_K> { static constexpr int BE = 256, BB = 210; };
template <> struct Fmt<T_Q8_K> { static constexpr int BE = 256, BB = 292; };
template <> struct Fmt<T_IQ1_S> { static constexpr int BE = 256, BB = 50; };
template <> struct Fmt<T_IQ1_M> { static constexpr int BE = 256, BB = 56; };
template <> struct Fmt<T_IQ2_XXS> { static constexpr int BE = 256, BB = 66; };
template <> struct Fmt<T_IQ2_XS> { static constexpr int BE = 256, BB = 74; };
template <> struct Fmt<T_IQ2_S> { static constexpr int BE = 256, BB = 82; };
template <> struct Fmt<T_IQ3_XXS> { static constexpr int BE = 256, BB = 98; };
template <> struct Fmt<T_IQ3_S> { static constexpr int BE = 256, BB = 110; };
template <> struct Fmt<T_TQ1_0> { static constexpr int BE = 256, BB = 54; };
template <> struct Fmt<T_TQ2_0> { static constexpr int BE = 256, BB = 66; };

// Shared per-device IQ lookup table blob (allocated once per GPU via cudaMalloc and passed as a single
// read-only pointer into IQ kernels — zero `static __device__` symbols, zero cross-TU ODR/COMDAT mismatch,
// and 100% compatible with `-rdc=false` parallel builds and CUDA Graph capture).
struct alignas(16) GgmlIqLutBlob {
  uint64_t iq2xxs_grid[256];
  uint64_t iq2xs_grid[512];
  uint64_t iq2s_grid[1024];
  uint32_t iq3xxs_grid[256];
  uint32_t iq3s_grid[512];
  uint32_t iq1s_grid_gpu[2048];
  uint8_t ksigns_iq2xs[128];
  int8_t kvalues_iq4nl[16];
};

inline bool is_standard_ggml_gpu_type(uint32_t t) {
  switch (static_cast<int>(t)) {
    case T_F32: case T_F16: case T_BF16:
    case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0: case T_Q8_1:
    case T_Q1_0: case T_Q2_0:
    case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_Q8_K:
    case T_IQ1_S: case T_IQ1_M:
    case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
    case T_IQ3_XXS: case T_IQ3_S:
    case T_IQ4_NL: case T_IQ4_XS:
    case T_TQ1_0: case T_TQ2_0:
    case T_MXFP4: case T_GGML_NVFP4:
      return true;
    default:
      return false;
  }
}

inline bool needs_iq_tables(uint32_t t) {
  switch (static_cast<int>(t)) {
    case T_IQ1_S: case T_IQ1_M:
    case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
    case T_IQ3_XXS: case T_IQ3_S:
    case T_IQ4_NL: case T_IQ4_XS:
      return true;
    default:
      return false;
  }
}

inline int standard_ggml_block_elems(uint32_t t) {
  switch (static_cast<int>(t)) {
    case T_F32: case T_F16: case T_BF16:
    case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0: case T_Q8_1:
    case T_IQ4_NL: case T_MXFP4:
      return 32;
    case T_GGML_NVFP4:
    case T_Q2_0:
      return 64;
    case T_Q1_0:
      return 128;
    case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_Q8_K:
    case T_IQ1_S: case T_IQ1_M:
    case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
    case T_IQ3_XXS: case T_IQ3_S:
    case T_IQ4_XS: case T_TQ1_0: case T_TQ2_0:
      return 256;
    default:
      return 0;
  }
}

inline const GgmlIqLutBlob* get_or_upload_ggml_iq_luts(int dev = -1, cudaStream_t stream = nullptr) {
  static std::atomic<const GgmlIqLutBlob*> s_dev_luts[32];
  static std::mutex s_mu;
  int cur_dev = 0;
  if (dev < 0) {
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return nullptr;
    dev = cur_dev;
  }
  if (dev < 0 || dev >= 32) return nullptr;
  if (const GgmlIqLutBlob* existing = s_dev_luts[dev].load(std::memory_order_acquire); existing != nullptr) {
    return existing;
  }
  if (stream != nullptr) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
      return nullptr;  // Cannot cudaMalloc/cudaMemcpy during CUDA Graph capture; init() must pre-upload.
    }
  }
  std::lock_guard<std::mutex> lk(s_mu);
  if (const GgmlIqLutBlob* existing = s_dev_luts[dev].load(std::memory_order_acquire); existing != nullptr) {
    return existing;
  }
  int prev_dev = -1;
  const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (!have_prev || prev_dev != dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return nullptr;
  }
  GgmlIqLutBlob h_blob{};
  std::memcpy(h_blob.iq2xxs_grid, vx::quant::iq2xxs_grid, sizeof(vx::quant::iq2xxs_grid));
  std::memcpy(h_blob.iq2xs_grid, vx::quant::iq2xs_grid, sizeof(vx::quant::iq2xs_grid));
  std::memcpy(h_blob.iq2s_grid, vx::quant::iq2s_grid, sizeof(vx::quant::iq2s_grid));
  std::memcpy(h_blob.iq3xxs_grid, vx::quant::iq3xxs_grid, sizeof(vx::quant::iq3xxs_grid));
  std::memcpy(h_blob.iq3s_grid, vx::quant::iq3s_grid, sizeof(vx::quant::iq3s_grid));
  std::memcpy(h_blob.iq1s_grid_gpu, vx::quant::iq1s_grid_gpu, sizeof(vx::quant::iq1s_grid_gpu));
  std::memcpy(h_blob.ksigns_iq2xs, vx::quant::ksigns_iq2xs, sizeof(vx::quant::ksigns_iq2xs));
  std::memcpy(h_blob.kvalues_iq4nl, vx::quant::kvalues_iq4nl, sizeof(vx::quant::kvalues_iq4nl));

  GgmlIqLutBlob* d_blob = nullptr;
  bool ok = (cudaMalloc(&d_blob, sizeof(GgmlIqLutBlob)) == cudaSuccess);
  if (ok) {
    ok = (cudaMemcpy(d_blob, &h_blob, sizeof(GgmlIqLutBlob), cudaMemcpyHostToDevice) == cudaSuccess) &&
         (cudaStreamSynchronize(nullptr) == cudaSuccess);
    if (!ok) {
      (void)cudaFree(d_blob);
      d_blob = nullptr;
    }
  }
  if (have_prev && prev_dev != dev) (void)cudaSetDevice(prev_dev);
  if (ok && d_blob != nullptr) {
    s_dev_luts[dev].store(d_blob, std::memory_order_release);
    return d_blob;
  }
  return nullptr;
}

inline bool ensure_ggml_tables_uploaded(int dev = -1, cudaStream_t stream = nullptr) {
  return get_or_upload_ggml_iq_luts(dev, stream) != nullptr;
}

// CUDA-Graph-safe per-device scratch for symmetric block-32 Q8_1 activations (`M <= 128`, `K <= 32768`).
// Pre-allocated once per device (~4.5 MiB: 128 rows x 32768 int8 + 128 rows x 1024 float scales).
// Returns nullptr if `stream` is capturing and the device slot has not yet been pre-allocated.
struct Q8_1ActScratch {
  static constexpr int kMaxRows = 128;
  static constexpr int kMaxK = 32768;
  int8_t* d_q = nullptr;   // [kMaxRows * kMaxK], 256B-aligned
  float* d_d = nullptr;    // [kMaxRows * (kMaxK / 32)], 256B-aligned
  int max_rows = 0;
  int max_k = 0;
};

struct Q8_1ScratchEntry {
  int dev = -1;
  uintptr_t stream_key = 0;
  Q8_1ActScratch sc{};
};

inline Q8_1ActScratch* get_q8_1_act_scratch(cudaStream_t stream = nullptr) {
  static constexpr int kMaxEntries = 256;
  static Q8_1ScratchEntry s_entries[kMaxEntries]{};
  static std::atomic<int> s_count{0};
  static std::mutex s_mu;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return nullptr;
  }
  const uintptr_t skey = reinterpret_cast<uintptr_t>(stream);
  const int n = s_count.load(std::memory_order_acquire);
  for (int i = 0; i < n; ++i) {
    if (s_entries[i].dev == dev && s_entries[i].stream_key == skey) {
      return (s_entries[i].sc.d_q != nullptr && s_entries[i].sc.d_d != nullptr) ? &s_entries[i].sc : nullptr;
    }
  }
  if (stream != nullptr) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
      return nullptr;  // Cannot cudaMalloc during CUDA Graph capture; pre-allocate in engine init().
    }
  }
  std::lock_guard<std::mutex> lk(s_mu);
  const int n_locked = s_count.load(std::memory_order_relaxed);
  for (int i = 0; i < n_locked; ++i) {
    if (s_entries[i].dev == dev && s_entries[i].stream_key == skey) {
      return (s_entries[i].sc.d_q != nullptr && s_entries[i].sc.d_d != nullptr) ? &s_entries[i].sc : nullptr;
    }
  }
  if (n_locked >= kMaxEntries) return nullptr;
  const size_t q_bytes =
      (static_cast<size_t>(Q8_1ActScratch::kMaxRows) * static_cast<size_t>(Q8_1ActScratch::kMaxK) + 255u) &
      ~size_t(255u);
  const size_t d_bytes =
      (static_cast<size_t>(Q8_1ActScratch::kMaxRows) * static_cast<size_t>(Q8_1ActScratch::kMaxK >> 5) *
           sizeof(float) +
       255u) &
      ~size_t(255u);
  uint8_t* raw = nullptr;
  if (cudaMalloc(&raw, q_bytes + d_bytes) != cudaSuccess || raw == nullptr) {
    (void)cudaGetLastError();
    return nullptr;
  }
  auto& e = s_entries[n_locked];
  e.dev = dev;
  e.stream_key = skey;
  e.sc.d_q = reinterpret_cast<int8_t*>(raw);
  e.sc.d_d = reinterpret_cast<float*>(raw + q_bytes);
  e.sc.max_rows = Q8_1ActScratch::kMaxRows;
  e.sc.max_k = Q8_1ActScratch::kMaxK;
  s_count.store(n_locked + 1, std::memory_order_release);
  return &e.sc;
}

inline bool q8_dp4a_enabled() {
  static const bool kEnabled = []() {
    const char* s = std::getenv("VX_Q8_DP4A");
    if (!s || !*s) return true;
    return std::atoi(s) != 0;
  }();
  return kEnabled;
}

inline bool q8_tc_fused_enabled() {
  static const bool kEnabled = []() {
    const char* s = std::getenv("VX_Q8_TC_FUSED");
    if (!s || !*s) return true;
    return std::atoi(s) != 0;
  }();
  return kEnabled;
}

inline int q8_current_device_cc() {
  static std::atomic<int> s_cc[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return 70;
  }
  const int cached = s_cc[dev].load(std::memory_order_acquire);
  if (cached > 0) return cached;
  int maj = 7, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
  if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || minr < 0) minr = 0;
  (void)cudaGetLastError();
  const int cc = maj * 10 + minr;
  s_cc[dev].store(cc, std::memory_order_release);
  return cc;
}

__device__ __forceinline__ int32_t q8_dp4a_s8s8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(a) >> (8 * k)) & 0xFFu));
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

__device__ __forceinline__ float f16f(uint32_t bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}
__device__ __forceinline__ float fm(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float neg_if(float v, uint32_t signs, int j) {
  return ((signs >> j) & 1u) ? -v : v;
}
__device__ __forceinline__ float e2m1_f32(uint32_t nib) {
  const uint32_t code = nib & 7u;
  const float mag = (code <= 4u)
                        ? (static_cast<float>(code) * 0.5f)
                        : ((code == 5u) ? 3.0f : ((code == 6u) ? 4.0f : 6.0f));
  return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint32_t wld_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

// Alignment-safe little-endian word loader (requires >= 4B tail padding on device allocations).
template <int NW>
struct Words {
  uint32_t w[NW];
  __device__ __forceinline__ void load(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t sh = static_cast<uint32_t>(a & 3u) * 8u;
    uint32_t prev = wld_u32(q);
#pragma unroll
    for (int i = 0; i < NW; ++i) {
      const uint32_t next = (i + 1 < NW || sh != 0u) ? wld_u32(q + i + 1) : 0u;
      w[i] = __funnelshift_r(prev, next, sh);
      prev = next;
    }
  }
  __device__ __forceinline__ uint32_t byte(int i) const { return (w[i >> 2] >> ((i & 3) * 8)) & 0xffu; }
  __device__ __forceinline__ uint32_t u16(int i) const { return byte(i) | (byte(i + 1) << 8); }
  __device__ __forceinline__ uint32_t u32(int i) const {
    return byte(i) | (byte(i + 1) << 8) | (byte(i + 2) << 16) | (byte(i + 3) << 24);
  }
};

template <int T>
__device__ __forceinline__ void deq32(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob* luts);

template <> __device__ __forceinline__ void deq32<T_F32>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  if ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) {
    const float4* p = reinterpret_cast<const float4*>(b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 v = __ldg(p + i);
      y[4 * i + 0] = v.x;
      y[4 * i + 1] = v.y;
      y[4 * i + 2] = v.z;
      y[4 * i + 3] = v.w;
    }
  } else {
    Words<32> w;
    w.load(b);
#pragma unroll
    for (int i = 0; i < 32; ++i) y[i] = __uint_as_float(w.w[i]);
  }
}

template <> __device__ __forceinline__ void deq32<T_F16>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  if ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) {
    const uint4* p = reinterpret_cast<const uint4*>(b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = __ldg(p + i);
      const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        y[8 * i + 2 * k] = f16f(u[k] & 0xffffu);
        y[8 * i + 2 * k + 1] = f16f(u[k] >> 16);
      }
    }
  } else {
    Words<16> w;
    w.load(b);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      y[2 * i] = f16f(w.w[i] & 0xffffu);
      y[2 * i + 1] = f16f(w.w[i] >> 16);
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_BF16>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  if ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) {
    const uint4* p = reinterpret_cast<const uint4*>(b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = __ldg(p + i);
      const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        y[8 * i + 2 * k] = __uint_as_float(u[k] << 16);
        y[8 * i + 2 * k + 1] = __uint_as_float(u[k] & 0xffff0000u);
      }
    }
  } else {
    Words<16> w;
    w.load(b);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint32_t u = w.w[i];
      y[2 * i] = __uint_as_float(u << 16);
      y[2 * i + 1] = __uint_as_float(u & 0xffff0000u);
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_Q4_0>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  Words<1> h;
  h.load(b);
  Words<4> w;
  w.load(b + 2);
  const float d = f16f(h.u16(0));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(j);
    y[j] = fm(static_cast<float>(static_cast<int>(q & 0xfu) - 8), d);
    y[j + 16] = fm(static_cast<float>(static_cast<int>(q >> 4) - 8), d);
  }
}

template <> __device__ __forceinline__ void deq32<T_Q4_1>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  Words<5> w;
  w.load(b);
  const float d = f16f(w.u16(0)), m = f16f(w.u16(2));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(4 + j);
    y[j] = __fadd_rn(fm(static_cast<float>(q & 0xfu), d), m);
    y[j + 16] = __fadd_rn(fm(static_cast<float>(q >> 4), d), m);
  }
}

template <> __device__ __forceinline__ void deq32<T_Q5_0>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  Words<1> h;
  h.load(b);
  Words<5> w;
  w.load(b + 2);
  const float d = f16f(h.u16(0));
  const uint32_t qh = w.u32(0);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(4 + j);
    const uint32_t xh0 = ((qh >> j) << 4) & 0x10u;
    const uint32_t xh1 = (qh >> (j + 12)) & 0x10u;
    y[j] = fm(static_cast<float>(static_cast<int>((q & 0xfu) | xh0) - 16), d);
    y[j + 16] = fm(static_cast<float>(static_cast<int>((q >> 4) | xh1) - 16), d);
  }
}

template <> __device__ __forceinline__ void deq32<T_Q5_1>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  Words<6> w;
  w.load(b);
  const float d = f16f(w.u16(0)), m = f16f(w.u16(2));
  const uint32_t qh = w.u32(4);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(8 + j);
    const uint32_t xh0 = ((qh >> j) << 4) & 0x10u;
    const uint32_t xh1 = (qh >> (j + 12)) & 0x10u;
    y[j] = __fadd_rn(fm(static_cast<float>((q & 0xfu) | xh0), d), m);
    y[j + 16] = __fadd_rn(fm(static_cast<float>((q >> 4) | xh1), d), m);
  }
}

template <> __device__ __forceinline__ void deq32<T_Q8_0>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  Words<1> h;
  h.load(b);
  Words<8> w;
  w.load(b + 2);
  const float d = f16f(h.u16(0));
#pragma unroll
  for (int j = 0; j < 32; ++j) y[j] = fm(static_cast<float>(static_cast<int8_t>(w.byte(j))), d);
}

template <> __device__ __forceinline__ void deq32<T_Q8_1>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  Words<9> w;
  w.load(b);
  const float d = f16f(w.u16(0));
#pragma unroll
  for (int j = 0; j < 32; ++j) y[j] = fm(static_cast<float>(static_cast<int8_t>(w.byte(4 + j))), d);
}

__device__ __forceinline__ float ue4m3_f32(uint32_t b) {
  const uint32_t exp = (b >> 3) & 0xfu;
  const uint32_t mant = b & 0x7u;
  if (exp == 0xfu && mant == 0x7u) return 0.0f;
  if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
  return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}

template <> __device__ __forceinline__ void deq32<T_MXFP4>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob*) {
  Words<5> w;
  w.load(b);
  const uint32_t e = w.byte(0);
  const float d = (e == 0xffu) ? 0.0f : ((e == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(e << 23));
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint32_t qb = w.byte(1 + i);
    y[i] = fm(e2m1_f32(qb & 0xfu), d);
    y[i + 16] = fm(e2m1_f32(qb >> 4), d);
  }
}

template <> __device__ __forceinline__ void deq32<T_GGML_NVFP4>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  Words<1> sc;
  sc.load(b);
  Words<4> qs;
  qs.load(b + 4 + 16 * g);
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const float d = ue4m3_f32(sc.byte(2 * g + s));
    const int qoff = 8 * s;
    const int yoff = 16 * s;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t qb = qs.byte(qoff + i);
      y[yoff + i] = fm(e2m1_f32(qb & 0xfu), d);
      y[yoff + i + 8] = fm(e2m1_f32(qb >> 4), d);
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_Q1_0>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0)), neg_d = -d;
  Words<1> qw;
  qw.load(b + 2 + 4 * g);
  const uint32_t bits = qw.u32(0);
#pragma unroll
  for (int j = 0; j < 32; ++j) y[j] = ((bits >> j) & 1u) ? d : neg_d;
}

template <> __device__ __forceinline__ void deq32<T_Q2_0>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> w;
  w.load(b + 2 + 8 * g);
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    y[j] = fm(static_cast<float>(static_cast<int>((w.byte(j / 4) >> ((j % 4) * 2)) & 3u) - 1), d);
  }
}

__device__ __forceinline__ void scale_min_k4(int j, const uint32_t (&s)[3], uint32_t& d, uint32_t& m) {
  auto q = [&](int i) { return (s[i >> 2] >> ((i & 3) * 8)) & 0xffu; };
  if (j < 4) {
    d = q(j) & 63u;
    m = q(j + 4) & 63u;
  } else {
    d = (q(j + 4) & 0xfu) | ((q(j - 4) >> 6) << 4);
    m = (q(j + 4) >> 4) | ((q(j) >> 6) << 4);
  }
}

template <> __device__ __forceinline__ void deq32<T_Q2_K>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  const int n = g >> 2, j = g & 3, shift = 2 * j;
  Words<1> sc, dm;
  sc.load(b + 8 * n + 2 * j);
  dm.load(b + 80);
  Words<8> qs;
  qs.load(b + 16 + 32 * n);
  const float dall = f16f(dm.u16(0)), dmin = f16f(dm.u16(2));
  const uint32_t s0 = sc.byte(0), s1 = sc.byte(1);
  const float d0 = fm(dall, static_cast<float>(s0 & 0xfu)), m0 = fm(dmin, static_cast<float>(s0 >> 4));
  const float d1 = fm(dall, static_cast<float>(s1 & 0xfu)), m1 = fm(dmin, static_cast<float>(s1 >> 4));
#pragma unroll
  for (int l = 0; l < 32; ++l) {
    const uint32_t q = (qs.byte(l) >> shift) & 3u;
    y[l] = __fsub_rn(fm(l < 16 ? d0 : d1, static_cast<float>(q)), l < 16 ? m0 : m1);
  }
}

template <> __device__ __forceinline__ void deq32<T_Q3_K>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  const int n = g >> 2, j = g & 3, shift = 2 * j;
  const uint32_t m = 1u << g;
  Words<8> hm, qs;
  hm.load(b);
  qs.load(b + 32 + 32 * n);
  const uint8_t* scb = b + 96;
  const float dall = f16f(static_cast<uint32_t>(scb[12]) | (static_cast<uint32_t>(scb[13]) << 8));
  auto unpack_sc = [&](int is) -> int {
    if (is < 4) return static_cast<int>((scb[is] & 0xfu) | (((scb[is + 8] >> 0) & 3u) << 4));
    if (is < 8) return static_cast<int>((scb[is] & 0xfu) | (((scb[is + 4] >> 2) & 3u) << 4));
    if (is < 12) return static_cast<int>((scb[is - 8] >> 4) | (((scb[is] >> 4) & 3u) << 4));
    return static_cast<int>((scb[is - 8] >> 4) | (((scb[is - 4] >> 6) & 3u) << 4));
  };
  const float dl0 = fm(dall, static_cast<float>(unpack_sc(2 * g + 0) - 32));
  const float dl1 = fm(dall, static_cast<float>(unpack_sc(2 * g + 1) - 32));
#pragma unroll
  for (int l = 0; l < 32; ++l) {
    const int q = static_cast<int>((qs.byte(l) >> shift) & 3u) - ((hm.byte(l) & m) ? 0 : 4);
    y[l] = fm(l < 16 ? dl0 : dl1, static_cast<float>(q));
  }
}

template <> __device__ __forceinline__ void deq32<T_Q4_K>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  Words<4> hdr;
  hdr.load(b);
  const uint32_t w0 = hdr.w[0];
  const uint32_t sc[3] = {hdr.w[1], hdr.w[2], hdr.w[3]};
  const float d = f16f(w0 & 0xffffu), mn = f16f(w0 >> 16);
  uint32_t s = 0, m = 0;
  scale_min_k4(g, sc, s, m);
  const float d1 = fm(d, static_cast<float>(s)), m1 = fm(mn, static_cast<float>(m));
  Words<8> qw;
  qw.load(b + 16 + 32 * (g >> 1));
  const int shift = (g & 1) * 4;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t v = qw.w[k];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[4 * k + i] = __fsub_rn(fm(d1, static_cast<float>((v >> (8 * i + shift)) & 0xfu)), m1);
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_Q5_K>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  Words<4> hdr;
  hdr.load(b);
  const uint32_t w0 = hdr.w[0];
  const uint32_t sc[3] = {hdr.w[1], hdr.w[2], hdr.w[3]};
  const float d = f16f(w0 & 0xffffu), mn = f16f(w0 >> 16);
  uint32_t s = 0, m = 0;
  scale_min_k4(g, sc, s, m);
  const float d1 = fm(d, static_cast<float>(s)), m1 = fm(mn, static_cast<float>(m));
  const int c = g >> 1;
  const uint32_t ubit = (g & 1) ? (2u << (2 * c)) : (1u << (2 * c));
  Words<8> qh, ql;
  qh.load(b + 16);
  ql.load(b + 48 + 32 * c);
  const int shift = (g & 1) * 4;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t v = ql.w[k], h = qh.w[k];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q = ((v >> (8 * i + shift)) & 0xfu) + ((((h >> (8 * i)) & 0xffu) & ubit) ? 16u : 0u);
      y[4 * k + i] = __fsub_rn(fm(d1, static_cast<float>(q)), m1);
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_Q6_K>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  const int n = g >> 2, qq = g & 3;
  Words<8> ql, qh;
  ql.load(b + 64 * n + 32 * (qq & 1));
  qh.load(b + 128 + 32 * n);
  Words<4> t;
  t.load(b + 192);
  Words<1> dw;
  dw.load(b + 206);
  const float d = f16f(dw.u16(2));
  const float s0 = fm(d, static_cast<float>(static_cast<int8_t>(t.byte(8 * n + 2 * qq))));
  const float s1 = fm(d, static_cast<float>(static_cast<int8_t>(t.byte(8 * n + 2 * qq + 1))));
  const int lsh = (qq >> 1) * 4, hsh = 2 * qq;
#pragma unroll
  for (int l = 0; l < 32; ++l) {
    const int q = static_cast<int>(((ql.byte(l) >> lsh) & 0xfu) | (((qh.byte(l) >> hsh) & 3u) << 4)) - 32;
    y[l] = fm(l < 16 ? s0 : s1, static_cast<float>(q));
  }
}

template <> __device__ __forceinline__ void deq32<T_Q8_K>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  Words<1> dw;
  dw.load(b);
  const float d = __uint_as_float(dw.u32(0));
  Words<8> qs;
  qs.load(b + 4 + 32 * g);
#pragma unroll
  for (int l = 0; l < 32; ++l) y[l] = fm(d, static_cast<float>(static_cast<int8_t>(qs.byte(l))));
}

template <> __device__ __forceinline__ void deq32<T_IQ1_S>(const uint8_t* b, int ib, float (&y)[32], const GgmlIqLutBlob* luts) {
  Words<1> dw, qsw, qhw;
  dw.load(b);
  qsw.load(b + 2 + 4 * ib);
  qhw.load(b + 34 + 2 * ib);
  const float dall = f16f(dw.u16(0));
  const uint32_t qh = qhw.u16(0);
  const float dl = fm(dall, static_cast<float>(2 * ((qh >> 12) & 7u) + 1));
  const float delta = (qh & 0x8000u) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
#pragma unroll
  for (int il = 0; il < 4; ++il) {
    const uint32_t idx = qsw.byte(il) | (((qh >> (3 * il)) & 7u) << 8);
    const uint32_t gr = __ldg(&luts->iq1s_grid_gpu[idx]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t nib = (gr >> (((j & 3) * 8) + ((j >> 2) * 4))) & 0xfu;
      y[8 * il + j] = fm(dl, __fadd_rn(static_cast<float>(nib), delta));
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_IQ1_M>(const uint8_t* b, int ib, float (&y)[32], const GgmlIqLutBlob* luts) {
  Words<1> qsw, qhw, sc_ib;
  qsw.load(b + 4 * ib);
  qhw.load(b + 32 + 2 * ib);
  sc_ib.load(b + 48 + 2 * (ib >> 1));
  Words<2> scw;
  scw.load(b + 48);
  const uint32_t sc0 = scw.u16(0), sc1 = scw.u16(2), sc2 = scw.u16(4), sc3 = scw.u16(6);
  const uint32_t scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
  const float dall = f16f(scale_u16);
  const uint32_t s16 = sc_ib.u16(0);
  const int sh_base = 6 * (ib & 1);
#pragma unroll
  for (int il = 0; il < 4; ++il) {
    const float dl = fm(dall, static_cast<float>(2 * ((s16 >> (sh_base + 3 * (il >> 1))) & 7u) + 1));
    const uint32_t qhb = qhw.byte(il >> 1);
    const float delta = (qhb & (0x08u << (4 * (il & 1)))) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
    const uint32_t idx = qsw.byte(il) | (((qhb >> (4 * (il & 1))) & 7u) << 8);
    const uint32_t gr = __ldg(&luts->iq1s_grid_gpu[idx]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t nib = (gr >> (((j & 3) * 8) + ((j >> 2) * 4))) & 0xfu;
      y[8 * il + j] = fm(dl, __fadd_rn(static_cast<float>(nib), delta));
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_IQ2_XXS>(const uint8_t* b, int ib, float (&y)[32], const GgmlIqLutBlob* luts) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> w;
  w.load(b + 2 + 8 * ib);
  const uint32_t a1 = w.w[1];
  const float db = fm(fm(d, 0.5f + static_cast<float>(a1 >> 28)), 0.25f);
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint64_t gr = __ldg(&luts->iq2xxs_grid[w.byte(l)]);
    const uint32_t signs = __ldg(&luts->ksigns_iq2xs[(a1 >> (7 * l)) & 127u]);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[8 * l + j] = neg_if(fm(db, static_cast<float>((gr >> (8 * j)) & 0xffu)), signs, j);
  }
}

template <> __device__ __forceinline__ void deq32<T_IQ2_XS>(const uint8_t* b, int ib, float (&y)[32], const GgmlIqLutBlob* luts) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> w;
  w.load(b + 2 + 8 * ib);
  Words<1> s;
  s.load(b + 66 + ib);
  const uint32_t sc = s.byte(0);
  const float db0 = fm(fm(d, 0.5f + static_cast<float>(sc & 0xfu)), 0.25f);
  const float db1 = fm(fm(d, 0.5f + static_cast<float>(sc >> 4)), 0.25f);
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t q = w.u16(2 * l);
    const uint64_t gr = __ldg(&luts->iq2xs_grid[q & 511u]);
    const uint32_t signs = __ldg(&luts->ksigns_iq2xs[q >> 9]);
    const float db = (l < 2) ? db0 : db1;
#pragma unroll
    for (int j = 0; j < 8; ++j) y[8 * l + j] = neg_if(fm(db, static_cast<float>((gr >> (8 * j)) & 0xffu)), signs, j);
  }
}

template <> __device__ __forceinline__ void deq32<T_IQ2_S>(const uint8_t* b, int ib, float (&y)[32], const GgmlIqLutBlob* luts) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<1> qs, sg, hs, sc;
  qs.load(b + 2 + 4 * ib);
  sg.load(b + 2 + 32 + 4 * ib);
  hs.load(b + 66 + ib);
  sc.load(b + 74 + ib);
  const uint32_t s = sc.byte(0), qh = hs.byte(0);
  const float db0 = fm(fm(d, 0.5f + static_cast<float>(s & 0xfu)), 0.25f);
  const float db1 = fm(fm(d, 0.5f + static_cast<float>(s >> 4)), 0.25f);
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const float dl = (l < 2) ? db0 : db1;
    const uint64_t gr = __ldg(&luts->iq2s_grid[qs.byte(l) | ((qh << (8 - 2 * l)) & 0x300u)]);
    const uint32_t signs = sg.byte(l);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[8 * l + j] = neg_if(fm(dl, static_cast<float>((gr >> (8 * j)) & 0xffu)), signs, j);
  }
}

template <> __device__ __forceinline__ void deq32<T_IQ3_XXS>(const uint8_t* b, int ib, float (&y)[32], const GgmlIqLutBlob* luts) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> qs;
  qs.load(b + 2 + 8 * ib);
  Words<1> sa;
  sa.load(b + 66 + 4 * ib);
  const uint32_t aux32 = sa.w[0];
  const float db = fm(fm(d, 0.5f + static_cast<float>(aux32 >> 28)), 0.5f);
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t signs = __ldg(&luts->ksigns_iq2xs[(aux32 >> (7 * l)) & 127u]);
    const uint32_t g1 = __ldg(&luts->iq3xxs_grid[qs.byte(2 * l)]);
    const uint32_t g2 = __ldg(&luts->iq3xxs_grid[qs.byte(2 * l + 1)]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[8 * l + j] = neg_if(fm(db, static_cast<float>((g1 >> (8 * j)) & 0xffu)), signs, j);
      y[8 * l + 4 + j] = neg_if(fm(db, static_cast<float>((g2 >> (8 * j)) & 0xffu)), signs, j + 4);
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_IQ3_S>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob* luts) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> qs;
  qs.load(b + 2 + 8 * g);
  Words<1> sg, hb, sc;
  sg.load(b + 74 + 4 * g);
  hb.load(b + 66 + g);
  sc.load(b + 106 + (g >> 1));
  const uint32_t s = sc.byte(0), qh = hb.byte(0);
  const float db = fm(d, static_cast<float>(1 + 2 * static_cast<int>((g & 1) ? (s >> 4) : (s & 0xfu))));
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t g1 = __ldg(&luts->iq3s_grid[qs.byte(2 * l) | ((qh << (8 - 2 * l)) & 256u)]);
    const uint32_t g2 = __ldg(&luts->iq3s_grid[qs.byte(2 * l + 1) | ((qh << (7 - 2 * l)) & 256u)]);
    const uint32_t signs = sg.byte(l);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[8 * l + j] = neg_if(fm(db, static_cast<float>((g1 >> (8 * j)) & 0xffu)), signs, j);
      y[8 * l + 4 + j] = neg_if(fm(db, static_cast<float>((g2 >> (8 * j)) & 0xffu)), signs, j + 4);
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_IQ4_NL>(const uint8_t* b, int, float (&y)[32], const GgmlIqLutBlob* luts) {
  Words<1> h;
  h.load(b);
  Words<4> w;
  w.load(b + 2);
  const float d = f16f(h.u16(0));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(j);
    y[j] = fm(d, static_cast<float>(__ldg(&luts->kvalues_iq4nl[q & 0xfu])));
    y[j + 16] = fm(d, static_cast<float>(__ldg(&luts->kvalues_iq4nl[q >> 4])));
  }
}

__device__ __forceinline__ void deq32_iq4nl_smem(const uint8_t* b, float (&y)[32], const float (&s_iq4nl)[16]) {
  Words<1> h;
  h.load(b);
  Words<4> w;
  w.load(b + 2);
  const float d = f16f(h.u16(0));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(j);
    y[j] = fm(d, s_iq4nl[q & 0xfu]);
    y[j + 16] = fm(d, s_iq4nl[q >> 4]);
  }
}

template <> __device__ __forceinline__ void deq32<T_IQ4_XS>(const uint8_t* b, int ib, float (&y)[32], const GgmlIqLutBlob* luts) {
  Words<2> hdr;
  hdr.load(b);
  const uint32_t w0 = hdr.w[0], w1 = hdr.w[1];
  const float d = f16f(w0 & 0xffffu);
  const uint32_t sh = w0 >> 16;
  const uint32_t sl = (w1 >> (8 * (ib >> 1))) & 0xffu;
  const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
  const float dl = fm(d, static_cast<float>(ls - 32));
  Words<4> qw;
  qw.load(b + 8 + 16 * ib);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t v = qw.w[k];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t qb = (v >> (8 * i)) & 0xffu;
      y[4 * k + i] = fm(dl, static_cast<float>(__ldg(&luts->kvalues_iq4nl[qb & 0xfu])));
      y[4 * k + i + 16] = fm(dl, static_cast<float>(__ldg(&luts->kvalues_iq4nl[qb >> 4])));
    }
  }
}

__device__ __forceinline__ void deq32_iq4xs_smem(const uint8_t* b, int ib, float (&y)[32], const float (&s_iq4nl)[16]) {
  Words<2> hdr;
  hdr.load(b);
  const uint32_t w0 = hdr.w[0], w1 = hdr.w[1];
  const float d = f16f(w0 & 0xffffu);
  const uint32_t sh = w0 >> 16;
  const uint32_t sl = (w1 >> (8 * (ib >> 1))) & 0xffu;
  const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
  const float dl = fm(d, static_cast<float>(ls - 32));
  Words<4> qw;
  qw.load(b + 8 + 16 * ib);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t v = qw.w[k];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t qb = (v >> (8 * i)) & 0xffu;
      y[4 * k + i] = fm(dl, s_iq4nl[qb & 0xfu]);
      y[4 * k + i + 16] = fm(dl, s_iq4nl[qb >> 4]);
    }
  }
}

template <> __device__ __forceinline__ void deq32<T_TQ1_0>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  const float d = f16f(static_cast<uint32_t>(b[52]) | (static_cast<uint32_t>(b[53]) << 8));
  const uint32_t pow3_lut = 0x511b0903u;  // bytes: 3, 9, 27, 81 (scalar, zero local constexpr array)
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const int j = 32 * g + k;
    int byte_idx = 0, digit = 0;
    if (j < 160) {
      byte_idx = j & 31;
      digit = j >> 5;
    } else if (j < 240) {
      byte_idx = 32 + ((j - 160) & 15);
      digit = (j - 160) >> 4;
    } else {
      byte_idx = 48 + ((j - 240) & 3);
      digit = (j - 240) >> 2;
    }
    const uint32_t p3 = (digit == 0) ? 1u : ((pow3_lut >> (8 * (digit - 1))) & 0xffu);
    const uint32_t shifted = (static_cast<uint32_t>(b[byte_idx]) * p3) & 0xffu;
    const int code = static_cast<int>((shifted * 3u) >> 8) - 1;
    y[k] = fm(d, static_cast<float>(code));
  }
}

template <> __device__ __forceinline__ void deq32<T_TQ2_0>(const uint8_t* b, int g, float (&y)[32], const GgmlIqLutBlob*) {
  Words<8> qs;
  qs.load(b + 32 * (g >> 2));
  Words<1> dw;
  dw.load(b + 64);
  const float d = f16f(dw.u16(0));
  const int shift = 2 * (g & 3);
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const int code = static_cast<int>((qs.byte(k) >> shift) & 3u) - 1;
    y[k] = fm(d, static_cast<float>(code));
  }
}

// ---- Helper Kernel: Cast strided FP32 activations [M, K] -> contiguous FP16 [M, K] ----
template <int = 0>
__global__ void __launch_bounds__(256) k_ggml_cast_f32_to_f16(
    const float* __restrict__ src, int ldx, int M, int K, __half* __restrict__ dst) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
       idx < total; idx += stride) {
    const int m = static_cast<int>(idx / static_cast<size_t>(K));
    const int k = static_cast<int>(idx - static_cast<size_t>(m) * static_cast<size_t>(K));
    dst[idx] = __float2half_rn(__ldg(src + static_cast<size_t>(m) * ldx + k));
  }
}

// ---- Kernel 1: Decode / Speculative-Verify Warp-per-Row Multi-Token GEMV (reuses decoded w[32] across up to 4 tokens) ----
template <int T, typename OutSegT>
__global__ void __launch_bounds__(256) k_ggml_gemv_sm86(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const float* __restrict__ x, int ldx, int M,
    OutSegT out_segs, bool accumulate, const GgmlIqLutBlob* __restrict__ luts) {
  static constexpr int kGPerBlk = Fmt<T>::BE >> 5;
  __shared__ float s_iq4nl[16];
  if constexpr (T == T_IQ4_NL || T == T_IQ4_XS) {
    if (threadIdx.x < 16) {
      s_iq4nl[threadIdx.x] = static_cast<float>(__ldg(&luts->kvalues_iq4nl[threadIdx.x]));
    }
    __syncthreads();
  }
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  const uint8_t* w_row = weight + static_cast<size_t>(row) * rb;
  const int ng = K >> 5;
  const bool x_vec4 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);

  for (int m0 = 0; m0 < M; m0 += 4) {
    const int mn = min(4, M - m0);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g = lane; g < ng; g += 32) {
      const int blk = g / kGPerBlk;
      const int sub = g % kGPerBlk;
      float w[32];
      if constexpr (T == T_IQ4_NL) {
        deq32_iq4nl_smem(w_row + static_cast<size_t>(blk) * Fmt<T>::BB, w, s_iq4nl);
      } else if constexpr (T == T_IQ4_XS) {
        deq32_iq4xs_smem(w_row + static_cast<size_t>(blk) * Fmt<T>::BB, sub, w, s_iq4nl);
      } else {
        deq32<T>(w_row + static_cast<size_t>(blk) * Fmt<T>::BB, sub, w, luts);
      }
      const int col = g << 5;

      if (x_vec4) {
        const float4* x0 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m0) * ldx + col);
        const float4* x1 = (mn > 1) ? reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + 1) * ldx + col) : nullptr;
        const float4* x2 = (mn > 2) ? reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + 2) * ldx + col) : nullptr;
        const float4* x3 = (mn > 3) ? reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + 3) * ldx + col) : nullptr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float w0 = w[4 * i + 0], w1 = w[4 * i + 1], w2 = w[4 * i + 2], w3 = w[4 * i + 3];
          {
            const float4 xv = __ldg(x0 + i);
            acc0 = __fmaf_rn(w0, xv.x, __fmaf_rn(w1, xv.y, __fmaf_rn(w2, xv.z, __fmaf_rn(w3, xv.w, acc0))));
          }
          if (mn > 1) {
            const float4 xv = __ldg(x1 + i);
            acc1 = __fmaf_rn(w0, xv.x, __fmaf_rn(w1, xv.y, __fmaf_rn(w2, xv.z, __fmaf_rn(w3, xv.w, acc1))));
          }
          if (mn > 2) {
            const float4 xv = __ldg(x2 + i);
            acc2 = __fmaf_rn(w0, xv.x, __fmaf_rn(w1, xv.y, __fmaf_rn(w2, xv.z, __fmaf_rn(w3, xv.w, acc2))));
          }
          if (mn > 3) {
            const float4 xv = __ldg(x3 + i);
            acc3 = __fmaf_rn(w0, xv.x, __fmaf_rn(w1, xv.y, __fmaf_rn(w2, xv.z, __fmaf_rn(w3, xv.w, acc3))));
          }
        }
      } else {
        const float* x0 = x + static_cast<size_t>(m0) * ldx + col;
        const float* x1 = (mn > 1) ? (x + static_cast<size_t>(m0 + 1) * ldx + col) : nullptr;
        const float* x2 = (mn > 2) ? (x + static_cast<size_t>(m0 + 2) * ldx + col) : nullptr;
        const float* x3 = (mn > 3) ? (x + static_cast<size_t>(m0 + 3) * ldx + col) : nullptr;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const float wi = w[i];
          acc0 = __fmaf_rn(wi, __ldg(x0 + i), acc0);
          if (mn > 1) acc1 = __fmaf_rn(wi, __ldg(x1 + i), acc1);
          if (mn > 2) acc2 = __fmaf_rn(wi, __ldg(x2 + i), acc2);
          if (mn > 3) acc3 = __fmaf_rn(wi, __ldg(x3 + i), acc3);
        }
      }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
      if (mn > 1) acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
      if (mn > 2) acc2 += __shfl_xor_sync(0xffffffffu, acc2, off);
      if (mn > 3) acc3 += __shfl_xor_sync(0xffffffffu, acc3, off);
    }

    if (lane == 0) {
      const float sc = out_segs.scale_at(row);
      const float vals[4] = {acc0 * sc, acc1 * sc, acc2 * sc, acc3 * sc};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (k < mn) {
          float* dst = out_segs.ptr(m0 + k, row);
          *dst = accumulate ? (*dst + vals[k]) : vals[k];
        }
      }
    }
  }
}


// ---- Fast Vectorized Q4_K GEMV (zero-spill uint4 + SMEM double-buffered, sm_70+) ----
__device__ __forceinline__ float q4k_fast_code_float(uint32_t c, int k) {
  return __int_as_float(
      __byte_perm(c, 0x3F000000u, 0x7044u | (static_cast<uint32_t>(k) << 8)));
}

__device__ __forceinline__ float q4k_fast_small_float(uint32_t v) {
  return __int_as_float(0x4B000000u | v) - 8388608.f;
}

__device__ __forceinline__ float q4k_fast_comp(const float4& v, int k) {
  return k == 0 ? v.x : (k == 1 ? v.y : (k == 2 ? v.z : v.w));
}

__device__ __forceinline__ uint32_t q4k_fast_word(const uint4& q, int g) {
  return g == 0 ? q.x : (g == 1 ? q.y : (g == 2 ? q.z : q.w));
}

__device__ __forceinline__ float q8_0_byte_f32(uint32_t u_xor80, int k) {
  return __int_as_float(__byte_perm(u_xor80, 0x4B000000u, 0x7650u | static_cast<uint32_t>(k))) - 8388736.0f;
}

__device__ __forceinline__ uint4 load_u4_align4(const uint8_t* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  }
  const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
  return make_uint4(__ldg(q + 0), __ldg(q + 1), __ldg(q + 2), __ldg(q + 3));
}

__device__ __forceinline__ uint4 load_u4_align2(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
  const uint32_t w0 = __ldg(q + 0);
  const uint32_t w1 = __ldg(q + 1);
  const uint32_t w2 = __ldg(q + 2);
  const uint32_t w3 = __ldg(q + 3);
  if ((a & 3u) == 0u) return make_uint4(w0, w1, w2, w3);
  const uint32_t w4 = __ldg(q + 4);
  return make_uint4(__funnelshift_r(w0, w1, 16u),
                    __funnelshift_r(w1, w2, 16u),
                    __funnelshift_r(w2, w3, 16u),
                    __funnelshift_r(w3, w4, 16u));
}

template <int T, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_q4k_fast_gemv_direct(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  const int sb = 144 * (lane >> 4);
  const int kk = (lane & 15) >> 1;
  const int c8 = 8 * (kk & 3);
  const bool up = kk >= 4;

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);
    const uint8_t* wrow[RW];
    bool valid[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      valid[i] = (o0 + i) < N;
      const int r = min(o0 + i, N - 1);
      wrow[i] = d_w + static_cast<size_t>(r) * rb;
    }

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    for (int st = 0; st < nsteps; ++st) {
      if (st < nfull || lane < 16) {
        float D[RW];
        float Nv[RW];
        uint4 q[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = wrow[i] + sb;
          const uint4 h = __ldg(reinterpret_cast<const uint4*>(wp));
          q[i] = __ldg(reinterpret_cast<const uint4*>(wp + 16 + 32 * (kk >> 1) + 16 * (lane & 1)));
          wrow[i] += 288;
          if (kk & 1) {
            q[i].x >>= 4;
            q[i].y >>= 4;
            q[i].z >>= 4;
            q[i].w >>= 4;
          }
          const uint32_t u0 = h.y >> c8;
          const uint32_t u1 = h.z >> c8;
          const uint32_t u2 = h.w >> c8;
          const uint32_t ls = up ? ((u2 & 15u) | ((u0 >> 2) & 48u)) : (u0 & 63u);
          const uint32_t lm = up ? (((u2 >> 4) & 15u) | ((u1 >> 2) & 48u)) : (u1 & 63u);
          const float d_val = __half2float(__ushort_as_half(static_cast<uint16_t>(h.x & 0xffffu)));
          const float m_val = __half2float(__ushort_as_half(static_cast<uint16_t>(h.x >> 16)));
          D[i] = (16.f * d_val) * q4k_fast_small_float(ls);
          Nv[i] = -fmaf(m_val, q4k_fast_small_float(lm), D[i]);
        }

        float s[RW][T];
        float sx[T];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) s[i][t] = 0.f;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) sx[t] = 0.f;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float f[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t word = q4k_fast_word(q[i], g);
            const uint32_t c = ((word << 3) & 0x78787878u) | 0x80808080u;
#pragma unroll
            for (int k = 0; k < 4; ++k) f[i][k] = q4k_fast_code_float(c, k);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const int tr = (t < n) ? t : 0;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                d_x + static_cast<size_t>(tr) * ldx + static_cast<size_t>(st) * 512 + 16 * lane + 4 * g));
#pragma unroll
            for (int k = 0; k < 4; ++k) sx[t] = __fadd_rn(sx[t], q4k_fast_comp(xv, k));
#pragma unroll
            for (int i = 0; i < RW; ++i) {
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                s[i][t] = fmaf(f[i][k], q4k_fast_comp(xv, k), s[i][t]);
              }
            }
          }
        }

#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) {
            acc[i][t] = fmaf(D[i], s[i][t], acc[i][t]);
            acc[i][t] = fmaf(Nv[i], sx[t], acc[i][t]);
          }
        }
      }
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const float sc = valid[i] ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float v = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && valid[i] && t < n) {
          const float scaled = v * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <int T, int RW, bool PF, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_q4k_fast_gemv_staged(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate) {
  constexpr int SL = T * 128;
  __shared__ __align__(16) float4 staged[2 * SL];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  if (nsteps <= 0) return;
  const int sb = 144 * (lane >> 4);
  const int kk = (lane & 15) >> 1;
  const int c8 = 8 * (kk & 3);
  const bool up = kk >= 4;

  auto fetch = [&](int st, float4 (&v)[4]) {
    if (warp >= T) return;
    if (st < nfull || lane < 16) {
      const float* xp = d_x + static_cast<size_t>(warp < n ? warp : 0) * ldx + static_cast<size_t>(st) * 512 + 16 * lane;
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = __ldg(reinterpret_cast<const float4*>(xp + 4 * g));
    } else {
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };

  auto store = [&](int slot, const float4 (&v)[4]) {
    if (warp >= T) return;
    float4* sp = staged + slot * SL;
#pragma unroll
    for (int g = 0; g < 4; ++g) sp[warp * 128 + 32 * g + lane] = v[g];
  };

  auto load = [&](const uint8_t* wp, int st, uint4& h, uint4& q) {
    if (st < nfull || lane < 16) {
      h = __ldg(reinterpret_cast<const uint4*>(wp + sb));
      q = __ldg(reinterpret_cast<const uint4*>(wp + sb + 16 + 32 * (kk >> 1) + 16 * (lane & 1)));
    }
  };

  auto decode = [&](const uint4& h, uint4& q, float& D, float& Nv) {
    if (kk & 1) {
      q.x >>= 4;
      q.y >>= 4;
      q.z >>= 4;
      q.w >>= 4;
    }
    const uint32_t u0 = h.y >> c8;
    const uint32_t u1 = h.z >> c8;
    const uint32_t u2 = h.w >> c8;
    const uint32_t ls = up ? ((u2 & 15u) | ((u0 >> 2) & 48u)) : (u0 & 63u);
    const uint32_t lm = up ? (((u2 >> 4) & 15u) | ((u1 >> 2) & 48u)) : (u1 & 63u);
    const float d_val = __half2float(__ushort_as_half(static_cast<uint16_t>(h.x & 0xffffu)));
    const float m_val = __half2float(__ushort_as_half(static_cast<uint16_t>(h.x >> 16)));
    D = (16.f * d_val) * q4k_fast_small_float(ls);
    Nv = -fmaf(m_val, q4k_fast_small_float(lm), D);
  };

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);
    auto row_ptr = [&](int i) -> const uint8_t* {
      return d_w + static_cast<size_t>(min(o0 + i, N - 1)) * rb;
    };

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    float4 v[4];
    uint4 next_h{}, next_q{};
    fetch(0, v);
    store(0, v);
    if constexpr (PF) load(row_ptr(0), 0, next_h, next_q);
    __syncthreads();

    for (int st = 0; st < nsteps; ++st) {
      const bool more = (st + 1) < nsteps;
      if (more) {
        fetch(st + 1, v);
        store((st + 1) & 1, v);
      }

      if (st < nfull || lane < 16) {
        float D[RW];
        float Nv[RW];
        uint4 q[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          uint4 h{};
          const uint8_t* rp = row_ptr(i);
          if constexpr (PF) {
            if (i == 0) {
              h = next_h;
              q[i] = next_q;
              if (more) load(rp + static_cast<size_t>(st + 1) * 288, st + 1, next_h, next_q);
            } else {
              load(rp + static_cast<size_t>(st) * 288, st, h, q[i]);
            }
          } else {
            load(rp + static_cast<size_t>(st) * 288, st, h, q[i]);
          }
          decode(h, q[i], D[i], Nv[i]);
        }

        const float4* sp = staged + (st & 1) * SL;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float w[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t word = q4k_fast_word(q[i], g);
            const uint32_t c = ((word << 3) & 0x78787878u) | 0x80808080u;
#pragma unroll
            for (int k = 0; k < 4; ++k) w[i][k] = fmaf(D[i], q4k_fast_code_float(c, k), Nv[i]);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const float4 xv = sp[t * 128 + 32 * g + lane];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
              acc[i][t] = fmaf(w[i][0], xv.x, fmaf(w[i][1], xv.y, fmaf(w[i][2], xv.z, fmaf(w[i][3], xv.w, acc[i][t]))));
            }
          }
        }
      }

      __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const bool v_ok = (o0 + i) < N;
      const float sc = v_ok ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float vout = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vout += __shfl_xor_sync(0xffffffffu, vout, o);
        if (lane == 0 && v_ok && t < n) {
          const float scaled = vout * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <typename OutSegT>
inline void launch_q4k_fast_gemv_sm86(cudaStream_t stream,
                                      const uint8_t* d_w, size_t rb, int N, int K,
                                      const float* d_x, int ldx, int M,
                                      const OutSegT& out_segs, bool accumulate) {
  if (N <= 0 || K <= 0 || M <= 0) return;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int n = (M - m0 < 8) ? (M - m0) : 8;
    const float* xm = d_x + static_cast<size_t>(m0) * ldx;
    if (n == 1) {
      const int blocks = (N + 31) / 32;
      k_q4k_fast_gemv_direct<1, 4, 3, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n == 2) {
      const int blocks = (N + 31) / 32;
      k_q4k_fast_gemv_direct<2, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n <= 4) {
      const int blocks = (N + 31) / 32;
      k_q4k_fast_gemv_staged<4, 4, false, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n == 5) {
      const int blocks = (N + 23) / 24;
      k_q4k_fast_gemv_staged<5, 3, true, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n == 6) {
      const int blocks = (N + 23) / 24;
      k_q4k_fast_gemv_staged<6, 3, false, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n == 7) {
      const int blocks = (N + 23) / 24;
      k_q4k_fast_gemv_staged<7, 3, false, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else {
      const int blocks = (N + 23) / 24;
      k_q4k_fast_gemv_staged<8, 3, false, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    }
  }
}

// ---- Fast Vectorized Q5_K GEMV (BB=176 16B-aligned, packed IEEE-754 codes, zero-spill, sm_70+) ----
__device__ __forceinline__ uint4 q5k_pack_codes(const uint4& ql, const uint4& qh, int lsh, int kk) {
  auto pack1 = [&](uint32_t l, uint32_t h) -> uint32_t {
    return (((l >> lsh) << 2) & 0x3C3C3C3Cu) | (((h >> kk) << 6) & 0x40404040u) | 0x80808080u;
  };
  return make_uint4(pack1(ql.x, qh.x), pack1(ql.y, qh.y), pack1(ql.z, qh.z), pack1(ql.w, qh.w));
}

template <int T, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_q5k_fast_gemv_direct(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  const int sb = 176 * (lane >> 4);
  const int kk = (lane & 15) >> 1;
  const int lsh = (kk & 1) * 4;
  const int c8 = 8 * (kk & 3);
  const bool up = kk >= 4;
  const int half_off = 16 * (lane & 1);
  const int ql_off = 48 + 32 * (kk >> 1) + half_off;

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);
    const uint8_t* wrow[RW];
    bool valid[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      valid[i] = (o0 + i) < N;
      const int r = min(o0 + i, N - 1);
      wrow[i] = d_w + static_cast<size_t>(r) * rb;
    }

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    for (int st = 0; st < nsteps; ++st) {
      if (st < nfull || lane < 16) {
        float D[RW];
        float Nv[RW];
        uint4 cp[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = wrow[i] + sb;
          const uint4 h = __ldg(reinterpret_cast<const uint4*>(wp));
          const uint4 qh = __ldg(reinterpret_cast<const uint4*>(wp + 16 + half_off));
          const uint4 ql = __ldg(reinterpret_cast<const uint4*>(wp + ql_off));
          wrow[i] += 352;
          cp[i] = q5k_pack_codes(ql, qh, lsh, kk);
          const uint32_t u0 = h.y >> c8;
          const uint32_t u1 = h.z >> c8;
          const uint32_t u2 = h.w >> c8;
          const uint32_t ls = up ? ((u2 & 15u) | ((u0 >> 2) & 48u)) : (u0 & 63u);
          const uint32_t lm = up ? (((u2 >> 4) & 15u) | ((u1 >> 2) & 48u)) : (u1 & 63u);
          const float d_val = __half2float(__ushort_as_half(static_cast<uint16_t>(h.x & 0xffffu)));
          const float m_val = __half2float(__ushort_as_half(static_cast<uint16_t>(h.x >> 16)));
          D[i] = (32.f * d_val) * q4k_fast_small_float(ls);
          Nv[i] = -fmaf(m_val, q4k_fast_small_float(lm), D[i]);
        }

        float s[RW][T];
        float sx[T];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) s[i][t] = 0.f;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) sx[t] = 0.f;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float f[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t c = q4k_fast_word(cp[i], g);
#pragma unroll
            for (int k = 0; k < 4; ++k) f[i][k] = q4k_fast_code_float(c, k);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const int tr = (t < n) ? t : 0;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                d_x + static_cast<size_t>(tr) * ldx + static_cast<size_t>(st) * 512 + 16 * lane + 4 * g));
#pragma unroll
            for (int k = 0; k < 4; ++k) sx[t] = __fadd_rn(sx[t], q4k_fast_comp(xv, k));
#pragma unroll
            for (int i = 0; i < RW; ++i) {
#pragma unroll
              for (int k = 0; k < 4; ++k) s[i][t] = fmaf(f[i][k], q4k_fast_comp(xv, k), s[i][t]);
            }
          }
        }

#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) {
            acc[i][t] = fmaf(D[i], s[i][t], acc[i][t]);
            acc[i][t] = fmaf(Nv[i], sx[t], acc[i][t]);
          }
        }
      }
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const float sc = valid[i] ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float v = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && valid[i] && t < n) {
          const float scaled = v * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <int T, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_q5k_fast_gemv_staged(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate) {
  constexpr int SL = T * 128;
  __shared__ __align__(16) float4 staged[2 * SL];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  if (nsteps <= 0) return;
  const int sb = 176 * (lane >> 4);
  const int kk = (lane & 15) >> 1;
  const int lsh = (kk & 1) * 4;
  const int c8 = 8 * (kk & 3);
  const bool up = kk >= 4;
  const int half_off = 16 * (lane & 1);
  const int ql_off = 48 + 32 * (kk >> 1) + half_off;

  auto fetch = [&](int st, float4 (&v)[4]) {
    if (warp >= T) return;
    if (st < nfull || lane < 16) {
      const float* xp = d_x + static_cast<size_t>(warp < n ? warp : 0) * ldx + static_cast<size_t>(st) * 512 + 16 * lane;
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = __ldg(reinterpret_cast<const float4*>(xp + 4 * g));
    } else {
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };

  auto store = [&](int slot, const float4 (&v)[4]) {
    if (warp >= T) return;
    float4* sp = staged + slot * SL;
#pragma unroll
    for (int g = 0; g < 4; ++g) sp[warp * 128 + 32 * g + lane] = v[g];
  };

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    float4 v[4];
    fetch(0, v);
    store(0, v);
    __syncthreads();

    for (int st = 0; st < nsteps; ++st) {
      const bool more = (st + 1) < nsteps;
      if (more) {
        fetch(st + 1, v);
        store((st + 1) & 1, v);
      }

      if (st < nfull || lane < 16) {
        float D[RW];
        float Nv[RW];
        uint4 cp[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = d_w + static_cast<size_t>(min(o0 + i, N - 1)) * rb + static_cast<size_t>(st) * 352 + sb;
          const uint4 h = __ldg(reinterpret_cast<const uint4*>(wp));
          const uint4 qh = __ldg(reinterpret_cast<const uint4*>(wp + 16 + half_off));
          const uint4 ql = __ldg(reinterpret_cast<const uint4*>(wp + ql_off));
          cp[i] = q5k_pack_codes(ql, qh, lsh, kk);
          const uint32_t u0 = h.y >> c8;
          const uint32_t u1 = h.z >> c8;
          const uint32_t u2 = h.w >> c8;
          const uint32_t ls = up ? ((u2 & 15u) | ((u0 >> 2) & 48u)) : (u0 & 63u);
          const uint32_t lm = up ? (((u2 >> 4) & 15u) | ((u1 >> 2) & 48u)) : (u1 & 63u);
          const float d_val = __half2float(__ushort_as_half(static_cast<uint16_t>(h.x & 0xffffu)));
          const float m_val = __half2float(__ushort_as_half(static_cast<uint16_t>(h.x >> 16)));
          D[i] = (32.f * d_val) * q4k_fast_small_float(ls);
          Nv[i] = -fmaf(m_val, q4k_fast_small_float(lm), D[i]);
        }

        const float4* sp = staged + (st & 1) * SL;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float w[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t c = q4k_fast_word(cp[i], g);
#pragma unroll
            for (int k = 0; k < 4; ++k) w[i][k] = fmaf(D[i], q4k_fast_code_float(c, k), Nv[i]);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const float4 xv = sp[t * 128 + 32 * g + lane];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
              acc[i][t] = fmaf(w[i][0], xv.x, fmaf(w[i][1], xv.y, fmaf(w[i][2], xv.z, fmaf(w[i][3], xv.w, acc[i][t]))));
            }
          }
        }
      }

      __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const bool v_ok = (o0 + i) < N;
      const float sc = v_ok ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float vout = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vout += __shfl_xor_sync(0xffffffffu, vout, o);
        if (lane == 0 && v_ok && t < n) {
          const float scaled = vout * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <typename OutSegT>
inline void launch_q5k_fast_gemv_sm86(cudaStream_t stream,
                                      const uint8_t* d_w, size_t rb, int N, int K,
                                      const float* d_x, int ldx, int M,
                                      const OutSegT& out_segs, bool accumulate) {
  if (N <= 0 || K <= 0 || M <= 0) return;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int n = (M - m0 < 8) ? (M - m0) : 8;
    const float* xm = d_x + static_cast<size_t>(m0) * ldx;
    if (n == 1) {
      const int blocks = (N + 31) / 32;
      k_q5k_fast_gemv_direct<1, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n == 2) {
      const int blocks = (N + 31) / 32;
      k_q5k_fast_gemv_direct<2, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n <= 4) {
      const int blocks = (N + 31) / 32;
      k_q5k_fast_gemv_staged<4, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n <= 6) {
      const int blocks = (N + 23) / 24;
      k_q5k_fast_gemv_staged<6, 3, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else {
      const int blocks = (N + 23) / 24;
      k_q5k_fast_gemv_staged<8, 3, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    }
  }
}

// ---- Fast Vectorized Q6_K GEMV (BB=210, 16 lanes/superblock, packed IEEE-754 codes, zero-spill, sm_70+) ----
__device__ __forceinline__ uint4 q6k_pack_codes(const uint4& ql, const uint4& qh, int lsh, int hsh) {
  auto pack1 = [&](uint32_t l, uint32_t h) -> uint32_t {
    return (((l >> lsh) << 1) & 0x1E1E1E1Eu) | (((h >> hsh) << 5) & 0x60606060u) | 0x80808080u;
  };
  return make_uint4(pack1(ql.x, qh.x), pack1(ql.y, qh.y), pack1(ql.z, qh.z), pack1(ql.w, qh.w));
}

template <int T, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_q6k_fast_gemv_direct(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  const int sb = 210 * (lane >> 4);
  const int sub16 = lane & 15;
  const int gg = sub16 >> 1;
  const int hi16 = sub16 & 1;
  const int nh = gg >> 2;
  const int qq = gg & 3;
  const int lsh = (qq >> 1) * 4;
  const int hsh = 2 * qq;
  const int ql_off = 64 * nh + 32 * (qq & 1) + 16 * hi16;
  const int qh_off = 128 + 32 * nh + 16 * hi16;

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);
    const uint8_t* wrow[RW];
    bool valid[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      valid[i] = (o0 + i) < N;
      const int r = min(o0 + i, N - 1);
      wrow[i] = d_w + static_cast<size_t>(r) * rb;
    }

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    for (int st = 0; st < nsteps; ++st) {
      if (st < nfull || lane < 16) {
        float D[RW];
        float Nv[RW];
        uint4 cp[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = wrow[i] + sb;
          const uint4 ql = load_u4_align2(wp + ql_off);
          const uint4 qh = load_u4_align2(wp + qh_off);
          const float d_val = f16f(__ldg(reinterpret_cast<const uint16_t*>(wp + 208)));
          const int8_t sc_i8 = __ldg(reinterpret_cast<const int8_t*>(wp + 192 + sub16));
          wrow[i] += 420;
          cp[i] = q6k_pack_codes(ql, qh, lsh, hsh);
          const float dl = fm(d_val, static_cast<float>(sc_i8));
          D[i] = 64.0f * dl;
          Nv[i] = -96.0f * dl;
        }

        float s[RW][T];
        float sx[T];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) s[i][t] = 0.f;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) sx[t] = 0.f;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float f[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t c = q4k_fast_word(cp[i], g);
#pragma unroll
            for (int k = 0; k < 4; ++k) f[i][k] = q4k_fast_code_float(c, k);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const int tr = (t < n) ? t : 0;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                d_x + static_cast<size_t>(tr) * ldx + static_cast<size_t>(st) * 512 + 16 * lane + 4 * g));
#pragma unroll
            for (int k = 0; k < 4; ++k) sx[t] = __fadd_rn(sx[t], q4k_fast_comp(xv, k));
#pragma unroll
            for (int i = 0; i < RW; ++i) {
#pragma unroll
              for (int k = 0; k < 4; ++k) s[i][t] = fmaf(f[i][k], q4k_fast_comp(xv, k), s[i][t]);
            }
          }
        }

#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) {
            acc[i][t] = fmaf(D[i], s[i][t], acc[i][t]);
            acc[i][t] = fmaf(Nv[i], sx[t], acc[i][t]);
          }
        }
      }
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const float sc = valid[i] ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float v = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && valid[i] && t < n) {
          const float scaled = v * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <int T, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_q6k_fast_gemv_staged(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate) {
  constexpr int SL = T * 128;
  __shared__ __align__(16) float4 staged[2 * SL];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  if (nsteps <= 0) return;
  const int sb = 210 * (lane >> 4);
  const int sub16 = lane & 15;
  const int gg = sub16 >> 1;
  const int hi16 = sub16 & 1;
  const int nh = gg >> 2;
  const int qq = gg & 3;
  const int lsh = (qq >> 1) * 4;
  const int hsh = 2 * qq;
  const int ql_off = 64 * nh + 32 * (qq & 1) + 16 * hi16;
  const int qh_off = 128 + 32 * nh + 16 * hi16;

  auto fetch = [&](int st, float4 (&v)[4]) {
    if (warp >= T) return;
    if (st < nfull || lane < 16) {
      const float* xp = d_x + static_cast<size_t>(warp < n ? warp : 0) * ldx + static_cast<size_t>(st) * 512 + 16 * lane;
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = __ldg(reinterpret_cast<const float4*>(xp + 4 * g));
    } else {
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };

  auto store = [&](int slot, const float4 (&v)[4]) {
    if (warp >= T) return;
    float4* sp = staged + slot * SL;
#pragma unroll
    for (int g = 0; g < 4; ++g) sp[warp * 128 + 32 * g + lane] = v[g];
  };

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    float4 v[4];
    fetch(0, v);
    store(0, v);
    __syncthreads();

    for (int st = 0; st < nsteps; ++st) {
      const bool more = (st + 1) < nsteps;
      if (more) {
        fetch(st + 1, v);
        store((st + 1) & 1, v);
      }

      if (st < nfull || lane < 16) {
        float D[RW];
        float Nv[RW];
        uint4 cp[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = d_w + static_cast<size_t>(min(o0 + i, N - 1)) * rb + static_cast<size_t>(st) * 420 + sb;
          const uint4 ql = load_u4_align2(wp + ql_off);
          const uint4 qh = load_u4_align2(wp + qh_off);
          const float d_val = f16f(__ldg(reinterpret_cast<const uint16_t*>(wp + 208)));
          const int8_t sc_i8 = __ldg(reinterpret_cast<const int8_t*>(wp + 192 + sub16));
          cp[i] = q6k_pack_codes(ql, qh, lsh, hsh);
          const float dl = fm(d_val, static_cast<float>(sc_i8));
          D[i] = 64.0f * dl;
          Nv[i] = -96.0f * dl;
        }

        const float4* sp = staged + (st & 1) * SL;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float w[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t c = q4k_fast_word(cp[i], g);
#pragma unroll
            for (int k = 0; k < 4; ++k) w[i][k] = fmaf(D[i], q4k_fast_code_float(c, k), Nv[i]);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const float4 xv = sp[t * 128 + 32 * g + lane];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
              acc[i][t] = fmaf(w[i][0], xv.x, fmaf(w[i][1], xv.y, fmaf(w[i][2], xv.z, fmaf(w[i][3], xv.w, acc[i][t]))));
            }
          }
        }
      }

      __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const bool v_ok = (o0 + i) < N;
      const float sc = v_ok ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float vout = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vout += __shfl_xor_sync(0xffffffffu, vout, o);
        if (lane == 0 && v_ok && t < n) {
          const float scaled = vout * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <typename OutSegT>
inline void launch_q6k_fast_gemv_sm86(cudaStream_t stream,
                                      const uint8_t* d_w, size_t rb, int N, int K,
                                      const float* d_x, int ldx, int M,
                                      const OutSegT& out_segs, bool accumulate) {
  if (N <= 0 || K <= 0 || M <= 0) return;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int n = (M - m0 < 8) ? (M - m0) : 8;
    const float* xm = d_x + static_cast<size_t>(m0) * ldx;
    if (n == 1) {
      const int blocks = (N + 31) / 32;
      k_q6k_fast_gemv_direct<1, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n == 2) {
      const int blocks = (N + 31) / 32;
      k_q6k_fast_gemv_direct<2, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n <= 4) {
      const int blocks = (N + 31) / 32;
      k_q6k_fast_gemv_staged<4, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n <= 6) {
      const int blocks = (N + 23) / 24;
      k_q6k_fast_gemv_staged<6, 3, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else {
      const int blocks = (N + 23) / 24;
      k_q6k_fast_gemv_staged<8, 3, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    }
  }
}

// ---- Fast Vectorized Q8_0 GEMV (BB=34, BE=32, 2 lanes/block = 16 blocks/step, zero-spill, sm_70+) ----
template <int T, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_q8_0_fast_gemv_direct(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  const int blk_off = 34 * (lane >> 1);
  const int half_off = 2 + 16 * (lane & 1);

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);
    const uint8_t* wrow[RW];
    bool valid[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      valid[i] = (o0 + i) < N;
      const int r = min(o0 + i, N - 1);
      wrow[i] = d_w + static_cast<size_t>(r) * rb;
    }

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    for (int st = 0; st < nsteps; ++st) {
      const int k_col = st * 512 + 16 * lane;
      if (st < nfull || k_col < K) {
        float D[RW];
        uint4 q[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = wrow[i] + blk_off;
          D[i] = f16f(__ldg(reinterpret_cast<const uint16_t*>(wp)));
          q[i] = load_u4_align2(wp + half_off);
          wrow[i] += 544;
        }

        float s[RW][T];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) s[i][t] = 0.f;
        }

#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float f[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t u = q4k_fast_word(q[i], g) ^ 0x80808080u;
#pragma unroll
            for (int k = 0; k < 4; ++k) f[i][k] = q8_0_byte_f32(u, k);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const int tr = (t < n) ? t : 0;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                d_x + static_cast<size_t>(tr) * ldx + static_cast<size_t>(k_col) + 4 * g));
#pragma unroll
            for (int i = 0; i < RW; ++i) {
#pragma unroll
              for (int k = 0; k < 4; ++k) s[i][t] = fmaf(f[i][k], q4k_fast_comp(xv, k), s[i][t]);
            }
          }
        }

#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) acc[i][t] = fmaf(D[i], s[i][t], acc[i][t]);
        }
      }
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const float sc = valid[i] ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float v = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && valid[i] && t < n) {
          const float scaled = v * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <int T, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_q8_0_fast_gemv_staged(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate) {
  constexpr int SL = T * 128;
  __shared__ __align__(16) float4 staged[2 * SL];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  if (nsteps <= 0) return;
  const int blk_off = 34 * (lane >> 1);
  const int half_off = 2 + 16 * (lane & 1);

  auto fetch = [&](int st, float4 (&v)[4]) {
    if (warp >= T) return;
    const int k_col = st * 512 + 16 * lane;
    if (st < nfull || k_col < K) {
      const float* xp = d_x + static_cast<size_t>(warp < n ? warp : 0) * ldx + static_cast<size_t>(k_col);
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = __ldg(reinterpret_cast<const float4*>(xp + 4 * g));
    } else {
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };

  auto store = [&](int slot, const float4 (&v)[4]) {
    if (warp >= T) return;
    float4* sp = staged + slot * SL;
#pragma unroll
    for (int g = 0; g < 4; ++g) sp[warp * 128 + 32 * g + lane] = v[g];
  };

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    float4 v[4];
    fetch(0, v);
    store(0, v);
    __syncthreads();

    for (int st = 0; st < nsteps; ++st) {
      const bool more = (st + 1) < nsteps;
      if (more) {
        fetch(st + 1, v);
        store((st + 1) & 1, v);
      }

      const int k_col = st * 512 + 16 * lane;
      if (st < nfull || k_col < K) {
        float D[RW];
        uint4 q[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = d_w + static_cast<size_t>(min(o0 + i, N - 1)) * rb + static_cast<size_t>(st) * 544 + blk_off;
          D[i] = f16f(__ldg(reinterpret_cast<const uint16_t*>(wp)));
          q[i] = load_u4_align2(wp + half_off);
        }

        const float4* sp = staged + (st & 1) * SL;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float w[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t u = q4k_fast_word(q[i], g) ^ 0x80808080u;
#pragma unroll
            for (int k = 0; k < 4; ++k) w[i][k] = fm(D[i], q8_0_byte_f32(u, k));
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const float4 xv = sp[t * 128 + 32 * g + lane];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
              acc[i][t] = fmaf(w[i][0], xv.x, fmaf(w[i][1], xv.y, fmaf(w[i][2], xv.z, fmaf(w[i][3], xv.w, acc[i][t]))));
            }
          }
        }
      }

      __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const bool v_ok = (o0 + i) < N;
      const float sc = v_ok ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float vout = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vout += __shfl_xor_sync(0xffffffffu, vout, o);
        if (lane == 0 && v_ok && t < n) {
          const float scaled = vout * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

// ---- Fast Symmetric Block-32 Activation Quantizer (`FP32 -> Q8_1`) + Single-Pass `__dp4a` Q8_0 Batched GEMV ----
template <int = 0>
__global__ void __launch_bounds__(256, 4) k_quant_f32_to_q8_1_blk32(
    const float* __restrict__ x, int ldx, int M, int K,
    int8_t* __restrict__ dst_q, float* __restrict__ dst_d) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nb32 = K >> 5;
  const int total_blks = M * nb32;
  const int stride = static_cast<int>(gridDim.x) * 8;

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_blks; job += stride) {
    const int m = job / nb32;
    const int b = job - m * nb32;
    const float v = __ldg(x + static_cast<size_t>(m) * static_cast<size_t>(ldx) +
                          static_cast<size_t>(b << 5) + lane);
    const bool v_fin = isfinite(v);
    float amax = v_fin ? fabsf(v) : 0.0f;
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
    }
    const bool ok = (amax > 0.0f) && isfinite(amax);
    const float d = ok ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = ok ? (127.0f / amax) : 0.0f;
    const float sv = (ok && v_fin) ? (v * inv_d) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(sv)));
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
      const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(m) * static_cast<size_t>(K) +
                                  static_cast<size_t>(b << 5))[lane >> 2] = packed;
    }
    if (lane == 0) {
      dst_d[static_cast<size_t>(m) * static_cast<size_t>(nb32) + b] = d;
    }
  }
}

template <int T_MAX, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_q8_0_dp4a_gemv(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const int8_t* __restrict__ d_xq, const float* __restrict__ d_xd,
    int n, int m_offset, OutSegT out_segs, bool accumulate) {
  __shared__ __align__(16) uint4 s_q[2][T_MAX][32];
  __shared__ __align__(16) float s_d[2][T_MAX][16];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nb32 = K >> 5;
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  if (nsteps <= 0) return;

  const int blk_off = 34 * (lane >> 1);
  const int half_off = 2 + 16 * (lane & 1);
  const int blk_in_step = lane >> 1;
  constexpr int kToksPerWarp = (T_MAX + 7) / 8;

  auto fetch_smem = [&](int st, int slot) {
    const int k_col = st * 512 + 16 * lane;
    const bool q_ok = (st < nfull) || (k_col < K);
    const int k_b32 = st * 16 + lane;
    const bool d_ok = (lane < 16) && ((st < nfull) || (k_b32 < nb32));
#pragma unroll
    for (int u = 0; u < kToksPerWarp; ++u) {
      const int t = warp + u * 8;
      if (t < T_MAX) {
        const int tr = (t < n) ? t : 0;
        s_q[slot][t][lane] = q_ok
                                 ? __ldg(reinterpret_cast<const uint4*>(
                                       d_xq + static_cast<size_t>(tr) * static_cast<size_t>(K) + k_col))
                                 : make_uint4(0u, 0u, 0u, 0u);
        if (lane < 16) {
          s_d[slot][t][lane] =
              d_ok ? __ldg(d_xd + static_cast<size_t>(tr) * static_cast<size_t>(nb32) + k_b32) : 0.0f;
        }
      }
    }
  };

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);

    float acc[RW][T_MAX];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T_MAX; ++t) acc[i][t] = 0.0f;
    }

    fetch_smem(0, 0);
    __syncthreads();

    for (int st = 0; st < nsteps; ++st) {
      const int cur = st & 1;
      if (st + 1 < nsteps) {
        fetch_smem(st + 1, cur ^ 1);
      }

      const int k_col = st * 512 + 16 * lane;
      if (st < nfull || k_col < K) {
        float D[RW];
        uint4 wq[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = d_w + static_cast<size_t>(min(o0 + i, N - 1)) * rb +
                              static_cast<size_t>(st) * 544u + blk_off;
          D[i] = f16f(__ldg(reinterpret_cast<const uint16_t*>(wp)));
          wq[i] = load_u4_align2(wp + half_off);
        }

#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
          const uint4 xv = s_q[cur][t][lane];
          const float dx = s_d[cur][t][blk_in_step];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            int32_t idot = 0;
            idot = q8_dp4a_s8s8(static_cast<int32_t>(wq[i].x), static_cast<int32_t>(xv.x), idot);
            idot = q8_dp4a_s8s8(static_cast<int32_t>(wq[i].y), static_cast<int32_t>(xv.y), idot);
            idot = q8_dp4a_s8s8(static_cast<int32_t>(wq[i].z), static_cast<int32_t>(xv.z), idot);
            idot = q8_dp4a_s8s8(static_cast<int32_t>(wq[i].w), static_cast<int32_t>(xv.w), idot);
            acc[i][t] = fmaf(D[i] * dx, static_cast<float>(idot), acc[i][t]);
          }
        }
      }

      __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const bool v_ok = (o0 + i) < N;
      const float sc = v_ok ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T_MAX; ++t) {
        float vout = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vout += __shfl_xor_sync(0xffffffffu, vout, o);
        if (lane == 0 && v_ok && t < n) {
          const float scaled = vout * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <typename OutSegT>
inline void launch_q8_0_dp4a_gemv_sm86(cudaStream_t stream,
                                       const uint8_t* d_w, size_t rb, int N, int K,
                                       const float* d_x, int ldx, int M,
                                       const OutSegT& out_segs, bool accumulate,
                                       const Q8_1ActScratch* sc) {
  if (N <= 0 || K <= 0 || M <= 0 || sc == nullptr) return;
  const int nb32 = K >> 5;
  const bool hopper_wide_sm = (q8_current_device_cc() >= 90);
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int n = (M - m0 < 16) ? (M - m0) : 16;
    const float* xm = d_x + static_cast<size_t>(m0) * static_cast<size_t>(ldx);
    if (n == 1) {
      const int blocks = (N + 31) / 32;
      k_q8_0_fast_gemv_direct<1, 4, 3, OutSegT><<<blocks, 256, 0, stream>>>(
          d_w, rb, N, K, xm, ldx, 1, m0, out_segs, accumulate);
      continue;
    }
    const int q_grid = std::min(4096, (n * nb32 + 7) / 8);
    k_quant_f32_to_q8_1_blk32<><<<q_grid, 256, 0, stream>>>(xm, ldx, n, K, sc->d_q, sc->d_d);
    if (n <= 4) {
      if (hopper_wide_sm && N <= 8192) {
        const int blocks = (N + 15) / 16;
        k_q8_0_dp4a_gemv<4, 2, 3, OutSegT><<<blocks, 256, 0, stream>>>(
            d_w, rb, N, K, sc->d_q, sc->d_d, n, m0, out_segs, accumulate);
      } else {
        const int blocks = (N + 31) / 32;
        k_q8_0_dp4a_gemv<4, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(
            d_w, rb, N, K, sc->d_q, sc->d_d, n, m0, out_segs, accumulate);
      }
    } else if (n <= 8) {
      const int blocks = (N + 15) / 16;
      k_q8_0_dp4a_gemv<8, 2, 2, OutSegT><<<blocks, 256, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, n, m0, out_segs, accumulate);
    } else {
      const int blocks = (N + 15) / 16;
      k_q8_0_dp4a_gemv<16, 2, 2, OutSegT><<<blocks, 256, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, n, m0, out_segs, accumulate);
    }
  }
}

// ---- Zero-Shuffle Alignment-Safe Exact-Bounds HBM Loaders (`8 B` / `16 B`, 2-byte aligned, Zero OOB) ----
// Every thread loads its own contiguous `Q8_0` slice directly into registers without `__shfl_sync`, allowing
// all global `LDG` requests across the CTA to overlap in flight behind Tensor Core `WMMA`/`IMMA` math.
__device__ __forceinline__ uint4 load_u4_align2_exact(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  if ((a & 3u) == 0u) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a);
    return make_uint4(wld_u32(q + 0), wld_u32(q + 1), wld_u32(q + 2), wld_u32(q + 3));
  }
  const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
  const uint32_t* q = reinterpret_cast<const uint32_t*>(a + 2u);
  const uint32_t w0 = wld_u32(q + 0);
  const uint32_t w1 = wld_u32(q + 1);
  const uint32_t w2 = wld_u32(q + 2);
  const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 14));
  return make_uint4(
      static_cast<uint32_t>(lo) | (w0 << 16),
      __funnelshift_r(w0, w1, 16u),
      __funnelshift_r(w1, w2, 16u),
      (w2 >> 16) | (static_cast<uint32_t>(hi) << 16));
}

__device__ __forceinline__ uint2 load_u2_align2_exact(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  if ((a & 3u) == 0u) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a);
    return make_uint2(wld_u32(q + 0), wld_u32(q + 1));
  }
  const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
  const uint32_t mid = wld_u32(reinterpret_cast<const uint32_t*>(a + 2u));
  const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 6));
  return make_uint2(
      static_cast<uint32_t>(lo) | (mid << 16),
      (mid >> 16) | (static_cast<uint32_t>(hi) << 16));
}

// ---- Kernel A (`sm_80+`): Fused Zero-HBM-Scratch-Write Q8_0 x Q8_1 INT8 IMMA Tensor Core GEMM ----
// Uses native `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`k = 32` matches `Q8_0`/`Q8_1` 1:1).
// Eliminates warp-shuffle serialization by issuing zero-shuffle `load_u4_align2_exact` weight prefetches
// directly into registers BEFORE the `sb=0..3` IMMA loop, overlapping both HBM weight loads and `cp.async`
// `Q8_1` activation staging behind Tensor Core IMMA (`1.0x` weight HBM traffic, 0 scratch writes, 0 spills).
template <int BM, int WN, int WM, typename OutSegT>
__global__ void __launch_bounds__(WN * WM * 32, (WN * WM <= 2) ? 4 : ((WN * WM <= 4) ? 3 : 2))
k_q8_0_imma_s8_sm80(const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
                    const int8_t* __restrict__ d_xq, const float* __restrict__ d_xd,
                    int M, OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int BN = WN * 16;
  static constexpr int NWARPS = WN * WM;
  static constexpr int kThreads = NWARPS * 32;
  static constexpr int MT_W = BM / WM;
  static constexpr int kMTiles8 = MT_W / 8;
  static constexpr int kWTotalHalves = BN * 8;  // BN rows x 4 Q8_0 blocks x 2 halves (16 B each)
  static constexpr int kWPerThread = kWTotalHalves / kThreads;
  static_assert((BM % (WM * 8)) == 0, "BM must be divisible by WM * 8");
  static_assert((kWTotalHalves % kThreads) == 0, "BN * 8 must be divisible by kThreads");

  struct alignas(16) ImmaQ8Smem {
    int32_t xq[2][BM][32];
    float xd[2][BM][4];
    int32_t wq[BN][32];
    float wd[BN][4];
  };
  static_assert(sizeof(ImmaQ8Smem) <= 49152, "k_q8_0_imma_s8_sm80 SMEM must fit <= 48 KiB default limit");
  __shared__ ImmaQ8Smem sm;

  const int row_cta = static_cast<int>(blockIdx.x) * BN;
  const int m_cta = static_cast<int>(blockIdx.y) * BM;
  const int nb32 = K >> 5;
  const int n_steps = (nb32 + 3) >> 2;
  if (row_cta >= N || m_cta >= M || n_steps <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn_id = warp / WM;
  const int wm_id = warp % WM;
  const int row_w = wn_id * 16;
  const int m_w = wm_id * MT_W;
  const int g = lane >> 2;  // 0..7
  const int t4 = lane & 3;  // 0..3
  const int swz_g = g << 2;

  auto stage_x_async = [&](int b0, int buf) {
    for (int idx = tid; idx < BM * 8; idx += kThreads) {
      const int r = idx >> 3;
      const int c4 = idx & 7;
      const int sb = c4 >> 1;
      const int c4_swz = c4 ^ (r & 7);
      const int tok = m_cta + r;
      const bool pred = (tok < M) && ((b0 + sb) < nb32);
      const void* src = pred
                            ? static_cast<const void*>(
                                  d_xq + static_cast<size_t>(tok) * static_cast<size_t>(K) +
                                  static_cast<size_t>(b0 << 5) + static_cast<size_t>(c4 << 4))
                            : static_cast<const void*>(d_xq);
      vx::gpu::cp_async_cg_16B_pred(reinterpret_cast<uint4*>(sm.xq[buf][r]) + c4_swz, src, pred);
    }
    for (int idx = tid; idx < BM * 4; idx += kThreads) {
      const int r = idx >> 2;
      const int sb = idx & 3;
      const int tok = m_cta + r;
      const bool pred = (tok < M) && ((b0 + sb) < nb32);
      const void* src = pred
                            ? static_cast<const void*>(
                                  d_xd + static_cast<size_t>(tok) * static_cast<size_t>(nb32) +
                                  static_cast<size_t>(b0 + sb))
                            : static_cast<const void*>(d_xd);
      vx::gpu::cp_async_ca_4B_pred(&sm.xd[buf][r][sb], src, pred);
    }
    vx::gpu::cp_async_commit();
  };

  // Zero-shuffle parallel weight prefetch into registers (all `kWPerThread` loads independent in HBM3/GDDR).
  uint4 wq_reg[kWPerThread];
  uint16_t wd_reg[kWPerThread];
  auto prefetch_w_regs = [&](int b0) {
#pragma unroll
    for (int c = 0; c < kWPerThread; ++c) {
      const int idx = tid + c * kThreads;
      const int r_loc = idx >> 3;
      const int sb = (idx >> 1) & 3;
      const int half = idx & 1;
      const int g_row = row_cta + r_loc;
      if (g_row < N && (b0 + sb) < nb32) {
        const uint8_t* p_blk =
            d_w + static_cast<size_t>(g_row) * rb + static_cast<size_t>(b0 + sb) * 34u;
        wq_reg[c] = load_u4_align2_exact(p_blk + 2u + static_cast<size_t>(half) * 16u);
        wd_reg[c] = (half == 0) ? __ldg(reinterpret_cast<const uint16_t*>(p_blk)) : uint16_t(0);
      } else {
        wq_reg[c] = make_uint4(0u, 0u, 0u, 0u);
        wd_reg[c] = 0u;
      }
    }
  };

  // Single 128-bit STS per half-block (`col_swz = (c4 ^ (r_loc & 7))` preserves 16B contiguity).
  auto commit_w_smem = [&]() {
#pragma unroll
    for (int c = 0; c < kWPerThread; ++c) {
      const int idx = tid + c * kThreads;
      const int r_loc = idx >> 3;
      const int c4 = idx & 7;
      const int sb = c4 >> 1;
      const int half = c4 & 1;
      const int c4_swz = c4 ^ (r_loc & 7);
      reinterpret_cast<uint4*>(sm.wq[r_loc])[c4_swz] = wq_reg[c];
      if (half == 0) {
        const float d_raw = f16f(wd_reg[c]);
        sm.wd[r_loc][sb] = isfinite(d_raw) ? d_raw : 0.0f;
      }
    }
  };

  float facc[kMTiles8][4];
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    facc[mt][0] = 0.0f;
    facc[mt][1] = 0.0f;
    facc[mt][2] = 0.0f;
    facc[mt][3] = 0.0f;
  }

  stage_x_async(0, 0);
  prefetch_w_regs(0);
  commit_w_smem();
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  for (int step = 0; step < n_steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (step + 1) < n_steps;
    if (has_next) {
      stage_x_async((step + 1) << 2, nxt);
      prefetch_w_regs((step + 1) << 2);
    }

#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
      const int k_lo = ((sb << 3) | t4) ^ swz_g;
      const int k_hi = ((sb << 3) | 4 | t4) ^ swz_g;
      const int32_t a0 = sm.wq[row_w + g][k_lo];
      const int32_t a1 = sm.wq[row_w + g + 8][k_lo];
      const int32_t a2 = sm.wq[row_w + g][k_hi];
      const int32_t a3 = sm.wq[row_w + g + 8][k_hi];
      const float dw0 = sm.wd[row_w + g][sb];
      const float dw1 = sm.wd[row_w + g + 8][sb];

#pragma unroll
      for (int mt = 0; mt < kMTiles8; ++mt) {
        const int m_g = m_w + (mt << 3) + g;
        const int32_t b0_q = sm.xq[cur][m_g][k_lo];
        const int32_t b1_q = sm.xq[cur][m_g][k_hi];
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0_q, b1_q);
        const int c0 = m_w + (mt << 3) + (t4 << 1);
        const float dx0 = sm.xd[cur][c0][sb];
        const float dx1 = sm.xd[cur][c0 + 1][sb];
        facc[mt][0] = __fmaf_rn(__fmul_rn(dw0, dx0), static_cast<float>(id0), facc[mt][0]);
        facc[mt][1] = __fmaf_rn(__fmul_rn(dw0, dx1), static_cast<float>(id1), facc[mt][1]);
        facc[mt][2] = __fmaf_rn(__fmul_rn(dw1, dx0), static_cast<float>(id2), facc[mt][2]);
        facc[mt][3] = __fmaf_rn(__fmul_rn(dw1, dx1), static_cast<float>(id3), facc[mt][3]);
      }
    }

    if (has_next) {
      __syncthreads();
      commit_w_smem();
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  const int out_r0 = row_cta + row_w + g;
  const int out_r1 = out_r0 + 8;
  const float sc0 = (out_r0 < N) ? out_segs.scale_at(out_r0) : 0.0f;
  const float sc1 = (out_r1 < N) ? out_segs.scale_at(out_r1) : 0.0f;
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    const int tok0 = m_cta + m_w + (mt << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    if (tok0 < M) {
      if (out_r0 < N) {
        const float v = __fmul_rn(facc[mt][0], sc0);
        float* dst = out_segs.ptr(tok0, out_r0);
        *dst = accumulate ? __fadd_rn(*dst, v) : v;
      }
      if (out_r1 < N) {
        const float v = __fmul_rn(facc[mt][2], sc1);
        float* dst = out_segs.ptr(tok0, out_r1);
        *dst = accumulate ? __fadd_rn(*dst, v) : v;
      }
    }
    if (tok1 < M) {
      if (out_r0 < N) {
        const float v = __fmul_rn(facc[mt][1], sc0);
        float* dst = out_segs.ptr(tok1, out_r0);
        *dst = accumulate ? __fadd_rn(*dst, v) : v;
      }
      if (out_r1 < N) {
        const float v = __fmul_rn(facc[mt][3], sc1);
        float* dst = out_segs.ptr(tok1, out_r1);
        *dst = accumulate ? __fadd_rn(*dst, v) : v;
      }
    }
  }
#else
  (void)d_w; (void)rb; (void)N; (void)K; (void)d_xq; (void)d_xd; (void)M; (void)out_segs; (void)accumulate;
#endif
}

template <typename OutSegT>
inline bool compiled_q8_imma_sm80() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> s_ok[64]{};
  const int cached = s_ok[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, k_q8_0_imma_s8_sm80<16, 4, 1, OutSegT>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_release);
    return false;
  }
  const bool ok = (fa.binaryVersion >= 80);
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

template <typename OutSegT>
inline bool try_launch_q8_0_imma_s8_sm80(cudaStream_t stream,
                                         const uint8_t* d_w, size_t rb, int N, int K,
                                         const float* d_x, int ldx, int M,
                                         const OutSegT& out_segs, bool accumulate) {
  if (N <= 0 || K <= 0 || M < 9 || M > 128 || (K & 31) != 0) return false;
  if (!compiled_q8_imma_sm80<OutSegT>()) return false;
  const Q8_1ActScratch* sc = get_q8_1_act_scratch(stream);
  if (sc == nullptr || M > sc->max_rows || K > sc->max_k) return false;

  const int nb32 = K >> 5;
  const int q_grid = std::min(4096, (M * nb32 + 7) / 8);
  k_quant_f32_to_q8_1_blk32<><<<q_grid, 256, 0, stream>>>(d_x, ldx, M, K, sc->d_q, sc->d_d);

  const bool small_n = (N <= 8192);
  if (M <= 16) {
    if (small_n) {
      const dim3 grid(static_cast<unsigned>((N + 31) / 32), 1u);
      k_q8_0_imma_s8_sm80<16, 2, 1, OutSegT><<<grid, 64, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, M, out_segs, accumulate);
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) / 64), 1u);
      k_q8_0_imma_s8_sm80<16, 4, 1, OutSegT><<<grid, 128, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, M, out_segs, accumulate);
    }
  } else if (M <= 32) {
    if (small_n) {
      const dim3 grid(static_cast<unsigned>((N + 31) / 32), 1u);
      k_q8_0_imma_s8_sm80<32, 2, 2, OutSegT><<<grid, 128, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, M, out_segs, accumulate);
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) / 64), 1u);
      k_q8_0_imma_s8_sm80<32, 4, 1, OutSegT><<<grid, 128, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, M, out_segs, accumulate);
    }
  } else if (M <= 64) {
    if (small_n) {
      const dim3 grid(static_cast<unsigned>((N + 31) / 32), 1u);
      k_q8_0_imma_s8_sm80<64, 2, 2, OutSegT><<<grid, 128, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, M, out_segs, accumulate);
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) / 64), 1u);
      k_q8_0_imma_s8_sm80<64, 4, 2, OutSegT><<<grid, 256, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, M, out_segs, accumulate);
    }
  } else {
    if (small_n) {
      const dim3 grid(static_cast<unsigned>((N + 31) / 32), 1u);
      k_q8_0_imma_s8_sm80<128, 2, 4, OutSegT><<<grid, 256, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, M, out_segs, accumulate);
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) / 64), 1u);
      k_q8_0_imma_s8_sm80<128, 4, 2, OutSegT><<<grid, 256, 0, stream>>>(
          d_w, rb, N, K, sc->d_q, sc->d_d, M, out_segs, accumulate);
    }
  }
  return true;
}

// ---- Kernel B (`sm_70` Volta V100): Direct-Register Native `HMMA.884` (`m8n8k4`) Q8_0 Tensor Core GEMM ----
// Eliminates weight FP16 SMEM staging and warp-shuffle HBM serialization completely:
//   - 32-thread/row coalesced 136B raw Q8_0 loads into compact bank-skewed `s_raw[BN][36]` (`4.5-9 KiB`)
//   - On-the-fly `0x6400` FP16 integer conversion + block scale `d_h2` directly in registers (`0 B` FP16 weight SMEM!)
//   - Direct Volta quadpair `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` (`HMMA.884`, 112 TFLOPS)
//   - 2D warp tiling (`NT_W x NP`), zero epilogue SMEM (`__shfl_xor_sync` quadpair reduction), and optional
//     deterministic `Split-K` (`sk <= 8`) for full 80-SM saturation on `N = 1024..24576` (`0 B` spill on all variants).
__device__ __forceinline__ void q8_tc2_mma_m8n8k4(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, const float (&c)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%12,%13,%14,%15,%16,%17,%18,%19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
#else
  (void)d; (void)a0; (void)a1; (void)b0; (void)b1; (void)c;
#endif
}

__device__ __forceinline__ void q8_i8x4_scaled_to_h2x2(
    uint32_t qw, __half2 d_h2, uint32_t& a0, uint32_t& a1) {
  const uint32_t u = qw ^ 0x80808080u;
  const uint32_t h01_bits = __byte_perm(u, 0x00000064u, 0x4140u);
  const uint32_t h23_bits = __byte_perm(u, 0x00000064u, 0x4342u);
  const __half2 bias = __float2half2_rn(-1152.0f);
  const __half2 h01 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&h01_bits), bias), d_h2);
  const __half2 h23 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&h23_bits), bias), d_h2);
  a0 = *reinterpret_cast<const uint32_t*>(&h01);
  a1 = *reinterpret_cast<const uint32_t*>(&h23);
}

template <int W_N_GRP, int W_M_GRP, int NT_W, int NP, int MAX_BLK, typename OutSegT>
__global__ void __launch_bounds__(256, MAX_BLK)
k_q8_0_m8n8k4_sm70(const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
                   const __half* __restrict__ d_x16, int M, int split_k,
                   float* __restrict__ split_ws, OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  static constexpr int BN = 8 * NT_W * W_N_GRP;
  static constexpr int BM = 8 * NP * W_M_GRP;
  static constexpr int kRowsPerWarpLoad = BN / 8;
  static_assert(W_N_GRP * W_M_GRP == 8, "k_q8_0_m8n8k4_sm70 uses 8 warps (256 threads)");
  __shared__ alignas(16) uint32_t s_raw[BN][36];
  __shared__ alignas(16) __half s_x[BM][136];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp / W_M_GRP;
  const int wm = warp % W_M_GRP;
  const int h = lane >> 4;
  const int qp = (lane >> 2) & 3;
  const int t4 = lane & 3;
  const int btok = 4 * h + t4;
  const int row_cta = static_cast<int>(blockIdx.x) * BN;
  const int m_cta = static_cast<int>(blockIdx.y) * BM;
  const int row_w = wn * (8 * NT_W);
  const int m_w = wm * (8 * NP);
  const int sk = static_cast<int>(blockIdx.z);
  const int tot_steps = K >> 7;  // K % 128 == 0 checked by launcher
  const int st0 = (tot_steps * sk) / split_k;
  const int st1 = (tot_steps * (sk + 1)) / split_k;
  if (row_cta >= N || m_cta >= M || st0 >= st1) return;

  float acc[NT_W][NP][8];
#pragma unroll
  for (int nt = 0; nt < NT_W; ++nt) {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[nt][p][i] = 0.0f;
    }
  }

  for (int st = st0; st < st1; ++st) {
    const int b0 = st << 2;
    const size_t boff = static_cast<size_t>(b0) * 34u;
    // Branchless clamped 32-thread/row coalesced HBM2 load (`136 B` = 34 u32s/row).
#pragma unroll
    for (int ri = 0; ri < kRowsPerWarpLoad; ++ri) {
      const int r_loc = warp * kRowsPerWarpLoad + ri;
      const int g_row = min(row_cta + r_loc, N - 1);
      const uint32_t* p4 = reinterpret_cast<const uint32_t*>(d_w + static_cast<size_t>(g_row) * rb + boff);
      s_raw[r_loc][lane] = __ldg(p4 + lane);
      if (lane < 2) s_raw[r_loc][32 + lane] = __ldg(p4 + 32 + lane);
    }
    // Coalesced 128-bit L2 load of pre-cast FP16 activations (`BM x 128` halfs).
    static constexpr int kXU4 = BM * 16;
#pragma unroll
    for (int idx = tid; idx < kXU4; idx += 256) {
      const int tr = idx >> 4;
      const int c8 = idx & 15;
      const int g_tok = m_cta + tr;
      const uint4 xv =
          (g_tok < M)
              ? __ldg(reinterpret_cast<const uint4*>(
                          d_x16 + static_cast<size_t>(g_tok) * static_cast<size_t>(K) + static_cast<size_t>(b0 << 5)) +
                      c8)
              : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&s_x[tr][c8 << 3]) = xv;
    }
    __syncthreads();

#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int d_boff = b * 34;
      const int q_boff = b * 34 + 2 + (qp << 3);
      const int q_w = q_boff >> 2;
      const int c_off = (b << 5) + (qp << 3);
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) {
        const int r_lane = row_w + nt * 8 + 4 * h + t4;
        const uint32_t dw = s_raw[r_lane][d_boff >> 2];
        uint16_t d_bits = static_cast<uint16_t>((b & 1) ? (dw >> 16) : (dw & 0xffffu));
        if ((d_bits & 0x7c00u) == 0x7c00u) d_bits = 0u;  // guard NaN/Inf FP16 block scale
        __half dh;
        std::memcpy(&dh, &d_bits, 2);
        const __half2 d_h2 = __half2half2(dh);
        uint32_t qw0, qw1;
        if ((b & 1) == 0) {
          const uint32_t w0 = s_raw[r_lane][q_w];
          const uint32_t w1 = s_raw[r_lane][q_w + 1];
          const uint32_t w2 = s_raw[r_lane][q_w + 2];
          qw0 = __funnelshift_r(w0, w1, 16u);
          qw1 = __funnelshift_r(w1, w2, 16u);
        } else {
          qw0 = s_raw[r_lane][q_w];
          qw1 = s_raw[r_lane][q_w + 1];
        }
        uint32_t a0, a1, a2, a3;
        q8_i8x4_scaled_to_h2x2(qw0, d_h2, a0, a1);
        q8_i8x4_scaled_to_h2x2(qw1, d_h2, a2, a3);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          const uint4 bv = *reinterpret_cast<const uint4*>(&s_x[m_w + 8 * p + btok][c_off]);
          q8_tc2_mma_m8n8k4(acc[nt][p], a0, a1, bv.x, bv.y, acc[nt][p]);
          q8_tc2_mma_m8n8k4(acc[nt][p], a2, a3, bv.z, bv.w, acc[nt][p]);
        }
      }
    }
    __syncthreads();
  }

  // Zero-SMEM quadpair reduction across `qp = 0..3` in registers.
#pragma unroll
  for (int nt = 0; nt < NT_W; ++nt) {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[nt][p][i] += __shfl_xor_sync(0xffffffffu, acc[nt][p][i], 4);
        acc[nt][p][i] += __shfl_xor_sync(0xffffffffu, acc[nt][p][i], 8);
      }
    }
  }

  if (qp == 0) {
    if (split_k == 1) {
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) {
        const int r0 = row_cta + row_w + nt * 8 + 4 * h + (lane & 1);
        const int r1 = r0 + 2;
        const float sc0 = (r0 < N) ? out_segs.scale_at(r0) : 0.0f;
        const float sc1 = (r1 < N) ? out_segs.scale_at(r1) : 0.0f;
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = (i & 2) ? r1 : r0;
            const int t = m_cta + m_w + 8 * p + (i & 4) + (lane & 2) + (i & 1);
            if (r < N && t < M) {
              const float val = __fmul_rn(acc[nt][p][i], (i & 2) ? sc1 : sc0);
              float* dst = out_segs.ptr(t, r);
              *dst = accumulate ? __fadd_rn(*dst, val) : val;
            }
          }
        }
      }
    } else {
      const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = row_cta + row_w + nt * 8 + 4 * h + (i & 2) + (lane & 1);
            const int t = m_cta + m_w + 8 * p + (i & 4) + (lane & 2) + (i & 1);
            if (r < N && t < M) {
              split_ws[sk_base + static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(r)] =
                  acc[nt][p][i];
            }
          }
        }
      }
    }
  }
#else
  (void)d_w; (void)rb; (void)N; (void)K; (void)d_x16; (void)M; (void)split_k; (void)split_ws; (void)out_segs; (void)accumulate;
#endif
}

template <typename OutSegT>
__global__ void __launch_bounds__(256, 4)
k_q8_m8n8k4_splitk_reduce(const float* __restrict__ split_ws, int split_k, int M, int N,
                          OutSegT out_segs, bool accumulate) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
  const size_t mn = total;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x; idx < total; idx += stride) {
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      sum = __fadd_rn(sum, __ldg(split_ws + static_cast<size_t>(s) * mn + idx));
    }
    const int t = static_cast<int>(idx / static_cast<size_t>(N));
    const int r = static_cast<int>(idx - static_cast<size_t>(t) * static_cast<size_t>(N));
    const float val = __fmul_rn(sum, out_segs.scale_at(r));
    float* dst = out_segs.ptr(t, r);
    *dst = accumulate ? __fadd_rn(*dst, val) : val;
  }
}

template <typename OutSegT>
inline bool compiled_q8_m8n8k4_sm70() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> s_ok[64]{};
  const int cached = s_ok[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, k_q8_0_m8n8k4_sm70<8, 1, 1, 2, 4, OutSegT>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_release);
    return false;
  }
  const bool ok = (fa.binaryVersion == 70);
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

template <typename OutSegT>
inline bool try_launch_q8_0_m8n8k4_sm70(cudaStream_t stream,
                                        const uint8_t* d_w, size_t rb, int N, int K,
                                        const float* d_x, int ldx, const __half* d_x_f16, int M,
                                        const OutSegT& out_segs, bool accumulate,
                                        void* d_w_unpack_scratch, size_t unpack_scratch_bytes) {
  if (N <= 0 || K <= 0 || M < 5 || M > 128 || (K & 127) != 0) return false;
  if ((rb & 3u) != 0u || ((reinterpret_cast<uintptr_t>(d_w) & 3u) != 0u)) return false;
  if (!compiled_q8_m8n8k4_sm70<OutSegT>()) return false;

  auto overlaps = [](const void* a, size_t ab, const void* b, size_t bb) -> bool {
    if (!a || !b || ab == 0 || bb == 0) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return (a0 < b0 + bb) && (b0 < a0 + ab);
  };

  bool scratch_safe = (d_w_unpack_scratch != nullptr && unpack_scratch_bytes > 0);
  if (scratch_safe) {
    const size_t x_in_bytes = static_cast<size_t>(M) * static_cast<size_t>(ldx) * sizeof(float);
    if (overlaps(d_w_unpack_scratch, unpack_scratch_bytes, d_x, x_in_bytes)) scratch_safe = false;
    if (d_x_f16 != nullptr) {
      const size_t x16_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half);
      if (overlaps(d_w_unpack_scratch, unpack_scratch_bytes, d_x_f16, x16_bytes)) scratch_safe = false;
    }
    for (int s = 0; s < out_segs.nseg && scratch_safe; ++s) {
      if (!out_segs.y[s]) continue;
      const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(out_segs.ldy[s]) * sizeof(float);
      if (overlaps(d_w_unpack_scratch, unpack_scratch_bytes, out_segs.y[s], y_bytes)) scratch_safe = false;
    }
  }

  // Acquire 16B-aligned FP16 activation buffer (zero-copy if caller already provided d_x_f16).
  const __half* eff_x16 = nullptr;
  float* split_ws_base = scratch_safe ? static_cast<float*>(d_w_unpack_scratch) : nullptr;
  size_t split_ws_bytes = scratch_safe ? unpack_scratch_bytes : 0u;
  if (d_x_f16 != nullptr && ((reinterpret_cast<uintptr_t>(d_x_f16) & 15u) == 0u)) {
    eff_x16 = d_x_f16;
  } else {
    const size_t need_x16 = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half);
    const size_t need_x16_aligned = (need_x16 + 255u) & ~size_t(255u);
    __half* dst_x16 = nullptr;
    const Q8_1ActScratch* sc = get_q8_1_act_scratch(stream);
    if (sc != nullptr &&
        need_x16 <= static_cast<size_t>(sc->max_rows) * static_cast<size_t>(sc->max_k)) {
      dst_x16 = reinterpret_cast<__half*>(sc->d_q);
    } else if (scratch_safe && unpack_scratch_bytes >= need_x16_aligned) {
      dst_x16 = static_cast<__half*>(d_w_unpack_scratch);
      split_ws_base = reinterpret_cast<float*>(static_cast<uint8_t*>(d_w_unpack_scratch) + need_x16_aligned);
      split_ws_bytes = unpack_scratch_bytes - need_x16_aligned;
    }
    if (dst_x16 == nullptr) return false;
    const size_t tot_x = static_cast<size_t>(M) * static_cast<size_t>(K);
    const unsigned cast_grid = static_cast<unsigned>(std::min<size_t>(2048u, (tot_x + 255u) / 256u));
    k_ggml_cast_f32_to_f16<><<<cast_grid, 256, 0, stream>>>(d_x, ldx, M, K, dst_x16);
    eff_x16 = dst_x16;
  }

  // Pick tile shape (`BN = 64` for all M<=128, 0 B spill) & deterministic Split-K for full 80-SM saturation.
  constexpr int BN = 64;
  const int gy = (M <= 64) ? 1 : ((M + 63) / 64);
  const int gx = (N + BN - 1) / BN;
  const int tot_steps = K >> 7;
  int split_k = 1;
  if (split_ws_base != nullptr && split_ws_bytes > 0 && tot_steps >= 8) {
    const int n_ctas_xy = gx * gy;
    int target_sk = 1;
    if (n_ctas_xy <= 32 && tot_steps >= 16) target_sk = 8;
    else if (n_ctas_xy <= 400) target_sk = 4;
    const size_t one_part_bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
    for (int cand = target_sk; cand > 1; cand >>= 1) {
      if (cand * 2 <= tot_steps && one_part_bytes > 0 &&
          static_cast<size_t>(cand) * one_part_bytes <= split_ws_bytes) {
        split_k = cand;
        break;
      }
    }
  }

  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(split_k));
  if (M <= 8) {
    k_q8_0_m8n8k4_sm70<8, 1, 1, 1, 4, OutSegT><<<grid, 256, 0, stream>>>(
        d_w, rb, N, K, eff_x16, M, split_k, split_ws_base, out_segs, accumulate);
  } else if (M <= 16) {
    k_q8_0_m8n8k4_sm70<8, 1, 1, 2, 4, OutSegT><<<grid, 256, 0, stream>>>(
        d_w, rb, N, K, eff_x16, M, split_k, split_ws_base, out_segs, accumulate);
  } else if (M <= 32) {
    k_q8_0_m8n8k4_sm70<4, 2, 2, 2, 3, OutSegT><<<grid, 256, 0, stream>>>(
        d_w, rb, N, K, eff_x16, M, split_k, split_ws_base, out_segs, accumulate);
  } else {
    k_q8_0_m8n8k4_sm70<4, 2, 2, 4, 2, OutSegT><<<grid, 256, 0, stream>>>(
        d_w, rb, N, K, eff_x16, M, split_k, split_ws_base, out_segs, accumulate);
  }

  if (split_k > 1) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const unsigned rgrid = static_cast<unsigned>(std::min<size_t>(4096u, (total + 255u) / 256u));
    k_q8_m8n8k4_splitk_reduce<OutSegT><<<rgrid, 256, 0, stream>>>(
        split_ws_base, split_k, M, N, out_segs, accumulate);
  }
  return true;
}

template <typename OutSegT>
inline void launch_q8_0_fast_gemv_sm86(cudaStream_t stream,
                                       const uint8_t* d_w, size_t rb, int N, int K,
                                       const float* d_x, int ldx, int M,
                                       const OutSegT& out_segs, bool accumulate) {
  if (N <= 0 || K <= 0 || M <= 0) return;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int n = (M - m0 < 8) ? (M - m0) : 8;
    const float* xm = d_x + static_cast<size_t>(m0) * ldx;
    if (n == 1) {
      const int blocks = (N + 31) / 32;
      k_q8_0_fast_gemv_direct<1, 4, 3, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n == 2) {
      const int blocks = (N + 31) / 32;
      k_q8_0_fast_gemv_direct<2, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n <= 4) {
      const int blocks = (N + 31) / 32;
      k_q8_0_fast_gemv_staged<4, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else if (n <= 6) {
      const int blocks = (N + 23) / 24;
      k_q8_0_fast_gemv_staged<6, 3, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    } else {
      const int blocks = (N + 23) / 24;
      k_q8_0_fast_gemv_staged<8, 3, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate);
    }
  }
}

// ---- Fast Vectorized IQ4_XS & IQ4_NL GEMVs (SMEM-cached 16-float LUT, zero global LUT reads, zero-spill, sm_70+) ----
template <bool IS_XS, int T, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_iq4_fast_gemv_direct(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate, const GgmlIqLutBlob* __restrict__ luts) {
  __shared__ float s_lut[16];
  if (threadIdx.x < 16) {
    s_lut[threadIdx.x] = static_cast<float>(__ldg(&luts->kvalues_iq4nl[threadIdx.x]));
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  const int hi_nib = lane & 1;
  const int sb_off = IS_XS ? (136 * (lane >> 4)) : (18 * (lane >> 1));
  const int ib = (lane & 15) >> 1;

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);
    const uint8_t* wrow[RW];
    bool valid[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      valid[i] = (o0 + i) < N;
      const int r = min(o0 + i, N - 1);
      wrow[i] = d_w + static_cast<size_t>(r) * rb;
    }

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    for (int st = 0; st < nsteps; ++st) {
      const int k_col = st * 512 + 16 * lane;
      if (st < nfull || k_col < K) {
        float D[RW];
        uint4 q[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = wrow[i] + sb_off;
          if constexpr (IS_XS) {
            const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(wp));
            const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(wp + 4));
            const float d = f16f(w0 & 0xffffu);
            const uint32_t sh = w0 >> 16;
            const uint32_t sl = (w1 >> (8 * (ib >> 1))) & 0xffu;
            const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
            D[i] = fm(d, static_cast<float>(ls - 32));
            q[i] = load_u4_align4(wp + 8 + 16 * ib);
            wrow[i] += 272;
          } else {
            D[i] = f16f(__ldg(reinterpret_cast<const uint16_t*>(wp)));
            q[i] = load_u4_align2(wp + 2);
            wrow[i] += 288;
          }
          if (hi_nib) {
            q[i].x >>= 4;
            q[i].y >>= 4;
            q[i].z >>= 4;
            q[i].w >>= 4;
          }
        }

        float s[RW][T];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) s[i][t] = 0.f;
        }

#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float f[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t word = q4k_fast_word(q[i], g);
#pragma unroll
            for (int k = 0; k < 4; ++k) f[i][k] = s_lut[(word >> (8 * k)) & 0xfu];
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const int tr = (t < n) ? t : 0;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                d_x + static_cast<size_t>(tr) * ldx + static_cast<size_t>(k_col) + 4 * g));
#pragma unroll
            for (int i = 0; i < RW; ++i) {
#pragma unroll
              for (int k = 0; k < 4; ++k) s[i][t] = fmaf(f[i][k], q4k_fast_comp(xv, k), s[i][t]);
            }
          }
        }

#pragma unroll
        for (int i = 0; i < RW; ++i) {
#pragma unroll
          for (int t = 0; t < T; ++t) acc[i][t] = fmaf(D[i], s[i][t], acc[i][t]);
        }
      }
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const float sc = valid[i] ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float v = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && valid[i] && t < n) {
          const float scaled = v * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <bool IS_XS, int T, int RW, int MB, typename OutSegT>
__global__ void __launch_bounds__(256, MB) k_iq4_fast_gemv_staged(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const float* __restrict__ d_x, int ldx, int n, int m_offset,
    OutSegT out_segs, bool accumulate, const GgmlIqLutBlob* __restrict__ luts) {
  constexpr int SL = T * 128;
  __shared__ __align__(16) float4 staged[2 * SL];
  __shared__ float s_lut[16];
  if (threadIdx.x < 16) {
    s_lut[threadIdx.x] = static_cast<float>(__ldg(&luts->kvalues_iq4nl[threadIdx.x]));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t nblk = (static_cast<int64_t>(N) + 8 * RW - 1) / (8 * RW);
  const int nfull = K >> 9;
  const int nsteps = (K + 511) >> 9;
  if (nsteps <= 0) return;
  const int hi_nib = lane & 1;
  const int sb_off = IS_XS ? (136 * (lane >> 4)) : (18 * (lane >> 1));
  const int ib = (lane & 15) >> 1;

  auto fetch = [&](int st, float4 (&v)[4]) {
    if (warp >= T) return;
    const int k_col = st * 512 + 16 * lane;
    if (st < nfull || k_col < K) {
      const float* xp = d_x + static_cast<size_t>(warp < n ? warp : 0) * ldx + static_cast<size_t>(k_col);
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = __ldg(reinterpret_cast<const float4*>(xp + 4 * g));
    } else {
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };

  auto store = [&](int slot, const float4 (&v)[4]) {
    if (warp >= T) return;
    float4* sp = staged + slot * SL;
#pragma unroll
    for (int g = 0; g < 4; ++g) sp[warp * 128 + 32 * g + lane] = v[g];
  };

  for (int64_t bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = static_cast<int>((bg * 8 + warp) * RW);

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    }

    float4 v[4];
    fetch(0, v);
    store(0, v);
    __syncthreads();

    for (int st = 0; st < nsteps; ++st) {
      const bool more = (st + 1) < nsteps;
      if (more) {
        fetch(st + 1, v);
        store((st + 1) & 1, v);
      }

      const int k_col = st * 512 + 16 * lane;
      if (st < nfull || k_col < K) {
        float D[RW];
        uint4 q[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          const uint8_t* wp = d_w + static_cast<size_t>(min(o0 + i, N - 1)) * rb +
                              static_cast<size_t>(st) * (IS_XS ? 272u : 288u) + sb_off;
          if constexpr (IS_XS) {
            const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(wp));
            const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(wp + 4));
            const float d = f16f(w0 & 0xffffu);
            const uint32_t sh = w0 >> 16;
            const uint32_t sl = (w1 >> (8 * (ib >> 1))) & 0xffu;
            const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
            D[i] = fm(d, static_cast<float>(ls - 32));
            q[i] = load_u4_align4(wp + 8 + 16 * ib);
          } else {
            D[i] = f16f(__ldg(reinterpret_cast<const uint16_t*>(wp)));
            q[i] = load_u4_align2(wp + 2);
          }
          if (hi_nib) {
            q[i].x >>= 4;
            q[i].y >>= 4;
            q[i].z >>= 4;
            q[i].w >>= 4;
          }
        }

        const float4* sp = staged + (st & 1) * SL;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float w[RW][4];
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t word = q4k_fast_word(q[i], g);
#pragma unroll
            for (int k = 0; k < 4; ++k) w[i][k] = fm(D[i], s_lut[(word >> (8 * k)) & 0xfu]);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const float4 xv = sp[t * 128 + 32 * g + lane];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
              acc[i][t] = fmaf(w[i][0], xv.x, fmaf(w[i][1], xv.y, fmaf(w[i][2], xv.z, fmaf(w[i][3], xv.w, acc[i][t]))));
            }
          }
        }
      }

      __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
      const bool v_ok = (o0 + i) < N;
      const float sc = v_ok ? out_segs.scale_at(o0 + i) : 1.0f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float vout = acc[i][t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vout += __shfl_xor_sync(0xffffffffu, vout, o);
        if (lane == 0 && v_ok && t < n) {
          const float scaled = vout * sc;
          float* dst = out_segs.ptr(m_offset + t, o0 + i);
          *dst = accumulate ? (*dst + scaled) : scaled;
        }
      }
    }
  }
}

template <bool IS_XS, typename OutSegT>
inline void launch_iq4_fast_gemv_sm86(cudaStream_t stream,
                                      const uint8_t* d_w, size_t rb, int N, int K,
                                      const float* d_x, int ldx, int M,
                                      const OutSegT& out_segs, bool accumulate,
                                      const GgmlIqLutBlob* luts) {
  if (N <= 0 || K <= 0 || M <= 0) return;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int n = (M - m0 < 8) ? (M - m0) : 8;
    const float* xm = d_x + static_cast<size_t>(m0) * ldx;
    if (n == 1) {
      const int blocks = (N + 31) / 32;
      k_iq4_fast_gemv_direct<IS_XS, 1, 4, 3, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate, luts);
    } else if (n == 2) {
      const int blocks = (N + 31) / 32;
      k_iq4_fast_gemv_direct<IS_XS, 2, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate, luts);
    } else if (n <= 4) {
      const int blocks = (N + 31) / 32;
      k_iq4_fast_gemv_staged<IS_XS, 4, 4, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate, luts);
    } else if (n <= 6) {
      const int blocks = (N + 23) / 24;
      k_iq4_fast_gemv_staged<IS_XS, 6, 3, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate, luts);
    } else {
      const int blocks = (N + 15) / 16;
      k_iq4_fast_gemv_staged<IS_XS, 8, 2, 2, OutSegT><<<blocks, 256, 0, stream>>>(d_w, rb, N, K, xm, ldx, n, m0, out_segs, accumulate, luts);
    }
  }
}

template <int T, typename OutSegT>
inline bool try_launch_fast_ggml_gemv_sm86(cudaStream_t stream,
                                           const uint8_t* d_w, size_t rb, int N, int K,
                                           const float* d_x, int ldx, int M,
                                           const OutSegT& out_segs, bool accumulate,
                                           const GgmlIqLutBlob* luts,
                                           bool exact_fp32 = false) {
  (void)exact_fp32;
  const bool x_ok = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) && (M == 1 || (ldx & 3) == 0);
  if (!x_ok) return false;
  if constexpr (T == T_Q4_K) {
    if (((K & 255) == 0) && ((rb & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(d_w) & 15u) == 0u)) {
      launch_q4k_fast_gemv_sm86<OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate);
      return true;
    }
  } else if constexpr (T == T_Q5_K) {
    if (((K & 255) == 0) && ((rb & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(d_w) & 15u) == 0u)) {
      launch_q5k_fast_gemv_sm86<OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate);
      return true;
    }
  } else if constexpr (T == T_Q6_K) {
    if (((K & 255) == 0) && ((rb & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(d_w) & 3u) == 0u)) {
      launch_q6k_fast_gemv_sm86<OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate);
      return true;
    }
  } else if constexpr (T == T_Q8_0) {
    if (((K & 31) == 0) && ((rb & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(d_w) & 3u) == 0u)) {
      if (M >= 2 && !exact_fp32 && q8_dp4a_enabled()) {
        if (const Q8_1ActScratch* sc = get_q8_1_act_scratch(stream); sc != nullptr && K <= sc->max_k) {
          launch_q8_0_dp4a_gemv_sm86<OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, sc);
          return true;
        }
      }
      launch_q8_0_fast_gemv_sm86<OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate);
      return true;
    }
  } else if constexpr (T == T_IQ4_XS) {
    if (luts != nullptr && ((K & 255) == 0) && ((rb & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(d_w) & 3u) == 0u)) {
      launch_iq4_fast_gemv_sm86<true, OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, luts);
      return true;
    }
  } else if constexpr (T == T_IQ4_NL) {
    if (luts != nullptr && ((K & 31) == 0) && ((rb & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(d_w) & 3u) == 0u)) {
      launch_iq4_fast_gemv_sm86<false, OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, luts);
      return true;
    }
  }
  return false;
}

// ---- Kernel 2a: Warp-Coalesced Q8_0 -> FP16 Strip Unpack (16 lanes/block = 2 blocks/warp = 128B coalesced STG.32!) ----
template <int = 0>
__global__ void __launch_bounds__(256, 4) k_unpack_q8_0_strip_f16(
    const uint8_t* __restrict__ w_strip, size_t rb, int n_strip, int K,
    __half* __restrict__ dst_f16) {
  const int tid = static_cast<int>(threadIdx.x);
  const int hw_in_cta = tid >> 4;  // 0..15 (16 half-warps = 16 Q8_0 blocks per CTA)
  const int l16 = tid & 15;        // 0..15 (2 weights -> 1 __half2 per lane)
  const int ng = K >> 5;
  const int total_blocks = n_strip * ng;
  const int stride = static_cast<int>(gridDim.x) * 16;

  for (int job = static_cast<int>(blockIdx.x) * 16 + hw_in_cta; job < total_blocks; job += stride) {
    const int r = job / ng;
    const int b = job - r * ng;
    const uint8_t* blk = w_strip + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 34u;
    const float d = f16f(__ldg(reinterpret_cast<const uint16_t*>(blk)));
    const uint16_t q2 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + (l16 << 1)));
    const int8_t q0 = static_cast<int8_t>(q2 & 0xFFu);
    const int8_t q1 = static_cast<int8_t>(q2 >> 8);
    const __half2 h2 = __floats2half2_rn(fm(static_cast<float>(q0), d), fm(static_cast<float>(q1), d));
    *reinterpret_cast<__half2*>(dst_f16 + static_cast<size_t>(r) * static_cast<size_t>(K) +
                                static_cast<size_t>(b << 5) + (l16 << 1)) = h2;
  }
}

// ---- Kernel 2: Coalesced Strip Unpack -> FP16 for Ampere Tensor Core cuBLAS Prefill (M >= 16) ----
template <int T>
__global__ void __launch_bounds__(256) k_unpack_ggml_strip_f16(
    const uint8_t* __restrict__ w_strip, size_t rb, int n_strip, int K,
    __half* __restrict__ dst_f16, const GgmlIqLutBlob* __restrict__ luts) {
  static constexpr int kGPerBlk = Fmt<T>::BE >> 5;
  __shared__ float s_iq4nl[16];
  if constexpr (T == T_IQ4_NL || T == T_IQ4_XS) {
    if (threadIdx.x < 16) {
      s_iq4nl[threadIdx.x] = static_cast<float>(__ldg(&luts->kvalues_iq4nl[threadIdx.x]));
    }
    __syncthreads();
  }
  const int ng = K >> 5;
  const int total_groups = n_strip * ng;
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

  for (int job = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
       job < total_groups; job += stride) {
    const int r = job / ng;
    const int g = job - r * ng;
    const int blk = g / kGPerBlk;
    const int sub = g % kGPerBlk;
    float w[32];
    if constexpr (T == T_IQ4_NL) {
      deq32_iq4nl_smem(w_strip + static_cast<size_t>(r) * rb + static_cast<size_t>(blk) * Fmt<T>::BB, w, s_iq4nl);
    } else if constexpr (T == T_IQ4_XS) {
      deq32_iq4xs_smem(w_strip + static_cast<size_t>(r) * rb + static_cast<size_t>(blk) * Fmt<T>::BB, sub, w, s_iq4nl);
    } else {
      deq32<T>(w_strip + static_cast<size_t>(r) * rb + static_cast<size_t>(blk) * Fmt<T>::BB, sub, w, luts);
    }

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_f16 + static_cast<size_t>(r) * K + (g << 5));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 h0 = __floats2half2_rn(w[8 * i + 0], w[8 * i + 1]);
      const __half2 h1 = __floats2half2_rn(w[8 * i + 2], w[8 * i + 3]);
      const __half2 h2 = __floats2half2_rn(w[8 * i + 4], w[8 * i + 5]);
      const __half2 h3 = __floats2half2_rn(w[8 * i + 6], w[8 * i + 7]);
      uint4 v;
      v.x = *reinterpret_cast<const uint32_t*>(&h0);
      v.y = *reinterpret_cast<const uint32_t*>(&h1);
      v.z = *reinterpret_cast<const uint32_t*>(&h2);
      v.w = *reinterpret_cast<const uint32_t*>(&h3);
      dst_u4[i] = v;
    }
  }
}

template <int T>
inline void launch_unpack_ggml_strip_f16(cudaStream_t stream,
                                         const uint8_t* w_sub, size_t rb, int n_strip, int K,
                                         __half* d_w_f16, const GgmlIqLutBlob* luts) {
  const int ng = K >> 5;
  if constexpr (T == T_Q8_0) {
    if (((reinterpret_cast<uintptr_t>(w_sub) & 1u) == 0u) && ((rb & 1u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d_w_f16) & 3u) == 0u)) {
      const int up_grid = std::min(4096, (n_strip * ng + 15) / 16);
      k_unpack_q8_0_strip_f16<><<<up_grid, 256, 0, stream>>>(w_sub, rb, n_strip, K, d_w_f16);
      return;
    }
  }
  const int up_grid = std::min(2048, (n_strip * ng + 255) / 256);
  k_unpack_ggml_strip_f16<T><<<up_grid, 256, 0, stream>>>(w_sub, rb, n_strip, K, d_w_f16, luts);
}

template <typename OutSegT>
inline OutSegT merge_contiguous_out_segs_for_gemm(const OutSegT& out_segs) {
  OutSegT eff = out_segs;
  if (eff.nseg <= 1 || eff.y[0] == nullptr || eff.end_row[0] <= 0) return eff;
  if constexpr (requires { eff.row_scales; }) {
    if (eff.row_scales != nullptr) return eff;
  }
  const int base_ldy = eff.ldy[0];
  const float base_scale = eff.scale[0];
  const int total_rows = eff.end_row[eff.nseg - 1];
  if (total_rows <= 0 || base_ldy < total_rows) return eff;
  for (int s = 1; s < eff.nseg; ++s) {
    const int seg_start = eff.end_row[s - 1];
    if (eff.end_row[s] < seg_start || eff.y[s] != eff.y[0] + seg_start ||
        eff.ldy[s] != base_ldy || eff.scale[s] != base_scale) {
      return eff;
    }
  }
  eff.end_row[0] = total_rows;
  eff.nseg = 1;
  return eff;
}

template <int T, typename OutSegT>
inline void dispatch_ggml_typed_sm86(cudaStream_t stream,
                                     const uint8_t* d_w, size_t rb, int N, int K,
                                     const float* d_x, int ldx, const __half* d_x_f16,
                                     int M, const OutSegT& out_segs, bool accumulate,
                                     bool exact_fp32, bool allow_tc,
                                     void* d_w_unpack_scratch, size_t unpack_scratch_bytes,
                                     const GgmlIqLutBlob* luts) {
  // Fused zero-HBM-scratch-write Q8_0 Tensor Core GEMM for batched decode:
  //   - `sm_80+` (Ampere / Ada / Hopper / Blackwell): native INT8 IMMA `m16n8k32` (`M = 9..128`)
  //   - `sm_70` (Volta V100): direct-register `HMMA.884` `m8n8k4` + deterministic Split-K (`M = 5..128`,
  //     keeping single-pass `dp4a` for `M = 1..4` and beating `dp4a`/`unpack+cuBLAS` for `M = 5..128`).
  if constexpr (T == T_Q8_0) {
    if (!exact_fp32 && allow_tc && q8_tc_fused_enabled() && M >= 5 && M <= 128 &&
        ((K & 31) == 0) && ((rb & 1u) == 0u) && (rb >= static_cast<size_t>(K >> 5) * 34u) &&
        ((reinterpret_cast<uintptr_t>(d_w) & 1u) == 0u)) {
      const int cc = q8_current_device_cc();
      if (cc >= 80 && cc != 90 && M >= 9 && q8_dp4a_enabled() &&
          try_launch_q8_0_imma_s8_sm80<OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate)) {
        return;
      }
      if (cc == 70 &&
          try_launch_q8_0_m8n8k4_sm70<OutSegT>(stream, d_w, rb, N, K, d_x, ldx, d_x_f16, M,
                                               out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes)) {
        return;
      }
    }
  }
  // For top community GGUF quantizations (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL) in decode and
  // speculative-verify batches, fused vectorized GEMV avoids full-weight FP16 unpack traffic.
  // For Q8_0 with Tensor Core available, transition at M >= 17 (M = 2..16 runs single-pass __dp4a).
  const bool q8_tc_at_17 = (T == T_Q8_0) && !exact_fp32 && allow_tc &&
                           d_w_unpack_scratch != nullptr && unpack_scratch_bytes > 0 &&
                           dynamic_cublas().available();
  const int fast_gemv_max_m = q8_tc_at_17 ? 16 : 32;
  if (M <= fast_gemv_max_m) {
    if (try_launch_fast_ggml_gemv_sm86<T, OutSegT>(
            stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, luts, exact_fp32)) {
      return;
    }
  }
  if (!exact_fp32 && allow_tc && M >= 16 && d_w_unpack_scratch != nullptr && unpack_scratch_bytes > 0 &&
      dynamic_cublas().available()) {
    auto overlaps = [](const void* a, size_t ab, const void* b, size_t bb) -> bool {
      if (!a || !b || ab == 0 || bb == 0) return false;
      const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
      const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
      return (a0 < b0 + bb) && (b0 < a0 + ab);
    };
    bool scratch_safe = true;
    const size_t x_in_bytes = static_cast<size_t>(M) * static_cast<size_t>(ldx) * sizeof(float);
    if (overlaps(d_w_unpack_scratch, unpack_scratch_bytes, d_x, x_in_bytes)) scratch_safe = false;
    if (d_x_f16 != nullptr) {
      const size_t x16_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half);
      if (overlaps(d_w_unpack_scratch, unpack_scratch_bytes, d_x_f16, x16_bytes)) scratch_safe = false;
    }
    for (int s = 0; s < out_segs.nseg && scratch_safe; ++s) {
      if (!out_segs.y[s]) continue;
      const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(out_segs.ldy[s]) * sizeof(float);
      if (overlaps(d_w_unpack_scratch, unpack_scratch_bytes, out_segs.y[s], y_bytes)) scratch_safe = false;
    }

    if (scratch_safe) {
      const OutSegT eff_segs = merge_contiguous_out_segs_for_gemm(out_segs);
      const size_t row_f16_bytes = static_cast<size_t>(K) * sizeof(__half);
      const size_t min_w_bytes = 64u * row_f16_bytes;
      const float beta = accumulate ? 1.0f : 0.0f;

      if (d_x_f16 != nullptr && unpack_scratch_bytes >= min_w_bytes) {
        const int max_rows = static_cast<int>(unpack_scratch_bytes / row_f16_bytes) & ~7;
        if (max_rows >= 64) {
          __half* d_w_f16 = static_cast<__half*>(d_w_unpack_scratch);
          for (int s = 0; s < eff_segs.nseg; ++s) {
            const int seg_start = (s == 0) ? 0 : eff_segs.end_row[s - 1];
            const int seg_rows = eff_segs.end_row[s] - seg_start;
            float* seg_y = eff_segs.y[s];
            const int seg_ldy = eff_segs.ldy[s];
            if (!seg_y || seg_rows <= 0) continue;
            const int n_aligned = seg_rows & ~7;
            for (int r0 = 0; r0 < n_aligned; r0 += max_rows) {
              const int n_strip = std::min(max_rows, n_aligned - r0);
              const uint8_t* w_sub = d_w + static_cast<size_t>(seg_start + r0) * rb;
              launch_unpack_ggml_strip_f16<T>(stream, w_sub, rb, n_strip, K, d_w_f16, luts);
              if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, eff_segs.scale[s],
                                                    d_w_f16, K, d_x_f16, K, beta, seg_y + r0, seg_ldy)) {
                const int g_fb = (n_strip + 7) / 8;
                k_ggml_gemv_sm86<T, OutSegT><<<g_fb, 256, 0, stream>>>(
                    w_sub, rb, n_strip, K, d_x, ldx, M,
                    OutSegT::single(seg_y + r0, n_strip, seg_ldy, eff_segs.scale[s]), accumulate, luts);
              }
            }
            const int tail = seg_rows - n_aligned;
            if (tail > 0) {
              const int g_t = (tail + 7) / 8;
              k_ggml_gemv_sm86<T, OutSegT><<<g_t, 256, 0, stream>>>(
                  d_w + static_cast<size_t>(seg_start + n_aligned) * rb, rb, tail, K, d_x, ldx, M,
                  OutSegT::single(seg_y + n_aligned, tail, seg_ldy, eff_segs.scale[s]), accumulate, luts);
            }
          }
          return;
        }
      } else if (d_x_f16 == nullptr) {
        const size_t min_x_bytes = ((16u * row_f16_bytes + 255u) & ~size_t(255u));
        if (unpack_scratch_bytes >= min_w_bytes + min_x_bytes) {
          const size_t full_x_bytes = ((static_cast<size_t>(M) * row_f16_bytes + 255u) & ~size_t(255u));
          int m_chunk = M;
          size_t x_bytes = full_x_bytes;
          if (full_x_bytes + min_w_bytes > unpack_scratch_bytes) {
            const size_t w_reserve =
                std::max(min_w_bytes, std::min(unpack_scratch_bytes / 2u, 1024u * row_f16_bytes));
            const size_t x_budget =
                (unpack_scratch_bytes > w_reserve) ? (unpack_scratch_bytes - w_reserve) : 0u;
            m_chunk = static_cast<int>(x_budget / row_f16_bytes);
            if (m_chunk >= 16) {
              x_bytes = ((static_cast<size_t>(m_chunk) * row_f16_bytes + 255u) & ~size_t(255u));
            }
          }
          if (m_chunk >= 16 && x_bytes + min_w_bytes <= unpack_scratch_bytes) {
            const int max_strip_rows =
                static_cast<int>((unpack_scratch_bytes - x_bytes) / row_f16_bytes) & ~7;
            if (max_strip_rows >= 64) {
              __half* d_x16 = static_cast<__half*>(d_w_unpack_scratch);
              __half* d_w_f16 =
                  reinterpret_cast<__half*>(static_cast<uint8_t*>(d_w_unpack_scratch) + x_bytes);
              for (int m0 = 0; m0 < M; m0 += m_chunk) {
                const int mn = std::min(m_chunk, M - m0);
                const float* x_sub = d_x + static_cast<size_t>(m0) * ldx;
                const size_t tot_x = static_cast<size_t>(mn) * static_cast<size_t>(K);
                const unsigned cast_grid =
                    static_cast<unsigned>(std::min<size_t>(2048u, (tot_x + 255u) / 256u));
                k_ggml_cast_f32_to_f16<><<<cast_grid, 256, 0, stream>>>(x_sub, ldx, mn, K, d_x16);

                for (int s = 0; s < eff_segs.nseg; ++s) {
                  const int seg_start = (s == 0) ? 0 : eff_segs.end_row[s - 1];
                  const int seg_rows = eff_segs.end_row[s] - seg_start;
                  float* seg_y = eff_segs.y[s];
                  const int seg_ldy = eff_segs.ldy[s];
                  if (!seg_y || seg_rows <= 0) continue;
                  float* seg_y_m = seg_y + static_cast<size_t>(m0) * seg_ldy;

                  const int n_aligned = seg_rows & ~7;
                  for (int r0 = 0; r0 < n_aligned; r0 += max_strip_rows) {
                    const int n_strip = std::min(max_strip_rows, n_aligned - r0);
                    const uint8_t* w_sub = d_w + static_cast<size_t>(seg_start + r0) * rb;
                    launch_unpack_ggml_strip_f16<T>(stream, w_sub, rb, n_strip, K, d_w_f16, luts);
                    if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, mn, K, eff_segs.scale[s],
                                                          d_w_f16, K, d_x16, K, beta,
                                                          seg_y_m + r0, seg_ldy)) {
                      const int g_fb = (n_strip + 7) / 8;
                      k_ggml_gemv_sm86<T, OutSegT><<<g_fb, 256, 0, stream>>>(
                          w_sub, rb, n_strip, K, x_sub, ldx, mn,
                          OutSegT::single(seg_y_m + r0, n_strip, seg_ldy, eff_segs.scale[s]), accumulate, luts);
                    }
                  }
                  const int tail = seg_rows - n_aligned;
                  if (tail > 0) {
                    const int g_t = (tail + 7) / 8;
                    k_ggml_gemv_sm86<T, OutSegT><<<g_t, 256, 0, stream>>>(
                        d_w + static_cast<size_t>(seg_start + n_aligned) * rb, rb, tail, K,
                        x_sub, ldx, mn,
                        OutSegT::single(seg_y_m + n_aligned, tail, seg_ldy, eff_segs.scale[s]), accumulate, luts);
                  }
                }
              }
              return;
            }
          }
        }
      }
    }
  }
  if (try_launch_fast_ggml_gemv_sm86<T, OutSegT>(
          stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, luts, exact_fp32)) {
    return;
  }
  const int grid = (N + 7) / 8;
  k_ggml_gemv_sm86<T, OutSegT><<<grid, 256, 0, stream>>>(
      d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, luts);
}

template <typename OutSegT>
inline bool dispatch_ggml_standard_linear_sm86(cudaStream_t stream, uint32_t type,
                                               const uint8_t* d_w, size_t rb, int N, int K,
                                               const float* d_x, int ldx, const __half* d_x_f16,
                                               int M, const OutSegT& out_segs, bool accumulate,
                                               bool exact_fp32, bool allow_tc,
                                               void* d_w_unpack_scratch, size_t unpack_scratch_bytes) {
  const int be = standard_ggml_block_elems(type);
  if (be <= 0 || (K & 31) != 0 || (K % be) != 0) return false;
  const GgmlIqLutBlob* luts = nullptr;
  if (needs_iq_tables(type)) {
    luts = get_or_upload_ggml_iq_luts(-1, stream);
    if (luts == nullptr) return false;
  }
#define AXD_GGML_CASE(TT)                                                                                     \
  case TT:                                                                                                    \
    dispatch_ggml_typed_sm86<TT, OutSegT>(stream, d_w, rb, N, K, d_x, ldx, d_x_f16, M, out_segs, accumulate, \
                                          exact_fp32, allow_tc, d_w_unpack_scratch, unpack_scratch_bytes,     \
                                          luts);                                                              \
    return true;
  switch (static_cast<int>(type)) {
    AXD_GGML_CASE(T_F32)
    AXD_GGML_CASE(T_F16)
    AXD_GGML_CASE(T_BF16)
    AXD_GGML_CASE(T_Q4_0)
    AXD_GGML_CASE(T_Q4_1)
    AXD_GGML_CASE(T_Q5_0)
    AXD_GGML_CASE(T_Q5_1)
    AXD_GGML_CASE(T_Q8_0)
    AXD_GGML_CASE(T_Q8_1)
    AXD_GGML_CASE(T_Q1_0)
    AXD_GGML_CASE(T_Q2_0)
    AXD_GGML_CASE(T_Q2_K)
    AXD_GGML_CASE(T_Q3_K)
    AXD_GGML_CASE(T_Q4_K)
    AXD_GGML_CASE(T_Q5_K)
    AXD_GGML_CASE(T_Q6_K)
    AXD_GGML_CASE(T_Q8_K)
    AXD_GGML_CASE(T_IQ1_S)
    AXD_GGML_CASE(T_IQ1_M)
    AXD_GGML_CASE(T_IQ2_XXS)
    AXD_GGML_CASE(T_IQ2_XS)
    AXD_GGML_CASE(T_IQ2_S)
    AXD_GGML_CASE(T_IQ3_XXS)
    AXD_GGML_CASE(T_IQ3_S)
    AXD_GGML_CASE(T_IQ4_NL)
    AXD_GGML_CASE(T_IQ4_XS)
    AXD_GGML_CASE(T_TQ1_0)
    AXD_GGML_CASE(T_TQ2_0)
    AXD_GGML_CASE(T_MXFP4)
    AXD_GGML_CASE(T_GGML_NVFP4)
    default:
      return false;
  }
#undef AXD_GGML_CASE
}


template <typename OutSegT>
inline bool dispatch_ggml_standard_linear_sm120(cudaStream_t stream, uint32_t type,
                                                const uint8_t* d_w, size_t rb, int N, int K,
                                                const float* d_x, int ldx, const __half* d_x_f16,
                                                int M, const OutSegT& out_segs, bool accumulate,
                                                bool exact_fp32, bool allow_tc,
                                                void* d_w_unpack_scratch, size_t unpack_scratch_bytes) {
  return dispatch_ggml_standard_linear_sm86(
      stream, type, d_w, rb, N, K, d_x, ldx, d_x_f16, M, out_segs, accumulate,
      exact_fp32, allow_tc, d_w_unpack_scratch, unpack_scratch_bytes);
}

}  // namespace axd::kern::gpu::ggml_gpu
