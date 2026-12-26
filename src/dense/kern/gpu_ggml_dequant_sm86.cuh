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

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "core/ggml_types.h"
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
                                           const GgmlIqLutBlob* luts) {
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

template <int T, typename OutSegT>
inline void dispatch_ggml_typed_sm86(cudaStream_t stream,
                                     const uint8_t* d_w, size_t rb, int N, int K,
                                     const float* d_x, int ldx, const __half* d_x_f16,
                                     int M, const OutSegT& out_segs, bool accumulate,
                                     bool exact_fp32, bool allow_tc,
                                     void* d_w_unpack_scratch, size_t unpack_scratch_bytes,
                                     const GgmlIqLutBlob* luts) {
  // For top community GGUF quantizations (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL) in decode and
  // speculative-verify batches (M <= 32), fused vectorized GEMV avoids full-weight FP16 unpack traffic.
  if (M <= 32) {
    if (try_launch_fast_ggml_gemv_sm86<T, OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, luts)) {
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
      const size_t row_f16_bytes = static_cast<size_t>(K) * sizeof(__half);
      const size_t min_w_bytes = 64u * row_f16_bytes;
      const float beta = accumulate ? 1.0f : 0.0f;
      const int ng = K >> 5;

      if (d_x_f16 != nullptr && unpack_scratch_bytes >= min_w_bytes) {
        const int max_rows = static_cast<int>(unpack_scratch_bytes / row_f16_bytes) & ~7;
        if (max_rows >= 64) {
          __half* d_w_f16 = static_cast<__half*>(d_w_unpack_scratch);
          for (int s = 0; s < out_segs.nseg; ++s) {
            const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
            const int seg_rows = out_segs.end_row[s] - seg_start;
            float* seg_y = out_segs.y[s];
            const int seg_ldy = out_segs.ldy[s];
            if (!seg_y || seg_rows <= 0) continue;
            const int n_aligned = seg_rows & ~7;
            for (int r0 = 0; r0 < n_aligned; r0 += max_rows) {
              const int n_strip = std::min(max_rows, n_aligned - r0);
              const int up_grid = std::min(2048, (n_strip * ng + 255) / 256);
              const uint8_t* w_sub = d_w + static_cast<size_t>(seg_start + r0) * rb;
              k_unpack_ggml_strip_f16<T><<<up_grid, 256, 0, stream>>>(w_sub, rb, n_strip, K, d_w_f16, luts);
              if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, out_segs.scale[s],
                                                    d_w_f16, K, d_x_f16, K, beta, seg_y + r0, seg_ldy)) {
                const int g_fb = (n_strip + 7) / 8;
                k_ggml_gemv_sm86<T, OutSegT><<<g_fb, 256, 0, stream>>>(
                    w_sub, rb, n_strip, K, d_x, ldx, M,
                    OutSegT::single(seg_y + r0, n_strip, seg_ldy, out_segs.scale[s]), accumulate, luts);
              }
            }
            const int tail = seg_rows - n_aligned;
            if (tail > 0) {
              const int g_t = (tail + 7) / 8;
              k_ggml_gemv_sm86<T, OutSegT><<<g_t, 256, 0, stream>>>(
                  d_w + static_cast<size_t>(seg_start + n_aligned) * rb, rb, tail, K, d_x, ldx, M,
                  OutSegT::single(seg_y + n_aligned, tail, seg_ldy, out_segs.scale[s]), accumulate, luts);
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

                for (int s = 0; s < out_segs.nseg; ++s) {
                  const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
                  const int seg_rows = out_segs.end_row[s] - seg_start;
                  float* seg_y = out_segs.y[s];
                  const int seg_ldy = out_segs.ldy[s];
                  if (!seg_y || seg_rows <= 0) continue;
                  float* seg_y_m = seg_y + static_cast<size_t>(m0) * seg_ldy;

                  const int n_aligned = seg_rows & ~7;
                  for (int r0 = 0; r0 < n_aligned; r0 += max_strip_rows) {
                    const int n_strip = std::min(max_strip_rows, n_aligned - r0);
                    const int up_grid = std::min(2048, (n_strip * ng + 255) / 256);
                    const uint8_t* w_sub = d_w + static_cast<size_t>(seg_start + r0) * rb;
                    k_unpack_ggml_strip_f16<T><<<up_grid, 256, 0, stream>>>(
                        w_sub, rb, n_strip, K, d_w_f16, luts);
                    if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, mn, K, out_segs.scale[s],
                                                          d_w_f16, K, d_x16, K, beta,
                                                          seg_y_m + r0, seg_ldy)) {
                      const int g_fb = (n_strip + 7) / 8;
                      k_ggml_gemv_sm86<T, OutSegT><<<g_fb, 256, 0, stream>>>(
                          w_sub, rb, n_strip, K, x_sub, ldx, mn,
                          OutSegT::single(seg_y_m + r0, n_strip, seg_ldy, out_segs.scale[s]), accumulate, luts);
                    }
                  }
                  const int tail = seg_rows - n_aligned;
                  if (tail > 0) {
                    const int g_t = (tail + 7) / 8;
                    k_ggml_gemv_sm86<T, OutSegT><<<g_t, 256, 0, stream>>>(
                        d_w + static_cast<size_t>(seg_start + n_aligned) * rb, rb, tail, K,
                        x_sub, ldx, mn,
                        OutSegT::single(seg_y_m + n_aligned, tail, seg_ldy, out_segs.scale[s]), accumulate, luts);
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
  if (try_launch_fast_ggml_gemv_sm86<T, OutSegT>(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, luts)) {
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
