// Native Ampere sm_80/sm_86 CUDA kernels for Gemma 4 MoE (26B-A4B) and DFlash drafter.
#include "gemma4/gemma4_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "core/error.h"
#include "gpu/arch_policy.cuh"
#include "gpu/cublas_loader.h"
#include "gpu/device_ctx.cuh"
#include "kern/deq.cuh"
#include "kern/kv_q4.cuh"
#include "kern/kv_q8.cuh"
#define VX_DSAMPLER_DEV_NO_GLOBALS
#include "spec/dsampler_dev.cuh"

namespace vx::gemma4::kern {

namespace {

#define G4K_CK(call)                                                                     \
  do {                                                                                   \
    const cudaError_t err__ = (call);                                                    \
    if (err__ != cudaSuccess) {                                                          \
      vx::fail("gemma4 CUDA error at {}:{}: {} ({})", __FILE__, __LINE__,                \
               cudaGetErrorString(err__), static_cast<int>(err__));                      \
    }                                                                                    \
  } while (0)

// ---- Dynamic cuBLAS bindings (zero link-time dependency) ----
using CublasStatus = int;
using CublasHandle = void*;
constexpr int kCublasOpN = 0;
constexpr int kCublasOpT = 1;
constexpr int kCudaR16F = 2;
constexpr int kCudaR32F = 0;
constexpr int kCublasCompute32F = 68;
constexpr int kCublasGemmDefaultTensorOp = 99;

struct CublasApi {
  bool loaded = false;
  CublasStatus (*create_fn)(CublasHandle*) = nullptr;
  CublasStatus (*destroy_fn)(CublasHandle) = nullptr;
  CublasStatus (*set_stream_fn)(CublasHandle, cudaStream_t) = nullptr;
  CublasStatus (*set_ws_fn)(CublasHandle, void*, size_t) = nullptr;
  CublasStatus (*gemm_ex_fn)(CublasHandle, int, int, int, int, int, const void*,
                             const void*, int, int, const void*, int, int,
                             const void*, void*, int, int, int, int) = nullptr;
};

const CublasApi& cublas_api() {
  static const CublasApi api = [] {
    CublasApi a{};
    void* lib = vx::gpu::dlopen_cublas(reinterpret_cast<const void*>(&cublas_api));
    if (!lib) return a;
    auto load_sym = [&](const char* name) -> void* {
#if defined(_WIN32)
      return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
      return dlsym(lib, name);
#endif
    };
    a.create_fn = reinterpret_cast<decltype(a.create_fn)>(load_sym("cublasCreate_v2"));
    a.destroy_fn = reinterpret_cast<decltype(a.destroy_fn)>(load_sym("cublasDestroy_v2"));
    a.set_stream_fn = reinterpret_cast<decltype(a.set_stream_fn)>(load_sym("cublasSetStream_v2"));
    a.set_ws_fn = reinterpret_cast<decltype(a.set_ws_fn)>(load_sym("cublasSetWorkspace_v2"));
    a.gemm_ex_fn = reinterpret_cast<decltype(a.gemm_ex_fn)>(load_sym("cublasGemmEx"));
    a.loaded = (a.create_fn && a.destroy_fn && a.set_stream_fn && a.gemm_ex_fn);
    return a;
  }();
  return api;
}

__device__ __forceinline__ float g4_warp_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
  return v;
}

__device__ __forceinline__ float g4_gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x3)));
}

__device__ __forceinline__ float g4_silu(float x) {
  return x / (1.0f + __expf(-x));
}

inline int g4_device_cc() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
  static std::atomic<int> s_cc[64] = {};
  const int cached = s_cc[dev].load(std::memory_order_relaxed);
  if (cached > 0) return cached;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && maj > 0) {
    const int cc = maj * 10 + minr;
    s_cc[dev].store(cc, std::memory_order_relaxed);
    return cc;
  }
  return 0;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t g4_pack_h2_f32(float a, float b) {
  const uint32_t lo = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(a)));
  const uint32_t hi = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(b)));
  return lo | (hi << 16);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t g4_pack_h2_raw(__half a, __half b) {
  const uint32_t lo = static_cast<uint32_t>(__half_as_ushort(a));
  const uint32_t hi = static_cast<uint32_t>(__half_as_ushort(b));
  return lo | (hi << 16);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void g4_mma_m8n8k4_sm70(float (&c)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ void g4_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}
#endif

#if VX_ARCH_HAS_MMA_SM120_FP4
// Ceiling power-of-two UE8M0 scale byte `sb in [1..253]` such that `amax / 2^(sb - 127) <= MaxVal`.
// Maps zero/non-finite blocks cleanly to `sb = 127` (scale 1.0) with `inv = 0.0f` (all quantized codes = 0).
template <int MaxVal>
__device__ __forceinline__ void g4_ue8m0_from_amax(float amax, uint8_t& sb_out, float& inv_out) {
  if (amax > 0.0f && isfinite(amax)) {
    const float ratio = amax * (1.0f / static_cast<float>(MaxVal));
    const uint32_t bits = __float_as_uint(ratio);
    int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    e = max(-126, min(126, e));
    sb_out = static_cast<uint8_t>(e + 127);
    inv_out = __uint_as_float(static_cast<uint32_t>(254 - static_cast<int>(sb_out)) << 23);
  } else {
    sb_out = 127u;
    inv_out = 0.0f;
  }
}

__device__ __forceinline__ uint32_t g4_sanitize_ue8m0(uint32_t v) {
  return v & ~__vcmpeq4(v, 0xffffffffu);
}

__device__ __forceinline__ uint32_t g4_ld_unaligned_u32(const uint8_t* p) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  const unsigned off = static_cast<unsigned>(addr & 3u);
  const uint32_t* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const uint32_t lo = vx::gpu::ld_nc_noalloc_u32(base);
  if (off == 0u) return lo;
  const uint32_t hi = vx::gpu::ld_nc_noalloc_u32(base + 1);
  return __funnelshift_r(lo, hi, off * 8u);
}
#endif


// ---- Universal GGML GEMV (exact deq32<T>, up to 8 rows per tile, deterministic warp butterfly) ----
template <int T>
__global__ void __launch_bounds__(128) k_g4_gemv(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const float* __restrict__ X, float* __restrict__ Y,
    int R, int M, int K, int ld_x, int ld_y, bool add_to_y) {
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 4 + warp;
  if (o >= M) return;

  const uint8_t* wrow = W + static_cast<size_t>(o) * row_bytes;
  const int G = K >> 5;

  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = (R - r0 < 8) ? (R - r0) : 8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int g = lane; g < G; g += 32) {
      float wv[32];
      vx::kern::deq32<T>(wrow + static_cast<size_t>(g / GPB) * BB, g % GPB, wv);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r >= n) break;
        const float4* xp = reinterpret_cast<const float4*>(
            X + static_cast<size_t>(r0 + r) * ld_x + static_cast<size_t>(g) * 32);
        float t = acc[r];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float4 xv = __ldg(xp + k);
          t = fmaf(wv[4 * k], xv.x, t);
          t = fmaf(wv[4 * k + 1], xv.y, t);
          t = fmaf(wv[4 * k + 2], xv.z, t);
          t = fmaf(wv[4 * k + 3], xv.w, t);
        }
        acc[r] = t;
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r >= n) break;
      const float sum = g4_warp_sum(acc[r]);
      if (lane == 0) {
        float* dst = Y + static_cast<size_t>(r0 + r) * ld_y + o;
        *dst = add_to_y ? (*dst + sum) : sum;
      }
    }
  }
}


// ---- Fast Branchless 4B-Aligned Pair-Block Lossless Q8_0 x FP32 GEMV (`R < 12`, exact FP32 FMA) ----
__global__ void __launch_bounds__(128) k_g4_gemv_q8_0_f32(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const float* __restrict__ X, float* __restrict__ Y,
    int R, int M, int K, int ld_x, int ld_y, bool add_to_y) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int m = static_cast<int>(blockIdx.x) * 4 + warp;
  if (m >= M) return;

  const uint8_t* wrow = W + static_cast<size_t>(m) * row_bytes;
  const int G = K >> 5;
  const bool pair_ok = ((K & 63) == 0) && ((row_bytes & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(wrow) & 3u) == 0u);

  if (R == 1 && pair_ok) {
    const int GP = G >> 1;
    float acc = 0.0f;
    for (int gp = lane; gp < GP; gp += 32) {
      const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(gp) * 68u);
      const uint32_t u0 = __ldg(p + 0), u1 = __ldg(p + 1), u2 = __ldg(p + 2), u3 = __ldg(p + 3);
      const uint32_t u4 = __ldg(p + 4), u5 = __ldg(p + 5), u6 = __ldg(p + 6), u7 = __ldg(p + 7);
      const uint32_t u8 = __ldg(p + 8);
      const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(u0 & 0xFFFFu)));
      const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(u8 >> 16)));
      const float4* xp = reinterpret_cast<const float4*>(X + static_cast<size_t>(gp) * 64u);
      const uint32_t q0[8] = {
          __funnelshift_r(u0, u1, 16), __funnelshift_r(u1, u2, 16),
          __funnelshift_r(u2, u3, 16), __funnelshift_r(u3, u4, 16),
          __funnelshift_r(u4, u5, 16), __funnelshift_r(u5, u6, 16),
          __funnelshift_r(u6, u7, 16), __funnelshift_r(u7, u8, 16)};
      float sub0 = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t pk = q0[k];
        const float4 xv = __ldg(xp + k);
        sub0 = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), xv.x, sub0);
        sub0 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)), xv.y, sub0);
        sub0 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)), xv.z, sub0);
        sub0 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)), xv.w, sub0);
      }
      acc = fmaf(sub0, d0, acc);
      float sub1 = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t pk = __ldg(p + 9 + k);
        const float4 xv = __ldg(xp + 8 + k);
        sub1 = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), xv.x, sub1);
        sub1 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)), xv.y, sub1);
        sub1 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)), xv.z, sub1);
        sub1 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)), xv.w, sub1);
      }
      acc = fmaf(sub1, d1, acc);
    }
    const float v = g4_warp_sum(acc);
    if (lane == 0) {
      float* dst = Y + m;
      *dst = add_to_y ? (*dst + v) : v;
    }
    return;
  }

  for (int r0 = 0; r0 < R; r0 += 8) {
    const int nr = (R - r0 < 8) ? (R - r0) : 8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (pair_ok) {
      const int GP = G >> 1;
      for (int gp = lane; gp < GP; gp += 32) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(gp) * 68u);
        const uint32_t u0 = __ldg(p + 0), u1 = __ldg(p + 1), u2 = __ldg(p + 2), u3 = __ldg(p + 3);
        const uint32_t u4 = __ldg(p + 4), u5 = __ldg(p + 5), u6 = __ldg(p + 6), u7 = __ldg(p + 7);
        const uint32_t u8 = __ldg(p + 8);
        const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(u0 & 0xFFFFu)));
        const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(u8 >> 16)));
        const uint32_t q0[8] = {
            __funnelshift_r(u0, u1, 16), __funnelshift_r(u1, u2, 16),
            __funnelshift_r(u2, u3, 16), __funnelshift_r(u3, u4, 16),
            __funnelshift_r(u4, u5, 16), __funnelshift_r(u5, u6, 16),
            __funnelshift_r(u6, u7, 16), __funnelshift_r(u7, u8, 16)};
        float sub0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint32_t pk = q0[k];
          const float w0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu));
          const float w1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu));
          const float w2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu));
          const float w3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu));
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i >= nr) break;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                X + static_cast<size_t>(r0 + i) * ld_x + static_cast<size_t>(gp) * 64u) + k);
            sub0[i] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, sub0[i]))));
          }
        }
        float sub1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint32_t pk = __ldg(p + 9 + k);
          const float w0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu));
          const float w1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu));
          const float w2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu));
          const float w3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu));
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i >= nr) break;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                X + static_cast<size_t>(r0 + i) * ld_x + static_cast<size_t>(gp) * 64u + 32u) + k);
            sub1[i] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, sub1[i]))));
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i >= nr) break;
          acc[i] = fmaf(sub1[i], d1, fmaf(sub0[i], d0, acc[i]));
        }
      }
    } else {
      for (int g = lane; g < G; g += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(g) * 34u;
        uint16_t d_bits;
        uint32_t wq[8];
        if ((reinterpret_cast<uintptr_t>(blk) & 3u) == 0u) {
          const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
          const uint32_t u0 = __ldg(p32 + 0), u1 = __ldg(p32 + 1), u2 = __ldg(p32 + 2), u3 = __ldg(p32 + 3);
          const uint32_t u4 = __ldg(p32 + 4), u5 = __ldg(p32 + 5), u6 = __ldg(p32 + 6), u7 = __ldg(p32 + 7);
          const uint32_t u8 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blk + 32)));
          d_bits = static_cast<uint16_t>(u0 & 0xFFFFu);
          wq[0] = __funnelshift_r(u0, u1, 16); wq[1] = __funnelshift_r(u1, u2, 16);
          wq[2] = __funnelshift_r(u2, u3, 16); wq[3] = __funnelshift_r(u3, u4, 16);
          wq[4] = __funnelshift_r(u4, u5, 16); wq[5] = __funnelshift_r(u5, u6, 16);
          wq[6] = __funnelshift_r(u6, u7, 16); wq[7] = __funnelshift_r(u7, u8, 16);
        } else {
          d_bits = __ldg(reinterpret_cast<const uint16_t*>(blk));
          const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2);
#pragma unroll
          for (int k = 0; k < 8; ++k) wq[k] = __ldg(p32 + k);
        }
        const float wd = __half2float(__ushort_as_half(d_bits));
        float sub[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint32_t pk = wq[k];
          const float w0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu));
          const float w1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu));
          const float w2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu));
          const float w3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu));
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i >= nr) break;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                X + static_cast<size_t>(r0 + i) * ld_x + static_cast<size_t>(g) * 32u) + k);
            sub[i] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, sub[i]))));
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i >= nr) break;
          acc[i] = fmaf(sub[i], wd, acc[i]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i >= nr) break;
      const float v = g4_warp_sum(acc[i]);
      if (lane == 0) {
        float* dst = Y + static_cast<size_t>(r0 + i) * ld_y + m;
        *dst = add_to_y ? (*dst + v) : v;
      }
    }
  }
}

// ---- 100% Coalesced 8-Lane-Per-Pair Q8_0 -> FP16 Dequantizer (for cuBLAS prefill R >= 33) ----
__global__ void __launch_bounds__(128) k_g4_dequant_to_f16_q8_0(
    const uint8_t* __restrict__ W, size_t row_bytes,
    int m0, int M_tile, int K, __half* __restrict__ dst_f16) {
  const int GP = K >> 6;
  const int total_pairs = M_tile * GP;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int kl = tid & 7;
  const int lane_grp_base = lane & ~7;
  const int pair_idx = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
  const bool valid = (pair_idx < total_pairs);

  const int mr = valid ? (pair_idx / GP) : 0;
  const int gp = valid ? (pair_idx - mr * GP) : 0;
  const uint32_t* wp = valid
      ? reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(m0 + mr) * row_bytes + static_cast<size_t>(gp) * 68u)
      : nullptr;

  const uint32_t a = valid ? __ldg(wp + kl) : 0u;
  const uint32_t a_next = __shfl_down_sync(0xFFFFFFFFu, a, 1);
  const uint32_t u8 = (valid && kl == 7) ? __ldg(wp + 8) : 0u;
  const uint32_t hi_w = (kl == 7) ? u8 : a_next;
  const uint32_t q0 = __funnelshift_r(a, hi_w, 16);
  const uint32_t d0_u = __shfl_sync(0xFFFFFFFFu, a, lane_grp_base) & 0xFFFFu;
  const uint32_t d1_u = __shfl_sync(0xFFFFFFFFu, u8, lane_grp_base + 7) >> 16;
  const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(d0_u)));
  const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(d1_u)));
  const uint32_t q1 = valid ? __ldg(wp + 9 + kl) : 0u;

  if (!valid) return;
  __half2* o0 = reinterpret_cast<__half2*>(dst_f16 + static_cast<size_t>(mr) * K + static_cast<size_t>(gp) * 64u + static_cast<size_t>(kl) * 4u);
  const __half2 h0a = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(q0 & 0xFFu)) * d0,
                                        static_cast<float>(static_cast<int8_t>((q0 >> 8) & 0xFFu)) * d0);
  const __half2 h0b = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((q0 >> 16) & 0xFFu)) * d0,
                                        static_cast<float>(static_cast<int8_t>((q0 >> 24) & 0xFFu)) * d0);
  *reinterpret_cast<uint2*>(o0) = make_uint2(*reinterpret_cast<const uint32_t*>(&h0a),
                                             *reinterpret_cast<const uint32_t*>(&h0b));
  __half2* o1 = o0 + 16;
  const __half2 h1a = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(q1 & 0xFFu)) * d1,
                                        static_cast<float>(static_cast<int8_t>((q1 >> 8) & 0xFFu)) * d1);
  const __half2 h1b = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((q1 >> 16) & 0xFFu)) * d1,
                                        static_cast<float>(static_cast<int8_t>((q1 >> 24) & 0xFFu)) * d1);
  *reinterpret_cast<uint2*>(o1) = make_uint2(*reinterpret_cast<const uint32_t*>(&h1a),
                                             *reinterpret_cast<const uint32_t*>(&h1b));
}

// ---- Fused Zero-Temp Ampere+ Q8_0 Tensor Core GEMM (`R = 12..32`, BM=64, BN=32, BK=64, 12.8 KiB SMEM) ----
__global__ void __launch_bounds__(128, 4) k_g4_gemm_q8_0_tc_sm86(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const float* __restrict__ X, float* __restrict__ Y,
    int R, int M, int K, int ld_x, int ld_y, bool add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= M) return;

  __shared__ alignas(16) __half s_W[64][68];
  __shared__ alignas(16) __half s_X[32][68];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;
  const int kl = tid & 7;
  const int r_in_pass = tid >> 3;
  const int lane_grp_base = lane & ~7;

  float acc[4][4] = {{0.f}};
  const int GP = K >> 6;
  for (int gp = 0; gp < GP; ++gp) {
    // 1) Coalesced 8-lane-per-row Q8_0 pair load into s_W[64][64] (4 passes x 16 rows)
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int r_loc = pass * 16 + r_in_pass;
      const int g_row = m0 + r_loc;
      const bool valid = (g_row < M);
      const uint32_t* wp = valid
          ? reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(g_row) * row_bytes + static_cast<size_t>(gp) * 68u)
          : nullptr;
      const uint32_t a = valid ? __ldg(wp + kl) : 0u;
      const uint32_t a_next = __shfl_down_sync(0xFFFFFFFFu, a, 1);
      const uint32_t u8 = (valid && kl == 7) ? __ldg(wp + 8) : 0u;
      const uint32_t hi_w = (kl == 7) ? u8 : a_next;
      const uint32_t q0 = __funnelshift_r(a, hi_w, 16);
      const uint32_t d0_u = __shfl_sync(0xFFFFFFFFu, a, lane_grp_base) & 0xFFFFu;
      const uint32_t d1_u = __shfl_sync(0xFFFFFFFFu, u8, lane_grp_base + 7) >> 16;
      const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(d0_u)));
      const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(d1_u)));
      const uint32_t q1 = valid ? __ldg(wp + 9 + kl) : 0u;

      __half2* dst0 = reinterpret_cast<__half2*>(&s_W[r_loc][kl * 4]);
      dst0[0] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(q0 & 0xFFu)) * d0,
                                  static_cast<float>(static_cast<int8_t>((q0 >> 8) & 0xFFu)) * d0);
      dst0[1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((q0 >> 16) & 0xFFu)) * d0,
                                  static_cast<float>(static_cast<int8_t>((q0 >> 24) & 0xFFu)) * d0);
      __half2* dst1 = reinterpret_cast<__half2*>(&s_W[r_loc][32 + kl * 4]);
      dst1[0] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(q1 & 0xFFu)) * d1,
                                  static_cast<float>(static_cast<int8_t>((q1 >> 8) & 0xFFu)) * d1);
      dst1[1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((q1 >> 16) & 0xFFu)) * d1,
                                  static_cast<float>(static_cast<int8_t>((q1 >> 24) & 0xFFu)) * d1);
    }

    // 2) Coalesced X load into s_X[32][64] (512 float4s / 128 threads = 4 steps)
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int u = tid + step * 128;
      const int tok = u >> 4;
      const int f4 = u & 15;
      __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
      if (tok < R) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(
            X + static_cast<size_t>(tok) * ld_x + static_cast<size_t>(gp) * 64u) + f4);
        xd2[0] = __floats2half2_rn(xv.x, xv.y);
        xd2[1] = __floats2half2_rn(xv.z, xv.w);
      } else {
        xd2[0] = __floats2half2_rn(0.f, 0.f);
        xd2[1] = __floats2half2_rn(0.f, 0.f);
      }
    }
    __syncthreads();

    // 3) 4 MMA K-steps (64 elements per barrier)
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k_off = ks * 16;
      const int r0 = warp * 16 + grp_l;
      const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_W[r0][k_off]);
      const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&s_W[r0 + 8][k_off]);
      const uint32_t a0 = p0[t_l], a1 = p1[t_l], a2 = p0[t_l + 4], a3 = p1[t_l + 4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t* xb = reinterpret_cast<const uint32_t*>(&s_X[nt * 8 + grp_l][k_off]);
        g4_mma_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, xb[t_l], xb[t_l + 4]);
      }
    }
    __syncthreads();
  }

  const int out_r0 = m0 + warp * 16 + grp_l;
  const int out_r1 = out_r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = nt * 8 + 2 * t_l;
    const int col1 = col0 + 1;
    if (out_r0 < M) {
      if (col0 < R) {
        float* p = Y + static_cast<size_t>(col0) * ld_y + out_r0;
        *p = add_to_y ? (*p + acc[nt][0]) : acc[nt][0];
      }
      if (col1 < R) {
        float* p = Y + static_cast<size_t>(col1) * ld_y + out_r0;
        *p = add_to_y ? (*p + acc[nt][1]) : acc[nt][1];
      }
    }
    if (out_r1 < M) {
      if (col0 < R) {
        float* p = Y + static_cast<size_t>(col0) * ld_y + out_r1;
        *p = add_to_y ? (*p + acc[nt][2]) : acc[nt][2];
      }
      if (col1 < R) {
        float* p = Y + static_cast<size_t>(col1) * ld_y + out_r1;
        *p = add_to_y ? (*p + acc[nt][3]) : acc[nt][3];
      }
    }
  }
#else
  (void)W; (void)row_bytes; (void)X; (void)Y; (void)R; (void)M; (void)K; (void)ld_x; (void)ld_y; (void)add_to_y;
#endif
}

// 1-CTA GPU MoE grouping (E_l <= 256): produces strictly ascending active expert groups identical to host!
__global__ void __launch_bounds__(256) k_g4_build_moe_groups(
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_w,
    int R, int K_top, int E_l, int e0, int ng_launch,
    uint64_t static_slab_base, size_t one_tot, size_t off_up, size_t off_down,
    uint64_t* __restrict__ d_ptrs_gate, uint64_t* __restrict__ d_ptrs_up, uint64_t* __restrict__ d_ptrs_down,
    int32_t* __restrict__ d_starts, int32_t* __restrict__ d_cell_row, float* __restrict__ d_cell_w,
    bool det_mode) {
  __shared__ int s_cnt[256];
  __shared__ int s_off[256];

  const int tid = static_cast<int>(threadIdx.x);
  if (!det_mode && R == 1 && e0 == 0 && ng_launch == K_top && K_top <= E_l) {
    if (tid < K_top) {
      int e = top_ids[tid];
      if (e < 0 || e >= E_l) e = 0;
      const uint64_t base = static_slab_base + static_cast<uint64_t>(e) * one_tot;
      d_ptrs_gate[tid] = base;
      d_ptrs_up[tid] = base + off_up;
      d_ptrs_down[tid] = base + off_down;
      d_starts[tid] = tid;
      d_cell_row[tid] = 0;
      d_cell_w[tid] = top_w[tid];
    }
    if (tid == 0) d_starts[K_top] = K_top;
    return;
  }
  if (tid < E_l) {
    s_cnt[tid] = 0;
    s_off[tid] = 0;
  }
  __syncthreads();

  const int total_in = R * K_top;
  for (int i = tid; i < total_in; i += 256) {
    const int le = top_ids[i] - e0;
    if (le >= 0 && le < E_l) atomicAdd(&s_cnt[le], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int ng = 0;
    int nc = 0;
    for (int le = 0; le < E_l; ++le) {
      const int c = s_cnt[le];
      if (c > 0) {
        s_off[le] = nc;
        const uint64_t base = static_slab_base + static_cast<uint64_t>(le) * static_cast<uint64_t>(one_tot);
        d_ptrs_gate[ng] = base;
        d_ptrs_up[ng] = base + static_cast<uint64_t>(off_up);
        d_ptrs_down[ng] = base + static_cast<uint64_t>(off_down);
        d_starts[ng] = nc;
        nc += c;
        ++ng;
      }
    }
    for (int g = ng; g <= ng_launch; ++g) d_starts[g] = nc;
    if (det_mode || R < 64) {
      for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K_top; ++k) {
          const int idx = r * K_top + k;
          const int le = top_ids[idx] - e0;
          if (le >= 0 && le < E_l) {
            const int pos = s_off[le]++;
            d_cell_row[pos] = r;
            d_cell_w[pos] = top_w[idx];
          }
        }
      }
    }
  }
  if (!det_mode && R >= 64) {
    __syncthreads();
    for (int idx = tid; idx < total_in; idx += 256) {
      const int le = top_ids[idx] - e0;
      if (le >= 0 && le < E_l) {
        const int pos = atomicAdd(&s_off[le], 1);
        d_cell_row[pos] = idx / K_top;
        d_cell_w[pos] = top_w[idx];
      }
    }
  }
}

// ---- Universal GGML Dequantize Matrix Tile [m0..m0+M_tile, K] -> FP16 (for cuBLAS Tensor Core Prefill) ----
template <int T>
__global__ void __launch_bounds__(128) k_g4_dequant_to_f16(
    const uint8_t* __restrict__ W, size_t row_bytes,
    int m0, int M_tile, int K, __half* __restrict__ dst_f16) {
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int G = K >> 5;
  const int total_groups = M_tile * G;
  const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (idx >= total_groups) return;
  const int mr = idx / G;
  const int g = idx - mr * G;
  const uint8_t* wrow = W + static_cast<size_t>(m0 + mr) * row_bytes;
  float wv[32];
  vx::kern::deq32<T>(wrow + static_cast<size_t>(g / GPB) * BB, g % GPB, wv);
  __half2* out2 = reinterpret_cast<__half2*>(dst_f16 + static_cast<size_t>(mr) * K + static_cast<size_t>(g) * 32);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    out2[k] = __floats2half2_rn(wv[2 * k], wv[2 * k + 1]);
  }
}

// ---- Universal GGML Token Embedding Lookup + Scaling ----
template <int T>
__global__ void __launch_bounds__(128) k_g4_embed_lookup(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const int32_t* __restrict__ token_ids, int R, int n_embd, int n_vocab,
    float scale, float* __restrict__ out) {
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int G = n_embd >> 5;
  const int total = R * G;
  const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int r = idx / G;
  const int g = idx - r * G;
  int32_t tid = token_ids[r];
  if (tid < 0 || tid >= n_vocab) tid = 0;
  const uint8_t* wrow = W + static_cast<size_t>(tid) * row_bytes;
  float wv[32];
  vx::kern::deq32<T>(wrow + static_cast<size_t>(g / GPB) * BB, g % GPB, wv);
  float* dst = out + static_cast<size_t>(r) * n_embd + static_cast<size_t>(g) * 32;
#pragma unroll
  for (int k = 0; k < 32; ++k) dst[k] = wv[k] * scale;
}

// ---- Universal GGML Grouped MoE Gate+Up+GeGLU (same format) ----
template <int T>
__global__ void __launch_bounds__(128) k_g4_moe_gate_up_geglu_same(
    int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
    const uint64_t* __restrict__ ptrs_gate, const uint64_t* __restrict__ ptrs_up,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ e_in, float* __restrict__ h_act_out) {
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 4 + warp;
  if (o >= exp_ff) return;

  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(ptrs_gate[g]) + static_cast<size_t>(o) * gate_rb;
  const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(ptrs_up[g]) + static_cast<size_t>(o) * up_rb;
  const int G = H >> 5;

  for (int c0 = c_beg; c0 < c_end; c0 += 8) {
    const int n = (c_end - c0 < 8) ? (c_end - c0) : 8;
    int rows[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) rows[i] = (i < n) ? cell_row[c0 + i] : 0;

    float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int grp = lane; grp < G; grp += 32) {
      float wvg[32], wvu[32];
      vx::kern::deq32<T>(wg_row + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wvg);
      vx::kern::deq32<T>(wu_row + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wvu);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i >= n) break;
        const float4* xp = reinterpret_cast<const float4*>(
            e_in + static_cast<size_t>(rows[i]) * H + static_cast<size_t>(grp) * 32);
        float tg = acc_g[i];
        float tu = acc_u[i];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float4 xv = __ldg(xp + k);
          tg = fmaf(wvg[4 * k], xv.x, tg);
          tg = fmaf(wvg[4 * k + 1], xv.y, tg);
          tg = fmaf(wvg[4 * k + 2], xv.z, tg);
          tg = fmaf(wvg[4 * k + 3], xv.w, tg);
          tu = fmaf(wvu[4 * k], xv.x, tu);
          tu = fmaf(wvu[4 * k + 1], xv.y, tu);
          tu = fmaf(wvu[4 * k + 2], xv.z, tu);
          tu = fmaf(wvu[4 * k + 3], xv.w, tu);
        }
        acc_g[i] = tg;
        acc_u[i] = tu;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i >= n) break;
      const float vg = g4_warp_sum(acc_g[i]);
      const float vu = g4_warp_sum(acc_u[i]);
      if (lane == 0) {
        h_act_out[static_cast<size_t>(c0 + i) * exp_ff + o] = g4_gelu_tanh(vg) * vu;
      }
    }
  }
}

// ---- Universal GGML Grouped MoE Single Matrix (for mixed gate/up formats) ----
template <int T>
__global__ void __launch_bounds__(128) k_g4_moe_group_proj(
    int ng, int K, int M, size_t row_bytes,
    const uint64_t* __restrict__ ptrs,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ x_in, float* __restrict__ y_out) {
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 4 + warp;
  if (o >= M) return;

  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ptrs[g]) + static_cast<size_t>(o) * row_bytes;
  const int G = K >> 5;

  for (int c0 = c_beg; c0 < c_end; c0 += 8) {
    const int n = (c_end - c0 < 8) ? (c_end - c0) : 8;
    int rows[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) rows[i] = (i < n) ? cell_row[c0 + i] : 0;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int grp = lane; grp < G; grp += 32) {
      float wv[32];
      vx::kern::deq32<T>(wrow + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i >= n) break;
        const float4* xp = reinterpret_cast<const float4*>(
            x_in + static_cast<size_t>(rows[i]) * K + static_cast<size_t>(grp) * 32);
        float t = acc[i];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float4 xv = __ldg(xp + k);
          t = fmaf(wv[4 * k], xv.x, t);
          t = fmaf(wv[4 * k + 1], xv.y, t);
          t = fmaf(wv[4 * k + 2], xv.z, t);
          t = fmaf(wv[4 * k + 3], xv.w, t);
        }
        acc[i] = t;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i >= n) break;
      const float v = g4_warp_sum(acc[i]);
      if (lane == 0) y_out[static_cast<size_t>(c0 + i) * M + o] = v;
    }
  }
}

// ---- Universal GGML Grouped MoE Down Projection + Weighted Scatter ----
template <int T>
__global__ void __launch_bounds__(128) k_g4_moe_down(
    int ng, int exp_ff, int H, size_t down_rb, bool atomic_out,
    const uint64_t* __restrict__ ptrs_down,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const float* __restrict__ h_act,
    float* __restrict__ cell_out_opt, float* __restrict__ z_out) {
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 4 + warp;
  if (o >= H) return;

  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ptrs_down[g]) + static_cast<size_t>(o) * down_rb;
  const int G = exp_ff >> 5;

  for (int c0 = c_beg; c0 < c_end; c0 += 8) {
    const int n = (c_end - c0 < 8) ? (c_end - c0) : 8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int grp = lane; grp < G; grp += 32) {
      float wv[32];
      vx::kern::deq32<T>(wrow + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i >= n) break;
        const float4* xp = reinterpret_cast<const float4*>(
            h_act + static_cast<size_t>(c0 + i) * exp_ff + static_cast<size_t>(grp) * 32);
        float t = acc[i];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float4 xv = __ldg(xp + k);
          t = fmaf(wv[4 * k], xv.x, t);
          t = fmaf(wv[4 * k + 1], xv.y, t);
          t = fmaf(wv[4 * k + 2], xv.z, t);
          t = fmaf(wv[4 * k + 3], xv.w, t);
        }
        acc[i] = t;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i >= n) break;
      const float v = g4_warp_sum(acc[i]) * cell_w[c0 + i];
      if (lane == 0) {
        if (atomic_out) {
          atomicAdd(z_out + static_cast<size_t>(cell_row[c0 + i]) * H + o, v);
        } else if (cell_out_opt) {
          cell_out_opt[static_cast<size_t>(c0 + i) * H + o] = v;
        }
      }
    }
  }
}


// =================================================================================================
// Ampere+ (sm_80/sm_86/sm_89/sm_120a) Universal 30-GGML Grouped MoE Tensor Core Kernels
//   - mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (FP32 accumulation, 11.4-11.5 KiB SMEM!)
//   - Reuses dequantized weights across 32 tokens and activations across 64-128 output rows!
// =================================================================================================
template <int T>
__global__ void __launch_bounds__(128, 4) k_g4_moe_gate_up_geglu_tc_sm86(
    int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
    const uint64_t* __restrict__ ptrs_gate, const uint64_t* __restrict__ ptrs_up,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ e_in, float* __restrict__ h_act_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= exp_ff) return;

  __shared__ alignas(16) __half s_Wg[64][36];
  __shared__ alignas(16) __half s_Wu[64][36];
  __shared__ alignas(16) __half s_X[32][36];
  __shared__ int32_t s_rows[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;

  const uint8_t* wg_base = reinterpret_cast<const uint8_t*>(ptrs_gate[g]);
  const uint8_t* wu_base = reinterpret_cast<const uint8_t*>(ptrs_up[g]);
  const int w_loc = tid & 63;
  const bool w_is_up = (tid >= 64);
  const int w_row = m0 + w_loc;
  const uint8_t* w_row_ptr = (w_row < exp_ff)
                                 ? ((w_is_up ? wu_base : wg_base) + static_cast<size_t>(w_row) * (w_is_up ? up_rb : gate_rb))
                                 : nullptr;
  __half* s_w_dst = w_is_up ? s_Wu[w_loc] : s_Wg[w_loc];
  const int G = H >> 5;

  for (int c0 = c_beg; c0 < c_end; c0 += 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
    __syncthreads();

    float ag[4][4] = {{0.f}};
    float au[4][4] = {{0.f}};

    for (int grp = 0; grp < G; ++grp) {
      if (w_row_ptr != nullptr) {
        float wv[32];
        vx::kern::deq32<T>(w_row_ptr + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
        __half2* dst2 = reinterpret_cast<__half2*>(s_w_dst);
#pragma unroll
        for (int k = 0; k < 16; ++k) dst2[k] = __floats2half2_rn(wv[2 * k], wv[2 * k + 1]);
      } else {
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dst);
#pragma unroll
        for (int k = 0; k < 4; ++k) dst4[k] = make_uint4(0u, 0u, 0u, 0u);
      }

#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int u = tid + step * 128;
        const int tok = u >> 3;
        const int f4 = u & 7;
        __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
        if (tok < n_tok) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              e_in + static_cast<size_t>(s_rows[tok]) * H + static_cast<size_t>(grp) * 32u) + f4);
          xd2[0] = __floats2half2_rn(xv.x, xv.y);
          xd2[1] = __floats2half2_rn(xv.z, xv.w);
        } else {
          xd2[0] = __floats2half2_rn(0.f, 0.f);
          xd2[1] = __floats2half2_rn(0.f, 0.f);
        }
      }
      __syncthreads();

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        const int r0 = warp * 16 + grp_l;
        const int r1 = r0 + 8;
        const uint32_t* wg0 = reinterpret_cast<const uint32_t*>(&s_Wg[r0][k_off]);
        const uint32_t* wg1 = reinterpret_cast<const uint32_t*>(&s_Wg[r1][k_off]);
        const uint32_t ga0 = wg0[t_l], ga1 = wg1[t_l], ga2 = wg0[t_l + 4], ga3 = wg1[t_l + 4];
        const uint32_t* wu0 = reinterpret_cast<const uint32_t*>(&s_Wu[r0][k_off]);
        const uint32_t* wu1 = reinterpret_cast<const uint32_t*>(&s_Wu[r1][k_off]);
        const uint32_t ua0 = wu0[t_l], ua1 = wu1[t_l], ua2 = wu0[t_l + 4], ua3 = wu1[t_l + 4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint32_t* xb = reinterpret_cast<const uint32_t*>(&s_X[nt * 8 + grp_l][k_off]);
          const uint32_t b0 = xb[t_l], b1 = xb[t_l + 4];
          g4_mma_m16n8k16(ag[nt][0], ag[nt][1], ag[nt][2], ag[nt][3], ga0, ga1, ga2, ga3, b0, b1);
          g4_mma_m16n8k16(au[nt][0], au[nt][1], au[nt][2], au[nt][3], ua0, ua1, ua2, ua3, b0, b1);
        }
      }
      __syncthreads();
    }

    const int out_r0 = m0 + warp * 16 + grp_l;
    const int out_r1 = out_r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + 2 * t_l;
      const int col1 = col0 + 1;
      if (out_r0 < exp_ff) {
        if (col0 < n_tok) h_act_out[static_cast<size_t>(c0 + col0) * exp_ff + out_r0] = g4_gelu_tanh(ag[nt][0]) * au[nt][0];
        if (col1 < n_tok) h_act_out[static_cast<size_t>(c0 + col1) * exp_ff + out_r0] = g4_gelu_tanh(ag[nt][1]) * au[nt][1];
      }
      if (out_r1 < exp_ff) {
        if (col0 < n_tok) h_act_out[static_cast<size_t>(c0 + col0) * exp_ff + out_r1] = g4_gelu_tanh(ag[nt][2]) * au[nt][2];
        if (col1 < n_tok) h_act_out[static_cast<size_t>(c0 + col1) * exp_ff + out_r1] = g4_gelu_tanh(ag[nt][3]) * au[nt][3];
      }
    }
  }
#else
  (void)ng; (void)H; (void)exp_ff; (void)gate_rb; (void)up_rb;
  (void)ptrs_gate; (void)ptrs_up; (void)starts; (void)cell_row; (void)e_in; (void)h_act_out;
#endif
}

template <int T>
__global__ void __launch_bounds__(128, 4) k_g4_moe_group_proj_tc_sm86(
    int ng, int K, int M, size_t row_bytes,
    const uint64_t* __restrict__ ptrs,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ x_in, float* __restrict__ y_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 128;
  if (m0 >= M) return;

  __shared__ alignas(16) __half s_W[128][36];
  __shared__ alignas(16) __half s_X[32][36];
  __shared__ int32_t s_rows[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;

  const int w_row = m0 + tid;
  const uint8_t* w_row_ptr = (w_row < M)
                                 ? (reinterpret_cast<const uint8_t*>(ptrs[g]) + static_cast<size_t>(w_row) * row_bytes)
                                 : nullptr;
  const int G = K >> 5;

  for (int c0 = c_beg; c0 < c_end; c0 += 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
    __syncthreads();

    float acc[2][4][4] = {{{0.f}}};
    for (int grp = 0; grp < G; ++grp) {
      if (w_row_ptr != nullptr) {
        float wv[32];
        vx::kern::deq32<T>(w_row_ptr + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
        __half2* dst2 = reinterpret_cast<__half2*>(s_W[tid]);
#pragma unroll
        for (int k = 0; k < 16; ++k) dst2[k] = __floats2half2_rn(wv[2 * k], wv[2 * k + 1]);
      } else {
        uint4* dst4 = reinterpret_cast<uint4*>(s_W[tid]);
#pragma unroll
        for (int k = 0; k < 4; ++k) dst4[k] = make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int u = tid + step * 128;
        const int tok = u >> 3;
        const int f4 = u & 7;
        __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
        if (tok < n_tok) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              x_in + static_cast<size_t>(s_rows[tok]) * K + static_cast<size_t>(grp) * 32u) + f4);
          xd2[0] = __floats2half2_rn(xv.x, xv.y);
          xd2[1] = __floats2half2_rn(xv.z, xv.w);
        } else {
          xd2[0] = __floats2half2_rn(0.f, 0.f);
          xd2[1] = __floats2half2_rn(0.f, 0.f);
        }
      }
      __syncthreads();

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        uint32_t wa[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int r0 = warp * 32 + mi * 16 + grp_l;
          const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_W[r0][k_off]);
          const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&s_W[r0 + 8][k_off]);
          wa[mi][0] = p0[t_l]; wa[mi][1] = p1[t_l]; wa[mi][2] = p0[t_l + 4]; wa[mi][3] = p1[t_l + 4];
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint32_t* xb = reinterpret_cast<const uint32_t*>(&s_X[nt * 8 + grp_l][k_off]);
          const uint32_t b0 = xb[t_l], b1 = xb[t_l + 4];
          g4_mma_m16n8k16(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3], wa[0][0], wa[0][1], wa[0][2], wa[0][3], b0, b1);
          g4_mma_m16n8k16(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3], wa[1][0], wa[1][1], wa[1][2], wa[1][3], b0, b1);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int out_r0 = m0 + warp * 32 + mi * 16 + grp_l;
      const int out_r1 = out_r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = nt * 8 + 2 * t_l;
        const int col1 = col0 + 1;
        if (out_r0 < M) {
          if (col0 < n_tok) y_out[static_cast<size_t>(c0 + col0) * M + out_r0] = acc[mi][nt][0];
          if (col1 < n_tok) y_out[static_cast<size_t>(c0 + col1) * M + out_r0] = acc[mi][nt][1];
        }
        if (out_r1 < M) {
          if (col0 < n_tok) y_out[static_cast<size_t>(c0 + col0) * M + out_r1] = acc[mi][nt][2];
          if (col1 < n_tok) y_out[static_cast<size_t>(c0 + col1) * M + out_r1] = acc[mi][nt][3];
        }
      }
    }
  }
#else
  (void)ng; (void)K; (void)M; (void)row_bytes; (void)ptrs; (void)starts; (void)cell_row; (void)x_in; (void)y_out;
#endif
}

template <int T>
__global__ void __launch_bounds__(128, 4) k_g4_moe_down_tc_sm86(
    int ng, int exp_ff, int H, size_t down_rb,
    const uint64_t* __restrict__ ptrs_down,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const float* __restrict__ h_act, float* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 128;
  if (m0 >= H) return;

  __shared__ alignas(16) __half s_W[128][36];
  __shared__ alignas(16) __half s_X[32][36];
  __shared__ int32_t s_rows[32];
  __shared__ float s_w[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;

  const int w_row = m0 + tid;
  const uint8_t* w_row_ptr = (w_row < H)
                                 ? (reinterpret_cast<const uint8_t*>(ptrs_down[g]) + static_cast<size_t>(w_row) * down_rb)
                                 : nullptr;
  const int G = exp_ff >> 5;

  for (int c0 = c_beg; c0 < c_end; c0 += 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) {
      s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
      s_w[tid] = (tid < n_tok) ? cell_w[c0 + tid] : 0.0f;
    }
    __syncthreads();

    float acc[2][4][4] = {{{0.f}}};
    for (int grp = 0; grp < G; ++grp) {
      if (w_row_ptr != nullptr) {
        float wv[32];
        vx::kern::deq32<T>(w_row_ptr + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
        __half2* dst2 = reinterpret_cast<__half2*>(s_W[tid]);
#pragma unroll
        for (int k = 0; k < 16; ++k) dst2[k] = __floats2half2_rn(wv[2 * k], wv[2 * k + 1]);
      } else {
        uint4* dst4 = reinterpret_cast<uint4*>(s_W[tid]);
#pragma unroll
        for (int k = 0; k < 4; ++k) dst4[k] = make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int u = tid + step * 128;
        const int tok = u >> 3;
        const int f4 = u & 7;
        __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
        if (tok < n_tok) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              h_act + static_cast<size_t>(c0 + tok) * exp_ff + static_cast<size_t>(grp) * 32u) + f4);
          xd2[0] = __floats2half2_rn(xv.x, xv.y);
          xd2[1] = __floats2half2_rn(xv.z, xv.w);
        } else {
          xd2[0] = __floats2half2_rn(0.f, 0.f);
          xd2[1] = __floats2half2_rn(0.f, 0.f);
        }
      }
      __syncthreads();

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        uint32_t wa[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int r0 = warp * 32 + mi * 16 + grp_l;
          const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_W[r0][k_off]);
          const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&s_W[r0 + 8][k_off]);
          wa[mi][0] = p0[t_l]; wa[mi][1] = p1[t_l]; wa[mi][2] = p0[t_l + 4]; wa[mi][3] = p1[t_l + 4];
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint32_t* xb = reinterpret_cast<const uint32_t*>(&s_X[nt * 8 + grp_l][k_off]);
          const uint32_t b0 = xb[t_l], b1 = xb[t_l + 4];
          g4_mma_m16n8k16(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3], wa[0][0], wa[0][1], wa[0][2], wa[0][3], b0, b1);
          g4_mma_m16n8k16(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3], wa[1][0], wa[1][1], wa[1][2], wa[1][3], b0, b1);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int out_r0 = m0 + warp * 32 + mi * 16 + grp_l;
      const int out_r1 = out_r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = nt * 8 + 2 * t_l;
        const int col1 = col0 + 1;
        if (out_r0 < H) {
          if (col0 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col0]) * H + out_r0, acc[mi][nt][0] * s_w[col0]);
          if (col1 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col1]) * H + out_r0, acc[mi][nt][1] * s_w[col1]);
        }
        if (out_r1 < H) {
          if (col0 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col0]) * H + out_r1, acc[mi][nt][2] * s_w[col0]);
          if (col1 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col1]) * H + out_r1, acc[mi][nt][3] * s_w[col1]);
        }
      }
    }
  }
#else
  (void)ng; (void)exp_ff; (void)H; (void)down_rb; (void)ptrs_down;
  (void)starts; (void)cell_row; (void)cell_w; (void)h_act; (void)z_out;
#endif
}

// ---- Coalesced 8-Lane-Per-Row Q4_K Tensor Core MoE Gate+Up+GeGLU (BM=64, BN=32, BK=64, 21.4 KiB SMEM) ----
__global__ void __launch_bounds__(128, 3) k_g4_moe_gate_up_geglu_q4_k_tc_sm86(
    int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
    const uint64_t* __restrict__ ptrs_gate, const uint64_t* __restrict__ ptrs_up,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ e_in, float* __restrict__ h_act_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= exp_ff) return;

  __shared__ alignas(16) __half s_Wg[64][68];
  __shared__ alignas(16) __half s_Wu[64][68];
  __shared__ alignas(16) __half s_X[32][68];
  __shared__ int32_t s_rows[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;
  const int kl = tid & 7;
  const int r_in_pass = tid >> 3;
  const int lane_grp_base = lane & ~7;

  const uint8_t* g_base = reinterpret_cast<const uint8_t*>(ptrs_gate[g]);
  const uint8_t* u_base = reinterpret_cast<const uint8_t*>(ptrs_up[g]);
  const int n_blks = H >> 8;
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
    __syncthreads();

    float acc_g[4][4] = {{0.f}};
    float acc_u[4][4] = {{0.f}};

    for (int blk = 0; blk < n_blks; ++blk) {
#pragma unroll 1
      for (int ch = 0; ch < 4; ++ch) {
        const int sub_lo = ch * 2;
        const int sub_hi = sub_lo + 1;
        const int q_off = 4 + ch * 8;
        // Load 64 rows x 64 cols of Gate & Up Q4_K (8 lanes/row, 100% coalesced 32B sectors!)
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
          const int r_loc = pass * 16 + r_in_pass;
          const int w_row = m0 + r_loc;
          const bool valid = (w_row < exp_ff);

          const uint32_t* pg = valid
              ? reinterpret_cast<const uint32_t*>(g_base + static_cast<size_t>(w_row) * gate_rb + static_cast<size_t>(blk) * 144u)
              : nullptr;
          const uint32_t hg = (valid && kl < 4) ? __ldg(pg + kl) : 0u;
          const uint32_t wg0 = __shfl_sync(0xFFFFFFFFu, hg, lane_grp_base + 0);
          const uint32_t scg[3] = {
              __shfl_sync(0xFFFFFFFFu, hg, lane_grp_base + 1),
              __shfl_sync(0xFFFFFFFFu, hg, lane_grp_base + 2),
              __shfl_sync(0xFFFFFFFFu, hg, lane_grp_base + 3)};
          const float dg_base = vx::kern::f16f(wg0 & 0xffffu);
          const float mg_base = vx::kern::f16f(wg0 >> 16);
          uint32_t sg0, mg0, sg1, mg1;
          vx::kern::scale_min_k4(sub_lo, scg, sg0, mg0);
          vx::kern::scale_min_k4(sub_hi, scg, sg1, mg1);
          const float dg0 = dg_base * static_cast<float>(sg0), mng0 = mg_base * static_cast<float>(mg0);
          const float dg1 = dg_base * static_cast<float>(sg1), mng1 = mg_base * static_cast<float>(mg1);
          const uint32_t vg = valid ? __ldg(pg + q_off + kl) : 0u;

          __half2* dgl = reinterpret_cast<__half2*>(&s_Wg[r_loc][kl * 4]);
          dgl[0] = __floats2half2_rn(fmaf(static_cast<float>(vg & 0xfu), dg0, -mng0),
                                     fmaf(static_cast<float>((vg >> 8) & 0xfu), dg0, -mng0));
          dgl[1] = __floats2half2_rn(fmaf(static_cast<float>((vg >> 16) & 0xfu), dg0, -mng0),
                                     fmaf(static_cast<float>((vg >> 24) & 0xfu), dg0, -mng0));
          __half2* dgh = reinterpret_cast<__half2*>(&s_Wg[r_loc][32 + kl * 4]);
          dgh[0] = __floats2half2_rn(fmaf(static_cast<float>((vg >> 4) & 0xfu), dg1, -mng1),
                                     fmaf(static_cast<float>((vg >> 12) & 0xfu), dg1, -mng1));
          dgh[1] = __floats2half2_rn(fmaf(static_cast<float>((vg >> 20) & 0xfu), dg1, -mng1),
                                     fmaf(static_cast<float>((vg >> 28) & 0xfu), dg1, -mng1));

          const uint32_t* pu = valid
              ? reinterpret_cast<const uint32_t*>(u_base + static_cast<size_t>(w_row) * up_rb + static_cast<size_t>(blk) * 144u)
              : nullptr;
          const uint32_t hu = (valid && kl < 4) ? __ldg(pu + kl) : 0u;
          const uint32_t wu0 = __shfl_sync(0xFFFFFFFFu, hu, lane_grp_base + 0);
          const uint32_t scu[3] = {
              __shfl_sync(0xFFFFFFFFu, hu, lane_grp_base + 1),
              __shfl_sync(0xFFFFFFFFu, hu, lane_grp_base + 2),
              __shfl_sync(0xFFFFFFFFu, hu, lane_grp_base + 3)};
          const float du_base = vx::kern::f16f(wu0 & 0xffffu);
          const float mu_base = vx::kern::f16f(wu0 >> 16);
          uint32_t su0, mu0, su1, mu1;
          vx::kern::scale_min_k4(sub_lo, scu, su0, mu0);
          vx::kern::scale_min_k4(sub_hi, scu, su1, mu1);
          const float du0 = du_base * static_cast<float>(su0), mnu0 = mu_base * static_cast<float>(mu0);
          const float du1 = du_base * static_cast<float>(su1), mnu1 = mu_base * static_cast<float>(mu1);
          const uint32_t vu = valid ? __ldg(pu + q_off + kl) : 0u;

          __half2* dul = reinterpret_cast<__half2*>(&s_Wu[r_loc][kl * 4]);
          dul[0] = __floats2half2_rn(fmaf(static_cast<float>(vu & 0xfu), du0, -mnu0),
                                     fmaf(static_cast<float>((vu >> 8) & 0xfu), du0, -mnu0));
          dul[1] = __floats2half2_rn(fmaf(static_cast<float>((vu >> 16) & 0xfu), du0, -mnu0),
                                     fmaf(static_cast<float>((vu >> 24) & 0xfu), du0, -mnu0));
          __half2* duh = reinterpret_cast<__half2*>(&s_Wu[r_loc][32 + kl * 4]);
          duh[0] = __floats2half2_rn(fmaf(static_cast<float>((vu >> 4) & 0xfu), du1, -mnu1),
                                     fmaf(static_cast<float>((vu >> 12) & 0xfu), du1, -mnu1));
          duh[1] = __floats2half2_rn(fmaf(static_cast<float>((vu >> 20) & 0xfu), du1, -mnu1),
                                     fmaf(static_cast<float>((vu >> 28) & 0xfu), du1, -mnu1));
        }

        // Coalesced X load into s_X[32][64]
        const size_t k_base = static_cast<size_t>(blk) * 256u + static_cast<size_t>(ch) * 64u;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int u = tid + step * 128;
          const int tok = u >> 4;
          const int f4 = u & 15;
          __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
          if (tok < n_tok) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                e_in + static_cast<size_t>(s_rows[tok]) * H + k_base) + f4);
            xd2[0] = __floats2half2_rn(xv.x, xv.y);
            xd2[1] = __floats2half2_rn(xv.z, xv.w);
          } else {
            xd2[0] = __floats2half2_rn(0.f, 0.f);
            xd2[1] = __floats2half2_rn(0.f, 0.f);
          }
        }
        __syncthreads();

        // 4 MMA K-steps over BK=64
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int k_off = ks * 16;
          const int r0 = warp * 16 + grp_l;
          const uint32_t* pg0 = reinterpret_cast<const uint32_t*>(&s_Wg[r0][k_off]);
          const uint32_t* pg1 = reinterpret_cast<const uint32_t*>(&s_Wg[r0 + 8][k_off]);
          const uint32_t ga0 = pg0[t_l], ga1 = pg1[t_l], ga2 = pg0[t_l + 4], ga3 = pg1[t_l + 4];
          const uint32_t* pu0 = reinterpret_cast<const uint32_t*>(&s_Wu[r0][k_off]);
          const uint32_t* pu1 = reinterpret_cast<const uint32_t*>(&s_Wu[r0 + 8][k_off]);
          const uint32_t ua0 = pu0[t_l], ua1 = pu1[t_l], ua2 = pu0[t_l + 4], ua3 = pu1[t_l + 4];
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t* xb = reinterpret_cast<const uint32_t*>(&s_X[nt * 8 + grp_l][k_off]);
            const uint32_t b0 = xb[t_l], b1 = xb[t_l + 4];
            g4_mma_m16n8k16(acc_g[nt][0], acc_g[nt][1], acc_g[nt][2], acc_g[nt][3], ga0, ga1, ga2, ga3, b0, b1);
            g4_mma_m16n8k16(acc_u[nt][0], acc_u[nt][1], acc_u[nt][2], acc_u[nt][3], ua0, ua1, ua2, ua3, b0, b1);
          }
        }
        __syncthreads();
      }
    }

    const int out_r0 = m0 + warp * 16 + grp_l;
    const int out_r1 = out_r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + 2 * t_l;
      const int col1 = col0 + 1;
      if (out_r0 < exp_ff) {
        if (col0 < n_tok) h_act_out[static_cast<size_t>(c0 + col0) * exp_ff + out_r0] = g4_gelu_tanh(acc_g[nt][0]) * acc_u[nt][0];
        if (col1 < n_tok) h_act_out[static_cast<size_t>(c0 + col1) * exp_ff + out_r0] = g4_gelu_tanh(acc_g[nt][1]) * acc_u[nt][1];
      }
      if (out_r1 < exp_ff) {
        if (col0 < n_tok) h_act_out[static_cast<size_t>(c0 + col0) * exp_ff + out_r1] = g4_gelu_tanh(acc_g[nt][2]) * acc_u[nt][2];
        if (col1 < n_tok) h_act_out[static_cast<size_t>(c0 + col1) * exp_ff + out_r1] = g4_gelu_tanh(acc_g[nt][3]) * acc_u[nt][3];
      }
    }
  }
#else
  (void)ng; (void)H; (void)exp_ff; (void)gate_rb; (void)up_rb;
  (void)ptrs_gate; (void)ptrs_up; (void)starts; (void)cell_row; (void)e_in; (void)h_act_out;
#endif
}

// ---- Coalesced 4-Lane-Per-Row Q5_1 Tensor Core MoE Down (BM=64, BN=32, BK=32, 7.0 KiB SMEM) ----
__global__ void __launch_bounds__(128, 6) k_g4_moe_down_q5_1_tc_sm86(
    int ng, int exp_ff, int H, size_t down_rb,
    const uint64_t* __restrict__ ptrs_down,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const float* __restrict__ h_act, float* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= H) return;

  __shared__ alignas(16) __half s_W[64][36];
  __shared__ alignas(16) __half s_X[32][36];
  __shared__ int32_t s_rows[32];
  __shared__ float s_w[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;
  const int kl = tid & 3;
  const int r_in_pass = tid >> 2;
  const int lane_grp_base = lane & ~3;

  const uint8_t* d_base = reinterpret_cast<const uint8_t*>(ptrs_down[g]);
  const int G = exp_ff >> 5;
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) {
      s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
      s_w[tid] = (tid < n_tok) ? cell_w[c0 + tid] : 0.0f;
    }
    __syncthreads();

    float acc[4][4] = {{0.f}};
    for (int grp = 0; grp < G; ++grp) {
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int r_loc = pass * 32 + r_in_pass;
        const int w_row = m0 + r_loc;
        const bool valid = (w_row < H);
        const uint32_t* p = valid
            ? reinterpret_cast<const uint32_t*>(d_base + static_cast<size_t>(w_row) * down_rb + static_cast<size_t>(grp) * 24u)
            : nullptr;
        const uint32_t w0_l = (valid && kl == 0) ? __ldg(p + 0) : 0u;
        const uint32_t qh_l = (valid && kl == 1) ? __ldg(p + 1) : 0u;
        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, w0_l, lane_grp_base + 0);
        const uint32_t qh = __shfl_sync(0xFFFFFFFFu, qh_l, lane_grp_base + 1);
        const float d = vx::kern::f16f(w0 & 0xffffu);
        const float m = vx::kern::f16f(w0 >> 16);
        const uint32_t qs = valid ? __ldg(p + 2 + kl) : 0u;

        const int j0 = kl * 4;
        const uint32_t b0 = qs & 0xffu, b1 = (qs >> 8) & 0xffu, b2 = (qs >> 16) & 0xffu, b3 = (qs >> 24) & 0xffu;
        __half2* dlo = reinterpret_cast<__half2*>(&s_W[r_loc][j0]);
        dlo[0] = __floats2half2_rn(
            fmaf(static_cast<float>((b0 & 0xfu) | (((qh >> (j0 + 0)) & 1u) << 4)), d, m),
            fmaf(static_cast<float>((b1 & 0xfu) | (((qh >> (j0 + 1)) & 1u) << 4)), d, m));
        dlo[1] = __floats2half2_rn(
            fmaf(static_cast<float>((b2 & 0xfu) | (((qh >> (j0 + 2)) & 1u) << 4)), d, m),
            fmaf(static_cast<float>((b3 & 0xfu) | (((qh >> (j0 + 3)) & 1u) << 4)), d, m));
        __half2* dhi = reinterpret_cast<__half2*>(&s_W[r_loc][16 + j0]);
        dhi[0] = __floats2half2_rn(
            fmaf(static_cast<float>((b0 >> 4) | (((qh >> (j0 + 16)) & 1u) << 4)), d, m),
            fmaf(static_cast<float>((b1 >> 4) | (((qh >> (j0 + 17)) & 1u) << 4)), d, m));
        dhi[1] = __floats2half2_rn(
            fmaf(static_cast<float>((b2 >> 4) | (((qh >> (j0 + 18)) & 1u) << 4)), d, m),
            fmaf(static_cast<float>((b3 >> 4) | (((qh >> (j0 + 19)) & 1u) << 4)), d, m));
      }

#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int u = tid + step * 128;
        const int tok = u >> 3;
        const int f4 = u & 7;
        __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
        if (tok < n_tok) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              h_act + static_cast<size_t>(c0 + tok) * exp_ff + static_cast<size_t>(grp) * 32u) + f4);
          xd2[0] = __floats2half2_rn(xv.x, xv.y);
          xd2[1] = __floats2half2_rn(xv.z, xv.w);
        } else {
          xd2[0] = __floats2half2_rn(0.f, 0.f);
          xd2[1] = __floats2half2_rn(0.f, 0.f);
        }
      }
      __syncthreads();

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        const int r0 = warp * 16 + grp_l;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_W[r0][k_off]);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&s_W[r0 + 8][k_off]);
        const uint32_t a0 = p0[t_l], a1 = p1[t_l], a2 = p0[t_l + 4], a3 = p1[t_l + 4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint32_t* xb = reinterpret_cast<const uint32_t*>(&s_X[nt * 8 + grp_l][k_off]);
          g4_mma_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, xb[t_l], xb[t_l + 4]);
        }
      }
      __syncthreads();
    }

    const int out_r0 = m0 + warp * 16 + grp_l;
    const int out_r1 = out_r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + 2 * t_l;
      const int col1 = col0 + 1;
      if (out_r0 < H) {
        if (col0 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col0]) * H + out_r0, acc[nt][0] * s_w[col0]);
        if (col1 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col1]) * H + out_r0, acc[nt][1] * s_w[col1]);
      }
      if (out_r1 < H) {
        if (col0 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col0]) * H + out_r1, acc[nt][2] * s_w[col0]);
        if (col1 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col1]) * H + out_r1, acc[nt][3] * s_w[col1]);
      }
    }
  }
#else
  (void)ng; (void)exp_ff; (void)H; (void)down_rb; (void)ptrs_down;
  (void)starts; (void)cell_row; (void)cell_w; (void)h_act; (void)z_out;
#endif
}

// =================================================================================================
// Volta sm_70 Native HMMA.884 Tensor Core Kernels (`mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`)
//   - 4 quadpairs/warp cover all 32 token columns in parallel; 2 M-subtiles of 8 -> 16 rows/warp = 64x32 CTA tile!
//   - Zero register spills (16-32 float accumulators/thread) and compact SMEM (<= 21.4 KiB -> 3-4 CTAs/SM on V100!).
// =================================================================================================
__global__ void __launch_bounds__(128, 4) k_g4_gemm_q8_0_tc_sm70(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const float* __restrict__ X, float* __restrict__ Y,
    int R, int M, int K, int ld_x, int ld_y, bool add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= M) return;

  __shared__ alignas(16) __half s_W[64][68];
  __shared__ alignas(16) __half s_X[32][68];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int hi = lane >> 4;
  const int jj = (lane & 3) + 4 * hi;
  const int crow = (lane & 1) + 4 * hi;
  const int ccol = lane & 2;
  const int kl = tid & 7;
  const int r_in_pass = tid >> 3;
  const int lane_grp_base = lane & ~7;

  float acc[2][8] = {{0.f}};
  const int GP = K >> 6;
  for (int gp = 0; gp < GP; ++gp) {
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int r_loc = pass * 16 + r_in_pass;
      const int g_row = m0 + r_loc;
      const bool valid = (g_row < M);
      const uint32_t* wp = valid
          ? reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(g_row) * row_bytes + static_cast<size_t>(gp) * 68u)
          : nullptr;
      const uint32_t a = valid ? __ldg(wp + kl) : 0u;
      const uint32_t a_next = __shfl_down_sync(0xFFFFFFFFu, a, 1);
      const uint32_t u8 = (valid && kl == 7) ? __ldg(wp + 8) : 0u;
      const uint32_t hi_w = (kl == 7) ? u8 : a_next;
      const uint32_t q0 = __funnelshift_r(a, hi_w, 16);
      const uint32_t d0_u = __shfl_sync(0xFFFFFFFFu, a, lane_grp_base) & 0xFFFFu;
      const uint32_t d1_u = __shfl_sync(0xFFFFFFFFu, u8, lane_grp_base + 7) >> 16;
      const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(d0_u)));
      const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(d1_u)));
      const uint32_t q1 = valid ? __ldg(wp + 9 + kl) : 0u;

      __half2* dst0 = reinterpret_cast<__half2*>(&s_W[r_loc][kl * 4]);
      dst0[0] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(q0 & 0xFFu)) * d0,
                                  static_cast<float>(static_cast<int8_t>((q0 >> 8) & 0xFFu)) * d0);
      dst0[1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((q0 >> 16) & 0xFFu)) * d0,
                                  static_cast<float>(static_cast<int8_t>((q0 >> 24) & 0xFFu)) * d0);
      __half2* dst1 = reinterpret_cast<__half2*>(&s_W[r_loc][32 + kl * 4]);
      dst1[0] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(q1 & 0xFFu)) * d1,
                                  static_cast<float>(static_cast<int8_t>((q1 >> 8) & 0xFFu)) * d1);
      dst1[1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((q1 >> 16) & 0xFFu)) * d1,
                                  static_cast<float>(static_cast<int8_t>((q1 >> 24) & 0xFFu)) * d1);
    }
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int u = tid + step * 128;
      const int tok = u >> 4;
      const int f4 = u & 15;
      __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
      if (tok < R) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(
            X + static_cast<size_t>(tok) * ld_x + static_cast<size_t>(gp) * 64u) + f4);
        xd2[0] = __floats2half2_rn(xv.x, xv.y);
        xd2[1] = __floats2half2_rn(xv.z, xv.w);
      } else {
        xd2[0] = __floats2half2_rn(0.f, 0.f);
        xd2[1] = __floats2half2_rn(0.f, 0.f);
      }
    }
    __syncthreads();

    const int wr0 = warp * 16 + jj;
    const int xr = qp * 8 + jj;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      const int k_off = ks * 4;
      const uint2 xb = *reinterpret_cast<const uint2*>(&s_X[xr][k_off]);
      const uint2 wa0 = *reinterpret_cast<const uint2*>(&s_W[wr0][k_off]);
      const uint2 wa1 = *reinterpret_cast<const uint2*>(&s_W[wr0 + 8][k_off]);
      g4_mma_m8n8k4_sm70(acc[0], wa0, xb);
      g4_mma_m8n8k4_sm70(acc[1], wa1, xb);
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int out_r = m0 + warp * 16 + mi * 8 + crow + 2 * ((e >> 1) & 1);
      const int col = qp * 8 + ccol + (e & 1) + 4 * (e >> 2);
      if (out_r < M && col < R) {
        float* p = Y + static_cast<size_t>(col) * ld_y + out_r;
        *p = add_to_y ? (*p + acc[mi][e]) : acc[mi][e];
      }
    }
  }
#else
  (void)W; (void)row_bytes; (void)X; (void)Y; (void)R; (void)M; (void)K; (void)ld_x; (void)ld_y; (void)add_to_y;
#endif
}

template <int T>
__global__ void __launch_bounds__(128, 3) k_g4_moe_gate_up_geglu_tc_sm70(
    int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
    const uint64_t* __restrict__ ptrs_gate, const uint64_t* __restrict__ ptrs_up,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ e_in, float* __restrict__ h_act_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= exp_ff) return;

  __shared__ alignas(16) __half s_Wg[64][36];
  __shared__ alignas(16) __half s_Wu[64][36];
  __shared__ alignas(16) __half s_X[32][36];
  __shared__ int32_t s_rows[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int hi = lane >> 4;
  const int jj = (lane & 3) + 4 * hi;
  const int crow = (lane & 1) + 4 * hi;
  const int ccol = lane & 2;

  const uint8_t* wg_base = reinterpret_cast<const uint8_t*>(ptrs_gate[g]);
  const uint8_t* wu_base = reinterpret_cast<const uint8_t*>(ptrs_up[g]);
  const int w_loc = tid & 63;
  const bool w_is_up = (tid >= 64);
  const int w_row = m0 + w_loc;
  const uint8_t* w_row_ptr = (w_row < exp_ff)
                                 ? ((w_is_up ? wu_base : wg_base) + static_cast<size_t>(w_row) * (w_is_up ? up_rb : gate_rb))
                                 : nullptr;
  __half* s_w_dst = w_is_up ? s_Wu[w_loc] : s_Wg[w_loc];
  const int G = H >> 5;

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
    __syncthreads();

    float ag[2][8] = {{0.f}};
    float au[2][8] = {{0.f}};

    for (int grp = 0; grp < G; ++grp) {
      if (w_row_ptr != nullptr) {
        float wv[32];
        vx::kern::deq32<T>(w_row_ptr + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
        __half2* dst2 = reinterpret_cast<__half2*>(s_w_dst);
#pragma unroll
        for (int k = 0; k < 16; ++k) dst2[k] = __floats2half2_rn(wv[2 * k], wv[2 * k + 1]);
      } else {
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dst);
#pragma unroll
        for (int k = 0; k < 4; ++k) dst4[k] = make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int u = tid + step * 128;
        const int tok = u >> 3;
        const int f4 = u & 7;
        __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
        if (tok < n_tok) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              e_in + static_cast<size_t>(s_rows[tok]) * H + static_cast<size_t>(grp) * 32u) + f4);
          xd2[0] = __floats2half2_rn(xv.x, xv.y);
          xd2[1] = __floats2half2_rn(xv.z, xv.w);
        } else {
          xd2[0] = __floats2half2_rn(0.f, 0.f);
          xd2[1] = __floats2half2_rn(0.f, 0.f);
        }
      }
      __syncthreads();

      const int wr0 = warp * 16 + jj;
      const int xr = qp * 8 + jj;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int k_off = ks * 4;
        const uint2 xb = *reinterpret_cast<const uint2*>(&s_X[xr][k_off]);
        g4_mma_m8n8k4_sm70(ag[0], *reinterpret_cast<const uint2*>(&s_Wg[wr0][k_off]), xb);
        g4_mma_m8n8k4_sm70(ag[1], *reinterpret_cast<const uint2*>(&s_Wg[wr0 + 8][k_off]), xb);
        g4_mma_m8n8k4_sm70(au[0], *reinterpret_cast<const uint2*>(&s_Wu[wr0][k_off]), xb);
        g4_mma_m8n8k4_sm70(au[1], *reinterpret_cast<const uint2*>(&s_Wu[wr0 + 8][k_off]), xb);
      }
      __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int out_r = m0 + warp * 16 + mi * 8 + crow + 2 * ((e >> 1) & 1);
        const int col = qp * 8 + ccol + (e & 1) + 4 * (e >> 2);
        if (out_r < exp_ff && col < n_tok) {
          h_act_out[static_cast<size_t>(c0 + col) * exp_ff + out_r] = g4_gelu_tanh(ag[mi][e]) * au[mi][e];
        }
      }
    }
  }
#else
  (void)ng; (void)H; (void)exp_ff; (void)gate_rb; (void)up_rb;
  (void)ptrs_gate; (void)ptrs_up; (void)starts; (void)cell_row; (void)e_in; (void)h_act_out;
#endif
}

template <int T>
__global__ void __launch_bounds__(128, 4) k_g4_moe_group_proj_tc_sm70(
    int ng, int K, int M, size_t row_bytes,
    const uint64_t* __restrict__ ptrs,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ x_in, float* __restrict__ y_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= M) return;

  __shared__ alignas(16) __half s_W[64][36];
  __shared__ alignas(16) __half s_X[32][36];
  __shared__ int32_t s_rows[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int hi = lane >> 4;
  const int jj = (lane & 3) + 4 * hi;
  const int crow = (lane & 1) + 4 * hi;
  const int ccol = lane & 2;

  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(ptrs[g]);
  const int G = K >> 5;

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
    __syncthreads();

    float acc[2][8] = {{0.f}};
    for (int grp = 0; grp < G; ++grp) {
      if (tid < 64) {
        const int w_row = m0 + tid;
        if (w_row < M) {
          float wv[32];
          vx::kern::deq32<T>(w_base + static_cast<size_t>(w_row) * row_bytes + static_cast<size_t>(grp / GPB) * BB,
                             grp % GPB, wv);
          __half2* dst2 = reinterpret_cast<__half2*>(s_W[tid]);
#pragma unroll
          for (int k = 0; k < 16; ++k) dst2[k] = __floats2half2_rn(wv[2 * k], wv[2 * k + 1]);
        } else {
          uint4* dst4 = reinterpret_cast<uint4*>(s_W[tid]);
#pragma unroll
          for (int k = 0; k < 4; ++k) dst4[k] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int u = tid + step * 128;
        const int tok = u >> 3;
        const int f4 = u & 7;
        __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
        if (tok < n_tok) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              x_in + static_cast<size_t>(s_rows[tok]) * K + static_cast<size_t>(grp) * 32u) + f4);
          xd2[0] = __floats2half2_rn(xv.x, xv.y);
          xd2[1] = __floats2half2_rn(xv.z, xv.w);
        } else {
          xd2[0] = __floats2half2_rn(0.f, 0.f);
          xd2[1] = __floats2half2_rn(0.f, 0.f);
        }
      }
      __syncthreads();

      const int wr0 = warp * 16 + jj;
      const int xr = qp * 8 + jj;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int k_off = ks * 4;
        const uint2 xb = *reinterpret_cast<const uint2*>(&s_X[xr][k_off]);
        g4_mma_m8n8k4_sm70(acc[0], *reinterpret_cast<const uint2*>(&s_W[wr0][k_off]), xb);
        g4_mma_m8n8k4_sm70(acc[1], *reinterpret_cast<const uint2*>(&s_W[wr0 + 8][k_off]), xb);
      }
      __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int out_r = m0 + warp * 16 + mi * 8 + crow + 2 * ((e >> 1) & 1);
        const int col = qp * 8 + ccol + (e & 1) + 4 * (e >> 2);
        if (out_r < M && col < n_tok) {
          y_out[static_cast<size_t>(c0 + col) * M + out_r] = acc[mi][e];
        }
      }
    }
  }
#else
  (void)ng; (void)K; (void)M; (void)row_bytes; (void)ptrs; (void)starts; (void)cell_row; (void)x_in; (void)y_out;
#endif
}

template <int T>
__global__ void __launch_bounds__(128, 4) k_g4_moe_down_tc_sm70(
    int ng, int exp_ff, int H, size_t down_rb,
    const uint64_t* __restrict__ ptrs_down,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const float* __restrict__ h_act, float* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= H) return;

  __shared__ alignas(16) __half s_W[64][36];
  __shared__ alignas(16) __half s_X[32][36];
  __shared__ int32_t s_rows[32];
  __shared__ float s_w[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int hi = lane >> 4;
  const int jj = (lane & 3) + 4 * hi;
  const int crow = (lane & 1) + 4 * hi;
  const int ccol = lane & 2;

  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(ptrs_down[g]);
  const int G = exp_ff >> 5;

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) {
      s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
      s_w[tid] = (tid < n_tok) ? cell_w[c0 + tid] : 0.0f;
    }
    __syncthreads();

    float acc[2][8] = {{0.f}};
    for (int grp = 0; grp < G; ++grp) {
      if (tid < 64) {
        const int w_row = m0 + tid;
        if (w_row < H) {
          float wv[32];
          vx::kern::deq32<T>(w_base + static_cast<size_t>(w_row) * down_rb + static_cast<size_t>(grp / GPB) * BB,
                             grp % GPB, wv);
          __half2* dst2 = reinterpret_cast<__half2*>(s_W[tid]);
#pragma unroll
          for (int k = 0; k < 16; ++k) dst2[k] = __floats2half2_rn(wv[2 * k], wv[2 * k + 1]);
        } else {
          uint4* dst4 = reinterpret_cast<uint4*>(s_W[tid]);
#pragma unroll
          for (int k = 0; k < 4; ++k) dst4[k] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int u = tid + step * 128;
        const int tok = u >> 3;
        const int f4 = u & 7;
        __half2* xd2 = reinterpret_cast<__half2*>(&s_X[tok][f4 * 4]);
        if (tok < n_tok) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              h_act + static_cast<size_t>(c0 + tok) * exp_ff + static_cast<size_t>(grp) * 32u) + f4);
          xd2[0] = __floats2half2_rn(xv.x, xv.y);
          xd2[1] = __floats2half2_rn(xv.z, xv.w);
        } else {
          xd2[0] = __floats2half2_rn(0.f, 0.f);
          xd2[1] = __floats2half2_rn(0.f, 0.f);
        }
      }
      __syncthreads();

      const int wr0 = warp * 16 + jj;
      const int xr = qp * 8 + jj;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int k_off = ks * 4;
        const uint2 xb = *reinterpret_cast<const uint2*>(&s_X[xr][k_off]);
        g4_mma_m8n8k4_sm70(acc[0], *reinterpret_cast<const uint2*>(&s_W[wr0][k_off]), xb);
        g4_mma_m8n8k4_sm70(acc[1], *reinterpret_cast<const uint2*>(&s_W[wr0 + 8][k_off]), xb);
      }
      __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int out_r = m0 + warp * 16 + mi * 8 + crow + 2 * ((e >> 1) & 1);
        const int col = qp * 8 + ccol + (e & 1) + 4 * (e >> 2);
        if (out_r < H && col < n_tok) {
          atomicAdd(z_out + static_cast<size_t>(s_rows[col]) * H + out_r, acc[mi][e] * s_w[col]);
        }
      }
    }
  }
#else
  (void)ng; (void)exp_ff; (void)H; (void)down_rb; (void)ptrs_down;
  (void)starts; (void)cell_row; (void)cell_w; (void)h_act; (void)z_out;
#endif
}

// =================================================================================================
// Blackwell sm_120a/sm_121a Native 5th-Gen Tensor Core Kernels (MXFP8 / mxf4nvf4 / Full-Rate IMMA)
//   - Avoids GeForce Blackwell half-rate FP16->FP32 MMA completely:
//     * Q8_0 Linear GEMM: Full-rate IMMA `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
//     * Universal 30-GGML MoE: Full-rate 5th-gen `mma.m16n8k32.kind::mxf8f6f4.block_scale.scale_vec::1X`
//       with `gridDim.z` token-tile parallelism (saturates 170-SM RTX 5090 / 188-SM PRO 6000!) & 5.9 KiB SMEM
//     * Native MXFP4 MoE (`T_MXFP4`): 4x-rate 5th-gen `mma.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::2X`
// =================================================================================================
__global__ void __launch_bounds__(128, 4) k_g4_gemm_q8_0_imma_sm120(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const float* __restrict__ X, float* __restrict__ Y,
    int R, int M, int K, int ld_x, int ld_y, bool add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int r_base = static_cast<int>(blockIdx.y) * 32;
  if (m0 >= M || r_base >= R) return;
  const int nr = (R - r_base < 32) ? (R - r_base) : 32;

  __shared__ alignas(16) int8_t s_W[64][36];
  __shared__ float s_Wd[64];
  __shared__ alignas(16) int8_t s_X[32][36];
  __shared__ float s_Xd[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;

  float acc[4][4] = {{0.f}};
  const int G = K >> 5;

  for (int grp = 0; grp < G; ++grp) {
    // 1) Load 64 rows x 32 int8 weights directly from Q8_0 (0 float dequant!)
    if (tid < 64) {
      const int g_row = m0 + tid;
      if (g_row < M) {
        const uint8_t* blk = W + static_cast<size_t>(g_row) * row_bytes + static_cast<size_t>(grp) * 34u;
        uint16_t d_bits;
        uint32_t wq[8];
        if ((reinterpret_cast<uintptr_t>(blk) & 3u) == 0u) {
          const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
          const uint32_t u0 = vx::gpu::ld_nc_noalloc_u32(p32 + 0);
          const uint32_t u1 = vx::gpu::ld_nc_noalloc_u32(p32 + 1);
          const uint32_t u2 = vx::gpu::ld_nc_noalloc_u32(p32 + 2);
          const uint32_t u3 = vx::gpu::ld_nc_noalloc_u32(p32 + 3);
          const uint32_t u4 = vx::gpu::ld_nc_noalloc_u32(p32 + 4);
          const uint32_t u5 = vx::gpu::ld_nc_noalloc_u32(p32 + 5);
          const uint32_t u6 = vx::gpu::ld_nc_noalloc_u32(p32 + 6);
          const uint32_t u7 = vx::gpu::ld_nc_noalloc_u32(p32 + 7);
          const uint32_t u8 = static_cast<uint32_t>(vx::gpu::ld_nc_noalloc_u16(reinterpret_cast<const uint16_t*>(blk + 32)));
          d_bits = static_cast<uint16_t>(u0 & 0xFFFFu);
          wq[0] = __funnelshift_r(u0, u1, 16); wq[1] = __funnelshift_r(u1, u2, 16);
          wq[2] = __funnelshift_r(u2, u3, 16); wq[3] = __funnelshift_r(u3, u4, 16);
          wq[4] = __funnelshift_r(u4, u5, 16); wq[5] = __funnelshift_r(u5, u6, 16);
          wq[6] = __funnelshift_r(u6, u7, 16); wq[7] = __funnelshift_r(u7, u8, 16);
        } else {
          d_bits = vx::gpu::ld_nc_noalloc_u16(reinterpret_cast<const uint16_t*>(blk));
          const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2);
#pragma unroll
          for (int k = 0; k < 8; ++k) wq[k] = vx::gpu::ld_nc_noalloc_u32(p32 + k);
        }
        s_Wd[tid] = __half2float(__ushort_as_half(d_bits));
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_W[tid]);
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[k] = wq[k];
      } else {
        s_Wd[tid] = 0.0f;
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_W[tid]);
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[k] = 0u;
      }
    } else if (tid < 96) {
      // 2) Dynamically quantize 32 token rows x 32 floats -> int8 + scale (1 thread per token!)
      const int tok = tid - 64;
      uint32_t* xdst = reinterpret_cast<uint32_t*>(s_X[tok]);
      if (tok < nr) {
        const float4* xp = reinterpret_cast<const float4*>(
            X + static_cast<size_t>(r_base + tok) * ld_x + static_cast<size_t>(grp) * 32u);
        float xv[32];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float4 v = __ldg(xp + k);
          xv[4 * k + 0] = v.x; xv[4 * k + 1] = v.y; xv[4 * k + 2] = v.z; xv[4 * k + 3] = v.w;
          amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_Xd[tok] = sc;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(xv[4 * k + 0] * inv)))));
          const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(xv[4 * k + 1] * inv)))));
          const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(xv[4 * k + 2] * inv)))));
          const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(xv[4 * k + 3] * inv)))));
          xdst[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
      } else {
        s_Xd[tok] = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) xdst[k] = 0u;
      }
    }
    __syncthreads();

    const int r0 = warp * 16 + grp_l;
    const int r1 = r0 + 8;
    const int32_t* wp0 = reinterpret_cast<const int32_t*>(s_W[r0]);
    const int32_t* wp1 = reinterpret_cast<const int32_t*>(s_W[r1]);
    const int32_t a0 = wp0[t_l], a1 = wp1[t_l], a2 = wp0[t_l + 4], a3 = wp1[t_l + 4];
    const float wd0 = s_Wd[r0];
    const float wd1 = s_Wd[r1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int32_t* xb = reinterpret_cast<const int32_t*>(s_X[nt * 8 + grp_l]);
      int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
      vx::gpu::mma_m16n8k32_s32_s8(id0, id1, id2, id3, a0, a1, a2, a3, xb[t_l], xb[t_l + 4]);
      const float xd0 = s_Xd[nt * 8 + 2 * t_l];
      const float xd1 = s_Xd[nt * 8 + 2 * t_l + 1];
      acc[nt][0] = fmaf(static_cast<float>(id0), wd0 * xd0, acc[nt][0]);
      acc[nt][1] = fmaf(static_cast<float>(id1), wd0 * xd1, acc[nt][1]);
      acc[nt][2] = fmaf(static_cast<float>(id2), wd1 * xd0, acc[nt][2]);
      acc[nt][3] = fmaf(static_cast<float>(id3), wd1 * xd1, acc[nt][3]);
    }
    __syncthreads();
  }

  const int out_r0 = m0 + warp * 16 + grp_l;
  const int out_r1 = out_r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = nt * 8 + 2 * t_l;
    const int col1 = col0 + 1;
    if (out_r0 < M) {
      if (col0 < nr) {
        float* p = Y + static_cast<size_t>(r_base + col0) * ld_y + out_r0;
        *p = add_to_y ? (*p + acc[nt][0]) : acc[nt][0];
      }
      if (col1 < nr) {
        float* p = Y + static_cast<size_t>(r_base + col1) * ld_y + out_r0;
        *p = add_to_y ? (*p + acc[nt][1]) : acc[nt][1];
      }
    }
    if (out_r1 < M) {
      if (col0 < nr) {
        float* p = Y + static_cast<size_t>(r_base + col0) * ld_y + out_r1;
        *p = add_to_y ? (*p + acc[nt][2]) : acc[nt][2];
      }
      if (col1 < nr) {
        float* p = Y + static_cast<size_t>(r_base + col1) * ld_y + out_r1;
        *p = add_to_y ? (*p + acc[nt][3]) : acc[nt][3];
      }
    }
  }
#else
  (void)W; (void)row_bytes; (void)X; (void)Y; (void)R; (void)M; (void)K; (void)ld_x; (void)ld_y; (void)add_to_y;
#endif
}

template <int T>
__global__ void __launch_bounds__(128, 4) k_g4_moe_gate_up_geglu_mxfp8_sm120(
    int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
    const uint64_t* __restrict__ ptrs_gate, const uint64_t* __restrict__ ptrs_up,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ e_in, float* __restrict__ h_act_out) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= exp_ff) return;

  __shared__ alignas(16) uint8_t s_Wg[64][36];
  __shared__ alignas(16) uint8_t s_Wu[64][36];
  __shared__ alignas(16) uint8_t s_X[32][36];
  __shared__ uint8_t s_Wg_sc[64];
  __shared__ uint8_t s_Wu_sc[64];
  __shared__ uint8_t s_X_sc[32];
  __shared__ int32_t s_rows[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;
  const int sfa_row = ((lane & 1) << 3) | grp_l;

  const uint8_t* wg_base = reinterpret_cast<const uint8_t*>(ptrs_gate[g]);
  const uint8_t* wu_base = reinterpret_cast<const uint8_t*>(ptrs_up[g]);
  const int w_loc = tid & 63;
  const bool w_is_up = (tid >= 64);
  const int w_row = m0 + w_loc;
  const uint8_t* w_row_ptr = (w_row < exp_ff)
                                 ? ((w_is_up ? wu_base : wg_base) + static_cast<size_t>(w_row) * (w_is_up ? up_rb : gate_rb))
                                 : nullptr;
  uint8_t* s_w_dst = w_is_up ? s_Wu[w_loc] : s_Wg[w_loc];
  uint8_t* s_w_sc_dst = w_is_up ? &s_Wu_sc[w_loc] : &s_Wg_sc[w_loc];
  const int G = H >> 5;

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
    __syncthreads();

    float ag[4][4] = {{0.f}};
    float au[4][4] = {{0.f}};

    for (int grp = 0; grp < G; ++grp) {
      // 1) All 128 threads dequantize 64 Gate + 64 Up rows directly into MXFP8 E4M3 + UE8M0
      if (w_row_ptr != nullptr) {
        float wv[32];
        vx::kern::deq32<T>(w_row_ptr + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) amax = fmaxf(amax, fabsf(wv[k]));
        uint8_t sb = 127u;
        float inv = 0.0f;
        g4_ue8m0_from_amax<448>(amax, sb, inv);
        *s_w_sc_dst = sb;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(s_w_dst);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(wv[4 * k + 0] * inv, wv[4 * k + 1] * inv);
          const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(wv[4 * k + 2] * inv, wv[4 * k + 3] * inv);
          d32[k] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
        }
      } else {
        *s_w_sc_dst = 127u;
        uint4* d4 = reinterpret_cast<uint4*>(s_w_dst);
        d4[0] = make_uint4(0u, 0u, 0u, 0u);
        d4[1] = make_uint4(0u, 0u, 0u, 0u);
      }

      // 2) 128 threads cooperatively quantize 32 token rows x 32 floats -> MXFP8 (4 lanes per token = 8 floats/lane!)
      {
        const int tok = tid >> 2;
        const int sub = tid & 3;
        float x8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float amax = 0.0f;
        if (tok < n_tok) {
          const float4* xp = reinterpret_cast<const float4*>(
              e_in + static_cast<size_t>(s_rows[tok]) * H + static_cast<size_t>(grp) * 32u) + sub * 2;
          const float4 v0 = __ldg(xp + 0);
          const float4 v1 = __ldg(xp + 1);
          x8[0] = v0.x; x8[1] = v0.y; x8[2] = v0.z; x8[3] = v0.w;
          x8[4] = v1.x; x8[5] = v1.y; x8[6] = v1.z; x8[7] = v1.w;
          amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                       fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        uint8_t sb = 127u;
        float inv = 0.0f;
        g4_ue8m0_from_amax<448>(amax, sb, inv);
        if (sub == 0) s_X_sc[tok] = sb;
        uint32_t* x32 = reinterpret_cast<uint32_t*>(&s_X[tok][sub * 8]);
        const uint16_t q0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[0] * inv, x8[1] * inv);
        const uint16_t q1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[2] * inv, x8[3] * inv);
        const uint16_t q2 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[4] * inv, x8[5] * inv);
        const uint16_t q3 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[6] * inv, x8[7] * inv);
        x32[0] = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
        x32[1] = static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16);
      }
      __syncthreads();

      // 3) Single K=32 5th-gen MXFP8 MMA step per token tile (FULL 2x Blackwell FP8-FP32 rate!)
      const int r0 = warp * 16 + grp_l;
      const int r1 = r0 + 8;
      const uint32_t* wg0 = reinterpret_cast<const uint32_t*>(s_Wg[r0]);
      const uint32_t* wg1 = reinterpret_cast<const uint32_t*>(s_Wg[r1]);
      const uint32_t ga0 = wg0[t_l], ga1 = wg1[t_l], ga2 = wg0[t_l + 4], ga3 = wg1[t_l + 4];
      const uint32_t* wu0 = reinterpret_cast<const uint32_t*>(s_Wu[r0]);
      const uint32_t* wu1 = reinterpret_cast<const uint32_t*>(s_Wu[r1]);
      const uint32_t ua0 = wu0[t_l], ua1 = wu1[t_l], ua2 = wu0[t_l + 4], ua3 = wu1[t_l + 4];
      const uint32_t sfa_g = static_cast<uint32_t>(s_Wg_sc[warp * 16 + sfa_row]);
      const uint32_t sfa_u = static_cast<uint32_t>(s_Wu_sc[warp * 16 + sfa_row]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t* xb = reinterpret_cast<const uint32_t*>(s_X[nt * 8 + grp_l]);
        const uint32_t b0 = xb[t_l], b1 = xb[t_l + 4];
        const uint32_t sfb = static_cast<uint32_t>(s_X_sc[nt * 8 + grp_l]);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<0>(ag[nt][0], ag[nt][1], ag[nt][2], ag[nt][3], ga0, ga1, ga2, ga3, b0, b1, sfa_g, sfb);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<0>(au[nt][0], au[nt][1], au[nt][2], au[nt][3], ua0, ua1, ua2, ua3, b0, b1, sfa_u, sfb);
      }
      __syncthreads();
    }

    const int out_r0 = m0 + warp * 16 + grp_l;
    const int out_r1 = out_r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + 2 * t_l;
      const int col1 = col0 + 1;
      if (out_r0 < exp_ff) {
        if (col0 < n_tok) h_act_out[static_cast<size_t>(c0 + col0) * exp_ff + out_r0] = g4_gelu_tanh(ag[nt][0]) * au[nt][0];
        if (col1 < n_tok) h_act_out[static_cast<size_t>(c0 + col1) * exp_ff + out_r0] = g4_gelu_tanh(ag[nt][1]) * au[nt][1];
      }
      if (out_r1 < exp_ff) {
        if (col0 < n_tok) h_act_out[static_cast<size_t>(c0 + col0) * exp_ff + out_r1] = g4_gelu_tanh(ag[nt][2]) * au[nt][2];
        if (col1 < n_tok) h_act_out[static_cast<size_t>(c0 + col1) * exp_ff + out_r1] = g4_gelu_tanh(ag[nt][3]) * au[nt][3];
      }
    }
  }
#else
  (void)ng; (void)H; (void)exp_ff; (void)gate_rb; (void)up_rb;
  (void)ptrs_gate; (void)ptrs_up; (void)starts; (void)cell_row; (void)e_in; (void)h_act_out;
#endif
}

template <int T>
__global__ void __launch_bounds__(128, 4) k_g4_moe_group_proj_mxfp8_sm120(
    int ng, int K, int M, size_t row_bytes,
    const uint64_t* __restrict__ ptrs,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ x_in, float* __restrict__ y_out) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 128;
  if (m0 >= M) return;

  __shared__ alignas(16) uint8_t s_W[128][36];
  __shared__ alignas(16) uint8_t s_X[32][36];
  __shared__ uint8_t s_W_sc[128];
  __shared__ uint8_t s_X_sc[32];
  __shared__ int32_t s_rows[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;
  const int sfa_row = ((lane & 1) << 3) | grp_l;

  const int w_row = m0 + tid;
  const uint8_t* w_row_ptr = (w_row < M)
                                 ? (reinterpret_cast<const uint8_t*>(ptrs[g]) + static_cast<size_t>(w_row) * row_bytes)
                                 : nullptr;
  const int G = K >> 5;

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
    __syncthreads();

    float acc[2][4][4] = {{{0.f}}};
    for (int grp = 0; grp < G; ++grp) {
      if (w_row_ptr != nullptr) {
        float wv[32];
        vx::kern::deq32<T>(w_row_ptr + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) amax = fmaxf(amax, fabsf(wv[k]));
        uint8_t sb = 127u;
        float inv = 0.0f;
        g4_ue8m0_from_amax<448>(amax, sb, inv);
        s_W_sc[tid] = sb;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(s_W[tid]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(wv[4 * k + 0] * inv, wv[4 * k + 1] * inv);
          const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(wv[4 * k + 2] * inv, wv[4 * k + 3] * inv);
          d32[k] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
        }
      } else {
        s_W_sc[tid] = 127u;
        uint4* d4 = reinterpret_cast<uint4*>(s_W[tid]);
        d4[0] = make_uint4(0u, 0u, 0u, 0u);
        d4[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      {
        const int tok = tid >> 2;
        const int sub = tid & 3;
        float x8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float amax = 0.0f;
        if (tok < n_tok) {
          const float4* xp = reinterpret_cast<const float4*>(
              x_in + static_cast<size_t>(s_rows[tok]) * K + static_cast<size_t>(grp) * 32u) + sub * 2;
          const float4 v0 = __ldg(xp + 0);
          const float4 v1 = __ldg(xp + 1);
          x8[0] = v0.x; x8[1] = v0.y; x8[2] = v0.z; x8[3] = v0.w;
          x8[4] = v1.x; x8[5] = v1.y; x8[6] = v1.z; x8[7] = v1.w;
          amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                       fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        uint8_t sb = 127u;
        float inv = 0.0f;
        g4_ue8m0_from_amax<448>(amax, sb, inv);
        if (sub == 0) s_X_sc[tok] = sb;
        uint32_t* x32 = reinterpret_cast<uint32_t*>(&s_X[tok][sub * 8]);
        const uint16_t q0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[0] * inv, x8[1] * inv);
        const uint16_t q1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[2] * inv, x8[3] * inv);
        const uint16_t q2 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[4] * inv, x8[5] * inv);
        const uint16_t q3 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[6] * inv, x8[7] * inv);
        x32[0] = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
        x32[1] = static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16);
      }
      __syncthreads();

      uint32_t wa[2][4];
      uint32_t sfa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = warp * 32 + mi * 16 + grp_l;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s_W[r0]);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s_W[r0 + 8]);
        wa[mi][0] = p0[t_l]; wa[mi][1] = p1[t_l]; wa[mi][2] = p0[t_l + 4]; wa[mi][3] = p1[t_l + 4];
        sfa[mi] = static_cast<uint32_t>(s_W_sc[warp * 32 + mi * 16 + sfa_row]);
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t* xb = reinterpret_cast<const uint32_t*>(s_X[nt * 8 + grp_l]);
        const uint32_t b0 = xb[t_l], b1 = xb[t_l + 4];
        const uint32_t sfb = static_cast<uint32_t>(s_X_sc[nt * 8 + grp_l]);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<0>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                                  wa[0][0], wa[0][1], wa[0][2], wa[0][3], b0, b1, sfa[0], sfb);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<0>(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                                  wa[1][0], wa[1][1], wa[1][2], wa[1][3], b0, b1, sfa[1], sfb);
      }
      __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int out_r0 = m0 + warp * 32 + mi * 16 + grp_l;
      const int out_r1 = out_r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = nt * 8 + 2 * t_l;
        const int col1 = col0 + 1;
        if (out_r0 < M) {
          if (col0 < n_tok) y_out[static_cast<size_t>(c0 + col0) * M + out_r0] = acc[mi][nt][0];
          if (col1 < n_tok) y_out[static_cast<size_t>(c0 + col1) * M + out_r0] = acc[mi][nt][1];
        }
        if (out_r1 < M) {
          if (col0 < n_tok) y_out[static_cast<size_t>(c0 + col0) * M + out_r1] = acc[mi][nt][2];
          if (col1 < n_tok) y_out[static_cast<size_t>(c0 + col1) * M + out_r1] = acc[mi][nt][3];
        }
      }
    }
  }
#else
  (void)ng; (void)K; (void)M; (void)row_bytes; (void)ptrs; (void)starts; (void)cell_row; (void)x_in; (void)y_out;
#endif
}

template <int T>
__global__ void __launch_bounds__(128, 4) k_g4_moe_down_mxfp8_sm120(
    int ng, int exp_ff, int H, size_t down_rb,
    const uint64_t* __restrict__ ptrs_down,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const float* __restrict__ h_act, float* __restrict__ z_out) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 128;
  if (m0 >= H) return;

  __shared__ alignas(16) uint8_t s_W[128][36];
  __shared__ alignas(16) uint8_t s_X[32][36];
  __shared__ uint8_t s_W_sc[128];
  __shared__ uint8_t s_X_sc[32];
  __shared__ int32_t s_rows[32];
  __shared__ float s_w[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;
  const int sfa_row = ((lane & 1) << 3) | grp_l;

  const int w_row = m0 + tid;
  const uint8_t* w_row_ptr = (w_row < H)
                                 ? (reinterpret_cast<const uint8_t*>(ptrs_down[g]) + static_cast<size_t>(w_row) * down_rb)
                                 : nullptr;
  const int G = exp_ff >> 5;

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) {
      s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
      s_w[tid] = (tid < n_tok) ? cell_w[c0 + tid] : 0.0f;
    }
    __syncthreads();

    float acc[2][4][4] = {{{0.f}}};
    for (int grp = 0; grp < G; ++grp) {
      if (w_row_ptr != nullptr) {
        float wv[32];
        vx::kern::deq32<T>(w_row_ptr + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) amax = fmaxf(amax, fabsf(wv[k]));
        uint8_t sb = 127u;
        float inv = 0.0f;
        g4_ue8m0_from_amax<448>(amax, sb, inv);
        s_W_sc[tid] = sb;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(s_W[tid]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(wv[4 * k + 0] * inv, wv[4 * k + 1] * inv);
          const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(wv[4 * k + 2] * inv, wv[4 * k + 3] * inv);
          d32[k] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
        }
      } else {
        s_W_sc[tid] = 127u;
        uint4* d4 = reinterpret_cast<uint4*>(s_W[tid]);
        d4[0] = make_uint4(0u, 0u, 0u, 0u);
        d4[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      {
        const int tok = tid >> 2;
        const int sub = tid & 3;
        float x8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float amax = 0.0f;
        if (tok < n_tok) {
          const float4* xp = reinterpret_cast<const float4*>(
              h_act + static_cast<size_t>(c0 + tok) * exp_ff + static_cast<size_t>(grp) * 32u) + sub * 2;
          const float4 v0 = __ldg(xp + 0);
          const float4 v1 = __ldg(xp + 1);
          x8[0] = v0.x; x8[1] = v0.y; x8[2] = v0.z; x8[3] = v0.w;
          x8[4] = v1.x; x8[5] = v1.y; x8[6] = v1.z; x8[7] = v1.w;
          amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                       fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        uint8_t sb = 127u;
        float inv = 0.0f;
        g4_ue8m0_from_amax<448>(amax, sb, inv);
        if (sub == 0) s_X_sc[tok] = sb;
        uint32_t* x32 = reinterpret_cast<uint32_t*>(&s_X[tok][sub * 8]);
        const uint16_t q0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[0] * inv, x8[1] * inv);
        const uint16_t q1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[2] * inv, x8[3] * inv);
        const uint16_t q2 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[4] * inv, x8[5] * inv);
        const uint16_t q3 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(x8[6] * inv, x8[7] * inv);
        x32[0] = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
        x32[1] = static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16);
      }
      __syncthreads();

      uint32_t wa[2][4];
      uint32_t sfa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = warp * 32 + mi * 16 + grp_l;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s_W[r0]);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s_W[r0 + 8]);
        wa[mi][0] = p0[t_l]; wa[mi][1] = p1[t_l]; wa[mi][2] = p0[t_l + 4]; wa[mi][3] = p1[t_l + 4];
        sfa[mi] = static_cast<uint32_t>(s_W_sc[warp * 32 + mi * 16 + sfa_row]);
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t* xb = reinterpret_cast<const uint32_t*>(s_X[nt * 8 + grp_l]);
        const uint32_t b0 = xb[t_l], b1 = xb[t_l + 4];
        const uint32_t sfb = static_cast<uint32_t>(s_X_sc[nt * 8 + grp_l]);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<0>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                                  wa[0][0], wa[0][1], wa[0][2], wa[0][3], b0, b1, sfa[0], sfb);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<0>(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                                  wa[1][0], wa[1][1], wa[1][2], wa[1][3], b0, b1, sfa[1], sfb);
      }
      __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int out_r0 = m0 + warp * 32 + mi * 16 + grp_l;
      const int out_r1 = out_r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = nt * 8 + 2 * t_l;
        const int col1 = col0 + 1;
        if (out_r0 < H) {
          if (col0 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col0]) * H + out_r0, acc[mi][nt][0] * s_w[col0]);
          if (col1 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col1]) * H + out_r0, acc[mi][nt][1] * s_w[col1]);
        }
        if (out_r1 < H) {
          if (col0 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col0]) * H + out_r1, acc[mi][nt][2] * s_w[col0]);
          if (col1 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col1]) * H + out_r1, acc[mi][nt][3] * s_w[col1]);
        }
      }
    }
  }
#else
  (void)ng; (void)exp_ff; (void)H; (void)down_rb; (void)ptrs_down;
  (void)starts; (void)cell_row; (void)cell_w; (void)h_act; (void)z_out;
#endif
}

// Native 4x-Rate Blackwell 5th-Gen `mxf4nvf4` MoE Gate+Up+GeGLU for `T_MXFP4` (zero weight dequant, BK=64!)
__global__ void __launch_bounds__(128, 4) k_g4_moe_gate_up_geglu_mxfp4_sm120(
    int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
    const uint64_t* __restrict__ ptrs_gate, const uint64_t* __restrict__ ptrs_up,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ e_in, float* __restrict__ h_act_out) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= exp_ff) return;

  __shared__ alignas(16) uint8_t s_Wg[64][36];
  __shared__ alignas(16) uint8_t s_Wu[64][36];
  __shared__ alignas(16) uint8_t s_X[32][36];
  __shared__ uint16_t s_Wg_sc[64];
  __shared__ uint16_t s_Wu_sc[64];
  __shared__ uint16_t s_X_sc[32];
  __shared__ int32_t s_rows[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;
  const int sfa_row = ((lane & 1) << 3) | grp_l;

  const uint8_t* wg_base = reinterpret_cast<const uint8_t*>(ptrs_gate[g]);
  const uint8_t* wu_base = reinterpret_cast<const uint8_t*>(ptrs_up[g]);
  const int w_loc = tid & 63;
  const bool w_is_up = (tid >= 64);
  const int w_row = m0 + w_loc;
  const uint8_t* w_row_ptr = (w_row < exp_ff)
                                 ? ((w_is_up ? wu_base : wg_base) + static_cast<size_t>(w_row) * (w_is_up ? up_rb : gate_rb))
                                 : nullptr;
  uint8_t* s_w_dst = w_is_up ? s_Wu[w_loc] : s_Wg[w_loc];
  uint16_t* s_w_sc_dst = w_is_up ? &s_Wu_sc[w_loc] : &s_Wg_sc[w_loc];
  const int GP = H >> 6;  // pairs of 32-elem MXFP4 blocks (K = 64 per step)

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
    __syncthreads();

    float ag[4][4] = {{0.f}};
    float au[4][4] = {{0.f}};

    for (int gp = 0; gp < GP; ++gp) {
      if (w_row_ptr != nullptr) {
        const uint8_t* b0 = w_row_ptr + static_cast<size_t>(gp * 2) * 17u;
        const uint8_t* b1 = b0 + 17u;
        const uint8_t e0 = vx::gpu::ld_nc_noalloc_u8(b0);
        const uint8_t e1 = vx::gpu::ld_nc_noalloc_u8(b1);
        *s_w_sc_dst = static_cast<uint16_t>(e0) | (static_cast<uint16_t>(e1) << 8);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(s_w_dst);
        d32[0] = g4_ld_unaligned_u32(b0 + 1);
        d32[1] = g4_ld_unaligned_u32(b0 + 5);
        d32[2] = g4_ld_unaligned_u32(b0 + 9);
        d32[3] = g4_ld_unaligned_u32(b0 + 13);
        d32[4] = g4_ld_unaligned_u32(b1 + 1);
        d32[5] = g4_ld_unaligned_u32(b1 + 5);
        d32[6] = g4_ld_unaligned_u32(b1 + 9);
        d32[7] = g4_ld_unaligned_u32(b1 + 13);
      } else {
        *s_w_sc_dst = 0x7F7Fu;
        uint4* d4 = reinterpret_cast<uint4*>(s_w_dst);
        d4[0] = make_uint4(0u, 0u, 0u, 0u);
        d4[1] = make_uint4(0u, 0u, 0u, 0u);
      }

      if (tid < 64) {
        // 64 threads = 32 tokens x 2 blocks of 32 floats -> SplitHalf32 E2M1 + UE8M0
        const int tok = tid >> 1;
        const int blk = tid & 1;
        uint8_t* xd = &s_X[tok][blk * 16];
        if (tok < n_tok) {
          const float4* xp = reinterpret_cast<const float4*>(
              e_in + static_cast<size_t>(s_rows[tok]) * H + static_cast<size_t>(gp) * 64u + static_cast<size_t>(blk) * 32u);
          float xv[32];
          float amax = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float4 v = __ldg(xp + k);
            xv[4 * k + 0] = v.x; xv[4 * k + 1] = v.y; xv[4 * k + 2] = v.z; xv[4 * k + 3] = v.w;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
          }
          uint8_t sb = 127u;
          float inv = 0.0f;
          g4_ue8m0_from_amax<6>(amax, sb, inv);
          reinterpret_cast<uint8_t*>(&s_X_sc[tok])[blk] = sb;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            xd[j] = vx::gpu::cvt_f32x2_to_e2m1x2_u8(xv[j] * inv, xv[j + 16] * inv);
          }
        } else {
          reinterpret_cast<uint8_t*>(&s_X_sc[tok])[blk] = 127u;
          *reinterpret_cast<uint4*>(xd) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      const int r0 = warp * 16 + grp_l;
      const int r1 = r0 + 8;
      const uint32_t* wg0 = reinterpret_cast<const uint32_t*>(s_Wg[r0]);
      const uint32_t* wg1 = reinterpret_cast<const uint32_t*>(s_Wg[r1]);
      const uint32_t ga0 = wg0[t_l], ga1 = wg1[t_l], ga2 = wg0[t_l + 4], ga3 = wg1[t_l + 4];
      const uint32_t* wu0 = reinterpret_cast<const uint32_t*>(s_Wu[r0]);
      const uint32_t* wu1 = reinterpret_cast<const uint32_t*>(s_Wu[r1]);
      const uint32_t ua0 = wu0[t_l], ua1 = wu1[t_l], ua2 = wu0[t_l + 4], ua3 = wu1[t_l + 4];
      const uint32_t sfa_g = g4_sanitize_ue8m0(static_cast<uint32_t>(s_Wg_sc[warp * 16 + sfa_row]));
      const uint32_t sfa_u = g4_sanitize_ue8m0(static_cast<uint32_t>(s_Wu_sc[warp * 16 + sfa_row]));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t* xb = reinterpret_cast<const uint32_t*>(s_X[nt * 8 + grp_l]);
        const uint32_t b0 = xb[t_l], b1 = xb[t_l + 4];
        const uint32_t sfb = g4_sanitize_ue8m0(static_cast<uint32_t>(s_X_sc[nt * 8 + grp_l]));
        vx::gpu::mma_m16n8k64_mxfp4_ue8m0(ag[nt][0], ag[nt][1], ag[nt][2], ag[nt][3], ga0, ga1, ga2, ga3, b0, b1, sfa_g, sfb);
        vx::gpu::mma_m16n8k64_mxfp4_ue8m0(au[nt][0], au[nt][1], au[nt][2], au[nt][3], ua0, ua1, ua2, ua3, b0, b1, sfa_u, sfb);
      }
      __syncthreads();
    }

    const int out_r0 = m0 + warp * 16 + grp_l;
    const int out_r1 = out_r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + 2 * t_l;
      const int col1 = col0 + 1;
      if (out_r0 < exp_ff) {
        if (col0 < n_tok) h_act_out[static_cast<size_t>(c0 + col0) * exp_ff + out_r0] = g4_gelu_tanh(ag[nt][0]) * au[nt][0];
        if (col1 < n_tok) h_act_out[static_cast<size_t>(c0 + col1) * exp_ff + out_r0] = g4_gelu_tanh(ag[nt][1]) * au[nt][1];
      }
      if (out_r1 < exp_ff) {
        if (col0 < n_tok) h_act_out[static_cast<size_t>(c0 + col0) * exp_ff + out_r1] = g4_gelu_tanh(ag[nt][2]) * au[nt][2];
        if (col1 < n_tok) h_act_out[static_cast<size_t>(c0 + col1) * exp_ff + out_r1] = g4_gelu_tanh(ag[nt][3]) * au[nt][3];
      }
    }
  }
#else
  (void)ng; (void)H; (void)exp_ff; (void)gate_rb; (void)up_rb;
  (void)ptrs_gate; (void)ptrs_up; (void)starts; (void)cell_row; (void)e_in; (void)h_act_out;
#endif
}

// Native 4x-Rate Blackwell 5th-Gen `mxf4nvf4` MoE Down for `T_MXFP4` (zero weight dequant, BK=64!)
__global__ void __launch_bounds__(128, 4) k_g4_moe_down_mxfp4_sm120(
    int ng, int exp_ff, int H, size_t down_rb,
    const uint64_t* __restrict__ ptrs_down,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const float* __restrict__ h_act, float* __restrict__ z_out) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  const int cz = static_cast<int>(blockIdx.z);
  const int nz = static_cast<int>(gridDim.z);
  if (c_beg + cz * 32 >= c_end) return;

  const int m0 = static_cast<int>(blockIdx.x) * 128;
  if (m0 >= H) return;

  __shared__ alignas(16) uint8_t s_W[128][36];
  __shared__ alignas(16) uint8_t s_X[32][36];
  __shared__ uint16_t s_W_sc[128];
  __shared__ uint16_t s_X_sc[32];
  __shared__ int32_t s_rows[32];
  __shared__ float s_w[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;
  const int sfa_row = ((lane & 1) << 3) | grp_l;

  const int w_row = m0 + tid;
  const uint8_t* w_row_ptr = (w_row < H)
                                 ? (reinterpret_cast<const uint8_t*>(ptrs_down[g]) + static_cast<size_t>(w_row) * down_rb)
                                 : nullptr;
  const int GP = exp_ff >> 6;

  for (int c0 = c_beg + cz * 32; c0 < c_end; c0 += nz * 32) {
    const int n_tok = (c_end - c0 < 32) ? (c_end - c0) : 32;
    if (tid < 32) {
      s_rows[tid] = (tid < n_tok) ? cell_row[c0 + tid] : 0;
      s_w[tid] = (tid < n_tok) ? cell_w[c0 + tid] : 0.0f;
    }
    __syncthreads();

    float acc[2][4][4] = {{{0.f}}};
    for (int gp = 0; gp < GP; ++gp) {
      if (w_row_ptr != nullptr) {
        const uint8_t* b0 = w_row_ptr + static_cast<size_t>(gp * 2) * 17u;
        const uint8_t* b1 = b0 + 17u;
        const uint8_t e0 = vx::gpu::ld_nc_noalloc_u8(b0);
        const uint8_t e1 = vx::gpu::ld_nc_noalloc_u8(b1);
        s_W_sc[tid] = static_cast<uint16_t>(e0) | (static_cast<uint16_t>(e1) << 8);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(s_W[tid]);
        d32[0] = g4_ld_unaligned_u32(b0 + 1);
        d32[1] = g4_ld_unaligned_u32(b0 + 5);
        d32[2] = g4_ld_unaligned_u32(b0 + 9);
        d32[3] = g4_ld_unaligned_u32(b0 + 13);
        d32[4] = g4_ld_unaligned_u32(b1 + 1);
        d32[5] = g4_ld_unaligned_u32(b1 + 5);
        d32[6] = g4_ld_unaligned_u32(b1 + 9);
        d32[7] = g4_ld_unaligned_u32(b1 + 13);
      } else {
        s_W_sc[tid] = 0x7F7Fu;
        uint4* d4 = reinterpret_cast<uint4*>(s_W[tid]);
        d4[0] = make_uint4(0u, 0u, 0u, 0u);
        d4[1] = make_uint4(0u, 0u, 0u, 0u);
      }

      if (tid < 64) {
        const int tok = tid >> 1;
        const int blk = tid & 1;
        uint8_t* xd = &s_X[tok][blk * 16];
        if (tok < n_tok) {
          const float4* xp = reinterpret_cast<const float4*>(
              h_act + static_cast<size_t>(c0 + tok) * exp_ff + static_cast<size_t>(gp) * 64u + static_cast<size_t>(blk) * 32u);
          float xv[32];
          float amax = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float4 v = __ldg(xp + k);
            xv[4 * k + 0] = v.x; xv[4 * k + 1] = v.y; xv[4 * k + 2] = v.z; xv[4 * k + 3] = v.w;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
          }
          uint8_t sb = 127u;
          float inv = 0.0f;
          g4_ue8m0_from_amax<6>(amax, sb, inv);
          reinterpret_cast<uint8_t*>(&s_X_sc[tok])[blk] = sb;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            xd[j] = vx::gpu::cvt_f32x2_to_e2m1x2_u8(xv[j] * inv, xv[j + 16] * inv);
          }
        } else {
          reinterpret_cast<uint8_t*>(&s_X_sc[tok])[blk] = 127u;
          *reinterpret_cast<uint4*>(xd) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      uint32_t wa[2][4];
      uint32_t sfa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = warp * 32 + mi * 16 + grp_l;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s_W[r0]);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s_W[r0 + 8]);
        wa[mi][0] = p0[t_l]; wa[mi][1] = p1[t_l]; wa[mi][2] = p0[t_l + 4]; wa[mi][3] = p1[t_l + 4];
        sfa[mi] = g4_sanitize_ue8m0(static_cast<uint32_t>(s_W_sc[warp * 32 + mi * 16 + sfa_row]));
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t* xb = reinterpret_cast<const uint32_t*>(s_X[nt * 8 + grp_l]);
        const uint32_t b0 = xb[t_l], b1 = xb[t_l + 4];
        const uint32_t sfb = g4_sanitize_ue8m0(static_cast<uint32_t>(s_X_sc[nt * 8 + grp_l]));
        vx::gpu::mma_m16n8k64_mxfp4_ue8m0(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                          wa[0][0], wa[0][1], wa[0][2], wa[0][3], b0, b1, sfa[0], sfb);
        vx::gpu::mma_m16n8k64_mxfp4_ue8m0(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                          wa[1][0], wa[1][1], wa[1][2], wa[1][3], b0, b1, sfa[1], sfb);
      }
      __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int out_r0 = m0 + warp * 32 + mi * 16 + grp_l;
      const int out_r1 = out_r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = nt * 8 + 2 * t_l;
        const int col1 = col0 + 1;
        if (out_r0 < H) {
          if (col0 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col0]) * H + out_r0, acc[mi][nt][0] * s_w[col0]);
          if (col1 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col1]) * H + out_r0, acc[mi][nt][1] * s_w[col1]);
        }
        if (out_r1 < H) {
          if (col0 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col0]) * H + out_r1, acc[mi][nt][2] * s_w[col0]);
          if (col1 < n_tok) atomicAdd(z_out + static_cast<size_t>(s_rows[col1]) * H + out_r1, acc[mi][nt][3] * s_w[col1]);
        }
      }
    }
  }
#else
  (void)ng; (void)exp_ff; (void)H; (void)down_rb; (void)ptrs_down;
  (void)starts; (void)cell_row; (void)cell_w; (void)h_act; (void)z_out;
#endif
}

// =================================================================================================
// Zero-Spill 32-bit-Coalesced Lossless FP32-FMA MoE Decode Kernels (M=1 RAW & B=16 DFlash!)
// =================================================================================================
__global__ void __launch_bounds__(128, 4) k_g4_moe_gate_up_geglu_q4_k_f32(
    int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
    const uint64_t* __restrict__ ptrs_gate, const uint64_t* __restrict__ ptrs_up,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ e_in, float* __restrict__ h_act_out) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 4 + warp;
  if (o >= exp_ff) return;

  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(ptrs_gate[g]) + static_cast<size_t>(o) * gate_rb;
  const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(ptrs_up[g]) + static_cast<size_t>(o) * up_rb;
  const int G = H >> 5;

  if (c_end - c_beg == 1) {
    const int row0 = cell_row[c_beg];
    const float* x_row = e_in + static_cast<size_t>(row0) * H;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int grp = lane; grp < G; grp += 32) {
      const int blk_idx = grp >> 3;
      const int sub_g = grp & 7;
      const int shift = (sub_g & 1) * 4;
      const int q_off = 4 + 8 * (sub_g >> 1);

      const uint32_t* pg = reinterpret_cast<const uint32_t*>(wg_row + static_cast<size_t>(blk_idx) * 144u);
      const uint32_t wg0 = __ldg(pg);
      const uint32_t scg[3] = {__ldg(pg + 1), __ldg(pg + 2), __ldg(pg + 3)};
      uint32_t sg, mg;
      vx::kern::scale_min_k4(sub_g, scg, sg, mg);
      const float dg = vx::kern::f16f(wg0 & 0xffffu) * static_cast<float>(sg);
      const float mng = vx::kern::f16f(wg0 >> 16) * static_cast<float>(mg);

      const uint32_t* pu = reinterpret_cast<const uint32_t*>(wu_row + static_cast<size_t>(blk_idx) * 144u);
      const uint32_t wu0 = __ldg(pu);
      const uint32_t scu[3] = {__ldg(pu + 1), __ldg(pu + 2), __ldg(pu + 3)};
      uint32_t su, mu;
      vx::kern::scale_min_k4(sub_g, scu, su, mu);
      const float du = vx::kern::f16f(wu0 & 0xffffu) * static_cast<float>(su);
      const float mnu = vx::kern::f16f(wu0 >> 16) * static_cast<float>(mu);

      const float4* xp = reinterpret_cast<const float4*>(x_row + static_cast<size_t>(grp) * 32u);
      float dot_g = 0.0f, dot_u = 0.0f, sum_x = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 xv = __ldg(xp + k);
        sum_x += (xv.x + xv.y) + (xv.z + xv.w);
        const uint32_t vg = __ldg(pg + q_off + k);
        dot_g = fmaf(static_cast<float>((vg >> (0 + shift)) & 0xfu), xv.x, dot_g);
        dot_g = fmaf(static_cast<float>((vg >> (8 + shift)) & 0xfu), xv.y, dot_g);
        dot_g = fmaf(static_cast<float>((vg >> (16 + shift)) & 0xfu), xv.z, dot_g);
        dot_g = fmaf(static_cast<float>((vg >> (24 + shift)) & 0xfu), xv.w, dot_g);
        const uint32_t vu = __ldg(pu + q_off + k);
        dot_u = fmaf(static_cast<float>((vu >> (0 + shift)) & 0xfu), xv.x, dot_u);
        dot_u = fmaf(static_cast<float>((vu >> (8 + shift)) & 0xfu), xv.y, dot_u);
        dot_u = fmaf(static_cast<float>((vu >> (16 + shift)) & 0xfu), xv.z, dot_u);
        dot_u = fmaf(static_cast<float>((vu >> (24 + shift)) & 0xfu), xv.w, dot_u);
      }
      acc_g = fmaf(dg, dot_g, fmaf(-mng, sum_x, acc_g));
      acc_u = fmaf(du, dot_u, fmaf(-mnu, sum_x, acc_u));
    }
    const float vg_out = g4_warp_sum(acc_g);
    const float vu_out = g4_warp_sum(acc_u);
    if (lane == 0) h_act_out[static_cast<size_t>(c_beg) * exp_ff + o] = g4_gelu_tanh(vg_out) * vu_out;
    return;
  }

  for (int c0 = c_beg; c0 < c_end; c0 += 4) {
    const int n = (c_end - c0 < 4) ? (c_end - c0) : 4;
    int rows[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) rows[i] = (i < n) ? cell_row[c0 + i] : 0;
    float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
    float acc_u[4] = {0.f, 0.f, 0.f, 0.f};
    for (int grp = lane; grp < G; grp += 32) {
      const int blk_idx = grp >> 3;
      const int sub_g = grp & 7;
      const int shift = (sub_g & 1) * 4;
      const int q_off = 4 + 8 * (sub_g >> 1);

      const uint32_t* pg = reinterpret_cast<const uint32_t*>(wg_row + static_cast<size_t>(blk_idx) * 144u);
      const uint32_t wg0 = __ldg(pg);
      const uint32_t scg[3] = {__ldg(pg + 1), __ldg(pg + 2), __ldg(pg + 3)};
      uint32_t sg, mg;
      vx::kern::scale_min_k4(sub_g, scg, sg, mg);
      const float dg = vx::kern::f16f(wg0 & 0xffffu) * static_cast<float>(sg);
      const float mng = vx::kern::f16f(wg0 >> 16) * static_cast<float>(mg);

      const uint32_t* pu = reinterpret_cast<const uint32_t*>(wu_row + static_cast<size_t>(blk_idx) * 144u);
      const uint32_t wu0 = __ldg(pu);
      const uint32_t scu[3] = {__ldg(pu + 1), __ldg(pu + 2), __ldg(pu + 3)};
      uint32_t su, mu;
      vx::kern::scale_min_k4(sub_g, scu, su, mu);
      const float du = vx::kern::f16f(wu0 & 0xffffu) * static_cast<float>(su);
      const float mnu = vx::kern::f16f(wu0 >> 16) * static_cast<float>(mu);

      float dot_g[4] = {0.f, 0.f, 0.f, 0.f};
      float dot_u[4] = {0.f, 0.f, 0.f, 0.f};
      float sum_x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t vg = __ldg(pg + q_off + k);
        const float g0 = static_cast<float>((vg >> (0 + shift)) & 0xfu);
        const float g1 = static_cast<float>((vg >> (8 + shift)) & 0xfu);
        const float g2 = static_cast<float>((vg >> (16 + shift)) & 0xfu);
        const float g3 = static_cast<float>((vg >> (24 + shift)) & 0xfu);
        const uint32_t vu = __ldg(pu + q_off + k);
        const float u0 = static_cast<float>((vu >> (0 + shift)) & 0xfu);
        const float u1 = static_cast<float>((vu >> (8 + shift)) & 0xfu);
        const float u2 = static_cast<float>((vu >> (16 + shift)) & 0xfu);
        const float u3 = static_cast<float>((vu >> (24 + shift)) & 0xfu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i >= n) break;
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              e_in + static_cast<size_t>(rows[i]) * H + static_cast<size_t>(grp) * 32u) + k);
          sum_x[i] += (xv.x + xv.y) + (xv.z + xv.w);
          dot_g[i] = fmaf(g0, xv.x, fmaf(g1, xv.y, fmaf(g2, xv.z, fmaf(g3, xv.w, dot_g[i]))));
          dot_u[i] = fmaf(u0, xv.x, fmaf(u1, xv.y, fmaf(u2, xv.z, fmaf(u3, xv.w, dot_u[i]))));
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= n) break;
        acc_g[i] = fmaf(dg, dot_g[i], fmaf(-mng, sum_x[i], acc_g[i]));
        acc_u[i] = fmaf(du, dot_u[i], fmaf(-mnu, sum_x[i], acc_u[i]));
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i >= n) break;
      const float vg_out = g4_warp_sum(acc_g[i]);
      const float vu_out = g4_warp_sum(acc_u[i]);
      if (lane == 0) h_act_out[static_cast<size_t>(c0 + i) * exp_ff + o] = g4_gelu_tanh(vg_out) * vu_out;
    }
  }
}

__device__ __forceinline__ float g4_halfwarp_sum(float v) {
#pragma unroll
  for (int m = 8; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
  return v;
}

__global__ void __launch_bounds__(128, 6) k_g4_moe_down_q5_1_f32(
    int ng, int exp_ff, int H, size_t down_rb,
    const uint64_t* __restrict__ ptrs_down,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const float* __restrict__ h_act, float* __restrict__ z_out) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int hw = static_cast<int>(threadIdx.x) >> 4;
  const int hlane = static_cast<int>(threadIdx.x) & 15;
  const int o = static_cast<int>(blockIdx.x) * 8 + hw;
  if (o >= H) return;

  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ptrs_down[g]) + static_cast<size_t>(o) * down_rb;
  const int G = exp_ff >> 5;

  if (c_end - c_beg == 1) {
    const float* x_row = h_act + static_cast<size_t>(c_beg) * exp_ff;
    float acc = 0.0f;
    for (int grp = hlane; grp < G; grp += 16) {
      const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(grp) * 24u);
      const uint32_t w0 = __ldg(p + 0);
      const float d = vx::kern::f16f(w0 & 0xffffu);
      const float m = vx::kern::f16f(w0 >> 16);
      const uint32_t qh = __ldg(p + 1);
      const float4* xp = reinterpret_cast<const float4*>(x_row + static_cast<size_t>(grp) * 32u);
      float dot = 0.0f, sx = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t qs = __ldg(p + 2 + k);
        const float4 xlo = __ldg(xp + k);
        const float4 xhi = __ldg(xp + 4 + k);
        sx += ((xlo.x + xlo.y) + (xlo.z + xlo.w)) + ((xhi.x + xhi.y) + (xhi.z + xhi.w));
        const int j0 = k * 4;
        const uint32_t b0 = qs & 0xffu, b1 = (qs >> 8) & 0xffu, b2 = (qs >> 16) & 0xffu, b3 = (qs >> 24) & 0xffu;
        dot = fmaf(static_cast<float>((b0 & 0xfu) | (((qh >> (j0 + 0)) & 1u) << 4)), xlo.x, dot);
        dot = fmaf(static_cast<float>((b1 & 0xfu) | (((qh >> (j0 + 1)) & 1u) << 4)), xlo.y, dot);
        dot = fmaf(static_cast<float>((b2 & 0xfu) | (((qh >> (j0 + 2)) & 1u) << 4)), xlo.z, dot);
        dot = fmaf(static_cast<float>((b3 & 0xfu) | (((qh >> (j0 + 3)) & 1u) << 4)), xlo.w, dot);
        dot = fmaf(static_cast<float>((b0 >> 4) | (((qh >> (j0 + 16)) & 1u) << 4)), xhi.x, dot);
        dot = fmaf(static_cast<float>((b1 >> 4) | (((qh >> (j0 + 17)) & 1u) << 4)), xhi.y, dot);
        dot = fmaf(static_cast<float>((b2 >> 4) | (((qh >> (j0 + 18)) & 1u) << 4)), xhi.z, dot);
        dot = fmaf(static_cast<float>((b3 >> 4) | (((qh >> (j0 + 19)) & 1u) << 4)), xhi.w, dot);
      }
      acc = fmaf(d, dot, fmaf(m, sx, acc));
    }
    const float v = g4_halfwarp_sum(acc) * cell_w[c_beg];
    if (hlane == 0) atomicAdd(z_out + static_cast<size_t>(cell_row[c_beg]) * H + o, v);
    return;
  }

  for (int c0 = c_beg; c0 < c_end; c0 += 4) {
    const int n = (c_end - c0 < 4) ? (c_end - c0) : 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int grp = hlane; grp < G; grp += 16) {
      const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(grp) * 24u);
      const uint32_t w0 = __ldg(p + 0);
      const float d = vx::kern::f16f(w0 & 0xffffu);
      const float m = vx::kern::f16f(w0 >> 16);
      const uint32_t qh = __ldg(p + 1);
      float dot[4] = {0.f, 0.f, 0.f, 0.f};
      float sx[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t qs = __ldg(p + 2 + k);
        const int j0 = k * 4;
        const uint32_t b0 = qs & 0xffu, b1 = (qs >> 8) & 0xffu, b2 = (qs >> 16) & 0xffu, b3 = (qs >> 24) & 0xffu;
        const float l0 = static_cast<float>((b0 & 0xfu) | (((qh >> (j0 + 0)) & 1u) << 4));
        const float l1 = static_cast<float>((b1 & 0xfu) | (((qh >> (j0 + 1)) & 1u) << 4));
        const float l2 = static_cast<float>((b2 & 0xfu) | (((qh >> (j0 + 2)) & 1u) << 4));
        const float l3 = static_cast<float>((b3 & 0xfu) | (((qh >> (j0 + 3)) & 1u) << 4));
        const float h0 = static_cast<float>((b0 >> 4) | (((qh >> (j0 + 16)) & 1u) << 4));
        const float h1 = static_cast<float>((b1 >> 4) | (((qh >> (j0 + 17)) & 1u) << 4));
        const float h2 = static_cast<float>((b2 >> 4) | (((qh >> (j0 + 18)) & 1u) << 4));
        const float h3 = static_cast<float>((b3 >> 4) | (((qh >> (j0 + 19)) & 1u) << 4));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i >= n) break;
          const float4* xp = reinterpret_cast<const float4*>(
              h_act + static_cast<size_t>(c0 + i) * exp_ff + static_cast<size_t>(grp) * 32u);
          const float4 xlo = __ldg(xp + k);
          const float4 xhi = __ldg(xp + 4 + k);
          sx[i] += ((xlo.x + xlo.y) + (xlo.z + xlo.w)) + ((xhi.x + xhi.y) + (xhi.z + xhi.w));
          dot[i] = fmaf(l0, xlo.x, fmaf(l1, xlo.y, fmaf(l2, xlo.z, fmaf(l3, xlo.w, dot[i]))));
          dot[i] = fmaf(h0, xhi.x, fmaf(h1, xhi.y, fmaf(h2, xhi.z, fmaf(h3, xhi.w, dot[i]))));
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= n) break;
        acc[i] = fmaf(d, dot[i], fmaf(m, sx[i], acc[i]));
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i >= n) break;
      const float v = g4_halfwarp_sum(acc[i]) * cell_w[c0 + i];
      if (hlane == 0) atomicAdd(z_out + static_cast<size_t>(cell_row[c0 + i]) * H + o, v);
    }
  }
}

__device__ __forceinline__ void g4_load_q8_0_block(const uint8_t* blk, float& wd, uint32_t (&wq)[8]) {
  uint16_t d_bits;
  if ((reinterpret_cast<uintptr_t>(blk) & 3u) == 0u) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
    const uint32_t u0 = __ldg(p32 + 0), u1 = __ldg(p32 + 1), u2 = __ldg(p32 + 2), u3 = __ldg(p32 + 3);
    const uint32_t u4 = __ldg(p32 + 4), u5 = __ldg(p32 + 5), u6 = __ldg(p32 + 6), u7 = __ldg(p32 + 7);
    const uint32_t u8 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blk + 32)));
    d_bits = static_cast<uint16_t>(u0 & 0xFFFFu);
    wq[0] = __funnelshift_r(u0, u1, 16); wq[1] = __funnelshift_r(u1, u2, 16);
    wq[2] = __funnelshift_r(u2, u3, 16); wq[3] = __funnelshift_r(u3, u4, 16);
    wq[4] = __funnelshift_r(u4, u5, 16); wq[5] = __funnelshift_r(u5, u6, 16);
    wq[6] = __funnelshift_r(u6, u7, 16); wq[7] = __funnelshift_r(u7, u8, 16);
  } else {
    d_bits = __ldg(reinterpret_cast<const uint16_t*>(blk));
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2);
#pragma unroll
    for (int k = 0; k < 8; ++k) wq[k] = __ldg(p32 + k);
  }
  wd = __half2float(__ushort_as_half(d_bits));
}

__global__ void __launch_bounds__(128, 4) k_g4_moe_down_q8_0_f32(
    int ng, int exp_ff, int H, size_t down_rb,
    const uint64_t* __restrict__ ptrs_down,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const float* __restrict__ h_act, float* __restrict__ z_out) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 4 + warp;
  if (o >= H) return;

  const int c_beg = starts[g];
  const int c_end = starts[g + 1];
  if (c_beg >= c_end) return;

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ptrs_down[g]) + static_cast<size_t>(o) * down_rb;
  const int G = exp_ff >> 5;

  for (int c0 = c_beg; c0 < c_end; c0 += 4) {
    const int n = (c_end - c0 < 4) ? (c_end - c0) : 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int grp = lane; grp < G; grp += 32) {
      float wd;
      uint32_t wq[8];
      g4_load_q8_0_block(wrow + static_cast<size_t>(grp) * 34u, wd, wq);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= n) break;
        const float4* xp = reinterpret_cast<const float4*>(
            h_act + static_cast<size_t>(c0 + i) * exp_ff + static_cast<size_t>(grp) * 32u);
        float sub = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint32_t pk = wq[k];
          const float4 xv = __ldg(xp + k);
          sub = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xffu)), xv.x, sub);
          sub = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xffu)), xv.y, sub);
          sub = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xffu)), xv.z, sub);
          sub = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xffu)), xv.w, sub);
        }
        acc[i] = fmaf(sub, wd, acc[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i >= n) break;
      const float v = g4_warp_sum(acc[i]) * cell_w[c0 + i];
      if (lane == 0) atomicAdd(z_out + static_cast<size_t>(cell_row[c0 + i]) * H + o, v);
    }
  }
}

#define G4_DISPATCH_GGML(WTYPE, FN, ...)                                         \
  do {                                                                           \
    switch (static_cast<int>(WTYPE)) {                                           \
      case vx::kern::T_F32:        FN<vx::kern::T_F32>(__VA_ARGS__); break;      \
      case vx::kern::T_F16:        FN<vx::kern::T_F16>(__VA_ARGS__); break;      \
      case vx::kern::T_BF16:       FN<vx::kern::T_BF16>(__VA_ARGS__); break;     \
      case vx::kern::T_Q4_0:       FN<vx::kern::T_Q4_0>(__VA_ARGS__); break;     \
      case vx::kern::T_Q4_1:       FN<vx::kern::T_Q4_1>(__VA_ARGS__); break;     \
      case vx::kern::T_Q5_0:       FN<vx::kern::T_Q5_0>(__VA_ARGS__); break;     \
      case vx::kern::T_Q5_1:       FN<vx::kern::T_Q5_1>(__VA_ARGS__); break;     \
      case vx::kern::T_Q8_0:       FN<vx::kern::T_Q8_0>(__VA_ARGS__); break;     \
      case vx::kern::T_Q8_1:       FN<vx::kern::T_Q8_1>(__VA_ARGS__); break;     \
      case vx::kern::T_Q2_K:       FN<vx::kern::T_Q2_K>(__VA_ARGS__); break;     \
      case vx::kern::T_Q3_K:       FN<vx::kern::T_Q3_K>(__VA_ARGS__); break;     \
      case vx::kern::T_Q4_K:       FN<vx::kern::T_Q4_K>(__VA_ARGS__); break;     \
      case vx::kern::T_Q5_K:       FN<vx::kern::T_Q5_K>(__VA_ARGS__); break;     \
      case vx::kern::T_Q6_K:       FN<vx::kern::T_Q6_K>(__VA_ARGS__); break;     \
      case vx::kern::T_Q8_K:       FN<vx::kern::T_Q8_K>(__VA_ARGS__); break;     \
      case vx::kern::T_IQ1_S:      FN<vx::kern::T_IQ1_S>(__VA_ARGS__); break;    \
      case vx::kern::T_IQ1_M:      FN<vx::kern::T_IQ1_M>(__VA_ARGS__); break;    \
      case vx::kern::T_IQ2_XXS:    FN<vx::kern::T_IQ2_XXS>(__VA_ARGS__); break;  \
      case vx::kern::T_IQ2_XS:     FN<vx::kern::T_IQ2_XS>(__VA_ARGS__); break;   \
      case vx::kern::T_IQ2_S:      FN<vx::kern::T_IQ2_S>(__VA_ARGS__); break;    \
      case vx::kern::T_IQ3_XXS:    FN<vx::kern::T_IQ3_XXS>(__VA_ARGS__); break;  \
      case vx::kern::T_IQ3_S:      FN<vx::kern::T_IQ3_S>(__VA_ARGS__); break;    \
      case vx::kern::T_IQ4_NL:     FN<vx::kern::T_IQ4_NL>(__VA_ARGS__); break;   \
      case vx::kern::T_IQ4_XS:     FN<vx::kern::T_IQ4_XS>(__VA_ARGS__); break;   \
      case vx::kern::T_TQ1_0:      FN<vx::kern::T_TQ1_0>(__VA_ARGS__); break;    \
      case vx::kern::T_TQ2_0:      FN<vx::kern::T_TQ2_0>(__VA_ARGS__); break;    \
      case vx::kern::T_MXFP4:      FN<vx::kern::T_MXFP4>(__VA_ARGS__); break;    \
      case vx::kern::T_GGML_NVFP4: FN<vx::kern::T_GGML_NVFP4>(__VA_ARGS__); break;\
      case vx::kern::T_Q1_0:       FN<vx::kern::T_Q1_0>(__VA_ARGS__); break;     \
      case vx::kern::T_Q2_0:       FN<vx::kern::T_Q2_0>(__VA_ARGS__); break;     \
      default:                                                                   \
        vx::fail("gemma4: unsupported GGML weight type id {}",                   \
                 static_cast<uint32_t>(WTYPE));                                  \
    }                                                                            \
  } while (0)

template <int T>
void call_gemv(const uint8_t* W, size_t rb, const float* X, float* Y,
               int R, int M, int K, int ld_x, int ld_y, bool add_to_y, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const int grid = (M + 3) / 4;
  k_g4_gemv<T><<<grid, 128, 0, s>>>(W, rb, X, Y, R, M, K, ld_x, ld_y, add_to_y);
}

template <int T>
void call_dequant_f16(const uint8_t* W, size_t rb, int m0, int M_tile, int K,
                      __half* dst, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const int total_groups = M_tile * (K >> 5);
  k_g4_dequant_to_f16<T><<<(total_groups + 127) / 128, 128, 0, s>>>(W, rb, m0, M_tile, K, dst);
}

template <int T>
void call_embed(const uint8_t* W, size_t rb, const int32_t* tids, int R, int n_embd,
                int n_vocab, float scale, float* out, cudaStream_t s) {
  if ((n_embd % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: n_embd={} not divisible by GGML block size {} for type {}", n_embd, vx::kern::Fmt<T>::BE, T);
  }
  const int total = R * (n_embd >> 5);
  k_g4_embed_lookup<T><<<(total + 127) / 128, 128, 0, s>>>(W, rb, tids, R, n_embd, n_vocab, scale, out);
}

template <int T>
void call_moe_gate_up_same(int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
                           const uint64_t* pg, const uint64_t* pu,
                           const int32_t* starts, const int32_t* cell_row,
                           const float* e_in, float* h_act, cudaStream_t s) {
  if ((H % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: H={} not divisible by GGML block size {} for type {}", H, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((exp_ff + 3) / 4), static_cast<unsigned>(ng));
  k_g4_moe_gate_up_geglu_same<T><<<grid, 128, 0, s>>>(
      ng, H, exp_ff, gate_rb, up_rb, pg, pu, starts, cell_row, e_in, h_act);
}

template <int T>
void call_moe_proj(int ng, int K, int M, size_t rb, const uint64_t* ptrs,
                   const int32_t* starts, const int32_t* cell_row,
                   const float* x_in, float* y_out, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((M + 3) / 4), static_cast<unsigned>(ng));
  k_g4_moe_group_proj<T><<<grid, 128, 0, s>>>(ng, K, M, rb, ptrs, starts, cell_row, x_in, y_out);
}

template <int T>
void call_moe_down(int ng, int exp_ff, int H, size_t down_rb, bool atomic_out,
                   const uint64_t* pd, const int32_t* starts, const int32_t* cell_row,
                   const float* cell_w, const float* h_act, float* cell_out, float* z_out,
                   cudaStream_t s) {
  if ((exp_ff % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: exp_ff={} not divisible by GGML block size {} for type {}", exp_ff, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((H + 3) / 4), static_cast<unsigned>(ng));
  k_g4_moe_down<T><<<grid, 128, 0, s>>>(
      ng, exp_ff, H, down_rb, atomic_out, pd, starts, cell_row, cell_w, h_act, cell_out, z_out);
}

template <int T>
void call_moe_gate_up_same_tc_sm70(int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
                                   const uint64_t* pg, const uint64_t* pu,
                                   const int32_t* starts, const int32_t* cell_row,
                                   const float* e_in, float* h_act, int nz, cudaStream_t s) {
  if ((H % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: H={} not divisible by GGML block size {} for type {}", H, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((exp_ff + 63) / 64), static_cast<unsigned>(ng), static_cast<unsigned>(nz));
  k_g4_moe_gate_up_geglu_tc_sm70<T><<<grid, 128, 0, s>>>(
      ng, H, exp_ff, gate_rb, up_rb, pg, pu, starts, cell_row, e_in, h_act);
}

template <int T>
void call_moe_proj_tc_sm70(int ng, int K, int M, size_t rb, const uint64_t* ptrs,
                           const int32_t* starts, const int32_t* cell_row,
                           const float* x_in, float* y_out, int nz, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((M + 63) / 64), static_cast<unsigned>(ng), static_cast<unsigned>(nz));
  k_g4_moe_group_proj_tc_sm70<T><<<grid, 128, 0, s>>>(ng, K, M, rb, ptrs, starts, cell_row, x_in, y_out);
}

template <int T>
void call_moe_down_tc_sm70(int ng, int exp_ff, int H, size_t down_rb,
                           const uint64_t* pd, const int32_t* starts, const int32_t* cell_row,
                           const float* cell_w, const float* h_act, float* z_out, int nz, cudaStream_t s) {
  if ((exp_ff % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: exp_ff={} not divisible by GGML block size {} for type {}", exp_ff, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((H + 63) / 64), static_cast<unsigned>(ng), static_cast<unsigned>(nz));
  k_g4_moe_down_tc_sm70<T><<<grid, 128, 0, s>>>(
      ng, exp_ff, H, down_rb, pd, starts, cell_row, cell_w, h_act, z_out);
}

template <int T>
void call_moe_gate_up_same_mxfp8_sm120(int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
                                       const uint64_t* pg, const uint64_t* pu,
                                       const int32_t* starts, const int32_t* cell_row,
                                       const float* e_in, float* h_act, int nz, cudaStream_t s) {
  if ((H % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: H={} not divisible by GGML block size {} for type {}", H, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((exp_ff + 63) / 64), static_cast<unsigned>(ng), static_cast<unsigned>(nz));
  k_g4_moe_gate_up_geglu_mxfp8_sm120<T><<<grid, 128, 0, s>>>(
      ng, H, exp_ff, gate_rb, up_rb, pg, pu, starts, cell_row, e_in, h_act);
}

template <int T>
void call_moe_proj_mxfp8_sm120(int ng, int K, int M, size_t rb, const uint64_t* ptrs,
                               const int32_t* starts, const int32_t* cell_row,
                               const float* x_in, float* y_out, int nz, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((M + 127) / 128), static_cast<unsigned>(ng), static_cast<unsigned>(nz));
  k_g4_moe_group_proj_mxfp8_sm120<T><<<grid, 128, 0, s>>>(ng, K, M, rb, ptrs, starts, cell_row, x_in, y_out);
}

template <int T>
void call_moe_down_mxfp8_sm120(int ng, int exp_ff, int H, size_t down_rb,
                               const uint64_t* pd, const int32_t* starts, const int32_t* cell_row,
                               const float* cell_w, const float* h_act, float* z_out, int nz, cudaStream_t s) {
  if ((exp_ff % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: exp_ff={} not divisible by GGML block size {} for type {}", exp_ff, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((H + 127) / 128), static_cast<unsigned>(ng), static_cast<unsigned>(nz));
  k_g4_moe_down_mxfp8_sm120<T><<<grid, 128, 0, s>>>(
      ng, exp_ff, H, down_rb, pd, starts, cell_row, cell_w, h_act, z_out);
}

template <int T>
void call_moe_gate_up_same_tc(int ng, int H, int exp_ff, size_t gate_rb, size_t up_rb,
                              const uint64_t* pg, const uint64_t* pu,
                              const int32_t* starts, const int32_t* cell_row,
                              const float* e_in, float* h_act, cudaStream_t s) {
  if ((H % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: H={} not divisible by GGML block size {} for type {}", H, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((exp_ff + 63) / 64), static_cast<unsigned>(ng));
  k_g4_moe_gate_up_geglu_tc_sm86<T><<<grid, 128, 0, s>>>(
      ng, H, exp_ff, gate_rb, up_rb, pg, pu, starts, cell_row, e_in, h_act);
}

template <int T>
void call_moe_proj_tc(int ng, int K, int M, size_t rb, const uint64_t* ptrs,
                      const int32_t* starts, const int32_t* cell_row,
                      const float* x_in, float* y_out, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((M + 127) / 128), static_cast<unsigned>(ng));
  k_g4_moe_group_proj_tc_sm86<T><<<grid, 128, 0, s>>>(ng, K, M, rb, ptrs, starts, cell_row, x_in, y_out);
}

template <int T>
void call_moe_down_tc(int ng, int exp_ff, int H, size_t down_rb,
                      const uint64_t* pd, const int32_t* starts, const int32_t* cell_row,
                      const float* cell_w, const float* h_act, float* z_out, cudaStream_t s) {
  if ((exp_ff % vx::kern::Fmt<T>::BE) != 0) {
    vx::fail("gemma4: exp_ff={} not divisible by GGML block size {} for type {}", exp_ff, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((H + 127) / 128), static_cast<unsigned>(ng));
  k_g4_moe_down_tc_sm86<T><<<grid, 128, 0, s>>>(
      ng, exp_ff, H, down_rb, pd, starts, cell_row, cell_w, h_act, z_out);
}


__global__ void __launch_bounds__(256) k_g4_f32_to_f16_strided(
    const float* __restrict__ src, int ld_src, int R, int K, __half* __restrict__ dst) {
  const int64_t total = static_cast<int64_t>(R) * K;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / K);
  const int c = static_cast<int>(idx - static_cast<int64_t>(r) * K);
  dst[idx] = __float2half_rn(src[static_cast<size_t>(r) * ld_src + c]);
}

// ---- Elementwise & Norm Kernels ----
__global__ void __launch_bounds__(256) k_g4_rmsnorm(
    const float* __restrict__ x, const float* __restrict__ w_opt, float eps,
    float* __restrict__ out, int R, int D) {
  __shared__ float s_w[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* xr = x + static_cast<size_t>(r) * D;
  float* yr = out + static_cast<size_t>(r) * D;

  float sq = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float v = xr[d];
    sq = fmaf(v, v, sq);
  }
  sq = g4_warp_sum(sq);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_w[lane] : 0.0f;
    tot = g4_warp_sum(tot);
    if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_w[0];
  for (int d = tid; d < D; d += 256) {
    const float w = w_opt ? w_opt[d] : 1.0f;
    yr[d] = xr[d] * inv * w;
  }
}

__global__ void __launch_bounds__(256) k_g4_router_input_norm(
    const float* __restrict__ x, const float* __restrict__ scale_opt,
    float eps, float inv_sqrt_d, float* __restrict__ out, int R, int D) {
  __shared__ float s_w[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* xr = x + static_cast<size_t>(r) * D;
  float* yr = out + static_cast<size_t>(r) * D;

  float sq = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float v = xr[d];
    sq = fmaf(v, v, sq);
  }
  sq = g4_warp_sum(sq);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_w[lane] : 0.0f;
    tot = g4_warp_sum(tot);
    if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps) * inv_sqrt_d;
  }
  __syncthreads();
  const float factor = s_w[0];
  for (int d = tid; d < D; d += 256) {
    const float sc = scale_opt ? scale_opt[d] : 1.0f;
    yr[d] = xr[d] * factor * sc;
  }
}

__global__ void __launch_bounds__(256) k_g4_embed_lookup_fitq1_int8row(
    const uint8_t* __restrict__ u8, const uint16_t* __restrict__ scale_f16,
    const int32_t* __restrict__ tok_ids, int R, int H, int V,
    float embd_scale, float* __restrict__ out) {
  const int r = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || c >= H) return;
  int32_t tid = __ldg(tok_ids + r);
  if (tid < 0 || tid >= V) tid = 0;
  const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(__ldg(scale_f16 + tid))));
  const uint8_t q = __ldg(u8 + static_cast<int64_t>(tid) * H + c);
  out[static_cast<int64_t>(r) * H + c] = sc * (static_cast<float>(q) - 128.0f) * embd_scale;
}

__global__ void __launch_bounds__(256) k_g4_row_amax_f32(
    const float* __restrict__ X, float* __restrict__ row_amax, int R, int K) {
  __shared__ float s_w[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* xr = X + static_cast<size_t>(r) * K;
  float mx = 0.0f;
  for (int c = tid; c < K; c += 256) {
    mx = fmaxf(mx, fabsf(xr[c]));
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  if (lane == 0) s_w[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xFFFFFFFFu, tot, m));
    if (lane == 0) row_amax[r] = tot;
  }
}

__global__ void __launch_bounds__(256) k_g4_quantize_a8_with_amax(
    const float* __restrict__ X, const float* row_amax,
    int8_t* __restrict__ dst_i8, float* x_scale, int32_t* __restrict__ x_sum,
    int R, int K) {
  __shared__ int32_t s_w[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float amax = fmaxf(row_amax[r], 1e-8f);
  const float inv_s_q = 127.0f / amax;
  const float* xr = X + static_cast<size_t>(r) * K;
  int8_t* yr = dst_i8 + static_cast<size_t>(r) * K;
  int32_t sum = 0;
  for (int c = tid; c < K; c += 256) {
    const int q = max(-127, min(127, __float2int_rn(xr[c] * inv_s_q)));
    yr[c] = static_cast<int8_t>(q);
    sum += q;
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, m);
  if (lane == 0) s_w[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    int32_t tot = (lane < 8) ? s_w[lane] : 0;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
    if (lane == 0) {
      x_scale[r] = amax * (1.0f / 127.0f);
      x_sum[r] = tot;
    }
  }
}

__global__ void __launch_bounds__(256) k_g4_geglu(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) out[i] = g4_gelu_tanh(gate[i]) * up[i];
}

__global__ void __launch_bounds__(256) k_g4_geglu_fused_cells(
    const float* __restrict__ gate_up, float* __restrict__ act,
    int nc_max, int exp_ff, const int32_t* __restrict__ d_counts) {
  const int nc = d_counts ? d_counts[1] : nc_max;
  const int c = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
  if (c >= nc || j >= exp_ff) return;
  const int64_t base = static_cast<int64_t>(c) * (static_cast<int64_t>(exp_ff) * 2);
  const float g = gate_up[base + j];
  const float u = gate_up[base + exp_ff + j];
  act[static_cast<int64_t>(c) * exp_ff + j] = g4_gelu_tanh(g) * u;
}

__global__ void __launch_bounds__(256) k_g4_geglu_split_cells(
    const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ act,
    int nc_max, int exp_ff, const int32_t* __restrict__ d_counts) {
  const int nc = d_counts ? d_counts[1] : nc_max;
  const int c = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
  if (c >= nc || j >= exp_ff) return;
  const int64_t idx = static_cast<int64_t>(c) * exp_ff + j;
  act[idx] = g4_gelu_tanh(gate[idx]) * up[idx];
}

__global__ void __launch_bounds__(256) k_g4_swiglu(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) out[i] = g4_silu(gate[i]) * up[i];
}

__global__ void __launch_bounds__(256) k_g4_residual_postnorm(
    const float* __restrict__ base, const float* __restrict__ sub,
    const float* __restrict__ norm_w_opt, float eps, float layer_scale,
    float* __restrict__ dst, int R, int D) {
  __shared__ float s_w[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* br = base + static_cast<size_t>(r) * D;
  const float* sr = sub + static_cast<size_t>(r) * D;
  float* dr = dst + static_cast<size_t>(r) * D;

  float inv = 1.0f;
  if (norm_w_opt != nullptr) {
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
      const float v = sr[d];
      sq = fmaf(v, v, sq);
    }
    sq = g4_warp_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? s_w[lane] : 0.0f;
      tot = g4_warp_sum(tot);
      if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    inv = s_w[0];
  }
  for (int d = tid; d < D; d += 256) {
    const float s_norm = norm_w_opt ? (sr[d] * inv * norm_w_opt[d]) : sr[d];
    dr[d] = (br[d] + s_norm) * layer_scale;
  }
}

__global__ void __launch_bounds__(256) k_g4_add2(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) dst[i] = a[i] + b[i];
}

__global__ void __launch_bounds__(256) k_g4_softcap(float* __restrict__ logits, int64_t n, float softcap) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) {
    const float inv = 1.0f / softcap;
    logits[i] = softcap * tanhf(logits[i] * inv);
  }
}

__global__ void __launch_bounds__(256) k_g4_pack_tap_bf16(
    const float* __restrict__ x_f32, uint16_t* __restrict__ dst_bf16,
    int R, int D, int tap_idx, int n_taps) {
  const int64_t total = static_cast<int64_t>(R) * D;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / D);
  const int d = static_cast<int>(idx - static_cast<int64_t>(r) * D);
  const __nv_bfloat16 b = __float2bfloat16_rn(x_f32[idx]);
  uint16_t bits = 0;
  std::memcpy(&bits, &b, sizeof(bits));
  dst_bf16[(static_cast<size_t>(r) * n_taps + tap_idx) * D + d] = bits;
}

__global__ void __launch_bounds__(256) k_g4_unpack_bf16(
    const uint16_t* __restrict__ src, int64_t n, float* __restrict__ dst) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < n) {
    dst[idx] = __uint_as_float(static_cast<uint32_t>(src[idx]) << 16);
  }
}

__global__ void __launch_bounds__(256) k_g4_fill_rows(
    const float* __restrict__ row_vec, int n_rows, int D, float* __restrict__ dst) {
  const int64_t total = static_cast<int64_t>(n_rows) * D;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < total) dst[idx] = row_vec[idx % D];
}

// ---- Exact 256-pt Normalized Walsh-Hadamard Transform (self-inverse orthogonal: H^2 = I) ----
// Operates in-place on `buf[0..head_dim)` in 256-element blocks (1 block for hd=256, 2 blocks for hd=512).
// Called cooperatively by all 128 threads of a CTA (`tid` in 0..127).
__device__ __forceinline__ void g4_fwht256_inplace(float* buf, int head_dim, int tid) {
  if (head_dim < 256) return;
  const int n_blk = head_dim >> 8;  // 1 (hd=256) or 2 (hd=512)
  for (int b = 0; b < n_blk; ++b) {
    float* p = buf + (b << 8);
    // 8 butterfly stages: stride s = 1, 2, 4, 8, 16, 32, 64, 128.
    // Each of the 128 threads processes exactly 1 unique butterfly pair per stage!
#pragma unroll
    for (int stage = 0; stage < 8; ++stage) {
      const int half = 1 << stage;
      const int mask = half - 1;
      const int i0 = ((tid & ~mask) << 1) | (tid & mask);
      const int i1 = i0 + half;
      const float a = p[i0];
      const float c = p[i1];
      p[i0] = a + c;
      p[i1] = a - c;
      __syncthreads();
    }
    constexpr float kInvSqrt256 = 0.0625f;  // 1 / 16
    p[tid] *= kInvSqrt256;
    p[tid + 128] *= kInvSqrt256;
  }
  __syncthreads();
}

__device__ __forceinline__ bool g4_kv_k_uses_fwht(KvMode mode, int head_dim) {
  return (mode == KvMode::Q4) && (head_dim >= 256);
}

__device__ __forceinline__ bool g4_kv_v_uses_fwht(KvMode mode, int head_dim) {
  return (mode == KvMode::Q4 || mode == KvMode::K8V4) && (head_dim >= 256);
}

// ---- KV Store / Load Helpers for ALL 7 KvModes (hd in {128, 256, 512}) ----
__device__ __forceinline__ void g4_kv_store_vec(
    void* pool, void* scale_pool, int64_t e0, int head_dim,
    bool is_k, KvMode mode, const float* s_vec, int tid) {
  // tid in [0..127] (4 warps)
  const bool store_f32 = (mode == KvMode::F32) || (is_k && mode == KvMode::K32V16);
  const bool store_f16 = (mode == KvMode::F16) || (!is_k && mode == KvMode::K32V16) ||
                         (is_k && mode == KvMode::K16V8);
  const bool store_i8 = (mode == KvMode::Int8) || (!is_k && mode == KvMode::K16V8) ||
                        (is_k && mode == KvMode::K8V4);
  // else Q4 (mode == Q4 || (!is_k && mode == K8V4))

  if (store_f32) {
    float* dst = static_cast<float*>(pool) + e0;
    for (int d = tid; d < head_dim; d += 128) dst[d] = s_vec[d];
  } else if (store_f16) {
    __half* dst = static_cast<__half*>(pool) + e0;
    for (int d = tid; d < head_dim; d += 128) dst[d] = __float2half_rn(s_vec[d]);
  } else if (store_i8) {
    int8_t* codes = static_cast<int8_t*>(pool) + e0;
    __half* scales = static_cast<__half*>(scale_pool) + (e0 >> 6);
    const int n_grp = head_dim >> 6;  // 2, 4, or 8 groups of 64
    // One thread per group computes exact amax -> scale (fast, clean, works for hd=128/256/512)
    if (tid < n_grp) {
      float amax = 0.0f;
      const int base = tid << 6;
      for (int k = 0; k < 64; ++k) amax = fmaxf(amax, fabsf(s_vec[base + k]));
      const uint16_t sb = vx::kern::kvq8_scale_bits(amax);
      const float sc = __half2float(__ushort_as_half(sb));
      scales[tid] = __ushort_as_half(sb);
      for (int k = 0; k < 64; ++k) codes[base + k] = vx::kern::kvq8_code(s_vec[base + k], sc);
    }
  } else {
    // Q4: 16-element NVFP4 micro-scale groups (1 E4M3 scale byte / 16 elems, 2 nibbles / byte)
    uint8_t* codes = static_cast<uint8_t*>(pool) + (e0 >> 1);
    uint8_t* scales = static_cast<uint8_t*>(scale_pool) + (e0 >> 4);
    const int n_grp = head_dim >> 4;  // 8, 16, or 32 groups of 16
    if (tid < n_grp) {
      float amax = 0.0f;
      const int base = tid << 4;
      for (int k = 0; k < 16; ++k) amax = fmaxf(amax, fabsf(s_vec[base + k]));
      const uint8_t sb = vx::kern::kvq4_scale_byte(amax);
      const float sc = vx::kern::kvq4_scale_f32(sb);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      scales[tid] = sb;
      for (int k = 0; k < 8; ++k) {
        const uint32_t c0 = vx::kern::kvq4_e2m1_code(s_vec[base + 2 * k] * inv);
        const uint32_t c1 = vx::kern::kvq4_e2m1_code(s_vec[base + 2 * k + 1] * inv);
        codes[(base >> 1) + k] = static_cast<uint8_t>(c0 | (c1 << 4));
      }
    }
  }
}

__device__ __forceinline__ float g4_kv_load_elem(
    const void* pool, const void* scale_pool, int64_t e, bool is_k, KvMode mode) {
  const bool is_f32 = (mode == KvMode::F32) || (is_k && mode == KvMode::K32V16);
  const bool is_f16 = (mode == KvMode::F16) || (!is_k && mode == KvMode::K32V16) ||
                      (is_k && mode == KvMode::K16V8);
  const bool is_i8 = (mode == KvMode::Int8) || (!is_k && mode == KvMode::K16V8) ||
                     (is_k && mode == KvMode::K8V4);
  if (is_f32) {
    return __ldg(static_cast<const float*>(pool) + e);
  }
  if (is_f16) {
    return __half2float(__ldg(static_cast<const __half*>(pool) + e));
  }
  if (is_i8) {
    const int8_t c = __ldg(static_cast<const int8_t*>(pool) + e);
    const float sc = __half2float(__ldg(static_cast<const __half*>(scale_pool) + (e >> 6)));
    return static_cast<float>(c) * (isfinite(sc) ? sc : 0.0f);
  }
  // Q4 NVFP4 E2M1 + E4M3 micro-scale
  const uint8_t packed = __ldg(static_cast<const uint8_t*>(pool) + (e >> 1));
  const uint32_t nib = (e & 1) ? ((packed >> 4) & 0xFu) : (packed & 0xFu);
  const uint8_t sb = __ldg(static_cast<const uint8_t*>(scale_pool) + (e >> 4));
  const float sc = vx::kern::kvq4_scale_f32(sb);
  return vx::kern::kvq4_e2m1_val14(nib) * (sc * 16384.0f);
}

// ---- QKV Prep + NeoX / Proportional RoPE + K==V + Weightless V-Norm + KV Cache Write ----
// Grid: (n_head_q + n_head_kv, R), Block: 128 threads (4 warps)
__global__ void __launch_bounds__(128) k_g4_qkv_prep_and_kv_write(
    float* __restrict__ q_io,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in_opt,
    const float* __restrict__ q_norm_w_opt,
    const float* __restrict__ k_norm_w_opt,
    const float* __restrict__ rope_freqs_opt,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_ids,
    int R, int n_head_q, int n_head_kv, int head_dim, int half_rope,
    float rope_base, bool prop_rope_denom, float rms_eps,
    bool v_norm_noweight, bool is_swa, int kv_cap,
    KvMode kv_mode,
    void* __restrict__ kv_k_pool, void* __restrict__ kv_v_pool,
    void* __restrict__ kv_k_scale_pool, void* __restrict__ kv_v_scale_pool) {
  __shared__ float s_vec[512];
  __shared__ float s_vec2[512];
  __shared__ float s_w[4];

  const int h = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || h >= n_head_q + n_head_kv) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int pos = pos_ids[r];
  const int half_dim = head_dim >> 1;
  const float denom = static_cast<float>(prop_rope_denom ? head_dim : (2 * half_rope));
  const float neg_log_base = -logf(rope_base) / fmaxf(1.0f, denom);

  auto apply_norm_inplace = [&](float* buf, const float* nw_opt) {
    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
      const float v = buf[d];
      sq = fmaf(v, v, sq);
    }
    sq = g4_warp_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 4) ? s_w[lane] : 0.0f;
      tot = g4_warp_sum(tot);
      if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    for (int d = tid; d < head_dim; d += 128) {
      const float w = nw_opt ? nw_opt[d] : 1.0f;
      buf[d] = buf[d] * inv * w;
    }
    __syncthreads();
  };

  auto apply_rope_inplace = [&](float* buf) {
    for (int p = tid; p < half_rope; p += 128) {
      float freq = expf(neg_log_base * static_cast<float>(2 * p));
      if (rope_freqs_opt != nullptr) {
        const float rf = rope_freqs_opt[p];
        freq = (isfinite(rf) && rf > 0.0f && rf < 1e15f) ? (freq / rf) : 0.0f;
      }
      if (freq == 0.0f) continue;
      const float ang = static_cast<float>(pos) * freq;
      float s, c;
      __sincosf(ang, &s, &c);
      const float x0 = buf[p];
      const float x1 = buf[p + half_dim];
      buf[p] = x0 * c - x1 * s;
      buf[p + half_dim] = x1 * c + x0 * s;
    }
    __syncthreads();
  };

  if (h < n_head_q) {
    // Query head h: q_norm + NeoX/proportional RoPE (+ 256-pt FWHT in Q4 mode so Q·K stays exact!) -> write back to q_io
    float* qh = q_io + (static_cast<size_t>(r) * n_head_q + h) * head_dim;
    for (int d = tid; d < head_dim; d += 128) s_vec[d] = qh[d];
    __syncthreads();
    if (q_norm_w_opt != nullptr) apply_norm_inplace(s_vec, q_norm_w_opt);
    apply_rope_inplace(s_vec);
    if (g4_kv_k_uses_fwht(kv_mode, head_dim)) g4_fwht256_inplace(s_vec, head_dim, tid);
    for (int d = tid; d < head_dim; d += 128) qh[d] = s_vec[d];
  } else {
    // KV head hkv: K (k_norm + RoPE) AND V (from v_in_opt or raw k_in when K==V, + weightless V-norm) -> KV cache
    const int hkv = h - n_head_q;
    const float* kh = k_in + (static_cast<size_t>(r) * n_head_kv + hkv) * head_dim;
    const float* vh = v_in_opt ? (v_in_opt + (static_cast<size_t>(r) * n_head_kv + hkv) * head_dim) : kh;
    for (int d = tid; d < head_dim; d += 128) {
      s_vec[d] = kh[d];
      s_vec2[d] = vh[d];  // Captures raw K BEFORE k_norm/RoPE when K == V!
    }
    __syncthreads();
    if (k_norm_w_opt != nullptr) apply_norm_inplace(s_vec, k_norm_w_opt);
    apply_rope_inplace(s_vec);
    if (v_norm_noweight) apply_norm_inplace(s_vec2, nullptr);
    if (g4_kv_k_uses_fwht(kv_mode, head_dim)) g4_fwht256_inplace(s_vec, head_dim, tid);
    if (g4_kv_v_uses_fwht(kv_mode, head_dim)) g4_fwht256_inplace(s_vec2, head_dim, tid);

    const int slot = slot_ids[r];
    const int kv_pos = is_swa ? (pos % kv_cap) : pos;
    const int64_t e0 = ((static_cast<int64_t>(slot) * kv_cap + kv_pos) * n_head_kv + hkv) * head_dim;
    g4_kv_store_vec(kv_k_pool, kv_k_scale_pool, e0, head_dim, /*is_k=*/true, kv_mode, s_vec, tid);
    g4_kv_store_vec(kv_v_pool, kv_v_scale_pool, e0, head_dim, /*is_k=*/false, kv_mode, s_vec2, tid);
  }
}


// =================================================================================================
// Ampere+ (sm_80/sm_86/sm_89/sm_120a) Tensor Core FlashPrefill (`HD in {128, 256, 512}`, KvMode::F16)
//   - Register-resident Q (`uint32_t q_frag[8][4]`, 0 s_Q SMEM!)
//   - D_W = 128 dims/warp (`O` = 64 regs/thread -> ZERO register spills even on HD = 512!)
//   - Shared s_KV[32][HD + 8] reused for K then V (`8.5 / 24.5 / 40.5 KiB <= 48 KiB` default SMEM!)
//   - Handles SWA physical ring wrap (`kv_pos = is_swa ? (t % kv_cap) : t`) & causal/SWA masking!
// =================================================================================================
template <int HD>
__global__ void __launch_bounds__(128) k_g4_flash_prefill_sm86(
    const float* __restrict__ q_in,
    const __half* __restrict__ kv_k_pool,
    const __half* __restrict__ kv_v_pool,
    int slot, int pos0, int R, int n_head_q, int n_head_kv,
    float attn_scale, bool is_swa, int sliding_window, int kv_cap,
    float* __restrict__ attn_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static_assert(HD == 128 || HD == 256 || HD == 512, "HD must be 128, 256, or 512");
  constexpr int W_D = HD / 128;
  constexpr int W_M = 4 / W_D;
  constexpr int BM = W_M * 16;
  constexpr int BN = 32;
  constexpr int kU4PerRow = HD / 8;
  constexpr int kTotalU4 = BN * kU4PerRow;
  constexpr int kSSM = (W_D > 1) ? W_M : 1;
  constexpr int kSSW = (W_D > 1) ? W_D : 1;
  constexpr int kSSRows = (W_D > 1) ? 16 : 1;
  constexpr int kSSCols = (W_D > 1) ? 32 : 1;

  __shared__ alignas(16) __half s_KV[BN][HD + 8];
  __shared__ float s_S[kSSM][kSSW][kSSRows][kSSCols];

  const int hq = static_cast<int>(blockIdx.x);
  const int q_base = static_cast<int>(blockIdx.y) * BM;
  if (hq >= n_head_q || q_base >= R) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / W_D;
  const int wd = warp % W_D;
  const int d_off = wd * 128;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;

  const int gqa = n_head_q / n_head_kv;
  const int hkv = hq / gqa;
  const int bm_eff = (R - q_base < BM) ? (R - q_base) : BM;

  const int q_row0 = q_base + wm * 16 + grp_l;
  const int q_row1 = q_row0 + 8;

  uint32_t q_frag[8][4];
  const float* qp0 = (q_row0 < R) ? (q_in + (static_cast<size_t>(q_row0) * n_head_q + hq) * HD + d_off) : nullptr;
  const float* qp1 = (q_row1 < R) ? (q_in + (static_cast<size_t>(q_row1) * n_head_q + hq) * HD + d_off) : nullptr;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    const int k_off = kt * 16;
    if (qp0 != nullptr) {
      q_frag[kt][0] = g4_pack_h2_f32(qp0[k_off + 2 * t_l], qp0[k_off + 2 * t_l + 1]);
      q_frag[kt][2] = g4_pack_h2_f32(qp0[k_off + 2 * t_l + 8], qp0[k_off + 2 * t_l + 9]);
    } else {
      q_frag[kt][0] = 0u;
      q_frag[kt][2] = 0u;
    }
    if (qp1 != nullptr) {
      q_frag[kt][1] = g4_pack_h2_f32(qp1[k_off + 2 * t_l], qp1[k_off + 2 * t_l + 1]);
      q_frag[kt][3] = g4_pack_h2_f32(qp1[k_off + 2 * t_l + 8], qp1[k_off + 2 * t_l + 9]);
    } else {
      q_frag[kt][1] = 0u;
      q_frag[kt][3] = 0u;
    }
  }

  float o_acc[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m0 = -1e38f, l0 = 0.0f;
  float m1 = -1e38f, l1 = 0.0f;

  const int qpos0 = pos0 + q_row0;
  const int qpos1 = pos0 + q_row1;
  const int tmin0 = (is_swa && sliding_window > 0) ? max(0, qpos0 - sliding_window + 1) : 0;
  const int tmin1 = (is_swa && sliding_window > 0) ? max(0, qpos1 - sliding_window + 1) : 0;

  const int tile_t_min = (is_swa && sliding_window > 0) ? max(0, pos0 + q_base - sliding_window + 1) : 0;
  const int tile_t_max = pos0 + q_base + bm_eff - 1;

  const uint4* k_pool4 = reinterpret_cast<const uint4*>(kv_k_pool);
  const uint4* v_pool4 = reinterpret_cast<const uint4*>(kv_v_pool);
  const int64_t slot_base = static_cast<int64_t>(slot) * kv_cap;

  for (int k_tile = tile_t_min; k_tile <= tile_t_max; k_tile += BN) {
    for (int idx = tid; idx < kTotalU4; idx += 128) {
      const int kj = idx / kU4PerRow;
      const int u = idx - kj * kU4PerRow;
      const int t_pos = k_tile + kj;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (t_pos <= tile_t_max) {
        const int kv_pos = is_swa ? (t_pos % kv_cap) : t_pos;
        const int64_t row4 = ((slot_base + kv_pos) * n_head_kv + hkv) * kU4PerRow;
        val = __ldg(k_pool4 + row4 + u);
      }
      reinterpret_cast<uint4*>(s_KV[kj])[u] = val;
    }
    __syncthreads();

    float sc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const uint32_t* kr = reinterpret_cast<const uint32_t*>(&s_KV[nt * 8 + grp_l][d_off + kt * 16]);
        const uint32_t b0 = kr[t_l];
        const uint32_t b1 = kr[t_l + 4];
        g4_mma_m16n8k16(c0, c1, c2, c3, q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], b0, b1);
      }
      sc[nt][0] = c0; sc[nt][1] = c1; sc[nt][2] = c2; sc[nt][3] = c3;
    }

    if constexpr (W_D > 1) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0_i = nt * 8 + 2 * t_l;
        s_S[wm][wd][grp_l][c0_i] = sc[nt][0];
        s_S[wm][wd][grp_l][c0_i + 1] = sc[nt][1];
        s_S[wm][wd][grp_l + 8][c0_i] = sc[nt][2];
        s_S[wm][wd][grp_l + 8][c0_i + 1] = sc[nt][3];
      }
      __syncthreads();
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0_i = nt * 8 + 2 * t_l;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int u = 0; u < W_D; ++u) {
          s0 += s_S[wm][u][grp_l][c0_i];
          s1 += s_S[wm][u][grp_l][c0_i + 1];
          s2 += s_S[wm][u][grp_l + 8][c0_i];
          s3 += s_S[wm][u][grp_l + 8][c0_i + 1];
        }
        sc[nt][0] = s0 * attn_scale;
        sc[nt][1] = s1 * attn_scale;
        sc[nt][2] = s2 * attn_scale;
        sc[nt][3] = s3 * attn_scale;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        sc[nt][0] *= attn_scale; sc[nt][1] *= attn_scale;
        sc[nt][2] *= attn_scale; sc[nt][3] *= attn_scale;
      }
    }

    float rm0 = -1e38f;
    float rm1 = -1e38f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int tk0 = k_tile + nt * 8 + 2 * t_l;
      const int tk1 = tk0 + 1;
      if (q_row0 >= R || tk0 > qpos0 || tk0 < tmin0 || tk0 > tile_t_max) sc[nt][0] = -1e38f;
      if (q_row0 >= R || tk1 > qpos0 || tk1 < tmin0 || tk1 > tile_t_max) sc[nt][1] = -1e38f;
      if (q_row1 >= R || tk0 > qpos1 || tk0 < tmin1 || tk0 > tile_t_max) sc[nt][2] = -1e38f;
      if (q_row1 >= R || tk1 > qpos1 || tk1 < tmin1 || tk1 > tile_t_max) sc[nt][3] = -1e38f;
      rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
      rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
    }
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

    float alpha0 = 1.0f, m_new0 = m0;
    if (rm0 > -1e37f) {
      m_new0 = fmaxf(m0, rm0);
      alpha0 = (l0 > 0.0f) ? __expf(m0 - m_new0) : 0.0f;
    }
    float alpha1 = 1.0f, m_new1 = m1;
    if (rm1 > -1e37f) {
      m_new1 = fmaxf(m1, rm1);
      alpha1 = (l1 > 0.0f) ? __expf(m1 - m_new1) : 0.0f;
    }

#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
      o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
    }

    float rl0 = 0.0f, rl1 = 0.0f;
    float p_val[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      p_val[nt][0] = (sc[nt][0] > -1e37f) ? __expf(sc[nt][0] - m_new0) : 0.0f;
      p_val[nt][1] = (sc[nt][1] > -1e37f) ? __expf(sc[nt][1] - m_new0) : 0.0f;
      p_val[nt][2] = (sc[nt][2] > -1e37f) ? __expf(sc[nt][2] - m_new1) : 0.0f;
      p_val[nt][3] = (sc[nt][3] > -1e37f) ? __expf(sc[nt][3] - m_new1) : 0.0f;
      rl0 += p_val[nt][0] + p_val[nt][1];
      rl1 += p_val[nt][2] + p_val[nt][3];
    }
    rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 1);
    rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 2);
    rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 1);
    rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 2);
    if (rm0 > -1e37f) { l0 = l0 * alpha0 + rl0; m0 = m_new0; }
    if (rm1 > -1e37f) { l1 = l1 * alpha1 + rl1; m1 = m_new1; }

    uint32_t p_a[2][4];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      p_a[kt][0] = g4_pack_h2_f32(p_val[2 * kt][0], p_val[2 * kt][1]);
      p_a[kt][1] = g4_pack_h2_f32(p_val[2 * kt][2], p_val[2 * kt][3]);
      p_a[kt][2] = g4_pack_h2_f32(p_val[2 * kt + 1][0], p_val[2 * kt + 1][1]);
      p_a[kt][3] = g4_pack_h2_f32(p_val[2 * kt + 1][2], p_val[2 * kt + 1][3]);
    }

    __syncthreads();
    for (int idx = tid; idx < kTotalU4; idx += 128) {
      const int kj = idx / kU4PerRow;
      const int u = idx - kj * kU4PerRow;
      const int t_pos = k_tile + kj;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (t_pos <= tile_t_max) {
        const int kv_pos = is_swa ? (t_pos % kv_cap) : t_pos;
        const int64_t row4 = ((slot_base + kv_pos) * n_head_kv + hkv) * kU4PerRow;
        val = __ldg(v_pool4 + row4 + u);
      }
      reinterpret_cast<uint4*>(s_KV[kj])[u] = val;
    }
    __syncthreads();

#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int kr0 = kt * 16 + 2 * t_l;
      const int kr1 = kr0 + 8;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int d_col = d_off + nt * 8 + grp_l;
        const uint32_t vb0 = g4_pack_h2_raw(s_KV[kr0][d_col], s_KV[kr0 + 1][d_col]);
        const uint32_t vb1 = g4_pack_h2_raw(s_KV[kr1][d_col], s_KV[kr1 + 1][d_col]);
        g4_mma_m16n8k16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                        p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0, vb1);
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (q_row0 < R) {
    float* out0 = attn_out + (static_cast<size_t>(q_row0) * n_head_q + hq) * HD + d_off;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      out0[nt * 8 + 2 * t_l] = o_acc[nt][0] * inv_l0;
      out0[nt * 8 + 2 * t_l + 1] = o_acc[nt][1] * inv_l0;
    }
  }
  if (q_row1 < R) {
    float* out1 = attn_out + (static_cast<size_t>(q_row1) * n_head_q + hq) * HD + d_off;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      out1[nt * 8 + 2 * t_l] = o_acc[nt][2] * inv_l1;
      out1[nt * 8 + 2 * t_l + 1] = o_acc[nt][3] * inv_l1;
    }
  }
#else
  (void)q_in; (void)kv_k_pool; (void)kv_v_pool; (void)slot; (void)pos0; (void)R;
  (void)n_head_q; (void)n_head_kv; (void)attn_scale; (void)is_swa; (void)sliding_window;
  (void)kv_cap; (void)attn_out;
#endif
}

// =================================================================================================
// Volta sm_70 Native HMMA.884 FlashPrefill (`HD in {128, 256, 512}`, KvMode::F16)
//   - W_D = HD/128, W_M = 4/W_D, BM = W_M * 8 (32/16/8 query rows/CTA), BN = 32 KV tokens
//   - Static SMEM <= 46.8 KiB even on HD=512 (zero dynamic opt-in!) & zero register spills!
// =================================================================================================
template <int HD>
__global__ void __launch_bounds__(128) k_g4_flash_prefill_sm70(
    const float* __restrict__ q_in,
    const __half* __restrict__ kv_k_pool,
    const __half* __restrict__ kv_v_pool,
    int slot, int pos0, int R, int n_head_q, int n_head_kv,
    float attn_scale, bool is_swa, int sliding_window, int kv_cap,
    float* __restrict__ attn_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  static_assert(HD == 128 || HD == 256 || HD == 512, "HD must be 128, 256, or 512");
  constexpr int W_D = HD / 128;
  constexpr int W_M = 4 / W_D;
  constexpr int BM = W_M * 8;
  constexpr int BN = 32;
  constexpr int kU4PerRow = HD / 8;
  constexpr int kTotalU4 = BN * kU4PerRow;
  constexpr int kSSM = (W_D > 1) ? W_M : 1;
  constexpr int kSSW = (W_D > 1) ? W_D : 1;
  constexpr int kSSRows = (W_D > 1) ? 8 : 1;
  constexpr int kSSCols = (W_D > 1) ? 32 : 1;

  __shared__ alignas(16) __half s_Q[BM][HD + 8];
  __shared__ alignas(16) __half s_KV[BN][HD + 8];
  __shared__ float s_S[kSSM][kSSW][kSSRows][kSSCols];
  __shared__ alignas(16) __half s_P[W_M][8][36];

  const int hq = static_cast<int>(blockIdx.x);
  const int q_base = static_cast<int>(blockIdx.y) * BM;
  if (hq >= n_head_q || q_base >= R) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / W_D;
  const int wd = warp % W_D;
  const int d_off = wd * 128;
  const int qp = (lane >> 2) & 3;
  const int hi = lane >> 4;
  const int jj = (lane & 3) + 4 * hi;
  const int crow = (lane & 1) + 4 * hi;
  const int ccol = lane & 2;

  const int gqa = n_head_q / n_head_kv;
  const int hkv = hq / gqa;
  const int bm_eff = (R - q_base < BM) ? (R - q_base) : BM;

  // Stage Q[BM][HD] into SMEM once
  const int q_f4_per_row = HD / 4;
  const int total_q_f4 = BM * q_f4_per_row;
  for (int idx = tid; idx < total_q_f4; idx += 128) {
    const int qr = idx / q_f4_per_row;
    const int f4 = idx - qr * q_f4_per_row;
    __half2* dst2 = reinterpret_cast<__half2*>(&s_Q[qr][f4 * 4]);
    if (q_base + qr < R) {
      const float4 qv = __ldg(reinterpret_cast<const float4*>(
          q_in + (static_cast<size_t>(q_base + qr) * n_head_q + hq) * HD) + f4);
      dst2[0] = __floats2half2_rn(qv.x, qv.y);
      dst2[1] = __floats2half2_rn(qv.z, qv.w);
    } else {
      dst2[0] = __floats2half2_rn(0.f, 0.f);
      dst2[1] = __floats2half2_rn(0.f, 0.f);
    }
  }
  __syncthreads();

  float o_acc[4][8];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[dt][e] = 0.0f;
  }
  float m0 = -1e38f, l0 = 0.0f;
  float m1 = -1e38f, l1 = 0.0f;

  const int q_row0 = q_base + wm * 8 + crow;
  const int q_row1 = q_row0 + 2;
  const int qpos0 = pos0 + q_row0;
  const int qpos1 = pos0 + q_row1;
  const int tmin0 = (is_swa && sliding_window > 0) ? max(0, qpos0 - sliding_window + 1) : 0;
  const int tmin1 = (is_swa && sliding_window > 0) ? max(0, qpos1 - sliding_window + 1) : 0;

  const int tile_t_min = (is_swa && sliding_window > 0) ? max(0, pos0 + q_base - sliding_window + 1) : 0;
  const int tile_t_max = pos0 + q_base + bm_eff - 1;

  const uint4* k_pool4 = reinterpret_cast<const uint4*>(kv_k_pool);
  const uint4* v_pool4 = reinterpret_cast<const uint4*>(kv_v_pool);
  const int64_t slot_base = static_cast<int64_t>(slot) * kv_cap;

  for (int k_tile = tile_t_min; k_tile <= tile_t_max; k_tile += BN) {
    for (int idx = tid; idx < kTotalU4; idx += 128) {
      const int kj = idx / kU4PerRow;
      const int u = idx - kj * kU4PerRow;
      const int t_pos = k_tile + kj;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (t_pos <= tile_t_max) {
        const int kv_pos = is_swa ? (t_pos % kv_cap) : t_pos;
        const int64_t row4 = ((slot_base + kv_pos) * n_head_kv + hkv) * kU4PerRow;
        val = __ldg(k_pool4 + row4 + u);
      }
      reinterpret_cast<uint4*>(s_KV[kj])[u] = val;
    }
    __syncthreads();

    float sc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int qr_loc = wm * 8 + jj;
    const int kr_loc = qp * 8 + jj;
#pragma unroll 8
    for (int ks = 0; ks < 32; ++ks) {
      const int d_k = d_off + ks * 4;
      const uint2 qa = *reinterpret_cast<const uint2*>(&s_Q[qr_loc][d_k]);
      const uint2 kb = *reinterpret_cast<const uint2*>(&s_KV[kr_loc][d_k]);
      g4_mma_m8n8k4_sm70(sc, qa, kb);
    }

    if constexpr (W_D > 1) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int ri = crow + 2 * ((e >> 1) & 1);
        const int cj = qp * 8 + ccol + (e & 1) + 4 * (e >> 2);
        s_S[wm][wd][ri][cj] = sc[e];
      }
      __syncthreads();
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int ri = crow + 2 * ((e >> 1) & 1);
        const int cj = qp * 8 + ccol + (e & 1) + 4 * (e >> 2);
        float tot = 0.0f;
#pragma unroll
        for (int u = 0; u < W_D; ++u) tot += s_S[wm][u][ri][cj];
        sc[e] = tot * attn_scale;
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) sc[e] *= attn_scale;
    }

    float rm0 = -1e38f;
    float rm1 = -1e38f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int cj = qp * 8 + ccol + (e & 1) + 4 * (e >> 2);
      const int tk = k_tile + cj;
      if (((e >> 1) & 1) == 0) {
        if (q_row0 >= R || tk > qpos0 || tk < tmin0 || tk > tile_t_max) sc[e] = -1e38f;
        rm0 = fmaxf(rm0, sc[e]);
      } else {
        if (q_row1 >= R || tk > qpos1 || tk < tmin1 || tk > tile_t_max) sc[e] = -1e38f;
        rm1 = fmaxf(rm1, sc[e]);
      }
    }
    // Reduce across all 8 lanes sharing the same `crow` (masks 2, 4, 8 cover ccol and qp!)
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));

    float alpha0 = 1.0f, m_new0 = m0;
    if (rm0 > -1e37f) {
      m_new0 = fmaxf(m0, rm0);
      alpha0 = (l0 > 0.0f) ? __expf(m0 - m_new0) : 0.0f;
    }
    float alpha1 = 1.0f, m_new1 = m1;
    if (rm1 > -1e37f) {
      m_new1 = fmaxf(m1, rm1);
      alpha1 = (l1 > 0.0f) ? __expf(m1 - m_new1) : 0.0f;
    }

#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
      o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
      o_acc[dt][4] *= alpha0; o_acc[dt][5] *= alpha0;
      o_acc[dt][6] *= alpha1; o_acc[dt][7] *= alpha1;
    }

    float rl0 = 0.0f, rl1 = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int ri = crow + 2 * ((e >> 1) & 1);
      const int cj = qp * 8 + ccol + (e & 1) + 4 * (e >> 2);
      float pv = 0.0f;
      if (((e >> 1) & 1) == 0) {
        pv = (sc[e] > -1e37f) ? __expf(sc[e] - m_new0) : 0.0f;
        rl0 += pv;
      } else {
        pv = (sc[e] > -1e37f) ? __expf(sc[e] - m_new1) : 0.0f;
        rl1 += pv;
      }
      if (wd == 0) s_P[wm][ri][cj] = __float2half_rn(pv);
    }
    rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 2);
    rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 4);
    rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 8);
    rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 2);
    rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 4);
    rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 8);
    if (rm0 > -1e37f) { l0 = l0 * alpha0 + rl0; m0 = m_new0; }
    if (rm1 > -1e37f) { l1 = l1 * alpha1 + rl1; m1 = m_new1; }

    __syncthreads();
    for (int idx = tid; idx < kTotalU4; idx += 128) {
      const int kj = idx / kU4PerRow;
      const int u = idx - kj * kU4PerRow;
      const int t_pos = k_tile + kj;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (t_pos <= tile_t_max) {
        const int kv_pos = is_swa ? (t_pos % kv_cap) : t_pos;
        const int64_t row4 = ((slot_base + kv_pos) * n_head_kv + hkv) * kU4PerRow;
        val = __ldg(v_pool4 + row4 + u);
      }
      reinterpret_cast<uint4*>(s_KV[kj])[u] = val;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int k0 = ks * 4;
      const uint2 pa = *reinterpret_cast<const uint2*>(&s_P[wm][jj][k0]);
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const int d_col = d_off + dt * 32 + qp * 8 + jj;
        const uint2 vb = make_uint2(
            g4_pack_h2_raw(s_KV[k0 + 0][d_col], s_KV[k0 + 1][d_col]),
            g4_pack_h2_raw(s_KV[k0 + 2][d_col], s_KV[k0 + 3][d_col]));
        g4_mma_m8n8k4_sm70(o_acc[dt], pa, vb);
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int is_r1 = (e >> 1) & 1;
      const int qr = is_r1 ? q_row1 : q_row0;
      const int d_col = d_off + dt * 32 + qp * 8 + ccol + (e & 1) + 4 * (e >> 2);
      if (qr < R) {
        attn_out[(static_cast<size_t>(qr) * n_head_q + hq) * HD + d_col] =
            o_acc[dt][e] * (is_r1 ? inv_l1 : inv_l0);
      }
    }
  }
#else
  (void)q_in; (void)kv_k_pool; (void)kv_v_pool; (void)slot; (void)pos0; (void)R;
  (void)n_head_q; (void)n_head_kv; (void)attn_scale; (void)is_swa; (void)sliding_window;
  (void)kv_cap; (void)attn_out;
#endif
}

// =================================================================================================
// Consumer GeForce (sm_86/sm_89/sm_120a/sm_121a) Full-Rate FP16 FlashPrefill (`HD in {128, 256, 512}`, KvMode::F16)
//   - Uses FULL-RATE `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (2x rate on acc_f32_halved SKUs!)
//     with safe 2^-3 Q pre-scale (prevents FP16 QK overflow) & per-tile FP32 O accumulation + cp.async.cg!
//   - Compiled out on sm_70 & sm_90a so zero-stack ratchet remains strictly 0 B.
// =================================================================================================
template <int HD>
__global__ void __launch_bounds__(128, 4) k_g4_flash_prefill_sm120(
    const float* __restrict__ q_in,
    const __half* __restrict__ kv_k_pool,
    const __half* __restrict__ kv_v_pool,
    int slot, int pos0, int R, int n_head_q, int n_head_kv,
    float attn_scale, bool is_swa, int sliding_window, int kv_cap,
    float* __restrict__ attn_out) {
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 860) || (__CUDA_ARCH__ == 890) || (__CUDA_ARCH__ >= 1200))
  static_assert(HD == 128 || HD == 256 || HD == 512, "HD must be 128, 256, or 512");
  constexpr int W_D = HD / 128;
  constexpr int W_M = 4 / W_D;
  constexpr int BM = W_M * 16;
  constexpr int BN = 32;
  constexpr int kU4PerRow = HD / 8;
  constexpr int kTotalU4 = BN * kU4PerRow;
  constexpr int kSSM = (W_D > 1) ? W_M : 1;
  constexpr int kSSW = (W_D > 1) ? W_D : 1;
  constexpr int kSSRows = (W_D > 1) ? 16 : 1;
  constexpr int kSSCols = (W_D > 1) ? 32 : 1;
  constexpr float kQPre = 0.125f;
  constexpr float kQPost = 8.0f;

  __shared__ alignas(16) __half s_KV[BN][HD + 8];
  __shared__ float s_S[kSSM][kSSW][kSSRows][kSSCols];

  const int hq = static_cast<int>(blockIdx.x);
  const int q_base = static_cast<int>(blockIdx.y) * BM;
  if (hq >= n_head_q || q_base >= R) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / W_D;
  const int wd = warp % W_D;
  const int d_off = wd * 128;
  const int grp_l = lane >> 2;
  const int t_l = lane & 3;

  const int gqa = n_head_q / n_head_kv;
  const int hkv = hq / gqa;
  const int bm_eff = (R - q_base < BM) ? (R - q_base) : BM;

  const int q_row0 = q_base + wm * 16 + grp_l;
  const int q_row1 = q_row0 + 8;

  const float* qp0 = (q_row0 < R) ? (q_in + (static_cast<size_t>(q_row0) * n_head_q + hq) * HD + d_off) : nullptr;
  const float* qp1 = (q_row1 < R) ? (q_in + (static_cast<size_t>(q_row1) * n_head_q + hq) * HD + d_off) : nullptr;

  float o_acc[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m0 = -1e38f, l0 = 0.0f;
  float m1 = -1e38f, l1 = 0.0f;

  const int qpos0 = pos0 + q_row0;
  const int qpos1 = pos0 + q_row1;
  const int tmin0 = (is_swa && sliding_window > 0) ? max(0, qpos0 - sliding_window + 1) : 0;
  const int tmin1 = (is_swa && sliding_window > 0) ? max(0, qpos1 - sliding_window + 1) : 0;

  const int tile_t_min = (is_swa && sliding_window > 0) ? max(0, pos0 + q_base - sliding_window + 1) : 0;
  const int tile_t_max = pos0 + q_base + bm_eff - 1;

  const uint4* k_pool4 = reinterpret_cast<const uint4*>(kv_k_pool);
  const uint4* v_pool4 = reinterpret_cast<const uint4*>(kv_v_pool);
  const int64_t slot_base = static_cast<int64_t>(slot) * kv_cap;
  const float eff_scale = attn_scale * kQPost;

  for (int k_tile = tile_t_min; k_tile <= tile_t_max; k_tile += BN) {
    for (int idx = tid; idx < kTotalU4; idx += 128) {
      const int kj = idx / kU4PerRow;
      const int u = idx - kj * kU4PerRow;
      const int t_pos = k_tile + kj;
      const bool pred = (t_pos <= tile_t_max);
      const int kv_pos = pred ? (is_swa ? (t_pos % kv_cap) : t_pos) : 0;
      const int64_t row4 = ((slot_base + kv_pos) * n_head_kv + hkv) * kU4PerRow;
      vx::gpu::cp_async_cg_16B_pred(reinterpret_cast<uint4*>(s_KV[kj]) + u, k_pool4 + row4 + u, pred);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

    uint32_t d0[4] = {0u, 0u, 0u, 0u};
    uint32_t d1[4] = {0u, 0u, 0u, 0u};
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
      const int k_off = kt * 16;
      uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
      if (qp0 != nullptr) {
        a0 = g4_pack_h2_f32(__ldg(qp0 + k_off + 2 * t_l) * kQPre, __ldg(qp0 + k_off + 2 * t_l + 1) * kQPre);
        a2 = g4_pack_h2_f32(__ldg(qp0 + k_off + 2 * t_l + 8) * kQPre, __ldg(qp0 + k_off + 2 * t_l + 9) * kQPre);
      }
      if (qp1 != nullptr) {
        a1 = g4_pack_h2_f32(__ldg(qp1 + k_off + 2 * t_l) * kQPre, __ldg(qp1 + k_off + 2 * t_l + 1) * kQPre);
        a3 = g4_pack_h2_f32(__ldg(qp1 + k_off + 2 * t_l + 8) * kQPre, __ldg(qp1 + k_off + 2 * t_l + 9) * kQPre);
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t* kr = reinterpret_cast<const uint32_t*>(&s_KV[nt * 8 + grp_l][d_off + k_off]);
        vx::gpu::mma_m16n8k16_f16_f16(d0[nt], d1[nt], a0, a1, a2, a3, kr[t_l], kr[t_l + 4]);
      }
    }
    float sc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0[nt]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1[nt]));
      sc[nt][0] = f0.x; sc[nt][1] = f0.y; sc[nt][2] = f1.x; sc[nt][3] = f1.y;
    }

    if constexpr (W_D > 1) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0_i = nt * 8 + 2 * t_l;
        s_S[wm][wd][grp_l][c0_i] = sc[nt][0];
        s_S[wm][wd][grp_l][c0_i + 1] = sc[nt][1];
        s_S[wm][wd][grp_l + 8][c0_i] = sc[nt][2];
        s_S[wm][wd][grp_l + 8][c0_i + 1] = sc[nt][3];
      }
      __syncthreads();
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0_i = nt * 8 + 2 * t_l;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int u = 0; u < W_D; ++u) {
          s0 += s_S[wm][u][grp_l][c0_i];
          s1 += s_S[wm][u][grp_l][c0_i + 1];
          s2 += s_S[wm][u][grp_l + 8][c0_i];
          s3 += s_S[wm][u][grp_l + 8][c0_i + 1];
        }
        sc[nt][0] = s0 * eff_scale;
        sc[nt][1] = s1 * eff_scale;
        sc[nt][2] = s2 * eff_scale;
        sc[nt][3] = s3 * eff_scale;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        sc[nt][0] *= eff_scale; sc[nt][1] *= eff_scale;
        sc[nt][2] *= eff_scale; sc[nt][3] *= eff_scale;
      }
    }

    float rm0 = -1e38f;
    float rm1 = -1e38f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int tk0 = k_tile + nt * 8 + 2 * t_l;
      const int tk1 = tk0 + 1;
      if (q_row0 >= R || tk0 > qpos0 || tk0 < tmin0 || tk0 > tile_t_max) sc[nt][0] = -1e38f;
      if (q_row0 >= R || tk1 > qpos0 || tk1 < tmin0 || tk1 > tile_t_max) sc[nt][1] = -1e38f;
      if (q_row1 >= R || tk0 > qpos1 || tk0 < tmin1 || tk0 > tile_t_max) sc[nt][2] = -1e38f;
      if (q_row1 >= R || tk1 > qpos1 || tk1 < tmin1 || tk1 > tile_t_max) sc[nt][3] = -1e38f;
      rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
      rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
    }
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

    float alpha0 = 1.0f, m_new0 = m0;
    if (rm0 > -1e37f) {
      m_new0 = fmaxf(m0, rm0);
      alpha0 = (l0 > 0.0f) ? __expf(m0 - m_new0) : 0.0f;
    }
    float alpha1 = 1.0f, m_new1 = m1;
    if (rm1 > -1e37f) {
      m_new1 = fmaxf(m1, rm1);
      alpha1 = (l1 > 0.0f) ? __expf(m1 - m_new1) : 0.0f;
    }

#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
      o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
    }

    float rl0 = 0.0f, rl1 = 0.0f;
    float p_val[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      p_val[nt][0] = (sc[nt][0] > -1e37f) ? __expf(sc[nt][0] - m_new0) : 0.0f;
      p_val[nt][1] = (sc[nt][1] > -1e37f) ? __expf(sc[nt][1] - m_new0) : 0.0f;
      p_val[nt][2] = (sc[nt][2] > -1e37f) ? __expf(sc[nt][2] - m_new1) : 0.0f;
      p_val[nt][3] = (sc[nt][3] > -1e37f) ? __expf(sc[nt][3] - m_new1) : 0.0f;
      rl0 += p_val[nt][0] + p_val[nt][1];
      rl1 += p_val[nt][2] + p_val[nt][3];
    }
    rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 1);
    rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 2);
    rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 1);
    rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 2);
    if (rm0 > -1e37f) { l0 = l0 * alpha0 + rl0; m0 = m_new0; }
    if (rm1 > -1e37f) { l1 = l1 * alpha1 + rl1; m1 = m_new1; }

    uint32_t p_a[2][4];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      p_a[kt][0] = g4_pack_h2_f32(p_val[2 * kt][0], p_val[2 * kt][1]);
      p_a[kt][1] = g4_pack_h2_f32(p_val[2 * kt][2], p_val[2 * kt][3]);
      p_a[kt][2] = g4_pack_h2_f32(p_val[2 * kt + 1][0], p_val[2 * kt + 1][1]);
      p_a[kt][3] = g4_pack_h2_f32(p_val[2 * kt + 1][2], p_val[2 * kt + 1][3]);
    }

    __syncthreads();
    for (int idx = tid; idx < kTotalU4; idx += 128) {
      const int kj = idx / kU4PerRow;
      const int u = idx - kj * kU4PerRow;
      const int t_pos = k_tile + kj;
      const bool pred = (t_pos <= tile_t_max);
      const int kv_pos = pred ? (is_swa ? (t_pos % kv_cap) : t_pos) : 0;
      const int64_t row4 = ((slot_base + kv_pos) * n_head_kv + hkv) * kU4PerRow;
      vx::gpu::cp_async_cg_16B_pred(reinterpret_cast<uint4*>(s_KV[kj]) + u, v_pool4 + row4 + u, pred);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int d_col = d_off + nt * 8 + grp_l;
      uint32_t o0 = 0u, o1 = 0u;
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int kr0 = kt * 16 + 2 * t_l;
        const int kr1 = kr0 + 8;
        const uint32_t vb0 = g4_pack_h2_raw(s_KV[kr0][d_col], s_KV[kr0 + 1][d_col]);
        const uint32_t vb1 = g4_pack_h2_raw(s_KV[kr1][d_col], s_KV[kr1 + 1][d_col]);
        vx::gpu::mma_m16n8k16_f16_f16(o0, o1, p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0, vb1);
      }
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&o0));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&o1));
      o_acc[nt][0] += f0.x; o_acc[nt][1] += f0.y;
      o_acc[nt][2] += f1.x; o_acc[nt][3] += f1.y;
    }
    __syncthreads();
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (q_row0 < R) {
    float* out0 = attn_out + (static_cast<size_t>(q_row0) * n_head_q + hq) * HD + d_off;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      out0[nt * 8 + 2 * t_l] = o_acc[nt][0] * inv_l0;
      out0[nt * 8 + 2 * t_l + 1] = o_acc[nt][1] * inv_l0;
    }
  }
  if (q_row1 < R) {
    float* out1 = attn_out + (static_cast<size_t>(q_row1) * n_head_q + hq) * HD + d_off;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      out1[nt * 8 + 2 * t_l] = o_acc[nt][2] * inv_l1;
      out1[nt * 8 + 2 * t_l + 1] = o_acc[nt][3] * inv_l1;
    }
  }
#else
  (void)q_in; (void)kv_k_pool; (void)kv_v_pool; (void)slot; (void)pos0; (void)R;
  (void)n_head_q; (void)n_head_kv; (void)attn_scale; (void)is_swa; (void)sliding_window;
  (void)kv_cap; (void)attn_out;
#endif
}

// ---- Zero-Barrier Warp-Per-Token FP16 Flash-Decoding (`HD in {128, 256, 512}`, 1 barrier total!) ----
template <int HD>
__global__ void __launch_bounds__(128) k_g4_attn_decode_f16(
    const float* __restrict__ q_in,
    const __half* __restrict__ kv_k_pool,
    const __half* __restrict__ kv_v_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_ids,
    int R, int n_head_q, int n_head_kv,
    float attn_scale, bool is_swa, int sliding_window, int kv_cap,
    int n_splits,
    bool bidirectional_block, int block_start_pos, int block_len,
    const int32_t* __restrict__ img_bidir_end_opt,
    float* __restrict__ split_scratch,
    float* __restrict__ attn_out) {
  static_assert(HD == 128 || HD == 256 || HD == 512, "HD must be 128, 256, or 512");
  constexpr int E = HD / 32;  // 4, 8, or 16 contiguous dims per lane
  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ float s_o[4][HD];

  const int hq = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  if (hq >= n_head_q || r >= R || sp >= n_splits) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gqa = n_head_q / n_head_kv;
  const int hkv = hq / gqa;
  const int slot = slot_ids[r];
  const int pos = pos_ids[r];

  int t_min = 0;
  int t_max = pos;
  bool is_bidir = false;
  if (bidirectional_block && block_len > 0) {
    t_max = block_start_pos + block_len - 1;
    is_bidir = true;
  } else if (img_bidir_end_opt != nullptr) {
    const int img_end = img_bidir_end_opt[r];
    if (img_end >= pos) {
      t_max = img_end;
      is_bidir = true;
    }
  }
  if (is_swa && sliding_window > 0) {
    const int win_start = pos - sliding_window + 1;
    if (win_start > t_min) t_min = win_start;
    if (is_bidir) {
      const int win_end = pos + sliding_window - 1;
      if (win_end < t_max) t_max = win_end;
    }
  }
  const int total_t = (t_max >= t_min) ? (t_max - t_min + 1) : 0;
  const int per_sp = (total_t + n_splits - 1) / n_splits;
  const int beg = t_min + sp * per_sp;
  const int end = (beg + per_sp <= t_max + 1) ? (beg + per_sp) : (t_max + 1);

  const float* qh = q_in + (static_cast<size_t>(r) * n_head_q + hq) * HD + lane * E;
  float q_reg[E];
  float o_acc[E];
#pragma unroll
  for (int u = 0; u < E; u += 4) {
    const float4 qv = __ldg(reinterpret_cast<const float4*>(qh + u));
    q_reg[u + 0] = qv.x; q_reg[u + 1] = qv.y; q_reg[u + 2] = qv.z; q_reg[u + 3] = qv.w;
    o_acc[u + 0] = 0.0f; o_acc[u + 1] = 0.0f; o_acc[u + 2] = 0.0f; o_acc[u + 3] = 0.0f;
  }

  float m_val = -1e38f;
  float l_val = 0.0f;
  const int64_t slot_base = static_cast<int64_t>(slot) * kv_cap;

  for (int t = beg + warp; t < end; t += 4) {
    const int kv_pos = is_swa ? (t % kv_cap) : t;
    const int64_t e0 = ((slot_base + kv_pos) * n_head_kv + hkv) * HD + lane * E;
    const __half* kp = kv_k_pool + e0;

    float p_dot = 0.0f;
    if constexpr (E == 4) {
      const uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(kp));
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv2.x));
      const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv2.y));
      p_dot = fmaf(q_reg[0], k0.x, fmaf(q_reg[1], k0.y, fmaf(q_reg[2], k1.x, q_reg[3] * k1.y)));
    } else {
      const uint4* kp4 = reinterpret_cast<const uint4*>(kp);
#pragma unroll
      for (int c = 0; c < E / 8; ++c) {
        const uint4 kv4 = __ldg(kp4 + c);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.w));
        const int u0 = c * 8;
        p_dot = fmaf(q_reg[u0 + 0], f0.x, fmaf(q_reg[u0 + 1], f0.y, p_dot));
        p_dot = fmaf(q_reg[u0 + 2], f1.x, fmaf(q_reg[u0 + 3], f1.y, p_dot));
        p_dot = fmaf(q_reg[u0 + 4], f2.x, fmaf(q_reg[u0 + 5], f2.y, p_dot));
        p_dot = fmaf(q_reg[u0 + 6], f3.x, fmaf(q_reg[u0 + 7], f3.y, p_dot));
      }
    }
    const float sc = g4_warp_sum(p_dot) * attn_scale;
    const float m_new = fmaxf(m_val, sc);
    const float alpha = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
    const float p = __expf(sc - m_new);
    l_val = l_val * alpha + p;
    m_val = m_new;

    const __half* vp = kv_v_pool + e0;
    if constexpr (E == 4) {
      const uint2 vv2 = __ldg(reinterpret_cast<const uint2*>(vp));
      const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv2.x));
      const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv2.y));
      o_acc[0] = fmaf(p, v0.x, o_acc[0] * alpha);
      o_acc[1] = fmaf(p, v0.y, o_acc[1] * alpha);
      o_acc[2] = fmaf(p, v1.x, o_acc[2] * alpha);
      o_acc[3] = fmaf(p, v1.y, o_acc[3] * alpha);
    } else {
      const uint4* vp4 = reinterpret_cast<const uint4*>(vp);
#pragma unroll
      for (int c = 0; c < E / 8; ++c) {
        const uint4 vv4 = __ldg(vp4 + c);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.w));
        const int u0 = c * 8;
        o_acc[u0 + 0] = fmaf(p, f0.x, o_acc[u0 + 0] * alpha);
        o_acc[u0 + 1] = fmaf(p, f0.y, o_acc[u0 + 1] * alpha);
        o_acc[u0 + 2] = fmaf(p, f1.x, o_acc[u0 + 2] * alpha);
        o_acc[u0 + 3] = fmaf(p, f1.y, o_acc[u0 + 3] * alpha);
        o_acc[u0 + 4] = fmaf(p, f2.x, o_acc[u0 + 4] * alpha);
        o_acc[u0 + 5] = fmaf(p, f2.y, o_acc[u0 + 5] * alpha);
        o_acc[u0 + 6] = fmaf(p, f3.x, o_acc[u0 + 6] * alpha);
        o_acc[u0 + 7] = fmaf(p, f3.y, o_acc[u0 + 7] * alpha);
      }
    }
  }

  if (lane == 0) {
    s_m[warp] = m_val;
    s_l[warp] = l_val;
  }
#pragma unroll
  for (int u = 0; u < E; ++u) s_o[warp][lane * E + u] = o_acc[u];
  __syncthreads();

  float m_tot = -1e38f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if (s_l[w] > 0.0f && s_m[w] > m_tot) m_tot = s_m[w];
  }
  float ws[4];
  float l_tot = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    ws[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_tot) : 0.0f;
    l_tot += s_l[w] * ws[w];
  }

  if (n_splits == 1) {
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* out_h = attn_out + (static_cast<size_t>(r) * n_head_q + hq) * HD;
#pragma unroll
    for (int d = tid; d < HD; d += 128) {
      const float o = s_o[0][d] * ws[0] + s_o[1][d] * ws[1] + s_o[2][d] * ws[2] + s_o[3][d] * ws[3];
      out_h[d] = o * inv_l;
    }
  } else {
    const size_t stride = static_cast<size_t>(HD + 2);
    float* dst = split_scratch + ((static_cast<size_t>(r) * n_head_q + hq) * n_splits + sp) * stride;
    if (tid == 0) {
      dst[0] = m_tot;
      dst[1] = l_tot;
    }
#pragma unroll
    for (int d = tid; d < HD; d += 128) {
      dst[2 + d] = s_o[0][d] * ws[0] + s_o[1][d] * ws[1] + s_o[2][d] * ws[2] + s_o[3][d] * ws[3];
    }
  }
}

// ---- Flash-Decoding / Causal / Windowed / Bidirectional Attention ----
// Grid: (n_head_q, R, n_splits), Block: 128 threads (4 warps; each thread owns E = hd/128 dims in registers!)
template <int HD>
__global__ void __launch_bounds__(128) k_g4_attn_splitkv(
    const float* __restrict__ q_in,
    const void* __restrict__ kv_k_pool,
    const void* __restrict__ kv_v_pool,
    const void* __restrict__ kv_k_scale_pool,
    const void* __restrict__ kv_v_scale_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_ids,
    int R, int n_head_q, int n_head_kv,
    float attn_scale, bool is_swa, int sliding_window, int kv_cap,
    int n_splits, KvMode kv_mode,
    bool bidirectional_block, int block_start_pos, int block_len,
    const int32_t* __restrict__ img_bidir_end_opt,
    float* __restrict__ split_scratch,
    float* __restrict__ attn_out) {
  constexpr int E = HD / 128;  // 1 (hd=128), 2 (hd=256), or 4 (hd=512)
  __shared__ float s_w[4];
  __shared__ float s_score;
  __shared__ float s_out[HD];

  const int hq = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  if (hq >= n_head_q || r >= R || sp >= n_splits) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gqa = n_head_q / n_head_kv;
  const int hkv = hq / gqa;
  const int slot = slot_ids[r];
  const int pos = pos_ids[r];

  int t_min = 0;
  int t_max = pos;  // inclusive
  bool is_bidir = false;
  if (bidirectional_block && block_len > 0) {
    t_max = block_start_pos + block_len - 1;
    is_bidir = true;
  } else if (img_bidir_end_opt != nullptr) {
    const int img_end = img_bidir_end_opt[r];
    if (img_end >= pos) {
      t_max = img_end;
      is_bidir = true;
    }
  }
  if (is_swa && sliding_window > 0) {
    const int win_start = pos - sliding_window + 1;
    if (win_start > t_min) t_min = win_start;
    if (is_bidir) {
      // Strictly preserve SWA window on bidirectional blocks/images (including >1K images).
      const int win_end = pos + sliding_window - 1;
      if (win_end < t_max) t_max = win_end;
    }
  }
  const int total_t = (t_max >= t_min) ? (t_max - t_min + 1) : 0;
  const int per_sp = (total_t + n_splits - 1) / n_splits;
  const int beg = t_min + sp * per_sp;
  const int end = (beg + per_sp <= t_max + 1) ? (beg + per_sp) : (t_max + 1);

  const float* qh = q_in + (static_cast<size_t>(r) * n_head_q + hq) * HD;
  float q_reg[E];
  float o_acc[E];
#pragma unroll
  for (int u = 0; u < E; ++u) {
    q_reg[u] = qh[u * 128 + tid];
    o_acc[u] = 0.0f;
  }

  float m_val = -1e38f;
  float l_val = 0.0f;

  for (int t = beg; t < end; ++t) {
    const int kv_pos = is_swa ? (t % kv_cap) : t;
    const int64_t e0 = ((static_cast<int64_t>(slot) * kv_cap + kv_pos) * n_head_kv + hkv) * HD;

    float p_dot = 0.0f;
#pragma unroll
    for (int u = 0; u < E; ++u) {
      const float kv = g4_kv_load_elem(kv_k_pool, kv_k_scale_pool, e0 + u * 128 + tid, /*is_k=*/true, kv_mode);
      p_dot = fmaf(q_reg[u], kv, p_dot);
    }
    p_dot = g4_warp_sum(p_dot);
    if (lane == 0) s_w[warp] = p_dot;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 4) ? s_w[lane] : 0.0f;
      tot = g4_warp_sum(tot);
      if (lane == 0) s_score = tot * attn_scale;
    }
    __syncthreads();

    const float sc = s_score;
    const float m_new = fmaxf(m_val, sc);
    const float alpha = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
    const float p = __expf(sc - m_new);
    l_val = l_val * alpha + p;
    m_val = m_new;

#pragma unroll
    for (int u = 0; u < E; ++u) {
      const float vv = g4_kv_load_elem(kv_v_pool, kv_v_scale_pool, e0 + u * 128 + tid, /*is_k=*/false, kv_mode);
      o_acc[u] = fmaf(p, vv, o_acc[u] * alpha);
    }
  }

  if (n_splits == 1) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* out_h = attn_out + (static_cast<size_t>(r) * n_head_q + hq) * HD;
    if (g4_kv_v_uses_fwht(kv_mode, HD)) {
#pragma unroll
      for (int u = 0; u < E; ++u) s_out[u * 128 + tid] = o_acc[u] * inv_l;
      __syncthreads();
      g4_fwht256_inplace(s_out, HD, tid);
#pragma unroll
      for (int u = 0; u < E; ++u) out_h[u * 128 + tid] = s_out[u * 128 + tid];
    } else {
#pragma unroll
      for (int u = 0; u < E; ++u) out_h[u * 128 + tid] = o_acc[u] * inv_l;
    }
  } else {
    // Scratch layout per (r, hq, sp): [m, l, o_acc[0..HD-1]] = (HD + 2) floats
    const size_t stride = static_cast<size_t>(HD + 2);
    float* dst = split_scratch + ((static_cast<size_t>(r) * n_head_q + hq) * n_splits + sp) * stride;
    if (tid == 0) {
      dst[0] = m_val;
      dst[1] = l_val;
    }
#pragma unroll
    for (int u = 0; u < E; ++u) dst[2 + u * 128 + tid] = o_acc[u];
  }
}

template <int HD>
__global__ void __launch_bounds__(128) k_g4_attn_reduce(
    const float* __restrict__ split_scratch,
    int R, int n_head_q, int n_splits, KvMode kv_mode,
    float* __restrict__ attn_out) {
  constexpr int E = HD / 128;
  __shared__ float s_out[HD];
  const int hq = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (hq >= n_head_q || r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);

  const size_t stride = static_cast<size_t>(HD + 2);
  const float* base = split_scratch + (static_cast<size_t>(r) * n_head_q + hq) * n_splits * stride;

  float m_all = -1e38f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float ls = base[static_cast<size_t>(sp) * stride + 1];
    if (ls > 0.0f) m_all = fmaxf(m_all, base[static_cast<size_t>(sp) * stride + 0]);
  }
  float l_all = 0.0f;
  float o_all[E];
#pragma unroll
  for (int u = 0; u < E; ++u) o_all[u] = 0.0f;

  for (int sp = 0; sp < n_splits; ++sp) {
    const float* cur = base + static_cast<size_t>(sp) * stride;
    const float ls = cur[1];
    if (ls <= 0.0f) continue;
    const float scale = __expf(cur[0] - m_all);
    l_all += ls * scale;
#pragma unroll
    for (int u = 0; u < E; ++u) o_all[u] = fmaf(scale, cur[2 + u * 128 + tid], o_all[u]);
  }

  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  float* out_h = attn_out + (static_cast<size_t>(r) * n_head_q + hq) * HD;
  if (g4_kv_v_uses_fwht(kv_mode, HD)) {
#pragma unroll
    for (int u = 0; u < E; ++u) s_out[u * 128 + tid] = o_all[u] * inv_l;
    __syncthreads();
    g4_fwht256_inplace(s_out, HD, tid);
#pragma unroll
    for (int u = 0; u < E; ++u) out_h[u * 128 + tid] = s_out[u * 128 + tid];
  } else {
#pragma unroll
    for (int u = 0; u < E; ++u) out_h[u * 128 + tid] = o_all[u] * inv_l;
  }
}

// ---- Gemma 4 Router: Softmax -> Top-K -> L1 Renorm -> * per_expert_scale ----
// Dynamic shared memory supports arbitrary `n_exp` (no hardcoded 256 limit) and parallelizes softmax + argmax!
__global__ void __launch_bounds__(256) k_g4_router_topk(
    const float* __restrict__ router_logits,
    const float* __restrict__ per_exp_scale_opt,
    int R, int n_exp, int K_top,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w) {
  extern __shared__ unsigned char smem_raw[];
  float* s_probs = reinterpret_cast<float*>(smem_raw);
  uint8_t* s_used = smem_raw + static_cast<size_t>(n_exp) * sizeof(float);
  __shared__ float s_w[8];
  __shared__ float s_mx;
  __shared__ float s_inv_s;
  __shared__ float s_best_v[8];
  __shared__ int32_t s_best_e[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = router_logits + static_cast<size_t>(r) * n_exp;

  // 1) Parallel max across all n_exp
  float lmax = -1e38f;
  for (int e = tid; e < n_exp; e += 256) {
    const float v = row[e];
    if (v > lmax) lmax = v;
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, m));
  if (lane == 0) s_w[warp] = lmax;
  __syncthreads();
  if (warp == 0) {
    float gmax = (lane < 8) ? s_w[lane] : -1e38f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, m));
    if (lane == 0) s_mx = gmax;
  }
  __syncthreads();
  const float mx = s_mx;

  // 2) Parallel exp + sum
  float lsum = 0.0f;
  for (int e = tid; e < n_exp; e += 256) {
    const float p = expf(row[e] - mx);
    s_probs[e] = p;
    s_used[e] = 0;
    lsum += p;
  }
  lsum = g4_warp_sum(lsum);
  if (lane == 0) s_w[warp] = lsum;
  __syncthreads();
  if (warp == 0) {
    float gsum = (lane < 8) ? s_w[lane] : 0.0f;
    gsum = g4_warp_sum(gsum);
    if (lane == 0) s_inv_s = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
  }
  __syncthreads();
  const float inv_s = s_inv_s;
  for (int e = tid; e < n_exp; e += 256) s_probs[e] *= inv_s;
  __syncthreads();

  // 3) Parallel Top-K selection (deterministic tie-break: smallest expert index wins)
  int32_t* ids = top_ids + static_cast<size_t>(r) * K_top;
  float* ws = top_w + static_cast<size_t>(r) * K_top;
  for (int k = 0; k < K_top; ++k) {
    float bv = -1.0f;
    int32_t be = n_exp;
    for (int e = tid; e < n_exp; e += 256) {
      if (!s_used[e]) {
        const float pv = s_probs[e];
        if (pv > bv || (pv == bv && e < be)) { bv = pv; be = e; }
      }
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
      const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, m);
      if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
    }
    if (lane == 0) { s_best_v[warp] = bv; s_best_e[warp] = be; }
    __syncthreads();
    if (warp == 0) {
      float gv = (lane < 8) ? s_best_v[lane] : -1.0f;
      int32_t ge = (lane < 8) ? s_best_e[lane] : n_exp;
#pragma unroll
      for (int m = 4; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, m);
        const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, ge, m);
        if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
      }
      if (lane == 0) {
        const int32_t chosen = (ge < n_exp) ? ge : 0;
        s_used[chosen] = 1;
        ids[k] = chosen;
        ws[k] = (ge < n_exp) ? gv : 0.0f;
      }
    }
    __syncthreads();
  }

  // 4) L1 renorm + per-expert scale
  if (tid == 0) {
    float w_sum = 0.0f;
    for (int k = 0; k < K_top; ++k) w_sum += ws[k];
    const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
    for (int k = 0; k < K_top; ++k) {
      float w = ws[k] * inv_w;
      if (per_exp_scale_opt != nullptr) w *= per_exp_scale_opt[ids[k]];
      ws[k] = w;
    }
  }
}

__global__ void __launch_bounds__(256) k_g4_moe_reduce_cells(
    const float* __restrict__ cell_out, const int32_t* __restrict__ cell_row,
    int n_cells, int R, int H, float* __restrict__ z_out) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || d >= H) return;
  float sum = 0.0f;
  for (int c = 0; c < n_cells; ++c) {
    if (cell_row[c] == r) sum += cell_out[static_cast<size_t>(c) * H + d];
  }
  z_out[static_cast<size_t>(r) * H + d] += sum;
}

__global__ void __launch_bounds__(256) k_g4_argmax_simple(
    const float* __restrict__ logits, int R, int V, int32_t* __restrict__ argmax_out) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + static_cast<size_t>(r) * V;

  float bv = -1e38f;
  int32_t bi = 0x7FFFFFFF;
  for (int i = tid; i < V; i += 256) {
    const float v = row[i];
    if (isfinite(v) && (v > bv || (v == bv && i < bi))) {
      bv = v;
      bi = i;
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    float gv = (lane < 8) ? s_v[lane] : -1e38f;
    int32_t gi = (lane < 8) ? s_i[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, m);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
      if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
    }
    if (lane == 0) argmax_out[r] = (gi == 0x7FFFFFFF) ? 0 : gi;
  }
}


// ---- GPU Device Sampler Kernels (single-source vx::spec::ds::DevExec + build/draw/walk) ----
__global__ void __launch_bounds__(vx::spec::ds::kBuildBlock) k_g4_ds_build(
    const G4DsBuildJob* __restrict__ jobs, const vx::spec::ds::Params* __restrict__ params,
    float* __restrict__ rows, int V, const uint32_t* __restrict__ masks,
    const int32_t* __restrict__ pen_tok, const int32_t* __restrict__ pen_cnt,
    vx::spec::ds::RowDist* __restrict__ dists, int32_t* __restrict__ list_ids,
    double* __restrict__ list_e, int cap) {
  __shared__ vx::spec::ds::DevExec<vx::spec::ds::kBuildBlock>::Smem sm;
  vx::spec::ds::DevExec<vx::spec::ds::kBuildBlock> x(sm);
  const G4DsBuildJob j = jobs[blockIdx.x];
  vx::spec::ds::Params p = params[j.param];
  p.cap = min(p.cap, cap);
  vx::spec::ds::RowDist d;
  vx::spec::ds::build(
      x, rows + static_cast<size_t>(j.row) * V, V,
      j.mask >= 0 ? masks + static_cast<size_t>(j.mask) * ((V + 31) / 32) : nullptr,
      pen_tok + j.pen_off, pen_cnt + j.pen_off, j.pen_n, p, j.drafter != 0,
      list_ids + static_cast<size_t>(j.out) * cap, list_e + static_cast<size_t>(j.out) * cap, d);
  if (threadIdx.x == 0) dists[j.out] = d;
}

struct G4DsRowSet {
  const vx::spec::ds::RowDist* dists;
  const float* rows;
  const int32_t* ids;
  const double* e;
  int32_t cap, V;
  __device__ vx::spec::ds::View view(int r) const {
    vx::spec::ds::View v;
    v.d = dists[r];
    v.w = rows + static_cast<size_t>(r) * V;
    v.ids = ids + static_cast<size_t>(r) * cap;
    v.e = e + static_cast<size_t>(r) * cap;
    return v;
  }
};

__global__ void __launch_bounds__(vx::spec::ds::kBlock) k_g4_ds_draw_plain(
    const G4DsPlainDrawJob* __restrict__ jobs, const vx::spec::ds::Params* __restrict__ params,
    G4DsRowSet rs, int32_t* __restrict__ out_tok) {
  __shared__ vx::spec::ds::DevExec<vx::spec::ds::kBlock>::Smem sm;
  vx::spec::ds::DevExec<vx::spec::ds::kBlock> x(sm);
  const G4DsPlainDrawJob j = jobs[blockIdx.x];
  const vx::spec::ds::View v = rs.view(j.q);
  int32_t tok = -1;
  if (v.d.mode == vx::spec::ds::kPoint) {
    tok = v.d.tok;
  } else if (v.d.mode != vx::spec::ds::kErr) {
    const vx::spec::ds::PhiloxRng rng{params[j.param].seed};
    const int n = vx::spec::ds::items(v, rs.V);
    const int idx = rng.pick(x, n, [&](int k) -> double {
      if (v.d.mode == vx::spec::ds::kList) return v.e[k];
      double ev;
      return vx::spec::ds::wide_kept(v, k, &ev) ? ev : 0.0;
    }, j.pos, 0, 0, vx::spec::Draw::Plain);
    if (idx >= 0 && idx < n) tok = vx::spec::ds::item_tok(v, idx);
  }
  if (threadIdx.x == 0) out_tok[j.out] = tok;
}

__global__ void __launch_bounds__(vx::spec::ds::kBlock) k_g4_ds_draw_draft(
    const G4DsDraftDrawJob* __restrict__ jobs, const vx::spec::ds::Params* __restrict__ params,
    G4DsRowSet qs, int32_t* __restrict__ out_tok) {
  __shared__ vx::spec::ds::DevExec<vx::spec::ds::kBlock>::Smem sm;
  vx::spec::ds::DevExec<vx::spec::ds::kBlock> x(sm);
  const G4DsDraftDrawJob j = jobs[blockIdx.x];
  const vx::spec::ds::PhiloxRng rng{params[j.param].seed};
  int32_t t_loc[1] = {-1};
  double q_loc[1] = {0.0};
  vx::spec::ds::draw_drafts(x, qs.V, qs.view(j.q), 1, j.pos, j.node, rng, t_loc, q_loc);
  if (threadIdx.x == 0) out_tok[j.out] = t_loc[0];
}

__global__ void __launch_bounds__(vx::spec::ds::kBlock) k_g4_ds_walk_chain(
    const vx::spec::ds::WNode* __restrict__ nodes, const int32_t* __restrict__ cand,
    const vx::spec::ds::Params* __restrict__ param, int root_pos,
    G4DsRowSet tgt, G4DsRowSet qs, vx::spec::ds::WalkOut* __restrict__ out) {
  __shared__ vx::spec::ds::DevExec<vx::spec::ds::kBlock>::Smem sm;
  vx::spec::ds::DevExec<vx::spec::ds::kBlock> x(sm);
  const vx::spec::ds::PhiloxRng rng{param->seed};
  vx::spec::ds::Cur cur;
  vx::spec::ds::WalkOut w;
  vx::spec::ds::walk(x, tgt.V, nodes, cand,
                     [&](int r) { return tgt.view(r); },
                     [&](int r) { return qs.view(r); },
                     root_pos, rng, cur, w);
  if (threadIdx.x == 0) *out = w;
}

}  // namespace

void cublas_init(CublasCtx& ctx, int dev, cudaStream_t s) {
  if (ctx.tried) return;
  ctx.tried = true;
  ctx.dev = dev;
  const auto& api = cublas_api();
  if (!api.loaded) return;
  G4K_CK(cudaSetDevice(dev));
  if (api.create_fn(&ctx.handle) != 0 || !ctx.handle) return;
  (void)api.set_stream_fn(ctx.handle, s);
  if (api.set_ws_fn) {
    if (cudaMalloc(&ctx.ws, 16ull << 20) == cudaSuccess) {
      (void)api.set_ws_fn(ctx.handle, ctx.ws, 16ull << 20);
    } else {
      (void)cudaGetLastError();
      ctx.ws = nullptr;
    }
  }
  ctx.usable = true;
}

void cublas_destroy(CublasCtx& ctx) {
  if (ctx.tried) (void)cudaSetDevice(ctx.dev);
  const auto& api = cublas_api();
  if (ctx.handle && api.destroy_fn) (void)api.destroy_fn(ctx.handle);
  ctx.handle = nullptr;
  if (ctx.ws) { (void)cudaFree(ctx.ws); ctx.ws = nullptr; }
  if (ctx.w_f16) { (void)cudaFree(ctx.w_f16); ctx.w_f16 = nullptr; }
  if (ctx.x_f16) { (void)cudaFree(ctx.x_f16); ctx.x_f16 = nullptr; }
  ctx.w_cap = 0;
  ctx.x_cap = 0;
  ctx.usable = false;
  ctx.tried = false;
}

void launch_g4_linear(CublasCtx* cb, uint32_t w_type, const void* W, size_t row_bytes,
                      const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y,
                      bool add_to_y, bool exact_mode, bool det_mode, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;

  const bool is_native_f16 = (static_cast<int>(w_type) == vx::kern::T_F16);
  const bool is_q8_0 = (static_cast<int>(w_type) == vx::kern::T_Q8_0);

  // 1) Zero-unpack native F16 Tensor Core cuBLAS GEMM (R >= 12, incl. eff_draft=15 & B=16, exact FP16 precision)
  if (is_native_f16 && R >= 12 && !exact_mode && !det_mode && cb && cb->usable &&
      row_bytes == static_cast<size_t>(K) * 2u) {
    const auto& api = cublas_api();
    const size_t x_need = static_cast<size_t>(R) * static_cast<size_t>(K);
    if (x_need > cb->x_cap) {
      if (cb->x_f16) (void)cudaFree(cb->x_f16);
      cb->x_f16 = nullptr;
      cb->x_cap = 0;
      if (cudaMalloc(&cb->x_f16, x_need * sizeof(__half)) == cudaSuccess) {
        cb->x_cap = x_need;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (cb->x_f16) {
      (void)api.set_stream_fn(cb->handle, s);
      k_g4_f32_to_f16_strided<<<static_cast<unsigned>((x_need + 255u) / 256u), 256, 0, s>>>(
          X, ld_x, R, K, cb->x_f16);
      const float alpha = 1.0f;
      const float beta = add_to_y ? 1.0f : 0.0f;
      const int rc = api.gemm_ex_fn(
          cb->handle, kCublasOpT, kCublasOpN, M, R, K,
          &alpha,
          W, kCudaR16F, K,
          cb->x_f16, kCudaR16F, K,
          &beta,
          Y, kCudaR32F, ld_y,
          kCublasCompute32F, kCublasGemmDefaultTensorOp);
      if (rc != 0) vx::fail("gemma4: native F16 cublasGemmEx failed with status {}", rc);
      return;
    }
  }

  // 1b) Fused Zero-Temp Q8_0 Tensor Core GEMM:
  //     - Blackwell sm_120a/121a: Full-rate INT8 IMMA (`mma.m16n8k32.s32.s8.s8.s32`, R=12..64, zero weight dequant!)
  //     - Volta sm_70: Native HMMA.884 (`mma.m8n8k4.f32.f16.f16.f32`, R=12..32)
  //     - Turing/Ampere/Ada sm_75..89: HMMA.16816/1688 (R=12..32)
  const int dev_cc = g4_device_cc();
  if (is_q8_0 && R >= 12 && !exact_mode && !det_mode && (K & 63) == 0 &&
      (row_bytes & 3u) == 0u && ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u)) {
    if (dev_cc >= 120 && R <= 64 && (ld_x & 3) == 0 && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)) {
      const dim3 igrid(static_cast<unsigned>((M + 63) / 64), static_cast<unsigned>((R + 31) / 32));
      k_g4_gemm_q8_0_imma_sm120<<<igrid, 128, 0, s>>>(
          reinterpret_cast<const uint8_t*>(W), row_bytes, X, Y, R, M, K, ld_x, ld_y, add_to_y);
      return;
    }
    if (dev_cc == 70 && R <= 32) {
      k_g4_gemm_q8_0_tc_sm70<<<static_cast<unsigned>((M + 63) / 64), 128, 0, s>>>(
          reinterpret_cast<const uint8_t*>(W), row_bytes, X, Y, R, M, K, ld_x, ld_y, add_to_y);
      return;
    }
    if (dev_cc >= 75 && R <= 32) {
      k_g4_gemm_q8_0_tc_sm86<<<static_cast<unsigned>((M + 63) / 64), 128, 0, s>>>(
          reinterpret_cast<const uint8_t*>(W), row_bytes, X, Y, R, M, K, ld_x, ld_y, add_to_y);
      return;
    }
  }

  // 2) Quantized Tensor Core FP16 GEMM path (R >= 12 for ALL formats incl. Q8_0: hits DFlash eff_draft=15 & B=16!).
  //    Small decode batches (R < 12) use fast 32-bit-coalesced lossless k_g4_gemv_q8_0_f32!
  const int cublas_min_r = 12;
  if (R >= cublas_min_r && !exact_mode && !det_mode && cb && cb->usable) {
    const auto& api = cublas_api();
    const size_t x_need = static_cast<size_t>(R) * static_cast<size_t>(K);
    if (x_need > cb->x_cap) {
      if (cb->x_f16) (void)cudaFree(cb->x_f16);
      cb->x_f16 = nullptr;
      cb->x_cap = 0;
      if (cudaMalloc(&cb->x_f16, x_need * sizeof(__half)) == cudaSuccess) {
        cb->x_cap = x_need;
      } else {
        (void)cudaGetLastError();
      }
    }
    constexpr size_t kMaxTileElems = 32ull * 1024ull * 1024ull;
    const int max_m_tile = std::max(1, static_cast<int>(kMaxTileElems / static_cast<size_t>(K)));
    const int m_tile = std::min(M, max_m_tile);
    const size_t w_need = static_cast<size_t>(m_tile) * static_cast<size_t>(K);
    if (w_need > cb->w_cap) {
      if (cb->w_f16) (void)cudaFree(cb->w_f16);
      cb->w_f16 = nullptr;
      cb->w_cap = 0;
      if (cudaMalloc(&cb->w_f16, w_need * sizeof(__half)) == cudaSuccess) {
        cb->w_cap = w_need;
      } else {
        (void)cudaGetLastError();
      }
    }

    if (cb->x_f16 && cb->w_f16) {
      (void)api.set_stream_fn(cb->handle, s);
      k_g4_f32_to_f16_strided<<<static_cast<unsigned>((x_need + 255) / 256), 256, 0, s>>>(
          X, ld_x, R, K, cb->x_f16);
      const float alpha = 1.0f;
      const float beta = add_to_y ? 1.0f : 0.0f;
      for (int m0 = 0; m0 < M; m0 += m_tile) {
        const int mc = std::min(m_tile, M - m0);
        if (is_q8_0 && (K & 63) == 0 && (row_bytes & 3u) == 0u && ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u)) {
        k_g4_dequant_to_f16_q8_0<<<static_cast<unsigned>((static_cast<int64_t>(mc) * (K >> 6) + 15) / 16), 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(W), row_bytes, m0, mc, K, cb->w_f16);
      } else {
        G4_DISPATCH_GGML(w_type, call_dequant_f16,
                         static_cast<const uint8_t*>(W), row_bytes, m0, mc, K, cb->w_f16, s);
      }
        const int rc = api.gemm_ex_fn(
            cb->handle, kCublasOpT, kCublasOpN, mc, R, K,
            &alpha,
            cb->w_f16, kCudaR16F, K,
            cb->x_f16, kCudaR16F, K,
            &beta,
            Y + m0, kCudaR32F, ld_y,
            kCublasCompute32F, kCublasGemmDefaultTensorOp);
        if (rc != 0) vx::fail("gemma4: cublasGemmEx failed with status {}", rc);
      }
      return;
    }
  }

  // 3) Fast 32-bit-coalesced lossless Q8_0 x FP32 GEMV for R = 1..47 (bit-accurate FP32 FMA, 0 activation quant error!)
  if (is_q8_0 && !exact_mode && !det_mode && (K & 31) == 0 && (ld_x & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(X) & 15u) == 0u) {
    k_g4_gemv_q8_0_f32<<<static_cast<unsigned>((M + 3) / 4), 128, 0, s>>>(
        static_cast<const uint8_t*>(W), row_bytes, X, Y, R, M, K, ld_x, ld_y, add_to_y);
    return;
  }

  G4_DISPATCH_GGML(w_type, call_gemv,
                   static_cast<const uint8_t*>(W), row_bytes, X, Y, R, M, K, ld_x, ld_y, add_to_y, s);
}

void launch_g4_embed_lookup(uint32_t w_type, const void* W, size_t row_bytes,
                            const int32_t* token_ids, int R, int n_embd, int n_vocab,
                            float embd_scale, float* out, cudaStream_t s) {
  if (R <= 0) return;
  G4_DISPATCH_GGML(w_type, call_embed,
                   static_cast<const uint8_t*>(W), row_bytes, token_ids, R, n_embd, n_vocab,
                   embd_scale, out, s);
}

void launch_g4_embed_lookup_fitq1_int8row(const uint8_t* d_u8, const uint16_t* d_scale_f16,
                                          const int32_t* d_tok_ids, int R, int H, int V,
                                          float embd_scale, float* d_x, cudaStream_t s) {
  if (R <= 0 || H <= 0 || V <= 0) return;
  const dim3 grid(static_cast<unsigned>(R), static_cast<unsigned>((H + 255) / 256));
  k_g4_embed_lookup_fitq1_int8row<<<grid, 256, 0, s>>>(
      d_u8, d_scale_f16, d_tok_ids, R, H, V, embd_scale, d_x);
}

void launch_g4_rmsnorm(const float* x, const float* w_opt, float eps, float* out,
                       int R, int D, cudaStream_t s) {
  if (R <= 0) return;
  k_g4_rmsnorm<<<R, 256, 0, s>>>(x, w_opt, eps, out, R, D);
}

void launch_g4_router_input_norm(const float* x, const float* scale_opt, float eps,
                                 float inv_sqrt_d, float* out, int R, int D, cudaStream_t s) {
  if (R <= 0) return;
  k_g4_router_input_norm<<<R, 256, 0, s>>>(x, scale_opt, eps, inv_sqrt_d, out, R, D);
}

void launch_g4_geglu(const float* gate, const float* up, float* out, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  k_g4_geglu<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(gate, up, out, n);
}

void launch_g4_geglu_fused_cells(const float* d_gate_up, float* d_act, int nc, int exp_ff, cudaStream_t s,
                                 const int32_t* d_counts) {
  if (nc <= 0 || exp_ff <= 0) return;
  const dim3 grid(static_cast<unsigned>(nc), static_cast<unsigned>((exp_ff + 255) / 256));
  k_g4_geglu_fused_cells<<<grid, 256, 0, s>>>(d_gate_up, d_act, nc, exp_ff, d_counts);
}

void launch_g4_geglu_split_cells(const float* d_gate, const float* d_up, float* d_act, int nc, int exp_ff,
                                 cudaStream_t s, const int32_t* d_counts) {
  if (nc <= 0 || exp_ff <= 0) return;
  if (!d_counts) {
    launch_g4_geglu(d_gate, d_up, d_act, static_cast<int64_t>(nc) * exp_ff, s);
    return;
  }
  const dim3 grid(static_cast<unsigned>(nc), static_cast<unsigned>((exp_ff + 255) / 256));
  k_g4_geglu_split_cells<<<grid, 256, 0, s>>>(d_gate, d_up, d_act, nc, exp_ff, d_counts);
}

void launch_g4_swiglu(const float* gate, const float* up, float* out, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  k_g4_swiglu<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(gate, up, out, n);
}

void launch_g4_residual_postnorm(const float* base, const float* sub, const float* norm_w_opt,
                                 float eps, float layer_scale, float* dst,
                                 int R, int D, cudaStream_t s) {
  if (R <= 0) return;
  k_g4_residual_postnorm<<<R, 256, 0, s>>>(base, sub, norm_w_opt, eps, layer_scale, dst, R, D);
}

void launch_g4_add2(const float* a, const float* b, float* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  k_g4_add2<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(a, b, dst, n);
}

void launch_g4_softcap_inplace(float* logits, int64_t n, float softcap, cudaStream_t s) {
  if (n <= 0 || softcap <= 0.0f) return;
  k_g4_softcap<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(logits, n, softcap);
}

void launch_g4_pack_tap_bf16(const float* x_f32, uint16_t* dst_bf16,
                             int R, int D, int tap_idx, int n_taps, cudaStream_t s) {
  if (R <= 0 || D <= 0) return;
  const int64_t total = static_cast<int64_t>(R) * D;
  k_g4_pack_tap_bf16<<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(
      x_f32, dst_bf16, R, D, tap_idx, n_taps);
}

void launch_g4_qkv_prep_and_kv_write(
    float* q_io, const float* k_in, const float* v_in_opt,
    const float* q_norm_w_opt, const float* k_norm_w_opt, const float* rope_freqs_opt,
    const int32_t* slot_ids, const int32_t* pos_ids,
    int R, int n_head_q, int n_head_kv, int head_dim, int half_rope,
    float rope_base, bool prop_rope_denom, float rms_eps,
    bool v_norm_noweight, bool is_swa, int kv_cap,
    KvMode kv_mode,
    void* kv_k_pool, void* kv_v_pool,
    void* kv_k_scale_pool, void* kv_v_scale_pool,
    cudaStream_t s) {
  if (R <= 0) return;
  if (head_dim != 128 && head_dim != 256 && head_dim != 512) {
    vx::fail("gemma4: unsupported attention head_dim {} (expected 128, 256, or 512)", head_dim);
  }
  const dim3 grid(static_cast<unsigned>(n_head_q + n_head_kv), static_cast<unsigned>(R));
  k_g4_qkv_prep_and_kv_write<<<grid, 128, 0, s>>>(
      q_io, k_in, v_in_opt, q_norm_w_opt, k_norm_w_opt, rope_freqs_opt,
      slot_ids, pos_ids, R, n_head_q, n_head_kv, head_dim, half_rope,
      rope_base, prop_rope_denom, rms_eps, v_norm_noweight, is_swa, kv_cap,
      kv_mode, kv_k_pool, kv_v_pool, kv_k_scale_pool, kv_v_scale_pool);
}

void launch_g4_attention(
    const float* q_in,
    const void* kv_k_pool, const void* kv_v_pool,
    const void* kv_k_scale_pool, const void* kv_v_scale_pool,
    const int32_t* slot_ids, const int32_t* pos_ids,
    int R, int n_head_q, int n_head_kv, int head_dim,
    float attn_scale, bool is_swa, int sliding_window, int kv_cap,
    int max_kv_len, KvMode kv_mode,
    float* split_scratch, size_t split_scratch_floats,
    float* attn_out, cudaStream_t s,
    bool bidirectional_block, int block_start_pos, int block_len,
    bool det_mode,
    const int32_t* img_bidir_end_opt,
    int contig_slot, int contig_pos0) {
  if (R <= 0) return;
  const auto dinfo = vx::gpu::query_device_exec_info(-1, s);
  const int attn_cc = dinfo.cc;
  if (!det_mode && !bidirectional_block && img_bidir_end_opt == nullptr &&
      kv_mode == KvMode::F16 && contig_slot >= 0 && R >= 16) {
    const __half* k_f16 = static_cast<const __half*>(kv_k_pool);
    const __half* v_f16 = static_cast<const __half*>(kv_v_pool);
    const bool use_fast_f16_prefill =
        dinfo.acc_f32_halved &&
        (attn_cc == 86 || attn_cc == 89 || attn_cc >= 120);
    if (use_fast_f16_prefill) {
      if (head_dim == 128) {
        const dim3 fgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>((R + 63) / 64));
        k_g4_flash_prefill_sm120<128><<<fgrid, 128, 0, s>>>(
            q_in, k_f16, v_f16, contig_slot, contig_pos0, R, n_head_q, n_head_kv,
            attn_scale, is_swa, sliding_window, kv_cap, attn_out);
        return;
      } else if (head_dim == 256) {
        const dim3 fgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>((R + 31) / 32));
        k_g4_flash_prefill_sm120<256><<<fgrid, 128, 0, s>>>(
            q_in, k_f16, v_f16, contig_slot, contig_pos0, R, n_head_q, n_head_kv,
            attn_scale, is_swa, sliding_window, kv_cap, attn_out);
        return;
      } else if (head_dim == 512) {
        const dim3 fgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>((R + 15) / 16));
        k_g4_flash_prefill_sm120<512><<<fgrid, 128, 0, s>>>(
            q_in, k_f16, v_f16, contig_slot, contig_pos0, R, n_head_q, n_head_kv,
            attn_scale, is_swa, sliding_window, kv_cap, attn_out);
        return;
      }
    } else if (attn_cc == 70) {
      if (head_dim == 128) {
        const dim3 fgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>((R + 31) / 32));
        k_g4_flash_prefill_sm70<128><<<fgrid, 128, 0, s>>>(
            q_in, k_f16, v_f16, contig_slot, contig_pos0, R, n_head_q, n_head_kv,
            attn_scale, is_swa, sliding_window, kv_cap, attn_out);
        return;
      } else if (head_dim == 256) {
        const dim3 fgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>((R + 15) / 16));
        k_g4_flash_prefill_sm70<256><<<fgrid, 128, 0, s>>>(
            q_in, k_f16, v_f16, contig_slot, contig_pos0, R, n_head_q, n_head_kv,
            attn_scale, is_swa, sliding_window, kv_cap, attn_out);
        return;
      } else if (head_dim == 512) {
        const dim3 fgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>((R + 7) / 8));
        k_g4_flash_prefill_sm70<512><<<fgrid, 128, 0, s>>>(
            q_in, k_f16, v_f16, contig_slot, contig_pos0, R, n_head_q, n_head_kv,
            attn_scale, is_swa, sliding_window, kv_cap, attn_out);
        return;
      }
    } else if (attn_cc >= 75) {
      if (head_dim == 128) {
        const dim3 fgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>((R + 63) / 64));
        k_g4_flash_prefill_sm86<128><<<fgrid, 128, 0, s>>>(
            q_in, k_f16, v_f16, contig_slot, contig_pos0, R, n_head_q, n_head_kv,
            attn_scale, is_swa, sliding_window, kv_cap, attn_out);
        return;
      } else if (head_dim == 256) {
        const dim3 fgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>((R + 31) / 32));
        k_g4_flash_prefill_sm86<256><<<fgrid, 128, 0, s>>>(
            q_in, k_f16, v_f16, contig_slot, contig_pos0, R, n_head_q, n_head_kv,
            attn_scale, is_swa, sliding_window, kv_cap, attn_out);
        return;
      } else if (head_dim == 512) {
        const dim3 fgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>((R + 15) / 16));
        k_g4_flash_prefill_sm86<512><<<fgrid, 128, 0, s>>>(
            q_in, k_f16, v_f16, contig_slot, contig_pos0, R, n_head_q, n_head_kv,
            attn_scale, is_swa, sliding_window, kv_cap, attn_out);
        return;
      }
    }
  }
  int n_splits = 1;
  const bool fast_f16_dec = (!det_mode && kv_mode == KvMode::F16);
  const int split_min_len = fast_f16_dec ? 64 : 128;
  if (!det_mode && split_scratch != nullptr && R <= 16 && max_kv_len >= split_min_len) {
    const int eff_len = (is_swa && sliding_window > 0) ? std::min(max_kv_len, sliding_window) : max_kv_len;
    const int want = std::clamp(eff_len / (fast_f16_dec ? 32 : 64), 1, 32);
    const size_t per_sp = static_cast<size_t>(R) * n_head_q * static_cast<size_t>(head_dim + 2);
    if (per_sp > 0) {
      const int fit = static_cast<int>(split_scratch_floats / per_sp);
      n_splits = std::max(1, std::min(want, fit));
    }
  }
  const dim3 grid(static_cast<unsigned>(n_head_q), static_cast<unsigned>(R), static_cast<unsigned>(n_splits));
  const dim3 rgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>(R));
  if (fast_f16_dec) {
    const __half* k_f16 = reinterpret_cast<const __half*>(kv_k_pool);
    const __half* v_f16 = reinterpret_cast<const __half*>(kv_v_pool);
    if (head_dim == 128) {
      k_g4_attn_decode_f16<128><<<grid, 128, 0, s>>>(
          q_in, k_f16, v_f16, slot_ids, pos_ids, R, n_head_q, n_head_kv, attn_scale, is_swa, sliding_window, kv_cap,
          n_splits, bidirectional_block, block_start_pos, block_len, img_bidir_end_opt, split_scratch, attn_out);
      if (n_splits > 1) k_g4_attn_reduce<128><<<rgrid, 128, 0, s>>>(split_scratch, R, n_head_q, n_splits, kv_mode, attn_out);
      return;
    } else if (head_dim == 256) {
      k_g4_attn_decode_f16<256><<<grid, 128, 0, s>>>(
          q_in, k_f16, v_f16, slot_ids, pos_ids, R, n_head_q, n_head_kv, attn_scale, is_swa, sliding_window, kv_cap,
          n_splits, bidirectional_block, block_start_pos, block_len, img_bidir_end_opt, split_scratch, attn_out);
      if (n_splits > 1) k_g4_attn_reduce<256><<<rgrid, 128, 0, s>>>(split_scratch, R, n_head_q, n_splits, kv_mode, attn_out);
      return;
    } else if (head_dim == 512) {
      k_g4_attn_decode_f16<512><<<grid, 128, 0, s>>>(
          q_in, k_f16, v_f16, slot_ids, pos_ids, R, n_head_q, n_head_kv, attn_scale, is_swa, sliding_window, kv_cap,
          n_splits, bidirectional_block, block_start_pos, block_len, img_bidir_end_opt, split_scratch, attn_out);
      if (n_splits > 1) k_g4_attn_reduce<512><<<rgrid, 128, 0, s>>>(split_scratch, R, n_head_q, n_splits, kv_mode, attn_out);
      return;
    }
  }
  if (head_dim == 128) {
    k_g4_attn_splitkv<128><<<grid, 128, 0, s>>>(
        q_in, kv_k_pool, kv_v_pool, kv_k_scale_pool, kv_v_scale_pool,
        slot_ids, pos_ids, R, n_head_q, n_head_kv, attn_scale, is_swa, sliding_window, kv_cap,
        n_splits, kv_mode, bidirectional_block, block_start_pos, block_len, img_bidir_end_opt, split_scratch, attn_out);
    if (n_splits > 1) k_g4_attn_reduce<128><<<rgrid, 128, 0, s>>>(split_scratch, R, n_head_q, n_splits, kv_mode, attn_out);
  } else if (head_dim == 256) {
    k_g4_attn_splitkv<256><<<grid, 128, 0, s>>>(
        q_in, kv_k_pool, kv_v_pool, kv_k_scale_pool, kv_v_scale_pool,
        slot_ids, pos_ids, R, n_head_q, n_head_kv, attn_scale, is_swa, sliding_window, kv_cap,
        n_splits, kv_mode, bidirectional_block, block_start_pos, block_len, img_bidir_end_opt, split_scratch, attn_out);
    if (n_splits > 1) k_g4_attn_reduce<256><<<rgrid, 128, 0, s>>>(split_scratch, R, n_head_q, n_splits, kv_mode, attn_out);
  } else if (head_dim == 512) {
    k_g4_attn_splitkv<512><<<grid, 128, 0, s>>>(
        q_in, kv_k_pool, kv_v_pool, kv_k_scale_pool, kv_v_scale_pool,
        slot_ids, pos_ids, R, n_head_q, n_head_kv, attn_scale, is_swa, sliding_window, kv_cap,
        n_splits, kv_mode, bidirectional_block, block_start_pos, block_len, img_bidir_end_opt, split_scratch, attn_out);
    if (n_splits > 1) k_g4_attn_reduce<512><<<rgrid, 128, 0, s>>>(split_scratch, R, n_head_q, n_splits, kv_mode, attn_out);
  } else {
    vx::fail("gemma4: unsupported head_dim {}", head_dim);
  }
}

void launch_g4_router_topk(const float* router_logits, const float* per_exp_scale_opt,
                           int R, int n_exp, int K_top,
                           int32_t* top_ids, float* top_w, cudaStream_t s) {
  if (R <= 0) return;
  if (n_exp <= 0 || n_exp > 8192) vx::fail("gemma4: router n_exp={} out of supported range [1..8192]", n_exp);
  const size_t smem = static_cast<size_t>(n_exp) * (sizeof(float) + sizeof(uint8_t));
  k_g4_router_topk<<<R, 256, smem, s>>>(router_logits, per_exp_scale_opt, R, n_exp, K_top, top_ids, top_w);
}

void launch_g4_build_moe_groups(
    const int32_t* top_ids, const float* top_w,
    int R, int K_top, int E_l, int e0, int ng_launch,
    uint64_t static_slab_base, size_t one_tot, size_t off_up, size_t off_down,
    uint64_t* d_ptrs_gate, uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
    int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w, cudaStream_t s,
    bool det_mode) {
  if (R <= 0 || K_top <= 0 || E_l <= 0 || ng_launch <= 0) return;
  k_g4_build_moe_groups<<<1, 256, 0, s>>>(
      top_ids, top_w, R, K_top, E_l, e0, ng_launch,
      static_slab_base, one_tot, off_up, off_down,
      d_ptrs_gate, d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, det_mode);
}

void launch_g4_moe_gate_up_geglu(
    uint32_t gate_type, size_t gate_row_bytes,
    uint32_t up_type, size_t up_row_bytes,
    int ng, int n_cells, int H, int exp_ff,
    const uint64_t* d_ptrs_gate, const uint64_t* d_ptrs_up,
    const int32_t* d_starts, const int32_t* d_cell_row,
    const float* e_in, float* h_act_out, cudaStream_t s,
    float* tmp_up_scratch, bool det_mode) {
  if (ng <= 0 || n_cells <= 0) return;
  const int cc = g4_device_cc();
  const bool x_align16 = ((reinterpret_cast<uintptr_t>(e_in) & 15u) == 0u) && ((H & 31) == 0);
  const bool use_tc_sm120 = !det_mode && x_align16 && cc >= 120 && vx::gpu::compiled_binary_has_sm120a_fp4(s) && (n_cells >= 4 * ng);
  const bool use_tc_sm70 = !det_mode && x_align16 && cc == 70 && (n_cells >= 4 * ng);
  const bool use_tc = !det_mode && x_align16 && cc >= 75 && (n_cells >= 4 * ng);
  const int nz_sm120 = (n_cells >= 2048) ? 16 : ((n_cells >= 512) ? 8 : 4);
  const int nz_sm70 = (n_cells >= 1024) ? 8 : ((n_cells >= 256) ? 4 : 1);
  if (gate_type == up_type) {
    if (use_tc_sm120) {
      if (static_cast<int>(gate_type) == vx::kern::T_MXFP4 && (H & 63) == 0) {
        const dim3 grid(static_cast<unsigned>((exp_ff + 63) / 64), static_cast<unsigned>(ng), static_cast<unsigned>(nz_sm120));
        k_g4_moe_gate_up_geglu_mxfp4_sm120<<<grid, 128, 0, s>>>(
            ng, H, exp_ff, gate_row_bytes, up_row_bytes, d_ptrs_gate, d_ptrs_up, d_starts, d_cell_row, e_in, h_act_out);
        return;
      }
      G4_DISPATCH_GGML(gate_type, call_moe_gate_up_same_mxfp8_sm120,
                       ng, H, exp_ff, gate_row_bytes, up_row_bytes,
                       d_ptrs_gate, d_ptrs_up, d_starts, d_cell_row, e_in, h_act_out, nz_sm120, s);
      return;
    }
    if (use_tc_sm70) {
      G4_DISPATCH_GGML(gate_type, call_moe_gate_up_same_tc_sm70,
                       ng, H, exp_ff, gate_row_bytes, up_row_bytes,
                       d_ptrs_gate, d_ptrs_up, d_starts, d_cell_row, e_in, h_act_out, nz_sm70, s);
      return;
    }
    if (use_tc) {
      if (static_cast<int>(gate_type) == vx::kern::T_Q4_K && (H & 255) == 0 &&
          (gate_row_bytes & 3u) == 0u && (up_row_bytes & 3u) == 0u) {
        const int nz = (n_cells >= 2048) ? 16 : ((n_cells >= 512) ? 8 : 4);
        const dim3 grid(static_cast<unsigned>((exp_ff + 63) / 64), static_cast<unsigned>(ng), static_cast<unsigned>(nz));
        k_g4_moe_gate_up_geglu_q4_k_tc_sm86<<<grid, 128, 0, s>>>(
            ng, H, exp_ff, gate_row_bytes, up_row_bytes, d_ptrs_gate, d_ptrs_up, d_starts, d_cell_row, e_in, h_act_out);
        return;
      }
      G4_DISPATCH_GGML(gate_type, call_moe_gate_up_same_tc,
                       ng, H, exp_ff, gate_row_bytes, up_row_bytes,
                       d_ptrs_gate, d_ptrs_up, d_starts, d_cell_row, e_in, h_act_out, s);
      return;
    }
    if (!det_mode && x_align16 && static_cast<int>(gate_type) == vx::kern::T_Q4_K && (H & 255) == 0) {
      const dim3 grid(static_cast<unsigned>((exp_ff + 3) / 4), static_cast<unsigned>(ng));
      k_g4_moe_gate_up_geglu_q4_k_f32<<<grid, 128, 0, s>>>(
          ng, H, exp_ff, gate_row_bytes, up_row_bytes,
          d_ptrs_gate, d_ptrs_up, d_starts, d_cell_row, e_in, h_act_out);
      return;
    }
    G4_DISPATCH_GGML(gate_type, call_moe_gate_up_same,
                     ng, H, exp_ff, gate_row_bytes, up_row_bytes,
                     d_ptrs_gate, d_ptrs_up, d_starts, d_cell_row, e_in, h_act_out, s);
    return;
  }
  float* tmp_up = tmp_up_scratch;
  bool owned_tmp = false;
  if (!tmp_up) {
    G4K_CK(cudaMalloc(&tmp_up, static_cast<size_t>(n_cells) * exp_ff * sizeof(float)));
    owned_tmp = true;
  }
  if (use_tc_sm120) {
    G4_DISPATCH_GGML(gate_type, call_moe_proj_mxfp8_sm120,
                     ng, H, exp_ff, gate_row_bytes, d_ptrs_gate, d_starts, d_cell_row, e_in, h_act_out, nz_sm120, s);
    G4_DISPATCH_GGML(up_type, call_moe_proj_mxfp8_sm120,
                     ng, H, exp_ff, up_row_bytes, d_ptrs_up, d_starts, d_cell_row, e_in, tmp_up, nz_sm120, s);
  } else if (use_tc_sm70) {
    G4_DISPATCH_GGML(gate_type, call_moe_proj_tc_sm70,
                     ng, H, exp_ff, gate_row_bytes, d_ptrs_gate, d_starts, d_cell_row, e_in, h_act_out, nz_sm70, s);
    G4_DISPATCH_GGML(up_type, call_moe_proj_tc_sm70,
                     ng, H, exp_ff, up_row_bytes, d_ptrs_up, d_starts, d_cell_row, e_in, tmp_up, nz_sm70, s);
  } else if (use_tc) {
    G4_DISPATCH_GGML(gate_type, call_moe_proj_tc,
                     ng, H, exp_ff, gate_row_bytes, d_ptrs_gate, d_starts, d_cell_row, e_in, h_act_out, s);
    G4_DISPATCH_GGML(up_type, call_moe_proj_tc,
                     ng, H, exp_ff, up_row_bytes, d_ptrs_up, d_starts, d_cell_row, e_in, tmp_up, s);
  } else {
    G4_DISPATCH_GGML(gate_type, call_moe_proj,
                     ng, H, exp_ff, gate_row_bytes, d_ptrs_gate, d_starts, d_cell_row, e_in, h_act_out, s);
    G4_DISPATCH_GGML(up_type, call_moe_proj,
                     ng, H, exp_ff, up_row_bytes, d_ptrs_up, d_starts, d_cell_row, e_in, tmp_up, s);
  }
  launch_g4_geglu(h_act_out, tmp_up, h_act_out, static_cast<int64_t>(n_cells) * exp_ff, s);
  if (owned_tmp) {
    G4K_CK(cudaStreamSynchronize(s));
    (void)cudaFree(tmp_up);
  }
}

void launch_g4_moe_down(
    uint32_t down_type, size_t down_row_bytes,
    int ng, int n_cells, int exp_ff, int H,
    bool atomic_out,
    const uint64_t* d_ptrs_down,
    const int32_t* d_starts, const int32_t* d_cell_row, const float* d_cell_w,
    const float* h_act, float* cell_out_opt, float* z_out, cudaStream_t s) {
  if (ng <= 0 || n_cells <= 0) return;
  const int cc = g4_device_cc();
  const bool x_align16 = ((reinterpret_cast<uintptr_t>(h_act) & 15u) == 0u) && ((exp_ff & 31) == 0);
  if (atomic_out && x_align16 && (n_cells >= 4 * ng)) {
    if (cc >= 120 && vx::gpu::compiled_binary_has_sm120a_fp4(s)) {
      const int nz = (n_cells >= 2048) ? 16 : ((n_cells >= 512) ? 8 : 4);
      if (static_cast<int>(down_type) == vx::kern::T_MXFP4 && (exp_ff & 63) == 0) {
        const dim3 grid(static_cast<unsigned>((H + 127) / 128), static_cast<unsigned>(ng), static_cast<unsigned>(nz));
        k_g4_moe_down_mxfp4_sm120<<<grid, 128, 0, s>>>(
            ng, exp_ff, H, down_row_bytes, d_ptrs_down, d_starts, d_cell_row, d_cell_w, h_act, z_out);
        return;
      }
      G4_DISPATCH_GGML(down_type, call_moe_down_mxfp8_sm120,
                       ng, exp_ff, H, down_row_bytes,
                       d_ptrs_down, d_starts, d_cell_row, d_cell_w, h_act, z_out, nz, s);
      return;
    }
    if (cc == 70) {
      const int nz = (n_cells >= 1024) ? 8 : ((n_cells >= 256) ? 4 : 1);
      G4_DISPATCH_GGML(down_type, call_moe_down_tc_sm70,
                       ng, exp_ff, H, down_row_bytes,
                       d_ptrs_down, d_starts, d_cell_row, d_cell_w, h_act, z_out, nz, s);
      return;
    }
    if (cc >= 75) {
      if (static_cast<int>(down_type) == vx::kern::T_Q5_1 && (down_row_bytes & 3u) == 0u) {
        const int nz = (n_cells >= 2048) ? 8 : 4;
        const dim3 grid(static_cast<unsigned>((H + 63) / 64), static_cast<unsigned>(ng), static_cast<unsigned>(nz));
        k_g4_moe_down_q5_1_tc_sm86<<<grid, 128, 0, s>>>(
            ng, exp_ff, H, down_row_bytes, d_ptrs_down, d_starts, d_cell_row, d_cell_w, h_act, z_out);
        return;
      }
      G4_DISPATCH_GGML(down_type, call_moe_down_tc,
                       ng, exp_ff, H, down_row_bytes,
                       d_ptrs_down, d_starts, d_cell_row, d_cell_w, h_act, z_out, s);
      return;
    }
  }
  if (atomic_out && x_align16) {
    if (static_cast<int>(down_type) == vx::kern::T_Q5_1) {
      const dim3 grid(static_cast<unsigned>((H + 7) / 8), static_cast<unsigned>(ng));
      k_g4_moe_down_q5_1_f32<<<grid, 128, 0, s>>>(
          ng, exp_ff, H, down_row_bytes, d_ptrs_down, d_starts, d_cell_row, d_cell_w, h_act, z_out);
      return;
    }
    if (static_cast<int>(down_type) == vx::kern::T_Q8_0) {
      const dim3 grid(static_cast<unsigned>((H + 3) / 4), static_cast<unsigned>(ng));
      k_g4_moe_down_q8_0_f32<<<grid, 128, 0, s>>>(
          ng, exp_ff, H, down_row_bytes, d_ptrs_down, d_starts, d_cell_row, d_cell_w, h_act, z_out);
      return;
    }
  }
  G4_DISPATCH_GGML(down_type, call_moe_down,
                   ng, exp_ff, H, down_row_bytes, atomic_out,
                   d_ptrs_down, d_starts, d_cell_row, d_cell_w, h_act, cell_out_opt, z_out, s);
}

void launch_g4_moe_reduce_cells(const float* cell_out, const int32_t* cell_row,
                                int n_cells, int R, int H, float* z_out, cudaStream_t s) {
  if (n_cells <= 0 || R <= 0) return;
  const dim3 grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(R));
  k_g4_moe_reduce_cells<<<grid, 256, 0, s>>>(cell_out, cell_row, n_cells, R, H, z_out);
}

void launch_g4_unpack_bf16(const uint16_t* src_bf16, int64_t n, float* dst_f32, cudaStream_t s) {
  if (n <= 0) return;
  k_g4_unpack_bf16<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(src_bf16, n, dst_f32);
}

__global__ void k_g4_fill_slot_pos(int32_t* __restrict__ d_slots, int32_t* __restrict__ d_pos,
                                   int32_t slot, int32_t start_pos, int n,
                                   int32_t* __restrict__ d_tok0_opt, int32_t tok0) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i < n) {
    d_slots[i] = slot;
    d_pos[i] = start_pos + i;
    if (i == 0 && d_tok0_opt != nullptr) d_tok0_opt[0] = tok0;
  }
}

void launch_g4_fill_rows(const float* row_vec, int n_rows, int D, float* dst, cudaStream_t s) {
  if (n_rows <= 0 || D <= 0) return;
  const int64_t total = static_cast<int64_t>(n_rows) * D;
  k_g4_fill_rows<<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(row_vec, n_rows, D, dst);
}

void launch_g4_fill_slot_pos(int32_t* d_slots, int32_t* d_pos, int32_t slot, int32_t start_pos, int n,
                             cudaStream_t s, int32_t* d_tok0_opt, int32_t tok0) {
  if (n <= 0) return;
  const unsigned blk = 128u;
  const unsigned grd = static_cast<unsigned>((n + 127) / 128);
  k_g4_fill_slot_pos<<<grd, blk, 0, s>>>(d_slots, d_pos, slot, start_pos, n, d_tok0_opt, tok0);
}

void launch_g4_argmax_simple(const float* logits, int R, int V, int32_t* argmax_out, cudaStream_t s) {
  if (R <= 0) return;
  k_g4_argmax_simple<<<R, 256, 0, s>>>(logits, R, V, argmax_out);
}

void launch_g4_row_amax_f32(const float* X, float* row_amax, int R, int K, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  k_g4_row_amax_f32<<<static_cast<unsigned>(R), 256, 0, s>>>(X, row_amax, R, K);
}

void launch_g4_quantize_a8_with_amax(const float* X, const float* row_amax,
                                     int8_t* dst_i8, float* x_scale, int32_t* x_sum,
                                     int R, int K, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  k_g4_quantize_a8_with_amax<<<static_cast<unsigned>(R), 256, 0, s>>>(X, row_amax, dst_i8, x_scale, x_sum, R, K);
}


void launch_g4_ds_build(
    const G4DsBuildJob* jobs, int n_jobs, const vx::spec::ds::Params* params,
    float* rows, int V, const uint32_t* masks, const int32_t* pen_tok, const int32_t* pen_cnt,
    vx::spec::ds::RowDist* dists, int32_t* list_ids, double* list_e, int cap, cudaStream_t s) {
  if (n_jobs <= 0) return;
  k_g4_ds_build<<<static_cast<unsigned>(n_jobs), vx::spec::ds::kBuildBlock, 0, s>>>(
      jobs, params, rows, V, masks, pen_tok, pen_cnt, dists, list_ids, list_e, cap);
}

void launch_g4_ds_draw_plain(
    const G4DsPlainDrawJob* jobs, int n_jobs, const vx::spec::ds::Params* params,
    const vx::spec::ds::RowDist* dists, const float* rows, const int32_t* ids, const double* e,
    int cap, int V, int32_t* out_tok, cudaStream_t s) {
  if (n_jobs <= 0) return;
  const G4DsRowSet rs{dists, rows, ids, e, cap, V};
  k_g4_ds_draw_plain<<<static_cast<unsigned>(n_jobs), vx::spec::ds::kBlock, 0, s>>>(jobs, params, rs, out_tok);
}

void launch_g4_ds_draw_draft(
    const G4DsDraftDrawJob* jobs, int n_jobs, const vx::spec::ds::Params* params,
    const vx::spec::ds::RowDist* dists, const float* rows, const int32_t* ids, const double* e,
    int cap, int V, int32_t* out_tok, cudaStream_t s) {
  if (n_jobs <= 0) return;
  const G4DsRowSet qs{dists, rows, ids, e, cap, V};
  k_g4_ds_draw_draft<<<static_cast<unsigned>(n_jobs), vx::spec::ds::kBlock, 0, s>>>(jobs, params, qs, out_tok);
}

void launch_g4_ds_walk_chain(
    const vx::spec::ds::WNode* nodes, const int32_t* cand,
    const vx::spec::ds::Params* param, int root_pos, int V, int cap,
    const vx::spec::ds::RowDist* tgt_dists, const float* tgt_rows, const int32_t* tgt_ids, const double* tgt_e,
    const vx::spec::ds::RowDist* q_dists, const float* q_rows, const int32_t* q_ids, const double* q_e,
    vx::spec::ds::WalkOut* out, cudaStream_t s) {
  const G4DsRowSet tgt{tgt_dists, tgt_rows, tgt_ids, tgt_e, cap, V};
  const G4DsRowSet qs{q_dists, q_rows, q_ids, q_e, cap, V};
  k_g4_ds_walk_chain<<<1, vx::spec::ds::kBlock, 0, s>>>(nodes, cand, param, root_pos, tgt, qs, out);
}

}  // namespace vx::gemma4::kern
