// Native Ampere sm_80/sm_86 CUDA kernels for Gemma 4 MoE (26B-A4B) and DFlash drafter.
#include "gemma4/gemma4_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "core/error.h"
#include "gpu/cublas_loader.h"
#include "kern/deq.cuh"
#include "kern/kv_q4.cuh"
#include "kern/kv_q8.cuh"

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

__global__ void __launch_bounds__(256) k_g4_geglu(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) out[i] = g4_gelu_tanh(gate[i]) * up[i];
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

  // Tensor Core FP16 GEMM path for prefill / large batches (R >= 16) when not in exact/deterministic mode.
  if (R >= 16 && !exact_mode && !det_mode && cb && cb->usable) {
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
    // Cap FP16 dequantized weight tile at 64 MiB (32M halfs) so even 262K vocab lm_head never OOMs.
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
        G4_DISPATCH_GGML(w_type, call_dequant_f16,
                         static_cast<const uint8_t*>(W), row_bytes, m0, mc, K, cb->w_f16, s);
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
    const int32_t* img_bidir_end_opt) {
  if (R <= 0) return;
  int n_splits = 1;
  if (!det_mode && split_scratch != nullptr && R <= 16 && max_kv_len >= 128) {
    const int eff_len = (is_swa && sliding_window > 0) ? std::min(max_kv_len, sliding_window) : max_kv_len;
    const int want = std::clamp(eff_len / 64, 1, 32);
    const size_t per_sp = static_cast<size_t>(R) * n_head_q * static_cast<size_t>(head_dim + 2);
    if (per_sp > 0) {
      const int fit = static_cast<int>(split_scratch_floats / per_sp);
      n_splits = std::max(1, std::min(want, fit));
    }
  }
  const dim3 grid(static_cast<unsigned>(n_head_q), static_cast<unsigned>(R), static_cast<unsigned>(n_splits));
  const dim3 rgrid(static_cast<unsigned>(n_head_q), static_cast<unsigned>(R));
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

void launch_g4_moe_gate_up_geglu(
    uint32_t gate_type, size_t gate_row_bytes,
    uint32_t up_type, size_t up_row_bytes,
    int ng, int n_cells, int H, int exp_ff,
    const uint64_t* d_ptrs_gate, const uint64_t* d_ptrs_up,
    const int32_t* d_starts, const int32_t* d_cell_row,
    const float* e_in, float* h_act_out, cudaStream_t s,
    float* tmp_up_scratch) {
  if (ng <= 0 || n_cells <= 0) return;
  if (gate_type == up_type) {
    G4_DISPATCH_GGML(gate_type, call_moe_gate_up_same,
                     ng, H, exp_ff, gate_row_bytes, up_row_bytes,
                     d_ptrs_gate, d_ptrs_up, d_starts, d_cell_row, e_in, h_act_out, s);
    return;
  }
  // Mixed quant gate vs up: reuse caller's pre-allocated scratch buffer (zero hot-path cudaMalloc/sync!).
  float* tmp_up = tmp_up_scratch;
  bool owned_tmp = false;
  if (!tmp_up) {
    G4K_CK(cudaMalloc(&tmp_up, static_cast<size_t>(n_cells) * exp_ff * sizeof(float)));
    owned_tmp = true;
  }
  G4_DISPATCH_GGML(gate_type, call_moe_proj,
                   ng, H, exp_ff, gate_row_bytes, d_ptrs_gate, d_starts, d_cell_row, e_in, h_act_out, s);
  G4_DISPATCH_GGML(up_type, call_moe_proj,
                   ng, H, exp_ff, up_row_bytes, d_ptrs_up, d_starts, d_cell_row, e_in, tmp_up, s);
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

}  // namespace vx::gemma4::kern
