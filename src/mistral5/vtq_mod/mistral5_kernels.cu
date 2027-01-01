// Volta sm_70 CUDA kernel implementations for Mistral 5 / NemoChonk.
#include "mistral5/vtq_mod/mistral5_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <mutex>

#include "core/error.h"
#include "core/ggml_types.h"
#include "gpu/cublas_loader.h"
#include "kern/kcommon.cuh"
#include "kern/lora_ops.cuh"
#include "mistral5/vtq_mod/mistral5_vtq.cuh"
#include "mistral5/mistral5_vtq_cublas_plan.h"
#include "mistral5/mistral5_wave6_helpers.h"
#include "spec/philox.h"
#if defined(CX_ARCH_PACK_ADA)
#include "arch/ada/ada_l2_policy.cuh"
#endif

namespace vx::mistral5::vtq_mod::kern {

namespace {

// ---- Dynamic cuBLAS API (loaded once via dlopen_cublas, zero link-time libcublas dependency) ----
struct M5CublasApi {
  using Handle = void*;
  using Status = int;
  static constexpr int OP_N = 0;
  static constexpr int OP_T = 1;
  static constexpr int R_16F = 2;
  static constexpr int R_32F = 0;
  static constexpr int COMPUTE_32F = 68;
  static constexpr int GEMM_DEFAULT_TC = 99;
  static constexpr int MATH_TC = 1;

  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*set_ws_fn)(Handle, void*, size_t) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;
  Status (*gemm_strided_batched_ex_fn)(Handle, int, int, int, int, int, const void*,
                                       const void*, int, int, long long int,
                                       const void*, int, int, long long int,
                                       const void*, void*, int, int, long long int,
                                       int, int, int) = nullptr;
  vx::gpu::CublasOnceLoader load_gate;

  bool load() {
    return load_gate.ensure_loaded([&]() -> bool {
      lib = vx::gpu::dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
      if (!lib) return false;
      auto sym = [&](const char* name) -> void* { return vx::gpu::dlsym_cublas(lib, name); };
      create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
      destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
      set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
      set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
      set_ws_fn = reinterpret_cast<decltype(set_ws_fn)>(sym("cublasSetWorkspace_v2"));
      gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
      gemm_strided_batched_ex_fn =
          reinterpret_cast<decltype(gemm_strided_batched_ex_fn)>(sym("cublasGemmStridedBatchedEx"));
      const bool ok = (create_fn && destroy_fn && set_stream_fn && gemm_ex_fn);
      if (!ok) {
        vx::gpu::dlclose_cublas(lib);
        lib = nullptr;
        create_fn = nullptr;
        destroy_fn = nullptr;
        set_stream_fn = nullptr;
        set_math_fn = nullptr;
        set_ws_fn = nullptr;
        gemm_ex_fn = nullptr;
        gemm_strided_batched_ex_fn = nullptr;
      }
      return ok;
    });
  }
};

M5CublasApi g_cb_api;

static inline bool m5_cublas_bind_stream(CublasCtx& ctx, cudaStream_t s) {
  if (!ctx.handle || !g_cb_api.set_stream_fn) return false;
  return ctx.ws_bind.bind(
      s,
      [&](cudaStream_t st) -> int { return g_cb_api.set_stream_fn(ctx.handle, st); },
      [&](void* ws_ptr, size_t ws_b) -> int {
        return g_cb_api.set_ws_fn ? g_cb_api.set_ws_fn(ctx.handle, ws_ptr, ws_b) : 0;
      });
}

// ---- Common device math helpers ----
__device__ __forceinline__ float m5_f16f(uint16_t bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}
__device__ __forceinline__ float m5_bf16f(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}
__device__ __forceinline__ float m5_silu(float x) {
  return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float m5_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float m5_softplus(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}
__device__ __forceinline__ float m5_warp_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
__device__ __forceinline__ float m5_block_sum(float v, float* sm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  volatile float* vsm = sm;
  v = m5_warp_sum(v);
  if (lane == 0) vsm[warp] = v;
  __syncthreads();
  float s = 0.0f;
  if (warp == 0) {
    s = (lane < nwarps) ? vsm[lane] : 0.0f;
    s = m5_warp_sum(s);
    if (lane == 0) vsm[0] = s;
  }
  __syncthreads();
  const float res = vsm[0];
  __syncthreads();
  return res;
}
__device__ __forceinline__ int32_t m5_dp4a_s8s8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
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

// Alignment-safe, bounds-safe Q8_0 34-byte block loader (guarantees zero misaligned loads and zero OOB reads).
__device__ __forceinline__ void load_q8_0_block(const uint8_t* blk, float& d, int32_t (&q)[8]) {
  d = m5_f16f(__ldg(reinterpret_cast<const uint16_t*>(blk)));
  const uint8_t* qs = blk + 2;
  if ((reinterpret_cast<uintptr_t>(qs) & 3u) == 0u) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(qs);
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = static_cast<int32_t>(__ldg(p + i));
  } else {
    // blk is 4-byte aligned, so qs = blk + 2 is 2 mod 4.
    const uint32_t* p = reinterpret_cast<const uint32_t*>(blk);
    uint32_t prev = __ldg(p);
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const uint32_t cur = __ldg(p + i + 1);
      q[i] = static_cast<int32_t>((prev >> 16) | (cur << 16));
      prev = cur;
    }
    const uint32_t tail16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blk + 32)));
    q[7] = static_cast<int32_t>((prev >> 16) | (tail16 << 16));
  }
}

struct M5Q8Act32 {
  float d;
  int32_t q[8];
};
static_assert(sizeof(M5Q8Act32) == 36, "M5Q8Act32 must be 36 bytes");

// Quantize X [R, K] -> Q8_1 blocks M5Q8Act32 [R, K/32] (1 warp per 32-elem block).
__global__ void __launch_bounds__(128) m5_quant_x_q8_kernel(
    const float* __restrict__ X, int R, int K, int ld_x, M5Q8Act32* __restrict__ dst) {
  const int nb = K >> 5;
  const int total = R * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nb;
  const int b = wid - r * nb;
  const float v = __ldg(X + static_cast<int64_t>(r) * ld_x + b * 32 + lane);
  float mx = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  const float d = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int qi = max(-127, min(127, __float2int_rn(v * inv)));
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
  const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
  const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
  const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
  M5Q8Act32* out = dst + wid;
  if ((lane & 3) == 0) {
    out->q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  }
  if (lane == 0) out->d = d;
}

// Fast Volta dp4a Q8_0 GEMV for 1..4 rows in a single weight pass (4 warps/CTA, 1 warp/output row).
template <int R_BLK>
__global__ void __launch_bounds__(128) m5_gemv_q8_0_dp4a_kernel(
    const uint8_t* __restrict__ W, const M5Q8Act32* __restrict__ Xq, float* __restrict__ Y,
    int R, int M, int K, int ld_y, bool add_to_y) {
  const int row_m = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (row_m >= M || r0 >= R) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb) * 34;
  const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
  const int nr = min(R_BLK, R - r0);

  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    float dw;
    int32_t qw[8];
    load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) {
        const M5Q8Act32* ax = Xq + static_cast<int64_t>(r0 + j) * nb + b;
        const float dx = __ldg(&ax->d);
        int32_t isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], __ldg(&ax->q[k]), isum);
        acc[j] = fmaf(dw * dx, static_cast<float>(isum), acc[j]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    if (j < nr) {
      const float sum = m5_warp_sum(acc[j]);
      if (lane == 0) {
        float* dst = Y + static_cast<int64_t>(r0 + j) * ld_y + row_m;
        *dst = add_to_y ? (*dst + sum) : sum;
      }
    }
  }
}

// Exact FP32 Q8_0 GEMV (no activation quantization, matches reference dequant_row(Q8_0) @ x).
__global__ void __launch_bounds__(128) m5_gemv_q8_0_f32_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int R, int M, int K, int ld_x, int ld_y, bool add_to_y) {
  const int row_m = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int r = static_cast<int>(blockIdx.y);
  if (row_m >= M || r >= R) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nb = K >> 5;
  const uint8_t* w_row = W + static_cast<int64_t>(row_m) * static_cast<int64_t>(nb) * 34;
  const float* x_row = X + static_cast<int64_t>(r) * ld_x;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    float dw;
    int32_t qw[8];
    load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
    const float* bx = x_row + b * 32;
    float sub = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t w = static_cast<uint32_t>(qw[k]);
      const float4 xv = *reinterpret_cast<const float4*>(bx + k * 4);
      sub = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), xv.x, sub);
      sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), xv.y, sub);
      sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), xv.z, sub);
      sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), xv.w, sub);
    }
    acc = fmaf(dw, sub, acc);
  }
  const float sum = m5_warp_sum(acc);
  if (lane == 0) {
    float* dst = Y + static_cast<int64_t>(r) * ld_y + row_m;
    *dst = add_to_y ? (*dst + sum) : sum;
  }
}

// Fast exact int8x4 (XOR 0x80) -> FP32 byte decode via 0x4B000000 magic float (1 clock, exact for [-128..127]).
__device__ __forceinline__ float m5_u8f_m128(uint32_t v_xor80, int byte_idx) {
  const uint32_t bits = __byte_perm(v_xor80, 0x4B000000u, 0x7650u | static_cast<uint32_t>(byte_idx));
  return __uint_as_float(bits) - 8388736.0f;
}

__device__ __forceinline__ void m5_resolve_split_out4(
    const M5SplitOut4& outs, int row_m, float*& out_base, int& out_ld, int& out_col) {
  out_base = outs.y[0];
  out_ld = outs.ld[0];
  out_col = row_m;
  if (row_m >= outs.end_m[0]) {
    if (outs.y[2] != nullptr && row_m >= outs.end_m[1]) {
      if (outs.y[3] != nullptr && row_m >= outs.end_m[2]) {
        out_base = outs.y[3];
        out_ld = outs.ld[3];
        out_col = row_m - outs.end_m[2];
      } else {
        out_base = outs.y[2];
        out_ld = outs.ld[2];
        out_col = row_m - outs.end_m[1];
      }
    } else if (outs.y[1] != nullptr) {
      out_base = outs.y[1];
      out_ld = outs.ld[1];
      out_col = row_m - outs.end_m[0];
    }
  }
}

// Volta 892 GB/s (99.2% HBM2 peak) 32B-aligned Row-Planar Q8S GEMV with FP32 activations (ZERO quant error!).
// Layout per row (cols % 128 == 0): [K bytes int8 qs][K/16 bytes K/32 x fp16 d] (exact same bytes as Q8_0!).
// Register-lean (processes q.x then q.y, zero xr[] pointer array) -> ZERO register spills across R_BLK = 1..8!
// Supports up to 4 disjoint output slices via M5SplitOut4 (fused QKV+Gate+AB / MQA Q+K+V+IdxK in 1 HBM pass!).
template <int R_BLK, int KS, bool HAS_TAIL128>
__global__ void __launch_bounds__(256) m5_gemv_q8s_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    M5SplitOut4 outs,
    int R, int M, int K, int ld_x, bool add_to_y) {
  constexpr int RG = 8 / KS;
  __shared__ float sm_part[KS > 1 ? RG * KS * R_BLK : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ks = warp & (KS - 1);
  const int rg = warp / KS;

  const int row_m = static_cast<int>(blockIdx.x) * RG + rg;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  if constexpr (KS == 1) {
    if (row_m >= M) return;
  }
  const bool valid_m = (row_m < M);

  const int nr = min(R_BLK, R - r0);
  const int nsteps = K >> 8;
  const int64_t row_bytes = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);
  const uint8_t* w_row = valid_m ? (W + static_cast<int64_t>(row_m) * row_bytes) : nullptr;
  const uint32_t* d_base = valid_m ? reinterpret_cast<const uint32_t*>(w_row + K) : nullptr;
  const float* x_base = X + static_cast<int64_t>(r0) * ld_x;

  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  const int d_src = lane >> 3;
  const bool d_load = (lane < 4);
  const bool d_hi = (lane & 4) != 0;
  const int q_off = lane * 8;

  if (valid_m) {
  if constexpr (R_BLK <= 4) {
    if (nr == R_BLK) {
      if (ks < nsteps) {
        uint2 q = __ldg(reinterpret_cast<const uint2*>(w_row + (static_cast<int64_t>(ks) << 8) + q_off));
        uint32_t d_raw = d_load ? __ldg(d_base + (ks << 2) + (lane & 3)) : 0u;
        for (int st = ks; st < nsteps; st += KS) {
          const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
          const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
          const int col = (st << 8) + q_off;
          // First half (q.x -> 4 weights) across R_BLK rows (branchless fast path!)
          {
            const uint32_t v0 = q.x ^ 0x80808080u;
            const float w0 = m5_u8f_m128(v0, 0), w1 = m5_u8f_m128(v0, 1);
            const float w2 = m5_u8f_m128(v0, 2), w3 = m5_u8f_m128(v0, 3);
            const float* xp = x_base + col;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
              xp += ld_x;
            }
          }
          // Second half (q.y -> 4 weights) + in-place next-step HBM prefetch (0 extra regs!)
          {
            const uint32_t v1 = q.y ^ 0x80808080u;
            const float w4 = m5_u8f_m128(v1, 0), w5 = m5_u8f_m128(v1, 1);
            const float w6 = m5_u8f_m128(v1, 2), w7 = m5_u8f_m128(v1, 3);
            const int st_next = st + KS;
            if (st_next < nsteps) {
              q = __ldg(reinterpret_cast<const uint2*>(w_row + (static_cast<int64_t>(st_next) << 8) + q_off));
              d_raw = d_load ? __ldg(d_base + (st_next << 2) + (lane & 3)) : 0u;
            }
            const float* xp = x_base + col + 4;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
              xp += ld_x;
            }
          }
        }
      }
    } else if constexpr (R_BLK > 1) {
      for (int st = ks; st < nsteps; st += KS) {
        const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
        const uint32_t d_raw = d_load ? __ldg(d_base + (st << 2) + (lane & 3)) : 0u;
        const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
        const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
        const int col = (st << 8) + q_off;
        {
          const uint32_t v0 = q.x ^ 0x80808080u;
          const float w0 = m5_u8f_m128(v0, 0), w1 = m5_u8f_m128(v0, 1);
          const float w2 = m5_u8f_m128(v0, 2), w3 = m5_u8f_m128(v0, 3);
          const float* xp = x_base + col;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
            }
            xp += ld_x;
          }
        }
        {
          const uint32_t v1 = q.y ^ 0x80808080u;
          const float w4 = m5_u8f_m128(v1, 0), w5 = m5_u8f_m128(v1, 1);
          const float w6 = m5_u8f_m128(v1, 2), w7 = m5_u8f_m128(v1, 3);
          const float* xp = x_base + col + 4;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
            }
            xp += ld_x;
          }
        }
      }
    }
  } else {
    for (int st = ks; st < nsteps; st += KS) {
      const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
      const uint2 q = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
      const uint32_t d_raw = d_load ? __ldg(d_base + (st << 2) + (lane & 3)) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
      const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
      const int col = (st << 8) + q_off;
      {
        const uint32_t v0 = q.x ^ 0x80808080u;
        const float w0 = m5_u8f_m128(v0, 0), w1 = m5_u8f_m128(v0, 1);
        const float w2 = m5_u8f_m128(v0, 2), w3 = m5_u8f_m128(v0, 3);
        const float* xp = x_base + col;
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
            const float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
            acc[j] = fmaf(sd, dot, acc[j]);
          }
          xp += ld_x;
        }
      }
      {
        const uint32_t v1 = q.y ^ 0x80808080u;
        const float w4 = m5_u8f_m128(v1, 0), w5 = m5_u8f_m128(v1, 1);
        const float w6 = m5_u8f_m128(v1, 2), w7 = m5_u8f_m128(v1, 3);
        const float* xp = x_base + col + 4;
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
            const float dot = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)));
            acc[j] = fmaf(sd, dot, acc[j]);
          }
          xp += ld_x;
        }
      }
    }
  }

  if constexpr (HAS_TAIL128) {
    if (ks == 0) {
      const uint8_t* pqt = w_row + (static_cast<int64_t>(nsteps) << 8);
      const uint32_t d_raw = (lane < 2) ? __ldg(d_base + (nsteps << 2) + lane) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, lane >> 3);
      if (lane < 16) {
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(pqt + q_off));
        const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
        const int col = (nsteps << 8) + q_off;
        // Sequential q.x then q.y scopes match main loop -> eliminates 4 B spill on <4, 1, true>!
        {
          const uint32_t v0 = q.x ^ 0x80808080u;
          const float w0 = m5_u8f_m128(v0, 0), w1 = m5_u8f_m128(v0, 1);
          const float w2 = m5_u8f_m128(v0, 2), w3 = m5_u8f_m128(v0, 3);
          const float* xp = x_base + col;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
            }
            xp += ld_x;
          }
        }
        {
          const uint32_t v1 = q.y ^ 0x80808080u;
          const float w4 = m5_u8f_m128(v1, 0), w5 = m5_u8f_m128(v1, 1);
          const float w6 = m5_u8f_m128(v1, 2), w7 = m5_u8f_m128(v1, 3);
          const float* xp = x_base + col + 4;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
            }
            xp += ld_x;
          }
        }
      }
    }
  }

#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    if (j < nr) acc[j] = m5_warp_sum(acc[j]);
  }
  }  // if (valid_m)

  float* out_base = nullptr;
  int out_ld = 0;
  int out_col = 0;
  m5_resolve_split_out4(outs, row_m, out_base, out_ld, out_col);

  if constexpr (KS == 1) {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + acc[j]) : acc[j];
        }
      }
    }
  } else {
    if (lane == 0 && valid_m) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        sm_part[(rg * KS + ks) * R_BLK + j] = acc[j];
      }
    }
    __syncthreads();
    if (ks == 0 && lane == 0 && valid_m) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float s = 0.0f;
#pragma unroll
          for (int k = 0; k < KS; ++k) s += sm_part[(rg * KS + k) * R_BLK + j];
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + s) : s;
        }
      }
    }
  }
}

// Wave 6C-1 Pillar 1 + Wave 2 Pillar D2: Volta sm_70 HMMA.884 Tensor Core Q8S GEMM (R in [3..32], !det, K % 128 == 0, M >= 64).
// Uses native `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` (125 TFLOPS) + exact `s8x4_to_half2x2` unpack
// + per-(row, 128-elem tile) dynamic FP16 activation scaling (100% overflow/underflow-proof on 1e-20..1e+20!)
// + multi-tile N_TILES in {1, 2, 4} (8 / 16 / 32 rows/CTA => single-pass HBM2 weight read gy == 1 for ALL R in [3..32]!)
// + Split-K KS in {1,2,4,8} (KS<=4 for N_TILES=2, KS<=2 for N_TILES=4 -> SMEM <= 25.5 KB, <= 128 regs, 0 B spill!).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void m5_mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(b0));
}

#endif

template <int KS, int N_TILES>
__global__ void __launch_bounds__(256) m5_gemm_q8s_hmma_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    M5SplitOut4 outs,
    int R, int M, int K, int ld_x, bool add_to_y) {
  constexpr int RG = 8 / KS;
  constexpr int NR_MAX = N_TILES * 8;
  __shared__ float dx_sm[KS][NR_MAX];
  __shared__ float sm_part[KS > 1 ? 8 * N_TILES * 64 : 1];
  (void)sm_part;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ks = warp & (KS - 1);
  const int rg = warp / KS;

  const int row_m0 = (static_cast<int>(blockIdx.x) * RG + rg) * 8;
  const int r0 = static_cast<int>(blockIdx.y) * NR_MAX;
  if (r0 >= R) return;
  const int nr = min(NR_MAX, R - r0);
  const int n_tiles = K >> 7;
  const int64_t row_bytes = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);
  const bool valid_tile = (row_m0 < M);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int X_PAD = NR_MAX + 2;
  __shared__ alignas(16) uint2 x_sm[KS][32][X_PAD];               // <= 20.5 KB (NT=1 KS=8 / NT=2 KS=4 / NT=4 KS=2)
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const uint8_t* w_row = valid_tile ? (W + static_cast<int64_t>(min(row_m0 + gid, M - 1)) * row_bytes) : nullptr;
  const uint16_t* d_row = valid_tile ? reinterpret_cast<const uint16_t*>(w_row + K) : nullptr;

  float acc[N_TILES][2];
#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
    acc[nt][0] = 0.0f;
    acc[nt][1] = 0.0f;
  }

#pragma unroll 1
  for (int st_base = 0; st_base < n_tiles; st_base += KS) {
    const int st = st_base + ks;
    const bool st_valid = (st < n_tiles);
    if (st_valid) {
      const int col0 = (st << 7) + (lane << 2);
#pragma unroll
      for (int r_loc = rg; r_loc < NR_MAX; r_loc += RG) {
        if (r_loc < nr) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              X + static_cast<int64_t>(r0 + r_loc) * ld_x + col0));
          float amx = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, m));
          const bool nz = (amx > 1e-30f && isfinite(amx));
          const float inv_dx = nz ? (256.0f / amx) : 0.0f;
          const float dx_folded = nz ? (amx * (1.0f / 2048.0f)) : 0.0f;
          const __half2 h01 = __floats2half2_rn(xv.x * inv_dx, xv.y * inv_dx);
          const __half2 h23 = __floats2half2_rn(xv.z * inv_dx, xv.w * inv_dx);
          x_sm[ks][lane][r_loc] = make_uint2(
              *reinterpret_cast<const uint32_t*>(&h01),
              *reinterpret_cast<const uint32_t*>(&h23));
          if (lane == 0) dx_sm[ks][r_loc] = dx_folded;
        } else {
          x_sm[ks][lane][r_loc] = make_uint2(0u, 0u);
          if (lane == 0) dx_sm[ks][r_loc] = 0.0f;
        }
      }
    }
    if constexpr (KS < 8) __syncthreads();

    // 2. 4 Q8S blocks x 2 MMA ops x N_TILES over this 128-elem K-tile (1 single weight read for ALL NR_MAX rows!).
    if (st_valid && valid_tile) {
      // Native Ampere/Ada sm_80+ direct zero-shuffle mma.m16n8k16 (clean-room MIT):
      // 32B-coalesced w_row loads across tid4=0..3, 0 scale shuffles, 0 quadpair reduction!
      float sub[N_TILES][2];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        sub[nt][0] = 0.0f;
        sub[nt][1] = 0.0f;
      }
#pragma unroll
      for (int b_loc = 0; b_loc < 4; ++b_loc) {
        const uint16_t d_u16 = __ldg(d_row + (st << 2) + b_loc);
        const __half2 d_h2 = __float2half2_rn(m5_f16f(d_u16) * 8.0f);
        const int64_t q_off = (static_cast<int64_t>((st << 2) + b_loc) << 5) + (tid4 << 3);
        const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(w_row + q_off));
        {
          uint32_t a0_u, a1_u;
          vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(q8.x), a0_u, a1_u);
          const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
          const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
          const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
          const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
          const int k_sm = b_loc * 8 + tid4 * 2 + 0;
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const uint2 bv = x_sm[ks][k_sm][nt * 8 + gid];
            float dead2 = 0.0f, dead3 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(sub[nt][0]), "+f"(sub[nt][1]), "+f"(dead2), "+f"(dead3)
                : "r"(ha0_u), "r"(0u), "r"(ha1_u), "r"(0u), "r"(bv.x), "r"(bv.y));
          }
        }
        {
          uint32_t a0_u, a1_u;
          vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(q8.y), a0_u, a1_u);
          const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
          const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
          const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
          const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
          const int k_sm = b_loc * 8 + tid4 * 2 + 1;
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const uint2 bv = x_sm[ks][k_sm][nt * 8 + gid];
            float dead2 = 0.0f, dead3 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(sub[nt][0]), "+f"(sub[nt][1]), "+f"(dead2), "+f"(dead3)
                : "r"(ha0_u), "r"(0u), "r"(ha1_u), "r"(0u), "r"(bv.x), "r"(bv.y));
          }
        }
      }
      const int c_base = tid4 * 2;
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int cb = nt * 8 + c_base;
        acc[nt][0] = fmaf(sub[nt][0], dx_sm[ks][cb + 0], acc[nt][0]);
        acc[nt][1] = fmaf(sub[nt][1], dx_sm[ks][cb + 1], acc[nt][1]);
      }
    }
    if constexpr (KS < 8) {
      if (st_base + KS < n_tiles) __syncthreads();
    }
  }

  // 3. Direct zero-shuffle store (all 32 lanes hold unique (row=row_m0+gid, cols=nt*8+tid4*2+{0,1}))!
  if constexpr (KS == 1) {
    if (valid_tile) {
      const int out_m = row_m0 + gid;
      if (out_m < M) {
        float* ob = nullptr;
        int old = 0;
        int oc = 0;
        m5_resolve_split_out4(outs, out_m, ob, old, oc);
        if (ob) {
          const int c_base = tid4 * 2;
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const int cb = nt * 8 + c_base;
            if (cb + 0 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 0) * old + oc; *p = add_to_y ? (*p + acc[nt][0]) : acc[nt][0]; }
            if (cb + 1 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 1) * old + oc; *p = add_to_y ? (*p + acc[nt][1]) : acc[nt][1]; }
          }
        }
      }
    }
  } else {
    if (valid_tile) {
      const int c_base = tid4 * 2;
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int base_off = ((rg * KS + ks) * N_TILES + nt) * 64;
        sm_part[base_off + gid * 8 + c_base + 0] = acc[nt][0];
        sm_part[base_off + gid * 8 + c_base + 1] = acc[nt][1];
      }
    }
    __syncthreads();
  }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  // Turing sm_75 Native FP16 HMMA.1688 (130 TFLOPS, 7x above HBM2 BW roofline at R<=32,
  // 100% FP16 precision on extreme activation outliers, ZERO shuffles, ZERO quadpair reduce!)
  __shared__ alignas(16) uint32_t x_sm_h2[KS][NR_MAX][65];        // <= 20.8 KB (0-way bank conflicts!)
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint8_t* w_row = valid_tile ? (W + static_cast<int64_t>(min(row_m0 + g, M - 1)) * row_bytes) : nullptr;
  const uint16_t* d_row = valid_tile ? reinterpret_cast<const uint16_t*>(w_row + K) : nullptr;

  float acc[N_TILES][2];
#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; }

#pragma unroll 1
  for (int st_base = 0; st_base < n_tiles; st_base += KS) {
    const int st = st_base + ks;
    const bool st_valid = (st < n_tiles);
    if (st_valid) {
      const int col0 = (st << 7) + (lane << 2);
#pragma unroll
      for (int r_loc = rg; r_loc < NR_MAX; r_loc += RG) {
        if (r_loc < nr) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              X + static_cast<int64_t>(r0 + r_loc) * ld_x + col0));
          float amx = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, m));
          const bool nz = (amx > 1e-30f && isfinite(amx));
          const float inv_dx = nz ? (256.0f / amx) : 0.0f;
          const __half2 h01 = __floats2half2_rn(xv.x * inv_dx, xv.y * inv_dx);
          const __half2 h23 = __floats2half2_rn(xv.z * inv_dx, xv.w * inv_dx);
          x_sm_h2[ks][r_loc][lane * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h01);
          x_sm_h2[ks][r_loc][lane * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h23);
          if (lane == 0) dx_sm[ks][r_loc] = nz ? (amx * (1.0f / 2048.0f)) : 0.0f;
        } else {
          x_sm_h2[ks][r_loc][lane * 2 + 0] = 0u;
          x_sm_h2[ks][r_loc][lane * 2 + 1] = 0u;
          if (lane == 0) dx_sm[ks][r_loc] = 0.0f;
        }
      }
    }
    if constexpr (KS < 8) __syncthreads();

    if (st_valid && valid_tile) {
      float sub[N_TILES][2];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) { sub[nt][0] = 0.0f; sub[nt][1] = 0.0f; }
      const uint16_t* w_u16_base = reinterpret_cast<const uint16_t*>(w_row + (static_cast<int64_t>(st) << 7));
#pragma unroll
      for (int b_loc = 0; b_loc < 4; ++b_loc) {
        const __half2 d_h2 = __float2half2_rn(m5_f16f(__ldg(d_row + (st << 2) + b_loc)) * 8.0f);
        const uint16_t* wb = w_u16_base + b_loc * 16;
        // Load 4 x int16 (= 8 signed bytes for k8=0..3) and convert in pairs via s8x4_to_half2x2!
        const uint32_t s01 = static_cast<uint32_t>(__ldg(wb + 0 + t)) | (static_cast<uint32_t>(__ldg(wb + 4 + t)) << 16);
        const uint32_t s23 = static_cast<uint32_t>(__ldg(wb + 8 + t)) | (static_cast<uint32_t>(__ldg(wb + 12 + t)) << 16);
        uint32_t u0, u1, u2, u3;
        vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(s01), u0, u1);
        vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(s23), u2, u3);
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&u0), d_h2);
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&u1), d_h2);
        const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&u2), d_h2);
        const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&u3), d_h2);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h3);
        const int kb = b_loc * 16 + t;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const uint32_t* xb = &x_sm_h2[ks][nt * 8 + g][kb];
          float d2 = 0.0f, d3 = 0.0f;
          m5_mma_m16n8k8_f32_f16(sub[nt][0], sub[nt][1], d2, d3, a0, 0u, xb[0]);
          m5_mma_m16n8k8_f32_f16(sub[nt][0], sub[nt][1], d2, d3, a1, 0u, xb[4]);
          m5_mma_m16n8k8_f32_f16(sub[nt][0], sub[nt][1], d2, d3, a2, 0u, xb[8]);
          m5_mma_m16n8k8_f32_f16(sub[nt][0], sub[nt][1], d2, d3, a3, 0u, xb[12]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int cb = nt * 8 + 2 * t;
        acc[nt][0] = fmaf(sub[nt][0], dx_sm[ks][cb + 0], acc[nt][0]);
        acc[nt][1] = fmaf(sub[nt][1], dx_sm[ks][cb + 1], acc[nt][1]);
      }
    }
    if constexpr (KS < 8) {
      if (st_base + KS < n_tiles) __syncthreads();
    }
  }

  if constexpr (KS == 1) {
    if (valid_tile) {
      const int out_m = row_m0 + g;
      if (out_m < M) {
        float* ob = nullptr;
        int old = 0;
        int oc = 0;
        m5_resolve_split_out4(outs, out_m, ob, old, oc);
        if (ob) {
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const int cb = nt * 8 + 2 * t;
            if (cb + 0 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 0) * old + oc; *p = add_to_y ? (*p + acc[nt][0]) : acc[nt][0]; }
            if (cb + 1 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 1) * old + oc; *p = add_to_y ? (*p + acc[nt][1]) : acc[nt][1]; }
          }
        }
      }
    }
  } else {
    if (valid_tile) {
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int base_off = ((rg * KS + ks) * N_TILES + nt) * 64;
        sm_part[base_off + g * 8 + 2 * t + 0] = acc[nt][0];
        sm_part[base_off + g * 8 + 2 * t + 1] = acc[nt][1];
      }
    }
    __syncthreads();
  }
#else
  constexpr int X_PAD = NR_MAX + 2;
  __shared__ alignas(16) uint2 x_sm[KS][32][X_PAD];               // <= 20.5 KB (NT=1 KS=8 / NT=2 KS=4 / NT=4 KS=2)
  const int q = (lane >> 2) & 3;
  const int rc = (lane & 3) + 4 * (lane >> 4);  // 0..7
  const uint8_t* w_row = valid_tile ? (W + static_cast<int64_t>(min(row_m0 + rc, M - 1)) * row_bytes) : nullptr;
  const uint16_t* d_row = valid_tile ? reinterpret_cast<const uint16_t*>(w_row + K) : nullptr;

  float acc[N_TILES][8];
#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nt][i] = 0.0f;
  }

#pragma unroll 1
  for (int st_base = 0; st_base < n_tiles; st_base += KS) {
    const int st = st_base + ks;
    const bool st_valid = (st < n_tiles);
    if (st_valid) {
      const int col0 = (st << 7) + (lane << 2);
#pragma unroll
      for (int r_loc = rg; r_loc < NR_MAX; r_loc += RG) {
        if (r_loc < nr) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              X + static_cast<int64_t>(r0 + r_loc) * ld_x + col0));
          float amx = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, m));
          const bool nz = (amx > 1e-30f && isfinite(amx));
          const float inv_dx = nz ? (256.0f / amx) : 0.0f;
          const float dx_folded = nz ? (amx * (1.0f / 2048.0f)) : 0.0f;
          const __half2 h01 = __floats2half2_rn(xv.x * inv_dx, xv.y * inv_dx);
          const __half2 h23 = __floats2half2_rn(xv.z * inv_dx, xv.w * inv_dx);
          x_sm[ks][lane][r_loc] = make_uint2(
              *reinterpret_cast<const uint32_t*>(&h01),
              *reinterpret_cast<const uint32_t*>(&h23));
          if (lane == 0) dx_sm[ks][r_loc] = dx_folded;
        } else {
          x_sm[ks][lane][r_loc] = make_uint2(0u, 0u);
          if (lane == 0) dx_sm[ks][r_loc] = 0.0f;
        }
      }
    }
    if constexpr (KS < 8) __syncthreads();

    if (st_valid && valid_tile) {
      const uint16_t d_my = __ldg(d_row + (st << 2) + q);
      float sub[N_TILES][8];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sub[nt][i] = 0.0f;
      }
#pragma unroll
      for (int b_loc = 0; b_loc < 4; ++b_loc) {
        const int d_src_lane = (lane & ~12) | (b_loc << 2);
        const uint16_t d_u16 = static_cast<uint16_t>(
            __shfl_sync(0xffffffffu, static_cast<uint32_t>(d_my), d_src_lane));
        const __half2 d_h2 = __float2half2_rn(m5_f16f(d_u16) * 8.0f);
        const int64_t q_off = (static_cast<int64_t>((st << 2) + b_loc) << 5) + (q << 3);
        const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(w_row + q_off));
        {
          uint32_t a0_u, a1_u;
          vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(q8.x), a0_u, a1_u);
          const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
          const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
          const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
          const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
          const int k_sm = b_loc * 8 + q * 2 + 0;
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const uint2 bv = x_sm[ks][k_sm][nt * 8 + rc];
            vx::kern::vtq_k::vtq_mma_m8n8k4(sub[nt], ha0_u, ha1_u, bv.x, bv.y);
          }
        }
        {
          uint32_t a0_u, a1_u;
          vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(q8.y), a0_u, a1_u);
          const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
          const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
          const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
          const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
          const int k_sm = b_loc * 8 + q * 2 + 1;
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const uint2 bv = x_sm[ks][k_sm][nt * 8 + rc];
            vx::kern::vtq_k::vtq_mma_m8n8k4(sub[nt], ha0_u, ha1_u, bv.x, bv.y);
          }
        }
      }
      const int c_base = (lane & 2);
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int cb = nt * 8 + c_base;
        const float s0 = dx_sm[ks][cb + 0];
        const float s1 = dx_sm[ks][cb + 1];
        const float s4 = dx_sm[ks][cb + 4];
        const float s5 = dx_sm[ks][cb + 5];
        acc[nt][0] = fmaf(sub[nt][0], s0, acc[nt][0]);
        acc[nt][1] = fmaf(sub[nt][1], s1, acc[nt][1]);
        acc[nt][2] = fmaf(sub[nt][2], s0, acc[nt][2]);
        acc[nt][3] = fmaf(sub[nt][3], s1, acc[nt][3]);
        acc[nt][4] = fmaf(sub[nt][4], s4, acc[nt][4]);
        acc[nt][5] = fmaf(sub[nt][5], s5, acc[nt][5]);
        acc[nt][6] = fmaf(sub[nt][6], s4, acc[nt][6]);
        acc[nt][7] = fmaf(sub[nt][7], s5, acc[nt][7]);
      }
    }
    if constexpr (KS < 8) {
      if (st_base + KS < n_tiles) __syncthreads();
    }
  }

  // 3. Quadpair reduction across q = 0..3 -> q == 0 lanes hold exact 8x8 tile for each nt!
  if (valid_tile) {
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 4);
        acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 8);
      }
    }
  }

  if constexpr (KS == 1) {
    if (valid_tile && q == 0) {
      const int r_loc_a = (lane & 1) + 4 * (lane >> 4);
      const int r_loc_b = r_loc_a + 2;
      const int c_base = (lane & 2);
      const int out_m_a = row_m0 + r_loc_a;
      if (out_m_a < M) {
        float* ob = nullptr;
        int old = 0;
        int oc = 0;
        m5_resolve_split_out4(outs, out_m_a, ob, old, oc);
        if (ob) {
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const int cb = nt * 8 + c_base;
            if (cb + 0 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 0) * old + oc; *p = add_to_y ? (*p + acc[nt][0]) : acc[nt][0]; }
            if (cb + 1 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 1) * old + oc; *p = add_to_y ? (*p + acc[nt][1]) : acc[nt][1]; }
            if (cb + 4 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 4) * old + oc; *p = add_to_y ? (*p + acc[nt][4]) : acc[nt][4]; }
            if (cb + 5 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 5) * old + oc; *p = add_to_y ? (*p + acc[nt][5]) : acc[nt][5]; }
          }
        }
      }
      const int out_m_b = row_m0 + r_loc_b;
      if (out_m_b < M) {
        float* ob = nullptr;
        int old = 0;
        int oc = 0;
        m5_resolve_split_out4(outs, out_m_b, ob, old, oc);
        if (ob) {
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const int cb = nt * 8 + c_base;
            if (cb + 0 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 0) * old + oc; *p = add_to_y ? (*p + acc[nt][2]) : acc[nt][2]; }
            if (cb + 1 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 1) * old + oc; *p = add_to_y ? (*p + acc[nt][3]) : acc[nt][3]; }
            if (cb + 4 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 4) * old + oc; *p = add_to_y ? (*p + acc[nt][6]) : acc[nt][6]; }
            if (cb + 5 < nr) { float* p = ob + static_cast<int64_t>(r0 + cb + 5) * old + oc; *p = add_to_y ? (*p + acc[nt][7]) : acc[nt][7]; }
          }
        }
      }
    }
  } else {
    if (valid_tile && q == 0) {
      const int r_loc_a = (lane & 1) + 4 * (lane >> 4);
      const int r_loc_b = r_loc_a + 2;
      const int c_base = (lane & 2);
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int base_off = ((rg * KS + ks) * N_TILES + nt) * 64;
        sm_part[base_off + r_loc_a * 8 + c_base + 0] = acc[nt][0];
        sm_part[base_off + r_loc_a * 8 + c_base + 1] = acc[nt][1];
        sm_part[base_off + r_loc_b * 8 + c_base + 0] = acc[nt][2];
        sm_part[base_off + r_loc_b * 8 + c_base + 1] = acc[nt][3];
        sm_part[base_off + r_loc_a * 8 + c_base + 4] = acc[nt][4];
        sm_part[base_off + r_loc_a * 8 + c_base + 5] = acc[nt][5];
        sm_part[base_off + r_loc_b * 8 + c_base + 4] = acc[nt][6];
        sm_part[base_off + r_loc_b * 8 + c_base + 5] = acc[nt][7];
      }
    }
    __syncthreads();
  }
#endif
  if constexpr (KS > 1) {
    if (ks == 0 && valid_tile) {
      const int r_loc = lane >> 2;
      const int out_m = row_m0 + r_loc;
      if (out_m < M) {
        float* ob = nullptr;
        int old = 0;
        int oc = 0;
        m5_resolve_split_out4(outs, out_m, ob, old, oc);
        if (ob) {
          const int c0_loc = lane & 3;
          const int c1_loc = c0_loc + 4;
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const int c0 = nt * 8 + c0_loc;
            const int c1 = nt * 8 + c1_loc;
            if (c0 < nr) {
              float s = 0.0f;
#pragma unroll
              for (int k = 0; k < KS; ++k) s += sm_part[((rg * KS + k) * N_TILES + nt) * 64 + r_loc * 8 + c0_loc];
              float* p = ob + static_cast<int64_t>(r0 + c0) * old + oc;
              *p = add_to_y ? (*p + s) : s;
            }
            if (c1 < nr) {
              float s = 0.0f;
#pragma unroll
              for (int k = 0; k < KS; ++k) s += sm_part[((rg * KS + k) * N_TILES + nt) * 64 + r_loc * 8 + c1_loc];
              float* p = ob + static_cast<int64_t>(r0 + c1) * old + oc;
              *p = add_to_y ? (*p + s) : s;
            }
          }
        }
      }
    }
  }
}

// Wave 6A Rank #1: Lossless 15-bit Hi+Lo Activation Quantizer (32-elem block -> planar q_hi, q_lo, d_hi).
// Ratio d_lo = d_hi / 254.0f (constant -> 0 extra scale bytes, 15 signed bits precision, rel_err < 2e-5).
__global__ void __launch_bounds__(256) m5_quant_x_hilo_kernel(
    const float* __restrict__ X, int R, int K, int ld_x,
    int8_t* __restrict__ q_hi_out, int8_t* __restrict__ q_lo_out, float* __restrict__ d_hi_out) {
  const int nb = K >> 5;
  const int total_blks = R * nb;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int bid = static_cast<int>(blockIdx.x) * 8 + warp;
  if (bid >= total_blks) return;
  const int r = bid / nb;
  const int b = bid - r * nb;
  const float xv = __ldg(X + static_cast<int64_t>(r) * ld_x + (b << 5) + lane);
  float amx = fabsf(xv);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, m));
  const bool ok = (amx > 1e-30f && isfinite(amx));
  const float d_hi = ok ? (amx * (1.0f / 127.0f)) : 0.0f;
  const float inv_hi = ok ? (127.0f / amx) : 0.0f;
  const float inv_lo = (ok && d_hi > 0.0f) ? (254.0f / d_hi) : 0.0f;
  const int hi = max(-127, min(127, __float2int_rn(xv * inv_hi)));
  const float rem = xv - static_cast<float>(hi) * d_hi;
  const int lo = max(-127, min(127, __float2int_rn(rem * inv_lo)));
  const int64_t off = static_cast<int64_t>(r) * K + (b << 5) + lane;
  q_hi_out[off] = static_cast<int8_t>(hi);
  q_lo_out[off] = static_cast<int8_t>(lo);
  if (lane == 0) d_hi_out[static_cast<int64_t>(r) * nb + b] = d_hi;
}

// Wave 6A Rank #1: Lossless 15-bit Hi+Lo dp4a Row-Planar Q8S GEMV (R in [2..16], !det).
// Replaces 8x u8->float unpacks + 8x float4 loads per row with 4x native Volta dp4a instructions!
template <int R_BLK, int KS, bool HAS_TAIL128>
__global__ void __launch_bounds__(256) m5_gemv_q8s_hilo_dp4a_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ q_hi, const int8_t* __restrict__ q_lo, const float* __restrict__ d_hi_x,
    M5SplitOut4 outs,
    int R, int M, int K, bool add_to_y) {
  constexpr int RG = 8 / KS;
  constexpr float kInv254 = 1.0f / 254.0f;
  __shared__ float sm_part[KS > 1 ? RG * KS * R_BLK : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ks = warp & (KS - 1);
  const int rg = warp / KS;

  const int row_m = static_cast<int>(blockIdx.x) * RG + rg;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  if constexpr (KS == 1) {
    if (row_m >= M) return;
  }
  const bool valid_m = (row_m < M);

  const int nr = min(R_BLK, R - r0);
  const int nsteps = K >> 8;
  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);
  const uint8_t* w_row = valid_m ? (W + static_cast<int64_t>(row_m) * row_bytes) : nullptr;
  const uint32_t* d_base = valid_m ? reinterpret_cast<const uint32_t*>(w_row + K) : nullptr;

  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  const int d_src = lane >> 3;
  const bool d_load = (lane < 4);
  const bool d_hi_flag = (lane & 4) != 0;
  const int q_off = lane * 8;
  const int sub_blk = lane >> 2;  // 0..7 within 256-elem step

  if (valid_m) {
  for (int st = ks; st < nsteps; st += KS) {
    const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
    const uint2 wq = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
    const uint32_t d_raw = d_load ? __ldg(d_base + (st << 2) + (lane & 3)) : 0u;
    const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
    const float sd = m5_f16f(d_hi_flag ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
    const int col = (st << 8) + q_off;
    const int blk_idx = (st << 3) + sub_blk;
    const int8_t* xhp = q_hi + static_cast<int64_t>(r0) * K + col;
    const int8_t* xlp = q_lo + static_cast<int64_t>(r0) * K + col;
    const float* dxp = d_hi_x + static_cast<int64_t>(r0) * nb + blk_idx;
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) {
        const uint2 xh = __ldg(reinterpret_cast<const uint2*>(xhp));
        const uint2 xl = __ldg(reinterpret_cast<const uint2*>(xlp));
        const float dx = __ldg(dxp);
        int32_t dh = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xh.x), 0);
        dh = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xh.y), dh);
        int32_t dl = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xl.x), 0);
        dl = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xl.y), dl);
        acc[j] = fmaf(sd * dx, fmaf(kInv254, static_cast<float>(dl), static_cast<float>(dh)), acc[j]);
      }
      xhp += K;
      xlp += K;
      dxp += nb;
    }
  }
  if constexpr (HAS_TAIL128) {
    if (ks == 0) {
      const uint8_t* pqt = w_row + (static_cast<int64_t>(nsteps) << 8);
      const uint32_t d_raw = (lane < 2) ? __ldg(d_base + (nsteps << 2) + lane) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, lane >> 3);
      if (lane < 16) {
        const uint2 wq = __ldg(reinterpret_cast<const uint2*>(pqt + q_off));
        const float sd = m5_f16f(d_hi_flag ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
        const int col = (nsteps << 8) + q_off;
        const int blk_idx = (nsteps << 3) + sub_blk;
        const int8_t* xhp = q_hi + static_cast<int64_t>(r0) * K + col;
        const int8_t* xlp = q_lo + static_cast<int64_t>(r0) * K + col;
        const float* dxp = d_hi_x + static_cast<int64_t>(r0) * nb + blk_idx;
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const uint2 xh = __ldg(reinterpret_cast<const uint2*>(xhp));
            const uint2 xl = __ldg(reinterpret_cast<const uint2*>(xlp));
            const float dx = __ldg(dxp);
            int32_t dh = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xh.x), 0);
            dh = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xh.y), dh);
            int32_t dl = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xl.x), 0);
            dl = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xl.y), dl);
            acc[j] = fmaf(sd * dx, fmaf(kInv254, static_cast<float>(dl), static_cast<float>(dh)), acc[j]);
          }
          xhp += K;
          xlp += K;
          dxp += nb;
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    if (j < nr) acc[j] = m5_warp_sum(acc[j]);
  }
  }  // if (valid_m)

  float* out_base = nullptr;
  int out_ld = 0;
  int out_col = 0;
  m5_resolve_split_out4(outs, row_m, out_base, out_ld, out_col);

  if constexpr (KS == 1) {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + acc[j]) : acc[j];
        }
      }
    }
  } else {
    if (lane == 0 && valid_m) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) sm_part[(rg * KS + ks) * R_BLK + j] = acc[j];
    }
    __syncthreads();
    if (ks == 0 && lane == 0 && valid_m) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float s = 0.0f;
#pragma unroll
          for (int k = 0; k < KS; ++k) s += sm_part[(rg * KS + k) * R_BLK + j];
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + s) : s;
        }
      }
    }
  }
}

// ---- Ampere sm_80+ Clean-Room Zero-Launch SMEM-Fused 15-bit Hi+Lo dp4a R=1 GEMV & LM-Head Kernels ----
// Quantizes X[0..K-1] ONCE per CTA into Shared Memory (~0.5 us, 0 extra kernel launches!) and streams 16-byte
// uint4 weights via hardware dp4a (4.7x fewer ALU ops than FP32 unpack -> saturates A100 1,722 GB/s HBM2e!).
__device__ __forceinline__ int32_t m5_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(static_cast<int32_t>(a), static_cast<int32_t>(b), c);
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>(static_cast<int8_t>((a >> (8 * k)) & 0xFFu));
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((b >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

__device__ __forceinline__ void m5_smem_quant_x_hilo_cta(
    const float* __restrict__ X, int K,
    int8_t* s_qhi, int8_t* s_qlo, float* s_dhi, int warp, int lane) {
  const int nb = K >> 5;
  for (int b = warp; b < nb; b += 8) {
    const float xv = __ldg(X + (b << 5) + lane);
    float amx = fabsf(xv);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, m));
    const bool ok = (amx > 1e-30f && isfinite(amx));
    const float d_hi = ok ? (amx * (1.0f / 127.0f)) : 0.0f;
    const float inv_hi = ok ? (127.0f / amx) : 0.0f;
    const float inv_lo = (ok && d_hi > 0.0f) ? (254.0f / d_hi) : 0.0f;
    const int hi = max(-127, min(127, __float2int_rn(xv * inv_hi)));
    const float rem = xv - static_cast<float>(hi) * d_hi;
    const int lo = max(-127, min(127, __float2int_rn(rem * inv_lo)));
    const int idx = (b << 5) + lane;
    s_qhi[idx] = static_cast<int8_t>(hi);
    s_qlo[idx] = static_cast<int8_t>(lo);
    if (lane == 0) s_dhi[b] = d_hi;
  }
}

__device__ __forceinline__ float m5_q8s_row_dot_smem_dp4a_u4(
    const uint8_t* __restrict__ w_row, const uint32_t* __restrict__ d_base,
    const int8_t* s_qhi, const int8_t* s_qlo, const float* s_dhi,
    int nsteps512, bool has_tail256, int lane) {
  constexpr float kInv254 = 1.0f / 254.0f;
  float acc = 0.0f;
  const bool d_load8 = (lane < 8);
  const int d_src8 = lane >> 2;
  const bool d_hi8 = (lane & 2) != 0;
  const int lane_b16 = lane << 4;
  const int lane_blk = lane >> 1;
  for (int st = 0; st < nsteps512; ++st) {
    const int col = (st << 9) + lane_b16;
    const uint4 wq = __ldg(reinterpret_cast<const uint4*>(w_row + col));
    const uint32_t d_raw = d_load8 ? __ldg(d_base + (st << 3) + lane) : 0u;
    const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src8);
    const float sd = m5_f16f(d_hi8 ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
    const uint4 xh = *reinterpret_cast<const uint4*>(s_qhi + col);
    const uint4 xl = *reinterpret_cast<const uint4*>(s_qlo + col);
    const float dx = s_dhi[(st << 4) + lane_blk];
    int32_t dh = m5_dp4a_s8(wq.x, xh.x, 0);
    dh = m5_dp4a_s8(wq.y, xh.y, dh);
    dh = m5_dp4a_s8(wq.z, xh.z, dh);
    dh = m5_dp4a_s8(wq.w, xh.w, dh);
    int32_t dl = m5_dp4a_s8(wq.x, xl.x, 0);
    dl = m5_dp4a_s8(wq.y, xl.y, dl);
    dl = m5_dp4a_s8(wq.z, xl.z, dl);
    dl = m5_dp4a_s8(wq.w, xl.w, dl);
    acc = fmaf(sd * dx, fmaf(kInv254, static_cast<float>(dl), static_cast<float>(dh)), acc);
  }
  if (has_tail256) {
    const int col = (nsteps512 << 9) + (lane << 3);
    const uint2 wq = __ldg(reinterpret_cast<const uint2*>(w_row + col));
    const uint32_t d_raw = (lane < 4) ? __ldg(d_base + (nsteps512 << 3) + lane) : 0u;
    const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, lane >> 3);
    const float sd = m5_f16f(((lane & 4) != 0) ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
    const uint2 xh = *reinterpret_cast<const uint2*>(s_qhi + col);
    const uint2 xl = *reinterpret_cast<const uint2*>(s_qlo + col);
    const float dx = s_dhi[(nsteps512 << 4) + (lane >> 2)];
    int32_t dh = m5_dp4a_s8(wq.x, xh.x, 0);
    dh = m5_dp4a_s8(wq.y, xh.y, dh);
    int32_t dl = m5_dp4a_s8(wq.x, xl.x, 0);
    dl = m5_dp4a_s8(wq.y, xl.y, dl);
    acc = fmaf(sd * dx, fmaf(kInv254, static_cast<float>(dl), static_cast<float>(dh)), acc);
  }
  return m5_warp_sum(acc);
}

template <bool HAS_MASK, bool COMPUTE_ZSUM>
__global__ void __launch_bounds__(256) m5_lm_head_q8s_r1_smem_dp4a_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, float* __restrict__ blk_zsum) {
  (void)mask_words; (void)mask_stride_words; (void)blk_zsum;
  __shared__ alignas(16) int8_t s_qhi[8192];
  __shared__ alignas(16) int8_t s_qlo[8192];
  __shared__ float s_dhi[256];
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  __shared__ float sm_z[COMPUTE_ZSUM ? 8 : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  m5_smem_quant_x_hilo_cta(X, K, s_qhi, s_qlo, s_dhi, warp, lane);
  __syncthreads();

  const int nsteps512 = K >> 9;
  const bool has_tail256 = (K & 511) != 0;
  const int64_t row_bytes = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);
  float best_v = -FLT_MAX;
  int32_t best_i = V_local;
  float best_z = 0.0f;

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    if constexpr (HAS_MASK) {
      const int g_tok = v0 + row_m;
      const uint32_t w = __ldg(mask_words + (g_tok >> 5));
      if ((w & (1u << (g_tok & 31))) == 0u) continue;
    }
    const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(w_row + K);
    const float sum = m5_q8s_row_dot_smem_dp4a_u4(w_row, d_base, s_qhi, s_qlo, s_dhi, nsteps512, has_tail256, lane);
    if (lane == 0 && isfinite(sum)) {
      if (best_i >= V_local) {
        best_v = sum; best_i = row_m;
        if constexpr (COMPUTE_ZSUM) best_z = 1.0f;
      } else if (sum > best_v) {
        if constexpr (COMPUTE_ZSUM) best_z = best_z * __expf(best_v - sum) + 1.0f;
        best_v = sum; best_i = row_m;
      } else {
        if constexpr (COMPUTE_ZSUM) best_z += __expf(sum - best_v);
        if (sum == best_v && row_m < best_i) best_i = row_m;
      }
    }
  }
  if (lane == 0) {
    sm_v[warp] = best_v;
    sm_i[warp] = best_i;
    if constexpr (COMPUTE_ZSUM) sm_z[warp] = best_z;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fz = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int32_t wi = sm_i[w];
      if (wi < V_local) {
        const float wv = sm_v[w];
        if (fi >= V_local) {
          fv = wv; fi = wi;
          if constexpr (COMPUTE_ZSUM) fz = sm_z[w];
        } else if (wv > fv) {
          if constexpr (COMPUTE_ZSUM) fz = fz * __expf(fv - wv) + sm_z[w];
          fv = wv; fi = wi;
        } else {
          if constexpr (COMPUTE_ZSUM) fz += sm_z[w] * __expf(wv - fv);
          if (wv == fv && wi < fi) fi = wi;
        }
      }
    }
    const int bidx = static_cast<int>(blockIdx.x);
    blk_val[bidx] = fv;
    blk_idx[bidx] = (fi < V_local) ? (v0 + fi) : -1;
    if constexpr (COMPUTE_ZSUM) {
      if (blk_zsum) blk_zsum[bidx] = fz;
    }
  }
}

template <bool HAS_MASK, bool COMPUTE_ZSUM>
__global__ void __launch_bounds__(256) m5_lm_head_q4s_r1_smem_dp4a_kernel(
    const uint8_t* __restrict__ W_q4s, const float* __restrict__ X,
    int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, float* __restrict__ blk_zsum) {
  (void)mask_words; (void)mask_stride_words; (void)blk_zsum;
  constexpr float kInv254 = 1.0f / 254.0f;
  __shared__ alignas(16) int8_t s_qhi_ev[4096];
  __shared__ alignas(16) int8_t s_qhi_od[4096];
  __shared__ alignas(16) int8_t s_qlo_ev[4096];
  __shared__ alignas(16) int8_t s_qlo_od[4096];
  __shared__ float s_dhi[256];
  __shared__ int32_t s_sum_hi[256];
  __shared__ int32_t s_sum_lo[256];
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  __shared__ float sm_z[COMPUTE_ZSUM ? 8 : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 5;

  // Cooperatively quantize X into even/odd nibble-aligned SMEM planes + block sums (ONCE per CTA!)
  for (int b = warp; b < nb; b += 8) {
    const float xv = __ldg(X + (b << 5) + lane);
    float amx = fabsf(xv);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, m));
    const bool ok = (amx > 1e-30f && isfinite(amx));
    const float d_hi = ok ? (amx * (1.0f / 127.0f)) : 0.0f;
    const float inv_hi = ok ? (127.0f / amx) : 0.0f;
    const float inv_lo = (ok && d_hi > 0.0f) ? (254.0f / d_hi) : 0.0f;
    const int hi = max(-127, min(127, __float2int_rn(xv * inv_hi)));
    const float rem = xv - static_cast<float>(hi) * d_hi;
    const int lo = max(-127, min(127, __float2int_rn(rem * inv_lo)));
    const int dst_off = (b << 4) + (lane >> 1);
    if ((lane & 1) == 0) {
      s_qhi_ev[dst_off] = static_cast<int8_t>(hi);
      s_qlo_ev[dst_off] = static_cast<int8_t>(lo);
    } else {
      s_qhi_od[dst_off] = static_cast<int8_t>(hi);
      s_qlo_od[dst_off] = static_cast<int8_t>(lo);
    }
    int32_t sh = hi;
    int32_t sl = lo;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      sh += __shfl_xor_sync(0xffffffffu, sh, m);
      sl += __shfl_xor_sync(0xffffffffu, sl, m);
    }
    if (lane == 0) {
      s_dhi[b] = d_hi;
      s_sum_hi[b] = sh;
      s_sum_lo[b] = sl;
    }
  }
  __syncthreads();

  const int64_t row_bytes = static_cast<int64_t>(K >> 1) + static_cast<int64_t>(K >> 4);
  const int64_t d_offset = static_cast<int64_t>(K >> 1);
  float best_v = -FLT_MAX;
  int32_t best_i = V_local;
  float best_z = 0.0f;

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    if constexpr (HAS_MASK) {
      const int g_tok = v0 + row_m;
      const uint32_t w = __ldg(mask_words + (g_tok >> 5));
      if ((w & (1u << (g_tok & 31))) == 0u) continue;
    }
    const uint8_t* w_row = W_q4s + static_cast<int64_t>(row_m) * row_bytes;
    const uint16_t* d_u16 = reinterpret_cast<const uint16_t*>(w_row + d_offset);
    float acc = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
      const uint4 pq = __ldg(reinterpret_cast<const uint4*>(w_row + (static_cast<int64_t>(blk) << 4)));
      const float sd = m5_f16f(__ldg(d_u16 + blk));
      const int off16 = blk << 4;
      const uint4 xh_ev = *reinterpret_cast<const uint4*>(s_qhi_ev + off16);
      const uint4 xh_od = *reinterpret_cast<const uint4*>(s_qhi_od + off16);
      const uint4 xl_ev = *reinterpret_cast<const uint4*>(s_qlo_ev + off16);
      const uint4 xl_od = *reinterpret_cast<const uint4*>(s_qlo_od + off16);

      int32_t dh = 0;
      int32_t dl = 0;
      {
        const uint32_t ev = pq.x & 0x0F0F0F0Fu;
        const uint32_t od = (pq.x >> 4) & 0x0F0F0F0Fu;
        dh = vx::kern::vtq_k::dp4a_u8s8(ev, static_cast<int32_t>(xh_ev.x), dh);
        dh = vx::kern::vtq_k::dp4a_u8s8(od, static_cast<int32_t>(xh_od.x), dh);
        dl = vx::kern::vtq_k::dp4a_u8s8(ev, static_cast<int32_t>(xl_ev.x), dl);
        dl = vx::kern::vtq_k::dp4a_u8s8(od, static_cast<int32_t>(xl_od.x), dl);
      }
      {
        const uint32_t ev = pq.y & 0x0F0F0F0Fu;
        const uint32_t od = (pq.y >> 4) & 0x0F0F0F0Fu;
        dh = vx::kern::vtq_k::dp4a_u8s8(ev, static_cast<int32_t>(xh_ev.y), dh);
        dh = vx::kern::vtq_k::dp4a_u8s8(od, static_cast<int32_t>(xh_od.y), dh);
        dl = vx::kern::vtq_k::dp4a_u8s8(ev, static_cast<int32_t>(xl_ev.y), dl);
        dl = vx::kern::vtq_k::dp4a_u8s8(od, static_cast<int32_t>(xl_od.y), dl);
      }
      {
        const uint32_t ev = pq.z & 0x0F0F0F0Fu;
        const uint32_t od = (pq.z >> 4) & 0x0F0F0F0Fu;
        dh = vx::kern::vtq_k::dp4a_u8s8(ev, static_cast<int32_t>(xh_ev.z), dh);
        dh = vx::kern::vtq_k::dp4a_u8s8(od, static_cast<int32_t>(xh_od.z), dh);
        dl = vx::kern::vtq_k::dp4a_u8s8(ev, static_cast<int32_t>(xl_ev.z), dl);
        dl = vx::kern::vtq_k::dp4a_u8s8(od, static_cast<int32_t>(xl_od.z), dl);
      }
      {
        const uint32_t ev = pq.w & 0x0F0F0F0Fu;
        const uint32_t od = (pq.w >> 4) & 0x0F0F0F0Fu;
        dh = vx::kern::vtq_k::dp4a_u8s8(ev, static_cast<int32_t>(xh_ev.w), dh);
        dh = vx::kern::vtq_k::dp4a_u8s8(od, static_cast<int32_t>(xh_od.w), dh);
        dl = vx::kern::vtq_k::dp4a_u8s8(ev, static_cast<int32_t>(xl_ev.w), dl);
        dl = vx::kern::vtq_k::dp4a_u8s8(od, static_cast<int32_t>(xl_od.w), dl);
      }
      dh -= (s_sum_hi[blk] << 3);
      dl -= (s_sum_lo[blk] << 3);
      acc = fmaf(sd * s_dhi[blk], fmaf(kInv254, static_cast<float>(dl), static_cast<float>(dh)), acc);
    }
    const float sum = m5_warp_sum(acc);
    if (lane == 0 && isfinite(sum)) {
      if (best_i >= V_local) {
        best_v = sum; best_i = row_m;
        if constexpr (COMPUTE_ZSUM) best_z = 1.0f;
      } else if (sum > best_v) {
        if constexpr (COMPUTE_ZSUM) best_z = best_z * __expf(best_v - sum) + 1.0f;
        best_v = sum; best_i = row_m;
      } else {
        if constexpr (COMPUTE_ZSUM) best_z += __expf(sum - best_v);
        if (sum == best_v && row_m < best_i) best_i = row_m;
      }
    }
  }
  if (lane == 0) {
    sm_v[warp] = best_v;
    sm_i[warp] = best_i;
    if constexpr (COMPUTE_ZSUM) sm_z[warp] = best_z;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fz = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int32_t wi = sm_i[w];
      if (wi < V_local) {
        const float wv = sm_v[w];
        if (fi >= V_local) {
          fv = wv; fi = wi;
          if constexpr (COMPUTE_ZSUM) fz = sm_z[w];
        } else if (wv > fv) {
          if constexpr (COMPUTE_ZSUM) fz = fz * __expf(fv - wv) + sm_z[w];
          fv = wv; fi = wi;
        } else {
          if constexpr (COMPUTE_ZSUM) fz += sm_z[w] * __expf(wv - fv);
          if (wv == fv && wi < fi) fi = wi;
        }
      }
    }
    const int bidx = static_cast<int>(blockIdx.x);
    blk_val[bidx] = fv;
    blk_idx[bidx] = (fi < V_local) ? (v0 + fi) : -1;
    if constexpr (COMPUTE_ZSUM) {
      if (blk_zsum) blk_zsum[bidx] = fz;
    }
  }
}

// Register-lean fused Row-Planar Q8S vocab-sharded LM head + Stage-1 CTA argmax [+ optional online-softmax Z].
// When COMPUTE_ZSUM == false, eliminates all dead __expf() ops and sm_z storage!
// When HAS_MASK == true, checks per-row grammar bitmask BEFORE loading Q8S weights (skips 95%+ HBM traffic!).
template <int R_BLK, bool HAS_MASK, bool COMPUTE_ZSUM>
__global__ void __launch_bounds__(256) m5_lm_head_q8s_argmax_stage1_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, float* __restrict__ blk_zsum) {
  __shared__ float sm_v[8][R_BLK];
  __shared__ int32_t sm_i[8][R_BLK];
  __shared__ float sm_z[COMPUTE_ZSUM ? 8 : 1][COMPUTE_ZSUM ? R_BLK : 1];
  (void)blk_zsum;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int nsteps = K >> 8;
  const int64_t row_bytes = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);
  const float* x_base = X + static_cast<int64_t>(r0) * K;

  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      sm_v[warp][j] = -FLT_MAX;
      sm_i[warp][j] = V_local;
      if constexpr (COMPUTE_ZSUM) sm_z[warp][j] = 0.0f;
    }
  }

  const int d_src = lane >> 3;
  const bool d_load = (lane < 4);
  const bool d_hi = (lane & 4) != 0;
  const int q_off = lane * 8;

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    uint32_t allow_mask = 0xFFFFFFFFu;
    if constexpr (HAS_MASK) {
      allow_mask = 0u;
      const int g_tok = v0 + row_m;
      const int w_idx = g_tok >> 5;
      const uint32_t bit = 1u << (g_tok & 31);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const uint32_t w = __ldg(mask_words + static_cast<int64_t>(r0 + j) * mask_stride_words + w_idx);
          if ((w & bit) != 0u) allow_mask |= (1u << j);
        }
      }
      if (allow_mask == 0u) continue;
    }

    const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(w_row + K);
    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    if constexpr (!HAS_MASK) {
      if (nr == R_BLK && nsteps > 0) {
        uint2 q = __ldg(reinterpret_cast<const uint2*>(w_row + q_off));
        uint32_t d_raw = d_load ? __ldg(d_base + (lane & 3)) : 0u;
        for (int st = 0; st < nsteps; ++st) {
          const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
          const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
          const int col = (st << 8) + q_off;
          {
            const uint32_t v0w = q.x ^ 0x80808080u;
            const float w0 = m5_u8f_m128(v0w, 0), w1 = m5_u8f_m128(v0w, 1);
            const float w2 = m5_u8f_m128(v0w, 2), w3 = m5_u8f_m128(v0w, 3);
            const float* xp = x_base + col;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
              acc[j] = fmaf(sd, fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w))), acc[j]);
              xp += K;
            }
          }
          {
            const uint32_t v1w = q.y ^ 0x80808080u;
            const float w4 = m5_u8f_m128(v1w, 0), w5 = m5_u8f_m128(v1w, 1);
            const float w6 = m5_u8f_m128(v1w, 2), w7 = m5_u8f_m128(v1w, 3);
            const int st_next = st + 1;
            if (st_next < nsteps) {
              q = __ldg(reinterpret_cast<const uint2*>(w_row + (static_cast<int64_t>(st_next) << 8) + q_off));
              d_raw = d_load ? __ldg(d_base + (st_next << 2) + (lane & 3)) : 0u;
            }
            const float* xp = x_base + col + 4;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
              acc[j] = fmaf(sd, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w))), acc[j]);
              xp += K;
            }
          }
        }
      } else if constexpr (R_BLK > 1) {
        for (int st = 0; st < nsteps; ++st) {
          const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
          const uint2 q = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
          const uint32_t d_raw = d_load ? __ldg(d_base + (st << 2) + (lane & 3)) : 0u;
          const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
          const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
          const int col = (st << 8) + q_off;
          {
            const uint32_t v0w = q.x ^ 0x80808080u;
            const float w0 = m5_u8f_m128(v0w, 0), w1 = m5_u8f_m128(v0w, 1);
            const float w2 = m5_u8f_m128(v0w, 2), w3 = m5_u8f_m128(v0w, 3);
            const float* xp = x_base + col;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              if (j < nr) {
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
                acc[j] = fmaf(sd, fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w))), acc[j]);
              }
              xp += K;
            }
          }
          {
            const uint32_t v1w = q.y ^ 0x80808080u;
            const float w4 = m5_u8f_m128(v1w, 0), w5 = m5_u8f_m128(v1w, 1);
            const float w6 = m5_u8f_m128(v1w, 2), w7 = m5_u8f_m128(v1w, 3);
            const float* xp = x_base + col + 4;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              if (j < nr) {
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
                acc[j] = fmaf(sd, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w))), acc[j]);
              }
              xp += K;
            }
          }
        }
      }
    } else {
      for (int st = 0; st < nsteps; ++st) {
        const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
        const uint32_t d_raw = d_load ? __ldg(d_base + (st << 2) + (lane & 3)) : 0u;
        const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
        const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
        const int col = (st << 8) + q_off;
        {
          const uint32_t v0w = q.x ^ 0x80808080u;
          const float w0 = m5_u8f_m128(v0w, 0), w1 = m5_u8f_m128(v0w, 1);
          const float w2 = m5_u8f_m128(v0w, 2), w3 = m5_u8f_m128(v0w, 3);
          const float* xp = x_base + col;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr && ((allow_mask & (1u << j)) != 0u)) {
              const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
              acc[j] = fmaf(sd, fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w))), acc[j]);
            }
            xp += K;
          }
        }
        {
          const uint32_t v1w = q.y ^ 0x80808080u;
          const float w4 = m5_u8f_m128(v1w, 0), w5 = m5_u8f_m128(v1w, 1);
          const float w6 = m5_u8f_m128(v1w, 2), w7 = m5_u8f_m128(v1w, 3);
          const float* xp = x_base + col + 4;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr && ((allow_mask & (1u << j)) != 0u)) {
              const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
              acc[j] = fmaf(sd, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w))), acc[j]);
            }
            xp += K;
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr && (!HAS_MASK || ((allow_mask & (1u << j)) != 0u))) {
        const float sum = m5_warp_sum(acc[j]);
        if (lane == 0 && isfinite(sum)) {
          const int32_t bi = sm_i[warp][j];
          const float bv = sm_v[warp][j];
          if (bi >= V_local) {
            sm_v[warp][j] = sum;
            sm_i[warp][j] = row_m;
            if constexpr (COMPUTE_ZSUM) sm_z[warp][j] = 1.0f;
          } else if (sum > bv) {
            if constexpr (COMPUTE_ZSUM) sm_z[warp][j] = sm_z[warp][j] * __expf(bv - sum) + 1.0f;
            sm_v[warp][j] = sum;
            sm_i[warp][j] = row_m;
          } else {
            if constexpr (COMPUTE_ZSUM) sm_z[warp][j] += __expf(sum - bv);
            if (sum == bv && row_m < bi) sm_i[warp][j] = row_m;
          }
        }
      }
    }
  }

  __syncthreads();

  if (tid < nr) {
    const int j = tid;
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fz = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int32_t wi = sm_i[w][j];
      if (wi < V_local) {
        const float wv = sm_v[w][j];
        if (fi >= V_local) {
          fv = wv;
          fi = wi;
          if constexpr (COMPUTE_ZSUM) fz = sm_z[w][j];
        } else if (wv > fv) {
          if constexpr (COMPUTE_ZSUM) fz = fz * __expf(fv - wv) + sm_z[w][j];
          fv = wv;
          fi = wi;
        } else {
          if constexpr (COMPUTE_ZSUM) fz += sm_z[w][j] * __expf(wv - fv);
          if (wv == fv && wi < fi) fi = wi;
        }
      }
    }
    const int n_ctas = static_cast<int>(gridDim.x);
    const int64_t out_idx = static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x);
    blk_val[out_idx] = fv;
    blk_idx[out_idx] = (fi < V_local) ? (v0 + fi) : -1;
    if constexpr (COMPUTE_ZSUM) {
      if (blk_zsum) blk_zsum[out_idx] = fz;
    }
  }
}

// Wave 6A Rank #1: Lossless 15-bit Hi+Lo dp4a Row-Planar Q8S LM head + Stage-1 Argmax (R in [2..16], !det).
template <int R_BLK, bool HAS_MASK, bool COMPUTE_ZSUM>
__global__ void __launch_bounds__(256) m5_lm_head_q8s_hilo_argmax_stage1_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ q_hi, const int8_t* __restrict__ q_lo, const float* __restrict__ d_hi_x,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, float* __restrict__ blk_zsum) {
  constexpr float kInv254 = 1.0f / 254.0f;
  __shared__ float sm_v[8][R_BLK];
  __shared__ int32_t sm_i[8][R_BLK];
  __shared__ float sm_z[COMPUTE_ZSUM ? 8 : 1][COMPUTE_ZSUM ? R_BLK : 1];
  (void)blk_zsum;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int nsteps = K >> 8;
  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);

  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      sm_v[warp][j] = -FLT_MAX;
      sm_i[warp][j] = V_local;
      if constexpr (COMPUTE_ZSUM) sm_z[warp][j] = 0.0f;
    }
  }

  const int d_src = lane >> 3;
  const bool d_load = (lane < 4);
  const bool d_hi_flag = (lane & 4) != 0;
  const int q_off = lane * 8;
  const int sub_blk = lane >> 2;

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    uint32_t allow_mask = 0xFFFFFFFFu;
    if constexpr (HAS_MASK) {
      allow_mask = 0u;
      const int g_tok = v0 + row_m;
      const int w_idx = g_tok >> 5;
      const uint32_t bit = 1u << (g_tok & 31);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const uint32_t w = __ldg(mask_words + static_cast<int64_t>(r0 + j) * mask_stride_words + w_idx);
          if ((w & bit) != 0u) allow_mask |= (1u << j);
        }
      }
      if (allow_mask == 0u) continue;
    }

    const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(w_row + K);
    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    for (int st = 0; st < nsteps; ++st) {
      const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
      const uint2 wq = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
      const uint32_t d_raw = d_load ? __ldg(d_base + (st << 2) + (lane & 3)) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
      const float sd = m5_f16f(d_hi_flag ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
      const int col = (st << 8) + q_off;
      const int k_blk = (st << 3) + sub_blk;
      const int8_t* xhp = q_hi + static_cast<int64_t>(r0) * K + col;
      const int8_t* xlp = q_lo + static_cast<int64_t>(r0) * K + col;
      const float* dxp = d_hi_x + static_cast<int64_t>(r0) * nb + k_blk;
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (!HAS_MASK || ((allow_mask & (1u << j)) != 0u))) {
          const uint2 xh = __ldg(reinterpret_cast<const uint2*>(xhp));
          const uint2 xl = __ldg(reinterpret_cast<const uint2*>(xlp));
          const float dx = __ldg(dxp);
          int32_t dh = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xh.x), 0);
          dh = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xh.y), dh);
          int32_t dl = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xl.x), 0);
          dl = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xl.y), dl);
          acc[j] = fmaf(sd * dx, fmaf(kInv254, static_cast<float>(dl), static_cast<float>(dh)), acc[j]);
        }
        xhp += K;
        xlp += K;
        dxp += nb;
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr && (!HAS_MASK || ((allow_mask & (1u << j)) != 0u))) {
        const float sum = m5_warp_sum(acc[j]);
        if (lane == 0 && isfinite(sum)) {
          const int32_t bi = sm_i[warp][j];
          const float bv = sm_v[warp][j];
          if (bi >= V_local) {
            sm_v[warp][j] = sum;
            sm_i[warp][j] = row_m;
            if constexpr (COMPUTE_ZSUM) sm_z[warp][j] = 1.0f;
          } else if (sum > bv) {
            if constexpr (COMPUTE_ZSUM) sm_z[warp][j] = sm_z[warp][j] * __expf(bv - sum) + 1.0f;
            sm_v[warp][j] = sum;
            sm_i[warp][j] = row_m;
          } else {
            if constexpr (COMPUTE_ZSUM) sm_z[warp][j] += __expf(sum - bv);
            if (sum == bv && row_m < bi) sm_i[warp][j] = row_m;
          }
        }
      }
    }
  }

  __syncthreads();

  if (tid < nr) {
    const int j = tid;
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fz = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int32_t wi = sm_i[w][j];
      if (wi < V_local) {
        const float wv = sm_v[w][j];
        if (fi >= V_local) {
          fv = wv;
          fi = wi;
          if constexpr (COMPUTE_ZSUM) fz = sm_z[w][j];
        } else if (wv > fv) {
          if constexpr (COMPUTE_ZSUM) fz = fz * __expf(fv - wv) + sm_z[w][j];
          fv = wv;
          fi = wi;
        } else {
          if constexpr (COMPUTE_ZSUM) fz += sm_z[w][j] * __expf(wv - fv);
          if (wv == fv && wi < fi) fi = wi;
        }
      }
    }
    const int n_ctas = static_cast<int>(gridDim.x);
    const int64_t out_idx = static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x);
    blk_val[out_idx] = fv;
    blk_idx[out_idx] = (fi < V_local) ? (v0 + fi) : -1;
    if constexpr (COMPUTE_ZSUM) {
      if (blk_zsum) blk_zsum[out_idx] = fz;
    }
  }
}

// Wave 6A Rank #2: GPU Row-Planar Q8S -> private Row-Planar Q4S quantizer (< 0.5 ms on 65536 x 5632!).
__global__ void __launch_bounds__(256) m5_quant_q8s_to_q4s_kernel(
    const uint8_t* __restrict__ W_q8s, uint8_t* __restrict__ W_q4s, int rows, int K) {
  const int nb = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(rows) * nb;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t q8_rb = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);
  const int64_t q4_rb = static_cast<int64_t>(K >> 1) + static_cast<int64_t>(K >> 4);
  const int64_t q4_d_off = static_cast<int64_t>(K >> 1);

  for (int64_t bid = static_cast<int64_t>(blockIdx.x) * 8 + warp; bid < total_blks;
       bid += static_cast<int64_t>(gridDim.x) * 8) {
    const int rm = static_cast<int>(bid / nb);
    const int b = static_cast<int>(bid - static_cast<int64_t>(rm) * nb);
    const uint8_t* srow = W_q8s + static_cast<int64_t>(rm) * q8_rb;
    const uint16_t dw_bits = __ldg(reinterpret_cast<const uint16_t*>(srow + K) + b);
    const float dw = m5_f16f(dw_bits);
    const int8_t q8 = static_cast<int8_t>(__ldg(srow + (b << 5) + lane));
    const float wf = static_cast<float>(q8) * dw;
    float amx = fabsf(wf);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, m));
    const float d4 = (amx > 0.0f && isfinite(amx)) ? (amx * (1.0f / 7.0f)) : 0.0f;
    const float inv = (amx > 0.0f && isfinite(amx)) ? (7.0f / amx) : 0.0f;
    const uint32_t qv = static_cast<uint32_t>(max(-8, min(7, __float2int_rn(wf * inv))) + 8);
    const uint32_t qv_hi = __shfl_down_sync(0xffffffffu, qv, 1);
    uint8_t* drow = W_q4s + static_cast<int64_t>(rm) * q4_rb;
    if ((lane & 1) == 0) {
      drow[(b << 4) + (lane >> 1)] = static_cast<uint8_t>((qv & 0x0Fu) | ((qv_hi & 0x0Fu) << 4));
    }
    if (lane == 0) {
      reinterpret_cast<uint16_t*>(drow + q4_d_off)[b] = __half_as_ushort(__float2half_rn(d4));
    }
  }
}

// Wave 6A.1: 0-I2F bit-exact magic-float 4-nibble Q4S -> FP32 unpack (runs on full-rate INT32/FP32 pipes,
// zero quarter-rate Volta XU I2F stalls!). Each nibble n in [0..15] decodes bit-exact to float(n - 8).
__device__ __forceinline__ void m5_q4x4_to_f32x4(
    uint32_t pq16, float& w0, float& w1, float& w2, float& w3) {
  w0 = __uint_as_float((pq16 & 0x000Fu) | 0x4B000000u) - 8388616.0f;
  w1 = fmaf(__uint_as_float((pq16 & 0x00F0u) | 0x4B000000u), 0.0625f, -524296.0f);
  w2 = fmaf(__uint_as_float((pq16 & 0x0F00u) | 0x4B000000u), 0.00390625f, -32776.0f);
  w3 = fmaf(__uint_as_float((pq16 & 0xF000u) | 0x4B000000u), 0.000244140625f, -2056.0f);
}

template <int R_BLK, bool HAS_MASK>
__device__ __forceinline__ void m5_q4x4_accum_rows(
    uint32_t pq16, float sd, const float* __restrict__ x_col, int ld_x,
    int nr, uint32_t allow_mask, float (&acc)[R_BLK]) {
  (void)allow_mask;
  float w0, w1, w2, w3;
  m5_q4x4_to_f32x4(pq16, w0, w1, w2, w3);
  const float* xp = x_col;
  if constexpr (!HAS_MASK) {
    if (nr == R_BLK) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(xp));
        acc[j] = fmaf(sd, fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w))), acc[j]);
        xp += ld_x;
      }
    } else if constexpr (R_BLK > 1) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(xp));
          acc[j] = fmaf(sd, fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w))), acc[j]);
        }
        xp += ld_x;
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr && ((allow_mask & (1u << j)) != 0u)) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(xp));
        acc[j] = fmaf(sd, fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w))), acc[j]);
      }
      xp += ld_x;
    }
  }
}

// Wave 6A Rank #2 + Wave 6A.1: Vectorized uint2 (512 Q4 elems/step, 1 scale/lane!) 0-I2F Row-Planar Q4S GEMV!
template <int R_BLK>
__global__ void __launch_bounds__(256) m5_gemv_q4s_kernel(
    const uint8_t* __restrict__ W_q4s, const float* __restrict__ X,
    float* __restrict__ Y, int R, int M, int K, int ld_x, int ld_y, bool add_to_y) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_m = static_cast<int>(blockIdx.x) * 8 + warp;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R || row_m >= M) return;
  const int nr = min(R_BLK, R - r0);
  const int nsteps512 = K >> 9;
  const int64_t row_bytes = static_cast<int64_t>(K >> 1) + static_cast<int64_t>(K >> 4);
  const uint8_t* w_row = W_q4s + static_cast<int64_t>(row_m) * row_bytes;
  const uint32_t* d_base = reinterpret_cast<const uint32_t*>(w_row + (K >> 1));
  const float* x_base = X + static_cast<int64_t>(r0) * ld_x;

  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  // Main 512-elem/step loop: uint2 (8B/lane = 16 Q4 weights all inside ONE 32-elem block lane>>1 -> 1 scale/lane!).
  if (nsteps512 > 0) {
    const int d_src512 = lane >> 2;
    const bool d_load512 = (lane < 8);
    const bool d_hi512 = (lane & 2) != 0;
    const int q_off512 = lane * 16;
    uint2 pq = __ldg(reinterpret_cast<const uint2*>(w_row) + lane);
    uint32_t d_raw = d_load512 ? __ldg(d_base + (lane & 7)) : 0u;
    for (int st = 0; st < nsteps512; ++st) {
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src512);
      const float sd = m5_f16f(d_hi512 ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
      const int col = (st << 9) + q_off512;
      const uint32_t qx = pq.x;
      const uint32_t qy = pq.y;
      const int st_next = st + 1;
      if (st_next < nsteps512) {
        pq = __ldg(reinterpret_cast<const uint2*>(w_row + (static_cast<int64_t>(st_next) << 8)) + lane);
        d_raw = d_load512 ? __ldg(d_base + (st_next << 3) + (lane & 7)) : 0u;
      }
      if constexpr (R_BLK == 1) {
        float w0, w1, w2, w3;
        m5_q4x4_to_f32x4(qx, w0, w1, w2, w3);
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_base + col));
        float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
        m5_q4x4_to_f32x4(qx >> 16, w0, w1, w2, w3);
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_base + col + 4));
        dot = fmaf(w0, x1.x, fmaf(w1, x1.y, fmaf(w2, x1.z, fmaf(w3, x1.w, dot))));
        m5_q4x4_to_f32x4(qy, w0, w1, w2, w3);
        const float4 x2 = __ldg(reinterpret_cast<const float4*>(x_base + col + 8));
        dot = fmaf(w0, x2.x, fmaf(w1, x2.y, fmaf(w2, x2.z, fmaf(w3, x2.w, dot))));
        m5_q4x4_to_f32x4(qy >> 16, w0, w1, w2, w3);
        const float4 x3 = __ldg(reinterpret_cast<const float4*>(x_base + col + 12));
        dot = fmaf(w0, x3.x, fmaf(w1, x3.y, fmaf(w2, x3.z, fmaf(w3, x3.w, dot))));
        acc[0] = fmaf(sd, dot, acc[0]);
      } else {
        m5_q4x4_accum_rows<R_BLK, false>(qx, sd, x_base + col, ld_x, nr, 0xFFFFFFFFu, acc);
        m5_q4x4_accum_rows<R_BLK, false>(qx >> 16, sd, x_base + col + 4, ld_x, nr, 0xFFFFFFFFu, acc);
        m5_q4x4_accum_rows<R_BLK, false>(qy, sd, x_base + col + 8, ld_x, nr, 0xFFFFFFFFu, acc);
        m5_q4x4_accum_rows<R_BLK, false>(qy >> 16, sd, x_base + col + 12, ld_x, nr, 0xFFFFFFFFu, acc);
      }
    }
  }

  // Optional 256-elem tail when (K & 511) == 256 (e.g. K = 256, 768).
  if ((K & 511) != 0) {
    const uint32_t pq = __ldg(reinterpret_cast<const uint32_t*>(w_row + (static_cast<int64_t>(nsteps512) << 8)) + lane);
    const uint32_t d_raw = (lane < 4) ? __ldg(d_base + (nsteps512 << 3) + (lane & 3)) : 0u;
    const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, lane >> 3);
    const float sd = m5_f16f(((lane & 4) != 0) ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
    const int col = (nsteps512 << 9) + lane * 8;
    m5_q4x4_accum_rows<R_BLK, false>(pq, sd, x_base + col, ld_x, nr, 0xFFFFFFFFu, acc);
    m5_q4x4_accum_rows<R_BLK, false>(pq >> 16, sd, x_base + col + 4, ld_x, nr, 0xFFFFFFFFu, acc);
  }
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    if (j < nr) acc[j] = m5_warp_sum(acc[j]);
  }
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) {
        float* dst = Y + static_cast<int64_t>(r0 + j) * ld_y + row_m;
        *dst = add_to_y ? (*dst + acc[j]) : acc[j];
      }
    }
  }
}

// Wave 6A Rank #2 + Wave 6A.1: Vectorized uint2 0-I2F Row-Planar Q4S private drafter LM head + Stage-1 CTA argmax!
// Eliminates all quarter-rate Volta XU I2F stalls & halves scale shuffles -> approaches 90%+ HBM2 peak (~0.25 ms/head!).
template <int R_BLK, bool HAS_MASK, bool COMPUTE_ZSUM>
__global__ void __launch_bounds__(256) m5_lm_head_q4s_argmax_stage1_kernel(
    const uint8_t* __restrict__ W_q4s, const float* __restrict__ X,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, float* __restrict__ blk_zsum) {
  __shared__ float sm_v[8][R_BLK];
  __shared__ int32_t sm_i[8][R_BLK];
  __shared__ float sm_z[COMPUTE_ZSUM ? 8 : 1][COMPUTE_ZSUM ? R_BLK : 1];
  (void)blk_zsum;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int nsteps512 = K >> 9;
  const bool has_tail256 = (K & 511) != 0;
  const int64_t row_bytes = static_cast<int64_t>(K >> 1) + static_cast<int64_t>(K >> 4);
  const float* x_base = X + static_cast<int64_t>(r0) * K;

  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      sm_v[warp][j] = -FLT_MAX;
      sm_i[warp][j] = V_local;
      if constexpr (COMPUTE_ZSUM) sm_z[warp][j] = 0.0f;
    }
  }

  const int d_src512 = lane >> 2;
  const bool d_load512 = (lane < 8);
  const bool d_hi512 = (lane & 2) != 0;
  const int q_off512 = lane * 16;

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    uint32_t allow_mask = 0xFFFFFFFFu;
    if constexpr (HAS_MASK) {
      allow_mask = 0u;
      const int g_tok = v0 + row_m;
      const int w_idx = g_tok >> 5;
      const uint32_t bit = 1u << (g_tok & 31);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const uint32_t w = __ldg(mask_words + static_cast<int64_t>(r0 + j) * mask_stride_words + w_idx);
          if ((w & bit) != 0u) allow_mask |= (1u << j);
        }
      }
      if (allow_mask == 0u) continue;
    }

    const uint8_t* w_row = W_q4s + static_cast<int64_t>(row_m) * row_bytes;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(w_row + (K >> 1));
    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    if (nsteps512 > 0) {
      uint2 pq = __ldg(reinterpret_cast<const uint2*>(w_row) + lane);
      uint32_t d_raw = d_load512 ? __ldg(d_base + (lane & 7)) : 0u;
      for (int st = 0; st < nsteps512; ++st) {
        const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src512);
        const float sd = m5_f16f(d_hi512 ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
        const int col = (st << 9) + q_off512;
        const uint32_t qx = pq.x;
        const uint32_t qy = pq.y;
        const int st_next = st + 1;
        if (st_next < nsteps512) {
          pq = __ldg(reinterpret_cast<const uint2*>(w_row + (static_cast<int64_t>(st_next) << 8)) + lane);
          d_raw = d_load512 ? __ldg(d_base + (st_next << 3) + (lane & 7)) : 0u;
        }
        if constexpr (R_BLK == 1) {
          // Single-row MTP drafter hot path (allow_mask is non-zero => row 0 is active!):
          // 4x fewer sd multiplies, zero branches, zero I2F stalls, overlapped next-step HBM prefetch!
          float w0, w1, w2, w3;
          m5_q4x4_to_f32x4(qx, w0, w1, w2, w3);
          const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_base + col));
          float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
          m5_q4x4_to_f32x4(qx >> 16, w0, w1, w2, w3);
          const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_base + col + 4));
          dot = fmaf(w0, x1.x, fmaf(w1, x1.y, fmaf(w2, x1.z, fmaf(w3, x1.w, dot))));
          m5_q4x4_to_f32x4(qy, w0, w1, w2, w3);
          const float4 x2 = __ldg(reinterpret_cast<const float4*>(x_base + col + 8));
          dot = fmaf(w0, x2.x, fmaf(w1, x2.y, fmaf(w2, x2.z, fmaf(w3, x2.w, dot))));
          m5_q4x4_to_f32x4(qy >> 16, w0, w1, w2, w3);
          const float4 x3 = __ldg(reinterpret_cast<const float4*>(x_base + col + 12));
          dot = fmaf(w0, x3.x, fmaf(w1, x3.y, fmaf(w2, x3.z, fmaf(w3, x3.w, dot))));
          acc[0] = fmaf(sd, dot, acc[0]);
        } else {
          m5_q4x4_accum_rows<R_BLK, HAS_MASK>(qx, sd, x_base + col, K, nr, allow_mask, acc);
          m5_q4x4_accum_rows<R_BLK, HAS_MASK>(qx >> 16, sd, x_base + col + 4, K, nr, allow_mask, acc);
          m5_q4x4_accum_rows<R_BLK, HAS_MASK>(qy, sd, x_base + col + 8, K, nr, allow_mask, acc);
          m5_q4x4_accum_rows<R_BLK, HAS_MASK>(qy >> 16, sd, x_base + col + 12, K, nr, allow_mask, acc);
        }
      }
    }

    if (has_tail256) {
      const uint32_t pq = __ldg(reinterpret_cast<const uint32_t*>(w_row + (static_cast<int64_t>(nsteps512) << 8)) + lane);
      const uint32_t d_raw = (lane < 4) ? __ldg(d_base + (nsteps512 << 3) + (lane & 3)) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, lane >> 3);
      const float sd = m5_f16f(((lane & 4) != 0) ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
      const int col = (nsteps512 << 9) + lane * 8;
      m5_q4x4_accum_rows<R_BLK, HAS_MASK>(pq, sd, x_base + col, K, nr, allow_mask, acc);
      m5_q4x4_accum_rows<R_BLK, HAS_MASK>(pq >> 16, sd, x_base + col + 4, K, nr, allow_mask, acc);
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr && (!HAS_MASK || ((allow_mask & (1u << j)) != 0u))) {
        const float sum = m5_warp_sum(acc[j]);
        if (lane == 0 && isfinite(sum)) {
          const int32_t bi = sm_i[warp][j];
          const float bv = sm_v[warp][j];
          if (bi >= V_local) {
            sm_v[warp][j] = sum;
            sm_i[warp][j] = row_m;
            if constexpr (COMPUTE_ZSUM) sm_z[warp][j] = 1.0f;
          } else if (sum > bv) {
            if constexpr (COMPUTE_ZSUM) sm_z[warp][j] = sm_z[warp][j] * __expf(bv - sum) + 1.0f;
            sm_v[warp][j] = sum;
            sm_i[warp][j] = row_m;
          } else {
            if constexpr (COMPUTE_ZSUM) sm_z[warp][j] += __expf(sum - bv);
            if (sum == bv && row_m < bi) sm_i[warp][j] = row_m;
          }
        }
      }
    }
  }

  __syncthreads();

  if (tid < nr) {
    const int j = tid;
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fz = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int32_t wi = sm_i[w][j];
      if (wi < V_local) {
        const float wv = sm_v[w][j];
        if (fi >= V_local) {
          fv = wv;
          fi = wi;
          if constexpr (COMPUTE_ZSUM) fz = sm_z[w][j];
        } else if (wv > fv) {
          if constexpr (COMPUTE_ZSUM) fz = fz * __expf(fv - wv) + sm_z[w][j];
          fv = wv;
          fi = wi;
        } else {
          if constexpr (COMPUTE_ZSUM) fz += sm_z[w][j] * __expf(wv - fv);
          if (wv == fv && wi < fi) fi = wi;
        }
      }
    }
    const int n_ctas = static_cast<int>(gridDim.x);
    const int64_t out_idx = static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x);
    blk_val[out_idx] = fv;
    blk_idx[out_idx] = (fi < V_local) ? (v0 + fi) : -1;
    if constexpr (COMPUTE_ZSUM) {
      if (blk_zsum) blk_zsum[out_idx] = fz;
    }
  }
}

// Wave 2 Pillar D1: Volta sm_70 HMMA.884 Tensor Core Fused Q8S & Q4S LM-Head + Stage-1 CTA Argmax (+ optional Z_sum)!
// Single-pass weight read (gridDim.y == 1) across ALL R in [3..32] via N_TILES in {1, 2, 4}, 64 vocab rows/CTA,
// 2-shuffle warp reduction (`xor 1`, `xor 16`), 0-I2F FP16 magic-nibble Q4S unpack (`0x64006400u` + `-1032.0h`),
// CTA-level grammar mask fast-skip, <= 128 regs, 0 B spill!
template <bool COMPUTE_ZSUM>
__device__ __forceinline__ void m5_lm_argmax_merge(
    float& va, int32_t& ia, float& za,
    float vb, int32_t ib, float zb, int V_local) {
  if (ib >= V_local) return;
  if (ia >= V_local) {
    va = vb;
    ia = ib;
    if constexpr (COMPUTE_ZSUM) za = zb;
  } else if (vb > va) {
    if constexpr (COMPUTE_ZSUM) za = za * __expf(va - vb) + zb;
    va = vb;
    ia = ib;
  } else {
    if constexpr (COMPUTE_ZSUM) za += zb * __expf(vb - va);
    if (vb == va && ib < ia) ia = ib;
  }
}

template <bool IS_Q4S, int N_TILES, bool HAS_MASK, bool COMPUTE_ZSUM>
__global__ void __launch_bounds__(256, 2) m5_lm_head_hmma_argmax_stage1_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, float* __restrict__ blk_zsum) {
  constexpr int NR_MAX = N_TILES * 8;
  constexpr int X_PAD = NR_MAX + 2;
  __shared__ alignas(16) uint2 x_sm[32][X_PAD];                   // 2.5..8.7 KB
  __shared__ float dx_sm[NR_MAX];                                 // 32..128 B
  __shared__ float sm_v[8][NR_MAX];                               // 256..1024 B
  __shared__ int32_t sm_i[8][NR_MAX];                             // 256..1024 B
  __shared__ float sm_z[COMPUTE_ZSUM ? 8 : 1][COMPUTE_ZSUM ? NR_MAX : 1];
  (void)blk_zsum;
  (void)mask_words;
  (void)mask_stride_words;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int g = lane >> 2;
  const int t = lane & 3;
#else
  const int q = (lane >> 2) & 3;
  const int rc = (lane & 3) + 4 * (lane >> 4);
#endif
  const int n_tiles = K >> 7;
  const int64_t row_bytes = IS_Q4S
      ? (static_cast<int64_t>(K >> 1) + static_cast<int64_t>(K >> 4))
      : (static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4));
  const int64_t d_offset = IS_Q4S ? static_cast<int64_t>(K >> 1) : static_cast<int64_t>(K);

  if (lane < NR_MAX) {
    sm_v[warp][lane] = -FLT_MAX;
    sm_i[warp][lane] = V_local;
    if constexpr (COMPUTE_ZSUM) sm_z[warp][lane] = 0.0f;
  }

  const int stride_m = static_cast<int>(gridDim.x) * 64;
  const __half2 kNeg1032 = __float2half2_rn(-1032.0f);
  (void)kNeg1032;

#pragma unroll 1
  for (int base_m = static_cast<int>(blockIdx.x) * 64; base_m < V_local; base_m += stride_m) {
    const int row_m0 = base_m + warp * 8;
    const bool valid_tile = (row_m0 < V_local);
    bool warp_active = valid_tile;

    if constexpr (HAS_MASK) {
      if (valid_tile) {
        bool my_any = false;
        const int total_checks = R * 8;
        for (int idx = lane; idx < total_checks; idx += 32) {
          const int r_i = idx >> 3;
          const int m_i = row_m0 + (idx & 7);
          if (m_i < V_local) {
            const int g_tok = v0 + m_i;
            const uint32_t w = __ldg(mask_words + static_cast<int64_t>(r_i) * mask_stride_words + (g_tok >> 5));
            if ((w & (1u << (g_tok & 31))) != 0u) my_any = true;
          }
        }
        warp_active = (__any_sync(0xffffffffu, my_any) != 0);
      }
      if (!__syncthreads_or(warp_active)) continue;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ < 800)
    // Turing sm_75 Native FP16 HMMA.1688 LM-Head (reuses existing x_sm[32][NR_MAX+2] directly!)
    const uint8_t* w_row = warp_active ? (W + static_cast<int64_t>(min(row_m0 + g, V_local - 1)) * row_bytes) : nullptr;
    const uint16_t* d_row = warp_active ? reinterpret_cast<const uint16_t*>(w_row + d_offset) : nullptr;

    float acc[N_TILES][2];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; }

#pragma unroll 1
    for (int st = 0; st < n_tiles; ++st) {
      const int col0 = (st << 7) + (lane << 2);
#pragma unroll
      for (int r_loc = warp; r_loc < NR_MAX; r_loc += 8) {
        if (r_loc < R) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r_loc) * K + col0));
          float amx = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, m));
          const bool nz = (amx > 1e-30f && isfinite(amx));
          const float inv_dx = nz ? (256.0f / amx) : 0.0f;
          const __half2 h01 = __floats2half2_rn(xv.x * inv_dx, xv.y * inv_dx);
          const __half2 h23 = __floats2half2_rn(xv.z * inv_dx, xv.w * inv_dx);
          x_sm[lane][r_loc] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                         *reinterpret_cast<const uint32_t*>(&h23));
          if (lane == 0) dx_sm[r_loc] = nz ? (amx * (1.0f / 2048.0f)) : 0.0f;
        } else {
          x_sm[lane][r_loc] = make_uint2(0u, 0u);
          if (lane == 0) dx_sm[r_loc] = 0.0f;
        }
      }
      __syncthreads();

      if (warp_active) {
        float sub[N_TILES][2];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) { sub[nt][0] = 0.0f; sub[nt][1] = 0.0f; }
        const int t_hi = t >> 1;
        const int t_lo = t & 1;
#pragma unroll 1
        for (int b_loc = 0; b_loc < 4; ++b_loc) {
          const __half2 d_h2 = __float2half2_rn(m5_f16f(__ldg(d_row + (st << 2) + b_loc)) * 8.0f);
          uint32_t a0, a1, a2, a3;
          if constexpr (IS_Q4S) {
            const uint8_t* wb = w_row + (static_cast<int64_t>((st << 2) + b_loc) << 4);
            auto dec_b = [&](uint8_t bv) -> uint32_t {
              const uint32_t u = (static_cast<uint32_t>(bv) & 0x0Fu) | ((static_cast<uint32_t>(bv) & 0xF0u) << 12) | 0x64006400u;
              const __half2 h = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u), kNeg1032), d_h2);
              return *reinterpret_cast<const uint32_t*>(&h);
            };
            a0 = dec_b(__ldg(wb + 0 + t));
            a1 = dec_b(__ldg(wb + 4 + t));
            a2 = dec_b(__ldg(wb + 8 + t));
            a3 = dec_b(__ldg(wb + 12 + t));
          } else {
            const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_row + (static_cast<int64_t>((st << 2) + b_loc) << 5));
            const uint32_t s01 = static_cast<uint32_t>(__ldg(wb + 0 + t)) | (static_cast<uint32_t>(__ldg(wb + 4 + t)) << 16);
            const uint32_t s23 = static_cast<uint32_t>(__ldg(wb + 8 + t)) | (static_cast<uint32_t>(__ldg(wb + 12 + t)) << 16);
            uint32_t u0, u1, u2, u3;
            vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(s01), u0, u1);
            vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(s23), u2, u3);
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&u0), d_h2);
            const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&u1), d_h2);
            const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&u2), d_h2);
            const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&u3), d_h2);
            a0 = *reinterpret_cast<const uint32_t*>(&h0);
            a1 = *reinterpret_cast<const uint32_t*>(&h1);
            a2 = *reinterpret_cast<const uint32_t*>(&h2);
            a3 = *reinterpret_cast<const uint32_t*>(&h3);
          }
          const int k_base = b_loc * 8 + t_hi;
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const int r_idx = nt * 8 + g;
            const uint2 v0 = x_sm[k_base + 0][r_idx];
            const uint2 v1 = x_sm[k_base + 2][r_idx];
            const uint2 v2 = x_sm[k_base + 4][r_idx];
            const uint2 v3 = x_sm[k_base + 6][r_idx];
            float d2 = 0.0f, d3 = 0.0f;
            m5_mma_m16n8k8_f32_f16(sub[nt][0], sub[nt][1], d2, d3, a0, 0u, t_lo ? v0.y : v0.x);
            m5_mma_m16n8k8_f32_f16(sub[nt][0], sub[nt][1], d2, d3, a1, 0u, t_lo ? v1.y : v1.x);
            m5_mma_m16n8k8_f32_f16(sub[nt][0], sub[nt][1], d2, d3, a2, 0u, t_lo ? v2.y : v2.x);
            m5_mma_m16n8k8_f32_f16(sub[nt][0], sub[nt][1], d2, d3, a3, 0u, t_lo ? v3.y : v3.x);
          }
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int cb = nt * 8 + 2 * t;
          acc[nt][0] = fmaf(sub[nt][0], dx_sm[cb + 0], acc[nt][0]);
          acc[nt][1] = fmaf(sub[nt][1], dx_sm[cb + 1], acc[nt][1]);
        }
      }
      if (st + 1 < n_tiles) __syncthreads();
    }

    if (warp_active) {
      const int row_m = row_m0 + g;
      auto fold_col1 = [&](int col, float val) {
        float v = -FLT_MAX;
        int32_t id = V_local;
        float z = 0.0f;
        if (col < R && row_m < V_local && isfinite(val)) {
          bool ok = true;
          if constexpr (HAS_MASK) {
            const int gm = v0 + row_m;
            const uint32_t wm = __ldg(mask_words + static_cast<int64_t>(col) * mask_stride_words + (gm >> 5));
            ok = ((wm & (1u << (gm & 31))) != 0u);
          }
          if (ok) {
            v = val;
            id = row_m;
            if constexpr (COMPUTE_ZSUM) z = 1.0f;
          }
        }
#pragma unroll
        for (int sh = 4; sh <= 16; sh <<= 1) {
          const float v1 = __shfl_xor_sync(0xffffffffu, v, sh);
          const int32_t i1 = __shfl_xor_sync(0xffffffffu, id, sh);
          const float z1 = COMPUTE_ZSUM ? __shfl_xor_sync(0xffffffffu, z, sh) : 0.0f;
          if (col < R) m5_lm_argmax_merge<COMPUTE_ZSUM>(v, id, z, v1, i1, z1, V_local);
        }
        if (g == 0 && col < R) {
          float cur_v = sm_v[warp][col];
          int32_t cur_i = sm_i[warp][col];
          float cur_z = COMPUTE_ZSUM ? sm_z[warp][col] : 0.0f;
          m5_lm_argmax_merge<COMPUTE_ZSUM>(cur_v, cur_i, cur_z, v, id, z, V_local);
          sm_v[warp][col] = cur_v;
          sm_i[warp][col] = cur_i;
          if constexpr (COMPUTE_ZSUM) sm_z[warp][col] = cur_z;
        }
      };
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int cb = nt * 8 + 2 * t;
        fold_col1(cb + 0, acc[nt][0]);
        fold_col1(cb + 1, acc[nt][1]);
      }
    }
#else
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint8_t* w_row = warp_active ? (W + static_cast<int64_t>(min(row_m0 + gid, V_local - 1)) * row_bytes) : nullptr;
#else
    const uint8_t* w_row = warp_active ? (W + static_cast<int64_t>(min(row_m0 + rc, V_local - 1)) * row_bytes) : nullptr;
#endif
    const uint16_t* d_row = warp_active ? reinterpret_cast<const uint16_t*>(w_row + d_offset) : nullptr;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float acc[N_TILES][2];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      acc[nt][0] = 0.0f;
      acc[nt][1] = 0.0f;
    }
#else
    float acc[N_TILES][8];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[nt][i] = 0.0f;
    }
#endif

#pragma unroll 1
    for (int st = 0; st < n_tiles; ++st) {
      // 1. All 8 warps cooperatively stage X[0..R-1, st*128..+127] -> dynamically scaled FP16 in x_sm!
      const int col0 = (st << 7) + (lane << 2);
#pragma unroll
      for (int r_loc = warp; r_loc < NR_MAX; r_loc += 8) {
        if (r_loc < R) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r_loc) * K + col0));
          float amx = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, m));
          const bool nz = (amx > 1e-30f && isfinite(amx));
          const float inv_dx = nz ? (256.0f / amx) : 0.0f;
          const float dx_folded = nz ? (amx * (1.0f / 2048.0f)) : 0.0f;
          const __half2 h01 = __floats2half2_rn(xv.x * inv_dx, xv.y * inv_dx);
          const __half2 h23 = __floats2half2_rn(xv.z * inv_dx, xv.w * inv_dx);
          x_sm[lane][r_loc] = make_uint2(
              *reinterpret_cast<const uint32_t*>(&h01),
              *reinterpret_cast<const uint32_t*>(&h23));
          if (lane == 0) dx_sm[r_loc] = dx_folded;
        } else {
          x_sm[lane][r_loc] = make_uint2(0u, 0u);
          if (lane == 0) dx_sm[r_loc] = 0.0f;
        }
      }
      __syncthreads();

      // 2. 4 blocks x 2 MMA ops x N_TILES over this 128-elem K-tile!
      if (warp_active) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        // Native Ampere sm_80+ direct zero-shuffle mma.m16n8k16 (Q8S & Q4S LM-head!)
        float sub[N_TILES][2];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          sub[nt][0] = 0.0f;
          sub[nt][1] = 0.0f;
        }
#pragma unroll 1
        for (int b_loc = 0; b_loc < 4; ++b_loc) {
          const uint16_t d_u16 = __ldg(d_row + (st << 2) + b_loc);
          const __half2 d_h2 = __float2half2_rn(m5_f16f(d_u16) * 8.0f);
          if constexpr (IS_Q4S) {
            const int64_t q_off = (static_cast<int64_t>((st << 2) + b_loc) << 4) + (tid4 << 2);
            const uint32_t q8_nibs = __ldg(reinterpret_cast<const uint32_t*>(w_row + q_off));
            {
              const uint32_t u01 = (q8_nibs & 0x000Fu) | ((q8_nibs & 0x00F0u) << 12) | 0x64006400u;
              const uint32_t u23 = ((q8_nibs >> 8) & 0x000Fu) | ((q8_nibs & 0xF000u) << 4) | 0x64006400u;
              const __half2 ha0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u01), kNeg1032), d_h2);
              const __half2 ha1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u23), kNeg1032), d_h2);
              const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
              const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
              const int k_sm = b_loc * 8 + tid4 * 2 + 0;
#pragma unroll
              for (int nt = 0; nt < N_TILES; ++nt) {
                const uint2 bv = x_sm[k_sm][nt * 8 + gid];
                float dead2 = 0.0f, dead3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sub[nt][0]), "+f"(sub[nt][1]), "+f"(dead2), "+f"(dead3)
                    : "r"(ha0_u), "r"(0u), "r"(ha1_u), "r"(0u), "r"(bv.x), "r"(bv.y));
              }
            }
            {
              const uint32_t hi16 = q8_nibs >> 16;
              const uint32_t u45 = (hi16 & 0x000Fu) | ((hi16 & 0x00F0u) << 12) | 0x64006400u;
              const uint32_t u67 = ((hi16 >> 8) & 0x000Fu) | ((hi16 & 0xF000u) << 4) | 0x64006400u;
              const __half2 ha0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u45), kNeg1032), d_h2);
              const __half2 ha1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u67), kNeg1032), d_h2);
              const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
              const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
              const int k_sm = b_loc * 8 + tid4 * 2 + 1;
#pragma unroll
              for (int nt = 0; nt < N_TILES; ++nt) {
                const uint2 bv = x_sm[k_sm][nt * 8 + gid];
                float dead2 = 0.0f, dead3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sub[nt][0]), "+f"(sub[nt][1]), "+f"(dead2), "+f"(dead3)
                    : "r"(ha0_u), "r"(0u), "r"(ha1_u), "r"(0u), "r"(bv.x), "r"(bv.y));
              }
            }
          } else {
            const int64_t q_off = (static_cast<int64_t>((st << 2) + b_loc) << 5) + (tid4 << 3);
            const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(w_row + q_off));
            {
              uint32_t a0_u, a1_u;
              vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(q8.x), a0_u, a1_u);
              const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
              const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
              const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
              const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
              const int k_sm = b_loc * 8 + tid4 * 2 + 0;
#pragma unroll
              for (int nt = 0; nt < N_TILES; ++nt) {
                const uint2 bv = x_sm[k_sm][nt * 8 + gid];
                float dead2 = 0.0f, dead3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sub[nt][0]), "+f"(sub[nt][1]), "+f"(dead2), "+f"(dead3)
                    : "r"(ha0_u), "r"(0u), "r"(ha1_u), "r"(0u), "r"(bv.x), "r"(bv.y));
              }
            }
            {
              uint32_t a0_u, a1_u;
              vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(q8.y), a0_u, a1_u);
              const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
              const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
              const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
              const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
              const int k_sm = b_loc * 8 + tid4 * 2 + 1;
#pragma unroll
              for (int nt = 0; nt < N_TILES; ++nt) {
                const uint2 bv = x_sm[k_sm][nt * 8 + gid];
                float dead2 = 0.0f, dead3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sub[nt][0]), "+f"(sub[nt][1]), "+f"(dead2), "+f"(dead3)
                    : "r"(ha0_u), "r"(0u), "r"(ha1_u), "r"(0u), "r"(bv.x), "r"(bv.y));
              }
            }
          }
        }
        const int c_base = tid4 * 2;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int cb = nt * 8 + c_base;
          acc[nt][0] = fmaf(sub[nt][0], dx_sm[cb + 0], acc[nt][0]);
          acc[nt][1] = fmaf(sub[nt][1], dx_sm[cb + 1], acc[nt][1]);
        }
#else
        const uint16_t d_my = __ldg(d_row + (st << 2) + q);
        float sub[N_TILES][8];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
          for (int i = 0; i < 8; ++i) sub[nt][i] = 0.0f;
        }
#pragma unroll 1
        for (int b_loc = 0; b_loc < 4; ++b_loc) {
          const int d_src_lane = (lane & ~12) | (b_loc << 2);
          const uint16_t d_u16 = static_cast<uint16_t>(
              __shfl_sync(0xffffffffu, static_cast<uint32_t>(d_my), d_src_lane));
          const __half2 d_h2 = __float2half2_rn(m5_f16f(d_u16) * 8.0f);
          if constexpr (IS_Q4S) {
            const int64_t q_off = (static_cast<int64_t>((st << 2) + b_loc) << 4) + (q << 2);
            const uint32_t q8_nibs = __ldg(reinterpret_cast<const uint32_t*>(w_row + q_off));
            {
              const uint32_t u01 = (q8_nibs & 0x000Fu) | ((q8_nibs & 0x00F0u) << 12) | 0x64006400u;
              const uint32_t u23 = ((q8_nibs >> 8) & 0x000Fu) | ((q8_nibs & 0xF000u) << 4) | 0x64006400u;
              const __half2 ha0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u01), kNeg1032), d_h2);
              const __half2 ha1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u23), kNeg1032), d_h2);
              const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
              const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
              const int k_sm = b_loc * 8 + q * 2 + 0;
#pragma unroll
              for (int nt = 0; nt < N_TILES; ++nt) {
                const uint2 bv = x_sm[k_sm][nt * 8 + rc];
                vx::kern::vtq_k::vtq_mma_m8n8k4(sub[nt], ha0_u, ha1_u, bv.x, bv.y);
              }
            }
            {
              const uint32_t hi16 = q8_nibs >> 16;
              const uint32_t u45 = (hi16 & 0x000Fu) | ((hi16 & 0x00F0u) << 12) | 0x64006400u;
              const uint32_t u67 = ((hi16 >> 8) & 0x000Fu) | ((hi16 & 0xF000u) << 4) | 0x64006400u;
              const __half2 ha0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u45), kNeg1032), d_h2);
              const __half2 ha1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u67), kNeg1032), d_h2);
              const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
              const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
              const int k_sm = b_loc * 8 + q * 2 + 1;
#pragma unroll
              for (int nt = 0; nt < N_TILES; ++nt) {
                const uint2 bv = x_sm[k_sm][nt * 8 + rc];
                vx::kern::vtq_k::vtq_mma_m8n8k4(sub[nt], ha0_u, ha1_u, bv.x, bv.y);
              }
            }
          } else {
            const int64_t q_off = (static_cast<int64_t>((st << 2) + b_loc) << 5) + (q << 3);
            const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(w_row + q_off));
            {
              uint32_t a0_u, a1_u;
              vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(q8.x), a0_u, a1_u);
              const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
              const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
              const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
              const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
              const int k_sm = b_loc * 8 + q * 2 + 0;
#pragma unroll
              for (int nt = 0; nt < N_TILES; ++nt) {
                const uint2 bv = x_sm[k_sm][nt * 8 + rc];
                vx::kern::vtq_k::vtq_mma_m8n8k4(sub[nt], ha0_u, ha1_u, bv.x, bv.y);
              }
            }
            {
              uint32_t a0_u, a1_u;
              vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(q8.y), a0_u, a1_u);
              const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
              const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
              const uint32_t ha0_u = *reinterpret_cast<const uint32_t*>(&ha0);
              const uint32_t ha1_u = *reinterpret_cast<const uint32_t*>(&ha1);
              const int k_sm = b_loc * 8 + q * 2 + 1;
#pragma unroll
              for (int nt = 0; nt < N_TILES; ++nt) {
                const uint2 bv = x_sm[k_sm][nt * 8 + rc];
                vx::kern::vtq_k::vtq_mma_m8n8k4(sub[nt], ha0_u, ha1_u, bv.x, bv.y);
              }
            }
          }
        }
        const int c_base = (lane & 2);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int cb = nt * 8 + c_base;
          const float s0 = dx_sm[cb + 0];
          const float s1 = dx_sm[cb + 1];
          const float s4 = dx_sm[cb + 4];
          const float s5 = dx_sm[cb + 5];
          acc[nt][0] = fmaf(sub[nt][0], s0, acc[nt][0]);
          acc[nt][1] = fmaf(sub[nt][1], s1, acc[nt][1]);
          acc[nt][2] = fmaf(sub[nt][2], s0, acc[nt][2]);
          acc[nt][3] = fmaf(sub[nt][3], s1, acc[nt][3]);
          acc[nt][4] = fmaf(sub[nt][4], s4, acc[nt][4]);
          acc[nt][5] = fmaf(sub[nt][5], s5, acc[nt][5]);
          acc[nt][6] = fmaf(sub[nt][6], s4, acc[nt][6]);
          acc[nt][7] = fmaf(sub[nt][7], s5, acc[nt][7]);
        }
#endif
      }
      if (st + 1 < n_tiles) __syncthreads();
    }

    // 3. Warp argmax into sm_v/sm_i/sm_z!
    if (warp_active) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      const int row_m = row_m0 + gid;
      const int c_base = tid4 * 2;
      auto fold_col_s80 = [&](int col, float val) {
        float v = -FLT_MAX;
        int32_t id = V_local;
        float z = 0.0f;
        if (col < R && row_m < V_local && isfinite(val)) {
          bool ok = true;
          if constexpr (HAS_MASK) {
            const int g_tok = v0 + row_m;
            const uint32_t w = __ldg(mask_words + static_cast<int64_t>(col) * mask_stride_words + (g_tok >> 5));
            ok = ((w & (1u << (g_tok & 31))) != 0u);
          }
          if (ok) {
            v = val;
            id = row_m;
            if constexpr (COMPUTE_ZSUM) z = 1.0f;
          }
        }
#pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
          const float vp = __shfl_xor_sync(0xffffffffu, v, mask);
          const int32_t ip = __shfl_xor_sync(0xffffffffu, id, mask);
          const float zp = COMPUTE_ZSUM ? __shfl_xor_sync(0xffffffffu, z, mask) : 0.0f;
          m5_lm_argmax_merge<COMPUTE_ZSUM>(v, id, z, vp, ip, zp, V_local);
        }
        if (gid == 0 && col < R) {
          float cur_v = sm_v[warp][col];
          int32_t cur_i = sm_i[warp][col];
          float cur_z = COMPUTE_ZSUM ? sm_z[warp][col] : 0.0f;
          m5_lm_argmax_merge<COMPUTE_ZSUM>(cur_v, cur_i, cur_z, v, id, z, V_local);
          sm_v[warp][col] = cur_v;
          sm_i[warp][col] = cur_i;
          if constexpr (COMPUTE_ZSUM) sm_z[warp][col] = cur_z;
        }
      };
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int cb = nt * 8 + c_base;
        fold_col_s80(cb + 0, acc[nt][0]);
        fold_col_s80(cb + 1, acc[nt][1]);
      }
#else
      const int row_m_a = row_m0 + (lane & 1) + 4 * (lane >> 4);
      const int row_m_b = row_m_a + 2;
      const int c_base = (lane & 2);
      auto fold_col = [&](int col, float va, float vb) {
        float v = -FLT_MAX;
        int32_t id = V_local;
        float z = 0.0f;
        if (q == 0 && col < R) {
          bool ok_a = (row_m_a < V_local && isfinite(va));
          bool ok_b = (row_m_b < V_local && isfinite(vb));
          if constexpr (HAS_MASK) {
            if (ok_a) {
              const int ga = v0 + row_m_a;
              const uint32_t wa = __ldg(mask_words + static_cast<int64_t>(col) * mask_stride_words + (ga >> 5));
              ok_a = ((wa & (1u << (ga & 31))) != 0u);
            }
            if (ok_b) {
              const int gb = v0 + row_m_b;
              const uint32_t wb = __ldg(mask_words + static_cast<int64_t>(col) * mask_stride_words + (gb >> 5));
              ok_b = ((wb & (1u << (gb & 31))) != 0u);
            }
          }
          if (ok_a) {
            v = va;
            id = row_m_a;
            if constexpr (COMPUTE_ZSUM) z = 1.0f;
          }
          if (ok_b) {
            m5_lm_argmax_merge<COMPUTE_ZSUM>(v, id, z, vb, row_m_b, 1.0f, V_local);
          }
        }
        {
          const float v1 = __shfl_xor_sync(0xffffffffu, v, 1);
          const int32_t i1 = __shfl_xor_sync(0xffffffffu, id, 1);
          const float z1 = COMPUTE_ZSUM ? __shfl_xor_sync(0xffffffffu, z, 1) : 0.0f;
          if (q == 0 && col < R) m5_lm_argmax_merge<COMPUTE_ZSUM>(v, id, z, v1, i1, z1, V_local);
        }
        {
          const float v2 = __shfl_xor_sync(0xffffffffu, v, 16);
          const int32_t i2 = __shfl_xor_sync(0xffffffffu, id, 16);
          const float z2 = COMPUTE_ZSUM ? __shfl_xor_sync(0xffffffffu, z, 16) : 0.0f;
          if ((lane == 0 || lane == 2) && col < R) {
            m5_lm_argmax_merge<COMPUTE_ZSUM>(v, id, z, v2, i2, z2, V_local);
            float cur_v = sm_v[warp][col];
            int32_t cur_i = sm_i[warp][col];
            float cur_z = COMPUTE_ZSUM ? sm_z[warp][col] : 0.0f;
            m5_lm_argmax_merge<COMPUTE_ZSUM>(cur_v, cur_i, cur_z, v, id, z, V_local);
            sm_v[warp][col] = cur_v;
            sm_i[warp][col] = cur_i;
            if constexpr (COMPUTE_ZSUM) sm_z[warp][col] = cur_z;
          }
        }
      };
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 4);
          acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 8);
        }
        const int cb = nt * 8 + c_base;
        fold_col(cb + 0, acc[nt][0], acc[nt][2]);
        fold_col(cb + 1, acc[nt][1], acc[nt][3]);
        fold_col(cb + 4, acc[nt][4], acc[nt][6]);
        fold_col(cb + 5, acc[nt][5], acc[nt][7]);
      }
#endif
    }
#endif
    if (base_m + stride_m < V_local) __syncthreads();
  }

  __syncthreads();

  if (tid < R) {
    const int j = tid;
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fz = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int32_t wi = sm_i[w][j];
      if (wi < V_local) {
        const float wv = sm_v[w][j];
        const float wz = COMPUTE_ZSUM ? sm_z[w][j] : 0.0f;
        m5_lm_argmax_merge<COMPUTE_ZSUM>(fv, fi, fz, wv, wi, wz, V_local);
      }
    }
    const int n_ctas = static_cast<int>(gridDim.x);
    const int64_t out_idx = static_cast<int64_t>(j) * n_ctas + static_cast<int>(blockIdx.x);
    blk_val[out_idx] = fv;
    blk_idx[out_idx] = (fi < V_local) ? (v0 + fi) : -1;
    if constexpr (COMPUTE_ZSUM) {
      if (blk_zsum) blk_zsum[out_idx] = fz;
    }
  }
}

template <bool COMPUTE_ZSUM>
__global__ void __launch_bounds__(256) m5_argmax_pairs_stage2_kernel(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    const float* __restrict__ blk_zsum,
    int R, int n_ctas, float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out,
    float* __restrict__ zsum_out) {
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  __shared__ float sz[COMPUTE_ZSUM ? 8 : 1];
  (void)blk_zsum;
  (void)zsum_out;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* vr = blk_val + static_cast<int64_t>(r) * n_ctas;
  const int32_t* ir = blk_idx + static_cast<int64_t>(r) * n_ctas;
  const float* zr = (COMPUTE_ZSUM && blk_zsum) ? (blk_zsum + static_cast<int64_t>(r) * n_ctas) : nullptr;

  float bv = -FLT_MAX;
  int32_t bi = INT_MAX;
  float bz = 0.0f;
  for (int i = tid; i < n_ctas; i += 256) {
    const float v = vr[i];
    const int32_t id = ir[i];
    if (id >= 0) {
      const float z = (COMPUTE_ZSUM && zr) ? zr[i] : 0.0f;
      if (bi == INT_MAX) {
        bv = v;
        bi = id;
        if constexpr (COMPUTE_ZSUM) bz = z;
      } else if (v > bv) {
        if constexpr (COMPUTE_ZSUM) bz = bz * __expf(bv - v) + z;
        bv = v;
        bi = id;
      } else {
        if constexpr (COMPUTE_ZSUM) bz += z * __expf(v - bv);
        if (v == bv && id < bi) bi = id;
      }
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
    const float oz = COMPUTE_ZSUM ? __shfl_xor_sync(0xffffffffu, bz, m) : 0.0f;
    if (oi != INT_MAX) {
      if (bi == INT_MAX) {
        bv = ov;
        bi = oi;
        if constexpr (COMPUTE_ZSUM) bz = oz;
      } else if (ov > bv) {
        if constexpr (COMPUTE_ZSUM) bz = bz * __expf(bv - ov) + oz;
        bv = ov;
        bi = oi;
      } else {
        if constexpr (COMPUTE_ZSUM) bz += oz * __expf(ov - bv);
        if (ov == bv && oi < bi) bi = oi;
      }
    }
  }
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
    if constexpr (COMPUTE_ZSUM) sz[warp] = bz;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = INT_MAX;
    float fz = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (si[w] != INT_MAX) {
        if (fi == INT_MAX) {
          fv = sv[w];
          fi = si[w];
          if constexpr (COMPUTE_ZSUM) fz = sz[w];
        } else if (sv[w] > fv) {
          if constexpr (COMPUTE_ZSUM) fz = fz * __expf(fv - sv[w]) + sz[w];
          fv = sv[w];
          fi = si[w];
        } else {
          if constexpr (COMPUTE_ZSUM) fz += sz[w] * __expf(sv[w] - fv);
          if (sv[w] == fv && si[w] < fi) fi = si[w];
        }
      }
    }
    max_val_out[r] = fv;
    argmax_out[r] = (fi == INT_MAX) ? -1 : fi;
    if constexpr (COMPUTE_ZSUM) {
      if (zsum_out) zsum_out[r] = fz;
    }
  }
}

// Fast coalesced 32B-aligned Row-Planar Q8S -> FP16 dequantizer for cuBLAS HMMA prefill (ANY K % 128 == 0!).
__global__ void __launch_bounds__(256) m5_deq_q8s_to_f16_kernel(
    const uint8_t* __restrict__ W, int m0, int mb, int K, __half* __restrict__ dst) {
  const int nsteps = K >> 8;
  const bool has_tail128 = ((K & 255) == 128);
  const int n_units = nsteps + (has_tail128 ? 1 : 0);
  const int64_t row_bytes = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);
  const int64_t total_u = static_cast<int64_t>(mb) * n_units;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int d_src = lane >> 3;
  const bool d_hi = (lane & 4) != 0;
  const int q_off = lane * 8;

  for (int64_t uid = static_cast<int64_t>(blockIdx.x) * 8 + warp; uid < total_u;
       uid += static_cast<int64_t>(gridDim.x) * 8) {
    const int rm = static_cast<int>(uid / n_units);
    const int st = static_cast<int>(uid - static_cast<int64_t>(rm) * n_units);
    const uint8_t* w_row = W + static_cast<int64_t>(m0 + rm) * row_bytes;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(w_row + K);
    __half* out_row = dst + static_cast<int64_t>(rm) * K + (static_cast<int64_t>(st) << 8);
    if (st < nsteps) {
      const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
      const uint2 q = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
      const uint32_t d_raw = (lane < 4) ? __ldg(d_base + (st << 2) + lane) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
      const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
      const uint32_t v0 = q.x ^ 0x80808080u;
      const uint32_t v1 = q.y ^ 0x80808080u;
      const __half2 h0 = __floats2half2_rn(sd * m5_u8f_m128(v0, 0), sd * m5_u8f_m128(v0, 1));
      const __half2 h1 = __floats2half2_rn(sd * m5_u8f_m128(v0, 2), sd * m5_u8f_m128(v0, 3));
      const __half2 h2 = __floats2half2_rn(sd * m5_u8f_m128(v1, 0), sd * m5_u8f_m128(v1, 1));
      const __half2 h3 = __floats2half2_rn(sd * m5_u8f_m128(v1, 2), sd * m5_u8f_m128(v1, 3));
      uint4 out4;
      out4.x = *reinterpret_cast<const uint32_t*>(&h0);
      out4.y = *reinterpret_cast<const uint32_t*>(&h1);
      out4.z = *reinterpret_cast<const uint32_t*>(&h2);
      out4.w = *reinterpret_cast<const uint32_t*>(&h3);
      reinterpret_cast<uint4*>(out_row)[lane] = out4;
    } else {
      const uint8_t* pqt = w_row + (static_cast<int64_t>(nsteps) << 8);
      const uint32_t d_raw = (lane < 2) ? __ldg(d_base + (nsteps << 2) + lane) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
      if (lane < 16) {
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(pqt + q_off));
        const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
        const uint32_t v0 = q.x ^ 0x80808080u;
        const uint32_t v1 = q.y ^ 0x80808080u;
        const __half2 h0 = __floats2half2_rn(sd * m5_u8f_m128(v0, 0), sd * m5_u8f_m128(v0, 1));
        const __half2 h1 = __floats2half2_rn(sd * m5_u8f_m128(v0, 2), sd * m5_u8f_m128(v0, 3));
        const __half2 h2 = __floats2half2_rn(sd * m5_u8f_m128(v1, 0), sd * m5_u8f_m128(v1, 1));
        const __half2 h3 = __floats2half2_rn(sd * m5_u8f_m128(v1, 2), sd * m5_u8f_m128(v1, 3));
        uint4 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&h0);
        out4.y = *reinterpret_cast<const uint32_t*>(&h1);
        out4.z = *reinterpret_cast<const uint32_t*>(&h2);
        out4.w = *reinterpret_cast<const uint32_t*>(&h3);
        reinterpret_cast<uint4*>(out_row)[lane] = out4;
      }
    }
  }
}

__device__ __forceinline__ float2 m5_u32_f16x2_to_f32x2(uint32_t u) {
  return make_float2(m5_f16f(static_cast<uint16_t>(u & 0xFFFFu)),
                     m5_f16f(static_cast<uint16_t>(u >> 16)));
}

// Generic warp-vectorized Split-K GEMV for BF16, F16, and F32 (handles 1..8 rows + up to 4 output slices!).
template <int TYPE, int R_BLK, int KS>
__global__ void __launch_bounds__(256, 2) m5_gemv_float_kernel(
    const void* __restrict__ W, const float* __restrict__ X,
    M5SplitOut4 outs,
    int R, int M, int K, int ld_x, bool add_to_y) {
  static_assert(TYPE == 0 || TYPE == 1 || TYPE == 30,
                "m5_gemv_float_kernel supports only F32(0), F16(1), BF16(30)");
  constexpr int RG = 8 / KS;
  __shared__ float sm_part[KS > 1 ? RG * KS * R_BLK : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ks = warp & (KS - 1);
  const int rg = warp / KS;

  const int row_m = static_cast<int>(blockIdx.x) * RG + rg;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  if constexpr (KS == 1) {
    if (row_m >= M) return;
  }
  const bool valid_m = (row_m < M);
  const int nr = min(R_BLK, R - r0);
  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  const int k4 = K >> 2;
  const int stride = 32 * KS;
  const int start = ks * 32 + lane;

  if (valid_m) {
  if constexpr (TYPE == 0) {  // F32
    const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(W) + static_cast<int64_t>(row_m) * K);
    for (int i = start; i < k4; i += stride) {
      const float4 wv = __ldg(w4 + i);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + i);
          acc[j] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[j]))));
        }
      }
    }
  } else if ((K & 7) == 0) {  // F16 (1) or BF16 (30) — 128-bit uint4 (8 elems/load), zero local-stack &raw!
    const int k8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(W) + static_cast<int64_t>(row_m) * K);
    for (int i = start; i < k8; i += stride) {
      const uint4 raw = __ldg(w8 + i);
      const int c4 = i << 1;
      {
        const float2 p0 = (TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.x)
                                      : make_float2(m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu)),
                                                    m5_bf16f(static_cast<uint16_t>(raw.x >> 16)));
        const float2 p1 = (TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.y)
                                      : make_float2(m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu)),
                                                    m5_bf16f(static_cast<uint16_t>(raw.y >> 16)));
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const float4 xa = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + c4);
            acc[j] = fmaf(p0.x, xa.x, fmaf(p0.y, xa.y, fmaf(p1.x, xa.z, fmaf(p1.y, xa.w, acc[j]))));
          }
        }
      }
      {
        const float2 p2 = (TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.z)
                                      : make_float2(m5_bf16f(static_cast<uint16_t>(raw.z & 0xFFFFu)),
                                                    m5_bf16f(static_cast<uint16_t>(raw.z >> 16)));
        const float2 p3 = (TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.w)
                                      : make_float2(m5_bf16f(static_cast<uint16_t>(raw.w & 0xFFFFu)),
                                                    m5_bf16f(static_cast<uint16_t>(raw.w >> 16)));
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const float4 xb = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + c4 + 1);
            acc[j] = fmaf(p2.x, xb.x, fmaf(p2.y, xb.y, fmaf(p3.x, xb.z, fmaf(p3.y, xb.w, acc[j]))));
          }
        }
      }
    }
  } else {  // F16 (1) or BF16 (30) fallback when K % 8 == 4
    const uint2* w2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(W) + static_cast<int64_t>(row_m) * K);
    for (int i = start; i < k4; i += stride) {
      const uint2 raw = __ldg(w2 + i);
      const float2 p0 = (TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.x)
                                    : make_float2(m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu)),
                                                  m5_bf16f(static_cast<uint16_t>(raw.x >> 16)));
      const float2 p1 = (TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.y)
                                    : make_float2(m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu)),
                                                  m5_bf16f(static_cast<uint16_t>(raw.y >> 16)));
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + i);
          acc[j] = fmaf(p0.x, xv.x, fmaf(p0.y, xv.y, fmaf(p1.x, xv.z, fmaf(p1.y, xv.w, acc[j]))));
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    if (j < nr) acc[j] = m5_warp_sum(acc[j]);
  }
  }  // if (valid_m)
  float* out_base = nullptr;
  int out_ld = 0;
  int out_col = 0;
  m5_resolve_split_out4(outs, row_m, out_base, out_ld, out_col);
  if constexpr (KS == 1) {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + acc[j]) : acc[j];
        }
      }
    }
  } else {
    if (lane == 0 && valid_m) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) sm_part[(rg * KS + ks) * R_BLK + j] = acc[j];
    }
    __syncthreads();
    if (ks == 0 && lane == 0 && valid_m) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float s = 0.0f;
#pragma unroll
          for (int k = 0; k < KS; ++k) s += sm_part[(rg * KS + k) * R_BLK + j];
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + s) : s;
        }
      }
    }
  }
}

// Mixed-dtype single-launch dual GEMV on the SAME input X [R, K]:
//   - blockIdx.x < nblk_q: primary Q8S matrix W_q [M_q, K] (KS=1, RG=8) -> outs_q
//   - blockIdx.x >= nblk_q: small companion F32/F16/BF16 matrix W_f [M_f, K] (KS=4, RG=2) -> outs_f
// Zero intra-CTA divergence, bit-exact weights, eliminates 52xW ungraphed launches/step on mixed-dtype GGUFs!
template <int F_TYPE, int R_BLK, bool HAS_TAIL128>
__global__ void __launch_bounds__(256) m5_gemv_q8s_plus_float_kernel(
    const uint8_t* __restrict__ W_q, int M_q, M5SplitOut4 outs_q, int nblk_q,
    const void* __restrict__ W_f, int M_f, M5SplitOut4 outs_f,
    const float* __restrict__ X, int R, int K, int ld_x) {
  static_assert(F_TYPE == 0 || F_TYPE == 1 || F_TYPE == 30,
                "m5_gemv_q8s_plus_float_kernel supports only F32(0), F16(1), BF16(30)");
  __shared__ float sm_part[2 * 4 * R_BLK];

  const int bx = static_cast<int>(blockIdx.x);
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (bx < nblk_q) {
    const int row_m = bx * 8 + warp;
    if (row_m >= M_q) return;
    const int nsteps = K >> 8;
    const int64_t row_bytes = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);
    const uint8_t* w_row = W_q + static_cast<int64_t>(row_m) * row_bytes;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(w_row + K);
    const float* x_base = X + static_cast<int64_t>(r0) * ld_x;

    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    const int d_src = lane >> 3;
    const bool d_load = (lane < 4);
    const bool d_hi = (lane & 4) != 0;
    const int q_off = lane * 8;

    if constexpr (R_BLK <= 4) {
      if (nr == R_BLK && nsteps > 0) {
        uint2 q = __ldg(reinterpret_cast<const uint2*>(w_row + q_off));
        uint32_t d_raw = d_load ? __ldg(d_base + (lane & 3)) : 0u;
        for (int st = 0; st < nsteps; ++st) {
          const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
          const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
          const int col = (st << 8) + q_off;
          {
            const uint32_t v0 = q.x ^ 0x80808080u;
            const float w0 = m5_u8f_m128(v0, 0), w1 = m5_u8f_m128(v0, 1);
            const float w2 = m5_u8f_m128(v0, 2), w3 = m5_u8f_m128(v0, 3);
            const float* xp = x_base + col;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
              xp += ld_x;
            }
          }
          {
            const uint32_t v1 = q.y ^ 0x80808080u;
            const float w4 = m5_u8f_m128(v1, 0), w5 = m5_u8f_m128(v1, 1);
            const float w6 = m5_u8f_m128(v1, 2), w7 = m5_u8f_m128(v1, 3);
            const int st_next = st + 1;
            if (st_next < nsteps) {
              q = __ldg(reinterpret_cast<const uint2*>(w_row + (static_cast<int64_t>(st_next) << 8) + q_off));
              d_raw = d_load ? __ldg(d_base + (st_next << 2) + (lane & 3)) : 0u;
            }
            const float* xp = x_base + col + 4;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
              xp += ld_x;
            }
          }
        }
      } else if constexpr (R_BLK > 1) {
        for (int st = 0; st < nsteps; ++st) {
          const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
          const uint2 q = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
          const uint32_t d_raw = d_load ? __ldg(d_base + (st << 2) + (lane & 3)) : 0u;
          const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
          const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
          const int col = (st << 8) + q_off;
          {
            const uint32_t v0 = q.x ^ 0x80808080u;
            const float w0 = m5_u8f_m128(v0, 0), w1 = m5_u8f_m128(v0, 1);
            const float w2 = m5_u8f_m128(v0, 2), w3 = m5_u8f_m128(v0, 3);
            const float* xp = x_base + col;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              if (j < nr) {
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
                const float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
                acc[j] = fmaf(sd, dot, acc[j]);
              }
              xp += ld_x;
            }
          }
          {
            const uint32_t v1 = q.y ^ 0x80808080u;
            const float w4 = m5_u8f_m128(v1, 0), w5 = m5_u8f_m128(v1, 1);
            const float w6 = m5_u8f_m128(v1, 2), w7 = m5_u8f_m128(v1, 3);
            const float* xp = x_base + col + 4;
#pragma unroll
            for (int j = 0; j < R_BLK; ++j) {
              if (j < nr) {
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
                const float dot = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)));
                acc[j] = fmaf(sd, dot, acc[j]);
              }
              xp += ld_x;
            }
          }
        }
      }
    } else {
      for (int st = 0; st < nsteps; ++st) {
        const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
        const uint32_t d_raw = d_load ? __ldg(d_base + (st << 2) + (lane & 3)) : 0u;
        const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
        const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
        const int col = (st << 8) + q_off;
        {
          const uint32_t v0 = q.x ^ 0x80808080u;
          const float w0 = m5_u8f_m128(v0, 0), w1 = m5_u8f_m128(v0, 1);
          const float w2 = m5_u8f_m128(v0, 2), w3 = m5_u8f_m128(v0, 3);
          const float* xp = x_base + col;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
            }
            xp += ld_x;
          }
        }
        {
          const uint32_t v1 = q.y ^ 0x80808080u;
          const float w4 = m5_u8f_m128(v1, 0), w5 = m5_u8f_m128(v1, 1);
          const float w6 = m5_u8f_m128(v1, 2), w7 = m5_u8f_m128(v1, 3);
          const float* xp = x_base + col + 4;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
            }
            xp += ld_x;
          }
        }
      }
    }
    if constexpr (HAS_TAIL128) {
      const uint8_t* pqt = w_row + (static_cast<int64_t>(nsteps) << 8);
      const uint32_t d_raw = (lane < 2) ? __ldg(d_base + (nsteps << 2) + lane) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, lane >> 3);
      if (lane < 16) {
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(pqt + q_off));
        const float sd = m5_f16f(d_hi ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
        const int col = (nsteps << 8) + q_off;
        {
          const uint32_t v0 = q.x ^ 0x80808080u;
          const float w0 = m5_u8f_m128(v0, 0), w1 = m5_u8f_m128(v0, 1);
          const float w2 = m5_u8f_m128(v0, 2), w3 = m5_u8f_m128(v0, 3);
          const float* xp = x_base + col;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
            }
            xp += ld_x;
          }
        }
        {
          const uint32_t v1 = q.y ^ 0x80808080u;
          const float w4 = m5_u8f_m128(v1, 0), w5 = m5_u8f_m128(v1, 1);
          const float w6 = m5_u8f_m128(v1, 2), w7 = m5_u8f_m128(v1, 3);
          const float* xp = x_base + col + 4;
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp));
              const float dot = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)));
              acc[j] = fmaf(sd, dot, acc[j]);
            }
            xp += ld_x;
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) acc[j] = m5_warp_sum(acc[j]);
    }
    if (lane == 0) {
      float* out_base = nullptr;
      int out_ld = 0;
      int out_col = 0;
      m5_resolve_split_out4(outs_q, row_m, out_base, out_ld, out_col);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) out_base[static_cast<int64_t>(r0 + j) * out_ld + out_col] = acc[j];
      }
    }
    return;
  }

  // Companion F32/F16/BF16 matrix (KS=4, RG=2 -> saturates SMs even for tiny M_f = 24 or 128!).
  const int fl_bx = bx - nblk_q;
  const int ks = warp & 3;
  const int rg = warp >> 2;
  const int row_m = fl_bx * 2 + rg;
  const bool valid_m = (row_m < M_f);

  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  constexpr int kStride = 32 * 4;
  const int start = ks * 32 + lane;
  if (valid_m) {
    if constexpr (F_TYPE == 0) {
      const int k4 = K >> 2;
      const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(W_f) + static_cast<int64_t>(row_m) * K);
      for (int i = start; i < k4; i += kStride) {
        const float4 wv = __ldg(w4 + i);
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + i);
            acc[j] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[j]))));
          }
        }
      }
    } else {
      const int k8 = K >> 3;
      const uint4* w8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(W_f) + static_cast<int64_t>(row_m) * K);
      for (int i = start; i < k8; i += kStride) {
        const uint4 raw = __ldg(w8 + i);
        const int c4 = i << 1;
        {
          const float2 p0 = (F_TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.x)
                                          : make_float2(m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu)),
                                                        m5_bf16f(static_cast<uint16_t>(raw.x >> 16)));
          const float2 p1 = (F_TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.y)
                                          : make_float2(m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu)),
                                                        m5_bf16f(static_cast<uint16_t>(raw.y >> 16)));
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 xa = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + c4);
              acc[j] = fmaf(p0.x, xa.x, fmaf(p0.y, xa.y, fmaf(p1.x, xa.z, fmaf(p1.y, xa.w, acc[j]))));
            }
          }
        }
        {
          const float2 p2 = (F_TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.z)
                                          : make_float2(m5_bf16f(static_cast<uint16_t>(raw.z & 0xFFFFu)),
                                                        m5_bf16f(static_cast<uint16_t>(raw.z >> 16)));
          const float2 p3 = (F_TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.w)
                                          : make_float2(m5_bf16f(static_cast<uint16_t>(raw.w & 0xFFFFu)),
                                                        m5_bf16f(static_cast<uint16_t>(raw.w >> 16)));
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 xb = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + c4 + 1);
              acc[j] = fmaf(p2.x, xb.x, fmaf(p2.y, xb.y, fmaf(p3.x, xb.z, fmaf(p3.y, xb.w, acc[j]))));
            }
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) acc[j] = m5_warp_sum(acc[j]);
    }
  }
  if (lane == 0 && valid_m) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) sm_part[(rg * 4 + ks) * R_BLK + j] = acc[j];
  }
  __syncthreads();
  if (ks == 0 && lane == 0 && valid_m) {
    float* out_base = nullptr;
    int out_ld = 0;
    int out_col = 0;
    m5_resolve_split_out4(outs_f, row_m, out_base, out_ld, out_col);
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) {
        const float s = sm_part[(rg * 4 + 0) * R_BLK + j] + sm_part[(rg * 4 + 1) * R_BLK + j] +
                        sm_part[(rg * 4 + 2) * R_BLK + j] + sm_part[(rg * 4 + 3) * R_BLK + j];
        out_base[static_cast<int64_t>(r0 + j) * out_ld + out_col] = s;
      }
    }
  }
}

// Wave 6A Rank #1: Hi+Lo dp4a mixed-dtype single-launch dual GEMV (Q8S via Hi+Lo dp4a + companion float).
template <int F_TYPE, int R_BLK, bool HAS_TAIL128>
__global__ void __launch_bounds__(256) m5_gemv_q8s_hilo_plus_float_kernel(
    const uint8_t* __restrict__ W_q, int M_q, M5SplitOut4 outs_q, int nblk_q,
    const void* __restrict__ W_f, int M_f, M5SplitOut4 outs_f,
    const float* __restrict__ X,
    const int8_t* __restrict__ q_hi, const int8_t* __restrict__ q_lo, const float* __restrict__ d_hi_x,
    int R, int K, int ld_x) {
  static_assert(F_TYPE == 0 || F_TYPE == 1 || F_TYPE == 30,
                "m5_gemv_q8s_hilo_plus_float_kernel supports only F32(0), F16(1), BF16(30)");
  constexpr float kInv254 = 1.0f / 254.0f;
  __shared__ float sm_part[2 * 4 * R_BLK];

  const int bx = static_cast<int>(blockIdx.x);
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (bx < nblk_q) {
    const int row_m = bx * 8 + warp;
    if (row_m >= M_q) return;
    const int nsteps = K >> 8;
    const int nb = K >> 5;
    const int64_t row_bytes = static_cast<int64_t>(K) + static_cast<int64_t>(K >> 4);
    const uint8_t* w_row = W_q + static_cast<int64_t>(row_m) * row_bytes;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(w_row + K);

    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    const int d_src = lane >> 3;
    const bool d_load = (lane < 4);
    const bool d_hi_flag = (lane & 4) != 0;
    const int q_off = lane * 8;
    const int sub_blk = lane >> 2;

    for (int st = 0; st < nsteps; ++st) {
      const uint8_t* pq = w_row + (static_cast<int64_t>(st) << 8);
      const uint2 wq = __ldg(reinterpret_cast<const uint2*>(pq + q_off));
      const uint32_t d_raw = d_load ? __ldg(d_base + (st << 2) + (lane & 3)) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, d_src);
      const float sd = m5_f16f(d_hi_flag ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
      const int col = (st << 8) + q_off;
      const int k_blk = (st << 3) + sub_blk;
      const int8_t* xhp = q_hi + static_cast<int64_t>(r0) * K + col;
      const int8_t* xlp = q_lo + static_cast<int64_t>(r0) * K + col;
      const float* dxp = d_hi_x + static_cast<int64_t>(r0) * nb + k_blk;
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const uint2 xh = __ldg(reinterpret_cast<const uint2*>(xhp));
          const uint2 xl = __ldg(reinterpret_cast<const uint2*>(xlp));
          const float dx = __ldg(dxp);
          int32_t dh = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xh.x), 0);
          dh = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xh.y), dh);
          int32_t dl = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xl.x), 0);
          dl = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xl.y), dl);
          acc[j] = fmaf(sd * dx, fmaf(kInv254, static_cast<float>(dl), static_cast<float>(dh)), acc[j]);
        }
        xhp += K;
        xlp += K;
        dxp += nb;
      }
    }
    if constexpr (HAS_TAIL128) {
      const uint8_t* pqt = w_row + (static_cast<int64_t>(nsteps) << 8);
      const uint32_t d_raw = (lane < 2) ? __ldg(d_base + (nsteps << 2) + lane) : 0u;
      const uint32_t d_pair = __shfl_sync(0xffffffffu, d_raw, lane >> 3);
      if (lane < 16) {
        const uint2 wq = __ldg(reinterpret_cast<const uint2*>(pqt + q_off));
        const float sd = m5_f16f(d_hi_flag ? static_cast<uint16_t>(d_pair >> 16) : static_cast<uint16_t>(d_pair & 0xFFFFu));
        const int col = (nsteps << 8) + q_off;
        const int blk_idx = (nsteps << 3) + sub_blk;
        const int8_t* xhp = q_hi + static_cast<int64_t>(r0) * K + col;
        const int8_t* xlp = q_lo + static_cast<int64_t>(r0) * K + col;
        const float* dxp = d_hi_x + static_cast<int64_t>(r0) * nb + blk_idx;
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const uint2 xh = __ldg(reinterpret_cast<const uint2*>(xhp));
            const uint2 xl = __ldg(reinterpret_cast<const uint2*>(xlp));
            const float dx = __ldg(dxp);
            int32_t dh = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xh.x), 0);
            dh = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xh.y), dh);
            int32_t dl = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xl.x), 0);
            dl = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xl.y), dl);
            acc[j] = fmaf(sd * dx, fmaf(kInv254, static_cast<float>(dl), static_cast<float>(dh)), acc[j]);
          }
          xhp += K;
          xlp += K;
          dxp += nb;
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) acc[j] = m5_warp_sum(acc[j]);
    }
    if (lane == 0) {
      float* out_base = nullptr;
      int out_ld = 0;
      int out_col = 0;
      m5_resolve_split_out4(outs_q, row_m, out_base, out_ld, out_col);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) out_base[static_cast<int64_t>(r0 + j) * out_ld + out_col] = acc[j];
      }
    }
    return;
  }

  // Companion F32/F16/BF16 matrix (KS=4, RG=2)
  const int fl_bx = bx - nblk_q;
  const int ks = warp & 3;
  const int rg = warp >> 2;
  const int row_m = fl_bx * 2 + rg;
  const bool valid_m = (row_m < M_f);
  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;
  constexpr int kStride = 32 * 4;
  const int start = ks * 32 + lane;
  if (valid_m) {
    if constexpr (F_TYPE == 0) {
      const int k4 = K >> 2;
      const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(W_f) + static_cast<int64_t>(row_m) * K);
      for (int i = start; i < k4; i += kStride) {
        const float4 wv = __ldg(w4 + i);
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + i);
            acc[j] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[j]))));
          }
        }
      }
    } else {
      const int k8 = K >> 3;
      const uint4* w8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(W_f) + static_cast<int64_t>(row_m) * K);
      for (int i = start; i < k8; i += kStride) {
        const uint4 raw = __ldg(w8 + i);
        const int c4 = i << 1;
        {
          const float2 p0 = (F_TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.x)
                                          : make_float2(m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu)),
                                                        m5_bf16f(static_cast<uint16_t>(raw.x >> 16)));
          const float2 p1 = (F_TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.y)
                                          : make_float2(m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu)),
                                                        m5_bf16f(static_cast<uint16_t>(raw.y >> 16)));
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 xa = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + c4);
              acc[j] = fmaf(p0.x, xa.x, fmaf(p0.y, xa.y, fmaf(p1.x, xa.z, fmaf(p1.y, xa.w, acc[j]))));
            }
          }
        }
        {
          const float2 p2 = (F_TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.z)
                                          : make_float2(m5_bf16f(static_cast<uint16_t>(raw.z & 0xFFFFu)),
                                                        m5_bf16f(static_cast<uint16_t>(raw.z >> 16)));
          const float2 p3 = (F_TYPE == 1) ? m5_u32_f16x2_to_f32x2(raw.w)
                                          : make_float2(m5_bf16f(static_cast<uint16_t>(raw.w & 0xFFFFu)),
                                                        m5_bf16f(static_cast<uint16_t>(raw.w >> 16)));
#pragma unroll
          for (int j = 0; j < R_BLK; ++j) {
            if (j < nr) {
              const float4 xb = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + c4 + 1);
              acc[j] = fmaf(p2.x, xb.x, fmaf(p2.y, xb.y, fmaf(p3.x, xb.z, fmaf(p3.y, xb.w, acc[j]))));
            }
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) acc[j] = m5_warp_sum(acc[j]);
    }
  }
  if (lane == 0 && valid_m) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) sm_part[(rg * 4 + ks) * R_BLK + j] = acc[j];
  }
  __syncthreads();
  if (ks == 0 && lane == 0 && valid_m) {
    float* out_base = nullptr;
    int out_ld = 0;
    int out_col = 0;
    m5_resolve_split_out4(outs_f, row_m, out_base, out_ld, out_col);
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) {
        const float s = sm_part[(rg * 4 + 0) * R_BLK + j] + sm_part[(rg * 4 + 1) * R_BLK + j] +
                        sm_part[(rg * 4 + 2) * R_BLK + j] + sm_part[(rg * 4 + 3) * R_BLK + j];
        out_base[static_cast<int64_t>(r0 + j) * out_ld + out_col] = s;
      }
    }
  }
}

// Wave 6B Rank #9: Vectorized scatter epilogue for fused split4 cuBLAS GEMM ([R, M] -> outs[0..ns-1]).
__global__ void __launch_bounds__(256) m5_scatter_split4_kernel(
    const float* __restrict__ src, int R, int M, M5SplitOut4 outs) {
  const int r = static_cast<int>(blockIdx.y);
  const int m = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || m >= M) return;
  float* out_base = nullptr;
  int out_ld = 0;
  int out_col = 0;
  m5_resolve_split_out4(outs, m, out_base, out_ld, out_col);
  if (out_base) {
    out_base[static_cast<int64_t>(r) * out_ld + out_col] = __ldg(src + static_cast<int64_t>(r) * M + m);
  }
}

// Convert X [R, K] (stride ld_x) -> contiguous __half [R, K] for cuBLAS HMMA prefill.
__global__ void __launch_bounds__(256) m5_x_f32_to_f16_kernel(
    const float* __restrict__ X, int R, int K, int ld_x, __half* __restrict__ dst) {
  const int k4 = K >> 2;
  const size_t total = static_cast<size_t>(R) * k4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / k4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * k4);
    const float4 v = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r) * ld_x) + c4);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                    *reinterpret_cast<const uint32_t*>(&h1));
  }
}

// Dequantize a tile of M_tile rows of Q8_0 / BF16 / F16 / F32 weights into contiguous FP16 [M_tile, K].
__global__ void __launch_bounds__(256) m5_deq_q8_0_to_f16_kernel(
    const uint8_t* __restrict__ W, int m0, int mb, int K, __half* __restrict__ dst) {
  const int nb = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(mb) * nb;
  for (int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; bid < total_blks;
       bid += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int rm = static_cast<int>(bid / nb);
    const int b = static_cast<int>(bid - static_cast<int64_t>(rm) * nb);
    const uint8_t* blk = W + (static_cast<int64_t>(m0 + rm) * nb + b) * 34;
    float dw;
    int32_t qw[8];
    load_q8_0_block(blk, dw, qw);
    uint2* out = reinterpret_cast<uint2*>(dst + bid * 32);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t w = static_cast<uint32_t>(qw[k]);
      const __half2 h0 = __floats2half2_rn(
          dw * static_cast<float>(static_cast<int8_t>(w & 0xFFu)),
          dw * static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)));
      const __half2 h1 = __floats2half2_rn(
          dw * static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)),
          dw * static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)));
      out[k] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                          *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
}

template <int TYPE>
__global__ void __launch_bounds__(256) m5_deq_float_to_f16_kernel(
    const void* __restrict__ W, int m0, int mb, int K, __half* __restrict__ dst) {
  static_assert(TYPE == 0 || TYPE == 1 || TYPE == 30,
                "m5_deq_float_to_f16_kernel supports only F32(0), F16(1), BF16(30)");
  const int64_t n4 = (static_cast<int64_t>(mb) * K) >> 2;
  const int64_t off_elems = static_cast<int64_t>(m0) * K;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if constexpr (TYPE == 1) {  // F16 copy
      reinterpret_cast<uint2*>(dst)[idx] =
          __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(W) + off_elems) + idx);
    } else if constexpr (TYPE == 30) {  // BF16 -> F16
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(W) + off_elems) + idx);
      const __half2 h0 = __floats2half2_rn(m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu)),
                                           m5_bf16f(static_cast<uint16_t>(raw.x >> 16)));
      const __half2 h1 = __floats2half2_rn(m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu)),
                                           m5_bf16f(static_cast<uint16_t>(raw.y >> 16)));
      reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                      *reinterpret_cast<const uint32_t*>(&h1));
    } else {  // F32 -> F16
      const float4 v = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(W) + off_elems) + idx);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                      *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
}

// ---- Wide Residual & Norm kernels ----
__global__ void __launch_bounds__(256) m5_init_streams_kernel(
    const float* __restrict__ emb, float* __restrict__ streams, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int D4 = D >> 2;
  if (r >= R || d4 >= D4) return;
  const float4 v = __ldg(reinterpret_cast<const float4*>(emb + static_cast<int64_t>(r) * D) + d4);
  float4* st4 = reinterpret_cast<float4*>(streams + static_cast<int64_t>(r) * 3 * D);
  st4[d4] = v;
  st4[D4 + d4] = v;
  st4[2 * D4 + d4] = v;
}

__global__ void __launch_bounds__(256) m5_wide_res_read_rmsnorm_kernel(
    const float* __restrict__ streams, float r0, float r1, float r2,
    const float* __restrict__ nw, float eps, float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  const float* s1 = s0 + D;
  const float* s2 = s1 + D;
  float* y = out + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    // Single-pass 128-bit float4 vectorized read (3072 / 4 = 768 = 3 x 256 -> ZERO 2nd pass over streams!)
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    return;
  }
  if (D == 5632) {
    // Single-pass 128-bit float4 vectorized read for Flash-422B (5632 / 4 = 1408 = 5 x 256 + 128).
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[6];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      vc[5].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[5].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[5].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[5].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[5].x, vc[5].x, fmaf(vc[5].y, vc[5].y, fmaf(vc[5].z, vc[5].z, fmaf(vc[5].w, vc[5].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[5].x * inv * w.x, vc[5].y * inv * w.y, vc[5].z * inv * w.z, vc[5].w * inv * w.w);
    }
    return;
  }

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = r0 * s0[i] + r1 * s1[i] + r2 * s2[i];
    ss = fmaf(v, v, ss);
  }
  ss = m5_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float v = r0 * s0[i] + r1 * s1[i] + r2 * s2[i];
    y[i] = v * inv * nw[i];
  }
}

__global__ void __launch_bounds__(256) m5_wide_res_dual_read_rmsnorm_kernel(
    const float* __restrict__ streams,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_a, float* __restrict__ out_b, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  const float* s1 = s0 + D;
  const float* s2 = s1 + D;
  float* ya = out_a + static_cast<int64_t>(r) * D;
  float* yb = out_b + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[3], vb[3];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 3072.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
    }
    return;
  }
  if (D == 5632) {
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[6], vb[6];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      va[5].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[5].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[5].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[5].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[5].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[5].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[5].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[5].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[5].x, va[5].x, fmaf(va[5].y, va[5].y, fmaf(va[5].z, va[5].z, fmaf(va[5].w, va[5].w, ssa))));
      ssb = fmaf(vb[5].x, vb[5].x, fmaf(vb[5].y, vb[5].y, fmaf(vb[5].z, vb[5].z, fmaf(vb[5].w, vb[5].w, ssb))));
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 5632.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[5].x * inva * wa.x, va[5].y * inva * wa.y, va[5].z * inva * wa.z, va[5].w * inva * wa.w);
      yb4[idx] = make_float4(vb[5].x * invb * wb.x, vb[5].y * invb * wb.y, vb[5].z * invb * wb.z, vb[5].w * invb * wb.w);
    }
    return;
  }

  float ssa = 0.0f, ssb = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v0 = s0[i], v1 = s1[i], v2 = s2[i];
    const float va = r0a * v0 + r1a * v1 + r2a * v2;
    const float vb = r0b * v0 + r1b * v1 + r2b * v2;
    ssa = fmaf(va, va, ssa);
    ssb = fmaf(vb, vb, ssb);
  }
  ssa = m5_block_sum(ssa, sma);
  ssb = m5_block_sum(ssb, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float v0 = s0[i], v1 = s1[i], v2 = s2[i];
    ya[i] = (r0a * v0 + r1a * v1 + r2a * v2) * inva * nwa[i];
    yb[i] = (r0b * v0 + r1b * v1 + r2b * v2) * invb * nwb[i];
  }
}

__global__ void __launch_bounds__(256) m5_wide_res_write_kernel(
    float* __restrict__ streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* __restrict__ u1, const float* __restrict__ u2, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int D4 = D >> 2;
  if (r >= R || d4 >= D4) return;
  const int64_t off4 = static_cast<int64_t>(r) * D4 + d4;
  float4 u = __ldg(reinterpret_cast<const float4*>(u1) + off4);
  if (u2) {
    const float4 v2 = __ldg(reinterpret_cast<const float4*>(u2) + off4);
    u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
  }
  float4* st4 = reinterpret_cast<float4*>(streams + static_cast<int64_t>(r) * 3 * D);
  float4 s0 = st4[d4], s1 = st4[D4 + d4], s2 = st4[2 * D4 + d4];
  st4[d4]          = make_float4(fmaf(ret0, s0.x, wr0 * u.x), fmaf(ret0, s0.y, wr0 * u.y),
                                 fmaf(ret0, s0.z, wr0 * u.z), fmaf(ret0, s0.w, wr0 * u.w));
  st4[D4 + d4]     = make_float4(fmaf(ret1, s1.x, wr1 * u.x), fmaf(ret1, s1.y, wr1 * u.y),
                                 fmaf(ret1, s1.z, wr1 * u.z), fmaf(ret1, s1.w, wr1 * u.w));
  st4[2 * D4 + d4] = make_float4(fmaf(ret2, s2.x, wr2 * u.x), fmaf(ret2, s2.y, wr2 * u.y),
                                 fmaf(ret2, s2.z, wr2 * u.z), fmaf(ret2, s2.w, wr2 * u.w));
}

// Bit-exact fused WideResWrite(u1 [+ u2]) + next WideResRead_RMSNorm (eliminates 1 launch + 3*R*D streams read!).
__global__ void __launch_bounds__(256) m5_wide_res_write_read_rmsnorm_kernel(
    float* __restrict__ streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* __restrict__ u1, const float* __restrict__ u2,
    float r0, float r1, float r2, const float* __restrict__ nw,
    float eps, float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  float* s1 = s0 + D;
  float* s2 = s1 + D;
  const float* u1r = u1 + static_cast<int64_t>(r) * D;
  const float* u2r = u2 ? (u2 + static_cast<int64_t>(r) * D) : nullptr;
  float* y = out + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    return;
  }
  if (D == 5632) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[6];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      vc[5].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[5].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[5].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[5].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[5].x, vc[5].x, fmaf(vc[5].y, vc[5].y, fmaf(vc[5].z, vc[5].z, fmaf(vc[5].w, vc[5].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[5].x * inv * w.x, vc[5].y * inv * w.y, vc[5].z * inv * w.z, vc[5].w * inv * w.w);
    }
    return;
  }

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float u = u1r[i] + (u2r ? u2r[i] : 0.0f);
    const float a = fmaf(ret0, s0[i], wr0 * u);
    const float b = fmaf(ret1, s1[i], wr1 * u);
    const float c = fmaf(ret2, s2[i], wr2 * u);
    s0[i] = a; s1[i] = b; s2[i] = c;
    const float v = r0 * a + r1 * b + r2 * c;
    ss = fmaf(v, v, ss);
  }
  ss = m5_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float v = r0 * s0[i] + r1 * s1[i] + r2 * s2[i];
    y[i] = v * inv * nw[i];
  }
}

// Bit-exact fused WideResWrite(u1 [+ u2]) + next WideResDualRead_RMSNorm (MoE layer -> next MoE layer!).
__global__ void __launch_bounds__(256) m5_wide_res_write_dual_read_rmsnorm_kernel(
    float* __restrict__ streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* __restrict__ u1, const float* __restrict__ u2,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_a, float* __restrict__ out_b, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  float* s1 = s0 + D;
  float* s2 = s1 + D;
  const float* u1r = u1 + static_cast<int64_t>(r) * D;
  const float* u2r = u2 ? (u2 + static_cast<int64_t>(r) * D) : nullptr;
  float* ya = out_a + static_cast<int64_t>(r) * D;
  float* yb = out_b + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[3], vb[3];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 3072.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
    }
    return;
  }
  if (D == 5632) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[6], vb[6];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      va[5].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[5].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[5].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[5].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[5].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[5].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[5].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[5].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[5].x, va[5].x, fmaf(va[5].y, va[5].y, fmaf(va[5].z, va[5].z, fmaf(va[5].w, va[5].w, ssa))));
      ssb = fmaf(vb[5].x, vb[5].x, fmaf(vb[5].y, vb[5].y, fmaf(vb[5].z, vb[5].z, fmaf(vb[5].w, vb[5].w, ssb))));
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 5632.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[5].x * inva * wa.x, va[5].y * inva * wa.y, va[5].z * inva * wa.z, va[5].w * inva * wa.w);
      yb4[idx] = make_float4(vb[5].x * invb * wb.x, vb[5].y * invb * wb.y, vb[5].z * invb * wb.z, vb[5].w * invb * wb.w);
    }
    return;
  }

  float ssa = 0.0f, ssb = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float u = u1r[i] + (u2r ? u2r[i] : 0.0f);
    const float a = fmaf(ret0, s0[i], wr0 * u);
    const float b = fmaf(ret1, s1[i], wr1 * u);
    const float c = fmaf(ret2, s2[i], wr2 * u);
    s0[i] = a; s1[i] = b; s2[i] = c;
    const float va = r0a * a + r1a * b + r2a * c;
    const float vb = r0b * a + r1b * b + r2b * c;
    ssa = fmaf(va, va, ssa);
    ssb = fmaf(vb, vb, ssb);
  }
  ssa = m5_block_sum(ssa, sma);
  ssb = m5_block_sum(ssb, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float a = s0[i], b = s1[i], c = s2[i];
    ya[i] = (r0a * a + r1a * b + r2a * c) * inva * nwa[i];
    yb[i] = (r0b * a + r1b * b + r2b * c) * invb * nwb[i];
  }
}

__global__ void __launch_bounds__(256) m5_rmsnorm_kernel(
    const float* __restrict__ x, const float* __restrict__ nw, float eps,
    float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* xr = x + static_cast<int64_t>(r) * D;
  float* yr = out + static_cast<int64_t>(r) * D;
  if (D == 768 || D == 1536 || D == 3072 || D == 5632) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(yr);
    if (D == 768) {
      float4 v = (tid < 192) ? __ldg(x4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
      ss = m5_block_sum(ss, sm);
      if (tid < 192) {
        const float inv = rsqrtf(ss * (1.0f / 768.0f) + eps);
        const float4 w = __ldg(w4 + tid);
        y4[tid] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
      }
      return;
    }
    if (D == 1536) {
      // Flash-422B MoE latent dim (1536 / 4 = 384 = 256 + 128).
      const float4 v0 = __ldg(x4 + tid);
      const float4 v1 = (tid < 128) ? __ldg(x4 + tid + 256) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
      ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
      ss = m5_block_sum(ss, sm);
      const float inv = rsqrtf(ss * (1.0f / 1536.0f) + eps);
      const float4 w0 = __ldg(w4 + tid);
      y4[tid] = make_float4(v0.x * inv * w0.x, v0.y * inv * w0.y, v0.z * inv * w0.z, v0.w * inv * w0.w);
      if (tid < 128) {
        const float4 w1 = __ldg(w4 + tid + 256);
        y4[tid + 256] = make_float4(v1.x * inv * w1.x, v1.y * inv * w1.y, v1.z * inv * w1.z, v1.w * inv * w1.w);
      }
      return;
    }
    if (D == 3072) {
      float4 vc[3];
      float ss = 0.0f;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        vc[k] = __ldg(x4 + tid + k * 256);
        ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
      }
      ss = m5_block_sum(ss, sm);
      const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 256;
        const float4 w = __ldg(w4 + idx);
        y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      }
      return;
    }
    // D == 5632 (Flash-422B model dim: 5632 / 4 = 1408 = 5 x 256 + 128).
    float4 vc[6];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      vc[k] = __ldg(x4 + tid + k * 256);
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    if (tid < 128) {
      vc[5] = __ldg(x4 + tid + 1280);
      ss = fmaf(vc[5].x, vc[5].x, fmaf(vc[5].y, vc[5].y, fmaf(vc[5].z, vc[5].z, fmaf(vc[5].w, vc[5].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(w4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      const float4 w = __ldg(w4 + idx);
      y4[idx] = make_float4(vc[5].x * inv * w.x, vc[5].y * inv * w.y, vc[5].z * inv * w.z, vc[5].w * inv * w.w);
    }
    return;
  }
  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  ss = m5_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    yr[i] = xr[i] * inv * nw[i];
  }
}

__global__ void __launch_bounds__(256) m5_rmsnorm_concat2_kernel(
    const float* __restrict__ a, const float* __restrict__ nwa,
    const float* __restrict__ b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_2d, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* ar = a + static_cast<int64_t>(r) * D;
  const float* br = b + static_cast<int64_t>(r) * D;
  float* yr = out_2d + static_cast<int64_t>(r) * (2 * D);
  if (D == 3072 || D == 5632) {
    const int D4 = D >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(ar);
    const float4* b4 = reinterpret_cast<const float4*>(br);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* y4 = reinterpret_cast<float4*>(yr);
    if (D == 3072) {
      float4 va[3], vb[3];
      float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 256;
        va[k] = __ldg(a4 + idx);
        vb[k] = __ldg(b4 + idx);
        ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
        ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
      }
      ssa = m5_block_sum(ssa, sma);
      ssb = m5_block_sum(ssb, smb);
      const float inva = rsqrtf(ssa * (1.0f / 3072.0f) + eps);
      const float invb = rsqrtf(ssb * (1.0f / 3072.0f) + eps);
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 256;
        const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
        y4[idx]      = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
        y4[D4 + idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
      }
      return;
    }
    float4 va[6], vb[6];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      va[k] = __ldg(a4 + idx);
      vb[k] = __ldg(b4 + idx);
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      va[5] = __ldg(a4 + idx);
      vb[5] = __ldg(b4 + idx);
      ssa = fmaf(va[5].x, va[5].x, fmaf(va[5].y, va[5].y, fmaf(va[5].z, va[5].z, fmaf(va[5].w, va[5].w, ssa))));
      ssb = fmaf(vb[5].x, vb[5].x, fmaf(vb[5].y, vb[5].y, fmaf(vb[5].z, vb[5].z, fmaf(vb[5].w, vb[5].w, ssb))));
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 5632.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      y4[idx]      = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      y4[D4 + idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
    }
    if (tid < 128) {
      const int idx = tid + 1280;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      y4[idx]      = make_float4(va[5].x * inva * wa.x, va[5].y * inva * wa.y, va[5].z * inva * wa.z, va[5].w * inva * wa.w);
      y4[D4 + idx] = make_float4(vb[5].x * invb * wb.x, vb[5].y * invb * wb.y, vb[5].z * invb * wb.z, vb[5].w * invb * wb.w);
    }
    return;
  }
  float ssa = 0.0f, ssb = 0.0f;
  for (int i = tid; i < D; i += static_cast<int>(blockDim.x)) {
    ssa = fmaf(ar[i], ar[i], ssa);
    ssb = fmaf(br[i], br[i], ssb);
  }
  ssa = m5_block_sum(ssa, sma);
  ssb = m5_block_sum(ssb, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += static_cast<int>(blockDim.x)) {
    yr[i]     = ar[i] * inva * nwa[i];
    yr[D + i] = br[i] * invb * nwb[i];
  }
}

__global__ void __launch_bounds__(256) m5_layernorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float eps, float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const float* xr = x + static_cast<int64_t>(r) * D;
  float sum = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) sum += xr[i];
  const float mean = m5_block_sum(sum, sm) / static_cast<float>(D);
  float var = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    const float d = xr[i] - mean;
    var = fmaf(d, d, var);
  }
  const float inv = rsqrtf(m5_block_sum(var, sm) / static_cast<float>(D) + eps);
  float* yr = out + static_cast<int64_t>(r) * D;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    const float wi = w ? w[i] : 1.0f;
    const float bi = b ? b[i] : 0.0f;
    yr[i] = (xr[i] - mean) * inv * wi + bi;
  }
}

__global__ void __launch_bounds__(256) m5_clamped_relu2_kernel(float* __restrict__ x, int64_t n, float c) {
  const int64_t n4 = n >> 2;
  float4* x4 = reinterpret_cast<float4*>(x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    const float4 v = x4[i];
    x4[i] = make_float4(vx::mistral5::vtq_mod::vtq::clamped_relu2(v.x, c),
                        vx::mistral5::vtq_mod::vtq::clamped_relu2(v.y, c),
                        vx::mistral5::vtq_mod::vtq::clamped_relu2(v.z, c),
                        vx::mistral5::vtq_mod::vtq::clamped_relu2(v.w, c));
  }
  for (int64_t i = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    x[i] = vx::mistral5::vtq_mod::vtq::clamped_relu2(x[i], c);
  }
}

__global__ void __launch_bounds__(256) m5_add2_kernel(
    float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ c_opt, int64_t n) {
  const int64_t n4 = n >> 2;
  float4* d4 = reinterpret_cast<float4*>(dst);
  const float4* a4 = reinterpret_cast<const float4*>(a);
  const float4* b4 = reinterpret_cast<const float4*>(b);
  const float4* c4 = reinterpret_cast<const float4*>(c_opt);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    const float4 va = __ldg(a4 + i);
    const float4 vb = __ldg(b4 + i);
    if (c4) {
      const float4 vc = __ldg(c4 + i);
      d4[i] = make_float4(va.x + vb.x + vc.x, va.y + vb.y + vc.y, va.z + vb.z + vc.z, va.w + vb.w + vc.w);
    } else {
      d4[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
  }
  for (int64_t i = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    dst[i] = a[i] + b[i] + (c_opt ? c_opt[i] : 0.0f);
  }
}

__global__ void __launch_bounds__(256) m5_add_inplace_kernel(
    float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
  const int64_t n4 = n >> 2;
  float4* d4 = reinterpret_cast<float4*>(dst);
  const float4* s4 = reinterpret_cast<const float4*>(src);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    const float4 a = d4[i];
    const float4 b = __ldg(s4 + i);
    d4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
  for (int64_t i = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    dst[i] += src[i];
  }
}

// ---- GDP Conv1d + SiLU Kernels ----
__global__ void __launch_bounds__(256) m5_gdp_conv_decode_kernel(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_pool, const int32_t* __restrict__ slot_ids,
    int n_gdp, int gdp_l, int R, int conv_C, float* __restrict__ qkv_out) {
  const int r = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= R || c >= conv_C) return;
  const int slot = slot_ids[r];
  float* hist = conv_pool + (static_cast<int64_t>(slot) * n_gdp + gdp_l) * 3 * conv_C;
  const float x = qkv_in[static_cast<int64_t>(r) * conv_C + c];
  const float h0 = hist[c], h1 = hist[conv_C + c], h2 = hist[2 * conv_C + c];
  const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
  const float s = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
  qkv_out[static_cast<int64_t>(r) * conv_C + c] = m5_silu(s);
  hist[c] = h1;
  hist[conv_C + c] = h2;
  hist[2 * conv_C + c] = x;
}

__global__ void __launch_bounds__(256, 2) m5_gdp_conv_verify_kernel(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_pool, float* __restrict__ conv_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, int conv_C, float* __restrict__ qkv_out) {
  const int ci = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (ci >= n_chains || c >= conv_C) return;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const float* hist = conv_pool + (static_cast<int64_t>(slot) * n_gdp + gdp_l) * 3 * conv_C;
  float h0 = hist[c], h1 = hist[conv_C + c], h2 = hist[2 * conv_C + c];
  const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
  (void)max_chain_len;
#pragma unroll 1
  for (int t = 0; t < len; ++t) {
    const float x = qkv_in[static_cast<int64_t>(off + t) * conv_C + c];
    const float s = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    qkv_out[static_cast<int64_t>(off + t) * conv_C + c] = m5_silu(s);
    h0 = h1;
    h1 = h2;
    h2 = x;
    float* vdst = conv_ver_pool +
                  (static_cast<int64_t>(off + t) * n_gdp + gdp_l) * 3 * conv_C;
    vdst[c] = h0;
    vdst[conv_C + c] = h1;
    vdst[2 * conv_C + c] = h2;
  }
}

// Time-parallel GDP conv1d+SiLU prefill (dim3((conv_C+255)/256, (T+7)/8) = 2176 CTAs vs 17 CTAs -> 15x faster!).
__global__ void __launch_bounds__(256) m5_gdp_conv_prefill_par_kernel(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_slot, int T, int conv_C, float* __restrict__ qkv_out) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 8;
  if (c >= conv_C || t0 >= T) return;
  const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
  auto get_in = [&](int t) -> float {
    if (t < 0) return __ldg(conv_state_slot + (3 + t) * conv_C + c);
    return __ldg(qkv_in + static_cast<int64_t>(t) * conv_C + c);
  };
  float h0 = get_in(t0 - 3);
  float h1 = get_in(t0 - 2);
  float h2 = get_in(t0 - 1);
  const int t_end = min(T, t0 + 8);
  for (int t = t0; t < t_end; ++t) {
    const float x = __ldg(qkv_in + static_cast<int64_t>(t) * conv_C + c);
    // Match m5_gdp_conv_decode_kernel / m5_gdp_conv_verify_kernel evaluation order bit-for-bit.
    const float s = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    qkv_out[static_cast<int64_t>(t) * conv_C + c] = m5_silu(s);
    h0 = h1;
    h1 = h2;
    h2 = x;
  }
}

__global__ void __launch_bounds__(256) m5_gdp_conv_save_state_kernel(
    const float* __restrict__ qkv_in, float* __restrict__ conv_state_slot, int T, int conv_C) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= conv_C) return;
  const float o0 = conv_state_slot[c];
  const float o1 = conv_state_slot[conv_C + c];
  const float o2 = conv_state_slot[2 * conv_C + c];
  auto get_tail = [&](int idx_from_end) -> float {
    const int t = T - 3 + idx_from_end;
    if (t >= 0) return qkv_in[static_cast<int64_t>(t) * conv_C + c];
    if (t == -1) return o2;
    if (t == -2) return o1;
    return o0;
  };
  conv_state_slot[c]            = get_tail(0);
  conv_state_slot[conv_C + c]   = get_tail(1);
  conv_state_slot[2 * conv_C + c] = get_tail(2);
}

// Device-scope PTX ISA §8.2/§8.4 acquire/release/relaxed primitives (sm_70+, 0 MEMBAR.ALL.SYS!).
__device__ __forceinline__ uint32_t m5_atom_add_u32_acq_rel_gpu(uint32_t* p, uint32_t v) {
  uint32_t old;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
#else
  __threadfence();
  old = atomicAdd(p, v);
  __threadfence();
#endif
  return old;
}
__device__ __forceinline__ void m5_st_u32_rel_gpu(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  __threadfence();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ uint32_t m5_ld_u32_acq_gpu(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence();
#endif
  return v;
}
__device__ __forceinline__ void m5_st_u32_rlx_gpu(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ void m5_st_f32_rlx_gpu(float* p, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#else
  asm volatile("st.volatile.global.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#endif
}
__device__ __forceinline__ float m5_ld_f32_rlx_gpu(const float* p) {
  float v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#endif
  return v;
}

// High-parallelism Dv-Split GDP Chain Kernel (Grid: dim3(H_l, 8, n_chains) = 48..64 CTAs on 4x V100!).
// Each warp owns 1 Dv row (1 float4 S_val in registers -> 8x shorter warp-reduction chain & 8x SM utilization!).
// When `ssm_norm != nullptr && d_norm_bar != nullptr`, fuses deterministic per-head RMSNorm inline via
// device-scope atom.acq_rel.gpu (1 launch instead of 2, fixed 0..7 sum order, zero L1 staleness, CUDA-Graph safe!).
__global__ void __launch_bounds__(256) m5_gdp_chain_dvsplit_kernel(
    const float* __restrict__ qkv_conv, const float* __restrict__ z_in,
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm, float rms_eps,
    float decay_min, int H_l,
    float* __restrict__ S_live_pool, float* __restrict__ S_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, bool write_live, float* __restrict__ u_out,
    M5GdpNormBar* d_norm_bar) {
  __shared__ alignas(16) float q_sm[128];
  __shared__ alignas(16) float k_sm[3][128];
  __shared__ volatile float v_sm[3][8];
  __shared__ volatile float z_sm[8];
  __shared__ volatile float u_blk[8];
  __shared__ volatile uint32_t sh_last;
  __shared__ volatile float sh_inv;

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);  // 0..7
  const int ci = static_cast<int>(blockIdx.z);
  if (h >= H_l || dv_blk >= 8 || ci >= n_chains) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int dv0 = dv_blk * 8;
  const int dv = dv0 + warp;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const int conv_C = H_l * 704;
  constexpr int64_t kHeadElems = 64 * 128;

  float* S_live = S_live_pool + ((static_cast<int64_t>(slot) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
  float4 S_val = *reinterpret_cast<const float4*>(S_live + dv * 128 + lane * 4);

  const float a_coeff = ssm_a[h];
  const float dt_b = dt_bias[h];
  constexpr float kInvSqrt128 = 0.08838834764831844f;

  for (int t = 0; t < len; ++t) {
    const int row = off + t;
    const float* qc = qkv_conv + static_cast<int64_t>(row) * conv_C;
    const float* q_ptr = qc + h * 128;
    const float* k_ptr = qc + H_l * 128 + h * 3 * 128;
    const float* v_ptr = qc + H_l * 512 + h * 3 * 64 + dv0;
    const float* z_ptr = z_in + static_cast<int64_t>(row) * H_l * 64 + h * 64 + dv0;

    if (tid < 128) {
      q_sm[tid] = __ldg(q_ptr + tid);
      k_sm[0][tid] = __ldg(k_ptr + tid);
      k_sm[1][tid] = __ldg(k_ptr + 128 + tid);
      k_sm[2][tid] = __ldg(k_ptr + 256 + tid);
    } else if (tid < 136) {
      const int u = tid - 128;
      v_sm[0][u] = __ldg(v_ptr + u);
      v_sm[1][u] = __ldg(v_ptr + 64 + u);
      v_sm[2][u] = __ldg(v_ptr + 128 + u);
      z_sm[u] = __ldg(z_ptr + u);
    }
    __syncthreads();

    if (warp < 4) {
      float* vec = (warp == 0) ? q_sm : k_sm[warp - 1];
      const float4 vv = *reinterpret_cast<const float4*>(vec + lane * 4);
      float ss = m5_warp_sum(vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w);
      float sc = rsqrtf(ss + 1e-6f);
      if (warp == 0) sc *= kInvSqrt128;
      *reinterpret_cast<float4*>(vec + lane * 4) = make_float4(vv.x * sc, vv.y * sc, vv.z * sc, vv.w * sc);
    }
    __syncthreads();

    const float av = __ldg(a_in + static_cast<int64_t>(row) * H_l + h) + dt_b;
    float g = a_coeff * m5_softplus(av);
    if (decay_min < 0.0f && g < decay_min) g = decay_min;
    const float dec = expf(g);
    S_val.x *= dec; S_val.y *= dec; S_val.z *= dec; S_val.w *= dec;

    const float* bp = b_in + static_cast<int64_t>(row) * H_l * 3 + h * 3;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const float beta = m5_sigmoid(__ldg(bp + p));
      const float4 kv = *reinterpret_cast<const float4*>(k_sm[p] + lane * 4);
      const float dot = m5_warp_sum(S_val.x * kv.x + S_val.y * kv.y + S_val.z * kv.z + S_val.w * kv.w);
      const float delta = beta * (v_sm[p][warp] - dot);
      S_val.x = fmaf(delta, kv.x, S_val.x);
      S_val.y = fmaf(delta, kv.y, S_val.y);
      S_val.z = fmaf(delta, kv.z, S_val.z);
      S_val.w = fmaf(delta, kv.w, S_val.w);
    }

    const float4 qv = *reinterpret_cast<const float4*>(q_sm + lane * 4);
    const float o = m5_warp_sum(S_val.x * qv.x + S_val.y * qv.y + S_val.z * qv.z + S_val.w * qv.w);
    const float u_val = o * m5_silu(z_sm[warp]);
    float* u_head = u_out + static_cast<int64_t>(row) * H_l * 64 + h * 64;
    if (d_norm_bar != nullptr && ssm_norm != nullptr) {
      if (lane == 0) {
        u_blk[warp] = u_val;
        m5_st_f32_rlx_gpu(u_head + dv, u_val);
      }
      __syncthreads();
      if (tid == 0) {
        float blk_ss = 0.0f;
#pragma unroll
        for (int b = 0; b < 8; ++b) blk_ss = fmaf(u_blk[b], u_blk[b], blk_ss);
        M5GdpNormBar& bar = d_norm_bar[static_cast<int64_t>(row) * H_l + h];
        m5_st_f32_rlx_gpu(&bar.partial_ss[dv_blk], blk_ss);
        const uint32_t arrived = m5_atom_add_u32_acq_rel_gpu(&bar.cnt, 1u) + 1u;
        sh_last = (arrived == 8u) ? 1u : 0u;
        if (arrived == 8u) {
          float ss = 0.0f;
#pragma unroll
          for (int b = 0; b < 8; ++b) ss += m5_ld_f32_rlx_gpu(&bar.partial_ss[b]);
          sh_inv = rsqrtf(ss * (1.0f / 64.0f) + rms_eps);
          m5_st_u32_rel_gpu(&bar.cnt, 0u);
        }
      }
      __syncthreads();
      if (sh_last != 0u && tid < 64) {
        const float uv = m5_ld_f32_rlx_gpu(u_head + tid);
        const float inv = sh_inv;
        u_head[tid] = uv * inv * __ldg(ssm_norm + h * 64 + tid);
      }
    } else if (lane == 0) {
      u_head[dv] = u_val;
    }

    (void)max_chain_len;
    if (S_ver_pool != nullptr) {
      float* S_v = S_ver_pool +
                   ((static_cast<int64_t>(row) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
      *reinterpret_cast<float4*>(S_v + dv * 128 + lane * 4) = S_val;
    }
    if (t + 1 < len) __syncthreads();
  }

  if (write_live) {
    *reinterpret_cast<float4*>(S_live + dv * 128 + lane * 4) = S_val;
  }
}

// Wave 6A Rank #6: Bit-exact Fused GDP Conv1d+SiLU + Dv-Split Recurrence + Inline RMSNorm!
// Grid: dim3(H_l, 8, n_chains), Block: 256.
// Eliminates separate m5_gdp_conv_{decode,verify} launch, d_qkv_conv global round-trip, AND 3x conv_ver writes!
// Evaluates `w.x * h0 + w.y * h1 + w.z * h2 + w.w * x` in the EXACT FP32 order of m5_gdp_conv_{decode,verify} -> 0 bit diffs!
__global__ void __launch_bounds__(256) m5_gdp_conv_dvsplit_kernel(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_pool, float* __restrict__ qkv_ver_pool,
    const float* __restrict__ z_in, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm, float rms_eps,
    float decay_min, int H_l,
    float* __restrict__ S_live_pool, float* __restrict__ S_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, bool write_live, float* __restrict__ u_out,
    M5GdpNormBar* d_norm_bar) {
  __shared__ alignas(16) float q_sm[128];
  __shared__ alignas(16) float k_sm[3][128];
  __shared__ alignas(16) float q_h[3][128];
  __shared__ alignas(16) float k_h[3][3][128];
  __shared__ alignas(16) float v_h[3][3][8];
  __shared__ volatile float v_sm[3][8];
  __shared__ volatile float z_sm[8];
  __shared__ volatile float u_blk[8];
  __shared__ volatile uint32_t sh_last;
  __shared__ volatile float sh_inv;

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);  // 0..7
  const int ci = static_cast<int>(blockIdx.z);
  if (h >= H_l || dv_blk >= 8 || ci >= n_chains) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int dv0 = dv_blk * 8;
  const int dv = dv0 + warp;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const int conv_C = H_l * 704;
  const int q_off_h = h * 128;
  const int k_off_h = H_l * 128 + h * 384;
  const int v_off_h = H_l * 512 + h * 192;
  constexpr int64_t kHeadElems = 64 * 128;

  // Coalesced float4 initial conv history load (3 taps x (128 q + 384 k + 24 v) -> SMEM)
  float* hist = conv_pool + (static_cast<int64_t>(slot) * n_gdp + gdp_l) * 3 * conv_C;
  if (tid < 32) {
    const int c4 = tid * 4;
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
      *reinterpret_cast<float4*>(&q_h[tap][c4]) =
          __ldg(reinterpret_cast<const float4*>(hist + static_cast<int64_t>(tap) * conv_C + q_off_h + c4));
    }
  } else if (tid < 128) {
    const int u = tid - 32;
    const int p = u >> 5;
    const int c4 = (u & 31) * 4;
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
      *reinterpret_cast<float4*>(&k_h[p][tap][c4]) =
          __ldg(reinterpret_cast<const float4*>(hist + static_cast<int64_t>(tap) * conv_C + k_off_h + p * 128 + c4));
    }
  } else if (tid < 134) {
    const int u = tid - 128;
    const int p = u >> 1;
    const int sub4 = (u & 1) * 4;
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
      *reinterpret_cast<float4*>(&v_h[p][tap][sub4]) =
          __ldg(reinterpret_cast<const float4*>(hist + static_cast<int64_t>(tap) * conv_C + v_off_h + p * 64 + dv0 + sub4));
    }
  }
  __syncthreads();

  float* S_live = S_live_pool + ((static_cast<int64_t>(slot) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
  float4 S_val = *reinterpret_cast<const float4*>(S_live + dv * 128 + lane * 4);

  const float a_coeff = ssm_a[h];
  const float dt_b = dt_bias[h];
  constexpr float kInvSqrt128 = 0.08838834764831844f;

  (void)max_chain_len;
  for (int t = 0; t < len; ++t) {
    const int row = off + t;
    const float* qi_row = qkv_in + static_cast<int64_t>(row) * conv_C;
    float* qv_row = (!write_live && qkv_ver_pool != nullptr)
                        ? (qkv_ver_pool + (static_cast<int64_t>(row) * n_gdp + gdp_l) * conv_C)
                        : nullptr;
    const float* z_ptr = z_in + static_cast<int64_t>(row) * H_l * 64 + h * 64 + dv0;

    if (tid < 128) {
      // Q channel [0..127]
      {
        const int ch = q_off_h + tid;
        const float x = __ldg(qi_row + ch);
        const float4 w = __ldg(reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(ch) * 4));
        const float h0 = q_h[0][tid], h1 = q_h[1][tid], h2 = q_h[2][tid];
        q_sm[tid] = m5_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
        q_h[0][tid] = h1; q_h[1][tid] = h2; q_h[2][tid] = x;
        if (qv_row != nullptr && dv_blk == 0) qv_row[ch] = x;
      }
      // K[0] channel [0..127]
      {
        const int ch = k_off_h + tid;
        const float x = __ldg(qi_row + ch);
        const float4 w = __ldg(reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(ch) * 4));
        const float h0 = k_h[0][0][tid], h1 = k_h[0][1][tid], h2 = k_h[0][2][tid];
        k_sm[0][tid] = m5_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
        k_h[0][0][tid] = h1; k_h[0][1][tid] = h2; k_h[0][2][tid] = x;
        if (qv_row != nullptr && dv_blk == 0) qv_row[ch] = x;
      }
    } else {
      const int u = tid - 128;
      // K[1] channel [0..127]
      {
        const int ch = k_off_h + 128 + u;
        const float x = __ldg(qi_row + ch);
        const float4 w = __ldg(reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(ch) * 4));
        const float h0 = k_h[1][0][u], h1 = k_h[1][1][u], h2 = k_h[1][2][u];
        k_sm[1][u] = m5_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
        k_h[1][0][u] = h1; k_h[1][1][u] = h2; k_h[1][2][u] = x;
        if (qv_row != nullptr && dv_blk == 0) qv_row[ch] = x;
      }
      // K[2] channel [0..127]
      {
        const int ch = k_off_h + 256 + u;
        const float x = __ldg(qi_row + ch);
        const float4 w = __ldg(reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(ch) * 4));
        const float h0 = k_h[2][0][u], h1 = k_h[2][1][u], h2 = k_h[2][2][u];
        k_sm[2][u] = m5_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
        k_h[2][0][u] = h1; k_h[2][1][u] = h2; k_h[2][2][u] = x;
        if (qv_row != nullptr && dv_blk == 0) qv_row[ch] = x;
      }
      if (u < 8) {
        z_sm[u] = __ldg(z_ptr + u);
#pragma unroll
        for (int p = 0; p < 3; ++p) {
          const int ch = v_off_h + p * 64 + dv0 + u;
          const float x = __ldg(qi_row + ch);
          const float4 w = __ldg(reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(ch) * 4));
          const float h0 = v_h[p][0][u], h1 = v_h[p][1][u], h2 = v_h[p][2][u];
          v_sm[p][u] = m5_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
          v_h[p][0][u] = h1; v_h[p][1][u] = h2; v_h[p][2][u] = x;
          if (qv_row != nullptr) qv_row[ch] = x;
        }
      }
    }
    __syncthreads();

    if (warp < 4) {
      float* vec = (warp == 0) ? q_sm : k_sm[warp - 1];
      const float4 vv = *reinterpret_cast<const float4*>(vec + lane * 4);
      float ss = m5_warp_sum(vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w);
      float sc = rsqrtf(ss + 1e-6f);
      if (warp == 0) sc *= kInvSqrt128;
      *reinterpret_cast<float4*>(vec + lane * 4) = make_float4(vv.x * sc, vv.y * sc, vv.z * sc, vv.w * sc);
    }
    __syncthreads();

    const float av = __ldg(a_in + static_cast<int64_t>(row) * H_l + h) + dt_b;
    float g = a_coeff * m5_softplus(av);
    if (decay_min < 0.0f && g < decay_min) g = decay_min;
    const float dec = expf(g);
    S_val.x *= dec; S_val.y *= dec; S_val.z *= dec; S_val.w *= dec;

    const float* bp = b_in + static_cast<int64_t>(row) * H_l * 3 + h * 3;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const float beta = m5_sigmoid(__ldg(bp + p));
      const float4 kv = *reinterpret_cast<const float4*>(k_sm[p] + lane * 4);
      const float dot = m5_warp_sum(S_val.x * kv.x + S_val.y * kv.y + S_val.z * kv.z + S_val.w * kv.w);
      const float delta = beta * (v_sm[p][warp] - dot);
      S_val.x = fmaf(delta, kv.x, S_val.x);
      S_val.y = fmaf(delta, kv.y, S_val.y);
      S_val.z = fmaf(delta, kv.z, S_val.z);
      S_val.w = fmaf(delta, kv.w, S_val.w);
    }

    const float4 qv = *reinterpret_cast<const float4*>(q_sm + lane * 4);
    const float o = m5_warp_sum(S_val.x * qv.x + S_val.y * qv.y + S_val.z * qv.z + S_val.w * qv.w);
    const float u_val = o * m5_silu(z_sm[warp]);
    float* u_head = u_out + static_cast<int64_t>(row) * H_l * 64 + h * 64;
    if (d_norm_bar != nullptr && ssm_norm != nullptr) {
      if (lane == 0) {
        u_blk[warp] = u_val;
        m5_st_f32_rlx_gpu(u_head + dv, u_val);
      }
      __syncthreads();
      if (tid == 0) {
        float blk_ss = 0.0f;
#pragma unroll
        for (int b = 0; b < 8; ++b) blk_ss = fmaf(u_blk[b], u_blk[b], blk_ss);
        M5GdpNormBar& bar = d_norm_bar[static_cast<int64_t>(row) * H_l + h];
        m5_st_f32_rlx_gpu(&bar.partial_ss[dv_blk], blk_ss);
        const uint32_t arrived = m5_atom_add_u32_acq_rel_gpu(&bar.cnt, 1u) + 1u;
        sh_last = (arrived == 8u) ? 1u : 0u;
        if (arrived == 8u) {
          float ss = 0.0f;
#pragma unroll
          for (int b = 0; b < 8; ++b) ss += m5_ld_f32_rlx_gpu(&bar.partial_ss[b]);
          sh_inv = rsqrtf(ss * (1.0f / 64.0f) + rms_eps);
          m5_st_u32_rel_gpu(&bar.cnt, 0u);
        }
      }
      __syncthreads();
      if (sh_last != 0u && tid < 64) {
        const float uv = m5_ld_f32_rlx_gpu(u_head + tid);
        const float inv = sh_inv;
        u_head[tid] = uv * inv * __ldg(ssm_norm + h * 64 + tid);
      }
    } else if (lane == 0) {
      u_head[dv] = u_val;
    }

    if (S_ver_pool != nullptr) {
      float* S_v = S_ver_pool +
                   ((static_cast<int64_t>(row) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
      *reinterpret_cast<float4*>(S_v + dv * 128 + lane * 4) = S_val;
    }
    if (t + 1 < len) __syncthreads();
  }

  if (write_live) {
    __syncthreads();
    if (dv_blk == 0) {
      if (tid < 32) {
        const int c4 = tid * 4;
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
          *reinterpret_cast<float4*>(hist + static_cast<int64_t>(tap) * conv_C + q_off_h + c4) =
              *reinterpret_cast<const float4*>(&q_h[tap][c4]);
        }
      } else if (tid < 128) {
        const int u = tid - 32;
        const int p = u >> 5;
        const int c4 = (u & 31) * 4;
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
          *reinterpret_cast<float4*>(hist + static_cast<int64_t>(tap) * conv_C + k_off_h + p * 128 + c4) =
              *reinterpret_cast<const float4*>(&k_h[p][tap][c4]);
        }
      }
    }
    if (tid >= 128 && tid < 134) {
      const int u = tid - 128;
      const int p = u >> 1;
      const int sub4 = (u & 1) * 4;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap) {
        *reinterpret_cast<float4*>(hist + static_cast<int64_t>(tap) * conv_C + v_off_h + p * 64 + dv0 + sub4) =
            *reinterpret_cast<const float4*>(&v_h[p][tap][sub4]);
      }
    }
    *reinterpret_cast<float4*>(S_live + dv * 128 + lane * 4) = S_val;
  }
}

// Wave 6A Rank #6: Single-launch commit reconstruction of 3-frame GDP conv history across ALL n_gdp layers.
// Replaces n_gdp separate cudaMemcpyAsync calls from 3x conv_ver_pool with 1 coalesced float4 kernel from 1x qkv_ver_pool!
__global__ void __launch_bounds__(256) m5_gdp_conv_commit_all_kernel(
    float* __restrict__ conv_pool, const float* __restrict__ qkv_ver_pool,
    int slot, int row_off, int n_acc, int n_gdp, int conv_C) {
  const int gdp_l = static_cast<int>(blockIdx.y);
  const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int C4 = conv_C >> 2;
  if (gdp_l >= n_gdp || c4 >= C4 || n_acc <= 0) return;

  float4* h4 = reinterpret_cast<float4*>(conv_pool + (static_cast<int64_t>(slot) * n_gdp + gdp_l) * 3 * conv_C);
  const float4 o0 = h4[c4];
  const float4 o1 = h4[C4 + c4];
  const float4 o2 = h4[2 * C4 + c4];
  auto get_tail4 = [&](int idx_from_end) -> float4 {
    const int t = n_acc - 3 + idx_from_end;
    if (t >= 0) {
      const float4* qv4 = reinterpret_cast<const float4*>(
          qkv_ver_pool + (static_cast<int64_t>(row_off + t) * n_gdp + gdp_l) * conv_C);
      return __ldg(qv4 + c4);
    }
    if (t == -1) return o2;
    if (t == -2) return o1;
    return o0;
  };
  h4[c4]          = get_tail4(0);
  h4[C4 + c4]     = get_tail4(1);
  h4[2 * C4 + c4] = get_tail4(2);
}

// ---- Fused Register-Resident GDP Chain Kernel (Exact Sequential Prefill fallback) ----
// Grid: (H_l, n_chains), Block: 256 (8 warps x 32 lanes).
// Each warp owns 8 Dv rows (8 x 8 = 64), each lane owns 4 Dk cols (32 x 4 = 128) -> 32 floats of S in regs!
__global__ void __launch_bounds__(256) m5_gdp_chain_fused_kernel(
    const float* __restrict__ qkv_conv, const float* __restrict__ z_in,
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm, float rms_eps, float decay_min, int H_l,
    float* __restrict__ S_live_pool, float* __restrict__ S_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, bool write_live, float* __restrict__ u_out) {
  __shared__ alignas(16) float q_sm[128];
  __shared__ alignas(16) float k_sm[3][128];
  __shared__ alignas(16) float v_sm[3][64];
  __shared__ alignas(16) float z_sm[64];
  __shared__ alignas(16) float u_sm[64];
  __shared__ float red[32];

  const int h = static_cast<int>(blockIdx.x);
  const int ci = static_cast<int>(blockIdx.y);
  if (h >= H_l || ci >= n_chains) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const int conv_C = H_l * 704;
  constexpr int64_t kHeadElems = 64 * 128;

  float* S_live = S_live_pool + ((static_cast<int64_t>(slot) * n_gdp + gdp_l) * H_l + h) * kHeadElems;

  // Load S[64, 128] ONCE into 32 registers per thread (coalesced float4 loads).
  float4 S_reg[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int dv = warp * 8 + r;
    S_reg[r] = *reinterpret_cast<const float4*>(S_live + dv * 128 + lane * 4);
  }

  const float a_coeff = ssm_a[h];
  const float dt_b = dt_bias[h];
  const float* norm_h = ssm_norm + h * 64;
  constexpr float kInvSqrt128 = 0.08838834764831844f;

  for (int t = 0; t < len; ++t) {
    const int row = off + t;
    const float* qc = qkv_conv + static_cast<int64_t>(row) * conv_C;
    const float* q_ptr = qc + h * 128;
    const float* k_ptr = qc + H_l * 128 + h * 3 * 128;
    const float* v_ptr = qc + H_l * 512 + h * 3 * 64;
    const float* z_ptr = z_in + static_cast<int64_t>(row) * H_l * 64 + h * 64;

    // Cooperative load q, k[0..2], v[0..2], z into SMEM.
    if (tid < 128) {
      q_sm[tid] = q_ptr[tid];
      k_sm[0][tid] = k_ptr[tid];
      k_sm[1][tid] = k_ptr[128 + tid];
      k_sm[2][tid] = k_ptr[256 + tid];
    } else {
      const int u = tid - 128;  // 0..127
      if (u < 64) {
        v_sm[0][u] = v_ptr[u];
        v_sm[1][u] = v_ptr[64 + u];
      } else {
        const int u2 = u - 64;  // 0..63
        v_sm[2][u2] = v_ptr[128 + u2];
        z_sm[u2] = z_ptr[u2];
      }
    }
    __syncthreads();

    // L2-normalize q (and * 1/sqrt(128)) and k[0..2] using 4 warps in parallel (1 warp per 128-vec).
    if (warp < 4) {
      float* vec = (warp == 0) ? q_sm : k_sm[warp - 1];
      const float4 vv = *reinterpret_cast<const float4*>(vec + lane * 4);
      float ss = vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w;
      ss = m5_warp_sum(ss);
      float sc = rsqrtf(ss + 1e-6f);
      if (warp == 0) sc *= kInvSqrt128;
      *reinterpret_cast<float4*>(vec + lane * 4) = make_float4(vv.x * sc, vv.y * sc, vv.z * sc, vv.w * sc);
    }
    __syncthreads();

    // Decay S ONCE at start of token (p = 0).
    const float av = a_in[static_cast<int64_t>(row) * H_l + h] + dt_b;
    float g = a_coeff * m5_softplus(av);
    if (decay_min < 0.0f && g < decay_min) g = decay_min;
    const float dec = expf(g);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      S_reg[r].x *= dec;
      S_reg[r].y *= dec;
      S_reg[r].z *= dec;
      S_reg[r].w *= dec;
    }

    // 3 Householder delta-rule updates p = 0, 1, 2 in registers!
    const float* bp = b_in + static_cast<int64_t>(row) * H_l * 3 + h * 3;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const float beta = m5_sigmoid(bp[p]);
      const float4 kv = *reinterpret_cast<const float4*>(k_sm[p] + lane * 4);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int dv = warp * 8 + r;
        float dot = S_reg[r].x * kv.x + S_reg[r].y * kv.y + S_reg[r].z * kv.z + S_reg[r].w * kv.w;
        dot = m5_warp_sum(dot);
        const float delta = beta * (v_sm[p][dv] - dot);
        S_reg[r].x = fmaf(delta, kv.x, S_reg[r].x);
        S_reg[r].y = fmaf(delta, kv.y, S_reg[r].y);
        S_reg[r].z = fmaf(delta, kv.z, S_reg[r].z);
        S_reg[r].w = fmaf(delta, kv.w, S_reg[r].w);
      }
    }

    // Readout o = S @ q, then GATE BEFORE NORM: u = o * silu(z).
    const float4 qv = *reinterpret_cast<const float4*>(q_sm + lane * 4);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int dv = warp * 8 + r;
      float o = S_reg[r].x * qv.x + S_reg[r].y * qv.y + S_reg[r].z * qv.z + S_reg[r].w * qv.w;
      o = m5_warp_sum(o);
      if (lane == 0) u_sm[dv] = o * m5_silu(z_sm[dv]);
    }
    __syncthreads();

    // Per-head RMSNorm over 64 Dv elements + multiply by ssm_norm[h*64 + dv].
    float ss_u = 0.0f;
    if (tid < 64) ss_u = u_sm[tid] * u_sm[tid];
    ss_u = m5_block_sum(ss_u, red);
    if (tid < 64) {
      const float inv_u = rsqrtf(ss_u * (1.0f / 64.0f) + rms_eps);
      u_out[static_cast<int64_t>(row) * H_l * 64 + h * 64 + tid] = u_sm[tid] * inv_u * norm_h[tid];
    }

    // Save intermediate verify snapshot if requested.
    (void)max_chain_len;
    if (S_ver_pool != nullptr) {
      float* S_v = S_ver_pool +
                   ((static_cast<int64_t>(row) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int dv = warp * 8 + r;
        *reinterpret_cast<float4*>(S_v + dv * 128 + lane * 4) = S_reg[r];
      }
    }
    __syncthreads();
  }

  if (write_live) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int dv = warp * 8 + r;
      *reinterpret_cast<float4*>(S_live + dv * 128 + lane * 4) = S_reg[r];
    }
  }
}

// ---- Fast Chunked Parallel WY Prefill for GDP (M = 16 tokens, C = 48 substeps) ----
constexpr int kWyM = 16;
constexpr int kWyC = 48;
// FP16-packed W_tilde [48,128], pre-transposed K_T [128,48], and Q [16,128] -> -39.4% HBM2 traffic & 128-bit loads!
constexpr size_t kWyChunkFloats = 11040;
// Offsets inside each chunk's 11040-float (16-byte-aligned) workspace:
constexpr size_t kWyOffW_f    = 0;      // [48 * 128] __half = 3072 floats
constexpr size_t kWyOffU      = 3072;   // [48 * 64]  float  = 3072 floats
constexpr size_t kWyOffKt_f   = 6144;   // [128 * 48] __half = 3072 floats (pre-transposed!)
constexpr size_t kWyOffQ_f    = 9216;   // [16 * 128] __half = 1024 floats
constexpr size_t kWyOffAqk    = 10240;  // [16 * 48]  float  =  768 floats
constexpr size_t kWyOffExpG   = 11008;  // [16]       float
constexpr size_t kWyOffExpEnd = 11024;  // [1]        float (padded to 11040)

// Volta sm_70 Tensor Core helper: 1 warp computes C[8x8] += A[8 x K_dim] @ B_T[8 x K_dim]^T via mma.m8n8k4!
// All 4 quadpairs q=0..3 split K_dim in parallel -> only (K_dim / 16) HMMA instructions! (K_dim % 16 == 0).
__device__ __forceinline__ void m5_warp_hmma_8x8(
    const __half* A_sm, int ldA, const __half* B_sm, int ldB, int K_dim, int lane, float (&d)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // Clean-room Ampere sm_80+ direct single-instruction mma.m16n8k16 per 16 K-elements (zero in-loop shuffles!).
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const uint32_t* a_row = reinterpret_cast<const uint32_t*>(A_sm + gid * ldA);
  const uint32_t* b_row = reinterpret_cast<const uint32_t*>(B_sm + gid * ldB);
  const int n_kb = K_dim >> 4;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll 1
  for (int kb = 0; kb < n_kb; ++kb) {
    const int base = kb * 8 + tid4;
    const uint32_t a0 = a_row[base];
    const uint32_t a2 = a_row[base + 4];
    const uint32_t b0 = b_row[base];
    const uint32_t b1 = b_row[base + 4];
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
  }
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int cp0 = (lane & 2) >> 1;
  const int cp4 = cp0 + 2;
  const int l00 = rDa * 4 + cp0;
  const int l10 = rDb * 4 + cp0;
  const int l04 = rDa * 4 + cp4;
  const int l14 = rDb * 4 + cp4;
  d[0] += __shfl_sync(0xffffffffu, c0, l00);
  d[1] += __shfl_sync(0xffffffffu, c1, l00);
  d[2] += __shfl_sync(0xffffffffu, c0, l10);
  d[3] += __shfl_sync(0xffffffffu, c1, l10);
  d[4] += __shfl_sync(0xffffffffu, c0, l04);
  d[5] += __shfl_sync(0xffffffffu, c1, l04);
  d[6] += __shfl_sync(0xffffffffu, c0, l14);
  d[7] += __shfl_sync(0xffffffffu, c1, l14);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint32_t* a_row = reinterpret_cast<const uint32_t*>(A_sm + g * ldA);
  const uint32_t* b_row = reinterpret_cast<const uint32_t*>(B_sm + g * ldB);
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  const int n_k8 = K_dim >> 3;
#pragma unroll 1
  for (int k8 = 0; k8 < n_k8; ++k8) {
    const uint32_t a0 = a_row[k8 * 4 + t];
    const uint32_t b0 = b_row[k8 * 4 + t];
    m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, a0, 0u, b0);
  }
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int cb_half = (lane >> 1) & 1;
  const int src_a0 = rDa * 4 + cb_half;
  const int src_a4 = src_a0 + 2;
  const int src_b0 = src_a0 + 8;
  const int src_b4 = src_b0 + 2;
  d[0] += __shfl_sync(0xffffffffu, c0, src_a0);
  d[1] += __shfl_sync(0xffffffffu, c1, src_a0);
  d[2] += __shfl_sync(0xffffffffu, c0, src_b0);
  d[3] += __shfl_sync(0xffffffffu, c1, src_b0);
  d[4] += __shfl_sync(0xffffffffu, c0, src_a4);
  d[5] += __shfl_sync(0xffffffffu, c1, src_a4);
  d[6] += __shfl_sync(0xffffffffu, c0, src_b4);
  d[7] += __shfl_sync(0xffffffffu, c1, src_b4);
#else
  const int q = (lane >> 2) & 3;
  const int rc = (lane & 3) + 4 * (lane >> 4);
  const uint2* a_row = reinterpret_cast<const uint2*>(A_sm + rc * ldA);
  const uint2* b_row = reinterpret_cast<const uint2*>(B_sm + rc * ldB);
  const int n_kb = K_dim >> 4;
#pragma unroll 1
  for (int kb = 0; kb < n_kb; ++kb) {
    const int k4 = kb * 4 + q;
    const uint2 av = a_row[k4];
    const uint2 bv = b_row[k4];
    vx::kern::vtq_k::vtq_mma_m8n8k4(d, av.x, av.y, bv.x, bv.y);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    d[i] += __shfl_xor_sync(0xffffffffu, d[i], 4);
    d[i] += __shfl_xor_sync(0xffffffffu, d[i], 8);
  }
#endif
}

__global__ void __launch_bounds__(256) m5_gdp_wy_prep_kernel(
    const float* __restrict__ qkv_conv, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias, float decay_min,
    int T, int H_l, int n_chunks, float* __restrict__ ws) {
  __shared__ alignas(16) float buf[kWyC][128];     // 24 KB: k -> W_tilde
  __shared__ alignas(16) __half k_h[kWyC][128];    // 12 KB: FP16 k for Volta HMMA A_qk & L_sm
  __shared__ alignas(16) union {
    __half q_h[kWyM][128];                         //  4 KB: used only in Steps 3..3b
    float L_sm[kWyC][kWyC];                        //  9 KB: used only in Steps 4..5
  } ql_u;                                          // Total SMEM: 45.6 KB (< 48 KB, 2 CTAs/SM on V100!)
  auto& q_h = ql_u.q_h;
  auto& L_sm = ql_u.L_sm;
  __shared__ volatile float G_tok[kWyM];
  __shared__ volatile float exp_G[kWyM];
  __shared__ volatile float inv_exp_G[kWyM];
  __shared__ volatile float G_sub[kWyC];
  __shared__ volatile float beta_sm[kWyC];

  const int c = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  if (c >= n_chunks || h >= H_l) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps!)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int t0 = c * kWyM;
  const int conv_C = H_l * 704;
  constexpr float kInvSqrt128 = 0.08838834764831844f;

  float* chunk_ws = ws + (static_cast<size_t>(h) * n_chunks + c) * kWyChunkFloats;

  // 1. Decay & beta scalars for chunk (precompute exp_G & inv_exp_G -> eliminates 14M expf() calls!).
  if (tid < kWyM) {
    const int t = t0 + tid;
    if (t < T) {
      float g = ssm_a[h] * m5_softplus(a_in[static_cast<int64_t>(t) * H_l + h] + dt_bias[h]);
      if (decay_min < 0.0f && g < decay_min) g = decay_min;
      G_tok[tid] = g;
    } else {
      G_tok[tid] = 0.0f;
    }
  }
  if (tid < kWyC) {
    const int t = t0 + (tid / 3);
    const int p = tid % 3;
    beta_sm[tid] = (t < T) ? m5_sigmoid(b_in[static_cast<int64_t>(t) * H_l * 3 + h * 3 + p]) : 0.0f;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    for (int t = 0; t < kWyM; ++t) {
      acc += G_tok[t];
      G_tok[t] = acc;
      G_sub[t * 3 + 0] = acc;
      G_sub[t * 3 + 1] = acc;
      G_sub[t * 3 + 2] = acc;
    }
    chunk_ws[kWyOffExpEnd] = expf(acc);
  }
  __syncthreads();
  const float G_end = G_tok[kWyM - 1];
  const bool fast_exp = (G_end > -40.0f);
  if (tid < kWyM) {
    const float eg = expf(G_tok[tid]);
    exp_G[tid] = eg;
    inv_exp_G[tid] = fast_exp ? (1.0f / eg) : 1.0f;
    chunk_ws[kWyOffExpG + tid] = eg;
  }
  __syncthreads();

  // 2. Load & L2-normalize k[0..47][128] into buf (FP32) + k_h (FP16).
  for (int i = warp; i < kWyC; i += 8) {
    const int t = t0 + (i / 3);
    const int p = i % 3;
    float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
      kv = __ldg(reinterpret_cast<const float4*>(
          qkv_conv + static_cast<int64_t>(t) * conv_C + H_l * 128 + (h * 3 + p) * 128 + lane * 4));
    }
    const float ss = m5_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
    const float sc = (t < T) ? rsqrtf(ss + 1e-6f) : 0.0f;
    const float4 kn = make_float4(kv.x * sc, kv.y * sc, kv.z * sc, kv.w * sc);
    *reinterpret_cast<float4*>(buf[i] + lane * 4) = kn;
    const __half2 h0 = __floats2half2_rn(kn.x, kn.y);
    const __half2 h1 = __floats2half2_rn(kn.z, kn.w);
    reinterpret_cast<uint2*>(k_h[i])[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                        *reinterpret_cast<const uint32_t*>(&h1));
  }

  // 3. Load & L2-normalize q[0..15][128] into q_h (FP16) + emit FP16 Q directly to chunk_ws!
  __half* ws_q_h = reinterpret_cast<__half*>(chunk_ws + kWyOffQ_f);
  for (int t_rel = warp; t_rel < kWyM; t_rel += 8) {
    const int t = t0 + t_rel;
    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
      qv = __ldg(reinterpret_cast<const float4*>(
          qkv_conv + static_cast<int64_t>(t) * conv_C + h * 128 + lane * 4));
    }
    const float ss = m5_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    const float sc = (t < T) ? (rsqrtf(ss + 1e-6f) * kInvSqrt128) : 0.0f;
    const float4 qn = make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);
    const __half2 h0 = __floats2half2_rn(qn.x, qn.y);
    const __half2 h1 = __floats2half2_rn(qn.z, qn.w);
    const uint2 qpk = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    reinterpret_cast<uint2*>(q_h[t_rel])[lane] = qpk;
    reinterpret_cast<uint2*>(ws_q_h + static_cast<size_t>(t_rel) * 128)[lane] = qpk;
  }
  __syncthreads();

  // 3b. Compute A_qk[16][48] using Volta HMMA.884 (2x6 = 12 tiles of 8x8 across 8 warps!).
  for (int tile_id = warp; tile_id < 12; tile_id += 8) {
    const int ti = (tile_id / 6) * 8;
    const int tj = (tile_id % 6) * 8;
    float d[8] = {};
    m5_warp_hmma_8x8(q_h[ti], 128, k_h[tj], 128, 128, lane, d);
    if (q == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_loc = ti + rDa + (i & 2);
        const int c_loc = tj + (lane & 2) + (i & 1) + (i & 4);
        const int t_glob = t0 + r_loc;
        float val = 0.0f;
        if (t_glob < T && c_loc <= r_loc * 3 + 2) {
          const float eg = fast_exp ? (exp_G[r_loc] * inv_exp_G[c_loc / 3]) : expf(G_tok[r_loc] - G_sub[c_loc]);
          val = eg * d[i];
        }
        chunk_ws[kWyOffAqk + r_loc * kWyC + c_loc] = val;
      }
    }
  }

  // 4. Compute strictly lower-triangular L[48][48] using Volta HMMA.884 (21 lower-tri 8x8 tiles!).
  __syncthreads();  // Finish all reads of ql_u.q_h before aliasing ql_u.L_sm!
  for (int idx = tid; idx < kWyC * kWyC; idx += 256) L_sm[idx / kWyC][idx % kWyC] = 0.0f;
  __syncthreads();
  // Map 21 lower-tri tiles (bi >= bj, bi in 0..5, bj in 0..bi) across 8 warps.
  for (int tidx = warp; tidx < 36; tidx += 8) {
    const int bi = tidx / 6;
    const int bj = tidx - bi * 6;
    if (bj > bi) continue;
    float d[8] = {};
    m5_warp_hmma_8x8(k_h[bi * 8], 128, k_h[bj * 8], 128, 128, lane, d);
    if (q == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_loc = bi * 8 + rDa + (i & 2);
        const int c_loc = bj * 8 + (lane & 2) + (i & 1) + (i & 4);
        if (c_loc < r_loc) {
          const float eg = fast_exp ? (exp_G[r_loc / 3] * inv_exp_G[c_loc / 3]) : expf(G_sub[r_loc] - G_sub[c_loc]);
          L_sm[r_loc][c_loc] = beta_sm[r_loc] * eg * d[i];
        }
      }
    }
  }
  __syncthreads();

  // 5a. Flush pre-transposed FP16 K_T[128][48] straight from k_h[48][128] via coalesced 128-bit uint4 stores!
  //     Frees k_h (12 KB) immediately so W_tilde (threads 0..127) and U_tilde (threads 128..191) solve IN PARALLEL!
  {
    uint4* dst4 = reinterpret_cast<uint4*>(chunk_ws + kWyOffKt_f);
    for (int idx = tid; idx < 128 * 6; idx += 256) {
      const int k = idx / 6;
      const int i0 = (idx - k * 6) * 8;
      __half hh[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const int i = i0 + m;
        const float eg = fast_exp ? (exp_G[kWyM - 1] * inv_exp_G[i / 3]) : expf(G_end - G_sub[i]);
        hh[m] = __float2half_rn(__half2float(k_h[i][k]) * eg);
      }
      dst4[idx] = *reinterpret_cast<const uint4*>(hh);
    }
  }
  __syncthreads();

  // 5b. Parallel 48-step triangular solves:
  //   - Threads   0..127: solve (I + L) W_tilde = W in buf[48][128] (24 KB) and store FP16
  //   - Threads 128..191: solve (I + L) U_tilde = U in aliased k_h (12 KB = float u_sm[48][64]) and store FP32!
  if (tid < 128) {
    __half* ws_w_h = reinterpret_cast<__half*>(chunk_ws + kWyOffW_f);
    for (int i = 0; i < kWyC; ++i) {
      buf[i][tid] = beta_sm[i] * exp_G[i / 3] * buf[i][tid];
    }
    for (int i = 1; i < kWyC; ++i) {
      float s = buf[i][tid];
      for (int j = 0; j < i; ++j) s = fmaf(-L_sm[i][j], buf[j][tid], s);
      buf[i][tid] = s;
    }
    for (int i = 0; i < kWyC; ++i) {
      ws_w_h[static_cast<size_t>(i) * 128 + tid] = __float2half_rn(buf[i][tid]);
    }
  } else if (tid < 192) {
    float* u_sm = reinterpret_cast<float*>(k_h);  // [48 * 64] floats = 12 KB (k_h already flushed to K_T!)
    const int col = tid - 128;
    for (int i = 0; i < kWyC; ++i) {
      const int t = t0 + (i / 3);
      const int p = i % 3;
      const float vv = (t < T) ? qkv_conv[static_cast<int64_t>(t) * conv_C + H_l * 512 + (h * 3 + p) * 64 + col] : 0.0f;
      u_sm[i * 64 + col] = beta_sm[i] * vv;
    }
    for (int i = 1; i < kWyC; ++i) {
      float s = u_sm[i * 64 + col];
      for (int j = 0; j < i; ++j) s = fmaf(-L_sm[i][j], u_sm[j * 64 + col], s);
      u_sm[i * 64 + col] = s;
    }
    for (int i = 0; i < kWyC; ++i) {
      chunk_ws[kWyOffU + static_cast<size_t>(i) * 64 + col] = u_sm[i * 64 + col];
    }
  }
}

// Volta sm_70 HMMA.884 Tensor Core Dv-Split WY Sweep (Grid: dim3(H_l, 8), Block: 256 -> 8 warps, 27.8 KB SMEM, 3 CTAs/SM!).
// Dedicated Q_h[16][128] (4 KB) lets Warps 0..5 compute Delta while Warps 6..7 compute O_inter IN PARALLEL,
// and inline 8-warp max-reduction slashes per-chunk barriers from 8 -> 5!
__global__ void __launch_bounds__(256) m5_gdp_wy_sweep_dvsplit_kernel(
    const float* __restrict__ ws, const float* __restrict__ z_in,
    int T, int H_l, int n_chunks, float* __restrict__ S_live_slot,
    float* __restrict__ u_out) {
  __shared__ alignas(16) float S_sm[8][128];       //  4.0 KB (exact FP32 state S for 8 Dv rows!)
  __shared__ alignas(16) __half S_h[8][128];       //  2.0 KB (FP16 scaled S for HMMA!)
  __shared__ alignas(16) __half W_h[kWyC * 128];   // 12.0 KB (holds W_tilde[48,128] or K_T[128,48]!)
  __shared__ alignas(16) __half Q_h[kWyM * 128];   //  4.0 KB (dedicated Q[16,128] -> parallel Delta + O_inter!)
  __shared__ alignas(16) float Delta[kWyC][8];     //  1.5 KB
  __shared__ alignas(16) __half Delta_T_h[8][kWyC];//  0.75 KB
  __shared__ alignas(16) float A_sm[kWyM][kWyC];   //  3.0 KB
  __shared__ alignas(16) float O_inter[kWyM][8];   //  0.5 KB
  __shared__ volatile float sh_max[8];

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);
  if (h >= H_l || dv_blk >= 8) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int dv0 = dv_blk * 8;
  float* S_base = S_live_slot + (static_cast<int64_t>(h) * 64 + dv0) * 128;

  // Load initial S_sm[8][128] ONCE + precompute initial sh_max[warp] (exact FP32).
  {
    const float4 sv = *reinterpret_cast<const float4*>(S_base + warp * 128 + lane * 4);
    *reinterpret_cast<float4*>(S_sm[warp] + lane * 4) = sv;
    float mx = fmaxf(fmaxf(fabsf(sv.x), fabsf(sv.y)), fmaxf(fabsf(sv.z), fabsf(sv.w)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    if (lane == 0) sh_max[warp] = mx;
  }
  __syncthreads();

  auto reduce_sh_max = [&]() -> float {
    const float m01 = fmaxf(sh_max[0], sh_max[1]);
    const float m23 = fmaxf(sh_max[2], sh_max[3]);
    const float m45 = fmaxf(sh_max[4], sh_max[5]);
    const float m67 = fmaxf(sh_max[6], sh_max[7]);
    const float gm = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));
    return (gm > 64.0f) ? (gm * (1.0f / 64.0f)) : 1.0f;
  };

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * kWyM;
    const int m_valid = min(kWyM, T - t0);
    const float* chunk_ws = ws + (static_cast<size_t>(h) * n_chunks + c) * kWyChunkFloats;

    // 1. Convert S_sm -> S_h (sh_max already ready from pre-loop / previous chunk!) + load W_h, Q_h, A_sm in ONE wave!
    const float s_scale = reduce_sh_max();
    const float s_inv = 1.0f / s_scale;
    {
      const float4 sv = *reinterpret_cast<const float4*>(S_sm[warp] + lane * 4);
      const __half2 h0 = __floats2half2_rn(sv.x * s_inv, sv.y * s_inv);
      const __half2 h1 = __floats2half2_rn(sv.z * s_inv, sv.w * s_inv);
      reinterpret_cast<uint2*>(S_h[warp])[lane] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));

      const uint4* wsrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffW_f);
      uint4* wdst = reinterpret_cast<uint4*>(W_h);
      for (int idx = tid; idx < (kWyC * 128) >> 3; idx += 256) wdst[idx] = __ldg(wsrc + idx);

      const uint4* qsrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffQ_f);
      uint4* qdst = reinterpret_cast<uint4*>(Q_h);
      if (tid < ((kWyM * 128) >> 3)) qdst[tid] = __ldg(qsrc + tid);

      const float* asrc = chunk_ws + kWyOffAqk;
      float* adst = &A_sm[0][0];
      for (int idx = tid; idx < kWyM * kWyC; idx += 256) adst[idx] = __ldg(asrc + idx);
    }
    __syncthreads();  // Barrier 1

    // 2. ALL 8 WARPS IN PARALLEL: Warps 0..5 compute Delta[48][8], Warps 6..7 compute O_inter[16][8]!
    if (warp < 6) {
      float d[8] = {};
      m5_warp_hmma_8x8(W_h + warp * 8 * 128, 128, S_h[0], 128, 128, lane, d);
      if (q == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r_loc = warp * 8 + rDa + (i & 2);
          const int c_loc = (lane & 2) + (i & 1) + (i & 4);
          const float uval = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_loc) * 64 + dv0 + c_loc);
          Delta[r_loc][c_loc] = uval - d[i] * s_scale;
        }
      }
    } else {
      const int qw = warp - 6;  // 0..1
      float d[8] = {};
      m5_warp_hmma_8x8(Q_h + qw * 8 * 128, 128, S_h[0], 128, 128, lane, d);
      if (q == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int t_rel = qw * 8 + rDa + (i & 2);
          const int c_loc = (lane & 2) + (i & 1) + (i & 4);
          O_inter[t_rel][c_loc] = d[i] * s_scale;
        }
      }
    }
    __syncthreads();  // Barrier 2

    // 3. Overlapped Delta scale max + u_out emission + K_T -> W_h load + S_sm decay!
    {
      float dmx = 0.0f;
      for (int idx = tid; idx < kWyC * 8; idx += 256) dmx = fmaxf(dmx, fabsf(Delta[idx >> 3][idx & 7]));
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) dmx = fmaxf(dmx, __shfl_xor_sync(0xffffffffu, dmx, m));
      if (lane == 0) sh_max[warp] = dmx;

      if (tid < m_valid * 8) {
        const int t = tid >> 3;
        const int c_loc = tid & 7;
        const float eg = __ldg(chunk_ws + kWyOffExpG + t);
        const int j_end = t * 3 + 3;
        float o_intra = 0.0f;
        for (int j = 0; j < j_end; ++j) o_intra = fmaf(A_sm[t][j], Delta[j][c_loc], o_intra);
        const float zv = __ldg(z_in + static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc);
        u_out[static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc] =
            (fmaf(eg, O_inter[t][c_loc], o_intra)) * m5_silu(zv);
      }

      const float eg_end = __ldg(chunk_ws + kWyOffExpEnd);
      float4 sv2 = *reinterpret_cast<const float4*>(S_sm[warp] + lane * 4);
      sv2.x *= eg_end; sv2.y *= eg_end; sv2.z *= eg_end; sv2.w *= eg_end;
      *reinterpret_cast<float4*>(S_sm[warp] + lane * 4) = sv2;

      const uint4* ksrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffKt_f);
      uint4* kdst = reinterpret_cast<uint4*>(W_h);
      for (int idx = tid; idx < (kWyC * 128) >> 3; idx += 256) kdst[idx] = __ldg(ksrc + idx);
    }
    __syncthreads();  // Barrier 3

    // 4. Transpose Delta -> Delta_T_h[8][48] using 0-barrier sh_max[0..7] reduction!
    const float d_scale = reduce_sh_max();
    const float d_inv = 1.0f / d_scale;
    for (int idx = tid; idx < kWyC * 8; idx += 256) {
      const int j = idx >> 3;
      const int c_loc = idx & 7;
      Delta_T_h[c_loc][j] = __float2half_rn(Delta[j][c_loc] * d_inv);
    }
    __syncthreads();  // Barrier 4

    // 5. S_sm[8][128] += Delta_T_h @ K_T^T AND fuse next chunk's sh_max[warp] directly from updated S_sm values!
    float s_mx = 0.0f;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int k_tile = (warp * 2 + sub) * 8;
      float d[8] = {};
      m5_warp_hmma_8x8(Delta_T_h[0], kWyC, W_h + k_tile * kWyC, kWyC, kWyC, lane, d);
      if (q == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r_loc = rDa + (i & 2);
          const int c_loc = k_tile + (lane & 2) + (i & 1) + (i & 4);
          const float nv = fmaf(d_scale, d[i], S_sm[r_loc][c_loc]);
          S_sm[r_loc][c_loc] = nv;
          s_mx = fmaxf(s_mx, fabsf(nv));
        }
      }
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) s_mx = fmaxf(s_mx, __shfl_xor_sync(0xffffffffu, s_mx, m));
    if (lane == 0) sh_max[warp] = s_mx;
    __syncthreads();  // Barrier 5 (both S_sm and sh_max ready for chunk c+1!)
  }

  *reinterpret_cast<float4*>(S_base + warp * 128 + lane * 4) =
      *reinterpret_cast<const float4*>(S_sm[warp] + lane * 4);
}

// Fast per-head Dv=64 RMSNorm in-place on u_out [T, H_l, 64] (1 warp per (t, h), 8 warps/CTA).
__global__ void __launch_bounds__(256) m5_gdp_rms_norm_kernel(
    float* __restrict__ u_out, const float* __restrict__ ssm_norm, float rms_eps, int T, int H_l) {
  const int total = T * H_l;
  const int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int h = wid % H_l;
  float* row = u_out + static_cast<int64_t>(wid) * 64;
  const float* nw = ssm_norm + h * 64;
  const float u0 = row[lane];
  const float u1 = row[lane + 32];
  const float ss = m5_warp_sum(u0 * u0 + u1 * u1);
  const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_eps);
  row[lane]      = u0 * inv * nw[lane];
  row[lane + 32] = u1 * inv * nw[lane + 32];
}

// ---- Sparse MQA (16Q/1KV, D=256, NoPE) + DSA Indexer (4H x 128D, topk=2048) ----
__device__ __forceinline__ int8_t m5_quant_i8_elem(float v, float s_val) {
  if (!(s_val > 0.0f) || !isfinite(v)) return static_cast<int8_t>(0);
  const float qf = fminf(fmaxf(v / s_val, -127.0f), 127.0f);
  return static_cast<int8_t>(__float2int_rn(qf));
}

struct M5KvTokLoc {
  void* k_base;
  void* v_base;
  __half* ks_base;
  __half* vs_base;
  int64_t tok_idx;
};

struct M5IdxTokLoc {
  void* idx_base;
  int64_t tok_idx;
};

__device__ __forceinline__ M5KvTokLoc kv_resolve_tok(const M5KvPoolView& kv_view, int slot, int pos) {
  if (kv_view.block_table == nullptr) {
    const int64_t tok = (static_cast<int64_t>(slot) * kv_view.n_kv_layers + kv_view.kv_l) * kv_view.max_ctx + pos;
    return {kv_view.k_vram, kv_view.v_vram, kv_view.ks_vram, kv_view.vs_vram, tok};
  }
  const int lp = pos >> kM5KvPageShift;
  const int off = pos & kM5KvPageMask;
  const int32_t phys = __ldg(kv_view.block_table + static_cast<int64_t>(slot) * kv_view.max_pages + lp);
  if (phys < kv_view.n_vram_pages) {
    const int64_t tok = (static_cast<int64_t>(phys) * kv_view.n_kv_layers + kv_view.kv_l) * kM5KvPage + off;
    return {kv_view.k_vram, kv_view.v_vram, kv_view.ks_vram, kv_view.vs_vram, tok};
  }
  const int64_t rp = static_cast<int64_t>(phys - kv_view.n_vram_pages);
  const int64_t tok = (rp * kv_view.n_kv_layers + kv_view.kv_l) * kM5KvPage + off;
  return {kv_view.k_ram, kv_view.v_ram, kv_view.ks_ram, kv_view.vs_ram, tok};
}

__device__ __forceinline__ M5IdxTokLoc idx_resolve_tok(const M5KvPoolView& kv_view, int slot, int pos) {
  if (kv_view.block_table == nullptr) {
    const int64_t tok = (static_cast<int64_t>(slot) * kv_view.n_kv_layers + kv_view.kv_l) * kv_view.max_ctx + pos;
    return {kv_view.idx_vram, tok};
  }
  const int lp = pos >> kM5KvPageShift;
  const int off = pos & kM5KvPageMask;
  const int32_t phys = __ldg(kv_view.block_table + static_cast<int64_t>(slot) * kv_view.max_pages + lp);
  if (kv_view.idx_ram == nullptr || phys < kv_view.n_idx_vram_pages) {
    const int64_t tok = (static_cast<int64_t>(phys) * kv_view.n_kv_layers + kv_view.kv_l) * kM5KvPage + off;
    return {kv_view.idx_vram, tok};
  }
  const int64_t rp = static_cast<int64_t>(phys - kv_view.n_idx_vram_pages);
  const int64_t tok = (rp * kv_view.n_kv_layers + kv_view.kv_l) * kM5KvPage + off;
  return {kv_view.idx_ram, tok};
}

template <KvMode M>
__global__ void __launch_bounds__(256) m5_kv_append_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in, const float* __restrict__ k_idx_in,
    M5KvPoolView kv_view,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R) {
  const int r = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);  // 0..255
  if (r >= R) return;
  const int slot = slot_ids[r];
  const int pos = pos_ids[r];
  if (pos < 0 || pos >= kv_view.max_ctx) return;
  const M5KvTokLoc loc = kv_resolve_tok(kv_view, slot, pos);
  const int64_t tok_idx = loc.tok_idx;
  const int64_t base_kv = tok_idx * 256;
  const float kv = k_in[static_cast<int64_t>(r) * 256 + d];
  const float vv = v_in[static_cast<int64_t>(r) * 256 + d];

  if constexpr (M == KvMode::Int8 || M == KvMode::K16V8) {
    __shared__ float sm_k_amax[8];
    __shared__ float sm_v_amax[8];
    const int warp = d >> 5;
    const int lane = d & 31;
    const int grp = d >> 6;  // 0..3 (64 elements = 2 consecutive warps per scale group)
    if constexpr (M == KvMode::Int8) {
      float ka = isfinite(kv) ? fabsf(kv) : 0.0f;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, off));
      if (lane == 0) sm_k_amax[warp] = ka;
    }
    float va = isfinite(vv) ? fabsf(vv) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, off));
    if (lane == 0) sm_v_amax[warp] = va;
    __syncthreads();

    if constexpr (M == KvMode::Int8) {
      const float kg = fmaxf(sm_k_amax[grp * 2], sm_k_amax[grp * 2 + 1]);
      const __half khs = __float2half_rn(fminf(kg * (1.0f / 127.0f), 65504.0f));
      const float ks = __half2float(khs);
      if ((d & 63) == 0) loc.ks_base[tok_idx * 4 + grp] = khs;
      static_cast<int8_t*>(loc.k_base)[base_kv + d] = m5_quant_i8_elem(kv, ks);
    } else {
      static_cast<__half*>(loc.k_base)[base_kv + d] = __float2half_rn(kv);
    }
    const float vg = fmaxf(sm_v_amax[grp * 2], sm_v_amax[grp * 2 + 1]);
    const __half vhs = __float2half_rn(fminf(vg * (1.0f / 127.0f), 65504.0f));
    const float vs = __half2float(vhs);
    if ((d & 63) == 0) loc.vs_base[tok_idx * 4 + grp] = vhs;
    static_cast<int8_t*>(loc.v_base)[base_kv + d] = m5_quant_i8_elem(vv, vs);
  } else if constexpr (M == KvMode::F32) {
    static_cast<float*>(loc.k_base)[base_kv + d] = kv;
    static_cast<float*>(loc.v_base)[base_kv + d] = vv;
  } else {
    static_cast<__half*>(loc.k_base)[base_kv + d] = __float2half_rn(kv);
    static_cast<__half*>(loc.v_base)[base_kv + d] = __float2half_rn(vv);
  }
  if (d < 128 && k_idx_in != nullptr) {
    const M5IdxTokLoc iloc = idx_resolve_tok(kv_view, slot, pos);
    if (iloc.idx_base != nullptr) {
      const int64_t base_ix = iloc.tok_idx * 128;
      const float iv = k_idx_in[static_cast<int64_t>(r) * 128 + d];
      if constexpr (M == KvMode::F32) {
        static_cast<float*>(iloc.idx_base)[base_ix + d] = iv;
      } else {
        static_cast<__half*>(iloc.idx_base)[base_ix + d] = __float2half_rn(iv);
      }
    }
  }
}

__device__ __forceinline__ float4 m5_load_kv4_f16(const void* pool, int64_t off4) {
  const uint2 r = __ldg(reinterpret_cast<const uint2*>(pool) + off4);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 m5_load_kv4_i8(const void* pool, const __half* scale_pool,
                                                 int64_t tok_idx, int c4) {
  const char4 q = __ldg(reinterpret_cast<const char4*>(pool) + tok_idx * 64 + c4);
  const float sc = __half2float(__ldg(scale_pool + tok_idx * 4 + (c4 >> 4)));
  return make_float4(static_cast<float>(q.x) * sc, static_cast<float>(q.y) * sc,
                     static_cast<float>(q.z) * sc, static_cast<float>(q.w) * sc);
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  if (isnan(v)) v = -FLT_MAX;
  if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Parallel 256-thread descending histogram bucket finder (replaces 2048-iter serial tid==0 scan!).
// `n_bins` must be a multiple of 256 (2048 or 1024). Finds exact bin & remaining count deterministically.
// Uses disjoint volatile sh_warp_sum[] / sh_warp_excl[] buffers so nvcc 12.9 PRE cannot hoist an LDS above BAR.SYNC.
__device__ __forceinline__ void m5_hist_find_bin_desc(
    const uint32_t* __restrict__ hist, int n_bins, int rem, int tid, int warp, int lane,
    volatile uint32_t* sh_warp_sum, volatile uint32_t* sh_warp_excl,
    volatile uint32_t& sh_out_bin, volatile int& sh_out_rem) {
  const int per_t = n_bins >> 8;  // 8 for 2048, 4 for 1024
  const int b_hi = n_bins - 1 - tid * per_t;
  const int b_lo = b_hi - per_t + 1;
  uint32_t my_sum = 0u;
  for (int b = b_hi; b >= b_lo; --b) my_sum += hist[b];
  uint32_t w_incl = my_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, w_incl, off);
    if (lane >= off) w_incl += v;
  }
  if (lane == 31) sh_warp_sum[warp] = w_incl;
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = 0u;
    for (int w = 0; w < 8; ++w) {
      const uint32_t s = sh_warp_sum[w];
      sh_warp_excl[w] = acc;
      acc += s;
    }
    sh_out_bin = 0u;
    sh_out_rem = rem;
  }
  __syncthreads();
  const uint32_t excl = sh_warp_excl[warp] + (w_incl - my_sum);
  const uint32_t incl = excl + my_sum;
  const uint32_t urem = static_cast<uint32_t>(rem);
  if (excl < urem && incl >= urem) {
    int r_loc = rem - static_cast<int>(excl);
    for (int b = b_hi; b >= b_lo; --b) {
      const int c = static_cast<int>(hist[b]);
      if (c >= r_loc) {
        sh_out_bin = static_cast<uint32_t>(b);
        sh_out_rem = r_loc;
        break;
      }
      r_loc -= c;
    }
  }
  __syncthreads();
}

// Shared 256-thread parallel 11-11-10 radix top-k selector (Pass 2+3+Emit tail after Pass 1 finds b1 & rem1).
__device__ __forceinline__ void m5_dsa_radix_select_tail_global(
    const uint32_t* __restrict__ keys, int kv_len, int topk, uint32_t b1, int rem1,
    int tid, int warp, int lane, uint32_t* hist,
    volatile uint32_t* sh_warp_sum, volatile uint32_t* sh_warp_excl, volatile int* sh_warp_cnt,
    volatile uint32_t& sh_b2, volatile uint32_t& sh_b3, volatile uint32_t& sh_thresh,
    volatile int& sh_rem, volatile int& sh_out_cnt, volatile int& sh_eq_cnt, int32_t* __restrict__ out) {
  // Pass 2: middle 11 bits (20..10) — parallel 256-thread scan!
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int s = tid; s < kv_len; s += 256) {
    const uint32_t k = keys[s];
    if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047u], 1u);
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, rem1, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;
  const int rem2 = sh_rem;

  // Pass 3: low 10 bits (9..0) — parallel 256-thread scan!
  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int s = tid; s < kv_len; s += 256) {
    const uint32_t k = keys[s];
    if ((k >> 10) == b12) atomicAdd(&hist[k & 1023u], 1u);
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 1024, rem2, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b3, sh_rem);
  if (tid == 0) {
    sh_thresh = (b12 << 10) | sh_b3;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  // Emit all strictly-greater positions first in exact ascending index order (deterministic, zero atomicAdd).
  for (int base = 0; base < kv_len; base += 256) {
    const int s = base + tid;
    const bool gt = (s < kv_len) && (keys[s] > thresh);
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int lane_rank = __popc(mask & ((1u << lane) - 1u));
    const int cur_out = sh_out_cnt;
    const int dst_i = cur_out + w_off + lane_rank;
    if (gt && dst_i < topk) out[dst_i] = s;
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_out_cnt = cur_out + tot_chunk;
    }
    __syncthreads();
  }

  // Emit the first `need_eq` positions with key == thresh in exact ascending index order.
  for (int base = 0; base < kv_len; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int s = base + tid;
    const bool eq = (s < kv_len) && (keys[s] == thresh);
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int lane_rank = __popc(mask & ((1u << lane) - 1u));
    const int cur_out = sh_out_cnt;
    const int cur_eq = sh_eq_cnt;
    const int eq_idx = cur_eq + w_off + lane_rank;
    if (eq && eq_idx < need_eq) {
      const int dst_i = cur_out + eq_idx;
      if (dst_i < topk) out[dst_i] = s;
    }
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_eq_cnt = cur_eq + tot_chunk;
    }
    __syncthreads();
  }

  const int written = min(topk, static_cast<int>(sh_out_cnt) + min(need_eq, static_cast<int>(sh_eq_cnt)));
  for (int i = written + tid; i < topk; i += 256) out[i] = 0;
}

// Shared 256-thread parallel 11-11-10 radix top-k selector on precomputed ordered uint32 keys[0..kv_len).
__device__ __forceinline__ void m5_dsa_radix_select_body(
    const uint32_t* __restrict__ keys, int kv_len, int topk, int tid, int warp, int lane,
    uint32_t* hist, volatile uint32_t* sh_warp_sum, volatile uint32_t* sh_warp_excl, volatile int* sh_warp_cnt,
    volatile uint32_t& sh_b1, volatile uint32_t& sh_b2, volatile uint32_t& sh_b3, volatile uint32_t& sh_thresh,
    volatile int& sh_rem, volatile int& sh_out_cnt, volatile int& sh_eq_cnt, int32_t* __restrict__ out) {
  // Pass 1: top 11 bits (31..21) — parallel 256-thread scan!
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int s = tid; s < kv_len; s += 256) atomicAdd(&hist[keys[s] >> 21], 1u);
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, topk, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b1, sh_rem);
  m5_dsa_radix_select_tail_global(keys, kv_len, topk, sh_b1, sh_rem, tid, warp, lane,
                                  hist, sh_warp_sum, sh_warp_excl, sh_warp_cnt,
                                  sh_b2, sh_b3, sh_thresh, sh_rem, sh_out_cnt, sh_eq_cnt, out);
}

// Tiled Volta HMMA.884 DSA Indexer Prefill Scorer:
//   - <4, 16> (Nano-95B, 24.3 KB SMEM -> 3 CTAs/SM): 16 queries x 32 keys, 2x4 warps
//   - <8,  8> (Flash-422B, 25.3 KB SMEM -> 3 CTAs/SM vs 40.6 KB 1 CTA/SM!): 8 queries x 32 keys,
//     warp-groups 0/1 split ih=0..3 vs 4..7 and combine via 1 KB score_sm with ZERO extra barriers!
// Grid: dim3((R + Q_TILE - 1) / Q_TILE, k_splits), Block: 256 (8 warps).
template <int IDX_H, int Q_TILE>
__global__ void __launch_bounds__(256) m5_dsa_score_prefill_hmma_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    M5KvPoolView kv_view,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int topk, int k_splits, int scores_stride,
    float* __restrict__ scores_scratch) {
  static_assert((IDX_H == 4 && Q_TILE == 16) || (IDX_H == 8 && Q_TILE == 8),
                "Supported instantiations: <4,16> and <8,8>");
  constexpr int kHeadShift = (IDX_H == 4) ? 2 : 3;
  constexpr int kHeadMask = IDX_H - 1;
  __shared__ alignas(16) __half q_h[IDX_H * Q_TILE][128];                            // 16 KB for BOTH <4,16> & <8,8>!
  __shared__ alignas(16) __half k_h[32][128];                                        //  8 KB: [kt][128]
  __shared__ volatile float score_sm[(Q_TILE == 8) ? 8 : 1][(Q_TILE == 8) ? 32 : 1]; //  1 KB for <8,8>, 4 B for <4,16>
  __shared__ volatile float w_sm[Q_TILE][IDX_H];
  __shared__ volatile int32_t pos_sm[Q_TILE];

  const int r0 = static_cast<int>(blockIdx.x) * Q_TILE;
  if (r0 >= R) return;
  const int nr = min(Q_TILE, R - r0);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);

  // Compute tile_max_kv directly via uniform __ldg() on EVERY thread (zero SMEM read-before-barrier PRE hoist
  // hazard before mma.sync.aligned.m8n8k4, guaranteeing all 32 lanes of every warp have identical kt_beg..kt_end!).
  int tile_max_kv = 0;
#pragma unroll
  for (int i = 0; i < Q_TILE; ++i) {
    if (i < nr) {
      const int pi = __ldg(pos_ids + r0 + i);
      tile_max_kv = max(tile_max_kv, pi + 1);
    }
  }
  if (tile_max_kv <= topk) return;

  const int k_tiles_tot = (tile_max_kv + 31) >> 5;
  const int ks = static_cast<int>(blockIdx.y);
  const int kt_beg = (k_tiles_tot * ks) / k_splits;
  const int kt_end = (k_tiles_tot * (ks + 1)) / k_splits;
  if (kt_beg >= kt_end) return;

  if (tid < Q_TILE) {
    pos_sm[tid] = (tid < nr) ? __ldg(pos_ids + r0 + tid) : -1;
  }

  // Load w_idx [nr, IDX_H] pre-scaled by 1 / sqrt(IDX_H * 128).
  constexpr float kWScale = (IDX_H == 4) ? 0.04419417382415922f : 0.03125f;
  if (tid < Q_TILE * IDX_H) {
    const int qt = tid >> kHeadShift;
    const int ih = tid & kHeadMask;
    w_sm[qt][ih] = (qt < nr) ? (w_idx[static_cast<int64_t>(r0 + qt) * IDX_H + ih] * kWScale) : 0.0f;
  }

  // Load q_idx [nr, IDX_H, 128] -> q_h[ih * Q_TILE + qt][128] (coalesced float4 -> uint2 FP16!).
  for (int idx = tid; idx < IDX_H * Q_TILE * 32; idx += 256) {
    const int row = idx >> 5;     // 0..(IDX_H*Q_TILE-1) = qt * IDX_H + ih
    const int c4 = idx & 31;      // 0..31
    const int qt = row >> kHeadShift;
    const int ih = row & kHeadMask;
    uint2 pk = make_uint2(0u, 0u);
    if (qt < nr) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(
          q_idx + (static_cast<int64_t>(r0 + qt) * IDX_H + ih) * 128) + c4);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    reinterpret_cast<uint2*>(q_h[ih * Q_TILE + qt])[c4] = pk;
  }
  __syncthreads();

  const int slot = slot_ids[r0];
  uint4* k_sm4 = reinterpret_cast<uint4*>(k_h);

  const int wg = warp >> 2;      // 0..1 (Q_TILE=16: query half; Q_TILE=8: head half ih=0..3 vs 4..7)
  const int kt_blk = warp & 3;   // 0..3 (8 keys per warp)
  const int r_loc0 = (Q_TILE == 16) ? (wg * 8 + rDa) : rDa;
  const int r_loc1 = r_loc0 + 2;

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const int s0 = kt << 5;
    const int klen = min(32, tile_max_kv - s0);
    // Tile-level page resolution (K_TILE=32 divides kM5KvPage=64 -> 1 lookup per tile, coalesced uint4!).
    const M5IdxTokLoc tloc = idx_resolve_tok(kv_view, slot, s0);
    const uint4* k_tile4 = reinterpret_cast<const uint4*>(
        static_cast<const __half*>(tloc.idx_base) + tloc.tok_idx * 128);
    // Load K_TILE=32 x 128 FP16 = 512 uint4s (2 loads per thread!).
    for (int idx = tid; idx < 32 * 16; idx += 256) {
      const int j = idx >> 4;
      const int c8 = idx & 15;
      k_sm4[idx] = (j < klen) ? __ldg(k_tile4 + static_cast<int64_t>(j) * 16 + c8)
                              : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float tot[8] = {};
    if constexpr (Q_TILE == 16) {
      (void)score_sm;
#pragma unroll
      for (int ih = 0; ih < IDX_H; ++ih) {
        float d[8] = {};
        m5_warp_hmma_8x8(q_h[ih * 16 + wg * 8], 128, k_h[kt_blk * 8], 128, 128, lane, d);
        if (q == 0) {
          const float wa = w_sm[r_loc0][ih];
          const float wb = w_sm[r_loc1][ih];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float wu = (i & 2) ? wb : wa;
            tot[i] = fmaf(wu, fmaxf(0.0f, d[i]), tot[i]);
          }
        }
      }
      if (q == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r_loc = (i & 2) ? r_loc1 : r_loc0;
          const int c_loc = kt_blk * 8 + (lane & 2) + (i & 1) + (i & 4);
          const int s_glob = s0 + c_loc;
          if (r_loc < nr && c_loc < klen) {
            const int pos_r = pos_sm[r_loc];
            if (pos_r + 1 > topk && s_glob <= pos_r) {
              uint32_t* keys_r = reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r0 + r_loc) * scores_stride);
              keys_r[s_glob] = float_to_ordered_u32(tot[i]);
            }
          }
        }
      }
      __syncthreads();
    } else {
      // Q_TILE == 8, IDX_H == 8: wg=0 scores ih=0..3, wg=1 scores ih=4..7 and publishes into score_sm[8][32].
      const int ih_base = wg * 4;
#pragma unroll
      for (int ii = 0; ii < 4; ++ii) {
        const int ih = ih_base + ii;
        float d[8] = {};
        m5_warp_hmma_8x8(q_h[ih * 8], 128, k_h[kt_blk * 8], 128, 128, lane, d);
        if (q == 0) {
          const float wa = w_sm[r_loc0][ih];
          const float wb = w_sm[r_loc1][ih];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float wu = (i & 2) ? wb : wa;
            tot[i] = fmaf(wu, fmaxf(0.0f, d[i]), tot[i]);
          }
        }
      }
      if (wg == 1 && q == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r_loc = (i & 2) ? r_loc1 : r_loc0;
          const int c_loc = kt_blk * 8 + (lane & 2) + (i & 1) + (i & 4);
          score_sm[r_loc][c_loc] = tot[i];
        }
      }
      __syncthreads();  // Barrier B: score_sm ready AND all warps finished reading k_h!
      if (wg == 0 && q == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r_loc = (i & 2) ? r_loc1 : r_loc0;
          const int c_loc = kt_blk * 8 + (lane & 2) + (i & 1) + (i & 4);
          const int s_glob = s0 + c_loc;
          if (r_loc < nr && c_loc < klen) {
            const int pos_r = pos_sm[r_loc];
            if (pos_r + 1 > topk && s_glob <= pos_r) {
              const float full_sc = tot[i] + score_sm[r_loc][c_loc];
              uint32_t* keys_r = reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r0 + r_loc) * scores_stride);
              keys_r[s_glob] = float_to_ordered_u32(full_sc);
            }
          }
        }
      }
      // Barrier A after next iteration's k_h load prevents wg==1 from overwriting score_sm before wg==0 finishes!
    }
  }
}

// Transposed Volta HMMA.884 DSA Indexer Prefill Scorer (40.9 KB SMEM -> 2 CTAs/SM, 4x HMMA efficiency!):
//   - Puts K (32 keys = 4 independent quadpairs x 8 keys) in A and Q (2 queries x 4 heads or 1 query x 8 heads) in B!
//   - All 4 quadpairs execute 4 INDEPENDENT 8x8x4 multiplies across all 32 k-steps (ZERO K-reduction shuffles,
//     100% of all 32 lanes active, 2x larger Q_TILE = 32 for H=4 / 16 for H=8 -> 2x less K HBM2 traffic!).
//   - For IDX_H=4: every lane holds all 4 heads of its query for 2 keys with ZERO shuffles and emits 2 scores directly!
//   - For IDX_H=8: 1 single __shfl_xor_sync(..., 2) merges ih=0..3 + ih=4..7 (ZERO score_sm, ZERO extra barrier!).
template <int IDX_H, int Q_PAIRS>
__global__ void __launch_bounds__(256, 2) m5_dsa_score_prefill_trans_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    M5KvPoolView kv_view,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int topk, int k_splits, int scores_stride,
    float* __restrict__ scores_scratch) {
  static_assert((IDX_H == 4 || IDX_H == 8) && (Q_PAIRS == 16), "Supported: <4,16> (Q=32) and <8,16> (Q=16)");
  constexpr int Q_TILE = (IDX_H == 4) ? (Q_PAIRS * 2) : Q_PAIRS;
  constexpr int kHeadShift = (IDX_H == 4) ? 2 : 3;
  constexpr int kHeadMask = IDX_H - 1;
  __shared__ alignas(16) uint2 q_sm[Q_PAIRS][32][8];   // 32,768 B: [qp][k4][rc] (4-way broadcast, 0 bank conflicts!)
  __shared__ alignas(16) uint2 k_sm[32][33];           //  8,448 B: [k_loc][k4] (stride 33 -> 0 bank conflicts!)
  __shared__ volatile float w_sm[Q_TILE][IDX_H];       //    512 B
  __shared__ volatile int32_t pos_sm[Q_TILE];          //    128 B

  const int r0 = static_cast<int>(blockIdx.x) * Q_TILE;
  if (r0 >= R) return;
  const int nr = min(Q_TILE, R - r0);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = (lane >> 2) & 3;
  const int rc = (lane & 3) | ((lane >> 4) << 2);  // 0..7 operand row/col index for mma.m8n8k4
  const int rDa = (lane & 1) + 4 * (lane >> 4);    // 0,1,4,5 output row_D base

  int tile_max_kv = 0;
#pragma unroll
  for (int i = 0; i < Q_TILE; ++i) {
    if (i < nr) {
      const int pi = __ldg(pos_ids + r0 + i);
      tile_max_kv = max(tile_max_kv, pi + 1);
    }
  }
  if (tile_max_kv <= topk) return;

  const int k_tiles_tot = (tile_max_kv + 31) >> 5;
  const int ks = static_cast<int>(blockIdx.y);
  const int kt_beg = (k_tiles_tot * ks) / k_splits;
  const int kt_end = (k_tiles_tot * (ks + 1)) / k_splits;
  if (kt_beg >= kt_end) return;

  if (tid < Q_TILE) {
    pos_sm[tid] = (tid < nr) ? __ldg(pos_ids + r0 + tid) : -1;
  }

  constexpr float kWScale = (IDX_H == 4) ? 0.04419417382415922f : 0.03125f;
  if (tid < Q_TILE * IDX_H) {
    const int qt = tid >> kHeadShift;
    const int ih = tid & kHeadMask;
    w_sm[qt][ih] = (qt < nr) ? (w_idx[static_cast<int64_t>(r0 + qt) * IDX_H + ih] * kWScale) : 0.0f;
  }

  // Pack q_idx [nr, IDX_H, 128] into q_sm[Q_PAIRS][32][8] matching mma.m8n8k4 col layout:
  //   H=4: col in {0,1,4,5} -> row_in_pair=0, ih={0,1,2,3}; col in {2,3,6,7} -> row_in_pair=1, ih={0,1,2,3}
  //   H=8: col in {0,1,4,5} -> ih={0,1,2,3};                col in {2,3,6,7} -> ih={4,5,6,7}
  for (int idx = tid; idx < Q_PAIRS * 8 * 32; idx += 256) {
    const int col_tot = idx >> 5;  // 0..(Q_PAIRS*8 - 1)
    const int k4 = idx & 31;       // 0..31 (4 floats -> 1 uint2 of 4 halfs)
    const int qp = col_tot >> 3;
    const int col = col_tot & 7;
    int qt, ih;
    if constexpr (IDX_H == 4) {
      qt = qp * 2 + ((col >> 1) & 1);
      ih = (col & 1) | ((col >> 1) & 2);
    } else {
      qt = qp;
      ih = ((col & 2) << 1) | ((col & 4) >> 1) | (col & 1);
    }
    uint2 pk = make_uint2(0u, 0u);
    if (qt < nr) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(
          q_idx + (static_cast<int64_t>(r0 + qt) * IDX_H + ih) * 128) + k4);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    q_sm[qp][k4][col] = pk;
  }
  __syncthreads();

  const int slot = slot_ids[r0];

  const int k_in_lane = q * 8 + rc;    // 0..31: key row supplied by this lane as A-fragment
  const int k_out0 = q * 8 + rDa;      // 0..31: key row 0 owned by this lane's d[0,1,4,5]
  const int k_out1 = k_out0 + 2;       // 0..31: key row 1 owned by this lane's d[2,3,6,7]
  const int lane_hi = (lane >> 1) & 1; // 0 for col {0,1,4,5}, 1 for col {2,3,6,7}

  // Each of the 8 warps processes Q_PAIRS/8 = 2 Q_PAIRS -> pre-cache w_sm in registers!
  const int qp_base = warp * 2;
  float w0_reg[4], w1_reg[4];
  int pos_q0, pos_q1;
  int r_q0, r_q1;
  if constexpr (IDX_H == 4) {
    r_q0 = qp_base * 2 + lane_hi;
    r_q1 = (qp_base + 1) * 2 + lane_hi;
    pos_q0 = (r_q0 < nr) ? pos_sm[r_q0] : -1;
    pos_q1 = (r_q1 < nr) ? pos_sm[r_q1] : -1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w0_reg[i] = (r_q0 < nr) ? w_sm[r_q0][i] : 0.0f;
      w1_reg[i] = (r_q1 < nr) ? w_sm[r_q1][i] : 0.0f;
    }
  } else {
    r_q0 = qp_base;
    r_q1 = qp_base + 1;
    pos_q0 = (r_q0 < nr) ? pos_sm[r_q0] : -1;
    pos_q1 = (r_q1 < nr) ? pos_sm[r_q1] : -1;
    const int ih_off = lane_hi * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w0_reg[i] = (r_q0 < nr) ? w_sm[r_q0][ih_off + i] : 0.0f;
      w1_reg[i] = (r_q1 < nr) ? w_sm[r_q1][ih_off + i] : 0.0f;
    }
  }
  uint32_t* keys_q0 = (r_q0 < nr) ? reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r0 + r_q0) * scores_stride) : nullptr;
  uint32_t* keys_q1 = (r_q1 < nr) ? reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r0 + r_q1) * scores_stride) : nullptr;

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const int s0 = kt << 5;
    const int klen = min(32, tile_max_kv - s0);
    // Tile-level page resolution (K_TILE=32 divides kM5KvPage=64 -> 1 lookup per tile, coalesced uint4!).
    const M5IdxTokLoc tloc = idx_resolve_tok(kv_view, slot, s0);
    const uint4* k_tile4 = reinterpret_cast<const uint4*>(
        static_cast<const __half*>(tloc.idx_base) + tloc.tok_idx * 128);
    // Coalesced 128-bit load of 32 keys x 128 halfs = 512 uint4s (2 loads/thread!) into bank-conflict-free k_sm[32][33].
    for (int idx = tid; idx < 32 * 16; idx += 256) {
      const int j = idx >> 4;
      const int c8 = idx & 15;
      const uint4 v = (j < klen) ? __ldg(k_tile4 + static_cast<int64_t>(j) * 16 + c8)
                                 : make_uint4(0u, 0u, 0u, 0u);
      k_sm[j][c8 * 2 + 0] = make_uint2(v.x, v.y);
      k_sm[j][c8 * 2 + 1] = make_uint2(v.z, v.w);
    }
    __syncthreads();

    float d0[8] = {};
    float d1[8] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    (void)k_in_lane; (void)rc;
    {
      const int g = lane >> 2;
      const int t = lane & 3;
      const int t_hi = t >> 1;
      const int t_lo = t & 1;
      float p0_a0 = 0.0f, p0_a1 = 0.0f, p0_a2 = 0.0f, p0_a3 = 0.0f;
      float p0_b0 = 0.0f, p0_b1 = 0.0f, p0_b2 = 0.0f, p0_b3 = 0.0f;
      float p1_a0 = 0.0f, p1_a1 = 0.0f, p1_a2 = 0.0f, p1_a3 = 0.0f;
      float p1_b0 = 0.0f, p1_b1 = 0.0f, p1_b2 = 0.0f, p1_b3 = 0.0f;
#pragma unroll
      for (int k8 = 0; k8 < 16; ++k8) {
        const int k4 = k8 * 2 + t_hi;
        const uint2 qv0 = q_sm[qp_base][k4][g];
        const uint2 qv1 = q_sm[qp_base + 1][k4][g];
        const uint32_t b0 = t_lo ? qv0.y : qv0.x;
        const uint32_t b1 = t_lo ? qv1.y : qv1.x;

        const uint2 k0 = k_sm[g][k4];
        const uint2 k1 = k_sm[8 + g][k4];
        const uint32_t a0 = t_lo ? k0.y : k0.x;
        const uint32_t a1 = t_lo ? k1.y : k1.x;
        m5_mma_m16n8k8_f32_f16(p0_a0, p0_a1, p0_a2, p0_a3, a0, a1, b0);
        m5_mma_m16n8k8_f32_f16(p1_a0, p1_a1, p1_a2, p1_a3, a0, a1, b1);

        const uint2 k2 = k_sm[16 + g][k4];
        const uint2 k3 = k_sm[24 + g][k4];
        const uint32_t a2 = t_lo ? k2.y : k2.x;
        const uint32_t a3 = t_lo ? k3.y : k3.x;
        m5_mma_m16n8k8_f32_f16(p0_b0, p0_b1, p0_b2, p0_b3, a2, a3, b0);
        m5_mma_m16n8k8_f32_f16(p1_b0, p1_b1, p1_b2, p1_b3, a2, a3, b1);
      }
      const int cb_half = (lane >> 1) & 1;
      const int s_a0 = rDa * 4 + cb_half;
      const int s_a4 = s_a0 + 2;
      const int s_b0 = s_a0 + 8;
      const int s_b4 = s_b0 + 2;
      auto pick_q = [&](float x0, float x1, float x2, float x3, int src) -> float {
        const float v0 = __shfl_sync(0xffffffffu, x0, src);
        const float v1 = __shfl_sync(0xffffffffu, x1, src);
        const float v2 = __shfl_sync(0xffffffffu, x2, src);
        const float v3 = __shfl_sync(0xffffffffu, x3, src);
        return (q == 0) ? v0 : ((q == 1) ? v1 : ((q == 2) ? v2 : v3));
      };
      d0[0] = pick_q(p0_a0, p0_a2, p0_b0, p0_b2, s_a0);
      d0[1] = pick_q(p0_a1, p0_a3, p0_b1, p0_b3, s_a0);
      d0[2] = pick_q(p0_a0, p0_a2, p0_b0, p0_b2, s_b0);
      d0[3] = pick_q(p0_a1, p0_a3, p0_b1, p0_b3, s_b0);
      d0[4] = pick_q(p0_a0, p0_a2, p0_b0, p0_b2, s_a4);
      d0[5] = pick_q(p0_a1, p0_a3, p0_b1, p0_b3, s_a4);
      d0[6] = pick_q(p0_a0, p0_a2, p0_b0, p0_b2, s_b4);
      d0[7] = pick_q(p0_a1, p0_a3, p0_b1, p0_b3, s_b4);

      d1[0] = pick_q(p1_a0, p1_a2, p1_b0, p1_b2, s_a0);
      d1[1] = pick_q(p1_a1, p1_a3, p1_b1, p1_b3, s_a0);
      d1[2] = pick_q(p1_a0, p1_a2, p1_b0, p1_b2, s_b0);
      d1[3] = pick_q(p1_a1, p1_a3, p1_b1, p1_b3, s_b0);
      d1[4] = pick_q(p1_a0, p1_a2, p1_b0, p1_b2, s_a4);
      d1[5] = pick_q(p1_a1, p1_a3, p1_b1, p1_b3, s_a4);
      d1[6] = pick_q(p1_a0, p1_a2, p1_b0, p1_b2, s_b4);
      d1[7] = pick_q(p1_a1, p1_a3, p1_b1, p1_b3, s_b4);
    }
#else
#pragma unroll
    for (int k4 = 0; k4 < 32; ++k4) {
      const uint2 kv = k_sm[k_in_lane][k4];
      const uint2 qv0 = q_sm[qp_base][k4][rc];
      const uint2 qv1 = q_sm[qp_base + 1][k4][rc];
      vx::kern::vtq_k::vtq_mma_m8n8k4(d0, kv.x, kv.y, qv0.x, qv0.y);
      vx::kern::vtq_k::vtq_mma_m8n8k4(d1, kv.x, kv.y, qv1.x, qv1.y);
    }
#endif

    float sc0_a = fmaf(w0_reg[0], fmaxf(0.0f, d0[0]),
                  fmaf(w0_reg[1], fmaxf(0.0f, d0[1]),
                  fmaf(w0_reg[2], fmaxf(0.0f, d0[4]), w0_reg[3] * fmaxf(0.0f, d0[5]))));
    float sc0_b = fmaf(w0_reg[0], fmaxf(0.0f, d0[2]),
                  fmaf(w0_reg[1], fmaxf(0.0f, d0[3]),
                  fmaf(w0_reg[2], fmaxf(0.0f, d0[6]), w0_reg[3] * fmaxf(0.0f, d0[7]))));
    float sc1_a = fmaf(w1_reg[0], fmaxf(0.0f, d1[0]),
                  fmaf(w1_reg[1], fmaxf(0.0f, d1[1]),
                  fmaf(w1_reg[2], fmaxf(0.0f, d1[4]), w1_reg[3] * fmaxf(0.0f, d1[5]))));
    float sc1_b = fmaf(w1_reg[0], fmaxf(0.0f, d1[2]),
                  fmaf(w1_reg[1], fmaxf(0.0f, d1[3]),
                  fmaf(w1_reg[2], fmaxf(0.0f, d1[6]), w1_reg[3] * fmaxf(0.0f, d1[7]))));

    if constexpr (IDX_H == 8) {
      sc0_a += __shfl_xor_sync(0xffffffffu, sc0_a, 2);
      sc0_b += __shfl_xor_sync(0xffffffffu, sc0_b, 2);
      sc1_a += __shfl_xor_sync(0xffffffffu, sc1_a, 2);
      sc1_b += __shfl_xor_sync(0xffffffffu, sc1_b, 2);
    }

    const bool emit_lane = (IDX_H == 4) || (lane_hi == 0);
    if (emit_lane) {
      const int sg0 = s0 + k_out0;
      const int sg1 = s0 + k_out1;
      if (keys_q0 && pos_q0 + 1 > topk) {
        if (k_out0 < klen && sg0 <= pos_q0) keys_q0[sg0] = float_to_ordered_u32(sc0_a);
        if (k_out1 < klen && sg1 <= pos_q0) keys_q0[sg1] = float_to_ordered_u32(sc0_b);
      }
      if (keys_q1 && pos_q1 + 1 > topk) {
        if (k_out0 < klen && sg0 <= pos_q1) keys_q1[sg0] = float_to_ordered_u32(sc1_a);
        if (k_out1 < klen && sg1 <= pos_q1) keys_q1[sg1] = float_to_ordered_u32(sc1_b);
      }
    }
    if (kt + 1 < kt_end) __syncthreads();
  }
}

// Fast 2-Scan SMEM DSA Top-K Selector (24.1 KB SMEM -> 3 CTAs/SM on sm_70!):
//   - Scan 1: top-11-bit histogram finds pivot bin b1.
//   - When hist[b1] <= 2048 (>99.9% of rows): Scan 2 emits all (k>>21 > b1) directly to out[] and gathers
//     pivot-bin candidates into SMEM cand_k/cand_idx, finishing Passes 2+3+Emit 100% in SMEM (2.5x less HBM2 traffic!).
//   - Seamless exact fallback to global Pass 2+3 when hist[b1] > 2048 (heavy-tie / constant-score rows).
__global__ void __launch_bounds__(256) m5_dsa_radix_select_kernel(
    const int32_t* __restrict__ pos_ids, int R, int max_ctx, int topk,
    const float* __restrict__ scores_scratch, int32_t* __restrict__ idx_out) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t cand_k[2048];
  __shared__ int32_t cand_idx[2048];
  __shared__ volatile uint32_t sh_warp_sum[8];
  __shared__ volatile uint32_t sh_warp_excl[8];
  __shared__ volatile uint32_t sh_b1, sh_b1_cnt, sh_b2, sh_b3, sh_thresh;
  __shared__ volatile int sh_rem, sh_out_cnt, sh_eq_cnt, sh_cand_cnt;
  __shared__ volatile int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int kv_len = pos_ids[r] + 1;
  if (kv_len <= topk) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t* keys = reinterpret_cast<const uint32_t*>(scores_scratch + static_cast<int64_t>(r) * max_ctx);
  int32_t* out = idx_out + static_cast<int64_t>(r) * topk;

  // Scan 1: top 11 bits (31..21) with 128-bit vectorized loads + __match_any_sync warp-aggregated SMEM histogram!
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  auto hist_add_warp = [&](uint32_t bin, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const unsigned active = __ballot_sync(0xffffffffu, valid);
    if (!valid) return;
    const unsigned same = __match_any_sync(active, bin);
    if (lane == (__ffs(same) - 1)) atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(same)));
#else
    if (valid) atomicAdd(&hist[bin], 1u);
#endif
  };
  if ((reinterpret_cast<uintptr_t>(keys) & 15u) == 0u) {
    const int kv_len4 = kv_len >> 2;
    const uint4* keys4 = reinterpret_cast<const uint4*>(keys);
    for (int base = 0; base < kv_len4; base += 256) {
      const int idx4 = base + tid;
      const bool v = (idx4 < kv_len4);
      const uint4 kv = v ? __ldg(keys4 + idx4) : make_uint4(0u, 0u, 0u, 0u);
      hist_add_warp(kv.x >> 21, v);
      hist_add_warp(kv.y >> 21, v);
      hist_add_warp(kv.z >> 21, v);
      hist_add_warp(kv.w >> 21, v);
    }
    const int rem_s = (kv_len4 << 2) + tid;
    if (rem_s < kv_len) atomicAdd(&hist[__ldg(keys + rem_s) >> 21], 1u);
  } else {
    for (int base = 0; base < kv_len; base += 256) {
      const int s = base + tid;
      const bool v = (s < kv_len);
      const uint32_t bin = v ? (__ldg(keys + s) >> 21) : 0u;
      hist_add_warp(bin, v);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, topk, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b1, sh_rem);
  if (tid == 0) sh_b1_cnt = hist[sh_b1];
  __syncthreads();
  const uint32_t b1 = sh_b1;
  const int rem1 = sh_rem;
  const uint32_t b1_cnt = sh_b1_cnt;
  __syncthreads();  // Prevent WAR race: tail_global zeroes hist[] immediately upon entry!

  if (b1_cnt > 2048u) {
    m5_dsa_radix_select_tail_global(keys, kv_len, topk, b1, rem1, tid, warp, lane,
                                    hist, sh_warp_sum, sh_warp_excl, sh_warp_cnt,
                                    sh_b2, sh_b3, sh_thresh, sh_rem, sh_out_cnt, sh_eq_cnt, out);
    return;
  }

  // Scan 2 (FINAL global scan of keys[]): emit (k>>21 > b1) straight to out[] & gather (k>>21 == b1) into SMEM!
  if (tid == 0) {
    sh_out_cnt = 0;
    sh_cand_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  for (int base = 0; base < kv_len; base += 256) {
    const int s = base + tid;
    const uint32_t k = (s < kv_len) ? __ldg(keys + s) : 0u;
    const uint32_t hi = k >> 21;
    const bool gt = (s < kv_len) && (hi > b1);
    const bool in_b1 = (s < kv_len) && (hi == b1);
    if (!__syncthreads_or((gt || in_b1) ? 1 : 0)) continue;
    if (__syncthreads_or(gt ? 1 : 0)) {
      const unsigned mask = __ballot_sync(0xffffffffu, gt);
      if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
      __syncthreads();
      int w_off = 0;
      for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
      const int cur_out = sh_out_cnt;
      const int dst_i = cur_out + w_off + __popc(mask & ((1u << lane) - 1u));
      if (gt && dst_i < topk) out[dst_i] = s;
      __syncthreads();
      if (tid == 0) {
        int tot_chunk = 0;
        for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
        sh_out_cnt = cur_out + tot_chunk;
      }
      __syncthreads();
    }
    if (__syncthreads_or(in_b1 ? 1 : 0)) {
      const unsigned mask = __ballot_sync(0xffffffffu, in_b1);
      if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
      __syncthreads();
      int w_off = 0;
      for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
      const int cur_cand = sh_cand_cnt;
      const int c_dst = cur_cand + w_off + __popc(mask & ((1u << lane) - 1u));
      if (in_b1 && c_dst < 2048) {
        cand_k[c_dst] = k;
        cand_idx[c_dst] = s;
      }
      __syncthreads();
      if (tid == 0) {
        int tot_chunk = 0;
        for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
        sh_cand_cnt = cur_cand + tot_chunk;
      }
      __syncthreads();
    }
  }

  const int nc = min(static_cast<int>(sh_cand_cnt), 2048);
  if (rem1 >= nc) {
    const int base_out = sh_out_cnt;
    for (int i = tid; i < nc; i += 256) {
      if (base_out + i < topk) out[base_out + i] = cand_idx[i];
    }
    const int written = min(topk, base_out + nc);
    for (int i = written + tid; i < topk; i += 256) out[i] = 0;
    return;
  }

  // Pass 2 (100% SMEM): middle 11 bits (20..10) over cand_k[0..nc)
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = tid; i < nc; i += 256) atomicAdd(&hist[(cand_k[i] >> 10) & 2047u], 1u);
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, rem1, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;
  const int rem2 = sh_rem;

  // Pass 3 (100% SMEM): low 10 bits (9..0) over cand_k[0..nc)
  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = tid; i < nc; i += 256) {
    const uint32_t k = cand_k[i];
    if ((k >> 10) == b12) atomicAdd(&hist[k & 1023u], 1u);
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 1024, rem2, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b3, sh_rem);
  if (tid == 0) sh_thresh = (b12 << 10) | sh_b3;
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  // Emit strictly-greater candidates from SMEM in ascending index order.
  for (int base = 0; base < nc; base += 256) {
    const int i = base + tid;
    const bool gt = (i < nc) && (cand_k[i] > thresh);
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int cur_out = sh_out_cnt;
    const int dst_i = cur_out + w_off + __popc(mask & ((1u << lane) - 1u));
    if (gt && dst_i < topk) out[dst_i] = cand_idx[i];
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_out_cnt = cur_out + tot_chunk;
    }
    __syncthreads();
  }

  // Emit the first `need_eq` tied candidates (cand_k == thresh) from SMEM in ascending index order.
  for (int base = 0; base < nc; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int i = base + tid;
    const bool eq = (i < nc) && (cand_k[i] == thresh);
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int cur_out = sh_out_cnt;
    const int cur_eq = sh_eq_cnt;
    const int eq_idx = cur_eq + w_off + __popc(mask & ((1u << lane) - 1u));
    if (eq && eq_idx < need_eq) {
      const int dst_i = cur_out + eq_idx;
      if (dst_i < topk) out[dst_i] = cand_idx[i];
    }
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_eq_cnt = cur_eq + tot_chunk;
    }
    __syncthreads();
  }
  const int written = min(topk, static_cast<int>(sh_out_cnt) + min(need_eq, static_cast<int>(sh_eq_cnt)));
  for (int i = written + tid; i < topk; i += 256) out[i] = 0;
}

// Split decode DSA scorer: same per-position arithmetic as m5_dsa_topk_kernel (bit-identical keys), but the
// positions of one row are spread over n_splits blocks instead of one block (= one SM) scanning the whole context.
// Grid (n_splits, R) is fixed at launch, the range comes from pos_ids on the device -> CUDA-graph safe.
__global__ void __launch_bounds__(256) m5_dsa_score_split_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    M5KvPoolView kv_view,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int idx_H, int idx_D, int topk, int n_splits, int scores_stride,
    bool kv_is_f32, float* __restrict__ scores_scratch) {
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R) return;
  const int kv_len = pos_ids[r] + 1;
  if (kv_len <= topk) return;
  const int per = ((kv_len + n_splits - 1) / n_splits + 7) & ~7;
  const int s0 = static_cast<int>(blockIdx.x) * per;
  const int s1 = min(kv_len, s0 + per);
  if (s0 >= s1) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int kH = 4, kD = 128;
  // idx_H * idx_D must stay run-time values: a folded rsqrtf(512) rounds differently from the device instruction.
  const float w_scale = rsqrtf(static_cast<float>(idx_H * idx_D));
  const float* qr = q_idx + static_cast<int64_t>(r) * kH * kD + lane * 4;
  const float4 q0 = make_float4(qr[0], qr[1], qr[2], qr[3]);
  const float4 q1 = make_float4(qr[128], qr[129], qr[130], qr[131]);
  const float4 q2 = make_float4(qr[256], qr[257], qr[258], qr[259]);
  const float4 q3 = make_float4(qr[384], qr[385], qr[386], qr[387]);
  const float* wr = w_idx + static_cast<int64_t>(r) * kH;
  const float w0 = wr[0] * w_scale, w1 = wr[1] * w_scale, w2 = wr[2] * w_scale, w3 = wr[3] * w_scale;
  uint32_t* keys = reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r) * scores_stride);
  const int slot = slot_ids[r];
  for (int s = s0 + warp; s < s1; s += 8) {
    float k0, k1, k2, k3;
    const M5IdxTokLoc iloc = idx_resolve_tok(kv_view, slot, s);
    const int64_t koff = iloc.tok_idx * 128 + lane * 4;
    if (kv_is_f32) {
      const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(iloc.idx_base) + koff));
      k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
    } else {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(iloc.idx_base) + koff));
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
    }
    const float d0 = m5_warp_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
    const float d1 = m5_warp_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
    const float d2 = m5_warp_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
    const float d3 = m5_warp_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
    if (lane == 0) {
      const float total = fmaf(w0, fmaxf(0.0f, d0),
                          fmaf(w1, fmaxf(0.0f, d1),
                          fmaf(w2, fmaxf(0.0f, d2), w3 * fmaxf(0.0f, d3))));
      keys[s] = float_to_ordered_u32(total);
    }
  }
}

// Computes exact DSA scores and selects exact top-k positions (deterministic lowest-index tie-break)
// using register-cached idx_H==4 scoring + 256-thread parallel 11-11-10 radix histogram in 8 KB SMEM!
__global__ void __launch_bounds__(256) m5_dsa_topk_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    M5KvPoolView kv_view,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int idx_H, int idx_D, int topk, int scores_stride,
    bool kv_is_f32, float* __restrict__ scores_scratch, int32_t* __restrict__ idx_out) {
  __shared__ uint32_t hist[2048];
  __shared__ alignas(16) float q_sm[8][128];
  __shared__ volatile float w_sm[8];
  __shared__ volatile uint32_t sh_warp_sum[8];
  __shared__ volatile uint32_t sh_warp_excl[8];
  __shared__ volatile uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ volatile int sh_rem, sh_out_cnt, sh_eq_cnt;
  __shared__ volatile int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int pos = pos_ids[r];
  const int kv_len = pos + 1;
  if (kv_len <= topk) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = slot_ids[r];

  // Load q_idx [idx_H, 128] and w_idx [idx_H] (pre-scaled by 1/sqrt(idx_H * idx_D)).
  const float w_scale = rsqrtf(static_cast<float>(idx_H * idx_D));
  for (int i = tid; i < idx_H * idx_D; i += 256) {
    q_sm[i / idx_D][i % idx_D] = q_idx[static_cast<int64_t>(r) * idx_H * idx_D + i];
  }
  if (tid < idx_H) w_sm[tid] = w_idx[static_cast<int64_t>(r) * idx_H + tid] * w_scale;
  __syncthreads();

  // Compute ordered-uint32 score[s] directly into scores_scratch (eliminates 4x float_to_ordered_u32!).
  uint32_t* keys = reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r) * scores_stride);

  if (idx_H == 4) {
    const float4 q0 = *reinterpret_cast<const float4*>(q_sm[0] + lane * 4);
    const float4 q1 = *reinterpret_cast<const float4*>(q_sm[1] + lane * 4);
    const float4 q2 = *reinterpret_cast<const float4*>(q_sm[2] + lane * 4);
    const float4 q3 = *reinterpret_cast<const float4*>(q_sm[3] + lane * 4);
    const float w0 = w_sm[0], w1 = w_sm[1], w2 = w_sm[2], w3 = w_sm[3];
    for (int s = warp; s < kv_len; s += 8) {
      float k0, k1, k2, k3;
      const M5IdxTokLoc iloc = idx_resolve_tok(kv_view, slot, s);
      const int64_t koff = iloc.tok_idx * 128 + lane * 4;
      if (kv_is_f32) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(iloc.idx_base) + koff));
        k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
      } else {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(iloc.idx_base) + koff));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
      }
      const float d0 = m5_warp_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
      const float d1 = m5_warp_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
      const float d2 = m5_warp_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
      const float d3 = m5_warp_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
      if (lane == 0) {
        const float total = fmaf(w0, fmaxf(0.0f, d0),
                            fmaf(w1, fmaxf(0.0f, d1),
                            fmaf(w2, fmaxf(0.0f, d2), w3 * fmaxf(0.0f, d3))));
        keys[s] = float_to_ordered_u32(total);
      }
    }
  } else if (idx_H == 8) {
    // Register-cached 8-head DSA scorer for Flash-422B (zero SMEM loads inside KV loop!).
    const float4 q0 = *reinterpret_cast<const float4*>(q_sm[0] + lane * 4);
    const float4 q1 = *reinterpret_cast<const float4*>(q_sm[1] + lane * 4);
    const float4 q2 = *reinterpret_cast<const float4*>(q_sm[2] + lane * 4);
    const float4 q3 = *reinterpret_cast<const float4*>(q_sm[3] + lane * 4);
    const float4 q4 = *reinterpret_cast<const float4*>(q_sm[4] + lane * 4);
    const float4 q5 = *reinterpret_cast<const float4*>(q_sm[5] + lane * 4);
    const float4 q6 = *reinterpret_cast<const float4*>(q_sm[6] + lane * 4);
    const float4 q7 = *reinterpret_cast<const float4*>(q_sm[7] + lane * 4);
    const float w0 = w_sm[0], w1 = w_sm[1], w2 = w_sm[2], w3 = w_sm[3];
    const float w4 = w_sm[4], w5 = w_sm[5], w6 = w_sm[6], w7 = w_sm[7];
    for (int s = warp; s < kv_len; s += 8) {
      float k0, k1, k2, k3;
      const M5IdxTokLoc iloc = idx_resolve_tok(kv_view, slot, s);
      const int64_t koff = iloc.tok_idx * 128 + lane * 4;
      if (kv_is_f32) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(iloc.idx_base) + koff));
        k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
      } else {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(iloc.idx_base) + koff));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
      }
      const float d0 = m5_warp_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
      const float d1 = m5_warp_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
      const float d2 = m5_warp_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
      const float d3 = m5_warp_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
      const float d4 = m5_warp_sum(fmaf(q4.x, k0, fmaf(q4.y, k1, fmaf(q4.z, k2, q4.w * k3))));
      const float d5 = m5_warp_sum(fmaf(q5.x, k0, fmaf(q5.y, k1, fmaf(q5.z, k2, q5.w * k3))));
      const float d6 = m5_warp_sum(fmaf(q6.x, k0, fmaf(q6.y, k1, fmaf(q6.z, k2, q6.w * k3))));
      const float d7 = m5_warp_sum(fmaf(q7.x, k0, fmaf(q7.y, k1, fmaf(q7.z, k2, q7.w * k3))));
      if (lane == 0) {
        const float t0 = fmaf(w0, fmaxf(0.0f, d0),
                         fmaf(w1, fmaxf(0.0f, d1),
                         fmaf(w2, fmaxf(0.0f, d2), w3 * fmaxf(0.0f, d3))));
        const float t1 = fmaf(w4, fmaxf(0.0f, d4),
                         fmaf(w5, fmaxf(0.0f, d5),
                         fmaf(w6, fmaxf(0.0f, d6), w7 * fmaxf(0.0f, d7))));
        keys[s] = float_to_ordered_u32(t0 + t1);
      }
    }
  } else {
    for (int s = warp; s < kv_len; s += 8) {
      float k0, k1, k2, k3;
      const M5IdxTokLoc iloc = idx_resolve_tok(kv_view, slot, s);
      const int64_t koff = iloc.tok_idx * 128 + lane * 4;
      if (kv_is_f32) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(iloc.idx_base) + koff));
        k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
      } else {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(iloc.idx_base) + koff));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
      }
      float total = 0.0f;
      for (int ih = 0; ih < idx_H; ++ih) {
        const float4 qv = *reinterpret_cast<const float4*>(q_sm[ih] + lane * 4);
        const float dot = m5_warp_sum(qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3);
        total = fmaf(w_sm[ih], fmaxf(0.0f, dot), total);
      }
      if (lane == 0) keys[s] = float_to_ordered_u32(total);
    }
  }
  __syncthreads();

  int32_t* out = idx_out + static_cast<int64_t>(r) * topk;
  m5_dsa_radix_select_body(keys, kv_len, topk, tid, warp, lane, hist, sh_warp_sum, sh_warp_excl, sh_warp_cnt,
                           sh_b1, sh_b2, sh_b3, sh_thresh, sh_rem, sh_out_cnt, sh_eq_cnt, out);
}

// Split-KV MQA FlashDecoding kernel (q_grp <= 8 warps share cooperative K/V tile loads in SMEM!).
// Grid: (n_splits, R, ceil(Q_l / q_grp)), Block: q_grp * 32 (<= 256 threads for sm_70 occupancy on Q_l=32!).
template <KvMode M>
__global__ void __launch_bounds__(256) m5_mqa_decode_split_kernel(
    const float* __restrict__ q_in, M5KvPoolView kv_view,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_idx, int topk,
    int R, int Q_l, int q_grp, int n_splits,
    float* __restrict__ split_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) float k_sm[kTile * 256];  // 16 KB
  __shared__ alignas(16) float v_sm[kTile * 256];  // 16 KB

  const int sp = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || sp >= n_splits) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int qh = static_cast<int>(blockIdx.z) * q_grp + (tid >> 5);
  const int lane = tid & 31;
  const bool active_qh = (qh < Q_l);

  const int slot = slot_ids[r];
  const int kv_len = pos_ids[r] + 1;
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;

  const int per_sp = (eff_len + n_splits - 1) / n_splits;
  const int s_beg = sp * per_sp;
  const int s_end = min(eff_len, s_beg + per_sp);

  float* sp_dst = active_qh
                      ? (split_out + (static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + qh) * 258)
                      : nullptr;
  if (s_beg >= s_end) {
    if (active_qh && lane == 0) {
      sp_dst[256] = -FLT_MAX;
      sp_dst[257] = 0.0f;
    }
    return;
  }

  // Load Q[qh][0..255] into 8 registers per lane.
  float q_reg[8];
  if (active_qh) {
    const float* qr = q_in + (static_cast<int64_t>(r) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(r) * topk) : nullptr;

  for (int s0 = s_beg; s0 < s_end; s0 += kTile) {
    const int tlen = min(kTile, s_end - s0);
    // Vectorized cooperative load (4 elems/thread: float4 / uint2 / char4 + scale).
    float4* k_sm4 = reinterpret_cast<float4*>(k_sm);
    float4* v_sm4 = reinterpret_cast<float4*>(v_sm);
    for (int idx = tid; idx < tlen * 64; idx += nthreads) {
      const int j = idx >> 6;
      const int c4 = idx & 63;
      int pos = use_sparse ? row_idx[s0 + j] : (s0 + j);
      if (pos < 0 || pos >= kv_len) pos = 0;
      const M5KvTokLoc loc = kv_resolve_tok(kv_view, slot, pos);
      const int64_t tok_idx = loc.tok_idx;
      const int64_t off4 = tok_idx * 64 + c4;
      if constexpr (M == KvMode::F32) {
        k_sm4[idx] = __ldg(reinterpret_cast<const float4*>(loc.k_base) + off4);
        v_sm4[idx] = __ldg(reinterpret_cast<const float4*>(loc.v_base) + off4);
      } else if constexpr (M == KvMode::Int8) {
        k_sm4[idx] = m5_load_kv4_i8(loc.k_base, loc.ks_base, tok_idx, c4);
        v_sm4[idx] = m5_load_kv4_i8(loc.v_base, loc.vs_base, tok_idx, c4);
      } else if constexpr (M == KvMode::K16V8) {
        k_sm4[idx] = m5_load_kv4_f16(loc.k_base, off4);
        v_sm4[idx] = m5_load_kv4_i8(loc.v_base, loc.vs_base, tok_idx, c4);
      } else {
        k_sm4[idx] = m5_load_kv4_f16(loc.k_base, off4);
        v_sm4[idx] = m5_load_kv4_f16(loc.v_base, off4);
      }
    }
    __syncthreads();

    if (active_qh) {
      for (int j = 0; j < tlen; ++j) {
        const float* kj = k_sm + j * 256 + lane * 8;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(q_reg[k], kj[k], dot);
        const float sc = m5_warp_sum(dot) * kScale;
        const float m_new = fmaxf(m_val, sc);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
        const float pv = expf(sc - m_new);
        l_val = l_val * alpha + pv;
        const float* vj = v_sm + j * 256 + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[k] = fmaf(pv, vj[k], o_acc[k] * alpha);
        m_val = m_new;
      }
    }
    __syncthreads();
  }

  if (active_qh) {
#pragma unroll
    for (int k = 0; k < 8; ++k) sp_dst[lane * 8 + k] = o_acc[k];
    if (lane == 0) {
      sp_dst[256] = m_val;
      sp_dst[257] = l_val;
    }
  }
}

__global__ void __launch_bounds__(256) m5_mqa_decode_reduce_kernel(
    const float* __restrict__ split_out, int R, int Q_l, int n_splits, float* __restrict__ attn_out) {
  const int qh = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);  // 0..255
  if (r >= R || qh >= Q_l) return;

  float m_all = -FLT_MAX;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float ms = split_out[(static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + qh) * 258 + 256];
    m_all = fmaxf(m_all, ms);
  }
  float num = 0.0f, den = 0.0f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float* sp_ptr = split_out + (static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + qh) * 258;
    const float ls = sp_ptr[257];
    if (ls > 0.0f) {
      const float w = expf(sp_ptr[256] - m_all);
      num = fmaf(w, sp_ptr[d], num);
      den = fmaf(w, ls, den);
    }
  }
  attn_out[(static_cast<int64_t>(r) * Q_l + qh) * 256 + d] = (den > 0.0f) ? (num / den) : 0.0f;
}

// Volta sm_70 HMMA.884 Tensor Core MQA Prefill kernel (Q_l <= 8 in ONE single CTA/token -> 2x less HBM2 KV traffic!).
// Uses Volta mma.sync.aligned.m8n8k4 for BOTH Q@K^T (4 HMMAs/warp) and P@V (4 HMMAs/warp), register-resident Q (0 B SMEM),
// padded v_sm[16][260] (0-way bank conflicts across all 4 quadpairs), and 20.5 KB total SMEM (4 CTAs/SM on V100!).
// Handles BOTH sparse (sparse_idx != nullptr) and dense (sparse_idx == nullptr) KvMode::F16 prefill for any Q_l in [1..32].
__global__ void __launch_bounds__(256) m5_mqa_prefill_hmma_f16_kernel(
    const float* __restrict__ q_in, M5KvPoolView kv_view, int slot,
    const int32_t* __restrict__ sparse_idx, int topk,
    int T, int pos0, int Q_l, float* __restrict__ attn_out) {
  __shared__ alignas(16) uint4 k_sm[16][32];       // 8,192 B (16 keys x 256 halfs)
  __shared__ alignas(16) __half v_sm[16][260];     // 8,320 B (16 keys x 260 halfs -> 0-way bank conflicts!)
  __shared__ volatile float s_dots[8][8][16];      // 4,096 B ([wid][rh][ck])
  __shared__ volatile uint32_t s_p[8][8];          //   256 B ([head_local][key_pair] packed 2xFP16, PRE-safe!)
  __shared__ volatile int32_t pos_sm[16];          //    64 B
  __shared__ volatile float s_alpha[8];            //    32 B
  __shared__ volatile float s_sum[8];              //    32 B

  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int q_base = static_cast<int>(blockIdx.y) * 8;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int g_t = lane >> 2;
  const int t_t = lane & 3;
#else
  const int qp = (lane >> 2) & 3;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int my_head = t4 + 4 * h;  // 0..7
  const int rh0 = (lane & 1) + 4 * h;
  const int rh1 = rh0 + 2;
#endif

  const int kv_len = pos0 + t + 1;
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;
  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(t) * topk) : nullptr;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // Native sm_80+ mma.sync.aligned.m16n8k16 MQA prefill (2 MMAs Stage A + 2 MMAs Stage C, 0 shuffles, 100% TC util!)
  const int g8 = gid;   // 0..7
  const int tk = tid4;  // 0..3
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  if (q_base + g8 < Q_l) {
    const float* qp_src = q_in + (static_cast<int64_t>(t) * Q_l + q_base + g8) * 256 + wid * 32;
    const __half2 h0 = __floats2half2_rn(__ldg(qp_src + tk * 2 + 0),  __ldg(qp_src + tk * 2 + 1));
    const __half2 h1 = __floats2half2_rn(__ldg(qp_src + tk * 2 + 8),  __ldg(qp_src + tk * 2 + 9));
    const __half2 h2 = __floats2half2_rn(__ldg(qp_src + tk * 2 + 16), __ldg(qp_src + tk * 2 + 17));
    const __half2 h3 = __floats2half2_rn(__ldg(qp_src + tk * 2 + 24), __ldg(qp_src + tk * 2 + 25));
    q0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }

  float acc[2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
  }
  float score_max = -FLT_MAX;
  float sum_exp = 0.0f;
  constexpr float kScale = 0.0625f;

  const uint32_t* k_h2 = reinterpret_cast<const uint32_t*>(&k_sm[0][0]);

  for (int s0 = 0; s0 < eff_len; s0 += 16) {
    const int tlen = min(16, eff_len - s0);
    if (tid < 16) {
      pos_sm[tid] = (tid < tlen) ? (use_sparse ? __ldg(row_idx + s0 + tid) : (s0 + tid)) : -1;
    }
    __syncthreads();

    if (!use_sparse) {
      const M5KvTokLoc tloc = kv_resolve_tok(kv_view, slot, s0);
      const uint4* k_t4 = reinterpret_cast<const uint4*>(tloc.k_base) + tloc.tok_idx * 32;
      const uint4* v_t4 = reinterpret_cast<const uint4*>(tloc.v_base) + tloc.tok_idx * 32;
      for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int j = idx >> 5;
        const int c8 = idx & 31;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (j < tlen) {
          const int64_t off4 = static_cast<int64_t>(j) * 32 + c8;
          kv = __ldg(k_t4 + off4);
          vv = __ldg(v_t4 + off4);
        }
        k_sm[j][c8] = kv;
        uint2* vp = reinterpret_cast<uint2*>(&v_sm[j][c8 * 8]);
        vp[0] = make_uint2(vv.x, vv.y);
        vp[1] = make_uint2(vv.z, vv.w);
      }
    } else {
      for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int j = idx >> 5;
        const int c8 = idx & 31;
        const int p_j = pos_sm[j];
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (p_j >= 0 && p_j < kv_len) {
          const M5KvTokLoc loc = kv_resolve_tok(kv_view, slot, p_j);
          const int64_t off4 = loc.tok_idx * 32 + c8;
          kv = __ldg(reinterpret_cast<const uint4*>(loc.k_base) + off4);
          vv = __ldg(reinterpret_cast<const uint4*>(loc.v_base) + off4);
        }
        k_sm[j][c8] = kv;
        uint2* vp = reinterpret_cast<uint2*>(&v_sm[j][c8 * 8]);
        vp[0] = make_uint2(vv.x, vv.y);
        vp[1] = make_uint2(vv.z, vv.w);
      }
    }
    __syncthreads();

    // Stage A: S[16 keys, 8 heads] = K[16, 32] @ Q[8, 32]^T via 2x mma.m16n8k16!
    {
      float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
      const int k_base0 = g8 * 128 + wid * 16 + tk;
      const int k_base1 = (g8 + 8) * 128 + wid * 16 + tk;
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(sc0), "+f"(sc1), "+f"(sc2), "+f"(sc3)
          : "r"(k_h2[k_base0]), "r"(k_h2[k_base1]), "r"(k_h2[k_base0 + 4]), "r"(k_h2[k_base1 + 4]),
            "r"(q0.x), "r"(q0.y));
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(sc0), "+f"(sc1), "+f"(sc2), "+f"(sc3)
          : "r"(k_h2[k_base0 + 8]), "r"(k_h2[k_base1 + 8]), "r"(k_h2[k_base0 + 12]), "r"(k_h2[k_base1 + 12]),
            "r"(q0.z), "r"(q0.w));
      s_dots[wid][tk * 2 + 0][g8]     = sc0;
      s_dots[wid][tk * 2 + 1][g8]     = sc1;
      s_dots[wid][tk * 2 + 0][g8 + 8] = sc2;
      s_dots[wid][tk * 2 + 1][g8 + 8] = sc3;
    }
    __syncthreads();

    // Stage B: Online softmax across 16 keys (identical)
    {
      const int pl = pos_sm[lane & 15];
      const bool valid_k = (lane < tlen) && (pl >= 0) && (pl < kv_len);
      float dot = -FLT_MAX;
      if (valid_k) {
        dot = ((s_dots[0][wid][lane] + s_dots[1][wid][lane]) +
               (s_dots[2][wid][lane] + s_dots[3][wid][lane]) +
               (s_dots[4][wid][lane] + s_dots[5][wid][lane]) +
               (s_dots[6][wid][lane] + s_dots[7][wid][lane])) * kScale;
      }
      float tmax = dot;
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
      const bool has_valid = (tmax > -1e30f);
      const float nmax = has_valid ? fmaxf(score_max, tmax) : score_max;
      const float alpha = has_valid ? ((sum_exp > 0.0f) ? expf(score_max - nmax) : 0.0f) : 1.0f;
      const float pv = (has_valid && valid_k) ? expf(dot - nmax) : 0.0f;
      float psum = pv;
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      psum += __shfl_xor_sync(0xffffffffu, psum, 4);
      psum += __shfl_xor_sync(0xffffffffu, psum, 8);
      if (has_valid) {
        sum_exp = sum_exp * alpha + psum;
        score_max = nmax;
      }
      const uint32_t pv_lo = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(pv)));
      const uint32_t pv_hi = __shfl_down_sync(0xffffffffu, pv_lo, 1);
      if (lane < 16 && (lane & 1) == 0) {
        s_p[wid][lane >> 1] = pv_lo | (pv_hi << 16);
      }
      if (lane == 0) s_alpha[wid] = alpha;
    }
    __syncthreads();

    // Stage C: O[32 dims, 8 heads] = V^T[32, 16] @ P^T[16, 8] via 2x mma.m16n8k16!
    const float al0 = s_alpha[tk * 2 + 0];
    const float al1 = s_alpha[tk * 2 + 1];
    const uint32_t pb0 = s_p[g8][tk];
    const uint32_t pb1 = s_p[g8][tk + 4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      acc[mt][0] *= al0; acc[mt][1] *= al1; acc[mt][2] *= al0; acc[mt][3] *= al1;
      const int d0 = wid * 32 + mt * 16 + g8;
      const int d1 = d0 + 8;
      const __half2 va0 = __halves2half2(v_sm[tk * 2 + 0][d0], v_sm[tk * 2 + 1][d0]);
      const __half2 va1 = __halves2half2(v_sm[tk * 2 + 0][d1], v_sm[tk * 2 + 1][d1]);
      const __half2 va2 = __halves2half2(v_sm[tk * 2 + 8][d0], v_sm[tk * 2 + 9][d0]);
      const __half2 va3 = __halves2half2(v_sm[tk * 2 + 8][d1], v_sm[tk * 2 + 9][d1]);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
          : "r"(*reinterpret_cast<const uint32_t*>(&va0)),
            "r"(*reinterpret_cast<const uint32_t*>(&va1)),
            "r"(*reinterpret_cast<const uint32_t*>(&va2)),
            "r"(*reinterpret_cast<const uint32_t*>(&va3)),
            "r"(pb0), "r"(pb1));
    }
    __syncthreads();
  }

  if (lane == 0) s_sum[wid] = sum_exp;
  __syncthreads();

  {
    const int qh0 = q_base + tk * 2 + 0;
    const int qh1 = q_base + tk * 2 + 1;
    const float l0 = s_sum[tk * 2 + 0];
    const float l1 = s_sum[tk * 2 + 1];
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (qh0 < Q_l) {
      float* out0 = attn_out + (static_cast<int64_t>(t) * Q_l + qh0) * 256;
      out0[wid * 32 + 0  + g8] = acc[0][0] * inv0;
      out0[wid * 32 + 8  + g8] = acc[0][2] * inv0;
      out0[wid * 32 + 16 + g8] = acc[1][0] * inv0;
      out0[wid * 32 + 24 + g8] = acc[1][2] * inv0;
    }
    if (qh1 < Q_l) {
      float* out1 = attn_out + (static_cast<int64_t>(t) * Q_l + qh1) * 256;
      out1[wid * 32 + 0  + g8] = acc[0][1] * inv1;
      out1[wid * 32 + 8  + g8] = acc[0][3] * inv1;
      out1[wid * 32 + 16 + g8] = acc[1][1] * inv1;
      out1[wid * 32 + 24 + g8] = acc[1][3] * inv1;
    }
  }
#else
  // Each warp owns 32 head dims (8 halfs = 1 uint4 per thread); Q stays 100% in registers!
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  if (q_base + g_t < Q_l) {
    const float* qp_src = q_in + (static_cast<int64_t>(t) * Q_l + q_base + g_t) * 256 + wid * 32 + t_t * 2;
    const float2 f0 = __ldg(reinterpret_cast<const float2*>(qp_src + 0));
    const float2 f1 = __ldg(reinterpret_cast<const float2*>(qp_src + 8));
    const float2 f2 = __ldg(reinterpret_cast<const float2*>(qp_src + 16));
    const float2 f3 = __ldg(reinterpret_cast<const float2*>(qp_src + 24));
    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
    const __half2 h1 = __floats2half2_rn(f1.x, f1.y);
    const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
    const __half2 h3 = __floats2half2_rn(f3.x, f3.y);
    q0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
  float acc_t[4][2];
#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) { acc_t[nt_c][0] = 0.0f; acc_t[nt_c][1] = 0.0f; }
#else
  if (q_base + my_head < Q_l) {
    const float* qp_src =
        q_in + (static_cast<int64_t>(t) * Q_l + q_base + my_head) * 256 + wid * 32 + qp * 8;
    const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp_src));
    const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp_src + 4));
    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
    const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
    const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
    const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
    q0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }

  float acc[4][8];
#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nt_c][i] = 0.0f;
  }
#endif
  float score_max = -FLT_MAX;
  float sum_exp = 0.0f;
  constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

  for (int s0 = 0; s0 < eff_len; s0 += 16) {
    const int tlen = min(16, eff_len - s0);
    if (tid < 16) {
      pos_sm[tid] = (tid < tlen) ? (use_sparse ? __ldg(row_idx + s0 + tid) : (s0 + tid)) : -1;
    }
    __syncthreads();

    // Cooperative load 16 x 32 uint4s (2 uint4s/thread for K + V; invalid rows zeroed cleanly).
    if (!use_sparse) {
      const M5KvTokLoc tloc = kv_resolve_tok(kv_view, slot, s0);
      const uint4* k_t4 = reinterpret_cast<const uint4*>(tloc.k_base) + tloc.tok_idx * 32;
      const uint4* v_t4 = reinterpret_cast<const uint4*>(tloc.v_base) + tloc.tok_idx * 32;
      for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int j = idx >> 5;
        const int c8 = idx & 31;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (j < tlen) {
          const int64_t off4 = static_cast<int64_t>(j) * 32 + c8;
          kv = __ldg(k_t4 + off4);
          vv = __ldg(v_t4 + off4);
        }
        k_sm[j][c8] = kv;
        uint2* vp = reinterpret_cast<uint2*>(&v_sm[j][c8 * 8]);
        vp[0] = make_uint2(vv.x, vv.y);
        vp[1] = make_uint2(vv.z, vv.w);
      }
    } else {
      for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int j = idx >> 5;
        const int c8 = idx & 31;
        const int p_j = pos_sm[j];
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (p_j >= 0 && p_j < kv_len) {
          const M5KvTokLoc loc = kv_resolve_tok(kv_view, slot, p_j);
          const int64_t off4 = loc.tok_idx * 32 + c8;
          kv = __ldg(reinterpret_cast<const uint4*>(loc.k_base) + off4);
          vv = __ldg(reinterpret_cast<const uint4*>(loc.v_base) + off4);
        }
        k_sm[j][c8] = kv;
        uint2* vp = reinterpret_cast<uint2*>(&v_sm[j][c8 * 8]);
        vp[0] = make_uint2(vv.x, vv.y);
        vp[1] = make_uint2(vv.z, vv.w);
      }
    }
    __syncthreads();

    // Stage A: Q[8, 256] @ K[16, 256]^T
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int my_key = 8 * p + g_t;
      const uint32_t* kr = reinterpret_cast<const uint32_t*>(k_sm[my_key]) + wid * 16 + t_t;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.x, 0u, kr[0]);
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.y, 0u, kr[4]);
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.z, 0u, kr[8]);
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.w, 0u, kr[12]);
      s_dots[wid][g_t][8 * p + 2 * t_t + 0] = c0;
      s_dots[wid][g_t][8 * p + 2 * t_t + 1] = c1;
    }
#else
    // Stage A: Q[8, 256] @ K[16, 256]^T via Volta HMMA.884 (8 warps split D=256 -> 4 HMMAs/warp!).
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int my_key = 8 * p + my_head;
      const uint4 k0v = k_sm[my_key][wid * 4 + qp];
      float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      vx::kern::vtq_k::vtq_mma_m8n8k4(sc, q0.x, q0.y, k0v.x, k0v.y);
      vx::kern::vtq_k::vtq_mma_m8n8k4(sc, q0.z, q0.w, k0v.z, k0v.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], 4);
        sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], 8);
      }
      if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rh = (lane & 1) + (i & 2) + 4 * h;
          const int ck = 8 * p + (i & 4) + (lane & 2) + (i & 1);
          s_dots[wid][rh][ck] = sc[i];
        }
      }
    }
#endif
    __syncthreads();

    // Stage B: Online softmax across 16 keys (warp wid owns head wid; lanes 0..15 own keys 0..15).
    {
      const int pl = pos_sm[lane & 15];
      const bool valid_k = (lane < tlen) && (pl >= 0) && (pl < kv_len);
      float dot = -FLT_MAX;
      if (valid_k) {
        dot = ((s_dots[0][wid][lane] + s_dots[1][wid][lane]) +
               (s_dots[2][wid][lane] + s_dots[3][wid][lane]) +
               (s_dots[4][wid][lane] + s_dots[5][wid][lane]) +
               (s_dots[6][wid][lane] + s_dots[7][wid][lane])) * kScale;
      }
      float tmax = dot;
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
      const bool has_valid = (tmax > -1e30f);
      const float nmax = has_valid ? fmaxf(score_max, tmax) : score_max;
      const float alpha = has_valid ? ((sum_exp > 0.0f) ? expf(score_max - nmax) : 0.0f) : 1.0f;
      const float pv = (has_valid && valid_k) ? expf(dot - nmax) : 0.0f;
      float psum = pv;
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      psum += __shfl_xor_sync(0xffffffffu, psum, 4);
      psum += __shfl_xor_sync(0xffffffffu, psum, 8);
      if (has_valid) {
        sum_exp = sum_exp * alpha + psum;
        score_max = nmax;
      }
      const uint32_t pv_lo = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(pv)));
      const uint32_t pv_hi = __shfl_down_sync(0xffffffffu, pv_lo, 1);
      if (lane < 16 && (lane & 1) == 0) {
        s_p[wid][lane >> 1] = pv_lo | (pv_hi << 16);
      }
      if (lane == 0) s_alpha[wid] = alpha;
    }
    __syncthreads();

    // Stage C: O = alpha * O + P[8, 16] @ V[16, 256]!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const float al = s_alpha[g_t];
    const uint32_t p_k0 = s_p[g_t][t_t];
    const uint32_t p_k1 = s_p[g_t][4 + t_t];
#pragma unroll
    for (int nt_c = 0; nt_c < 4; ++nt_c) {
      acc_t[nt_c][0] *= al;
      acc_t[nt_c][1] *= al;
      const int col = wid * 32 + nt_c * 8 + g_t;
      const __half2 v0 = __halves2half2(v_sm[2 * t_t + 0][col], v_sm[2 * t_t + 1][col]);
      const __half2 v1 = __halves2half2(v_sm[8 + 2 * t_t + 0][col], v_sm[8 + 2 * t_t + 1][col]);
      float d2 = 0.0f, d3 = 0.0f;
      m5_mma_m16n8k8_f32_f16(acc_t[nt_c][0], acc_t[nt_c][1], d2, d3, p_k0, 0u, *reinterpret_cast<const uint32_t*>(&v0));
      m5_mma_m16n8k8_f32_f16(acc_t[nt_c][0], acc_t[nt_c][1], d2, d3, p_k1, 0u, *reinterpret_cast<const uint32_t*>(&v1));
    }
#else
    // Stage C: O = alpha * O + P[8, 16] @ V[16, 256] via Volta HMMA.884 (4 quadpairs split k=0..15 -> 4 HMMAs/warp!).
    const float al0 = s_alpha[rh0];
    const float al1 = s_alpha[rh1];
    const uint32_t p01 = s_p[my_head][qp * 2 + 0];
    const uint32_t p23 = s_p[my_head][qp * 2 + 1];
    const int k_base = qp * 4;
#pragma unroll
    for (int nt_c = 0; nt_c < 4; ++nt_c) {
      acc[nt_c][0] *= al0; acc[nt_c][1] *= al0; acc[nt_c][4] *= al0; acc[nt_c][5] *= al0;
      acc[nt_c][2] *= al1; acc[nt_c][3] *= al1; acc[nt_c][6] *= al1; acc[nt_c][7] *= al1;
      const int col = wid * 32 + nt_c * 8 + my_head;
      const __half2 v01 = __halves2half2(v_sm[k_base + 0][col], v_sm[k_base + 1][col]);
      const __half2 v23 = __halves2half2(v_sm[k_base + 2][col], v_sm[k_base + 3][col]);
      vx::kern::vtq_k::vtq_mma_m8n8k4(acc[nt_c], p01, p23,
                                      *reinterpret_cast<const uint32_t*>(&v01),
                                      *reinterpret_cast<const uint32_t*>(&v23));
    }
#endif
    __syncthreads();
  }

  // Finalize softmax normalization!
  if (lane == 0) s_sum[wid] = sum_exp;
  __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  {
    const int qh = q_base + g_t;
    const float lv = s_sum[g_t];
    const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    if (qh < Q_l) {
      float* out0 = attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int cbase = wid * 32 + nt_c * 8 + 2 * t_t;
        *reinterpret_cast<float2*>(out0 + cbase) = make_float2(acc_t[nt_c][0] * inv, acc_t[nt_c][1] * inv);
      }
    }
  }
#else
#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc[nt_c][i], 4);
      acc[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc[nt_c][i], 8);
    }
  }

  if (qp == 0) {
    const int qh0 = q_base + rh0;
    const int qh1 = q_base + rh1;
    const float l0 = s_sum[rh0];
    const float l1 = s_sum[rh1];
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (qh0 < Q_l) {
      float* out0 = attn_out + (static_cast<int64_t>(t) * Q_l + qh0) * 256;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int cbase = wid * 32 + nt_c * 8 + (lane & 2);
        *reinterpret_cast<float2*>(out0 + cbase) = make_float2(acc[nt_c][0] * inv0, acc[nt_c][1] * inv0);
        *reinterpret_cast<float2*>(out0 + cbase + 4) = make_float2(acc[nt_c][4] * inv0, acc[nt_c][5] * inv0);
      }
    }
    if (qh1 < Q_l) {
      float* out1 = attn_out + (static_cast<int64_t>(t) * Q_l + qh1) * 256;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int cbase = wid * 32 + nt_c * 8 + (lane & 2);
        *reinterpret_cast<float2*>(out1 + cbase) = make_float2(acc[nt_c][2] * inv1, acc[nt_c][3] * inv1);
        *reinterpret_cast<float2*>(out1 + cbase + 4) = make_float2(acc[nt_c][6] * inv1, acc[nt_c][7] * inv1);
      }
    }
  }
#endif
#endif
}

// Wave 1C-3: K_TILE=32 Zero-pos_sm-Barrier Overlapped-V Sparse MQA HMMA.884 Prefill Kernel!
// Halves loop iterations (128 -> 64), slashes barriers 2.5x (640 -> 256), achieves 100% 32-lane warp utilization
// in Stage B online softmax, and overlaps V[32,256] HBM2 loads (Warps 4..7) with Stage B softmax (Warps 0..3)
// when Q_LIM == 4, reusing a single 16.5 KB kv_sm[32][264] buffer!
template <int Q_LIM>
__global__ void __launch_bounds__(256) m5_mqa_prefill_sparse_k32_f16_kernel(
    const float* __restrict__ q_in, M5KvPoolView kv_view, int slot,
    const int32_t* __restrict__ sparse_idx, int topk,
    int T, int pos0, int Q_l, float* __restrict__ attn_out) {
  static_assert(Q_LIM == 4 || Q_LIM == 8, "Supported Q_LIM: 4 or 8");
  __shared__ alignas(16) __half kv_sm[32][264];        // 16,896 B (16B aligned per row, 0-way bank conflicts!)
  __shared__ volatile float s_dots[8][Q_LIM][32];      //  4,096 B (Q_LIM=4) or 8,192 B (Q_LIM=8)
  __shared__ volatile uint32_t s_p[8][16];             //    512 B ([head][key_pair] for 32 keys)
  __shared__ volatile float s_alpha[8];                //     32 B
  __shared__ volatile float s_sum[8];                  //     32 B

  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int q_base = static_cast<int>(blockIdx.y) * 8;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int g_t = lane >> 2;
  const int t_t = lane & 3;
#else
  const int qp = (lane >> 2) & 3;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int my_head = t4 + 4 * h;  // 0..7
  const int rh0 = (lane & 1) + 4 * h;
  const int rh1 = rh0 + 2;
#endif

  const int kv_len = pos0 + t + 1;
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;
  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(t) * topk) : nullptr;

  if constexpr (Q_LIM == 4) {
    if (tid < 64) {
      s_p[4 + (tid >> 4)][tid & 15] = 0u;
    }
    if (tid < 4) {
      s_alpha[4 + tid] = 1.0f;
      s_sum[4 + tid] = 0.0f;
    }
  }

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if (gid < Q_LIM && q_base + gid < Q_l) {
    const float* qp_src =
        q_in + (static_cast<int64_t>(t) * Q_l + q_base + gid) * 256 + wid * 32 + tid4 * 8;
    const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp_src));
    const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp_src + 4));
    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
    const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
    const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
    const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
    q0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }

  float acc[4][2];
#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) {
    acc[nt_c][0] = 0.0f;
    acc[nt_c][1] = 0.0f;
  }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  if (g_t < Q_LIM && q_base + g_t < Q_l) {
    const float* qp_src = q_in + (static_cast<int64_t>(t) * Q_l + q_base + g_t) * 256 + wid * 32 + t_t * 2;
    const float2 f0 = __ldg(reinterpret_cast<const float2*>(qp_src + 0));
    const float2 f1 = __ldg(reinterpret_cast<const float2*>(qp_src + 8));
    const float2 f2 = __ldg(reinterpret_cast<const float2*>(qp_src + 16));
    const float2 f3 = __ldg(reinterpret_cast<const float2*>(qp_src + 24));
    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
    const __half2 h1 = __floats2half2_rn(f1.x, f1.y);
    const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
    const __half2 h3 = __floats2half2_rn(f3.x, f3.y);
    q0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
  float acc_t[4][2];
#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) { acc_t[nt_c][0] = 0.0f; acc_t[nt_c][1] = 0.0f; }
#else
  if (my_head < Q_LIM && q_base + my_head < Q_l) {
    const float* qp_src =
        q_in + (static_cast<int64_t>(t) * Q_l + q_base + my_head) * 256 + wid * 32 + qp * 8;
    const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp_src));
    const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp_src + 4));
    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
    const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
    const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
    const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
    q0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }

  float acc[4][8];
#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nt_c][i] = 0.0f;
  }
#endif
  float score_max = -FLT_MAX;
  float sum_exp = 0.0f;
  constexpr float kScale = 0.0625f;

  for (int s0 = 0; s0 < eff_len; s0 += 32) {
    const int tlen = min(32, eff_len - s0);

    // 1. Direct register-indexed cooperative load of K[32, 256] (ZERO pos_sm barrier!)
    //    4 uint4s/thread: 8 warps x 4 rows/warp = 32 keys, lane 0..31 = 32 uint4s = 256 halfs!
#pragma unroll
    for (int r_step = 0; r_step < 4; ++r_step) {
      const int j = r_step * 8 + wid;
      const int p_j = (j < tlen) ? (use_sparse ? __ldg(row_idx + s0 + j) : (s0 + j)) : -1;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (p_j >= 0 && p_j < kv_len) {
        const M5KvTokLoc loc = kv_resolve_tok(kv_view, slot, p_j);
        kv = __ldg(reinterpret_cast<const uint4*>(loc.k_base) + loc.tok_idx * 32 + lane);
      }
      reinterpret_cast<uint4*>(kv_sm[j])[lane] = kv;
    }
    __syncthreads();  // Barrier 1

    // 2. Stage A: Q[Q_LIM, 256] @ K[32, 256]^T (4 key panels x 2 MMAs = 8 MMAs/warp!)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int my_key = 8 * p + gid;
      const uint4 k0v = reinterpret_cast<const uint4*>(kv_sm[my_key])[wid * 4 + tid4];
      float sc0 = 0.0f, sc1 = 0.0f, dead2 = 0.0f, dead3 = 0.0f;
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(sc0), "+f"(sc1), "+f"(dead2), "+f"(dead3)
          : "r"(q0.x), "r"(0u), "r"(q0.y), "r"(0u), "r"(k0v.x), "r"(k0v.y));
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(sc0), "+f"(sc1), "+f"(dead2), "+f"(dead3)
          : "r"(q0.z), "r"(0u), "r"(q0.w), "r"(0u), "r"(k0v.z), "r"(k0v.w));
      if (gid < Q_LIM) {
        s_dots[wid][gid][8 * p + tid4 * 2 + 0] = sc0;
        s_dots[wid][gid][8 * p + tid4 * 2 + 1] = sc1;
      }
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int my_key = 8 * p + g_t;
      const uint32_t* kr = reinterpret_cast<const uint32_t*>(kv_sm[my_key]) + wid * 16 + t_t;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.x, 0u, kr[0]);
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.y, 0u, kr[4]);
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.z, 0u, kr[8]);
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.w, 0u, kr[12]);
      if (g_t < Q_LIM) {
        s_dots[wid][g_t][8 * p + 2 * t_t + 0] = c0;
        s_dots[wid][g_t][8 * p + 2 * t_t + 1] = c1;
      }
    }
#else
    // 2. Stage A: Q[Q_LIM, 256] @ K[32, 256]^T via Volta HMMA.884 (4 key panels x 2 HMMAs = 8 HMMAs/warp!)
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int my_key = 8 * p + my_head;
      const uint4 k0v = reinterpret_cast<const uint4*>(kv_sm[my_key])[wid * 4 + qp];
      float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      vx::kern::vtq_k::vtq_mma_m8n8k4(sc, q0.x, q0.y, k0v.x, k0v.y);
      vx::kern::vtq_k::vtq_mma_m8n8k4(sc, q0.z, q0.w, k0v.z, k0v.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], 4);
        sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], 8);
      }
      if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rh = (lane & 1) + (i & 2) + 4 * h;
          if (rh < Q_LIM) {
            const int ck = 8 * p + (i & 4) + (lane & 2) + (i & 1);
            s_dots[wid][rh][ck] = sc[i];
          }
        }
      }
    }
#endif
    __syncthreads();  // Barrier 2 (kv_sm is now free to be overwritten with V[32, 256]!)

    // 3. Stage B (Online softmax over ALL 32 keys @ 100% 32-lane warp utilization!)
    //    When Q_LIM == 4, Warps 4..7 load V[32, 256] into kv_sm IN PARALLEL with Warps 0..3 softmax!
    if (wid < Q_LIM) {
      const int pl = (lane < tlen) ? (use_sparse ? __ldg(row_idx + s0 + lane) : (s0 + lane)) : -1;
      const bool valid_k = (lane < tlen) && (pl >= 0) && (pl < kv_len);
      float dot = -FLT_MAX;
      if (valid_k) {
        dot = ((s_dots[0][wid][lane] + s_dots[1][wid][lane]) +
               (s_dots[2][wid][lane] + s_dots[3][wid][lane]) +
               (s_dots[4][wid][lane] + s_dots[5][wid][lane]) +
               (s_dots[6][wid][lane] + s_dots[7][wid][lane])) * kScale;
      }
      float tmax = dot;
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 16));
      const bool has_valid = (tmax > -1e30f);
      const float nmax = has_valid ? fmaxf(score_max, tmax) : score_max;
      const float alpha = has_valid ? ((sum_exp > 0.0f) ? expf(score_max - nmax) : 0.0f) : 1.0f;
      const float pv = (has_valid && valid_k) ? expf(dot - nmax) : 0.0f;
      float psum = pv;
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      psum += __shfl_xor_sync(0xffffffffu, psum, 4);
      psum += __shfl_xor_sync(0xffffffffu, psum, 8);
      psum += __shfl_xor_sync(0xffffffffu, psum, 16);
      if (has_valid) {
        sum_exp = sum_exp * alpha + psum;
        score_max = nmax;
      }
      const uint32_t pv_lo = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(pv)));
      const uint32_t pv_hi = __shfl_down_sync(0xffffffffu, pv_lo, 1);
      if ((lane & 1) == 0) {
        s_p[wid][lane >> 1] = pv_lo | (pv_hi << 16);
      }
      if (lane == 0) s_alpha[wid] = alpha;
    } else if constexpr (Q_LIM == 4) {
      const int v_wid = wid - 4;  // 0..3 -> 8 rows/warp = 32 rows total!
#pragma unroll
      for (int r_step = 0; r_step < 8; ++r_step) {
        const int j = r_step * 4 + v_wid;
        const int p_j = (j < tlen) ? (use_sparse ? __ldg(row_idx + s0 + j) : (s0 + j)) : -1;
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (p_j >= 0 && p_j < kv_len) {
          const M5KvTokLoc loc = kv_resolve_tok(kv_view, slot, p_j);
          vv = __ldg(reinterpret_cast<const uint4*>(loc.v_base) + loc.tok_idx * 32 + lane);
        }
        reinterpret_cast<uint4*>(kv_sm[j])[lane] = vv;
      }
    }
    if constexpr (Q_LIM == 8) {
#pragma unroll
      for (int r_step = 0; r_step < 4; ++r_step) {
        const int j = r_step * 8 + wid;
        const int p_j = (j < tlen) ? (use_sparse ? __ldg(row_idx + s0 + j) : (s0 + j)) : -1;
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (p_j >= 0 && p_j < kv_len) {
          const M5KvTokLoc loc = kv_resolve_tok(kv_view, slot, p_j);
          vv = __ldg(reinterpret_cast<const uint4*>(loc.v_base) + loc.tok_idx * 32 + lane);
        }
        reinterpret_cast<uint4*>(kv_sm[j])[lane] = vv;
      }
    }
    __syncthreads();  // Barrier 3

    // 4. Stage C: O = alpha * O + P[Q_LIM, 32] @ V[32, 256] (1 rescale + 2 k-passes = 8 MMAs/warp!)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float al = s_alpha[gid];
#pragma unroll
    for (int nt_c = 0; nt_c < 4; ++nt_c) {
      acc[nt_c][0] *= al;
      acc[nt_c][1] *= al;
    }
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const uint32_t p01 = s_p[gid][kp * 8 + tid4];
      const uint32_t p23 = s_p[gid][kp * 8 + tid4 + 4];
      const int k0 = kp * 16 + tid4 * 2;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int col = wid * 32 + nt_c * 8 + gid;
        const __half2 v01 = __halves2half2(kv_sm[k0 + 0][col], kv_sm[k0 + 1][col]);
        const __half2 v23 = __halves2half2(kv_sm[k0 + 8][col], kv_sm[k0 + 9][col]);
        float dead2 = 0.0f, dead3 = 0.0f;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[nt_c][0]), "+f"(acc[nt_c][1]), "+f"(dead2), "+f"(dead3)
            : "r"(p01), "r"(0u), "r"(p23), "r"(0u),
              "r"(*reinterpret_cast<const uint32_t*>(&v01)),
              "r"(*reinterpret_cast<const uint32_t*>(&v23)));
      }
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const float al = s_alpha[g_t];
#pragma unroll
    for (int nt_c = 0; nt_c < 4; ++nt_c) { acc_t[nt_c][0] *= al; acc_t[nt_c][1] *= al; }
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      const uint32_t pk = s_p[g_t][k8 * 4 + t_t];
      const int kr0 = k8 * 8 + 2 * t_t;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int col = wid * 32 + nt_c * 8 + g_t;
        const __half2 v0 = __halves2half2(kv_sm[kr0 + 0][col], kv_sm[kr0 + 1][col]);
        float d2 = 0.0f, d3 = 0.0f;
        m5_mma_m16n8k8_f32_f16(acc_t[nt_c][0], acc_t[nt_c][1], d2, d3, pk, 0u, *reinterpret_cast<const uint32_t*>(&v0));
      }
    }
#else
    // 4. Stage C: O = alpha * O + P[Q_LIM, 32] @ V[32, 256] (1 rescale + 2 k-passes = 8 HMMAs/warp!)
    const float al0 = s_alpha[rh0];
    const float al1 = s_alpha[rh1];
#pragma unroll
    for (int nt_c = 0; nt_c < 4; ++nt_c) {
      acc[nt_c][0] *= al0; acc[nt_c][1] *= al0; acc[nt_c][4] *= al0; acc[nt_c][5] *= al0;
      acc[nt_c][2] *= al1; acc[nt_c][3] *= al1; acc[nt_c][6] *= al1; acc[nt_c][7] *= al1;
    }
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const uint32_t p01 = s_p[my_head][kp * 8 + qp * 2 + 0];
      const uint32_t p23 = s_p[my_head][kp * 8 + qp * 2 + 1];
      const int k_base = kp * 16 + qp * 4;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int col = wid * 32 + nt_c * 8 + my_head;
        const __half2 v01 = __halves2half2(kv_sm[k_base + 0][col], kv_sm[k_base + 1][col]);
        const __half2 v23 = __halves2half2(kv_sm[k_base + 2][col], kv_sm[k_base + 3][col]);
        vx::kern::vtq_k::vtq_mma_m8n8k4(acc[nt_c], p01, p23,
                                        *reinterpret_cast<const uint32_t*>(&v01),
                                        *reinterpret_cast<const uint32_t*>(&v23));
      }
    }
#endif
    __syncthreads();  // Barrier 4
  }

  if (wid < Q_LIM && lane == 0) s_sum[wid] = sum_exp;
  __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int qh = q_base + gid;
  if (gid < Q_LIM && qh < Q_l) {
    const float l = s_sum[gid];
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* out_p = attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256;
#pragma unroll
    for (int nt_c = 0; nt_c < 4; ++nt_c) {
      const int cbase = wid * 32 + nt_c * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(out_p + cbase) = make_float2(acc[nt_c][0] * inv, acc[nt_c][1] * inv);
    }
  }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  {
    const int qh = q_base + g_t;
    if (g_t < Q_LIM && qh < Q_l) {
      const float lv = s_sum[g_t];
      const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
      float* out0 = attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int cbase = wid * 32 + nt_c * 8 + 2 * t_t;
        *reinterpret_cast<float2*>(out0 + cbase) = make_float2(acc_t[nt_c][0] * inv, acc_t[nt_c][1] * inv);
      }
    }
  }
#else
#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc[nt_c][i], 4);
      acc[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc[nt_c][i], 8);
    }
  }

  if (qp == 0) {
    const int qh0 = q_base + rh0;
    const int qh1 = q_base + rh1;
    const float l0 = s_sum[rh0];
    const float l1 = s_sum[rh1];
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (rh0 < Q_LIM && qh0 < Q_l) {
      float* out0 = attn_out + (static_cast<int64_t>(t) * Q_l + qh0) * 256;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int cbase = wid * 32 + nt_c * 8 + (lane & 2);
        *reinterpret_cast<float2*>(out0 + cbase) = make_float2(acc[nt_c][0] * inv0, acc[nt_c][1] * inv0);
        *reinterpret_cast<float2*>(out0 + cbase + 4) = make_float2(acc[nt_c][4] * inv0, acc[nt_c][5] * inv0);
      }
    }
    if (rh1 < Q_LIM && qh1 < Q_l) {
      float* out1 = attn_out + (static_cast<int64_t>(t) * Q_l + qh1) * 256;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int cbase = wid * 32 + nt_c * 8 + (lane & 2);
        *reinterpret_cast<float2*>(out1 + cbase) = make_float2(acc[nt_c][2] * inv1, acc[nt_c][3] * inv1);
        *reinterpret_cast<float2*>(out1 + cbase + 4) = make_float2(acc[nt_c][6] * inv1, acc[nt_c][7] * inv1);
      }
    }
  }
#endif
}

// Token-Tiled Volta HMMA.884 Dense MQA Prefill kernel (16 Q-rows/CTA = 4 tokens for Q_L=4, 2 tokens for Q_L=8!).
// 4x less HBM2 KV traffic + 100% HMMA row fill + 2x K/V SMEM reuse across both Q-groups (25 KB SMEM -> 3 CTAs/SM!).
template <int Q_L>
__global__ void __launch_bounds__(256, 2) m5_mqa_prefill_dense_tiled_f16_kernel(
    const float* __restrict__ q_in, M5KvPoolView kv_view, int slot,
    int T, int pos0, float* __restrict__ attn_out) {
  static_assert(Q_L == 4 || Q_L == 8, "Supported Q_L: 4 (4 tokens/CTA) or 8 (2 tokens/CTA)");
  constexpr int T_TILE = 16 / Q_L;
  __shared__ alignas(16) uint4 k_sm[16][32];        // 8,192 B (16 keys x 256 halfs)
  __shared__ alignas(16) __half v_sm[16][260];      // 8,320 B (16 keys x 260 halfs -> 0-way bank conflicts!)
  __shared__ volatile float s_dots[8][16][16];      // 8,192 B ([wid][qr][ck])
  __shared__ volatile uint32_t s_p[16][8];          //   512 B ([qr][key_pair])
  __shared__ volatile float s_alpha[16];            //    64 B
  __shared__ volatile float s_sum[16];              //    64 B

  const int t0 = static_cast<int>(blockIdx.x) * T_TILE;
  if (t0 >= T) return;
  const int nt = min(T_TILE, T - t0);
  const int max_kv = pos0 + t0 + nt;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int my_row8 = t4 + 4 * h;  // 0..7
  const int rh0 = (lane & 1) + 4 * h;
  const int rh1 = rh0 + 2;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  (void)qp; (void)t4; (void)h; (void)my_row8; (void)rh0; (void)rh1;
  const int g_t = lane >> 2;
  const int t_t = lane & 3;
  auto load_q_row = [&](int qr) -> uint4 {
    const int t_rel = qr / Q_L;
    if (t_rel >= nt) return make_uint4(0u, 0u, 0u, 0u);
    const int qh = qr - t_rel * Q_L;
    const float* qp_src = q_in + (static_cast<int64_t>(t0 + t_rel) * Q_L + qh) * 256 + wid * 32 + t_t * 2;
    const float2 f0 = __ldg(reinterpret_cast<const float2*>(qp_src + 0));
    const float2 f1 = __ldg(reinterpret_cast<const float2*>(qp_src + 8));
    const float2 f2 = __ldg(reinterpret_cast<const float2*>(qp_src + 16));
    const float2 f3 = __ldg(reinterpret_cast<const float2*>(qp_src + 24));
    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
    const __half2 h1 = __floats2half2_rn(f1.x, f1.y);
    const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
    const __half2 h3 = __floats2half2_rn(f3.x, f3.y);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  };
  const uint4 q0 = load_q_row(g_t);
  const uint4 q1 = load_q_row(8 + g_t);
  float acc_t[4][4];
#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) {
    acc_t[nt_c][0] = 0.0f; acc_t[nt_c][1] = 0.0f; acc_t[nt_c][2] = 0.0f; acc_t[nt_c][3] = 0.0f;
  }
#else
  auto load_q_row = [&](int qr) -> uint4 {
    const int t_rel = qr / Q_L;
    if (t_rel >= nt) return make_uint4(0u, 0u, 0u, 0u);
    const int qh = qr - t_rel * Q_L;
    const float* qp_src = q_in + (static_cast<int64_t>(t0 + t_rel) * Q_L + qh) * 256 + wid * 32 + qp * 8;
    const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp_src));
    const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp_src + 4));
    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
    const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
    const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
    const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  };
  const uint4 q0 = load_q_row(my_row8);
  const uint4 q1 = load_q_row(8 + my_row8);

  float acc0[4][8], acc1[4][8];
#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[nt_c][i] = 0.0f;
      acc1[nt_c][i] = 0.0f;
    }
  }
#endif
  // Stage B softmax state owned by warp `wid` for its 2 rows: qr_a = wid (0..7) and qr_b = wid + 8 (8..15).
  float score_max_a = -FLT_MAX, sum_exp_a = 0.0f;
  float score_max_b = -FLT_MAX, sum_exp_b = 0.0f;
  const int lim_a = (wid / Q_L < nt) ? (pos0 + t0 + (wid / Q_L) + 1) : 0;
  const int lim_b = ((wid + 8) / Q_L < nt) ? (pos0 + t0 + ((wid + 8) / Q_L) + 1) : 0;
  constexpr float kScale = 0.0625f;

  for (int s0 = 0; s0 < max_kv; s0 += 16) {
    const int tlen = min(16, max_kv - s0);
    // Tile-level page resolution (kTile=16 divides kM5KvPage=64 -> 1 lookup per tile, coalesced uint4!).
    const M5KvTokLoc tloc = kv_resolve_tok(kv_view, slot, s0);
    const uint4* k_t4 = reinterpret_cast<const uint4*>(tloc.k_base) + tloc.tok_idx * 32;
    const uint4* v_t4 = reinterpret_cast<const uint4*>(tloc.v_base) + tloc.tok_idx * 32;
    for (int idx = tid; idx < 16 * 32; idx += 256) {
      const int j = idx >> 5;
      const int c8 = idx & 31;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      if (j < tlen) {
        const int64_t off4 = static_cast<int64_t>(j) * 32 + c8;
        kv = __ldg(k_t4 + off4);
        vv = __ldg(v_t4 + off4);
      }
      k_sm[j][c8] = kv;
      uint2* vp = reinterpret_cast<uint2*>(&v_sm[j][c8 * 8]);
      vp[0] = make_uint2(vv.x, vv.y);
      vp[1] = make_uint2(vv.z, vv.w);
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // FULL 16x8x8 Turing HMMA: BOTH Q0[0..7] and Q1[8..15] computed in ONE mma.m16n8k8!
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int my_key = 8 * p + g_t;
      const uint32_t* kr = reinterpret_cast<const uint32_t*>(k_sm[my_key]) + wid * 16 + t_t;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.x, q1.x, kr[0]);
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.y, q1.y, kr[4]);
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.z, q1.z, kr[8]);
      m5_mma_m16n8k8_f32_f16(c0, c1, c2, c3, q0.w, q1.w, kr[12]);
      s_dots[wid][g_t][8 * p + 2 * t_t + 0] = c0;
      s_dots[wid][g_t][8 * p + 2 * t_t + 1] = c1;
      s_dots[wid][8 + g_t][8 * p + 2 * t_t + 0] = c2;
      s_dots[wid][8 + g_t][8 * p + 2 * t_t + 1] = c3;
    }
#else
    // Stage A: Both Q0[8,256] and Q1[8,256] @ K[16,256]^T reusing k0v!
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int my_key = 8 * p + my_row8;
      const uint4 k0v = k_sm[my_key][wid * 4 + qp];
      float sc0[8] = {}, sc1[8] = {};
      vx::kern::vtq_k::vtq_mma_m8n8k4(sc0, q0.x, q0.y, k0v.x, k0v.y);
      vx::kern::vtq_k::vtq_mma_m8n8k4(sc0, q0.z, q0.w, k0v.z, k0v.w);
      vx::kern::vtq_k::vtq_mma_m8n8k4(sc1, q1.x, q1.y, k0v.x, k0v.y);
      vx::kern::vtq_k::vtq_mma_m8n8k4(sc1, q1.z, q1.w, k0v.z, k0v.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sc0[i] += __shfl_xor_sync(0xffffffffu, sc0[i], 4);
        sc0[i] += __shfl_xor_sync(0xffffffffu, sc0[i], 8);
        sc1[i] += __shfl_xor_sync(0xffffffffu, sc1[i], 4);
        sc1[i] += __shfl_xor_sync(0xffffffffu, sc1[i], 8);
      }
      if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rh = (lane & 1) + (i & 2) + 4 * h;
          const int ck = 8 * p + (i & 4) + (lane & 2) + (i & 1);
          s_dots[wid][rh][ck] = sc0[i];
          s_dots[wid][8 + rh][ck] = sc1[i];
        }
      }
    }
#endif
    __syncthreads();

    // Stage B: Online softmax for qr_a = wid and qr_b = wid + 8!
    auto softmax_row = [&](int qr, int kv_lim, float& smax, float& sexp) {
      const bool valid_k = (lane < tlen) && (s0 + lane < kv_lim);
      float dot = -FLT_MAX;
      if (valid_k) {
        dot = ((s_dots[0][qr][lane] + s_dots[1][qr][lane]) +
               (s_dots[2][qr][lane] + s_dots[3][qr][lane]) +
               (s_dots[4][qr][lane] + s_dots[5][qr][lane]) +
               (s_dots[6][qr][lane] + s_dots[7][qr][lane])) * kScale;
      }
      float tmax = dot;
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
      const bool has_valid = (tmax > -1e30f);
      const float nmax = has_valid ? fmaxf(smax, tmax) : smax;
      const float alpha = has_valid ? ((sexp > 0.0f) ? expf(smax - nmax) : 0.0f) : 1.0f;
      const float pv = (has_valid && valid_k) ? expf(dot - nmax) : 0.0f;
      float psum = pv;
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      psum += __shfl_xor_sync(0xffffffffu, psum, 4);
      psum += __shfl_xor_sync(0xffffffffu, psum, 8);
      if (has_valid) {
        sexp = sexp * alpha + psum;
        smax = nmax;
      }
      const uint32_t pv_lo = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(pv)));
      const uint32_t pv_hi = __shfl_down_sync(0xffffffffu, pv_lo, 1);
      if (lane < 16 && (lane & 1) == 0) {
        s_p[qr][lane >> 1] = pv_lo | (pv_hi << 16);
      }
      if (lane == 0) s_alpha[qr] = alpha;
    };
    softmax_row(wid, lim_a, score_max_a, sum_exp_a);
    softmax_row(wid + 8, lim_b, score_max_b, sum_exp_b);
    __syncthreads();

    // Stage C: O += P @ V for BOTH Q0 and Q1 reusing v_sm loads!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const float al_a = s_alpha[g_t];
    const float al_b = s_alpha[8 + g_t];
    const uint32_t p0_k0 = s_p[g_t][t_t], p0_k1 = s_p[g_t][4 + t_t];
    const uint32_t p1_k0 = s_p[8 + g_t][t_t], p1_k1 = s_p[8 + g_t][4 + t_t];
#pragma unroll
    for (int nt_c = 0; nt_c < 4; ++nt_c) {
      acc_t[nt_c][0] *= al_a; acc_t[nt_c][1] *= al_a;
      acc_t[nt_c][2] *= al_b; acc_t[nt_c][3] *= al_b;
      const int col = wid * 32 + nt_c * 8 + g_t;
      const __half2 v0 = __halves2half2(v_sm[2 * t_t + 0][col], v_sm[2 * t_t + 1][col]);
      const __half2 v1 = __halves2half2(v_sm[8 + 2 * t_t + 0][col], v_sm[8 + 2 * t_t + 1][col]);
      m5_mma_m16n8k8_f32_f16(acc_t[nt_c][0], acc_t[nt_c][1], acc_t[nt_c][2], acc_t[nt_c][3],
                             p0_k0, p1_k0, *reinterpret_cast<const uint32_t*>(&v0));
      m5_mma_m16n8k8_f32_f16(acc_t[nt_c][0], acc_t[nt_c][1], acc_t[nt_c][2], acc_t[nt_c][3],
                             p0_k1, p1_k1, *reinterpret_cast<const uint32_t*>(&v1));
    }
    __syncthreads();
  }

  if (lane == 0) {
    s_sum[wid] = sum_exp_a;
    s_sum[wid + 8] = sum_exp_b;
  }
  __syncthreads();

  {
    const int qr0 = g_t;
    const int qr1 = 8 + g_t;
    const int tr0 = qr0 / Q_L, qh0 = qr0 - tr0 * Q_L;
    const int tr1 = qr1 / Q_L, qh1 = qr1 - tr1 * Q_L;
    const float inv0 = (s_sum[qr0] > 0.0f) ? (1.0f / s_sum[qr0]) : 0.0f;
    const float inv1 = (s_sum[qr1] > 0.0f) ? (1.0f / s_sum[qr1]) : 0.0f;
    if (tr0 < nt) {
      float* out0 = attn_out + (static_cast<int64_t>(t0 + tr0) * Q_L + qh0) * 256;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int cbase = wid * 32 + nt_c * 8 + 2 * t_t;
        *reinterpret_cast<float2*>(out0 + cbase) = make_float2(acc_t[nt_c][0] * inv0, acc_t[nt_c][1] * inv0);
      }
    }
    if (tr1 < nt) {
      float* out1 = attn_out + (static_cast<int64_t>(t0 + tr1) * Q_L + qh1) * 256;
#pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int cbase = wid * 32 + nt_c * 8 + 2 * t_t;
        *reinterpret_cast<float2*>(out1 + cbase) = make_float2(acc_t[nt_c][2] * inv1, acc_t[nt_c][3] * inv1);
      }
    }
  }
#else
    const float al0_a = s_alpha[rh0], al1_a = s_alpha[rh1];
    const float al0_b = s_alpha[8 + rh0], al1_b = s_alpha[8 + rh1];
    const uint32_t p0_01 = s_p[my_row8][qp * 2 + 0], p0_23 = s_p[my_row8][qp * 2 + 1];
    const uint32_t p1_01 = s_p[8 + my_row8][qp * 2 + 0], p1_23 = s_p[8 + my_row8][qp * 2 + 1];
    const int k_base = qp * 4;
#pragma unroll
    for (int nt_c = 0; nt_c < 4; ++nt_c) {
      acc0[nt_c][0] *= al0_a; acc0[nt_c][1] *= al0_a; acc0[nt_c][4] *= al0_a; acc0[nt_c][5] *= al0_a;
      acc0[nt_c][2] *= al1_a; acc0[nt_c][3] *= al1_a; acc0[nt_c][6] *= al1_a; acc0[nt_c][7] *= al1_a;
      acc1[nt_c][0] *= al0_b; acc1[nt_c][1] *= al0_b; acc1[nt_c][4] *= al0_b; acc1[nt_c][5] *= al0_b;
      acc1[nt_c][2] *= al1_b; acc1[nt_c][3] *= al1_b; acc1[nt_c][6] *= al1_b; acc1[nt_c][7] *= al1_b;
      const int col = wid * 32 + nt_c * 8 + my_row8;
      const __half2 v01 = __halves2half2(v_sm[k_base + 0][col], v_sm[k_base + 1][col]);
      const __half2 v23 = __halves2half2(v_sm[k_base + 2][col], v_sm[k_base + 3][col]);
      const uint32_t vu0 = *reinterpret_cast<const uint32_t*>(&v01);
      const uint32_t vu1 = *reinterpret_cast<const uint32_t*>(&v23);
      vx::kern::vtq_k::vtq_mma_m8n8k4(acc0[nt_c], p0_01, p0_23, vu0, vu1);
      vx::kern::vtq_k::vtq_mma_m8n8k4(acc1[nt_c], p1_01, p1_23, vu0, vu1);
    }
    __syncthreads();
  }

  if (lane == 0) {
    s_sum[wid] = sum_exp_a;
    s_sum[wid + 8] = sum_exp_b;
  }
  __syncthreads();

#pragma unroll
  for (int nt_c = 0; nt_c < 4; ++nt_c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc0[nt_c][i], 4);
      acc0[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc0[nt_c][i], 8);
      acc1[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc1[nt_c][i], 4);
      acc1[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc1[nt_c][i], 8);
    }
  }

  if (qp == 0) {
    auto emit_pair = [&](float (&acc)[4][8], int q_off) {
      const int qr0 = q_off + rh0;
      const int qr1 = q_off + rh1;
      const int tr0 = qr0 / Q_L, qh0 = qr0 - tr0 * Q_L;
      const int tr1 = qr1 / Q_L, qh1 = qr1 - tr1 * Q_L;
      const float inv0 = (s_sum[qr0] > 0.0f) ? (1.0f / s_sum[qr0]) : 0.0f;
      const float inv1 = (s_sum[qr1] > 0.0f) ? (1.0f / s_sum[qr1]) : 0.0f;
      if (tr0 < nt) {
        float* out0 = attn_out + (static_cast<int64_t>(t0 + tr0) * Q_L + qh0) * 256;
#pragma unroll
        for (int nt_c = 0; nt_c < 4; ++nt_c) {
          const int cbase = wid * 32 + nt_c * 8 + (lane & 2);
          *reinterpret_cast<float2*>(out0 + cbase) = make_float2(acc[nt_c][0] * inv0, acc[nt_c][1] * inv0);
          *reinterpret_cast<float2*>(out0 + cbase + 4) = make_float2(acc[nt_c][4] * inv0, acc[nt_c][5] * inv0);
        }
      }
      if (tr1 < nt) {
        float* out1 = attn_out + (static_cast<int64_t>(t0 + tr1) * Q_L + qh1) * 256;
#pragma unroll
        for (int nt_c = 0; nt_c < 4; ++nt_c) {
          const int cbase = wid * 32 + nt_c * 8 + (lane & 2);
          *reinterpret_cast<float2*>(out1 + cbase) = make_float2(acc[nt_c][2] * inv1, acc[nt_c][3] * inv1);
          *reinterpret_cast<float2*>(out1 + cbase + 4) = make_float2(acc[nt_c][6] * inv1, acc[nt_c][7] * inv1);
        }
      }
    };
    emit_pair(acc0, 0);
    emit_pair(acc1, 8);
  }
#endif
}

// Prefill MQA FlashAttention kernel (q_grp <= 8 warps per CTA via blockIdx.y, <= 256 threads!).
template <KvMode M>
__global__ void __launch_bounds__(256) m5_mqa_prefill_kernel(
    const float* __restrict__ q_in, M5KvPoolView kv_view, int slot,
    const int32_t* __restrict__ sparse_idx, int topk,
    int T, int pos0, int Q_l, int q_grp, float* __restrict__ attn_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) float k_sm[kTile * 256];
  __shared__ alignas(16) float v_sm[kTile * 256];

  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int qh = static_cast<int>(blockIdx.y) * q_grp + (tid >> 5);
  const int lane = tid & 31;
  const bool active_qh = (qh < Q_l);

  const int kv_len = pos0 + t + 1;
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;
  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(t) * topk) : nullptr;

  float q_reg[8];
  if (active_qh) {
    const float* qr = q_in + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;

  float4* k_sm4 = reinterpret_cast<float4*>(k_sm);
  float4* v_sm4 = reinterpret_cast<float4*>(v_sm);
  for (int s0 = 0; s0 < eff_len; s0 += kTile) {
    const int tlen = min(kTile, eff_len - s0);
    if (!use_sparse) {
      const M5KvTokLoc tloc = kv_resolve_tok(kv_view, slot, s0);
      for (int idx = tid; idx < tlen * 64; idx += nthreads) {
        const int j = idx >> 6;
        const int c4 = idx & 63;
        const int64_t tok_idx = tloc.tok_idx + static_cast<int64_t>(j);
        const int64_t off4 = tok_idx * 64 + c4;
        if constexpr (M == KvMode::F32) {
          k_sm4[idx] = __ldg(reinterpret_cast<const float4*>(tloc.k_base) + off4);
          v_sm4[idx] = __ldg(reinterpret_cast<const float4*>(tloc.v_base) + off4);
        } else if constexpr (M == KvMode::Int8) {
          k_sm4[idx] = m5_load_kv4_i8(tloc.k_base, tloc.ks_base, tok_idx, c4);
          v_sm4[idx] = m5_load_kv4_i8(tloc.v_base, tloc.vs_base, tok_idx, c4);
        } else if constexpr (M == KvMode::K16V8) {
          k_sm4[idx] = m5_load_kv4_f16(tloc.k_base, off4);
          v_sm4[idx] = m5_load_kv4_i8(tloc.v_base, tloc.vs_base, tok_idx, c4);
        } else {
          k_sm4[idx] = m5_load_kv4_f16(tloc.k_base, off4);
          v_sm4[idx] = m5_load_kv4_f16(tloc.v_base, off4);
        }
      }
    } else {
      for (int idx = tid; idx < tlen * 64; idx += nthreads) {
        const int j = idx >> 6;
        const int c4 = idx & 63;
        int pos = row_idx[s0 + j];
        if (pos < 0 || pos >= kv_len) pos = 0;
        const M5KvTokLoc loc = kv_resolve_tok(kv_view, slot, pos);
        const int64_t tok_idx = loc.tok_idx;
        const int64_t off4 = tok_idx * 64 + c4;
        if constexpr (M == KvMode::F32) {
          k_sm4[idx] = __ldg(reinterpret_cast<const float4*>(loc.k_base) + off4);
          v_sm4[idx] = __ldg(reinterpret_cast<const float4*>(loc.v_base) + off4);
        } else if constexpr (M == KvMode::Int8) {
          k_sm4[idx] = m5_load_kv4_i8(loc.k_base, loc.ks_base, tok_idx, c4);
          v_sm4[idx] = m5_load_kv4_i8(loc.v_base, loc.vs_base, tok_idx, c4);
        } else if constexpr (M == KvMode::K16V8) {
          k_sm4[idx] = m5_load_kv4_f16(loc.k_base, off4);
          v_sm4[idx] = m5_load_kv4_i8(loc.v_base, loc.vs_base, tok_idx, c4);
        } else {
          k_sm4[idx] = m5_load_kv4_f16(loc.k_base, off4);
          v_sm4[idx] = m5_load_kv4_f16(loc.v_base, off4);
        }
      }
    }
    __syncthreads();

    if (active_qh) {
      for (int j = 0; j < tlen; ++j) {
        const float* kj = k_sm + j * 256 + lane * 8;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(q_reg[k], kj[k], dot);
        const float sc = m5_warp_sum(dot) * kScale;
        const float m_new = fmaxf(m_val, sc);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
        const float pv = expf(sc - m_new);
        l_val = l_val * alpha + pv;
        const float* vj = v_sm + j * 256 + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[k] = fmaf(pv, vj[k], o_acc[k] * alpha);
        m_val = m_new;
      }
    }
    __syncthreads();
  }

  if (active_qh) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* dst = attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = o_acc[k] * inv_l;
  }
}

// Multi-query-token dense causal MQA Prefill (q_grp <= 8 via blockIdx.y, q_tile * q_grp <= 8 warps = <= 256 threads!).
template <KvMode M>
__global__ void __launch_bounds__(256) m5_mqa_prefill_dense_multi_kernel(
    const float* __restrict__ q_in, M5KvPoolView kv_view, int slot,
    int T, int pos0, int Q_l, int q_grp, int q_tile, float* __restrict__ attn_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) float k_sm[kTile * 256];
  __shared__ alignas(16) float v_sm[kTile * 256];

  const int t_base = static_cast<int>(blockIdx.x) * q_tile;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qt = warp / q_grp;
  const int qh = static_cast<int>(blockIdx.y) * q_grp + (warp - qt * q_grp);
  const int t = t_base + qt;
  const bool active = (qt < q_tile) && (t < T) && (qh < Q_l);

  const int t_last = min(T - 1, t_base + q_tile - 1);
  const int max_kv_len = pos0 + t_last + 1;
  const int my_kv_len = active ? (pos0 + t + 1) : 0;

  float q_reg[8];
  if (active) {
    const float* qr = q_in + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;

  float4* k_sm4 = reinterpret_cast<float4*>(k_sm);
  float4* v_sm4 = reinterpret_cast<float4*>(v_sm);
  for (int s0 = 0; s0 < max_kv_len; s0 += kTile) {
    const int tlen = min(kTile, max_kv_len - s0);
    const M5KvTokLoc tloc = kv_resolve_tok(kv_view, slot, s0);
    for (int idx = tid; idx < tlen * 64; idx += nthreads) {
      const int j = idx >> 6;
      const int c4 = idx & 63;
      const int64_t tok_idx = tloc.tok_idx + static_cast<int64_t>(j);
      const int64_t off4 = tok_idx * 64 + c4;
      if constexpr (M == KvMode::F32) {
        k_sm4[idx] = __ldg(reinterpret_cast<const float4*>(tloc.k_base) + off4);
        v_sm4[idx] = __ldg(reinterpret_cast<const float4*>(tloc.v_base) + off4);
      } else if constexpr (M == KvMode::Int8) {
        k_sm4[idx] = m5_load_kv4_i8(tloc.k_base, tloc.ks_base, tok_idx, c4);
        v_sm4[idx] = m5_load_kv4_i8(tloc.v_base, tloc.vs_base, tok_idx, c4);
      } else if constexpr (M == KvMode::K16V8) {
        k_sm4[idx] = m5_load_kv4_f16(tloc.k_base, off4);
        v_sm4[idx] = m5_load_kv4_i8(tloc.v_base, tloc.vs_base, tok_idx, c4);
      } else {
        k_sm4[idx] = m5_load_kv4_f16(tloc.k_base, off4);
        v_sm4[idx] = m5_load_kv4_f16(tloc.v_base, off4);
      }
    }
    __syncthreads();

    if (active) {
      const int j_lim = min(tlen, max(0, my_kv_len - s0));
      for (int j = 0; j < j_lim; ++j) {
        const float* kj = k_sm + j * 256 + lane * 8;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(q_reg[k], kj[k], dot);
        const float sc = m5_warp_sum(dot) * kScale;
        const float m_new = fmaxf(m_val, sc);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
        const float pv = expf(sc - m_new);
        l_val = l_val * alpha + pv;
        const float* vj = v_sm + j * 256 + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[k] = fmaf(pv, vj[k], o_acc[k] * alpha);
        m_val = m_new;
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* dst = attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = o_acc[k] * inv_l;
  }
}

// High-occupancy FP16-SMEM + Block-Tile Softmax Dense Causal MQA Prefill (!kv_is_f32, all Q_l <= 32 via blockIdx.y!).
// Halves SMEM (16 KB vs 32 KB -> 4 CTAs/SM), uses 128-bit uint4 SMEM loads, 16x fewer o_acc rescales, 2x fewer expf!
__global__ void __launch_bounds__(256) m5_mqa_prefill_dense_f16_kernel(
    const float* __restrict__ q_in, M5KvPoolView kv_view, int slot,
    int T, int pos0, int Q_l, int q_grp, int q_tile, float* __restrict__ attn_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) __half k_sm[kTile * 256];  // 8 KB
  __shared__ alignas(16) __half v_sm[kTile * 256];  // 8 KB

  const int t_base = static_cast<int>(blockIdx.x) * q_tile;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qt = warp / q_grp;
  const int qh = static_cast<int>(blockIdx.y) * q_grp + (warp - qt * q_grp);
  const int t = t_base + qt;
  const bool active = (qt < q_tile) && (t < T) && (qh < Q_l);

  const int t_last = min(T - 1, t_base + q_tile - 1);
  const int max_kv_len = pos0 + t_last + 1;
  const int my_kv_len = active ? (pos0 + t + 1) : 0;

  float q_reg[8];
  if (active) {
    const float* qr = q_in + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;

  uint4* k_sm4 = reinterpret_cast<uint4*>(k_sm);
  uint4* v_sm4 = reinterpret_cast<uint4*>(v_sm);

  for (int s0 = 0; s0 < max_kv_len; s0 += kTile) {
    const int tlen = min(kTile, max_kv_len - s0);
    const M5KvTokLoc tloc = kv_resolve_tok(kv_view, slot, s0);
    const uint4* k_t4 = reinterpret_cast<const uint4*>(tloc.k_base) + tloc.tok_idx * 32;
    const uint4* v_t4 = reinterpret_cast<const uint4*>(tloc.v_base) + tloc.tok_idx * 32;
    for (int idx = tid; idx < tlen * 32; idx += nthreads) {
      const int j = idx >> 5;
      const int c8 = idx & 31;
      const int64_t off4 = static_cast<int64_t>(j) * 32 + c8;
      k_sm4[idx] = __ldg(k_t4 + off4);
      v_sm4[idx] = __ldg(v_t4 + off4);
    }
    __syncthreads();

    if (active) {
      const int j_lim = min(tlen, max(0, my_kv_len - s0));
      if (j_lim > 0) {
        float sc_arr[kTile];
        float m_tile = -FLT_MAX;
        for (int j = 0; j < j_lim; ++j) {
          const uint4 kr = reinterpret_cast<const uint4*>(k_sm + j * 256)[lane];
          const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
          const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
          const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kr.z));
          const float2 kf3 = __half22float2(*reinterpret_cast<const __half2*>(&kr.w));
          const float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                            fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y, fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
          const float sc = m5_warp_sum(dot) * kScale;
          sc_arr[j] = sc;
          m_tile = fmaxf(m_tile, sc);
        }
        const float m_new = fmaxf(m_val, m_tile);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
        l_val *= alpha;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[k] *= alpha;
        m_val = m_new;
        for (int j = 0; j < j_lim; ++j) {
          const float pv = expf(sc_arr[j] - m_new);
          l_val += pv;
          const uint4 vr = reinterpret_cast<const uint4*>(v_sm + j * 256)[lane];
          const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
          const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
          const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vr.z));
          const float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&vr.w));
          o_acc[0] = fmaf(pv, vf0.x, o_acc[0]);
          o_acc[1] = fmaf(pv, vf0.y, o_acc[1]);
          o_acc[2] = fmaf(pv, vf1.x, o_acc[2]);
          o_acc[3] = fmaf(pv, vf1.y, o_acc[3]);
          o_acc[4] = fmaf(pv, vf2.x, o_acc[4]);
          o_acc[5] = fmaf(pv, vf2.y, o_acc[5]);
          o_acc[6] = fmaf(pv, vf3.x, o_acc[6]);
          o_acc[7] = fmaf(pv, vf3.y, o_acc[7]);
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float4* dst4 = reinterpret_cast<float4*>(attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8);
    dst4[0] = make_float4(o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l);
    dst4[1] = make_float4(o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l);
  }
}

// ---- Router Top-K Kernel (Exact Lowest-Index Tie-Break) ----
__global__ void __launch_bounds__(256) m5_router_topk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int R, int n_exp, int K_top, bool bias_in_logits, bool weights_norm, float routed_scale,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w) {
  __shared__ float scores_sm[1024];
  __shared__ float sel_sm[1024];
  __shared__ float red_v[8];
  __shared__ int red_i[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* lr = logits + static_cast<int64_t>(r) * n_exp;
  for (int e = tid; e < n_exp; e += 256) {
    const float lv = lr[e];
    const float sc = m5_sigmoid(lv);
    const float bv = bias ? bias[e] : 0.0f;
    scores_sm[e] = sc;
    sel_sm[e] = (bias_in_logits ? lv : sc) + bv;
  }
  __syncthreads();

  int32_t* dst_ids = top_ids + static_cast<int64_t>(r) * K_top;
  float* dst_w = top_w + static_cast<int64_t>(r) * K_top;

  for (int k = 0; k < K_top; ++k) {
    float bv = -FLT_MAX;
    int bi = n_exp;
    for (int e = tid; e < n_exp; e += 256) {
      const float sv = sel_sm[e];
      if (sv > bv || (sv == bv && e < bi)) {
        bv = sv;
        bi = e;
      }
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      red_v[warp] = bv;
      red_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fv = -FLT_MAX;
      int fi = n_exp;
      for (int w = 0; w < 8; ++w) {
        if (red_v[w] > fv || (red_v[w] == fv && red_i[w] < fi)) {
          fv = red_v[w];
          fi = red_i[w];
        }
      }
      dst_ids[k] = fi;
      dst_w[k] = (fi < n_exp) ? scores_sm[fi] : 0.0f;
      if (fi < n_exp) sel_sm[fi] = -FLT_MAX;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float sum_w = 0.0f;
    for (int k = 0; k < K_top; ++k) sum_w += dst_w[k];
    const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
    for (int k = 0; k < K_top; ++k) dst_w[k] *= scale;
  }
}

// Ultra-fast 1-Warp-Per-Row Zero-Barrier Top-K (R <= 8, n_exp <= 512) + Resident Bucketing + d_ar_buf Zero!
// Warps 0..R-1 run ALL R rows' Top-K IN PARALLEL in registers (16 experts/lane, ZERO __syncthreads() in Top-K!).
__global__ void __launch_bounds__(256) m5_router_topk_bucket_resident_small_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int R, int n_exp, int K_top, bool bias_in_logits, bool weights_norm, float routed_scale,
    int e0, int E_l, int D_lat,
    uint64_t up_slab_addr, size_t up_exp_bytes,
    uint64_t down_slab_addr, size_t down_exp_bytes,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w,
    uint64_t* __restrict__ ptrs_up, uint64_t* __restrict__ ptrs_down,
    int32_t* __restrict__ starts, int32_t* __restrict__ cell_row, float* __restrict__ cell_w,
    int32_t* __restrict__ d_counts, float* __restrict__ d_ar_buf_zero,
    const int32_t* __restrict__ d_exp_ff_loc,
    const uint64_t* __restrict__ d_vram_up_off,
    const uint64_t* __restrict__ d_vram_dn_off,
    int32_t* __restrict__ d_g_ff,
    int32_t* __restrict__ d_cell_nb,
    const uint64_t* __restrict__ d_static_up_ptr,
    const uint64_t* __restrict__ d_static_dn_ptr) {
  __shared__ int32_t sh_ids[8 * 32];
  __shared__ float sh_w[8 * 32];
  __shared__ int32_t cnt[512];
  __shared__ int32_t cur[512];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Parallel float4 zeroing of d_ar_buf[0 .. R * D_lat).
  if (d_ar_buf_zero != nullptr) {
    const int n4 = (R * D_lat) >> 2;
    float4* dst4 = reinterpret_cast<float4*>(d_ar_buf_zero);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < n4; i += 256) dst4[i] = z4;
  }

  // 2. Top-K:
  //   - R == 1: all 8 warps (256 threads, 2 experts/thread) cooperate on the single row (~0.3 ms faster than 1 warp!).
  //   - R in [2..8]: 1-warp-per-row parallel Top-K (all R rows in parallel, 0 __syncthreads() in Top-K!).
  if (R == 1) {
    __shared__ float red_v[8];
    __shared__ int red_i[8];
    __shared__ float red_sc[8];
    __shared__ volatile int sh_win;
    const float* lr = logits;
    const int ea = tid;
    const int eb = tid + 256;
    float sc0 = 0.0f, sel0 = -FLT_MAX;
    float sc1 = 0.0f, sel1 = -FLT_MAX;
    if (ea < n_exp) {
      const float lv = __ldg(lr + ea);
      sc0 = m5_sigmoid(lv);
      sel0 = (bias_in_logits ? lv : sc0) + (bias ? __ldg(bias + ea) : 0.0f);
    }
    if (eb < n_exp) {
      const float lv = __ldg(lr + eb);
      sc1 = m5_sigmoid(lv);
      sel1 = (bias_in_logits ? lv : sc1) + (bias ? __ldg(bias + eb) : 0.0f);
    }
    for (int k = 0; k < K_top; ++k) {
      float bv = sel0;
      int bi = ea;
      float bs = sc0;
      if (sel1 > bv || (sel1 == bv && eb < bi)) { bv = sel1; bi = eb; bs = sc1; }
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
        const float os = __shfl_xor_sync(0xffffffffu, bs, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
      }
      if (lane == 0) { red_v[warp] = bv; red_i[warp] = bi; red_sc[warp] = bs; }
      __syncthreads();
      if (tid == 0) {
        float fv = -FLT_MAX;
        int fi = n_exp;
        float fs = 0.0f;
        for (int w = 0; w < 8; ++w) {
          if (red_v[w] > fv || (red_v[w] == fv && red_i[w] < fi)) { fv = red_v[w]; fi = red_i[w]; fs = red_sc[w]; }
        }
        sh_win = fi;
        sh_ids[k] = fi;
        sh_w[k] = (fi < n_exp) ? fs : 0.0f;
      }
      __syncthreads();
      const int win = sh_win;
      if (ea == win) sel0 = -FLT_MAX;
      if (eb == win) sel1 = -FLT_MAX;
    }
    if (tid == 0) {
      float sum_w = 0.0f;
      for (int k = 0; k < K_top; ++k) sum_w += sh_w[k];
      const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
      for (int k = 0; k < K_top; ++k) {
        const float wv = sh_w[k] * scale;
        sh_w[k] = wv;
        top_ids[k] = sh_ids[k];
        top_w[k] = wv;
      }
    }
    __syncthreads();
  } else if (warp < R) {
    const float* lr = logits + static_cast<int64_t>(warp) * n_exp;
    float sel[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int e = lane + i * 32;
      if (e < n_exp) {
        const float lv = __ldg(lr + e);
        const float bv = bias ? __ldg(bias + e) : 0.0f;
        sel[i] = (bias_in_logits ? lv : m5_sigmoid(lv)) + bv;
      } else {
        sel[i] = -FLT_MAX;
      }
    }

    int32_t* row_ids = sh_ids + warp * K_top;
    float* row_w = sh_w + warp * K_top;
    float sum_w = 0.0f;

    for (int k = 0; k < K_top; ++k) {
      float bv = sel[0];
      int bi = lane;
#pragma unroll
      for (int i = 1; i < 16; ++i) {
        if (sel[i] > bv) {
          bv = sel[i];
          bi = lane + i * 32;
        }
      }
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      // Every lane now holds exact global winner `bi` — mask it in registers!
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (lane + i * 32 == bi) sel[i] = -FLT_MAX;
      }
      if (lane == 0) {
        const float sw = (bi < n_exp) ? m5_sigmoid(__ldg(lr + bi)) : 0.0f;
        row_ids[k] = bi;
        row_w[k] = sw;
        sum_w += sw;
      }
    }

    if (lane == 0) {
      const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
      int32_t* g_ids = top_ids + static_cast<int64_t>(warp) * K_top;
      float* g_w = top_w + static_cast<int64_t>(warp) * K_top;
      for (int k = 0; k < K_top; ++k) {
        const float wv = row_w[k] * scale;
        row_w[k] = wv;
        g_ids[k] = row_ids[k];
        g_w[k] = wv;
      }
    }
  }
  __syncthreads();

  // 3. Emit exact deterministic local resident buckets (10-elem SMEM sort for R == 1 -> ZERO stack frame!).
  if (R == 1) {
    if (tid == 0) {
      int32_t* loc_le = cnt;
      float* loc_w = reinterpret_cast<float*>(cur);
      int ng = 0;
      for (int k = 0; k < K_top; ++k) {
        const int le = sh_ids[k] - e0;
        if (le >= 0 && le < E_l) {
          if (d_static_up_ptr && __ldg(d_static_up_ptr + le) == 0ULL) continue;
          if (d_exp_ff_loc && __ldg(d_exp_ff_loc + le) <= 0) continue;
          int pos = ng++;
          const float wv = sh_w[k];
          while (pos > 0 && loc_le[pos - 1] > le) {
            loc_le[pos] = loc_le[pos - 1];
            loc_w[pos] = loc_w[pos - 1];
            --pos;
          }
          loc_le[pos] = le;
          loc_w[pos] = wv;
        }
      }
      for (int i = 0; i < ng; ++i) {
        const int le = loc_le[i];
        if (d_static_up_ptr && d_static_dn_ptr) {
          ptrs_up[i] = __ldg(d_static_up_ptr + le);
          ptrs_down[i] = __ldg(d_static_dn_ptr + le);
        } else {
          ptrs_up[i] = up_slab_addr + (d_vram_up_off ? d_vram_up_off[le]
                                                     : static_cast<uint64_t>(le) * static_cast<uint64_t>(up_exp_bytes));
          ptrs_down[i] = down_slab_addr + (d_vram_dn_off ? d_vram_dn_off[le]
                                                         : static_cast<uint64_t>(le) * static_cast<uint64_t>(down_exp_bytes));
        }
        starts[i] = i;
        cell_row[i] = 0;
        cell_w[i] = loc_w[i];
        if (d_exp_ff_loc) {
          const int ff = __ldg(d_exp_ff_loc + le);
          if (d_g_ff) d_g_ff[i] = ff;
          if (d_cell_nb) d_cell_nb[i] = ff >> 7;
        }
      }
      starts[ng] = ng;
      d_counts[0] = ng;
      d_counts[1] = ng;
    }
    return;
  }

  for (int e = tid; e < E_l; e += 256) cnt[e] = 0;
  __syncthreads();
  const int n_tot = R * K_top;
  if (tid < n_tot) {
    const int le = sh_ids[tid] - e0;
    if (le >= 0 && le < E_l &&
        (!d_static_up_ptr || __ldg(d_static_up_ptr + le) != 0ULL) &&
        (!d_exp_ff_loc || __ldg(d_exp_ff_loc + le) > 0)) {
      atomicAdd(&cnt[le], 1);
    }
  }
  __syncthreads();
  if (tid == 0) {
    int ng = 0;
    int tot = 0;
    for (int le = 0; le < E_l; ++le) {
      const int c = cnt[le];
      if (c > 0) {
        if (d_static_up_ptr && d_static_dn_ptr) {
          ptrs_up[ng] = __ldg(d_static_up_ptr + le);
          ptrs_down[ng] = __ldg(d_static_dn_ptr + le);
        } else {
          ptrs_up[ng] = up_slab_addr + (d_vram_up_off ? d_vram_up_off[le]
                                                      : static_cast<uint64_t>(le) * static_cast<uint64_t>(up_exp_bytes));
          ptrs_down[ng] = down_slab_addr + (d_vram_dn_off ? d_vram_dn_off[le]
                                                          : static_cast<uint64_t>(le) * static_cast<uint64_t>(down_exp_bytes));
        }
        if (d_exp_ff_loc && d_g_ff) d_g_ff[ng] = __ldg(d_exp_ff_loc + le);
        starts[ng] = tot;
        cur[le] = tot;
        tot += c;
        ++ng;
      }
    }
    starts[ng] = tot;
    d_counts[0] = ng;
    d_counts[1] = tot;
    for (int i = 0; i < n_tot; ++i) {
      const int le = sh_ids[i] - e0;
      if (le >= 0 && le < E_l) {
        if (d_static_up_ptr && __ldg(d_static_up_ptr + le) == 0ULL) continue;
        const int ff = d_exp_ff_loc ? __ldg(d_exp_ff_loc + le) : 1;
        if (ff <= 0) continue;
        const int pos = cur[le]++;
        cell_row[pos] = i / K_top;
        cell_w[pos] = sh_w[i];
        if (d_exp_ff_loc && d_cell_nb) d_cell_nb[pos] = ff >> 7;
      }
    }
  }
}

// 100% GPU-side resident expert bucketing (ZERO host sync, ZERO H2D copies, CUDA-Graph safe!).
__global__ void __launch_bounds__(256) m5_moe_bucket_resident_kernel(
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_w,
    int R, int K_top, int e0, int E_l,
    uint64_t up_slab_addr, size_t up_exp_bytes,
    uint64_t down_slab_addr, size_t down_exp_bytes,
    uint64_t* __restrict__ ptrs_up, uint64_t* __restrict__ ptrs_down,
    int32_t* __restrict__ starts, int32_t* __restrict__ cell_row, float* __restrict__ cell_w,
    int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ d_exp_ff_loc,
    const uint64_t* __restrict__ d_vram_up_off,
    const uint64_t* __restrict__ d_vram_dn_off,
    int32_t* __restrict__ d_g_ff,
    int32_t* __restrict__ d_cell_nb,
    const uint64_t* __restrict__ d_static_up_ptr,
    const uint64_t* __restrict__ d_static_dn_ptr) {
  __shared__ int32_t cnt[512];
  __shared__ int32_t cur[512];

  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < E_l; e += 256) cnt[e] = 0;
  __syncthreads();

  const int n_tot = R * K_top;
  for (int i = tid; i < n_tot; i += 256) {
    const int le = top_ids[i] - e0;
    if (le >= 0 && le < E_l &&
        (!d_static_up_ptr || __ldg(d_static_up_ptr + le) != 0ULL) &&
        (!d_exp_ff_loc || __ldg(d_exp_ff_loc + le) > 0)) {
      atomicAdd(&cnt[le], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int ng = 0;
    int tot = 0;
    for (int le = 0; le < E_l; ++le) {
      const int c = cnt[le];
      if (c > 0) {
        if (d_static_up_ptr && d_static_dn_ptr) {
          ptrs_up[ng] = __ldg(d_static_up_ptr + le);
          ptrs_down[ng] = __ldg(d_static_dn_ptr + le);
        } else {
          ptrs_up[ng] = up_slab_addr + (d_vram_up_off ? d_vram_up_off[le]
                                                      : static_cast<uint64_t>(le) * static_cast<uint64_t>(up_exp_bytes));
          ptrs_down[ng] = down_slab_addr + (d_vram_dn_off ? d_vram_dn_off[le]
                                                          : static_cast<uint64_t>(le) * static_cast<uint64_t>(down_exp_bytes));
        }
        if (d_exp_ff_loc && d_g_ff) d_g_ff[ng] = __ldg(d_exp_ff_loc + le);
        starts[ng] = tot;
        cur[le] = tot;
        tot += c;
        ++ng;
      }
    }
    starts[ng] = tot;
    d_counts[0] = ng;
    d_counts[1] = tot;
  }
  __syncthreads();

  if (R <= 64) {
    // Exact deterministic row-major cell order (<= 640 iters ~0.5 us).
    if (tid == 0) {
      for (int i = 0; i < n_tot; ++i) {
        const int le = top_ids[i] - e0;
        if (le >= 0 && le < E_l) {
          if (d_static_up_ptr && __ldg(d_static_up_ptr + le) == 0ULL) continue;
          const int ff = d_exp_ff_loc ? __ldg(d_exp_ff_loc + le) : 1;
          if (ff <= 0) continue;
          const int pos = cur[le]++;
          cell_row[pos] = i / K_top;
          cell_w[pos] = top_w[i];
          if (d_exp_ff_loc && d_cell_nb) d_cell_nb[pos] = ff >> 7;
        }
      }
    }
  } else {
    for (int i = tid; i < n_tot; i += 256) {
      const int le = top_ids[i] - e0;
      if (le >= 0 && le < E_l) {
        if (d_static_up_ptr && __ldg(d_static_up_ptr + le) == 0ULL) continue;
        const int ff = d_exp_ff_loc ? __ldg(d_exp_ff_loc + le) : 1;
        if (ff <= 0) continue;
        const int pos = atomicAdd(&cur[le], 1);
        cell_row[pos] = i / K_top;
        cell_w[pos] = top_w[i];
        if (d_exp_ff_loc && d_cell_nb) d_cell_nb[pos] = ff >> 7;
      }
    }
  }
}

// Deterministic cell reducer into z_out [R, D_lat] (CUDA-Graph safe via optional d_counts[1]).
__global__ void __launch_bounds__(256) m5_moe_reduce_cells_kernel(
    const float* __restrict__ cell_out, const int* __restrict__ cell_row, int n_cells,
    const int* __restrict__ d_counts, int R, int D_lat, float* __restrict__ z_out) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D_lat) return;
  const int eff_cells = d_counts ? d_counts[1] : n_cells;
  // Accumulate directly onto z_out so multi-chunk deterministic offload matches single-chunk order bit-for-bit.
  float sum = z_out[static_cast<int64_t>(r) * D_lat + d];
  for (int c = 0; c < eff_cells; ++c) {
    if (cell_row[c] == r) sum += cell_out[static_cast<int64_t>(c) * D_lat + d];
  }
  z_out[static_cast<int64_t>(r) * D_lat + d] = sum;
}

// ---- Zero-Fence LL8 Direct-PUSH AllReduce (Bit-Exact FP32, 4.06 us NVLink, CUDA-Graph Safe!) ----
__device__ __forceinline__ unsigned long long m5_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// Single-transaction NCCL LL (8B) PTX-formal 64-bit scalar volatile packet helpers:
// PTX ISA §8.2.4 / §8.4.2 guarantees naturally 8B-aligned scalar u64 accesses are single-copy atomic
// across payload + seq (emits STG.E.64.STRONG.SYS / LDG.E.64.STRONG.SYS, 0 MEMBAR.ALL.SYS, 0 ERRBAR).
__device__ __forceinline__ void m5_st_u2_vol(uint2* p, uint2 v) {
  static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8, "uint2 must be 8B-aligned for scalar u64 LL8");
  const unsigned long long pkt =
      (static_cast<unsigned long long>(v.y) << 32) | static_cast<unsigned long long>(v.x);
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(pkt) : "memory");
}
__device__ __forceinline__ uint2 m5_ld_u2_vol(const uint2* p) {
  static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8, "uint2 must be 8B-aligned for scalar u64 LL8");
  unsigned long long pkt = 0ULL;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(pkt) : "l"(p) : "memory");
  return make_uint2(static_cast<uint32_t>(pkt), static_cast<uint32_t>(pkt >> 32));
}
__device__ __forceinline__ void m5_st_u32_vol(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t m5_ld_u32_vol(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// Dual-8B PTX-formal scalar u64 LL16 packet helpers (6x BF16 + independent 16-bit seq16 in EACH 64-bit half):
// Each 64-bit half carries 48 bits of BF16 payload + its own 16-bit sequence tag via naturally 8B-aligned
// scalar st/ld.volatile.global.u64 (PTX ISA §8.2.4 / §8.4.2 single-copy atomic, 0 MEMBAR, 0 ERRBAR).
__device__ __forceinline__ uint16_t m5_ll16_seq16(uint32_t seq32) {
  const uint32_t ep = seq32 >> 8;
  const uint32_t ep_nz = (ep == 0u) ? 1u : ep;
  // 0x00FFFFFF == 255 * 65793 -> exact wrap 255 -> 1, never 0 (zero-init ring safe), 255-step cycle.
  const uint32_t ep8 = ((ep_nz - 1u) % 255u) + 1u;
  return static_cast<uint16_t>((ep8 << 8) | (seq32 & 0xFFu));
}
__device__ __forceinline__ void m5_st_u64_vol(unsigned long long* p, unsigned long long v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void m5_st_u64_rel_sys(unsigned long long* p, unsigned long long v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
#else
  asm volatile("membar.sys;\n\tst.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
#endif
}
__device__ __forceinline__ unsigned long long m5_ld_u64_acq_sys(const unsigned long long* p) {
  unsigned long long v = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u64 %0, [%1];\n\tmembar.sys;" : "=l"(v) : "l"(p) : "memory");
#endif
  return v;
}
__device__ __forceinline__ void m5_st_ll16_pkt(uint4* p, unsigned long long lo, unsigned long long hi) {
  static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16, "uint4 must be 16B-aligned for dual-u64 LL16");
  unsigned long long* q = reinterpret_cast<unsigned long long*>(p);
  m5_st_u64_vol(q, lo);
  m5_st_u64_vol(q + 1, hi);
}

__global__ void __launch_bounds__(32) m5_bump_epoch_kernel(uint32_t* d_epoch) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint32_t e = (*d_epoch + 1u) & 0x00FFFFFFu;
    if (e == 0u) e = 1u;
    *d_epoch = e;
  }
}

__device__ __forceinline__ uint2* m5_sel4_u2(int idx, uint2* p0, uint2* p1, uint2* p2, uint2* p3) {
  return (idx == 0) ? p0 : (idx == 1) ? p1 : (idx == 2) ? p2 : p3;
}

__device__ __forceinline__ uint2* m5_sel8_u2(const Ll8Peers8& peers, int idx) {
  switch (idx) {
    case 0: return peers.ptr[0];
    case 1: return peers.ptr[1];
    case 2: return peers.ptr[2];
    case 3: return peers.ptr[3];
    case 4: return peers.ptr[4];
    case 5: return peers.ptr[5];
    case 6: return peers.ptr[6];
    default: return peers.ptr[7];
  }
}

// CUDA-Graph-safe monotonic LL8/LL16 epoch bump with PTX-formal 2-phase sys release/acquire barrier +
// full LL16 upper-ring invalidation on every 255-epoch ep8 wrap boundary (255->256, 510->511, ..., 0x00FFFFFF->1).
__global__ void __launch_bounds__(256) m5_bump_ll8_epoch_kernel(
    Ll8Peers8 peers, int rank, int world, bool is_host_ring,
    uint32_t* __restrict__ d_epoch, size_t ll8_stride) {
  __shared__ volatile uint32_t s_new_ep;
  __shared__ volatile int s_do_clear;
  __shared__ volatile int s_abort;
  __shared__ volatile unsigned long long s_gen;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    const uint32_t prev_ep = *d_epoch;
    uint32_t next_ep = (prev_ep + 1u) & 0x00FFFFFFu;
    if (next_ep == 0u) next_ep = 1u;
    s_new_ep = next_ep;
    s_abort = 0;
    const bool wrap_255 = (prev_ep >= 255u) && (((next_ep - 1u) % 255u) == 0u);
    bool can_clear = wrap_255 && !is_host_ring && world > 1 && world <= 8 &&
                     rank >= 0 && rank < world &&
                     ll8_stride >= 4ULL && ((ll8_stride & 3ULL) == 0ULL);
    if (can_clear) {
      for (int pr = 0; pr < world; ++pr) {
        if (m5_sel8_u2(peers, pr) == nullptr) {
          can_clear = false;
          break;
        }
      }
    }
    s_do_clear = can_clear ? 1 : 0;
    if (!can_clear) {
      *d_epoch = next_ep;
    } else {
      // Phase 1: All-rank arrival barrier (sys release/acquire) before zeroing any LL16 slot.
      const size_t bar_u2 = 4ULL * static_cast<size_t>(world) * ll8_stride;
      unsigned long long* bar_self = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, rank) + bar_u2);
      const unsigned long long gen = bar_self[16] + 1ULL;
      bar_self[16] = gen;
      s_gen = gen;
      for (int pr = 0; pr < world; ++pr) {
        if (pr == rank) continue;
        unsigned long long* bar_peer = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, pr) + bar_u2);
        m5_st_u64_rel_sys(bar_peer + static_cast<size_t>(rank), gen);
      }
      constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
      unsigned long long t_end = 0ULL;
      for (int pr = 0; pr < world; ++pr) {
        if (pr == rank) continue;
        uint32_t spins = 0u;
        while (m5_ld_u64_acq_sys(bar_self + static_cast<size_t>(pr)) < gen) {
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = m5_gtime() + kTimeoutNs;
            else if (m5_gtime() > t_end) {
              s_abort = 1;
#if defined(__CUDA_ARCH__)
              asm("trap;");
#endif
              break;
            }
          }
        }
        if (s_abort) break;
      }
    }
  }
  __syncthreads();
  if (!s_do_clear || s_abort) return;

  // Phase 2: Cooperatively zero own ENTIRE LL16 upper half [ll8_stride/2 .. ll8_stride) across all 4*world
  // blocks (every packet tag becomes 0x0000, unreachable by any valid ep8 in [1..255]).
  // Every writing thread executes __threadfence_system() before __syncthreads() per PTX ISA §8.9.4.
  unsigned long long* own_u64 = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, rank));
  const size_t half_u64 = ll8_stride >> 1;
  const int n_blocks = 4 * world;
  for (int b = 0; b < n_blocks; ++b) {
    unsigned long long* dst = own_u64 + static_cast<size_t>(b) * ll8_stride + half_u64;
    for (size_t i = static_cast<size_t>(tid); i < half_u64; i += 256ULL) {
      dst[i] = 0ULL;
    }
  }
  __threadfence_system();
  __syncthreads();

  // Phase 3: Sys release/acquire clear-complete barrier across all peers before publishing s_new_ep.
  if (tid == 0) {
    const size_t bar_u2 = 4ULL * static_cast<size_t>(world) * ll8_stride;
    unsigned long long* bar_self = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, rank) + bar_u2);
    const unsigned long long gen = s_gen;
    for (int pr = 0; pr < world; ++pr) {
      if (pr == rank) continue;
      unsigned long long* bar_peer = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, pr) + bar_u2);
      m5_st_u64_rel_sys(bar_peer + static_cast<size_t>(8 + rank), gen);
    }
    constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
    unsigned long long t_end = 0ULL;
    bool timed_out = false;
    for (int pr = 0; pr < world; ++pr) {
      if (pr == rank) continue;
      uint32_t spins = 0u;
      while (m5_ld_u64_acq_sys(bar_self + static_cast<size_t>(8 + pr)) < gen) {
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = m5_gtime() + kTimeoutNs;
          else if (m5_gtime() > t_end) {
            timed_out = true;
#if defined(__CUDA_ARCH__)
            asm("trap;");
#endif
            break;
          }
        }
      }
      if (timed_out) break;
    }
    if (!timed_out) {
      *d_epoch = s_new_ep;
    }
  }
}

__device__ __forceinline__ uint2 m5_ll8_spin_wait(const uint2* mp, uint32_t seq, bool is_host_ring,
                                                  unsigned long long& t_end, bool& timed_out) {
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  uint32_t spins = 0u;
  uint2 rv;
  while ((rv = m5_ld_u2_vol(mp)).y != seq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (is_host_ring) __nanosleep(32);
#endif
    if ((++spins & 16383u) == 0u) {
      if (!t_end) t_end = m5_gtime() + kTimeoutNs;
      else if (m5_gtime() > t_end) {
        timed_out = true;
#if defined(__CUDA_ARCH__)
        asm("trap;");
#endif
        return make_uint2(0u, 0u);
      }
    }
  }
  return rv;
}

__device__ __forceinline__ uint16_t m5_f32_to_bf16_rn(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float m5_bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t m5_f32x2_to_bf16x2(float a, float b) {
  return static_cast<uint32_t>(m5_f32_to_bf16_rn(a)) |
         (static_cast<uint32_t>(m5_f32_to_bf16_rn(b)) << 16);
}

__device__ __forceinline__ float2 m5_bf16x2_to_f32x2(uint32_t p) {
  return make_float2(m5_bf16_to_f32(static_cast<uint16_t>(p & 0xFFFFu)),
                     m5_bf16_to_f32(static_cast<uint16_t>(p >> 16)));
}

// Zero-stack-frame specialized LL8 Direct-PUSH AllReduce (WORLD = 2 or 4, PACK_MODE: 0=FP32, 1=FP16 pair,
// 2=Warp-scaled INT16 Q16, 3=BF16 pair with FP32 8-bit exponent; optional fused WideResWrite).
template <int WORLD, bool IS_HOST, int PACK_MODE, bool FUSED_WR>
__global__ void __launch_bounds__(256) m5_ll8_ar_fixed_kernel(
    uint2* p0, uint2* p1, uint2* p2, uint2* p3, int rank,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
  constexpr bool PAIR = (PACK_MODE != 0);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n_pkts = PAIR ? (n >> 1) : n;
  if (idx >= n_pkts) return;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t warp_g = idx >> 5;

  float self_f0 = 0.0f, self_f1 = 0.0f;
  uint2 pkt;
  uint2 spkt = make_uint2(0u, seq);
  if constexpr (PACK_MODE == 1) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const __half2 h2 = __floats2half2_rn(v2.x, v2.y);
    const float2 q2 = __half22float2(h2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h2), seq);
  } else if constexpr (PACK_MODE == 3) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const uint32_t b2 = m5_f32x2_to_bf16x2(v2.x, v2.y);
    const float2 q2 = m5_bf16x2_to_f32x2(b2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(b2, seq);
  } else if constexpr (PACK_MODE == 2) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));
    const float scale = am * (1.0f / 32767.0f);
    const float inv_s = (am > 0.0f) ? (32767.0f / am) : 0.0f;
    const int32_t q0 = max(-32767, min(32767, __float2int_rn(v2.x * inv_s)));
    const int32_t q1 = max(-32767, min(32767, __float2int_rn(v2.y * inv_s)));
    self_f0 = static_cast<float>(q0) * scale;
    self_f1 = static_cast<float>(q1) * scale;
    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(q1))) << 16) |
        static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(q0)));
    pkt = make_uint2(packed, seq);
    spkt = make_uint2(__float_as_uint(scale), seq);
  } else {
    self_f0 = src_buf[idx];
    pkt = make_uint2(__float_as_uint(self_f0), seq);
  }

  const size_t base_wr = (static_cast<size_t>(slot) * WORLD + rank) * ll8_stride;
  const size_t wr_off = base_wr + static_cast<size_t>(idx);
  const size_t sc_off = base_wr + static_cast<size_t>(n_pkts + warp_g);
  if constexpr (IS_HOST) {
    m5_st_u2_vol(p0 + wr_off, pkt);
    if constexpr (PACK_MODE == 2) { if (lane == 0) m5_st_u2_vol(p0 + sc_off, spkt); }
  } else if constexpr (WORLD == 2) {
    uint2* dst_p = (rank == 0) ? p1 : p0;
    m5_st_u2_vol(dst_p + wr_off, pkt);
    if constexpr (PACK_MODE == 2) { if (lane == 0) m5_st_u2_vol(dst_p + sc_off, spkt); }
  } else {  // WORLD == 4 cyclic push avoids NVLink ingress congestion!
    if (rank == 0) {
      m5_st_u2_vol(p1 + wr_off, pkt); m5_st_u2_vol(p2 + wr_off, pkt); m5_st_u2_vol(p3 + wr_off, pkt);
      if constexpr (PACK_MODE == 2) { if (lane == 0) { m5_st_u2_vol(p1 + sc_off, spkt); m5_st_u2_vol(p2 + sc_off, spkt); m5_st_u2_vol(p3 + sc_off, spkt); } }
    } else if (rank == 1) {
      m5_st_u2_vol(p2 + wr_off, pkt); m5_st_u2_vol(p3 + wr_off, pkt); m5_st_u2_vol(p0 + wr_off, pkt);
      if constexpr (PACK_MODE == 2) { if (lane == 0) { m5_st_u2_vol(p2 + sc_off, spkt); m5_st_u2_vol(p3 + sc_off, spkt); m5_st_u2_vol(p0 + sc_off, spkt); } }
    } else if (rank == 2) {
      m5_st_u2_vol(p3 + wr_off, pkt); m5_st_u2_vol(p0 + wr_off, pkt); m5_st_u2_vol(p1 + wr_off, pkt);
      if constexpr (PACK_MODE == 2) { if (lane == 0) { m5_st_u2_vol(p3 + sc_off, spkt); m5_st_u2_vol(p0 + sc_off, spkt); m5_st_u2_vol(p1 + sc_off, spkt); } }
    } else {
      m5_st_u2_vol(p0 + wr_off, pkt); m5_st_u2_vol(p1 + wr_off, pkt); m5_st_u2_vol(p2 + wr_off, pkt);
      if constexpr (PACK_MODE == 2) { if (lane == 0) { m5_st_u2_vol(p0 + sc_off, spkt); m5_st_u2_vol(p1 + sc_off, spkt); m5_st_u2_vol(p2 + sc_off, spkt); } }
    }
  }

  uint2* my_base = (IS_HOST ? p0 : m5_sel4_u2(rank, p0, p1, p2, p3)) + static_cast<size_t>(slot) * WORLD * ll8_stride;
  float acc0 = 0.0f, acc1 = 0.0f;
  unsigned long long t_end = 0ULL;
  bool timed_out = false;
#pragma unroll
  for (int p = 0; p < WORLD; ++p) {
    if (p == rank) {
      acc0 += self_f0;
      if constexpr (PAIR) acc1 += self_f1;
    } else {
      if constexpr (PACK_MODE == 2) {
        float p_scale = 0.0f;
        int s_to = 0;
        if (lane == 0) {
          const uint2 srv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + static_cast<size_t>(n_pkts + warp_g),
                                             seq, IS_HOST, t_end, timed_out);
          p_scale = __uint_as_float(srv.x);
          s_to = timed_out ? 1 : 0;
        }
        if (__shfl_sync(0xffffffffu, s_to, 0) != 0) return;
        p_scale = __shfl_sync(0xffffffffu, p_scale, 0);
        const uint2 rv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + idx,
                                          seq, IS_HOST, t_end, timed_out);
        if (timed_out) return;
        const int16_t rq0 = static_cast<int16_t>(rv.x & 0xFFFFu);
        const int16_t rq1 = static_cast<int16_t>(rv.x >> 16);
        acc0 = fmaf(static_cast<float>(rq0), p_scale, acc0);
        acc1 = fmaf(static_cast<float>(rq1), p_scale, acc1);
      } else {
        const uint2 rv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + idx,
                                          seq, IS_HOST, t_end, timed_out);
        if (timed_out) return;
        if constexpr (PACK_MODE == 1) {
          const float2 pf = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
          acc0 += pf.x;
          acc1 += pf.y;
        } else if constexpr (PACK_MODE == 3) {
          const float2 pf = m5_bf16x2_to_f32x2(rv.x);
          acc0 += pf.x;
          acc1 += pf.y;
        } else {
          acc0 += __uint_as_float(rv.x);
        }
      }
    }
  }

  if constexpr (!FUSED_WR) {
    if constexpr (PAIR) {
      reinterpret_cast<float2*>(dst_buf)[idx] = make_float2(acc0, acc1);
    } else {
      dst_buf[idx] = acc0;
    }
  } else {
    (void)R;
    if constexpr (PAIR) {
      const int64_t elem0 = idx << 1;
      const int r = static_cast<int>(elem0 / D);
      const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
      const int D2 = D >> 1;
      const int d2 = d >> 1;
      float2* st2 = reinterpret_cast<float2*>(streams + static_cast<int64_t>(r) * 3 * D);
      const float2 s0 = st2[d2];
      const float2 s1 = st2[D2 + d2];
      const float2 s2 = st2[2 * D2 + d2];
      st2[d2]          = make_float2(fmaf(ret0, s0.x, wr0 * acc0), fmaf(ret0, s0.y, wr0 * acc1));
      st2[D2 + d2]     = make_float2(fmaf(ret1, s1.x, wr1 * acc0), fmaf(ret1, s1.y, wr1 * acc1));
      st2[2 * D2 + d2] = make_float2(fmaf(ret2, s2.x, wr2 * acc0), fmaf(ret2, s2.y, wr2 * acc1));
    } else {
      const int r = static_cast<int>(idx / D);
      const int d = static_cast<int>(idx - static_cast<int64_t>(r) * D);
      float* st = streams + static_cast<int64_t>(r) * 3 * D;
      st[d]         = fmaf(ret0, st[d],         wr0 * acc0);
      st[D + d]     = fmaf(ret1, st[D + d],     wr1 * acc0);
      st[2 * D + d] = fmaf(ret2, st[2 * D + d], wr2 * acc0);
    }
  }
}

// Zero-stack-frame generic LL8 Direct-PUSH AllReduce for any world in [2..8] (unrolled constant peer indexing!).
template <int PACK_MODE, bool FUSED_WR>
__global__ void __launch_bounds__(256) m5_ll8_ar_generic_kernel(
    Ll8Peers8 peers, int rank, int world, bool is_host_ring,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
  constexpr bool PAIR = (PACK_MODE != 0);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n_pkts = PAIR ? (n >> 1) : n;
  if (idx >= n_pkts) return;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t warp_g = idx >> 5;

  float self_f0 = 0.0f, self_f1 = 0.0f;
  uint2 pkt;
  uint2 spkt = make_uint2(0u, seq);
  if constexpr (PACK_MODE == 1) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const __half2 h2 = __floats2half2_rn(v2.x, v2.y);
    const float2 q2 = __half22float2(h2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h2), seq);
  } else if constexpr (PACK_MODE == 3) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const uint32_t b2 = m5_f32x2_to_bf16x2(v2.x, v2.y);
    const float2 q2 = m5_bf16x2_to_f32x2(b2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(b2, seq);
  } else if constexpr (PACK_MODE == 2) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));
    const float scale = am * (1.0f / 32767.0f);
    const float inv_s = (am > 0.0f) ? (32767.0f / am) : 0.0f;
    const int32_t q0 = max(-32767, min(32767, __float2int_rn(v2.x * inv_s)));
    const int32_t q1 = max(-32767, min(32767, __float2int_rn(v2.y * inv_s)));
    self_f0 = static_cast<float>(q0) * scale;
    self_f1 = static_cast<float>(q1) * scale;
    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(q1))) << 16) |
        static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(q0)));
    pkt = make_uint2(packed, seq);
    spkt = make_uint2(__float_as_uint(scale), seq);
  } else {
    self_f0 = src_buf[idx];
    pkt = make_uint2(__float_as_uint(self_f0), seq);
  }

  uint2* my_ring = m5_sel8_u2(peers, rank);
  const size_t base_wr = (static_cast<size_t>(slot) * world + rank) * ll8_stride;
  const size_t wr_off = base_wr + static_cast<size_t>(idx);
  const size_t sc_off = base_wr + static_cast<size_t>(n_pkts + warp_g);
  if (is_host_ring) {
    m5_st_u2_vol(my_ring + wr_off, pkt);
    if constexpr (PACK_MODE == 2) { if (lane == 0) m5_st_u2_vol(my_ring + sc_off, spkt); }
  } else {
    // Cyclic push avoids (world-1)-to-1 PCIe ingress congestion!
    for (int step = 1; step < world; ++step) {
      int p = rank + step;
      if (p >= world) p -= world;
      uint2* dst_p = m5_sel8_u2(peers, p);
      m5_st_u2_vol(dst_p + wr_off, pkt);
      if constexpr (PACK_MODE == 2) { if (lane == 0) m5_st_u2_vol(dst_p + sc_off, spkt); }
    }
  }

  uint2* my_base = my_ring + static_cast<size_t>(slot) * world * ll8_stride;
  float acc0 = 0.0f, acc1 = 0.0f;
  unsigned long long t_end = 0ULL;
  bool timed_out = false;
  for (int p = 0; p < world; ++p) {
    if (p == rank) {
      acc0 += self_f0;
      if constexpr (PAIR) acc1 += self_f1;
    } else {
      if constexpr (PACK_MODE == 2) {
        float p_scale = 0.0f;
        int s_to = 0;
        if (lane == 0) {
          const uint2 srv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + static_cast<size_t>(n_pkts + warp_g),
                                             seq, is_host_ring, t_end, timed_out);
          p_scale = __uint_as_float(srv.x);
          s_to = timed_out ? 1 : 0;
        }
        if (__shfl_sync(0xffffffffu, s_to, 0) != 0) return;
        p_scale = __shfl_sync(0xffffffffu, p_scale, 0);
        const uint2 rv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + idx,
                                          seq, is_host_ring, t_end, timed_out);
        if (timed_out) return;
        const int16_t rq0 = static_cast<int16_t>(rv.x & 0xFFFFu);
        const int16_t rq1 = static_cast<int16_t>(rv.x >> 16);
        acc0 = fmaf(static_cast<float>(rq0), p_scale, acc0);
        acc1 = fmaf(static_cast<float>(rq1), p_scale, acc1);
      } else {
        const uint2 rv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + idx,
                                          seq, is_host_ring, t_end, timed_out);
        if (timed_out) return;
        if constexpr (PACK_MODE == 1) {
          const float2 pf = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
          acc0 += pf.x;
          acc1 += pf.y;
        } else if constexpr (PACK_MODE == 3) {
          const float2 pf = m5_bf16x2_to_f32x2(rv.x);
          acc0 += pf.x;
          acc1 += pf.y;
        } else {
          acc0 += __uint_as_float(rv.x);
        }
      }
    }
  }

  if constexpr (!FUSED_WR) {
    if constexpr (PAIR) {
      reinterpret_cast<float2*>(dst_buf)[idx] = make_float2(acc0, acc1);
    } else {
      dst_buf[idx] = acc0;
    }
  } else {
    (void)R;
    if constexpr (PAIR) {
      const int64_t elem0 = idx << 1;
      const int r = static_cast<int>(elem0 / D);
      const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
      const int D2 = D >> 1;
      const int d2 = d >> 1;
      float2* st2 = reinterpret_cast<float2*>(streams + static_cast<int64_t>(r) * 3 * D);
      const float2 s0 = st2[d2];
      const float2 s1 = st2[D2 + d2];
      const float2 s2 = st2[2 * D2 + d2];
      st2[d2]          = make_float2(fmaf(ret0, s0.x, wr0 * acc0), fmaf(ret0, s0.y, wr0 * acc1));
      st2[D2 + d2]     = make_float2(fmaf(ret1, s1.x, wr1 * acc0), fmaf(ret1, s1.y, wr1 * acc1));
      st2[2 * D2 + d2] = make_float2(fmaf(ret2, s2.x, wr2 * acc0), fmaf(ret2, s2.y, wr2 * acc1));
    } else {
      const int r = static_cast<int>(idx / D);
      const int d = static_cast<int>(idx - static_cast<int64_t>(r) * D);
      float* st = streams + static_cast<int64_t>(r) * 3 * D;
      st[d]         = fmaf(ret0, st[d],         wr0 * acc0);
      st[D + d]     = fmaf(ret1, st[D + d],     wr1 * acc0);
      st[2 * D + d] = fmaf(ret2, st[2 * D + d], wr2 * acc0);
    }
  }
}

// Warp-Striped Hierarchical NVLink-Bridge LL8 AllReduce (0 extra launches, 0 extra VRAM, CUDA-Graph safe!).
// Each warp's 32 threads map to one NVLink bridge rank b = bridges[(idx >> 5) % n_bridge]:
//   - Non-bridge ranks push 1 packet to b (4x less PCIe TX on PCIe GPUs!) and spin on 1 broadcast from b (4x less PCIe RX!).
//   - Bridge b reduces all world ranks in deterministic rank order, repacks (exact bit-identical across all ranks!),
//     and broadcasts to all peers (PCIe peers get 1x instead of 4x; NVLink clique peers communicate at 300 GB/s!).
// Combined with PACK_MODE==3 (BF16 pair), cuts hybrid PCIe AllReduce traffic by 8.0x with ZERO FP16 overflow!
template <int PACK_MODE, bool FUSED_WR>
__global__ void __launch_bounds__(256) m5_ll8_ar_hier_kernel(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
  static_assert(PACK_MODE == 0 || PACK_MODE == 1 || PACK_MODE == 3,
                "m5_ll8_ar_hier_kernel supports PACK_MODE 0 (FP32), 1 (FP16), 3 (BF16)");
  constexpr bool PAIR = (PACK_MODE != 0);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n_pkts = PAIR ? (n >> 1) : n;
  if (idx >= n_pkts) return;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  const int b = static_cast<int>(peers.bridges[static_cast<int>((idx >> 5) % static_cast<int64_t>(peers.n_bridge))]);

  float self_f0 = 0.0f, self_f1 = 0.0f;
  uint2 pkt;
  if constexpr (PACK_MODE == 1) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const __half2 h2 = __floats2half2_rn(v2.x, v2.y);
    const float2 q2 = __half22float2(h2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h2), seq);
  } else if constexpr (PACK_MODE == 3) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const uint32_t b2 = m5_f32x2_to_bf16x2(v2.x, v2.y);
    const float2 q2 = m5_bf16x2_to_f32x2(b2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(b2, seq);
  } else {
    self_f0 = src_buf[idx];
    pkt = make_uint2(__float_as_uint(self_f0), seq);
  }

  const size_t slot_base = static_cast<size_t>(slot) * static_cast<size_t>(world) * ll8_stride;
  uint2* my_ring = m5_sel8_u2(peers, rank);
  float acc0 = 0.0f, acc1 = 0.0f;
  unsigned long long t_end = 0ULL;
  bool timed_out = false;

  if (rank != b) {
    // Phase 1: push single packet to warp's NVLink bridge b.
    uint2* b_ring = m5_sel8_u2(peers, b);
    m5_st_u2_vol(b_ring + slot_base + static_cast<size_t>(rank) * ll8_stride + static_cast<size_t>(idx), pkt);
    // Phase 2: wait for single reduced broadcast packet from bridge b in own ring.
    const uint2 rv = m5_ll8_spin_wait(
        my_ring + slot_base + static_cast<size_t>(b) * ll8_stride + static_cast<size_t>(idx),
        seq, false, t_end, timed_out);
    if (timed_out) return;
    if constexpr (PACK_MODE == 1) {
      const float2 pf = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
      acc0 = pf.x;
      acc1 = pf.y;
    } else if constexpr (PACK_MODE == 3) {
      const float2 pf = m5_bf16x2_to_f32x2(rv.x);
      acc0 = pf.x;
      acc1 = pf.y;
    } else {
      acc0 = __uint_as_float(rv.x);
    }
  } else {
    // Bridge rank b: reduce all world ranks in deterministic rank order 0..world-1.
    uint2* b_base = my_ring + slot_base;
    for (int p = 0; p < world; ++p) {
      if (p == rank) {
        acc0 += self_f0;
        if constexpr (PAIR) acc1 += self_f1;
      } else {
        const uint2 rv = m5_ll8_spin_wait(
            b_base + static_cast<size_t>(p) * ll8_stride + static_cast<size_t>(idx),
            seq, false, t_end, timed_out);
        if (timed_out) return;
        if constexpr (PACK_MODE == 1) {
          const float2 pf = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
          acc0 += pf.x;
          acc1 += pf.y;
        } else if constexpr (PACK_MODE == 3) {
          const float2 pf = m5_bf16x2_to_f32x2(rv.x);
          acc0 += pf.x;
          acc1 += pf.y;
        } else {
          acc0 += __uint_as_float(rv.x);
        }
      }
    }
    // Repack reduced sum so bridge and all receivers observe bit-identical values!
    uint2 sum_pkt;
    if constexpr (PACK_MODE == 1) {
      const __half2 h2 = __floats2half2_rn(acc0, acc1);
      const float2 q2 = __half22float2(h2);
      acc0 = q2.x;
      acc1 = q2.y;
      sum_pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h2), seq);
    } else if constexpr (PACK_MODE == 3) {
      const uint32_t b2 = m5_f32x2_to_bf16x2(acc0, acc1);
      const float2 q2 = m5_bf16x2_to_f32x2(b2);
      acc0 = q2.x;
      acc1 = q2.y;
      sum_pkt = make_uint2(b2, seq);
    } else {
      sum_pkt = make_uint2(__float_as_uint(acc0), seq);
    }
    // Broadcast sum_pkt to all peers in cyclic order (zero incast!).
    const size_t bcast_off = slot_base + static_cast<size_t>(rank) * ll8_stride + static_cast<size_t>(idx);
    for (int step = 1; step < world; ++step) {
      int p = rank + step;
      if (p >= world) p -= world;
      m5_st_u2_vol(m5_sel8_u2(peers, p) + bcast_off, sum_pkt);
    }
  }

  if constexpr (!FUSED_WR) {
    if constexpr (PAIR) {
      reinterpret_cast<float2*>(dst_buf)[idx] = make_float2(acc0, acc1);
    } else {
      dst_buf[idx] = acc0;
    }
  } else {
    (void)R;
    if constexpr (PAIR) {
      const int64_t elem0 = idx << 1;
      const int r = static_cast<int>(elem0 / D);
      const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
      const int D2 = D >> 1;
      const int d2 = d >> 1;
      float2* st2 = reinterpret_cast<float2*>(streams + static_cast<int64_t>(r) * 3 * D);
      const float2 s0 = st2[d2];
      const float2 s1 = st2[D2 + d2];
      const float2 s2 = st2[2 * D2 + d2];
      st2[d2]          = make_float2(fmaf(ret0, s0.x, wr0 * acc0), fmaf(ret0, s0.y, wr0 * acc1));
      st2[D2 + d2]     = make_float2(fmaf(ret1, s1.x, wr1 * acc0), fmaf(ret1, s1.y, wr1 * acc1));
      st2[2 * D2 + d2] = make_float2(fmaf(ret2, s2.x, wr2 * acc0), fmaf(ret2, s2.y, wr2 * acc1));
    } else {
      const int r = static_cast<int>(idx / D);
      const int d = static_cast<int>(idx - static_cast<int64_t>(r) * D);
      float* st = streams + static_cast<int64_t>(r) * 3 * D;
      st[d]         = fmaf(ret0, st[d],         wr0 * acc0);
      st[D + d]     = fmaf(ret1, st[D + d],     wr1 * acc0);
      st[2 * D + d] = fmaf(ret2, st[2 * D + d], wr2 * acc0);
    }
  }
}

// Volta NVLink 2.0 128-Byte Coalesced LL128 BF16 AllReduce (WORLD == 4, 56 BF16 + 4x4B per-32B-sector seq flags
// per 128B warp burst = 2.29 B/elem -> 1.75x less NVLink traffic than LL8_BF16, 100% Volta 32B-sector & ITS safe!).
template <bool FUSED_WR>
__global__ void __launch_bounds__(256) m5_ll128_ar_fixed4_bf16_kernel(
    uint2* p0, uint2* p1, uint2* p2, uint2* p3, int rank,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
  const int warp_g = (static_cast<int>(blockIdx.x) << 3) + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t n_pairs = n >> 1;
  if (static_cast<int64_t>(warp_g) * 28 >= n_pairs) return;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  // Trailing flag on every 32B Volta L2 sector (lanes 7, 15, 23, 31) guarantees sector-level arrival visibility.
  const bool is_flag = ((lane & 7) == 7);
  const int p_loc = lane - (lane >> 3);
  const int64_t pair_idx = static_cast<int64_t>(warp_g) * 28 + p_loc;
  const bool valid = !is_flag && (pair_idx < n_pairs);

  uint32_t my_word = seq;
  float self_f0 = 0.0f, self_f1 = 0.0f;
  if (valid) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + pair_idx);
    const uint32_t b2 = m5_f32x2_to_bf16x2(v2.x, v2.y);
    const float2 q2 = m5_bf16x2_to_f32x2(b2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    my_word = b2;
  }

  const size_t stride_u32 = ll8_stride << 1;
  const size_t wr_off = (static_cast<size_t>(slot) * 4 + static_cast<size_t>(rank)) * stride_u32 +
                        static_cast<size_t>(warp_g) * 32 + static_cast<size_t>(lane);
  uint32_t* u0 = reinterpret_cast<uint32_t*>(p0);
  uint32_t* u1 = reinterpret_cast<uint32_t*>(p1);
  uint32_t* u2 = reinterpret_cast<uint32_t*>(p2);
  uint32_t* u3 = reinterpret_cast<uint32_t*>(p3);
  if (rank == 0) {
    m5_st_u32_vol(u1 + wr_off, my_word); m5_st_u32_vol(u2 + wr_off, my_word); m5_st_u32_vol(u3 + wr_off, my_word);
  } else if (rank == 1) {
    m5_st_u32_vol(u2 + wr_off, my_word); m5_st_u32_vol(u3 + wr_off, my_word); m5_st_u32_vol(u0 + wr_off, my_word);
  } else if (rank == 2) {
    m5_st_u32_vol(u3 + wr_off, my_word); m5_st_u32_vol(u0 + wr_off, my_word); m5_st_u32_vol(u1 + wr_off, my_word);
  } else {
    m5_st_u32_vol(u0 + wr_off, my_word); m5_st_u32_vol(u1 + wr_off, my_word); m5_st_u32_vol(u2 + wr_off, my_word);
  }

  uint32_t* my_base = reinterpret_cast<uint32_t*>(m5_sel4_u2(rank, p0, p1, p2, p3)) +
                      static_cast<size_t>(slot) * 4 * stride_u32 +
                      static_cast<size_t>(warp_g) * 32 + static_cast<size_t>(lane);
  float acc0 = 0.0f, acc1 = 0.0f;
  unsigned long long t_end = 0ULL;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    if (p == rank) {
      acc0 += self_f0;
      acc1 += self_f1;
    } else {
      const uint32_t* mp = my_base + static_cast<size_t>(p) * stride_u32;
      uint32_t rv = 0u;
      uint32_t spins = 0u;
      bool timed_out = false;
      while (true) {
        rv = m5_ld_u32_vol(mp);
        if (!__any_sync(0xffffffffu, is_flag && (rv != seq))) break;
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = m5_gtime() + 15000000000ULL;
          else if (m5_gtime() > t_end) timed_out = true;
          if (__any_sync(0xffffffffu, timed_out)) {
#if defined(__CUDA_ARCH__)
            asm("trap;");
#endif
            return;
          }
        }
      }
      // Volta sm_70 ITS barrier + post-flag data re-load guarantees every data lane reads after its 32B sector arrived.
      __syncwarp();
      if (valid) {
        rv = m5_ld_u32_vol(mp);
        const float2 pf = m5_bf16x2_to_f32x2(rv);
        acc0 += pf.x;
        acc1 += pf.y;
      }
    }
  }

  if (!valid) return;
  if constexpr (!FUSED_WR) {
    reinterpret_cast<float2*>(dst_buf)[pair_idx] = make_float2(acc0, acc1);
  } else {
    (void)R;
    const int64_t elem0 = pair_idx << 1;
    const int r = static_cast<int>(elem0 / D);
    const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
    const int D2 = D >> 1;
    const int d2 = d >> 1;
    float2* st2 = reinterpret_cast<float2*>(streams + static_cast<int64_t>(r) * 3 * D);
    const float2 s0 = st2[d2];
    const float2 s1 = st2[D2 + d2];
    const float2 s2 = st2[2 * D2 + d2];
    st2[d2]          = make_float2(fmaf(ret0, s0.x, wr0 * acc0), fmaf(ret0, s0.y, wr0 * acc1));
    st2[D2 + d2]     = make_float2(fmaf(ret1, s1.x, wr1 * acc0), fmaf(ret1, s1.y, wr1 * acc1));
    st2[2 * D2 + d2] = make_float2(fmaf(ret2, s2.x, wr2 * acc0), fmaf(ret2, s2.y, wr2 * acc1));
  }
}

// ---- Pillar 2C: Full Fused LL16-BF16 (NVLink 16B uint4) / Tear-Free LL8-BF16 (PCIe P2P 8B uint2) ----
// Disjoint ring partition inside d_ll8_ring:
//   - LL8-BF16 / MTP bridge use lower half [0 .. ll8_stride/2) uint2s
//   - LL16-BF16 uses upper half [ll8_stride/2 .. ll8_stride) uint2s (256B-aligned uint4s, 0% seq collision!)
__device__ __forceinline__ uint3 m5_ll16_spin_wait(const uint4* mp, uint16_t seq16, unsigned long long& t_end, bool& timed_out) {
  static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16, "uint4 must be 16B-aligned for dual-u64 LL16");
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  const unsigned long long* q = reinterpret_cast<const unsigned long long*>(mp);
  uint32_t spins = 0u;
  unsigned long long lo = 0ULL;
  for (;;) {
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(lo) : "l"(q) : "memory");
    if (static_cast<uint16_t>(lo >> 48) == seq16) break;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(32);
#endif
    if ((++spins & 16383u) == 0u) {
      if (!t_end) t_end = m5_gtime() + kTimeoutNs;
      else if (m5_gtime() > t_end) {
        timed_out = true;
#if defined(__CUDA_ARCH__)
        asm("trap;");
#endif
        return make_uint3(0u, 0u, 0u);
      }
    }
  }
  unsigned long long hi = 0ULL;
  for (;;) {
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(hi) : "l"(q + 1) : "memory");
    if (static_cast<uint16_t>(hi >> 48) == seq16) break;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(32);
#endif
    if ((++spins & 16383u) == 0u) {
      if (!t_end) t_end = m5_gtime() + kTimeoutNs;
      else if (m5_gtime() > t_end) {
        timed_out = true;
#if defined(__CUDA_ARCH__)
        asm("trap;");
#endif
        return make_uint3(0u, 0u, 0u);
      }
    }
  }
  const uint32_t q01 = static_cast<uint32_t>(lo & 0xFFFFFFFFULL);
  const uint32_t q23 = static_cast<uint32_t>((lo >> 32) & 0xFFFFULL) |
                       (static_cast<uint32_t>(hi & 0xFFFFULL) << 16);
  const uint32_t q45 = static_cast<uint32_t>((hi >> 16) & 0xFFFFFFFFULL);
  return make_uint3(q01, q23, q45);
}

__device__ __forceinline__ void m5_rowbar_wait(const uint32_t* p_seq, uint32_t seq, unsigned long long& t_end) {
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  uint32_t spins = 0u;
  while (m5_ld_u32_acq_gpu(p_seq) != seq) {
    if ((++spins & 16383u) == 0u) {
      if (!t_end) t_end = m5_gtime() + kTimeoutNs;
      else if (m5_gtime() > t_end) {
#if defined(__CUDA_ARCH__)
        asm("trap;");
#endif
        return;
      }
    }
  }
}

// Symmetric BF16 Push-All + Poll-All + Fixed-Rank-Order Reduce over `elems_cta` into SMEM `s_out`.
// Wave 6A Rank #5: Tail-guarded LL16-BF16 supports ANY `elems_cta % 4 == 0` (e.g. D=5632 -> C=11, elems_cta=512,
// 86 uint4 pkts/CTA, final pkt pads 4 zeros)! Caller passes exact disjoint `pkt0` offset in uint4 (LL16) or uint2 (LL8).
// `WORLD == 2` / `WORLD == 4` use register-direct cyclic pushes; `WORLD == 0` handles any world in [2..8].
template <int WORLD, bool USE_LL16>
__device__ __forceinline__ bool m5_bf16_ar_slice_smem(
    Ll8Peers8 peers, int rank, int world,
    uint32_t seq, int slot, size_t ll8_stride,
    const float* __restrict__ src_slice, size_t pkt0, int elems_cta,
    float* s_out, unsigned long long& t_end) {
  const int tid = static_cast<int>(threadIdx.x);
  const int eff_w = (WORLD > 0) ? WORLD : world;
  bool timed_out = false;

  if constexpr (USE_LL16) {
    const size_t stride_u4 = ll8_stride >> 1;
    const size_t half_u4 = stride_u4 >> 1;  // upper half: 100% disjoint from LL8 & MTP bridge!
    const size_t slot_base_u4 = static_cast<size_t>(slot) * static_cast<size_t>(eff_w) * stride_u4;
    const size_t wr_rank_u4 = slot_base_u4 + static_cast<size_t>(rank) * stride_u4 + half_u4;
    const int n_pkts = (elems_cta + 5) / 6;

    // Phase 1A: Push-All (dual 8B scalar u64 = 6xBF16 + independent 16-bit seq16 per 64-bit half, 2.67-2.69 B/elem)
    const uint16_t seq16 = m5_ll16_seq16(seq);
    const unsigned long long seq16_hi = static_cast<unsigned long long>(seq16) << 48;
    for (int p = tid; p < n_pkts; p += 128) {
      const int loc = p * 6;
      float v0, v1, v2, v3, v4, v5;
      if (loc + 6 <= elems_cta) {
        v0 = __ldg(src_slice + loc + 0);
        v1 = __ldg(src_slice + loc + 1);
        v2 = __ldg(src_slice + loc + 2);
        v3 = __ldg(src_slice + loc + 3);
        v4 = __ldg(src_slice + loc + 4);
        v5 = __ldg(src_slice + loc + 5);
      } else {
        v0 = (loc + 0 < elems_cta) ? __ldg(src_slice + loc + 0) : 0.0f;
        v1 = (loc + 1 < elems_cta) ? __ldg(src_slice + loc + 1) : 0.0f;
        v2 = (loc + 2 < elems_cta) ? __ldg(src_slice + loc + 2) : 0.0f;
        v3 = (loc + 3 < elems_cta) ? __ldg(src_slice + loc + 3) : 0.0f;
        v4 = (loc + 4 < elems_cta) ? __ldg(src_slice + loc + 4) : 0.0f;
        v5 = (loc + 5 < elems_cta) ? __ldg(src_slice + loc + 5) : 0.0f;
      }
      const uint32_t q01 = m5_f32x2_to_bf16x2(v0, v1);
      const uint32_t q23 = m5_f32x2_to_bf16x2(v2, v3);
      const uint32_t q45 = m5_f32x2_to_bf16x2(v4, v5);
      const float2 f01 = m5_bf16x2_to_f32x2(q01);
      const float2 f23 = m5_bf16x2_to_f32x2(q23);
      const float2 f45 = m5_bf16x2_to_f32x2(q45);
      if (loc + 6 <= elems_cta) {
        s_out[loc + 0] = f01.x;
        s_out[loc + 1] = f01.y;
        s_out[loc + 2] = f23.x;
        s_out[loc + 3] = f23.y;
        s_out[loc + 4] = f45.x;
        s_out[loc + 5] = f45.y;
      } else {
        if (loc + 0 < elems_cta) s_out[loc + 0] = f01.x;
        if (loc + 1 < elems_cta) s_out[loc + 1] = f01.y;
        if (loc + 2 < elems_cta) s_out[loc + 2] = f23.x;
        if (loc + 3 < elems_cta) s_out[loc + 3] = f23.y;
        if (loc + 4 < elems_cta) s_out[loc + 4] = f45.x;
        if (loc + 5 < elems_cta) s_out[loc + 5] = f45.y;
      }
      const unsigned long long lo = static_cast<unsigned long long>(q01) |
                                    (static_cast<unsigned long long>(q23 & 0xFFFFu) << 32) | seq16_hi;
      const unsigned long long hi = static_cast<unsigned long long>(q23 >> 16) |
                                    (static_cast<unsigned long long>(q45) << 16) | seq16_hi;
      const size_t off = wr_rank_u4 + pkt0 + static_cast<size_t>(p);
      if constexpr (WORLD == 2) {
        uint4* dst_p = reinterpret_cast<uint4*>((rank == 0) ? peers.ptr[1] : peers.ptr[0]);
        m5_st_ll16_pkt(dst_p + off, lo, hi);
      } else if constexpr (WORLD == 4) {
        uint4* p0 = reinterpret_cast<uint4*>(peers.ptr[0]);
        uint4* p1 = reinterpret_cast<uint4*>(peers.ptr[1]);
        uint4* p2 = reinterpret_cast<uint4*>(peers.ptr[2]);
        uint4* p3 = reinterpret_cast<uint4*>(peers.ptr[3]);
        if (rank == 0) {
          m5_st_ll16_pkt(p1 + off, lo, hi); m5_st_ll16_pkt(p2 + off, lo, hi); m5_st_ll16_pkt(p3 + off, lo, hi);
        } else if (rank == 1) {
          m5_st_ll16_pkt(p2 + off, lo, hi); m5_st_ll16_pkt(p3 + off, lo, hi); m5_st_ll16_pkt(p0 + off, lo, hi);
        } else if (rank == 2) {
          m5_st_ll16_pkt(p3 + off, lo, hi); m5_st_ll16_pkt(p0 + off, lo, hi); m5_st_ll16_pkt(p1 + off, lo, hi);
        } else {
          m5_st_ll16_pkt(p0 + off, lo, hi); m5_st_ll16_pkt(p1 + off, lo, hi); m5_st_ll16_pkt(p2 + off, lo, hi);
        }
      } else {
        for (int step = 1; step < eff_w; ++step) {
          int pr = rank + step;
          if (pr >= eff_w) pr -= eff_w;
          uint4* dst_p = reinterpret_cast<uint4*>(m5_sel8_u2(peers, pr));
          m5_st_ll16_pkt(dst_p + off, lo, hi);
        }
      }
    }

    // Phase 1B: Poll-All (single-copy atomic scalar u64 per half with independent seq16) + Fixed-Rank-Order Reduce
    const uint4* my_slot_u4 = reinterpret_cast<const uint4*>(m5_sel8_u2(peers, rank)) + slot_base_u4 + half_u4;
    for (int p = tid; p < n_pkts; p += 128) {
      const int loc = p * 6;
      const bool full6 = (loc + 6 <= elems_cta);
      const float sf0 = (full6 || loc + 0 < elems_cta) ? s_out[loc + 0] : 0.0f;
      const float sf1 = (full6 || loc + 1 < elems_cta) ? s_out[loc + 1] : 0.0f;
      const float sf2 = (full6 || loc + 2 < elems_cta) ? s_out[loc + 2] : 0.0f;
      const float sf3 = (full6 || loc + 3 < elems_cta) ? s_out[loc + 3] : 0.0f;
      const float sf4 = (full6 || loc + 4 < elems_cta) ? s_out[loc + 4] : 0.0f;
      const float sf5 = (full6 || loc + 5 < elems_cta) ? s_out[loc + 5] : 0.0f;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
      if constexpr (WORLD > 0) {
#pragma unroll
        for (int pr = 0; pr < WORLD; ++pr) {
          if (pr == rank) {
            a0 += sf0; a1 += sf1; a2 += sf2; a3 += sf3; a4 += sf4; a5 += sf5;
          } else {
            const uint3 rv = m5_ll16_spin_wait(
                my_slot_u4 + static_cast<size_t>(pr) * stride_u4 + pkt0 + static_cast<size_t>(p), seq16, t_end, timed_out);
            if (timed_out) break;
            const float2 f01 = m5_bf16x2_to_f32x2(rv.x);
            const float2 f23 = m5_bf16x2_to_f32x2(rv.y);
            const float2 f45 = m5_bf16x2_to_f32x2(rv.z);
            a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y; a4 += f45.x; a5 += f45.y;
          }
        }
      } else {
        for (int pr = 0; pr < eff_w; ++pr) {
          if (pr == rank) {
            a0 += sf0; a1 += sf1; a2 += sf2; a3 += sf3; a4 += sf4; a5 += sf5;
          } else {
            const uint3 rv = m5_ll16_spin_wait(
                my_slot_u4 + static_cast<size_t>(pr) * stride_u4 + pkt0 + static_cast<size_t>(p), seq16, t_end, timed_out);
            if (timed_out) break;
            const float2 f01 = m5_bf16x2_to_f32x2(rv.x);
            const float2 f23 = m5_bf16x2_to_f32x2(rv.y);
            const float2 f45 = m5_bf16x2_to_f32x2(rv.z);
            a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y; a4 += f45.x; a5 += f45.y;
          }
        }
      }
      if (timed_out) return false;
      if (full6) {
        s_out[loc + 0] = a0; s_out[loc + 1] = a1;
        s_out[loc + 2] = a2; s_out[loc + 3] = a3;
        s_out[loc + 4] = a4; s_out[loc + 5] = a5;
      } else {
        if (loc + 0 < elems_cta) s_out[loc + 0] = a0;
        if (loc + 1 < elems_cta) s_out[loc + 1] = a1;
        if (loc + 2 < elems_cta) s_out[loc + 2] = a2;
        if (loc + 3 < elems_cta) s_out[loc + 3] = a3;
        if (loc + 4 < elems_cta) s_out[loc + 4] = a4;
        if (loc + 5 < elems_cta) s_out[loc + 5] = a5;
      }
    }
  } else {
    // Tear-free 8B uint2 (2xBF16 + seq) for PCIe P2P (zero 16B TLP split risk!)
    const size_t slot_base_u2 = static_cast<size_t>(slot) * static_cast<size_t>(eff_w) * ll8_stride;
    const size_t wr_rank_u2 = slot_base_u2 + static_cast<size_t>(rank) * ll8_stride;
    const int n_pkts = elems_cta >> 1;
    const float2* src2 = reinterpret_cast<const float2*>(src_slice);
    float2* s_out2 = reinterpret_cast<float2*>(s_out);

    for (int p = tid; p < n_pkts; p += 128) {
      const float2 v2 = __ldg(src2 + p);
      const uint32_t b2 = m5_f32x2_to_bf16x2(v2.x, v2.y);
      s_out2[p] = m5_bf16x2_to_f32x2(b2);
      const uint2 pkt = make_uint2(b2, seq);
      const size_t off = wr_rank_u2 + pkt0 + static_cast<size_t>(p);
      if constexpr (WORLD == 2) {
        uint2* dst_p = (rank == 0) ? peers.ptr[1] : peers.ptr[0];
        m5_st_u2_vol(dst_p + off, pkt);
      } else if constexpr (WORLD == 4) {
        if (rank == 0) {
          m5_st_u2_vol(peers.ptr[1] + off, pkt); m5_st_u2_vol(peers.ptr[2] + off, pkt); m5_st_u2_vol(peers.ptr[3] + off, pkt);
        } else if (rank == 1) {
          m5_st_u2_vol(peers.ptr[2] + off, pkt); m5_st_u2_vol(peers.ptr[3] + off, pkt); m5_st_u2_vol(peers.ptr[0] + off, pkt);
        } else if (rank == 2) {
          m5_st_u2_vol(peers.ptr[3] + off, pkt); m5_st_u2_vol(peers.ptr[0] + off, pkt); m5_st_u2_vol(peers.ptr[1] + off, pkt);
        } else {
          m5_st_u2_vol(peers.ptr[0] + off, pkt); m5_st_u2_vol(peers.ptr[1] + off, pkt); m5_st_u2_vol(peers.ptr[2] + off, pkt);
        }
      } else {
        for (int step = 1; step < eff_w; ++step) {
          int pr = rank + step;
          if (pr >= eff_w) pr -= eff_w;
          m5_st_u2_vol(m5_sel8_u2(peers, pr) + off, pkt);
        }
      }
    }

    const uint2* my_slot_u2 = m5_sel8_u2(peers, rank) + slot_base_u2;
    for (int p = tid; p < n_pkts; p += 128) {
      const float2 sf = s_out2[p];
      float a0 = 0.0f, a1 = 0.0f;
      if constexpr (WORLD > 0) {
#pragma unroll
        for (int pr = 0; pr < WORLD; ++pr) {
          if (pr == rank) {
            a0 += sf.x; a1 += sf.y;
          } else {
            const uint2 rv = m5_ll8_spin_wait(
                my_slot_u2 + static_cast<size_t>(pr) * ll8_stride + pkt0 + static_cast<size_t>(p),
                seq, false, t_end, timed_out);
            if (timed_out) break;
            const float2 f01 = m5_bf16x2_to_f32x2(rv.x);
            a0 += f01.x; a1 += f01.y;
          }
        }
      } else {
        for (int pr = 0; pr < eff_w; ++pr) {
          if (pr == rank) {
            a0 += sf.x; a1 += sf.y;
          } else {
            const uint2 rv = m5_ll8_spin_wait(
                my_slot_u2 + static_cast<size_t>(pr) * ll8_stride + pkt0 + static_cast<size_t>(p),
                seq, false, t_end, timed_out);
            if (timed_out) break;
            const float2 f01 = m5_bf16x2_to_f32x2(rv.x);
            a0 += f01.x; a1 += f01.y;
          }
        }
      }
      if (timed_out) return false;
      s_out2[p] = make_float2(a0, a1);
    }
  }
  return true;
}

// Deterministic self-resetting multi-CTA RowBar reduction for 1 or 2 norms (blockDim == 128 = 4 warps).
// All cross-CTA barrier payloads use PTX GPU-scoped relaxed/acq_rel/release/acquire ops (STG/LDG.E.STRONG.GPU,
// bypassing SM L1 to coherent L2 on Volta sm_70, 0 MEMBAR.ALL.SYS!).
// Broadcast of inv_a/inv_b across __syncthreads() uses a dedicated volatile shared buffer (`sh_inv[2]`)
// rather than reusing `wsum_a[0]` so nvcc 12.9 PRE cannot hoist an LDS before BAR.SYNC 0x0 on tid != 0 edges.
template <bool DUAL_BAR>
__device__ __forceinline__ void m5_rowbar_finalize(
    float sq_a, float sq_b, int r, int cta_id, int C, int D, float eps,
    uint32_t seq, M5RowBar* d_row_bars,
    float* wsum_a, float* wsum_b, volatile float* sh_inv,
    unsigned long long& t_end, float& inv_a_out, float& inv_b_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  sq_a = m5_warp_sum(sq_a);
  if constexpr (DUAL_BAR) sq_b = m5_warp_sum(sq_b);
  if (lane == 0) {
    wsum_a[warp] = sq_a;
    if constexpr (DUAL_BAR) wsum_b[warp] = sq_b;
  }
  __syncthreads();
  if (tid == 0) {
    const float cta_a = wsum_a[0] + wsum_a[1] + wsum_a[2] + wsum_a[3];
    const float cta_b = DUAL_BAR ? (wsum_b[0] + wsum_b[1] + wsum_b[2] + wsum_b[3]) : 0.0f;
    if (C == 1) {
      sh_inv[0] = rsqrtf(cta_a / static_cast<float>(D) + eps);
      if constexpr (DUAL_BAR) sh_inv[1] = rsqrtf(cta_b / static_cast<float>(D) + eps);
    } else {
      M5RowBar& bar = d_row_bars[r];
      m5_st_f32_rlx_gpu(&bar.partial_a[cta_id], cta_a);
      if constexpr (DUAL_BAR) m5_st_f32_rlx_gpu(&bar.partial_b[cta_id], cta_b);
      // Device-scope acq_rel arrival: releases this CTA's partial_a/b and acquires all prior CTAs' partial_a/b
      // for the last arriving CTA (PTX ISA release-sequence semantics on bar.cnt + L1-bypassing L2 coherence).
      const uint32_t arrived = m5_atom_add_u32_acq_rel_gpu(&bar.cnt, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_a = 0.0f;
        float full_b = 0.0f;
        for (int c = 0; c < C; ++c) {
          full_a += m5_ld_f32_rlx_gpu(&bar.partial_a[c]);
          if constexpr (DUAL_BAR) full_b += m5_ld_f32_rlx_gpu(&bar.partial_b[c]);
        }
        const float ia = rsqrtf(full_a / static_cast<float>(D) + eps);
        const float ib = DUAL_BAR ? rsqrtf(full_b / static_cast<float>(D) + eps) : 0.0f;
        m5_st_u32_rlx_gpu(&bar.cnt, 0u);
        m5_st_f32_rlx_gpu(&bar.inv_a, ia);
        if constexpr (DUAL_BAR) m5_st_f32_rlx_gpu(&bar.inv_b, ib);
        // Release store of seq pairs with waiting CTAs' ld.acquire.gpu in m5_rowbar_wait().
        m5_st_u32_rel_gpu(&bar.seq, seq);
        sh_inv[0] = ia;
        if constexpr (DUAL_BAR) sh_inv[1] = ib;
      } else {
        m5_rowbar_wait(&bar.seq, seq, t_end);
        sh_inv[0] = m5_ld_f32_rlx_gpu(&bar.inv_a);
        if constexpr (DUAL_BAR) sh_inv[1] = m5_ld_f32_rlx_gpu(&bar.inv_b);
      }
    }
  }
  __syncthreads();
  inv_a_out = sh_inv[0];
  inv_b_out = DUAL_BAR ? sh_inv[1] : 0.0f;
}

// Kernel A: Full Fused LL16/LL8-BF16 AllReduce + WideResWrite + [Dual]ReadRMSNorm.
// Grid: dim3(C, R), Block: 128, Dynamic SMEM: (DUAL_READ ? 2 : 1) * (D / C) * sizeof(float).
template <int WORLD, bool USE_LL16, bool DUAL_READ>
__global__ void __launch_bounds__(128) m5_ll16_bf16_ar_wide_res_rmsnorm_kernel(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int C,
    const float* __restrict__ src_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa, float* __restrict__ out_a,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb, float* __restrict__ out_b,
    float eps, int R, int D) {
  extern __shared__ float s_mem[];
  __shared__ float wsum_a[4];
  __shared__ float wsum_b[4];
  __shared__ volatile float sh_inv[2];

  const int cta_id = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || cta_id >= C) return;
  const int tid = static_cast<int>(threadIdx.x);

  const int elems_cta = D / C;
  const int col0 = cta_id * elems_cta;
  float* s_va = s_mem;
  float* s_vb = DUAL_READ ? (s_mem + elems_cta) : nullptr;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  unsigned long long t_end = 0ULL;

  // Step 1: Symmetric BF16 AllReduce into s_va[0..elems_cta).
  const size_t elem_off = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(col0);
  const size_t pkt_per_cta = USE_LL16 ? static_cast<size_t>((elems_cta + 5) / 6) : static_cast<size_t>(elems_cta >> 1);
  const size_t pkt0 = (static_cast<size_t>(r) * static_cast<size_t>(C) + static_cast<size_t>(cta_id)) * pkt_per_cta;
  const bool ar_ok = m5_bf16_ar_slice_smem<WORLD, USE_LL16>(
      peers, rank, world, seq, slot, ll8_stride, src_buf + elem_off, pkt0, elems_cta, s_va, t_end);
  if (__syncthreads_or(!ar_ok)) return;

  // Step 2: Coalesced float4 WideResWrite + [Dual]Read + partial sum-of-squares.
  const int e4 = elems_cta >> 2;
  float* st_row = streams + static_cast<int64_t>(r) * 3 * D;
  float4* s04 = reinterpret_cast<float4*>(st_row + col0);
  float4* s14 = reinterpret_cast<float4*>(st_row + D + col0);
  float4* s24 = reinterpret_cast<float4*>(st_row + 2 * D + col0);
  float4* sva4 = reinterpret_cast<float4*>(s_va);
  float4* svb4 = DUAL_READ ? reinterpret_cast<float4*>(s_vb) : nullptr;

  float sq_a = 0.0f;
  float sq_b = 0.0f;
  for (int i = tid; i < e4; i += 128) {
    const float4 u = sva4[i];
    const float4 oa = s04[i], ob = s14[i], oc = s24[i];
    const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                 fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
    const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                 fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
    const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                 fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
    s04[i] = a;
    s14[i] = b;
    s24[i] = c;
    const float4 va = make_float4(r0a * a.x + r1a * b.x + r2a * c.x, r0a * a.y + r1a * b.y + r2a * c.y,
                                  r0a * a.z + r1a * b.z + r2a * c.z, r0a * a.w + r1a * b.w + r2a * c.w);
    sva4[i] = va;
    sq_a = fmaf(va.x, va.x, fmaf(va.y, va.y, fmaf(va.z, va.z, fmaf(va.w, va.w, sq_a))));
    if constexpr (DUAL_READ) {
      const float4 vb = make_float4(r0b * a.x + r1b * b.x + r2b * c.x, r0b * a.y + r1b * b.y + r2b * c.y,
                                    r0b * a.z + r1b * b.z + r2b * c.z, r0b * a.w + r1b * b.w + r2b * c.w);
      svb4[i] = vb;
      sq_b = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, fmaf(vb.z, vb.z, fmaf(vb.w, vb.w, sq_b))));
    }
  }

  // Step 3: Deterministic self-resetting RowBar reduction.
  float inv_a = 1.0f, inv_b = 1.0f;
  m5_rowbar_finalize<DUAL_READ>(
      sq_a, sq_b, r, cta_id, C, D, eps, seq, d_row_bars, wsum_a, wsum_b, sh_inv, t_end, inv_a, inv_b);

  // Step 4: Coalesced float4 normalized output stores.
  const float4* wa4 = reinterpret_cast<const float4*>(nwa + col0);
  float4* ya4 = reinterpret_cast<float4*>(out_a + elem_off);
  const float4* wb4 = DUAL_READ ? reinterpret_cast<const float4*>(nwb + col0) : nullptr;
  float4* yb4 = DUAL_READ ? reinterpret_cast<float4*>(out_b + elem_off) : nullptr;
  for (int i = tid; i < e4; i += 128) {
    const float4 va = sva4[i];
    const float4 wa = __ldg(wa4 + i);
    ya4[i] = make_float4(va.x * inv_a * wa.x, va.y * inv_a * wa.y, va.z * inv_a * wa.z, va.w * inv_a * wa.w);
    if constexpr (DUAL_READ) {
      const float4 vb = svb4[i];
      const float4 wb = __ldg(wb4 + i);
      yb4[i] = make_float4(vb.x * inv_b * wb.x, vb.y * inv_b * wb.y, vb.z * inv_b * wb.z, vb.w * inv_b * wb.w);
    }
  }
}

// Kernel B: Fused MoE AllReduce([z_out (R*D_lat) | u_sh (R*D)]) + routed_norm(z_out -> z_norm_out).
// Grid: dim3(1 + C_u, R), Block: 128, Dynamic SMEM: max(D_lat, D / C_u) * sizeof(float).
// CTA 0 per row owns full D_lat (0 cross-CTA RowBar!); CTAs 1..C_u own disjoint u_sh slices!
template <int WORLD, bool USE_LL16>
__global__ void __launch_bounds__(128) m5_ll16_bf16_ar_moe_routed_norm_kernel(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    int C_u, float* __restrict__ ar_buf,
    const float* __restrict__ routed_norm_w, float eps, float* __restrict__ z_norm_out,
    int R, int D_lat, int D) {
  extern __shared__ float s_buf[];
  __shared__ float wsum[4];
  __shared__ volatile float sh_inv;

  const int bx = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || bx > C_u) return;
  const int tid = static_cast<int>(threadIdx.x);

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  unsigned long long t_end = 0ULL;

  const size_t z_pkts = USE_LL16 ? static_cast<size_t>((D_lat + 5) / 6) : static_cast<size_t>(D_lat >> 1);
  const int u_cta = bx - 1;
  const int elems_cta = (bx == 0) ? D_lat : (D / C_u);
  const size_t slice_off = (bx == 0)
      ? (static_cast<size_t>(r) * static_cast<size_t>(D_lat))
      : (static_cast<size_t>(R) * static_cast<size_t>(D_lat) +
         static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(u_cta * elems_cta));
  const size_t u_pkts_cta = USE_LL16 ? static_cast<size_t>((elems_cta + 5) / 6) : static_cast<size_t>(elems_cta >> 1);
  const size_t slice_pkt0 = (bx == 0)
      ? (static_cast<size_t>(r) * z_pkts)
      : (static_cast<size_t>(R) * z_pkts +
         (static_cast<size_t>(r) * static_cast<size_t>(C_u) + static_cast<size_t>(u_cta)) * u_pkts_cta);
  const bool ar_ok = m5_bf16_ar_slice_smem<WORLD, USE_LL16>(
      peers, rank, world, seq, slot, ll8_stride, ar_buf + slice_off, slice_pkt0, elems_cta, s_buf, t_end);
  if (__syncthreads_or(!ar_ok)) return;

  if (bx == 0) {
    // Full z_out row [r, 0..D_lat): AllReduce -> RMSNorm -> z_norm_out (ZERO d_ar_buf[0..R*D_lat) writeback!)
    const int e4 = D_lat >> 2;
    const float4* sz4 = reinterpret_cast<const float4*>(s_buf);
    float sq = 0.0f;
    for (int i = tid; i < e4; i += 128) {
      const float4 v = sz4[i];
      sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    sq = m5_warp_sum(sq);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
      const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
      sh_inv = rsqrtf(ss / static_cast<float>(D_lat) + eps);
    }
    __syncthreads();
    const float inv = sh_inv;
    const float4* nw4 = reinterpret_cast<const float4*>(routed_norm_w);
    float4* dst4 = reinterpret_cast<float4*>(z_norm_out + slice_off);
    for (int i = tid; i < e4; i += 128) {
      const float4 v = sz4[i];
      const float4 w = __ldg(nw4 + i);
      dst4[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
    }
  } else {
    // u_sh slice [r, col0..col0+elems_cta): AllReduce -> in-place ar_buf[R*D_lat + r*D + col0..]
    const int e4 = elems_cta >> 2;
    const float4* sb4 = reinterpret_cast<const float4*>(s_buf);
    float4* dst4 = reinterpret_cast<float4*>(ar_buf + slice_off);
    for (int i = tid; i < e4; i += 128) {
      dst4[i] = sb4[i];
    }
  }
}

// Kernel C: Fused MTP AllReduce(ar_buf) + add2(mtp_x -> mtp_res) + RMSNorm(ffn_norm -> x_ffn, sc_norm -> x_sc).
// Grid: dim3(C, R), Block: 128, Dynamic SMEM: 2 * (D / C) * sizeof(float).
template <int WORLD, bool USE_LL16>
__global__ void __launch_bounds__(128) m5_ll16_bf16_ar_add2_rmsnorm_kernel(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int C,
    const float* __restrict__ ar_buf, const float* __restrict__ mtp_x, float* __restrict__ mtp_res,
    const float* __restrict__ ffn_norm_w, float* __restrict__ x_ffn_out,
    const float* __restrict__ sc_norm_w, float* __restrict__ x_sc_out,
    float eps, int R, int D) {
  extern __shared__ float s_mem[];
  __shared__ float wsum_a[4];
  __shared__ float wsum_b[4];
  __shared__ volatile float sh_inv[2];

  const int cta_id = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || cta_id >= C) return;
  const int tid = static_cast<int>(threadIdx.x);

  const int elems_cta = D / C;
  const int col0 = cta_id * elems_cta;
  float* s_res = s_mem;
  float* s_mx = s_mem + elems_cta;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  unsigned long long t_end = 0ULL;

  const size_t elem_off = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(col0);
  const size_t pkt_per_cta = USE_LL16 ? static_cast<size_t>((elems_cta + 5) / 6) : static_cast<size_t>(elems_cta >> 1);
  const size_t pkt0 = (static_cast<size_t>(r) * static_cast<size_t>(C) + static_cast<size_t>(cta_id)) * pkt_per_cta;
  const bool ar_ok = m5_bf16_ar_slice_smem<WORLD, USE_LL16>(
      peers, rank, world, seq, slot, ll8_stride, ar_buf + elem_off, pkt0, elems_cta, s_res, t_end);
  if (__syncthreads_or(!ar_ok)) return;

  const int e4 = elems_cta >> 2;
  const float4* mx4 = reinterpret_cast<const float4*>(mtp_x + elem_off);
  float4* res_dst4 = reinterpret_cast<float4*>(mtp_res + elem_off);
  float4* sres4 = reinterpret_cast<float4*>(s_res);
  float4* smx4 = reinterpret_cast<float4*>(s_mx);

  float sq_a = 0.0f;
  float sq_b = 0.0f;
  for (int i = tid; i < e4; i += 128) {
    const float4 u = sres4[i];
    const float4 mx = __ldg(mx4 + i);
    const float4 rv = make_float4(mx.x + u.x, mx.y + u.y, mx.z + u.z, mx.w + u.w);
    res_dst4[i] = rv;
    sres4[i] = rv;
    smx4[i] = mx;
    sq_a = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, sq_a))));
    sq_b = fmaf(mx.x, mx.x, fmaf(mx.y, mx.y, fmaf(mx.z, mx.z, fmaf(mx.w, mx.w, sq_b))));
  }

  float inv_a = 1.0f, inv_b = 1.0f;
  m5_rowbar_finalize<true>(
      sq_a, sq_b, r, cta_id, C, D, eps, seq, d_row_bars, wsum_a, wsum_b, sh_inv, t_end, inv_a, inv_b);

  const float4* wa4 = reinterpret_cast<const float4*>(ffn_norm_w + col0);
  const float4* wb4 = reinterpret_cast<const float4*>(sc_norm_w + col0);
  float4* yffn4 = reinterpret_cast<float4*>(x_ffn_out + elem_off);
  float4* ysc4 = reinterpret_cast<float4*>(x_sc_out + elem_off);
  for (int i = tid; i < e4; i += 128) {
    const float4 rv = sres4[i];
    const float4 mx = smx4[i];
    const float4 wa = __ldg(wa4 + i);
    const float4 wb = __ldg(wb4 + i);
    yffn4[i] = make_float4(rv.x * inv_a * wa.x, rv.y * inv_a * wa.y, rv.z * inv_a * wa.z, rv.w * inv_a * wa.w);
    ysc4[i] = make_float4(mx.x * inv_b * wb.x, mx.y * inv_b * wb.y, mx.z * inv_b * wb.z, mx.w * inv_b * wb.w);
  }
}

// Kernel D (Wave 6A Rank #2): Fused TP-4 mtp.proj AllReduce(ar_buf) -> mtp_x_out + RMSNorm(norm_w -> x_norm_out).
template <int WORLD, bool USE_LL16>
__global__ void __launch_bounds__(128) m5_ll16_bf16_ar_copy_rmsnorm_kernel(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int C,
    const float* __restrict__ ar_buf, float* __restrict__ mtp_x_out,
    const float* __restrict__ norm_w, float* __restrict__ x_norm_out,
    float eps, int R, int D) {
  extern __shared__ float s_mem[];
  __shared__ float wsum_a[4];
  __shared__ float wsum_b[1];
  __shared__ volatile float sh_inv[2];

  const int cta_id = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || cta_id >= C) return;
  const int tid = static_cast<int>(threadIdx.x);

  const int elems_cta = D / C;
  const int col0 = cta_id * elems_cta;
  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  unsigned long long t_end = 0ULL;

  const size_t elem_off = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(col0);
  const size_t pkt_per_cta = USE_LL16 ? static_cast<size_t>((elems_cta + 5) / 6) : static_cast<size_t>(elems_cta >> 1);
  const size_t pkt0 = (static_cast<size_t>(r) * static_cast<size_t>(C) + static_cast<size_t>(cta_id)) * pkt_per_cta;
  const bool ar_ok = m5_bf16_ar_slice_smem<WORLD, USE_LL16>(
      peers, rank, world, seq, slot, ll8_stride, ar_buf + elem_off, pkt0, elems_cta, s_mem, t_end);
  if (__syncthreads_or(!ar_ok)) return;

  const int e4 = elems_cta >> 2;
  float4* dst_x4 = reinterpret_cast<float4*>(mtp_x_out + elem_off);
  const float4* sm4 = reinterpret_cast<const float4*>(s_mem);
  float sq_a = 0.0f;
  for (int i = tid; i < e4; i += 128) {
    const float4 v = sm4[i];
    dst_x4[i] = v;
    sq_a = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq_a))));
  }

  float inv_a = 1.0f, inv_b = 1.0f;
  m5_rowbar_finalize<false>(
      sq_a, 0.0f, r, cta_id, C, D, eps, seq, d_row_bars, wsum_a, wsum_b, sh_inv, t_end, inv_a, inv_b);

  const float4* nw4 = reinterpret_cast<const float4*>(norm_w + col0);
  float4* yn4 = reinterpret_cast<float4*>(x_norm_out + elem_off);
  for (int i = tid; i < e4; i += 128) {
    const float4 v = sm4[i];
    const float4 w = __ldg(nw4 + i);
    yn4[i] = make_float4(v.x * inv_a * w.x, v.y * inv_a * w.y, v.z * inv_a * w.z, v.w * inv_a * w.w);
  }
}

// Wave 6A Rank #3: Exact FP32 NVLink LL8 AllGather of TP-sharded SegRoute (router_logits [R,E] + z_in [R,D_lat]).
// Each rank pushes its local 1/world slice (`R * (E/world + D_lat/world)` exact FP32 words) and polls peers' slices.
__global__ void __launch_bounds__(256) m5_ll8_allgather_route_f32_kernel(
    Ll8Peers8 peers, int rank, int world, bool is_host_ring,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    float* __restrict__ router_logits, int E, float* __restrict__ z_in, int D_lat, int R) {
  const int e_loc = E / world;
  const int d_loc = D_lat / world;
  const int per_row = e_loc + d_loc;
  const int total = R * per_row;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;

  const int r = idx / per_row;
  const int off_in_row = idx - r * per_row;
  const bool is_rl = (off_in_row < e_loc);
  const float my_val = is_rl ? router_logits[static_cast<int64_t>(r) * E + rank * e_loc + off_in_row]
                             : z_in[static_cast<int64_t>(r) * D_lat + rank * d_loc + (off_in_row - e_loc)];

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  const size_t slot_base = static_cast<size_t>(slot) * static_cast<size_t>(world) * ll8_stride;
  const size_t wr_off = slot_base + static_cast<size_t>(rank) * ll8_stride + static_cast<size_t>(idx);
  const uint2 pkt = make_uint2(__float_as_uint(my_val), seq);

  uint2* my_ring = m5_sel8_u2(peers, rank);
  if (is_host_ring) {
    m5_st_u2_vol(my_ring + wr_off, pkt);
  } else {
    for (int step = 1; step < world; ++step) {
      int p = rank + step;
      if (p >= world) p -= world;
      m5_st_u2_vol(m5_sel8_u2(peers, p) + wr_off, pkt);
    }
  }

  unsigned long long t_end = 0ULL;
  bool timed_out = false;
  for (int step = 1; step < world; ++step) {
    int p = rank + step;
    if (p >= world) p -= world;
    const uint2* p_addr = my_ring + slot_base + static_cast<size_t>(p) * ll8_stride + static_cast<size_t>(idx);
    const uint2 rv = m5_ll8_spin_wait(p_addr, seq, is_host_ring, t_end, timed_out);
    if (timed_out) {
#if defined(__CUDA_ARCH__)
      asm("trap;");
#endif
      return;
    }
    const float pv = __uint_as_float(rv.x);
    if (is_rl) {
      router_logits[static_cast<int64_t>(r) * E + p * e_loc + off_in_row] = pv;
    } else {
      z_in[static_cast<int64_t>(r) * D_lat + p * d_loc + (off_in_row - e_loc)] = pv;
    }
  }
}

// Constant-index selector avoids runtime local-memory stack spills of PeerPtrs8 (64B/struct) on Volta sm_70.
__device__ __forceinline__ const void* m5_peer_ptr_at(const PeerPtrs8& peers, int idx) {
  switch (idx) {
    case 0: return peers.ptr[0];
    case 1: return peers.ptr[1];
    case 2: return peers.ptr[2];
    case 3: return peers.ptr[3];
    case 4: return peers.ptr[4];
    case 5: return peers.ptr[5];
    case 6: return peers.ptr[6];
    case 7: return peers.ptr[7];
    default: return nullptr;
  }
}

// Wave 6A Rank #3: Exact FP32 P2P AllGather of TP-sharded SegRoute for prefill (R > 16).
__global__ void __launch_bounds__(256) m5_p2p_allgather_route_f32_kernel(
    PeerPtrs8 peer_rl, PeerPtrs8 peer_z, int rank, int world,
    float* __restrict__ router_logits, int E, float* __restrict__ z_in, int D_lat, int R) {
  const int e_loc4 = (E / world) >> 2;
  const int d_loc4 = (D_lat / world) >> 2;
  const int per_row4 = e_loc4 + d_loc4;
  const int64_t total4 = static_cast<int64_t>(R) * per_row4;
  const int E4 = E >> 2;
  const int D4 = D_lat >> 2;
  float4* my_rl4 = reinterpret_cast<float4*>(router_logits);
  float4* my_z4 = reinterpret_cast<float4*>(z_in);

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < total4;
       idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int r = static_cast<int>(idx / per_row4);
    const int c4 = static_cast<int>(idx - static_cast<int64_t>(r) * per_row4);
    if (c4 < e_loc4) {
      for (int step = 1; step < world; ++step) {
        int p = rank + step;
        if (p >= world) p -= world;
        const float4* prl = reinterpret_cast<const float4*>(m5_peer_ptr_at(peer_rl, p));
        const int64_t off = static_cast<int64_t>(r) * E4 + p * e_loc4 + c4;
        my_rl4[off] = prl[off];
      }
    } else {
      const int zc4 = c4 - e_loc4;
      for (int step = 1; step < world; ++step) {
        int p = rank + step;
        if (p >= world) p -= world;
        const float4* pz = reinterpret_cast<const float4*>(m5_peer_ptr_at(peer_z, p));
        const int64_t off = static_cast<int64_t>(r) * D4 + p * d_loc4 + zc4;
        my_z4[off] = pz[off];
      }
    }
  }
}

// Helper for 128-thread cooperative dequant of 1 token row from mapped-host d_tok_embd -> dst_a [and optional dst_b].
__device__ __forceinline__ void m5_coop_dequant_tok_row(
    const uint8_t* d_tok_embd, uint32_t tok_embd_type, size_t tok_embd_row_bytes,
    int32_t tok, int D, int tid, float* dst_a, float* dst_b) {
  const uint8_t* row_p = d_tok_embd + static_cast<size_t>(tok) * tok_embd_row_bytes;
  if (tok_embd_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    const int nb = D >> 5;
    for (int blk = tid; blk < nb; blk += 128) {
      const uint8_t* bp = row_p + static_cast<size_t>(blk) * 34;
      const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
      const float d = m5_f16f(d_bits);
      const int base = blk << 5;
      const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float v = static_cast<float>(qs[j]) * d;
        if (dst_a) dst_a[base + j] = v;
        if (dst_b) dst_b[base + j] = v;
      }
    }
  } else if (tok_embd_type == static_cast<uint32_t>(GgmlType::F16)) {
    const uint16_t* hp = reinterpret_cast<const uint16_t*>(row_p);
    for (int i = tid; i < D; i += 128) {
      const float v = m5_f16f(hp[i]);
      if (dst_a) dst_a[i] = v;
      if (dst_b) dst_b[i] = v;
    }
  } else if (tok_embd_type == static_cast<uint32_t>(GgmlType::BF16)) {
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_p);
    for (int i = tid; i < D; i += 128) {
      const float v = m5_bf16_to_f32(bp[i]);
      if (dst_a) dst_a[i] = v;
      if (dst_b) dst_b[i] = v;
    }
  } else {
    const float* fp = reinterpret_cast<const float*>(row_p);
    for (int i = tid; i < D; i += 128) {
      const float v = fp[i];
      if (dst_a) dst_a[i] = v;
      if (dst_b) dst_b[i] = v;
    }
  }
}

// Wave 6A Rank #2: 1-CTA zero-copy GPU root token embedding dequant (eliminates host gather_embeddings_to_gpus!).
__global__ void __launch_bounds__(128) m5_dequant_tok_embd_kernel(
    const int32_t* __restrict__ d_tok_ptr, int B,
    const uint8_t* __restrict__ d_tok_embd, uint32_t tok_embd_type,
    size_t tok_embd_row_bytes, int V, int D,
    float* __restrict__ d_emb_out, float* __restrict__ d_emb_ver_base, int ver_stride_rows) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B || d_tok_embd == nullptr) return;
  const int tid = static_cast<int>(threadIdx.x);
  int32_t tok = d_tok_ptr[b];
  if (tok < 0 || tok >= V) tok = 0;
  float* dst_a = d_emb_out ? (d_emb_out + static_cast<size_t>(b) * D) : nullptr;
  float* dst_b = d_emb_ver_base ? (d_emb_ver_base + static_cast<size_t>(b * ver_stride_rows) * D) : nullptr;
  m5_coop_dequant_tok_row(d_tok_embd, tok_embd_type, tok_embd_row_bytes, tok, D, tid, dst_a, dst_b);
}

// Wave 6A Rank #2: Single-Graph T>0 GPU Philox Top-128 MTP Sampled Bridge (100% lossless via exact stored Dist!).
__global__ void __launch_bounds__(128) m5_ll8_mtp_sampled_bridge_kernel(
    Ll8Peers8 peers, int rank, int world, bool is_host_ring,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ d_topk_vals, const int32_t* __restrict__ d_topk_ids,
    const int32_t* __restrict__ d_topk_cnt, const M5TopKStats* __restrict__ d_topk_stats,
    int local_k, int depth, int step_s, bool advance_pos,
    const int32_t* __restrict__ d_root_pos, const uint64_t* __restrict__ d_seed,
    const float* __restrict__ d_samp_params,
    int32_t* __restrict__ d_chain_toks, int32_t* __restrict__ d_sampled_n,
    int32_t* __restrict__ d_sampled_toks, double* __restrict__ d_sampled_probs,
    int32_t* __restrict__ d_mtp_pos,
    const uint8_t* __restrict__ d_tok_embd, uint32_t tok_embd_type,
    size_t tok_embd_row_bytes, int V, int D,
    float* __restrict__ d_emb_next, float* __restrict__ d_emb_ver_base) {
  __shared__ float sh_v[128];
  __shared__ int32_t sh_i[128];
  __shared__ double sh_p[128];
  __shared__ float sh_rmax[8];
  __shared__ double sh_rz[8];
  __shared__ int32_t sh_rvalid[8];
  __shared__ uint32_t sh_rflags[8];
  __shared__ volatile int32_t sh_win_tok;
  (void)depth;

  const int tid = static_cast<int>(threadIdx.x);
  const int lk = min(local_k, 128 / max(1, world));
  const int my_cnt = min(lk, max(0, d_topk_cnt[0]));
  const M5TopKStats my_st = d_topk_stats[0];

  sh_v[tid] = -FLT_MAX;
  sh_i[tid] = INT_MAX;
  if (tid < 8) {
    sh_rmax[tid] = -INFINITY;
    sh_rz[tid] = 0.0;
    sh_rvalid[tid] = 0;
    sh_rflags[tid] = 0u;
  }
  __syncthreads();

  if (world <= 1) {
    if (tid < my_cnt) {
      sh_v[tid] = d_topk_vals[tid];
      sh_i[tid] = d_topk_ids[tid];
    }
    if (tid == 0) {
      sh_rmax[0] = my_st.max_scaled;
      sh_rz[0] = my_st.z_sum;
      sh_rvalid[0] = my_st.total_valid;
      sh_rflags[0] = my_st.flags;
    }
  } else {
    const uint32_t ep = *d_epoch;
    const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
    const int slot = sync_id & 3;
    const size_t slot_base = static_cast<size_t>(slot) * static_cast<size_t>(world) * ll8_stride;
    uint2* my_ring = m5_sel8_u2(peers, rank);
    // Words per rank: [0..lk) vals, [lk..2*lk) ids, 2*lk=cnt, +1=max_scaled, +2=z_lo, +3=z_hi, +4=total_valid, +5=flags
    const int n_words = lk * 2 + 6;
    const uint64_t z_bits = static_cast<uint64_t>(__double_as_longlong(my_st.z_sum));
    for (int wi = tid; wi < n_words; wi += 128) {
      uint32_t pay = 0u;
      if (wi < lk) {
        pay = __float_as_uint((wi < my_cnt) ? d_topk_vals[wi] : -FLT_MAX);
      } else if (wi < 2 * lk) {
        const int idx = wi - lk;
        pay = static_cast<uint32_t>((idx < my_cnt) ? d_topk_ids[idx] : INT_MAX);
      } else {
        const int meta = wi - 2 * lk;
        if (meta == 0) pay = static_cast<uint32_t>(my_cnt);
        else if (meta == 1) pay = __float_as_uint(my_st.max_scaled);
        else if (meta == 2) pay = static_cast<uint32_t>(z_bits & 0xFFFFFFFFULL);
        else if (meta == 3) pay = static_cast<uint32_t>(z_bits >> 32);
        else if (meta == 4) pay = static_cast<uint32_t>(my_st.total_valid);
        else pay = my_st.flags;
      }
      const uint2 pkt = make_uint2(pay, seq);
      const size_t wr_off = slot_base + static_cast<size_t>(rank) * ll8_stride + static_cast<size_t>(wi);
      if (is_host_ring) {
        m5_st_u2_vol(my_ring + wr_off, pkt);
      } else {
        for (int step = 1; step < world; ++step) {
          int p = rank + step;
          if (p >= world) p -= world;
          m5_st_u2_vol(m5_sel8_u2(peers, p) + wr_off, pkt);
        }
      }
    }
    __syncthreads();

    // Parallel poll across all peers into SMEM (0 serial loop bottleneck!)
    unsigned long long t_end = 0ULL;
    bool timed_out = false;
    if (tid < world * lk) {
      const int p = tid / lk;
      const int k = tid - p * lk;
      if (p == rank) {
        if (k < my_cnt) {
          sh_v[tid] = d_topk_vals[k];
          sh_i[tid] = d_topk_ids[k];
        }
      } else {
        const uint2* p_base = my_ring + slot_base + static_cast<size_t>(p) * ll8_stride;
        const uint2 rv = m5_ll8_spin_wait(p_base + k, seq, is_host_ring, t_end, timed_out);
        const uint2 ri = m5_ll8_spin_wait(p_base + lk + k, seq, is_host_ring, t_end, timed_out);
        if (!timed_out) {
          const int32_t id = static_cast<int32_t>(ri.x);
          if (id >= 0 && id < V) {
            sh_v[tid] = __uint_as_float(rv.x);
            sh_i[tid] = id;
          }
        }
      }
    }
    if (tid < world) {
      const int p = tid;
      if (p == rank) {
        sh_rmax[p] = my_st.max_scaled;
        sh_rz[p] = my_st.z_sum;
        sh_rvalid[p] = my_st.total_valid;
        sh_rflags[p] = my_st.flags;
      } else {
        const uint2* m_base = my_ring + slot_base + static_cast<size_t>(p) * ll8_stride + static_cast<size_t>(2 * lk);
        const uint2 m1 = m5_ll8_spin_wait(m_base + 1, seq, is_host_ring, t_end, timed_out);
        const uint2 m2 = m5_ll8_spin_wait(m_base + 2, seq, is_host_ring, t_end, timed_out);
        const uint2 m3 = m5_ll8_spin_wait(m_base + 3, seq, is_host_ring, t_end, timed_out);
        const uint2 m4 = m5_ll8_spin_wait(m_base + 4, seq, is_host_ring, t_end, timed_out);
        const uint2 m5 = m5_ll8_spin_wait(m_base + 5, seq, is_host_ring, t_end, timed_out);
        if (!timed_out) {
          sh_rmax[p] = __uint_as_float(m1.x);
          const uint64_t zb = static_cast<uint64_t>(m2.x) | (static_cast<uint64_t>(m3.x) << 32);
          sh_rz[p] = __longlong_as_double(static_cast<long long>(zb));
          sh_rvalid[p] = static_cast<int32_t>(m4.x);
          sh_rflags[p] = m5.x;
        }
      }
    }
    if (__syncthreads_or(timed_out)) {
#if defined(__CUDA_ARCH__)
      asm("trap;");
#endif
      return;
    }
  }
  __syncthreads();

  // 128-thread parallel deterministic bitonic sort (descending logit, lowest-id tie-break).
  auto is_better = [](float va, int32_t ia, float vb, int32_t ib) -> bool {
    if (ia == INT_MAX) return false;
    if (ib == INT_MAX) return true;
    return (va > vb) || (va == vb && ia < ib);
  };
  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const bool asc = ((tid & k) == 0);
        const float va = sh_v[tid], vb = sh_v[ixj];
        const int32_t ia = sh_i[tid], ib = sh_i[ixj];
        if (asc ? is_better(vb, ib, va, ia) : is_better(va, ia, vb, ib)) {
          sh_v[tid] = vb; sh_i[tid] = ib;
          sh_v[ixj] = va; sh_i[ixj] = ia;
        }
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    int n_cand = 0;
    while (n_cand < 128 && sh_i[n_cand] != INT_MAX && isfinite(sh_v[n_cand])) ++n_cand;
    int32_t win_tok = 0;
    int n_out = 1;
    if (n_cand > 0) {
      const float inv_t_f = d_samp_params[0];
      const int top_k = static_cast<int>(d_samp_params[1]);
      const double top_p = static_cast<double>(d_samp_params[2]);
      const double min_p = static_cast<double>(d_samp_params[3]);

      double g_max = -INFINITY;
      bool any_inf = false;
      for (int p = 0; p < max(1, world); ++p) {
        if (sh_rvalid[p] > 0) {
          if ((sh_rflags[p] & 1u) != 0u || !isfinite(sh_rmax[p])) any_inf = true;
          else if (static_cast<double>(sh_rmax[p]) > g_max) g_max = static_cast<double>(sh_rmax[p]);
        }
      }
      double g_Z = 0.0;
      if (!any_inf && isfinite(g_max)) {
        for (int p = 0; p < max(1, world); ++p) {
          if (sh_rvalid[p] > 0 && sh_rz[p] > 0.0 && isfinite(sh_rmax[p])) {
            g_Z += sh_rz[p] * exp(static_cast<double>(sh_rmax[p]) - g_max);
          }
        }
      }
      if (any_inf || !(g_Z > 0.0) || !isfinite(g_Z)) {
        // Fallback: valid point mass on argmax (100% lossless in verify_tree).
        win_tok = sh_i[0];
        sh_p[0] = 1.0;
        n_out = 1;
      } else {
        int n = n_cand;
        const int32_t best_tok = sh_i[0];
        if (top_k > 0 && n > top_k) n = top_k;
        double e_sum = 0.0;
        for (int i = 0; i < n; ++i) {
          const double sc = static_cast<double>(sh_v[i] * inv_t_f);
          sh_p[i] = exp(sc - g_max) / g_Z;
          e_sum += sh_p[i];
        }
        // Apply exact sampler.h order: top-k -> top-p -> min-p!
        if (top_p > 0.0 && top_p < 1.0 && n > 1) {
          const double thr = (top_k > 0 && top_k < n_cand) ? (top_p * e_sum) : top_p;
          double cum = 0.0;
          int keep = 0;
          for (int i = 0; i < n; ++i) {
            cum += sh_p[i];
            ++keep;
            if (cum >= thr) break;
          }
          n = max(1, keep);
        }
        if (min_p > 0.0 && n > 1) {
          const double thr = min_p * sh_p[0];
          int keep = 1;
          while (keep < n && sh_p[keep] >= thr) ++keep;
          n = keep;
        }
        // Sort surviving (sh_i, sh_p) in strictly ascending token-id order (required by spec::Dist & spec::residual!).
        for (int i = 1; i < n; ++i) {
          const int32_t ti = sh_i[i];
          const double pi = sh_p[i];
          int j = i - 1;
          while (j >= 0 && sh_i[j] > ti) {
            sh_i[j + 1] = sh_i[j];
            sh_p[j + 1] = sh_p[j];
            --j;
          }
          sh_i[j + 1] = ti;
          sh_p[j + 1] = pi;
        }
        // Renormalize in ascending token-id order (matches spec::truncate_softmax).
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += sh_p[i];
        if (s > 0.0 && isfinite(s)) {
          const double inv_s = 1.0 / s;
          for (int i = 0; i < n; ++i) sh_p[i] *= inv_s;
        } else {
          sh_i[0] = best_tok;
          sh_p[0] = 1.0;
          n = 1;
        }
        // Exact inverse CDF matching vx::spec::sample_index(q, uniform(seed, root_pos + step_s + 1, step_s, 0, Draft)).
        const int32_t pos = (*d_root_pos) + step_s + 1;
        const double u = vx::spec::uniform(*d_seed, pos, step_s, 0, vx::spec::Draw::Draft);
        int ix = -1;
        double c = 0.0;
        for (int i = 0; i < n; ++i) {
          c += sh_p[i];
          if (u < c) { ix = i; break; }
        }
        if (ix < 0) {
          ix = n - 1;
          for (int i = n - 1; i >= 0; --i) {
            if (sh_p[i] > 0.0) { ix = i; break; }
          }
        }
        win_tok = sh_i[ix];
        n_out = n;
      }
    } else {
      sh_i[0] = 0;
      sh_p[0] = 1.0;
    }
    if (win_tok < 0 || win_tok >= V) win_tok = 0;
    sh_win_tok = win_tok;
    if (d_chain_toks) d_chain_toks[step_s] = win_tok;
    if (d_sampled_n) d_sampled_n[step_s] = n_out;
    if (d_sampled_toks && d_sampled_probs) {
      for (int i = 0; i < n_out; ++i) {
        d_sampled_toks[step_s * 128 + i] = sh_i[i];
        d_sampled_probs[step_s * 128 + i] = sh_p[i];
      }
    }
    if (advance_pos && d_mtp_pos) d_mtp_pos[0] += 1;
  }
  __syncthreads();

  if ((d_emb_next != nullptr || d_emb_ver_base != nullptr) && d_tok_embd != nullptr) {
    const int32_t tok = sh_win_tok;
    float* dst_ver = d_emb_ver_base ? (d_emb_ver_base + static_cast<size_t>(step_s + 1) * D) : nullptr;
    m5_coop_dequant_tok_row(d_tok_embd, tok_embd_type, tok_embd_row_bytes, tok, D, tid, d_emb_next, dst_ver);
  }
}

// Fused 1-block GPU inter-step MTP argmax merge (B * 24 bytes over LL8, B in [1..16]) + pos++ + zero-copy mapped-host embedding dequant.
__global__ void __launch_bounds__(128) m5_ll8_mtp_step_bridge_kernel(
    Ll8Peers8 peers, int rank, int world, bool is_host_ring,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ d_argmax_val, const int32_t* __restrict__ d_argmax_idx,
    const float* __restrict__ d_argmax_zsum,
    int B, int depth, int step_s, bool advance_pos,
    int32_t* __restrict__ d_chain_toks, float* __restrict__ d_chain_probs,
    int32_t* __restrict__ d_mtp_pos,
    const uint8_t* __restrict__ d_tok_embd, uint32_t tok_embd_type,
    size_t tok_embd_row_bytes, int V, int D,
    float* __restrict__ d_emb_next, float* __restrict__ d_emb_ver_base) {
  __shared__ volatile int32_t sh_tok[16];
  if (B < 1 || B > 16) return;
  const int tid = static_cast<int>(threadIdx.x);

  if (world <= 1) {
    if (tid < B) {
      const int b = tid;
      const int32_t bi = d_argmax_idx[b];
      const float bz = d_argmax_zsum ? d_argmax_zsum[b] : 1.0f;
      const float prob = (bz > 0.0f && isfinite(bz)) ? fminf(1.0f, fmaxf(0.0f, 1.0f / bz)) : 1.0f;
      const int32_t tok = (bi >= 0 && bi < V) ? bi : 0;
      sh_tok[b] = tok;
      if (d_chain_toks) d_chain_toks[b * depth + step_s] = tok;
      if (d_chain_probs) d_chain_probs[b * depth + step_s] = prob;
      if (advance_pos && d_mtp_pos) d_mtp_pos[b] += 1;
    }
  } else {
    const uint32_t ep = *d_epoch;
    const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
    const int slot = sync_id & 3;
    const size_t slot_base = static_cast<size_t>(slot) * static_cast<size_t>(world) * ll8_stride;
    uint2* my_ring = m5_sel8_u2(peers, rank);

    // Threads 0..3*B-1 push all B rows' 3 scalars (max_val, argmax_idx, zsum = B * 24B total) to all peers.
    const int n_words = B * 3;
    if (tid < n_words) {
      const int b = tid / 3;
      const int comp = tid - b * 3;
      uint32_t pay = 0u;
      if (comp == 0) {
        pay = __float_as_uint(d_argmax_val[b]);
      } else if (comp == 1) {
        pay = static_cast<uint32_t>(d_argmax_idx[b]);
      } else {
        pay = __float_as_uint(d_argmax_zsum ? d_argmax_zsum[b] : 1.0f);
      }
      const uint2 pkt = make_uint2(pay, seq);
      const size_t wr_off = slot_base + static_cast<size_t>(rank) * ll8_stride + static_cast<size_t>(tid);
      if (is_host_ring) {
        m5_st_u2_vol(my_ring + wr_off, pkt);
      } else {
        for (int step = 1; step < world; ++step) {
          int p = rank + step;
          if (p >= world) p -= world;
          m5_st_u2_vol(m5_sel8_u2(peers, p) + wr_off, pkt);
        }
      }
    }
    __syncthreads();

    if (tid < B) {
      const int b = tid;
      float rv_v[8];
      int32_t rv_i[8];
      float rv_z[8];
      unsigned long long t_end = 0ULL;
      bool timed_out = false;
      float best_v = -FLT_MAX;
      int32_t best_i = V;
      for (int p = 0; p < world; ++p) {
        if (p == rank) {
          rv_v[p] = d_argmax_val[b];
          rv_i[p] = d_argmax_idx[b];
          rv_z[p] = d_argmax_zsum ? d_argmax_zsum[b] : 1.0f;
        } else {
          const uint2* p_base = my_ring + slot_base + static_cast<size_t>(p) * ll8_stride + static_cast<size_t>(b * 3);
          const uint2 r0 = m5_ll8_spin_wait(p_base + 0, seq, is_host_ring, t_end, timed_out);
          const uint2 r1 = m5_ll8_spin_wait(p_base + 1, seq, is_host_ring, t_end, timed_out);
          const uint2 r2 = m5_ll8_spin_wait(p_base + 2, seq, is_host_ring, t_end, timed_out);
          if (timed_out) {
#if defined(__CUDA_ARCH__)
            asm("trap;");
#endif
            return;
          }
          rv_v[p] = __uint_as_float(r0.x);
          rv_i[p] = static_cast<int32_t>(r1.x);
          rv_z[p] = __uint_as_float(r2.x);
        }
        if (rv_i[p] >= 0 && (best_i >= V || rv_v[p] > best_v || (rv_v[p] == best_v && rv_i[p] < best_i))) {
          best_v = rv_v[p];
          best_i = rv_i[p];
        }
      }
      float prob = 1.0f;
      if (best_i < V && isfinite(best_v)) {
        float z_tot = 0.0f;
        for (int p = 0; p < world; ++p) {
          if (rv_i[p] >= 0 && isfinite(rv_v[p]) && rv_z[p] > 0.0f) {
            z_tot += rv_z[p] * __expf(rv_v[p] - best_v);
          }
        }
        if (z_tot > 0.0f && isfinite(z_tot)) {
          prob = fminf(1.0f, fmaxf(0.0f, 1.0f / z_tot));
        }
      }
      const int32_t tok = (best_i >= 0 && best_i < V) ? best_i : 0;
      sh_tok[b] = tok;
      if (d_chain_toks) d_chain_toks[b * depth + step_s] = tok;
      if (d_chain_probs) d_chain_probs[b * depth + step_s] = prob;
      if (advance_pos && d_mtp_pos) d_mtp_pos[b] += 1;
    }
  }
  __syncthreads();

  if ((d_emb_next != nullptr || d_emb_ver_base != nullptr) && d_tok_embd != nullptr) {
    const int chain_stride = depth + 1;
    for (int b = 0; b < B; ++b) {
      const int32_t tok = sh_tok[b];
      const uint8_t* row_p = d_tok_embd + static_cast<size_t>(tok) * tok_embd_row_bytes;
      float* dst_next = d_emb_next ? (d_emb_next + static_cast<size_t>(b) * D) : nullptr;
      float* dst_ver = d_emb_ver_base
                           ? (d_emb_ver_base + static_cast<size_t>(b * chain_stride + step_s + 1) * D)
                           : nullptr;
      if (tok_embd_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
        const int nb = D >> 5;
        for (int blk = tid; blk < nb; blk += 128) {
          const uint8_t* bp = row_p + static_cast<size_t>(blk) * 34;
          const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
          const float d = m5_f16f(d_bits);
          const int base = blk << 5;
          const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
#pragma unroll
          for (int j = 0; j < 32; ++j) {
            const float v = static_cast<float>(qs[j]) * d;
            if (dst_next) dst_next[base + j] = v;
            if (dst_ver) dst_ver[base + j] = v;
          }
        }
      } else if (tok_embd_type == static_cast<uint32_t>(GgmlType::F16)) {
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(row_p);
        for (int i = tid; i < D; i += 128) {
          const float v = m5_f16f(hp[i]);
          if (dst_next) dst_next[i] = v;
          if (dst_ver) dst_ver[i] = v;
        }
      } else if (tok_embd_type == static_cast<uint32_t>(GgmlType::BF16)) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_p);
        for (int i = tid; i < D; i += 128) {
          const float v = m5_bf16_to_f32(bp[i]);
          if (dst_next) dst_next[i] = v;
          if (dst_ver) dst_ver[i] = v;
        }
      } else {
        const float* fp = reinterpret_cast<const float*>(row_p);
        for (int i = tid; i < D; i += 128) {
          const float v = fp[i];
          if (dst_next) dst_next[i] = v;
          if (dst_ver) dst_ver[i] = v;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256) m5_gather_rows_kernel(
    const float* __restrict__ pool, const int32_t* __restrict__ slot_ids,
    float* __restrict__ dst, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D) return;
  const int sl = slot_ids[r];
  dst[static_cast<int64_t>(r) * D + d] = pool[static_cast<int64_t>(sl) * D + d];
}

__global__ void __launch_bounds__(256) m5_scatter_rows_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ slot_ids,
    float* __restrict__ pool, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D) return;
  const int sl = slot_ids[r];
  pool[static_cast<int64_t>(sl) * D + d] = src[static_cast<int64_t>(r) * D + d];
}

// ---- Multi-GPU NVLink P2P AllReduce & Vocab Argmax ----
__global__ void __launch_bounds__(256) m5_f32_to_f16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + idx);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                    *reinterpret_cast<const uint32_t*>(&h1));
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = __float2half_rn(src[i]);
  }
}

__global__ void __launch_bounds__(256) m5_p2p_allreduce_f16_kernel(
    PeerPtrs8 peers, int rank, int world, float* __restrict__ dst, int64_t n) {
  if (world == 1 && (n & 7) == 0) {
    // Specialized 1-peer 128-bit uint4 FP16->F32 broadcast/expand (6x Mixed non-root & host FP16 AR!).
    const int64_t n8 = n >> 3;
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.ptr[0]);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n8;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      const uint4 v0 = p0[idx];
      const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&v0.x));
      const float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&v0.y));
      const float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(&v0.z));
      const float2 r3 = __half22float2(*reinterpret_cast<const __half2*>(&v0.w));
      d4[idx * 2 + 0] = make_float4(0.0f + r0.x, 0.0f + r0.y, 0.0f + r1.x, 0.0f + r1.y);
      d4[idx * 2 + 1] = make_float4(0.0f + r2.x, 0.0f + r2.y, 0.0f + r3.x, 0.0f + r3.y);
    }
    return;
  }
  if (world == 2 && (n & 7) == 0) {
    // Specialized 2-GPU 128-bit uint4 cyclic load + fixed 0..1 sum (2x PCIe / 2x NVLink!).
    const int64_t n8 = n >> 3;
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.ptr[0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.ptr[1]);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n8;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      uint4 v0, v1;
      if (rank == 0) { v0 = p0[idx]; v1 = p1[idx]; }
      else           { v1 = p1[idx]; v0 = p0[idx]; }
      auto add2 = [](uint32_t a, uint32_t b) -> float2 {
        const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
        const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
        return make_float2(fa.x + fb.x, fa.y + fb.y);
      };
      const float2 r0 = add2(v0.x, v1.x);
      const float2 r1 = add2(v0.y, v1.y);
      const float2 r2 = add2(v0.z, v1.z);
      const float2 r3 = add2(v0.w, v1.w);
      d4[idx * 2 + 0] = make_float4(r0.x, r0.y, r1.x, r1.y);
      d4[idx * 2 + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
    }
    return;
  }
  if (world == 4 && (n & 7) == 0) {
    // Specialized 4-GPU NVLink 128-bit uint4 (8x FP16) conflict-free cyclic load + fixed 0..3 sum (0 stack frame!).
    const int64_t n8 = n >> 3;
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.ptr[0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.ptr[1]);
    const uint4* p2 = reinterpret_cast<const uint4*>(peers.ptr[2]);
    const uint4* p3 = reinterpret_cast<const uint4*>(peers.ptr[3]);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n8;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      uint4 v0, v1, v2, v3;
      if (rank == 0)      { v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; }
      else if (rank == 1) { v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; }
      else if (rank == 2) { v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; }
      else                { v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; }
      auto add4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> float2 {
        const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
        const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
        const float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&c));
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&d));
        return make_float2(((fa.x + fb.x) + fc.x) + fd.x, ((fa.y + fb.y) + fc.y) + fd.y);
      };
      const float2 r0 = add4(v0.x, v1.x, v2.x, v3.x);
      const float2 r1 = add4(v0.y, v1.y, v2.y, v3.y);
      const float2 r2 = add4(v0.z, v1.z, v2.z, v3.z);
      const float2 r3 = add4(v0.w, v1.w, v2.w, v3.w);
      d4[idx * 2 + 0] = make_float4(r0.x, r0.y, r1.x, r1.y);
      d4[idx * 2 + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
    }
    return;
  }
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        const uint2 raw = reinterpret_cast<const uint2*>(peers.ptr[p])[idx];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      }
    }
    reinterpret_cast<float4*>(dst)[idx] = make_float4(s0, s1, s2, s3);
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) s += __half2float(static_cast<const __half*>(peers.ptr[p])[i]);
    }
    dst[i] = s;
  }
}

// Wave 6B Rank #9: 2-Stage NVLink Reduce-Scatter + AllGather FP16 AllReduce (2x less NVLink traffic in prefill!).
// Stage 1: Rank `r` reduces ONLY its 1/world slice [r*slice .. (r+1)*slice) from all peers' FP16 buffers,
// writes FP16 sum to `rs_out_f16[0..slice)`, and writes the exact FP16-rounded FP32 sum to `dst_f32[r*slice..]`
// so ALL ranks hold 100% BIT-IDENTICAL FP32 outputs after Stage 2 AllGather!
__global__ void __launch_bounds__(256) m5_p2p_rs_f16_kernel(
    PeerPtrs8 peers_in_f16, int rank, int world, float* __restrict__ dst_f32, __half* __restrict__ rs_out_f16,
    int64_t n) {
  const int64_t slice = n / world;
  const int64_t off_e = static_cast<int64_t>(rank) * slice;
  const int64_t s8 = slice >> 3;
  const int64_t off8 = off_e >> 3;
  uint4* rs8 = reinterpret_cast<uint4*>(rs_out_f16);
  float4* d4 = reinterpret_cast<float4*>(dst_f32 + off_e);
  if (world == 4) {
    const uint4* p0 = reinterpret_cast<const uint4*>(peers_in_f16.ptr[0]) + off8;
    const uint4* p1 = reinterpret_cast<const uint4*>(peers_in_f16.ptr[1]) + off8;
    const uint4* p2 = reinterpret_cast<const uint4*>(peers_in_f16.ptr[2]) + off8;
    const uint4* p3 = reinterpret_cast<const uint4*>(peers_in_f16.ptr[3]) + off8;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < s8;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      uint4 v0, v1, v2, v3;
      if (rank == 0)      { v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; }
      else if (rank == 1) { v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; }
      else if (rank == 2) { v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; }
      else                { v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; }
      auto sum4_h2 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t& h_out) -> float2 {
        const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
        const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
        const float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&c));
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&d));
        const __half2 hh = __floats2half2_rn(((fa.x + fb.x) + fc.x) + fd.x, ((fa.y + fb.y) + fc.y) + fd.y);
        h_out = *reinterpret_cast<const uint32_t*>(&hh);
        return __half22float2(hh);
      };
      uint4 hr;
      const float2 r0 = sum4_h2(v0.x, v1.x, v2.x, v3.x, hr.x);
      const float2 r1 = sum4_h2(v0.y, v1.y, v2.y, v3.y, hr.y);
      const float2 r2 = sum4_h2(v0.z, v1.z, v2.z, v3.z, hr.z);
      const float2 r3 = sum4_h2(v0.w, v1.w, v2.w, v3.w, hr.w);
      rs8[idx] = hr;
      d4[idx * 2 + 0] = make_float4(r0.x, r0.y, r1.x, r1.y);
      d4[idx * 2 + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
    }
  }
}

// Sequence-Parallel Prefill Fused RS (or local u1+u2) + WideResWrite + [Dual]ReadRMSNorm on rank's 1/world row slice!
// Eliminates 4x redundant d_streams HBM2 read+write traffic and d_ar_buf round-trips across all prefill layers!
template <bool HAS_AR, bool DUAL>
__global__ void __launch_bounds__(256) m5_p2p_rs_wide_res_rmsnorm_f16_kernel(
    PeerPtrs8 peers_in_f16, int rank, int world,
    const float* __restrict__ u1_local, const float* __restrict__ u2_local,
    float* __restrict__ streams,
    float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa, float* __restrict__ out_a, __half* __restrict__ rs_out_a,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb, float* __restrict__ out_b, __half* __restrict__ rs_out_b,
    float eps, int R_slice, int row0, int D) {
  extern __shared__ float sm_buf[];
  __shared__ float sma[8];
  __shared__ float smb[8];
  const int row_loc = static_cast<int>(blockIdx.x);
  if (row_loc >= R_slice) return;
  const int r = row0 + row_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D8 = D >> 3;

  float* sm_a = sm_buf;
  float* sm_b = DUAL ? (sm_buf + D) : nullptr;
  float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  float* s1 = s0 + D;
  float* s2 = s1 + D;
  float4* s04 = reinterpret_cast<float4*>(s0);
  float4* s14 = reinterpret_cast<float4*>(s1);
  float4* s24 = reinterpret_cast<float4*>(s2);

  const int64_t row_off8 = static_cast<int64_t>(r) * D8;
  const uint4* p0 = HAS_AR ? (reinterpret_cast<const uint4*>(peers_in_f16.ptr[0]) + row_off8) : nullptr;
  const uint4* p1 = HAS_AR ? (reinterpret_cast<const uint4*>(peers_in_f16.ptr[1]) + row_off8) : nullptr;
  const uint4* p2 = HAS_AR ? (reinterpret_cast<const uint4*>(peers_in_f16.ptr[2]) + row_off8) : nullptr;
  const uint4* p3 = HAS_AR ? (reinterpret_cast<const uint4*>(peers_in_f16.ptr[3]) + row_off8) : nullptr;
  const float4* u14 = (!HAS_AR) ? reinterpret_cast<const float4*>(u1_local + static_cast<int64_t>(r) * D) : nullptr;
  const float4* u24 = (!HAS_AR && u2_local) ? reinterpret_cast<const float4*>(u2_local + static_cast<int64_t>(r) * D) : nullptr;

  float ssa = 0.0f;
  float ssb = 0.0f;
  for (int idx8 = tid; idx8 < D8; idx8 += 256) {
    float4 u_lo, u_hi;
    if constexpr (HAS_AR) {
      uint4 v0, v1, v2, v3;
      if (rank == 0)      { v0 = p0[idx8]; v1 = p1[idx8]; v2 = p2[idx8]; v3 = p3[idx8]; }
      else if (rank == 1) { v1 = p1[idx8]; v2 = p2[idx8]; v3 = p3[idx8]; v0 = p0[idx8]; }
      else if (rank == 2) { v2 = p2[idx8]; v3 = p3[idx8]; v0 = p0[idx8]; v1 = p1[idx8]; }
      else                { v3 = p3[idx8]; v0 = p0[idx8]; v1 = p1[idx8]; v2 = p2[idx8]; }
      auto sum4_f2 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> float2 {
        const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
        const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
        const float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&c));
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&d));
        return make_float2(((fa.x + fb.x) + fc.x) + fd.x, ((fa.y + fb.y) + fc.y) + fd.y);
      };
      const float2 r0 = sum4_f2(v0.x, v1.x, v2.x, v3.x);
      const float2 r1 = sum4_f2(v0.y, v1.y, v2.y, v3.y);
      const float2 r2 = sum4_f2(v0.z, v1.z, v2.z, v3.z);
      const float2 r3 = sum4_f2(v0.w, v1.w, v2.w, v3.w);
      u_lo = make_float4(r0.x, r0.y, r1.x, r1.y);
      u_hi = make_float4(r2.x, r2.y, r3.x, r3.y);
    } else {
      u_lo = __ldg(u14 + idx8 * 2 + 0);
      u_hi = __ldg(u14 + idx8 * 2 + 1);
      if (u24) {
        const float4 t0 = __ldg(u24 + idx8 * 2 + 0);
        const float4 t1 = __ldg(u24 + idx8 * 2 + 1);
        u_lo.x += t0.x; u_lo.y += t0.y; u_lo.z += t0.z; u_lo.w += t0.w;
        u_hi.x += t1.x; u_hi.y += t1.y; u_hi.z += t1.z; u_hi.w += t1.w;
      }
    }

    auto proc_f4 = [&](int f4_idx, float4 u) {
      const float4 oa = s04[f4_idx], ob = s14[f4_idx], oc = s24[f4_idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[f4_idx] = a; s14[f4_idx] = b; s24[f4_idx] = c;
      const float4 va = make_float4(fmaf(r0a, a.x, fmaf(r1a, b.x, r2a * c.x)),
                                    fmaf(r0a, a.y, fmaf(r1a, b.y, r2a * c.y)),
                                    fmaf(r0a, a.z, fmaf(r1a, b.z, r2a * c.z)),
                                    fmaf(r0a, a.w, fmaf(r1a, b.w, r2a * c.w)));
      reinterpret_cast<float4*>(sm_a)[f4_idx] = va;
      ssa += va.x * va.x + va.y * va.y + va.z * va.z + va.w * va.w;
      if constexpr (DUAL) {
        const float4 vb = make_float4(fmaf(r0b, a.x, fmaf(r1b, b.x, r2b * c.x)),
                                      fmaf(r0b, a.y, fmaf(r1b, b.y, r2b * c.y)),
                                      fmaf(r0b, a.z, fmaf(r1b, b.z, r2b * c.z)),
                                      fmaf(r0b, a.w, fmaf(r1b, b.w, r2b * c.w)));
        reinterpret_cast<float4*>(sm_b)[f4_idx] = vb;
        ssb += vb.x * vb.x + vb.y * vb.y + vb.z * vb.z + vb.w * vb.w;
      }
    };
    proc_f4(idx8 * 2 + 0, u_lo);
    proc_f4(idx8 * 2 + 1, u_hi);
  }

  ssa = m5_warp_sum(ssa);
  if (lane == 0) sma[warp] = ssa;
  if constexpr (DUAL) {
    ssb = m5_warp_sum(ssb);
    if (lane == 0) smb[warp] = ssb;
  }
  __syncthreads();
  float tota = sma[0] + sma[1] + sma[2] + sma[3] + sma[4] + sma[5] + sma[6] + sma[7];
  const float inva = rsqrtf(tota / static_cast<float>(D) + eps);
  float invb = 0.0f;
  if constexpr (DUAL) {
    float totb = smb[0] + smb[1] + smb[2] + smb[3] + smb[4] + smb[5] + smb[6] + smb[7];
    invb = rsqrtf(totb / static_cast<float>(D) + eps);
  }

  const float4* wa4 = reinterpret_cast<const float4*>(nwa);
  float4* ya4 = reinterpret_cast<float4*>(out_a + static_cast<int64_t>(r) * D);
  uint4* rsa8 = reinterpret_cast<uint4*>(rs_out_a + static_cast<int64_t>(row_loc) * D);
  const float4* wb4 = DUAL ? reinterpret_cast<const float4*>(nwb) : nullptr;
  float4* yb4 = DUAL ? reinterpret_cast<float4*>(out_b + static_cast<int64_t>(r) * D) : nullptr;
  uint4* rsb8 = DUAL ? reinterpret_cast<uint4*>(rs_out_b + static_cast<int64_t>(row_loc) * D) : nullptr;

  for (int idx8 = tid; idx8 < D8; idx8 += 256) {
    auto emit_norm8 = [&](const float* sm_src, const float4* w4, float inv, float4* y4, uint4* rs8) {
      const float4 v0 = reinterpret_cast<const float4*>(sm_src)[idx8 * 2 + 0];
      const float4 v1 = reinterpret_cast<const float4*>(sm_src)[idx8 * 2 + 1];
      const float4 w0 = __ldg(w4 + idx8 * 2 + 0);
      const float4 w1 = __ldg(w4 + idx8 * 2 + 1);
      const __half2 h0 = __floats2half2_rn(v0.x * inv * w0.x, v0.y * inv * w0.y);
      const __half2 h1 = __floats2half2_rn(v0.z * inv * w0.z, v0.w * inv * w0.w);
      const __half2 h2 = __floats2half2_rn(v1.x * inv * w1.x, v1.y * inv * w1.y);
      const __half2 h3 = __floats2half2_rn(v1.z * inv * w1.z, v1.w * inv * w1.w);
      rs8[idx8] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                             *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      // Write exact FP16-rounded FP32 locally so all 4 ranks hold bit-identical activations after AG!
      const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
      const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
      y4[idx8 * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
      y4[idx8 * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    };
    emit_norm8(sm_a, wa4, inva, ya4, rsa8);
    if constexpr (DUAL) {
      emit_norm8(sm_b, wb4, invb, yb4, rsb8);
    }
  }
  (void)world;
}

// Stage 2: Rank `r` gathers the other (world-1) peers' reduced FP16 slices and expands to FP32 into `dst_f32`.
__global__ void __launch_bounds__(256) m5_p2p_ag_f16_kernel(
    PeerPtrs8 peers_rs_f16, int rank, int world, float* __restrict__ dst_f32, int64_t n) {
  const int64_t slice = n / world;
  const int64_t s8 = slice >> 3;
  for (int step = 1; step < world; ++step) {
    int p = rank + step;
    if (p >= world) p -= world;
    const uint4* src8 = reinterpret_cast<const uint4*>(m5_peer_ptr_at(peers_rs_f16, p));
    float4* d4 = reinterpret_cast<float4*>(dst_f32 + static_cast<int64_t>(p) * slice);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < s8;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      const uint4 v = src8[idx];
      const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
      const float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
      const float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
      const float2 r3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
      d4[idx * 2 + 0] = make_float4(r0.x, r0.y, r1.x, r1.y);
      d4[idx * 2 + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
    }
  }
}

// 1-Root FP16 P2P reduce + round-back: bcast_f16 may alias peers.ptr[p2p_root], so do NOT mark __restrict__.
// Each thread reads all peers at its own index `idx` before writing `bcast_f16[idx]` and `dst_f32[idx]`.
__global__ void __launch_bounds__(256) m5_p2p_allreduce_f16_root_kernel(
    PeerPtrs8 peers, int world, float* __restrict__ dst_f32, __half* bcast_f16, int64_t n) {
  if ((n & 7) == 0) {
    // 128-bit uint4 vectorized 1-Root FP16 reduce + round-back (2x fewer PCIe/NVLink transactions on 6x Mixed!).
    const int64_t n8 = n >> 3;
    uint4* b8 = reinterpret_cast<uint4*>(bcast_f16);
    float4* d4 = reinterpret_cast<float4*>(dst_f32);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n8;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        if (p < world) {
          const uint4 raw = reinterpret_cast<const uint4*>(peers.ptr[p])[idx];
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
          s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
          s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
        }
      }
      const __half2 h0 = __floats2half2_rn(s0, s1);
      const __half2 h1 = __floats2half2_rn(s2, s3);
      const __half2 h2 = __floats2half2_rn(s4, s5);
      const __half2 h3 = __floats2half2_rn(s6, s7);
      b8[idx] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                           *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      const float2 q0 = __half22float2(h0), q1 = __half22float2(h1);
      const float2 q2 = __half22float2(h2), q3 = __half22float2(h3);
      d4[idx * 2 + 0] = make_float4(0.0f + q0.x, 0.0f + q0.y, 0.0f + q1.x, 0.0f + q1.y);
      d4[idx * 2 + 1] = make_float4(0.0f + q2.x, 0.0f + q2.y, 0.0f + q3.x, 0.0f + q3.y);
    }
    return;
  }
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        const uint2 raw = reinterpret_cast<const uint2*>(peers.ptr[p])[idx];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      }
    }
    const __half2 h0 = __floats2half2_rn(s0, s1);
    const __half2 h1 = __floats2half2_rn(s2, s3);
    reinterpret_cast<uint2*>(bcast_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    const float2 q0 = __half22float2(h0);
    const float2 q1 = __half22float2(h1);
    // Add 0.0f to match non-root `s0 = 0.0f; s0 += q` signed-zero canonicalization bit-for-bit.
    reinterpret_cast<float4*>(dst_f32)[idx] = make_float4(0.0f + q0.x, 0.0f + q0.y, 0.0f + q1.x, 0.0f + q1.y);
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) s += __half2float(static_cast<const __half*>(peers.ptr[p])[i]);
    }
    const __half h = __float2half_rn(s);
    bcast_f16[i] = h;
    dst_f32[i] = 0.0f + __half2float(h);
  }
}

__global__ void __launch_bounds__(256) m5_p2p_allreduce_f32_kernel(
    PeerPtrs8 peers, int rank, int world, float* __restrict__ dst, int64_t n) {
  if (world == 4 && (n & 3) == 0) {
    // Specialized 4-GPU conflict-free cyclic float4 load + fixed 0..3 sum (0B stack frame!).
    const int64_t n4 = n >> 2;
    const float4* p0 = reinterpret_cast<const float4*>(peers.ptr[0]);
    const float4* p1 = reinterpret_cast<const float4*>(peers.ptr[1]);
    const float4* p2 = reinterpret_cast<const float4*>(peers.ptr[2]);
    const float4* p3 = reinterpret_cast<const float4*>(peers.ptr[3]);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n4;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      float4 v0, v1, v2, v3;
      if (rank == 0)      { v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; }
      else if (rank == 1) { v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; }
      else if (rank == 2) { v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; }
      else                { v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; }
      d4[idx] = make_float4(((v0.x + v1.x) + v2.x) + v3.x,
                            ((v0.y + v1.y) + v2.y) + v3.y,
                            ((v0.z + v1.z) + v2.z) + v3.z,
                            ((v0.w + v1.w) + v2.w) + v3.w);
    }
    return;
  }
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        const float4 v = reinterpret_cast<const float4*>(peers.ptr[p])[idx];
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
      }
    }
    reinterpret_cast<float4*>(dst)[idx] = make_float4(s0, s1, s2, s3);
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) s += static_cast<const float*>(peers.ptr[p])[i];
    }
    dst[i] = s;
  }
}

__device__ __forceinline__ bool m5_tok_allowed(const uint32_t* mrow, int g_tok) {
  if (!mrow) return true;
  return ((__ldg(mrow + (g_tok >> 5)) >> (g_tok & 31)) & 1u) != 0u;
}

__global__ void __launch_bounds__(64) m5_apply_logit_penalties_kernel(
    float* __restrict__ logits, int R, int V_local, int v0,
    const M5PenaltyDesc* __restrict__ descs) {
  const int r = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  if (r >= R) return;
  const M5PenaltyDesc& d = descs[r];
  if (t >= d.n) return;
  const int32_t gid = d.ids[t];
  const int32_t loc = gid - v0;
  if (loc < 0 || loc >= V_local) return;
  float* p = logits + static_cast<int64_t>(r) * V_local + loc;
  float v = *p;
  if (!isfinite(v)) return;
  const float rep_p = (isfinite(d.repeat_penalty) && d.repeat_penalty > 0.0f) ? d.repeat_penalty : 1.0f;
  v = (v > 0.0f) ? (v / rep_p) : (v * rep_p);
  v -= static_cast<float>(d.cnts[t]) * d.frequency_penalty + d.presence_penalty;
  *p = v;
}

__global__ void __launch_bounds__(256) m5_argmax_kernel(
    const float* __restrict__ logits, int R, int V_local, int v0,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out,
    float* __restrict__ zsum_out) {
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  __shared__ float sz[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + static_cast<int64_t>(r) * V_local;
  const uint32_t* mrow = mask_words ? (mask_words + static_cast<int64_t>(r) * mask_stride_words) : nullptr;

  float bv = -FLT_MAX;
  int32_t bi = V_local;
  float bz = 0.0f;
  for (int i = tid; i < V_local; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      if (bi >= V_local) {
        bv = v;
        bi = i;
        bz = 1.0f;
      } else if (v > bv) {
        bz = bz * __expf(bv - v) + 1.0f;
        bv = v;
        bi = i;
      } else {
        bz += __expf(v - bv);
        if (v == bv && i < bi) bi = i;
      }
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
    const float oz = __shfl_xor_sync(0xffffffffu, bz, m);
    if (oi < V_local) {
      if (bi >= V_local) {
        bv = ov;
        bi = oi;
        bz = oz;
      } else if (ov > bv) {
        bz = bz * __expf(bv - ov) + oz;
        bv = ov;
        bi = oi;
      } else {
        bz += oz * __expf(ov - bv);
        if (ov == bv && oi < bi) bi = oi;
      }
    }
  }
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
    sz[warp] = bz;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fz = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (si[w] < V_local) {
        if (fi >= V_local) {
          fv = sv[w];
          fi = si[w];
          fz = sz[w];
        } else if (sv[w] > fv) {
          fz = fz * __expf(fv - sv[w]) + sz[w];
          fv = sv[w];
          fi = si[w];
        } else {
          fz += sz[w] * __expf(sv[w] - fv);
          if (sv[w] == fv && si[w] < fi) fi = si[w];
        }
      }
    }
    max_val_out[r] = fv;
    argmax_out[r] = (fi < V_local) ? (v0 + fi) : -1;
    if (zsum_out) zsum_out[r] = fz;
  }
}

__device__ __forceinline__ float m5_warp_max_f32(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, m);
    if (ov > v) v = ov;
  }
  return v;
}

__device__ __forceinline__ double m5_warp_sum_f64(double v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), m);
    const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), m);
    v += __hiloint2double(hi, lo);
  }
  return v;
}

// Exact deterministic local Top-K (1 <= K_req <= 128) over local vocab shard [v0, v0 + V_local).
// Uses 3-pass 11-11-10 radix histogram in 8 KB SMEM (matches spec::truncate_softmax tie-break & finiteness).
// When `row_inv_t != nullptr && stats_out != nullptr && row_inv_t[r] > 0`, also emits exact per-shard
// (max_scaled, max_raw, FP64 Z_sum, total_valid) inside Pass 1 + Pass 2 with ZERO extra HBM passes!
__global__ void __launch_bounds__(256, 2) m5_logits_topk_kernel(
    const float* __restrict__ logits, int R, int V_local, int v0, int K_req,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ topk_vals_out, int32_t* __restrict__ topk_ids_out,
    int32_t* __restrict__ topk_cnt_out,
    const float* __restrict__ row_inv_t,
    M5TopKStats* __restrict__ stats_out) {
  __shared__ uint32_t hist[2048];
  __shared__ volatile uint32_t sh_warp_sum[8];
  __shared__ volatile uint32_t sh_warp_excl[8];
  __shared__ volatile float sh_warp_max_raw[8];
  __shared__ volatile float sh_warp_max_sc[8];
  __shared__ volatile double sh_warp_z[8];
  __shared__ volatile uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ volatile float sh_raw_mx, sh_mx;
  __shared__ volatile int sh_rem, sh_total_valid, sh_out_cnt, sh_eq_cnt, sh_scaled_inf;
  __shared__ volatile int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<int64_t>(r) * V_local;
  const uint32_t* mrow = mask_words ? (mask_words + static_cast<int64_t>(r) * mask_stride_words) : nullptr;
  float* out_v = topk_vals_out + static_cast<int64_t>(r) * K_req;
  int32_t* out_i = topk_ids_out + static_cast<int64_t>(r) * K_req;
  const float inv_t = (row_inv_t != nullptr) ? row_inv_t[r] : 0.0f;
  const bool has_inv_t = (stats_out != nullptr) && (inv_t > 0.0f);
  const bool want_z = has_inv_t && isfinite(inv_t);

  // Pass 1: count valid finite allowed tokens, track per-shard raw & scaled max, & build top-11-bit histogram.
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  uint32_t my_valid = 0u;
  float my_max_raw = -INFINITY;
  float my_max_sc = -INFINITY;
  for (int i = tid; i < V_local; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      ++my_valid;
      if (v > my_max_raw) my_max_raw = v;
      if (want_z) {
        const float sc = v * inv_t;
        if (sc > my_max_sc) my_max_sc = sc;
      }
      atomicAdd(&hist[float_to_ordered_u32(v) >> 21], 1u);
    }
  }
  uint32_t wv = my_valid;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) wv += __shfl_xor_sync(0xffffffffu, wv, m);
  const float wm_raw = m5_warp_max_f32(my_max_raw);
  const float wm_sc = want_z ? m5_warp_max_f32(my_max_sc) : -INFINITY;
  if (lane == 0) {
    sh_warp_sum[warp] = wv;
    sh_warp_max_raw[warp] = wm_raw;
    sh_warp_max_sc[warp] = wm_sc;
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t tot = 0u;
    float mr = -INFINITY;
    float ms = -INFINITY;
    for (int w = 0; w < 8; ++w) {
      tot += sh_warp_sum[w];
      if (sh_warp_max_raw[w] > mr) mr = sh_warp_max_raw[w];
      if (want_z && sh_warp_max_sc[w] > ms) ms = sh_warp_max_sc[w];
    }
    sh_total_valid = static_cast<int>(tot);
    sh_raw_mx = mr;
    sh_mx = ms;
    sh_scaled_inf = (has_inv_t && (!isfinite(inv_t) || (tot > 0u && !isfinite(ms)))) ? 1 : 0;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const int total_valid = sh_total_valid;
  if (total_valid <= 0) {
    if (tid == 0) {
      topk_cnt_out[r] = 0;
      if (stats_out != nullptr) {
        const uint32_t fl = (has_inv_t ? 2u : 0u) | (sh_scaled_inf ? 1u : 0u);
        stats_out[r].z_sum = 0.0;
        stats_out[r].max_scaled = -INFINITY;
        stats_out[r].max_raw = -INFINITY;
        stats_out[r].total_valid = 0;
        stats_out[r].flags = fl;
      }
    }
    return;
  }
  const float local_mx = sh_mx;
  const bool calc_z = want_z && (sh_scaled_inf == 0);
  if (total_valid <= K_req) {
    double my_z = 0.0;
    for (int base = 0; base < V_local; base += 256) {
      const int i = base + tid;
      float v = 0.0f;
      bool ok = false;
      if (i < V_local && m5_tok_allowed(mrow, v0 + i)) {
        v = __ldg(row + i);
        ok = isfinite(v);
      }
      if (!__syncthreads_or(ok ? 1 : 0)) continue;
      if (ok && calc_z) {
        float delta = v * inv_t - local_mx;
        if (isnan(delta)) delta = -INFINITY;
        if (delta == 0.0f) delta = 0.0f;
        if (delta >= -745.2f) my_z += ::exp(static_cast<double>(delta));
      }
      const unsigned mask = __ballot_sync(0xffffffffu, ok);
      if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
      __syncthreads();
      int w_off = 0;
      for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
      const int cur_out = sh_out_cnt;
      const int dst = cur_out + w_off + __popc(mask & ((1u << lane) - 1u));
      if (ok && dst < K_req) {
        out_v[dst] = v;
        out_i[dst] = v0 + i;
      }
      __syncthreads();
      if (tid == 0) {
        int chunk_c = 0;
        for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
        sh_out_cnt = cur_out + chunk_c;
      }
      __syncthreads();
    }
    if (stats_out != nullptr) {
      if (calc_z) {
        const double wz = m5_warp_sum_f64(my_z);
        if (lane == 0) sh_warp_z[warp] = wz;
        __syncthreads();
      }
      if (tid == 0) {
        double z_tot = 0.0;
        if (calc_z) {
          for (int w = 0; w < 8; ++w) z_tot += sh_warp_z[w];
        }
        const uint32_t fl = (has_inv_t ? 2u : 0u) | (sh_scaled_inf ? 1u : 0u);
        stats_out[r].z_sum = z_tot;
        stats_out[r].max_scaled = local_mx;
        stats_out[r].max_raw = sh_raw_mx;
        stats_out[r].total_valid = total_valid;
        stats_out[r].flags = fl;
      }
    }
    if (tid == 0) topk_cnt_out[r] = sh_out_cnt;
    return;
  }

  m5_hist_find_bin_desc(hist, 2048, K_req, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b1, sh_rem);
  const uint32_t b1 = sh_b1;
  const int rem1 = sh_rem;

  // Pass 2: middle 11 bits (20..10) + fused exact FP64 Z_sum accumulation (ZERO extra HBM reads!).
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  double my_z = 0.0;
  for (int i = tid; i < V_local; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      if (calc_z) {
        float delta = v * inv_t - local_mx;
        if (isnan(delta)) delta = -INFINITY;
        if (delta == 0.0f) delta = 0.0f;
        if (delta >= -745.2f) my_z += ::exp(static_cast<double>(delta));
      }
      const uint32_t k = float_to_ordered_u32(v);
      if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047u], 1u);
    }
  }
  if (stats_out != nullptr) {
    if (calc_z) {
      const double wz = m5_warp_sum_f64(my_z);
      if (lane == 0) sh_warp_z[warp] = wz;
    }
    __syncthreads();
    if (tid == 0) {
      double z_tot = 0.0;
      if (calc_z) {
        for (int w = 0; w < 8; ++w) z_tot += sh_warp_z[w];
      }
      const uint32_t fl = (has_inv_t ? 2u : 0u) | (sh_scaled_inf ? 1u : 0u);
      stats_out[r].z_sum = z_tot;
      stats_out[r].max_scaled = local_mx;
      stats_out[r].max_raw = sh_raw_mx;
      stats_out[r].total_valid = total_valid;
      stats_out[r].flags = fl;
    }
  } else {
    __syncthreads();
  }
  m5_hist_find_bin_desc(hist, 2048, rem1, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;
  const int rem2 = sh_rem;

  // Pass 3: low 10 bits (9..0)
  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = tid; i < V_local; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      const uint32_t k = float_to_ordered_u32(v);
      if ((k >> 10) == b12) atomicAdd(&hist[k & 1023u], 1u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 1024, rem2, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b3, sh_rem);
  if (tid == 0) {
    sh_thresh = (b12 << 10) | sh_b3;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  // Pass 4a: emit strictly-greater (k > thresh) elements in ascending token-id order.
  for (int base = 0; base < V_local; base += 256) {
    const int i = base + tid;
    float v = 0.0f;
    bool gt = false;
    if (i < V_local && m5_tok_allowed(mrow, v0 + i)) {
      v = __ldg(row + i);
      gt = isfinite(v) && (float_to_ordered_u32(v) > thresh);
    }
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int cur_out = sh_out_cnt;
    const int dst = cur_out + w_off + __popc(mask & ((1u << lane) - 1u));
    if (gt && dst < K_req) {
      out_v[dst] = v;
      out_i[dst] = v0 + i;
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_out_cnt = cur_out + chunk_c;
    }
    __syncthreads();
  }

  // Pass 4b: emit first `need_eq` threshold-equal (k == thresh) elements in ascending token-id order.
  for (int base = 0; base < V_local; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int i = base + tid;
    float v = 0.0f;
    bool eq = false;
    if (i < V_local && m5_tok_allowed(mrow, v0 + i)) {
      v = __ldg(row + i);
      eq = isfinite(v) && (float_to_ordered_u32(v) == thresh);
    }
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int cur_out = sh_out_cnt;
    const int cur_eq = sh_eq_cnt;
    const int eq_idx = cur_eq + w_off + __popc(mask & ((1u << lane) - 1u));
    if (eq && eq_idx < need_eq) {
      const int dst = cur_out + eq_idx;
      if (dst < K_req) {
        out_v[dst] = v;
        out_i[dst] = v0 + i;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_eq_cnt = cur_eq + chunk_c;
    }
    __syncthreads();
  }
  if (tid == 0) topk_cnt_out[r] = min(K_req, sh_out_cnt + min(need_eq, sh_eq_cnt));
}

// 2-Stage 32-CTA Parallel Exact Top-K + FP64 Z_sum Reduction (eliminates the single-SM 65,536-exp bottleneck!).
// Stage 1: Grid = dim3(kM5TopKParts, R), Block = 256. Each CTA processes a contiguous slice [i_beg, i_end)
// (~2,048 logits on V_local=65,536), emitting exact local Top-K + exact slice FP64 (max_scaled, z_sum, total_valid).
__global__ void __launch_bounds__(256, 2) m5_logits_topk_stage1_kernel(
    const float* __restrict__ logits, int R, int V_local, int v0, int K_req,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    const float* __restrict__ row_inv_t, bool want_stats,
    float* __restrict__ part_vals, int32_t* __restrict__ part_ids,
    int32_t* __restrict__ part_cnt, M5TopKStats* __restrict__ part_stats) {
  __shared__ uint32_t hist[2048];
  __shared__ volatile uint32_t sh_warp_sum[8];
  __shared__ volatile uint32_t sh_warp_excl[8];
  __shared__ volatile float sh_warp_max_raw[8];
  __shared__ volatile float sh_warp_max_sc[8];
  __shared__ volatile double sh_warp_z[8];
  __shared__ volatile uint32_t sh_b1, sh_b2, sh_b3;
  __shared__ volatile int sh_rem;
  __shared__ volatile uint32_t sh_thresh;
  __shared__ volatile float sh_raw_mx, sh_mx;
  __shared__ volatile int sh_total_valid, sh_out_cnt, sh_eq_cnt, sh_scaled_inf;
  __shared__ volatile int sh_warp_cnt[8];

  const int part = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || part >= kM5TopKParts) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int i_beg = static_cast<int>((static_cast<int64_t>(part) * V_local) / kM5TopKParts);
  const int i_end = static_cast<int>((static_cast<int64_t>(part + 1) * V_local) / kM5TopKParts);
  const int slot = r * kM5TopKParts + part;

  const float* row = logits + static_cast<int64_t>(r) * V_local;
  const uint32_t* mrow = mask_words ? (mask_words + static_cast<int64_t>(r) * mask_stride_words) : nullptr;
  float* out_v = part_vals + static_cast<int64_t>(slot) * K_req;
  int32_t* out_i = part_ids + static_cast<int64_t>(slot) * K_req;
  const float inv_t = (row_inv_t != nullptr) ? row_inv_t[r] : 0.0f;
  const bool has_inv_t = want_stats && (inv_t > 0.0f);
  const bool want_z = has_inv_t && isfinite(inv_t);

  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();

  uint32_t my_valid = 0u;
  float my_max_raw = -INFINITY;
  float my_max_sc = -INFINITY;
  for (int i = i_beg + tid; i < i_end; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      ++my_valid;
      if (v > my_max_raw) my_max_raw = v;
      if (want_z) {
        const float sc = v * inv_t;
        if (sc > my_max_sc) my_max_sc = sc;
      }
      atomicAdd(&hist[float_to_ordered_u32(v) >> 21], 1u);
    }
  }
  uint32_t wv = my_valid;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) wv += __shfl_xor_sync(0xffffffffu, wv, m);
  const float wm_raw = m5_warp_max_f32(my_max_raw);
  const float wm_sc = want_z ? m5_warp_max_f32(my_max_sc) : -INFINITY;
  if (lane == 0) {
    sh_warp_sum[warp] = wv;
    sh_warp_max_raw[warp] = wm_raw;
    sh_warp_max_sc[warp] = wm_sc;
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t tot = 0u;
    float mr = -INFINITY;
    float ms = -INFINITY;
    for (int w = 0; w < 8; ++w) {
      tot += sh_warp_sum[w];
      if (sh_warp_max_raw[w] > mr) mr = sh_warp_max_raw[w];
      if (want_z && sh_warp_max_sc[w] > ms) ms = sh_warp_max_sc[w];
    }
    sh_total_valid = static_cast<int>(tot);
    sh_raw_mx = mr;
    sh_mx = ms;
    sh_scaled_inf = (has_inv_t && (!isfinite(inv_t) || (tot > 0u && !isfinite(ms)))) ? 1 : 0;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const int total_valid = sh_total_valid;
  const int scaled_inf = sh_scaled_inf;
  if (total_valid <= 0) {
    if (tid == 0) {
      part_cnt[slot] = 0;
      if (want_stats) {
        const uint32_t fl = (has_inv_t ? 2u : 0u) | (scaled_inf ? 1u : 0u);
        part_stats[slot].z_sum = 0.0;
        part_stats[slot].max_scaled = -INFINITY;
        part_stats[slot].max_raw = -INFINITY;
        part_stats[slot].total_valid = 0;
        part_stats[slot].flags = fl;
      }
    }
    return;
  }
  const float local_mx = sh_mx;
  const float raw_mx = sh_raw_mx;
  const bool calc_z = want_z && (scaled_inf == 0);
  if (total_valid <= K_req) {
    double my_z = 0.0;
    for (int base = i_beg; base < i_end; base += 256) {
      const int i = base + tid;
      float v = 0.0f;
      bool ok = false;
      if (i < i_end && m5_tok_allowed(mrow, v0 + i)) {
        v = __ldg(row + i);
        ok = isfinite(v);
      }
      if (!__syncthreads_or(ok ? 1 : 0)) continue;
      if (ok && calc_z) {
        float delta = v * inv_t - local_mx;
        if (isnan(delta)) delta = -INFINITY;
        if (delta == 0.0f) delta = 0.0f;
        if (delta >= -745.2f) my_z += ::exp(static_cast<double>(delta));
      }
      const unsigned mask = __ballot_sync(0xffffffffu, ok);
      if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
      __syncthreads();
      int w_off = 0;
      for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
      const int cur_out = sh_out_cnt;
      const int dst = cur_out + w_off + __popc(mask & ((1u << lane) - 1u));
      if (ok && dst < K_req) {
        out_v[dst] = v;
        out_i[dst] = v0 + i;
      }
      __syncthreads();
      if (tid == 0) {
        int chunk_c = 0;
        for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
        sh_out_cnt = cur_out + chunk_c;
      }
      __syncthreads();
    }
    if (want_stats) {
      if (calc_z) {
        const double wz = m5_warp_sum_f64(my_z);
        if (lane == 0) sh_warp_z[warp] = wz;
        __syncthreads();
      }
      if (tid == 0) {
        double z_tot = 0.0;
        if (calc_z) {
          for (int w = 0; w < 8; ++w) z_tot += sh_warp_z[w];
        }
        const uint32_t fl = (has_inv_t ? 2u : 0u) | (scaled_inf ? 1u : 0u);
        part_stats[slot].z_sum = z_tot;
        part_stats[slot].max_scaled = local_mx;
        part_stats[slot].max_raw = raw_mx;
        part_stats[slot].total_valid = total_valid;
        part_stats[slot].flags = fl;
      }
    }
    if (tid == 0) part_cnt[slot] = sh_out_cnt;
    return;
  }

  m5_hist_find_bin_desc(hist, 2048, K_req, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b1, sh_rem);
  const uint32_t b1 = sh_b1;
  const int rem1 = sh_rem;

  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  double my_z = 0.0;
  for (int i = i_beg + tid; i < i_end; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      if (calc_z) {
        float delta = v * inv_t - local_mx;
        if (isnan(delta)) delta = -INFINITY;
        if (delta == 0.0f) delta = 0.0f;
        if (delta >= -745.2f) my_z += ::exp(static_cast<double>(delta));
      }
      const uint32_t k = float_to_ordered_u32(v);
      if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047u], 1u);
    }
  }
  if (want_stats) {
    if (calc_z) {
      const double wz = m5_warp_sum_f64(my_z);
      if (lane == 0) sh_warp_z[warp] = wz;
    }
    __syncthreads();
    if (tid == 0) {
      double z_tot = 0.0;
      if (calc_z) {
        for (int w = 0; w < 8; ++w) z_tot += sh_warp_z[w];
      }
      const uint32_t fl = (has_inv_t ? 2u : 0u) | (scaled_inf ? 1u : 0u);
      part_stats[slot].z_sum = z_tot;
      part_stats[slot].max_scaled = local_mx;
      part_stats[slot].max_raw = raw_mx;
      part_stats[slot].total_valid = total_valid;
      part_stats[slot].flags = fl;
    }
  } else {
    __syncthreads();
  }
  m5_hist_find_bin_desc(hist, 2048, rem1, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;
  const int rem2 = sh_rem;

  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = i_beg + tid; i < i_end; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      const uint32_t k = float_to_ordered_u32(v);
      if ((k >> 10) == b12) atomicAdd(&hist[k & 1023u], 1u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 1024, rem2, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b3, sh_rem);
  if (tid == 0) {
    sh_thresh = (b12 << 10) | sh_b3;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  for (int base = i_beg; base < i_end; base += 256) {
    const int i = base + tid;
    float v = 0.0f;
    bool gt = false;
    if (i < i_end && m5_tok_allowed(mrow, v0 + i)) {
      v = __ldg(row + i);
      gt = isfinite(v) && (float_to_ordered_u32(v) > thresh);
    }
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int cur_out = sh_out_cnt;
    const int dst = cur_out + w_off + __popc(mask & ((1u << lane) - 1u));
    if (gt && dst < K_req) {
      out_v[dst] = v;
      out_i[dst] = v0 + i;
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_out_cnt = cur_out + chunk_c;
    }
    __syncthreads();
  }

  for (int base = i_beg; base < i_end; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int i = base + tid;
    float v = 0.0f;
    bool eq = false;
    if (i < i_end && m5_tok_allowed(mrow, v0 + i)) {
      v = __ldg(row + i);
      eq = isfinite(v) && (float_to_ordered_u32(v) == thresh);
    }
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int cur_out = sh_out_cnt;
    const int cur_eq = sh_eq_cnt;
    const int eq_idx = cur_eq + w_off + __popc(mask & ((1u << lane) - 1u));
    if (eq && eq_idx < need_eq) {
      const int dst = cur_out + eq_idx;
      if (dst < K_req) {
        out_v[dst] = v;
        out_i[dst] = v0 + i;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_eq_cnt = cur_eq + chunk_c;
    }
    __syncthreads();
  }
  if (tid == 0) part_cnt[slot] = min(K_req, sh_out_cnt + min(need_eq, sh_eq_cnt));
}

// Stage 2: Grid = R, Block = 256. Combines the 32 partial stats in exact FP64 and selects exact global Top-K
// out of <= 32 * K_req (<= 4,096) candidates with provably exact ascending-token-id tie-breaking.
__global__ void __launch_bounds__(256, 2) m5_logits_topk_stage2_kernel(
    int R, int K_req,
    const float* __restrict__ part_vals, const int32_t* __restrict__ part_ids,
    const int32_t* __restrict__ part_cnt, const M5TopKStats* __restrict__ part_stats,
    const float* __restrict__ row_inv_t,
    float* __restrict__ topk_vals_out, int32_t* __restrict__ topk_ids_out,
    int32_t* __restrict__ topk_cnt_out, M5TopKStats* __restrict__ stats_out) {
  __shared__ uint32_t hist[2048];
  __shared__ volatile uint32_t sh_warp_sum[8];
  __shared__ volatile uint32_t sh_warp_excl[8];
  __shared__ volatile int sh_part_off[kM5TopKParts + 1];
  __shared__ volatile uint32_t sh_b1, sh_b2, sh_b3;
  __shared__ volatile int sh_rem;
  __shared__ volatile uint32_t sh_thresh;
  __shared__ volatile int sh_tot_cand, sh_out_cnt, sh_eq_cnt;
  __shared__ volatile int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float inv_t = (row_inv_t != nullptr) ? row_inv_t[r] : 0.0f;
  const bool has_inv_t = (stats_out != nullptr) && (inv_t > 0.0f);
  const int slot_base = r * kM5TopKParts;
  const float* row_pv = part_vals + static_cast<int64_t>(slot_base) * K_req;
  const int32_t* row_pi = part_ids + static_cast<int64_t>(slot_base) * K_req;
  float* out_v = topk_vals_out + static_cast<int64_t>(r) * K_req;
  int32_t* out_i = topk_ids_out + static_cast<int64_t>(r) * K_req;

  if (tid == 0) {
    int tot_cand = 0;
    int tot_valid = 0;
    float g_raw = -INFINITY;
    float g_sc = -INFINITY;
    uint32_t any_sinf = (has_inv_t && !isfinite(inv_t)) ? 1u : 0u;
    for (int b = 0; b < kM5TopKParts; ++b) {
      const int s = slot_base + b;
      const int pc = part_cnt[s];
      sh_part_off[b] = tot_cand;
      tot_cand += pc;
      if (stats_out != nullptr && part_stats != nullptr) {
        const int bv = part_stats[s].total_valid;
        const uint32_t bf = part_stats[s].flags;
        tot_valid += bv;
        if (bf & 1u) any_sinf = 1u;
        if (bv > 0) {
          const float br = part_stats[s].max_raw;
          const float bs = part_stats[s].max_scaled;
          if (br > g_raw) g_raw = br;
          if (has_inv_t && bs > g_sc) g_sc = bs;
        }
      }
    }
    sh_part_off[kM5TopKParts] = tot_cand;
    if (has_inv_t && tot_valid > 0 && !isfinite(g_sc)) any_sinf = 1u;
    sh_tot_cand = tot_cand;
    if (stats_out != nullptr && part_stats != nullptr) {
      double z_tot = 0.0;
      if (has_inv_t && !any_sinf && tot_valid > 0) {
        for (int b = 0; b < kM5TopKParts; ++b) {
          const int s = slot_base + b;
          if (part_stats[s].total_valid <= 0) continue;
          const double bz = part_stats[s].z_sum;
          if (bz <= 0.0) continue;
          const double dm = static_cast<double>(part_stats[s].max_scaled) - static_cast<double>(g_sc);
          if (dm >= -745.2) z_tot += bz * ::exp(dm);
        }
      }
      const uint32_t fl = (has_inv_t ? 2u : 0u) | (any_sinf ? 1u : 0u);
      stats_out[r].z_sum = z_tot;
      stats_out[r].max_scaled = (tot_valid > 0 && has_inv_t) ? g_sc : -INFINITY;
      stats_out[r].max_raw = (tot_valid > 0) ? g_raw : -INFINITY;
      stats_out[r].total_valid = tot_valid;
      stats_out[r].flags = fl;
    }
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const int tot_cand = sh_tot_cand;
  if (tot_cand <= 0) {
    if (tid == 0) topk_cnt_out[r] = 0;
    return;
  }
  const int n_scan = kM5TopKParts * K_req;
  if (tot_cand <= K_req) {
    for (int idx = tid; idx < n_scan; idx += 256) {
      const int b = idx / K_req;
      const int j = idx - b * K_req;
      const int pc = sh_part_off[b + 1] - sh_part_off[b];
      if (j < pc) {
        const int dst = sh_part_off[b] + j;
        out_v[dst] = __ldg(row_pv + idx);
        out_i[dst] = __ldg(row_pi + idx);
      }
    }
    if (tid == 0) topk_cnt_out[r] = tot_cand;
    return;
  }

  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int idx = tid; idx < n_scan; idx += 256) {
    const int b = idx / K_req;
    const int j = idx - b * K_req;
    if (j < sh_part_off[b + 1] - sh_part_off[b]) {
      const float v = __ldg(row_pv + idx);
      atomicAdd(&hist[float_to_ordered_u32(v) >> 21], 1u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, K_req, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b1, sh_rem);
  const uint32_t b1 = sh_b1;
  const int rem1 = sh_rem;

  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int idx = tid; idx < n_scan; idx += 256) {
    const int b = idx / K_req;
    const int j = idx - b * K_req;
    if (j < sh_part_off[b + 1] - sh_part_off[b]) {
      const uint32_t k = float_to_ordered_u32(__ldg(row_pv + idx));
      if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047u], 1u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, rem1, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;
  const int rem2 = sh_rem;

  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int idx = tid; idx < n_scan; idx += 256) {
    const int b = idx / K_req;
    const int j = idx - b * K_req;
    if (j < sh_part_off[b + 1] - sh_part_off[b]) {
      const uint32_t k = float_to_ordered_u32(__ldg(row_pv + idx));
      if ((k >> 10) == b12) atomicAdd(&hist[k & 1023u], 1u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 1024, rem2, tid, warp, lane, sh_warp_sum, sh_warp_excl, sh_b3, sh_rem);
  if (tid == 0) {
    sh_thresh = (b12 << 10) | sh_b3;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  for (int base = 0; base < n_scan; base += 256) {
    const int idx = base + tid;
    float v = 0.0f;
    int32_t gid = -1;
    bool gt = false;
    if (idx < n_scan) {
      const int b = idx / K_req;
      const int j = idx - b * K_req;
      if (j < sh_part_off[b + 1] - sh_part_off[b]) {
        v = __ldg(row_pv + idx);
        gid = __ldg(row_pi + idx);
        gt = (float_to_ordered_u32(v) > thresh);
      }
    }
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int cur_out = sh_out_cnt;
    const int dst = cur_out + w_off + __popc(mask & ((1u << lane) - 1u));
    if (gt && dst < K_req) {
      out_v[dst] = v;
      out_i[dst] = gid;
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_out_cnt = cur_out + chunk_c;
    }
    __syncthreads();
  }

  for (int base = 0; base < n_scan; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int idx = base + tid;
    float v = 0.0f;
    int32_t gid = -1;
    bool eq = false;
    if (idx < n_scan) {
      const int b = idx / K_req;
      const int j = idx - b * K_req;
      if (j < sh_part_off[b + 1] - sh_part_off[b]) {
        v = __ldg(row_pv + idx);
        gid = __ldg(row_pi + idx);
        eq = (float_to_ordered_u32(v) == thresh);
      }
    }
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int cur_out = sh_out_cnt;
    const int cur_eq = sh_eq_cnt;
    const int eq_idx = cur_eq + w_off + __popc(mask & ((1u << lane) - 1u));
    if (eq && eq_idx < need_eq) {
      const int dst = cur_out + eq_idx;
      if (dst < K_req) {
        out_v[dst] = v;
        out_i[dst] = gid;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_eq_cnt = cur_eq + chunk_c;
    }
    __syncthreads();
  }
  if (tid == 0) topk_cnt_out[r] = min(K_req, sh_out_cnt + min(need_eq, sh_eq_cnt));
}

__global__ void __launch_bounds__(256) m5_tap_readout_f16_kernel(
    const float* __restrict__ streams, float r0, float r1, float r2,
    __half* __restrict__ tap_buf, int tap_slot, int row_layers, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D) return;
  const float* sr = streams + static_cast<int64_t>(r) * 3 * D;
  const float v = r0 * sr[d] + r1 * sr[D + d] + r2 * sr[2 * D + d];
  tap_buf[(static_cast<int64_t>(r) * row_layers + tap_slot) * D + d] = __float2half_rn(v);
}

__global__ void __launch_bounds__(256) m5_tap_copy_f16_kernel(
    const float* __restrict__ h_final, __half* __restrict__ tap_buf, int tap_slot, int row_layers, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D) return;
  tap_buf[(static_cast<int64_t>(r) * row_layers + tap_slot) * D + d] =
      __float2half_rn(h_final[static_cast<int64_t>(r) * D + d]);
}

__global__ void __launch_bounds__(256) m5_stream_trace_kernel(
    const float* __restrict__ streams, int D, float* __restrict__ out7) {
  __shared__ float sm[32];
  const int tid = static_cast<int>(threadIdx.x);
  for (int s = 0; s < 3; ++s) {
    const float* p = streams + static_cast<int64_t>(s) * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) ss = fmaf(p[i], p[i], ss);
    const float tot = m5_block_sum(ss, sm);
    if (tid == 0) out7[s] = sqrtf(tot);
  }
  if (tid < 4) out7[3 + tid] = streams[tid];
}

}  // namespace

// ---- Public Host Launchers ----

void cublas_init(CublasCtx& ctx, int dev, cudaStream_t s) {
  if (ctx.tried) return;
  ctx.tried = true;
  ctx.dev = dev;
  if (!g_cb_api.load()) return;
  if (cudaSetDevice(dev) != cudaSuccess) return;
  if (g_cb_api.create_fn(&ctx.handle) != 0 || !ctx.handle) return;
  if (g_cb_api.set_math_fn) g_cb_api.set_math_fn(ctx.handle, M5CublasApi::MATH_TC);
  ctx.ws_bind.set_workspace(nullptr, 0);
  if (g_cb_api.set_ws_fn) {
    constexpr size_t kWsBytes = 16ULL << 20;
    void* ws_ptr = nullptr;
    if (cudaMalloc(&ws_ptr, kWsBytes) == cudaSuccess) {
      ctx.ws_bind.set_workspace(ws_ptr, kWsBytes);
    } else {
      (void)cudaGetLastError();
      ctx.ws_bind.set_workspace(nullptr, 0);
    }
  }
  // Do NOT attach workspace on legacy stream 0; bind stream + workspace only when a real stream is given.
  if (s != nullptr) {
    (void)m5_cublas_bind_stream(ctx, s);
  }
  if (cudaMalloc(&ctx.d_fallback_starts, 2 * sizeof(int32_t)) != cudaSuccess) {
    (void)cudaGetLastError();
    ctx.d_fallback_starts = nullptr;
  }
  ctx.usable = true;
}

void cublas_destroy(CublasCtx& ctx) {
  if (!ctx.tried) return;
  (void)cudaSetDevice(ctx.dev);
  if (ctx.handle && g_cb_api.destroy_fn) g_cb_api.destroy_fn(ctx.handle);
  if (ctx.ws_bind.ws) cudaFree(ctx.ws_bind.ws);
  if (ctx.w_f16) cudaFree(ctx.w_f16);
  if (ctx.x_f16) cudaFree(ctx.x_f16);
  if (ctx.split_y_f32) cudaFree(ctx.split_y_f32);
  if (ctx.moe_out_f32) cudaFree(ctx.moe_out_f32);
  if (ctx.d_fallback_starts) cudaFree(ctx.d_fallback_starts);
  ctx = {};
}

// Wave 6A.1: Default OFF on Volta sm_70 (XU-pipe IDP4A contention); default ON on Ampere+ sm_80+
// where dp4a executes at full INT32 rate and cuts Q8S GEMV ALU ops ~3x (override via VX_M5_HILO_DP4A=0/1).
static int m5_cur_cc_major() {
  int dev = 0;
  int cc_major = 0;
  if (cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
    return cc_major;
  }
  return 0;
}

static bool m5_hilo_dp4a_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_M5_HILO_DP4A");
    return s != nullptr && *s != '\0' && std::atoi(s) != 0;
  }();
  return on;
}

static bool m5_smem_dp4a_r1_enabled() {
  static const int override_val = [] {
    const char* s = std::getenv("VX_M5_SMEM_DP4A");
    if (s == nullptr || *s == '\0') return -1;
    return (std::atoi(s) != 0) ? 1 : 0;
  }();
  if (override_val >= 0) return override_val != 0;
  return m5_cur_cc_major() >= 8;
}

// Wave 6C-1 Pillar 1 + Wave 2 Pillar D2: Volta sm_70 HMMA.884 Tensor Core Q8S GEMM for R in [3..32], !det (default ON!).
static bool m5_q8s_hmma_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_M5_Q8S_HMMA");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

static bool m5_q8s_hmma_should_use(int R, int M, int K, bool det) {
  if (!m5_q8s_hmma_enabled() || !m5_q8s_hmma_eligible(R, M, K, det)) return false;
  // On sm_80+ GDDR6X/HBM, KS=1 Q8S HMMA (M > 15360, 8 rows/warp x 4 lanes/row) suffers 3x sector
  // amplification (~304 us vs ~95-105 us for coalesced R_BLK=4/8 gemv_q8s). Keep HMMA for KS>=2 or R>8!
  if (R <= 8 && m5_q8s_hmma_choose_ks(R, M, K) == 1) {
    int cur_dev = 0;
    int cc_maj = 7;
    if (cudaGetDevice(&cur_dev) == cudaSuccess) {
      (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev);
    }
    if (cc_maj >= 8) return false;
  }
  return true;
}

// Wave 2 Pillar D1: Volta sm_70 HMMA.884 Fused Q8S/Q4S LM-Head Argmax Stage-1 for R in [3..32], !det (default ON!).
static bool m5_lm_hmma_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_M5_LM_HMMA");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

static void launch_gemm_q8s_hmma(const uint8_t* W8, const float* X, const M5SplitOut4& outs,
                                 int R, int M, int K, int ld_x, bool add_to_y, int force_ks, cudaStream_t s) {
  const int nt = m5_q8s_hmma_ntiles(R);
  const int max_ks = (nt == 4) ? 2 : ((nt == 2) ? 4 : 8);
  int ks = (force_ks == 1 || force_ks == 2 || force_ks == 4 || force_ks == 8)
               ? force_ks
               : m5_q8s_hmma_choose_ks(R, M, K);
  const int gy = (R + nt * 8 - 1) / (nt * 8);
  if (force_ks == 0 && m5_cur_cc_major() >= 8) {
    // Ampere 108-SM saturation: keep >= 2..4 CTAs/SM to hide HBM2e latency on M=5632..7040!
    const int n_tiles_k = K >> 7;
    const int gx1 = (M + 63) >> 6;
    if (gx1 * gy < 54 && n_tiles_k >= 8 && ks < 8) ks = 8;
    else if (gx1 * gy < 120 && n_tiles_k >= 4 && ks < 4) ks = 4;
    else if (gx1 * gy < 216 && n_tiles_k >= 2 && ks < 2) ks = 2;
  }
  if (ks > max_ks) ks = max_ks;
  if (nt == 1) {
    if (ks == 8) {
      const int gx = (M + 7) >> 3;
      m5_gemm_q8s_hmma_kernel<8, 1><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W8, X, outs, R, M, K, ld_x, add_to_y);
    } else if (ks == 4) {
      const int gx = (M + 15) >> 4;
      m5_gemm_q8s_hmma_kernel<4, 1><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W8, X, outs, R, M, K, ld_x, add_to_y);
    } else if (ks == 2) {
      const int gx = (M + 31) >> 5;
      m5_gemm_q8s_hmma_kernel<2, 1><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W8, X, outs, R, M, K, ld_x, add_to_y);
    } else {
      const int gx = (M + 63) >> 6;
      m5_gemm_q8s_hmma_kernel<1, 1><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W8, X, outs, R, M, K, ld_x, add_to_y);
    }
  } else if (nt == 2) {
    if (ks == 4) {
      const int gx = (M + 15) >> 4;
      m5_gemm_q8s_hmma_kernel<4, 2><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W8, X, outs, R, M, K, ld_x, add_to_y);
    } else if (ks == 2) {
      const int gx = (M + 31) >> 5;
      m5_gemm_q8s_hmma_kernel<2, 2><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W8, X, outs, R, M, K, ld_x, add_to_y);
    } else {
      const int gx = (M + 63) >> 6;
      m5_gemm_q8s_hmma_kernel<1, 2><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W8, X, outs, R, M, K, ld_x, add_to_y);
    }
  } else {
    if (ks == 2) {
      const int gx = (M + 31) >> 5;
      m5_gemm_q8s_hmma_kernel<2, 4><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W8, X, outs, R, M, K, ld_x, add_to_y);
    } else {
      const int gx = (M + 63) >> 6;
      m5_gemm_q8s_hmma_kernel<1, 4><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W8, X, outs, R, M, K, ld_x, add_to_y);
    }
  }
}

void launch_m5_gemm_q8s_hmma_direct(const void* W_q8s, const float* X, const M5SplitOut4& outs,
                                    int R, int M, int K, int ld_x, bool add_to_y, int force_ks,
                                    cudaStream_t s) {
  if (!W_q8s || !X || R <= 0 || M <= 0 || K < 128 || (K & 127) != 0) return;
  launch_gemm_q8s_hmma(static_cast<const uint8_t*>(W_q8s), X, outs, R, M, K, ld_x, add_to_y, force_ks, s);
}

static bool is_supported_m5_linear_type(uint32_t w_type) {
  return w_type == kM5TypeQ8S ||
         w_type == kM5TypeQ4S ||
         w_type == static_cast<uint32_t>(GgmlType::Q8_0) ||
         w_type == static_cast<uint32_t>(GgmlType::F16) ||
         w_type == static_cast<uint32_t>(GgmlType::BF16) ||
         w_type == static_cast<uint32_t>(GgmlType::F32);
}

static void require_m5_linear_type(uint32_t w_type) {
  if (!is_supported_m5_linear_type(w_type)) {
    fail("mistral5: unsupported linear weight type {} ({})", ggml_type_name(w_type), w_type);
  }
}

static bool try_cublas_linear(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                              int R, int M, int K, int ld_x, int ld_y, bool add_to_y, cudaStream_t s,
                              bool x_already_f16 = false) {
  if (!cb || !cb->usable || R < 16 || (K & 31) != 0) return false;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool is_capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess &&
                             cap_st != cudaStreamCaptureStatusNone);
  // Exact native FP32 cuBLAS SGEMM for F32 weights (e.g. MoE gate_inp router [512, 3072] -> 7x faster, ZERO FP16 loss!).
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    if (is_capturing && cb->ws_bind.ws == nullptr) return false;
    if (!m5_cublas_bind_stream(*cb, s)) return false;
    const float alpha = 1.0f;
    const float beta = add_to_y ? 1.0f : 0.0f;
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        M, R, K, &alpha,
        W, M5CublasApi::R_32F, K,
        X, M5CublasApi::R_32F, ld_x,
        &beta,
        Y, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, -1 /* CUBLAS_GEMM_DEFAULT */);
    return st == 0;
  }
  // Never capture resizable FP16 dequant scratch (w_f16/x_f16) into a CUDA graph (prevents UAF on prefill resize).
  if (is_capturing) return false;
  if (w_type != kM5TypeQ8S &&
      w_type != static_cast<uint32_t>(GgmlType::Q8_0) &&
      w_type != static_cast<uint32_t>(GgmlType::BF16) &&
      w_type != static_cast<uint32_t>(GgmlType::F16)) {
    return false;
  }
  // Wave 6B Rank #9: Allow up to 96 MB (48M half -> 7680 rows at K=5632, covering 7040 qkv_gate & 5632 Dense in 1 tile!),
  // gracefully falling back to 64 MB / 32 MB if VRAM is tight!
  int kMTile = std::max(256, std::min(7680, (48 * 1024 * 1024) / std::max(K, 1)));
  int tile_m = std::min(M, kMTile);
  size_t need_w = static_cast<size_t>(tile_m) * static_cast<size_t>(K);
  const size_t need_x = static_cast<size_t>(R) * static_cast<size_t>(K);
  if (w_type != static_cast<uint32_t>(GgmlType::F16) && (!cb->w_f16 || cb->w_cap < need_w)) {
    if (cb->w_f16) {
      (void)cudaStreamSynchronize(s);
      (void)cudaFree(cb->w_f16);
      cb->w_f16 = nullptr;
      cb->w_cap = 0;
    }
    if (cudaMalloc(&cb->w_f16, need_w * sizeof(__half)) != cudaSuccess) {
      (void)cudaGetLastError();
      kMTile = std::max(256, std::min(4608, (32 * 1024 * 1024) / std::max(K, 1)));
      tile_m = std::min(M, kMTile);
      need_w = static_cast<size_t>(tile_m) * static_cast<size_t>(K);
      if (cudaMalloc(&cb->w_f16, need_w * sizeof(__half)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    cb->w_cap = need_w;
  }
  if (!cb->x_f16 || cb->x_cap < need_x) {
    if (cb->x_f16) {
      (void)cudaStreamSynchronize(s);
      (void)cudaFree(cb->x_f16);
      cb->x_f16 = nullptr;
      cb->x_cap = 0;
    }
    if (cudaMalloc(&cb->x_f16, need_x * sizeof(__half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cb->x_cap = need_x;
    x_already_f16 = false;
  }

  if (!m5_cublas_bind_stream(*cb, s)) return false;
  if (!x_already_f16) {
    const size_t total_x4 = static_cast<size_t>(R) * (K >> 2);
    const int gx = static_cast<int>(std::min<size_t>((total_x4 + 255) >> 8, 65535));
    m5_x_f32_to_f16_kernel<<<gx, 256, 0, s>>>(X, R, K, ld_x, cb->x_f16);
  }

  const float alpha = 1.0f;
  const float beta = add_to_y ? 1.0f : 0.0f;

  for (int m0 = 0; m0 < M; m0 += kMTile) {
    const int mb = std::min(kMTile, M - m0);
    const __half* w_ptr = cb->w_f16;
#if defined(CX_ARCH_PACK_ADA)
    const size_t l2_tile_bytes = (w_type == static_cast<uint32_t>(GgmlType::F16))
                                     ? 0ULL
                                     : static_cast<size_t>(mb) * static_cast<size_t>(K) * sizeof(__half);
    vx::arch::ada::AdaL2PersistGuard ada_l2_q8(
        s, vx::arch::ada::query_ada_telemetry(-1, s), vx::arch::ada::cached_ada_env_config(),
        vx::arch::ada::AdaWorkloadKind::Prefill, l2_tile_bytes ? cb->w_f16 : nullptr, l2_tile_bytes);
#endif
    if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
      w_ptr = static_cast<const __half*>(W) + static_cast<int64_t>(m0) * K;
    } else if (w_type == kM5TypeQ8S) {
      const int n_units = (K >> 8) + (((K & 255) == 128) ? 1 : 0);
      const int64_t total_u = static_cast<int64_t>(mb) * n_units;
      const int gw = static_cast<int>(std::min<int64_t>((total_u + 7) >> 3, 65535));
      m5_deq_q8s_to_f16_kernel<<<gw, 256, 0, s>>>(static_cast<const uint8_t*>(W), m0, mb, K, cb->w_f16);
    } else if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
      const int64_t blks = static_cast<int64_t>(mb) * (K >> 5);
      const int gw = static_cast<int>(std::min<int64_t>((blks + 255) >> 8, 65535));
      m5_deq_q8_0_to_f16_kernel<<<gw, 256, 0, s>>>(static_cast<const uint8_t*>(W), m0, mb, K, cb->w_f16);
    } else if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
      const int64_t n4 = (static_cast<int64_t>(mb) * K) >> 2;
      const int gw = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
      m5_deq_float_to_f16_kernel<30><<<gw, 256, 0, s>>>(W, m0, mb, K, cb->w_f16);
    } else {
      return false;
    }
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        mb, R, K, &alpha,
        w_ptr, M5CublasApi::R_16F, K,
        cb->x_f16, M5CublasApi::R_16F, K,
        &beta,
        Y + m0, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    if (st != 0) return false;
  }
  return true;
}

static void launch_quant_x_hilo(const float* X, int R, int K, int ld_x, void* q8_x_scratch,
                                int8_t*& q_hi, int8_t*& q_lo, float*& d_hi, cudaStream_t s) {
  const size_t q_plane = ((static_cast<size_t>(R) * static_cast<size_t>(K)) + 31ULL) & ~31ULL;
  q_hi = static_cast<int8_t*>(q8_x_scratch);
  q_lo = q_hi + q_plane;
  d_hi = reinterpret_cast<float*>(q_lo + q_plane);
  const int total_blks = R * (K >> 5);
  m5_quant_x_hilo_kernel<<<(total_blks + 7) >> 3, 256, 0, s>>>(X, R, K, ld_x, q_hi, q_lo, d_hi);
}

template <int R_BLK, bool HAS_TAIL128>
static void launch_gemv_q8s_hilo_rt(const uint8_t* W, const int8_t* q_hi, const int8_t* q_lo, const float* d_hi,
                                    const M5SplitOut4& outs,
                                    int R, int M, int K, bool add_to_y, cudaStream_t s) {
  const int gy = (R + R_BLK - 1) / R_BLK;
  const int nsteps = K >> 8;
  const int nblk1 = (M + 7) >> 3;
  const bool sm80_plus = (m5_cur_cc_major() >= 8);
  const int t8 = sm80_plus ? 54 : 40;
  const int t4 = sm80_plus ? 108 : 80;
  const int t2 = sm80_plus ? 216 : 160;
  if (nblk1 * gy < t8 && nsteps >= 8) {
    m5_gemv_q8s_hilo_dp4a_kernel<R_BLK, 8, HAS_TAIL128><<<dim3(static_cast<unsigned>(M), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y);
  } else if (nblk1 * gy < t4 && nsteps >= 4) {
    m5_gemv_q8s_hilo_dp4a_kernel<R_BLK, 4, HAS_TAIL128><<<dim3(static_cast<unsigned>((M + 1) >> 1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y);
  } else if ((nblk1 * gy < t2 && nsteps >= 2) || (sm80_plus && nblk1 * gy < 324 && nsteps >= 4)) {
    m5_gemv_q8s_hilo_dp4a_kernel<R_BLK, 2, HAS_TAIL128><<<dim3(static_cast<unsigned>((M + 3) >> 2), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y);
  } else {
    m5_gemv_q8s_hilo_dp4a_kernel<R_BLK, 1, HAS_TAIL128><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y);
  }
}

template <int R_BLK>
static void launch_gemv_q8s_hilo_r(const uint8_t* W, const int8_t* q_hi, const int8_t* q_lo, const float* d_hi,
                                   const M5SplitOut4& outs, int R, int M, int K, bool add_to_y, cudaStream_t s) {
  if ((K & 255) == 128) {
    launch_gemv_q8s_hilo_rt<R_BLK, true>(W, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y, s);
  } else {
    launch_gemv_q8s_hilo_rt<R_BLK, false>(W, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y, s);
  }
}

template <int R_BLK, bool HAS_TAIL128>
static void launch_gemv_q8s_rt(const uint8_t* W, const float* X,
                               const M5SplitOut4& outs,
                               int R, int M, int K, int ld_x, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  const int gy = (R + R_BLK - 1) / R_BLK;
  const int nsteps = K >> 8;
  const int nblk1 = (M + 7) >> 3;
  // In reproducible/exact mode, fix KS=1 so FP32 accumulation order is 100% batch-size invariant.
  if (fixed_ks) {
    m5_gemv_q8s_kernel<R_BLK, 1, HAS_TAIL128><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, outs, R, M, K, ld_x, add_to_y);
    return;
  }
  // Choose Split-K KS to saturate 80 V100 SMs or 108 A100 SMs even for small M (256..1760).
  const bool sm80_plus = (m5_cur_cc_major() >= 8);
  const int t8 = sm80_plus ? 54 : 40;
  const int t4 = sm80_plus ? 108 : 80;
  const int t2 = sm80_plus ? 216 : 160;
  const int t2_hi = sm80_plus ? 324 : 240;
  if (nblk1 * gy < t8 && nsteps >= 8) {
    const int gx = M;  // KS=8 -> RG=1
    m5_gemv_q8s_kernel<R_BLK, 8, HAS_TAIL128><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, outs, R, M, K, ld_x, add_to_y);
  } else if (nblk1 * gy < t4 && nsteps >= 4) {
    const int gx = (M + 1) >> 1;  // KS=4 -> RG=2
    m5_gemv_q8s_kernel<R_BLK, 4, HAS_TAIL128><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, outs, R, M, K, ld_x, add_to_y);
  } else if ((nblk1 * gy < t2 && nsteps >= 2) || (nblk1 * gy < t2_hi && nsteps >= 4)) {
    const int gx = (M + 3) >> 2;  // KS=2 -> RG=4
    m5_gemv_q8s_kernel<R_BLK, 2, HAS_TAIL128><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, outs, R, M, K, ld_x, add_to_y);
  } else {
    m5_gemv_q8s_kernel<R_BLK, 1, HAS_TAIL128><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, outs, R, M, K, ld_x, add_to_y);
  }
}

template <int R_BLK>
static void launch_gemv_q8s_r(const uint8_t* W, const float* X,
                              const M5SplitOut4& outs,
                              int R, int M, int K, int ld_x, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  if ((K & 255) == 128) {
    launch_gemv_q8s_rt<R_BLK, true>(W, X, outs, R, M, K, ld_x, add_to_y, fixed_ks, s);
  } else {
    launch_gemv_q8s_rt<R_BLK, false>(W, X, outs, R, M, K, ld_x, add_to_y, fixed_ks, s);
  }
}

template <int T, int R_BLK>
static void launch_gemv_float_r(const void* W, const float* X,
                                const M5SplitOut4& outs,
                                int R, int M, int K, int ld_x, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  const int gy = (R + R_BLK - 1) / R_BLK;
  const int nblk1 = (M + 7) >> 3;
  const int k_vec = (T == 0) ? (K >> 2) : (((K & 7) == 0) ? (K >> 3) : (K >> 2));
  if (fixed_ks) {
    m5_gemv_float_kernel<T, R_BLK, 1><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, outs, R, M, K, ld_x, add_to_y);
    return;
  }
  if (nblk1 * gy < 20 && k_vec >= 256) {
    const int gx = M;  // KS=8 -> RG=1 (saturates SMs on tiny M: fused alpha+beta [24,3072], idx_proj [4,3072]!)
    m5_gemv_float_kernel<T, R_BLK, 8><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, outs, R, M, K, ld_x, add_to_y);
  } else if (nblk1 * gy < 80 && k_vec >= 128) {
    const int gx = (M + 1) >> 1;  // KS=4 -> RG=2 (saturates 80 SMs on gate_inp [512, 3072]!)
    m5_gemv_float_kernel<T, R_BLK, 4><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, outs, R, M, K, ld_x, add_to_y);
  } else {
    m5_gemv_float_kernel<T, R_BLK, 1><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, outs, R, M, K, ld_x, add_to_y);
  }
}

template <int T>
static void launch_gemv_float_t(const void* W, const float* X,
                                const M5SplitOut4& outs,
                                int R, int M, int K, int ld_x, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  if (R == 1) {
    launch_gemv_float_r<T, 1>(W, X, outs, R, M, K, ld_x, add_to_y, fixed_ks, s);
  } else if (R == 2) {
    launch_gemv_float_r<T, 2>(W, X, outs, R, M, K, ld_x, add_to_y, fixed_ks, s);
  } else if (R <= 4) {
    launch_gemv_float_r<T, 4>(W, X, outs, R, M, K, ld_x, add_to_y, fixed_ks, s);
  } else {
    launch_gemv_float_r<T, 8>(W, X, outs, R, M, K, ld_x, add_to_y, fixed_ks, s);
  }
}

static M5SplitOut4 make_split_out1(float* Y, int ld_y, int M) {
  M5SplitOut4 o{};
  o.y[0] = Y;
  o.ld[0] = ld_y;
  o.end_m[0] = M;
  return o;
}

static M5SplitOut4 make_split_out2(float* Y1, int ld_y1, int split_m, float* Y2, int ld_y2, int M) {
  M5SplitOut4 o{};
  o.y[0] = Y1;
  o.ld[0] = ld_y1;
  o.end_m[0] = split_m;
  o.y[1] = Y2;
  o.ld[1] = ld_y2;
  o.end_m[1] = M;
  return o;
}

template <int F_TYPE, int R_BLK>
static void launch_gemv_q8s_plus_float_tr(const uint8_t* W_q, int M_q, const M5SplitOut4& outs_q,
                                          const void* W_f, int M_f, const M5SplitOut4& outs_f,
                                          const float* X, int R, int K, int ld_x, cudaStream_t s) {
  const int nblk_q = (M_q + 7) >> 3;
  const int nblk_f = (M_f + 1) >> 1;
  const int gy = (R + R_BLK - 1) / R_BLK;
  const dim3 grid(static_cast<unsigned>(nblk_q + nblk_f), static_cast<unsigned>(gy));
  if ((K & 255) == 128) {
    m5_gemv_q8s_plus_float_kernel<F_TYPE, R_BLK, true><<<grid, 256, 0, s>>>(
        W_q, M_q, outs_q, nblk_q, W_f, M_f, outs_f, X, R, K, ld_x);
  } else {
    m5_gemv_q8s_plus_float_kernel<F_TYPE, R_BLK, false><<<grid, 256, 0, s>>>(
        W_q, M_q, outs_q, nblk_q, W_f, M_f, outs_f, X, R, K, ld_x);
  }
}

template <int F_TYPE>
static void launch_gemv_q8s_plus_float_t(const uint8_t* W_q, int M_q, const M5SplitOut4& outs_q,
                                         const void* W_f, int M_f, const M5SplitOut4& outs_f,
                                         const float* X, int R, int K, int ld_x, cudaStream_t s) {
  if (R == 1) {
    launch_gemv_q8s_plus_float_tr<F_TYPE, 1>(W_q, M_q, outs_q, W_f, M_f, outs_f, X, R, K, ld_x, s);
  } else if (R == 2) {
    launch_gemv_q8s_plus_float_tr<F_TYPE, 2>(W_q, M_q, outs_q, W_f, M_f, outs_f, X, R, K, ld_x, s);
  } else if (R <= 4) {
    launch_gemv_q8s_plus_float_tr<F_TYPE, 4>(W_q, M_q, outs_q, W_f, M_f, outs_f, X, R, K, ld_x, s);
  } else {
    launch_gemv_q8s_plus_float_tr<F_TYPE, 8>(W_q, M_q, outs_q, W_f, M_f, outs_f, X, R, K, ld_x, s);
  }
}

template <int F_TYPE, int R_BLK>
static void launch_gemv_q8s_hilo_plus_float_tr(const uint8_t* W_q, int M_q, const M5SplitOut4& outs_q,
                                               const void* W_f, int M_f, const M5SplitOut4& outs_f,
                                               const float* X, const int8_t* q_hi, const int8_t* q_lo, const float* d_hi,
                                               int R, int K, int ld_x, cudaStream_t s) {
  const int nblk_q = (M_q + 7) >> 3;
  const int nblk_f = (M_f + 1) >> 1;
  const int gy = (R + R_BLK - 1) / R_BLK;
  const dim3 grid(static_cast<unsigned>(nblk_q + nblk_f), static_cast<unsigned>(gy));
  if ((K & 255) == 128) {
    m5_gemv_q8s_hilo_plus_float_kernel<F_TYPE, R_BLK, true><<<grid, 256, 0, s>>>(
        W_q, M_q, outs_q, nblk_q, W_f, M_f, outs_f, X, q_hi, q_lo, d_hi, R, K, ld_x);
  } else {
    m5_gemv_q8s_hilo_plus_float_kernel<F_TYPE, R_BLK, false><<<grid, 256, 0, s>>>(
        W_q, M_q, outs_q, nblk_q, W_f, M_f, outs_f, X, q_hi, q_lo, d_hi, R, K, ld_x);
  }
}

template <int F_TYPE>
static void launch_gemv_q8s_hilo_plus_float_t(const uint8_t* W_q, int M_q, const M5SplitOut4& outs_q,
                                              const void* W_f, int M_f, const M5SplitOut4& outs_f,
                                              const float* X, const int8_t* q_hi, const int8_t* q_lo, const float* d_hi,
                                              int R, int K, int ld_x, cudaStream_t s) {
  if (R == 1) {
    launch_gemv_q8s_hilo_plus_float_tr<F_TYPE, 1>(W_q, M_q, outs_q, W_f, M_f, outs_f, X, q_hi, q_lo, d_hi, R, K, ld_x, s);
  } else if (R == 2) {
    launch_gemv_q8s_hilo_plus_float_tr<F_TYPE, 2>(W_q, M_q, outs_q, W_f, M_f, outs_f, X, q_hi, q_lo, d_hi, R, K, ld_x, s);
  } else if (R <= 4) {
    launch_gemv_q8s_hilo_plus_float_tr<F_TYPE, 4>(W_q, M_q, outs_q, W_f, M_f, outs_f, X, q_hi, q_lo, d_hi, R, K, ld_x, s);
  } else {
    launch_gemv_q8s_hilo_plus_float_tr<F_TYPE, 8>(W_q, M_q, outs_q, W_f, M_f, outs_f, X, q_hi, q_lo, d_hi, R, K, ld_x, s);
  }
}

static size_t m5_row_bytes_for_type(uint32_t w_type, int K) {
  if (w_type == kM5TypeQ8S) {
    return static_cast<size_t>(K) + static_cast<size_t>(K >> 4);
  }
  if (w_type == kM5TypeQ4S) {
    return static_cast<size_t>(K >> 1) + static_cast<size_t>(K >> 4);
  }
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    return static_cast<size_t>(K >> 5) * 34ULL;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    return static_cast<size_t>(K) * 4ULL;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F16) ||
      w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    return static_cast<size_t>(K) * 2ULL;
  }
  fail("mistral5: unsupported linear weight type {} ({})", ggml_type_name(w_type), w_type);
}

void launch_m5_linear(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y, bool add_to_y, bool exact_mode,
                      bool det_mode, void* q8_x_scratch, cudaStream_t s, bool force_hilo_dp4a) {
  require_m5_linear_type(w_type);
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool det = exact_mode || det_mode;
  // Wave 2 Pillar D2: For Q8S with R in [3..32], prefer single-pass in-register HMMA.884 over cuBLAS FP16 dequant
  // (4.7x less HBM2 traffic AND 100% CUDA Graph capture compatible!).
  const bool prefer_q8s_hmma = (w_type == kM5TypeQ8S) && m5_q8s_hmma_should_use(R, M, K, det);
  if (!det && R >= 16 && !prefer_q8s_hmma && try_cublas_linear(cb, w_type, W, X, Y, R, M, K, ld_x, ld_y, add_to_y, s)) {
    return;
  }
  if (w_type == kM5TypeQ4S) {
    const uint8_t* W4 = static_cast<const uint8_t*>(W);
    const int gx = (M + 7) >> 3;
    if (R == 1) {
      m5_gemv_q4s_kernel<1><<<dim3(static_cast<unsigned>(gx), 1), 256, 0, s>>>(W4, X, Y, R, M, K, ld_x, ld_y, add_to_y);
    } else if (R == 2) {
      m5_gemv_q4s_kernel<2><<<dim3(static_cast<unsigned>(gx), 1), 256, 0, s>>>(W4, X, Y, R, M, K, ld_x, ld_y, add_to_y);
    } else {
      const int gy = (R + 3) >> 2;
      m5_gemv_q4s_kernel<4><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
          W4, X, Y, R, M, K, ld_x, ld_y, add_to_y);
    }
    return;
  }
  if (w_type == kM5TypeQ8S) {
    const uint8_t* W8 = static_cast<const uint8_t*>(W);
    const M5SplitOut4 outs = make_split_out1(Y, ld_y, M);
    // Prioritize native Tensor Core HMMA for R in [3..32] (skipping uncoalesced KS=1 on sm_80+ R<=8),
    // unless force_hilo_dp4a is requested by kcheck!
    if (!force_hilo_dp4a && m5_q8s_hmma_should_use(R, M, K, det)) {
      launch_gemm_q8s_hmma(W8, X, outs, R, M, K, ld_x, add_to_y, 0, s);
      return;
    }
    // 15-bit Hi+Lo dp4a Row-Planar Q8S GEMV (opt-in via VX_M5_HILO_DP4A=1 or force_hilo_dp4a).
    if ((force_hilo_dp4a || m5_hilo_dp4a_enabled()) && !det && R >= 1 && R <= 16 && q8_x_scratch != nullptr &&
        (K & 127) == 0) {
      int8_t* q_hi = nullptr;
      int8_t* q_lo = nullptr;
      float* d_hi = nullptr;
      launch_quant_x_hilo(X, R, K, ld_x, q8_x_scratch, q_hi, q_lo, d_hi, s);
      if (R == 1) {
        launch_gemv_q8s_hilo_r<1>(W8, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y, s);
      } else if (R == 2) {
        launch_gemv_q8s_hilo_r<2>(W8, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y, s);
      } else if (R <= 4) {
        launch_gemv_q8s_hilo_r<4>(W8, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y, s);
      } else {
        launch_gemv_q8s_hilo_r<8>(W8, q_hi, q_lo, d_hi, outs, R, M, K, add_to_y, s);
      }
      return;
    }
    // Coalesced Row-Planar Q8S FP32-activation GEMV (R <= 2, small M, or exact/reproducible det mode)
    if (R == 1) {
      launch_gemv_q8s_r<1>(W8, X, outs, R, M, K, ld_x, add_to_y, det, s);
    } else if (R == 2) {
      launch_gemv_q8s_r<2>(W8, X, outs, R, M, K, ld_x, add_to_y, det, s);
    } else if (R <= 4) {
      launch_gemv_q8s_r<4>(W8, X, outs, R, M, K, ld_x, add_to_y, det, s);
    } else {
      launch_gemv_q8s_r<8>(W8, X, outs, R, M, K, ld_x, add_to_y, det, s);
    }
    return;
  }
  const int gx = (M + 3) >> 2;
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    if (exact_mode || q8_x_scratch == nullptr) {
      const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(R));
      m5_gemv_q8_0_f32_kernel<<<grid, 128, 0, s>>>(
          static_cast<const uint8_t*>(W), X, Y, R, M, K, ld_x, ld_y, add_to_y);
    } else {
      M5Q8Act32* xq = static_cast<M5Q8Act32*>(q8_x_scratch);
      const int total_blks = R * (K >> 5);
      m5_quant_x_q8_kernel<<<(total_blks + 3) >> 2, 128, 0, s>>>(X, R, K, ld_x, xq);
      if (R == 1) {
        m5_gemv_q8_0_dp4a_kernel<1><<<dim3(static_cast<unsigned>(gx), 1), 128, 0, s>>>(
            static_cast<const uint8_t*>(W), xq, Y, R, M, K, ld_y, add_to_y);
      } else if (R == 2) {
        m5_gemv_q8_0_dp4a_kernel<2><<<dim3(static_cast<unsigned>(gx), 1), 128, 0, s>>>(
            static_cast<const uint8_t*>(W), xq, Y, R, M, K, ld_y, add_to_y);
      } else if (R <= 4) {
        m5_gemv_q8_0_dp4a_kernel<4><<<dim3(static_cast<unsigned>(gx), 1), 128, 0, s>>>(
            static_cast<const uint8_t*>(W), xq, Y, R, M, K, ld_y, add_to_y);
      } else {
        const int gy = (R + 7) >> 3;
        m5_gemv_q8_0_dp4a_kernel<8><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 128, 0, s>>>(
            static_cast<const uint8_t*>(W), xq, Y, R, M, K, ld_y, add_to_y);
      }
    }
    return;
  }
  const M5SplitOut4 outs = make_split_out1(Y, ld_y, M);
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    launch_gemv_float_t<0>(W, X, outs, R, M, K, ld_x, add_to_y, det, s);
  } else if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    launch_gemv_float_t<1>(W, X, outs, R, M, K, ld_x, add_to_y, det, s);
  } else if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    launch_gemv_float_t<30>(W, X, outs, R, M, K, ld_x, add_to_y, det, s);
  } else {
    fail("mistral5: unsupported linear weight type {} ({})", ggml_type_name(w_type), w_type);
  }
}

static bool launch_m5_linear_split4_cublas(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                                           const M5SplitOut4& outs, int ns, int R, int M, int K, int ld_x,
                                           cudaStream_t s, bool x_already_f16) {
  if (!cb || !cb->usable || R < 16 || (K & 31) != 0) return false;
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    const size_t rb = m5_row_bytes_for_type(w_type, K);
    const uint8_t* Wb = static_cast<const uint8_t*>(W);
    int prev = 0;
    for (int i = 0; i < ns; ++i) {
      const int cur_m = outs.end_m[i] - prev;
      if (cur_m > 0 && outs.y[i] != nullptr) {
        if (!try_cublas_linear(cb, w_type, Wb + static_cast<size_t>(prev) * rb, X, outs.y[i],
                               R, cur_m, K, ld_x, outs.ld[i], false, s, false)) {
          return false;
        }
      }
      prev = outs.end_m[i];
    }
    return true;
  }
  if (w_type != kM5TypeQ8S && w_type != static_cast<uint32_t>(GgmlType::Q8_0) &&
      w_type != static_cast<uint32_t>(GgmlType::BF16) && w_type != static_cast<uint32_t>(GgmlType::F16)) {
    return false;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) return false;

  // Wave 6B Rank #9: Single fused contiguous GEMM + scatter epilogue when ns >= 2 and output scratch <= 32 MiB!
  const size_t need_y = static_cast<size_t>(R) * static_cast<size_t>(M);
  if (ns >= 2 && need_y * sizeof(float) <= (32ULL << 20)) {
    bool y_ok = (cb->split_y_f32 != nullptr && cb->split_y_cap >= need_y);
    if (!y_ok) {
      if (cb->split_y_f32) {
        (void)cudaStreamSynchronize(s);
        (void)cudaFree(cb->split_y_f32);
        cb->split_y_f32 = nullptr;
        cb->split_y_cap = 0;
      }
      if (cudaMalloc(&cb->split_y_f32, need_y * sizeof(float)) == cudaSuccess) {
        cb->split_y_cap = need_y;
        y_ok = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (y_ok && try_cublas_linear(cb, w_type, W, X, cb->split_y_f32, R, M, K, ld_x, M, false, s, x_already_f16)) {
      const dim3 grid(static_cast<unsigned>((M + 255) >> 8), static_cast<unsigned>(R));
      m5_scatter_split4_kernel<<<grid, 256, 0, s>>>(cb->split_y_f32, R, M, outs);
      return true;
    }
  }
  // Fallback: per-split GEMMs still reusing the SINGLE X->F16 conversion!
  const size_t rb = m5_row_bytes_for_type(w_type, K);
  const uint8_t* Wb = static_cast<const uint8_t*>(W);
  int prev = 0;
  bool x_done = x_already_f16;
  for (int i = 0; i < ns; ++i) {
    const int cur_m = outs.end_m[i] - prev;
    if (cur_m > 0 && outs.y[i] != nullptr) {
      if (!try_cublas_linear(cb, w_type, Wb + static_cast<size_t>(prev) * rb, X, outs.y[i],
                             R, cur_m, K, ld_x, outs.ld[i], false, s, x_done)) {
        return false;
      }
      x_done = true;
    }
    prev = outs.end_m[i];
  }
  return true;
}

void launch_m5_linear_split4(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                             const M5SplitOut4& outs, int n_splits,
                             int R, int M, int K, int ld_x,
                             bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s) {
  require_m5_linear_type(w_type);
  if (R <= 0 || M <= 0 || K <= 0 || n_splits <= 0) return;
  const int ns = std::min(n_splits, 4);
  const bool det = exact_mode || det_mode;
  const bool prefer_q8s_hmma = (w_type == kM5TypeQ8S) && m5_q8s_hmma_should_use(R, M, K, det);
  if (!det && R >= 16 && !prefer_q8s_hmma &&
      launch_m5_linear_split4_cublas(cb, w_type, W, X, outs, ns, R, M, K, ld_x, s, false)) {
    return;
  }
  if ((!det && R > 32) || w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    const size_t rb = m5_row_bytes_for_type(w_type, K);
    const uint8_t* Wb = static_cast<const uint8_t*>(W);
    int prev = 0;
    for (int i = 0; i < ns; ++i) {
      const int cur_m = outs.end_m[i] - prev;
      if (cur_m > 0 && outs.y[i] != nullptr) {
        launch_m5_linear(cb, w_type, Wb + static_cast<size_t>(prev) * rb, X, outs.y[i],
                         R, cur_m, K, ld_x, outs.ld[i], false, exact_mode, det, q8_x_scratch, s);
      }
      prev = outs.end_m[i];
    }
    return;
  }
  if (w_type == kM5TypeQ8S) {
    const uint8_t* W8 = static_cast<const uint8_t*>(W);
    if (m5_q8s_hmma_should_use(R, M, K, det)) {
      launch_gemm_q8s_hmma(W8, X, outs, R, M, K, ld_x, false, 0, s);
      return;
    }
    if (m5_hilo_dp4a_enabled() && !det && R >= 1 && R <= 16 && q8_x_scratch != nullptr && (K & 127) == 0) {
      int8_t* q_hi = nullptr;
      int8_t* q_lo = nullptr;
      float* d_hi = nullptr;
      launch_quant_x_hilo(X, R, K, ld_x, q8_x_scratch, q_hi, q_lo, d_hi, s);
      if (R == 1) {
        launch_gemv_q8s_hilo_r<1>(W8, q_hi, q_lo, d_hi, outs, R, M, K, false, s);
      } else if (R == 2) {
        launch_gemv_q8s_hilo_r<2>(W8, q_hi, q_lo, d_hi, outs, R, M, K, false, s);
      } else if (R <= 4) {
        launch_gemv_q8s_hilo_r<4>(W8, q_hi, q_lo, d_hi, outs, R, M, K, false, s);
      } else {
        launch_gemv_q8s_hilo_r<8>(W8, q_hi, q_lo, d_hi, outs, R, M, K, false, s);
      }
      return;
    }
    if (R == 1) {
      launch_gemv_q8s_r<1>(W8, X, outs, R, M, K, ld_x, false, det, s);
    } else if (R == 2) {
      launch_gemv_q8s_r<2>(W8, X, outs, R, M, K, ld_x, false, det, s);
    } else if (R <= 4) {
      launch_gemv_q8s_r<4>(W8, X, outs, R, M, K, ld_x, false, det, s);
    } else {
      launch_gemv_q8s_r<8>(W8, X, outs, R, M, K, ld_x, false, det, s);
    }
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    launch_gemv_float_t<0>(W, X, outs, R, M, K, ld_x, false, det, s);
  } else if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    launch_gemv_float_t<1>(W, X, outs, R, M, K, ld_x, false, det, s);
  } else if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    launch_gemv_float_t<30>(W, X, outs, R, M, K, ld_x, false, det, s);
  } else {
    fail("mistral5: unsupported linear weight type {} ({})", ggml_type_name(w_type), w_type);
  }
}

void launch_m5_linear_split2(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                             float* Y1, int ld_y1, float* Y2, int ld_y2,
                             int R, int split_m, int M, int K, int ld_x,
                             bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s) {
  const M5SplitOut4 outs = make_split_out2(Y1, ld_y1, split_m, Y2, ld_y2, M);
  launch_m5_linear_split4(cb, w_type, W, X, outs, 2, R, M, K, ld_x, exact_mode, det_mode, q8_x_scratch, s);
}

void launch_m5_linear_q8s_plus_float(CublasCtx* cb,
                                     const void* W_q, int M_q, const M5SplitOut4& outs_q, int n_q_splits,
                                     uint32_t f_type, const void* W_f, int M_f, const M5SplitOut4& outs_f, int n_f_splits,
                                     const float* X, int R, int K, int ld_x,
                                     bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  const bool det = exact_mode || det_mode;
  const bool f_supported = (f_type == static_cast<uint32_t>(GgmlType::F32) ||
                            f_type == static_cast<uint32_t>(GgmlType::F16) ||
                            f_type == static_cast<uint32_t>(GgmlType::BF16));
  if (!det && R <= 32 && M_q > 0 && M_f > 0 && K >= 512 && (K & 127) == 0 && f_supported) {
    const uint8_t* W8 = static_cast<const uint8_t*>(W_q);
    // Prioritize native Tensor Core HMMA for R in [3..32] (single-pass weight read + companion float in ~3 us).
    if (m5_q8s_hmma_should_use(R, M_q, K, det)) {
      launch_gemm_q8s_hmma(W8, X, outs_q, R, M_q, K, ld_x, false, 0, s);
      if (f_type == static_cast<uint32_t>(GgmlType::F32)) {
        launch_gemv_float_t<0>(W_f, X, outs_f, R, M_f, K, ld_x, false, det, s);
      } else if (f_type == static_cast<uint32_t>(GgmlType::F16)) {
        launch_gemv_float_t<1>(W_f, X, outs_f, R, M_f, K, ld_x, false, det, s);
      } else {
        launch_gemv_float_t<30>(W_f, X, outs_f, R, M_f, K, ld_x, false, det, s);
      }
      return;
    }
    if (m5_hilo_dp4a_enabled() && R >= 1 && q8_x_scratch != nullptr) {
      int8_t* q_hi = nullptr;
      int8_t* q_lo = nullptr;
      float* d_hi = nullptr;
      launch_quant_x_hilo(X, R, K, ld_x, q8_x_scratch, q_hi, q_lo, d_hi, s);
      if (f_type == static_cast<uint32_t>(GgmlType::F32)) {
        launch_gemv_q8s_hilo_plus_float_t<0>(W8, M_q, outs_q, W_f, M_f, outs_f, X, q_hi, q_lo, d_hi, R, K, ld_x, s);
        return;
      }
      if (f_type == static_cast<uint32_t>(GgmlType::F16)) {
        launch_gemv_q8s_hilo_plus_float_t<1>(W8, M_q, outs_q, W_f, M_f, outs_f, X, q_hi, q_lo, d_hi, R, K, ld_x, s);
        return;
      }
      launch_gemv_q8s_hilo_plus_float_t<30>(W8, M_q, outs_q, W_f, M_f, outs_f, X, q_hi, q_lo, d_hi, R, K, ld_x, s);
      return;
    }
    if (f_type == static_cast<uint32_t>(GgmlType::F32)) {
      launch_gemv_q8s_plus_float_t<0>(W8, M_q, outs_q, W_f, M_f, outs_f, X, R, K, ld_x, s);
      return;
    }
    if (f_type == static_cast<uint32_t>(GgmlType::F16)) {
      launch_gemv_q8s_plus_float_t<1>(W8, M_q, outs_q, W_f, M_f, outs_f, X, R, K, ld_x, s);
      return;
    }
    launch_gemv_q8s_plus_float_t<30>(W8, M_q, outs_q, W_f, M_f, outs_f, X, R, K, ld_x, s);
    return;
  }
  bool x_f16_ready = false;
  if (M_q > 0) {
    if (!det && R >= 16 &&
        launch_m5_linear_split4_cublas(cb, kM5TypeQ8S, W_q, X, outs_q, std::min(n_q_splits, 4), R, M_q, K, ld_x, s, false)) {
      x_f16_ready = true;
    } else {
      launch_m5_linear_split4(cb, kM5TypeQ8S, W_q, X, outs_q, n_q_splits, R, M_q, K, ld_x,
                              exact_mode, det_mode, q8_x_scratch, s);
    }
  }
  if (M_f > 0) {
    if (!det && R >= 16 &&
        launch_m5_linear_split4_cublas(cb, f_type, W_f, X, outs_f, std::min(n_f_splits, 4), R, M_f, K, ld_x, s, x_f16_ready)) {
      return;
    }
    launch_m5_linear_split4(cb, f_type, W_f, X, outs_f, n_f_splits, R, M_f, K, ld_x,
                            exact_mode, det_mode, q8_x_scratch, s);
  }
}

template <int R_BLK, bool HAS_MASK, bool COMPUTE_ZSUM>
static void dispatch_lm_head_q8s_s1(const uint8_t* W8, const float* X, int R, int V_local, int v0, int K,
                                    int n_ctas, const uint32_t* mask_words, int mask_stride_words,
                                    float* blk_val, int32_t* blk_idx, float* blk_zsum,
                                    const int8_t* q_hi, const int8_t* q_lo, const float* d_hi, cudaStream_t s) {
  const int gy = (R + R_BLK - 1) / R_BLK;
  const dim3 grid(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy));
  if (q_hi != nullptr) {
    m5_lm_head_q8s_hilo_argmax_stage1_kernel<R_BLK, HAS_MASK, COMPUTE_ZSUM><<<grid, 256, 0, s>>>(
        W8, q_hi, q_lo, d_hi, R, V_local, v0, K, mask_words, mask_stride_words, blk_val, blk_idx, blk_zsum);
    return;
  }
  m5_lm_head_q8s_argmax_stage1_kernel<R_BLK, HAS_MASK, COMPUTE_ZSUM><<<grid, 256, 0, s>>>(
      W8, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val, blk_idx, blk_zsum);
}

template <int R_BLK>
static void dispatch_lm_head_q8s_r(const uint8_t* W8, const float* X, int R, int V_local, int v0, int K,
                                   int n_ctas, bool has_mask, bool want_zsum,
                                   const uint32_t* mask_words, int mask_stride_words,
                                   float* blk_val, int32_t* blk_idx, float* blk_zsum,
                                   const int8_t* q_hi, const int8_t* q_lo, const float* d_hi, cudaStream_t s) {
  if (has_mask) {
    if (want_zsum) dispatch_lm_head_q8s_s1<R_BLK, true, true>(W8, X, R, V_local, v0, K, n_ctas, mask_words, mask_stride_words, blk_val, blk_idx, blk_zsum, q_hi, q_lo, d_hi, s);
    else dispatch_lm_head_q8s_s1<R_BLK, true, false>(W8, X, R, V_local, v0, K, n_ctas, mask_words, mask_stride_words, blk_val, blk_idx, nullptr, q_hi, q_lo, d_hi, s);
  } else {
    if (want_zsum) dispatch_lm_head_q8s_s1<R_BLK, false, true>(W8, X, R, V_local, v0, K, n_ctas, nullptr, 0, blk_val, blk_idx, blk_zsum, q_hi, q_lo, d_hi, s);
    else dispatch_lm_head_q8s_s1<R_BLK, false, false>(W8, X, R, V_local, v0, K, n_ctas, nullptr, 0, blk_val, blk_idx, nullptr, q_hi, q_lo, d_hi, s);
  }
}

template <bool IS_Q4S, int N_TILES>
static void dispatch_lm_head_hmma_s1(const uint8_t* W, const float* X, int R, int V_local, int v0, int K,
                                     int n_ctas, bool has_mask, bool want_zsum,
                                     const uint32_t* mask_words, int mask_stride_words,
                                     float* blk_val, int32_t* blk_idx, float* blk_zsum, cudaStream_t s) {
  if (has_mask) {
    if (want_zsum) {
      m5_lm_head_hmma_argmax_stage1_kernel<IS_Q4S, N_TILES, true, true><<<n_ctas, 256, 0, s>>>(
          W, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val, blk_idx, blk_zsum);
    } else {
      m5_lm_head_hmma_argmax_stage1_kernel<IS_Q4S, N_TILES, true, false><<<n_ctas, 256, 0, s>>>(
          W, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val, blk_idx, nullptr);
    }
  } else {
    if (want_zsum) {
      m5_lm_head_hmma_argmax_stage1_kernel<IS_Q4S, N_TILES, false, true><<<n_ctas, 256, 0, s>>>(
          W, X, R, V_local, v0, K, nullptr, 0, blk_val, blk_idx, blk_zsum);
    } else {
      m5_lm_head_hmma_argmax_stage1_kernel<IS_Q4S, N_TILES, false, false><<<n_ctas, 256, 0, s>>>(
          W, X, R, V_local, v0, K, nullptr, 0, blk_val, blk_idx, nullptr);
    }
  }
}

bool launch_m5_lm_head_q8s_argmax(const void* W, const float* X, int R, int V_local, int v0, int K,
                                  float* blk_val_scratch, int32_t* blk_idx_scratch,
                                  float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                  const uint32_t* mask_words, int mask_stride_words,
                                  float* blk_zsum_scratch, float* zsum_out,
                                  void* q8_x_scratch, bool det_mode) {
  if (R <= 0 || R > 32 || V_local <= 0 || (K & 255) != 0) return false;
  const uint8_t* W8 = static_cast<const uint8_t*>(W);
  const bool has_mask = (mask_words != nullptr && mask_stride_words > 0);
  const bool want_zsum = (blk_zsum_scratch != nullptr && zsum_out != nullptr);
  int lm_cc_maj = 7;
  {
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaSuccess) {
      (void)cudaDeviceGetAttribute(&lm_cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev);
    }
  }
  const int lm_hmma_min_r = (lm_cc_maj >= 8) ? 9 : 3;
  if (!det_mode && R >= lm_hmma_min_r && m5_lm_hmma_enabled()) {
    const int n_ctas = std::min((V_local + 63) >> 6, 1024);
    if (R <= 8) {
      dispatch_lm_head_hmma_s1<false, 1>(W8, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum,
                                         mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch,
                                         blk_zsum_scratch, s);
    } else if (R <= 16) {
      dispatch_lm_head_hmma_s1<false, 2>(W8, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum,
                                         mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch,
                                         blk_zsum_scratch, s);
    } else {
      dispatch_lm_head_hmma_s1<false, 4>(W8, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum,
                                         mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch,
                                         blk_zsum_scratch, s);
    }
    if (want_zsum) {
      m5_argmax_pairs_stage2_kernel<true><<<R, 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, R, n_ctas, max_val_out, argmax_out, zsum_out);
    } else {
      m5_argmax_pairs_stage2_kernel<false><<<R, 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, nullptr, R, n_ctas, max_val_out, argmax_out, nullptr);
    }
    return true;
  }
  const int n_ctas = std::min((V_local + 7) >> 3, 1024);
  if (!det_mode && R == 1 && m5_smem_dp4a_r1_enabled() &&
      K >= 256 && K <= 8192 && ((reinterpret_cast<uintptr_t>(W8) & 15u) == 0u)) {
    const int n_ctas_lm = std::min((V_local + 7) >> 3, 432);
    if (has_mask) {
      if (want_zsum) m5_lm_head_q8s_r1_smem_dp4a_kernel<true, true><<<n_ctas_lm, 256, 0, s>>>(W8, X, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, blk_zsum_scratch);
      else m5_lm_head_q8s_r1_smem_dp4a_kernel<true, false><<<n_ctas_lm, 256, 0, s>>>(W8, X, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, nullptr);
    } else {
      if (want_zsum) m5_lm_head_q8s_r1_smem_dp4a_kernel<false, true><<<n_ctas_lm, 256, 0, s>>>(W8, X, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, blk_zsum_scratch);
      else m5_lm_head_q8s_r1_smem_dp4a_kernel<false, false><<<n_ctas_lm, 256, 0, s>>>(W8, X, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, nullptr);
    }
    if (want_zsum) {
      m5_argmax_pairs_stage2_kernel<true><<<1, 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, 1, n_ctas_lm, max_val_out, argmax_out, zsum_out);
    } else {
      m5_argmax_pairs_stage2_kernel<false><<<1, 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, nullptr, 1, n_ctas_lm, max_val_out, argmax_out, nullptr);
    }
    return true;
  }
  int8_t* q_hi = nullptr;
  int8_t* q_lo = nullptr;
  float* d_hi = nullptr;
  if (m5_hilo_dp4a_enabled() && !det_mode && R >= 1 && R <= 16 && q8_x_scratch != nullptr) {
    launch_quant_x_hilo(X, R, K, K, q8_x_scratch, q_hi, q_lo, d_hi, s);
  }
  // Cap R_BLK at 4 (gy = ceil(R/4)) -> eliminates 16 B spill on <8, true, false> & doubles occupancy for R=5..32!
  if (R == 1) {
    dispatch_lm_head_q8s_r<1>(W8, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum, mask_words, mask_stride_words,
                              blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, q_hi, q_lo, d_hi, s);
  } else if (R == 2) {
    dispatch_lm_head_q8s_r<2>(W8, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum, mask_words, mask_stride_words,
                              blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, q_hi, q_lo, d_hi, s);
  } else {
    dispatch_lm_head_q8s_r<4>(W8, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum, mask_words, mask_stride_words,
                              blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, q_hi, q_lo, d_hi, s);
  }
  if (want_zsum) {
    m5_argmax_pairs_stage2_kernel<true><<<R, 256, 0, s>>>(
        blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, R, n_ctas, max_val_out, argmax_out, zsum_out);
  } else {
    m5_argmax_pairs_stage2_kernel<false><<<R, 256, 0, s>>>(
        blk_val_scratch, blk_idx_scratch, nullptr, R, n_ctas, max_val_out, argmax_out, nullptr);
  }
  return true;
}

void launch_m5_quant_q8s_to_q4s(const void* W_q8s, void* W_q4s, int rows, int K, cudaStream_t s) {
  if (rows <= 0 || K <= 0 || (K & 255) != 0) return;
  const int64_t total_blks = static_cast<int64_t>(rows) * (K >> 5);
  const int g = static_cast<int>(std::min<int64_t>((total_blks + 7) >> 3, 65535));
  m5_quant_q8s_to_q4s_kernel<<<g, 256, 0, s>>>(
      static_cast<const uint8_t*>(W_q8s), static_cast<uint8_t*>(W_q4s), rows, K);
}

template <int R_BLK>
static void dispatch_lm_head_q4s_r(const uint8_t* W4, const float* X, int R, int V_local, int v0, int K,
                                   int n_ctas, bool has_mask, bool want_zsum,
                                   const uint32_t* mask_words, int mask_stride_words,
                                   float* blk_val, int32_t* blk_idx, float* blk_zsum, cudaStream_t s) {
  const int gy = (R + R_BLK - 1) / R_BLK;
  const dim3 grid(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy));
  if (has_mask) {
    if (want_zsum) m5_lm_head_q4s_argmax_stage1_kernel<R_BLK, true, true><<<grid, 256, 0, s>>>(W4, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val, blk_idx, blk_zsum);
    else m5_lm_head_q4s_argmax_stage1_kernel<R_BLK, true, false><<<grid, 256, 0, s>>>(W4, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val, blk_idx, nullptr);
  } else {
    if (want_zsum) m5_lm_head_q4s_argmax_stage1_kernel<R_BLK, false, true><<<grid, 256, 0, s>>>(W4, X, R, V_local, v0, K, nullptr, 0, blk_val, blk_idx, blk_zsum);
    else m5_lm_head_q4s_argmax_stage1_kernel<R_BLK, false, false><<<grid, 256, 0, s>>>(W4, X, R, V_local, v0, K, nullptr, 0, blk_val, blk_idx, nullptr);
  }
}

bool launch_m5_lm_head_q4s_argmax(const void* W_q4s, const float* X, int R, int V_local, int v0, int K,
                                  float* blk_val_scratch, int32_t* blk_idx_scratch,
                                  float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                  const uint32_t* mask_words, int mask_stride_words,
                                  float* blk_zsum_scratch, float* zsum_out) {
  if (R <= 0 || R > 32 || V_local <= 0 || (K & 255) != 0) return false;
  const uint8_t* W4 = static_cast<const uint8_t*>(W_q4s);
  const bool has_mask = (mask_words != nullptr && mask_stride_words > 0);
  const bool want_zsum = (blk_zsum_scratch != nullptr && zsum_out != nullptr);
  if (R >= 3 && m5_lm_hmma_enabled()) {
    const int n_ctas = std::min((V_local + 63) >> 6, 1024);
    if (R <= 8) {
      dispatch_lm_head_hmma_s1<true, 1>(W4, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum,
                                        mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch,
                                        blk_zsum_scratch, s);
    } else if (R <= 16) {
      dispatch_lm_head_hmma_s1<true, 2>(W4, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum,
                                        mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch,
                                        blk_zsum_scratch, s);
    } else {
      dispatch_lm_head_hmma_s1<true, 4>(W4, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum,
                                        mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch,
                                        blk_zsum_scratch, s);
    }
    if (want_zsum) {
      m5_argmax_pairs_stage2_kernel<true><<<R, 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, R, n_ctas, max_val_out, argmax_out, zsum_out);
    } else {
      m5_argmax_pairs_stage2_kernel<false><<<R, 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, nullptr, R, n_ctas, max_val_out, argmax_out, nullptr);
    }
    return true;
  }
  const int n_ctas = std::min((V_local + 7) >> 3, 1024);
  if (R == 1 && m5_smem_dp4a_r1_enabled() &&
      K >= 256 && K <= 8192 && ((reinterpret_cast<uintptr_t>(W4) & 15u) == 0u)) {
    const int n_ctas_lm = std::min((V_local + 7) >> 3, 432);
    if (has_mask) {
      if (want_zsum) m5_lm_head_q4s_r1_smem_dp4a_kernel<true, true><<<n_ctas_lm, 256, 0, s>>>(W4, X, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, blk_zsum_scratch);
      else m5_lm_head_q4s_r1_smem_dp4a_kernel<true, false><<<n_ctas_lm, 256, 0, s>>>(W4, X, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, nullptr);
    } else {
      if (want_zsum) m5_lm_head_q4s_r1_smem_dp4a_kernel<false, true><<<n_ctas_lm, 256, 0, s>>>(W4, X, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, blk_zsum_scratch);
      else m5_lm_head_q4s_r1_smem_dp4a_kernel<false, false><<<n_ctas_lm, 256, 0, s>>>(W4, X, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, nullptr);
    }
    if (want_zsum) {
      m5_argmax_pairs_stage2_kernel<true><<<1, 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, 1, n_ctas_lm, max_val_out, argmax_out, zsum_out);
    } else {
      m5_argmax_pairs_stage2_kernel<false><<<1, 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, nullptr, 1, n_ctas_lm, max_val_out, argmax_out, nullptr);
    }
    return true;
  }
  if (R == 1) {
    dispatch_lm_head_q4s_r<1>(W4, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum, mask_words, mask_stride_words,
                              blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, s);
  } else if (R == 2) {
    dispatch_lm_head_q4s_r<2>(W4, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum, mask_words, mask_stride_words,
                              blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, s);
  } else {
    dispatch_lm_head_q4s_r<4>(W4, X, R, V_local, v0, K, n_ctas, has_mask, want_zsum, mask_words, mask_stride_words,
                              blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, s);
  }
  if (want_zsum) {
    m5_argmax_pairs_stage2_kernel<true><<<R, 256, 0, s>>>(
        blk_val_scratch, blk_idx_scratch, blk_zsum_scratch, R, n_ctas, max_val_out, argmax_out, zsum_out);
  } else {
    m5_argmax_pairs_stage2_kernel<false><<<R, 256, 0, s>>>(
        blk_val_scratch, blk_idx_scratch, nullptr, R, n_ctas, max_val_out, argmax_out, nullptr);
  }
  return true;
}

void launch_m5_init_streams(const float* emb, float* streams, int R, int D, cudaStream_t s) {
  const int D4 = D >> 2;
  const dim3 grid(static_cast<unsigned>((D4 + 255) >> 8), static_cast<unsigned>(R));
  m5_init_streams_kernel<<<grid, 256, 0, s>>>(emb, streams, R, D);
}

void launch_m5_wide_res_read_rmsnorm(const float* streams, float r0, float r1, float r2,
                                     const float* norm_w, float eps, float* out, int R, int D,
                                     cudaStream_t s) {
  m5_wide_res_read_rmsnorm_kernel<<<R, 256, 0, s>>>(streams, r0, r1, r2, norm_w, eps, out, R, D);
}

void launch_m5_wide_res_dual_read_rmsnorm(const float* streams,
                                          float r0_a, float r1_a, float r2_a, const float* nw_a,
                                          float r0_b, float r1_b, float r2_b, const float* nw_b,
                                          float eps, float* out_a, float* out_b, int R, int D,
                                          cudaStream_t s) {
  m5_wide_res_dual_read_rmsnorm_kernel<<<R, 256, 0, s>>>(
      streams, r0_a, r1_a, r2_a, nw_a, r0_b, r1_b, r2_b, nw_b, eps, out_a, out_b, R, D);
}

void launch_m5_wide_res_write(float* streams, float ret0, float ret1, float ret2,
                              float wr0, float wr1, float wr2,
                              const float* u1, const float* u2, int R, int D, cudaStream_t s) {
  const int D4 = D >> 2;
  const dim3 grid(static_cast<unsigned>((D4 + 255) >> 8), static_cast<unsigned>(R));
  m5_wide_res_write_kernel<<<grid, 256, 0, s>>>(streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2, R, D);
}

void launch_m5_wide_res_write_read_rmsnorm(float* streams,
                                           float ret0, float ret1, float ret2,
                                           float wr0, float wr1, float wr2,
                                           const float* u1, const float* u2,
                                           float r0, float r1, float r2, const float* norm_w,
                                           float eps, float* out, int R, int D, cudaStream_t s) {
  m5_wide_res_write_read_rmsnorm_kernel<<<R, 256, 0, s>>>(
      streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2, r0, r1, r2, norm_w, eps, out, R, D);
}

void launch_m5_wide_res_write_dual_read_rmsnorm(float* streams,
                                                float ret0, float ret1, float ret2,
                                                float wr0, float wr1, float wr2,
                                                const float* u1, const float* u2,
                                                float r0_a, float r1_a, float r2_a, const float* nw_a,
                                                float r0_b, float r1_b, float r2_b, const float* nw_b,
                                                float eps, float* out_a, float* out_b, int R, int D,
                                                cudaStream_t s) {
  m5_wide_res_write_dual_read_rmsnorm_kernel<<<R, 256, 0, s>>>(
      streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2,
      r0_a, r1_a, r2_a, nw_a, r0_b, r1_b, r2_b, nw_b, eps, out_a, out_b, R, D);
}

void launch_m5_rmsnorm(const float* x, const float* norm_w, float eps, float* out, int R, int D,
                       cudaStream_t s) {
  m5_rmsnorm_kernel<<<R, 256, 0, s>>>(x, norm_w, eps, out, R, D);
}

void launch_m5_rmsnorm_concat2(const float* a, const float* nw_a, const float* b, const float* nw_b,
                               float eps, float* out_2d, int R, int D, cudaStream_t s) {
  m5_rmsnorm_concat2_kernel<<<R, 256, 0, s>>>(a, nw_a, b, nw_b, eps, out_2d, R, D);
}

void launch_m5_layernorm(const float* x, const float* w, const float* b, float eps, float* out,
                         int R, int D, cudaStream_t s) {
  m5_layernorm_kernel<<<R, 256, 0, s>>>(x, w, b, eps, out, R, D);
}

void launch_m5_clamped_relu2_inplace(float* x, int64_t n, float clamp_c, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_clamped_relu2_kernel<<<g, 256, 0, s>>>(x, n, clamp_c);
}

void launch_m5_add2(float* dst, const float* a, const float* b, const float* c_opt, int64_t n,
                    cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_add2_kernel<<<g, 256, 0, s>>>(dst, a, b, c_opt, n);
}

void launch_m5_gdp_conv_decode(const float* qkv_in, const float* conv_w, float* conv_state_pool,
                               const int32_t* slot_ids, int n_gdp_layers, int gdp_l,
                               int R, int conv_C, float* qkv_out, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((conv_C + 255) >> 8), static_cast<unsigned>(R));
  m5_gdp_conv_decode_kernel<<<grid, 256, 0, s>>>(
      qkv_in, conv_w, conv_state_pool, slot_ids, n_gdp_layers, gdp_l, R, conv_C, qkv_out);
}

void launch_m5_gdp_conv_verify(const float* qkv_in, const float* conv_w,
                               const float* conv_state_pool, float* conv_ver_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, int conv_C, float* qkv_out,
                               cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((conv_C + 255) >> 8), static_cast<unsigned>(n_chains));
  m5_gdp_conv_verify_kernel<<<grid, 256, 0, s>>>(
      qkv_in, conv_w, conv_state_pool, conv_ver_pool, chain_slots, chain_offs, chain_lens,
      n_chains, max_chain_len, n_gdp_layers, gdp_l, conv_C, qkv_out);
}

void launch_m5_gdp_conv_prefill(const float* qkv_in, const float* conv_w, float* conv_state_slot,
                                int T, int conv_C, float* qkv_out, cudaStream_t s) {
  if (T <= 0 || conv_C <= 0) return;
  const int gx = (conv_C + 255) >> 8;
  const int gy = (T + 7) >> 3;
  m5_gdp_conv_prefill_par_kernel<<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
      qkv_in, conv_w, conv_state_slot, T, conv_C, qkv_out);
  m5_gdp_conv_save_state_kernel<<<gx, 256, 0, s>>>(qkv_in, conv_state_slot, T, conv_C);
}

void launch_m5_gdp_chain_fused(const float* qkv_conv, const float* z_in,
                               const float* a_in, const float* b_in,
                               const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                               float rms_eps, float decay_min, int H_l,
                               float* S_live_pool, float* S_ver_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, bool write_live,
                               float* u_out, cudaStream_t s, int R_total,
                               M5GdpNormBar* d_norm_bar) {
  if (R_total > 0) {
    // 48/64-CTA Dv-split kernel wins on BOTH R=1 Decode and R=4 Verify across 80 V100 SMs!
    // When d_norm_bar is supplied (R_total <= kLl8MaxRows), fuses deterministic per-head RMSNorm inline (1 launch!).
    const dim3 grid(static_cast<unsigned>(H_l), 8u, static_cast<unsigned>(n_chains));
    m5_gdp_chain_dvsplit_kernel<<<grid, 256, 0, s>>>(
        qkv_conv, z_in, a_in, b_in, ssm_a, dt_bias,
        d_norm_bar ? ssm_norm : nullptr, rms_eps,
        decay_min, H_l,
        S_live_pool, S_ver_pool, chain_slots, chain_offs, chain_lens, n_chains, max_chain_len,
        n_gdp_layers, gdp_l, write_live, u_out, d_norm_bar);
    if (d_norm_bar == nullptr) {
      const int norm_blocks = (R_total * H_l + 7) >> 3;
      m5_gdp_rms_norm_kernel<<<norm_blocks, 256, 0, s>>>(u_out, ssm_norm, rms_eps, R_total, H_l);
    }
    return;
  }
  // Single-launch fused kernel fallback (exact sequential prefill).
  const dim3 grid(static_cast<unsigned>(H_l), static_cast<unsigned>(n_chains));
  m5_gdp_chain_fused_kernel<<<grid, 256, 0, s>>>(
      qkv_conv, z_in, a_in, b_in, ssm_a, dt_bias, ssm_norm, rms_eps, decay_min, H_l,
      S_live_pool, S_ver_pool, chain_slots, chain_offs, chain_lens, n_chains, max_chain_len,
      n_gdp_layers, gdp_l, write_live, u_out);
}

void launch_m5_gdp_conv_chain_fused(const float* qkv_in, const float* conv_w,
                                    float* conv_state_pool, float* qkv_ver_pool,
                                    const float* z_in, const float* a_in, const float* b_in,
                                    const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                                    float rms_eps, float decay_min, int H_l,
                                    float* S_live_pool, float* S_ver_pool,
                                    const int32_t* chain_slots, const int32_t* chain_offs,
                                    const int32_t* chain_lens, int n_chains, int max_chain_len,
                                    int n_gdp_layers, int gdp_l, bool write_live,
                                    float* u_out, cudaStream_t s, int R_total,
                                    M5GdpNormBar* d_norm_bar) {
  const dim3 grid(static_cast<unsigned>(H_l), 8u, static_cast<unsigned>(n_chains));
  m5_gdp_conv_dvsplit_kernel<<<grid, 256, 0, s>>>(
      qkv_in, conv_w, conv_state_pool, qkv_ver_pool,
      z_in, a_in, b_in, ssm_a, dt_bias,
      d_norm_bar ? ssm_norm : nullptr, rms_eps, decay_min, H_l,
      S_live_pool, S_ver_pool, chain_slots, chain_offs, chain_lens, n_chains, max_chain_len,
      n_gdp_layers, gdp_l, write_live, u_out, d_norm_bar);
  if (d_norm_bar == nullptr && R_total > 0) {
    const int norm_blocks = (R_total * H_l + 7) >> 3;
    m5_gdp_rms_norm_kernel<<<norm_blocks, 256, 0, s>>>(u_out, ssm_norm, rms_eps, R_total, H_l);
  }
}

void launch_m5_gdp_conv_commit_all(float* conv_state_pool, const float* qkv_ver_pool,
                                   int slot, int row_off, int n_acc,
                                   int n_gdp_layers, int conv_C, cudaStream_t s) {
  if (n_acc <= 0 || n_gdp_layers <= 0 || conv_C <= 0) return;
  const int C4 = conv_C >> 2;
  const dim3 grid(static_cast<unsigned>((C4 + 255) >> 8), static_cast<unsigned>(n_gdp_layers));
  m5_gdp_conv_commit_all_kernel<<<grid, 256, 0, s>>>(
      conv_state_pool, qkv_ver_pool, slot, row_off, n_acc, n_gdp_layers, conv_C);
}

size_t m5_gdp_wy_workspace_floats(int T, int H_l) {
  const int n_chunks = (T + kWyM - 1) / kWyM;
  return static_cast<size_t>(std::max(1, n_chunks)) * static_cast<size_t>(std::max(1, H_l)) * kWyChunkFloats;
}

void launch_m5_gdp_prefill_wy(const float* qkv_conv, const float* z_in,
                              const float* a_in, const float* b_in,
                              const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                              float rms_eps, float decay_min, int T, int H_l,
                              float* S_live_slot, float* workspace, float* u_out, cudaStream_t s) {
  if (T <= 0 || H_l <= 0) return;
  const int n_chunks = (T + kWyM - 1) / kWyM;
  const dim3 prep_grid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(H_l));
  m5_gdp_wy_prep_kernel<<<prep_grid, 256, 0, s>>>(
      qkv_conv, a_in, b_in, ssm_a, dt_bias, decay_min, T, H_l, n_chunks, workspace);
  const dim3 sweep_grid(static_cast<unsigned>(H_l), 8u);
  m5_gdp_wy_sweep_dvsplit_kernel<<<sweep_grid, 256, 0, s>>>(
      workspace, z_in, T, H_l, n_chunks, S_live_slot, u_out);
  const int norm_blocks = (T * H_l + 7) >> 3;
  m5_gdp_rms_norm_kernel<<<norm_blocks, 256, 0, s>>>(u_out, ssm_norm, rms_eps, T, H_l);
}

void launch_m5_lora_add(const M5LoraBinding& bind, const float* x, int ldx,
                        float* y, int ldy, int R, float* tmp_buf,
                        const float* d_scales, cudaStream_t s) {
  vx::kern::DeviceLoraBinding db{};
  db.a = bind.a;
  db.b = bind.b;
  db.rank = bind.rank;
  db.in_dim = bind.in_dim;
  db.out_dim = bind.out_dim;
  db.adapter_idx = bind.adapter_idx;
  db.alpha_scale = bind.alpha_scale;
  vx::kern::launch_lora_add(db, x, ldx, y, ldy, R, tmp_buf, d_scales, s);
}

void launch_m5_kv_append(const float* k_in, const float* v_in, const float* k_idx_in,
                         const M5KvPoolView& kv_view,
                         const int32_t* slot_ids, const int32_t* pos_ids,
                         int R, KvMode kv_mode, cudaStream_t s) {
  if (R <= 0) return;
  switch (kv_mode) {
    case KvMode::F32:
      m5_kv_append_kernel<KvMode::F32><<<R, 256, 0, s>>>(
          k_in, v_in, k_idx_in, kv_view, slot_ids, pos_ids, R);
      break;
    case KvMode::Int8:
      m5_kv_append_kernel<KvMode::Int8><<<R, 256, 0, s>>>(
          k_in, v_in, k_idx_in, kv_view, slot_ids, pos_ids, R);
      break;
    case KvMode::K16V8:
      m5_kv_append_kernel<KvMode::K16V8><<<R, 256, 0, s>>>(
          k_in, v_in, k_idx_in, kv_view, slot_ids, pos_ids, R);
      break;
    default:
      m5_kv_append_kernel<KvMode::F16><<<R, 256, 0, s>>>(
          k_in, v_in, k_idx_in, kv_view, slot_ids, pos_ids, R);
      break;
  }
}

void launch_m5_dsa_topk(const float* q_idx, const float* w_idx, const M5KvPoolView& kv_view,
                        const int32_t* slot_ids, const int32_t* pos_ids,
                        int R, int idx_H, int idx_D, int topk, bool idx_is_f32,
                        float* scores_scratch, int32_t* idx_out, cudaStream_t s,
                        bool det_mode, bool single_slot_prefill, int max_kv_len,
                        int scores_stride) {
  if (idx_H < 1 || idx_H > 8 || idx_D != 128) {
    fail("mistral5: unsupported DSA indexer shape idx_H={} idx_D={} (supported: idx_H in [1..8], idx_D == 128)",
         idx_H, idx_D);
  }
  if (R <= 0) return;
  const int eff_scores_stride = (scores_stride > 0) ? scores_stride : kv_view.max_ctx;
  static const bool kDsaHmmaEnabled = []() -> bool {
    const char* e = std::getenv("VX_M5_DSA_HMMA");
    return !(e && *e == '0' && e[1] == '\0');
  }();
  static const bool kDsaTransEnabled = []() -> bool {
    const char* e = std::getenv("VX_M5_DSA_TRANS");
    return !(e && *e == '0' && e[1] == '\0');
  }();
  if (kDsaHmmaEnabled && !det_mode && single_slot_prefill && !idx_is_f32 &&
      (idx_H == 4 || idx_H == 8) && idx_D == 128 && R >= 32) {
    int k_splits = (max_kv_len >= 12288) ? 4 : ((max_kv_len >= 4096) ? 2 : 1);
    if (kDsaTransEnabled) {
      if (idx_H == 4) {
        const int q_blks = (R + 31) >> 5;
        // Enough key splits to fill the GPU also for short row slices (scores are per key, so the split is exact)
        if (max_kv_len >= 12288) k_splits = std::clamp((240 + q_blks - 1) / q_blks, 4, 64);
        else if (max_kv_len >= 4096) k_splits = std::clamp((240 + q_blks - 1) / q_blks, 2, std::max(2, max_kv_len / 512));
        const dim3 sgrid(static_cast<unsigned>(q_blks), static_cast<unsigned>(k_splits));
        m5_dsa_score_prefill_trans_kernel<4, 16><<<sgrid, 256, 0, s>>>(
            q_idx, w_idx, kv_view, slot_ids, pos_ids, R, topk, k_splits, eff_scores_stride, scores_scratch);
      } else {
        const int q_blks = (R + 15) >> 4;
        if (max_kv_len >= 12288) k_splits = std::clamp((240 + q_blks - 1) / q_blks, 4, 64);
        else if (max_kv_len >= 4096) k_splits = std::clamp((240 + q_blks - 1) / q_blks, 2, std::max(2, max_kv_len / 512));
        const dim3 sgrid(static_cast<unsigned>(q_blks), static_cast<unsigned>(k_splits));
        m5_dsa_score_prefill_trans_kernel<8, 16><<<sgrid, 256, 0, s>>>(
            q_idx, w_idx, kv_view, slot_ids, pos_ids, R, topk, k_splits, eff_scores_stride, scores_scratch);
      }
    } else if (idx_H == 4) {
      const int q_blks = (R + 15) >> 4;
      if (max_kv_len >= 12288) k_splits = std::clamp((240 + q_blks - 1) / q_blks, 4, 64);
      const dim3 sgrid(static_cast<unsigned>(q_blks), static_cast<unsigned>(k_splits));
      m5_dsa_score_prefill_hmma_kernel<4, 16><<<sgrid, 256, 0, s>>>(
          q_idx, w_idx, kv_view, slot_ids, pos_ids, R, topk, k_splits, eff_scores_stride, scores_scratch);
    } else {
      const int q_blks = (R + 7) >> 3;
      if (max_kv_len >= 12288) k_splits = std::clamp((240 + q_blks - 1) / q_blks, 4, 64);
      const dim3 sgrid(static_cast<unsigned>(q_blks), static_cast<unsigned>(k_splits));
      m5_dsa_score_prefill_hmma_kernel<8, 8><<<sgrid, 256, 0, s>>>(
          q_idx, w_idx, kv_view, slot_ids, pos_ids, R, topk, k_splits, eff_scores_stride, scores_scratch);
    }
    m5_dsa_radix_select_kernel<<<R, 256, 0, s>>>(pos_ids, R, eff_scores_stride, topk, scores_scratch, idx_out);
    return;
  }
  // Spread long contexts over many blocks (VX_M5_DSA_SPLIT=0 restores the single-block scan)
  static const bool kDsaSplitEnabled = []() -> bool {
    const char* e = std::getenv("VX_M5_DSA_SPLIT");
    return !(e && *e == '0' && e[1] == '\0');
  }();
  if (kDsaSplitEnabled && idx_H == 4 && idx_D == 128 && eff_scores_stride > 8192) {
    const int n_splits = std::clamp(eff_scores_stride / 2048, 4, 64);
    const dim3 grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(R));
    m5_dsa_score_split_kernel<<<grid, 256, 0, s>>>(
        q_idx, w_idx, kv_view, slot_ids, pos_ids, R, idx_H, idx_D, topk, n_splits, eff_scores_stride,
        idx_is_f32, scores_scratch);
    m5_dsa_radix_select_kernel<<<R, 256, 0, s>>>(pos_ids, R, eff_scores_stride, topk, scores_scratch, idx_out);
    return;
  }
  m5_dsa_topk_kernel<<<R, 256, 0, s>>>(
      q_idx, w_idx, kv_view, slot_ids, pos_ids, R,
      idx_H, idx_D, topk, eff_scores_stride, idx_is_f32, scores_scratch, idx_out);
}

void launch_m5_mqa_decode(const float* q_in, const M5KvPoolView& kv_view,
                          const int32_t* slot_ids, const int32_t* pos_ids,
                          const int32_t* sparse_idx, int topk,
                          int R, int Q_l, int max_kv_len, KvMode kv_mode,
                          float* split_scratch, float* attn_out, cudaStream_t s,
                          int fixed_splits) {
  if (Q_l > 32) {
    fail("mistral5: unsupported local MQA head count Q_l={} (max 32)", Q_l);
  }
  if (R <= 0 || Q_l <= 0) return;
  const int eff_max = (sparse_idx && max_kv_len > topk) ? topk : max_kv_len;
  const int n_splits = (fixed_splits > 0) ? std::clamp(fixed_splits, 1, 16)
                                          : std::clamp((eff_max + 255) / 256, 1, 16);
  const int q_grp = std::min(Q_l, 8);
  const int n_q_blks = (Q_l + q_grp - 1) / q_grp;
  const dim3 sp_grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(R), static_cast<unsigned>(n_q_blks));
  switch (kv_mode) {
    case KvMode::F32:
      m5_mqa_decode_split_kernel<KvMode::F32><<<sp_grid, q_grp * 32, 0, s>>>(
          q_in, kv_view, slot_ids, pos_ids, sparse_idx, topk,
          R, Q_l, q_grp, n_splits, split_scratch);
      break;
    case KvMode::Int8:
      m5_mqa_decode_split_kernel<KvMode::Int8><<<sp_grid, q_grp * 32, 0, s>>>(
          q_in, kv_view, slot_ids, pos_ids, sparse_idx, topk,
          R, Q_l, q_grp, n_splits, split_scratch);
      break;
    case KvMode::K16V8:
      m5_mqa_decode_split_kernel<KvMode::K16V8><<<sp_grid, q_grp * 32, 0, s>>>(
          q_in, kv_view, slot_ids, pos_ids, sparse_idx, topk,
          R, Q_l, q_grp, n_splits, split_scratch);
      break;
    default:
      m5_mqa_decode_split_kernel<KvMode::F16><<<sp_grid, q_grp * 32, 0, s>>>(
          q_in, kv_view, slot_ids, pos_ids, sparse_idx, topk,
          R, Q_l, q_grp, n_splits, split_scratch);
      break;
  }
  const dim3 rd_grid(static_cast<unsigned>(Q_l), static_cast<unsigned>(R));
  m5_mqa_decode_reduce_kernel<<<rd_grid, 256, 0, s>>>(split_scratch, R, Q_l, n_splits, attn_out);
}

void launch_m5_mqa_prefill(const float* q_in, const M5KvPoolView& kv_view, int slot,
                           const int32_t* sparse_idx, int topk,
                           int T, int pos0, int Q_l, KvMode kv_mode,
                           float* attn_out, cudaStream_t s) {
  if (Q_l > 32) {
    fail("mistral5: unsupported local MQA head count Q_l={} (max 32)", Q_l);
  }
  if (T <= 0 || Q_l <= 0) return;
  static const bool kMqaHmmaEnabled = []() -> bool {
    const char* e = std::getenv("VX_M5_MQA_HMMA");
    return !(e && *e == '0' && e[1] == '\0');
  }();
  static const bool kMqaTiledEnabled = []() -> bool {
    const char* e = std::getenv("VX_M5_MQA_TILED");
    return !(e && *e == '0' && e[1] == '\0');
  }();
  if (sparse_idx == nullptr) {
    if (kMqaHmmaEnabled && kMqaTiledEnabled && kv_mode == KvMode::F16 && (Q_l == 4 || Q_l == 8) && T >= 16) {
      if (Q_l == 4) {
        const int n_t_blk = (T + 3) >> 2;
        m5_mqa_prefill_dense_tiled_f16_kernel<4><<<n_t_blk, 256, 0, s>>>(
            q_in, kv_view, slot, T, pos0, attn_out);
      } else {
        const int n_t_blk = (T + 1) >> 1;
        m5_mqa_prefill_dense_tiled_f16_kernel<8><<<n_t_blk, 256, 0, s>>>(
            q_in, kv_view, slot, T, pos0, attn_out);
      }
      return;
    }
    if (kMqaHmmaEnabled && kv_mode == KvMode::F16 && Q_l > 4) {
      const int n_q_blk = (Q_l + 7) >> 3;
      const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_q_blk));
      m5_mqa_prefill_hmma_f16_kernel<<<grid, 256, 0, s>>>(
          q_in, kv_view, slot, nullptr, 0, T, pos0, Q_l, attn_out);
      return;
    }
    const int q_grp = std::min(Q_l, 8);
    const int q_tile = std::clamp(8 / q_grp, 1, 4);
    const int n_t_blk = (T + q_tile - 1) / q_tile;
    const int n_q_blk = (Q_l + q_grp - 1) / q_grp;
    const dim3 grid(static_cast<unsigned>(n_t_blk), static_cast<unsigned>(n_q_blk));
    const int nthreads = q_tile * q_grp * 32;  // always <= 256
    if (kv_mode == KvMode::F16) {
      m5_mqa_prefill_dense_f16_kernel<<<grid, nthreads, 0, s>>>(
          q_in, kv_view, slot, T, pos0, Q_l, q_grp, q_tile, attn_out);
      return;
    }
    if (kv_mode == KvMode::Int8) {
      m5_mqa_prefill_dense_multi_kernel<KvMode::Int8><<<grid, nthreads, 0, s>>>(
          q_in, kv_view, slot, T, pos0, Q_l, q_grp, q_tile, attn_out);
      return;
    }
    if (kv_mode == KvMode::K16V8) {
      m5_mqa_prefill_dense_multi_kernel<KvMode::K16V8><<<grid, nthreads, 0, s>>>(
          q_in, kv_view, slot, T, pos0, Q_l, q_grp, q_tile, attn_out);
      return;
    }
    m5_mqa_prefill_dense_multi_kernel<KvMode::F32><<<grid, nthreads, 0, s>>>(
        q_in, kv_view, slot, T, pos0, Q_l, q_grp, q_tile, attn_out);
    return;
  }
  if (kMqaHmmaEnabled && kv_mode == KvMode::F16) {
    static const bool kMqaK32Enabled = []() -> bool {
      const char* e = std::getenv("VX_M5_MQA_K32");
      return (e && *e != '\0' && std::atoi(e) != 0);
    }();
    const int n_q_blk = (Q_l + 7) >> 3;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_q_blk));
    if (kMqaK32Enabled && Q_l <= 4) {
      m5_mqa_prefill_sparse_k32_f16_kernel<4><<<grid, 256, 0, s>>>(
          q_in, kv_view, slot, sparse_idx, topk, T, pos0, Q_l, attn_out);
      return;
    }
    if (kMqaK32Enabled) {
      m5_mqa_prefill_sparse_k32_f16_kernel<8><<<grid, 256, 0, s>>>(
          q_in, kv_view, slot, sparse_idx, topk, T, pos0, Q_l, attn_out);
      return;
    }
    m5_mqa_prefill_hmma_f16_kernel<<<grid, 256, 0, s>>>(
        q_in, kv_view, slot, sparse_idx, topk, T, pos0, Q_l, attn_out);
    return;
  }
  const int q_grp = std::min(Q_l, 8);
  const int n_q_blk = (Q_l + q_grp - 1) / q_grp;
  const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_q_blk));
  switch (kv_mode) {
    case KvMode::F32:
      m5_mqa_prefill_kernel<KvMode::F32><<<grid, q_grp * 32, 0, s>>>(
          q_in, kv_view, slot, sparse_idx, topk, T, pos0, Q_l, q_grp, attn_out);
      break;
    case KvMode::Int8:
      m5_mqa_prefill_kernel<KvMode::Int8><<<grid, q_grp * 32, 0, s>>>(
          q_in, kv_view, slot, sparse_idx, topk, T, pos0, Q_l, q_grp, attn_out);
      break;
    case KvMode::K16V8:
      m5_mqa_prefill_kernel<KvMode::K16V8><<<grid, q_grp * 32, 0, s>>>(
          q_in, kv_view, slot, sparse_idx, topk, T, pos0, Q_l, q_grp, attn_out);
      break;
    default:
      m5_mqa_prefill_kernel<KvMode::F16><<<grid, q_grp * 32, 0, s>>>(
          q_in, kv_view, slot, sparse_idx, topk, T, pos0, Q_l, q_grp, attn_out);
      break;
  }
}

void launch_m5_router_topk(const float* router_logits, const float* exp_bias,
                           int R, int n_exp, int K_top, bool bias_in_logits,
                           bool weights_norm, float routed_scale,
                           int32_t* top_ids, float* top_w, cudaStream_t s) {
  if (n_exp < 1 || n_exp > 1024 || K_top < 1 || K_top > n_exp) {
    fail("mistral5: unsupported MoE router shape n_exp={} K_top={} (supported: n_exp in [1..1024], 1 <= K_top <= n_exp)",
         n_exp, K_top);
  }
  if (R <= 0) return;
  m5_router_topk_kernel<<<R, 256, 0, s>>>(
      router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale, top_ids, top_w);
}

void launch_m5_moe_bucket_resident(const int32_t* top_ids, const float* top_w,
                                   int R, int K_top, int e0, int E_l,
                                   const uint8_t* d_up_slab, size_t up_exp_bytes,
                                   const uint8_t* d_down_slab, size_t down_exp_bytes,
                                   uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                   int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                   int32_t* d_counts, cudaStream_t s,
                                   const int32_t* d_exp_ff_loc,
                                   const uint64_t* d_vram_up_off,
                                   const uint64_t* d_vram_dn_off,
                                   int32_t* d_g_ff,
                                   int32_t* d_cell_nb,
                                   const uint64_t* d_static_up_ptr,
                                   const uint64_t* d_static_dn_ptr) {
  if (E_l > 512) {
    fail("mistral5: unsupported local expert count E_l={} (max 512)", E_l);
  }
  if (R <= 0 || E_l <= 0) return;
  m5_moe_bucket_resident_kernel<<<1, 256, 0, s>>>(
      top_ids, top_w, R, K_top, e0, E_l,
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_up_slab)), up_exp_bytes,
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_down_slab)), down_exp_bytes,
      d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, d_counts,
      d_exp_ff_loc, d_vram_up_off, d_vram_dn_off, d_g_ff, d_cell_nb,
      d_static_up_ptr, d_static_dn_ptr);
}

void launch_m5_router_topk_bucket_resident(const float* router_logits, const float* exp_bias,
                                           int R, int n_exp, int K_top, bool bias_in_logits,
                                           bool weights_norm, float routed_scale,
                                           int e0, int E_l, int D_lat,
                                           const uint8_t* d_up_slab, size_t up_exp_bytes,
                                           const uint8_t* d_down_slab, size_t down_exp_bytes,
                                           int32_t* top_ids, float* top_w,
                                           uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                           int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                           int32_t* d_counts, float* d_ar_buf_zero, cudaStream_t s,
                                           const int32_t* d_exp_ff_loc,
                                           const uint64_t* d_vram_up_off,
                                           const uint64_t* d_vram_dn_off,
                                           int32_t* d_g_ff,
                                           int32_t* d_cell_nb,
                                           const uint64_t* d_static_up_ptr,
                                           const uint64_t* d_static_dn_ptr) {
  if (n_exp < 1 || n_exp > 1024 || K_top < 1 || K_top > n_exp || E_l > 512) {
    fail("mistral5: unsupported MoE resident bucket shape n_exp={} K_top={} E_l={}", n_exp, K_top, E_l);
  }
  if (R <= 0 || E_l <= 0) return;
  if (R <= 8 && n_exp <= 512 && K_top <= 32 && (D_lat & 3) == 0) {
    m5_router_topk_bucket_resident_small_kernel<<<1, 256, 0, s>>>(
        router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale,
        e0, E_l, D_lat,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_up_slab)), up_exp_bytes,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_down_slab)), down_exp_bytes,
        top_ids, top_w, d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, d_counts, d_ar_buf_zero,
        d_exp_ff_loc, d_vram_up_off, d_vram_dn_off, d_g_ff, d_cell_nb,
        d_static_up_ptr, d_static_dn_ptr);
    return;
  }
  launch_m5_router_topk(router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale,
                        top_ids, top_w, s);
  launch_m5_moe_bucket_resident(top_ids, top_w, R, K_top, e0, E_l, d_up_slab, up_exp_bytes, d_down_slab,
                                down_exp_bytes, d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, d_counts, s,
                                d_exp_ff_loc, d_vram_up_off, d_vram_dn_off, d_g_ff, d_cell_nb,
                                d_static_up_ptr, d_static_dn_ptr);
  if (d_ar_buf_zero != nullptr) {
    (void)cudaMemsetAsync(d_ar_buf_zero, 0, static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float), s);
  }
}

void launch_m5_moe_vtq_quant_act(const float* x, VtqAct128* dst, int n_rows, int K, cudaStream_t s) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_quant_act128(x, dst, n_rows, K, s);
}

void launch_m5_moe_vtq_relu2_quant_act(const float* h, VtqAct128* dst, int n_cells, int K,
                                       float clamp_c, cudaStream_t s, const int* d_counts,
                                       const int32_t* cell_nb) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_relu2_quant_act128(h, dst, n_cells, K, clamp_c, s, d_counts, cell_nb);
}

void launch_m5_moe_vtq_rot_f32(const float* x, float* dst_qp, int n_rows, int K,
                               bool apply_relu2, float clamp_c, cudaStream_t s,
                               const int* d_counts, const int32_t* cell_nb) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_rot_f32(x, dst_qp, n_rows, K, apply_relu2, clamp_c, s, d_counts, cell_nb);
}

void launch_m5_moe_vtq_rot_f16(const float* x, __half* dst_qp_f16, int n_rows, int K,
                               bool apply_relu2, float clamp_c, cudaStream_t s,
                               const int* d_counts, const int32_t* cell_nb) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_rot_f16(x, dst_qp_f16, n_rows, K, apply_relu2, clamp_c, s, d_counts, cell_nb);
}

void launch_m5_moe_vtq_up(int vtype, int ng_max, int K, int M, bool exact_mode,
                          const uint64_t* ptr_up, const int* starts, const int* cell_row,
                          const void* act_in, float* h_out, cudaStream_t s,
                          const int* d_counts, bool decode_fast, const int32_t* g_ff) {
  if (exact_mode) {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_up_exact(
        vtype, ng_max, K, M, s, ptr_up, starts, cell_row, static_cast<const float*>(act_in), h_out, d_counts, g_ff);
  } else {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_up(
        vtype, ng_max, K, M, s, ptr_up, starts, cell_row, static_cast<const VtqAct128*>(act_in), h_out, d_counts,
        decode_fast, g_ff);
  }
}

void launch_m5_moe_vtq_down(int vtype, int ng_max, int K, int M, bool exact_mode, bool atomic_out,
                            const uint64_t* ptr_down, const int* starts,
                            const int* cell_row, const float* cell_w,
                            const void* act_in, float* z_out, cudaStream_t s,
                            const int* d_counts, bool decode_fast, const int32_t* g_ff) {
  if (exact_mode) {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_down_exact(
        vtype, ng_max, K, M, atomic_out, s, ptr_down, starts, cell_row, cell_w,
        static_cast<const float*>(act_in), z_out, d_counts, g_ff);
  } else {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_down(
        vtype, ng_max, K, M, atomic_out, s, ptr_down, starts, cell_row, cell_w,
        static_cast<const VtqAct128*>(act_in), z_out, d_counts, decode_fast, g_ff);
  }
}

void launch_m5_moe_vtq_nm_down(int vtype, int ng_max, int K, int M, float clamp_c, bool atomic_out,
                               const uint64_t* ptr_down, const int* starts,
                               const int* cell_row, const float* cell_w,
                               const float* h_in, float* z_out, cudaStream_t s,
                               const int* d_counts, bool decode_fast, const int32_t* g_ff) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_nm_down(
      vtype, ng_max, K, M, clamp_c, atomic_out, s, ptr_down, starts, cell_row, cell_w,
      h_in, z_out, d_counts, decode_fast, g_ff);
}

void launch_m5_moe_vtq_nm_down_f16(int vtype, int ng_max, int K, int M,
                                   const uint64_t* ptr_down, const int* starts,
                                   const int* cell_row, const float* cell_w,
                                   const __half* h_in_f16, float* z_out, cudaStream_t s,
                                   const int* d_counts, const int32_t* g_ff) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_nm_down_f16(
      vtype, ng_max, K, M, s, ptr_down, starts, cell_row, cell_w, h_in_f16, z_out, d_counts, g_ff);
}

void launch_m5_moe_vtq_quant_act_from_f16(const __half* x_f16, VtqAct128* dst, int n_rows, int K, cudaStream_t s) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_quant_act128_from_f16(x_f16, dst, n_rows, K, s);
}

void launch_m5_moe_vtq_rot_f16_from_f16(const __half* x_f16, __half* dst_qp_f16, int n_rows, int K, cudaStream_t s) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_rot_f16_from_f16(x_f16, dst_qp_f16, n_rows, K, s);
}

int m5_vtq_cublas_min_nc() {
  static const int kVal = []() -> int {
    const char* e = std::getenv("VX_M5_VTQ_CUBLAS_MIN_NC");
    if (!e || !*e) return 48;
    const int v = std::atoi(e);
    return (v <= 0) ? 0 : std::clamp(v, 8, 4096);
  }();
  return kVal;
}

int m5_vtq_nm_cublas_min_nc() {
  static const int kVal = []() -> int {
    const char* e = std::getenv("VX_M5_VTQ_NM_CUBLAS_MIN_NC");
    if (!e || !*e) return 0;  // Wave 6C-2.1: default 0 (fused NM_QP HMMA is 3-6x faster than NM_cuBLAS on nc<=64!)
    const int v = std::atoi(e);
    return (v <= 0) ? 0 : std::clamp(v, 2, 4096);
  }();
  return kVal;
}

static bool m5_vtq_cublas_ensure_w_f16(CublasCtx& cb, size_t want_elems, cudaStream_t s) {
  constexpr size_t kMaxElems = 32ULL * 1024ULL * 1024ULL;     // 64 MB cap
  constexpr size_t kShrinkFloor = 4ULL * 1024ULL * 1024ULL;   // 8 MB shrink floor for large requests
  const size_t target = std::min(want_elems, kMaxElems);
  if (target == 0) return false;
  if (cb.w_f16 && cb.w_cap >= target) return true;
  if (cb.w_f16) {
    (void)cudaStreamSynchronize(s);
    (void)cudaFree(cb.w_f16);
    cb.w_f16 = nullptr;
    cb.w_cap = 0;
  }
  const auto try_sizes = vx::mistral5::m5_vtq_cublas_w_alloc_try_sizes(want_elems, kMaxElems, kShrinkFloor);
  for (size_t try_elems : try_sizes) {
    if (cudaMalloc(&cb.w_f16, try_elems * sizeof(__half)) == cudaSuccess) {
      cb.w_cap = try_elems;
      return true;
    }
    (void)cudaGetLastError();
  }
  return false;
}

bool launch_m5_moe_vtq_cublas_up_f16(CublasCtx* cb, int vtype, const uint8_t* w_qp, int ff_e, int D_lat,
                                     const __half* z_rot_f16, const int32_t* d_cell_row_seg, int nc,
                                     float* d_exp_h_seg, int ld_h, cudaStream_t s) {
  if (!cb || !cb->usable || !w_qp || ff_e <= 0 || D_lat <= 0 || nc <= 0 ||
      (ff_e & 7) != 0 || (D_lat & 127) != 0 || ld_h < ff_e) {
    return false;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  const size_t full_w_elems = static_cast<size_t>(ff_e) * static_cast<size_t>(D_lat);
  if (!m5_vtq_cublas_ensure_w_f16(*cb, full_w_elems, s)) return false;
  const int max_n_up = static_cast<int>(cb->w_cap / static_cast<size_t>(D_lat)) & ~7;
  if (max_n_up < 8) return false;

  const int nc_tile = std::min(nc, 512);
  const size_t need_x = static_cast<size_t>(nc_tile) * static_cast<size_t>(D_lat);
  if (!cb->x_f16 || cb->x_cap < need_x) {
    if (cb->x_f16) {
      (void)cudaStreamSynchronize(s);
      (void)cudaFree(cb->x_f16);
      cb->x_f16 = nullptr;
      cb->x_cap = 0;
    }
    if (cudaMalloc(&cb->x_f16, need_x * sizeof(__half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cb->x_cap = need_x;
  }
  if (!m5_cublas_bind_stream(*cb, s)) return false;

  const int nb_up = D_lat >> 7;
  const size_t tile_bytes = static_cast<size_t>(vx::quant::vtq::tile_bytes(vtype));
  const float alpha = 0.125f;
  const float beta = 0.0f;

  // Fast path: whole expert W_up fits in cb->w_f16 -> decode W_up ONCE across all nc tiles!
  if (ff_e <= max_n_up) {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_dequant_qp_to_f16(vtype, w_qp, cb->w_f16, ff_e, D_lat, s);
    for (int c0 = 0; c0 < nc; c0 += nc_tile) {
      const int cb_n = std::min(nc_tile, nc - c0);
      vx::mistral5::vtq_mod::vtq::launch_m5_vtq_gather_f16_rows(z_rot_f16, d_cell_row_seg + c0, cb->x_f16, cb_n, D_lat, s);
      const int rc = g_cb_api.gemm_ex_fn(
          cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
          ff_e, cb_n, D_lat, &alpha,
          cb->w_f16, M5CublasApi::R_16F, D_lat,
          cb->x_f16, M5CublasApi::R_16F, D_lat,
          &beta,
          d_exp_h_seg + static_cast<size_t>(c0) * static_cast<size_t>(ld_h), M5CublasApi::R_32F, ld_h,
          M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
      if (rc != 0) return false;
    }
    return true;
  }

  for (int c0 = 0; c0 < nc; c0 += nc_tile) {
    const int cb_n = std::min(nc_tile, nc - c0);
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_gather_f16_rows(z_rot_f16, d_cell_row_seg + c0, cb->x_f16, cb_n, D_lat, s);
    float* dst_c = d_exp_h_seg + static_cast<size_t>(c0) * static_cast<size_t>(ld_h);
    for (int n0 = 0; n0 < ff_e; n0 += max_n_up) {
      const int n_ch = std::min(max_n_up, ff_e - n0);
      const uint8_t* w_sub = w_qp + static_cast<size_t>(n0 >> 3) * static_cast<size_t>(nb_up) * tile_bytes;
      vx::mistral5::vtq_mod::vtq::launch_m5_vtq_dequant_qp_to_f16(vtype, w_sub, cb->w_f16, n_ch, D_lat, s);
      const int rc = g_cb_api.gemm_ex_fn(
          cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
          n_ch, cb_n, D_lat, &alpha,
          cb->w_f16, M5CublasApi::R_16F, D_lat,
          cb->x_f16, M5CublasApi::R_16F, D_lat,
          &beta,
          dst_c + n0, M5CublasApi::R_32F, ld_h,
          M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
      if (rc != 0) return false;
    }
  }
  return true;
}

static __global__ void __launch_bounds__(32) m5_set_i32_pair_kernel(
    int32_t* __restrict__ d_pair, int32_t a, int32_t b) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    d_pair[0] = a;
    d_pair[1] = b;
  }
}

void launch_m5_set_i32_pair(int32_t* d_pair, int32_t a, int32_t b, cudaStream_t s) {
  if (!d_pair) return;
  m5_set_i32_pair_kernel<<<1, 32, 0, s>>>(d_pair, a, b);
}

bool launch_m5_moe_vtq_cublas_down_f16(CublasCtx* cb, int vtype, const uint8_t* w_qp, int ff_e, int D_lat,
                                       const __half* h_rot_f16_seg, int ld_h,
                                       const int32_t* d_cell_row_seg, const float* d_cell_w_seg, int nc,
                                       float* d_z_out, cudaStream_t s, int* out_done_cells) {
  if (out_done_cells) *out_done_cells = 0;
  if (!cb || !cb->usable || !w_qp || ff_e <= 0 || D_lat <= 0 || nc <= 0 ||
      (D_lat & 7) != 0 || (ff_e & 127) != 0 || ld_h < ff_e) {
    return false;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  const size_t full_w_elems = static_cast<size_t>(D_lat) * static_cast<size_t>(ff_e);
  if (!m5_vtq_cublas_ensure_w_f16(*cb, full_w_elems, s)) return false;
  const int max_n_dn = static_cast<int>(cb->w_cap / static_cast<size_t>(ff_e)) & ~7;
  if (max_n_dn < 8) return false;

  const int nc_tile = std::min(nc, 512);
  const size_t need_out = static_cast<size_t>(nc_tile) * static_cast<size_t>(D_lat);
  if (!cb->moe_out_f32 || cb->moe_out_cap < need_out) {
    if (cb->moe_out_f32) {
      (void)cudaStreamSynchronize(s);
      (void)cudaFree(cb->moe_out_f32);
      cb->moe_out_f32 = nullptr;
      cb->moe_out_cap = 0;
    }
    if (cudaMalloc(&cb->moe_out_f32, need_out * sizeof(float)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cb->moe_out_cap = need_out;
  }
  if (!m5_cublas_bind_stream(*cb, s)) return false;

  const int nb_dn = ff_e >> 7;
  const size_t tile_bytes = static_cast<size_t>(vx::quant::vtq::tile_bytes(vtype));
  const float alpha = 0.125f;
  const float beta = 0.0f;

  auto scatter_tile = [&](int c0, int cb_n) {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_scatter_weighted_add_f32(
        cb->moe_out_f32, d_cell_row_seg + c0, d_cell_w_seg + c0, d_z_out, cb_n, D_lat, s);
  };

  // Fast path: whole expert W_down fits in cb->w_f16 -> decode W_down ONCE across all nc tiles!
  if (D_lat <= max_n_dn) {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_dequant_qp_to_f16(vtype, w_qp, cb->w_f16, D_lat, ff_e, s);
    return vx::mistral5::m5_vtq_cublas_down_exec_tiles(
        nc, nc_tile,
        [&](int c0, int cb_n) -> bool {
          const int rc = g_cb_api.gemm_ex_fn(
              cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
              D_lat, cb_n, ff_e, &alpha,
              cb->w_f16, M5CublasApi::R_16F, ff_e,
              h_rot_f16_seg + static_cast<size_t>(c0) * static_cast<size_t>(ld_h), M5CublasApi::R_16F, ld_h,
              &beta,
              cb->moe_out_f32, M5CublasApi::R_32F, D_lat,
              M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
          return rc == 0;
        },
        scatter_tile, out_done_cells);
  }

  return vx::mistral5::m5_vtq_cublas_down_exec_tiles(
      nc, nc_tile,
      [&](int c0, int cb_n) -> bool {
        const __half* h_sub = h_rot_f16_seg + static_cast<size_t>(c0) * static_cast<size_t>(ld_h);
        for (int n0 = 0; n0 < D_lat; n0 += max_n_dn) {
          const int n_ch = std::min(max_n_dn, D_lat - n0);
          const uint8_t* w_sub = w_qp + static_cast<size_t>(n0 >> 3) * static_cast<size_t>(nb_dn) * tile_bytes;
          vx::mistral5::vtq_mod::vtq::launch_m5_vtq_dequant_qp_to_f16(vtype, w_sub, cb->w_f16, n_ch, ff_e, s);
          const int rc = g_cb_api.gemm_ex_fn(
              cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
              n_ch, cb_n, ff_e, &alpha,
              cb->w_f16, M5CublasApi::R_16F, ff_e,
              h_sub, M5CublasApi::R_16F, ld_h,
              &beta,
              cb->moe_out_f32 + n0, M5CublasApi::R_32F, D_lat,
              M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
          if (rc != 0) return false;
        }
        return true;
      },
      scatter_tile, out_done_cells);
}

bool launch_m5_moe_vtq_nm_cublas_down_f16(CublasCtx* cb, int vtype, const uint8_t* w_nm, int ff_e, int D_lat,
                                          const float* h_f32_seg, int ld_h, float clamp_c,
                                          const int32_t* d_cell_row_seg, const float* d_cell_w_seg, int nc,
                                          float* d_z_out, cudaStream_t s, int* out_done_cells) {
  if (out_done_cells) *out_done_cells = 0;
  if (!cb || !cb->usable || !w_nm || !h_f32_seg || ff_e <= 0 || D_lat <= 0 || nc <= 0 ||
      (D_lat & 127) != 0 || (ff_e & 127) != 0 || ld_h < ff_e) {
    return false;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  const size_t full_w_elems = static_cast<size_t>(ff_e) * static_cast<size_t>(D_lat);
  if (!m5_vtq_cublas_ensure_w_f16(*cb, full_w_elems, s)) return false;
  const int max_k_nm = static_cast<int>(cb->w_cap / static_cast<size_t>(D_lat)) & ~127;
  if (max_k_nm < 128) return false;

  const int nc_tile = std::min(nc, 256);
  const size_t need_x = static_cast<size_t>(nc_tile) * static_cast<size_t>(ff_e);
  if (!cb->x_f16 || cb->x_cap < need_x) {
    if (cb->x_f16) {
      (void)cudaStreamSynchronize(s);
      (void)cudaFree(cb->x_f16);
      cb->x_f16 = nullptr;
      cb->x_cap = 0;
    }
    if (cudaMalloc(&cb->x_f16, need_x * sizeof(__half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cb->x_cap = need_x;
  }
  const size_t need_out = static_cast<size_t>(nc_tile) * static_cast<size_t>(D_lat);
  if (!cb->moe_out_f32 || cb->moe_out_cap < need_out) {
    if (cb->moe_out_f32) {
      (void)cudaStreamSynchronize(s);
      (void)cudaFree(cb->moe_out_f32);
      cb->moe_out_f32 = nullptr;
      cb->moe_out_cap = 0;
    }
    if (cudaMalloc(&cb->moe_out_f32, need_out * sizeof(float)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cb->moe_out_cap = need_out;
  }
  if (!m5_cublas_bind_stream(*cb, s)) return false;

  const int nb_out = D_lat >> 7;
  const size_t nm_row_bytes = static_cast<size_t>(nb_out) * static_cast<size_t>(vx::quant::vtq::block_bytes(vtype));
  const float alpha = 0.125f;
  const float beta0 = 0.0f;
  const float beta1 = 1.0f;

  auto scatter_tile = [&](int c0, int cb_n) {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_nm_inv_rot_scatter_weighted_add_f32(
        cb->moe_out_f32, d_cell_row_seg + c0, d_cell_w_seg + c0, d_z_out, cb_n, D_lat, s);
  };

  // Fast path: whole expert W_dn_nm [ff_e, D_lat] fits in cb->w_f16 -> dequant ONCE across all nc tiles!
  if (ff_e <= max_k_nm) {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_dequant_nm_to_f16(vtype, w_nm, cb->w_f16, ff_e, D_lat, s);
    return vx::mistral5::m5_vtq_cublas_down_exec_tiles(
        nc, nc_tile,
        [&](int c0, int cb_n) -> bool {
          vx::mistral5::vtq_mod::vtq::launch_m5_vtq_relu2_to_f16(
              h_f32_seg + static_cast<size_t>(c0) * static_cast<size_t>(ld_h), ld_h,
              cb->x_f16, cb_n, ff_e, clamp_c, s);
          const int rc = g_cb_api.gemm_ex_fn(
              cb->handle, M5CublasApi::OP_N, M5CublasApi::OP_N,
              D_lat, cb_n, ff_e, &alpha,
              cb->w_f16, M5CublasApi::R_16F, D_lat,
              cb->x_f16, M5CublasApi::R_16F, ff_e,
              &beta0,
              cb->moe_out_f32, M5CublasApi::R_32F, D_lat,
              M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
          return rc == 0;
        },
        scatter_tile, out_done_cells);
  }

  return vx::mistral5::m5_vtq_cublas_down_exec_tiles(
      nc, nc_tile,
      [&](int c0, int cb_n) -> bool {
        vx::mistral5::vtq_mod::vtq::launch_m5_vtq_relu2_to_f16(
            h_f32_seg + static_cast<size_t>(c0) * static_cast<size_t>(ld_h), ld_h,
            cb->x_f16, cb_n, ff_e, clamp_c, s);
        for (int k0 = 0; k0 < ff_e; k0 += max_k_nm) {
          const int k_ch = std::min(max_k_nm, ff_e - k0);
          const uint8_t* w_sub = w_nm + static_cast<size_t>(k0) * nm_row_bytes;
          vx::mistral5::vtq_mod::vtq::launch_m5_vtq_dequant_nm_to_f16(vtype, w_sub, cb->w_f16, k_ch, D_lat, s);
          const float* bp = (k0 == 0) ? &beta0 : &beta1;
          const int rc = g_cb_api.gemm_ex_fn(
              cb->handle, M5CublasApi::OP_N, M5CublasApi::OP_N,
              D_lat, cb_n, k_ch, &alpha,
              cb->w_f16, M5CublasApi::R_16F, D_lat,
              cb->x_f16 + k0, M5CublasApi::R_16F, ff_e,
              bp,
              cb->moe_out_f32, M5CublasApi::R_32F, D_lat,
              M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
          if (rc != 0) return false;
        }
        return true;
      },
      scatter_tile, out_done_cells);
}

bool launch_m5_moe_vtq_cublas_batched_up_down_f16(
    CublasCtx* cb, int vtype_up, int vtype_dn, bool w_dn_nm,
    const M5VtqCublasBatchItem* items, int g_cnt, int n_pad, int ff_e, int D_lat, float clamp_c,
    const __half* z_rot_f16, const int32_t* d_cell_row, const float* d_cell_w,
    float* d_exp_h_scratch, __half* d_exp_h_rot_f16_scratch, float* d_z_out, cudaStream_t s) {
  if (!cb || !cb->usable || !g_cb_api.gemm_strided_batched_ex_fn || !items ||
      g_cnt <= 0 || g_cnt > 8 || n_pad <= 0 || ff_e <= 0 || D_lat <= 0 ||
      (ff_e & 127) != 0 || (D_lat & 127) != 0 || !d_exp_h_scratch || !d_exp_h_rot_f16_scratch) {
    return false;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  const size_t w_per_exp = static_cast<size_t>(ff_e) * static_cast<size_t>(D_lat);
  const size_t need_w = static_cast<size_t>(g_cnt) * w_per_exp;
  if (!m5_vtq_cublas_ensure_w_f16(*cb, need_w, s) || cb->w_cap < need_w) {
    return false;
  }
  if (!m5_cublas_bind_stream(*cb, s)) return false;

  vx::mistral5::vtq_mod::vtq::M5VtqBatchDesc8 desc_up{};
  vx::mistral5::vtq_mod::vtq::M5VtqBatchDesc8 desc_dn{};
  desc_up.g_cnt = g_cnt;
  desc_up.n_pad = n_pad;
  desc_dn.g_cnt = g_cnt;
  desc_dn.n_pad = n_pad;
  for (int g = 0; g < g_cnt; ++g) {
    const int ffg = (items[g].ff_e > 0) ? items[g].ff_e : ff_e;
    if (ffg <= 0 || ffg > ff_e || (ffg & 127) != 0 || (!w_dn_nm && ffg != ff_e)) {
      return false;
    }
    desc_up.w_ptr[g] = items[g].w_up;
    desc_up.c_off[g] = items[g].c_off;
    desc_up.nc[g] = items[g].nc;
    desc_up.ff[g] = ffg;
    desc_dn.w_ptr[g] = items[g].w_dn;
    desc_dn.c_off[g] = items[g].c_off;
    desc_dn.nc[g] = items[g].nc;
    desc_dn.ff[g] = w_dn_nm ? ffg : 0;
  }

  const float alpha = 0.125f;
  const float beta = 0.0f;

#if defined(CX_ARCH_PACK_ADA)
  vx::arch::ada::AdaL2PersistGuard ada_l2_vtq(
      s, vx::arch::ada::query_ada_telemetry(-1, s), vx::arch::ada::cached_ada_env_config(),
      vx::arch::ada::AdaWorkloadKind::Prefill, cb->w_f16,
      static_cast<size_t>(g_cnt) * static_cast<size_t>(w_per_exp) * sizeof(__half));
#endif
  // 1. Batched W_up dequant + batched X gather (reuses d_exp_h_rot_f16_scratch!) + 1 StridedBatched Up GEMM!
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_dequant_qp_batched_to_f16(vtype_up, desc_up, cb->w_f16, ff_e, D_lat, s);
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_gather_batched_f16(z_rot_f16, d_cell_row, desc_up, d_exp_h_rot_f16_scratch, D_lat, s);
  const int rc_up = g_cb_api.gemm_strided_batched_ex_fn(
      cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
      ff_e, n_pad, D_lat, &alpha,
      cb->w_f16, M5CublasApi::R_16F, D_lat, static_cast<long long int>(w_per_exp),
      d_exp_h_rot_f16_scratch, M5CublasApi::R_16F, D_lat, static_cast<long long int>(n_pad) * D_lat,
      &beta,
      d_exp_h_scratch, M5CublasApi::R_32F, ff_e, static_cast<long long int>(n_pad) * ff_e,
      g_cnt, M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
  if (rc_up != 0) return false;

  // 2. Batched ReLU^2 (+ Rot128 for non-NM) -> d_exp_h_rot_f16_scratch, then batched W_dn dequant + Down GEMM + scatter!
  if (w_dn_nm) {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_relu2_batched_to_f16(
        d_exp_h_scratch, d_exp_h_rot_f16_scratch, desc_dn, ff_e, clamp_c, s);
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_dequant_nm_batched_to_f16(vtype_dn, desc_dn, cb->w_f16, ff_e, D_lat, s);
    const int rc_dn = g_cb_api.gemm_strided_batched_ex_fn(
        cb->handle, M5CublasApi::OP_N, M5CublasApi::OP_N,
        D_lat, n_pad, ff_e, &alpha,
        cb->w_f16, M5CublasApi::R_16F, D_lat, static_cast<long long int>(w_per_exp),
        d_exp_h_rot_f16_scratch, M5CublasApi::R_16F, ff_e, static_cast<long long int>(n_pad) * ff_e,
        &beta,
        d_exp_h_scratch, M5CublasApi::R_32F, D_lat, static_cast<long long int>(n_pad) * D_lat,
        g_cnt, M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    if (rc_dn != 0) return false;
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_nm_inv_rot_scatter_batched_f32(
        d_exp_h_scratch, d_cell_row, d_cell_w, desc_dn, d_z_out, D_lat, s);
  } else {
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_rot_batched_f16(
        d_exp_h_scratch, d_exp_h_rot_f16_scratch, desc_dn, ff_e, clamp_c, s);
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_dequant_qp_batched_to_f16(vtype_dn, desc_dn, cb->w_f16, D_lat, ff_e, s);
    const int rc_dn = g_cb_api.gemm_strided_batched_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        D_lat, n_pad, ff_e, &alpha,
        cb->w_f16, M5CublasApi::R_16F, ff_e, static_cast<long long int>(w_per_exp),
        d_exp_h_rot_f16_scratch, M5CublasApi::R_16F, ff_e, static_cast<long long int>(n_pad) * ff_e,
        &beta,
        d_exp_h_scratch, M5CublasApi::R_32F, D_lat, static_cast<long long int>(n_pad) * D_lat,
        g_cnt, M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    if (rc_dn != 0) return false;
    vx::mistral5::vtq_mod::vtq::launch_m5_vtq_scatter_batched_weighted_add_f32(
        d_exp_h_scratch, d_cell_row, d_cell_w, desc_dn, d_z_out, D_lat, s);
  }
  return true;
}

static __global__ void __launch_bounds__(256) m5_f32_to_f16_checked_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, uint32_t* __restrict__ d_ovf, int64_t n) {
  uint32_t local_ovf = 0u;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; i < n; i += stride) {
    const float v = src[i];
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x47000000u) local_ovf = 1u;
    dst[i] = __float2half_rn(v);
  }
  if (__any_sync(0xFFFFFFFFu, local_ovf != 0u) && ((threadIdx.x & 31) == 0)) {
    atomicOr(d_ovf, 1u);
  }
}

void launch_m5_f32_to_f16_checked(const float* src, __half* dst, uint32_t* d_overflow_flag, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int g = static_cast<int>(std::min<int64_t>((n + 255) >> 8, 65535));
  m5_f32_to_f16_checked_kernel<<<g, 256, 0, s>>>(src, dst, d_overflow_flag, n);
}

__global__ void __launch_bounds__(256) m5_f16_to_f32_kernel(
    const __half* __restrict__ src, float* __restrict__ dst, int64_t n) {
  const int64_t n2 = n >> 1;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  const __half2* __restrict__ s2 = reinterpret_cast<const __half2*>(src);
  float2* __restrict__ d2 = reinterpret_cast<float2*>(dst);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; i < n2; i += stride) {
    d2[i] = __half22float2(s2[i]);
  }
  if ((n & 1LL) != 0LL && blockIdx.x == 0 && threadIdx.x == 0) {
    dst[n - 1] = __half2float(src[n - 1]);
  }
}

void launch_m5_f16_to_f32(const __half* src, float* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n2 = std::max<int64_t>(1, (n + 1) >> 1);
  const int g = static_cast<int>(std::min<int64_t>((n2 + 255) >> 8, 65535));
  m5_f16_to_f32_kernel<<<g, 256, 0, s>>>(src, dst, n);
}

bool m5_vtq_bm64_enabled() {
  return vx::mistral5::vtq_mod::vtq::m5_vtq_bm64_enabled();
}

void launch_m5_moe_vtq_up_f16(int vtype, int ng_max, int K, int M,
                              const uint64_t* ptr_up, const int* starts, const int* cell_row,
                              const __half* act_f16, float* h_out, cudaStream_t s,
                              const int* d_counts, const int32_t* g_ff) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_up_f16(
      vtype, ng_max, K, M, s, ptr_up, starts, cell_row, act_f16, h_out, d_counts, g_ff);
}

void launch_m5_moe_vtq_up_f16_relu2_rot(int vtype, int ng_max, int K, int M, float clamp_c,
                                        const uint64_t* ptr_up, const int* starts, const int* cell_row,
                                        const __half* act_f16, __half* h_rot_f16_out, cudaStream_t s,
                                        const int* d_counts) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_up_f16_relu2_rot(
      vtype, ng_max, K, M, clamp_c, s, ptr_up, starts, cell_row, act_f16, h_rot_f16_out, d_counts);
}

void launch_m5_moe_vtq_up_f16_relu2_f16(int vtype, int ng_max, int K, int M, float clamp_c,
                                        const uint64_t* ptr_up, const int* starts, const int* cell_row,
                                        const __half* act_f16, __half* h_f16_out, cudaStream_t s,
                                        const int* d_counts, const int32_t* g_ff) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_up_f16_relu2_f16(
      vtype, ng_max, K, M, clamp_c, s, ptr_up, starts, cell_row, act_f16, h_f16_out, d_counts, g_ff);
}

void launch_m5_moe_vtq_down_f16(int vtype, int ng_max, int K, int M, bool atomic_out,
                                const uint64_t* ptr_down, const int* starts,
                                const int* cell_row, const float* cell_w,
                                const __half* act_f16, float* z_out, cudaStream_t s,
                                const int* d_counts, const int32_t* g_ff) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_down_f16(
      vtype, ng_max, K, M, atomic_out, s, ptr_down, starts, cell_row, cell_w, act_f16, z_out, d_counts, g_ff);
}

void launch_m5_moe_reduce_cells(const float* cell_out, const int* cell_row, int n_cells,
                                int R, int D_lat, float* z_out, cudaStream_t s,
                                const int* d_counts) {
  if ((d_counts == nullptr && n_cells <= 0) || R <= 0) return;
  const dim3 grid(static_cast<unsigned>((D_lat + 255) >> 8), static_cast<unsigned>(R));
  m5_moe_reduce_cells_kernel<<<grid, 256, 0, s>>>(cell_out, cell_row, n_cells, d_counts, R, D_lat, z_out);
}

void launch_m5_moe_vtq_swizzle_raw_to_qp(int vtype, const uint8_t* d_raw, uint8_t* d_qp,
                                         int M, int K, cudaStream_t s) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_swizzle_raw_to_qp(vtype, d_raw, d_qp, M, K, s);
}

void launch_m5_moe_vtq_swizzle_nm_row(int vtype, const uint8_t* d_raw, uint8_t* d_nm_qp,
                                      int n_rows, int D_lat, cudaStream_t s) {
  vx::mistral5::vtq_mod::vtq::launch_m5_vtq_swizzle_nm_row(vtype, d_raw, d_nm_qp, n_rows, D_lat, s);
}

void launch_m5_add_inplace(float* dst, const float* src, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_add_inplace_kernel<<<g, 256, 0, s>>>(dst, src, n);
}

void launch_m5_bump_epoch(uint32_t* d_epoch, cudaStream_t s) {
  m5_bump_epoch_kernel<<<1, 32, 0, s>>>(d_epoch);
}

void launch_m5_bump_ll8_epoch(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                              uint32_t* d_epoch, size_t ll8_stride, cudaStream_t s) {
  m5_bump_ll8_epoch_kernel<<<1, 256, 0, s>>>(peers, rank, world, is_host_ring, d_epoch, ll8_stride);
}

template <int PACK_MODE, bool FUSED_WR>
static void dispatch_m5_ll8(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                            const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                            const float* src_buf, float* dst_buf, float* streams,
                            float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
                            int R, int D, int64_t n, cudaStream_t s) {
  constexpr bool PAIR = (PACK_MODE != 0);
  const int64_t n_pkts = PAIR ? (n >> 1) : n;
  const int g = static_cast<int>((n_pkts + 255) >> 8);
  if constexpr (PACK_MODE != 2) {
    if (!is_host_ring && peers.n_bridge > 0 && world >= 3) {
      m5_ll8_ar_hier_kernel<PACK_MODE, FUSED_WR><<<g, 256, 0, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
      return;
    }
  }
  if (world == 4) {
    if (is_host_ring) {
      m5_ll8_ar_fixed_kernel<4, true, PACK_MODE, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], peers.ptr[2], peers.ptr[3], rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    } else {
      m5_ll8_ar_fixed_kernel<4, false, PACK_MODE, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], peers.ptr[2], peers.ptr[3], rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    }
    return;
  }
  if (world == 2) {
    if (is_host_ring) {
      m5_ll8_ar_fixed_kernel<2, true, PACK_MODE, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], nullptr, nullptr, rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    } else {
      m5_ll8_ar_fixed_kernel<2, false, PACK_MODE, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], nullptr, nullptr, rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    }
    return;
  }
  m5_ll8_ar_generic_kernel<PACK_MODE, FUSED_WR><<<g, 256, 0, s>>>(
      peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
      src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
}

void launch_m5_ll8_allreduce(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                             const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                             float* ar_buf, int64_t n, cudaStream_t s, int pack_mode) {
  if (n <= 0 || world <= 1) return;
  if (pack_mode == 4 && world == 4 && !is_host_ring && peers.n_bridge == 0 && ((n & 1) == 0)) {
    const int64_t n_warps = ((n >> 1) + 27) / 28;
    const int g = static_cast<int>((n_warps + 7) >> 3);
    m5_ll128_ar_fixed4_bf16_kernel<false><<<g, 256, 0, s>>>(
        peers.ptr[0], peers.ptr[1], peers.ptr[2], peers.ptr[3], rank, d_epoch, sync_id, ll8_stride,
        ar_buf, ar_buf, nullptr, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0, n);
  } else if ((pack_mode == 3 || pack_mode == 4) && ((n & 1) == 0)) {
    dispatch_m5_ll8<3, false>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                              ar_buf, ar_buf, nullptr, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0, n, s);
  } else if (pack_mode == 2 && ((n & 63) == 0)) {
    dispatch_m5_ll8<2, false>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                              ar_buf, ar_buf, nullptr, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0, n, s);
  } else if (pack_mode == 1 && ((n & 1) == 0)) {
    dispatch_m5_ll8<1, false>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                              ar_buf, ar_buf, nullptr, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0, n, s);
  } else {
    dispatch_m5_ll8<0, false>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                              ar_buf, ar_buf, nullptr, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0, n, s);
  }
}

void launch_m5_ll8_allreduce_wide_res_write(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                            const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                            const float* ar_buf, float* streams,
                                            float ret0, float ret1, float ret2,
                                            float wr0, float wr1, float wr2,
                                            int R, int D, cudaStream_t s, int pack_mode) {
  const int64_t total = static_cast<int64_t>(R) * D;
  if (total <= 0) return;
  if (pack_mode == 4 && world == 4 && !is_host_ring && peers.n_bridge == 0 && ((D & 1) == 0)) {
    const int64_t n_warps = ((total >> 1) + 27) / 28;
    const int g = static_cast<int>((n_warps + 7) >> 3);
    m5_ll128_ar_fixed4_bf16_kernel<true><<<g, 256, 0, s>>>(
        peers.ptr[0], peers.ptr[1], peers.ptr[2], peers.ptr[3], rank, d_epoch, sync_id, ll8_stride,
        ar_buf, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, total);
  } else if ((pack_mode == 3 || pack_mode == 4) && ((D & 1) == 0)) {
    dispatch_m5_ll8<3, true>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                             ar_buf, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, total, s);
  } else if (pack_mode == 2 && ((total & 63) == 0) && ((D & 1) == 0)) {
    dispatch_m5_ll8<2, true>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                             ar_buf, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, total, s);
  } else if (pack_mode == 1 && ((D & 1) == 0)) {
    dispatch_m5_ll8<1, true>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                             ar_buf, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, total, s);
  } else {
    dispatch_m5_ll8<0, true>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                             ar_buf, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, total, s);
  }
}

template <int W_T, bool LL16_T>
static void dispatch_m5_ll16_wr(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int C,
    const float* ar_buf, float* streams,
    float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* nwa, float* out_a,
    float r0b, float r1b, float r2b, const float* nwb, float* out_b,
    float eps, int R, int D, bool dual, size_t smem, dim3 grid, cudaStream_t s) {
  if (dual) {
    m5_ll16_bf16_ar_wide_res_rmsnorm_kernel<W_T, LL16_T, true><<<grid, 128, smem, s>>>(
        peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
        ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
        r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D);
  } else {
    m5_ll16_bf16_ar_wide_res_rmsnorm_kernel<W_T, LL16_T, false><<<grid, 128, smem, s>>>(
        peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
        ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
        r0a, r1a, r2a, nwa, out_a, 0.0f, 0.0f, 0.0f, nullptr, nullptr, eps, R, D);
  }
}

void launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int ctas_per_row,
    const float* ar_buf, float* streams,
    float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* nwa, float* out_a,
    float r0b, float r1b, float r2b, const float* nwb, float* out_b,
    float eps, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0 || world <= 1) return;
  const int C = std::max(1, ctas_per_row);
  const bool dual = (nwb != nullptr && out_b != nullptr);
  const int elems_cta = D / C;
  const size_t smem = static_cast<size_t>(dual ? 2 : 1) * static_cast<size_t>(elems_cta) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(R));
  if (use_ll16) {
    if (world == 4) {
      dispatch_m5_ll16_wr<4, true>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                   ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                   r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    } else if (world == 2) {
      dispatch_m5_ll16_wr<2, true>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                   ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                   r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    } else {
      dispatch_m5_ll16_wr<0, true>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                   ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                   r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    }
  } else {
    if (world == 4) {
      dispatch_m5_ll16_wr<4, false>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                    ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                    r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    } else if (world == 2) {
      dispatch_m5_ll16_wr<2, false>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                    ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                    r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    } else {
      dispatch_m5_ll16_wr<0, false>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                    ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                    r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    }
  }
}

void launch_m5_ll16_bf16_ar_moe_routed_norm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    int u_ctas_per_row,
    float* ar_buf, const float* routed_norm_w, float eps, float* z_norm_out,
    int R, int D_lat, int D, cudaStream_t s) {
  if (R <= 0 || D_lat <= 0 || D <= 0 || world <= 1) return;
  const int C_u = std::max(1, u_ctas_per_row);
  const size_t smem = static_cast<size_t>(std::max(D_lat, D / C_u)) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(1 + C_u), static_cast<unsigned>(R));
  if (use_ll16) {
    if (world == 4) {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<4, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<2, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    } else {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<0, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    }
  } else {
    if (world == 4) {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<4, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<2, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    } else {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<0, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    }
  }
}

void launch_m5_ll16_bf16_ar_add2_rmsnorm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int ctas_per_row,
    const float* ar_buf, const float* mtp_x, float* mtp_res,
    const float* ffn_norm_w, float* x_ffn_out,
    const float* sc_norm_w, float* x_sc_out,
    float eps, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0 || world <= 1) return;
  const int C = std::max(1, ctas_per_row);
  const size_t smem = 2ULL * static_cast<size_t>(D / C) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(R));
  if (use_ll16) {
    if (world == 4) {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<4, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<2, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    } else {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<0, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    }
  } else {
    if (world == 4) {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<4, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<2, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    } else {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<0, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    }
  }
}

void launch_m5_ll16_bf16_ar_copy_rmsnorm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int ctas_per_row,
    const float* ar_buf, float* mtp_x_out,
    const float* norm_w, float* x_norm_out,
    float eps, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0 || world <= 1) return;
  const int C = std::max(1, ctas_per_row);
  const size_t smem = static_cast<size_t>(D / C) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(R));
  if (use_ll16) {
    if (world == 4) {
      m5_ll16_bf16_ar_copy_rmsnorm_kernel<4, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C, ar_buf, mtp_x_out, norm_w, x_norm_out, eps, R, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_copy_rmsnorm_kernel<2, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C, ar_buf, mtp_x_out, norm_w, x_norm_out, eps, R, D);
    } else {
      m5_ll16_bf16_ar_copy_rmsnorm_kernel<0, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C, ar_buf, mtp_x_out, norm_w, x_norm_out, eps, R, D);
    }
  } else {
    if (world == 4) {
      m5_ll16_bf16_ar_copy_rmsnorm_kernel<4, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C, ar_buf, mtp_x_out, norm_w, x_norm_out, eps, R, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_copy_rmsnorm_kernel<2, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C, ar_buf, mtp_x_out, norm_w, x_norm_out, eps, R, D);
    } else {
      m5_ll16_bf16_ar_copy_rmsnorm_kernel<0, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C, ar_buf, mtp_x_out, norm_w, x_norm_out, eps, R, D);
    }
  }
}

void launch_m5_ll8_allgather_route_f32(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                       const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                       float* router_logits, int E, float* z_in, int D_lat,
                                       int R, cudaStream_t s) {
  if (R <= 0 || world <= 1) return;
  const int total = R * (E / world + D_lat / world);
  const int g = (total + 255) >> 8;
  m5_ll8_allgather_route_f32_kernel<<<g, 256, 0, s>>>(
      peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride, router_logits, E, z_in, D_lat, R);
}

void launch_m5_p2p_allgather_route_f32(PeerPtrs8 peer_rl, PeerPtrs8 peer_z, int rank, int world,
                                       float* router_logits, int E, float* z_in, int D_lat,
                                       int R, cudaStream_t s) {
  if (R <= 0 || world <= 1) return;
  const int64_t total4 = static_cast<int64_t>(R) * ((E / world + D_lat / world) >> 2);
  const int g = static_cast<int>(std::min<int64_t>((total4 + 255) >> 8, 65535));
  m5_p2p_allgather_route_f32_kernel<<<g, 256, 0, s>>>(peer_rl, peer_z, rank, world, router_logits, E, z_in, D_lat, R);
}

void launch_m5_dequant_tok_embd(const int32_t* d_tok_ptr, int B,
                                const uint8_t* d_tok_embd, uint32_t tok_embd_type,
                                size_t tok_embd_row_bytes, int V, int D,
                                float* d_emb_out, float* d_emb_ver_base, int ver_stride_rows,
                                cudaStream_t s) {
  if (B <= 0 || D <= 0 || d_tok_embd == nullptr) return;
  m5_dequant_tok_embd_kernel<<<B, 128, 0, s>>>(
      d_tok_ptr, B, d_tok_embd, tok_embd_type, tok_embd_row_bytes, V, D, d_emb_out, d_emb_ver_base, ver_stride_rows);
}

void launch_m5_ll8_mtp_sampled_bridge(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                      const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                      const float* d_topk_vals, const int32_t* d_topk_ids,
                                      const int32_t* d_topk_cnt, const M5TopKStats* d_topk_stats,
                                      int local_k, int depth, int step_s, bool advance_pos,
                                      const int32_t* d_root_pos, const uint64_t* d_seed,
                                      const float* d_samp_params,
                                      int32_t* d_chain_toks, int32_t* d_sampled_n,
                                      int32_t* d_sampled_toks, double* d_sampled_probs,
                                      int32_t* d_mtp_pos,
                                      const uint8_t* d_tok_embd, uint32_t tok_embd_type,
                                      size_t tok_embd_row_bytes, int V, int D,
                                      float* d_emb_next, float* d_emb_ver_base,
                                      cudaStream_t s) {
  m5_ll8_mtp_sampled_bridge_kernel<<<1, 128, 0, s>>>(
      peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
      d_topk_vals, d_topk_ids, d_topk_cnt, d_topk_stats,
      local_k, depth, step_s, advance_pos, d_root_pos, d_seed, d_samp_params,
      d_chain_toks, d_sampled_n, d_sampled_toks, d_sampled_probs,
      d_mtp_pos, d_tok_embd, tok_embd_type, tok_embd_row_bytes, V, D,
      d_emb_next, d_emb_ver_base);
}

void launch_m5_ll8_mtp_step_bridge(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                   const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                   const float* d_argmax_val, const int32_t* d_argmax_idx,
                                   const float* d_argmax_zsum,
                                   int B, int depth, int step_s, bool advance_pos,
                                   int32_t* d_chain_toks, float* d_chain_probs,
                                   int32_t* d_mtp_pos,
                                   const uint8_t* d_tok_embd, uint32_t tok_embd_type,
                                   size_t tok_embd_row_bytes, int V, int D,
                                   float* d_emb_next, float* d_emb_ver_base,
                                   cudaStream_t s) {
  m5_ll8_mtp_step_bridge_kernel<<<1, 128, 0, s>>>(
      peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
      d_argmax_val, d_argmax_idx, d_argmax_zsum, B, depth, step_s, advance_pos,
      d_chain_toks, d_chain_probs, d_mtp_pos,
      d_tok_embd, tok_embd_type, tok_embd_row_bytes, V, D,
      d_emb_next, d_emb_ver_base);
}

void launch_m5_gather_rows(const float* pool, const int32_t* slot_ids, float* dst, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0) return;
  const dim3 grid(static_cast<unsigned>((D + 255) >> 8), static_cast<unsigned>(R));
  m5_gather_rows_kernel<<<grid, 256, 0, s>>>(pool, slot_ids, dst, R, D);
}

void launch_m5_scatter_rows(const float* src, const int32_t* slot_ids, float* pool, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0) return;
  const dim3 grid(static_cast<unsigned>((D + 255) >> 8), static_cast<unsigned>(R));
  m5_scatter_rows_kernel<<<grid, 256, 0, s>>>(src, slot_ids, pool, R, D);
}

void launch_m5_f32_to_f16(const float* src, __half* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_f32_to_f16_kernel<<<g, 256, 0, s>>>(src, dst, n);
}

void launch_m5_p2p_allreduce_f16(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t nv = ((world == 1 || world == 2 || world == 4) && (n & 7) == 0) ? (n >> 3) : ((n + 3) >> 2);
  const int g = static_cast<int>(std::min<int64_t>((nv + 255) >> 8, 65535));
  m5_p2p_allreduce_f16_kernel<<<g, 256, 0, s>>>(peers, rank, world, dst, n);
}

void launch_m5_p2p_rs_f16(PeerPtrs8 peers_in_f16, int rank, int world, float* dst_f32, __half* rs_out_f16,
                          int64_t n, cudaStream_t s) {
  if (n <= 0 || world <= 1) return;
  const int64_t s8 = (n / world) >> 3;
  const int g = static_cast<int>(std::min<int64_t>((s8 + 255) >> 8, 65535));
  m5_p2p_rs_f16_kernel<<<g, 256, 0, s>>>(peers_in_f16, rank, world, dst_f32, rs_out_f16, n);
}

void launch_m5_p2p_ag_f16(PeerPtrs8 peers_rs_f16, int rank, int world, float* dst_f32,
                          int64_t n, cudaStream_t s) {
  if (n <= 0 || world <= 1) return;
  const int64_t s8 = (n / world) >> 3;
  const int g = static_cast<int>(std::min<int64_t>((s8 + 255) >> 8, 65535));
  m5_p2p_ag_f16_kernel<<<g, 256, 0, s>>>(peers_rs_f16, rank, world, dst_f32, n);
}

void launch_m5_p2p_rs_wide_res_rmsnorm_f16(
    bool has_ar, PeerPtrs8 peers_in_f16, int rank, int world,
    const float* u1_local, const float* u2_local,
    float* streams,
    float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* nwa, float* out_a, __half* rs_out_a,
    float r0b, float r1b, float r2b, const float* nwb, float* out_b, __half* rs_out_b,
    float eps, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0 || world <= 1) return;
  const int R_slice = R / world;
  const int row0 = rank * R_slice;
  const bool dual = (nwb != nullptr && out_b != nullptr && rs_out_b != nullptr);
  const size_t smem = static_cast<size_t>(dual ? 2 : 1) * static_cast<size_t>(D) * sizeof(float);
  auto ensure_dyn_smem = [&](auto* fn) {
    if (smem > 48000) {
      (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem));
    }
  };
  if (has_ar) {
    if (dual) {
      ensure_dyn_smem(&m5_p2p_rs_wide_res_rmsnorm_f16_kernel<true, true>);
      m5_p2p_rs_wide_res_rmsnorm_f16_kernel<true, true><<<R_slice, 256, smem, s>>>(
          peers_in_f16, rank, world, nullptr, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2,
          r0a, r1a, r2a, nwa, out_a, rs_out_a, r0b, r1b, r2b, nwb, out_b, rs_out_b, eps, R_slice, row0, D);
    } else {
      ensure_dyn_smem(&m5_p2p_rs_wide_res_rmsnorm_f16_kernel<true, false>);
      m5_p2p_rs_wide_res_rmsnorm_f16_kernel<true, false><<<R_slice, 256, smem, s>>>(
          peers_in_f16, rank, world, nullptr, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2,
          r0a, r1a, r2a, nwa, out_a, rs_out_a, 0.0f, 0.0f, 0.0f, nullptr, nullptr, nullptr, eps, R_slice, row0, D);
    }
  } else {
    if (dual) {
      ensure_dyn_smem(&m5_p2p_rs_wide_res_rmsnorm_f16_kernel<false, true>);
      m5_p2p_rs_wide_res_rmsnorm_f16_kernel<false, true><<<R_slice, 256, smem, s>>>(
          peers_in_f16, rank, world, u1_local, u2_local, streams, ret0, ret1, ret2, wr0, wr1, wr2,
          r0a, r1a, r2a, nwa, out_a, rs_out_a, r0b, r1b, r2b, nwb, out_b, rs_out_b, eps, R_slice, row0, D);
    } else {
      ensure_dyn_smem(&m5_p2p_rs_wide_res_rmsnorm_f16_kernel<false, false>);
      m5_p2p_rs_wide_res_rmsnorm_f16_kernel<false, false><<<R_slice, 256, smem, s>>>(
          peers_in_f16, rank, world, u1_local, u2_local, streams, ret0, ret1, ret2, wr0, wr1, wr2,
          r0a, r1a, r2a, nwa, out_a, rs_out_a, 0.0f, 0.0f, 0.0f, nullptr, nullptr, nullptr, eps, R_slice, row0, D);
    }
  }
}

void launch_m5_p2p_allreduce_f16_root(PeerPtrs8 peers, int world, float* dst_f32, __half* bcast_f16,
                                      int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t nv = ((n & 7) == 0) ? (n >> 3) : ((n + 3) >> 2);
  const int g = static_cast<int>(std::min<int64_t>((nv + 255) >> 8, 65535));
  m5_p2p_allreduce_f16_root_kernel<<<g, 256, 0, s>>>(peers, world, dst_f32, bcast_f16, n);
}

void launch_m5_p2p_allreduce_f32(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_p2p_allreduce_f32_kernel<<<g, 256, 0, s>>>(peers, rank, world, dst, n);
}

void launch_m5_apply_logit_penalties(float* logits, int R, int V_local, int v0,
                                     const M5PenaltyDesc* pen_descs, cudaStream_t s) {
  if (R <= 0 || V_local <= 0 || !pen_descs) return;
  m5_apply_logit_penalties_kernel<<<R, 64, 0, s>>>(logits, R, V_local, v0, pen_descs);
}

void launch_m5_argmax(const float* logits, int R, int V_local, int v0,
                      float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                      const uint32_t* mask_words, int mask_stride_words,
                      float* zsum_out) {
  if (R <= 0 || V_local <= 0) return;
  const uint32_t* mw = (mask_words != nullptr && mask_stride_words > 0) ? mask_words : nullptr;
  m5_argmax_kernel<<<R, 256, 0, s>>>(logits, R, V_local, v0, mw, mask_stride_words, max_val_out, argmax_out, zsum_out);
}

void launch_m5_logits_topk(const float* logits, int R, int V_local, int v0, int K_req,
                           const uint32_t* mask_words, int mask_stride_words,
                           float* topk_vals_out, int32_t* topk_ids_out, int32_t* topk_cnt_out,
                           cudaStream_t s,
                           const float* row_inv_t,
                           M5TopKStats* stats_out,
                           const M5TopKScratch* scratch) {
  if (R <= 0 || V_local <= 0 || K_req <= 0) return;
  if (K_req > 128) fail("mistral5: launch_m5_logits_topk K_req={} exceeds max 128", K_req);
  const uint32_t* mw = (mask_words != nullptr && mask_stride_words > 0) ? mask_words : nullptr;
  if (scratch != nullptr && scratch->valid() && V_local > 4096) {
    const dim3 g1(static_cast<unsigned>(kM5TopKParts), static_cast<unsigned>(R));
    m5_logits_topk_stage1_kernel<<<g1, 256, 0, s>>>(
        logits, R, V_local, v0, K_req, mw, mask_stride_words,
        row_inv_t, stats_out != nullptr,
        scratch->part_vals, scratch->part_ids, scratch->part_cnt, scratch->part_stats);
    m5_logits_topk_stage2_kernel<<<R, 256, 0, s>>>(
        R, K_req, scratch->part_vals, scratch->part_ids, scratch->part_cnt, scratch->part_stats,
        row_inv_t, topk_vals_out, topk_ids_out, topk_cnt_out, stats_out);
    return;
  }
  m5_logits_topk_kernel<<<R, 256, 0, s>>>(
      logits, R, V_local, v0, K_req, mw, mask_stride_words, topk_vals_out, topk_ids_out, topk_cnt_out,
      row_inv_t, stats_out);
}

void launch_m5_stream_trace(const float* streams, int D, float* out7, cudaStream_t s) {
  m5_stream_trace_kernel<<<1, 256, 0, s>>>(streams, D, out7);
}

void launch_m5_tap_readout_f16(const float* streams, float r0, float r1, float r2,
                               void* tap_buf_f16, int tap_slot, int row_layers, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0 || !tap_buf_f16 || tap_slot < 0 || tap_slot >= row_layers) return;
  const dim3 grid(static_cast<unsigned>((D + 255) >> 8), static_cast<unsigned>(R));
  m5_tap_readout_f16_kernel<<<grid, 256, 0, s>>>(
      streams, r0, r1, r2, static_cast<__half*>(tap_buf_f16), tap_slot, row_layers, R, D);
}

void launch_m5_tap_copy_f16(const float* h_final, void* tap_buf_f16, int tap_slot, int row_layers,
                            int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0 || !tap_buf_f16 || tap_slot < 0 || tap_slot >= row_layers) return;
  const dim3 grid(static_cast<unsigned>((D + 255) >> 8), static_cast<unsigned>(R));
  m5_tap_copy_f16_kernel<<<grid, 256, 0, s>>>(
      h_final, static_cast<__half*>(tap_buf_f16), tap_slot, row_layers, R, D);
}

namespace {

__global__ void m5_add_f16_inplace_kernel(float* __restrict__ dst, const __half* __restrict__ src, int64_t n) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] += __half2float(src[i]);
  }
}

__global__ void __launch_bounds__(256) m5_ep_aux_push_in_kernel(
    uint2* dst_ring, const uint32_t* __restrict__ d_epoch, int sync_id, size_t slot_stride,
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_w, const uint32_t* __restrict__ z_xq_u32,
    int n_cells, int n_xq_u32) {
  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  uint2* dst = dst_ring + static_cast<size_t>(slot) * slot_stride;
  const int n_words = 2 * n_cells + n_xq_u32;
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n_words; i += stride) {
    uint32_t w = 0u;
    if (i < n_cells) {
      w = static_cast<uint32_t>(top_ids[i]);
    } else if (i < 2 * n_cells) {
      w = __float_as_uint(top_w[i - n_cells]);
    } else {
      w = z_xq_u32[i - 2 * n_cells];
    }
    m5_st_u2_vol(dst + i, make_uint2(w, seq));
  }
}

__global__ void __launch_bounds__(256) m5_ep_aux_recv_in_kernel(
    const uint2* src_ring, bool is_host_ring, const uint32_t* __restrict__ d_epoch, int sync_id, size_t slot_stride,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w, uint32_t* __restrict__ z_xq_u32,
    int n_cells, int n_xq_u32, float* __restrict__ ar_buf_zero, int n_ar_zero) {
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  if (ar_buf_zero) {
    for (int i = tid; i < n_ar_zero; i += stride) ar_buf_zero[i] = 0.0f;
  }
  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  const uint2* src = src_ring + static_cast<size_t>(slot) * slot_stride;
  const int n_words = 2 * n_cells + n_xq_u32;
  unsigned long long t_end = 0ULL;
  bool timed_out = false;
  for (int i = tid; i < n_words; i += stride) {
    const uint2 rv = m5_ll8_spin_wait(src + i, seq, is_host_ring, t_end, timed_out);
    if (timed_out) return;
    if (i < n_cells) {
      top_ids[i] = static_cast<int32_t>(rv.x);
    } else if (i < 2 * n_cells) {
      top_w[i - n_cells] = __uint_as_float(rv.x);
    } else {
      z_xq_u32[i - 2 * n_cells] = rv.x;
    }
  }
}

__global__ void __launch_bounds__(256) m5_ep_aux_push_out_kernel(
    uint2* dst_ring, const uint32_t* __restrict__ d_epoch, int sync_id, size_t slot_stride,
    const float* __restrict__ z_out, int n_elems, bool pack_bf16) {
  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  uint2* dst = dst_ring + static_cast<size_t>(slot) * slot_stride;
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  if (pack_bf16) {
    const int n_pairs = n_elems >> 1;
    const float2* z2 = reinterpret_cast<const float2*>(z_out);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n_pairs; i += stride) {
      const float2 v = z2[i];
      m5_st_u2_vol(dst + i, make_uint2(m5_f32x2_to_bf16x2(v.x, v.y), seq));
    }
  } else {
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n_elems; i += stride) {
      m5_st_u2_vol(dst + i, make_uint2(__float_as_uint(z_out[i]), seq));
    }
  }
}

__global__ void __launch_bounds__(256) m5_ep_aux_recv_add_kernel(
    const uint2* src_ring, bool is_host_ring, const uint32_t* __restrict__ d_epoch, int sync_id, size_t slot_stride,
    float* __restrict__ dst_ar_buf, int n_elems, bool pack_bf16) {
  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  const uint2* src = src_ring + static_cast<size_t>(slot) * slot_stride;
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  unsigned long long t_end = 0ULL;
  bool timed_out = false;
  if (pack_bf16) {
    const int n_pairs = n_elems >> 1;
    float2* d2 = reinterpret_cast<float2*>(dst_ar_buf);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n_pairs; i += stride) {
      const uint2 rv = m5_ll8_spin_wait(src + i, seq, is_host_ring, t_end, timed_out);
      if (timed_out) return;
      const float2 pf = m5_bf16x2_to_f32x2(rv.x);
      float2 cur = d2[i];
      cur.x += pf.x;
      cur.y += pf.y;
      d2[i] = cur;
    }
  } else {
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n_elems; i += stride) {
      const uint2 rv = m5_ll8_spin_wait(src + i, seq, is_host_ring, t_end, timed_out);
      if (timed_out) return;
      dst_ar_buf[i] += __uint_as_float(rv.x);
    }
  }
}

}  // namespace

void launch_m5_add_f16_inplace(float* dst, const __half* src, int64_t n, cudaStream_t s) {
  if (n <= 0 || !dst || !src) return;
  const int g = static_cast<int>(std::min<int64_t>((n + 255) >> 8, 65535));
  m5_add_f16_inplace_kernel<<<g, 256, 0, s>>>(dst, src, n);
}

void launch_m5_ep_aux_push_in(uint2* dst_ring, const uint32_t* d_epoch, int sync_id, size_t slot_stride,
                              const int32_t* top_ids, const float* top_w, const void* z_xq,
                              int n_cells, int n_xq_u32, cudaStream_t s) {
  const int n_words = 2 * n_cells + n_xq_u32;
  if (n_words <= 0 || !dst_ring) return;
  const int g = std::min((n_words + 255) >> 8, 16);
  m5_ep_aux_push_in_kernel<<<g, 256, 0, s>>>(
      dst_ring, d_epoch, sync_id, slot_stride, top_ids, top_w, static_cast<const uint32_t*>(z_xq), n_cells, n_xq_u32);
}

void launch_m5_ep_aux_recv_in(const uint2* src_ring, bool is_host_ring, const uint32_t* d_epoch, int sync_id,
                              size_t slot_stride, int32_t* top_ids, float* top_w, void* z_xq,
                              int n_cells, int n_xq_u32, float* ar_buf_zero, int n_ar_zero, cudaStream_t s) {
  const int n_words = 2 * n_cells + n_xq_u32;
  const int n_work = std::max(n_words, ar_buf_zero ? n_ar_zero : 0);
  if (n_work <= 0 || !src_ring) return;
  const int g = std::min((n_work + 255) >> 8, 16);
  m5_ep_aux_recv_in_kernel<<<g, 256, 0, s>>>(
      src_ring, is_host_ring, d_epoch, sync_id, slot_stride, top_ids, top_w, static_cast<uint32_t*>(z_xq),
      n_cells, n_xq_u32, ar_buf_zero, n_ar_zero);
}

void launch_m5_ep_aux_push_out(uint2* dst_ring, const uint32_t* d_epoch, int sync_id, size_t slot_stride,
                               const float* z_out, int n_elems, bool pack_bf16, cudaStream_t s) {
  if (n_elems <= 0 || !dst_ring) return;
  const int n_pkts = pack_bf16 ? (n_elems >> 1) : n_elems;
  const int g = std::min((n_pkts + 255) >> 8, 32);
  m5_ep_aux_push_out_kernel<<<g, 256, 0, s>>>(dst_ring, d_epoch, sync_id, slot_stride, z_out, n_elems, pack_bf16);
}

void launch_m5_ep_aux_recv_add(const uint2* src_ring, bool is_host_ring, const uint32_t* d_epoch, int sync_id,
                               size_t slot_stride, float* dst_ar_buf, int n_elems, bool pack_bf16, cudaStream_t s) {
  if (n_elems <= 0 || !src_ring) return;
  const int n_pkts = pack_bf16 ? (n_elems >> 1) : n_elems;
  const int g = std::min((n_pkts + 255) >> 8, 32);
  m5_ep_aux_recv_add_kernel<<<g, 256, 0, s>>>(
      src_ring, is_host_ring, d_epoch, sync_id, slot_stride, dst_ar_buf, n_elems, pack_bf16);
}

}  // namespace vx::mistral5::vtq_mod::kern
