#pragma once
// Volta `sm_70` (Tesla V100 16GB/32GB) + Turing `sm_75` + Ampere `sm_80`/`sm_86` FITQ-128 & Multi-Format
// Dense Linear CUDA Kernels for VoltaXceed-Dense (`vxd`).
//
// Four complementary execution tiers for y[M, N] = x[M, K] * W[N, K]^T (+= optional accumulate):
//   1a. `fitq_wmma_gemm_sm70` (M >= 8, N % 16 == 0, Volta `sm_70` / Turing `sm_75` — 125 TFLOPS FP16 Tensor Core on V100!):
//       - Zero-HBM-dequant SMEM-direct 4-step trellis unpack (`decode_4steps_smem`) -> skewed `__half` SMEM tile
//       - Hardware Volta `HMMA.884.F32.F32` (`nvcuda::wmma` `16x16x16` `__half -> float` FP32 accumulator)
//       - `19.4 KiB` SMEM at `MTILE=16` (`4 CTAs = 16 warps/SM` on V100 `96 KiB` SMEM!) for DFlash-2 `B=16` drafting & verify,
//         and `32.1 KiB` SMEM at `MTILE=64` for high-throughput Chunked Prefill!
//   1b. `fitq_imma_gemm_sm86` (M >= 8, N % 16 == 0, Ampere `sm_80` / `sm_86`+):
//       - Double-buffered `cp.async.cg.16B` + INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`.
//   2.  `fitq_dp4a_gemv_sm86` (M = 1..7, any N, `sm_61`+ including V100 `sm_70`):
//       - Low-latency warp-per-row rotated INT8 `dp4a.u32.s32` multi-row GEMV decoding each FITQ weight block once across M rows.
//   3.  `fitq_exact_fp32_gemv` (Exact FP32 rotated activations) + `k_generic_dense_gemv` (F32 / F16 / BF16 / Q8_0 / Q4_0,
//       zero `<cuda_bf16.h>` dependency for pure `sm_70` compatibility).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

#include "core/error.h"
#include "core/ggml_types.h"
#include "gpu/device_ctx.cuh"
#include "kern/arch_policy.cuh"
#include "kern/cublas_loader.h"
#include "kern/fitq_sp.cuh"
#include "arch/ada/ada_nvfp4_e4m3_sm89.cuh"
#include "arch/ada/adapair_s8_imma_sm89.cuh"
#if defined(CX_ARCH_PACK_TURING)
#include "arch/turing/turingq_imma4_sm75.cuh"
#endif
#if defined(CX_ARCH_PACK_HOPPER)
#include "arch/hopper/hopper_kernels.h"
#endif
#if defined(__has_include)
#if __has_include("arch/hopper/hopper_decode_sm90.cuh")
#include "arch/hopper/hopper_decode_sm90.cuh"
#define VX_HAVE_HOPPER_DECODE_SM90_CUH 1
#endif
#endif
#include "kern/gpu_ggml_dequant_sm86.cuh"
#include "kern/gpu_ggml_q4k_mmq_sm70.cuh"
#include "kern/gpu_ggml_q4k_tc_sm70.cuh"
#include "kern/gpu_mxfp8_gemm_sm120.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "kern/gpu_nvfp4_w4a4_sm120.cuh"
#include "kern/gpu_vtq_sm120.cuh"
#include "kern/vtq_splitk_policy.h"
#include "kern/gpu_vtq_sm70.cuh"
#include "kern/gpu_xq_v22.cuh"
#include "arch/ada/ada_xq_fp8_sm89.cuh"
#include "arch/blackwell/bxq_xq_mxfp8_sm120.cuh"
#include "arch/hopper/hxq_wgmma_sm90.cuh"
#include "arch/blackwell/bxq_tcgen05_sm100.cuh"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace axd::kern::gpu {

// Multi-segment output descriptor allowing concatenated FITQ-SP projections (`[wq; wk; wv; wgate]`, `[gate; up]`)
// to write directly into separate contiguous `[M, sub_rows]` destination buffers in a single kernel launch.
struct OutSeg4 {
  float* y[4] = {nullptr, nullptr, nullptr, nullptr};
  int end_row[4] = {0, 0, 0, 0};
  int ldy[4] = {0, 0, 0, 0};
  float scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  const float* row_scales = nullptr;  // Optional per-row FP32 scales (TXQ v1 RowF32)
  int nseg = 1;

  static OutSeg4 single(float* d_y, int N, int ldy_val, float s_val = 1.0f, const float* rs = nullptr) {
    OutSeg4 s;
    s.y[0] = d_y;
    s.end_row[0] = N;
    s.ldy[0] = ldy_val;
    s.scale[0] = s_val;
    s.row_scales = rs;
    s.nseg = 1;
    return s;
  }

  __host__ __device__ __forceinline__ float* ptr(int tok, int g_row) const {
    if (nseg <= 1 || g_row < end_row[0]) {
      return y[0] + static_cast<size_t>(tok) * ldy[0] + g_row;
    }
    if (g_row < end_row[1]) {
      return y[1] + static_cast<size_t>(tok) * ldy[1] + (g_row - end_row[0]);
    }
    if (g_row < end_row[2]) {
      return y[2] + static_cast<size_t>(tok) * ldy[2] + (g_row - end_row[1]);
    }
    return y[3] + static_cast<size_t>(tok) * ldy[3] + (g_row - end_row[2]);
  }

  __host__ __device__ __forceinline__ float scale_at(int g_row) const {
    if (nseg <= 1 || g_row < end_row[0]) return scale[0];
    if (g_row < end_row[1]) return scale[1];
    if (g_row < end_row[2]) return scale[2];
    return scale[3];
  }
};

struct alignas(16) FitqAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];  // 128 signed int8 rotated activations (4 per lane 0..31)
};
static_assert(sizeof(FitqAct128) == 144, "FitqAct128 must be 144 bytes (16B aligned)");

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
  return d;
#else
  int32_t acc = c;
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

// 100%-in-register R_128 = D(s_128) * H_128 forward rotation across 1 warp (32 lanes x 4 floats = 128 elements).
__device__ __forceinline__ void fwht128_sign_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (vx::quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= vx::quant::fitq::kInvSqrt128;
  v1 *= vx::quant::fitq::kInvSqrt128;
  v2 *= vx::quant::fitq::kInvSqrt128;
  v3 *= vx::quant::fitq::kInvSqrt128;
}

// 100%-in-register R_128^T(w_rot) = fwht128(w_rot) * s_128 inverse rotation across 1 warp (32 lanes x 4 floats).
__device__ __forceinline__ void fwht128_inv_sign_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  const uint32_t sm = (vx::quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
  v0 = ((sm & 1u) ? -v0 : v0) * vx::quant::fitq::kInvSqrt128;
  v1 = ((sm & 2u) ? -v1 : v1) * vx::quant::fitq::kInvSqrt128;
  v2 = ((sm & 4u) ? -v2 : v2) * vx::quant::fitq::kInvSqrt128;
  v3 = ((sm & 8u) ? -v3 : v3) * vx::quant::fitq::kInvSqrt128;
}

__device__ __forceinline__ void store_rot128_outputs(
    float v0, float v1, float v2, float v3,
    int r, int b, int nb, int lane,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    FitqAct128* __restrict__ xq_mapped = nullptr,
    bool vtq_adapair = false) {
  if (vtq_r64) {
    vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  } else {
    fwht128_sign_reg(v0, v1, v2, v3, lane);
  }
  if (x_rot_fp32) {
    float* dst_f = x_rot_fp32 + (static_cast<size_t>(r) * nb + b) * 128 + lane * 4;
    dst_f[0] = v0; dst_f[1] = v1; dst_f[2] = v2; dst_f[3] = v3;
    float fsum = v0 + v1 + v2 + v3;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) fsum += __shfl_xor_sync(0xFFFFFFFFu, fsum, m);
    if (lane == 0 && x_sum_fp32) x_sum_fp32[static_cast<size_t>(r) * nb + b] = fsum;
  }
  if (x_rot_f16) {
    auto clamp_f16 = [](float v) { return isfinite(v) ? fminf(65504.0f, fmaxf(-65504.0f, v)) : 0.0f; };
    const int slot = vtq_r64 ? ((((lane >> 2) & 3) << 3) | (((lane >> 4) << 2) | (lane & 3))) : lane;
    __half2* dst_h2 = reinterpret_cast<__half2*>(
        x_rot_f16 + (static_cast<size_t>(r) * nb + b) * 128 + slot * 4);
    dst_h2[0] = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
    dst_h2[1] = __floats2half2_rn(clamp_f16(v2), clamp_f16(v3));
  }
  if (xq || xq_mapped) {
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    if (vtq_r64) {
      if (xq) {
        if (vtq_adapair) {
          auto* dst = reinterpret_cast<vx::arch::ada::AdapairAct128*>(xq) + static_cast<size_t>(r) * nb + b;
          const int ks = vx::arch::ada::adapair_act_kstep(lane);
          const int ui = vx::arch::ada::adapair_act_u32_idx(lane);
          dst->qs[ks][ui] = pack_s8x4(q0, q1, q2, q3);
          if (lane == 0) {
            dst->scale = scale;
          }
        } else {
          auto* dst = reinterpret_cast<vtq_gpu::VtqAct128*>(xq) + static_cast<size_t>(r) * nb + b;
          const int q_dst = (lane >> 2) & 3;
          const int w_dst = ((lane >> 4) << 2) | (lane & 3);
          dst->qs[q_dst][w_dst] = pack_s8x4(q0, q1, q2, q3);
          int32_t s_slice = q0 + q1 + q2 + q3;
          s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 1);
          s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 2);
          s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 16);
          if ((lane & 19) == 0) dst->sum_q[q_dst] = static_cast<int16_t>(s_slice);
          if (lane == 0) {
            dst->scale = scale;
            dst->pad = 0u;
          }
        }
      }
    } else {
      const int32_t packed_q = pack_s8x4(q0, q1, q2, q3);
      int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
      const float fsum = static_cast<float>(lsum);
      if (xq) {
        FitqAct128* dst = xq + static_cast<size_t>(r) * nb + b;
        dst->qs[lane] = packed_q;
        if (lane == 0) {
          dst->scale = scale;
          dst->sum_a = fsum;
        }
      }
      if (xq_mapped) {
        FitqAct128* mdst = xq_mapped + static_cast<size_t>(r) * nb + b;
        mdst->qs[lane] = packed_q;
        if (lane == 0) {
          mdst->scale = scale;
          mdst->sum_a = fsum;
        }
      }
    }
  }
}

static __global__ void __launch_bounds__(256, 4) k_quantize_fitq_act128(
    const float* __restrict__ x, int ldx, int M, int K,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    bool vtq_adapair = false) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  for (int idx = static_cast<int>(blockIdx.x) * nwarps + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * nwarps) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const float* src = x + static_cast<size_t>(r) * ldx + b * 128 + lane * 4;
    store_rot128_outputs(src[0], src[1], src[2], src[3], r, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, nullptr, vtq_adapair);
  }
}

// Fused RMSNorm + In-Register BS=128/2x64 FWHT Rotation + FP16 / INT8 Activation Prep (`D % 128 == 0`):
// Optionally mirrors GPU-quantized `FitqAct128` directly into pinned mapped host RAM + signals zero-WDDM-flush spin word!
static __global__ void __launch_bounds__(256) k_rmsnorm_and_rot128(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, int D, float eps, bool add_unit_offset,
    float* __restrict__ y_opt, int ldy,
    float* __restrict__ y_mapped_opt, int ldm,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    FitqAct128* __restrict__ xq_mapped_opt = nullptr,
    uint32_t* __restrict__ done_cnt_dev = nullptr,
    volatile uint32_t* __restrict__ ready_flag_mapped = nullptr,
    uint32_t ready_tag = 0,
    bool vtq_adapair = false) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  float* ym = y_opt ? (y_opt + static_cast<size_t>(m) * ldy) : nullptr;
  float* mm = y_mapped_opt ? (y_mapped_opt + static_cast<size_t>(m) * ldm) : nullptr;

  float sq = 0.0f;
  if (((D & 3) == 0) && ((ldx & 3) == 0)) {
    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xm);
    for (int i = tid; i < D4; i += 256) {
      const float4 v4 = __ldg(x4 + i);
      sq += v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = xm[i];
      sq += v * v;
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  const int nb = D >> 7;
  const bool vec4 = ((ldx & 3) == 0);
  for (int b = warp; b < nb; b += 8) {
    const int base = b * 128 + lane * 4;
    float v0, v1, v2, v3;
    if (vec4) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xm + base));
      if (w) {
        const float4 wv = __ldg(reinterpret_cast<const float4*>(w + base));
        v0 = xv.x * (inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x));
        v1 = xv.y * (inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y));
        v2 = xv.z * (inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z));
        v3 = xv.w * (inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w));
      } else {
        v0 = xv.x * inv_rms; v1 = xv.y * inv_rms; v2 = xv.z * inv_rms; v3 = xv.w * inv_rms;
      }
      if (ym && ((ldy & 3) == 0)) *reinterpret_cast<float4*>(ym + base) = make_float4(v0, v1, v2, v3);
      else if (ym) { ym[base] = v0; ym[base + 1] = v1; ym[base + 2] = v2; ym[base + 3] = v3; }
      if (mm && ((ldm & 3) == 0)) *reinterpret_cast<float4*>(mm + base) = make_float4(v0, v1, v2, v3);
      else if (mm) { mm[base] = v0; mm[base + 1] = v1; mm[base + 2] = v2; mm[base + 3] = v3; }
    } else {
      float v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float sc = inv_rms;
        if (w) {
          const float wi = w[base + u];
          sc *= (add_unit_offset ? (1.0f + wi) : wi);
        }
        v[u] = xm[base + u] * sc;
        if (ym) ym[base + u] = v[u];
        if (mm) mm[base + u] = v[u];
      }
      v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
    }
    store_rot128_outputs(v0, v1, v2, v3, m, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, xq_mapped_opt, vtq_adapair);
  }

  if (ready_flag_mapped != nullptr) {
    __syncthreads();
    if (tid == 0) {
      __threadfence_system();
      if (gridDim.x == 1u || done_cnt_dev == nullptr) {
        *ready_flag_mapped = ready_tag;
      } else if (atomicAdd(done_cnt_dev, 1u) == (gridDim.x - 1u)) {
        *done_cnt_dev = 0u;
        __threadfence_system();
        *ready_flag_mapped = ready_tag;
      }
    }
  }
}

// Fused PostNorm + Residual Add (+ optional CPU Mapped FFN Partial) + Next Sublayer RMSNorm + In-Register BS=128/2x64 FWHT:
// Eliminates 104 separate kernel launches & 104 global `d_x` read roundtrips per 52-layer step (even during CPU AVX2 offload!).
static __global__ void __launch_bounds__(256) k_postnorm_res_and_rmsnorm_rot128(
    float* __restrict__ res, int ldr,
    const float* __restrict__ sub, int lds,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    const float* __restrict__ next_w, float next_eps,
    int D, bool add_unit_offset,
    float* __restrict__ y_opt, int ldy,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    const float* __restrict__ sub2 = nullptr, int lds2 = 0,
    bool vtq_adapair = false) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* res_m = res + static_cast<size_t>(m) * ldr;
  const float* sub_m = sub + static_cast<size_t>(m) * lds;
  const float* sub2_m = sub2 ? (sub2 + static_cast<size_t>(m) * lds2) : nullptr;
  float* ym = y_opt ? (y_opt + static_cast<size_t>(m) * ldy) : nullptr;
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  const int D4 = D >> 2;

  float inv_post = 1.0f;
  if (post_w) {
    float sq_p = 0.0f;
    const float4* s4 = reinterpret_cast<const float4*>(sub_m);
    const float4* s2_4 = reinterpret_cast<const float4*>(sub2_m);
    for (int i = tid; i < D4; i += 256) {
      float4 gv = __ldg(s4 + i);
      if (s2_4) {
        const float4 c4 = s2_4[i];
        gv.x += c4.x; gv.y += c4.y; gv.z += c4.z; gv.w += c4.w;
      }
      sq_p += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = s_bcast;
  }

  // Pass 2: Update `res_m` in-place AND simultaneously accumulate `sq_next` for the next sublayer's RMSNorm!
  float sq_n = 0.0f;
  float4* r4 = reinterpret_cast<float4*>(res_m);
  const float4* s4 = reinterpret_cast<const float4*>(sub_m);
  const float4* s2_4 = reinterpret_cast<const float4*>(sub2_m);
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      float4 gv = __ldg(s4 + i);
      if (s2_4) {
        const float4 c4 = s2_4[i];
        gv.x += c4.x; gv.y += c4.y; gv.z += c4.z; gv.w += c4.w;
      }
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      r4[i] = make_float4(x0, x1, x2, x3);
      sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    }
  } else {
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      float4 gv = __ldg(s4 + i);
      if (s2_4) {
        const float4 c4 = s2_4[i];
        gv.x += c4.x; gv.y += c4.y; gv.z += c4.z; gv.w += c4.w;
      }
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      r4[i] = make_float4(x0, x1, x2, x3);
      sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  // Pass 3: `res_m` is L1-hot in this exact CTA -> apply `next_w` + FWHT-128/2x64 directly into `d_xq` / `x_rot_f16`!
  const float inv_next = s_bcast;
  const int nb = D >> 7;
  for (int b = warp; b < nb; b += 8) {
    const int base = b * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(res_m + base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next; v1 = xv.y * inv_next; v2 = xv.z * inv_next; v3 = xv.w * inv_next;
    }
    if (ym && ((ldy & 3) == 0)) *reinterpret_cast<float4*>(ym + base) = make_float4(v0, v1, v2, v3);
    else if (ym) { ym[base] = v0; ym[base + 1] = v1; ym[base + 2] = v2; ym[base + 3] = v3; }
    store_rot128_outputs(v0, v1, v2, v3, m, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, nullptr, vtq_adapair);
  }
}

inline void launch_postnorm_res_and_fitq_act(
    cudaStream_t stream,
    float* d_res, int ldr,
    const float* d_sub, int lds,
    const float* d_post_w, float post_eps,
    const float* d_layer_scalar,
    const float* d_next_w, float next_eps,
    int M, int D, bool add_unit_offset,
    float* d_y_opt, int ldy,
    FitqAct128* d_xq, float* d_x_rot_fp32, float* d_x_sum_fp32,
    __half* d_x_rot_f16, bool vtq_r64 = false,
    const float* d_sub2 = nullptr, int lds2 = 0,
    bool allow_adapair = true) {
  if (M <= 0 || D <= 0) return;
  const bool use_ada = allow_adapair && vtq_r64 && vx::arch::ada::device_uses_adapair_s8(-1, stream);
  k_postnorm_res_and_rmsnorm_rot128<<<M, 256, 0, stream>>>(
      d_res, ldr, d_sub, lds, d_post_w, post_eps, d_layer_scalar,
      d_next_w, next_eps, D, add_unit_offset, d_y_opt, ldy,
      d_xq, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, d_sub2, lds2, use_ada);
}

// Fused GeGLU / SwiGLU + In-Register BS=128/2x64 FWHT Rotation + FP16 / INT8 Activation Prep (`n_slice % 128 == 0`):
static __global__ void __launch_bounds__(256, 4) k_glu_activate_and_rot128(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int M, int n_slice, bool is_geglu,
    float* __restrict__ h_out_opt,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    bool vtq_adapair = false) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = n_slice >> 7;
  const int total_blks = M * nb;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  for (int idx = static_cast<int>(blockIdx.x) * nwarps + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * nwarps) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const size_t off = static_cast<size_t>(r) * n_slice + b * 128 + lane * 4;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(up + off));
    auto act_fn = [&](float g) {
      if (is_geglu) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        return 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + kCoeff * g * g * g)));
      }
      return g / (1.0f + expf(-g));
    };
    const float v0 = act_fn(gv.x) * uv.x;
    const float v1 = act_fn(gv.y) * uv.y;
    const float v2 = act_fn(gv.z) * uv.z;
    const float v3 = act_fn(gv.w) * uv.w;
    if (h_out_opt) {
      *reinterpret_cast<float4*>(h_out_opt + off) = make_float4(v0, v1, v2, v3);
    }
    store_rot128_outputs(v0, v1, v2, v3, r, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, nullptr, vtq_adapair);
  }
}

// Fused Multiplicative Sigmoid Attention Gate + In-Register BS=128/2x64 FWHT Rotation (`q_dim % 128 == 0`):
static __global__ void __launch_bounds__(256, 4) k_sigmoid_gate_and_rot128(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int M, int q_dim, bool write_attn_out,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    int ld_gate = 0,
    bool vtq_adapair = false) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = q_dim >> 7;
  const int total_blks = M * nb;
  const size_t gate_stride = (ld_gate > 0) ? static_cast<size_t>(ld_gate) : static_cast<size_t>(q_dim);
  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const size_t off = static_cast<size_t>(r) * q_dim + b * 128 + lane * 4;
    const size_t goff = static_cast<size_t>(r) * gate_stride + b * 128 + lane * 4;
    const float4 av = __ldg(reinterpret_cast<const float4*>(attn_out + off));
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + goff));
    const float v0 = av.x * (1.0f / (1.0f + expf(-gv.x)));
    const float v1 = av.y * (1.0f / (1.0f + expf(-gv.y)));
    const float v2 = av.z * (1.0f / (1.0f + expf(-gv.z)));
    const float v3 = av.w * (1.0f / (1.0f + expf(-gv.w)));
    if (write_attn_out) {
      *reinterpret_cast<float4*>(attn_out + off) = make_float4(v0, v1, v2, v3);
    }
    store_rot128_outputs(v0, v1, v2, v3, r, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, nullptr, vtq_adapair);
  }
}

// Fused Zero-SMEM Split-KV Attention Combine + Optional Sigmoid Gate + In-Register BS=128/2x64 FWHT + FitqAct128 Prep:
// Eliminates `k_flash_spec_combine_{d128,wide}` + `d_attn_out` DRAM roundtrip + `k_quantize_fitq_act128` across all layers!
template <int HEAD_DIM>
static __global__ void __launch_bounds__(256, 4) k_flash_spec_combine_and_rot128(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    int M, int n_head, int n_splits,
    const float* __restrict__ gate, int ld_gate,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    bool vtq_adapair = false) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256 || HEAD_DIM == 512,
                "k_flash_spec_combine_and_rot128 requires HEAD_DIM in {128, 256, 512}");
  constexpr int kBlksPerHead = HEAD_DIM >> 7;
  constexpr size_t kStride4 = static_cast<size_t>(HEAD_DIM) >> 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = n_head * kBlksPerHead;
  const int total_blks = M * nb;
  const size_t gate_stride = (ld_gate > 0) ? static_cast<size_t>(ld_gate) : static_cast<size_t>(n_head * HEAD_DIM);

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const int h = b / kBlksPerHead;
    const int sub_b = b - h * kBlksPerHead;
    const int q_idx = r * n_head + h;
    const size_t ml_base = static_cast<size_t>(q_idx) * static_cast<size_t>(n_splits);

    float g_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
      const float ls = __ldg(part_l + ml_base + s);
      if (ls > 0.0f) g_max = fmaxf(g_max, __ldg(part_m + ml_base + s));
    }
    float g_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* po_base = reinterpret_cast<const float4*>(part_o + ml_base * static_cast<size_t>(HEAD_DIM));
    const size_t col4 = static_cast<size_t>(sub_b) * 32u + static_cast<size_t>(lane);
    for (int s = 0; s < n_splits; ++s) {
      const float ls = __ldg(part_l + ml_base + s);
      if (ls > 0.0f) {
        const float w = __expf(__ldg(part_m + ml_base + s) - g_max);
        g_sum += ls * w;
        if (w > 0.0f) {
          const float4 v = __ldg(po_base + static_cast<size_t>(s) * kStride4 + col4);
          acc.x = __fmaf_rn(v.x, w, acc.x);
          acc.y = __fmaf_rn(v.y, w, acc.y);
          acc.z = __fmaf_rn(v.z, w, acc.z);
          acc.w = __fmaf_rn(v.w, w, acc.w);
        }
      }
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float v0 = acc.x * inv_sum;
    float v1 = acc.y * inv_sum;
    float v2 = acc.z * inv_sum;
    float v3 = acc.w * inv_sum;
    if (gate != nullptr) {
      const size_t goff = static_cast<size_t>(r) * gate_stride + static_cast<size_t>(b) * 128u + lane * 4;
      const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + goff));
      v0 *= 1.0f / (1.0f + expf(-gv.x));
      v1 *= 1.0f / (1.0f + expf(-gv.y));
      v2 *= 1.0f / (1.0f + expf(-gv.z));
      v3 *= 1.0f / (1.0f + expf(-gv.w));
    }
    store_rot128_outputs(v0, v1, v2, v3, r, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, nullptr, vtq_adapair);
  }
}

inline void launch_flash_spec_combine_and_fitq_act(
    cudaStream_t stream,
    const float* d_part_o, const float* d_part_m, const float* d_part_l,
    int M, int n_head, int head_dim, int n_splits,
    const float* d_gate, int ld_gate,
    FitqAct128* d_xq, float* d_x_rot_fp32, float* d_x_sum_fp32,
    __half* d_x_rot_f16, bool vtq_r64 = false, bool allow_adapair = false) {
  if (M <= 0 || n_head <= 0 || n_splits <= 0) return;
  const int total_blks = M * ((n_head * head_dim) >> 7);
  const int grid = std::min(4096, (total_blks + 7) / 8);
  const bool use_ada = allow_adapair && vtq_r64 && vx::arch::ada::device_uses_adapair_s8(-1, stream);
  if (head_dim == 128) {
    k_flash_spec_combine_and_rot128<128><<<grid, 256, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, M, n_head, n_splits, d_gate, ld_gate,
        d_xq, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, use_ada);
  } else if (head_dim == 256) {
    k_flash_spec_combine_and_rot128<256><<<grid, 256, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, M, n_head, n_splits, d_gate, ld_gate,
        d_xq, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, use_ada);
  } else if (head_dim == 512) {
    k_flash_spec_combine_and_rot128<512><<<grid, 256, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, M, n_head, n_splits, d_gate, ld_gate,
        d_xq, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, use_ada);
  }
}

// 1-Launch 32-Warp Fused M=1 FlashAttention (head_dim=128) + In-Register R_128/2x64 + FitqAct128 Quantizer:
//   - Eliminates `d_attn_out` DRAM roundtrip + separate `k_quantize_fitq_act128` launch + 4x warp parallelism
//     per head (`32 warps/CTA = 1024 threads`, 17.3 KiB SMEM) -> 2.11x-3.42x faster on V100 with bit-exact parity!
template <bool KV_INT8, int kWarps>
static __global__ void __launch_bounds__(kWarps * 32) k_flash_tree_attention_d128_rot128_m1(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    const int32_t* __restrict__ prefix_len_ptr,
    const int32_t* __restrict__ block_table,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    bool vtq_adapair) {
  __shared__ alignas(16) float s_q[128];
  __shared__ alignas(16) int8_t s_q_i8[128];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][128];

  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + static_cast<size_t>(h) * 128;
  if (tid < 128) s_q[tid] = __ldg(q_src + tid);
  __syncthreads();

  if constexpr (KV_INT8) {
    if (warp == 0) {
      float qmax = 0.0f;
#pragma unroll
      for (int u = 0; u < 4; ++u) qmax = fmaxf(qmax, fabsf(s_q[u * 32 + lane]));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, off));
      if (lane == 0) s_q_scale = (qmax > 1e-12f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
      const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int d = u * 32 + lane;
        const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, s_q[d] * q_inv)));
        s_q_i8[d] = static_cast<int8_t>(qi);
      }
    }
    __syncthreads();
  }

  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;
  const int pos_m = positions ? positions[0] : eff_prefix_len;
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);

  int32_t qp = 0;
  float q_reg[4];
  float q_attn_scale = attn_scale;
  if constexpr (KV_INT8) {
    q_attn_scale = s_q_scale * attn_scale;
    qp = reinterpret_cast<const int32_t*>(s_q_i8)[lane];
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) q_reg[u] = s_q[u * 32 + lane];
  }

  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * 128;
    float dot = 0.0f;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      const int32_t kw = __ldg(reinterpret_cast<const int32_t*>(kh) + lane);
      int32_t qk_i32 = __dp4a(qp, kw, 0);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
      dot = static_cast<float>(qk_i32) * (__half2float(__ldg(&k_scale_cache[head_idx])) * q_attn_scale);
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * __half2float(__ldg(&v_scale_cache[head_idx]));
      l_sum = l_sum * alpha + beta;

      const int32_t vw = __ldg(reinterpret_cast<const int32_t*>(vh) + lane);
      const char4 vb = *reinterpret_cast<const char4*>(&vw);
      o_acc[0] = __fmaf_rn(beta_vs, static_cast<float>(vb.x), o_acc[0] * alpha);
      o_acc[1] = __fmaf_rn(beta_vs, static_cast<float>(vb.y), o_acc[1] * alpha);
      o_acc[2] = __fmaf_rn(beta_vs, static_cast<float>(vb.z), o_acc[2] * alpha);
      o_acc[3] = __fmaf_rn(beta_vs, static_cast<float>(vb.w), o_acc[3] * alpha);
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
#pragma unroll
      for (int u = 0; u < 4; ++u) dot = __fmaf_rn(q_reg[u], __half2float(__ldg(kh + u * 32 + lane)), dot);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      dot *= attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        o_acc[u] = __fmaf_rn(beta, __half2float(__ldg(vh + u * 32 + lane)), o_acc[u] * alpha);
      }
      m_max = m_new;
    }
  };

  const int ring_mod = kv_ring_cap;
  if (block_table != nullptr) {
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      const int bid = block_table[t >> 4];
      if (bid >= 0) attend_slot((bid << 4) + (t & 15));
    }
  } else if (hist_begin + warp < hist_end) {
    int rel = is_sliding ? ((hist_begin + warp) % ring_mod) : (hist_begin + warp);
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      attend_slot(rel);
      rel += kWarps;
      if (is_sliding && rel >= ring_mod) rel -= ring_mod;
    }
  }

  // Current token (j = 0 for M = 1) handled by warp 0:
  if (warp == 0) {
    const bool visible = tree_mask ? ((tree_mask[0] & 1u) != 0u) : true;
    const int pj = positions ? positions[0] : eff_prefix_len;
    if (visible && pj >= min_pos) {
      int slot = -1;
      if (kv_slots) {
        slot = kv_slots[0];
      } else if (block_table) {
        const int bid = block_table[pj >> 4];
        if (bid >= 0) slot = (bid << 4) + (pj & 15);
      } else {
        slot = is_sliding ? (eff_prefix_len % ring_mod) : eff_prefix_len;
      }
      if (slot >= 0) attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  if constexpr (KV_INT8) {
#pragma unroll
    for (int u = 0; u < 4; ++u) s_out[warp][lane * 4 + u] = o_acc[u];
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) s_out[warp][u * 32 + lane] = o_acc[u];
  }
  __syncthreads();

  if (warp == 0) {
    // Warp-parallel reduction across all 32 partial warps (lane i owns warp i):
    // eliminates the 32-float local `w_scale[32]` array (REG 63 -> ~40, STACK 16 -> 0!).
    const float w_sm = s_sum[lane];
    const float w_mx = (w_sm > 0.0f) ? s_max[lane] : -1e30f;
    float g_max = w_mx;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, off));
    }
    const float ws_raw = (w_sm > 0.0f) ? __expf(w_mx - g_max) : 0.0f;
    float g_sum = w_sm * ws_raw;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      g_sum += __shfl_xor_sync(0xFFFFFFFFu, g_sum, off);
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    s_max[lane] = ws_raw * inv_sum;  // Reuse s_max[32] as normalized per-warp weights!
    __syncwarp();
    float v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int d = lane * 4 + u;
      float val = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) val = __fmaf_rn(s_out[w][d], s_max[w], val);
      v[u] = val;
    }
    if (attn_out) {
      float* dst = attn_out + static_cast<size_t>(h) * 128 + lane * 4;
      dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
    }
    store_rot128_outputs(v[0], v[1], v[2], v[3], /*r=*/0, /*b=*/h, /*nb=*/n_head, lane,
                         xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, nullptr, vtq_adapair);
  }
}

template <bool KV_INT8>
inline void launch_flash_attention_d128_rot128_m1(
    cudaStream_t stream,
    const float* d_q, const void* d_k_cache, const void* d_v_cache,
    int prefix_len, int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_kv_slots, const uint32_t* d_tree_mask,
    float* d_attn_out,
    const __half* d_k_scale, const __half* d_v_scale,
    const int32_t* d_prefix_len_ptr, const int32_t* d_block_table,
    FitqAct128* d_xq, float* d_x_rot_fp32, float* d_x_sum_fp32,
    __half* d_x_rot_f16, bool vtq_r64 = false, bool allow_adapair = false) {
  const bool use_ada = allow_adapair && vtq_r64 && vx::arch::ada::device_uses_adapair_s8(-1, stream);
  k_flash_tree_attention_d128_rot128_m1<KV_INT8, 32><<<static_cast<unsigned>(n_head), 1024, 0, stream>>>(
      d_q, d_k_cache, d_v_cache, prefix_len, n_head, n_head_kv,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out,
      d_k_scale, d_v_scale, d_prefix_len_ptr, d_block_table,
      d_xq, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, use_ada);
}

// ---- SMEM helpers for FITQ-128 4-step decode (shared by Volta WMMA & Ampere IMMA) ----
__device__ __forceinline__ float smem_fitq_d(const uint32_t* sm_u32, bool odd) {
  const uint32_t w0 = sm_u32[0];
  return vx::quant::fitq::f16_to_f32(static_cast<uint16_t>(odd ? (w0 >> 16) : (w0 & 0xFFFFu)));
}

__device__ __forceinline__ uint32_t smem_fitq_w(const uint32_t* sm_u32, bool odd, int i) {
  return __byte_perm(sm_u32[i], sm_u32[i + 1], odd ? 0x7654u : 0x5432u);
}

__device__ __forceinline__ void smem_fitq_w2(
    const uint32_t* sm_u32, bool odd, int wi0, int wi1, uint32_t& c0, uint32_t& c1) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[wi0];
  const uint32_t a1 = sm_u32[wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[wi1];
  const uint32_t b1 = sm_u32[wi1 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
}

__device__ __forceinline__ void smem_fitq_w3(
    const uint32_t* sm_u32, bool odd, int wi0, int wi1, int wi2,
    uint32_t& c0, uint32_t& c1, uint32_t& c2) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[wi0];
  const uint32_t a1 = sm_u32[wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[wi1];
  const uint32_t b1 = sm_u32[wi1 + 1];
  const uint32_t d0 = (wi2 == wi1 + 1) ? b1 : sm_u32[wi2];
  const uint32_t d1 = sm_u32[wi2 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
  c2 = __byte_perm(d0, d1, sel);
}

template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem(const uint32_t* sm_u32, bool odd, int sub, uint32_t (&q)[4]) {
  using namespace vx::quant::fitq;
  if constexpr (FTYPE == kFITQ_T2) {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 10 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      const uint32_t r1 = x * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
    uint32_t xs[4];
    if ((sub & 1) == 0) {
      xs[0] = __funnelshift_l(c1, c0, 12u);
      xs[1] = __funnelshift_l(c1, c0, 24u);
      xs[2] = __funnelshift_l(c2, c1, 4u);
      xs[3] = __funnelshift_l(c2, c1, 16u);
    } else {
      xs[0] = __funnelshift_l(c1, c0, 28u);
      xs[1] = __funnelshift_l(c2, c1, 8u);
      xs[2] = __funnelshift_l(c2, c1, 20u);
      xs[3] = c2;
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
    const uint32_t fw = smem_fitq_w(sm_u32, odd, 6 + sub);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 6 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      x >>= 8;
      const uint32_t A = x * k_fitq0(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else if constexpr (FTYPE == kFITQ_T4) {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t fw = smem_fitq_w(sm_u32, odd, 8 + sub);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const int wf0 = 8 + 3 * (sub >> 1);
    uint32_t f0, f1;
    smem_fitq_w2(sm_u32, odd, wf0 + 0, wf0 + 1, f0, f1);
    uint32_t fv[4];
    if ((sub & 1) == 0) {
      fv[0] = f0 & 0x07070707u;
      fv[1] = (f0 >> 3) & 0x07070707u;
      fv[2] = f1 & 0x07070707u;
      fv[3] = (f1 >> 3) & 0x07070707u;
    } else {
      const uint32_t f2 = smem_fitq_w(sm_u32, odd, wf0 + 2);
      fv[0] = f2 & 0x07070707u;
      fv[1] = (f2 >> 3) & 0x07070707u;
      fv[2] = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
      fv[3] = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
    }
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      q[st] = (cv << 2) + 7u * fv[st];
    }
  }
}

template <int BB>
__host__ __device__ inline constexpr int fitq_w_stride_u32() {
  constexpr int kMaxN16 = (14 + BB + 15) >> 4;
  return ((kMaxN16 & 1) == 0) ? (kMaxN16 * 4 + 4) : (kMaxN16 * 4);
}

// Warp-cooperative coalesced load of `nbytes` (2-byte aligned, e.g. `rem * BB`) into `sm_u32` with zero global over-read.
// Unlocks 100% 32-lane coalesced HBM2/GDDR6 `LDG.E.NC.U32` bursts across 4 consecutive FITQ-128 blocks (`232-264 B/warp`).
__device__ __forceinline__ int stage_fitq_bytes_warp(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (lead && lane == 0) {
    sm_u32[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
  }
  for (int i = first_full + lane; i < nw_full; i += 32) {
    sm_u32[i] = __ldg(s4 + i);
  }
  if ((total & 2) != 0 && lane == 0) {
    sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
  }
  return lead;
}

template <int BB>
__device__ __forceinline__ void stage_fitq_blk_async_16B(
    const uint8_t* src, int wi, uint32_t* dst, uint8_t* lead_out, bool valid_row) {
  if (!valid_row) {
    if (wi == 0) *lead_out = 0;
    if (wi < (fitq_w_stride_u32<BB>() >> 2)) {
      *reinterpret_cast<uint4*>(dst + wi * 4) = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 15u);
  const uint4* s16 = reinterpret_cast<const uint4*>(addr & ~uintptr_t(15));
  const int n16 = (lead + BB + 15) >> 4;
  if (wi == 0) *lead_out = static_cast<uint8_t>(lead);
  if (wi < n16) {
    vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(dst) + wi, s16 + wi);
  }
}

// ---- Tier 1a: Volta `sm_70` (Tesla V100) / Turing `sm_75` FP16 WMMA Tensor Core Direct FITQ-128 GEMM ----
// Tile geometry: `NWARPS * 32` Threads (`NWARPS = 2` -> 32 rows/CTA for 80-SM V100 wave saturation at M<=16;
// `NWARPS = 4` -> 64 rows/CTA) x `MTILE` tokens, double-buffered on BOTH `w` and `x_f16`!
template <int FTYPE, int MTILE, int NWARPS = 4>
struct alignas(16) WmmaDenseSmem {
  static constexpr int BB = vx::quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int W_STRIDE = fitq_w_stride_u32<BB>();
  uint32_t w[2][NWARPS][16][W_STRIDE];
  union {
    __half q_f16[NWARPS][16][40];  // 16 rows x (32 + 8 bank-conflict skew) FP16 weights per warp
    float c_out[NWARPS][16][16];   // 16 rows x 16 tokens FP32 epilogue buffer per warp
  };
  __half x_f16[2][MTILE][136];     // Double-buffered MTILE tokens x (128 + 8 skew) FP16 rotated activations
  uint8_t lead[2][NWARPS][16];
};

template <int FTYPE, int MTILE, int NWARPS = 4>
__global__ void __launch_bounds__(NWARPS * 32, (MTILE <= 16) ? 4 : 2) k_fitq_wmma_gemm_sm70(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const __half* __restrict__ x_rot_f16, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kThreads = NWARPS * 32;
  static constexpr int kCtaRows = NWARPS * 16;
  static constexpr int kMTiles16 = MTILE / 16;
  extern __shared__ __align__(16) uint8_t raw_wmma_smem[];
  auto& sm = *reinterpret_cast<WmmaDenseSmem<FTYPE, MTILE, NWARPS>*>(raw_wmma_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;      // 0..NWARPS-1
  const int lane = tid & 31;      // 0..31
  const int sub_r = lane >> 4;    // 0..1
  const int wi = lane & 15;       // 0..15
  const int dec_row = lane & 15;  // 0..15
  const int dec_hi = lane >> 4;   // 0..1

  const int row_cta = static_cast<int>(blockIdx.x) * kCtaRows;
  const int row_base = row_cta + warp * 16;
  const int m_cta = static_cast<int>(blockIdx.y) * MTILE;
  const int nb = K >> 7;

  auto stage_w = [&](int blk, int buf) {
#pragma unroll
    for (int pr = 0; pr < 8; ++pr) {
      const int r_loc = pr * 2 + sub_r;
      const int g_row = row_base + r_loc;
      const uint8_t* src = weight + static_cast<size_t>(g_row) * rb + static_cast<size_t>(blk) * BB;
      stage_fitq_blk_async_16B<BB>(src, wi, sm.w[buf][warp][r_loc], &sm.lead[buf][warp][r_loc], g_row < N);
    }
  };

  auto stage_x = [&](int blk, int buf) {
    for (int idx = tid; idx < MTILE * 16; idx += kThreads) {
      const int r = idx >> 4;
      const int u = idx & 15;
      const int tok = m_cta + r;
      uint4* dst = reinterpret_cast<uint4*>(&sm.x_f16[buf][r][u * 8]);
      if (tok < M) {
        const uint4* src = reinterpret_cast<const uint4*>(
            x_rot_f16 + (static_cast<size_t>(tok) * nb + blk) * 128 + u * 8);
        vx::gpu::cp_async_cg_16B(dst, src);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  stage_w(0, 0);
  stage_x(0, 0);
  vx::gpu::cp_async_commit();
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_frag[kMTiles16];
#pragma unroll
  for (int mt = 0; mt < kMTiles16; ++mt) {
    nvcuda::wmma::fill_fragment(acc_frag[mt], 0.0f);
  }

  for (int b = 0; b < nb; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < nb) {
      stage_w(b + 1, nxt);
      stage_x(b + 1, nxt);
      vx::gpu::cp_async_commit();
    }

    if (row_base < N) {
      const bool valid_dec_row = (row_base + dec_row) < N;
      const uint8_t ld_dec = sm.lead[cur][warp][dec_row];
      const uint32_t* w_dec = sm.w[cur][warp][dec_row] + (ld_dec >> 2);
      const bool odd_dec = (ld_dec & 2u) != 0;
      const float d16 = valid_dec_row ? (smem_fitq_d(w_dec, odd_dec) * 16.0f) : 0.0f;
      const float bias16 = -Tr::kCentre * d16;

#pragma unroll
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd_dec, 2 * s32 + dec_hi, q);
        __half2* q_dst = reinterpret_cast<__half2*>(&sm.q_f16[warp][dec_row][dec_hi * 16]);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t qw = q[st];
          const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
          const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
          const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
          const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
          q_dst[2 * st + 0] = __floats2half2_rn(f0, f1);
          q_dst[2 * st + 1] = __floats2half2_rn(f2, f3);
        }
        __syncwarp();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag;
          nvcuda::wmma::load_matrix_sync(a_frag, &sm.q_f16[warp][0][ks * 16], 40);
#pragma unroll
          for (int mt = 0; mt < kMTiles16; ++mt) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::load_matrix_sync(b_frag, &sm.x_f16[cur][mt * 16][s32 * 32 + ks * 16], 136);
            nvcuda::wmma::mma_sync(acc_frag[mt], a_frag, b_frag, acc_frag[mt]);
          }
        }
        __syncwarp();
      }
    }

    if (b + 1 < nb) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
  if (row_base < N) {
#pragma unroll
    for (int mt = 0; mt < kMTiles16; ++mt) {
      nvcuda::wmma::store_matrix_sync(&sm.c_out[warp][0][0], acc_frag[mt], 16, nvcuda::wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int idx = step * 32 + lane;
        const int tok_loc = idx >> 4;
        const int r_loc = idx & 15;
        const int g_tok = m_cta + mt * 16 + tok_loc;
        const int g_row = row_base + r_loc;
        if (g_tok < M && g_row < N) {
          const float val = sm.c_out[warp][r_loc][tok_loc] * 0.0625f;
          float* dst = y + static_cast<size_t>(g_tok) * ldy + g_row;
          *dst = accumulate ? (*dst + val) : val;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)weight; (void)rb; (void)N; (void)K; (void)x_rot_f16; (void)M; (void)y; (void)ldy; (void)accumulate;
#endif
}

// ---- Tier 1a-Volta-Direct: Volta `sm_70` Native `FITQ-SP` + `mma.sync.aligned.m8n8k4` Direct-Register Tensor Core (`M = 1..16`) ----
// Ported from VoltaXceed (`dense_tc2_mma.cuh` + `dense_tc2.cuh` + `fitq_sp.cuh`):
//   - ZERO weight shared memory (`0 B`): weights are fetched via `fitq_sp_load1_x4` (`ld.global.cs.nc`), decoded in
//     registers (`fitq_sp_decode1_x4`), converted to exact `__half2` via the `0x6400` trick (`fitq_tc2_code2`), and fed
//     directly into Volta native quadpair `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` (`HMMA.884`)!
//   - 64 output rows per 256-thread CTA (`8` rows/warp), 1 pass (`NP = 1`) for `M = 1..8`, 2 passes (`NP = 2`) for `M = 9..16`.
//   - Software-pipelined HBM2 register prefetching + deterministic `S`-way Split-K (`S <= 8`) for `N <= 16384`,
//     with strict batch invariance (`M = 1` and `M = 16` produce bit-for-bit identical logits on row 0!).

__device__ __forceinline__ float ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__)
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ void tc2_mma_m8n8k4(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, const float (&c)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%12,%13,%14,%15,%16,%17,%18,%19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
#else
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int src_r0 = lane & 0x1d;
  const int src_r1 = src_r0 | 2;
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int src_c = (lane & 0x0e) | (ci & 1) | ((ci & 2) << 3);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] = c[idx0] + fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] = c[idx1] + fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

template <int FTYPE>
__device__ __forceinline__ uint32_t fitq_tc2_code2(uint32_t qv, uint32_t sel) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr uint32_t kBias2 =
      (static_cast<uint32_t>(Tr::kBiasHalfBits) << 16) | static_cast<uint32_t>(Tr::kBiasHalfBits);
  const uint32_t raw = __byte_perm(qv, 0x64646464u, sel);
  __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&kBias2));
  if constexpr (FTYPE == vx::quant::fitq::kFITQ_T4 || FTYPE == vx::quant::fitq::kFITQ_T5) {
    const uint32_t half05 = 0x38003800u;  // exact 0.5f in FP16
    h = __hsub2(h, *reinterpret_cast<const __half2*>(&half05));
  }
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int FTYPE, int NP>
struct alignas(16) FitqSpTcSm70Smem {
  static constexpr int kChunkBlks = 8;  // 8 * 128 = 1024 columns staged per barrier (2x fewer barriers!)
  static constexpr int kPadK = kChunkBlks * 128 + 8;  // 1032 = bank-conflict-free 128-bit LDS.128!
  static constexpr bool kNeedXSum = (FTYPE == vx::quant::fitq::kFITQ_T2 ||
                                     FTYPE == vx::quant::fitq::kFITQ_T2P5 ||
                                     FTYPE == vx::quant::fitq::kFITQ_T3);
  __half x_f16[8 * NP][kPadK];
  float x_sum[kNeedXSum ? (8 * NP) : 1][kChunkBlks];
  int is_last_split;
};

template <int FTYPE, int NP>
__global__ void __launch_bounds__(256, (NP == 1) ? 3 : 2) k_fitq_sp_tc_sm70(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const __half* __restrict__ x_rot_f16, int M,
    OutSeg4 out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kChunkBlks = FitqSpTcSm70Smem<FTYPE, NP>::kChunkBlks;
  static constexpr bool kNeedXSum = FitqSpTcSm70Smem<FTYPE, NP>::kNeedXSum;
  extern __shared__ __align__(16) uint8_t raw_sp_tc_smem[];
  auto& sm = *reinterpret_cast<FitqSpTcSm70Smem<FTYPE, NP>*>(raw_sp_tc_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;           // 0..7 (8 rows per warp -> 64 rows per CTA)
  const int lane = tid & 31;           // 0..31
  const int h = lane >> 4;             // 0..1
  const int qp = (lane >> 2) & 3;      // 0..3 (quadpair)
  const int t4 = lane & 3;             // 0..3
  const int btok = 4 * h + t4;         // 0..7 (B token column in 8-col MMA pass)

  const int n_tiles = (N + 63) >> 6;
  const int nb = K >> 7;
  const int nb_split = (nb >= 8) ? ((nb + 7) >> 3) : ((nb + 3) >> 2);
  const int split_unit = (nb >= 8) ? 8 : 4;
  const int s = static_cast<int>(blockIdx.y);
  const int g0 = (s * nb_split) / S;
  const int g1 = ((s + 1) * nb_split) / S;
  const int b_start = g0 * split_unit;
  const int b_end = min(nb, g1 * split_unit);
  const int max_rg = max(0, (N >> 3) - 1);

  for (int tile = static_cast<int>(blockIdx.x); tile < n_tiles; tile += static_cast<int>(gridDim.x)) {
    const int row0 = tile * 64 + warp * 8;
    const int rg = min(tile * 8 + warp, max_rg);
    const uint8_t* rg_base = weight_sp + static_cast<size_t>(rg) * nb * kTileBytes;

    float acc[NP][8];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;
    }

    for (int b0 = b_start; b0 < b_end; b0 += kChunkBlks) {
      const int rem = min(kChunkBlks, b_end - b0);

      // 1) Preload `kDepth`-deep `[8-row x 1-block]` super-tile ring into registers BEFORE barrier (`STACK:0` across all 6 tiers!):
      static constexpr int kDepth =
          (NP == 1 && (FTYPE == vx::quant::fitq::kFITQ_T2P5 || FTYPE == vx::quant::fitq::kFITQ_T5)) ? 2 : 3;
      fitq_sp::FitqSp8Raw<FTYPE> rb[kDepth];
#pragma unroll
      for (int k = 0; k < kDepth; ++k) {
        if (k < rem) fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b0 + k, lane, rb[k]);
      }

      // 2) Cooperatively stage `8*NP x (rem*128)` FP16 rotated activations into bank-skewed SMEM.
      const int valid_k_u4 = rem << 4;
#pragma unroll
      for (int ld_s = 0; ld_s < 4 * NP; ++ld_s) {
        const int idx = ld_s * 256 + tid;
        const int tok = idx >> 7;
        const int ku4 = idx & 127;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tok < M && ku4 < valid_k_u4) {
          val = __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(tok) * K + b0 * 128) + ku4);
        }
        *reinterpret_cast<uint4*>(&sm.x_f16[tok][ku4 << 3]) = val;
      }
      __syncthreads();

      if constexpr (kNeedXSum) {
        for (int job = warp; job < (8 * NP) * rem; job += 8) {
          const int tok = job / rem;
          const int bj = job - tok * rem;
          float s4 = 0.0f;
          if (tok < M) {
            const __half2* xh2 = reinterpret_cast<const __half2*>(&sm.x_f16[tok][bj * 128 + lane * 4]);
            const float2 f0 = __half22float2(xh2[0]);
            const float2 f1 = __half22float2(xh2[1]);
            s4 = f0.x + f0.y + f1.x + f1.y;
          }
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, mask);
          if (lane == 0) sm.x_sum[tok][bj] = s4;
        }
        __syncthreads();
      }

      // 3) 3-deep software-pipelined register ring (`rb[0..2]`, unrolled by 3 -> static register indices, `STACK:0`!):
      auto consume_one = [&](int bj, const fitq_sp::FitqSp8Raw<FTYPE>& cur) {
        float sc_lo = 0.0f, sc_hi = 0.0f;
        uint32_t q_lo[4], q_hi[4];
        fitq_sp::fitq_sp8_decode<FTYPE>(cur, lane, sc_lo, sc_hi, q_lo, q_hi);

        const int sl0 = (lane & 1) << 3;
        const int sl1 = (2 + (lane & 1)) << 3;
        const float s0_lo = __shfl_sync(0xffffffffu, sc_lo, sl0);
        const float s0_hi = __shfl_sync(0xffffffffu, sc_hi, sl0);
        const float s1_lo = __shfl_sync(0xffffffffu, sc_lo, sl1);
        const float s1_hi = __shfl_sync(0xffffffffu, sc_hi, sl1);
        const float s_r0 = h ? s0_hi : s0_lo;
        const float s_r1 = h ? s1_hi : s1_lo;

        float cs[NP][8];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) cs[p][i] = 0.0f;
        }

        const int col_blk = bj * 128;
#pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
          const int a_src_lane = (t4 << 3) | (4 * hs + qp);
#pragma unroll
          for (int m2 = 0; m2 < 2; ++m2) {
            const int st0 = 2 * m2;
            const int st1 = 2 * m2 + 1;
            const uint32_t u0_lo = __shfl_sync(0xffffffffu, q_lo[st0], a_src_lane);
            const uint32_t u0_hi = __shfl_sync(0xffffffffu, q_hi[st0], a_src_lane);
            const uint32_t qv0 = h ? u0_hi : u0_lo;
            const uint32_t a0 = fitq_tc2_code2<FTYPE>(qv0, 0x4140u);
            const uint32_t a1 = fitq_tc2_code2<FTYPE>(qv0, 0x4342u);

            const uint32_t u1_lo = __shfl_sync(0xffffffffu, q_lo[st1], a_src_lane);
            const uint32_t u1_hi = __shfl_sync(0xffffffffu, q_hi[st1], a_src_lane);
            const uint32_t qv1 = h ? u1_hi : u1_lo;
            const uint32_t a2 = fitq_tc2_code2<FTYPE>(qv1, 0x4140u);
            const uint32_t a3 = fitq_tc2_code2<FTYPE>(qv1, 0x4342u);

            const int c_off = col_blk + 64 * hs + 16 * qp + 8 * m2;
#pragma unroll
            for (int p = 0; p < NP; ++p) {
              const uint4 bv = *reinterpret_cast<const uint4*>(&sm.x_f16[8 * p + btok][c_off]);
              tc2_mma_m8n8k4(cs[p], a0, a1, bv.x, bv.y, cs[p]);
              tc2_mma_m8n8k4(cs[p], a2, a3, bv.z, bv.w, cs[p]);
            }
          }
        }

#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            float v = cs[p][i];
            if constexpr (kNeedXSum) {
              if (qp == 0) {
                const int t_col = 8 * p + (i & 4) + (lane & 2) + (i & 1);
                v -= Tr::kCentreRem * sm.x_sum[t_col][bj];
              }
            }
            acc[p][i] = __fmaf_rn(v, (i & 2) ? s_r1 : s_r0, acc[p][i]);
          }
        }
      };

      for (int bj0 = 0; bj0 < rem; bj0 += kDepth) {
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
          const int bj = bj0 + k;
          if (bj < rem) {
            consume_one(bj, rb[k]);
            if (bj + kDepth < rem) {
              fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b0 + bj + kDepth, lane, rb[k]);
            }
          }
        }
      }
      __syncthreads();
    }

    // 4) Reduce 4 quadpairs in registers (`0` epilogue SMEM!) and write directly (or deterministically via Split-K).
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
      }
    }

    if (S <= 1) {
      if (qp == 0) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = row0 + 4 * h + (i & 2) + (lane & 1);
            const int t = 8 * p + (i & 4) + (lane & 2) + (i & 1);
            if (r < N && t < M) {
              float* dst = out_segs.ptr(t, r);
              *dst = accumulate ? (*dst + acc[p][i]) : acc[p][i];
            }
          }
        }
      }
    } else {
      if (qp == 0) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = row0 + 4 * h + (i & 2) + (lane & 1);
            const int t = 8 * p + (i & 4) + (lane & 2) + (i & 1);
            if (r < N && t < M) {
              split_ws[(static_cast<size_t>(s) * (8 * NP) + t) * N + r] = acc[p][i];
            }
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        sm.is_last_split =
            (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (sm.is_last_split) {
        __threadfence();
        const int tile_rows = min(64, N - tile * 64);
        const int total_cells = M * tile_rows;
        for (int e = tid; e < total_cells; e += 256) {
          const int t = e / tile_rows;
          const int r_loc = e - t * tile_rows;
          const int g_row = tile * 64 + r_loc;
          float sum = 0.0f;
          for (int ks = 0; ks < S; ++ks) {
            sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * (8 * NP) + t) * N + g_row);
          }
          float* dst = out_segs.ptr(t, g_row);
          *dst = accumulate ? (*dst + sum) : sum;
        }
      }
    }
  }
}

struct FitqAct128S4;

struct FitqSpImma4Scratch {
  FitqAct128S4* d_xq4 = nullptr;
  size_t cap_blks = 0;
};

struct FitqSpDispatchDiag {
  bool used_imma4 = false;
  int tile_n = 0;
  int tile_m = 0;
  int split_k = 1;
};

inline FitqSpDispatchDiag& fitq_sp_last_dispatch_ref() {
  static thread_local FitqSpDispatchDiag diag{};
  return diag;
}

inline FitqSpDispatchDiag fitq_sp_last_dispatch() {
  return fitq_sp_last_dispatch_ref();
}

inline bool fitq_sp_stream_is_capturing(cudaStream_t s) {
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(s, &cap_st);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  return cap_st != cudaStreamCaptureStatusNone;
}

struct VoltaSplitKScratch {
  static constexpr int kMaxSplits = 8;
  static constexpr int kMaxToks = 16;
  static constexpr int kMaxRows = 16384;
  static constexpr int kMaxTiles = 1024;  // 4 KiB (covers both M<=16 and 64x64 batched Split-K!)
  static constexpr size_t kBaseWsElems = static_cast<size_t>(kMaxSplits) * kMaxToks * kMaxRows;  // 8.0 MiB
  static constexpr size_t kVoltaFullWsElems =
      static_cast<size_t>(kVoltaSplitKMaxSplits) * kVoltaSplitKMaxToks * kVoltaSplitKMaxRows;       // 28.0 MiB (V100 M=32, N<=28672)
  static constexpr size_t kHighBatchWsElems = static_cast<size_t>(4) * 128 * 8192;                // 16.0 MiB
  static constexpr size_t kPrefillWsElems = static_cast<size_t>(4) * 512 * 6656;                  // 52.0 MiB (covers N=5376/6656 @ M=512, S=4 on 24GB+!)
  int max_toks = kMaxToks;
  int max_splits = kMaxSplits;
  int max_rows = kMaxRows;
  int max_tiles = kMaxTiles;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  size_t ws_elems = 0;
};

struct FitqSpStreamScratchKey {
  int dev = 0;
  uintptr_t stream = 0;
  bool operator==(const FitqSpStreamScratchKey& o) const noexcept {
    return dev == o.dev && stream == o.stream;
  }
};

struct FitqSpStreamScratchKeyHash {
  size_t operator()(const FitqSpStreamScratchKey& k) const noexcept {
    return std::hash<uintptr_t>{}(k.stream) ^ (static_cast<size_t>(k.dev) * 0x9e3779b97f4a7c15ull);
  }
};

struct FitqSpStreamScratchEntry {
  VoltaSplitKScratch sk{};
  FitqSpImma4Scratch im4{};
  bool pinned = false;
  bool used_in_capture = false;
};

struct FitqSpScratchRegistry {
  std::mutex mu;
  std::unordered_map<FitqSpStreamScratchKey, FitqSpStreamScratchEntry, FitqSpStreamScratchKeyHash> map;
};

inline FitqSpScratchRegistry& fitq_sp_scratch_registry() {
  static FitqSpScratchRegistry reg;
  return reg;
}

inline int current_device_cc_major();
inline int current_device_cc();

inline VoltaSplitKScratch alloc_volta_splitk_for_entry(FitqSpStreamScratchEntry& e, cudaStream_t s,
                                                       bool large_splitk) {
  if (e.sk.d_ws && e.sk.d_cnt) return e.sk;
  size_t free_b = 0, total_b = 0;
  const bool mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
  if (!mem_ok) (void)cudaGetLastError();
  const bool has_large_headroom =
      large_splitk && mem_ok &&
      (free_b > VoltaSplitKScratch::kPrefillWsElems * sizeof(float) + (1536ull << 20));
  const bool has_high_headroom =
      mem_ok && (free_b > VoltaSplitKScratch::kHighBatchWsElems * sizeof(float) + (512ull << 20));
  const bool volta_full_headroom =
      (current_device_cc() < 75) && !large_splitk && mem_ok &&
      (free_b > VoltaSplitKScratch::kVoltaFullWsElems * sizeof(float) + (256ull << 20));
  if (!large_splitk && mem_ok &&
      free_b <= VoltaSplitKScratch::kBaseWsElems * sizeof(float) + (96ull << 20)) {
    return {};
  }
  size_t want_elems = has_large_headroom
                          ? VoltaSplitKScratch::kPrefillWsElems
                          : ((large_splitk && has_high_headroom)
                                 ? VoltaSplitKScratch::kHighBatchWsElems
                                 : (volta_full_headroom ? VoltaSplitKScratch::kVoltaFullWsElems
                                                        : VoltaSplitKScratch::kBaseWsElems));
  float* new_ws = nullptr;
  if (cudaMalloc(&new_ws, want_elems * sizeof(float)) != cudaSuccess) {
    (void)cudaGetLastError();
    if (want_elems > VoltaSplitKScratch::kHighBatchWsElems) {
      want_elems = VoltaSplitKScratch::kHighBatchWsElems;
      if (cudaMalloc(&new_ws, want_elems * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        new_ws = nullptr;
      }
    }
    if (!new_ws) {
      want_elems = VoltaSplitKScratch::kBaseWsElems;
      if (cudaMalloc(&new_ws, want_elems * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
      }
    }
  }
  const size_t cnt_b = static_cast<size_t>(VoltaSplitKScratch::kMaxTiles) * sizeof(unsigned int);
  unsigned int* new_cnt = nullptr;
  if (cudaMalloc(&new_cnt, cnt_b) != cudaSuccess) {
    (void)cudaGetLastError();
    (void)cudaFree(new_ws);
    return {};
  }
  if (cudaMemsetAsync(new_cnt, 0, cnt_b, s) != cudaSuccess) {
    (void)cudaGetLastError();
    (void)cudaFree(new_ws);
    (void)cudaFree(new_cnt);
    return {};
  }
  e.sk.d_ws = new_ws;
  e.sk.d_cnt = new_cnt;
  e.sk.ws_elems = want_elems;
  return e.sk;
}

inline VoltaSplitKScratch get_volta_splitk_scratch(cudaStream_t s = nullptr) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return {};
  const bool capturing = fitq_sp_stream_is_capturing(s);
  auto& reg = fitq_sp_scratch_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const FitqSpStreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
  auto it = reg.map.find(key);
  if (it != reg.map.end() && it->second.sk.d_ws && it->second.sk.d_cnt) {
    if (capturing) it->second.used_in_capture = true;
    return it->second.sk;
  }
  if (capturing) return {};
  if (it != reg.map.end() && (it->second.pinned || it->second.used_in_capture)) {
    return {};
  }
  auto& entry = reg.map[key];
  return alloc_volta_splitk_for_entry(entry, s, /*large_splitk=*/true);
}

// Legacy row-major fallback for non-SP synthetic kcheck (`fitq_sp == false`) on `sm_70`:
template <int FTYPE>
struct alignas(16) Wmma4BlkM16Smem {
  static constexpr int BB = vx::quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int kSmWordsPerWarp = BB + 3;
  static constexpr int kPadK = 520;
  uint32_t raw_w[16][kSmWordsPerWarp];
  union {
    struct {
      __half w_f16[16][kPadK];
      __half x_f16[16][kPadK];
    };
    float c_part[16][256];
  };
};

template <int FTYPE>
__global__ void __launch_bounds__(512, 2) k_fitq_wmma_4blk_m16_sm70(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const __half* __restrict__ x_rot_f16, int M,
    OutSeg4 out_segs, bool accumulate) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kPadK = Wmma4BlkM16Smem<FTYPE>::kPadK;
  extern __shared__ __align__(16) uint8_t raw_m16_smem[];
  auto& sm = *reinterpret_cast<Wmma4BlkM16Smem<FTYPE>*>(raw_m16_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int row_cta = static_cast<int>(blockIdx.x) * 16;
  const int g_row_warp = row_cta + warp;
  const int nb = K >> 7;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    uint4* w_dst = reinterpret_cast<uint4*>(&sm.w_f16[warp][bi * 128 + sub * 16]);
    if (g_row_warp < N) {
      const uint8_t* src = weight + static_cast<size_t>(g_row_warp) * rb + static_cast<size_t>(b0) * BB;
      const int lead = stage_fitq_bytes_warp(src, rem * BB, lane, sm.raw_w[warp]);
      __syncwarp();
      if (bi < rem) {
        const int boff = lead + bi * BB;
        const uint32_t* w_dec = sm.raw_w[warp] + (boff >> 2);
        const bool odd = (boff & 2) != 0;
        const float d16 = smem_fitq_d(w_dec, odd) * 16.0f;
        const float bias16 = -Tr::kCentre * d16;
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);
        union { uint4 u4[2]; __half2 h2[8]; } out_vec;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t qw = q[st];
          const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
          const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
          const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
          const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
          out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
          out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
        }
        w_dst[0] = out_vec.u4[0];
        w_dst[1] = out_vec.u4[1];
      } else {
        w_dst[0] = make_uint4(0u, 0u, 0u, 0u);
        w_dst[1] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      w_dst[0] = make_uint4(0u, 0u, 0u, 0u);
      w_dst[1] = make_uint4(0u, 0u, 0u, 0u);
    }

    const int valid_k_u4 = rem << 4;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int idx = s * 512 + tid;
      const int tok = idx >> 6;
      const int ku4 = idx & 63;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (tok < M && ku4 < valid_k_u4) {
        val = __ldg(reinterpret_cast<const uint4*>(
            x_rot_f16 + static_cast<size_t>(tok) * K + b0 * 128) + ku4);
      }
      *reinterpret_cast<uint4*>(&sm.x_f16[tok][ku4 << 3]) = val;
    }
    __syncthreads();

    const int k_warp_base = warp * 32;
    if (k_warp_base < rem * 128) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_off = k_warp_base + ks * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
        wmma::load_matrix_sync(af, &sm.w_f16[0][k_off], kPadK);
        wmma::load_matrix_sync(bf, &sm.x_f16[0][k_off], kPadK);
        wmma::mma_sync(acc, af, bf, acc);
      }
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(sm.c_part[warp], acc, 16, wmma::mem_row_major);
  __syncthreads();

  if (tid < 256) {
    const int r = tid & 15;
    const int tok = tid >> 4;
    const int g_row = row_cta + r;
    if (tok < M && g_row < N) {
      const int cell = r * 16 + tok;
      float s0 = (sm.c_part[0][cell] + sm.c_part[1][cell]) + (sm.c_part[2][cell] + sm.c_part[3][cell]);
      float s1 = (sm.c_part[4][cell] + sm.c_part[5][cell]) + (sm.c_part[6][cell] + sm.c_part[7][cell]);
      float s2 = (sm.c_part[8][cell] + sm.c_part[9][cell]) + (sm.c_part[10][cell] + sm.c_part[11][cell]);
      float s3 = (sm.c_part[12][cell] + sm.c_part[13][cell]) + (sm.c_part[14][cell] + sm.c_part[15][cell]);
      const float sum = ((s0 + s1) + (s2 + s3)) * 0.0625f;
      float* dst = out_segs.ptr(tok, g_row);
      *dst = accumulate ? (*dst + sum) : sum;
    }
  }
#else
  (void)weight; (void)rb; (void)N; (void)K; (void)x_rot_f16; (void)M; (void)out_segs; (void)accumulate;
#endif
}

// ---- Tier 1a-Prefill: Volta `sm_70` Zero-SMEM `FITQ-SP` / Row-Major Strip Unpack + cuBLAS / 128x128x32 HMMA.884 GEMM ----
template <int FTYPE>
__global__ void __launch_bounds__(256, 4) k_unpack_fitq_sp_strip_f16(
    const uint8_t* __restrict__ weight_sp, int N_total, int row_offset, int n_rows, int K,
    __half* __restrict__ w_f16_out) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kSmWordsPerWarp = (BB + 3) / 4 + 2;
  union SmemU {
    uint4 out[8][8][16];
    uint32_t tail[8][kSmWordsPerWarp];
  };
  __shared__ SmemU sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = K >> 7;
  const int full_rows = N_total & ~7;

  if ((row_offset & 7) == 0 && (row_offset + n_rows) <= full_rows) {
    // Coalesced FITQ-SP8 path: 100% sector-aligned load + XOR-swizzled SMEM transpose -> 256B full-sector HBM2 stores (0 RMW!).
    const int n_rg = (n_rows + 7) >> 3;
    const int total_tiles = n_rg * nb;
    const int base_rg = row_offset >> 3;
    const int r_half = lane >> 4;
    const int u4_col = lane & 15;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_tiles; idx += static_cast<int>(gridDim.x) * 8) {
      const int rg_loc = idx / nb;
      const int b = idx - rg_loc * nb;
      const uint8_t* rg_base = weight_sp + static_cast<size_t>(base_rg + rg_loc) * nb * kTileBytes;

      fitq_sp::FitqSp8Raw<FTYPE> raw;
      fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b, lane, raw);
      float sc_lo = 0.0f, sc_hi = 0.0f;
      uint32_t q_lo[4], q_hi[4];
      fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);

      auto stage_row = [&](int r_sub, float sc, const uint32_t (&q)[4]) {
        const float d16 = sc * 16.0f;
        const float bias16 = -Tr::kCentre * d16;
        union { uint4 u4[2]; __half2 h2[8]; } out_vec;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t qw = q[st];
          const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
          const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
          const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
          const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
          out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
          out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
        }
        const int sw = r_sub & 1;
        sm.out[warp][r_sub][(2 * sub + 0) ^ sw] = out_vec.u4[0];
        sm.out[warp][r_sub][(2 * sub + 1) ^ sw] = out_vec.u4[1];
      };
      stage_row(bi, sc_lo, q_lo);
      stage_row(4 + bi, sc_hi, q_hi);
      __syncwarp();

#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r_sub = 2 * p + r_half;
        const int r_loc = rg_loc * 8 + r_sub;
        if (r_loc < n_rows) {
          reinterpret_cast<uint4*>(w_f16_out + static_cast<size_t>(r_loc) * K + b * 128)[u4_col] =
              sm.out[warp][r_sub][u4_col ^ (r_sub & 1)];
        }
      }
      __syncwarp();
    }
    return;
  }

  // Generic unaligned / tail fallback via `fitq_sp_fetch_odd_word`:
  const int total_blks = n_rows * nb;
  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r_loc = idx / nb;
    const int b = idx - r_loc * nb;
    const int g_row = row_offset + r_loc;
    if (lane < kSmWordsPerWarp) {
      sm.tail[warp][lane] = fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight_sp, N_total, nb, g_row, b, lane);
    }
    __syncwarp();
    if (bi == 0) {
      const float d16 = smem_fitq_d(sm.tail[warp], /*odd=*/true) * 16.0f;
      const float bias16 = -Tr::kCentre * d16;
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm.tail[warp], /*odd=*/true, sub, q);
      union { uint4 u4[2]; __half2 h2[8]; } out_vec;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t qw = q[st];
        const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
        const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
        const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
        const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
        out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
        out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
      }
      uint4* dst = reinterpret_cast<uint4*>(
          w_f16_out + static_cast<size_t>(r_loc) * K + b * 128 + sub * 16);
      dst[0] = out_vec.u4[0];
      dst[1] = out_vec.u4[1];
    }
    __syncwarp();
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 4) k_unpack_fitq_strip_f16(
    const uint8_t* __restrict__ weight, size_t rb, int n_rows, int K,
    __half* __restrict__ w_f16_out) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kSmWordsPerWarp = BB + 3;
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = K >> 7;
  const int nb4 = (nb + 3) >> 2;
  const int total_groups = n_rows * nb4;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_groups; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb4;
    const int b0 = (idx - r * nb4) << 2;
    const int rem = min(4, nb - b0);
    const uint8_t* src = weight + static_cast<size_t>(r) * rb + static_cast<size_t>(b0) * BB;
    const int lead = stage_fitq_bytes_warp(src, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const uint32_t* w_dec = sm_w[warp] + (boff >> 2);
      const bool odd = (boff & 2) != 0;
      const float d16 = smem_fitq_d(w_dec, odd) * 16.0f;
      const float bias16 = -Tr::kCentre * d16;
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);

      union { uint4 u4[2]; __half2 h2[8]; } out_vec;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t qw = q[st];
        const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
        const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
        const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
        const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
        out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
        out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
      }
      uint4* dst = reinterpret_cast<uint4*>(
          w_f16_out + static_cast<size_t>(r) * K + (b0 + bi) * 128 + sub * 16);
      dst[0] = out_vec.u4[0];
      dst[1] = out_vec.u4[1];
    }
    __syncwarp();
  }
}

// Fast GPU FITQ-128 Row Embedding Dequant (`[M, K]` raw FITQ rows -> unrotated FP32 `out[M, K] * out_scale`):
// Eliminates single-threaded CPU `dequant_row(FITQ_T*)` stalls & 8x PCIe H2D bloat on Prefill & Batched DFlash!
template <int FTYPE>
static __global__ void __launch_bounds__(256, 4) k_dequant_fitq_rows_f32(
    const uint8_t* __restrict__ raw_rows, size_t rb, int M, int K, float out_scale,
    float* __restrict__ out) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kStageWords = (BB + 7) >> 2;
  __shared__ uint32_t sm_raw[8][kStageWords];
  __shared__ uint32_t sm_w[8][Tr::kW128];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const uint8_t* src = raw_rows + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * BB;
    const int lead = stage_fitq_bytes_warp(src, BB, lane, sm_raw[warp]);
    __syncwarp();
    const bool odd = (lead & 2) != 0;
    if (lane < Tr::kW128) {
      sm_w[warp][lane] = smem_fitq_w(sm_raw[warp], odd, lane);
    }
    __syncwarp();
    const float d_sc = smem_fitq_d(sm_raw[warp], odd) * out_scale;
    const uint32_t qw = Tr::decode_step(sm_w[warp], lane);
    float v0 = (static_cast<float>(qw & 0xFFu) - Tr::kCentre) * d_sc;
    float v1 = (static_cast<float>((qw >> 8) & 0xFFu) - Tr::kCentre) * d_sc;
    float v2 = (static_cast<float>((qw >> 16) & 0xFFu) - Tr::kCentre) * d_sc;
    float v3 = (static_cast<float>((qw >> 24) & 0xFFu) - Tr::kCentre) * d_sc;
    fwht128_inv_sign_reg(v0, v1, v2, v3, lane);
    *reinterpret_cast<float4*>(out + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 128u + lane * 4) =
        make_float4(v0, v1, v2, v3);
    __syncwarp();
  }
}

inline bool launch_dequant_fitq_rows_f32(
    cudaStream_t stream, uint32_t type,
    const uint8_t* d_raw_rows, size_t rb, int M, int K, float out_scale, float* d_out) {
  if (!d_raw_rows || !d_out || M <= 0 || K <= 0 || (K & 127) != 0) return false;
  const int total_blks = M * (K >> 7);
  const int grid = std::min(4096, (total_blks + 7) / 8);
  switch (type) {
    case vx::quant::fitq::kFITQ_T2:
      k_dequant_fitq_rows_f32<vx::quant::fitq::kFITQ_T2><<<grid, 256, 0, stream>>>(d_raw_rows, rb, M, K, out_scale, d_out);
      return true;
    case vx::quant::fitq::kFITQ_T2P5:
      k_dequant_fitq_rows_f32<vx::quant::fitq::kFITQ_T2P5><<<grid, 256, 0, stream>>>(d_raw_rows, rb, M, K, out_scale, d_out);
      return true;
    case vx::quant::fitq::kFITQ_T3:
      k_dequant_fitq_rows_f32<vx::quant::fitq::kFITQ_T3><<<grid, 256, 0, stream>>>(d_raw_rows, rb, M, K, out_scale, d_out);
      return true;
    case vx::quant::fitq::kFITQ_T3P5:
      k_dequant_fitq_rows_f32<vx::quant::fitq::kFITQ_T3P5><<<grid, 256, 0, stream>>>(d_raw_rows, rb, M, K, out_scale, d_out);
      return true;
    case vx::quant::fitq::kFITQ_T4:
      k_dequant_fitq_rows_f32<vx::quant::fitq::kFITQ_T4><<<grid, 256, 0, stream>>>(d_raw_rows, rb, M, K, out_scale, d_out);
      return true;
    case vx::quant::fitq::kFITQ_T5:
      k_dequant_fitq_rows_f32<vx::quant::fitq::kFITQ_T5><<<grid, 256, 0, stream>>>(d_raw_rows, rb, M, K, out_scale, d_out);
      return true;
    default:
      return false;
  }
}

struct alignas(16) WmmaF16GemmSmem {
  static constexpr int kPadK = 40;
  union {
    struct {
      __half w[2][128][kPadK];
      __half x[2][128][kPadK];
    };
    float c_out[8][16][16];
  };
};

static __global__ void __launch_bounds__(256, 2) k_wmma_gemm_f16_sm70(
    const __half* __restrict__ w_f16, int n_rows, int K,
    const __half* __restrict__ x_rot_f16, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  extern __shared__ __align__(16) uint8_t raw_wf16_smem[];
  auto& sm = *reinterpret_cast<WmmaF16GemmSmem*>(raw_wf16_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_n = warp >> 1;
  const int warp_m = warp & 1;

  const int n_cta = static_cast<int>(blockIdx.x) * 128;
  const int m_cta = static_cast<int>(blockIdx.y) * 128;

  const int idx0 = tid;
  const int idx1 = tid + 256;
  const int r0_l = idx0 >> 2, c0_l = (idx0 & 3) * 8;
  const int r1_l = idx1 >> 2, c1_l = (idx1 & 3) * 8;

  auto ldg_wx_to_regs = [&](int k_off, uint4 (&rw)[2], uint4 (&rx)[2]) {
    const int gw0 = n_cta + r0_l, gw1 = n_cta + r1_l;
    const int gx0 = m_cta + r0_l, gx1 = m_cta + r1_l;
    rw[0] = (gw0 < n_rows) ? __ldg(reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(gw0) * K + k_off + c0_l))
                           : make_uint4(0u, 0u, 0u, 0u);
    rw[1] = (gw1 < n_rows) ? __ldg(reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(gw1) * K + k_off + c1_l))
                           : make_uint4(0u, 0u, 0u, 0u);
    rx[0] = (gx0 < M) ? __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(gx0) * K + k_off + c0_l))
                      : make_uint4(0u, 0u, 0u, 0u);
    rx[1] = (gx1 < M) ? __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(gx1) * K + k_off + c1_l))
                      : make_uint4(0u, 0u, 0u, 0u);
  };

  auto sts_wx_from_regs = [&](int buf, const uint4 (&rw)[2], const uint4 (&rx)[2]) {
    *reinterpret_cast<uint4*>(&sm.w[buf][r0_l][c0_l]) = rw[0];
    *reinterpret_cast<uint4*>(&sm.w[buf][r1_l][c1_l]) = rw[1];
    *reinterpret_cast<uint4*>(&sm.x[buf][r0_l][c0_l]) = rx[0];
    *reinterpret_cast<uint4*>(&sm.x[buf][r1_l][c1_l]) = rx[1];
  };

  uint4 reg_w[2], reg_x[2];
  ldg_wx_to_regs(0, reg_w, reg_x);
  sts_wx_from_regs(0, reg_w, reg_x);
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      wmma::fill_fragment(acc[rn][rm], 0.0f);
    }
  }

  for (int k_off = 0; k_off < K; k_off += 32) {
    const int cur = (k_off >> 5) & 1;
    const int nxt = cur ^ 1;
    uint4 nxt_w[2], nxt_x[2];
    if (k_off + 32 < K) {
      ldg_wx_to_regs(k_off + 32, nxt_w, nxt_x);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[4];
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
        wmma::load_matrix_sync(af[rn], &sm.w[cur][warp_n * 32 + rn * 16][ks * 16], WmmaF16GemmSmem::kPadK);
      }
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        wmma::load_matrix_sync(bf[rm], &sm.x[cur][warp_m * 64 + rm * 16][ks * 16], WmmaF16GemmSmem::kPadK);
      }
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          wmma::mma_sync(acc[rn][rm], af[rn], bf[rm], acc[rn][rm]);
        }
      }
    }

    if (k_off + 32 < K) {
      sts_wx_from_regs(nxt, nxt_w, nxt_x);
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
    const int row_tile = n_cta + warp_n * 32 + rn * 16;
    if (row_tile >= n_rows) continue;
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      const int tok_tile = m_cta + warp_m * 64 + rm * 16;
      if (tok_tile >= M) continue;
      wmma::store_matrix_sync(&sm.c_out[warp][0][0], acc[rn][rm], 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int idx = step * 32 + lane;
        const int tok_loc = idx >> 4;
        const int r_loc = idx & 15;
        const int g_tok = tok_tile + tok_loc;
        const int g_row = row_tile + r_loc;
        if (g_tok < M && g_row < n_rows) {
          const float val = sm.c_out[warp][r_loc][tok_loc] * 0.0625f;
          float* dst = y + static_cast<size_t>(g_tok) * ldy + g_row;
          *dst = accumulate ? (*dst + val) : val;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)w_f16; (void)n_rows; (void)K; (void)x_rot_f16; (void)M; (void)y; (void)ldy; (void)accumulate;
#endif
}

// ---- Tier 1b-SP8: Ampere sm_86 / sm_80 Native Coalesced `FITQ-SP8` Zero-Weight-SMEM INT8 IMMA (`mma.m16n8k32.u8.s8`) ----
// Eliminates scalar `fitq_sp_fetch_odd_word` AND removes `sm.w` entirely (0 B weight SMEM -> 12.5-25.6 KB total SMEM!):
//   - 4 warps (128 threads/CTA) = 64 output rows/CTA (`16` rows/warp = 2 coalesced `FITQ-SP8` super-tiles `rg0, rg1`).
//   - 2-deep register weight prefetch (`fitq_sp8_load` `LDG.E.EF.64/128`) overlapped with decode + `mma_m16n8k32_s32_u8_s8`.
//   - Bank-conflict-free XOR-swizzled `uint4 sm.q[4][16][8]` (`8 KB` total) + `cp.async.cg.16B` double-buffered `sm.x_qs`.
//   - Supports `MTILE = 16`, `MTILE = 32` (Offload Wide SpecTree!), and `MTILE = 64` (Prefill), with deterministic Split-K!
template <int MTILE>
struct alignas(16) ImmaSp8Smem {
  static constexpr int kChunkBlks = (MTILE <= 16) ? 4 : 2;
  uint4 q[4][16][8];         // 4 warps x 16 rows x 8 uint4 (128 u8 cols, XOR-swizzled: 0-way STS.128 & ldmatrix.x4!)
  int32_t x_qs[kChunkBlks][MTILE][32];
  float x_sc[kChunkBlks][MTILE];
  float x_sum[kChunkBlks][MTILE];
  int is_last_split;
};

template <int FTYPE, int MTILE>
__global__ void __launch_bounds__(128, (MTILE <= 32) ? 4 : 2) k_fitq_sp8_imma_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kMTiles8 = MTILE / 8;
  static constexpr int kChunk = ImmaSp8Smem<MTILE>::kChunkBlks;
  extern __shared__ __align__(16) uint8_t raw_sp8_imma_smem[];
  auto& sm = *reinterpret_cast<ImmaSp8Smem<MTILE>*>(raw_sp8_imma_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;    // 0..3
  const int sub = lane & 7;    // 0..7
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int tile = static_cast<int>(blockIdx.x);
  const int row_cta = tile * 64;
  const int row_base = row_cta + warp * 16;
  const bool warp_valid = (row_base < N);

  const int nb = K >> 7;
  int b_start = 0;
  int b_end = nb;
  int m_cta = 0;
  int s = 0;
  if constexpr (MTILE <= 32) {
    s = static_cast<int>(blockIdx.y);
    b_start = (s * nb) / S;
    b_end = ((s + 1) * nb) / S;
  } else {
    m_cta = static_cast<int>(blockIdx.y) * MTILE;
  }

  const int max_rg = max(0, (N >> 3) - 1);
  const int rg0 = min(tile * 8 + warp * 2, max_rg);
  const int rg1 = min(rg0 + 1, max_rg);
  const uint8_t* rg0_base = weight_sp + static_cast<size_t>(rg0) * nb * kTileBytes;
  const uint8_t* rg1_base = weight_sp + static_cast<size_t>(rg1) * nb * kTileBytes;

  float acc[kMTiles8][4];
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
  }

  if (b_start < b_end) {
    const int sc_src = (g_id & 3) << 3;
    const int a_r = lane & 15;
    const int a_row_sw = a_r & 7;
    const int a_hi_k = lane >> 4;
    const int b_lane_tok_x4 = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_tok_x2 = lane & 7;
    const int b_hi_k = (lane >> 3) & 1;

    for (int b0 = b_start; b0 < b_end; b0 += kChunk) {
      const int rem = min(kChunk, b_end - b0);
      const int total_u4 = rem * MTILE * 8;
      for (int idx = tid; idx < total_u4; idx += 128) {
        const int bj = idx / (MTILE * 8);
        const int in_b = idx - bj * (MTILE * 8);
        const int r = in_b >> 3;
        const int l8 = in_b & 7;
        const int sw_l8 = l8 ^ (r & 7);
        const int tok = m_cta + r;
        if (tok < M) {
          const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + (b0 + bj);
          vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[bj][r]) + sw_l8,
                                   reinterpret_cast<const uint4*>(ax->qs) + l8);
          if (l8 == 0) {
            const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
            sm.x_sc[bj][r] = ss.x;
            sm.x_sum[bj][r] = (-Tr::kCentre * ss.y) * ss.x;
          }
        } else {
          reinterpret_cast<uint4*>(sm.x_qs[bj][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
          if (l8 == 0) {
            sm.x_sc[bj][r] = 0.0f;
            sm.x_sum[bj][r] = 0.0f;
          }
        }
      }
      vx::gpu::cp_async_commit();
      fitq_sp::FitqSp8Raw<FTYPE> r0_cur, r1_cur;
      if (warp_valid) {
        fitq_sp::fitq_sp8_load<FTYPE, true>(rg0_base, b0, lane, r0_cur);
        fitq_sp::fitq_sp8_load<FTYPE, true>(rg1_base, b0, lane, r1_cur);
      }
      vx::gpu::cp_async_wait<0>();
      __syncthreads();

      if (warp_valid) {
        for (int bj = 0; bj < rem; ++bj) {
          fitq_sp::FitqSp8Raw<FTYPE> r0_nxt, r1_nxt;
          if (bj + 1 < rem) {
            fitq_sp::fitq_sp8_load<FTYPE, true>(rg0_base, b0 + bj + 1, lane, r0_nxt);
            fitq_sp::fitq_sp8_load<FTYPE, true>(rg1_base, b0 + bj + 1, lane, r1_nxt);
          }
          float sc0_lo = 0.0f, sc0_hi = 0.0f, sc1_lo = 0.0f, sc1_hi = 0.0f;
          const int sw_lo = sub ^ (bi & 7);
          const int sw_hi = sub ^ ((4 + bi) & 7);
          {
            uint32_t q_lo[4], q_hi[4];
            fitq_sp::fitq_sp8_decode<FTYPE>(r0_cur, lane, sc0_lo, sc0_hi, q_lo, q_hi);
            sm.q[warp][bi][sw_lo] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
            sm.q[warp][4 + bi][sw_hi] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
          }
          {
            uint32_t q_lo[4], q_hi[4];
            fitq_sp::fitq_sp8_decode<FTYPE>(r1_cur, lane, sc1_lo, sc1_hi, q_lo, q_hi);
            sm.q[warp][8 + bi][sw_lo] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
            sm.q[warp][12 + bi][sw_hi] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
          }
          __syncwarp();

          int32_t id[kMTiles8][4];
#pragma unroll
          for (int mt = 0; mt < kMTiles8; ++mt) {
            id[mt][0] = 0; id[mt][1] = 0; id[mt][2] = 0; id[mt][3] = 0;
          }

#pragma unroll
          for (int s32 = 0; s32 < 4; ++s32) {
            uint32_t a[4];
            const int ac = (2 * s32 + a_hi_k) ^ a_row_sw;
            vx::gpu::ldmatrix_m8n8_x4_b16(a, &sm.q[warp][a_r][ac]);
            if constexpr (MTILE == 8) {
              uint32_t bm[2];
              const int bc = (2 * s32 + b_hi_k) ^ b_lane_tok_x2;
              vx::gpu::ldmatrix_m8n8_x2_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[bj][b_lane_tok_x2]) + bc);
              vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][0], id[0][1], id[0][2], id[0][3],
                                              a[0], a[1], a[2], a[3],
                                              static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
            } else {
              static constexpr int kMTiles16 = MTILE / 16;
#pragma unroll
              for (int rp = 0; rp < kMTiles16; ++rp) {
                uint32_t bm[4];
                const int bt = rp * 16 + b_lane_tok_x4;
                const int bc = (2 * s32 + b_hi_k) ^ (bt & 7);
                vx::gpu::ldmatrix_m8n8_x4_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[bj][bt]) + bc);
                const int mt0 = rp * 2;
                const int mt1 = mt0 + 1;
                vx::gpu::mma_m16n8k32_s32_u8_s8(id[mt0][0], id[mt0][1], id[mt0][2], id[mt0][3],
                                                a[0], a[1], a[2], a[3],
                                                static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
                vx::gpu::mma_m16n8k32_s32_u8_s8(id[mt1][0], id[mt1][1], id[mt1][2], id[mt1][3],
                                                a[0], a[1], a[2], a[3],
                                                static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
              }
            }
          }
          __syncwarp();

          const float s0l = __shfl_sync(0xffffffffu, sc0_lo, sc_src);
          const float s0h = __shfl_sync(0xffffffffu, sc0_hi, sc_src);
          const float s1l = __shfl_sync(0xffffffffu, sc1_lo, sc_src);
          const float s1h = __shfl_sync(0xffffffffu, sc1_hi, sc_src);
          const float sc_lo = (g_id < 4) ? s0l : s0h;
          const float sc_hi = (g_id < 4) ? s1l : s1h;
#pragma unroll
          for (int mt = 0; mt < kMTiles8; ++mt) {
            const int c0 = 8 * mt + 2 * t_id;
            const int c1 = c0 + 1;
            const float as0 = sm.x_sc[bj][c0];
            const float b0v = sm.x_sum[bj][c0];
            const float as1 = sm.x_sc[bj][c1];
            const float b1v = sm.x_sum[bj][c1];
            acc[mt][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[mt][0]), as0, b0v), sc_lo, acc[mt][0]);
            acc[mt][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[mt][1]), as1, b1v), sc_lo, acc[mt][1]);
            acc[mt][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[mt][2]), as0, b0v), sc_hi, acc[mt][2]);
            acc[mt][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[mt][3]), as1, b1v), sc_hi, acc[mt][3]);
          }
          if (bj + 1 < rem) {
            r0_cur = r0_nxt;
            r1_cur = r1_nxt;
          }
        }
      }
      if (b0 + kChunk < b_end) __syncthreads();
    }
  }

  const int out_r0 = row_base + g_id;
  const int out_r1 = row_base + g_id + 8;

  if constexpr (MTILE <= 32) {
    if (S > 1) {
      if (warp_valid) {
#pragma unroll
        for (int mt = 0; mt < kMTiles8; ++mt) {
          const int tok0 = 8 * mt + 2 * t_id;
          const int tok1 = tok0 + 1;
          if (tok0 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * MTILE + tok0) * N + out_r0] = acc[mt][0];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * MTILE + tok0) * N + out_r1] = acc[mt][2];
          }
          if (tok1 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * MTILE + tok1) * N + out_r0] = acc[mt][1];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * MTILE + tok1) * N + out_r1] = acc[mt][3];
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        sm.is_last_split =
            (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (sm.is_last_split) {
        __threadfence();
        const int tile_rows = min(64, N - tile * 64);
        const int total_cells = M * tile_rows;
        for (int e = tid; e < total_cells; e += 128) {
          const int t = e / tile_rows;
          const int r_loc = e - t * tile_rows;
          const int g_row = tile * 64 + r_loc;
          float sum = 0.0f;
          for (int ks = 0; ks < S; ++ks) {
            sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * MTILE + t) * N + g_row);
          }
          float* dst = out_segs.ptr(t, g_row);
          *dst = accumulate ? (*dst + sum) : sum;
        }
      }
      return;
    }
  }

  if (warp_valid) {
#pragma unroll
    for (int mt = 0; mt < kMTiles8; ++mt) {
      const int tok0 = m_cta + 8 * mt + 2 * t_id;
      const int tok1 = tok0 + 1;
      if (tok0 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok0, out_r0);
          *p = accumulate ? (*p + acc[mt][0]) : acc[mt][0];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok0, out_r1);
          *p = accumulate ? (*p + acc[mt][2]) : acc[mt][2];
        }
      }
      if (tok1 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok1, out_r0);
          *p = accumulate ? (*p + acc[mt][1]) : acc[mt][1];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok1, out_r1);
          *p = accumulate ? (*p + acc[mt][3]) : acc[mt][3];
        }
      }
    }
  }
}

// ---- Tier 1b-SP8-Prefill: Ampere sm_86 / sm_80 High-TOPS `64x128` 2D-Warp-Tiled `ldmatrix.x4` INT8 IMMA Prefill ----
// Designed specifically for `M > 64` (Prefill & Large-Batch Verification) on consumer/datacenter Ampere (`sm_86`/`sm_80`):
//   - `N_CTA = 64, M_CTA = 128` (`8` warps = `256` threads = `2N x 4M` warp grid, `32N x 32M` per warp):
//     * 2x fewer global weight loads & 2x fewer trellis decodes across the GPU vs `MTILE = 64`.
//     * Cooperative 8-warp decode: each warp decodes ONLY ONE `FITQ-SP8` super-tile (`8` rows) per `K=128` block
//       (4x higher MMA-to-decode ratio per warp, halved peak `FitqSp8Raw` registers!).
//     * `ldmatrix.sync.aligned.m8n8.x4.shared.b16` on XOR-swizzled `sm.q` & `sm.x_qs` -> 0-way bank conflicts & 5x fewer SMEM ops!
//     * L2-friendly CTA swizzling (`GROUP_N = 8` N-tiles share all M-tiles concurrently -> 100% L2 cache hit on BOTH W & X!)
//       paired with cached `STREAM_CS = false` (`__ldg`) weight loads.
//     * Exact `42.25 KiB` SMEM -> 2 CTAs/SM (`16` warps/SM = 4 warps/scheduler) on `sm_86` `100 KiB` SMEM!
struct alignas(16) ImmaSp8PrefillSmem {
  uint4 q[64][8];            // 64 rows x 128 u8 (8,192 B, XOR-swizzled: sw = sub ^ (row & 7))
  int32_t x_qs[2][128][32];  // Double-buffered 128 tokens x 128 s8 (32,768 B, XOR-swizzled: sw = l8 ^ (tok & 7))
  float x_sc[2][128];        // 1,024 B
  float x_sum[2][128];       // 1,024 B
  float w_sc[64];            // 256 B
};

template <int FTYPE>
__global__ void __launch_bounds__(256, 2) k_fitq_sp8_imma_prefill_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate, int n_tiles, int m_tiles) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kGroupN = 8;
  extern __shared__ __align__(16) uint8_t raw_sp8_pf_smem[];
  auto& sm = *reinterpret_cast<ImmaSp8PrefillSmem*>(raw_sp8_pf_smem);

  // L2 CTA Swizzle: execute all `m_tiles` for a group of `kGroupN` N-tiles together so weights stay L2-resident!
  const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  const int grp_sz = kGroupN * m_tiles;
  const int grp = linear_cta / grp_sz;
  const int in_grp = linear_cta - grp * grp_sz;
  const int grp_n0 = grp * kGroupN;
  const int grp_w = min(kGroupN, n_tiles - grp_n0);
  const int tile = grp_n0 + (in_grp % grp_w);
  const int m_tile = in_grp / grp_w;
  const int row_cta = tile * 64;
  const int m_cta = m_tile * 128;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int bi = lane >> 3;    // 0..3
  const int sub = lane & 7;    // 0..7
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int wn = warp >> 2;    // 0..1 (32 rows/warp)
  const int wm = warp & 3;     // 0..3 (32 tokens/warp)
  const int row_w0 = wn * 32;
  const int tok_w0 = wm * 32;

  const int nb = K >> 7;
  const int rg = tile * 8 + warp;
  const bool rg_valid = (rg * 8 < N);
  const int max_rg = max(0, (N >> 3) - 1);
  const uint8_t* rg_base = weight_sp + static_cast<size_t>(min(rg, max_rg)) * nb * kTileBytes;

  auto stage_x = [&](int blk, int buf) {
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 3;
      const int l8 = idx & 7;
      const int sw_l8 = l8 ^ (r & 7);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[buf][r]) + sw_l8,
                                 reinterpret_cast<const uint4*>(ax->qs) + l8);
        if (l8 == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
          sm.x_sc[buf][r] = ss.x;
          sm.x_sum[buf][r] = ss.y;
        }
      } else {
        reinterpret_cast<uint4*>(sm.x_qs[buf][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
        if (l8 == 0) {
          sm.x_sc[buf][r] = 0.0f;
          sm.x_sum[buf][r] = 0.0f;
        }
      }
    }
  };

  auto decode_w_to_smem = [&](const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
    const int r_lo = warp * 8 + bi;
    const int r_hi = r_lo + 4;
    if (rg_valid) {
      float sc_lo = 0.0f, sc_hi = 0.0f;
      uint32_t q_lo[4], q_hi[4];
      fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
      sm.q[r_lo][sub ^ (r_lo & 7)] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
      sm.q[r_hi][sub ^ (r_hi & 7)] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
      if (sub == 0) {
        sm.w_sc[r_lo] = sc_lo;
        sm.w_sc[r_hi] = sc_hi;
      }
    } else if (sub == 0) {
      sm.w_sc[r_lo] = 0.0f;
      sm.w_sc[r_hi] = 0.0f;
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      acc[rn][rm][0] = 0.0f; acc[rn][rm][1] = 0.0f; acc[rn][rm][2] = 0.0f; acc[rn][rm][3] = 0.0f;
    }
  }

  if (nb > 0) {
    fitq_sp::FitqSp8Raw<FTYPE> r_cur;
    if (rg_valid) {
      fitq_sp::fitq_sp8_load<FTYPE, false>(rg_base, 0, lane, r_cur);
    }
    stage_x(0, 0);
    vx::gpu::cp_async_commit();
    decode_w_to_smem(r_cur);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    const int ar0 = row_w0 + (lane & 15);
    const int ar1 = ar0 + 16;
    const int a_row_sw = ar0 & 7;
    const int a_hi_k = lane >> 4;
    const int b_lane_tok = ((lane >> 4) << 3) + (lane & 7);
    const int b_hi_k = (lane >> 3) & 1;

    for (int b = 0; b < nb; ++b) {
      const int cur = b & 1;
      const int nxt = cur ^ 1;
      fitq_sp::FitqSp8Raw<FTYPE> r_nxt;
      if (b + 1 < nb) {
        if (rg_valid) {
          fitq_sp::fitq_sp8_load<FTYPE, false>(rg_base, b + 1, lane, r_nxt);
        }
        stage_x(b + 1, nxt);
        vx::gpu::cp_async_commit();
      }

      int32_t id[2][4][4];
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          id[rn][rm][0] = 0; id[rn][rm][1] = 0; id[rn][rm][2] = 0; id[rn][rm][3] = 0;
        }
      }

#pragma unroll
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t a0[4], a1[4];
        const int ac = (2 * s32 + a_hi_k) ^ a_row_sw;
        vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[ar0][ac]);
        vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[ar1][ac]);
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
          uint32_t bm[4];
          const int bt = tok_w0 + rp * 16 + b_lane_tok;
          const int bc = (2 * s32 + b_hi_k) ^ (bt & 7);
          vx::gpu::ldmatrix_m8n8_x4_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[cur][bt]) + bc);
          const int rm0 = rp * 2;
          const int rm1 = rm0 + 1;
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                          a0[0], a0[1], a0[2], a0[3],
                                          static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                          a1[0], a1[1], a1[2], a1[3],
                                          static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                          a0[0], a0[1], a0[2], a0[3],
                                          static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                          a1[0], a1[1], a1[2], a1[3],
                                          static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
        }
      }

      const float sc0l = sm.w_sc[row_w0 + g_id];
      const float sc0h = sm.w_sc[row_w0 + g_id + 8];
      const float sc1l = sm.w_sc[row_w0 + 16 + g_id];
      const float sc1h = sm.w_sc[row_w0 + 16 + g_id + 8];
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        const int c0 = tok_w0 + 8 * rm + 2 * t_id;
        const int c1 = c0 + 1;
        const float as0 = sm.x_sc[cur][c0];
        const float b0 = (-Tr::kCentre * sm.x_sum[cur][c0]) * as0;
        const float as1 = sm.x_sc[cur][c1];
        const float b1 = (-Tr::kCentre * sm.x_sum[cur][c1]) * as1;
        acc[0][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][0]), as0, b0), sc0l, acc[0][rm][0]);
        acc[0][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][1]), as1, b1), sc0l, acc[0][rm][1]);
        acc[0][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][2]), as0, b0), sc0h, acc[0][rm][2]);
        acc[0][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][3]), as1, b1), sc0h, acc[0][rm][3]);
        acc[1][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][0]), as0, b0), sc1l, acc[1][rm][0]);
        acc[1][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][1]), as1, b1), sc1l, acc[1][rm][1]);
        acc[1][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][2]), as0, b0), sc1h, acc[1][rm][2]);
        acc[1][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][3]), as1, b1), sc1h, acc[1][rm][3]);
      }

      if (b + 1 < nb) {
        float sc_lo_n = 0.0f, sc_hi_n = 0.0f;
        uint32_t q_lo_n[4] = {0u, 0u, 0u, 0u};
        uint32_t q_hi_n[4] = {0u, 0u, 0u, 0u};
        if (rg_valid) {
          fitq_sp::fitq_sp8_decode<FTYPE>(r_nxt, lane, sc_lo_n, sc_hi_n, q_lo_n, q_hi_n);
        }
        __syncthreads();
        const int r_lo = warp * 8 + bi;
        const int r_hi = r_lo + 4;
        if (rg_valid) {
          sm.q[r_lo][sub ^ (r_lo & 7)] = make_uint4(q_lo_n[0], q_lo_n[1], q_lo_n[2], q_lo_n[3]);
          sm.q[r_hi][sub ^ (r_hi & 7)] = make_uint4(q_hi_n[0], q_hi_n[1], q_hi_n[2], q_hi_n[3]);
          if (sub == 0) {
            sm.w_sc[r_lo] = sc_lo_n;
            sm.w_sc[r_hi] = sc_hi_n;
          }
        } else if (sub == 0) {
          sm.w_sc[r_lo] = 0.0f;
          sm.w_sc[r_hi] = 0.0f;
        }
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
    const int out_r0 = row_cta + row_w0 + rn * 16 + g_id;
    const int out_r1 = out_r0 + 8;
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
      const int tok1 = tok0 + 1;
      if (tok0 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok0, out_r0);
          *p = accumulate ? (*p + acc[rn][rm][0]) : acc[rn][rm][0];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok0, out_r1);
          *p = accumulate ? (*p + acc[rn][rm][2]) : acc[rn][rm][2];
        }
      }
      if (tok1 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok1, out_r0);
          *p = accumulate ? (*p + acc[rn][rm][1]) : acc[rn][rm][1];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok1, out_r1);
          *p = accumulate ? (*p + acc[rn][rm][3]) : acc[rn][rm][3];
        }
      }
    }
  }
}

// ---- Tier 1b-SP8-128x64: Ampere sm_86 / sm_80 Double-Buffered `128x64` 4N x 2M Warp-Tiled `ldmatrix.x4` INT8 IMMA ----
// Designed for Medium Batch (`M = 33..64`, e.g. C=4 Batched DFlash) & High-Concurrency Split-K (`C=8..16` narrow-M):
//   - Double-buffered BOTH `sm.q[2][128][8]` (`32 KiB`) and `sm.x_qs[2][64][32]` (`16 KiB`) + `__half w_sc[2][128]` (`512 B`)
//     = `49,664 B` (`48.5 KiB`) -> GUARANTEED 2 CTAs/SM (`16` warps/SM) on `sm_86` `100 KiB` SMEM!
//   - ONLY ONE `__syncthreads()` per `K=128` block! Next block's weight decode + `cp.async` run concurrently with MMA!
//   - `4N x 2M` warp grid (`32N x 32M`/warp): `acc[2][4][4]` (32 regs) + `id[2][4][4]` (32 regs) -> ZERO register spills!
//   - L2 CTA swizzle + optional deterministic SM-wave Split-K (`SPLIT_K`) using `VoltaSplitKScratch`.
struct alignas(16) ImmaSp8Smem128x64 {
  uint4 q[2][128][8];          // 32,768 B (Double-buffered 128 rows x 128 u8, XOR-swizzled)
  int32_t x_qs[2][64][32];     // 16,384 B (Double-buffered 64 tokens x 128 s8, XOR-swizzled)
  __half w_sc[2][128];         //    512 B (Exact FP16 block scales -> 49,664 B total!)
};
static_assert(sizeof(ImmaSp8Smem128x64) == 49664, "ImmaSp8Smem128x64 must stay <= 49 KiB for 2 CTAs/SM on sm_86");

template <int FTYPE, bool SPLIT_K = false>
__global__ void __launch_bounds__(256, 2) k_fitq_sp8_imma_128x64_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate, int n_tiles, int m_tiles,
    int S = 1, float* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kGroupN = 4;
  extern __shared__ __align__(16) uint8_t raw_sp8_128x64_smem[];
  auto& sm = *reinterpret_cast<ImmaSp8Smem128x64*>(raw_sp8_128x64_smem);

  const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  const int grp_sz = kGroupN * m_tiles;
  const int grp = linear_cta / grp_sz;
  const int in_grp = linear_cta - grp * grp_sz;
  const int grp_n0 = grp * kGroupN;
  const int grp_w = min(kGroupN, n_tiles - grp_n0);
  const int tile = grp_n0 + (in_grp % grp_w);
  const int m_tile = in_grp / grp_w;
  const int row_cta = tile * 128;
  const int m_cta = m_tile * 64;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int bi = lane >> 3;    // 0..3
  const int sub = lane & 7;    // 0..7
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int wn = warp >> 1;    // 0..3 (32 rows/warp)
  const int wm = warp & 1;     // 0..1 (32 tokens/warp)
  const int row_w0 = wn * 32;
  const int tok_w0 = wm * 32;

  const int nb = K >> 7;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
  const int b_start = SPLIT_K ? ((s * nb) / S) : 0;
  const int b_end = SPLIT_K ? (((s + 1) * nb) / S) : nb;

  const int max_rg = max(0, (N >> 3) - 1);
  const int rg0 = tile * 16 + warp * 2;
  const int rg1 = rg0 + 1;
  const bool rg0_valid = (rg0 * 8 < N);
  const bool rg1_valid = (rg1 * 8 < N);
  const uint8_t* rg0_base = weight_sp + static_cast<size_t>(min(rg0, max_rg)) * nb * kTileBytes;
  const uint8_t* rg1_base = weight_sp + static_cast<size_t>(min(rg1, max_rg)) * nb * kTileBytes;

  auto stage_x = [&](int blk, int buf) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 3;
      const int l8 = idx & 7;
      const int sw_l8 = l8 ^ (r & 7);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[buf][r]) + sw_l8,
                                 reinterpret_cast<const uint4*>(ax->qs) + l8);
      } else {
        reinterpret_cast<uint4*>(sm.x_qs[buf][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto decode_rg_to_smem = [&](int buf, int r_base, bool valid, const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
    const int r_lo = r_base + bi;
    const int r_hi = r_lo + 4;
    if (valid) {
      float sc_lo = 0.0f, sc_hi = 0.0f;
      uint32_t q_lo[4], q_hi[4];
      fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
      sm.q[buf][r_lo][sub ^ (r_lo & 7)] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
      sm.q[buf][r_hi][sub ^ (r_hi & 7)] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
      if (sub == 0) {
        sm.w_sc[buf][r_lo] = __float2half_rn(sc_lo);
        sm.w_sc[buf][r_hi] = __float2half_rn(sc_hi);
      }
    } else if (sub == 0) {
      sm.w_sc[buf][r_lo] = __float2half_rn(0.0f);
      sm.w_sc[buf][r_hi] = __float2half_rn(0.0f);
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      acc[rn][rm][0] = 0.0f; acc[rn][rm][1] = 0.0f; acc[rn][rm][2] = 0.0f; acc[rn][rm][3] = 0.0f;
    }
  }

  if (b_start < b_end) {
    fitq_sp::FitqSp8Raw<FTYPE> r0_cur, r1_cur;
    if (rg0_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg0_base, b_start, lane, r0_cur);
    if (rg1_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg1_base, b_start, lane, r1_cur);
    stage_x(b_start, 0);
    vx::gpu::cp_async_commit();
    decode_rg_to_smem(0, warp * 16, rg0_valid, r0_cur);
    decode_rg_to_smem(0, warp * 16 + 8, rg1_valid, r1_cur);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    const int ar0 = row_w0 + (lane & 15);
    const int ar1 = ar0 + 16;
    const int a_row_sw = ar0 & 7;
    const int a_hi_k = lane >> 4;
    const int b_lane_tok = ((lane >> 4) << 3) + (lane & 7);
    const int b_hi_k = (lane >> 3) & 1;

    for (int b = b_start; b < b_end; ++b) {
      const int cur = (b - b_start) & 1;
      const int nxt = cur ^ 1;
      const bool has_nxt = (b + 1 < b_end);
      fitq_sp::FitqSp8Raw<FTYPE> r0_nxt, r1_nxt;
      if (has_nxt) {
        if (rg0_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg0_base, b + 1, lane, r0_nxt);
        if (rg1_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg1_base, b + 1, lane, r1_nxt);
        stage_x(b + 1, nxt);
        vx::gpu::cp_async_commit();
      }

      int32_t id[2][4][4];
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          id[rn][rm][0] = 0; id[rn][rm][1] = 0; id[rn][rm][2] = 0; id[rn][rm][3] = 0;
        }
      }

#pragma unroll
      for (int s32 = 0; s32 < 2; ++s32) {
        uint32_t a0[4], a1[4];
        const int ac = (2 * s32 + a_hi_k) ^ a_row_sw;
        vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[cur][ar0][ac]);
        vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[cur][ar1][ac]);
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
          uint32_t bm[4];
          const int bt = tok_w0 + rp * 16 + b_lane_tok;
          const int bc = (2 * s32 + b_hi_k) ^ (bt & 7);
          vx::gpu::ldmatrix_m8n8_x4_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[cur][bt]) + bc);
          const int rm0 = rp * 2, rm1 = rm0 + 1;
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                          a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                          a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                          a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                          a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
        }
      }
      if (has_nxt) {
        decode_rg_to_smem(nxt, warp * 16, rg0_valid, r0_nxt);
      }
#pragma unroll
      for (int s32 = 2; s32 < 4; ++s32) {
        uint32_t a0[4], a1[4];
        const int ac = (2 * s32 + a_hi_k) ^ a_row_sw;
        vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[cur][ar0][ac]);
        vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[cur][ar1][ac]);
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
          uint32_t bm[4];
          const int bt = tok_w0 + rp * 16 + b_lane_tok;
          const int bc = (2 * s32 + b_hi_k) ^ (bt & 7);
          vx::gpu::ldmatrix_m8n8_x4_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[cur][bt]) + bc);
          const int rm0 = rp * 2, rm1 = rm0 + 1;
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                          a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                          a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                          a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                          a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
        }
      }

      const float sc0l = __half2float(sm.w_sc[cur][row_w0 + g_id]);
      const float sc0h = __half2float(sm.w_sc[cur][row_w0 + g_id + 8]);
      const float sc1l = __half2float(sm.w_sc[cur][row_w0 + 16 + g_id]);
      const float sc1h = __half2float(sm.w_sc[cur][row_w0 + 16 + g_id + 8]);
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
        const int tok1 = tok0 + 1;
        float as0 = 0.0f, b0 = 0.0f, as1 = 0.0f, b1 = 0.0f;
        if (tok0 < M) {
          const float2 ss0 = __ldg(reinterpret_cast<const float2*>(&xq[static_cast<size_t>(tok0) * nb + b].scale));
          as0 = ss0.x;
          b0 = (-Tr::kCentre * ss0.y) * as0;
        }
        if (tok1 < M) {
          const float2 ss1 = __ldg(reinterpret_cast<const float2*>(&xq[static_cast<size_t>(tok1) * nb + b].scale));
          as1 = ss1.x;
          b1 = (-Tr::kCentre * ss1.y) * as1;
        }
        acc[0][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][0]), as0, b0), sc0l, acc[0][rm][0]);
        acc[0][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][1]), as1, b1), sc0l, acc[0][rm][1]);
        acc[0][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][2]), as0, b0), sc0h, acc[0][rm][2]);
        acc[0][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][3]), as1, b1), sc0h, acc[0][rm][3]);
        acc[1][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][0]), as0, b0), sc1l, acc[1][rm][0]);
        acc[1][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][1]), as1, b1), sc1l, acc[1][rm][1]);
        acc[1][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][2]), as0, b0), sc1h, acc[1][rm][2]);
        acc[1][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][3]), as1, b1), sc1h, acc[1][rm][3]);
      }

      if (has_nxt) {
        decode_rg_to_smem(nxt, warp * 16 + 8, rg1_valid, r1_nxt);
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  if constexpr (SPLIT_K) {
    if (S > 1) {
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
        const int out_r0 = row_cta + row_w0 + rn * 16 + g_id;
        const int out_r1 = out_r0 + 8;
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
          const int tok1 = tok0 + 1;
          if (tok0 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * M + tok0) * N + out_r0] = acc[rn][rm][0];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * M + tok0) * N + out_r1] = acc[rn][rm][2];
          }
          if (tok1 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * M + tok1) * N + out_r0] = acc[rn][rm][1];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * M + tok1) * N + out_r1] = acc[rn][rm][3];
          }
        }
      }
      __syncthreads();
      int* sm_last = reinterpret_cast<int*>(raw_sp8_128x64_smem);
      const int tile_id = m_tile * n_tiles + tile;
      if (tid == 0) {
        __threadfence();
        *sm_last = (atomicInc(&split_cnt[tile_id], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (*sm_last) {
        __threadfence();
        const int tile_rows = min(128, N - row_cta);
        const int tile_toks = min(64, M - m_cta);
        const int total_cells = tile_toks * tile_rows;
        for (int e = tid; e < total_cells; e += 256) {
          const int t_loc = e / tile_rows;
          const int r_loc = e - t_loc * tile_rows;
          const int g_tok = m_cta + t_loc;
          const int g_row = row_cta + r_loc;
          float sum = 0.0f;
          for (int ks = 0; ks < S; ++ks) {
            sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * M + g_tok) * N + g_row);
          }
          float* dst = out_segs.ptr(g_tok, g_row);
          *dst = accumulate ? (*dst + sum) : sum;
        }
      }
      return;
    }
  }

#pragma unroll 1
  for (int rn = 0; rn < 2; ++rn) {
    const int out_r0 = row_cta + row_w0 + rn * 16 + g_id;
    const int out_r1 = out_r0 + 8;
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
      const int tok1 = tok0 + 1;
      if (tok0 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok0, out_r0);
          *p = accumulate ? (*p + acc[rn][rm][0]) : acc[rn][rm][0];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok0, out_r1);
          *p = accumulate ? (*p + acc[rn][rm][2]) : acc[rn][rm][2];
        }
      }
      if (tok1 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok1, out_r0);
          *p = accumulate ? (*p + acc[rn][rm][1]) : acc[rn][rm][1];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok1, out_r1);
          *p = accumulate ? (*p + acc[rn][rm][3]) : acc[rn][rm][3];
        }
      }
    }
  }
#else
  (void)weight_sp; (void)N; (void)K; (void)xq; (void)M; (void)out_segs; (void)accumulate;
  (void)n_tiles; (void)m_tiles; (void)S; (void)split_ws; (void)split_cnt;
#endif
}

// ---- Tier 1b-SP8-128x128: Ampere sm_86 / sm_80 High-TOPS `128x128` 2N x 4M Warp-Tiled `ldmatrix.x4` INT8 IMMA ----
// Designed for Prefill (`4K / 16K / 32K`) and High-Concurrency Verification (`M >= 96`, e.g. C=8..16 Batched DFlash):
//   - `N_CTA = 128, M_CTA = 128`: 2x fewer global `X` reads & 2x fewer `n_tiles` vs `64x128`, 2x fewer weight decodes vs `128x64`!
//   - Exact `49,408 B` (`48.25 KiB`) SMEM -> GUARANTEED 2 CTAs/SM on `sm_86` `100 KiB` SMEM!
//   - Register-safe 2-pass `rh` (`id[2][4][4]` = 32 regs reused across both 32-row halves) -> ZERO register spills!
//   - L2 CTA swizzle (`kGroupN = 8`) + optional SM-wave Split-K (`SPLIT_K`) for narrow-M `K >= 12288` (`FFN Down`).
struct alignas(16) ImmaSp8Smem128x128 {
  uint4 q[128][8];             // 16,384 B (128 rows x 128 u8, XOR-swizzled)
  int32_t x_qs[2][128][32];    // 32,768 B (Double-buffered 128 tokens x 128 s8, XOR-swizzled)
  __half w_sc[128];            //    256 B (Exact FP16 block scales -> 49,408 B total!)
};
static_assert(sizeof(ImmaSp8Smem128x128) == 49408, "ImmaSp8Smem128x128 must stay <= 49 KiB for 2 CTAs/SM on sm_86");

template <int FTYPE, bool SPLIT_K = false>
__global__ void __launch_bounds__(256, 1) k_fitq_sp8_imma_128x128_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate, int n_tiles, int m_tiles,
    int S = 1, float* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kGroupN = 8;
  extern __shared__ __align__(16) uint8_t raw_sp8_128x128_smem[];
  auto& sm = *reinterpret_cast<ImmaSp8Smem128x128*>(raw_sp8_128x128_smem);

  const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  const int grp_sz = kGroupN * m_tiles;
  const int grp = linear_cta / grp_sz;
  const int in_grp = linear_cta - grp * grp_sz;
  const int grp_n0 = grp * kGroupN;
  const int grp_w = min(kGroupN, n_tiles - grp_n0);
  const int tile = grp_n0 + (in_grp % grp_w);
  const int m_tile = in_grp / grp_w;
  const int row_cta = tile * 128;
  const int m_cta = m_tile * 128;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int bi = lane >> 3;    // 0..3
  const int sub = lane & 7;    // 0..7
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int wn = warp >> 2;    // 0..1 (64 rows/warp)
  const int wm = warp & 3;     // 0..3 (32 tokens/warp)
  const int row_w0 = wn * 64;
  const int tok_w0 = wm * 32;

  const int nb = K >> 7;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
  const int b_start = SPLIT_K ? ((s * nb) / S) : 0;
  const int b_end = SPLIT_K ? (((s + 1) * nb) / S) : nb;

  const int max_rg = max(0, (N >> 3) - 1);
  const int rg0 = tile * 16 + warp * 2;
  const int rg1 = rg0 + 1;
  const bool rg0_valid = (rg0 * 8 < N);
  const bool rg1_valid = (rg1 * 8 < N);
  const uint8_t* rg0_base = weight_sp + static_cast<size_t>(min(rg0, max_rg)) * nb * kTileBytes;
  const uint8_t* rg1_base = weight_sp + static_cast<size_t>(min(rg1, max_rg)) * nb * kTileBytes;

  auto stage_x = [&](int blk, int buf) {
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 3;
      const int l8 = idx & 7;
      const int sw_l8 = l8 ^ (r & 7);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[buf][r]) + sw_l8,
                                 reinterpret_cast<const uint4*>(ax->qs) + l8);
      } else {
        reinterpret_cast<uint4*>(sm.x_qs[buf][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto decode_rg_to_smem = [&](int r_base, bool valid, const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
    const int r_lo = r_base + bi;
    const int r_hi = r_lo + 4;
    if (valid) {
      float sc_lo = 0.0f, sc_hi = 0.0f;
      uint32_t q_lo[4], q_hi[4];
      fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
      sm.q[r_lo][sub ^ (r_lo & 7)] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
      sm.q[r_hi][sub ^ (r_hi & 7)] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
      if (sub == 0) {
        sm.w_sc[r_lo] = __float2half_rn(sc_lo);
        sm.w_sc[r_hi] = __float2half_rn(sc_hi);
      }
    } else if (sub == 0) {
      sm.w_sc[r_lo] = __float2half_rn(0.0f);
      sm.w_sc[r_hi] = __float2half_rn(0.0f);
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int rn = 0; rn < 4; ++rn) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      acc[rn][rm][0] = 0.0f; acc[rn][rm][1] = 0.0f; acc[rn][rm][2] = 0.0f; acc[rn][rm][3] = 0.0f;
    }
  }

  if (b_start < b_end) {
    fitq_sp::FitqSp8Raw<FTYPE> r0_cur, r1_cur;
    if (rg0_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg0_base, b_start, lane, r0_cur);
    if (rg1_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg1_base, b_start, lane, r1_cur);
    stage_x(b_start, 0);
    vx::gpu::cp_async_commit();
    decode_rg_to_smem(warp * 16, rg0_valid, r0_cur);
    decode_rg_to_smem(warp * 16 + 8, rg1_valid, r1_cur);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    const int ar_lane = lane & 15;
    const int a_row_sw = ar_lane & 7;
    const int a_hi_k = lane >> 4;
    const int b_lane_tok = ((lane >> 4) << 3) + (lane & 7);
    const int b_hi_k = (lane >> 3) & 1;

    for (int b = b_start; b < b_end; ++b) {
      const int cur = (b - b_start) & 1;
      const int nxt = cur ^ 1;
      const bool has_nxt = (b + 1 < b_end);
      fitq_sp::FitqSp8Raw<FTYPE> r0_nxt, r1_nxt;
      if (has_nxt) {
        if (rg0_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg0_base, b + 1, lane, r0_nxt);
        if (rg1_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg1_base, b + 1, lane, r1_nxt);
        stage_x(b + 1, nxt);
        vx::gpu::cp_async_commit();
      }

      // Preload token scales for this warp's 8 (rm, col) lanes once per K=128 block
      float as_v[4][2], b_v[4][2];
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
        const int tok1 = tok0 + 1;
        if (tok0 < M) {
          const float2 ss0 = __ldg(reinterpret_cast<const float2*>(&xq[static_cast<size_t>(tok0) * nb + b].scale));
          as_v[rm][0] = ss0.x;
          b_v[rm][0] = (-Tr::kCentre * ss0.y) * ss0.x;
        } else {
          as_v[rm][0] = 0.0f;
          b_v[rm][0] = 0.0f;
        }
        if (tok1 < M) {
          const float2 ss1 = __ldg(reinterpret_cast<const float2*>(&xq[static_cast<size_t>(tok1) * nb + b].scale));
          as_v[rm][1] = ss1.x;
          b_v[rm][1] = (-Tr::kCentre * ss1.y) * ss1.x;
        } else {
          as_v[rm][1] = 0.0f;
          b_v[rm][1] = 0.0f;
        }
      }

      // Two 32N x 32M halves sharing `id[2][4][4]` (32 regs) -> ZERO register spills!
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        int32_t id[2][4][4];
#pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
          for (int rm = 0; rm < 4; ++rm) {
            id[rn][rm][0] = 0; id[rn][rm][1] = 0; id[rn][rm][2] = 0; id[rn][rm][3] = 0;
          }
        }
        const int ar0 = row_w0 + rh * 32 + ar_lane;
        const int ar1 = ar0 + 16;
#pragma unroll
        for (int s32 = 0; s32 < 4; ++s32) {
          uint32_t a0[4], a1[4];
          const int ac = (2 * s32 + a_hi_k) ^ a_row_sw;
          vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[ar0][ac]);
          vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[ar1][ac]);
#pragma unroll
          for (int rp = 0; rp < 2; ++rp) {
            uint32_t bm[4];
            const int bt = tok_w0 + rp * 16 + b_lane_tok;
            const int bc = (2 * s32 + b_hi_k) ^ (bt & 7);
            vx::gpu::ldmatrix_m8n8_x4_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[cur][bt]) + bc);
            const int rm0 = rp * 2, rm1 = rm0 + 1;
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                            a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                            a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                            a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                            a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
          }
        }
        const int r_base_h = row_w0 + rh * 32;
        const float sc0l = __half2float(sm.w_sc[r_base_h + g_id]);
        const float sc0h = __half2float(sm.w_sc[r_base_h + g_id + 8]);
        const float sc1l = __half2float(sm.w_sc[r_base_h + 16 + g_id]);
        const float sc1h = __half2float(sm.w_sc[r_base_h + 16 + g_id + 8]);
        const int rn0 = rh * 2;
        const int rn1 = rn0 + 1;
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          const float as0 = as_v[rm][0], b0 = b_v[rm][0];
          const float as1 = as_v[rm][1], b1 = b_v[rm][1];
          acc[rn0][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][0]), as0, b0), sc0l, acc[rn0][rm][0]);
          acc[rn0][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][1]), as1, b1), sc0l, acc[rn0][rm][1]);
          acc[rn0][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][2]), as0, b0), sc0h, acc[rn0][rm][2]);
          acc[rn0][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][3]), as1, b1), sc0h, acc[rn0][rm][3]);
          acc[rn1][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][0]), as0, b0), sc1l, acc[rn1][rm][0]);
          acc[rn1][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][1]), as1, b1), sc1l, acc[rn1][rm][1]);
          acc[rn1][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][2]), as0, b0), sc1h, acc[rn1][rm][2]);
          acc[rn1][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][3]), as1, b1), sc1h, acc[rn1][rm][3]);
        }
      }

      if (has_nxt) {
        float sc0_lo = 0.0f, sc0_hi = 0.0f, sc1_lo = 0.0f, sc1_hi = 0.0f;
        uint32_t q0_lo[4] = {}, q0_hi[4] = {}, q1_lo[4] = {}, q1_hi[4] = {};
        if (rg0_valid) fitq_sp::fitq_sp8_decode<FTYPE>(r0_nxt, lane, sc0_lo, sc0_hi, q0_lo, q0_hi);
        if (rg1_valid) fitq_sp::fitq_sp8_decode<FTYPE>(r1_nxt, lane, sc1_lo, sc1_hi, q1_lo, q1_hi);
        __syncthreads();
        const int r0_lo = warp * 16 + bi, r0_hi = r0_lo + 4;
        const int r1_lo = warp * 16 + 8 + bi, r1_hi = r1_lo + 4;
        if (rg0_valid) {
          sm.q[r0_lo][sub ^ (r0_lo & 7)] = make_uint4(q0_lo[0], q0_lo[1], q0_lo[2], q0_lo[3]);
          sm.q[r0_hi][sub ^ (r0_hi & 7)] = make_uint4(q0_hi[0], q0_hi[1], q0_hi[2], q0_hi[3]);
          if (sub == 0) { sm.w_sc[r0_lo] = __float2half_rn(sc0_lo); sm.w_sc[r0_hi] = __float2half_rn(sc0_hi); }
        } else if (sub == 0) {
          sm.w_sc[r0_lo] = __float2half_rn(0.0f); sm.w_sc[r0_hi] = __float2half_rn(0.0f);
        }
        if (rg1_valid) {
          sm.q[r1_lo][sub ^ (r1_lo & 7)] = make_uint4(q1_lo[0], q1_lo[1], q1_lo[2], q1_lo[3]);
          sm.q[r1_hi][sub ^ (r1_hi & 7)] = make_uint4(q1_hi[0], q1_hi[1], q1_hi[2], q1_hi[3]);
          if (sub == 0) { sm.w_sc[r1_lo] = __float2half_rn(sc1_lo); sm.w_sc[r1_hi] = __float2half_rn(sc1_hi); }
        } else if (sub == 0) {
          sm.w_sc[r1_lo] = __float2half_rn(0.0f); sm.w_sc[r1_hi] = __float2half_rn(0.0f);
        }
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  if constexpr (SPLIT_K) {
    if (S > 1) {
#pragma unroll
      for (int rn = 0; rn < 4; ++rn) {
        const int out_r0 = row_cta + row_w0 + rn * 16 + g_id;
        const int out_r1 = out_r0 + 8;
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
          const int tok1 = tok0 + 1;
          if (tok0 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * M + tok0) * N + out_r0] = acc[rn][rm][0];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * M + tok0) * N + out_r1] = acc[rn][rm][2];
          }
          if (tok1 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * M + tok1) * N + out_r0] = acc[rn][rm][1];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * M + tok1) * N + out_r1] = acc[rn][rm][3];
          }
        }
      }
      __syncthreads();
      int* sm_last = reinterpret_cast<int*>(raw_sp8_128x128_smem);
      const int tile_id = m_tile * n_tiles + tile;
      if (tid == 0) {
        __threadfence();
        *sm_last = (atomicInc(&split_cnt[tile_id], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (*sm_last) {
        __threadfence();
        const int tile_rows = min(128, N - row_cta);
        const int tile_toks = min(128, M - m_cta);
        const int total_cells = tile_toks * tile_rows;
        for (int e = tid; e < total_cells; e += 256) {
          const int t_loc = e / tile_rows;
          const int r_loc = e - t_loc * tile_rows;
          const int g_tok = m_cta + t_loc;
          const int g_row = row_cta + r_loc;
          float sum = 0.0f;
          for (int ks = 0; ks < S; ++ks) {
            sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * M + g_tok) * N + g_row);
          }
          float* dst = out_segs.ptr(g_tok, g_row);
          *dst = accumulate ? (*dst + sum) : sum;
        }
      }
      return;
    }
  }

#pragma unroll
  for (int rn = 0; rn < 4; ++rn) {
    const int out_r0 = row_cta + row_w0 + rn * 16 + g_id;
    const int out_r1 = out_r0 + 8;
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
      const int tok1 = tok0 + 1;
      if (tok0 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok0, out_r0);
          *p = accumulate ? (*p + acc[rn][rm][0]) : acc[rn][rm][0];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok0, out_r1);
          *p = accumulate ? (*p + acc[rn][rm][2]) : acc[rn][rm][2];
        }
      }
      if (tok1 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok1, out_r0);
          *p = accumulate ? (*p + acc[rn][rm][1]) : acc[rn][rm][1];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok1, out_r1);
          *p = accumulate ? (*p + acc[rn][rm][3]) : acc[rn][rm][3];
        }
      }
    }
  }
#else
  (void)weight_sp; (void)N; (void)K; (void)xq; (void)M; (void)out_segs; (void)accumulate;
  (void)n_tiles; (void)m_tiles; (void)S; (void)split_ws; (void)split_cnt;
#endif
}

// ---- Tier 1b-SP8-IMMA4: Ampere sm_80/sm_86 Native INT4 Tensor Core (`mma.m16n8k64.s4.s4`, 2x INT8 Peak TOP/s!) ----
// Zero-Spill Double-Buffered `64x128x128` (`2N x 4M` warps, `32N x 32M`/warp, ONLY 1 FITQ-SP8 super-tile decode/warp,
// ONLY 1 `__syncthreads()` per `K=128`, `<= 27 KiB` SMEM, `0` bias term for `T3P5/T4/T5`)!
struct alignas(16) FitqAct128S4 {
  float scale;       // x_s4_scale = FitqAct128::scale * (clip / 7.0f)
  float sum_a;       // float(sum(x_s4[0..127])) for exact zero-bias compensation on SyAv T2/T2P5/T3
  uint32_t pad[2];
  uint32_t qs4[16];  // 128 signed int4 rotated activations (64 B = 4 x uint4, 16B aligned for cp.async!)
};
static_assert(sizeof(FitqAct128S4) == 80, "FitqAct128S4 must be 80 bytes (16B aligned)");

template <int FTYPE>
struct FitqSpS4Traits;

template <> struct FitqSpS4Traits<vx::quant::fitq::kFITQ_T2> {
  static constexpr float kStep = 16.0f;
  static constexpr bool kHasBiasRem = true;
  static constexpr float kBiasOverStep =
      (135.5f - vx::quant::fitq::Traits<vx::quant::fitq::kFITQ_T2>::kCentre) / 16.0f;
};
template <> struct FitqSpS4Traits<vx::quant::fitq::kFITQ_T2P5> {
  static constexpr float kStep = 16.0f;
  static constexpr bool kHasBiasRem = true;
  static constexpr float kBiasOverStep =
      (135.5f - vx::quant::fitq::Traits<vx::quant::fitq::kFITQ_T2P5>::kCentre) / 16.0f;
};
template <> struct FitqSpS4Traits<vx::quant::fitq::kFITQ_T3> {
  static constexpr float kStep = 16.0f;
  static constexpr bool kHasBiasRem = true;
  static constexpr float kBiasOverStep =
      (135.5f - vx::quant::fitq::Traits<vx::quant::fitq::kFITQ_T3>::kCentre) / 16.0f;
};
template <> struct FitqSpS4Traits<vx::quant::fitq::kFITQ_T3P5> {
  static constexpr float kStep = 3.0f;
  static constexpr bool kHasBiasRem = false;
};
template <> struct FitqSpS4Traits<vx::quant::fitq::kFITQ_T4> {
  static constexpr float kStep = 4.0f;
  static constexpr bool kHasBiasRem = false;
};
template <> struct FitqSpS4Traits<vx::quant::fitq::kFITQ_T5> {
  static constexpr float kStep = 16.0f;
  static constexpr bool kHasBiasRem = false;
};

template <int FTYPE>
__device__ __forceinline__ uint32_t fitq_sp_u8x4_to_s4_b02(uint32_t q) {
  if constexpr (FTYPE == vx::quant::fitq::kFITQ_T3P5) {
    const uint32_t e = (q & 0x00FF00FFu) * 43u + 0x04AB04ABu;
    const uint32_t o = ((q >> 8) & 0x00FF00FFu) * 43u + 0x04AB04ABu;
    return ((e >> 7) & 0x000F000Fu) | ((o >> 3) & 0x00F000F0u);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T4) {
    const uint32_t u = ((q + 0x01010101u) >> 2) & 0x0F0F0F0Fu;
    const uint32_t s = (u + 0x09090909u) & 0x0F0F0F0Fu;
    return s | (s >> 4);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T5) {
    const uint32_t u = ((q + 0x05050505u) >> 4) & 0x0F0F0F0Fu;
    const uint32_t s = (u + 0x09090909u) & 0x0F0F0F0Fu;
    return s | (s >> 4);
  } else {
    const uint32_t s = ((q >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
    return s | (s >> 4);
  }
}

template <int FTYPE>
__device__ __forceinline__ uint2 fitq_sp_q4_to_s4_u2(const uint32_t (&q)[4]) {
  const uint32_t p0 = fitq_sp_u8x4_to_s4_b02<FTYPE>(q[0]);
  const uint32_t p1 = fitq_sp_u8x4_to_s4_b02<FTYPE>(q[1]);
  const uint32_t p2 = fitq_sp_u8x4_to_s4_b02<FTYPE>(q[2]);
  const uint32_t p3 = fitq_sp_u8x4_to_s4_b02<FTYPE>(q[3]);
  return make_uint2(__byte_perm(p0, p1, 0x6420u), __byte_perm(p2, p3, 0x6420u));
}

inline int fitq_sp_imma4_env_mode() {
  static const int cached = []() {
    const char* env = std::getenv("AXD_IMMA4_MODE");
    if (env && env[0] != '\0') return std::atoi(env);
    return 2;  // Default FFN + Attention (M >= 65, excl. lm_head) on Ampere sm_80/sm_86!
  }();
  return cached;
}

inline float fitq_sp_imma4_clip_sigma() {
  static const float cached = []() {
    const char* env = std::getenv("AXD_IMMA4_CLIP");
    if (env && env[0] != '\0') {
      const float v = std::strtof(env, nullptr);
      return (v > 0.0f) ? v : 100.0f;
    }
    return 3.0f;
  }();
  return cached;
}

inline FitqSpImma4Scratch alloc_fitq_sp_imma4_for_entry(FitqSpStreamScratchEntry& e, int M, int nb, cudaStream_t s) {
  const size_t need_blks = static_cast<size_t>(M) * static_cast<size_t>(nb);
  if (need_blks == 0u) return {};
  if (e.im4.d_xq4 && e.im4.cap_blks >= need_blks) {
    return e.im4;
  }
  if (e.im4.d_xq4) {
    (void)cudaStreamSynchronize(s);
  }
  size_t alloc_blks = std::max<size_t>(need_blks, 131072ull);  // >= 10.0 MiB (covers M=512, K=21504!)
  FitqAct128S4* new_ptr = nullptr;
  if (cudaMalloc(&new_ptr, alloc_blks * sizeof(FitqAct128S4)) != cudaSuccess) {
    (void)cudaGetLastError();
    alloc_blks = need_blks;
    if (cudaMalloc(&new_ptr, alloc_blks * sizeof(FitqAct128S4)) != cudaSuccess) {
      (void)cudaGetLastError();
      return {};
    }
  }
  if (e.im4.d_xq4) (void)cudaFree(e.im4.d_xq4);
  e.im4.d_xq4 = new_ptr;
  e.im4.cap_blks = alloc_blks;
  return e.im4;
}

inline FitqSpImma4Scratch get_fitq_sp_imma4_scratch(int M, int nb, cudaStream_t s = nullptr) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return {};
  const size_t need_blks = static_cast<size_t>(M) * static_cast<size_t>(nb);
  if (need_blks == 0u) return {};
  const bool capturing = fitq_sp_stream_is_capturing(s);
  auto& reg = fitq_sp_scratch_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const FitqSpStreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
  auto it = reg.map.find(key);
  if (it != reg.map.end() && it->second.im4.d_xq4 && it->second.im4.cap_blks >= need_blks) {
    if (capturing) it->second.used_in_capture = true;
    return it->second.im4;
  }
  if (capturing) return {};
  if (it != reg.map.end() && (it->second.pinned || it->second.used_in_capture)) {
    return {};
  }
  auto& entry = reg.map[key];
  return alloc_fitq_sp_imma4_for_entry(entry, M, nb, s);
}

// Zero-SMEM, Zero-Spill Half-Warp (16-lane) `FitqAct128 -> FitqAct128S4` Packer (100% single-pass in registers!):
// Each half-warp reads ONE full 128B cache line (`16 x uint2`), runs 4-step half-warp ACIQ reduction, writes 64B `qs4`.
static __global__ void __launch_bounds__(256, 4) k_pack_fitq_act128_to_s4(
    const FitqAct128* __restrict__ xq, int total_blks, float clip_sigma,
    FitqAct128S4* __restrict__ xq4) {
  const int tid = static_cast<int>(threadIdx.x);
  const int hw = tid >> 4;     // 0..15 half-warps per CTA
  const int hl = tid & 15;     // 0..15 lanes per half-warp
  const unsigned hmask = ((tid & 31) < 16) ? 0x0000FFFFu : 0xFFFF0000u;

  for (int idx = static_cast<int>(blockIdx.x) * 16 + hw; idx < total_blks; idx += static_cast<int>(gridDim.x) * 16) {
    const FitqAct128* ax = xq + idx;
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(ax->qs) + hl);
    const int v0 = static_cast<int>(static_cast<int8_t>(w.x & 0xFFu));
    const int v1 = static_cast<int>(static_cast<int8_t>((w.x >> 8) & 0xFFu));
    const int v2 = static_cast<int>(static_cast<int8_t>((w.x >> 16) & 0xFFu));
    const int v3 = static_cast<int>(static_cast<int8_t>((w.x >> 24) & 0xFFu));
    const int v4 = static_cast<int>(static_cast<int8_t>(w.y & 0xFFu));
    const int v5 = static_cast<int>(static_cast<int8_t>((w.y >> 8) & 0xFFu));
    const int v6 = static_cast<int>(static_cast<int8_t>((w.y >> 16) & 0xFFu));
    const int v7 = static_cast<int>(static_cast<int8_t>((w.y >> 24) & 0xFFu));

    uint32_t sq = static_cast<uint32_t>(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 +
                                        v4 * v4 + v5 * v5 + v6 * v6 + v7 * v7);
    int mx = max(max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))),
                 max(max(abs(v4), abs(v5)), max(abs(v6), abs(v7))));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      sq += __shfl_xor_sync(hmask, sq, o);
      mx = max(mx, __shfl_xor_sync(hmask, mx, o));
    }

    const float rms = sqrtf(static_cast<float>(sq) * (1.0f / 128.0f));
    const float clip = (mx > 0) ? fmaxf(1.0f, fminf(static_cast<float>(mx), clip_sigma * rms)) : 0.0f;
    const float inv = (clip > 0.0f) ? (7.0f / clip) : 0.0f;

    const int q0 = max(-7, min(7, __float2int_rn(static_cast<float>(v0) * inv)));
    const int q1 = max(-7, min(7, __float2int_rn(static_cast<float>(v1) * inv)));
    const int q2 = max(-7, min(7, __float2int_rn(static_cast<float>(v2) * inv)));
    const int q3 = max(-7, min(7, __float2int_rn(static_cast<float>(v3) * inv)));
    const int q4 = max(-7, min(7, __float2int_rn(static_cast<float>(v4) * inv)));
    const int q5 = max(-7, min(7, __float2int_rn(static_cast<float>(v5) * inv)));
    const int q6 = max(-7, min(7, __float2int_rn(static_cast<float>(v6) * inv)));
    const int q7 = max(-7, min(7, __float2int_rn(static_cast<float>(v7) * inv)));

    const uint32_t packed =
        (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4) |
        ((static_cast<uint32_t>(q2) & 0xFu) << 8) | ((static_cast<uint32_t>(q3) & 0xFu) << 12) |
        ((static_cast<uint32_t>(q4) & 0xFu) << 16) | ((static_cast<uint32_t>(q5) & 0xFu) << 20) |
        ((static_cast<uint32_t>(q6) & 0xFu) << 24) | ((static_cast<uint32_t>(q7) & 0xFu) << 28);

    FitqAct128S4* dst = xq4 + idx;
    dst->qs4[hl] = packed;

    int32_t lsum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) lsum += __shfl_xor_sync(hmask, lsum, o);
    if (hl == 0) {
      dst->scale = __ldg(&ax->scale) * (clip * (1.0f / 7.0f));
      dst->sum_a = static_cast<float>(lsum);
    }
  }
}

struct alignas(16) Imma4Sp8Smem64x128 {
  uint4 q[2][64][4];        //  8,192 B (Double-buffered 64 rows x 128 s4, XOR-swizzled: k16 ^ ((r >> 1) & 3))
  uint4 x_qs4[2][128][4];   // 16,384 B (Double-buffered 128 toks x 128 s4, XOR-swizzled: k16 ^ ((r >> 1) & 3))
  float w_sc[2][64];        //    512 B (Pre-multiplied by S4::kStep)
  float x_sc[2][128];       //  1,024 B
  float x_bias[2][128];     //  1,024 B (Only populated/read when S4::kHasBiasRem -> 27,136 B total!)
};
static_assert(sizeof(Imma4Sp8Smem64x128) == 27136, "Imma4Sp8Smem64x128 must stay <= 27 KiB");

template <int FTYPE, bool SPLIT_K = false>
__global__ void __launch_bounds__(256, 2) k_fitq_sp8_imma4_64x128_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128S4* __restrict__ xq4, int M,
    OutSeg4 out_segs, bool accumulate, int n_tiles, int m_tiles,
    int S = 1, float* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  using S4 = FitqSpS4Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kGroupN = 8;
  extern __shared__ __align__(16) uint8_t raw_sp8_imma4_smem[];
  auto& sm = *reinterpret_cast<Imma4Sp8Smem64x128*>(raw_sp8_imma4_smem);

  const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  const int grp_sz = kGroupN * m_tiles;
  const int grp = linear_cta / grp_sz;
  const int in_grp = linear_cta - grp * grp_sz;
  const int grp_n0 = grp * kGroupN;
  const int grp_w = min(kGroupN, n_tiles - grp_n0);
  const int tile = grp_n0 + (in_grp % grp_w);
  const int m_tile = in_grp / grp_w;
  const int row_cta = tile * 64;
  const int m_cta = m_tile * 128;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int bi = lane >> 3;    // 0..3
  const int sub = lane & 7;    // 0..7
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int wn = warp >> 2;    // 0..1 (32 rows/warp -> 2 m16 tiles)
  const int wm = warp & 3;     // 0..3 (32 tokens/warp -> 4 n8 tiles = 2 x ldmatrix.x4!)
  const int row_w0 = wn * 32;
  const int tok_w0 = wm * 32;

  const int nb = K >> 7;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
  const int b_start = SPLIT_K ? ((s * nb) / S) : 0;
  const int b_end = SPLIT_K ? (((s + 1) * nb) / S) : nb;

  const int max_rg = max(0, (N >> 3) - 1);
  const int rg = tile * 8 + warp;
  const bool rg_valid = (rg * 8 < N);
  const uint8_t* rg_base = weight_sp + static_cast<size_t>(min(rg, max_rg)) * nb * kTileBytes;

  auto stage_x = [&](int blk, int buf) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 2;
      const int l4 = idx & 3;
      const int sw_l4 = l4 ^ ((r >> 1) & 3);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128S4* ax = xq4 + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(&sm.x_qs4[buf][r][sw_l4], reinterpret_cast<const uint4*>(ax->qs4) + l4);
        if (l4 == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
          sm.x_sc[buf][r] = ss.x;
          if constexpr (S4::kHasBiasRem) {
            sm.x_bias[buf][r] = (S4::kBiasOverStep * ss.y) * ss.x;
          }
        }
      } else {
        sm.x_qs4[buf][r][sw_l4] = make_uint4(0u, 0u, 0u, 0u);
        if (l4 == 0) {
          sm.x_sc[buf][r] = 0.0f;
          if constexpr (S4::kHasBiasRem) {
            sm.x_bias[buf][r] = 0.0f;
          }
        }
      }
    }
  };

  const int r_lo = warp * 8 + bi;
  const int r_hi = r_lo + 4;
  const int q_k16_lo = (sub >> 1) ^ ((r_lo >> 1) & 3);
  const int q_k16_hi = (sub >> 1) ^ ((r_hi >> 1) & 3);
  const int q_sub_h = sub & 1;

  auto decode_rg_to_smem = [&](int buf, const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
    if (rg_valid) {
      float sc_lo = 0.0f, sc_hi = 0.0f;
      uint32_t q_lo[4], q_hi[4];
      fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
      reinterpret_cast<uint2*>(&sm.q[buf][r_lo][q_k16_lo])[q_sub_h] = fitq_sp_q4_to_s4_u2<FTYPE>(q_lo);
      reinterpret_cast<uint2*>(&sm.q[buf][r_hi][q_k16_hi])[q_sub_h] = fitq_sp_q4_to_s4_u2<FTYPE>(q_hi);
      if (sub == 0) {
        sm.w_sc[buf][r_lo] = sc_lo * S4::kStep;
        sm.w_sc[buf][r_hi] = sc_hi * S4::kStep;
      }
    } else if (sub == 0) {
      sm.w_sc[buf][r_lo] = 0.0f;
      sm.w_sc[buf][r_hi] = 0.0f;
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      acc[rn][rm][0] = 0.0f; acc[rn][rm][1] = 0.0f; acc[rn][rm][2] = 0.0f; acc[rn][rm][3] = 0.0f;
    }
  }

  if (b_start < b_end) {
    fitq_sp::FitqSp8Raw<FTYPE> r_cur;
    if (rg_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg_base, b_start, lane, r_cur);
    stage_x(b_start, 0);
    vx::gpu::cp_async_commit();
    decode_rg_to_smem(0, r_cur);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    const int ar0 = row_w0 + (lane & 15);
    const int ar1 = ar0 + 16;
    const int a_row_sw = (ar0 >> 1) & 3;
    const int a_hi_k = lane >> 4;
    const int b_lane_tok = ((lane >> 4) << 3) | (lane & 7);
    const int b_hi_k = (lane >> 3) & 1;

#pragma unroll 1
    for (int b = b_start; b < b_end; ++b) {
      const int cur = (b - b_start) & 1;
      const int nxt = cur ^ 1;
      const bool has_nxt = (b + 1 < b_end);
      fitq_sp::FitqSp8Raw<FTYPE> r_nxt;
      if (has_nxt) {
        if (rg_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg_base, b + 1, lane, r_nxt);
        stage_x(b + 1, nxt);
        vx::gpu::cp_async_commit();
      }

      int32_t id[2][4][4];
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          id[rn][rm][0] = 0; id[rn][rm][1] = 0; id[rn][rm][2] = 0; id[rn][rm][3] = 0;
        }
      }

      // K-substep 0 (k = 0..63): 8 m16n8k64.s4 MMAs
      {
        uint32_t a0[4], a1[4];
        const int ac = a_hi_k ^ a_row_sw;
        vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[cur][ar0][ac]);
        vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[cur][ar1][ac]);
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
          uint32_t bm[4];
          const int bt = tok_w0 + rp * 16 + b_lane_tok;
          const int bc = b_hi_k ^ ((bt >> 1) & 3);
          vx::gpu::ldmatrix_m8n8_x4_b16(bm, &sm.x_qs4[cur][bt][bc]);
          const int rm0 = rp * 2, rm1 = rm0 + 1;
          vx::gpu::mma_m16n8k64_s32_s4(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                       a0[0], a0[1], a0[2], a0[3], bm[0], bm[1]);
          vx::gpu::mma_m16n8k64_s32_s4(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                       a1[0], a1[1], a1[2], a1[3], bm[0], bm[1]);
          vx::gpu::mma_m16n8k64_s32_s4(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                       a0[0], a0[1], a0[2], a0[3], bm[2], bm[3]);
          vx::gpu::mma_m16n8k64_s32_s4(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                       a1[0], a1[1], a1[2], a1[3], bm[2], bm[3]);
        }
      }
      // Overlap next super-tile decode with MMA latency and cp.async!
      if (has_nxt) {
        decode_rg_to_smem(nxt, r_nxt);
      }
      // K-substep 1 (k = 64..127): 8 m16n8k64.s4 MMAs
      {
        uint32_t a0[4], a1[4];
        const int ac = (2 + a_hi_k) ^ a_row_sw;
        vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[cur][ar0][ac]);
        vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[cur][ar1][ac]);
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
          uint32_t bm[4];
          const int bt = tok_w0 + rp * 16 + b_lane_tok;
          const int bc = (2 + b_hi_k) ^ ((bt >> 1) & 3);
          vx::gpu::ldmatrix_m8n8_x4_b16(bm, &sm.x_qs4[cur][bt][bc]);
          const int rm0 = rp * 2, rm1 = rm0 + 1;
          vx::gpu::mma_m16n8k64_s32_s4(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                       a0[0], a0[1], a0[2], a0[3], bm[0], bm[1]);
          vx::gpu::mma_m16n8k64_s32_s4(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                       a1[0], a1[1], a1[2], a1[3], bm[0], bm[1]);
          vx::gpu::mma_m16n8k64_s32_s4(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                       a0[0], a0[1], a0[2], a0[3], bm[2], bm[3]);
          vx::gpu::mma_m16n8k64_s32_s4(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                       a1[0], a1[1], a1[2], a1[3], bm[2], bm[3]);
        }
      }

      const float sc0l = sm.w_sc[cur][row_w0 + g_id];
      const float sc0h = sm.w_sc[cur][row_w0 + g_id + 8];
      const float sc1l = sm.w_sc[cur][row_w0 + 16 + g_id];
      const float sc1h = sm.w_sc[cur][row_w0 + 16 + g_id + 8];
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        const int c0 = tok_w0 + 8 * rm + 2 * t_id;
        const int c1 = c0 + 1;
        const float as0 = sm.x_sc[cur][c0];
        const float as1 = sm.x_sc[cur][c1];
        if constexpr (S4::kHasBiasRem) {
          const float b0 = sm.x_bias[cur][c0];
          const float b1 = sm.x_bias[cur][c1];
          acc[0][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][0]), as0, b0), sc0l, acc[0][rm][0]);
          acc[0][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][1]), as1, b1), sc0l, acc[0][rm][1]);
          acc[0][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][2]), as0, b0), sc0h, acc[0][rm][2]);
          acc[0][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][3]), as1, b1), sc0h, acc[0][rm][3]);
          acc[1][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][0]), as0, b0), sc1l, acc[1][rm][0]);
          acc[1][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][1]), as1, b1), sc1l, acc[1][rm][1]);
          acc[1][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][2]), as0, b0), sc1h, acc[1][rm][2]);
          acc[1][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][3]), as1, b1), sc1h, acc[1][rm][3]);
        } else {
          const float s0l = as0 * sc0l, s1l = as1 * sc0l;
          const float s0h = as0 * sc0h, s1h = as1 * sc0h;
          const float s2l = as0 * sc1l, s3l = as1 * sc1l;
          const float s2h = as0 * sc1h, s3h = as1 * sc1h;
          acc[0][rm][0] = __fmaf_rn(static_cast<float>(id[0][rm][0]), s0l, acc[0][rm][0]);
          acc[0][rm][1] = __fmaf_rn(static_cast<float>(id[0][rm][1]), s1l, acc[0][rm][1]);
          acc[0][rm][2] = __fmaf_rn(static_cast<float>(id[0][rm][2]), s0h, acc[0][rm][2]);
          acc[0][rm][3] = __fmaf_rn(static_cast<float>(id[0][rm][3]), s1h, acc[0][rm][3]);
          acc[1][rm][0] = __fmaf_rn(static_cast<float>(id[1][rm][0]), s2l, acc[1][rm][0]);
          acc[1][rm][1] = __fmaf_rn(static_cast<float>(id[1][rm][1]), s3l, acc[1][rm][1]);
          acc[1][rm][2] = __fmaf_rn(static_cast<float>(id[1][rm][2]), s2h, acc[1][rm][2]);
          acc[1][rm][3] = __fmaf_rn(static_cast<float>(id[1][rm][3]), s3h, acc[1][rm][3]);
        }
      }

      if (has_nxt) {
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  if constexpr (SPLIT_K) {
    if (S > 1) {
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
        const int out_r0 = row_cta + row_w0 + rn * 16 + g_id;
        const int out_r1 = out_r0 + 8;
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
          const int tok1 = tok0 + 1;
          if (tok0 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * M + tok0) * N + out_r0] = acc[rn][rm][0];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * M + tok0) * N + out_r1] = acc[rn][rm][2];
          }
          if (tok1 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * M + tok1) * N + out_r0] = acc[rn][rm][1];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * M + tok1) * N + out_r1] = acc[rn][rm][3];
          }
        }
      }
      __syncthreads();
      int* sm_last = reinterpret_cast<int*>(raw_sp8_imma4_smem);
      const int tile_id = m_tile * n_tiles + tile;
      if (tid == 0) {
        __threadfence();
        *sm_last = (atomicInc(&split_cnt[tile_id], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (*sm_last) {
        __threadfence();
        const int tile_rows = min(64, N - row_cta);
        const int tile_toks = min(128, M - m_cta);
        const int total_cells = tile_toks * tile_rows;
        for (int e = tid; e < total_cells; e += 256) {
          const int t_loc = e / tile_rows;
          const int r_loc = e - t_loc * tile_rows;
          const int g_tok = m_cta + t_loc;
          const int g_row = row_cta + r_loc;
          float sum = 0.0f;
          for (int ks = 0; ks < S; ++ks) {
            sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * M + g_tok) * N + g_row);
          }
          float* dst = out_segs.ptr(g_tok, g_row);
          *dst = accumulate ? (*dst + sum) : sum;
        }
      }
      return;
    }
  }

  // Coalesced float4 (STG.128) SMEM-transposed epilogue (reuses K-loop SMEM -> 0 extra SMEM, 4x less DRAM traffic!)
  __syncthreads();
  float (*ep)[68] = reinterpret_cast<float (*)[68]>(raw_sp8_imma4_smem);
  const int hw = tid >> 4;
  const int hl = tid & 15;
  const int col0 = hl * 4;
  float* seg_y = out_segs.y[0];
  int seg_start = 0;
  int seg_end = out_segs.end_row[0];
  int seg_ldy = out_segs.ldy[0];
  if (out_segs.nseg > 1 && row_cta >= seg_end) {
    if (out_segs.nseg == 2 || row_cta < out_segs.end_row[1]) {
      seg_start = out_segs.end_row[0]; seg_end = out_segs.end_row[1]; seg_y = out_segs.y[1]; seg_ldy = out_segs.ldy[1];
    } else if (out_segs.nseg == 3 || row_cta < out_segs.end_row[2]) {
      seg_start = out_segs.end_row[1]; seg_end = out_segs.end_row[2]; seg_y = out_segs.y[2]; seg_ldy = out_segs.ldy[2];
    } else {
      seg_start = out_segs.end_row[2]; seg_end = out_segs.end_row[3]; seg_y = out_segs.y[3]; seg_ldy = out_segs.ldy[3];
    }
  }
  const bool fast_vec4 = (row_cta + 64 <= N) && (row_cta + 64 <= seg_end) && (seg_y != nullptr) &&
                         ((reinterpret_cast<uintptr_t>(seg_y) & 15u) == 0u) && ((seg_ldy & 3) == 0) &&
                         (((row_cta - seg_start) & 3) == 0);
  const int seg_col_off = (row_cta - seg_start) + col0;
  const int ep_t0 = wm * 8 + 2 * t_id;
  const int ep_t1 = ep_t0 + 1;
  const int c0 = row_w0 + g_id;
  const int c1 = c0 + 8;
  const int c2 = row_w0 + 16 + g_id;
  const int c3 = c2 + 8;
#pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
    ep[ep_t0][c0] = acc[0][rm][0]; ep[ep_t1][c0] = acc[0][rm][1];
    ep[ep_t0][c1] = acc[0][rm][2]; ep[ep_t1][c1] = acc[0][rm][3];
    ep[ep_t0][c2] = acc[1][rm][0]; ep[ep_t1][c2] = acc[1][rm][1];
    ep[ep_t0][c3] = acc[1][rm][2]; ep[ep_t1][c3] = acc[1][rm][3];
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tok_e = hw + p * 16;
      const int g_tok = m_cta + (tok_e >> 3) * 32 + rm * 8 + (tok_e & 7);
      if (g_tok < M) {
        const float4 v = *reinterpret_cast<const float4*>(&ep[tok_e][col0]);
        if (fast_vec4) {
          float* dst = seg_y + static_cast<size_t>(g_tok) * seg_ldy + seg_col_off;
          if (accumulate) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v.x, cur.y + v.y, cur.z + v.z, cur.w + v.w);
          } else {
            *reinterpret_cast<float4*>(dst) = v;
          }
        } else {
          const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int gr = row_cta + col0 + q;
            if (gr < N) {
              float* dst = out_segs.ptr(g_tok, gr);
              *dst = accumulate ? (*dst + vals[q]) : vals[q];
            }
          }
        }
      }
    }
    if (rm < 3) __syncthreads();
  }
#else
  (void)weight_sp; (void)N; (void)K; (void)xq4; (void)M; (void)out_segs; (void)accumulate;
  (void)n_tiles; (void)m_tiles; (void)S; (void)split_ws; (void)split_cnt;
#endif
}

// High-TOPS Zero-Spill `64x256x128` FITQ-SP8 Ampere INT4 Tensor Core Prefill Kernel (`M >= 193`, e.g. Gemma 4 31B M=512!):
//   - 2x higher weight reuse & 2x fewer super-tile decodes per MAC (`1` super-tile/warp amortized over `32` m16n8k64 MMAs!)
//   - 2-pass `mh = 0..1` reusing `id[2][4][4]` -> `STACK: 0 B`, `42.5-44.5 KiB` SMEM -> 2 CTAs/SM (`16` warps/SM) on `sm_86`!
//   - Coalesced `float4` (`STG.128`) SMEM-transposed epilogue (`0` extra SMEM) + optional Split-K!
template <bool HAS_BIAS>
struct alignas(16) Imma4Sp8Smem64x256 {
  uint4 q[2][64][4];                    //  8,192 B
  uint4 x_qs4[2][256][4];               // 32,768 B
  float w_sc[2][64];                    //    512 B
  float x_sc[2][256];                   //  2,048 B
  float x_bias[2][HAS_BIAS ? 256 : 1];  //  2,048 B (or 8 B -> 43,536 B / 45,568 B total!)
};

template <int FTYPE, bool SPLIT_K = false>
__global__ void __launch_bounds__(256, 2) k_fitq_sp8_imma4_64x256_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128S4* __restrict__ xq4, int M,
    OutSeg4 out_segs, bool accumulate, int n_tiles, int m_tiles,
    int S = 1, float* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  using S4 = FitqSpS4Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kGroupN = 8;
  extern __shared__ __align__(16) uint8_t raw_sp8_imma4_256_smem[];
  auto& sm = *reinterpret_cast<Imma4Sp8Smem64x256<S4::kHasBiasRem>*>(raw_sp8_imma4_256_smem);

  const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  const int grp_sz = kGroupN * m_tiles;
  const int grp = linear_cta / grp_sz;
  const int in_grp = linear_cta - grp * grp_sz;
  const int grp_n0 = grp * kGroupN;
  const int grp_w = min(kGroupN, n_tiles - grp_n0);
  const int tile = grp_n0 + (in_grp % grp_w);
  const int m_tile = in_grp / grp_w;
  const int row_cta = tile * 64;
  const int m_cta = m_tile * 256;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int wn = warp >> 2;    // 0..1 (32 rows/warp -> 2 m16 tiles)
  const int wm = warp & 3;     // 0..3 (64 tokens/warp -> 2 halves x 32 toks)
  const int row_w0 = wn * 32;
  const int tok_w0 = wm * 64;

  const int nb = K >> 7;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
  const int b_start = SPLIT_K ? ((s * nb) / S) : 0;
  const int b_end = SPLIT_K ? (((s + 1) * nb) / S) : nb;

  const int max_rg = max(0, (N >> 3) - 1);
  const int rg = tile * 8 + warp;
  const bool rg_valid = (rg * 8 < N);
  const uint8_t* rg_base = weight_sp + static_cast<size_t>(min(rg, max_rg)) * nb * kTileBytes;

  auto stage_x = [&](int blk, int buf) {
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 2;
      const int l4 = idx & 3;
      const int sw_l4 = l4 ^ ((r >> 1) & 3);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128S4* ax = xq4 + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(&sm.x_qs4[buf][r][sw_l4], reinterpret_cast<const uint4*>(ax->qs4) + l4);
        if (l4 == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
          sm.x_sc[buf][r] = ss.x;
          if constexpr (S4::kHasBiasRem) {
            sm.x_bias[buf][r] = (S4::kBiasOverStep * ss.y) * ss.x;
          }
        }
      } else {
        sm.x_qs4[buf][r][sw_l4] = make_uint4(0u, 0u, 0u, 0u);
        if (l4 == 0) {
          sm.x_sc[buf][r] = 0.0f;
          if constexpr (S4::kHasBiasRem) {
            sm.x_bias[buf][r] = 0.0f;
          }
        }
      }
    }
  };

  auto decode_rg_to_smem = [&](int buf, const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
    const int d_warp = static_cast<int>(threadIdx.x) >> 5;
    const int d_lane = static_cast<int>(threadIdx.x) & 31;
    const int d_bi = d_lane >> 3;
    const int d_sub = d_lane & 7;
    const int d_r_lo = d_warp * 8 + d_bi;
    const int d_r_hi = d_r_lo + 4;
    if (rg_valid) {
      float sc_lo = 0.0f, sc_hi = 0.0f;
      uint32_t q_lo[4], q_hi[4];
      fitq_sp::fitq_sp8_decode<FTYPE>(raw, d_lane, sc_lo, sc_hi, q_lo, q_hi);
      const int k16_lo = (d_sub >> 1) ^ ((d_r_lo >> 1) & 3);
      const int k16_hi = (d_sub >> 1) ^ ((d_r_hi >> 1) & 3);
      const int sub_h = d_sub & 1;
      reinterpret_cast<uint2*>(&sm.q[buf][d_r_lo][k16_lo])[sub_h] = fitq_sp_q4_to_s4_u2<FTYPE>(q_lo);
      reinterpret_cast<uint2*>(&sm.q[buf][d_r_hi][k16_hi])[sub_h] = fitq_sp_q4_to_s4_u2<FTYPE>(q_hi);
      if (d_sub == 0) {
        sm.w_sc[buf][d_r_lo] = sc_lo * S4::kStep;
        sm.w_sc[buf][d_r_hi] = sc_hi * S4::kStep;
      }
    } else if (d_sub == 0) {
      sm.w_sc[buf][d_r_lo] = 0.0f;
      sm.w_sc[buf][d_r_hi] = 0.0f;
    }
  };

  float acc[2][8][4];
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
    for (int rm = 0; rm < 8; ++rm) {
      acc[rn][rm][0] = 0.0f; acc[rn][rm][1] = 0.0f; acc[rn][rm][2] = 0.0f; acc[rn][rm][3] = 0.0f;
    }
  }

  if (b_start < b_end) {
    fitq_sp::FitqSp8Raw<FTYPE> r_cur;
    if (rg_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg_base, b_start, lane, r_cur);
    stage_x(b_start, 0);
    vx::gpu::cp_async_commit();
    decode_rg_to_smem(0, r_cur);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int b = b_start; b < b_end; ++b) {
      const int cur = (b - b_start) & 1;
      const int nxt = cur ^ 1;
      const bool has_nxt = (b + 1 < b_end);
      if (has_nxt) {
        stage_x(b + 1, nxt);
        vx::gpu::cp_async_commit();
      }

      // Zero-Spill 16-LDSM 2-pass M-halves (`mh = 0..1`):
      //   - `r_nxt` loaded AFTER `mh=0` MMAs (`a0/a1/bm` dead -> peak <= 120 regs!) overlapped with 32 I2F+FFMA ops
      //   - `decode_rg_to_smem` runs AFTER `mh=0` scale-accum (`id` dead -> peak <= 99 regs!)
      //   - Parallel `FMUL(as * sc) || I2F(id) -> FFMA` cuts FP32 epilogue dependency depth by 33%!
      fitq_sp::FitqSp8Raw<FTYPE> r_nxt;
#pragma unroll
      for (int mh = 0; mh < 2; ++mh) {
        const int tok_mh = tok_w0 + mh * 32;
        const int rm_off = mh * 4;
        int32_t id[2][4][4];
#pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
          for (int rm = 0; rm < 4; ++rm) {
            id[rn][rm][0] = 0; id[rn][rm][1] = 0; id[rn][rm][2] = 0; id[rn][rm][3] = 0;
          }
        }
        const int l_lane = static_cast<int>(threadIdx.x) & 31;
        const int ar0 = row_w0 + (l_lane & 15);
        const int ar1 = ar0 + 16;
        const int a_row_sw = (ar0 >> 1) & 3;
        const int a_hi_k = l_lane >> 4;
        const int b_lane_tok = ((l_lane >> 4) << 3) | (l_lane & 7);
        const int b_hi_k = (l_lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t a0[4], a1[4];
          const int ac = (2 * ks + a_hi_k) ^ a_row_sw;
          vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[cur][ar0][ac]);
          vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[cur][ar1][ac]);
#pragma unroll
          for (int rp = 0; rp < 2; ++rp) {
            uint32_t bm[4];
            const int bt = tok_mh + rp * 16 + b_lane_tok;
            const int bc = (2 * ks + b_hi_k) ^ ((bt >> 1) & 3);
            vx::gpu::ldmatrix_m8n8_x4_b16(bm, &sm.x_qs4[cur][bt][bc]);
            const int rm0 = rp * 2, rm1 = rm0 + 1;
            vx::gpu::mma_m16n8k64_s32_s4(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                         a0[0], a0[1], a0[2], a0[3], bm[0], bm[1]);
            vx::gpu::mma_m16n8k64_s32_s4(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                         a1[0], a1[1], a1[2], a1[3], bm[0], bm[1]);
            vx::gpu::mma_m16n8k64_s32_s4(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                         a0[0], a0[1], a0[2], a0[3], bm[2], bm[3]);
            vx::gpu::mma_m16n8k64_s32_s4(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                         a1[0], a1[1], a1[2], a1[3], bm[2], bm[3]);
          }
        }
        if (mh == 0 && has_nxt && rg_valid) {
          fitq_sp::fitq_sp8_load<FTYPE, false>(rg_base, b + 1, l_lane, r_nxt);
        }
        const float sc0l = sm.w_sc[cur][row_w0 + g_id];
        const float sc0h = sm.w_sc[cur][row_w0 + g_id + 8];
        const float sc1l = sm.w_sc[cur][row_w0 + 16 + g_id];
        const float sc1h = sm.w_sc[cur][row_w0 + 16 + g_id + 8];
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          const int c0 = tok_mh + 8 * rm + 2 * t_id;
          const int c1 = c0 + 1;
          const float as0 = sm.x_sc[cur][c0];
          const float as1 = sm.x_sc[cur][c1];
          const int rma = rm_off + rm;
          if constexpr (S4::kHasBiasRem) {
            const float b0 = sm.x_bias[cur][c0];
            const float b1 = sm.x_bias[cur][c1];
            acc[0][rma][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][0]), as0, b0), sc0l, acc[0][rma][0]);
            acc[0][rma][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][1]), as1, b1), sc0l, acc[0][rma][1]);
            acc[0][rma][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][2]), as0, b0), sc0h, acc[0][rma][2]);
            acc[0][rma][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][3]), as1, b1), sc0h, acc[0][rma][3]);
            acc[1][rma][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][0]), as0, b0), sc1l, acc[1][rma][0]);
            acc[1][rma][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][1]), as1, b1), sc1l, acc[1][rma][1]);
            acc[1][rma][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][2]), as0, b0), sc1h, acc[1][rma][2]);
            acc[1][rma][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][3]), as1, b1), sc1h, acc[1][rma][3]);
          } else {
            const float s0l = as0 * sc0l, s1l = as1 * sc0l;
            const float s0h = as0 * sc0h, s1h = as1 * sc0h;
            const float s2l = as0 * sc1l, s3l = as1 * sc1l;
            const float s2h = as0 * sc1h, s3h = as1 * sc1h;
            acc[0][rma][0] = __fmaf_rn(static_cast<float>(id[0][rm][0]), s0l, acc[0][rma][0]);
            acc[0][rma][1] = __fmaf_rn(static_cast<float>(id[0][rm][1]), s1l, acc[0][rma][1]);
            acc[0][rma][2] = __fmaf_rn(static_cast<float>(id[0][rm][2]), s0h, acc[0][rma][2]);
            acc[0][rma][3] = __fmaf_rn(static_cast<float>(id[0][rm][3]), s1h, acc[0][rma][3]);
            acc[1][rma][0] = __fmaf_rn(static_cast<float>(id[1][rm][0]), s2l, acc[1][rma][0]);
            acc[1][rma][1] = __fmaf_rn(static_cast<float>(id[1][rm][1]), s3l, acc[1][rma][1]);
            acc[1][rma][2] = __fmaf_rn(static_cast<float>(id[1][rm][2]), s2h, acc[1][rma][2]);
            acc[1][rma][3] = __fmaf_rn(static_cast<float>(id[1][rm][3]), s3h, acc[1][rma][3]);
          }
        }
        if (mh == 0 && has_nxt) {
          decode_rg_to_smem(nxt, r_nxt);
        }
      }

      if (has_nxt) {
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  if constexpr (SPLIT_K) {
    if (S > 1) {
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
        const int out_r0 = row_cta + row_w0 + rn * 16 + g_id;
        const int out_r1 = out_r0 + 8;
#pragma unroll
        for (int rm = 0; rm < 8; ++rm) {
          const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
          const int tok1 = tok0 + 1;
          if (tok0 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * M + tok0) * N + out_r0] = acc[rn][rm][0];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * M + tok0) * N + out_r1] = acc[rn][rm][2];
          }
          if (tok1 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * M + tok1) * N + out_r0] = acc[rn][rm][1];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * M + tok1) * N + out_r1] = acc[rn][rm][3];
          }
        }
      }
      __syncthreads();
      int* sm_last = reinterpret_cast<int*>(raw_sp8_imma4_256_smem);
      const int tile_id = m_tile * n_tiles + tile;
      if (tid == 0) {
        __threadfence();
        *sm_last = (atomicInc(&split_cnt[tile_id], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (*sm_last) {
        __threadfence();
        const int tile_rows = min(64, N - row_cta);
        const int tile_toks = min(256, M - m_cta);
        const int total_cells = tile_toks * tile_rows;
        for (int e = tid; e < total_cells; e += 256) {
          const int t_loc = e / tile_rows;
          const int r_loc = e - t_loc * tile_rows;
          const int g_tok = m_cta + t_loc;
          const int g_row = row_cta + r_loc;
          float sum = 0.0f;
          for (int ks = 0; ks < S; ++ks) {
            sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * M + g_tok) * N + g_row);
          }
          float* dst = out_segs.ptr(g_tok, g_row);
          *dst = accumulate ? (*dst + sum) : sum;
        }
      }
      return;
    }
  }

  // Coalesced float4 (STG.128) SMEM-transposed epilogue (reuses K-loop SMEM -> 0 extra SMEM!)
  __syncthreads();
  float (*ep)[68] = reinterpret_cast<float (*)[68]>(raw_sp8_imma4_256_smem);
  const int hw = tid >> 4;
  const int hl = tid & 15;
  const int col0 = hl * 4;
  float* seg_y = out_segs.y[0];
  int seg_start = 0;
  int seg_end = out_segs.end_row[0];
  int seg_ldy = out_segs.ldy[0];
  if (out_segs.nseg > 1 && row_cta >= seg_end) {
    if (out_segs.nseg == 2 || row_cta < out_segs.end_row[1]) {
      seg_start = out_segs.end_row[0]; seg_end = out_segs.end_row[1]; seg_y = out_segs.y[1]; seg_ldy = out_segs.ldy[1];
    } else if (out_segs.nseg == 3 || row_cta < out_segs.end_row[2]) {
      seg_start = out_segs.end_row[1]; seg_end = out_segs.end_row[2]; seg_y = out_segs.y[2]; seg_ldy = out_segs.ldy[2];
    } else {
      seg_start = out_segs.end_row[2]; seg_end = out_segs.end_row[3]; seg_y = out_segs.y[3]; seg_ldy = out_segs.ldy[3];
    }
  }
  const bool fast_vec4 = (row_cta + 64 <= N) && (row_cta + 64 <= seg_end) && (seg_y != nullptr) &&
                         ((reinterpret_cast<uintptr_t>(seg_y) & 15u) == 0u) && ((seg_ldy & 3) == 0) &&
                         (((row_cta - seg_start) & 3) == 0);
  const int seg_col_off = (row_cta - seg_start) + col0;
  const int ep_t0 = wm * 8 + 2 * t_id;
  const int ep_t1 = ep_t0 + 1;
  const int c0 = row_w0 + g_id;
  const int c1 = c0 + 8;
  const int c2 = row_w0 + 16 + g_id;
  const int c3 = c2 + 8;
#pragma unroll
  for (int rm = 0; rm < 8; ++rm) {
    ep[ep_t0][c0] = acc[0][rm][0]; ep[ep_t1][c0] = acc[0][rm][1];
    ep[ep_t0][c1] = acc[0][rm][2]; ep[ep_t1][c1] = acc[0][rm][3];
    ep[ep_t0][c2] = acc[1][rm][0]; ep[ep_t1][c2] = acc[1][rm][1];
    ep[ep_t0][c3] = acc[1][rm][2]; ep[ep_t1][c3] = acc[1][rm][3];
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tok_e = hw + p * 16;
      const int g_tok = m_cta + (tok_e >> 3) * 64 + rm * 8 + (tok_e & 7);
      if (g_tok < M) {
        const float4 v = *reinterpret_cast<const float4*>(&ep[tok_e][col0]);
        if (fast_vec4) {
          float* dst = seg_y + static_cast<size_t>(g_tok) * seg_ldy + seg_col_off;
          if (accumulate) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v.x, cur.y + v.y, cur.z + v.z, cur.w + v.w);
          } else {
            *reinterpret_cast<float4*>(dst) = v;
          }
        } else {
          const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int gr = row_cta + col0 + q;
            if (gr < N) {
              float* dst = out_segs.ptr(g_tok, gr);
              *dst = accumulate ? (*dst + vals[q]) : vals[q];
            }
          }
        }
      }
    }
    if (rm < 7) __syncthreads();
  }
#else
  (void)weight_sp; (void)N; (void)K; (void)xq4; (void)M; (void)out_segs; (void)accumulate;
  (void)n_tiles; (void)m_tiles; (void)S; (void)split_ws; (void)split_cnt;
#endif
}

// ---- Tier 1b-SP8-LM-Argmax: Zero-d_logits Fused `FITQ-SP8` LM Head + In-Register Block Argmax (M=1..256+) ----
// Eliminates `262K x M x 4 B` (`33.6 MB` @ M=16, `537 MB` @ C=16 M=256) global `d_logits` DRAM traffic on greedy steps!
inline constexpr int kFitqLmArgmaxMaxChunks = 1024;

static __global__ void __launch_bounds__(256) k_fitq_sp8_lm_argmax_stage2(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int num_chunks,
    int32_t* __restrict__ argmax_out) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t base = static_cast<size_t>(m) * static_cast<size_t>(num_chunks);
  float v = -3.402823466e+38f;
  int32_t idx = 0;
  for (int i = tid; i < num_chunks; i += 256) {
    const float cv = __ldg(part_val + base + i);
    const int32_t ci = __ldg(part_idx + base + i);
    if (cv > v || (cv == v && ci < idx)) { v = cv; idx = ci; }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
  if (lane == 0) { s_val[warp] = v; s_idx[warp] = idx; }
  __syncthreads();
  if (warp == 0) {
    v = (lane < 8) ? s_val[lane] : -3.402823466e+38f;
    idx = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0 && argmax_out) argmax_out[m] = idx;
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(128, 6) k_fitq_sp8_lm_argmax_m1_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq,
    int num_chunks,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kDepth = (FTYPE == vx::quant::fitq::kFITQ_T5) ? 2 : 3;

  __shared__ float sm_v[16];
  __shared__ int32_t sm_i[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = K >> 7;
  const int n_tiles = (N + 31) / 32;
  const int max_rg = max(0, (N >> 3) - 1);
  const int chunk = static_cast<int>(blockIdx.x);

  float best_v = -3.402823466e+38f;
  int32_t best_i = 0;

  for (int tile = chunk; tile < n_tiles; tile += num_chunks) {
    const int rg = tile * 4 + warp;
    const int row0 = rg * 8;
    if (row0 >= N) continue;
    const uint8_t* rg_base = weight_sp + static_cast<size_t>(min(rg, max_rg)) * nb * kTileBytes;
    float acc_lo = 0.0f, acc_hi = 0.0f;
    if (nb > 0) {
      fitq_sp::FitqSp8Raw<FTYPE> rb[kDepth];
#pragma unroll
      for (int k = 0; k < kDepth; ++k) {
        if (k < nb) fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, k, lane, rb[k]);
      }
      auto consume1 = [&](int b, const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
        float sc_lo = 0.0f, sc_hi = 0.0f;
        uint32_t q_lo[4], q_hi[4];
        fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
        const int4 xq4 = __ldg(reinterpret_cast<const int4*>(xq[b].qs) + sub);
        int32_t ilo = dp4a_u8s8(q_lo[0], xq4.x, 0);
        ilo = dp4a_u8s8(q_lo[1], xq4.y, ilo);
        ilo = dp4a_u8s8(q_lo[2], xq4.z, ilo);
        ilo = dp4a_u8s8(q_lo[3], xq4.w, ilo);
        int32_t ihi = dp4a_u8s8(q_hi[0], xq4.x, 0);
        ihi = dp4a_u8s8(q_hi[1], xq4.y, ihi);
        ihi = dp4a_u8s8(q_hi[2], xq4.z, ihi);
        ihi = dp4a_u8s8(q_hi[3], xq4.w, ihi);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 1);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 2);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 4);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 1);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 2);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 4);
        if (sub == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&xq[b].scale));
          acc_lo += __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(ilo)) * (sc_lo * ss.x);
          acc_hi += __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(ihi)) * (sc_hi * ss.x);
        }
      };
      for (int b0 = 0; b0 < nb; b0 += kDepth) {
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
          const int b = b0 + k;
          if (b < nb) {
            consume1(b, rb[k]);
            if (b + kDepth < nb) fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b + kDepth, lane, rb[k]);
          }
        }
      }
    }
    if (sub == 0) {
      const int r_lo = row0 + bi;
      const int r_hi = r_lo + 4;
      if (r_lo < N && (acc_lo > best_v || (acc_lo == best_v && r_lo < best_i))) {
        best_v = acc_lo; best_i = r_lo;
      }
      if (r_hi < N && (acc_hi > best_v || (acc_hi == best_v && r_hi < best_i))) {
        best_v = acc_hi; best_i = r_hi;
      }
    }
  }

  if (sub == 0) {
    sm_v[warp * 4 + bi] = best_v;
    sm_i[warp * 4 + bi] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = sm_v[0];
    int32_t bi_idx = sm_i[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) {
      if (sm_v[i] > bv || (sm_v[i] == bv && sm_i[i] < bi_idx)) {
        bv = sm_v[i]; bi_idx = sm_i[i];
      }
    }
    part_val[chunk] = bv;
    part_idx[chunk] = bi_idx;
  }
}

template <int FTYPE, int MTILE>
__global__ void __launch_bounds__(128, (MTILE <= 32) ? 4 : 2) k_fitq_sp8_lm_argmax_imma_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    int num_chunks,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kMTiles8 = MTILE / 8;
  static constexpr int kChunk = ImmaSp8Smem<MTILE>::kChunkBlks;
  extern __shared__ __align__(16) uint8_t raw_lm_smem[];
  auto& sm = *reinterpret_cast<ImmaSp8Smem<MTILE>*>(raw_lm_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int nb = K >> 7;
  const int n_tiles = (N + 63) / 64;
  const int max_rg = max(0, (N >> 3) - 1);
  const int chunk = static_cast<int>(blockIdx.x);
  const int m_cta = static_cast<int>(blockIdx.y) * MTILE;

  const int sc_src = (g_id & 3) << 3;
  const int a_r = lane & 15;
  const int a_row_sw = a_r & 7;
  const int a_hi_k = lane >> 4;
  const int b_lane_tok_x4 = ((lane >> 4) << 3) + (lane & 7);
  const int b_lane_tok_x2 = lane & 7;
  const int b_hi_k = (lane >> 3) & 1;

  float best_v[kMTiles8][2];
  int32_t best_i[kMTiles8][2];
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    best_v[mt][0] = -3.402823466e+38f; best_i[mt][0] = 0;
    best_v[mt][1] = -3.402823466e+38f; best_i[mt][1] = 0;
  }

  for (int tile = chunk; tile < n_tiles; tile += num_chunks) {
    const int row_base = tile * 64 + warp * 16;
    const bool warp_valid = (row_base < N);
    const int rg0 = min(tile * 8 + warp * 2, max_rg);
    const int rg1 = min(rg0 + 1, max_rg);
    const uint8_t* rg0_base = weight_sp + static_cast<size_t>(rg0) * nb * kTileBytes;
    const uint8_t* rg1_base = weight_sp + static_cast<size_t>(rg1) * nb * kTileBytes;

    float acc[kMTiles8][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles8; ++mt) {
      acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    for (int b0 = 0; b0 < nb; b0 += kChunk) {
      const int rem = min(kChunk, nb - b0);
      const int total_u4 = rem * MTILE * 8;
      for (int idx = tid; idx < total_u4; idx += 128) {
        const int bj = idx / (MTILE * 8);
        const int in_b = idx - bj * (MTILE * 8);
        const int r = in_b >> 3;
        const int l8 = in_b & 7;
        const int sw_l8 = l8 ^ (r & 7);
        const int tok = m_cta + r;
        if (tok < M) {
          const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + (b0 + bj);
          vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[bj][r]) + sw_l8,
                                   reinterpret_cast<const uint4*>(ax->qs) + l8);
          if (l8 == 0) {
            const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
            sm.x_sc[bj][r] = ss.x;
            sm.x_sum[bj][r] = (-Tr::kCentre * ss.y) * ss.x;
          }
        } else {
          reinterpret_cast<uint4*>(sm.x_qs[bj][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
          if (l8 == 0) {
            sm.x_sc[bj][r] = 0.0f;
            sm.x_sum[bj][r] = 0.0f;
          }
        }
      }
      vx::gpu::cp_async_commit();
      fitq_sp::FitqSp8Raw<FTYPE> r0_cur, r1_cur;
      if (warp_valid) {
        fitq_sp::fitq_sp8_load<FTYPE, true>(rg0_base, b0, lane, r0_cur);
        fitq_sp::fitq_sp8_load<FTYPE, true>(rg1_base, b0, lane, r1_cur);
      }
      vx::gpu::cp_async_wait<0>();
      __syncthreads();

      if (warp_valid) {
        for (int bj = 0; bj < rem; ++bj) {
          fitq_sp::FitqSp8Raw<FTYPE> r0_nxt, r1_nxt;
          if (bj + 1 < rem) {
            fitq_sp::fitq_sp8_load<FTYPE, true>(rg0_base, b0 + bj + 1, lane, r0_nxt);
            fitq_sp::fitq_sp8_load<FTYPE, true>(rg1_base, b0 + bj + 1, lane, r1_nxt);
          }
          float sc0_lo = 0.0f, sc0_hi = 0.0f, sc1_lo = 0.0f, sc1_hi = 0.0f;
          const int sw_lo = sub ^ (bi & 7);
          const int sw_hi = sub ^ ((4 + bi) & 7);
          {
            uint32_t q_lo[4], q_hi[4];
            fitq_sp::fitq_sp8_decode<FTYPE>(r0_cur, lane, sc0_lo, sc0_hi, q_lo, q_hi);
            sm.q[warp][bi][sw_lo] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
            sm.q[warp][4 + bi][sw_hi] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
          }
          {
            uint32_t q_lo[4], q_hi[4];
            fitq_sp::fitq_sp8_decode<FTYPE>(r1_cur, lane, sc1_lo, sc1_hi, q_lo, q_hi);
            sm.q[warp][8 + bi][sw_lo] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
            sm.q[warp][12 + bi][sw_hi] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
          }
          __syncwarp();
          int32_t id[kMTiles8][4];
#pragma unroll
          for (int mt = 0; mt < kMTiles8; ++mt) {
            id[mt][0] = 0; id[mt][1] = 0; id[mt][2] = 0; id[mt][3] = 0;
          }
#pragma unroll
          for (int s32 = 0; s32 < 4; ++s32) {
            uint32_t a[4];
            const int ac = (2 * s32 + a_hi_k) ^ a_row_sw;
            vx::gpu::ldmatrix_m8n8_x4_b16(a, &sm.q[warp][a_r][ac]);
            if constexpr (MTILE == 8) {
              uint32_t bm[2];
              const int bc = (2 * s32 + b_hi_k) ^ b_lane_tok_x2;
              vx::gpu::ldmatrix_m8n8_x2_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[bj][b_lane_tok_x2]) + bc);
              vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][0], id[0][1], id[0][2], id[0][3],
                                              a[0], a[1], a[2], a[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
            } else {
              static constexpr int kMTiles16 = MTILE / 16;
#pragma unroll
              for (int rp = 0; rp < kMTiles16; ++rp) {
                uint32_t bm[4];
                const int bt = rp * 16 + b_lane_tok_x4;
                const int bc = (2 * s32 + b_hi_k) ^ (bt & 7);
                vx::gpu::ldmatrix_m8n8_x4_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[bj][bt]) + bc);
                const int mt0 = rp * 2, mt1 = mt0 + 1;
                vx::gpu::mma_m16n8k32_s32_u8_s8(id[mt0][0], id[mt0][1], id[mt0][2], id[mt0][3],
                                                a[0], a[1], a[2], a[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
                vx::gpu::mma_m16n8k32_s32_u8_s8(id[mt1][0], id[mt1][1], id[mt1][2], id[mt1][3],
                                                a[0], a[1], a[2], a[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
              }
            }
          }
          __syncwarp();
          const float s0l = __shfl_sync(0xffffffffu, sc0_lo, sc_src);
          const float s0h = __shfl_sync(0xffffffffu, sc0_hi, sc_src);
          const float s1l = __shfl_sync(0xffffffffu, sc1_lo, sc_src);
          const float s1h = __shfl_sync(0xffffffffu, sc1_hi, sc_src);
          const float sc_lo = (g_id < 4) ? s0l : s0h;
          const float sc_hi = (g_id < 4) ? s1l : s1h;
#pragma unroll
          for (int mt = 0; mt < kMTiles8; ++mt) {
            const int c0 = 8 * mt + 2 * t_id, c1 = c0 + 1;
            const float as0 = sm.x_sc[bj][c0], b0v = sm.x_sum[bj][c0];
            const float as1 = sm.x_sc[bj][c1], b1v = sm.x_sum[bj][c1];
            acc[mt][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[mt][0]), as0, b0v), sc_lo, acc[mt][0]);
            acc[mt][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[mt][1]), as1, b1v), sc_lo, acc[mt][1]);
            acc[mt][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[mt][2]), as0, b0v), sc_hi, acc[mt][2]);
            acc[mt][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[mt][3]), as1, b1v), sc_hi, acc[mt][3]);
          }
          if (bj + 1 < rem) { r0_cur = r0_nxt; r1_cur = r1_nxt; }
        }
      }
      if (b0 + kChunk < nb) __syncthreads();
    }
    if (warp_valid) {
      const int out_r0 = row_base + g_id;
      const int out_r1 = out_r0 + 8;
#pragma unroll
      for (int mt = 0; mt < kMTiles8; ++mt) {
        if (out_r0 < N) {
          if (acc[mt][0] > best_v[mt][0] || (acc[mt][0] == best_v[mt][0] && out_r0 < best_i[mt][0])) {
            best_v[mt][0] = acc[mt][0]; best_i[mt][0] = out_r0;
          }
          if (acc[mt][1] > best_v[mt][1] || (acc[mt][1] == best_v[mt][1] && out_r0 < best_i[mt][1])) {
            best_v[mt][1] = acc[mt][1]; best_i[mt][1] = out_r0;
          }
        }
        if (out_r1 < N) {
          if (acc[mt][2] > best_v[mt][0] || (acc[mt][2] == best_v[mt][0] && out_r1 < best_i[mt][0])) {
            best_v[mt][0] = acc[mt][2]; best_i[mt][0] = out_r1;
          }
          if (acc[mt][3] > best_v[mt][1] || (acc[mt][3] == best_v[mt][1] && out_r1 < best_i[mt][1])) {
            best_v[mt][1] = acc[mt][3]; best_i[mt][1] = out_r1;
          }
        }
      }
    }
    __syncthreads();
  }

  // Reduce across the 8 `g_id` lanes (keeping `t_id` fixed via XOR masks 4, 8, 16)
  float* red_v = reinterpret_cast<float*>(raw_lm_smem);
  int32_t* red_i = reinterpret_cast<int32_t*>(red_v + 4 * MTILE);
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    float v0 = best_v[mt][0], v1 = best_v[mt][1];
    int32_t i0 = best_i[mt][0], i1 = best_i[mt][1];
#pragma unroll
    for (int mask = 4; mask <= 16; mask <<= 1) {
      const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
      const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, mask);
      if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
      const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
      const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, mask);
      if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
    }
    if (g_id == 0) {
      const int c0 = 8 * mt + 2 * t_id;
      red_v[warp * MTILE + c0] = v0;     red_i[warp * MTILE + c0] = i0;
      red_v[warp * MTILE + c0 + 1] = v1; red_i[warp * MTILE + c0 + 1] = i1;
    }
  }
  __syncthreads();
  if (tid < MTILE) {
    const int tok = m_cta + tid;
    if (tok < M) {
      float bv = red_v[tid];
      int32_t bi_idx = red_i[tid];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        const float ov = red_v[w * MTILE + tid];
        const int32_t oi = red_i[w * MTILE + tid];
        if (ov > bv || (ov == bv && oi < bi_idx)) { bv = ov; bi_idx = oi; }
      }
      const size_t out_off = static_cast<size_t>(tok) * static_cast<size_t>(num_chunks) + chunk;
      part_val[out_off] = bv;
      part_idx[out_off] = bi_idx;
    }
  }
#else
  (void)weight_sp; (void)N; (void)K; (void)xq; (void)M; (void)num_chunks; (void)part_val; (void)part_idx;
#endif
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 2) k_fitq_sp8_lm_argmax_128x64_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    int num_chunks,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  extern __shared__ __align__(16) uint8_t raw_lm64_smem[];
  auto& sm = *reinterpret_cast<ImmaSp8Smem128x64*>(raw_lm64_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int wn = warp >> 1;    // 0..3 (32 rows/warp)
  const int wm = warp & 1;     // 0..1 (32 tokens/warp)
  const int row_w0 = wn * 32;
  const int tok_w0 = wm * 32;

  const int nb = K >> 7;
  const int n_tiles = (N + 127) / 128;
  const int max_rg = max(0, (N >> 3) - 1);
  const int chunk = static_cast<int>(blockIdx.x);
  const int m_cta = static_cast<int>(blockIdx.y) * 64;

  const int ar0 = row_w0 + (lane & 15);
  const int ar1 = ar0 + 16;
  const int a_row_sw = ar0 & 7;
  const int a_hi_k = lane >> 4;
  const int b_lane_tok = ((lane >> 4) << 3) + (lane & 7);
  const int b_hi_k = (lane >> 3) & 1;

  auto stage_x = [&](int blk, int buf) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 3;
      const int l8 = idx & 7;
      const int sw_l8 = l8 ^ (r & 7);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[buf][r]) + sw_l8,
                                 reinterpret_cast<const uint4*>(ax->qs) + l8);
      } else {
        reinterpret_cast<uint4*>(sm.x_qs[buf][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto decode_rg_to_smem = [&](int buf, int r_base, bool valid, const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
    const int r_lo = r_base + bi;
    const int r_hi = r_lo + 4;
    if (valid) {
      float sc_lo = 0.0f, sc_hi = 0.0f;
      uint32_t q_lo[4], q_hi[4];
      fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
      sm.q[buf][r_lo][sub ^ (r_lo & 7)] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
      sm.q[buf][r_hi][sub ^ (r_hi & 7)] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
      if (sub == 0) {
        sm.w_sc[buf][r_lo] = __float2half_rn(sc_lo);
        sm.w_sc[buf][r_hi] = __float2half_rn(sc_hi);
      }
    } else if (sub == 0) {
      sm.w_sc[buf][r_lo] = __float2half_rn(0.0f);
      sm.w_sc[buf][r_hi] = __float2half_rn(0.0f);
    }
  };

  float best_v[4][2];
  int32_t best_i[4][2];
#pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
    best_v[rm][0] = -3.402823466e+38f; best_i[rm][0] = 0;
    best_v[rm][1] = -3.402823466e+38f; best_i[rm][1] = 0;
  }

  for (int tile = chunk; tile < n_tiles; tile += num_chunks) {
    const int row_cta = tile * 128;
    const int rg0 = tile * 16 + warp * 2;
    const int rg1 = rg0 + 1;
    const bool rg0_valid = (rg0 * 8 < N);
    const bool rg1_valid = (rg1 * 8 < N);
    const uint8_t* rg0_base = weight_sp + static_cast<size_t>(min(rg0, max_rg)) * nb * kTileBytes;
    const uint8_t* rg1_base = weight_sp + static_cast<size_t>(min(rg1, max_rg)) * nb * kTileBytes;

    float acc[2][4][4];
#pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        acc[rn][rm][0] = 0.0f; acc[rn][rm][1] = 0.0f; acc[rn][rm][2] = 0.0f; acc[rn][rm][3] = 0.0f;
      }
    }

    if (nb > 0) {
      fitq_sp::FitqSp8Raw<FTYPE> r0_cur, r1_cur;
      if (rg0_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg0_base, 0, lane, r0_cur);
      if (rg1_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg1_base, 0, lane, r1_cur);
      stage_x(0, 0);
      vx::gpu::cp_async_commit();
      decode_rg_to_smem(0, warp * 16, rg0_valid, r0_cur);
      decode_rg_to_smem(0, warp * 16 + 8, rg1_valid, r1_cur);
      vx::gpu::cp_async_wait<0>();
      __syncthreads();

      for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (b + 1 < nb);
        fitq_sp::FitqSp8Raw<FTYPE> r0_nxt, r1_nxt;
        if (has_nxt) {
          if (rg0_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg0_base, b + 1, lane, r0_nxt);
          if (rg1_valid) fitq_sp::fitq_sp8_load<FTYPE, false>(rg1_base, b + 1, lane, r1_nxt);
          stage_x(b + 1, nxt);
          vx::gpu::cp_async_commit();
        }
        int32_t id[2][4][4];
#pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
          for (int rm = 0; rm < 4; ++rm) {
            id[rn][rm][0] = 0; id[rn][rm][1] = 0; id[rn][rm][2] = 0; id[rn][rm][3] = 0;
          }
        }
#pragma unroll
        for (int s32 = 0; s32 < 2; ++s32) {
          uint32_t a0[4], a1[4];
          const int ac = (2 * s32 + a_hi_k) ^ a_row_sw;
          vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[cur][ar0][ac]);
          vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[cur][ar1][ac]);
#pragma unroll
          for (int rp = 0; rp < 2; ++rp) {
            uint32_t bm[4];
            const int bt = tok_w0 + rp * 16 + b_lane_tok;
            const int bc = (2 * s32 + b_hi_k) ^ (bt & 7);
            vx::gpu::ldmatrix_m8n8_x4_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[cur][bt]) + bc);
            const int rm0 = rp * 2, rm1 = rm0 + 1;
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                            a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                            a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                            a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                            a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
          }
        }
        if (has_nxt) decode_rg_to_smem(nxt, warp * 16, rg0_valid, r0_nxt);
#pragma unroll
        for (int s32 = 2; s32 < 4; ++s32) {
          uint32_t a0[4], a1[4];
          const int ac = (2 * s32 + a_hi_k) ^ a_row_sw;
          vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[cur][ar0][ac]);
          vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[cur][ar1][ac]);
#pragma unroll
          for (int rp = 0; rp < 2; ++rp) {
            uint32_t bm[4];
            const int bt = tok_w0 + rp * 16 + b_lane_tok;
            const int bc = (2 * s32 + b_hi_k) ^ (bt & 7);
            vx::gpu::ldmatrix_m8n8_x4_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[cur][bt]) + bc);
            const int rm0 = rp * 2, rm1 = rm0 + 1;
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                            a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                            a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                            a0[0], a0[1], a0[2], a0[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                            a1[0], a1[1], a1[2], a1[3], static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
          }
        }
        const float sc0l = __half2float(sm.w_sc[cur][row_w0 + g_id]);
        const float sc0h = __half2float(sm.w_sc[cur][row_w0 + g_id + 8]);
        const float sc1l = __half2float(sm.w_sc[cur][row_w0 + 16 + g_id]);
        const float sc1h = __half2float(sm.w_sc[cur][row_w0 + 16 + g_id + 8]);
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
          const int tok1 = tok0 + 1;
          float as0 = 0.0f, b0 = 0.0f, as1 = 0.0f, b1 = 0.0f;
          if (tok0 < M) {
            const float2 ss0 = __ldg(reinterpret_cast<const float2*>(&xq[static_cast<size_t>(tok0) * nb + b].scale));
            as0 = ss0.x; b0 = (-Tr::kCentre * ss0.y) * as0;
          }
          if (tok1 < M) {
            const float2 ss1 = __ldg(reinterpret_cast<const float2*>(&xq[static_cast<size_t>(tok1) * nb + b].scale));
            as1 = ss1.x; b1 = (-Tr::kCentre * ss1.y) * as1;
          }
          acc[0][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][0]), as0, b0), sc0l, acc[0][rm][0]);
          acc[0][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][1]), as1, b1), sc0l, acc[0][rm][1]);
          acc[0][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][2]), as0, b0), sc0h, acc[0][rm][2]);
          acc[0][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][3]), as1, b1), sc0h, acc[0][rm][3]);
          acc[1][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][0]), as0, b0), sc1l, acc[1][rm][0]);
          acc[1][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][1]), as1, b1), sc1l, acc[1][rm][1]);
          acc[1][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][2]), as0, b0), sc1h, acc[1][rm][2]);
          acc[1][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][3]), as1, b1), sc1h, acc[1][rm][3]);
        }
        if (has_nxt) {
          decode_rg_to_smem(nxt, warp * 16 + 8, rg1_valid, r1_nxt);
          vx::gpu::cp_async_wait<0>();
          __syncthreads();
        }
      }
    }

#pragma unroll 1
    for (int rn = 0; rn < 2; ++rn) {
      const int out_r0 = row_cta + row_w0 + rn * 16 + g_id;
      const int out_r1 = out_r0 + 8;
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        if (out_r0 < N) {
          if (acc[rn][rm][0] > best_v[rm][0] || (acc[rn][rm][0] == best_v[rm][0] && out_r0 < best_i[rm][0])) {
            best_v[rm][0] = acc[rn][rm][0]; best_i[rm][0] = out_r0;
          }
          if (acc[rn][rm][1] > best_v[rm][1] || (acc[rn][rm][1] == best_v[rm][1] && out_r0 < best_i[rm][1])) {
            best_v[rm][1] = acc[rn][rm][1]; best_i[rm][1] = out_r0;
          }
        }
        if (out_r1 < N) {
          if (acc[rn][rm][2] > best_v[rm][0] || (acc[rn][rm][2] == best_v[rm][0] && out_r1 < best_i[rm][0])) {
            best_v[rm][0] = acc[rn][rm][2]; best_i[rm][0] = out_r1;
          }
          if (acc[rn][rm][3] > best_v[rm][1] || (acc[rn][rm][3] == best_v[rm][1] && out_r1 < best_i[rm][1])) {
            best_v[rm][1] = acc[rn][rm][3]; best_i[rm][1] = out_r1;
          }
        }
      }
    }
    __syncthreads();
  }

  float* red_v = reinterpret_cast<float*>(raw_lm64_smem);
  int32_t* red_i = reinterpret_cast<int32_t*>(red_v + 4 * 64);
#pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
    float v0 = best_v[rm][0], v1 = best_v[rm][1];
    int32_t i0 = best_i[rm][0], i1 = best_i[rm][1];
#pragma unroll
    for (int mask = 4; mask <= 16; mask <<= 1) {
      const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
      const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, mask);
      if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
      const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
      const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, mask);
      if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
    }
    if (g_id == 0) {
      const int c0 = tok_w0 + 8 * rm + 2 * t_id;
      red_v[wn * 64 + c0] = v0;     red_i[wn * 64 + c0] = i0;
      red_v[wn * 64 + c0 + 1] = v1; red_i[wn * 64 + c0 + 1] = i1;
    }
  }
  __syncthreads();
  if (tid < 64) {
    const int tok = m_cta + tid;
    if (tok < M) {
      float bv = red_v[tid];
      int32_t bi_idx = red_i[tid];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        const float ov = red_v[w * 64 + tid];
        const int32_t oi = red_i[w * 64 + tid];
        if (ov > bv || (ov == bv && oi < bi_idx)) { bv = ov; bi_idx = oi; }
      }
      const size_t out_off = static_cast<size_t>(tok) * static_cast<size_t>(num_chunks) + chunk;
      part_val[out_off] = bv;
      part_idx[out_off] = bi_idx;
    }
  }
#else
  (void)weight_sp; (void)N; (void)K; (void)xq; (void)M; (void)num_chunks; (void)part_val; (void)part_idx;
#endif
}

// ---- Tier 2-SP8: Native Coalesced `FITQ-SP8` 8-Row/Warp Zero-Weight-SMEM `dp4a.u32.s32` GEMV (`M = 1..8`, `N % 8 == 0`) ----
template <int FTYPE, int MAX_M>
__global__ void __launch_bounds__(128, (MAX_M == 1) ? 6 : 4) k_fitq_sp8_dp4a_gemv_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kDepth = (FTYPE == vx::quant::fitq::kFITQ_T5) ? 2 : 3;

  __shared__ FitqAct128 sm_x[(MAX_M > 1) ? MAX_M : 1][4];
  __shared__ int sm_is_last;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;   // 0..3
  const int sub = lane & 7;   // 0..7

  const int tile = static_cast<int>(blockIdx.x);
  const int rg = tile * 4 + warp;
  const int row0 = rg * 8;
  const bool warp_valid = (row0 < N);
  const int nb = K >> 7;
  const int s = static_cast<int>(blockIdx.y);
  const int b_start = (s * nb) / S;
  const int b_end = ((s + 1) * nb) / S;

  const int max_rg = max(0, (N >> 3) - 1);
  const uint8_t* rg_base = weight_sp + static_cast<size_t>(min(rg, max_rg)) * nb * kTileBytes;

  if constexpr (MAX_M == 1) {
    float acc_lo = 0.0f, acc_hi = 0.0f;
    if (warp_valid && b_start < b_end) {
      fitq_sp::FitqSp8Raw<FTYPE> rb[kDepth];
#pragma unroll
      for (int k = 0; k < kDepth; ++k) {
        if (b_start + k < b_end) fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b_start + k, lane, rb[k]);
      }
      auto consume1 = [&](int b, const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
        float sc_lo = 0.0f, sc_hi = 0.0f;
        uint32_t q_lo[4], q_hi[4];
        fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
        const int4 xq4 = __ldg(reinterpret_cast<const int4*>(xq[b].qs) + sub);
        int32_t ilo = dp4a_u8s8(q_lo[0], xq4.x, 0);
        ilo = dp4a_u8s8(q_lo[1], xq4.y, ilo);
        ilo = dp4a_u8s8(q_lo[2], xq4.z, ilo);
        ilo = dp4a_u8s8(q_lo[3], xq4.w, ilo);
        int32_t ihi = dp4a_u8s8(q_hi[0], xq4.x, 0);
        ihi = dp4a_u8s8(q_hi[1], xq4.y, ihi);
        ihi = dp4a_u8s8(q_hi[2], xq4.z, ihi);
        ihi = dp4a_u8s8(q_hi[3], xq4.w, ihi);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 1);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 2);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 4);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 1);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 2);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 4);
        if (sub == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&xq[b].scale));
          acc_lo += __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(ilo)) * (sc_lo * ss.x);
          acc_hi += __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(ihi)) * (sc_hi * ss.x);
        }
      };
      for (int b0 = b_start; b0 < b_end; b0 += kDepth) {
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
          const int b = b0 + k;
          if (b < b_end) {
            consume1(b, rb[k]);
            if (b + kDepth < b_end) {
              fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b + kDepth, lane, rb[k]);
            }
          }
        }
      }
    }
    if (S <= 1) {
      if (warp_valid && sub == 0) {
        if (row0 + bi < N) {
          float* dst = out_segs.ptr(0, row0 + bi);
          *dst = accumulate ? (*dst + acc_lo) : acc_lo;
        }
        if (row0 + 4 + bi < N) {
          float* dst = out_segs.ptr(0, row0 + 4 + bi);
          *dst = accumulate ? (*dst + acc_hi) : acc_hi;
        }
      }
      return;
    }
    if (warp_valid && sub == 0) {
      if (row0 + bi < N) split_ws[static_cast<size_t>(s) * N + (row0 + bi)] = acc_lo;
      if (row0 + 4 + bi < N) split_ws[static_cast<size_t>(s) * N + (row0 + 4 + bi)] = acc_hi;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      const int tile_rows = min(32, N - tile * 32);
      if (tid < tile_rows) {
        const int g_row = tile * 32 + tid;
        float sum = 0.0f;
        for (int ks = 0; ks < S; ++ks) sum += ld_cg_f32(split_ws + static_cast<size_t>(ks) * N + g_row);
        float* dst = out_segs.ptr(0, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  } else {
    float acc_lo[MAX_M], acc_hi[MAX_M];
#pragma unroll
    for (int t = 0; t < MAX_M; ++t) { acc_lo[t] = 0.0f; acc_hi[t] = 0.0f; }

    for (int b0 = b_start; b0 < b_end; b0 += 4) {
      const int rem = min(4, b_end - b0);
      const int n_u4 = M * rem * 9;
      for (int idx = tid; idx < n_u4; idx += 128) {
        const int s_idx = idx / 9;
        const int u4_off = idx - s_idx * 9;
        const int t = s_idx / rem;
        const int bj = s_idx - t * rem;
        reinterpret_cast<uint4*>(&sm_x[t][bj])[u4_off] =
            __ldg(reinterpret_cast<const uint4*>(xq + static_cast<size_t>(t) * nb + b0 + bj) + u4_off);
      }
      __syncthreads();

      if (warp_valid) {
        for (int bj = 0; bj < rem; ++bj) {
          fitq_sp::FitqSp8Raw<FTYPE> raw;
          fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b0 + bj, lane, raw);
          float sc_lo = 0.0f, sc_hi = 0.0f;
          uint32_t q_lo[4], q_hi[4];
          fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
#pragma unroll
          for (int t = 0; t < MAX_M; ++t) {
            if (t < M) {
              const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bj].qs)[sub];
              int32_t ilo = dp4a_u8s8(q_lo[0], xq4.x, 0);
              ilo = dp4a_u8s8(q_lo[1], xq4.y, ilo);
              ilo = dp4a_u8s8(q_lo[2], xq4.z, ilo);
              ilo = dp4a_u8s8(q_lo[3], xq4.w, ilo);
              int32_t ihi = dp4a_u8s8(q_hi[0], xq4.x, 0);
              ihi = dp4a_u8s8(q_hi[1], xq4.y, ihi);
              ihi = dp4a_u8s8(q_hi[2], xq4.z, ihi);
              ihi = dp4a_u8s8(q_hi[3], xq4.w, ihi);
              ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 1);
              ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 2);
              ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 4);
              ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 1);
              ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 2);
              ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 4);
              if (sub == 0) {
                const float x_sc = sm_x[t][bj].scale;
                const float x_sm = sm_x[t][bj].sum_a;
                acc_lo[t] += __fmaf_rn(-Tr::kCentre, x_sm, static_cast<float>(ilo)) * (sc_lo * x_sc);
                acc_hi[t] += __fmaf_rn(-Tr::kCentre, x_sm, static_cast<float>(ihi)) * (sc_hi * x_sc);
              }
            }
          }
        }
      }
      __syncthreads();
    }

    if (S <= 1) {
      if (warp_valid && sub == 0) {
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
          if (t < M) {
            if (row0 + bi < N) {
              float* dst = out_segs.ptr(t, row0 + bi);
              *dst = accumulate ? (*dst + acc_lo[t]) : acc_lo[t];
            }
            if (row0 + 4 + bi < N) {
              float* dst = out_segs.ptr(t, row0 + 4 + bi);
              *dst = accumulate ? (*dst + acc_hi[t]) : acc_hi[t];
            }
          }
        }
      }
      return;
    }

    if (warp_valid && sub == 0) {
#pragma unroll
      for (int t = 0; t < MAX_M; ++t) {
        if (t < M) {
          if (row0 + bi < N) split_ws[(static_cast<size_t>(s) * MAX_M + t) * N + (row0 + bi)] = acc_lo[t];
          if (row0 + 4 + bi < N) split_ws[(static_cast<size_t>(s) * MAX_M + t) * N + (row0 + 4 + bi)] = acc_hi[t];
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      const int tile_rows = min(32, N - tile * 32);
      const int total_cells = M * tile_rows;
      for (int e = tid; e < total_cells; e += 128) {
        const int t = e / tile_rows;
        const int r_loc = e - t * tile_rows;
        const int g_row = tile * 32 + r_loc;
        float sum = 0.0f;
        for (int ks = 0; ks < S; ++ks) {
          sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * MAX_M + t) * N + g_row);
        }
        float* dst = out_segs.ptr(t, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

// ---- Tier 1b: Ampere sm_86 / sm_80 INT8 IMMA Tensor Core Direct FITQ-128 GEMM (`mma.m16n8k32.u8.s8`) ----
template <int FTYPE, int MTILE>
struct alignas(16) ImmaDenseSmem {
  static constexpr int BB = vx::quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int W_STRIDE = fitq_w_stride_u32<BB>();
  uint32_t w[2][4][16][W_STRIDE];
  uint32_t q[4][128];
  int32_t x_qs[2][MTILE][32];
  float x_sc[2][MTILE];
  float x_sum[2][MTILE];
  uint8_t lead[2][4][16];
};

template <int FTYPE, int MTILE>
__global__ void __launch_bounds__(128, (MTILE <= 64) ? 2 : 1) k_fitq_imma_gemm_sm86(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate, bool is_sp) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kMTiles8 = MTILE / 8;
  extern __shared__ __align__(16) uint8_t raw_smem[];
  auto& sm = *reinterpret_cast<ImmaDenseSmem<FTYPE, MTILE>*>(raw_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int sub_r = lane >> 4;
  const int wi = lane & 15;
  const int dec_row = lane & 15;
  const int dec_hi = lane >> 4;

  const int row_cta = static_cast<int>(blockIdx.x) * 64;
  const int row_base = row_cta + warp * 16;
  const int m_cta = static_cast<int>(blockIdx.y) * MTILE;
  const int nb = K >> 7;

  auto stage_w = [&](int blk, int buf) {
    if (is_sp) {
#pragma unroll
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const int g_row = row_base + r_loc;
        if (wi == 0) sm.lead[buf][warp][r_loc] = 2u;  // odd = true, offset = 0 words
        for (int ws = wi; ws < ImmaDenseSmem<FTYPE, MTILE>::W_STRIDE; ws += 16) {
          sm.w[buf][warp][r_loc][ws] =
              (g_row < N) ? fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight, N, nb, g_row, blk, ws) : 0u;
        }
      }
    } else {
#pragma unroll
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const int g_row = row_base + r_loc;
        const uint8_t* src = weight + static_cast<size_t>(g_row) * rb + static_cast<size_t>(blk) * BB;
        stage_fitq_blk_async_16B<BB>(src, wi, sm.w[buf][warp][r_loc], &sm.lead[buf][warp][r_loc], g_row < N);
      }
    }
  };

  auto stage_x = [&](int blk, int buf) {
    for (int idx = tid; idx < MTILE * 8; idx += 128) {
      const int r = idx >> 3;
      const int l8 = idx & 7;
      const int sw_l8 = l8 ^ (r & 7);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[buf][r]) + sw_l8,
                                 reinterpret_cast<const uint4*>(ax->qs) + l8);
        if (l8 == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
          sm.x_sc[buf][r] = ss.x;
          sm.x_sum[buf][r] = ss.y;
        }
      } else {
        reinterpret_cast<uint4*>(sm.x_qs[buf][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
        if (l8 == 0) {
          sm.x_sc[buf][r] = 0.0f;
          sm.x_sum[buf][r] = 0.0f;
        }
      }
    }
  };

  stage_w(0, 0);
  stage_x(0, 0);
  vx::gpu::cp_async_commit();
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  float acc[kMTiles8][4];
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
  }

  for (int b = 0; b < nb; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < nb) {
      stage_w(b + 1, nxt);
      stage_x(b + 1, nxt);
      vx::gpu::cp_async_commit();
    }

    if (row_base < N) {
      const uint8_t ld_dec = sm.lead[cur][warp][dec_row];
      const uint32_t* w_dec = sm.w[cur][warp][dec_row] + (ld_dec >> 2);
      const bool odd_dec = (ld_dec & 2u) != 0;
      int32_t id[kMTiles8][4];
#pragma unroll
      for (int mt = 0; mt < kMTiles8; ++mt) {
        id[mt][0] = 0; id[mt][1] = 0; id[mt][2] = 0; id[mt][3] = 0;
      }

#pragma unroll
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd_dec, 2 * s32 + dec_hi, q);
        reinterpret_cast<uint4*>(sm.q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
        __syncwarp();
        const uint32_t a0 = sm.q[warp][lane];
        const uint32_t a1 = sm.q[warp][32 + lane];
        const uint32_t a2 = sm.q[warp][64 + lane];
        const uint32_t a3 = sm.q[warp][96 + lane];
        __syncwarp();
        const int k0 = 8 * s32 + t_id;
        const int k1 = k0 + 4;
        const int sw_k = (g_id & 7) << 2;
        const int k0_sw = k0 ^ sw_k;
        const int k1_sw = k1 ^ sw_k;
#pragma unroll
        for (int mt = 0; mt < kMTiles8; ++mt) {
          const int col_g = 8 * mt + g_id;
          const int32_t b0 = sm.x_qs[cur][col_g][k0_sw];
          const int32_t b1 = sm.x_qs[cur][col_g][k1_sw];
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[mt][0], id[mt][1], id[mt][2], id[mt][3], a0, a1, a2, a3, b0, b1);
        }
      }

      const uint8_t ld_lo = sm.lead[cur][warp][g_id];
      const uint8_t ld_hi = sm.lead[cur][warp][g_id + 8];
      const float sc_lo = smem_fitq_d(sm.w[cur][warp][g_id] + (ld_lo >> 2), (ld_lo & 2u) != 0);
      const float sc_hi = smem_fitq_d(sm.w[cur][warp][g_id + 8] + (ld_hi >> 2), (ld_hi & 2u) != 0);
#pragma unroll
      for (int mt = 0; mt < kMTiles8; ++mt) {
        const int c0 = 8 * mt + 2 * t_id;
        const int c1 = c0 + 1;
        const float as0 = sm.x_sc[cur][c0];
        const float am0 = sm.x_sum[cur][c0];
        const float as1 = sm.x_sc[cur][c1];
        const float am1 = sm.x_sum[cur][c1];
        acc[mt][0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[mt][0])) * (sc_lo * as0);
        acc[mt][1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[mt][1])) * (sc_lo * as1);
        acc[mt][2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[mt][2])) * (sc_hi * as0);
        acc[mt][3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[mt][3])) * (sc_hi * as1);
      }
    }

    if (b + 1 < nb) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  const int out_r0 = row_base + g_id;
  const int out_r1 = row_base + g_id + 8;
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    const int tok0 = m_cta + 8 * mt + 2 * t_id;
    const int tok1 = tok0 + 1;
    if (tok0 < M) {
      if (out_r0 < N) {
        float* p = out_segs.ptr(tok0, out_r0);
        *p = accumulate ? (*p + acc[mt][0]) : acc[mt][0];
      }
      if (out_r1 < N) {
        float* p = out_segs.ptr(tok0, out_r1);
        *p = accumulate ? (*p + acc[mt][2]) : acc[mt][2];
      }
    }
    if (tok1 < M) {
      if (out_r0 < N) {
        float* p = out_segs.ptr(tok1, out_r0);
        *p = accumulate ? (*p + acc[mt][1]) : acc[mt][1];
      }
      if (out_r1 < N) {
        float* p = out_segs.ptr(tok1, out_r1);
        *p = accumulate ? (*p + acc[mt][3]) : acc[mt][3];
      }
    }
  }
}

// ---- Tier 2: High-Bandwidth 4-Block Multi-Row M=1..16 `dp4a.u32.s32` FITQ-128 GEMV (supports `FITQ-SP` Zero-SMEM!) ----
template <int FTYPE, int MAX_M>
__global__ void __launch_bounds__(256, (MAX_M == 1) ? 4 : 3) k_fitq_dp4a_gemv_sm86(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate, bool is_sp) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kWordsPerSpBlk = (BB + 2) / 4;  // `odd = true` (`lead = 2`) exact u32 words per block (`BB` is always 2 mod 4!)
  static constexpr int kSmWordsPerWarp = BB + 8;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];
  __shared__ FitqAct128 sm_x[(MAX_M > 1) ? MAX_M : 1][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = (row < N);

  const int nb = K >> 7;
  const uint8_t* w_row = valid ? (weight + static_cast<size_t>(row) * rb) : weight;

  auto stage_sp4_warp = [&](int b0, int rem) {
    const int tot_w = rem * kWordsPerSpBlk;
    for (int idx = lane; idx < tot_w; idx += 32) {
      const int bj = idx / kWordsPerSpBlk;
      const int wi = idx - bj * kWordsPerSpBlk;
      sm_w[warp][idx] = fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight, N, nb, row, b0 + bj, wi);
    }
    if (tot_w < kSmWordsPerWarp && lane == 0) sm_w[warp][tot_w] = 0u;
  };

  if constexpr (MAX_M == 1) {
    if (!valid) return;
    float acc0 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int rem = min(4, nb - b0);
      int lead = 2;
      if (is_sp) {
        stage_sp4_warp(b0, rem);
      } else {
        lead = stage_fitq_bytes_warp(w_row + static_cast<size_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
      }
      __syncwarp();

      int32_t isum = 0;
      float d_val = 0.0f;
      if (bi < rem) {
        const uint32_t* w_dec = is_sp ? (sm_w[warp] + bi * kWordsPerSpBlk) : (sm_w[warp] + ((lead + bi * BB) >> 2));
        const bool odd = is_sp ? true : (((lead + bi * BB) & 2) != 0);
        d_val = smem_fitq_d(w_dec, odd);
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);
        const FitqAct128* ax = xq + (b0 + bi);
        const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
        isum = dp4a_u8s8(q[0], xq4.x, isum);
        isum = dp4a_u8s8(q[1], xq4.y, isum);
        isum = dp4a_u8s8(q[2], xq4.z, isum);
        isum = dp4a_u8s8(q[3], xq4.w, isum);
      }
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
      float v = 0.0f;
      if (bi < rem && sub == 0) {
        const float2 ss = __ldg(reinterpret_cast<const float2*>(&xq[b0 + bi].scale));
        v = __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(isum)) * (d_val * ss.x);
      }
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc0 += v;
      __syncwarp();
    }
    if (lane == 0) {
      float* dst = out_segs.ptr(0, row);
      *dst = accumulate ? (*dst + acc0) : acc0;
    }
  } else {
    float acc[MAX_M];
#pragma unroll
    for (int t = 0; t < MAX_M; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int rem = min(4, nb - b0);
      const int n_u4 = M * rem * 9;
      if (rem == 4) {
        for (int idx = tid; idx < n_u4; idx += 256) {
          const int s_idx = idx / 9;
          const int u4_off = idx - s_idx * 9;
          const int t = s_idx >> 2;
          const int bj = s_idx & 3;
          reinterpret_cast<uint4*>(&sm_x[t][bj])[u4_off] =
              __ldg(reinterpret_cast<const uint4*>(xq + static_cast<size_t>(t) * nb + b0 + bj) + u4_off);
        }
      } else {
        for (int idx = tid; idx < n_u4; idx += 256) {
          const int s_idx = idx / 9;
          const int u4_off = idx - s_idx * 9;
          const int t = s_idx / rem;
          const int bj = s_idx - t * rem;
          reinterpret_cast<uint4*>(&sm_x[t][bj])[u4_off] =
              __ldg(reinterpret_cast<const uint4*>(xq + static_cast<size_t>(t) * nb + b0 + bj) + u4_off);
        }
      }
      __syncthreads();

      if (valid) {
        float d_val = 0.0f;
        uint32_t q[4] = {0u, 0u, 0u, 0u};
        int lead = 2;
        if (is_sp) {
          stage_sp4_warp(b0, rem);
        } else {
          lead = stage_fitq_bytes_warp(w_row + static_cast<size_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
        }
        __syncwarp();
        if (bi < rem) {
          const uint32_t* w_dec = is_sp ? (sm_w[warp] + bi * kWordsPerSpBlk) : (sm_w[warp] + ((lead + bi * BB) >> 2));
          const bool odd = is_sp ? true : (((lead + bi * BB) & 2) != 0);
          d_val = smem_fitq_d(w_dec, odd);
          decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);
        }

#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
          if (t < M) {
            int32_t isum = 0;
            if (bi < rem) {
              const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bi].qs)[sub];
              isum = dp4a_u8s8(q[0], xq4.x, isum);
              isum = dp4a_u8s8(q[1], xq4.y, isum);
              isum = dp4a_u8s8(q[2], xq4.z, isum);
              isum = dp4a_u8s8(q[3], xq4.w, isum);
            }
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
              v = __fmaf_rn(-Tr::kCentre, sm_x[t][bi].sum_a, static_cast<float>(isum)) * (d_val * sm_x[t][bi].scale);
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc[t] += v;
          }
        }
      }
      __syncthreads();
    }

    if (valid && lane == 0) {
#pragma unroll
      for (int t = 0; t < MAX_M; ++t) {
        if (t < M) {
          float* dst = out_segs.ptr(t, row);
          *dst = accumulate ? (*dst + acc[t]) : acc[t];
        }
      }
    }
  }
}

// ---- Tier 3: Exact FP32 Rotated FITQ-128 GEMV (supports both FITQ-SP8 and row-major) ----
template <int FTYPE>
__global__ void __launch_bounds__(256, 4) k_fitq_exact_fp32_gemv(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const float* __restrict__ x_rot, const float* __restrict__ x_sum, int M,
    OutSeg4 out_segs, bool accumulate, bool is_sp) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  (void)x_sum;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  const int nb = K >> 7;
  const uint8_t* w_row = weight + static_cast<size_t>(row) * rb;
  for (int m0 = 0; m0 < M; m0 += 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
      float d = 0.0f;
      uint32_t w[Tr::kW128];
      if (is_sp) {
        d = vx::quant::fitq::f16_to_f32(
            static_cast<uint16_t>(fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight, N, nb, row, b, 0) >> 16));
#pragma unroll
        for (int i = 0; i < Tr::kW128; ++i) {
          w[i] = fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight, N, nb, row, b, i + 1);
        }
      } else {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * Tr::kBlockBytes;
        d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
#pragma unroll
        for (int i = 0; i < Tr::kW128; ++i) w[i] = vx::quant::fitq::rd_u32_le(blk + 2 + 4 * i);
      }
      const uint32_t q = Tr::decode_step(w, lane);
      const float q0 = static_cast<float>(q & 0xFFu) - Tr::kCentre;
      const float q1 = static_cast<float>((q >> 8) & 0xFFu) - Tr::kCentre;
      const float q2 = static_cast<float>((q >> 16) & 0xFFu) - Tr::kCentre;
      const float q3 = static_cast<float>((q >> 24) & 0xFFu) - Tr::kCentre;

#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(x_rot + (static_cast<size_t>(m0 + r) * nb + b) * 128) + lane);
          float p = q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) p += __shfl_xor_sync(0xFFFFFFFFu, p, mask);
          if (lane == 0) acc[r] += d * p;
        }
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          float* dst = out_segs.ptr(m0 + r, row);
          *dst = accumulate ? (*dst + acc[r]) : acc[r];
        }
      }
    }
  }
}

// ---- Generic Non-FITQ GPU Helpers & Kernels (F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL, Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS) ----
__device__ __forceinline__ int8_t iq4nl_val_dev(uint32_t idx) {
  static constexpr int8_t kIq4Nl[16] = {
      -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  return kIq4Nl[idx & 15u];
}

__device__ __forceinline__ void scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d_out, uint8_t& m_out) {
  if (j < 4) {
    d_out = static_cast<uint8_t>(q[j] & 63u);
    m_out = static_cast<uint8_t>(q[j + 4] & 63u);
  } else {
    d_out = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m_out = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

__device__ __forceinline__ int unpack_q3k_sc_dev(const uint8_t* sc, int is) {
  if (is < 4) return static_cast<int>((sc[is] & 0x0Fu) | (((sc[is + 8] >> 0) & 3u) << 4));
  if (is < 8) return static_cast<int>((sc[is] & 0x0Fu) | (((sc[is + 4] >> 2) & 3u) << 4));
  if (is < 12) return static_cast<int>((sc[is - 8] >> 4) | (((sc[is + 0] >> 4) & 3u) << 4));
  return static_cast<int>((sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3u) << 4));
}

__host__ __device__ __forceinline__ constexpr size_t ggml_blk32_bytes(uint32_t type) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::Q4_0): return 18u;
    case static_cast<uint32_t>(vx::GgmlType::Q4_1): return 20u;
    case static_cast<uint32_t>(vx::GgmlType::Q5_0): return 22u;
    case static_cast<uint32_t>(vx::GgmlType::Q5_1): return 24u;
    case static_cast<uint32_t>(vx::GgmlType::Q8_0): return 34u;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_NL): return 18u;
    default: return 0u;
  }
}

__host__ __device__ __forceinline__ constexpr size_t ggml_blk256_bytes(uint32_t type) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::Q2_K): return 84u;
    case static_cast<uint32_t>(vx::GgmlType::Q3_K): return 110u;
    case static_cast<uint32_t>(vx::GgmlType::Q4_K): return 144u;
    case static_cast<uint32_t>(vx::GgmlType::Q5_K): return 176u;
    case static_cast<uint32_t>(vx::GgmlType::Q6_K): return 210u;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_XS): return 136u;
    default: return 0u;
  }
}

__device__ __forceinline__ float decode_ggml_blk32_lane(uint32_t type, const uint8_t* blk, int lane) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::Q8_0): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
      return static_cast<float>(q) * d;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q4_0): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const uint8_t byte = blk[2 + (lane & 15)];
      const int q = static_cast<int>((lane < 16) ? (byte & 0x0Fu) : (byte >> 4)) - 8;
      return static_cast<float>(q) * d;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q4_1): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const float m = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 2));
      const uint8_t byte = blk[4 + (lane & 15)];
      const uint32_t q = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
      return static_cast<float>(q) * d + m;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q5_0): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const uint32_t qh = vx::quant::fitq::rd_u32_le(blk + 2);
      const uint8_t byte = blk[6 + (lane & 15)];
      const uint32_t lo = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
      const uint32_t hi = ((qh >> lane) & 1u) << 4;
      return static_cast<float>(static_cast<int>(lo | hi) - 16) * d;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q5_1): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const float m = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 2));
      const uint32_t qh = vx::quant::fitq::rd_u32_le(blk + 4);
      const uint8_t byte = blk[8 + (lane & 15)];
      const uint32_t lo = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
      const uint32_t hi = ((qh >> lane) & 1u) << 4;
      return static_cast<float>(lo | hi) * d + m;
    }
    case static_cast<uint32_t>(vx::GgmlType::IQ4_NL): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const uint8_t byte = blk[2 + (lane & 15)];
      const uint32_t idx = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
      return d * static_cast<float>(iq4nl_val_dev(idx));
    }
    default:
      return 0.0f;
  }
}

// Decodes all 8 elements `e = sub * 32 + lane` (`sub = 0..7`) of a 256-element K-quant / IQ4_XS super-block.
__device__ __forceinline__ void decode_ggml_blk256_lane(uint32_t type, const uint8_t* blk, int lane, float (&w)[8]) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::Q2_K): {
      const uint8_t* sc = blk;
      const uint8_t* qs = blk + 16;
      const float dall = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 80));
      const float dmin = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 82));
      const uint8_t q0 = qs[lane];
      const uint8_t q1 = qs[32 + lane];
      const int lhi = lane >> 4;
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) {
        const uint8_t qb = (sub < 4) ? q0 : q1;
        const uint32_t qv = (qb >> (2 * (sub & 3))) & 3u;
        const uint8_t s = sc[(sub << 1) + lhi];
        w[sub] = dall * static_cast<float>(s & 0x0Fu) * static_cast<float>(qv) -
                 dmin * static_cast<float>(s >> 4);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q3_K): {
      const uint8_t* hm = blk;
      const uint8_t* qs = blk + 32;
      const uint8_t* sc = blk + 96;
      const float dall = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 108));
      const uint8_t hmb = hm[lane];
      const uint8_t q0 = qs[lane];
      const uint8_t q1 = qs[32 + lane];
      const int lhi = lane >> 4;
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) {
        const uint8_t qb = (sub < 4) ? q0 : q1;
        const int qv = static_cast<int>((qb >> (2 * (sub & 3))) & 3u) - ((hmb & (1u << sub)) ? 0 : 4);
        const int is = (sub << 1) + lhi;
        const float dl = dall * static_cast<float>(unpack_q3k_sc_dev(sc, is) - 32);
        w[sub] = dl * static_cast<float>(qv);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q4_K): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const float mn = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 2));
      const uint8_t* sc = blk + 4;
      const uint8_t* qs = blk + 16;
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
        scale_min_k4_dev(2 * ch + 0, sc, s0, m0);
        scale_min_k4_dev(2 * ch + 1, sc, s1, m1);
        const uint8_t qb = qs[ch * 32 + lane];
        w[2 * ch + 0] = (d * static_cast<float>(s0)) * static_cast<float>(qb & 0x0Fu) - mn * static_cast<float>(m0);
        w[2 * ch + 1] = (d * static_cast<float>(s1)) * static_cast<float>(qb >> 4) - mn * static_cast<float>(m1);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q5_K): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const float mn = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 2));
      const uint8_t* sc = blk + 4;
      const uint8_t qhb = blk[16 + lane];
      const uint8_t* ql = blk + 48;
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
        scale_min_k4_dev(2 * ch + 0, sc, s0, m0);
        scale_min_k4_dev(2 * ch + 1, sc, s1, m1);
        const uint8_t qb = ql[ch * 32 + lane];
        const int q0 = static_cast<int>(qb & 0x0Fu) + ((qhb & (1u << (2 * ch + 0))) ? 16 : 0);
        const int q1 = static_cast<int>(qb >> 4) + ((qhb & (1u << (2 * ch + 1))) ? 16 : 0);
        w[2 * ch + 0] = (d * static_cast<float>(s0)) * static_cast<float>(q0) - mn * static_cast<float>(m0);
        w[2 * ch + 1] = (d * static_cast<float>(s1)) * static_cast<float>(q1) - mn * static_cast<float>(m1);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q6_K): {
      const uint8_t* ql = blk;
      const uint8_t* qh = blk + 128;
      const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 208));
      const int is = lane >> 4;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint8_t ql0 = ql[half * 64 + lane];
        const uint8_t ql1 = ql[half * 64 + 32 + lane];
        const uint8_t qhb = qh[half * 32 + lane];
        const int8_t* sch = sc + half * 8;
        const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4) | (((qhb >> 4) & 3u) << 4)) - 32;
        const int q4 = static_cast<int>((ql1 >> 4) | (((qhb >> 6) & 3u) << 4)) - 32;
        w[half * 4 + 0] = d * static_cast<float>(sch[is + 0]) * static_cast<float>(q1);
        w[half * 4 + 1] = d * static_cast<float>(sch[is + 2]) * static_cast<float>(q2);
        w[half * 4 + 2] = d * static_cast<float>(sch[is + 4]) * static_cast<float>(q3);
        w[half * 4 + 3] = d * static_cast<float>(sch[is + 6]) * static_cast<float>(q4);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::IQ4_XS): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const uint16_t sh = vx::quant::fitq::rd_u16_le(blk + 2);
      const uint8_t* sl = blk + 4;
      const uint8_t* qs = blk + 8;
      const int j = lane & 15;
      const bool hi = (lane >= 16);
#pragma unroll
      for (int ib = 0; ib < 8; ++ib) {
        const int ls = static_cast<int>(((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                        (((sh >> (2 * ib)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t qb = qs[ib * 16 + j];
        const uint32_t idx = hi ? (qb >> 4) : (qb & 0x0Fu);
        w[ib] = dl * static_cast<float>(iq4nl_val_dev(idx));
      }
      return;
    }
    default:
#pragma unroll
      for (int i = 0; i < 8; ++i) w[i] = 0.0f;
      return;
  }
}

__device__ __forceinline__ __half clamp_f32_to_f16_dev(float v) {
  const float c = isfinite(v) ? fminf(65504.0f, fmaxf(-65504.0f, v)) : 0.0f;
  return __float2half_rn(c);
}

static __global__ void __launch_bounds__(256, 4) k_cast_f32_to_f16(
    const float* __restrict__ x, int ldx, int M, int K, __half* __restrict__ dst) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = idx / static_cast<size_t>(K);
    const size_t k = idx - m * static_cast<size_t>(K);
    dst[idx] = clamp_f32_to_f16_dev(x[m * static_cast<size_t>(ldx) + k]);
  }
}

template <uint32_t GTYPE>
static __global__ void __launch_bounds__(256, 4) k_dequant_generic_strip_f16(
    const uint8_t* __restrict__ weight, size_t rb, int n_rows, int K,
    __half* __restrict__ dst_f16) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr size_t bb32 = ggml_blk32_bytes(GTYPE);
  constexpr size_t bb256 = ggml_blk256_bytes(GTYPE);

  if constexpr (bb256 > 0u) {
    const int nb = K >> 8;
    const int total = n_rows * nb;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total; idx += static_cast<int>(gridDim.x) * 8) {
      const int r = idx / nb;
      const int b = idx - r * nb;
      const uint8_t* blk = weight + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb256;
      float w8[8];
      decode_ggml_blk256_lane(GTYPE, blk, lane, w8);
      __half* out = dst_f16 + static_cast<size_t>(r) * K + b * 256 + lane;
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) {
        out[sub * 32] = clamp_f32_to_f16_dev(w8[sub]);
      }
    }
  } else if constexpr (bb32 > 0u) {
    const int nb = K >> 5;
    const int total = n_rows * nb;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total; idx += static_cast<int>(gridDim.x) * 8) {
      const int r = idx / nb;
      const int b = idx - r * nb;
      const uint8_t* blk = weight + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb32;
      const float wf = decode_ggml_blk32_lane(GTYPE, blk, lane);
      dst_f16[static_cast<size_t>(r) * K + b * 32 + lane] = clamp_f32_to_f16_dev(wf);
    }
  } else {
    const int nb = (K + 127) >> 7;
    const int total = n_rows * nb;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total; idx += static_cast<int>(gridDim.x) * 8) {
      const int r = idx / nb;
      const int b = idx - r * nb;
      const uint8_t* w_row = weight + static_cast<size_t>(r) * rb;
      __half* out = dst_f16 + static_cast<size_t>(r) * K;
      if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F16)) {
        const __half* wh = reinterpret_cast<const __half*>(w_row);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int k = b * 128 + s * 32 + lane;
          if (k < K) out[k] = __ldg(wh + k);
        }
      } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::BF16)) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_row);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int k = b * 128 + s * 32 + lane;
          if (k < K) {
            const float wf = __uint_as_float(static_cast<uint32_t>(__ldg(wb + k)) << 16);
            out[k] = clamp_f32_to_f16_dev(wf);
          }
        }
      }
    }
  }
}

template <uint32_t GTYPE>
static __global__ void __launch_bounds__(256, 4) k_generic_typed_gemv(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const float* __restrict__ x, int ldx, int M,
    OutSeg4 out_segs, bool accumulate) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;
  const uint8_t* w_row = weight + static_cast<size_t>(row) * rb;
  constexpr size_t bb32 = ggml_blk32_bytes(GTYPE);
  constexpr size_t bb256 = ggml_blk256_bytes(GTYPE);

  if (M == 1) {
    float acc0 = 0.0f;
    if constexpr (bb256 > 0u) {
      const int nb = K >> 8;
      for (int b = 0; b < nb; ++b) {
        float w8[8];
        decode_ggml_blk256_lane(GTYPE, w_row + static_cast<size_t>(b) * bb256, lane, w8);
        const int base = b * 256 + lane;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
          acc0 = __fmaf_rn(w8[sub], __ldg(x + base + sub * 32), acc0);
        }
      }
    } else if constexpr (bb32 > 0u) {
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const float wf = decode_ggml_blk32_lane(GTYPE, w_row + static_cast<size_t>(b) * bb32, lane);
        acc0 = __fmaf_rn(wf, __ldg(x + b * 32 + lane), acc0);
      }
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F32)) {
      const float* wf_row = reinterpret_cast<const float*>(w_row);
      for (int k = lane; k < K; k += 32) acc0 = __fmaf_rn(__ldg(wf_row + k), __ldg(x + k), acc0);
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F16)) {
      const __half* wh_row = reinterpret_cast<const __half*>(w_row);
      for (int k = lane; k < K; k += 32) acc0 = __fmaf_rn(__half2float(__ldg(wh_row + k)), __ldg(x + k), acc0);
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::BF16)) {
      const uint16_t* wb_row = reinterpret_cast<const uint16_t*>(w_row);
      for (int k = lane; k < K; k += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(__ldg(wb_row + k)) << 16);
        acc0 = __fmaf_rn(wf, __ldg(x + k), acc0);
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, mask);
    if (lane == 0) {
      float* dst = out_segs.ptr(0, row);
      *dst = accumulate ? (*dst + acc0) : acc0;
    }
    return;
  }

  for (int m0 = 0; m0 < M; m0 += 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int rem_m = min(4, M - m0);
    const float* x0 = x + static_cast<size_t>(m0 + 0) * ldx;
    const float* x1 = (rem_m > 1) ? (x + static_cast<size_t>(m0 + 1) * ldx) : x0;
    const float* x2 = (rem_m > 2) ? (x + static_cast<size_t>(m0 + 2) * ldx) : x0;
    const float* x3 = (rem_m > 3) ? (x + static_cast<size_t>(m0 + 3) * ldx) : x0;

    if constexpr (bb256 > 0u) {
      const int nb = K >> 8;
      for (int b = 0; b < nb; ++b) {
        float w8[8];
        decode_ggml_blk256_lane(GTYPE, w_row + static_cast<size_t>(b) * bb256, lane, w8);
        const int base = b * 256 + lane;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
          const float wf = w8[sub];
          const int col = base + sub * 32;
          acc[0] = __fmaf_rn(wf, __ldg(x0 + col), acc[0]);
          if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + col), acc[1]);
          if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + col), acc[2]);
          if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + col), acc[3]);
        }
      }
    } else if constexpr (bb32 > 0u) {
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const float wf = decode_ggml_blk32_lane(GTYPE, w_row + static_cast<size_t>(b) * bb32, lane);
        const int col = b * 32 + lane;
        acc[0] = __fmaf_rn(wf, __ldg(x0 + col), acc[0]);
        if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + col), acc[1]);
        if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + col), acc[2]);
        if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + col), acc[3]);
      }
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F32)) {
      const float* wf_row = reinterpret_cast<const float*>(w_row);
      for (int k = lane; k < K; k += 32) {
        const float wf = __ldg(wf_row + k);
        acc[0] = __fmaf_rn(wf, __ldg(x0 + k), acc[0]);
        if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + k), acc[1]);
        if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + k), acc[2]);
        if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + k), acc[3]);
      }
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F16)) {
      const __half* wh_row = reinterpret_cast<const __half*>(w_row);
      for (int k = lane; k < K; k += 32) {
        const float wf = __half2float(__ldg(wh_row + k));
        acc[0] = __fmaf_rn(wf, __ldg(x0 + k), acc[0]);
        if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + k), acc[1]);
        if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + k), acc[2]);
        if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + k), acc[3]);
      }
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::BF16)) {
      const uint16_t* wb_row = reinterpret_cast<const uint16_t*>(w_row);
      for (int k = lane; k < K; k += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(__ldg(wb_row + k)) << 16);
        acc[0] = __fmaf_rn(wf, __ldg(x0 + k), acc[0]);
        if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + k), acc[1]);
        if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + k), acc[2]);
        if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + k), acc[3]);
      }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < rem_m) {
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], mask);
        }
        if (lane == 0) {
          float* dst = out_segs.ptr(m0 + r, row);
          *dst = accumulate ? (*dst + acc[r]) : acc[r];
        }
      }
    }
  }
}

inline void launch_dequant_generic_strip_f16(cudaStream_t stream, uint32_t type, int up_grid,
                                             const uint8_t* d_w, size_t rb, int n_rows, int K, __half* dst) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::F16):    k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::F16)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::BF16):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::BF16)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_0):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q4_0)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_1):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q4_1)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_0):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q5_0)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_1):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q5_1)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q8_0):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q8_0)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q2_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q2_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q3_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q3_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q4_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q5_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q6_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q6_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_NL): k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::IQ4_NL)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_XS): k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::IQ4_XS)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    default:
      vx::fail("launch_dequant_generic_strip_f16: unsupported GPU quant type {} ({})",
               vx::ggml_type_name(type), type);
  }
}

inline void launch_generic_typed_gemv(cudaStream_t stream, uint32_t type,
                                      const uint8_t* d_w, size_t rb, int N, int K,
                                      const float* d_x, int ldx, int M,
                                      const OutSeg4& out_segs, bool accumulate) {
  if (N <= 0 || M <= 0) return;
  const int grid = (N + 7) / 8;
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::F32):    k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::F32)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::F16):    k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::F16)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::BF16):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::BF16)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_0):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q4_0)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_1):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q4_1)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_0):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q5_0)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_1):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q5_1)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q8_0):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q8_0)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q2_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q2_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q3_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q3_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q4_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q5_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q6_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q6_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_NL): k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::IQ4_NL)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_XS): k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::IQ4_XS)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    default:
      vx::fail("launch_generic_typed_gemv: unsupported GPU linear quant type {} ({})",
               vx::ggml_type_name(type), type);
  }
}

inline uint64_t current_cuda_dev_bit() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0ull;
  return 1ull << static_cast<unsigned>(dev);
}

// ---- Host Architecture Query & Launch Wrappers ----
inline int current_device_cc() {
  static int cached[16] = {};
  int dev = 0;
  (void)cudaGetDevice(&dev);
  if (dev >= 0 && dev < 16) {
    if (cached[dev] == 0) {
      int maj = 7, minr = 0;
      if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
      if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || minr < 0) minr = 0;
      cached[dev] = maj * 10 + minr;
    }
    return cached[dev];
  }
  int maj = 7, minr = 0;
  (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  (void)cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
  return maj * 10 + minr;
}

inline int current_device_cc_major() {
  return current_device_cc() / 10;
}

inline bool device_prefers_wmma_fp16() {
  return current_device_cc() == 70;  // Volta sm_70 only (Turing sm_75 has native IMMA.8816/8832 + HMMA.1688)
}

inline void launch_quantize_fitq_act(cudaStream_t stream, const float* d_x, int ldx, int M, int K,
                                     FitqAct128* d_xq,
                                     float* d_x_rot = nullptr,
                                     float* d_x_sum = nullptr,
                                     __half* d_x_rot_f16 = nullptr,
                                     bool vtq_r64 = false,
                                     bool allow_adapair = true) {
  const int total_blks = M * (K / 128);
  const bool use_ada = allow_adapair && vtq_r64 && vx::arch::ada::device_uses_adapair_s8(-1, stream);
  if (total_blks > 0) {
    if (total_blks <= 128) {
      k_quantize_fitq_act128<<<total_blks, 32, 0, stream>>>(d_x, ldx, M, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64, use_ada);
    } else {
      const int grid = std::min(1024, (total_blks + 7) / 8);
      k_quantize_fitq_act128<<<grid, 256, 0, stream>>>(d_x, ldx, M, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64, use_ada);
    }
  }
}

// Wide 1024-thread (32-warp) Fused RMSNorm + R_128 FWHT for small-M (`M<=8`, `D>=2048`):
// Executes all 32 128-element FWHT blocks of D=4096 in ONE single parallel wave (4x fewer serial rounds)!
static __global__ void __launch_bounds__(1024, 1) k_rmsnorm_and_rot128_wide(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, int D, float eps, bool add_unit_offset,
    float* __restrict__ y_opt, int ldy,
    float* __restrict__ y_mapped_opt, int ldm,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    FitqAct128* __restrict__ xq_mapped_opt = nullptr,
    uint32_t* __restrict__ done_cnt_dev = nullptr,
    volatile uint32_t* __restrict__ ready_flag_mapped = nullptr,
    uint32_t ready_tag = 0,
    bool vtq_adapair = false) {
  __shared__ float warp_sums[32];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  float* ym = y_opt ? (y_opt + static_cast<size_t>(m) * ldy) : nullptr;
  float* mm = y_mapped_opt ? (y_mapped_opt + static_cast<size_t>(m) * ldm) : nullptr;

  float sq = 0.0f;
  const int nb = D >> 7;
  const bool vec4 = ((ldx & 3) == 0);
  if (vec4 && D == 4096) {
    // Fast path for D=4096: keep the single float4 load per thread live in registers!
    const int base = warp * 128 + lane * 4;
    const float4 xv = __ldg(reinterpret_cast<const float4*>(xm + base));
    sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = warp_sums[lane];
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_bcast = rsqrtf(tot * (1.0f / 4096.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_bcast;
    float v0, v1, v2, v3;
    if (w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(w + base));
      v0 = xv.x * (inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_rms; v1 = xv.y * inv_rms; v2 = xv.z * inv_rms; v3 = xv.w * inv_rms;
    }
    if (ym && ((ldy & 3) == 0)) *reinterpret_cast<float4*>(ym + base) = make_float4(v0, v1, v2, v3);
    else if (ym) { ym[base] = v0; ym[base + 1] = v1; ym[base + 2] = v2; ym[base + 3] = v3; }
    if (mm && ((ldm & 3) == 0)) *reinterpret_cast<float4*>(mm + base) = make_float4(v0, v1, v2, v3);
    else if (mm) { mm[base] = v0; mm[base + 1] = v1; mm[base + 2] = v2; mm[base + 3] = v3; }
    store_rot128_outputs(v0, v1, v2, v3, m, warp, 32, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, xq_mapped_opt, vtq_adapair);
  } else {
    if (vec4 && ((D & 3) == 0)) {
      const int D4 = D >> 2;
      const float4* x4 = reinterpret_cast<const float4*>(xm);
      for (int i = tid; i < D4; i += 1024) {
        const float4 v4 = __ldg(x4 + i);
        sq += v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
      }
    } else {
      for (int i = tid; i < D; i += 1024) {
        const float v = xm[i];
        sq += v * v;
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = warp_sums[lane];
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_bcast;
    for (int b = warp; b < nb; b += 32) {
      const int base = b * 128 + lane * 4;
      float v0, v1, v2, v3;
      if (vec4) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(xm + base));
        if (w) {
          const float4 wv = __ldg(reinterpret_cast<const float4*>(w + base));
          v0 = xv.x * (inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x));
          v1 = xv.y * (inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y));
          v2 = xv.z * (inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z));
          v3 = xv.w * (inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w));
        } else {
          v0 = xv.x * inv_rms; v1 = xv.y * inv_rms; v2 = xv.z * inv_rms; v3 = xv.w * inv_rms;
        }
        if (ym && ((ldy & 3) == 0)) *reinterpret_cast<float4*>(ym + base) = make_float4(v0, v1, v2, v3);
        else if (ym) { ym[base] = v0; ym[base + 1] = v1; ym[base + 2] = v2; ym[base + 3] = v3; }
        if (mm && ((ldm & 3) == 0)) *reinterpret_cast<float4*>(mm + base) = make_float4(v0, v1, v2, v3);
        else if (mm) { mm[base] = v0; mm[base + 1] = v1; mm[base + 2] = v2; mm[base + 3] = v3; }
      } else {
        float v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          float sc = inv_rms;
          if (w) { const float wi = w[base + u]; sc *= (add_unit_offset ? (1.0f + wi) : wi); }
          v[u] = xm[base + u] * sc;
          if (ym) ym[base + u] = v[u];
          if (mm) mm[base + u] = v[u];
        }
        v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
      }
      store_rot128_outputs(v0, v1, v2, v3, m, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, xq_mapped_opt, vtq_adapair);
    }
  }
  if (ready_flag_mapped != nullptr) {
    __syncthreads();
    if (tid == 0) {
      __threadfence_system();
      if (gridDim.x == 1u || done_cnt_dev == nullptr) {
        *ready_flag_mapped = ready_tag;
      } else if (atomicAdd(done_cnt_dev, 1u) == (gridDim.x - 1u)) {
        *done_cnt_dev = 0u;
        __threadfence_system();
        *ready_flag_mapped = ready_tag;
      }
    }
  }
}

inline void launch_rmsnorm_and_fitq_act(cudaStream_t stream,
                                        const float* d_x, int ldx,
                                        const float* d_w, int D, int M,
                                        float eps, bool add_unit_offset,
                                        float* d_y_opt, int ldy,
                                        float* d_y_mapped_opt, int ldm,
                                        FitqAct128* d_xq,
                                        float* d_x_rot,
                                        float* d_x_sum,
                                        __half* d_x_rot_f16,
                                        bool vtq_r64 = false,
                                        FitqAct128* d_xq_mapped_opt = nullptr,
                                        uint32_t* d_done_cnt = nullptr,
                                        volatile uint32_t* d_ready_flag_mapped = nullptr,
                                        uint32_t ready_tag = 0,
                                        bool allow_adapair = true) {
  if (M <= 0 || D <= 0) return;
  const bool use_ada = allow_adapair && vtq_r64 && vx::arch::ada::device_uses_adapair_s8(-1, stream);
  static const int rms_wide = []() {
    const char* s = std::getenv("VX_RMS_ROT_WIDE");
    return (s && s[0]) ? std::atoi(s) : 1;
  }();
  if (rms_wide != 0 && M <= 8 && D >= 2048 && ((D & 127) == 0)) {
    k_rmsnorm_and_rot128_wide<<<static_cast<unsigned>(M), 1024, 0, stream>>>(
        d_x, ldx, d_w, D, eps, add_unit_offset, d_y_opt, ldy, d_y_mapped_opt, ldm,
        d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64,
        d_xq_mapped_opt, d_done_cnt, d_ready_flag_mapped, ready_tag, use_ada);
    return;
  }
  k_rmsnorm_and_rot128<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      d_x, ldx, d_w, D, eps, add_unit_offset, d_y_opt, ldy, d_y_mapped_opt, ldm,
      d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64,
      d_xq_mapped_opt, d_done_cnt, d_ready_flag_mapped, ready_tag, use_ada);
}

inline void launch_glu_and_fitq_act(cudaStream_t stream,
                                    const float* d_gate, const float* d_up,
                                    int M, int n_slice, bool is_geglu,
                                    float* d_h_opt,
                                    FitqAct128* d_xq,
                                    float* d_x_rot,
                                    float* d_x_sum,
                                    __half* d_x_rot_f16,
                                    bool vtq_r64 = false,
                                    bool allow_adapair = true) {
  const int total_blks = M * (n_slice / 128);
  const bool use_ada = allow_adapair && vtq_r64 && vx::arch::ada::device_uses_adapair_s8(-1, stream);
  if (total_blks > 0) {
    if (total_blks <= 128) {
      k_glu_activate_and_rot128<<<total_blks, 32, 0, stream>>>(
          d_gate, d_up, M, n_slice, is_geglu, d_h_opt, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64, use_ada);
    } else {
      const int grid = std::min(1024, (total_blks + 7) / 8);
      k_glu_activate_and_rot128<<<grid, 256, 0, stream>>>(
          d_gate, d_up, M, n_slice, is_geglu, d_h_opt, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64, use_ada);
    }
  }
}

inline void launch_sigmoid_gate_and_fitq_act(cudaStream_t stream,
                                             float* d_attn_out, const float* d_gate,
                                             int M, int q_dim, bool write_attn_out,
                                             FitqAct128* d_xq,
                                             float* d_x_rot,
                                             float* d_x_sum,
                                             __half* d_x_rot_f16,
                                             bool vtq_r64 = false,
                                             int ld_gate = 0,
                                             bool allow_adapair = true) {
  const int total_blks = M * (q_dim / 128);
  const int grid = std::min(1024, (total_blks + 7) / 8);
  const bool use_ada = allow_adapair && vtq_r64 && vx::arch::ada::device_uses_adapair_s8(-1, stream);
  if (grid > 0) {
    k_sigmoid_gate_and_rot128<<<grid, 256, 0, stream>>>(
        d_attn_out, d_gate, M, q_dim, write_attn_out, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64, ld_gate, use_ada);
  }
}

inline int current_device_sms() {
  static int cached[16] = {};
  int dev = 0;
  (void)cudaGetDevice(&dev);
  if (dev >= 0 && dev < 16) {
    if (cached[dev] == 0) {
      int sms = 80;
      if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 80;
      cached[dev] = sms;
    }
    return cached[dev];
  }
  return 80;
}

template <int FTYPE, int NP>
inline void launch_fitq_sp_tc_sm70_np(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                      const __half* d_x_rot_f16, int M,
                                      const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(FitqSpTcSm70Smem<FTYPE, NP>);
  static std::atomic<int> cached_bps_dev[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
  int cached_bps = (dev < 64) ? cached_bps_dev[dev].load(std::memory_order_acquire) : 0;
  if (cached_bps == 0) {
    (void)cudaFuncSetAttribute(k_fitq_sp_tc_sm70<FTYPE, NP>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int bps = (NP == 1) ? 3 : 2;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_fitq_sp_tc_sm70<FTYPE, NP>, 256, smem_bytes) != cudaSuccess || bps <= 0) {
      bps = (NP == 1) ? 3 : 2;
    }
    cached_bps = bps;
    if (dev < 64) cached_bps_dev[dev].store(bps, std::memory_order_release);
  }
  const int sms = current_device_sms();
  const int n_tiles = (N + 63) / 64;
  const int nb = K >> 7;
  const int nb_split = (nb >= 8) ? ((nb + 7) >> 3) : ((nb + 3) >> 2);
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  // Batch-invariant Split-K (`S` depends ONLY on `(N, K)`, never on `M` or `NP` -> `M=1` vs `M=16` diff == 0.0f!):
  if (N <= VoltaSplitKScratch::kMaxRows && M <= VoltaSplitKScratch::kMaxToks && nb_split >= 2 && n_tiles < 2 * sms) {
    const auto sc = get_volta_splitk_scratch(stream);
    if (sc.d_ws && sc.d_cnt) {
      S = std::min({VoltaSplitKScratch::kMaxSplits, nb_split, std::max(1, (2 * sms + n_tiles / 2) / std::max(1, n_tiles))});
      d_ws = sc.d_ws;
      d_cnt = sc.d_cnt;
    }
  }
  // When `S == 1`, launch persistent resident grid (`min(n_tiles, bps * sms)`) to eliminate tail-wave SM idling!
  const int grid_x = (S == 1) ? std::min(n_tiles, std::max(1, cached_bps * sms)) : n_tiles;
  const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(S));
  k_fitq_sp_tc_sm70<FTYPE, NP><<<grid, 256, smem_bytes, stream>>>(
      d_w_sp, N, K, d_x_rot_f16, M, out_segs, accumulate, S, d_ws, d_cnt);
}

template <int FTYPE>
inline void launch_fitq_sp_tc_sm70_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                         const __half* d_x_rot_f16, int M,
                                         const OutSeg4& out_segs, bool accumulate) {
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int mn = std::min(16, M - m0);
    const __half* x_sub = d_x_rot_f16 + static_cast<size_t>(m0) * K;
    OutSeg4 sub_segs = out_segs;
    for (int s = 0; s < sub_segs.nseg; ++s) {
      if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
    }
    if (mn <= 8) {
      launch_fitq_sp_tc_sm70_np<FTYPE, 1>(stream, d_w_sp, N, K, x_sub, mn, sub_segs, accumulate);
    } else {
      launch_fitq_sp_tc_sm70_np<FTYPE, 2>(stream, d_w_sp, N, K, x_sub, mn, sub_segs, accumulate);
    }
  }
}

template <int FTYPE>
inline void launch_fitq_wmma_4blk_m16_sm70_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                                 const __half* d_x_rot_f16, int M,
                                                 const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(Wmma4BlkM16Smem<FTYPE>);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    (void)cudaFuncSetAttribute(k_fitq_wmma_4blk_m16_sm70<FTYPE>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_fitq_wmma_4blk_m16_sm70<FTYPE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    if (dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
  }
  const unsigned grid = static_cast<unsigned>((N + 15) / 16);
  k_fitq_wmma_4blk_m16_sm70<FTYPE><<<grid, 512, smem_bytes, stream>>>(
      d_w, rb, N, K, d_x_rot_f16, M, out_segs, accumulate);
}

template <int FTYPE, int MTILE, int NWARPS = 4>
inline void launch_fitq_wmma_sm70_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                        const __half* d_x_rot_f16, int M, float* d_y, int ldy, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(WmmaDenseSmem<FTYPE, MTILE, NWARPS>);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    (void)cudaFuncSetAttribute(k_fitq_wmma_gemm_sm70<FTYPE, MTILE, NWARPS>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_fitq_wmma_gemm_sm70<FTYPE, MTILE, NWARPS>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    if (dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
  }
  constexpr int kCtaRows = NWARPS * 16;
  const dim3 grid(static_cast<unsigned>((N + kCtaRows - 1) / kCtaRows),
                  static_cast<unsigned>((M + MTILE - 1) / MTILE));
  k_fitq_wmma_gemm_sm70<FTYPE, MTILE, NWARPS><<<grid, NWARPS * 32, smem_bytes, stream>>>(
      d_w, rb, N, K, d_x_rot_f16, M, d_y, ldy, accumulate);
}

// Per-device 2-stream double-buffered ping-pong pool overlapping `Unpack(strip i+1) || cublasGemmEx(strip i)`
// AND cross-op strip-0 prefetching (`Unpack(next_op strip 0) || FlashAttn/SwiGLU/PostNorm`) in Prefill!
struct VoltaPrefillOverlapPool {
  cudaStream_t unpack_stream = nullptr;
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_up[2] = {nullptr, nullptr};
  cudaEvent_t ev_gm[2] = {nullptr, nullptr};
  bool ready = false;
  // Cross-op prefetch state: when non-null, `buf[0]` holds strip 0 of `pf_w` and `ev_up[0]` signals completion.
  const uint8_t* pf_w = nullptr;
  void* pf_scratch = nullptr;
  int pf_rows = 0;
  int pf_K = 0;
  int pf_vtype = 0;
};

inline VoltaPrefillOverlapPool* get_volta_prefill_overlap_for_dev(int dev, bool create) {
  static std::mutex mu;
  static VoltaPrefillOverlapPool per_dev[16] = {};
  if (dev < 0 || dev >= 16) return nullptr;
  std::lock_guard<std::mutex> lk(mu);
  auto& p = per_dev[dev];
  if (!p.ready) {
    if (!create) return nullptr;
    if (cudaStreamCreateWithFlags(&p.unpack_stream, cudaStreamNonBlocking) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_start, cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_up[0], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_up[1], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_gm[0], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_gm[1], cudaEventDisableTiming) == cudaSuccess) {
      p.ready = true;
    } else {
      (void)cudaGetLastError();
      return nullptr;
    }
  }
  return &p;
}

inline VoltaPrefillOverlapPool* get_volta_prefill_overlap() {
  int dev = 0;
  (void)cudaGetDevice(&dev);
  return get_volta_prefill_overlap_for_dev(dev, /*create=*/true);
}

inline void drain_prefill_overlap_if_pending(cudaStream_t stream, void* d_scratch) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  VoltaPrefillOverlapPool* ov = get_volta_prefill_overlap_for_dev(dev, /*create=*/false);
  if (!ov || !ov->ready || ov->pf_w == nullptr) return;
  if (d_scratch == nullptr || ov->pf_scratch == d_scratch) {
    (void)cudaStreamWaitEvent(stream, ov->ev_up[0], 0);
    ov->pf_w = nullptr;
  }
}

inline void sync_prefill_overlap_stream(int dev) {
  VoltaPrefillOverlapPool* ov = get_volta_prefill_overlap_for_dev(dev, /*create=*/false);
  if (!ov || !ov->ready) return;
  (void)cudaSetDevice(dev);
  if (ov->unpack_stream) (void)cudaStreamSynchronize(ov->unpack_stream);
  ov->pf_w = nullptr;
}

template <int FTYPE>
inline void launch_fitq_wmma_prefill_sm70_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N_total, int K,
                                                const __half* d_x_rot_f16, int M,
                                                const OutSeg4& out_segs, bool accumulate,
                                                void* d_scratch, size_t scratch_bytes, bool is_sp) {
  constexpr size_t smem_bytes = sizeof(WmmaF16GemmSmem);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    (void)cudaFuncSetAttribute(k_unpack_fitq_sp_strip_f16<FTYPE>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    if (dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
  }
  const int max_rows = static_cast<int>(scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  const int half_rows = static_cast<int>((scratch_bytes / 2) / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  drain_prefill_overlap_if_pending(stream, d_scratch);
  __half* d_w_f16 = static_cast<__half*>(d_scratch);
  const int nb = K >> 7;
  const int nb4 = (nb + 3) >> 2;
  const float alpha = 0.0625f;
  const float beta = accumulate ? 1.0f : 0.0f;

  struct StripJob { int seg_start; int r0; int n_strip; float* seg_y; int seg_ldy; };
  StripJob jobs[64];
  int n_jobs = 0;
  bool can_overlap = (half_rows >= 2048);
  if (can_overlap) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      can_overlap = false;
    }
  }
  if (can_overlap) {
    for (int s = 0; s < out_segs.nseg && n_jobs < 64; ++s) {
      const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
      const int seg_rows = out_segs.end_row[s] - seg_start;
      float* seg_y = out_segs.y[s];
      const int seg_ldy = out_segs.ldy[s];
      if (!seg_y || seg_rows <= 0) continue;
      for (int r0 = 0; r0 < seg_rows && n_jobs < 64; r0 += half_rows) {
        jobs[n_jobs++] = StripJob{seg_start, r0, std::min(half_rows, seg_rows - r0), seg_y, seg_ldy};
      }
    }
  }

  VoltaPrefillOverlapPool* ov = (can_overlap && n_jobs >= 2 && n_jobs < 64) ? get_volta_prefill_overlap() : nullptr;
  if (ov) {
    __half* buf[2] = {d_w_f16, d_w_f16 + static_cast<size_t>(half_rows) * K};
    (void)cudaEventRecord(ov->ev_start, stream);
    (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_start, 0);
    for (int i = 0; i < n_jobs; ++i) {
      const auto& jb = jobs[i];
      const int pp = i & 1;
      if (i >= 2) (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_gm[pp], 0);
      const int up_grid = std::min(2048, (jb.n_strip * nb4 + 7) / 8);
      if (is_sp) {
        k_unpack_fitq_sp_strip_f16<FTYPE><<<up_grid, 256, 0, ov->unpack_stream>>>(
            d_w, N_total, jb.seg_start + jb.r0, jb.n_strip, K, buf[pp]);
      } else {
        k_unpack_fitq_strip_f16<FTYPE><<<up_grid, 256, 0, ov->unpack_stream>>>(
            d_w + static_cast<size_t>(jb.seg_start + jb.r0) * rb, rb, jb.n_strip, K, buf[pp]);
      }
      (void)cudaEventRecord(ov->ev_up[pp], ov->unpack_stream);
      (void)cudaStreamWaitEvent(stream, ov->ev_up[pp], 0);
      if (!dynamic_cublas().gemm_f16_tn_f32(stream, jb.n_strip, M, K, alpha, buf[pp], K, d_x_rot_f16, K, beta,
                                            jb.seg_y + jb.r0, jb.seg_ldy)) {
        const dim3 grid(static_cast<unsigned>((jb.n_strip + 127) / 128),
                        static_cast<unsigned>((M + 127) / 128));
        k_wmma_gemm_f16_sm70<<<grid, 256, smem_bytes, stream>>>(
            buf[pp], jb.n_strip, K, d_x_rot_f16, M, jb.seg_y + jb.r0, jb.seg_ldy, accumulate);
      }
      (void)cudaEventRecord(ov->ev_gm[pp], stream);
    }
    return;
  }

  for (int s = 0; s < out_segs.nseg; ++s) {
    const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
    const int seg_rows = out_segs.end_row[s] - seg_start;
    float* seg_y = out_segs.y[s];
    const int seg_ldy = out_segs.ldy[s];
    if (!seg_y || seg_rows <= 0) continue;

    for (int r0 = 0; r0 < seg_rows; r0 += max_rows) {
      const int n_strip = std::min(max_rows, seg_rows - r0);
      const int total_groups = n_strip * nb4;
      const int up_grid = std::min(2048, (total_groups + 7) / 8);
      if (is_sp) {
        k_unpack_fitq_sp_strip_f16<FTYPE><<<up_grid, 256, 0, stream>>>(
            d_w, N_total, seg_start + r0, n_strip, K, d_w_f16);
      } else {
        k_unpack_fitq_strip_f16<FTYPE><<<up_grid, 256, 0, stream>>>(
            d_w + static_cast<size_t>(seg_start + r0) * rb, rb, n_strip, K, d_w_f16);
      }
      if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, alpha, d_w_f16, K, d_x_rot_f16, K, beta,
                                            seg_y + r0, seg_ldy)) {
        const dim3 grid(static_cast<unsigned>((n_strip + 127) / 128),
                        static_cast<unsigned>((M + 127) / 128));
        k_wmma_gemm_f16_sm70<<<grid, 256, smem_bytes, stream>>>(
            d_w_f16, n_strip, K, d_x_rot_f16, M, seg_y + r0, seg_ldy, accumulate);
      }
    }
  }
}

template <int FTYPE, int MTILE>
inline void launch_fitq_sp8_imma_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                            const FitqAct128* d_xq, int M,
                                            const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(ImmaSp8Smem<MTILE>);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                              cap_st == cudaStreamCaptureStatusNone)) {
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma_sm86<FTYPE, MTILE>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (smem_bytes > 48 * 1024) {
        (void)cudaFuncSetAttribute(k_fitq_sp8_imma_sm86<FTYPE, MTILE>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(smem_bytes));
      }
      if (dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  const int n_tiles = (N + 63) / 64;
  const int nb = K >> 7;
  if constexpr (MTILE <= 32) {
    // Wave-aligned deterministic Split-K (eliminates 82-SM tail waves on `Down` N=5376, `Wo`, `QKV`!):
    const int sms = current_device_sms();
    int S = 1;
    float* d_ws = nullptr;
    unsigned int* d_cnt = nullptr;
    if (n_tiles <= VoltaSplitKScratch::kMaxTiles && nb >= 8 && n_tiles < 4 * sms) {
      const auto sc = get_volta_splitk_scratch(stream);
      if (sc.d_ws && sc.d_cnt) {
        const size_t per_split_elems = static_cast<size_t>(MTILE) * static_cast<size_t>(N);
        const int max_ws_s = (per_split_elems > 0) ? static_cast<int>(sc.ws_elems / per_split_elems) : 1;
        const int max_s = std::min({VoltaSplitKScratch::kMaxSplits, nb / 4, max_ws_s});
        if (max_s >= 2) {
          auto wave_eff = [&](int g) {
            const int c = n_tiles * g;
            const int waves = (c + sms - 1) / sms;
            return static_cast<double>(c) / static_cast<double>(waves * sms);
          };
          int best_s = 1;
          double best_score = wave_eff(1) * (n_tiles >= 3 * sms ? 1.0 : (n_tiles >= 2 * sms ? 0.90 : 0.68));
          for (int g = 2; g <= max_s; ++g) {
            const int c = n_tiles * g;
            const double eff = wave_eff(g);
            const double sat = (c >= 4 * sms) ? 1.08 : ((c >= 3 * sms) ? 1.05 : ((c >= 2 * sms) ? 0.98 : 0.88));
            const double score = eff * sat - 0.012 * (g - 1);
            if (score > best_score + 0.025) {
              best_score = score;
              best_s = g;
              if (c >= 4 * sms && eff >= 0.92) break;
            }
          }
          if (best_s > 1) {
            S = best_s;
            d_ws = sc.d_ws;
            d_cnt = sc.d_cnt;
          }
        }
      }
    }
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(S));
    k_fitq_sp8_imma_sm86<FTYPE, MTILE><<<grid, 128, smem_bytes, stream>>>(
        d_w_sp, N, K, d_xq, M, out_segs, accumulate, S, d_ws, d_cnt);
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>((M + MTILE - 1) / MTILE));
    k_fitq_sp8_imma_sm86<FTYPE, MTILE><<<grid, 128, smem_bytes, stream>>>(
        d_w_sp, N, K, d_xq, M, out_segs, accumulate, 1, nullptr, nullptr);
  }
}

template <int FTYPE>
inline void launch_fitq_sp8_imma_prefill_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                                    const FitqAct128* d_xq, int M,
                                                    const OutSeg4& out_segs, bool accumulate);

template <int FTYPE>
inline void launch_fitq_sp8_imma_128x64_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                                   const FitqAct128* d_xq, int M,
                                                   const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(ImmaSp8Smem128x64);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  bool attr_ready = (dev_bit != 0ull) && ((attr_mask.load(std::memory_order_acquire) & dev_bit) != 0ull);
  if (!attr_ready) {
    if (!fitq_sp_stream_is_capturing(stream)) {
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma_128x64_sm86<FTYPE, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      const bool ok_ns = (cudaFuncSetAttribute(k_fitq_sp8_imma_128x64_sm86<FTYPE, false>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem_bytes)) == cudaSuccess);
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma_128x64_sm86<FTYPE, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      const bool ok_sk = (cudaFuncSetAttribute(k_fitq_sp8_imma_128x64_sm86<FTYPE, true>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem_bytes)) == cudaSuccess);
      if (!ok_ns || !ok_sk) (void)cudaGetLastError();
      attr_ready = ok_ns && ok_sk;
      if (attr_ready && dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  if (smem_bytes > 48 * 1024 && !attr_ready) {
    // >48 KiB dynamic SMEM cannot be opted-in mid-capture: fall back to <=48 KiB (42.25 KiB) INT8 kernel!
    launch_fitq_sp8_imma_prefill_sm86_typed<FTYPE>(stream, d_w_sp, N, K, d_xq, M, out_segs, accumulate);
    return;
  }
  const int n_tiles = (N + 127) / 128;
  const int m_tiles = (M + 63) / 64;
  const int base_ctas = n_tiles * m_tiles;
  const int sms = current_device_sms();
  const int nb = K >> 7;
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  if (base_ctas > 0 && base_ctas < 2 * sms && base_ctas <= VoltaSplitKScratch::kMaxTiles && nb >= 16) {
    const auto sc = get_volta_splitk_scratch(stream);
    if (sc.d_ws && sc.d_cnt) {
      const size_t per_split_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
      const int max_ws_s = (per_split_elems > 0) ? static_cast<int>(sc.ws_elems / per_split_elems) : 1;
      const int max_s = std::min({4, nb / 8, max_ws_s});
      if (max_s >= 2) {
        auto wave_eff = [&](int g) {
          const int c = base_ctas * g;
          const int waves = (c + sms - 1) / sms;
          return static_cast<double>(c) / static_cast<double>(waves * sms);
        };
        int best_s = 1;
        double best_score = wave_eff(1) * (base_ctas >= sms ? 0.88 : 0.62);
        for (int g = 2; g <= max_s; ++g) {
          const int c = base_ctas * g;
          const double eff = wave_eff(g);
          const double score = eff * (c >= 2 * sms ? 1.06 : 0.94) - 0.015 * (g - 1);
          if (score > best_score + 0.03) {
            best_score = score;
            best_s = g;
            if (c >= 2 * sms && eff >= 0.90) break;
          }
        }
        if (best_s > 1) {
          S = best_s;
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
        }
      }
    }
  }
  if (S > 1) {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(S));
    k_fitq_sp8_imma_128x64_sm86<FTYPE, true><<<grid, 256, smem_bytes, stream>>>(
        d_w_sp, N, K, d_xq, M, out_segs, accumulate, n_tiles, m_tiles, S, d_ws, d_cnt);
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles));
    k_fitq_sp8_imma_128x64_sm86<FTYPE, false><<<grid, 256, smem_bytes, stream>>>(
        d_w_sp, N, K, d_xq, M, out_segs, accumulate, n_tiles, m_tiles);
  }
  fitq_sp_last_dispatch_ref() = FitqSpDispatchDiag{false, 128, 64, S};
}

template <int FTYPE>
inline void launch_fitq_sp8_imma_128x128_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                                    const FitqAct128* d_xq, int M,
                                                    const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(ImmaSp8Smem128x128);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  bool attr_ready = (dev_bit != 0ull) && ((attr_mask.load(std::memory_order_acquire) & dev_bit) != 0ull);
  if (!attr_ready) {
    if (!fitq_sp_stream_is_capturing(stream)) {
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma_128x128_sm86<FTYPE, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      const bool ok_ns = (cudaFuncSetAttribute(k_fitq_sp8_imma_128x128_sm86<FTYPE, false>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem_bytes)) == cudaSuccess);
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma_128x128_sm86<FTYPE, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      const bool ok_sk = (cudaFuncSetAttribute(k_fitq_sp8_imma_128x128_sm86<FTYPE, true>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem_bytes)) == cudaSuccess);
      if (!ok_ns || !ok_sk) (void)cudaGetLastError();
      attr_ready = ok_ns && ok_sk;
      if (attr_ready && dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  if (smem_bytes > 48 * 1024 && !attr_ready) {
    launch_fitq_sp8_imma_prefill_sm86_typed<FTYPE>(stream, d_w_sp, N, K, d_xq, M, out_segs, accumulate);
    return;
  }
  const int n_tiles = (N + 127) / 128;
  const int m_tiles = (M + 127) / 128;
  const int base_ctas = n_tiles * m_tiles;
  const int sms = current_device_sms();
  const int nb = K >> 7;
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  if (base_ctas > 0 && base_ctas < 2 * sms && base_ctas <= VoltaSplitKScratch::kMaxTiles && nb >= 16) {
    const auto sc = get_volta_splitk_scratch(stream);
    if (sc.d_ws && sc.d_cnt) {
      const size_t per_split_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
      const int max_ws_s = (per_split_elems > 0) ? static_cast<int>(sc.ws_elems / per_split_elems) : 1;
      const int max_s = std::min({4, nb / 8, max_ws_s});
      if (max_s >= 2) {
        auto wave_eff = [&](int g) {
          const int c = base_ctas * g;
          const int waves = (c + sms - 1) / sms;
          return static_cast<double>(c) / static_cast<double>(waves * sms);
        };
        int best_s = 1;
        double best_score = wave_eff(1) * (base_ctas >= sms ? 0.88 : 0.62);
        for (int g = 2; g <= max_s; ++g) {
          const int c = base_ctas * g;
          const double eff = wave_eff(g);
          const double score = eff * (c >= 2 * sms ? 1.06 : 0.94) - 0.015 * (g - 1);
          if (score > best_score + 0.03) {
            best_score = score;
            best_s = g;
            if (c >= 2 * sms && eff >= 0.90) break;
          }
        }
        if (best_s > 1) {
          S = best_s;
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
        }
      }
    }
  }
  if (S > 1) {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(S));
    k_fitq_sp8_imma_128x128_sm86<FTYPE, true><<<grid, 256, smem_bytes, stream>>>(
        d_w_sp, N, K, d_xq, M, out_segs, accumulate, n_tiles, m_tiles, S, d_ws, d_cnt);
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles));
    k_fitq_sp8_imma_128x128_sm86<FTYPE, false><<<grid, 256, smem_bytes, stream>>>(
        d_w_sp, N, K, d_xq, M, out_segs, accumulate, n_tiles, m_tiles);
  }
  fitq_sp_last_dispatch_ref() = FitqSpDispatchDiag{false, 128, 128, S};
}

template <int FTYPE>
inline bool launch_fitq_sp8_imma4_64x128_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                                    const FitqAct128* d_xq, int M,
                                                    const OutSeg4& out_segs, bool accumulate) {
  const int nb = K >> 7;
  if (nb <= 0 || M <= 0 || N <= 0) return false;
  const auto sc4 = get_fitq_sp_imma4_scratch(M, nb, stream);
  if (!sc4.d_xq4) return false;

  constexpr size_t smem_bytes = sizeof(Imma4Sp8Smem64x128);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    if (!fitq_sp_stream_is_capturing(stream)) {
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma4_64x128_sm86<FTYPE, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma4_64x128_sm86<FTYPE, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }

  const int total_blks = M * nb;
  const int pack_grid = std::min(4096, (total_blks + 15) / 16);
  k_pack_fitq_act128_to_s4<<<static_cast<unsigned>(pack_grid), 256, 0, stream>>>(
      d_xq, total_blks, fitq_sp_imma4_clip_sigma(), sc4.d_xq4);

  const int n_tiles = (N + 63) / 64;
  const int m_tiles = (M + 127) / 128;
  const int base_ctas = n_tiles * m_tiles;
  const int sms = current_device_sms();
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  if (base_ctas > 0 && base_ctas < 2 * sms && base_ctas <= VoltaSplitKScratch::kMaxTiles && nb >= 16) {
    const auto sc = get_volta_splitk_scratch(stream);
    if (sc.d_ws && sc.d_cnt) {
      const size_t per_split_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
      const int max_ws_s = (per_split_elems > 0) ? static_cast<int>(sc.ws_elems / per_split_elems) : 1;
      const int max_s = std::min({4, nb / 8, max_ws_s});
      if (max_s >= 2) {
        auto wave_eff = [&](int g) {
          const int c = base_ctas * g;
          const int waves = (c + sms - 1) / sms;
          return static_cast<double>(c) / static_cast<double>(waves * sms);
        };
        int best_s = 1;
        double best_score = wave_eff(1) * (base_ctas >= sms ? 0.88 : 0.62);
        for (int g = 2; g <= max_s; ++g) {
          const int c = base_ctas * g;
          const double eff = wave_eff(g);
          const double score = eff * (c >= 2 * sms ? 1.06 : 0.94) - 0.015 * (g - 1);
          if (score > best_score + 0.03) {
            best_score = score;
            best_s = g;
            if (c >= 2 * sms && eff >= 0.90) break;
          }
        }
        if (best_s > 1) {
          S = best_s;
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
        }
      }
    }
  }
  if (S > 1) {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(S));
    k_fitq_sp8_imma4_64x128_sm86<FTYPE, true><<<grid, 256, smem_bytes, stream>>>(
        d_w_sp, N, K, sc4.d_xq4, M, out_segs, accumulate, n_tiles, m_tiles, S, d_ws, d_cnt);
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles));
    k_fitq_sp8_imma4_64x128_sm86<FTYPE, false><<<grid, 256, smem_bytes, stream>>>(
        d_w_sp, N, K, sc4.d_xq4, M, out_segs, accumulate, n_tiles, m_tiles);
  }
  fitq_sp_last_dispatch_ref() = FitqSpDispatchDiag{true, 64, 128, S};
  return true;
}

template <int FTYPE>
inline bool launch_fitq_sp8_imma4_64x256_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                                    const FitqAct128* d_xq, int M,
                                                    const OutSeg4& out_segs, bool accumulate) {
  using S4 = FitqSpS4Traits<FTYPE>;
  const int nb = K >> 7;
  if (nb <= 0 || M <= 0 || N <= 0) return false;
  const auto sc4 = get_fitq_sp_imma4_scratch(M, nb, stream);
  if (!sc4.d_xq4) return false;

  constexpr size_t smem_bytes = sizeof(Imma4Sp8Smem64x256<S4::kHasBiasRem>);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    if (!fitq_sp_stream_is_capturing(stream)) {
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma4_64x256_sm86<FTYPE, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma4_64x256_sm86<FTYPE, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (smem_bytes > 48 * 1024) {
        (void)cudaFuncSetAttribute(k_fitq_sp8_imma4_64x256_sm86<FTYPE, false>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        (void)cudaFuncSetAttribute(k_fitq_sp8_imma4_64x256_sm86<FTYPE, true>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
      }
      if (dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }

  const int total_blks = M * nb;
  const int pack_grid = std::min(4096, (total_blks + 15) / 16);
  k_pack_fitq_act128_to_s4<<<static_cast<unsigned>(pack_grid), 256, 0, stream>>>(
      d_xq, total_blks, fitq_sp_imma4_clip_sigma(), sc4.d_xq4);

  const int n_tiles = (N + 63) / 64;
  const int m_tiles = (M + 255) / 256;
  const int base_ctas = n_tiles * m_tiles;
  const int sms = current_device_sms();
  const int wave_sz = 2 * sms;  // 2 CTAs/SM occupancy on Ampere sm_86 (`164` on RTX 3090)
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  if (base_ctas > 0 && base_ctas < 2 * wave_sz && (base_ctas < wave_sz || nb >= 64) &&
      base_ctas <= VoltaSplitKScratch::kMaxTiles && nb >= 16) {
    const auto sc = get_volta_splitk_scratch(stream);
    if (sc.d_ws && sc.d_cnt) {
      const size_t per_split_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
      const int max_ws_s = (per_split_elems > 0) ? static_cast<int>(sc.ws_elems / per_split_elems) : 1;
      const int max_s = std::min({4, nb / 8, max_ws_s});
      if (max_s >= 2) {
        auto wave_eff = [&](int g) {
          const int c = base_ctas * g;
          const int waves = (c + wave_sz - 1) / wave_sz;
          return static_cast<double>(c) / static_cast<double>(waves * wave_sz);
        };
        int best_s = 1;
        double best_score = wave_eff(1) * (base_ctas >= wave_sz ? 1.0 : 0.80);
        for (int g = 2; g <= max_s; ++g) {
          const int c = base_ctas * g;
          const double eff = wave_eff(g);
          const double split_pen = (base_ctas >= wave_sz) ? (0.03 * (g - 1)) : (0.015 * (g - 1));
          const double score = eff - split_pen;
          const double min_gain = (base_ctas < wave_sz) ? std::min(0.05, 0.25 * best_score) : 0.05;
          if (score > best_score + min_gain) {
            best_score = score;
            best_s = g;
            if (c >= 2 * wave_sz && eff >= 0.90) break;
          }
        }
        if (best_s > 1) {
          S = best_s;
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
        }
      }
    }
  }
  if (S > 1) {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(S));
    k_fitq_sp8_imma4_64x256_sm86<FTYPE, true><<<grid, 256, smem_bytes, stream>>>(
        d_w_sp, N, K, sc4.d_xq4, M, out_segs, accumulate, n_tiles, m_tiles, S, d_ws, d_cnt);
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles));
    k_fitq_sp8_imma4_64x256_sm86<FTYPE, false><<<grid, 256, smem_bytes, stream>>>(
        d_w_sp, N, K, sc4.d_xq4, M, out_segs, accumulate, n_tiles, m_tiles);
  }
  fitq_sp_last_dispatch_ref() = FitqSpDispatchDiag{true, 64, 256, S};
  return true;
}

inline void prealloc_fitq_sp_imma4_scratch(int max_M, int max_K, cudaStream_t s = nullptr,
                                           bool alloc_imma4 = true, bool large_splitk = true) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
  if (fitq_sp_stream_is_capturing(s)) return;
  auto& reg = fitq_sp_scratch_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const FitqSpStreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
  auto& entry = reg.map[key];
  const bool frozen = entry.pinned || entry.used_in_capture;
  if (!entry.sk.d_ws || !entry.sk.d_cnt) {
    (void)alloc_volta_splitk_for_entry(entry, s, large_splitk);
  }
  if (alloc_imma4 && max_M > 0 && max_K >= 128 &&
      fitq_sp_imma4_env_mode() > 0 && current_device_cc() >= 75) {
    if (!frozen || !entry.im4.d_xq4) {
      (void)alloc_fitq_sp_imma4_for_entry(entry, max_M, max_K >> 7, s);
    }
  }
  entry.pinned = true;
}

inline void release_fitq_sp_scratch(cudaStream_t s = nullptr) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
  auto& reg = fitq_sp_scratch_registry();
  FitqSpStreamScratchEntry entry{};
  {
    std::lock_guard<std::mutex> lk(reg.mu);
    const FitqSpStreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
    auto it = reg.map.find(key);
    if (it == reg.map.end()) return;
    entry = it->second;
    reg.map.erase(it);
  }
  if (entry.im4.d_xq4) (void)cudaFree(entry.im4.d_xq4);
  if (entry.sk.d_ws) (void)cudaFree(entry.sk.d_ws);
  if (entry.sk.d_cnt) (void)cudaFree(entry.sk.d_cnt);
}

inline void release_volta_splitk_scratch(int /*dev*/, cudaStream_t s = nullptr) {
  release_fitq_sp_scratch(s);
}


template <int FTYPE>
inline void launch_fitq_sp8_lm_argmax_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                            const FitqAct128* d_xq, int M,
                                            int max_chunks, float* d_part_val, int32_t* d_part_idx,
                                            int32_t* d_argmax) {
  if (M <= 0 || N <= 0) return;
  const int capped_chunks = std::max(1, std::min(max_chunks, kFitqLmArgmaxMaxChunks));
  if (M == 1) {
    const int n_tiles = (N + 31) / 32;
    const int num_chunks = std::max(1, std::min(capped_chunks, n_tiles));
    k_fitq_sp8_lm_argmax_m1_sm86<FTYPE><<<static_cast<unsigned>(num_chunks), 128, 0, stream>>>(
        d_w_sp, N, K, d_xq, num_chunks, d_part_val, d_part_idx);
    if (d_argmax) {
      k_fitq_sp8_lm_argmax_stage2<<<1, 256, 0, stream>>>(d_part_val, d_part_idx, num_chunks, d_argmax);
    }
    return;
  }
  if (M <= 32) {
    const int n_tiles = (N + 63) / 64;
    const int num_chunks = std::max(1, std::min(capped_chunks, n_tiles));
    auto run_imma_lm = [&]<int MTILE>() {
      constexpr size_t smem_bytes = sizeof(ImmaSp8Smem<MTILE>);
      static std::atomic<uint64_t> lm_attr_mask{0};
      const uint64_t dev_bit = current_cuda_dev_bit();
      if (dev_bit == 0ull || (lm_attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                  cap_st == cudaStreamCaptureStatusNone)) {
          (void)cudaFuncSetAttribute(k_fitq_sp8_lm_argmax_imma_sm86<FTYPE, MTILE>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          if (smem_bytes > 48 * 1024) {
            (void)cudaFuncSetAttribute(k_fitq_sp8_lm_argmax_imma_sm86<FTYPE, MTILE>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(smem_bytes));
          }
          if (dev_bit != 0ull) lm_attr_mask.fetch_or(dev_bit, std::memory_order_release);
        }
      }
      const dim3 grid(static_cast<unsigned>(num_chunks), static_cast<unsigned>((M + MTILE - 1) / MTILE));
      k_fitq_sp8_lm_argmax_imma_sm86<FTYPE, MTILE><<<grid, 128, smem_bytes, stream>>>(
          d_w_sp, N, K, d_xq, M, num_chunks, d_part_val, d_part_idx);
    };
    if (M <= 8) run_imma_lm.template operator()<8>();
    else if (M <= 16) run_imma_lm.template operator()<16>();
    else run_imma_lm.template operator()<32>();
    if (d_argmax) {
      k_fitq_sp8_lm_argmax_stage2<<<static_cast<unsigned>(M), 256, 0, stream>>>(
          d_part_val, d_part_idx, num_chunks, d_argmax);
    }
    return;
  }
  // M > 32 (e.g. C=4..16 Batched DFlash M=64..256): Double-buffered `128x64` IMMA Fused LM-Argmax!
  constexpr size_t smem_bytes = sizeof(ImmaSp8Smem128x64);
  static std::atomic<uint64_t> lm64_attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  bool lm64_ready = (dev_bit != 0ull) && ((lm64_attr_mask.load(std::memory_order_acquire) & dev_bit) != 0ull);
  if (!lm64_ready) {
    if (!fitq_sp_stream_is_capturing(stream)) {
      (void)cudaFuncSetAttribute(k_fitq_sp8_lm_argmax_128x64_sm86<FTYPE>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      lm64_ready = (cudaFuncSetAttribute(k_fitq_sp8_lm_argmax_128x64_sm86<FTYPE>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(smem_bytes)) == cudaSuccess);
      if (!lm64_ready) (void)cudaGetLastError();
      if (lm64_ready && dev_bit != 0ull) lm64_attr_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  if (smem_bytes > 48 * 1024 && !lm64_ready) {
    // >48 KiB dynamic SMEM cannot be opted-in mid-capture: fall back to <=16.6 KiB `MTILE=32` fused LM-Argmax!
    const int n_tiles32 = (N + 63) / 64;
    const int num_chunks32 = std::max(1, std::min(capped_chunks, n_tiles32));
    const dim3 grid32(static_cast<unsigned>(num_chunks32), static_cast<unsigned>((M + 31) / 32));
    k_fitq_sp8_lm_argmax_imma_sm86<FTYPE, 32><<<grid32, 128, sizeof(ImmaSp8Smem<32>), stream>>>(
        d_w_sp, N, K, d_xq, M, num_chunks32, d_part_val, d_part_idx);
    if (d_argmax) {
      k_fitq_sp8_lm_argmax_stage2<<<static_cast<unsigned>(M), 256, 0, stream>>>(
          d_part_val, d_part_idx, num_chunks32, d_argmax);
    }
    return;
  }
  const int n_tiles = (N + 127) / 128;
  const int num_chunks = std::max(1, std::min(capped_chunks, n_tiles));
  const dim3 grid(static_cast<unsigned>(num_chunks), static_cast<unsigned>((M + 63) / 64));
  k_fitq_sp8_lm_argmax_128x64_sm86<FTYPE><<<grid, 256, smem_bytes, stream>>>(
      d_w_sp, N, K, d_xq, M, num_chunks, d_part_val, d_part_idx);
  if (d_argmax) {
    k_fitq_sp8_lm_argmax_stage2<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_part_val, d_part_idx, num_chunks, d_argmax);
  }
}

inline bool launch_fitq_sp8_lm_argmax_sm86(cudaStream_t stream, uint32_t type,
                                           const uint8_t* d_w_sp, int N, int K,
                                           const FitqAct128* d_xq, int M,
                                           int max_chunks, float* d_part_val, int32_t* d_part_idx,
                                           int32_t* d_argmax) {
  if (current_device_cc() < 75 || !d_w_sp || !d_xq || !d_part_val || !d_part_idx || !d_argmax) return false;
  if (M <= 0 || N < 64 || (N & 7) != 0 || K <= 0 || (K & 127) != 0 || max_chunks <= 0) return false;
  switch (type) {
    case vx::quant::fitq::kFITQ_T2:
      launch_fitq_sp8_lm_argmax_typed<vx::quant::fitq::kFITQ_T2>(stream, d_w_sp, N, K, d_xq, M, max_chunks, d_part_val, d_part_idx, d_argmax);
      return true;
    case vx::quant::fitq::kFITQ_T2P5:
      launch_fitq_sp8_lm_argmax_typed<vx::quant::fitq::kFITQ_T2P5>(stream, d_w_sp, N, K, d_xq, M, max_chunks, d_part_val, d_part_idx, d_argmax);
      return true;
    case vx::quant::fitq::kFITQ_T3:
      launch_fitq_sp8_lm_argmax_typed<vx::quant::fitq::kFITQ_T3>(stream, d_w_sp, N, K, d_xq, M, max_chunks, d_part_val, d_part_idx, d_argmax);
      return true;
    case vx::quant::fitq::kFITQ_T3P5:
      launch_fitq_sp8_lm_argmax_typed<vx::quant::fitq::kFITQ_T3P5>(stream, d_w_sp, N, K, d_xq, M, max_chunks, d_part_val, d_part_idx, d_argmax);
      return true;
    case vx::quant::fitq::kFITQ_T4:
      launch_fitq_sp8_lm_argmax_typed<vx::quant::fitq::kFITQ_T4>(stream, d_w_sp, N, K, d_xq, M, max_chunks, d_part_val, d_part_idx, d_argmax);
      return true;
    case vx::quant::fitq::kFITQ_T5:
      launch_fitq_sp8_lm_argmax_typed<vx::quant::fitq::kFITQ_T5>(stream, d_w_sp, N, K, d_xq, M, max_chunks, d_part_val, d_part_idx, d_argmax);
      return true;
    default:
      return false;
  }
}

template <int FTYPE>
inline void launch_fitq_sp8_imma_prefill_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                                    const FitqAct128* d_xq, int M,
                                                    const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(ImmaSp8PrefillSmem);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    if (!fitq_sp_stream_is_capturing(stream)) {
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma_prefill_sm86<FTYPE>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (smem_bytes > 48 * 1024) {
        (void)cudaFuncSetAttribute(k_fitq_sp8_imma_prefill_sm86<FTYPE>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(smem_bytes));
      }
      if (dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  const int n_tiles = (N + 63) / 64;
  const int m_tiles = (M + 127) / 128;
  const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles));
  k_fitq_sp8_imma_prefill_sm86<FTYPE><<<grid, 256, smem_bytes, stream>>>(
      d_w_sp, N, K, d_xq, M, out_segs, accumulate, n_tiles, m_tiles);
  fitq_sp_last_dispatch_ref() = FitqSpDispatchDiag{false, 64, 128, 1};
}

template <int FTYPE, int MAX_M>
inline void launch_fitq_sp8_dp4a_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                            const FitqAct128* d_xq, int M,
                                            const OutSeg4& out_segs, bool accumulate) {
  const int sms = current_device_sms();
  const int n_tiles = (N + 31) / 32;
  const int nb = K >> 7;
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  if (n_tiles <= VoltaSplitKScratch::kMaxTiles && nb >= 8 && n_tiles < 6 * sms) {
    const auto sc = get_volta_splitk_scratch(stream);
    if (sc.d_ws && sc.d_cnt) {
      const size_t per_split_elems = static_cast<size_t>(MAX_M) * static_cast<size_t>(N);
      const int max_ws_s = (per_split_elems > 0) ? static_cast<int>(sc.ws_elems / per_split_elems) : 1;
      const int max_s = std::min({VoltaSplitKScratch::kMaxSplits, nb / 4, max_ws_s});
      if (max_s >= 2) {
        auto wave_eff = [&](int g) {
          const int c = n_tiles * g;
          const int waves = (c + sms - 1) / sms;
          return static_cast<double>(c) / static_cast<double>(waves * sms);
        };
        const int want_waves = (K >= 16384) ? 6 : 4;
        int best_s = 1;
        double best_score = wave_eff(1) * (n_tiles >= want_waves * sms ? 1.0 : (n_tiles >= 2 * sms ? 0.90 : 0.72));
        for (int g = 2; g <= max_s; ++g) {
          const int c = n_tiles * g;
          const double eff = wave_eff(g);
          const double sat = (c >= want_waves * sms) ? 1.06 : ((c >= 3 * sms) ? 1.02 : 0.94);
          const double score = eff * sat - 0.015 * (g - 1);
          if (score > best_score + 0.025) {
            best_score = score;
            best_s = g;
            if (c >= want_waves * sms && eff >= 0.92) break;
          }
        }
        if (best_s > 1) {
          S = best_s;
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
        }
      }
    }
  }
  const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(S));
  k_fitq_sp8_dp4a_gemv_sm86<FTYPE, MAX_M><<<grid, 128, 0, stream>>>(
      d_w_sp, N, K, d_xq, M, out_segs, accumulate, S, d_ws, d_cnt);
}

template <int FTYPE, int MTILE>
inline void launch_fitq_imma_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                   const FitqAct128* d_xq, int M,
                                   const OutSeg4& out_segs, bool accumulate, bool is_sp) {
  constexpr size_t smem_bytes = sizeof(ImmaDenseSmem<FTYPE, MTILE>);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (smem_bytes > 48 * 1024 && (dev_bit == 0ull || (attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull)) {
    (void)cudaFuncSetAttribute(k_fitq_imma_gemm_sm86<FTYPE, MTILE>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(smem_bytes));
    if (dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
  }
  const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + MTILE - 1) / MTILE));
  k_fitq_imma_gemm_sm86<FTYPE, MTILE><<<grid, 128, smem_bytes, stream>>>(
      d_w, rb, N, K, d_xq, M, out_segs, accumulate, is_sp);
}

template <int FTYPE>
inline void dispatch_fitq_linear_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                       const FitqAct128* d_xq, const float* d_x_rot, const float* d_x_sum,
                                       const __half* d_x_rot_f16,
                                       int M, const OutSeg4& out_segs, bool accumulate,
                                       bool exact_fp32, bool allow_tc, bool force_wmma_fp16,
                                       void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0,
                                       bool is_sp = false, bool allow_imma4 = false) {
  if (N <= 0 || M <= 0) return;
  fitq_sp_last_dispatch_ref() = FitqSpDispatchDiag{};
  if (exact_fp32) {
    const int grid = (N + 7) / 8;
    k_fitq_exact_fp32_gemv<FTYPE><<<grid, 256, 0, stream>>>(
        d_w, rb, N, K, d_x_rot, d_x_sum, M, out_segs, accumulate, is_sp);
    return;
  }
  if (allow_tc) {
    const int cc = current_device_cc();
    // Volta sm_70 (`cc == 70`) & forced parity mode:
    //  - `is_sp && M <= 16` (INCLUDING M = 1!): Direct-Register `FITQ-SP` + native `mma.sync.aligned.m8n8k4` (`k_fitq_sp_tc_sm70`)
    //  - `M >= 32` (with scratch): Zero-SMEM `FITQ-SP` strip unpack + cuBLAS 125 TFLOPS HMMA.884 GEMM
    if ((force_wmma_fp16 || cc == 70) && d_x_rot_f16 != nullptr && cc >= 70) {
      if (M >= 32 && d_w_unpack_scratch != nullptr &&
          unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128) {
        launch_fitq_wmma_prefill_sm70_typed<FTYPE>(
            stream, d_w, rb, N, K, d_x_rot_f16, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, is_sp);
        return;
      }
      if (is_sp) {
        launch_fitq_sp_tc_sm70_typed<FTYPE>(stream, d_w, N, K, d_x_rot_f16, M, out_segs, accumulate);
        return;
      }
      if ((N % 16 == 0) && M >= 2) {
        if (M <= 16) {
          launch_fitq_wmma_4blk_m16_sm70_typed<FTYPE>(stream, d_w, rb, N, K, d_x_rot_f16, M, out_segs, accumulate);
        } else if (out_segs.nseg == 1) {
          launch_fitq_wmma_sm70_typed<FTYPE, 64, 4>(stream, d_w, rb, N, K, d_x_rot_f16, M, out_segs.y[0], out_segs.ldy[0], accumulate);
        }
        return;
      }
    }
    if (cc >= 75 && M >= 2 && (N % 8 == 0) && is_sp && d_xq != nullptr) {
      const int imma4_mode = fitq_sp_imma4_env_mode();
      const bool use_imma4 = (imma4_mode > 0) && (allow_imma4 || imma4_mode >= 3);
      if (use_imma4 && M >= 65 && (K & 127) == 0) {
        const bool ok4 = (M >= 193)
                             ? launch_fitq_sp8_imma4_64x256_sm86_typed<FTYPE>(stream, d_w, N, K, d_xq, M, out_segs, accumulate)
                             : launch_fitq_sp8_imma4_64x128_sm86_typed<FTYPE>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
        if (ok4) return;
      }
      if (M <= 8) {
        launch_fitq_sp8_imma_sm86_typed<FTYPE, 8>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
      } else if (M <= 16) {
        launch_fitq_sp8_imma_sm86_typed<FTYPE, 16>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
      } else if (M <= 32) {
        launch_fitq_sp8_imma_sm86_typed<FTYPE, 32>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
      } else if (M <= 96 || (M <= 256 && N <= 8192)) {
        launch_fitq_sp8_imma_128x64_sm86_typed<FTYPE>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
      } else {
        launch_fitq_sp8_imma_prefill_sm86_typed<FTYPE>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
      }
      return;
    }
    if (cc >= 75 && M >= 8 && (N % 16 == 0) && d_xq != nullptr) {
      if (M <= 16) {
        launch_fitq_imma_typed<FTYPE, 16>(stream, d_w, rb, N, K, d_xq, M, out_segs, accumulate, false);
      } else {
        launch_fitq_imma_typed<FTYPE, 64>(stream, d_w, rb, N, K, d_xq, M, out_segs, accumulate, false);
      }
      return;
    }
  }
  if (is_sp && (N % 8 == 0) && d_xq != nullptr) {
    for (int m0 = 0; m0 < M; m0 += 8) {
      const int mn = std::min(8, M - m0);
      const FitqAct128* xq_sub = d_xq + static_cast<size_t>(m0) * (K / 128);
      OutSeg4 sub_segs = out_segs;
      for (int s = 0; s < sub_segs.nseg; ++s) {
        if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
      }
      if (mn == 1) {
        launch_fitq_sp8_dp4a_sm86_typed<FTYPE, 1>(stream, d_w, N, K, xq_sub, 1, sub_segs, accumulate);
      } else if (mn <= 4) {
        launch_fitq_sp8_dp4a_sm86_typed<FTYPE, 4>(stream, d_w, N, K, xq_sub, mn, sub_segs, accumulate);
      } else {
        launch_fitq_sp8_dp4a_sm86_typed<FTYPE, 8>(stream, d_w, N, K, xq_sub, mn, sub_segs, accumulate);
      }
    }
    return;
  }
  const int grid = (N + 7) / 8;
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int mn = std::min(16, M - m0);
    const FitqAct128* xq_sub = d_xq + static_cast<size_t>(m0) * (K / 128);
    OutSeg4 sub_segs = out_segs;
    for (int s = 0; s < sub_segs.nseg; ++s) {
      if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
    }
    if (mn == 1) {
      k_fitq_dp4a_gemv_sm86<FTYPE, 1><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, 1, sub_segs, accumulate, is_sp);
    } else if (mn <= 4) {
      k_fitq_dp4a_gemv_sm86<FTYPE, 4><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, mn, sub_segs, accumulate, is_sp);
    } else if (mn <= 8) {
      k_fitq_dp4a_gemv_sm86<FTYPE, 8><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, mn, sub_segs, accumulate, is_sp);
    } else {
      k_fitq_dp4a_gemv_sm86<FTYPE, 16><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, mn, sub_segs, accumulate, is_sp);
    }
  }
}

inline int vtq_sm70_unpack_min_m() {
  static const int thr = []() {
    const char* e = std::getenv("VXD_VTQ_SM70_UNPACK_M");
    if (e && *e) return std::max(32, std::atoi(e));
    // Empirically optimal Volta sm_70 crossover: M <= 128 uses fused `k_vtq_qp_tc_m64_sm70`
    // (eliminating the M=64 C=4 strip-unpack cliff: +85% at C=4, +18% at C=8), while M >= 129
    // uses strip-unpack + cuBLAS Tensor Core (preserving C=16 and 4K-32K prefill throughput).
    return 129;
  }();
  return thr;
}

inline int vtq_unpack_min_m_for_device(bool is_qp) {
  return (is_qp && current_device_cc() == 70) ? vtq_sm70_unpack_min_m() : 32;
}

template <int VTYPE>
inline void launch_vtq_qp_tc_sm70_typed(cudaStream_t stream, const uint8_t* d_w_qp, int N, int K,
                                        const __half* d_x_rot_qp_f16, int M,
                                        const OutSeg4& out_segs, bool accumulate) {
  static std::atomic<uint64_t> attrs_mask{0};
  const uint64_t dev_bit_vtq = current_cuda_dev_bit();
  if (dev_bit_vtq == 0ull || (attrs_mask.load(std::memory_order_acquire) & dev_bit_vtq) == 0ull) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                              cap_st == cudaStreamCaptureStatusNone)) {
      constexpr int m1_carve = (VTYPE == vx::quant::vtq::kVTQ_T3P5) ? 25 : 0;
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, m1_carve);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, m1_carve);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, m1_carve);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, m1_carve);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m16_32r_sm70<VTYPE, OutSeg4>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m32_sm70<VTYPE, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m32_sm70<VTYPE, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m32_sm70<VTYPE, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m32_sm70<VTYPE, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m64_sm70<VTYPE, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m64_sm70<VTYPE, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m64_sm70<VTYPE, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m64_sm70<VTYPE, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (dev_bit_vtq != 0ull) attrs_mask.fetch_or(dev_bit_vtq, std::memory_order_release);
    }
  }

  // Batch-invariant Split-K `S` for `M >= 2` depends ONLY on `(N, K, sms)` -> guarantees `M=2..8` vs `M=16` diff == `0.0f`!
  // On Volta `sm_70`, wave-aligned Split-K (`select_vtq_split_k`, `VXD_VTQ_SK_MODE`) + single-pass `m32` kernel
  // eliminate tail-wave starvation while keeping strict workspace bounds checks against `sc.ws_elems` & `sc.max_tiles`.
  static const int sk_mode = []() {
    const char* e = std::getenv("VXD_VTQ_SK_MODE");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  const int cc = current_device_cc();
  const int sms = current_device_sms();
  const int n_tiles_64 = (N + 63) / 64;
  const int n_tiles_32 = (N + 31) / 32;
  const int nb = K >> 7;
  const int nb_split = (nb >= 8) ? ((nb + 7) >> 3) : ((nb + 3) >> 2);
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  size_t ws_elems = 0;
  int sc_max_tiles = 0;
  auto fits_ws = [&](int s_cand, int tok_stride, int tiles_req) -> bool {
    return s_cand > 1 && d_ws != nullptr && d_cnt != nullptr &&
           tiles_req <= sc_max_tiles &&
           static_cast<size_t>(s_cand) * static_cast<size_t>(tok_stride) * static_cast<size_t>(N) <= ws_elems;
  };
  if (cc >= 75) {
    const int target_ctas = 5 * sms;
    if (N <= VoltaSplitKScratch::kMaxRows && nb_split >= 2 && n_tiles_64 < target_ctas) {
      const auto sc = get_volta_splitk_scratch(stream);
      if (sc.d_ws && sc.d_cnt) {
        d_ws = sc.d_ws;
        d_cnt = sc.d_cnt;
        ws_elems = sc.ws_elems;
        sc_max_tiles = sc.max_tiles;
        const int max_s = std::min(VoltaSplitKScratch::kMaxSplits, std::max(1, nb / 8));
        const int want_s = std::min(max_s, std::max(1, (target_ctas + n_tiles_64 / 2) / std::max(1, n_tiles_64)));
        if (fits_ws(want_s, 16, n_tiles_64)) S = want_s;
      }
    }
  } else {
    const int want_s = select_vtq_split_k(N, K, sms, /*tile_rows=*/64, /*ctas_per_sm=*/3, sk_mode);
    if (want_s > 1) {
      const auto sc = get_volta_splitk_scratch(stream);
      if (sc.d_ws && sc.d_cnt) {
        d_ws = sc.d_ws;
        d_cnt = sc.d_cnt;
        ws_elems = sc.ws_elems;
        sc_max_tiles = sc.max_tiles;
        if (fits_ws(want_s, 16, n_tiles_32)) S = want_s;
      }
    }
  }
  const bool aligned8 = ((N & 7) == 0);

  const int m_step = (cc >= 75) ? 16 : 64;
  for (int m0 = 0; m0 < M; m0 += m_step) {
    const int mn = std::min(m_step, M - m0);
    const __half* x_sub = d_x_rot_qp_f16 + static_cast<size_t>(m0) * K;
    OutSeg4 sub_segs = out_segs;
    for (int s = 0; s < sub_segs.nseg; ++s) {
      if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
    }
    if (mn == 1) {
      // Dedicated power-cool FP16x2->FP32 `M=1` kernel (`750-790 GB/s`, ZERO Tensor Core throttle!):
      int S1 = 1;
      int want_s1 = 1;
      if (cc >= 75 || sk_mode == 0) {
        const int wave_m1 = (K >= 16384) ? (6 * sms) : (4 * sms);
        if (N <= VoltaSplitKScratch::kMaxRows && nb_split >= 2 && n_tiles_32 < wave_m1) {
          want_s1 = std::min({VoltaSplitKScratch::kMaxSplits, nb_split,
                              std::max(1, (wave_m1 + n_tiles_32 / 2) / std::max(1, n_tiles_32))});
        }
      } else {
        want_s1 = select_vtq_split_k(N, K, sms, /*tile_rows=*/32, /*ctas_per_sm=*/6, sk_mode);
      }
      if (want_s1 > 1) {
        if (!d_ws || !d_cnt) {
          const auto sc = get_volta_splitk_scratch(stream);
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
          ws_elems = sc.ws_elems;
          sc_max_tiles = sc.max_tiles;
        }
        if (fits_ws(want_s1, 1, n_tiles_32)) S1 = want_s1;
      }
      if (S1 <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, false, true><<<n_tiles_32, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, false, false><<<n_tiles_32, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_32), static_cast<unsigned>(S1));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, sub_segs, accumulate, S1, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, sub_segs, accumulate, S1, d_ws, d_cnt);
        }
      }
    } else if (cc >= 75) {
      // Native Ampere sm_80/sm_86 `mma.m16n8k16` FP16->FP32 Tensor Core (replaces sm_70 warp-shuffle emulation!).
      if (mn <= 8) {
        if (S <= 1) {
          if (aligned8) {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, true><<<n_tiles_64, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          } else {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, false><<<n_tiles_64, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          }
        } else {
          const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
          if (aligned8) {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
          } else {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
          }
        }
      } else {
        if (S <= 1) {
          if (aligned8) {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, true><<<n_tiles_64, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          } else {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, false><<<n_tiles_64, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          }
        } else {
          const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
          if (aligned8) {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
          } else {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
          }
        }
      }
    } else if (mn <= 8) {
      if (S <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, false, true><<<n_tiles_32, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, false, false><<<n_tiles_32, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_32), static_cast<unsigned>(S));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        }
      }
    } else if (mn <= 16) {
      static const int use_m16_32r = []() {
        const char* e = std::getenv("VXD_VTQ_M16_32R");
        return (e && *e) ? std::atoi(e) : 1;
      }();
      if (use_m16_32r && aligned8 && (N & 31) == 0 && N >= 4096 && N < 16384 && K >= 2048) {
        vtq_gpu::k_vtq_qp_tc_m16_32r_sm70<VTYPE, OutSeg4><<<n_tiles_32, 128, 0, stream>>>(
            d_w_qp, N, K, x_sub, mn, sub_segs, accumulate);
      } else if (S <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, false, true><<<n_tiles_64, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, false, false><<<n_tiles_64, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, true, true><<<grid, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, true, false><<<grid, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        }
      }
    } else if (mn <= 32) {
      // Single-Pass `M = 17..32` (`2 CTAs/SM = 160 CTAs/wave` on 80-SM V100; wave-aligned batch-invariant Split-K `S32`):
      int S32 = 1;
      const int want_s32 = select_vtq_split_k(N, K, sms, /*tile_rows=*/64, /*ctas_per_sm=*/2, sk_mode);
      if (want_s32 > 1) {
        if (!d_ws || !d_cnt) {
          const auto sc = get_volta_splitk_scratch(stream);
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
          ws_elems = sc.ws_elems;
          sc_max_tiles = sc.max_tiles;
        }
        if (fits_ws(want_s32, 32, n_tiles_64)) S32 = want_s32;
      }
      if (S32 <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m32_sm70<VTYPE, OutSeg4, false, true><<<n_tiles_64, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_tc_m32_sm70<VTYPE, OutSeg4, false, false><<<n_tiles_64, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S32));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m32_sm70<VTYPE, OutSeg4, true, true><<<grid, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S32, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_tc_m32_sm70<VTYPE, OutSeg4, true, false><<<grid, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S32, d_ws, d_cnt);
        }
      }
    } else {
      // Single-Pass `M = 33..64` (`32 rows x 64 tokens/CTA`, `2 CTAs/SM = 160 CTAs/wave` on 80-SM V100):
      int S64 = 1;
      const int want_s64 = select_vtq_split_k(N, K, sms, /*tile_rows=*/32, /*ctas_per_sm=*/2, sk_mode);
      if (want_s64 > 1) {
        if (!d_ws || !d_cnt) {
          const auto sc = get_volta_splitk_scratch(stream);
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
          ws_elems = sc.ws_elems;
          sc_max_tiles = sc.max_tiles;
        }
        if (fits_ws(want_s64, 64, n_tiles_32)) S64 = want_s64;
      }
      if (S64 <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m64_sm70<VTYPE, OutSeg4, false, true><<<n_tiles_32, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_tc_m64_sm70<VTYPE, OutSeg4, false, false><<<n_tiles_32, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_32), static_cast<unsigned>(S64));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m64_sm70<VTYPE, OutSeg4, true, true><<<grid, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S64, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_tc_m64_sm70<VTYPE, OutSeg4, true, false><<<grid, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S64, d_ws, d_cnt);
        }
      }
    }
  }
}

template <int VTYPE>
inline void prefetch_vtq_strip0_sm70_typed(cudaStream_t stream, const uint8_t* d_w, int N_total, int K,
                                           int max_strip_rows, void* d_scratch, size_t scratch_bytes, bool is_qp) {
  if (!d_w || !d_scratch || N_total <= 0 || K <= 0) return;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) return;
  VoltaPrefillOverlapPool* ov = get_volta_prefill_overlap();
  if (!ov) return;
  const int half_rows = static_cast<int>((scratch_bytes / 2) / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  if (half_rows < 1024) return;
  const int n_strip = std::min({N_total, max_strip_rows > 0 ? max_strip_rows : N_total, half_rows});
  if (n_strip <= 0) return;
  (void)cudaEventRecord(ov->ev_start, stream);
  (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_start, 0);
  const int nb = K >> 7;
  const int total_tiles = ((n_strip + 7) >> 3) * nb;
  const int up_grid = std::min(320, (total_tiles + 7) / 8);
  vtq_gpu::k_unpack_vtq_strip_f16<VTYPE><<<up_grid, 256, 0, ov->unpack_stream>>>(
      d_w, N_total, 0, n_strip, K, static_cast<__half*>(d_scratch), is_qp);
  (void)cudaEventRecord(ov->ev_up[0], ov->unpack_stream);
  ov->pf_w = d_w;
  ov->pf_scratch = d_scratch;
  ov->pf_rows = n_strip;
  ov->pf_K = K;
  ov->pf_vtype = VTYPE;
}

inline void prefetch_vtq_strip0_cuda(cudaStream_t stream, uint32_t type, const uint8_t* d_w, int N_total, int K,
                                     int max_strip_rows, void* d_scratch, size_t scratch_bytes, bool is_qp) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T2):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T2>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T2P5):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T2P5>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T3):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T3>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T3P5>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T4):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T4>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T5):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T5>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    default: break;
  }
}

template <int VTYPE>
inline void launch_vtq_wmma_prefill_sm70_typed(cudaStream_t stream, const uint8_t* d_w, int N_total, int K,
                                               const __half* d_x_rot_qp_f16, int M,
                                               const OutSeg4& out_segs, bool accumulate,
                                               void* d_scratch, size_t scratch_bytes, bool is_qp) {
  constexpr size_t smem_bytes = sizeof(WmmaF16GemmSmem);
  static std::atomic<uint64_t> attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    (void)cudaFuncSetAttribute(vtq_gpu::k_unpack_vtq_strip_f16<VTYPE>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    if (dev_bit != 0ull) attr_mask.fetch_or(dev_bit, std::memory_order_release);
  }
  const int max_rows = static_cast<int>(scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  const int half_rows = static_cast<int>((scratch_bytes / 2) / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  __half* d_w_f16 = static_cast<__half*>(d_scratch);
  const int nb = K >> 7;
  const float alpha = 0.0625f;
  const float beta = accumulate ? 1.0f : 0.0f;

  struct StripJob { int seg_start; int r0; int n_strip; float* seg_y; int seg_ldy; };
  StripJob jobs[64];
  int n_jobs = 0;
  bool can_overlap = (half_rows >= 1024);
  if (can_overlap) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      can_overlap = false;
    }
  }
  if (can_overlap) {
    for (int s = 0; s < out_segs.nseg && n_jobs < 64; ++s) {
      const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
      const int seg_rows = out_segs.end_row[s] - seg_start;
      float* seg_y = out_segs.y[s];
      const int seg_ldy = out_segs.ldy[s];
      if (!seg_y || seg_rows <= 0) continue;
      for (int r0 = 0; r0 < seg_rows && n_jobs < 64; r0 += half_rows) {
        jobs[n_jobs++] = StripJob{seg_start, r0, std::min(half_rows, seg_rows - r0), seg_y, seg_ldy};
      }
    }
  }

  VoltaPrefillOverlapPool* ov_raw = can_overlap ? get_volta_prefill_overlap() : nullptr;
  if (!can_overlap) drain_prefill_overlap_if_pending(stream, d_scratch);
  const bool pf_hit = (ov_raw != nullptr && n_jobs >= 1 && n_jobs < 64 &&
                       ov_raw->pf_w == d_w && ov_raw->pf_scratch == d_scratch &&
                       ov_raw->pf_K == K && ov_raw->pf_vtype == VTYPE &&
                       jobs[0].seg_start == 0 && jobs[0].r0 == 0 && ov_raw->pf_rows == jobs[0].n_strip);
  if (ov_raw != nullptr && ov_raw->pf_w != nullptr && !pf_hit) {
    // Safety barrier: wait for any stale cross-op prefetch targeting `d_scratch` before overwriting it.
    if (ov_raw->pf_scratch == d_scratch) {
      (void)cudaStreamWaitEvent(stream, ov_raw->ev_up[0], 0);
    }
    ov_raw->pf_w = nullptr;
  }
  VoltaPrefillOverlapPool* ov = (ov_raw && (n_jobs >= 2 || pf_hit) && n_jobs < 64) ? ov_raw : nullptr;
  static const bool pf_prof_lin = []() {
    const char* e = std::getenv("VXD_PROFILE_PREFILL");
    return e && e[0] == '1';
  }();
  static int pf_prof_printed = 0;
  if (ov) {
    __half* buf[2] = {d_w_f16, d_w_f16 + static_cast<size_t>(half_rows) * K};
    if (pf_hit) {
      ov->pf_w = nullptr;
    } else {
      (void)cudaEventRecord(ov->ev_start, stream);
      (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_start, 0);
    }
    bool cublas_ok_any = false;
    for (int i = 0; i < n_jobs; ++i) {
      const auto& jb = jobs[i];
      const int pp = i & 1;
      if (!(i == 0 && pf_hit)) {
        if (i >= 2) (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_gm[pp], 0);
        const int total_tiles = ((jb.n_strip + 7) >> 3) * nb;
        const int up_grid = std::min(320, (total_tiles + 7) / 8);
        vtq_gpu::k_unpack_vtq_strip_f16<VTYPE><<<up_grid, 256, 0, ov->unpack_stream>>>(
            d_w, N_total, jb.seg_start + jb.r0, jb.n_strip, K, buf[pp], is_qp);
        (void)cudaEventRecord(ov->ev_up[pp], ov->unpack_stream);
      }
      (void)cudaStreamWaitEvent(stream, ov->ev_up[pp], 0);
      const bool cb = dynamic_cublas().gemm_f16_tn_f32(stream, jb.n_strip, M, K, alpha, buf[pp], K, d_x_rot_qp_f16, K, beta,
                                                       jb.seg_y + jb.r0, jb.seg_ldy);
      cublas_ok_any = cublas_ok_any || cb;
      if (!cb) {
        const dim3 grid(static_cast<unsigned>((jb.n_strip + 127) / 128),
                        static_cast<unsigned>((M + 127) / 128));
        k_wmma_gemm_f16_sm70<<<grid, 256, smem_bytes, stream>>>(
            buf[pp], jb.n_strip, K, d_x_rot_qp_f16, M, jb.seg_y + jb.r0, jb.seg_ldy, accumulate);
      }
      (void)cudaEventRecord(ov->ev_gm[pp], stream);
    }
    if (pf_prof_lin && pf_prof_printed < 8) {
      ++pf_prof_printed;
      std::printf("[PF-LIN] ov=YES pf_hit=%d cublas=%d N=%d K=%d M=%d nseg=%d half_rows=%d n_jobs=%d scratch=%.1fMiB\n",
                  pf_hit ? 1 : 0, cublas_ok_any ? 1 : 0, N_total, K, M, out_segs.nseg, half_rows, n_jobs, scratch_bytes / 1048576.0);
    }
    return;
  }

  bool cublas_ok_seq = false;
  int seq_strips = 0;
  for (int s = 0; s < out_segs.nseg; ++s) {
    const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
    const int seg_rows = out_segs.end_row[s] - seg_start;
    float* seg_y = out_segs.y[s];
    const int seg_ldy = out_segs.ldy[s];
    if (!seg_y || seg_rows <= 0) continue;

    for (int r0 = 0; r0 < seg_rows; r0 += max_rows) {
      ++seq_strips;
      const int n_strip = std::min(max_rows, seg_rows - r0);
      const int total_tiles = ((n_strip + 7) >> 3) * nb;
      const int up_grid = std::min(2048, (total_tiles + 7) / 8);
      vtq_gpu::k_unpack_vtq_strip_f16<VTYPE><<<up_grid, 256, 0, stream>>>(
          d_w, N_total, seg_start + r0, n_strip, K, d_w_f16, is_qp);
      const bool cb = dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, alpha, d_w_f16, K, d_x_rot_qp_f16, K, beta,
                                                       seg_y + r0, seg_ldy);
      cublas_ok_seq = cublas_ok_seq || cb;
      if (!cb) {
        const dim3 grid(static_cast<unsigned>((n_strip + 127) / 128),
                        static_cast<unsigned>((M + 127) / 128));
        k_wmma_gemm_f16_sm70<<<grid, 256, smem_bytes, stream>>>(
            d_w_f16, n_strip, K, d_x_rot_qp_f16, M, seg_y + r0, seg_ldy, accumulate);
      }
    }
  }
  if (pf_prof_lin && pf_prof_printed < 8) {
    ++pf_prof_printed;
    std::printf("[PF-LIN] ov=NO  cublas=%d N=%d K=%d M=%d nseg=%d max_rows=%d half_rows=%d strips=%d scratch=%.1fMiB\n",
                cublas_ok_seq ? 1 : 0, N_total, K, M, out_segs.nseg, max_rows, half_rows, seq_strips, scratch_bytes / 1048576.0);
  }
}

template <int VTYPE>
inline void launch_vtq_qp_imma_sm86_typed(cudaStream_t stream, const uint8_t* d_w_qp, int N, int K,
                                          const FitqAct128* d_xq, int M,
                                          const OutSeg4& out_segs, bool accumulate) {
  static std::atomic<uint64_t> imma_c100_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (imma_c100_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                              cap_st == cudaStreamCaptureStatusNone)) {
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, 1, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, 1, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, 2, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, 2, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (dev_bit != 0ull) imma_c100_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  const int sms = current_device_sms();
  const int n_tiles_64 = (N + 63) / 64;
  const int nb = K >> 7;
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  const int target_ctas = 5 * sms;
  if (N <= VoltaSplitKScratch::kMaxRows && nb >= 16 && n_tiles_64 < target_ctas) {
    const auto sc = get_volta_splitk_scratch(stream);
    if (sc.d_ws && sc.d_cnt) {
      const int max_s = std::min(VoltaSplitKScratch::kMaxSplits, std::max(1, nb / 8));
      S = std::min(max_s, std::max(1, (target_ctas + n_tiles_64 / 2) / std::max(1, n_tiles_64)));
      d_ws = sc.d_ws;
      d_cnt = sc.d_cnt;
    }
  }
  const bool aligned8 = ((N & 7) == 0);
  const auto* xq_v = reinterpret_cast<const vtq_gpu::VtqAct128*>(d_xq);
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int mn = std::min(16, M - m0);
    const auto* x_sub = xq_v + static_cast<size_t>(m0) * nb;
    OutSeg4 sub_segs = out_segs;
    for (int s = 0; s < sub_segs.nseg; ++s) {
      if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
    }
    auto run_np = [&]<int NP>() {
      if (S <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, NP, OutSeg4, false, true><<<n_tiles_64, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, NP, OutSeg4, false, false><<<n_tiles_64, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, NP, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, NP, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        }
      }
    };
    if (mn <= 8) run_np.template operator()<1>();
    else run_np.template operator()<2>();
  }
}

template <int VTYPE>
inline void launch_vtq_qp_imma_64x64_sm86_typed(cudaStream_t stream, const uint8_t* d_w_qp, int N, int K,
                                                const FitqAct128* d_xq, int M,
                                                const OutSeg4& out_segs, bool accumulate) {
  static std::atomic<uint64_t> imma64_c100_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (imma64_c100_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                              cap_st == cudaStreamCaptureStatusNone)) {
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (dev_bit != 0ull) imma64_c100_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  const int n_tiles = (N + 63) / 64;
  const int m_tiles = (M + 63) / 64;
  const int base_ctas = n_tiles * m_tiles;
  const int sms = current_device_sms();
  const int nb = K >> 7;
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  if (base_ctas > 0 && base_ctas < 3 * sms && base_ctas <= VoltaSplitKScratch::kMaxTiles && nb >= 16) {
    const auto sc = get_volta_splitk_scratch(stream);
    if (sc.d_ws && sc.d_cnt) {
      const size_t per_split_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
      const int max_ws_s = (per_split_elems > 0) ? static_cast<int>(sc.ws_elems / per_split_elems) : 1;
      const int max_s = std::min({4, nb / 8, max_ws_s});
      if (max_s >= 2) {
        auto wave_eff = [&](int g) {
          const int c = base_ctas * g;
          const int waves = (c + sms - 1) / sms;
          return static_cast<double>(c) / static_cast<double>(waves * sms);
        };
        int best_s = 1;
        double best_score = wave_eff(1) * (base_ctas >= 2 * sms ? 1.0 : (base_ctas >= sms ? 0.85 : 0.65));
        for (int g = 2; g <= max_s; ++g) {
          const int c = base_ctas * g;
          const double eff = wave_eff(g);
          const double score = eff * (c >= 3 * sms ? 1.08 : (c >= 2 * sms ? 1.03 : 0.92)) - 0.015 * (g - 1);
          if (score > best_score + 0.03) {
            best_score = score;
            best_s = g;
            if (c >= 3 * sms && eff >= 0.90) break;
          }
        }
        if (best_s > 1) {
          S = best_s;
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
        }
      }
    }
  }
  const auto* xq_v = reinterpret_cast<const vtq_gpu::VtqAct128*>(d_xq);
  const bool aligned8 = ((N & 7) == 0);
  if (S > 1) {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(S));
    if (aligned8) {
      vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, M, out_segs, accumulate, S, d_ws, d_cnt);
    } else {
      vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, false, true><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, M, out_segs, accumulate, S, d_ws, d_cnt);
    }
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles));
    if (aligned8) {
      vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, M, out_segs, accumulate);
    } else {
      vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, false, false><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, M, out_segs, accumulate);
    }
  }
}

inline bool device_supports_sm120a_fp4(cudaStream_t stream = nullptr) {
  return (current_device_cc_major() >= 12) && vx::gpu::compiled_binary_has_sm120a_fp4(stream);
}

inline int bxd_w4a4_mode() {
  static const int mode = []() {
    const char* e = std::getenv("BXD_W4A4_MODE");
    if (!e || e[0] == '\0') return 1;
    return std::atoi(e);
  }();
  return mode;
}

inline bool bxd_mxfp8_native_gemm() {
  static const bool on = []() {
    const char* e = std::getenv("BXD_MXFP8_NATIVE");
    if (!e || e[0] == '\0') return true;
    return std::atoi(e) != 0;
  }();
  return on;
}

inline bool bxd_mxfp8_vtq_prefill() {
  static const bool on = []() {
    const char* e = std::getenv("BXD_MXFP8_VTQ_PREFILL");
    if (!e || e[0] == '\0') return true;
    return std::atoi(e) != 0;
  }();
  return on;
}

inline int bxd_mxfp8_vtq_min_m() {
  static const int min_m = []() {
    const char* e = std::getenv("BXD_MXFP8_VTQ_MIN_M");
    if (!e || e[0] == '\0') return 257;
    return std::max(32, std::atoi(e));
  }();
  return min_m;
}

template <int VTYPE>
inline void launch_vtq_qp_m1_dp4a_sm80_typed(cudaStream_t stream, const uint8_t* d_w_qp, int N, int K,
                                             const FitqAct128* d_xq,
                                             const OutSeg4& out_segs, bool accumulate) {
  static std::atomic<uint64_t> m1_attr_mask{0};
  const uint64_t dev_bit = current_cuda_dev_bit();
  if (dev_bit == 0ull || (m1_attr_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                              cap_st == cudaStreamCaptureStatusNone)) {
      constexpr int kM1Carveout =
          (VTYPE == vx::quant::vtq::kVTQ_T3P5 || VTYPE == vx::quant::vtq::kVTQ_T4) ? 50 : 0;
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_dp4a_sm80<VTYPE, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, kM1Carveout);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_dp4a_sm80<VTYPE, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, kM1Carveout);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_dp4a_sm80<VTYPE, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, kM1Carveout);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_dp4a_sm80<VTYPE, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, kM1Carveout);
      if (dev_bit != 0ull) m1_attr_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  const int sms = current_device_sms();
  const int n_tiles_32 = (N + 31) / 32;
  const int nb = K >> 7;
  const int nb_split = (sms >= 100) ? std::max(1, nb / 4) : std::max(1, nb / 8);
  int S1 = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  static const int wave_mult_ov = []() {
    const char* e = std::getenv("VXD_VTQ_M1_WAVE_MULT");
    return (e && *e) ? std::max(1, std::atoi(e)) : 0;
  }();
  const int wave_m1 = (wave_mult_ov > 0)
                          ? (wave_mult_ov * sms)
                          : ((sms >= 100) ? ((K >= 16384) ? (4 * sms) : (3 * sms))
                                          : ((K >= 16384) ? (6 * sms) : (5 * sms)));
  const int min_nb = (sms >= 100) ? 8 : 16;
  const int max_s_cap = (sms >= 100) ? 8 : VoltaSplitKScratch::kMaxSplits;
  if (N <= VoltaSplitKScratch::kMaxRows && nb >= min_nb && nb_split >= 2 && n_tiles_32 < wave_m1) {
    const auto sc = get_volta_splitk_scratch(stream);
    if (sc.d_ws && sc.d_cnt && N <= sc.max_rows && n_tiles_32 <= sc.max_tiles) {
      const int max_s = std::min({max_s_cap, sc.max_splits, nb_split});
      const int want_s = std::min(max_s, std::max(1, (wave_m1 + n_tiles_32 / 2) / std::max(1, n_tiles_32)));
      if (want_s > 1 && static_cast<size_t>(want_s) * static_cast<size_t>(N) <= sc.ws_elems) {
        S1 = want_s;
        d_ws = sc.d_ws;
        d_cnt = sc.d_cnt;
      }
    }
  }
  const bool aligned8 = ((N & 7) == 0);
  const auto* xq_v = reinterpret_cast<const vtq_gpu::VtqAct128*>(d_xq);
  if (S1 <= 1) {
    if (aligned8) {
      vtq_gpu::k_vtq_qp_m1_dp4a_sm80<VTYPE, OutSeg4, false, true><<<n_tiles_32, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, out_segs, accumulate, 1, nullptr, nullptr);
    } else {
      vtq_gpu::k_vtq_qp_m1_dp4a_sm80<VTYPE, OutSeg4, false, false><<<n_tiles_32, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, out_segs, accumulate, 1, nullptr, nullptr);
    }
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles_32), static_cast<unsigned>(S1));
    if (aligned8) {
      vtq_gpu::k_vtq_qp_m1_dp4a_sm80<VTYPE, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, out_segs, accumulate, S1, d_ws, d_cnt);
    } else {
      vtq_gpu::k_vtq_qp_m1_dp4a_sm80<VTYPE, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, out_segs, accumulate, S1, d_ws, d_cnt);
    }
  }
}

template <int VTYPE>
inline void dispatch_vtq_linear_typed(cudaStream_t stream, const uint8_t* d_w, int N, int K,
                                      const FitqAct128* d_xq, const float* d_x_rot,
                                      const __half* d_x_rot_qp_f16,
                                      int M, const OutSeg4& out_segs, bool accumulate,
                                      bool exact_fp32, bool allow_tc, bool force_wmma_fp16,
                                      void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0,
                                      bool is_qp = false, bool allow_adapair = true,
                                      bool pre_quant_ada_fp8 = false) {
  if (N <= 0 || M <= 0) return;
  if (allow_adapair && is_qp && !force_wmma_fp16 && vx::arch::ada::device_uses_adapair_s8(-1, stream)) {
    if ((exact_fp32 || (!pre_quant_ada_fp8 && d_xq == nullptr) || (!allow_tc && M > 1)) && d_x_rot != nullptr) {
      const int grid = (N + 7) / 8;
      vx::arch::ada::k_adapair_exact_fp32_gemv<VTYPE, OutSeg4><<<grid, 256, 0, stream>>>(
          d_w, N, K, d_x_rot, M, out_segs, accumulate);
      return;
    }
    if (d_xq != nullptr || pre_quant_ada_fp8) {
      if (M >= 128 && d_w_unpack_scratch != nullptr) {
        drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
      }
      const auto sc = get_volta_splitk_scratch(stream);
      vx::arch::ada::launch_adapair_s8_linear_sm89<VTYPE, OutSeg4>(
          stream, d_w, N, K, reinterpret_cast<const vx::arch::ada::AdapairAct128*>(d_xq), M,
          out_segs, accumulate, sc.d_ws, sc.d_cnt, sc.max_splits, sc.max_rows, sc.ws_elems,
          d_w_unpack_scratch, unpack_scratch_bytes, sc.max_tiles, pre_quant_ada_fp8);
      return;
    }
  }
  fitq_sp_last_dispatch_ref() = FitqSpDispatchDiag{};
  if (exact_fp32) {
    const int grid = (N + 7) / 8;
    vtq_gpu::k_vtq_exact_fp32_gemv<VTYPE, OutSeg4><<<grid, 256, 0, stream>>>(
        d_w, N, K, d_x_rot, M, out_segs, accumulate, is_qp);
    return;
  }
  if (allow_tc) {
    const int cc = current_device_cc();
    // 1) Blackwell sm_120a 5th-gen 185-TFLOPS full-rate MXFP8 VTQ prefill / large-batch GEMM (works with d_x_rot_qp_f16 OR zero-extra-VRAM d_xq!)
    if (!force_wmma_fp16 && M >= bxd_mxfp8_vtq_min_m() && d_w_unpack_scratch != nullptr &&
        (K & 127) == 0 && device_supports_sm120a_fp4(stream) && bxd_mxfp8_vtq_prefill() &&
        (d_x_rot_qp_f16 != nullptr || (is_qp && d_xq != nullptr))) {
      drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
      if (mxfp8_gpu::launch_vtq_mxfp8_prefill_sm120<VTYPE, OutSeg4>(
              stream, d_w, N, K, d_x_rot_qp_f16, M, out_segs, accumulate,
              d_w_unpack_scratch, unpack_scratch_bytes, is_qp,
              reinterpret_cast<const vtq_gpu::VtqAct128*>(d_xq))) {
        return;
      }
    }
    if (cc >= 75 && !force_wmma_fp16 && is_qp && d_xq != nullptr) {
      if (M == 1) {
        launch_vtq_qp_m1_dp4a_sm80_typed<VTYPE>(stream, d_w, N, K, d_xq, out_segs, accumulate);
        return;
      }
      if (M <= 32) {
        launch_vtq_qp_imma_sm86_typed<VTYPE>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
      } else {
        launch_vtq_qp_imma_64x64_sm86_typed<VTYPE>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
      }
      return;
    }
    if ((force_wmma_fp16 || cc >= 70) && d_x_rot_qp_f16 != nullptr) {
      const int unpack_min_m = (cc == 70 && is_qp) ? vtq_sm70_unpack_min_m() : 32;
      if (M >= unpack_min_m && d_w_unpack_scratch != nullptr) {
        if (!force_wmma_fp16 && M >= bxd_mxfp8_vtq_min_m() && device_supports_sm120a_fp4(stream) &&
            bxd_mxfp8_vtq_prefill() && (K & 127) == 0) {
          drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
          if (mxfp8_gpu::launch_vtq_mxfp8_prefill_sm120<VTYPE, OutSeg4>(
                  stream, d_w, N, K, d_x_rot_qp_f16, M, out_segs, accumulate,
                  d_w_unpack_scratch, unpack_scratch_bytes, is_qp)) {
            return;
          }
        }
        if (unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128) {
          launch_vtq_wmma_prefill_sm70_typed<VTYPE>(
              stream, d_w, N, K, d_x_rot_qp_f16, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, is_qp);
          return;
        }
      }
      if (is_qp) {
        launch_vtq_qp_tc_sm70_typed<VTYPE>(stream, d_w, N, K, d_x_rot_qp_f16, M, out_segs, accumulate);
        return;
      }
      if (d_w_unpack_scratch != nullptr &&
          unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128) {
        launch_vtq_wmma_prefill_sm70_typed<VTYPE>(
            stream, d_w, N, K, d_x_rot_qp_f16, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, false);
        return;
      }
    }
  }
  const int n_rg = (N + 7) / 8;
  const int grid = (n_rg + 7) / 8;
  vtq_gpu::k_vtq_dp4a_gemv<VTYPE, OutSeg4><<<grid, 256, 0, stream>>>(
      d_w, N, K, reinterpret_cast<const vtq_gpu::VtqAct128*>(d_xq), M, out_segs, accumulate, is_qp);
}

inline bool launch_generic_cublas_prefill(
    cudaStream_t stream, uint32_t type,
    const uint8_t* d_w, size_t rb, int N, int K,
    const float* d_x, int ldx, int M,
    const OutSeg4& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes) {
  if (M < 16 || N <= 0 || K <= 0 || (K & 7) != 0 || !d_scratch || scratch_bytes == 0) return false;
  const bool supported =
      (type == static_cast<uint32_t>(vx::GgmlType::F16) ||
       type == static_cast<uint32_t>(vx::GgmlType::BF16) ||
       ggml_blk32_bytes(type) > 0u || ggml_blk256_bytes(type) > 0u);
  if (!supported) return false;
  if (ggml_blk32_bytes(type) > 0u && (K & 31) != 0) return false;
  if (ggml_blk256_bytes(type) > 0u && (K & 255) != 0) return false;

  auto overlaps = [](const void* a, size_t ab, const void* b, size_t bb) -> bool {
    if (!a || !b || ab == 0 || bb == 0) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return (a0 < b0 + bb) && (b0 < a0 + ab);
  };
  const size_t x_in_bytes = static_cast<size_t>(M) * static_cast<size_t>(ldx) * sizeof(float);
  if (overlaps(d_scratch, scratch_bytes, d_x, x_in_bytes)) return false;
  for (int s = 0; s < out_segs.nseg; ++s) {
    if (!out_segs.y[s]) continue;
    const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(out_segs.ldy[s]) * sizeof(float);
    if (overlaps(d_scratch, scratch_bytes, out_segs.y[s], y_bytes)) return false;
  }

  const size_t row_f16_bytes = static_cast<size_t>(K) * sizeof(__half);
  const size_t min_w_bytes = 64u * row_f16_bytes;
  const size_t min_x_bytes = ((16u * row_f16_bytes + 255u) & ~size_t(255u));
  if (scratch_bytes < min_w_bytes + min_x_bytes) return false;
  if (!dynamic_cublas().available()) return false;

  const size_t full_x_bytes = ((static_cast<size_t>(M) * row_f16_bytes + 255u) & ~size_t(255u));
  int m_chunk = M;
  size_t x_bytes = full_x_bytes;
  if (full_x_bytes + min_w_bytes > scratch_bytes) {
    const size_t w_reserve = std::max(min_w_bytes, std::min(scratch_bytes / 2u, 1024u * row_f16_bytes));
    const size_t x_budget = (scratch_bytes > w_reserve) ? (scratch_bytes - w_reserve) : 0u;
    m_chunk = static_cast<int>(x_budget / row_f16_bytes);
    if (m_chunk < 16) return false;
    x_bytes = ((static_cast<size_t>(m_chunk) * row_f16_bytes + 255u) & ~size_t(255u));
    if (x_bytes + min_w_bytes > scratch_bytes) return false;
  }
  const int max_strip_rows = static_cast<int>((scratch_bytes - x_bytes) / row_f16_bytes) & ~7;
  if (max_strip_rows < 64) return false;

  drain_prefill_overlap_if_pending(stream, d_scratch);
  __half* d_x_f16 = static_cast<__half*>(d_scratch);
  __half* d_w_f16 = reinterpret_cast<__half*>(static_cast<uint8_t*>(d_scratch) + x_bytes);
  const float beta = accumulate ? 1.0f : 0.0f;
  const int nb_jobs = (ggml_blk256_bytes(type) > 0u)
                          ? (K >> 8)
                          : ((ggml_blk32_bytes(type) > 0u) ? (K >> 5) : ((K + 127) >> 7));

  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mn = std::min(m_chunk, M - m0);
    const float* x_sub = d_x + static_cast<size_t>(m0) * ldx;
    const size_t tot_x = static_cast<size_t>(mn) * static_cast<size_t>(K);
    const unsigned cast_grid = static_cast<unsigned>(std::min<size_t>(2048u, (tot_x + 255u) / 256u));
    k_cast_f32_to_f16<<<cast_grid, 256, 0, stream>>>(x_sub, ldx, mn, K, d_x_f16);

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
        const int up_grid = std::min(2048, (n_strip * nb_jobs + 7) / 8);
        launch_dequant_generic_strip_f16(stream, type, up_grid,
                                         d_w + static_cast<size_t>(seg_start + r0) * rb, rb, n_strip, K, d_w_f16);
        if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, mn, K, 1.0f, d_w_f16, K,
                                              d_x_f16, K, beta, seg_y_m + r0, seg_ldy)) {
          launch_generic_typed_gemv(stream, type, d_w + static_cast<size_t>(seg_start + r0) * rb, rb,
                                    n_strip, K, x_sub, ldx, mn,
                                    OutSeg4::single(seg_y_m + r0, n_strip, seg_ldy), accumulate);
        }
      }
      const int tail = seg_rows - n_aligned;
      if (tail > 0) {
        launch_generic_typed_gemv(stream, type, d_w + static_cast<size_t>(seg_start + n_aligned) * rb, rb,
                                  tail, K, x_sub, ldx, mn,
                                  OutSeg4::single(seg_y_m + n_aligned, tail, seg_ldy), accumulate);
      }
    }
  }
  return true;
}

inline void prefetch_nvfp4_strip0_cuda(cudaStream_t stream, const uint8_t* d_w, int N_total, int K,
                                       int max_strip_rows, void* d_scratch, size_t scratch_bytes, bool is_sp) {
  if (!d_w || !d_scratch || N_total <= 0 || K <= 0 || (K & 63) != 0) return;
  if (device_supports_sm120a_fp4(stream) && bxd_w4a4_mode() != 0 && is_sp && (K & 127) == 0 && (N_total & 7) == 0) return;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) return;
  VoltaPrefillOverlapPool* ov = get_volta_prefill_overlap();
  if (!ov) return;
  const int half_rows = static_cast<int>((scratch_bytes / 2) / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  if (half_rows < 1024) return;
  const int n_strip = std::min({N_total, max_strip_rows > 0 ? max_strip_rows : N_total, half_rows});
  if (n_strip <= 0) return;
  (void)cudaEventRecord(ov->ev_start, stream);
  (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_start, 0);
  const int nb = K >> 6;
  const int total_tiles = ((n_strip + 7) >> 3) * nb;
  const int up_grid = std::min(512, (total_tiles + 7) / 8);
  nvfp4_gpu::k_unpack_nvfp4_strip_f16_sm120<<<up_grid, 256, 0, ov->unpack_stream>>>(
      d_w, N_total, 0, n_strip, K, static_cast<__half*>(d_scratch), is_sp);
  (void)cudaEventRecord(ov->ev_up[0], ov->unpack_stream);
  ov->pf_w = d_w;
  ov->pf_scratch = d_scratch;
  ov->pf_rows = n_strip;
  ov->pf_K = K;
  ov->pf_vtype = vx::quant::nvfp4::kTypeNVFP4;
}

inline bool launch_nvfp4_prefill_sm120(cudaStream_t stream, const uint8_t* d_w, int N_total, int K,
                                       const __half* d_x_f16, int M,
                                       const OutSeg4& out_segs, bool accumulate,
                                       void* d_scratch, size_t scratch_bytes, bool is_sp) {
  const int max_rows = static_cast<int>(scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  const int half_rows = static_cast<int>((scratch_bytes / 2) / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  if (max_rows < 128 || !d_x_f16) return false;
  // Require 8-row alignment per segment for cuBLAS `gemm_f16_tn_f32`:
  for (int s = 0; s < out_segs.nseg; ++s) {
    const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
    const int seg_rows = out_segs.end_row[s] - seg_start;
    if (out_segs.y[s] && seg_rows > 0 && ((seg_rows & 7) != 0 || (out_segs.ldy[s] & 7) != 0)) return false;
  }
  __half* d_w_f16 = static_cast<__half*>(d_scratch);
  const int nb = K >> 6;
  const float beta = accumulate ? 1.0f : 0.0f;

  struct StripJob { int seg_start; int r0; int n_strip; float* seg_y; int seg_ldy; float alpha; };
  StripJob jobs[64];
  int n_jobs = 0;
  bool can_overlap = (half_rows >= 1024);
  if (can_overlap) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      can_overlap = false;
    }
  }
  if (can_overlap) {
    for (int s = 0; s < out_segs.nseg && n_jobs < 64; ++s) {
      const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
      const int seg_rows = out_segs.end_row[s] - seg_start;
      float* seg_y = out_segs.y[s];
      const int seg_ldy = out_segs.ldy[s];
      if (!seg_y || seg_rows <= 0) continue;
      for (int r0 = 0; r0 < seg_rows && n_jobs < 64; r0 += half_rows) {
        jobs[n_jobs++] = StripJob{seg_start, r0, std::min(half_rows, seg_rows - r0), seg_y, seg_ldy, out_segs.scale[s]};
      }
    }
  }

  VoltaPrefillOverlapPool* ov_raw = can_overlap ? get_volta_prefill_overlap() : nullptr;
  const bool pf_hit = (ov_raw != nullptr && n_jobs >= 1 && n_jobs < 64 &&
                       ov_raw->pf_w == d_w && ov_raw->pf_scratch == d_scratch &&
                       ov_raw->pf_K == K && ov_raw->pf_vtype == vx::quant::nvfp4::kTypeNVFP4 &&
                       jobs[0].seg_start == 0 && jobs[0].r0 == 0 && ov_raw->pf_rows == jobs[0].n_strip);
  if (ov_raw != nullptr && ov_raw->pf_w != nullptr && !pf_hit) {
    if (ov_raw->pf_scratch == d_scratch) {
      (void)cudaStreamWaitEvent(stream, ov_raw->ev_up[0], 0);
    }
    ov_raw->pf_w = nullptr;
  }
  VoltaPrefillOverlapPool* ov = (ov_raw && (n_jobs >= 2 || pf_hit) && n_jobs < 64) ? ov_raw : nullptr;
  if (ov) {
    __half* buf[2] = {d_w_f16, d_w_f16 + static_cast<size_t>(half_rows) * K};
    if (pf_hit) {
      ov->pf_w = nullptr;
    } else {
      (void)cudaEventRecord(ov->ev_start, stream);
      (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_start, 0);
    }
    for (int i = 0; i < n_jobs; ++i) {
      const auto& jb = jobs[i];
      const int pp = i & 1;
      if (!(i == 0 && pf_hit)) {
        if (i >= 2) (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_gm[pp], 0);
        const int total_tiles = ((jb.n_strip + 7) >> 3) * nb;
        const int up_grid = std::min(512, (total_tiles + 7) / 8);
        nvfp4_gpu::k_unpack_nvfp4_strip_f16_sm120<<<up_grid, 256, 0, ov->unpack_stream>>>(
            d_w, N_total, jb.seg_start + jb.r0, jb.n_strip, K, buf[pp], is_sp);
        (void)cudaEventRecord(ov->ev_up[pp], ov->unpack_stream);
      }
      (void)cudaStreamWaitEvent(stream, ov->ev_up[pp], 0);
      const bool cb = dynamic_cublas().gemm_f16_tn_f32(stream, jb.n_strip, M, K, jb.alpha, buf[pp], K, d_x_f16, K, beta,
                                                       jb.seg_y + jb.r0, jb.seg_ldy);
      (void)cudaEventRecord(ov->ev_gm[pp], stream);
      if (!cb) return false;
    }
    return true;
  }

  for (int s = 0; s < out_segs.nseg; ++s) {
    const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
    const int seg_rows = out_segs.end_row[s] - seg_start;
    float* seg_y = out_segs.y[s];
    const int seg_ldy = out_segs.ldy[s];
    if (!seg_y || seg_rows <= 0) continue;
    for (int r0 = 0; r0 < seg_rows; r0 += max_rows) {
      const int n_strip = std::min(max_rows, seg_rows - r0);
      const int total_tiles = ((n_strip + 7) >> 3) * nb;
      const int up_grid = std::min(2048, (total_tiles + 7) / 8);
      nvfp4_gpu::k_unpack_nvfp4_strip_f16_sm120<<<up_grid, 256, 0, stream>>>(
          d_w, N_total, seg_start + r0, n_strip, K, d_w_f16, is_sp);
      if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, out_segs.scale[s], d_w_f16, K, d_x_f16, K, beta,
                                            seg_y + r0, seg_ldy)) {
        return false;
      }
    }
  }
  return true;
}

inline void dispatch_nvfp4_linear_sm120(cudaStream_t stream, const uint8_t* d_w, int N, int K,
                                        const float* d_x, int ldx, const __half* d_x_f16,
                                        int M, const OutSeg4& out_segs, bool accumulate,
                                        bool exact_fp32, bool allow_tc,
                                        void* d_w_unpack_scratch, size_t unpack_scratch_bytes,
                                        bool is_sp, bool prefer_two_term = false,
                                        bool pre_quant_nvfp4 = false,
                                        bool force_wmma_fp16 = false,
                                        bool pre_quant_ada_fp8 = false) {
  if (N <= 0 || M <= 0) return;
  if (exact_fp32 || !allow_tc || (K & 63) != 0) {
    const int grid = (N + 7) / 8;
    nvfp4_gpu::k_nvfp4_exact_fp32_gemv<OutSeg4><<<grid, 256, 0, stream>>>(
        d_w, N, K, d_x, ldx, M, out_segs, accumulate, is_sp);
    return;
  }
  const int cc_maj = current_device_cc_major();
  const int w4a4_mode = bxd_w4a4_mode();
  if (!force_wmma_fp16 && device_supports_sm120a_fp4(stream) && w4a4_mode != 0 && is_sp && M > 32 && (K & 127) == 0 && (N & 7) == 0 &&
      d_w_unpack_scratch != nullptr) {
    drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
    const bool two_term = (w4a4_mode == 3) || (w4a4_mode == 1 && prefer_two_term);
    if (nvfp4_w4a4::launch_nvfp4_w4a4_gemm_sm120(
            stream, d_w, N, K, d_x_f16, d_x, ldx, M, out_segs, accumulate,
            d_w_unpack_scratch, unpack_scratch_bytes, two_term, pre_quant_nvfp4, exact_fp32)) {
      return;
    }
  }
#if defined(CX_ARCH_PACK_HOPPER)
  if (!force_wmma_fp16 && current_device_cc() == 90 && (!is_sp || M >= 65)) {
    vx::arch::hopper::HopperOutSeg4 hseg{};
    hseg.nseg = out_segs.nseg;
    for (int s = 0; s < 4; ++s) {
      hseg.y[s] = out_segs.y[s];
      hseg.end_row[s] = out_segs.end_row[s];
      hseg.ldy[s] = out_segs.ldy[s];
      hseg.scale[s] = out_segs.scale[s];
    }
    if (M >= 16 && (K & 127) == 0 && d_w_unpack_scratch != nullptr) {
      drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
    }
    if (vx::arch::hopper::hopper_launch_nvfp4_w4a8_linear(
            d_w, static_cast<size_t>(K >> 6) * 36u, N, K, d_x, ldx, d_x_f16, M,
            hseg, accumulate, is_sp, d_w_unpack_scratch, unpack_scratch_bytes, stream)) {
      return;
    }
  }
#endif
#if defined(CX_ARCH_PACK_ADA)
  if (!force_wmma_fp16 && !device_supports_sm120a_fp4(stream) && (K & 127) == 0 && d_w_unpack_scratch != nullptr) {
    const auto ada_tel = vx::arch::ada::query_ada_telemetry(-1, stream);
    const auto& ada_env = vx::arch::ada::cached_ada_env_config();
    const int fp8_min_m = vx::arch::ada::plan_nvfp4_fp8_min_m(ada_tel, ada_env);
    if (M >= fp8_min_m && ada_tel.is_ada_exact() && ada_tel.compiled_has_fp8) {
      drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
      if (vx::arch::ada::launch_ada_nvfp4_fp8_gemm(
              stream, d_w, N, K, d_x_f16, d_x, ldx, M, out_segs, accumulate,
              d_w_unpack_scratch, unpack_scratch_bytes, is_sp, pre_quant_ada_fp8)) {
        return;
      }
    }
  }
#endif
  if (d_x_f16 == nullptr) {
    const int grid = (N + 7) / 8;
    nvfp4_gpu::k_nvfp4_exact_fp32_gemv<OutSeg4><<<grid, 256, 0, stream>>>(
        d_w, N, K, d_x, ldx, M, out_segs, accumulate, is_sp);
    return;
  }
  const int cublas_min_m = is_sp ? 65 : 33;
  if (M >= cublas_min_m && d_w_unpack_scratch != nullptr &&
      unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128) {
    if (launch_nvfp4_prefill_sm120(stream, d_w, N, K, d_x_f16, M, out_segs, accumulate,
                                   d_w_unpack_scratch, unpack_scratch_bytes, is_sp)) {
      return;
    }
  }
  if (is_sp && (M == 1 || cc_maj >= 8)) {
    const int dev = vx::gpu::current_device_ordinal();
    static vx::gpu::PerDeviceOnce nvfp4_attrs_done;
    if (nvfp4_attrs_done.needs_init(dev, stream)) {
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_m1_sm120<OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 0);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_m1_sm120<OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 0);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 1, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 1, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 1, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 1, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 2, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 2, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 2, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 2, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      nvfp4_attrs_done.mark_done(dev);
    }
#if defined(VX_HAVE_HOPPER_DECODE_SM90_CUH)
    if (current_device_cc() == 90) {
      static vx::gpu::PerDeviceOnce hopper_nvfp4_attrs_done;
      if (hopper_nvfp4_attrs_done.needs_init(dev, stream)) {
        (void)cudaFuncSetAttribute(vx::arch::hopper::k_hopper_nvfp4_sp_m1_sm90<OutSeg4, 0, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        (void)cudaFuncSetAttribute(vx::arch::hopper::k_hopper_nvfp4_sp_m1_sm90<OutSeg4, 1, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        (void)cudaFuncSetAttribute(vx::arch::hopper::k_hopper_nvfp4_sp_m1_sm90<OutSeg4, 2, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        (void)cudaFuncSetAttribute(vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 1, false, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 1, true, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 2, false, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 2, true, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 4, false, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 4, true, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        hopper_nvfp4_attrs_done.mark_done(dev);
      }
    }
#endif
    const int sms = current_device_sms();
    const int n_tiles_64 = (N + 63) / 64;
    const int n_tiles_32 = (N + 31) / 32;
    const int nb = K >> 6;
    const int nb_split = (nb >= 16) ? ((nb + 7) >> 3) : ((nb + 3) >> 2);
    int S = 1;
    int sc_max_toks = VoltaSplitKScratch::kMaxToks;
    float* d_ws = nullptr;
    unsigned int* d_cnt = nullptr;
    const int target_ctas_tc = (cc_maj >= 8)
                                   ? ((current_device_cc() == 90)
                                          ? ((K >= 16384) ? (6 * sms) : (5 * sms))
                                          : ((sms >= 100) ? ((K >= 16384) ? (5 * sms) : (4 * sms))
                                                          : ((K >= 16384) ? (8 * sms) : (6 * sms))))
                                   : (2 * sms);
    const int max_s_tc = (current_device_cc() == 90) ? 16 : ((sms >= 100) ? 8 : 16);
    if (nb_split >= 2 && n_tiles_64 < target_ctas_tc) {
      const auto sc = get_volta_splitk_scratch(stream);
      if (sc.d_ws && sc.d_cnt && N <= sc.max_rows && n_tiles_64 <= sc.max_tiles) {
#if defined(CX_ARCH_PACK_ADA)
        const auto& ada_env_tc = vx::arch::ada::cached_ada_env_config();
        const auto ada_tel_tc = vx::arch::ada::query_ada_telemetry(dev, stream);
        if (ada_env_tc.enable_ada_pack != vx::arch::ada::AdaTriState::Off && ada_tel_tc.is_ada_exact()) {
          S = vx::arch::ada::plan_adaptive_split_k(
              N, K, 1, 64, 1, 64, ada_tel_tc,
              std::min({sc.max_splits, max_s_tc, nb_split}),
              (K >= 16384) ? 6 : 5);
        } else {
          S = std::min({sc.max_splits, max_s_tc, nb_split,
                        std::max(1, (target_ctas_tc + n_tiles_64 / 2) / std::max(1, n_tiles_64))});
        }
#else
        S = std::min({sc.max_splits, max_s_tc, nb_split,
                      std::max(1, (target_ctas_tc + n_tiles_64 / 2) / std::max(1, n_tiles_64))});
#endif
        sc_max_toks = sc.max_toks;
        d_ws = sc.d_ws;
        d_cnt = sc.d_cnt;
      }
    }
    const bool aligned8 = ((N & 7) == 0);
    for (int m0 = 0; m0 < M; m0 += 32) {
      const int mn = std::min(32, M - m0);
      const __half* x_sub = d_x_f16 + static_cast<size_t>(m0) * K;
      OutSeg4 sub_segs = out_segs;
      for (int sg = 0; sg < sub_segs.nseg; ++sg) {
        if (sub_segs.y[sg]) sub_segs.y[sg] += static_cast<size_t>(m0) * sub_segs.ldy[sg];
      }
      if (mn == 1) {
#if defined(VX_HAVE_HOPPER_DECODE_SM90_CUH)
        if (current_device_cc() == 90 && vx::arch::hopper::hopper_nvfp4_m1_v2_enabled()) {
          const auto sc_hop = get_volta_splitk_scratch(stream);
          const int nb_pairs = (nb + 1) >> 1;
          const int S1_hop = (sc_hop.d_ws && sc_hop.d_cnt)
                                 ? vx::arch::hopper::plan_hopper_nvfp4_splitk(
                                       n_tiles_32, nb_pairs, sms, /*ctas_per_sm=*/6,
                                       /*min_units_per_split=*/8, /*max_splits_cap=*/10,
                                       static_cast<size_t>(N), sc_hop.ws_elems, sc_hop.max_tiles)
                                 : 1;
          const bool use_pdl_m1 = vx::arch::hopper::hopper_pdl_enabled(dev);
          if (S1_hop <= 1) {
            if (aligned8) {
              (void)vx::arch::hopper::launch_kernel_pdl(
                  vx::arch::hopper::k_hopper_nvfp4_sp_m1_sm90<OutSeg4, 0, true>,
                  dim3(static_cast<unsigned>(n_tiles_32)), dim3(128u), 0u, stream, use_pdl_m1,
                  d_w, N, K, x_sub, sub_segs, accumulate, 1,
                  static_cast<float*>(nullptr), static_cast<unsigned int*>(nullptr));
            } else {
              (void)vx::arch::hopper::launch_kernel_pdl(
                  vx::arch::hopper::k_hopper_nvfp4_sp_m1_sm90<OutSeg4, 0, false>,
                  dim3(static_cast<unsigned>(n_tiles_32)), dim3(128u), 0u, stream, use_pdl_m1,
                  d_w, N, K, x_sub, sub_segs, accumulate, 1,
                  static_cast<float*>(nullptr), static_cast<unsigned int*>(nullptr));
            }
          } else {
            const dim3 grid_h(static_cast<unsigned>(n_tiles_32), static_cast<unsigned>(S1_hop));
            const auto tma_p = vx::arch::blackwell::plan_blackwell_splitk_tma_reduce(
                90, vx::arch::blackwell::compiled_binary_has_tma_reduce_add(), /*det_mode=*/false, S1_hop,
                sub_segs.nseg, static_cast<int>(sizeof(float)),
                reinterpret_cast<uintptr_t>(sub_segs.y[0]), 1, N, static_cast<int64_t>(sub_segs.ldy[0]),
                accumulate, /*linear_epilogue=*/true,
                vx::arch::hopper::hopper_nvfp4_tma_reduce_enabled());
            bool launched_tma = false;
            if (tma_p.use_tma_reduce && aligned8) {
              if (!tma_p.need_zero_dst ||
                  cudaMemsetAsync(sub_segs.y[0], 0, static_cast<size_t>(N) * sizeof(float), stream) == cudaSuccess) {
                (void)vx::arch::hopper::launch_kernel_pdl(
                    vx::arch::hopper::k_hopper_nvfp4_sp_m1_sm90<OutSeg4, 2, true>,
                    grid_h, dim3(128u), 0u, stream, use_pdl_m1,
                    d_w, N, K, x_sub, sub_segs, accumulate, S1_hop,
                    static_cast<float*>(nullptr), static_cast<unsigned int*>(nullptr));
                launched_tma = true;
              } else {
                (void)cudaGetLastError();
              }
            }
            if (!launched_tma) {
              if (aligned8) {
                (void)vx::arch::hopper::launch_kernel_pdl(
                    vx::arch::hopper::k_hopper_nvfp4_sp_m1_sm90<OutSeg4, 1, true>,
                    grid_h, dim3(128u), 0u, stream, use_pdl_m1,
                    d_w, N, K, x_sub, sub_segs, accumulate, S1_hop, sc_hop.d_ws, sc_hop.d_cnt);
              } else {
                (void)vx::arch::hopper::launch_kernel_pdl(
                    vx::arch::hopper::k_hopper_nvfp4_sp_m1_sm90<OutSeg4, 1, false>,
                    grid_h, dim3(128u), 0u, stream, use_pdl_m1,
                    d_w, N, K, x_sub, sub_segs, accumulate, S1_hop, sc_hop.d_ws, sc_hop.d_cnt);
              }
            }
          }
          continue;
        }
#endif
#if defined(CX_ARCH_PACK_ADA)
        const auto& ada_env = vx::arch::ada::cached_ada_env_config();
        const auto ada_tel = vx::arch::ada::query_ada_telemetry(dev, stream);
        // Live sm_89 A/B proved 32-row/CTA (`k_nvfp4_sp_m1_sm120`) + `target_ctas_per_sm=6` (`105.0 tok/s` on
        // Gemma-4-12B, 98.5% roofline) beats 16-row/CTA (`96.0 tok/s`) via 2x activation reuse; keep 16r opt-in via env.
        const bool use_ada_m1_16r = (ada_env.enable_ada_pack != vx::arch::ada::AdaTriState::Off) &&
                                    (ada_env.enable_nvfp4_m1_2st == vx::arch::ada::AdaTriState::On) &&
                                    ada_tel.is_ada_exact();
        if (use_ada_m1_16r) {
          int S1 = 1;
          const int n_tiles_16 = (N + 15) / 16;
          const int max_s_m1 = 8;
          if (nb_split >= 2 && n_tiles_16 < 6 * sms) {
            const auto sc = get_volta_splitk_scratch(stream);
            if (sc.d_ws && sc.d_cnt && N <= sc.max_rows && n_tiles_16 <= sc.max_tiles) {
              S1 = vx::arch::ada::plan_adaptive_split_k(
                  N, K, 1, 16, 1, 64, ada_tel,
                  std::min({sc.max_splits, max_s_m1, nb_split}), 6);
              d_ws = sc.d_ws;
              d_cnt = sc.d_cnt;
            }
          }
          vx::arch::ada::launch_ada_nvfp4_sp_m1_16r_sm89<OutSeg4>(
              stream, d_w, N, K, x_sub, sub_segs, accumulate, S1, d_ws, d_cnt);
          continue;
        }
#endif
        int S1 = 1;
        const int target_ctas_m1 = (current_device_cc() == 90)
                                       ? ((K >= 16384) ? (6 * sms) : (5 * sms))
                                       : ((sms >= 100)
                                              ? ((K >= 16384) ? (4 * sms) : (3 * sms))
                                              : ((K >= 16384) ? (6 * sms) : (4 * sms)));
        const int max_s_m1 = (current_device_cc() == 90) ? 12 : 8;
        if (nb_split >= 2 && n_tiles_32 < target_ctas_m1) {
          const auto sc = get_volta_splitk_scratch(stream);
          if (sc.d_ws && sc.d_cnt && N <= sc.max_rows && n_tiles_32 <= sc.max_tiles) {
#if defined(CX_ARCH_PACK_ADA)
            if (ada_env.enable_ada_pack != vx::arch::ada::AdaTriState::Off && ada_tel.is_ada_exact()) {
              S1 = vx::arch::ada::plan_adaptive_split_k(
                  N, K, 1, 32, 1, 64, ada_tel,
                  std::min({sc.max_splits, max_s_m1, nb_split}), 6);
            } else {
              S1 = std::min({sc.max_splits, max_s_m1, nb_split,
                             std::max(1, (target_ctas_m1 + n_tiles_32 / 2) / std::max(1, n_tiles_32))});
            }
#else
            S1 = std::min({sc.max_splits, max_s_m1, nb_split,
                           std::max(1, (target_ctas_m1 + n_tiles_32 / 2) / std::max(1, n_tiles_32))});
#endif
            d_ws = sc.d_ws;
            d_cnt = sc.d_cnt;
          }
        }
        if (S1 <= 1) {
          if (aligned8) {
            nvfp4_gpu::k_nvfp4_sp_m1_sm120<OutSeg4, false, true><<<n_tiles_32, 128, 0, stream>>>(
                d_w, N, K, x_sub, sub_segs, accumulate, 1, nullptr, nullptr);
          } else {
            nvfp4_gpu::k_nvfp4_sp_m1_sm120<OutSeg4, false, false><<<n_tiles_32, 128, 0, stream>>>(
                d_w, N, K, x_sub, sub_segs, accumulate, 1, nullptr, nullptr);
          }
        } else {
          const dim3 grid(static_cast<unsigned>(n_tiles_32), static_cast<unsigned>(S1));
          if (aligned8) {
            nvfp4_gpu::k_nvfp4_sp_m1_sm120<OutSeg4, true, true><<<grid, 128, 0, stream>>>(
                d_w, N, K, x_sub, sub_segs, accumulate, S1, d_ws, d_cnt);
          } else {
            nvfp4_gpu::k_nvfp4_sp_m1_sm120<OutSeg4, true, false><<<grid, 128, 0, stream>>>(
                d_w, N, K, x_sub, sub_segs, accumulate, S1, d_ws, d_cnt);
          }
        }
      } else {
#if defined(VX_HAVE_HOPPER_DECODE_SM90_CUH)
        if (current_device_cc() == 90 && vx::arch::hopper::hopper_nvfp4_tc_v2_enabled()) {
          const auto sc_hop = get_volta_splitk_scratch(stream);
          if (mn <= 8) {
            const int n_chunks = (nb + 7) >> 3;
            const int S_hop = (sc_hop.d_ws && sc_hop.d_cnt)
                                  ? vx::arch::hopper::plan_hopper_nvfp4_splitk(
                                        n_tiles_64, n_chunks, sms, 8, 1, 16,
                                        static_cast<size_t>(8) * static_cast<size_t>(N),
                                        sc_hop.ws_elems, sc_hop.max_tiles)
                                  : 1;
            if (S_hop <= 1) {
              if (aligned8) {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 1, false, true><<<n_tiles_64, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
              } else {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 1, false, false><<<n_tiles_64, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
              }
            } else {
              const dim3 grid_h(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S_hop));
              if (aligned8) {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 1, true, true><<<grid_h, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, S_hop, sc_hop.d_ws, sc_hop.d_cnt);
              } else {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 1, true, false><<<grid_h, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, S_hop, sc_hop.d_ws, sc_hop.d_cnt);
              }
            }
          } else if (mn <= 16) {
            const int n_chunks = (nb + 7) >> 3;
            const int S_hop = (sc_hop.d_ws && sc_hop.d_cnt)
                                  ? vx::arch::hopper::plan_hopper_nvfp4_splitk(
                                        n_tiles_64, n_chunks, sms, 8, 1, 16,
                                        static_cast<size_t>(16) * static_cast<size_t>(N),
                                        sc_hop.ws_elems, sc_hop.max_tiles)
                                  : 1;
            if (S_hop <= 1) {
              if (aligned8) {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 2, false, true><<<n_tiles_64, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
              } else {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 2, false, false><<<n_tiles_64, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
              }
            } else {
              const dim3 grid_h(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S_hop));
              if (aligned8) {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 2, true, true><<<grid_h, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, S_hop, sc_hop.d_ws, sc_hop.d_cnt);
              } else {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 2, true, false><<<grid_h, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, S_hop, sc_hop.d_ws, sc_hop.d_cnt);
              }
            }
          } else {
            const int n_chunks = (nb + 3) >> 2;
            const int S_hop = (sc_hop.d_ws && sc_hop.d_cnt)
                                  ? vx::arch::hopper::plan_hopper_nvfp4_splitk(
                                        n_tiles_64, n_chunks, sms, 5, 1, 16,
                                        static_cast<size_t>(32) * static_cast<size_t>(N),
                                        sc_hop.ws_elems, sc_hop.max_tiles)
                                  : 1;
            if (S_hop <= 1) {
              if (aligned8) {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 4, false, true><<<n_tiles_64, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
              } else {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 4, false, false><<<n_tiles_64, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
              }
            } else {
              const dim3 grid_h(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S_hop));
              if (aligned8) {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 4, true, true><<<grid_h, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, S_hop, sc_hop.d_ws, sc_hop.d_cnt);
              } else {
                vx::arch::hopper::k_hopper_nvfp4_sp_tc_sm90<OutSeg4, 4, true, false><<<grid_h, 128, 0, stream>>>(
                    d_w, N, K, x_sub, mn, sub_segs, accumulate, S_hop, sc_hop.d_ws, sc_hop.d_cnt);
              }
            }
          }
          continue;
        }
#endif
        if (mn <= 8) {
          if (S <= 1) {
            if (aligned8) {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 1, false, true><<<n_tiles_64, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
            } else {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 1, false, false><<<n_tiles_64, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
            }
          } else {
            const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
            if (aligned8) {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 1, true, true><<<grid, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
            } else {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 1, true, false><<<grid, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
            }
          }
        } else if (mn <= 16) {
          if (S <= 1) {
            if (aligned8) {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 2, false, true><<<n_tiles_64, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
            } else {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 2, false, false><<<n_tiles_64, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
            }
          } else {
            const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
            if (aligned8) {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 2, true, true><<<grid, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
            } else {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 2, true, false><<<grid, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
            }
          }
        } else {
          const int S4 = (sc_max_toks >= 32) ? S : 1;
          if (S4 <= 1) {
            if (aligned8) {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 4, false, true><<<n_tiles_64, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
            } else {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 4, false, false><<<n_tiles_64, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
            }
          } else {
            const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S4));
            if (aligned8) {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 4, true, true><<<grid, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, S4, d_ws, d_cnt);
            } else {
              nvfp4_gpu::k_nvfp4_sp_tc_sm120<OutSeg4, 4, true, false><<<grid, 128, 0, stream>>>(
                  d_w, N, K, x_sub, mn, sub_segs, accumulate, S4, d_ws, d_cnt);
            }
          }
        }
      }
    }
    return;
  }
  if (d_w_unpack_scratch != nullptr && unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128) {
    if (launch_nvfp4_prefill_sm120(stream, d_w, N, K, d_x_f16, M, out_segs, accumulate,
                                   d_w_unpack_scratch, unpack_scratch_bytes, is_sp)) {
      return;
    }
  }
  const int grid = (N + 7) / 8;
  nvfp4_gpu::k_nvfp4_exact_fp32_gemv<OutSeg4><<<grid, 256, 0, stream>>>(
      d_w, N, K, d_x, ldx, M, out_segs, accumulate, is_sp);
}

inline void dispatch_mxfp_linear_sm120(cudaStream_t stream, uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                                       const float* d_x, int ldx, const __half* d_x_f16,
                                       int M, const OutSeg4& out_segs, bool accumulate,
                                       bool exact_fp32, bool allow_tc,
                                       void* d_w_unpack_scratch, size_t unpack_scratch_bytes,
                                       bool force_wmma_fp16 = false) {
  if (N <= 0 || M <= 0) return;
  const bool is_fp8 = (type == static_cast<uint32_t>(vx::GgmlType::MXFP8));
  if (is_fp8 && !exact_fp32 && allow_tc && !force_wmma_fp16 && M >= 32 && (K & 127) == 0 &&
      device_supports_sm120a_fp4(stream) && bxd_mxfp8_native_gemm() &&
      d_w_unpack_scratch != nullptr &&
      ((reinterpret_cast<uintptr_t>(d_w) & 3u) == 0u) && ((rb & 3u) == 0u)) {
    drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
    if (mxfp8_gpu::launch_native_mxfp8_gemm_sm120(
            stream, d_w, rb, N, K, d_x_f16, d_x, ldx, M, out_segs, accumulate,
            d_w_unpack_scratch, unpack_scratch_bytes)) {
      return;
    }
  }
#if defined(CX_ARCH_PACK_HOPPER)
  if (!exact_fp32 && allow_tc && !force_wmma_fp16 && current_device_cc() == 90) {
    vx::arch::hopper::HopperOutSeg4 hseg{};
    hseg.nseg = out_segs.nseg;
    for (int s = 0; s < 4; ++s) {
      hseg.y[s] = out_segs.y[s];
      hseg.end_row[s] = out_segs.end_row[s];
      hseg.ldy[s] = out_segs.ldy[s];
      hseg.scale[s] = out_segs.scale[s];
    }
    if (is_fp8) {
      if (M >= 16 && (K & 127) == 0 && d_w_unpack_scratch != nullptr) {
        drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
        if (vx::arch::hopper::hopper_launch_mxfp8_linear(
                d_w, rb, N, K, d_x, ldx, d_x_f16, M,
                hseg, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, stream)) {
          return;
        }
      }
    } else {
      if (M >= 16 && (K & 127) == 0 && d_w_unpack_scratch != nullptr) {
        drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
      }
      if (vx::arch::hopper::hopper_launch_mxfp4_w4a8_linear(
              d_w, rb, N, K, d_x, ldx, d_x_f16, M,
              hseg, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, stream)) {
        return;
      }
    }
  }
#endif
#if defined(CX_ARCH_PACK_ADA)
  if (is_fp8 && !exact_fp32 && allow_tc && !force_wmma_fp16 && M >= 16 && (K & 127) == 0 &&
      !device_supports_sm120a_fp4(stream) && d_w_unpack_scratch != nullptr) {
    const auto ada_tel = vx::arch::ada::query_ada_telemetry(-1, stream);
    if (ada_tel.is_ada_exact() && ada_tel.compiled_has_fp8) {
      drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
      if (vx::arch::ada::launch_ada_mxfp8_fp8_gemm(
              stream, d_w, rb, N, K, d_x_f16, d_x, ldx, M, out_segs, accumulate,
              d_w_unpack_scratch, unpack_scratch_bytes)) {
        return;
      }
    }
  }
#endif
  if (!exact_fp32 && allow_tc && M >= 16 && d_x_f16 != nullptr && d_w_unpack_scratch != nullptr &&
      unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128 && (K & 31) == 0) {
    bool segs_aligned = true;
    for (int s = 0; s < out_segs.nseg; ++s) {
      const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
      const int seg_rows = out_segs.end_row[s] - seg_start;
      if (out_segs.y[s] && seg_rows > 0 && ((seg_rows & 7) != 0 || (out_segs.ldy[s] & 7) != 0)) {
        segs_aligned = false;
        break;
      }
    }
    if (segs_aligned) {
      const int max_rows = static_cast<int>(unpack_scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
      if (max_rows >= 128) {
        drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
        __half* d_w_f16 = static_cast<__half*>(d_w_unpack_scratch);
        const float beta = accumulate ? 1.0f : 0.0f;
        const int nb = K >> 5;
        const int pairs_per_row = (nb + 1) >> 1;
        bool all_ok = true;
        for (int s = 0; s < out_segs.nseg && all_ok; ++s) {
          const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
          const int seg_rows = out_segs.end_row[s] - seg_start;
          float* seg_y = out_segs.y[s];
          const int seg_ldy = out_segs.ldy[s];
          if (!seg_y || seg_rows <= 0) continue;
          for (int r0 = 0; r0 < seg_rows; r0 += max_rows) {
            const int n_strip = std::min(max_rows, seg_rows - r0);
            const int up_grid = std::min(2048, (n_strip * pairs_per_row + 7) / 8);
            const uint8_t* w_sub = d_w + static_cast<size_t>(seg_start + r0) * rb;
            if (is_fp8) {
              nvfp4_gpu::k_unpack_mxfp8_strip_f16_sm120<<<up_grid, 256, 0, stream>>>(w_sub, rb, n_strip, K, d_w_f16);
            } else {
              nvfp4_gpu::k_unpack_mxfp4_strip_f16_sm120<<<up_grid, 256, 0, stream>>>(w_sub, rb, n_strip, K, d_w_f16);
            }
            if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, out_segs.scale[s], d_w_f16, K, d_x_f16, K, beta,
                                                  seg_y + r0, seg_ldy)) {
              all_ok = false;
              break;
            }
          }
        }
        if (all_ok) return;
      }
    }
  }
  const int grid = (N + 7) / 8;
  if (is_fp8) {
    nvfp4_gpu::k_mxfp8_gemv_sm120<OutSeg4><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate);
  } else {
    nvfp4_gpu::k_mxfp4_gemv_sm120<OutSeg4><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate);
  }
}

static_assert(ggml_gpu::q4k_tc::kMaxTiles <= VoltaSplitKScratch::kMaxTiles);

// Q4_K on Volta tensor cores: the time hardly grows with M, unlike the FP32 kernels. The rows of x are rounded to
// scaled fp16. Returns false if the product must be computed another way. 1 and 2 rows are faster in FP32.
inline constexpr int kQ4kTcMinRows = 3;
inline constexpr int kQ4kTcMaxRows = 32;
inline bool try_launch_q4k_tc_sm70(cudaStream_t stream, uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                                   const float* d_x, int ldx, int M, const OutSeg4& out_segs, bool accumulate) {
  if (type != static_cast<uint32_t>(vx::GgmlType::Q4_K) || M < kQ4kTcMinRows || M > kQ4kTcMaxRows ||
      current_device_cc() != 70 ||
      !ggml_gpu::q4k_tc::supported(d_w, rb, N, K, d_x, ldx, M)) {
    return false;
  }
  const auto sc = get_volta_splitk_scratch(stream);
  if (sc.d_ws == nullptr || sc.d_cnt == nullptr || sc.ws_elems < ggml_gpu::q4k_tc::ws_floats(K)) return false;
  return ggml_gpu::q4k_tc::launch(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, sc.d_ws, sc.d_cnt);
}

// Q4_K on Volta for short prompts: unpacking the whole matrix for one cuBLAS product costs the same for any M, so this
// kernel unpacks it in registers instead, once per 64 rows. Weights and rows of x are rounded to fp16 as in the cuBLAS
// path. Returns false if the product must be computed another way. The cuBLAS path is faster above the maximum.
inline constexpr int kQ4kMmqMinRows = kQ4kTcMaxRows + 1;
inline constexpr int kQ4kMmqMaxRows = 192;
inline bool try_launch_q4k_mmq_sm70(cudaStream_t stream, uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                                    const float* d_x, int ldx, int M, const OutSeg4& out_segs, bool accumulate,
                                    void* d_scratch, size_t scratch_bytes) {
  if (type != static_cast<uint32_t>(vx::GgmlType::Q4_K) || M < kQ4kMmqMinRows || M > kQ4kMmqMaxRows ||
      current_device_cc() != 70) {
    return false;
  }
  return ggml_gpu::q4k_mmq::launch(stream, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate, d_scratch, scratch_bytes);
}

inline OutSeg4 offset_out_segs_rows(const OutSeg4& s, int m0) {
  OutSeg4 r = s;
  if (m0 > 0) {
    for (int i = 0; i < r.nseg; ++i) {
      if (r.y[i]) r.y[i] += static_cast<size_t>(m0) * static_cast<size_t>(r.ldy[i]);
    }
  }
  return r;
}

// Shared 2-stream double-buffered strip-unpack + cuBLAS FP16 prefill runner (hides 100% of unpack behind Tensor Core GEMM!)
template <typename UnpackFn>
inline bool run_xq_strip_cublas_prefill(
    cudaStream_t stream, int K, const __half* d_x_rot_f16, int M,
    const OutSeg4& out_segs, bool accumulate, void* d_w_unpack_scratch, size_t unpack_scratch_bytes,
    int row_align, UnpackFn&& launch_unpack) {
  if (!d_x_rot_f16 || !d_w_unpack_scratch ||
      unpack_scratch_bytes < static_cast<size_t>(K) * sizeof(__half) * 128 ||
      !dynamic_cublas().available()) {
    return false;
  }
  const int align_mask = row_align - 1;
  for (int s = 0; s < out_segs.nseg; ++s) {
    const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
    const int seg_rows = out_segs.end_row[s] - seg_start;
    if (out_segs.y[s] && seg_rows > 0 &&
        ((seg_start & align_mask) != 0 || (seg_rows & align_mask) != 0 || (out_segs.ldy[s] & 7) != 0)) {
      return false;
    }
  }
  const int max_rows = static_cast<int>(unpack_scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  const int half_rows = static_cast<int>((unpack_scratch_bytes / 2) / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  if (max_rows < 128) return false;
  __half* d_w_f16 = static_cast<__half*>(d_w_unpack_scratch);
  const float beta = accumulate ? 1.0f : 0.0f;

  struct StripJob { int seg_start; int r0; int n_strip; float* seg_y; int seg_ldy; float alpha; };
  StripJob jobs[64];
  int n_jobs = 0;
  bool can_overlap = (half_rows >= 1024);
  if (can_overlap) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      can_overlap = false;
    }
  }
  if (can_overlap) {
    for (int s = 0; s < out_segs.nseg && n_jobs < 64; ++s) {
      const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
      const int seg_rows = out_segs.end_row[s] - seg_start;
      if (!out_segs.y[s] || seg_rows <= 0) continue;
      for (int r0 = 0; r0 < seg_rows && n_jobs < 64; r0 += half_rows) {
        jobs[n_jobs++] = StripJob{seg_start, r0, std::min(half_rows, seg_rows - r0),
                                  out_segs.y[s], out_segs.ldy[s], out_segs.scale[s]};
      }
    }
  }
  VoltaPrefillOverlapPool* ov = (can_overlap && n_jobs >= 2 && n_jobs < 64) ? get_volta_prefill_overlap() : nullptr;
  drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);

  if (ov) {
    __half* buf[2] = {d_w_f16, d_w_f16 + static_cast<size_t>(half_rows) * K};
    (void)cudaEventRecord(ov->ev_start, stream);
    (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_start, 0);
    for (int i = 0; i < n_jobs; ++i) {
      const auto& jb = jobs[i];
      const int pp = i & 1;
      if (i >= 2) (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_gm[pp], 0);
      launch_unpack(ov->unpack_stream, jb.seg_start + jb.r0, jb.n_strip, buf[pp]);
      (void)cudaEventRecord(ov->ev_up[pp], ov->unpack_stream);
      (void)cudaStreamWaitEvent(stream, ov->ev_up[pp], 0);
      if (!dynamic_cublas().gemm_f16_tn_f32(stream, jb.n_strip, M, K, jb.alpha,
                                            buf[pp], K, d_x_rot_f16, K, beta, jb.seg_y + jb.r0, jb.seg_ldy)) {
        return false;
      }
      (void)cudaEventRecord(ov->ev_gm[pp], stream);
    }
    return true;
  }

  for (int s = 0; s < out_segs.nseg; ++s) {
    const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
    const int seg_rows = out_segs.end_row[s] - seg_start;
    if (!out_segs.y[s] || seg_rows <= 0) continue;
    for (int r0 = 0; r0 < seg_rows; r0 += max_rows) {
      const int n_strip = std::min(max_rows, seg_rows - r0);
      launch_unpack(stream, seg_start + r0, n_strip, d_w_f16);
      if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, out_segs.scale[s],
                                            d_w_f16, K, d_x_rot_f16, K, beta, out_segs.y[s] + r0, out_segs.ldy[s])) {
        return false;
      }
    }
  }
  return true;
}

template <int TIER_IDX>
inline void dispatch_vxq2_linear_typed(
    cudaStream_t stream, const uint8_t* d_w, int N, int K,
    const FitqAct128* d_xq, const float* d_x_rot, const __half* d_x_rot_f16, int M,
    const OutSeg4& out_segs, bool accumulate, bool exact_fp32, bool allow_tc,
    bool force_wmma_fp16, void* d_w_unpack_scratch, size_t unpack_scratch_bytes, bool is_qp) {
  const int nb = K >> 7;
  if (exact_fp32 || !is_qp) {
    const int n_jobs = is_qp ? ((N >> 3) + (N & 7)) : N;
    const int grid = (n_jobs + 3) / 4;
    xq_gpu::k_vxq2_exact_fp32_gemv<TIER_IDX, OutSeg4><<<grid, 128, 0, stream>>>(
        d_w, N, K, d_x_rot, M, out_segs, accumulate, is_qp);
    return;
  }
  const int cc = current_device_cc();
  const int cc_maj = cc / 10;
  // 1a) Blackwell DC/Ultra sm_100a/sm_103a tcgen05 prefill is disabled pending B200/B300 TMEM epilogue verification
  //     (routes through the verified IMMA/cuBLAS fallback below).
  // 1b) Blackwell sm_120a/sm_121a FULL-RATE 2.00x MXFP8 Prefill (822-1,060 TFLOPS FP32-accum; bypasses GeForce 0.50x plain-FP8 fuse!)
  if (allow_tc && !force_wmma_fp16 && cc >= 120 && M >= 32 && (N & 7) == 0 && (K & 127) == 0 &&
      d_w_unpack_scratch != nullptr && bxq_sm120::launch_xq_mxfp8_prefill_sm120<FitqAct128, OutSeg4>(
          stream, N, K, 8, d_x_rot_f16, d_xq, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes,
          [&](int r0, int n_strip, uint8_t* w_codes, uint8_t* w_scales) {
            const int up_grid = std::min(2048, ((n_strip >> 3) * nb + 7) / 8);
            bxq_sm120::k_unpack_vxq2_strip_mxfp8_sm120<TIER_IDX><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
                d_w, N, r0, n_strip, K, w_codes, w_scales);
          })) {
    return;
  }
  // 2) Hopper sm_90a Exact Block-128 INT8 WGMMA Prefill (1,979 TOPS, 0% FP8 mantissa loss; M >= 128 crossover!)
  static const int hxq_hopper_min_m = []() {
    const char* s = std::getenv("VX_HXQ_HOPPER_MIN_M");
    return (s && s[0]) ? std::max(32, std::atoi(s)) : 128;
  }();
  if (allow_tc && !force_wmma_fp16 && cc == 90 && M >= hxq_hopper_min_m && (N & 7) == 0 && (K & 127) == 0 &&
      d_w_unpack_scratch != nullptr && vx::arch::hopper::launch_xq_hopper_s8_prefill_sm90<FitqAct128, OutSeg4>(
          stream, N, K, 8, d_x_rot_f16, d_xq, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes,
          [&](int r0, int n_strip, int8_t* w_codes, float* w_scales, int b_sc_stride) {
            const int up_grid = std::min(2048, ((n_strip >> 3) * nb + 7) / 8);
            vx::arch::hopper::k_unpack_vxq2_strip_s8_sm90<TIER_IDX><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
                d_w, N, r0, n_strip, K, w_codes, w_scales, b_sc_stride);
          })) {
    return;
  }
  // 3) Ada sm_89 Adaptive Full-Rate Block-128 FP8 Prefill (649 TFLOPS GeForce f16-acc / 733 TFLOPS L40S f32-acc)
  if (allow_tc && !force_wmma_fp16 && cc == 89 && M >= 32 && (N & 7) == 0 && (K & 127) == 0 &&
      d_w_unpack_scratch != nullptr && vx::arch::ada::launch_xq_ada_fp8_prefill_sm89<FitqAct128, OutSeg4>(
          stream, N, K, 8, d_x_rot_f16, d_xq, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes,
          [&](int r0, int n_strip, uint8_t* w_codes, float* w_scales) {
            const int up_grid = std::min(2048, ((n_strip >> 3) * nb + 7) / 8);
            vx::arch::ada::k_unpack_vxq2_strip_ada_fp8_sm89<TIER_IDX><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
                d_w, N, r0, n_strip, K, w_codes, w_scales);
          })) {
    return;
  }
  // sm_75+ Turing/Ampere/Ada/Hopper/Blackwell Direct INT8 IMMA (`m8n8k16` on sm_75, `m16n8k32` on sm_80+; 0 B weight SMEM, 0 xsum!)
  if (allow_tc && cc >= 75 && vx::gpu::compiled_binary_has_sm75_imma(stream) && !force_wmma_fp16 &&
      d_xq != nullptr && M >= 2 && (N & 15) == 0) {
    const int dev = vx::gpu::current_device_ordinal();
    const int sm_cnt = vx::gpu::query_device_exec_info(dev, stream).sm_count;
    static vx::gpu::PerDeviceOnce vxq_imma_attr;
    if (vxq_imma_attr.needs_init(dev, stream)) {
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 1, FitqAct128, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 2, FitqAct128, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 4, FitqAct128, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 1, FitqAct128, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 2, FitqAct128, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 4, FitqAct128, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 4, 1, FitqAct128, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 8, 1, FitqAct128, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      vxq_imma_attr.mark_done(dev);
    }
    const bool sk4 = (sm_cnt >= 80 && N <= 6144 && nb >= 8);
    const bool sk2 = !sk4 && (N <= 8192 && nb >= 4);
    if (M <= 8) {
      if (sk4) {
        const dim3 grid(N >> 4, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 4, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else if (sk2) {
        const dim3 grid(((N >> 4) + 1) / 2, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 2, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else {
        const dim3 grid(((N >> 4) + 3) / 4, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 1, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      }
    } else if (M <= 16) {
      if (sk4) {
        const dim3 grid(N >> 4, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 4, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else if (sk2) {
        const dim3 grid(((N >> 4) + 1) / 2, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 2, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else {
        const dim3 grid(((N >> 4) + 3) / 4, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 1, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      }
    } else if (M <= 32) {
      const dim3 grid(((N >> 4) + 3) / 4, 1);
      xq_gpu::k_atxq_imma_gemm<TIER_IDX, 4, 1, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(
          d_w, N, nb, d_xq, M, out_segs, accumulate);
    } else if (sm_cnt >= 80 && M <= 64 && N <= 6144) {
      static const int m64_tile = []() {
        const char* s = std::getenv("VX_XQ_M64_TILE");
        return (s && s[0]) ? std::atoi(s) : -1;
      }();
      const int mode = (m64_tile >= 0) ? m64_tile : 2;
      if (mode == 2 && nb >= 4) {
        const dim3 grid(((N >> 4) + 1) / 2, (M + 15) / 16);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 2, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(
            d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else if (mode == 1) {
        const dim3 grid(((N >> 4) + 3) / 4, (M + 15) / 16);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 1, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(
            d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else {
        const dim3 grid(((N >> 4) + 3) / 4, (M + 31) / 32);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 4, 1, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(
            d_w, N, nb, d_xq, M, out_segs, accumulate);
      }
    } else {
      const dim3 grid(((N >> 4) + 3) / 4, (M + 63) / 64);
      xq_gpu::k_atxq_imma_gemm<TIER_IDX, 8, 1, FitqAct128, OutSeg4, true><<<grid, 128, 0, stream>>>(
          d_w, N, nb, d_xq, M, out_segs, accumulate);
    }
    return;
  }
  // Volta sm_70 / FP16 Prefill: 2-stream overlapped uint4 strip-unpack + cuBLAS gemm_f16_tn_f32!
  if (allow_tc && M >= 32 && (N & 7) == 0 &&
      run_xq_strip_cublas_prefill(
          stream, K, d_x_rot_f16, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, 8,
          [&](cudaStream_t st, int r_start, int n_strip, __half* dst_f16) {
            const int up_grid = std::min(320, ((n_strip >> 3) * nb + 7) / 8);
            xq_gpu::k_unpack_vxq2_strip_f16<TIER_IDX><<<up_grid, 256, 0, st>>>(d_w, N, r_start, n_strip, K, dst_f16);
          })) {
    return;
  }
  // Volta/Turing (sm_70/sm_75) M=1 Native u8x4 dp4a.u32.s32 + sum_a Cooperative Split-K (0x6000-free, 6x fewer dot ops!)
  static const int vxq_m1_dp4a = []() {
    const char* s = std::getenv("VX_VXQ_M1_DP4A");
    return (s && s[0]) ? std::atoi(s) : 1;
  }();
  if (vxq_m1_dp4a != 0 && cc_maj >= 7 && !(force_wmma_fp16 && allow_tc && d_x_rot_f16 != nullptr) &&
      d_xq != nullptr && M == 1 && (N & 7) == 0) {
    const int m_tiles = N >> 3;
    const int dev = vx::gpu::current_device_ordinal();
    const int sm_cnt = vx::gpu::query_device_exec_info(dev, stream).sm_count;
    if (N > 8192) {
      // Zero-barrier 4-warp/4-tile streaming dp4a GEMV (0 SMEM, 0 __syncthreads -> 96.8% HBM2 on V100 GateUp!)
      const int grid4 = (m_tiles + 3) / 4;
      xq_gpu::k_vxq2_dp4a_m1_4warp_sm70<TIER_IDX, FitqAct128, OutSeg4><<<grid4, 128, 0, stream>>>(
          d_w, N, nb, d_xq, out_segs, accumulate);
    } else if (sm_cnt >= 80 && N <= 6144 && nb >= 24) {
      xq_gpu::k_vxq2_dp4a_m1_splitk_sm70<TIER_IDX, 8, FitqAct128, OutSeg4><<<m_tiles, 256, 0, stream>>>(
          d_w, N, nb, d_xq, out_segs, accumulate);
    } else if (nb >= 8) {
      xq_gpu::k_vxq2_dp4a_m1_splitk_sm70<TIER_IDX, 4, FitqAct128, OutSeg4><<<m_tiles, 128, 0, stream>>>(
          d_w, N, nb, d_xq, out_segs, accumulate);
    } else if (nb >= 4) {
      xq_gpu::k_vxq2_dp4a_m1_splitk_sm70<TIER_IDX, 2, FitqAct128, OutSeg4><<<m_tiles, 64, 0, stream>>>(
          d_w, N, nb, d_xq, out_segs, accumulate);
    } else {
      xq_gpu::k_vxq2_dp4a_m1_splitk_sm70<TIER_IDX, 1, FitqAct128, OutSeg4><<<m_tiles, 32, 0, stream>>>(
          d_w, N, nb, d_xq, out_segs, accumulate);
    }
    return;
  }
  // Volta sm_70 M=1 Native 0x6000 HFMA2 + 128B-Aligned Separate-Scale Cooperative Split-K
  if (allow_tc && (force_wmma_fp16 || cc_maj == 7) && d_x_rot_f16 != nullptr && M == 1 && (N & 7) == 0) {
    const int grid = N >> 3;
    if (N <= 8192 && nb >= 8) {
      xq_gpu::k_vxq2_f16dot_m1_sm70<TIER_IDX, 4, OutSeg4><<<grid, 128, 0, stream>>>(d_w, N, nb, d_x_rot_f16, out_segs, accumulate);
    } else if (nb >= 4) {
      xq_gpu::k_vxq2_f16dot_m1_sm70<TIER_IDX, 2, OutSeg4><<<grid, 64, 0, stream>>>(d_w, N, nb, d_x_rot_f16, out_segs, accumulate);
    } else {
      xq_gpu::k_vxq2_f16dot_m1_sm70<TIER_IDX, 1, OutSeg4><<<grid, 32, 0, stream>>>(d_w, N, nb, d_x_rot_f16, out_segs, accumulate);
    }
    return;
  }
  // Volta sm_70 Batched Direct-0x6000 HMMA with Cooperative 4-Block SMEM-X (0 B Stack for ALL M=2..32!)
  // Guard against lower-arch PTX-JIT builds where __CUDA_ARCH__==700 body is stripped (sharedSizeBytes == 0).
  if (allow_tc && cc == 70 && d_x_rot_f16 != nullptr && M >= 2 && M <= 32 && (N & 7) == 0) {
    const int dev = vx::gpu::current_device_ordinal();
    static vx::gpu::PerDeviceIntCache vxq_hmma_sm70_ok;
    int ok_flag = vxq_hmma_sm70_ok.load(dev);
    if (ok_flag == 0) {
      cudaFuncAttributes attr{};
      const bool has_body =
          (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 1, OutSeg4, false>)) == cudaSuccess) &&
          (attr.sharedSizeBytes >= 1024u);
      if (!has_body) (void)cudaGetLastError();
      ok_flag = has_body ? 1 : -1;
      vxq_hmma_sm70_ok.store(dev, ok_flag);
    }
    if (ok_flag > 0) {
      static vx::gpu::PerDeviceOnce vxq_hmma_attr;
      if (vxq_hmma_attr.needs_init(dev, stream)) {
        (void)cudaFuncSetAttribute(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 1, OutSeg4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 2, OutSeg4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 2, 1, OutSeg4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 2, 2, OutSeg4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        vxq_hmma_attr.mark_done(dev);
      }
      const bool sk2 = (N <= 8192 && nb >= 4);
      const int grid = sk2 ? (((N >> 3) + 1) / 2) : (((N >> 3) + 3) / 4);
      for (int m0 = 0; m0 < M; m0 += 16) {
        const int mn = std::min(16, M - m0);
        const __half* x_sub = d_x_rot_f16 + static_cast<size_t>(m0) * K;
        const OutSeg4 sub_segs = offset_out_segs_rows(out_segs, m0);
        if (mn <= 8) {
          if (sk2) xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 2, OutSeg4, false><<<grid, 128, 0, stream>>>(d_w, N, nb, x_sub, mn, sub_segs, accumulate);
          else     xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 1, OutSeg4, false><<<grid, 128, 0, stream>>>(d_w, N, nb, x_sub, mn, sub_segs, accumulate);
        } else {
          if (sk2) xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 2, 2, OutSeg4, false><<<grid, 128, 0, stream>>>(d_w, N, nb, x_sub, mn, sub_segs, accumulate);
          else     xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 2, 1, OutSeg4, false><<<grid, 128, 0, stream>>>(d_w, N, nb, x_sub, mn, sub_segs, accumulate);
        }
      }
      return;
    }
  }
  // Low-latency 0-xsum dp4a GEMV (M=1 zero-overhead scalar path + M=2..4 unrolled 0-spill path)
  if (d_xq != nullptr && (N & 7) == 0) {
    const int grid = ((N >> 3) + 1) / 2;
    if (M == 1) {
      xq_gpu::k_vxq2_dp4a_gemv<TIER_IDX, 1, FitqAct128, OutSeg4><<<grid, 64, 0, stream>>>(
          d_w, N, nb, d_xq, 1, out_segs, accumulate);
    } else {
      for (int m0 = 0; m0 < M; m0 += 4) {
        const int mn = std::min(4, M - m0);
        xq_gpu::k_vxq2_dp4a_gemv<TIER_IDX, 4, FitqAct128, OutSeg4><<<grid, 64, 0, stream>>>(
            d_w, N, nb, d_xq + static_cast<size_t>(m0) * nb, mn, offset_out_segs_rows(out_segs, m0), accumulate);
      }
    }
    return;
  }
  const int n_jobs = (N >> 3) + (N & 7);
  xq_gpu::k_vxq2_exact_fp32_gemv<TIER_IDX, OutSeg4><<<(n_jobs + 3) / 4, 128, 0, stream>>>(
      d_w, N, K, d_x_rot, M, out_segs, accumulate, is_qp);
}

template <int TIER_IDX>
inline void dispatch_atxq_linear_typed(
    cudaStream_t stream, const uint8_t* d_w, int N, int K,
    const FitqAct128* d_xq, const float* d_x_rot, const __half* d_x_rot_f16, int M,
    const OutSeg4& out_segs, bool accumulate, bool exact_fp32, bool allow_tc,
    bool force_wmma_fp16, void* d_w_unpack_scratch, size_t unpack_scratch_bytes, bool is_aligned) {
  const int nb = K >> 7;
  if (exact_fp32 || !is_aligned) {
    const int n_jobs = is_aligned ? ((N >> 3) + (N & 7)) : N;
    const int grid = (n_jobs + 3) / 4;
    xq_gpu::k_atxq_exact_fp32_gemv<TIER_IDX, OutSeg4><<<grid, 128, 0, stream>>>(
        d_w, N, K, d_x_rot, M, out_segs, accumulate, is_aligned);
    return;
  }
  const int cc = current_device_cc();
  // 1a) Blackwell DC/Ultra sm_100a/sm_103a tcgen05 prefill is disabled pending B200/B300 TMEM epilogue verification
  //     (routes through the verified IMMA/cuBLAS fallback below).
  // 1b) Blackwell sm_120a/sm_121a FULL-RATE 2.00x MXFP8 Prefill (822-1,060 TFLOPS FP32-accum!)
  if (allow_tc && !force_wmma_fp16 && cc >= 120 && M >= 64 && (N & 7) == 0 && (K & 127) == 0 &&
      d_w_unpack_scratch != nullptr && bxq_sm120::launch_xq_mxfp8_prefill_sm120<FitqAct128, OutSeg4>(
          stream, N, K, 8, d_x_rot_f16, d_xq, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes,
          [&](int r0, int n_strip, uint8_t* w_codes, uint8_t* w_scales) {
            const int up_grid = std::min(2048, ((n_strip >> 3) * nb + 7) / 8);
            bxq_sm120::k_unpack_atxq_strip_mxfp8_sm120<TIER_IDX><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
                d_w, N, r0, n_strip, K, w_codes, w_scales);
          })) {
    return;
  }
  // 2) Hopper sm_90a Exact Block-128 INT8 WGMMA Prefill (1,979 TOPS, 0% FP8 mantissa loss; M >= 128 crossover!)
  static const int hxq_hopper_min_m = []() {
    const char* s = std::getenv("VX_HXQ_HOPPER_MIN_M");
    return (s && s[0]) ? std::max(32, std::atoi(s)) : 128;
  }();
  if (allow_tc && !force_wmma_fp16 && cc == 90 && M >= hxq_hopper_min_m && (N & 7) == 0 && (K & 127) == 0 &&
      d_w_unpack_scratch != nullptr && vx::arch::hopper::launch_xq_hopper_s8_prefill_sm90<FitqAct128, OutSeg4>(
          stream, N, K, 8, d_x_rot_f16, d_xq, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes,
          [&](int r0, int n_strip, int8_t* w_codes, float* w_scales, int b_sc_stride) {
            const int up_grid = std::min(2048, ((n_strip >> 3) * nb + 7) / 8);
            vx::arch::hopper::k_unpack_atxq_strip_s8_sm90<TIER_IDX><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
                d_w, N, r0, n_strip, K, w_codes, w_scales, b_sc_stride);
          })) {
    return;
  }
  // 3) Ada sm_89 Adaptive Full-Rate Block-128 FP8 Prefill (649-733 TFLOPS)
  if (allow_tc && !force_wmma_fp16 && cc == 89 && M >= 64 && (N & 7) == 0 && (K & 127) == 0 &&
      d_w_unpack_scratch != nullptr && vx::arch::ada::launch_xq_ada_fp8_prefill_sm89<FitqAct128, OutSeg4>(
          stream, N, K, 8, d_x_rot_f16, d_xq, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes,
          [&](int r0, int n_strip, uint8_t* w_codes, float* w_scales) {
            const int up_grid = std::min(2048, ((n_strip >> 3) * nb + 7) / 8);
            vx::arch::ada::k_unpack_atxq_strip_ada_fp8_sm89<TIER_IDX><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
                d_w, N, r0, n_strip, K, w_codes, w_scales);
          })) {
    return;
  }
  // sm_75+ Turing/Ampere/Ada/Hopper/Blackwell Direct INT8 IMMA (`m8n8k16` on sm_75, `m16n8k32` on sm_80+; 0 B weight SMEM, 0 xsum!)
  if (allow_tc && cc >= 75 && vx::gpu::compiled_binary_has_sm75_imma(stream) && !force_wmma_fp16 &&
      d_xq != nullptr && M >= 2 && (N & 15) == 0) {
    const int dev = vx::gpu::current_device_ordinal();
    const int sm_cnt = vx::gpu::query_device_exec_info(dev, stream).sm_count;
    static vx::gpu::PerDeviceOnce atxq_imma_attr;
    if (atxq_imma_attr.needs_init(dev, stream)) {
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 1, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 2, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 4, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 1, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 2, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 4, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 4, 1, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_atxq_imma_gemm<TIER_IDX, 8, 1, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      atxq_imma_attr.mark_done(dev);
    }
    const bool sk4 = (sm_cnt >= 80 && N <= 6144 && nb >= 8);
    const bool sk2 = !sk4 && (N <= 8192 && nb >= 4);
    if (M <= 8) {
      if (sk4) {
        const dim3 grid(N >> 4, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 4, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else if (sk2) {
        const dim3 grid(((N >> 4) + 1) / 2, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 2, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else {
        const dim3 grid(((N >> 4) + 3) / 4, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 1, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      }
    } else if (M <= 16) {
      if (sk4) {
        const dim3 grid(N >> 4, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 4, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else if (sk2) {
        const dim3 grid(((N >> 4) + 1) / 2, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 2, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else {
        const dim3 grid(((N >> 4) + 3) / 4, 1);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w, N, nb, d_xq, M, out_segs, accumulate);
      }
    } else if (M <= 32) {
      const dim3 grid(((N >> 4) + 3) / 4, 1);
      xq_gpu::k_atxq_imma_gemm<TIER_IDX, 4, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
          d_w, N, nb, d_xq, M, out_segs, accumulate);
    } else if (sm_cnt >= 80 && M <= 64 && N <= 6144) {
      static const int m64_tile = []() {
        const char* s = std::getenv("VX_XQ_M64_TILE");
        return (s && s[0]) ? std::atoi(s) : -1;
      }();
      const int mode = (m64_tile >= 0) ? m64_tile : 2;
      if (mode == 2 && nb >= 4) {
        const dim3 grid(((N >> 4) + 1) / 2, (M + 15) / 16);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 2, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
            d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else if (mode == 1) {
        const dim3 grid(((N >> 4) + 3) / 4, (M + 15) / 16);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 2, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
            d_w, N, nb, d_xq, M, out_segs, accumulate);
      } else {
        const dim3 grid(((N >> 4) + 3) / 4, (M + 31) / 32);
        xq_gpu::k_atxq_imma_gemm<TIER_IDX, 4, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
            d_w, N, nb, d_xq, M, out_segs, accumulate);
      }
    } else {
      const dim3 grid(((N >> 4) + 3) / 4, (M + 63) / 64);
      xq_gpu::k_atxq_imma_gemm<TIER_IDX, 8, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
          d_w, N, nb, d_xq, M, out_segs, accumulate);
    }
    return;
  }
  // Volta sm_70 Prefill (M >= 48): 2-stream overlapped uint2 strip-unpack + cuBLAS gemm_f16_tn_f32!
  if (allow_tc && M >= 48 && (N & 7) == 0 &&
      run_xq_strip_cublas_prefill(
          stream, K, d_x_rot_f16, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, 8,
          [&](cudaStream_t st, int r_start, int n_strip, __half* dst_f16) {
            const int up_grid = std::min(320, ((n_strip >> 3) * nb + 7) / 8);
            xq_gpu::k_unpack_atxq_strip_f16<TIER_IDX><<<up_grid, 256, 0, st>>>(d_w, N, r_start, n_strip, K, dst_f16);
          })) {
    return;
  }
  // Volta sm_70 Batched Zero-Shuffle Direct-0x6000 HMMA.884 for ATXQ v2 (M=2..47, 0 B Stack!)
  // Guard against lower-arch PTX-JIT builds where __CUDA_ARCH__==700 body is stripped (sharedSizeBytes == 0).
  if (allow_tc && cc == 70 && d_x_rot_f16 != nullptr && M >= 2 && M <= 47 && (N & 7) == 0) {
    const int dev = vx::gpu::current_device_ordinal();
    static vx::gpu::PerDeviceIntCache atxq_hmma_sm70_ok;
    int ok_flag = atxq_hmma_sm70_ok.load(dev);
    if (ok_flag == 0) {
      cudaFuncAttributes attr{};
      const bool has_body =
          (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 1, OutSeg4, true>)) == cudaSuccess) &&
          (attr.sharedSizeBytes >= 1024u);
      if (!has_body) (void)cudaGetLastError();
      ok_flag = has_body ? 1 : -1;
      atxq_hmma_sm70_ok.store(dev, ok_flag);
    }
    if (ok_flag > 0) {
      static vx::gpu::PerDeviceOnce atxq_hmma_attr;
      if (atxq_hmma_attr.needs_init(dev, stream)) {
        (void)cudaFuncSetAttribute(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 1, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 2, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 2, 1, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 2, 2, OutSeg4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        atxq_hmma_attr.mark_done(dev);
      }
      const bool sk2 = (N <= 8192 && nb >= 4);
      const int grid = sk2 ? (((N >> 3) + 1) / 2) : (((N >> 3) + 3) / 4);
      for (int m0 = 0; m0 < M; m0 += 16) {
        const int mn = std::min(16, M - m0);
        const __half* x_sub = d_x_rot_f16 + static_cast<size_t>(m0) * K;
        const OutSeg4 sub_segs = offset_out_segs_rows(out_segs, m0);
        if (mn <= 8) {
          if (sk2) xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 2, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, x_sub, mn, sub_segs, accumulate);
          else     xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 1, 1, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, x_sub, mn, sub_segs, accumulate);
        } else {
          if (sk2) xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 2, 2, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, x_sub, mn, sub_segs, accumulate);
          else     xq_gpu::k_vxq2_hmma_sm70<TIER_IDX, 2, 1, OutSeg4, true><<<grid, 128, 0, stream>>>(d_w, N, nb, x_sub, mn, sub_segs, accumulate);
        }
      }
      return;
    }
  }
  // Low-latency 128B-aligned Separate-Scale dp4a (M=1 Cooperative Split-K, M=2..47 Single-Weight-Read Batched SMEM-X!)
  if (d_xq != nullptr && (N & 7) == 0) {
    if (M == 1) {
      const int m_tiles = N >> 3;
      const int dev = vx::gpu::current_device_ordinal();
      const int sm_cnt = vx::gpu::query_device_exec_info(dev, stream).sm_count;
      if (N > 8192) {
        // Zero-barrier 4-warp/4-tile streaming dp4a.u32.s32 GEMV (0 SMEM, 0 __syncthreads -> GateUp & LMHead!)
        const int grid4 = (m_tiles + 3) / 4;
        xq_gpu::k_atxq_dp4a_m1_4warp<TIER_IDX, FitqAct128, OutSeg4><<<grid4, 128, 0, stream>>>(
            d_w, N, nb, d_xq, out_segs, accumulate);
      } else if (sm_cnt >= 80 && N <= 6144 && nb >= 24) {
        xq_gpu::k_atxq_dp4a_m1_splitk<TIER_IDX, 8, FitqAct128, OutSeg4><<<m_tiles, 256, 0, stream>>>(
            d_w, N, nb, d_xq, out_segs, accumulate);
      } else if (nb >= 8) {
        xq_gpu::k_atxq_dp4a_m1_splitk<TIER_IDX, 4, FitqAct128, OutSeg4><<<m_tiles, 128, 0, stream>>>(
            d_w, N, nb, d_xq, out_segs, accumulate);
      } else if (nb >= 4) {
        xq_gpu::k_atxq_dp4a_m1_splitk<TIER_IDX, 2, FitqAct128, OutSeg4><<<m_tiles, 64, 0, stream>>>(
            d_w, N, nb, d_xq, out_segs, accumulate);
      } else {
        xq_gpu::k_atxq_dp4a_gemv<TIER_IDX, 1, FitqAct128, OutSeg4><<<(m_tiles + 1) / 2, 64, 0, stream>>>(
            d_w, N, nb, d_xq, 1, out_segs, accumulate);
      }
    } else if (M <= 8) {
      const dim3 grid(((N >> 3) + 3) / 4, 1);
      xq_gpu::k_atxq_dp4a_batch_sm70<TIER_IDX, 8, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
          d_w, N, nb, d_xq, M, out_segs, accumulate);
    } else {
      const dim3 grid(((N >> 3) + 3) / 4, (M + 15) / 16);
      xq_gpu::k_atxq_dp4a_batch_sm70<TIER_IDX, 16, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
          d_w, N, nb, d_xq, M, out_segs, accumulate);
    }
    return;
  }
  const int n_jobs = (N >> 3) + (N & 7);
  xq_gpu::k_atxq_exact_fp32_gemv<TIER_IDX, OutSeg4><<<(n_jobs + 3) / 4, 128, 0, stream>>>(
      d_w, N, K, d_x_rot, M, out_segs, accumulate, is_aligned);
}

template <int KS>
inline void dispatch_txq_linear_typed(
    cudaStream_t stream, const uint8_t* d_w, int N, int K,
    const FitqAct128* d_xq, const float* d_x_rot, const __half* d_x_rot_f16, int M,
    const OutSeg4& out_segs, bool accumulate, bool exact_fp32, bool allow_tc,
    bool force_wmma_fp16, void* d_w_unpack_scratch, size_t unpack_scratch_bytes) {
  const int nb = K >> 7;
  const uint32_t* d_w32 = reinterpret_cast<const uint32_t*>(d_w);
  if (exact_fp32) {
    xq_gpu::k_txq_exact_fp32_gemv<KS, OutSeg4><<<(N + 15) / 16, 128, 0, stream>>>(
        d_w32, N, K, d_x_rot, M, out_segs, accumulate);
    return;
  }
  const int cc = current_device_cc();
  // 1a) Blackwell DC/Ultra sm_100a/sm_103a tcgen05 prefill is disabled pending B200/B300 TMEM epilogue verification
  //     (routes through the verified IMMA/cuBLAS fallback below).
  // 1b) Blackwell sm_120a/sm_121a FULL-RATE 2.00x MXFP8 Prefill for TXQ v1!
  if (allow_tc && !force_wmma_fp16 && cc >= 120 && M >= 64 && (N & 15) == 0 && (K & 127) == 0 &&
      d_w_unpack_scratch != nullptr && bxq_sm120::launch_xq_mxfp8_prefill_sm120<FitqAct128, OutSeg4>(
          stream, N, K, 16, d_x_rot_f16, d_xq, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes,
          [&](int r0, int n_strip, uint8_t* w_codes, uint8_t* w_scales) {
            const int up_grid = std::min(2048, ((n_strip >> 4) * (K >> 5) + 7) / 8);
            bxq_sm120::k_unpack_txq_strip_mxfp8_sm120<KS><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
                d_w32, out_segs.row_scales, r0, n_strip, K, w_codes, w_scales);
          })) {
    return;
  }
  // 2) Hopper sm_90a Exact Block-128 INT8 WGMMA Prefill for TXQ v1 (1,979 TOPS, 0% FP8 mantissa loss; M >= 128 crossover!)
  static const int hxq_hopper_min_m = []() {
    const char* s = std::getenv("VX_HXQ_HOPPER_MIN_M");
    return (s && s[0]) ? std::max(32, std::atoi(s)) : 128;
  }();
  if (allow_tc && !force_wmma_fp16 && cc == 90 && M >= hxq_hopper_min_m && (N & 15) == 0 && (K & 127) == 0 &&
      d_w_unpack_scratch != nullptr && vx::arch::hopper::launch_xq_hopper_s8_prefill_sm90<FitqAct128, OutSeg4>(
          stream, N, K, 16, d_x_rot_f16, d_xq, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes,
          [&](int r0, int n_strip, int8_t* w_codes, float* w_scales, int b_sc_stride) {
            const int up_grid = std::min(2048, ((n_strip >> 4) * nb + 7) / 8);
            vx::arch::hopper::k_unpack_txq_strip_s8_sm90<KS><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
                d_w32, out_segs.row_scales, r0, n_strip, K, w_codes, w_scales, b_sc_stride);
          },
          /*const_b_scale=*/true)) {
    return;
  }
  // 3) Ada sm_89 Adaptive Full-Rate Block-128 FP8 Prefill for TXQ v1!
  if (allow_tc && !force_wmma_fp16 && cc == 89 && M >= 64 && (N & 15) == 0 && (K & 127) == 0 &&
      d_w_unpack_scratch != nullptr && vx::arch::ada::launch_xq_ada_fp8_prefill_sm89<FitqAct128, OutSeg4>(
          stream, N, K, 16, d_x_rot_f16, d_xq, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes,
          [&](int r0, int n_strip, uint8_t* w_codes, float* w_scales) {
            const int up_grid = std::min(2048, ((n_strip >> 4) * nb + 7) / 8);
            vx::arch::ada::k_unpack_txq_strip_ada_fp8_sm89<KS><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
                d_w32, out_segs.row_scales, r0, n_strip, K, w_codes, w_scales);
          })) {
    return;
  }
  // sm_75+ Turing/Ampere/Ada/Hopper/Blackwell Direct INT8 IMMA (`m8n8k16` on sm_75, `m16n8k32` on sm_80+; Zero-SHFL LDG.128!)
  if (allow_tc && cc >= 75 && vx::gpu::compiled_binary_has_sm75_imma(stream) && !force_wmma_fp16 &&
      d_xq != nullptr && M >= 2 && (N & 15) == 0) {
    const int dev = vx::gpu::current_device_ordinal();
    const int sm_cnt = vx::gpu::query_device_exec_info(dev, stream).sm_count;
    static vx::gpu::PerDeviceOnce txq_imma_attr;
    if (txq_imma_attr.needs_init(dev, stream)) {
      (void)cudaFuncSetAttribute(xq_gpu::k_txq_imma_gemm<KS, 1, 1, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_txq_imma_gemm<KS, 1, 2, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_txq_imma_gemm<KS, 1, 4, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_txq_imma_gemm<KS, 2, 1, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_txq_imma_gemm<KS, 2, 2, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_txq_imma_gemm<KS, 2, 4, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_txq_imma_gemm<KS, 4, 1, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(xq_gpu::k_txq_imma_gemm<KS, 8, 1, FitqAct128, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      txq_imma_attr.mark_done(dev);
    }
    const bool sk4 = (sm_cnt >= 80 && N <= 6144 && nb >= 8);
    const bool sk2 = !sk4 && (N <= 8192 && nb >= 4);
    if (M <= 8) {
      if (sk4) {
        const dim3 grid(N >> 4, 1);
        xq_gpu::k_txq_imma_gemm<KS, 1, 4, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, d_xq, M, out_segs, accumulate);
      } else if (sk2) {
        const dim3 grid(((N >> 4) + 1) / 2, 1);
        xq_gpu::k_txq_imma_gemm<KS, 1, 2, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, d_xq, M, out_segs, accumulate);
      } else {
        const dim3 grid(((N >> 4) + 3) / 4, 1);
        xq_gpu::k_txq_imma_gemm<KS, 1, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, d_xq, M, out_segs, accumulate);
      }
    } else if (M <= 16) {
      if (sk4) {
        const dim3 grid(N >> 4, 1);
        xq_gpu::k_txq_imma_gemm<KS, 2, 4, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, d_xq, M, out_segs, accumulate);
      } else if (sk2) {
        const dim3 grid(((N >> 4) + 1) / 2, 1);
        xq_gpu::k_txq_imma_gemm<KS, 2, 2, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, d_xq, M, out_segs, accumulate);
      } else {
        const dim3 grid(((N >> 4) + 3) / 4, 1);
        xq_gpu::k_txq_imma_gemm<KS, 2, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, d_xq, M, out_segs, accumulate);
      }
    } else if (M <= 32) {
      const dim3 grid(((N >> 4) + 3) / 4, 1);
      xq_gpu::k_txq_imma_gemm<KS, 4, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
          d_w32, N, nb, d_xq, M, out_segs, accumulate);
    } else if (sm_cnt >= 80 && M <= 64 && N <= 6144) {
      static const int m64_tile = []() {
        const char* s = std::getenv("VX_XQ_M64_TILE");
        return (s && s[0]) ? std::atoi(s) : -1;
      }();
      const int mode = (m64_tile >= 0) ? m64_tile : 0;
      if (mode == 2 && nb >= 4) {
        const dim3 grid(((N >> 4) + 1) / 2, (M + 15) / 16);
        xq_gpu::k_txq_imma_gemm<KS, 2, 2, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
            d_w32, N, nb, d_xq, M, out_segs, accumulate);
      } else if (mode == 1) {
        const dim3 grid(((N >> 4) + 3) / 4, (M + 15) / 16);
        xq_gpu::k_txq_imma_gemm<KS, 2, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
            d_w32, N, nb, d_xq, M, out_segs, accumulate);
      } else {
        const dim3 grid(((N >> 4) + 3) / 4, (M + 31) / 32);
        xq_gpu::k_txq_imma_gemm<KS, 4, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
            d_w32, N, nb, d_xq, M, out_segs, accumulate);
      }
    } else {
      const dim3 grid(((N >> 4) + 3) / 4, (M + 63) / 64);
      xq_gpu::k_txq_imma_gemm<KS, 8, 1, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
          d_w32, N, nb, d_xq, M, out_segs, accumulate);
    }
    return;
  }
  static const int txq_sm70_hmma = []() {
    const char* s = std::getenv("VX_TXQ_SM70_HMMA");
    return (s && s[0]) ? std::atoi(s) : 1;
  }();
  // Volta sm_70 Prefill (M >= 32 when HMMA active, else M >= 48): 2-stream overlapped strip-unpack + cuBLAS gemm_f16_tn_f32!
  if (allow_tc && M >= (txq_sm70_hmma ? 32 : 48) && (N & 15) == 0 &&
      run_xq_strip_cublas_prefill(
          stream, K, d_x_rot_f16, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, 16,
          [&](cudaStream_t st, int r_start, int n_strip, __half* dst_f16) {
            const int up_grid = std::min(320, ((n_strip >> 4) * (K >> 5) + 7) / 8);
            xq_gpu::k_unpack_txq_strip_f16<KS><<<up_grid, 256, 0, st>>>(d_w32, out_segs.row_scales, r_start, n_strip, K, dst_f16);
          })) {
    return;
  }
  // Volta sm_70 Batched Direct-0x6000 HMMA.884 for TXQ v1 (M=2..32, 0 B Stack, 2-Warp-Per-Strip!)
  // Guard against lower-arch PTX-JIT builds (e.g. compute_61 on V100) where __CUDA_ARCH__==700 body is stripped:
  // a compiled sm_70 instantiation always declares static SmemUnion (>= 8 KiB), whereas a stripped stub has 0 B.
  if (txq_sm70_hmma != 0 && allow_tc && cc == 70 && d_x_rot_f16 != nullptr &&
      M >= 2 && M <= 32 && (N & 15) == 0) {
    const int dev = vx::gpu::current_device_ordinal();
    static int8_t txq_hmma_sm70_ok[64] = {};
    bool has_sm70_body = false;
    if (dev >= 0 && dev < 64 && txq_hmma_sm70_ok[dev] != 0) {
      has_sm70_body = (txq_hmma_sm70_ok[dev] > 0);
    } else if (dev >= 0) {
      cudaFuncAttributes attr{};
      has_sm70_body =
          (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(xq_gpu::k_txq_hmma_sm70<KS, 1, 1, OutSeg4>)) == cudaSuccess) &&
          (attr.sharedSizeBytes >= 1024u);
      if (!has_sm70_body) (void)cudaGetLastError();
      if (dev < 64) txq_hmma_sm70_ok[dev] = has_sm70_body ? 1 : -1;
    }
    if (has_sm70_body) {
      static vx::gpu::PerDeviceOnce txq_hmma_attr;
      if (txq_hmma_attr.needs_init(dev, stream)) {
        (void)cudaFuncSetAttribute(xq_gpu::k_txq_hmma_sm70<KS, 1, 1, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(xq_gpu::k_txq_hmma_sm70<KS, 1, 2, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(xq_gpu::k_txq_hmma_sm70<KS, 2, 1, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(xq_gpu::k_txq_hmma_sm70<KS, 2, 2, OutSeg4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        txq_hmma_attr.mark_done(dev);
      }
      const bool sk2 = (N <= 8192 && nb >= 4);
      const int grid = sk2 ? (N >> 4) : (((N >> 4) + 1) / 2);
      for (int m0 = 0; m0 < M; m0 += 16) {
        const int mn = std::min(16, M - m0);
        const __half* x_sub = d_x_rot_f16 + static_cast<size_t>(m0) * K;
        const OutSeg4 sub_segs = offset_out_segs_rows(out_segs, m0);
        if (mn <= 8) {
          if (sk2) xq_gpu::k_txq_hmma_sm70<KS, 1, 2, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, x_sub, mn, sub_segs, accumulate);
          else     xq_gpu::k_txq_hmma_sm70<KS, 1, 1, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, x_sub, mn, sub_segs, accumulate);
        } else {
          if (sk2) xq_gpu::k_txq_hmma_sm70<KS, 2, 2, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, x_sub, mn, sub_segs, accumulate);
          else     xq_gpu::k_txq_hmma_sm70<KS, 2, 1, OutSeg4><<<grid, 128, 0, stream>>>(d_w32, N, nb, x_sub, mn, sub_segs, accumulate);
        }
      }
      return;
    }
  }
  // Low-latency Coalesced LDG.128 Zero-SHFL SMEM-W dp4a (M=1 Zero-Barrier 4-Warp + SM-aware Split-K!)
  if (d_xq != nullptr && (N & 15) == 0) {
    if (M == 1) {
      const int n_strips = N >> 4;
      const int dev = vx::gpu::current_device_ordinal();
      const int sm_cnt = vx::gpu::query_device_exec_info(dev, stream).sm_count;
      if (N > 8192) {
        if (sm_cnt >= 80 && nb >= 16 && n_strips <= 4096) {
          // High-SM (A100/H100) GateUp: 1 strip/CTA x 4 warps = 1,536 CTAs (46.5 warps/SM vs 11.6 on 4warp!).
          xq_gpu::k_txq_dp4a_gemv<KS, 1, 4, FitqAct128, OutSeg4, 1><<<n_strips, 128, 0, stream>>>(
              d_w32, N, nb, d_xq, 1, out_segs, accumulate);
        } else {
          // Zero-barrier 4-warp/4-strip streaming dp4a.u32.s32 GEMV (0 __syncthreads(), 0 sm_red).
          const int grid4 = (n_strips + 3) / 4;
          xq_gpu::k_txq_dp4a_m1_4warp<KS, FitqAct128, OutSeg4><<<grid4, 128, 0, stream>>>(
              d_w32, N, nb, d_xq, out_segs, accumulate);
        }
      } else if (sm_cnt >= 80 && accumulate && N <= 4096 && nb >= 24) {
        xq_gpu::k_txq_dp4a_gemv<KS, 1, 8, FitqAct128, OutSeg4, 3><<<dim3(n_strips, 3), 256, 0, stream>>>(
            d_w32, N, nb, d_xq, 1, out_segs, true);
      } else if ((sm_cnt >= 80 && nb >= 16) || (sm_cnt > 48 && nb >= 24)) {
        xq_gpu::k_txq_dp4a_gemv<KS, 1, 8, FitqAct128, OutSeg4, 1><<<n_strips, 256, 0, stream>>>(
            d_w32, N, nb, d_xq, 1, out_segs, accumulate);
      } else if (nb >= 8) {
        // Low/mid-SM GPUs (sm_cnt <= 48, e.g. RTX 3060 / T4) or smaller K: NWARPS=4 halves SMEM/CTA & doubles occupancy!
        xq_gpu::k_txq_dp4a_gemv<KS, 1, 4, FitqAct128, OutSeg4, 1><<<n_strips, 128, 0, stream>>>(
            d_w32, N, nb, d_xq, 1, out_segs, accumulate);
      } else if (nb >= 4) {
        xq_gpu::k_txq_dp4a_gemv<KS, 1, 2, FitqAct128, OutSeg4, 1><<<n_strips, 64, 0, stream>>>(
            d_w32, N, nb, d_xq, 1, out_segs, accumulate);
      } else {
        xq_gpu::k_txq_dp4a_gemv<KS, 1, 1, FitqAct128, OutSeg4, 1><<<n_strips, 32, 0, stream>>>(
            d_w32, N, nb, d_xq, 1, out_segs, accumulate);
      }
    } else if (M <= 8) {
      const dim3 grid(((N >> 4) + 3) / 4, 1);
      xq_gpu::k_txq_dp4a_batch_sm70<KS, 8, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
          d_w32, N, nb, d_xq, M, out_segs, accumulate);
    } else {
      const dim3 grid(((N >> 4) + 3) / 4, (M + 15) / 16);
      xq_gpu::k_txq_dp4a_batch_sm70<KS, 16, FitqAct128, OutSeg4><<<grid, 128, 0, stream>>>(
          d_w32, N, nb, d_xq, M, out_segs, accumulate);
    }
    return;
  }
  xq_gpu::k_txq_exact_fp32_gemv<KS, OutSeg4><<<(N + 15) / 16, 128, 0, stream>>>(
      d_w32, N, K, d_x_rot, M, out_segs, accumulate);
}

inline void launch_dense_linear_segs_cuda(cudaStream_t stream, uint32_t type,
                                          const uint8_t* d_w, size_t rb, int N, int K,
                                          const float* d_x, int ldx,
                                          const FitqAct128* d_xq, const float* d_x_rot, const float* d_x_sum,
                                          int M, const OutSeg4& out_segs,
                                          bool accumulate = false, bool exact_fp32 = false, bool allow_tc = true,
                                          const __half* d_x_rot_f16 = nullptr, bool force_wmma_fp16 = false,
                                          void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0,
                                          bool fitq_sp = false, bool prefer_two_term = false,
                                          bool pre_quant_nvfp4 = false, bool allow_adapair = true,
                                          bool allow_imma4 = false, bool pre_quant_ada_fp8 = false,
                                          bool allow_volta_q4k = false, bool allow_volta_mmq = false,
                                          bool act_f16_is_unrotated = false) {
  if (N <= 0 || M <= 0) return;
  if (type == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4) &&
      (fitq_sp || d_x_rot_f16 != nullptr || pre_quant_nvfp4 || pre_quant_ada_fp8)) {
    dispatch_nvfp4_linear_sm120(stream, d_w, N, K, d_x, ldx, d_x_rot_f16, M, out_segs, accumulate,
                                exact_fp32, allow_tc, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp,
                                prefer_two_term, pre_quant_nvfp4, force_wmma_fp16, pre_quant_ada_fp8);
    return;
  }
  if (type == static_cast<uint32_t>(vx::GgmlType::MXFP8) ||
      (type == static_cast<uint32_t>(vx::GgmlType::MXFP4) && d_x_rot_f16 != nullptr)) {
    dispatch_mxfp_linear_sm120(stream, type, d_w, rb, N, K, d_x, ldx, d_x_rot_f16, M, out_segs, accumulate,
                               exact_fp32, allow_tc, d_w_unpack_scratch, unpack_scratch_bytes, force_wmma_fp16);
    return;
  }
  if (vx::quant::fitq::is_fitq(static_cast<int>(type))) {
    switch (type) {
      case vx::quant::fitq::kFITQ_T2:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T2>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_imma4);
        return;
      case vx::quant::fitq::kFITQ_T2P5:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T2P5>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_imma4);
        return;
      case vx::quant::fitq::kFITQ_T3:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T3>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_imma4);
        return;
      case vx::quant::fitq::kFITQ_T3P5:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T3P5>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_imma4);
        return;
      case vx::quant::fitq::kFITQ_T4:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T4>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_imma4);
        return;
      case vx::quant::fitq::kFITQ_T5:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T5>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_imma4);
        return;
      default:
        break;
    }
  }
  if (vx::quant::vtq::is_vtq(static_cast<int>(type))) {
    switch (type) {
      case vx::quant::vtq::kVTQ_T2:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T2>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_adapair, pre_quant_ada_fp8);
        return;
      case vx::quant::vtq::kVTQ_T2P5:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T2P5>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_adapair, pre_quant_ada_fp8);
        return;
      case vx::quant::vtq::kVTQ_T3:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T3>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_adapair, pre_quant_ada_fp8);
        return;
      case vx::quant::vtq::kVTQ_T3P5:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T3P5>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_adapair, pre_quant_ada_fp8);
        return;
      case vx::quant::vtq::kVTQ_T4:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T4>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_adapair, pre_quant_ada_fp8);
        return;
      case vx::quant::vtq::kVTQ_T5:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T5>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp, allow_adapair, pre_quant_ada_fp8);
        return;
      default:
        break;
    }
  }
  if (vx::ggml_is_vxq2(type)) {
    switch (static_cast<int>(type) - 80) {
      case  0: dispatch_vxq2_linear_typed< 0>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  1: dispatch_vxq2_linear_typed< 1>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  2: dispatch_vxq2_linear_typed< 2>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  3: dispatch_vxq2_linear_typed< 3>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  4: dispatch_vxq2_linear_typed< 4>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  5: dispatch_vxq2_linear_typed< 5>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  6: dispatch_vxq2_linear_typed< 6>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  7: dispatch_vxq2_linear_typed< 7>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  8: dispatch_vxq2_linear_typed< 8>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  9: dispatch_vxq2_linear_typed< 9>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case 10: dispatch_vxq2_linear_typed<10>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case 11: dispatch_vxq2_linear_typed<11>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      default: dispatch_vxq2_linear_typed<12>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
    }
  }
  if (vx::ggml_is_atxq(type)) {
    switch (static_cast<int>(type) - 96) {
      case  0: dispatch_atxq_linear_typed< 0>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  1: dispatch_atxq_linear_typed< 1>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  2: dispatch_atxq_linear_typed< 2>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  3: dispatch_atxq_linear_typed< 3>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  4: dispatch_atxq_linear_typed< 4>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  5: dispatch_atxq_linear_typed< 5>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  6: dispatch_atxq_linear_typed< 6>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  7: dispatch_atxq_linear_typed< 7>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  8: dispatch_atxq_linear_typed< 8>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case  9: dispatch_atxq_linear_typed< 9>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case 10: dispatch_atxq_linear_typed<10>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      case 11: dispatch_atxq_linear_typed<11>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
      default: dispatch_atxq_linear_typed<12>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp); return;
    }
  }
  if (vx::ggml_is_txq(type)) {
    switch (xq::txq::txq_ks_from_id(static_cast<int>(type))) {
      case 3: dispatch_txq_linear_typed<3>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes); return;
      case 4: dispatch_txq_linear_typed<4>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes); return;
      case 5: dispatch_txq_linear_typed<5>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes); return;
      case 6: dispatch_txq_linear_typed<6>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes); return;
      case 7: dispatch_txq_linear_typed<7>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes); return;
      default: dispatch_txq_linear_typed<8>(stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes); return;
    }
  }
  if (ggml_gpu::is_standard_ggml_gpu_type(type)) {
    if (!exact_fp32 && allow_tc && M >= 16 && d_w_unpack_scratch != nullptr && unpack_scratch_bytes > 0) {
      drain_prefill_overlap_if_pending(stream, d_w_unpack_scratch);
    }
    if (allow_volta_q4k && !exact_fp32 && allow_tc &&
        try_launch_q4k_tc_sm70(stream, type, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate)) {
      return;
    }
    if (allow_volta_mmq && !exact_fp32 && allow_tc &&
        try_launch_q4k_mmq_sm70(stream, type, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate,
                                d_w_unpack_scratch, unpack_scratch_bytes)) {
      return;
    }
    // Pass clean unrotated FP16 activations ONLY when caller explicitly certifies `act_f16_is_unrotated`
    // so FWHT/Quadpair-rotated `d_x_rot_f16` from FITQ/VTQ is never aliased as raw FP16.
    const __half* raw_act_f16 = act_f16_is_unrotated ? d_x_rot_f16 : nullptr;
#if defined(CX_ARCH_PACK_HOPPER)
    {
      // Pillar 1-3: Fail-closed Hopper Split-Q8S planar layout dispatcher (`fitq_sp == true` for `Q8_0` on cc==90).
      // Handles ALL M >= 1, exact_fp32, !allow_tc, and OutSeg4 so a Q8S buffer NEVER falls through to raw 34B Q8_0!
      if (type == static_cast<uint32_t>(vx::GgmlType::Q8_0) &&
          fitq_sp && (K & 127) == 0 && out_segs.row_scales == nullptr &&
          current_device_cc() == 90) {
        vx::arch::hopper::HopperOutSeg4 hseg{};
        hseg.nseg = out_segs.nseg;
        for (int s = 0; s < 4; ++s) {
          hseg.y[s] = out_segs.y[s];
          hseg.end_row[s] = out_segs.end_row[s];
          hseg.ldy[s] = out_segs.ldy[s];
          hseg.scale[s] = out_segs.scale[s];
        }
        if (vx::arch::hopper::hopper_launch_q8s_linear(
                d_w, N, K, d_x, ldx, M, hseg, accumulate,
                exact_fp32 || force_wmma_fp16, allow_tc,
                d_w_unpack_scratch, unpack_scratch_bytes, stream)) {
          return;
        }
      }
      // Live H100 A/B proved Hopper Q8_0 FP8 WGMMA beats both sm_80 IMMA (+16%..+41%) and cuBLAS FP16 (+24%) at M>=32.
      constexpr int hopper_q8_min_m = 32;
      if (type == static_cast<uint32_t>(vx::GgmlType::Q8_0) && !fitq_sp &&
          !exact_fp32 && allow_tc && !force_wmma_fp16 &&
          M >= hopper_q8_min_m && (K & 127) == 0 && out_segs.row_scales == nullptr &&
          d_w_unpack_scratch != nullptr && unpack_scratch_bytes > 0 &&
          current_device_cc() == 90) {
        vx::arch::hopper::HopperOutSeg4 hseg{};
        hseg.nseg = out_segs.nseg;
        for (int s = 0; s < 4; ++s) {
          hseg.y[s] = out_segs.y[s];
          hseg.end_row[s] = out_segs.end_row[s];
          hseg.ldy[s] = out_segs.ldy[s];
          hseg.scale[s] = out_segs.scale[s];
        }
        if (vx::arch::hopper::hopper_launch_q8_0_linear(
                d_w, rb, N, K, d_x, ldx, raw_act_f16, M,
                hseg, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, stream)) {
          return;
        }
      }
    }
#endif
    if (ggml_gpu::dispatch_ggml_standard_linear_sm86(
            stream, type, d_w, rb, N, K, d_x, ldx, raw_act_f16, M, out_segs, accumulate,
            exact_fp32, allow_tc, d_w_unpack_scratch, unpack_scratch_bytes)) {
      return;
    }
  }
  if (!exact_fp32 && allow_tc && M >= 16 && d_w_unpack_scratch != nullptr && unpack_scratch_bytes > 0) {
    if (launch_generic_cublas_prefill(stream, type, d_w, rb, N, K, d_x, ldx, M,
                                      out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes)) {
      return;
    }
  }
  launch_generic_typed_gemv(stream, type, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate);
}

inline void launch_dense_linear_cuda(cudaStream_t stream, uint32_t type,
                                     const uint8_t* d_w, size_t rb, int N, int K,
                                     const float* d_x, int ldx,
                                     const FitqAct128* d_xq, const float* d_x_rot, const float* d_x_sum,
                                     int M, float* d_y, int ldy,
                                     bool accumulate = false, bool exact_fp32 = false, bool allow_tc = true,
                                     const __half* d_x_rot_f16 = nullptr, bool force_wmma_fp16 = false,
                                     void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0,
                                     bool fitq_sp = false, bool allow_adapair = true,
                                     float out_scale = 1.0f, bool allow_imma4 = false,
                                     bool allow_volta_q4k = false, const float* row_scales = nullptr) {
  launch_dense_linear_segs_cuda(stream, type, d_w, rb, N, K, d_x, ldx, d_xq, d_x_rot, d_x_sum,
                                M, OutSeg4::single(d_y, N, ldy, out_scale, row_scales), accumulate, exact_fp32, allow_tc,
                                d_x_rot_f16, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp,
                                false, false, allow_adapair, allow_imma4, false, allow_volta_q4k);
}


// Wave 3B (Pillar 2): Zero-Spill FITQ DirectPush LL16 Epilogue (`world in {2, 3, 4}`).
// Publishes payload words with `st.relaxed.sys.global.u32` then sequence with `st.release.sys.global.u32`.
__device__ __forceinline__ void fitq_ll16_st_rel(uint4* p, uint4 v) {
  uint32_t* u = reinterpret_cast<uint32_t*>(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(u + 0), "r"(v.x) : "memory");
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(u + 1), "r"(v.y) : "memory");
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(u + 2), "r"(v.z) : "memory");
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(u + 3), "r"(v.w) : "memory");
#else
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 0), "r"(v.x) : "memory");
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 1), "r"(v.y) : "memory");
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 2), "r"(v.z) : "memory");
  __threadfence_system();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 3), "r"(v.w) : "memory");
#endif
}

template <bool USE_F16, int N_PEERS>
static __global__ void __launch_bounds__(128) k_fitq_direct_push_ll16_epilogue(
    const float* __restrict__ d_proj,
    int D, int C,
    uint4* peer0, uint4* peer1, uint4* peer2,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id) {
  constexpr int kPktsPerBlk = USE_F16 ? 22 : 43;
  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  const int col0 = b0 << 7;
  const uint32_t seq = (((*d_epoch_ptr) & 0x3FFFFFu) << 10) | static_cast<uint32_t>((sync_id + 1) & 0x3FF);
  const size_t pkt_base = (static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b0)) * kPktsPerBlk;
  const float* src = d_proj + static_cast<size_t>(m) * D + col0;
  uint4* peers[3] = {peer0, peer1, peer2};
  const int n_pkts = n_blk * kPktsPerBlk;

  if constexpr (USE_F16) {
    for (int p = tid; p < n_pkts; p += 128) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int loc = p_blk * 6;
      const float* sb = src + (bl_loc << 7);
      auto sat = [](float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
      const __half2 h01 = __floats2half2_rn(sat(sb[loc]), sat((loc + 1 < 128) ? sb[loc + 1] : 0.0f));
      const __half2 h23 = __floats2half2_rn(sat((loc + 2 < 128) ? sb[loc + 2] : 0.0f),
                                            sat((loc + 3 < 128) ? sb[loc + 3] : 0.0f));
      const __half2 h45 = __floats2half2_rn(sat((loc + 4 < 128) ? sb[loc + 4] : 0.0f),
                                            sat((loc + 5 < 128) ? sb[loc + 5] : 0.0f));
      const uint4 pkt = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                                   *reinterpret_cast<const uint32_t*>(&h23),
                                   *reinterpret_cast<const uint32_t*>(&h45), seq);
#pragma unroll
      for (int k = 0; k < N_PEERS; ++k) {
        fitq_ll16_st_rel(peers[k] + pkt_base + p, pkt);
      }
    }
  } else {
    for (int p = tid; p < n_pkts; p += 128) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int loc = p_blk * 3;
      const float* sb = src + (bl_loc << 7);
      const uint4 pkt = make_uint4(__float_as_uint(sb[loc]),
                                   __float_as_uint((loc + 1 < 128) ? sb[loc + 1] : 0.0f),
                                   __float_as_uint((loc + 2 < 128) ? sb[loc + 2] : 0.0f), seq);
#pragma unroll
      for (int k = 0; k < N_PEERS; ++k) {
        fitq_ll16_st_rel(peers[k] + pkt_base + p, pkt);
      }
    }
  }
}

inline void launch_fitq_direct_push_ll16_epilogue(
    cudaStream_t stream, bool use_f16, int world,
    const float* d_proj, int M, int D, int cta_per_row,
    uint4* peer0, uint4* peer1, uint4* peer2,
    const uint32_t* d_epoch_ptr, int sync_id) {
  if (M <= 0 || D <= 0 || world < 2 || world > 4) return;
  const int C = (cta_per_row < 1) ? 1 : ((cta_per_row > 16) ? 16 : cta_per_row);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  if (world == 2) {
    if (use_f16) k_fitq_direct_push_ll16_epilogue<true, 1><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
    else k_fitq_direct_push_ll16_epilogue<false, 1><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
  } else if (world == 3) {
    if (use_f16) k_fitq_direct_push_ll16_epilogue<true, 2><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
    else k_fitq_direct_push_ll16_epilogue<false, 2><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
  } else {
    if (use_f16) k_fitq_direct_push_ll16_epilogue<true, 3><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
    else k_fitq_direct_push_ll16_epilogue<false, 3><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
  }
}

}  // namespace axd::kern::gpu
