#pragma once
// src/arch/blackwell/bw_mxfp8_vtq_moe_sm120.cuh
// BlackwellXceed Full-Rate MXFP8 (`mma.m16n8k32.kind::mxf8f6f4.block_scale.scale_vec::1X`) & VTQ 1.0 MoE Engine (sm_120a / sm_121a).
//
// Why MXFP8 on consumer/workstation Blackwell (sm_120a / sm_121a):
//   Plain FP8->FP32 (`mma.m16n8k32.f32.e4m3`) and FP16->FP32 (`mma.m16n8k16.f32.f16`) are HALF-RATE on GeForce/Workstation
//   Blackwell! Switching to block-scaled `kind::mxf8f6f4.block_scale.scale_vec::1X.ue8m0` restores FULL 2x RATE (838-920 TFLOPS
//   FP32-accum) while natively consuming:
//     1. DeepSeek-V4.1-Flash-1214 raw HF SafeTensors FP8 E4M3 + UE8M0 (32x32 block-wise or 1x32 row-wise) with ZERO conversion!
//     2. GGML_MXFP8 (id 70, 33 B / 32 elems) native dense/MoE tensors!
//     3. VTQ 1.0 (VTQ_T2..T5, ids 64..69) MoE prefill (on-the-fly in-CTA decode to MXFP8, ~3.8x faster than FP16-F32)!
//     4. VTQ 1.0 MoE decode (`hc3::Groups`, 0-ULP `0x4C00` FP16 + `__hfma2`)!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "arch/blackwell/bw_common_sm120.cuh"
#include "gpu/arch_policy.cuh"
#include "kern/hc3_expert.cuh"
#include "kern/pf_gemm.cuh"
#include "quant/vtq.h"

namespace vx::arch::blackwell {

#if defined(__CUDACC__)

// =================================================================================================
// 1. Dynamic FP32 / FP16 / BF16 -> MXFP8 (`E4M3FN` + `UE8M0-32`) Activation Quantizer
//    8-lane sub-warp per 32-element block -> 3 warp shuffles, 1-cycle `cvt.rn.satfinite.e4m3x2.f32`.
// =================================================================================================
template <typename SrcT>
__global__ void __launch_bounds__(256, 4) k_bw_quant_act_mxfp8_sm120(
    const SrcT* __restrict__ x, int64_t ldx, int M, int K,
    uint8_t* __restrict__ a_codes, uint8_t* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;  // 0..31 blocks per CTA
  const int sub_l = tid & 7;   // 0..7 lanes per 32-elem block (4 elems/lane)
  const int nb32 = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(M) * nb32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb32);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);
    const SrcT* xp = x + static_cast<int64_t>(r) * ldx + static_cast<int64_t>(b) * 32 + sub_l * 4;
    float v0, v1, v2, v3;
    if constexpr (std::is_same_v<SrcT, float>) {
      v0 = __ldg(xp + 0); v1 = __ldg(xp + 1); v2 = __ldg(xp + 2); v3 = __ldg(xp + 3);
    } else if constexpr (std::is_same_v<SrcT, __half>) {
      v0 = __half2float(__ldg(xp + 0)); v1 = __half2float(__ldg(xp + 1));
      v2 = __half2float(__ldg(xp + 2)); v3 = __half2float(__ldg(xp + 3));
    } else {
      v0 = __bfloat162float(__ldg(xp + 0)); v1 = __bfloat162float(__ldg(xp + 1));
      v2 = __bfloat162float(__ldg(xp + 2)); v3 = __bfloat162float(__ldg(xp + 3));
    }

    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));

    uint8_t sb = 0u;
    float inv_s = 0.0f;
    ue8m0_scale_from_amax<448>(mx, sb, inv_s);

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv_s, v1 * inv_s);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv_s, v3 * inv_s);
    reinterpret_cast<uint32_t*>(a_codes)[bi * 8 + sub_l] =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (sub_l == 0) a_scales[bi] = sb;
  }
}

// Pack #6: Q8_0 (34 B / 32 elems) -> Row-wise MXFP8 (E4M3FN + UE8M0-32) converter for full-rate 838 TFLOPS TC!
static __global__ void __launch_bounds__(256, 4) k_bw_dequant_q8_0_mxfp8_sm120(
    const uint8_t* __restrict__ w_q8, int64_t row_bytes, int m0, int mb, int K,
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;  // 0..31 blocks per CTA
  const int sub_l = tid & 7;   // 0..7 lanes per 32-elem block (4 elems/lane)
  const int nb32 = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(mb) * nb32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb32);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);
    const uint8_t* blk = w_q8 + static_cast<int64_t>(m0 + r) * row_bytes + static_cast<int64_t>(b) * 34;
    const float d_raw = vx::quant::vtq::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(blk)));
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const uint16_t u01 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + sub_l * 4));
    const uint16_t u23 = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + sub_l * 4));
    const int q0 = static_cast<int>(static_cast<int8_t>(u01 & 0xFFu));
    const int q1 = static_cast<int>(static_cast<int8_t>(u01 >> 8));
    const int q2 = static_cast<int>(static_cast<int8_t>(u23 & 0xFFu));
    const int q3 = static_cast<int>(static_cast<int8_t>(u23 >> 8));

    int qmax = max(max(abs(q0), abs(q1)), max(abs(q2), abs(q3)));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));

    const float amax = fabsf(d) * static_cast<float>(qmax);
    uint8_t sb = 0u;
    float inv_s = 0.0f;
    ue8m0_scale_from_amax<448>(amax, sb, inv_s);
    const float s = d * inv_s;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q0) * s, static_cast<float>(q1) * s);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q2) * s, static_cast<float>(q3) * s);
    reinterpret_cast<uint32_t*>(out_codes)[bi * 8 + sub_l] =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (sub_l == 0) out_scales[bi] = sb;
  }
}

// Pack #6B: HC Q8S Down (272 B / 256 elems: 256 int8 + 8 fp16 scales) -> Row-wise MXFP8 converter!
static __global__ void __launch_bounds__(256, 4) k_bw_dequant_hc_q8s_down_mxfp8_sm120(
    const uint8_t* __restrict__ w_q8s, int64_t row_bytes, int m0, int mb, int K,
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;
  const int sub_l = tid & 7;
  const int nb32 = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(mb) * nb32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb32);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);
    const int sb = b >> 3;
    const int in_sb = b & 7;
    const uint8_t* sbp = w_q8s + static_cast<int64_t>(m0 + r) * row_bytes + static_cast<int64_t>(sb) * 272;
    const float d_raw = vx::quant::vtq::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(sbp + 256) + in_sb));
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(sbp + in_sb * 32 + sub_l * 4));
    const int q0 = static_cast<int>(static_cast<int8_t>(qw & 0xFFu));
    const int q1 = static_cast<int>(static_cast<int8_t>((qw >> 8) & 0xFFu));
    const int q2 = static_cast<int>(static_cast<int8_t>((qw >> 16) & 0xFFu));
    const int q3 = static_cast<int>(static_cast<int8_t>((qw >> 24) & 0xFFu));

    int qmax = max(max(abs(q0), abs(q1)), max(abs(q2), abs(q3)));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));

    const float amax = fabsf(d) * static_cast<float>(qmax);
    uint8_t sb_e = 0u;
    float inv_s = 0.0f;
    ue8m0_scale_from_amax<448>(amax, sb_e, inv_s);
    const float s = d * inv_s;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q0) * s, static_cast<float>(q1) * s);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q2) * s, static_cast<float>(q3) * s);
    reinterpret_cast<uint32_t*>(out_codes)[bi * 8 + sub_l] =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (sub_l == 0) out_scales[bi] = sb_e;
  }
}

// Pack #6B: HC Q8S Up (K int8 + K/32 fp16 scales at row + K) -> Row-wise MXFP8 converter!
static __global__ void __launch_bounds__(256, 4) k_bw_dequant_hc_q8s_up_mxfp8_sm120(
    const uint8_t* __restrict__ w_q8s, int64_t row_bytes, int m0, int mb, int K,
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;
  const int sub_l = tid & 7;
  const int nb32 = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(mb) * nb32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb32);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);
    const uint8_t* wrow = w_q8s + static_cast<int64_t>(m0 + r) * row_bytes;
    const float d_raw = vx::quant::vtq::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(wrow + K) + b));
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(wrow + b * 32 + sub_l * 4));
    const int q0 = static_cast<int>(static_cast<int8_t>(qw & 0xFFu));
    const int q1 = static_cast<int>(static_cast<int8_t>((qw >> 8) & 0xFFu));
    const int q2 = static_cast<int>(static_cast<int8_t>((qw >> 16) & 0xFFu));
    const int q3 = static_cast<int>(static_cast<int8_t>((qw >> 24) & 0xFFu));

    int qmax = max(max(abs(q0), abs(q1)), max(abs(q2), abs(q3)));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));

    const float amax = fabsf(d) * static_cast<float>(qmax);
    uint8_t sb_e = 0u;
    float inv_s = 0.0f;
    ue8m0_scale_from_amax<448>(amax, sb_e, inv_s);
    const float s = d * inv_s;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q0) * s, static_cast<float>(q1) * s);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q2) * s, static_cast<float>(q3) * s);
    reinterpret_cast<uint32_t*>(out_codes)[bi * 8 + sub_l] =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (sub_l == 0) out_scales[bi] = sb_e;
  }
}

// =================================================================================================
// 2. Full-Rate Blackwell MXFP8 Linear GEMM (`m16n8k32.kind::mxf8f6f4.block_scale.scale_vec::1X`)
//    Supports THREE weight scale modes natively:
//      - SCALE_MODE == 0: Row-wise UE8M0 `w_scales[N, K/32]` (standard MXFP8 split layout)
//      - SCALE_MODE == 1: Block-32x32 UE8M0 `w_scales[ceil(N/32), ceil(K/32)]` (DeepSeek-V4.1-Flash-1214 raw HF FP8!)
//      - SCALE_MODE == 2: Interleaved GGML_MXFP8 (id 70, `33 B / 32 elems` canonical blocks)
//    BM = 128 (or 64), BN = 64, BK = 128, 2 stages -> 49.5 KiB SMEM (2 CTAs/SM on 99 KiB sm_120a/121a!).
// =================================================================================================
template <int SCALE_MODE, int BM = 128, int BN = 64>
__global__ void __launch_bounds__(256, 2) k_bw_mxfp8_linear_sm120(
    const uint8_t* __restrict__ b_codes_or_raw,
    const uint8_t* __restrict__ b_scales_opt,
    int64_t b_raw_rb, int N, int K,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    int M, float* __restrict__ y, int64_t ldy,
    bool accumulate, int epi, int group_m) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  static constexpr int kBK = 128;
  static constexpr int kStages = 2;
  static constexpr int kWM = BM / 2;
  static constexpr int kWN = BN / 4;
  static constexpr int kMmaM = kWM / 16;
  static constexpr int kMmaN = kWN / 8;  // 2 (BN=64)
  static constexpr int kACodeBytes = BM * kBK;
  static constexpr int kAScaleBytes = BM * 4;
  static constexpr int kAStage = kACodeBytes + kAScaleBytes;
  static constexpr int kMxBlockBytes = 33;
  static constexpr int kBRowNative = 4 * kMxBlockBytes;  // 132 B
  static constexpr int kBStage = (SCALE_MODE == 2) ? (BN * kBRowNative) : (BN * kBK + BN * 4);

  extern __shared__ __align__(128) uint8_t smem[];

  const int tok_tiles = (M + BM - 1) / BM;
  const int row_tiles = (N + BN - 1) / BN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;

  const int gm = max(1, group_m);
  const int num_pid_in_group = gm * row_tiles;
  const int group_id = cta_id / num_pid_in_group;
  const int first_m = group_id * gm;
  const int group_size_m = min(tok_tiles - first_m, gm);
  const int rem = cta_id - group_id * num_pid_in_group;
  const int tok_tile = first_m + (rem % group_size_m);
  const int row_tile = rem / group_size_m;
  const int token_begin = tok_tile * BM;
  const int row_begin = row_tile * BN;
  if (token_begin >= M || row_begin >= N) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int nkt = K >> 7;
  const int nb32 = K >> 5;

  auto issue_stage = [&](int stage, int kt) {
    uint8_t* as = smem + stage * kAStage;
    uint8_t* bs = smem + kStages * kAStage + stage * kBStage;

    constexpr int kA16 = BM * 8;
#pragma unroll
    for (int i = tid; i < kA16; i += 256) {
      const int r = i >> 3;
      const int q16 = i & 7;
      const int gt = token_begin + r;
      const bool pred = (gt < M);
      const size_t src_off = static_cast<size_t>(pred ? gt : 0) * K + static_cast<size_t>(kt) * kBK + (q16 << 4);
      vx::gpu::cp_async_cg_16B_pred(as + sw128_byte(r, q16 << 4), a_codes + src_off, pred);
    }
    if (tid < BM) {
      const int gt = token_begin + tid;
      const bool pred = (gt < M);
      const size_t sc_off = static_cast<size_t>(pred ? gt : 0) * nb32 + static_cast<size_t>(kt) * 4;
      vx::gpu::cp_async_ca_4B_pred(as + kACodeBytes + tid * 4, a_scales + sc_off, pred);
    }

    if constexpr (SCALE_MODE == 2) {
      constexpr int kBWords = BN * (kBRowNative / 4);
      for (int i = tid; i < kBWords; i += 256) {
        const int r = i / 33;
        const int w = i - r * 33;
        const int gr = row_begin + r;
        const bool pred = (gr < N);
        const uint8_t* src_p = b_codes_or_raw + static_cast<size_t>(pred ? gr : 0) * b_raw_rb +
                               static_cast<size_t>(kt) * kBRowNative + w * 4;
        vx::gpu::cp_async_ca_4B_pred(bs + r * kBRowNative + w * 4, src_p, pred);
      }
    } else {
      constexpr int kB16 = BN * 8;
#pragma unroll
      for (int i = tid; i < kB16; i += 256) {
        const int r = i >> 3;
        const int q16 = i & 7;
        const int gr = row_begin + r;
        const bool pred = (gr < N);
        const size_t src_off = static_cast<size_t>(pred ? gr : 0) * K + static_cast<size_t>(kt) * kBK + (q16 << 4);
        vx::gpu::cp_async_cg_16B_pred(bs + sw128_byte(r, q16 << 4), b_codes_or_raw + src_off, pred);
      }
      if (tid < BN) {
        const int gr = row_begin + tid;
        const bool pred = (gr < N);
        // SCALE_MODE == 0: row-wise [N, nb32]; SCALE_MODE == 1: DS4.1 32x32 block-wise [ceil(N/32), nb32].
        const int sc_row = (SCALE_MODE == 1) ? (gr >> 5) : gr;
        const size_t sc_off = static_cast<size_t>(pred ? sc_row : 0) * nb32 + static_cast<size_t>(kt) * 4;
        vx::gpu::cp_async_ca_4B_pred(bs + BN * kBK + tid * 4, b_scales_opt + sc_off, pred);
      }
    }
    vx::gpu::cp_async_commit();
  };

  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  float acc[kMmaM][kMmaN][4] = {};

  if (nkt > 0) issue_stage(0, 0);

  for (int kt = 0; kt < nkt; ++kt) {
    if (kt + 1 < nkt) {
      issue_stage((kt + 1) & 1, kt + 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const int st = kt & 1;
    const uint8_t* as = smem + st * kAStage;
    const uint8_t* bs = smem + kStages * kAStage + st * kBStage;
    const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kACodeBytes);

    uint32_t sfa[kMmaM];
#pragma unroll
    for (int mt = 0; mt < kMmaM; ++mt) {
      sfa[mt] = sanitize_ue8m0x4(asc[warp_m * kWM + mt * 16 + sfa_row]);
    }

    uint32_t sfb[kMmaN];
    const uint8_t* bp[kMmaN];
#pragma unroll
    for (int mn = 0; mn < kMmaN; ++mn) {
      const int sr = warp_n * kWN + mn * 8 + group;
      uint32_t v;
      if constexpr (SCALE_MODE == 2) {
        const uint8_t* p = bs + sr * kBRowNative;
        bp[mn] = p;
        v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[33]) << 8) |
            (static_cast<uint32_t>(p[66]) << 16) | (static_cast<uint32_t>(p[99]) << 24);
      } else {
        bp[mn] = bs;
        v = reinterpret_cast<const uint32_t*>(bs + BN * kBK)[sr];
      }
      sfb[mn] = sanitize_ue8m0x4(v);
    }

    auto mma_step = [&]<int KS>() {
      uint32_t af[kMmaM][4];
#pragma unroll
      for (int mt = 0; mt < kMmaM; ++mt) {
        vx::gpu::ldmatrix_m8n8_x4_b16(af[mt], as + sw128_byte(warp_m * kWM + mt * 16 + a_row, KS * 32 + a_col));
      }
      if constexpr (SCALE_MODE != 2) {
        uint32_t bf[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(bf, bs + sw128_byte(warp_n * kWN + b_ld_row, KS * 32 + b_ld_col));
#pragma unroll
        for (int mt = 0; mt < kMmaM; ++mt) {
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
              af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[0], bf[1], sfa[mt], sfb[0]);
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
              af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[2], bf[3], sfa[mt], sfb[1]);
        }
      } else {
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn) {
          constexpr int kOff = (KS * kMxBlockBytes + 1) & 3;
          const uint8_t* base_q = bp[mn] + KS * kMxBlockBytes + 1 - kOff;
          const uint32_t* w0 = reinterpret_cast<const uint32_t*>(base_q + 4 * tig);
          const uint32_t* w1 = reinterpret_cast<const uint32_t*>(base_q + 16 + 4 * tig);
          const uint32_t b0 = (kOff == 0) ? w0[0] : __funnelshift_r(w0[0], w0[1], 8 * kOff);
          const uint32_t b1 = (kOff == 0) ? w1[0] : __funnelshift_r(w1[0], w1[1], 8 * kOff);
#pragma unroll
          for (int mt = 0; mt < kMmaM; ++mt) {
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[mt][mn][0], acc[mt][mn][1], acc[mt][mn][2], acc[mt][mn][3],
                af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sfb[mn]);
          }
        }
      }
    };
    mma_step.template operator()<0>();
    mma_step.template operator()<1>();
    mma_step.template operator()<2>();
    mma_step.template operator()<3>();
    __syncthreads();
  }
  vx::gpu::cp_async_wait<0>();

#pragma unroll
  for (int mt = 0; mt < kMmaM; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int gt = token_begin + warp_m * kWM + mt * 16 + group + h * 8;
      if (gt >= M) continue;
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int gr0 = row_begin + warp_n * kWN + mn * 8 + tig * 2;
        if (gr0 < N) {
          float* dst = y + static_cast<int64_t>(gt) * ldy + gr0;
          const float v = vx::kern::epilogue(epi, acc[mt][mn][h * 2 + 0]);
          *dst = accumulate ? (*dst + v) : v;
        }
        if (gr0 + 1 < N) {
          float* dst = y + static_cast<int64_t>(gt) * ldy + gr0 + 1;
          const float v = vx::kern::epilogue(epi, acc[mt][mn][h * 2 + 1]);
          *dst = accumulate ? (*dst + v) : v;
        }
      }
    }
  }
#else
  (void)b_codes_or_raw; (void)b_scales_opt; (void)b_raw_rb; (void)N; (void)K;
  (void)a_codes; (void)a_scales; (void)M; (void)y; (void)ldy;
  (void)accumulate; (void)epi; (void)group_m;
#endif
}

// =================================================================================================
// 3. Blackwell VTQ 1.0 (`VTQ_T2..T5`) Coalesced SMEM Decoders, Fast 0x4C00->E4M3 Packer,
//    L2-Resident MXFP8 Activation Quantizer, and Unified Zero-Gather Prefill / Decode Kernels
// =================================================================================================
__device__ __forceinline__ uint16_t bw_smem_u16(const uint8_t* p) {
  return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t bw_smem_u32_u16(const uint8_t* p) {
  const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
  return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

__device__ __forceinline__ uint32_t bw_smem_u32_a4(const uint8_t* p) {
  return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint16_t bw_cvt_f16x2_to_e4m3x2_u16(__half2 h) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t out;
  const uint32_t in = *reinterpret_cast<const uint32_t*>(&h);
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(in));
  return out;
#else
  const float2 f = __half22float2(h);
  return vx::gpu::cvt_f32x2_to_e4m3x2_u16(f.x, f.y);
#endif
}

// Exact 0-ULP 0x4C00 half2 decode: 2 bytes of mw -> (1/64)*(m - 128) in [-2.0, +1.984375].
__device__ __forceinline__ __half2 bw_vtq_m2_to_h2_scaled64(uint32_t m4, uint32_t sel) {
  constexpr uint32_t kExp4C00Mask = 0x4C004C00u;  // FP16(16.0): ULP = 16/1024 = 1/64
  constexpr uint32_t kBias18H2    = 0x4C804C80u;  // FP16(18.0 = 16.0 + 128/64)
  const uint32_t raw = __byte_perm(m4, kExp4C00Mask, sel);
  return __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&kBias18H2));
}

// Zero-bank-conflict SMEM-LUT canonical VTQ slice decoder operating on SMEM-staged payload `sm_pay`.
// ALIGNED4=true uses single 4-byte LDS.32 (`sm_raw[r] + 4`); ALIGNED4=false uses 2-byte LDS.U16 (`sm_w`).
template <int VTYPE, bool ALIGNED4 = true>
__device__ __forceinline__ void bw_vtq_decode_slice_smem(
    const uint8_t* __restrict__ sm_pay, int q, int lane,
    const vx::quant::vtq::VtqSmemLut<VTYPE>& sm, uint32_t (&mw)[8]) {
  using namespace vx::quant::vtq;
  auto rd16 = [](const uint8_t* p) -> uint16_t { return bw_smem_u16(p); };
  auto rd32 = [](const uint8_t* p) -> uint32_t {
    if constexpr (ALIGNED4) return bw_smem_u32_a4(p);
    else return bw_smem_u32_u16(p);
  };
  int state = 0;
  if constexpr (VTYPE == kVTQ_T2) {
    const uint8_t* sp = sm_pay + q * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd16(sp + 2 * s));
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
      const uint32_t w = c ? ~r : r;
      const uint32_t u0 = (w >> 1) & 3u, u1 = (w >> 3) & 3u, u2 = (w >> 5) & 3u, u3 = (w >> 7) & 3u;
      const uint32_t u4 = (w >> 9) & 3u, u5 = (w >> 11) & 3u, u6 = (w >> 13) & 3u;
      const uint32_t u7 = (((w >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b2, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b2, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    const uint8_t* sp = sm_pay + q * 8;
    const uint32_t hi16 = static_cast<uint32_t>(rd16(sm_pay + 32 + q * 2));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd16(sp + 2 * s));
      const uint32_t h4 = (hi16 >> (4 * s)) & 0xFu;
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
      const uint32_t b = c ? ~r : r, h = c ? ~h4 : h4;
      const uint32_t u0 = ((b >> 1) & 3u) | ((h & 1u) << 2);
      const uint32_t u1 = ((b >> 3) & 3u) | (((h >> 1) & 1u) << 2);
      const uint32_t u2 = ((b >> 5) & 3u) | (((h >> 2) & 1u) << 2);
      const uint32_t u3 = ((b >> 7) & 3u) | (((h >> 3) & 1u) << 2);
      const uint32_t u4 = (b >> 9) & 3u, u5 = (b >> 11) & 3u, u6 = (b >> 13) & 3u;
      const uint32_t u7 = (((b >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b3, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b2, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (VTYPE == kVTQ_T3) {
    const uint8_t* sp = sm_pay + q * 8;
    const uint32_t hi32 = rd32(sm_pay + 32 + q * 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd16(sp + 2 * s)) | (((hi32 >> (8 * s)) & 0xFFu) << 16);
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
      const uint32_t w = c ? ~r : r;
      const uint32_t u0 = (w >> 1) & 7u,  u1 = (w >> 4) & 7u,  u2 = (w >> 7) & 7u,  u3 = (w >> 10) & 7u;
      const uint32_t u4 = (w >> 13) & 7u, u5 = (w >> 16) & 7u, u6 = (w >> 19) & 7u;
      const uint32_t u7 = (((w >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b3, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b3, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    const uint8_t* sp = sm_pay + q * 8;
    const uint32_t mid32 = rd32(sm_pay + 32 + q * 4);
    const uint32_t hi16  = static_cast<uint32_t>(rd16(sm_pay + 48 + q * 2));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd16(sp + 2 * s)) | (((mid32 >> (8 * s)) & 0xFFu) << 16);
      const uint32_t h4 = (hi16 >> (4 * s)) & 0xFu;
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
      const uint32_t b = c ? ~r : r, h = c ? ~h4 : h4;
      const uint32_t u0 = ((b >> 1) & 7u)  | ((h & 1u) << 3);
      const uint32_t u1 = ((b >> 4) & 7u)  | (((h >> 1) & 1u) << 3);
      const uint32_t u2 = ((b >> 7) & 7u)  | (((h >> 2) & 1u) << 3);
      const uint32_t u3 = ((b >> 10) & 7u) | (((h >> 3) & 1u) << 3);
      const uint32_t u4 = (b >> 13) & 7u, u5 = (b >> 16) & 7u, u6 = (b >> 19) & 7u;
      const uint32_t u7 = (((b >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b4, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b3, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (VTYPE == kVTQ_T4) {
    const uint8_t* sp = sm_pay + q * 16;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rd32(sp + 4 * s);
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 5) & 1u) << 1));
      const uint32_t w = c ? ~r : r;
      const uint32_t u0 = (w >> 1) & 15u,  u1 = (w >> 5) & 15u,  u2 = (w >> 9) & 15u,  u3 = (w >> 13) & 15u;
      const uint32_t u4 = (w >> 17) & 15u, u5 = (w >> 21) & 15u, u6 = (w >> 25) & 15u;
      const uint32_t u7 = (((w >> 29) & 7u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b4, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b4, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else {
    const uint8_t* sp = sm_pay + q * 16;
    const uint32_t hi32 = rd32(sm_pay + 64 + q * 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rd32(sp + 4 * s);
      const uint32_t h8 = (hi32 >> (8 * s)) & 0xFFu;
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 6) & 1u) << 1));
      const uint32_t lw = c ? ~r : r, hw = c ? ~h8 : h8;
      const uint32_t u0 = (lw >> 1)  & 31u;
      const uint32_t u1 = (lw >> 6)  & 31u;
      const uint32_t u2 = (lw >> 11) & 31u;
      const uint32_t u3 = (lw >> 16) & 31u;
      const uint32_t u4 = (lw >> 21) & 31u;
      const uint32_t u5 = (lw >> 26) & 31u;
      const uint32_t u6 = ((lw >> 31) | (hw << 1)) & 31u;
      const uint32_t u7 = (((hw >> 4) & 15u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b5, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b5, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  }
}

// Fast 0x4C00 __half2 -> `cvt.rn.satfinite.e4m3x2.f16x2` MXFP8 slice packer (~3x fewer insts than scalar I2F+FMUL).
__device__ __forceinline__ void bw_vtq_pack_slice_mxfp8(
    float d_row, const uint32_t (&mw)[8], int r, int q,
    uint8_t* __restrict__ b_codes, uint32_t* __restrict__ b_scales) {
  uint32_t max4 = 0u;
#pragma unroll
  for (int z = 0; z < 8; ++z) max4 = __vmaxu4(max4, __vabsdiffu4(mw[z], 0x80808080u));
  const uint32_t m01 = max(max4 & 0xFFu, (max4 >> 8) & 0xFFu);
  const uint32_t m23 = max((max4 >> 16) & 0xFFu, (max4 >> 24) & 0xFFu);
  const float amax = (0.5f * fabsf(d_row)) * static_cast<float>(max(m01, m23));
  uint8_t sb = 0u;
  float inv_sc = 0.0f;
  ue8m0_scale_from_amax<448>(amax, sb, inv_sc);
  const __half2 h_mult = __float2half2_rn((32.0f * d_row) * inv_sc);
  reinterpret_cast<uint8_t*>(&b_scales[r])[q] = sb;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    uint32_t pk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t w4 = mw[u * 4 + k];
      const __half2 h01 = __hmul2(bw_vtq_m2_to_h2_scaled64(w4, 0x5150u), h_mult);
      const __half2 h23 = __hmul2(bw_vtq_m2_to_h2_scaled64(w4, 0x5352u), h_mult);
      const uint16_t p0 = bw_cvt_f16x2_to_e4m3x2_u16(h01);
      const uint16_t p1 = bw_cvt_f16x2_to_e4m3x2_u16(h23);
      pk[k] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
    *reinterpret_cast<uint4*>(b_codes + sw128_byte(r, q * 32 + u * 16)) =
        make_uint4(pk[0], pk[1], pk[2], pk[3]);
  }
}

// Coalesced warp-cooperative load of 8 rows x 1 VTQ block (kBB bytes) into `sm_raw[r][2..kBB+1]`,
// using vectorized 32-bit LDG.E.32 + __funnelshift_r so payload lands 4-byte aligned at `&sm_raw[r][4]`
// (stride 84B -> 0 bank conflicts, 2x fewer global load insts than u16, 100% OOB-safe on tail block).
template <int VTYPE>
__device__ __forceinline__ void bw_vtq_warp_load_8rows_raw(
    const uint8_t* __restrict__ wbase, int64_t row_bytes, int kt,
    int row_begin, int N, int warp, int lane,
    uint8_t (&sm_raw)[64][84]) {
  static constexpr int kBB = vx::quant::vtq::Traits<VTYPE>::kBlockBytes;
  static constexpr int kPayU32 = (kBB - 2) >> 2;  // 8, 10, 12, 14, 16 (T4), 20 (T5)
  const int r_base = warp * 8;
  const int64_t kt_off = static_cast<int64_t>(kt) * kBB;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = r_base + i;
    const int gr = row_begin + r;
    if (gr < N) {
      const uint8_t* src = wbase + static_cast<int64_t>(gr) * row_bytes + kt_off;
      uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_raw[r][4]);
      if ((reinterpret_cast<uintptr_t>(src) & 3u) == 2u) {
        if (lane == 0) *reinterpret_cast<uint16_t*>(&sm_raw[r][2]) = __ldg(reinterpret_cast<const uint16_t*>(src));
        if (lane < kPayU32) dst32[lane] = __ldg(reinterpret_cast<const uint32_t*>(src + 2) + lane);
      } else {
        uint32_t w = 0u;
        if (lane < kPayU32) {
          w = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
        } else if (lane == kPayU32) {
          w = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src + kBB - 2)));
        }
        const uint32_t wn = __shfl_down_sync(0xFFFFFFFFu, w, 1);
        if (lane == 0) *reinterpret_cast<uint16_t*>(&sm_raw[r][2]) = static_cast<uint16_t>(w);
        if (lane < kPayU32) dst32[lane] = __funnelshift_r(w, wn, 16);
      }
    }
  }
  __syncwarp();
}

template <int VTYPE>
__device__ __forceinline__ void bw_vtq_warp_load_pack_8rows_mxfp8(
    const uint8_t* __restrict__ wbase, int64_t row_bytes, int kt,
    int row_begin, int N, int warp, int lane,
    const vx::quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    uint8_t (&sm_raw)[64][84],
    uint8_t* __restrict__ b_codes, uint32_t* __restrict__ b_scales) {
  bw_vtq_warp_load_8rows_raw<VTYPE>(wbase, row_bytes, kt, row_begin, N, warp, lane, sm_raw);

  const int r_base = warp * 8;
  const int j = lane >> 2;
  const int q = lane & 3;
  const int r = r_base + j;
  const int gr = row_begin + r;
  if (gr < N) {
    const float d_row = vx::quant::vtq::f16_to_f32(bw_smem_u16(&sm_raw[r][2]));
    uint32_t mw[8];
    bw_vtq_decode_slice_smem<VTYPE, true>(&sm_raw[r][4], q, lane, sm_lut, mw);
    bw_vtq_pack_slice_mxfp8(d_row, mw, r, q, b_codes, b_scales);
  } else {
    reinterpret_cast<uint8_t*>(&b_scales[r])[q] = 0u;
    *reinterpret_cast<uint4*>(b_codes + sw128_byte(r, q * 32 + 0))  = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(b_codes + sw128_byte(r, q * 32 + 16)) = make_uint4(0u, 0u, 0u, 0u);
  }
}

// One-pass R_64 rotation + Quadpair-ordered MXFP8 activation quantizer (`[M, K]` FP32 or FP16 -> L2-resident MXFP8).
// Output layout matches `decode_slice_canonical(q)` 1:1 so GEMM kernels `cp.async.cg.16B` directly from L2!
static __global__ void __launch_bounds__(256, 4) k_bw_vtq_rot_quant_mxfp8_f32_sm120(
    const float* __restrict__ src, int64_t ldx, int M, int K,
    uint8_t* __restrict__ a_codes, uint8_t* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_a = (lane >> 2) & 3;
  const int h64_a = (lane >> 4) & 1;
  const int sub4_a = lane & 3;
  const int nb128 = K >> 7;
  const int nb32 = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(M) * nb128;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 8 + warp; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb128);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb128);
    const float4 xv = __ldg(reinterpret_cast<const float4*>(
        src + static_cast<int64_t>(r) * ldx + static_cast<int64_t>(b) * 128 + lane * 4));
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
    vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    uint8_t sb = 0u;
    float inv_s = 0.0f;
    ue8m0_scale_from_amax<448>(amax, sb, inv_s);
    if (h64_a == 0 && sub4_a == 0) {
      a_scales[static_cast<int64_t>(r) * nb32 + b * 4 + q_a] = sb;
    }
    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv_s, v1 * inv_s);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv_s, v3 * inv_s);
    const int64_t dst_off = static_cast<int64_t>(r) * K + static_cast<int64_t>(b) * 128 + q_a * 32 + h64_a * 16 + sub4_a * 4;
    *reinterpret_cast<uint32_t*>(a_codes + dst_off) = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

static __global__ void __launch_bounds__(256, 4) k_bw_vtq_rot_quant_mxfp8_h16_sm120(
    const __half* __restrict__ src, int64_t ldx, int M, int K,
    uint8_t* __restrict__ a_codes, uint8_t* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_a = (lane >> 2) & 3;
  const int h64_a = (lane >> 4) & 1;
  const int sub4_a = lane & 3;
  const int nb128 = K >> 7;
  const int nb32 = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(M) * nb128;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 8 + warp; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb128);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb128);
    const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(
        src + static_cast<int64_t>(r) * ldx + static_cast<int64_t>(b) * 128 + lane * 4));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw2.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw2.y));
    float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
    vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    uint8_t sb = 0u;
    float inv_s = 0.0f;
    ue8m0_scale_from_amax<448>(amax, sb, inv_s);
    if (h64_a == 0 && sub4_a == 0) {
      a_scales[static_cast<int64_t>(r) * nb32 + b * 4 + q_a] = sb;
    }
    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv_s, v1 * inv_s);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv_s, v3 * inv_s);
    const int64_t dst_off = static_cast<int64_t>(r) * K + static_cast<int64_t>(b) * 128 + q_a * 32 + h64_a * 16 + sub4_a * 4;
    *reinterpret_cast<uint32_t*>(a_codes + dst_off) = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

// =================================================================================================
// 3b. Blackwell VTQ 1.0 (`VTQ_T2..T5`) On-The-Fly MXFP8 MoE Prefill Kernel (`PfGemmArgs`, T64/T32)
//     Upgraded with coalesced warp-load `sm_raw` + aligned LDS.32 + fast `0x4C00` -> `cvt.e4m3x2.f16x2`!
// =================================================================================================
template <int BM, int BN>
struct alignas(128) BwVtqMxSmem {
  uint8_t a_codes[BM * 128];
  uint32_t a_scales[BM];
  uint8_t b_codes[BN * 128];
  uint32_t b_scales[BN];
  uint8_t raw_w[64][84];
  int s_x[BM];
  int s_o[BM];
  float s_w[BM];
  float s_s[BM];
};

template <int VTYPE, int BM, int BN>
__global__ void __launch_bounds__(256, 2) k_bw_vtq_mxfp8_moe_sm120(const vx::kern::PfGemmArgs a) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  static constexpr int kWarpM = BM / 32;  // 1 (BM=32) or 2 (BM=64)
  static constexpr int kWarpN = 8 / kWarpM;
  static constexpr int kWM = BM / kWarpM;  // 32 -> kMmaM = 2
  static constexpr int kWN = BN / kWarpN;  // 16 -> kMmaN = 2
  static constexpr int kMmaM = 2;
  static constexpr int kMmaN = 2;

  __shared__ BwVtqMxSmem<BM, BN> sm;
  __shared__ VtqSmemLut<VTYPE> sm_lut;

  const int tid = static_cast<int>(threadIdx.x);
  const int N = a.M;
  const int K = a.K;
  int ntok = 0;
  int row_begin = 0;
  int token_begin = 0;
  const uint8_t* wbase = a.w;

  if (a.tiles) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= a.n_tiles[0]) return;
    const vx::kern::PfTile tl = a.tiles[tile_idx];
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    if (ntok <= 0) return;
    row_begin = static_cast<int>(blockIdx.x) * BN;
    if (row_begin >= N) return;
    wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
    if (tid < BM) {
      if (tid < ntok) {
        const int pos = tl.first + tid;
        const int cell = a.order[pos];
        const int xr = a.pos_x ? pos : (cell / a.x_div);
        sm.s_x[tid] = xr;
        sm.s_o[tid] = a.pos_o ? pos : (cell / a.o_div);
        sm.s_w[tid] = a.wts ? a.wts[cell] : 1.0f;
        sm.s_s[tid] = (xr >= 0 && a.xs) ? __ldg(a.xs + xr) : 1.0f;
      } else {
        sm.s_x[tid] = -1; sm.s_o[tid] = -1; sm.s_w[tid] = 0.0f; sm.s_s[tid] = 0.0f;
      }
    }
  } else {
    row_begin = static_cast<int>(blockIdx.x) * BN;
    token_begin = static_cast<int>(blockIdx.y) * BM;
    ntok = min(BM, a.n_tok - token_begin);
    if (ntok <= 0 || row_begin >= N) return;
    init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
    if (tid < BM) {
      const int xr = (tid < ntok) ? (token_begin + tid) : -1;
      sm.s_x[tid] = xr;
      sm.s_o[tid] = xr;
      sm.s_w[tid] = 1.0f;
      sm.s_s[tid] = (xr >= 0 && a.xs) ? __ldg(a.xs + xr) : 1.0f;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (kWarpM == 1) ? 0 : (warp >> 2);
  const int warp_n = (kWarpM == 1) ? warp : (warp & 3);

  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  float acc[kMmaM][kMmaN][4] = {};
  const int nkt = K >> 7;  // 1 VTQ 128-element superblock per kt step!

  // Warp-level R_64 rotation & Quadpair MXFP8 activation quantization coordinates:
  // 1 warp (32 lanes) handles 1 row x 128 elements (lane 0..15 -> [0..63], lane 16..31 -> [64..127]).
  // After rot128_2x64_in_reg, lanes {4*q + 0..3, 16 + 4*q + 0..3} hold the EXACT 32 elements matching
  // decode_slice_canonical(q) (`mw[0..3]` = [16*q..16*q+15], `mw[4..7]` = [64+16*q..64+16*q+15])!
  const int q_a = (lane >> 2) & 3;
  const int h64_a = (lane >> 4) & 1;
  const int sub4_a = lane & 3;
  const int c_ld = lane >> 1;      // 0..15 chunk of 8 halves in pf_x4
  const int h4_ld = (lane & 1) * 4;

  for (int kt = 0; kt < nkt; ++kt) {
    // 1) Load BM x 128 pf_x4 activations, apply R_64 rotation when !fitq_prerot, and quantize to MXFP8 in SMEM.
#pragma unroll
    for (int r_pass = 0; r_pass < BM; r_pass += 8) {
      const int r = r_pass + warp;
      const int gt = sm.s_x[r];
      if (gt >= 0) {
        const __half* hp = a.xh + 8 * (vx::kern::pf_x4(gt, K) + 8 * (static_cast<int64_t>(kt) * 16 + c_ld)) + h4_ld;
        const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(hp));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw2.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw2.y));
        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
        if (a.fitq_prerot == 0) {
          rot128_2x64_in_reg(v0, v1, v2, v3, lane);
        }
        // Reduce amax across the 8 lanes belonging to Quadpair slice q_a: {4*q_a+0..3, 16+4*q_a+0..3}.
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

        uint8_t sb = 0u;
        float inv_s = 0.0f;
        ue8m0_scale_from_amax<448>(amax, sb, inv_s);
        if (h64_a == 0 && sub4_a == 0) {
          reinterpret_cast<uint8_t*>(&sm.a_scales[r])[q_a] = sb;
        }
        const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv_s, v1 * inv_s);
        const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv_s, v3 * inv_s);
        const uint32_t pk = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
        *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, q_a * 32 + h64_a * 16) + sub4_a * 4) = pk;
      } else {
        if (h64_a == 0 && sub4_a == 0) {
          reinterpret_cast<uint8_t*>(&sm.a_scales[r])[q_a] = 0u;
        }
        *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, q_a * 32 + h64_a * 16) + sub4_a * 4) = 0u;
      }
    }

    // 2) Coalesced warp-load BN x 128 canonical VTQ weights into sm.raw_w -> fast 0x4C00 -> MXFP8 SMEM!
    if constexpr (BN == 64) {
      bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
          wbase, a.row_bytes, kt, row_begin, N, warp, lane, sm_lut, sm.raw_w, sm.b_codes, sm.b_scales);
    } else {
      bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
          wbase, a.row_bytes, kt, row_begin, N, warp, lane, sm_lut, sm.raw_w, sm.b_codes, sm.b_scales);
      bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
          wbase, a.row_bytes, kt, row_begin + 64, N, warp, lane, sm_lut, sm.raw_w,
          sm.b_codes + 64 * 128, sm.b_scales + 64);
    }
    __syncthreads();

    uint32_t sfa[kMmaM];
#pragma unroll
    for (int mt = 0; mt < kMmaM; ++mt) sfa[mt] = sm.a_scales[warp_m * kWM + mt * 16 + sfa_row];
    const uint32_t sfb0 = sm.b_scales[warp_n * kWN + group];
    const uint32_t sfb1 = sm.b_scales[warp_n * kWN + 8 + group];

    auto mma_step = [&]<int KS>() {
      uint32_t af[kMmaM][4];
#pragma unroll
      for (int mt = 0; mt < kMmaM; ++mt) {
        vx::gpu::ldmatrix_m8n8_x4_b16(af[mt], sm.a_codes + sw128_byte(warp_m * kWM + mt * 16 + a_row, KS * 32 + a_col));
      }
      uint32_t bf[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(bf, sm.b_codes + sw128_byte(warp_n * kWN + b_ld_row, KS * 32 + b_ld_col));
#pragma unroll
      for (int mt = 0; mt < kMmaM; ++mt) {
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
            af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[0], bf[1], sfa[mt], sfb0);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
            af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[2], bf[3], sfa[mt], sfb1);
      }
    };
    mma_step.template operator()<0>();
    mma_step.template operator()<1>();
    mma_step.template operator()<2>();
    mma_step.template operator()<3>();
    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < kMmaM; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok_loc = warp_m * kWM + mt * 16 + group + h * 8;
      if (tok_loc >= ntok) continue;
      const int orow = sm.s_o[tok_loc];
      const float rsc = sm.s_s[tok_loc];
      const float rwt = sm.s_w[tok_loc];
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int col0 = row_begin + warp_n * kWN + mn * 8 + tig * 2;
        const float v0 = acc[mt][mn][h * 2 + 0] * rsc;
        const float v1 = acc[mt][mn][h * 2 + 1] * rsc;
        if (col0 < N) {
          if (a.mode == vx::kern::PF_OUT_STORE) {
            a.y[static_cast<int64_t>(orow) * a.ldy + col0] = vx::kern::epilogue(a.epi, v0);
          } else {
            const float t = v0 * rwt;
            if (!(fabsf(t) < vx::kern::kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
            const long long f = __float2ll_rn(t * 68719476736.0f);
            atomicAdd(a.yfx + static_cast<int64_t>(orow) * N + col0, static_cast<unsigned long long>(f));
          }
        }
        if (col0 + 1 < N) {
          if (a.mode == vx::kern::PF_OUT_STORE) {
            a.y[static_cast<int64_t>(orow) * a.ldy + col0 + 1] = vx::kern::epilogue(a.epi, v1);
          } else {
            const float t = v1 * rwt;
            if (!(fabsf(t) < vx::kern::kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
            const long long f = __float2ll_rn(t * 68719476736.0f);
            atomicAdd(a.yfx + static_cast<int64_t>(orow) * N + col0 + 1, static_cast<unsigned long long>(f));
          }
        }
      }
    }
  }
#else
  (void)a;
#endif
}

// =================================================================================================
// 3c. Blackwell Unified Zero-Gather L2-Resident VTQ MXFP8 Prefill Kernels (`BM=64, BN=64, BK=128`):
//     1) `k_bw_vtq_mxfp8_gu_silu_l2_sm120`: Fused Gate+Up+SwiGLU reading L2 `x_codes` ONCE via cp.async!
//     2) `k_bw_vtq_mxfp8_down_l2_sm120`:    Down reading L2 `h_codes` via cp.async -> weighted `yfx`!
//     3) `k_bw_vtq_mxfp8_linear_l2_sm120`:  Dense/Latent VTQ linear GEMM (Mistral 5 Nano prefill!).
// =================================================================================================
struct alignas(128) BwVtqL2MxSmem {
  uint8_t a_codes[64 * 128];
  uint32_t a_scales[64];
  uint8_t b_codes[64 * 128];
  uint32_t b_scales[64];
  uint8_t raw_w[64][84];
  int s_x[64];
  int s_o[64];
  float s_w[64];
};

template <int VTYPE>
__global__ void __launch_bounds__(256, 2) k_bw_vtq_mxfp8_gu_silu_l2_sm120(
    const vx::kern::PfTile* __restrict__ tiles,
    const int32_t* __restrict__ n_tiles,
    const int32_t* __restrict__ order,
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    int64_t slab_gu, int64_t gu_row_bytes,
    int ff, int H, int k_keep,
    __half* __restrict__ hbuf_h16,
    unsigned int* __restrict__ d_flags) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  __shared__ BwVtqL2MxSmem sm;
  __shared__ VtqSmemLut<VTYPE> sm_lut;

  const int tid = static_cast<int>(threadIdx.x);
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= n_tiles[0]) return;
  const vx::kern::PfTile tl = tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && d_flags) atomicOr(d_flags, 2u);
    return;
  }
  const int ntok = tl.n;
  const int row_begin = static_cast<int>(blockIdx.x) * 64;
  if (ntok <= 0 || row_begin >= ff) return;

  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  if (tid < 64) {
    if (tid < ntok) {
      const int pos = tl.first + tid;
      sm.s_x[tid] = order[pos] / k_keep;
      sm.s_o[tid] = pos;
    } else {
      sm.s_x[tid] = -1;
      sm.s_o[tid] = -1;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  const uint8_t* w_gate = reinterpret_cast<const uint8_t*>(tl.w);
  const uint8_t* w_up = w_gate + slab_gu;
  const int nkt = H >> 7;
  const int nb32 = H >> 5;

  float acc_g[2][2][4] = {};
  float acc_u[2][2][4] = {};

  for (int kt = 0; kt < nkt; ++kt) {
    // 1) cp.async.cg.16B L2-resident MXFP8 A tile (64 x 128 B = 8 KiB, 2 loads/thread, 0 rotation/quant!)
#pragma unroll
    for (int i = tid; i < 64 * 8; i += 256) {
      const int r = i >> 3;
      const int q16 = i & 7;
      const int gt = sm.s_x[r];
      const bool pred = (gt >= 0);
      const size_t src_off = static_cast<size_t>(pred ? gt : 0) * H + static_cast<size_t>(kt) * 128 + (q16 << 4);
      vx::gpu::cp_async_cg_16B_pred(sm.a_codes + sw128_byte(r, q16 << 4), x_codes + src_off, pred);
    }
    if (tid < 64) {
      const int gt = sm.s_x[tid];
      const bool pred = (gt >= 0);
      const size_t sc_off = static_cast<size_t>(pred ? gt : 0) * nb32 + static_cast<size_t>(kt) * 4;
      vx::gpu::cp_async_ca_4B_pred(&sm.a_scales[tid], x_scales + sc_off, pred);
    }
    vx::gpu::cp_async_commit();

    // 2) Coalesced load + fast 0x4C00->MXFP8 pack for Gate weights (overlapped with A cp.async!)
    bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
        w_gate, gu_row_bytes, kt, row_begin, ff, warp, lane, sm_lut, sm.raw_w, sm.b_codes, sm.b_scales);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    uint32_t sfa[2];
    sfa[0] = sm.a_scales[warp_m * 32 + 0  + sfa_row];
    sfa[1] = sm.a_scales[warp_m * 32 + 16 + sfa_row];
    const uint32_t sfb_g0 = sm.b_scales[warp_n * 16 + group];
    const uint32_t sfb_g1 = sm.b_scales[warp_n * 16 + 8 + group];

    auto run_mma = [&](float (&acc)[2][2][4], uint32_t sfb0, uint32_t sfb1) {
      auto step = [&]<int KS>() {
        uint32_t af0[4], af1[4], bf[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes + sw128_byte(warp_m * 32 + 0  + a_row, KS * 32 + a_col));
        vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes + sw128_byte(warp_m * 32 + 16 + a_row, KS * 32 + a_col));
        vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes + sw128_byte(warp_n * 16 + b_ld_row,   KS * 32 + b_ld_col));
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], sfa[0], sfb0);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], sfa[0], sfb1);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], sfa[1], sfb0);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], sfa[1], sfb1);
      };
      step.template operator()<0>();
      step.template operator()<1>();
      step.template operator()<2>();
      step.template operator()<3>();
    };

    run_mma(acc_g, sfb_g0, sfb_g1);
    __syncthreads();

    // 3) Coalesced load + fast pack for Up weights reusing the exact same SMEM A tile!
    bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
        w_up, gu_row_bytes, kt, row_begin, ff, warp, lane, sm_lut, sm.raw_w, sm.b_codes, sm.b_scales);
    __syncthreads();

    const uint32_t sfb_u0 = sm.b_scales[warp_n * 16 + group];
    const uint32_t sfb_u1 = sm.b_scales[warp_n * 16 + 8 + group];
    run_mma(acc_u, sfb_u0, sfb_u1);
    __syncthreads();
  }

  // 4) Fused SwiGLU epilogue directly to L2-resident __half hbuf_h16 (2x smaller -> 32 MB < 96 MB L2!)
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok_loc = warp_m * 32 + mt * 16 + group + h * 8;
      if (tok_loc >= ntok) continue;
      const int pos = sm.s_o[tok_loc];
#pragma unroll
      for (int mn = 0; mn < 2; ++mn) {
        const int col0 = row_begin + warp_n * 16 + mn * 8 + tig * 2;
        if (col0 + 1 < ff) {
          const float g0 = acc_g[mt][mn][h * 2 + 0], u0 = acc_u[mt][mn][h * 2 + 0];
          const float g1 = acc_g[mt][mn][h * 2 + 1], u1 = acc_u[mt][mn][h * 2 + 1];
          const float v0 = fminf(fmaxf((g0 / (1.0f + __expf(-g0))) * u0, -65504.0f), 65504.0f);
          const float v1 = fminf(fmaxf((g1 / (1.0f + __expf(-g1))) * u1, -65504.0f), 65504.0f);
          *reinterpret_cast<__half2*>(hbuf_h16 + static_cast<int64_t>(pos) * ff + col0) = __floats2half2_rn(v0, v1);
        } else if (col0 < ff) {
          const float g0 = acc_g[mt][mn][h * 2 + 0], u0 = acc_u[mt][mn][h * 2 + 0];
          const float v0 = fminf(fmaxf((g0 / (1.0f + __expf(-g0))) * u0, -65504.0f), 65504.0f);
          hbuf_h16[static_cast<int64_t>(pos) * ff + col0] = __float2half_rn(v0);
        }
      }
    }
  }
#else
  (void)tiles; (void)n_tiles; (void)order; (void)x_codes; (void)x_scales;
  (void)slab_gu; (void)gu_row_bytes; (void)ff; (void)H; (void)k_keep; (void)hbuf_h16; (void)d_flags;
#endif
}

template <int VTYPE, bool F32_OUT = false>
__global__ void __launch_bounds__(256, 2) k_bw_vtq_mxfp8_down_l2_sm120(
    const vx::kern::PfTile* __restrict__ tiles,
    const int32_t* __restrict__ n_tiles,
    const int32_t* __restrict__ order,
    const float* __restrict__ wts,
    const uint8_t* __restrict__ h_codes,
    const uint8_t* __restrict__ h_scales,
    int64_t down_off, int64_t down_row_bytes,
    int H, int ff, int k_keep,
    unsigned long long* __restrict__ yfx,
    unsigned int* __restrict__ d_flags) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  __shared__ BwVtqL2MxSmem sm;
  __shared__ VtqSmemLut<VTYPE> sm_lut;

  const int tid = static_cast<int>(threadIdx.x);
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= n_tiles[0]) return;
  const vx::kern::PfTile tl = tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && d_flags) atomicOr(d_flags, 2u);
    return;
  }
  const int ntok = tl.n;
  const int row_begin = static_cast<int>(blockIdx.x) * 64;
  if (ntok <= 0 || row_begin >= H) return;

  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  if (tid < 64) {
    if (tid < ntok) {
      const int pos = tl.first + tid;
      const int cell = order[pos];
      sm.s_x[tid] = pos;
      sm.s_o[tid] = cell / k_keep;
      sm.s_w[tid] = wts ? wts[cell] : 1.0f;
    } else {
      sm.s_x[tid] = -1;
      sm.s_o[tid] = -1;
      sm.s_w[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  const uint8_t* w_dn = reinterpret_cast<const uint8_t*>(tl.w) + down_off;
  const int nkt = ff >> 7;
  const int nb32 = ff >> 5;

  float acc[2][2][4] = {};

  for (int kt = 0; kt < nkt; ++kt) {
#pragma unroll
    for (int i = tid; i < 64 * 8; i += 256) {
      const int r = i >> 3;
      const int q16 = i & 7;
      const int pos = sm.s_x[r];
      const bool pred = (pos >= 0);
      const size_t src_off = static_cast<size_t>(pred ? pos : 0) * ff + static_cast<size_t>(kt) * 128 + (q16 << 4);
      vx::gpu::cp_async_cg_16B_pred(sm.a_codes + sw128_byte(r, q16 << 4), h_codes + src_off, pred);
    }
    if (tid < 64) {
      const int pos = sm.s_x[tid];
      const bool pred = (pos >= 0);
      const size_t sc_off = static_cast<size_t>(pred ? pos : 0) * nb32 + static_cast<size_t>(kt) * 4;
      vx::gpu::cp_async_ca_4B_pred(&sm.a_scales[tid], h_scales + sc_off, pred);
    }
    vx::gpu::cp_async_commit();

    bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
        w_dn, down_row_bytes, kt, row_begin, H, warp, lane, sm_lut, sm.raw_w, sm.b_codes, sm.b_scales);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    uint32_t sfa[2];
    sfa[0] = sm.a_scales[warp_m * 32 + 0  + sfa_row];
    sfa[1] = sm.a_scales[warp_m * 32 + 16 + sfa_row];
    const uint32_t sfb0 = sm.b_scales[warp_n * 16 + group];
    const uint32_t sfb1 = sm.b_scales[warp_n * 16 + 8 + group];

    auto step = [&]<int KS>() {
      uint32_t af0[4], af1[4], bf[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes + sw128_byte(warp_m * 32 + 0  + a_row, KS * 32 + a_col));
      vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes + sw128_byte(warp_m * 32 + 16 + a_row, KS * 32 + a_col));
      vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes + sw128_byte(warp_n * 16 + b_ld_row,   KS * 32 + b_ld_col));
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], sfa[0], sfb0);
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], sfa[0], sfb1);
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], sfa[1], sfb0);
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], sfa[1], sfb1);
    };
    step.template operator()<0>();
    step.template operator()<1>();
    step.template operator()<2>();
    step.template operator()<3>();
    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok_loc = warp_m * 32 + mt * 16 + group + h * 8;
      if (tok_loc >= ntok) continue;
      const int orow = sm.s_o[tok_loc];
      const float rwt = sm.s_w[tok_loc];
#pragma unroll
      for (int mn = 0; mn < 2; ++mn) {
        const int col0 = row_begin + warp_n * 16 + mn * 8 + tig * 2;
        if (col0 < H) {
          const float t = acc[mt][mn][h * 2 + 0] * rwt;
          if constexpr (F32_OUT) {
            atomicAdd(reinterpret_cast<float*>(yfx) + static_cast<int64_t>(orow) * H + col0, t);
          } else {
            if (!(fabsf(t) < vx::kern::kPfFxLimit) && d_flags) atomicOr(d_flags, 1u);
            const long long f = __float2ll_rn(t * 68719476736.0f);
            atomicAdd(yfx + static_cast<int64_t>(orow) * H + col0, static_cast<unsigned long long>(f));
          }
        }
        if (col0 + 1 < H) {
          const float t = acc[mt][mn][h * 2 + 1] * rwt;
          if constexpr (F32_OUT) {
            atomicAdd(reinterpret_cast<float*>(yfx) + static_cast<int64_t>(orow) * H + col0 + 1, t);
          } else {
            if (!(fabsf(t) < vx::kern::kPfFxLimit) && d_flags) atomicOr(d_flags, 1u);
            const long long f = __float2ll_rn(t * 68719476736.0f);
            atomicAdd(yfx + static_cast<int64_t>(orow) * H + col0 + 1, static_cast<unsigned long long>(f));
          }
        }
      }
    }
  }
#else
  (void)tiles; (void)n_tiles; (void)order; (void)wts; (void)h_codes; (void)h_scales;
  (void)down_off; (void)down_row_bytes; (void)H; (void)ff; (void)k_keep; (void)yfx; (void)d_flags;
#endif
}

// Dense / Latent VTQ 1.0 MXFP8 Prefill Linear GEMM (`BM=64, BN=64`, Mistral 5 Nano `R >= 32`!)
template <int VTYPE>
__global__ void __launch_bounds__(256, 2) k_bw_vtq_mxfp8_linear_l2_sm120(
    const uint8_t* __restrict__ wbase, int64_t row_bytes, int N, int K,
    const uint8_t* __restrict__ x_codes, const uint8_t* __restrict__ x_scales, int M,
    float* __restrict__ Y, int64_t ld_y, bool add_to_y) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  __shared__ BwVtqL2MxSmem sm;
  __shared__ VtqSmemLut<VTYPE> sm_lut;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_begin = static_cast<int>(blockIdx.x) * 64;
  const int tok_begin = static_cast<int>(blockIdx.y) * 64;
  const int ntok = min(64, M - tok_begin);
  if (ntok <= 0 || row_begin >= N) return;

  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  const int nkt = K >> 7;
  const int nb32 = K >> 5;
  float acc[2][2][4] = {};

  for (int kt = 0; kt < nkt; ++kt) {
#pragma unroll
    for (int i = tid; i < 64 * 8; i += 256) {
      const int r = i >> 3;
      const int q16 = i & 7;
      const bool pred = (r < ntok);
      const size_t src_off = static_cast<size_t>(pred ? (tok_begin + r) : 0) * K + static_cast<size_t>(kt) * 128 + (q16 << 4);
      vx::gpu::cp_async_cg_16B_pred(sm.a_codes + sw128_byte(r, q16 << 4), x_codes + src_off, pred);
    }
    if (tid < 64) {
      const bool pred = (tid < ntok);
      const size_t sc_off = static_cast<size_t>(pred ? (tok_begin + tid) : 0) * nb32 + static_cast<size_t>(kt) * 4;
      vx::gpu::cp_async_ca_4B_pred(&sm.a_scales[tid], x_scales + sc_off, pred);
    }
    vx::gpu::cp_async_commit();

    bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
        wbase, row_bytes, kt, row_begin, N, warp, lane, sm_lut, sm.raw_w, sm.b_codes, sm.b_scales);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    uint32_t sfa[2];
    sfa[0] = sm.a_scales[warp_m * 32 + 0  + sfa_row];
    sfa[1] = sm.a_scales[warp_m * 32 + 16 + sfa_row];
    const uint32_t sfb0 = sm.b_scales[warp_n * 16 + group];
    const uint32_t sfb1 = sm.b_scales[warp_n * 16 + 8 + group];

    auto step = [&]<int KS>() {
      uint32_t af0[4], af1[4], bf[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes + sw128_byte(warp_m * 32 + 0  + a_row, KS * 32 + a_col));
      vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes + sw128_byte(warp_m * 32 + 16 + a_row, KS * 32 + a_col));
      vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes + sw128_byte(warp_n * 16 + b_ld_row,   KS * 32 + b_ld_col));
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], sfa[0], sfb0);
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], sfa[0], sfb1);
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], sfa[1], sfb0);
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], sfa[1], sfb1);
    };
    step.template operator()<0>();
    step.template operator()<1>();
    step.template operator()<2>();
    step.template operator()<3>();
    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok_loc = warp_m * 32 + mt * 16 + group + h * 8;
      if (tok_loc >= ntok) continue;
      const int gt = tok_begin + tok_loc;
#pragma unroll
      for (int mn = 0; mn < 2; ++mn) {
        const int col0 = row_begin + warp_n * 16 + mn * 8 + tig * 2;
        if (col0 < N) {
          float* dst = Y + static_cast<int64_t>(gt) * ld_y + col0;
          const float v = acc[mt][mn][h * 2 + 0];
          *dst = add_to_y ? (*dst + v) : v;
        }
        if (col0 + 1 < N) {
          float* dst = Y + static_cast<int64_t>(gt) * ld_y + col0 + 1;
          const float v = acc[mt][mn][h * 2 + 1];
          *dst = add_to_y ? (*dst + v) : v;
        }
      }
    }
  }
#else
  (void)wbase; (void)row_bytes; (void)N; (void)K;
  (void)x_codes; (void)x_scales; (void)M; (void)Y; (void)ld_y; (void)add_to_y;
#endif
}

// =================================================================================================
// 3d. Blackwell Pack #3: L2-Resident Micro-Batched VTQ->MXFP8 Dequant + Pure 2-Stage cp.async TC MoE
//     Decodes each expert's VTQ weights ONCE (instead of 2.5x-16x across T64 tiles) into a <=68 MiB
//     L2-resident MXFP8 slab inside PG.h's free tail (0 extra VRAM), then runs pure 838 TFLOPS TC!
// =================================================================================================
inline constexpr int kBwVtqMaxExp = 512;
inline constexpr int kBwVtqMaxBatches = 64;

struct BwVtqBatchTile {
  int32_t first;
  int32_t n;
  int32_t slot;
};

struct alignas(256) BwVtqBatchPlan {
  int32_t n_exp;
  int32_t n_batches;
  int32_t batch_size;
  int32_t overflow;
  uint64_t exp_w[kBwVtqMaxExp];
  int32_t batch_tile_off[kBwVtqMaxBatches + 1];
  // Followed immediately in memory by `BwVtqBatchTile tiles_out[max_tiles]`.
};

static __global__ void __launch_bounds__(256, 1) k_bw_vtq_plan_batches_sm120(
    const vx::kern::PfTile* __restrict__ tiles,
    const int32_t* __restrict__ n_tiles,
    int max_tiles, int batch_size, int max_batches,
    BwVtqBatchPlan* __restrict__ plan,
    unsigned int* __restrict__ d_flags) {
  __shared__ uint64_t ht_key[1024];
  __shared__ int16_t ht_val[1024];
  __shared__ int32_t b_cnt[kBwVtqMaxBatches];
  __shared__ int32_t b_cur[kBwVtqMaxBatches];
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < 1024; i += 256) {
    ht_key[i] = 0ull;
    ht_val[i] = -1;
  }
  if (tid < kBwVtqMaxBatches) {
    b_cnt[tid] = 0;
    b_cur[tid] = 0;
  }
  __syncthreads();

  if (tid == 0) {
    const int nt = min(n_tiles[0], max_tiles);
    const int cap_exp = min(kBwVtqMaxExp, batch_size * max_batches);
    int n_exp = 0;
    int overflow = 0;
    // Pass 1: discover unique experts and count tiles per batch.
    for (int t = 0; t < nt; ++t) {
      const vx::kern::PfTile tl = tiles[t];
      if (tl.w == 0ull) {
        if (d_flags) atomicOr(d_flags, 2u);
        continue;
      }
      if (tl.n <= 0) continue;
      uint32_t h = static_cast<uint32_t>(((tl.w >> 10) ^ (tl.w >> 21)) & 1023u);
      int eid = -1;
      for (int probe = 0; probe < 1024; ++probe) {
        const uint32_t idx = (h + static_cast<uint32_t>(probe)) & 1023u;
        const uint64_t k = ht_key[idx];
        if (k == tl.w) {
          eid = static_cast<int>(ht_val[idx]);
          break;
        }
        if (k == 0ull) {
          if (n_exp < cap_exp) {
            eid = n_exp++;
            ht_key[idx] = tl.w;
            ht_val[idx] = static_cast<int16_t>(eid);
            plan->exp_w[eid] = tl.w;
          } else {
            overflow = 1;
          }
          break;
        }
      }
      if (eid >= 0) {
        const int b = eid / batch_size;
        if (b < max_batches) b_cnt[b]++;
      }
    }
    int acc = 0;
    for (int b = 0; b < max_batches; ++b) {
      plan->batch_tile_off[b] = acc;
      b_cur[b] = acc;
      acc += b_cnt[b];
    }
    plan->batch_tile_off[max_batches] = acc;
    plan->n_exp = n_exp;
    plan->n_batches = (n_exp + batch_size - 1) / batch_size;
    plan->batch_size = batch_size;
    plan->overflow = overflow;

    // Pass 2: scatter compact BwVtqBatchTile entries sorted by batch.
    auto* out_tiles = reinterpret_cast<BwVtqBatchTile*>(plan + 1);
    for (int t = 0; t < nt; ++t) {
      const vx::kern::PfTile tl = tiles[t];
      if (tl.w == 0ull || tl.n <= 0) continue;
      uint32_t h = static_cast<uint32_t>(((tl.w >> 10) ^ (tl.w >> 21)) & 1023u);
      int eid = -1;
      for (int probe = 0; probe < 1024; ++probe) {
        const uint32_t idx = (h + static_cast<uint32_t>(probe)) & 1023u;
        const uint64_t k = ht_key[idx];
        if (k == tl.w) {
          eid = static_cast<int>(ht_val[idx]);
          break;
        }
        if (k == 0ull) break;
      }
      if (eid >= 0) {
        const int b = eid / batch_size;
        if (b < max_batches) {
          const int pos = b_cur[b]++;
          out_tiles[pos] = BwVtqBatchTile{tl.first, tl.n, eid - b * batch_size};
        }
      }
    }
  }
}

// High-occupancy dedicated VTQ -> MXFP8 global-L2 dequantizer (`128` threads = 4 warps = 32 rows/CTA, 0 __syncthreads in kt loop!).
// Outputs standard row-major Quadpair-ordered MXFP8 codes `[N, K]` + scales `[N, K/32]` directly into L2 cache.
template <int VTYPE>
__device__ __forceinline__ void bw_vtq_dequant_matrix_range_sm120(
    const uint8_t* __restrict__ wbase, int64_t row_bytes, int N, int K,
    int row_begin, int kt_begin, int kt_end, int warp, int lane,
    const vx::quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    uint8_t (&sm_raw)[32][84],
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales) {
  static constexpr int kBB = vx::quant::vtq::Traits<VTYPE>::kBlockBytes;
  static constexpr int kPayU32 = (kBB - 2) >> 2;
  const int r_base = warp * 8;
  const int j = lane >> 2;
  const int q = lane & 3;
  const int r_loc = r_base + j;
  const int gr_out = row_begin + r_loc;
  const int nb32 = K >> 5;

  for (int kt = kt_begin; kt < kt_end; ++kt) {
    const int64_t kt_off = static_cast<int64_t>(kt) * kBB;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = r_base + i;
      const int gr = row_begin + r;
      if (gr < N) {
        const uint8_t* src = wbase + static_cast<int64_t>(gr) * row_bytes + kt_off;
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_raw[r][4]);
        if ((reinterpret_cast<uintptr_t>(src) & 3u) == 2u) {
          if (lane == 0) *reinterpret_cast<uint16_t*>(&sm_raw[r][2]) = __ldg(reinterpret_cast<const uint16_t*>(src));
          if (lane < kPayU32) dst32[lane] = __ldg(reinterpret_cast<const uint32_t*>(src + 2) + lane);
        } else {
          uint32_t w = 0u;
          if (lane < kPayU32) {
            w = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
          } else if (lane == kPayU32) {
            w = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src + kBB - 2)));
          }
          const uint32_t wn = __shfl_down_sync(0xFFFFFFFFu, w, 1);
          if (lane == 0) *reinterpret_cast<uint16_t*>(&sm_raw[r][2]) = static_cast<uint16_t>(w);
          if (lane < kPayU32) dst32[lane] = __funnelshift_r(w, wn, 16);
        }
      }
    }
    __syncwarp();

    if (gr_out < N) {
      const float d_row = vx::quant::vtq::f16_to_f32(bw_smem_u16(&sm_raw[r_loc][2]));
      uint32_t mw[8];
      bw_vtq_decode_slice_smem<VTYPE, true>(&sm_raw[r_loc][4], q, lane, sm_lut, mw);

      uint32_t max4 = 0u;
#pragma unroll
      for (int z = 0; z < 8; ++z) max4 = __vmaxu4(max4, __vabsdiffu4(mw[z], 0x80808080u));
      const uint32_t m01 = max(max4 & 0xFFu, (max4 >> 8) & 0xFFu);
      const uint32_t m23 = max((max4 >> 16) & 0xFFu, (max4 >> 24) & 0xFFu);
      const float amax = (0.5f * fabsf(d_row)) * static_cast<float>(max(m01, m23));
      uint8_t sb = 0u;
      float inv_sc = 0.0f;
      ue8m0_scale_from_amax<448>(amax, sb, inv_sc);
      const __half2 h_mult = __float2half2_rn((32.0f * d_row) * inv_sc);

      // Coalesced 128B write-combining stores into L2 MXFP8 codes + 4B scale store.
      uint8_t* dst_c = out_codes + static_cast<int64_t>(gr_out) * K + static_cast<int64_t>(kt) * 128 + q * 32;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t pk[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t w4 = mw[u * 4 + k];
          const __half2 h01 = __hmul2(bw_vtq_m2_to_h2_scaled64(w4, 0x5150u), h_mult);
          const __half2 h23 = __hmul2(bw_vtq_m2_to_h2_scaled64(w4, 0x5352u), h_mult);
          const uint16_t p0 = bw_cvt_f16x2_to_e4m3x2_u16(h01);
          const uint16_t p1 = bw_cvt_f16x2_to_e4m3x2_u16(h23);
          pk[k] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
        }
        *reinterpret_cast<uint4*>(dst_c + u * 16) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
      out_scales[static_cast<int64_t>(gr_out) * nb32 + kt * 4 + q] = sb;
    }
    __syncwarp();
  }
}

// Batched MoE Expert VTQ -> MXFP8 Dequantizer (`DUAL_GU=true`: decodes Gate+Up; `false`: decodes Down).
template <int VTYPE, bool DUAL_GU>
__global__ void __launch_bounds__(128, 6) k_bw_vtq_dequant_mxfp8_batch_sm120(
    const BwVtqBatchPlan* __restrict__ plan,
    int batch_idx, int64_t base_off, int64_t up_off, int64_t row_bytes,
    int N, int K,
    uint8_t* __restrict__ cache_base, size_t slot_stride, size_t codes_bytes, size_t mat_stride) {
  using namespace vx::quant::vtq;
  const int exp_idx = batch_idx * plan->batch_size + static_cast<int>(blockIdx.y);
  if (exp_idx >= plan->n_exp) return;
  const uint64_t waddr = plan->exp_w[exp_idx];
  if (waddr == 0ull) return;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) uint8_t sm_raw[32][84];
  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_begin = static_cast<int>(blockIdx.x) * 32;
  const int nkt = K >> 7;
  const int slot = static_cast<int>(blockIdx.y);
  const int mat_id = DUAL_GU ? static_cast<int>(blockIdx.z) : 0;  // 0=Gate, 1=Up
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr) + base_off + (mat_id ? up_off : 0);
  uint8_t* dst_mat = cache_base + static_cast<size_t>(slot) * slot_stride + static_cast<size_t>(mat_id) * mat_stride;
  bw_vtq_dequant_matrix_range_sm120<VTYPE>(
      wbase, row_bytes, N, K, row_begin, 0, nkt, warp, lane, sm_lut, sm_raw, dst_mat, dst_mat + codes_bytes);
}

// Single Dense Matrix VTQ -> MXFP8 Dequantizer (Mistral 5 Nano dense/latent linear prefill `R >= 64`!).
template <int VTYPE>
__global__ void __launch_bounds__(128, 6) k_bw_vtq_dequant_mxfp8_dense_sm120(
    const uint8_t* __restrict__ wbase, int64_t row_bytes, int N, int K,
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales) {
  using namespace vx::quant::vtq;
  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) uint8_t sm_raw[32][84];
  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_begin = static_cast<int>(blockIdx.x) * 32;
  if (row_begin >= N) return;
  const int nkt = K >> 7;
  const int n_splits = static_cast<int>(gridDim.y);
  const int split_id = static_cast<int>(blockIdx.y);
  const int kt_per = (nkt + n_splits - 1) / n_splits;
  const int kt0 = split_id * kt_per;
  const int kt1 = min(nkt, kt0 + kt_per);
  if (kt0 >= kt1) return;
  bw_vtq_dequant_matrix_range_sm120<VTYPE>(
      wbase, row_bytes, N, K, row_begin, kt0, kt1, warp, lane, sm_lut, sm_raw, out_codes, out_scales);
}

// Pure 2-Stage A / 3-Stage B `cp.async.cg.16B` Pipelined Blackwell `m16n8k32` Fused Gate+Up+SwiGLU GEMM!
// Reads L2-resident `x_codes` + L2-resident cached `w_gate`/`w_up` MXFP8 (ONLY 2 __syncthreads() per kt, 0 VTQ decode!).
struct alignas(128) BwMxGuCachedSmem {
  uint8_t a_codes[2][64 * 128];
  uint32_t a_scales[2][64];
  uint8_t b_codes[3][64 * 128];
  uint32_t b_scales[3][64];
  int s_x[64];
  int s_o[64];
};

static __global__ void __launch_bounds__(256, 2) k_bw_mxfp8_gu_silu_cached_sm120(
    const BwVtqBatchPlan* __restrict__ plan,
    int batch_idx,
    const int32_t* __restrict__ order,
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const uint8_t* __restrict__ cache_base,
    size_t slot_stride, size_t codes_bytes, size_t mat_stride,
    int ff, int H, int k_keep,
    __half* __restrict__ hbuf_h16) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  const int t0 = plan->batch_tile_off[batch_idx];
  const int t1 = plan->batch_tile_off[batch_idx + 1];
  const int b_nt = t1 - t0;
  if (b_nt <= 0) return;

  const int row_begin = static_cast<int>(blockIdx.x) * 64;
  if (row_begin >= ff) return;

  __shared__ BwMxGuCachedSmem sm;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  const int nkt = H >> 7;
  const int nb32 = H >> 5;
  const auto* btiles = reinterpret_cast<const BwVtqBatchTile*>(plan + 1) + t0;

  for (int bt = static_cast<int>(blockIdx.y); bt < b_nt; bt += static_cast<int>(gridDim.y)) {
    const BwVtqBatchTile tl = btiles[bt];
    const int ntok = tl.n;
    if (ntok <= 0) continue;

    if (tid < 64) {
      if (tid < ntok) {
        const int pos = tl.first + tid;
        sm.s_x[tid] = order[pos] / k_keep;
        sm.s_o[tid] = pos;
      } else {
        sm.s_x[tid] = -1;
        sm.s_o[tid] = -1;
      }
    }
    __syncthreads();

    const uint8_t* wg_c = cache_base + static_cast<size_t>(tl.slot) * slot_stride;
    const uint8_t* wg_s = wg_c + codes_bytes;
    const uint8_t* wu_c = wg_c + mat_stride;
    const uint8_t* wu_s = wu_c + codes_bytes;

    auto issue_a = [&](int sa, int kt) {
#pragma unroll
      for (int i = tid; i < 64 * 8; i += 256) {
        const int r = i >> 3;
        const int q16 = i & 7;
        const int gt = sm.s_x[r];
        const bool pred = (gt >= 0);
        const size_t off = static_cast<size_t>(pred ? gt : 0) * H + static_cast<size_t>(kt) * 128 + (q16 << 4);
        vx::gpu::cp_async_cg_16B_pred(sm.a_codes[sa] + sw128_byte(r, q16 << 4), x_codes + off, pred);
      }
      if (tid < 64) {
        const int gt = sm.s_x[tid];
        const bool pred = (gt >= 0);
        const size_t sc_off = static_cast<size_t>(pred ? gt : 0) * nb32 + static_cast<size_t>(kt) * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.a_scales[sa][tid], x_scales + sc_off, pred);
      }
    };
    auto issue_b = [&](int sb_slot, const uint8_t* bc, const uint8_t* bs, int kt) {
#pragma unroll
      for (int i = tid; i < 64 * 8; i += 256) {
        const int r = i >> 3;
        const int q16 = i & 7;
        const int gr = row_begin + r;
        const bool pred = (gr < ff);
        const size_t off = static_cast<size_t>(pred ? gr : 0) * H + static_cast<size_t>(kt) * 128 + (q16 << 4);
        vx::gpu::cp_async_cg_16B_pred(sm.b_codes[sb_slot] + sw128_byte(r, q16 << 4), bc + off, pred);
      }
      if (tid < 64) {
        const int gr = row_begin + tid;
        const bool pred = (gr < ff);
        const size_t sc_off = static_cast<size_t>(pred ? gr : 0) * nb32 + static_cast<size_t>(kt) * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.b_scales[sb_slot][tid], bs + sc_off, pred);
      }
    };

    float acc_g[2][2][4] = {};
    float acc_u[2][2][4] = {};

    auto run_mma = [&](int sa, int sb_slot, float (&acc)[2][2][4]) {
      const uint32_t sfa0 = sm.a_scales[sa][warp_m * 32 + 0  + sfa_row];
      const uint32_t sfa1 = sm.a_scales[sa][warp_m * 32 + 16 + sfa_row];
      const uint32_t sfb0 = sm.b_scales[sb_slot][warp_n * 16 + group];
      const uint32_t sfb1 = sm.b_scales[sb_slot][warp_n * 16 + 8 + group];
      auto step = [&]<int KS>() {
        uint32_t af0[4], af1[4], bf[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes[sa] + sw128_byte(warp_m * 32 + 0  + a_row, KS * 32 + a_col));
        vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes[sa] + sw128_byte(warp_m * 32 + 16 + a_row, KS * 32 + a_col));
        vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes[sb_slot] + sw128_byte(warp_n * 16 + b_ld_row, KS * 32 + b_ld_col));
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], sfa0, sfb0);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], sfa0, sfb1);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], sfa1, sfb0);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], sfa1, sfb1);
      };
      step.template operator()<0>();
      step.template operator()<1>();
      step.template operator()<2>();
      step.template operator()<3>();
    };

    // Prologue: load A[0] + Gate[0] into (a[0], b[0]).
    issue_a(0, 0);
    issue_b(0, wg_c, wg_s, 0);
    vx::gpu::cp_async_commit();

    int sg = 0, su = 1, sng = 2;
    for (int kt = 0; kt < nkt; ++kt) {
      const int sa = kt & 1;
      issue_b(su, wu_c, wu_s, kt);
      vx::gpu::cp_async_commit();
      vx::gpu::cp_async_wait<1>();
      __syncthreads();

      run_mma(sa, sg, acc_g);

      if (kt + 1 < nkt) {
        issue_a(sa ^ 1, kt + 1);
        issue_b(sng, wg_c, wg_s, kt + 1);
        vx::gpu::cp_async_commit();
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();

      run_mma(sa, su, acc_u);

      // Rotate 3-stage B ring by 2: (0,1,2) -> (2,0,1) -> (1,2,0) -> (0,1,2)
      const int n_sg = sng;
      const int n_su = sg;
      const int n_sng = su;
      sg = n_sg; su = n_su; sng = n_sng;
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok_loc = warp_m * 32 + mt * 16 + group + h * 8;
        if (tok_loc >= ntok) continue;
        const int pos = sm.s_o[tok_loc];
#pragma unroll
        for (int mn = 0; mn < 2; ++mn) {
          const int col0 = row_begin + warp_n * 16 + mn * 8 + tig * 2;
          if (col0 + 1 < ff) {
            const float g0 = acc_g[mt][mn][h * 2 + 0], u0 = acc_u[mt][mn][h * 2 + 0];
            const float g1 = acc_g[mt][mn][h * 2 + 1], u1 = acc_u[mt][mn][h * 2 + 1];
            const float v0 = fminf(fmaxf((g0 / (1.0f + __expf(-g0))) * u0, -65504.0f), 65504.0f);
            const float v1 = fminf(fmaxf((g1 / (1.0f + __expf(-g1))) * u1, -65504.0f), 65504.0f);
            *reinterpret_cast<__half2*>(hbuf_h16 + static_cast<int64_t>(pos) * ff + col0) = __floats2half2_rn(v0, v1);
          } else if (col0 < ff) {
            const float g0 = acc_g[mt][mn][h * 2 + 0], u0 = acc_u[mt][mn][h * 2 + 0];
            const float v0 = fminf(fmaxf((g0 / (1.0f + __expf(-g0))) * u0, -65504.0f), 65504.0f);
            hbuf_h16[static_cast<int64_t>(pos) * ff + col0] = __float2half_rn(v0);
          }
        }
      }
    }
    __syncthreads();
  }
#else
  (void)plan; (void)batch_idx; (void)order; (void)x_codes; (void)x_scales;
  (void)cache_base; (void)slot_stride; (void)codes_bytes; (void)mat_stride;
  (void)ff; (void)H; (void)k_keep; (void)hbuf_h16;
#endif
}

// Pure 2-Stage `cp.async.cg.16B` Pipelined Blackwell `m16n8k32` Down GEMM -> weighted fixed-point yfx!
struct alignas(128) BwMxDnCachedSmem {
  uint8_t a_codes[2][64 * 128];
  uint32_t a_scales[2][64];
  uint8_t b_codes[2][64 * 128];
  uint32_t b_scales[2][64];
  int s_x[64];
  int s_o[64];
  float s_w[64];
};

template <bool F32_OUT = false>
static __global__ void __launch_bounds__(256, 2) k_bw_mxfp8_down_cached_sm120(
    const BwVtqBatchPlan* __restrict__ plan,
    int batch_idx,
    const int32_t* __restrict__ order,
    const float* __restrict__ wts,
    const uint8_t* __restrict__ h_codes,
    const uint8_t* __restrict__ h_scales,
    const uint8_t* __restrict__ cache_base,
    size_t slot_stride, size_t codes_bytes,
    int H, int ff, int k_keep,
    unsigned long long* __restrict__ yfx,
    unsigned int* __restrict__ d_flags) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  const int t0 = plan->batch_tile_off[batch_idx];
  const int t1 = plan->batch_tile_off[batch_idx + 1];
  const int b_nt = t1 - t0;
  if (b_nt <= 0) return;

  const int row_begin = static_cast<int>(blockIdx.x) * 64;
  if (row_begin >= H) return;

  __shared__ BwMxDnCachedSmem sm;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  const int nkt = ff >> 7;
  const int nb32 = ff >> 5;
  const auto* btiles = reinterpret_cast<const BwVtqBatchTile*>(plan + 1) + t0;

  for (int bt = static_cast<int>(blockIdx.y); bt < b_nt; bt += static_cast<int>(gridDim.y)) {
    const BwVtqBatchTile tl = btiles[bt];
    const int ntok = tl.n;
    if (ntok <= 0) continue;

    if (tid < 64) {
      if (tid < ntok) {
        const int pos = tl.first + tid;
        const int cell = order[pos];
        sm.s_x[tid] = pos;
        sm.s_o[tid] = cell / k_keep;
        sm.s_w[tid] = wts ? wts[cell] : 1.0f;
      } else {
        sm.s_x[tid] = -1;
        sm.s_o[tid] = -1;
        sm.s_w[tid] = 0.0f;
      }
    }
    __syncthreads();

    const uint8_t* wd_c = cache_base + static_cast<size_t>(tl.slot) * slot_stride;
    const uint8_t* wd_s = wd_c + codes_bytes;

    auto issue_stage = [&](int st, int kt) {
#pragma unroll
      for (int i = tid; i < 64 * 8; i += 256) {
        const int r = i >> 3;
        const int q16 = i & 7;
        const int pos = sm.s_x[r];
        const bool pa = (pos >= 0);
        const size_t a_off = static_cast<size_t>(pa ? pos : 0) * ff + static_cast<size_t>(kt) * 128 + (q16 << 4);
        vx::gpu::cp_async_cg_16B_pred(sm.a_codes[st] + sw128_byte(r, q16 << 4), h_codes + a_off, pa);

        const int gr = row_begin + r;
        const bool pb = (gr < H);
        const size_t b_off = static_cast<size_t>(pb ? gr : 0) * ff + static_cast<size_t>(kt) * 128 + (q16 << 4);
        vx::gpu::cp_async_cg_16B_pred(sm.b_codes[st] + sw128_byte(r, q16 << 4), wd_c + b_off, pb);
      }
      if (tid < 64) {
        const int pos = sm.s_x[tid];
        const bool pa = (pos >= 0);
        const size_t asc_off = static_cast<size_t>(pa ? pos : 0) * nb32 + static_cast<size_t>(kt) * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.a_scales[st][tid], h_scales + asc_off, pa);

        const int gr = row_begin + tid;
        const bool pb = (gr < H);
        const size_t bsc_off = static_cast<size_t>(pb ? gr : 0) * nb32 + static_cast<size_t>(kt) * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.b_scales[st][tid], wd_s + bsc_off, pb);
      }
      vx::gpu::cp_async_commit();
    };

    float acc[2][2][4] = {};
    if (nkt > 0) issue_stage(0, 0);

    for (int kt = 0; kt < nkt; ++kt) {
      if (kt + 1 < nkt) {
        issue_stage((kt + 1) & 1, kt + 1);
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();

      const int st = kt & 1;
      const uint32_t sfa0 = sm.a_scales[st][warp_m * 32 + 0  + sfa_row];
      const uint32_t sfa1 = sm.a_scales[st][warp_m * 32 + 16 + sfa_row];
      const uint32_t sfb0 = sm.b_scales[st][warp_n * 16 + group];
      const uint32_t sfb1 = sm.b_scales[st][warp_n * 16 + 8 + group];
      auto step = [&]<int KS>() {
        uint32_t af0[4], af1[4], bf[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes[st] + sw128_byte(warp_m * 32 + 0  + a_row, KS * 32 + a_col));
        vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes[st] + sw128_byte(warp_m * 32 + 16 + a_row, KS * 32 + a_col));
        vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes[st] + sw128_byte(warp_n * 16 + b_ld_row,   KS * 32 + b_ld_col));
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], sfa0, sfb0);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], sfa0, sfb1);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], sfa1, sfb0);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], sfa1, sfb1);
      };
      step.template operator()<0>();
      step.template operator()<1>();
      step.template operator()<2>();
      step.template operator()<3>();
      __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok_loc = warp_m * 32 + mt * 16 + group + h * 8;
        if (tok_loc >= ntok) continue;
        const int orow = sm.s_o[tok_loc];
        const float rwt = sm.s_w[tok_loc];
#pragma unroll
        for (int mn = 0; mn < 2; ++mn) {
          const int col0 = row_begin + warp_n * 16 + mn * 8 + tig * 2;
          if (col0 < H) {
            const float t = acc[mt][mn][h * 2 + 0] * rwt;
            if constexpr (F32_OUT) {
              atomicAdd(reinterpret_cast<float*>(yfx) + static_cast<int64_t>(orow) * H + col0, t);
            } else {
              if (!(fabsf(t) < vx::kern::kPfFxLimit) && d_flags) atomicOr(d_flags, 1u);
              const long long f = __float2ll_rn(t * 68719476736.0f);
              atomicAdd(yfx + static_cast<int64_t>(orow) * H + col0, static_cast<unsigned long long>(f));
            }
          }
          if (col0 + 1 < H) {
            const float t = acc[mt][mn][h * 2 + 1] * rwt;
            if constexpr (F32_OUT) {
              atomicAdd(reinterpret_cast<float*>(yfx) + static_cast<int64_t>(orow) * H + col0 + 1, t);
            } else {
              if (!(fabsf(t) < vx::kern::kPfFxLimit) && d_flags) atomicOr(d_flags, 1u);
              const long long f = __float2ll_rn(t * 68719476736.0f);
              atomicAdd(yfx + static_cast<int64_t>(orow) * H + col0 + 1, static_cast<unsigned long long>(f));
            }
          }
        }
      }
    }
    __syncthreads();
  }
#else
  (void)plan; (void)batch_idx; (void)order; (void)wts; (void)h_codes; (void)h_scales;
  (void)cache_base; (void)slot_stride; (void)codes_bytes; (void)H; (void)ff; (void)k_keep; (void)yfx; (void)d_flags;
#endif
}

// =================================================================================================
// 4. Per-Device MXFP8 Scratch Pool & Host Dispatchers (DS4.1 FP8, GGML_MXFP8, VTQ 1.0 Prefill)
// =================================================================================================
struct BwMxfp8Scratch {
  std::mutex mu;
  uint8_t* a_codes = nullptr;
  uint8_t* a_scales = nullptr;
  size_t cap_codes = 0;
  size_t cap_scales = 0;
  uint8_t* up_codes = nullptr;
  uint8_t* up_scales = nullptr;
  size_t cap_up_codes = 0;
  size_t cap_up_scales = 0;
  const float* up_src = nullptr;
  int up_R = 0;
  int up_K = 0;
  uint32_t up_wtype = 0;
  uint8_t* b_codes = nullptr;
  uint8_t* b_scales = nullptr;
  size_t cap_b_codes = 0;
  size_t cap_b_scales = 0;
  void* ext_base = nullptr;
  size_t ext_bytes = 0;
  bool ext_protected = false;
  // Pack #7B: Validated single-stream X-quantization reuse cache (invalidated by pf_tpep_cublas_invalidate_x / alias / Ampere).
  const void* last_x_ptr = nullptr;
  int64_t last_x_ldx = 0;
  int last_x_M = 0;
  int last_x_K = 0;
  cudaStream_t last_x_s = nullptr;
  bool last_x_is_f16 = false;
  const uint8_t* last_ac = nullptr;
  const uint8_t* last_as = nullptr;

  void clear_x_cache() {
    last_x_ptr = nullptr;
    last_ac = nullptr;
    last_as = nullptr;
  }

  bool x_cache_hit(const void* src, int64_t ldx, int M, int K, cudaStream_t s, bool is_f16,
                   const uint8_t* ac, const uint8_t* as) const {
    return last_x_ptr != nullptr && last_x_ptr == src && last_x_ldx == ldx &&
           last_x_M == M && last_x_K == K && last_x_s == s && last_x_is_f16 == is_f16 &&
           last_ac == ac && last_as == as;
  }

  void set_x_cache(const void* src, int64_t ldx, int M, int K, cudaStream_t s, bool is_f16,
                   const uint8_t* ac, const uint8_t* as) {
    last_x_ptr = src;
    last_x_ldx = ldx;
    last_x_M = M;
    last_x_K = K;
    last_x_s = s;
    last_x_is_f16 = is_f16;
    last_ac = ac;
    last_as = as;
  }

  static size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

  bool ensure(size_t need_codes, size_t need_scales) {
    if (need_codes > cap_codes) {
      const size_t alloc_c = std::max<size_t>(need_codes, 8u * 1024u * 1024u);
      size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b + cap_codes < alloc_c + (128u << 20)) {
        (void)cudaGetLastError();
        return false;
      }
      if (a_codes) cudaFree(a_codes);
      a_codes = nullptr;
      cap_codes = 0;
      if (cudaMalloc(&a_codes, alloc_c) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      cap_codes = alloc_c;
    }
    if (need_scales > cap_scales) {
      const size_t alloc_s = std::max<size_t>(need_scales, 256u * 1024u);
      size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b + cap_scales < alloc_s + (128u << 20)) {
        (void)cudaGetLastError();
        return false;
      }
      if (a_scales) cudaFree(a_scales);
      a_scales = nullptr;
      cap_scales = 0;
      if (cudaMalloc(&a_scales, alloc_s) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      cap_scales = alloc_s;
    }
    return true;
  }

  bool ensure_up(size_t need_codes, size_t need_scales) {
    if (need_codes > cap_up_codes) {
      if (up_codes) cudaFree(up_codes);
      up_codes = nullptr;
      cap_up_codes = 0;
      const size_t alloc_c = std::max<size_t>(need_codes, 8u * 1024u * 1024u);
      if (cudaMalloc(&up_codes, alloc_c) != cudaSuccess) return false;
      cap_up_codes = alloc_c;
      clear_up();
    }
    if (need_scales > cap_up_scales) {
      if (up_scales) cudaFree(up_scales);
      up_scales = nullptr;
      cap_up_scales = 0;
      const size_t alloc_s = std::max<size_t>(need_scales, 256u * 1024u);
      if (cudaMalloc(&up_scales, alloc_s) != cudaSuccess) return false;
      cap_up_scales = alloc_s;
      clear_up();
    }
    return true;
  }

  bool up_matches(const float* src, int R, int K, uint32_t wtype) const {
    return up_codes != nullptr && up_scales != nullptr &&
           up_src == src && up_R == R && up_K == K && up_wtype == wtype;
  }

  void clear_up() {
    up_src = nullptr;
    up_R = 0;
    up_K = 0;
    up_wtype = 0;
  }

  bool ensure_b(size_t need_codes, size_t need_scales) {
    if (need_codes > (128u * 1024u * 1024u)) return false;  // cap dense weight scratch at 128 MiB (fits 96 MiB B-strip + 79 MiB GDP QKV)
    if (need_codes > cap_b_codes) {
      const size_t alloc_c = std::max<size_t>(need_codes, 16u * 1024u * 1024u);
      size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b + cap_b_codes < alloc_c + (128u << 20)) {
        (void)cudaGetLastError();
        return false;
      }
      if (b_codes) cudaFree(b_codes);
      b_codes = nullptr;
      cap_b_codes = 0;
      if (cudaMalloc(&b_codes, alloc_c) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      cap_b_codes = alloc_c;
    }
    if (need_scales > cap_b_scales) {
      const size_t alloc_s = std::max<size_t>(need_scales, 512u * 1024u);
      size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b + cap_b_scales < alloc_s + (128u << 20)) {
        (void)cudaGetLastError();
        return false;
      }
      if (b_scales) cudaFree(b_scales);
      b_scales = nullptr;
      cap_b_scales = 0;
      if (cudaMalloc(&b_scales, alloc_s) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      cap_b_scales = alloc_s;
    }
    return true;
  }

  // Zero-alloc carve from pre-budgeted S4 prefill workspace (`ext_q8_ws`) when bound & unprotected;
  // skips past `ext_f16` if it aliases inside `ext_base`. Falls back to guarded cudaMalloc (>=256 MiB free).
  bool resolve_ab_locked(size_t need_ac, size_t need_as, size_t need_bc, size_t need_bs,
                         const void* ext_f16, size_t ext_f16_bytes,
                         uint8_t*& out_ac, uint8_t*& out_as, uint8_t*& out_bc, uint8_t*& out_bs) {
    if (ext_base && !ext_protected) {
      const uintptr_t base_u = reinterpret_cast<uintptr_t>(ext_base);
      const uintptr_t end_u = base_u + ext_bytes;
      size_t off = 0;
      if (ext_f16 && ext_f16_bytes > 0) {
        const uintptr_t ext_u = reinterpret_cast<uintptr_t>(ext_f16);
        if (ext_u >= base_u && ext_u < end_u) {
          off = align256(static_cast<size_t>(ext_u - base_u) + ext_f16_bytes);
        }
      }
      const size_t o_ac = off;
      const size_t o_as = o_ac + align256(need_ac);
      const size_t o_bc = o_as + align256(need_as);
      const size_t o_bs = o_bc + align256(need_bc);
      const size_t tot = o_bs + align256(need_bs);
      if (tot <= ext_bytes) {
        uint8_t* p = static_cast<uint8_t*>(ext_base);
        out_ac = p + o_ac;
        out_as = p + o_as;
        out_bc = p + o_bc;
        out_bs = p + o_bs;
        return true;
      }
    }
    if (!ensure(need_ac, need_as) || !ensure_b(need_bc, need_bs)) return false;
    out_ac = a_codes;
    out_as = a_scales;
    out_bc = b_codes;
    out_bs = b_scales;
    return true;
  }
};

inline BwMxfp8Scratch& bw_mxfp8_scratch(int dev) {
  static BwMxfp8Scratch s_pool[64];
  return s_pool[(dev >= 0 && dev < 64) ? dev : 0];
}

// Direct Full-Rate Blackwell MXFP8 Linear GEMM (`SCALE_MODE = 0` row-wise, `1` DS4.1 32x32, `2` GGML_MXFP8 33B).
template <int SCALE_MODE, typename SrcT = float>
inline bool launch_bw_mxfp8_linear(
    const uint8_t* w_codes_or_raw, const uint8_t* w_scales_opt, int64_t w_raw_rb,
    int N, int K,
    const SrcT* x, int64_t ldx, int M,
    float* y, int64_t ldy,
    bool accumulate, int epi, cudaStream_t s) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!is_blackwell_sm12x(dt.cc) || !dt.has_fp4_tc) return false;

  const size_t need_codes = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t need_scales = static_cast<size_t>(M) * static_cast<size_t>(K >> 5);

  auto& sc = bw_mxfp8_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  if (!sc.ensure(need_codes, need_scales)) return false;

  const int64_t total_blks = static_cast<int64_t>(M) * (K >> 5);
  const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_blks + 31) / 32, 1, 65535));
  k_bw_quant_act_mxfp8_sm120<SrcT><<<qg, 256, 0, s>>>(x, ldx, M, K, sc.a_codes, sc.a_scales);

  const int gm = select_bw_w4a4_group_m(dt, M, K, false, false);
  if (M <= 64) {
    constexpr int kBM = 64, kBN = 64;
    constexpr size_t kAStage = kBM * 128 + kBM * 4;
    constexpr size_t kBStage = (SCALE_MODE == 2) ? (kBN * 132) : (kBN * 128 + kBN * 4);
    constexpr size_t kSmem = 2 * (kAStage + kBStage);
    const unsigned grid = static_cast<unsigned>(((M + kBM - 1) / kBM) * ((N + kBN - 1) / kBN));
    k_bw_mxfp8_linear_sm120<SCALE_MODE, kBM, kBN><<<grid, 256, kSmem, s>>>(
        w_codes_or_raw, w_scales_opt, w_raw_rb, N, K, sc.a_codes, sc.a_scales, M, y, ldy, accumulate, epi, gm);
  } else {
    constexpr int kBM = 128, kBN = 64;
    constexpr size_t kAStage = kBM * 128 + kBM * 4;
    constexpr size_t kBStage = (SCALE_MODE == 2) ? (kBN * 132) : (kBN * 128 + kBN * 4);
    constexpr size_t kSmem = 2 * (kAStage + kBStage);
    static std::atomic<bool> s_smem_set[64]{};
    if (!s_smem_set[dev].exchange(true, std::memory_order_relaxed)) {
      (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(k_bw_mxfp8_linear_sm120<SCALE_MODE, kBM, kBN>),
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
      (void)cudaGetLastError();
    }
    const unsigned grid = static_cast<unsigned>(((M + kBM - 1) / kBM) * ((N + kBN - 1) / kBN));
    k_bw_mxfp8_linear_sm120<SCALE_MODE, kBM, kBN><<<grid, 256, kSmem, s>>>(
        w_codes_or_raw, w_scales_opt, w_raw_rb, N, K, sc.a_codes, sc.a_scales, M, y, ldy, accumulate, epi, gm);
  }
  return true;
}

// Pack #6A: Full-rate 838 TFLOPS Blackwell MXFP8 dense prefill GEMM for Q8_0 / BF16 / F16 (`<= 32 MiB` L2-hot M-strips).
// Runs BEFORE 419-TFLOPS Ampere HMMA/IMMA and 209-TFLOPS cuBLAS FP16 on Blackwell sm_120a/121a!
// Supports optional `ext_f16` (e.g. in-place FP16 `normed_f16`) to avoid misreading FP16 inputs as FP32.
inline bool launch_bw_mxfp8_dense_ggml(
    int type, const uint8_t* w, int64_t row_bytes,
    int N, int K,
    const float* x, int64_t ldx, const __half* ext_f16, int M,
    float* y, int64_t ldy,
    int epi, cudaStream_t s) {
  if (M < 64 || N < 64 || K <= 0 || (K & 127) != 0 || !w || (!x && !ext_f16) || !y) return false;
  if ((row_bytes & 1) != 0 || (reinterpret_cast<uintptr_t>(w) & 1u) != 0) return false;
  static const int env_on = bw_env_int("VX_BW_PF_DENSE_MXFP8", 1);
  if (env_on == 0) return false;
  if (type != vx::kern::T_Q8_0 && type != vx::kern::T_BF16 && type != vx::kern::T_F16) return false;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!is_blackwell_sm12x(dt.cc) || !dt.has_fp4_tc) return false;

  constexpr size_t kMaxBStripBytes = 16u * 1024u * 1024u;
  const int n_strip = std::max(64, static_cast<int>((kMaxBStripBytes / static_cast<size_t>(K)) & ~size_t(63)));
  const int eff_strip = std::min(N, n_strip);
  const size_t need_ac = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t need_as = static_cast<size_t>(M) * static_cast<size_t>(K >> 5);
  const size_t need_bc = static_cast<size_t>(eff_strip) * static_cast<size_t>(K);
  const size_t need_bs = static_cast<size_t>(eff_strip) * static_cast<size_t>(K >> 5);

  auto& sc = bw_mxfp8_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  uint8_t *ac = nullptr, *as = nullptr, *bc = nullptr, *bs = nullptr;
  const size_t ext_f16_bytes = ext_f16 ? (static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half)) : 0u;
  if (!sc.resolve_ab_locked(need_ac, need_as, need_bc, need_bs, ext_f16, ext_f16_bytes, ac, as, bc, bs)) return false;

  static const int env_xcache = bw_env_int("VX_BW_PF_X_CACHE", 1);
  const void* x_src_key = ext_f16 ? static_cast<const void*>(ext_f16) : static_cast<const void*>(x);
  const int64_t x_src_ldx = ext_f16 ? static_cast<int64_t>(K) : ldx;
  const bool x_is_f16 = (ext_f16 != nullptr);
  if (env_xcache == 0 || !sc.x_cache_hit(x_src_key, x_src_ldx, M, K, s, x_is_f16, ac, as)) {
    const int64_t total_x_blks = static_cast<int64_t>(M) * (K >> 5);
    const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_x_blks + 31) / 32, 1, 65535));
    if (ext_f16) {
      k_bw_quant_act_mxfp8_sm120<__half><<<qg, 256, 0, s>>>(ext_f16, K, M, K, ac, as);
    } else {
      k_bw_quant_act_mxfp8_sm120<float><<<qg, 256, 0, s>>>(x, ldx, M, K, ac, as);
    }
    if (env_xcache != 0) sc.set_x_cache(x_src_key, x_src_ldx, M, K, s, x_is_f16, ac, as);
  }

  constexpr int kBM = 128, kBN = 64;
  constexpr size_t kSmem = 2u * (kBM * 128u + kBM * 4u + kBN * 128u + kBN * 4u);
  static std::atomic<bool> s_smem_set_d[64]{};
  if (!s_smem_set_d[dev].exchange(true, std::memory_order_relaxed)) {
    (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(k_bw_mxfp8_linear_sm120<0, kBM, kBN>),
                               cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
    (void)cudaGetLastError();
  }

  const int gm = select_bw_w4a4_group_m(dt, M, K, false, false);
  for (int n0 = 0; n0 < N; n0 += n_strip) {
    const int nb = std::min(n_strip, N - n0);
    const int64_t w_blks = static_cast<int64_t>(nb) * (K >> 5);
    const unsigned wg = static_cast<unsigned>(std::clamp<int64_t>((w_blks + 31) / 32, 1, 65535));
    if (type == vx::kern::T_Q8_0) {
      k_bw_dequant_q8_0_mxfp8_sm120<<<wg, 256, 0, s>>>(w, row_bytes, n0, nb, K, bc, bs);
    } else if (type == vx::kern::T_BF16) {
      const auto* wb = reinterpret_cast<const __nv_bfloat16*>(w + static_cast<int64_t>(n0) * row_bytes);
      k_bw_quant_act_mxfp8_sm120<__nv_bfloat16><<<wg, 256, 0, s>>>(wb, row_bytes >> 1, nb, K, bc, bs);
    } else {
      const auto* wh = reinterpret_cast<const __half*>(w + static_cast<int64_t>(n0) * row_bytes);
      k_bw_quant_act_mxfp8_sm120<__half><<<wg, 256, 0, s>>>(wh, row_bytes >> 1, nb, K, bc, bs);
    }
    const unsigned grid = static_cast<unsigned>(((M + kBM - 1) / kBM) * ((nb + kBN - 1) / kBN));
    k_bw_mxfp8_linear_sm120<0, kBM, kBN><<<grid, 256, kSmem, s>>>(
        bc, bs, 0, nb, K, ac, as, M,
        y + n0, ldy, /*accumulate=*/false, epi, gm);
  }
  return true;
}

// Pack #6B: Full-rate 838 TFLOPS Blackwell MXFP8 HC Q8S prefill GEMM (`hc_q8s_down` + `hc_q8s_up` K=256).
inline bool launch_bw_mxfp8_hc_q8s(
    bool is_up, const uint8_t* w, int64_t row_bytes,
    int N, int K,
    const float* x, int64_t ldx, const __half* ext_f16, int M,
    float* y, int64_t ldy,
    int epi, cudaStream_t s) {
  if (M < 64 || N < 64 || K <= 0 || !w || (!x && !ext_f16) || !y) return false;
  if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (row_bytes & 15) != 0) return false;
  if (!is_up) {
    if ((K & 255) != 0 || row_bytes < static_cast<int64_t>(K >> 8) * 272) return false;
  } else {
    if (K != 256 || row_bytes < static_cast<int64_t>(K) + static_cast<int64_t>(K >> 5) * 2) return false;
  }
  static const int env_on = bw_env_int("VX_BW_PF_DENSE_MXFP8", 1);
  if (env_on == 0) return false;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!is_blackwell_sm12x(dt.cc) || !dt.has_fp4_tc) return false;

  constexpr size_t kMaxBStripBytes = 16u * 1024u * 1024u;
  const int n_strip = std::max(64, static_cast<int>((kMaxBStripBytes / static_cast<size_t>(K)) & ~size_t(63)));
  const int eff_strip = std::min(N, n_strip);
  const size_t need_ac = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t need_as = static_cast<size_t>(M) * static_cast<size_t>(K >> 5);
  const size_t need_bc = static_cast<size_t>(eff_strip) * static_cast<size_t>(K);
  const size_t need_bs = static_cast<size_t>(eff_strip) * static_cast<size_t>(K >> 5);

  auto& sc = bw_mxfp8_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  uint8_t *ac = nullptr, *as = nullptr, *bc = nullptr, *bs = nullptr;
  const size_t ext_f16_bytes = ext_f16 ? (static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half)) : 0u;
  if (!sc.resolve_ab_locked(need_ac, need_as, need_bc, need_bs, ext_f16, ext_f16_bytes, ac, as, bc, bs)) return false;

  static const int env_xcache = bw_env_int("VX_BW_PF_X_CACHE", 1);
  const void* x_src_key = ext_f16 ? static_cast<const void*>(ext_f16) : static_cast<const void*>(x);
  const int64_t x_src_ldx = ext_f16 ? static_cast<int64_t>(K) : ldx;
  const bool x_is_f16 = (ext_f16 != nullptr);
  if (env_xcache == 0 || !sc.x_cache_hit(x_src_key, x_src_ldx, M, K, s, x_is_f16, ac, as)) {
    const int64_t total_x_blks = static_cast<int64_t>(M) * (K >> 5);
    const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_x_blks + 31) / 32, 1, 65535));
    if (ext_f16) {
      k_bw_quant_act_mxfp8_sm120<__half><<<qg, 256, 0, s>>>(ext_f16, K, M, K, ac, as);
    } else {
      k_bw_quant_act_mxfp8_sm120<float><<<qg, 256, 0, s>>>(x, ldx, M, K, ac, as);
    }
    if (env_xcache != 0) sc.set_x_cache(x_src_key, x_src_ldx, M, K, s, x_is_f16, ac, as);
  }

  constexpr int kBM = 128, kBN = 64;
  constexpr size_t kSmem = 2u * (kBM * 128u + kBM * 4u + kBN * 128u + kBN * 4u);
  static std::atomic<bool> s_smem_set_hc[64]{};
  if (!s_smem_set_hc[dev].exchange(true, std::memory_order_relaxed)) {
    (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(k_bw_mxfp8_linear_sm120<0, kBM, kBN>),
                               cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
    (void)cudaGetLastError();
  }

  const int gm = select_bw_w4a4_group_m(dt, M, K, false, false);
  for (int n0 = 0; n0 < N; n0 += n_strip) {
    const int nb = std::min(n_strip, N - n0);
    const int64_t w_blks = static_cast<int64_t>(nb) * (K >> 5);
    const unsigned wg = static_cast<unsigned>(std::clamp<int64_t>((w_blks + 31) / 32, 1, 65535));
    if (!is_up) {
      k_bw_dequant_hc_q8s_down_mxfp8_sm120<<<wg, 256, 0, s>>>(w, row_bytes, n0, nb, K, bc, bs);
    } else {
      k_bw_dequant_hc_q8s_up_mxfp8_sm120<<<wg, 256, 0, s>>>(w, row_bytes, n0, nb, K, bc, bs);
    }
    const unsigned grid = static_cast<unsigned>(((M + kBM - 1) / kBM) * ((nb + kBN - 1) / kBN));
    k_bw_mxfp8_linear_sm120<0, kBM, kBN><<<grid, 256, kSmem, s>>>(
        bc, bs, 0, nb, K, ac, as, M,
        y + n0, ldy, /*accumulate=*/false, epi, gm);
  }
  return true;
}
template <int VTYPE, bool HILO>
inline bool launch_bw_pf_vtq_mxfp8(const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc, bool is_t64) {
  if constexpr (HILO) {
    (void)a; (void)grid; (void)s; (void)cc; (void)is_t64;
    return false;  // HILO / Mode::Exact keeps full-precision 2-limb path
  } else {
    if (!is_blackwell_sm12x(cc)) return false;
    if (a.K <= 0 || (a.K & 127) != 0 || a.M <= 0 || !a.xh || !a.xs) return false;
    if (a.fitq_sp != 0) return false;  // Quadpair layout handled separately; canonical block layout uses decode_slice_canonical
    static const int env_on = bw_env_int("VX_BW_VTQ_MXFP8_PF", 1);
    if (env_on == 0) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    const DeviceTraits dt = query_device_traits(dev, s);
    if (!dt.has_fp4_tc) return false;

    if (a.tiles) {
      if (!a.n_tiles || !a.order) return false;
      if (is_t64) {
        const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
        k_bw_vtq_mxfp8_moe_sm120<VTYPE, 64, 64><<<g64, 256, 0, s>>>(a);
      } else {
        const dim3 g32(static_cast<unsigned>((a.M + 127) / 128), grid.y);
        k_bw_vtq_mxfp8_moe_sm120<VTYPE, 32, 128><<<g32, 256, 0, s>>>(a);
      }
      return true;
    } else if (a.w && a.n_tok > 0) {
      const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), static_cast<unsigned>((a.n_tok + 63) / 64));
      k_bw_vtq_mxfp8_moe_sm120<VTYPE, 64, 64><<<g64, 256, 0, s>>>(a);
      return true;
    }
    return false;
  }
}

// =================================================================================================
// 5. Blackwell Native VTQ 1.0 (`VTQ_T2..T5`) Coalesced 16-Lane-Per-Row SMEM Helpers &
//    Grouped MoE Decode/SpecTree Kernels (`k_bw_vtq_hc3_gu_swiglu_sm120` & `down`)
// =================================================================================================

// One-shot decode of 32 VTQ slice weights -> 16 exact scaled64 __half2 (reused across cnt <= 8 tokens!).
__device__ __forceinline__ void bw_vtq_mw8_to_h2x16(const uint32_t (&mw)[8], __half2 (&hw)[16]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    hw[2 * i + 0] = bw_vtq_m2_to_h2_scaled64(mw[i], 0x5150u);
    hw[2 * i + 1] = bw_vtq_m2_to_h2_scaled64(mw[i], 0x5352u);
  }
}

// 16x dual-accumulator __hfma2 dot product with 4x 128-bit LDS.128 loads from block-scaled __half SMEM.
__device__ __forceinline__ float bw_vtq_dot32_h2_smem(
    const __half2 (&hw)[16], const __half* __restrict__ x_lo, const __half* __restrict__ x_hi) {
  const uint4 a0 = *reinterpret_cast<const uint4*>(x_lo + 0);
  const uint4 a1 = *reinterpret_cast<const uint4*>(x_lo + 8);
  const uint4 b0 = *reinterpret_cast<const uint4*>(x_hi + 0);
  const uint4 b1 = *reinterpret_cast<const uint4*>(x_hi + 8);
  __half2 acc0 = __hmul2(hw[0], *reinterpret_cast<const __half2*>(&a0.x));
  __half2 acc1 = __hmul2(hw[1], *reinterpret_cast<const __half2*>(&a0.y));
  acc0 = __hfma2(hw[2],  *reinterpret_cast<const __half2*>(&a0.z), acc0);
  acc1 = __hfma2(hw[3],  *reinterpret_cast<const __half2*>(&a0.w), acc1);
  acc0 = __hfma2(hw[4],  *reinterpret_cast<const __half2*>(&a1.x), acc0);
  acc1 = __hfma2(hw[5],  *reinterpret_cast<const __half2*>(&a1.y), acc1);
  acc0 = __hfma2(hw[6],  *reinterpret_cast<const __half2*>(&a1.z), acc0);
  acc1 = __hfma2(hw[7],  *reinterpret_cast<const __half2*>(&a1.w), acc1);
  acc0 = __hfma2(hw[8],  *reinterpret_cast<const __half2*>(&b0.x), acc0);
  acc1 = __hfma2(hw[9],  *reinterpret_cast<const __half2*>(&b0.y), acc1);
  acc0 = __hfma2(hw[10], *reinterpret_cast<const __half2*>(&b0.z), acc0);
  acc1 = __hfma2(hw[11], *reinterpret_cast<const __half2*>(&b0.w), acc1);
  acc0 = __hfma2(hw[12], *reinterpret_cast<const __half2*>(&b1.x), acc0);
  acc1 = __hfma2(hw[13], *reinterpret_cast<const __half2*>(&b1.y), acc1);
  acc0 = __hfma2(hw[14], *reinterpret_cast<const __half2*>(&b1.z), acc0);
  acc1 = __hfma2(hw[15], *reinterpret_cast<const __half2*>(&b1.w), acc1);
  const float2 f = __half22float2(__hadd2(acc0, acc1));
  return f.x + f.y;
}

// Warp-cooperative R_64 rotation + exact power-of-2 block scaling into __half SMEM (0 overflow, 0.5x SMEM BW!).
__device__ __forceinline__ void bw_vtq_stage_xrot_h16(
    const float* __restrict__ src128, int lane, __half* __restrict__ dst128, float* __restrict__ dst_inv32) {
  const float4 xv = __ldg(reinterpret_cast<const float4*>(src128 + lane * 4));
  float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
  vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
  float sc = 0.0f, inv32 = 0.0f;
  if (mx > 0.0f && isfinite(mx)) {
    const int e = max(-100, min(100, 3 - ilogbf(mx)));
    sc = ldexpf(1.0f, e);
    inv32 = ldexpf(32.0f, -e);
  }
  if (lane == 0) *dst_inv32 = inv32;
  const __half2 h0 = __floats2half2_rn(v0 * sc, v1 * sc);
  const __half2 h1 = __floats2half2_rn(v2 * sc, v3 * sc);
  *reinterpret_cast<uint2*>(dst128 + lane * 4) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

// 16x dual-accumulator __hfma2 dot product with 4x 128-bit __ldg(uint4) loads from L1/L2-cached pre-rotated __half!
__device__ __forceinline__ float bw_vtq_dot32_h2_ldg(
    const __half2 (&hw)[16], const __half* __restrict__ x_lo, const __half* __restrict__ x_hi) {
  const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(x_lo + 0));
  const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(x_lo + 8));
  const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(x_hi + 0));
  const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(x_hi + 8));
  __half2 acc0 = __hmul2(hw[0], *reinterpret_cast<const __half2*>(&a0.x));
  __half2 acc1 = __hmul2(hw[1], *reinterpret_cast<const __half2*>(&a0.y));
  acc0 = __hfma2(hw[2],  *reinterpret_cast<const __half2*>(&a0.z), acc0);
  acc1 = __hfma2(hw[3],  *reinterpret_cast<const __half2*>(&a0.w), acc1);
  acc0 = __hfma2(hw[4],  *reinterpret_cast<const __half2*>(&a1.x), acc0);
  acc1 = __hfma2(hw[5],  *reinterpret_cast<const __half2*>(&a1.y), acc1);
  acc0 = __hfma2(hw[6],  *reinterpret_cast<const __half2*>(&a1.z), acc0);
  acc1 = __hfma2(hw[7],  *reinterpret_cast<const __half2*>(&a1.w), acc1);
  acc0 = __hfma2(hw[8],  *reinterpret_cast<const __half2*>(&b0.x), acc0);
  acc1 = __hfma2(hw[9],  *reinterpret_cast<const __half2*>(&b0.y), acc1);
  acc0 = __hfma2(hw[10], *reinterpret_cast<const __half2*>(&b0.z), acc0);
  acc1 = __hfma2(hw[11], *reinterpret_cast<const __half2*>(&b0.w), acc1);
  acc0 = __hfma2(hw[12], *reinterpret_cast<const __half2*>(&b1.x), acc0);
  acc1 = __hfma2(hw[13], *reinterpret_cast<const __half2*>(&b1.y), acc1);
  acc0 = __hfma2(hw[14], *reinterpret_cast<const __half2*>(&b1.z), acc0);
  acc1 = __hfma2(hw[15], *reinterpret_cast<const __half2*>(&b1.w), acc1);
  const float2 f = __half22float2(__hadd2(acc0, acc1));
  return f.x + f.y;
}

// One-pass L1/L2 pre-rotation + power-of-2 block-scaled __half kernel for decode/SpecTree (`[R, K]` FP32 -> __half + inv32).
// Eliminates 64x-256x redundant R_64 rotations AND all __syncthreads() in hc3_gu_swiglu / hc3_down K-loops!
static __global__ void __launch_bounds__(256, 4) k_bw_vtq_rot_h16_sm120(
    const float* __restrict__ src, int64_t ldx, int M, int K,
    __half* __restrict__ dst_h16, float* __restrict__ dst_inv32) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  const int64_t total = static_cast<int64_t>(M) * nb128;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 8 + warp; bi < total; bi += stride) {
    const int r = static_cast<int>(bi / nb128);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb128);
    bw_vtq_stage_xrot_h16(
        src + static_cast<int64_t>(r) * ldx + static_cast<int64_t>(b) * 128, lane,
        dst_h16 + static_cast<int64_t>(r) * K + static_cast<int64_t>(b) * 128,
        dst_inv32 + static_cast<int64_t>(r) * nb128 + b);
  }
}

// Half-warp (16 lanes = 64B-128B/op!) vectorized coalesced load of `rem <= 4` consecutive VTQ blocks into SMEM.
template <int VTYPE>
__device__ __forceinline__ void bw_vtq_halfwarp_load_4blks_nosync(
    const uint8_t* __restrict__ w_row, int b0, int rem, int l16, bool valid_row, uint8_t* __restrict__ dst_sm) {
  static constexpr int kBB = vx::quant::vtq::Traits<VTYPE>::kBlockBytes;
  if (valid_row) {
    const uint8_t* src = w_row + static_cast<int64_t>(b0) * kBB;
    const int n_bytes = rem * kBB;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    if ((addr & 7u) == 0u && (n_bytes & 7) == 0) {
      const int n_u64 = n_bytes >> 3;
      const uint2* src64 = reinterpret_cast<const uint2*>(src);
      uint2* dst64 = reinterpret_cast<uint2*>(dst_sm);
      for (int i = l16; i < n_u64; i += 16) dst64[i] = __ldg(src64 + i);
    } else if ((addr & 3u) == 0u && (n_bytes & 3) == 0) {
      const int n_u32 = n_bytes >> 2;
      const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
      uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_sm);
      for (int i = l16; i < n_u32; i += 16) dst32[i] = __ldg(src32 + i);
    } else {
      const int n_u16 = n_bytes >> 1;
      const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);
      uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst_sm);
      for (int i = l16; i < n_u16; i += 16) dst16[i] = __ldg(src16 + i);
    }
  }
}

template <int VTYPE>
__device__ __forceinline__ void bw_vtq_halfwarp_load_4blks(
    const uint8_t* __restrict__ w_row, int b0, int rem, int l16, bool valid_row, uint8_t* __restrict__ dst_sm) {
  bw_vtq_halfwarp_load_4blks_nosync<VTYPE>(w_row, b0, rem, l16, valid_row, dst_sm);
  __syncwarp();
}

__device__ __forceinline__ float bw_vtq_clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = fminf(fmaxf(g, -limit), limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return (g / (1.0f + expf(-g))) * u;
}

#if defined(BW_DEFINE_HC3_KERNELS)
// Blackwell Pack #3 Zero-Barrier, 64-Bit-Coalesced, Pre-Rotated L1/L2 Canonical-VTQ Grouped MoE Gate+Up+SwiGLU!
//   - PREROT=true: 0 sm_xrot SMEM (~4.5 KiB total SMEM!), 0 __syncthreads() in K-loop, 1-cycle __ldg(uint4) L1 broadcast!
//   - SINGLE_TOK=true (R==1): no ag[8]/au[8] register arrays -> <=96 regs -> 6 CTAs/SM MAX GDDR7 occupancy!
template <int VTYPE, bool SINGLE_TOK, bool PREROT>
__global__ void __launch_bounds__(128, SINGLE_TOK ? 6 : 4) k_bw_vtq_hc3_gu_swiglu_sm120(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ ent_dst,
    const float* __restrict__ x,
    const __half* __restrict__ x_rot_h16,
    const float* __restrict__ x_inv32,
    int64_t up_off, int64_t gu_row_bytes,
    int n_ff, int K, float swiglu_limit,
    float* __restrict__ hbuf) {
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;
  static constexpr int kWStride = 4 * kBB + 8;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) uint8_t sm_wg[8][kWStride];
  __shared__ alignas(16) uint8_t sm_wu[8][kWStride];
  __shared__ alignas(16) __half sm_xrot[PREROT ? 1 : (SINGLE_TOK ? 1 : 8)][PREROT ? 1 : 4][PREROT ? 1 : 128];
  __shared__ float sm_xinv[PREROT ? 1 : (SINGLE_TOK ? 1 : 8)][PREROT ? 1 : 4];

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;
  const int l16 = lane & 15;
  const int bi = l16 >> 2;
  const int q = l16 & 3;
  const int r_slot = warp * 2 + r_sub;
  const int row = static_cast<int>(blockIdx.x) * 8 + r_slot;
  const bool valid_row = (row < n_ff);
  const int nb = K >> 7;
  const int lo_off = 16 * q;
  const int hi_off = 64 + 16 * q;

  for (int g = static_cast<int>(blockIdx.y); g < n_groups; g += static_cast<int>(gridDim.y)) {
    const uint64_t base_addr = grp_ptr[g];
    if (base_addr == 0ull) continue;
    const uint8_t* w_gate = reinterpret_cast<const uint8_t*>(base_addr) +
                            static_cast<int64_t>(valid_row ? row : 0) * gu_row_bytes;
    const uint8_t* w_up = w_gate + up_off;
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];

    for (int eb = e0; eb < e1; eb += (SINGLE_TOK ? 1 : 8)) {
      const int cnt = SINGLE_TOK ? 1 : min(8, e1 - eb);
      if (SINGLE_TOK || cnt == 1) {
        const int tok0 = ent_tok[eb];
        const float* x0 = x + static_cast<int64_t>(tok0) * K;
        const __half* xr0 = PREROT ? (x_rot_h16 + static_cast<int64_t>(tok0) * K) : nullptr;
        const float* xi0 = PREROT ? (x_inv32 + static_cast<int64_t>(tok0) * nb) : nullptr;
        float ag0 = 0.0f, au0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          if constexpr (!PREROT) {
            if (warp < rem) {
              bw_vtq_stage_xrot_h16(x0 + static_cast<int64_t>(b0 + warp) * 128, lane, sm_xrot[0][warp], &sm_xinv[0][warp]);
            }
            __syncthreads();
          }

          // Pack #4C: Issue Gate + Up 64-bit loads back-to-back (2x GDDR7 MLP, 1 fewer __syncwarp!)
          bw_vtq_halfwarp_load_4blks_nosync<VTYPE>(w_gate, b0, rem, l16, valid_row, sm_wg[r_slot]);
          bw_vtq_halfwarp_load_4blks_nosync<VTYPE>(w_up,   b0, rem, l16, valid_row, sm_wu[r_slot]);
          __syncwarp();
          if (valid_row && bi < rem) {
            const float xinv_v = PREROT ? __ldg(xi0 + b0 + bi) : sm_xinv[0][bi];
            const __half* xb = PREROT ? (xr0 + static_cast<int64_t>(b0 + bi) * 128) : nullptr;
            {
              const uint8_t* blk = sm_wg[r_slot] + bi * kBB;
              const float dg = f16_to_f32(bw_smem_u16(blk)) * xinv_v;
              uint32_t mw[8];
              __half2 hw[16];
              bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
              bw_vtq_mw8_to_h2x16(mw, hw);
              if constexpr (PREROT) {
                ag0 = fmaf(dg, bw_vtq_dot32_h2_ldg(hw, xb + lo_off, xb + hi_off), ag0);
              } else {
                ag0 = fmaf(dg, bw_vtq_dot32_h2_smem(hw, &sm_xrot[0][bi][lo_off], &sm_xrot[0][bi][hi_off]), ag0);
              }
            }
            {
              const uint8_t* blk = sm_wu[r_slot] + bi * kBB;
              const float du = f16_to_f32(bw_smem_u16(blk)) * xinv_v;
              uint32_t mw[8];
              __half2 hw[16];
              bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
              bw_vtq_mw8_to_h2x16(mw, hw);
              if constexpr (PREROT) {
                au0 = fmaf(du, bw_vtq_dot32_h2_ldg(hw, xb + lo_off, xb + hi_off), au0);
              } else {
                au0 = fmaf(du, bw_vtq_dot32_h2_smem(hw, &sm_xrot[0][bi][lo_off], &sm_xrot[0][bi][hi_off]), au0);
              }
            }
          }
          if (b0 + 4 < nb) {
            if constexpr (PREROT) __syncwarp();
            else __syncthreads();
          }
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
          ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
          au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
        }
        if (l16 == 0 && valid_row) {
          hbuf[static_cast<int64_t>(ent_dst[eb]) * n_ff + row] = bw_vtq_clamped_swiglu(ag0, au0, swiglu_limit);
        }
      } else if constexpr (!SINGLE_TOK) {
        int toks[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) toks[t] = (t < cnt) ? ent_tok[eb + t] : 0;
        float ag[8] = {}, au[8] = {};
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          if constexpr (!PREROT) {
            const int total_st = cnt * rem;
            for (int idx = warp; idx < total_st; idx += 4) {
              const int t = idx / rem;
              const int bi_s = idx - t * rem;
              bw_vtq_stage_xrot_h16(x + static_cast<int64_t>(toks[t]) * K + static_cast<int64_t>(b0 + bi_s) * 128,
                                    lane, sm_xrot[t][bi_s], &sm_xinv[t][bi_s]);
            }
            __syncthreads();
          }

          bw_vtq_halfwarp_load_4blks_nosync<VTYPE>(w_gate, b0, rem, l16, valid_row, sm_wg[r_slot]);
          bw_vtq_halfwarp_load_4blks_nosync<VTYPE>(w_up,   b0, rem, l16, valid_row, sm_wu[r_slot]);
          __syncwarp();
          if (valid_row && bi < rem) {
            {
              const uint8_t* blk = sm_wg[r_slot] + bi * kBB;
              const float dg = f16_to_f32(bw_smem_u16(blk));
              uint32_t mw[8];
              __half2 hw[16];
              bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
              bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
              for (int t = 0; t < 8; ++t) {
                if (t < cnt) {
                  if constexpr (PREROT) {
                    const __half* xb = x_rot_h16 + static_cast<int64_t>(toks[t]) * K + static_cast<int64_t>(b0 + bi) * 128;
                    const float xi = __ldg(x_inv32 + static_cast<int64_t>(toks[t]) * nb + b0 + bi);
                    ag[t] = fmaf(dg * xi, bw_vtq_dot32_h2_ldg(hw, xb + lo_off, xb + hi_off), ag[t]);
                  } else {
                    ag[t] = fmaf(dg * sm_xinv[t][bi],
                                 bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][bi][lo_off], &sm_xrot[t][bi][hi_off]), ag[t]);
                  }
                }
              }
            }
            {
              const uint8_t* blk = sm_wu[r_slot] + bi * kBB;
              const float du = f16_to_f32(bw_smem_u16(blk));
              uint32_t mw[8];
              __half2 hw[16];
              bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
              bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
              for (int t = 0; t < 8; ++t) {
                if (t < cnt) {
                  if constexpr (PREROT) {
                    const __half* xb = x_rot_h16 + static_cast<int64_t>(toks[t]) * K + static_cast<int64_t>(b0 + bi) * 128;
                    const float xi = __ldg(x_inv32 + static_cast<int64_t>(toks[t]) * nb + b0 + bi);
                    au[t] = fmaf(du * xi, bw_vtq_dot32_h2_ldg(hw, xb + lo_off, xb + hi_off), au[t]);
                  } else {
                    au[t] = fmaf(du * sm_xinv[t][bi],
                                 bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][bi][lo_off], &sm_xrot[t][bi][hi_off]), au[t]);
                  }
                }
              }
            }
          }
          if (b0 + 4 < nb) {
            if constexpr (PREROT) __syncwarp();
            else __syncthreads();
          }
        }

#pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t >= cnt) break;
          float vg = ag[t], vu = au[t];
#pragma unroll
          for (int o = 1; o < 16; o <<= 1) {
            vg += __shfl_xor_sync(0xFFFFFFFFu, vg, o);
            vu += __shfl_xor_sync(0xFFFFFFFFu, vu, o);
          }
          if (l16 == 0 && valid_row) {
            hbuf[static_cast<int64_t>(ent_dst[eb + t]) * n_ff + row] = bw_vtq_clamped_swiglu(vg, vu, swiglu_limit);
          }
        }
      }
    }
  }
}

// Blackwell Pack #3 Zero-Barrier, 64-Bit-Coalesced, Pre-Rotated L1/L2 Canonical-VTQ Grouped MoE Down!
template <int VTYPE, bool SINGLE_TOK, bool PREROT>
__global__ void __launch_bounds__(128, SINGLE_TOK ? 6 : 4) k_bw_vtq_hc3_down_sm120(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_ptr,
    const int32_t* __restrict__ ent_dst,
    const float* __restrict__ hbuf,
    const __half* __restrict__ h_rot_h16,
    const float* __restrict__ h_inv32,
    int64_t down_off, int64_t d_row_bytes,
    int n_ff, int n_embd,
    float* __restrict__ dbuf) {
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;
  static constexpr int kWStride = 4 * kBB + 8;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) uint8_t sm_w[8][kWStride];
  __shared__ alignas(16) __half sm_xrot[PREROT ? 1 : (SINGLE_TOK ? 1 : 8)][PREROT ? 1 : 4][PREROT ? 1 : 128];
  __shared__ float sm_xinv[PREROT ? 1 : (SINGLE_TOK ? 1 : 8)][PREROT ? 1 : 4];

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;
  const int l16 = lane & 15;
  const int bi = l16 >> 2;
  const int q = l16 & 3;
  const int r_slot = warp * 2 + r_sub;
  const int row = static_cast<int>(blockIdx.x) * 8 + r_slot;
  const bool valid_row = (row < n_embd);
  const int nb = n_ff >> 7;
  const int lo_off = 16 * q;
  const int hi_off = 64 + 16 * q;

  for (int g = static_cast<int>(blockIdx.y); g < n_groups; g += static_cast<int>(gridDim.y)) {
    const uint64_t base_addr = grp_ptr[g];
    if (base_addr == 0ull) continue;
    const uint8_t* w_dn = reinterpret_cast<const uint8_t*>(base_addr) + down_off +
                          static_cast<int64_t>(valid_row ? row : 0) * d_row_bytes;
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];

    for (int eb = e0; eb < e1; eb += (SINGLE_TOK ? 1 : 8)) {
      const int cnt = SINGLE_TOK ? 1 : min(8, e1 - eb);
      if (SINGLE_TOK || cnt == 1) {
        const int dst0 = ent_dst[eb];
        const float* h0 = hbuf + static_cast<int64_t>(dst0) * n_ff;
        const __half* hr0 = PREROT ? (h_rot_h16 + static_cast<int64_t>(dst0) * n_ff) : nullptr;
        const float* hi0 = PREROT ? (h_inv32 + static_cast<int64_t>(dst0) * nb) : nullptr;
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          if constexpr (!PREROT) {
            if (warp < rem) {
              bw_vtq_stage_xrot_h16(h0 + static_cast<int64_t>(b0 + warp) * 128, lane, sm_xrot[0][warp], &sm_xinv[0][warp]);
            }
            __syncthreads();
          }

          bw_vtq_halfwarp_load_4blks<VTYPE>(w_dn, b0, rem, l16, valid_row, sm_w[r_slot]);
          if (valid_row && bi < rem) {
            const uint8_t* blk = sm_w[r_slot] + bi * kBB;
            const float xinv_v = PREROT ? __ldg(hi0 + b0 + bi) : sm_xinv[0][bi];
            const float dd = f16_to_f32(bw_smem_u16(blk)) * xinv_v;
            uint32_t mw[8];
            __half2 hw[16];
            bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
            bw_vtq_mw8_to_h2x16(mw, hw);
            if constexpr (PREROT) {
              const __half* hb = hr0 + static_cast<int64_t>(b0 + bi) * 128;
              acc0 = fmaf(dd, bw_vtq_dot32_h2_ldg(hw, hb + lo_off, hb + hi_off), acc0);
            } else {
              acc0 = fmaf(dd, bw_vtq_dot32_h2_smem(hw, &sm_xrot[0][bi][lo_off], &sm_xrot[0][bi][hi_off]), acc0);
            }
          }
          if (b0 + 4 < nb) {
            if constexpr (PREROT) __syncwarp();
            else __syncthreads();
          }
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, o);
        if (l16 == 0 && valid_row) {
          dbuf[static_cast<int64_t>(dst0) * n_embd + row] = acc0;
        }
      } else if constexpr (!SINGLE_TOK) {
        int dsts[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) dsts[t] = (t < cnt) ? ent_dst[eb + t] : 0;
        float acc[8] = {};
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          if constexpr (!PREROT) {
            const int total_st = cnt * rem;
            for (int idx = warp; idx < total_st; idx += 4) {
              const int t = idx / rem;
              const int bi_s = idx - t * rem;
              bw_vtq_stage_xrot_h16(hbuf + static_cast<int64_t>(dsts[t]) * n_ff + static_cast<int64_t>(b0 + bi_s) * 128,
                                    lane, sm_xrot[t][bi_s], &sm_xinv[t][bi_s]);
            }
            __syncthreads();
          }

          bw_vtq_halfwarp_load_4blks<VTYPE>(w_dn, b0, rem, l16, valid_row, sm_w[r_slot]);
          if (valid_row && bi < rem) {
            const uint8_t* blk = sm_w[r_slot] + bi * kBB;
            const float dd = f16_to_f32(bw_smem_u16(blk));
            uint32_t mw[8];
            __half2 hw[16];
            bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
            bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              if (t < cnt) {
                if constexpr (PREROT) {
                  const __half* hb = h_rot_h16 + static_cast<int64_t>(dsts[t]) * n_ff + static_cast<int64_t>(b0 + bi) * 128;
                  const float hi = __ldg(h_inv32 + static_cast<int64_t>(dsts[t]) * nb + b0 + bi);
                  acc[t] = fmaf(dd * hi, bw_vtq_dot32_h2_ldg(hw, hb + lo_off, hb + hi_off), acc[t]);
                } else {
                  acc[t] = fmaf(dd * sm_xinv[t][bi],
                                bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][bi][lo_off], &sm_xrot[t][bi][hi_off]), acc[t]);
                }
              }
            }
          }
          if (b0 + 4 < nb) {
            if constexpr (PREROT) __syncwarp();
            else __syncthreads();
          }
        }

#pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t >= cnt) break;
          float v = acc[t];
#pragma unroll
          for (int o = 1; o < 16; o <<= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
          if (l16 == 0 && valid_row) {
            dbuf[static_cast<int64_t>(dsts[t]) * n_embd + row] = v;
          }
        }
      }
    }
  }
}

inline bool try_launch_bw_hc3_vtq_gu(
    int gu_type, const vx::kern::hc3::Groups* G,
    const float* x, const vx::kern::Dims& d,
    int64_t slab, float* hbuf, int cells,
    cudaStream_t s, int cc, float swiglu_limit = 0.0f,
    void* scratch_x_rot = nullptr) {
  if (!is_blackwell_sm12x(cc) || !vx::quant::vtq::is_vtq(gu_type)) return false;
  if (d.H <= 0 || (d.H & 127) != 0 || d.ff <= 0 || cells <= 0) return false;
  const int64_t gu_rb = slab / d.ff;
  const int rows = std::max(1, cells / std::max(1, d.n_used));
  const bool single_tok = (cells <= d.n_used);
  static const int env_prerot = bw_env_int("VX_BW_VTQ_HC3_PREROT", 4);
  auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
  const size_t x_h16_b = align256(static_cast<size_t>(rows) * static_cast<size_t>(d.H) * sizeof(__half));
  const size_t x_inv_b = static_cast<size_t>(rows) * static_cast<size_t>(d.H >> 7) * sizeof(float);
  const size_t avail_b = static_cast<size_t>(cells) * static_cast<size_t>(d.ff) * sizeof(float);
  const bool use_prerot = (env_prerot > 0) && (rows >= env_prerot) && (scratch_x_rot != nullptr) &&
                          (x_h16_b + x_inv_b <= avail_b);
  __half* x_rot_h16 = nullptr;
  float* x_inv32 = nullptr;
  if (use_prerot) {
    x_rot_h16 = static_cast<__half*>(scratch_x_rot);
    x_inv32 = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_x_rot) + x_h16_b);
    const int64_t nblks = static_cast<int64_t>(rows) * (d.H >> 7);
    const unsigned gq = static_cast<unsigned>(std::clamp<int64_t>((nblks + 7) / 8, 1, 65535));
    k_bw_vtq_rot_h16_sm120<<<gq, 256, 0, s>>>(x, d.H, rows, d.H, x_rot_h16, x_inv32);
  }
  const unsigned gy = static_cast<unsigned>(std::min(cells, 256));
  const dim3 g_gu(static_cast<unsigned>((d.ff + 7) / 8), gy);
  auto dispatch = [&]<int V>() {
    if (single_tok) {
      if (use_prerot) {
        k_bw_vtq_hc3_gu_swiglu_sm120<V, true, true><<<g_gu, 128, 0, s>>>(
            G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, G->ent_dst, x, x_rot_h16, x_inv32,
            slab, gu_rb, d.ff, d.H, swiglu_limit, hbuf);
      } else {
        k_bw_vtq_hc3_gu_swiglu_sm120<V, true, false><<<g_gu, 128, 0, s>>>(
            G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, G->ent_dst, x, nullptr, nullptr,
            slab, gu_rb, d.ff, d.H, swiglu_limit, hbuf);
      }
    } else {
      if (use_prerot) {
        k_bw_vtq_hc3_gu_swiglu_sm120<V, false, true><<<g_gu, 128, 0, s>>>(
            G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, G->ent_dst, x, x_rot_h16, x_inv32,
            slab, gu_rb, d.ff, d.H, swiglu_limit, hbuf);
      } else {
        k_bw_vtq_hc3_gu_swiglu_sm120<V, false, false><<<g_gu, 128, 0, s>>>(
            G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, G->ent_dst, x, nullptr, nullptr,
            slab, gu_rb, d.ff, d.H, swiglu_limit, hbuf);
      }
    }
  };
  switch (gu_type) {
#define XBW_VGU(V) case V: dispatch.template operator()<V>(); return true;
    XBW_VGU(vx::quant::vtq::kVTQ_T2)
    XBW_VGU(vx::quant::vtq::kVTQ_T2P5)
    XBW_VGU(vx::quant::vtq::kVTQ_T3)
    XBW_VGU(vx::quant::vtq::kVTQ_T3P5)
    XBW_VGU(vx::quant::vtq::kVTQ_T4)
    XBW_VGU(vx::quant::vtq::kVTQ_T5)
#undef XBW_VGU
    default: return false;
  }
}

inline bool try_launch_bw_hc3_vtq_down(
    int down_type, const vx::kern::hc3::Groups* G,
    const float* hbuf, const vx::kern::Dims& d,
    int64_t slab, int64_t down_row, float* dbuf, int cells,
    cudaStream_t s, int cc,
    void* scratch_h_rot = nullptr) {
  if (!is_blackwell_sm12x(cc) || !vx::quant::vtq::is_vtq(down_type)) return false;
  if (d.ff <= 0 || (d.ff & 127) != 0 || d.H <= 0 || cells <= 0) return false;
  const int rows = std::max(1, cells / std::max(1, d.n_used));
  const bool single_tok = (cells <= d.n_used);
  static const int env_prerot = bw_env_int("VX_BW_VTQ_HC3_PREROT", 4);
  auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
  const size_t h_h16_b = align256(static_cast<size_t>(cells) * static_cast<size_t>(d.ff) * sizeof(__half));
  const size_t h_inv_b = static_cast<size_t>(cells) * static_cast<size_t>(d.ff >> 7) * sizeof(float);
  const size_t avail_b = static_cast<size_t>(cells) * static_cast<size_t>(d.ff) * sizeof(float);
  const bool use_prerot = (env_prerot > 0) && (rows >= env_prerot) && (scratch_h_rot != nullptr) &&
                          (h_h16_b + h_inv_b <= avail_b);
  __half* h_rot_h16 = nullptr;
  float* h_inv32 = nullptr;
  if (use_prerot) {
    h_rot_h16 = static_cast<__half*>(scratch_h_rot);
    h_inv32 = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_h_rot) + h_h16_b);
    const int64_t nblks = static_cast<int64_t>(cells) * (d.ff >> 7);
    const unsigned gq = static_cast<unsigned>(std::clamp<int64_t>((nblks + 7) / 8, 1, 65535));
    k_bw_vtq_rot_h16_sm120<<<gq, 256, 0, s>>>(hbuf, d.ff, cells, d.ff, h_rot_h16, h_inv32);
  }
  const unsigned gy = static_cast<unsigned>(std::min(cells, 256));
  const dim3 g_dn(static_cast<unsigned>((d.H + 7) / 8), gy);
  auto dispatch = [&]<int V>() {
    if (single_tok) {
      if (use_prerot) {
        k_bw_vtq_hc3_down_sm120<V, true, true><<<g_dn, 128, 0, s>>>(
            G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, h_rot_h16, h_inv32,
            2 * slab, down_row, d.ff, d.H, dbuf);
      } else {
        k_bw_vtq_hc3_down_sm120<V, true, false><<<g_dn, 128, 0, s>>>(
            G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, nullptr, nullptr,
            2 * slab, down_row, d.ff, d.H, dbuf);
      }
    } else {
      if (use_prerot) {
        k_bw_vtq_hc3_down_sm120<V, false, true><<<g_dn, 128, 0, s>>>(
            G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, h_rot_h16, h_inv32,
            2 * slab, down_row, d.ff, d.H, dbuf);
      } else {
        k_bw_vtq_hc3_down_sm120<V, false, false><<<g_dn, 128, 0, s>>>(
            G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, nullptr, nullptr,
            2 * slab, down_row, d.ff, d.H, dbuf);
      }
    }
  };
  switch (down_type) {
#define XBW_VDN(V) case V: dispatch.template operator()<V>(); return true;
    XBW_VDN(vx::quant::vtq::kVTQ_T2)
    XBW_VDN(vx::quant::vtq::kVTQ_T2P5)
    XBW_VDN(vx::quant::vtq::kVTQ_T3)
    XBW_VDN(vx::quant::vtq::kVTQ_T3P5)
    XBW_VDN(vx::quant::vtq::kVTQ_T4)
    XBW_VDN(vx::quant::vtq::kVTQ_T5)
#undef XBW_VDN
    default: return false;
  }
}
#endif  // defined(BW_DEFINE_HC3_KERNELS)

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::blackwell
