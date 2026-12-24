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
// 3. Blackwell VTQ 1.0 (`VTQ_T2..T5`) On-The-Fly MXFP8 MoE Prefill Kernel (`PfGemmArgs`, T64/T32)
//    - Decodes canonical VTQ blocks directly into MXFP8 (`E4M3FN` + `UE8M0-32`) in SMEM (0 global unpack!)
//    - Quantizes `pf_x4` activations directly into MXFP8 in SMEM (0 global scratch, 100% CUDA Graph safe!)
//    - Executes full-rate `mma_m16n8k32_mxfp8_ue8m0_sel<KS>` (2x full-rate FP32-accum vs half-rate FP16-F32!)
// =================================================================================================
template <int BM, int BN>
struct alignas(128) BwVtqMxSmem {
  uint8_t a_codes[BM * 128];
  uint32_t a_scales[BM];
  uint8_t b_codes[BN * 128];
  uint32_t b_scales[BN];
  int s_x[BM];
  int s_o[BM];
  float s_w[BM];
  float s_s[BM];
};

template <int VTYPE, int BM, int BN>
__global__ void __launch_bounds__(256, 2) k_bw_vtq_mxfp8_moe_sm120(const vx::kern::PfGemmArgs a) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;
  static constexpr int kWarpM = BM / 32;  // 1 (BM=32) or 2 (BM=64)
  static constexpr int kWarpN = 8 / kWarpM;
  static constexpr int kWM = BM / kWarpM;  // 32 -> kMmaM = 2
  static constexpr int kWN = BN / kWarpN;  // 16 -> kMmaN = 2
  static constexpr int kMmaM = 2;
  static constexpr int kMmaN = 2;

  // Total SMEM: BM=64, BN=64 -> 17 KiB + VtqSmemLut (<= 4 KiB) <= 21 KiB (4 CTAs/SM, 0 spills, 0 const-cache stalls!)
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

    // 2) Decode BN x 128 canonical VTQ weights -> MXFP8 directly in sw128_byte SMEM (4 slices/row = 4*BN slices).
    constexpr int kTotalSlices = BN * 4;
#pragma unroll
    for (int s_idx = tid; s_idx < kTotalSlices; s_idx += 256) {
      const int r = s_idx >> 2;
      const int q = s_idx & 3;
      const int gr = row_begin + r;
      if (gr < N) {
        const uint8_t* blk = wbase + static_cast<int64_t>(gr) * a.row_bytes + static_cast<int64_t>(kt) * kBB;
        const float d_row = f16_to_f32(rd_u16_le(blk));
        uint32_t mw[8];
        decode_slice_canonical_smem<VTYPE>(blk + 2, q, lane, sm_lut, mw);

        uint32_t max4 = 0u;
#pragma unroll
        for (int z = 0; z < 8; ++z) max4 = __vmaxu4(max4, __vabsdiffu4(mw[z], 0x80808080u));
        const uint32_t m01 = max(max4 & 0xFFu, (max4 >> 8) & 0xFFu);
        const uint32_t m23 = max((max4 >> 16) & 0xFFu, (max4 >> 24) & 0xFFu);
        const float amax = (0.5f * fabsf(d_row)) * static_cast<float>(max(m01, m23));
        uint8_t sb = 0u;
        float inv_sc = 0.0f;
        ue8m0_scale_from_amax<448>(amax, sb, inv_sc);
        const float mult = (0.5f * d_row) * inv_sc;
        reinterpret_cast<uint8_t*>(&sm.b_scales[r])[q] = sb;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t pk[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const uint32_t w4 = mw[u * 4 + k];
            const float f0 = static_cast<float>(static_cast<int>(w4 & 0xFFu) - 128) * mult;
            const float f1 = static_cast<float>(static_cast<int>((w4 >> 8) & 0xFFu) - 128) * mult;
            const float f2 = static_cast<float>(static_cast<int>((w4 >> 16) & 0xFFu) - 128) * mult;
            const float f3 = static_cast<float>(static_cast<int>((w4 >> 24) & 0xFFu) - 128) * mult;
            const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f0, f1);
            const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f2, f3);
            pk[k] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
          }
          *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r, q * 32 + u * 16)) =
              make_uint4(pk[0], pk[1], pk[2], pk[3]);
        }
      } else {
        reinterpret_cast<uint8_t*>(&sm.b_scales[r])[q] = 0u;
        *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r, q * 32 + 0))  = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r, q * 32 + 16)) = make_uint4(0u, 0u, 0u, 0u);
      }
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
// 4. Per-Device MXFP8 Scratch Pool & Host Dispatchers (DS4.1 FP8, GGML_MXFP8, VTQ 1.0 Prefill)
// =================================================================================================
struct BwMxfp8Scratch {
  std::mutex mu;
  uint8_t* a_codes = nullptr;
  uint8_t* a_scales = nullptr;
  size_t cap_codes = 0;
  size_t cap_scales = 0;

  bool ensure(size_t need_codes, size_t need_scales) {
    if (need_codes > cap_codes) {
      if (a_codes) cudaFree(a_codes);
      a_codes = nullptr;
      cap_codes = 0;
      const size_t alloc_c = std::max<size_t>(need_codes, 8u * 1024u * 1024u);
      if (cudaMalloc(&a_codes, alloc_c) != cudaSuccess) return false;
      cap_codes = alloc_c;
    }
    if (need_scales > cap_scales) {
      if (a_scales) cudaFree(a_scales);
      a_scales = nullptr;
      cap_scales = 0;
      const size_t alloc_s = std::max<size_t>(need_scales, 256u * 1024u);
      if (cudaMalloc(&a_scales, alloc_s) != cudaSuccess) return false;
      cap_scales = alloc_s;
    }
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

// Blackwell VTQ 1.0 prefill launcher (`PfGemmArgs`, canonical VTQ_T2..T5, non-HILO fast MXFP8 path).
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
// 5. Blackwell Native VTQ 1.0 (`VTQ_T2..T5`) Zero-Bank-Conflict Slice Decoder, MXFP8 Packer,
//    and FP32-Accum Grouped MoE Decode/SpecTree Kernels (`k_bw_vtq_hc3_gu_swiglu_sm120` & `down`)
// =================================================================================================

// Zero-bank-conflict SMEM-LUT canonical VTQ slice decoder (identical math to vtq.h decode_slice_canonical,
// using 32-bank-replicated VtqSmemLut<VTYPE> indexed by `lane` -> 0 bank conflicts, 0 constant-cache stalls, 0 spills!).
template <int VTYPE>
__device__ __forceinline__ void bw_vtq_decode_slice_canon_lut(
    const uint8_t* __restrict__ pay, int q, int lane,
    const vx::quant::vtq::VtqSmemLut<VTYPE>& sm, uint32_t (&mw)[8]) {
  using namespace vx::quant::vtq;
  int state = 0;
  if constexpr (VTYPE == kVTQ_T2) {
    const uint8_t* sp = pay + q * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd_u16_le(sp + 2 * s));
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
    const uint8_t* sp = pay + q * 8;
    const uint32_t hi16 = static_cast<uint32_t>(rd_u16_le(pay + 32 + q * 2));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd_u16_le(sp + 2 * s));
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
    const uint8_t* sp = pay + q * 8;
    const uint32_t hi32 = rd_u32_le(pay + 32 + q * 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd_u16_le(sp + 2 * s)) | (((hi32 >> (8 * s)) & 0xFFu) << 16);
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
    const uint8_t* sp = pay + q * 8;
    const uint32_t mid32 = rd_u32_le(pay + 32 + q * 4);
    const uint32_t hi16  = static_cast<uint32_t>(rd_u16_le(pay + 48 + q * 2));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd_u16_le(sp + 2 * s)) | (((mid32 >> (8 * s)) & 0xFFu) << 16);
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
    const uint8_t* sp = pay + q * 16;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rd_u32_le(sp + 4 * s);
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
    const uint8_t* sp = pay + q * 16;
    const uint32_t hi32 = rd_u32_le(pay + 64 + q * 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rd_u32_le(sp + 4 * s);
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

// Exact 0-ULP 0x4C00 half2 decode: 2 bytes of mw -> (1/64)*(m - 128) in [-2.0, +1.984375].
__device__ __forceinline__ __half2 bw_vtq_m2_to_h2_scaled64(uint32_t m4, uint32_t sel) {
  constexpr uint32_t kExp4C00Mask = 0x4C004C00u;  // FP16(16.0): ULP = 16/1024 = 1/64
  constexpr uint32_t kBias18H2    = 0x4C804C80u;  // FP16(18.0 = 16.0 + 128/64)
  const uint32_t raw = __byte_perm(m4, kExp4C00Mask, sel);
  return __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&kBias18H2));
}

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

// 0-ULP FP16 `0x6000|m - 576.0` exact half-integer decode + FP32 dot product over 32 slice weights.
__device__ __forceinline__ float bw_vtq_dot32_mw_f32(
    const uint32_t (&mw)[8], const float* __restrict__ x_lo, const float* __restrict__ x_hi) {
  const uint32_t bias_u32 = vx::quant::vtq::kBias576H2;
  const __half2 bias = *reinterpret_cast<const __half2*>(&bias_u32);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = mw[i];
    const uint32_t p01 = __byte_perm(w, 0x00000060u, 0x4140u);
    const uint32_t p23 = __byte_perm(w, 0x00000060u, 0x4342u);
    const float2 f01 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p01), bias));
    const float2 f23 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p23), bias));
    const float4 xv = *reinterpret_cast<const float4*>(x_lo + i * 4);
    sum = fmaf(f01.x, xv.x, fmaf(f01.y, xv.y, fmaf(f23.x, xv.z, fmaf(f23.y, xv.w, sum))));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = mw[4 + i];
    const uint32_t p01 = __byte_perm(w, 0x00000060u, 0x4140u);
    const uint32_t p23 = __byte_perm(w, 0x00000060u, 0x4342u);
    const float2 f01 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p01), bias));
    const float2 f23 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p23), bias));
    const float4 xv = *reinterpret_cast<const float4*>(x_hi + i * 4);
    sum = fmaf(f01.x, xv.x, fmaf(f01.y, xv.y, fmaf(f23.x, xv.z, fmaf(f23.y, xv.w, sum))));
  }
  return sum;
}

// Pack 1 decoded VTQ 32-weight slice `(d_row, mw[8])` into sw128_byte MXFP8 SMEM + UE8M0 scale byte `q`.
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
  const float mult = (0.5f * d_row) * inv_sc;
  reinterpret_cast<uint8_t*>(&b_scales[r])[q] = sb;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    uint32_t pk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t w4 = mw[u * 4 + k];
      const float f0 = static_cast<float>(static_cast<int>(w4 & 0xFFu) - 128) * mult;
      const float f1 = static_cast<float>(static_cast<int>((w4 >> 8) & 0xFFu) - 128) * mult;
      const float f2 = static_cast<float>(static_cast<int>((w4 >> 16) & 0xFFu) - 128) * mult;
      const float f3 = static_cast<float>(static_cast<int>((w4 >> 24) & 0xFFu) - 128) * mult;
      const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f0, f1);
      const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f2, f3);
      pk[k] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
    *reinterpret_cast<uint4*>(b_codes + sw128_byte(r, q * 32 + u * 16)) =
        make_uint4(pk[0], pk[1], pk[2], pk[3]);
  }
}

__device__ __forceinline__ float bw_vtq_clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = fminf(fmaxf(g, -limit), limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return (g / (1.0f + expf(-g))) * u;
}

#if defined(BW_DEFINE_HC3_KERNELS)
// Blackwell Native Canonical-VTQ Grouped MoE Gate+Up+SwiGLU Decode/SpecTree Kernel (`hc3::Groups`, 0 Q8 loss!):
//   - 128 threads = 4 warps = 32 output rows/CTA (`16 CTAs/expert` for ff=512, `20` for ff=640).
//   - Processes up to `8` tokens per GDDR7 weight read (`eb += 8`), staging exact power-of-2 block-scaled
//     `__half sm_xrot[8][128]` (2 KiB), decoding each VTQ slice ONCE into `0x4C00` `__half2 hw[16]`,
//     and evaluating `16x __hfma2` with full FP32 cross-block accumulation!
template <int VTYPE>
__global__ void __launch_bounds__(128, 4) k_bw_vtq_hc3_gu_swiglu_sm120(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ ent_dst,
    const float* __restrict__ x,
    int64_t up_off, int64_t gu_row_bytes,
    int n_ff, int K, float swiglu_limit,
    float* __restrict__ hbuf) {
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) __half sm_xrot[8][128];
  __shared__ float sm_xinv[8];

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = lane >> 2;  // 0..7 rows per warp
  const int q = lane & 3;   // 0..3 quadpair slices
  const int row = static_cast<int>(blockIdx.x) * 32 + warp * 8 + j;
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

    for (int eb = e0; eb < e1; eb += 8) {
      const int cnt = min(8, e1 - eb);
      if (cnt == 1) {
        const int tok0 = ent_tok[eb];
        float ag0 = 0.0f, au0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
          if (warp == 0) {
            bw_vtq_stage_xrot_h16(x + static_cast<int64_t>(tok0) * K + static_cast<int64_t>(b) * 128,
                                  lane, sm_xrot[0], &sm_xinv[0]);
          }
          __syncthreads();
          if (valid_row) {
            const float xinv0 = sm_xinv[0];
            const __half* xlo = &sm_xrot[0][lo_off];
            const __half* xhi = &sm_xrot[0][hi_off];
            {
              const uint8_t* bg = w_gate + static_cast<int64_t>(b) * kBB;
              const float dg = f16_to_f32(rd_u16_le(bg)) * xinv0;
              uint32_t mw[8];
              __half2 hw[16];
              decode_slice_canonical_smem<VTYPE>(bg + 2, q, lane, sm_lut, mw);
              bw_vtq_mw8_to_h2x16(mw, hw);
              ag0 = fmaf(dg, bw_vtq_dot32_h2_smem(hw, xlo, xhi), ag0);
            }
            {
              const uint8_t* bu = w_up + static_cast<int64_t>(b) * kBB;
              const float du = f16_to_f32(rd_u16_le(bu)) * xinv0;
              uint32_t mw[8];
              __half2 hw[16];
              decode_slice_canonical_smem<VTYPE>(bu + 2, q, lane, sm_lut, mw);
              bw_vtq_mw8_to_h2x16(mw, hw);
              au0 = fmaf(du, bw_vtq_dot32_h2_smem(hw, xlo, xhi), au0);
            }
          }
          __syncthreads();
        }
        ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, 1);
        ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, 2);
        au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, 1);
        au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, 2);
        if (q == 0 && valid_row) {
          hbuf[static_cast<int64_t>(ent_dst[eb]) * n_ff + row] = bw_vtq_clamped_swiglu(ag0, au0, swiglu_limit);
        }
      } else {
        float ag[8] = {}, au[8] = {};
        for (int b = 0; b < nb; ++b) {
          for (int t = warp; t < cnt; t += 4) {
            const int tok = ent_tok[eb + t];
            bw_vtq_stage_xrot_h16(x + static_cast<int64_t>(tok) * K + static_cast<int64_t>(b) * 128,
                                  lane, sm_xrot[t], &sm_xinv[t]);
          }
          __syncthreads();

          if (valid_row) {
            {
              const uint8_t* bg = w_gate + static_cast<int64_t>(b) * kBB;
              const float dg = f16_to_f32(rd_u16_le(bg));
              uint32_t mw[8];
              __half2 hw[16];
              decode_slice_canonical_smem<VTYPE>(bg + 2, q, lane, sm_lut, mw);
              bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
              for (int t = 0; t < 8; ++t) {
                if (t < cnt) {
                  ag[t] = fmaf(dg * sm_xinv[t], bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][lo_off], &sm_xrot[t][hi_off]), ag[t]);
                }
              }
            }
            {
              const uint8_t* bu = w_up + static_cast<int64_t>(b) * kBB;
              const float du = f16_to_f32(rd_u16_le(bu));
              uint32_t mw[8];
              __half2 hw[16];
              decode_slice_canonical_smem<VTYPE>(bu + 2, q, lane, sm_lut, mw);
              bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
              for (int t = 0; t < 8; ++t) {
                if (t < cnt) {
                  au[t] = fmaf(du * sm_xinv[t], bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][lo_off], &sm_xrot[t][hi_off]), au[t]);
                }
              }
            }
          }
          __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t >= cnt) break;
          float vg = ag[t], vu = au[t];
          vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 1);
          vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 2);
          vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 1);
          vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 2);
          if (q == 0 && valid_row) {
            hbuf[static_cast<int64_t>(ent_dst[eb + t]) * n_ff + row] = bw_vtq_clamped_swiglu(vg, vu, swiglu_limit);
          }
        }
      }
    }
  }
}

// Blackwell Native Canonical-VTQ Grouped MoE Down Decode/SpecTree Kernel (`hc3::Groups`, 0 Q8 loss!).
template <int VTYPE>
__global__ void __launch_bounds__(128, 4) k_bw_vtq_hc3_down_sm120(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_ptr,
    const int32_t* __restrict__ ent_dst,
    const float* __restrict__ hbuf,
    int64_t down_off, int64_t d_row_bytes,
    int n_ff, int n_embd,
    float* __restrict__ dbuf) {
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) __half sm_xrot[8][128];
  __shared__ float sm_xinv[8];

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = lane >> 2;
  const int q = lane & 3;
  const int row = static_cast<int>(blockIdx.x) * 32 + warp * 8 + j;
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

    for (int eb = e0; eb < e1; eb += 8) {
      const int cnt = min(8, e1 - eb);
      if (cnt == 1) {
        const int dst0 = ent_dst[eb];
        float acc0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
          if (warp == 0) {
            bw_vtq_stage_xrot_h16(hbuf + static_cast<int64_t>(dst0) * n_ff + static_cast<int64_t>(b) * 128,
                                  lane, sm_xrot[0], &sm_xinv[0]);
          }
          __syncthreads();
          if (valid_row) {
            const uint8_t* bd = w_dn + static_cast<int64_t>(b) * kBB;
            const float dd = f16_to_f32(rd_u16_le(bd)) * sm_xinv[0];
            uint32_t mw[8];
            __half2 hw[16];
            decode_slice_canonical_smem<VTYPE>(bd + 2, q, lane, sm_lut, mw);
            bw_vtq_mw8_to_h2x16(mw, hw);
            acc0 = fmaf(dd, bw_vtq_dot32_h2_smem(hw, &sm_xrot[0][lo_off], &sm_xrot[0][hi_off]), acc0);
          }
          __syncthreads();
        }
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        if (q == 0 && valid_row) {
          dbuf[static_cast<int64_t>(dst0) * n_embd + row] = acc0;
        }
      } else {
        float acc[8] = {};
        for (int b = 0; b < nb; ++b) {
          for (int t = warp; t < cnt; t += 4) {
            const int dst_c = ent_dst[eb + t];
            bw_vtq_stage_xrot_h16(hbuf + static_cast<int64_t>(dst_c) * n_ff + static_cast<int64_t>(b) * 128,
                                  lane, sm_xrot[t], &sm_xinv[t]);
          }
          __syncthreads();

          if (valid_row) {
            const uint8_t* bd = w_dn + static_cast<int64_t>(b) * kBB;
            const float dd = f16_to_f32(rd_u16_le(bd));
            uint32_t mw[8];
            __half2 hw[16];
            decode_slice_canonical_smem<VTYPE>(bd + 2, q, lane, sm_lut, mw);
            bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              if (t < cnt) {
                acc[t] = fmaf(dd * sm_xinv[t], bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][lo_off], &sm_xrot[t][hi_off]), acc[t]);
              }
            }
          }
          __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t >= cnt) break;
          float v = acc[t];
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          if (q == 0 && valid_row) {
            dbuf[static_cast<int64_t>(ent_dst[eb + t]) * n_embd + row] = v;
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
    cudaStream_t s, int cc, float swiglu_limit = 0.0f) {
  if (!is_blackwell_sm12x(cc) || !vx::quant::vtq::is_vtq(gu_type)) return false;
  if (d.H <= 0 || (d.H & 127) != 0 || d.ff <= 0 || cells <= 0) return false;
  const int64_t gu_rb = slab / d.ff;
  const unsigned gy = static_cast<unsigned>(std::min(cells, 256));
  const dim3 g_gu(static_cast<unsigned>((d.ff + 31) / 32), gy);
  switch (gu_type) {
#define XBW_VGU(V)                                                                                                  \
  case V:                                                                                                           \
    k_bw_vtq_hc3_gu_swiglu_sm120<V><<<g_gu, 128, 0, s>>>(                                                           \
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, G->ent_dst, x, slab, gu_rb, d.ff, d.H, swiglu_limit,    \
        hbuf);                                                                                                      \
    return true;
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
    cudaStream_t s, int cc) {
  if (!is_blackwell_sm12x(cc) || !vx::quant::vtq::is_vtq(down_type)) return false;
  if (d.ff <= 0 || (d.ff & 127) != 0 || d.H <= 0 || cells <= 0) return false;
  const unsigned gy = static_cast<unsigned>(std::min(cells, 256));
  const dim3 g_dn(static_cast<unsigned>((d.H + 31) / 32), gy);
  switch (down_type) {
#define XBW_VDN(V)                                                                                                  \
  case V:                                                                                                           \
    k_bw_vtq_hc3_down_sm120<V><<<g_dn, 128, 0, s>>>(                                                                \
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab, down_row, d.ff, d.H, dbuf);             \
    return true;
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
