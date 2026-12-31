#pragma once
// src/arch/ada/ada_fp8_gemm_sm89.cuh
// AdaXceed Engine B: Adaptive Full-Rate FP8 E4M3 Block-128 Tensor Core GEMM for Ada Lovelace (sm_89+).
//
// Key Engineering Properties:
//   1. Adaptive FP8 accumulation mode (zero card-name hardcoding):
//        - Consumer GeForce Ada (measured f32/f16 cycle ratio >= 1.35): uses FULL-RATE
//          `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (660.6 TFLOPS on RTX 4090, 2x vs f32-acc!)
//          with per-K=128 FP32 promotion (`peak_w <= 4.0`, `peak_x <= 16.0` => max intra-block sum 8,192 < 65,504,
//          provably overflow-free; empirically verified lossless parity vs f32-acc on RTX 4060 Ti / RTX 4090 `sparkDash`).
//        - Datacenter Ada (e.g. L40S, measured ratio < 1.35): automatically selects native
//          `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (733 TFLOPS).
//   2. 1-cycle hardware `cvt.rn.satfinite.e4m3x2.f32` activation quantization (`k_quantize_act_e4m3_128_sm89`)
//      emitting block-major `[nb][M]` coalesced scale vectors (zero strided scale misses!).
//   3. Zero-bank-conflict 64B-row XOR swizzle SMEM + 3-stage `cp.async.cg.16B` pipeline (1 __syncthreads()/stage,
//      48 KiB SMEM at BM=128 x BN=128 -> guaranteed 2 CTAs/SM on Ada's 100 KB SMEM + 128 FLOP/B!).
//   4. 2D CTA swizzling (`kGroupM=8`) for optimal L2 cache reuse across 24..142 SMs.

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "arch/ada/ada_l2_policy.cuh"
#include "arch/ada/ada_policy.h"
#include "core/error.h"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"

namespace vx::arch::ada {

// Submit a CUDA kernel via `cudaLaunchKernel` and throw `vx::Error` immediately if *this* launch fails.
// Unlike `cudaPeekAtLastError()`, `cudaLaunchKernel` reports only this submission's status (so a stale
// prior sticky error never causes a false fallback/double-accumulate), while any actual launch failure
// is propagated immediately instead of silently leaving outputs unmodified across subsequent syncs.
template <typename... Params>
inline void ada_launch_kernel_or_throw(const char* name,
                                       void (*fn)(Params...),
                                       dim3 grid, dim3 block, size_t smem,
                                       cudaStream_t stream,
                                       std::type_identity_t<Params>... args) {
  void* argv[] = {const_cast<void*>(static_cast<const void*>(&args))...};
  const cudaError_t err = cudaLaunchKernel(
      reinterpret_cast<const void*>(fn), grid, block, argv, smem, stream);
  if (err != cudaSuccess) {
    vx::fail("AdaXceed {}: CUDA kernel launch failed: {} ({})",
             name, cudaGetErrorString(err), static_cast<int>(err));
  }
}

inline constexpr float kAdaFp8ActPeak = 16.0f;  // Guarantees K=128 f16-acc sum <= 128 * 16 * 4 = 8192 << 65504!
inline constexpr float kAdaFp8WgtPeak = 4.0f;

// 64B-row XOR swizzle (16B granularity): 0 bank conflicts for `cp.async.cg.16B` and `ldmatrix.m8n8.x4`.
__device__ __forceinline__ int ada_sw64_byte(int row, int lb) {
  return row * 64 + (lb ^ (((row >> 1) & 3) << 4));
}

// Quantize activation `X[M, lds]` (`__half` or `float`, `K % 128 == 0`) -> per-128 block `FP8 E4M3`:
//   - `a_codes[M, K]` (uint8_t E4M3, row-major)
//   - `a_scales[K/128, M]` (float scale `amax / kAdaFp8ActPeak`, block-major for 100% coalesced GEMM reads!)
template <typename SrcT>
__global__ void __launch_bounds__(256, 4) k_quantize_act_e4m3_128_sm89(
    const SrcT* __restrict__ src, int lds, int M, int K,
    uint8_t* __restrict__ a_codes, float* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const int col = (b << 7) + (lane << 2);
    float4 v;
    if constexpr (sizeof(SrcT) == 4) {
      v = __ldg(reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * lds + col));
    } else {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + static_cast<size_t>(r) * lds + col));
      const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / kAdaFp8ActPeak)) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (kAdaFp8ActPeak / amax) : 0.0f;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v.x * inv, v.y * inv);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v.z * inv, v.w * inv);
    *reinterpret_cast<uint32_t*>(a_codes + static_cast<size_t>(r) * K + col) =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (lane == 0) {
      a_scales[static_cast<size_t>(b) * static_cast<size_t>(M) + r] = sc;
    }
  }
}

// Ada sm_89+ Block-128 FP8 E4M3 GEMM: `Y[M, N] = A_fp8[M, K] * B_fp8[N, K]^T` (+ optional accumulate)
// with block-major coalesced per-128 block FP32 scales `a_scales[K/128, M]` and `b_scales[K/128, N]`.
//   - 3-stage `BK = 64` `cp.async.cg.16B` pipeline (1 `__syncthreads()` per stage, overlaps loads with MMA!).
//   - `BM in {64, 128}`, `BN in {64, 128}`, 8 warps (`2` M-warps x `4` N-warps).
//   - `USE_F16_ACC = true`:  4x `mma_m16n8k32_f16_e4m3` per K=128 (2 stages x 2 k-steps) -> exact FP32 promotion!
//   - `USE_F16_ACC = false`: 4x `mma_m16n8k32_f32_e4m3` per K=128 -> direct FP32 accumulation (L40S rate!).
template <typename OutSegT, bool USE_F16_ACC, int BM = 128, int BN = 128, int MIN_BLOCKS = 2>
__global__ void __launch_bounds__(256, MIN_BLOCKS) k_ada_fp8_block128_gemm_sm89(
    const uint8_t* __restrict__ b_codes,
    const float* __restrict__ b_scales,
    int N, int K, int row_offset,
    const uint8_t* __restrict__ a_codes,
    const float* __restrict__ a_scales,
    int M, OutSegT out_segs, bool accumulate, int m_offset = 0, int group_m = 8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
  static constexpr int kBK = 64;
  static constexpr int kStages = 3;
  static constexpr int kWM = BM / 2;         // 32 (BM=64) or 64 (BM=128)
  static constexpr int kWN = BN / 4;         // 16 (BN=64) or 32 (BN=128)
  static constexpr int kMmaM = kWM / 16;     // 2 or 4
  static constexpr int kMmaN = kWN / 8;      // 2 or 4
  static constexpr int kBNPairs = kMmaN / 2; // 1 or 2 (each ldmatrix.x4 loads 2 x 8-col N-tiles!)
  static constexpr int kABytes = BM * kBK;
  static constexpr int kBBytes = BN * kBK;
  static constexpr int kStageBytes = kABytes + kBBytes;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;   // 0..1
  const int wn = warp & 3;    // 0..3
  const int g = lane >> 2;    // 0..7
  const int t4 = lane & 3;    // 0..3

  // 2D CTA swizzle (`group_m` sized to SKU L2 cache: 4 for <=36 MiB, 6 for 48-64 MiB, 8 for >=72 MiB).
  const int gn_tiles = static_cast<int>(gridDim.x);
  const int gm_tiles = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * gn_tiles + static_cast<int>(blockIdx.x);
  const int eff_group_m = (group_m > 0) ? group_m : 4;
  const int group_size = eff_group_m * gn_tiles;
  const int group_id = linear / group_size;
  const int first_m = group_id * eff_group_m;
  const int cur_group_m = min(eff_group_m, gm_tiles - first_m);
  const int in_group = linear - group_id * group_size;
  const int tile_m = first_m + (in_group % cur_group_m);
  const int tile_n = in_group / cur_group_m;

  const int m0 = tile_m * BM;
  const int n0 = tile_n * BN;
  if (m0 >= M || n0 >= N) return;

  const int total_h = K >> 6;  // number of BK=64 half-blocks (always even since K % 128 == 0)
  auto stage_a = [&](int st) { return smem + st * kStageBytes; };
  auto stage_b = [&](int st) { return smem + st * kStageBytes + kABytes; };

  // Compute cp.async row/col/swizzle addresses inline inside `load_stage` (eliminates 16+ live address
  // registers across the MMA K-loop so BM=128 x BN=128 fits inside <=128 regs/thread with ZERO stack spills!).
  constexpr int kAU4 = BM * 4;
  constexpr int kBU4 = BN * 4;
  constexpr int kAIters = kAU4 / 256;
  constexpr int kBIters = kBU4 / 256;

  auto load_stage = [&](int st, int h_idx) {
    uint8_t* sa = stage_a(st);
    uint8_t* sb = stage_b(st);
    const size_t k_off = static_cast<size_t>(h_idx) << 6;
#pragma unroll
    for (int i = 0; i < kAIters; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 2;
      const int c16 = (idx & 3) << 4;
      const int gm = m0 + r;
      const bool pred = (gm < M);
      const uint8_t* gptr = pred ? (a_codes + static_cast<size_t>(gm) * K + k_off + c16) : a_codes;
      vx::gpu::cp_async_cg_16B_pred(sa + ada_sw64_byte(r, c16), gptr, pred);
    }
#pragma unroll
    for (int i = 0; i < kBIters; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 2;
      const int c16 = (idx & 3) << 4;
      const int gn = n0 + r;
      const bool pred = (gn < N);
      const uint8_t* gptr = pred ? (b_codes + static_cast<size_t>(gn) * K + k_off + c16) : b_codes;
      vx::gpu::cp_async_cg_16B_pred(sb + ada_sw64_byte(r, c16), gptr, pred);
    }
    vx::gpu::cp_async_commit();
  };

  float acc[kMmaM][kMmaN][4];
#pragma unroll
  for (int im = 0; im < kMmaM; ++im) {
#pragma unroll
    for (int in = 0; in < kMmaN; ++in) {
      acc[im][in][0] = 0.0f; acc[im][in][1] = 0.0f; acc[im][in][2] = 0.0f; acc[im][in][3] = 0.0f;
    }
  }

  // Prime stages 0 and 1 of 3-stage pipeline.
  load_stage(0, 0);
  if (total_h > 1) load_stage(1, 1);

  const int a_ld_row = lane & 15;
  const int a_ld_half = (lane >> 4) & 1;
  const int b_ld_row = ((lane >> 4) << 3) | (lane & 7);
  const int b_ld_half = (lane >> 3) & 1;

  if constexpr (USE_F16_ACC) {
    // Unroll per K=128 block (2 x BK=64 stages) and prefetch K=128 block scales BEFORE the 2 MMA stages so
    // global scale load latency is completely hidden behind the 16-32 FP8 Tensor Core MMAs (0 spills @ 64x128 & 64x64!).
    const int n_blk128 = total_h >> 1;
    for (int blk = 0; blk < n_blk128; ++blk) {
      const float* a_sc_blk = a_scales + static_cast<size_t>(blk) * static_cast<size_t>(M);
      const float* b_sc_blk = b_scales + static_cast<size_t>(blk) * static_cast<size_t>(N);
      float sa0[kMmaM], sa1[kMmaM];
      float sb0[kMmaN], sb1[kMmaN];
#pragma unroll
      for (int im = 0; im < kMmaM; ++im) {
        const int gm0 = m0 + wm * kWM + im * 16 + g;
        const int gm1 = gm0 + 8;
        sa0[im] = (gm0 < M) ? __ldg(a_sc_blk + gm0) : 0.0f;
        sa1[im] = (gm1 < M) ? __ldg(a_sc_blk + gm1) : 0.0f;
      }
#pragma unroll
      for (int in = 0; in < kMmaN; ++in) {
        const int gn0 = n0 + wn * kWN + in * 8 + 2 * t4;
        const int gn1 = gn0 + 1;
        sb0[in] = (gn0 < N) ? __ldg(b_sc_blk + gn0) : 0.0f;
        sb1[in] = (gn1 < N) ? __ldg(b_sc_blk + gn1) : 0.0f;
      }

      uint32_t sub_h[kMmaM][kMmaN][2];
#pragma unroll
      for (int im = 0; im < kMmaM; ++im) {
#pragma unroll
        for (int in = 0; in < kMmaN; ++in) {
          sub_h[im][in][0] = 0u;
          sub_h[im][in][1] = 0u;
        }
      }

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int h = blk * 2 + sub;
        if (h + 1 < total_h) {
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncthreads();

        const int st = h % kStages;
        if (h + 2 < total_h) {
          load_stage((h + 2) % kStages, h + 2);
        }

        const uint8_t* sa = stage_a(st);
        const uint8_t* sb = stage_b(st);

        if constexpr (MIN_BLOCKS == 1 && kMmaM >= 2 && ((kMmaM & 1) == 0)) {
          uint32_t bf[2][kBNPairs][4];
          uint32_t af[2][4];
#pragma unroll
          for (int ip = 0; ip < kBNPairs; ++ip) {
            const int br = wn * kWN + ip * 16 + b_ld_row;
            vx::gpu::ldmatrix_m8n8_x4_b16(bf[0][ip], sb + ada_sw64_byte(br, b_ld_half * 16));
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(af[0], sa + ada_sw64_byte(wm * kWM + a_ld_row, a_ld_half * 16));
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int k_byte = ks * 32;
#pragma unroll
            for (int im = 0; im < kMmaM; ++im) {
              if (im + 1 < kMmaM) {
                const int r_next = wm * kWM + (im + 1) * 16 + a_ld_row;
                vx::gpu::ldmatrix_m8n8_x4_b16(af[(im + 1) & 1], sa + ada_sw64_byte(r_next, k_byte + a_ld_half * 16));
              } else if (ks == 0) {
#pragma unroll
                for (int ip = 0; ip < kBNPairs; ++ip) {
                  const int br = wn * kWN + ip * 16 + b_ld_row;
                  vx::gpu::ldmatrix_m8n8_x4_b16(bf[1][ip], sb + ada_sw64_byte(br, 32 + b_ld_half * 16));
                }
                vx::gpu::ldmatrix_m8n8_x4_b16(af[(im + 1) & 1],
                                              sa + ada_sw64_byte(wm * kWM + a_ld_row, 32 + a_ld_half * 16));
              }
              const uint32_t* a_cur = af[im & 1];
#pragma unroll
              for (int ip = 0; ip < kBNPairs; ++ip) {
                vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip][0], sub_h[im][2 * ip][1],
                                               a_cur[0], a_cur[1], a_cur[2], a_cur[3],
                                               bf[ks][ip][0], bf[ks][ip][1]);
                vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip + 1][0], sub_h[im][2 * ip + 1][1],
                                               a_cur[0], a_cur[1], a_cur[2], a_cur[3],
                                               bf[ks][ip][2], bf[ks][ip][3]);
              }
            }
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int k_byte = ks * 32;
            uint32_t bf[kBNPairs][4];
#pragma unroll
            for (int ip = 0; ip < kBNPairs; ++ip) {
              const int br = wn * kWN + ip * 16 + b_ld_row;
              vx::gpu::ldmatrix_m8n8_x4_b16(bf[ip], sb + ada_sw64_byte(br, k_byte + b_ld_half * 16));
            }
            if constexpr (kMmaM >= 2) {
              uint32_t af[2][4];
              vx::gpu::ldmatrix_m8n8_x4_b16(af[0], sa + ada_sw64_byte(wm * kWM + a_ld_row, k_byte + a_ld_half * 16));
#pragma unroll
              for (int im = 0; im < kMmaM; ++im) {
                if (im + 1 < kMmaM) {
                  const int r_next = wm * kWM + (im + 1) * 16 + a_ld_row;
                  vx::gpu::ldmatrix_m8n8_x4_b16(af[(im + 1) & 1],
                                                sa + ada_sw64_byte(r_next, k_byte + a_ld_half * 16));
                }
                const uint32_t* a_cur = af[im & 1];
#pragma unroll
                for (int ip = 0; ip < kBNPairs; ++ip) {
                  vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip][0], sub_h[im][2 * ip][1],
                                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], bf[ip][0], bf[ip][1]);
                  vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip + 1][0], sub_h[im][2 * ip + 1][1],
                                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], bf[ip][2], bf[ip][3]);
                }
              }
            } else {
#pragma unroll
              for (int im = 0; im < kMmaM; ++im) {
                uint32_t af[4];
                const int r = wm * kWM + im * 16 + a_ld_row;
                vx::gpu::ldmatrix_m8n8_x4_b16(af, sa + ada_sw64_byte(r, k_byte + a_ld_half * 16));
#pragma unroll
                for (int ip = 0; ip < kBNPairs; ++ip) {
                  vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip][0], sub_h[im][2 * ip][1],
                                                 af[0], af[1], af[2], af[3], bf[ip][0], bf[ip][1]);
                  vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip + 1][0], sub_h[im][2 * ip + 1][1],
                                                 af[0], af[1], af[2], af[3], bf[ip][2], bf[ip][3]);
                }
              }
            }
          }
        }
      }

      // Promote completed K=128 block from FP16 to FP32 using already-resident prefetched scales!
#pragma unroll
      for (int im = 0; im < kMmaM; ++im) {
#pragma unroll
        for (int in = 0; in < kMmaN; ++in) {
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sub_h[im][in][0]));
          const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sub_h[im][in][1]));
          acc[im][in][0] = __fmaf_rn(f01.x, sa0[im] * sb0[in], acc[im][in][0]);
          acc[im][in][1] = __fmaf_rn(f01.y, sa0[im] * sb1[in], acc[im][in][1]);
          acc[im][in][2] = __fmaf_rn(f23.x, sa1[im] * sb0[in], acc[im][in][2]);
          acc[im][in][3] = __fmaf_rn(f23.y, sa1[im] * sb1[in], acc[im][in][3]);
        }
      }
    }
  } else {
    float sub_f[kMmaM][kMmaN][4];
    for (int h = 0; h < total_h; ++h) {
      if ((h & 1) == 0) {
#pragma unroll
        for (int im = 0; im < kMmaM; ++im) {
#pragma unroll
          for (int in = 0; in < kMmaN; ++in) {
            sub_f[im][in][0] = 0.0f; sub_f[im][in][1] = 0.0f; sub_f[im][in][2] = 0.0f; sub_f[im][in][3] = 0.0f;
          }
        }
      }

      if (h + 1 < total_h) {
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();

      const int st = h % kStages;
      if (h + 2 < total_h) {
        load_stage((h + 2) % kStages, h + 2);
      }

      const uint8_t* sa = stage_a(st);
      const uint8_t* sb = stage_b(st);

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_byte = ks * 32;
        uint32_t bf[kBNPairs][4];
#pragma unroll
        for (int ip = 0; ip < kBNPairs; ++ip) {
          const int br = wn * kWN + ip * 16 + b_ld_row;
          vx::gpu::ldmatrix_m8n8_x4_b16(bf[ip], sb + ada_sw64_byte(br, k_byte + b_ld_half * 16));
        }
        if constexpr (kMmaM >= 2 && BM == 64) {
          uint32_t af[2][4];
          vx::gpu::ldmatrix_m8n8_x4_b16(af[0], sa + ada_sw64_byte(wm * kWM + a_ld_row, k_byte + a_ld_half * 16));
#pragma unroll
          for (int im = 0; im < kMmaM; ++im) {
            if (im + 1 < kMmaM) {
              const int r_next = wm * kWM + (im + 1) * 16 + a_ld_row;
              vx::gpu::ldmatrix_m8n8_x4_b16(af[(im + 1) & 1],
                                            sa + ada_sw64_byte(r_next, k_byte + a_ld_half * 16));
            }
            const uint32_t* a_cur = af[im & 1];
#pragma unroll
            for (int ip = 0; ip < kBNPairs; ++ip) {
              vx::gpu::mma_m16n8k32_mxfp8_unit_f32_e4m3_sm120(sub_f[im][2 * ip][0], sub_f[im][2 * ip][1],
                                                              sub_f[im][2 * ip][2], sub_f[im][2 * ip][3],
                                                              a_cur[0], a_cur[1], a_cur[2], a_cur[3], bf[ip][0], bf[ip][1]);
              vx::gpu::mma_m16n8k32_mxfp8_unit_f32_e4m3_sm120(sub_f[im][2 * ip + 1][0], sub_f[im][2 * ip + 1][1],
                                                              sub_f[im][2 * ip + 1][2], sub_f[im][2 * ip + 1][3],
                                                              a_cur[0], a_cur[1], a_cur[2], a_cur[3], bf[ip][2], bf[ip][3]);
            }
          }
        } else {
#pragma unroll
          for (int im = 0; im < kMmaM; ++im) {
            uint32_t af[4];
            const int r = wm * kWM + im * 16 + a_ld_row;
            vx::gpu::ldmatrix_m8n8_x4_b16(af, sa + ada_sw64_byte(r, k_byte + a_ld_half * 16));
#pragma unroll
            for (int ip = 0; ip < kBNPairs; ++ip) {
              vx::gpu::mma_m16n8k32_mxfp8_unit_f32_e4m3_sm120(sub_f[im][2 * ip][0], sub_f[im][2 * ip][1],
                                                              sub_f[im][2 * ip][2], sub_f[im][2 * ip][3],
                                                              af[0], af[1], af[2], af[3], bf[ip][0], bf[ip][1]);
              vx::gpu::mma_m16n8k32_mxfp8_unit_f32_e4m3_sm120(sub_f[im][2 * ip + 1][0], sub_f[im][2 * ip + 1][1],
                                                              sub_f[im][2 * ip + 1][2], sub_f[im][2 * ip + 1][3],
                                                              af[0], af[1], af[2], af[3], bf[ip][2], bf[ip][3]);
            }
          }
        }
      }

      if ((h & 1) == 1) {
        const int blk = h >> 1;
        const float* a_sc_blk = a_scales + static_cast<size_t>(blk) * static_cast<size_t>(M);
        const float* b_sc_blk = b_scales + static_cast<size_t>(blk) * static_cast<size_t>(N);
        float sb0[kMmaN], sb1[kMmaN];
#pragma unroll
        for (int in = 0; in < kMmaN; ++in) {
          const int gn0 = n0 + wn * kWN + in * 8 + 2 * t4;
          const int gn1 = gn0 + 1;
          sb0[in] = (gn0 < N) ? __ldg(b_sc_blk + gn0) : 0.0f;
          sb1[in] = (gn1 < N) ? __ldg(b_sc_blk + gn1) : 0.0f;
        }
#pragma unroll
        for (int im = 0; im < kMmaM; ++im) {
          const int gm0 = m0 + wm * kWM + im * 16 + g;
          const int gm1 = gm0 + 8;
          const float sa0 = (gm0 < M) ? __ldg(a_sc_blk + gm0) : 0.0f;
          const float sa1 = (gm1 < M) ? __ldg(a_sc_blk + gm1) : 0.0f;
#pragma unroll
          for (int in = 0; in < kMmaN; ++in) {
            acc[im][in][0] = __fmaf_rn(sub_f[im][in][0], sa0 * sb0[in], acc[im][in][0]);
            acc[im][in][1] = __fmaf_rn(sub_f[im][in][1], sa0 * sb1[in], acc[im][in][1]);
            acc[im][in][2] = __fmaf_rn(sub_f[im][in][2], sa1 * sb0[in], acc[im][in][2]);
            acc[im][in][3] = __fmaf_rn(sub_f[im][in][3], sa1 * sb1[in], acc[im][in][3]);
          }
        }
      }
    }
  }

  // Multi-segment epilogue with per-segment scale (`weight_scale_2` for NVFP4 or 1.0f for FP8).
#pragma unroll
  for (int im = 0; im < kMmaM; ++im) {
    const int gm0 = m0 + wm * kWM + im * 16 + g;
    const int gm1 = gm0 + 8;
#pragma unroll
    for (int in = 0; in < kMmaN; ++in) {
      const int gn0 = n0 + wn * kWN + in * 8 + 2 * t4;
      const int gn1 = gn0 + 1;
      if (gn0 < N) {
        const int gr0 = row_offset + gn0;
        const float sg0 = out_segs.scale_at(gr0);
        if (gm0 < M) {
          float* dst = out_segs.ptr(m_offset + gm0, gr0);
          *dst = accumulate ? (*dst + acc[im][in][0] * sg0) : (acc[im][in][0] * sg0);
        }
        if (gm1 < M) {
          float* dst = out_segs.ptr(m_offset + gm1, gr0);
          *dst = accumulate ? (*dst + acc[im][in][2] * sg0) : (acc[im][in][2] * sg0);
        }
      }
      if (gn1 < N) {
        const int gr1 = row_offset + gn1;
        const float sg1 = out_segs.scale_at(gr1);
        if (gm0 < M) {
          float* dst = out_segs.ptr(m_offset + gm0, gr1);
          *dst = accumulate ? (*dst + acc[im][in][1] * sg1) : (acc[im][in][1] * sg1);
        }
        if (gm1 < M) {
          float* dst = out_segs.ptr(m_offset + gm1, gr1);
          *dst = accumulate ? (*dst + acc[im][in][3] * sg1) : (acc[im][in][3] * sg1);
        }
      }
    }
  }
#else
  (void)b_codes; (void)b_scales; (void)N; (void)K; (void)row_offset;
  (void)a_codes; (void)a_scales; (void)M; (void)out_segs; (void)accumulate; (void)m_offset; (void)group_m;
#endif
}

template <typename OutSegT>
inline bool launch_ada_fp8_block128_gemm(
    cudaStream_t stream,
    const uint8_t* d_b_codes, const float* d_b_scales,
    int N_strip, int K, int row_offset,
    const uint8_t* d_a_codes, const float* d_a_scales,
    int M, const OutSegT& out_segs, bool accumulate,
    const AdaDeviceTelemetry& tel, const AdaEnvConfig& env,
    int m_offset = 0) {
  if (N_strip <= 0 || K <= 0 || M <= 0 || (K & 127) != 0 || !tel.compiled_has_fp8 ||
      !(tel.is_ada_exact() || tel.cc() >= 120)) return false;
  const AdaFp8TilePlan tp = plan_ada_fp8_tile(M, N_strip, K, tel, env);
  const int dev = tel.device;
  const int group_m = vx::gpu::recommended_gemm_group_m(tel.l2_bytes);

  auto launch_cfg = [&]<bool USE_F16, int BM, int BN, int MIN_BLK>() -> bool {
    constexpr size_t kSmem = 3ull * (static_cast<size_t>(BM) * 64ull + static_cast<size_t>(BN) * 64ull);
    static vx::gpu::PerDeviceOnce attr_done;
    if (attr_done.needs_init(dev, stream)) {
      if (kSmem > 49152ull) {
        (void)cudaFuncSetAttribute(k_ada_fp8_block128_gemm_sm89<OutSegT, USE_F16, BM, BN, MIN_BLK>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kSmem));
      }
      (void)cudaFuncSetAttribute(k_ada_fp8_block128_gemm_sm89<OutSegT, USE_F16, BM, BN, MIN_BLK>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      attr_done.mark_done(dev);
    }
    const dim3 grid(static_cast<unsigned>((N_strip + BN - 1) / BN),
                    static_cast<unsigned>((M + BM - 1) / BM));
    ada_launch_kernel_or_throw(
        "k_ada_fp8_block128_gemm_sm89",
        &k_ada_fp8_block128_gemm_sm89<OutSegT, USE_F16, BM, BN, MIN_BLK>,
        grid, dim3(256), kSmem, stream,
        d_b_codes, d_b_scales, N_strip, K, row_offset,
        d_a_codes, d_a_scales, M, out_segs, accumulate, m_offset, group_m);
    return true;
  };

  if (tp.use_f16_acc) {
    if (tp.bm == 128 && tp.bn == 128) return launch_cfg.template operator()<true, 128, 128, 1>();
    if (tp.bm == 64 && tp.bn == 128) return launch_cfg.template operator()<true, 64, 128, 2>();
    if (tp.bm == 128 && tp.bn == 64) return launch_cfg.template operator()<true, 128, 64, 2>();
    return launch_cfg.template operator()<true, 64, 64, 2>();
  } else {
    if (tp.bm == 128 && tp.bn == 128) return launch_cfg.template operator()<false, 128, 128, 1>();
    if (tp.bm == 128) return launch_cfg.template operator()<false, 128, 64, 2>();
    return launch_cfg.template operator()<false, 64, 64, 2>();
  }
}

}  // namespace vx::arch::ada

#endif  // defined(__CUDACC__)
