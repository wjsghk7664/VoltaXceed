// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_ds41_sm90.cu
// Native NVIDIA Hopper (sm_90a) Kernels for DeepSeek-V4.1-Flash (`src/ds41/`):
//   - P2B: 2-WG FP16 RS WGMMA (`923 TFLOPS` peak) Q8P_BLK32 & FP8 E4M3/UE8M0 Dense Linears (`M >= 32`)
//          with streaming `ld.global.nc.L1::no_allocate.L2::256B` loads and 0 FP16 HBM roundtrip.
//   - P2A: 2-WG INT8 WGMMA (`m64n32k32` / `m64n64k32.s32.s8.s8`, zero-bias `^0x80808080u`) VTQ_T2..T5
//          Routed-Expert MoE (GU + mid quant + Down) for `nt >= 8` (`0 B` spills).
//   - P3A: 227 KiB Opt-In SMEM `BM=64 x BN=128` 2-WG FP16 RS WGMMA CSA2 Indexer (`head_dim == 128`).
//   - P3B: 227 KiB Opt-In SMEM `BK=32/64` 2-Stage `cp.async` + `ldmatrix.x4` / `ldmatrix.x4.trans`
//          CSA2 Sparse Attention (`head_dim == 512`, `SK = 1..32`, zero scalar 16-bit V-transpose).
//   - P4:  Zero-Atomic Coop4 `M=1` VTQ Down + Unified `M=1` Decode + Graph-Safe PDL (`CX_PDL_RESTRICT`).
//   - Self-contained Synthetic Parity Suite `run_hopper_ds41_sm90_kcheck(int dev)` (`relL2 <= 1e-3`).

#include "arch/hopper/hopper_ds41_sm90.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"
#include "kern/vtq_common.cuh"
#include "kern/vtq_direct.cuh"
#include "quant/vtq.h"

namespace vx::arch::hopper {

namespace {

// =================================================================================================
// 0. Env Policy, Per-Device Guarding (Zero Global Single-GPU Mutable Static Caches), & PTX Helpers
// =================================================================================================
struct HopperDs41Env {
  bool master_hopper = true;
  bool wgmma_moe = true;
  bool linear_wgmma = true;
  bool force_linear_wgmma = false;
  bool csa2 = true;
  bool decode_v2 = true;
  bool mhc_tf32 = true;
  int pdl_mode = -1;  // -1: Auto (ON when capturing or R >= 8; OFF for tiny eager R == 1), 0: Off, 1: On
  bool l2_persist = true;
};

static const HopperDs41Env& read_hopper_ds41_env() {
  static const HopperDs41Env kEnv = []() {
    HopperDs41Env e{};
    const auto base = read_hopper_env_config();
    e.master_hopper = (base.enable_hopper_pack != HopperTriState::Off);
    auto rd_bool = [](const char* name, bool def_v) -> bool {
      const char* s = std::getenv(name);
      if (!s || !*s) return def_v;
      return std::atoi(s) != 0;
    };
    e.wgmma_moe = rd_bool("VX_HOPPER_DS41_WGMMA", true);
    if (const char* ls = std::getenv("VX_HOPPER_DS41_LINEAR_WGMMA"); ls && *ls) {
      const int lv = std::atoi(ls);
      e.linear_wgmma = (lv != 0);
      e.force_linear_wgmma = (lv >= 2);
    } else {
      e.linear_wgmma = true;
      e.force_linear_wgmma = false;
    }
    e.csa2 = rd_bool("VX_HOPPER_DS41_CSA2", true);
    e.decode_v2 = rd_bool("VX_HOPPER_DS41_DECODE_V2", true);
    // Keep mhc_mix_proj TF32 opt-in (=1): 10-bit TF32 mantissa can flip near-tie Sinkhorn logits on 4K
    // prefill while FP32 1-pass is both exact (100% next= parity) and slightly faster on 16K/32K H200!
    e.mhc_tf32 = rd_bool("VX_HOPPER_DS41_MHC_TF32", false);
    e.l2_persist = rd_bool("VX_HOPPER_DS41_L2_PERSIST", true);
    if (const char* ps = std::getenv("VX_HOPPER_DS41_PDL"); ps && *ps) {
      e.pdl_mode = (std::atoi(ps) != 0) ? 1 : 0;
    } else if (base.enable_pdl == HopperTriState::Off) {
      e.pdl_mode = 0;
    } else {
      e.pdl_mode = -1;
    }
    return e;
  }();
  return kEnv;
}

static bool stream_is_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  return (cudaStreamIsCapturing(stream, &st) == cudaSuccess) && (st != cudaStreamCaptureStatusNone);
}

static bool hopper_ds41_pdl_should_enable(cudaStream_t stream, int R, int dev = -1) {
  const auto& env = read_hopper_ds41_env();
  if (!env.master_hopper || env.pdl_mode == 0) return false;
  const auto info = vx::gpu::query_device_exec_info(dev, stream);
  if (info.cc != 90) return false;
  if (env.pdl_mode > 0) return true;
  // Auto policy: ON inside CUDA Graph capture or when batch R >= 8; OFF for tiny eager R == 1.
  return (R >= 8) || stream_is_capturing(stream);
}

// 128-bit / 64-bit / 32-bit streaming weight loads bypassing L1 with 256B L2 prefetch on Hopper sm_90+.
[[maybe_unused]] __device__ __forceinline__ uint4 hop_ds41_ld_stream_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint2 hop_ds41_ld_stream_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t hop_ds41_ld_stream_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n"
               : "=r"(v)
               : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

struct HopVtqT3Raw {
  uint2 u;
  uint32_t hi32;
  uint16_t sc16;
};

[[maybe_unused]] __device__ __forceinline__ HopVtqT3Raw hop_vtq_t3_load_stream(
    const uint8_t* tile, int lane) {
  HopVtqT3Raw r;
  r.u = hop_ds41_ld_stream_u2(reinterpret_cast<const uint2*>(tile + 16) + lane);
  r.hi32 = hop_ds41_ld_stream_u32(reinterpret_cast<const uint32_t*>(tile + 272) + lane);
  r.sc16 = __ldg(reinterpret_cast<const uint16_t*>(tile) + vx::quant::vtq::lane_row(lane));
  return r;
}

[[maybe_unused]] __device__ __forceinline__ void hop_vtq_t3_decode_raw(
    const HopVtqT3Raw& raw, const vx::kern::vtq_k::DirectRegBook<vx::quant::vtq::kVTQ_T3>& rb,
    float& scale, uint32_t (&d)[8]) {
  using namespace vx::quant::vtq;
  scale = f16_to_f32(raw.sc16);
  const uint32_t u_x = raw.u.x;
  const uint32_t u_y = raw.u.y;
  const uint32_t hi32 = raw.hi32;
  const uint32_t words[4] = {
      (u_x & 0xFFFFu) | ((hi32 & 0xFFu) << 16),
      (u_x >> 16)     | (((hi32 >> 8) & 0xFFu) << 16),
      (u_y & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16),
      (u_y >> 16)     | (((hi32 >> 24) & 0xFFu) << 16)};
  int state = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t r = words[i], inv = 0u - (r & 1u);
    const uint32_t w = r ^ inv;
    const uint32_t last = ((w >> 21) & 6u) | (__popc(w & 0x092492u) & 1u);
    const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xffffffffu, rb.eb3_lo, state);
    const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xffffffffu, rb.eb3_hi, state);
    const uint32_t a = lut4_b3_words(t3_lo, t3_hi, (w >> 1) & 7u, (w >> 4) & 7u, (w >> 7) & 7u, (w >> 10) & 7u);
    const uint32_t b = lut4_b3_words(t3_lo, t3_hi, (w >> 13) & 7u, (w >> 16) & 7u, (w >> 19) & 7u, last);
    d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
    d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
    state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
  }
}

[[maybe_unused]] __device__ __forceinline__ uint32_t hop_f32_to_tf32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
#else
  return __float_as_uint(x);
#endif
}

[[maybe_unused]] __device__ __forceinline__ void hop_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void hop_ds41_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0u;
  (void)smem_ptr;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void hop_ds41_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0u;
  (void)smem_ptr;
#endif
}

[[maybe_unused]] __device__ __forceinline__ __half2 hop_ds41_e4m3x2_to_h2(uint16_t packed2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t out = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed2));
  return *reinterpret_cast<const __half2*>(&out);
#else
  (void)packed2;
  return __floats2half2_rn(0.0f, 0.0f);
#endif
}

[[maybe_unused]] __device__ __forceinline__ float hop_ds41_ue8m0_to_f32(uint32_t e8) {
  return (e8 == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(e8 << 23);
}

[[maybe_unused]] __device__ __forceinline__ float hop_ds41_clamped_swiglu(
    float g, float u, float limit, float w) {
  if (limit > 0.0f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  return (g / (1.0f + __expf(-g))) * u * w;
}

// =================================================================================================
// 1. P2B: Hopper 2-WG FP16 RS WGMMA (`923 TFLOPS` peak) Q8P & FP8 Dense Linears (`M >= 32`)
//    Tile: BM=64 x BN=128 x BK=64 (WG0: N[0..63], WG1: N[64..127]), Double-Buffered 48 KiB SMEM!
//    Zero FP16 HBM weight roundtrip; exact FP16 activations via `ldmatrix.x4` -> relL2 ~ 1e-4!
// =================================================================================================
template <bool IS_FP8, bool OUT_F32>
__global__ void __launch_bounds__(256, 2) k_hop_ds41_linear_wgmma_sm90(
    const __half* __restrict__ A,
    const void* __restrict__ W_raw,
    const void* __restrict__ S_raw,
    void* __restrict__ C_raw,
    int M, int N, int K) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  struct alignas(1024) LinSmem {
    alignas(1024) __half A[2][64 * 64];     // 16 KiB: [stage][64 rows x 64 half] 128B-swizzled
    alignas(1024) __half W[2][2][64 * 64];  // 32 KiB: [stage][wg][64 rows x 64 half] 128B-swizzled
  };
  __shared__ LinSmem sm;

  const int m0 = static_cast<int>(blockIdx.y) * 64;
  const int n0 = static_cast<int>(blockIdx.x) * 128;
  if (m0 >= M || n0 >= N) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int wg = tid >> 7;                        // 0 or 1
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int k_blks = K >> 5;
  const int n_stages_k = K >> 6;  // BK = 64

  auto load_stage = [&](int ks_blk, int stg) {
    const int k0 = ks_blk << 6;
    // 1) Load A[64 x 64] FP16 -> 512 uint4s (2 uint4s/thread)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + (u << 8);
      const int r = idx >> 3;
      const int c8 = idx & 7;
      uint4 av = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + r < M) {
        av = __ldg(reinterpret_cast<const uint4*>(
            A + static_cast<size_t>(m0 + r) * static_cast<size_t>(K) + k0 + (c8 << 3)));
      }
      *reinterpret_cast<uint4*>(
          reinterpret_cast<uint8_t*>(sm.A[stg]) +
          gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 << 4))) = av;
    }

    // 2) Load & dequant W[128 x 64] -> 256 (row, blk32) pairs = EXACTLY 1 pair per thread!
    const int r_loc = tid >> 1;      // 0..127
    const int kb_half = tid & 1;     // 0..1
    const int gn = n0 + r_loc;
    const int w_wg = r_loc >> 6;     // 0 or 1
    const int w_r = r_loc & 63;      // 0..63
    const uint32_t col_b0 = static_cast<uint32_t>(kb_half << 6);

    uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 out2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 out3 = make_uint4(0u, 0u, 0u, 0u);

    if (gn < N) {
      const int kb = (ks_blk << 1) + kb_half;
      const uint4* w_ptr = reinterpret_cast<const uint4*>(
          static_cast<const uint8_t*>(W_raw) + static_cast<size_t>(gn) * static_cast<size_t>(K) +
          static_cast<size_t>(k0 + (kb_half << 5)));
      const uint4 w0 = hop_ds41_ld_stream_u4(w_ptr + 0);
      const uint4 w1 = hop_ds41_ld_stream_u4(w_ptr + 1);

      if constexpr (!IS_FP8) {
        const __half* S_f16 = static_cast<const __half*>(S_raw);
        const __half2 sc2 = __half2half2(
            __ldg(S_f16 + static_cast<size_t>(gn) * static_cast<size_t>(k_blks) + kb));
        auto deq4 = [&](uint32_t w4, uint32_t& o01, uint32_t& o23) {
          uint32_t h01 = 0u, h23 = 0u;
          vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(w4), h01, h23);
          const __half2 p01 = __hmul2(*reinterpret_cast<const __half2*>(&h01), sc2);
          const __half2 p23 = __hmul2(*reinterpret_cast<const __half2*>(&h23), sc2);
          o01 = *reinterpret_cast<const uint32_t*>(&p01);
          o23 = *reinterpret_cast<const uint32_t*>(&p23);
        };
        deq4(w0.x, out0.x, out0.y);
        deq4(w0.y, out0.z, out0.w);
        deq4(w0.z, out1.x, out1.y);
        deq4(w0.w, out1.z, out1.w);
        deq4(w1.x, out2.x, out2.y);
        deq4(w1.y, out2.z, out2.w);
        deq4(w1.z, out3.x, out3.y);
        deq4(w1.w, out3.z, out3.w);
      } else {
        const uint8_t* S_e8m0 = static_cast<const uint8_t*>(S_raw);
        const uint32_t e8 = static_cast<uint32_t>(
            __ldg(S_e8m0 + static_cast<size_t>(gn >> 5) * static_cast<size_t>(k_blks) + kb));
        if (e8 >= 113u && e8 <= 142u) {
          const uint16_t sc_bits = static_cast<uint16_t>((e8 - 112u) << 10);
          const uint32_t sc_pack = static_cast<uint32_t>(sc_bits) | (static_cast<uint32_t>(sc_bits) << 16);
          const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc_pack);
          auto deq4_fp8_fast = [&](uint32_t w4, uint32_t& o01, uint32_t& o23) {
            const __half2 p01 = __hmul2(hop_ds41_e4m3x2_to_h2(static_cast<uint16_t>(w4 & 0xFFFFu)), sc2);
            const __half2 p23 = __hmul2(hop_ds41_e4m3x2_to_h2(static_cast<uint16_t>(w4 >> 16)), sc2);
            o01 = *reinterpret_cast<const uint32_t*>(&p01);
            o23 = *reinterpret_cast<const uint32_t*>(&p23);
          };
          deq4_fp8_fast(w0.x, out0.x, out0.y);
          deq4_fp8_fast(w0.y, out0.z, out0.w);
          deq4_fp8_fast(w0.z, out1.x, out1.y);
          deq4_fp8_fast(w0.w, out1.z, out1.w);
          deq4_fp8_fast(w1.x, out2.x, out2.y);
          deq4_fp8_fast(w1.y, out2.z, out2.w);
          deq4_fp8_fast(w1.z, out3.x, out3.y);
          deq4_fp8_fast(w1.w, out3.z, out3.w);
        } else {
          const float sc = hop_ds41_ue8m0_to_f32(e8);
          auto deq4_fp8_f32 = [&](uint32_t w4, uint32_t& o01, uint32_t& o23) {
            const float2 f01 = __half22float2(hop_ds41_e4m3x2_to_h2(static_cast<uint16_t>(w4 & 0xFFFFu)));
            const float2 f23 = __half22float2(hop_ds41_e4m3x2_to_h2(static_cast<uint16_t>(w4 >> 16)));
            const __half2 p01 = __floats2half2_rn(f01.x * sc, f01.y * sc);
            const __half2 p23 = __floats2half2_rn(f23.x * sc, f23.y * sc);
            o01 = *reinterpret_cast<const uint32_t*>(&p01);
            o23 = *reinterpret_cast<const uint32_t*>(&p23);
          };
          deq4_fp8_f32(w0.x, out0.x, out0.y);
          deq4_fp8_f32(w0.y, out0.z, out0.w);
          deq4_fp8_f32(w0.z, out1.x, out1.y);
          deq4_fp8_f32(w0.w, out1.z, out1.w);
          deq4_fp8_f32(w1.x, out2.x, out2.y);
          deq4_fp8_f32(w1.y, out2.z, out2.w);
          deq4_fp8_f32(w1.z, out3.x, out3.y);
          deq4_fp8_f32(w1.w, out3.z, out3.w);
        }
      }
    }

    uint8_t* w_dst = reinterpret_cast<uint8_t*>(sm.W[stg][w_wg]);
    *reinterpret_cast<uint4*>(w_dst + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(w_r), col_b0 + 0u)) = out0;
    *reinterpret_cast<uint4*>(w_dst + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(w_r), col_b0 + 16u)) = out1;
    *reinterpret_cast<uint4*>(w_dst + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(w_r), col_b0 + 32u)) = out2;
    *reinterpret_cast<uint4*>(w_dst + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(w_r), col_b0 + 48u)) = out3;
  };

  // Prime stage 0
  load_stage(0, 0);
  fence_proxy_async_shared_cta();
  __syncthreads();

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

  const uint32_t a_row = static_cast<uint32_t>((warp << 4) + (lane & 15));
  const uint32_t a_sub_b = static_cast<uint32_t>((lane >> 4) << 4);  // 0 or 16 B

  for (int ks_blk = 0; ks_blk < n_stages_k; ++ks_blk) {
    const int cur = ks_blk & 1;
    const int nxt = cur ^ 1;
    const uint8_t* a_base = reinterpret_cast<const uint8_t*>(sm.A[cur]);

    uint32_t a00, a01, a02, a03;
    uint32_t a10, a11, a12, a13;
    uint32_t a20, a21, a22, a23;
    uint32_t a30, a31, a32, a33;
    hop_ds41_ldmatrix_x4(a00, a01, a02, a03, a_base + gmma_sw128_2d_byte_offset(a_row, 0u + a_sub_b));
    hop_ds41_ldmatrix_x4(a10, a11, a12, a13, a_base + gmma_sw128_2d_byte_offset(a_row, 32u + a_sub_b));
    hop_ds41_ldmatrix_x4(a20, a21, a22, a23, a_base + gmma_sw128_2d_byte_offset(a_row, 64u + a_sub_b));
    hop_ds41_ldmatrix_x4(a30, a31, a32, a33, a_base + gmma_sw128_2d_byte_offset(a_row, 96u + a_sub_b));

    {
      const uint64_t dw = make_gmma_desc_sw128(sm.W[cur][wg], 1024u, 16u);
      wgmma_fence();
      wgmma_m64n64k16_f32_f16_rs<1, 0>(acc, a00, a01, a02, a03, dw + 0ull);
      wgmma_m64n64k16_f32_f16_rs<1, 0>(acc, a10, a11, a12, a13, dw + 2ull);
      wgmma_m64n64k16_f32_f16_rs<1, 0>(acc, a20, a21, a22, a23, dw + 4ull);
      wgmma_m64n64k16_f32_f16_rs<1, 0>(acc, a30, a31, a32, a33, dw + 6ull);
      wgmma_commit_group();
    }

    // Overlap next tile's global load + on-chip dequant behind WGMMA Tensor Core execution!
    if (ks_blk + 1 < n_stages_k) {
      load_stage(ks_blk + 1, nxt);
      fence_proxy_async_shared_cta();
    }
    wgmma_wait_group<0>();
    if (ks_blk + 1 < n_stages_k) {
      __syncthreads();
    }
  }

  // Store C[m0..m0+63, n0+wg*64 .. n0+wg*64+63]
  const int r0 = m0 + (warp << 4) + g;
  const int r1 = r0 + 8;
  const int n_wg = n0 + (wg << 6);
  const bool vr0 = (r0 < M);
  const bool vr1 = (r1 < M);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c0 = n_wg + (i << 3) + (t4 << 1);
    const int c1 = c0 + 1;
    if constexpr (OUT_F32) {
      float* Cf = static_cast<float*>(C_raw);
      if (vr0) {
        if (c0 < N) Cf[static_cast<size_t>(r0) * static_cast<size_t>(N) + c0] = acc[4 * i + 0];
        if (c1 < N) Cf[static_cast<size_t>(r0) * static_cast<size_t>(N) + c1] = acc[4 * i + 1];
      }
      if (vr1) {
        if (c0 < N) Cf[static_cast<size_t>(r1) * static_cast<size_t>(N) + c0] = acc[4 * i + 2];
        if (c1 < N) Cf[static_cast<size_t>(r1) * static_cast<size_t>(N) + c1] = acc[4 * i + 3];
      }
    } else {
      __half* Ch = static_cast<__half*>(C_raw);
      if (vr0) {
        if (c0 < N) Ch[static_cast<size_t>(r0) * static_cast<size_t>(N) + c0] = __float2half(acc[4 * i + 0]);
        if (c1 < N) Ch[static_cast<size_t>(r0) * static_cast<size_t>(N) + c1] = __float2half(acc[4 * i + 1]);
      }
      if (vr1) {
        if (c0 < N) Ch[static_cast<size_t>(r1) * static_cast<size_t>(N) + c0] = __float2half(acc[4 * i + 2]);
        if (c1 < N) Ch[static_cast<size_t>(r1) * static_cast<size_t>(N) + c1] = __float2half(acc[4 * i + 3]);
      }
    }
  }
#else
  (void)A; (void)W_raw; (void)S_raw; (void)C_raw; (void)M; (void)N; (void)K;
#endif
}

// =================================================================================================
// 2. P2A: Hopper 2-WG INT8 WGMMA (`m64n32k32` / `m64n64k32.s32.s8.s8`) VTQ_T2..T5 MoE (`nt >= 8`)
//    Zero-bias `mw[z] ^ 0x80808080u` maps u in [5..251] -> s in [-123..+123] with ZERO -128*sum_q!
//    GU:   WG0 = Gate (W1[64 rows]), WG1 = Up (W3[64 rows]), sharing double-buffered X[2][BN*128].
//    Down: WG0 = W2[0..63], WG1 = W2[64..127] (128 rows/CTA), sharing double-buffered X[2][BN*128].
// =================================================================================================
__global__ void __launch_bounds__(128, 8) k_hop_ds41_quant_f32_to_vtq_act128_sm90(
    const float* CX_PDL_RESTRICT src,
    int n_rows, int nb_128,
    vx::kern::vtq_k::VtqAct128* CX_PDL_RESTRICT dst) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_blk = static_cast<int>(blockIdx.x) * 4 + wid;
  if (g_blk >= n_rows * nb_128) return;

  pdl_wait();
  const float4 raw = __ldg(reinterpret_cast<const float4*>(src) + static_cast<size_t>(g_blk) * 32 + lane);
  vx::kern::vtq_k::quant_vtq_act128_in_reg(raw.x, raw.y, raw.z, raw.w, lane, dst + g_blk);
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 8) k_hop_ds41_quant_f32_to_vtq_act128_dev_sm90(
    const float* CX_PDL_RESTRICT src,
    const int32_t* __restrict__ d_n_rows,
    int nb_128,
    vx::kern::vtq_k::VtqAct128* CX_PDL_RESTRICT dst) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n_rows = *d_n_rows;
  const int g_blk = static_cast<int>(blockIdx.x) * 4 + wid;
  if (g_blk >= n_rows * nb_128) return;

  pdl_wait();
  const float4 raw = __ldg(reinterpret_cast<const float4*>(src) + static_cast<size_t>(g_blk) * 32 + lane);
  vx::kern::vtq_k::quant_vtq_act128_in_reg(raw.x, raw.y, raw.z, raw.w, lane, dst + g_blk);
  pdl_launch_dependents();
}

template <int BN>
inline constexpr size_t kVtqWgmmaSmemBytes = (BN == 32) ? 43008u : 51200u;

template <int VTYPE, int BN>
__global__ void __launch_bounds__(256, 2) k_hop_ds41_vtq_moe_gu_wgmma_sm90(
    const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ tok_weights,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks_opt,
    vx::ds41::kern::HotExpertTask single_task,
    float* __restrict__ scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  static_assert(BN == 32 || BN == 64, "BN must be 32 or 64");
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  constexpr int kAccN = BN / 2;       // 16 for BN=32, 32 for BN=64
  constexpr int kSubTiles = BN / 8;   // 4 for BN=32, 8 for BN=64

  struct alignas(1024) VtqGuSmem {
    union {
      alignas(1024) int8_t W[2][2][64 * 128];  // 32 KiB: [stage][wg] double-buffered 128B-swizzled
      alignas(1024) float g_ep[64][BN];        // 8 / 16 KiB: epilogue Gate handoff (0 extra SMEM!)
    } u;
    alignas(1024) int8_t X[2][BN * 128];       // 8 / 16 KiB: double-buffered shared activations
    alignas(16) float w_sc[2][2][64];          // 1024 B: [stage][wg][64]
    alignas(16) float x_sc[2][BN];             // 256 / 512 B
    alignas(16) int32_t tids[BN];              // 128 / 256 B
    alignas(16) float twts[BN];                // 128 / 256 B
  };
  extern __shared__ uint8_t raw_smem[];
  VtqGuSmem& sm = *reinterpret_cast<VtqGuSmem*>(raw_smem);

  const vx::ds41::kern::HotExpertTask tk = (tasks_opt != nullptr) ? tasks_opt[blockIdx.y] : single_task;
  const int tc0 = static_cast<int>(blockIdx.z) * BN;
  if (tc0 >= tk.n_tok) return;
  const int nc = min(BN, tk.n_tok - tc0);
  const int row0 = static_cast<int>(blockIdx.x) * 64;
  if (row0 >= inter_dim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int j = lane_row(lane);
  const int q = lane_quadpair(lane);
  const int NB = dim >> 7;

  if (tid < BN) {
    sm.tids[tid] = (tid < nc) ? __ldg(tok_ids + tk.tok_off + tc0 + tid) : -1;
    sm.twts[tid] = (tid < nc) ? __ldg(tok_weights + tk.tok_off + tc0 + tid) : 0.0f;
  }
  __syncthreads();

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  auto load_x_stage = [&](int b, int stg) {
    constexpr int kU4PerThr = (BN * 8) / 256;  // 1 for BN=32, 2 for BN=64
#pragma unroll
    for (int u = 0; u < kU4PerThr; ++u) {
      const int idx = tid + (u << 8);
      const int tl = idx >> 3;
      const int c16 = idx & 7;
      const int tok = sm.tids[tl];
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (tok >= 0) {
        const VtqAct128* a = x_vtq + static_cast<size_t>(tok) * static_cast<size_t>(NB) + b;
        xv = __ldg(reinterpret_cast<const uint4*>(a->qs[0]) + c16);
      }
      *reinterpret_cast<uint4*>(
          sm.X[stg] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(tl), static_cast<uint32_t>(c16 << 4))) = xv;
    }
    if (tid < BN) {
      const int tok = sm.tids[tid];
      sm.x_sc[stg][tid] =
          (tok >= 0) ? __ldg(&x_vtq[static_cast<size_t>(tok) * static_cast<size_t>(NB) + b].scale) : 0.0f;
    }
  };

  const uint8_t* w_mat = (wg == 0) ? tk.slab : (tk.slab + sz_w1);
  const int tile_base = (row0 >> 3) + (warp << 1);

  auto decode_w_stage = [&](int b, int stg) {
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int mt = tile_base + sub;
      const int w_r = (warp << 4) + (sub << 3) + j;
      float d_cur = 0.0f;
      uint32_t mw[8];
      if ((mt << 3) < inter_dim) {
        if constexpr (VTYPE == kVTQ_T3) {
          const HopVtqT3Raw raw = hop_vtq_t3_load_stream(
              w_mat + (static_cast<size_t>(mt) * static_cast<size_t>(NB) + static_cast<size_t>(b)) * TB, lane);
          hop_vtq_t3_decode_raw(raw, rbook, d_cur, mw);
        } else {
          direct_decode_reg<VTYPE>(
              w_mat + (static_cast<size_t>(mt) * static_cast<size_t>(NB) + static_cast<size_t>(b)) * TB,
              lane, rbook, d_cur, mw);
        }
      } else {
#pragma unroll
        for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
      }
      if (q == 0) sm.w_sc[stg][wg][w_r] = d_cur * 0.5f;
      const uint4 s0 = make_uint4(mw[0] ^ 0x80808080u, mw[1] ^ 0x80808080u,
                                  mw[2] ^ 0x80808080u, mw[3] ^ 0x80808080u);
      const uint4 s1 = make_uint4(mw[4] ^ 0x80808080u, mw[5] ^ 0x80808080u,
                                  mw[6] ^ 0x80808080u, mw[7] ^ 0x80808080u);
      *reinterpret_cast<uint4*>(
          sm.u.W[stg][wg] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(w_r), static_cast<uint32_t>((q << 5) + 0))) = s0;
      *reinterpret_cast<uint4*>(
          sm.u.W[stg][wg] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(w_r), static_cast<uint32_t>((q << 5) + 16))) = s1;
    }
  };

  // Prime stage 0 (X[0] + W[0])
  load_x_stage(0, 0);
  decode_w_stage(0, 0);
  fence_proxy_async_shared_cta();
  __syncthreads();

  float acc_f[kAccN];
#pragma unroll
  for (int i = 0; i < kAccN; ++i) acc_f[i] = 0.0f;

  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  for (int b = 0; b < NB; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;

    // 4x INT8 WGMMA across K=128 (`m64n32k32` or `m64n64k32`) on stage `cur`
    int32_t iacc[kAccN];
    {
      const uint64_t dw = make_gmma_desc_sw128(sm.u.W[cur][wg], 1024u, 16u);
      const uint64_t dx = make_gmma_desc_sw128(sm.X[cur], 1024u, 16u);
      wgmma_fence();
      if constexpr (BN == 32) {
        wgmma_m64n32k32_s32_s8_ss<0>(iacc, dw + 0ull, dx + 0ull);
        wgmma_m64n32k32_s32_s8_ss<1>(iacc, dw + 2ull, dx + 2ull);
        wgmma_m64n32k32_s32_s8_ss<1>(iacc, dw + 4ull, dx + 4ull);
        wgmma_m64n32k32_s32_s8_ss<1>(iacc, dw + 6ull, dx + 6ull);
      } else {
        wgmma_m64n64k32_s32_s8_ss<0>(iacc, dw + 0ull, dx + 0ull);
        wgmma_m64n64k32_s32_s8_ss<1>(iacc, dw + 2ull, dx + 2ull);
        wgmma_m64n64k32_s32_s8_ss<1>(iacc, dw + 4ull, dx + 4ull);
        wgmma_m64n64k32_s32_s8_ss<1>(iacc, dw + 6ull, dx + 6ull);
      }
      wgmma_commit_group();
    }

    // Overlap BOTH X[nxt] load AND W[nxt] VTQ decode behind INT8 WGMMA!
    if (b + 1 < NB) {
      load_x_stage(b + 1, nxt);
      decode_w_stage(b + 1, nxt);
      fence_proxy_async_shared_cta();
    }
    wgmma_wait_group<0>();

    // Bit-exact promotion: max |iacc| <= 128 * 123 * 127 = 1,999,488 < 2^22!
    const float ws0 = sm.w_sc[cur][wg][r0];
    const float ws1 = sm.w_sc[cur][wg][r1];
#pragma unroll
    for (int i = 0; i < kSubTiles; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const float xs0 = sm.x_sc[cur][c0 + 0];
      const float xs1 = sm.x_sc[cur][c0 + 1];
      acc_f[4 * i + 0] = fmaf(hop_s32_to_f32_exact22(iacc[4 * i + 0]), ws0 * xs0, acc_f[4 * i + 0]);
      acc_f[4 * i + 1] = fmaf(hop_s32_to_f32_exact22(iacc[4 * i + 1]), ws0 * xs1, acc_f[4 * i + 1]);
      acc_f[4 * i + 2] = fmaf(hop_s32_to_f32_exact22(iacc[4 * i + 2]), ws1 * xs0, acc_f[4 * i + 2]);
      acc_f[4 * i + 3] = fmaf(hop_s32_to_f32_exact22(iacc[4 * i + 3]), ws1 * xs1, acc_f[4 * i + 3]);
    }
    __syncthreads();
  }

  // Epilogue: WG0 hands off Gate via overlaid `sm.u.g_ep[64][BN]`; WG1 computes clamped SwiGLU * weight!
  if (wg == 0) {
#pragma unroll
    for (int i = 0; i < kSubTiles; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      sm.u.g_ep[r0][c0 + 0] = acc_f[4 * i + 0];
      sm.u.g_ep[r0][c0 + 1] = acc_f[4 * i + 1];
      sm.u.g_ep[r1][c0 + 0] = acc_f[4 * i + 2];
      sm.u.g_ep[r1][c0 + 1] = acc_f[4 * i + 3];
    }
  }
  __syncthreads();

  if (wg == 1) {
    const int gr0 = row0 + r0;
    const int gr1 = row0 + r1;
    const bool vr0 = (gr0 < inter_dim);
    const bool vr1 = (gr1 < inter_dim);
#pragma unroll
    for (int i = 0; i < kSubTiles; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const int c1 = c0 + 1;
      if (c0 < nc) {
        const float tw0 = sm.twts[c0];
        const size_t base0 = static_cast<size_t>(tk.inter_off + tc0 + c0) * static_cast<size_t>(inter_dim);
        if (vr0) scratch_inter[base0 + gr0] = hop_ds41_clamped_swiglu(sm.u.g_ep[r0][c0], acc_f[4 * i + 0], limit, tw0);
        if (vr1) scratch_inter[base0 + gr1] = hop_ds41_clamped_swiglu(sm.u.g_ep[r1][c0], acc_f[4 * i + 2], limit, tw0);
      }
      if (c1 < nc) {
        const float tw1 = sm.twts[c1];
        const size_t base1 = static_cast<size_t>(tk.inter_off + tc0 + c1) * static_cast<size_t>(inter_dim);
        if (vr0) scratch_inter[base1 + gr0] = hop_ds41_clamped_swiglu(sm.u.g_ep[r0][c1], acc_f[4 * i + 1], limit, tw1);
        if (vr1) scratch_inter[base1 + gr1] = hop_ds41_clamped_swiglu(sm.u.g_ep[r1][c1], acc_f[4 * i + 3], limit, tw1);
      }
    }
  }
#else
  (void)x_vtq; (void)tok_ids; (void)tok_weights; (void)tasks_opt; (void)single_task;
  (void)scratch_inter; (void)dim; (void)inter_dim; (void)limit; (void)sz_w1;
#endif
}

template <int VTYPE, int BN, bool DIRECT_STORE>
__global__ void __launch_bounds__(256, 2) k_hop_ds41_vtq_moe_down_wgmma_sm90(
    const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
    const int32_t* __restrict__ dn_tok_ids,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks_opt,
    vx::ds41::kern::HotExpertTask single_task,
    float* __restrict__ y_accum,
    int dim, int inter_dim, size_t off_w2) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  static_assert(BN == 32 || BN == 64, "BN must be 32 or 64");
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  constexpr int kAccN = BN / 2;
  constexpr int kSubTiles = BN / 8;

  struct alignas(1024) VtqDnSmem {
    alignas(1024) int8_t W[2][2][64 * 128];  // 32 KiB: [stage][wg] double-buffered 128B-swizzled
    alignas(1024) int8_t X[2][BN * 128];     // 8 / 16 KiB: double-buffered mid_vtq
    alignas(16) float w_sc[2][2][64];
    alignas(16) float x_sc[2][BN];
    alignas(16) int32_t dn_ids[BN];
  };
  extern __shared__ uint8_t raw_smem[];
  VtqDnSmem& sm = *reinterpret_cast<VtqDnSmem*>(raw_smem);

  const vx::ds41::kern::HotExpertTask tk = (tasks_opt != nullptr) ? tasks_opt[blockIdx.y] : single_task;
  const int tc0 = static_cast<int>(blockIdx.z) * BN;
  if (tc0 >= tk.n_tok) return;
  const int nc = min(BN, tk.n_tok - tc0);
  const int row0 = static_cast<int>(blockIdx.x) * 128;
  if (row0 >= dim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int j = lane_row(lane);
  const int q = lane_quadpair(lane);
  const int NB = inter_dim >> 7;

  if (tid < BN) {
    sm.dn_ids[tid] = (tid < nc) ? __ldg(dn_tok_ids + tk.tok_off + tc0 + tid) : -1;
  }
  __syncthreads();

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  auto load_x_stage = [&](int b, int stg) {
    constexpr int kU4PerThr = (BN * 8) / 256;
#pragma unroll
    for (int u = 0; u < kU4PerThr; ++u) {
      const int idx = tid + (u << 8);
      const int tl = idx >> 3;
      const int c16 = idx & 7;
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (tl < nc) {
        const VtqAct128* a = mid_vtq + static_cast<size_t>(tk.inter_off + tc0 + tl) * static_cast<size_t>(NB) + b;
        xv = __ldg(reinterpret_cast<const uint4*>(a->qs[0]) + c16);
      }
      *reinterpret_cast<uint4*>(
          sm.X[stg] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(tl), static_cast<uint32_t>(c16 << 4))) = xv;
    }
    if (tid < BN) {
      sm.x_sc[stg][tid] =
          (tid < nc) ? __ldg(&mid_vtq[static_cast<size_t>(tk.inter_off + tc0 + tid) * static_cast<size_t>(NB) + b].scale) : 0.0f;
    }
  };

  const uint8_t* w2 = tk.slab + off_w2;
  const int tile_base = ((row0 + (wg << 6)) >> 3) + (warp << 1);

  auto decode_w_stage = [&](int b, int stg) {
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int mt = tile_base + sub;
      const int w_r = (warp << 4) + (sub << 3) + j;
      float d_cur = 0.0f;
      uint32_t mw[8];
      if ((mt << 3) < dim) {
        if constexpr (VTYPE == kVTQ_T3) {
          const HopVtqT3Raw raw = hop_vtq_t3_load_stream(
              w2 + (static_cast<size_t>(mt) * static_cast<size_t>(NB) + static_cast<size_t>(b)) * TB, lane);
          hop_vtq_t3_decode_raw(raw, rbook, d_cur, mw);
        } else {
          direct_decode_reg<VTYPE>(
              w2 + (static_cast<size_t>(mt) * static_cast<size_t>(NB) + static_cast<size_t>(b)) * TB,
              lane, rbook, d_cur, mw);
        }
      } else {
#pragma unroll
        for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
      }
      if (q == 0) sm.w_sc[stg][wg][w_r] = d_cur * 0.5f;
      const uint4 s0 = make_uint4(mw[0] ^ 0x80808080u, mw[1] ^ 0x80808080u,
                                  mw[2] ^ 0x80808080u, mw[3] ^ 0x80808080u);
      const uint4 s1 = make_uint4(mw[4] ^ 0x80808080u, mw[5] ^ 0x80808080u,
                                  mw[6] ^ 0x80808080u, mw[7] ^ 0x80808080u);
      *reinterpret_cast<uint4*>(
          sm.W[stg][wg] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(w_r), static_cast<uint32_t>((q << 5) + 0))) = s0;
      *reinterpret_cast<uint4*>(
          sm.W[stg][wg] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(w_r), static_cast<uint32_t>((q << 5) + 16))) = s1;
    }
  };

  load_x_stage(0, 0);
  decode_w_stage(0, 0);
  fence_proxy_async_shared_cta();
  __syncthreads();

  float acc_f[kAccN];
#pragma unroll
  for (int i = 0; i < kAccN; ++i) acc_f[i] = 0.0f;

  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  for (int b = 0; b < NB; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;

    int32_t iacc[kAccN];
    {
      const uint64_t dw = make_gmma_desc_sw128(sm.W[cur][wg], 1024u, 16u);
      const uint64_t dx = make_gmma_desc_sw128(sm.X[cur], 1024u, 16u);
      wgmma_fence();
      if constexpr (BN == 32) {
        wgmma_m64n32k32_s32_s8_ss<0>(iacc, dw + 0ull, dx + 0ull);
        wgmma_m64n32k32_s32_s8_ss<1>(iacc, dw + 2ull, dx + 2ull);
        wgmma_m64n32k32_s32_s8_ss<1>(iacc, dw + 4ull, dx + 4ull);
        wgmma_m64n32k32_s32_s8_ss<1>(iacc, dw + 6ull, dx + 6ull);
      } else {
        wgmma_m64n64k32_s32_s8_ss<0>(iacc, dw + 0ull, dx + 0ull);
        wgmma_m64n64k32_s32_s8_ss<1>(iacc, dw + 2ull, dx + 2ull);
        wgmma_m64n64k32_s32_s8_ss<1>(iacc, dw + 4ull, dx + 4ull);
        wgmma_m64n64k32_s32_s8_ss<1>(iacc, dw + 6ull, dx + 6ull);
      }
      wgmma_commit_group();
    }

    if (b + 1 < NB) {
      load_x_stage(b + 1, nxt);
      decode_w_stage(b + 1, nxt);
      fence_proxy_async_shared_cta();
    }
    wgmma_wait_group<0>();

    const float ws0 = sm.w_sc[cur][wg][r0];
    const float ws1 = sm.w_sc[cur][wg][r1];
#pragma unroll
    for (int i = 0; i < kSubTiles; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const float xs0 = sm.x_sc[cur][c0 + 0];
      const float xs1 = sm.x_sc[cur][c0 + 1];
      acc_f[4 * i + 0] = fmaf(hop_s32_to_f32_exact22(iacc[4 * i + 0]), ws0 * xs0, acc_f[4 * i + 0]);
      acc_f[4 * i + 1] = fmaf(hop_s32_to_f32_exact22(iacc[4 * i + 1]), ws0 * xs1, acc_f[4 * i + 1]);
      acc_f[4 * i + 2] = fmaf(hop_s32_to_f32_exact22(iacc[4 * i + 2]), ws1 * xs0, acc_f[4 * i + 2]);
      acc_f[4 * i + 3] = fmaf(hop_s32_to_f32_exact22(iacc[4 * i + 3]), ws1 * xs1, acc_f[4 * i + 3]);
    }
    __syncthreads();
  }

  const int gr0 = row0 + (wg << 6) + r0;
  const int gr1 = gr0 + 8;
  const bool vr0 = (gr0 < dim);
  const bool vr1 = (gr1 < dim);

#pragma unroll
  for (int i = 0; i < kSubTiles; ++i) {
    const int c0 = (i << 3) + (t4 << 1);
    const int c1 = c0 + 1;
    if (c0 < nc) {
      const int d0 = sm.dn_ids[c0];
      if (d0 >= 0) {
        float* yp0 = y_accum + static_cast<size_t>(d0) * static_cast<size_t>(dim);
        if constexpr (DIRECT_STORE) {
          if (vr0) yp0[gr0] = acc_f[4 * i + 0];
          if (vr1) yp0[gr1] = acc_f[4 * i + 2];
        } else {
          if (vr0) atomicAdd(&yp0[gr0], acc_f[4 * i + 0]);
          if (vr1) atomicAdd(&yp0[gr1], acc_f[4 * i + 2]);
        }
      }
    }
    if (c1 < nc) {
      const int d1 = sm.dn_ids[c1];
      if (d1 >= 0) {
        float* yp1 = y_accum + static_cast<size_t>(d1) * static_cast<size_t>(dim);
        if constexpr (DIRECT_STORE) {
          if (vr0) yp1[gr0] = acc_f[4 * i + 1];
          if (vr1) yp1[gr1] = acc_f[4 * i + 3];
        } else {
          if (vr0) atomicAdd(&yp1[gr0], acc_f[4 * i + 1]);
          if (vr1) atomicAdd(&yp1[gr1], acc_f[4 * i + 3]);
        }
      }
    }
  }
#else
  (void)mid_vtq; (void)dn_tok_ids; (void)tasks_opt; (void)single_task;
  (void)y_accum; (void)dim; (void)inter_dim; (void)off_w2;
#endif
}

// =================================================================================================
// 3. P3A: Hopper 227 KiB Opt-In SMEM `BM=64 x BN=128` 2-WG FP16 RS WGMMA CSA2 Indexer (`D=128`)
//    Dynamic SMEM: 72 KiB -> 3 CTAs/SM in 227 KiB! Uses RS WGMMA (`923 TFLOPS` peak), 0 B spills!
// =================================================================================================
struct alignas(1024) Csa2IdxSmem {
  alignas(1024) __half K[2][2][64 * 64];  // 32 KiB: [wg][d_sl][64 keys x 64 half] resident!
  alignas(1024) __half Q[2][2][64 * 64];  // 32 KiB: [stage][d_sl][64 queries x 64 half] double-buf!
  alignas(16) float W[64][32];            // 8 KiB:  [64 queries][up to 32 heads] pre-scaled weights
};
static constexpr size_t kCsa2IdxSmemBytes = sizeof(Csa2IdxSmem);

template <int NH>
__global__ void __launch_bounds__(256, 2) k_hop_ds41_csa2_indexer_score_sm90(
    const __half* __restrict__ q_idx,
    const __half* __restrict__ k_cache,
    const float* __restrict__ weights,
    const uint8_t* __restrict__ cand_mask,
    float* __restrict__ scores_out,
    int seqlen, int start_pos, int compress_len, int compress_ratio) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  static_assert(NH == 8 || NH == 16 || NH == 32, "NH must be 8, 16, or 32");
  extern __shared__ uint8_t raw_smem[];
  Csa2IdxSmem& sm = *reinterpret_cast<Csa2IdxSmem*>(raw_smem);

  const int t0 = static_cast<int>(blockIdx.x) * 128;
  const int m0 = static_cast<int>(blockIdx.y) * 64;
  if (m0 >= seqlen || t0 >= compress_len) return;

  const int nm = min(64, seqlen - m0);
  const int max_vis = (start_pos + m0 + nm) / compress_ratio;
  const int tid = static_cast<int>(threadIdx.x);

  // Fast causal early-exit when every key in [t0, t0+127] is strictly future for all queries in [m0, m0+nm-1].
  if (t0 >= max_vis) {
    const int nt_here = min(128, compress_len - t0);
    for (int idx = tid; idx < nm * nt_here; idx += 256) {
      const int dm = idx / nt_here;
      const int dt = idx - dm * nt_here;
      scores_out[static_cast<size_t>(m0 + dm) * static_cast<size_t>(compress_len) + (t0 + dt)] = -CUDART_INF_F;
    }
    return;
  }

  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const float scale = (1.0f / sqrtf(128.0f)) *
                      (1.0f / sqrtf(static_cast<float>(vx::ds41::Config::kIndexNumHeads)));

  // 1) Load resident K[128 x 128] FP16 -> 2048 uint4s (8 uint4s/thread) into 128B-swizzled sm.K[wg][d_sl]
  {
    const int c16 = tid & 15;  // 0..15 (16 uint4s = 128 halfs)
    const int d_sl = c16 >> 3;
    const uint32_t col_b = static_cast<uint32_t>((c16 & 7) << 4);
    const int k_base = tid >> 4;  // 0..15
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int kr = k_base + (u << 4);  // 0..127
      const int kt = t0 + kr;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (kt < compress_len) {
        kv = __ldg(reinterpret_cast<const uint4*>(
            k_cache + static_cast<size_t>(kt) * 128ULL + (c16 << 3)));
      }
      *reinterpret_cast<uint4*>(
          reinterpret_cast<uint8_t*>(sm.K[kr >> 6][d_sl]) +
          gmma_sw128_2d_byte_offset(static_cast<uint32_t>(kr & 63), col_b)) = kv;
    }
  }

  // 2) Load pre-scaled head weights W[64][NH]
  for (int idx = tid; idx < 64 * NH; idx += 256) {
    const int dm = idx / NH;
    const int h = idx - dm * NH;
    sm.W[dm][h] = (dm < nm)
                      ? (__ldg(weights + static_cast<size_t>(m0 + dm) * static_cast<size_t>(NH) + h) * scale)
                      : 0.0f;
  }

  auto load_q_head_async = [&](int h, int stg) {
    // 64 queries x 128 halfs = 1024 uint4s -> 4 uint4s/thread via cp.async (0 data regs!)
    const int c16 = tid & 15;
    const int d_sl = c16 >> 3;
    const uint32_t col_b = static_cast<uint32_t>((c16 & 7) << 4);
    const int m_base = tid >> 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int dm = m_base + (u << 4);  // 0..63
      uint8_t* dst = reinterpret_cast<uint8_t*>(sm.Q[stg][d_sl]) +
                     gmma_sw128_2d_byte_offset(static_cast<uint32_t>(dm), col_b);
      if (dm < nm) {
        const size_t q_off = (static_cast<size_t>(m0 + dm) * static_cast<size_t>(NH) + static_cast<size_t>(h)) * 128ULL;
        const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        const void* gptr = static_cast<const void*>(q_idx + q_off + (c16 << 3));
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(gptr));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  load_q_head_async(0, 0);
  asm volatile("cp.async.wait_group 0;\n");
  fence_proxy_async_shared_cta();
  __syncthreads();

  float total[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) total[i] = 0.0f;

  const uint32_t a_row = static_cast<uint32_t>((warp << 4) + (lane & 15));
  const uint32_t a_sub_b = static_cast<uint32_t>((lane >> 4) << 4);
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  for (int h = 0; h < NH; ++h) {
    const int cur = h & 1;
    const int nxt = cur ^ 1;
    float s_acc[32];

    // D-slice 0 (cols 0..63): 4x ldmatrix.x4 + 4x RS FP16 WGMMA
    {
      const uint8_t* q0_base = reinterpret_cast<const uint8_t*>(sm.Q[cur][0]);
      uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
      uint32_t a20, a21, a22, a23, a30, a31, a32, a33;
      hop_ds41_ldmatrix_x4(a00, a01, a02, a03, q0_base + gmma_sw128_2d_byte_offset(a_row, 0u + a_sub_b));
      hop_ds41_ldmatrix_x4(a10, a11, a12, a13, q0_base + gmma_sw128_2d_byte_offset(a_row, 32u + a_sub_b));
      hop_ds41_ldmatrix_x4(a20, a21, a22, a23, q0_base + gmma_sw128_2d_byte_offset(a_row, 64u + a_sub_b));
      hop_ds41_ldmatrix_x4(a30, a31, a32, a33, q0_base + gmma_sw128_2d_byte_offset(a_row, 96u + a_sub_b));
      const uint64_t dk0 = make_gmma_desc_sw128(sm.K[wg][0], 1024u, 16u);
      wgmma_fence();
      wgmma_m64n64k16_f32_f16_rs<0, 0>(s_acc, a00, a01, a02, a03, dk0 + 0ull);
      wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, a10, a11, a12, a13, dk0 + 2ull);
      wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, a20, a21, a22, a23, dk0 + 4ull);
      wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, a30, a31, a32, a33, dk0 + 6ull);
      wgmma_commit_group();
      wgmma_wait_group<0>();
    }

    // D-slice 1 (cols 64..127): 4x ldmatrix.x4 + 4x RS FP16 WGMMA, overlapped with async Q[h+1] prefetch!
    {
      const uint8_t* q1_base = reinterpret_cast<const uint8_t*>(sm.Q[cur][1]);
      uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
      uint32_t a20, a21, a22, a23, a30, a31, a32, a33;
      hop_ds41_ldmatrix_x4(a00, a01, a02, a03, q1_base + gmma_sw128_2d_byte_offset(a_row, 0u + a_sub_b));
      hop_ds41_ldmatrix_x4(a10, a11, a12, a13, q1_base + gmma_sw128_2d_byte_offset(a_row, 32u + a_sub_b));
      hop_ds41_ldmatrix_x4(a20, a21, a22, a23, q1_base + gmma_sw128_2d_byte_offset(a_row, 64u + a_sub_b));
      hop_ds41_ldmatrix_x4(a30, a31, a32, a33, q1_base + gmma_sw128_2d_byte_offset(a_row, 96u + a_sub_b));
      const uint64_t dk1 = make_gmma_desc_sw128(sm.K[wg][1], 1024u, 16u);
      wgmma_fence();
      wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, a00, a01, a02, a03, dk1 + 0ull);
      wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, a10, a11, a12, a13, dk1 + 2ull);
      wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, a20, a21, a22, a23, dk1 + 4ull);
      wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, a30, a31, a32, a33, dk1 + 6ull);
      wgmma_commit_group();
    }

    if (h + 1 < NH) {
      load_q_head_async(h + 1, nxt);
    }
    wgmma_wait_group<0>();

    // Per-head ReLU + weight accumulation in registers
    const float w0 = sm.W[r0][h];
    const float w1 = sm.W[r1][h];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (s_acc[4 * i + 0] > 0.0f) total[4 * i + 0] = fmaf(s_acc[4 * i + 0], w0, total[4 * i + 0]);
      if (s_acc[4 * i + 1] > 0.0f) total[4 * i + 1] = fmaf(s_acc[4 * i + 1], w0, total[4 * i + 1]);
      if (s_acc[4 * i + 2] > 0.0f) total[4 * i + 2] = fmaf(s_acc[4 * i + 2], w1, total[4 * i + 2]);
      if (s_acc[4 * i + 3] > 0.0f) total[4 * i + 3] = fmaf(s_acc[4 * i + 3], w1, total[4 * i + 3]);
    }
    if (h + 1 < NH) {
      asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
    }
  }

  // Write final masked scores directly (zero cross-WG sync!)
  const int gm0 = m0 + r0;
  const int gm1 = m0 + r1;
  const bool vm0 = (gm0 < seqlen);
  const bool vm1 = (gm1 < seqlen);
  const int vis0 = vm0 ? ((start_pos + gm0 + 1) / compress_ratio) : 0;
  const int vis1 = vm1 ? ((start_pos + gm1 + 1) / compress_ratio) : 0;
  const int t_wg = t0 + (wg << 6);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int tc0 = t_wg + (i << 3) + (t4 << 1);
    const int tc1 = tc0 + 1;
    if (vm0) {
      const size_t base0 = static_cast<size_t>(gm0) * static_cast<size_t>(compress_len);
      if (tc0 < compress_len) {
        const bool ok = (tc0 < vis0) && (cand_mask == nullptr || cand_mask[base0 + tc0] != 0);
        scores_out[base0 + tc0] = ok ? total[4 * i + 0] : -CUDART_INF_F;
      }
      if (tc1 < compress_len) {
        const bool ok = (tc1 < vis0) && (cand_mask == nullptr || cand_mask[base0 + tc1] != 0);
        scores_out[base0 + tc1] = ok ? total[4 * i + 1] : -CUDART_INF_F;
      }
    }
    if (vm1) {
      const size_t base1 = static_cast<size_t>(gm1) * static_cast<size_t>(compress_len);
      if (tc0 < compress_len) {
        const bool ok = (tc0 < vis1) && (cand_mask == nullptr || cand_mask[base1 + tc0] != 0);
        scores_out[base1 + tc0] = ok ? total[4 * i + 2] : -CUDART_INF_F;
      }
      if (tc1 < compress_len) {
        const bool ok = (tc1 < vis1) && (cand_mask == nullptr || cand_mask[base1 + tc1] != 0);
        scores_out[base1 + tc1] = ok ? total[4 * i + 3] : -CUDART_INF_F;
      }
    }
  }
#else
  (void)q_idx; (void)k_cache; (void)weights; (void)cand_mask; (void)scores_out;
  (void)seqlen; (void)start_pos; (void)compress_len; (void)compress_ratio;
#endif
}

// =================================================================================================
// 4. P3B: Hopper 227 KiB Opt-In SMEM `BK=32/64` CSA2 Sparse Attention (`D=512`, `SK=1..32`)
//    - 2-stage `cp.async.cg.shared.global.L2::128B` into 128B-swizzled `s_kv[2][8][BK*64]`
//    - Stage A (`Q@K^T`): hardware `ldmatrix.x4` + `mma.m16n8k16` (0 bank conflicts!)
//    - Stage B (Softmax): 100% 32-lane warp utilization across `BK=32` or `BK=64` keys!
//    - Stage C (`P@V`):   hardware `ldmatrix.x4.trans` + `mma.m16n8k16` (ZERO scalar 16-bit V reads!)
//    - Epilogue: 100%-coalesced 128-bit `uint4`/`float4` writeout via reused `s_kv[0]`!
// =================================================================================================
template <int BK>
struct alignas(1024) Csa2AttnSmem {
  alignas(1024) __half s_kv[2][8][BK * 64];  // BK=32: 64 KiB, BK=64: 128 KiB (128B-swizzled)
  alignas(16) float s_dots[8][8][BK];        // BK=32: 8 KiB,  BK=64: 16 KiB
  alignas(16) __half s_p[8][BK];             // BK=32: 512 B,  BK=64: 1 KiB
  alignas(16) const uint4* s_kvp[2][BK];     // BK=32: 512 B,  BK=64: 1 KiB
  alignas(16) float s_alpha[8];
  alignas(16) float s_max[8];
  alignas(16) float s_sum[8];
  alignas(16) const __half* s_win_kv_m;
  alignas(8) const __half* s_comp_kv_m;
  alignas(4) int s_comp_len_m;
};

template <int BK, bool SPLIT_K>
__global__ void __launch_bounds__(256, (BK == 32) ? 2 : 1) k_hop_ds41_csa2_sparse_attn_d512_sm90(
    const __half* __restrict__ q,
    const __half* __restrict__ win_kv, int win_len,
    const __half* __restrict__ comp_kv, int comp_len,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    __half* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int M, int H, int total_topk, int SK, float scale,
    const int* __restrict__ d_win_len = nullptr,
    const int* __restrict__ d_comp_len = nullptr,
    const int* __restrict__ d_total_topk = nullptr,
    const int32_t* __restrict__ d_slot_ids = nullptr,
    size_t win_slot_stride = 0,
    size_t comp_slot_stride = 0,
    const int32_t* __restrict__ d_comp_lens = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
  if (d_win_len != nullptr) win_len = *d_win_len;
  if (d_comp_len != nullptr) comp_len = *d_comp_len;
  if (d_total_topk != nullptr) total_topk = *d_total_topk;

  extern __shared__ uint8_t raw_smem[];
  Csa2AttnSmem<BK>& sm = *reinterpret_cast<Csa2AttnSmem<BK>*>(raw_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int hg = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;

  if (tid == 0) {
    const int sid = (d_slot_ids != nullptr) ? d_slot_ids[m] : 0;
    sm.s_win_kv_m = win_kv + static_cast<size_t>(sid) * win_slot_stride;
    sm.s_comp_kv_m = (comp_kv != nullptr) ? (comp_kv + static_cast<size_t>(sid) * comp_slot_stride) : nullptr;
    sm.s_comp_len_m = (d_comp_lens != nullptr) ? d_comp_lens[m] : comp_len;
  }
  __syncthreads();

  // Preload Q[hg*8 + gid, wid*64 .. wid*64+63] into standard m16n8k16 Operand B registers:
  //   qr_lo[kc] = half2(d = wid*64 + kc*16 + 2*t4 .. +1)
  //   qr_hi[kc] = half2(d = wid*64 + kc*16 + 8 + 2*t4 .. +9)
  const __half* q_row = q + static_cast<size_t>(m * H + hg * 8 + gid) * 512ULL + static_cast<size_t>(wid) * 64ULL;
  uint32_t qr_lo[4];
  uint32_t qr_hi[4];
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    qr_lo[kc] = __ldg(reinterpret_cast<const uint32_t*>(q_row + kc * 16 + (t4 << 1)));
    qr_hi[kc] = __ldg(reinterpret_cast<const uint32_t*>(q_row + kc * 16 + 8 + (t4 << 1)));
  }

  float acc[4][4] = {};
  float score_max = -1e30f;
  float sum_exp = 0.0f;

  const int32_t* idxs = topk_idxs + static_cast<size_t>(m) * static_cast<size_t>(total_topk);
  const int k_begin = SPLIT_K ? ((sk * total_topk) / SK) : 0;
  const int k_end = SPLIT_K ? (((sk + 1) * total_topk) / SK) : total_topk;

  auto resolve_kv_ptrs = [&](int k_off, int nt_cur, int stg) {
    if (tid < BK) {
      const uint4* ptr = nullptr;
      if (tid < nt_cur) {
        const int32_t idx = __ldg(idxs + k_off + tid);
        if (idx >= 0) {
          if (idx < win_len) {
            ptr = reinterpret_cast<const uint4*>(sm.s_win_kv_m + static_cast<size_t>(idx) * 512ULL);
          } else {
            const int cidx = idx - win_len;
            const __half* ckv_m = sm.s_comp_kv_m;
            if (cidx < sm.s_comp_len_m && ckv_m != nullptr) {
              ptr = reinterpret_cast<const uint4*>(ckv_m + static_cast<size_t>(cidx) * 512ULL);
            }
          }
        }
      }
      sm.s_kvp[stg][tid] = ptr;
    }
  };

  auto issue_cp_async_tile = [&](int nt_cur, int stg) {
    for (int idx4 = tid; idx4 < BK * 64; idx4 += 256) {
      const int t = idx4 >> 6;
      const int c = idx4 & 63;
      const int dblk = c >> 3;
      const int c8 = c & 7;
      uint8_t* dst_p = reinterpret_cast<uint8_t*>(sm.s_kv[stg][dblk]) +
                       gmma_sw128_2d_byte_offset(static_cast<uint32_t>(t), static_cast<uint32_t>(c8 << 4));
      const uint4* ptr = (t < nt_cur) ? sm.s_kvp[stg][t] : nullptr;
      if (ptr != nullptr) {
        const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_p));
        const void* gptr = static_cast<const void*>(ptr + c);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(gptr));
      } else {
        *reinterpret_cast<uint4*>(dst_p) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  if (k_begin < k_end) {
    const int nt0 = min(BK, k_end - k_begin);
    resolve_kv_ptrs(k_begin, nt0, 0);
    __syncthreads();
    issue_cp_async_tile(nt0, 0);
  }

  int stg = 0;
  for (int k0 = k_begin; k0 < k_end; k0 += BK) {
    const int nt = min(BK, k_end - k0);
    const int k_next = k0 + BK;
    const bool has_next = (k_next < k_end);
    const int nxt = stg ^ 1;

    if (has_next) {
      const int nt_next = min(BK, k_end - k_next);
      resolve_kv_ptrs(k_next, nt_next, nxt);
      __syncthreads();
      issue_cp_async_tile(nt_next, nxt);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    // ---- Stage A: K[BK, 64] @ Q[8, 64]^T using ldmatrix.x4 + mma.m16n8k16 ----
    const uint8_t* kv_base = reinterpret_cast<const uint8_t*>(sm.s_kv[stg][wid]);
    const int lm_r_off = lane & 15;
    const int lm_c_sub = (lane >> 4) << 4;  // 0 or 16 B
#pragma unroll
    for (int kb = 0; kb < (BK / 16); ++kb) {
      const int k_off = kb << 4;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t a0, a1, a2, a3;
        hop_ds41_ldmatrix_x4(
            a0, a1, a2, a3,
            kv_base + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_off + lm_r_off),
                                                static_cast<uint32_t>((kc << 5) + lm_c_sub)));
        vx::gpu::mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, qr_lo[kc], qr_hi[kc]);
      }
      sm.s_dots[wid][2 * t4 + 0][k_off + gid] = s0;
      sm.s_dots[wid][2 * t4 + 1][k_off + gid] = s1;
      sm.s_dots[wid][2 * t4 + 0][k_off + gid + 8] = s2;
      sm.s_dots[wid][2 * t4 + 1][k_off + gid + 8] = s3;
    }
    __syncthreads();

    // ---- Stage B: 100% 32-lane Online Softmax across BK keys (1 warp = 1 head wid) ----
    {
      constexpr int kKeysPerLane = BK / 32;  // 1 for BK=32, 2 for BK=64
      float dots[kKeysPerLane];
      bool valids[kKeysPerLane];
      float tmax = -1e30f;
#pragma unroll
      for (int ki = 0; ki < kKeysPerLane; ++ki) {
        const int tk_idx = lane + ki * 32;
        const bool ok = (tk_idx < nt) && (sm.s_kvp[stg][tk_idx] != nullptr);
        valids[ki] = ok;
        if (ok) {
          const float d = ((sm.s_dots[0][wid][tk_idx] + sm.s_dots[1][wid][tk_idx]) +
                           (sm.s_dots[2][wid][tk_idx] + sm.s_dots[3][wid][tk_idx]) +
                           (sm.s_dots[4][wid][tk_idx] + sm.s_dots[5][wid][tk_idx]) +
                           (sm.s_dots[6][wid][tk_idx] + sm.s_dots[7][wid][tk_idx])) * scale;
          dots[ki] = d;
          tmax = fmaxf(tmax, d);
        } else {
          dots[ki] = -1e30f;
        }
      }
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 16));

      const bool has_valid = (tmax > -1e29f);
      const float nmax = has_valid ? fmaxf(score_max, tmax) : score_max;
      const float alpha = has_valid ? ((sum_exp > 0.0f) ? expf(score_max - nmax) : 0.0f) : 1.0f;

      float psum = 0.0f;
#pragma unroll
      for (int ki = 0; ki < kKeysPerLane; ++ki) {
        const int tk_idx = lane + ki * 32;
        const float pv = (has_valid && valids[ki]) ? expf(dots[ki] - nmax) : 0.0f;
        psum += pv;
        sm.s_p[wid][tk_idx] = __float2half(pv);
      }
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      psum += __shfl_xor_sync(0xffffffffu, psum, 4);
      psum += __shfl_xor_sync(0xffffffffu, psum, 8);
      psum += __shfl_xor_sync(0xffffffffu, psum, 16);

      if (has_valid) {
        sum_exp = sum_exp * alpha + psum;
        score_max = nmax;
      }
      if (lane == 0) sm.s_alpha[wid] = alpha;
    }
    __syncthreads();

    // ---- Stage C: V^T[64 d, BK k] @ P[8 h, BK k]^T via hardware ldmatrix.x4.trans (0 scalar V reads!) ----
    const float al0 = sm.s_alpha[2 * t4 + 0];
    const float al1 = sm.s_alpha[2 * t4 + 1];
#pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
      acc[dc][0] *= al0;
      acc[dc][1] *= al1;
      acc[dc][2] *= al0;
      acc[dc][3] *= al1;
    }

    const int vt_k_off_lane = ((lane >> 4) << 3) + (lane & 7);  // 0..7 or 8..15
    const int vt_d_sub_b = (((lane >> 3) & 1) << 4);            // 0 or 16 B (8 halfs)
#pragma unroll
    for (int kb = 0; kb < (BK / 16); ++kb) {
      const int k_off = kb << 4;
      const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sm.s_p[gid][k_off + (t4 << 1)]);
      const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sm.s_p[gid][k_off + 8 + (t4 << 1)]);
#pragma unroll
      for (int dc = 0; dc < 4; ++dc) {
        uint32_t v0, v1, v2, v3;
        hop_ds41_ldmatrix_x4_trans(
            v0, v1, v2, v3,
            kv_base + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_off + vt_k_off_lane),
                                                static_cast<uint32_t>((dc << 5) + vt_d_sub_b)));
        vx::gpu::mma_m16n8k16_f32_f16(acc[dc][0], acc[dc][1], acc[dc][2], acc[dc][3], v0, v1, v2, v3, p0, p1);
      }
    }
    __syncthreads();
    stg = nxt;
  }

  if (lane == 0) {
    sm.s_max[wid] = score_max;
    sm.s_sum[wid] = sum_exp;
  }
  __syncthreads();

  // Stage final [8 heads x 64 d] per warp into reused `sm.s_kv[0][wid]` (4/8 KiB >= 2 KiB!)
  // for 100%-coalesced 128-bit `uint4` (FP16) or `float4` (FP32 part_o) global writes!
  float* stg_o = reinterpret_cast<float*>(sm.s_kv[0][wid]);  // [8][64]
  const int h0_loc = 2 * t4 + 0;
  const int h1_loc = 2 * t4 + 1;
#pragma unroll
  for (int dc = 0; dc < 4; ++dc) {
    const int d0 = dc * 16 + gid;
    stg_o[h0_loc * 64 + d0] = acc[dc][0];
    stg_o[h1_loc * 64 + d0] = acc[dc][1];
    stg_o[h0_loc * 64 + d0 + 8] = acc[dc][2];
    stg_o[h1_loc * 64 + d0 + 8] = acc[dc][3];
  }
  __syncwarp();

  if constexpr (!SPLIT_K) {
    for (int hl = 0; hl < 8; ++hl) {
      const int h_abs = hg * 8 + hl;
      const float se = sm.s_sum[hl];
      const float smx = sm.s_max[hl];
      const float inv = (se > 0.0f) ? (1.0f / (se + expf(__ldg(attn_sink + h_abs) - smx))) : 0.0f;
      if (lane < 8) {
        const float* src = stg_o + hl * 64 + lane * 8;
        const __half2 h0 = __floats2half2_rn(src[0] * inv, src[1] * inv);
        const __half2 h1 = __floats2half2_rn(src[2] * inv, src[3] * inv);
        const __half2 h2 = __floats2half2_rn(src[4] * inv, src[5] * inv);
        const __half2 h3 = __floats2half2_rn(src[6] * inv, src[7] * inv);
        uint4* dst4 = reinterpret_cast<uint4*>(
            out + static_cast<size_t>(m * H + h_abs) * 512ULL + static_cast<size_t>(wid) * 64ULL);
        dst4[lane] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                *reinterpret_cast<const uint32_t*>(&h1),
                                *reinterpret_cast<const uint32_t*>(&h2),
                                *reinterpret_cast<const uint32_t*>(&h3));
      }
    }
  } else {
    const size_t stride = static_cast<size_t>(M) * static_cast<size_t>(H);
    if (lane == 0) {
      const size_t slot_w = static_cast<size_t>(sk) * stride + static_cast<size_t>(m * H + hg * 8 + wid);
      part_max[slot_w] = score_max;
      part_sum[slot_w] = sum_exp;
    }
    for (int hl = 0; hl < 8; ++hl) {
      const size_t slot = static_cast<size_t>(sk) * stride + static_cast<size_t>(m * H + hg * 8 + hl);
      if (lane < 16) {
        const float* src = stg_o + hl * 64 + lane * 4;
        float4* dst4 = reinterpret_cast<float4*>(part_o + slot * 512ULL + static_cast<size_t>(wid) * 64ULL);
        dst4[lane] = make_float4(src[0], src[1], src[2], src[3]);
      }
    }
  }
#else
  (void)q; (void)win_kv; (void)win_len; (void)comp_kv; (void)comp_len;
  (void)attn_sink; (void)topk_idxs; (void)out; (void)part_o; (void)part_max; (void)part_sum;
  (void)M; (void)H; (void)total_topk; (void)SK; (void)scale;
  (void)d_win_len; (void)d_comp_len; (void)d_total_topk;
  (void)d_slot_ids; (void)win_slot_stride; (void)comp_slot_stride; (void)d_comp_lens;
#endif
}

// Supports up to SK = 32 on Hopper (widened from 8!) with optional PDL wait on split-K partial writes.
__global__ void __launch_bounds__(256, 4) k_hop_ds41_csa2_merge_splitk_sm90(
    const float* CX_PDL_RESTRICT part_o,
    const float* CX_PDL_RESTRICT part_max,
    const float* CX_PDL_RESTRICT part_sum,
    const float* __restrict__ attn_sink,
    __half* CX_PDL_RESTRICT out,
    int M, int H, int SK) {
  const int mh = static_cast<int>(blockIdx.x);
  const int h = mh % H;
  const size_t stride = static_cast<size_t>(M) * static_cast<size_t>(H);
  __shared__ float s_w[32];
  __shared__ float s_inv;

  pdl_wait();
  if (threadIdx.x == 0) {
    float gmax = -1e30f;
    for (int sk = 0; sk < SK; ++sk) {
      const size_t slot = static_cast<size_t>(sk) * stride + static_cast<size_t>(mh);
      if (part_sum[slot] > 0.0f) gmax = fmaxf(gmax, part_max[slot]);
    }
    float gsum = (gmax > -1e29f) ? expf(__ldg(attn_sink + h) - gmax) : 0.0f;
    for (int sk = 0; sk < SK; ++sk) {
      const size_t slot = static_cast<size_t>(sk) * stride + static_cast<size_t>(mh);
      if (part_sum[slot] > 0.0f) {
        const float w = expf(part_max[slot] - gmax);
        s_w[sk] = w;
        gsum += part_sum[slot] * w;
      } else {
        s_w[sk] = 0.0f;
      }
    }
    s_inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
  }
  __syncthreads();

  const float inv = s_inv;
  __half* om = out + static_cast<size_t>(mh) * 512ULL;
  const int d0 = static_cast<int>(threadIdx.x);
  const int d1 = d0 + 256;
  float v0 = 0.0f, v1 = 0.0f;
  for (int sk = 0; sk < SK; ++sk) {
    const float w = s_w[sk];
    if (w > 0.0f) {
      const float* po = part_o + (static_cast<size_t>(sk) * stride + static_cast<size_t>(mh)) * 512ULL;
      v0 = fmaf(w, po[d0], v0);
      v1 = fmaf(w, po[d1], v1);
    }
  }
  pdl_launch_dependents();
  om[d0] = __float2half(v0 * inv);
  om[d1] = __float2half(v1 * inv);
}

// =================================================================================================
// 5. P4: Hopper Zero-Atomic Coop4 `M=1` VTQ Unified Decode (GU + Mid Quant + Zero-Atomic Down) + PDL
//    - GU:   4 warps cooperatively split NB=40 per (expert, 8-row tile), signals PDL early!
//    - Down: `dim >> 3` (640) CTAs exclusively own 8 output rows each, accumulate across ALL `n_small`
//            active experts in registers + 128B SMEM, then issue ONE non-atomic `+=` (0 atomics!)
// =================================================================================================
template <int VTYPE>
__device__ __forceinline__ void hop_vtq_m1_gu_tile_coop4(
    const vx::kern::vtq_k::VtqAct128* CX_PDL_RESTRICT x_vtq,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ tok_weights,
    vx::ds41::kern::HotExpertTask tk,
    float* CX_PDL_RESTRICT scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1,
    int m_tile, int wid, int lane,
    float (&s_g)[4][8], float (&s_u)[4][8]) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  if (tk.n_tok <= 0 || m_tile >= (inter_dim >> 3)) return;

  const int NB = dim >> 7;
  const int b_beg = (NB * wid) >> 2;
  const int b_end = (NB * (wid + 1)) >> 2;
  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int row0 = m_tile * 8;
  const uint8_t* wg = tk.slab + static_cast<size_t>(m_tile) * static_cast<size_t>(NB) * TB;
  const uint8_t* wu = tk.slab + sz_w1 + static_cast<size_t>(m_tile) * static_cast<size_t>(NB) * TB;
  const int i0 = __ldg(tok_ids + tk.tok_off);
  const float tw0 = __ldg(tok_weights + tk.tok_off);
  const VtqAct128* a0_base = x_vtq + static_cast<size_t>(i0) * static_cast<size_t>(NB);

  float g0 = 0.0f, u0 = 0.0f;
  if constexpr (VTYPE == kVTQ_T3) {
    if (b_beg < b_end) {
      HopVtqT3Raw cur_g = hop_vtq_t3_load_stream(wg + static_cast<size_t>(b_beg) * TB, lane);
      HopVtqT3Raw cur_u = hop_vtq_t3_load_stream(wu + static_cast<size_t>(b_beg) * TB, lane);
#pragma unroll 1
      for (int b = b_beg; b < b_end; ++b) {
        HopVtqT3Raw nxt_g{}, nxt_u{};
        if (b + 1 < b_end) {
          nxt_g = hop_vtq_t3_load_stream(wg + static_cast<size_t>(b + 1) * TB, lane);
          nxt_u = hop_vtq_t3_load_stream(wu + static_cast<size_t>(b + 1) * TB, lane);
        }
        const VtqAct128* a0 = a0_base + b;
        const int4 p0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]));
        const int4 t0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]) + 1);
        const int sq0 = 128 * static_cast<int>(__ldg(&a0->sum_q[q]));
        const float s0 = 0.5f * __ldg(&a0->scale);

        float dg = 0.0f;
        uint32_t mwg[8];
        hop_vtq_t3_decode_raw(cur_g, rbook, dg, mwg);
        {
          int u = dp4a_u8s8(mwg[0], p0.x, 0), v = dp4a_u8s8(mwg[4], t0.x, 0);
          u = dp4a_u8s8(mwg[1], p0.y, u);     v = dp4a_u8s8(mwg[5], t0.y, v);
          u = dp4a_u8s8(mwg[2], p0.z, u);     v = dp4a_u8s8(mwg[6], t0.z, v);
          u = dp4a_u8s8(mwg[3], p0.w, u);     v = dp4a_u8s8(mwg[7], t0.w, v);
          int sum0 = u + v - sq0;
          sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
          sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
          g0 = fmaf(static_cast<float>(sum0), dg * s0, g0);
        }

        float du = 0.0f;
        uint32_t mwu[8];
        hop_vtq_t3_decode_raw(cur_u, rbook, du, mwu);
        {
          int u = dp4a_u8s8(mwu[0], p0.x, 0), v = dp4a_u8s8(mwu[4], t0.x, 0);
          u = dp4a_u8s8(mwu[1], p0.y, u);     v = dp4a_u8s8(mwu[5], t0.y, v);
          u = dp4a_u8s8(mwu[2], p0.z, u);     v = dp4a_u8s8(mwu[6], t0.z, v);
          u = dp4a_u8s8(mwu[3], p0.w, u);     v = dp4a_u8s8(mwu[7], t0.w, v);
          int sum0 = u + v - sq0;
          sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
          sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
          u0 = fmaf(static_cast<float>(sum0), du * s0, u0);
        }
        cur_g = nxt_g;
        cur_u = nxt_u;
      }
    }
  } else {
#pragma unroll 1
    for (int b = b_beg; b < b_end; ++b) {
      const VtqAct128* a0 = a0_base + b;
      const int4 p0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]));
      const int4 t0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]) + 1);
      const int sq0 = 128 * static_cast<int>(__ldg(&a0->sum_q[q]));
      const float s0 = 0.5f * __ldg(&a0->scale);

      float dg = 0.0f;
      uint32_t mwg[8];
      direct_decode_reg<VTYPE>(wg + static_cast<size_t>(b) * TB, lane, rbook, dg, mwg);
      {
        int u = dp4a_u8s8(mwg[0], p0.x, 0), v = dp4a_u8s8(mwg[4], t0.x, 0);
        u = dp4a_u8s8(mwg[1], p0.y, u);     v = dp4a_u8s8(mwg[5], t0.y, v);
        u = dp4a_u8s8(mwg[2], p0.z, u);     v = dp4a_u8s8(mwg[6], t0.z, v);
        u = dp4a_u8s8(mwg[3], p0.w, u);     v = dp4a_u8s8(mwg[7], t0.w, v);
        int sum0 = u + v - sq0;
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
        g0 = fmaf(static_cast<float>(sum0), dg * s0, g0);
      }

      float du = 0.0f;
      uint32_t mwu[8];
      direct_decode_reg<VTYPE>(wu + static_cast<size_t>(b) * TB, lane, rbook, du, mwu);
      {
        int u = dp4a_u8s8(mwu[0], p0.x, 0), v = dp4a_u8s8(mwu[4], t0.x, 0);
        u = dp4a_u8s8(mwu[1], p0.y, u);     v = dp4a_u8s8(mwu[5], t0.y, v);
        u = dp4a_u8s8(mwu[2], p0.z, u);     v = dp4a_u8s8(mwu[6], t0.z, v);
        u = dp4a_u8s8(mwu[3], p0.w, u);     v = dp4a_u8s8(mwu[7], t0.w, v);
        int sum0 = u + v - sq0;
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
        u0 = fmaf(static_cast<float>(sum0), du * s0, u0);
      }
    }
  }
  if (q == 0) {
    s_g[wid][j] = g0;
    s_u[wid][j] = u0;
  }
  __syncthreads();
  if (wid == 0 && q == 0) {
    const float gtot = (s_g[0][j] + s_g[1][j]) + (s_g[2][j] + s_g[3][j]);
    const float utot = (s_u[0][j] + s_u[1][j]) + (s_u[2][j] + s_u[3][j]);
    scratch_inter[static_cast<size_t>(tk.inter_off) * static_cast<size_t>(inter_dim) + row0 + j] =
        hop_ds41_clamped_swiglu(gtot, utot, limit, tw0);
  }
}

template <int VTYPE0, int VTYPE1>
__global__ void __launch_bounds__(128, 6) k_hop_ds41_vtq_m1_gu_coop4_sm90(
    const vx::kern::vtq_k::VtqAct128* CX_PDL_RESTRICT x_vtq,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ tok_weights,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ task_tiers,
    const int32_t* __restrict__ counts,
    float* CX_PDL_RESTRICT scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1_0, size_t sz_w1_1) {
  __shared__ float s_g[4][8];
  __shared__ float s_u[4][8];

  pdl_wait();
  const int n_small = counts[0];
  if (n_small <= 0) {
    pdl_launch_dependents();
    return;
  }
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tiles_per_exp = inter_dim >> 3;
  const int total_work = n_small * tiles_per_exp;
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int ti = w / tiles_per_exp;
    const int m_tile = w - ti * tiles_per_exp;
    const vx::ds41::kern::HotExpertTask tk = tasks[ti];
    if constexpr (VTYPE0 == VTYPE1) {
      hop_vtq_m1_gu_tile_coop4<VTYPE0>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                       dim, inter_dim, limit, sz_w1_0, m_tile, wid, lane, s_g, s_u);
    } else {
      if (task_tiers[ti] == 0u) {
        hop_vtq_m1_gu_tile_coop4<VTYPE0>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                         dim, inter_dim, limit, sz_w1_0, m_tile, wid, lane, s_g, s_u);
      } else {
        hop_vtq_m1_gu_tile_coop4<VTYPE1>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                         dim, inter_dim, limit, sz_w1_1, m_tile, wid, lane, s_g, s_u);
      }
    }
    __syncthreads();
  }
  pdl_launch_dependents();
}

template <int VTYPE>
__device__ __forceinline__ float hop_vtq_m1_down_accum_expert(
    const vx::kern::vtq_k::VtqAct128* CX_PDL_RESTRICT mid_vtq,
    vx::ds41::kern::HotExpertTask tk,
    size_t off_w2, int m_tile, int NB, int wid, int ti, int lane, int q,
    const vx::kern::vtq_k::DirectRegBook<VTYPE>& rbook) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  if (tk.n_tok <= 0) return 0.0f;

  const uint8_t* w2 = tk.slab + off_w2 + static_cast<size_t>(m_tile) * static_cast<size_t>(NB) * TB;
  const VtqAct128* a0_base = mid_vtq + static_cast<size_t>(tk.inter_off) * static_cast<size_t>(NB);

  // Rotate starting warp offset across experts `(wid + ti) & 3` -> exact 0-division load balance even when NB%4 != 0!
  float acc = 0.0f;
  const int b0 = (wid + ti) & 3;
  if constexpr (VTYPE == kVTQ_T3) {
    if (b0 < NB) {
      HopVtqT3Raw cur = hop_vtq_t3_load_stream(w2 + static_cast<size_t>(b0) * TB, lane);
#pragma unroll 1
      for (int b = b0; b < NB; b += 4) {
        HopVtqT3Raw nxt{};
        if (b + 4 < NB) {
          nxt = hop_vtq_t3_load_stream(w2 + static_cast<size_t>(b + 4) * TB, lane);
        }
        float d = 0.0f;
        uint32_t mw[8];
        hop_vtq_t3_decode_raw(cur, rbook, d, mw);
        const VtqAct128* a0 = a0_base + b;
        const int diff0 = direct_dot(mw, a0, q);
        acc = fmaf(static_cast<float>(diff0), 0.5f * d * __ldg(&a0->scale), acc);
        cur = nxt;
      }
    }
  } else {
#pragma unroll 1
    for (int b = b0; b < NB; b += 4) {
      float d = 0.0f;
      uint32_t mw[8];
      direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b) * TB, lane, rbook, d, mw);
      const VtqAct128* a0 = a0_base + b;
      const int diff0 = direct_dot(mw, a0, q);
      acc = fmaf(static_cast<float>(diff0), 0.5f * d * __ldg(&a0->scale), acc);
    }
  }
  return acc;
}

// Zero-Atomic Coop4 M=1 VTQ Down:
// Grid = (dim >> 3) CTAs (640 CTAs = 4.85 CTAs/SM on 132-SM H100!).
// Each CTA exclusively owns 8 output rows `row0..row0+7` across ALL active experts -> ZERO global atomics!
template <int VTYPE0, int VTYPE1>
__global__ void __launch_bounds__(128, 6) k_hop_ds41_vtq_m1_down_zero_atomic_coop4_sm90(
    const vx::kern::vtq_k::VtqAct128* CX_PDL_RESTRICT mid_vtq,
    const int32_t* __restrict__ tok_ids,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ task_tiers,
    const int32_t* __restrict__ counts,
    float* CX_PDL_RESTRICT y_accum,
    int dim, int inter_dim, size_t off_w2_0, size_t off_w2_1) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;

  const int m_tile = static_cast<int>(blockIdx.x);
  if (m_tile >= (dim >> 3)) return;

  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int NB = inter_dim >> 7;

  DirectRegBook<VTYPE0> rbook0{};
  rbook0.init(lane);
  DirectRegBook<VTYPE1> rbook1{};
  if constexpr (VTYPE0 != VTYPE1) {
    rbook1.init(lane);
  }

  pdl_wait();

  const int n_small = counts[0];
  if (n_small <= 0) {
    pdl_launch_dependents();
    return;
  }

  float acc_tot = 0.0f;
  for (int ti = 0; ti < n_small; ++ti) {
    const vx::ds41::kern::HotExpertTask tk = tasks[ti];
    if constexpr (VTYPE0 == VTYPE1) {
      acc_tot += hop_vtq_m1_down_accum_expert<VTYPE0>(mid_vtq, tk, off_w2_0, m_tile, NB, wid, ti, lane, q, rbook0);
    } else {
      if (task_tiers[ti] == 0u) {
        acc_tot += hop_vtq_m1_down_accum_expert<VTYPE0>(mid_vtq, tk, off_w2_0, m_tile, NB, wid, ti, lane, q, rbook0);
      } else {
        acc_tot += hop_vtq_m1_down_accum_expert<VTYPE1>(mid_vtq, tk, off_w2_1, m_tile, NB, wid, ti, lane, q, rbook1);
      }
    }
  }

  __shared__ float s_y[4][8];
  if (q == 0) s_y[wid][j] = acc_tot;
  __syncthreads();

  pdl_launch_dependents();

  if (wid == 0 && q == 0) {
    const float tot = (s_y[0][j] + s_y[1][j]) + (s_y[2][j] + s_y[3][j]);
    const int tok0 = __ldg(tok_ids + tasks[0].tok_off);
    const size_t y_idx = static_cast<size_t>(tok0) * static_cast<size_t>(dim) + static_cast<size_t>(m_tile * 8 + j);
    y_accum[y_idx] += tot;
  }
}

// =================================================================================================
// 5B. P4B: Hopper Pipelined Coop4 Small-Expert (`nt in {1, 2}`) GU & Down for Multi-Token DSpark
//     - 4 warps cooperatively split NB per (expert, 8-row tile) -> 4x higher SM saturation on H200!
//     - Software-pipelined streaming HBM3e loads (`ld.global.nc.L1::no_allocate.L2::256B`) for VTQ_T3.
// =================================================================================================
template <int VTYPE>
__device__ __forceinline__ void hop_vtq_small_gu_tile_coop4(
    const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ tok_weights,
    vx::ds41::kern::HotExpertTask tk,
    float* __restrict__ scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1,
    int m_tile, int wid, int lane,
    float (&s_g0)[4][8], float (&s_u0)[4][8],
    float (&s_g1)[4][8], float (&s_u1)[4][8]) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  if (tk.n_tok <= 0 || m_tile >= (inter_dim >> 3)) return;
  if (tk.n_tok == 1) {
    hop_vtq_m1_gu_tile_coop4<VTYPE>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                    dim, inter_dim, limit, sz_w1, m_tile, wid, lane, s_g0, s_u0);
    return;
  }
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int NB = dim >> 7;
  const int b_beg = (NB * wid) >> 2;
  const int b_end = (NB * (wid + 1)) >> 2;
  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int row0 = m_tile * 8;
  const uint8_t* wg = tk.slab + static_cast<size_t>(m_tile) * static_cast<size_t>(NB) * TB;
  const uint8_t* wu = tk.slab + sz_w1 + static_cast<size_t>(m_tile) * static_cast<size_t>(NB) * TB;
  const int i0 = __ldg(tok_ids + tk.tok_off);
  const int i1 = __ldg(tok_ids + tk.tok_off + 1);
  const float tw0 = __ldg(tok_weights + tk.tok_off);
  const float tw1 = __ldg(tok_weights + tk.tok_off + 1);
  const VtqAct128* a0_base = x_vtq + static_cast<size_t>(i0) * static_cast<size_t>(NB);
  const VtqAct128* a1_base = x_vtq + static_cast<size_t>(i1) * static_cast<size_t>(NB);

  float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
  auto accum_two = [&](const uint32_t (&mw)[8], float d_sc,
                       const int4& p0, const int4& t0, int sq0, float s0,
                       const int4& p1, const int4& t1, int sq1, float s1,
                       float& acc0, float& acc1) {
    {
      int u = dp4a_u8s8(mw[0], p0.x, 0), v = dp4a_u8s8(mw[4], t0.x, 0);
      u = dp4a_u8s8(mw[1], p0.y, u);     v = dp4a_u8s8(mw[5], t0.y, v);
      u = dp4a_u8s8(mw[2], p0.z, u);     v = dp4a_u8s8(mw[6], t0.z, v);
      u = dp4a_u8s8(mw[3], p0.w, u);     v = dp4a_u8s8(mw[7], t0.w, v);
      int sum0 = u + v - sq0;
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
      acc0 = fmaf(static_cast<float>(sum0), d_sc * s0, acc0);
    }
    {
      int u = dp4a_u8s8(mw[0], p1.x, 0), v = dp4a_u8s8(mw[4], t1.x, 0);
      u = dp4a_u8s8(mw[1], p1.y, u);     v = dp4a_u8s8(mw[5], t1.y, v);
      u = dp4a_u8s8(mw[2], p1.z, u);     v = dp4a_u8s8(mw[6], t1.z, v);
      u = dp4a_u8s8(mw[3], p1.w, u);     v = dp4a_u8s8(mw[7], t1.w, v);
      int sum1 = u + v - sq1;
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 4);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
      acc1 = fmaf(static_cast<float>(sum1), d_sc * s1, acc1);
    }
  };

  if constexpr (VTYPE == kVTQ_T3) {
    if (b_beg < b_end) {
      HopVtqT3Raw cur_g = hop_vtq_t3_load_stream(wg + static_cast<size_t>(b_beg) * TB, lane);
      HopVtqT3Raw cur_u = hop_vtq_t3_load_stream(wu + static_cast<size_t>(b_beg) * TB, lane);
#pragma unroll 1
      for (int b = b_beg; b < b_end; ++b) {
        HopVtqT3Raw nxt_g{}, nxt_u{};
        if (b + 1 < b_end) {
          nxt_g = hop_vtq_t3_load_stream(wg + static_cast<size_t>(b + 1) * TB, lane);
          nxt_u = hop_vtq_t3_load_stream(wu + static_cast<size_t>(b + 1) * TB, lane);
        }
        const VtqAct128* a0 = a0_base + b;
        const VtqAct128* a1 = a1_base + b;
        const int4 p0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]));
        const int4 t0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]) + 1);
        const int sq0 = 128 * static_cast<int>(__ldg(&a0->sum_q[q]));
        const float s0 = 0.5f * __ldg(&a0->scale);
        const int4 p1 = __ldg(reinterpret_cast<const int4*>(a1->qs[q]));
        const int4 t1 = __ldg(reinterpret_cast<const int4*>(a1->qs[q]) + 1);
        const int sq1 = 128 * static_cast<int>(__ldg(&a1->sum_q[q]));
        const float s1 = 0.5f * __ldg(&a1->scale);

        float dg = 0.0f, du = 0.0f;
        uint32_t mwg[8], mwu[8];
        hop_vtq_t3_decode_raw(cur_g, rbook, dg, mwg);
        accum_two(mwg, dg, p0, t0, sq0, s0, p1, t1, sq1, s1, g0, g1);
        hop_vtq_t3_decode_raw(cur_u, rbook, du, mwu);
        accum_two(mwu, du, p0, t0, sq0, s0, p1, t1, sq1, s1, u0, u1);
        cur_g = nxt_g;
        cur_u = nxt_u;
      }
    }
  } else {
#pragma unroll 1
    for (int b = b_beg; b < b_end; ++b) {
      const VtqAct128* a0 = a0_base + b;
      const VtqAct128* a1 = a1_base + b;
      const int4 p0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]));
      const int4 t0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]) + 1);
      const int sq0 = 128 * static_cast<int>(__ldg(&a0->sum_q[q]));
      const float s0 = 0.5f * __ldg(&a0->scale);
      const int4 p1 = __ldg(reinterpret_cast<const int4*>(a1->qs[q]));
      const int4 t1 = __ldg(reinterpret_cast<const int4*>(a1->qs[q]) + 1);
      const int sq1 = 128 * static_cast<int>(__ldg(&a1->sum_q[q]));
      const float s1 = 0.5f * __ldg(&a1->scale);

      float dg = 0.0f, du = 0.0f;
      uint32_t mwg[8], mwu[8];
      direct_decode_reg<VTYPE>(wg + static_cast<size_t>(b) * TB, lane, rbook, dg, mwg);
      accum_two(mwg, dg, p0, t0, sq0, s0, p1, t1, sq1, s1, g0, g1);
      direct_decode_reg<VTYPE>(wu + static_cast<size_t>(b) * TB, lane, rbook, du, mwu);
      accum_two(mwu, du, p0, t0, sq0, s0, p1, t1, sq1, s1, u0, u1);
    }
  }
  if (q == 0) {
    s_g0[wid][j] = g0; s_u0[wid][j] = u0;
    s_g1[wid][j] = g1; s_u1[wid][j] = u1;
  }
  __syncthreads();
  if (wid == 0 && q == 0) {
    const float gt0 = (s_g0[0][j] + s_g0[1][j]) + (s_g0[2][j] + s_g0[3][j]);
    const float ut0 = (s_u0[0][j] + s_u0[1][j]) + (s_u0[2][j] + s_u0[3][j]);
    const float gt1 = (s_g1[0][j] + s_g1[1][j]) + (s_g1[2][j] + s_g1[3][j]);
    const float ut1 = (s_u1[0][j] + s_u1[1][j]) + (s_u1[2][j] + s_u1[3][j]);
    scratch_inter[static_cast<size_t>(tk.inter_off) * static_cast<size_t>(inter_dim) + row0 + j] =
        hop_ds41_clamped_swiglu(gt0, ut0, limit, tw0);
    scratch_inter[static_cast<size_t>(tk.inter_off + 1) * static_cast<size_t>(inter_dim) + row0 + j] =
        hop_ds41_clamped_swiglu(gt1, ut1, limit, tw1);
  }
}

template <int VTYPE0, int VTYPE1>
__global__ void __launch_bounds__(128, 4) k_hop_ds41_vtq_small_gu_coop4_sm90(
    const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ tok_weights,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ task_tiers,
    const int32_t* __restrict__ counts,
    float* __restrict__ scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1_0, size_t sz_w1_1) {
  __shared__ float s_g0[4][8], s_u0[4][8], s_g1[4][8], s_u1[4][8];
  const int n_small = counts[0];
  if (n_small <= 0) return;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tiles_per_exp = inter_dim >> 3;
  const int total_work = n_small * tiles_per_exp;
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int ti = w / tiles_per_exp;
    const int m_tile = w - ti * tiles_per_exp;
    const vx::ds41::kern::HotExpertTask tk = tasks[ti];
    if constexpr (VTYPE0 == VTYPE1) {
      hop_vtq_small_gu_tile_coop4<VTYPE0>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                          dim, inter_dim, limit, sz_w1_0, m_tile, wid, lane, s_g0, s_u0, s_g1, s_u1);
    } else {
      if (task_tiers[ti] == 0u) {
        hop_vtq_small_gu_tile_coop4<VTYPE0>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                            dim, inter_dim, limit, sz_w1_0, m_tile, wid, lane, s_g0, s_u0, s_g1, s_u1);
      } else {
        hop_vtq_small_gu_tile_coop4<VTYPE1>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                            dim, inter_dim, limit, sz_w1_1, m_tile, wid, lane, s_g0, s_u0, s_g1, s_u1);
      }
    }
    __syncthreads();
  }
}

template <int VTYPE, bool DIRECT_STORE>
__device__ __forceinline__ void hop_vtq_small_down_tile_coop4(
    const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
    const int32_t* __restrict__ tok_ids,
    vx::ds41::kern::HotExpertTask tk,
    float* __restrict__ y_accum,
    int dim, int inter_dim, size_t off_w2,
    int m_tile, int wid, int lane,
    float (&s_y0)[4][8], float (&s_y1)[4][8]) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  if (tk.n_tok <= 0 || m_tile >= (dim >> 3)) return;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int NB = inter_dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int row0 = m_tile * 8;
  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  const uint8_t* w2 = tk.slab + off_w2 + static_cast<size_t>(m_tile) * static_cast<size_t>(NB) * TB;
  const VtqAct128* a0_base = mid_vtq + static_cast<size_t>(tk.inter_off) * static_cast<size_t>(NB);
  const VtqAct128* a1_base = (tk.n_tok >= 2) ? (a0_base + NB) : nullptr;

  float y0 = 0.0f, y1 = 0.0f;
  if constexpr (VTYPE == kVTQ_T3) {
    if (wid < NB) {
      HopVtqT3Raw cur = hop_vtq_t3_load_stream(w2 + static_cast<size_t>(wid) * TB, lane);
#pragma unroll 1
      for (int b = wid; b < NB; b += 4) {
        HopVtqT3Raw nxt{};
        if (b + 4 < NB) nxt = hop_vtq_t3_load_stream(w2 + static_cast<size_t>(b + 4) * TB, lane);
        float d = 0.0f;
        uint32_t mw[8];
        hop_vtq_t3_decode_raw(cur, rbook, d, mw);
        const VtqAct128* a0 = a0_base + b;
        y0 = fmaf(static_cast<float>(direct_dot(mw, a0, q)), 0.5f * d * __ldg(&a0->scale), y0);
        if (a1_base != nullptr) {
          const VtqAct128* a1 = a1_base + b;
          y1 = fmaf(static_cast<float>(direct_dot(mw, a1, q)), 0.5f * d * __ldg(&a1->scale), y1);
        }
        cur = nxt;
      }
    }
  } else {
#pragma unroll 1
    for (int b = wid; b < NB; b += 4) {
      float d = 0.0f;
      uint32_t mw[8];
      direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b) * TB, lane, rbook, d, mw);
      const VtqAct128* a0 = a0_base + b;
      y0 = fmaf(static_cast<float>(direct_dot(mw, a0, q)), 0.5f * d * __ldg(&a0->scale), y0);
      if (a1_base != nullptr) {
        const VtqAct128* a1 = a1_base + b;
        y1 = fmaf(static_cast<float>(direct_dot(mw, a1, q)), 0.5f * d * __ldg(&a1->scale), y1);
      }
    }
  }
  if (q == 0) {
    s_y0[wid][j] = y0;
    if (tk.n_tok >= 2) s_y1[wid][j] = y1;
  }
  __syncthreads();
  if (wid == 0 && q == 0) {
    const float tot0 = (s_y0[0][j] + s_y0[1][j]) + (s_y0[2][j] + s_y0[3][j]);
    const int d0 = __ldg(tok_ids + tk.tok_off);
    float* p0 = y_accum + static_cast<size_t>(d0) * static_cast<size_t>(dim) + row0 + j;
    if constexpr (DIRECT_STORE) *p0 = tot0;
    else atomicAdd(p0, tot0);
    if (tk.n_tok >= 2) {
      const float tot1 = (s_y1[0][j] + s_y1[1][j]) + (s_y1[2][j] + s_y1[3][j]);
      const int d1 = __ldg(tok_ids + tk.tok_off + 1);
      float* p1 = y_accum + static_cast<size_t>(d1) * static_cast<size_t>(dim) + row0 + j;
      if constexpr (DIRECT_STORE) *p1 = tot1;
      else atomicAdd(p1, tot1);
    }
  }
}

template <int VTYPE0, int VTYPE1, bool DIRECT_STORE>
__global__ void __launch_bounds__(128, 6) k_hop_ds41_vtq_small_down_coop4_sm90(
    const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
    const int32_t* __restrict__ tok_ids,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ task_tiers,
    const int32_t* __restrict__ counts,
    float* __restrict__ y_accum,
    int dim, int inter_dim, size_t off_w2_0, size_t off_w2_1) {
  __shared__ float s_y0[4][8], s_y1[4][8];
  const int n_small = counts[0];
  if (n_small <= 0) return;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tiles_per_exp = dim >> 3;
  const int total_work = n_small * tiles_per_exp;
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int ti = w / tiles_per_exp;
    const int m_tile = w - ti * tiles_per_exp;
    const vx::ds41::kern::HotExpertTask tk = tasks[ti];
    if constexpr (VTYPE0 == VTYPE1) {
      hop_vtq_small_down_tile_coop4<VTYPE0, DIRECT_STORE>(
          mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_0, m_tile, wid, lane, s_y0, s_y1);
    } else {
      if (task_tiers[ti] == 0u) {
        hop_vtq_small_down_tile_coop4<VTYPE0, DIRECT_STORE>(
            mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_0, m_tile, wid, lane, s_y0, s_y1);
      } else {
        hop_vtq_small_down_tile_coop4<VTYPE1, DIRECT_STORE>(
            mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_1, m_tile, wid, lane, s_y0, s_y1);
      }
    }
    __syncthreads();
  }
}

// =================================================================================================
// 5C. Single-Pass Hopper TF32 Tensor Core (`mma.m16n8k8`, 495 TFLOPS) mHC Mix Projection
//     Tile: BM=16 x BN=24 x BK=32, 6 warps (192 threads: 3 N-tiles x 2 K-splits), 6.8 KiB SMEM!
//     Reads `x` ONCE at HBM3e speed, computes exact FP32 `sq_acc` + TF32 TC matmul in one pass!
// =================================================================================================
template <bool SPLIT_K>
__global__ void __launch_bounds__(192, 6) k_hop_ds41_mhc_mix_proj_tf32_1pass_sm90(
    const __half* __restrict__ x,
    const float* __restrict__ hc_fn,
    float* __restrict__ scratch_f32,
    int M, int D, int n_ktiles, int KS) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int m_base = static_cast<int>(blockIdx.x) * 16;
  if (m_base >= M) return;
  const int m_cnt = min(16, M - m_base);
  const int ks_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int kt_beg = SPLIT_K ? ((n_ktiles * ks_id) / KS) : 0;
  const int kt_end = SPLIT_K ? ((n_ktiles * (ks_id + 1)) / KS) : n_ktiles;

  const int tid = static_cast<int>(threadIdx.x);  // 0..191
  const int wid = tid >> 5;                       // 0..5
  const int lane = tid & 31;
  const int g = lane >> 2;                        // 0..7
  const int t4 = lane & 3;                        // 0..3
  const int wg_n = wid % 3;                       // 0..2 -> rows 0..7, 8..15, 16..23
  const int wg_k = wid / 3;                       // 0..1 -> K-half 0..15, 16..31
  const int hc_dim = 4 * D;

  __shared__ uint32_t s_x[16][33];
  __shared__ uint32_t s_w[24][33];
  __shared__ float s_red[3][16][8];

  const int lx_t = tid >> 2;   // 0..15 for tid < 64
  const int lx_c = tid & 3;    // 0..3 (8 halfs = 1 uint4 per thread -> 32 halfs/row)
  const uint4* x_row = (tid < 64 && lx_t < m_cnt)
                           ? reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base + lx_t) * static_cast<size_t>(hc_dim))
                           : nullptr;
  const int lw_r = tid >> 3;   // 0..23
  const int lw_c = tid & 7;    // 0..7 (4 floats = 1 float4 per thread -> 32 floats/row)
  const float4* w_row = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(lw_r) * static_cast<size_t>(hc_dim));

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float sq_acc = 0.0f;

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    if (tid < 64) {
      if (x_row != nullptr) {
        const uint4 raw = __ldg(x_row + (kt << 2) + lx_c);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        sq_acc = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                 fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq_acc))))))));
        const int c0 = lx_c << 3;
        s_x[lx_t][c0 + 0] = hop_f32_to_tf32(f0.x);
        s_x[lx_t][c0 + 1] = hop_f32_to_tf32(f0.y);
        s_x[lx_t][c0 + 2] = hop_f32_to_tf32(f1.x);
        s_x[lx_t][c0 + 3] = hop_f32_to_tf32(f1.y);
        s_x[lx_t][c0 + 4] = hop_f32_to_tf32(f2.x);
        s_x[lx_t][c0 + 5] = hop_f32_to_tf32(f2.y);
        s_x[lx_t][c0 + 6] = hop_f32_to_tf32(f3.x);
        s_x[lx_t][c0 + 7] = hop_f32_to_tf32(f3.y);
      } else {
        const int c0 = lx_c << 3;
#pragma unroll
        for (int z = 0; z < 8; ++z) s_x[lx_t][c0 + z] = 0u;
      }
    }
    {
      const float4 wf = __ldg(w_row + (kt << 3) + lw_c);
      const int c0 = lw_c << 2;
      s_w[lw_r][c0 + 0] = hop_f32_to_tf32(wf.x);
      s_w[lw_r][c0 + 1] = hop_f32_to_tf32(wf.y);
      s_w[lw_r][c0 + 2] = hop_f32_to_tf32(wf.z);
      s_w[lw_r][c0 + 3] = hop_f32_to_tf32(wf.w);
    }
    __syncthreads();

    const int n_base = wg_n << 3;
    const int k_base = wg_k << 4;
#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
      const int ks = k_base + (ki << 3);
      const uint32_t a0 = s_x[g][ks + t4];
      const uint32_t a1 = s_x[g + 8][ks + t4];
      const uint32_t a2 = s_x[g][ks + t4 + 4];
      const uint32_t a3 = s_x[g + 8][ks + t4 + 4];
      const uint32_t b0 = s_w[n_base + g][ks + t4];
      const uint32_t b1 = s_w[n_base + g][ks + t4 + 4];
      hop_mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }

  if (tid < 64) {
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 2);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 1);
    if (lx_c == 0 && lx_t < m_cnt) {
      float* dst_sq = &scratch_f32[static_cast<size_t>(m_base + lx_t) * 25ULL + 24ULL];
      if constexpr (SPLIT_K) {
        atomicAdd(dst_sq, sq_acc);
      } else {
        *dst_sq = rsqrtf(sq_acc / static_cast<float>(hc_dim) + vx::ds41::Config::kRmsNormEps);
      }
    }
  }

  if (wg_k == 1) {
    s_red[wg_n][g][t4 * 2 + 0] = d0;
    s_red[wg_n][g][t4 * 2 + 1] = d1;
    s_red[wg_n][g + 8][t4 * 2 + 0] = d2;
    s_red[wg_n][g + 8][t4 * 2 + 1] = d3;
  }
  __syncthreads();

  if (wg_k == 0) {
    d0 += s_red[wg_n][g][t4 * 2 + 0];
    d1 += s_red[wg_n][g][t4 * 2 + 1];
    d2 += s_red[wg_n][g + 8][t4 * 2 + 0];
    d3 += s_red[wg_n][g + 8][t4 * 2 + 1];
    const int n_base = wg_n << 3;
    const int c0 = n_base + t4 * 2;
    const int c1 = c0 + 1;
    if (g < m_cnt) {
      float* dst0 = scratch_f32 + static_cast<size_t>(m_base + g) * 25ULL;
      if constexpr (SPLIT_K) {
        atomicAdd(&dst0[c0], d0);
        atomicAdd(&dst0[c1], d1);
      } else {
        dst0[c0] = d0;
        dst0[c1] = d1;
      }
    }
    if (g + 8 < m_cnt) {
      float* dst1 = scratch_f32 + static_cast<size_t>(m_base + g + 8) * 25ULL;
      if constexpr (SPLIT_K) {
        atomicAdd(&dst1[c0], d2);
        atomicAdd(&dst1[c1], d3);
      } else {
        dst1[c0] = d2;
        dst1[c1] = d3;
      }
    }
  }
#else
  (void)x; (void)hc_fn; (void)scratch_f32; (void)M; (void)D; (void)n_ktiles; (void)KS;
#endif
}

// =================================================================================================
// 6. Template Dispatch Helpers
// =================================================================================================
template <int VTYPE>
static bool dispatch_vtq_moe_wgmma_typed(
    const vx::kern::vtq_k::VtqAct128* x_vtq,
    vx::kern::vtq_k::VtqAct128* mid_vtq,
    const int32_t* tok_ids, const float* tok_weights,
    const vx::ds41::kern::HotExpertTask* tasks_opt,
    vx::ds41::kern::HotExpertTask single_task,
    int n_tasks, int max_n_tok, int n_inter,
    float* y_accum, float* scratch_inter,
    int dim, int inter_dim, float swiglu_limit,
    cudaStream_t stream, const int32_t* down_tok_ids) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  const size_t sz_w1 = static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(nb_gu) * TB;
  const size_t off_w2 = 2ULL * sz_w1;
  const int32_t* const dn_ids = (down_tok_ids != nullptr) ? down_tok_ids : tok_ids;
  const bool direct_store = (down_tok_ids != nullptr);

  const int qm_grd = (n_inter * nb_dn + 3) / 4;
  const bool use_pdl = hopper_ds41_pdl_should_enable(stream, max_n_tok);

  auto run_bn = [&]<int BN>() {
    constexpr size_t kSmemBytes = kVtqWgmmaSmemBytes<BN>;
    const int n_chunks = (max_n_tok + BN - 1) / BN;
    const dim3 grd_gu(static_cast<unsigned>((inter_dim + 63) / 64),
                      static_cast<unsigned>(n_tasks),
                      static_cast<unsigned>(n_chunks));
    const dim3 grd_dn(static_cast<unsigned>((dim + 127) / 128),
                      static_cast<unsigned>(n_tasks),
                      static_cast<unsigned>(n_chunks));
    k_hop_ds41_vtq_moe_gu_wgmma_sm90<VTYPE, BN><<<grd_gu, 256, kSmemBytes, stream>>>(
        x_vtq, tok_ids, tok_weights, tasks_opt, single_task, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    (void)launch_kernel_pdl(
        k_hop_ds41_quant_f32_to_vtq_act128_sm90,
        dim3(static_cast<unsigned>(qm_grd)), dim3(128u), 0u, stream, use_pdl,
        scratch_inter, n_inter, nb_dn, mid_vtq);
    if (direct_store) {
      k_hop_ds41_vtq_moe_down_wgmma_sm90<VTYPE, BN, true><<<grd_dn, 256, kSmemBytes, stream>>>(
          mid_vtq, dn_ids, tasks_opt, single_task, y_accum, dim, inter_dim, off_w2);
    } else {
      k_hop_ds41_vtq_moe_down_wgmma_sm90<VTYPE, BN, false><<<grd_dn, 256, kSmemBytes, stream>>>(
          mid_vtq, dn_ids, tasks_opt, single_task, y_accum, dim, inter_dim, off_w2);
    }
  };

  if (max_n_tok <= 32) {
    run_bn.template operator()<32>();
  } else {
    run_bn.template operator()<64>();
  }
  return true;
}

template <int VTYPE0, int VTYPE1>
static bool dispatch_vtq_m1_unified_typed(
    const vx::kern::vtq_k::VtqAct128* x_vtq,
    vx::kern::vtq_k::VtqAct128* mid_vtq,
    const int32_t* tok_ids, const float* tok_weights,
    const vx::ds41::kern::HotExpertTask* tasks_dev,
    const uint8_t* task_tiers_dev,
    const int32_t* moe_counts_dev,
    int total_slots,
    float* y_accum, float* scratch_inter,
    int dim, int inter_dim, float swiglu_limit,
    cudaStream_t stream, int sm_cnt) {
  using namespace vx::quant::vtq;
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  const size_t sz_w1_0 = static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(nb_gu) * Traits<VTYPE0>::kTileBytes;
  const size_t sz_w1_1 = static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(nb_gu) * Traits<VTYPE1>::kTileBytes;
  const size_t off_w2_0 = 2ULL * sz_w1_0;
  const size_t off_w2_1 = 2ULL * sz_w1_1;

  const bool use_pdl = hopper_ds41_pdl_should_enable(stream, /*R=*/1);
  const unsigned g_gu = static_cast<unsigned>(
      std::min(std::max(1056, sm_cnt * 8), std::max(1, total_slots) * (inter_dim >> 3)));
  const unsigned g_qm = static_cast<unsigned>((std::max(1, total_slots) * nb_dn + 3) / 4);
  const unsigned g_dn = static_cast<unsigned>(dim >> 3);

  (void)launch_kernel_pdl(
      k_hop_ds41_vtq_m1_gu_coop4_sm90<VTYPE0, VTYPE1>,
      dim3(g_gu), dim3(128u), 0u, stream, use_pdl,
      x_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev,
      scratch_inter, dim, inter_dim, swiglu_limit, sz_w1_0, sz_w1_1);
  (void)launch_kernel_pdl(
      k_hop_ds41_quant_f32_to_vtq_act128_dev_sm90,
      dim3(g_qm), dim3(128u), 0u, stream, use_pdl,
      scratch_inter, moe_counts_dev + 2, nb_dn, mid_vtq);
  (void)launch_kernel_pdl(
      k_hop_ds41_vtq_m1_down_zero_atomic_coop4_sm90<VTYPE0, VTYPE1>,
      dim3(g_dn), dim3(128u), 0u, stream, use_pdl,
      mid_vtq, tok_ids, tasks_dev, task_tiers_dev, moe_counts_dev,
      y_accum, dim, inter_dim, off_w2_0, off_w2_1);
  return true;
}

static vx::gpu::PerDeviceOnce g_hop_ds41_preload_once;

static void configure_hopper_ds41_smem_once(int dev) {
  if (dev < 0) return;
  const auto info = vx::gpu::query_device_exec_info(dev);
  if (info.cc != 90) return;
  if (!g_hop_ds41_preload_once.needs_init(dev)) return;

  int prev_dev = -1;
  (void)cudaGetDevice(&prev_dev);
  if (prev_dev != dev) {
    if (cudaSetDevice(dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
  }
  auto set_optin = [](auto fn, size_t bytes) {
    if (bytes > 48u * 1024u) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    }
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                               static_cast<int>(cudaSharedmemCarveoutMaxShared));
    cudaFuncAttributes fa{};
    (void)cudaFuncGetAttributes(&fa, fn);
    (void)cudaGetLastError();
  };
  set_optin(k_hop_ds41_csa2_indexer_score_sm90<8>, kCsa2IdxSmemBytes);
  set_optin(k_hop_ds41_csa2_indexer_score_sm90<16>, kCsa2IdxSmemBytes);
  set_optin(k_hop_ds41_csa2_indexer_score_sm90<32>, kCsa2IdxSmemBytes);
  set_optin(k_hop_ds41_csa2_sparse_attn_d512_sm90<32, false>, sizeof(Csa2AttnSmem<32>));
  set_optin(k_hop_ds41_csa2_sparse_attn_d512_sm90<32, true>, sizeof(Csa2AttnSmem<32>));
  set_optin(k_hop_ds41_csa2_sparse_attn_d512_sm90<64, false>, sizeof(Csa2AttnSmem<64>));
  set_optin(k_hop_ds41_csa2_sparse_attn_d512_sm90<64, true>, sizeof(Csa2AttnSmem<64>));
  {
    using namespace vx::quant::vtq;
    auto reg_vtq = [&]<int VT>() {
      set_optin(k_hop_ds41_vtq_moe_gu_wgmma_sm90<VT, 32>, kVtqWgmmaSmemBytes<32>);
      set_optin(k_hop_ds41_vtq_moe_gu_wgmma_sm90<VT, 64>, kVtqWgmmaSmemBytes<64>);
      set_optin(k_hop_ds41_vtq_moe_down_wgmma_sm90<VT, 32, false>, kVtqWgmmaSmemBytes<32>);
      set_optin(k_hop_ds41_vtq_moe_down_wgmma_sm90<VT, 32, true>, kVtqWgmmaSmemBytes<32>);
      set_optin(k_hop_ds41_vtq_moe_down_wgmma_sm90<VT, 64, false>, kVtqWgmmaSmemBytes<64>);
      set_optin(k_hop_ds41_vtq_moe_down_wgmma_sm90<VT, 64, true>, kVtqWgmmaSmemBytes<64>);
    };
    reg_vtq.template operator()<kVTQ_T2>();
    reg_vtq.template operator()<kVTQ_T2P5>();
    reg_vtq.template operator()<kVTQ_T3>();
    reg_vtq.template operator()<kVTQ_T3P5>();
    reg_vtq.template operator()<kVTQ_T4>();
    reg_vtq.template operator()<kVTQ_T5>();
  }
  g_hop_ds41_preload_once.mark_done(dev);
  if (prev_dev >= 0 && prev_dev != dev) {
    (void)cudaSetDevice(prev_dev);
  }
}

}  // namespace

// =================================================================================================
// 7. Public Host APIs
// =================================================================================================
void hopper_ds41_preload_kernels(int dev) {
  if (!read_hopper_ds41_env().master_hopper) return;
  configure_hopper_ds41_smem_once(dev);
}

bool hopper_ds41_is_sm90(int dev, cudaStream_t stream) {
  if (!read_hopper_ds41_env().master_hopper) return false;
  const auto info = vx::gpu::query_device_exec_info(dev, stream);
  return info.cc == 90;
}

bool hopper_ds41_wgmma_moe_active(int dev, cudaStream_t stream) {
  const auto& env = read_hopper_ds41_env();
  if (!env.master_hopper || !env.wgmma_moe) return false;
  const auto info = vx::gpu::query_device_exec_info(dev, stream);
  return info.cc == 90;
}

bool hopper_ds41_force_linear_wgmma() {
  const auto& env = read_hopper_ds41_env();
  return env.master_hopper && env.linear_wgmma && env.force_linear_wgmma;
}

static bool hopper_ds41_try_mhc_mix_proj_impl(const __half* x, const float* hc_fn, float* scratch_f32,
                                              int M, int D, cudaStream_t stream, bool* out_used_splitk,
                                              bool strict_lossless, bool force_for_kcheck) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || (!force_for_kcheck && !env.mhc_tf32)) return false;
  if (M < 64 || D <= 0 || (D & 31) != 0 || !x || !hc_fn || !scratch_f32) return false;
  if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(hc_fn) & 15u) != 0u) {
    return false;
  }
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;

  const int hc_dim = 4 * D;
  const int n_ktiles = hc_dim >> 5;  // BK = 32
  const int n_mtiles = (M + 15) / 16;
  int KS = 1;
  if (n_mtiles < info.sm_count && n_ktiles >= 32) {
    KS = std::min(8, std::min(n_ktiles, (info.sm_count + n_mtiles - 1) / n_mtiles));
  }
  if (KS > 1) {
    cudaMemsetAsync(scratch_f32, 0, static_cast<size_t>(M) * 25ULL * sizeof(float), stream);
    k_hop_ds41_mhc_mix_proj_tf32_1pass_sm90<true><<<dim3(static_cast<unsigned>(n_mtiles), static_cast<unsigned>(KS)), 192, 0, stream>>>(
        x, hc_fn, scratch_f32, M, D, n_ktiles, KS);
    if (out_used_splitk) *out_used_splitk = true;
  } else {
    k_hop_ds41_mhc_mix_proj_tf32_1pass_sm90<false><<<static_cast<unsigned>(n_mtiles), 192, 0, stream>>>(
        x, hc_fn, scratch_f32, M, D, n_ktiles, 1);
    if (out_used_splitk) *out_used_splitk = false;
  }
  return true;
}

bool hopper_ds41_try_mhc_mix_proj(const __half* x, const float* hc_fn, float* scratch_f32,
                                  int M, int D, cudaStream_t stream, bool* out_used_splitk,
                                  bool strict_lossless) {
  return hopper_ds41_try_mhc_mix_proj_impl(
      x, hc_fn, scratch_f32, M, D, stream, out_used_splitk, strict_lossless, /*force_for_kcheck=*/false);
}

HopperDs41L2Guard::HopperDs41L2Guard(cudaStream_t stream, const void* base_ptr, size_t num_bytes, int dev)
    : stream_(stream) {
  const auto& env = read_hopper_ds41_env();
  if (!env.master_hopper || !env.l2_persist || !base_ptr || num_bytes == 0u) return;
  const auto info = vx::gpu::query_device_exec_info(dev, stream);
  if (info.cc != 90) return;
  if (stream_is_capturing(stream)) return;

  // Strictly below H100's 25 MiB half-L2 latency cliff (289.7 -> 505.2 cyc): cap persisting window at 24 MiB!
  constexpr size_t kMaxPersistBytes = 24ull * 1024ull * 1024ull;
  const size_t clamped = std::min(num_bytes, kMaxPersistBytes);
  cudaStreamAttrValue val{};
  val.accessPolicyWindow.base_ptr = const_cast<void*>(base_ptr);
  val.accessPolicyWindow.num_bytes = clamped;
  val.accessPolicyWindow.hitRatio = 1.0f;
  val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  if (cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &val) == cudaSuccess) {
    active_ = true;
  } else {
    (void)cudaGetLastError();
  }
}

HopperDs41L2Guard::~HopperDs41L2Guard() {
  if (!active_) return;
  if (stream_is_capturing(stream_)) return;
  cudaStreamAttrValue val{};
  val.accessPolicyWindow.base_ptr = nullptr;
  val.accessPolicyWindow.num_bytes = 0u;
  val.accessPolicyWindow.hitRatio = 0.0f;
  val.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
  val.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  (void)cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &val);
  (void)cudaGetLastError();
}

bool hopper_ds41_try_linear_q8p(const __half* A, const int8_t* W_i8, const __half* S_f16,
                                __half* C_f16, float* C_f32, int M, int N, int K,
                                cudaStream_t stream, bool strict_lossless) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || !env.linear_wgmma) return false;
  if (M < 32 || N <= 0 || K <= 0 || (K & 63) != 0) return false;
  if (!A || !W_i8 || !S_f16 || ((C_f16 == nullptr) == (C_f32 == nullptr))) return false;
  if ((reinterpret_cast<uintptr_t>(A) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(W_i8) & 15u) != 0u) {
    return false;
  }
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;

  const dim3 grd(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
  if (C_f32 != nullptr) {
    k_hop_ds41_linear_wgmma_sm90<false, true><<<grd, 256, 0, stream>>>(A, W_i8, S_f16, C_f32, M, N, K);
  } else {
    k_hop_ds41_linear_wgmma_sm90<false, false><<<grd, 256, 0, stream>>>(A, W_i8, S_f16, C_f16, M, N, K);
  }
  return true;
}

bool hopper_ds41_try_linear_fp8(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                                __half* C_f16, float* C_f32, int M, int N, int K,
                                cudaStream_t stream, bool strict_lossless) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || !env.linear_wgmma) return false;
  if (M < 32 || N <= 0 || K <= 0 || (K & 63) != 0) return false;
  if (!A || !W_fp8 || !S_e8m0 || ((C_f16 == nullptr) == (C_f32 == nullptr))) return false;
  if ((reinterpret_cast<uintptr_t>(A) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(W_fp8) & 15u) != 0u) {
    return false;
  }
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;

  const dim3 grd(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
  if (C_f32 != nullptr) {
    k_hop_ds41_linear_wgmma_sm90<true, true><<<grd, 256, 0, stream>>>(A, W_fp8, S_e8m0, C_f32, M, N, K);
  } else {
    k_hop_ds41_linear_wgmma_sm90<true, false><<<grd, 256, 0, stream>>>(A, W_fp8, S_e8m0, C_f16, M, N, K);
  }
  return true;
}

bool hopper_ds41_try_vtq_moe_single(const vx::kern::vtq_k::VtqAct128* x_vtq,
                                    vx::kern::vtq_k::VtqAct128* mid_vtq,
                                    const int32_t* tok_ids, const float* tok_weights,
                                    int n_tok, const uint8_t* packed_slab,
                                    vx::ds41::DType expert_dtype,
                                    float* y_accum, float* scratch_inter,
                                    int dim, int inter_dim, float swiglu_limit,
                                    cudaStream_t stream,
                                    const int32_t* down_tok_ids,
                                    bool strict_lossless) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || !env.wgmma_moe) return false;
  // Require nt >= 16 so tiny short-prompt TTFT experts stay on low-M kernels instead of wasting 75% of BM=64 WGMMA.
  if (n_tok < 16 || dim <= 0 || inter_dim <= 0 || (dim & 127) != 0 || (inter_dim & 127) != 0) return false;
  if (!x_vtq || !mid_vtq || !tok_ids || !tok_weights || !packed_slab || !y_accum || !scratch_inter) return false;
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;
  if (!stream_is_capturing(stream)) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) configure_hopper_ds41_smem_once(dev);
  }

  const vx::ds41::kern::HotExpertTask tk{packed_slab, 0, n_tok, 0};
  using namespace vx::quant::vtq;
  switch (expert_dtype) {
    case vx::ds41::DType::VTQ_T2:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T2>(
          x_vtq, mid_vtq, tok_ids, tok_weights, nullptr, tk, 1, n_tok, n_tok,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T25:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T2P5>(
          x_vtq, mid_vtq, tok_ids, tok_weights, nullptr, tk, 1, n_tok, n_tok,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T3:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T3>(
          x_vtq, mid_vtq, tok_ids, tok_weights, nullptr, tk, 1, n_tok, n_tok,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T35:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T3P5>(
          x_vtq, mid_vtq, tok_ids, tok_weights, nullptr, tk, 1, n_tok, n_tok,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T4:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T4>(
          x_vtq, mid_vtq, tok_ids, tok_weights, nullptr, tk, 1, n_tok, n_tok,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T5:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T5>(
          x_vtq, mid_vtq, tok_ids, tok_weights, nullptr, tk, 1, n_tok, n_tok,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    default:
      return false;
  }
}

bool hopper_ds41_try_vtq_moe_batched(const vx::kern::vtq_k::VtqAct128* x_vtq,
                                     vx::kern::vtq_k::VtqAct128* mid_vtq,
                                     const int32_t* tok_ids, const float* tok_weights,
                                     const vx::ds41::kern::HotExpertTask* tasks_dev,
                                     int n_tasks, int max_n_tok, int n_inter,
                                     vx::ds41::DType expert_dtype,
                                     float* y_accum, float* scratch_inter,
                                     int dim, int inter_dim, float swiglu_limit,
                                     cudaStream_t stream,
                                     const int32_t* down_tok_ids,
                                     bool strict_lossless) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || !env.wgmma_moe) return false;
  if (n_tasks <= 0 || max_n_tok < 16 || n_inter <= 0 ||
      dim <= 0 || inter_dim <= 0 || (dim & 127) != 0 || (inter_dim & 127) != 0) {
    return false;
  }
  if (!x_vtq || !mid_vtq || !tok_ids || !tok_weights || !tasks_dev || !y_accum || !scratch_inter) return false;
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;
  if (!stream_is_capturing(stream)) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) configure_hopper_ds41_smem_once(dev);
  }

  const vx::ds41::kern::HotExpertTask dummy{};
  using namespace vx::quant::vtq;
  switch (expert_dtype) {
    case vx::ds41::DType::VTQ_T2:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T2>(
          x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, dummy, n_tasks, max_n_tok, n_inter,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T25:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T2P5>(
          x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, dummy, n_tasks, max_n_tok, n_inter,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T3:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T3>(
          x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, dummy, n_tasks, max_n_tok, n_inter,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T35:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T3P5>(
          x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, dummy, n_tasks, max_n_tok, n_inter,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T4:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T4>(
          x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, dummy, n_tasks, max_n_tok, n_inter,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    case vx::ds41::DType::VTQ_T5:
      return dispatch_vtq_moe_wgmma_typed<kVTQ_T5>(
          x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, dummy, n_tasks, max_n_tok, n_inter,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
    default:
      return false;
  }
}

bool hopper_ds41_try_vtq_moe_unified_m1(const vx::kern::vtq_k::VtqAct128* x_vtq,
                                        vx::kern::vtq_k::VtqAct128* mid_vtq,
                                        const int32_t* tok_ids, const float* tok_weights,
                                        const vx::ds41::kern::HotExpertTask* tasks_dev,
                                        const uint8_t* task_tiers_dev,
                                        const int32_t* moe_counts_dev,
                                        int total_slots,
                                        int vtype0, int vtype1,
                                        float* y_accum, float* scratch_inter,
                                        int dim, int inter_dim, float swiglu_limit,
                                        cudaStream_t stream,
                                        bool strict_lossless) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || !env.decode_v2) return false;
  if (dim <= 0 || inter_dim <= 0 || (dim & 127) != 0 || (inter_dim & 127) != 0) return false;
  if (!x_vtq || !mid_vtq || !tok_ids || !tok_weights || !tasks_dev || !task_tiers_dev || !moe_counts_dev ||
      !y_accum || !scratch_inter) {
    return false;
  }
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;
  const int sm_cnt = std::max(1, info.sm_count);

  using namespace vx::quant::vtq;
  if (vtype0 == vtype1) {
    switch (vtype0) {
      case kVTQ_T2:   return dispatch_vtq_m1_unified_typed<kVTQ_T2, kVTQ_T2>(x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
      case kVTQ_T2P5: return dispatch_vtq_m1_unified_typed<kVTQ_T2P5, kVTQ_T2P5>(x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
      case kVTQ_T3:   return dispatch_vtq_m1_unified_typed<kVTQ_T3, kVTQ_T3>(x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
      case kVTQ_T3P5: return dispatch_vtq_m1_unified_typed<kVTQ_T3P5, kVTQ_T3P5>(x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
      case kVTQ_T4:   return dispatch_vtq_m1_unified_typed<kVTQ_T4, kVTQ_T4>(x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
      case kVTQ_T5:   return dispatch_vtq_m1_unified_typed<kVTQ_T5, kVTQ_T5>(x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
      default: return false;
    }
  }
  if (vtype0 == kVTQ_T3   && vtype1 == kVTQ_T2)   return dispatch_vtq_m1_unified_typed<kVTQ_T3,   kVTQ_T2>  (x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T3)   return dispatch_vtq_m1_unified_typed<kVTQ_T2,   kVTQ_T3>  (x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  if (vtype0 == kVTQ_T4   && vtype1 == kVTQ_T2)   return dispatch_vtq_m1_unified_typed<kVTQ_T4,   kVTQ_T2>  (x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T4)   return dispatch_vtq_m1_unified_typed<kVTQ_T2,   kVTQ_T4>  (x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  if (vtype0 == kVTQ_T4   && vtype1 == kVTQ_T3)   return dispatch_vtq_m1_unified_typed<kVTQ_T4,   kVTQ_T3>  (x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  if (vtype0 == kVTQ_T3   && vtype1 == kVTQ_T4)   return dispatch_vtq_m1_unified_typed<kVTQ_T3,   kVTQ_T4>  (x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  if (vtype0 == kVTQ_T3P5 && vtype1 == kVTQ_T2)   return dispatch_vtq_m1_unified_typed<kVTQ_T3P5, kVTQ_T2>  (x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T3P5) return dispatch_vtq_m1_unified_typed<kVTQ_T2,   kVTQ_T3P5>(x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  if (vtype0 == kVTQ_T2P5 && vtype1 == kVTQ_T2)   return dispatch_vtq_m1_unified_typed<kVTQ_T2P5, kVTQ_T2>  (x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T2P5) return dispatch_vtq_m1_unified_typed<kVTQ_T2,   kVTQ_T2P5>(x_vtq, mid_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev, total_slots, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, sm_cnt);
  return false;
}

bool hopper_ds41_try_vtq_moe_small_gu(const vx::kern::vtq_k::VtqAct128* x_vtq,
                                      const int32_t* tok_ids, const float* tok_weights,
                                      const vx::ds41::kern::HotExpertTask* tasks_dev,
                                      const uint8_t* task_tiers_dev,
                                      const int32_t* moe_counts_dev,
                                      int total_slots,
                                      int vtype0, int vtype1,
                                      float* scratch_inter,
                                      int dim, int inter_dim, float swiglu_limit,
                                      cudaStream_t stream,
                                      bool strict_lossless) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || !env.decode_v2) return false;
  if (dim <= 0 || inter_dim <= 0 || (dim & 127) != 0 || (inter_dim & 127) != 0) return false;
  if (!x_vtq || !tok_ids || !tok_weights || !tasks_dev || !task_tiers_dev || !moe_counts_dev || !scratch_inter) return false;
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;
  const int sm_cnt = std::max(1, info.sm_count);
  const int nb_gu = dim >> 7;
  const unsigned g_gu = static_cast<unsigned>(
      std::min(std::max(1056, sm_cnt * 8), std::max(1, total_slots) * (inter_dim >> 3)));

  using namespace vx::quant::vtq;
  auto launch = [&]<int VT0, int VT1>() -> bool {
    const size_t sz0 = static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(nb_gu) * Traits<VT0>::kTileBytes;
    const size_t sz1 = static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(nb_gu) * Traits<VT1>::kTileBytes;
    k_hop_ds41_vtq_small_gu_coop4_sm90<VT0, VT1><<<g_gu, 128, 0, stream>>>(
        x_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev,
        scratch_inter, dim, inter_dim, swiglu_limit, sz0, sz1);
    return true;
  };
  if (vtype0 == vtype1) {
    switch (vtype0) {
      case kVTQ_T2:   return launch.template operator()<kVTQ_T2, kVTQ_T2>();
      case kVTQ_T2P5: return launch.template operator()<kVTQ_T2P5, kVTQ_T2P5>();
      case kVTQ_T3:   return launch.template operator()<kVTQ_T3, kVTQ_T3>();
      case kVTQ_T3P5: return launch.template operator()<kVTQ_T3P5, kVTQ_T3P5>();
      case kVTQ_T4:   return launch.template operator()<kVTQ_T4, kVTQ_T4>();
      case kVTQ_T5:   return launch.template operator()<kVTQ_T5, kVTQ_T5>();
      default: return false;
    }
  }
  if (vtype0 == kVTQ_T3   && vtype1 == kVTQ_T2)   return launch.template operator()<kVTQ_T3, kVTQ_T2>();
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T3)   return launch.template operator()<kVTQ_T2, kVTQ_T3>();
  if (vtype0 == kVTQ_T4   && vtype1 == kVTQ_T2)   return launch.template operator()<kVTQ_T4, kVTQ_T2>();
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T4)   return launch.template operator()<kVTQ_T2, kVTQ_T4>();
  if (vtype0 == kVTQ_T4   && vtype1 == kVTQ_T3)   return launch.template operator()<kVTQ_T4, kVTQ_T3>();
  if (vtype0 == kVTQ_T3   && vtype1 == kVTQ_T4)   return launch.template operator()<kVTQ_T3, kVTQ_T4>();
  if (vtype0 == kVTQ_T3P5 && vtype1 == kVTQ_T2)   return launch.template operator()<kVTQ_T3P5, kVTQ_T2>();
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T3P5) return launch.template operator()<kVTQ_T2, kVTQ_T3P5>();
  if (vtype0 == kVTQ_T2P5 && vtype1 == kVTQ_T2)   return launch.template operator()<kVTQ_T2P5, kVTQ_T2>();
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T2P5) return launch.template operator()<kVTQ_T2, kVTQ_T2P5>();
  return false;
}

bool hopper_ds41_try_vtq_moe_small_down(const vx::kern::vtq_k::VtqAct128* mid_vtq,
                                        const int32_t* tok_ids,
                                        const vx::ds41::kern::HotExpertTask* tasks_dev,
                                        const uint8_t* task_tiers_dev,
                                        const int32_t* moe_counts_dev,
                                        int total_slots,
                                        int vtype0, int vtype1,
                                        float* y_accum,
                                        int dim, int inter_dim,
                                        bool direct_store,
                                        cudaStream_t stream,
                                        bool strict_lossless) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || !env.decode_v2) return false;
  if (dim <= 0 || inter_dim <= 0 || (dim & 127) != 0 || (inter_dim & 127) != 0) return false;
  if (!mid_vtq || !tok_ids || !tasks_dev || !task_tiers_dev || !moe_counts_dev || !y_accum) return false;
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;
  const int sm_cnt = std::max(1, info.sm_count);
  const int nb_gu = dim >> 7;
  const unsigned g_dn = static_cast<unsigned>(
      std::min(std::max(1056, sm_cnt * 8), std::max(1, total_slots) * (dim >> 3)));

  using namespace vx::quant::vtq;
  auto launch = [&]<int VT0, int VT1>() -> bool {
    const size_t off0 = 2ULL * static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(nb_gu) * Traits<VT0>::kTileBytes;
    const size_t off1 = 2ULL * static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(nb_gu) * Traits<VT1>::kTileBytes;
    if (direct_store) {
      k_hop_ds41_vtq_small_down_coop4_sm90<VT0, VT1, true><<<g_dn, 128, 0, stream>>>(
          mid_vtq, tok_ids, tasks_dev, task_tiers_dev, moe_counts_dev, y_accum, dim, inter_dim, off0, off1);
    } else {
      k_hop_ds41_vtq_small_down_coop4_sm90<VT0, VT1, false><<<g_dn, 128, 0, stream>>>(
          mid_vtq, tok_ids, tasks_dev, task_tiers_dev, moe_counts_dev, y_accum, dim, inter_dim, off0, off1);
    }
    return true;
  };
  if (vtype0 == vtype1) {
    switch (vtype0) {
      case kVTQ_T2:   return launch.template operator()<kVTQ_T2, kVTQ_T2>();
      case kVTQ_T2P5: return launch.template operator()<kVTQ_T2P5, kVTQ_T2P5>();
      case kVTQ_T3:   return launch.template operator()<kVTQ_T3, kVTQ_T3>();
      case kVTQ_T3P5: return launch.template operator()<kVTQ_T3P5, kVTQ_T3P5>();
      case kVTQ_T4:   return launch.template operator()<kVTQ_T4, kVTQ_T4>();
      case kVTQ_T5:   return launch.template operator()<kVTQ_T5, kVTQ_T5>();
      default: return false;
    }
  }
  if (vtype0 == kVTQ_T3   && vtype1 == kVTQ_T2)   return launch.template operator()<kVTQ_T3, kVTQ_T2>();
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T3)   return launch.template operator()<kVTQ_T2, kVTQ_T3>();
  if (vtype0 == kVTQ_T4   && vtype1 == kVTQ_T2)   return launch.template operator()<kVTQ_T4, kVTQ_T2>();
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T4)   return launch.template operator()<kVTQ_T2, kVTQ_T4>();
  if (vtype0 == kVTQ_T4   && vtype1 == kVTQ_T3)   return launch.template operator()<kVTQ_T4, kVTQ_T3>();
  if (vtype0 == kVTQ_T3   && vtype1 == kVTQ_T4)   return launch.template operator()<kVTQ_T3, kVTQ_T4>();
  if (vtype0 == kVTQ_T3P5 && vtype1 == kVTQ_T2)   return launch.template operator()<kVTQ_T3P5, kVTQ_T2>();
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T3P5) return launch.template operator()<kVTQ_T2, kVTQ_T3P5>();
  if (vtype0 == kVTQ_T2P5 && vtype1 == kVTQ_T2)   return launch.template operator()<kVTQ_T2P5, kVTQ_T2>();
  if (vtype0 == kVTQ_T2   && vtype1 == kVTQ_T2P5) return launch.template operator()<kVTQ_T2, kVTQ_T2P5>();
  return false;
}

bool hopper_ds41_try_csa2_indexer_score(const __half* q_idx, const __half* k_cache,
                                        const float* weights, const uint8_t* candidate_mask,
                                        float* scores_out, int seqlen, int start_pos,
                                        int compress_len, int compress_ratio,
                                        int n_local_heads, int head_dim,
                                        cudaStream_t stream, bool strict_lossless) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || !env.csa2) return false;
  if (seqlen < 8 || compress_len <= 0 || compress_ratio <= 0 || head_dim != 128) return false;
  if (n_local_heads != 8 && n_local_heads != 16 && n_local_heads != 32) return false;
  if (!q_idx || !k_cache || !weights || !scores_out) return false;
  if ((reinterpret_cast<uintptr_t>(q_idx) & 15ULL) != 0ULL) return false;
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;

  if (!stream_is_capturing(stream)) {
    configure_hopper_ds41_smem_once(info.device);
  }
  const dim3 grd(static_cast<unsigned>((compress_len + 127) / 128),
                 static_cast<unsigned>((seqlen + 63) / 64));
  if (n_local_heads == 32) {
    k_hop_ds41_csa2_indexer_score_sm90<32><<<grd, 256, kCsa2IdxSmemBytes, stream>>>(
        q_idx, k_cache, weights, candidate_mask, scores_out, seqlen, start_pos, compress_len, compress_ratio);
  } else if (n_local_heads == 16) {
    k_hop_ds41_csa2_indexer_score_sm90<16><<<grd, 256, kCsa2IdxSmemBytes, stream>>>(
        q_idx, k_cache, weights, candidate_mask, scores_out, seqlen, start_pos, compress_len, compress_ratio);
  } else {
    k_hop_ds41_csa2_indexer_score_sm90<8><<<grd, 256, kCsa2IdxSmemBytes, stream>>>(
        q_idx, k_cache, weights, candidate_mask, scores_out, seqlen, start_pos, compress_len, compress_ratio);
  }
  return true;
}

static bool launch_hopper_csa2_sparse_attn_impl(
    const __half* q, const __half* win_kv, const int* d_win_len, int fixed_win_len,
    const __half* comp_kv, const int* d_comp_len, int fixed_comp_len,
    const float* attn_sink, const int32_t* topk_idxs,
    __half* out, float* part_o, float* part_max, float* part_sum,
    int M, int H, const int* d_total_topk, int fixed_total_topk, int SK,
    float softmax_scale, cudaStream_t stream, bool strict_lossless,
    const int32_t* d_slot_ids = nullptr, size_t win_slot_stride = 0,
    size_t comp_slot_stride = 0, const int32_t* d_comp_lens = nullptr) {
  const auto& env = read_hopper_ds41_env();
  if (strict_lossless || !env.master_hopper || !env.csa2) return false;
  if (M <= 0 || H <= 0 || (H & 7) != 0 || SK < 1 || SK > 32) return false;
  if (!q || !win_kv || !attn_sink || !topk_idxs || !out) return false;
  if (SK > 1 && (!part_o || !part_max || !part_sum)) return false;
  const auto info = vx::gpu::query_device_exec_info(-1, stream);
  if (info.cc != 90) return false;

  if (!stream_is_capturing(stream)) {
    configure_hopper_ds41_smem_once(info.device);
  }
  const int hg = H >> 3;
  // BK=64 (~150 KiB) cuts barriers/rescales 2x when SK==1 and total_topk >= 256 (non-dev);
  // BK=32 (~75 KiB -> 3 CTAs/SM in 227 KiB!) saturates SMs for Split-K or short/graph contexts!
  const bool use_bk64 = (SK == 1) && (d_total_topk == nullptr) && (fixed_total_topk >= 256);

  if (SK > 1) {
    const dim3 grd(static_cast<unsigned>(hg), static_cast<unsigned>(M), static_cast<unsigned>(SK));
    k_hop_ds41_csa2_sparse_attn_d512_sm90<32, true><<<grd, 256, sizeof(Csa2AttnSmem<32>), stream>>>(
        q, win_kv, fixed_win_len, comp_kv, fixed_comp_len, attn_sink, topk_idxs, out,
        part_o, part_max, part_sum, M, H, fixed_total_topk, SK, softmax_scale,
        d_win_len, d_comp_len, d_total_topk, d_slot_ids, win_slot_stride, comp_slot_stride, d_comp_lens);
    const bool use_pdl = hopper_ds41_pdl_should_enable(stream, M);
    (void)launch_kernel_pdl(
        k_hop_ds41_csa2_merge_splitk_sm90,
        dim3(static_cast<unsigned>(M * H)), dim3(256u), 0u, stream, use_pdl,
        part_o, part_max, part_sum, attn_sink, out, M, H, SK);
  } else if (use_bk64) {
    const dim3 grd(static_cast<unsigned>(hg), static_cast<unsigned>(M), 1u);
    k_hop_ds41_csa2_sparse_attn_d512_sm90<64, false><<<grd, 256, sizeof(Csa2AttnSmem<64>), stream>>>(
        q, win_kv, fixed_win_len, comp_kv, fixed_comp_len, attn_sink, topk_idxs, out,
        nullptr, nullptr, nullptr, M, H, fixed_total_topk, 1, softmax_scale,
        d_win_len, d_comp_len, d_total_topk, d_slot_ids, win_slot_stride, comp_slot_stride, d_comp_lens);
  } else {
    const dim3 grd(static_cast<unsigned>(hg), static_cast<unsigned>(M), 1u);
    k_hop_ds41_csa2_sparse_attn_d512_sm90<32, false><<<grd, 256, sizeof(Csa2AttnSmem<32>), stream>>>(
        q, win_kv, fixed_win_len, comp_kv, fixed_comp_len, attn_sink, topk_idxs, out,
        nullptr, nullptr, nullptr, M, H, fixed_total_topk, 1, softmax_scale,
        d_win_len, d_comp_len, d_total_topk, d_slot_ids, win_slot_stride, comp_slot_stride, d_comp_lens);
  }
  return true;
}

bool hopper_ds41_try_csa2_sparse_attn_d512(const __half* q, const __half* win_kv, int win_len,
                                           const __half* comp_kv, int comp_len,
                                           const float* attn_sink, const int32_t* topk_idxs,
                                           __half* out, float* part_o, float* part_max, float* part_sum,
                                           int M, int H, int total_topk, int SK, float softmax_scale,
                                           cudaStream_t stream, bool strict_lossless,
                                           const int32_t* d_slot_ids,
                                           size_t win_slot_stride,
                                           size_t comp_slot_stride,
                                           const int32_t* d_comp_lens) {
  if (total_topk <= 0) return false;
  return launch_hopper_csa2_sparse_attn_impl(
      q, win_kv, nullptr, win_len, comp_kv, nullptr, comp_len,
      attn_sink, topk_idxs, out, part_o, part_max, part_sum,
      M, H, nullptr, total_topk, SK, softmax_scale, stream, strict_lossless,
      d_slot_ids, win_slot_stride, comp_slot_stride, d_comp_lens);
}

bool hopper_ds41_try_csa2_sparse_attn_d512_dev(const __half* q, const __half* win_kv,
                                               const int* d_win_len, int fixed_win_len,
                                               const __half* comp_kv, const int* d_comp_len, int fixed_comp_len,
                                               const float* attn_sink, const int32_t* topk_idxs,
                                               __half* out, float* part_o, float* part_max, float* part_sum,
                                               int M, int H, const int* d_total_topk, int SK,
                                               float softmax_scale, cudaStream_t stream,
                                               bool strict_lossless) {
  return launch_hopper_csa2_sparse_attn_impl(
      q, win_kv, d_win_len, fixed_win_len, comp_kv, d_comp_len, fixed_comp_len,
      attn_sink, topk_idxs, out, part_o, part_max, part_sum,
      M, H, d_total_topk, 0, SK, softmax_scale, stream, strict_lossless);
}

// =================================================================================================
// 8. Synthetic Parity Suite (`run_hopper_ds41_sm90_kcheck`) — Verifies ALL Hopper DS4.1 Kernels
// =================================================================================================
namespace {

static uint32_t kcheck_xorshift32(uint32_t& st) {
  st ^= st << 13;
  st ^= st >> 17;
  st ^= st << 5;
  return st;
}

static float kcheck_rand_unit(uint32_t& st) {
  return (static_cast<float>(kcheck_xorshift32(st) & 0xFFFFu) / 32767.5f) - 1.0f;
}

static double kcheck_rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

static float kcheck_e4m3_to_f32_host(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 0xF;
  const int mant = b & 0x7;
  float val = 0.0f;
  if (exp == 0) {
    val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
  } else if (exp == 15 && mant == 7) {
    val = 0.0f;
  } else {
    val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
  }
  return sign ? -val : val;
}

static float kcheck_ue8m0_to_f32_host(uint8_t e) {
  if (e == 0u) return std::ldexp(1.0f, -127);
  uint32_t bits = static_cast<uint32_t>(e) << 23;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

// Helper GPU kernel to dump decoded signed int8 [M_rows, NB*128] + scales [M_rows, NB] from a VTQ QP matrix
// so host FP64 reference evaluates the exact same bit-for-bit decoded VTQ tensor!
template <int VTYPE>
__global__ void k_hop_kcheck_dump_vtq_qp(const uint8_t* __restrict__ w_qp,
                                         int8_t* __restrict__ out_s8,
                                         float* __restrict__ out_sc,
                                         int n_rows, int nb_128) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int warp_g = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total_tiles = (n_rows >> 3) * nb_128;
  if (warp_g >= total_tiles) return;

  const int mt = warp_g / nb_128;
  const int b = warp_g - mt * nb_128;
  const int j = lane_row(lane);
  const int q = lane_quadpair(lane);
  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  float d_cur = 0.0f;
  uint32_t mw[8];
  direct_decode_reg<VTYPE>(w_qp + static_cast<size_t>(warp_g) * TB, lane, rbook, d_cur, mw);
  const int r = mt * 8 + j;
  if (q == 0) out_sc[static_cast<size_t>(r) * static_cast<size_t>(nb_128) + b] = d_cur * 0.5f;
  uint32_t* dst = reinterpret_cast<uint32_t*>(
      out_s8 + (static_cast<size_t>(r) * static_cast<size_t>(nb_128) + static_cast<size_t>(b)) * 128ULL +
      static_cast<size_t>(q) * 32ULL);
#pragma unroll
  for (int z = 0; z < 8; ++z) dst[z] = mw[z] ^ 0x80808080u;
}

__global__ void k_hop_kcheck_quant_f16_to_vtq(const __half* __restrict__ src, int n_rows, int nb_128,
                                              vx::kern::vtq_k::VtqAct128* __restrict__ dst) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_blk = static_cast<int>(blockIdx.x) * 4 + wid;
  if (g_blk >= n_rows * nb_128) return;
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src) + static_cast<size_t>(g_blk) * 32 + lane);
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  vx::kern::vtq_k::quant_vtq_act128_in_reg(f01.x, f01.y, f23.x, f23.y, lane, dst + g_blk);
}

template <int VTYPE>
static int kcheck_vtq_tier(int nt, bool direct_store, cudaStream_t stream, uint32_t& rng) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  constexpr int dim = 256;
  constexpr int inter_dim = 128;
  constexpr int nb_gu = dim >> 7;
  constexpr int nb_dn = inter_dim >> 7;
  constexpr float swiglu_lim = 7.0f;

  const size_t sz_w1 = static_cast<size_t>(inter_dim >> 3) * nb_gu * TB;
  const size_t sz_w2 = static_cast<size_t>(dim >> 3) * nb_dn * TB;
  const size_t slab_bytes = 2 * sz_w1 + sz_w2;

  std::vector<uint8_t> h_slab(slab_bytes);
  for (size_t i = 0; i < slab_bytes; ++i) h_slab[i] = static_cast<uint8_t>(kcheck_xorshift32(rng) & 0xFFu);
  // Set clean small positive FP16 scales in every super-tile header (first 16 bytes = 8 FP16 scales).
  auto init_scales = [&](size_t off, int n_tiles) {
    for (int t = 0; t < n_tiles; ++t) {
      __half* sc = reinterpret_cast<__half*>(h_slab.data() + off + static_cast<size_t>(t) * TB);
      for (int r = 0; r < 8; ++r) {
        sc[r] = __float2half(0.01f + 0.02f * std::fabs(kcheck_rand_unit(rng)));
      }
    }
  };
  init_scales(0, (inter_dim >> 3) * nb_gu);
  init_scales(sz_w1, (inter_dim >> 3) * nb_gu);
  init_scales(2 * sz_w1, (dim >> 3) * nb_dn);

  std::vector<__half> h_x(static_cast<size_t>(nt) * dim);
  for (auto& v : h_x) v = __float2half(kcheck_rand_unit(rng));
  std::vector<int32_t> h_tids(nt);
  std::vector<float> h_twts(nt);
  for (int i = 0; i < nt; ++i) {
    h_tids[i] = i;
    h_twts[i] = 0.25f + 0.5f * std::fabs(kcheck_rand_unit(rng));
  }

  uint8_t* d_slab = nullptr;
  __half* d_x = nullptr;
  VtqAct128* d_x_vtq = nullptr;
  VtqAct128* d_mid_vtq = nullptr;
  int32_t* d_tids = nullptr;
  float* d_twts = nullptr;
  float* d_inter = nullptr;
  float* d_y = nullptr;
  int8_t* d_w_s8 = nullptr;
  float* d_w_sc = nullptr;

  auto cleanup = [&]() {
    if (d_slab) cudaFree(d_slab);
    if (d_x) cudaFree(d_x);
    if (d_x_vtq) cudaFree(d_x_vtq);
    if (d_mid_vtq) cudaFree(d_mid_vtq);
    if (d_tids) cudaFree(d_tids);
    if (d_twts) cudaFree(d_twts);
    if (d_inter) cudaFree(d_inter);
    if (d_y) cudaFree(d_y);
    if (d_w_s8) cudaFree(d_w_s8);
    if (d_w_sc) cudaFree(d_w_sc);
  };

  const size_t max_w_elems = std::max<size_t>(static_cast<size_t>(inter_dim) * dim, static_cast<size_t>(dim) * inter_dim);
  const size_t max_w_sc = std::max<size_t>(static_cast<size_t>(inter_dim) * nb_gu, static_cast<size_t>(dim) * nb_dn);
  if (cudaMalloc(&d_slab, slab_bytes) != cudaSuccess ||
      cudaMalloc(&d_x, h_x.size() * sizeof(__half)) != cudaSuccess ||
      cudaMalloc(&d_x_vtq, static_cast<size_t>(nt) * nb_gu * sizeof(VtqAct128)) != cudaSuccess ||
      cudaMalloc(&d_mid_vtq, static_cast<size_t>(nt) * nb_dn * sizeof(VtqAct128)) != cudaSuccess ||
      cudaMalloc(&d_tids, nt * sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&d_twts, nt * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_inter, static_cast<size_t>(nt) * inter_dim * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_y, static_cast<size_t>(nt) * dim * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_w_s8, max_w_elems) != cudaSuccess ||
      cudaMalloc(&d_w_sc, max_w_sc * sizeof(float)) != cudaSuccess) {
    cleanup();
    return 1;
  }

  cudaMemcpy(d_slab, h_slab.data(), slab_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_tids, h_tids.data(), nt * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_twts, h_twts.data(), nt * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemset(d_y, 0, static_cast<size_t>(nt) * dim * sizeof(float));

  k_hop_kcheck_quant_f16_to_vtq<<<(nt * nb_gu + 3) / 4, 128, 0, stream>>>(d_x, nt, nb_gu, d_x_vtq);

  vx::ds41::DType dt = vx::ds41::DType::VTQ_T3;
  if constexpr (VTYPE == kVTQ_T2) dt = vx::ds41::DType::VTQ_T2;
  else if constexpr (VTYPE == kVTQ_T2P5) dt = vx::ds41::DType::VTQ_T25;
  else if constexpr (VTYPE == kVTQ_T3) dt = vx::ds41::DType::VTQ_T3;
  else if constexpr (VTYPE == kVTQ_T3P5) dt = vx::ds41::DType::VTQ_T35;
  else if constexpr (VTYPE == kVTQ_T4) dt = vx::ds41::DType::VTQ_T4;
  else dt = vx::ds41::DType::VTQ_T5;

  const bool ok = hopper_ds41_try_vtq_moe_single(
      d_x_vtq, d_mid_vtq, d_tids, d_twts, nt, d_slab, dt, d_y, d_inter,
      dim, inter_dim, swiglu_lim, stream, direct_store ? d_tids : nullptr, /*strict_lossless=*/false);
  cudaStreamSynchronize(stream);
  if (!ok || cudaGetLastError() != cudaSuccess) {
    cleanup();
    return 1;
  }

  // Pull GPU outputs and VtqAct128 inputs + decoded W1/W3/W2 to compute exact FP64 reference.
  std::vector<float> h_y(static_cast<size_t>(nt) * dim);
  std::vector<VtqAct128> h_x_vtq(static_cast<size_t>(nt) * nb_gu);
  std::vector<VtqAct128> h_mid_vtq(static_cast<size_t>(nt) * nb_dn);
  cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_x_vtq.data(), d_x_vtq, h_x_vtq.size() * sizeof(VtqAct128), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_mid_vtq.data(), d_mid_vtq, h_mid_vtq.size() * sizeof(VtqAct128), cudaMemcpyDeviceToHost);

  auto dump_mat = [&](size_t off, int rows, int nb, std::vector<int8_t>& s8, std::vector<float>& sc) {
    s8.resize(static_cast<size_t>(rows) * nb * 128);
    sc.resize(static_cast<size_t>(rows) * nb);
    const int n_tiles = (rows >> 3) * nb;
    k_hop_kcheck_dump_vtq_qp<VTYPE><<<(n_tiles + 3) / 4, 128, 0, stream>>>(d_slab + off, d_w_s8, d_w_sc, rows, nb);
    cudaStreamSynchronize(stream);
    cudaMemcpy(s8.data(), d_w_s8, s8.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(sc.data(), d_w_sc, sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
  };
  std::vector<int8_t> w1_s8, w3_s8, w2_s8;
  std::vector<float> w1_sc, w3_sc, w2_sc;
  dump_mat(0, inter_dim, nb_gu, w1_s8, w1_sc);
  dump_mat(sz_w1, inter_dim, nb_gu, w3_s8, w3_sc);
  dump_mat(2 * sz_w1, dim, nb_dn, w2_s8, w2_sc);

  // Verify GU (scratch_inter) + Down (y_accum) against exact FP64 dot products.
  std::vector<float> h_inter(static_cast<size_t>(nt) * inter_dim);
  cudaMemcpy(h_inter.data(), d_inter, h_inter.size() * sizeof(float), cudaMemcpyDeviceToHost);

  std::vector<double> ref_inter(static_cast<size_t>(nt) * inter_dim, 0.0);
  for (int t = 0; t < nt; ++t) {
    for (int r = 0; r < inter_dim; ++r) {
      double g_acc = 0.0, u_acc = 0.0;
      for (int b = 0; b < nb_gu; ++b) {
        const VtqAct128& a = h_x_vtq[static_cast<size_t>(t) * nb_gu + b];
        const int8_t* x8 = reinterpret_cast<const int8_t*>(a.qs[0]);
        const int8_t* wg = w1_s8.data() + (static_cast<size_t>(r) * nb_gu + b) * 128;
        const int8_t* wu = w3_s8.data() + (static_cast<size_t>(r) * nb_gu + b) * 128;
        int32_t dg = 0, du = 0;
        for (int k = 0; k < 128; ++k) {
          dg += static_cast<int32_t>(wg[k]) * static_cast<int32_t>(x8[k]);
          du += static_cast<int32_t>(wu[k]) * static_cast<int32_t>(x8[k]);
        }
        g_acc += static_cast<double>(dg) * static_cast<double>(w1_sc[static_cast<size_t>(r) * nb_gu + b]) * a.scale;
        u_acc += static_cast<double>(du) * static_cast<double>(w3_sc[static_cast<size_t>(r) * nb_gu + b]) * a.scale;
      }
      double gc = std::min(g_acc, static_cast<double>(swiglu_lim));
      double uc = std::max(-static_cast<double>(swiglu_lim), std::min(static_cast<double>(swiglu_lim), u_acc));
      ref_inter[static_cast<size_t>(t) * inter_dim + r] = (gc / (1.0 + std::exp(-gc))) * uc * h_twts[t];
    }
  }
  const double rel_gu = kcheck_rel_l2(h_inter, ref_inter);

  std::vector<double> ref_y(static_cast<size_t>(nt) * dim, 0.0);
  for (int t = 0; t < nt; ++t) {
    for (int r = 0; r < dim; ++r) {
      double acc = 0.0;
      for (int b = 0; b < nb_dn; ++b) {
        const VtqAct128& a = h_mid_vtq[static_cast<size_t>(t) * nb_dn + b];
        const int8_t* x8 = reinterpret_cast<const int8_t*>(a.qs[0]);
        const int8_t* w2 = w2_s8.data() + (static_cast<size_t>(r) * nb_dn + b) * 128;
        int32_t dot = 0;
        for (int k = 0; k < 128; ++k) dot += static_cast<int32_t>(w2[k]) * static_cast<int32_t>(x8[k]);
        acc += static_cast<double>(dot) * static_cast<double>(w2_sc[static_cast<size_t>(r) * nb_dn + b]) * a.scale;
      }
      ref_y[static_cast<size_t>(t) * dim + r] = acc;
    }
  }
  const double rel_dn = kcheck_rel_l2(h_y, ref_y);

  cleanup();
  if (!(rel_gu <= 1e-3 && rel_dn <= 1e-3)) {
    std::fprintf(stderr, "[hopper_ds41_kcheck] FAIL VTQ_T=%d nt=%d direct=%d rel_gu=%.3e rel_dn=%.3e\n",
                 VTYPE, nt, direct_store ? 1 : 0, rel_gu, rel_dn);
    return 1;
  }
  return 0;
}

}  // namespace

int run_hopper_ds41_sm90_kcheck(int dev) {
  const auto info = vx::gpu::query_device_exec_info(dev);
  if (info.cc != 90) {
    std::fprintf(stderr, "[hopper_ds41_kcheck] Skipping sm_90a parity check on cc=%d\n", info.cc);
    return 0;
  }
  if (cudaSetDevice(dev) != cudaSuccess) return 1;
  hopper_ds41_preload_kernels(dev);

  cudaStream_t stream = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess) return 1;
  uint32_t rng = 0xD54190A1u;
  int fails = 0;

  // ---- Test 1: Q8P Dense Linear WGMMA (FP16 & FP32 out, non-multiple M=48 & N=192) ----
  {
    constexpr int M = 48, N = 192, K = 256;
    constexpr int kb = K >> 5;
    std::vector<__half> h_A(M * K);
    std::vector<int8_t> h_W(N * K);
    std::vector<__half> h_S(N * kb);
    for (auto& v : h_A) v = __float2half(kcheck_rand_unit(rng));
    for (auto& v : h_W) v = static_cast<int8_t>((static_cast<int>(kcheck_xorshift32(rng) % 255u)) - 127);
    for (auto& v : h_S) v = __float2half(0.01f + 0.03f * std::fabs(kcheck_rand_unit(rng)));

    std::vector<double> ref(M * N, 0.0);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<double>(__half2float(h_A[m * K + k])) *
                 static_cast<double>(h_W[n * K + k]) *
                 static_cast<double>(__half2float(h_S[n * kb + (k >> 5)]));
        }
        ref[m * N + n] = acc;
      }
    }

    __half *d_A = nullptr, *d_S = nullptr, *d_C16 = nullptr;
    int8_t* d_W = nullptr;
    float* d_C32 = nullptr;
    cudaMalloc(&d_A, h_A.size() * sizeof(__half));
    cudaMalloc(&d_W, h_W.size());
    cudaMalloc(&d_S, h_S.size() * sizeof(__half));
    cudaMalloc(&d_C16, M * N * sizeof(__half));
    cudaMalloc(&d_C32, M * N * sizeof(float));
    cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(__half), cudaMemcpyHostToDevice);

    const bool ok16 = hopper_ds41_try_linear_q8p(d_A, d_W, d_S, d_C16, nullptr, M, N, K, stream);
    const bool ok32 = hopper_ds41_try_linear_q8p(d_A, d_W, d_S, nullptr, d_C32, M, N, K, stream);
    cudaStreamSynchronize(stream);

    std::vector<__half> h_C16(M * N);
    std::vector<float> h_C32(M * N), h_C16_f(M * N);
    cudaMemcpy(h_C16.data(), d_C16, h_C16.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_C32.data(), d_C32, h_C32.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < M * N; ++i) h_C16_f[i] = __half2float(h_C16[i]);

    const double r16 = kcheck_rel_l2(h_C16_f, ref);
    const double r32 = kcheck_rel_l2(h_C32, ref);
    if (!ok16 || !ok32 || cudaGetLastError() != cudaSuccess || !(r16 <= 1e-3 && r32 <= 1e-3)) {
      std::fprintf(stderr, "[hopper_ds41_kcheck] FAIL linear_q8p r16=%.3e r32=%.3e\n", r16, r32);
      ++fails;
    }
    cudaFree(d_A); cudaFree(d_W); cudaFree(d_S); cudaFree(d_C16); cudaFree(d_C32);
  }

  // ---- Test 2: FP8 E4M3 + UE8M0 Dense Linear WGMMA (FP16 & FP32 out) ----
  {
    constexpr int M = 64, N = 256, K = 256;
    constexpr int kb = K >> 5;
    std::vector<__half> h_A(M * K);
    std::vector<uint8_t> h_W(N * K);
    std::vector<uint8_t> h_S((N >> 5) * kb);
    for (auto& v : h_A) v = __float2half(kcheck_rand_unit(rng));
    for (auto& v : h_W) {
      uint8_t b = static_cast<uint8_t>(kcheck_xorshift32(rng) & 0xFFu);
      if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;  // avoid E4M3 NaN
      v = b;
    }
    for (auto& v : h_S) v = static_cast<uint8_t>(120u + (kcheck_xorshift32(rng) % 10u));

    std::vector<double> ref(M * N, 0.0);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          const float wv = kcheck_e4m3_to_f32_host(h_W[n * K + k]) *
                           kcheck_ue8m0_to_f32_host(h_S[(n >> 5) * kb + (k >> 5)]);
          acc += static_cast<double>(__half2float(h_A[m * K + k])) * static_cast<double>(wv);
        }
        ref[m * N + n] = acc;
      }
    }

    __half *d_A = nullptr, *d_C16 = nullptr;
    uint8_t *d_W = nullptr, *d_S = nullptr;
    float* d_C32 = nullptr;
    cudaMalloc(&d_A, h_A.size() * sizeof(__half));
    cudaMalloc(&d_W, h_W.size());
    cudaMalloc(&d_S, h_S.size());
    cudaMalloc(&d_C16, M * N * sizeof(__half));
    cudaMalloc(&d_C32, M * N * sizeof(float));
    cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_S, h_S.data(), h_S.size(), cudaMemcpyHostToDevice);

    const bool ok16 = hopper_ds41_try_linear_fp8(d_A, d_W, d_S, d_C16, nullptr, M, N, K, stream);
    const bool ok32 = hopper_ds41_try_linear_fp8(d_A, d_W, d_S, nullptr, d_C32, M, N, K, stream);
    cudaStreamSynchronize(stream);

    std::vector<__half> h_C16(M * N);
    std::vector<float> h_C32(M * N), h_C16_f(M * N);
    cudaMemcpy(h_C16.data(), d_C16, h_C16.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_C32.data(), d_C32, h_C32.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < M * N; ++i) h_C16_f[i] = __half2float(h_C16[i]);

    const double r16 = kcheck_rel_l2(h_C16_f, ref);
    const double r32 = kcheck_rel_l2(h_C32, ref);
    if (!ok16 || !ok32 || cudaGetLastError() != cudaSuccess || !(r16 <= 1e-3 && r32 <= 1e-3)) {
      std::fprintf(stderr, "[hopper_ds41_kcheck] FAIL linear_fp8 r16=%.3e r32=%.3e\n", r16, r32);
      ++fails;
    }
    cudaFree(d_A); cudaFree(d_W); cudaFree(d_S); cudaFree(d_C16); cudaFree(d_C32);
  }

  // ---- Test 3: All 6 VTQ Tiers (VTQ_T2..T5) 2-WG INT8 WGMMA GU + Down (BN=32 & BN=64, atomic & direct) ----
  {
    using namespace vx::quant::vtq;
    fails += kcheck_vtq_tier<kVTQ_T2>(16, false, stream, rng);
    fails += kcheck_vtq_tier<kVTQ_T2P5>(16, false, stream, rng);
    fails += kcheck_vtq_tier<kVTQ_T3>(16, false, stream, rng);
    fails += kcheck_vtq_tier<kVTQ_T3>(48, true, stream, rng);
    fails += kcheck_vtq_tier<kVTQ_T3P5>(16, false, stream, rng);
    fails += kcheck_vtq_tier<kVTQ_T4>(48, false, stream, rng);
    fails += kcheck_vtq_tier<kVTQ_T5>(16, true, stream, rng);
  }

  // ---- Test 4: CSA2 D=128 Indexer WGMMA (NH=32 with & without candidate_mask) ----
  {
    constexpr int seqlen = 64, start_pos = 128, comp_len = 256, comp_ratio = 2, NH = 32, D = 128;
    std::vector<__half> h_q(seqlen * NH * D), h_k(comp_len * D);
    std::vector<float> h_w(seqlen * NH);
    std::vector<uint8_t> h_cm(seqlen * comp_len);
    for (auto& v : h_q) v = __float2half(kcheck_rand_unit(rng));
    for (auto& v : h_k) v = __float2half(kcheck_rand_unit(rng));
    for (auto& v : h_w) v = kcheck_rand_unit(rng);
    for (auto& v : h_cm) v = static_cast<uint8_t>((kcheck_xorshift32(rng) & 3u) != 0u ? 1u : 0u);

    __half *d_q = nullptr, *d_k = nullptr;
    float *d_w = nullptr, *d_out = nullptr;
    uint8_t* d_cm = nullptr;
    cudaMalloc(&d_q, h_q.size() * sizeof(__half));
    cudaMalloc(&d_k, h_k.size() * sizeof(__half));
    cudaMalloc(&d_w, h_w.size() * sizeof(float));
    cudaMalloc(&d_cm, h_cm.size());
    cudaMalloc(&d_out, seqlen * comp_len * sizeof(float));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cm, h_cm.data(), h_cm.size(), cudaMemcpyHostToDevice);

    const double idx_scale = (1.0 / std::sqrt(128.0)) *
                             (1.0 / std::sqrt(static_cast<double>(vx::ds41::Config::kIndexNumHeads)));
    for (int use_cm = 0; use_cm < 2; ++use_cm) {
      const bool ok = hopper_ds41_try_csa2_indexer_score(
          d_q, d_k, d_w, use_cm ? d_cm : nullptr, d_out,
          seqlen, start_pos, comp_len, comp_ratio, NH, D, stream);
      cudaStreamSynchronize(stream);
      std::vector<float> h_out(seqlen * comp_len);
      cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

      std::vector<float> got_v;
      std::vector<double> ref_v;
      int mask_err = 0;
      for (int m = 0; m < seqlen; ++m) {
        const int vis = (start_pos + m + 1) / comp_ratio;
        for (int t = 0; t < comp_len; ++t) {
          const bool allowed = (t < vis) && (!use_cm || h_cm[m * comp_len + t] != 0);
          const float gval = h_out[m * comp_len + t];
          if (!allowed) {
            if (!(std::isinf(gval) && gval < 0.0f)) ++mask_err;
            continue;
          }
          double sum = 0.0;
          for (int h = 0; h < NH; ++h) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
              dot += static_cast<double>(__half2float(h_q[(m * NH + h) * D + d])) *
                     static_cast<double>(__half2float(h_k[t * D + d]));
            }
            if (dot > 0.0) sum += dot * static_cast<double>(h_w[m * NH + h]) * idx_scale;
          }
          got_v.push_back(gval);
          ref_v.push_back(sum);
        }
      }
      const double rel = kcheck_rel_l2(got_v, ref_v);
      if (!ok || cudaGetLastError() != cudaSuccess || mask_err > 0 || !(rel <= 1e-3)) {
        std::fprintf(stderr, "[hopper_ds41_kcheck] FAIL csa2_indexer cm=%d mask_err=%d rel=%.3e\n",
                     use_cm, mask_err, rel);
        ++fails;
      }
    }
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_w); cudaFree(d_cm); cudaFree(d_out);
  }

  // ---- Test 5: CSA2 D=512 Sparse Attention (BK=64 SK=1, BK=32 SK=1, SK=8, SK=32) ----
  {
    constexpr int M = 2, H = 16, D = 512, win_len = 160, comp_len = 256, total_topk = 320;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<__half> h_q(M * H * D), h_win(win_len * D), h_comp(comp_len * D);
    std::vector<float> h_sink(H);
    std::vector<int32_t> h_idxs(M * total_topk);
    for (auto& v : h_q) v = __float2half(0.5f * kcheck_rand_unit(rng));
    for (auto& v : h_win) v = __float2half(0.5f * kcheck_rand_unit(rng));
    for (auto& v : h_comp) v = __float2half(0.5f * kcheck_rand_unit(rng));
    for (auto& v : h_sink) v = 0.5f * kcheck_rand_unit(rng);
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < total_topk; ++k) {
        if ((k % 37) == 13) h_idxs[m * total_topk + k] = -1;  // test masked slot
        else if (k < win_len) h_idxs[m * total_topk + k] = k;
        else h_idxs[m * total_topk + k] = win_len + ((k - win_len) % comp_len);
      }
    }

    // Exact FP64 reference
    std::vector<double> ref(M * H * D, 0.0);
    for (int m = 0; m < M; ++m) {
      for (int h = 0; h < H; ++h) {
        std::vector<double> logits(total_topk, -1e30);
        double mx = -1e30;
        for (int k = 0; k < total_topk; ++k) {
          const int32_t idx = h_idxs[m * total_topk + k];
          if (idx < 0) continue;
          const __half* kvp = (idx < win_len) ? &h_win[idx * D] : &h_comp[(idx - win_len) * D];
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            dot += static_cast<double>(__half2float(h_q[(m * H + h) * D + d])) *
                   static_cast<double>(__half2float(kvp[d]));
          }
          logits[k] = dot * scale;
          if (logits[k] > mx) mx = logits[k];
        }
        double se = std::exp(static_cast<double>(h_sink[h]) - mx);
        std::vector<double> acc(D, 0.0);
        for (int k = 0; k < total_topk; ++k) {
          const int32_t idx = h_idxs[m * total_topk + k];
          if (idx < 0) continue;
          const double p = std::exp(logits[k] - mx);
          se += p;
          const __half* kvp = (idx < win_len) ? &h_win[idx * D] : &h_comp[(idx - win_len) * D];
          for (int d = 0; d < D; ++d) acc[d] += p * static_cast<double>(__half2float(kvp[d]));
        }
        for (int d = 0; d < D; ++d) ref[(m * H + h) * D + d] = acc[d] / se;
      }
    }

    __half *d_q = nullptr, *d_win = nullptr, *d_comp = nullptr, *d_out = nullptr;
    float *d_sink = nullptr, *d_po = nullptr, *d_pm = nullptr, *d_ps = nullptr;
    int32_t* d_idxs = nullptr;
    constexpr int kMaxSk = 32;
    cudaMalloc(&d_q, h_q.size() * sizeof(__half));
    cudaMalloc(&d_win, h_win.size() * sizeof(__half));
    cudaMalloc(&d_comp, h_comp.size() * sizeof(__half));
    cudaMalloc(&d_sink, h_sink.size() * sizeof(float));
    cudaMalloc(&d_idxs, h_idxs.size() * sizeof(int32_t));
    cudaMalloc(&d_out, M * H * D * sizeof(__half));
    cudaMalloc(&d_po, static_cast<size_t>(kMaxSk) * M * H * D * sizeof(float));
    cudaMalloc(&d_pm, static_cast<size_t>(kMaxSk) * M * H * sizeof(float));
    cudaMalloc(&d_ps, static_cast<size_t>(kMaxSk) * M * H * sizeof(float));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_win, h_win.data(), h_win.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_comp, h_comp.data(), h_comp.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_idxs, h_idxs.data(), h_idxs.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    for (int sk : {1, 8, 32}) {
      const bool ok = hopper_ds41_try_csa2_sparse_attn_d512(
          d_q, d_win, win_len, d_comp, comp_len, d_sink, d_idxs, d_out,
          d_po, d_pm, d_ps, M, H, total_topk, sk, scale, stream);
      cudaStreamSynchronize(stream);
      std::vector<__half> h_out(M * H * D);
      std::vector<float> h_out_f(M * H * D);
      cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__half), cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < h_out.size(); ++i) h_out_f[i] = __half2float(h_out[i]);
      const double rel = kcheck_rel_l2(h_out_f, ref);
      if (!ok || cudaGetLastError() != cudaSuccess || !(rel <= 1e-3)) {
        std::fprintf(stderr, "[hopper_ds41_kcheck] FAIL csa2_sparse_attn SK=%d rel=%.3e\n", sk, rel);
        ++fails;
      }
    }
    cudaFree(d_q); cudaFree(d_win); cudaFree(d_comp); cudaFree(d_sink);
    cudaFree(d_idxs); cudaFree(d_out); cudaFree(d_po); cudaFree(d_pm); cudaFree(d_ps);
  }

  // ---- Test 5B: Multi-Slot CSA2 Sparse Attention (`B=8`, scrambled `slot_ids`, mixed `comp_lens`, SK=1/8/16) ----
  {
    constexpr int S = 8, B = 8, H = 64, D = 512, win_len = 128, comp_cap = 256;
    const size_t win_slot_stride = static_cast<size_t>(win_len) * D;
    const size_t comp_slot_stride = static_cast<size_t>(comp_cap) * D;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int32_t h_slot_ids[B] = {5, 2, 7, 0, 3, 1, 6, 4};
    const int32_t h_comp_lens[B] = {0, 1, 7, 32, 64, 128, 200, 256};

    std::vector<__half> h_q(static_cast<size_t>(B) * H * D);
    std::vector<__half> h_win(static_cast<size_t>(S) * win_slot_stride);
    std::vector<__half> h_comp(static_cast<size_t>(S) * comp_slot_stride);
    std::vector<float> h_sink(H);
    for (auto& v : h_q) v = __float2half(0.4f * kcheck_rand_unit(rng));
    for (auto& v : h_win) v = __float2half(0.4f * kcheck_rand_unit(rng));
    for (auto& v : h_comp) v = __float2half(0.4f * kcheck_rand_unit(rng));
    for (auto& v : h_sink) v = 0.5f * kcheck_rand_unit(rng);

    // Poison out-of-range compressed rows (>= comp_lens[m]) per slot so any OOB read fails parity immediately!
    for (int m = 0; m < B; ++m) {
      const int sid = h_slot_ids[m];
      for (int c = h_comp_lens[m]; c < comp_cap; ++c) {
        __half* row = h_comp.data() + static_cast<size_t>(sid) * comp_slot_stride + static_cast<size_t>(c) * D;
        for (int d = 0; d < D; ++d) row[d] = __float2half(48.0f);
      }
    }

    __half *d_q = nullptr, *d_win = nullptr, *d_comp = nullptr, *d_out = nullptr;
    float *d_sink = nullptr, *d_po = nullptr, *d_pm = nullptr, *d_ps = nullptr;
    int32_t *d_idxs = nullptr, *d_sids = nullptr, *d_clens = nullptr;
    constexpr int kMaxSk = 16;
    constexpr int kMaxTopK = 256;
    cudaMalloc(&d_q, h_q.size() * sizeof(__half));
    cudaMalloc(&d_win, h_win.size() * sizeof(__half));
    cudaMalloc(&d_comp, h_comp.size() * sizeof(__half));
    cudaMalloc(&d_sink, h_sink.size() * sizeof(float));
    cudaMalloc(&d_idxs, static_cast<size_t>(B) * kMaxTopK * sizeof(int32_t));
    cudaMalloc(&d_sids, B * sizeof(int32_t));
    cudaMalloc(&d_clens, B * sizeof(int32_t));
    cudaMalloc(&d_out, static_cast<size_t>(B) * H * D * sizeof(__half));
    cudaMalloc(&d_po, static_cast<size_t>(kMaxSk) * B * H * D * sizeof(float));
    cudaMalloc(&d_pm, static_cast<size_t>(kMaxSk) * B * H * sizeof(float));
    cudaMalloc(&d_ps, static_cast<size_t>(kMaxSk) * B * H * sizeof(float));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_win, h_win.data(), h_win.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_comp, h_comp.data(), h_comp.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sids, h_slot_ids, B * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_clens, h_comp_lens, B * sizeof(int32_t), cudaMemcpyHostToDevice);

    const std::pair<int, int> kCases[] = {{256, 1}, {256, 8}, {256, 16}, {160, 1}};
    for (const auto& [total_topk, sk] : kCases) {
      std::vector<int32_t> h_idxs(static_cast<size_t>(B) * total_topk, -1);
      for (int m = 0; m < B; ++m) {
        const int valid_w = std::min(win_len, (m == 0) ? 1 : (m * 19 + 5));
        const int valid_c = h_comp_lens[m];
        for (int k = 0; k < total_topk; ++k) {
          if (k < win_len) {
            h_idxs[m * total_topk + k] = (k < valid_w) ? ((k + m * 7) % win_len) : -1;
          } else {
            const int cj = k - win_len;
            if (cj < valid_c) {
              h_idxs[m * total_topk + k] = win_len + ((cj * 3) % valid_c);
            } else if (cj == valid_c && valid_c < comp_cap) {
              // Deliberately include one index == comp_lens[m] to verify the per-slot comp_len_m guard!
              h_idxs[m * total_topk + k] = win_len + valid_c;
            } else {
              h_idxs[m * total_topk + k] = -1;
            }
          }
        }
      }
      cudaMemcpy(d_idxs, h_idxs.data(), h_idxs.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      // Exact FP64 multi-slot reference
      std::vector<double> ref(static_cast<size_t>(B) * H * D, 0.0);
      for (int m = 0; m < B; ++m) {
        const int sid = h_slot_ids[m];
        const __half* win_m = h_win.data() + static_cast<size_t>(sid) * win_slot_stride;
        const __half* comp_m = h_comp.data() + static_cast<size_t>(sid) * comp_slot_stride;
        const int clen_m = h_comp_lens[m];
        for (int h = 0; h < H; ++h) {
          std::vector<double> logits(total_topk, -1e30);
          std::vector<uint8_t> ok_k(total_topk, 0);
          double mx = -1e30;
          for (int k = 0; k < total_topk; ++k) {
            const int32_t idx = h_idxs[m * total_topk + k];
            if (idx < 0) continue;
            const __half* kvp = nullptr;
            if (idx < win_len) {
              kvp = win_m + static_cast<size_t>(idx) * D;
            } else {
              const int cidx = idx - win_len;
              if (cidx >= clen_m) continue;
              kvp = comp_m + static_cast<size_t>(cidx) * D;
            }
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
              dot += static_cast<double>(__half2float(h_q[(static_cast<size_t>(m) * H + h) * D + d])) *
                     static_cast<double>(__half2float(kvp[d]));
            }
            logits[k] = dot * scale;
            ok_k[k] = 1;
            if (logits[k] > mx) mx = logits[k];
          }
          double se = std::exp(static_cast<double>(h_sink[h]) - mx);
          std::vector<double> acc(D, 0.0);
          for (int k = 0; k < total_topk; ++k) {
            if (!ok_k[k]) continue;
            const int32_t idx = h_idxs[m * total_topk + k];
            const __half* kvp = (idx < win_len) ? (win_m + static_cast<size_t>(idx) * D)
                                                : (comp_m + static_cast<size_t>(idx - win_len) * D);
            const double p = std::exp(logits[k] - mx);
            se += p;
            for (int d = 0; d < D; ++d) acc[d] += p * static_cast<double>(__half2float(kvp[d]));
          }
          for (int d = 0; d < D; ++d) ref[(static_cast<size_t>(m) * H + h) * D + d] = acc[d] / se;
        }
      }

      const bool ok = hopper_ds41_try_csa2_sparse_attn_d512(
          d_q, d_win, win_len, d_comp, comp_cap, d_sink, d_idxs, d_out,
          d_po, d_pm, d_ps, B, H, total_topk, sk, scale, stream, /*strict_lossless=*/false,
          d_sids, win_slot_stride, comp_slot_stride, d_clens);
      cudaStreamSynchronize(stream);
      std::vector<__half> h_out(static_cast<size_t>(B) * H * D);
      std::vector<float> h_out_f(static_cast<size_t>(B) * H * D);
      cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__half), cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < h_out.size(); ++i) h_out_f[i] = __half2float(h_out[i]);
      const double rel = kcheck_rel_l2(h_out_f, ref);
      if (!ok || cudaGetLastError() != cudaSuccess || !(rel <= 1e-3)) {
        std::fprintf(stderr, "[hopper_ds41_kcheck] FAIL multislot csa2_sparse_attn topk=%d SK=%d rel=%.3e\n",
                     total_topk, sk, rel);
        ++fails;
      }
    }
    cudaFree(d_q); cudaFree(d_win); cudaFree(d_comp); cudaFree(d_sink);
    cudaFree(d_idxs); cudaFree(d_sids); cudaFree(d_clens);
    cudaFree(d_out); cudaFree(d_po); cudaFree(d_pm); cudaFree(d_ps);
  }

  // ---- Test 6: Zero-Atomic Coop4 M=1 VTQ Unified Down + PDL (Mixed Tier VTQ_T3 + VTQ_T2, K=8) ----
  {
    using namespace vx::quant::vtq;
    using namespace vx::kern::vtq_k;
    constexpr int K_exp = 8, dim = 512, inter_dim = 256;
    constexpr int nb_gu = dim >> 7;
    constexpr int nb_dn = inter_dim >> 7;
    constexpr float swiglu_lim = 7.0f;
    constexpr size_t sz_w1_t3 = static_cast<size_t>(inter_dim >> 3) * nb_gu * Traits<kVTQ_T3>::kTileBytes;
    constexpr size_t sz_w2_t3 = static_cast<size_t>(dim >> 3) * nb_dn * Traits<kVTQ_T3>::kTileBytes;
    constexpr size_t slab_t3 = 2 * sz_w1_t3 + sz_w2_t3;
    constexpr size_t sz_w1_t2 = static_cast<size_t>(inter_dim >> 3) * nb_gu * Traits<kVTQ_T2>::kTileBytes;
    constexpr size_t sz_w2_t2 = static_cast<size_t>(dim >> 3) * nb_dn * Traits<kVTQ_T2>::kTileBytes;
    constexpr size_t slab_t2 = 2 * sz_w1_t2 + sz_w2_t2;

    std::vector<uint8_t> h_slabs(4 * slab_t3 + 4 * slab_t2);
    for (auto& b : h_slabs) b = static_cast<uint8_t>(kcheck_xorshift32(rng) & 0xFFu);
    auto set_sc = [&](size_t off, int nt_tiles, int tb) {
      for (int t = 0; t < nt_tiles; ++t) {
        __half* sc = reinterpret_cast<__half*>(h_slabs.data() + off + static_cast<size_t>(t) * tb);
        for (int r = 0; r < 8; ++r) sc[r] = __float2half(0.01f + 0.02f * std::fabs(kcheck_rand_unit(rng)));
      }
    };
    for (int e = 0; e < 4; ++e) {
      const size_t base = static_cast<size_t>(e) * slab_t3;
      set_sc(base, (inter_dim >> 3) * nb_gu, Traits<kVTQ_T3>::kTileBytes);
      set_sc(base + sz_w1_t3, (inter_dim >> 3) * nb_gu, Traits<kVTQ_T3>::kTileBytes);
      set_sc(base + 2 * sz_w1_t3, (dim >> 3) * nb_dn, Traits<kVTQ_T3>::kTileBytes);
    }
    for (int e = 0; e < 4; ++e) {
      const size_t base = 4 * slab_t3 + static_cast<size_t>(e) * slab_t2;
      set_sc(base, (inter_dim >> 3) * nb_gu, Traits<kVTQ_T2>::kTileBytes);
      set_sc(base + sz_w1_t2, (inter_dim >> 3) * nb_gu, Traits<kVTQ_T2>::kTileBytes);
      set_sc(base + 2 * sz_w1_t2, (dim >> 3) * nb_dn, Traits<kVTQ_T2>::kTileBytes);
    }

    uint8_t* d_slabs = nullptr;
    __half* d_x = nullptr;
    VtqAct128 *d_x_vtq = nullptr, *d_mid_vtq = nullptr;
    int32_t *d_tids = nullptr, *d_counts = nullptr;
    float *d_twts = nullptr, *d_inter = nullptr, *d_y = nullptr;
    vx::ds41::kern::HotExpertTask* d_tasks = nullptr;
    uint8_t* d_tiers = nullptr;
    int8_t* d_w_s8 = nullptr;
    float* d_w_sc = nullptr;

    cudaMalloc(&d_slabs, h_slabs.size());
    cudaMalloc(&d_x, dim * sizeof(__half));
    cudaMalloc(&d_x_vtq, nb_gu * sizeof(VtqAct128));
    cudaMalloc(&d_mid_vtq, K_exp * nb_dn * sizeof(VtqAct128));
    cudaMalloc(&d_tids, K_exp * sizeof(int32_t));
    cudaMalloc(&d_twts, K_exp * sizeof(float));
    cudaMalloc(&d_counts, 4 * sizeof(int32_t));
    cudaMalloc(&d_inter, K_exp * inter_dim * sizeof(float));
    cudaMalloc(&d_y, dim * sizeof(float));
    cudaMalloc(&d_tasks, K_exp * sizeof(vx::ds41::kern::HotExpertTask));
    cudaMalloc(&d_tiers, K_exp);
    cudaMalloc(&d_w_s8, dim * inter_dim);
    cudaMalloc(&d_w_sc, dim * nb_dn * sizeof(float));

    std::vector<__half> h_x(dim);
    for (auto& v : h_x) v = __float2half(kcheck_rand_unit(rng));
    std::vector<int32_t> h_tids(K_exp, 0);
    std::vector<float> h_twts(K_exp);
    std::vector<uint8_t> h_tiers(K_exp);
    std::vector<vx::ds41::kern::HotExpertTask> h_tasks(K_exp);
    for (int e = 0; e < K_exp; ++e) {
      h_twts[e] = 0.1f + 0.3f * std::fabs(kcheck_rand_unit(rng));
      h_tiers[e] = (e < 4) ? 0u : 1u;
      const uint8_t* ptr = (e < 4) ? (d_slabs + static_cast<size_t>(e) * slab_t3)
                                   : (d_slabs + 4 * slab_t3 + static_cast<size_t>(e - 4) * slab_t2);
      h_tasks[e] = {ptr, e, 1, e};
    }
    const int32_t h_counts[4] = {K_exp, 0, K_exp, 0};

    cudaMemcpy(d_slabs, h_slabs.data(), h_slabs.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), dim * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tids, h_tids.data(), K_exp * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_twts, h_twts.data(), K_exp * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_counts, h_counts, 4 * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tasks, h_tasks.data(), K_exp * sizeof(vx::ds41::kern::HotExpertTask), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tiers, h_tiers.data(), K_exp, cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0, dim * sizeof(float));

    k_hop_kcheck_quant_f16_to_vtq<<<(nb_gu + 3) / 4, 128, 0, stream>>>(d_x, 1, nb_gu, d_x_vtq);
    const bool ok = hopper_ds41_try_vtq_moe_unified_m1(
        d_x_vtq, d_mid_vtq, d_tids, d_twts, d_tasks, d_tiers, d_counts, K_exp,
        kVTQ_T3, kVTQ_T2, d_y, d_inter, dim, inter_dim, swiglu_lim, stream);
    cudaStreamSynchronize(stream);

    std::vector<float> h_y(dim);
    std::vector<VtqAct128> h_mid_vtq(K_exp * nb_dn);
    cudaMemcpy(h_y.data(), d_y, dim * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_mid_vtq.data(), d_mid_vtq, h_mid_vtq.size() * sizeof(VtqAct128), cudaMemcpyDeviceToHost);

    // Exact FP64 reference summing all K_exp=8 mixed-tier experts
    std::vector<double> ref_y(dim, 0.0);
    std::vector<int8_t> w2_s8(dim * inter_dim);
    std::vector<float> w2_sc(dim * nb_dn);
    for (int e = 0; e < K_exp; ++e) {
      const int n_tiles = (dim >> 3) * nb_dn;
      if (e < 4) {
        k_hop_kcheck_dump_vtq_qp<kVTQ_T3><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
            h_tasks[e].slab + 2 * sz_w1_t3, d_w_s8, d_w_sc, dim, nb_dn);
      } else {
        k_hop_kcheck_dump_vtq_qp<kVTQ_T2><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
            h_tasks[e].slab + 2 * sz_w1_t2, d_w_s8, d_w_sc, dim, nb_dn);
      }
      cudaStreamSynchronize(stream);
      cudaMemcpy(w2_s8.data(), d_w_s8, w2_s8.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(w2_sc.data(), d_w_sc, w2_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      for (int r = 0; r < dim; ++r) {
        double acc = 0.0;
        for (int b = 0; b < nb_dn; ++b) {
          const VtqAct128& a = h_mid_vtq[static_cast<size_t>(e) * nb_dn + b];
          const int8_t* x8 = reinterpret_cast<const int8_t*>(a.qs[0]);
          const int8_t* w2 = w2_s8.data() + (static_cast<size_t>(r) * nb_dn + b) * 128;
          int32_t dot = 0;
          for (int k = 0; k < 128; ++k) dot += static_cast<int32_t>(w2[k]) * static_cast<int32_t>(x8[k]);
          acc += static_cast<double>(dot) * static_cast<double>(w2_sc[static_cast<size_t>(r) * nb_dn + b]) * a.scale;
        }
        ref_y[r] += acc;
      }
    }
    const double rel = kcheck_rel_l2(h_y, ref_y);
    if (!ok || cudaGetLastError() != cudaSuccess || !(rel <= 1e-3)) {
      std::fprintf(stderr, "[hopper_ds41_kcheck] FAIL zero_atomic_m1_down rel=%.3e\n", rel);
      ++fails;
    }
    cudaFree(d_slabs); cudaFree(d_x); cudaFree(d_x_vtq); cudaFree(d_mid_vtq);
    cudaFree(d_tids); cudaFree(d_twts); cudaFree(d_counts); cudaFree(d_inter);
    cudaFree(d_y); cudaFree(d_tasks); cudaFree(d_tiers); cudaFree(d_w_s8); cudaFree(d_w_sc);
  }

  // ---- Test 7: Single-Pass Hopper TF32 mHC Mix Projection (Split-K M=128 & Non-Split-K M=2112) ----
  {
    constexpr int D = 256;
    constexpr int hc_dim = 4 * D;
    for (int M : {128, 2112}) {
      std::vector<__half> h_x(static_cast<size_t>(M) * hc_dim);
      std::vector<float> h_w(24ULL * hc_dim);
      for (auto& v : h_x) v = __float2half(0.5f * kcheck_rand_unit(rng));
      for (auto& v : h_w) v = 0.25f * kcheck_rand_unit(rng);

      __half* d_x = nullptr;
      float *d_w = nullptr, *d_out = nullptr;
      cudaMalloc(&d_x, h_x.size() * sizeof(__half));
      cudaMalloc(&d_w, h_w.size() * sizeof(float));
      cudaMalloc(&d_out, static_cast<size_t>(M) * 25ULL * sizeof(float));
      cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice);
      cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);

      bool used_sk = false;
      const bool ok = hopper_ds41_try_mhc_mix_proj_impl(
          d_x, d_w, d_out, M, D, stream, &used_sk, /*strict_lossless=*/false, /*force_for_kcheck=*/true);
      cudaStreamSynchronize(stream);
      std::vector<float> h_out(static_cast<size_t>(M) * 25ULL);
      cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

      std::vector<double> ref(static_cast<size_t>(M) * 25ULL, 0.0);
      for (int m = 0; m < M; ++m) {
        double sq = 0.0;
        for (int k = 0; k < hc_dim; ++k) {
          const double xv = static_cast<double>(__half2float(h_x[static_cast<size_t>(m) * hc_dim + k]));
          sq += xv * xv;
        }
        ref[static_cast<size_t>(m) * 25ULL + 24ULL] =
            used_sk ? sq : (1.0 / std::sqrt(sq / static_cast<double>(hc_dim) + static_cast<double>(vx::ds41::Config::kRmsNormEps)));
        for (int r = 0; r < 24; ++r) {
          double dot = 0.0;
          for (int k = 0; k < hc_dim; ++k) {
            dot += static_cast<double>(__half2float(h_x[static_cast<size_t>(m) * hc_dim + k])) *
                   static_cast<double>(h_w[static_cast<size_t>(r) * hc_dim + k]);
          }
          ref[static_cast<size_t>(m) * 25ULL + r] = dot;
        }
      }
      const double rel = kcheck_rel_l2(h_out, ref);
      if (!ok || cudaGetLastError() != cudaSuccess || !(rel <= 1e-3)) {
        std::fprintf(stderr, "[hopper_ds41_kcheck] FAIL mhc_mix_proj_tf32 M=%d sk=%d rel=%.3e\n",
                     M, used_sk ? 1 : 0, rel);
        ++fails;
      }
      cudaFree(d_x); cudaFree(d_w); cudaFree(d_out);
    }
  }

  // ---- Test 8: Hopper Coop4 Small-Expert (nt=1 & nt=2) GU + Down Parity (VTQ_T3) ----
  {
    using namespace vx::quant::vtq;
    using namespace vx::kern::vtq_k;
    constexpr int B = 2, dim = 512, inter_dim = 256;
    constexpr int nb_gu = dim >> 7, nb_dn = inter_dim >> 7;
    constexpr float swiglu_lim = 7.0f;
    constexpr size_t sz_w1 = static_cast<size_t>(inter_dim >> 3) * nb_gu * Traits<kVTQ_T3>::kTileBytes;
    constexpr size_t sz_w2 = static_cast<size_t>(dim >> 3) * nb_dn * Traits<kVTQ_T3>::kTileBytes;
    constexpr size_t slab_b = 2 * sz_w1 + sz_w2;

    std::vector<uint8_t> h_slabs(2 * slab_b);
    for (auto& b : h_slabs) b = static_cast<uint8_t>(kcheck_xorshift32(rng) & 0xFFu);
    auto set_sc = [&](size_t off, int nt_tiles) {
      for (int t = 0; t < nt_tiles; ++t) {
        __half* sc = reinterpret_cast<__half*>(h_slabs.data() + off + static_cast<size_t>(t) * Traits<kVTQ_T3>::kTileBytes);
        for (int r = 0; r < 8; ++r) sc[r] = __float2half(0.01f + 0.02f * std::fabs(kcheck_rand_unit(rng)));
      }
    };
    for (int e = 0; e < 2; ++e) {
      set_sc(e * slab_b, (inter_dim >> 3) * nb_gu);
      set_sc(e * slab_b + sz_w1, (inter_dim >> 3) * nb_gu);
      set_sc(e * slab_b + 2 * sz_w1, (dim >> 3) * nb_dn);
    }

    uint8_t *d_slabs = nullptr, *d_tiers = nullptr;
    __half* d_x = nullptr;
    VtqAct128 *d_x_vtq = nullptr, *d_mid_vtq = nullptr;
    int32_t *d_tids = nullptr, *d_counts = nullptr;
    float *d_twts = nullptr, *d_inter = nullptr, *d_y = nullptr, *d_w_sc = nullptr;
    int8_t* d_w_s8 = nullptr;
    vx::ds41::kern::HotExpertTask* d_tasks = nullptr;
    cudaMalloc(&d_slabs, h_slabs.size());
    cudaMalloc(&d_x, B * dim * sizeof(__half));
    cudaMalloc(&d_x_vtq, B * nb_gu * sizeof(VtqAct128));
    cudaMalloc(&d_mid_vtq, 3 * nb_dn * sizeof(VtqAct128));
    cudaMalloc(&d_tids, 3 * sizeof(int32_t));
    cudaMalloc(&d_twts, 3 * sizeof(float));
    cudaMalloc(&d_counts, 4 * sizeof(int32_t));
    cudaMalloc(&d_inter, 3 * inter_dim * sizeof(float));
    cudaMalloc(&d_y, B * dim * sizeof(float));
    cudaMalloc(&d_tasks, 2 * sizeof(vx::ds41::kern::HotExpertTask));
    cudaMalloc(&d_tiers, 2);
    cudaMalloc(&d_w_s8, dim * inter_dim);
    cudaMalloc(&d_w_sc, dim * nb_dn * sizeof(float));

    std::vector<__half> h_x(B * dim);
    for (auto& v : h_x) v = __float2half(kcheck_rand_unit(rng));
    const int32_t h_tids[3] = {0, 0, 1};
    const float h_twts[3] = {0.35f, 0.25f, 0.45f};
    const vx::ds41::kern::HotExpertTask h_tasks[2] = {
        {d_slabs, 0, 1, 0},
        {d_slabs + slab_b, 1, 2, 1},
    };
    const uint8_t h_tiers[2] = {0u, 0u};
    const int32_t h_counts[4] = {2, 0, 3, 0};

    cudaMemcpy(d_slabs, h_slabs.data(), h_slabs.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tids, h_tids, sizeof(h_tids), cudaMemcpyHostToDevice);
    cudaMemcpy(d_twts, h_twts, sizeof(h_twts), cudaMemcpyHostToDevice);
    cudaMemcpy(d_counts, h_counts, sizeof(h_counts), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tasks, h_tasks, sizeof(h_tasks), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tiers, h_tiers, sizeof(h_tiers), cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0, B * dim * sizeof(float));

    k_hop_kcheck_quant_f16_to_vtq<<<(B * nb_gu + 3) / 4, 128, 0, stream>>>(d_x, B, nb_gu, d_x_vtq);
    const bool ok_gu = hopper_ds41_try_vtq_moe_small_gu(
        d_x_vtq, d_tids, d_twts, d_tasks, d_tiers, d_counts, 3,
        kVTQ_T3, kVTQ_T3, d_inter, dim, inter_dim, swiglu_lim, stream);
    k_hop_ds41_quant_f32_to_vtq_act128_sm90<<<(3 * nb_dn + 3) / 4, 128, 0, stream>>>(d_inter, 3, nb_dn, d_mid_vtq);
    const bool ok_dn = hopper_ds41_try_vtq_moe_small_down(
        d_mid_vtq, d_tids, d_tasks, d_tiers, d_counts, 3,
        kVTQ_T3, kVTQ_T3, d_y, dim, inter_dim, false, stream);
    cudaStreamSynchronize(stream);

    std::vector<float> h_y(B * dim);
    std::vector<VtqAct128> h_mid(3 * nb_dn);
    cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_mid.data(), d_mid_vtq, h_mid.size() * sizeof(VtqAct128), cudaMemcpyDeviceToHost);

    std::vector<double> ref_y(B * dim, 0.0);
    std::vector<int8_t> w2_s8(dim * inter_dim);
    std::vector<float> w2_sc(dim * nb_dn);
    for (int e = 0; e < 2; ++e) {
      k_hop_kcheck_dump_vtq_qp<kVTQ_T3><<<((dim >> 3) * nb_dn + 3) / 4, 128, 0, stream>>>(
          h_tasks[e].slab + 2 * sz_w1, d_w_s8, d_w_sc, dim, nb_dn);
      cudaStreamSynchronize(stream);
      cudaMemcpy(w2_s8.data(), d_w_s8, w2_s8.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(w2_sc.data(), d_w_sc, w2_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      for (int k = 0; k < h_tasks[e].n_tok; ++k) {
        const int tok = h_tids[h_tasks[e].tok_off + k];
        const int ioff = h_tasks[e].inter_off + k;
        for (int r = 0; r < dim; ++r) {
          double acc = 0.0;
          for (int b = 0; b < nb_dn; ++b) {
            const VtqAct128& a = h_mid[static_cast<size_t>(ioff) * nb_dn + b];
            const int8_t* x8 = reinterpret_cast<const int8_t*>(a.qs[0]);
            const int8_t* w2 = w2_s8.data() + (static_cast<size_t>(r) * nb_dn + b) * 128;
            int32_t dot = 0;
            for (int z = 0; z < 128; ++z) dot += static_cast<int32_t>(w2[z]) * static_cast<int32_t>(x8[z]);
            acc += static_cast<double>(dot) * static_cast<double>(w2_sc[static_cast<size_t>(r) * nb_dn + b]) * a.scale;
          }
          ref_y[static_cast<size_t>(tok) * dim + r] += acc;
        }
      }
    }
    const double rel = kcheck_rel_l2(h_y, ref_y);
    if (!ok_gu || !ok_dn || cudaGetLastError() != cudaSuccess || !(rel <= 1e-3)) {
      std::fprintf(stderr, "[hopper_ds41_kcheck] FAIL small_coop4_gu_down rel=%.3e\n", rel);
      ++fails;
    }
    cudaFree(d_slabs); cudaFree(d_x); cudaFree(d_x_vtq); cudaFree(d_mid_vtq);
    cudaFree(d_tids); cudaFree(d_twts); cudaFree(d_counts); cudaFree(d_inter);
    cudaFree(d_y); cudaFree(d_tasks); cudaFree(d_tiers); cudaFree(d_w_s8); cudaFree(d_w_sc);
  }

  cudaStreamDestroy(stream);
  std::fprintf(stderr, "[hopper_ds41_kcheck] dev=%d finished with %d failure(s)\n", dev, fails);
  return fails;
}

}  // namespace vx::arch::hopper
