#pragma once
// Clean-room SM-Level Persistent Megakernel for M=1 Quantized Dense FFN Decode (`sm_70`..`sm_121a`).
//
// Executes `1..L` consecutive Transformer FFN layers in ONE single CUDA kernel launch:
//   Prologue: CTA 0 computes RMSNorm(x, norm_w[0]) + R_128 FWHT + INT8 Quant -> `xq_h[0]`, then Bar #0.
//   For each layer l = 0 .. L-1:
//     1. Zero-Atomic Gate + Up GEMV (native ATXQ v2 128B-aligned AdaPair-S8 or VXQ v2.1 Quadpair,
//        streaming `__ldcs` weights + single-write per-layer L1-cached `xq_h[l]`) -> L2 `d_gate`, `d_up`
//     2. Monotonic Software Atomic Grid Barrier #1 (resets `work_gu`)
//     3. Parallel SwiGLU/GeGLU + In-Register R_128 FWHT + INT8 Block-128 Quant -> `xq_i[l]`
//     4. Monotonic Software Atomic Grid Barrier #2
//     5. Down GEMV (L1-cached `xq_i[l]`, streaming `__ldcs` weights, power-of-2 wave-balanced Split-K
//        or deterministic stride-4 CTA Split-K) + Fused Residual Add into `x`
//     6. If `l + 1 < L`: Fused Master-Barrier #3 — the single last-arriving CTA executes
//        `RMSNorm(x, norm_w[l+1]) + R_128 -> xq_h[l+1]` BEFORE releasing the other G-1 CTAs,
//        eliminating the redundant double-barrier wakeup between every consecutive layer!
//
// Architectural Invariants:
//   - Zero deadlock guarantee: `query_persistent_launch_plan()` caps persistent CTA count strictly to
//     `min(desired_ctas, max_active_blocks_per_sm * effective_sm_count)` queried via
//     `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, and fails closed if `< 1`.
//   - Full L1 cache residency + 40-48 warps/SM occupancy (`256` threads = `8` warps/CTA, `0 B` dynamic
//     SMEM, `cmem[0]` packed params, power-of-2 Split-K bit-shifts — zero runtime integer division).
//   - Zero stale L1 hazard across layers: per-layer activation slots (`xq_h[l]`, `xq_i[l]`) are
//     single-write-then-read-only within a launch (hardware invalidates L1 across launches), while
//     mutable `x`/`d_gate`/`d_up` always use L2-coherent `ld.global.cg` reads and PTX GPU-scope barriers.
//   - Zero global mutable static CUDA state (`test_no_global_cuda_static.py` compliant).
//   - Strict `0 B` stack frame, `0 B` spill stores, `0 B` spill loads across ALL 13 tiers on `sm_70`/`86`/`90a`.
//   - Self-resetting monotonic barrier & work queues: zero `cudaMemsetAsync` needed between repeated
//     launches or CUDA Graph replays after one-time workspace initialization.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "quant/xq/atxq.h"
#include "quant/xq/vxq.h"
#include "quant/xq/xq_common.h"

namespace axd::kern::persistent {

// Binary-compatible with `axd::kern::gpu::FitqAct128` (exact 144 bytes, 16-byte aligned).
struct alignas(16) PersistentAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];
};
static_assert(sizeof(PersistentAct128) == 144, "PersistentAct128 must match FitqAct128 (144 B)");

// Monotonic grid barrier + self-resetting dynamic work-stealing counters (16-byte aligned).
struct alignas(16) PersistentBarrierState {
  uint32_t arrive_count;
  uint32_t generation;
  uint32_t work_gu;
  uint32_t work_dn;
};
static_assert(sizeof(PersistentBarrierState) == 16, "PersistentBarrierState must be 16 B");

// Per-layer descriptor for one VRAM-resident FFN block (`W_gate_up` concatenated `[2*I, H]`, `W_down` `[H, I]`).
struct PersistentFfnLayerDesc {
  const float* norm_w = nullptr;      // [H] optional RMSNorm weight (nullptr => weightless RMSNorm)
  const uint8_t* w_gate_up = nullptr; // [2*I, H] packed ATXQ v2 aligned or VXQ v2.1 qp
  const uint8_t* w_down = nullptr;    // [H, I]   packed ATXQ v2 aligned or VXQ v2.1 qp
  float gate_scale2 = 1.0f;           // optional post-scale for gate output
  float up_scale2 = 1.0f;             // optional post-scale for up output
  float down_scale2 = 1.0f;           // optional post-scale for down output
  float rms_eps = 1e-6f;              // RMSNorm epsilon
};

// Constant-memory kernel parameter block (`cmem[0]` — keeps outer-loop live register pressure near zero!).
struct PersistentKernelArgs {
  const PersistentFfnLayerDesc* layers;
  float* x;
  float* d_gate;
  float* d_up;
  PersistentAct128* d_xq_h_base;
  PersistentAct128* d_xq_i_base;
  PersistentBarrierState* d_bar;
  int n_layers;
  int H;
  int I;
  int slot_mask;     // power-of-2 `max_layer_slots - 1` (zero runtime modulo)
  int down_sk_shift; // log2(down_sk) in {0, 1, 2, 3} -> down_sk in {1, 2, 4, 8} (zero runtime division)
  int k_blks_per_sk; // ceil(nb_I / down_sk)
  uint32_t flags;    // bit 0: is_geglu, bit 1: add_unit_offset, bit 2: use_dynamic_queue
};

// Caller-owned persistent L2/L1-resident scratch workspace (zero global device state).
struct PersistentDecodeWorkspace {
  float* d_gate = nullptr;            // [max_I] L2-resident gate scratch
  float* d_up = nullptr;              // [max_I] L2-resident up scratch
  PersistentAct128* d_xq_h = nullptr; // [max_layer_slots * (max_H / 128)] per-layer L1-coherent H activations
  PersistentAct128* d_xq_i = nullptr; // [max_layer_slots * (max_I / 128)] per-layer L1-coherent I activations
  PersistentBarrierState* d_bar = nullptr;  // [1] self-resetting monotonic barrier + work queues
  int max_H = 0;
  int max_I = 0;
  int max_layer_slots = 0; // always power-of-2 (>= 1)

  cudaError_t allocate(int h_cap, int i_cap, cudaStream_t stream = nullptr, int min_layer_slots = 64) {
    release();
    if (h_cap <= 0 || i_cap <= 0 || (h_cap & 127) != 0 || (i_cap & 127) != 0 || min_layer_slots < 1) {
      return cudaErrorInvalidValue;
    }
    int pow2_slots = 1;
    while (pow2_slots < min_layer_slots && pow2_slots < (1 << 14)) pow2_slots <<= 1;
    const int nb_h = h_cap >> 7;
    const int nb_i = i_cap >> 7;
    cudaError_t err = cudaMalloc(&d_gate, static_cast<size_t>(i_cap) * sizeof(float));
    if (err == cudaSuccess) err = cudaMalloc(&d_up, static_cast<size_t>(i_cap) * sizeof(float));
    if (err == cudaSuccess) {
      err = cudaMalloc(&d_xq_h, static_cast<size_t>(pow2_slots) * static_cast<size_t>(nb_h) * sizeof(PersistentAct128));
    }
    if (err == cudaSuccess) {
      err = cudaMalloc(&d_xq_i, static_cast<size_t>(pow2_slots) * static_cast<size_t>(nb_i) * sizeof(PersistentAct128));
    }
    if (err == cudaSuccess) err = cudaMalloc(&d_bar, sizeof(PersistentBarrierState));
    if (err != cudaSuccess) {
      release();
      return err;
    }
    err = reset_control_state(stream);
    if (err != cudaSuccess) {
      release();
      return err;
    }
    max_H = h_cap;
    max_I = i_cap;
    max_layer_slots = pow2_slots;
    return cudaSuccess;
  }

  cudaError_t reset_control_state(cudaStream_t stream = nullptr) const {
    if (!d_bar) return cudaErrorInvalidValue;
    return cudaMemsetAsync(d_bar, 0, sizeof(PersistentBarrierState), stream);
  }

  void release() {
    if (d_gate) { (void)cudaFree(d_gate); d_gate = nullptr; }
    if (d_up) { (void)cudaFree(d_up); d_up = nullptr; }
    if (d_xq_h) { (void)cudaFree(d_xq_h); d_xq_h = nullptr; }
    if (d_xq_i) { (void)cudaFree(d_xq_i); d_xq_i = nullptr; }
    if (d_bar) { (void)cudaFree(d_bar); d_bar = nullptr; }
    max_H = 0;
    max_I = 0;
    max_layer_slots = 0;
  }
};

// Tuning & interoperability options (e.g. `sm_count_override` for Green Context SM partitions).
struct PersistentDecodeConfig {
  bool is_geglu = false;
  bool add_unit_offset = false;
  bool deterministic_down = false; // true => deterministic stride-4 CTA Split-K (0 atomicAdd, bit-exact)
  bool use_dynamic_queue = false;  // false => zero-atomic strided assignment; true => dynamic work-stealing
  int sm_count_override = 0;       // 0 => query full device SM count; >0 => clamp to Green Context SM subset
  int max_ctas_per_sm = 6;         // target resident CTAs/SM at 256 threads/CTA (clamped to hardware occupancy)
  int down_sk_override = 0;        // 0 => auto-select power-of-2 Split-K in {1, 2, 4, 8}
};

// Occupancy-verified, fail-closed launch plan.
struct PersistentLaunchPlan {
  bool valid = false;
  int sm_count = 0;
  int max_blocks_per_sm = 0;
  int max_resident_ctas = 0;
  int grid_ctas = 0;
  int block_threads = 256;
  int dyn_smem_bytes = 0;
  int down_sk = 1;
  int down_sk_shift = 0;
};

#if defined(__CUDACC__)

// ---- PTX Memory-Coherency & Synchronization Helpers (`sm_70`..`sm_121a`) ----

__device__ __forceinline__ float ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__)
  float v;
  asm("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ float4 ld_cg_f32x4(const float* p) {
#if defined(__CUDA_ARCH__)
  float4 v;
  asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
#else
  return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ int32_t ld_cg_s32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
  int32_t v;
  asm("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ int4 ld_cg_s32x4(const int4* p) {
#if defined(__CUDA_ARCH__)
  int4 v;
  asm("ld.global.cg.v4.s32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#else
  __threadfence();
  return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void st_relaxed_gpu_f32(float* p, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
  *reinterpret_cast<volatile float*>(p) = v;
#endif
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  __threadfence();
  *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ uint32_t atom_acq_rel_gpu_add_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
#else
  __threadfence();
  const uint32_t old = atomicAdd(p, v);
  __threadfence();
  return old;
#endif
}

__device__ __forceinline__ void persistent_grid_barrier(
    PersistentBarrierState* __restrict__ bar, uint32_t& my_gen, uint32_t grid_ctas, int tid,
    uint32_t* reset_counter = nullptr) {
  __syncthreads();
  if (grid_ctas > 1u) {
    if (tid == 0) {
      const uint32_t target_gen = my_gen + 1u;
      const uint32_t arrived = atom_acq_rel_gpu_add_u32(&bar->arrive_count, 1u);
      if (arrived == grid_ctas - 1u) {
        st_relaxed_gpu_u32(&bar->arrive_count, 0u);
        if (reset_counter != nullptr) st_relaxed_gpu_u32(reset_counter, 0u);
        st_release_gpu_u32(&bar->generation, target_gen);
      } else {
        uint32_t cur = ld_acquire_gpu_u32(&bar->generation);
        while (cur != target_gen) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
          asm volatile("nanosleep.u32 32;");
#endif
          cur = ld_acquire_gpu_u32(&bar->generation);
        }
      }
    }
    my_gen += 1u;
    __syncthreads();
  } else {
    if (tid == 0 && reset_counter != nullptr) st_relaxed_gpu_u32(reset_counter, 0u);
    __syncthreads();
  }
}

// ---- Exact In-Register R_128 Orthonormal FWHT + INT8 Pack (Bit-Identical to FitqAct128, 0 B Stack!) ----

// Branchless ternary selection guarantees 0 B local stack frame (`STL=0, LDL=0`) on NVCC/ptxas!
__device__ __forceinline__ uint32_t persistent_sign128_word(int w) {
  const int idx = w & 3;
  return (idx == 0) ? 0xD4B26E19u
       : (idx == 1) ? 0x71E8A34Du
       : (idx == 2) ? 0x2B95C6E4u
                    : 0x8F4359B2u;
}

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u =
      static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

__device__ __forceinline__ void fwht128_sign_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (persistent_sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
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
  v0 *= xq::kInvSqrt128;
  v1 *= xq::kInvSqrt128;
  v2 *= xq::kInvSqrt128;
  v3 *= xq::kInvSqrt128;
}

__device__ __forceinline__ void rot128_quantize_to_gmem(
    float v0, float v1, float v2, float v3, int lane, PersistentAct128* __restrict__ dst) {
  fwht128_sign_reg(v0, v1, v2, v3, lane);
  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
  const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
  const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
  const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
  dst->qs[lane] = pack_s8x4(q0, q1, q2, q3);
  int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
  if (lane == 0) {
    dst->scale = scale;
    dst->sum_a = static_cast<float>(lsum);
  }
}

__device__ __forceinline__ float glu_activate(float g, float u, bool is_geglu) {
  if (is_geglu) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + kCoeff * g * g * g))) * u;
  }
  return (g / (1.0f + expf(-g))) * u;
}

// Single-CTA (`256` threads = `8` warps) Fused RMSNorm(x, norm_w) + R_128 -> `xq_h_dst` (0 B stack!).
__device__ __forceinline__ void cta_rmsnorm_rot128_256t(
    const float* __restrict__ x_ptr,
    const float* __restrict__ norm_w,
    int H, float rms_eps, bool add_unit,
    PersistentAct128* __restrict__ xq_h_dst,
    float (&sm_warp_sq)[8], float& sm_inv_rms,
    int tid, int warp, int lane) {
  const int H4 = H >> 2;
  const int nb_H = H >> 7;
  float sq = 0.0f;
#pragma unroll 1
  for (int i4 = tid; i4 < H4; i4 += 256) {
    const float4 xv = ld_cg_f32x4(x_ptr + (i4 << 2));
    sq = fmaf(xv.x, xv.x, sq);
    sq = fmaf(xv.y, xv.y, sq);
    sq = fmaf(xv.z, xv.z, sq);
    sq = fmaf(xv.w, xv.w, sq);
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
  if (lane == 0) sm_warp_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? sm_warp_sq[lane] : 0.0f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
    if (lane == 0) sm_inv_rms = rsqrtf(tot / static_cast<float>(H) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = sm_inv_rms;
#pragma unroll 1
  for (int b = warp; b < nb_H; b += 8) {
    const int base = (b << 7) + (lane << 2);
    const float4 xv = ld_cg_f32x4(x_ptr + base);
    float v0, v1, v2, v3;
    if (norm_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(norm_w + base));
      v0 = xv.x * (inv_rms * (add_unit ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_rms * (add_unit ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_rms * (add_unit ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_rms * (add_unit ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_rms;
      v1 = xv.y * inv_rms;
      v2 = xv.z * inv_rms;
      v3 = xv.w * inv_rms;
    }
    rot128_quantize_to_gmem(v0, v1, v2, v3, lane, xq_h_dst + b);
  }
}

// ---- Ultra-Lean Warp-Level M=1 Tile GEMV (<=48 regs, 0 B SMEM, 0 B Stack, 0 B Spill!) ----
template <int TIER_IDX, bool IS_ATXQ, bool USE_L1_ACT>
__device__ __forceinline__ float persistent_warp_gemv_tile(
    const uint8_t* __restrict__ pay_row,
    const uint16_t* __restrict__ sc_row,
    int b_begin, int b_end, int b_step, int lane,
    const PersistentAct128* __restrict__ g_xq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr float kCtrF = static_cast<float>(xq::trellis_tier_spec(TIER_IDX).center_u8);
  const int j = IS_ATXQ ? xq::atxq::adapair_row(lane) : xq::vxq::lane_row(lane);
  const int q = IS_ATXQ ? xq::atxq::adapair_slice(lane) : xq::vxq::lane_quadpair(lane);
  const int prev_lane = IS_ATXQ ? xq::atxq::prev_chain_lane(lane) : xq::vxq::prev_chain_lane(lane);

  float acc = 0.0f;
  if (b_begin < b_end) {
    xq::Tile32SoaRaw w_cur, w_nxt;
    uint16_t sc_cur = 0u, sc_nxt = 0u;
    xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(b_begin) * PB, lane, w_cur);
    sc_cur = __ldg(sc_row + b_begin * 8 + j);
#pragma unroll 1
    for (int b = b_begin; b < b_end; b += b_step) {
      if (b + b_step < b_end) {
        xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(b + b_step) * PB, lane, w_nxt);
        sc_nxt = __ldg(sc_row + (b + b_step) * 8 + j);
      }
      uint32_t qw[8];
      xq::decode_tile32_lane_soa_raw_u8<TIER_IDX>(w_cur, prev_lane, q == 0, qw);

      const PersistentAct128* act = g_xq + b;
      int32_t idot = 0;
      if constexpr (IS_ATXQ) {
#pragma unroll
        for (int st = 0; st < 8; ++st) {
          const int idx32 = ((st >> 1) << 3) + ((st & 1) << 2) + q;
          const int32_t xv = USE_L1_ACT ? act->qs[idx32] : ld_cg_s32(act->qs + idx32);
          asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
        }
      } else {
        const int4* x4 = reinterpret_cast<const int4*>(act->qs);
        const int4 x_lo = USE_L1_ACT ? x4[q] : ld_cg_s32x4(x4 + q);
        const int4 x_hi = USE_L1_ACT ? x4[4 + q] : ld_cg_s32x4(x4 + 4 + q);
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[0]), "r"(x_lo.x));
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[1]), "r"(x_lo.y));
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[2]), "r"(x_lo.z));
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[3]), "r"(x_lo.w));
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[4]), "r"(x_hi.x));
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[5]), "r"(x_hi.y));
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[6]), "r"(x_hi.z));
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[7]), "r"(x_hi.w));
      }

      const float x_sc = USE_L1_ACT ? act->scale : ld_cg_f32(&act->scale);
      const float d_xs = xq::f16_to_f32(sc_cur) * x_sc;
      acc = fmaf(static_cast<float>(idot), d_xs, acc);
      if (q == 0) {
        const float x_sa = USE_L1_ACT ? act->sum_a : ld_cg_f32(&act->sum_a);
        acc = fmaf(-kCtrF * x_sa, d_xs, acc);
      }
      w_cur = w_nxt;
      sc_cur = sc_nxt;
    }
  }
  if constexpr (IS_ATXQ) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
  } else {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
  }
  return acc;
#else
  (void)pay_row; (void)sc_row; (void)b_begin; (void)b_end; (void)b_step; (void)lane; (void)g_xq;
  return 0.0f;
#endif
}

// Architecture-aware register-safe occupancy target (`256` threads = `8` warps/CTA, strict `0 B` stack & spill):
//   - `sm_70` (Volta, no uniform register file): 4 CTAs/SM (<=64 regs) on f_bits<=2, 3 CTAs/SM (<=80 regs) on f_bits>=3.
//   - `sm_75` (Turing, hardware maxThreadsPerMultiProcessor = 1024 = 4 x 256t):
//       4 CTAs/SM (32 warps/SM, 100% SM thread cap) on lean/wide tiers, 3 CTAs/SM on heavy non-L1 fallback.
//   - `sm_80..sm_89` (Ampere/Ada): 5 CTAs/SM (40 warps/SM, <=48 regs) on lean T0.5/T1/T2 (`USE_L1_ACT=true`),
//       4 CTAs/SM (32 warps/SM, <=64 regs) on wide tiers, 3 CTAs/SM on heavy non-L1 fallback.
//   - `sm_90a+` (Hopper/Blackwell): 5 CTAs/SM on lean DET_DOWN=1, 4 CTAs/SM on T0.5..T4.0 (32 warps/SM = 4,224 warps
//       across 132 H100 SMs!), 3 CTAs/SM on non-det split-trellis tiers (`f_bits >= 1`).
template <int TIER_IDX, bool USE_L1_ACT, bool DET_DOWN>
__host__ __device__ constexpr int persistent_min_ctas_per_sm() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 750)
  return (xq::trellis_tier_spec(TIER_IDX).f_bits >= 3) ? 3 : 4;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
  return (!USE_L1_ACT && !DET_DOWN && xq::trellis_tier_spec(TIER_IDX).f_bits >= 3) ? 3 : 4;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  return (USE_L1_ACT && DET_DOWN && xq::trellis_tier_spec(TIER_IDX).f_bits == 0 &&
          xq::trellis_tier_spec(TIER_IDX).kS_c != 6)
             ? 5
             : ((!DET_DOWN && xq::trellis_tier_spec(TIER_IDX).f_bits >= 1) ? 3 : 4);
#else
  return (USE_L1_ACT && xq::trellis_tier_spec(TIER_IDX).f_bits == 0 && xq::trellis_tier_spec(TIER_IDX).kS_c != 6)
             ? 5
             : ((!USE_L1_ACT && !DET_DOWN && xq::trellis_tier_spec(TIER_IDX).f_bits >= 3) ? 3 : 4);
#endif
}

// ============================================================================================================
// Single-Launch SM-Level Persistent Megakernel (`256` threads = `8` warps/CTA, 0 B dynamic SMEM, 0 B spill!)
// ============================================================================================================
template <int TIER_IDX, bool IS_ATXQ, bool USE_L1_ACT = true, bool DET_DOWN = false>
__global__ void __launch_bounds__(256, persistent_min_ctas_per_sm<TIER_IDX, USE_L1_ACT, DET_DOWN>())
k_persistent_decode_ffn_sm80(PersistentKernelArgs args) {
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;

  __shared__ float sm_red[2][4][8];
  __shared__ float sm_warp_sq[8];
  __shared__ float sm_inv_rms;
  __shared__ int sm_cta_mt0;
  __shared__ uint32_t sm_is_last;

  // Read starting monotonic generation BEFORE any barrier is touched in this launch.
  uint32_t bar_gen = ld_acquire_gpu_u32(&args.d_bar->generation);
  __syncthreads();

  // Prologue: Layer-0 RMSNorm(x, norm_w[0]) + R_128 -> `xq_h[0]` (only runs once per launch!).
  {
    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0u) {
      if (tid == 0) st_relaxed_gpu_u32(&args.d_bar->work_dn, 0u);
      cta_rmsnorm_rot128_256t(
          args.x, args.layers[0].norm_w, args.H, args.layers[0].rms_eps,
          (args.flags & 2u) != 0u, args.d_xq_h_base, sm_warp_sq, sm_inv_rms,
          tid, tid >> 5, tid & 31);
    }
    persistent_grid_barrier(args.d_bar, bar_gen, gridDim.x, tid);
  }

#pragma unroll 1
  for (int l = 0; l < args.n_layers; ++l) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cta_id = static_cast<int>(blockIdx.x);
    const uint32_t grid_ctas = gridDim.x;
    const int nb_H = args.H >> 7;
    const int nb_I = args.I >> 7;
    const int slot = USE_L1_ACT ? l : (l & args.slot_mask);

    // ----------------------------------------------------------------------------------------------------
    // PHASE 1: Zero-Atomic Gate+Up GEMV -> L2 `d_gate`, `d_up`
    // ----------------------------------------------------------------------------------------------------
    {
      const int m_tiles_i = args.I >> 3;
      const int m_tiles_gu = m_tiles_i << 1;
      const int total_warps = static_cast<int>(grid_ctas) * 8;
      const bool dyn_q = (args.flags & 4u) != 0u;
      const uint8_t* w_gu = args.layers[l].w_gate_up;
      const uint16_t* sc_gu_base =
          reinterpret_cast<const uint16_t*>(w_gu + static_cast<size_t>(m_tiles_gu) * static_cast<size_t>(nb_H) * PB);
      const PersistentAct128* xq_h = args.d_xq_h_base + static_cast<size_t>(slot) * static_cast<size_t>(nb_H);
      const int j = IS_ATXQ ? xq::atxq::adapair_row(lane) : xq::vxq::lane_row(lane);
      const int q = IS_ATXQ ? xq::atxq::adapair_slice(lane) : xq::vxq::lane_quadpair(lane);

      int next_mt = cta_id * 8 + warp;
#pragma unroll 1
      for (;;) {
        int mt = next_mt;
        if (dyn_q) {
          if (lane == 0) mt = static_cast<int>(atomicAdd(&args.d_bar->work_gu, 1u));
          mt = __shfl_sync(0xFFFFFFFFu, mt, 0);
        } else {
          next_mt += total_warps;
        }
        if (mt >= m_tiles_gu) break;

        const uint8_t* pay_row = w_gu + static_cast<size_t>(mt) * static_cast<size_t>(nb_H) * PB;
        const uint16_t* sc_row = sc_gu_base + static_cast<size_t>(mt) * static_cast<size_t>(nb_H) * 8u;
        const float acc = persistent_warp_gemv_tile<TIER_IDX, IS_ATXQ, USE_L1_ACT>(
            pay_row, sc_row, 0, nb_H, 1, lane, xq_h);
        if (q == 0) {
          const bool is_up = (mt >= m_tiles_i);
          const int loc_mt = is_up ? (mt - m_tiles_i) : mt;
          const int row = (loc_mt << 3) + j;
          if (is_up) {
            st_relaxed_gpu_f32(args.d_up + row, acc * args.layers[l].up_scale2);
          } else {
            st_relaxed_gpu_f32(args.d_gate + row, acc * args.layers[l].gate_scale2);
          }
        }
      }
    }

    // Grid Barrier #1: Gate+Up complete, reset `work_gu = 0`.
    persistent_grid_barrier(args.d_bar, bar_gen, grid_ctas, tid, &args.d_bar->work_gu);

    // ----------------------------------------------------------------------------------------------------
    // PHASE 2: Parallel SwiGLU/GeGLU + In-Register R_128 FWHT + INT8 Quant -> `xq_i[l]`
    // ----------------------------------------------------------------------------------------------------
    {
      const int total_warps = static_cast<int>(grid_ctas) * 8;
      const int g_warp = cta_id * 8 + warp;
      const bool is_geglu = (args.flags & 1u) != 0u;
      PersistentAct128* xq_i = args.d_xq_i_base + static_cast<size_t>(slot) * static_cast<size_t>(nb_I);
#pragma unroll 1
      for (int b_i = g_warp; b_i < nb_I; b_i += total_warps) {
        const int off = (b_i << 7) + (lane << 2);
        const float4 gv = ld_cg_f32x4(args.d_gate + off);
        const float4 uv = ld_cg_f32x4(args.d_up + off);
        const float h0 = glu_activate(gv.x, uv.x, is_geglu);
        const float h1 = glu_activate(gv.y, uv.y, is_geglu);
        const float h2 = glu_activate(gv.z, uv.z, is_geglu);
        const float h3 = glu_activate(gv.w, uv.w, is_geglu);
        rot128_quantize_to_gmem(h0, h1, h2, h3, lane, xq_i + b_i);
      }
    }

    // Grid Barrier #2: `xq_i[l]` ready across GPU!
    persistent_grid_barrier(args.d_bar, bar_gen, grid_ctas, tid);

    // ----------------------------------------------------------------------------------------------------
    // PHASE 3: Down GEMV + Fused Residual Add (`x += down_out`)
    // ----------------------------------------------------------------------------------------------------
    {
      const int m_tiles_d = args.H >> 3;
      const uint8_t* w_dn = args.layers[l].w_down;
      const uint16_t* sc_dn_base =
          reinterpret_cast<const uint16_t*>(w_dn + static_cast<size_t>(m_tiles_d) * static_cast<size_t>(nb_I) * PB);
      const PersistentAct128* xq_i = args.d_xq_i_base + static_cast<size_t>(slot) * static_cast<size_t>(nb_I);
      const float dn_sc = args.layers[l].down_scale2;
      const int j = IS_ATXQ ? xq::atxq::adapair_row(lane) : xq::vxq::lane_row(lane);
      const int q = IS_ATXQ ? xq::atxq::adapair_slice(lane) : xq::vxq::lane_quadpair(lane);
      const bool dyn_q = (args.flags & 4u) != 0u;

      if constexpr (DET_DOWN) {
        const int half = warp >> 2;
        const int sub_w = warp & 3;
        int next_mt0 = cta_id * 2;
#pragma unroll 1
        for (;;) {
          if (dyn_q) {
            if (tid == 0) sm_cta_mt0 = static_cast<int>(atomicAdd(&args.d_bar->work_dn, 2u));
            __syncthreads();
          } else {
            if (tid == 0) sm_cta_mt0 = next_mt0;
            next_mt0 += static_cast<int>(grid_ctas) * 2;
            __syncthreads();
          }
          const int mt0 = sm_cta_mt0;
          if (mt0 >= m_tiles_d) break;
          const int mt = mt0 + half;
          if (mt < m_tiles_d) {
            const uint8_t* pay_row = w_dn + static_cast<size_t>(mt) * static_cast<size_t>(nb_I) * PB;
            const uint16_t* sc_row = sc_dn_base + static_cast<size_t>(mt) * static_cast<size_t>(nb_I) * 8u;
            const float acc = persistent_warp_gemv_tile<TIER_IDX, IS_ATXQ, USE_L1_ACT>(
                pay_row, sc_row, sub_w, nb_I, 4, lane, xq_i);
            if (q == 0) sm_red[half][sub_w][j] = acc;
          }
          __syncthreads();
          if (tid < 16) {
            const int h_id = tid >> 3;
            const int r_id = tid & 7;
            const int mt_out = mt0 + h_id;
            if (mt_out < m_tiles_d) {
              const float tot = sm_red[h_id][0][r_id] + sm_red[h_id][1][r_id] +
                                sm_red[h_id][2][r_id] + sm_red[h_id][3][r_id];
              const int row = (mt_out << 3) + r_id;
              const float old_x = ld_cg_f32(args.x + row);
              st_relaxed_gpu_f32(args.x + row, old_x + tot * dn_sc);
            }
          }
          __syncthreads();
        }
      } else {
        const int sk_sh = args.down_sk_shift;
        const int sk_mask = (1 << sk_sh) - 1;
        const int k_per_sk = args.k_blks_per_sk;
        const int total_tasks = m_tiles_d << sk_sh;
        const int total_warps = static_cast<int>(grid_ctas) * 8;
        int next_task = cta_id * 8 + warp;
#pragma unroll 1
        for (;;) {
          int task = next_task;
          if (dyn_q) {
            if (lane == 0) task = static_cast<int>(atomicAdd(&args.d_bar->work_dn, 1u));
            task = __shfl_sync(0xFFFFFFFFu, task, 0);
          } else {
            next_task += total_warps;
          }
          if (task >= total_tasks) break;

          const int mt = task >> sk_sh;
          const int sk = task & sk_mask;
          const int b_begin = sk * k_per_sk;
          const int b_end = min(nb_I, b_begin + k_per_sk);
          if (b_begin < b_end) {
            const uint8_t* pay_row = w_dn + static_cast<size_t>(mt) * static_cast<size_t>(nb_I) * PB;
            const uint16_t* sc_row = sc_dn_base + static_cast<size_t>(mt) * static_cast<size_t>(nb_I) * 8u;
            const float acc = persistent_warp_gemv_tile<TIER_IDX, IS_ATXQ, USE_L1_ACT>(
                pay_row, sc_row, b_begin, b_end, 1, lane, xq_i);
            if (q == 0) {
              const int row = (mt << 3) + j;
              atomicAdd(args.x + row, acc * dn_sc);
            }
          }
        }
      }
    }

    // ----------------------------------------------------------------------------------------------------
    // FUSED MASTER-BARRIER #3: Wait for all CTAs to finish `W_down`, then the SINGLE last-arriving CTA
    // immediately computes `RMSNorm(x, norm_w[l+1]) + R_128 -> xq_h[l+1]` BEFORE releasing the other G-1
    // CTAs -> eliminates the redundant inter-layer double barrier!
    // ----------------------------------------------------------------------------------------------------
    if (l + 1 < args.n_layers) {
      __syncthreads();
      const int next_l = l + 1;
      const int next_slot = USE_L1_ACT ? next_l : (next_l & args.slot_mask);
      PersistentAct128* next_xq_h = args.d_xq_h_base + static_cast<size_t>(next_slot) * static_cast<size_t>(nb_H);
      if (grid_ctas > 1u) {
        if (tid == 0) {
          const uint32_t arrived = atom_acq_rel_gpu_add_u32(&args.d_bar->arrive_count, 1u);
          sm_is_last = (arrived == grid_ctas - 1u) ? 1u : 0u;
        }
        __syncthreads();
        const uint32_t target_gen = bar_gen + 1u;
        if (sm_is_last != 0u) {
          cta_rmsnorm_rot128_256t(
              args.x, args.layers[next_l].norm_w, args.H, args.layers[next_l].rms_eps,
              (args.flags & 2u) != 0u, next_xq_h, sm_warp_sq, sm_inv_rms, tid, warp, lane);
          __syncthreads();
          if (tid == 0) {
            st_relaxed_gpu_u32(&args.d_bar->arrive_count, 0u);
            st_relaxed_gpu_u32(&args.d_bar->work_dn, 0u);
            st_release_gpu_u32(&args.d_bar->generation, target_gen);
          }
        } else if (tid == 0) {
          uint32_t cur = ld_acquire_gpu_u32(&args.d_bar->generation);
          while (cur != target_gen) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("nanosleep.u32 32;");
#endif
            cur = ld_acquire_gpu_u32(&args.d_bar->generation);
          }
        }
        bar_gen = target_gen;
        __syncthreads();
      } else {
        if (tid == 0) st_relaxed_gpu_u32(&args.d_bar->work_dn, 0u);
        cta_rmsnorm_rot128_256t(
            args.x, args.layers[next_l].norm_w, args.H, args.layers[next_l].rms_eps,
            (args.flags & 2u) != 0u, next_xq_h, sm_warp_sq, sm_inv_rms, tid, warp, lane);
        __syncthreads();
      }
    }
  }
}

// ============================================================================================================
// Occupancy-Verified Fail-Closed Launch Planner & Typed Dispatchers (Zero Global Static CUDA State)
// ============================================================================================================

inline int select_pow2_down_sk_shift(int m_tiles_d, int nb_I, int total_warps, bool deterministic, int override_sk) {
  if (deterministic || nb_I <= 4) return 0;
  if (override_sk >= 1) {
    int sh = 0;
    while ((1 << (sh + 1)) <= override_sk && (sh + 1) <= 3 && ((nb_I >> (sh + 1)) >= 4)) ++sh;
    return sh;
  }
  // Pick smallest power-of-2 Split-K in {1, 2, 4, 8} that reaches >= 1.5x total_warps (keeps >= 12 K-blocks/task):
  //   - RTX 3060 (28 SMs, 1120 warps, m_tiles_d=512): selects sk=4 (2048 tasks, 24 K-blocks/warp, low atomic contention).
  //   - H100 (132 SMs, 4224 warps, m_tiles_d=512):    selects sk=8 (4096 tasks, 12 K-blocks/warp, full 132-SM saturation).
  int best_sh = 0;
  double best_score = -1e9;
  for (int sh = 0; sh <= 3; ++sh) {
    const int sk = 1 << sh;
    if (sk > 1 && (nb_I / sk) < 12) continue;
    const int tasks = m_tiles_d * sk;
    const int waves = (tasks + total_warps - 1) / total_warps;
    const double eff = static_cast<double>(tasks) / static_cast<double>(waves * total_warps);
    const double underfill_pen = (tasks < total_warps) ? 0.25 : ((tasks < (total_warps * 3) / 2) ? 0.08 : 0.0);
    const double atomic_pen = 0.004 * static_cast<double>(sk);
    const double score = eff - underfill_pen - atomic_pen;
    if (score > best_score) {
      best_score = score;
      best_sh = sh;
    }
  }
  return best_sh;
}

template <int TIER_IDX, bool IS_ATXQ, bool USE_L1_ACT = true, bool DET_DOWN = false>
inline PersistentLaunchPlan query_persistent_launch_plan(
    int H, int I, const PersistentDecodeConfig& cfg = {}, int device = -1) {
  PersistentLaunchPlan plan{};
  if (H <= 0 || I <= 0 || (H & 127) != 0 || (I & 127) != 0) return plan;

  int dev = device;
  if (dev < 0) {
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return plan;
  }
  int sm_cnt = 0;
  if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_cnt < 1) {
    return plan;
  }
  const int eff_sms = (cfg.sm_count_override > 0) ? std::min(sm_cnt, cfg.sm_count_override) : sm_cnt;
  if (eff_sms < 1) return plan;

  constexpr int kThreads = 256;
  int max_bps = 0;
  const cudaError_t occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &max_bps, k_persistent_decode_ffn_sm80<TIER_IDX, IS_ATXQ, USE_L1_ACT, DET_DOWN>, kThreads, 0);
  if (occ_err != cudaSuccess || max_bps < 1) {
    (void)cudaGetLastError();
    return plan;
  }

  const int max_res = max_bps * eff_sms;
  const int target_bps = (cfg.max_ctas_per_sm > 0) ? std::min(max_bps, cfg.max_ctas_per_sm) : max_bps;
  const int work_tiles = std::max((I >> 3) * 2, H >> 3);
  // Strictly cap grid CTAs <= max_resident_ctas (ZERO deadlock invariant!) and <= work_tiles.
  const int grid_ctas = std::min(max_res, std::min(target_bps * eff_sms, std::max(1, work_tiles)));
  if (grid_ctas < 1 || grid_ctas > max_res) return plan;

  const int sk_sh = select_pow2_down_sk_shift(H >> 3, I >> 7, grid_ctas * 8, DET_DOWN, cfg.down_sk_override);
  plan.valid = true;
  plan.sm_count = eff_sms;
  plan.max_blocks_per_sm = max_bps;
  plan.max_resident_ctas = max_res;
  plan.grid_ctas = grid_ctas;
  plan.block_threads = kThreads;
  plan.dyn_smem_bytes = 0;
  plan.down_sk_shift = sk_sh;
  plan.down_sk = 1 << sk_sh;
  return plan;
}

template <int TIER_IDX, bool IS_ATXQ, bool USE_L1_ACT = true, bool DET_DOWN = false>
inline cudaError_t launch_persistent_decode_ffn_typed(
    cudaStream_t stream,
    const PersistentFfnLayerDesc* d_layers,
    int n_layers,
    int H,
    int I,
    float* d_x,
    const PersistentDecodeWorkspace& ws,
    const PersistentDecodeConfig& cfg = {},
    PersistentLaunchPlan* out_plan = nullptr) {
  if (!d_layers || !d_x || n_layers <= 0 || H <= 0 || I <= 0 ||
      (H & 127) != 0 || (I & 127) != 0 || ws.max_H < H || ws.max_I < I || ws.max_layer_slots < 1 ||
      (ws.max_layer_slots & (ws.max_layer_slots - 1)) != 0 ||
      !ws.d_gate || !ws.d_up || !ws.d_xq_h || !ws.d_xq_i || !ws.d_bar) {
    return cudaErrorInvalidValue;
  }
  const PersistentLaunchPlan plan =
      query_persistent_launch_plan<TIER_IDX, IS_ATXQ, USE_L1_ACT, DET_DOWN>(H, I, cfg);
  if (out_plan) *out_plan = plan;
  if (!plan.valid || plan.grid_ctas < 1 || plan.grid_ctas > plan.max_resident_ctas) {
    return cudaErrorInvalidConfiguration;
  }
  const int nb_I = I >> 7;
  PersistentKernelArgs args{};
  args.layers = d_layers;
  args.x = d_x;
  args.d_gate = ws.d_gate;
  args.d_up = ws.d_up;
  args.d_xq_h_base = ws.d_xq_h;
  args.d_xq_i_base = ws.d_xq_i;
  args.d_bar = ws.d_bar;
  args.n_layers = n_layers;
  args.H = H;
  args.I = I;
  args.slot_mask = ws.max_layer_slots - 1;
  args.down_sk_shift = plan.down_sk_shift;
  args.k_blks_per_sk = (nb_I + plan.down_sk - 1) >> plan.down_sk_shift;
  args.flags = (cfg.is_geglu ? 1u : 0u) |
               (cfg.add_unit_offset ? 2u : 0u) |
               (cfg.use_dynamic_queue ? 4u : 0u);
  k_persistent_decode_ffn_sm80<TIER_IDX, IS_ATXQ, USE_L1_ACT, DET_DOWN>
      <<<static_cast<unsigned>(plan.grid_ctas), static_cast<unsigned>(plan.block_threads), 0, stream>>>(args);
  return cudaGetLastError();
}

template <int TIER_IDX, bool IS_ATXQ>
inline cudaError_t launch_persistent_decode_ffn_tier(
    cudaStream_t stream,
    const PersistentFfnLayerDesc* d_layers,
    int n_layers,
    int H,
    int I,
    float* d_x,
    const PersistentDecodeWorkspace& ws,
    const PersistentDecodeConfig& cfg,
    PersistentLaunchPlan* out_plan) {
  const bool use_l1 = (n_layers <= ws.max_layer_slots);
  if (use_l1) {
    return cfg.deterministic_down
        ? launch_persistent_decode_ffn_typed<TIER_IDX, IS_ATXQ, true, true>(stream, d_layers, n_layers, H, I, d_x, ws, cfg, out_plan)
        : launch_persistent_decode_ffn_typed<TIER_IDX, IS_ATXQ, true, false>(stream, d_layers, n_layers, H, I, d_x, ws, cfg, out_plan);
  }
  return cfg.deterministic_down
      ? launch_persistent_decode_ffn_typed<TIER_IDX, IS_ATXQ, false, true>(stream, d_layers, n_layers, H, I, d_x, ws, cfg, out_plan)
      : launch_persistent_decode_ffn_typed<TIER_IDX, IS_ATXQ, false, false>(stream, d_layers, n_layers, H, I, d_x, ws, cfg, out_plan);
}

// Runtime GGUF type dispatcher supporting VXQ v2.1 (IDs 80..92) and ATXQ v2 (IDs 96..108).
inline cudaError_t launch_persistent_decode_ffn(
    cudaStream_t stream,
    uint32_t gguf_type,
    const PersistentFfnLayerDesc* d_layers,
    int n_layers,
    int H,
    int I,
    float* d_x,
    const PersistentDecodeWorkspace& ws,
    const PersistentDecodeConfig& cfg = {},
    PersistentLaunchPlan* out_plan = nullptr) {
  const int tid = static_cast<int>(gguf_type);
  const bool is_atxq = xq::atxq::is_atxq(tid);
  const bool is_vxq = xq::vxq::is_vxq_v2(tid);
  if (!is_atxq && !is_vxq) return cudaErrorNotSupported;
  const int tier_idx = is_atxq ? xq::atxq::tier_index(tid) : xq::vxq::tier_index(tid);

#define PERSISTENT_DISPATCH_TIER(TIDX) \
  case TIDX:                           \
    return is_atxq                     \
        ? launch_persistent_decode_ffn_tier<TIDX, true>(stream, d_layers, n_layers, H, I, d_x, ws, cfg, out_plan) \
        : launch_persistent_decode_ffn_tier<TIDX, false>(stream, d_layers, n_layers, H, I, d_x, ws, cfg, out_plan)

  switch (tier_idx) {
    PERSISTENT_DISPATCH_TIER(0);
    PERSISTENT_DISPATCH_TIER(1);
    PERSISTENT_DISPATCH_TIER(2);
    PERSISTENT_DISPATCH_TIER(3);
    PERSISTENT_DISPATCH_TIER(4);
    PERSISTENT_DISPATCH_TIER(5);
    PERSISTENT_DISPATCH_TIER(6);
    PERSISTENT_DISPATCH_TIER(7);
    PERSISTENT_DISPATCH_TIER(8);
    PERSISTENT_DISPATCH_TIER(9);
    PERSISTENT_DISPATCH_TIER(10);
    PERSISTENT_DISPATCH_TIER(11);
    PERSISTENT_DISPATCH_TIER(12);
    default: return cudaErrorNotSupported;
  }
#undef PERSISTENT_DISPATCH_TIER
}

#endif  // __CUDACC__

}  // namespace axd::kern::persistent
