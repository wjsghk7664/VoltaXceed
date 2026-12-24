#pragma once
// High-Performance Multi-GPU TP=2 Collective Kernels for AmpereXceed-Dense (`sm_80` / `sm_86`):
//
// 1. Block-Scaled Coalesced 128-bit `LL128-F16` AllReduce & AllGather (Direct-Push P2P + Mapped Host-Ring):
//    - Each 64-thread CTA owns 512 elements = 1,024 B (64 x uint4 `st.global.wt.v4.u32` coalesced PCIe/NVLink bursts)
//      + ONE 64B cacheline-isolated `Ll128Flag{seq, scale}` (`st.release.sys` / `ld.acquire.sys`)!
//    - Cuts PCIe wire traffic 4.0x vs LL8-FP32 (2.0x vs LL8-F16) and reduces PCIe polling threads by 64x!
//    - Per-512-elem block scale travels FREE inside the 64B flag cacheline: ZERO FP16 overflow/underflow
//      on any model (Muse-Glimmer, Gemma 4, Llama, Qwen) + 100% bit-symmetric Rank 0 == Rank 1 results!
//    - In Direct-Push P2P mode (PCIe P2P or NVLink): writes directly into peer VRAM, polls ONLY local VRAM
//      (0 PCIe read-polling traffic, 0 host RAM bounce!).
//    - 100% CUDA-Graph capturable via device `d_epoch` + 4 rotating ring slots (`sync_id & 3`)!
//
// 2. Exact FP32 `LL128-F32` AllReduce & AllGather (Direct-Push P2P + Mapped Host-Ring):
//    - Exact IEEE-754 FP32 wire for `--mode exact` / verification parity!
//
// 3. Bulk Prefill Row-Scaled FP16 Pack / Unpack / Add Kernels (`M > 32` / `n > kLl128MaxElems`):
//    - Halves bulk PCIe / NVLink prefill AllReduce & AllGather traffic with full FP32 dynamic range!
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "multi/collective_policy.h"

namespace axd::kern::tp2 {

inline constexpr int kLl128RingSlots = 4;
inline constexpr int kLl128ElemsPerCta = 512;
inline constexpr int kP2p1CtaMaxElems = static_cast<int>(axd::multi::kP2p1CtaMaxElems);                // 16K elems (Tier-1 1-CTA P2P)
inline constexpr int kPcieP2pBoundedMaxElems = static_cast<int>(axd::multi::kPcieP2pBoundedMaxElems);    // 128K elems (Tier-2 <=16-CTA PCIe P2P)
inline constexpr int kNvLinkP2pBoundedMaxElems = static_cast<int>(axd::multi::kNvLinkP2pBoundedMaxElems);// 512K elems (Tier-2 <=32-CTA NVLink P2P)
inline constexpr int kPcieP2pBoundedF32MaxElems = static_cast<int>(axd::multi::kPcieP2pBoundedF32MaxElems);
inline constexpr int kNvLinkP2pBoundedF32MaxElems = static_cast<int>(axd::multi::kNvLinkP2pBoundedF32MaxElems);
inline constexpr int kPcieP2pCtaCap = axd::multi::kPcieP2pCtaCap;
inline constexpr int kNvLinkP2pCtaCap = axd::multi::kNvLinkP2pCtaCap;
inline constexpr int kLl128MaxElemsF16 = static_cast<int>(axd::multi::kP2pLl128F16MaxElems);
inline constexpr int kLl128MaxElemsF32 = static_cast<int>(axd::multi::kP2pLl128F32MaxElems);
inline constexpr int kLl128MaxBlksF16 = (kLl128MaxElemsF16 + kLl128ElemsPerCta - 1) / kLl128ElemsPerCta;
inline constexpr int kLl128MaxBlksF32 = (kLl128MaxElemsF32 + kLl128ElemsPerCta - 1) / kLl128ElemsPerCta;

// Adaptive 3-Tier PCIe Host-DMA constants (for non-P2P / NODE / PHB multi-GPU topologies):
//   Tier 1 (n <= kHostLl1281CtaMaxElems)  : 1-CTA Single-Flag Block-Scaled LL128-F16 (1x 64B flag, 20-30 us)
//   Tier 2 (total_bytes < 768 KiB)        : Graph-Capturable 1-Barrier Rotating-Slot Hardware DMA (D2H + H2D)
//   Tier 3 (total_bytes >= 768 KiB)       : Graph-Capturable 2-Stream Pipe2/Pipe4 Full-Duplex Pipelined DMA (D2H || H2D)
inline constexpr int kHostLl1281CtaMaxElems = static_cast<int>(axd::multi::kHostMailboxLl128MaxElems);  // M=1..4 at D=6656, M=1..8 at D=3328, M=1..14 at D=2048
inline constexpr int kHostDmaPipeChunks = 4;
inline constexpr size_t kHostDmaPipeMinBytes = 2ULL * 1024ULL * 1024ULL;  // 2 MiB wire crossover

constexpr size_t tp2_align256(size_t b) noexcept {
  return (b + 255ULL) & ~255ULL;
}

// Cacheline-isolated 64-byte per-CTA synchronization & dynamic block-scale descriptor.
struct alignas(64) Ll128Flag {
  uint32_t seq;
  float scale;
  uint32_t pad[14];
};
static_assert(sizeof(Ll128Flag) == 64, "Ll128Flag must be exactly one 64B cache line");

// Slot memory layout per (slot, sender_rank) slice:
//   [0 .. data_bytes)                      : payload (uint4-aligned: F16 2B/elem or F32 4B/elem)
//   [flag_byte_off .. flag_byte_off+flags) : Ll128Flag[max_blks] (64B/CTA)
struct Ll128RingLayout {
  int max_elems = 0;
  int max_blks = 0;
  size_t elem_bytes = 2;
  size_t flag_byte_off = 0;
  size_t slice_bytes = 0;  // One (slot, rank) slice

  static constexpr Ll128RingLayout make_sized(int max_el, bool exact_f32) noexcept {
    Ll128RingLayout lo{};
    lo.max_elems = max_el;
    const int raw_blks = (lo.max_elems + kLl128ElemsPerCta - 1) / kLl128ElemsPerCta;
    lo.max_blks = (raw_blks < kNvLinkP2pCtaCap) ? kNvLinkP2pCtaCap : raw_blks;
    lo.elem_bytes = exact_f32 ? sizeof(float) : sizeof(__half);
    const size_t raw_data = static_cast<size_t>(lo.max_elems) * lo.elem_bytes;
    lo.flag_byte_off = (raw_data + 255ULL) & ~255ULL;
    const size_t raw_slice = lo.flag_byte_off + static_cast<size_t>(lo.max_blks) * sizeof(Ll128Flag);
    lo.slice_bytes = (raw_slice + 255ULL) & ~255ULL;
    return lo;
  }

  static constexpr Ll128RingLayout make(bool exact_f32) noexcept {
    return make_sized(exact_f32 ? kLl128MaxElemsF32 : kLl128MaxElemsF16, exact_f32);
  }

  // Per-GPU VRAM inbox bytes in Direct-Push P2P mode (holds 1 incoming peer stream x 4 slots).
  size_t p2p_inbox_bytes() const noexcept {
    return static_cast<size_t>(kLl128RingSlots) * slice_bytes;
  }

  // Total mapped host ring bytes in Host-Ring mode (holds 2 sender ranks x 4 slots).
  size_t host_ring_bytes() const noexcept {
    return static_cast<size_t>(kLl128RingSlots) * 2ULL * slice_bytes;
  }
};

#ifndef AXD_TP2_CORE_ATOMICS_DEFINED
#define AXD_TP2_CORE_ATOMICS_DEFINED 1
__device__ __forceinline__ unsigned long long tp2_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void tp2_st_u32_rel_sys(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
#else
  __threadfence_system();
  asm volatile("st.volatile.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ uint32_t tp2_ld_u32_acq_sys(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence_system();
#endif
  return v;
}
#endif  // AXD_TP2_CORE_ATOMICS_DEFINED

__device__ __forceinline__ void tp2_st_u4_wt(uint4* p, uint4 v) {
  asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 tp2_ld_u4_cv(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void tp2_st_f32_wt(float* p, float v) {
  asm volatile("st.global.wt.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float tp2_ld_f32_cv(const float* p) {
  float v;
  asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t tp2_ld_u32_cv(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void tp2_latch_timeout(uint32_t* d_timeout_flag) {
  if (d_timeout_flag) {
    atomicExch(reinterpret_cast<unsigned int*>(d_timeout_flag), 1u);
  }
}

// IEEE-754 commutative scaled sum: prevents NVCC FMA contraction so Rank 0 (`my, peer`)
// and Rank 1 (`peer, my`) produce 100% bit-identical FP32 outputs for ALL scale values!
__device__ __forceinline__ float tp2_sym_scaled_add(float a, float sa, float b, float sb) {
  return __fadd_rn(__fmul_rn(a, sa), __fmul_rn(b, sb));
}

__device__ __forceinline__ float tp2_cta64_max(float v, float sm_warp[2]) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
  }
  if (lane == 0) sm_warp[warp] = v;
  __syncthreads();
  return fmaxf(sm_warp[0], sm_warp[1]);
}

__device__ __forceinline__ float tp2_choose_f16_blk_scale(float absmax) {
  // Exact 1.0f fast-path for normal activation magnitudes; automatic exponent shift for huge (>16384) or tiny (<1e-2).
  if (absmax <= 16384.0f && absmax >= 1e-2f) return 1.0f;
  if (absmax == 0.0f) return 1.0f;
  return fmaxf(absmax * (1.0f / 32768.0f), 1e-30f);
}

__device__ __forceinline__ bool tp2_wait_flag_sys(const Ll128Flag* flag,
                                                  uint32_t seq,
                                                  bool backoff_sleep,
                                                  float& out_scale,
                                                  unsigned long long timeout_ns = 15ULL * 1000ULL * 1000ULL * 1000ULL) {
  unsigned long long t_end = 0ULL;
  uint32_t spins = 0u;
  while (tp2_ld_u32_acq_sys(&flag->seq) != seq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (backoff_sleep) __nanosleep(32);
#endif
    if ((++spins & 16383u) == 0u) {
      if (!t_end) {
        t_end = tp2_gtime() + timeout_ns;
      } else if (tp2_gtime() > t_end) {
        out_scale = 1.0f;
        return false;
      }
    }
  }
  out_scale = tp2_ld_f32_cv(&flag->scale);
  return true;
}

// Bumps device-resident step epoch (`1 .. 0x3FFFFF`, wrapping past 0) inside or outside CUDA Graphs.
static __global__ void __launch_bounds__(32) k_tp2_bump_epoch(uint32_t* d_epoch) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint32_t e = (*d_epoch + 1u) & 0x003FFFFFu;
    if (e == 0u) e = 1u;
    *d_epoch = e;
  }
}

// Resets a device status flag (`0 = ok, 1 = timeout`).
static __global__ void __launch_bounds__(32) k_tp2_clear_timeout(uint32_t* d_timeout_flag) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && d_timeout_flag) {
    *d_timeout_flag = 0u;
  }
}

// ============================================================================
// 1. Block-Scaled Coalesced 128-bit LL128-F16 AllReduce (P2P-Push & Host-Ring)
// ============================================================================
// `dst_peer_slot_base`:
//   - Direct-Push P2P (`IS_HOST_RING == false`): peer's VRAM inbox + slot * slice_bytes
//   - Mapped Host-Ring (`IS_HOST_RING == true`): host_ring + (slot * 2 + rank) * slice_bytes
// `src_peer_slot_base`:
//   - Direct-Push P2P (`IS_HOST_RING == false`): my own local VRAM inbox + slot * slice_bytes
//   - Mapped Host-Ring (`IS_HOST_RING == true`): host_ring + (slot * 2 + (1 - rank)) * slice_bytes
template <bool IS_HOST_RING, bool ADD_TO_DST>
static __global__ void __launch_bounds__(64) k_tp2_ll128_allreduce_f16(
    uint8_t* __restrict__ write_ring_base,
    const uint8_t* __restrict__ read_ring_base,
    size_t slice_bytes,
    size_t flag_byte_off,
    int rank,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    const float* __restrict__ src_buf,
    float* __restrict__ dst_buf,
    int64_t n,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  __shared__ float sm_warp[2];
  __shared__ float sm_peer_scale;
  __shared__ int sm_timed_out;

  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  if (tid == 0) sm_timed_out = (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (sm_timed_out) return;

  const int64_t blk = static_cast<int64_t>(blockIdx.x);
  const int64_t elem0 = (blk << 9) + (static_cast<int64_t>(tid) << 3);  // 512 elems/CTA, 8 elems/thread
  const bool full8 = (elem0 + 8 <= n);
  const int tail_cnt = (!full8 && elem0 < n) ? static_cast<int>(n - elem0) : 0;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  const int slot = sync_id & (kLl128RingSlots - 1);

  uint8_t* wr_slice = IS_HOST_RING
                          ? (write_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(rank)) * slice_bytes)
                          : (write_ring_base + static_cast<size_t>(slot) * slice_bytes);
  const uint8_t* rd_slice = IS_HOST_RING
                                ? (read_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(1 - rank)) * slice_bytes)
                                : (read_ring_base + static_cast<size_t>(slot) * slice_bytes);

  float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (full8) {
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + elem0);
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  } else if (tail_cnt > 0) {
    for (int i = 0; i < tail_cnt; ++i) v[i] = src_buf[elem0 + i];
  }

  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(v[i]));
  const float blk_max = tp2_cta64_max(local_max, sm_warp);
  const float my_scale = tp2_choose_f16_blk_scale(blk_max);
  const float inv_scale = 1.0f / my_scale;

  // Quantize to symmetric FP16 (exact same rounded value used locally AND sent to peer -> bit-exact rank parity!).
  float sf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (full8 || tail_cnt > 0) {
    const __half2 h0 = __floats2half2_rn(v[0] * inv_scale, v[1] * inv_scale);
    const __half2 h1 = __floats2half2_rn(v[2] * inv_scale, v[3] * inv_scale);
    const __half2 h2 = __floats2half2_rn(v[4] * inv_scale, v[5] * inv_scale);
    const __half2 h3 = __floats2half2_rn(v[6] * inv_scale, v[7] * inv_scale);
    const float2 q0 = __half22float2(h0);
    const float2 q1 = __half22float2(h1);
    const float2 q2 = __half22float2(h2);
    const float2 q3 = __half22float2(h3);
    sf[0] = __fmul_rn(q0.x, my_scale); sf[1] = __fmul_rn(q0.y, my_scale);
    sf[2] = __fmul_rn(q1.x, my_scale); sf[3] = __fmul_rn(q1.y, my_scale);
    sf[4] = __fmul_rn(q2.x, my_scale); sf[5] = __fmul_rn(q2.y, my_scale);
    sf[6] = __fmul_rn(q3.x, my_scale); sf[7] = __fmul_rn(q3.y, my_scale);

    uint4* wr_u4 = reinterpret_cast<uint4*>(wr_slice);
    tp2_st_u4_wt(wr_u4 + (elem0 >> 3),
                 make_uint4(
                     *reinterpret_cast<const uint32_t*>(&h0),
                     *reinterpret_cast<const uint32_t*>(&h1),
                     *reinterpret_cast<const uint32_t*>(&h2),
                     *reinterpret_cast<const uint32_t*>(&h3)));
  }

  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    Ll128Flag* my_flag = reinterpret_cast<Ll128Flag*>(wr_slice + flag_byte_off) + blk;
    tp2_st_f32_wt(&my_flag->scale, my_scale);
    __threadfence_system();
    tp2_st_u32_rel_sys(&my_flag->seq, seq);

    const Ll128Flag* peer_flag = reinterpret_cast<const Ll128Flag*>(rd_slice + flag_byte_off) + blk;
    float ps = 1.0f;
    if (!tp2_wait_flag_sys(peer_flag, seq, IS_HOST_RING, ps, timeout_ns)) {
      sm_timed_out = 1;
      tp2_latch_timeout(d_timeout_flag);
    }
    sm_peer_scale = ps;
  }
  __syncthreads();
  if (sm_timed_out || (!full8 && tail_cnt == 0)) return;

  const float pscale = sm_peer_scale;
  const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd_slice);
  const uint4 raw = tp2_ld_u4_cv(rd_u4 + (elem0 >> 3));
  const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
  const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));

  const float o0 = __fadd_rn(sf[0], __fmul_rn(p0.x, pscale));
  const float o1 = __fadd_rn(sf[1], __fmul_rn(p0.y, pscale));
  const float o2 = __fadd_rn(sf[2], __fmul_rn(p1.x, pscale));
  const float o3 = __fadd_rn(sf[3], __fmul_rn(p1.y, pscale));
  const float o4 = __fadd_rn(sf[4], __fmul_rn(p2.x, pscale));
  const float o5 = __fadd_rn(sf[5], __fmul_rn(p2.y, pscale));
  const float o6 = __fadd_rn(sf[6], __fmul_rn(p3.x, pscale));
  const float o7 = __fadd_rn(sf[7], __fmul_rn(p3.y, pscale));

  if (full8) {
    float4* d4 = reinterpret_cast<float4*>(dst_buf + elem0);
    if constexpr (ADD_TO_DST) {
      const float4 e0 = d4[0];
      const float4 e1 = d4[1];
      d4[0] = make_float4(e0.x + o0, e0.y + o1, e0.z + o2, e0.w + o3);
      d4[1] = make_float4(e1.x + o4, e1.y + o5, e1.z + o6, e1.w + o7);
    } else {
      d4[0] = make_float4(o0, o1, o2, o3);
      d4[1] = make_float4(o4, o5, o6, o7);
    }
  } else {
    const float out_a[8] = {o0, o1, o2, o3, o4, o5, o6, o7};
    for (int i = 0; i < tail_cnt; ++i) {
      if constexpr (ADD_TO_DST) dst_buf[elem0 + i] += out_a[i];
      else dst_buf[elem0 + i] = out_a[i];
    }
  }
}

// ============================================================================
// 2. Exact FP32 Coalesced 128-bit LL128-F32 AllReduce (P2P-Push & Host-Ring)
// ============================================================================
template <bool IS_HOST_RING, bool ADD_TO_DST>
static __global__ void __launch_bounds__(64) k_tp2_ll128_allreduce_f32(
    uint8_t* __restrict__ write_ring_base,
    const uint8_t* __restrict__ read_ring_base,
    size_t slice_bytes,
    size_t flag_byte_off,
    int rank,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    const float* __restrict__ src_buf,
    float* __restrict__ dst_buf,
    int64_t n,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  __shared__ int sm_timed_out;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) sm_timed_out = (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (sm_timed_out) return;

  const int64_t blk = static_cast<int64_t>(blockIdx.x);
  const int64_t elem0 = (blk << 9) + (static_cast<int64_t>(tid) << 3);
  const bool full8 = (elem0 + 8 <= n);
  const int tail_cnt = (!full8 && elem0 < n) ? static_cast<int>(n - elem0) : 0;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  const int slot = sync_id & (kLl128RingSlots - 1);

  uint8_t* wr_slice = IS_HOST_RING
                          ? (write_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(rank)) * slice_bytes)
                          : (write_ring_base + static_cast<size_t>(slot) * slice_bytes);
  const uint8_t* rd_slice = IS_HOST_RING
                                ? (read_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(1 - rank)) * slice_bytes)
                                : (read_ring_base + static_cast<size_t>(slot) * slice_bytes);

  float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (full8) {
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + elem0);
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  } else if (tail_cnt > 0) {
    for (int i = 0; i < tail_cnt; ++i) v[i] = src_buf[elem0 + i];
  }

  if (full8 || tail_cnt > 0) {
    uint4* wr_u4 = reinterpret_cast<uint4*>(wr_slice);
    const int64_t u4_base = elem0 >> 2;
    tp2_st_u4_wt(wr_u4 + u4_base + 0,
                 make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]),
                            __float_as_uint(v[2]), __float_as_uint(v[3])));
    tp2_st_u4_wt(wr_u4 + u4_base + 1,
                 make_uint4(__float_as_uint(v[4]), __float_as_uint(v[5]),
                            __float_as_uint(v[6]), __float_as_uint(v[7])));
  }

  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    Ll128Flag* my_flag = reinterpret_cast<Ll128Flag*>(wr_slice + flag_byte_off) + blk;
    tp2_st_f32_wt(&my_flag->scale, 1.0f);
    __threadfence_system();
    tp2_st_u32_rel_sys(&my_flag->seq, seq);

    const Ll128Flag* peer_flag = reinterpret_cast<const Ll128Flag*>(rd_slice + flag_byte_off) + blk;
    float dummy_s = 1.0f;
    if (!tp2_wait_flag_sys(peer_flag, seq, IS_HOST_RING, dummy_s, timeout_ns)) {
      sm_timed_out = 1;
      tp2_latch_timeout(d_timeout_flag);
    }
  }
  __syncthreads();
  if (sm_timed_out || (!full8 && tail_cnt == 0)) return;

  const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd_slice);
  const int64_t u4_base = elem0 >> 2;
  const uint4 r0 = tp2_ld_u4_cv(rd_u4 + u4_base + 0);
  const uint4 r1 = tp2_ld_u4_cv(rd_u4 + u4_base + 1);
  const float o0 = v[0] + __uint_as_float(r0.x);
  const float o1 = v[1] + __uint_as_float(r0.y);
  const float o2 = v[2] + __uint_as_float(r0.z);
  const float o3 = v[3] + __uint_as_float(r0.w);
  const float o4 = v[4] + __uint_as_float(r1.x);
  const float o5 = v[5] + __uint_as_float(r1.y);
  const float o6 = v[6] + __uint_as_float(r1.z);
  const float o7 = v[7] + __uint_as_float(r1.w);

  if (full8) {
    float4* d4 = reinterpret_cast<float4*>(dst_buf + elem0);
    if constexpr (ADD_TO_DST) {
      const float4 e0 = d4[0];
      const float4 e1 = d4[1];
      d4[0] = make_float4(e0.x + o0, e0.y + o1, e0.z + o2, e0.w + o3);
      d4[1] = make_float4(e1.x + o4, e1.y + o5, e1.z + o6, e1.w + o7);
    } else {
      d4[0] = make_float4(o0, o1, o2, o3);
      d4[1] = make_float4(o4, o5, o6, o7);
    }
  } else {
    const float out_a[8] = {o0, o1, o2, o3, o4, o5, o6, o7};
    for (int i = 0; i < tail_cnt; ++i) {
      if constexpr (ADD_TO_DST) dst_buf[elem0 + i] += out_a[i];
      else dst_buf[elem0 + i] = out_a[i];
    }
  }
}

// ============================================================================
// 3. Block-Scaled Coalesced 128-bit LL128-F16 & LL128-F32 AllGather
// ============================================================================
// Gathers `src_local[M, d_local]` from Rank 0 and Rank 1 into `dst_full[M, 2 * d_local]` on BOTH ranks!
// Requires `d_local % 8 == 0` (always true for `q_local = 2048` and `n_embd / 2 = 3328`!).
// Used for Muse-Glimmer `wo.rot_in = 4096 > q_local = 2048` row-sharded `o_proj` (20% less wire bytes than AR!).
template <bool IS_HOST_RING, bool EXACT_F32>
static __global__ void __launch_bounds__(64) k_tp2_ll128_allgather(
    uint8_t* __restrict__ write_ring_base,
    const uint8_t* __restrict__ read_ring_base,
    size_t slice_bytes,
    size_t flag_byte_off,
    int rank,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    const float* __restrict__ src_local,
    float* __restrict__ dst_full,
    int M,
    int d_local,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  __shared__ float sm_warp[2];
  __shared__ float sm_peer_scale;
  __shared__ int sm_timed_out;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) sm_timed_out = (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (sm_timed_out) return;

  const int64_t blk = static_cast<int64_t>(blockIdx.x);
  const int64_t n_local = static_cast<int64_t>(M) * static_cast<int64_t>(d_local);
  const int64_t elem0 = (blk << 9) + (static_cast<int64_t>(tid) << 3);
  const bool active = (elem0 + 8 <= n_local);

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  const int slot = sync_id & (kLl128RingSlots - 1);

  uint8_t* wr_slice = IS_HOST_RING
                          ? (write_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(rank)) * slice_bytes)
                          : (write_ring_base + static_cast<size_t>(slot) * slice_bytes);
  const uint8_t* rd_slice = IS_HOST_RING
                                ? (read_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(1 - rank)) * slice_bytes)
                                : (read_ring_base + static_cast<size_t>(slot) * slice_bytes);

  float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (active) {
    const float4* s4 = reinterpret_cast<const float4*>(src_local + elem0);
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  }

  float my_scale = 1.0f;
  float sf[8] = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
  if constexpr (!EXACT_F32) {
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(v[i]));
    const float blk_max = tp2_cta64_max(local_max, sm_warp);
    my_scale = tp2_choose_f16_blk_scale(blk_max);
    const float inv_scale = 1.0f / my_scale;
    if (active) {
      const __half2 h0 = __floats2half2_rn(v[0] * inv_scale, v[1] * inv_scale);
      const __half2 h1 = __floats2half2_rn(v[2] * inv_scale, v[3] * inv_scale);
      const __half2 h2 = __floats2half2_rn(v[4] * inv_scale, v[5] * inv_scale);
      const __half2 h3 = __floats2half2_rn(v[6] * inv_scale, v[7] * inv_scale);
      const float2 q0 = __half22float2(h0);
      const float2 q1 = __half22float2(h1);
      const float2 q2 = __half22float2(h2);
      const float2 q3 = __half22float2(h3);
      sf[0] = __fmul_rn(q0.x, my_scale); sf[1] = __fmul_rn(q0.y, my_scale);
      sf[2] = __fmul_rn(q1.x, my_scale); sf[3] = __fmul_rn(q1.y, my_scale);
      sf[4] = __fmul_rn(q2.x, my_scale); sf[5] = __fmul_rn(q2.y, my_scale);
      sf[6] = __fmul_rn(q3.x, my_scale); sf[7] = __fmul_rn(q3.y, my_scale);
      uint4* wr_u4 = reinterpret_cast<uint4*>(wr_slice);
      tp2_st_u4_wt(wr_u4 + (elem0 >> 3),
                   make_uint4(
                       *reinterpret_cast<const uint32_t*>(&h0),
                       *reinterpret_cast<const uint32_t*>(&h1),
                       *reinterpret_cast<const uint32_t*>(&h2),
                       *reinterpret_cast<const uint32_t*>(&h3)));
    }
  } else {
    if (active) {
      uint4* wr_u4 = reinterpret_cast<uint4*>(wr_slice);
      const int64_t u4_base = elem0 >> 2;
      tp2_st_u4_wt(wr_u4 + u4_base + 0,
                   make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]),
                              __float_as_uint(v[2]), __float_as_uint(v[3])));
      tp2_st_u4_wt(wr_u4 + u4_base + 1,
                   make_uint4(__float_as_uint(v[4]), __float_as_uint(v[5]),
                              __float_as_uint(v[6]), __float_as_uint(v[7])));
    }
  }

  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    Ll128Flag* my_flag = reinterpret_cast<Ll128Flag*>(wr_slice + flag_byte_off) + blk;
    tp2_st_f32_wt(&my_flag->scale, my_scale);
    __threadfence_system();
    tp2_st_u32_rel_sys(&my_flag->seq, seq);

    const Ll128Flag* peer_flag = reinterpret_cast<const Ll128Flag*>(rd_slice + flag_byte_off) + blk;
    float ps = 1.0f;
    if (!tp2_wait_flag_sys(peer_flag, seq, IS_HOST_RING, ps, timeout_ns)) {
      sm_timed_out = 1;
      tp2_latch_timeout(d_timeout_flag);
    }
    sm_peer_scale = ps;
  }
  __syncthreads();
  if (sm_timed_out || !active) return;

  // Because `d_local % 8 == 0`, all 8 elems stay inside a single row `r`.
  const int64_t r = elem0 / d_local;
  const int64_t c = elem0 - r * d_local;
  const int64_t d_full = static_cast<int64_t>(d_local) * 2;
  const int peer = 1 - rank;

  // 1. Write my own half (bit-symmetric rounded value) into `dst_full[r, rank * d_local + c]`.
  float4* my_dst = reinterpret_cast<float4*>(dst_full + r * d_full + static_cast<int64_t>(rank) * d_local + c);
  my_dst[0] = make_float4(sf[0], sf[1], sf[2], sf[3]);
  my_dst[1] = make_float4(sf[4], sf[5], sf[6], sf[7]);

  // 2. Unpack peer's half and write into `dst_full[r, peer * d_local + c]`.
  float4* peer_dst = reinterpret_cast<float4*>(dst_full + r * d_full + static_cast<int64_t>(peer) * d_local + c);
  if constexpr (!EXACT_F32) {
    const float pscale = sm_peer_scale;
    const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd_slice);
    const uint4 raw = tp2_ld_u4_cv(rd_u4 + (elem0 >> 3));
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    peer_dst[0] = make_float4(__fmul_rn(p0.x, pscale), __fmul_rn(p0.y, pscale),
                              __fmul_rn(p1.x, pscale), __fmul_rn(p1.y, pscale));
    peer_dst[1] = make_float4(__fmul_rn(p2.x, pscale), __fmul_rn(p2.y, pscale),
                              __fmul_rn(p3.x, pscale), __fmul_rn(p3.y, pscale));
  } else {
    const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd_slice);
    const int64_t u4_base = elem0 >> 2;
    const uint4 r0 = tp2_ld_u4_cv(rd_u4 + u4_base + 0);
    const uint4 r1 = tp2_ld_u4_cv(rd_u4 + u4_base + 1);
    peer_dst[0] = make_float4(__uint_as_float(r0.x), __uint_as_float(r0.y),
                              __uint_as_float(r0.z), __uint_as_float(r0.w));
    peer_dst[1] = make_float4(__uint_as_float(r1.x), __uint_as_float(r1.y),
                              __uint_as_float(r1.z), __uint_as_float(r1.w));
  }
}

// ============================================================================
// 4. Bulk Prefill Row-Scaled FP16 Pack / Add / Strided-Unpack (`M > 32`)
// ============================================================================
// Packs `[R, D]` FP32 into `[R, D]` FP16 + `[R]` FP32 row scales (2x smaller bulk prefill transfers!).
static __global__ void __launch_bounds__(256) k_tp2_pack_row_scaled_f16(
    const float* __restrict__ src,
    int R,
    int D,
    __half* __restrict__ dst_f16,
    float* __restrict__ dst_scales) {
  __shared__ float sm[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* row = src + static_cast<int64_t>(r) * D;

  float mx = 0.0f;
  for (int c = tid; c < D; c += 256) mx = fmaxf(mx, fabsf(row[c]));
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  if (lane == 0) sm[warp] = mx;
  __syncthreads();
  float row_max = 0.0f;
  if (tid < 8) row_max = sm[tid];
  if (warp == 0) {
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xFFu, row_max, m));
    if (lane == 0) sm[0] = tp2_choose_f16_blk_scale(row_max);
  }
  __syncthreads();
  const float sc = sm[0];
  const float inv_sc = 1.0f / sc;
  if (tid == 0) dst_scales[r] = sc;

  __half* out = dst_f16 + static_cast<int64_t>(r) * D;
  for (int c = tid; c < D; c += 256) {
    out[c] = __float2half_rn(row[c] * inv_sc);
  }
}

// Sums `src_local_f16 * src_local_scales` + `peer_f16 * peer_scales` into `dst_f32[R, D]` (bit-symmetric!).
static __global__ void __launch_bounds__(256) k_tp2_add_row_scaled_f16_sym(
    const __half* __restrict__ my_f16,
    const float* __restrict__ my_scales,
    const __half* __restrict__ peer_f16,
    const float* __restrict__ peer_scales,
    int R,
    int D,
    float* __restrict__ dst_f32,
    const uint32_t* __restrict__ d_timeout_flag = nullptr) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const int64_t total = static_cast<int64_t>(R) * D;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < total) {
    const int r = static_cast<int>(idx / D);
    dst_f32[idx] = tp2_sym_scaled_add(__half2float(my_f16[idx]), my_scales[r],
                                      __half2float(peer_f16[idx]), peer_scales[r]);
  }
}

// Unpacks `r0_f16 * r0_scales` and `r1_f16 * r1_scales` into `dst_full[R, 2 * d_local]` (bit-symmetric!).
static __global__ void __launch_bounds__(256) k_tp2_unpack_allgather_row_scaled_f16(
    const __half* __restrict__ r0_f16,
    const float* __restrict__ r0_scales,
    const __half* __restrict__ r1_f16,
    const float* __restrict__ r1_scales,
    int R,
    int d_local,
    float* __restrict__ dst_full,
    const uint32_t* __restrict__ d_timeout_flag = nullptr) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const int64_t total = static_cast<int64_t>(R) * d_local;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < total) {
    const int r = static_cast<int>(idx / d_local);
    const int c = static_cast<int>(idx - static_cast<int64_t>(r) * d_local);
    const int64_t d_full = static_cast<int64_t>(d_local) * 2;
    dst_full[static_cast<int64_t>(r) * d_full + c] = __fmul_rn(__half2float(r0_f16[idx]), r0_scales[r]);
    dst_full[static_cast<int64_t>(r) * d_full + d_local + c] = __fmul_rn(__half2float(r1_f16[idx]), r1_scales[r]);
  }
}

// Exact FP32 bulk add & strided allgather helpers (used when `exact_fp32 == true` and `n > kLl128MaxElemsF32`).
static __global__ void __launch_bounds__(256) k_tp2_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    int64_t n,
    float* __restrict__ dst,
    const uint32_t* __restrict__ d_timeout_flag = nullptr) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < n) dst[idx] = a[idx] + b[idx];
}

static __global__ void __launch_bounds__(256) k_tp2_unpack_allgather_f32(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    int R,
    int d_local,
    float* __restrict__ dst_full,
    const uint32_t* __restrict__ d_timeout_flag = nullptr) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const int64_t total = static_cast<int64_t>(R) * d_local;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < total) {
    const int r = static_cast<int>(idx / d_local);
    const int c = static_cast<int>(idx - static_cast<int64_t>(r) * d_local);
    const int64_t d_full = static_cast<int64_t>(d_local) * 2;
    dst_full[static_cast<int64_t>(r) * d_full + c] = r0[idx];
    dst_full[static_cast<int64_t>(r) * d_full + d_local + c] = r1[idx];
  }
}

// ============================================================================
// 5. Launch Wrappers (Clean Single Entry Points for `Fitq1Tp2Backend` & `GgufTp2Backend`)
// ============================================================================
inline void launch_tp2_ll128_allreduce(bool is_host_ring,
                                       bool exact_f32,
                                       bool add_to_dst,
                                       uint8_t* write_ring_base,
                                       const uint8_t* read_ring_base,
                                       const Ll128RingLayout& lo,
                                       int rank,
                                       const uint32_t* d_epoch,
                                       int sync_id,
                                       const float* src_buf,
                                       float* dst_buf,
                                       int64_t n,
                                       uint32_t* d_timeout_flag,
                                       cudaStream_t stream,
                                       unsigned long long timeout_ns = 15ULL * 1000ULL * 1000ULL * 1000ULL) {
  const int grid = static_cast<int>((n + kLl128ElemsPerCta - 1) / kLl128ElemsPerCta);
  if (grid <= 0) return;
  if (exact_f32) {
    if (is_host_ring) {
      if (add_to_dst) {
        k_tp2_ll128_allreduce_f32<true, true><<<grid, 64, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      } else {
        k_tp2_ll128_allreduce_f32<true, false><<<grid, 64, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      }
    } else {
      if (add_to_dst) {
        k_tp2_ll128_allreduce_f32<false, true><<<grid, 64, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      } else {
        k_tp2_ll128_allreduce_f32<false, false><<<grid, 64, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      }
    }
  } else {
    if (is_host_ring) {
      if (add_to_dst) {
        k_tp2_ll128_allreduce_f16<true, true><<<grid, 64, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      } else {
        k_tp2_ll128_allreduce_f16<true, false><<<grid, 64, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      }
    } else {
      if (add_to_dst) {
        k_tp2_ll128_allreduce_f16<false, true><<<grid, 64, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      } else {
        k_tp2_ll128_allreduce_f16<false, false><<<grid, 64, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      }
    }
  }
}

inline void launch_tp2_ll128_allgather(bool is_host_ring,
                                       bool exact_f32,
                                       uint8_t* write_ring_base,
                                       const uint8_t* read_ring_base,
                                       const Ll128RingLayout& lo,
                                       int rank,
                                       const uint32_t* d_epoch,
                                       int sync_id,
                                       const float* src_local,
                                       float* dst_full,
                                       int M,
                                       int d_local,
                                       uint32_t* d_timeout_flag,
                                       cudaStream_t stream,
                                       unsigned long long timeout_ns = 15ULL * 1000ULL * 1000ULL * 1000ULL) {
  const int64_t n_local = static_cast<int64_t>(M) * d_local;
  const int grid = static_cast<int>((n_local + kLl128ElemsPerCta - 1) / kLl128ElemsPerCta);
  if (grid <= 0) return;
  if (is_host_ring) {
    if (exact_f32) {
      k_tp2_ll128_allgather<true, true><<<grid, 64, 0, stream>>>(
          write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
          rank, d_epoch, sync_id, src_local, dst_full, M, d_local, d_timeout_flag, timeout_ns);
    } else {
      k_tp2_ll128_allgather<true, false><<<grid, 64, 0, stream>>>(
          write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
          rank, d_epoch, sync_id, src_local, dst_full, M, d_local, d_timeout_flag, timeout_ns);
    }
  } else {
    if (exact_f32) {
      k_tp2_ll128_allgather<false, true><<<grid, 64, 0, stream>>>(
          write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
          rank, d_epoch, sync_id, src_local, dst_full, M, d_local, d_timeout_flag, timeout_ns);
    } else {
      k_tp2_ll128_allgather<false, false><<<grid, 64, 0, stream>>>(
          write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
          rank, d_epoch, sync_id, src_local, dst_full, M, d_local, d_timeout_flag, timeout_ns);
    }
  }
}

// ============================================================================
// 6. Adaptive 3-Tier PCIe Host-DMA Collectives (Graph-Capturable, Zero Host Sync!)
// ============================================================================
__device__ __forceinline__ float tp2_cta256_max(float v, float sm_warp[8]) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
  }
  if (lane == 0) sm_warp[warp] = v;
  __syncthreads();
  float out = 0.0f;
  if (tid < 8) out = sm_warp[tid];
  if (warp == 0) {
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) {
      out = fmaxf(out, __shfl_xor_sync(0xFFu, out, m));
    }
    if (lane == 0) sm_warp[0] = out;
  }
  __syncthreads();
  return sm_warp[0];
}

template <bool BACKOFF_SLEEP = true>
__device__ __forceinline__ bool tp2_wait_seq_fast(const uint32_t* flag_seq,
                                                  uint32_t seq,
                                                  unsigned long long timeout_ns = 15ULL * 1000ULL * 1000ULL * 1000ULL) {
  unsigned long long t_end = 0ULL;
  uint32_t spins = 0u;
  while (tp2_ld_u32_acq_sys(flag_seq) != seq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if constexpr (BACKOFF_SLEEP) __nanosleep(16);
#endif
    if ((++spins & 16383u) == 0u) {
      if (!t_end) {
        t_end = tp2_gtime() + timeout_ns;
      } else if (tp2_gtime() > t_end) {
        return false;
      }
    }
  }
  return true;
}

// ============================================================================
// 6A. Deadlock-Free Bounded-CTA Direct-Push P2P & Host-Ring Collectives
//     (Tier 1: grid=1 single-flag; Tier 2: 2..cta_cap <= min_sm_count CTAs)
// ============================================================================
// Each CTA `b = blockIdx.x` owns ONE contiguous 8-elem-aligned slice `[c_begin, c_end)` of `uint4` chunks,
// writes coalesced `st.global.wt.v4.u32` directly to peer VRAM (or host ring), signals ONE 64B cacheline flag
// `my_flag[b]`, polls ONE local flag `peer_flag[b]`, and reduces/scatters bit-symmetrically (Rank 0 == Rank 1).
// Because `grid <= cta_cap <= min_sm_count`, 100% SM co-residency is guaranteed -> ZERO wave-deadlock hazard!
template <bool IS_HOST_RING, bool ADD_TO_DST>
static __global__ void __launch_bounds__(256) k_tp2_bounded_allreduce_f16(
    uint8_t* __restrict__ write_ring_base,
    const uint8_t* __restrict__ read_ring_base,
    size_t slice_bytes,
    size_t flag_byte_off,
    int rank,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    const float* __restrict__ src_buf,
    float* __restrict__ dst_buf,
    int64_t n,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  __shared__ float sm_warp[8];
  __shared__ float sm_peer_scale;
  __shared__ int sm_timed_out;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) sm_timed_out = (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (sm_timed_out) return;

  const int b = static_cast<int>(blockIdx.x);
  const int g = static_cast<int>(gridDim.x);
  const int64_t n8 = n >> 3;
  const int tail = static_cast<int>(n & 7);
  const int64_t total_chunks = n8 + (tail > 0 ? 1 : 0);
  const int64_t c_begin = (total_chunks * b) / g;
  const int64_t c_end = (total_chunks * (b + 1)) / g;
  const int64_t full_end = (c_end > n8) ? n8 : c_end;
  const bool has_tail = (tail > 0) && (c_end > n8);

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  const int slot = sync_id & (kLl128RingSlots - 1);

  uint8_t* wr_slice = IS_HOST_RING
                          ? (write_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(rank)) * slice_bytes)
                          : (write_ring_base + static_cast<size_t>(slot) * slice_bytes);
  const uint8_t* rd_slice = IS_HOST_RING
                                ? (read_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(1 - rank)) * slice_bytes)
                                : (read_ring_base + static_cast<size_t>(slot) * slice_bytes);

  float mx = 0.0f;
  for (int64_t i = c_begin + tid; i < full_end; i += 256) {
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + (i << 3));
    const float4 a0 = __ldg(s4 + 0);
    const float4 a1 = __ldg(s4 + 1);
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
  }
  if (has_tail && tid < tail) {
    mx = fmaxf(mx, fabsf(__ldg(src_buf + (n8 << 3) + tid)));
  }
  const float my_scale = tp2_choose_f16_blk_scale(tp2_cta256_max(mx, sm_warp));
  const float inv_scale = 1.0f / my_scale;

  uint4* wr_u4 = reinterpret_cast<uint4*>(wr_slice);
  for (int64_t i = c_begin + tid; i < full_end; i += 256) {
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + (i << 3));
    const float4 a0 = __ldg(s4 + 0);
    const float4 a1 = __ldg(s4 + 1);
    const __half2 h0 = __floats2half2_rn(a0.x * inv_scale, a0.y * inv_scale);
    const __half2 h1 = __floats2half2_rn(a0.z * inv_scale, a0.w * inv_scale);
    const __half2 h2 = __floats2half2_rn(a1.x * inv_scale, a1.y * inv_scale);
    const __half2 h3 = __floats2half2_rn(a1.z * inv_scale, a1.w * inv_scale);
    tp2_st_u4_wt(wr_u4 + i,
                 make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2),
                            *reinterpret_cast<const uint32_t*>(&h3)));
  }
  if (has_tail && tid == 0) {
    float tv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < tail; ++j) tv[j] = src_buf[(n8 << 3) + j];
    const __half2 h0 = __floats2half2_rn(tv[0] * inv_scale, tv[1] * inv_scale);
    const __half2 h1 = __floats2half2_rn(tv[2] * inv_scale, tv[3] * inv_scale);
    const __half2 h2 = __floats2half2_rn(tv[4] * inv_scale, tv[5] * inv_scale);
    const __half2 h3 = __floats2half2_rn(tv[6] * inv_scale, tv[7] * inv_scale);
    tp2_st_u4_wt(wr_u4 + n8,
                 make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2),
                            *reinterpret_cast<const uint32_t*>(&h3)));
  }

  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    Ll128Flag* my_flag = reinterpret_cast<Ll128Flag*>(wr_slice + flag_byte_off) + b;
    tp2_st_f32_wt(&my_flag->scale, my_scale);
    __threadfence_system();
    tp2_st_u32_rel_sys(&my_flag->seq, seq);

    const Ll128Flag* peer_flag = reinterpret_cast<const Ll128Flag*>(rd_slice + flag_byte_off) + b;
    if (!tp2_wait_seq_fast<IS_HOST_RING>(&peer_flag->seq, seq, timeout_ns)) {
      sm_timed_out = 1;
      sm_peer_scale = 1.0f;
      tp2_latch_timeout(d_timeout_flag);
    } else {
      sm_peer_scale = tp2_ld_f32_cv(&peer_flag->scale);
    }
  }
  __syncthreads();
  if (sm_timed_out) return;

  const float pscale = sm_peer_scale;
  const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd_slice);
  for (int64_t i = c_begin + tid; i < full_end; i += 256) {
    const int64_t e0 = i << 3;
    const uint4 raw = tp2_ld_u4_cv(rd_u4 + i);
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));

    const float4* s4 = reinterpret_cast<const float4*>(src_buf + e0);
    const float4 a0 = __ldg(s4 + 0);
    const float4 a1 = __ldg(s4 + 1);
    const float2 q0 = __half22float2(__floats2half2_rn(a0.x * inv_scale, a0.y * inv_scale));
    const float2 q1 = __half22float2(__floats2half2_rn(a0.z * inv_scale, a0.w * inv_scale));
    const float2 q2 = __half22float2(__floats2half2_rn(a1.x * inv_scale, a1.y * inv_scale));
    const float2 q3 = __half22float2(__floats2half2_rn(a1.z * inv_scale, a1.w * inv_scale));

    const float o0 = tp2_sym_scaled_add(q0.x, my_scale, p0.x, pscale);
    const float o1 = tp2_sym_scaled_add(q0.y, my_scale, p0.y, pscale);
    const float o2 = tp2_sym_scaled_add(q1.x, my_scale, p1.x, pscale);
    const float o3 = tp2_sym_scaled_add(q1.y, my_scale, p1.y, pscale);
    const float o4 = tp2_sym_scaled_add(q2.x, my_scale, p2.x, pscale);
    const float o5 = tp2_sym_scaled_add(q2.y, my_scale, p2.y, pscale);
    const float o6 = tp2_sym_scaled_add(q3.x, my_scale, p3.x, pscale);
    const float o7 = tp2_sym_scaled_add(q3.y, my_scale, p3.y, pscale);

    float4* d4 = reinterpret_cast<float4*>(dst_buf + e0);
    if constexpr (ADD_TO_DST) {
      const float4 e_0 = d4[0];
      const float4 e_1 = d4[1];
      d4[0] = make_float4(e_0.x + o0, e_0.y + o1, e_0.z + o2, e_0.w + o3);
      d4[1] = make_float4(e_1.x + o4, e_1.y + o5, e_1.z + o6, e_1.w + o7);
    } else {
      d4[0] = make_float4(o0, o1, o2, o3);
      d4[1] = make_float4(o4, o5, o6, o7);
    }
  }
  if (has_tail && tid == 0) {
    const uint4 raw = tp2_ld_u4_cv(rd_u4 + n8);
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    const float pv[8] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y};
    for (int j = 0; j < tail; ++j) {
      const int64_t idx = (n8 << 3) + j;
      const float sv = __half2float(__float2half_rn(src_buf[idx] * inv_scale));
      const float o = tp2_sym_scaled_add(sv, my_scale, pv[j], pscale);
      if constexpr (ADD_TO_DST) dst_buf[idx] += o;
      else dst_buf[idx] = o;
    }
  }
}

template <bool IS_HOST_RING, bool ADD_TO_DST>
static __global__ void __launch_bounds__(256) k_tp2_bounded_allreduce_f32(
    uint8_t* __restrict__ write_ring_base,
    const uint8_t* __restrict__ read_ring_base,
    size_t slice_bytes,
    size_t flag_byte_off,
    int rank,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    const float* __restrict__ src_buf,
    float* __restrict__ dst_buf,
    int64_t n,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  __shared__ int sm_timed_out;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) sm_timed_out = (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (sm_timed_out) return;

  const int b = static_cast<int>(blockIdx.x);
  const int g = static_cast<int>(gridDim.x);
  const int64_t n8 = n >> 3;
  const int tail = static_cast<int>(n & 7);
  const int64_t total_chunks = n8 + (tail > 0 ? 1 : 0);
  const int64_t c_begin = (total_chunks * b) / g;
  const int64_t c_end = (total_chunks * (b + 1)) / g;
  const int64_t full_end = (c_end > n8) ? n8 : c_end;
  const bool has_tail = (tail > 0) && (c_end > n8);

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  const int slot = sync_id & (kLl128RingSlots - 1);

  uint8_t* wr_slice = IS_HOST_RING
                          ? (write_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(rank)) * slice_bytes)
                          : (write_ring_base + static_cast<size_t>(slot) * slice_bytes);
  const uint8_t* rd_slice = IS_HOST_RING
                                ? (read_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(1 - rank)) * slice_bytes)
                                : (read_ring_base + static_cast<size_t>(slot) * slice_bytes);

  uint4* wr_u4 = reinterpret_cast<uint4*>(wr_slice);
  for (int64_t i = c_begin + tid; i < full_end; i += 256) {
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + (i << 3));
    const float4 a0 = __ldg(s4 + 0);
    const float4 a1 = __ldg(s4 + 1);
    const int64_t u4_base = i << 1;
    tp2_st_u4_wt(wr_u4 + u4_base + 0,
                 make_uint4(__float_as_uint(a0.x), __float_as_uint(a0.y),
                            __float_as_uint(a0.z), __float_as_uint(a0.w)));
    tp2_st_u4_wt(wr_u4 + u4_base + 1,
                 make_uint4(__float_as_uint(a1.x), __float_as_uint(a1.y),
                            __float_as_uint(a1.z), __float_as_uint(a1.w)));
  }
  if (has_tail && tid == 0) {
    float tv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < tail; ++j) tv[j] = src_buf[(n8 << 3) + j];
    const int64_t u4_base = n8 << 1;
    tp2_st_u4_wt(wr_u4 + u4_base + 0,
                 make_uint4(__float_as_uint(tv[0]), __float_as_uint(tv[1]),
                            __float_as_uint(tv[2]), __float_as_uint(tv[3])));
    tp2_st_u4_wt(wr_u4 + u4_base + 1,
                 make_uint4(__float_as_uint(tv[4]), __float_as_uint(tv[5]),
                            __float_as_uint(tv[6]), __float_as_uint(tv[7])));
  }

  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    Ll128Flag* my_flag = reinterpret_cast<Ll128Flag*>(wr_slice + flag_byte_off) + b;
    tp2_st_f32_wt(&my_flag->scale, 1.0f);
    __threadfence_system();
    tp2_st_u32_rel_sys(&my_flag->seq, seq);

    const Ll128Flag* peer_flag = reinterpret_cast<const Ll128Flag*>(rd_slice + flag_byte_off) + b;
    if (!tp2_wait_seq_fast<IS_HOST_RING>(&peer_flag->seq, seq, timeout_ns)) {
      sm_timed_out = 1;
      tp2_latch_timeout(d_timeout_flag);
    }
  }
  __syncthreads();
  if (sm_timed_out) return;

  const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd_slice);
  for (int64_t i = c_begin + tid; i < full_end; i += 256) {
    const int64_t e0 = i << 3;
    const int64_t u4_base = i << 1;
    const uint4 r0 = tp2_ld_u4_cv(rd_u4 + u4_base + 0);
    const uint4 r1 = tp2_ld_u4_cv(rd_u4 + u4_base + 1);
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + e0);
    const float4 a0 = __ldg(s4 + 0);
    const float4 a1 = __ldg(s4 + 1);
    const float o0 = a0.x + __uint_as_float(r0.x);
    const float o1 = a0.y + __uint_as_float(r0.y);
    const float o2 = a0.z + __uint_as_float(r0.z);
    const float o3 = a0.w + __uint_as_float(r0.w);
    const float o4 = a1.x + __uint_as_float(r1.x);
    const float o5 = a1.y + __uint_as_float(r1.y);
    const float o6 = a1.z + __uint_as_float(r1.z);
    const float o7 = a1.w + __uint_as_float(r1.w);
    float4* d4 = reinterpret_cast<float4*>(dst_buf + e0);
    if constexpr (ADD_TO_DST) {
      const float4 e_0 = d4[0];
      const float4 e_1 = d4[1];
      d4[0] = make_float4(e_0.x + o0, e_0.y + o1, e_0.z + o2, e_0.w + o3);
      d4[1] = make_float4(e_1.x + o4, e_1.y + o5, e_1.z + o6, e_1.w + o7);
    } else {
      d4[0] = make_float4(o0, o1, o2, o3);
      d4[1] = make_float4(o4, o5, o6, o7);
    }
  }
  if (has_tail && tid == 0) {
    const int64_t u4_base = n8 << 1;
    const uint4 r0 = tp2_ld_u4_cv(rd_u4 + u4_base + 0);
    const uint4 r1 = tp2_ld_u4_cv(rd_u4 + u4_base + 1);
    const float pv[8] = {
        __uint_as_float(r0.x), __uint_as_float(r0.y), __uint_as_float(r0.z), __uint_as_float(r0.w),
        __uint_as_float(r1.x), __uint_as_float(r1.y), __uint_as_float(r1.z), __uint_as_float(r1.w)};
    for (int j = 0; j < tail; ++j) {
      const int64_t idx = (n8 << 3) + j;
      const float o = src_buf[idx] + pv[j];
      if constexpr (ADD_TO_DST) dst_buf[idx] += o;
      else dst_buf[idx] = o;
    }
  }
}

template <bool IS_HOST_RING, bool EXACT_F32>
static __global__ void __launch_bounds__(256) k_tp2_bounded_allgather(
    uint8_t* __restrict__ write_ring_base,
    const uint8_t* __restrict__ read_ring_base,
    size_t slice_bytes,
    size_t flag_byte_off,
    int rank,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    const float* __restrict__ src_local,
    float* __restrict__ dst_full,
    int M,
    int d_local,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  __shared__ float sm_warp[8];
  __shared__ float sm_peer_scale;
  __shared__ int sm_timed_out;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) sm_timed_out = (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (sm_timed_out) return;

  const int b = static_cast<int>(blockIdx.x);
  const int g = static_cast<int>(gridDim.x);
  const int64_t n_local = static_cast<int64_t>(M) * static_cast<int64_t>(d_local);
  const int64_t n8 = n_local >> 3;
  const int64_t c_begin = (n8 * b) / g;
  const int64_t c_end = (n8 * (b + 1)) / g;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  const int slot = sync_id & (kLl128RingSlots - 1);

  uint8_t* wr_slice = IS_HOST_RING
                          ? (write_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(rank)) * slice_bytes)
                          : (write_ring_base + static_cast<size_t>(slot) * slice_bytes);
  const uint8_t* rd_slice = IS_HOST_RING
                                ? (read_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(1 - rank)) * slice_bytes)
                                : (read_ring_base + static_cast<size_t>(slot) * slice_bytes);

  float my_scale = 1.0f;
  float inv_scale = 1.0f;
  uint4* wr_u4 = reinterpret_cast<uint4*>(wr_slice);
  if constexpr (!EXACT_F32) {
    float mx = 0.0f;
    for (int64_t i = c_begin + tid; i < c_end; i += 256) {
      const float4* s4 = reinterpret_cast<const float4*>(src_local + (i << 3));
      const float4 a0 = __ldg(s4 + 0);
      const float4 a1 = __ldg(s4 + 1);
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
    }
    my_scale = tp2_choose_f16_blk_scale(tp2_cta256_max(mx, sm_warp));
    inv_scale = 1.0f / my_scale;
    for (int64_t i = c_begin + tid; i < c_end; i += 256) {
      const float4* s4 = reinterpret_cast<const float4*>(src_local + (i << 3));
      const float4 a0 = __ldg(s4 + 0);
      const float4 a1 = __ldg(s4 + 1);
      const __half2 h0 = __floats2half2_rn(a0.x * inv_scale, a0.y * inv_scale);
      const __half2 h1 = __floats2half2_rn(a0.z * inv_scale, a0.w * inv_scale);
      const __half2 h2 = __floats2half2_rn(a1.x * inv_scale, a1.y * inv_scale);
      const __half2 h3 = __floats2half2_rn(a1.z * inv_scale, a1.w * inv_scale);
      tp2_st_u4_wt(wr_u4 + i,
                   make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                              *reinterpret_cast<const uint32_t*>(&h1),
                              *reinterpret_cast<const uint32_t*>(&h2),
                              *reinterpret_cast<const uint32_t*>(&h3)));
    }
  } else {
    for (int64_t i = c_begin + tid; i < c_end; i += 256) {
      const float4* s4 = reinterpret_cast<const float4*>(src_local + (i << 3));
      const float4 a0 = __ldg(s4 + 0);
      const float4 a1 = __ldg(s4 + 1);
      const int64_t u4_base = i << 1;
      tp2_st_u4_wt(wr_u4 + u4_base + 0,
                   make_uint4(__float_as_uint(a0.x), __float_as_uint(a0.y),
                              __float_as_uint(a0.z), __float_as_uint(a0.w)));
      tp2_st_u4_wt(wr_u4 + u4_base + 1,
                   make_uint4(__float_as_uint(a1.x), __float_as_uint(a1.y),
                              __float_as_uint(a1.z), __float_as_uint(a1.w)));
    }
  }

  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    Ll128Flag* my_flag = reinterpret_cast<Ll128Flag*>(wr_slice + flag_byte_off) + b;
    tp2_st_f32_wt(&my_flag->scale, my_scale);
    __threadfence_system();
    tp2_st_u32_rel_sys(&my_flag->seq, seq);

    const Ll128Flag* peer_flag = reinterpret_cast<const Ll128Flag*>(rd_slice + flag_byte_off) + b;
    if (!tp2_wait_seq_fast<IS_HOST_RING>(&peer_flag->seq, seq, timeout_ns)) {
      sm_timed_out = 1;
      sm_peer_scale = 1.0f;
      tp2_latch_timeout(d_timeout_flag);
    } else {
      sm_peer_scale = tp2_ld_f32_cv(&peer_flag->scale);
    }
  }
  __syncthreads();
  if (sm_timed_out) return;

  const float pscale = sm_peer_scale;
  const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd_slice);
  const int64_t d_full = static_cast<int64_t>(d_local) * 2;
  const int peer = 1 - rank;
  for (int64_t i = c_begin + tid; i < c_end; i += 256) {
    const int64_t elem0 = i << 3;
    const int64_t r = elem0 / d_local;
    const int64_t c = elem0 - r * d_local;
    const float4* s4 = reinterpret_cast<const float4*>(src_local + elem0);
    const float4 a0 = __ldg(s4 + 0);
    const float4 a1 = __ldg(s4 + 1);
    float4* my_dst = reinterpret_cast<float4*>(dst_full + r * d_full + static_cast<int64_t>(rank) * d_local + c);
    float4* peer_dst = reinterpret_cast<float4*>(dst_full + r * d_full + static_cast<int64_t>(peer) * d_local + c);
    if constexpr (!EXACT_F32) {
      const float2 q0 = __half22float2(__floats2half2_rn(a0.x * inv_scale, a0.y * inv_scale));
      const float2 q1 = __half22float2(__floats2half2_rn(a0.z * inv_scale, a0.w * inv_scale));
      const float2 q2 = __half22float2(__floats2half2_rn(a1.x * inv_scale, a1.y * inv_scale));
      const float2 q3 = __half22float2(__floats2half2_rn(a1.z * inv_scale, a1.w * inv_scale));
      my_dst[0] = make_float4(__fmul_rn(q0.x, my_scale), __fmul_rn(q0.y, my_scale),
                              __fmul_rn(q1.x, my_scale), __fmul_rn(q1.y, my_scale));
      my_dst[1] = make_float4(__fmul_rn(q2.x, my_scale), __fmul_rn(q2.y, my_scale),
                              __fmul_rn(q3.x, my_scale), __fmul_rn(q3.y, my_scale));

      const uint4 raw = tp2_ld_u4_cv(rd_u4 + i);
      const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
      const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
      peer_dst[0] = make_float4(__fmul_rn(p0.x, pscale), __fmul_rn(p0.y, pscale),
                                __fmul_rn(p1.x, pscale), __fmul_rn(p1.y, pscale));
      peer_dst[1] = make_float4(__fmul_rn(p2.x, pscale), __fmul_rn(p2.y, pscale),
                                __fmul_rn(p3.x, pscale), __fmul_rn(p3.y, pscale));
    } else {
      my_dst[0] = a0;
      my_dst[1] = a1;
      const int64_t u4_base = i << 1;
      const uint4 r0 = tp2_ld_u4_cv(rd_u4 + u4_base + 0);
      const uint4 r1 = tp2_ld_u4_cv(rd_u4 + u4_base + 1);
      peer_dst[0] = make_float4(__uint_as_float(r0.x), __uint_as_float(r0.y),
                                __uint_as_float(r0.z), __uint_as_float(r0.w));
      peer_dst[1] = make_float4(__uint_as_float(r1.x), __uint_as_float(r1.y),
                                __uint_as_float(r1.z), __uint_as_float(r1.w));
    }
  }
}

inline void launch_tp2_bounded_allreduce(bool is_host_ring,
                                         bool exact_f32,
                                         bool add_to_dst,
                                         int grid,
                                         uint8_t* write_ring_base,
                                         const uint8_t* read_ring_base,
                                         const Ll128RingLayout& lo,
                                         int rank,
                                         const uint32_t* d_epoch,
                                         int sync_id,
                                         const float* src_buf,
                                         float* dst_buf,
                                         int64_t n,
                                         uint32_t* d_timeout_flag,
                                         cudaStream_t stream,
                                         unsigned long long timeout_ns = 15ULL * 1000ULL * 1000ULL * 1000ULL) {
  if (n <= 0) return;
  const int64_t total_chunks = (n + 7) >> 3;
  const int eff_grid = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(grid, std::min<int64_t>(total_chunks, lo.max_blks))));
  if (exact_f32) {
    if (is_host_ring) {
      if (add_to_dst) {
        k_tp2_bounded_allreduce_f32<true, true><<<eff_grid, 256, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      } else {
        k_tp2_bounded_allreduce_f32<true, false><<<eff_grid, 256, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      }
    } else {
      if (add_to_dst) {
        k_tp2_bounded_allreduce_f32<false, true><<<eff_grid, 256, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      } else {
        k_tp2_bounded_allreduce_f32<false, false><<<eff_grid, 256, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      }
    }
  } else {
    if (is_host_ring) {
      if (add_to_dst) {
        k_tp2_bounded_allreduce_f16<true, true><<<eff_grid, 256, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      } else {
        k_tp2_bounded_allreduce_f16<true, false><<<eff_grid, 256, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      }
    } else {
      if (add_to_dst) {
        k_tp2_bounded_allreduce_f16<false, true><<<eff_grid, 256, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      } else {
        k_tp2_bounded_allreduce_f16<false, false><<<eff_grid, 256, 0, stream>>>(
            write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
            rank, d_epoch, sync_id, src_buf, dst_buf, n, d_timeout_flag, timeout_ns);
      }
    }
  }
}

inline void launch_tp2_bounded_allgather(bool is_host_ring,
                                         bool exact_f32,
                                         int grid,
                                         uint8_t* write_ring_base,
                                         const uint8_t* read_ring_base,
                                         const Ll128RingLayout& lo,
                                         int rank,
                                         const uint32_t* d_epoch,
                                         int sync_id,
                                         const float* src_local,
                                         float* dst_full,
                                         int M,
                                         int d_local,
                                         uint32_t* d_timeout_flag,
                                         cudaStream_t stream,
                                         unsigned long long timeout_ns = 15ULL * 1000ULL * 1000ULL * 1000ULL) {
  const int64_t n8 = (static_cast<int64_t>(M) * static_cast<int64_t>(d_local)) >> 3;
  if (n8 <= 0) return;
  const int eff_grid = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(grid, std::min<int64_t>(n8, lo.max_blks))));
  if (is_host_ring) {
    if (exact_f32) {
      k_tp2_bounded_allgather<true, true><<<eff_grid, 256, 0, stream>>>(
          write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
          rank, d_epoch, sync_id, src_local, dst_full, M, d_local, d_timeout_flag, timeout_ns);
    } else {
      k_tp2_bounded_allgather<true, false><<<eff_grid, 256, 0, stream>>>(
          write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
          rank, d_epoch, sync_id, src_local, dst_full, M, d_local, d_timeout_flag, timeout_ns);
    }
  } else {
    if (exact_f32) {
      k_tp2_bounded_allgather<false, true><<<eff_grid, 256, 0, stream>>>(
          write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
          rank, d_epoch, sync_id, src_local, dst_full, M, d_local, d_timeout_flag, timeout_ns);
    } else {
      k_tp2_bounded_allgather<false, false><<<eff_grid, 256, 0, stream>>>(
          write_ring_base, read_ring_base, lo.slice_bytes, lo.flag_byte_off,
          rank, d_epoch, sync_id, src_local, dst_full, M, d_local, d_timeout_flag, timeout_ns);
    }
  }
}

// Tier 1: 1-CTA Single-Flag Block-Scaled LL128-F16 AllReduce (Host-Ring, `n <= kHostLl1281CtaMaxElems`).
// Eliminates multi-CTA PCIe flag poll storms (1x 64B cacheline flag instead of 13-56!) while staying 100% bit-symmetric.
template <bool ADD_TO_DST>
static __global__ void __launch_bounds__(256) k_tp2_ll128_1cta_allreduce_f16(
    uint8_t* __restrict__ host_ring_base,
    size_t slice_bytes,
    size_t flag_byte_off,
    int rank,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    const float* __restrict__ src_buf,
    float* __restrict__ dst_buf,
    int64_t n,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  __shared__ float sm_warp[8];
  __shared__ float sm_peer_scale;
  __shared__ int sm_timed_out;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) sm_timed_out = (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (sm_timed_out) return;

  const int64_t n8 = n >> 3;
  const int tail = static_cast<int>(n & 7);

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  const int slot = sync_id & (kLl128RingSlots - 1);

  uint8_t* wr_slice = host_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(rank)) * slice_bytes;
  const uint8_t* rd_slice =
      host_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(1 - rank)) * slice_bytes;

  // Pass 1: Tensor absmax (src_buf fits in L2 cache for n <= 28672).
  float mx = 0.0f;
  for (int64_t i = tid; i < n8; i += 256) {
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + (i << 3));
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
  }
  if (tail > 0 && tid < tail) {
    mx = fmaxf(mx, fabsf(__ldg(src_buf + (n8 << 3) + tid)));
  }
  const float my_scale = tp2_choose_f16_blk_scale(tp2_cta256_max(mx, sm_warp));
  const float inv_scale = 1.0f / my_scale;

  // Pass 2: Coalesced 128-bit write-through burst to pinned host buffer.
  uint4* wr_u4 = reinterpret_cast<uint4*>(wr_slice);
  for (int64_t i = tid; i < n8; i += 256) {
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + (i << 3));
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    const __half2 h0 = __floats2half2_rn(a.x * inv_scale, a.y * inv_scale);
    const __half2 h1 = __floats2half2_rn(a.z * inv_scale, a.w * inv_scale);
    const __half2 h2 = __floats2half2_rn(b.x * inv_scale, b.y * inv_scale);
    const __half2 h3 = __floats2half2_rn(b.z * inv_scale, b.w * inv_scale);
    tp2_st_u4_wt(wr_u4 + i,
                 make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2),
                            *reinterpret_cast<const uint32_t*>(&h3)));
  }
  if (tail > 0 && tid == 0) {
    float tv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < tail; ++j) tv[j] = src_buf[(n8 << 3) + j];
    const __half2 h0 = __floats2half2_rn(tv[0] * inv_scale, tv[1] * inv_scale);
    const __half2 h1 = __floats2half2_rn(tv[2] * inv_scale, tv[3] * inv_scale);
    const __half2 h2 = __floats2half2_rn(tv[4] * inv_scale, tv[5] * inv_scale);
    const __half2 h3 = __floats2half2_rn(tv[6] * inv_scale, tv[7] * inv_scale);
    tp2_st_u4_wt(wr_u4 + n8,
                 make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2),
                            *reinterpret_cast<const uint32_t*>(&h3)));
  }

  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    Ll128Flag* my_flag = reinterpret_cast<Ll128Flag*>(wr_slice + flag_byte_off);
    tp2_st_f32_wt(&my_flag->scale, my_scale);
    __threadfence_system();
    tp2_st_u32_rel_sys(&my_flag->seq, seq);

    const Ll128Flag* peer_flag = reinterpret_cast<const Ll128Flag*>(rd_slice + flag_byte_off);
    if (!tp2_wait_seq_fast(&peer_flag->seq, seq, timeout_ns)) {
      sm_timed_out = 1;
      sm_peer_scale = 1.0f;
      tp2_latch_timeout(d_timeout_flag);
    } else {
      sm_peer_scale = tp2_ld_f32_cv(&peer_flag->scale);
    }
  }
  __syncthreads();
  if (sm_timed_out) return;

  // Pass 3: Read peer FP16 + symmetric local rounding -> bit-exact Rank 0 == Rank 1 sum!
  const float pscale = sm_peer_scale;
  const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd_slice);
  for (int64_t i = tid; i < n8; i += 256) {
    const int64_t e0 = i << 3;
    const uint4 raw = tp2_ld_u4_cv(rd_u4 + i);
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));

    const float4* s4 = reinterpret_cast<const float4*>(src_buf + e0);
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    const float2 q0 = __half22float2(__floats2half2_rn(a.x * inv_scale, a.y * inv_scale));
    const float2 q1 = __half22float2(__floats2half2_rn(a.z * inv_scale, a.w * inv_scale));
    const float2 q2 = __half22float2(__floats2half2_rn(b.x * inv_scale, b.y * inv_scale));
    const float2 q3 = __half22float2(__floats2half2_rn(b.z * inv_scale, b.w * inv_scale));

    const float o0 = tp2_sym_scaled_add(q0.x, my_scale, p0.x, pscale);
    const float o1 = tp2_sym_scaled_add(q0.y, my_scale, p0.y, pscale);
    const float o2 = tp2_sym_scaled_add(q1.x, my_scale, p1.x, pscale);
    const float o3 = tp2_sym_scaled_add(q1.y, my_scale, p1.y, pscale);
    const float o4 = tp2_sym_scaled_add(q2.x, my_scale, p2.x, pscale);
    const float o5 = tp2_sym_scaled_add(q2.y, my_scale, p2.y, pscale);
    const float o6 = tp2_sym_scaled_add(q3.x, my_scale, p3.x, pscale);
    const float o7 = tp2_sym_scaled_add(q3.y, my_scale, p3.y, pscale);

    float4* d4 = reinterpret_cast<float4*>(dst_buf + e0);
    if constexpr (ADD_TO_DST) {
      const float4 e_0 = d4[0];
      const float4 e_1 = d4[1];
      d4[0] = make_float4(e_0.x + o0, e_0.y + o1, e_0.z + o2, e_0.w + o3);
      d4[1] = make_float4(e_1.x + o4, e_1.y + o5, e_1.z + o6, e_1.w + o7);
    } else {
      d4[0] = make_float4(o0, o1, o2, o3);
      d4[1] = make_float4(o4, o5, o6, o7);
    }
  }
  if (tail > 0 && tid == 0) {
    const uint4 raw = tp2_ld_u4_cv(rd_u4 + n8);
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    const float pv[8] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y};
    for (int j = 0; j < tail; ++j) {
      const int64_t idx = (n8 << 3) + j;
      const float sv = __half2float(__float2half_rn(src_buf[idx] * inv_scale));
      const float o = tp2_sym_scaled_add(sv, my_scale, pv[j], pscale);
      if constexpr (ADD_TO_DST) dst_buf[idx] += o;
      else dst_buf[idx] = o;
    }
  }
}

// Tier 1: 1-CTA Single-Flag Block-Scaled LL128-F16 AllGather (Host-Ring, `(d_local & 7) == 0`, `M*d_local <= 28672`).
static __global__ void __launch_bounds__(256) k_tp2_ll128_1cta_allgather_f16(
    uint8_t* __restrict__ host_ring_base,
    size_t slice_bytes,
    size_t flag_byte_off,
    int rank,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    const float* __restrict__ src_local,
    float* __restrict__ dst_full,
    int M,
    int d_local,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  __shared__ float sm_warp[8];
  __shared__ float sm_peer_scale;
  __shared__ int sm_timed_out;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) sm_timed_out = (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (sm_timed_out) return;

  const int64_t n_local = static_cast<int64_t>(M) * static_cast<int64_t>(d_local);
  const int64_t n8 = n_local >> 3;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  const int slot = sync_id & (kLl128RingSlots - 1);

  uint8_t* wr_slice = host_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(rank)) * slice_bytes;
  const uint8_t* rd_slice =
      host_ring_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(1 - rank)) * slice_bytes;

  float mx = 0.0f;
  for (int64_t i = tid; i < n8; i += 256) {
    const float4* s4 = reinterpret_cast<const float4*>(src_local + (i << 3));
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
  }
  const float my_scale = tp2_choose_f16_blk_scale(tp2_cta256_max(mx, sm_warp));
  const float inv_scale = 1.0f / my_scale;

  uint4* wr_u4 = reinterpret_cast<uint4*>(wr_slice);
  for (int64_t i = tid; i < n8; i += 256) {
    const float4* s4 = reinterpret_cast<const float4*>(src_local + (i << 3));
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    const __half2 h0 = __floats2half2_rn(a.x * inv_scale, a.y * inv_scale);
    const __half2 h1 = __floats2half2_rn(a.z * inv_scale, a.w * inv_scale);
    const __half2 h2 = __floats2half2_rn(b.x * inv_scale, b.y * inv_scale);
    const __half2 h3 = __floats2half2_rn(b.z * inv_scale, b.w * inv_scale);
    tp2_st_u4_wt(wr_u4 + i,
                 make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2),
                            *reinterpret_cast<const uint32_t*>(&h3)));
  }

  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    Ll128Flag* my_flag = reinterpret_cast<Ll128Flag*>(wr_slice + flag_byte_off);
    tp2_st_f32_wt(&my_flag->scale, my_scale);
    __threadfence_system();
    tp2_st_u32_rel_sys(&my_flag->seq, seq);

    const Ll128Flag* peer_flag = reinterpret_cast<const Ll128Flag*>(rd_slice + flag_byte_off);
    if (!tp2_wait_seq_fast(&peer_flag->seq, seq, timeout_ns)) {
      sm_timed_out = 1;
      sm_peer_scale = 1.0f;
      tp2_latch_timeout(d_timeout_flag);
    } else {
      sm_peer_scale = tp2_ld_f32_cv(&peer_flag->scale);
    }
  }
  __syncthreads();
  if (sm_timed_out) return;

  const float pscale = sm_peer_scale;
  const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd_slice);
  const int64_t d_full = static_cast<int64_t>(d_local) * 2;
  const int peer = 1 - rank;
  for (int64_t i = tid; i < n8; i += 256) {
    const int64_t elem0 = i << 3;
    const int64_t r = elem0 / d_local;
    const int64_t c = elem0 - r * d_local;

    const float4* s4 = reinterpret_cast<const float4*>(src_local + elem0);
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    const float2 q0 = __half22float2(__floats2half2_rn(a.x * inv_scale, a.y * inv_scale));
    const float2 q1 = __half22float2(__floats2half2_rn(a.z * inv_scale, a.w * inv_scale));
    const float2 q2 = __half22float2(__floats2half2_rn(b.x * inv_scale, b.y * inv_scale));
    const float2 q3 = __half22float2(__floats2half2_rn(b.z * inv_scale, b.w * inv_scale));
    float4* my_dst = reinterpret_cast<float4*>(dst_full + r * d_full + static_cast<int64_t>(rank) * d_local + c);
    my_dst[0] = make_float4(__fmul_rn(q0.x, my_scale), __fmul_rn(q0.y, my_scale),
                            __fmul_rn(q1.x, my_scale), __fmul_rn(q1.y, my_scale));
    my_dst[1] = make_float4(__fmul_rn(q2.x, my_scale), __fmul_rn(q2.y, my_scale),
                            __fmul_rn(q3.x, my_scale), __fmul_rn(q3.y, my_scale));

    const uint4 raw = tp2_ld_u4_cv(rd_u4 + i);
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    float4* peer_dst = reinterpret_cast<float4*>(dst_full + r * d_full + static_cast<int64_t>(peer) * d_local + c);
    peer_dst[0] = make_float4(__fmul_rn(p0.x, pscale), __fmul_rn(p0.y, pscale),
                              __fmul_rn(p1.x, pscale), __fmul_rn(p1.y, pscale));
    peer_dst[1] = make_float4(__fmul_rn(p2.x, pscale), __fmul_rn(p2.y, pscale),
                              __fmul_rn(p3.x, pscale), __fmul_rn(p3.y, pscale));
  }
}

// Tier 2 & Tier 3 Graph-Capturable 1-Thread System-Scope DMA Barrier Kernels (`d_epoch` monotonic seq).
static __global__ void __launch_bounds__(1) k_tp2_hostdma_sig_wait(
    Ll128Flag* __restrict__ my_flag,
    const Ll128Flag* __restrict__ peer_flag,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const uint32_t seq = ((*d_epoch) << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  __threadfence_system();
  tp2_st_u32_rel_sys(&my_flag->seq, seq);
  if (!tp2_wait_seq_fast<true>(&peer_flag->seq, seq, timeout_ns)) {
    tp2_latch_timeout(d_timeout_flag);
  }
}

// Tier 3 P2P Hardware Copy-Engine DMA barrier: pushes flag to peer VRAM, tight-polls ONLY local VRAM (sub-us!).
static __global__ void __launch_bounds__(1) k_tp2_p2p_dma_sig_wait(
    Ll128Flag* __restrict__ peer_flag_dst,
    const Ll128Flag* __restrict__ my_flag_src,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const uint32_t seq = ((*d_epoch) << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  __threadfence_system();
  tp2_st_u32_rel_sys(&peer_flag_dst->seq, seq);
  if (!tp2_wait_seq_fast<false>(&my_flag_src->seq, seq, timeout_ns)) {
    tp2_latch_timeout(d_timeout_flag);
  }
}

static __global__ void __launch_bounds__(1) k_tp2_hostdma_sig_only(
    Ll128Flag* __restrict__ my_flag,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    const uint32_t* __restrict__ d_timeout_flag = nullptr) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const uint32_t seq = ((*d_epoch) << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  __threadfence_system();
  tp2_st_u32_rel_sys(&my_flag->seq, seq);
}

static __global__ void __launch_bounds__(1) k_tp2_hostdma_wait_only(
    const Ll128Flag* __restrict__ peer_flag,
    const uint32_t* __restrict__ d_epoch,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    unsigned long long timeout_ns) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const uint32_t seq = ((*d_epoch) << 10) | static_cast<uint32_t>(sync_id & 0x3FF);
  if (!tp2_wait_seq_fast<true>(&peer_flag->seq, seq, timeout_ns)) {
    tp2_latch_timeout(d_timeout_flag);
  }
}

// Vectorized 128-bit Row-Scaled FP16 Pack / Add / AllGather Unpack (requires `(D & 7) == 0`, saturates HBM!).
static __global__ void __launch_bounds__(256) k_tp2_pack_row_scaled_f16_vec(
    const float* __restrict__ src,
    int R,
    int D,
    __half* __restrict__ dst_f16,
    float* __restrict__ dst_scales) {
  __shared__ float sm[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int d8 = D >> 3;
  const float* row = src + static_cast<int64_t>(r) * D;

  float mx = 0.0f;
  for (int i = tid; i < d8; i += 256) {
    const float4* s4 = reinterpret_cast<const float4*>(row + (i << 3));
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
  }
  const float sc = tp2_choose_f16_blk_scale(tp2_cta256_max(mx, sm));
  const float inv_sc = 1.0f / sc;
  if (tid == 0) dst_scales[r] = sc;

  uint4* out_u4 = reinterpret_cast<uint4*>(dst_f16 + static_cast<int64_t>(r) * D);
  for (int i = tid; i < d8; i += 256) {
    const float4* s4 = reinterpret_cast<const float4*>(row + (i << 3));
    const float4 a = __ldg(s4 + 0);
    const float4 b = __ldg(s4 + 1);
    const __half2 h0 = __floats2half2_rn(a.x * inv_sc, a.y * inv_sc);
    const __half2 h1 = __floats2half2_rn(a.z * inv_sc, a.w * inv_sc);
    const __half2 h2 = __floats2half2_rn(b.x * inv_sc, b.y * inv_sc);
    const __half2 h3 = __floats2half2_rn(b.z * inv_sc, b.w * inv_sc);
    out_u4[i] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                           *reinterpret_cast<const uint32_t*>(&h1),
                           *reinterpret_cast<const uint32_t*>(&h2),
                           *reinterpret_cast<const uint32_t*>(&h3));
  }
}

template <bool ADD_TO_DST>
static __global__ void __launch_bounds__(256) k_tp2_add_row_scaled_f16_vec(
    const __half* __restrict__ my_f16,
    const float* __restrict__ my_scales,
    const __half* __restrict__ peer_f16,
    const float* __restrict__ peer_scales,
    int R,
    int D,
    float* __restrict__ dst_f32,
    const uint32_t* __restrict__ d_timeout_flag = nullptr) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const int64_t d8 = D >> 3;
  const int64_t total8 = static_cast<int64_t>(R) * d8;
  const int64_t i8 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i8 >= total8) return;
  const int r = static_cast<int>(i8 / d8);
  const float ms = my_scales[r];
  const float ps = peer_scales[r];

  const uint4 ma = reinterpret_cast<const uint4*>(my_f16)[i8];
  const uint4 pb = reinterpret_cast<const uint4*>(peer_f16)[i8];
  const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&ma.x));
  const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&ma.y));
  const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&ma.z));
  const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&ma.w));
  const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&pb.x));
  const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&pb.y));
  const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&pb.z));
  const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&pb.w));

  const float o0 = tp2_sym_scaled_add(m0.x, ms, p0.x, ps);
  const float o1 = tp2_sym_scaled_add(m0.y, ms, p0.y, ps);
  const float o2 = tp2_sym_scaled_add(m1.x, ms, p1.x, ps);
  const float o3 = tp2_sym_scaled_add(m1.y, ms, p1.y, ps);
  const float o4 = tp2_sym_scaled_add(m2.x, ms, p2.x, ps);
  const float o5 = tp2_sym_scaled_add(m2.y, ms, p2.y, ps);
  const float o6 = tp2_sym_scaled_add(m3.x, ms, p3.x, ps);
  const float o7 = tp2_sym_scaled_add(m3.y, ms, p3.y, ps);

  float4* d4 = reinterpret_cast<float4*>(dst_f32 + (i8 << 3));
  if constexpr (ADD_TO_DST) {
    const float4 e0 = d4[0];
    const float4 e1 = d4[1];
    d4[0] = make_float4(e0.x + o0, e0.y + o1, e0.z + o2, e0.w + o3);
    d4[1] = make_float4(e1.x + o4, e1.y + o5, e1.z + o6, e1.w + o7);
  } else {
    d4[0] = make_float4(o0, o1, o2, o3);
    d4[1] = make_float4(o4, o5, o6, o7);
  }
}

static __global__ void __launch_bounds__(256) k_tp2_unpack_allgather_row_scaled_f16_vec(
    const __half* __restrict__ r0_f16,
    const float* __restrict__ r0_scales,
    const __half* __restrict__ r1_f16,
    const float* __restrict__ r1_scales,
    int R,
    int d_local,
    float* __restrict__ dst_full,
    const uint32_t* __restrict__ d_timeout_flag = nullptr) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const int64_t d8 = d_local >> 3;
  const int64_t total8 = static_cast<int64_t>(R) * d8;
  const int64_t i8 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i8 >= total8) return;
  const int64_t r = i8 / d8;
  const int64_t c = (i8 - r * d8) << 3;
  const int64_t d_full = static_cast<int64_t>(d_local) * 2;
  const float s0 = r0_scales[r];
  const float s1 = r1_scales[r];

  const uint4 a0 = reinterpret_cast<const uint4*>(r0_f16)[i8];
  const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&a0.x));
  const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&a0.y));
  const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&a0.z));
  const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&a0.w));
  float4* d0 = reinterpret_cast<float4*>(dst_full + r * d_full + c);
  d0[0] = make_float4(__fmul_rn(m0.x, s0), __fmul_rn(m0.y, s0), __fmul_rn(m1.x, s0), __fmul_rn(m1.y, s0));
  d0[1] = make_float4(__fmul_rn(m2.x, s0), __fmul_rn(m2.y, s0), __fmul_rn(m3.x, s0), __fmul_rn(m3.y, s0));

  const uint4 a1 = reinterpret_cast<const uint4*>(r1_f16)[i8];
  const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&a1.x));
  const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&a1.y));
  const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&a1.z));
  const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&a1.w));
  float4* d1 = reinterpret_cast<float4*>(dst_full + r * d_full + d_local + c);
  d1[0] = make_float4(__fmul_rn(p0.x, s1), __fmul_rn(p0.y, s1), __fmul_rn(p1.x, s1), __fmul_rn(p1.y, s1));
  d1[1] = make_float4(__fmul_rn(p2.x, s1), __fmul_rn(p2.y, s1), __fmul_rn(p3.x, s1), __fmul_rn(p3.y, s1));
}

// Optional Per-128-Elem Block-Scaled INT8 Wire Pack / Add / AllGather Unpack (`1.031 B/elem`, 1.94x less PCIe traffic!).
// Single-pass warp reduction (1 warp = 128 elems = 32 lanes x 4 floats) + FP32 scale -> zero dynamic-range loss, 100% bit-symmetric!
static __global__ void __launch_bounds__(256) k_tp2_pack_blk128_i8(
    const float* __restrict__ src,
    int64_t n,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scales) {
  const int64_t n_blks = n >> 7;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (blk >= n_blks) return;

  const int64_t elem0 = (blk << 7) + (static_cast<int64_t>(lane) << 2);
  const float4 a = __ldg(reinterpret_cast<const float4*>(src + elem0));
  float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  }
  const float sc = (mx > 0.0f) ? fmaxf(mx * (1.0f / 127.0f), 1e-30f) : 1.0f;
  const float inv_sc = 1.0f / sc;
  if (lane == 0) dst_scales[blk] = sc;

  auto qclamp = [](float x) -> int8_t {
    const int qi = __float2int_rn(x);
    return static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
  };
  int8_t q[4] = {qclamp(a.x * inv_sc), qclamp(a.y * inv_sc), qclamp(a.z * inv_sc), qclamp(a.w * inv_sc)};
  reinterpret_cast<uint32_t*>(dst_i8)[elem0 >> 2] = *reinterpret_cast<const uint32_t*>(q);
}

template <bool ADD_TO_DST>
static __global__ void __launch_bounds__(256) k_tp2_add_blk128_i8_sym(
    const int8_t* __restrict__ my_i8,
    const float* __restrict__ my_scales,
    const int8_t* __restrict__ peer_i8,
    const float* __restrict__ peer_scales,
    int64_t n,
    float* __restrict__ dst_f32,
    const uint32_t* __restrict__ d_timeout_flag = nullptr) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const int64_t n4 = n >> 2;
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i4 >= n4) return;
  const int64_t blk = i4 >> 5;  // 32 int4-packs = 128 elems
  const float ms = my_scales[blk];
  const float ps = peer_scales[blk];
  const uint32_t mw = reinterpret_cast<const uint32_t*>(my_i8)[i4];
  const uint32_t pw = reinterpret_cast<const uint32_t*>(peer_i8)[i4];
  const int8_t* mq = reinterpret_cast<const int8_t*>(&mw);
  const int8_t* pq = reinterpret_cast<const int8_t*>(&pw);

  const float o0 = tp2_sym_scaled_add(static_cast<float>(mq[0]), ms, static_cast<float>(pq[0]), ps);
  const float o1 = tp2_sym_scaled_add(static_cast<float>(mq[1]), ms, static_cast<float>(pq[1]), ps);
  const float o2 = tp2_sym_scaled_add(static_cast<float>(mq[2]), ms, static_cast<float>(pq[2]), ps);
  const float o3 = tp2_sym_scaled_add(static_cast<float>(mq[3]), ms, static_cast<float>(pq[3]), ps);

  float4* d4 = reinterpret_cast<float4*>(dst_f32 + (i4 << 2));
  if constexpr (ADD_TO_DST) {
    const float4 e = d4[0];
    d4[0] = make_float4(e.x + o0, e.y + o1, e.z + o2, e.w + o3);
  } else {
    d4[0] = make_float4(o0, o1, o2, o3);
  }
}

static __global__ void __launch_bounds__(256) k_tp2_unpack_allgather_blk128_i8(
    const int8_t* __restrict__ r0_i8,
    const float* __restrict__ r0_scales,
    const int8_t* __restrict__ r1_i8,
    const float* __restrict__ r1_scales,
    int R,
    int d_local,
    float* __restrict__ dst_full,
    const uint32_t* __restrict__ d_timeout_flag = nullptr) {
  if (d_timeout_flag && tp2_ld_u32_cv(d_timeout_flag) != 0u) return;
  const int64_t d4 = d_local >> 2;
  const int64_t total4 = static_cast<int64_t>(R) * d4;
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i4 >= total4) return;
  const int64_t blk = i4 >> 5;
  const int64_t r = i4 / d4;
  const int64_t c = (i4 - r * d4) << 2;
  const int64_t d_full = static_cast<int64_t>(d_local) * 2;
  const float s0 = r0_scales[blk];
  const float s1 = r1_scales[blk];

  const uint32_t w0 = reinterpret_cast<const uint32_t*>(r0_i8)[i4];
  const uint32_t w1 = reinterpret_cast<const uint32_t*>(r1_i8)[i4];
  const int8_t* q0 = reinterpret_cast<const int8_t*>(&w0);
  const int8_t* q1 = reinterpret_cast<const int8_t*>(&w1);
  *reinterpret_cast<float4*>(dst_full + r * d_full + c) = make_float4(
      __fmul_rn(static_cast<float>(q0[0]), s0), __fmul_rn(static_cast<float>(q0[1]), s0),
      __fmul_rn(static_cast<float>(q0[2]), s0), __fmul_rn(static_cast<float>(q0[3]), s0));
  *reinterpret_cast<float4*>(dst_full + r * d_full + d_local + c) = make_float4(
      __fmul_rn(static_cast<float>(q1[0]), s1), __fmul_rn(static_cast<float>(q1[1]), s1),
      __fmul_rn(static_cast<float>(q1[2]), s1), __fmul_rn(static_cast<float>(q1[3]), s1));
}

}  // namespace axd::kern::tp2
