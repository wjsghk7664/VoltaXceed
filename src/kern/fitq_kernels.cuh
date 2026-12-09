#pragma once
// Volta sm_70+ FITQ 128-element rotated trellis kernels (GGUF types 58-63: FITQ_T2 .. FITQ_T5).
//
// Zero-stack-spill (STACK:0) SMEM-direct 4-step vectorized decoding across all 6 formats:
//   1. Register-only warp-shuffle R_128 = D(s_128) * H_128 forward transform + per-128-block INT8 quantizer
//      (FitqAct128 = 144 B = 4 * sizeof(block_q8_1), zero extra VRAM allocation in hc3::Scratch).
//   2. decode_4steps_smem<FTYPE>: loads 2-5 u32 words ONCE per 16 weights (8x fewer SMEM reads), eliminates
//      modulo/division, hoists block alignment, and turns k_syav/k_fitq0/k_fitq1 into compile-time immediates.
//   3. Batch-invariant dense GEMV kernels (exact rotated FP32 + Default-mode dp4a.u32.s32) supporting
//      multi-segment GemvArgs and EpStore / EpInject / EpCombine fused output stages with 128-bit vector loads.
//   4. Exact rotated FP32 routed-expert kernels (dense2 track: Mode::Exact / Mode::Reproducible / kcheck).
//   5. Grouped dp4a.u32.s32 routed-expert kernels (hc3 track: 2*n_ff split gate/up + fused SiLU*Mul+FWHT128+INT8
//      + down, specialized nc==1 fast path, 128-bit int4 activation loads, streaming ld.global.cs.nc.u32).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "exec/window.h"
#include "kern/deq.cuh"
#include "kern/fitq_smem_dec.cuh"
#include "kern/fitq_sp.cuh"
#include "kern/gemv.cuh"
#include "quant/fitq.h"

namespace vx::kern::fitq_k {

// 128-element rotated INT8 activation block: 144 B == 4 * sizeof(block_q8_1), 16-byte aligned qs[32].
struct alignas(16) FitqAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];
};
static_assert(sizeof(FitqAct128) == 144, "FitqAct128 must match 4 x block_q8_1 (144 bytes)");

inline thread_local int g_fitq_disable_dense_dp4a = 0;

struct ScopedDenseDp4aDisable {
  bool active = false;
  explicit ScopedDenseDp4aDisable(bool disable) : active(disable) {
    if (active) ++g_fitq_disable_dense_dp4a;
  }
  ~ScopedDenseDp4aDisable() {
    if (active) --g_fitq_disable_dense_dp4a;
  }
};

inline bool dense_dp4a_enabled() {
  if (g_fitq_disable_dense_dp4a > 0) return false;
  static const bool flag = [] {
    const char* s = std::getenv("VX_FITQ_DENSE_DP4A");
    return (s && *s) ? (std::atoi(s) != 0) : true;
  }();
  return flag;
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

// 100%-in-register R_128 = D(s_128) * H_128 forward transform across one warp (32 lanes x 4 floats = 128 elems).
__device__ __forceinline__ void fwht128_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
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
  v0 *= quant::fitq::kInvSqrt128;
  v1 *= quant::fitq::kInvSqrt128;
  v2 *= quant::fitq::kInvSqrt128;
  v3 *= quant::fitq::kInvSqrt128;
}

// Quantize one warp's 128 floats -> FitqAct128 (in-register R_128 + per-128 amax/sum_a, zero SMEM).
__device__ __forceinline__ void quant_act128_in_reg(float v0, float v1, float v2, float v3, int lane, FitqAct128* dst) {
  fwht128_sign_in_reg(v0, v1, v2, v3, lane);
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

// Evict-first streaming global load for MoE weights (preserves L2 for dense weights & activations).
__device__ __forceinline__ uint32_t wld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

// Warp-cooperative coalesced load of nbytes (2-byte aligned) into sm_u32 with zero global over-read.
// STREAM_CS=true uses ld.global.cs.nc.u32 (MoE); STREAM_CS=false uses wld (dense L2-cached).
template <bool STREAM_CS = false>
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
    sm_u32[i] = STREAM_CS ? wld_cs_u32(s4 + i) : wld(s4 + i);
  }
  if ((total & 2) != 0 && lane == 0) {
    sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
  }
  return lead;
}

// ============================================================================================================
// 1. Dense GEMV v2 Kernels (Exact rotated FP32 & Default-mode dp4a.u32.s32, STACK:0, 128-bit vector loads)
// ============================================================================================================

template <int FTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 2)
fitq_gemv2_f32_kernel(const GemvArgs a, const EP ep) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_x[T][4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[tok][bj])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<false>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float bsum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) bsum[t] = 0.0f;

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      const float d = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
      const int t_beg = sub * 4;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float w0 = static_cast<float>(q[st] & 0xFFu) - Tr::kCentre;
        const float w1 = static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre;
        const float w2 = static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre;
        const float w3 = static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[t][bi])[t_beg + st];
          float p = bsum[t];
          p = fmaf(w0, xf.x, p);
          p = fmaf(w1, xf.y, p);
          p = fmaf(w2, xf.z, p);
          p = fmaf(w3, xf.w, p);
          bsum[t] = p;
        }
      }
#pragma unroll
      for (int t = 0; t < T; ++t) bsum[t] *= d;
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = bsum[t];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int FTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 3)
fitq_gemv2_dp4a_kernel(const GemvArgs a, const EP ep) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ FitqAct128 sm_x[T][4];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, &sm_x[tok][bj]);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<false>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float d_val = 0.0f;
    int32_t idot[T];
#pragma unroll
    for (int t = 0; t < T; ++t) idot[t] = 0;

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      d_val = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bi].qs)[sub];
        int32_t isum = 0;
        isum = dp4a_u8s8(q[0], xq4.x, isum);
        isum = dp4a_u8s8(q[1], xq4.y, isum);
        isum = dp4a_u8s8(q[2], xq4.z, isum);
        isum = dp4a_u8s8(q[3], xq4.w, isum);
        idot[t] = isum;
      }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      int32_t isum = idot[t];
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
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int FTYPE, int T, class EP>
inline void launch_fitq_gemv2_t(const GemvArgs& a, cudaStream_t st, const EP& ep) {
  if (a.total_rows <= 0) return;
  const unsigned blocks = static_cast<unsigned>((a.total_rows + 7) / 8);
  if (dense_dp4a_enabled()) {
    fitq_gemv2_dp4a_kernel<FTYPE, T, EP><<<blocks, 256, 0, st>>>(a, ep);
  } else {
    fitq_gemv2_f32_kernel<FTYPE, T, EP><<<blocks, 256, 0, st>>>(a, ep);
  }
}

template <int FTYPE, class EP>
inline void launch_fitq_gemv2(const GemvArgs& a, int T, cudaStream_t st, const EP& ep) {
  switch (T) {
    case 1: launch_fitq_gemv2_t<FTYPE, 1, EP>(a, st, ep); break;
    case 2: launch_fitq_gemv2_t<FTYPE, 2, EP>(a, st, ep); break;
    case 3: launch_fitq_gemv2_t<FTYPE, 3, EP>(a, st, ep); break;
    case 4: launch_fitq_gemv2_t<FTYPE, 4, EP>(a, st, ep); break;
    default: launch_fitq_gemv2_t<FTYPE, 8, EP>(a, st, ep); break;
  }
}

// ============================================================================================================
// 2. Dense2 Exact Rotated FP32 Routed-Expert Kernels (Mode::Exact / Mode::Reproducible / kcheck, STACK:0)
// ============================================================================================================

template <int FTYPE>
__global__ void __launch_bounds__(256, 3)
fitq_expert_gate_up2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                            const float* x, Dims d, float* hbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_x[4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : (d.ff - 1);

  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base + static_cast<int64_t>(jc) * row_bytes,
                          base + slab_bytes + static_cast<int64_t>(jc) * row_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  const int nb = d.H >> 7;

  float acc[2] = {0.0f, 0.0f};
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int lead = stage_fitq_bytes_warp<true>(wr[m] + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
      __syncwarp();
      float p = 0.0f;
      if (bi < rem) {
        const int boff = lead + bi * BB;
        const int base_w = boff >> 2;
        const bool odd = (boff & 2) != 0;
        const float sc = fitq_smem_d(sm_w[warp], base_w, odd);
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
        const int t_beg = sub * 4;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[bi])[t_beg + st];
          p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, xf.x, p);
          p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, xf.y, p);
          p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, xf.z, p);
          p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, xf.w, p);
        }
        p *= sc;
      }
      __syncwarp();
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
      acc[m] += p;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
    hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(acc[0]) * acc[1];
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 3)
fitq_expert_down2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                         int64_t down_row, const float* h, Dims d, float* out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_h[4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < d.H;
  const int oc = valid ? o : (d.H - 1);

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab + static_cast<int64_t>(oc) * down_row;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;
  const int nb = d.ff >> 7;

  float acc = 0.0f;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float p = 0.0f;
    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      const float sc = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
      const int t_beg = sub * 4;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float4 hf = reinterpret_cast<const float4*>(sm_h[bi])[t_beg + st];
        p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, hf.x, p);
        p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, hf.y, p);
        p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, hf.z, p);
        p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, hf.w, p);
      }
      p *= sc;
    }
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    acc += p;
    __syncthreads();
  }

  if (valid && lane == 0) {
    out[static_cast<int64_t>(cell) * d.H + o] = acc;
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 4)
fitq_expert_gate_up2_sp_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                               const float* x, Dims d, float* hbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int P = Tr::kBlockBytes - 2;

  __shared__ float sm_x[4][128];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : (d.ff - 1);

  const int nb = d.H >> 7;
  const int64_t row_p = static_cast<int64_t>(nb) * P;
  const int64_t mat_p = static_cast<int64_t>(d.ff) * row_p;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* pr[2] = {base + static_cast<int64_t>(jc) * row_p,
                          base + slab_bytes + static_cast<int64_t>(jc) * row_p};
  const uint16_t* dr[2] = {
      reinterpret_cast<const uint16_t*>(base + mat_p) + static_cast<int64_t>(jc) * nb,
      reinterpret_cast<const uint16_t*>(base + slab_bytes + mat_p) + static_cast<int64_t>(jc) * nb};
  const float* xr = x + static_cast<int64_t>(r) * d.H;

  float acc[2] = {0.0f, 0.0f};
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
      FitqSpRaw<FTYPE> raw;
      fitq_sp_load_rem<FTYPE, true>(pr[m], dr[m], nb, b0, rem, lane, raw);
      float sc;
      uint32_t q[4];
      fitq_sp_decode4<FTYPE>(raw, lane, sc, q);
      float p = 0.0f;
      if (bi < rem) {
        const int t_beg = sub * 4;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[bi])[t_beg + st];
          p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, xf.x, p);
          p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, xf.y, p);
          p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, xf.z, p);
          p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, xf.w, p);
        }
        p *= sc;
      }
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
      acc[m] += p;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
    hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(acc[0]) * acc[1];
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 4)
fitq_expert_down2_sp_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                            const float* h, Dims d, float* out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int P = Tr::kBlockBytes - 2;

  __shared__ float sm_h[4][128];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < d.H;
  const int oc = valid ? o : (d.H - 1);

  const int nb = d.ff >> 7;
  const int64_t row_p = static_cast<int64_t>(nb) * P;
  const uint8_t* mat = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab;
  const uint8_t* prow = mat + static_cast<int64_t>(oc) * row_p;
  const uint16_t* drow = reinterpret_cast<const uint16_t*>(mat + static_cast<int64_t>(d.H) * row_p) + static_cast<int64_t>(oc) * nb;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;

  float acc = 0.0f;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    FitqSpRaw<FTYPE> raw;
    fitq_sp_load_rem<FTYPE, true>(prow, drow, nb, b0, rem, lane, raw);
    float sc;
    uint32_t q[4];
    fitq_sp_decode4<FTYPE>(raw, lane, sc, q);

    float p = 0.0f;
    if (bi < rem) {
      const int t_beg = sub * 4;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float4 hf = reinterpret_cast<const float4*>(sm_h[bi])[t_beg + st];
        p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, hf.x, p);
        p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, hf.y, p);
        p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, hf.z, p);
        p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, hf.w, p);
      }
      p *= sc;
    }
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    acc += p;
    __syncthreads();
  }

  if (valid && lane == 0) {
    out[static_cast<int64_t>(cell) * d.H + o] = acc;
  }
}

// ============================================================================================================
// 3. HC3 Grouped dp4a.u32.s32 Routed-Expert Kernels (STACK:0, nc==1 fast path, 128-bit int4 loads, ld.cs.nc)
//    Reuses hc3::Scratch::xq and hc3::Scratch::hq directly via FitqAct128 (144 B == 4 * sizeof(block_q8_1)).
// ============================================================================================================

[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_quant_x_kernel(const exec::WindowHeader* hdr, const float* x, int H, int max_rows, FitqAct128* dst) {
  const int n_rows = min(hdr->n_rows, max_rows);
  const int nb = H >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= n_rows * nb) return;
  const int r = idx / nb;
  const int b = idx - r * nb;
  const int lane = threadIdx.x & 31;
  const float4 xv = __ldg(reinterpret_cast<const float4*>(
      x + static_cast<int64_t>(r) * H + static_cast<int64_t>(b) * 128 + lane * 4));
  quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, dst + idx);
}

// Grouped gate/up dp4a kernel: flattens 2*n_ff rows (0..n_ff-1 = gate, n_ff..2*n_ff-1 = up) across persistent CTAs.
// Specialized nc==1 fast path cuts register & shuffle work 4x for decode R=1..4; multi-nc reuses decoded q[4] across tokens.
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_gulop_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                      const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                      const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
                      int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = n_embd >> 7;
  const int total_rows = 2 * n_ff;
  const int row_tiles = (total_rows + 7) >> 3;
  const int stride = static_cast<int>(gridDim.x);

  int first_rt = static_cast<int>(blockIdx.x);
  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);

      if (nc == 1) {
        const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 8 + warp;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;

          float acc0 = 0.0f;
          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = stage_fitq_bytes_warp<true>(w_ptr + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
            __syncwarp();

            float sc = 0.0f;
            int32_t isum = 0;
            const FitqAct128* ax = nullptr;
            if (bi < rem) {
              const int boff = lead + bi * BB;
              const int base_w = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp], base_w, odd);
              uint32_t q[4];
              decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
              ax = xq0 + (b0 + bi);
              const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
              isum = dp4a_u8s8(q[0], xq4.x, isum);
              isum = dp4a_u8s8(q[1], xq4.y, isum);
              isum = dp4a_u8s8(q[2], xq4.z, isum);
              isum = dp4a_u8s8(q[3], xq4.w, isum);
            }
            __syncwarp();
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
              v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc0 += v;
          }
          if (valid && lane == 0) {
            (is_up ? up_out : gate_out)[static_cast<int64_t>(ec) * n_ff + j] = acc0;
          }
        }
      } else {
        int toks[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];

        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 8 + warp;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;

          float acc[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = stage_fitq_bytes_warp<true>(w_ptr + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
            __syncwarp();

            float sc = 0.0f;
            int32_t idot[GRP_NC_MAX];
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;

            if (bi < rem) {
              const int boff = lead + bi * BB;
              const int base_w = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp], base_w, odd);
              uint32_t q[4];
              decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                  int32_t isum = 0;
                  isum = dp4a_u8s8(q[0], xq4.x, isum);
                  isum = dp4a_u8s8(q[1], xq4.y, isum);
                  isum = dp4a_u8s8(q[2], xq4.z, isum);
                  isum = dp4a_u8s8(q[3], xq4.w, isum);
                  idot[c] = isum;
                }
              }
            }
            __syncwarp();
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                int32_t isum = idot[c];
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                float v = 0.0f;
                if (bi < rem && sub == 0) {
                  const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
                }
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                acc[c] += v;
              }
            }
          }

          if (valid && lane == 0) {
            float* dst = is_up ? up_out : gate_out;
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) dst[static_cast<int64_t>(ec + c) * n_ff + j] = acc[c];
            }
          }
        }
      }
      first_rt -= row_tiles;
      while (first_rt < 0) first_rt += stride;
    }
  }
}

// Opt 3: Fused SwiGLU + In-Register BS=128 FWHT + INT8 Quant directly into FitqAct128 (reusing sc.hq).
// Packs 100% active warps across ANY nb (4, 5, 6, 8, ...): 1 warp per (entry, block), grid = (cells * nb + 7) / 8 CTAs.
[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                               const int* __restrict__ grp_start, const int* __restrict__ n_groups_ptr,
                               int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x) * 8 + warp;
  if (idx >= total_entries * nb) return;
  const int e = idx / nb;
  const int b = idx - e * nb;
  const int off = b * 128 + lane * 4;
  const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + static_cast<int64_t>(e) * n_ff + off));
  const float4 uv = __ldg(reinterpret_cast<const float4*>(up + static_cast<int64_t>(e) * n_ff + off));
  quant_act128_in_reg(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w, lane,
                      hq + idx);
}

[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_hbuf_entries_kernel(const float* __restrict__ hbuf, const int* __restrict__ grp_start,
                             const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                             int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cell = ent_dst[e];
  const float* hr = hbuf + static_cast<int64_t>(cell) * n_ff;
  FitqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const int off = b * 128 + lane * 4;
    const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + off));
    quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, dst + b);
  }
}

// Grouped expert down dp4a kernel: STACK:0, nc==1 fast path, 128-bit int4 loads, streaming ld.cs.nc.
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_exp_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                         const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                         const FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                         int n_ff, int n_embd, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < n_embd;
  const int oc = valid ? o : (n_embd - 1);
  const int nb = n_ff >> 7;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(oc) * d_row;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);

      if (nc == 1) {
        const FitqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t isum = 0;
          const FitqAct128* ah = nullptr;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            const int base_w = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp], base_w, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
            ah = hq0 + (b0 + bi);
            const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
            isum = dp4a_u8s8(q[0], hq4.x, isum);
            isum = dp4a_u8s8(q[1], hq4.y, isum);
            isum = dp4a_u8s8(q[2], hq4.z, isum);
            isum = dp4a_u8s8(q[3], hq4.w, isum);
          }
          __syncwarp();
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          float v = 0.0f;
          if (bi < rem && sub == 0) {
            v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
          }
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          acc0 += v;
        }
        if (valid && lane == 0) {
          dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o] = acc0;
        }
      } else {
        float acc[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t idot[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            const int base_w = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp], base_w, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
                int32_t isum = 0;
                isum = dp4a_u8s8(q[0], hq4.x, isum);
                isum = dp4a_u8s8(q[1], hq4.y, isum);
                isum = dp4a_u8s8(q[2], hq4.z, isum);
                isum = dp4a_u8s8(q[3], hq4.w, isum);
                idot[c] = isum;
              }
            }
          }
          __syncwarp();
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t isum = idot[c];
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = 0.0f;
              if (bi < rem && sub == 0) {
                const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
              }
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              acc[c] += v;
            }
          }
        }

        if (valid && lane == 0) {
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) dbuf[static_cast<int64_t>(ent_dst[ec + c]) * n_embd + o] = acc[c];
          }
        }
      }
    }
  }
}

// Helper for nb==4 (n_ff==512) grouped expert down: computes 1 output row using SMEM-cached FitqAct128.
template <int FTYPE, int GRP_NC_MAX = 4>
__device__ __forceinline__ void fitq_hc3_down_nb4_row(
    const uint8_t* __restrict__ wrow, const FitqAct128 (&sm_hq)[GRP_NC_MAX][4],
    const int* __restrict__ ent_dst, int ec, int nc, int o, bool valid, int n_embd,
    int lane, int bi, int sub, uint32_t* sm_w_warp, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;

  const int lead = stage_fitq_bytes_warp<true>(wrow, 4 * BB, lane, sm_w_warp);
  __syncwarp();

  const int boff = lead + bi * BB;
  const int base_w = boff >> 2;
  const bool odd = (boff & 2) != 0;
  const float sc = fitq_smem_d(sm_w_warp, base_w, odd);
  uint32_t q[4];
  decode_4steps_smem<FTYPE>(sm_w_warp, base_w, odd, sub, q);

  if (nc == 1) {
    const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[0][bi].qs)[sub];
    int32_t isum = dp4a_u8s8(q[0], hq4.x, 0);
    isum = dp4a_u8s8(q[1], hq4.y, isum);
    isum = dp4a_u8s8(q[2], hq4.z, isum);
    isum = dp4a_u8s8(q[3], hq4.w, isum);
    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
    float v = 0.0f;
    if (sub == 0) {
      v = __fmaf_rn(-Tr::kCentre, sm_hq[0][bi].sum_a, static_cast<float>(isum)) * (sc * sm_hq[0][bi].scale);
    }
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    if (valid && lane == 0) {
      dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o] = v;
    }
  } else {
    int32_t idot[GRP_NC_MAX];
#pragma unroll
    for (int c = 0; c < GRP_NC_MAX; ++c) {
      int32_t isum = 0;
      if (c < nc) {
        const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[c][bi].qs)[sub];
        isum = dp4a_u8s8(q[0], hq4.x, isum);
        isum = dp4a_u8s8(q[1], hq4.y, isum);
        isum = dp4a_u8s8(q[2], hq4.z, isum);
        isum = dp4a_u8s8(q[3], hq4.w, isum);
      }
      idot[c] = isum;
    }
#pragma unroll
    for (int c = 0; c < GRP_NC_MAX; ++c) {
      if (c < nc) {
        int32_t isum = idot[c];
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        float v = 0.0f;
        if (sub == 0) {
          v = __fmaf_rn(-Tr::kCentre, sm_hq[c][bi].sum_a, static_cast<float>(isum)) * (sc * sm_hq[c][bi].scale);
        }
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        if (valid && lane == 0) {
          dbuf[static_cast<int64_t>(ent_dst[ec + c]) * n_embd + o] = v;
        }
      }
    }
  }
}

// Fast-path grouped expert down kernel for n_ff==512 (nb==4, e.g. Qwen4):
// 16 output rows/CTA (2 adjacent rows/warp -> 2x fewer CTAs) + CTA-shared SMEM FitqAct128 cache (16x fewer global hq reads, <5 KB SMEM, STACK:0).
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_exp_down_nb4_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                             const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                             const FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                             int n_embd, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;
  static_assert(sizeof(FitqAct128) == 36 * sizeof(uint32_t), "FitqAct128 must be 36 u32 words");

  __shared__ FitqAct128 sm_hq[GRP_NC_MAX][4];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
  const int o1 = o0 + 1;
  const bool valid0 = o0 < n_embd;
  const bool valid1 = o1 < n_embd;
  const int oc0 = valid0 ? o0 : (n_embd - 1);
  const int oc1 = valid1 ? o1 : (n_embd - 1);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const uint8_t* wrow0 = base + static_cast<int64_t>(oc0) * d_row;
    const uint8_t* wrow1 = base + static_cast<int64_t>(oc1) * d_row;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const int nwords = nc * (4 * 36);
      const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(hq + static_cast<int64_t>(ec) * 4);
      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sm_hq[0][0]);
      for (int wi = tid; wi < nwords; wi += 256) {
        dst_u32[wi] = __ldg(src_u32 + wi);
      }
      __syncthreads();

      fitq_hc3_down_nb4_row<FTYPE, GRP_NC_MAX>(wrow0, sm_hq, ent_dst, ec, nc, o0, valid0, n_embd,
                                               lane, bi, sub, sm_w[warp], dbuf);
      __syncwarp();
      fitq_hc3_down_nb4_row<FTYPE, GRP_NC_MAX>(wrow1, sm_hq, ent_dst, ec, nc, o1, valid1, n_embd,
                                               lane, bi, sub, sm_w[warp], dbuf);
      __syncthreads();
    }
  }
}

// ============================================================================================================
// 4. FITQ-SP Zero-SMEM Register-Direct HC3 Routed-Expert Kernels (STACK:0, 4 CTAs/SM, 2-Stage Prefetch)
//    Includes dedicated 1-wave 32-rows/CTA nb==5 (ff=640) down kernel with 100%-lane-active b=4 tail!
// ============================================================================================================

template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_gulop_sp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                         const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                         const FitqAct128* __restrict__ xq, int64_t up_off,
                         int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int P = Tr::kBlockBytes - 2;

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = n_embd >> 7;
  const int64_t row_p = static_cast<int64_t>(nb) * P;
  const int64_t mat_p = static_cast<int64_t>(n_ff) * row_p;
  const int total_rows = 2 * n_ff;
  const int stride = static_cast<int>(gridDim.x);
  const bool fast_rw2 = ((n_ff & 1) == 0) && ((nb & 3) == 0) && (nb >= 4);

  int first_rt = static_cast<int>(blockIdx.x);
  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);

      if (nc == 1 && fast_rw2) {
        // 2 adjacent rows/warp -> 2x FitqAct128 activation reuse + 2-stage software prefetch, ZERO SMEM!
        const int row_tiles = (total_rows + 15) >> 4;
        const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row0 = rt * 16 + warp * 2;
          const bool valid0 = row0 < total_rows;
          const int rc0 = valid0 ? row0 : (total_rows - 2);
          const bool is_up = rc0 >= n_ff;
          const int j0 = is_up ? (rc0 - n_ff) : rc0;
          const uint8_t* mat = base + (is_up ? up_off : 0);
          const uint8_t* prow0 = mat + static_cast<int64_t>(j0) * row_p;
          const uint8_t* prow1 = prow0 + row_p;
          const uint16_t* drow0 = reinterpret_cast<const uint16_t*>(mat + mat_p) + static_cast<int64_t>(j0) * nb;
          const uint16_t* drow1 = drow0 + nb;

          float acc0 = 0.0f, acc1 = 0.0f;
          FitqSpRaw<FTYPE> cur0, cur1;
          fitq_sp_load4<FTYPE, true>(prow0, drow0, nb, 0, lane, cur0);

          for (int b0 = 0; b0 < nb; b0 += 4) {
            fitq_sp_load4<FTYPE, true>(prow1, drow1, nb, b0, lane, cur1);
            const FitqAct128* ax = xq0 + (b0 + bi);
            const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
            const float xscale = (sub == 0) ? __ldg(&ax->scale) : 0.0f;
            const float xsuma = (sub == 0) ? __ldg(&ax->sum_a) : 0.0f;

            {
              float sc;
              uint32_t q[4];
              fitq_sp_decode4<FTYPE>(cur0, lane, sc, q);
              int32_t isum = dp4a_u8s8(q[0], xq4.x, 0);
              isum = dp4a_u8s8(q[1], xq4.y, isum);
              isum = dp4a_u8s8(q[2], xq4.z, isum);
              isum = dp4a_u8s8(q[3], xq4.w, isum);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = (sub == 0) ? (__fmaf_rn(-Tr::kCentre, xsuma, static_cast<float>(isum)) * (sc * xscale)) : 0.0f;
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              acc0 += v;
            }
            if (b0 + 4 < nb) {
              fitq_sp_load4<FTYPE, true>(prow0, drow0, nb, b0 + 4, lane, cur0);
            }
            {
              float sc;
              uint32_t q[4];
              fitq_sp_decode4<FTYPE>(cur1, lane, sc, q);
              int32_t isum = dp4a_u8s8(q[0], xq4.x, 0);
              isum = dp4a_u8s8(q[1], xq4.y, isum);
              isum = dp4a_u8s8(q[2], xq4.z, isum);
              isum = dp4a_u8s8(q[3], xq4.w, isum);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = (sub == 0) ? (__fmaf_rn(-Tr::kCentre, xsuma, static_cast<float>(isum)) * (sc * xscale)) : 0.0f;
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              acc1 += v;
            }
          }
          if (valid0 && lane == 0) {
            float* dst = (is_up ? up_out : gate_out) + static_cast<int64_t>(ec) * n_ff + j0;
            dst[0] = acc0;
            dst[1] = acc1;
          }
        }
        first_rt -= row_tiles;
        while (first_rt < 0) first_rt += stride;
      } else {
        const int row_tiles = (total_rows + 7) >> 3;
        int toks[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];

        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 8 + warp;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* mat = base + (is_up ? up_off : 0);
          const uint8_t* prow = mat + static_cast<int64_t>(j) * row_p;
          const uint16_t* drow = reinterpret_cast<const uint16_t*>(mat + mat_p) + static_cast<int64_t>(j) * nb;

          float acc[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            FitqSpRaw<FTYPE> raw{};
            fitq_sp_load_rem<FTYPE, true>(prow, drow, nb, b0, rem, lane, raw);
            float sc;
            uint32_t q[4];
            fitq_sp_decode4<FTYPE>(raw, lane, sc, q);

            if (nc == 1) {
              int32_t isum = 0;
              const FitqAct128* ax = nullptr;
              if (bi < rem) {
                ax = xq + static_cast<int64_t>(toks[0]) * nb + (b0 + bi);
                const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                isum = dp4a_u8s8(q[0], xq4.x, 0);
                isum = dp4a_u8s8(q[1], xq4.y, isum);
                isum = dp4a_u8s8(q[2], xq4.z, isum);
                isum = dp4a_u8s8(q[3], xq4.w, isum);
              }
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = 0.0f;
              if (bi < rem && sub == 0) {
                v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
              }
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              acc[0] += v;
            } else {
              int32_t idot[GRP_NC_MAX];
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                int32_t isum = 0;
                if (bi < rem && c < nc) {
                  const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                  isum = dp4a_u8s8(q[0], xq4.x, 0);
                  isum = dp4a_u8s8(q[1], xq4.y, isum);
                  isum = dp4a_u8s8(q[2], xq4.z, isum);
                  isum = dp4a_u8s8(q[3], xq4.w, isum);
                }
                idot[c] = isum;
              }
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  int32_t isum = idot[c];
                  isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                  isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                  isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                  float v = 0.0f;
                  if (bi < rem && sub == 0) {
                    const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                    v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
                  }
                  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                  acc[c] += v;
                }
              }
            }
          }

          if (valid && lane == 0) {
            float* dst = is_up ? up_out : gate_out;
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) dst[static_cast<int64_t>(ec + c) * n_ff + j] = acc[c];
            }
          }
        }
        first_rt -= row_tiles;
        while (first_rt < 0) first_rt += stride;
      }
    }
  }
}

// Helper for FITQ-SP nb==4 row decode + dp4a against SMEM FitqAct128 (ZERO weight SMEM, STACK:0).
template <int FTYPE, int GRP_NC_MAX = 4>
__device__ __forceinline__ void fitq_hc3_down_nb4_sp_finish(
    const FitqSpRaw<FTYPE>& raw, const FitqAct128 (&sm_hq)[GRP_NC_MAX][4],
    const int* __restrict__ ent_dst, int ec, int nc, int o, bool valid, int n_embd,
    int lane, int bi, int sub, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  float sc;
  uint32_t q[4];
  fitq_sp_decode4<FTYPE>(raw, lane, sc, q);

  if (nc == 1) {
    const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[0][bi].qs)[sub];
    int32_t isum = dp4a_u8s8(q[0], hq4.x, 0);
    isum = dp4a_u8s8(q[1], hq4.y, isum);
    isum = dp4a_u8s8(q[2], hq4.z, isum);
    isum = dp4a_u8s8(q[3], hq4.w, isum);
    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
    float v = (sub == 0) ? (__fmaf_rn(-Tr::kCentre, sm_hq[0][bi].sum_a, static_cast<float>(isum)) * (sc * sm_hq[0][bi].scale)) : 0.0f;
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    if (valid && lane == 0) dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o] = v;
  } else {
    int32_t idot[GRP_NC_MAX];
#pragma unroll
    for (int c = 0; c < GRP_NC_MAX; ++c) {
      int32_t isum = 0;
      if (c < nc) {
        const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[c][bi].qs)[sub];
        isum = dp4a_u8s8(q[0], hq4.x, 0);
        isum = dp4a_u8s8(q[1], hq4.y, isum);
        isum = dp4a_u8s8(q[2], hq4.z, isum);
        isum = dp4a_u8s8(q[3], hq4.w, isum);
      }
      idot[c] = isum;
    }
#pragma unroll
    for (int c = 0; c < GRP_NC_MAX; ++c) {
      if (c < nc) {
        int32_t isum = idot[c];
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        float v = (sub == 0) ? (__fmaf_rn(-Tr::kCentre, sm_hq[c][bi].sum_a, static_cast<float>(isum)) * (sc * sm_hq[c][bi].scale)) : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        if (valid && lane == 0) dbuf[static_cast<int64_t>(ent_dst[ec + c]) * n_embd + o] = v;
      }
    }
  }
}

// FITQ-SP fast-path grouped expert down kernel for n_ff==512 (nb==4, e.g. Qwen4):
// 16 output rows/CTA (2 rows/warp overlapped prefetch), ZERO weight SMEM (2.3 KB SMEM -> 4 CTAs/SM, STACK:0).
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 4)
fitq_hc3_exp_down_nb4_sp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                                const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                                const FitqAct128* __restrict__ hq, int64_t down_off,
                                int n_embd, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int P = Tr::kBlockBytes - 2;
  constexpr int64_t kRowP = 4 * P;

  __shared__ FitqAct128 sm_hq[GRP_NC_MAX][4];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
  const int o1 = o0 + 1;
  const bool valid0 = o0 < n_embd;
  const bool valid1 = o1 < n_embd;
  const int oc0 = valid0 ? o0 : (n_embd - 1);
  const int oc1 = valid1 ? o1 : (n_embd - 1);
  const int64_t mat_p = static_cast<int64_t>(n_embd) * kRowP;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* mat = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const uint8_t* prow0 = mat + static_cast<int64_t>(oc0) * kRowP;
    const uint8_t* prow1 = mat + static_cast<int64_t>(oc1) * kRowP;
    const uint16_t* dbase = reinterpret_cast<const uint16_t*>(mat + mat_p);
    const uint16_t* drow0 = dbase + static_cast<int64_t>(oc0) * 4;
    const uint16_t* drow1 = dbase + static_cast<int64_t>(oc1) * 4;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const int nwords = nc * (4 * 36);
      const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(hq + static_cast<int64_t>(ec) * 4);
      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sm_hq[0][0]);
      for (int wi = tid; wi < nwords; wi += 256) dst_u32[wi] = __ldg(src_u32 + wi);
      __syncthreads();

      FitqSpRaw<FTYPE> raw0, raw1;
      fitq_sp_load4<FTYPE, true>(prow0, drow0, 4, 0, lane, raw0);
      fitq_sp_load4<FTYPE, true>(prow1, drow1, 4, 0, lane, raw1);

      fitq_hc3_down_nb4_sp_finish<FTYPE, GRP_NC_MAX>(raw0, sm_hq, ent_dst, ec, nc, o0, valid0, n_embd,
                                                     lane, bi, sub, dbuf);
      fitq_hc3_down_nb4_sp_finish<FTYPE, GRP_NC_MAX>(raw1, sm_hq, ent_dst, ec, nc, o1, valid1, n_embd,
                                                     lane, bi, sub, dbuf);
      __syncthreads();
    }
  }
}

// FITQ-SP dedicated 1-wave grouped expert down kernel for n_ff==640 (nb==5, e.g. Flash-Next P6):
// 32 output rows/CTA (4 rows/warp -> 80 CTAs for H=2560 = exact 1-wave on V100!), ZERO weight SMEM (2.9 KB SMEM -> 4 CTAs/SM):
//   - Blocks b=0..3: 4 rows processed with 2-stage software prefetch (all 32 lanes active)
//   - Block  b=4   : ALL 4 rows decoded simultaneously via fitq_sp_load1_x4 / decode1_x4 (100% 32-lane active, zero idle lanes!)
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 4)
fitq_hc3_exp_down_nb5_sp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                                const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                                const FitqAct128* __restrict__ hq, int64_t down_off,
                                int n_embd, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int P = Tr::kBlockBytes - 2;
  constexpr int64_t kRowP = 5 * P;

  __shared__ FitqAct128 sm_hq[GRP_NC_MAX][5];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o_base = static_cast<int>(blockIdx.x) * 32 + warp * 4;
  int oc[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) oc[r] = (o_base + r < n_embd) ? (o_base + r) : (n_embd - 1);
  const int o_my = o_base + bi;
  const bool valid_my = o_my < n_embd;
  const int oc_my = valid_my ? o_my : (n_embd - 1);
  const int64_t mat_p = static_cast<int64_t>(n_embd) * kRowP;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* mat = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const uint16_t* dbase = reinterpret_cast<const uint16_t*>(mat + mat_p);
    const uint8_t* prow[4];
    const uint16_t* drow[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      prow[r] = mat + static_cast<int64_t>(oc[r]) * kRowP;
      drow[r] = dbase + static_cast<int64_t>(oc[r]) * 5;
    }
    const uint8_t* prow_my = mat + static_cast<int64_t>(oc_my) * kRowP;
    const uint16_t* drow_my = dbase + static_cast<int64_t>(oc_my) * 5;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const int nwords = nc * (5 * 36);
      const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(hq + static_cast<int64_t>(ec) * 5);
      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sm_hq[0][0]);
      for (int wi = tid; wi < nwords; wi += 256) dst_u32[wi] = __ldg(src_u32 + wi);
      __syncthreads();

      // Quarter-warp bi's lane sub==0 stores row (o_base + bi)'s b=0..3 partial sum for each token c < nc.
      float acc_my[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) acc_my[c] = 0.0f;

      FitqSpRaw<FTYPE> cur;
      fitq_sp_load4<FTYPE, true>(prow[0], drow[0], 5, 0, lane, cur);

#pragma unroll
      for (int r = 0; r < 4; ++r) {
        FitqSpRaw<FTYPE> nxt;
        if (r + 1 < 4) fitq_sp_load4<FTYPE, true>(prow[r + 1], drow[r + 1], 5, 0, lane, nxt);

        float sc;
        uint32_t q[4];
        fitq_sp_decode4<FTYPE>(cur, lane, sc, q);

        if (nc == 1) {
          const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[0][bi].qs)[sub];
          int32_t isum = dp4a_u8s8(q[0], hq4.x, 0);
          isum = dp4a_u8s8(q[1], hq4.y, isum);
          isum = dp4a_u8s8(q[2], hq4.z, isum);
          isum = dp4a_u8s8(q[3], hq4.w, isum);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          float v = (sub == 0) ? (__fmaf_rn(-Tr::kCentre, sm_hq[0][bi].sum_a, static_cast<float>(isum)) * (sc * sm_hq[0][bi].scale)) : 0.0f;
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          if (bi == r && sub == 0) acc_my[0] = v;
        } else {
          int32_t idot[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            int32_t isum = 0;
            if (c < nc) {
              const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[c][bi].qs)[sub];
              isum = dp4a_u8s8(q[0], hq4.x, 0);
              isum = dp4a_u8s8(q[1], hq4.y, isum);
              isum = dp4a_u8s8(q[2], hq4.z, isum);
              isum = dp4a_u8s8(q[3], hq4.w, isum);
            }
            idot[c] = isum;
          }
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t isum = idot[c];
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = (sub == 0) ? (__fmaf_rn(-Tr::kCentre, sm_hq[c][bi].sum_a, static_cast<float>(isum)) * (sc * sm_hq[c][bi].scale)) : 0.0f;
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              if (bi == r && sub == 0) acc_my[c] = v;
            }
          }
        }
        if (r + 1 < 4) cur = nxt;
      }

      // Tail block b=4: all 4 rows simultaneously across the 4 quarter-warps (100% 32-lane active!)
      FitqSpRaw<FTYPE> tail;
      fitq_sp_load1_x4<FTYPE, true>(prow_my, drow_my, 5, 4, lane, tail);
      float sc4;
      uint32_t q4[4];
      fitq_sp_decode1_x4<FTYPE>(tail, lane, sc4, q4);

      if (nc == 1) {
        const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[0][4].qs)[sub];
        int32_t isum = dp4a_u8s8(q4[0], hq4.x, 0);
        isum = dp4a_u8s8(q4[1], hq4.y, isum);
        isum = dp4a_u8s8(q4[2], hq4.z, isum);
        isum = dp4a_u8s8(q4[3], hq4.w, isum);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        if (sub == 0 && valid_my) {
          const float v4 = __fmul_rn(__fmaf_rn(-Tr::kCentre, sm_hq[0][4].sum_a, static_cast<float>(isum)),
                                     __fmul_rn(sc4, sm_hq[0][4].scale));
          dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o_my] = __fadd_rn(acc_my[0], v4);
        }
      } else {
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) {
          if (c < nc) {
            const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[c][4].qs)[sub];
            int32_t isum = dp4a_u8s8(q4[0], hq4.x, 0);
            isum = dp4a_u8s8(q4[1], hq4.y, isum);
            isum = dp4a_u8s8(q4[2], hq4.z, isum);
            isum = dp4a_u8s8(q4[3], hq4.w, isum);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            if (sub == 0 && valid_my) {
              const float v4 = __fmul_rn(__fmaf_rn(-Tr::kCentre, sm_hq[c][4].sum_a, static_cast<float>(isum)),
                                         __fmul_rn(sc4, sm_hq[c][4].scale));
              dbuf[static_cast<int64_t>(ent_dst[ec + c]) * n_embd + o_my] = __fadd_rn(acc_my[c], v4);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// Generic FITQ-SP grouped expert down kernel for arbitrary nb (ZERO SMEM, STACK:0, 4 CTAs/SM).
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 4)
fitq_hc3_exp_down_sp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                            const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                            const FitqAct128* __restrict__ hq, int64_t down_off,
                            int n_ff, int n_embd, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int P = Tr::kBlockBytes - 2;

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < n_embd;
  const int oc = valid ? o : (n_embd - 1);
  const int nb = n_ff >> 7;
  const int64_t row_p = static_cast<int64_t>(nb) * P;
  const int64_t mat_p = static_cast<int64_t>(n_embd) * row_p;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* mat = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const uint8_t* prow = mat + static_cast<int64_t>(oc) * row_p;
    const uint16_t* drow = reinterpret_cast<const uint16_t*>(mat + mat_p) + static_cast<int64_t>(oc) * nb;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      float acc[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

      for (int b0 = 0; b0 < nb; b0 += 4) {
        const int rem = min(4, nb - b0);
        FitqSpRaw<FTYPE> raw;
        fitq_sp_load_rem<FTYPE, true>(prow, drow, nb, b0, rem, lane, raw);
        float sc;
        uint32_t q[4];
        fitq_sp_decode4<FTYPE>(raw, lane, sc, q);

        if (nc == 1) {
          int32_t isum = 0;
          const FitqAct128* ah = nullptr;
          if (bi < rem) {
            ah = hq + static_cast<int64_t>(ec) * nb + (b0 + bi);
            const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
            isum = dp4a_u8s8(q[0], hq4.x, 0);
            isum = dp4a_u8s8(q[1], hq4.y, isum);
            isum = dp4a_u8s8(q[2], hq4.z, isum);
            isum = dp4a_u8s8(q[3], hq4.w, isum);
          }
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          float v = 0.0f;
          if (bi < rem && sub == 0) {
            v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
          }
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          acc[0] += v;
        } else {
          int32_t idot[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            int32_t isum = 0;
            if (bi < rem && c < nc) {
              const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
              const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
              isum = dp4a_u8s8(q[0], hq4.x, 0);
              isum = dp4a_u8s8(q[1], hq4.y, isum);
              isum = dp4a_u8s8(q[2], hq4.z, isum);
              isum = dp4a_u8s8(q[3], hq4.w, isum);
            }
            idot[c] = isum;
          }
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t isum = idot[c];
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = 0.0f;
              if (bi < rem && sub == 0) {
                const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
              }
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              acc[c] += v;
            }
          }
        }
      }

      if (valid && lane == 0) {
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) {
          if (c < nc) dbuf[static_cast<int64_t>(ent_dst[ec + c]) * n_embd + o] = acc[c];
        }
      }
    }
  }
}

}  // namespace vx::kern::fitq_k
