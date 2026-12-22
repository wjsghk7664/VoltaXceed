#pragma once
// S4 prefill tensor-core GEMM.
//   y[t][o] = epi( sum_i W[o][i] * x[t][i] )   for many tokens t (a prefill chunk, or the cells routed to one expert)
// Numerics (graded via reference check against src/ref):
//   - weights: each GGUF 32-element group is decoded in registers into INTEGER codes (i-quant grid value x sign,
//     kvalues, int8, Q6_K q - 32, K-quant q; BF16 values times a power of two) that fp16 holds exactly, plus the group's
//     fp32 scale(s) (the same products as deq.cuh) and, for Q4_K / Q5_K, the min term handled through the group sum of x.
//   - activations: one power-of-two scale per token puts the row maximum in [2^14, 2^15); the scaled value is split
//     into an fp16 hi and an fp16 lo half (~22 bits; halves below the fp16 normal range are flushed, so the error is
//     at most 2^-29 of the row maximum there). V100 tensor cores lose precision on subnormal fp16 inputs.
//   - mma.sync.m8n8k4 (fp16 x fp16 -> fp32), hi and lo each (HILO), or hi only (single fp16, the faster variant to be
//     verified on its own). Every group of 16 or 32 inputs runs into a fresh accumulator that is folded into the
//     running sum with one fp32 FMA by the group scale: the V100 accumulator truncates (round toward zero), and short
//     chains keep that bias at the 2^-24 level.
//   - batch invariance: a row's k order is fixed (groups ascending, no tile-dependent split-K), so a token's
//     result does not depend on the other tokens of its tile, on padding or on the tile it lands in.
// Tile: a CTA = 4 warps x 32 weight rows each = 128 rows (<= 168 registers, 3 CTAs = 12 warps per SM: >= 2 MMA warps
// per SM sub-partition), and 32 tokens (4 n-blocks of 8). Each lane decodes the weights of one row (the A operand
// stays in registers and never goes
// through shared memory); the B operand (x hi / lo) is read through L1.
// Fragment layout of mma.m8n8k4: quad pair
// q = (lane >> 2) & 3; A row / B column slot j = (lane & 3) + 4 (lane >> 4); the D element i of a lane sits at row
// slot (lane & 1) + 2 ((i >> 1) & 1) + 4 (lane >> 4) and column slot (lane & 2) + (i & 1) + 4 (i >> 2).
// Provenance: exact-split activation decomposition and mma.m8n8k4 fragment map by VoltaXceed
// (MIT, VoltaXceed); register-direct weight decode into MMA and >= 2 MMA warps per sub-partition after
// Strata (commit 8183c6b6, MIT (c) 2026 Niko1221 and the Strata contributors).
#include "gpu/arch_policy.cuh"
#include "kern/deq.cuh"
#include "kern/gemv.cuh"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include <cuda_bf16.h>
#endif
#include "kern/fitq_sp.cuh"
#include "quant/fitq.h"
#include "quant/vtq.h"
#include "quant/nl3.h"
#include "quant/nl4.h"

namespace vx::kern {

// ---- activations: fp32 rows -> scaled fp16 hi / lo + per-token scale + per-group sums ------------------------------
// xs[t] = 2^-e (multiply a result by it), xsum[t][g] = sum of the scaled values of group g (Q4_K / Q5_K min term).
inline constexpr float kPfMinNormal = 6.103515625e-05f;  // 2^-14, the smallest normal fp16

__device__ __forceinline__ __half pf_flush(float v) {
  const __half h = __float2half_rn(v);
  return fabsf(__half2float(h)) < kPfMinNormal ? __float2half_rn(0.f) : h;
}

// x hi / lo are stored in MMA B-fragment order: 16-byte chunks (8 inputs) of 8 consecutive rows side by side,
// [row / 8][K / 8][row % 8][8], so a warp's fragment load (8 rows x 16 bytes of one chunk) is one 128-byte line instead
// of 8 (eliminates uncoalesced L1/TEX stalls on fragment loads). Row t's chunk
// c is the 16-byte unit pf_x4(t, K) + 8 c; a buffer of n rows takes round8(n) x K halves. Only the addresses change.
__host__ __device__ __forceinline__ int64_t pf_x4(int t, int K) {
  return static_cast<int64_t>(t >> 3) * static_cast<int64_t>(K) + static_cast<int64_t>(t & 7);
}
inline constexpr int64_t pf_x_rows(int64_t n) { return (n + 7) / 8 * 8; }

// grid: one block per token row (n rows), 256 threads. K a multiple of 32.
[[maybe_unused]] static __global__ void __launch_bounds__(256) pf_prep_x_kernel(const float* x, int64_t ldx, int K, int n, __half* xh, __half* xl,
                                                        float* xs, float* xsum) {
  __shared__ float sh[32];
  const int t = blockIdx.x;
  if (t >= n) return;
  const float* xr = x + static_cast<int64_t>(t) * ldx;
  float mx = 0.f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) mx = fmaxf(mx, fabsf(xr[i]));
  // block max (order-free)
  mx = warp_max_pos_f32(mx);
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x < 32) {
    float m = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
    m = warp_max_pos_f32(m);
    if (threadIdx.x == 0) sh[0] = m;
  }
  __syncthreads();
  mx = sh[0];
  int e = 0;
  if (mx > 0.f && isfinite(mx)) e = min(100, max(-114, 14 - ilogbf(mx)));
  const float sc = ldexpf(1.f, e);
  if (threadIdx.x == 0) xs[t] = ldexpf(1.f, -e);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int64_t base = 8 * static_cast<int64_t>(pf_x4(t, K)) + (lane & 7);  // element lane of the group's chunk lane / 8
  for (int g = w; g < K / 32; g += nw) {  // one warp per group: lane = element
    const float v = xr[32 * g + lane] * sc;
    const __half h = pf_flush(v);
    const int64_t at = base + 64 * (4 * g + (lane >> 3));
    xh[at] = h;
    if (xl) xl[at] = pf_flush(v - __half2float(h));
    const float s = group_sum<32>(v);
    if (lane == 0) xsum[static_cast<int64_t>(t) * (K / 32) + g] = s;
  }
}

// Expert-order copy of prepared rows: position p of `order` (cells grouped by expert) gets row order[p] / div of the
// source (div = n_used: the cell's token). A block fills one 8-row block of the destination (consecutive threads write
// consecutive 16-byte units); the values are copied, so the GEMM sees the same numbers in tile-contiguous rows.
// grid: (n_pos + 7) / 8 blocks, 256 threads. hl: copy the lo half too.
[[maybe_unused]] static __global__ void __launch_bounds__(256) pf_gather_x_kernel(const __half* sh, const __half* sl, const float* ss, const float* ssum,
                                                          const int32_t* order, int n_pos, int K, int div, int hl, __half* dh,
                                                          __half* dl, float* ds, float* dsum, const int32_t* n_tiles = nullptr) {
  const int p0 = blockIdx.x * 8, r = threadIdx.x & 7, p = p0 + r;
  if (p >= n_pos || (n_tiles && p >= n_tiles[1])) return;
  const int o = order[p];
  if (o < 0) return;  // a pad position (pf_moe_plan_kernel)
  const int src = o / div, C = K / 8, G = K / 32;
  const uint4* s4h = reinterpret_cast<const uint4*>(sh) + pf_x4(src, K);
  const uint4* s4l = reinterpret_cast<const uint4*>(sl) + pf_x4(src, K);
  uint4* d4h = reinterpret_cast<uint4*>(dh) + pf_x4(p, K);
  uint4* d4l = reinterpret_cast<uint4*>(dl) + pf_x4(p, K);
  for (int c = threadIdx.x >> 3; c < C; c += 32) {
    d4h[8 * c] = s4h[8 * c];
    if (hl) d4l[8 * c] = s4l[8 * c];
  }
  if (threadIdx.x < 8) ds[p] = ss[src];
  for (int g = threadIdx.x >> 3; g < G; g += 32) dsum[static_cast<int64_t>(p) * G + g] = ssum[static_cast<int64_t>(src) * G + g];
}

// ---- weight decode into integer codes ---------------------------------------------------------------------------
// c[i] = fp16 pair (code 2i low, code 2i + 1 high) of group g; weight = s0 * code (elements 0..15) / s1 * code
// (16..31), minus m for Q4_K / Q5_K (m times the group sum of x).
template <int T> struct PfFmt {
  static constexpr bool split16 = false;   // the two halves of a group have different scales
  static constexpr bool has_min = false;   // per-group min (x sums staged in shared memory)
  static constexpr bool has_min16 = false; // per-16-element min (Q2_K: x sums via all-ones Tensor Core MMA)
};
template <> struct PfFmt<T_Q4_1> { static constexpr bool split16 = false, has_min = true, has_min16 = false; };
template <> struct PfFmt<T_Q5_1> { static constexpr bool split16 = false, has_min = true, has_min16 = false; };
template <> struct PfFmt<T_GGML_NVFP4> { static constexpr bool split16 = true, has_min = false, has_min16 = false; };
template <> struct PfFmt<T_Q2_K> { static constexpr bool split16 = true, has_min = false, has_min16 = true; };
template <> struct PfFmt<T_Q3_K> { static constexpr bool split16 = true, has_min = false, has_min16 = false; };
template <> struct PfFmt<T_Q6_K> { static constexpr bool split16 = true, has_min = false, has_min16 = false; };
template <> struct PfFmt<T_IQ1_M> { static constexpr bool split16 = true, has_min = false, has_min16 = false; };
template <> struct PfFmt<T_IQ2_XS> { static constexpr bool split16 = true, has_min = false, has_min16 = false; };
template <> struct PfFmt<T_IQ2_S> { static constexpr bool split16 = true, has_min = false, has_min16 = false; };
template <> struct PfFmt<T_NVFP4> { static constexpr bool split16 = true, has_min = false, has_min16 = false; };
template <> struct PfFmt<T_NVFP3> { static constexpr bool split16 = true, has_min = false, has_min16 = false; };
template <> struct PfFmt<T_Q4_K> { static constexpr bool split16 = false, has_min = true, has_min16 = false; };
template <> struct PfFmt<T_Q5_K> { static constexpr bool split16 = false, has_min = true, has_min16 = false; };

__device__ __forceinline__ uint32_t pf_pk(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// memory policies: global (read-only path) or shared (the GEMM stages each warp's weight rows there)
struct PfMemG {
  __device__ static __forceinline__ uint32_t ld(const uint32_t* p) { return __ldg(p); }
  __device__ static __forceinline__ uint4 ld4(const uint4* p) { return __ldg(p); }
};
struct PfMemS {
  __device__ static __forceinline__ uint32_t ld(const uint32_t* p) { return *p; }
  __device__ static __forceinline__ uint4 ld4(const uint4* p) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);  // 4-byte aligned only in the staging layout
    return make_uint4(q[0], q[1], q[2], q[3]);
  }
};
// bytes [p, p + 4 NW) as NW words, p 2-byte aligned (src/kern/kcommon.cuh Words with a memory policy)
template <int NW, class Mm>
struct WordsM {
  uint32_t w[NW];
  __device__ __forceinline__ void load(const uint8_t* p) {
    // the aligned word by pointer arithmetic, not an integer round trip: p keeps its address space, so staging reads
    // compile to LDS rather than generic LD (a generic load may alias anything)
    const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 3);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p - mis);
    const uint32_t sh = mis * 8;
    uint32_t prev = Mm::ld(q);
#pragma unroll
    for (int i = 0; i < NW; ++i) {
      const uint32_t next = (i + 1 < NW || mis != 0) ? Mm::ld(q + i + 1) : 0u;
      w[i] = __funnelshift_r(prev, next, sh);
      prev = next;
    }
  }
  __device__ __forceinline__ uint32_t byte(int i) const { return (w[i >> 2] >> ((i & 3) * 8)) & 0xffu; }
  __device__ __forceinline__ uint32_t u16(int i) const { return byte(i) | (byte(i + 1) << 8); }
  __device__ __forceinline__ uint32_t u32(int i) const {
    return byte(i) | (byte(i + 1) << 8) | (byte(i + 2) << 16) | (byte(i + 3) << 24);
  }
};
// i-quant lookup tables (global, or the CTA's shared copies)
struct PfTab {
  const uint32_t* iq1s = d_iq1s_grid_gpu;
  const uint64_t* iq2xxs = d_iq2xxs_grid;
  const uint64_t* iq2xs = d_iq2xs_grid;
  const uint64_t* iq2s = d_iq2s_grid;
  const uint32_t* iq3xxs = d_iq3xxs_grid;
  const uint32_t* iq3s = d_iq3s_grid;
  const uint8_t* ksigns = d_ksigns_iq2xs;
  const int8_t* kvalues = d_kvalues_iq4nl;
  uint32_t kv4[4] = {0u, 0u, 0u, 0u};  // IQ4_NL / IQ4_XS: the 16 int8 values in 4 words (pf_tab16), set by the kernel
};

template <class Mm> __device__ __forceinline__ void pf_codes_f16(const PfTab& tb, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint4* p = reinterpret_cast<const uint4*>(b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 v = Mm::ld4(p + i);
    c[4 * i] = v.x, c[4 * i + 1] = v.y, c[4 * i + 2] = v.z, c[4 * i + 3] = v.w;
  }
  s0 = s1 = 1.f;
  m = 0.f;
}
// F32: 22-bit two-limb decomposition (wh + 2^-11 wl) scaled into [2^14, 2^15). Re-reading from shared memory in the
// second pass avoids carrying a second 16-word code array live across the first MMA pass (0 B register spill).
template <class Mm, bool LO = false>
__device__ __forceinline__ void pf_codes_f32(const uint8_t* b, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) mx = fmaxf(mx, fabsf(__uint_as_float(Mm::ld(p + i))));
  const int e = (mx > 0.f && isfinite(mx)) ? min(100, max(-114, 14 - ilogbf(mx))) : 0;
  const float pe = __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float v0 = __uint_as_float(Mm::ld(p + 2 * i)) * pe;
    const float v1 = __uint_as_float(Mm::ld(p + 2 * i + 1)) * pe;
    const __half h0 = pf_flush(v0), h1 = pf_flush(v1);
    if constexpr (!LO) {
      const __half2 h = __halves2half2(h0, h1);
      c[i] = *reinterpret_cast<const uint32_t*>(&h);
    } else {
      const float r0 = v0 - __half2float(h0);
      const float r1 = v1 - __half2float(h1);
      const __half l0 = isfinite(r0) ? pf_flush(r0 * 2048.f) : __float2half_rn(0.f);
      const __half l1 = isfinite(r1) ? pf_flush(r1 * 2048.f) : __float2half_rn(0.f);
      const __half2 l = __halves2half2(l0, l1);
      c[i] = *reinterpret_cast<const uint32_t*>(&l);
    }
  }
  s0 = s1 = __uint_as_float(static_cast<uint32_t>((LO ? 116 : 127) - e) << 23);
  m = 0.f;
}
// BF16: the group's values times 2^e (largest in [2^14, 2^15)) are exact fp16 down to 2^-28 of the largest; smaller
// ones round or flush (at most 2^-29 of the largest).
template <class Mm> __device__ __forceinline__ void pf_codes_bf16(const PfTab& tb, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint4* p = reinterpret_cast<const uint4*>(b);
  uint32_t u[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 v = Mm::ld4(p + i);
    u[4 * i] = v.x, u[4 * i + 1] = v.y, u[4 * i + 2] = v.z, u[4 * i + 3] = v.w;
  }
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) mx = fmaxf(mx, fmaxf(fabsf(__uint_as_float(u[i] << 16)), fabsf(__uint_as_float(u[i] & 0xffff0000u))));
  const int e = (mx > 0.f && isfinite(mx)) ? min(100, max(-114, 14 - ilogbf(mx))) : 0;
  // e in [-114, 100]: 2^e and 2^-e are normal fp32, so v * 2^e is the correctly rounded v 2^e - the same bits as ldexpf(v, e)
  // (no -ftz in this build), without its per-element range handling
  const float pe = __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));
    const __half lo = pf_flush(bf.x * pe), hi = pf_flush(bf.y * pe);
#else
    const __half lo = pf_flush(__uint_as_float(u[i] << 16) * pe), hi = pf_flush(__uint_as_float(u[i] & 0xffff0000u) * pe);
#endif
    const __half2 h = __halves2half2(lo, hi);
    c[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  s0 = s1 = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
  m = 0.f;
}
// Integer codes straight to fp16 bits (no int -> float -> half): a byte u becomes the fp16 0x64uu = 1024 + u, and one
// HSUB2 of 1024 + off leaves u - off exactly (|u - off| < 1024; u = off gives +0, as converting the integer 0 does).
// Grid magnitudes are never 0, so a sign is the fp16 sign bit. Same values as pf_pk(float(v0), float(v1)).
__device__ __forceinline__ uint32_t pf_hsub(uint32_t a, uint32_t m) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
  // Pascal sm_61 GP102/GP104 executes native __hsub2 (HADD2) at 1:64 rate; convert via full-rate FP32 instead.
  const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
  const float2 fm_ = __half22float2(*reinterpret_cast<const __half2*>(&m));
  const __half2 r = __floats2half2_rn(fa.x - fm_.x, fa.y - fm_.y);
  return *reinterpret_cast<const uint32_t*>(&r);
#else
  const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&m));
  return *reinterpret_cast<const uint32_t*>(&r);
#endif
}
// bytes (u0 u1 u2 u3) of w -> c0 = (u0, u1), c1 = (u2, u3) as u - off; m = fp16 pair of 1024 + off
__device__ __forceinline__ void pf_bytes_h2(uint32_t w, uint32_t m, uint32_t& c0, uint32_t& c1) {
  c0 = pf_hsub(__byte_perm(w, 0x64u, 0x4140), m);
  c1 = pf_hsub(__byte_perm(w, 0x64u, 0x4342), m);
}
inline constexpr uint32_t kPfH1024 = 0x64006400u;  // fp16 pair (1024, 1024)
inline constexpr uint32_t kPfH1025 = 0x64016401u;  // 1024 + 1 (Q2_0 / TQ1_0 / TQ2_0: value = code - 1)
inline constexpr uint32_t kPfH1028 = 0x64046404u;  // 1024 + 4 (Q3_K: value = code - 4)
inline constexpr uint32_t kPfH1031 = 0x64076407u;  // 1024 + 7 (IQ1_S / IQ1_M: 8 * nib - 7)
inline constexpr uint32_t kPfH1032 = 0x64086408u;  // 1024 + 8 (Q4_0: value = nib - 8)
inline constexpr uint32_t kPfH1033 = 0x64096409u;  // 1024 + 9 (IQ1_S / IQ1_M: 8 * nib - 9)
inline constexpr uint32_t kPfH1040 = 0x64106410u;  // 1024 + 16 (Q5_0: value = q5 - 16)
inline constexpr uint32_t kPfH1056 = 0x64206420u;  // 1024 + 32 (Q6_K)
inline constexpr uint32_t kPfH1152 = 0x64806480u;  // 1024 + 128 (int8 codes stored as u = q + 128)

// 2-byte-aligned uint16 load via pointer arithmetic (preserves shared/global address space without reading past block end)
template <class Mm>
__device__ __forceinline__ uint32_t pf_ld_u16(const uint8_t* p) {
  const uint32_t mp = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 3);
  return (Mm::ld(reinterpret_cast<const uint32_t*>(p - mp)) >> (mp * 8)) & 0xffffu;
}

// 4-bit mask b4 (bits 0..3) expanded into bit 4 (0x10) of bytes 0..3
__device__ __forceinline__ uint32_t pf_q5_hb4(uint32_t b4) {
  return (((b4 & 0xfu) * 0x00204081u) & 0x01010101u) << 4;
}

// TQ1_0 base-3 SWAR: 4 packed ternary bytes in w -> 4 unsigned trits {0, 1, 2} for power-of-3 multiplier p3 in {1, 3, 9, 27, 81}
__device__ __forceinline__ uint32_t pf_tq1_swar4(uint32_t w, uint32_t p3) {
  const uint32_t e0 = ((w & 0x00ff00ffu) * p3) & 0x00ff00ffu;
  const uint32_t o0 = (((w >> 8) & 0x00ff00ffu) * p3) & 0x00ff00ffu;
  return (((e0 * 3u) >> 8) & 0x00030003u) | ((o0 * 3u) & 0x03000300u);
}
// sign bits of 8 grid values (bit j: value j negative) as the fp16 sign mask of values 2P, 2P + 1; y = s8 x 0x8001
// (= s8 | s8 << 15, no overlap for s8 < 256)
template <int P>
__device__ __forceinline__ uint32_t pf_sign_pair(uint32_t y) {
  return (y << (15 - 2 * P)) & 0x80008000u;
}
// a 16-entry int8 table in 4 words looked up by the 8 nibbles of q (llama.cpp ggml-cuda vecdotq.cuh
// get_int_from_table_16, MIT; __byte_perm uses the low 3 bits of a selector nibble): lo = values of the low nibbles of
// bytes 0..3 of q, hi = of the high nibbles
__device__ __forceinline__ void pf_tab16(uint32_t q, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
  const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
  const uint32_t r0 = __byte_perm(__byte_perm(t[0], t[1], q), __byte_perm(t[2], t[3], q), sel);
  const uint32_t r1 = __byte_perm(__byte_perm(t[0], t[1], q >> 16), __byte_perm(t[2], t[3], q >> 16), sel >> 16);
  lo = __byte_perm(r0, r1, 0x6420);
  hi = __byte_perm(r0, r1, 0x7531);
}

template <class Mm> __device__ __forceinline__ void pf_codes_q8_0(const PfTab& tb, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  WordsM<8, Mm> q;
  q.load(b + 2);
  s0 = s1 = f16f(h.u16(0));
  m = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) pf_bytes_h2(q.w[k] ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);
}
template <class Mm> __device__ __forceinline__ void pf_codes_iq4nl(const PfTab& tb, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  WordsM<4, Mm> q;
  q.load(b + 2);
  s0 = s1 = f16f(h.u16(0));
  m = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {  // byte i of word k = codes 4 k + i: low nibbles -> c[2k], c[2k+1]; high -> c[8+2k], c[9+2k]
    uint32_t lo, hi;
    pf_tab16(q.w[k], tb.kv4, lo, hi);
    pf_bytes_h2(lo ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);
    pf_bytes_h2(hi ^ 0x80808080u, kPfH1152, c[8 + 2 * k], c[9 + 2 * k]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_q2_0(const PfTab& tb, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  s0 = s1 = f16f(h.u16(0));
  m = 0.f;
  WordsM<2, Mm> w;
  w.load(b + 2 + 8 * g);
  // 2-bit codes q (value q - 1) straight to fp16 bits: 0x6400 | q = 1024 + q, minus 1025 (no I2F / F2F: the old
  // int -> float -> half path cost 2 + 2 slow-pipe instructions a pair). Byte k holds codes 4k .. 4k + 3.
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t t = w.byte(k);
    c[2 * k] = pf_hsub(kPfH1024 | (t & 3u) | ((t << 14) & 0x30000u), kPfH1025);
    c[2 * k + 1] = pf_hsub(kPfH1024 | ((t >> 4) & 3u) | ((t << 10) & 0x30000u), kPfH1025);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_iq4xs(const PfTab& tb, const uint8_t* b, int ib, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  const uint32_t w0 = Mm::ld(p), w1 = Mm::ld(p + 1);
  const float d = f16f(w0 & 0xffffu);
  const uint32_t sh = w0 >> 16;
  const uint32_t sl = (w1 >> (8 * (ib / 2))) & 0xffu;
  const int ls = static_cast<int>(((sl >> (4 * (ib % 2))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
  s0 = s1 = fm(d, static_cast<float>(ls - 32));
  m = 0.f;
  const uint32_t* q = p + 2 + 4 * ib;
#pragma unroll
  for (int k = 0; k < 4; ++k) {  // byte i of word k: code 4 k + i (low nibble) and 4 k + i + 16 (high nibble)
    uint32_t lo, hi;
    pf_tab16(Mm::ld(q + k), tb.kv4, lo, hi);
    pf_bytes_h2(lo ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);
    pf_bytes_h2(hi ^ 0x80808080u, kPfH1152, c[8 + 2 * k], c[9 + 2 * k]);
  }
}
// Q4_K / Q5_K scale + min of sub-block j from the 12 packed scale bytes (s0 = bytes 0..3, s1 = 4..7, s2 = 8..11),
// branch-free byte selects: src/kern/dense_gemv.cuh k4_scale_min (dense track), same values as deq.cuh scale_min_k4
__device__ __forceinline__ void pf_k4_scale_min(int j, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t& sc, uint32_t& mn) {
  const uint32_t sel = 0x4440u | static_cast<uint32_t>(j & 3);
  const uint32_t b0 = __byte_perm(s0, 0, sel), b1 = __byte_perm(s1, 0, sel), b2 = __byte_perm(s2, 0, sel);
  const bool hi = j >= 4;
  sc = hi ? ((b2 & 0xfu) | ((b0 >> 6) << 4)) : (b0 & 63u);
  mn = hi ? ((b2 >> 4) | ((b1 >> 6) << 4)) : (b1 & 63u);
}
template <class Mm> __device__ __forceinline__ void pf_codes_q4k(const PfTab& tb, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  const uint32_t w0 = Mm::ld(p);
  const float d = f16f(w0 & 0xffffu), mn = f16f(w0 >> 16);
  uint32_t s, mm;
  pf_k4_scale_min(g, Mm::ld(p + 1), Mm::ld(p + 2), Mm::ld(p + 3), s, mm);
  s0 = s1 = fm(d, static_cast<float>(s));
  m = fm(mn, static_cast<float>(mm));
  const uint32_t* q = p + 4 + 8 * (g / 2);
  const int shift = (g & 1) * 4;
#pragma unroll
  for (int k = 0; k < 8; ++k) pf_bytes_h2((Mm::ld(q + k) >> shift) & 0x0f0f0f0fu, kPfH1024, c[2 * k], c[2 * k + 1]);
}
template <class Mm> __device__ __forceinline__ void pf_codes_q5k(const PfTab& tb, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  const uint32_t w0 = Mm::ld(p);
  const float d = f16f(w0 & 0xffffu), mn = f16f(w0 >> 16);
  uint32_t s, mm;
  pf_k4_scale_min(g, Mm::ld(p + 1), Mm::ld(p + 2), Mm::ld(p + 3), s, mm);
  s0 = s1 = fm(d, static_cast<float>(s));
  m = fm(mn, static_cast<float>(mm));
  const int cc = g / 2;
  const int hbit = 2 * cc + (g & 1);  // bit of each qh byte that adds 16
  const uint32_t* qh = p + 4;
  const uint32_t* ql = p + 12 + 8 * cc;
  const int shift = (g & 1) * 4;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t x = (Mm::ld(ql + k) >> shift) & 0x0f0f0f0fu;
    const uint32_t hb = ((Mm::ld(qh + k) >> hbit) & 0x01010101u) << 4;
    pf_bytes_h2(x | hb, kPfH1024, c[2 * k], c[2 * k + 1]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_q6k(const PfTab& tb, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const int n = g / 4, qq = g % 4;
  WordsM<8, Mm> ql, qh;
  ql.load(b + 64 * n + 32 * (qq & 1));
  qh.load(b + 128 + 32 * n);
  // scales of the group: int8 bytes 192 + 8 n + 2 qq (= 192 + 2 g) and the next; d: f16 at 208 (2-byte aligned: one word each)
  // aligned words by pointer arithmetic (keeps the address space: LDS from the staging rows, see WordsM)
  const uint8_t *ps = b + 192 + 2 * g, *pd = b + 208;
  const uint32_t ms = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ps) & 3), md = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pd) & 3);
  const uint32_t ws = Mm::ld(reinterpret_cast<const uint32_t*>(ps - ms)) >> (ms * 8);
  const uint32_t wd = Mm::ld(reinterpret_cast<const uint32_t*>(pd - md)) >> (md * 8);
  const float d = f16f(wd & 0xffffu);
  s0 = fm(d, static_cast<float>(static_cast<int8_t>(ws & 0xffu)));
  s1 = fm(d, static_cast<float>(static_cast<int8_t>((ws >> 8) & 0xffu)));
  m = 0.f;
  const int lsh = (qq >> 1) * 4, hsh = 2 * qq;
#pragma unroll
  for (int k = 0; k < 8; ++k) {  // codes 4 k .. 4 k + 3: low 4 bits from ql, high 2 from qh, minus 32
    const uint32_t x = ((ql.w[k] >> lsh) & 0x0f0f0f0fu) | (((qh.w[k] >> hsh) & 0x03030303u) << 4);
    pf_bytes_h2(x, kPfH1056, c[2 * k], c[2 * k + 1]);
  }
}
// 8 grid magnitudes (bytes of lo, hi) with their sign byte s8 -> c[0..3]
__device__ __forceinline__ void pf_grid8(uint32_t lo, uint32_t hi, uint32_t s8, uint32_t* c) {
  const uint32_t y = (s8 & 0xffu) * 0x8001u;
  pf_bytes_h2(lo, kPfH1024, c[0], c[1]);
  pf_bytes_h2(hi, kPfH1024, c[2], c[3]);
  c[0] ^= pf_sign_pair<0>(y), c[1] ^= pf_sign_pair<1>(y), c[2] ^= pf_sign_pair<2>(y), c[3] ^= pf_sign_pair<3>(y);
}
template <class Mm> __device__ __forceinline__ void pf_codes_iq2xxs(const PfTab& tb, const uint8_t* b, int ib, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  WordsM<2, Mm> w;
  w.load(b + 2 + 8 * ib);
  const uint32_t a1 = w.w[1];
  s0 = s1 = fm(fm(d, 0.5f + static_cast<float>(a1 >> 28)), 0.25f);
  m = 0.f;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint64_t gr = tb.iq2xxs[w.byte(l)];
    pf_grid8(static_cast<uint32_t>(gr), static_cast<uint32_t>(gr >> 32), tb.ksigns[(a1 >> (7 * l)) & 127], c + 4 * l);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_iq2xs(const PfTab& tb, const uint8_t* b, int ib, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  WordsM<2, Mm> w;
  w.load(b + 2 + 8 * ib);
  WordsM<1, Mm> s;
  s.load(b + 66 + ib);
  const uint32_t sc = s.byte(0);
  s0 = fm(fm(d, 0.5f + static_cast<float>(sc & 0xf)), 0.25f);
  s1 = fm(fm(d, 0.5f + static_cast<float>(sc >> 4)), 0.25f);
  m = 0.f;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t q = w.u16(2 * l);
    const uint64_t gr = tb.iq2xs[q & 511];
    pf_grid8(static_cast<uint32_t>(gr), static_cast<uint32_t>(gr >> 32), tb.ksigns[q >> 9], c + 4 * l);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_iq2s(const PfTab& tb, const uint8_t* b, int ib, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  WordsM<1, Mm> qs, sg, hs, sc;
  qs.load(b + 2 + 4 * ib);
  sg.load(b + 2 + 32 + 4 * ib);
  hs.load(b + 66 + ib);
  sc.load(b + 74 + ib);
  const uint32_t s = sc.byte(0), qh = hs.byte(0);
  s0 = fm(fm(d, 0.5f + static_cast<float>(s & 0xf)), 0.25f);
  s1 = fm(fm(d, 0.5f + static_cast<float>(s >> 4)), 0.25f);
  m = 0.f;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint64_t gr = tb.iq2s[qs.byte(l) | ((qh << (8 - 2 * l)) & 0x300u)];
    pf_grid8(static_cast<uint32_t>(gr), static_cast<uint32_t>(gr >> 32), sg.byte(l), c + 4 * l);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_iq3xxs(const PfTab& tb, const uint8_t* b, int ib, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  WordsM<2, Mm> qs;
  qs.load(b + 2 + 8 * ib);
  WordsM<1, Mm> sa;
  sa.load(b + 66 + 4 * ib);
  const uint32_t aux32 = sa.w[0];
  s0 = s1 = fm(fm(d, 0.5f + static_cast<float>(aux32 >> 28)), 0.5f);
  m = 0.f;
#pragma unroll
  for (int l = 0; l < 4; ++l)
    pf_grid8(tb.iq3xxs[qs.byte(2 * l)], tb.iq3xxs[qs.byte(2 * l + 1)], tb.ksigns[(aux32 >> (7 * l)) & 127], c + 4 * l);
}
template <class Mm> __device__ __forceinline__ void pf_codes_iq3s(const PfTab& tb, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  WordsM<2, Mm> qs;
  qs.load(b + 2 + 8 * g);
  WordsM<1, Mm> sg, hb, sc;
  sg.load(b + 74 + 4 * g);
  hb.load(b + 66 + g);
  sc.load(b + 106 + g / 2);
  const uint32_t s = sc.byte(0), qh = hb.byte(0);
  s0 = s1 = fm(d, static_cast<float>(1 + 2 * static_cast<int>((g & 1) ? (s >> 4) : (s & 0xf))));
  m = 0.f;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t g1 = tb.iq3s[qs.byte(2 * l) | ((qh << (8 - 2 * l)) & 256u)];
    const uint32_t g2 = tb.iq3s[qs.byte(2 * l + 1) | ((qh << (7 - 2 * l)) & 256u)];
    pf_grid8(g1, g2, sg.byte(l), c + 4 * l);
  }
}

template <class Mm> __device__ __forceinline__ void pf_codes_mxfp4(const PfTab&, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  WordsM<4, Mm> q;
  q.load(b + 1);
  m = 0.f;
#if VX_ARCH_HAS_HW_FP4_CVT
  s0 = s1 = quant::nvfp::ue8m0_to_f32(static_cast<uint8_t>(h.byte(0)));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t h0 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(static_cast<uint8_t>(q.byte(2 * i)));
    const uint32_t h1 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(static_cast<uint8_t>(q.byte(2 * i + 1)));
    c[i] = __byte_perm(h0, h1, 0x5410u);
    c[8 + i] = __byte_perm(h0, h1, 0x7632u);
  }
#else
  // 2 * E2M1 in signed int8: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
  constexpr uint32_t kNvfp4Tab[4] = {0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu};
  s0 = s1 = quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>(h.byte(0)));
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t lo, hi;
    pf_tab16(q.w[k], kNvfp4Tab, lo, hi);
    pf_bytes_h2(lo ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);
    pf_bytes_h2(hi ^ 0x80808080u, kPfH1152, c[8 + 2 * k], c[9 + 2 * k]);
  }
#endif
}
template <class Mm> __device__ __forceinline__ void pf_codes_nvfp4(const PfTab&, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  WordsM<4, Mm> q;
  q.load(b + 2);
  m = 0.f;
#if VX_ARCH_HAS_HW_FP4_CVT
  s0 = quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(h.byte(0)));
  s1 = quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(h.byte(1)));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t h0 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(static_cast<uint8_t>(q.byte(2 * i)));
    const uint32_t h1 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(static_cast<uint8_t>(q.byte(2 * i + 1)));
    c[i] = __byte_perm(h0, h1, 0x5410u);
    c[8 + i] = __byte_perm(h0, h1, 0x7632u);
  }
#else
  constexpr uint32_t kNvfp4Tab[4] = {0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu};
  s0 = fm(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(h.byte(0))), 0.5f);
  s1 = fm(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(h.byte(1))), 0.5f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t lo, hi;
    pf_tab16(q.w[k], kNvfp4Tab, lo, hi);
    pf_bytes_h2(lo ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);
    pf_bytes_h2(hi ^ 0x80808080u, kPfH1152, c[8 + 2 * k], c[9 + 2 * k]);
  }
#endif
}
template <class Mm> __device__ __forceinline__ void pf_codes_nvfp3(const PfTab&, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> h;
  h.load(b);
  WordsM<3, Mm> q;
  q.load(b + 2);
  s0 = fm(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(h.byte(0))), quant::nvfp::kNvfp3InvScale);
  s1 = fm(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(h.byte(1))), quant::nvfp::kNvfp3InvScale);
  m = 0.f;
  const uint32_t L0 = q.w[0], L1 = q.w[1], H = q.w[2];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint32_t q0 = quant::nvfp::nvfp3_unpack_i8x4(L0, H, 0, g);
    const uint32_t q1 = quant::nvfp::nvfp3_unpack_i8x4(L1, H, 1, g);
    pf_bytes_h2(q0 ^ 0x80808080u, kPfH1152, c[2 * g], c[2 * g + 1]);
    pf_bytes_h2(q1 ^ 0x80808080u, kPfH1152, c[8 + 2 * g], c[8 + 2 * g + 1]);
  }
}

template <class Mm> __device__ __forceinline__ void pf_codes_q4_0(const PfTab&, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<4, Mm> q;
  q.load(b + 2);
  s0 = s1 = f16f(pf_ld_u16<Mm>(b));
  m = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    pf_bytes_h2(q.w[k] & 0x0f0f0f0fu, kPfH1032, c[2 * k], c[2 * k + 1]);
    pf_bytes_h2((q.w[k] >> 4) & 0x0f0f0f0fu, kPfH1032, c[8 + 2 * k], c[9 + 2 * k]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_q4_1(const PfTab&, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  const uint32_t w0 = Mm::ld(p);
  s0 = s1 = f16f(w0 & 0xffffu);
  m = -f16f(w0 >> 16);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t qw = Mm::ld(p + 1 + k);
    pf_bytes_h2(qw & 0x0f0f0f0fu, kPfH1024, c[2 * k], c[2 * k + 1]);
    pf_bytes_h2((qw >> 4) & 0x0f0f0f0fu, kPfH1024, c[8 + 2 * k], c[9 + 2 * k]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_q5_0(const PfTab&, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<5, Mm> w;
  w.load(b + 2);
  s0 = s1 = f16f(pf_ld_u16<Mm>(b));
  m = 0.f;
  const uint32_t qh = w.w[0];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t qw = w.w[1 + k];
    pf_bytes_h2((qw & 0x0f0f0f0fu) | pf_q5_hb4(qh >> (4 * k)), kPfH1040, c[2 * k], c[2 * k + 1]);
    pf_bytes_h2(((qw >> 4) & 0x0f0f0f0fu) | pf_q5_hb4(qh >> (16 + 4 * k)), kPfH1040, c[8 + 2 * k], c[9 + 2 * k]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_q5_1(const PfTab&, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  const uint32_t w0 = Mm::ld(p), qh = Mm::ld(p + 1);
  s0 = s1 = f16f(w0 & 0xffffu);
  m = -f16f(w0 >> 16);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t qw = Mm::ld(p + 2 + k);
    pf_bytes_h2((qw & 0x0f0f0f0fu) | pf_q5_hb4(qh >> (4 * k)), kPfH1024, c[2 * k], c[2 * k + 1]);
    pf_bytes_h2(((qw >> 4) & 0x0f0f0f0fu) | pf_q5_hb4(qh >> (16 + 4 * k)), kPfH1024, c[8 + 2 * k], c[9 + 2 * k]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_q8_1(const PfTab&, const uint8_t* b, int, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  s0 = s1 = f16f(Mm::ld(p) & 0xffffu);
  m = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) pf_bytes_h2(Mm::ld(p + 1 + k) ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);
}
template <class Mm> __device__ __forceinline__ void pf_codes_ggml_nvfp4(const PfTab&, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  const uint32_t sw = Mm::ld(p) >> (16 * g);
  s0 = quant::nvfp::ue4m3_to_f32_half(static_cast<uint8_t>(sw & 0xffu));
  s1 = quant::nvfp::ue4m3_to_f32_half(static_cast<uint8_t>((sw >> 8) & 0xffu));
  m = 0.f;
  constexpr uint32_t kNvfp4Tab[4] = {0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu};
  const uint32_t* q = p + 1 + 4 * g;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      uint32_t lo, hi;
      pf_tab16(Mm::ld(q + 2 * sub + k), kNvfp4Tab, lo, hi);
      pf_bytes_h2(lo ^ 0x80808080u, kPfH1152, c[8 * sub + 2 * k], c[8 * sub + 2 * k + 1]);
      pf_bytes_h2(hi ^ 0x80808080u, kPfH1152, c[8 * sub + 4 + 2 * k], c[8 * sub + 5 + 2 * k]);
    }
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_q1_0(const PfTab&, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> qw;
  qw.load(b + 2 + 4 * g);
  s0 = s1 = f16f(pf_ld_u16<Mm>(b));
  m = 0.f;
  const uint32_t bits = qw.w[0];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint32_t b0 = (bits >> (2 * i)) & 1u, b1 = (bits >> (2 * i + 1)) & 1u;
    c[i] = 0xbc00bc00u ^ (b0 << 15) ^ (b1 << 31);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_q2k(const PfTab&, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m0, float& m1) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  const uint32_t dm = Mm::ld(p + 20);
  const float dall = f16f(dm & 0xffffu), dmin = f16f(dm >> 16);
  const uint32_t sc16 = Mm::ld(p + (g >> 1)) >> (16 * (g & 1));
  const uint32_t sc0 = sc16 & 0xffu, sc1 = (sc16 >> 8) & 0xffu;
  s0 = fm(dall, static_cast<float>(sc0 & 0xfu));
  s1 = fm(dall, static_cast<float>(sc1 & 0xfu));
  m0 = fm(dmin, static_cast<float>(sc0 >> 4));
  m1 = fm(dmin, static_cast<float>(sc1 >> 4));
  const uint32_t* q = p + 4 + 8 * (g >> 2);
  const int shift = 2 * (g & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) pf_bytes_h2((Mm::ld(q + k) >> shift) & 0x03030303u, kPfH1024, c[2 * k], c[2 * k + 1]);
}
template <class Mm> __device__ __forceinline__ void pf_codes_q3k(const PfTab&, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<8, Mm> hm, qs;
  hm.load(b);
  qs.load(b + 32 + 32 * (g >> 2));
  WordsM<3, Mm> sc;
  sc.load(b + 96);
  const float dall = f16f(pf_ld_u16<Mm>(b + 108));
  const uint32_t wl = ((g & 2) ? sc.w[1] : sc.w[0]) >> (16 * (g & 1) + ((g & 4) ? 4 : 0));
  const uint32_t wh = sc.w[2] >> (16 * (g & 1) + 2 * (g >> 1));
  const int sc0 = static_cast<int>((wl & 0xfu) | ((wh & 3u) << 4));
  const int sc1 = static_cast<int>(((wl >> 8) & 0xfu) | (((wh >> 8) & 3u) << 4));
  s0 = fm(dall, static_cast<float>(sc0 - 32));
  s1 = fm(dall, static_cast<float>(sc1 - 32));
  m = 0.f;
  const int shift = 2 * (g & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t qu = ((qs.w[k] >> shift) & 0x03030303u) | (((hm.w[k] >> g) & 0x01010101u) << 2);
    pf_bytes_h2(qu, kPfH1028, c[2 * k], c[2 * k + 1]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_q8k(const PfTab&, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  s0 = s1 = __uint_as_float(Mm::ld(p));
  m = 0.f;
  const uint32_t* q = p + 1 + 8 * g;
#pragma unroll
  for (int k = 0; k < 8; ++k) pf_bytes_h2(Mm::ld(q + k) ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);
}
template <class Mm> __device__ __forceinline__ void pf_codes_iq1s(const PfTab& tb, const uint8_t* b, int ib, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<1, Mm> qsw;
  qsw.load(b + 2 + 4 * ib);
  const float dall = f16f(pf_ld_u16<Mm>(b));
  const uint32_t qh = pf_ld_u16<Mm>(b + 34 + 2 * ib);
  const float dl = fm(dall, static_cast<float>(2 * ((qh >> 12) & 7u) + 1));
  s0 = s1 = fm(dl, 0.125f);
  m = 0.f;
  const uint32_t bias = (qh & 0x8000u) ? kPfH1033 : kPfH1031;
#pragma unroll
  for (int il = 0; il < 4; ++il) {
    const uint32_t idx = qsw.byte(il) | (((qh >> (3 * il)) & 7u) << 8);
    const uint32_t gr = tb.iq1s[idx];
    pf_bytes_h2((gr & 0x0f0f0f0fu) << 3, bias, c[4 * il + 0], c[4 * il + 1]);
    pf_bytes_h2((gr >> 1) & 0x78787878u, bias, c[4 * il + 2], c[4 * il + 3]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_iq1m(const PfTab& tb, const uint8_t* b, int ib, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  const uint32_t qsw = Mm::ld(p + ib);
  const uint32_t qh16 = (Mm::ld(p + 8 + (ib >> 1)) >> (16 * (ib & 1))) & 0xffffu;
  const uint32_t w12 = Mm::ld(p + 12), w13 = Mm::ld(p + 13);
  const uint32_t sc0 = w12 & 0xffffu, sc1 = w12 >> 16, sc2 = w13 & 0xffffu, sc3 = w13 >> 16;
  const uint32_t scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
  const float dall = f16f(scale_u16);
  const uint32_t s16 = (((ib & 4) ? w13 : w12) >> (16 * ((ib >> 1) & 1))) & 0xffffu;
  const int sh_base = 6 * (ib & 1);
  s0 = fm(fm(dall, static_cast<float>(2 * ((s16 >> sh_base) & 7u) + 1)), 0.125f);
  s1 = fm(fm(dall, static_cast<float>(2 * ((s16 >> (sh_base + 3)) & 7u) + 1)), 0.125f);
  m = 0.f;
#pragma unroll
  for (int il = 0; il < 4; ++il) {
    const uint32_t qhb = (qh16 >> (8 * (il >> 1))) & 0xffu;
    const uint32_t bias = (qhb & (0x08u << (4 * (il & 1)))) ? kPfH1033 : kPfH1031;
    const uint32_t idx = ((qsw >> (8 * il)) & 0xffu) | (((qhb >> (4 * (il & 1))) & 7u) << 8);
    const uint32_t gr = tb.iq1s[idx];
    pf_bytes_h2((gr & 0x0f0f0f0fu) << 3, bias, c[4 * il + 0], c[4 * il + 1]);
    pf_bytes_h2((gr >> 1) & 0x78787878u, bias, c[4 * il + 2], c[4 * il + 3]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_tq1_0(const PfTab&, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  s0 = s1 = f16f(pf_ld_u16<Mm>(b + 52));
  m = 0.f;
  if (g < 5) {
    WordsM<8, Mm> qs;
    qs.load(b);
    const uint32_t p3 = (g == 0) ? 1u : ((0x511b0903u >> (8 * (g - 1))) & 0xffu);
#pragma unroll
    for (int k = 0; k < 8; ++k) pf_bytes_h2(pf_tq1_swar4(qs.w[k], p3), kPfH1025, c[2 * k], c[2 * k + 1]);
  } else if (g < 7) {
    WordsM<4, Mm> qs16;
    qs16.load(b + 32);
    const uint32_t p3_lo = (g == 5) ? 1u : 9u, p3_hi = (g == 5) ? 3u : 27u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      pf_bytes_h2(pf_tq1_swar4(qs16.w[k], p3_lo), kPfH1025, c[2 * k], c[2 * k + 1]);
      pf_bytes_h2(pf_tq1_swar4(qs16.w[k], p3_hi), kPfH1025, c[8 + 2 * k], c[9 + 2 * k]);
    }
  } else {
    WordsM<4, Mm> qs16;
    qs16.load(b + 32);
    WordsM<1, Mm> qhw;
    qhw.load(b + 48);
#pragma unroll
    for (int k = 0; k < 4; ++k) pf_bytes_h2(pf_tq1_swar4(qs16.w[k], 81u), kPfH1025, c[2 * k], c[2 * k + 1]);
    pf_bytes_h2(pf_tq1_swar4(qhw.w[0], 1u), kPfH1025, c[8], c[9]);
    pf_bytes_h2(pf_tq1_swar4(qhw.w[0], 3u), kPfH1025, c[10], c[11]);
    pf_bytes_h2(pf_tq1_swar4(qhw.w[0], 9u), kPfH1025, c[12], c[13]);
    pf_bytes_h2(pf_tq1_swar4(qhw.w[0], 27u), kPfH1025, c[14], c[15]);
  }
}
template <class Mm> __device__ __forceinline__ void pf_codes_tq2_0(const PfTab&, const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m) {
  WordsM<8, Mm> qs;
  qs.load(b + 32 * (g >> 2));
  s0 = s1 = f16f(pf_ld_u16<Mm>(b + 64));
  m = 0.f;
  const int shift = 2 * (g & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) pf_bytes_h2((qs.w[k] >> shift) & 0x03030303u, kPfH1025, c[2 * k], c[2 * k + 1]);
}

template <int T, class Mm>
__device__ __forceinline__ void pf_codes(const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m, float& m1, const PfTab& tb) {
  m1 = 0.f;
  if constexpr (T == T_F32) pf_codes_f32<Mm, false>(b, c, s0, s1, m);
  else if constexpr (T == T_F16) pf_codes_f16<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_BF16) pf_codes_bf16<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q4_0) pf_codes_q4_0<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q4_1) pf_codes_q4_1<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q5_0) pf_codes_q5_0<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q5_1) pf_codes_q5_1<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q8_0) pf_codes_q8_0<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q8_1) pf_codes_q8_1<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_IQ4_NL) pf_codes_iq4nl<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q2_0) pf_codes_q2_0<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_GGML_NVFP4) pf_codes_ggml_nvfp4<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q1_0) pf_codes_q1_0<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q2_K) pf_codes_q2k<Mm>(tb, b, g, c, s0, s1, m, m1);
  else if constexpr (T == T_Q3_K) pf_codes_q3k<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_IQ4_XS) pf_codes_iq4xs<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q4_K) pf_codes_q4k<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q5_K) pf_codes_q5k<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q6_K) pf_codes_q6k<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_Q8_K) pf_codes_q8k<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_IQ1_S) pf_codes_iq1s<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_IQ1_M) pf_codes_iq1m<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_IQ2_XXS) pf_codes_iq2xxs<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_IQ2_XS) pf_codes_iq2xs<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_IQ2_S) pf_codes_iq2s<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_IQ3_XXS) pf_codes_iq3xxs<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_IQ3_S) pf_codes_iq3s<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_TQ1_0) pf_codes_tq1_0<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_TQ2_0) pf_codes_tq2_0<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_MXFP4) pf_codes_mxfp4<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_NVFP4) pf_codes_nvfp4<Mm>(tb, b, g, c, s0, s1, m);
  else if constexpr (T == T_NVFP3) pf_codes_nvfp3<Mm>(tb, b, g, c, s0, s1, m);
}

template <int T, class Mm>
__device__ __forceinline__ void pf_codes(const uint8_t* b, int g, uint32_t (&c)[16], float& s0, float& s1, float& m, const PfTab& tb) {
  float m1 = 0.f;
  pf_codes<T, Mm>(b, g, c, s0, s1, m, m1, tb);
}

// ---- the GEMM ------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void pf_mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ >= 750
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3, q = (lane >> 2) & 3;
  const int r0 = (lane & 1) | ((lane >> 2) & 4), tc_base = (lane >> 1) & 1;
  const bool is_s1 = (lane & 8) != 0;
  const int src_base = 4 * r0 + tc_base + ((q & 1) ? 8 : 0);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t u0 = __shfl_sync(0xffffffffu, a0, a_src), u1 = __shfl_sync(0xffffffffu, a1, a_src);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t ap = (t & 1) ? u1 : u0;
    const uint32_t ra0 = (t < 2) ? ap : 0u, ra1 = (t < 2) ? 0u : ap;
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
        : "=f"(m0), "=f"(m1), "=f"(m2), "=f"(m3)
        : "r"(ra0), "r"(ra1), "r"(rb0), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
    const float t_e = __shfl_xor_sync(0xffffffffu, is_s1 ? m0 : m2, 8);
    const float t_o = __shfl_xor_sync(0xffffffffu, is_s1 ? m1 : m3, 8);
    const float row0_e = is_s1 ? t_e : m0, row0_o = is_s1 ? t_o : m1;
    const float row1_e = is_s1 ? m2 : t_e, row1_o = is_s1 ? m3 : t_o;
#pragma unroll
    for (int c_hi = 0; c_hi < 2; ++c_hi) {
      const int src = src_base + 2 * c_hi;
      const float v00 = __shfl_sync(0xffffffffu, row0_e, src), v01 = __shfl_sync(0xffffffffu, row0_o, src);
      const float v10 = __shfl_sync(0xffffffffu, row1_e, src), v11 = __shfl_sync(0xffffffffu, row1_o, src);
      if ((q >> 1) == p) {
        const int base = 4 * c_hi;
        d[base + 0] += v00;
        d[base + 1] += v01;
        d[base + 2] += v10;
        d[base + 3] += v11;
      }
    }
  }
#else
  const int lane = threadIdx.x & 31;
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
    d[(ci & 1) + ((ci & 2) << 1)] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[(ci & 1) + ((ci & 2) << 1) + 2] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

struct PfAcc {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float m[2][4];
#else
  float d[8];
#endif
};

struct PfA8 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  uint32_t ra0[2], ra1[2];
#else
  uint32_t c0, c1, c2, c3;
#endif
};

__device__ __forceinline__ void pf_acc_zero(PfAcc& acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc.m[p][i] = 0.f;
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) acc.d[i] = 0.f;
#endif
}

__device__ __forceinline__ void pf_mma_acc(PfAcc& acc, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t u0 = __shfl_sync(0xffffffffu, a0, a_src), u1 = __shfl_sync(0xffffffffu, a1, a_src);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t ap = (t & 1) ? u1 : u0;
    const uint32_t ra0 = (t < 2) ? ap : 0u, ra1 = (t < 2) ? 0u : ap;
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(ra0), "r"(ra1), "r"(rb0));
  }
#else
  pf_mma(acc.d, a0, a1, b0, b1);
#endif
}

__device__ __forceinline__ void pf_mma_k8_acc(PfAcc& acc, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t u0 = __shfl_sync(0xffffffffu, a0, a_src), u1 = __shfl_sync(0xffffffffu, a1, a_src);
    const uint32_t u2 = __shfl_sync(0xffffffffu, a2, a_src), u3 = __shfl_sync(0xffffffffu, a3, a_src);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t v2 = __shfl_sync(0xffffffffu, b2, a_src), v3 = __shfl_sync(0xffffffffu, b3, a_src);
    const uint32_t ap0 = (t & 1) ? u1 : u0;
    const uint32_t ap1 = (t & 1) ? u3 : u2;
    const uint32_t ra0 = (t < 2) ? ap0 : 0u, ra1 = (t < 2) ? 0u : ap0;
    const uint32_t ra2 = (t < 2) ? ap1 : 0u, ra3 = (t < 2) ? 0u : ap1;
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    const uint32_t rb1 = (t & 1) ? v3 : v2;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(ra0), "r"(ra1), "r"(ra2), "r"(ra3), "r"(rb0), "r"(rb1));
  }
#else
  pf_mma_acc(acc, a0, a1, b0, b1);
  pf_mma_acc(acc, a2, a3, b2, b3);
#endif
}

__device__ __forceinline__ void pf_prep_a8(PfA8& A, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3, q = g & 3;
  const bool q0 = (q & 1) != 0, q1 = (q & 2) != 0;
  const uint32_t s0 = __shfl_xor_sync(0xffffffffu, q0 ? c0 : c1, 4);
  const uint32_t s1 = __shfl_xor_sync(0xffffffffu, q0 ? c2 : c3, 4);
  const uint32_t t0 = q0 ? s0 : c0, t1 = q0 ? c1 : s0;
  const uint32_t t2 = q0 ? s1 : c2, t3 = q0 ? c3 : s1;
  const uint32_t r0 = __shfl_xor_sync(0xffffffffu, q1 ? t0 : t2, 8);
  const uint32_t r1 = __shfl_xor_sync(0xffffffffu, q1 ? t1 : t3, 8);
  const uint32_t u0 = q1 ? r0 : t0, u1 = q1 ? r1 : t1;
  const uint32_t u2 = q1 ? t2 : r0, u3 = q1 ? t3 : r1;
  const int src_t = (g & 3) + 4 * t + ((g >> 2) << 4);
  A.ra0[0] = __shfl_sync(0xffffffffu, u0, src_t);
  A.ra1[0] = __shfl_sync(0xffffffffu, u1, src_t);
  A.ra0[1] = __shfl_sync(0xffffffffu, u2, src_t);
  A.ra1[1] = __shfl_sync(0xffffffffu, u3, src_t);
#else
  A.c0 = c0, A.c1 = c1, A.c2 = c2, A.c3 = c3;
#endif
}

__device__ __forceinline__ PfA8 pf_ones_a8() {
  PfA8 A;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  A.ra0[0] = 0x3c003c00u, A.ra1[0] = 0x3c003c00u;
  A.ra0[1] = 0x3c003c00u, A.ra1[1] = 0x3c003c00u;
#else
  A.c0 = 0x3c003c00u, A.c1 = 0x3c003c00u, A.c2 = 0x3c003c00u, A.c3 = 0x3c003c00u;
#endif
  return A;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
// Pascal sm_61 single-pass (xh + xl) FP32 fold: adds hi and lo halves in FP32 before the 4-element dot product,
// avoiding running pf_mma twice while preserving full 22-bit HILO precision.
__device__ __forceinline__ void pf_mma_sm61_hl(float (&d)[8], uint32_t a0, uint32_t a1,
                                               uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
  const int lane = threadIdx.x & 31;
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
    const uint32_t bch0 = __shfl_sync(0xffffffffu, bh0, src_c);
    const uint32_t bch1 = __shfl_sync(0xffffffffu, bh1, src_c);
    const uint32_t bcl0 = __shfl_sync(0xffffffffu, bl0, src_c);
    const uint32_t bcl1 = __shfl_sync(0xffffffffu, bl1, src_c);
    const float2 fbh0 = __half22float2(*reinterpret_cast<const __half2*>(&bch0));
    const float2 fbh1 = __half22float2(*reinterpret_cast<const __half2*>(&bch1));
    const float2 fbl0 = __half22float2(*reinterpret_cast<const __half2*>(&bcl0));
    const float2 fbl1 = __half22float2(*reinterpret_cast<const __half2*>(&bcl1));
    const float bx0 = fbh0.x + fbl0.x, by0 = fbh0.y + fbl0.y;
    const float bx1 = fbh1.x + fbl1.x, by1 = fbh1.y + fbl1.y;
    d[(ci & 1) + ((ci & 2) << 1)] += fa0_0.x * bx0 + fa0_0.y * by0 + fa0_1.x * bx1 + fa0_1.y * by1;
    d[(ci & 1) + ((ci & 2) << 1) + 2] += fa1_0.x * bx0 + fa1_0.y * by0 + fa1_1.x * bx1 + fa1_1.y * by1;
  }
}
__device__ __forceinline__ void pf_mma2_sm61_hl(PfAcc& acc, const PfA8& A, const uint4& bh, const uint4& bl) {
  pf_mma_sm61_hl(acc.d, A.c0, A.c1, bh.x, bh.y, bl.x, bl.y);
  pf_mma_sm61_hl(acc.d, A.c2, A.c3, bh.z, bh.w, bl.z, bl.w);
}
__device__ __forceinline__ void pf_mma4_sm61_hl(PfAcc& acc, const PfA8& A0, const PfA8& A1,
                                                const uint4& bh0, const uint4& bh1, const uint4& bl0, const uint4& bl1) {
  pf_mma2_sm61_hl(acc, A0, bh0, bl0);
  pf_mma2_sm61_hl(acc, A1, bh1, bl1);
}
__device__ __forceinline__ int pf_dp4a_s8(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
  return __dp4a(a, b, c);
#else
  const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
  const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
  return c + int(pa[0]) * int(pb[0]) + int(pa[1]) * int(pb[1]) + int(pa[2]) * int(pb[2]) + int(pa[3]) * int(pb[3]);
#endif
}
template <int T>
inline constexpr bool kPfCanSm61Dp4a = (T == T_Q8_0 || T == T_Q4_0 || T == T_Q4_K || T == T_Q6_K);

template <int T, class Mm>
__device__ __forceinline__ void pf_codes_dp4a_sm61(const uint8_t* b, int g, int32_t (&qw)[8], float& s0, float& s1, float& m) {
  if constexpr (T == T_Q8_0) {
    WordsM<1, Mm> h;
    h.load(b);
    WordsM<8, Mm> q;
    q.load(b + 2);
    s0 = s1 = f16f(h.u16(0));
    m = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) qw[k] = static_cast<int32_t>(q.w[k]);
  } else if constexpr (T == T_Q4_0) {
    WordsM<4, Mm> q;
    q.load(b + 2);
    s0 = s1 = f16f(pf_ld_u16<Mm>(b));
    m = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qw[k] = static_cast<int32_t>(((q.w[k] & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
      qw[4 + k] = static_cast<int32_t>((((q.w[k] >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
    }
  } else if constexpr (T == T_Q4_K) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
    const uint32_t w0 = Mm::ld(p);
    const float d = f16f(w0 & 0xffffu), mn = f16f(w0 >> 16);
    uint32_t s, mm_;
    pf_k4_scale_min(g, Mm::ld(p + 1), Mm::ld(p + 2), Mm::ld(p + 3), s, mm_);
    s0 = s1 = fm(d, static_cast<float>(s));
    m = fm(mn, static_cast<float>(mm_));
    const uint32_t* q = p + 4 + 8 * (g / 2);
    const int shift = (g & 1) * 4;
#pragma unroll
    for (int k = 0; k < 8; ++k) qw[k] = static_cast<int32_t>((Mm::ld(q + k) >> shift) & 0x0f0f0f0fu);
  } else if constexpr (T == T_Q6_K) {
    const int n = g / 4, qq = g % 4;
    WordsM<8, Mm> ql, qh;
    ql.load(b + 64 * n + 32 * (qq & 1));
    qh.load(b + 128 + 32 * n);
    const uint8_t *ps = b + 192 + 2 * g, *pd = b + 208;
    const uint32_t ms = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ps) & 3);
    const uint32_t md = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pd) & 3);
    const uint32_t ws = Mm::ld(reinterpret_cast<const uint32_t*>(ps - ms)) >> (ms * 8);
    const uint32_t wd = Mm::ld(reinterpret_cast<const uint32_t*>(pd - md)) >> (md * 8);
    const float d = f16f(wd & 0xffffu);
    s0 = fm(d, static_cast<float>(static_cast<int8_t>(ws & 0xffu)));
    s1 = fm(d, static_cast<float>(static_cast<int8_t>((ws >> 8) & 0xffu)));
    m = 0.f;
    const int lsh = (qq >> 1) * 4, hsh = 2 * qq;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t x = ((ql.w[k] >> lsh) & 0x0f0f0f0fu) | (((qh.w[k] >> hsh) & 0x03030303u) << 4);
      qw[k] = static_cast<int32_t>((x + 0x60606060u) ^ 0x80808080u);
    }
  }
}
#endif

__device__ __forceinline__ void pf_mma2_acc(PfAcc& acc, const PfA8& A, const uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3, q = g & 3;
  const int src_t = (g & 3) + 4 * t + ((g >> 2) << 4);
  const uint32_t b_q = (q & 2) ? ((q & 1) ? b.w : b.z) : ((q & 1) ? b.y : b.x);
  const uint32_t rb0 = __shfl_sync(0xffffffffu, b_q, src_t);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(A.ra0[p]), "r"(A.ra1[p]), "r"(rb0));
  }
#else
  pf_mma(acc.d, A.c0, A.c1, b.x, b.y);
  pf_mma(acc.d, A.c2, A.c3, b.z, b.w);
#endif
}

__device__ __forceinline__ void pf_mma4_acc(PfAcc& acc, const PfA8& A0, const PfA8& A1, const uint4& b0, const uint4& b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3, q = g & 3;
  const int src_t = (g & 3) + 4 * t + ((g >> 2) << 4);
  const uint32_t b0_q = (q & 2) ? ((q & 1) ? b0.w : b0.z) : ((q & 1) ? b0.y : b0.x);
  const uint32_t b1_q = (q & 2) ? ((q & 1) ? b1.w : b1.z) : ((q & 1) ? b1.y : b1.x);
  const uint32_t rb0 = __shfl_sync(0xffffffffu, b0_q, src_t);
  const uint32_t rb1 = __shfl_sync(0xffffffffu, b1_q, src_t);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(A0.ra0[p]), "r"(A0.ra1[p]), "r"(A1.ra0[p]), "r"(A1.ra1[p]), "r"(rb0), "r"(rb1));
  }
#else
  pf_mma2_acc(acc, A0, b0);
  pf_mma2_acc(acc, A1, b1);
#endif
}

__device__ __forceinline__ void pf_mma_unpack(float (&d)[8], const PfAcc& acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int r0 = (lane & 1) | ((lane >> 2) & 4), tc_base = (lane >> 1) & 1;
  const bool is_s1 = (lane & 8) != 0;
  const int src_base = 4 * r0 + tc_base + ((q & 1) ? 8 : 0);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const float m0 = acc.m[p][0], m1 = acc.m[p][1], m2 = acc.m[p][2], m3 = acc.m[p][3];
    const float t_e = __shfl_xor_sync(0xffffffffu, is_s1 ? m0 : m2, 8);
    const float t_o = __shfl_xor_sync(0xffffffffu, is_s1 ? m1 : m3, 8);
    const float row0_e = is_s1 ? t_e : m0, row0_o = is_s1 ? t_o : m1;
    const float row1_e = is_s1 ? m2 : t_e, row1_o = is_s1 ? m3 : t_o;
#pragma unroll
    for (int c_hi = 0; c_hi < 2; ++c_hi) {
      const int src = src_base + 2 * c_hi;
      const float v00 = __shfl_sync(0xffffffffu, row0_e, src), v01 = __shfl_sync(0xffffffffu, row0_o, src);
      const float v10 = __shfl_sync(0xffffffffu, row1_e, src), v11 = __shfl_sync(0xffffffffu, row1_o, src);
      if ((q >> 1) == p) {
        const int base = 4 * c_hi;
        d[base + 0] = v00;
        d[base + 1] = v01;
        d[base + 2] = v10;
        d[base + 3] = v11;
      }
    }
  }
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) d[i] = acc.d[i];
#endif
}

// One expert-tile work item: weight blob base of the expert, cells order[first .. first + n) (n <= 32).
struct PfTile {
  uint64_t w;
  int32_t first;
  int32_t n;
};

inline constexpr int kPfWarps = 4;     // warps per CTA (32 weight rows each)
inline constexpr int kPfThreads = 32 * kPfWarps;
inline constexpr int kPfRows = 32 * kPfWarps;  // weight rows per CTA
// Split K (small dense matrices, M <= kPfSkMaxM): the CTA's warps share 32 rows and each takes a quarter of the K
// chunks; the partial sums are added in warp order (fixed: depends on K only, so batch invariant)
inline constexpr int kPfSkMaxM = 512;
// hi and lo MMAs into separate accumulators (2 x the independent mma chains, + 32 registers): off by default - at the
// 168-register bound it spills registers and reduces throughput
inline constexpr bool kPfSplitHiLo = false;
inline constexpr size_t kPfSkRedBytes = static_cast<size_t>(kPfWarps) * 32 * 32 * 4;  // partial sums [warp][32][lane]
inline constexpr int kPfTok = 32;      // tokens per CTA
inline constexpr int kPfStageRows = 8;  // weight staging: rows whose words are loaded before any is stored
inline constexpr int kPfFxShift = 36;  // fixed-point sum: y = round(w d 2^36) summed in 64-bit integers
inline constexpr float kPfFxLimit = 67108864.f;  // |w d| >= 2^26 would leave too little headroom: flagged

enum : int { PF_OUT_STORE = 0, PF_OUT_FX = 1 };

struct PfGemmArgs {
  const uint8_t* w = nullptr;     // dense: the matrix; expert mode: added to nothing (tiles carry the blob base)
  int64_t w_off = 0;              // expert mode: byte offset of the matrix inside the blob (gate 0, up slab, down 2 slab)
  int64_t row_bytes = 0;
  int M = 0, K = 0;
  // Dense F32 fallback reads the original activations, never the prepared halves.
  const float* raw_x = nullptr;
  int64_t raw_ldx = 0;
  const __half* xh = nullptr;     // [x rows][K]
  const __half* xl = nullptr;
  const float* xs = nullptr;      // [x rows]
  const float* xsum = nullptr;    // [x rows][K / 32]
  int n_tok = 0;                  // dense: tokens (x rows 0 .. n_tok)
  const PfTile* tiles = nullptr;  // expert mode when set
  const int32_t* n_tiles = nullptr;
  const int32_t* order = nullptr; // expert mode: cell ids grouped by expert
  int x_div = 10;                 // expert mode: x row = cell / x_div (gate / up read the token's row: n_used; down reads the cell's h: 1)
  int o_div = 1;                  // expert mode: output row = cell / o_div (gate / up write per cell: 1; down adds into the token's row: n_used)
  // expert mode, rows by tile position (first + slot) instead: pos_x = x gathered into expert order (pf_gather_x_kernel),
  // so a tile's 32 cells are 32 consecutive rows (one or two 128-byte lines a fragment load, not 8); pos_o = output
  // row = position (gate / up: h per position; the down GEMM then reads it with pos_x)
  int pos_x = 0, pos_o = 0;
  int mode = PF_OUT_STORE;
  float* y = nullptr;             // PF_OUT_STORE: y[out row][o] = epi(v), row stride ldy
  int64_t ldy = 0;
  int epi = EPI_NONE;
  unsigned long long* yfx = nullptr;  // PF_OUT_FX: yfx[output row][o] += round(wts[cell] v 2^36), row stride M
  const float* wts = nullptr;
  unsigned int* flags = nullptr;  // bit 0: fixed-point headroom limit; bit 1: missing expert weights
  int hilo = 1;                   // 1: hi + lo halves (two MMAs), 0: hi only
  int sk = -1;                    // split K: -1 = for small dense matrices (M <= kPfSkMaxM), 0 = never, 1 = always (dense, no K-quant min)
  int cp_async = -1;              // sm_80+ weight cp.async: -1/1 = 1-stage, 2 = 2-stage double-buffered, 0 = LDG->STS
  int sm61_dp4a = -1;             // sm_61 __dp4a q8_1 path for Q8_0/Q4_0/Q4_K/Q6_K: -1/1 = enabled, 0 = disabled
  int exact_f32 = 0;              // 1: force strict fp32 GEMV/deq reduction for T_F32 (Mode::Exact)
  int fitq_prerot = 0;            // 1: xh/xl/xsum are already block-128 FWHT-rotated + scaled by 2^-4 (FITQ T64 fast path)
  int fitq_sp = 0;                // 1: weight matrix is stored in FITQ-SP matrix-level split-plane layout
};

// Staging: each warp copies its 32 weight rows' next chunk of CE inputs (whole GGUF blocks, CB bytes a row) into shared
// memory, a row at a time with consecutive lanes on consecutive words (coalesced), then every lane decodes its own row
// from there. K-quant minimums: the CTA stages the chunk's x sums of its 32 tokens once (all warps use the same ones).
// The arithmetic is the same as decoding from global memory; only the loads change.
template <int T> struct PfStage {
  static constexpr int CE = Fmt<T>::BE == 256 ? 256 : (T == T_F32 ? 32 : ((T == T_BF16 || T == T_F16) ? 64 : 128));  // inputs per chunk
  static constexpr int CG = CE / 32;                                                             // groups per chunk
  static constexpr int CB = CE / Fmt<T>::BE * Fmt<T>::BB;                                        // bytes a row
  // decoders that read whole aligned words (rows 4-byte aligned, nothing past the block) vs the 2-byte-aligned word
  // loader (one word more on each side at most)
  static constexpr bool A4 = T == T_F32 || T == T_F16 || T == T_BF16 || T == T_Q4_1 || T == T_Q5_1 || T == T_Q8_1 ||
                             T == T_GGML_NVFP4 || T == T_Q2_K || T == T_Q8_K || T == T_IQ1_M ||
                             T == T_IQ4_XS || T == T_Q4_K || T == T_Q5_K;
  static constexpr int NW0 = A4 ? CB / 4 : (CB + 2 + 3) / 4;  // words a row covering the chunk
  static constexpr int NWS = (A4 ? NW0 : NW0 + 1) | 1;        // row stride: odd, no bank conflicts
  static constexpr int TAB = (T == T_IQ1_S || T == T_IQ1_M) ? 2048 * 4 : T == T_IQ2_S ? 1024 * 8
                           : T == T_IQ2_XS ? 512 * 8 + 128 : T == T_IQ2_XXS ? 256 * 8 + 128
                           : T == T_IQ3_S ? 512 * 4 : T == T_IQ3_XXS ? 256 * 4 + 128 : 0;  // table bytes in shared memory
  static constexpr int XS = PfFmt<T>::has_min ? 2 * kPfTok * (CG + 1) * 4 : 0;          // x sums, double buffered
  static constexpr size_t SMEM = static_cast<size_t>(kPfWarps) * 32 * NWS * 4 + TAB + XS;
  static constexpr size_t SMEM_STAGE2_OFF = (SMEM + 15) & ~size_t(15);
  static constexpr size_t SMEM_2STAGE = SMEM_STAGE2_OFF + static_cast<size_t>(kPfWarps) * 32 * NWS * 4;
};

template <int T, bool HILO, bool SK = false, bool L4 = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__global__ void __launch_bounds__(kPfThreads, 2) pf_gemm_kernel(const PfGemmArgs a) {
#else
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_kernel(const PfGemmArgs a) {  // HILO=false: <= 168 regs (3 CTAs/SM); HILO=true: 2 CTAs/SM (0B spill)
#endif
  using ST = PfStage<T>;
  constexpr int CG = ST::CG;
  extern __shared__ __align__(16) uint32_t pf_wsm[];
  constexpr bool S16 = PfFmt<T>::split16, MIN = PfFmt<T>::has_min, MIN16 = PfFmt<T>::has_min16;
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_w[kPfTok], s_s[kPfTok];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ntok;
  const uint8_t* wbase;
  if (a.tiles) {
    if (static_cast<int>(blockIdx.y) >= *a.n_tiles) return;
    const PfTile tl = a.tiles[blockIdx.y];
    // A missing expert is a pass failure, never a weight read at address 0 + w_off.
    // The tile is shared by the whole CTA, so this return is uniform and precedes every barrier.
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < kPfTok) {
      if (tid < ntok) {
        const int pos = tl.first + tid, cell = a.order[pos];
        s_x[tid] = a.pos_x ? pos : cell / a.x_div;
        s_o[tid] = a.pos_o ? pos : cell / a.o_div;
        s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      } else {
        s_x[tid] = -1, s_o[tid] = -1, s_w[tid] = 0.f;
      }
    }
  } else {
    const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
    ntok = min(kPfTok, a.n_tok - t0);
    wbase = a.w;
    if (tid < kPfTok) {
      const int xr = tid < ntok ? t0 + tid : -1;
      s_x[tid] = xr, s_o[tid] = xr, s_w[tid] = 1.f;
    }
  }
  if (ntok <= 0) return;
  if (tid < kPfTok) s_s[tid] = s_x[tid] >= 0 ? a.xs[s_x[tid]] : 0.f;
  // the lookup tables into shared memory
  PfTab tb;
  {
    uint8_t* tab = reinterpret_cast<uint8_t*>(pf_wsm + kPfWarps * 32 * ST::NWS);
    if constexpr (T == T_IQ2_S) {
      for (int i = tid; i < 1024; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2s_grid[i];
      tb.iq2s = reinterpret_cast<const uint64_t*>(tab);
    } else if constexpr (T == T_IQ2_XS) {
      for (int i = tid; i < 512; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2xs_grid[i];
      if (tid < 128) tab[4096 + tid] = d_ksigns_iq2xs[tid];
      tb.iq2xs = reinterpret_cast<const uint64_t*>(tab), tb.ksigns = tab + 4096;
    } else if constexpr (T == T_IQ2_XXS) {
      for (int i = tid; i < 256; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2xxs_grid[i];
      if (tid < 128) tab[2048 + tid] = d_ksigns_iq2xs[tid];
      tb.iq2xxs = reinterpret_cast<const uint64_t*>(tab), tb.ksigns = tab + 2048;
    } else if constexpr (T == T_IQ3_S) {
      for (int i = tid; i < 512; i += kPfThreads) reinterpret_cast<uint32_t*>(tab)[i] = d_iq3s_grid[i];
      tb.iq3s = reinterpret_cast<const uint32_t*>(tab);
    } else if constexpr (T == T_IQ3_XXS) {
      for (int i = tid; i < 256; i += kPfThreads) reinterpret_cast<uint32_t*>(tab)[i] = d_iq3xxs_grid[i];
      if (tid < 128) tab[1024 + tid] = d_ksigns_iq2xs[tid];
      tb.iq3xxs = reinterpret_cast<const uint32_t*>(tab), tb.ksigns = tab + 1024;
    } else if constexpr (T == T_IQ1_S || T == T_IQ1_M) {
      for (int i = tid; i < 2048; i += kPfThreads) reinterpret_cast<uint32_t*>(tab)[i] = d_iq1s_grid_gpu[i];
      tb.iq1s = reinterpret_cast<const uint32_t*>(tab);
    } else if constexpr (T == T_IQ4_NL || T == T_IQ4_XS) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        tb.kv4[i] = static_cast<uint8_t>(d_kvalues_iq4nl[4 * i]) | static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 1])) << 8 |
                    static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 2])) << 16 |
                    static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 3])) << 24;
    }
  }
  float* s_xs = reinterpret_cast<float*>(pf_wsm + kPfWarps * 32 * ST::NWS) + ST::TAB / 4;  // [2][kPfTok][CG + 1]
  __syncthreads();
  static_assert(!(SK && PfFmt<T>::has_min), "split K: no K-quant minimums (their x sums are staged per chunk for the CTA)");
  const int wr0 = SK ? static_cast<int>(blockIdx.x) * 32 : static_cast<int>(blockIdx.x) * kPfRows + warp * 32;  // the warp's first row
  const bool live = wr0 < a.M;
  if (!MIN && !live) return;  // a whole warp past the matrix (block syncs below only with minimums)
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;  // the quad pair's 8 rows
  const int my = 8 * q + j;      // this lane's row within the warp
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;
  uint32_t* sw = pf_wsm + warp * 32 * ST::NWS;
  // x fragments: token slots past ntok read slot 0's row; their output columns are never stored (an MMA output column
  // depends on its own input column only). B-fragment order (pf_x4): chunk c of the row at + 8 c.
  const uint4* xh4[4];
  const uint4* xl4[4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }
  // D rows of this lane (two per n-block) and the lanes that decoded them
  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;
  const int G = a.K / 32, NC = (G + CG - 1) / CG;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0) * a.row_bytes;  // the warp's first row (chunk 0)
  const int nrows = min(32, a.M - wr0);
  const uintptr_t my_src0 = reinterpret_cast<uintptr_t>(wrow0 + static_cast<int64_t>(rv ? my : 0) * a.row_bytes);
  int c_lo = 0, c_hi = NC;  // the warp's chunks (all of them, or its quarter with split K)
  if constexpr (SK) {
    const int per = (NC + kPfWarps - 1) / kPfWarps;
    c_lo = min(NC, warp * per), c_hi = min(NC, c_lo + per);
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
  const bool dp4a_mode = kPfCanSm61Dp4a<T> && !L4 && (a.sm61_dp4a != 0);
  const int row_dp4a = wr0 + lane;
  [[maybe_unused]] const bool rv_dp4a = row_dp4a < a.M;
  [[maybe_unused]] const uintptr_t dp4a_src0 = reinterpret_cast<uintptr_t>(wrow0 + static_cast<int64_t>(rv_dp4a ? lane : 0) * a.row_bytes);
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  [[maybe_unused]] uint32_t* sw_stage2 =
      (!L4 && !MIN && a.cp_async == 2)
          ? (reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(pf_wsm) + ST::SMEM_STAGE2_OFF) + warp * 32 * ST::NWS)
          : nullptr;
  [[maybe_unused]] auto issue_cp_stage = [&](int ch_i, uint32_t* dst_sw) {
    constexpr int NI = (ST::NW0 + 31) / 32;
    const int gn_i = min(CG, G - ch_i * CG);
    const int cb_i = gn_i * 32 / Fmt<T>::BE * Fmt<T>::BB;
    const uint8_t* src_i = wrow0 + static_cast<int64_t>(ch_i) * ST::CB;
    if (live) {
#pragma unroll 1
      for (int r0 = 0; r0 < 32; ++r0) {
        const uint8_t* src = src_i + static_cast<int64_t>(r0) * a.row_bytes;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(src) & ~uintptr_t(3));
        const int nw = r0 < nrows ? (static_cast<int>(reinterpret_cast<uintptr_t>(src) & 3) + cb_i + 3) >> 2 : 0;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          const int wd = lane + 32 * i;
          if (wd < ST::NW0) vx::gpu::cp_async_ca_4B_pred(dst_sw + r0 * ST::NWS + wd, s4 + wd, wd < nw);
        }
      }
    }
    vx::gpu::cp_async_commit();
  };
  if constexpr (!L4 && !MIN) {
    if (sw_stage2 != nullptr && c_lo < c_hi) issue_cp_stage(c_lo, sw);
  }
#endif
  for (int ch = c_lo; ch < c_hi; ++ch) {
    const int gn = min(CG, G - ch * CG);              // groups in this chunk (the last one may be short)
    const int cb = gn * 32 / Fmt<T>::BE * Fmt<T>::BB;  // its bytes a row (whole blocks: K is a multiple of BE)
    uint32_t* sw_cur = sw;
    if constexpr (MIN) {  // the chunk's x sums of the CTA's tokens (buffer ch & 1; the previous chunk read the other)
      float* xs = s_xs + (ch & 1) * kPfTok * (CG + 1);
      for (int v = tid; v < kPfTok * CG; v += kPfThreads) {
        const int t = v / CG, gi = v % CG;
        if (gi < gn) {
          const int xr = s_x[t];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          if (a.cp_async != 0)
            vx::gpu::cp_async_ca_4B_pred(xs + t * (CG + 1) + gi, a.xsum + static_cast<int64_t>(xr >= 0 ? xr : 0) * G + ch * CG + gi, xr >= 0);
          else
            xs[t * (CG + 1) + gi] = xr >= 0 ? a.xsum[static_cast<int64_t>(xr) * G + ch * CG + gi] : 0.f;
#else
          vx::gpu::cp_async_ca_4B_pred(xs + t * (CG + 1) + gi, a.xsum + static_cast<int64_t>(xr >= 0 ? xr : 0) * G + ch * CG + gi, xr >= 0);
#endif
        }
      }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
      __syncthreads();
      if (!live) continue;
#endif
    }
    __syncwarp();  // the previous chunk's rows are no longer read
    if constexpr (L4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      if constexpr (MIN) {
        if (a.cp_async != 0) vx::gpu::cp_async_wait_all();
        __syncthreads();
        if (!live) continue;
      }
#endif
      // L4 lane layout (VX_EXP_LANE_LAYOUT=1): 4-row lane group at wrow0 + r0 * a.row_bytes; vectorized staging into sw
      const int li = lane >> 3, lu = lane & 7, lt = ((ch & 1) << 3) | lu, lj = ((ch >> 1) * 3) % 5;
      if constexpr (T == T_IQ3_XXS || T == T_IQ3_S || T == T_IQ2_S) {
#pragma unroll 1
        for (int r0 = 0; r0 < 32; r0 += 4) {
          uint8_t* dst = reinterpret_cast<uint8_t*>(sw + (r0 + li) * ST::NWS);
          if (r0 + li < nrows) {
            const uint8_t* gb = wrow0 + static_cast<int64_t>(r0) * a.row_bytes;
            lane::stage_l4_group_smem<T>(gb, li, lu, lt, lj, dst);
          } else {
            if (lu == 0) *reinterpret_cast<uint16_t*>(dst) = 0;
          }
        }
      } else {
        const int cb0 = ch * ST::CB;
        for (int r0 = 0; r0 < 32; r0 += 4) {
          uint8_t* dst = reinterpret_cast<uint8_t*>(sw + (r0 + li) * ST::NWS);
          if (r0 + li < nrows) {
            const uint8_t* gb = wrow0 + static_cast<int64_t>(r0) * a.row_bytes;
            lane::for_item_pieces(T, li, lt, lj, [&](int co, int lo, int n) {
              if ((co == cb0 && lu != 0) || (T == 21 && co >= cb0 + 106 && (lu & 1) != 0)) return;
              lane::copy_bytes(dst + (co - cb0), gb + lo, n);
            });
          } else {
            if (lu == 0) *reinterpret_cast<uint16_t*>(dst) = 0;
          }
        }
      }
    } else {
      constexpr int NI = (ST::NW0 + 31) / 32;  // words a lane loads per row
      const uint8_t* src0 = wrow0 + static_cast<int64_t>(ch) * ST::CB;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      if (!MIN && sw_stage2 != nullptr) {
        const bool odd = ((ch - c_lo) & 1) != 0;
        sw_cur = odd ? sw_stage2 : sw;
        if (ch + 1 < c_hi) {
          issue_cp_stage(ch + 1, odd ? sw : sw_stage2);
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait_all();
        }
      } else if (a.cp_async != 0) {
        // sm_80+: predicated 0-register cp.async directly into shared memory sw, overlapping with s_xs cp.async when MIN=true
        if (live) {
#pragma unroll 1
          for (int r0 = 0; r0 < 32; ++r0) {
            const uint8_t* src = src0 + static_cast<int64_t>(r0) * a.row_bytes;
            const uint32_t* s4 = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(src) & ~uintptr_t(3));
            const int nw = r0 < nrows ? (static_cast<int>(reinterpret_cast<uintptr_t>(src) & 3) + cb + 3) >> 2 : 0;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
              const int wd = lane + 32 * i;
              if (wd < ST::NW0) {
                vx::gpu::cp_async_ca_4B_pred(sw + r0 * ST::NWS + wd, s4 + wd, wd < nw);
              }
            }
          }
        }
        vx::gpu::cp_async_wait_all();
        if constexpr (MIN) {
          __syncthreads();
          if (!live) continue;
        }
      } else {
        if constexpr (MIN) {
          __syncthreads();
          if (!live) continue;
        }
        constexpr int RB = kPfStageRows;
#pragma unroll 1
        for (int r0 = 0; r0 < 32; r0 += RB) {
          uint32_t v[RB][NI];
#pragma unroll
          for (int rr = 0; rr < RB; ++rr) {
            const uint8_t* src = src0 + static_cast<int64_t>(r0 + rr) * a.row_bytes;
            const uint32_t* s4 = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(src) & ~uintptr_t(3));
            const int nw = r0 + rr < nrows ? (static_cast<int>(reinterpret_cast<uintptr_t>(src) & 3) + cb + 3) >> 2 : 0;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
              const int wd = lane + 32 * i;
              v[rr][i] = wd < nw && wd < ST::NW0 ? __ldg(s4 + wd) : 0u;
            }
          }
#pragma unroll
          for (int rr = 0; rr < RB; ++rr)
#pragma unroll
            for (int i = 0; i < NI; ++i)
              if (lane + 32 * i < ST::NW0) sw[(r0 + rr) * ST::NWS + lane + 32 * i] = v[rr][i];
        }
      }
#else
      // kPfStageRows rows' words into registers, then their stores: one memory round per kPfStageRows rows, not one per
      // row (avoids row-by-row LDG -> STS dependent pairs and divergence branches)
      constexpr int RB = kPfStageRows;         // rows per memory round
#pragma unroll 1
      for (int r0 = 0; r0 < 32; r0 += RB) {
        uint32_t v[RB][NI];
#pragma unroll
        for (int rr = 0; rr < RB; ++rr) {
          const uint8_t* src = src0 + static_cast<int64_t>(r0 + rr) * a.row_bytes;
          const uint32_t* s4 = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(src) & ~uintptr_t(3));
          const int nw = r0 + rr < nrows ? (static_cast<int>(reinterpret_cast<uintptr_t>(src) & 3) + cb + 3) >> 2 : 0;
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int wd = lane + 32 * i;
            v[rr][i] = wd < nw && wd < ST::NW0 ? __ldg(s4 + wd) : 0u;
          }
        }
#pragma unroll
        for (int rr = 0; rr < RB; ++rr)
#pragma unroll
          for (int i = 0; i < NI; ++i)
            if (lane + 32 * i < ST::NW0) sw[(r0 + rr) * ST::NWS + lane + 32 * i] = v[rr][i];
      }
#endif
    }
    __syncwarp();
    const float* xs = s_xs + (ch & 1) * kPfTok * (CG + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    if constexpr (kPfCanSm61Dp4a<T> && !L4) {
      if (dp4a_mode) {
        const uint8_t* mine_dp = reinterpret_cast<const uint8_t*>(sw_cur + lane * ST::NWS) +
                                 ((dp4a_src0 + static_cast<uintptr_t>(ch) * ST::CB) & 3);
        const bool exact_lo = (a.hilo != 0) && (a.xl != nullptr);
#pragma unroll 1
        for (int gi = 0; gi < gn; ++gi) {
          const int g = ch * CG + gi;
          int32_t qw[8] = {};
          float s0 = 0.f, s1 = 0.f, mm = 0.f;
          pf_codes_dp4a_sm61<T, PfMemS>(mine_dp + (gi * 32 / Fmt<T>::BE) * Fmt<T>::BB, (gi * 32 % Fmt<T>::BE) / 32, qw, s0, s1, mm);
          if (!rv_dp4a) s0 = s1 = mm = 0.f;
          // Each lane quantizes token `lane` (0..31) independently into 2-limb (Default) or 3-limb (Exact/HILO) q8_1.
          const int xr_l = lane < ntok ? s_x[lane] : -1;
          float xf[32];
          float mx = 0.f;
          if (xr_l >= 0) {
            const int64_t xoff = pf_x4(xr_l, a.K) + 32 * g;
            const uint4* pxh = reinterpret_cast<const uint4*>(a.xh) + xoff;
            const uint4* pxl = exact_lo ? (reinterpret_cast<const uint4*>(a.xl) + xoff) : nullptr;
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
              const uint4 vh = __ldg(pxh + 8 * c4);
              const uint32_t uh[4] = {vh.x, vh.y, vh.z, vh.w};
              uint32_t ul[4] = {0u, 0u, 0u, 0u};
              if (pxl) {
                const uint4 vl = __ldg(pxl + 8 * c4);
                ul[0] = vl.x, ul[1] = vl.y, ul[2] = vl.z, ul[3] = vl.w;
              }
#pragma unroll
              for (int p2 = 0; p2 < 4; ++p2) {
                float2 fh = __half22float2(*reinterpret_cast<const __half2*>(&uh[p2]));
                if (pxl) {
                  const float2 fl = __half22float2(*reinterpret_cast<const __half2*>(&ul[p2]));
                  fh.x += fl.x, fh.y += fl.y;
                }
                xf[8 * c4 + 2 * p2] = fh.x;
                xf[8 * c4 + 2 * p2 + 1] = fh.y;
                mx = fmaxf(mx, fmaxf(fabsf(fh.x), fabsf(fh.y)));
              }
            }
          } else {
#pragma unroll
            for (int k = 0; k < 32; ++k) xf[k] = 0.f;
          }
          const float d0 = mx * (1.f / 127.f);
          const float inv0 = mx > 0.f ? (127.f / mx) : 0.f;
          const float d1 = d0 * (1.f / 254.f);
          const float inv1 = d0 > 0.f ? (254.f / d0) : 0.f;
          const float d2 = d1 * (1.f / 254.f);
          const float inv2 = d1 > 0.f ? (254.f / d1) : 0.f;
          int32_t xq0[8], xq1[8], xq2[8];
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            uint32_t pk0 = 0u, pk1 = 0u, pk2 = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              const float v = xf[4 * w + b];
              const int q0 = __float2int_rn(v * inv0);
              const float r1 = fmaf(-static_cast<float>(q0), d0, v);
              const int q1 = max(-127, min(127, __float2int_rn(r1 * inv1)));
              pk0 |= (static_cast<uint32_t>(q0) & 0xffu) << (8 * b);
              pk1 |= (static_cast<uint32_t>(q1) & 0xffu) << (8 * b);
              if (exact_lo) {
                const float r2 = fmaf(-static_cast<float>(q1), d1, r1);
                const int q2 = max(-127, min(127, __float2int_rn(r2 * inv2)));
                pk2 |= (static_cast<uint32_t>(q2) & 0xffu) << (8 * b);
              }
            }
            xq0[w] = static_cast<int32_t>(pk0);
            xq1[w] = static_cast<int32_t>(pk1);
            xq2[w] = static_cast<int32_t>(pk2);
          }
#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            if (8 * nb >= ntok) break;
#pragma unroll
            for (int ii = 0; ii < 8; ++ii) {
              const int slot = 8 * nb + ii;
              if (slot >= ntok) break;
              const float td0 = __shfl_sync(0xffffffffu, d0, slot);
              const float td1 = __shfl_sync(0xffffffffu, d1, slot);
              int sum0_0 = 0, sum0_1 = 0, sum1_0 = 0, sum1_1 = 0;
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                sum0_0 = pf_dp4a_s8(qw[k], __shfl_sync(0xffffffffu, xq0[k], slot), sum0_0);
                sum0_1 = pf_dp4a_s8(qw[k], __shfl_sync(0xffffffffu, xq1[k], slot), sum0_1);
                sum1_0 = pf_dp4a_s8(qw[4 + k], __shfl_sync(0xffffffffu, xq0[4 + k], slot), sum1_0);
                sum1_1 = pf_dp4a_s8(qw[4 + k], __shfl_sync(0xffffffffu, xq1[4 + k], slot), sum1_1);
              }
              float dot0 = fmaf(static_cast<float>(sum0_0), td0, static_cast<float>(sum0_1) * td1);
              float dot1 = fmaf(static_cast<float>(sum1_0), td0, static_cast<float>(sum1_1) * td1);
              if (exact_lo) {
                const float td2 = __shfl_sync(0xffffffffu, d2, slot);
                int sum0_2 = 0, sum1_2 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                  sum0_2 = pf_dp4a_s8(qw[k], __shfl_sync(0xffffffffu, xq2[k], slot), sum0_2);
                  sum1_2 = pf_dp4a_s8(qw[4 + k], __shfl_sync(0xffffffffu, xq2[4 + k], slot), sum1_2);
                }
                dot0 = fmaf(static_cast<float>(sum0_2), td2, dot0);
                dot1 = fmaf(static_cast<float>(sum1_2), td2, dot1);
              }
              if constexpr (S16) {
                acc[nb][ii] = fmaf(s1, dot1, fmaf(s0, dot0, acc[nb][ii]));
              } else {
                acc[nb][ii] = fmaf(s0, dot0 + dot1, acc[nb][ii]);
              }
              if constexpr (MIN) {
                acc[nb][ii] = fmaf(-mm, xs[slot * (CG + 1) + gi], acc[nb][ii]);
              }
            }
          }
        }
        continue;
      }
    }
#endif
    // this lane's row in the staging buffer, at the chunk's byte alignment (CB need not be a multiple of 4)
    const uint8_t* mine0 = reinterpret_cast<const uint8_t*>(sw_cur + my * ST::NWS) + (L4 ? 0 : ((my_src0 + static_cast<uintptr_t>(ch) * ST::CB) & 3));
#pragma unroll 1
    for (int gi = 0; gi < gn; ++gi) {
      const int g = ch * CG + gi;
      // the group's fragment rows once (chunk 4 g + k0 / 8 of each row is at + 8 (4 g) + k0): the four loads per n-block
      // then use constant offsets rather than per-load 64-bit pointer arithmetic
      const uint4* xgh[4];
      const uint4* xgl[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) xgh[nb] = xh4[nb] + 32 * g, xgl[nb] = xl4[nb] + 32 * g;
      uint32_t c[16];
      float s0 = 0.f, s1 = 0.f, mm = 0.f, mm1 = 0.f;
      pf_codes<T, PfMemS>(mine0 + (gi * 32 / Fmt<T>::BE) * Fmt<T>::BB, (gi * 32 % Fmt<T>::BE) / 32, c, s0, s1, mm, mm1, tb);
      if (!rv) s0 = s1 = mm = mm1 = 0.f;
      const float s0a = __shfl_sync(0xffffffffu, s0, srcA), s0b = __shfl_sync(0xffffffffu, s0, srcB);
      const float s1a = S16 ? __shfl_sync(0xffffffffu, s1, srcA) : s0a, s1b = S16 ? __shfl_sync(0xffffffffu, s1, srcB) : s0b;
#pragma unroll
      for (int hh = 0; hh < (S16 ? 2 : 1); ++hh) {
        // fresh accumulators per group: hi and lo halves in separate ones (8 independent mma.sync chains per warp; a
        // dependent chain waits on mma latency), added before the fold
        PfAcc sub_acc[4], sbl_acc[4], min_acc[4], mnl_acc[4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          pf_acc_zero(sub_acc[nb]);
          if constexpr (HILO && kPfSplitHiLo) pf_acc_zero(sbl_acc[nb]);
          if constexpr (MIN16) {
            pf_acc_zero(min_acc[nb]);
            if constexpr (HILO && kPfSplitHiLo) pf_acc_zero(mnl_acc[nb]);
          }
        }
#pragma unroll
        for (int st4 = 0; st4 < (S16 ? 1 : 2); ++st4) {  // four k4 steps (16 K elements) per m16n8k16 pair
          const int k0 = (S16 ? 16 * hh : 0) + 16 * st4;  // element within the group
          PfA8 a8_0, a8_1;
          pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
          pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            const uint4 xh0 = __ldg(xgh[nb] + k0);
            const uint4 xh1 = __ldg(xgh[nb] + k0 + 8);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
            if (!HILO && a.hilo && a.xl) {
              const uint4 xl0 = __ldg(xgl[nb] + k0);
              const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
              pf_mma4_sm61_hl(sub_acc[nb], a8_0, a8_1, xh0, xh1, xl0, xl1);
              if constexpr (MIN16) {
                const PfA8 ones = pf_ones_a8();
                pf_mma4_sm61_hl(min_acc[nb], ones, ones, xh0, xh1, xl0, xl1);
              }
            } else
#endif
            {
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
              if constexpr (MIN16) {
                const PfA8 ones = pf_ones_a8();
                pf_mma4_acc(min_acc[nb], ones, ones, xh0, xh1);
              }
              if constexpr (HILO) {
                const uint4 xl0 = __ldg(xgl[nb] + k0);
                const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
                PfAcc& dl = kPfSplitHiLo ? sbl_acc[nb] : sub_acc[nb];
                pf_mma4_acc(dl, a8_0, a8_1, xl0, xl1);
                if constexpr (MIN16) {
                  const PfA8 ones = pf_ones_a8();
                  PfAcc& mdl = kPfSplitHiLo ? mnl_acc[nb] : min_acc[nb];
                  pf_mma4_acc(mdl, ones, ones, xl0, xl1);
                }
              }
            }
          }
        }
        const float fa = hh ? s1a : s0a, fb = hh ? s1b : s0b;
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          float sub[8], sbl[8];
          pf_mma_unpack(sub, sub_acc[nb]);
          if constexpr (HILO && kPfSplitHiLo) pf_mma_unpack(sbl, sbl_acc[nb]);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, (HILO && kPfSplitHiLo) ? sub[i] + sbl[i] : sub[i], acc[nb][i]);
        }
        if constexpr (MIN16) {
          const float mh = hh ? mm1 : mm;
          const float ma = __shfl_sync(0xffffffffu, mh, srcA), mb = __shfl_sync(0xffffffffu, mh, srcB);
#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            float msub[8], msbl[8];
            pf_mma_unpack(msub, min_acc[nb]);
            if constexpr (HILO && kPfSplitHiLo) pf_mma_unpack(msbl, mnl_acc[nb]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
              acc[nb][i] = fmaf(-((i & 2) ? mb : ma), (HILO && kPfSplitHiLo) ? msub[i] + msbl[i] : msub[i], acc[nb][i]);
          }
        }
      }
      if constexpr (T == T_F32) {
        pf_codes_f32<PfMemS, true>(mine0 + (gi * 32 / Fmt<T>::BE) * Fmt<T>::BB, c, s0, s1, mm);
        if (!rv) s0 = 0.f;
        const float sla = __shfl_sync(0xffffffffu, s0, srcA), slb = __shfl_sync(0xffffffffu, s0, srcB);
        PfAcc sub_acc[4], sbl_acc[4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          pf_acc_zero(sub_acc[nb]);
          if constexpr (HILO && kPfSplitHiLo) pf_acc_zero(sbl_acc[nb]);
        }
#pragma unroll
        for (int st4 = 0; st4 < 2; ++st4) {
          const int k0 = 16 * st4;
          PfA8 a8_0, a8_1;
          pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
          pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            const uint4 xh0 = __ldg(xgh[nb] + k0);
            const uint4 xh1 = __ldg(xgh[nb] + k0 + 8);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
            if (!HILO && a.hilo && a.xl) {
              const uint4 xl0 = __ldg(xgl[nb] + k0);
              const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
              pf_mma4_sm61_hl(sub_acc[nb], a8_0, a8_1, xh0, xh1, xl0, xl1);
            } else
#endif
            {
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
              if constexpr (HILO) {
                const uint4 xl0 = __ldg(xgl[nb] + k0);
                const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
                PfAcc& dl = kPfSplitHiLo ? sbl_acc[nb] : sub_acc[nb];
                pf_mma4_acc(dl, a8_0, a8_1, xl0, xl1);
              }
            }
          }
        }
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          float sub[8], sbl[8];
          pf_mma_unpack(sub, sub_acc[nb]);
          if constexpr (HILO && kPfSplitHiLo) pf_mma_unpack(sbl, sbl_acc[nb]);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            acc[nb][i] = fmaf((i & 2) ? slb : sla, (HILO && kPfSplitHiLo) ? sub[i] + sbl[i] : sub[i], acc[nb][i]);
        }
      }
      if constexpr (MIN) {
        const float ma = __shfl_sync(0xffffffffu, mm, srcA), mb = __shfl_sync(0xffffffffu, mm, srcB);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb)
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float xsm = xs[(8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2)) * (CG + 1) + gi];
            acc[nb][i] = fmaf(-((i & 2) ? mb : ma), xsm, acc[nb][i]);
          }
      }
    }
  }
  if (!live) return;
  if constexpr (SK) {  // the warps' partial sums, added in warp order by warp 0
    __syncthreads();  // staging rows and tables no longer read: the shared memory holds the partial sums
    float* red = reinterpret_cast<float*>(pf_wsm);
#pragma unroll
    for (int nb = 0; nb < 4; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) red[(warp * 32 + 8 * nb + i) * 32 + lane] = acc[nb][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float t = red[(8 * nb + i) * 32 + lane];
#pragma unroll
        for (int w = 1; w < kPfWarps; ++w) t += red[(w * 32 + 8 * nb + i) * 32 + lane];
        acc[nb][i] = t;
      }
  }
  // epilogue: undo the token scale, then store or add in fixed point
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
      const int slot = dp4a_mode ? (8 * nb + i) : (8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2));
      const int row = dp4a_mode ? row_dp4a : (row0 + ((i & 2) ? rDb : rDa));
#else
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
#endif
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);  // 2^36: exact scaling
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

// ---- NL3 expert gate / up: types 51-53 ------------------------------------------------------------------------------
// quant/nl3.h holds the format: per value a 3-bit code c into a fixed int8 table T, per 256 values an fp16 d, per
// grain (32 / 16 / 8 values) a 4-bit odd multiplier 1 + 2m; value = (d (1 + 2m)) (T[c] / 127). Rows are 2560 wide and
// live in 4-row groups, so a row has no address of its own: the kernel takes the matrix base and the row number.
// A lane decodes item g (inputs 32 g .. 32 g + 31) of its own row straight from global memory: the group layout puts the
// item's two code words, its high-bit word, d and the multipliers at aligned offsets (4-byte words, a 2-byte d), so there
// is no staging. Codes become the integers T[c] (|T| <= 115, exact in fp16; one byte permute looks up 4 codes), a grain's
// scale is d (1 + 2m) (11 x 5 significant bits: exact in fp32), and 1 / 127 is applied once to the row sum in the
// epilogue. A weight so enters as d (1 + 2m) T / 127 itself, where the host reconstruction rounds T / 127 and the product
// (2^-24 relative apart; kernel_check compares against quant::dequant_row_l4). Every grain runs into fresh accumulators
// folded by its scale (NL3_8: 4 folds a group); items in ascending order, as in pf_gemm_kernel (batch invariant).
template <int NT> struct PfNl3 {
  static constexpr int NSEG = lane::is_nl4(NT) ? (32 / quant::nl4::grain(NT)) : (32 / quant::nl3::grain(NT));
  static constexpr int GB = lane::is_nl4(NT) ? quant::nl4::group_bytes(NT) : quant::nl3::group_bytes(NT);
};
// T[c0 .. c0 + 3] as int8 bytes of a word (quant::nl3::level_i8: c < 4 -> -m[3 - c], else m[c - 4])
__host__ __device__ constexpr uint32_t pf_nl3_tab(int type, int c0) {
  uint32_t w = 0;
  for (int c = c0; c < c0 + 4; ++c) {
    const int a = c < 4 ? 3 - c : c - 4;
    const int m = type == lane::kNL3_32 ? (a == 0 ? 12 : a == 1 ? 38 : a == 2 ? 68 : 108)
                : type == lane::kNL3_16 ? (a == 0 ? 13 : a == 1 ? 41 : a == 2 ? 72 : 113)
                                        : (a == 0 ? 14 : a == 1 ? 43 : a == 2 ? 75 : 115);
    w |= static_cast<uint32_t>(static_cast<uint8_t>(c < 4 ? -m : m)) << (8 * (c - c0));
  }
  return w;
}
// item g of row r: c[i] = fp16 pair (T of value 2i, 2i + 1), s[seg] = d (1 + 2m) of the grain (quant::nl3::locate /
// item_codes / item_mults / item_d, the same bytes)
template <int NT>
__device__ __forceinline__ void pf_codes_nl3(const uint8_t* mat, int r, int g, uint32_t (&c)[16], float (&s)[PfNl3<NT>::NSEG]) {
  const uint8_t* gb = mat + static_cast<int64_t>(r >> 2) * PfNl3<NT>::GB;
  const int i = r & 3, t = g & 15, q = g >> 4;
  const int j = q == 0 ? 0 : q == 1 ? 3 : q == 2 ? 1 : q == 3 ? 4 : 2;
  if constexpr (lane::is_nl4(NT)) {
    constexpr uint32_t kT0 = 0xBFAD9881u, kT1 = 0xF6EADDCFu, kT2 = 0x26190D01u, kT3 = 0x71594535u;
    const uint4 qw = __ldg(reinterpret_cast<const uint4*>(gb + ((i * 5 + j) * 16 + t) * 16));
    const float d = f16f(__ldg(reinterpret_cast<const unsigned short*>(gb + quant::nl4::kDD + i * 20 + (t >> 3) * 10 + 2 * j)));
    const uint8_t* cc = gb + quant::nl4::kCC;
    if constexpr (NT == lane::kNL4_32) {
      const uint32_t b = __ldg(cc + i * 40 + (4 * (t >> 3) + ((t & 7) >> 1)) * 5 + j);
      s[0] = fm(d, static_cast<float>(1 + 2 * static_cast<int>((t & 1) ? b >> 4 : b & 15u)));
    } else {
      const uint32_t b = __ldg(cc + i * 80 + 5 * t + j);
      s[0] = fm(d, static_cast<float>(1 + 2 * static_cast<int>(b & 15u)));
      s[1] = fm(d, static_cast<float>(1 + 2 * static_cast<int>(b >> 4)));
    }
    const uint32_t ww[4] = {qw.x, qw.y, qw.z, qw.w};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t q4 = ww[l];
      const uint32_t q7 = q4 & 0x77777777u;
      const uint32_t sel_lh = 0x32103210u | ((q4 & 0x88888888u) >> 1);
      const uint32_t t0 = __byte_perm(__byte_perm(kT0, kT1, q7), __byte_perm(kT2, kT3, q7), sel_lh);
      const uint32_t t1 = __byte_perm(__byte_perm(kT0, kT1, q7 >> 16), __byte_perm(kT2, kT3, q7 >> 16), sel_lh >> 16);
      const uint32_t lo = __byte_perm(t0, t1, 0x6420u);
      const uint32_t hi = __byte_perm(t0, t1, 0x7531u);
      pf_bytes_h2(lo ^ 0x80808080u, kPfH1152, c[2 * l], c[2 * l + 1]);
      pf_bytes_h2(hi ^ 0x80808080u, kPfH1152, c[8 + 2 * l], c[8 + 2 * l + 1]);
    }
    return;
  }
  constexpr uint32_t T0 = pf_nl3_tab(NT, 0), T1 = pf_nl3_tab(NT, 4);
  // lane t's chunk of row i: L word pair (bits 0-1 of values 0-15 / 16-31) at byte 8 j, H (bit 2) at byte 40 + 4 j
  const uint32_t* lw = reinterpret_cast<const uint32_t*>(gb + ((i * 3 + (j >> 1)) * 16 + t) * 16 + 8 * (j & 1));
  const uint8_t* hp = j < 2 ? gb + ((i * 3 + 2) * 16 + t) * 16 + 8 + 4 * j
                    : j < 4 ? gb + 3072 + i * 128 + 8 * t + 4 * (j - 2) : gb + 3584 + i * 64 + 4 * t;
  const uint32_t L0 = __ldg(lw), L1 = __ldg(lw + 1), H = __ldg(reinterpret_cast<const uint32_t*>(hp));
  const float d = f16f(__ldg(reinterpret_cast<const unsigned short*>(gb + 3840 + i * 20 + (t >> 3) * 10 + 2 * j)));
  const uint8_t* cc = gb + 3920;  // multiplier codes
  if constexpr (NT == lane::kNL3_32) {
    const uint32_t b = __ldg(cc + i * 40 + (4 * (t >> 3) + ((t & 7) >> 1)) * 5 + j);
    s[0] = fm(d, static_cast<float>(1 + 2 * static_cast<int>((t & 1) ? b >> 4 : b & 15u)));
  } else if constexpr (NT == lane::kNL3_16) {
    const uint32_t b = __ldg(cc + i * 80 + 5 * t + j);
    s[0] = fm(d, static_cast<float>(1 + 2 * static_cast<int>(b & 15u)));
    s[1] = fm(d, static_cast<float>(1 + 2 * static_cast<int>(b >> 4)));
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t b = __ldg(cc + i * 160 + 10 * t + 2 * j + h);
      s[2 * h] = fm(d, static_cast<float>(1 + 2 * static_cast<int>(b & 15u)));
      s[2 * h + 1] = fm(d, static_cast<float>(1 + 2 * static_cast<int>(b >> 4)));
    }
  }
  // codes of values 8 k .. 8 k + 7 as 8 nibbles (bit 3 clear: a plain byte select)
  const uint32_t sel[4] = {(L0 & 0x33333333u) | ((H & 0x11111111u) << 2), ((L0 >> 2) & 0x33333333u) | ((H & 0x22222222u) << 1),
                           (L1 & 0x33333333u) | (H & 0x44444444u), ((L1 >> 2) & 0x33333333u) | ((H & 0x88888888u) >> 1)};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    pf_bytes_h2(__byte_perm(T0, T1, sel[k]) ^ 0x80808080u, kPfH1152, c[4 * k], c[4 * k + 1]);
    pf_bytes_h2(__byte_perm(T0, T1, sel[k] >> 16) ^ 0x80808080u, kPfH1152, c[4 * k + 2], c[4 * k + 3]);
  }
}

// The pf_gemm_kernel tile (4 warps x 32 rows, 32 tokens, dense or expert tiles, split K for small dense matrices) with
// the NL3 decode; dynamic shared memory holds only the split-K partial sums.
template <int NT, bool HILO, bool SK = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__global__ void __launch_bounds__(kPfThreads, 2) pf_gemm_nl3_kernel(const PfGemmArgs a) {
#else
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_nl3_kernel(const PfGemmArgs a) {
#endif
  constexpr int NSEG = PfNl3<NT>::NSEG, STEPS = 4 / NSEG;  // 8-input steps a grain
  extern __shared__ __align__(16) uint32_t pf_wsm[];
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_w[kPfTok], s_s[kPfTok];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ntok;
  const uint8_t* mat;
  if (a.tiles) {
    if (static_cast<int>(blockIdx.y) >= *a.n_tiles) return;
    const PfTile tl = a.tiles[blockIdx.y];
    if (tl.w == 0) {  // missing expert weights, as in pf_gemm_kernel
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    mat = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < kPfTok) {
      if (tid < ntok) {
        const int pos = tl.first + tid, cell = a.order[pos];
        s_x[tid] = a.pos_x ? pos : cell / a.x_div;
        s_o[tid] = a.pos_o ? pos : cell / a.o_div;
        s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      } else {
        s_x[tid] = -1, s_o[tid] = -1, s_w[tid] = 0.f;
      }
    }
  } else {
    const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
    ntok = min(kPfTok, a.n_tok - t0);
    mat = a.w;
    if (tid < kPfTok) {
      const int xr = tid < ntok ? t0 + tid : -1;
      s_x[tid] = xr, s_o[tid] = xr, s_w[tid] = 1.f;
    }
  }
  if (ntok <= 0) return;
  if (tid < kPfTok) s_s[tid] = s_x[tid] >= 0 ? a.xs[s_x[tid]] : 0.f;
  __syncthreads();
  const int wr0 = SK ? static_cast<int>(blockIdx.x) * 32 : static_cast<int>(blockIdx.x) * kPfRows + warp * 32;
  if (wr0 >= a.M) return;  // uniform for the CTA with split K (one row block), else per warp (no block syncs below)
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;
  const uint4* xh4[4];
  const uint4* xl4[4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }
  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;
  const int G = a.K / 32;
  int g_lo = 0, g_hi = G;  // the warp's items (all, or its quarter with split K)
  if constexpr (SK) {
    const int per = (G + kPfWarps - 1) / kPfWarps;
    g_lo = min(G, warp * per), g_hi = min(G, g_lo + per);
  }
  const int rd = rv ? rowA : 0;  // a row past the matrix decodes row 0 with zero scales
#pragma unroll 1
  for (int g = g_lo; g < g_hi; ++g) {
    const uint4* xgh[4];
    const uint4* xgl[4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) xgh[nb] = xh4[nb] + 32 * g, xgl[nb] = xl4[nb] + 32 * g;
    uint32_t c[16];
    float sc[NSEG];
    pf_codes_nl3<NT>(mat, rd, g, c, sc);
#pragma unroll
    for (int hh = 0; hh < NSEG; ++hh) {
      const float sv = rv ? sc[hh] : 0.f;
      const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);
      PfAcc sub_acc[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) pf_acc_zero(sub_acc[nb]);
      if constexpr (STEPS >= 2) {
#pragma unroll
        for (int st4 = 0; st4 < STEPS / 2; ++st4) {
          const int k0 = 8 * (STEPS * hh + 2 * st4);  // element within the group
          PfA8 a8_0, a8_1;
          pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
          pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            const uint4 xh0 = __ldg(xgh[nb] + k0);
            const uint4 xh1 = __ldg(xgh[nb] + k0 + 8);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
            if (!HILO && a.hilo && a.xl) {
              const uint4 xl0 = __ldg(xgl[nb] + k0);
              const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
              pf_mma4_sm61_hl(sub_acc[nb], a8_0, a8_1, xh0, xh1, xl0, xl1);
            } else
#endif
            {
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
              if constexpr (HILO) {
                const uint4 xl0 = __ldg(xgl[nb] + k0);
                const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
                pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xl0, xl1);
              }
            }
          }
        }
      } else {
        const int k0 = 8 * hh;
        PfA8 a8;
        pf_prep_a8(a8, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const uint4 xh = __ldg(xgh[nb] + k0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
          if (!HILO && a.hilo && a.xl) {
            const uint4 xl = __ldg(xgl[nb] + k0);
            pf_mma2_sm61_hl(sub_acc[nb], a8, xh, xl);
          } else
#endif
          {
            pf_mma2_acc(sub_acc[nb], a8, xh);
            if constexpr (HILO) {
              const uint4 xl = __ldg(xgl[nb] + k0);
              pf_mma2_acc(sub_acc[nb], a8, xl);
            }
          }
        }
      }
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        float sub[8];
        pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
      }
    }
  }
  if constexpr (SK) {  // the warps' partial sums, added in warp order by warp 0 (as pf_gemm_kernel)
    __syncthreads();
    float* red = reinterpret_cast<float*>(pf_wsm);
#pragma unroll
    for (int nb = 0; nb < 4; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) red[(warp * 32 + 8 * nb + i) * 32 + lane] = acc[nb][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float t = red[(8 * nb + i) * 32 + lane];
#pragma unroll
        for (int w = 1; w < kPfWarps; ++w) t += red[(w * 32 + 8 * nb + i) * 32 + lane];
        acc[nb][i] = t;
      }
  }
  // epilogue: the table's 1 / 127, the token scale, then store or add in fixed point
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = __fdiv_rn(acc[nb][i], 127.f) * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);  // 2^36: exact scaling
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

// ---- FITQ 128-element rotated trellis prefill GEMM (types 58-63) ------------------------------------------------
// Rotates each 128-element input block of the tile's <= 32 tokens in-register via R_128 = D(s_128) * H_128
// (scaled by 2^-4 to guarantee zero fp16 overflow, restored by 16.0f in the per-block scale) into shared memory
// B-fragments, then runs single-limb (or HILO exact) HMMA.884 across all 128 elements before a single scale fold.
template <bool HILO>
struct PfFitqXlSmem {
  uint4 data[4][16][8];
};
template <>
struct PfFitqXlSmem<false> {
  uint4 data[1][1][1];
};

template <int FTYPE>
__device__ __forceinline__ void pf_ld_fitq_blk(const uint8_t* blk, float& d_out,
                                               uint32_t (&w_out)[quant::fitq::Traits<FTYPE>::kW128]) {
  constexpr int W = quant::fitq::Traits<FTYPE>::kW128;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(blk);
  if ((addr & 2u) == 0u) {
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr);
    uint32_t cur = __ldg(s4);
    d_out = f16f(cur & 0xFFFFu);
#pragma unroll
    for (int i = 0; i < W - 1; ++i) {
      const uint32_t nxt = __ldg(s4 + i + 1);
      w_out[i] = __funnelshift_r(cur, nxt, 16);
      cur = nxt;
    }
    const uint32_t tail = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + W)));
    w_out[W - 1] = __funnelshift_r(cur, tail, 16);
  } else {
    d_out = f16f(__ldg(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr + 2);
#pragma unroll
    for (int i = 0; i < W; ++i) w_out[i] = __ldg(s4 + i);
  }
}

template <int FTYPE>
__device__ __forceinline__ void pf_ld_fitq_blk_smem(const uint8_t* blk, float& d_out,
                                                    uint32_t (&w_out)[quant::fitq::Traits<FTYPE>::kW128]) {
  constexpr int W = quant::fitq::Traits<FTYPE>::kW128;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(blk);
  if ((addr & 2u) == 0u) {
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr);
    uint32_t cur = s4[0];
    d_out = f16f(cur & 0xFFFFu);
#pragma unroll
    for (int i = 0; i < W - 1; ++i) {
      const uint32_t nxt = s4[i + 1];
      w_out[i] = __funnelshift_r(cur, nxt, 16);
      cur = nxt;
    }
    const uint32_t tail = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(s4 + W));
    w_out[W - 1] = __funnelshift_r(cur, tail, 16);
  } else {
    d_out = f16f(*reinterpret_cast<const uint16_t*>(blk));
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr + 2);
#pragma unroll
    for (int i = 0; i < W; ++i) w_out[i] = s4[i];
  }
}

__device__ __forceinline__ void pf_fwht128_sign_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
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

// Fused expert-order gather + block-128 FWHT pre-rotation for FITQ gate/up GEMMs.
// Grid: (npos + 7) / 8 blocks of 256 threads (8 warps = 1 exact pf_x4 8-row group).
// 4 KB SMEM transpose converts scattered stores into 100% coalesced 128-byte cache-line writes (bit-identical!).
[[maybe_unused]] static __global__ void __launch_bounds__(256, 4) pf_fitq_gather_x_kernel(
    const __half* __restrict__ sh, const __half* __restrict__ sl, const float* __restrict__ ss,
    const int32_t* __restrict__ order, int n_pos, int K, int div, int hl,
    __half* __restrict__ dh, __half* __restrict__ dl, float* __restrict__ ds, float* __restrict__ dsum,
    const int32_t* __restrict__ n_tiles = nullptr, bool vtq_rot = false) {
  __shared__ uint2 sm_dh[8][33];
  __shared__ uint2 sm_dl[8][33];
  __shared__ uint8_t sm_ok[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int p0 = static_cast<int>(blockIdx.x) * 8;
  const int lim = n_tiles ? min(n_pos, n_tiles[1]) : n_pos;
  if (p0 >= lim) return;  // uniform across CTA
  const int p = p0 + warp;
  const bool in_bounds = (p < lim);
  int o = -1;
  if (in_bounds) {
    o = order[p];
    if (o < 0 && lane == 0) ds[p] = 0.f;
  }
  const bool active = in_bounds && (o >= 0);
  if (lane == 0) sm_ok[warp] = active ? 1u : 0u;
  const int src = active ? (o / div) : 0;
  if (active && lane == 0) ds[p] = ss[src];
  __syncthreads();

  const int B128 = K >> 7;
  const int c8_lane = lane >> 1;
  const int e0_lane = (lane & 1) * 4;
  const int64_t src_base = 8 * pf_x4(src, K) + e0_lane;
  const bool use_xl = (hl != 0) && (sl != nullptr) && (dl != nullptr);
  const int w_c8 = tid >> 4;
  const int w_we = tid & 15;
  const int w_row = w_we >> 1;
  const int w_lane = (w_c8 << 1) | (w_we & 1);
  const bool w_active = sm_ok[w_row] != 0;
  uint2* const dh2 = reinterpret_cast<uint2*>(dh);
  uint2* const dl2 = use_xl ? reinterpret_cast<uint2*>(dl) : nullptr;
  const int64_t grp_base_u2 = 2 * static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(K);

  for (int b = 0; b < B128; ++b) {
    if (active) {
      const int64_t off_c = 64 * static_cast<int64_t>(16 * b + c8_lane);
      const uint2 hraw = __ldg(reinterpret_cast<const uint2*>(sh + src_base + off_c));
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.y));
      float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
      if (use_xl) {
        const uint2 lraw = __ldg(reinterpret_cast<const uint2*>(sl + src_base + off_c));
        const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.x));
        const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.y));
        v0 += l0.x;
        v1 += l0.y;
        v2 += l1.x;
        v3 += l1.y;
      }
      if (vtq_rot) quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      else pf_fwht128_sign_reg(v0, v1, v2, v3, lane);
      v0 *= 0.0625f;
      v1 *= 0.0625f;
      v2 *= 0.0625f;
      v3 *= 0.0625f;
      const __half h0 = pf_flush(v0), h1 = pf_flush(v1), h2 = pf_flush(v2), h3 = pf_flush(v3);
      const __half2 hp0 = __halves2half2(h0, h1), hp1 = __halves2half2(h2, h3);
      sm_dh[warp][lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&hp0), *reinterpret_cast<const uint32_t*>(&hp1));
      if (use_xl) {
        const __half l0 = pf_flush(v0 - __half2float(h0)), l1 = pf_flush(v1 - __half2float(h1));
        const __half l2 = pf_flush(v2 - __half2float(h2)), l3 = pf_flush(v3 - __half2float(h3));
        const __half2 lp0 = __halves2half2(l0, l1), lp1 = __halves2half2(l2, l3);
        sm_dl[warp][lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&lp0), *reinterpret_cast<const uint32_t*>(&lp1));
      }
      float sum = v0 + v1 + v2 + v3;
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, m);
      if (lane == 0 && dsum) dsum[static_cast<int64_t>(p) * B128 + b] = sum;
    }
    __syncthreads();
    if (w_active) {
      const int64_t dst_u2 = grp_base_u2 + 16 * static_cast<int64_t>(16 * b + w_c8) + w_we;
      dh2[dst_u2] = sm_dh[w_row][w_lane];
      if (dl2) dl2[dst_u2] = sm_dl[w_row][w_lane];
    }
    __syncthreads();
  }
}

// Fused SiLU(g)*u + per-row scale + block-128 FWHT pre-rotation for FITQ down GEMMs.
// 4 KB SMEM transpose produces 100% coalesced 128-byte stores into pf_x4 xh/xl (bit-identical!).
[[maybe_unused]] static __global__ void __launch_bounds__(256, 4) pf_fitq_silu_mul_prep_kernel(
    const float* __restrict__ gbuf, const float* __restrict__ ubuf, int K, int max_npos,
    const int32_t* __restrict__ n_tiles, const int32_t* __restrict__ order,
    __half* __restrict__ xh, __half* __restrict__ xl, float* __restrict__ xs, float* __restrict__ xsum,
    bool vtq_rot = false) {
  __shared__ uint2 sm_dh[8][33];
  __shared__ uint2 sm_dl[8][33];
  __shared__ uint8_t sm_ok[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int t0 = static_cast<int>(blockIdx.x) * 8;
  const int lim = n_tiles ? min(max_npos, n_tiles[1]) : max_npos;
  if (t0 >= lim) return;  // uniform across CTA
  const int t = t0 + warp;
  const bool in_bounds = (t < lim);
  const bool pad = in_bounds && order && (order[t] < 0);
  if (pad && lane == 0) xs[t] = 0.f;
  const bool active = in_bounds && !pad;
  if (lane == 0) sm_ok[warp] = active ? 1u : 0u;
  __syncthreads();

  const int B128 = K >> 7;
  const float4* g4 = active ? reinterpret_cast<const float4*>(gbuf + static_cast<int64_t>(t) * K) : nullptr;
  const float4* u4 = (active && ubuf) ? reinterpret_cast<const float4*>(ubuf + static_cast<int64_t>(t) * K) : nullptr;
  float sc = 0.f;
  if (active) {
    float mx = 0.f;
    for (int b = 0; b < B128; ++b) {
      const float4 gv = __ldg(g4 + b * 32 + lane);
      float4 hv = gv;
      if (u4) {
        const float4 uv = __ldg(u4 + b * 32 + lane);
        hv = make_float4(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w);
      }
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w))));
    }
    mx = warp_max_pos_f32(mx);
    int e = 0;
    if (mx > 0.f && isfinite(mx)) e = min(100, max(-114, 14 - ilogbf(mx)));
    sc = ldexpf(1.f, e);
    if (lane == 0) xs[t] = ldexpf(1.f, -e);
  }

  const int w_c8 = tid >> 4;
  const int w_we = tid & 15;
  const int w_row = w_we >> 1;
  const int w_lane = (w_c8 << 1) | (w_we & 1);
  const bool w_active = sm_ok[w_row] != 0;
  uint2* const xh2 = reinterpret_cast<uint2*>(xh);
  uint2* const xl2 = xl ? reinterpret_cast<uint2*>(xl) : nullptr;
  const int64_t grp_base_u2 = 2 * static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(K);

  for (int b = 0; b < B128; ++b) {
    if (active) {
      const float4 gv = __ldg(g4 + b * 32 + lane);
      float4 hv = gv;
      if (u4) {
        const float4 uv = __ldg(u4 + b * 32 + lane);
        hv = make_float4(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w);
      }
      float v0 = hv.x * sc, v1 = hv.y * sc, v2 = hv.z * sc, v3 = hv.w * sc;
      if (vtq_rot) quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      else pf_fwht128_sign_reg(v0, v1, v2, v3, lane);
      v0 *= 0.0625f;
      v1 *= 0.0625f;
      v2 *= 0.0625f;
      v3 *= 0.0625f;
      const __half h0 = pf_flush(v0), h1 = pf_flush(v1), h2 = pf_flush(v2), h3 = pf_flush(v3);
      const __half2 hp0 = __halves2half2(h0, h1), hp1 = __halves2half2(h2, h3);
      sm_dh[warp][lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&hp0), *reinterpret_cast<const uint32_t*>(&hp1));
      if (xl) {
        const __half l0 = pf_flush(v0 - __half2float(h0)), l1 = pf_flush(v1 - __half2float(h1));
        const __half l2 = pf_flush(v2 - __half2float(h2)), l3 = pf_flush(v3 - __half2float(h3));
        const __half2 lp0 = __halves2half2(l0, l1), lp1 = __halves2half2(l2, l3);
        sm_dl[warp][lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&lp0), *reinterpret_cast<const uint32_t*>(&lp1));
      }
      float sum = v0 + v1 + v2 + v3;
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, m);
      if (lane == 0 && xsum) xsum[static_cast<int64_t>(t) * B128 + b] = sum;
    }
    __syncthreads();
    if (w_active) {
      const int64_t dst_u2 = grp_base_u2 + 16 * static_cast<int64_t>(16 * b + w_c8) + w_we;
      xh2[dst_u2] = sm_dh[w_row][w_lane];
      if (xl2) xl2[dst_u2] = sm_dl[w_row][w_lane];
    }
    __syncthreads();
  }
}

template <int FTYPE, bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_fitq_kernel(const PfGemmArgs a) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr uint32_t kBiasH2 = (static_cast<uint32_t>(Tr::kBiasHalfBits) << 16) | static_cast<uint32_t>(Tr::kBiasHalfBits);

  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_w[kPfTok], s_s[kPfTok], s_xsum[kPfTok];
  __shared__ __align__(16) uint4 sm_xh[4][16][8];
  __shared__ __align__(16) PfFitqXlSmem<HILO> sm_xl;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ntok = 0;
  const uint8_t* mat = nullptr;
  if (a.tiles) {
    if (static_cast<int>(blockIdx.y) >= *a.n_tiles) return;
    const PfTile tl = a.tiles[blockIdx.y];
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    mat = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < kPfTok) {
      if (tid < ntok) {
        const int pos = tl.first + tid, cell = a.order[pos];
        s_x[tid] = a.pos_x ? pos : cell / a.x_div;
        s_o[tid] = a.pos_o ? pos : cell / a.o_div;
        s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      } else {
        s_x[tid] = -1, s_o[tid] = -1, s_w[tid] = 0.f;
      }
    }
  } else {
    const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
    ntok = min(kPfTok, a.n_tok - t0);
    mat = a.w;
    if (tid < kPfTok) {
      const int xr = tid < ntok ? t0 + tid : -1;
      s_x[tid] = xr, s_o[tid] = xr, s_w[tid] = 1.f;
    }
  }
  if (ntok <= 0) return;
  if (tid < kPfTok) s_s[tid] = s_x[tid] >= 0 ? a.xs[s_x[tid]] : 0.f;
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * kPfRows + warp * 32;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;
  const int rd = rv ? rowA : 0;
  const uint8_t* wrow = mat + static_cast<int64_t>(rd) * a.row_bytes;

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int B128 = a.K >> 7;
  const int c8_lane = lane >> 1;
  const int e0_lane = (lane & 1) * 4;
  const bool use_xl = HILO && (a.xl != nullptr);

#pragma unroll 1
  for (int b = 0; b < B128; ++b) {
    // All 4 warps cooperatively rotate the tile's <= 32 tokens for block b into SMEM B-fragments.
    for (int t = warp; t < kPfTok; t += kPfWarps) {
      const int xr = s_x[t];
      if (xr >= 0) {
        const int64_t off = 8 * pf_x4(xr, a.K) + 64 * static_cast<int64_t>(16 * b + c8_lane) + e0_lane;
        const uint2 hraw = __ldg(reinterpret_cast<const uint2*>(a.xh + off));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.y));
        float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
        if (use_xl) {
          const uint2 lraw = __ldg(reinterpret_cast<const uint2*>(a.xl + off));
          const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.x));
          const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.y));
          v0 += l0.x;
          v1 += l0.y;
          v2 += l1.x;
          v3 += l1.y;
        }
        pf_fwht128_sign_reg(v0, v1, v2, v3, lane);
        v0 *= 0.0625f;
        v1 *= 0.0625f;
        v2 *= 0.0625f;
        v3 *= 0.0625f;
        const __half h0 = pf_flush(v0), h1 = pf_flush(v1), h2 = pf_flush(v2), h3 = pf_flush(v3);
        __half* dh = reinterpret_cast<__half*>(&sm_xh[t >> 3][c8_lane][t & 7]) + e0_lane;
        dh[0] = h0;
        dh[1] = h1;
        dh[2] = h2;
        dh[3] = h3;
        if constexpr (HILO) {
          __half* dl = reinterpret_cast<__half*>(&sm_xl.data[t >> 3][c8_lane][t & 7]) + e0_lane;
          dl[0] = pf_flush(v0 - __half2float(h0));
          dl[1] = pf_flush(v1 - __half2float(h1));
          dl[2] = pf_flush(v2 - __half2float(h2));
          dl[3] = pf_flush(v3 - __half2float(h3));
        }
        if constexpr (Tr::kCentreRem != 0.0f) {
          float sum = v0 + v1 + v2 + v3;
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, m);
          if (lane == 0) s_xsum[t] = sum;
        }
      } else {
        __half* dh = reinterpret_cast<__half*>(&sm_xh[t >> 3][c8_lane][t & 7]) + e0_lane;
        dh[0] = dh[1] = dh[2] = dh[3] = __float2half_rn(0.f);
        if constexpr (HILO) {
          __half* dl = reinterpret_cast<__half*>(&sm_xl.data[t >> 3][c8_lane][t & 7]) + e0_lane;
          dl[0] = dl[1] = dl[2] = dl[3] = __float2half_rn(0.f);
        }
        if constexpr (Tr::kCentreRem != 0.0f) {
          if (lane == 0) s_xsum[t] = 0.f;
        }
      }
    }
    __syncthreads();

    if (wr0 < a.M) {
      float d = 0.f;
      uint32_t w[Tr::kW128];
      if (a.fitq_sp != 0) {
        const uint32_t d0 = fitq_k::fitq_sp_fetch_odd_word<FTYPE>(mat, a.M, B128, rd, b, 0);
        d = f16f(d0 >> 16);
#pragma unroll
        for (int wi = 0; wi < Tr::kW128; ++wi)
          w[wi] = fitq_k::fitq_sp_fetch_odd_word<FTYPE>(mat, a.M, B128, rd, b, wi + 1);
      } else {
        pf_ld_fitq_blk<FTYPE>(wrow + static_cast<int64_t>(b) * BB, d, w);
      }
      const float sv = rv ? (d * 16.0f) : 0.f;
      const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);

      PfAcc sub_acc[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) pf_acc_zero(sub_acc[nb]);

#pragma unroll
      for (int st4 = 0; st4 < 8; ++st4) {
        const uint32_t q0 = Tr::decode_step(w, 4 * st4 + 0);
        const uint32_t q1 = Tr::decode_step(w, 4 * st4 + 1);
        const uint32_t q2 = Tr::decode_step(w, 4 * st4 + 2);
        const uint32_t q3 = Tr::decode_step(w, 4 * st4 + 3);
        uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
        pf_bytes_h2(q0, kBiasH2, c0, c1);
        pf_bytes_h2(q1, kBiasH2, c2, c3);
        pf_bytes_h2(q2, kBiasH2, c4, c5);
        pf_bytes_h2(q3, kBiasH2, c6, c7);
        PfA8 a8_0, a8_1;
        pf_prep_a8(a8_0, c0, c1, c2, c3);
        pf_prep_a8(a8_1, c4, c5, c6, c7);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const uint4 xh0 = sm_xh[nb][2 * st4 + 0][j];
          const uint4 xh1 = sm_xh[nb][2 * st4 + 1][j];
          pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
          if constexpr (HILO) {
            const uint4 xl0 = sm_xl.data[nb][2 * st4 + 0][j];
            const uint4 xl1 = sm_xl.data[nb][2 * st4 + 1][j];
            pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xl0, xl1);
          }
        }
      }

#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        float sub[8];
        pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float s_val = sub[i];
          if constexpr (Tr::kCentreRem != 0.0f) {
            const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
            s_val = fmaf(-Tr::kCentreRem, s_xsum[slot], s_val);
          }
          acc[nb][i] = fmaf((i & 2) ? fb : fa, s_val, acc[nb][i]);
        }
      }
    }
    __syncthreads();
  }

  if (wr0 >= a.M) return;
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);  // 2^36: exact scaling
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

template <int VTYPE, bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_vtq_kernel(const PfGemmArgs a) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;

  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_w[kPfTok], s_s[kPfTok];
  __shared__ __align__(16) uint4 sm_xh[4][16][8];
  __shared__ __align__(16) PfFitqXlSmem<HILO> sm_xl;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ntok = 0;
  const uint8_t* mat = nullptr;
  if (a.tiles) {
    if (static_cast<int>(blockIdx.y) >= *a.n_tiles) return;
    const PfTile tl = a.tiles[blockIdx.y];
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    mat = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < kPfTok) {
      if (tid < ntok) {
        const int pos = tl.first + tid, cell = a.order[pos];
        s_x[tid] = a.pos_x ? pos : cell / a.x_div;
        s_o[tid] = a.pos_o ? pos : cell / a.o_div;
        s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      } else {
        s_x[tid] = -1, s_o[tid] = -1, s_w[tid] = 0.f;
      }
    }
  } else {
    const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
    ntok = min(kPfTok, a.n_tok - t0);
    mat = a.w;
    if (tid < kPfTok) {
      const int xr = tid < ntok ? t0 + tid : -1;
      s_x[tid] = xr, s_o[tid] = xr, s_w[tid] = 1.f;
    }
  }
  if (ntok <= 0) return;
  if (tid < kPfTok) s_s[tid] = s_x[tid] >= 0 ? a.xs[s_x[tid]] : 0.f;
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * kPfRows + warp * 32;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  const int B128 = a.K >> 7;
  const int c8_lane = lane >> 1;
  const int e0_lane = (lane & 1) * 4;
  const bool use_xl = HILO && (a.xl != nullptr);
  const bool use_qp = (a.fitq_sp != 0) && ((a.M % 8) == 0);

  if (use_qp) {
    // Process 4 M=8 tiles in 2 halves of 2 tiles so acc_qp[2][4][8] stays 100% register-resident (0 spills).
#pragma unroll 1
    for (int mt_half = 0; mt_half < 2; ++mt_half) {
      const int wr_half = wr0 + mt_half * 16;
      float acc_qp[2][4][8];
#pragma unroll
      for (int sub_mt = 0; sub_mt < 2; ++sub_mt)
#pragma unroll
        for (int nb = 0; nb < 4; ++nb)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc_qp[sub_mt][nb][i] = 0.f;

#pragma unroll 1
      for (int b = 0; b < B128; ++b) {
        for (int t = warp; t < kPfTok; t += kPfWarps) {
          const int xr = s_x[t];
          if (xr >= 0) {
            const int64_t off = 8 * pf_x4(xr, a.K) + 64 * static_cast<int64_t>(16 * b + c8_lane) + e0_lane;
            const uint2 hraw = __ldg(reinterpret_cast<const uint2*>(a.xh + off));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.y));
            float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
            if (use_xl) {
              const uint2 lraw = __ldg(reinterpret_cast<const uint2*>(a.xl + off));
              const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.x));
              const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.y));
              v0 += l0.x; v1 += l0.y; v2 += l1.x; v3 += l1.y;
            }
            quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
            v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
            const __half h0 = pf_flush(v0), h1 = pf_flush(v1), h2 = pf_flush(v2), h3 = pf_flush(v3);
            __half* dh = reinterpret_cast<__half*>(&sm_xh[t >> 3][c8_lane][t & 7]) + e0_lane;
            dh[0] = h0; dh[1] = h1; dh[2] = h2; dh[3] = h3;
            if constexpr (HILO) {
              __half* dl = reinterpret_cast<__half*>(&sm_xl.data[t >> 3][c8_lane][t & 7]) + e0_lane;
              dl[0] = pf_flush(v0 - __half2float(h0)); dl[1] = pf_flush(v1 - __half2float(h1));
              dl[2] = pf_flush(v2 - __half2float(h2)); dl[3] = pf_flush(v3 - __half2float(h3));
            }
          } else {
            __half* dh = reinterpret_cast<__half*>(&sm_xh[t >> 3][c8_lane][t & 7]) + e0_lane;
            dh[0] = dh[1] = dh[2] = dh[3] = __float2half_rn(0.f);
            if constexpr (HILO) {
              __half* dl = reinterpret_cast<__half*>(&sm_xl.data[t >> 3][c8_lane][t & 7]) + e0_lane;
              dl[0] = dl[1] = dl[2] = dl[3] = __float2half_rn(0.f);
            }
          }
        }
        __syncthreads();

#pragma unroll
        for (int sub_mt = 0; sub_mt < 2; ++sub_mt) {
          const int r0_tile = wr_half + sub_mt * 8;
          if (r0_tile < a.M) {
            const int mt = r0_tile >> 3;
            const uint8_t* tile_ptr = mat + static_cast<int64_t>(mt * B128 + b) * TB;
            float d_row_j;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(tile_ptr, lane, d_row_j, mw);
            const float sv = d_row_j * 16.0f;
            const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);

            PfAcc sub_acc[4];
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) pf_acc_zero(sub_acc[nb]);

            const int c8_0 = 2 * q, c8_2 = 8 + 2 * q;
            uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
            quant::vtq::bytes4_to_half2x2_0x6000(mw[0], a0, a1);
            quant::vtq::bytes4_to_half2x2_0x6000(mw[1], a2, a3);
            quant::vtq::bytes4_to_half2x2_0x6000(mw[2], a4, a5);
            quant::vtq::bytes4_to_half2x2_0x6000(mw[3], a6, a7);
            PfA8 p0, p1;
            pf_prep_a8(p0, a0, a1, a2, a3);
            pf_prep_a8(p1, a4, a5, a6, a7);
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
              pf_mma4_acc(sub_acc[nb], p0, p1, sm_xh[nb][c8_0][j], sm_xh[nb][c8_0 + 1][j]);
              if constexpr (HILO)
                pf_mma4_acc(sub_acc[nb], p0, p1, sm_xl.data[nb][c8_0][j], sm_xl.data[nb][c8_0 + 1][j]);
            }

            quant::vtq::bytes4_to_half2x2_0x6000(mw[4], a0, a1);
            quant::vtq::bytes4_to_half2x2_0x6000(mw[5], a2, a3);
            quant::vtq::bytes4_to_half2x2_0x6000(mw[6], a4, a5);
            quant::vtq::bytes4_to_half2x2_0x6000(mw[7], a6, a7);
            pf_prep_a8(p0, a0, a1, a2, a3);
            pf_prep_a8(p1, a4, a5, a6, a7);
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
              pf_mma4_acc(sub_acc[nb], p0, p1, sm_xh[nb][c8_2][j], sm_xh[nb][c8_2 + 1][j]);
              if constexpr (HILO)
                pf_mma4_acc(sub_acc[nb], p0, p1, sm_xl.data[nb][c8_2][j], sm_xl.data[nb][c8_2 + 1][j]);
            }

#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
              float sub[8];
              pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
              for (int i = 0; i < 8; ++i) acc_qp[sub_mt][nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc_qp[sub_mt][nb][i]);
            }
          }
        }
        __syncthreads();
      }

      if (wr_half < a.M) {
#pragma unroll
        for (int sub_mt = 0; sub_mt < 2; ++sub_mt) {
          const int r0_tile = wr_half + sub_mt * 8;
          if (r0_tile >= a.M) break;
#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              float sum = acc_qp[sub_mt][nb][i];
              sum += __shfl_xor_sync(0xffffffffu, sum, 4);
              sum += __shfl_xor_sync(0xffffffffu, sum, 8);
              if (q == 0) {
                const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
                const int row = r0_tile + ((i & 2) ? rDb : rDa);
                if (slot < ntok && row < a.M) {
                  const float v = sum * s_s[slot];
                  const int orow = s_o[slot];
                  if (a.mode == PF_OUT_STORE) {
                    a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
                  } else {
                    const float t = v * s_w[slot];
                    if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
                    const long long f = __float2ll_rn(t * 68719476736.f);
                    atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
                  }
                }
              }
            }
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  // Canonical row-major fallback:
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;
  const int rd = rv ? rowA : 0;
  const uint8_t* wrow = mat + static_cast<int64_t>(rd) * a.row_bytes;
  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

#pragma unroll 1
  for (int b = 0; b < B128; ++b) {
    for (int t = warp; t < kPfTok; t += kPfWarps) {
      const int xr = s_x[t];
      if (xr >= 0) {
        const int64_t off = 8 * pf_x4(xr, a.K) + 64 * static_cast<int64_t>(16 * b + c8_lane) + e0_lane;
        const uint2 hraw = __ldg(reinterpret_cast<const uint2*>(a.xh + off));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.y));
        float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
        if (use_xl) {
          const uint2 lraw = __ldg(reinterpret_cast<const uint2*>(a.xl + off));
          const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.x));
          const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.y));
          v0 += l0.x; v1 += l0.y; v2 += l1.x; v3 += l1.y;
        }
        quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
        v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
        const __half h0 = pf_flush(v0), h1 = pf_flush(v1), h2 = pf_flush(v2), h3 = pf_flush(v3);
        __half* dh = reinterpret_cast<__half*>(&sm_xh[t >> 3][c8_lane][t & 7]) + e0_lane;
        dh[0] = h0; dh[1] = h1; dh[2] = h2; dh[3] = h3;
        if constexpr (HILO) {
          __half* dl = reinterpret_cast<__half*>(&sm_xl.data[t >> 3][c8_lane][t & 7]) + e0_lane;
          dl[0] = pf_flush(v0 - __half2float(h0)); dl[1] = pf_flush(v1 - __half2float(h1));
          dl[2] = pf_flush(v2 - __half2float(h2)); dl[3] = pf_flush(v3 - __half2float(h3));
        }
      } else {
        __half* dh = reinterpret_cast<__half*>(&sm_xh[t >> 3][c8_lane][t & 7]) + e0_lane;
        dh[0] = dh[1] = dh[2] = dh[3] = __float2half_rn(0.f);
        if constexpr (HILO) {
          __half* dl = reinterpret_cast<__half*>(&sm_xl.data[t >> 3][c8_lane][t & 7]) + e0_lane;
          dl[0] = dl[1] = dl[2] = dl[3] = __float2half_rn(0.f);
        }
      }
    }
    __syncthreads();

    if (wr0 < a.M) {
      uint8_t blk_loc[BB];
      const uint8_t* gsrc = wrow + static_cast<int64_t>(b) * BB;
#pragma unroll
      for (int i = 0; i < BB; i += 2)
        *reinterpret_cast<uint16_t*>(blk_loc + i) = __ldg(reinterpret_cast<const uint16_t*>(gsrc + i));
      const float d = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk_loc));
      const float sv = rv ? (d * 16.0f) : 0.f;
      const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);

      PfAcc sub_acc[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) pf_acc_zero(sub_acc[nb]);

#pragma unroll
      for (int q_sl = 0; q_sl < 4; ++q_sl) {
        uint32_t mw[8];
        quant::vtq::decode_slice_canonical<VTYPE>(blk_loc + 2, q_sl, mw);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        quant::vtq::bytes4_to_half2x2_0x6000(mw[0], a0, a1);
        quant::vtq::bytes4_to_half2x2_0x6000(mw[1], a2, a3);
        quant::vtq::bytes4_to_half2x2_0x6000(mw[2], a4, a5);
        quant::vtq::bytes4_to_half2x2_0x6000(mw[3], a6, a7);
        PfA8 p0, p1;
        pf_prep_a8(p0, a0, a1, a2, a3);
        pf_prep_a8(p1, a4, a5, a6, a7);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          pf_mma4_acc(sub_acc[nb], p0, p1, sm_xh[nb][2 * q_sl][j], sm_xh[nb][2 * q_sl + 1][j]);
          if constexpr (HILO)
            pf_mma4_acc(sub_acc[nb], p0, p1, sm_xl.data[nb][2 * q_sl][j], sm_xl.data[nb][2 * q_sl + 1][j]);
        }
        quant::vtq::bytes4_to_half2x2_0x6000(mw[4], a0, a1);
        quant::vtq::bytes4_to_half2x2_0x6000(mw[5], a2, a3);
        quant::vtq::bytes4_to_half2x2_0x6000(mw[6], a4, a5);
        quant::vtq::bytes4_to_half2x2_0x6000(mw[7], a6, a7);
        pf_prep_a8(p0, a0, a1, a2, a3);
        pf_prep_a8(p1, a4, a5, a6, a7);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          pf_mma4_acc(sub_acc[nb], p0, p1, sm_xh[nb][8 + 2 * q_sl][j], sm_xh[nb][8 + 2 * q_sl + 1][j]);
          if constexpr (HILO)
            pf_mma4_acc(sub_acc[nb], p0, p1, sm_xl.data[nb][8 + 2 * q_sl][j], sm_xl.data[nb][8 + 2 * q_sl + 1][j]);
        }
      }
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        float sub[8];
        pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
      }
    }
    __syncthreads();
  }

  if (wr0 >= a.M) return;
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

// Universal runtime-dequant prefill GEMM (both dense and routed expert tiles):
// Each thread in the 128-thread CTA owns one weight row of the 128-row block (r = blockIdx.x * kPfRows + tid),
// decodes its 32 weights per input group g via deq32_rt(type, ...), and accumulates against the tile's
// up to kPfTok (32) prepared token rows staged in shared memory. Fixed group order (0 .. K/32 - 1): batch/tile invariant.
[[maybe_unused]] static __global__ void __launch_bounds__(kPfThreads) pf_gemm_deq_rt_kernel(int type, const PfGemmArgs a) {
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_w[kPfTok], s_s[kPfTok];
  __shared__ float s_xv[kPfTok][33];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ntok;
  const uint8_t* mat;
  if (a.tiles) {
    if (static_cast<int>(blockIdx.y) >= *a.n_tiles) return;
    const PfTile tl = a.tiles[blockIdx.y];
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    mat = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < kPfTok) {
      if (tid < ntok) {
        const int pos = tl.first + tid, cell = a.order[pos];
        s_x[tid] = a.pos_x ? pos : cell / a.x_div;
        s_o[tid] = a.pos_o ? pos : cell / a.o_div;
        s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      } else {
        s_x[tid] = -1, s_o[tid] = -1, s_w[tid] = 0.f;
      }
    }
  } else {
    const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
    ntok = min(kPfTok, a.n_tok - t0);
    mat = a.w;
    if (tid < kPfTok) {
      const int xr = tid < ntok ? t0 + tid : -1;
      s_x[tid] = xr, s_o[tid] = xr, s_w[tid] = 1.f;
    }
  }
  const bool use_raw = a.raw_x && (!a.xh || type == T_F32);
  if (tid < kPfTok) s_s[tid] = s_x[tid] >= 0 ? (use_raw ? 1.f : a.xs[s_x[tid]]) : 0.f;
  __syncthreads();
  const int row = static_cast<int>(blockIdx.x) * kPfRows + tid;
  const bool rv = row < a.M;
  if (ntok <= 0) return;
  float acc[kPfTok];
#pragma unroll
  for (int s = 0; s < kPfTok; ++s) acc[s] = 0.f;
  const int G = a.K / 32;
  const uint8_t* wrow = rv ? (mat + static_cast<int64_t>(row) * a.row_bytes) : nullptr;
  for (int g = 0; g < G; ++g) {
    for (int slot = warp; slot < ntok; slot += kPfWarps) {
      const int xr = s_x[slot];
      float xv = 0.f;
      if (xr >= 0) {
        if (use_raw) {
          xv = a.raw_x[static_cast<int64_t>(xr) * a.raw_ldx + 32 * g + lane];
        } else {
          const int64_t at = 8 * static_cast<int64_t>(pf_x4(xr, a.K)) + (lane & 7) + 64 * (4 * g + (lane >> 3));
          xv = __half2float(a.xh[at]);
          if (a.hilo && a.xl) xv += __half2float(a.xl[at]);
        }
      }
      s_xv[slot][lane] = xv;
    }
    __syncthreads();
    if (rv) {
      float wv[32];
      deq32_rt(type, wrow, g, wv);
      for (int slot = 0; slot < ntok; ++slot) {
        float sub = 0.f;
#pragma unroll
        for (int k = 0; k < 32; ++k) sub = fmaf(wv[k], s_xv[slot][k], sub);
        acc[slot] += sub;
      }
    }
    __syncthreads();
  }
  if (!rv) return;
  for (int slot = 0; slot < ntok; ++slot) {
    const int orow = s_o[slot];
    if (orow < 0) continue;
    const float v = acc[slot] * s_s[slot];
    if (a.mode == PF_OUT_STORE) {
      a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
    } else {
      const float t = v * s_w[slot];
      if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
      const long long f = __float2ll_rn(t * 68719476736.f);
      atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
    }
  }
}

}  // namespace vx::kern
