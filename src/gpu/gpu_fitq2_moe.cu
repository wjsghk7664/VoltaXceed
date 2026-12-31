#include "gpu/gpu_fitq2_moe.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#include "gpu/arch_policy.cuh"
#include "offload/cpu_fitq2_moe.h"
#if defined(CX_ARCH_PACK_HOPPER)
#include "arch/hopper/hopper_kernels.h"
#endif

namespace vx::fitq2::gpu {

namespace {

// ---- Per-device hardware properties (multi-GPU safe, zero single-GPU mutable static) ----

struct Fitq2DevProps {
  int cc = 70;
  int sm_count = 28;
};

Fitq2DevProps get_fitq2_dev_props() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return {70, 28};
  }
  static std::atomic<int> s_cc[64]{};
  static std::atomic<int> s_sm[64]{};
  int cc = s_cc[dev].load(std::memory_order_acquire);
  int sm = s_sm[dev].load(std::memory_order_acquire);
  if (cc == 0 || sm == 0) {
    int maj = 7, minr = 0, sms = 28;
    bool attr_err = false;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) {
      maj = 7; attr_err = true;
    }
    if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || minr < 0) {
      minr = 0; attr_err = true;
    }
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
      sms = 28; attr_err = true;
    }
    if (attr_err) (void)cudaGetLastError();
    cc = maj * 10 + minr;
    sm = sms;
    s_cc[dev].store(cc, std::memory_order_release);
    s_sm[dev].store(sm, std::memory_order_release);
  }
  return {cc, sm};
}

// Compile-time cubin/PTX presence probe for Volta sm_70 HMMA.884 (0 launches, CUDA-Graph safe).
__global__ void k_probe_fitq2_sm70_hmma(int* out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  __shared__ int s_sm70_marker[4];
  const unsigned idx = threadIdx.x & 3u;
  s_sm70_marker[idx] = out ? out[idx] : 1;
  __syncthreads();
  if (out) *out = s_sm70_marker[(idx + 1u) & 3u];
#else
  if (out) *out = 0;
#endif
}

bool fitq2_hmma_sm70_available() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64]{};  // 0=unprobed, 1=no, 2=yes
  const int st = s_ok[dev].load(std::memory_order_acquire);
  if (st != 0) return st == 2;
  const Fitq2DevProps dp = get_fitq2_dev_props();
  if (dp.cc != 70) {
    s_ok[dev].store(1, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes attr{};
  const bool ok =
      (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(k_probe_fitq2_sm70_hmma)) == cudaSuccess) &&
      (attr.sharedSizeBytes >= sizeof(int) * 4);
  if (!ok) (void)cudaGetLastError();
  s_ok[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}

// ---- Device math helpers (0 B local memory / spill safe) ----

__device__ __forceinline__ int dp4a_u8_s8(uint32_t u_q, uint32_t s_a, int acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int out;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u_q), "r"(s_a), "r"(acc));
  return out;
#else
  int s = acc;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = static_cast<int>((u_q >> (8 * i)) & 0xFFu);
    const int a = static_cast<int>(static_cast<int8_t>((s_a >> (8 * i)) & 0xFFu));
    s += q * a;
  }
  return s;
#endif
}

__device__ __forceinline__ float d_silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_apply_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(u, limit));
  }
  return d_silu(g) * u;
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float d_f16_to_f32(uint16_t bits) {
  __half h;
  memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

__device__ __forceinline__ float d_warp_max_f32(float v) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
  }
  return v;
}

__device__ __forceinline__ int32_t d_warp_sum_i32(int32_t v) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float d_warp_sum_f32(float v) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

// Fast branchless coarse window extractor on full 256-value tiles in SMEM (B == 32 * w_c for all 15 codes).
template <Fitq2Code CODE>
__device__ __forceinline__ uint32_t d_extract_st_full256(const uint32_t* sm, int t) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int ns = 256 / spec.V;
  constexpr int w_c = ring_word_counts(ns, spec).w_c;
  constexpr int B = ns * spec.kS_c;
  static_assert(B == 32 * w_c, "FITQ 2.0 full tile must satisfy B == 32 * w_c");
  // For t in [0..ns-1]: (t+1)*kS_c - L is in [-26 .. B-24], so one conditional +B replaces % B!
  int s0 = (t + 1) * spec.kS_c - spec.L;
  if (s0 < 0) s0 += B;
  const int j = s0 >> 5;
  const int off = s0 & 31;
  const uint32_t hi = sm[j];
  const uint32_t lo = sm[(j + 1 == w_c) ? 0 : (j + 1)];
  uint32_t st = __funnelshift_l(lo, hi, static_cast<uint32_t>(off));
  if constexpr (spec.L == 24) {
    st >>= 8;
  }
  return st;
}

// Decodes the 2 unsigned 4-byte quads (`q0` = cols 8*half+0..3, `q1` = cols 8*half+4..7)
// for output row `r_in in [0..15]` and `half in {0, 1}` of one 16x16 tile in SMEM.
__device__ __forceinline__ uint32_t d_fitq2_k0(int ph) {
  const uint32_t lo = (ph & 1) ? 0x56A38BFBu : 0xA4B0A0D3u;
  const uint32_t hi = (ph & 1) ? 0xED744423u : 0x67BC822Du;
  return (ph & 2) ? hi : lo;
}

__device__ __forceinline__ uint32_t d_fitq2_k1(int ph) {
  const uint32_t lo = (ph & 1) ? 0xE0A3BAE7u : 0xCA260199u;
  const uint32_t hi = (ph & 1) ? 0x6764AA37u : 0x30541CA5u;
  return (ph & 2) ? hi : lo;
}

template <Fitq2Code CODE>
__device__ __forceinline__ uint32_t d_decode_step4(const uint32_t* sm, const uint32_t* wf, int t) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int f_bits = spec.f_bits;
  const uint32_t st = d_extract_st_full256<CODE>(sm, t);
  const int ph = t & 3;
  const uint32_t A = st * d_fitq2_k0(ph);
  uint32_t cw = 0u;
  if constexpr (spec.family == Fitq2Family::Q2) {
    cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
  } else if constexpr (spec.family == Fitq2Family::Q3) {
    const uint32_t Bw = st * d_fitq2_k1(ph);
    cw = ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
  } else {  // Q4
    const uint32_t Bw = st * d_fitq2_k1(ph);
    cw = ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) +
         ((Bw & 0x0F0F0F0Fu) + ((Bw >> 4) & 0x0F0F0F0Fu));
  }
  if constexpr (f_bits == 1) {
    // fq3: sc=1, delta=8 -> zero IMUL!
    const uint32_t fw = (wf[t >> 3] >> (t & 7)) & 0x01010101u;
    return cw + (fw << 3);
  } else if constexpr (f_bits == 2) {
    // fq3p5, fq4, fq4p5: sc=1, delta=4 -> zero IMUL!
    const uint32_t fw = (wf[t >> 2] >> ((t & 3) << 1)) & 0x03030303u;
    return cw + (fw << 2);
  } else if constexpr (f_bits == 4) {
    // fq5p5, fq6: sc=3, delta=4
    const uint32_t fw = (wf[t >> 1] >> ((t & 1) << 2)) & 0x0F0F0F0Fu;
    return cw * 3u + (fw << 2);
  } else if constexpr (f_bits > 0) {
    const uint32_t fw = extract_fine_word(wf, t, f_bits);
    return static_cast<uint32_t>(spec.sc) * cw + static_cast<uint32_t>(spec.delta) * fw;
  } else {
    return cw;
  }
}

template <Fitq2Code CODE>
__device__ __forceinline__ void d_decode_lane_2quads(
    const uint32_t* sm, int r_in, int half, uint32_t& q0, uint32_t& q1) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int V = spec.V;
  constexpr int ns = 256 / V;
  constexpr int w_c = ring_word_counts(ns, spec).w_c;

  if constexpr (V == 16) {
    const int step = r_in;
    const uint32_t st = d_extract_st_full256<CODE>(sm, step);
    const uint32_t A = st * d_fitq2_k0(step & 3);
    uint32_t S = A;
    if constexpr (spec.family == Fitq2Family::V16_TERN) {
      S = A - ((A >> 1) & 0x55555555u);
    }
    const int shift = half << 2;  // 0 or 4
    q0 = (S >> shift) & 0x03030303u;
    q1 = (S >> (shift + 2)) & 0x03030303u;
  } else if constexpr (V == 8) {
    const int step = (r_in << 1) + half;
    const uint32_t st = d_extract_st_full256<CODE>(sm, step);
    const int ph = step & 3;
    const uint32_t A = st * d_fitq2_k0(ph);
    if constexpr (spec.family == Fitq2Family::U4_V8) {
      q0 = A & 0x0F0F0F0Fu;
      q1 = (A >> 4) & 0x0F0F0F0Fu;
    } else {  // Q2 (zero IMUL!)
      const uint32_t Bw = st * d_fitq2_k1(ph);
      q0 = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
      q1 = (Bw & 0x0F0F0F0Fu) + ((Bw >> 4) & 0x0F0F0F0Fu);
    }
  } else {  // V == 4
    const int t0 = (r_in << 2) + (half << 1);
    const uint32_t* wf = sm + w_c;
    q0 = d_decode_step4<CODE>(sm, wf, t0);
    q1 = d_decode_step4<CODE>(sm, wf, t0 + 1);
  }
}

// Coalesced 16-byte (`uint4` when W%4==0) or 8-byte (`uint2`) load of one full 16x16 FITQ 2.0 tile into SMEM.
template <Fitq2Code CODE>
__device__ __forceinline__ void d_load_tile_smem(const uint32_t* tile_ptr, uint32_t* sm, int lane) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  if constexpr ((spec.W & 3) == 0) {
    constexpr int W4 = spec.W >> 2;
    if ((reinterpret_cast<uintptr_t>(tile_ptr) & 15u) == 0u) {
      if (lane < W4) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(tile_ptr) + lane);
        sm[4 * lane + 0] = v.x;
        sm[4 * lane + 1] = v.y;
        sm[4 * lane + 2] = v.z;
        sm[4 * lane + 3] = v.w;
      }
      __syncwarp();
      return;
    }
  }
  constexpr int W2 = spec.W >> 1;
  static_assert((spec.W & 1) == 0 && W2 <= 32, "W must be even and <= 64");
  if (lane < W2) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(tile_ptr) + lane);
    sm[2 * lane + 0] = v.x;
    sm[2 * lane + 1] = v.y;
  }
  __syncwarp();
}

// Register-prefetched 8-byte (`uint2`) tile staging for 2-stage double-buffered SMEM pipelines (all 15 codes, 0 WAR stalls).
template <Fitq2Code CODE>
__device__ __forceinline__ uint2 d_prefetch_tile_u2(const uint32_t* tile_ptr, int lane) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W2 = spec.W >> 1;
  static_assert((spec.W & 1) == 0 && W2 <= 32, "W must be even and <= 64");
  if (lane < W2) {
    return __ldg(reinterpret_cast<const uint2*>(tile_ptr) + lane);
  }
  return make_uint2(0u, 0u);
}

template <Fitq2Code CODE>
__device__ __forceinline__ void d_store_tile_u2(uint32_t* sm, uint2 v, int lane) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W2 = spec.W >> 1;
  if (lane < W2) {
    sm[2 * lane + 0] = v.x;
    sm[2 * lane + 1] = v.y;
  }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void d_cp_async_ca_8(void* smem_ptr, const void* glob_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void d_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void d_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void d_cp_async_wait0() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

// Stages two consecutive 16x16 FITQ 2.0 tiles (`tile0` -> `sm[0..W-1]`, `tile1` -> `sm[W..2*W-1]`)
// using hardware cp.async.ca.8 on sm_80+ (single 32-lane wave when W <= 32!) or coalesced uint2 __ldg on sm_75.
template <Fitq2Code CODE>
__device__ __forceinline__ void d_stage_tile2_smem(
    const uint32_t* tile0, const uint32_t* tile1, uint32_t* sm, int lane) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int W2 = W >> 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (W2 <= 16) {
    if (lane < W2) {
      d_cp_async_ca_8(sm + 2 * lane, tile0 + 2 * lane);
    } else if (lane < 2 * W2) {
      const int j = lane - W2;
      d_cp_async_ca_8(sm + W + 2 * j, tile1 + 2 * j);
    }
  } else {
    if (lane < W2) {
      d_cp_async_ca_8(sm + 2 * lane, tile0 + 2 * lane);
      d_cp_async_ca_8(sm + W + 2 * lane, tile1 + 2 * lane);
    }
  }
#else
  if constexpr (W2 <= 16) {
    if (lane < W2) {
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(tile0) + lane);
      sm[2 * lane + 0] = v.x;
      sm[2 * lane + 1] = v.y;
    } else if (lane < 2 * W2) {
      const int j = lane - W2;
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(tile1) + j);
      sm[W + 2 * j + 0] = v.x;
      sm[W + 2 * j + 1] = v.y;
    }
  } else {
    if (lane < W2) {
      const uint2 v0 = __ldg(reinterpret_cast<const uint2*>(tile0) + lane);
      sm[2 * lane + 0] = v0.x;
      sm[2 * lane + 1] = v0.y;
      const uint2 v1 = __ldg(reinterpret_cast<const uint2*>(tile1) + lane);
      sm[W + 2 * lane + 0] = v1.x;
      sm[W + 2 * lane + 1] = v1.y;
    }
  }
#endif
}

// Decodes one 16x16 FITQ 2.0 tile directly into mma.m16n8k32 A-fragment registers (a0 = row g, a1 = row g+8, quad t).
// For V==4 codes (10/15 codes including fq2..fq6): ZERO warp shuffles; lane maps directly to step `lane` & `lane+32`.
// For q_max > 127 codes (fq5/fq5p5/fq6): XOR 0x80808080u lowers u8 -> signed s8(q - 128) cleanly for exact IMMA.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
template <Fitq2Code CODE>
__device__ __forceinline__ void d_decode_tile_mma_a(
    const uint32_t* sm, int lane, int32_t& a0, int32_t& a1) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int V = spec.V;
  constexpr int ns = 256 / V;
  constexpr int w_c = ring_word_counts(ns, spec).w_c;

  uint32_t u0, u1;
  if constexpr (V == 4) {
    const uint32_t* wf = sm + w_c;
    u0 = d_decode_step4<CODE>(sm, wf, lane);
    u1 = d_decode_step4<CODE>(sm, wf, lane + 32);
  } else {
    uint32_t q0, q1;
    d_decode_lane_2quads<CODE>(sm, lane & 15, lane >> 4, q0, q1);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int src0 = ((t >> 1) << 4) | g;
    const int src1 = src0 | 8;
    const uint32_t s0_q0 = __shfl_sync(0xffffffffu, q0, src0);
    const uint32_t s0_q1 = __shfl_sync(0xffffffffu, q1, src0);
    const uint32_t s1_q0 = __shfl_sync(0xffffffffu, q0, src1);
    const uint32_t s1_q1 = __shfl_sync(0xffffffffu, q1, src1);
    u0 = (t & 1) ? s0_q1 : s0_q0;
    u1 = (t & 1) ? s1_q1 : s1_q0;
  }
  if constexpr (spec.q_max > 127) {
    u0 ^= 0x80808080u;
    u1 ^= 0x80808080u;
  }
  a0 = static_cast<int32_t>(u0);
  a1 = static_cast<int32_t>(u1);
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void d_u8x4_to_h2x2_sub(
    uint32_t w, uint32_t sub_h2, uint32_t& h01, uint32_t& h23) {
  const uint32_t p01 = __byte_perm(w, 0x64u, 0x4140u);
  const uint32_t p23 = __byte_perm(w, 0x64u, 0x4342u);
  const __half2 r01 = __hsub2(*reinterpret_cast<const __half2*>(&p01),
                              *reinterpret_cast<const __half2*>(&sub_h2));
  const __half2 r23 = __hsub2(*reinterpret_cast<const __half2*>(&p23),
                              *reinterpret_cast<const __half2*>(&sub_h2));
  h01 = *reinterpret_cast<const uint32_t*>(&r01);
  h23 = *reinterpret_cast<const uint32_t*>(&r23);
}

__device__ __forceinline__ void d_hmma_m8n8k4_f32(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ int d_quant_a8_one(float v, float s_inv) {
  float r = rintf(__fmul_rn(v, s_inv));
  r = fminf(127.0f, fmaxf(-127.0f, r));
  return static_cast<int>(r);
}

__device__ __forceinline__ uint32_t d_pack_s8x4(int q0, int q1, int q2, int q3) {
  return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

// Warp-in-register 128-point normalized Sylvester FWHT (4 contiguous elements per lane, 0 SMEM).
__device__ __forceinline__ void d_fwht128_warp_in_reg(
    float& v0, float& v1, float& v2, float& v3, int lane) {
  const float a0 = v0 + v1;
  const float a1 = v0 - v1;
  const float a2 = v2 + v3;
  const float a3 = v2 - v3;
  v0 = a0 + a2;
  v2 = a0 - a2;
  v1 = a1 + a3;
  v3 = a1 - a3;

  #pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
    const float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
    const float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
    const float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
    const bool hi = (lane & mask) != 0;
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  const float inv_sqrt = rsqrtf(128.0f);
  v0 *= inv_sqrt;
  v1 *= inv_sqrt;
  v2 *= inv_sqrt;
  v3 *= inv_sqrt;
}

__device__ __forceinline__ void d_quant128_warp_in_reg(
    float v0, float v1, float v2, float v3, int lane,
    int8_t* ar, float* sc_dst, int32_t* sa_dst) {
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  amax = d_warp_max_f32(amax);
  amax = fmaxf(amax, 1e-8f);
  const float s_inv = 127.0f / amax;
  const float sc = amax / 127.0f;
  const int q0 = d_quant_a8_one(v0, s_inv);
  const int q1 = d_quant_a8_one(v1, s_inv);
  const int q2 = d_quant_a8_one(v2, s_inv);
  const int q3 = d_quant_a8_one(v3, s_inv);
  if ((reinterpret_cast<uintptr_t>(ar) & 3u) == 0u) {
    reinterpret_cast<uint32_t*>(ar)[lane] = d_pack_s8x4(q0, q1, q2, q3);
  } else {
    const int off = lane << 2;
    ar[off + 0] = static_cast<int8_t>(q0);
    ar[off + 1] = static_cast<int8_t>(q1);
    ar[off + 2] = static_cast<int8_t>(q2);
    ar[off + 3] = static_cast<int8_t>(q3);
  }
  const int32_t bsum = d_warp_sum_i32(q0 + q1 + q2 + q3);
  if (lane == 0) {
    *sc_dst = sc;
    *sa_dst = bsum;
  }
}

// ---- FWHT & Block-128 Dynamic A8 Kernels ----

__device__ __forceinline__ void d_fwht_smem_inplace(float* sm, int rot) {
  const int half_rot = rot >> 1;
  for (int h = 1, shift = 0; h < rot; h <<= 1, ++shift) {
    for (int idx = threadIdx.x; idx < half_rot; idx += blockDim.x) {
      const int grp = idx >> shift;
      const int j = idx & (h - 1);
      const int i0 = (grp << (shift + 1)) + j;
      const int i1 = i0 + h;
      const float a = sm[i0];
      const float b = sm[i1];
      sm[i0] = a + b;
      sm[i1] = a - b;
    }
    __syncthreads();
  }
}

template <typename InT>
__global__ __launch_bounds__(256, 2) void k_fitq2_rot_in(
    const InT* __restrict__ x, int M, int K,
    const uint32_t* __restrict__ sig_in, int rot_in,
    float* __restrict__ out) {
  extern __shared__ float sm[];
  const int n_blks = K / rot_in;
  const int blk_idx = blockIdx.x;
  const int row = blockIdx.y;
  if (row >= M || blk_idx >= n_blks) return;
  const int col0 = blk_idx * rot_in;
  const InT* x_row = x + static_cast<size_t>(row) * K + col0;
  float* o_row = out + static_cast<size_t>(row) * K + col0;

  for (int i = threadIdx.x; i < rot_in; i += blockDim.x) {
    float v;
    if constexpr (std::is_same_v<InT, __half>) {
      v = __half2float(x_row[i]);
    } else {
      v = x_row[i];
    }
    if (sig_in != nullptr) {
      const int c = col0 + i;
      if ((sig_in[c >> 5] >> (c & 31)) & 1u) v = -v;
    }
    sm[i] = v;
  }
  __syncthreads();

  d_fwht_smem_inplace(sm, rot_in);

  const float inv_sqrt = rsqrtf(static_cast<float>(rot_in));
  for (int i = threadIdx.x; i < rot_in; i += blockDim.x) {
    o_row[i] = sm[i] * inv_sqrt;
  }
}

__global__ __launch_bounds__(256, 2) void k_fitq2_inv_rot_out(
    const float* __restrict__ y_in, int M, int N,
    const uint32_t* __restrict__ sig_out, int rot_out,
    float* __restrict__ y_out, int add_to_y) {
  extern __shared__ float sm[];
  const int n_blks = N / rot_out;
  const int blk_idx = blockIdx.x;
  const int row = blockIdx.y;
  if (row >= M || blk_idx >= n_blks) return;
  const int col0 = blk_idx * rot_out;
  const float* src = y_in + static_cast<size_t>(row) * N + col0;
  float* dst = y_out + static_cast<size_t>(row) * N + col0;

  for (int i = threadIdx.x; i < rot_out; i += blockDim.x) {
    sm[i] = src[i];
  }
  __syncthreads();

  d_fwht_smem_inplace(sm, rot_out);

  const float inv_sqrt = rsqrtf(static_cast<float>(rot_out));
  for (int i = threadIdx.x; i < rot_out; i += blockDim.x) {
    float v = sm[i] * inv_sqrt;
    if (sig_out != nullptr) {
      const int c = col0 + i;
      if ((sig_out[c >> 5] >> (c & 31)) & 1u) v = -v;
    }
    if (add_to_y) dst[i] += v;
    else dst[i] = v;
  }
}

__global__ __launch_bounds__(256, 2) void k_fitq2_cast_f16_to_f32(
    const __half* __restrict__ x, float* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __half2float(x[i]);
}

// 1 warp per (row, a8_block); 4 warps per CTA (blockDim = 128).
__global__ __launch_bounds__(128, 4) void k_fitq2_quantize_a8(
    const float* __restrict__ x, int M, int K, int b_a8,
    int8_t* __restrict__ a_out, float* __restrict__ scale_out, int32_t* __restrict__ sum_a_out) {
  const int n_blocks = K / b_a8;
  const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_warps = M * n_blocks;
  if (warp_global >= total_warps) return;

  const int row = warp_global / n_blocks;
  const int bi = warp_global - row * n_blocks;
  const int c0 = bi * b_a8;
  const float* xr = x + static_cast<size_t>(row) * K + c0;
  int8_t* ar = a_out + static_cast<size_t>(row) * K + c0;

  float amax = 0.0f;
  for (int i = lane; i < b_a8; i += 32) {
    amax = fmaxf(amax, fabsf(xr[i]));
  }
  amax = d_warp_max_f32(amax);
  amax = fmaxf(amax, 1e-8f);
  const float s_inv = 127.0f / amax;
  const float sc = amax / 127.0f;

  int32_t local_sum = 0;
  for (int i = lane; i < b_a8; i += 32) {
    float r = rintf(__fmul_rn(xr[i], s_inv));
    r = fminf(127.0f, fmaxf(-127.0f, r));
    const int8_t q = static_cast<int8_t>(static_cast<int>(r));
    ar[i] = q;
    local_sum += static_cast<int32_t>(q);
  }
  const int32_t bsum = d_warp_sum_i32(local_sum);
  if (lane == 0) {
    scale_out[warp_global] = sc;
    sum_a_out[warp_global] = bsum;
  }
}

// 1-launch warp-in-register fused FWHT-128 + Block-128 A8 quantization (0 SMEM, 0 global d_rot_tmp round-trip).
// 1 warp per (row, 128-elem block); 4 warps per CTA (blockDim = 128).
template <typename InT>
__global__ __launch_bounds__(128, 4) void k_fitq2_rot128_quant_a8(
    const InT* __restrict__ x, int M, int K,
    const uint32_t* __restrict__ sig_in,
    int8_t* __restrict__ a_out, float* __restrict__ scale_out, int32_t* __restrict__ sum_a_out) {
  const int n_blocks = K >> 7;
  const int warp_global = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total_warps = M * n_blocks;
  if (warp_global >= total_warps) return;

  const int row = warp_global / n_blocks;
  const int bi = warp_global - row * n_blocks;
  const int c0 = bi << 7;
  const InT* xr = x + static_cast<size_t>(row) * K + c0;
  int8_t* ar = a_out + static_cast<size_t>(row) * K + c0;

  float v0, v1, v2, v3;
  if constexpr (std::is_same_v<InT, __half>) {
    if ((reinterpret_cast<uintptr_t>(xr) & 7u) == 0u) {
      const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(xr) + lane);
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
      v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
    } else {
      const int off = lane << 2;
      v0 = __half2float(__ldg(xr + off + 0));
      v1 = __half2float(__ldg(xr + off + 1));
      v2 = __half2float(__ldg(xr + off + 2));
      v3 = __half2float(__ldg(xr + off + 3));
    }
  } else {
    if ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) {
      const float4 fv = __ldg(reinterpret_cast<const float4*>(xr) + lane);
      v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    } else {
      const int off = lane << 2;
      v0 = __ldg(xr + off + 0);
      v1 = __ldg(xr + off + 1);
      v2 = __ldg(xr + off + 2);
      v3 = __ldg(xr + off + 3);
    }
  }

  if (sig_in != nullptr) {
    const uint32_t sw = __ldg(&sig_in[(c0 >> 5) + (lane >> 3)]);
    const int b0 = (lane & 7) << 2;
    if ((sw >> (b0 + 0)) & 1u) v0 = -v0;
    if ((sw >> (b0 + 1)) & 1u) v1 = -v1;
    if ((sw >> (b0 + 2)) & 1u) v2 = -v2;
    if ((sw >> (b0 + 3)) & 1u) v3 = -v3;
  }

  d_fwht128_warp_in_reg(v0, v1, v2, v3, lane);
  d_quant128_warp_in_reg(v0, v1, v2, v3, lane, ar, &scale_out[warp_global], &sum_a_out[warp_global]);
}

// ---- Dense Packed A8 Kernels (ALL 15 codes, input_major [K/16, N/16, W]) ----

template <Fitq2Code CODE, int R_TILE>
__global__ __launch_bounds__(128, 2) void k_fitq2_packed_a8(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, float unit, int add_to_y) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int32_t c2 = static_cast<int32_t>(spec.c256) / 128;

  __shared__ uint32_t sm_tiles[4][2][W];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_n = N >> 4;
  const int nt = blockIdx.x * 4 + warp_id;
  if (nt >= tr_n) return;

  const int m0 = blockIdx.y * R_TILE;
  if (m0 >= M) return;
  const int r_in = lane & 15;
  const int half = lane >> 4;
  const int n_blocks = K / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  const int total_kt = K >> 4;
  const size_t kt_stride = static_cast<size_t>(tr_n) * static_cast<size_t>(W);
  const uint32_t* w_ptr = streams + static_cast<size_t>(nt) * static_cast<size_t>(W);

  float f_acc[R_TILE];
  int blk_acc[R_TILE];
  #pragma unroll
  for (int r = 0; r < R_TILE; ++r) {
    f_acc[r] = 0.0f;
    blk_acc[r] = 0;
  }

  // Prologue: load tile 0 into stage 0.
  int cur = 0;
  d_store_tile_u2<CODE>(sm_tiles[warp_id][0], d_prefetch_tile_u2<CODE>(w_ptr, lane), lane);
  __syncwarp();

  int bi = 0;
  int t_off = 0;
  for (int kt = 0; kt < total_kt; ++kt) {
    // Overlap DRAM fetch of kt+1 with decode + dp4a of kt.
    uint2 pref = make_uint2(0u, 0u);
    if (kt + 1 < total_kt) {
      pref = d_prefetch_tile_u2<CODE>(w_ptr + static_cast<size_t>(kt + 1) * kt_stride, lane);
    }

    uint32_t q0, q1;
    d_decode_lane_2quads<CODE>(sm_tiles[warp_id][cur], r_in, half, q0, q1);

    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) {
      const int tok = m0 + r;
      if (tok < M) {
        const int8_t* ap = a8 + static_cast<size_t>(tok) * K + (kt << 4);
        const uint2 a2 = __ldg(reinterpret_cast<const uint2*>(ap) + half);
        blk_acc[r] = dp4a_u8_s8(q0, a2.x, blk_acc[r]);
        blk_acc[r] = dp4a_u8_s8(q1, a2.y, blk_acc[r]);
      }
    }

    ++t_off;
    if (t_off == tiles_per_blk) {
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        const int tok = m0 + r;
        if (tok < M) {
          const int sum_dot = blk_acc[r] + __shfl_xor_sync(0xffffffffu, blk_acc[r], 16);
          const size_t b_idx = static_cast<size_t>(tok) * n_blocks + bi;
          const int32_t centered2 = 2 * sum_dot - c2 * __ldg(&sum_a[b_idx]);
          f_acc[r] += static_cast<float>(centered2) * 0.5f * __ldg(&x_scale[b_idx]);
        }
        blk_acc[r] = 0;
      }
      t_off = 0;
      ++bi;
    }

    if (kt + 1 < total_kt) {
      const int nxt = cur ^ 1;
      d_store_tile_u2<CODE>(sm_tiles[warp_id][nxt], pref, lane);
      __syncwarp();
      cur = nxt;
    }
  }

  if (half == 0) {
    const int row = (nt << 4) + r_in;
    const float sc = __ldg(&s_row[row]) * unit;
    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) {
      const int tok = m0 + r;
      if (tok < M) {
        const float val = f_acc[r] * sc;
        float* dst = y_out + static_cast<size_t>(tok) * N + row;
        if (add_to_y) *dst += val;
        else *dst = val;
      }
    }
  }
}

// Small-N warp-Split-K decode kernel (M == 1): 4 warps cooperate on 1 n_tile -> 4x CTAs, zero atomics,
// 2-stage register-prefetched double-buffered SMEM pipeline (0 exposed DRAM stall, 1 __syncwarp per tile).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_packed_a8_smalln(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int N, int K, int b_a8, float unit, int add_to_y) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int32_t c2 = static_cast<int32_t>(spec.c256) / 128;

  __shared__ uint32_t sm_tiles[4][2][W];
  __shared__ float sm_red[4][16];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_n = N >> 4;
  const int nt = blockIdx.x;
  if (nt >= tr_n) return;

  const int r_in = lane & 15;
  const int half = lane >> 4;
  const int n_blocks = K / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  const size_t kt_stride = static_cast<size_t>(tr_n) * static_cast<size_t>(W);
  const uint32_t* w_ptr = streams + static_cast<size_t>(nt) * static_cast<size_t>(W);

  float f_acc = 0.0f;
  if (warp_id < n_blocks) {
    int cur = 0;
    const int kt_first = warp_id * tiles_per_blk;
    d_store_tile_u2<CODE>(sm_tiles[warp_id][0], d_prefetch_tile_u2<CODE>(w_ptr + static_cast<size_t>(kt_first) * kt_stride, lane), lane);
    __syncwarp();

    for (int bi = warp_id; bi < n_blocks; bi += 4) {
      int blk_acc = 0;
      const int kt0 = bi * tiles_per_blk;
      for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
        const int kt = kt0 + t_off;
        int next_kt = -1;
        if (t_off + 1 < tiles_per_blk) {
          next_kt = kt + 1;
        } else if (bi + 4 < n_blocks) {
          next_kt = (bi + 4) * tiles_per_blk;
        }
        uint2 pref = make_uint2(0u, 0u);
        if (next_kt >= 0) {
          pref = d_prefetch_tile_u2<CODE>(w_ptr + static_cast<size_t>(next_kt) * kt_stride, lane);
        }

        uint32_t q0, q1;
        d_decode_lane_2quads<CODE>(sm_tiles[warp_id][cur], r_in, half, q0, q1);
        const uint2 a2 = __ldg(reinterpret_cast<const uint2*>(a8 + (kt << 4)) + half);
        blk_acc = dp4a_u8_s8(q0, a2.x, blk_acc);
        blk_acc = dp4a_u8_s8(q1, a2.y, blk_acc);

        if (next_kt >= 0) {
          const int nxt = cur ^ 1;
          d_store_tile_u2<CODE>(sm_tiles[warp_id][nxt], pref, lane);
          __syncwarp();
          cur = nxt;
        }
      }
      const int sum_dot = blk_acc + __shfl_xor_sync(0xffffffffu, blk_acc, 16);
      const int32_t centered2 = 2 * sum_dot - c2 * __ldg(&sum_a[bi]);
      f_acc += static_cast<float>(centered2) * 0.5f * __ldg(&x_scale[bi]);
    }
  }

  if (half == 0) {
    sm_red[warp_id][r_in] = f_acc;
  }
  __syncthreads();

  if (warp_id == 0 && half == 0) {
    const float tot = sm_red[0][r_in] + sm_red[1][r_in] + sm_red[2][r_in] + sm_red[3][r_in];
    const int row = (nt << 4) + r_in;
    const float val = tot * (__ldg(&s_row[row]) * unit);
    if (add_to_y) y_out[row] += val;
    else y_out[row] = val;
  }
}

// Coalesced SMEM-cached R_TILE=8 dp4a dense kernel (Pascal sm_61 / Volta fallback / b_a8 == 16).
// 4 warps = 64 output rows share 8 tokens of A8 in SMEM (128 B) -> 8x weight & decode reuse, 4x activation reuse.
template <Fitq2Code CODE, int R_TILE>
__global__ __launch_bounds__(128, 2) void k_fitq2_packed_a8_smem(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, float unit, int add_to_y) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int32_t c2 = static_cast<int32_t>(spec.c256) / 128;

  __shared__ uint32_t sm_tiles[4][48];
  __shared__ __align__(16) uint32_t sm_a8[R_TILE][4];
  __shared__ float sm_xsc[R_TILE];
  __shared__ int32_t sm_xsa[R_TILE];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_n = N >> 4;
  if (static_cast<int>(blockIdx.x) * 4 >= tr_n) return;
  const int m0 = static_cast<int>(blockIdx.y) * R_TILE;
  if (m0 >= M) return;

  const int nt = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const bool valid_nt = (nt < tr_n);
  const int r_in = lane & 15;
  const int half = lane >> 4;
  const int n_blocks = K / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  uint32_t* sm = sm_tiles[warp_id];

  float f_acc[R_TILE];
  #pragma unroll
  for (int r = 0; r < R_TILE; ++r) f_acc[r] = 0.0f;

  for (int bi = 0; bi < n_blocks; ++bi) {
    if (tid < R_TILE) {
      const int tok = m0 + tid;
      if (tok < M) {
        const size_t b_idx = static_cast<size_t>(tok) * n_blocks + bi;
        sm_xsc[tid] = __ldg(&x_scale[b_idx]);
        sm_xsa[tid] = __ldg(&sum_a[b_idx]);
      } else {
        sm_xsc[tid] = 0.0f;
        sm_xsa[tid] = 0;
      }
    }

    int blk_acc[R_TILE];
    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) blk_acc[r] = 0;

    const int kt0 = bi * tiles_per_blk;
    for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
      const int kt = kt0 + t_off;
      if (tid < R_TILE) {
        const int tok = m0 + tid;
        if (tok < M) {
          *reinterpret_cast<uint4*>(sm_a8[tid]) =
              __ldg(reinterpret_cast<const uint4*>(a8 + static_cast<size_t>(tok) * K + (kt << 4)));
        } else {
          *reinterpret_cast<uint4*>(sm_a8[tid]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      if (valid_nt) {
        const uint32_t* tile_ptr = streams + (static_cast<size_t>(kt) * tr_n + nt) * static_cast<size_t>(W);
        d_load_tile_smem<CODE>(tile_ptr, sm, lane);
        uint32_t q0, q1;
        d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          const uint32_t ax = sm_a8[r][half * 2 + 0];
          const uint32_t ay = sm_a8[r][half * 2 + 1];
          blk_acc[r] = dp4a_u8_s8(q0, ax, blk_acc[r]);
          blk_acc[r] = dp4a_u8_s8(q1, ay, blk_acc[r]);
        }
      }
      if (t_off + 1 < tiles_per_blk) __syncthreads();
    }

    if (valid_nt) {
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        const int sum_dot = blk_acc[r] + __shfl_xor_sync(0xffffffffu, blk_acc[r], 16);
        const int64_t centered2 = 2LL * static_cast<int64_t>(sum_dot) - c2 * static_cast<int64_t>(sm_xsa[r]);
        f_acc[r] += static_cast<float>(centered2) * 0.5f * sm_xsc[r];
      }
    }
    if (bi + 1 < n_blocks) __syncthreads();
  }

  if (valid_nt && half == 0) {
    const int row = (nt << 4) + r_in;
    const float sc = __ldg(&s_row[row]) * unit;
    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) {
      const int tok = m0 + r;
      if (tok < M) {
        const float val = f_acc[r] * sc;
        float* dst = y_out + static_cast<size_t>(tok) * N + row;
        if (add_to_y) *dst += val;
        else *dst = val;
      }
    }
  }
}

// sm_75+ High-Occupancy 4-Warp Split-K INT8 Tensor Core Dense Packed Kernel (`BM = 16`, 1 `tr_n` tile/CTA -> 4x CTAs!).
// Saturates high-SM GPUs (A100/H100: 256 CTAs on N=4096 instead of 64 CTAs) with 0 global atomics!
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 3) void k_fitq2_packed_a8_imma_splitk16(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, float unit, int add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr bool kXor128 = (spec.q_max > 127);
  constexpr int32_t c2_eff = static_cast<int32_t>(spec.c256) / 128 - (kXor128 ? 256 : 0);

  union Smem {
    struct {
      uint32_t tiles[4][2 * W];   // 4 K-split warps x 2 FITQ tiles
      uint32_t a8[4][16][8];      // 4 K-split warps x 16 toks x 32B (XOR-swizzled)
    } st;
    float red[4][16][16];         // 4 warps x 16 toks x 16 rows = 4,096 B
  };
  __shared__ __align__(16) Smem sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_n = N >> 4;
  const int nt = static_cast<int>(blockIdx.x);
  if (nt >= tr_n) return;
  const int m0 = static_cast<int>(blockIdx.y) * 16;
  if (m0 >= M) return;

  const int g = lane >> 2;
  const int t = lane & 3;
  const int g_sw0 = ((g >> 2) & 1) << 2;
  const int g_sw1 = g_sw0 ^ 4;
  const int n_blocks = K / b_a8;
  const int steps_per_blk = b_a8 >> 5;
  const size_t kt_stride = static_cast<size_t>(tr_n) * static_cast<size_t>(W);
  const uint32_t* w_base = streams + static_cast<size_t>(nt) * static_cast<size_t>(W);

  float f_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  for (int bi = warp_id; bi < n_blocks; bi += 4) {
    int32_t i_acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    const int step0 = bi * steps_per_blk;
    for (int s = 0; s < steps_per_blk; ++s) {
      const int kt = (step0 + s) << 1;
      // 32 lanes of this warp load 16 toks x 32B = 32 uint4 (1 uint4/lane) + 2 FITQ tiles!
      {
        const int ml = lane >> 1;
        const int ch = lane & 1;
        const int sw_col = (ch ^ ((ml >> 2) & 1)) << 2;
        const int tok = m0 + ml;
        uint32_t* dst = &sm.st.a8[warp_id][ml][sw_col];
        if (tok < M) {
          const void* src = a8 + static_cast<size_t>(tok) * K + (kt << 4) + (ch << 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          d_cp_async_ca_16(dst, src);
#else
          *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      {
        const uint32_t* t0 = w_base + static_cast<size_t>(kt) * kt_stride;
        d_stage_tile2_smem<CODE>(t0, t0 + kt_stride, sm.st.tiles[warp_id], lane);
      }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      d_cp_async_commit();
      d_cp_async_wait0();
#endif
      __syncwarp();

      int32_t a0, a1, a2, a3;
      d_decode_tile_mma_a<CODE>(sm.st.tiles[warp_id], lane, a0, a1);
      d_decode_tile_mma_a<CODE>(sm.st.tiles[warp_id] + W, lane, a2, a3);
      #pragma unroll
      for (int tm = 0; tm < 2; ++tm) {
        const int ml = tm * 8 + g;
        const int32_t b0 = static_cast<int32_t>(sm.st.a8[warp_id][ml][g_sw0 + t]);
        const int32_t b1 = static_cast<int32_t>(sm.st.a8[warp_id][ml][g_sw1 + t]);
        vx::gpu::mma_m16n8k32_s32_s8(
            i_acc[tm][0], i_acc[tm][1], i_acc[tm][2], i_acc[tm][3],
            a0, a1, a2, a3, b0, b1);
      }
      __syncwarp();
    }
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
      const int tok0 = m0 + tm * 8 + (t << 1);
      const int tok1 = tok0 + 1;
      float sc0 = 0.0f, sc1 = 0.0f;
      int32_t sub0 = 0, sub1 = 0;
      if (tok0 < M) {
        const size_t b_idx0 = static_cast<size_t>(tok0) * n_blocks + bi;
        sc0 = __ldg(&x_scale[b_idx0]) * 0.5f;
        sub0 = c2_eff * __ldg(&sum_a[b_idx0]);
      }
      if (tok1 < M) {
        const size_t b_idx1 = static_cast<size_t>(tok1) * n_blocks + bi;
        sc1 = __ldg(&x_scale[b_idx1]) * 0.5f;
        sub1 = c2_eff * __ldg(&sum_a[b_idx1]);
      }
      f_acc[tm][0] += static_cast<float>(2 * i_acc[tm][0] - sub0) * sc0;
      f_acc[tm][1] += static_cast<float>(2 * i_acc[tm][1] - sub1) * sc1;
      f_acc[tm][2] += static_cast<float>(2 * i_acc[tm][2] - sub0) * sc0;
      f_acc[tm][3] += static_cast<float>(2 * i_acc[tm][3] - sub1) * sc1;
    }
  }

  __syncthreads();
  #pragma unroll
  for (int tm = 0; tm < 2; ++tm) {
    const int c0 = tm * 8 + (t << 1);
    sm.red[warp_id][c0][g] = f_acc[tm][0];
    sm.red[warp_id][c0 + 1][g] = f_acc[tm][1];
    sm.red[warp_id][c0][g + 8] = f_acc[tm][2];
    sm.red[warp_id][c0 + 1][g + 8] = f_acc[tm][3];
  }
  __syncthreads();

  // All 128 threads reduce 16x16 = 256 outputs (2 outputs/thread) and store coalesced!
  for (int idx = tid; idx < 256; idx += 128) {
    const int tl = idx >> 4;
    const int rl = idx & 15;
    const int tok = m0 + tl;
    const int row = (nt << 4) + rl;
    if (tok < M && row < N) {
      const float sum = sm.red[0][tl][rl] + sm.red[1][tl][rl] + sm.red[2][tl][rl] + sm.red[3][tl][rl];
      const float val = sum * (__ldg(&s_row[row]) * unit);
      float* dst = &y_out[static_cast<size_t>(tok) * N + row];
      *dst = add_to_y ? (*dst + val) : val;
    }
  }
#else
  (void)streams; (void)s_row; (void)a8; (void)x_scale; (void)sum_a;
  (void)y_out; (void)M; (void)N; (void)K; (void)b_a8; (void)unit; (void)add_to_y;
#endif
}

// sm_75+ INT8 Tensor Core Dense Packed Kernel (mma.m16n8k32 on sm_80+, 4x mma.m8n8k16 on sm_75).
// Full K-loop 2-stage cp.async (sm_80+) double-buffered pipeline for BOTH weights (2x16x16 tiles in 1 wave)
// and XOR-swizzled activations (0 bank conflicts, 1 __syncthreads and 0 __syncwarp per K=32 step!).
// Exact integer parity via signed-i8 XOR 0x80808080u lowering (c2_eff = c2 - 256) for fq5/fq5p5/fq6.
template <Fitq2Code CODE, int BM>
__global__ __launch_bounds__(128, 2) void k_fitq2_packed_a8_imma(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, float unit, int add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr bool kXor128 = (spec.q_max > 127);
  constexpr int32_t c2_eff = static_cast<int32_t>(spec.c256) / 128 - (kXor128 ? 256 : 0);
  constexpr int N_M_TILES = BM / 8;

  union Smem {
    struct {
      uint32_t tiles[2][4][2 * W];  // 2 stages x 4 warps x 2 FITQ tiles (kt, kt+1)
      uint32_t a8[2][BM][8];        // 2 stages x BM x 32B (XOR-swizzled 16B chunks, 0 bank conflicts)
    } st;
    float epi[16][68];              // 4,352 B (coalesced 64-row epilogue)
  };
  __shared__ __align__(16) Smem sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_n = N >> 4;
  if (static_cast<int>(blockIdx.x) * 4 >= tr_n) return;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  if (m0 >= M) return;

  const int nt = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const bool valid_nt = (nt < tr_n);
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int n_blocks = K / b_a8;
  const int steps_per_blk = b_a8 >> 5;
  const int total_steps = K >> 5;
  const size_t kt_stride = static_cast<size_t>(tr_n) * static_cast<size_t>(W);
  const uint32_t* w_base = streams + static_cast<size_t>(nt) * static_cast<size_t>(W);

  float f_acc[N_M_TILES][4];
  int32_t i_acc[N_M_TILES][4];
  #pragma unroll
  for (int tm = 0; tm < N_M_TILES; ++tm) {
    f_acc[tm][0] = 0.0f; f_acc[tm][1] = 0.0f; f_acc[tm][2] = 0.0f; f_acc[tm][3] = 0.0f;
    i_acc[tm][0] = 0;    i_acc[tm][1] = 0;    i_acc[tm][2] = 0;    i_acc[tm][3] = 0;
  }

  auto stage_step = [&](int stg, int step_idx) {
    const int kt = step_idx << 1;
    // Stage BM x 32B activations with 16B XOR swizzle (`ch ^ ((ml >> 2) & 1)` -> 32/32 distinct banks on LDS!).
    for (int idx = tid; idx < BM * 2; idx += 128) {
      const int ml = idx >> 1;
      const int ch = idx & 1;
      const int sw_col = (ch ^ ((ml >> 2) & 1)) << 2;
      const int tok = m0 + ml;
      uint32_t* dst = &sm.st.a8[stg][ml][sw_col];
      if (tok < M) {
        const void* src = a8 + static_cast<size_t>(tok) * K + (kt << 4) + (ch << 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        d_cp_async_ca_16(dst, src);
#else
        *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (valid_nt) {
      const uint32_t* t0 = w_base + static_cast<size_t>(kt) * kt_stride;
      const uint32_t* t1 = t0 + kt_stride;
      d_stage_tile2_smem<CODE>(t0, t1, sm.st.tiles[stg][warp_id], lane);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    d_cp_async_commit();
#endif
  };

  // Prologue: stage step 0 into stage 0.
  stage_step(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  d_cp_async_wait0();
#endif
  __syncthreads();

  const int g_sw0 = ((g >> 2) & 1) << 2;
  const int g_sw1 = g_sw0 ^ 4;
  int bi = 0;
  int s_in_blk = 0;

  for (int step = 0; step < total_steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (step + 1 < total_steps);
    if (has_next) {
      stage_step(nxt, step + 1);
    }

    if (valid_nt) {
      const uint32_t* sm_w = sm.st.tiles[cur][warp_id];
      int32_t a0, a1, a2, a3;
      d_decode_tile_mma_a<CODE>(sm_w, lane, a0, a1);
      d_decode_tile_mma_a<CODE>(sm_w + W, lane, a2, a3);

      #pragma unroll
      for (int tm = 0; tm < N_M_TILES; ++tm) {
        const int ml = tm * 8 + g;
        const int32_t b0 = static_cast<int32_t>(sm.st.a8[cur][ml][g_sw0 + t]);
        const int32_t b1 = static_cast<int32_t>(sm.st.a8[cur][ml][g_sw1 + t]);
        vx::gpu::mma_m16n8k32_s32_s8(
            i_acc[tm][0], i_acc[tm][1], i_acc[tm][2], i_acc[tm][3],
            a0, a1, a2, a3, b0, b1);
      }
    }

    ++s_in_blk;
    if (s_in_blk == steps_per_blk) {
      if (valid_nt) {
        #pragma unroll
        for (int tm = 0; tm < N_M_TILES; ++tm) {
          const int tok0 = m0 + tm * 8 + (t << 1);
          const int tok1 = tok0 + 1;
          float sc0 = 0.0f, sc1 = 0.0f;
          int32_t sub0 = 0, sub1 = 0;
          if (tok0 < M) {
            const size_t b_idx0 = static_cast<size_t>(tok0) * n_blocks + bi;
            sc0 = __ldg(&x_scale[b_idx0]) * 0.5f;
            sub0 = c2_eff * __ldg(&sum_a[b_idx0]);
          }
          if (tok1 < M) {
            const size_t b_idx1 = static_cast<size_t>(tok1) * n_blocks + bi;
            sc1 = __ldg(&x_scale[b_idx1]) * 0.5f;
            sub1 = c2_eff * __ldg(&sum_a[b_idx1]);
          }
          f_acc[tm][0] += static_cast<float>(2 * i_acc[tm][0] - sub0) * sc0;
          f_acc[tm][1] += static_cast<float>(2 * i_acc[tm][1] - sub1) * sc1;
          f_acc[tm][2] += static_cast<float>(2 * i_acc[tm][2] - sub0) * sc0;
          f_acc[tm][3] += static_cast<float>(2 * i_acc[tm][3] - sub1) * sc1;
          i_acc[tm][0] = 0; i_acc[tm][1] = 0; i_acc[tm][2] = 0; i_acc[tm][3] = 0;
        }
      }
      s_in_blk = 0;
      ++bi;
    }

    if (has_next) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      d_cp_async_wait0();
#endif
      __syncthreads();
    }
  }

  __syncthreads();

  float sc_r0 = 0.0f, sc_r1 = 0.0f;
  if (valid_nt) {
    const int r0 = (nt << 4) + g;
    sc_r0 = __ldg(&s_row[r0]) * unit;
    sc_r1 = __ldg(&s_row[r0 + 8]) * unit;
  }
  const int w_r0 = (warp_id << 4) + g;
  const int w_r1 = w_r0 + 8;
  const int n_base = static_cast<int>(blockIdx.x) * 64;

  #pragma unroll
  for (int p = 0; p < BM / 16; ++p) {
    if (valid_nt) {
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int tm = p * 2 + sub;
        const int c0 = sub * 8 + (t << 1);
        sm.epi[c0][w_r0] = f_acc[tm][0] * sc_r0;
        sm.epi[c0 + 1][w_r0] = f_acc[tm][1] * sc_r0;
        sm.epi[c0][w_r1] = f_acc[tm][2] * sc_r1;
        sm.epi[c0 + 1][w_r1] = f_acc[tm][3] * sc_r1;
      }
    }
    __syncthreads();

    for (int i = tid; i < 16 * 64; i += 128) {
      const int tl = i >> 6;
      const int rl = i & 63;
      const int tok = m0 + p * 16 + tl;
      const int row = n_base + rl;
      if (tok < M && row < N) {
        float* dst = y_out + static_cast<size_t>(tok) * N + row;
        if (add_to_y) *dst += sm.epi[tl][rl];
        else *dst = sm.epi[tl][rl];
      }
    }
    if constexpr (BM > 16) {
      if (p + 1 < BM / 16) __syncthreads();
    }
  }
#else
  (void)streams; (void)s_row; (void)a8; (void)x_scale; (void)sum_a;
  (void)y_out; (void)M; (void)N; (void)K; (void)b_a8; (void)unit; (void)add_to_y;
#endif
}

// Volta sm_70 native HMMA.884 Tensor Core Dense Packed Kernel (mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32).
// Bit-exact integer accumulation for b_a8 <= 1024 (all products exact FP16 integers, block sum < 2^24).
// Full K-loop 2-stage register-prefetched double-buffering (1 __syncthreads, 0 __syncwarp per tile),
// BM in {32, 64} (2x HMMA-to-decode reuse at BM=64), BN = 64 (4 warps x 16 rows), coalesced SMEM epilogue.
template <Fitq2Code CODE, int BM>
__global__ __launch_bounds__(128, 2) void k_fitq2_packed_a8_hmma_sm70(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, float unit, int add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr bool kXor128 = (spec.q_max > 127);
  constexpr uint32_t kWSub = kXor128 ? 0x64806480u : 0x64006400u;
  constexpr int32_t c2_eff = static_cast<int32_t>(spec.c256) / 128 - (kXor128 ? 256 : 0);
  constexpr int N_P = BM / 16;

  union Smem {
    struct {
      uint32_t tiles[2][4][W];  // 2 stages x 4 warps x W
      uint32_t a16[2][BM][8];   // 2 stages x BM x 16 FP16s (cooperative pre-converted once for all 4 warps!)
    } st;
    float epi[16][68];          // 4,352 B
  };
  __shared__ __align__(16) Smem sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_n = N >> 4;
  if (static_cast<int>(blockIdx.x) * 4 >= tr_n) return;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  if (m0 >= M) return;

  const int nt = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const bool valid_nt = (nt < tr_n);
  const int q = (lane >> 2) & 3;
  const int qr = q & 1;
  const int qc = q >> 1;
  const int slot = (lane & 3) + ((lane >> 4) << 2);
  const int w_row_in = (qr << 3) + slot;

  const int n_blocks = K / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  const int total_kt = K >> 4;
  const size_t kt_stride = static_cast<size_t>(tr_n) * static_cast<size_t>(W);
  const uint32_t* w_base = streams + static_cast<size_t>(nt) * static_cast<size_t>(W);

  float f_acc[N_P][8];
  float b_acc[N_P][8];
  #pragma unroll
  for (int p = 0; p < N_P; ++p) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      f_acc[p][i] = 0.0f;
      b_acc[p][i] = 0.0f;
    }
  }

  auto store_a8_as_f16 = [&](int stg, int ml, uint4 raw) {
    uint4 lo, hi;
    d_u8x4_to_h2x2_sub(raw.x ^ 0x80808080u, 0x64806480u, lo.x, lo.y);
    d_u8x4_to_h2x2_sub(raw.y ^ 0x80808080u, 0x64806480u, lo.z, lo.w);
    d_u8x4_to_h2x2_sub(raw.z ^ 0x80808080u, 0x64806480u, hi.x, hi.y);
    d_u8x4_to_h2x2_sub(raw.w ^ 0x80808080u, 0x64806480u, hi.z, hi.w);
    *reinterpret_cast<uint4*>(&sm.st.a16[stg][ml][0]) = lo;
    *reinterpret_cast<uint4*>(&sm.st.a16[stg][ml][4]) = hi;
  };

  // Prologue: load kt = 0 into stage 0 (cooperative int8->half2 conversion ONCE for all 4 warps!).
  if (tid < BM) {
    const int tok = m0 + tid;
    const uint4 raw = (tok < M) ? __ldg(reinterpret_cast<const uint4*>(a8 + static_cast<size_t>(tok) * K))
                                : make_uint4(0u, 0u, 0u, 0u);
    store_a8_as_f16(0, tid, raw);
  }
  if (valid_nt) {
    d_store_tile_u2<CODE>(sm.st.tiles[0][warp_id], d_prefetch_tile_u2<CODE>(w_base, lane), lane);
  }
  __syncthreads();

  int bi = 0;
  int t_off = 0;
  for (int kt = 0; kt < total_kt; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (kt + 1 < total_kt);

    // Register-prefetch kt+1 (activations + weight tile) BEFORE decoding & running HMMA.884 on kt!
    uint4 pref_a = make_uint4(0u, 0u, 0u, 0u);
    uint2 pref_w = make_uint2(0u, 0u);
    if (has_next) {
      const int nkt = kt + 1;
      if (tid < BM) {
        const int tok = m0 + tid;
        if (tok < M) {
          pref_a = __ldg(reinterpret_cast<const uint4*>(a8 + static_cast<size_t>(tok) * K + (nkt << 4)));
        }
      }
      if (valid_nt) {
        pref_w = d_prefetch_tile_u2<CODE>(w_base + static_cast<size_t>(nkt) * kt_stride, lane);
      }
    }

    if (valid_nt) {
      uint32_t q_lo, q_hi;
      d_decode_lane_2quads<CODE>(sm.st.tiles[cur][warp_id], w_row_in, qc, q_lo, q_hi);
      const uint32_t p_lo = __shfl_xor_sync(0xffffffffu, q_lo, 8);
      const uint32_t p_hi = __shfl_xor_sync(0xffffffffu, q_hi, 8);
      const uint32_t wq0 = qc ? p_lo : q_lo;
      const uint32_t wq1 = qc ? p_hi : q_hi;
      const uint32_t wq2 = qc ? q_lo : p_lo;
      const uint32_t wq3 = qc ? q_hi : p_hi;

      uint32_t wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7;
      d_u8x4_to_h2x2_sub(wq0, kWSub, wa0, wa1);
      d_u8x4_to_h2x2_sub(wq1, kWSub, wa2, wa3);
      d_u8x4_to_h2x2_sub(wq2, kWSub, wa4, wa5);
      d_u8x4_to_h2x2_sub(wq3, kWSub, wa6, wa7);

      #pragma unroll
      for (int p = 0; p < N_P; ++p) {
        const int tok_loc = (p << 4) + (qc << 3) + slot;
        const uint4 b_lo = *reinterpret_cast<const uint4*>(&sm.st.a16[cur][tok_loc][0]);
        const uint4 b_hi = *reinterpret_cast<const uint4*>(&sm.st.a16[cur][tok_loc][4]);
        d_hmma_m8n8k4_f32(b_acc[p], wa0, wa1, b_lo.x, b_lo.y);
        d_hmma_m8n8k4_f32(b_acc[p], wa2, wa3, b_lo.z, b_lo.w);
        d_hmma_m8n8k4_f32(b_acc[p], wa4, wa5, b_hi.x, b_hi.y);
        d_hmma_m8n8k4_f32(b_acc[p], wa6, wa7, b_hi.z, b_hi.w);
      }
    }

    ++t_off;
    if (t_off == tiles_per_blk) {
      if (valid_nt) {
        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int tok = m0 + (p << 4) + (qc << 3) + (lane & 2) + (i & 1) + (i & 4);
            if (tok < M) {
              const size_t b_idx = static_cast<size_t>(tok) * n_blocks + bi;
              const int32_t sum_dot = static_cast<int32_t>(b_acc[p][i]);
              const int32_t centered2 = 2 * sum_dot - c2_eff * __ldg(&sum_a[b_idx]);
              f_acc[p][i] += static_cast<float>(centered2) * (0.5f * __ldg(&x_scale[b_idx]));
            }
            b_acc[p][i] = 0.0f;
          }
        }
      }
      t_off = 0;
      ++bi;
    }

    if (has_next) {
      if (tid < BM) {
        store_a8_as_f16(nxt, tid, pref_a);
      }
      if (valid_nt) {
        d_store_tile_u2<CODE>(sm.st.tiles[nxt][warp_id], pref_w, lane);
      }
      __syncthreads();
    }
  }

  __syncthreads();

  float sc_r0 = 0.0f, sc_r2 = 0.0f;
  const int r_in_tile = (qr << 3) + (lane & 1) + ((lane >> 4) << 2);
  if (valid_nt) {
    sc_r0 = __ldg(&s_row[(nt << 4) + r_in_tile]) * unit;
    sc_r2 = __ldg(&s_row[(nt << 4) + r_in_tile + 2]) * unit;
  }
  const int w_r_base = (warp_id << 4) + r_in_tile;
  const int n_base = static_cast<int>(blockIdx.x) * 64;

  #pragma unroll
  for (int p = 0; p < N_P; ++p) {
    if (valid_nt) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_loc = w_r_base + (i & 2);
        const int t_loc = (qc << 3) + (lane & 2) + (i & 1) + (i & 4);
        sm.epi[t_loc][r_loc] = f_acc[p][i] * ((i & 2) ? sc_r2 : sc_r0);
      }
    }
    __syncthreads();

    for (int i = tid; i < 16 * 64; i += 128) {
      const int tl = i >> 6;
      const int rl = i & 63;
      const int tok = m0 + (p << 4) + tl;
      const int row = n_base + rl;
      if (tok < M && row < N) {
        float* dst = y_out + static_cast<size_t>(tok) * N + row;
        if (add_to_y) *dst += sm.epi[tl][rl];
        else *dst = sm.epi[tl][rl];
      }
    }
    if (p + 1 < N_P) __syncthreads();
  }
#else
  (void)streams; (void)s_row; (void)a8; (void)x_scale; (void)sum_a;
  (void)y_out; (void)M; (void)N; (void)K; (void)b_a8; (void)unit; (void)add_to_y;
#endif
}

// L2-Strip 2-Pass Prefill Unpack Kernel (M >= 128): decodes each 16x16 FITQ 2.0 tile ONCE into
// contiguous tile-major signed-int8 strip `[K/16, N_strip/16, 16, 16]` (256B/tile, 100% coalesced L2 writes).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 4) void k_fitq2_unpack_strip_s8(
    const uint32_t* __restrict__ streams,
    int8_t* __restrict__ dst_s8,
    int tr_n, int nt_base, int tr_strip, int tc_k) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr bool kXor128 = (spec.q_max > 127);

  __shared__ uint32_t sm_tiles[4][W];

  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int kt = static_cast<int>(blockIdx.x);
  const int nt_loc = static_cast<int>(blockIdx.y) * 4 + warp_id;
  if (kt >= tc_k || nt_loc >= tr_strip) return;

  const int nt_glob = nt_base + nt_loc;
  const uint32_t* tile_ptr = streams + (static_cast<size_t>(kt) * tr_n + nt_glob) * static_cast<size_t>(W);
  d_load_tile_smem<CODE>(tile_ptr, sm_tiles[warp_id], lane);

  const int r_in = lane & 15;
  const int half = lane >> 4;
  uint32_t q0, q1;
  d_decode_lane_2quads<CODE>(sm_tiles[warp_id], r_in, half, q0, q1);
  if constexpr (kXor128) {
    q0 ^= 0x80808080u;
    q1 ^= 0x80808080u;
  }

  int8_t* out_tile = dst_s8 + (static_cast<size_t>(kt) * tr_strip + nt_loc) * 256u;
  *reinterpret_cast<uint2*>(out_tile + (r_in << 4) + (half << 3)) = make_uint2(q0, q1);
}

// sm_75+ Pure INT8 IMMA L2-Strip GEMM (BM=64, BN=128, BK=32, 256 threads = 2x4 warps, 0 decode ALU!).
// Reads contiguous tile-major L2 strip `[K/16, N_strip/16, 16, 16]` with 2-stage cp.async.ca.16 (0 bank conflicts).
__global__ __launch_bounds__(256, 2) void k_fitq2_s8_strip_imma(
    const int8_t* __restrict__ strip_s8,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N_total, int r_base, int N_strip, int K, int b_a8,
    int32_t c2_eff, float unit, int add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  union Smem {
    struct {
      uint32_t w[2][2][128][4];  // 2 stages x 2 k-halves x 128 rows x 16B = 8,192 B (0 bank conflicts!)
      uint32_t a[2][64][8];      // 2 stages x 64 toks x 32B = 4,096 B (XOR-swizzled, 0 bank conflicts!)
    } st;
    float epi[16][132];          // 8,448 B (coalesced 128-row epilogue)
  };
  __shared__ __align__(16) Smem sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp_id >> 2;  // 0..1 (32 tokens/warp = 4 M-tiles)
  const int wn = warp_id & 3;   // 0..3 (32 rows/warp = 2 N-tiles)
  const int tr_strip = N_strip >> 4;
  const int nt_base = static_cast<int>(blockIdx.x) * 8;
  const int n_base = nt_base << 4;
  if (n_base >= N_strip) return;
  const int m0 = static_cast<int>(blockIdx.y) * 64;
  if (m0 >= M) return;

  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int g_sw0 = ((g >> 2) & 1) << 2;
  const int g_sw1 = g_sw0 ^ 4;
  const int n_blocks = K / b_a8;
  const int steps_per_blk = b_a8 >> 5;
  const int total_steps = K >> 5;

  float f_acc[2][4][4];
  int32_t i_acc[2][4][4];
  #pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
      f_acc[ni][tm][0] = 0.0f; f_acc[ni][tm][1] = 0.0f; f_acc[ni][tm][2] = 0.0f; f_acc[ni][tm][3] = 0.0f;
      i_acc[ni][tm][0] = 0;    i_acc[ni][tm][1] = 0;    i_acc[ni][tm][2] = 0;    i_acc[ni][tm][3] = 0;
    }
  }

  auto stage_step = [&](int stg, int step_idx) {
    const int kt = step_idx << 1;
    // All 256 threads load 2 x 128 x 16B = 4,096B of W (1 single 16B load per thread!).
    {
      const int kh = tid >> 7;
      const int n_loc = tid & 127;
      const int nt_loc = nt_base + (n_loc >> 4);
      const int r_in = n_loc & 15;
      uint32_t* dst = sm.st.w[stg][kh][n_loc];
      if (nt_loc < tr_strip) {
        const void* src = strip_s8 + (static_cast<size_t>(kt + kh) * tr_strip + nt_loc) * 256u + (r_in << 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        d_cp_async_ca_16(dst, src);
#else
        *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    // Threads 0..127 load 64 x 32B = 2,048B of A with 16B XOR swizzle.
    if (tid < 128) {
      const int ml = tid >> 1;
      const int ch = tid & 1;
      const int sw_col = (ch ^ ((ml >> 2) & 1)) << 2;
      const int tok = m0 + ml;
      uint32_t* dst = &sm.st.a[stg][ml][sw_col];
      if (tok < M) {
        const void* src = a8 + static_cast<size_t>(tok) * K + (kt << 4) + (ch << 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        d_cp_async_ca_16(dst, src);
#else
        *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    d_cp_async_commit();
#endif
  };

  stage_step(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  d_cp_async_wait0();
#endif
  __syncthreads();

  int bi = 0;
  int s_in_blk = 0;
  for (int step = 0; step < total_steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (step + 1 < total_steps);
    if (has_next) {
      stage_step(nxt, step + 1);
    }

    int32_t b0[4], b1[4];
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
      const int ml = wm * 32 + tm * 8 + g;
      b0[tm] = static_cast<int32_t>(sm.st.a[cur][ml][g_sw0 + t]);
      b1[tm] = static_cast<int32_t>(sm.st.a[cur][ml][g_sw1 + t]);
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int nr = wn * 32 + ni * 16 + g;
      const int32_t a0 = static_cast<int32_t>(sm.st.w[cur][0][nr][t]);
      const int32_t a1 = static_cast<int32_t>(sm.st.w[cur][0][nr + 8][t]);
      const int32_t a2 = static_cast<int32_t>(sm.st.w[cur][1][nr][t]);
      const int32_t a3 = static_cast<int32_t>(sm.st.w[cur][1][nr + 8][t]);
      #pragma unroll
      for (int tm = 0; tm < 4; ++tm) {
        vx::gpu::mma_m16n8k32_s32_s8(
            i_acc[ni][tm][0], i_acc[ni][tm][1], i_acc[ni][tm][2], i_acc[ni][tm][3],
            a0, a1, a2, a3, b0[tm], b1[tm]);
      }
    }

    ++s_in_blk;
    if (s_in_blk == steps_per_blk) {
      #pragma unroll
      for (int tm = 0; tm < 4; ++tm) {
        const int tok0 = m0 + wm * 32 + tm * 8 + (t << 1);
        const int tok1 = tok0 + 1;
        float sc0 = 0.0f, sc1 = 0.0f;
        int32_t sub0 = 0, sub1 = 0;
        if (tok0 < M) {
          const size_t b_idx0 = static_cast<size_t>(tok0) * n_blocks + bi;
          sc0 = __ldg(&x_scale[b_idx0]) * 0.5f;
          sub0 = c2_eff * __ldg(&sum_a[b_idx0]);
        }
        if (tok1 < M) {
          const size_t b_idx1 = static_cast<size_t>(tok1) * n_blocks + bi;
          sc1 = __ldg(&x_scale[b_idx1]) * 0.5f;
          sub1 = c2_eff * __ldg(&sum_a[b_idx1]);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          f_acc[ni][tm][0] += static_cast<float>(2 * i_acc[ni][tm][0] - sub0) * sc0;
          f_acc[ni][tm][1] += static_cast<float>(2 * i_acc[ni][tm][1] - sub1) * sc1;
          f_acc[ni][tm][2] += static_cast<float>(2 * i_acc[ni][tm][2] - sub0) * sc0;
          f_acc[ni][tm][3] += static_cast<float>(2 * i_acc[ni][tm][3] - sub1) * sc1;
          i_acc[ni][tm][0] = 0; i_acc[ni][tm][1] = 0; i_acc[ni][tm][2] = 0; i_acc[ni][tm][3] = 0;
        }
      }
      s_in_blk = 0;
      ++bi;
    }

    if (has_next) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      d_cp_async_wait0();
#endif
      __syncthreads();
    }
  }

  __syncthreads();

  float sc0[2], sc1[2];
  #pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int loc0 = n_base + wn * 32 + ni * 16 + g;
    sc0[ni] = (loc0 < N_strip) ? (__ldg(&s_row[r_base + loc0]) * unit) : 0.0f;
    sc1[ni] = (loc0 + 8 < N_strip) ? (__ldg(&s_row[r_base + loc0 + 8]) * unit) : 0.0f;
  }

  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    if (wm == (p >> 1)) {
      const int sub_base = (p & 1) * 2;
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int w_r0 = wn * 32 + ni * 16 + g;
        const int w_r1 = w_r0 + 8;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int tm = sub_base + sub;
          const int c0 = sub * 8 + (t << 1);
          sm.epi[c0][w_r0] = f_acc[ni][tm][0] * sc0[ni];
          sm.epi[c0 + 1][w_r0] = f_acc[ni][tm][1] * sc0[ni];
          sm.epi[c0][w_r1] = f_acc[ni][tm][2] * sc1[ni];
          sm.epi[c0 + 1][w_r1] = f_acc[ni][tm][3] * sc1[ni];
        }
      }
    }
    __syncthreads();

    for (int i = tid; i < 16 * 128; i += 256) {
      const int tl = i >> 7;
      const int rl = i & 127;
      const int tok = m0 + p * 16 + tl;
      const int loc_row = n_base + rl;
      if (tok < M && loc_row < N_strip) {
        float* dst = y_out + static_cast<size_t>(tok) * N_total + (r_base + loc_row);
        if (add_to_y) *dst += sm.epi[tl][rl];
        else *dst = sm.epi[tl][rl];
      }
    }
    if (p < 3) __syncthreads();
  }
#else
  (void)strip_s8; (void)s_row; (void)a8; (void)x_scale; (void)sum_a; (void)y_out;
  (void)M; (void)N_total; (void)r_base; (void)N_strip; (void)K; (void)b_a8;
  (void)c2_eff; (void)unit; (void)add_to_y;
#endif
}

// Volta sm_70 Pure HMMA.884 L2-Strip GEMM (BM=64, BN=64, BK=16, 256 threads = 2x4 warps, 0 decode ALU!).
// Cooperative SMEM int8->half2 for BOTH W and A, 2-stage register prefetch, <=84 regs (0 spills!).
__global__ __launch_bounds__(256, 2) void k_fitq2_s8_strip_hmma_sm70(
    const int8_t* __restrict__ strip_s8,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N_total, int r_base, int N_strip, int K, int b_a8,
    int32_t c2_eff, float unit, int add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  union Smem {
    struct {
      uint32_t w16[2][64][8];  // 2 stages x 64 rows x 16 halfs = 4,096 B
      uint32_t a16[2][64][8];  // 2 stages x 64 toks x 16 halfs = 4,096 B
    } st;
    float epi[16][68];         // 4,352 B
  };
  __shared__ __align__(16) Smem sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp_id >> 2;  // 0..1 (32 tokens/warp = 2 p-tiles)
  const int wn = warp_id & 3;   // 0..3 (16 rows/warp -> BN=64)
  const int tr_strip = N_strip >> 4;
  const int nt_base = static_cast<int>(blockIdx.x) * 4;
  const int n_base = nt_base << 4;
  if (n_base >= N_strip) return;
  const int m0 = static_cast<int>(blockIdx.y) * 64;
  if (m0 >= M) return;

  const int q = (lane >> 2) & 3;
  const int qr = q & 1;
  const int qc = q >> 1;
  const int slot = (lane & 3) + ((lane >> 4) << 2);
  const int w_row_loc = (wn << 4) + (qr << 3) + slot;

  const int n_blocks = K / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  const int total_kt = K >> 4;

  float f_acc[2][8] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
  float b_acc[2][8] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};

  auto convert_store_row = [&](uint32_t* dst8, uint4 raw) {
    uint4 lo, hi;
    d_u8x4_to_h2x2_sub(raw.x ^ 0x80808080u, 0x64806480u, lo.x, lo.y);
    d_u8x4_to_h2x2_sub(raw.y ^ 0x80808080u, 0x64806480u, lo.z, lo.w);
    d_u8x4_to_h2x2_sub(raw.z ^ 0x80808080u, 0x64806480u, hi.x, hi.y);
    d_u8x4_to_h2x2_sub(raw.w ^ 0x80808080u, 0x64806480u, hi.z, hi.w);
    *reinterpret_cast<uint4*>(&dst8[0]) = lo;
    *reinterpret_cast<uint4*>(&dst8[4]) = hi;
  };

  auto fetch_row = [&](int kt_idx) -> uint4 {
    if (tid < 64) {
      const int nt_loc = nt_base + (tid >> 4);
      const int r_in = tid & 15;
      if (nt_loc < tr_strip) {
        return __ldg(reinterpret_cast<const uint4*>(
            strip_s8 + (static_cast<size_t>(kt_idx) * tr_strip + nt_loc) * 256u + (r_in << 4)));
      }
    } else if (tid < 128) {
      const int ml = tid - 64;
      const int tok = m0 + ml;
      if (tok < M) {
        return __ldg(reinterpret_cast<const uint4*>(a8 + static_cast<size_t>(tok) * K + (kt_idx << 4)));
      }
    }
    return make_uint4(0u, 0u, 0u, 0u);
  };

  auto commit_row = [&](int stg, uint4 raw) {
    if (tid < 64) convert_store_row(sm.st.w16[stg][tid], raw);
    else if (tid < 128) convert_store_row(sm.st.a16[stg][tid - 64], raw);
  };

  // Prologue: load kt=0 into stage 0.
  commit_row(0, fetch_row(0));
  __syncthreads();

  int bi = 0;
  int t_off = 0;
  for (int kt = 0; kt < total_kt; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (kt + 1 < total_kt);

    uint4 pref = make_uint4(0u, 0u, 0u, 0u);
    if (has_next) pref = fetch_row(kt + 1);

    const uint4 w_lo = *reinterpret_cast<const uint4*>(&sm.st.w16[cur][w_row_loc][0]);
    const uint4 w_hi = *reinterpret_cast<const uint4*>(&sm.st.w16[cur][w_row_loc][4]);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tok_loc = (wm << 5) + (p << 4) + (qc << 3) + slot;
      const uint4 b_lo = *reinterpret_cast<const uint4*>(&sm.st.a16[cur][tok_loc][0]);
      const uint4 b_hi = *reinterpret_cast<const uint4*>(&sm.st.a16[cur][tok_loc][4]);
      d_hmma_m8n8k4_f32(b_acc[p], w_lo.x, w_lo.y, b_lo.x, b_lo.y);
      d_hmma_m8n8k4_f32(b_acc[p], w_lo.z, w_lo.w, b_lo.z, b_lo.w);
      d_hmma_m8n8k4_f32(b_acc[p], w_hi.x, w_hi.y, b_hi.x, b_hi.y);
      d_hmma_m8n8k4_f32(b_acc[p], w_hi.z, w_hi.w, b_hi.z, b_hi.w);
    }

    ++t_off;
    if (t_off == tiles_per_blk) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tok = m0 + (wm << 5) + (p << 4) + (qc << 3) + (lane & 2) + (i & 1) + (i & 4);
          if (tok < M) {
            const size_t b_idx = static_cast<size_t>(tok) * n_blocks + bi;
            const int32_t centered2 = 2 * static_cast<int32_t>(b_acc[p][i]) - c2_eff * __ldg(&sum_a[b_idx]);
            f_acc[p][i] += static_cast<float>(centered2) * (0.5f * __ldg(&x_scale[b_idx]));
          }
          b_acc[p][i] = 0.0f;
        }
      }
      t_off = 0;
      ++bi;
    }

    if (has_next) {
      commit_row(nxt, pref);
      __syncthreads();
    }
  }

  __syncthreads();

  const int r_in_tile = (qr << 3) + (lane & 1) + ((lane >> 4) << 2);
  const int loc_r0 = n_base + (wn << 4) + r_in_tile;
  const float sc_r0 = (loc_r0 < N_strip) ? (__ldg(&s_row[r_base + loc_r0]) * unit) : 0.0f;
  const float sc_r2 = (loc_r0 + 2 < N_strip) ? (__ldg(&s_row[r_base + loc_r0 + 2]) * unit) : 0.0f;
  const int w_r_base = (wn << 4) + r_in_tile;

  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    if (wm == (pass >> 1)) {
      const int p = pass & 1;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_loc = w_r_base + (i & 2);
        const int t_loc = (qc << 3) + (lane & 2) + (i & 1) + (i & 4);
        sm.epi[t_loc][r_loc] = f_acc[p][i] * ((i & 2) ? sc_r2 : sc_r0);
      }
    }
    __syncthreads();

    for (int i = tid; i < 16 * 64; i += 256) {
      const int tl = i >> 6;
      const int rl = i & 63;
      const int tok = m0 + (pass << 4) + tl;
      const int loc_row = n_base + rl;
      if (tok < M && loc_row < N_strip) {
        float* dst = y_out + static_cast<size_t>(tok) * N_total + (r_base + loc_row);
        if (add_to_y) *dst += sm.epi[tl][rl];
        else *dst = sm.epi[tl][rl];
      }
    }
    if (pass < 3) __syncthreads();
  }
#else
  (void)strip_s8; (void)s_row; (void)a8; (void)x_scale; (void)sum_a; (void)y_out;
  (void)M; (void)N_total; (void)r_base; (void)N_strip; (void)K; (void)b_a8;
  (void)c2_eff; (void)unit; (void)add_to_y;
#endif
}

// Exact FP32-activation packed kernel (normative default when rot_in == 1, FORMAT.md §4).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_packed_exact(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const float* __restrict__ x_rot,
    float* __restrict__ y_out,
    int M, int N, int K, float unit, int add_to_y) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr float centre = spec.centre;

  __shared__ uint32_t sm_tiles[4][48];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_n = N >> 4;
  const int tc_n = K >> 4;
  const int nt = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (nt >= tr_n || tok >= M) return;

  const int r_in = lane & 15;
  const int half = lane >> 4;
  uint32_t* sm = sm_tiles[warp_id];
  const float* x_row = x_rot + static_cast<size_t>(tok) * K;

  float acc = 0.0f;
  for (int kt = 0; kt < tc_n; ++kt) {
    const uint32_t* tile_ptr = streams + (static_cast<size_t>(kt) * tr_n + nt) * static_cast<size_t>(W);
    d_load_tile_smem<CODE>(tile_ptr, sm, lane);

    uint32_t q0, q1;
    d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);

    const float* xp = x_row + (kt << 4) + (half << 3);
    const float4 x0 = *reinterpret_cast<const float4*>(xp);
    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    acc += (static_cast<float>((q0 >> 0) & 0xFFu) - centre) * x0.x;
    acc += (static_cast<float>((q0 >> 8) & 0xFFu) - centre) * x0.y;
    acc += (static_cast<float>((q0 >> 16) & 0xFFu) - centre) * x0.z;
    acc += (static_cast<float>((q0 >> 24) & 0xFFu) - centre) * x0.w;
    acc += (static_cast<float>((q1 >> 0) & 0xFFu) - centre) * x1.x;
    acc += (static_cast<float>((q1 >> 8) & 0xFFu) - centre) * x1.y;
    acc += (static_cast<float>((q1 >> 16) & 0xFFu) - centre) * x1.z;
    acc += (static_cast<float>((q1 >> 24) & 0xFFu) - centre) * x1.w;
    __syncwarp();
  }

  acc += __shfl_xor_sync(0xffffffffu, acc, 16);
  if (half == 0) {
    const int row = (nt << 4) + r_in;
    const float val = acc * (s_row[row] * unit);
    float* dst = y_out + static_cast<size_t>(tok) * N + row;
    if (add_to_y) *dst += val;
    else *dst = val;
  }
}

// ---- Plain8 & Exact Dense Linear Kernels ----

__global__ __launch_bounds__(128, 4) void k_fitq2_plain8_a8(
    const uint8_t* __restrict__ u8,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, int add_to_y) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= N || tok >= M) return;

  const int n_blocks = K / b_a8;
  const uint8_t* wr = u8 + static_cast<size_t>(row) * K;
  const int8_t* ar = a8 + static_cast<size_t>(tok) * K;
  const float* sc_row = x_scale + static_cast<size_t>(tok) * n_blocks;
  const int32_t* sa_row = sum_a + static_cast<size_t>(tok) * n_blocks;
  const bool aligned4 = ((b_a8 & 3) == 0) && ((K & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(wr) & 3u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(ar) & 3u) == 0u);

  float f_acc = 0.0f;
  for (int bi = 0; bi < n_blocks; ++bi) {
    const int c0 = bi * b_a8;
    int32_t blk_dot = 0;
    if (aligned4) {
      const uint32_t* w4 = reinterpret_cast<const uint32_t*>(wr + c0);
      const uint32_t* a4 = reinterpret_cast<const uint32_t*>(ar + c0);
      const int n4 = b_a8 >> 2;
      for (int i = lane; i < n4; i += 32) {
        blk_dot = dp4a_u8_s8(w4[i], a4[i], blk_dot);
      }
    } else {
      for (int i = lane; i < b_a8; i += 32) {
        blk_dot += static_cast<int32_t>(wr[c0 + i]) * static_cast<int32_t>(ar[c0 + i]);
      }
    }
    blk_dot = d_warp_sum_i32(blk_dot);
    if (lane == 0) {
      const int64_t centered = static_cast<int64_t>(blk_dot) - 128LL * static_cast<int64_t>(sa_row[bi]);
      f_acc += static_cast<float>(centered) * sc_row[bi];
    }
  }
  if (lane == 0) {
    const float val = f_acc * s_row[row];
    float* dst = y_out + static_cast<size_t>(tok) * N + row;
    if (add_to_y) *dst += val;
    else *dst = val;
  }
}

// Batched R_TILE=8 dp4a Plain8 kernel (8x weight HBM reuse on sm_61 / sm_70 / non-32-aligned K).
__global__ __launch_bounds__(128, 4) void k_fitq2_plain8_a8_rtile8(
    const uint8_t* __restrict__ u8,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, int add_to_y) {
  constexpr int R_TILE = 8;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int m0 = static_cast<int>(blockIdx.y) * R_TILE;
  if (row >= N || m0 >= M) return;

  const int n_blocks = K / b_a8;
  const uint8_t* wr = u8 + static_cast<size_t>(row) * K;
  const bool aligned4 = ((b_a8 & 3) == 0) && ((K & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(wr) & 3u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(a8) & 3u) == 0u);

  float f_acc[R_TILE];
  #pragma unroll
  for (int r = 0; r < R_TILE; ++r) f_acc[r] = 0.0f;

  for (int bi = 0; bi < n_blocks; ++bi) {
    const int c0 = bi * b_a8;
    int32_t blk_dot[R_TILE];
    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) blk_dot[r] = 0;

    if (aligned4) {
      const uint32_t* w4 = reinterpret_cast<const uint32_t*>(wr + c0);
      const int n4 = b_a8 >> 2;
      for (int i = lane; i < n4; i += 32) {
        const uint32_t wv = __ldg(w4 + i);
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          const int tok = m0 + r;
          if (tok < M) {
            const uint32_t* a4 = reinterpret_cast<const uint32_t*>(a8 + static_cast<size_t>(tok) * K + c0);
            blk_dot[r] = dp4a_u8_s8(wv, __ldg(a4 + i), blk_dot[r]);
          }
        }
      }
    } else {
      for (int i = lane; i < b_a8; i += 32) {
        const int32_t wv = static_cast<int32_t>(__ldg(wr + c0 + i));
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          const int tok = m0 + r;
          if (tok < M) {
            blk_dot[r] += wv * static_cast<int32_t>(__ldg(a8 + static_cast<size_t>(tok) * K + c0 + i));
          }
        }
      }
    }

    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) {
      const int tok = m0 + r;
      if (tok < M) {
        const int32_t dot = d_warp_sum_i32(blk_dot[r]);
        if (lane == 0) {
          const size_t b_idx = static_cast<size_t>(tok) * n_blocks + bi;
          const int64_t centered = static_cast<int64_t>(dot) - 128LL * static_cast<int64_t>(sum_a[b_idx]);
          f_acc[r] += static_cast<float>(centered) * x_scale[b_idx];
        }
      }
    }
  }

  if (lane == 0) {
    const float sc = __ldg(&s_row[row]);
    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) {
      const int tok = m0 + r;
      if (tok < M) {
        const float val = f_acc[r] * sc;
        float* dst = y_out + static_cast<size_t>(tok) * N + row;
        if (add_to_y) *dst += val;
        else *dst = val;
      }
    }
  }
}

// sm_75+ INT8 Tensor Core Plain8 Dense Kernel (u8 ^ 0x80808080u == exact signed s8(u8 - 128) -> zero sum_a term!).
template <int BM>
__global__ __launch_bounds__(128, 2) void k_fitq2_plain8_a8_imma(
    const uint8_t* __restrict__ u8,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, int add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int N_M_TILES = BM / 8;
  union Smem {
    struct {
      uint32_t a8[BM][12];
      float xsc[BM];
    } st;
    float epi[16][68];
  };
  __shared__ __align__(16) Smem sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n_base = static_cast<int>(blockIdx.x) * 64;
  if (n_base >= N) return;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  if (m0 >= M) return;

  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = n_base + (warp_id << 4) + g;
  const int r1 = r0 + 8;
  const int n_blocks = K / b_a8;
  const int steps_per_blk = b_a8 >> 5;

  float f_acc[N_M_TILES][4];
  #pragma unroll
  for (int tm = 0; tm < N_M_TILES; ++tm) {
    f_acc[tm][0] = 0.0f; f_acc[tm][1] = 0.0f; f_acc[tm][2] = 0.0f; f_acc[tm][3] = 0.0f;
  }

  const uint8_t* wr0 = (r0 < N) ? (u8 + static_cast<size_t>(r0) * K) : nullptr;
  const uint8_t* wr1 = (r1 < N) ? (u8 + static_cast<size_t>(r1) * K) : nullptr;

  for (int bi = 0; bi < n_blocks; ++bi) {
    if (tid < BM) {
      const int tok = m0 + tid;
      sm.st.xsc[tid] = (tok < M) ? __ldg(&x_scale[static_cast<size_t>(tok) * n_blocks + bi]) : 0.0f;
    }

    int32_t i_acc[N_M_TILES][4];
    #pragma unroll
    for (int tm = 0; tm < N_M_TILES; ++tm) {
      i_acc[tm][0] = 0; i_acc[tm][1] = 0; i_acc[tm][2] = 0; i_acc[tm][3] = 0;
    }

    const int c_blk = bi * b_a8;
    for (int s = 0; s < steps_per_blk; ++s) {
      const int c0 = c_blk + (s << 5);
      for (int idx = tid; idx < BM * 2; idx += 128) {
        const int ml = idx >> 1;
        const int ch = idx & 1;
        const int tok = m0 + ml;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tok < M) {
          v = __ldg(reinterpret_cast<const uint4*>(a8 + static_cast<size_t>(tok) * K + c0) + ch);
        }
        *reinterpret_cast<uint4*>(&sm.st.a8[ml][ch << 2]) = v;
      }
      __syncthreads();

      int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      if (wr0 != nullptr) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(wr0 + c0);
        a0 = static_cast<int32_t>(__ldg(p0 + t) ^ 0x80808080u);
        a2 = static_cast<int32_t>(__ldg(p0 + t + 4) ^ 0x80808080u);
      }
      if (wr1 != nullptr) {
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(wr1 + c0);
        a1 = static_cast<int32_t>(__ldg(p1 + t) ^ 0x80808080u);
        a3 = static_cast<int32_t>(__ldg(p1 + t + 4) ^ 0x80808080u);
      }

      #pragma unroll
      for (int tm = 0; tm < N_M_TILES; ++tm) {
        const int32_t b0 = static_cast<int32_t>(sm.st.a8[tm * 8 + g][t]);
        const int32_t b1 = static_cast<int32_t>(sm.st.a8[tm * 8 + g][t + 4]);
        vx::gpu::mma_m16n8k32_s32_s8(
            i_acc[tm][0], i_acc[tm][1], i_acc[tm][2], i_acc[tm][3],
            a0, a1, a2, a3, b0, b1);
      }
      if (s + 1 < steps_per_blk) __syncthreads();
    }

    #pragma unroll
    for (int tm = 0; tm < N_M_TILES; ++tm) {
      const int c0 = tm * 8 + (t << 1);
      const float sc0 = sm.st.xsc[c0];
      const float sc1 = sm.st.xsc[c0 + 1];
      f_acc[tm][0] += static_cast<float>(i_acc[tm][0]) * sc0;
      f_acc[tm][1] += static_cast<float>(i_acc[tm][1]) * sc1;
      f_acc[tm][2] += static_cast<float>(i_acc[tm][2]) * sc0;
      f_acc[tm][3] += static_cast<float>(i_acc[tm][3]) * sc1;
    }
    if (bi + 1 < n_blocks) __syncthreads();
  }

  __syncthreads();

  const float sc_r0 = (r0 < N) ? __ldg(&s_row[r0]) : 0.0f;
  const float sc_r1 = (r1 < N) ? __ldg(&s_row[r1]) : 0.0f;
  const int w_r0 = (warp_id << 4) + g;
  const int w_r1 = w_r0 + 8;

  #pragma unroll
  for (int p = 0; p < BM / 16; ++p) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int tm = p * 2 + sub;
      const int c0 = sub * 8 + (t << 1);
      sm.epi[c0][w_r0] = f_acc[tm][0] * sc_r0;
      sm.epi[c0 + 1][w_r0] = f_acc[tm][1] * sc_r0;
      sm.epi[c0][w_r1] = f_acc[tm][2] * sc_r1;
      sm.epi[c0 + 1][w_r1] = f_acc[tm][3] * sc_r1;
    }
    __syncthreads();

    for (int i = tid; i < 16 * 64; i += 128) {
      const int tl = i >> 6;
      const int rl = i & 63;
      const int tok = m0 + p * 16 + tl;
      const int row = n_base + rl;
      if (tok < M && row < N) {
        float* dst = y_out + static_cast<size_t>(tok) * N + row;
        if (add_to_y) *dst += sm.epi[tl][rl];
        else *dst = sm.epi[tl][rl];
      }
    }
    if constexpr (BM > 16) {
      if (p + 1 < BM / 16) __syncthreads();
    }
  }
#else
  (void)u8; (void)s_row; (void)a8; (void)x_scale; (void)y_out;
  (void)M; (void)N; (void)K; (void)b_a8; (void)add_to_y;
#endif
}

__global__ __launch_bounds__(128, 4) void k_fitq2_plain8_exact(
    const uint8_t* __restrict__ u8,
    const float* __restrict__ s_row,
    const float* __restrict__ x_rot,
    float* __restrict__ y_out,
    int M, int N, int K, int add_to_y) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= N || tok >= M) return;

  const uint8_t* wr = u8 + static_cast<size_t>(row) * K;
  const float* xr = x_rot + static_cast<size_t>(tok) * K;
  float acc = 0.0f;
  for (int c = lane; c < K; c += 32) {
    acc += (static_cast<float>(wr[c]) - 128.0f) * xr[c];
  }
  acc = d_warp_sum_f32(acc);
  if (lane == 0) {
    const float val = acc * s_row[row];
    float* dst = y_out + static_cast<size_t>(tok) * N + row;
    if (add_to_y) *dst += val;
    else *dst = val;
  }
}

__global__ __launch_bounds__(128, 4) void k_fitq2_exact_mat(
    const uint8_t* __restrict__ w_raw, ExactDtype dtype,
    const float* __restrict__ x, float* __restrict__ y_out,
    int M, int N, int K, int add_to_y) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= N || tok >= M) return;

  const float* xr = x + static_cast<size_t>(tok) * K;
  float acc = 0.0f;
  if (dtype == ExactDtype::F32) {
    const float* wr = reinterpret_cast<const float*>(w_raw) + static_cast<size_t>(row) * K;
    for (int c = lane; c < K; c += 32) acc += wr[c] * xr[c];
  } else if (dtype == ExactDtype::F16) {
    const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_raw) + static_cast<size_t>(row) * K;
    for (int c = lane; c < K; c += 32) acc += d_f16_to_f32(wr[c]) * xr[c];
  } else if (dtype == ExactDtype::BF16) {
    const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_raw) + static_cast<size_t>(row) * K;
    for (int c = lane; c < K; c += 32) acc += d_bf16_to_f32(wr[c]) * xr[c];
  }
  acc = d_warp_sum_f32(acc);
  if (lane == 0) {
    float* dst = y_out + static_cast<size_t>(tok) * N + row;
    if (add_to_y) *dst += acc;
    else *dst = acc;
  }
}

// ---- Mixed-Code (`1..3`+ distinct Fitq2Codes) Grouped MoE Kernels ----

__global__ __launch_bounds__(256, 1) void k_fitq2_moe_bucket(
    const Fitq2ExpertDesc* __restrict__ experts, int n_experts,
    const int32_t* __restrict__ topk_ids, int n_cells,
    int32_t* __restrict__ gu_counts, int32_t* __restrict__ down_counts,
    int32_t* __restrict__ gu_cells, int32_t* __restrict__ down_cells) {
  if (threadIdx.x < 16) {
    gu_counts[threadIdx.x] = 0;
    down_counts[threadIdx.x] = 0;
  }
  __syncthreads();

  for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
    const int e = topk_ids[c];
    if (e < 0 || e >= n_experts) continue;
    const Fitq2ExpertDesc& ex = experts[e];
    if (!ex.in_vram) continue;
    const int gu_slot = (ex.gu_kind == StorageKind::Packed) ? static_cast<int>(ex.gu_code) : 0;
    const int dn_slot = (ex.down_kind == StorageKind::Packed) ? static_cast<int>(ex.down_code) : 0;
    const int gpos = atomicAdd(&gu_counts[gu_slot], 1);
    gu_cells[gu_slot * n_cells + gpos] = c;
    const int dpos = atomicAdd(&down_counts[dn_slot], 1);
    down_cells[dn_slot * n_cells + dpos] = c;
  }
}

// Zero-D2H-sync GPU expert grouping for batched M > 1 MoE (histogram -> prefix sum -> cell scatter -> chunk emit).
// Emits `(expert_id, off, cnt)` work items per code slot with `1 <= cnt <= g_max` (at most `n_cells` groups/slot).
__global__ __launch_bounds__(256, 1) void k_fitq2_moe_group_experts(
    const Fitq2ExpertDesc* __restrict__ experts, int n_experts,
    const int32_t* __restrict__ topk_ids, int n_cells,
    int gu_gmax, int dn_gmax,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_cursor,
    int32_t* __restrict__ sorted_cells,
    int32_t* __restrict__ gu_n_grps,
    int32_t* __restrict__ gu_grp_exp,
    int32_t* __restrict__ gu_grp_off,
    int32_t* __restrict__ gu_grp_cnt,
    int32_t* __restrict__ dn_n_grps,
    int32_t* __restrict__ dn_grp_exp,
    int32_t* __restrict__ dn_grp_off,
    int32_t* __restrict__ dn_grp_cnt) {
  __shared__ int32_t sm_warp_tot[8];
  __shared__ int32_t sm_carry;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 16) {
    gu_n_grps[tid] = 0;
    dn_n_grps[tid] = 0;
  }
  for (int e = tid; e < n_experts; e += 256) {
    exp_counts[e] = 0;
  }
  if (tid == 0) sm_carry = 0;
  __syncthreads();

  // 1. Histogram VRAM-resident cells by expert_id.
  for (int c = tid; c < n_cells; c += 256) {
    const int e = topk_ids[c];
    if (e >= 0 && e < n_experts && experts[e].in_vram) {
      atomicAdd(&exp_counts[e], 1);
    }
  }
  __syncthreads();

  // 2. Exclusive prefix sum over exp_counts[0..n_experts-1] in 256-expert tiles.
  for (int base = 0; base < n_experts; base += 256) {
    const int e = base + tid;
    const int32_t val = (e < n_experts) ? exp_counts[e] : 0;
    int32_t x = val;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int32_t u = __shfl_up_sync(0xffffffffu, x, d);
      if ((tid & 31) >= d) x += u;
    }
    if ((tid & 31) == 31) sm_warp_tot[tid >> 5] = x;
    __syncthreads();

    if (tid < 8) {
      int32_t w = sm_warp_tot[tid];
      #pragma unroll
      for (int d = 1; d < 8; d <<= 1) {
        const int32_t u = __shfl_up_sync(0xffu, w, d);
        if (tid >= d) w += u;
      }
      sm_warp_tot[tid] = w;
    }
    __syncthreads();

    const int32_t warp_base = ((tid >> 5) > 0) ? sm_warp_tot[(tid >> 5) - 1] : 0;
    const int32_t excl = sm_carry + warp_base + (x - val);
    if (e < n_experts) {
      exp_offsets[e] = excl;
      exp_cursor[e] = excl;
    }
    __syncthreads();
    if (tid == 0) sm_carry += sm_warp_tot[7];
    __syncthreads();
  }

  // 3. Scatter VRAM cells contiguously by expert_id.
  for (int c = tid; c < n_cells; c += 256) {
    const int e = topk_ids[c];
    if (e >= 0 && e < n_experts && experts[e].in_vram) {
      const int32_t pos = atomicAdd(&exp_cursor[e], 1);
      sorted_cells[pos] = c;
    }
  }
  __syncthreads();

  // 4. Chunk each active expert into work groups of <= gu_gmax / dn_gmax cells per code slot.
  for (int e = tid; e < n_experts; e += 256) {
    const int32_t cnt = exp_counts[e];
    if (cnt <= 0) continue;
    const Fitq2ExpertDesc& ex = experts[e];
    const int gu_slot = (ex.gu_kind == StorageKind::Packed) ? static_cast<int>(ex.gu_code) : 0;
    const int dn_slot = (ex.down_kind == StorageKind::Packed) ? static_cast<int>(ex.down_code) : 0;
    const int32_t off0 = exp_offsets[e];

    const int gu_chunks = (cnt + gu_gmax - 1) / gu_gmax;
    const int32_t gu_g0 = atomicAdd(&gu_n_grps[gu_slot], gu_chunks);
    for (int k = 0; k < gu_chunks; ++k) {
      const int32_t idx = gu_slot * n_cells + gu_g0 + k;
      gu_grp_exp[idx] = e;
      gu_grp_off[idx] = off0 + k * gu_gmax;
      gu_grp_cnt[idx] = min(gu_gmax, cnt - k * gu_gmax);
    }

    const int dn_chunks = (cnt + dn_gmax - 1) / dn_gmax;
    const int32_t dn_g0 = atomicAdd(&dn_n_grps[dn_slot], dn_chunks);
    for (int k = 0; k < dn_chunks; ++k) {
      const int32_t idx = dn_slot * n_cells + dn_g0 + k;
      dn_grp_exp[idx] = e;
      dn_grp_off[idx] = off0 + k * dn_gmax;
      dn_grp_cnt[idx] = min(dn_gmax, cnt - k * dn_gmax);
    }
  }
}

// Single-token / small-cell 4-warp Split-K GateUp+SwiGLU (1 tr_i tile per CTA x n_cells, 0 global atomics!).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_gate_up_m1_splitk(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids, int top_k,
    const int32_t* __restrict__ gu_counts,
    const int32_t* __restrict__ gu_cells, int n_cells,
    const int8_t* __restrict__ x_a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_a,
    int H, int I, int b_a8, float swiglu_limit,
    float* __restrict__ d_moe_mid) {
  constexpr int kSlot = static_cast<int>(CODE);
  if (static_cast<int>(blockIdx.y) >= gu_counts[kSlot]) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int32_t c2 = static_cast<int32_t>(spec.c256) / 128;

  __shared__ uint32_t sm_tiles[4][2][W];
  __shared__ float sm_g[4][16];
  __shared__ float sm_u[4][16];

  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tr_i = I >> 4;
  const int tr_2i = tr_i << 1;
  const int nt = static_cast<int>(blockIdx.x);
  if (nt >= tr_i) return;

  const int cell = gu_cells[kSlot * n_cells + blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];

  const int r_in = lane & 15;
  const int half = lane >> 4;
  const int n_blocks = H / b_a8;
  const int tiles_per_blk = b_a8 >> 4;

  const int8_t* a_row = x_a8 + static_cast<size_t>(tok) * H;
  const float* sc_row = x_scale + static_cast<size_t>(tok) * n_blocks;
  const int32_t* sa_row = x_sum_a + static_cast<size_t>(tok) * n_blocks;
  const bool fused = (ex.fused_gate_up != 0);
  const int stride_tiles = fused ? tr_2i : tr_i;
  const size_t kt_stride = static_cast<size_t>(stride_tiles) * static_cast<size_t>(W);
  const size_t nt_off = static_cast<size_t>(nt) * static_cast<size_t>(W);
  const uint32_t* g_base = ex.d_gu_streams + nt_off;
  const uint32_t* u_base = (fused ? (ex.d_gu_streams + static_cast<size_t>(tr_i) * static_cast<size_t>(W)) : ex.d_up_streams) + nt_off;
  const float* g_srow = ex.d_gu_s_row;
  const float* u_srow = fused ? (ex.d_gu_s_row + I) : ex.d_up_s_row;
  const float g_unit = ex.gu_unit;
  const float u_unit = fused ? ex.gu_unit : ex.up_unit;

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  if (warp_id < n_blocks) {
    const int kt_first = warp_id * tiles_per_blk;
    d_store_tile_u2<CODE>(sm_tiles[warp_id][0], d_prefetch_tile_u2<CODE>(g_base + static_cast<size_t>(kt_first) * kt_stride, lane), lane);
    __syncwarp();

    for (int bi = warp_id; bi < n_blocks; bi += 4) {
      int g_blk = 0;
      int u_blk = 0;
      const int kt0 = bi * tiles_per_blk;
      for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
        const int kt = kt0 + t_off;
        const size_t off = static_cast<size_t>(kt) * kt_stride;
        const uint2 a2 = __ldg(reinterpret_cast<const uint2*>(a_row + (kt << 4)) + half);

        // Prefetch Up(kt) while decoding & running dp4a on Gate(kt) from sm[0].
        const uint2 pref_u = d_prefetch_tile_u2<CODE>(u_base + off, lane);
        uint32_t q0, q1;
        d_decode_lane_2quads<CODE>(sm_tiles[warp_id][0], r_in, half, q0, q1);
        g_blk = dp4a_u8_s8(q0, a2.x, g_blk);
        g_blk = dp4a_u8_s8(q1, a2.y, g_blk);

        d_store_tile_u2<CODE>(sm_tiles[warp_id][1], pref_u, lane);
        __syncwarp();

        int next_kt = -1;
        if (t_off + 1 < tiles_per_blk) next_kt = kt + 1;
        else if (bi + 4 < n_blocks) next_kt = (bi + 4) * tiles_per_blk;

        // Prefetch Gate(next_kt) while decoding & running dp4a on Up(kt) from sm[1].
        uint2 pref_g = make_uint2(0u, 0u);
        if (next_kt >= 0) {
          pref_g = d_prefetch_tile_u2<CODE>(g_base + static_cast<size_t>(next_kt) * kt_stride, lane);
        }
        d_decode_lane_2quads<CODE>(sm_tiles[warp_id][1], r_in, half, q0, q1);
        u_blk = dp4a_u8_s8(q0, a2.x, u_blk);
        u_blk = dp4a_u8_s8(q1, a2.y, u_blk);

        if (next_kt >= 0) {
          d_store_tile_u2<CODE>(sm_tiles[warp_id][0], pref_g, lane);
          __syncwarp();
        }
      }
      const int g_dot = g_blk + __shfl_xor_sync(0xffffffffu, g_blk, 16);
      const int u_dot = u_blk + __shfl_xor_sync(0xffffffffu, u_blk, 16);
      const int32_t sa = __ldg(&sa_row[bi]);
      const float xsc = __ldg(&sc_row[bi]) * 0.5f;
      g_acc += static_cast<float>(2 * g_dot - c2 * sa) * xsc;
      u_acc += static_cast<float>(2 * u_dot - c2 * sa) * xsc;
    }
  }

  if (half == 0) {
    sm_g[warp_id][r_in] = g_acc;
    sm_u[warp_id][r_in] = u_acc;
  }
  __syncthreads();

  if (warp_id == 0 && half == 0) {
    const int row = (nt << 4) + r_in;
    const float g = (sm_g[0][r_in] + sm_g[1][r_in] + sm_g[2][r_in] + sm_g[3][r_in]) * (__ldg(&g_srow[row]) * g_unit);
    const float u = (sm_u[0][r_in] + sm_u[1][r_in] + sm_u[2][r_in] + sm_u[3][r_in]) * (__ldg(&u_srow[row]) * u_unit);
    d_moe_mid[static_cast<size_t>(cell) * I + row] = d_apply_swiglu(g, u, swiglu_limit);
  }
}

// Grouped multi-token GateUp+SwiGLU (dp4a, G_MAX = 8): loads & decodes each FITQ tile ONCE for up to 8 tokens.
template <Fitq2Code CODE, int G_MAX>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_gate_up_grouped(
    const Fitq2ExpertDesc* __restrict__ experts, int top_k,
    const int32_t* __restrict__ sorted_cells,
    const int32_t* __restrict__ gu_n_grps,
    const int32_t* __restrict__ gu_grp_exp,
    const int32_t* __restrict__ gu_grp_off,
    const int32_t* __restrict__ gu_grp_cnt, int n_cells,
    const int8_t* __restrict__ x_a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_a,
    int H, int I, int b_a8, float swiglu_limit,
    float* __restrict__ d_moe_mid) {
  constexpr int kSlot = static_cast<int>(CODE);
  const int n_grps = gu_n_grps[kSlot];
  if (static_cast<int>(blockIdx.y) >= n_grps) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int32_t c2 = static_cast<int32_t>(spec.c256) / 128;

  __shared__ uint32_t sm_tiles[4][48];
  __shared__ __align__(16) uint32_t sm_a8[G_MAX][4];
  __shared__ int32_t sm_cells[G_MAX];
  __shared__ int32_t sm_toks[G_MAX];
  __shared__ float sm_xsc[G_MAX];
  __shared__ int32_t sm_xsa[G_MAX];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_i = I >> 4;
  const int tr_2i = tr_i << 1;
  if (static_cast<int>(blockIdx.x) * 4 >= tr_i) return;

  const int nt = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const bool valid_nt = (nt < tr_i);
  const int r_in = lane & 15;
  const int half = lane >> 4;
  const int n_blocks = H / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  uint32_t* sm = sm_tiles[warp_id];

  for (int grp = static_cast<int>(blockIdx.y); grp < n_grps; grp += static_cast<int>(gridDim.y)) {
    const int g_idx = kSlot * n_cells + grp;
    const int e = gu_grp_exp[g_idx];
    const int off = gu_grp_off[g_idx];
    const int cnt = gu_grp_cnt[g_idx];
    if (tid < G_MAX) {
      if (tid < cnt) {
        const int c = sorted_cells[off + tid];
        sm_cells[tid] = c;
        sm_toks[tid] = c / top_k;
      } else {
        sm_cells[tid] = 0;
        sm_toks[tid] = 0;
      }
    }
    __syncthreads();

    const Fitq2ExpertDesc& ex = experts[e];
    const bool fused = (ex.fused_gate_up != 0);
    const int stride_tiles = fused ? tr_2i : tr_i;
    const uint32_t* g_base = ex.d_gu_streams;
    const uint32_t* u_base = fused ? (ex.d_gu_streams + static_cast<size_t>(tr_i) * static_cast<size_t>(W)) : ex.d_up_streams;
    const float* g_srow = ex.d_gu_s_row;
    const float* u_srow = fused ? (ex.d_gu_s_row + I) : ex.d_up_s_row;
    const float g_unit = ex.gu_unit;
    const float u_unit = fused ? ex.gu_unit : ex.up_unit;

    float g_acc[G_MAX];
    float u_acc[G_MAX];
    #pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
      g_acc[g] = 0.0f;
      u_acc[g] = 0.0f;
    }

    for (int bi = 0; bi < n_blocks; ++bi) {
      if (tid < G_MAX) {
        if (tid < cnt) {
          const size_t b_idx = static_cast<size_t>(sm_toks[tid]) * n_blocks + bi;
          sm_xsc[tid] = __ldg(&x_scale[b_idx]);
          sm_xsa[tid] = __ldg(&x_sum_a[b_idx]);
        } else {
          sm_xsc[tid] = 0.0f;
          sm_xsa[tid] = 0;
        }
      }

      int g_blk[G_MAX];
      int u_blk[G_MAX];
      #pragma unroll
      for (int g = 0; g < G_MAX; ++g) {
        g_blk[g] = 0;
        u_blk[g] = 0;
      }

      const int kt0 = bi * tiles_per_blk;
      for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
        const int kt = kt0 + t_off;
        if (tid < G_MAX) {
          if (tid < cnt) {
            *reinterpret_cast<uint4*>(sm_a8[tid]) =
                __ldg(reinterpret_cast<const uint4*>(x_a8 + static_cast<size_t>(sm_toks[tid]) * H + (kt << 4)));
          } else {
            *reinterpret_cast<uint4*>(sm_a8[tid]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        __syncthreads();

        if (valid_nt) {
          const size_t tile_off = (static_cast<size_t>(kt) * stride_tiles + nt) * static_cast<size_t>(W);
          d_load_tile_smem<CODE>(g_base + tile_off, sm, lane);
          uint32_t q0, q1;
          d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);
          #pragma unroll
          for (int g = 0; g < G_MAX; ++g) {
            g_blk[g] = dp4a_u8_s8(q0, sm_a8[g][half * 2 + 0], g_blk[g]);
            g_blk[g] = dp4a_u8_s8(q1, sm_a8[g][half * 2 + 1], g_blk[g]);
          }
          __syncwarp();

          d_load_tile_smem<CODE>(u_base + tile_off, sm, lane);
          d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);
          #pragma unroll
          for (int g = 0; g < G_MAX; ++g) {
            u_blk[g] = dp4a_u8_s8(q0, sm_a8[g][half * 2 + 0], u_blk[g]);
            u_blk[g] = dp4a_u8_s8(q1, sm_a8[g][half * 2 + 1], u_blk[g]);
          }
          __syncwarp();
        }
        if (t_off + 1 < tiles_per_blk) __syncthreads();
      }

      if (valid_nt) {
        #pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
          const int g_dot = g_blk[g] + __shfl_xor_sync(0xffffffffu, g_blk[g], 16);
          const int u_dot = u_blk[g] + __shfl_xor_sync(0xffffffffu, u_blk[g], 16);
          const int64_t sub = c2 * static_cast<int64_t>(sm_xsa[g]);
          const float xsc = sm_xsc[g];
          g_acc[g] += static_cast<float>(2LL * static_cast<int64_t>(g_dot) - sub) * 0.5f * xsc;
          u_acc[g] += static_cast<float>(2LL * static_cast<int64_t>(u_dot) - sub) * 0.5f * xsc;
        }
      }
      if (bi + 1 < n_blocks) __syncthreads();
    }

    if (valid_nt && half == 0) {
      const int row = (nt << 4) + r_in;
      const float g_sc = __ldg(&g_srow[row]) * g_unit;
      const float u_sc = __ldg(&u_srow[row]) * u_unit;
      #pragma unroll
      for (int g = 0; g < G_MAX; ++g) {
        if (g < cnt) {
          d_moe_mid[static_cast<size_t>(sm_cells[g]) * I + row] =
              d_apply_swiglu(g_acc[g] * g_sc, u_acc[g] * u_sc, swiglu_limit);
        }
      }
    }
    __syncthreads();
  }
}

// sm_75+ Grouped Multi-Token INT8 Tensor Core GateUp+SwiGLU (G_MAX = 16, skips 2nd MMA tile when cnt <= 8!).
// 2-stage cp.async (sm_80+) Gate<->Up overlapped pipeline + XOR-swizzled sm_a8 (1 __syncthreads + 1 __syncwarp / K=32).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_gate_up_grouped_imma(
    const Fitq2ExpertDesc* __restrict__ experts, int top_k,
    const int32_t* __restrict__ sorted_cells,
    const int32_t* __restrict__ gu_n_grps,
    const int32_t* __restrict__ gu_grp_exp,
    const int32_t* __restrict__ gu_grp_off,
    const int32_t* __restrict__ gu_grp_cnt, int n_cells,
    const int8_t* __restrict__ x_a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_a,
    int H, int I, int b_a8, float swiglu_limit,
    float* __restrict__ d_moe_mid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int kSlot = static_cast<int>(CODE);
  const int n_grps = gu_n_grps[kSlot];
  if (static_cast<int>(blockIdx.y) >= n_grps) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr bool kXor128 = (spec.q_max > 127);
  constexpr int32_t c2_eff = static_cast<int32_t>(spec.c256) / 128 - (kXor128 ? 256 : 0);

  __shared__ uint32_t sm_tiles[2][4][2 * W];
  __shared__ __align__(16) uint32_t sm_a8[2][16][8];
  __shared__ int32_t sm_cells[16];
  __shared__ int32_t sm_toks[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_i = I >> 4;
  const int tr_2i = tr_i << 1;
  if (static_cast<int>(blockIdx.x) * 4 >= tr_i) return;

  const int nt = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const bool valid_nt = (nt < tr_i);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int g_sw0 = ((g >> 2) & 1) << 2;
  const int g_sw1 = g_sw0 ^ 4;
  const int n_blocks = H / b_a8;
  const int steps_per_blk = b_a8 >> 5;
  const int total_steps = H >> 5;

  for (int grp = static_cast<int>(blockIdx.y); grp < n_grps; grp += static_cast<int>(gridDim.y)) {
    const int g_idx = kSlot * n_cells + grp;
    const int e = gu_grp_exp[g_idx];
    const int off = gu_grp_off[g_idx];
    const int cnt = gu_grp_cnt[g_idx];
    const bool has_hi = (cnt > 8);
    if (tid < 16) {
      if (tid < cnt) {
        const int c = sorted_cells[off + tid];
        sm_cells[tid] = c;
        sm_toks[tid] = c / top_k;
      } else {
        sm_cells[tid] = 0;
        sm_toks[tid] = 0;
      }
    }
    __syncthreads();

    const Fitq2ExpertDesc& ex = experts[e];
    const bool fused = (ex.fused_gate_up != 0);
    const int stride_tiles = fused ? tr_2i : tr_i;
    const size_t kt_stride = static_cast<size_t>(stride_tiles) * static_cast<size_t>(W);
    const size_t nt_off = static_cast<size_t>(nt) * static_cast<size_t>(W);
    const uint32_t* g_base = ex.d_gu_streams + nt_off;
    const uint32_t* u_base = (fused ? (ex.d_gu_streams + static_cast<size_t>(tr_i) * static_cast<size_t>(W)) : ex.d_up_streams) + nt_off;
    const float* g_srow = ex.d_gu_s_row;
    const float* u_srow = fused ? (ex.d_gu_s_row + I) : ex.d_up_s_row;
    const float g_unit = ex.gu_unit;
    const float u_unit = fused ? ex.gu_unit : ex.up_unit;

    float g_facc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float u_facc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    int32_t g_iacc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    int32_t u_iacc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

    auto stage_a_and_gate = [&](int a_stg, int step_idx) {
      const int kt = step_idx << 1;
      if (tid < 32) {
        const int ml = tid >> 1;
        const int ch = tid & 1;
        const int sw_col = (ch ^ ((ml >> 2) & 1)) << 2;
        uint32_t* dst = &sm_a8[a_stg][ml][sw_col];
        if (ml < cnt) {
          const void* src = x_a8 + static_cast<size_t>(sm_toks[ml]) * H + (kt << 4) + (ch << 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          d_cp_async_ca_16(dst, src);
#else
          *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (valid_nt) {
        const uint32_t* g0 = g_base + static_cast<size_t>(kt) * kt_stride;
        d_stage_tile2_smem<CODE>(g0, g0 + kt_stride, sm_tiles[0][warp_id], lane);
      }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      d_cp_async_commit();
#endif
    };

    stage_a_and_gate(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    d_cp_async_wait0();
#endif
    __syncthreads();

    int bi = 0;
    int s_in_blk = 0;
    for (int step = 0; step < total_steps; ++step) {
      const int cur_a = step & 1;
      const int nxt_a = cur_a ^ 1;
      const int kt = step << 1;
      const bool has_next = (step + 1 < total_steps);

      // Stage Up(step) into sm_tiles[1] asynchronously while computing Gate(step) from sm_tiles[0].
      if (valid_nt) {
        const uint32_t* u0 = u_base + static_cast<size_t>(kt) * kt_stride;
        d_stage_tile2_smem<CODE>(u0, u0 + kt_stride, sm_tiles[1][warp_id], lane);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        d_cp_async_commit();
#endif
      }

      int32_t b0_lo = 0, b1_lo = 0, b0_hi = 0, b1_hi = 0;
      if (valid_nt) {
        b0_lo = static_cast<int32_t>(sm_a8[cur_a][g][g_sw0 + t]);
        b1_lo = static_cast<int32_t>(sm_a8[cur_a][g][g_sw1 + t]);
        if (has_hi) {
          b0_hi = static_cast<int32_t>(sm_a8[cur_a][8 + g][g_sw0 + t]);
          b1_hi = static_cast<int32_t>(sm_a8[cur_a][8 + g][g_sw1 + t]);
        }
        int32_t a0, a1, a2, a3;
        d_decode_tile_mma_a<CODE>(sm_tiles[0][warp_id], lane, a0, a1);
        d_decode_tile_mma_a<CODE>(sm_tiles[0][warp_id] + W, lane, a2, a3);
        vx::gpu::mma_m16n8k32_s32_s8(
            g_iacc[0][0], g_iacc[0][1], g_iacc[0][2], g_iacc[0][3], a0, a1, a2, a3, b0_lo, b1_lo);
        if (has_hi) {
          vx::gpu::mma_m16n8k32_s32_s8(
              g_iacc[1][0], g_iacc[1][1], g_iacc[1][2], g_iacc[1][3], a0, a1, a2, a3, b0_hi, b1_hi);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        d_cp_async_wait0();
#endif
        __syncwarp();
      }

      // Stage next step's a8 (into nxt_a) + Gate (into sm_tiles[0]) while computing Up(step) from sm_tiles[1].
      if (has_next) {
        stage_a_and_gate(nxt_a, step + 1);
      }

      if (valid_nt) {
        int32_t a0, a1, a2, a3;
        d_decode_tile_mma_a<CODE>(sm_tiles[1][warp_id], lane, a0, a1);
        d_decode_tile_mma_a<CODE>(sm_tiles[1][warp_id] + W, lane, a2, a3);
        vx::gpu::mma_m16n8k32_s32_s8(
            u_iacc[0][0], u_iacc[0][1], u_iacc[0][2], u_iacc[0][3], a0, a1, a2, a3, b0_lo, b1_lo);
        if (has_hi) {
          vx::gpu::mma_m16n8k32_s32_s8(
              u_iacc[1][0], u_iacc[1][1], u_iacc[1][2], u_iacc[1][3], a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      ++s_in_blk;
      if (s_in_blk == steps_per_blk) {
        if (valid_nt) {
          #pragma unroll
          for (int tm = 0; tm < 2; ++tm) {
            if (tm == 0 || has_hi) {
              const int c0 = tm * 8 + (t << 1);
              const int c1 = c0 + 1;
              float sc0 = 0.0f, sc1 = 0.0f;
              int32_t sub0 = 0, sub1 = 0;
              if (c0 < cnt) {
                const size_t b_idx0 = static_cast<size_t>(sm_toks[c0]) * n_blocks + bi;
                sc0 = __ldg(&x_scale[b_idx0]) * 0.5f;
                sub0 = c2_eff * __ldg(&x_sum_a[b_idx0]);
              }
              if (c1 < cnt) {
                const size_t b_idx1 = static_cast<size_t>(sm_toks[c1]) * n_blocks + bi;
                sc1 = __ldg(&x_scale[b_idx1]) * 0.5f;
                sub1 = c2_eff * __ldg(&x_sum_a[b_idx1]);
              }
              g_facc[tm][0] += static_cast<float>(2 * g_iacc[tm][0] - sub0) * sc0;
              g_facc[tm][1] += static_cast<float>(2 * g_iacc[tm][1] - sub1) * sc1;
              g_facc[tm][2] += static_cast<float>(2 * g_iacc[tm][2] - sub0) * sc0;
              g_facc[tm][3] += static_cast<float>(2 * g_iacc[tm][3] - sub1) * sc1;
              u_facc[tm][0] += static_cast<float>(2 * u_iacc[tm][0] - sub0) * sc0;
              u_facc[tm][1] += static_cast<float>(2 * u_iacc[tm][1] - sub1) * sc1;
              u_facc[tm][2] += static_cast<float>(2 * u_iacc[tm][2] - sub0) * sc0;
              u_facc[tm][3] += static_cast<float>(2 * u_iacc[tm][3] - sub1) * sc1;
              g_iacc[tm][0] = 0; g_iacc[tm][1] = 0; g_iacc[tm][2] = 0; g_iacc[tm][3] = 0;
              u_iacc[tm][0] = 0; u_iacc[tm][1] = 0; u_iacc[tm][2] = 0; u_iacc[tm][3] = 0;
            }
          }
        }
        s_in_blk = 0;
        ++bi;
      }

      if (has_next) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        d_cp_async_wait0();
#endif
        __syncthreads();
      }
    }

    if (valid_nt) {
      const int r0 = (nt << 4) + g;
      const int r1 = r0 + 8;
      const float g_sc0 = __ldg(&g_srow[r0]) * g_unit;
      const float g_sc1 = __ldg(&g_srow[r1]) * g_unit;
      const float u_sc0 = __ldg(&u_srow[r0]) * u_unit;
      const float u_sc1 = __ldg(&u_srow[r1]) * u_unit;
      #pragma unroll
      for (int tm = 0; tm < 2; ++tm) {
        if (tm == 0 || has_hi) {
          const int idx0 = tm * 8 + (t << 1);
          const int idx1 = idx0 + 1;
          if (idx0 < cnt) {
            const size_t c_base = static_cast<size_t>(sm_cells[idx0]) * I;
            d_moe_mid[c_base + r0] = d_apply_swiglu(g_facc[tm][0] * g_sc0, u_facc[tm][0] * u_sc0, swiglu_limit);
            d_moe_mid[c_base + r1] = d_apply_swiglu(g_facc[tm][2] * g_sc1, u_facc[tm][2] * u_sc1, swiglu_limit);
          }
          if (idx1 < cnt) {
            const size_t c_base = static_cast<size_t>(sm_cells[idx1]) * I;
            d_moe_mid[c_base + r0] = d_apply_swiglu(g_facc[tm][1] * g_sc0, u_facc[tm][1] * u_sc0, swiglu_limit);
            d_moe_mid[c_base + r1] = d_apply_swiglu(g_facc[tm][3] * g_sc1, u_facc[tm][3] * u_sc1, swiglu_limit);
          }
        }
      }
    }
    __syncthreads();
  }
#else
  (void)experts; (void)top_k; (void)sorted_cells; (void)gu_n_grps;
  (void)gu_grp_exp; (void)gu_grp_off; (void)gu_grp_cnt; (void)n_cells;
  (void)x_a8; (void)x_scale; (void)x_sum_a; (void)H; (void)I; (void)b_a8;
  (void)swiglu_limit; (void)d_moe_mid;
#endif
}

// Volta sm_70 Grouped Multi-Token HMMA.884 Tensor Core GateUp+SwiGLU (G_MAX = 16 -> 1x 16x16 HMMA tile,
// 2x fewer weight loads than G_MAX=8 dp4a, Gate<->Up 2-stage register-prefetched double-buffering, 0 spills).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_gate_up_grouped_hmma_sm70(
    const Fitq2ExpertDesc* __restrict__ experts, int top_k,
    const int32_t* __restrict__ sorted_cells,
    const int32_t* __restrict__ gu_n_grps,
    const int32_t* __restrict__ gu_grp_exp,
    const int32_t* __restrict__ gu_grp_off,
    const int32_t* __restrict__ gu_grp_cnt, int n_cells,
    const int8_t* __restrict__ x_a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_a,
    int H, int I, int b_a8, float swiglu_limit,
    float* __restrict__ d_moe_mid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  constexpr int kSlot = static_cast<int>(CODE);
  const int n_grps = gu_n_grps[kSlot];
  if (static_cast<int>(blockIdx.y) >= n_grps) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr bool kXor128 = (spec.q_max > 127);
  constexpr uint32_t kWSub = kXor128 ? 0x64806480u : 0x64006400u;
  constexpr int32_t c2_eff = static_cast<int32_t>(spec.c256) / 128 - (kXor128 ? 256 : 0);

  __shared__ uint32_t sm_tiles[2][4][W];
  __shared__ __align__(16) uint32_t sm_a8[2][16][4];
  __shared__ int32_t sm_cells[16];
  __shared__ int32_t sm_toks[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_i = I >> 4;
  const int tr_2i = tr_i << 1;
  if (static_cast<int>(blockIdx.x) * 4 >= tr_i) return;

  const int nt = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const bool valid_nt = (nt < tr_i);
  const int q = (lane >> 2) & 3;
  const int qr = q & 1;
  const int qc = q >> 1;
  const int slot = (lane & 3) + ((lane >> 4) << 2);
  const int w_row_in = (qr << 3) + slot;
  const int tok_loc = (qc << 3) + slot;
  const int n_blocks = H / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  const int total_kt = H >> 4;

  for (int grp = static_cast<int>(blockIdx.y); grp < n_grps; grp += static_cast<int>(gridDim.y)) {
    const int g_idx = kSlot * n_cells + grp;
    const int e = gu_grp_exp[g_idx];
    const int off = gu_grp_off[g_idx];
    const int cnt = gu_grp_cnt[g_idx];
    if (tid < 16) {
      if (tid < cnt) {
        const int c = sorted_cells[off + tid];
        sm_cells[tid] = c;
        sm_toks[tid] = c / top_k;
      } else {
        sm_cells[tid] = 0;
        sm_toks[tid] = 0;
      }
    }
    __syncthreads();

    const Fitq2ExpertDesc& ex = experts[e];
    const bool fused = (ex.fused_gate_up != 0);
    const int stride_tiles = fused ? tr_2i : tr_i;
    const size_t kt_stride = static_cast<size_t>(stride_tiles) * static_cast<size_t>(W);
    const size_t nt_off = static_cast<size_t>(nt) * static_cast<size_t>(W);
    const uint32_t* g_base = ex.d_gu_streams + nt_off;
    const uint32_t* u_base = (fused ? (ex.d_gu_streams + static_cast<size_t>(tr_i) * static_cast<size_t>(W)) : ex.d_up_streams) + nt_off;
    const float* g_srow = ex.d_gu_s_row;
    const float* u_srow = fused ? (ex.d_gu_s_row + I) : ex.d_up_s_row;
    const float g_unit = ex.gu_unit;
    const float u_unit = fused ? ex.gu_unit : ex.up_unit;

    float g_facc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_facc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float g_bacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_bacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Prologue: load kt=0 a8 into sm_a8[0] and Gate(0) into sm_tiles[0].
    if (tid < 16) {
      *reinterpret_cast<uint4*>(sm_a8[0][tid]) =
          (tid < cnt) ? __ldg(reinterpret_cast<const uint4*>(x_a8 + static_cast<size_t>(sm_toks[tid]) * H))
                      : make_uint4(0u, 0u, 0u, 0u);
    }
    if (valid_nt) {
      d_store_tile_u2<CODE>(sm_tiles[0][warp_id], d_prefetch_tile_u2<CODE>(g_base, lane), lane);
    }
    __syncthreads();

    int bi = 0;
    int t_off = 0;
    for (int kt = 0; kt < total_kt; ++kt) {
      const int cur_a = kt & 1;
      const int nxt_a = cur_a ^ 1;
      const bool has_next = (kt + 1 < total_kt);

      // Prefetch Up(kt) into regs while decoding & running HMMA on Gate(kt).
      uint2 pref_u = make_uint2(0u, 0u);
      if (valid_nt) {
        pref_u = d_prefetch_tile_u2<CODE>(u_base + static_cast<size_t>(kt) * kt_stride, lane);
      }

      uint32_t xb0 = 0, xb1 = 0, xb2 = 0, xb3 = 0, xb4 = 0, xb5 = 0, xb6 = 0, xb7 = 0;
      if (valid_nt) {
        const uint4 a16 = *reinterpret_cast<const uint4*>(sm_a8[cur_a][tok_loc]);
        d_u8x4_to_h2x2_sub(a16.x ^ 0x80808080u, 0x64806480u, xb0, xb1);
        d_u8x4_to_h2x2_sub(a16.y ^ 0x80808080u, 0x64806480u, xb2, xb3);
        d_u8x4_to_h2x2_sub(a16.z ^ 0x80808080u, 0x64806480u, xb4, xb5);
        d_u8x4_to_h2x2_sub(a16.w ^ 0x80808080u, 0x64806480u, xb6, xb7);

        uint32_t q_lo, q_hi;
        d_decode_lane_2quads<CODE>(sm_tiles[0][warp_id], w_row_in, qc, q_lo, q_hi);
        const uint32_t p_lo = __shfl_xor_sync(0xffffffffu, q_lo, 8);
        const uint32_t p_hi = __shfl_xor_sync(0xffffffffu, q_hi, 8);
        uint32_t wa0, wa1;
        d_u8x4_to_h2x2_sub(qc ? p_lo : q_lo, kWSub, wa0, wa1);
        d_hmma_m8n8k4_f32(g_bacc, wa0, wa1, xb0, xb1);
        d_u8x4_to_h2x2_sub(qc ? p_hi : q_hi, kWSub, wa0, wa1);
        d_hmma_m8n8k4_f32(g_bacc, wa0, wa1, xb2, xb3);
        d_u8x4_to_h2x2_sub(qc ? q_lo : p_lo, kWSub, wa0, wa1);
        d_hmma_m8n8k4_f32(g_bacc, wa0, wa1, xb4, xb5);
        d_u8x4_to_h2x2_sub(qc ? q_hi : p_hi, kWSub, wa0, wa1);
        d_hmma_m8n8k4_f32(g_bacc, wa0, wa1, xb6, xb7);

        d_store_tile_u2<CODE>(sm_tiles[1][warp_id], pref_u, lane);
        __syncwarp();
      }

      // Prefetch next kt's a8 + Gate(kt+1) while running HMMA on Up(kt) (reusing xb0..xb7 in regs!).
      uint4 pref_a = make_uint4(0u, 0u, 0u, 0u);
      uint2 pref_g = make_uint2(0u, 0u);
      if (has_next) {
        const int nkt = kt + 1;
        if (tid < 16 && tid < cnt) {
          pref_a = __ldg(reinterpret_cast<const uint4*>(x_a8 + static_cast<size_t>(sm_toks[tid]) * H + (nkt << 4)));
        }
        if (valid_nt) {
          pref_g = d_prefetch_tile_u2<CODE>(g_base + static_cast<size_t>(nkt) * kt_stride, lane);
        }
      }

      if (valid_nt) {
        uint32_t q_lo, q_hi;
        d_decode_lane_2quads<CODE>(sm_tiles[1][warp_id], w_row_in, qc, q_lo, q_hi);
        const uint32_t p_lo = __shfl_xor_sync(0xffffffffu, q_lo, 8);
        const uint32_t p_hi = __shfl_xor_sync(0xffffffffu, q_hi, 8);
        uint32_t wa0, wa1;
        d_u8x4_to_h2x2_sub(qc ? p_lo : q_lo, kWSub, wa0, wa1);
        d_hmma_m8n8k4_f32(u_bacc, wa0, wa1, xb0, xb1);
        d_u8x4_to_h2x2_sub(qc ? p_hi : q_hi, kWSub, wa0, wa1);
        d_hmma_m8n8k4_f32(u_bacc, wa0, wa1, xb2, xb3);
        d_u8x4_to_h2x2_sub(qc ? q_lo : p_lo, kWSub, wa0, wa1);
        d_hmma_m8n8k4_f32(u_bacc, wa0, wa1, xb4, xb5);
        d_u8x4_to_h2x2_sub(qc ? q_hi : p_hi, kWSub, wa0, wa1);
        d_hmma_m8n8k4_f32(u_bacc, wa0, wa1, xb6, xb7);
      }

      ++t_off;
      if (t_off == tiles_per_blk) {
        if (valid_nt) {
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c_loc = (qc << 3) + (lane & 2) + (i & 1) + (i & 4);
            if (c_loc < cnt) {
              const size_t b_idx = static_cast<size_t>(sm_toks[c_loc]) * n_blocks + bi;
              const int32_t sub = c2_eff * __ldg(&x_sum_a[b_idx]);
              const float xsc = __ldg(&x_scale[b_idx]) * 0.5f;
              g_facc[i] += static_cast<float>(2 * static_cast<int32_t>(g_bacc[i]) - sub) * xsc;
              u_facc[i] += static_cast<float>(2 * static_cast<int32_t>(u_bacc[i]) - sub) * xsc;
            }
            g_bacc[i] = 0.0f;
            u_bacc[i] = 0.0f;
          }
        }
        t_off = 0;
        ++bi;
      }

      if (has_next) {
        if (tid < 16) *reinterpret_cast<uint4*>(sm_a8[nxt_a][tid]) = pref_a;
        if (valid_nt) d_store_tile_u2<CODE>(sm_tiles[0][warp_id], pref_g, lane);
        __syncthreads();
      }
    }

    if (valid_nt) {
      const int r0 = (nt << 4) + (qr << 3) + (lane & 1) + ((lane >> 4) << 2);
      const float g_sc0 = __ldg(&g_srow[r0]) * g_unit;
      const float g_sc2 = __ldg(&g_srow[r0 + 2]) * g_unit;
      const float u_sc0 = __ldg(&u_srow[r0]) * u_unit;
      const float u_sc2 = __ldg(&u_srow[r0 + 2]) * u_unit;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c_loc = (qc << 3) + (lane & 2) + (i & 1) + (i & 4);
        if (c_loc < cnt) {
          const int row = r0 + (i & 2);
          const float gv = g_facc[i] * ((i & 2) ? g_sc2 : g_sc0);
          const float uv = u_facc[i] * ((i & 2) ? u_sc2 : u_sc0);
          d_moe_mid[static_cast<size_t>(sm_cells[c_loc]) * I + row] = d_apply_swiglu(gv, uv, swiglu_limit);
        }
      }
    }
    __syncthreads();
  }
#else
  (void)experts; (void)top_k; (void)sorted_cells; (void)gu_n_grps;
  (void)gu_grp_exp; (void)gu_grp_off; (void)gu_grp_cnt; (void)n_cells;
  (void)x_a8; (void)x_scale; (void)x_sum_a; (void)H; (void)I; (void)b_a8;
  (void)swiglu_limit; (void)d_moe_mid;
#endif
}

// Fused gate_up [2*I, H] + SwiGLU (or clamped SwiGLU) -> d_moe_mid[c, I] for one Fitq2Code bucket.
// 2-stage register-prefetched Gate<->Up overlapped pipeline (zero D2H sync).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_gate_up_fused(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids, int top_k,
    const int32_t* __restrict__ gu_counts,
    const int32_t* __restrict__ gu_cells, int n_cells,
    const int8_t* __restrict__ x_a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_a,
    int H, int I, int b_a8, float swiglu_limit,
    float* __restrict__ d_moe_mid) {
  constexpr int kSlot = static_cast<int>(CODE);
  if (static_cast<int>(blockIdx.y) >= gu_counts[kSlot]) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int32_t c2 = static_cast<int32_t>(spec.c256) / 128;

  __shared__ uint32_t sm_tiles[4][2][W];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_i = I >> 4;
  const int tr_2i = tr_i << 1;
  const int nt = blockIdx.x * 4 + warp_id;
  if (nt >= tr_i) return;

  const int cell = gu_cells[kSlot * n_cells + blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];

  const int r_in = lane & 15;
  const int half = lane >> 4;
  const int n_blocks = H / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  const int total_kt = H >> 4;

  const int8_t* a_row = x_a8 + static_cast<size_t>(tok) * H;
  const float* sc_row = x_scale + static_cast<size_t>(tok) * n_blocks;
  const int32_t* sa_row = x_sum_a + static_cast<size_t>(tok) * n_blocks;
  const bool fused = (ex.fused_gate_up != 0);
  const int stride_tiles = fused ? tr_2i : tr_i;
  const size_t kt_stride = static_cast<size_t>(stride_tiles) * static_cast<size_t>(W);
  const size_t nt_off = static_cast<size_t>(nt) * static_cast<size_t>(W);
  const uint32_t* g_base = ex.d_gu_streams + nt_off;
  const uint32_t* u_base = (fused ? (ex.d_gu_streams + static_cast<size_t>(tr_i) * static_cast<size_t>(W)) : ex.d_up_streams) + nt_off;
  const float* g_srow = ex.d_gu_s_row;
  const float* u_srow = fused ? (ex.d_gu_s_row + I) : ex.d_up_s_row;
  const float g_unit = ex.gu_unit;
  const float u_unit = fused ? ex.gu_unit : ex.up_unit;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  int g_blk = 0;
  int u_blk = 0;

  d_store_tile_u2<CODE>(sm_tiles[warp_id][0], d_prefetch_tile_u2<CODE>(g_base, lane), lane);
  __syncwarp();

  int bi = 0;
  int t_off = 0;
  for (int kt = 0; kt < total_kt; ++kt) {
    const uint2 a2 = __ldg(reinterpret_cast<const uint2*>(a_row + (kt << 4)) + half);
    const uint2 pref_u = d_prefetch_tile_u2<CODE>(u_base + static_cast<size_t>(kt) * kt_stride, lane);
    uint32_t q0, q1;
    d_decode_lane_2quads<CODE>(sm_tiles[warp_id][0], r_in, half, q0, q1);
    g_blk = dp4a_u8_s8(q0, a2.x, g_blk);
    g_blk = dp4a_u8_s8(q1, a2.y, g_blk);

    d_store_tile_u2<CODE>(sm_tiles[warp_id][1], pref_u, lane);
    __syncwarp();

    uint2 pref_g = make_uint2(0u, 0u);
    if (kt + 1 < total_kt) {
      pref_g = d_prefetch_tile_u2<CODE>(g_base + static_cast<size_t>(kt + 1) * kt_stride, lane);
    }
    d_decode_lane_2quads<CODE>(sm_tiles[warp_id][1], r_in, half, q0, q1);
    u_blk = dp4a_u8_s8(q0, a2.x, u_blk);
    u_blk = dp4a_u8_s8(q1, a2.y, u_blk);

    ++t_off;
    if (t_off == tiles_per_blk) {
      const int g_dot = g_blk + __shfl_xor_sync(0xffffffffu, g_blk, 16);
      const int u_dot = u_blk + __shfl_xor_sync(0xffffffffu, u_blk, 16);
      const int32_t sa = __ldg(&sa_row[bi]);
      const float xsc = __ldg(&sc_row[bi]) * 0.5f;
      g_acc += static_cast<float>(2 * g_dot - c2 * sa) * xsc;
      u_acc += static_cast<float>(2 * u_dot - c2 * sa) * xsc;
      g_blk = 0;
      u_blk = 0;
      t_off = 0;
      ++bi;
    }

    if (kt + 1 < total_kt) {
      d_store_tile_u2<CODE>(sm_tiles[warp_id][0], pref_g, lane);
      __syncwarp();
    }
  }

  if (half == 0) {
    const int row = (nt << 4) + r_in;
    const float g = g_acc * (__ldg(&g_srow[row]) * g_unit);
    const float u = u_acc * (__ldg(&u_srow[row]) * u_unit);
    d_moe_mid[static_cast<size_t>(cell) * I + row] = d_apply_swiglu(g, u, swiglu_limit);
  }
}

// Plain8 fused gate_up + SwiGLU bucket (slot 0).
__global__ __launch_bounds__(128, 4) void k_fitq2_moe_gate_up_plain8(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids, int top_k,
    const int32_t* __restrict__ gu_counts,
    const int32_t* __restrict__ gu_cells, int n_cells,
    const int8_t* __restrict__ x_a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_a,
    int H, int I, int b_a8, float swiglu_limit,
    float* __restrict__ d_moe_mid) {
  (void)n_cells;
  if (static_cast<int>(blockIdx.y) >= gu_counts[0]) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= I) return;

  const int cell = gu_cells[blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];
  const int n_blocks = H / b_a8;
  const bool fused = (ex.fused_gate_up != 0);
  const uint8_t* gw = ex.d_gu_u8 + static_cast<size_t>(row) * H;
  const uint8_t* uw = (fused ? (ex.d_gu_u8 + static_cast<size_t>(I + row) * H)
                             : (ex.d_up_u8 + static_cast<size_t>(row) * H));
  const float* g_srow = ex.d_gu_s_row;
  const float* u_srow = fused ? (ex.d_gu_s_row + I) : ex.d_up_s_row;
  const int8_t* ar = x_a8 + static_cast<size_t>(tok) * H;
  const float* sc_row = x_scale + static_cast<size_t>(tok) * n_blocks;
  const int32_t* sa_row = x_sum_a + static_cast<size_t>(tok) * n_blocks;

  float g_acc = 0.0f, u_acc = 0.0f;
  for (int bi = 0; bi < n_blocks; ++bi) {
    const int c0 = bi * b_a8;
    int32_t gd = 0, ud = 0;
    const uint32_t* gw4 = reinterpret_cast<const uint32_t*>(gw + c0);
    const uint32_t* uw4 = reinterpret_cast<const uint32_t*>(uw + c0);
    const uint32_t* a4 = reinterpret_cast<const uint32_t*>(ar + c0);
    const int n4 = b_a8 >> 2;
    for (int i = lane; i < n4; i += 32) {
      const uint32_t av = a4[i];
      gd = dp4a_u8_s8(gw4[i], av, gd);
      ud = dp4a_u8_s8(uw4[i], av, ud);
    }
    gd = d_warp_sum_i32(gd);
    ud = d_warp_sum_i32(ud);
    if (lane == 0) {
      const int64_t off = 128LL * static_cast<int64_t>(sa_row[bi]);
      g_acc += static_cast<float>(static_cast<int64_t>(gd) - off) * sc_row[bi];
      u_acc += static_cast<float>(static_cast<int64_t>(ud) - off) * sc_row[bi];
    }
  }
  if (lane == 0) {
    const float g = g_acc * g_srow[row];
    const float u = u_acc * u_srow[row];
    d_moe_mid[static_cast<size_t>(cell) * I + row] = d_apply_swiglu(g, u, swiglu_limit);
  }
}

// Grouped multi-token Plain8 GateUp+SwiGLU (processes up to 8 cells per pass; supports any cnt <= 16 with 0 spills).
__global__ __launch_bounds__(128, 4) void k_fitq2_moe_gate_up_plain8_grouped(
    const Fitq2ExpertDesc* __restrict__ experts, int top_k,
    const int32_t* __restrict__ sorted_cells,
    const int32_t* __restrict__ gu_n_grps,
    const int32_t* __restrict__ gu_grp_exp,
    const int32_t* __restrict__ gu_grp_off,
    const int32_t* __restrict__ gu_grp_cnt,
    const int8_t* __restrict__ x_a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_a,
    int H, int I, int b_a8, float swiglu_limit,
    float* __restrict__ d_moe_mid) {
  constexpr int kPass = 8;
  const int n_grps = gu_n_grps[0];
  if (static_cast<int>(blockIdx.y) >= n_grps) return;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (row >= I) return;

  const int n_blocks = H / b_a8;
  const int n4 = b_a8 >> 2;

  for (int grp = static_cast<int>(blockIdx.y); grp < n_grps; grp += static_cast<int>(gridDim.y)) {
    const int e = gu_grp_exp[grp];
    const int off = gu_grp_off[grp];
    const int cnt = gu_grp_cnt[grp];
    const Fitq2ExpertDesc& ex = experts[e];
    const bool fused = (ex.fused_gate_up != 0);
    const uint8_t* gw = ex.d_gu_u8 + static_cast<size_t>(row) * H;
    const uint8_t* uw = fused ? (ex.d_gu_u8 + static_cast<size_t>(I + row) * H)
                              : (ex.d_up_u8 + static_cast<size_t>(row) * H);
    const float g_sc = __ldg(&ex.d_gu_s_row[row]);
    const float u_sc = __ldg(&(fused ? (ex.d_gu_s_row + I) : ex.d_up_s_row)[row]);

    for (int p0 = 0; p0 < cnt; p0 += kPass) {
      const int pcnt = min(kPass, cnt - p0);
      float g_acc[kPass], u_acc[kPass];
      #pragma unroll
      for (int r = 0; r < kPass; ++r) { g_acc[r] = 0.0f; u_acc[r] = 0.0f; }

      for (int bi = 0; bi < n_blocks; ++bi) {
        const int c0 = bi * b_a8;
        int32_t gd[kPass], ud[kPass];
        #pragma unroll
        for (int r = 0; r < kPass; ++r) { gd[r] = 0; ud[r] = 0; }
        const uint32_t* gw4 = reinterpret_cast<const uint32_t*>(gw + c0);
        const uint32_t* uw4 = reinterpret_cast<const uint32_t*>(uw + c0);
        for (int i = lane; i < n4; i += 32) {
          const uint32_t gv = __ldg(gw4 + i);
          const uint32_t uv = __ldg(uw4 + i);
          #pragma unroll
          for (int r = 0; r < kPass; ++r) {
            if (r < pcnt) {
              const int tok = sorted_cells[off + p0 + r] / top_k;
              const uint32_t av = __ldg(reinterpret_cast<const uint32_t*>(x_a8 + static_cast<size_t>(tok) * H + c0) + i);
              gd[r] = dp4a_u8_s8(gv, av, gd[r]);
              ud[r] = dp4a_u8_s8(uv, av, ud[r]);
            }
          }
        }
        #pragma unroll
        for (int r = 0; r < kPass; ++r) {
          if (r < pcnt) {
            const int32_t gs = d_warp_sum_i32(gd[r]);
            const int32_t us = d_warp_sum_i32(ud[r]);
            if (lane == 0) {
              const int tok = sorted_cells[off + p0 + r] / top_k;
              const size_t b_idx = static_cast<size_t>(tok) * n_blocks + bi;
              const int64_t sub = 128LL * static_cast<int64_t>(x_sum_a[b_idx]);
              const float xsc = x_scale[b_idx];
              g_acc[r] += static_cast<float>(static_cast<int64_t>(gs) - sub) * xsc;
              u_acc[r] += static_cast<float>(static_cast<int64_t>(us) - sub) * xsc;
            }
          }
        }
      }
      if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < kPass; ++r) {
          if (r < pcnt) {
            const int cell = sorted_cells[off + p0 + r];
            d_moe_mid[static_cast<size_t>(cell) * I + row] =
                d_apply_swiglu(g_acc[r] * g_sc, u_acc[r] * u_sc, swiglu_limit);
          }
        }
      }
    }
  }
}

// 1-launch fused warp-in-register down_rot_in == 128 FWHT + Block-128 A8 quantization for MoE intermediates.
// Cleanly skips non-VRAM experts and down_rot_in == 1 experts (exact FP32 path). Zero empty I/16 CTAs, zero SMEM!
__global__ __launch_bounds__(128, 4) void k_fitq2_moe_mid_rot128_quant_a8(
    const Fitq2ExpertDesc* __restrict__ experts, int n_experts,
    const int32_t* __restrict__ topk_ids, int n_cells, int I,
    const float* __restrict__ d_moe_mid,
    int8_t* __restrict__ mid_a8, float* __restrict__ mid_scale, int32_t* __restrict__ mid_sum_a) {
  const int n_blocks = I >> 7;
  const int warp_global = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total_warps = n_cells * n_blocks;
  if (warp_global >= total_warps) return;

  const int cell = warp_global / n_blocks;
  const int e = topk_ids[cell];
  if (e < 0 || e >= n_experts) return;
  const Fitq2ExpertDesc& ex = experts[e];
  if (!ex.in_vram || ex.down_rot_in <= 1) return;

  const int bi = warp_global - cell * n_blocks;
  const int c0 = bi << 7;
  const float* xr = d_moe_mid + static_cast<size_t>(cell) * I + c0;
  int8_t* ar = mid_a8 + static_cast<size_t>(cell) * I + c0;

  float v0, v1, v2, v3;
  if ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) {
    const float4 fv = __ldg(reinterpret_cast<const float4*>(xr) + lane);
    v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
  } else {
    const int off = lane << 2;
    v0 = __ldg(xr + off + 0);
    v1 = __ldg(xr + off + 1);
    v2 = __ldg(xr + off + 2);
    v3 = __ldg(xr + off + 3);
  }

  const uint32_t* sig = ex.d_down_sig_in;
  if (sig != nullptr) {
    const uint32_t sw = __ldg(&sig[(c0 >> 5) + (lane >> 3)]);
    const int b0 = (lane & 7) << 2;
    if ((sw >> (b0 + 0)) & 1u) v0 = -v0;
    if ((sw >> (b0 + 1)) & 1u) v1 = -v1;
    if ((sw >> (b0 + 2)) & 1u) v2 = -v2;
    if ((sw >> (b0 + 3)) & 1u) v3 = -v3;
  }

  d_fwht128_warp_in_reg(v0, v1, v2, v3, lane);
  d_quant128_warp_in_reg(v0, v1, v2, v3, lane, ar, &mid_scale[warp_global], &mid_sum_a[warp_global]);
}

// Per-cell down-input FWHT rotation in-place (general fallback for experts with `down_rot_in > 1 && != 128`).
// Grid: (max_blks, min(n_cells, 65535)), dynamic SMEM: max_rot * sizeof(float).
__global__ __launch_bounds__(256, 2) void k_fitq2_moe_mid_rot_in(
    const Fitq2ExpertDesc* __restrict__ experts, int n_experts,
    const int32_t* __restrict__ topk_ids, int n_cells, int I,
    float* __restrict__ d_moe_mid) {
  extern __shared__ float sm[];
  for (int cell = static_cast<int>(blockIdx.y); cell < n_cells; cell += static_cast<int>(gridDim.y)) {
    const int e = topk_ids[cell];
    if (e < 0 || e >= n_experts) continue;
    const Fitq2ExpertDesc& ex = experts[e];
    if (!ex.in_vram || ex.down_rot_in <= 1) continue;

    const int rot = ex.down_rot_in;
    const int n_blks = I / rot;
    const int blk_idx = static_cast<int>(blockIdx.x);
    if (blk_idx >= n_blks) continue;

    const int col0 = blk_idx * rot;
    float* row = d_moe_mid + static_cast<size_t>(cell) * I + col0;
    const uint32_t* sig = ex.d_down_sig_in;

    for (int i = static_cast<int>(threadIdx.x); i < rot; i += static_cast<int>(blockDim.x)) {
      float v = row[i];
      if (sig != nullptr) {
        const int c = col0 + i;
        if ((sig[c >> 5] >> (c & 31)) & 1u) v = -v;
      }
      sm[i] = v;
    }
    __syncthreads();

    d_fwht_smem_inplace(sm, rot);

    const float inv_sqrt = rsqrtf(static_cast<float>(rot));
    for (int i = static_cast<int>(threadIdx.x); i < rot; i += static_cast<int>(blockDim.x)) {
      row[i] = sm[i] * inv_sqrt;
    }
    __syncthreads();
  }
}

// Grouped MoE down projection for one Fitq2Code bucket.
// When `write_tmp == 0`, scales by routing weight and atomicAdds directly into `y_out[tok, H]`.
// When `write_tmp == 1` (used when any expert has `down_rot_out > 1`), writes into `d_down_tmp[cell, H]`.
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_down(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int top_k,
    const int32_t* __restrict__ down_counts,
    const int32_t* __restrict__ down_cells, int n_cells,
    const int8_t* __restrict__ mid_a8,
    const float* __restrict__ mid_scale,
    const int32_t* __restrict__ mid_sum_a,
    const float* __restrict__ mid_f32,
    int H, int I, int b_a8,
    float* __restrict__ y_out,
    float* __restrict__ d_down_tmp,
    int use_tmp_for_rot_out) {
  constexpr int kSlot = static_cast<int>(CODE);
  if (static_cast<int>(blockIdx.y) >= down_counts[kSlot]) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int32_t c2 = static_cast<int32_t>(spec.c256) / 128;
  constexpr float centre = spec.centre;

  __shared__ uint32_t sm_tiles[4][2][W];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_h = H >> 4;
  const int nt = blockIdx.x * 4 + warp_id;
  if (nt >= tr_h) return;

  const int cell = down_cells[kSlot * n_cells + blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];

  const int r_in = lane & 15;
  const int half = lane >> 4;
  const size_t kt_stride = static_cast<size_t>(tr_h) * static_cast<size_t>(W);
  const uint32_t* w_base = ex.d_down_streams + static_cast<size_t>(nt) * static_cast<size_t>(W);
  const float* down_srow = ex.d_down_s_row;
  const float down_unit = ex.down_unit;
  const int down_rot_in = ex.down_rot_in;
  const int down_rot_out = ex.down_rot_out;

  float f_acc = 0.0f;
  if (down_rot_in > 1) {
    const int n_blocks = I / b_a8;
    const int tiles_per_blk = b_a8 >> 4;
    const int total_kt = I >> 4;
    const int8_t* a_row = mid_a8 + static_cast<size_t>(cell) * I;
    const float* sc_row = mid_scale + static_cast<size_t>(cell) * n_blocks;
    const int32_t* sa_row = mid_sum_a + static_cast<size_t>(cell) * n_blocks;

    int cur = 0;
    d_store_tile_u2<CODE>(sm_tiles[warp_id][0], d_prefetch_tile_u2<CODE>(w_base, lane), lane);
    __syncwarp();

    int blk_acc = 0;
    int bi = 0;
    int t_off = 0;
    for (int kt = 0; kt < total_kt; ++kt) {
      uint2 pref = make_uint2(0u, 0u);
      if (kt + 1 < total_kt) {
        pref = d_prefetch_tile_u2<CODE>(w_base + static_cast<size_t>(kt + 1) * kt_stride, lane);
      }
      uint32_t q0, q1;
      d_decode_lane_2quads<CODE>(sm_tiles[warp_id][cur], r_in, half, q0, q1);
      const uint2 a2 = __ldg(reinterpret_cast<const uint2*>(a_row + (kt << 4)) + half);
      blk_acc = dp4a_u8_s8(q0, a2.x, blk_acc);
      blk_acc = dp4a_u8_s8(q1, a2.y, blk_acc);

      ++t_off;
      if (t_off == tiles_per_blk) {
        const int sum_dot = blk_acc + __shfl_xor_sync(0xffffffffu, blk_acc, 16);
        const int32_t centered2 = 2 * sum_dot - c2 * __ldg(&sa_row[bi]);
        f_acc += static_cast<float>(centered2) * (0.5f * __ldg(&sc_row[bi]));
        blk_acc = 0;
        t_off = 0;
        ++bi;
      }

      if (kt + 1 < total_kt) {
        const int nxt = cur ^ 1;
        d_store_tile_u2<CODE>(sm_tiles[warp_id][nxt], pref, lane);
        __syncwarp();
        cur = nxt;
      }
    }
  } else {
    // Exact FP32 activation path when down_rot_in == 1 (normative FORMAT.md §4).
    const int tc_i = I >> 4;
    const float* xr = mid_f32 + static_cast<size_t>(cell) * I;
    for (int kt = 0; kt < tc_i; ++kt) {
      d_load_tile_smem<CODE>(w_base + static_cast<size_t>(kt) * kt_stride, sm_tiles[warp_id][0], lane);
      uint32_t q0, q1;
      d_decode_lane_2quads<CODE>(sm_tiles[warp_id][0], r_in, half, q0, q1);
      const float* xp = xr + (kt << 4) + (half << 3);
      const float4 x0 = *reinterpret_cast<const float4*>(xp);
      const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
      f_acc += (static_cast<float>((q0 >> 0) & 0xFFu) - centre) * x0.x;
      f_acc += (static_cast<float>((q0 >> 8) & 0xFFu) - centre) * x0.y;
      f_acc += (static_cast<float>((q0 >> 16) & 0xFFu) - centre) * x0.z;
      f_acc += (static_cast<float>((q0 >> 24) & 0xFFu) - centre) * x0.w;
      f_acc += (static_cast<float>((q1 >> 0) & 0xFFu) - centre) * x1.x;
      f_acc += (static_cast<float>((q1 >> 8) & 0xFFu) - centre) * x1.y;
      f_acc += (static_cast<float>((q1 >> 16) & 0xFFu) - centre) * x1.z;
      f_acc += (static_cast<float>((q1 >> 24) & 0xFFu) - centre) * x1.w;
      __syncwarp();
    }
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 16);
  }

  if (half == 0) {
    const int row = (nt << 4) + r_in;
    const float val = f_acc * (__ldg(&down_srow[row]) * down_unit);
    if (use_tmp_for_rot_out && down_rot_out > 1) {
      d_down_tmp[static_cast<size_t>(cell) * H + row] = val;
    } else {
      atomicAdd(&y_out[static_cast<size_t>(tok) * H + row], topk_weights[cell] * val);
    }
  }
}

// Single-token / small-cell 4-warp Split-K MoE down projection (2-stage register-prefetched double-buffering).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_down_m1_splitk(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int top_k,
    const int32_t* __restrict__ down_counts,
    const int32_t* __restrict__ down_cells, int n_cells,
    const int8_t* __restrict__ mid_a8,
    const float* __restrict__ mid_scale,
    const int32_t* __restrict__ mid_sum_a,
    const float* __restrict__ mid_f32,
    int H, int I, int b_a8,
    float* __restrict__ y_out,
    float* __restrict__ d_down_tmp,
    int use_tmp_for_rot_out) {
  constexpr int kSlot = static_cast<int>(CODE);
  if (static_cast<int>(blockIdx.y) >= down_counts[kSlot]) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int32_t c2 = static_cast<int32_t>(spec.c256) / 128;
  constexpr float centre = spec.centre;

  __shared__ uint32_t sm_tiles[4][2][W];
  __shared__ float sm_red[4][16];

  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tr_h = H >> 4;
  const int nt = static_cast<int>(blockIdx.x);
  if (nt >= tr_h) return;

  const int cell = down_cells[kSlot * n_cells + blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];

  const int r_in = lane & 15;
  const int half = lane >> 4;
  const size_t kt_stride = static_cast<size_t>(tr_h) * static_cast<size_t>(W);
  const uint32_t* w_base = ex.d_down_streams + static_cast<size_t>(nt) * static_cast<size_t>(W);
  const float* down_srow = ex.d_down_s_row;
  const float down_unit = ex.down_unit;
  const int down_rot_in = ex.down_rot_in;
  const int down_rot_out = ex.down_rot_out;

  float f_acc = 0.0f;
  if (down_rot_in > 1) {
    const int n_blocks = I / b_a8;
    const int tiles_per_blk = b_a8 >> 4;
    const int8_t* a_row = mid_a8 + static_cast<size_t>(cell) * I;
    const float* sc_row = mid_scale + static_cast<size_t>(cell) * n_blocks;
    const int32_t* sa_row = mid_sum_a + static_cast<size_t>(cell) * n_blocks;
    if (warp_id < n_blocks) {
      int cur = 0;
      const int kt_first = warp_id * tiles_per_blk;
      d_store_tile_u2<CODE>(sm_tiles[warp_id][0], d_prefetch_tile_u2<CODE>(w_base + static_cast<size_t>(kt_first) * kt_stride, lane), lane);
      __syncwarp();

      for (int bi = warp_id; bi < n_blocks; bi += 4) {
        int blk_acc = 0;
        const int kt0 = bi * tiles_per_blk;
        for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
          const int kt = kt0 + t_off;
          int next_kt = -1;
          if (t_off + 1 < tiles_per_blk) next_kt = kt + 1;
          else if (bi + 4 < n_blocks) next_kt = (bi + 4) * tiles_per_blk;

          uint2 pref = make_uint2(0u, 0u);
          if (next_kt >= 0) {
            pref = d_prefetch_tile_u2<CODE>(w_base + static_cast<size_t>(next_kt) * kt_stride, lane);
          }

          uint32_t q0, q1;
          d_decode_lane_2quads<CODE>(sm_tiles[warp_id][cur], r_in, half, q0, q1);
          const uint2 a2 = __ldg(reinterpret_cast<const uint2*>(a_row + (kt << 4)) + half);
          blk_acc = dp4a_u8_s8(q0, a2.x, blk_acc);
          blk_acc = dp4a_u8_s8(q1, a2.y, blk_acc);

          if (next_kt >= 0) {
            const int nxt = cur ^ 1;
            d_store_tile_u2<CODE>(sm_tiles[warp_id][nxt], pref, lane);
            __syncwarp();
            cur = nxt;
          }
        }
        const int sum_dot = blk_acc + __shfl_xor_sync(0xffffffffu, blk_acc, 16);
        const int32_t centered2 = 2 * sum_dot - c2 * __ldg(&sa_row[bi]);
        f_acc += static_cast<float>(centered2) * (0.5f * __ldg(&sc_row[bi]));
      }
    }
  } else {
    const int tc_i = I >> 4;
    const float* xr = mid_f32 + static_cast<size_t>(cell) * I;
    for (int kt = warp_id; kt < tc_i; kt += 4) {
      d_load_tile_smem<CODE>(w_base + static_cast<size_t>(kt) * kt_stride, sm_tiles[warp_id][0], lane);
      uint32_t q0, q1;
      d_decode_lane_2quads<CODE>(sm_tiles[warp_id][0], r_in, half, q0, q1);
      const float* xp = xr + (kt << 4) + (half << 3);
      const float4 x0 = *reinterpret_cast<const float4*>(xp);
      const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
      f_acc += (static_cast<float>((q0 >> 0) & 0xFFu) - centre) * x0.x;
      f_acc += (static_cast<float>((q0 >> 8) & 0xFFu) - centre) * x0.y;
      f_acc += (static_cast<float>((q0 >> 16) & 0xFFu) - centre) * x0.z;
      f_acc += (static_cast<float>((q0 >> 24) & 0xFFu) - centre) * x0.w;
      f_acc += (static_cast<float>((q1 >> 0) & 0xFFu) - centre) * x1.x;
      f_acc += (static_cast<float>((q1 >> 8) & 0xFFu) - centre) * x1.y;
      f_acc += (static_cast<float>((q1 >> 16) & 0xFFu) - centre) * x1.z;
      f_acc += (static_cast<float>((q1 >> 24) & 0xFFu) - centre) * x1.w;
      __syncwarp();
    }
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 16);
  }

  if (half == 0) {
    sm_red[warp_id][r_in] = f_acc;
  }
  __syncthreads();

  if (warp_id == 0 && half == 0) {
    const float tot = sm_red[0][r_in] + sm_red[1][r_in] + sm_red[2][r_in] + sm_red[3][r_in];
    const int row = (nt << 4) + r_in;
    const float val = tot * (__ldg(&down_srow[row]) * down_unit);
    if (use_tmp_for_rot_out && down_rot_out > 1) {
      d_down_tmp[static_cast<size_t>(cell) * H + row] = val;
    } else {
      atomicAdd(&y_out[static_cast<size_t>(tok) * H + row], topk_weights[cell] * val);
    }
  }
}

// Grouped multi-token MoE down projection (dp4a, G_MAX = 8): loads & decodes each tile ONCE for up to 8 tokens.
template <Fitq2Code CODE, int G_MAX>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_down_grouped(
    const Fitq2ExpertDesc* __restrict__ experts,
    const float* __restrict__ topk_weights, int top_k,
    const int32_t* __restrict__ sorted_cells,
    const int32_t* __restrict__ dn_n_grps,
    const int32_t* __restrict__ dn_grp_exp,
    const int32_t* __restrict__ dn_grp_off,
    const int32_t* __restrict__ dn_grp_cnt, int n_cells,
    const int8_t* __restrict__ mid_a8,
    const float* __restrict__ mid_scale,
    const int32_t* __restrict__ mid_sum_a,
    const float* __restrict__ mid_f32,
    int H, int I, int b_a8,
    float* __restrict__ y_out,
    float* __restrict__ d_down_tmp,
    int use_tmp_for_rot_out) {
  constexpr int kSlot = static_cast<int>(CODE);
  const int n_grps = dn_n_grps[kSlot];
  if (static_cast<int>(blockIdx.y) >= n_grps) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int32_t c2 = static_cast<int32_t>(spec.c256) / 128;
  constexpr float centre = spec.centre;

  __shared__ uint32_t sm_tiles[4][48];
  __shared__ __align__(16) uint32_t sm_a8[G_MAX][4];
  __shared__ int32_t sm_cells[G_MAX];
  __shared__ int32_t sm_toks[G_MAX];
  __shared__ float sm_wts[G_MAX];
  __shared__ float sm_xsc[G_MAX];
  __shared__ int32_t sm_xsa[G_MAX];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_h = H >> 4;
  if (static_cast<int>(blockIdx.x) * 4 >= tr_h) return;

  const int nt = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const bool valid_nt = (nt < tr_h);
  const int r_in = lane & 15;
  const int half = lane >> 4;
  uint32_t* sm = sm_tiles[warp_id];

  for (int grp = static_cast<int>(blockIdx.y); grp < n_grps; grp += static_cast<int>(gridDim.y)) {
    const int g_idx = kSlot * n_cells + grp;
    const int e = dn_grp_exp[g_idx];
    const int off = dn_grp_off[g_idx];
    const int cnt = dn_grp_cnt[g_idx];
    if (tid < G_MAX) {
      if (tid < cnt) {
        const int c = sorted_cells[off + tid];
        sm_cells[tid] = c;
        sm_toks[tid] = c / top_k;
        sm_wts[tid] = __ldg(&topk_weights[c]);
      } else {
        sm_cells[tid] = 0;
        sm_toks[tid] = 0;
        sm_wts[tid] = 0.0f;
      }
    }
    __syncthreads();

    const Fitq2ExpertDesc& ex = experts[e];
    const uint32_t* streams = ex.d_down_streams;
    const float* down_srow = ex.d_down_s_row;
    const float down_unit = ex.down_unit;
    const int down_rot_in = ex.down_rot_in;
    const int down_rot_out = ex.down_rot_out;

    float f_acc[G_MAX];
    #pragma unroll
    for (int g = 0; g < G_MAX; ++g) f_acc[g] = 0.0f;

    if (down_rot_in > 1) {
      const int n_blocks = I / b_a8;
      const int tiles_per_blk = b_a8 >> 4;
      for (int bi = 0; bi < n_blocks; ++bi) {
        if (tid < G_MAX) {
          if (tid < cnt) {
            const size_t b_idx = static_cast<size_t>(sm_cells[tid]) * n_blocks + bi;
            sm_xsc[tid] = __ldg(&mid_scale[b_idx]);
            sm_xsa[tid] = __ldg(&mid_sum_a[b_idx]);
          } else {
            sm_xsc[tid] = 0.0f;
            sm_xsa[tid] = 0;
          }
        }
        int blk_acc[G_MAX];
        #pragma unroll
        for (int g = 0; g < G_MAX; ++g) blk_acc[g] = 0;

        const int kt0 = bi * tiles_per_blk;
        for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
          const int kt = kt0 + t_off;
          if (tid < G_MAX) {
            if (tid < cnt) {
              *reinterpret_cast<uint4*>(sm_a8[tid]) =
                  __ldg(reinterpret_cast<const uint4*>(mid_a8 + static_cast<size_t>(sm_cells[tid]) * I + (kt << 4)));
            } else {
              *reinterpret_cast<uint4*>(sm_a8[tid]) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
          __syncthreads();

          if (valid_nt) {
            const uint32_t* ptr = streams + (static_cast<size_t>(kt) * tr_h + nt) * static_cast<size_t>(W);
            d_load_tile_smem<CODE>(ptr, sm, lane);
            uint32_t q0, q1;
            d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);
            #pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
              blk_acc[g] = dp4a_u8_s8(q0, sm_a8[g][half * 2 + 0], blk_acc[g]);
              blk_acc[g] = dp4a_u8_s8(q1, sm_a8[g][half * 2 + 1], blk_acc[g]);
            }
            __syncwarp();
          }
          if (t_off + 1 < tiles_per_blk) __syncthreads();
        }

        if (valid_nt) {
          #pragma unroll
          for (int g = 0; g < G_MAX; ++g) {
            const int sum_dot = blk_acc[g] + __shfl_xor_sync(0xffffffffu, blk_acc[g], 16);
            const int64_t centered2 = 2LL * static_cast<int64_t>(sum_dot) - c2 * static_cast<int64_t>(sm_xsa[g]);
            f_acc[g] += static_cast<float>(centered2) * 0.5f * sm_xsc[g];
          }
        }
        if (bi + 1 < n_blocks) __syncthreads();
      }
    } else if (valid_nt) {
      const int tc_i = I >> 4;
      for (int kt = 0; kt < tc_i; ++kt) {
        const uint32_t* ptr = streams + (static_cast<size_t>(kt) * tr_h + nt) * static_cast<size_t>(W);
        d_load_tile_smem<CODE>(ptr, sm, lane);
        uint32_t q0, q1;
        d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);
        const float w0 = static_cast<float>((q0 >> 0) & 0xFFu) - centre;
        const float w1 = static_cast<float>((q0 >> 8) & 0xFFu) - centre;
        const float w2 = static_cast<float>((q0 >> 16) & 0xFFu) - centre;
        const float w3 = static_cast<float>((q0 >> 24) & 0xFFu) - centre;
        const float w4 = static_cast<float>((q1 >> 0) & 0xFFu) - centre;
        const float w5 = static_cast<float>((q1 >> 8) & 0xFFu) - centre;
        const float w6 = static_cast<float>((q1 >> 16) & 0xFFu) - centre;
        const float w7 = static_cast<float>((q1 >> 24) & 0xFFu) - centre;
        #pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
          if (g < cnt) {
            const float* xp = mid_f32 + static_cast<size_t>(sm_cells[g]) * I + (kt << 4) + (half << 3);
            const float4 x0 = *reinterpret_cast<const float4*>(xp);
            const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            f_acc[g] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w +
                        w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
          }
        }
        __syncwarp();
      }
      #pragma unroll
      for (int g = 0; g < G_MAX; ++g) {
        f_acc[g] += __shfl_xor_sync(0xffffffffu, f_acc[g], 16);
      }
    }

    if (valid_nt && half == 0) {
      const int row = (nt << 4) + r_in;
      const float sc = __ldg(&down_srow[row]) * down_unit;
      #pragma unroll
      for (int g = 0; g < G_MAX; ++g) {
        if (g < cnt) {
          const float val = f_acc[g] * sc;
          if (use_tmp_for_rot_out && down_rot_out > 1) {
            d_down_tmp[static_cast<size_t>(sm_cells[g]) * H + row] = val;
          } else {
            atomicAdd(&y_out[static_cast<size_t>(sm_toks[g]) * H + row], sm_wts[g] * val);
          }
        }
      }
    }
    __syncthreads();
  }
}

// sm_75+ Grouped Multi-Token INT8 Tensor Core MoE Down Projection (G_MAX = 16, skips 2nd MMA tile when cnt <= 8!).
// 2-stage cp.async (sm_80+) full K-loop pipeline + XOR-swizzled sm_a8 (1 __syncthreads, 0 __syncwarp per K=32!).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_down_grouped_imma(
    const Fitq2ExpertDesc* __restrict__ experts,
    const float* __restrict__ topk_weights, int top_k,
    const int32_t* __restrict__ sorted_cells,
    const int32_t* __restrict__ dn_n_grps,
    const int32_t* __restrict__ dn_grp_exp,
    const int32_t* __restrict__ dn_grp_off,
    const int32_t* __restrict__ dn_grp_cnt, int n_cells,
    const int8_t* __restrict__ mid_a8,
    const float* __restrict__ mid_scale,
    const int32_t* __restrict__ mid_sum_a,
    const float* __restrict__ mid_f32,
    int H, int I, int b_a8,
    float* __restrict__ y_out,
    float* __restrict__ d_down_tmp,
    int use_tmp_for_rot_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int kSlot = static_cast<int>(CODE);
  const int n_grps = dn_n_grps[kSlot];
  if (static_cast<int>(blockIdx.y) >= n_grps) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr bool kXor128 = (spec.q_max > 127);
  constexpr int32_t c2_eff = static_cast<int32_t>(spec.c256) / 128 - (kXor128 ? 256 : 0);
  constexpr float centre = spec.centre;

  __shared__ uint32_t sm_tiles[2][4][2 * W];
  __shared__ __align__(16) uint32_t sm_a8[2][16][8];
  __shared__ int32_t sm_cells[16];
  __shared__ int32_t sm_toks[16];
  __shared__ float sm_wts[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_h = H >> 4;
  if (static_cast<int>(blockIdx.x) * 4 >= tr_h) return;

  const int nt = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const bool valid_nt = (nt < tr_h);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int g_sw0 = ((g >> 2) & 1) << 2;
  const int g_sw1 = g_sw0 ^ 4;
  const int n_blocks = I / b_a8;
  const int steps_per_blk = b_a8 >> 5;
  const int total_steps = I >> 5;
  const size_t kt_stride = static_cast<size_t>(tr_h) * static_cast<size_t>(W);

  for (int grp = static_cast<int>(blockIdx.y); grp < n_grps; grp += static_cast<int>(gridDim.y)) {
    const int g_idx = kSlot * n_cells + grp;
    const int e = dn_grp_exp[g_idx];
    const int off = dn_grp_off[g_idx];
    const int cnt = dn_grp_cnt[g_idx];
    const bool has_hi = (cnt > 8);
    if (tid < 16) {
      if (tid < cnt) {
        const int c = sorted_cells[off + tid];
        sm_cells[tid] = c;
        sm_toks[tid] = c / top_k;
        sm_wts[tid] = __ldg(&topk_weights[c]);
      } else {
        sm_cells[tid] = 0;
        sm_toks[tid] = 0;
        sm_wts[tid] = 0.0f;
      }
    }
    __syncthreads();

    const Fitq2ExpertDesc& ex = experts[e];
    const uint32_t* w_base = ex.d_down_streams + static_cast<size_t>(nt) * static_cast<size_t>(W);
    const float* down_srow = ex.d_down_s_row;
    const float down_unit = ex.down_unit;
    const int down_rot_in = ex.down_rot_in;
    const int down_rot_out = ex.down_rot_out;

    if (down_rot_in > 1) {
      float f_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      int32_t i_acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

      auto stage_step = [&](int stg, int step_idx) {
        const int kt = step_idx << 1;
        if (tid < 32) {
          const int ml = tid >> 1;
          const int ch = tid & 1;
          const int sw_col = (ch ^ ((ml >> 2) & 1)) << 2;
          uint32_t* dst = &sm_a8[stg][ml][sw_col];
          if (ml < cnt) {
            const void* src = mid_a8 + static_cast<size_t>(sm_cells[ml]) * I + (kt << 4) + (ch << 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            d_cp_async_ca_16(dst, src);
#else
            *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
          } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        if (valid_nt) {
          const uint32_t* t0 = w_base + static_cast<size_t>(kt) * kt_stride;
          d_stage_tile2_smem<CODE>(t0, t0 + kt_stride, sm_tiles[stg][warp_id], lane);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        d_cp_async_commit();
#endif
      };

      stage_step(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      d_cp_async_wait0();
#endif
      __syncthreads();

      int bi = 0;
      int s_in_blk = 0;
      for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (step + 1 < total_steps);
        if (has_next) {
          stage_step(nxt, step + 1);
        }

        if (valid_nt) {
          int32_t a0, a1, a2, a3;
          d_decode_tile_mma_a<CODE>(sm_tiles[cur][warp_id], lane, a0, a1);
          d_decode_tile_mma_a<CODE>(sm_tiles[cur][warp_id] + W, lane, a2, a3);

          const int32_t b0_lo = static_cast<int32_t>(sm_a8[cur][g][g_sw0 + t]);
          const int32_t b1_lo = static_cast<int32_t>(sm_a8[cur][g][g_sw1 + t]);
          vx::gpu::mma_m16n8k32_s32_s8(
              i_acc[0][0], i_acc[0][1], i_acc[0][2], i_acc[0][3], a0, a1, a2, a3, b0_lo, b1_lo);
          if (has_hi) {
            const int32_t b0_hi = static_cast<int32_t>(sm_a8[cur][8 + g][g_sw0 + t]);
            const int32_t b1_hi = static_cast<int32_t>(sm_a8[cur][8 + g][g_sw1 + t]);
            vx::gpu::mma_m16n8k32_s32_s8(
                i_acc[1][0], i_acc[1][1], i_acc[1][2], i_acc[1][3], a0, a1, a2, a3, b0_hi, b1_hi);
          }
        }

        ++s_in_blk;
        if (s_in_blk == steps_per_blk) {
          if (valid_nt) {
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
              if (tm == 0 || has_hi) {
                const int c0 = tm * 8 + (t << 1);
                const int c1 = c0 + 1;
                float sc0 = 0.0f, sc1 = 0.0f;
                int32_t sub0 = 0, sub1 = 0;
                if (c0 < cnt) {
                  const size_t b_idx0 = static_cast<size_t>(sm_cells[c0]) * n_blocks + bi;
                  sc0 = __ldg(&mid_scale[b_idx0]) * 0.5f;
                  sub0 = c2_eff * __ldg(&mid_sum_a[b_idx0]);
                }
                if (c1 < cnt) {
                  const size_t b_idx1 = static_cast<size_t>(sm_cells[c1]) * n_blocks + bi;
                  sc1 = __ldg(&mid_scale[b_idx1]) * 0.5f;
                  sub1 = c2_eff * __ldg(&mid_sum_a[b_idx1]);
                }
                f_acc[tm][0] += static_cast<float>(2 * i_acc[tm][0] - sub0) * sc0;
                f_acc[tm][1] += static_cast<float>(2 * i_acc[tm][1] - sub1) * sc1;
                f_acc[tm][2] += static_cast<float>(2 * i_acc[tm][2] - sub0) * sc0;
                f_acc[tm][3] += static_cast<float>(2 * i_acc[tm][3] - sub1) * sc1;
                i_acc[tm][0] = 0; i_acc[tm][1] = 0; i_acc[tm][2] = 0; i_acc[tm][3] = 0;
              }
            }
          }
          s_in_blk = 0;
          ++bi;
        }

        if (has_next) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          d_cp_async_wait0();
#endif
          __syncthreads();
        }
      }

      if (valid_nt) {
        const int r0 = (nt << 4) + g;
        const int r1 = r0 + 8;
        const float sc0 = __ldg(&down_srow[r0]) * down_unit;
        const float sc1 = __ldg(&down_srow[r1]) * down_unit;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
          if (tm == 0 || has_hi) {
            const int idx0 = tm * 8 + (t << 1);
            const int idx1 = idx0 + 1;
            if (idx0 < cnt) {
              const float v0 = f_acc[tm][0] * sc0;
              const float v2 = f_acc[tm][2] * sc1;
              if (use_tmp_for_rot_out && down_rot_out > 1) {
                d_down_tmp[static_cast<size_t>(sm_cells[idx0]) * H + r0] = v0;
                d_down_tmp[static_cast<size_t>(sm_cells[idx0]) * H + r1] = v2;
              } else {
                const float wt = sm_wts[idx0];
                const size_t y_base = static_cast<size_t>(sm_toks[idx0]) * H;
                atomicAdd(&y_out[y_base + r0], wt * v0);
                atomicAdd(&y_out[y_base + r1], wt * v2);
              }
            }
            if (idx1 < cnt) {
              const float v1 = f_acc[tm][1] * sc0;
              const float v3 = f_acc[tm][3] * sc1;
              if (use_tmp_for_rot_out && down_rot_out > 1) {
                d_down_tmp[static_cast<size_t>(sm_cells[idx1]) * H + r0] = v1;
                d_down_tmp[static_cast<size_t>(sm_cells[idx1]) * H + r1] = v3;
              } else {
                const float wt = sm_wts[idx1];
                const size_t y_base = static_cast<size_t>(sm_toks[idx1]) * H;
                atomicAdd(&y_out[y_base + r0], wt * v1);
                atomicAdd(&y_out[y_base + r1], wt * v3);
              }
            }
          }
        }
      }
    } else if (valid_nt) {
      // Exact FP32 activation fallback for down_rot_in == 1 (scalar pass per cell, 0 extra regs / 0 spills).
      const int r_in = lane & 15;
      const int half = lane >> 4;
      const int tc_i = I >> 4;
      const int row = (nt << 4) + r_in;
      const float sc = __ldg(&down_srow[row]) * down_unit;
      for (int ci = 0; ci < cnt; ++ci) {
        const float* xr = mid_f32 + static_cast<size_t>(sm_cells[ci]) * I;
        float acc = 0.0f;
        for (int kt = 0; kt < tc_i; ++kt) {
          d_load_tile_smem<CODE>(w_base + static_cast<size_t>(kt) * kt_stride, sm_tiles[0][warp_id], lane);
          uint32_t q0, q1;
          d_decode_lane_2quads<CODE>(sm_tiles[0][warp_id], r_in, half, q0, q1);
          const float* xp = xr + (kt << 4) + (half << 3);
          const float4 x0 = *reinterpret_cast<const float4*>(xp);
          const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
          acc += (static_cast<float>((q0 >> 0) & 0xFFu) - centre) * x0.x;
          acc += (static_cast<float>((q0 >> 8) & 0xFFu) - centre) * x0.y;
          acc += (static_cast<float>((q0 >> 16) & 0xFFu) - centre) * x0.z;
          acc += (static_cast<float>((q0 >> 24) & 0xFFu) - centre) * x0.w;
          acc += (static_cast<float>((q1 >> 0) & 0xFFu) - centre) * x1.x;
          acc += (static_cast<float>((q1 >> 8) & 0xFFu) - centre) * x1.y;
          acc += (static_cast<float>((q1 >> 16) & 0xFFu) - centre) * x1.z;
          acc += (static_cast<float>((q1 >> 24) & 0xFFu) - centre) * x1.w;
          __syncwarp();
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        if (half == 0) {
          const float val = acc * sc;
          if (use_tmp_for_rot_out && down_rot_out > 1) {
            d_down_tmp[static_cast<size_t>(sm_cells[ci]) * H + row] = val;
          } else {
            atomicAdd(&y_out[static_cast<size_t>(sm_toks[ci]) * H + row], sm_wts[ci] * val);
          }
        }
      }
    }
    __syncthreads();
  }
#else
  (void)experts; (void)topk_weights; (void)top_k; (void)sorted_cells;
  (void)dn_n_grps; (void)dn_grp_exp; (void)dn_grp_off; (void)dn_grp_cnt; (void)n_cells;
  (void)mid_a8; (void)mid_scale; (void)mid_sum_a; (void)mid_f32;
  (void)H; (void)I; (void)b_a8; (void)y_out; (void)d_down_tmp; (void)use_tmp_for_rot_out;
#endif
}

// Volta sm_70 Grouped Multi-Token HMMA.884 Tensor Core MoE Down Projection (G_MAX = 16, 2-stage prefetch, 0 spills).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_down_grouped_hmma_sm70(
    const Fitq2ExpertDesc* __restrict__ experts,
    const float* __restrict__ topk_weights, int top_k,
    const int32_t* __restrict__ sorted_cells,
    const int32_t* __restrict__ dn_n_grps,
    const int32_t* __restrict__ dn_grp_exp,
    const int32_t* __restrict__ dn_grp_off,
    const int32_t* __restrict__ dn_grp_cnt, int n_cells,
    const int8_t* __restrict__ mid_a8,
    const float* __restrict__ mid_scale,
    const int32_t* __restrict__ mid_sum_a,
    const float* __restrict__ mid_f32,
    int H, int I, int b_a8,
    float* __restrict__ y_out,
    float* __restrict__ d_down_tmp,
    int use_tmp_for_rot_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  constexpr int kSlot = static_cast<int>(CODE);
  const int n_grps = dn_n_grps[kSlot];
  if (static_cast<int>(blockIdx.y) >= n_grps) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr bool kXor128 = (spec.q_max > 127);
  constexpr uint32_t kWSub = kXor128 ? 0x64806480u : 0x64006400u;
  constexpr int32_t c2_eff = static_cast<int32_t>(spec.c256) / 128 - (kXor128 ? 256 : 0);
  constexpr float centre = spec.centre;

  __shared__ uint32_t sm_tiles[2][4][W];
  __shared__ __align__(16) uint32_t sm_a8[2][16][4];
  __shared__ int32_t sm_cells[16];
  __shared__ int32_t sm_toks[16];
  __shared__ float sm_wts[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tr_h = H >> 4;
  if (static_cast<int>(blockIdx.x) * 4 >= tr_h) return;

  const int nt = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const bool valid_nt = (nt < tr_h);
  const int q = (lane >> 2) & 3;
  const int qr = q & 1;
  const int qc = q >> 1;
  const int slot = (lane & 3) + ((lane >> 4) << 2);
  const int w_row_in = (qr << 3) + slot;
  const int tok_loc = (qc << 3) + slot;
  const int n_blocks = I / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  const int total_kt = I >> 4;
  const size_t kt_stride = static_cast<size_t>(tr_h) * static_cast<size_t>(W);

  for (int grp = static_cast<int>(blockIdx.y); grp < n_grps; grp += static_cast<int>(gridDim.y)) {
    const int g_idx = kSlot * n_cells + grp;
    const int e = dn_grp_exp[g_idx];
    const int off = dn_grp_off[g_idx];
    const int cnt = dn_grp_cnt[g_idx];
    if (tid < 16) {
      if (tid < cnt) {
        const int c = sorted_cells[off + tid];
        sm_cells[tid] = c;
        sm_toks[tid] = c / top_k;
        sm_wts[tid] = __ldg(&topk_weights[c]);
      } else {
        sm_cells[tid] = 0;
        sm_toks[tid] = 0;
        sm_wts[tid] = 0.0f;
      }
    }
    __syncthreads();

    const Fitq2ExpertDesc& ex = experts[e];
    const uint32_t* w_base = ex.d_down_streams + static_cast<size_t>(nt) * static_cast<size_t>(W);
    const float* down_srow = ex.d_down_s_row;
    const float down_unit = ex.down_unit;
    const int down_rot_in = ex.down_rot_in;
    const int down_rot_out = ex.down_rot_out;

    if (down_rot_in > 1) {
      float f_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      float b_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

      if (tid < 16) {
        *reinterpret_cast<uint4*>(sm_a8[0][tid]) =
            (tid < cnt) ? __ldg(reinterpret_cast<const uint4*>(mid_a8 + static_cast<size_t>(sm_cells[tid]) * I))
                        : make_uint4(0u, 0u, 0u, 0u);
      }
      if (valid_nt) {
        d_store_tile_u2<CODE>(sm_tiles[0][warp_id], d_prefetch_tile_u2<CODE>(w_base, lane), lane);
      }
      __syncthreads();

      int bi = 0;
      int t_off = 0;
      for (int kt = 0; kt < total_kt; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < total_kt);

        uint4 pref_a = make_uint4(0u, 0u, 0u, 0u);
        uint2 pref_w = make_uint2(0u, 0u);
        if (has_next) {
          const int nkt = kt + 1;
          if (tid < 16 && tid < cnt) {
            pref_a = __ldg(reinterpret_cast<const uint4*>(mid_a8 + static_cast<size_t>(sm_cells[tid]) * I + (nkt << 4)));
          }
          if (valid_nt) {
            pref_w = d_prefetch_tile_u2<CODE>(w_base + static_cast<size_t>(nkt) * kt_stride, lane);
          }
        }

        if (valid_nt) {
          uint32_t q_lo, q_hi;
          d_decode_lane_2quads<CODE>(sm_tiles[cur][warp_id], w_row_in, qc, q_lo, q_hi);
          const uint32_t p_lo = __shfl_xor_sync(0xffffffffu, q_lo, 8);
          const uint32_t p_hi = __shfl_xor_sync(0xffffffffu, q_hi, 8);
          const uint4 a16 = *reinterpret_cast<const uint4*>(sm_a8[cur][tok_loc]);
          uint32_t wa0, wa1, xb0, xb1;
          d_u8x4_to_h2x2_sub(qc ? p_lo : q_lo, kWSub, wa0, wa1);
          d_u8x4_to_h2x2_sub(a16.x ^ 0x80808080u, 0x64806480u, xb0, xb1);
          d_hmma_m8n8k4_f32(b_acc, wa0, wa1, xb0, xb1);
          d_u8x4_to_h2x2_sub(qc ? p_hi : q_hi, kWSub, wa0, wa1);
          d_u8x4_to_h2x2_sub(a16.y ^ 0x80808080u, 0x64806480u, xb0, xb1);
          d_hmma_m8n8k4_f32(b_acc, wa0, wa1, xb0, xb1);
          d_u8x4_to_h2x2_sub(qc ? q_lo : p_lo, kWSub, wa0, wa1);
          d_u8x4_to_h2x2_sub(a16.z ^ 0x80808080u, 0x64806480u, xb0, xb1);
          d_hmma_m8n8k4_f32(b_acc, wa0, wa1, xb0, xb1);
          d_u8x4_to_h2x2_sub(qc ? q_hi : p_hi, kWSub, wa0, wa1);
          d_u8x4_to_h2x2_sub(a16.w ^ 0x80808080u, 0x64806480u, xb0, xb1);
          d_hmma_m8n8k4_f32(b_acc, wa0, wa1, xb0, xb1);
        }

        ++t_off;
        if (t_off == tiles_per_blk) {
          if (valid_nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int c_loc = (qc << 3) + (lane & 2) + (i & 1) + (i & 4);
              if (c_loc < cnt) {
                const size_t b_idx = static_cast<size_t>(sm_cells[c_loc]) * n_blocks + bi;
                const int32_t sub = c2_eff * __ldg(&mid_sum_a[b_idx]);
                f_acc[i] += static_cast<float>(2 * static_cast<int32_t>(b_acc[i]) - sub) * (0.5f * __ldg(&mid_scale[b_idx]));
              }
              b_acc[i] = 0.0f;
            }
          }
          t_off = 0;
          ++bi;
        }

        if (has_next) {
          if (tid < 16) *reinterpret_cast<uint4*>(sm_a8[nxt][tid]) = pref_a;
          if (valid_nt) d_store_tile_u2<CODE>(sm_tiles[nxt][warp_id], pref_w, lane);
          __syncthreads();
        }
      }

      if (valid_nt) {
        const int r0 = (nt << 4) + (qr << 3) + (lane & 1) + ((lane >> 4) << 2);
        const float sc0 = __ldg(&down_srow[r0]) * down_unit;
        const float sc2 = __ldg(&down_srow[r0 + 2]) * down_unit;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c_loc = (qc << 3) + (lane & 2) + (i & 1) + (i & 4);
          if (c_loc < cnt) {
            const int row = r0 + (i & 2);
            const float val = f_acc[i] * ((i & 2) ? sc2 : sc0);
            if (use_tmp_for_rot_out && down_rot_out > 1) {
              d_down_tmp[static_cast<size_t>(sm_cells[c_loc]) * H + row] = val;
            } else {
              atomicAdd(&y_out[static_cast<size_t>(sm_toks[c_loc]) * H + row], sm_wts[c_loc] * val);
            }
          }
        }
      }
    } else if (valid_nt) {
      const int r_in = lane & 15;
      const int half = lane >> 4;
      const int row = (nt << 4) + r_in;
      const float sc = __ldg(&down_srow[row]) * down_unit;
      for (int ci = 0; ci < cnt; ++ci) {
        const float* xr = mid_f32 + static_cast<size_t>(sm_cells[ci]) * I;
        float acc = 0.0f;
        for (int kt = 0; kt < total_kt; ++kt) {
          d_load_tile_smem<CODE>(w_base + static_cast<size_t>(kt) * kt_stride, sm_tiles[0][warp_id], lane);
          uint32_t q0, q1;
          d_decode_lane_2quads<CODE>(sm_tiles[0][warp_id], r_in, half, q0, q1);
          const float* xp = xr + (kt << 4) + (half << 3);
          const float4 x0 = *reinterpret_cast<const float4*>(xp);
          const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
          acc += (static_cast<float>((q0 >> 0) & 0xFFu) - centre) * x0.x;
          acc += (static_cast<float>((q0 >> 8) & 0xFFu) - centre) * x0.y;
          acc += (static_cast<float>((q0 >> 16) & 0xFFu) - centre) * x0.z;
          acc += (static_cast<float>((q0 >> 24) & 0xFFu) - centre) * x0.w;
          acc += (static_cast<float>((q1 >> 0) & 0xFFu) - centre) * x1.x;
          acc += (static_cast<float>((q1 >> 8) & 0xFFu) - centre) * x1.y;
          acc += (static_cast<float>((q1 >> 16) & 0xFFu) - centre) * x1.z;
          acc += (static_cast<float>((q1 >> 24) & 0xFFu) - centre) * x1.w;
          __syncwarp();
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        if (half == 0) {
          const float val = acc * sc;
          if (use_tmp_for_rot_out && down_rot_out > 1) {
            d_down_tmp[static_cast<size_t>(sm_cells[ci]) * H + row] = val;
          } else {
            atomicAdd(&y_out[static_cast<size_t>(sm_toks[ci]) * H + row], sm_wts[ci] * val);
          }
        }
      }
    }
    __syncthreads();
  }
#else
  (void)experts; (void)topk_weights; (void)top_k; (void)sorted_cells;
  (void)dn_n_grps; (void)dn_grp_exp; (void)dn_grp_off; (void)dn_grp_cnt; (void)n_cells;
  (void)mid_a8; (void)mid_scale; (void)mid_sum_a; (void)mid_f32;
  (void)H; (void)I; (void)b_a8; (void)y_out; (void)d_down_tmp; (void)use_tmp_for_rot_out;
#endif
}

__global__ __launch_bounds__(128, 4) void k_fitq2_moe_down_plain8(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int top_k,
    const int32_t* __restrict__ down_counts,
    const int32_t* __restrict__ down_cells, int n_cells,
    const int8_t* __restrict__ mid_a8,
    const float* __restrict__ mid_scale,
    const int32_t* __restrict__ mid_sum_a,
    const float* __restrict__ mid_f32,
    int H, int I, int b_a8,
    float* __restrict__ y_out,
    float* __restrict__ d_down_tmp,
    int use_tmp_for_rot_out) {
  (void)n_cells;
  if (static_cast<int>(blockIdx.y) >= down_counts[0]) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= H) return;

  const int cell = down_cells[blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];
  const uint8_t* wr = ex.d_down_u8 + static_cast<size_t>(row) * I;

  float f_acc = 0.0f;
  if (ex.down_rot_in > 1) {
    const int n_blocks = I / b_a8;
    const int8_t* ar = mid_a8 + static_cast<size_t>(cell) * I;
    const float* sc_row = mid_scale + static_cast<size_t>(cell) * n_blocks;
    const int32_t* sa_row = mid_sum_a + static_cast<size_t>(cell) * n_blocks;
    for (int bi = 0; bi < n_blocks; ++bi) {
      const int c0 = bi * b_a8;
      int32_t dot = 0;
      const uint32_t* w4 = reinterpret_cast<const uint32_t*>(wr + c0);
      const uint32_t* a4 = reinterpret_cast<const uint32_t*>(ar + c0);
      const int n4 = b_a8 >> 2;
      for (int i = lane; i < n4; i += 32) dot = dp4a_u8_s8(w4[i], a4[i], dot);
      dot = d_warp_sum_i32(dot);
      if (lane == 0) {
        f_acc += static_cast<float>(static_cast<int64_t>(dot) - 128LL * static_cast<int64_t>(sa_row[bi])) * sc_row[bi];
      }
    }
  } else {
    const float* xr = mid_f32 + static_cast<size_t>(cell) * I;
    for (int c = lane; c < I; c += 32) f_acc += (static_cast<float>(wr[c]) - 128.0f) * xr[c];
    f_acc = d_warp_sum_f32(f_acc);
  }
  if (lane == 0) {
    const float val = f_acc * ex.d_down_s_row[row];
    if (use_tmp_for_rot_out && ex.down_rot_out > 1) {
      d_down_tmp[static_cast<size_t>(cell) * H + row] = val;
    } else {
      atomicAdd(&y_out[static_cast<size_t>(tok) * H + row], topk_weights[cell] * val);
    }
  }
}

// Grouped multi-token Plain8 MoE down projection (processes up to 8 cells per pass; supports any cnt <= 16).
__global__ __launch_bounds__(128, 4) void k_fitq2_moe_down_plain8_grouped(
    const Fitq2ExpertDesc* __restrict__ experts,
    const float* __restrict__ topk_weights, int top_k,
    const int32_t* __restrict__ sorted_cells,
    const int32_t* __restrict__ dn_n_grps,
    const int32_t* __restrict__ dn_grp_exp,
    const int32_t* __restrict__ dn_grp_off,
    const int32_t* __restrict__ dn_grp_cnt,
    const int8_t* __restrict__ mid_a8,
    const float* __restrict__ mid_scale,
    const int32_t* __restrict__ mid_sum_a,
    const float* __restrict__ mid_f32,
    int H, int I, int b_a8,
    float* __restrict__ y_out,
    float* __restrict__ d_down_tmp,
    int use_tmp_for_rot_out) {
  constexpr int kPass = 8;
  const int n_grps = dn_n_grps[0];
  if (static_cast<int>(blockIdx.y) >= n_grps) return;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (row >= H) return;

  for (int grp = static_cast<int>(blockIdx.y); grp < n_grps; grp += static_cast<int>(gridDim.y)) {
    const int e = dn_grp_exp[grp];
    const int off = dn_grp_off[grp];
    const int cnt = dn_grp_cnt[grp];
    const Fitq2ExpertDesc& ex = experts[e];
    const uint8_t* wr = ex.d_down_u8 + static_cast<size_t>(row) * I;
    const float sc = __ldg(&ex.d_down_s_row[row]);

    for (int p0 = 0; p0 < cnt; p0 += kPass) {
      const int pcnt = min(kPass, cnt - p0);
      float f_acc[kPass];
      #pragma unroll
      for (int r = 0; r < kPass; ++r) f_acc[r] = 0.0f;

      if (ex.down_rot_in > 1) {
        const int n_blocks = I / b_a8;
        const int n4 = b_a8 >> 2;
        for (int bi = 0; bi < n_blocks; ++bi) {
          const int c0 = bi * b_a8;
          int32_t dot[kPass];
          #pragma unroll
          for (int r = 0; r < kPass; ++r) dot[r] = 0;
          const uint32_t* w4 = reinterpret_cast<const uint32_t*>(wr + c0);
          for (int i = lane; i < n4; i += 32) {
            const uint32_t wv = __ldg(w4 + i);
            #pragma unroll
            for (int r = 0; r < kPass; ++r) {
              if (r < pcnt) {
                const int cell = sorted_cells[off + p0 + r];
                const uint32_t av = __ldg(reinterpret_cast<const uint32_t*>(mid_a8 + static_cast<size_t>(cell) * I + c0) + i);
                dot[r] = dp4a_u8_s8(wv, av, dot[r]);
              }
            }
          }
          #pragma unroll
          for (int r = 0; r < kPass; ++r) {
            if (r < pcnt) {
              const int32_t ds = d_warp_sum_i32(dot[r]);
              if (lane == 0) {
                const int cell = sorted_cells[off + p0 + r];
                const size_t b_idx = static_cast<size_t>(cell) * n_blocks + bi;
                f_acc[r] += static_cast<float>(static_cast<int64_t>(ds) - 128LL * static_cast<int64_t>(mid_sum_a[b_idx])) *
                            mid_scale[b_idx];
              }
            }
          }
        }
      } else {
        for (int c = lane; c < I; c += 32) {
          const float wv = static_cast<float>(__ldg(wr + c)) - 128.0f;
          #pragma unroll
          for (int r = 0; r < kPass; ++r) {
            if (r < pcnt) {
              const int cell = sorted_cells[off + p0 + r];
              f_acc[r] += wv * __ldg(&mid_f32[static_cast<size_t>(cell) * I + c]);
            }
          }
        }
        #pragma unroll
        for (int r = 0; r < kPass; ++r) {
          if (r < pcnt) f_acc[r] = d_warp_sum_f32(f_acc[r]);
        }
      }

      if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < kPass; ++r) {
          if (r < pcnt) {
            const int cell = sorted_cells[off + p0 + r];
            const float val = f_acc[r] * sc;
            if (use_tmp_for_rot_out && ex.down_rot_out > 1) {
              d_down_tmp[static_cast<size_t>(cell) * H + row] = val;
            } else {
              const int tok = cell / top_k;
              atomicAdd(&y_out[static_cast<size_t>(tok) * H + row], topk_weights[cell] * val);
            }
          }
        }
      }
    }
  }
}

// Inverse output rotation + weighted scatter-add for MoE experts with `down_rot_out > 1`.
__global__ __launch_bounds__(256, 2) void k_fitq2_moe_down_inv_rot_scatter(
    const Fitq2ExpertDesc* __restrict__ experts, int n_experts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int top_k, int n_cells, int H,
    const float* __restrict__ d_down_tmp,
    float* __restrict__ y_out) {
  extern __shared__ float sm[];
  for (int cell = static_cast<int>(blockIdx.y); cell < n_cells; cell += static_cast<int>(gridDim.y)) {
    const int e = topk_ids[cell];
    if (e < 0 || e >= n_experts) continue;
    const Fitq2ExpertDesc& ex = experts[e];
    if (!ex.in_vram || ex.down_rot_out <= 1) continue;

    const int rot = ex.down_rot_out;
    const int n_blks = H / rot;
    const int blk_idx = static_cast<int>(blockIdx.x);
    if (blk_idx >= n_blks) continue;

    const int col0 = blk_idx * rot;
    const float* src = d_down_tmp + static_cast<size_t>(cell) * H + col0;
    for (int i = static_cast<int>(threadIdx.x); i < rot; i += static_cast<int>(blockDim.x)) sm[i] = src[i];
    __syncthreads();

    d_fwht_smem_inplace(sm, rot);

    const int tok = cell / top_k;
    const float w = topk_weights[cell];
    const float inv_sqrt = rsqrtf(static_cast<float>(rot));
    const uint32_t* sig = ex.d_down_sig_out;
    float* dst = y_out + static_cast<size_t>(tok) * H + col0;

    for (int i = static_cast<int>(threadIdx.x); i < rot; i += static_cast<int>(blockDim.x)) {
      float v = sm[i] * inv_sqrt;
      if (sig != nullptr) {
        const int c = col0 + i;
        if ((sig[c >> 5] >> (c & 31)) & 1u) v = -v;
      }
      atomicAdd(&dst[i], w * v);
    }
    __syncthreads();
  }
}

// ---- GPU Table Gather Kernels (`exact` F32/F16/BF16, `int8row`, `packedrow` all 15 codes) ----

__global__ __launch_bounds__(128, 4) void k_fitq2_table_gather_simple(
    Fitq2TableDesc tbl, const int64_t* __restrict__ row_ids, int count, float* __restrict__ out) {
  const int item = blockIdx.y;
  if (item >= count) return;
  const int64_t r = row_ids[item];
  if (r < 0 || r >= tbl.rows) return;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= tbl.dim) return;

  float v = 0.0f;
  if (tbl.kind == StorageKind::Int8Row) {
    const float sc = d_f16_to_f32(tbl.d_scales_f16[r]);
    v = sc * (static_cast<float>(tbl.d_u8[static_cast<size_t>(r) * tbl.dim + col]) - 128.0f);
  } else if (tbl.kind == StorageKind::Exact) {
    const size_t idx = static_cast<size_t>(r) * tbl.dim + col;
    if (tbl.exact_dtype == ExactDtype::F32) {
      v = reinterpret_cast<const float*>(tbl.d_u8)[idx];
    } else if (tbl.exact_dtype == ExactDtype::F16) {
      v = d_f16_to_f32(reinterpret_cast<const uint16_t*>(tbl.d_u8)[idx]);
    } else if (tbl.exact_dtype == ExactDtype::BF16) {
      v = d_bf16_to_f32(reinterpret_cast<const uint16_t*>(tbl.d_u8)[idx]);
    }
  }
  out[static_cast<size_t>(item) * tbl.dim + col] = v;
}

// 1 warp per (item, ring) with SMEM word cache (zero stack array -> 0 B spill!).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 4) void k_fitq2_table_gather_packedrow(
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ scales_f16,
    int64_t rows, int dim, float unit,
    const int64_t* __restrict__ row_ids, int count,
    float* __restrict__ out) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int V = spec.V;
  constexpr int nq = V >> 2;

  __shared__ uint32_t sm_w[4][48];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nfull = dim / 256;
  const int rem = dim % 256;
  const int nrings = nfull + (rem > 0 ? 1 : 0);
  const int rw = row_words(dim, spec);

  const int global_warp = blockIdx.x * 4 + warp_id;
  if (global_warp >= count * nrings) return;
  const int item = global_warp / nrings;
  const int ri = global_warp - item * nrings;
  const int64_t r = row_ids[item];
  if (r < 0 || r >= rows) return;

  const int nvals = (ri < nfull) ? 256 : rem;
  const int ns = nvals / V;
  const RingWordCounts rc = ring_word_counts(ns, spec);
  const int nw = rc.total();
  const uint32_t* src_w = streams + static_cast<size_t>(r) * rw + static_cast<size_t>(ri) * spec.W;
  uint32_t* sm = sm_w[warp_id];
  for (int i = lane; i < nw; i += 32) sm[i] = src_w[i];
  __syncwarp();

  const float sc = d_f16_to_f32(scales_f16[r]);
  const uint32_t* wf = sm + rc.w_c;
  float* dst_base = out + static_cast<size_t>(item) * dim + ri * 256;

  for (int t = lane; t < ns; t += 32) {
    const uint32_t st = extract_coarse_window(sm, rc.w_c, ns, spec.kS_c, spec.L, t);
    const int ph = t & 3;
    const uint32_t A = st * d_fitq2_k0(ph);
    const uint32_t Bw = st * d_fitq2_k1(ph);
    const uint32_t fw = spec.is_split() ? extract_fine_word(wf, t, spec.f_bits) : 0u;
    #pragma unroll
    for (int qi = 0; qi < nq; ++qi) {
      const uint32_t cw = decode_coarse_quad(spec.family, A, Bw, qi);
      uint32_t q_pack = cw;
      if constexpr (spec.f_bits > 0) {
        q_pack = static_cast<uint32_t>(spec.sc) * cw + static_cast<uint32_t>(spec.delta) * fw;
      }
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const uint8_t qv = static_cast<uint8_t>((q_pack >> (8 * e)) & 0xFFu);
        dst_base[t * V + 4 * qi + e] = dequant_q_f32(qv, spec, unit, sc);
      }
    }
  }
}

// ---- Dispatch Helpers ----

template <typename Fn>
cudaError_t dispatch_fitq2_code(Fitq2Code code, Fn&& fn) {
  switch (code) {
    case Fitq2Code::FQ0P5:  return fn.template operator()<Fitq2Code::FQ0P5>();
    case Fitq2Code::FQ0P75: return fn.template operator()<Fitq2Code::FQ0P75>();
    case Fitq2Code::FQ1:    return fn.template operator()<Fitq2Code::FQ1>();
    case Fitq2Code::FQ1P25: return fn.template operator()<Fitq2Code::FQ1P25>();
    case Fitq2Code::FQ1P5:  return fn.template operator()<Fitq2Code::FQ1P5>();
    case Fitq2Code::FQ1P75: return fn.template operator()<Fitq2Code::FQ1P75>();
    case Fitq2Code::FQ2:    return fn.template operator()<Fitq2Code::FQ2>();
    case Fitq2Code::FQ2P5:  return fn.template operator()<Fitq2Code::FQ2P5>();
    case Fitq2Code::FQ3:    return fn.template operator()<Fitq2Code::FQ3>();
    case Fitq2Code::FQ3P5:  return fn.template operator()<Fitq2Code::FQ3P5>();
    case Fitq2Code::FQ4:    return fn.template operator()<Fitq2Code::FQ4>();
    case Fitq2Code::FQ4P5:  return fn.template operator()<Fitq2Code::FQ4P5>();
    case Fitq2Code::FQ5:    return fn.template operator()<Fitq2Code::FQ5>();
    case Fitq2Code::FQ5P5:  return fn.template operator()<Fitq2Code::FQ5P5>();
    case Fitq2Code::FQ6:    return fn.template operator()<Fitq2Code::FQ6>();
    default: return cudaErrorInvalidValue;
  }
}

template <typename T>
cudaError_t grow_buf(T*& ptr, size_t& cap, size_t need) {
  if (need <= cap && ptr != nullptr) return cudaSuccess;
  if (ptr != nullptr) {
    cudaFree(ptr);
    ptr = nullptr;
    cap = 0;
  }
  const size_t alloc_n = (need < 256u) ? 256u : need;
  const cudaError_t err = cudaMalloc(&ptr, alloc_n * sizeof(T));
  if (err != cudaSuccess) return err;
  cap = alloc_n;
  return cudaSuccess;
}

}  // namespace

// ---- Fitq2ActScratch ----

Fitq2ActScratch::~Fitq2ActScratch() { release(); }

Fitq2ActScratch::Fitq2ActScratch(Fitq2ActScratch&& o) noexcept {
  *this = std::move(o);
}

Fitq2ActScratch& Fitq2ActScratch::operator=(Fitq2ActScratch&& o) noexcept {
  if (this == &o) return *this;
  release();
  device = o.device;
  cap_a8_bytes = o.cap_a8_bytes;
  cap_meta_elems = o.cap_meta_elems;
  cap_rot_floats = o.cap_rot_floats;
  cap_cells = o.cap_cells;
  cap_moe_gu_floats = o.cap_moe_gu_floats;
  cap_moe_mid_floats = o.cap_moe_mid_floats;
  cap_moe_down_floats = o.cap_moe_down_floats;
  cap_experts = o.cap_experts;
  cap_grp_cells = o.cap_grp_cells;
  cap_mid_a8_bytes = o.cap_mid_a8_bytes;
  cap_mid_meta_elems = o.cap_mid_meta_elems;
  d_a8 = o.d_a8;
  d_scale = o.d_scale;
  d_sum_a = o.d_sum_a;
  d_rot_tmp = o.d_rot_tmp;
  d_mid_a8 = o.d_mid_a8;
  d_mid_scale = o.d_mid_scale;
  d_mid_sum_a = o.d_mid_sum_a;
  d_gu_counts = o.d_gu_counts;
  d_down_counts = o.d_down_counts;
  d_gu_cells = o.d_gu_cells;
  d_down_cells = o.d_down_cells;
  d_exp_counts = o.d_exp_counts;
  d_exp_offsets = o.d_exp_offsets;
  d_exp_cursor = o.d_exp_cursor;
  d_sorted_cells = o.d_sorted_cells;
  d_gu_n_grps = o.d_gu_n_grps;
  d_gu_grp_exp = o.d_gu_grp_exp;
  d_gu_grp_off = o.d_gu_grp_off;
  d_gu_grp_cnt = o.d_gu_grp_cnt;
  d_dn_n_grps = o.d_dn_n_grps;
  d_dn_grp_exp = o.d_dn_grp_exp;
  d_dn_grp_off = o.d_dn_grp_off;
  d_dn_grp_cnt = o.d_dn_grp_cnt;
  d_moe_gu = o.d_moe_gu;
  d_moe_mid = o.d_moe_mid;
  d_moe_down_tmp = o.d_moe_down_tmp;

  o.device = -1;
  o.cap_a8_bytes = o.cap_meta_elems = o.cap_rot_floats = o.cap_cells = 0;
  o.cap_moe_gu_floats = o.cap_moe_mid_floats = o.cap_moe_down_floats = 0;
  o.cap_experts = o.cap_grp_cells = 0;
  o.cap_mid_a8_bytes = o.cap_mid_meta_elems = 0;
  o.d_a8 = nullptr;
  o.d_scale = nullptr;
  o.d_sum_a = nullptr;
  o.d_rot_tmp = nullptr;
  o.d_mid_a8 = nullptr;
  o.d_mid_scale = nullptr;
  o.d_mid_sum_a = nullptr;
  o.d_gu_counts = nullptr;
  o.d_down_counts = nullptr;
  o.d_gu_cells = nullptr;
  o.d_down_cells = nullptr;
  o.d_exp_counts = nullptr;
  o.d_exp_offsets = nullptr;
  o.d_exp_cursor = nullptr;
  o.d_sorted_cells = nullptr;
  o.d_gu_n_grps = nullptr;
  o.d_gu_grp_exp = nullptr;
  o.d_gu_grp_off = nullptr;
  o.d_gu_grp_cnt = nullptr;
  o.d_dn_n_grps = nullptr;
  o.d_dn_grp_exp = nullptr;
  o.d_dn_grp_off = nullptr;
  o.d_dn_grp_cnt = nullptr;
  o.d_moe_gu = nullptr;
  o.d_moe_mid = nullptr;
  o.d_moe_down_tmp = nullptr;
  return *this;
}

void Fitq2ActScratch::release() {
  if (device >= 0) {
    int prev = -1;
    if (cudaGetDevice(&prev) == cudaSuccess && prev != device) {
      cudaSetDevice(device);
    }
    auto fre = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    fre(d_a8);
    fre(d_scale);
    fre(d_sum_a);
    fre(d_rot_tmp);
    fre(d_mid_a8);
    fre(d_mid_scale);
    fre(d_mid_sum_a);
    fre(d_gu_counts);
    fre(d_down_counts);
    fre(d_gu_cells);
    fre(d_down_cells);
    fre(d_exp_counts);
    fre(d_exp_offsets);
    fre(d_exp_cursor);
    fre(d_sorted_cells);
    fre(d_gu_n_grps);
    fre(d_gu_grp_exp);
    fre(d_gu_grp_off);
    fre(d_gu_grp_cnt);
    fre(d_dn_n_grps);
    fre(d_dn_grp_exp);
    fre(d_dn_grp_off);
    fre(d_dn_grp_cnt);
    fre(d_moe_gu);
    fre(d_moe_mid);
    fre(d_moe_down_tmp);
    if (prev >= 0 && prev != device) cudaSetDevice(prev);
  }
  device = -1;
  cap_a8_bytes = cap_meta_elems = cap_rot_floats = cap_cells = 0;
  cap_moe_gu_floats = cap_moe_mid_floats = cap_moe_down_floats = 0;
  cap_experts = cap_grp_cells = 0;
  cap_mid_a8_bytes = cap_mid_meta_elems = 0;
}

cudaError_t Fitq2ActScratch::ensure_linear(int max_rows, int max_dim, int min_a8_block) {
  int cur_dev = 0;
  cudaError_t err = cudaGetDevice(&cur_dev);
  if (err != cudaSuccess) return err;
  if (device >= 0 && device != cur_dev) release();
  device = cur_dev;

  const size_t need_a8 = static_cast<size_t>(max_rows) * static_cast<size_t>(max_dim);
  const int blk = (min_a8_block > 0) ? min_a8_block : 16;
  const size_t need_meta = static_cast<size_t>(max_rows) * static_cast<size_t>((max_dim + blk - 1) / blk);
  if ((err = grow_buf(d_a8, cap_a8_bytes, need_a8)) != cudaSuccess) return err;
  size_t c_sc = cap_meta_elems, c_sa = cap_meta_elems;
  if ((err = grow_buf(d_scale, c_sc, need_meta)) != cudaSuccess) return err;
  if ((err = grow_buf(d_sum_a, c_sa, need_meta)) != cudaSuccess) return err;
  cap_meta_elems = std::min(c_sc, c_sa);
  if ((err = grow_buf(d_rot_tmp, cap_rot_floats, need_a8)) != cudaSuccess) return err;
  return cudaSuccess;
}

cudaError_t Fitq2ActScratch::ensure_rot_tmp(size_t need_floats) {
  int cur_dev = 0;
  cudaError_t err = cudaGetDevice(&cur_dev);
  if (err != cudaSuccess) return err;
  if (device >= 0 && device != cur_dev) release();
  device = cur_dev;
  return grow_buf(d_rot_tmp, cap_rot_floats, need_floats);
}

cudaError_t Fitq2ActScratch::ensure_mid_a8(size_t need_bytes) {
  int cur_dev = 0;
  cudaError_t err = cudaGetDevice(&cur_dev);
  if (err != cudaSuccess) return err;
  if (device >= 0 && device != cur_dev) release();
  device = cur_dev;
  return grow_buf(d_mid_a8, cap_mid_a8_bytes, need_bytes);
}

cudaError_t Fitq2ActScratch::ensure_moe_groups(int n_experts, int n_cells) {
  int cur_dev = 0;
  cudaError_t err = cudaGetDevice(&cur_dev);
  if (err != cudaSuccess) return err;
  if (device >= 0 && device != cur_dev) release();
  device = cur_dev;

  const size_t need_e = std::max<size_t>(static_cast<size_t>(std::max(1, n_experts)), 64u);
  if (need_e > cap_experts || d_exp_counts == nullptr) {
    if (d_exp_counts) cudaFree(d_exp_counts);
    if (d_exp_offsets) cudaFree(d_exp_offsets);
    if (d_exp_cursor) cudaFree(d_exp_cursor);
    d_exp_counts = d_exp_offsets = d_exp_cursor = nullptr;
    cap_experts = 0;
    if ((err = cudaMalloc(&d_exp_counts, need_e * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_exp_offsets, need_e * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_exp_cursor, need_e * sizeof(int32_t))) != cudaSuccess) return err;
    cap_experts = need_e;
  }
  if (d_gu_n_grps == nullptr) {
    if ((err = cudaMalloc(&d_gu_n_grps, 16 * sizeof(int32_t))) != cudaSuccess) return err;
  }
  if (d_dn_n_grps == nullptr) {
    if ((err = cudaMalloc(&d_dn_n_grps, 16 * sizeof(int32_t))) != cudaSuccess) return err;
  }
  const size_t need_c = std::max<size_t>(static_cast<size_t>(std::max(1, n_cells)), 64u);
  if (need_c > cap_grp_cells || d_sorted_cells == nullptr) {
    auto fre = [](int32_t*& p) {
      if (p) { cudaFree(p); p = nullptr; }
    };
    fre(d_sorted_cells);
    fre(d_gu_grp_exp);
    fre(d_gu_grp_off);
    fre(d_gu_grp_cnt);
    fre(d_dn_grp_exp);
    fre(d_dn_grp_off);
    fre(d_dn_grp_cnt);
    cap_grp_cells = 0;
    if ((err = cudaMalloc(&d_sorted_cells, need_c * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_gu_grp_exp, 16u * need_c * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_gu_grp_off, 16u * need_c * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_gu_grp_cnt, 16u * need_c * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_dn_grp_exp, 16u * need_c * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_dn_grp_off, 16u * need_c * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_dn_grp_cnt, 16u * need_c * sizeof(int32_t))) != cudaSuccess) return err;
    cap_grp_cells = need_c;
  }
  return cudaSuccess;
}

cudaError_t Fitq2ActScratch::ensure_moe(int max_rows, int top_k, int hidden_dim, int inter_dim,
                                        bool need_gu_buf, bool need_down_tmp) {
  cudaError_t err = ensure_linear(max_rows, std::max(hidden_dim, inter_dim), 16);
  if (err != cudaSuccess) return err;

  const size_t n_cells = static_cast<size_t>(max_rows) * static_cast<size_t>(top_k);
  if (d_gu_counts == nullptr) {
    if ((err = cudaMalloc(&d_gu_counts, 16 * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_down_counts, 16 * sizeof(int32_t))) != cudaSuccess) return err;
  }
  if (n_cells > cap_cells || d_gu_cells == nullptr) {
    if (d_gu_cells) cudaFree(d_gu_cells);
    if (d_down_cells) cudaFree(d_down_cells);
    d_gu_cells = nullptr;
    d_down_cells = nullptr;
    cap_cells = 0;
    const size_t alloc_c = std::max<size_t>(n_cells, 64u);
    if ((err = cudaMalloc(&d_gu_cells, 16u * alloc_c * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_down_cells, 16u * alloc_c * sizeof(int32_t))) != cudaSuccess) return err;
    cap_cells = alloc_c;
  }
  const size_t need_mid = n_cells * static_cast<size_t>(inter_dim);
  if ((err = grow_buf(d_moe_mid, cap_moe_mid_floats, need_mid)) != cudaSuccess) return err;
  if ((err = grow_buf(d_mid_a8, cap_mid_a8_bytes, need_mid)) != cudaSuccess) return err;
  const size_t need_mid_meta = n_cells * static_cast<size_t>((inter_dim + 15) / 16);
  size_t c_msc = cap_mid_meta_elems, c_msa = cap_mid_meta_elems;
  if ((err = grow_buf(d_mid_scale, c_msc, need_mid_meta)) != cudaSuccess) return err;
  if ((err = grow_buf(d_mid_sum_a, c_msa, need_mid_meta)) != cudaSuccess) return err;
  cap_mid_meta_elems = std::min(c_msc, c_msa);

  if (need_gu_buf) {
    if ((err = grow_buf(d_moe_gu, cap_moe_gu_floats, n_cells * 2u * static_cast<size_t>(inter_dim))) != cudaSuccess) {
      return err;
    }
  }
  if (need_down_tmp) {
    if ((err = grow_buf(d_moe_down_tmp, cap_moe_down_floats, n_cells * static_cast<size_t>(hidden_dim))) != cudaSuccess) {
      return err;
    }
  }
  return cudaSuccess;
}

// ---- Public Launch Functions ----

cudaError_t launch_fitq2_rot_in_f32(const float* d_x, int M, int K,
                                    const uint32_t* d_sig_in, int rot_in,
                                    float* d_out, cudaStream_t stream) {
  if (M <= 0 || K <= 0) return cudaSuccess;
  if (rot_in <= 1) {
    if (d_out != d_x) {
      return cudaMemcpyAsync(d_out, d_x, static_cast<size_t>(M) * K * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream);
    }
    return cudaSuccess;
  }
  if ((K % rot_in) != 0 || (rot_in & (rot_in - 1)) != 0 || rot_in > 4096) {
    return cudaErrorInvalidValue;
  }
  const int n_blks = K / rot_in;
  const int threads = std::min(256, std::max(32, rot_in >> 1));
  const size_t smem = static_cast<size_t>(rot_in) * sizeof(float);
  k_fitq2_rot_in<float><<<dim3(n_blks, M), threads, smem, stream>>>(d_x, M, K, d_sig_in, rot_in, d_out);
  return cudaGetLastError();
}

cudaError_t launch_fitq2_rot_in_f16_to_f32(const __half* d_x, int M, int K,
                                           const uint32_t* d_sig_in, int rot_in,
                                           float* d_out, cudaStream_t stream) {
  if (M <= 0 || K <= 0) return cudaSuccess;
  if (rot_in <= 1) {
    const size_t n = static_cast<size_t>(M) * K;
    const int blocks = static_cast<int>((n + 255u) / 256u);
    k_fitq2_cast_f16_to_f32<<<blocks, 256, 0, stream>>>(d_x, d_out, n);
    return cudaGetLastError();
  }
  if ((K % rot_in) != 0 || (rot_in & (rot_in - 1)) != 0 || rot_in > 4096) {
    return cudaErrorInvalidValue;
  }
  const int n_blks = K / rot_in;
  const int threads = std::min(256, std::max(32, rot_in >> 1));
  const size_t smem = static_cast<size_t>(rot_in) * sizeof(float);
  k_fitq2_rot_in<__half><<<dim3(n_blks, M), threads, smem, stream>>>(d_x, M, K, d_sig_in, rot_in, d_out);
  return cudaGetLastError();
}

cudaError_t launch_fitq2_quantize_a8(const float* d_x, int M, int K, int b_a8,
                                     int8_t* d_a8, float* d_scale, int32_t* d_sum_a,
                                     cudaStream_t stream) {
  if (M <= 0 || K <= 0) return cudaSuccess;
  if (b_a8 <= 0 || (K % b_a8) != 0) return cudaErrorInvalidValue;
  const int total_warps = M * (K / b_a8);
  const int blocks = (total_warps + 3) / 4;
  k_fitq2_quantize_a8<<<blocks, 128, 0, stream>>>(d_x, M, K, b_a8, d_a8, d_scale, d_sum_a);
  return cudaGetLastError();
}

cudaError_t launch_fitq2_rot_quant_a8_f32(const float* d_x, int M, int K,
                                          const uint32_t* d_sig_in, int rot_in, int b_a8,
                                          int8_t* d_a8, float* d_scale, int32_t* d_sum_a,
                                          float* d_rot_tmp, cudaStream_t stream) {
  if (M <= 0 || K <= 0) return cudaSuccess;
  if (b_a8 <= 0 || (K % b_a8) != 0) return cudaErrorInvalidValue;
  if (rot_in == 128 && b_a8 == 128 && (K % 128) == 0) {
    const int total_warps = M * (K >> 7);
    const int blocks = (total_warps + 3) / 4;
    k_fitq2_rot128_quant_a8<float><<<blocks, 128, 0, stream>>>(
        d_x, M, K, d_sig_in, d_a8, d_scale, d_sum_a);
    return cudaGetLastError();
  }
  const float* x_qsrc = d_x;
  if (rot_in > 1) {
    if (d_rot_tmp == nullptr) return cudaErrorInvalidValue;
    const cudaError_t err = launch_fitq2_rot_in_f32(d_x, M, K, d_sig_in, rot_in, d_rot_tmp, stream);
    if (err != cudaSuccess) return err;
    x_qsrc = d_rot_tmp;
  }
  return launch_fitq2_quantize_a8(x_qsrc, M, K, b_a8, d_a8, d_scale, d_sum_a, stream);
}

cudaError_t launch_fitq2_rot_quant_a8_f16(const __half* d_x, int M, int K,
                                          const uint32_t* d_sig_in, int rot_in, int b_a8,
                                          int8_t* d_a8, float* d_scale, int32_t* d_sum_a,
                                          float* d_rot_tmp, cudaStream_t stream) {
  if (M <= 0 || K <= 0) return cudaSuccess;
  if (b_a8 <= 0 || (K % b_a8) != 0) return cudaErrorInvalidValue;
  if (rot_in == 128 && b_a8 == 128 && (K % 128) == 0) {
    const int total_warps = M * (K >> 7);
    const int blocks = (total_warps + 3) / 4;
    k_fitq2_rot128_quant_a8<__half><<<blocks, 128, 0, stream>>>(
        d_x, M, K, d_sig_in, d_a8, d_scale, d_sum_a);
    return cudaGetLastError();
  }
  if (d_rot_tmp == nullptr) return cudaErrorInvalidValue;
  const cudaError_t err = launch_fitq2_rot_in_f16_to_f32(d_x, M, K, d_sig_in, rot_in, d_rot_tmp, stream);
  if (err != cudaSuccess) return err;
  return launch_fitq2_quantize_a8(d_rot_tmp, M, K, b_a8, d_a8, d_scale, d_sum_a, stream);
}

cudaError_t launch_fitq2_inv_rot_out_f32(const float* d_y_in, int M, int N,
                                         const uint32_t* d_sig_out, int rot_out,
                                         float* d_y_out, bool add_to_y,
                                         cudaStream_t stream) {
  if (M <= 0 || N <= 0 || rot_out <= 1) return cudaSuccess;
  if ((N % rot_out) != 0 || (rot_out & (rot_out - 1)) != 0 || rot_out > 4096) {
    return cudaErrorInvalidValue;
  }
  const int n_blks = N / rot_out;
  const int threads = std::min(256, std::max(32, rot_out >> 1));
  const size_t smem = static_cast<size_t>(rot_out) * sizeof(float);
  k_fitq2_inv_rot_out<<<dim3(n_blks, M), threads, smem, stream>>>(
      d_y_in, M, N, d_sig_out, rot_out, d_y_out, add_to_y ? 1 : 0);
  return cudaGetLastError();
}

cudaError_t launch_fitq2_linear_prequant_a8(const Fitq2MatDesc& mat,
                                            const int8_t* d_a8, const float* d_scale, const int32_t* d_sum_a,
                                            int M, int b_a8,
                                            float* d_y_out, Fitq2ActScratch& scratch,
                                            bool add_to_y, cudaStream_t stream) {
  if (!mat.valid() || M <= 0 || b_a8 <= 0 || (mat.K % b_a8) != 0) return cudaErrorInvalidValue;
  const bool need_rot_out = (mat.rot_out > 1);
  const Fitq2DevProps dp = get_fitq2_dev_props();

#if defined(CX_ARCH_PACK_HOPPER)
  // Native Hopper sm_90a 3-WG 128x256 TMA+WGMMA (1,979 TOPS) for M >= 128 (A/B proved +79% on Dense 4096x4096 M=256;
  // M == 1 stays on k_fitq2_packed_a8_smalln which is 4.5x faster on H100: 0.018 ms vs 0.082 ms!).
  // Evaluated BEFORE allocating d_rot_tmp so fused rot_out==128 avoids unnecessary multi-GiB scratch allocation.
  if (mat.kind == StorageKind::Packed && dp.cc == 90 && M >= 128 && b_a8 == 128 &&
      (mat.K & 127) == 0 && (mat.N & 15) == 0 &&
      ((reinterpret_cast<uintptr_t>(mat.d_streams) & 15u) == 0u) &&
      (d_a8 != scratch.d_mid_a8) &&
      (!need_rot_out || (mat.rot_out == 128 && (mat.N & 127) == 0))) {
    vx::arch::hopper::HopperOutSeg4 hseg =
        vx::arch::hopper::HopperOutSeg4::single(d_y_out, mat.N, mat.N);
    if (vx::arch::hopper::hopper_launch_fitq2_prefill_wgmma_ex(
            static_cast<uint8_t>(mat.code), mat.d_streams, mat.d_s_row,
            need_rot_out ? mat.d_sig_out : nullptr, mat.unit, need_rot_out && (mat.rot_out == 128),
            d_a8, d_scale, d_sum_a, nullptr, hseg,
            M, mat.N, mat.K, add_to_y, stream)) {
      return cudaGetLastError();
    }
    // Pre-output refusals clear thread-local CUDA error so fallback is clean; mid-strip errors propagate immediately.
    const cudaError_t herr = cudaGetLastError();
    if (herr != cudaSuccess) return herr;
  }
#endif

  float* target = d_y_out;
  int target_add = add_to_y ? 1 : 0;
  if (need_rot_out) {
    // Grow ONLY d_rot_tmp so caller-owned or scratch.d_a8 pointers are never invalidated!
    const cudaError_t err = scratch.ensure_rot_tmp(static_cast<size_t>(M) * static_cast<size_t>(mat.N));
    if (err != cudaSuccess) return err;
    target = scratch.d_rot_tmp;
    target_add = 0;
  }

  const bool a8_aligned16 = ((reinterpret_cast<uintptr_t>(d_a8) & 15u) == 0u);
  const bool imma_ok = (dp.cc >= 75) && a8_aligned16 && ((mat.K % 32) == 0) && ((b_a8 % 32) == 0) &&
                       vx::gpu::compiled_binary_has_sm75_imma();

  cudaError_t err = cudaSuccess;
  if (mat.kind == StorageKind::Packed) {
    if ((mat.N % 16) != 0 || (mat.K % 16) != 0 || (b_a8 % 16) != 0) return cudaErrorInvalidValue;
    const int tr_n = mat.N >> 4;
    const bool hmma70_ok = (dp.cc == 70) && a8_aligned16 && (b_a8 <= 1024) && fitq2_hmma_sm70_available();
    err = dispatch_fitq2_code(mat.code, [&]<Fitq2Code CODE>() -> cudaError_t {
      if (M == 1 && tr_n <= 12 * dp.sm_count && (mat.K / b_a8) >= 4) {
        k_fitq2_packed_a8_smalln<CODE><<<tr_n, 128, 0, stream>>>(
            mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
            mat.N, mat.K, b_a8, mat.unit, target_add);
      } else if (M == 1) {
        const dim3 grid((tr_n + 3) / 4, 1);
        k_fitq2_packed_a8<CODE, 1><<<grid, 128, 0, stream>>>(
            mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
            M, mat.N, mat.K, b_a8, mat.unit, target_add);
      } else if (M >= 128 && (imma_ok || hmma70_ok) && (d_a8 != scratch.d_mid_a8)) {
        // L2-Strip 2-Pass Prefill: decodes each 16x16 FITQ 2.0 tile ONCE into an L2-resident tile-major s8 strip
        // (~2 MiB -> 100% L2 hit on RTX 3060/T4/V100/L4/H100!) then runs pure zero-decode Tensor Core GEMM.
        constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
        constexpr int32_t c2_eff = static_cast<int32_t>(spec.c256) / 128 - ((spec.q_max > 127) ? 256 : 0);
        const int align_rows = imma_ok ? 128 : 64;
        const size_t target_strip_bytes = 32ull * 1024ull * 1024ull;
        int n_strip_max = static_cast<int>(target_strip_bytes / static_cast<size_t>(mat.K));
        n_strip_max = (n_strip_max / align_rows) * align_rows;
        if (n_strip_max < align_rows) n_strip_max = align_rows;
        if (n_strip_max > mat.N) n_strip_max = mat.N;
        const cudaError_t gerr = scratch.ensure_mid_a8(
            static_cast<size_t>(n_strip_max) * static_cast<size_t>(mat.K));
        if (gerr != cudaSuccess) return gerr;
        const int tc_k = mat.K >> 4;
        for (int r0 = 0; r0 < mat.N; r0 += n_strip_max) {
          const int n_strip = std::min(n_strip_max, mat.N - r0);
          const int tr_strip = n_strip >> 4;
          const dim3 ugrid(static_cast<unsigned>(tc_k), static_cast<unsigned>((tr_strip + 3) / 4));
          k_fitq2_unpack_strip_s8<CODE><<<ugrid, 128, 0, stream>>>(
              mat.d_streams, scratch.d_mid_a8, tr_n, r0 >> 4, tr_strip, tc_k);
          if (imma_ok) {
            const dim3 ggrid(static_cast<unsigned>((n_strip + 127) / 128), static_cast<unsigned>((M + 63) / 64));
            k_fitq2_s8_strip_imma<<<ggrid, 256, 0, stream>>>(
                scratch.d_mid_a8, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
                M, mat.N, r0, n_strip, mat.K, b_a8, c2_eff, mat.unit, target_add);
          } else {
            const dim3 ggrid(static_cast<unsigned>((n_strip + 63) / 64), static_cast<unsigned>((M + 63) / 64));
            k_fitq2_s8_strip_hmma_sm70<<<ggrid, 256, 0, stream>>>(
                scratch.d_mid_a8, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
                M, mat.N, r0, n_strip, mat.K, b_a8, c2_eff, mat.unit, target_add);
          }
          const cudaError_t lerr = cudaGetLastError();
          if (lerr != cudaSuccess) return lerr;
        }
      } else if (M >= 4 && imma_ok) {
        if (M <= 32 && dp.sm_count >= 80 && tr_n <= 4 * dp.sm_count && (mat.K / b_a8) >= 4) {
          const dim3 grid(tr_n, (M + 15) / 16);
          k_fitq2_packed_a8_imma_splitk16<CODE><<<grid, 128, 0, stream>>>(
              mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
              M, mat.N, mat.K, b_a8, mat.unit, target_add);
        } else if (M <= 32) {
          const dim3 grid((tr_n + 3) / 4, (M + 15) / 16);
          k_fitq2_packed_a8_imma<CODE, 16><<<grid, 128, 0, stream>>>(
              mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
              M, mat.N, mat.K, b_a8, mat.unit, target_add);
        } else {
          const dim3 grid((tr_n + 3) / 4, (M + 63) / 64);
          k_fitq2_packed_a8_imma<CODE, 64><<<grid, 128, 0, stream>>>(
              mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
              M, mat.N, mat.K, b_a8, mat.unit, target_add);
        }
      } else if (M >= 8 && hmma70_ok) {
        if (M <= 32) {
          const dim3 grid((tr_n + 3) / 4, (M + 31) / 32);
          k_fitq2_packed_a8_hmma_sm70<CODE, 32><<<grid, 128, 0, stream>>>(
              mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
              M, mat.N, mat.K, b_a8, mat.unit, target_add);
        } else {
          const dim3 grid((tr_n + 3) / 4, (M + 63) / 64);
          k_fitq2_packed_a8_hmma_sm70<CODE, 64><<<grid, 128, 0, stream>>>(
              mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
              M, mat.N, mat.K, b_a8, mat.unit, target_add);
        }
      } else if (M >= 8 && a8_aligned16) {
        const dim3 grid((tr_n + 3) / 4, (M + 7) / 8);
        k_fitq2_packed_a8_smem<CODE, 8><<<grid, 128, 0, stream>>>(
            mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
            M, mat.N, mat.K, b_a8, mat.unit, target_add);
      } else {
        const dim3 grid((tr_n + 3) / 4, (M + 3) / 4);
        k_fitq2_packed_a8<CODE, 4><<<grid, 128, 0, stream>>>(
            mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
            M, mat.N, mat.K, b_a8, mat.unit, target_add);
      }
      return cudaGetLastError();
    });
  } else if (mat.kind == StorageKind::Plain8) {
    const bool u8_aligned4 = ((reinterpret_cast<uintptr_t>(mat.d_u8) & 3u) == 0u);
    if (M >= 4 && imma_ok && u8_aligned4) {
      if (M <= 32) {
        const dim3 grid((mat.N + 63) / 64, (M + 15) / 16);
        k_fitq2_plain8_a8_imma<16><<<grid, 128, 0, stream>>>(
            mat.d_u8, mat.d_s_row, d_a8, d_scale, target,
            M, mat.N, mat.K, b_a8, target_add);
      } else {
        const dim3 grid((mat.N + 63) / 64, (M + 63) / 64);
        k_fitq2_plain8_a8_imma<64><<<grid, 128, 0, stream>>>(
            mat.d_u8, mat.d_s_row, d_a8, d_scale, target,
            M, mat.N, mat.K, b_a8, target_add);
      }
    } else if (M >= 4) {
      const dim3 grid((mat.N + 3) / 4, (M + 7) / 8);
      k_fitq2_plain8_a8_rtile8<<<grid, 128, 0, stream>>>(
          mat.d_u8, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
          M, mat.N, mat.K, b_a8, target_add);
    } else {
      const dim3 grid((mat.N + 3) / 4, M);
      k_fitq2_plain8_a8<<<grid, 128, 0, stream>>>(
          mat.d_u8, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
          M, mat.N, mat.K, b_a8, target_add);
    }
    err = cudaGetLastError();
  } else {
    return cudaErrorInvalidValue;
  }
  if (err != cudaSuccess) return err;

  if (need_rot_out) {
    err = launch_fitq2_inv_rot_out_f32(target, M, mat.N, mat.d_sig_out, mat.rot_out, d_y_out, add_to_y, stream);
  }
  return err;
}

cudaError_t launch_fitq2_linear_f32(const Fitq2MatDesc& mat,
                                    const float* d_x, int M,
                                    float* d_y_out, Fitq2ActScratch& scratch,
                                    bool use_a8, bool add_to_y, bool force_a8,
                                    cudaStream_t stream) {
  if (!mat.valid() || M <= 0) return cudaErrorInvalidValue;
  const bool do_a8 = (mat.kind != StorageKind::Exact) && (force_a8 || (use_a8 && mat.rot_in > 1));

  if (do_a8) {
    const int b_a8 = static_cast<int>(effective_a8_block_size(mat.K, mat.a8_block_size));
    cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), b_a8);
    if (err != cudaSuccess) return err;
    err = launch_fitq2_rot_quant_a8_f32(
        d_x, M, mat.K, mat.d_sig_in, mat.rot_in, b_a8,
        scratch.d_a8, scratch.d_scale, scratch.d_sum_a, scratch.d_rot_tmp, stream);
    if (err != cudaSuccess) return err;
    return launch_fitq2_linear_prequant_a8(
        mat, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, M, b_a8, d_y_out, scratch, add_to_y, stream);
  }

  // Exact FP32-activation path (normative for rot_in == 1 or StorageKind::Exact).
  const float* x_use = d_x;
  if (mat.rot_in > 1) {
    cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), 16);
    if (err != cudaSuccess) return err;
    err = launch_fitq2_rot_in_f32(d_x, M, mat.K, mat.d_sig_in, mat.rot_in, scratch.d_rot_tmp, stream);
    if (err != cudaSuccess) return err;
    x_use = scratch.d_rot_tmp;
  }

  const bool need_rot_out = (mat.rot_out > 1);
  float* target = d_y_out;
  int target_add = add_to_y ? 1 : 0;
  if (need_rot_out) {
    cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), 16);
    if (err != cudaSuccess) return err;
    if (x_use == scratch.d_rot_tmp) {
      // Both rot_in > 1 and rot_out > 1 on exact path: write to d_y_out first if !add_to_y, else require scratch.
      if (!add_to_y) {
        target = d_y_out;
        target_add = 0;
      } else {
        // Use d_moe_down_tmp as secondary temp if needed, or grow it cleanly.
        err = grow_buf(scratch.d_moe_down_tmp, scratch.cap_moe_down_floats, static_cast<size_t>(M) * mat.N);
        if (err != cudaSuccess) return err;
        target = scratch.d_moe_down_tmp;
        target_add = 0;
      }
    } else {
      target = scratch.d_rot_tmp;
      target_add = 0;
    }
  }

  cudaError_t err = cudaSuccess;
  if (mat.kind == StorageKind::Packed) {
    const int tr_n = mat.N >> 4;
    const dim3 grid((tr_n + 3) / 4, M);
    err = dispatch_fitq2_code(mat.code, [&]<Fitq2Code CODE>() -> cudaError_t {
      k_fitq2_packed_exact<CODE><<<grid, 128, 0, stream>>>(
          mat.d_streams, mat.d_s_row, x_use, target, M, mat.N, mat.K, mat.unit, target_add);
      return cudaGetLastError();
    });
  } else if (mat.kind == StorageKind::Plain8) {
    const dim3 grid((mat.N + 3) / 4, M);
    k_fitq2_plain8_exact<<<grid, 128, 0, stream>>>(
        mat.d_u8, mat.d_s_row, x_use, target, M, mat.N, mat.K, target_add);
    err = cudaGetLastError();
  } else if (mat.kind == StorageKind::Exact) {
    const dim3 grid((mat.N + 3) / 4, M);
    k_fitq2_exact_mat<<<grid, 128, 0, stream>>>(
        mat.d_u8, mat.exact_dtype, x_use, target, M, mat.N, mat.K, target_add);
    err = cudaGetLastError();
  } else {
    return cudaErrorInvalidValue;
  }
  if (err != cudaSuccess) return err;

  if (need_rot_out) {
    err = launch_fitq2_inv_rot_out_f32(target, M, mat.N, mat.d_sig_out, mat.rot_out, d_y_out, add_to_y, stream);
  }
  return err;
}

cudaError_t launch_fitq2_linear_f16(const Fitq2MatDesc& mat,
                                    const __half* d_x, int M,
                                    float* d_y_out, Fitq2ActScratch& scratch,
                                    bool use_a8, bool add_to_y, bool force_a8,
                                    cudaStream_t stream) {
  if (!mat.valid() || M <= 0) return cudaErrorInvalidValue;
  const bool do_a8 = (mat.kind != StorageKind::Exact) && (force_a8 || (use_a8 && mat.rot_in > 1));
  if (do_a8) {
    const int b_a8 = static_cast<int>(effective_a8_block_size(mat.K, mat.a8_block_size));
    cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), b_a8);
    if (err != cudaSuccess) return err;
    err = launch_fitq2_rot_quant_a8_f16(
        d_x, M, mat.K, mat.d_sig_in, mat.rot_in, b_a8,
        scratch.d_a8, scratch.d_scale, scratch.d_sum_a, scratch.d_rot_tmp, stream);
    if (err != cudaSuccess) return err;
    return launch_fitq2_linear_prequant_a8(
        mat, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, M, b_a8, d_y_out, scratch, add_to_y, stream);
  }
  cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), 16);
  if (err != cudaSuccess) return err;
  err = launch_fitq2_rot_in_f16_to_f32(d_x, M, mat.K, nullptr, 1, scratch.d_rot_tmp, stream);
  if (err != cudaSuccess) return err;
  return launch_fitq2_linear_f32(mat, scratch.d_rot_tmp, M, d_y_out, scratch, false, add_to_y, false, stream);
}

cudaError_t launch_fitq2_moe_routed_f32(const Fitq2MoeLayerMeta& meta,
                                        const float* d_x, int M,
                                        const int32_t* d_topk_ids, const float* d_topk_weights, int top_k,
                                        float* d_y_out, Fitq2ActScratch& scratch,
                                        bool add_to_y, float swiglu_limit,
                                        cudaStream_t stream) {
  if (M <= 0 || top_k <= 0) return cudaSuccess;
  if (!add_to_y) {
    const cudaError_t zerr = cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * meta.hidden_dim * sizeof(float), stream);
    if (zerr != cudaSuccess) return zerr;
  }
  if (meta.gu_code_mask == 0 || meta.down_code_mask == 0 || meta.d_experts == nullptr || meta.n_experts <= 0) {
    return cudaSuccess;  // All experts CPU-offloaded
  }

  const int H = meta.hidden_dim;
  const int I = meta.inter_dim;
  const int n_cells = M * top_k;
  const int b_a8_h = static_cast<int>(effective_a8_block_size(H, meta.a8_block_size));
  const int b_a8_i = static_cast<int>(effective_a8_block_size(I, meta.a8_block_size));

  cudaError_t err = scratch.ensure_moe(M, top_k, H, I, meta.any_gu_rot_out || meta.any_split_gu, meta.any_down_rot_out);
  if (err != cudaSuccess) return err;

  const Fitq2DevProps dp = get_fitq2_dev_props();

  // 1. Rotate & Block-128 A8-quantize input activations ONCE for all tokens (1-launch warp-in-reg when rot_in==128).
  const int gu_rot = meta.shared_gu_rot_in ? meta.gu_rot_in : 1;
  const uint32_t* gu_sig = meta.shared_gu_rot_in ? meta.d_shared_gu_sig_in : nullptr;
  err = launch_fitq2_rot_quant_a8_f32(
      d_x, M, H, gu_sig, gu_rot, b_a8_h,
      scratch.d_a8, scratch.d_scale, scratch.d_sum_a, scratch.d_rot_tmp, stream);
  if (err != cudaSuccess) return err;

  const int tr_i = I >> 4;
  const int tr_h = H >> 4;
  const int grid_y_cells = std::min(n_cells, 65535);
  static const int moe_grp_min_avg = []() {
    const char* s = std::getenv("VX_FITQ2_MOE_GRP_MIN_AVG");
    return (s && s[0]) ? std::atoi(s) : 2;
  }();
  // Use grouped path ONLY when avg tokens/expert >= moe_grp_min_avg (else 1-tok/expert M=16 runs high-occupancy Split-K!)
  // Also force grouped when n_cells > 65535 (ungrouped launches use grid.y = n_cells).
  const bool use_grouped = (M > 1) && ((n_cells >= moe_grp_min_avg * std::max(1, meta.n_experts)) || (n_cells > 65535));
  const bool imma_ok = (dp.cc >= 75) && vx::gpu::compiled_binary_has_sm75_imma();
  const bool hmma70_ok = (dp.cc == 70) && fitq2_hmma_sm70_available();
  const bool use_gu_imma = use_grouped && imma_ok && (n_cells >= 2 * std::max(1, meta.n_experts)) && ((H % 32) == 0) && ((b_a8_h % 32) == 0);
  const bool use_dn_imma = use_grouped && imma_ok && (n_cells >= 2 * std::max(1, meta.n_experts)) && ((I % 32) == 0) && ((b_a8_i % 32) == 0);
  const bool use_gu_hmma70 = use_grouped && hmma70_ok && (M >= 8) && (b_a8_h <= 1024);
  const bool use_dn_hmma70 = use_grouped && hmma70_ok && (M >= 8) && (b_a8_i <= 1024);

  // Tight upper bound on grouped launches: eliminates up to 97% empty no-op CTAs on large-M MoE!
  const int gu_gmax = (use_gu_imma || use_gu_hmma70) ? 16 : 8;
  const int dn_gmax = (use_dn_imma || use_dn_hmma70) ? 16 : 8;
  const int gu_grid_y = std::min(grid_y_cells, meta.n_experts + (n_cells + gu_gmax - 1) / gu_gmax);
  const int dn_grid_y = std::min(grid_y_cells, meta.n_experts + (n_cells + dn_gmax - 1) / dn_gmax);

  // 2. Bucket (M == 1 or sparse 1-tok/expert) or Zero-D2H-Sync GPU Expert Grouping.
  if (use_grouped) {
    err = scratch.ensure_moe_groups(meta.n_experts, n_cells);
    if (err != cudaSuccess) return err;
    k_fitq2_moe_group_experts<<<1, 256, 0, stream>>>(
        meta.d_experts, meta.n_experts, d_topk_ids, n_cells, gu_gmax, dn_gmax,
        scratch.d_exp_counts, scratch.d_exp_offsets, scratch.d_exp_cursor, scratch.d_sorted_cells,
        scratch.d_gu_n_grps, scratch.d_gu_grp_exp, scratch.d_gu_grp_off, scratch.d_gu_grp_cnt,
        scratch.d_dn_n_grps, scratch.d_dn_grp_exp, scratch.d_dn_grp_off, scratch.d_dn_grp_cnt);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
  } else {
    k_fitq2_moe_bucket<<<1, 256, 0, stream>>>(
        meta.d_experts, meta.n_experts, d_topk_ids, n_cells,
        scratch.d_gu_counts, scratch.d_down_counts, scratch.d_gu_cells, scratch.d_down_cells);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
  }

  // Count active code buckets so per-bucket M=1 occupancy estimate accounts for mixed-code splits.
  auto popcount16 = [](uint16_t m) -> int {
    int c = 0;
    while (m != 0u) {
      c += static_cast<int>(m & 1u);
      m >>= 1u;
    }
    return c > 0 ? c : 1;
  };
  const int gu_slots = popcount16(meta.gu_code_mask);
  const int dn_slots = popcount16(meta.down_code_mask);
  const int gu_cells_per_slot = (n_cells + gu_slots - 1) / gu_slots;
  const int dn_cells_per_slot = (n_cells + dn_slots - 1) / dn_slots;

  // 3. Launch mixed-code gate_up + SwiGLU kernels (1..3 launches, zero D2H sync).
  const bool use_gu_splitk = (!use_grouped) && (tr_i * gu_cells_per_slot <= 24 * dp.sm_count) && ((H / b_a8_h) >= 4);
  for (int slot = 0; slot < 16; ++slot) {
    if ((meta.gu_code_mask & (1u << slot)) == 0u) continue;
    if (slot == 0) {
      if (use_grouped) {
        const dim3 grid((I + 3) / 4, gu_grid_y);
        k_fitq2_moe_gate_up_plain8_grouped<<<grid, 128, 0, stream>>>(
            meta.d_experts, top_k, scratch.d_sorted_cells,
            scratch.d_gu_n_grps, scratch.d_gu_grp_exp, scratch.d_gu_grp_off, scratch.d_gu_grp_cnt,
            scratch.d_a8, scratch.d_scale, scratch.d_sum_a,
            H, I, b_a8_h, swiglu_limit, scratch.d_moe_mid);
      } else {
        const dim3 grid((I + 3) / 4, n_cells);
        k_fitq2_moe_gate_up_plain8<<<grid, 128, 0, stream>>>(
            meta.d_experts, d_topk_ids, top_k,
            scratch.d_gu_counts, scratch.d_gu_cells, n_cells,
            scratch.d_a8, scratch.d_scale, scratch.d_sum_a,
            H, I, b_a8_h, swiglu_limit, scratch.d_moe_mid);
      }
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
    } else {
      err = dispatch_fitq2_code(static_cast<Fitq2Code>(slot), [&]<Fitq2Code CODE>() -> cudaError_t {
        if (use_gu_imma) {
          const dim3 grid((tr_i + 3) / 4, gu_grid_y);
          k_fitq2_moe_gate_up_grouped_imma<CODE><<<grid, 128, 0, stream>>>(
              meta.d_experts, top_k, scratch.d_sorted_cells,
              scratch.d_gu_n_grps, scratch.d_gu_grp_exp, scratch.d_gu_grp_off, scratch.d_gu_grp_cnt, n_cells,
              scratch.d_a8, scratch.d_scale, scratch.d_sum_a,
              H, I, b_a8_h, swiglu_limit, scratch.d_moe_mid);
        } else if (use_gu_hmma70) {
          const dim3 grid((tr_i + 3) / 4, gu_grid_y);
          k_fitq2_moe_gate_up_grouped_hmma_sm70<CODE><<<grid, 128, 0, stream>>>(
              meta.d_experts, top_k, scratch.d_sorted_cells,
              scratch.d_gu_n_grps, scratch.d_gu_grp_exp, scratch.d_gu_grp_off, scratch.d_gu_grp_cnt, n_cells,
              scratch.d_a8, scratch.d_scale, scratch.d_sum_a,
              H, I, b_a8_h, swiglu_limit, scratch.d_moe_mid);
        } else if (use_grouped) {
          const dim3 grid((tr_i + 3) / 4, gu_grid_y);
          k_fitq2_moe_gate_up_grouped<CODE, 8><<<grid, 128, 0, stream>>>(
              meta.d_experts, top_k, scratch.d_sorted_cells,
              scratch.d_gu_n_grps, scratch.d_gu_grp_exp, scratch.d_gu_grp_off, scratch.d_gu_grp_cnt, n_cells,
              scratch.d_a8, scratch.d_scale, scratch.d_sum_a,
              H, I, b_a8_h, swiglu_limit, scratch.d_moe_mid);
        } else if (use_gu_splitk) {
          const dim3 grid(tr_i, n_cells);
          k_fitq2_moe_gate_up_m1_splitk<CODE><<<grid, 128, 0, stream>>>(
              meta.d_experts, d_topk_ids, top_k,
              scratch.d_gu_counts, scratch.d_gu_cells, n_cells,
              scratch.d_a8, scratch.d_scale, scratch.d_sum_a,
              H, I, b_a8_h, swiglu_limit, scratch.d_moe_mid);
        } else {
          const dim3 grid((tr_i + 3) / 4, n_cells);
          k_fitq2_moe_gate_up_fused<CODE><<<grid, 128, 0, stream>>>(
              meta.d_experts, d_topk_ids, top_k,
              scratch.d_gu_counts, scratch.d_gu_cells, n_cells,
              scratch.d_a8, scratch.d_scale, scratch.d_sum_a,
              H, I, b_a8_h, swiglu_limit, scratch.d_moe_mid);
        }
        return cudaGetLastError();
      });
      if (err != cudaSuccess) return err;
    }
  }

  // 4. Per-cell down_rot_in FWHT + Block-128 A8 quantization of intermediate activations.
  // Fast 1-launch warp-in-register fused kernel when all VRAM experts have down_rot_in in {1, 128} and b_a8_i == 128!
  if (meta.all_down_rot_in_1_or_128 && b_a8_i == 128 && (I % 128) == 0) {
    const int total_warps = n_cells * (I >> 7);
    const int blocks = (total_warps + 3) / 4;
    k_fitq2_moe_mid_rot128_quant_a8<<<blocks, 128, 0, stream>>>(
        meta.d_experts, meta.n_experts, d_topk_ids, n_cells, I,
        scratch.d_moe_mid, scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
  } else {
    int max_down_rot = 1;
    if (meta.max_down_rot_in > 0) {
      max_down_rot = meta.max_down_rot_in;
    } else {
      while ((max_down_rot << 1) <= I && (max_down_rot << 1) <= 4096 && ((I % (max_down_rot << 1)) == 0)) {
        max_down_rot <<= 1;
      }
    }
    if (max_down_rot > 1) {
      const int max_blks = std::max(1, I / 16);
      const int threads = std::min(256, std::max(32, max_down_rot >> 1));
      const size_t smem = static_cast<size_t>(max_down_rot) * sizeof(float);
      k_fitq2_moe_mid_rot_in<<<dim3(max_blks, grid_y_cells), threads, smem, stream>>>(
          meta.d_experts, meta.n_experts, d_topk_ids, n_cells, I, scratch.d_moe_mid);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
    }
    err = launch_fitq2_quantize_a8(
        scratch.d_moe_mid, n_cells, I, b_a8_i,
        scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, stream);
    if (err != cudaSuccess) return err;
  }

  // 5. Launch mixed-code down projection kernels (1..3 launches, zero D2H sync).
  const int use_tmp = meta.any_down_rot_out ? 1 : 0;
  const bool use_dn_splitk = (!use_grouped) && (tr_h * dn_cells_per_slot <= 24 * dp.sm_count) && ((I / b_a8_i) >= 4);
  for (int slot = 0; slot < 16; ++slot) {
    if ((meta.down_code_mask & (1u << slot)) == 0u) continue;
    if (slot == 0) {
      if (use_grouped) {
        const dim3 grid((H + 3) / 4, dn_grid_y);
        k_fitq2_moe_down_plain8_grouped<<<grid, 128, 0, stream>>>(
            meta.d_experts, d_topk_weights, top_k, scratch.d_sorted_cells,
            scratch.d_dn_n_grps, scratch.d_dn_grp_exp, scratch.d_dn_grp_off, scratch.d_dn_grp_cnt,
            scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, scratch.d_moe_mid,
            H, I, b_a8_i, d_y_out, scratch.d_moe_down_tmp, use_tmp);
      } else {
        const dim3 grid((H + 3) / 4, n_cells);
        k_fitq2_moe_down_plain8<<<grid, 128, 0, stream>>>(
            meta.d_experts, d_topk_ids, d_topk_weights, top_k,
            scratch.d_down_counts, scratch.d_down_cells, n_cells,
            scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, scratch.d_moe_mid,
            H, I, b_a8_i, d_y_out, scratch.d_moe_down_tmp, use_tmp);
      }
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
    } else {
      err = dispatch_fitq2_code(static_cast<Fitq2Code>(slot), [&]<Fitq2Code CODE>() -> cudaError_t {
        if (use_dn_imma) {
          const dim3 grid((tr_h + 3) / 4, dn_grid_y);
          k_fitq2_moe_down_grouped_imma<CODE><<<grid, 128, 0, stream>>>(
              meta.d_experts, d_topk_weights, top_k, scratch.d_sorted_cells,
              scratch.d_dn_n_grps, scratch.d_dn_grp_exp, scratch.d_dn_grp_off, scratch.d_dn_grp_cnt, n_cells,
              scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, scratch.d_moe_mid,
              H, I, b_a8_i, d_y_out, scratch.d_moe_down_tmp, use_tmp);
        } else if (use_dn_hmma70) {
          const dim3 grid((tr_h + 3) / 4, dn_grid_y);
          k_fitq2_moe_down_grouped_hmma_sm70<CODE><<<grid, 128, 0, stream>>>(
              meta.d_experts, d_topk_weights, top_k, scratch.d_sorted_cells,
              scratch.d_dn_n_grps, scratch.d_dn_grp_exp, scratch.d_dn_grp_off, scratch.d_dn_grp_cnt, n_cells,
              scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, scratch.d_moe_mid,
              H, I, b_a8_i, d_y_out, scratch.d_moe_down_tmp, use_tmp);
        } else if (use_grouped) {
          const dim3 grid((tr_h + 3) / 4, dn_grid_y);
          k_fitq2_moe_down_grouped<CODE, 8><<<grid, 128, 0, stream>>>(
              meta.d_experts, d_topk_weights, top_k, scratch.d_sorted_cells,
              scratch.d_dn_n_grps, scratch.d_dn_grp_exp, scratch.d_dn_grp_off, scratch.d_dn_grp_cnt, n_cells,
              scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, scratch.d_moe_mid,
              H, I, b_a8_i, d_y_out, scratch.d_moe_down_tmp, use_tmp);
        } else if (use_dn_splitk) {
          const dim3 grid(tr_h, n_cells);
          k_fitq2_moe_down_m1_splitk<CODE><<<grid, 128, 0, stream>>>(
              meta.d_experts, d_topk_ids, d_topk_weights, top_k,
              scratch.d_down_counts, scratch.d_down_cells, n_cells,
              scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, scratch.d_moe_mid,
              H, I, b_a8_i, d_y_out, scratch.d_moe_down_tmp, use_tmp);
        } else {
          const dim3 grid((tr_h + 3) / 4, n_cells);
          k_fitq2_moe_down<CODE><<<grid, 128, 0, stream>>>(
              meta.d_experts, d_topk_ids, d_topk_weights, top_k,
              scratch.d_down_counts, scratch.d_down_cells, n_cells,
              scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, scratch.d_moe_mid,
              H, I, b_a8_i, d_y_out, scratch.d_moe_down_tmp, use_tmp);
        }
        return cudaGetLastError();
      });
      if (err != cudaSuccess) return err;
    }
  }

  // 6. Optional inverse output rotation + weighted scatter for experts with `down_rot_out > 1`.
  if (meta.any_down_rot_out) {
    int max_out_rot = 1;
    while ((max_out_rot << 1) <= H && (max_out_rot << 1) <= 4096 && ((H % (max_out_rot << 1)) == 0)) {
      max_out_rot <<= 1;
    }
    if (max_out_rot > 1) {
      const int max_blks = std::max(1, H / 16);
      const int threads = std::min(256, std::max(32, max_out_rot >> 1));
      const size_t smem = static_cast<size_t>(max_out_rot) * sizeof(float);
      k_fitq2_moe_down_inv_rot_scatter<<<dim3(max_blks, grid_y_cells), threads, smem, stream>>>(
          meta.d_experts, meta.n_experts, d_topk_ids, d_topk_weights,
          top_k, n_cells, H, scratch.d_moe_down_tmp, d_y_out);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
    }
  }
  return cudaSuccess;
}

cudaError_t launch_fitq2_table_gather_f32(const Fitq2TableDesc& tbl,
                                          const int64_t* d_row_ids, int count,
                                          float* d_out, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  if (tbl.rows <= 0 || tbl.dim <= 0 || d_row_ids == nullptr || d_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (tbl.kind == StorageKind::PackedRow) {
    const int nrings = (tbl.dim + 255) / 256;
    const int total_warps = count * nrings;
    const int blocks = (total_warps + 3) / 4;
    return dispatch_fitq2_code(tbl.code, [&]<Fitq2Code CODE>() -> cudaError_t {
      k_fitq2_table_gather_packedrow<CODE><<<blocks, 128, 0, stream>>>(
          tbl.d_streams, tbl.d_scales_f16, tbl.rows, tbl.dim, tbl.unit,
          d_row_ids, count, d_out);
      return cudaGetLastError();
    });
  }
  if (tbl.kind == StorageKind::Int8Row || tbl.kind == StorageKind::Exact) {
    const dim3 grid((tbl.dim + 127) / 128, count);
    k_fitq2_table_gather_simple<<<grid, 128, 0, stream>>>(tbl, d_row_ids, count, d_out);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

// ---- Comprehensive Synthetic GPU + CPU AVX2 Parity Check (`vx gpu-kcheck --synthetic`) ----

namespace {

// Helper: zeroes normative ring pad bits in random test streams so pad-bit checks pass cleanly.
void mask_ring_pad_bits(std::vector<uint32_t>& words, size_t n_rings, int nvals, const Fitq2CodeSpec& spec) {
  const int ns = nvals / spec.V;
  const RingWordCounts rc = ring_word_counts(ns, spec);
  const int nw = rc.total();
  const int cpad = 32 * rc.w_c - ns * spec.kS_c;
  const uint32_t cmask = (cpad > 0) ? ((1u << cpad) - 1u) : 0u;
  for (size_t r = 0; r < n_rings; ++r) {
    uint32_t* w = words.data() + r * static_cast<size_t>(nw);
    if (cpad > 0) w[rc.w_c - 1] &= ~cmask;
    if (spec.f_bits == 1 && (ns % 8) == 4) {
      w[rc.w_c + rc.w_f - 1] &= ~0xF0F0F0F0u;
    } else if (spec.f_bits == 3 && (ns % 8) == 4) {
      w[rc.w_c + rc.w_f - 2] &= ~0xC0C0C0C0u;
      w[rc.w_c + rc.w_f - 1] &= ~0xC0C0C0C0u;
    }
  }
}

struct SynthPackedHost {
  Fitq2Code code = Fitq2Code::None;
  int N = 0;
  int K = 0;
  float unit = 0.0f;
  int rot_in = 1;
  int rot_out = 1;
  std::vector<uint32_t> streams;
  std::vector<float> s_row;
  std::vector<uint32_t> sig_in;
  std::vector<uint32_t> sig_out;

  static SynthPackedHost make(Fitq2Code c, int N_, int K_, int rot_in_, int rot_out_, std::mt19937& rng) {
    SynthPackedHost m;
    const Fitq2CodeSpec* sp = fitq2_code_spec(c);
    m.code = c;
    m.N = N_;
    m.K = K_;
    m.unit = default_unit_f32(*sp);
    m.rot_in = rot_in_;
    m.rot_out = rot_out_;
    const size_t n_tiles = static_cast<size_t>(K_ / 16) * static_cast<size_t>(N_ / 16);
    m.streams.resize(n_tiles * static_cast<size_t>(sp->W));
    for (auto& w : m.streams) w = rng();
    mask_ring_pad_bits(m.streams, n_tiles, 256, *sp);
    m.s_row.resize(static_cast<size_t>(N_));
    std::uniform_real_distribution<float> sdist(0.05f, 0.45f);
    for (auto& s : m.s_row) s = sdist(rng);
    if (rot_in_ > 1) {
      m.sig_in.resize(static_cast<size_t>((K_ + 31) / 32));
      for (auto& w : m.sig_in) w = rng();
    }
    if (rot_out_ > 1) {
      m.sig_out.resize(static_cast<size_t>((N_ + 31) / 32));
      for (auto& w : m.sig_out) w = rng();
    }
    return m;
  }

  cpu::CpuMatView cpu_view() const {
    cpu::CpuMatView v;
    v.kind = StorageKind::Packed;
    v.code = code;
    v.N = N;
    v.K = K;
    v.unit = unit;
    v.rot_in = rot_in;
    v.rot_out = rot_out;
    v.a8_block_size = 128;
    v.streams = streams.data();
    v.s_row = s_row.data();
    v.sig_in = sig_in.empty() ? nullptr : sig_in.data();
    v.sig_out = sig_out.empty() ? nullptr : sig_out.data();
    return v;
  }
};

struct DevPackedHolder {
  uint32_t* d_streams = nullptr;
  float* d_s_row = nullptr;
  uint32_t* d_sig_in = nullptr;
  uint32_t* d_sig_out = nullptr;
  Fitq2MatDesc desc{};

  ~DevPackedHolder() { release(); }
  void release() {
    if (d_streams) cudaFree(d_streams);
    if (d_s_row) cudaFree(d_s_row);
    if (d_sig_in) cudaFree(d_sig_in);
    if (d_sig_out) cudaFree(d_sig_out);
    d_streams = nullptr;
    d_s_row = nullptr;
    d_sig_in = nullptr;
    d_sig_out = nullptr;
  }
  bool upload(const SynthPackedHost& h) {
    release();
    if (cudaMalloc(&d_streams, h.streams.size() * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&d_s_row, h.s_row.size() * sizeof(float)) != cudaSuccess) return false;
    if (cudaMemcpy(d_streams, h.streams.data(), h.streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(d_s_row, h.s_row.data(), h.s_row.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (!h.sig_in.empty()) {
      if (cudaMalloc(&d_sig_in, h.sig_in.size() * sizeof(uint32_t)) != cudaSuccess) return false;
      if (cudaMemcpy(d_sig_in, h.sig_in.data(), h.sig_in.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    if (!h.sig_out.empty()) {
      if (cudaMalloc(&d_sig_out, h.sig_out.size() * sizeof(uint32_t)) != cudaSuccess) return false;
      if (cudaMemcpy(d_sig_out, h.sig_out.data(), h.sig_out.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    desc.kind = StorageKind::Packed;
    desc.code = h.code;
    desc.N = h.N;
    desc.K = h.K;
    desc.unit = h.unit;
    desc.rot_in = h.rot_in;
    desc.rot_out = h.rot_out;
    desc.a8_block_size = 128;
    desc.d_streams = d_streams;
    desc.d_s_row = d_s_row;
    desc.d_sig_in = d_sig_in;
    desc.d_sig_out = d_sig_out;
    return true;
  }
};

void compute_max_err(const std::vector<float>& a, const std::vector<float>& b,
                     float& out_max_abs, float& out_rel_l2) {
  double max_abs = 0.0;
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > max_abs) max_abs = d;
    diff_sq += d * d;
    ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  out_max_abs = static_cast<float>(max_abs);
  out_rel_l2 = (ref_sq > 0.0) ? static_cast<float>(std::sqrt(diff_sq / ref_sq)) : 0.0f;
}

// Normative FP64 reference matmul for a synthetic packed matrix (decode -> unrotate in FP64 -> GEMM in FP64).
std::vector<float> ref_fp64_packed_gemm(const SynthPackedHost& h, const std::vector<float>& x, int M) {
  const Fitq2CodeSpec* sp = fitq2_code_spec(h.code);
  const int N = h.N, K = h.K;
  const int tr_n = N / 16, tc_n = K / 16;
  std::vector<float> w_rot(static_cast<size_t>(N) * K);
  uint8_t q[256];
  for (int kt = 0; kt < tc_n; ++kt) {
    for (int nt = 0; nt < tr_n; ++nt) {
      const uint32_t* tw = h.streams.data() + (static_cast<size_t>(kt) * tr_n + nt) * sp->W;
      decode_ring(tw, 256, *sp, q);
      for (int lr = 0; lr < 16; ++lr) {
        const int r = nt * 16 + lr;
        for (int lc = 0; lc < 16; ++lc) {
          w_rot[static_cast<size_t>(r) * K + kt * 16 + lc] = dequant_q_f32(q[lr * 16 + lc], *sp, h.unit, h.s_row[r]);
        }
      }
    }
  }
  std::vector<float> w_orig(w_rot.size());
#if !defined(__CUDA_ARCH__)
  unrotate_matrix_fp64_to_fp32(
      w_rot.data(), N, K,
      h.sig_in.empty() ? nullptr : h.sig_in.data(), h.rot_in,
      h.sig_out.empty() ? nullptr : h.sig_out.data(), h.rot_out,
      w_orig.data());
#endif

  std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int r = 0; r < N; ++r) {
      double acc = 0.0;
      for (int c = 0; c < K; ++c) {
        acc += static_cast<double>(w_orig[static_cast<size_t>(r) * K + c]) *
               static_cast<double>(x[static_cast<size_t>(m) * K + c]);
      }
      y[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
    }
  }
  return y;
}

}  // namespace

int run_fitq2_moe_synthetic_kcheck(int device) {
  if (cudaSetDevice(device) != cudaSuccess) {
    std::printf("FAIL fitq2_moe: cudaSetDevice(%d) failed\n", device);
    return 1;
  }

  int failures = 0;
  std::mt19937 rng(20260930u);
  std::normal_distribution<float> ndist(0.0f, 1.0f);
  Fitq2ActScratch scratch;

  // ---- 1. All 15 unified FITQ 2.0 codes (fq0p5..fq6): M=1, 4, 32, 64 + fused rot_in=128/rot_out=128 + rot_in=256 ----
  {
    const int N = 128;
    const int K = 512;  // 4 A8 blocks -> exercises Split-K on M=1, BM=16 IMMA on M=4/32, BM=64 on M=64, L2-Strip on M=133!
    const int max_M = 133;
    std::vector<float> h_x(static_cast<size_t>(max_M) * K);
    for (size_t i = 0; i < static_cast<size_t>(64) * K; ++i) h_x[i] = ndist(rng);
    {
      std::mt19937 rng_ext(20260931u);
      for (size_t i = static_cast<size_t>(64) * K; i < h_x.size(); ++i) h_x[i] = ndist(rng_ext);
    }
    float* d_x = nullptr;
    float* d_y = nullptr;
    if (cudaMalloc(&d_x, h_x.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y, static_cast<size_t>(max_M) * N * sizeof(float)) != cudaSuccess) {
      std::printf("FAIL fitq2_moe: cudaMalloc failed\n");
      if (d_x) cudaFree(d_x);
      if (d_y) cudaFree(d_y);
      return 1;
    }
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

    int passed_15 = 0;
    float worst_gpu_cpu = 0.0f;
    float worst_a8_rel = 0.0f;

    for (int ci = 0; ci < kNumFitq2Codes; ++ci) {
      const Fitq2Code code = kFitq2CodeSpecs[ci].code;
      // rot_in=128 exercises 1-launch fused warp-in-register k_fitq2_rot128_quant_a8; rot_out=128 tests inv_rot_out!
      const SynthPackedHost hm = SynthPackedHost::make(code, N, K, /*rot_in=*/128, /*rot_out=*/128, rng);
      DevPackedHolder dm;
      if (!dm.upload(hm)) {
        std::printf("FAIL fitq2_moe: upload failed for %s\n", kFitq2CodeSpecs[ci].name);
        ++failures;
        continue;
      }

      bool code_ok = true;
      for (int M : {1, 4, 32, 37, 64, 133}) {
        const cudaError_t err = launch_fitq2_linear_f32(dm.desc, d_x, M, d_y, scratch, true, false, false, nullptr);
        cudaDeviceSynchronize();
        if (err != cudaSuccess) {
          std::printf("FAIL fitq2_moe %s M=%d: launch error %s\n",
                      kFitq2CodeSpecs[ci].name, M, cudaGetErrorString(err));
          code_ok = false;
          continue;
        }
        std::vector<float> h_gpu(static_cast<size_t>(M) * N);
        cudaMemcpy(h_gpu.data(), d_y, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<float> h_cpu(static_cast<size_t>(M) * N);
        cpu::linear_f32(hm.cpu_view(), h_x.data(), M, h_cpu.data(), true, false, false,
                        vx::offload::cpu::select_isa());

        float max_abs = 0.0f, rel_l2 = 0.0f;
        compute_max_err(h_gpu, h_cpu, max_abs, rel_l2);
        worst_gpu_cpu = std::max(worst_gpu_cpu, max_abs);
        if (max_abs > 1e-3f || rel_l2 > 5e-4f) {
          std::printf("FAIL fitq2_moe %s M=%d (rot_in=128) GPU vs CPU AVX2: max_abs=%.6f rel_l2=%.6f\n",
                      kFitq2CodeSpecs[ci].name, M, max_abs, rel_l2);
          code_ok = false;
        }

        // Also check against unrotated FP64 reference on M=4 (A8 quantization error < 3% rel L2).
        if (M == 4) {
          const std::vector<float> h_ref = ref_fp64_packed_gemm(hm, h_x, M);
          float rmax = 0.0f, rrel = 0.0f;
          compute_max_err(h_gpu, h_ref, rmax, rrel);
          worst_a8_rel = std::max(worst_a8_rel, rrel);
          if (rrel > 0.03f) {
            std::printf("FAIL fitq2_moe %s M=%d GPU A8 vs FP64 ref: rel_l2=%.6f\n",
                        kFitq2CodeSpecs[ci].name, M, rrel);
            code_ok = false;
          }
        }
      }
      if (code_ok) ++passed_15;
      else ++failures;
    }

    // Also verify rot_in=256 (SMEM FWHT), add_to_y=true (M=1,16,64), exact rot_in=1, and large-N (N=8192).
    bool extra_ok = true;
    for (Fitq2Code c : {Fitq2Code::FQ0P5, Fitq2Code::FQ3P5, Fitq2Code::FQ6}) {
      // rot_in=256, rot_out=128 + add_to_y=true on M=1, 16, 64
      {
        const SynthPackedHost hm256 = SynthPackedHost::make(c, 128, 512, 256, 128, rng);
        DevPackedHolder dm256;
        dm256.upload(hm256);
        for (int M : {1, 16, 64}) {
          std::vector<float> h_init(static_cast<size_t>(M) * 128u);
          for (auto& v : h_init) v = ndist(rng) * 0.5f;
          cudaMemcpy(d_y, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice);
          const cudaError_t err = launch_fitq2_linear_f32(dm256.desc, d_x, M, d_y, scratch, true, true, false, nullptr);
          cudaDeviceSynchronize();
          std::vector<float> h_gpu(h_init.size());
          cudaMemcpy(h_gpu.data(), d_y, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
          std::vector<float> h_cpu = h_init;
          cpu::linear_f32(hm256.cpu_view(), h_x.data(), M, h_cpu.data(), true, true, false,
                          vx::offload::cpu::select_isa());
          float ma = 0.0f, rl = 0.0f;
          compute_max_err(h_gpu, h_cpu, ma, rl);
          if (err != cudaSuccess || ma > 1e-3f || rl > 5e-4f) {
            std::printf("FAIL fitq2_moe rot256+add %s M=%d: max_abs=%.6f rel_l2=%.6f\n",
                        fitq2_code_name(c), M, ma, rl);
            extra_ok = false;
            ++failures;
          }
        }
      }

      // Exact rot_in=1 path vs FP64 reference (must match to < 1e-4!)
      const SynthPackedHost hm_ex = SynthPackedHost::make(c, 128, 256, 1, 1, rng);
      DevPackedHolder dm_ex;
      dm_ex.upload(hm_ex);
      cudaError_t err = launch_fitq2_linear_f32(dm_ex.desc, d_x, 4, d_y, scratch, true, false, false, nullptr);
      cudaDeviceSynchronize();
      std::vector<float> h_gpu(4u * 128u);
      cudaMemcpy(h_gpu.data(), d_y, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
      const std::vector<float> h_ref = ref_fp64_packed_gemm(hm_ex, h_x, 4);
      float emax = 0.0f, erel = 0.0f;
      compute_max_err(h_gpu, h_ref, emax, erel);
      if (err != cudaSuccess || erel > 1e-4f) {
        std::printf("FAIL fitq2_moe exact rot_in=1 %s: rel_l2=%.6f\n", fitq2_code_name(c), erel);
        extra_ok = false;
        ++failures;
      }

      // Large-N (N=8192 -> tr_n=512, exercises non-Split-K M=1 path as well as Split-K on high-SM GPUs)
      const SynthPackedHost hm_lg = SynthPackedHost::make(c, 8192, 512, 128, 1, rng);
      DevPackedHolder dm_lg;
      dm_lg.upload(hm_lg);
      float* d_y_lg = nullptr;
      cudaMalloc(&d_y_lg, 8192u * sizeof(float));
      err = launch_fitq2_linear_f32(dm_lg.desc, d_x, 1, d_y_lg, scratch, true, false, false, nullptr);
      cudaDeviceSynchronize();
      std::vector<float> h_gpu_lg(8192u);
      cudaMemcpy(h_gpu_lg.data(), d_y_lg, 8192u * sizeof(float), cudaMemcpyDeviceToHost);
      cudaFree(d_y_lg);
      std::vector<float> h_cpu_lg(8192u);
      cpu::linear_f32(hm_lg.cpu_view(), h_x.data(), 1, h_cpu_lg.data(), true, false, false,
                      vx::offload::cpu::select_isa());
      float lmax = 0.0f, lrel = 0.0f;
      compute_max_err(h_gpu_lg, h_cpu_lg, lmax, lrel);
      if (err != cudaSuccess || lmax > 1e-3f || lrel > 5e-4f) {
        std::printf("FAIL fitq2_moe large-N %s: max_abs=%.6f rel_l2=%.6f\n", fitq2_code_name(c), lmax, lrel);
        extra_ok = false;
        ++failures;
      }
    }

    // ---- 2. Plain8 (M=1, 4, 32, 64 with rot_in=128/rot_out=128 AND rot_in=256) ----
    bool plain8_ok = true;
    {
      std::vector<uint8_t> h_u8(static_cast<size_t>(N) * K);
      for (auto& b : h_u8) b = static_cast<uint8_t>(rng() & 0xFFu);
      std::vector<float> h_sr(static_cast<size_t>(N));
      std::uniform_real_distribution<float> sdist(0.002f, 0.01f);
      for (auto& s : h_sr) s = sdist(rng);
      std::vector<uint32_t> h_si(static_cast<size_t>(K / 32));
      std::vector<uint32_t> h_so(static_cast<size_t>(N / 32));
      for (auto& w : h_si) w = rng();
      for (auto& w : h_so) w = rng();

      uint8_t* d_u8 = nullptr;
      float* d_sr = nullptr;
      uint32_t *d_si = nullptr, *d_so = nullptr;
      cudaMalloc(&d_u8, h_u8.size());
      cudaMalloc(&d_sr, h_sr.size() * sizeof(float));
      cudaMalloc(&d_si, h_si.size() * sizeof(uint32_t));
      cudaMalloc(&d_so, h_so.size() * sizeof(uint32_t));
      cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(d_sr, h_sr.data(), h_sr.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_si, h_si.data(), h_si.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
      cudaMemcpy(d_so, h_so.data(), h_so.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      Fitq2MatDesc pd{};
      pd.kind = StorageKind::Plain8;
      pd.N = N;
      pd.K = K;
      pd.rot_in = 128;
      pd.rot_out = 128;
      pd.a8_block_size = 128;
      pd.d_u8 = d_u8;
      pd.d_s_row = d_sr;
      pd.d_sig_in = d_si;
      pd.d_sig_out = d_so;

      cpu::CpuMatView pc{};
      pc.kind = StorageKind::Plain8;
      pc.N = N;
      pc.K = K;
      pc.rot_in = 128;
      pc.rot_out = 128;
      pc.a8_block_size = 128;
      pc.u8 = h_u8.data();
      pc.s_row = h_sr.data();
      pc.sig_in = h_si.data();
      pc.sig_out = h_so.data();

      for (int M : {1, 4, 32, 37, 64, 133}) {
        cudaError_t err = launch_fitq2_linear_f32(pd, d_x, M, d_y, scratch, true, false, false, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> hg(static_cast<size_t>(M) * N), hc(static_cast<size_t>(M) * N);
        cudaMemcpy(hg.data(), d_y, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cpu::linear_f32(pc, h_x.data(), M, hc.data(), true, false, false, vx::offload::cpu::select_isa());
        float ma = 0.0f, rl = 0.0f;
        compute_max_err(hg, hc, ma, rl);
        if (err != cudaSuccess || ma > 1e-3f || rl > 5e-4f) {
          std::printf("FAIL fitq2_moe plain8 M=%d: max_abs=%.6f rel_l2=%.6f\n", M, ma, rl);
          plain8_ok = false;
          ++failures;
        }
      }
      cudaFree(d_u8);
      cudaFree(d_sr);
      cudaFree(d_si);
      cudaFree(d_so);
    }

    cudaFree(d_x);
    cudaFree(d_y);
    std::printf("%s fitq2_moe dense all-15 codes M={1,4,32,64} (%d/15) + plain8 + rot128/256 + exact + large-N: worst_gpu_cpu=%.2e, worst_a8_vs_fp64_rel=%.4f\n",
                (passed_15 == kNumFitq2Codes && extra_ok && plain8_ok) ? "ok  " : "FAIL",
                passed_15, worst_gpu_cpu, worst_a8_rel);
  }

  // ---- 3. Mixed 3-code grouped MoE dispatch: M=1 (Split-K), M=16 (grouped), M=64 (prefill multi-chunk cnt>=16) ----
  auto run_moe_case = [&](const char* label, const Fitq2Code codes[3], float swiglu_limit,
                          int gu_rot_in, int down_rot_in, int down_rot_out,
                          bool hybrid_cpu_offload, bool fused_gu, bool include_plain8) {
    const int n_exp = 16;
    const int H = 512;
    const int I = 512;  // 4 A8 blocks -> exercises both Split-K gate_up & Split-K down on M=1!
    const int top_k = 8;

    std::vector<uint32_t> shared_sig(static_cast<size_t>(H / 32));
    for (auto& w : shared_sig) w = rng();
    uint32_t* d_shared_sig = nullptr;
    cudaMalloc(&d_shared_sig, shared_sig.size() * sizeof(uint32_t));
    cudaMemcpy(d_shared_sig, shared_sig.data(), shared_sig.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

    std::vector<SynthPackedHost> h_gu, h_up, h_dn;
    std::vector<DevPackedHolder> d_gu(n_exp), d_up(n_exp), d_dn(n_exp);
    std::vector<std::vector<uint8_t>> h_p8_gu(n_exp), h_p8_up(n_exp), h_p8_dn(n_exp);
    std::vector<std::vector<float>> h_p8_gsr(n_exp), h_p8_usr(n_exp), h_p8_dsr(n_exp);
    std::vector<uint8_t*> d_p8_gu(n_exp, nullptr), d_p8_up(n_exp, nullptr), d_p8_dn(n_exp, nullptr);
    std::vector<float*> d_p8_gsr(n_exp, nullptr), d_p8_usr(n_exp, nullptr), d_p8_dsr(n_exp, nullptr);
    std::vector<Fitq2ExpertDesc> h_edesc(n_exp);
    std::vector<cpu::CpuExpertView> cpu_ex(n_exp);
    std::vector<uint8_t> cpu_mask(n_exp, 0);

    Fitq2MoeLayerMeta meta{};
    meta.n_experts = n_exp;
    meta.hidden_dim = H;
    meta.inter_dim = I;
    meta.a8_block_size = 128;
    meta.shared_gu_rot_in = true;
    meta.gu_rot_in = gu_rot_in;
    meta.d_shared_gu_sig_in = d_shared_sig;
    meta.any_down_rot_out = (down_rot_out > 1);
    meta.any_split_gu = !fused_gu;
    meta.all_down_rot_in_1_or_128 = (down_rot_in == 1 || down_rot_in == 128);
    meta.max_down_rot_in = down_rot_in;

    h_gu.resize(n_exp);
    h_up.resize(n_exp);
    h_dn.resize(n_exp);
    std::uniform_real_distribution<float> p8_sdist(0.002f, 0.008f);
    for (int e = 0; e < n_exp; ++e) {
      const bool is_p8 = include_plain8 && ((e % 4) == 0);
      const int e_dn_rot_in = (include_plain8 && ((e % 4) == 1)) ? 1 : down_rot_in;
      const bool in_vram = !hybrid_cpu_offload || (e < 12);  // 12 VRAM + 4 CPU-offloaded cold experts
      cpu_mask[e] = in_vram ? 0 : 1;
      h_edesc[e].in_vram = in_vram ? 1 : 0;
      h_edesc[e].fused_gate_up = fused_gu ? 1 : 0;
      cpu_ex[e].fused_gate_up = fused_gu;

      if (is_p8) {
        const int gu_n = fused_gu ? (2 * I) : I;
        h_p8_gu[e].resize(static_cast<size_t>(gu_n) * H);
        for (auto& b : h_p8_gu[e]) b = static_cast<uint8_t>(rng() & 0xFFu);
        h_p8_gsr[e].resize(static_cast<size_t>(gu_n));
        for (auto& s : h_p8_gsr[e]) s = p8_sdist(rng);

        cpu::CpuMatView gv{};
        gv.kind = StorageKind::Plain8;
        gv.N = gu_n; gv.K = H; gv.rot_in = gu_rot_in; gv.rot_out = 1; gv.a8_block_size = 128;
        gv.u8 = h_p8_gu[e].data(); gv.s_row = h_p8_gsr[e].data(); gv.sig_in = shared_sig.data();
        if (fused_gu) {
          cpu_ex[e].gate_up = gv;
        } else {
          cpu_ex[e].gate = gv;
          h_p8_up[e].resize(static_cast<size_t>(I) * H);
          for (auto& b : h_p8_up[e]) b = static_cast<uint8_t>(rng() & 0xFFu);
          h_p8_usr[e].resize(static_cast<size_t>(I));
          for (auto& s : h_p8_usr[e]) s = p8_sdist(rng);
          cpu::CpuMatView uv = gv;
          uv.u8 = h_p8_up[e].data(); uv.s_row = h_p8_usr[e].data();
          cpu_ex[e].up = uv;
        }

        h_p8_dn[e].resize(static_cast<size_t>(H) * I);
        for (auto& b : h_p8_dn[e]) b = static_cast<uint8_t>(rng() & 0xFFu);
        h_p8_dsr[e].resize(static_cast<size_t>(H));
        for (auto& s : h_p8_dsr[e]) s = p8_sdist(rng);
        h_dn[e] = SynthPackedHost::make(codes[0], H, I, e_dn_rot_in, down_rot_out, rng);  // reuse sig_in/sig_out
        cpu::CpuMatView dv{};
        dv.kind = StorageKind::Plain8;
        dv.N = H; dv.K = I; dv.rot_in = e_dn_rot_in; dv.rot_out = down_rot_out; dv.a8_block_size = 128;
        dv.u8 = h_p8_dn[e].data(); dv.s_row = h_p8_dsr[e].data();
        dv.sig_in = h_dn[e].sig_in.empty() ? nullptr : h_dn[e].sig_in.data();
        dv.sig_out = h_dn[e].sig_out.empty() ? nullptr : h_dn[e].sig_out.data();
        cpu_ex[e].down = dv;

        if (in_vram) {
          d_dn[e].upload(h_dn[e]);
          cudaMalloc(&d_p8_gu[e], h_p8_gu[e].size());
          cudaMalloc(&d_p8_gsr[e], h_p8_gsr[e].size() * sizeof(float));
          cudaMemcpy(d_p8_gu[e], h_p8_gu[e].data(), h_p8_gu[e].size(), cudaMemcpyHostToDevice);
          cudaMemcpy(d_p8_gsr[e], h_p8_gsr[e].data(), h_p8_gsr[e].size() * sizeof(float), cudaMemcpyHostToDevice);
          if (!fused_gu) {
            cudaMalloc(&d_p8_up[e], h_p8_up[e].size());
            cudaMalloc(&d_p8_usr[e], h_p8_usr[e].size() * sizeof(float));
            cudaMemcpy(d_p8_up[e], h_p8_up[e].data(), h_p8_up[e].size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_p8_usr[e], h_p8_usr[e].data(), h_p8_usr[e].size() * sizeof(float), cudaMemcpyHostToDevice);
          }
          cudaMalloc(&d_p8_dn[e], h_p8_dn[e].size());
          cudaMalloc(&d_p8_dsr[e], h_p8_dsr[e].size() * sizeof(float));
          cudaMemcpy(d_p8_dn[e], h_p8_dn[e].data(), h_p8_dn[e].size(), cudaMemcpyHostToDevice);
          cudaMemcpy(d_p8_dsr[e], h_p8_dsr[e].data(), h_p8_dsr[e].size() * sizeof(float), cudaMemcpyHostToDevice);

          h_edesc[e].gu_kind = StorageKind::Plain8;
          h_edesc[e].down_kind = StorageKind::Plain8;
          h_edesc[e].gu_rot_in = gu_rot_in;
          h_edesc[e].gu_rot_out = 1;
          h_edesc[e].down_rot_in = e_dn_rot_in;
          h_edesc[e].down_rot_out = down_rot_out;
          h_edesc[e].d_gu_u8 = d_p8_gu[e];
          h_edesc[e].d_gu_s_row = d_p8_gsr[e];
          h_edesc[e].d_gu_sig_in = d_shared_sig;
          if (!fused_gu) {
            h_edesc[e].d_up_u8 = d_p8_up[e];
            h_edesc[e].d_up_s_row = d_p8_usr[e];
          }
          h_edesc[e].d_down_u8 = d_p8_dn[e];
          h_edesc[e].d_down_s_row = d_p8_dsr[e];
          h_edesc[e].d_down_sig_in = d_dn[e].d_sig_in;
          h_edesc[e].d_down_sig_out = d_dn[e].d_sig_out;
          meta.gu_code_mask |= 1u;
          meta.down_code_mask |= 1u;
        }
      } else {
        const Fitq2Code c_gu = codes[e % 3];
        const Fitq2Code c_dn = codes[(e + 1) % 3];
        h_gu[e] = SynthPackedHost::make(c_gu, fused_gu ? (2 * I) : I, H, gu_rot_in, 1, rng);
        h_gu[e].sig_in = shared_sig;
        if (!fused_gu) {
          h_up[e] = SynthPackedHost::make(c_gu, I, H, gu_rot_in, 1, rng);
          h_up[e].sig_in = shared_sig;
        }
        h_dn[e] = SynthPackedHost::make(c_dn, H, I, e_dn_rot_in, down_rot_out, rng);

        if (fused_gu) {
          cpu_ex[e].gate_up = h_gu[e].cpu_view();
        } else {
          cpu_ex[e].gate = h_gu[e].cpu_view();
          cpu_ex[e].up = h_up[e].cpu_view();
        }
        cpu_ex[e].down = h_dn[e].cpu_view();

        if (in_vram) {
          d_gu[e].upload(h_gu[e]);
          if (!fused_gu) d_up[e].upload(h_up[e]);
          d_dn[e].upload(h_dn[e]);
          h_edesc[e].gu_code = c_gu;
          h_edesc[e].up_code = c_gu;
          h_edesc[e].down_code = c_dn;
          h_edesc[e].gu_kind = StorageKind::Packed;
          h_edesc[e].down_kind = StorageKind::Packed;
          h_edesc[e].gu_unit = h_gu[e].unit;
          h_edesc[e].up_unit = fused_gu ? h_gu[e].unit : h_up[e].unit;
          h_edesc[e].down_unit = h_dn[e].unit;
          h_edesc[e].gu_rot_in = gu_rot_in;
          h_edesc[e].gu_rot_out = 1;
          h_edesc[e].down_rot_in = e_dn_rot_in;
          h_edesc[e].down_rot_out = down_rot_out;
          h_edesc[e].d_gu_streams = d_gu[e].d_streams;
          h_edesc[e].d_gu_s_row = d_gu[e].d_s_row;
          h_edesc[e].d_gu_sig_in = d_shared_sig;
          if (!fused_gu) {
            h_edesc[e].d_up_streams = d_up[e].d_streams;
            h_edesc[e].d_up_s_row = d_up[e].d_s_row;
          }
          h_edesc[e].d_down_streams = d_dn[e].d_streams;
          h_edesc[e].d_down_s_row = d_dn[e].d_s_row;
          h_edesc[e].d_down_sig_in = d_dn[e].d_sig_in;
          h_edesc[e].d_down_sig_out = d_dn[e].d_sig_out;
          meta.gu_code_mask |= static_cast<uint16_t>(1u << static_cast<int>(c_gu));
          meta.down_code_mask |= static_cast<uint16_t>(1u << static_cast<int>(c_dn));
        }
      }
    }

    Fitq2ExpertDesc* d_edesc = nullptr;
    cudaMalloc(&d_edesc, n_exp * sizeof(Fitq2ExpertDesc));
    cudaMemcpy(d_edesc, h_edesc.data(), n_exp * sizeof(Fitq2ExpertDesc), cudaMemcpyHostToDevice);
    meta.d_experts = d_edesc;

    const int max_M = 64;
    std::vector<float> h_x(static_cast<size_t>(max_M) * H);
    for (auto& v : h_x) v = ndist(rng) * (swiglu_limit > 0.0f ? 2.5f : 0.4f);
    std::vector<int32_t> h_ids(static_cast<size_t>(max_M) * top_k);
    std::vector<float> h_wts(static_cast<size_t>(max_M) * top_k);
    for (int m = 0; m < max_M; ++m) {
      for (int k = 0; k < top_k; ++k) {
        h_ids[static_cast<size_t>(m) * top_k + k] = (m * 3 + k) % n_exp;
        h_wts[static_cast<size_t>(m) * top_k + k] = 0.08f + 0.03f * static_cast<float>(k);
      }
    }

    float *d_x = nullptr, *d_y = nullptr, *d_wts = nullptr;
    int32_t* d_ids = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, static_cast<size_t>(max_M) * H * sizeof(float));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_wts, h_wts.size() * sizeof(float));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice);

    bool all_m_ok = true;
    float worst_ma = 0.0f, worst_rl = 0.0f;
    for (int M : {1, 16, 23, 64}) {
      const cudaError_t err = launch_fitq2_moe_routed_f32(
          meta, d_x, M, d_ids, d_wts, top_k, d_y, scratch, false, swiglu_limit, nullptr);
      cudaDeviceSynchronize();

      std::vector<float> h_combined(static_cast<size_t>(M) * H);
      cudaMemcpy(h_combined.data(), d_y, h_combined.size() * sizeof(float), cudaMemcpyDeviceToHost);

      if (hybrid_cpu_offload) {
        cpu::moe_routed_experts_f32(cpu_ex.data(), n_exp, h_x.data(), M, h_ids.data(), h_wts.data(), top_k,
                                    h_combined.data(), true, swiglu_limit, cpu_mask.data(),
                                    vx::offload::cpu::select_isa());
      }

      std::vector<float> h_ref(static_cast<size_t>(M) * H, 0.0f);
      cpu::moe_routed_experts_f32(cpu_ex.data(), n_exp, h_x.data(), M, h_ids.data(), h_wts.data(), top_k,
                                  h_ref.data(), false, swiglu_limit, nullptr,
                                  vx::offload::cpu::select_isa());

      float ma = 0.0f, rl = 0.0f;
      compute_max_err(h_combined, h_ref, ma, rl);
      worst_ma = std::max(worst_ma, ma);
      worst_rl = std::max(worst_rl, rl);
      if (err != cudaSuccess || ma > 5e-2f || rl > 1e-3f) {
        std::printf("FAIL fitq2_moe %s M=%d: err=%s max_abs=%.3e rel_l2=%.3e\n",
                    label, M, cudaGetErrorString(err), ma, rl);
        all_m_ok = false;
      }
    }
    if (!all_m_ok) ++failures;
    std::printf("%s fitq2_moe mixed %s M={1,16,64} (%s+%s+%s%s, %s, limit=%.1f, rot_out=%d, %s): worst_abs=%.2e worst_rel=%.2e\n",
                all_m_ok ? "ok  " : "FAIL", label,
                fitq2_code_name(codes[0]), fitq2_code_name(codes[1]), fitq2_code_name(codes[2]),
                include_plain8 ? "+plain8+exactdn" : "",
                fused_gu ? "fused-gu" : "split-w1/w3",
                swiglu_limit, down_rot_out, hybrid_cpu_offload ? "hybrid-VRAM+CPU" : "all-VRAM",
                worst_ma, worst_rl);

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_ids);
    cudaFree(d_wts);
    cudaFree(d_edesc);
    cudaFree(d_shared_sig);
    for (int e = 0; e < n_exp; ++e) {
      if (d_p8_gu[e]) cudaFree(d_p8_gu[e]);
      if (d_p8_up[e]) cudaFree(d_p8_up[e]);
      if (d_p8_dn[e]) cudaFree(d_p8_dn[e]);
      if (d_p8_gsr[e]) cudaFree(d_p8_gsr[e]);
      if (d_p8_usr[e]) cudaFree(d_p8_usr[e]);
      if (d_p8_dsr[e]) cudaFree(d_p8_dsr[e]);
    }
  };

  {
    const Fitq2Code c_qwen[3] = {Fitq2Code::FQ2, Fitq2Code::FQ3, Fitq2Code::FQ4};
    run_moe_case("qwen4exp", c_qwen, 0.0f, 128, 128, 1, /*hybrid=*/true, /*fused_gu=*/true, /*plain8=*/false);
    const Fitq2Code c_ds41[3] = {Fitq2Code::FQ0P5, Fitq2Code::FQ3P5, Fitq2Code::FQ6};
    run_moe_case("ds41", c_ds41, 10.0f, 256, 128, 128, /*hybrid=*/false, /*fused_gu=*/false, /*plain8=*/false);
    const Fitq2Code c_mix[3] = {Fitq2Code::FQ3, Fitq2Code::FQ4, Fitq2Code::FQ5};
    run_moe_case("mixed-p8-exactdn", c_mix, 0.0f, 128, 128, 1, /*hybrid=*/false, /*fused_gu=*/true, /*plain8=*/true);
  }

  // ---- 4. Table gather (`packedrow` all 15 codes on dim=256 & dim=320 tail ring, `int8row`, `exact` BF16/F16) ----
  {
    int tbl_pass = 0;
    int tbl_total = 0;
    const int64_t n_rows = 16;
    const std::vector<int64_t> row_ids = {0, 3, 7, 15, 2, 11};
    const int count = static_cast<int>(row_ids.size());
    int64_t* d_rids = nullptr;
    cudaMalloc(&d_rids, row_ids.size() * sizeof(int64_t));
    cudaMemcpy(d_rids, row_ids.data(), row_ids.size() * sizeof(int64_t), cudaMemcpyHostToDevice);

    // PackedRow across all 15 codes (dim=256 Engram shape + dim=320 PLE tail-ring shape)
    for (int ci = 0; ci < kNumFitq2Codes; ++ci) {
      const Fitq2CodeSpec& sp = kFitq2CodeSpecs[ci];
      const int dim = (sp.V == 16) ? 320 : 288;  // tests full 256 ring + 64/32 tail ring!
      const int rw = row_words(dim, sp);
      std::vector<uint32_t> h_w(static_cast<size_t>(n_rows) * rw);
      for (auto& w : h_w) w = rng();
      const int nfull = dim / 256;
      const int rem = dim % 256;
      for (int64_t r = 0; r < n_rows; ++r) {
        std::vector<uint32_t> tmp(h_w.begin() + r * rw, h_w.begin() + (r + 1) * rw);
        if (nfull > 0) {
          std::vector<uint32_t> fpart(tmp.begin(), tmp.begin() + nfull * sp.W);
          mask_ring_pad_bits(fpart, static_cast<size_t>(nfull), 256, sp);
          std::copy(fpart.begin(), fpart.end(), tmp.begin());
        }
        if (rem > 0) {
          std::vector<uint32_t> rpart(tmp.begin() + nfull * sp.W, tmp.end());
          mask_ring_pad_bits(rpart, 1, rem, sp);
          std::copy(rpart.begin(), rpart.end(), tmp.begin() + nfull * sp.W);
        }
        std::copy(tmp.begin(), tmp.end(), h_w.begin() + r * rw);
      }
      std::vector<uint16_t> h_sc(static_cast<size_t>(n_rows));
      for (int64_t r = 0; r < n_rows; ++r) h_sc[r] = cpu::f32_to_f16_bits(0.1f + 0.02f * static_cast<float>(r));

      uint32_t* d_w = nullptr;
      uint16_t* d_sc = nullptr;
      float* d_out = nullptr;
      cudaMalloc(&d_w, h_w.size() * sizeof(uint32_t));
      cudaMalloc(&d_sc, h_sc.size() * sizeof(uint16_t));
      cudaMalloc(&d_out, static_cast<size_t>(count) * dim * sizeof(float));
      cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
      cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

      Fitq2TableDesc td{};
      td.kind = StorageKind::PackedRow;
      td.code = sp.code;
      td.rows = n_rows;
      td.dim = dim;
      td.unit = default_unit_f32(sp);
      td.d_streams = d_w;
      td.d_scales_f16 = d_sc;

      cpu::CpuTableView tc{};
      tc.kind = StorageKind::PackedRow;
      tc.code = sp.code;
      tc.rows = n_rows;
      tc.dim = dim;
      tc.unit = td.unit;
      tc.streams = h_w.data();
      tc.scales_f16 = h_sc.data();

      const cudaError_t err = launch_fitq2_table_gather_f32(td, d_rids, count, d_out, nullptr);
      cudaDeviceSynchronize();
      std::vector<float> hg(static_cast<size_t>(count) * dim), hc(static_cast<size_t>(count) * dim);
      cudaMemcpy(hg.data(), d_out, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cpu::table_lookup_rows_f32(tc, row_ids.data(), count, hc.data(), vx::offload::cpu::select_isa());

      float ma = 0.0f, rl = 0.0f;
      compute_max_err(hg, hc, ma, rl);
      ++tbl_total;
      if (err == cudaSuccess && ma <= 1e-5f) ++tbl_pass;
      else {
        std::printf("FAIL fitq2_moe packedrow %s dim=%d: max_abs=%.6f\n", sp.name, dim, ma);
        ++failures;
      }
      cudaFree(d_w);
      cudaFree(d_sc);
      cudaFree(d_out);
    }

    // Int8Row & Exact BF16 (dim=256)
    {
      const int dim = 256;
      std::vector<uint8_t> h_u8(static_cast<size_t>(n_rows) * dim);
      for (auto& b : h_u8) b = static_cast<uint8_t>(rng() & 0xFFu);
      std::vector<uint16_t> h_sc(static_cast<size_t>(n_rows));
      for (int64_t r = 0; r < n_rows; ++r) h_sc[r] = cpu::f32_to_f16_bits(0.01f + 0.003f * static_cast<float>(r));

      uint8_t* d_u8 = nullptr;
      uint16_t* d_sc = nullptr;
      float* d_out = nullptr;
      cudaMalloc(&d_u8, h_u8.size());
      cudaMalloc(&d_sc, h_sc.size() * sizeof(uint16_t));
      cudaMalloc(&d_out, static_cast<size_t>(count) * dim * sizeof(float));
      cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

      Fitq2TableDesc td{};
      td.kind = StorageKind::Int8Row;
      td.rows = n_rows;
      td.dim = dim;
      td.d_u8 = d_u8;
      td.d_scales_f16 = d_sc;

      cpu::CpuTableView tc{};
      tc.kind = StorageKind::Int8Row;
      tc.rows = n_rows;
      tc.dim = dim;
      tc.u8 = h_u8.data();
      tc.scales_f16 = h_sc.data();

      const cudaError_t err = launch_fitq2_table_gather_f32(td, d_rids, count, d_out, nullptr);
      cudaDeviceSynchronize();
      std::vector<float> hg(static_cast<size_t>(count) * dim), hc(static_cast<size_t>(count) * dim);
      cudaMemcpy(hg.data(), d_out, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cpu::table_lookup_rows_f32(tc, row_ids.data(), count, hc.data(), vx::offload::cpu::select_isa());

      float ma = 0.0f, rl = 0.0f;
      compute_max_err(hg, hc, ma, rl);
      ++tbl_total;
      if (err == cudaSuccess && ma <= 1e-6f) ++tbl_pass;
      else {
        std::printf("FAIL fitq2_moe int8row dim=256: max_abs=%.6f\n", ma);
        ++failures;
      }

      // Exact BF16
      std::vector<uint16_t> h_bf16(static_cast<size_t>(n_rows) * dim);
      for (auto& b : h_bf16) {
        const float f = ndist(rng);
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, 4);
        b = static_cast<uint16_t>(bits >> 16);
      }
      uint16_t* d_bf16 = nullptr;
      cudaMalloc(&d_bf16, h_bf16.size() * sizeof(uint16_t));
      cudaMemcpy(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
      Fitq2TableDesc tbf{};
      tbf.kind = StorageKind::Exact;
      tbf.exact_dtype = ExactDtype::BF16;
      tbf.rows = n_rows;
      tbf.dim = dim;
      tbf.d_u8 = reinterpret_cast<const uint8_t*>(d_bf16);
      cpu::CpuTableView cbf{};
      cbf.kind = StorageKind::Exact;
      cbf.exact_dtype = ExactDtype::BF16;
      cbf.rows = n_rows;
      cbf.dim = dim;
      cbf.u8 = reinterpret_cast<const uint8_t*>(h_bf16.data());

      const cudaError_t err2 = launch_fitq2_table_gather_f32(tbf, d_rids, count, d_out, nullptr);
      cudaDeviceSynchronize();
      cudaMemcpy(hg.data(), d_out, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cpu::table_lookup_rows_f32(cbf, row_ids.data(), count, hc.data(), vx::offload::cpu::select_isa());
      compute_max_err(hg, hc, ma, rl);
      ++tbl_total;
      if (err2 == cudaSuccess && ma == 0.0f) ++tbl_pass;
      else {
        std::printf("FAIL fitq2_moe exact BF16 dim=256: max_abs=%.6f\n", ma);
        ++failures;
      }

      cudaFree(d_bf16);
      cudaFree(d_u8);
      cudaFree(d_sc);
      cudaFree(d_out);
    }

    cudaFree(d_rids);
    std::printf("%s fitq2_moe table gather (packedrow all-15 w/ tail ring + int8row + exact BF16): %d/%d passed\n",
                (tbl_pass == tbl_total) ? "ok  " : "FAIL", tbl_pass, tbl_total);
  }

  // ---- 5. Optional Roofline Microbenchmark (`VX_FITQ2_MOE_BENCH=1`) ----
  const char* bench_env = std::getenv("VX_FITQ2_MOE_BENCH");
  if (bench_env != nullptr && bench_env[0] != '\0' && bench_env[0] != '0') {
    const Fitq2DevProps dp = get_fitq2_dev_props();
    std::printf("fitq2_moe bench (cc=%d, SMs=%d, imma=%d, hmma70=%d):\n",
                dp.cc, dp.sm_count,
                vx::gpu::compiled_binary_has_sm75_imma() ? 1 : 0,
                fitq2_hmma_sm70_available() ? 1 : 0);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    // 5A. Realistic Qwen4-35B-A3B MoE layer (H=2048, I=512, E=128, top_k=8, mixed fq3/fq4)
    {
      const int H = 2048, I = 512, E = 128, top_k = 8, max_M = 256;
      const SynthPackedHost tpl_gu_3 = SynthPackedHost::make(Fitq2Code::FQ3, 2 * I, H, 128, 1, rng);
      const SynthPackedHost tpl_gu_4 = SynthPackedHost::make(Fitq2Code::FQ4, 2 * I, H, 128, 1, rng);
      const SynthPackedHost tpl_dn_3 = SynthPackedHost::make(Fitq2Code::FQ3, H, I, 128, 1, rng);
      const SynthPackedHost tpl_dn_4 = SynthPackedHost::make(Fitq2Code::FQ4, H, I, 128, 1, rng);

      uint32_t* d_shared_sig = nullptr;
      cudaMalloc(&d_shared_sig, tpl_gu_3.sig_in.size() * sizeof(uint32_t));
      cudaMemcpy(d_shared_sig, tpl_gu_3.sig_in.data(), tpl_gu_3.sig_in.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      std::vector<DevPackedHolder> d_gu(E), d_dn(E);
      std::vector<Fitq2ExpertDesc> h_edesc(E);
      Fitq2MoeLayerMeta meta{};
      meta.n_experts = E;
      meta.hidden_dim = H;
      meta.inter_dim = I;
      meta.a8_block_size = 128;
      meta.shared_gu_rot_in = true;
      meta.gu_rot_in = 128;
      meta.d_shared_gu_sig_in = d_shared_sig;
      meta.all_down_rot_in_1_or_128 = true;
      meta.max_down_rot_in = 128;

      bool alloc_ok = true;
      for (int e = 0; e < E; ++e) {
        const SynthPackedHost& gu_h = ((e & 1) == 0) ? tpl_gu_3 : tpl_gu_4;
        const SynthPackedHost& dn_h = ((e & 1) == 0) ? tpl_dn_4 : tpl_dn_3;
        if (!d_gu[e].upload(gu_h) || !d_dn[e].upload(dn_h)) {
          alloc_ok = false;
          break;
        }
        h_edesc[e].in_vram = 1;
        h_edesc[e].fused_gate_up = 1;
        h_edesc[e].gu_kind = StorageKind::Packed;
        h_edesc[e].down_kind = StorageKind::Packed;
        h_edesc[e].gu_code = gu_h.code;
        h_edesc[e].up_code = gu_h.code;
        h_edesc[e].down_code = dn_h.code;
        h_edesc[e].gu_unit = gu_h.unit;
        h_edesc[e].up_unit = gu_h.unit;
        h_edesc[e].down_unit = dn_h.unit;
        h_edesc[e].gu_rot_in = 128;
        h_edesc[e].gu_rot_out = 1;
        h_edesc[e].down_rot_in = 128;
        h_edesc[e].down_rot_out = 1;
        h_edesc[e].d_gu_streams = d_gu[e].d_streams;
        h_edesc[e].d_gu_s_row = d_gu[e].d_s_row;
        h_edesc[e].d_gu_sig_in = d_shared_sig;
        h_edesc[e].d_down_streams = d_dn[e].d_streams;
        h_edesc[e].d_down_s_row = d_dn[e].d_s_row;
        h_edesc[e].d_down_sig_in = d_dn[e].d_sig_in;
        meta.gu_code_mask |= static_cast<uint16_t>(1u << static_cast<int>(gu_h.code));
        meta.down_code_mask |= static_cast<uint16_t>(1u << static_cast<int>(dn_h.code));
      }

      if (alloc_ok) {
        Fitq2ExpertDesc* d_edesc = nullptr;
        cudaMalloc(&d_edesc, static_cast<size_t>(E) * sizeof(Fitq2ExpertDesc));
        cudaMemcpy(d_edesc, h_edesc.data(), static_cast<size_t>(E) * sizeof(Fitq2ExpertDesc), cudaMemcpyHostToDevice);
        meta.d_experts = d_edesc;

        std::vector<float> h_x(static_cast<size_t>(max_M) * H);
        for (auto& v : h_x) v = ndist(rng) * 0.5f;
        std::vector<int32_t> h_ids(static_cast<size_t>(max_M) * top_k);
        std::vector<float> h_wts(static_cast<size_t>(max_M) * top_k, 1.0f / static_cast<float>(top_k));
        for (int m = 0; m < max_M; ++m) {
          for (int k = 0; k < top_k; ++k) {
            h_ids[static_cast<size_t>(m) * top_k + k] = (m * 7 + k * 13) % E;
          }
        }
        float *d_x = nullptr, *d_y = nullptr, *d_wts = nullptr;
        int32_t* d_ids = nullptr;
        cudaMalloc(&d_x, h_x.size() * sizeof(float));
        cudaMalloc(&d_y, static_cast<size_t>(max_M) * H * sizeof(float));
        cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
        cudaMalloc(&d_wts, h_wts.size() * sizeof(float));
        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice);

        const double avg_exp_bytes =
            0.5 * (static_cast<double>(tpl_gu_3.streams.size() + tpl_dn_4.streams.size()) +
                   static_cast<double>(tpl_gu_4.streams.size() + tpl_dn_3.streams.size())) * 4.0 +
            static_cast<double>(2 * I + H) * 4.0;

        for (int M : {1, 16, 256}) {
          std::vector<uint8_t> touched(E, 0);
          int uniq = 0;
          for (int i = 0; i < M * top_k; ++i) {
            const int eid = h_ids[static_cast<size_t>(i)];
            if (!touched[static_cast<size_t>(eid)]) {
              touched[static_cast<size_t>(eid)] = 1;
              ++uniq;
            }
          }
          const int reps = (M == 1) ? 30 : ((M == 16) ? 15 : 5);
          for (int w = 0; w < 3; ++w) {
            launch_fitq2_moe_routed_f32(meta, d_x, M, d_ids, d_wts, top_k, d_y, scratch, false, 0.0f, nullptr);
          }
          cudaDeviceSynchronize();
          cudaEventRecord(ev0, nullptr);
          for (int r = 0; r < reps; ++r) {
            launch_fitq2_moe_routed_f32(meta, d_x, M, d_ids, d_wts, top_k, d_y, scratch, false, 0.0f, nullptr);
          }
          cudaEventRecord(ev1, nullptr);
          cudaEventSynchronize(ev1);
          float ms_tot = 0.0f;
          cudaEventElapsedTime(&ms_tot, ev0, ev1);
          const double ms = static_cast<double>(ms_tot) / static_cast<double>(reps);
          const double gbs = (static_cast<double>(uniq) * avg_exp_bytes) / (ms * 1e6);
          const double tops = (2.0 * static_cast<double>(M) * top_k * 3.0 * H * I) / (ms * 1e9);
          std::printf("  MoE  Qwen4-35B-A3B (H=2048,I=512,E=128,k=8,fq3/fq4) M=%3d (uniq=%3d): %7.3f ms | %7.1f GB/s | %6.2f TOPS\n",
                      M, uniq, ms, gbs, tops);
        }

        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_ids);
        cudaFree(d_wts);
        cudaFree(d_edesc);
      }
      cudaFree(d_shared_sig);
    }

    // 5B. Realistic Dense 4096x4096 (fq3 & fq4, rot_in=128)
    {
      const int N = 4096, K = 4096, max_M = 256;
      std::vector<float> h_x(static_cast<size_t>(max_M) * K);
      for (auto& v : h_x) v = ndist(rng) * 0.5f;
      float *d_x = nullptr, *d_y = nullptr;
      cudaMalloc(&d_x, h_x.size() * sizeof(float));
      cudaMalloc(&d_y, static_cast<size_t>(max_M) * N * sizeof(float));
      cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

      for (Fitq2Code c : {Fitq2Code::FQ3, Fitq2Code::FQ4}) {
        const SynthPackedHost hm = SynthPackedHost::make(c, N, K, 128, 1, rng);
        DevPackedHolder dm;
        if (!dm.upload(hm)) continue;
        const double mat_bytes = static_cast<double>(hm.streams.size()) * 4.0 + static_cast<double>(N) * 4.0;
        for (int M : {1, 16, 256}) {
          const int reps = (M == 1) ? 30 : ((M == 16) ? 15 : 5);
          for (int w = 0; w < 3; ++w) {
            launch_fitq2_linear_f32(dm.desc, d_x, M, d_y, scratch, true, false, false, nullptr);
          }
          cudaDeviceSynchronize();
          cudaEventRecord(ev0, nullptr);
          for (int r = 0; r < reps; ++r) {
            launch_fitq2_linear_f32(dm.desc, d_x, M, d_y, scratch, true, false, false, nullptr);
          }
          cudaEventRecord(ev1, nullptr);
          cudaEventSynchronize(ev1);
          float ms_tot = 0.0f;
          cudaEventElapsedTime(&ms_tot, ev0, ev1);
          const double ms = static_cast<double>(ms_tot) / static_cast<double>(reps);
          const double gbs = mat_bytes / (ms * 1e6);
          const double tops = (2.0 * static_cast<double>(M) * N * K) / (ms * 1e9);
          std::printf("  Dense 4096x4096 %-4s (rot_in=128)                     M=%3d:            %7.3f ms | %7.1f GB/s | %6.2f TOPS\n",
                      fitq2_code_name(c), M, ms, gbs, tops);
        }
      }
      cudaFree(d_x);
      cudaFree(d_y);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
  }

  return failures;
}

}  // namespace vx::fitq2::gpu
