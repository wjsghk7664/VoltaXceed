// Ampere sm_80/sm_86 native CUDA kernel implementations for Mistral 5 / NemoChonk.
#include "mistral5/mistral5_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "gpu/arch_policy.cuh"
#include "gpu/cublas_loader.h"
#include "kern/deq.cuh"
#include "kern/kcommon.cuh"
#include "kern/kv_q4.cuh"
#include "kern/kv_q8.cuh"
#include "mistral5/mistral5_collective_plan.h"
#include "mistral5/mistral5_fitq.cuh"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#if defined(CX_ARCH_PACK_BLACKWELL)
#include "arch/blackwell/bw_mistral5_sm120.h"
#endif
#if defined(CX_ARCH_PACK_HOPPER)
#include "arch/hopper/hopper_pdl.cuh"
#define M5_PDL_RESTRICT CX_PDL_RESTRICT
#else
#define M5_PDL_RESTRICT __restrict__
#endif

namespace vx::mistral5::kern {

namespace {

// ---- Dynamic cuBLAS API (loaded once via dlopen_cublas, zero link-time libcublas dependency) ----
struct M5CublasApi {
  using Handle = void*;
  using Status = int;
  static constexpr int OP_N = 0;
  static constexpr int OP_T = 1;
  static constexpr int R_16F = 2;
  static constexpr int R_16BF = 14;
  static constexpr int R_32F = 0;
  static constexpr int COMPUTE_32F = 68;
  static constexpr int GEMM_DEFAULT_TC = 99;
  static constexpr int MATH_TC = 1;

  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*set_ws_fn)(Handle, void*, size_t) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;
  bool tried = false;
  bool ok = false;

  bool load() {
    if (tried) return ok;
    tried = true;
    lib = vx::gpu::dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
    if (!lib) return false;
    auto sym = [&](const char* name) -> void* { return vx::gpu::dlsym_cublas(lib, name); };
    create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
    set_ws_fn = reinterpret_cast<decltype(set_ws_fn)>(sym("cublasSetWorkspace_v2"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
    ok = (create_fn && destroy_fn && set_stream_fn && gemm_ex_fn);
    if (!ok && lib) {
      vx::gpu::dlclose_cublas(lib);
      lib = nullptr;
    }
    return ok;
  }
};

std::mutex g_cb_mu;
M5CublasApi g_cb_api;

// ---- Common device math helpers ----
__device__ __forceinline__ float m5_f16f(uint16_t bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}
__device__ __forceinline__ float m5_bf16f(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}
__device__ __forceinline__ float m5_silu(float x) {
  return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float m5_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float m5_softplus(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}
__device__ __forceinline__ float m5_warp_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
__device__ __forceinline__ float m5_block_sum(float v, float* sm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  v = m5_warp_sum(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float s = (lane < nwarps) ? sm[lane] : 0.0f;
  s = m5_warp_sum(s);
  __syncthreads();
  return s;
}
__device__ __forceinline__ float m5_block_sum_1bar(float v, float* sm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  v = m5_warp_sum(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float s = (lane < nwarps) ? sm[lane] : 0.0f;
  return m5_warp_sum(s);
}
__device__ __forceinline__ void m5_block_sum2_1bar(float& va, float& vb, float* sma, float* smb) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  va = m5_warp_sum(va);
  vb = m5_warp_sum(vb);
  if (lane == 0) {
    sma[warp] = va;
    smb[warp] = vb;
  }
  __syncthreads();
  va = m5_warp_sum((lane < nwarps) ? sma[lane] : 0.0f);
  vb = m5_warp_sum((lane < nwarps) ? smb[lane] : 0.0f);
}
__device__ __forceinline__ int32_t m5_dp4a_s8s8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(a) >> (8 * k)) & 0xFFu));
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

// Alignment-safe, bounds-safe Q8_0 34-byte block loader (guarantees zero misaligned loads and zero OOB reads).
__device__ __forceinline__ void load_q8_0_block(const uint8_t* blk, float& d, int32_t (&q)[8]) {
  d = m5_f16f(__ldg(reinterpret_cast<const uint16_t*>(blk)));
  const uint8_t* qs = blk + 2;
  if ((reinterpret_cast<uintptr_t>(qs) & 3u) == 0u) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(qs);
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = static_cast<int32_t>(__ldg(p + i));
  } else {
    // blk is 4-byte aligned, so qs = blk + 2 is 2 mod 4.
    const uint32_t* p = reinterpret_cast<const uint32_t*>(blk);
    uint32_t prev = __ldg(p);
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const uint32_t cur = __ldg(p + i + 1);
      q[i] = static_cast<int32_t>((prev >> 16) | (cur << 16));
      prev = cur;
    }
    const uint32_t tail16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blk + 32)));
    q[7] = static_cast<int32_t>((prev >> 16) | (tail16 << 16));
  }
}

__device__ __forceinline__ void m5_pdl_wait() {
#if defined(CX_ARCH_PACK_HOPPER)
  vx::arch::hopper::pdl_wait();
#endif
}

__device__ __forceinline__ void m5_pdl_launch_dependents() {
#if defined(CX_ARCH_PACK_HOPPER)
  vx::arch::hopper::pdl_launch_dependents();
#endif
}

__device__ __forceinline__ uint32_t m5_ld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t m5_ld_cs_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint16_t v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 m5_ld_cs_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t m5_shf_r_clamp(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
  uint32_t out;
  asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(sh));
  return out;
#else
  return (sh >= 32u) ? hi : ((sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh))));
#endif
}

// Zero-divergence branchless Q8_0 34-byte block unpacker from coalesced-loaded SMEM buffer.
__device__ __forceinline__ void m5_unpack_q8_0_from_smem(
    const uint32_t* sw, int lane, float& d, int32_t (&q)[8]) {
  const int byte_off = lane * 34;
  const int w_idx = byte_off >> 2;
  const uint32_t u0 = sw[w_idx + 0];
  const uint32_t u1 = sw[w_idx + 1];
  const uint32_t u2 = sw[w_idx + 2];
  const uint32_t u3 = sw[w_idx + 3];
  const uint32_t u4 = sw[w_idx + 4];
  const uint32_t u5 = sw[w_idx + 5];
  const uint32_t u6 = sw[w_idx + 6];
  const uint32_t u7 = sw[w_idx + 7];
  const uint32_t u8 = sw[w_idx + 8];
  const bool is_odd = (lane & 1) != 0;
  d = m5_f16f(is_odd ? static_cast<uint16_t>(u0 >> 16) : static_cast<uint16_t>(u0 & 0xFFFFu));
  const uint32_t sh = is_odd ? 32u : 16u;
  q[0] = static_cast<int32_t>(m5_shf_r_clamp(u0, u1, sh));
  q[1] = static_cast<int32_t>(m5_shf_r_clamp(u1, u2, sh));
  q[2] = static_cast<int32_t>(m5_shf_r_clamp(u2, u3, sh));
  q[3] = static_cast<int32_t>(m5_shf_r_clamp(u3, u4, sh));
  q[4] = static_cast<int32_t>(m5_shf_r_clamp(u4, u5, sh));
  q[5] = static_cast<int32_t>(m5_shf_r_clamp(u5, u6, sh));
  q[6] = static_cast<int32_t>(m5_shf_r_clamp(u6, u7, sh));
  q[7] = static_cast<int32_t>(m5_shf_r_clamp(u7, u8, sh));
}

// Zero-divergence branchless MXFP4 17-byte block unpacker from coalesced-loaded SMEM buffer.
__device__ __forceinline__ void m5_unpack_mxfp4_from_smem(
    const uint32_t* sw, int byte_off, float& dw, int32_t (&qw)[8]) {
  const int w_idx = byte_off >> 2;
  const uint32_t bo = static_cast<uint32_t>(byte_off & 3);
  const uint32_t u0 = sw[w_idx + 0];
  const uint32_t u1 = sw[w_idx + 1];
  const uint32_t u2 = sw[w_idx + 2];
  const uint32_t u3 = sw[w_idx + 3];
  const uint32_t u4 = sw[w_idx + 4];
  dw = vx::quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>((u0 >> (bo << 3)) & 0xFFu));
  const uint32_t sh_c = (bo + 1u) << 3;
  const uint32_t w0 = m5_shf_r_clamp(u0, u1, sh_c);
  const uint32_t w1 = m5_shf_r_clamp(u1, u2, sh_c);
  const uint32_t w2 = m5_shf_r_clamp(u2, u3, sh_c);
  const uint32_t w3 = m5_shf_r_clamp(u3, u4, sh_c);
  qw[0] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w0 & 0x0F0F0F0Fu));
  qw[4] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w0 >> 4) & 0x0F0F0F0Fu));
  qw[1] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w1 & 0x0F0F0F0Fu));
  qw[5] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w1 >> 4) & 0x0F0F0F0Fu));
  qw[2] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w2 & 0x0F0F0F0Fu));
  qw[6] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w2 >> 4) & 0x0F0F0F0Fu));
  qw[3] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w3 & 0x0F0F0F0Fu));
  qw[7] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w3 >> 4) & 0x0F0F0F0Fu));
}

// Hopper streaming non-LRU Q8_0 34-byte block loader (avoids L2 thrash on large weight matrices).
__device__ __forceinline__ void load_q8_0_block_cs(const uint8_t* blk, float& d, int32_t (&q)[8]) {
  const uint8_t* qs = blk + 2;
  if ((reinterpret_cast<uintptr_t>(qs) & 3u) == 0u) {
    d = m5_f16f(m5_ld_cs_u16(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t* p = reinterpret_cast<const uint32_t*>(qs);
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = static_cast<int32_t>(m5_ld_cs_u32(p + i));
  } else {
    // blk is 4-byte aligned, so word 0 holds [scale_u16 | q0_lo16] in ONE streaming 32-bit load!
    const uint32_t* p = reinterpret_cast<const uint32_t*>(blk);
    uint32_t prev = m5_ld_cs_u32(p);
    d = m5_f16f(static_cast<uint16_t>(prev & 0xFFFFu));
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const uint32_t cur = m5_ld_cs_u32(p + i + 1);
      q[i] = static_cast<int32_t>((prev >> 16) | (cur << 16));
      prev = cur;
    }
    const uint32_t tail16 = static_cast<uint32_t>(m5_ld_cs_u16(reinterpret_cast<const uint16_t*>(blk + 32)));
    q[7] = static_cast<int32_t>((prev >> 16) | (tail16 << 16));
  }
}

// Aligned streaming 32-bit MXFP4 17-byte block loader (replaces 17 separate 1-byte __ldg loads!).
__device__ __forceinline__ void load_mxfp4_block_cs(const uint8_t* bp, bool tail_safe, float& dw, int32_t (&qw)[8]) {
  dw = vx::quant::nvfp::ue8m0_to_f32_half(__ldg(bp));
  const uint8_t* qs = bp + 1;
  const uintptr_t qa = reinterpret_cast<uintptr_t>(qs);
  const uint32_t bo = static_cast<uint32_t>(qa & 3u);
  uint32_t w0, w1, w2, w3;
  if (bo == 0u) {
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(qa);
    w0 = m5_ld_cs_u32(wp + 0);
    w1 = m5_ld_cs_u32(wp + 1);
    w2 = m5_ld_cs_u32(wp + 2);
    w3 = m5_ld_cs_u32(wp + 3);
  } else if (tail_safe) {
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(qa & ~uintptr_t(3));
    const uint32_t u0 = m5_ld_cs_u32(wp + 0);
    const uint32_t u1 = m5_ld_cs_u32(wp + 1);
    const uint32_t u2 = m5_ld_cs_u32(wp + 2);
    const uint32_t u3 = m5_ld_cs_u32(wp + 3);
    const uint32_t u4 = m5_ld_cs_u32(wp + 4);
    const unsigned sh = bo << 3;
    w0 = __funnelshift_r(u0, u1, sh);
    w1 = __funnelshift_r(u1, u2, sh);
    w2 = __funnelshift_r(u2, u3, sh);
    w3 = __funnelshift_r(u3, u4, sh);
  } else {
    auto ld_u32_bytes = [](const uint8_t* p) -> uint32_t {
      return static_cast<uint32_t>(__ldg(p + 0)) |
             (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
             (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
             (static_cast<uint32_t>(__ldg(p + 3)) << 24);
    };
    w0 = ld_u32_bytes(qs + 0);
    w1 = ld_u32_bytes(qs + 4);
    w2 = ld_u32_bytes(qs + 8);
    w3 = ld_u32_bytes(qs + 12);
  }
  qw[0] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w0 & 0x0F0F0F0Fu));
  qw[4] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w0 >> 4) & 0x0F0F0F0Fu));
  qw[1] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w1 & 0x0F0F0F0Fu));
  qw[5] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w1 >> 4) & 0x0F0F0F0Fu));
  qw[2] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w2 & 0x0F0F0F0Fu));
  qw[6] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w2 >> 4) & 0x0F0F0F0Fu));
  qw[3] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w3 & 0x0F0F0F0Fu));
  qw[7] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w3 >> 4) & 0x0F0F0F0Fu));
}

struct M5Q8Act32 {
  float d;
  int32_t q[8];
};
static_assert(sizeof(M5Q8Act32) == 36, "M5Q8Act32 must be 36 bytes");

// 8-lane sub-warp exact Q8_1 block quantizer from register float4 (ZERO extra HBM reads, bit-identical to m5_quant_x_q8_kernel!).
// Prerequisite: 8 consecutive lanes (lane & 7 = 0..7) hold 32 consecutive floats of block `dst_blk`.
__device__ __forceinline__ void m5_emit_q8_block_from_f4(float4 fv, M5Q8Act32* dst_blk, int sub8) {
  float mx = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  const bool valid = (mx > 0.0f && isfinite(mx));
  const float d = valid ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv = valid ? (127.0f / mx) : 0.0f;
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fv.x * inv))))));
  const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fv.y * inv))))));
  const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fv.z * inv))))));
  const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fv.w * inv))))));
  dst_blk->q[sub8] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  if (sub8 == 0) dst_blk->d = d;
}

// Quantize X [R, K] -> Q8_1 blocks M5Q8Act32 [R, K/32] (1 warp per 32-elem block, Hopper PDL-aware).
__global__ void __launch_bounds__(128) m5_quant_x_q8_kernel(
    const float* M5_PDL_RESTRICT X, int R, int K, int ld_x, M5Q8Act32* __restrict__ dst) {
  m5_pdl_wait();
  const int nb = K >> 5;
  const int total = R * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) {
    m5_pdl_launch_dependents();
    return;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nb;
  const int b = wid - r * nb;
  const float v = X[static_cast<int64_t>(r) * ld_x + b * 32 + lane];
  float mx = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  const float d = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int qi = max(-127, min(127, __float2int_rn(v * inv)));
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
  const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
  const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
  const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
  M5Q8Act32* out = dst + wid;
  if ((lane & 3) == 0) {
    out->q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  }
  if (lane == 0) out->d = d;
  m5_pdl_launch_dependents();
}

// Quantize X [n_rows, K] -> Q8_1 blocks M5Q8Act32 [n_rows, K/32] with optional clamped_relu2 & d_counts (Hopper PDL).
__global__ void __launch_bounds__(128) m5_quant_x_q8_counted_kernel(
    const float* M5_PDL_RESTRICT X, int n_rows_max, int K, bool apply_relu2, float clamp_c,
    const int* M5_PDL_RESTRICT d_counts, M5Q8Act32* __restrict__ dst) {
  m5_pdl_wait();
  const int n_rows = d_counts ? d_counts[1] : n_rows_max;
  const int nb = K >> 5;
  const int total = n_rows * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) {
    m5_pdl_launch_dependents();
    return;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nb;
  const int b = wid - r * nb;
  float v = X[static_cast<int64_t>(r) * K + b * 32 + lane];
  if (apply_relu2) v = vx::mistral5::fitq::clamped_relu2(v, clamp_c);
  float mx = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  const float d = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int qi = max(-127, min(127, __float2int_rn(v * inv)));
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
  const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
  const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
  const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
  M5Q8Act32* out = dst + wid;
  if ((lane & 3) == 0) {
    out->q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  }
  if (lane == 0) out->d = d;
  m5_pdl_launch_dependents();
}

// Fast Ampere dp4a Q8_0 GEMV for 1..4 rows in a single weight pass with optional Split-K and dual-output split2!
template <int R_BLK, int KS>
__global__ void __launch_bounds__(256) m5_gemv_q8_0_dp4a_kernel(
    const uint8_t* __restrict__ W, const M5Q8Act32* __restrict__ Xq,
    float* __restrict__ Y1, int ld_y1, float* __restrict__ Y2, int ld_y2, int split_m,
    int R, int M, int K, bool add_to_y) {
  constexpr int RG = 8 / KS;
  __shared__ float sm_part[KS > 1 ? RG * KS * R_BLK : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ks = warp & (KS - 1);
  const int rg = warp / KS;

  const int row_m = static_cast<int>(blockIdx.x) * RG + rg;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (row_m >= M || r0 >= R) return;

  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb) * 34;
  const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
  const int nr = min(R_BLK, R - r0);

  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  const int stride = 32 * KS;
  const int start = ks * 32 + lane;
  for (int b = start; b < nb; b += stride) {
    float dw;
    int32_t qw[8];
    load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) {
        const M5Q8Act32* ax = Xq + static_cast<int64_t>(r0 + j) * nb + b;
        const float dx = __ldg(&ax->d);
        int32_t isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], __ldg(&ax->q[k]), isum);
        acc[j] = fmaf(dw * dx, static_cast<float>(isum), acc[j]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    if (j < nr) acc[j] = m5_warp_sum(acc[j]);
  }

  const bool to_y2 = (Y2 != nullptr && row_m >= split_m);
  float* out_base = to_y2 ? Y2 : Y1;
  const int out_ld = to_y2 ? ld_y2 : ld_y1;
  const int out_col = to_y2 ? (row_m - split_m) : row_m;

  if constexpr (KS == 1) {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + acc[j]) : acc[j];
        }
      }
    }
  } else {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) sm_part[(rg * KS + ks) * R_BLK + j] = acc[j];
    }
    __syncthreads();
    if (ks == 0 && lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float s = 0.0f;
#pragma unroll
          for (int k = 0; k < KS; ++k) s += sm_part[(rg * KS + k) * R_BLK + j];
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + s) : s;
        }
      }
    }
  }
}

// Unpack 1 Q8_0 34-byte block for `lane` (0..31) from coalesced 272-word warp SMEM strip `sw` (1,088 B).
__device__ __forceinline__ void m5_unpack_q8_from_smem(
    const uint32_t* sw, int lane, float& dw, int32_t (&qw)[8]) {
  const int wi = (lane * 17) >> 1;
  if ((lane & 1) == 0) {
    uint32_t prev = sw[wi];
    dw = m5_f16f(static_cast<uint16_t>(prev & 0xFFFFu));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t cur = sw[wi + 1 + i];
      qw[i] = static_cast<int32_t>((prev >> 16) | (cur << 16));
      prev = cur;
    }
  } else {
    dw = m5_f16f(static_cast<uint16_t>(sw[wi] >> 16));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      qw[i] = static_cast<int32_t>(sw[wi + 1 + i]);
    }
  }
}

// Hopper Cycle 10+ Coalesced Warp-Strip Streaming Q8_0 dp4a GEMV:
// - Per-warp 1,088 B (32 blocks = 272 u32 / 68 uint4) 100% coalesced `ld.global.cs` strip -> sm_w[8][272]
//   (eliminates 34B-strided uncoalesced global loads & even/odd warp divergence -> 2.5-3x HBM3 BW!)
// - Tight per-R_BLK SMEM (`R_BLK=1`: 9.2+8.5=17.7 KiB -> 6+ CTAs/SM; `R_BLK=8`: opt-in dynamic SMEM!)
template <int R_BLK, int KS>
__global__ void __launch_bounds__(256) m5_gemv_q8_0_dp4a_hopper_kernel(
    const uint8_t* __restrict__ W, const M5Q8Act32* M5_PDL_RESTRICT Xq,
    float* __restrict__ Y1, int ld_y1, float* __restrict__ Y2, int ld_y2, int split_m,
    int R, int M, int K, bool add_to_y, int dyn_smem_blks = 0) {
  constexpr int RG = 8 / KS;
  constexpr int kStaticSmemBlks = (R_BLK == 8) ? 1 : ((R_BLK == 1) ? 256 : ((R_BLK == 2) ? 448 : 768));
  __shared__ M5Q8Act32 sm_x_static[kStaticSmemBlks];
  __shared__ alignas(16) uint32_t sm_w[8][272];  // 8 warps x 1,088 B = 8,704 B (16B-aligned!)
  extern __shared__ uint32_t sm_x_dyn_u32[];
  __shared__ float sm_part[(KS > 1) ? (8 * R_BLK) : 1];
  M5Q8Act32* sm_x = (R_BLK == 8) ? reinterpret_cast<M5Q8Act32*>(sm_x_dyn_u32) : sm_x_static;
  const int max_smem_blks = (R_BLK == 8) ? dyn_smem_blks : kStaticSmemBlks;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ks = warp & (KS - 1);
  const int rg = warp / KS;

  const int row_m = static_cast<int>(blockIdx.x) * RG + rg;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) {
    m5_pdl_launch_dependents();
    return;
  }

  const int nb = K >> 5;
  const int nr = min(R_BLK, R - r0);
  const int total_x_blks = nr * nb;
  const bool use_smem_x = (total_x_blks <= max_smem_blks);

  m5_pdl_wait();

  if (use_smem_x) {
    const int total_u32 = total_x_blks * 9;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(Xq + static_cast<int64_t>(r0) * nb);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sm_x);
    for (int i = tid; i < total_u32; i += 256) {
      dst_u32[i] = src_u32[i];
    }
    __syncthreads();
  }

  if constexpr (KS == 1) {
    if (row_m >= M) {
      m5_pdl_launch_dependents();
      return;
    }
  }

  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  if (KS == 1 || row_m < M) {
    const int64_t row_bytes = static_cast<int64_t>(nb) * 34;
    const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
    const int stride = 32 * KS;
    for (int b0 = ks * 32; b0 < nb; b0 += stride) {
      const uint8_t* cptr = w_row + static_cast<int64_t>(b0) * 34;
      const uintptr_t caddr = reinterpret_cast<uintptr_t>(cptr);
      const bool full32 = (b0 + 32 <= nb);
      const bool strip16 = full32 && ((caddr & 15u) == 0u);
      const bool strip4 = full32 && !strip16 && ((caddr & 3u) == 0u);
      if (strip16) {
        const uint4* s4 = reinterpret_cast<const uint4*>(cptr);
        uint4* d4 = reinterpret_cast<uint4*>(sm_w[warp]);
        d4[lane] = m5_ld_cs_u4(s4 + lane);
        d4[32 + lane] = m5_ld_cs_u4(s4 + 32 + lane);
        if (lane < 4) d4[64 + lane] = m5_ld_cs_u4(s4 + 64 + lane);
        __syncwarp();
      } else if (strip4) {
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(cptr);
        uint32_t* d32 = sm_w[warp];
#pragma unroll
        for (int i = 0; i < 8; ++i) d32[i * 32 + lane] = m5_ld_cs_u32(s32 + i * 32 + lane);
        if (lane < 16) d32[256 + lane] = m5_ld_cs_u32(s32 + 256 + lane);
        __syncwarp();
      }
      const int b = b0 + lane;
      if (b < nb) {
        float dw;
        int32_t qw[8];
        if (strip16 || strip4) {
          m5_unpack_q8_from_smem(sm_w[warp], lane, dw, qw);
        } else {
          load_q8_0_block_cs(w_row + static_cast<int64_t>(b) * 34, dw, qw);
        }
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const M5Q8Act32* ax = use_smem_x ? (sm_x + j * nb + b) : (Xq + static_cast<int64_t>(r0 + j) * nb + b);
            const float dx = ax->d;
            int32_t isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax->q[k], isum);
            acc[j] = fmaf(dw * dx, static_cast<float>(isum), acc[j]);
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) acc[j] = m5_warp_sum(acc[j]);
    }
  }

  if constexpr (KS == 1) {
    if (lane == 0) {
      const bool to_y2 = (Y2 != nullptr && row_m >= split_m);
      float* out_base = to_y2 ? Y2 : Y1;
      const int out_ld = to_y2 ? ld_y2 : ld_y1;
      const int out_col = to_y2 ? (row_m - split_m) : row_m;
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + acc[j]) : acc[j];
        }
      }
    }
  } else {
    if (row_m < M && lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) sm_part[(rg * KS + ks) * R_BLK + j] = acc[j];
    }
    __syncthreads();
    if (row_m < M && ks == 0 && lane == 0) {
      const bool to_y2 = (Y2 != nullptr && row_m >= split_m);
      float* out_base = to_y2 ? Y2 : Y1;
      const int out_ld = to_y2 ? ld_y2 : ld_y1;
      const int out_col = to_y2 ? (row_m - split_m) : row_m;
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float s = 0.0f;
#pragma unroll
          for (int k = 0; k < KS; ++k) s += sm_part[(rg * KS + k) * R_BLK + j];
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + s) : s;
        }
      }
    }
  }
  m5_pdl_launch_dependents();
}

// Exact FP32 Q8_0 GEMV (no activation quantization, supports optional dual-output split2).
__global__ void __launch_bounds__(128) m5_gemv_q8_0_f32_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y1, int ld_y1, float* __restrict__ Y2, int ld_y2, int split_m,
    int R, int M, int K, int ld_x, bool add_to_y) {
  const int row_m = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int r = static_cast<int>(blockIdx.y);
  if (row_m >= M || r >= R) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nb = K >> 5;
  const uint8_t* w_row = W + static_cast<int64_t>(row_m) * static_cast<int64_t>(nb) * 34;
  const float* x_row = X + static_cast<int64_t>(r) * ld_x;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    float dw;
    int32_t qw[8];
    load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
    const float* bx = x_row + b * 32;
    float sub = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t w = static_cast<uint32_t>(qw[k]);
      const float4 xv = *reinterpret_cast<const float4*>(bx + k * 4);
      sub = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), xv.x, sub);
      sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), xv.y, sub);
      sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), xv.z, sub);
      sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), xv.w, sub);
    }
    acc = fmaf(dw, sub, acc);
  }
  const float sum = m5_warp_sum(acc);
  if (lane == 0) {
    const bool to_y2 = (Y2 != nullptr && row_m >= split_m);
    float* out_base = to_y2 ? Y2 : Y1;
    const int out_ld = to_y2 ? ld_y2 : ld_y1;
    const int out_col = to_y2 ? (row_m - split_m) : row_m;
    float* dst = out_base + static_cast<int64_t>(r) * out_ld + out_col;
    *dst = add_to_y ? (*dst + sum) : sum;
  }
}

__device__ __forceinline__ bool m5_tok_allowed(const uint32_t* mrow, int g_tok) {
  if (!mrow) return true;
  return ((__ldg(mrow + (g_tok >> 5)) >> (g_tok & 31)) & 1u) != 0u;
}

// Fused vocab-sharded Q8_0 dp4a LM head + Stage-1 CTA argmax (ZERO global d_logits write/read!).
// Optional bitmask `mask_words` ([R, mask_stride_words]) skips masked vocab rows completely with zero HBM weight reads.
template <int R_BLK, bool HAS_MASK>
__global__ void __launch_bounds__(256) m5_lm_head_q8_0_dp4a_argmax_stage1_kernel(
    const uint8_t* __restrict__ W, const M5Q8Act32* __restrict__ Xq,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx,
    float* __restrict__ blk_lse) {
  __shared__ float sm_v[8][R_BLK];
  __shared__ int32_t sm_i[8][R_BLK];
  __shared__ float sm_se[8][R_BLK];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb) * 34;

  float best_v[R_BLK];
  int32_t best_i[R_BLK];
  float best_se[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    best_v[j] = -FLT_MAX;
    best_i[j] = V_local;
    best_se[j] = 0.0f;
  }

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    uint32_t row_mask = 0u;
    if constexpr (HAS_MASK) {
      const int g_tok = v0 + row_m;
      const int w_idx = g_tok >> 5;
      const uint32_t bit = 1u << (g_tok & 31);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (__ldg(mask_words + static_cast<int64_t>(r0 + j) * mask_stride_words + w_idx) & bit)) {
          row_mask |= (1u << j);
        }
      }
      if (row_mask == 0u) continue;
    }

    const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
      float dw;
      int32_t qw[8];
      load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
          const M5Q8Act32* ax = Xq + static_cast<int64_t>(r0 + j) * nb + b;
          const float dx = __ldg(&ax->d);
          int32_t isum = 0;
#pragma unroll
          for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], __ldg(&ax->q[k]), isum);
          acc[j] = fmaf(dw * dx, static_cast<float>(isum), acc[j]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
        const float sum = m5_warp_sum(acc[j]);
        if (lane == 0 && isfinite(sum)) {
          if (blk_lse) {
            if (best_i[j] >= V_local) {
              best_v[j] = sum;
              best_i[j] = row_m;
              best_se[j] = 1.0f;
            } else if (sum > best_v[j]) {
              best_se[j] = best_se[j] * __expf(best_v[j] - sum) + 1.0f;
              best_v[j] = sum;
              best_i[j] = row_m;
            } else {
              best_se[j] += __expf(sum - best_v[j]);
              if (sum == best_v[j] && row_m < best_i[j]) best_i[j] = row_m;
            }
          } else if (best_i[j] >= V_local || sum > best_v[j] || (sum == best_v[j] && row_m < best_i[j])) {
            best_v[j] = sum;
            best_i[j] = row_m;
          }
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      sm_v[warp][j] = best_v[j];
      sm_i[warp][j] = best_i[j];
      if (blk_lse) sm_se[warp][j] = best_se[j];
    }
  }
  __syncthreads();

  if (tid < nr) {
    const int j = tid;
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fse = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (sm_i[w][j] < V_local) {
        const float v = sm_v[w][j];
        const int32_t id = sm_i[w][j];
        if (blk_lse) {
          const float se = sm_se[w][j];
          if (fi >= V_local) {
            fv = v;
            fi = id;
            fse = se;
          } else if (v > fv) {
            fse = fse * __expf(fv - v) + se;
            fv = v;
            fi = id;
          } else {
            fse += se * __expf(v - fv);
            if (v == fv && id < fi) fi = id;
          }
        } else if (fi >= V_local || v > fv || (v == fv && id < fi)) {
          fv = v;
          fi = id;
        }
      }
    }
    const int n_ctas = static_cast<int>(gridDim.x);
    const int64_t out_off = static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x);
    blk_val[out_off] = fv;
    blk_idx[out_off] = (fi < V_local) ? (v0 + fi) : -1;
    if (blk_lse) blk_lse[out_off] = fse;
  }
}

// Hopper Cycle 10+ Coalesced-uint4 Streaming LM Head Q8_0 dp4a + Argmax Stage 1:
// - Supports R_BLK in {1, 2, 4, 8} (R_BLK=8 halves vocab reads at C=16 from 4x -> 2x!)
// - R_BLK<=4: 27.6 KiB static SMEM (`768` blks -> covers D=5632: 4*176=704 <= 768!)
// - R_BLK==8: Hopper opt-in dynamic SMEM (`50.7 KiB` at D=5632 -> 8*176=1408 blks, configured outside graph capture!)
// - Stores warp best_v/i/se directly in SMEM (frees 3*R_BLK = 24 regs/thr -> 0 B spills at R_BLK=8!)
template <int R_BLK, bool HAS_MASK>
__global__ void __launch_bounds__(256) m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel(
    const uint8_t* __restrict__ W, const M5Q8Act32* M5_PDL_RESTRICT Xq,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx,
    float* __restrict__ blk_lse, int dyn_smem_blks = 0) {
  constexpr int kStaticSmemBlks = (R_BLK >= 8) ? 1 : 768;
  __shared__ M5Q8Act32 sm_x_static[kStaticSmemBlks];
  extern __shared__ uint32_t sm_x_dyn_u32[];
  __shared__ float sm_v[8][R_BLK];
  __shared__ int32_t sm_i[8][R_BLK];
  __shared__ float sm_se[8][R_BLK];
  M5Q8Act32* sm_x = (R_BLK >= 8) ? reinterpret_cast<M5Q8Act32*>(sm_x_dyn_u32) : sm_x_static;
  const int max_smem_blks = (R_BLK >= 8) ? dyn_smem_blks : kStaticSmemBlks;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb) * 34;
  const int total_x_blks = nr * nb;
  const bool use_smem_x = (total_x_blks <= max_smem_blks);

  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      sm_v[warp][j] = -FLT_MAX;
      sm_i[warp][j] = V_local;
      if (blk_lse) sm_se[warp][j] = 0.0f;
    }
  }

  m5_pdl_wait();

  if (use_smem_x) {
    const int total_u32 = total_x_blks * 9;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(Xq + static_cast<int64_t>(r0) * nb);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sm_x);
    for (int i = tid; i < total_u32; i += 256) dst_u32[i] = src_u32[i];
    __syncthreads();
  }

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    uint32_t row_mask = 0u;
    if constexpr (HAS_MASK) {
      const int g_tok = v0 + row_m;
      const int w_idx = g_tok >> 5;
      const uint32_t bit = 1u << (g_tok & 31);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (__ldg(mask_words + static_cast<int64_t>(r0 + j) * mask_stride_words + w_idx) & bit)) {
          row_mask |= (1u << j);
        }
      }
      if (row_mask == 0u) continue;
    }

    const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
      float dw;
      int32_t qw[8];
      load_q8_0_block_cs(w_row + static_cast<int64_t>(b) * 34, dw, qw);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
          const M5Q8Act32* ax = use_smem_x ? (sm_x + j * nb + b) : (Xq + static_cast<int64_t>(r0 + j) * nb + b);
          const float dx = ax->d;
          int32_t isum = 0;
#pragma unroll
          for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax->q[k], isum);
          acc[j] = fmaf(dw * dx, static_cast<float>(isum), acc[j]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
        const float sum = m5_warp_sum(acc[j]);
        if (lane == 0 && isfinite(sum)) {
          const int32_t bi = sm_i[warp][j];
          const float bv = sm_v[warp][j];
          if (blk_lse) {
            if (bi >= V_local) {
              sm_v[warp][j] = sum;
              sm_i[warp][j] = row_m;
              sm_se[warp][j] = 1.0f;
            } else if (sum > bv) {
              sm_se[warp][j] = sm_se[warp][j] * __expf(bv - sum) + 1.0f;
              sm_v[warp][j] = sum;
              sm_i[warp][j] = row_m;
            } else {
              sm_se[warp][j] += __expf(sum - bv);
              if (sum == bv && row_m < bi) sm_i[warp][j] = row_m;
            }
          } else if (bi >= V_local || sum > bv || (sum == bv && row_m < bi)) {
            sm_v[warp][j] = sum;
            sm_i[warp][j] = row_m;
          }
        }
      }
    }
  }
  __syncthreads();

  if (tid < nr) {
    const int j = tid;
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fse = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (sm_i[w][j] < V_local) {
        const float v = sm_v[w][j];
        const int32_t id = sm_i[w][j];
        if (blk_lse) {
          const float se = sm_se[w][j];
          if (fi >= V_local) {
            fv = v;
            fi = id;
            fse = se;
          } else if (v > fv) {
            fse = fse * __expf(fv - v) + se;
            fv = v;
            fi = id;
          } else {
            fse += se * __expf(v - fv);
            if (v == fv && id < fi) fi = id;
          }
        } else if (fi >= V_local || v > fv || (v == fv && id < fi)) {
          fv = v;
          fi = id;
        }
      }
    }
    const int n_ctas = static_cast<int>(gridDim.x);
    const int64_t out_off = static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x);
    blk_val[out_off] = fv;
    blk_idx[out_off] = (fi < V_local) ? (v0 + fi) : -1;
    if (blk_lse) blk_lse[out_off] = fse;
  }
  m5_pdl_launch_dependents();
}

// Fused vocab-sharded Q8_0 exact FP32 LM head + Stage-1 CTA argmax (exact_mode, ZERO d_logits traffic).
template <int R_BLK, bool HAS_MASK>
__global__ void __launch_bounds__(256) m5_lm_head_q8_0_f32_argmax_stage1_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx,
    float* __restrict__ blk_lse) {
  __shared__ float sm_v[8][R_BLK];
  __shared__ int32_t sm_i[8][R_BLK];
  __shared__ float sm_se[8][R_BLK];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb) * 34;

  float best_v[R_BLK];
  int32_t best_i[R_BLK];
  float best_se[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    best_v[j] = -FLT_MAX;
    best_i[j] = V_local;
    best_se[j] = 0.0f;
  }

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    uint32_t row_mask = 0u;
    if constexpr (HAS_MASK) {
      const int g_tok = v0 + row_m;
      const int w_idx = g_tok >> 5;
      const uint32_t bit = 1u << (g_tok & 31);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (__ldg(mask_words + static_cast<int64_t>(r0 + j) * mask_stride_words + w_idx) & bit)) {
          row_mask |= (1u << j);
        }
      }
      if (row_mask == 0u) continue;
    }

    const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
      float dw;
      int32_t qw[8];
      load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
          const float* bx = X + static_cast<int64_t>(r0 + j) * K + b * 32;
          float sub = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const uint32_t w = static_cast<uint32_t>(qw[k]);
            const float4 xv = __ldg(reinterpret_cast<const float4*>(bx + k * 4));
            sub = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), xv.x, sub);
            sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), xv.y, sub);
            sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), xv.z, sub);
            sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), xv.w, sub);
          }
          acc[j] = fmaf(dw, sub, acc[j]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
        const float sum = m5_warp_sum(acc[j]);
        if (lane == 0 && isfinite(sum)) {
          if (blk_lse) {
            if (best_i[j] >= V_local) {
              best_v[j] = sum;
              best_i[j] = row_m;
              best_se[j] = 1.0f;
            } else if (sum > best_v[j]) {
              best_se[j] = best_se[j] * __expf(best_v[j] - sum) + 1.0f;
              best_v[j] = sum;
              best_i[j] = row_m;
            } else {
              best_se[j] += __expf(sum - best_v[j]);
              if (sum == best_v[j] && row_m < best_i[j]) best_i[j] = row_m;
            }
          } else if (best_i[j] >= V_local || sum > best_v[j] || (sum == best_v[j] && row_m < best_i[j])) {
            best_v[j] = sum;
            best_i[j] = row_m;
          }
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      sm_v[warp][j] = best_v[j];
      sm_i[warp][j] = best_i[j];
      if (blk_lse) sm_se[warp][j] = best_se[j];
    }
  }
  __syncthreads();

  if (tid < nr) {
    const int j = tid;
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fse = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (sm_i[w][j] < V_local) {
        const float v = sm_v[w][j];
        const int32_t id = sm_i[w][j];
        if (blk_lse) {
          const float se = sm_se[w][j];
          if (fi >= V_local) {
            fv = v;
            fi = id;
            fse = se;
          } else if (v > fv) {
            fse = fse * __expf(fv - v) + se;
            fv = v;
            fi = id;
          } else {
            fse += se * __expf(v - fv);
            if (v == fv && id < fi) fi = id;
          }
        } else if (fi >= V_local || v > fv || (v == fv && id < fi)) {
          fv = v;
          fi = id;
        }
      }
    }
    const int n_ctas = static_cast<int>(gridDim.x);
    const int64_t out_off = static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x);
    blk_val[out_off] = fv;
    blk_idx[out_off] = (fi < V_local) ? (v0 + fi) : -1;
    if (blk_lse) blk_lse[out_off] = fse;
  }
}

__global__ void __launch_bounds__(256) m5_argmax_pairs_stage2_kernel(
    const float* M5_PDL_RESTRICT blk_val, const int32_t* M5_PDL_RESTRICT blk_idx,
    const float* M5_PDL_RESTRICT blk_lse,
    int R, int n_ctas, float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out,
    float* __restrict__ sum_exp_out) {
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  __shared__ float sse[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool want_se = (blk_lse != nullptr && sum_exp_out != nullptr);
  m5_pdl_wait();
  const float* vr = blk_val + static_cast<int64_t>(r) * n_ctas;
  const int32_t* ir = blk_idx + static_cast<int64_t>(r) * n_ctas;
  const float* ser = want_se ? (blk_lse + static_cast<int64_t>(r) * n_ctas) : nullptr;

  float bv = -FLT_MAX;
  int32_t bi = INT_MAX;
  float bse = 0.0f;
  for (int i = tid; i < n_ctas; i += 256) {
    const float v = vr[i];
    const int32_t id = ir[i];
    if (id >= 0 && isfinite(v)) {
      if (want_se) {
        const float se = ser[i];
        if (bi == INT_MAX) {
          bv = v;
          bi = id;
          bse = se;
        } else if (v > bv) {
          bse = bse * __expf(bv - v) + se;
          bv = v;
          bi = id;
        } else {
          bse += se * __expf(v - bv);
          if (v == bv && id < bi) bi = id;
        }
      } else if (bi == INT_MAX || v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
      }
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
    const float ose = want_se ? __shfl_xor_sync(0xffffffffu, bse, m) : 0.0f;
    if (oi < INT_MAX) {
      if (want_se) {
        if (bi == INT_MAX) {
          bv = ov;
          bi = oi;
          bse = ose;
        } else if (ov > bv) {
          bse = bse * __expf(bv - ov) + ose;
          bv = ov;
          bi = oi;
        } else {
          bse += ose * __expf(ov - bv);
          if (ov == bv && oi < bi) bi = oi;
        }
      } else if (bi == INT_MAX || ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
  }
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
    if (want_se) sse[warp] = bse;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = INT_MAX;
    float fse = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (si[w] < INT_MAX) {
        const float v = sv[w];
        const int32_t id = si[w];
        if (want_se) {
          const float se = sse[w];
          if (fi == INT_MAX) {
            fv = v;
            fi = id;
            fse = se;
          } else if (v > fv) {
            fse = fse * __expf(fv - v) + se;
            fv = v;
            fi = id;
          } else {
            fse += se * __expf(v - fv);
            if (v == fv && id < fi) fi = id;
          }
        } else if (fi == INT_MAX || v > fv || (v == fv && id < fi)) {
          fv = v;
          fi = id;
        }
      }
    }
    max_val_out[r] = fv;
    argmax_out[r] = (fi == INT_MAX) ? -1 : fi;
    if (sum_exp_out) sum_exp_out[r] = (fi == INT_MAX) ? 0.0f : fse;
  }
  m5_pdl_launch_dependents();
}

// Universal GGML GEMV + dual-output split2 (exact deq32<T>, up to 8 rows per tile, deterministic warp butterfly).
// Used as fallback for community GGML quants (Q4_K, Q5_K, Q6_K, Q4_0, IQ4_XS, MXFP4, etc.) outside Q8_0/BF16/F16/F32.
template <int T>
__global__ void __launch_bounds__(128) m5_gemv_ggml_kernel(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const float* __restrict__ X,
    float* __restrict__ Y1, int ld_y1, float* __restrict__ Y2, int ld_y2, int split_m,
    int R, int M, int K, int ld_x, bool add_to_y) {
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 4 + warp;
  if (o >= M) return;

  const uint8_t* wrow = W + static_cast<size_t>(o) * row_bytes;
  const int G = K >> 5;

  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = (R - r0 < 8) ? (R - r0) : 8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int g = lane; g < G; g += 32) {
      float wv[32];
      vx::kern::deq32<T>(wrow + static_cast<size_t>(g / GPB) * BB, g % GPB, wv);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r >= n) break;
        const float4* xp = reinterpret_cast<const float4*>(
            X + static_cast<size_t>(r0 + r) * ld_x + static_cast<size_t>(g) * 32);
        float t = acc[r];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float4 xv = __ldg(xp + k);
          t = fmaf(wv[4 * k], xv.x, t);
          t = fmaf(wv[4 * k + 1], xv.y, t);
          t = fmaf(wv[4 * k + 2], xv.z, t);
          t = fmaf(wv[4 * k + 3], xv.w, t);
        }
        acc[r] = t;
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r >= n) break;
      const float sum = m5_warp_sum(acc[r]);
      if (lane == 0) {
        float* dst = (Y2 != nullptr && o >= split_m)
                         ? (Y2 + static_cast<size_t>(r0 + r) * ld_y2 + (o - split_m))
                         : (Y1 + static_cast<size_t>(r0 + r) * ld_y1 + o);
        *dst = add_to_y ? (*dst + sum) : sum;
      }
    }
  }
}

template <int T>
__global__ void __launch_bounds__(128) m5_deq_ggml_to_f16_kernel(
    const uint8_t* __restrict__ W, size_t row_bytes,
    int m0, int mb, int K, __half* __restrict__ dst_f16) {
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  const int G = K >> 5;
  const int total_groups = mb * G;
  const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (idx >= total_groups) return;
  const int mr = idx / G;
  const int g = idx - mr * G;
  const uint8_t* wrow = W + static_cast<size_t>(m0 + mr) * row_bytes;
  float wv[32];
  vx::kern::deq32<T>(wrow + static_cast<size_t>(g / GPB) * BB, g % GPB, wv);
  __half2* out2 = reinterpret_cast<__half2*>(dst_f16 + static_cast<size_t>(mr) * K + static_cast<size_t>(g) * 32);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    out2[k] = __floats2half2_rn(wv[2 * k], wv[2 * k + 1]);
  }
}

// Universal GGML grouped routed-expert Up / Down kernel (exact deq32<T>, supports all community GGUF quants).
template <int T, bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(128) m5_std_moe_ggml_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const float* __restrict__ x_f32, float* __restrict__ out,
    int ng_max, int K, int M, size_t row_bytes, const int* __restrict__ d_counts) {
  constexpr int GPB = vx::kern::Fmt<T>::BE / 32;
  constexpr int BB = vx::kern::Fmt<T>::BB;
  constexpr int kGrpNc = 4;

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 4 + warp;
  if (o >= M) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ptrs[g]) + static_cast<size_t>(o) * row_bytes;
  const int G = K >> 5;

  for (int ec = c0; ec < c1; ec += kGrpNc) {
    const int nc = min(kGrpNc, c1 - ec);
    float acc[kGrpNc] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int grp = lane; grp < G; grp += 32) {
      float wv[32];
      vx::kern::deq32<T>(wrow + static_cast<size_t>(grp / GPB) * BB, grp % GPB, wv);
#pragma unroll
      for (int c = 0; c < kGrpNc; ++c) {
        if (c >= nc) break;
        const int ar = IsDown ? (ec + c) : cell_row[ec + c];
        const float4* xp = reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(ar) * K + static_cast<size_t>(grp) * 32);
        float t = acc[c];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float4 xv = __ldg(xp + k);
          t = fmaf(wv[4 * k], xv.x, t);
          t = fmaf(wv[4 * k + 1], xv.y, t);
          t = fmaf(wv[4 * k + 2], xv.z, t);
          t = fmaf(wv[4 * k + 3], xv.w, t);
        }
        acc[c] = t;
      }
    }
#pragma unroll
    for (int c = 0; c < kGrpNc; ++c) {
      if (c >= nc) break;
      const float sum = m5_warp_sum(acc[c]);
      if (lane == 0) {
        if constexpr (!IsDown) {
          out[static_cast<size_t>(ec + c) * M + o] = sum;
        } else {
          const float val = sum * cell_w[ec + c];
          if constexpr (AtomicOut) {
            atomicAdd(&out[static_cast<size_t>(cell_row[ec + c]) * M + o], val);
          } else {
            out[static_cast<size_t>(ec + c) * M + o] = val;
          }
        }
      }
    }
  }
}

#define M5_DISPATCH_GGML_EXTRA(WTYPE, FN, ...)                                    \
  do {                                                                            \
    switch (static_cast<int>(WTYPE)) {                                            \
      case vx::kern::T_Q4_0:       FN<vx::kern::T_Q4_0>(__VA_ARGS__); break;      \
      case vx::kern::T_Q4_1:       FN<vx::kern::T_Q4_1>(__VA_ARGS__); break;      \
      case vx::kern::T_Q5_0:       FN<vx::kern::T_Q5_0>(__VA_ARGS__); break;      \
      case vx::kern::T_Q5_1:       FN<vx::kern::T_Q5_1>(__VA_ARGS__); break;      \
      case vx::kern::T_Q8_1:       FN<vx::kern::T_Q8_1>(__VA_ARGS__); break;      \
      case vx::kern::T_Q2_K:       FN<vx::kern::T_Q2_K>(__VA_ARGS__); break;      \
      case vx::kern::T_Q3_K:       FN<vx::kern::T_Q3_K>(__VA_ARGS__); break;      \
      case vx::kern::T_Q4_K:       FN<vx::kern::T_Q4_K>(__VA_ARGS__); break;      \
      case vx::kern::T_Q5_K:       FN<vx::kern::T_Q5_K>(__VA_ARGS__); break;      \
      case vx::kern::T_Q6_K:       FN<vx::kern::T_Q6_K>(__VA_ARGS__); break;      \
      case vx::kern::T_Q8_K:       FN<vx::kern::T_Q8_K>(__VA_ARGS__); break;      \
      case vx::kern::T_IQ1_S:      FN<vx::kern::T_IQ1_S>(__VA_ARGS__); break;     \
      case vx::kern::T_IQ1_M:      FN<vx::kern::T_IQ1_M>(__VA_ARGS__); break;     \
      case vx::kern::T_IQ2_XXS:    FN<vx::kern::T_IQ2_XXS>(__VA_ARGS__); break;   \
      case vx::kern::T_IQ2_XS:     FN<vx::kern::T_IQ2_XS>(__VA_ARGS__); break;    \
      case vx::kern::T_IQ2_S:      FN<vx::kern::T_IQ2_S>(__VA_ARGS__); break;     \
      case vx::kern::T_IQ3_XXS:    FN<vx::kern::T_IQ3_XXS>(__VA_ARGS__); break;   \
      case vx::kern::T_IQ3_S:      FN<vx::kern::T_IQ3_S>(__VA_ARGS__); break;     \
      case vx::kern::T_IQ4_NL:     FN<vx::kern::T_IQ4_NL>(__VA_ARGS__); break;    \
      case vx::kern::T_IQ4_XS:     FN<vx::kern::T_IQ4_XS>(__VA_ARGS__); break;    \
      case vx::kern::T_TQ1_0:      FN<vx::kern::T_TQ1_0>(__VA_ARGS__); break;     \
      case vx::kern::T_TQ2_0:      FN<vx::kern::T_TQ2_0>(__VA_ARGS__); break;     \
      case vx::kern::T_MXFP4:      FN<vx::kern::T_MXFP4>(__VA_ARGS__); break;     \
      case vx::kern::T_GGML_NVFP4: FN<vx::kern::T_GGML_NVFP4>(__VA_ARGS__); break;\
      case vx::kern::T_NVFP4:      FN<vx::kern::T_NVFP4>(__VA_ARGS__); break;     \
      case vx::kern::T_Q1_0:       FN<vx::kern::T_Q1_0>(__VA_ARGS__); break;      \
      case vx::kern::T_Q2_0:       FN<vx::kern::T_Q2_0>(__VA_ARGS__); break;      \
      case vx::kern::T_VTQ_T2:     FN<vx::kern::T_VTQ_T2>(__VA_ARGS__); break;    \
      case vx::kern::T_VTQ_T2P5:   FN<vx::kern::T_VTQ_T2P5>(__VA_ARGS__); break;  \
      case vx::kern::T_VTQ_T3:     FN<vx::kern::T_VTQ_T3>(__VA_ARGS__); break;    \
      case vx::kern::T_VTQ_T3P5:   FN<vx::kern::T_VTQ_T3P5>(__VA_ARGS__); break;  \
      case vx::kern::T_VTQ_T4:     FN<vx::kern::T_VTQ_T4>(__VA_ARGS__); break;    \
      case vx::kern::T_VTQ_T5:     FN<vx::kern::T_VTQ_T5>(__VA_ARGS__); break;    \
      default:                                                                    \
        fail("mistral5: unsupported GGML weight type {} ({})",                    \
             ggml_type_name(static_cast<uint32_t>(WTYPE)), static_cast<uint32_t>(WTYPE)); \
    }                                                                             \
  } while (0)

template <int T>
static void call_m5_gemv_ggml(const uint8_t* W, size_t rb, const float* X,
                              float* Y1, int ld_y1, float* Y2, int ld_y2, int split_m,
                              int R, int M, int K, int ld_x, bool add_to_y, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    fail("mistral5: K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const int gx = (M + 3) >> 2;
  m5_gemv_ggml_kernel<T><<<gx, 128, 0, s>>>(W, rb, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y);
}

template <int T>
static void call_m5_deq_ggml_f16(const uint8_t* W, size_t rb, int m0, int mb, int K,
                                 __half* dst, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    fail("mistral5: K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const int total_groups = mb * (K >> 5);
  m5_deq_ggml_to_f16_kernel<T><<<(total_groups + 127) >> 7, 128, 0, s>>>(W, rb, m0, mb, K, dst);
}

template <int T>
static void call_m5_std_moe_ggml_up(int ng_max, int K, int M, size_t rb,
                                    const uint64_t* ptrs, const int* starts,
                                    const int* cell_row, const float* x_f32, float* out,
                                    const int* d_counts, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    fail("mistral5: MoE Up K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((M + 3) >> 2), static_cast<unsigned>(ng_max));
  m5_std_moe_ggml_kernel<T, false, false><<<grid, 128, 0, s>>>(
      ptrs, starts, cell_row, nullptr, x_f32, out, ng_max, K, M, rb, d_counts);
}

template <int T>
static void call_m5_std_moe_ggml_down_atomic(int ng_max, int K, int M, size_t rb,
                                             const uint64_t* ptrs, const int* starts,
                                             const int* cell_row, const float* cell_w,
                                             const float* x_f32, float* out,
                                             const int* d_counts, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    fail("mistral5: MoE Down K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((M + 3) >> 2), static_cast<unsigned>(ng_max));
  m5_std_moe_ggml_kernel<T, true, true><<<grid, 128, 0, s>>>(
      ptrs, starts, cell_row, cell_w, x_f32, out, ng_max, K, M, rb, d_counts);
}

template <int T>
static void call_m5_std_moe_ggml_down_cells(int ng_max, int K, int M, size_t rb,
                                            const uint64_t* ptrs, const int* starts,
                                            const int* cell_row, const float* cell_w,
                                            const float* x_f32, float* out,
                                            const int* d_counts, cudaStream_t s) {
  if ((K % vx::kern::Fmt<T>::BE) != 0) {
    fail("mistral5: MoE Down K={} not divisible by GGML block size {} for type {}", K, vx::kern::Fmt<T>::BE, T);
  }
  const dim3 grid(static_cast<unsigned>((M + 3) >> 2), static_cast<unsigned>(ng_max));
  m5_std_moe_ggml_kernel<T, true, false><<<grid, 128, 0, s>>>(
      ptrs, starts, cell_row, cell_w, x_f32, out, ng_max, K, M, rb, d_counts);
}

// Grouped standard GGUF (Q8_0, MXFP4, BF16, F16, F32) routed-expert Up / Down kernel (8 warps/CTA, kGrpNc cells per weight pass).
// Supports optional per-expert ragged intermediate width (`exp_ff_opt` + `h_stride`) on all architectures (incl. Ampere sm_80).
template <int WTYPE, bool IsDown, bool AtomicOut, bool UseQ8Dp4a, int kGrpNc = 4>
__global__ void __launch_bounds__(256) m5_std_moe_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const float* __restrict__ x_f32, const M5Q8Act32* __restrict__ x_q8,
    float* __restrict__ out, int ng_max, int K, int M, const int* __restrict__ d_counts,
    const int* __restrict__ exp_ff_opt = nullptr, int h_stride = 0) {
  static_assert(WTYPE == 0 || WTYPE == 1 || WTYPE == 8 || WTYPE == 30 || WTYPE == 39,
                "m5_std_moe_kernel supports F32(0), F16(1), Q8_0(8), BF16(30), MXFP4(39)");
  static_assert(kGrpNc == 4 || (kGrpNc == 16 && UseQ8Dp4a), "16-cell groups are for the INT8 activation path only");

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const int eff_m = (!IsDown && exp_ff_opt) ? exp_ff_opt[g] : M;
  if (o >= eff_m) return;
  const int eff_k = (IsDown && exp_ff_opt) ? exp_ff_opt[g] : K;
  if (eff_k <= 0) return;
  const int x_stride_k = (IsDown && h_stride > 0) ? h_stride : K;
  const int out_stride = (!IsDown && h_stride > 0) ? h_stride : M;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  const uint8_t* base = reinterpret_cast<const uint8_t*>(ptrs[g]);

  for (int ec = c0; ec < c1; ec += kGrpNc) {
    const int nc = min(kGrpNc, c1 - ec);
    float acc[kGrpNc];
#pragma unroll
    for (int c = 0; c < kGrpNc; ++c) acc[c] = 0.0f;

    if constexpr (WTYPE == 8 || WTYPE == 39) {
      const int nb = eff_k >> 5;
      const int x_stride_nb = x_stride_k >> 5;
      constexpr int64_t kBlkB = (WTYPE == 8) ? 34 : 17;
      const uint8_t* wrow = base + static_cast<int64_t>(o) * static_cast<int64_t>(nb) * kBlkB;
      for (int b = lane; b < nb; b += 32) {
        float dw;
        int32_t qw[8];
        if constexpr (WTYPE == 8) {
          load_q8_0_block_cs(wrow + static_cast<int64_t>(b) * 34, dw, qw);
        } else {
          const bool tail_safe = (b + 1 < nb) || (o + 1 < eff_m);
          load_mxfp4_block_cs(wrow + static_cast<int64_t>(b) * 17, tail_safe, dw, qw);
        }
#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) {
          if (c < nc) {
            const int ar = IsDown ? (ec + c) : cell_row[ec + c];
            if constexpr (UseQ8Dp4a) {
              const M5Q8Act32* ax = x_q8 + static_cast<int64_t>(ar) * x_stride_nb + b;
              const float dx = __ldg(&ax->d);
              int32_t isum = 0;
#pragma unroll
              for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], __ldg(&ax->q[k]), isum);
              acc[c] = fmaf(dw * dx, static_cast<float>(isum), acc[c]);
            } else {
              const float* bx = x_f32 + static_cast<int64_t>(ar) * x_stride_k + b * 32;
              float sub = 0.0f;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const uint32_t w = static_cast<uint32_t>(qw[k]);
                const float4 xv = __ldg(reinterpret_cast<const float4*>(bx + k * 4));
                sub = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), xv.x, sub);
                sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), xv.y, sub);
                sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), xv.z, sub);
                sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), xv.w, sub);
              }
              acc[c] = fmaf(dw, sub, acc[c]);
            }
          }
        }
      }
    } else if constexpr (WTYPE == 0) {
      const int k4 = eff_k >> 2;
      const float4* w4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + static_cast<int64_t>(o) * eff_k);
      for (int i = lane; i < k4; i += 32) {
        const float4 wv = __ldg(w4 + i);
#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) {
          if (c < nc) {
            const int ar = IsDown ? (ec + c) : cell_row[ec + c];
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32 + static_cast<int64_t>(ar) * x_stride_k) + i);
            acc[c] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[c]))));
          }
        }
      }
    } else {
      const int k4 = eff_k >> 2;
      const uint2* w2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(base) + static_cast<int64_t>(o) * eff_k);
      for (int i = lane; i < k4; i += 32) {
        const uint2 raw = __ldg(w2 + i);
        float w0, w1, w2v, w3;
        if constexpr (WTYPE == 1) {
          w0 = m5_f16f(static_cast<uint16_t>(raw.x & 0xFFFFu));
          w1 = m5_f16f(static_cast<uint16_t>(raw.x >> 16));
          w2v = m5_f16f(static_cast<uint16_t>(raw.y & 0xFFFFu));
          w3 = m5_f16f(static_cast<uint16_t>(raw.y >> 16));
        } else {
          w0 = m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu));
          w1 = m5_bf16f(static_cast<uint16_t>(raw.x >> 16));
          w2v = m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu));
          w3 = m5_bf16f(static_cast<uint16_t>(raw.y >> 16));
        }
#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) {
          if (c < nc) {
            const int ar = IsDown ? (ec + c) : cell_row[ec + c];
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32 + static_cast<int64_t>(ar) * x_stride_k) + i);
            acc[c] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2v, xv.z, fmaf(w3, xv.w, acc[c]))));
          }
        }
      }
    }

#pragma unroll
    for (int c = 0; c < kGrpNc; ++c) {
      if (c < nc) acc[c] = m5_warp_sum(acc[c]);
    }

    if (lane == 0) {
#pragma unroll
      for (int c = 0; c < kGrpNc; ++c) {
        if (c < nc) {
          if constexpr (IsDown) {
            const float val = acc[c] * cell_w[ec + c];
            if constexpr (AtomicOut) {
              atomicAdd(out + static_cast<int64_t>(cell_row[ec + c]) * M + o, val);
            } else {
              out[static_cast<int64_t>(ec + c) * M + o] = val;
            }
          } else {
            out[static_cast<int64_t>(ec + c) * out_stride + o] = acc[c];
          }
        }
      }
    }
  }
}

// C7 candidate: MXFP4 routed-expert GEMM on INT8 tensor cores. One CTA = 64 output rows x up to 32 cells of one expert.
// Needs M % 64 == 0, K % 128 == 0 and 4-byte aligned experts; the caller keeps the dp4a kernel otherwise.
template <bool IsDown>
__global__ void __launch_bounds__(128) c7_moe_tc_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, const int* __restrict__ cell_row,
    const float* __restrict__ cell_w, const M5Q8Act32* __restrict__ x_q8, float* __restrict__ out, int ng, int K, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  __shared__ uint32_t sm_w[64][33];
  __shared__ float sm_ws[64][4];
  __shared__ int32_t sm_x[32][33];
  __shared__ float sm_xs[32][4];
  // ponytail: linear scan over the experts of this batch; pass a host-made table if ng grows past ~100
  int g = 0, grp = static_cast<int>(blockIdx.y);
  for (; g < ng; ++g) {
    const int n = (starts[g + 1] - starts[g] + 31) >> 5;
    if (grp < n) break;
    grp -= n;
  }
  if (g >= ng) return;
  const int ec0 = starts[g] + grp * 32;
  const int nc = min(32, starts[g + 1] - ec0);
  const int nb = K >> 5;
  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(ptrs[g]) + static_cast<int64_t>(m0) * nb * 17;
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int g_id = lane >> 2, t_id = lane & 3;
  const int r_lo = warp * 16 + g_id, r_hi = r_lo + 8;
  float acc[4][4] = {};

  for (int b0 = 0; b0 < nb; b0 += 4) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {   // 16 rows x 4 blocks per warp, 2 blocks per lane
      const int i = lane + 32 * j, r = warp * 16 + (i >> 2), bi = i & 3;
      const uintptr_t bp = reinterpret_cast<uintptr_t>(base + (static_cast<int64_t>(r) * nb + b0 + bi) * 17);
      const uint32_t* p = reinterpret_cast<const uint32_t*>(bp & ~uintptr_t(3));
      const int off = static_cast<int>(bp & 3);
      uint32_t w[5];
#pragma unroll
      for (int k = 0; k < 5; ++k) w[k] = __ldg(p + k);
      sm_ws[r][bi] = vx::quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>(w[0] >> (8 * off)));
      const int sh = 8 * ((off + 1) & 3);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t raw = off == 3 ? w[k + 1] : __funnelshift_r(w[k], w[k + 1], sh);
        sm_w[r][bi * 8 + k] = vx::quant::nvfp::e2m1_nibbles4_to_i8x4(raw & 0x0F0F0F0Fu);
        sm_w[r][bi * 8 + k + 4] = vx::quant::nvfp::e2m1_nibbles4_to_i8x4((raw >> 4) & 0x0F0F0F0Fu);
      }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {   // 8 cells x 4 blocks per warp
      const int c = warp * 8 + u;
      const M5Q8Act32* ax = nullptr;
      if (c < nc) ax = x_q8 + static_cast<int64_t>(IsDown ? (ec0 + c) : cell_row[ec0 + c]) * nb + b0;
      sm_x[c][lane] = ax ? __ldg(&ax[lane >> 3].q[lane & 7]) : 0;
      if (lane < 4) sm_xs[c][lane] = ax ? __ldg(&ax[lane].d) : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float s_lo = sm_ws[r_lo][s], s_hi = sm_ws[r_hi][s];
      const int k0 = 8 * s + t_id;
      const int32_t a0 = sm_w[r_lo][k0], a1 = sm_w[r_hi][k0], a2 = sm_w[r_lo][k0 + 4], a3 = sm_w[r_hi][k0 + 4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(d0, d1, d2, d3, a0, a1, a2, a3, sm_x[8 * nt + g_id][k0], sm_x[8 * nt + g_id][k0 + 4]);
        const float x0 = sm_xs[8 * nt + 2 * t_id][s], x1 = sm_xs[8 * nt + 2 * t_id + 1][s];
        acc[nt][0] = fmaf(static_cast<float>(d0), s_lo * x0, acc[nt][0]);
        acc[nt][1] = fmaf(static_cast<float>(d1), s_lo * x1, acc[nt][1]);
        acc[nt][2] = fmaf(static_cast<float>(d2), s_hi * x0, acc[nt][2]);
        acc[nt][3] = fmaf(static_cast<float>(d3), s_hi * x1, acc[nt][3]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = 8 * nt + 2 * t_id + (q & 1), o = m0 + ((q & 2) ? r_hi : r_lo);
      if (c >= nc) continue;
      if constexpr (IsDown) atomicAdd(out + static_cast<int64_t>(cell_row[ec0 + c]) * M + o, acc[nt][q] * cell_w[ec0 + c]);
      else out[static_cast<int64_t>(ec0 + c) * M + o] = acc[nt][q];
    }
  }
#else
  (void)ptrs; (void)starts; (void)cell_row; (void)cell_w; (void)x_q8; (void)out; (void)ng; (void)K; (void)M;
#endif
}

// Generic warp-vectorized Split-K GEMV for BF16, F16, and F32 (handles 1..4 rows + optional dual output + Hopper PDL!).
template <int TYPE, int R_BLK, int KS>
__global__ void __launch_bounds__(256) m5_gemv_float_kernel(
    const void* __restrict__ W, const float* M5_PDL_RESTRICT X,
    float* __restrict__ Y1, int ld_y1, float* __restrict__ Y2, int ld_y2, int split_m,
    int R, int M, int K, int ld_x, bool add_to_y) {
  static_assert(TYPE == 0 || TYPE == 1 || TYPE == 30,
                "m5_gemv_float_kernel supports only F32(0), F16(1), BF16(30)");
  constexpr int RG = 8 / KS;
  __shared__ float sm_part[KS > 1 ? RG * KS * R_BLK : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ks = warp & (KS - 1);
  const int rg = warp / KS;

  const int row_m = static_cast<int>(blockIdx.x) * RG + rg;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) {
    m5_pdl_launch_dependents();
    return;
  }
  m5_pdl_wait();
  const int nr = min(R_BLK, R - r0);
  if (row_m < M) {
    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    const int k4 = K >> 2;
    const int stride = 32 * KS;
    const int start = ks * 32 + lane;

    if constexpr (TYPE == 0) {  // F32
      const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(W) + static_cast<int64_t>(row_m) * K);
      for (int i = start; i < k4; i += stride) {
        const float4 wv = __ldg(w4 + i);
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x + (i << 2));
            acc[j] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[j]))));
          }
        }
      }
    } else if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0) {  // F16 (1) or BF16 (30) — 128-bit uint4 (8 elems/load)
      const int k8 = K >> 3;
      const uint4* w8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(W) + static_cast<int64_t>(row_m) * K);
      for (int i = start; i < k8; i += stride) {
        const uint4 raw = __ldg(w8 + i);
        float2 p0, p1, p2, p3;
        if constexpr (TYPE == 1) {
          p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
          p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
          p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
          p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        } else {
          p0 = make_float2(m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu)), m5_bf16f(static_cast<uint16_t>(raw.x >> 16)));
          p1 = make_float2(m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu)), m5_bf16f(static_cast<uint16_t>(raw.y >> 16)));
          p2 = make_float2(m5_bf16f(static_cast<uint16_t>(raw.z & 0xFFFFu)), m5_bf16f(static_cast<uint16_t>(raw.z >> 16)));
          p3 = make_float2(m5_bf16f(static_cast<uint16_t>(raw.w & 0xFFFFu)), m5_bf16f(static_cast<uint16_t>(raw.w >> 16)));
        }
        const int c4 = i << 1;
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const float4* xr4 = reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x);
            const float4 xa = xr4[c4];
            const float4 xb = xr4[c4 + 1];
            float dot = fmaf(p0.x, xa.x, fmaf(p0.y, xa.y, fmaf(p1.x, xa.z, p1.y * xa.w)));
            dot = fmaf(p2.x, xb.x, fmaf(p2.y, xb.y, fmaf(p3.x, xb.z, fmaf(p3.y, xb.w, dot))));
            acc[j] += dot;
          }
        }
      }
    } else {  // F16 (1) or BF16 (30) fallback when K % 8 != 0 or W not 16B aligned
      const uint2* w2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(W) + static_cast<int64_t>(row_m) * K);
      for (int i = start; i < k4; i += stride) {
        const uint2 raw = __ldg(w2 + i);
        float w0, w1, w2v, w3;
        if constexpr (TYPE == 1) {
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
          w0 = p0.x; w1 = p0.y; w2v = p1.x; w3 = p1.y;
        } else {
          w0 = m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu));
          w1 = m5_bf16f(static_cast<uint16_t>(raw.x >> 16));
          w2v = m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu));
          w3 = m5_bf16f(static_cast<uint16_t>(raw.y >> 16));
        }
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x + (i << 2));
            acc[j] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2v, xv.z, fmaf(w3, xv.w, acc[j]))));
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) acc[j] = m5_warp_sum(acc[j]);
    }
    if constexpr (KS == 1) {
      if (lane == 0) {
        const bool to_y2 = (Y2 != nullptr && row_m >= split_m);
        float* out_base = to_y2 ? Y2 : Y1;
        const int out_ld = to_y2 ? ld_y2 : ld_y1;
        const int out_col = to_y2 ? (row_m - split_m) : row_m;
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) {
          if (j < nr) {
            float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
            *dst = add_to_y ? (*dst + acc[j]) : acc[j];
          }
        }
      }
    } else {
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < R_BLK; ++j) sm_part[(rg * KS + ks) * R_BLK + j] = acc[j];
      }
    }
  }
  if constexpr (KS > 1) {
    __syncthreads();
    if (row_m < M && ks == 0 && lane == 0) {
      const bool to_y2 = (Y2 != nullptr && row_m >= split_m);
      float* out_base = to_y2 ? Y2 : Y1;
      const int out_ld = to_y2 ? ld_y2 : ld_y1;
      const int out_col = to_y2 ? (row_m - split_m) : row_m;
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float s = 0.0f;
#pragma unroll
          for (int k = 0; k < KS; ++k) s += sm_part[(rg * KS + k) * R_BLK + j];
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + s) : s;
        }
      }
    }
  }
  m5_pdl_launch_dependents();
}

// ---- Hopper Cycle 10 Coalesced-uint4 R=1 Fused MXFP4 MoE Decode Kernels + Multi-Token (R=2..32) Batch Kernels ----
// R=1 Up: 8 lanes/row (100% lane util for K=768 -> nb=24!), 32 rows/CTA -> 1 exact M5Q8Act32 block!
// Loads all 32 MXFP4 weight rows via 128-bit coalesced `ld.global.cs.v4.u32` into SMEM + branchless `shf.r.clamp.b32`!
__global__ void __launch_bounds__(256) k_hopper_m5_mxfp4_moe_up_relu2_q8_r1_sm90(
    const uint64_t* M5_PDL_RESTRICT ptrs, const int* M5_PDL_RESTRICT starts,
    const int* M5_PDL_RESTRICT cell_row, const M5Q8Act32* M5_PDL_RESTRICT x_q8,
    M5Q8Act32* __restrict__ h_q8_out, int ng_max, int K, int M, float clamp_c,
    const int* M5_PDL_RESTRICT d_counts) {
  constexpr int kMaxSmemX = 256;
  constexpr int kMaxTileU32 = 6532;  // 32 rows x 48 blks (D_lat=1536) x 17 B = 26,112 B + 16 B pad = 26,128 B
  __shared__ M5Q8Act32 sm_x[kMaxSmemX];
  __shared__ alignas(16) uint32_t sm_w[kMaxTileU32];
  __shared__ float sm_h[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int g = static_cast<int>(blockIdx.y);

  m5_pdl_wait();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (g >= ng) {
    m5_pdl_launch_dependents();
    return;
  }
  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) {
    m5_pdl_launch_dependents();
    return;
  }

  const int nb = K >> 5;
  const int row_bytes = nb * 17;
  const int o0 = static_cast<int>(blockIdx.x) * 32;
  const int rows_cta = min(32, M - o0);
  const int ar = cell_row[c0];
  const bool use_smem_x = (nb <= kMaxSmemX);
  if (use_smem_x) {
    const int total_u32 = nb * 9;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q8 + static_cast<int64_t>(ar) * nb);
    uint32_t* dst = reinterpret_cast<uint32_t*>(sm_x);
    for (int i = tid; i < total_u32; i += 256) dst[i] = src[i];
  }
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(ptrs[g]);
  const uint8_t* tile_ptr = wbase + static_cast<int64_t>(o0) * row_bytes;
  const int tile_bytes = rows_cta * row_bytes;
  const bool use_smem_w = (rows_cta > 0) && (nb <= 48) &&
                          ((reinterpret_cast<uintptr_t>(tile_ptr) & 15u) == 0u) &&
                          ((tile_bytes & 15u) == 0u) && (tile_bytes <= (kMaxTileU32 - 4) * 4);
  if (use_smem_w) {
    const int n_u4 = tile_bytes >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(tile_ptr);
    uint4* dst4 = reinterpret_cast<uint4*>(sm_w);
    for (int i = tid; i < n_u4; i += 256) dst4[i] = m5_ld_cs_u4(src4 + i);
  }
  if (use_smem_x || use_smem_w) __syncthreads();

  const int row_loc = tid >> 3;  // 0..31
  const int lane8 = tid & 7;     // 0..7
  const int o = o0 + row_loc;
  float acc = 0.0f;
  if (o < M) {
    const uint8_t* wrow = wbase + static_cast<int64_t>(o) * row_bytes;
    for (int b = lane8; b < nb; b += 8) {
      float dw;
      int32_t qw[8];
      if (use_smem_w) {
        m5_unpack_mxfp4_from_smem(sm_w, row_loc * row_bytes + b * 17, dw, qw);
      } else {
        const bool tail_safe = (b + 1 < nb) || (o + 1 < M);
        load_mxfp4_block_cs(wrow + static_cast<int64_t>(b) * 17, tail_safe, dw, qw);
      }
      const M5Q8Act32* ax = use_smem_x ? (sm_x + b) : (x_q8 + static_cast<int64_t>(ar) * nb + b);
      const float dx = ax->d;
      int32_t isum = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax->q[k], isum);
      acc = fmaf(dw * dx, static_cast<float>(isum), acc);
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  if (lane8 == 0) {
    sm_h[row_loc] = (o < M) ? vx::mistral5::fitq::clamped_relu2(acc, clamp_c) : 0.0f;
  }
  __syncthreads();

  // Warp 0 quantizes all 32 ReLU^2 outputs directly into 1 M5Q8Act32 block!
  if (tid < 32) {
    const float v = sm_h[tid];
    float mx = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    const bool valid = (mx > 0.0f && isfinite(mx));
    const float d = valid ? (mx * (1.0f / 127.0f)) : 0.0f;
    const float inv = valid ? (127.0f / mx) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    M5Q8Act32* out = h_q8_out + static_cast<int64_t>(c0) * (M >> 5) + static_cast<int>(blockIdx.x);
    if ((tid & 3) == 0) {
      out->q[tid >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (tid == 0) out->d = d;
  }
  m5_pdl_launch_dependents();
}

// R=1 Down: 8 rows/CTA (1 warp/row), SMEM-cached x_q8 + per-warp 128-bit coalesced `ld.global.cs.v4.u32` -> sm_w!
template <bool ATOMIC_OUT>
__global__ void __launch_bounds__(256) k_hopper_m5_mxfp4_moe_down_r1_sm90(
    const uint64_t* M5_PDL_RESTRICT ptrs, const int* M5_PDL_RESTRICT starts,
    const int* M5_PDL_RESTRICT cell_row, const float* M5_PDL_RESTRICT cell_w,
    const M5Q8Act32* M5_PDL_RESTRICT x_q8, float* __restrict__ out,
    int ng_max, int K, int M, const int* M5_PDL_RESTRICT d_counts) {
  constexpr int kMaxSmemX = 256;  // 256 * 36 B = 9.2 KiB (covers K <= 8192!)
  __shared__ M5Q8Act32 sm_x[kMaxSmemX];
  __shared__ alignas(16) uint32_t sm_w[8][140];  // 8 warps x 560 B = 4,480 B (16B-aligned!)

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = static_cast<int>(blockIdx.y);

  m5_pdl_wait();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (g >= ng) {
    m5_pdl_launch_dependents();
    return;
  }
  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) {
    m5_pdl_launch_dependents();
    return;
  }

  const int nb = K >> 5;
  const bool use_smem_x = (nb <= kMaxSmemX);
  if (use_smem_x) {
    const int total_u32 = nb * 9;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q8 + static_cast<int64_t>(c0) * nb);
    uint32_t* dst = reinterpret_cast<uint32_t*>(sm_x);
    for (int i = tid; i < total_u32; i += 256) dst[i] = src[i];
    __syncthreads();
  }

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (o < M) {
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ptrs[g]) +
                          static_cast<int64_t>(o) * static_cast<int64_t>(nb) * 17;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
      const int b_cnt = min(32, nb - b0);
      const uint8_t* cptr = wrow + static_cast<int64_t>(b0) * 17;
      const int cbytes = b_cnt * 17;
      const bool al16 = ((reinterpret_cast<uintptr_t>(cptr) & 15u) == 0u) && ((cbytes & 15u) == 0u);
      if (al16) {
        const int n_u4 = cbytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(cptr);
        uint4* d4 = reinterpret_cast<uint4*>(sm_w[warp]);
        for (int i = lane; i < n_u4; i += 32) d4[i] = m5_ld_cs_u4(s4 + i);
        __syncwarp();
      }
      if (lane < b_cnt) {
        const int b = b0 + lane;
        float dw;
        int32_t qw[8];
        if (al16) {
          m5_unpack_mxfp4_from_smem(sm_w[warp], lane * 17, dw, qw);
        } else {
          const bool tail_safe = (b + 1 < nb) || (o + 1 < M);
          load_mxfp4_block_cs(cptr + static_cast<int64_t>(lane) * 17, tail_safe, dw, qw);
        }
        const M5Q8Act32* ax = use_smem_x ? (sm_x + b) : (x_q8 + static_cast<int64_t>(c0) * nb + b);
        const float dx = ax->d;
        int32_t isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax->q[k], isum);
        acc = fmaf(dw * dx, static_cast<float>(isum), acc);
      }
    }
    acc = m5_warp_sum(acc);
    if (lane == 0) {
      const float val = acc * cell_w[c0];
      if constexpr (ATOMIC_OUT) {
        atomicAdd(out + static_cast<int64_t>(cell_row[c0]) * M + o, val);
      } else {
        out[static_cast<int64_t>(c0) * M + o] = val;
      }
    }
  }
  m5_pdl_launch_dependents();
}

// Hopper Cycle 10+ Multi-Token (R=1..32, C=16 Serve) Bucket-Grouped MXFP4 MoE Up Kernel (uniform & ragged exp_ff_opt!):
// - 32 rows/CTA (4x fewer CTAs than m5_std_moe_kernel), 8 lanes/row (100% lane util for D_lat=768 & D_lat=1536!)
// - Reads all 32 MXFP4 weight rows ONCE into SMEM via 128-bit `ld.global.cs.v4.u32` (nb<=48 covers D_lat=1536!)
// - SMEM-cached M5Q8Act32 (384 blks = 8 tokens x D_lat=1536) + fast nc==1 path + exact dp4a parity + Hopper PDL!
__global__ void __launch_bounds__(256) k_hopper_m5_mxfp4_moe_up_batch_sm90(
    const uint64_t* M5_PDL_RESTRICT ptrs, const int* M5_PDL_RESTRICT starts,
    const int* M5_PDL_RESTRICT cell_row, const M5Q8Act32* M5_PDL_RESTRICT x_q8,
    float* __restrict__ out, int out_stride, int ng_max, int K, int M,
    const int* M5_PDL_RESTRICT d_counts,
    const int* M5_PDL_RESTRICT exp_ff_opt = nullptr) {
  constexpr int kBatchC = 8;
  constexpr int kMaxSmemX = 384;    // 384 * 36 B = 13,824 B (covers 8 tokens x D_lat=1536, nb=48!)
  constexpr int kMaxTileU32 = 6532; // 32 rows x 48 blks x 17 B = 26,112 B + 16 B pad = 26,128 B (total SMEM 39.0 KiB < 48 KiB!)
  __shared__ M5Q8Act32 sm_x[kMaxSmemX];
  __shared__ alignas(16) uint32_t sm_w[kMaxTileU32];

  const int tid = static_cast<int>(threadIdx.x);
  const int g = static_cast<int>(blockIdx.y);

  m5_pdl_wait();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (g >= ng) {
    m5_pdl_launch_dependents();
    return;
  }
  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  const int eff_m = exp_ff_opt ? exp_ff_opt[g] : M;
  const int o0 = static_cast<int>(blockIdx.x) * 32;
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(ptrs[g]);
  if (c0 >= c1 || eff_m <= 0 || o0 >= eff_m || !wbase) {
    m5_pdl_launch_dependents();
    return;
  }

  const int nb = K >> 5;
  const int row_bytes = nb * 17;
  const int rows_cta = min(32, eff_m - o0);
  const uint8_t* tile_ptr = wbase + static_cast<int64_t>(o0) * row_bytes;
  const int tile_bytes = rows_cta * row_bytes;
  const bool use_smem_w = (nb <= 48) && ((reinterpret_cast<uintptr_t>(tile_ptr) & 15u) == 0u) &&
                          ((tile_bytes & 15u) == 0u) && (tile_bytes <= (kMaxTileU32 - 4) * 4);
  if (use_smem_w) {
    const int n_u4 = tile_bytes >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(tile_ptr);
    uint4* dst4 = reinterpret_cast<uint4*>(sm_w);
    for (int i = tid; i < n_u4; i += 256) dst4[i] = m5_ld_cs_u4(src4 + i);
  }

  const int row_loc = tid >> 3;  // 0..31
  const int lane8 = tid & 7;     // 0..7
  const int o = o0 + row_loc;

  for (int ec = c0; ec < c1; ec += kBatchC) {
    const int nc = min(kBatchC, c1 - ec);
    const int x_blks = nc * nb;
    const bool use_smem_x = (x_blks <= kMaxSmemX);
    if (use_smem_x) {
      const int n_u32 = nb * 9;
      for (int c = 0; c < nc; ++c) {
        const int ar = cell_row[ec + c];
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_q8 + static_cast<int64_t>(ar) * nb);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sm_x + c * nb);
        for (int i = tid; i < n_u32; i += 256) dst_u32[i] = src_u32[i];
      }
    }
    if (use_smem_x || (use_smem_w && ec == c0)) __syncthreads();

    if (nc == 1) {
      const int ar0 = use_smem_x ? 0 : cell_row[ec];
      float acc0 = 0.0f;
      if (o < eff_m) {
        const uint8_t* wrow = wbase + static_cast<int64_t>(o) * row_bytes;
        for (int b = lane8; b < nb; b += 8) {
          float dw;
          int32_t qw[8];
          if (use_smem_w) {
            m5_unpack_mxfp4_from_smem(sm_w, row_loc * row_bytes + b * 17, dw, qw);
          } else {
            const bool tail_safe = (b + 1 < nb) || (o + 1 < eff_m);
            load_mxfp4_block_cs(wrow + static_cast<int64_t>(b) * 17, tail_safe, dw, qw);
          }
          const M5Q8Act32* ax = use_smem_x ? (sm_x + b) : (x_q8 + static_cast<int64_t>(ar0) * nb + b);
          const float dx = ax->d;
          int32_t isum = 0;
#pragma unroll
          for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax->q[k], isum);
          acc0 = fmaf(dw * dx, static_cast<float>(isum), acc0);
        }
      }
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
      if (lane8 == 0 && o < eff_m) {
        out[static_cast<int64_t>(ec) * out_stride + o] = acc0;
      }
    } else {
      float acc[kBatchC];
#pragma unroll
      for (int c = 0; c < kBatchC; ++c) acc[c] = 0.0f;
      if (o < eff_m) {
        const uint8_t* wrow = wbase + static_cast<int64_t>(o) * row_bytes;
        for (int b = lane8; b < nb; b += 8) {
          float dw;
          int32_t qw[8];
          if (use_smem_w) {
            m5_unpack_mxfp4_from_smem(sm_w, row_loc * row_bytes + b * 17, dw, qw);
          } else {
            const bool tail_safe = (b + 1 < nb) || (o + 1 < eff_m);
            load_mxfp4_block_cs(wrow + static_cast<int64_t>(b) * 17, tail_safe, dw, qw);
          }
#pragma unroll
          for (int c = 0; c < kBatchC; ++c) {
            if (c < nc) {
              const M5Q8Act32* ax =
                  use_smem_x ? (sm_x + c * nb + b) : (x_q8 + static_cast<int64_t>(cell_row[ec + c]) * nb + b);
              const float dx = ax->d;
              int32_t isum = 0;
#pragma unroll
              for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax->q[k], isum);
              acc[c] = fmaf(dw * dx, static_cast<float>(isum), acc[c]);
            }
          }
        }
      }
#pragma unroll
      for (int c = 0; c < kBatchC; ++c) {
        if (c < nc) {
          acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 4);
          acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 2);
          acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 1);
          if (lane8 == 0 && o < eff_m) {
            out[static_cast<int64_t>(ec + c) * out_stride + o] = acc[c];
          }
        }
      }
    }
    if (use_smem_x && (ec + kBatchC < c1)) __syncthreads();
  }
  m5_pdl_launch_dependents();
}

// Hopper Cycle 10+ Multi-Token (R=1..32, C=16 Serve) Bucket-Grouped MXFP4 MoE Down Kernel (uniform & ragged exp_ff_opt!):
// - 8 rows/CTA (1 warp/row), per-warp 128-bit coalesced `ld.global.cs.v4.u32` -> sm_w (zero CTA barriers in K-loop!)
// - Up to 8 cells/weight pass + SMEM-cached x_q8 (including strided `x_stride_nb != nb` pack!) + fast nc==1 path + Hopper PDL!
template <bool ATOMIC_OUT>
__global__ void __launch_bounds__(256) k_hopper_m5_mxfp4_moe_down_batch_sm90(
    const uint64_t* M5_PDL_RESTRICT ptrs, const int* M5_PDL_RESTRICT starts,
    const int* M5_PDL_RESTRICT cell_row, const float* M5_PDL_RESTRICT cell_w,
    const M5Q8Act32* M5_PDL_RESTRICT x_q8, int x_stride_k, float* __restrict__ out,
    int ng_max, int K, int M, const int* M5_PDL_RESTRICT d_counts,
    const int* M5_PDL_RESTRICT exp_ff_opt = nullptr) {
  constexpr int kBatchC = 8;
  constexpr int kMaxSmemX = 512;  // 512 * 36 B = 18,432 B
  __shared__ M5Q8Act32 sm_x[kMaxSmemX];
  __shared__ alignas(16) uint32_t sm_w[8][144];  // 8 warps x 576 B = 4,608 B (16B-aligned, covers align_off<=15 + 32*17!)

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = static_cast<int>(blockIdx.y);

  m5_pdl_wait();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (g >= ng) {
    m5_pdl_launch_dependents();
    return;
  }
  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (c0 >= c1) {
    m5_pdl_launch_dependents();
    return;
  }

  const int eff_k = exp_ff_opt ? exp_ff_opt[g] : K;
  if (eff_k <= 0) {
    if constexpr (!ATOMIC_OUT) {
      if (lane == 0 && o < M) {
        for (int ec = c0; ec < c1; ++ec) {
          out[static_cast<int64_t>(ec) * M + o] = 0.0f;
        }
      }
    }
    m5_pdl_launch_dependents();
    return;
  }
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(ptrs[g]);
  if (!wbase || (eff_k & 31) != 0) {
    m5_pdl_launch_dependents();
    return;
  }

  const int nb = eff_k >> 5;
  const int x_stride_nb = x_stride_k >> 5;
  const uint8_t* wrow = (o < M) ? (wbase + static_cast<int64_t>(o) * static_cast<int64_t>(nb) * 17) : nullptr;

  for (int ec = c0; ec < c1; ec += kBatchC) {
    const int nc = min(kBatchC, c1 - ec);
    const int x_blks = nc * nb;
    const bool use_smem_x = (x_blks <= kMaxSmemX);
    if (use_smem_x) {
      if (x_stride_nb == nb) {
        const int n_u32 = x_blks * 9;
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_q8 + static_cast<int64_t>(ec) * x_stride_nb);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sm_x);
        for (int i = tid; i < n_u32; i += 256) dst_u32[i] = src_u32[i];
      } else {
        const int row_u32 = nb * 9;
        for (int c = 0; c < nc; ++c) {
          const uint32_t* src_u32 =
              reinterpret_cast<const uint32_t*>(x_q8 + static_cast<int64_t>(ec + c) * x_stride_nb);
          uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sm_x + c * nb);
          for (int i = tid; i < row_u32; i += 256) dst_u32[i] = src_u32[i];
        }
      }
      __syncthreads();
    }

    if (o < M) {
      if (nc == 1) {
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 32) {
          const int b_cnt = min(32, nb - b0);
          const uint8_t* cptr = wrow + static_cast<int64_t>(b0) * 17;
          const int cbytes = b_cnt * 17;
          const uintptr_t base16 = reinterpret_cast<uintptr_t>(cptr) & ~uintptr_t(15);
          const int align_off = static_cast<int>(reinterpret_cast<uintptr_t>(cptr) - base16);
          const bool al16 = ((reinterpret_cast<uintptr_t>(wbase) & 15u) == 0u) &&
                            ((o + 1 < M) || (b0 + b_cnt < nb) || (((align_off + cbytes) & 15) == 0));
          if (al16) {
            const int n_u4 = (align_off + cbytes + 15) >> 4;
            const uint4* s4 = reinterpret_cast<const uint4*>(base16);
            uint4* d4 = reinterpret_cast<uint4*>(sm_w[warp]);
            for (int i = lane; i < n_u4; i += 32) d4[i] = m5_ld_cs_u4(s4 + i);
            __syncwarp();
          }
          if (lane < b_cnt) {
            const int b = b0 + lane;
            float dw;
            int32_t qw[8];
            if (al16) {
              m5_unpack_mxfp4_from_smem(sm_w[warp], align_off + lane * 17, dw, qw);
            } else {
              const bool tail_safe = (b + 1 < nb) || (o + 1 < M);
              load_mxfp4_block_cs(cptr + static_cast<int64_t>(lane) * 17, tail_safe, dw, qw);
            }
            if (use_smem_x) {
              const M5Q8Act32& ax = sm_x[b];
              int32_t isum = 0;
#pragma unroll
              for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax.q[k], isum);
              acc0 = fmaf(dw * ax.d, static_cast<float>(isum), acc0);
            } else {
              const M5Q8Act32* ax = x_q8 + static_cast<int64_t>(ec) * x_stride_nb + b;
              int32_t isum = 0;
#pragma unroll
              for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax->q[k], isum);
              acc0 = fmaf(dw * ax->d, static_cast<float>(isum), acc0);
            }
          }
        }
        acc0 = m5_warp_sum(acc0);
        if (lane == 0) {
          const float val = acc0 * cell_w[ec];
          if constexpr (ATOMIC_OUT) {
            atomicAdd(out + static_cast<int64_t>(cell_row[ec]) * M + o, val);
          } else {
            out[static_cast<int64_t>(ec) * M + o] = val;
          }
        }
      } else {
        float acc[kBatchC];
#pragma unroll
        for (int c = 0; c < kBatchC; ++c) acc[c] = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 32) {
          const int b_cnt = min(32, nb - b0);
          const uint8_t* cptr = wrow + static_cast<int64_t>(b0) * 17;
          const int cbytes = b_cnt * 17;
          const uintptr_t base16 = reinterpret_cast<uintptr_t>(cptr) & ~uintptr_t(15);
          const int align_off = static_cast<int>(reinterpret_cast<uintptr_t>(cptr) - base16);
          const bool al16 = ((reinterpret_cast<uintptr_t>(wbase) & 15u) == 0u) &&
                            ((o + 1 < M) || (b0 + b_cnt < nb) || (((align_off + cbytes) & 15) == 0));
          if (al16) {
            const int n_u4 = (align_off + cbytes + 15) >> 4;
            const uint4* s4 = reinterpret_cast<const uint4*>(base16);
            uint4* d4 = reinterpret_cast<uint4*>(sm_w[warp]);
            for (int i = lane; i < n_u4; i += 32) d4[i] = m5_ld_cs_u4(s4 + i);
            __syncwarp();
          }
          if (lane < b_cnt) {
            const int b = b0 + lane;
            float dw;
            int32_t qw[8];
            if (al16) {
              m5_unpack_mxfp4_from_smem(sm_w[warp], align_off + lane * 17, dw, qw);
            } else {
              const bool tail_safe = (b + 1 < nb) || (o + 1 < M);
              load_mxfp4_block_cs(cptr + static_cast<int64_t>(lane) * 17, tail_safe, dw, qw);
            }
            if (use_smem_x) {
#pragma unroll
              for (int c = 0; c < kBatchC; ++c) {
                if (c < nc) {
                  const M5Q8Act32& ax = sm_x[c * nb + b];
                  int32_t isum = 0;
#pragma unroll
                  for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax.q[k], isum);
                  acc[c] = fmaf(dw * ax.d, static_cast<float>(isum), acc[c]);
                }
              }
            } else {
              const M5Q8Act32* xbase = x_q8 + static_cast<int64_t>(ec) * x_stride_nb + b;
#pragma unroll
              for (int c = 0; c < kBatchC; ++c) {
                if (c < nc) {
                  const M5Q8Act32* ax = xbase + static_cast<int64_t>(c) * x_stride_nb;
                  int32_t isum = 0;
#pragma unroll
                  for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], ax->q[k], isum);
                  acc[c] = fmaf(dw * ax->d, static_cast<float>(isum), acc[c]);
                }
              }
            }
          }
        }
#pragma unroll
        for (int c = 0; c < kBatchC; ++c) {
          if (c < nc) {
            acc[c] = m5_warp_sum(acc[c]);
            if (lane == 0) {
              const float val = acc[c] * cell_w[ec + c];
              if constexpr (ATOMIC_OUT) {
                atomicAdd(out + static_cast<int64_t>(cell_row[ec + c]) * M + o, val);
              } else {
                out[static_cast<int64_t>(ec + c) * M + o] = val;
              }
            }
          }
        }
      }
    }
    if (use_smem_x && (ec + kBatchC < c1)) __syncthreads();
  }
  m5_pdl_launch_dependents();
}

// ---- Native Ampere sm_80+ Direct Q8_0 x Dynamic INT8 Tensor Core GEMM (mma.m16n8k32.s32.s8.s8.s32) ----
// Eliminates Q8_0->FP16 weight materialization & HBM temp traffic and doubles TC throughput for dense prefill (R >= 16)!
__device__ __forceinline__ int32_t m5_q8_pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

__global__ void __launch_bounds__(256, 4) m5_q8_imma_quant_x_kernel(
    const float* __restrict__ raw_x, int64_t raw_ldx, int n_tok, int K,
    int32_t* __restrict__ x_qs, float* __restrict__ x_sc) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb32 = K >> 5;
  const int64_t total_b = static_cast<int64_t>(n_tok) * static_cast<int64_t>(nb32);
  const int64_t bi = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (bi >= total_b) return;
  const int r = static_cast<int>(bi / nb32);
  const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);

  const float v = __ldg(raw_x + static_cast<int64_t>(r) * raw_ldx + b * 32 + lane);
  float mx = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const float sc = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int q = max(-127, min(127, __float2int_rn(v * inv_s)));

  const int q1 = __shfl_down_sync(0xFFFFFFFFu, q, 1);
  const int q2 = __shfl_down_sync(0xFFFFFFFFu, q, 2);
  const int q3 = __shfl_down_sync(0xFFFFFFFFu, q, 3);
  if ((lane & 3) == 0) {
    x_qs[static_cast<int64_t>(r) * (K >> 2) + b * 8 + (lane >> 2)] = m5_q8_pack_s8x4(q, q1, q2, q3);
  }
  if (lane == 0) {
    x_sc[bi] = sc;
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void stage_m5_q8_row_4blks_async(
    const uint8_t* src, int nbytes, int wi, uint32_t* dst, uint8_t* odd_out) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (wi == 0) {
    *odd_out = static_cast<uint8_t>(lead != 0);
    if (lead != 0) {
      dst[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
    }
    if ((total & 2) != 0) {
      dst[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
    }
  }
  for (int i = first_full + wi; i < nw_full; i += 16) {
    vx::gpu::cp_async_ca_4B(dst + i, s4 + i);
  }
}

__device__ __forceinline__ float m5_smem_q8_blk_d(const uint32_t* sm_row, int byte_off) {
  const int bw = byte_off >> 2;
  const bool bodd = (byte_off & 2) != 0;
  const uint32_t w0 = sm_row[bw];
  return vx::kern::f16f(static_cast<uint16_t>(bodd ? (w0 >> 16) : (w0 & 0xFFFFu)));
}

__device__ __forceinline__ int32_t m5_smem_q8_blk_qs(const uint32_t* sm_row, int byte_off, int word_i) {
  const int q_off = byte_off + 2 + (word_i << 2);
  const int bw = q_off >> 2;
  const bool qodd = (q_off & 2) != 0;
  if (!qodd) return static_cast<int32_t>(sm_row[bw]);
  return static_cast<int32_t>(__byte_perm(sm_row[bw], sm_row[bw + 1], 0x5432u));
}
#endif

template <bool AddToY, int N_TILE = 32>
__global__ void __launch_bounds__(128, 3) m5_gemm_q8_0_imma_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const int32_t* __restrict__ x_qs, const float* __restrict__ x_sc,
    int M, int N, int K, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  static_assert(N_TILE == 16 || N_TILE == 32, "N_TILE must be 16 or 32");
  constexpr int NT = N_TILE / 8;
  constexpr int U_PER_WARP = N_TILE / 4;
  constexpr int W_STRIDE = 37;
  __shared__ uint32_t sm_w[2][4][16][W_STRIDE];
  __shared__ uint8_t sm_odd[2][4][16];
  __shared__ int32_t sm_x_qs[2][N_TILE][33];
  __shared__ float sm_x_sc[2][N_TILE][4];

  const int m_tile = static_cast<int>(blockIdx.x) * 64;
  const int n_tile = static_cast<int>(blockIdx.y) * N_TILE;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(N_TILE, N - n_tile);
  const int nb32 = K >> 5;
  const int k4_stride = K >> 2;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int sub_r = lane >> 4;
  const int wi = lane & 15;
  const int row_base = m_tile + warp * 16;

  auto stage_chunk = [&](int b0, int stg) {
    const int rem = min(4, nb32 - b0);
    const int nbytes = rem * 34;
#pragma unroll
    for (int pr = 0; pr < 8; ++pr) {
      const int r_loc = pr * 2 + sub_r;
      const int row = row_base + r_loc;
      const int rc = (row < M) ? row : (M - 1);
      const uint8_t* src = w + static_cast<int64_t>(rc) * row_bytes + static_cast<int64_t>(b0) * 34;
      stage_m5_q8_row_4blks_async(src, nbytes, wi, sm_w[stg][warp][r_loc], &sm_odd[stg][warp][r_loc]);
    }
#pragma unroll
    for (int u = 0; u < U_PER_WARP; ++u) {
      const int r = warp * U_PER_WARP + u;
      if (r < ntok) {
        const int tok = n_tile + r;
        if (lane < rem * 8) {
          vx::gpu::cp_async_ca_4B(&sm_x_qs[stg][r][lane], &x_qs[static_cast<int64_t>(tok) * k4_stride + b0 * 8 + lane]);
        } else {
          sm_x_qs[stg][r][lane] = 0;
        }
        if (lane < 4) {
          sm_x_sc[stg][r][lane] = (lane < rem) ? __ldg(&x_sc[static_cast<int64_t>(tok) * nb32 + b0 + lane]) : 0.0f;
        }
      } else {
        sm_x_qs[stg][r][lane] = 0;
        if (lane < 4) sm_x_sc[stg][r][lane] = 0.0f;
      }
    }
    vx::gpu::cp_async_commit();
  };

  stage_chunk(0, 0);

  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  for (int b0 = 0, stg_i = 0; b0 < nb32; b0 += 4, ++stg_i) {
    const int cur = stg_i & 1;
    const int rem = min(4, nb32 - b0);
    if (b0 + 4 < nb32) {
      stage_chunk(b0 + 4, cur ^ 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const uint32_t* sm_r_lo = sm_w[cur][warp][g_id];
    const uint32_t* sm_r_hi = sm_w[cur][warp][g_id + 8];
    const int lead_lo = sm_odd[cur][warp][g_id] ? 2 : 0;
    const int lead_hi = sm_odd[cur][warp][g_id + 8] ? 2 : 0;

    for (int s32 = 0; s32 < rem; ++s32) {
      const int off_lo = lead_lo + s32 * 34;
      const int off_hi = lead_hi + s32 * 34;
      const float sc_lo = m5_smem_q8_blk_d(sm_r_lo, off_lo);
      const float sc_hi = m5_smem_q8_blk_d(sm_r_hi, off_hi);
      const int32_t a0 = m5_smem_q8_blk_qs(sm_r_lo, off_lo, t_id);
      const int32_t a1 = m5_smem_q8_blk_qs(sm_r_hi, off_hi, t_id);
      const int32_t a2 = m5_smem_q8_blk_qs(sm_r_lo, off_lo, t_id + 4);
      const int32_t a3 = m5_smem_q8_blk_qs(sm_r_hi, off_hi, t_id + 4);
      const int k0 = 8 * s32 + t_id;
      const int k1 = k0 + 4;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int col_g = 8 * nt + g_id;
        const int32_t b0_v = sm_x_qs[cur][col_g][k0];
        const int32_t b1_v = sm_x_qs[cur][col_g][k1];
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0_v, b1_v);
        const int c0 = 8 * nt + 2 * t_id;
        const int c1 = c0 + 1;
        const float as0 = sm_x_sc[cur][c0][s32];
        const float as1 = sm_x_sc[cur][c1][s32];
        acc[nt][0] = __fmaf_rn(static_cast<float>(d0), sc_lo * as0, acc[nt][0]);
        acc[nt][1] = __fmaf_rn(static_cast<float>(d1), sc_lo * as1, acc[nt][1]);
        acc[nt][2] = __fmaf_rn(static_cast<float>(d2), sc_hi * as0, acc[nt][2]);
        acc[nt][3] = __fmaf_rn(static_cast<float>(d3), sc_hi * as1, acc[nt][3]);
      }
    }
    __syncthreads();
  }

  const int r_lo = row_base + g_id;
  const int r_hi = r_lo + 8;
  auto store_out = [&](int r_out, int c_loc, float v) {
    float* dst = y + static_cast<int64_t>(n_tile + c_loc) * ldy + r_out;
    if constexpr (AddToY) *dst += v;
    else *dst = v;
  };
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int c0 = 8 * nt + 2 * t_id;
    const int c1 = c0 + 1;
    if (r_lo < M) {
      if (c0 < ntok) store_out(r_lo, c0, acc[nt][0]);
      if (c1 < ntok) store_out(r_lo, c1, acc[nt][1]);
    }
    if (r_hi < M) {
      if (c0 < ntok) store_out(r_hi, c0, acc[nt][2]);
      if (c1 < ntok) store_out(r_hi, c1, acc[nt][3]);
    }
  }
#else
  (void)w; (void)row_bytes; (void)x_qs; (void)x_sc; (void)M; (void)N; (void)K; (void)y; (void)ldy;
#endif
}

// Convert X [R, K] (stride ld_x) -> contiguous __half [R, K] for cuBLAS Tensor Core prefill.
__global__ void __launch_bounds__(256) m5_x_f32_to_f16_kernel(
    const float* __restrict__ X, int R, int K, int ld_x, __half* __restrict__ dst) {
  const int k4 = K >> 2;
  const size_t total = static_cast<size_t>(R) * k4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / k4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * k4);
    const float4 v = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r) * ld_x) + c4);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                    *reinterpret_cast<const uint32_t*>(&h1));
  }
}

// Convert X [R, K] (stride ld_x) -> contiguous __nv_bfloat16 [R, K] for native Ampere BF16 cuBLAS prefill.
__global__ void __launch_bounds__(256) m5_x_f32_to_bf16_kernel(
    const float* __restrict__ X, int R, int K, int ld_x, __nv_bfloat16* __restrict__ dst) {
  const int k4 = K >> 2;
  const size_t total = static_cast<size_t>(R) * k4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / k4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * k4);
    const float4 v = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r) * ld_x) + c4);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                                    *reinterpret_cast<const uint32_t*>(&b1));
  }
}

// Dequantize a tile of M_tile rows of Q8_0 weights into contiguous FP16 [M_tile, K].
// Coalesced 128-bit `m5_ld_cs_u4` -> per-warp SMEM (32 blocks = 1,088 B = 68 uint4) + 128-bit `uint4` STG.128!
__global__ void __launch_bounds__(256) m5_deq_q8_0_to_f16_kernel(
    const uint8_t* __restrict__ W, int m0, int mb, int K, __half* __restrict__ dst) {
  __shared__ alignas(16) uint32_t sm_w[8][272];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(mb) * nb;
  const int64_t step = static_cast<int64_t>(gridDim.x) * 256;
  const int64_t w_base = static_cast<int64_t>(m0) * nb;
  for (int64_t bid0 = (static_cast<int64_t>(blockIdx.x) * 8 + warp) * 32; bid0 < total_blks; bid0 += step) {
    const int64_t bid = bid0 + lane;
    const uint8_t* chunk_ptr = W + (w_base + bid0) * 34;
    const bool fast32 = (bid0 + 32 <= total_blks) && ((reinterpret_cast<uintptr_t>(chunk_ptr) & 15u) == 0u);
    if (fast32) {
      const uint4* src4 = reinterpret_cast<const uint4*>(chunk_ptr);
      uint4* dst4 = reinterpret_cast<uint4*>(sm_w[warp]);
      dst4[lane] = m5_ld_cs_u4(src4 + lane);
      dst4[lane + 32] = m5_ld_cs_u4(src4 + lane + 32);
      if (lane < 4) dst4[lane + 64] = m5_ld_cs_u4(src4 + lane + 64);
      __syncwarp();
    }
    if (bid < total_blks) {
      float dw;
      int32_t qw[8];
      if (fast32) {
        m5_unpack_q8_0_from_smem(sm_w[warp], lane, dw, qw);
      } else {
        load_q8_0_block(W + (w_base + bid) * 34, dw, qw);
      }
      uint4* out4 = reinterpret_cast<uint4*>(dst + bid * 32);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t wa = static_cast<uint32_t>(qw[2 * k + 0]);
        const uint32_t wb = static_cast<uint32_t>(qw[2 * k + 1]);
        const __half2 h0 = __floats2half2_rn(
            dw * static_cast<float>(static_cast<int8_t>(wa & 0xFFu)),
            dw * static_cast<float>(static_cast<int8_t>((wa >> 8) & 0xFFu)));
        const __half2 h1 = __floats2half2_rn(
            dw * static_cast<float>(static_cast<int8_t>((wa >> 16) & 0xFFu)),
            dw * static_cast<float>(static_cast<int8_t>((wa >> 24) & 0xFFu)));
        const __half2 h2 = __floats2half2_rn(
            dw * static_cast<float>(static_cast<int8_t>(wb & 0xFFu)),
            dw * static_cast<float>(static_cast<int8_t>((wb >> 8) & 0xFFu)));
        const __half2 h3 = __floats2half2_rn(
            dw * static_cast<float>(static_cast<int8_t>((wb >> 16) & 0xFFu)),
            dw * static_cast<float>(static_cast<int8_t>((wb >> 24) & 0xFFu)));
        out4[k] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                             *reinterpret_cast<const uint32_t*>(&h1),
                             *reinterpret_cast<const uint32_t*>(&h2),
                             *reinterpret_cast<const uint32_t*>(&h3));
      }
    }
  }
}

template <int TYPE>
__global__ void __launch_bounds__(256) m5_deq_float_to_f16_kernel(
    const void* __restrict__ W, int m0, int mb, int K, __half* __restrict__ dst) {
  static_assert(TYPE == 0 || TYPE == 1 || TYPE == 30,
                "m5_deq_float_to_f16_kernel supports only F32(0), F16(1), BF16(30)");
  const int64_t n4 = (static_cast<int64_t>(mb) * K) >> 2;
  const int64_t off_elems = static_cast<int64_t>(m0) * K;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if constexpr (TYPE == 1) {  // F16 copy
      reinterpret_cast<uint2*>(dst)[idx] =
          __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(W) + off_elems) + idx);
    } else if constexpr (TYPE == 30) {  // BF16 -> F16
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(W) + off_elems) + idx);
      const __half2 h0 = __floats2half2_rn(m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu)),
                                           m5_bf16f(static_cast<uint16_t>(raw.x >> 16)));
      const __half2 h1 = __floats2half2_rn(m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu)),
                                           m5_bf16f(static_cast<uint16_t>(raw.y >> 16)));
      reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                      *reinterpret_cast<const uint32_t*>(&h1));
    } else {  // F32 -> F16
      const float4 v = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(W) + off_elems) + idx);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                      *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
}

// ---- Wide Residual & Norm kernels ----
__global__ void __launch_bounds__(256) m5_init_streams_kernel(
    const float* __restrict__ emb, float* __restrict__ streams, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int D4 = D >> 2;
  if (r >= R || d4 >= D4) return;
  const float4 v = __ldg(reinterpret_cast<const float4*>(emb + static_cast<int64_t>(r) * D) + d4);
  float4* st4 = reinterpret_cast<float4*>(streams + static_cast<int64_t>(r) * 3 * D);
  st4[d4] = v;
  st4[D4 + d4] = v;
  st4[2 * D4 + d4] = v;
}

__global__ void __launch_bounds__(256) m5_wide_res_read_rmsnorm_kernel(
    const float* __restrict__ streams, float r0, float r1, float r2,
    const float* __restrict__ nw, float eps, float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  const float* s1 = s0 + D;
  const float* s2 = s1 + D;
  float* y = out + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    // Single-pass 128-bit float4 vectorized read (3072 / 4 = 768 = 3 x 256 -> ZERO 2nd pass over streams!)
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    return;
  }
  if (D == 5632) {
    // Single-pass 128-bit float4 vectorized read for Flash-422B (5632 / 4 = 1408 = 5*256 + 128 -> ZERO 2nd pass!)
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[6];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int idx = tid + k * 256;
      if (k < 5 || idx < 1408) {
        const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
        vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
        vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
        vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
        vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
        ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
      }
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int idx = tid + k * 256;
      if (k < 5 || idx < 1408) {
        const float4 w = __ldg(nw4 + idx);
        y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      }
    }
    return;
  }
  if ((D & 3) == 0 && D <= 8192 &&
      ((reinterpret_cast<uintptr_t>(s0) | reinterpret_cast<uintptr_t>(nw) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0u) {
    const int D4 = D >> 2;
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
        vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
        vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
        vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
        vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
        ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
      }
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        const float4 w = __ldg(nw4 + idx);
        y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      }
    }
    return;
  }

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = r0 * s0[i] + r1 * s1[i] + r2 * s2[i];
    ss = fmaf(v, v, ss);
  }
  ss = m5_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float v = r0 * s0[i] + r1 * s1[i] + r2 * s2[i];
    y[i] = v * inv * nw[i];
  }
}

__global__ void __launch_bounds__(256) m5_wide_res_dual_read_rmsnorm_kernel(
    const float* __restrict__ streams,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_a, float* __restrict__ out_b, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  const float* s1 = s0 + D;
  const float* s2 = s1 + D;
  float* ya = out_a + static_cast<int64_t>(r) * D;
  float* yb = out_b + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[3], vb[3];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 3072.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
    }
    return;
  }
  if (D == 5632) {
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[6], vb[6];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int idx = tid + k * 256;
      if (k < 5 || idx < 1408) {
        const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
        va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
        va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
        va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
        va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
        vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
        vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
        vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
        vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
        ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
        ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
      }
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 5632.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int idx = tid + k * 256;
      if (k < 5 || idx < 1408) {
        const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
        ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
        yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
      }
    }
    return;
  }
  if ((D & 3) == 0 && D <= 8192 &&
      ((reinterpret_cast<uintptr_t>(s0) | reinterpret_cast<uintptr_t>(nwa) | reinterpret_cast<uintptr_t>(nwb) |
        reinterpret_cast<uintptr_t>(ya) | reinterpret_cast<uintptr_t>(yb)) & 15u) == 0u) {
    const int D4 = D >> 2;
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[8], vb[8];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
        va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
        va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
        va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
        va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
        vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
        vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
        vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
        vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
        ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
        ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
      }
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
    const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
        ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
        yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
      }
    }
    return;
  }

  float ssa = 0.0f, ssb = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v0 = s0[i], v1 = s1[i], v2 = s2[i];
    const float va = r0a * v0 + r1a * v1 + r2a * v2;
    const float vb = r0b * v0 + r1b * v1 + r2b * v2;
    ssa = fmaf(va, va, ssa);
    ssb = fmaf(vb, vb, ssb);
  }
  ssa = m5_block_sum(ssa, sma);
  ssb = m5_block_sum(ssb, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float v0 = s0[i], v1 = s1[i], v2 = s2[i];
    ya[i] = (r0a * v0 + r1a * v1 + r2a * v2) * inva * nwa[i];
    yb[i] = (r0b * v0 + r1b * v1 + r2b * v2) * invb * nwb[i];
  }
}

__global__ void __launch_bounds__(256) m5_wide_res_write_kernel(
    float* __restrict__ streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* __restrict__ u1, const float* __restrict__ u2, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int D4 = D >> 2;
  if (r >= R || d4 >= D4) return;
  const int64_t off4 = static_cast<int64_t>(r) * D4 + d4;
  float4 u = __ldg(reinterpret_cast<const float4*>(u1) + off4);
  if (u2) {
    const float4 v2 = __ldg(reinterpret_cast<const float4*>(u2) + off4);
    u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
  }
  float4* st4 = reinterpret_cast<float4*>(streams + static_cast<int64_t>(r) * 3 * D);
  float4 s0 = st4[d4], s1 = st4[D4 + d4], s2 = st4[2 * D4 + d4];
  st4[d4]          = make_float4(fmaf(ret0, s0.x, wr0 * u.x), fmaf(ret0, s0.y, wr0 * u.y),
                                 fmaf(ret0, s0.z, wr0 * u.z), fmaf(ret0, s0.w, wr0 * u.w));
  st4[D4 + d4]     = make_float4(fmaf(ret1, s1.x, wr1 * u.x), fmaf(ret1, s1.y, wr1 * u.y),
                                 fmaf(ret1, s1.z, wr1 * u.z), fmaf(ret1, s1.w, wr1 * u.w));
  st4[2 * D4 + d4] = make_float4(fmaf(ret2, s2.x, wr2 * u.x), fmaf(ret2, s2.y, wr2 * u.y),
                                 fmaf(ret2, s2.z, wr2 * u.z), fmaf(ret2, s2.w, wr2 * u.w));
}

// Bit-exact fused WideResWrite(u1 [+ u2]) + next WideResRead_RMSNorm (eliminates 1 launch + 3*R*D streams read!).
__global__ void __launch_bounds__(256) m5_wide_res_write_read_rmsnorm_kernel(
    float* __restrict__ streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* __restrict__ u1, const float* __restrict__ u2,
    float r0, float r1, float r2, const float* __restrict__ nw,
    float eps, float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  float* s1 = s0 + D;
  float* s2 = s1 + D;
  const float* u1r = u1 + static_cast<int64_t>(r) * D;
  const float* u2r = u2 ? (u2 + static_cast<int64_t>(r) * D) : nullptr;
  float* y = out + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    return;
  }
  if (D == 5632) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[6];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int idx = tid + k * 256;
      if (k < 5 || idx < 1408) {
        float4 u = __ldg(u14 + idx);
        if (u24) {
          const float4 v2 = __ldg(u24 + idx);
          u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
        }
        const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
        const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                     fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
        const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                     fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
        const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                     fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
        s04[idx] = a;
        s14[idx] = b;
        s24[idx] = c;
        vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
        vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
        vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
        vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
        ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
      }
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int idx = tid + k * 256;
      if (k < 5 || idx < 1408) {
        const float4 w = __ldg(nw4 + idx);
        y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      }
    }
    return;
  }
  if ((D & 3) == 0 && D <= 8192 &&
      ((reinterpret_cast<uintptr_t>(s0) | reinterpret_cast<uintptr_t>(u1r) | reinterpret_cast<uintptr_t>(u2r) |
        reinterpret_cast<uintptr_t>(nw) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0u) {
    const int D4 = D >> 2;
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        float4 u = __ldg(u14 + idx);
        if (u24) {
          const float4 v2 = __ldg(u24 + idx);
          u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
        }
        const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
        const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                     fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
        const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                     fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
        const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                     fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
        s04[idx] = a;
        s14[idx] = b;
        s24[idx] = c;
        vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
        vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
        vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
        vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
        ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
      }
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        const float4 w = __ldg(nw4 + idx);
        y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      }
    }
    return;
  }

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float u = u1r[i] + (u2r ? u2r[i] : 0.0f);
    const float a = fmaf(ret0, s0[i], wr0 * u);
    const float b = fmaf(ret1, s1[i], wr1 * u);
    const float c = fmaf(ret2, s2[i], wr2 * u);
    s0[i] = a; s1[i] = b; s2[i] = c;
    const float v = r0 * a + r1 * b + r2 * c;
    ss = fmaf(v, v, ss);
  }
  ss = m5_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float v = r0 * s0[i] + r1 * s1[i] + r2 * s2[i];
    y[i] = v * inv * nw[i];
  }
}

// Bit-exact fused WideResWrite(u1 [+ u2]) + next WideResDualRead_RMSNorm (MoE layer -> next MoE layer!).
__global__ void __launch_bounds__(256) m5_wide_res_write_dual_read_rmsnorm_kernel(
    float* __restrict__ streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* __restrict__ u1, const float* __restrict__ u2,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_a, float* __restrict__ out_b, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  float* s1 = s0 + D;
  float* s2 = s1 + D;
  const float* u1r = u1 + static_cast<int64_t>(r) * D;
  const float* u2r = u2 ? (u2 + static_cast<int64_t>(r) * D) : nullptr;
  float* ya = out_a + static_cast<int64_t>(r) * D;
  float* yb = out_b + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[3], vb[3];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 3072.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
    }
    return;
  }
  if (D == 5632) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[6], vb[6];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int idx = tid + k * 256;
      if (k < 5 || idx < 1408) {
        float4 u = __ldg(u14 + idx);
        if (u24) {
          const float4 v2 = __ldg(u24 + idx);
          u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
        }
        const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
        const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                     fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
        const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                     fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
        const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                     fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
        s04[idx] = a;
        s14[idx] = b;
        s24[idx] = c;
        va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
        va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
        va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
        va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
        vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
        vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
        vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
        vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
        ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
        ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
      }
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 5632.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 5632.0f) + eps);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int idx = tid + k * 256;
      if (k < 5 || idx < 1408) {
        const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
        ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
        yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
      }
    }
    return;
  }
  if ((D & 3) == 0 && D <= 8192 &&
      ((reinterpret_cast<uintptr_t>(s0) | reinterpret_cast<uintptr_t>(u1r) | reinterpret_cast<uintptr_t>(u2r) |
        reinterpret_cast<uintptr_t>(nwa) | reinterpret_cast<uintptr_t>(nwb) |
        reinterpret_cast<uintptr_t>(ya) | reinterpret_cast<uintptr_t>(yb)) & 15u) == 0u) {
    const int D4 = D >> 2;
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[8], vb[8];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        float4 u = __ldg(u14 + idx);
        if (u24) {
          const float4 v2 = __ldg(u24 + idx);
          u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
        }
        const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
        const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                     fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
        const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                     fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
        const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                     fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
        s04[idx] = a;
        s14[idx] = b;
        s24[idx] = c;
        va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
        va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
        va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
        va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
        vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
        vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
        vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
        vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
        ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
        ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
      }
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
    const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
        ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
        yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
      }
    }
    return;
  }

  float ssa = 0.0f, ssb = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float u = u1r[i] + (u2r ? u2r[i] : 0.0f);
    const float a = fmaf(ret0, s0[i], wr0 * u);
    const float b = fmaf(ret1, s1[i], wr1 * u);
    const float c = fmaf(ret2, s2[i], wr2 * u);
    s0[i] = a; s1[i] = b; s2[i] = c;
    const float va = r0a * a + r1a * b + r2a * c;
    const float vb = r0b * a + r1b * b + r2b * c;
    ssa = fmaf(va, va, ssa);
    ssb = fmaf(vb, vb, ssb);
  }
  ssa = m5_block_sum(ssa, sma);
  ssb = m5_block_sum(ssb, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float a = s0[i], b = s1[i], c = s2[i];
    ya[i] = (r0a * a + r1a * b + r2a * c) * inva * nwa[i];
    yb[i] = (r0b * a + r1b * b + r2b * c) * invb * nwb[i];
  }
}

__global__ void __launch_bounds__(256) m5_rmsnorm_kernel(
    const float* __restrict__ x, const float* __restrict__ nw, float eps,
    float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* xr = x + static_cast<int64_t>(r) * D;
  float* yr = out + static_cast<int64_t>(r) * D;
  if ((D & 3) == 0 && D <= 8192 &&
      ((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(nw) | reinterpret_cast<uintptr_t>(yr)) & 15u) == 0u) {
    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(yr);
    if (D == 768) {
      float4 v = (tid < 192) ? __ldg(x4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
      ss = m5_block_sum(ss, sm);
      if (tid < 192) {
        const float inv = rsqrtf(ss * (1.0f / 768.0f) + eps);
        const float4 w = __ldg(w4 + tid);
        y4[tid] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
      }
      return;
    }
    if (D == 1536) {
      float4 v0 = __ldg(x4 + tid);
      float4 v1 = (tid < 128) ? __ldg(x4 + tid + 256) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
      ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
      ss = m5_block_sum(ss, sm);
      const float inv = rsqrtf(ss * (1.0f / 1536.0f) + eps);
      const float4 w0 = __ldg(w4 + tid);
      y4[tid] = make_float4(v0.x * inv * w0.x, v0.y * inv * w0.y, v0.z * inv * w0.z, v0.w * inv * w0.w);
      if (tid < 128) {
        const float4 w1 = __ldg(w4 + tid + 256);
        y4[tid + 256] = make_float4(v1.x * inv * w1.x, v1.y * inv * w1.y, v1.z * inv * w1.z, v1.w * inv * w1.w);
      }
      return;
    }
    if (D == 3072) {
      float4 vc[3];
      float ss = 0.0f;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        vc[k] = __ldg(x4 + tid + k * 256);
        ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
      }
      ss = m5_block_sum(ss, sm);
      const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 256;
        const float4 w = __ldg(w4 + idx);
        y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      }
      return;
    }
    float4 vc[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        vc[k] = __ldg(x4 + idx);
        ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
      }
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = tid + k * 256;
      if (idx < D4) {
        const float4 w = __ldg(w4 + idx);
        y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      }
    }
    return;
  }
  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  ss = m5_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    yr[i] = xr[i] * inv * nw[i];
  }
}

// ---- Hopper Cycle 10 Fused Q8_1 Activation Output + 1-Barrier D==3072 Specialized + PDL Variants ----
__global__ void __launch_bounds__(256) m5_wide_res_read_rmsnorm_q8_kernel(
    const float* M5_PDL_RESTRICT streams, float r0, float r1, float r2,
    const float* __restrict__ nw, float eps, float* __restrict__ out,
    M5Q8Act32* __restrict__ out_q8, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int sub8 = tid & 7;
  const int nb = D >> 5;
  const int D4 = D >> 2;

  m5_pdl_wait();

  const float4* s04 = reinterpret_cast<const float4*>(streams + static_cast<int64_t>(r) * 3 * D);
  const float4* s14 = s04 + D4;
  const float4* s24 = s14 + D4;
  const float4* nw4 = reinterpret_cast<const float4*>(nw);
  float4* y4 = reinterpret_cast<float4*>(out + static_cast<int64_t>(r) * D);
  M5Q8Act32* q8r = out_q8 ? (out_q8 + static_cast<int64_t>(r) * nb) : nullptr;

  if (D == 3072) {
    float4 vc[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 a = s04[idx], b = s14[idx], c = s24[idx];
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    ss = m5_block_sum_1bar(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      const float4 ov = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      y4[idx] = ov;
      if (q8r) m5_emit_q8_block_from_f4(ov, q8r + (idx >> 3), sub8);
    }
    m5_pdl_launch_dependents();
    return;
  }

  float4 vc[8];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + k * 256;
    if (idx < D4) {
      const float4 a = s04[idx], b = s14[idx], c = s24[idx];
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
  }
  ss = m5_block_sum_1bar(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + k * 256;
    if (idx < D4) {
      const float4 w = __ldg(nw4 + idx);
      const float4 ov = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      y4[idx] = ov;
      if (q8r) m5_emit_q8_block_from_f4(ov, q8r + (idx >> 3), sub8);
    }
  }
  m5_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) m5_wide_res_write_read_rmsnorm_q8_kernel(
    float* M5_PDL_RESTRICT streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* M5_PDL_RESTRICT u1, const float* M5_PDL_RESTRICT u2,
    float r0, float r1, float r2, const float* __restrict__ nw,
    float eps, float* __restrict__ out, M5Q8Act32* __restrict__ out_q8, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int sub8 = tid & 7;
  const int nb = D >> 5;
  const int D4 = D >> 2;

  m5_pdl_wait();

  float4* s04 = reinterpret_cast<float4*>(streams + static_cast<int64_t>(r) * 3 * D);
  float4* s14 = s04 + D4;
  float4* s24 = s14 + D4;
  const float4* u14 = reinterpret_cast<const float4*>(u1 + static_cast<int64_t>(r) * D);
  const float4* u24 = u2 ? reinterpret_cast<const float4*>(u2 + static_cast<int64_t>(r) * D) : nullptr;
  const float4* nw4 = reinterpret_cast<const float4*>(nw);
  float4* y4 = reinterpret_cast<float4*>(out + static_cast<int64_t>(r) * D);
  M5Q8Act32* q8r = out_q8 ? (out_q8 + static_cast<int64_t>(r) * nb) : nullptr;

  if (D == 3072) {
    float4 vc[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      float4 u = u14[idx];
      if (u24) {
        const float4 v2 = u24[idx];
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    ss = m5_block_sum_1bar(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      const float4 ov = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      y4[idx] = ov;
      if (q8r) m5_emit_q8_block_from_f4(ov, q8r + (idx >> 3), sub8);
    }
    m5_pdl_launch_dependents();
    return;
  }

  float4 vc[8];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + k * 256;
    if (idx < D4) {
      float4 u = u14[idx];
      if (u24) {
        const float4 v2 = u24[idx];
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
  }
  ss = m5_block_sum_1bar(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + k * 256;
    if (idx < D4) {
      const float4 w = __ldg(nw4 + idx);
      const float4 ov = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      y4[idx] = ov;
      if (q8r) m5_emit_q8_block_from_f4(ov, q8r + (idx >> 3), sub8);
    }
  }
  m5_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) m5_wide_res_write_dual_read_rmsnorm_q8_kernel(
    float* M5_PDL_RESTRICT streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* M5_PDL_RESTRICT u1, const float* M5_PDL_RESTRICT u2,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_a, float* __restrict__ out_b,
    M5Q8Act32* __restrict__ out_q8_a, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int sub8 = tid & 7;
  const int nb = D >> 5;
  const int D4 = D >> 2;

  m5_pdl_wait();

  float4* s04 = reinterpret_cast<float4*>(streams + static_cast<int64_t>(r) * 3 * D);
  float4* s14 = s04 + D4;
  float4* s24 = s14 + D4;
  const float4* u14 = reinterpret_cast<const float4*>(u1 + static_cast<int64_t>(r) * D);
  const float4* u24 = u2 ? reinterpret_cast<const float4*>(u2 + static_cast<int64_t>(r) * D) : nullptr;
  const float4* wa4 = reinterpret_cast<const float4*>(nwa);
  const float4* wb4 = reinterpret_cast<const float4*>(nwb);
  float4* ya4 = reinterpret_cast<float4*>(out_a + static_cast<int64_t>(r) * D);
  float4* yb4 = reinterpret_cast<float4*>(out_b + static_cast<int64_t>(r) * D);
  M5Q8Act32* q8a = out_q8_a ? (out_q8_a + static_cast<int64_t>(r) * nb) : nullptr;

  if (D == 3072) {
    float4 va[3], vb[3];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      float4 u = u14[idx];
      if (u24) {
        const float4 v2 = u24[idx];
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    m5_block_sum2_1bar(ssa, ssb, sma, smb);
    const float inva = rsqrtf(ssa * (1.0f / 3072.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      const float4 ova = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      const float4 ovb = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
      ya4[idx] = ova;
      yb4[idx] = ovb;
      if (q8a) m5_emit_q8_block_from_f4(ova, q8a + (idx >> 3), sub8);
    }
    m5_pdl_launch_dependents();
    return;
  }

  float4 va[8], vb[8];
  float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + k * 256;
    if (idx < D4) {
      float4 u = u14[idx];
      if (u24) {
        const float4 v2 = u24[idx];
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
  }
  m5_block_sum2_1bar(ssa, ssb, sma, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + k * 256;
    if (idx < D4) {
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      const float4 ova = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      const float4 ovb = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
      ya4[idx] = ova;
      yb4[idx] = ovb;
      if (q8a) m5_emit_q8_block_from_f4(ova, q8a + (idx >> 3), sub8);
    }
  }
  m5_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) m5_rmsnorm_q8_kernel(
    const float* M5_PDL_RESTRICT x, const float* __restrict__ nw, float eps,
    float* __restrict__ out, M5Q8Act32* __restrict__ out_q8, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int sub8 = tid & 7;
  const int nb = D >> 5;
  const int D4 = D >> 2;

  m5_pdl_wait();

  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(r) * D);
  const float4* w4 = reinterpret_cast<const float4*>(nw);
  float4* y4 = reinterpret_cast<float4*>(out + static_cast<int64_t>(r) * D);
  M5Q8Act32* q8r = out_q8 ? (out_q8 + static_cast<int64_t>(r) * nb) : nullptr;

  if (D == 768) {
    float4 v = (tid < 192) ? x4[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    ss = m5_block_sum_1bar(ss, sm);
    if (tid < 192) {
      const float inv = rsqrtf(ss * (1.0f / 768.0f) + eps);
      const float4 w = __ldg(w4 + tid);
      const float4 ov = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
      y4[tid] = ov;
      if (q8r) m5_emit_q8_block_from_f4(ov, q8r + (tid >> 3), sub8);
    }
    m5_pdl_launch_dependents();
    return;
  }

  float4 vc[8];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + k * 256;
    if (idx < D4) {
      vc[k] = x4[idx];
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
  }
  ss = m5_block_sum_1bar(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = tid + k * 256;
    if (idx < D4) {
      const float4 w = __ldg(w4 + idx);
      const float4 ov = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
      y4[idx] = ov;
      if (q8r) m5_emit_q8_block_from_f4(ov, q8r + (idx >> 3), sub8);
    }
  }
  m5_pdl_launch_dependents();
}

// Fused clamped_relu2 + Q8_1 quantize (for n % 32 == 0, 8 consecutive lanes emit 1 M5Q8Act32 block!).
__global__ void __launch_bounds__(256) m5_clamped_relu2_q8_kernel(
    float* M5_PDL_RESTRICT x, M5Q8Act32* __restrict__ out_q8, int64_t n, float c) {
  const int64_t n4 = n >> 2;
  float4* x4 = reinterpret_cast<float4*>(x);
  m5_pdl_wait();
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    const float4 v = x4[i];
    const float4 ov = make_float4(vx::mistral5::fitq::clamped_relu2(v.x, c),
                                  vx::mistral5::fitq::clamped_relu2(v.y, c),
                                  vx::mistral5::fitq::clamped_relu2(v.z, c),
                                  vx::mistral5::fitq::clamped_relu2(v.w, c));
    x4[i] = ov;
    if (out_q8) m5_emit_q8_block_from_f4(ov, out_q8 + (i >> 3), static_cast<int>(i & 7));
  }
  m5_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) m5_rmsnorm_concat2_kernel(
    const float* __restrict__ a, const float* __restrict__ nwa,
    const float* __restrict__ b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_2d, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* ar = a + static_cast<int64_t>(r) * D;
  const float* br = b + static_cast<int64_t>(r) * D;
  float* yr = out_2d + static_cast<int64_t>(r) * (2 * D);
  if ((D == 3072 || D == 5632) &&
      ((reinterpret_cast<uintptr_t>(ar) | reinterpret_cast<uintptr_t>(br) |
        reinterpret_cast<uintptr_t>(nwa) | reinterpret_cast<uintptr_t>(nwb) |
        reinterpret_cast<uintptr_t>(yr)) & 15u) == 0u) {
    const int D4 = D >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(ar);
    const float4* b4 = reinterpret_cast<const float4*>(br);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* y4 = reinterpret_cast<float4*>(yr);
    if (D == 3072) {
      float4 va[3], vb[3];
      float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 256;
        va[k] = __ldg(a4 + idx);
        vb[k] = __ldg(b4 + idx);
        ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
        ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
      }
      ssa = m5_block_sum(ssa, sma);
      ssb = m5_block_sum(ssb, smb);
      const float inva = rsqrtf(ssa * (1.0f / 3072.0f) + eps);
      const float invb = rsqrtf(ssb * (1.0f / 3072.0f) + eps);
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 256;
        const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
        y4[idx]      = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
        y4[D4 + idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
      }
      return;
    }
    // Flash-422B D == 5632 (5632 / 4 = 1408 = 5 x 256 + 128).
    // Process `a` then `b` sequentially to halve register pressure (~38 regs, 0 B spill, 6 CTAs/SM, single DRAM pass each!).
    {
      float4 v[6];
      float ss = 0.0f;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        v[k] = __ldg(a4 + tid + k * 256);
        ss = fmaf(v[k].x, v[k].x, fmaf(v[k].y, v[k].y, fmaf(v[k].z, v[k].z, fmaf(v[k].w, v[k].w, ss))));
      }
      if (tid < 128) {
        v[5] = __ldg(a4 + tid + 1280);
        ss = fmaf(v[5].x, v[5].x, fmaf(v[5].y, v[5].y, fmaf(v[5].z, v[5].z, fmaf(v[5].w, v[5].w, ss))));
      }
      ss = m5_block_sum(ss, sma);
      const float inv = rsqrtf(ss * (1.0f / 5632.0f) + eps);
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int idx = tid + k * 256;
        const float4 w = __ldg(wa4 + idx);
        y4[idx] = make_float4(v[k].x * inv * w.x, v[k].y * inv * w.y, v[k].z * inv * w.z, v[k].w * inv * w.w);
      }
      if (tid < 128) {
        const int idx = tid + 1280;
        const float4 w = __ldg(wa4 + idx);
        y4[idx] = make_float4(v[5].x * inv * w.x, v[5].y * inv * w.y, v[5].z * inv * w.z, v[5].w * inv * w.w);
      }
    }
    {
      float4 v[6];
      float ss = 0.0f;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        v[k] = __ldg(b4 + tid + k * 256);
        ss = fmaf(v[k].x, v[k].x, fmaf(v[k].y, v[k].y, fmaf(v[k].z, v[k].z, fmaf(v[k].w, v[k].w, ss))));
      }
      if (tid < 128) {
        v[5] = __ldg(b4 + tid + 1280);
        ss = fmaf(v[5].x, v[5].x, fmaf(v[5].y, v[5].y, fmaf(v[5].z, v[5].z, fmaf(v[5].w, v[5].w, ss))));
      }
      ss = m5_block_sum(ss, smb);
      const float inv = rsqrtf(ss * (1.0f / 5632.0f) + eps);
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int idx = tid + k * 256;
        const float4 w = __ldg(wb4 + idx);
        y4[D4 + idx] = make_float4(v[k].x * inv * w.x, v[k].y * inv * w.y, v[k].z * inv * w.z, v[k].w * inv * w.w);
      }
      if (tid < 128) {
        const int idx = tid + 1280;
        const float4 w = __ldg(wb4 + idx);
        y4[D4 + idx] = make_float4(v[5].x * inv * w.x, v[5].y * inv * w.y, v[5].z * inv * w.z, v[5].w * inv * w.w);
      }
    }
    return;
  }
  float ssa = 0.0f, ssb = 0.0f;
  for (int i = tid; i < D; i += static_cast<int>(blockDim.x)) {
    ssa = fmaf(ar[i], ar[i], ssa);
    ssb = fmaf(br[i], br[i], ssb);
  }
  ssa = m5_block_sum(ssa, sma);
  ssb = m5_block_sum(ssb, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += static_cast<int>(blockDim.x)) {
    yr[i]     = ar[i] * inva * nwa[i];
    yr[D + i] = br[i] * invb * nwb[i];
  }
}

__global__ void __launch_bounds__(256) m5_layernorm_kernel(
    const float* M5_PDL_RESTRICT x, const float* __restrict__ w, const float* __restrict__ b,
    float eps, float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  m5_pdl_wait();
  const float* xr = x + static_cast<int64_t>(r) * D;
  float sum = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) sum += xr[i];
  const float mean = m5_block_sum(sum, sm) / static_cast<float>(D);
  float var = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    const float d = xr[i] - mean;
    var = fmaf(d, d, var);
  }
  const float inv = rsqrtf(m5_block_sum(var, sm) / static_cast<float>(D) + eps);
  float* yr = out + static_cast<int64_t>(r) * D;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    const float wi = w ? w[i] : 1.0f;
    const float bi = b ? b[i] : 0.0f;
    yr[i] = (xr[i] - mean) * inv * wi + bi;
  }
  m5_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) m5_clamped_relu2_kernel(float* M5_PDL_RESTRICT x, int64_t n, float c) {
  const int64_t n4 = n >> 2;
  float4* x4 = reinterpret_cast<float4*>(x);
  m5_pdl_wait();
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    const float4 v = x4[i];
    x4[i] = make_float4(vx::mistral5::fitq::clamped_relu2(v.x, c),
                        vx::mistral5::fitq::clamped_relu2(v.y, c),
                        vx::mistral5::fitq::clamped_relu2(v.z, c),
                        vx::mistral5::fitq::clamped_relu2(v.w, c));
  }
  for (int64_t i = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    x[i] = vx::mistral5::fitq::clamped_relu2(x[i], c);
  }
  m5_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) m5_clamped_relu2_counted_kernel(
    float* __restrict__ h, int n_cells_max, int K, float c, const int* __restrict__ d_counts) {
  const int n_cells = d_counts ? d_counts[1] : n_cells_max;
  const int64_t n = static_cast<int64_t>(n_cells) * static_cast<int64_t>(K);
  const int64_t n4 = n >> 2;
  float4* x4 = reinterpret_cast<float4*>(h);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n4; i += stride) {
    const float4 v = x4[i];
    x4[i] = make_float4(vx::mistral5::fitq::clamped_relu2(v.x, c),
                        vx::mistral5::fitq::clamped_relu2(v.y, c),
                        vx::mistral5::fitq::clamped_relu2(v.z, c),
                        vx::mistral5::fitq::clamped_relu2(v.w, c));
  }
}

__global__ void __launch_bounds__(256) m5_add2_kernel(
    float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ c_opt, int64_t n) {
  const int64_t n4 = n >> 2;
  float4* d4 = reinterpret_cast<float4*>(dst);
  const float4* a4 = reinterpret_cast<const float4*>(a);
  const float4* b4 = reinterpret_cast<const float4*>(b);
  const float4* c4 = reinterpret_cast<const float4*>(c_opt);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    const float4 va = __ldg(a4 + i);
    const float4 vb = __ldg(b4 + i);
    if (c4) {
      const float4 vc = __ldg(c4 + i);
      d4[i] = make_float4(va.x + vb.x + vc.x, va.y + vb.y + vc.y, va.z + vb.z + vc.z, va.w + vb.w + vc.w);
    } else {
      d4[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
  }
  for (int64_t i = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    dst[i] = a[i] + b[i] + (c_opt ? c_opt[i] : 0.0f);
  }
}

__device__ __forceinline__ float m5_ld_f32_cv(const float* p) {
  float v;
  asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float4 m5_ld_f4_cv(const float4* p) {
  uint4 u;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
               : "l"(p)
               : "memory");
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

template <bool SRC_COHERENT>
__global__ void __launch_bounds__(256) m5_add_inplace_kernel(
    float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
    const int64_t n4 = n >> 2;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4;
         i += static_cast<int64_t>(gridDim.x) * 256) {
      const float4 vd = d4[i];
      const float4 vs = SRC_COHERENT ? m5_ld_f4_cv(s4 + i) : __ldg(s4 + i);
      d4[i] = make_float4(vd.x + vs.x, vd.y + vs.y, vd.z + vs.z, vd.w + vs.w);
    }
    for (int64_t i = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * 256) {
      dst[i] += SRC_COHERENT ? m5_ld_f32_cv(src + i) : __ldg(src + i);
    }
  } else {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * 256) {
      dst[i] += SRC_COHERENT ? m5_ld_f32_cv(src + i) : __ldg(src + i);
    }
  }
}

// ---- GDP Conv1d + SiLU Kernels ----
__global__ void __launch_bounds__(256) m5_gdp_conv_decode_kernel(
    const float* M5_PDL_RESTRICT qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_pool, const int32_t* __restrict__ slot_ids,
    int n_gdp, int gdp_l, int R, int conv_C, float* __restrict__ qkv_out) {
  const int r = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= R || c >= conv_C) return;
  m5_pdl_wait();
  const int slot = slot_ids[r];
  float* hist = conv_pool + (static_cast<int64_t>(slot) * n_gdp + gdp_l) * 3 * conv_C;
  const float x = qkv_in[static_cast<int64_t>(r) * conv_C + c];
  const float h0 = hist[c], h1 = hist[conv_C + c], h2 = hist[2 * conv_C + c];
  const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
  const float s = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
  qkv_out[static_cast<int64_t>(r) * conv_C + c] = m5_silu(s);
  hist[c] = h1;
  hist[conv_C + c] = h2;
  hist[2 * conv_C + c] = x;
  m5_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) m5_gdp_conv_verify_kernel(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_pool, float* __restrict__ qkv_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, int conv_C, float* __restrict__ qkv_out) {
  const int ci = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (ci >= n_chains || c >= conv_C) return;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const float* hist = conv_pool + (static_cast<int64_t>(slot) * n_gdp + gdp_l) * 3 * conv_C;
  float h0 = hist[c], h1 = hist[conv_C + c], h2 = hist[2 * conv_C + c];
  const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
  for (int t = 0; t < len; ++t) {
    const float x = qkv_in[static_cast<int64_t>(off + t) * conv_C + c];
    const float s = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    qkv_out[static_cast<int64_t>(off + t) * conv_C + c] = m5_silu(s);
    h0 = h1;
    h1 = h2;
    h2 = x;
    qkv_ver_pool[((static_cast<int64_t>(ci) * max_chain_len + t) * n_gdp + gdp_l) * conv_C + c] = x;
  }
}

__global__ void __launch_bounds__(256) m5_gdp_conv_commit_kernel(
    float* __restrict__ conv_pool, const float* __restrict__ qkv_ver_pool,
    int slot, int ci, int n_acc, int max_chain_len, int n_gdp, int conv_C) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int gdp_l = static_cast<int>(blockIdx.y);
  if (c >= conv_C || gdp_l >= n_gdp || n_acc <= 0) return;
  float* hist = conv_pool + (static_cast<int64_t>(slot) * n_gdp + gdp_l) * 3 * conv_C;
  auto qv = [&](int t) -> float {
    return qkv_ver_pool[((static_cast<int64_t>(ci) * max_chain_len + t) * n_gdp + gdp_l) * conv_C + c];
  };
  float nh0, nh1, nh2;
  if (n_acc >= 3) {
    nh0 = qv(n_acc - 3);
    nh1 = qv(n_acc - 2);
    nh2 = qv(n_acc - 1);
  } else if (n_acc == 2) {
    nh0 = hist[2 * conv_C + c];
    nh1 = qv(0);
    nh2 = qv(1);
  } else {
    nh0 = hist[conv_C + c];
    nh1 = hist[2 * conv_C + c];
    nh2 = qv(0);
  }
  hist[c] = nh0;
  hist[conv_C + c] = nh1;
  hist[2 * conv_C + c] = nh2;
}

// Time-parallel GDP conv1d+SiLU prefill (dim3((conv_C+255)/256, (T+7)/8) = 2176 CTAs vs 17 CTAs -> 15x faster!).
__global__ void __launch_bounds__(256) m5_gdp_conv_prefill_par_kernel(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_slot, int T, int conv_C, float* __restrict__ qkv_out) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 8;
  if (c >= conv_C || t0 >= T) return;
  const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
  auto get_in = [&](int t) -> float {
    if (t < 0) return __ldg(conv_state_slot + (3 + t) * conv_C + c);
    return __ldg(qkv_in + static_cast<int64_t>(t) * conv_C + c);
  };
  float h0 = get_in(t0 - 3);
  float h1 = get_in(t0 - 2);
  float h2 = get_in(t0 - 1);
  const int t_end = min(T, t0 + 8);
  for (int t = t0; t < t_end; ++t) {
    const float x = __ldg(qkv_in + static_cast<int64_t>(t) * conv_C + c);
    // Match m5_gdp_conv_decode_kernel / m5_gdp_conv_verify_kernel evaluation order bit-for-bit.
    const float s = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    qkv_out[static_cast<int64_t>(t) * conv_C + c] = m5_silu(s);
    h0 = h1;
    h1 = h2;
    h2 = x;
  }
}

__global__ void __launch_bounds__(256) m5_gdp_conv_save_state_kernel(
    const float* __restrict__ qkv_in, float* __restrict__ conv_state_slot, int T, int conv_C) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= conv_C) return;
  const float o0 = conv_state_slot[c];
  const float o1 = conv_state_slot[conv_C + c];
  const float o2 = conv_state_slot[2 * conv_C + c];
  auto get_tail = [&](int idx_from_end) -> float {
    const int t = T - 3 + idx_from_end;
    if (t >= 0) return qkv_in[static_cast<int64_t>(t) * conv_C + c];
    if (t == -1) return o2;
    if (t == -2) return o1;
    return o0;
  };
  conv_state_slot[c]            = get_tail(0);
  conv_state_slot[conv_C + c]   = get_tail(1);
  conv_state_slot[2 * conv_C + c] = get_tail(2);
}

// High-parallelism 16-Lane Gram-Decoupled Dv-Split GDP Chain Kernel (Grid: dim3(H_l, 8, n_chains), Block: 128).
// Each warp owns 2 Dv rows (16 lanes/row, 2 float4s/lane = 128 floats); 4 warps/CTA -> 8 Dv rows/CTA.
// Precomputes 6 scalar Gram inner products during Q/K L2-norm, executes all 4 state dots (q, k0, k1, k2)
// in parallel with 4-hop pipelined shuffles, solves 3 scalar updates, and performs ONE fused state update!
__global__ void __launch_bounds__(128, 4) m5_gdp_chain_dvsplit_kernel(
    const float* M5_PDL_RESTRICT qkv_conv, const float* M5_PDL_RESTRICT z_in,
    const float* M5_PDL_RESTRICT a_in, const float* M5_PDL_RESTRICT b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
    float decay_min, int H_l,
    float* __restrict__ S_live_pool, float* __restrict__ S_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, bool write_live, float* __restrict__ u_out) {
  constexpr int kLanes = 16;
  constexpr int kVecs = 2;  // 2 float4s per lane x 16 lanes = 128 floats
  __shared__ alignas(16) float4 s_qk[4][32];
  __shared__ float s_gr[10];  // dec, b0, b1, b2, g01, g02, g12, g0q, g1q, g2q
  __shared__ float v_sm[3][8];
  __shared__ float z_sm[8];

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);  // 0..7
  const int ci = static_cast<int>(blockIdx.z);
  if (h >= H_l || dv_blk >= 8 || ci >= n_chains) return;

  m5_pdl_wait();

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31
  const int part = lane & 15;  // 0..15
  const int rl = lane >> 4;    // 0..1
  const int dv0 = dv_blk * 8;
  const int dv_loc = warp * 2 + rl;
  const int dv = dv0 + dv_loc;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const int conv_C = H_l * 704;
  constexpr int64_t kHeadElems = 64 * 128;

  float* S_live = S_live_pool + ((static_cast<int64_t>(slot) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
  const float4* si4 = reinterpret_cast<const float4*>(S_live + dv * 128);
  float4 S[kVecs];
#pragma unroll
  for (int c = 0; c < kVecs; ++c) S[c] = si4[c * kLanes + part];

  const float a_coeff = __ldg(ssm_a + h);
  const float dt_b = __ldg(dt_bias + h);
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  auto dot4 = [](float4 u, float4 w) { return fmaf(u.x, w.x, fmaf(u.y, w.y, fmaf(u.z, w.z, u.w * w.w))); };

  for (int t = 0; t < len; ++t) {
    const int row = off + t;
    const float* qc = qkv_conv + static_cast<int64_t>(row) * conv_C;
    const float* q_ptr = qc + h * 128;
    const float* k_ptr = qc + H_l * 128 + h * 3 * 128;
    const float* v_ptr = qc + H_l * 512 + h * 3 * 64 + dv0;
    const float* z_ptr = z_in + static_cast<int64_t>(row) * H_l * 64 + h * 64 + dv0;

    if (warp == 0) {
      const float4 qr_raw = __ldg(reinterpret_cast<const float4*>(q_ptr) + lane);
      const float4 k0_raw = __ldg(reinterpret_cast<const float4*>(k_ptr) + lane);
      const float4 k1_raw = __ldg(reinterpret_cast<const float4*>(k_ptr + 128) + lane);
      const float4 k2_raw = __ldg(reinterpret_cast<const float4*>(k_ptr + 256) + lane);
      float ns[4] = {dot4(qr_raw, qr_raw), dot4(k0_raw, k0_raw), dot4(k1_raw, k1_raw), dot4(k2_raw, k2_raw)};
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) ns[j] += __shfl_xor_sync(0xffffffffu, ns[j], m);
      }
      const float rq = rsqrtf(ns[0] + 1e-6f) * kInvSqrt128;
      const float r0 = rsqrtf(ns[1] + 1e-6f);
      const float r1 = rsqrtf(ns[2] + 1e-6f);
      const float r2 = rsqrtf(ns[3] + 1e-6f);
      const float4 qn = make_float4(qr_raw.x * rq, qr_raw.y * rq, qr_raw.z * rq, qr_raw.w * rq);
      const float4 k0 = make_float4(k0_raw.x * r0, k0_raw.y * r0, k0_raw.z * r0, k0_raw.w * r0);
      const float4 k1 = make_float4(k1_raw.x * r1, k1_raw.y * r1, k1_raw.z * r1, k1_raw.w * r1);
      const float4 k2 = make_float4(k2_raw.x * r2, k2_raw.y * r2, k2_raw.z * r2, k2_raw.w * r2);
      s_qk[0][lane] = qn;
      s_qk[1][lane] = k0;
      s_qk[2][lane] = k1;
      s_qk[3][lane] = k2;
      float gp[6] = {dot4(k0, k1), dot4(k0, k2), dot4(k1, k2), dot4(k0, qn), dot4(k1, qn), dot4(k2, qn)};
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) {
#pragma unroll
        for (int j = 0; j < 6; ++j) gp[j] += __shfl_xor_sync(0xffffffffu, gp[j], m);
      }
      if (lane == 0) {
        const float av = __ldg(a_in + static_cast<int64_t>(row) * H_l + h) + dt_b;
        float g = a_coeff * m5_softplus(av);
        if (decay_min < 0.0f && g < decay_min) g = decay_min;
        const float* bp = b_in + static_cast<int64_t>(row) * H_l * 3 + h * 3;
        s_gr[0] = expf(g);
        s_gr[1] = m5_sigmoid(__ldg(bp + 0));
        s_gr[2] = m5_sigmoid(__ldg(bp + 1));
        s_gr[3] = m5_sigmoid(__ldg(bp + 2));
        s_gr[4] = gp[0]; s_gr[5] = gp[1]; s_gr[6] = gp[2];
        s_gr[7] = gp[3]; s_gr[8] = gp[4]; s_gr[9] = gp[5];
      }
    } else if (warp == 1 && lane < 8) {
      v_sm[0][lane] = __ldg(v_ptr + lane);
      v_sm[1][lane] = __ldg(v_ptr + 64 + lane);
      v_sm[2][lane] = __ldg(v_ptr + 128 + lane);
      z_sm[lane] = __ldg(z_ptr + lane);
    }
    __syncthreads();

    float4 qv[kVecs], k0v[kVecs], k1v[kVecs], k2v[kVecs];
    float dq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
#pragma unroll
    for (int c = 0; c < kVecs; ++c) {
      const int cc = c * kLanes + part;
      qv[c] = s_qk[0][cc];
      k0v[c] = s_qk[1][cc];
      k1v[c] = s_qk[2][cc];
      k2v[c] = s_qk[3][cc];
      dq = fmaf(S[c].x, qv[c].x, fmaf(S[c].y, qv[c].y, fmaf(S[c].z, qv[c].z, fmaf(S[c].w, qv[c].w, dq))));
      d0 = fmaf(S[c].x, k0v[c].x, fmaf(S[c].y, k0v[c].y, fmaf(S[c].z, k0v[c].z, fmaf(S[c].w, k0v[c].w, d0))));
      d1 = fmaf(S[c].x, k1v[c].x, fmaf(S[c].y, k1v[c].y, fmaf(S[c].z, k1v[c].z, fmaf(S[c].w, k1v[c].w, d1))));
      d2 = fmaf(S[c].x, k2v[c].x, fmaf(S[c].y, k2v[c].y, fmaf(S[c].z, k2v[c].z, fmaf(S[c].w, k2v[c].w, d2))));
    }
#pragma unroll
    for (int m = kLanes >> 1; m > 0; m >>= 1) {
      dq += __shfl_xor_sync(0xffffffffu, dq, m);
      d0 += __shfl_xor_sync(0xffffffffu, d0, m);
      d1 += __shfl_xor_sync(0xffffffffu, d1, m);
      d2 += __shfl_xor_sync(0xffffffffu, d2, m);
    }

    const float dec = s_gr[0];
    const float b0 = s_gr[1], b1 = s_gr[2], b2 = s_gr[3];
    const float g01 = s_gr[4], g02 = s_gr[5], g12 = s_gr[6];
    const float g0q = s_gr[7], g1q = s_gr[8], g2q = s_gr[9];
    const float u0 = b0 * (v_sm[0][dv_loc] - dec * d0);
    const float u1 = b1 * (v_sm[1][dv_loc] - fmaf(u0, g01, dec * d1));
    const float u2 = b2 * (v_sm[2][dv_loc] - fmaf(u1, g12, fmaf(u0, g02, dec * d2)));
    if (part == 0) {
      const float o = fmaf(u2, g2q, fmaf(u1, g1q, fmaf(u0, g0q, dec * dq)));
      u_out[static_cast<int64_t>(row) * H_l * 64 + h * 64 + dv] = o * m5_silu(z_sm[dv_loc]);
    }
#pragma unroll
    for (int c = 0; c < kVecs; ++c) {
      S[c].x = fmaf(u2, k2v[c].x, fmaf(u1, k1v[c].x, fmaf(u0, k0v[c].x, S[c].x * dec)));
      S[c].y = fmaf(u2, k2v[c].y, fmaf(u1, k1v[c].y, fmaf(u0, k0v[c].y, S[c].y * dec)));
      S[c].z = fmaf(u2, k2v[c].z, fmaf(u1, k1v[c].z, fmaf(u0, k0v[c].z, S[c].z * dec)));
      S[c].w = fmaf(u2, k2v[c].w, fmaf(u1, k1v[c].w, fmaf(u0, k0v[c].w, S[c].w * dec)));
    }

    // Record compact 580-float replay entry (14.2x smaller than full 64x128 S snapshot!)
    if (S_ver_pool != nullptr) {
      float* rp = S_ver_pool +
                  (((static_cast<int64_t>(ci) * max_chain_len + t) * n_gdp + gdp_l) * H_l + h) * kGdpReplayFloats;
      if (dv_blk == 0) {
        if (tid < 32) {
          reinterpret_cast<float4*>(rp)[tid] = s_qk[1][tid];
          reinterpret_cast<float4*>(rp + 128)[tid] = s_qk[2][tid];
          reinterpret_cast<float4*>(rp + 256)[tid] = s_qk[3][tid];
        } else if (tid < 36) {
          rp[576 + (tid - 32)] = s_gr[tid - 32];
        }
      }
      if (tid < 8) {
        rp[384 + dv0 + tid] = v_sm[0][tid];
        rp[448 + dv0 + tid] = v_sm[1][tid];
        rp[512 + dv0 + tid] = v_sm[2][tid];
      }
    }
    if (t + 1 < len) __syncthreads();
  }

  if (write_live) {
    float4* so4 = reinterpret_cast<float4*>(S_live + dv * 128);
#pragma unroll
    for (int c = 0; c < kVecs; ++c) so4[c * kLanes + part] = S[c];
  }
  m5_pdl_launch_dependents();
}

// Single-launch bit-exact 16-Lane Gram-Decoupled GDP state replay commit across all n_gdp layers.
// Grid: (H_l, 8, n_gdp), Block: 128. Bit-identical to m5_gdp_chain_dvsplit_kernel & m5_gdp_chain_fused_kernel!
__global__ void __launch_bounds__(128, 4) m5_gdp_commit_replay_kernel(
    float* __restrict__ S_live_pool, const float* __restrict__ ver_replay_pool,
    int slot, int ci, int n_acc, int max_chain_len, int n_gdp, int H_l) {
  constexpr int kLanes = 16;
  constexpr int kVecs = 2;
  __shared__ alignas(16) float4 s_k[3][32];
  __shared__ float v_sm[3][8];
  __shared__ float s_gr[7];  // dec, b0, b1, b2, g01, g02, g12

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);
  const int gdp_l = static_cast<int>(blockIdx.z);
  if (h >= H_l || dv_blk >= 8 || gdp_l >= n_gdp || n_acc <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int part = lane & 15;
  const int rl = lane >> 4;
  const int dv0 = dv_blk * 8;
  const int dv_loc = warp * 2 + rl;
  const int dv = dv0 + dv_loc;
  constexpr int64_t kHeadElems = 64 * 128;

  float* S_live = S_live_pool + ((static_cast<int64_t>(slot) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
  const float4* si4 = reinterpret_cast<const float4*>(S_live + dv * 128);
  float4 S[kVecs];
#pragma unroll
  for (int c = 0; c < kVecs; ++c) S[c] = si4[c * kLanes + part];

  auto dot4 = [](float4 u, float4 w) { return fmaf(u.x, w.x, fmaf(u.y, w.y, fmaf(u.z, w.z, u.w * w.w))); };

  for (int t = 0; t < n_acc; ++t) {
    const float* rp = ver_replay_pool +
                      (((static_cast<int64_t>(ci) * max_chain_len + t) * n_gdp + gdp_l) * H_l + h) * kGdpReplayFloats;
    if (warp == 0) {
      const float4 k0 = __ldg(reinterpret_cast<const float4*>(rp) + lane);
      const float4 k1 = __ldg(reinterpret_cast<const float4*>(rp + 128) + lane);
      const float4 k2 = __ldg(reinterpret_cast<const float4*>(rp + 256) + lane);
      s_k[0][lane] = k0;
      s_k[1][lane] = k1;
      s_k[2][lane] = k2;
      float gp[3] = {dot4(k0, k1), dot4(k0, k2), dot4(k1, k2)};
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) {
#pragma unroll
        for (int j = 0; j < 3; ++j) gp[j] += __shfl_xor_sync(0xffffffffu, gp[j], m);
      }
      if (lane == 0) {
        s_gr[0] = __ldg(rp + 576);
        s_gr[1] = __ldg(rp + 577);
        s_gr[2] = __ldg(rp + 578);
        s_gr[3] = __ldg(rp + 579);
        s_gr[4] = gp[0];
        s_gr[5] = gp[1];
        s_gr[6] = gp[2];
      }
    } else if (warp == 1 && lane < 8) {
      v_sm[0][lane] = __ldg(rp + 384 + dv0 + lane);
      v_sm[1][lane] = __ldg(rp + 448 + dv0 + lane);
      v_sm[2][lane] = __ldg(rp + 512 + dv0 + lane);
    }
    __syncthreads();

    float4 k0v[kVecs], k1v[kVecs], k2v[kVecs];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
#pragma unroll
    for (int c = 0; c < kVecs; ++c) {
      const int cc = c * kLanes + part;
      k0v[c] = s_k[0][cc];
      k1v[c] = s_k[1][cc];
      k2v[c] = s_k[2][cc];
      d0 = fmaf(S[c].x, k0v[c].x, fmaf(S[c].y, k0v[c].y, fmaf(S[c].z, k0v[c].z, fmaf(S[c].w, k0v[c].w, d0))));
      d1 = fmaf(S[c].x, k1v[c].x, fmaf(S[c].y, k1v[c].y, fmaf(S[c].z, k1v[c].z, fmaf(S[c].w, k1v[c].w, d1))));
      d2 = fmaf(S[c].x, k2v[c].x, fmaf(S[c].y, k2v[c].y, fmaf(S[c].z, k2v[c].z, fmaf(S[c].w, k2v[c].w, d2))));
    }
#pragma unroll
    for (int m = kLanes >> 1; m > 0; m >>= 1) {
      d0 += __shfl_xor_sync(0xffffffffu, d0, m);
      d1 += __shfl_xor_sync(0xffffffffu, d1, m);
      d2 += __shfl_xor_sync(0xffffffffu, d2, m);
    }

    const float dec = s_gr[0];
    const float b0 = s_gr[1], b1 = s_gr[2], b2 = s_gr[3];
    const float g01 = s_gr[4], g02 = s_gr[5], g12 = s_gr[6];
    const float u0 = b0 * (v_sm[0][dv_loc] - dec * d0);
    const float u1 = b1 * (v_sm[1][dv_loc] - fmaf(u0, g01, dec * d1));
    const float u2 = b2 * (v_sm[2][dv_loc] - fmaf(u1, g12, fmaf(u0, g02, dec * d2)));
#pragma unroll
    for (int c = 0; c < kVecs; ++c) {
      S[c].x = fmaf(u2, k2v[c].x, fmaf(u1, k1v[c].x, fmaf(u0, k0v[c].x, S[c].x * dec)));
      S[c].y = fmaf(u2, k2v[c].y, fmaf(u1, k1v[c].y, fmaf(u0, k0v[c].y, S[c].y * dec)));
      S[c].z = fmaf(u2, k2v[c].z, fmaf(u1, k1v[c].z, fmaf(u0, k0v[c].z, S[c].z * dec)));
      S[c].w = fmaf(u2, k2v[c].w, fmaf(u1, k1v[c].w, fmaf(u0, k0v[c].w, S[c].w * dec)));
    }
    if (t + 1 < n_acc) __syncthreads();
  }

  float4* so4 = reinterpret_cast<float4*>(S_live + dv * 128);
#pragma unroll
  for (int c = 0; c < kVecs; ++c) so4[c * kLanes + part] = S[c];
}

// ---- Fused 16-Lane Gram-Decoupled Register-Resident GDP Chain Kernel (Single-Launch Fallback) ----
// Grid: (H_l, n_chains), Block: 256 (8 warps x 4 pairs of 2 Dv rows, 16 lanes/row).
// Bit-identical reduction order to m5_gdp_chain_dvsplit_kernel & m5_gdp_commit_replay_kernel!
__global__ void __launch_bounds__(256) m5_gdp_chain_fused_kernel(
    const float* __restrict__ qkv_conv, const float* __restrict__ z_in,
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm, float rms_eps, float decay_min, int H_l,
    float* __restrict__ S_live_pool, float* __restrict__ S_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, bool write_live, float* __restrict__ u_out) {
  constexpr int kLanes = 16;
  constexpr int kVecs = 2;
  constexpr int kPairs = 4;  // 8 Dv rows/warp = 4 pairs of 2 rows
  __shared__ alignas(16) float4 s_qk[4][32];
  __shared__ float s_gr[10];
  __shared__ alignas(16) float v_sm[3][64];
  __shared__ alignas(16) float z_sm[64];
  __shared__ alignas(16) float u_sm[64];
  __shared__ float red[32];

  const int h = static_cast<int>(blockIdx.x);
  const int ci = static_cast<int>(blockIdx.y);
  if (h >= H_l || ci >= n_chains) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int part = lane & 15;
  const int rl = lane >> 4;
  const int r0 = warp * 8;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const int conv_C = H_l * 704;
  constexpr int64_t kHeadElems = 64 * 128;

  float* S_live = S_live_pool + ((static_cast<int64_t>(slot) * n_gdp + gdp_l) * H_l + h) * kHeadElems;

  // Load S[64, 128] ONCE into 32 registers per thread (4 pairs x 2 float4s).
  float4 S_reg[kPairs][kVecs];
#pragma unroll
  for (int p = 0; p < kPairs; ++p) {
    const int dv = r0 + p * 2 + rl;
    const float4* si4 = reinterpret_cast<const float4*>(S_live + dv * 128);
#pragma unroll
    for (int c = 0; c < kVecs; ++c) S_reg[p][c] = si4[c * kLanes + part];
  }

  const float a_coeff = __ldg(ssm_a + h);
  const float dt_b = __ldg(dt_bias + h);
  const float* norm_h = ssm_norm + h * 64;
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  auto dot4 = [](float4 u, float4 w) { return fmaf(u.x, w.x, fmaf(u.y, w.y, fmaf(u.z, w.z, u.w * w.w))); };

  for (int t = 0; t < len; ++t) {
    const int row = off + t;
    const float* qc = qkv_conv + static_cast<int64_t>(row) * conv_C;
    const float* q_ptr = qc + h * 128;
    const float* k_ptr = qc + H_l * 128 + h * 3 * 128;
    const float* v_ptr = qc + H_l * 512 + h * 3 * 64;
    const float* z_ptr = z_in + static_cast<int64_t>(row) * H_l * 64 + h * 64;

    if (warp == 0) {
      const float4 qr_raw = __ldg(reinterpret_cast<const float4*>(q_ptr) + lane);
      const float4 k0_raw = __ldg(reinterpret_cast<const float4*>(k_ptr) + lane);
      const float4 k1_raw = __ldg(reinterpret_cast<const float4*>(k_ptr + 128) + lane);
      const float4 k2_raw = __ldg(reinterpret_cast<const float4*>(k_ptr + 256) + lane);
      float ns[4] = {dot4(qr_raw, qr_raw), dot4(k0_raw, k0_raw), dot4(k1_raw, k1_raw), dot4(k2_raw, k2_raw)};
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) ns[j] += __shfl_xor_sync(0xffffffffu, ns[j], m);
      }
      const float rq = rsqrtf(ns[0] + 1e-6f) * kInvSqrt128;
      const float r0n = rsqrtf(ns[1] + 1e-6f);
      const float r1n = rsqrtf(ns[2] + 1e-6f);
      const float r2n = rsqrtf(ns[3] + 1e-6f);
      const float4 qn = make_float4(qr_raw.x * rq, qr_raw.y * rq, qr_raw.z * rq, qr_raw.w * rq);
      const float4 k0 = make_float4(k0_raw.x * r0n, k0_raw.y * r0n, k0_raw.z * r0n, k0_raw.w * r0n);
      const float4 k1 = make_float4(k1_raw.x * r1n, k1_raw.y * r1n, k1_raw.z * r1n, k1_raw.w * r1n);
      const float4 k2 = make_float4(k2_raw.x * r2n, k2_raw.y * r2n, k2_raw.z * r2n, k2_raw.w * r2n);
      s_qk[0][lane] = qn;
      s_qk[1][lane] = k0;
      s_qk[2][lane] = k1;
      s_qk[3][lane] = k2;
      float gp[6] = {dot4(k0, k1), dot4(k0, k2), dot4(k1, k2), dot4(k0, qn), dot4(k1, qn), dot4(k2, qn)};
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) {
#pragma unroll
        for (int j = 0; j < 6; ++j) gp[j] += __shfl_xor_sync(0xffffffffu, gp[j], m);
      }
      if (lane == 0) {
        const float av = __ldg(a_in + static_cast<int64_t>(row) * H_l + h) + dt_b;
        float g = a_coeff * m5_softplus(av);
        if (decay_min < 0.0f && g < decay_min) g = decay_min;
        const float* bp = b_in + static_cast<int64_t>(row) * H_l * 3 + h * 3;
        s_gr[0] = expf(g);
        s_gr[1] = m5_sigmoid(__ldg(bp + 0));
        s_gr[2] = m5_sigmoid(__ldg(bp + 1));
        s_gr[3] = m5_sigmoid(__ldg(bp + 2));
        s_gr[4] = gp[0]; s_gr[5] = gp[1]; s_gr[6] = gp[2];
        s_gr[7] = gp[3]; s_gr[8] = gp[4]; s_gr[9] = gp[5];
      }
    } else if (tid >= 32 && tid < 160) {
      const int u = tid - 32;  // 0..127
      if (u < 64) {
        v_sm[0][u] = __ldg(v_ptr + u);
        v_sm[1][u] = __ldg(v_ptr + 64 + u);
      } else {
        const int u2 = u - 64;
        v_sm[2][u2] = __ldg(v_ptr + 128 + u2);
        z_sm[u2] = __ldg(z_ptr + u2);
      }
    }
    __syncthreads();

    const float dec = s_gr[0];
    const float b0 = s_gr[1], b1 = s_gr[2], b2 = s_gr[3];
    const float g01 = s_gr[4], g02 = s_gr[5], g12 = s_gr[6];
    const float g0q = s_gr[7], g1q = s_gr[8], g2q = s_gr[9];

#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
      const int dv = r0 + p * 2 + rl;
      float dq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
#pragma unroll
      for (int c = 0; c < kVecs; ++c) {
        const int cc = c * kLanes + part;
        const float4 qv = s_qk[0][cc];
        const float4 k0v = s_qk[1][cc];
        const float4 k1v = s_qk[2][cc];
        const float4 k2v = s_qk[3][cc];
        dq = fmaf(S_reg[p][c].x, qv.x, fmaf(S_reg[p][c].y, qv.y, fmaf(S_reg[p][c].z, qv.z, fmaf(S_reg[p][c].w, qv.w, dq))));
        d0 = fmaf(S_reg[p][c].x, k0v.x, fmaf(S_reg[p][c].y, k0v.y, fmaf(S_reg[p][c].z, k0v.z, fmaf(S_reg[p][c].w, k0v.w, d0))));
        d1 = fmaf(S_reg[p][c].x, k1v.x, fmaf(S_reg[p][c].y, k1v.y, fmaf(S_reg[p][c].z, k1v.z, fmaf(S_reg[p][c].w, k1v.w, d1))));
        d2 = fmaf(S_reg[p][c].x, k2v.x, fmaf(S_reg[p][c].y, k2v.y, fmaf(S_reg[p][c].z, k2v.z, fmaf(S_reg[p][c].w, k2v.w, d2))));
      }
#pragma unroll
      for (int m = kLanes >> 1; m > 0; m >>= 1) {
        dq += __shfl_xor_sync(0xffffffffu, dq, m);
        d0 += __shfl_xor_sync(0xffffffffu, d0, m);
        d1 += __shfl_xor_sync(0xffffffffu, d1, m);
        d2 += __shfl_xor_sync(0xffffffffu, d2, m);
      }
      const float u0 = b0 * (v_sm[0][dv] - dec * d0);
      const float u1 = b1 * (v_sm[1][dv] - fmaf(u0, g01, dec * d1));
      const float u2 = b2 * (v_sm[2][dv] - fmaf(u1, g12, fmaf(u0, g02, dec * d2)));
      if (part == 0) {
        const float o = fmaf(u2, g2q, fmaf(u1, g1q, fmaf(u0, g0q, dec * dq)));
        u_sm[dv] = o * m5_silu(z_sm[dv]);
      }
#pragma unroll
      for (int c = 0; c < kVecs; ++c) {
        const int cc = c * kLanes + part;
        const float4 k0v = s_qk[1][cc];
        const float4 k1v = s_qk[2][cc];
        const float4 k2v = s_qk[3][cc];
        S_reg[p][c].x = fmaf(u2, k2v.x, fmaf(u1, k1v.x, fmaf(u0, k0v.x, S_reg[p][c].x * dec)));
        S_reg[p][c].y = fmaf(u2, k2v.y, fmaf(u1, k1v.y, fmaf(u0, k0v.y, S_reg[p][c].y * dec)));
        S_reg[p][c].z = fmaf(u2, k2v.z, fmaf(u1, k1v.z, fmaf(u0, k0v.z, S_reg[p][c].z * dec)));
        S_reg[p][c].w = fmaf(u2, k2v.w, fmaf(u1, k1v.w, fmaf(u0, k0v.w, S_reg[p][c].w * dec)));
      }
    }
    __syncthreads();

    // Per-head RMSNorm over 64 Dv elements + multiply by ssm_norm[h*64 + dv].
    float ss_u = 0.0f;
    if (tid < 64) ss_u = u_sm[tid] * u_sm[tid];
    ss_u = m5_block_sum(ss_u, red);
    if (tid < 64) {
      const float inv_u = rsqrtf(ss_u * (1.0f / 64.0f) + rms_eps);
      u_out[static_cast<int64_t>(row) * H_l * 64 + h * 64 + tid] = u_sm[tid] * inv_u * norm_h[tid];
    }

    // Record compact 580-float replay entry if requested.
    if (S_ver_pool != nullptr) {
      float* rp = S_ver_pool +
                  (((static_cast<int64_t>(ci) * max_chain_len + t) * n_gdp + gdp_l) * H_l + h) * kGdpReplayFloats;
      if (tid < 32) {
        reinterpret_cast<float4*>(rp)[tid] = s_qk[1][tid];
        reinterpret_cast<float4*>(rp + 128)[tid] = s_qk[2][tid];
        reinterpret_cast<float4*>(rp + 256)[tid] = s_qk[3][tid];
      } else if (tid < 96) {
        const int u = tid - 32;
        rp[384 + u] = v_sm[0][u];
        rp[448 + u] = v_sm[1][u];
        rp[512 + u] = v_sm[2][u];
      } else if (tid < 100) {
        rp[576 + (tid - 96)] = s_gr[tid - 96];
      }
    }
    __syncthreads();
  }

  if (write_live) {
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
      const int dv = r0 + p * 2 + rl;
      float4* so4 = reinterpret_cast<float4*>(S_live + dv * 128);
#pragma unroll
      for (int c = 0; c < kVecs; ++c) so4[c * kLanes + part] = S_reg[p][c];
    }
  }
}

// ---- Fast Chunked Parallel WY Prefill for GDP (M = 16 tokens, C = 48 substeps) ----
// 2-kernel design: (1) 100%-parallel WY prep across Grid=(n_chunks, H_l) with parallel W+U solve & 0-bank-conflict TC,
// (2) 4-way Dv-split register-state sweep across Grid=(H_l, 4) cutting chunk_ws HBM re-reads 2x & running 8/8 warps!
constexpr int kWyM = 16;
// FP16-packed W_tilde [48,128], pre-transposed K_T [128,48], and Q [16,128] -> 128-bit coalesced loads!
constexpr size_t kWyChunkFloats = 11040;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kWyC = 48;
constexpr size_t kWyOffW_f    = 0;      // [48 * 128] __half = 3072 floats
constexpr size_t kWyOffU      = 3072;   // [48 * 64]  float  = 3072 floats
constexpr size_t kWyOffKt_f   = 6144;   // [128 * 48] __half = 3072 floats (pre-transposed!)
constexpr size_t kWyOffQ_f    = 9216;   // [16 * 128] __half = 1024 floats
constexpr size_t kWyOffAqk    = 10240;  // [16 * 48]  float  =  768 floats
constexpr size_t kWyOffExpG   = 11008;  // [16]       float
constexpr size_t kWyOffExpEnd = 11024;  // [1]        float (padded to 11040)

// Native Ampere sm_80+ Tensor Core helper: 1 warp computes C[16x8] += A[16 x K_dim] @ B_T[8 x K_dim]^T
// via ldmatrix.m8n8.x4/x2 + mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (16B-aligned SMEM, K_dim % 16 == 0).
// Output per lane (g = lane >> 2 in 0..7, t4 = lane & 3 in 0..3):
//   d0 = C[g,     2*t4], d1 = C[g,     2*t4 + 1],
//   d2 = C[g + 8, 2*t4], d3 = C[g + 8, 2*t4 + 1].
template <int K_DIM>
__device__ __forceinline__ void m5_warp_mma_16x8(
    const __half* __restrict__ A_sm, int ldA,
    const __half* __restrict__ B_sm, int ldB,
    int lane, float& d0, float& d1, float& d2, float& d3) {
  const int a_r = lane & 15;
  const int a_c8 = (lane >> 4) << 3;
  const int b_r = lane & 7;
  const int b_c8 = ((lane >> 3) & 1) << 3;
  const __half* a_base = A_sm + a_r * ldA + a_c8;
  const __half* b_base = B_sm + b_r * ldB + b_c8;
#pragma unroll
  for (int k0 = 0; k0 < K_DIM; k0 += 16) {
    uint32_t a0, a1, a2, a3, b0, b1;
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(a_base + k0));
    const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(b_base + k0));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(sb));
    vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }
}

// Zero-bank-conflict XOR-swizzled K=128 Ampere TC helper: A_sm/B_sm rows have ld=128 with 16B chunk c8 stored at
// c8 ^ (row & 7), and caller base rows must be multiples of 8 -> 0-way SMEM bank conflict with 0 extra SMEM bytes!
__device__ __forceinline__ void m5_warp_mma_16x8_swz128(
    const __half* __restrict__ A_sm,
    const __half* __restrict__ B_sm,
    int lane, float& d0, float& d1, float& d2, float& d3) {
  const int a_r = lane & 15;
  const int a_c8_lo = lane >> 4;
  const int a_swz = a_r & 7;
  const int b_r = lane & 7;
  const int b_c8_lo = (lane >> 3) & 1;
  const __half* a_row = A_sm + a_r * 128;
  const __half* b_row = B_sm + b_r * 128;
#pragma unroll
  for (int k8 = 0; k8 < 16; k8 += 2) {
    uint32_t a0, a1, a2, a3, b0, b1;
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(a_row + (((k8 + a_c8_lo) ^ a_swz) << 3)));
    const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(b_row + (((k8 + b_c8_lo) ^ b_r) << 3)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(sb));
    vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }
}
#endif

__global__ void __launch_bounds__(256) m5_gdp_wy_prep_kernel(
    const float* __restrict__ qkv_conv, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias, float decay_min,
    int T, int H_l, int n_chunks, float* __restrict__ ws) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  __shared__ alignas(16) float buf[kWyC][128];     // 24 KB: k -> W_tilde
  __shared__ alignas(16) union {
    __half k_h[kWyC][128];                         // 12 KB: XOR-swizzled FP16 k (Steps 2..4b)
    float u_sm[kWyC][64];                          // 12 KB: FP32 U_tilde solve in parallel with W_tilde (Step 5!)
  } ku_u;
  __shared__ alignas(16) union {
    __half q_h[kWyM][128];                         //  4 KB: XOR-swizzled FP16 q (Steps 3..3b)
    float L_sm[kWyC][kWyC];                        //  9 KB: strictly lower-triangular L (Steps 4..5)
  } ql_u;                                          // Total SMEM: 45.6 KB (< 48 KB -> 2 CTAs/SM sm_86, 3 sm_80!)
  auto& k_h = ku_u.k_h;
  auto& u_sm = ku_u.u_sm;
  auto& q_h = ql_u.q_h;
  auto& L_sm = ql_u.L_sm;
  __shared__ float G_tok[kWyM];
  __shared__ float exp_G[kWyM];
  __shared__ float inv_exp_G[kWyM];
  __shared__ float G_sub[kWyC];
  __shared__ float beta_sm[kWyC];

  const int c = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  if (c >= n_chunks || h >= H_l) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps!)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int t0 = c * kWyM;
  const int conv_C = H_l * 704;
  constexpr float kInvSqrt128 = 0.08838834764831844f;

  float* chunk_ws = ws + (static_cast<size_t>(h) * n_chunks + c) * kWyChunkFloats;

  // 1. Decay & beta scalars for chunk (precompute exp_G & inv_exp_G).
  if (tid < kWyM) {
    const int t = t0 + tid;
    if (t < T) {
      float gv = ssm_a[h] * m5_softplus(a_in[static_cast<int64_t>(t) * H_l + h] + dt_bias[h]);
      if (decay_min < 0.0f && gv < decay_min) gv = decay_min;
      G_tok[tid] = gv;
    } else {
      G_tok[tid] = 0.0f;
    }
  }
  if (tid < kWyC) {
    const int t = t0 + (tid / 3);
    const int p = tid % 3;
    beta_sm[tid] = (t < T) ? m5_sigmoid(b_in[static_cast<int64_t>(t) * H_l * 3 + h * 3 + p]) : 0.0f;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    for (int t = 0; t < kWyM; ++t) {
      acc += G_tok[t];
      G_tok[t] = acc;
      G_sub[t * 3 + 0] = acc;
      G_sub[t * 3 + 1] = acc;
      G_sub[t * 3 + 2] = acc;
    }
    chunk_ws[kWyOffExpEnd] = expf(acc);
  }
  __syncthreads();
  const float G_end = G_tok[kWyM - 1];
  const bool fast_exp = (G_end > -40.0f);
  if (tid < kWyM) {
    const float eg = expf(G_tok[tid]);
    exp_G[tid] = eg;
    inv_exp_G[tid] = fast_exp ? (1.0f / eg) : 1.0f;
    chunk_ws[kWyOffExpG + tid] = eg;
  }
  __syncthreads();

  // 2. Load & L2-normalize k[0..47][128] into buf (FP32) + XOR-swizzled k_h (FP16).
  const int lane_c8 = lane >> 1;
  const int lane_sub = lane & 1;
  for (int i = warp; i < kWyC; i += 8) {
    const int t = t0 + (i / 3);
    const int p = i % 3;
    float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
      kv = __ldg(reinterpret_cast<const float4*>(
          qkv_conv + static_cast<int64_t>(t) * conv_C + H_l * 128 + (h * 3 + p) * 128 + lane * 4));
    }
    const float ss = m5_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
    const float sc = (t < T) ? rsqrtf(ss + 1e-6f) : 0.0f;
    const float4 kn = make_float4(kv.x * sc, kv.y * sc, kv.z * sc, kv.w * sc);
    *reinterpret_cast<float4*>(buf[i] + lane * 4) = kn;
    const __half2 h0 = __floats2half2_rn(kn.x, kn.y);
    const __half2 h1 = __floats2half2_rn(kn.z, kn.w);
    const int swz_u2 = ((lane_c8 ^ (i & 7)) << 1) | lane_sub;
    reinterpret_cast<uint2*>(k_h[i])[swz_u2] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  }

  // 3. Load & L2-normalize q[0..15][128] into XOR-swizzled q_h (FP16) + emit linear FP16 Q to chunk_ws!
  __half* ws_q_h = reinterpret_cast<__half*>(chunk_ws + kWyOffQ_f);
  for (int t_rel = warp; t_rel < kWyM; t_rel += 8) {
    const int t = t0 + t_rel;
    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
      qv = __ldg(reinterpret_cast<const float4*>(
          qkv_conv + static_cast<int64_t>(t) * conv_C + h * 128 + lane * 4));
    }
    const float ss = m5_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    const float sc = (t < T) ? (rsqrtf(ss + 1e-6f) * kInvSqrt128) : 0.0f;
    const float4 qn = make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);
    const __half2 h0 = __floats2half2_rn(qn.x, qn.y);
    const __half2 h1 = __floats2half2_rn(qn.z, qn.w);
    const uint2 qpk = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    const int swz_u2 = ((lane_c8 ^ (t_rel & 7)) << 1) | lane_sub;
    reinterpret_cast<uint2*>(q_h[t_rel])[swz_u2] = qpk;
    reinterpret_cast<uint2*>(ws_q_h + static_cast<size_t>(t_rel) * 128)[lane] = qpk;
  }
  __syncthreads();

  // 3b. Compute A_qk[16][48] using 0-bank-conflict ldmatrix + mma.m16n8k16 (6 tiles across warps 0..5!).
  if (warp < 6) {
    const int tj = warp * 8;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    m5_warp_mma_16x8_swz128(q_h[0], k_h[tj], lane, d0, d1, d2, d3);
    auto write_aqk = [&](int r_loc, int c_loc, float dv) {
      const int t_glob = t0 + r_loc;
      float val = 0.0f;
      if (t_glob < T && c_loc <= r_loc * 3 + 2) {
        const float eg = fast_exp ? (exp_G[r_loc] * inv_exp_G[c_loc / 3]) : expf(G_tok[r_loc] - G_sub[c_loc]);
        val = eg * dv;
      }
      chunk_ws[kWyOffAqk + r_loc * kWyC + c_loc] = val;
    };
    const int c0 = tj + 2 * t4;
    const int c1 = c0 + 1;
    write_aqk(g, c0, d0);
    write_aqk(g, c1, d1);
    write_aqk(g + 8, c0, d2);
    write_aqk(g + 8, c1, d3);
  }

  // 4. Compute strictly lower-triangular L[48][48] using 0-bank-conflict ldmatrix + mma.m16n8k16 (12 tiles!).
  __syncthreads();  // Finish all reads of ql_u.q_h before aliasing ql_u.L_sm!
  for (int idx = tid; idx < kWyC * kWyC; idx += 256) L_sm[idx / kWyC][idx % kWyC] = 0.0f;
  __syncthreads();
  for (int ti = warp; ti < 12; ti += 8) {
    // Branchless index decode avoids 96B local-stack array spill for (bi, bj) table!
    const int bi = (ti < 2) ? 0 : ((ti < 6) ? 1 : 2);
    const int bj = (ti < 2) ? ti : ((ti < 6) ? (ti - 2) : (ti - 6));
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    m5_warp_mma_16x8_swz128(k_h[bi * 16], k_h[bj * 8], lane, d0, d1, d2, d3);
    auto write_l = [&](int r_loc, int c_loc, float dv) {
      if (c_loc < r_loc) {
        const float eg = fast_exp ? (exp_G[r_loc / 3] * inv_exp_G[c_loc / 3]) : expf(G_sub[r_loc] - G_sub[c_loc]);
        L_sm[r_loc][c_loc] = beta_sm[r_loc] * eg * dv;
      }
    };
    const int r_lo = bi * 16 + g;
    const int r_hi = r_lo + 8;
    const int c0 = bj * 8 + 2 * t4;
    const int c1 = c0 + 1;
    write_l(r_lo, c0, d0);
    write_l(r_lo, c1, d1);
    write_l(r_hi, c0, d2);
    write_l(r_hi, c1, d3);
  }
  __syncthreads();

  // 4b. Emit scaled pre-transposed FP16 K_T[128][48] directly from bank-conflict-free swizzled k_h -> frees k_h for u_sm!
  {
    __half2* ws_kt2 = reinterpret_cast<__half2*>(chunk_ws + kWyOffKt_f);
    if (lane < 24) {
      const int i0 = lane * 2;
      const int i1 = i0 + 1;
      const float eg0 = fast_exp ? (exp_G[kWyM - 1] * inv_exp_G[i0 / 3]) : expf(G_end - G_sub[i0]);
      const float eg1 = fast_exp ? (exp_G[kWyM - 1] * inv_exp_G[i1 / 3]) : expf(G_end - G_sub[i1]);
      for (int k = warp; k < 128; k += 8) {
        const int c8 = k >> 3;
        const int off8 = k & 7;
        const float v0 = __half2float(k_h[i0][((c8 ^ (i0 & 7)) << 3) | off8]) * eg0;
        const float v1 = __half2float(k_h[i1][((c8 ^ (i1 & 7)) << 3) | off8]) * eg1;
        ws_kt2[k * 24 + lane] = __floats2half2_rn(v0, v1);
      }
    }
  }
  __syncthreads();  // ku_u.k_h is now dead -> switch ku_u to ku_u.u_sm[48][64]!

  // 5. Solve BOTH (I + L) W_tilde = W (threads 0..127) AND (I + L) U_tilde = U (threads 128..191) IN PARALLEL!
  // 4-row ILP blocking: bit-identical sequential row order, 4x fewer buf/u_sm SMEM reads, 0 B local spills!
  if (tid < 128) {
    __half* ws_w_h = reinterpret_cast<__half*>(chunk_ws + kWyOffW_f);
    for (int i = 0; i < kWyC; ++i) {
      buf[i][tid] = beta_sm[i] * exp_G[i / 3] * buf[i][tid];
    }
    for (int i0 = 0; i0 < kWyC; i0 += 4) {
      float s0 = buf[i0 + 0][tid];
      float s1 = buf[i0 + 1][tid];
      float s2 = buf[i0 + 2][tid];
      float s3 = buf[i0 + 3][tid];
      for (int j = 0; j < i0; ++j) {
        const float bj = buf[j][tid];
        s0 = fmaf(-L_sm[i0 + 0][j], bj, s0);
        s1 = fmaf(-L_sm[i0 + 1][j], bj, s1);
        s2 = fmaf(-L_sm[i0 + 2][j], bj, s2);
        s3 = fmaf(-L_sm[i0 + 3][j], bj, s3);
      }
      buf[i0 + 0][tid] = s0;
      s1 = fmaf(-L_sm[i0 + 1][i0 + 0], s0, s1);
      buf[i0 + 1][tid] = s1;
      s2 = fmaf(-L_sm[i0 + 2][i0 + 0], s0, s2);
      s2 = fmaf(-L_sm[i0 + 2][i0 + 1], s1, s2);
      buf[i0 + 2][tid] = s2;
      s3 = fmaf(-L_sm[i0 + 3][i0 + 0], s0, s3);
      s3 = fmaf(-L_sm[i0 + 3][i0 + 1], s1, s3);
      s3 = fmaf(-L_sm[i0 + 3][i0 + 2], s2, s3);
      buf[i0 + 3][tid] = s3;
    }
    for (int i = 0; i < kWyC; ++i) {
      ws_w_h[static_cast<size_t>(i) * 128 + tid] = __float2half_rn(buf[i][tid]);
    }
  } else if (tid < 192) {
    const int col = tid - 128;
    for (int i = 0; i < kWyC; ++i) {
      const int t = t0 + (i / 3);
      const int p = i % 3;
      const float vv = (t < T) ? qkv_conv[static_cast<int64_t>(t) * conv_C + H_l * 512 + (h * 3 + p) * 64 + col] : 0.0f;
      u_sm[i][col] = beta_sm[i] * vv;
    }
    for (int i0 = 0; i0 < kWyC; i0 += 4) {
      float s0 = u_sm[i0 + 0][col];
      float s1 = u_sm[i0 + 1][col];
      float s2 = u_sm[i0 + 2][col];
      float s3 = u_sm[i0 + 3][col];
      for (int j = 0; j < i0; ++j) {
        const float uj = u_sm[j][col];
        s0 = fmaf(-L_sm[i0 + 0][j], uj, s0);
        s1 = fmaf(-L_sm[i0 + 1][j], uj, s1);
        s2 = fmaf(-L_sm[i0 + 2][j], uj, s2);
        s3 = fmaf(-L_sm[i0 + 3][j], uj, s3);
      }
      u_sm[i0 + 0][col] = s0;
      s1 = fmaf(-L_sm[i0 + 1][i0 + 0], s0, s1);
      u_sm[i0 + 1][col] = s1;
      s2 = fmaf(-L_sm[i0 + 2][i0 + 0], s0, s2);
      s2 = fmaf(-L_sm[i0 + 2][i0 + 1], s1, s2);
      u_sm[i0 + 2][col] = s2;
      s3 = fmaf(-L_sm[i0 + 3][i0 + 0], s0, s3);
      s3 = fmaf(-L_sm[i0 + 3][i0 + 1], s1, s3);
      s3 = fmaf(-L_sm[i0 + 3][i0 + 2], s2, s3);
      u_sm[i0 + 3][col] = s3;
    }
    for (int i = 0; i < kWyC; ++i) {
      chunk_ws[kWyOffU + static_cast<size_t>(i) * 64 + col] = u_sm[i][col];
    }
  }
#else
  (void)qkv_conv; (void)a_in; (void)b_in; (void)ssm_a; (void)dt_bias; (void)decay_min;
  (void)T; (void)H_l; (void)n_chunks; (void)ws;
#endif
}

// Upgraded 4-Way Dv-Split Register-State WY Sweep (Grid: dim3(H_l, 4), Block: 256, 30.8 KB SMEM -> 3 CTAs/SM sm_86!):
// - Cuts chunk_ws HBM re-reads in HALF vs 8-way (saves ~100 GB HBM at 16K!)
// - Keeps exact FP32 state S[16][128] in 8 registers/thread + runs ALL 8 warps on W@S^T + Q@S^T simultaneously!
// - Zero-bank-conflict ldmatrix across ALL MMAs (XOR-swizzled K=128 + padded ld=56 for K=48)!
__global__ void __launch_bounds__(256, 2) m5_gdp_wy_sweep_dvsplit_kernel(
    const float* __restrict__ ws, const float* __restrict__ z_in,
    int T, int H_l, int n_chunks, float* __restrict__ S_live_slot,
    float* __restrict__ u_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kKtLd = 56;  // 56 halfs = 112 B = 28 banks (-4 mod 32) -> 0-bank-conflict ldmatrix & 16B aligned!
  union WOrKt {
    alignas(16) __half w_h[kWyC][128];        // 12,288 B (XOR-swizzled W_tilde)
    alignas(16) __half kt_h[128][kKtLd];      // 14,336 B (0-bank-conflict K_T)
  };
  union QaOrSUpd {
    struct {
      alignas(16) __half Q_h[kWyM][128];      //  4,096 B (XOR-swizzled Q)
      alignas(16) float A_sm[kWyM][kWyC];     //  3,072 B
      alignas(16) float O_inter[kWyM][16];    //  1,024 B (Total = 8,192 B)
    } sw;
    alignas(16) float S_upd[16][128];         //  8,192 B (aliased after Step 5!)
  };
  __shared__ alignas(16) __half S_h[16][128];         //  4,096 B (XOR-swizzled FP16 scaled S)
  __shared__ WOrKt wk_u;                              // 14,336 B
  __shared__ QaOrSUpd qa_u;                           //  8,192 B
  __shared__ alignas(16) float Delta[kWyC][16];       //  3,072 B
  __shared__ alignas(16) __half Delta_T_h[16][kKtLd]; //  1,792 B
  __shared__ float sh_max[8];                         //     32 B -> Total SMEM = 31,520 B (30.78 KB!)

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);
  if (h >= H_l || dv_blk >= 4) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int lane_c8 = lane >> 1;
  const int lane_sub = lane & 1;
  const int dv0 = dv_blk * 16;
  float* S_base = S_live_slot + (static_cast<int64_t>(h) * 64 + dv0) * 128;

  // Keep exact FP32 state S[16][128] in 8 registers/thread (warp owns rows 2*warp, 2*warp+1).
  const int sr_r0 = 2 * warp;
  const int sr_r1 = sr_r0 + 1;
  float4 s_r0 = *reinterpret_cast<const float4*>(S_base + sr_r0 * 128 + lane * 4);
  float4 s_r1 = *reinterpret_cast<const float4*>(S_base + sr_r1 * 128 + lane * 4);

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * kWyM;
    const int m_valid = min(kWyM, T - t0);
    const float* chunk_ws = ws + (static_cast<size_t>(h) * n_chunks + c) * kWyChunkFloats;

    // 1. Dynamic scale guard + convert register state S[16][128] -> XOR-swizzled S_h[16][128] FP16
    //    AND load W_tilde[48][128] (swizzled), Q[16][128] (swizzled), A_qk[16][48] in ONE barrier!
    float mx = fmaxf(fmaxf(fmaxf(fabsf(s_r0.x), fabsf(s_r0.y)), fmaxf(fabsf(s_r0.z), fabsf(s_r0.w))),
                     fmaxf(fmaxf(fabsf(s_r1.x), fabsf(s_r1.y)), fmaxf(fabsf(s_r1.z), fabsf(s_r1.w))));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    if (lane == 0) sh_max[warp] = mx;
    {
      const uint4* wsrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffW_f);
      for (int idx = tid; idx < kWyC * 16; idx += 256) {
        const int row = idx >> 4;
        const int c8 = idx & 15;
        reinterpret_cast<uint4*>(wk_u.w_h[row])[c8 ^ (row & 7)] = __ldg(wsrc + idx);
      }
      const uint4* qsrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffQ_f);
      {
        const int row = tid >> 4;
        const int c8 = tid & 15;
        reinterpret_cast<uint4*>(qa_u.sw.Q_h[row])[c8 ^ (row & 7)] = __ldg(qsrc + tid);
      }
      const float* asrc = chunk_ws + kWyOffAqk;
      float* adst = &qa_u.sw.A_sm[0][0];
      for (int idx = tid; idx < kWyM * kWyC; idx += 256) adst[idx] = __ldg(asrc + idx);
    }
    __syncthreads();
    if (tid == 0) {
      float gm = sh_max[0];
      for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sh_max[w]);
      sh_max[0] = (gm > 64.0f) ? (gm * (1.0f / 64.0f)) : 1.0f;
    }
    __syncthreads();
    const float s_scale = sh_max[0];
    const float s_inv = 1.0f / s_scale;
    {
      const __half2 h00 = __floats2half2_rn(s_r0.x * s_inv, s_r0.y * s_inv);
      const __half2 h01 = __floats2half2_rn(s_r0.z * s_inv, s_r0.w * s_inv);
      const int swz0 = ((lane_c8 ^ (sr_r0 & 7)) << 1) | lane_sub;
      reinterpret_cast<uint2*>(S_h[sr_r0])[swz0] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h00), *reinterpret_cast<const uint32_t*>(&h01));
      const __half2 h10 = __floats2half2_rn(s_r1.x * s_inv, s_r1.y * s_inv);
      const __half2 h11 = __floats2half2_rn(s_r1.z * s_inv, s_r1.w * s_inv);
      const int swz1 = ((lane_c8 ^ (sr_r1 & 7)) << 1) | lane_sub;
      reinterpret_cast<uint2*>(S_h[sr_r1])[swz1] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h10), *reinterpret_cast<const uint32_t*>(&h11));
    }
    __syncthreads();

    // 2. Fused Delta[48][16] = U_tilde - W_tilde @ S_h^T (warps 0..5) AND O_inter[16][16] = Q @ S_h^T (warps 6..7)!
    if (warp < 6) {
      const int ri = (warp >> 1) * 16;
      const int nj = (warp & 1) * 8;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8_swz128(wk_u.w_h[ri], S_h[nj], lane, d0, d1, d2, d3);
      const int r_lo = ri + g;
      const int r_hi = r_lo + 8;
      const int c0 = nj + 2 * t4;
      const int c1 = c0 + 1;
      Delta[r_lo][c0] = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_lo) * 64 + dv0 + c0) - d0 * s_scale;
      Delta[r_lo][c1] = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_lo) * 64 + dv0 + c1) - d1 * s_scale;
      Delta[r_hi][c0] = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_hi) * 64 + dv0 + c0) - d2 * s_scale;
      Delta[r_hi][c1] = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_hi) * 64 + dv0 + c1) - d3 * s_scale;
    } else {
      const int nj = (warp - 6) * 8;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8_swz128(qa_u.sw.Q_h[0], S_h[nj], lane, d0, d1, d2, d3);
      const int c0 = nj + 2 * t4;
      const int c1 = c0 + 1;
      qa_u.sw.O_inter[g][c0] = d0 * s_scale;
      qa_u.sw.O_inter[g][c1] = d1 * s_scale;
      qa_u.sw.O_inter[g + 8][c0] = d2 * s_scale;
      qa_u.sw.O_inter[g + 8][c1] = d3 * s_scale;
    }
    __syncthreads();

    // 3. Dynamic scale guard for Delta -> Delta_T_h[16][56] + emit u_out[t0+t, h, dv0+c_loc] (all 256 threads!).
    float dmx = 0.0f;
    for (int idx = tid; idx < kWyC * 16; idx += 256) dmx = fmaxf(dmx, fabsf(Delta[idx >> 4][idx & 15]));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) dmx = fmaxf(dmx, __shfl_xor_sync(0xffffffffu, dmx, m));
    if (lane == 0) sh_max[warp] = dmx;
    __syncthreads();
    if (tid == 0) {
      float gm = sh_max[0];
      for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sh_max[w]);
      sh_max[0] = (gm > 64.0f) ? (gm * (1.0f / 64.0f)) : 1.0f;
    }
    __syncthreads();
    const float d_scale = sh_max[0];
    const float d_inv = 1.0f / d_scale;
    for (int idx = tid; idx < kWyC * 16; idx += 256) {
      const int j = idx >> 4;
      const int c_loc = idx & 15;
      Delta_T_h[c_loc][j] = __float2half_rn(Delta[j][c_loc] * d_inv);
    }
    if (tid < m_valid * 16) {
      const int t = tid >> 4;
      const int c_loc = tid & 15;
      const float eg = __ldg(chunk_ws + kWyOffExpG + t);
      const int j_end = t * 3 + 3;
      float o_intra = 0.0f;
      for (int j = 0; j < j_end; ++j) o_intra = fmaf(qa_u.sw.A_sm[t][j], Delta[j][c_loc], o_intra);
      const float zv = __ldg(z_in + static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc);
      u_out[static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc] =
          fmaf(eg, qa_u.sw.O_inter[t][c_loc], o_intra) * m5_silu(zv);
    }

    // 4. Decay register state S + load pre-transposed FP16 K_T[128][48] -> padded wk_u.kt_h[128][56]!
    {
      const float eg_end = __ldg(chunk_ws + kWyOffExpEnd);
      s_r0.x *= eg_end; s_r0.y *= eg_end; s_r0.z *= eg_end; s_r0.w *= eg_end;
      s_r1.x *= eg_end; s_r1.y *= eg_end; s_r1.z *= eg_end; s_r1.w *= eg_end;

      const uint4* ksrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffKt_f);
      for (int idx = tid; idx < 128 * 6; idx += 256) {
        const int k = idx / 6;
        const int c8 = idx - k * 6;
        reinterpret_cast<uint4*>(wk_u.kt_h[k])[c8] = __ldg(ksrc + idx);
      }
    }
    __syncthreads();  // qa_u.sw is now dead -> switch qa_u to qa_u.S_upd[16][128]!

    // 5. S[16][128] += d_scale * (K_T[128][48] @ Delta_T_h[16][48]^T)^T (0-bank-conflict ld=56, all 8 warps!).
    {
      const int k_tile = warp * 16;
#pragma unroll
      for (int dv_sub = 0; dv_sub < 2; ++dv_sub) {
        const int nj = dv_sub * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        m5_warp_mma_16x8<kWyC>(wk_u.kt_h[k_tile], kKtLd, Delta_T_h[nj], kKtLd, lane, d0, d1, d2, d3);
        const int c0 = nj + 2 * t4;
        const int c1 = c0 + 1;
        qa_u.S_upd[c0][k_tile + g]     = d_scale * d0;
        qa_u.S_upd[c1][k_tile + g]     = d_scale * d1;
        qa_u.S_upd[c0][k_tile + g + 8] = d_scale * d2;
        qa_u.S_upd[c1][k_tile + g + 8] = d_scale * d3;
      }
    }
    __syncthreads();
    {
      const float4 u0 = *reinterpret_cast<const float4*>(&qa_u.S_upd[sr_r0][lane * 4]);
      const float4 u1 = *reinterpret_cast<const float4*>(&qa_u.S_upd[sr_r1][lane * 4]);
      s_r0.x += u0.x; s_r0.y += u0.y; s_r0.z += u0.z; s_r0.w += u0.w;
      s_r1.x += u1.x; s_r1.y += u1.y; s_r1.z += u1.z; s_r1.w += u1.w;
    }
    if (c + 1 < n_chunks) __syncthreads();
  }

  *reinterpret_cast<float4*>(S_base + sr_r0 * 128 + lane * 4) = s_r0;
  *reinterpret_cast<float4*>(S_base + sr_r1 * 128 + lane * 4) = s_r1;
#else
  (void)ws; (void)z_in; (void)T; (void)H_l; (void)n_chunks; (void)S_live_slot; (void)u_out;
#endif
}

// Hopper Cycle 6 8-Way Dv-Split WY Sweep (Grid: dim3(H_l, 8) = 192 CTAs saturating all 132 H100 SMs!, Block: 128):
// - Eliminates 36 idle SMs on H100 (96 -> 192 CTAs; 2 CTAs/SM overlap barriers on 60 SMs, 1 CTA/SM on 72 SMs!)
// - Dedicated non-aliased SMEM slots (42.5 KiB -> 5 CTAs/SM capacity!) + fused in-register Delta max reduction
//   cuts __syncthreads() barriers from 9 -> 5 per chunk (1,024 fewer barriers per 4K chunk)!
__global__ void __launch_bounds__(128, 4) m5_gdp_wy_sweep_dvsplit8_sm90_kernel(
    const float* __restrict__ ws, const float* __restrict__ z_in,
    int T, int H_l, int n_chunks, float* __restrict__ S_live_slot,
    float* __restrict__ u_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kKtLd = 56;
  __shared__ alignas(16) __half S_h[8][128];          //  2,048 B
  __shared__ alignas(16) __half w_h[kWyC][128];       // 12,288 B
  __shared__ alignas(16) __half kt_h[128][kKtLd];     // 14,336 B
  __shared__ alignas(16) __half Q_h[kWyM][128];       //  4,096 B
  __shared__ alignas(16) float  A_sm[kWyM][kWyC];     //  3,072 B
  __shared__ alignas(16) float  O_inter[kWyM][8];     //    512 B
  __shared__ alignas(16) float  S_upd[8][128];        //  4,096 B (non-aliased -> 0 end-of-loop barrier!)
  __shared__ alignas(16) float  Delta[kWyC][8];       //  1,536 B
  __shared__ alignas(16) __half Delta_T_h[8][kKtLd];  //    896 B
  __shared__ float sh_max[4];                         //     16 B
  __shared__ float sh_dmx[4];                         //     16 B -> Total = 42,912 B (~41.9 KiB!)

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);
  if (h >= H_l || dv_blk >= 8) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..127 (4 warps)
  const int warp = tid >> 5;                      // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int lane_c8 = lane >> 1;
  const int lane_sub = lane & 1;
  const int dv0 = dv_blk * 8;
  float* S_base = S_live_slot + (static_cast<int64_t>(h) * 64 + dv0) * 128;

  // Keep exact FP32 state S[8][128] in 8 registers/thread (warp owns rows 2*warp, 2*warp+1).
  const int sr_r0 = 2 * warp;
  const int sr_r1 = sr_r0 + 1;
  float4 s_r0 = *reinterpret_cast<const float4*>(S_base + sr_r0 * 128 + lane * 4);
  float4 s_r1 = *reinterpret_cast<const float4*>(S_base + sr_r1 * 128 + lane * 4);

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * kWyM;
    const int m_valid = min(kWyM, T - t0);
    const float* chunk_ws = ws + (static_cast<size_t>(h) * n_chunks + c) * kWyChunkFloats;

    // 1. Reduce S max + load W_tilde, Q, A_qk in parallel (1 single barrier!).
    float mx = fmaxf(fmaxf(fmaxf(fabsf(s_r0.x), fabsf(s_r0.y)), fmaxf(fabsf(s_r0.z), fabsf(s_r0.w))),
                     fmaxf(fmaxf(fabsf(s_r1.x), fabsf(s_r1.y)), fmaxf(fabsf(s_r1.z), fabsf(s_r1.w))));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    if (lane == 0) sh_max[warp] = mx;
    {
      const uint4* wsrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffW_f);
#pragma unroll
      for (int idx = tid; idx < kWyC * 16; idx += 128) {
        const int row = idx >> 4;
        const int c8 = idx & 15;
        reinterpret_cast<uint4*>(w_h[row])[c8 ^ (row & 7)] = __ldg(wsrc + idx);
      }
      const uint4* qsrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffQ_f);
#pragma unroll
      for (int idx = tid; idx < kWyM * 16; idx += 128) {
        const int row = idx >> 4;
        const int c8 = idx & 15;
        reinterpret_cast<uint4*>(Q_h[row])[c8 ^ (row & 7)] = __ldg(qsrc + idx);
      }
      const float* asrc = chunk_ws + kWyOffAqk;
      float* adst = &A_sm[0][0];
      for (int idx = tid; idx < kWyM * kWyC; idx += 128) adst[idx] = __ldg(asrc + idx);
    }
    __syncthreads();  // Barrier 1

    const float gm = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
    const float s_scale = (gm > 64.0f) ? (gm * (1.0f / 64.0f)) : 1.0f;
    const float s_inv = 1.0f / s_scale;
    {
      const __half2 h00 = __floats2half2_rn(s_r0.x * s_inv, s_r0.y * s_inv);
      const __half2 h01 = __floats2half2_rn(s_r0.z * s_inv, s_r0.w * s_inv);
      const int swz0 = ((lane_c8 ^ (sr_r0 & 7)) << 1) | lane_sub;
      reinterpret_cast<uint2*>(S_h[sr_r0])[swz0] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h00), *reinterpret_cast<const uint32_t*>(&h01));
      const __half2 h10 = __floats2half2_rn(s_r1.x * s_inv, s_r1.y * s_inv);
      const __half2 h11 = __floats2half2_rn(s_r1.z * s_inv, s_r1.w * s_inv);
      const int swz1 = ((lane_c8 ^ (sr_r1 & 7)) << 1) | lane_sub;
      reinterpret_cast<uint2*>(S_h[sr_r1])[swz1] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h10), *reinterpret_cast<const uint32_t*>(&h11));
    }
    __syncthreads();  // Barrier 2

    // 2. Fused Delta[48][8] = U - W @ S_h^T (warps 0..2) + O_inter[16][8] = Q @ S_h^T (warp 3)
    //    AND compute sh_dmx[0..3] in-register directly from Delta outputs (ZERO extra Delta pass or barriers!).
    if (warp < 3) {
      const int ri = warp * 16;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8_swz128(w_h[ri], S_h[0], lane, d0, d1, d2, d3);
      const int r_lo = ri + g;
      const int r_hi = r_lo + 8;
      const int c0 = 2 * t4;
      const int c1 = c0 + 1;
      const float v0 = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_lo) * 64 + dv0 + c0) - d0 * s_scale;
      const float v1 = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_lo) * 64 + dv0 + c1) - d1 * s_scale;
      const float v2 = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_hi) * 64 + dv0 + c0) - d2 * s_scale;
      const float v3 = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_hi) * 64 + dv0 + c1) - d3 * s_scale;
      Delta[r_lo][c0] = v0;
      Delta[r_lo][c1] = v1;
      Delta[r_hi][c0] = v2;
      Delta[r_hi][c1] = v3;
      float dmx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) dmx = fmaxf(dmx, __shfl_xor_sync(0xffffffffu, dmx, m));
      if (lane == 0) sh_dmx[warp] = dmx;
    } else {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8_swz128(Q_h[0], S_h[0], lane, d0, d1, d2, d3);
      const int c0 = 2 * t4;
      const int c1 = c0 + 1;
      O_inter[g][c0] = d0 * s_scale;
      O_inter[g][c1] = d1 * s_scale;
      O_inter[g + 8][c0] = d2 * s_scale;
      O_inter[g + 8][c1] = d3 * s_scale;
      if (lane == 0) sh_dmx[3] = 0.0f;
    }
    __syncthreads();  // Barrier 3

    // 3 + 4. Emit Delta_T_h[8][56], emit u_out[m_valid][8], decay S, and load K_T[128][48] -> kt_h[128][56]!
    const float dgm = fmaxf(fmaxf(sh_dmx[0], sh_dmx[1]), sh_dmx[2]);
    const float d_scale = (dgm > 64.0f) ? (dgm * (1.0f / 64.0f)) : 1.0f;
    const float d_inv = 1.0f / d_scale;
    for (int idx = tid; idx < kWyC * 8; idx += 128) {
      const int j = idx >> 3;
      const int c_loc = idx & 7;
      Delta_T_h[c_loc][j] = __float2half_rn(Delta[j][c_loc] * d_inv);
    }
    if (tid < m_valid * 8) {
      const int t = tid >> 3;
      const int c_loc = tid & 7;
      const float eg = __ldg(chunk_ws + kWyOffExpG + t);
      const int j_end = t * 3 + 3;
      float o_intra = 0.0f;
      for (int j = 0; j < j_end; ++j) o_intra = fmaf(A_sm[t][j], Delta[j][c_loc], o_intra);
      const float zv = __ldg(z_in + static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc);
      u_out[static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc] =
          fmaf(eg, O_inter[t][c_loc], o_intra) * m5_silu(zv);
    }
    {
      const float eg_end = __ldg(chunk_ws + kWyOffExpEnd);
      s_r0.x *= eg_end; s_r0.y *= eg_end; s_r0.z *= eg_end; s_r0.w *= eg_end;
      s_r1.x *= eg_end; s_r1.y *= eg_end; s_r1.z *= eg_end; s_r1.w *= eg_end;

      const uint4* ksrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffKt_f);
      for (int idx = tid; idx < 128 * 6; idx += 128) {
        const int k = idx / 6;
        const int c8 = idx - k * 6;
        reinterpret_cast<uint4*>(kt_h[k])[c8] = __ldg(ksrc + idx);
      }
    }
    __syncthreads();  // Barrier 4

    // 5. S_upd[8][128] = d_scale * (K_T[128][48] @ Delta_T_h[8][48]^T)^T (4 warps x 2 k-tiles = all 128 K!)
    {
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int k_tile = (warp * 2 + kt) * 16;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        m5_warp_mma_16x8<kWyC>(kt_h[k_tile], kKtLd, Delta_T_h[0], kKtLd, lane, d0, d1, d2, d3);
        const int c0 = 2 * t4;
        const int c1 = c0 + 1;
        S_upd[c0][k_tile + g]     = d_scale * d0;
        S_upd[c1][k_tile + g]     = d_scale * d1;
        S_upd[c0][k_tile + g + 8] = d_scale * d2;
        S_upd[c1][k_tile + g + 8] = d_scale * d3;
      }
    }
    __syncthreads();  // Barrier 5
    {
      const float4 u0 = *reinterpret_cast<const float4*>(&S_upd[sr_r0][lane * 4]);
      const float4 u1 = *reinterpret_cast<const float4*>(&S_upd[sr_r1][lane * 4]);
      s_r0.x += u0.x; s_r0.y += u0.y; s_r0.z += u0.z; s_r0.w += u0.w;
      s_r1.x += u1.x; s_r1.y += u1.y; s_r1.z += u1.z; s_r1.w += u1.w;
    }
    // Zero end-of-loop barrier needed: S_upd is non-aliased and next chunk's Step 1 never writes S_upd!
  }

  *reinterpret_cast<float4*>(S_base + sr_r0 * 128 + lane * 4) = s_r0;
  *reinterpret_cast<float4*>(S_base + sr_r1 * 128 + lane * 4) = s_r1;
#else
  (void)ws; (void)z_in; (void)T; (void)H_l; (void)n_chunks; (void)S_live_slot; (void)u_out;
#endif
}

// Hopper Cycle 10 2-Stage `cp.async` Pipelined 4-Way Dv-Split WY Sweep (Grid: dim3(H_l, 4) = 96 CTAs -> 1 CTA/SM!):
// - Eliminates 60-SM 2-CTA vs 72-SM 1-CTA tail straggler imbalance (96 CTAs <= 132 H100 SMs -> 100% lockstep!)
// - Cuts shared chunk_ws HBM3 reads 2x (4 dv_blks vs 8) & keeps all 4 dv_blks lock-stepped in H100's 50 MiB L2!
// - 2-stage `cp.async.cg.shared.global` double-buffers ALL of W_tilde, Q, A_qk, U, K_T (~92 KiB dynamic SMEM),
//   hiding all 3 HBM/L2 chunk stalls behind MMA compute with 0 B local stack spills and bit-exact FP32 state S!
struct alignas(16) M5GdpWyPipe4Smem {
  static constexpr int kKtLd = 56;
  static constexpr int kWyC_ = 48;
  alignas(16) __half w_h[2][kWyC_][128];     // 24,576 B (XOR-swizzled)
  alignas(16) __half kt_h[2][128][kKtLd];    // 28,672 B (0-bank-conflict ld=56)
  alignas(16) __half Q_h[2][kWyM][128];      //  8,192 B (XOR-swizzled)
  alignas(16) float  A_sm[2][kWyM][kWyC_];   //  6,144 B
  alignas(16) float  U_sm[2][kWyC_][16];     //  6,144 B (16B-aligned per row!)
  alignas(16) __half S_h[16][128];           //  4,096 B (XOR-swizzled)
  alignas(16) float  O_inter[kWyM][16];      //  1,024 B
  alignas(16) float  S_upd[16][128];         //  8,192 B (non-aliased!)
  alignas(16) float  Delta[kWyC_][16];       //  3,072 B
  alignas(16) __half Delta_T_h[16][kKtLd];   //  1,792 B
  float sh_max[8];                           //     32 B
  float sh_dmx[8];                           //     32 B -> Total = 91,968 B (~89.8 KiB!)
};

__global__ void __launch_bounds__(256, 2) m5_gdp_wy_sweep_dvsplit4_pipe_sm90_kernel(
    const float* __restrict__ ws, const float* __restrict__ z_in,
    int T, int H_l, int n_chunks, float* __restrict__ S_live_slot,
    float* __restrict__ u_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kKtLd = M5GdpWyPipe4Smem::kKtLd;
  extern __shared__ uint8_t raw_smem[];
  M5GdpWyPipe4Smem& sm = *reinterpret_cast<M5GdpWyPipe4Smem*>(raw_smem);

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);
  if (h >= H_l || dv_blk >= 4 || n_chunks <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
  const int warp = tid >> 5;                      // 0..7
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int lane_c8 = lane >> 1;
  const int lane_sub = lane & 1;
  const int dv0 = dv_blk * 16;
  float* S_base = S_live_slot + (static_cast<int64_t>(h) * 64 + dv0) * 128;

  // Keep exact FP32 state S[16][128] in 8 registers/thread (warp owns rows 2*warp, 2*warp+1).
  const int sr_r0 = 2 * warp;
  const int sr_r1 = sr_r0 + 1;
  float4 s_r0 = *reinterpret_cast<const float4*>(S_base + sr_r0 * 128 + lane * 4);
  float4 s_r1 = *reinterpret_cast<const float4*>(S_base + sr_r1 * 128 + lane * 4);

  auto issue_chunk = [&](int ci, int buf) {
    const float* cws = ws + (static_cast<size_t>(h) * n_chunks + ci) * kWyChunkFloats;
    const uint4* wsrc = reinterpret_cast<const uint4*>(cws + kWyOffW_f);
#pragma unroll
    for (int idx = tid; idx < kWyC * 16; idx += 256) {
      const int row = idx >> 4;
      const int c8 = idx & 15;
      vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.w_h[buf][row]) + (c8 ^ (row & 7)), wsrc + idx);
    }
    const uint4* qsrc = reinterpret_cast<const uint4*>(cws + kWyOffQ_f);
    {
      const int row = tid >> 4;
      const int c8 = tid & 15;
      vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.Q_h[buf][row]) + (c8 ^ (row & 7)), qsrc + tid);
    }
    const uint4* asrc = reinterpret_cast<const uint4*>(cws + kWyOffAqk);
    if (tid < (kWyM * kWyC) / 4) {
      vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(&sm.A_sm[buf][0][0]) + tid, asrc + tid);
    }
    const uint4* usrc_base = reinterpret_cast<const uint4*>(cws + kWyOffU + dv0);
    if (tid < kWyC * 4) {
      const int urow = tid >> 2;
      const int uc4 = tid & 3;
      vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.U_sm[buf][urow]) + uc4, usrc_base + urow * 16 + uc4);
    }
    const uint4* ksrc = reinterpret_cast<const uint4*>(cws + kWyOffKt_f);
#pragma unroll
    for (int idx = tid; idx < 128 * 6; idx += 256) {
      const int k = idx / 6;
      const int c8 = idx - k * 6;
      vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.kt_h[buf][k]) + c8, ksrc + idx);
    }
    vx::gpu::cp_async_commit();
  };

  // Prologue: start async DMA for chunk 0!
  issue_chunk(0, 0);

  for (int c = 0; c < n_chunks; ++c) {
    const int cur = c & 1;
    const int t0 = c * kWyM;
    const int m_valid = min(kWyM, T - t0);
    const float* chunk_ws = ws + (static_cast<size_t>(h) * n_chunks + c) * kWyChunkFloats;

    // 1. Reduce S max + kick off async DMA for chunk c+1 into `cur ^ 1` (100% overlapped with chunk c compute!).
    float mx = fmaxf(fmaxf(fmaxf(fabsf(s_r0.x), fabsf(s_r0.y)), fmaxf(fabsf(s_r0.z), fabsf(s_r0.w))),
                     fmaxf(fmaxf(fabsf(s_r1.x), fabsf(s_r1.y)), fmaxf(fabsf(s_r1.z), fabsf(s_r1.w))));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    if (lane == 0) sm.sh_max[warp] = mx;

    if (c + 1 < n_chunks) {
      issue_chunk(c + 1, cur ^ 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();  // Barrier 1: sh_max[0..7] + chunk c SMEM tiles are ALL ready!

    float gm = fmaxf(fmaxf(fmaxf(sm.sh_max[0], sm.sh_max[1]), fmaxf(sm.sh_max[2], sm.sh_max[3])),
                     fmaxf(fmaxf(sm.sh_max[4], sm.sh_max[5]), fmaxf(sm.sh_max[6], sm.sh_max[7])));
    const float s_scale = (gm > 64.0f) ? (gm * (1.0f / 64.0f)) : 1.0f;
    const float s_inv = 1.0f / s_scale;
    {
      const __half2 h00 = __floats2half2_rn(s_r0.x * s_inv, s_r0.y * s_inv);
      const __half2 h01 = __floats2half2_rn(s_r0.z * s_inv, s_r0.w * s_inv);
      const int swz0 = ((lane_c8 ^ (sr_r0 & 7)) << 1) | lane_sub;
      reinterpret_cast<uint2*>(sm.S_h[sr_r0])[swz0] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h00), *reinterpret_cast<const uint32_t*>(&h01));
      const __half2 h10 = __floats2half2_rn(s_r1.x * s_inv, s_r1.y * s_inv);
      const __half2 h11 = __floats2half2_rn(s_r1.z * s_inv, s_r1.w * s_inv);
      const int swz1 = ((lane_c8 ^ (sr_r1 & 7)) << 1) | lane_sub;
      reinterpret_cast<uint2*>(sm.S_h[sr_r1])[swz1] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h10), *reinterpret_cast<const uint32_t*>(&h11));
    }
    __syncthreads();  // Barrier 2: S_h ready!

    // 2. Fused Delta[48][16] = U_sm[cur] - W[cur] @ S_h^T (warps 0..5, 0 global loads!) + O_inter (warps 6..7)
    //    AND fused in-register Delta max reduction!
    if (warp < 6) {
      const int ri = (warp >> 1) * 16;
      const int nj = (warp & 1) * 8;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8_swz128(sm.w_h[cur][ri], sm.S_h[nj], lane, d0, d1, d2, d3);
      const int r_lo = ri + g;
      const int r_hi = r_lo + 8;
      const int c0 = nj + 2 * t4;
      const int c1 = c0 + 1;
      const float v0 = sm.U_sm[cur][r_lo][c0] - d0 * s_scale;
      const float v1 = sm.U_sm[cur][r_lo][c1] - d1 * s_scale;
      const float v2 = sm.U_sm[cur][r_hi][c0] - d2 * s_scale;
      const float v3 = sm.U_sm[cur][r_hi][c1] - d3 * s_scale;
      sm.Delta[r_lo][c0] = v0;
      sm.Delta[r_lo][c1] = v1;
      sm.Delta[r_hi][c0] = v2;
      sm.Delta[r_hi][c1] = v3;
      float dmx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) dmx = fmaxf(dmx, __shfl_xor_sync(0xffffffffu, dmx, m));
      if (lane == 0) sm.sh_dmx[warp] = dmx;
    } else {
      const int nj = (warp - 6) * 8;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8_swz128(sm.Q_h[cur][0], sm.S_h[nj], lane, d0, d1, d2, d3);
      const int c0 = nj + 2 * t4;
      const int c1 = c0 + 1;
      sm.O_inter[g][c0] = d0 * s_scale;
      sm.O_inter[g][c1] = d1 * s_scale;
      sm.O_inter[g + 8][c0] = d2 * s_scale;
      sm.O_inter[g + 8][c1] = d3 * s_scale;
      if (lane == 0) sm.sh_dmx[warp] = 0.0f;
    }
    __syncthreads();  // Barrier 3: Delta, O_inter, sh_dmx ready!

    // 3. Emit Delta_T_h[16][56], emit u_out[m_valid][16], decay register state S (0 K_T global loads!).
    const float dgm = fmaxf(fmaxf(fmaxf(sm.sh_dmx[0], sm.sh_dmx[1]), fmaxf(sm.sh_dmx[2], sm.sh_dmx[3])),
                            fmaxf(sm.sh_dmx[4], sm.sh_dmx[5]));
    const float d_scale = (dgm > 64.0f) ? (dgm * (1.0f / 64.0f)) : 1.0f;
    const float d_inv = 1.0f / d_scale;
#pragma unroll
    for (int idx = tid; idx < kWyC * 16; idx += 256) {
      const int j = idx >> 4;
      const int c_loc = idx & 15;
      sm.Delta_T_h[c_loc][j] = __float2half_rn(sm.Delta[j][c_loc] * d_inv);
    }
    if (tid < m_valid * 16) {
      const int t = tid >> 4;
      const int c_loc = tid & 15;
      const float eg = __ldg(chunk_ws + kWyOffExpG + t);
      float o_intra = 0.0f;
      for (int ts = 0; ts <= t; ++ts) {
        const int j0 = ts * 3;
        o_intra = fmaf(sm.A_sm[cur][t][j0 + 0], sm.Delta[j0 + 0][c_loc], o_intra);
        o_intra = fmaf(sm.A_sm[cur][t][j0 + 1], sm.Delta[j0 + 1][c_loc], o_intra);
        o_intra = fmaf(sm.A_sm[cur][t][j0 + 2], sm.Delta[j0 + 2][c_loc], o_intra);
      }
      const float zv = __ldg(z_in + static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc);
      u_out[static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc] =
          fmaf(eg, sm.O_inter[t][c_loc], o_intra) * m5_silu(zv);
    }
    {
      const float eg_end = __ldg(chunk_ws + kWyOffExpEnd);
      s_r0.x *= eg_end; s_r0.y *= eg_end; s_r0.z *= eg_end; s_r0.w *= eg_end;
      s_r1.x *= eg_end; s_r1.y *= eg_end; s_r1.z *= eg_end; s_r1.w *= eg_end;
    }
    __syncthreads();  // Barrier 4: Delta_T_h ready!

    // 4. S_upd[16][128] = d_scale * (K_T[cur] @ Delta_T_h^T)^T (all 8 warps, kt_h already in SMEM!).
    {
      const int k_tile = warp * 16;
#pragma unroll
      for (int dv_sub = 0; dv_sub < 2; ++dv_sub) {
        const int nj = dv_sub * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        m5_warp_mma_16x8<kWyC>(sm.kt_h[cur][k_tile], kKtLd, sm.Delta_T_h[nj], kKtLd, lane, d0, d1, d2, d3);
        const int c0 = nj + 2 * t4;
        const int c1 = c0 + 1;
        sm.S_upd[c0][k_tile + g]     = d_scale * d0;
        sm.S_upd[c1][k_tile + g]     = d_scale * d1;
        sm.S_upd[c0][k_tile + g + 8] = d_scale * d2;
        sm.S_upd[c1][k_tile + g + 8] = d_scale * d3;
      }
    }
    __syncthreads();  // Barrier 5: S_upd ready & all warps finished reading `buf = cur`!
    {
      const float4 u0 = *reinterpret_cast<const float4*>(&sm.S_upd[sr_r0][lane * 4]);
      const float4 u1 = *reinterpret_cast<const float4*>(&sm.S_upd[sr_r1][lane * 4]);
      s_r0.x += u0.x; s_r0.y += u0.y; s_r0.z += u0.z; s_r0.w += u0.w;
      s_r1.x += u1.x; s_r1.y += u1.y; s_r1.z += u1.z; s_r1.w += u1.w;
    }
  }

  *reinterpret_cast<float4*>(S_base + sr_r0 * 128 + lane * 4) = s_r0;
  *reinterpret_cast<float4*>(S_base + sr_r1 * 128 + lane * 4) = s_r1;
#else
  (void)ws; (void)z_in; (void)T; (void)H_l; (void)n_chunks; (void)S_live_slot; (void)u_out;
#endif
}
__global__ void __launch_bounds__(256) m5_gdp_rms_norm_q8_kernel(
    float* M5_PDL_RESTRICT u_out, const float* __restrict__ ssm_norm,
    M5Q8Act32* __restrict__ out_q8, float rms_eps, int T, int H_l) {
  const int total = T * H_l;
  const int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int h = wid % H_l;

  m5_pdl_wait();

  float* row = u_out + static_cast<int64_t>(wid) * 64;
  const float* nw = ssm_norm + h * 64;
  const float u0 = row[lane];
  const float u1 = row[lane + 32];
  const float ss = m5_warp_sum(u0 * u0 + u1 * u1);
  const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_eps);
  const float y0 = u0 * inv * nw[lane];
  const float y1 = u1 * inv * nw[lane + 32];
  row[lane] = y0;
  row[lane + 32] = y1;

  if (out_q8) {
    auto emit_warp_q8 = [&](float v, M5Q8Act32* dst) {
      float mx = fabsf(v);
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
      const bool valid = (mx > 0.0f && isfinite(mx));
      const float d = valid ? (mx * (1.0f / 127.0f)) : 0.0f;
      const float qinv = valid ? (127.0f / mx) : 0.0f;
      const int qi = max(-127, min(127, __float2int_rn(v * qinv)));
      const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
      const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
      const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
      const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
      if ((lane & 3) == 0) dst->q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
      if (lane == 0) dst->d = d;
    };
    emit_warp_q8(y0, out_q8 + static_cast<int64_t>(wid) * 2 + 0);
    emit_warp_q8(y1, out_q8 + static_cast<int64_t>(wid) * 2 + 1);
  }
  m5_pdl_launch_dependents();
}

// Fast per-head Dv=64 RMSNorm in-place on u_out [T, H_l, 64] (1 warp per (t, h), 8 warps/CTA, Hopper PDL).
__global__ void __launch_bounds__(256) m5_gdp_rms_norm_kernel(
    float* M5_PDL_RESTRICT u_out, const float* __restrict__ ssm_norm, float rms_eps, int T, int H_l) {
  const int total = T * H_l;
  const int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) {
    m5_pdl_launch_dependents();
    return;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int h = wid % H_l;
  m5_pdl_wait();
  float* row = u_out + static_cast<int64_t>(wid) * 64;
  const float* nw = ssm_norm + h * 64;
  const float u0 = row[lane];
  const float u1 = row[lane + 32];
  const float ss = m5_warp_sum(u0 * u0 + u1 * u1);
  const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_eps);
  row[lane]      = u0 * inv * nw[lane];
  row[lane + 32] = u1 * inv * nw[lane + 32];
  m5_pdl_launch_dependents();
}

// ---- Sparse MQA (16Q/1KV, D=256, NoPE) + DSA Indexer (4H x 128D, topk=2048) ----
// Per-tensor KV format codes matching vx::KvMode: 0=F32, 1=F16, 2=Int8(scale/64 fp16), 3=Q4(NVFP4+E4M3 scale/16).
__host__ __device__ __forceinline__ int m5_kv_k_fmt(KvMode m) {
  if (m == KvMode::F32 || m == KvMode::K32V16) return 0;
  if (m == KvMode::Int8 || m == KvMode::K8V4) return 2;
  if (m == KvMode::Q4) return 3;
  return 1;
}

__host__ __device__ __forceinline__ int m5_kv_v_fmt(KvMode m) {
  if (m == KvMode::F32) return 0;
  if (m == KvMode::Int8 || m == KvMode::K16V8) return 2;
  if (m == KvMode::Q4 || m == KvMode::K8V4) return 3;
  return 1;
}

__device__ __forceinline__ float4 m5_kv_load_vec4(
    const void* pool, const void* scale_pool, int64_t row_idx, int c4, int fmt) {
  const int64_t off4 = row_idx * 64 + c4;
  if (fmt == 0) {
    return __ldg(reinterpret_cast<const float4*>(pool) + off4);
  }
  if (fmt == 1) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(pool) + off4);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  }
  if (fmt == 2) {
    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(pool) + off4);
    const float s_raw = __half2float(__ldg(reinterpret_cast<const __half*>(scale_pool) + row_idx * 4 + (c4 >> 4)));
    const float s = isfinite(s_raw) ? s_raw : 0.0f;
    return make_float4(static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * s,
                       static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * s,
                       static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * s,
                       static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * s);
  }
  // fmt == 3: NVFP4 (2 nibbles/byte -> 16-bit uint16_t holds 4 consecutive elements, E4M3 scale per 16 elements).
  const uint16_t b2 = __ldg(reinterpret_cast<const uint16_t*>(pool) + off4);
  const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(scale_pool) + row_idx * 16 + (c4 >> 2));
  const float s = vx::kern::kvq4_scale_f32(sb) * 16384.0f;
  return make_float4(vx::kern::kvq4_e2m1_val14(static_cast<uint32_t>(b2 & 0xFu)) * s,
                     vx::kern::kvq4_e2m1_val14(static_cast<uint32_t>((b2 >> 4) & 0xFu)) * s,
                     vx::kern::kvq4_e2m1_val14(static_cast<uint32_t>((b2 >> 8) & 0xFu)) * s,
                     vx::kern::kvq4_e2m1_val14(static_cast<uint32_t>((b2 >> 12) & 0xFu)) * s);
}

__global__ void __launch_bounds__(256) m5_kv_append_kernel(
    const float* M5_PDL_RESTRICT k_in, const float* M5_PDL_RESTRICT v_in, const float* M5_PDL_RESTRICT k_idx_in,
    void* __restrict__ kv_k_pool, void* __restrict__ kv_v_pool, void* __restrict__ idx_k_pool,
    void* __restrict__ kv_k_scale_pool, void* __restrict__ kv_v_scale_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int max_ctx, int n_kv_layers, int kv_l, int k_fmt, int v_fmt, bool idx_is_f32) {
  __shared__ float sh_buf[256];
  const int r = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);  // 0..255
  if (r >= R) return;
  const int slot = slot_ids[r];
  const int pos = pos_ids[r];
  if (pos < 0 || pos >= max_ctx) {
    m5_pdl_launch_dependents();
    return;
  }
  m5_pdl_wait();
  const int64_t row_idx = (static_cast<int64_t>(slot) * n_kv_layers + kv_l) * max_ctx + pos;
  const int64_t base_kv = row_idx * 256;
  const float kv = k_in[static_cast<int64_t>(r) * 256 + d];
  const float vv = v_in[static_cast<int64_t>(r) * 256 + d];

  if (k_fmt == 0) {
    static_cast<float*>(kv_k_pool)[base_kv + d] = kv;
  } else if (k_fmt == 1) {
    static_cast<__half*>(kv_k_pool)[base_kv + d] = __float2half_rn(kv);
  } else if (k_fmt == 2) {
    vx::kern::kvq8_store_row(static_cast<int8_t*>(kv_k_pool), static_cast<__half*>(kv_k_scale_pool), base_kv, kv, sh_buf);
  } else {
    const float k_rot = vx::kern::kvq4_hadamard256_block(kv, sh_buf, d);
    (void)vx::kern::kvq4_store_row_nohad(static_cast<uint8_t*>(kv_k_pool), static_cast<uint8_t*>(kv_k_scale_pool), base_kv, k_rot);
  }

  if (v_fmt == 0) {
    static_cast<float*>(kv_v_pool)[base_kv + d] = vv;
  } else if (v_fmt == 1) {
    static_cast<__half*>(kv_v_pool)[base_kv + d] = __float2half_rn(vv);
  } else if (v_fmt == 2) {
    vx::kern::kvq8_store_row(static_cast<int8_t*>(kv_v_pool), static_cast<__half*>(kv_v_scale_pool), base_kv, vv, sh_buf);
  } else {
    (void)vx::kern::kvq4_store_row_nohad(static_cast<uint8_t*>(kv_v_pool), static_cast<uint8_t*>(kv_v_scale_pool), base_kv, vv);
  }

  if (d < 128 && k_idx_in != nullptr && idx_k_pool != nullptr) {
    const int64_t base_ix = row_idx * 128;
    const float iv = k_idx_in[static_cast<int64_t>(r) * 128 + d];
    if (idx_is_f32) {
      static_cast<float*>(idx_k_pool)[base_ix + d] = iv;
    } else {
      static_cast<__half*>(idx_k_pool)[base_ix + d] = __float2half_rn(iv);
    }
  }
  m5_pdl_launch_dependents();
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  if (isnan(v)) v = -FLT_MAX;
  if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Parallel 256-thread descending histogram bucket finder (replaces 2048-iter serial tid==0 scan!).
// `n_bins` must be a multiple of 256 (2048 or 1024). Finds exact bin & remaining count deterministically.
__device__ __forceinline__ void m5_hist_find_bin_desc(
    const uint32_t* __restrict__ hist, int n_bins, int rem, int tid, int warp, int lane,
    uint32_t* sh_warp_sum, uint32_t& sh_out_bin, int& sh_out_rem) {
  const int per_t = n_bins >> 8;  // 8 for 2048, 4 for 1024
  const int b_hi = n_bins - 1 - tid * per_t;
  const int b_lo = b_hi - per_t + 1;
  uint32_t my_sum = 0u;
  for (int b = b_hi; b >= b_lo; --b) my_sum += hist[b];
  uint32_t w_incl = my_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, w_incl, off);
    if (lane >= off) w_incl += v;
  }
  if (lane == 31) sh_warp_sum[warp] = w_incl;
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = 0u;
    for (int w = 0; w < 8; ++w) {
      const uint32_t s = sh_warp_sum[w];
      sh_warp_sum[w] = acc;
      acc += s;
    }
    sh_out_bin = 0u;
    sh_out_rem = rem;
  }
  __syncthreads();
  const uint32_t excl = sh_warp_sum[warp] + (w_incl - my_sum);
  const uint32_t incl = excl + my_sum;
  const uint32_t urem = static_cast<uint32_t>(rem);
  if (excl < urem && incl >= urem) {
    int r_loc = rem - static_cast<int>(excl);
    for (int b = b_hi; b >= b_lo; --b) {
      const int c = static_cast<int>(hist[b]);
      if (c >= r_loc) {
        sh_out_bin = static_cast<uint32_t>(b);
        sh_out_rem = r_loc;
        break;
      }
      r_loc -= c;
    }
  }
  __syncthreads();
}

// Shared 256-thread parallel 11-11-10 radix top-k selector on precomputed ordered uint32 keys[0..kv_len).
// Uses uint4 vectorized loads + __match_any_sync warp-aggregated histograms (up to 32x fewer SMEM atomics!).
__device__ __forceinline__ void m5_dsa_radix_select_body(
    const uint32_t* __restrict__ keys, int kv_len, int topk, int tid, int warp, int lane,
    uint32_t* hist, uint32_t* sh_warp_sum, int* sh_warp_cnt,
    uint32_t& sh_b1, uint32_t& sh_b2, uint32_t& sh_b3, uint32_t& sh_thresh,
    int& sh_rem, int& sh_out_cnt, int& sh_eq_cnt, int32_t* __restrict__ out) {
  auto warp_hist_add = [&](bool match, uint32_t bin) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const uint32_t active = __ballot_sync(0xffffffffu, match);
    if (!match) return;
    const uint32_t same = __match_any_sync(active, bin);
    if (lane == (__ffs(static_cast<int>(same)) - 1)) {
      atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(same)));
    }
#else
    if (match) atomicAdd(&hist[bin], 1u);
#endif
  };
  const bool align16 = ((reinterpret_cast<uintptr_t>(keys) & 15u) == 0u);
  const int n4 = kv_len >> 2;
  const int stride4 = (n4 + 255) & ~255;
  const int stride1 = (kv_len + 255) & ~255;
  const uint4* keys4 = reinterpret_cast<const uint4*>(keys);

  // Pass 1: top 11 bits (31..21) — vectorized uint4 + warp-aggregated histogram!
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  if (align16) {
    for (int i = tid; i < stride4; i += 256) {
      if (i < n4) {
        const uint4 v = __ldg(keys4 + i);
        warp_hist_add(true, v.x >> 21);
        warp_hist_add(true, v.y >> 21);
        warp_hist_add(true, v.z >> 21);
        warp_hist_add(true, v.w >> 21);
      } else {
        warp_hist_add(false, 0u);
        warp_hist_add(false, 0u);
        warp_hist_add(false, 0u);
        warp_hist_add(false, 0u);
      }
    }
    for (int s = (n4 << 2) + tid; s < kv_len; s += 256) atomicAdd(&hist[keys[s] >> 21], 1u);
  } else {
    for (int s = tid; s < stride1; s += 256) {
      const bool ok = (s < kv_len);
      warp_hist_add(ok, ok ? (keys[s] >> 21) : 0u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, topk, tid, warp, lane, sh_warp_sum, sh_b1, sh_rem);
  const uint32_t b1 = sh_b1;

  // Pass 2: middle 11 bits (20..10) — vectorized uint4 + warp-aggregated histogram!
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  if (align16) {
    for (int i = tid; i < stride4; i += 256) {
      if (i < n4) {
        const uint4 v = __ldg(keys4 + i);
        warp_hist_add((v.x >> 21) == b1, (v.x >> 10) & 2047u);
        warp_hist_add((v.y >> 21) == b1, (v.y >> 10) & 2047u);
        warp_hist_add((v.z >> 21) == b1, (v.z >> 10) & 2047u);
        warp_hist_add((v.w >> 21) == b1, (v.w >> 10) & 2047u);
      } else {
        warp_hist_add(false, 0u);
        warp_hist_add(false, 0u);
        warp_hist_add(false, 0u);
        warp_hist_add(false, 0u);
      }
    }
    for (int s = (n4 << 2) + tid; s < kv_len; s += 256) {
      const uint32_t k = keys[s];
      if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047u], 1u);
    }
  } else {
    for (int s = tid; s < stride1; s += 256) {
      const bool ok = (s < kv_len);
      const uint32_t k = ok ? keys[s] : 0u;
      warp_hist_add(ok && ((k >> 21) == b1), (k >> 10) & 2047u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, sh_rem, tid, warp, lane, sh_warp_sum, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;

  // Pass 3: low 10 bits (9..0) — vectorized uint4 + warp-aggregated histogram!
  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  if (align16) {
    for (int i = tid; i < stride4; i += 256) {
      if (i < n4) {
        const uint4 v = __ldg(keys4 + i);
        warp_hist_add((v.x >> 10) == b12, v.x & 1023u);
        warp_hist_add((v.y >> 10) == b12, v.y & 1023u);
        warp_hist_add((v.z >> 10) == b12, v.z & 1023u);
        warp_hist_add((v.w >> 10) == b12, v.w & 1023u);
      } else {
        warp_hist_add(false, 0u);
        warp_hist_add(false, 0u);
        warp_hist_add(false, 0u);
        warp_hist_add(false, 0u);
      }
    }
    for (int s = (n4 << 2) + tid; s < kv_len; s += 256) {
      const uint32_t k = keys[s];
      if ((k >> 10) == b12) atomicAdd(&hist[k & 1023u], 1u);
    }
  } else {
    for (int s = tid; s < stride1; s += 256) {
      const bool ok = (s < kv_len);
      const uint32_t k = ok ? keys[s] : 0u;
      warp_hist_add(ok && ((k >> 10) == b12), k & 1023u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 1024, sh_rem, tid, warp, lane, sh_warp_sum, sh_b3, sh_rem);
  if (tid == 0) {
    sh_thresh = (b12 << 10) | sh_b3;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  // Emit all strictly-greater positions first in exact ascending index order (deterministic, zero atomicAdd).
  for (int base = 0; base < kv_len; base += 256) {
    const int s = base + tid;
    const bool gt = (s < kv_len) && (keys[s] > thresh);
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int lane_rank = __popc(mask & ((1u << lane) - 1u));
    const int dst_i = sh_out_cnt + w_off + lane_rank;
    if (gt && dst_i < topk) out[dst_i] = s;
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_out_cnt += tot_chunk;
    }
    __syncthreads();
  }

  // Emit the first `need_eq` positions with key == thresh in exact ascending index order.
  for (int base = 0; base < kv_len; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int s = base + tid;
    const bool eq = (s < kv_len) && (keys[s] == thresh);
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int lane_rank = __popc(mask & ((1u << lane) - 1u));
    const int eq_idx = sh_eq_cnt + w_off + lane_rank;
    if (eq && eq_idx < need_eq) {
      const int dst_i = sh_out_cnt + eq_idx;
      if (dst_i < topk) out[dst_i] = s;
    }
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_eq_cnt += tot_chunk;
    }
    __syncthreads();
  }
}

// Native Ampere sm_80+ mma.m16n8k16 16x64 Tiled DSA Indexer Prefill Scorer (16 queries x 64 keys share 16 KB K tile!).
// Supports IDX_H == 4 (Nano-95B, 32 KB dynamic SMEM) and IDX_H == 8 (Flash-422B, 48 KB dynamic SMEM -> 2 CTAs/SM on sm_86!).
template <int IDX_H>
__global__ void __launch_bounds__(256) m5_dsa_score_prefill_tc_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    const __half* __restrict__ idx_k_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int max_ctx, int score_stride, int n_kv_layers, int kv_l, int topk, int k_splits,
    float* __restrict__ scores_scratch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  extern __shared__ __half sm_dsa_dyn[];
  __half (*q_h)[128] = reinterpret_cast<__half (*)[128]>(sm_dsa_dyn);                      // [IDX_H * 16][128]
  __half (*k_h)[128] = reinterpret_cast<__half (*)[128]>(sm_dsa_dyn + IDX_H * 16 * 128);   // [64][128]
  __shared__ float w_sm[16][IDX_H];
  __shared__ int32_t pos_sm[16];

  const int r0 = static_cast<int>(blockIdx.x) * 16;
  if (r0 >= R) return;
  const int nr = min(16, R - r0);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  if (tid < 16) {
    pos_sm[tid] = (tid < nr) ? pos_ids[r0 + tid] : -1;
  }
  __syncthreads();

  int tile_max_kv = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (i < nr) tile_max_kv = max(tile_max_kv, pos_sm[i] + 1);
  }
  if (tile_max_kv <= topk) return;

  const int k_tiles_tot = (tile_max_kv + 63) >> 6;
  const int ks = static_cast<int>(blockIdx.y);
  const int kt_beg = (k_tiles_tot * ks) / k_splits;
  const int kt_end = (k_tiles_tot * (ks + 1)) / k_splits;
  if (kt_beg >= kt_end) return;

  const float kWScale = rsqrtf(static_cast<float>(IDX_H * 128));
  if (tid < 16 * IDX_H) {
    const int qt = tid / IDX_H;
    const int ih = tid - qt * IDX_H;
    w_sm[qt][ih] = (qt < nr) ? (w_idx[static_cast<int64_t>(r0 + qt) * IDX_H + ih] * kWScale) : 0.0f;
  }

  for (int idx = tid; idx < IDX_H * 16 * 32; idx += 256) {
    const int row = idx >> 5;
    const int c4 = idx & 31;
    const int qt = row / IDX_H;
    const int ih = row - qt * IDX_H;
    uint2 pk = make_uint2(0u, 0u);
    if (qt < nr) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(
          q_idx + (static_cast<int64_t>(r0 + qt) * IDX_H + ih) * 128) + c4);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    const int dst_row = ih * 16 + qt;
    const int swz_u2 = (((c4 >> 1) ^ (dst_row & 7)) << 1) | (c4 & 1);
    reinterpret_cast<uint2*>(q_h[dst_row])[swz_u2] = pk;
  }
  __syncthreads();

  const int slot = slot_ids[r0];
  const int64_t pool_base = (static_cast<int64_t>(slot) * n_kv_layers + kv_l) * max_ctx * 128;
  const uint4* k_pool4 = reinterpret_cast<const uint4*>(idx_k_pool + pool_base);

  const int r_lo = g;
  const int r_hi = g + 8;
  const int c_loc0 = warp * 8 + 2 * t4;
  const int c_loc1 = c_loc0 + 1;

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const int s0 = kt << 6;
    const int klen = min(64, tile_max_kv - s0);
    // Load K_TILE=64 x 128 FP16 = 1024 uint4s into XOR-swizzled k_h (0-bank-conflict ldmatrix, 0 extra SMEM!).
    for (int idx = tid; idx < 64 * 16; idx += 256) {
      const int j = idx >> 4;
      const int c8 = idx & 15;
      reinterpret_cast<uint4*>(k_h[j])[c8 ^ (j & 7)] =
          (j < klen) ? __ldg(k_pool4 + static_cast<int64_t>(s0 + j) * 16 + c8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
#pragma unroll
    for (int ih = 0; ih < IDX_H; ++ih) {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8_swz128(q_h[ih * 16], k_h[warp * 8], lane, d0, d1, d2, d3);
      const float w_lo = w_sm[r_lo][ih];
      const float w_hi = w_sm[r_hi][ih];
      tot0 = fmaf(w_lo, fmaxf(0.0f, d0), tot0);
      tot1 = fmaf(w_lo, fmaxf(0.0f, d1), tot1);
      tot2 = fmaf(w_hi, fmaxf(0.0f, d2), tot2);
      tot3 = fmaf(w_hi, fmaxf(0.0f, d3), tot3);
    }

    auto emit_sc = [&](int r_loc, int c_loc, float val) {
      if (r_loc < nr && c_loc < klen) {
        const int pos_r = pos_sm[r_loc];
        const int s_glob = s0 + c_loc;
        if (pos_r + 1 > topk && s_glob <= pos_r) {
          uint32_t* keys_r = reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r0 + r_loc) * score_stride);
          keys_r[s_glob] = float_to_ordered_u32(val);
        }
      }
    };
    emit_sc(r_lo, c_loc0, tot0);
    emit_sc(r_lo, c_loc1, tot1);
    emit_sc(r_hi, c_loc0, tot2);
    emit_sc(r_hi, c_loc1, tot3);
    __syncthreads();
  }
#else
  (void)q_idx; (void)w_idx; (void)idx_k_pool; (void)slot_ids; (void)pos_ids;
  (void)R; (void)max_ctx; (void)score_stride; (void)n_kv_layers; (void)kv_l;
  (void)topk; (void)k_splits; (void)scores_scratch;
#endif
}


__global__ void __launch_bounds__(256) m5_dsa_radix_select_kernel(
    const int32_t* __restrict__ pos_ids, int R, int score_stride, int topk,
    const float* __restrict__ scores_scratch, int32_t* __restrict__ idx_out) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sh_warp_sum[8];
  __shared__ uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ int sh_rem, sh_out_cnt, sh_eq_cnt;
  __shared__ int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int kv_len = pos_ids[r] + 1;
  if (kv_len <= topk || kv_len > score_stride) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t* keys = reinterpret_cast<const uint32_t*>(scores_scratch + static_cast<int64_t>(r) * score_stride);
  int32_t* out = idx_out + static_cast<int64_t>(r) * topk;
  m5_dsa_radix_select_body(keys, kv_len, topk, tid, warp, lane, hist, sh_warp_sum, sh_warp_cnt,
                           sh_b1, sh_b2, sh_b3, sh_thresh, sh_rem, sh_out_cnt, sh_eq_cnt, out);
}

constexpr int kSelSplits = 64;
constexpr int kSelRow = 2048 + 2048 + 1024 + 2 * kSelSplits;   // u32 per row: 3 histograms, {gt, eq} count per split

// Split decode DSA selection: the passes of m5_dsa_radix_select_body, one launch per pass, each row spread over
// kSelSplits blocks. STAGE 0..2 fill histogram STAGE, 3 counts per split, 4 emits in the same order as the single block.
template <int STAGE>
__global__ void __launch_bounds__(256) m5_dsa_select_split_kernel(
    const int32_t* __restrict__ pos_ids, int R, int stride, int topk,
    const uint32_t* __restrict__ keys_all, uint32_t* __restrict__ ws, int32_t* __restrict__ idx_out) {
  __shared__ uint32_t hist[2048], sh_warp_sum[8], sh_bin;
  __shared__ int sh_rem, sh_warp_cnt[8], sh_gt, sh_eq;
  const int r = static_cast<int>(blockIdx.y), sp = static_cast<int>(blockIdx.x);
  const int kv_len = pos_ids[r] + 1;
  if (r >= R || kv_len <= topk || kv_len > stride) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const uint32_t* keys = keys_all + static_cast<int64_t>(r) * stride;
  uint32_t* W = ws + static_cast<int64_t>(r) * kSelRow;
  uint32_t* cnt = W + 5120;
  const int per = ((kv_len + kSelSplits - 1) / kSelSplits + 7) & ~7;
  const int s0 = sp * per, s1 = min(kv_len, s0 + per);

  // Prefix (and remaining rank) fixed by the finished histograms; every block derives the same values.
  uint32_t pre = 0u;
  int rem = topk;
  for (int j = 0; j < min(STAGE, 3); ++j) {
    const int nb = j < 2 ? 2048 : 1024;
    for (int i = tid; i < nb; i += 256) hist[i] = W[2048 * j + i];
    __syncthreads();
    m5_hist_find_bin_desc(hist, nb, rem, tid, warp, lane, sh_warp_sum, sh_bin, sh_rem);
    pre = (pre << (j < 2 ? 11 : 10)) | sh_bin;
    rem = sh_rem;
    __syncthreads();
  }
  if constexpr (STAGE < 3) {
    constexpr int kShift = STAGE == 0 ? 21 : (STAGE == 1 ? 10 : 0), kBins = STAGE < 2 ? 2048 : 1024;
    for (int i = tid; i < kBins; i += 256) hist[i] = 0u;
    __syncthreads();
    for (int s = s0 + tid; s < s1; s += 256) {
      const uint32_t k = keys[s];
      if (STAGE == 0 || (k >> (STAGE == 1 ? 21 : 10)) == pre) atomicAdd(&hist[(k >> kShift) & (kBins - 1)], 1u);
    }
    __syncthreads();
    for (int i = tid; i < kBins; i += 256) if (hist[i]) atomicAdd(&W[2048 * STAGE + i], hist[i]);
  } else if constexpr (STAGE == 3) {
    int gt = 0, eq = 0;
    for (int s = s0 + tid; s < s1; s += 256) { gt += keys[s] > pre; eq += keys[s] == pre; }
    if (gt) atomicAdd(&cnt[2 * sp], static_cast<uint32_t>(gt));
    if (eq) atomicAdd(&cnt[2 * sp + 1], static_cast<uint32_t>(eq));
  } else {
    if (tid == 0) {
      int g = 0, e = 0;
      for (int i = 0; i < sp; ++i) { g += cnt[2 * i]; e += cnt[2 * i + 1]; }
      sh_gt = g;
      sh_eq = topk - rem + e;   // topk - rem = keys above the threshold in the whole row; ties follow them
    }
    __syncthreads();
    int32_t* out = idx_out + static_cast<int64_t>(r) * topk;
    auto emit = [&](bool hit, int s, int& sh_base) {   // ascending index order inside the split
      const uint32_t m = __ballot_sync(0xffffffffu, hit);
      if (lane == 0) sh_warp_cnt[warp] = __popc(m);
      __syncthreads();
      int off = sh_base;
      for (int w = 0; w < warp; ++w) off += sh_warp_cnt[w];
      const int dst = off + __popc(m & ((1u << lane) - 1u));
      if (hit && dst < topk) out[dst] = s;
      __syncthreads();
      if (tid == 0) for (int w = 0; w < 8; ++w) sh_base += sh_warp_cnt[w];
      __syncthreads();
    };
    for (int b = s0; b < s1; b += 256) {
      const int s = b + tid;
      const uint32_t k = s < s1 ? keys[s] : 0u;
      emit(s < s1 && k > pre, s, sh_gt);
      emit(s < s1 && k == pre, s, sh_eq);
    }
  }
}

// Split decode DSA scorer: same per-position arithmetic as m5_dsa_topk_kernel (bit-identical keys), but the
// positions of one row are spread over n_splits blocks instead of one block (= one SM) scanning the whole context.
// Grid (n_splits, R) is fixed at launch, the range comes from pos_ids on the device -> CUDA-graph safe.
__global__ void __launch_bounds__(256) m5_dsa_score_split_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    const void* __restrict__ idx_k_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int max_ctx, int n_kv_layers, int kv_l, int idx_H, int idx_D, int topk, int n_splits,
    bool kv_is_f32, float* __restrict__ scores_scratch) {
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R) return;
  const int kv_len = pos_ids[r] + 1;
  if (kv_len <= topk || kv_len > max_ctx) return;
  const int per = ((kv_len + n_splits - 1) / n_splits + 7) & ~7;
  const int s0 = static_cast<int>(blockIdx.x) * per;
  const int s1 = min(kv_len, s0 + per);
  if (s0 >= s1) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int kH = 4, kD = 128;
  // idx_H * idx_D must stay run-time values: a folded rsqrtf(512) rounds differently from the device instruction.
  const float w_scale = rsqrtf(static_cast<float>(idx_H * idx_D));
  const float* qr = q_idx + static_cast<int64_t>(r) * kH * kD + lane * 4;
  const float4 q0 = make_float4(qr[0], qr[1], qr[2], qr[3]);
  const float4 q1 = make_float4(qr[128], qr[129], qr[130], qr[131]);
  const float4 q2 = make_float4(qr[256], qr[257], qr[258], qr[259]);
  const float4 q3 = make_float4(qr[384], qr[385], qr[386], qr[387]);
  const float* wr = w_idx + static_cast<int64_t>(r) * kH;
  const float w0 = wr[0] * w_scale, w1 = wr[1] * w_scale, w2 = wr[2] * w_scale, w3 = wr[3] * w_scale;
  uint32_t* keys = reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r) * max_ctx);
  const int64_t pool_base = (static_cast<int64_t>(slot_ids[r]) * n_kv_layers + kv_l) * max_ctx * 128;
  for (int s = s0 + warp; s < s1; s += 8) {
    float k0, k1, k2, k3;
    const int64_t koff = pool_base + static_cast<int64_t>(s) * 128 + lane * 4;
    if (kv_is_f32) {
      const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(idx_k_pool) + koff));
      k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
    } else {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(idx_k_pool) + koff));
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
    }
    const float d0 = m5_warp_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
    const float d1 = m5_warp_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
    const float d2 = m5_warp_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
    const float d3 = m5_warp_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
    if (lane == 0) {
      const float total = fmaf(w0, fmaxf(0.0f, d0),
                          fmaf(w1, fmaxf(0.0f, d1),
                          fmaf(w2, fmaxf(0.0f, d2), w3 * fmaxf(0.0f, d3))));
      keys[s] = float_to_ordered_u32(total);
    }
  }
}

// Computes exact DSA scores and selects exact top-k positions (deterministic lowest-index tie-break)
// using register-cached idx_H==4 scoring + 256-thread parallel 11-11-10 radix histogram in 8 KB SMEM!
__global__ void __launch_bounds__(256) m5_dsa_topk_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    const void* __restrict__ idx_k_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int max_ctx, int n_kv_layers, int kv_l, int idx_H, int idx_D, int topk,
    bool kv_is_f32, float* __restrict__ scores_scratch, int32_t* __restrict__ idx_out) {
  __shared__ uint32_t hist[2048];
  __shared__ alignas(16) float q_sm[8][128];
  __shared__ float w_sm[8];
  __shared__ uint32_t sh_warp_sum[8];
  __shared__ uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ int sh_rem, sh_out_cnt, sh_eq_cnt;
  __shared__ int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int pos = pos_ids[r];
  if (pos < 0 || pos >= max_ctx) return;
  const int kv_len = pos + 1;
  if (kv_len <= topk) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = slot_ids[r];

  // Load q_idx [idx_H, 128] and w_idx [idx_H] (pre-scaled by 1/sqrt(idx_H * idx_D)).
  const float w_scale = rsqrtf(static_cast<float>(idx_H * idx_D));
  for (int i = tid; i < idx_H * idx_D; i += 256) {
    q_sm[i / idx_D][i % idx_D] = q_idx[static_cast<int64_t>(r) * idx_H * idx_D + i];
  }
  if (tid < idx_H) w_sm[tid] = w_idx[static_cast<int64_t>(r) * idx_H + tid] * w_scale;
  __syncthreads();

  // Compute ordered-uint32 score[s] directly into scores_scratch (eliminates 4x float_to_ordered_u32!).
  uint32_t* keys = reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r) * max_ctx);
  const int64_t pool_base = (static_cast<int64_t>(slot) * n_kv_layers + kv_l) * max_ctx * 128;

  if (idx_H == 4) {
    const float4 q0 = *reinterpret_cast<const float4*>(q_sm[0] + lane * 4);
    const float4 q1 = *reinterpret_cast<const float4*>(q_sm[1] + lane * 4);
    const float4 q2 = *reinterpret_cast<const float4*>(q_sm[2] + lane * 4);
    const float4 q3 = *reinterpret_cast<const float4*>(q_sm[3] + lane * 4);
    const float w0 = w_sm[0], w1 = w_sm[1], w2 = w_sm[2], w3 = w_sm[3];
    for (int s = warp; s < kv_len; s += 8) {
      float k0, k1, k2, k3;
      const int64_t koff = pool_base + static_cast<int64_t>(s) * 128 + lane * 4;
      if (kv_is_f32) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(idx_k_pool) + koff));
        k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
      } else {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(idx_k_pool) + koff));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
      }
      const float d0 = m5_warp_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
      const float d1 = m5_warp_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
      const float d2 = m5_warp_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
      const float d3 = m5_warp_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
      if (lane == 0) {
        const float total = fmaf(w0, fmaxf(0.0f, d0),
                            fmaf(w1, fmaxf(0.0f, d1),
                            fmaf(w2, fmaxf(0.0f, d2), w3 * fmaxf(0.0f, d3))));
        keys[s] = float_to_ordered_u32(total);
      }
    }
  } else if (idx_H == 8) {
    float4 qr[8];
    float wr[8];
#pragma unroll
    for (int ih = 0; ih < 8; ++ih) {
      qr[ih] = *reinterpret_cast<const float4*>(q_sm[ih] + lane * 4);
      wr[ih] = w_sm[ih];
    }
    for (int s = warp; s < kv_len; s += 8) {
      float k0, k1, k2, k3;
      const int64_t koff = pool_base + static_cast<int64_t>(s) * 128 + lane * 4;
      if (kv_is_f32) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(idx_k_pool) + koff));
        k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
      } else {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(idx_k_pool) + koff));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
      }
      float total = 0.0f;
#pragma unroll
      for (int ih = 0; ih < 8; ++ih) {
        const float dot = m5_warp_sum(fmaf(qr[ih].x, k0, fmaf(qr[ih].y, k1, fmaf(qr[ih].z, k2, qr[ih].w * k3))));
        total = fmaf(wr[ih], fmaxf(0.0f, dot), total);
      }
      if (lane == 0) keys[s] = float_to_ordered_u32(total);
    }
  } else {
    for (int s = warp; s < kv_len; s += 8) {
      float k0, k1, k2, k3;
      const int64_t koff = pool_base + static_cast<int64_t>(s) * 128 + lane * 4;
      if (kv_is_f32) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(idx_k_pool) + koff));
        k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
      } else {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(idx_k_pool) + koff));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
      }
      float total = 0.0f;
      for (int ih = 0; ih < idx_H; ++ih) {
        const float4 qv = *reinterpret_cast<const float4*>(q_sm[ih] + lane * 4);
        const float dot = m5_warp_sum(qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3);
        total = fmaf(w_sm[ih], fmaxf(0.0f, dot), total);
      }
      if (lane == 0) keys[s] = float_to_ordered_u32(total);
    }
  }
  __syncthreads();

  int32_t* out = idx_out + static_cast<int64_t>(r) * topk;
  m5_dsa_radix_select_body(keys, kv_len, topk, tid, warp, lane, hist, sh_warp_sum, sh_warp_cnt,
                           sh_b1, sh_b2, sh_b3, sh_thresh, sh_rem, sh_out_cnt, sh_eq_cnt, out);
}

// Split-KV MQA FlashDecoding kernel (q_grp <= 8 warps share cooperative K/V tile loads in SMEM across all 7 KvModes!).
// Grid: (n_splits, R, ceil(Q_l / q_grp)), Block: q_grp * 32 (<= 256 threads for sm_80/sm_86 occupancy & register safety on Q_l=32!).
__global__ void __launch_bounds__(256) m5_mqa_decode_split_kernel(
    const float* __restrict__ q_in, const void* __restrict__ kv_k_pool, const void* __restrict__ kv_v_pool,
    const void* __restrict__ kv_k_scale_pool, const void* __restrict__ kv_v_scale_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_idx, int topk,
    int R, int Q_l, int q_grp, int max_ctx, int n_kv_layers, int kv_l, int n_splits,
    int k_fmt, int v_fmt, float* __restrict__ split_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) float k_sm[kTile * 256];  // 16 KB
  __shared__ alignas(16) float v_sm[kTile * 256];  // 16 KB

  const int sp = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || sp >= n_splits) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int qh = static_cast<int>(blockIdx.z) * q_grp + (tid >> 5);
  const int lane = tid & 31;
  const bool active_qh = (qh < Q_l);

  const int slot = slot_ids[r];
  const int pos_r = pos_ids[r];
  const int kv_len = (pos_r < 0) ? 0 : min(pos_r + 1, max_ctx);
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;

  const int per_sp = (eff_len + n_splits - 1) / n_splits;
  const int s_beg = sp * per_sp;
  const int s_end = min(eff_len, s_beg + per_sp);

  float* sp_dst = active_qh
                      ? (split_out + (static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + qh) * 258)
                      : nullptr;
  if (s_beg >= s_end) {
    if (active_qh && lane == 0) {
      sp_dst[256] = -FLT_MAX;
      sp_dst[257] = 0.0f;
    }
    return;
  }

  // Load Q[qh][0..255] into 8 registers per lane (rotate with orthonormal H_256 when K is NVFP4 Q4!).
  float q_reg[8];
  if (active_qh) {
    const float* qr = q_in + (static_cast<int64_t>(r) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
    if (k_fmt == 3) {
      vx::kern::kvq4_hadamard256_warp8(q_reg, lane);
    }
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

  const int64_t layer_row_base = (static_cast<int64_t>(slot) * n_kv_layers + kv_l) * max_ctx;
  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(r) * topk) : nullptr;

  for (int s0 = s_beg; s0 < s_end; s0 += kTile) {
    const int tlen = min(kTile, s_end - s0);
    float4* k_sm4 = reinterpret_cast<float4*>(k_sm);
    float4* v_sm4 = reinterpret_cast<float4*>(v_sm);
    for (int idx = tid; idx < tlen * 64; idx += nthreads) {
      const int j = idx >> 6;
      const int c4 = idx & 63;
      const int raw_pos = use_sparse ? row_idx[s0 + j] : (s0 + j);
      const int pos = min(max(raw_pos, 0), max_ctx - 1);
      const int64_t r_idx = layer_row_base + pos;
      k_sm4[idx] = m5_kv_load_vec4(kv_k_pool, kv_k_scale_pool, r_idx, c4, k_fmt);
      v_sm4[idx] = m5_kv_load_vec4(kv_v_pool, kv_v_scale_pool, r_idx, c4, v_fmt);
    }
    __syncthreads();

    if (active_qh) {
      for (int j = 0; j < tlen; ++j) {
        const float* kj = k_sm + j * 256 + lane * 8;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(q_reg[k], kj[k], dot);
        const float sc = m5_warp_sum(dot) * kScale;
        const float m_new = fmaxf(m_val, sc);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
        const float pv = expf(sc - m_new);
        l_val = l_val * alpha + pv;
        const float* vj = v_sm + j * 256 + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[k] = fmaf(pv, vj[k], o_acc[k] * alpha);
        m_val = m_new;
      }
    }
    __syncthreads();
  }

  if (active_qh) {
#pragma unroll
    for (int k = 0; k < 8; ++k) sp_dst[lane * 8 + k] = o_acc[k];
    if (lane == 0) {
      sp_dst[256] = m_val;
      sp_dst[257] = l_val;
    }
  }
}

__global__ void __launch_bounds__(256) m5_mqa_decode_reduce_kernel(
    const float* M5_PDL_RESTRICT split_out, int R, int Q_l, int n_splits, float* __restrict__ attn_out) {
  const int qh = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);  // 0..255
  if (r >= R || qh >= Q_l) return;
  m5_pdl_wait();

  float m_all = -FLT_MAX;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float ms = split_out[(static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + qh) * 258 + 256];
    m_all = fmaxf(m_all, ms);
  }
  float num = 0.0f, den = 0.0f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float* sp_ptr = split_out + (static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + qh) * 258;
    const float ls = sp_ptr[257];
    if (ls > 0.0f) {
      const float w = expf(sp_ptr[256] - m_all);
      num = fmaf(w, sp_ptr[d], num);
      den = fmaf(w, ls, den);
    }
  }
  attn_out[(static_cast<int64_t>(r) * Q_l + qh) * 256 + d] = (den > 0.0f) ? (num / den) : 0.0f;
  m5_pdl_launch_dependents();
}

// High-occupancy FP16-SMEM 2-way split-J Sparse MQA Prefill kernel (Q_l <= 4, KvMode::F16, 0B stack!).
// Native Ampere sm_80+ FP16 Tensor Core FlashAttention-2 MQA Prefill (KvMode::F16, Q_l <= 16, Dense & Sparse!).
// Packs all Q_l heads of 1 token (or q_tile = 16/Q_l tokens when dense & Q_l <= 8) into M=16 of mma.m16n8k16:
//   - Q_sm[16][256] (8 KB) + KV_sm[64][256] (32 KB, shared for K then V with 32/32 conflict-free XOR swizzle)
//   - S_sm[16][64] (4 KB) + P_sm[16][64] (2 KB) -> 46.5 KB static SMEM (2 CTAs/SM on sm_86, 3 on sm_80)
//   - Overlaps cp.async.cg.16B V-tile DMA with 256-thread parallel online softmax; ldmatrix.x2.trans on row-major V!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void m5_tc_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
  vx::gpu::cp_async_cg_16B_pred(smem_ptr, gmem_ptr, src_bytes != 0);
}

__device__ __forceinline__ void m5_tc_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

__device__ __forceinline__ void m5_tc_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(saddr));
}

__device__ __forceinline__ void m5_tc_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(saddr));
}

// Exact branchless int8x4 -> half2x2: |x| in [0..128] fits exactly in FP16 [1024..1152] (0x6400 | |x| - 1024.0h).
__device__ __forceinline__ uint2 m5_i8x4_to_half2x2(uint32_t w) {
  const uint32_t s = w & 0x80808080u;
  const uint32_t m = __vabs4(w);
  const uint32_t lo_m = 0x64006400u | (m & 0xFFu) | (((m >> 8) & 0xFFu) << 16);
  const uint32_t hi_m = 0x64006400u | ((m >> 16) & 0xFFu) | (((m >> 24) & 0xFFu) << 16);
  const __half2 h1024 = __floats2half2_rn(1024.0f, 1024.0f);
  const __half2 lo_v = __hsub2(*reinterpret_cast<const __half2*>(&lo_m), h1024);
  const __half2 hi_v = __hsub2(*reinterpret_cast<const __half2*>(&hi_m), h1024);
  const uint32_t lo_s = ((s & 0x80u) << 8) | ((s & 0x8000u) << 16);
  const uint32_t hi_s = ((s & 0x800000u) >> 8) | (s & 0x80000000u);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo_v) ^ lo_s,
                    *reinterpret_cast<const uint32_t*>(&hi_v) ^ hi_s);
}

// Fast 8-element KV loader -> packed uint4 (8 x __half): uses branchless __vabs4 SIMD path for fmt==2 (INT8 KV)!
__device__ __forceinline__ uint4 m5_kv_load_half8_fast(
    const void* pool, const void* scale_pool, int64_t row_idx, int c16, int fmt) {
  if (fmt == 2) {
    const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(pool) + row_idx * 32 + c16);
    const uint16_t sc_bits = __ldg(reinterpret_cast<const uint16_t*>(scale_pool) + row_idx * 4 + (c16 >> 3));
    const __half sc_h = ((sc_bits & 0x7C00u) != 0x7C00u) ? __ushort_as_half(sc_bits) : __float2half(0.0f);
    const __half2 sc2 = __half2half2(sc_h);
    const uint2 a = m5_i8x4_to_half2x2(q8.x);
    const uint2 b = m5_i8x4_to_half2x2(q8.y);
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a.x), sc2);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a.y), sc2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&b.x), sc2);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&b.y), sc2);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
  const float4 v0 = m5_kv_load_vec4(pool, scale_pool, row_idx, c16 << 1, fmt);
  const float4 v1 = m5_kv_load_vec4(pool, scale_pool, row_idx, (c16 << 1) | 1, fmt);
  const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
  const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
  const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
  const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}
#endif

// Split-KV Ampere Tensor Core MQA FlashDecoding kernel (all 6 non-F32 KV modes, Q_l=8..32):
// - 16 query heads share each gathered K/V row via mma.m16n8k16.f32.f16 (0 warp shuffles in Q*K^T & P*V!)
// - Double-FP16 split (P_hi + P_lo) on P*V gives ~22-bit near-FP32 mantissa accuracy reusing ldmatrix.x2.trans V
// - 30.3 KB static SMEM (3 CTAs/SM on sm_86); overlaps cp.async V load with online softmax on FastF16!
template <bool FastF16>
__global__ void __launch_bounds__(256, 2) m5_mqa_decode_split_tc_kernel(
    const float* M5_PDL_RESTRICT q_in, const void* M5_PDL_RESTRICT kv_k_pool, const void* M5_PDL_RESTRICT kv_v_pool,
    const void* M5_PDL_RESTRICT kv_k_scale_pool, const void* M5_PDL_RESTRICT kv_v_scale_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    const int32_t* M5_PDL_RESTRICT sparse_idx, int topk,
    int R, int Q_l, int max_ctx, int n_kv_layers, int kv_l, int n_splits,
    int k_fmt, int v_fmt, float* __restrict__ split_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kTile = 32;
  __shared__ alignas(16) __half Q_sm[16][256];      //  8.0 KB (XOR-swizzled: c16 ^ (r & 7))
  __shared__ alignas(16) __half KV_sm[kTile][256];  // 16.0 KB (reused K then V, XOR-swizzled: c16 ^ (j & 7))
  __shared__ alignas(16) float S_sm[2][16][kTile];  //  4.0 KB (K-half 0 and K-half 1 partials)
  __shared__ alignas(16) __half P_hi_sm[16][kTile]; //  1.0 KB (XOR-swizzled: c16 ^ (r & 3))
  __shared__ alignas(16) __half P_lo_sm[16][kTile]; //  1.0 KB (Double-FP16 residual, XOR-swizzled)
  __shared__ int32_t pos_sm[kTile];                 //  0.125 KB
  __shared__ float m_sm[16], l_sm[16], alpha_sm[16];//  0.19 KB

  const int sp = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int qh_base = static_cast<int>(blockIdx.z) * 16;
  const int qh_cnt = min(16, Q_l - qh_base);
  if (r >= R || sp >= n_splits || qh_cnt <= 0) {
    m5_pdl_launch_dependents();
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  const int slot = slot_ids[r];
  const int pos_r = pos_ids[r];
  const int kv_len = (pos_r < 0) ? 0 : min(pos_r + 1, max_ctx);
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;

  const int per_sp = (eff_len + n_splits - 1) / n_splits;
  const int s_beg = sp * per_sp;
  const int s_end = min(eff_len, s_beg + per_sp);

  if (tid < 16) {
    m_sm[tid] = -FLT_MAX;
    l_sm[tid] = 0.0f;
    alpha_sm[tid] = 1.0f;
  }

  m5_pdl_wait();

  if (s_beg >= s_end) {
    if (tid < qh_cnt) {
      float* sp_dst = split_out +
          (static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + (qh_base + tid)) * 258;
      sp_dst[256] = -FLT_MAX;
      sp_dst[257] = 0.0f;
    }
    m5_pdl_launch_dependents();
    return;
  }

  // Stage Q[qh_base .. qh_base + qh_cnt)[0..255] into XOR-swizzled FP16 Q_sm.
  if (!FastF16 && k_fmt == 3) {
    for (int qr_i = warp; qr_i < 16; qr_i += 8) {
      const int c16_swz = lane ^ (qr_i & 7);
      uint4 pk = make_uint4(0u, 0u, 0u, 0u);
      if (qr_i < qh_cnt) {
        const float* qp = q_in + (static_cast<int64_t>(r) * Q_l + (qh_base + qr_i)) * 256 + lane * 8;
        float q_reg[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) q_reg[k] = qp[k];
        vx::kern::kvq4_hadamard256_warp8(q_reg, lane);
        const __half2 h0 = __floats2half2_rn(q_reg[0], q_reg[1]);
        const __half2 h1 = __floats2half2_rn(q_reg[2], q_reg[3]);
        const __half2 h2 = __floats2half2_rn(q_reg[4], q_reg[5]);
        const __half2 h3 = __floats2half2_rn(q_reg[6], q_reg[7]);
        pk = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
      *reinterpret_cast<uint4*>(&Q_sm[qr_i][c16_swz << 3]) = pk;
    }
  } else {
    for (int idx = tid; idx < 16 * 32; idx += 256) {
      const int qr_i = idx >> 5;
      const int c16 = idx & 31;
      const int c16_swz = c16 ^ (qr_i & 7);
      uint4 pk = make_uint4(0u, 0u, 0u, 0u);
      if (qr_i < qh_cnt) {
        const float* qp = q_in + (static_cast<int64_t>(r) * Q_l + (qh_base + qr_i)) * 256 + c16 * 8;
        const float4 v0 = *reinterpret_cast<const float4*>(qp);
        const float4 v1 = *reinterpret_cast<const float4*>(qp + 4);
        const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
        const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
        const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
        const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
        pk = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
      *reinterpret_cast<uint4*>(&Q_sm[qr_i][c16_swz << 3]) = pk;
    }
  }

  float o_acc[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f; o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
  }
  constexpr float kScale = 0.0625f;

  const int64_t layer_row_base = (static_cast<int64_t>(slot) * n_kv_layers + kv_l) * max_ctx;
  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(r) * topk) : nullptr;
  const int q_ld_r = lane & 15;
  const int q_ld_c_hi = lane >> 4;
  const int kh = warp >> 2;               // 0..1 (K-half 0..127 vs 128..255)
  const int nt_k = warp & 3;              // 0..3 (N8 tile of 32 keys)
  const int k_ld_r = nt_k * 8 + (lane & 7);
  const int k_ld_c_hi = (lane >> 3) & 1;
  const int v_ld_r_off = lane & 15;

  for (int s0 = s_beg; s0 < s_end; s0 += kTile) {
    const int tlen = min(kTile, s_end - s0);
    if (tid < kTile) {
      if (tid < tlen) {
        const int raw_p = use_sparse ? row_idx[s0 + tid] : (s0 + tid);
        pos_sm[tid] = min(max(raw_p, 0), max_ctx - 1);
      } else {
        pos_sm[tid] = -1;
      }
    }
    __syncthreads();

    // 1. Load K[32][256] -> XOR-swizzled KV_sm
    if constexpr (FastF16) {
      const __half* kf16 = static_cast<const __half*>(kv_k_pool) + layer_row_base * 256;
      for (int idx = tid; idx < kTile * 32; idx += 256) {
        const int j = idx >> 5;
        const int c16 = idx & 31;
        const int c16_swz = c16 ^ (j & 7);
        const int32_t pj = pos_sm[j];
        const bool pj_ok = (pj >= 0);
        const __half* src = pj_ok ? (kf16 + static_cast<int64_t>(pj) * 256 + (c16 << 3)) : kf16;
        m5_tc_cp_async_cg_16(&KV_sm[j][c16_swz << 3], src, pj_ok ? 16 : 0);
      }
      vx::gpu::cp_async_commit();
      vx::gpu::cp_async_wait<0>();
    } else {
      for (int idx = tid; idx < kTile * 32; idx += 256) {
        const int j = idx >> 5;
        const int c16 = idx & 31;
        const int c16_swz = c16 ^ (j & 7);
        const int32_t pj = pos_sm[j];
        const uint4 pk = (pj >= 0) ? m5_kv_load_half8_fast(kv_k_pool, kv_k_scale_pool, layer_row_base + pj, c16, k_fmt)
                                   : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&KV_sm[j][c16_swz << 3]) = pk;
      }
    }
    __syncthreads();

    // 2. S[16][32] = Q[16][256] @ K[32][256]^T via 2-way K-split across 8 warps (8 MMAs/warp!)
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int k_start = kh << 7;
#pragma unroll 1
    for (int k0 = k_start; k0 < k_start + 128; k0 += 16) {
      const int c16_base = k0 >> 3;
      uint32_t a0, a1, a2, a3, b0, b1;
      m5_tc_ldmatrix_x4(a0, a1, a2, a3, &Q_sm[q_ld_r][((c16_base + q_ld_c_hi) ^ (q_ld_r & 7)) << 3]);
      m5_tc_ldmatrix_x2(b0, b1, &KV_sm[k_ld_r][((c16_base + k_ld_c_hi) ^ (k_ld_r & 7)) << 3]);
      vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    {
      const int c0 = nt_k * 8 + 2 * t4;
      S_sm[kh][g][c0] = d0;
      S_sm[kh][g][c0 + 1] = d1;
      S_sm[kh][g + 8][c0] = d2;
      S_sm[kh][g + 8][c0 + 1] = d3;
    }
    __syncthreads();

    // 3. Stage V[32][256] -> KV_sm (cp.async overlaps 100% with online softmax on FastF16!)
    if constexpr (FastF16) {
      const __half* vf16 = static_cast<const __half*>(kv_v_pool) + layer_row_base * 256;
      for (int idx = tid; idx < kTile * 32; idx += 256) {
        const int j = idx >> 5;
        const int c16 = idx & 31;
        const int c16_swz = c16 ^ (j & 7);
        const int32_t pj = pos_sm[j];
        const bool pj_ok = (pj >= 0);
        const __half* src = pj_ok ? (vf16 + static_cast<int64_t>(pj) * 256 + (c16 << 3)) : vf16;
        m5_tc_cp_async_cg_16(&KV_sm[j][c16_swz << 3], src, pj_ok ? 16 : 0);
      }
      vx::gpu::cp_async_commit();
    } else {
      for (int idx = tid; idx < kTile * 32; idx += 256) {
        const int j = idx >> 5;
        const int c16 = idx & 31;
        const int c16_swz = c16 ^ (j & 7);
        const int32_t pj = pos_sm[j];
        const uint4 pk = (pj >= 0) ? m5_kv_load_half8_fast(kv_v_pool, kv_v_scale_pool, layer_row_base + pj, c16, v_fmt)
                                   : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&KV_sm[j][c16_swz << 3]) = pk;
      }
    }

    // 4. Parallel 16-row online softmax (16 threads/row, 2 keys/thread) -> Double-FP16 P_hi_sm + P_lo_sm!
    {
      const int row = tid >> 4;
      const int sub = tid & 15;
      const uint32_t half_mask = 0xffffu << (tid & 16);
      const int ka = sub << 1;
      const int kb = ka + 1;
      const float sa = (ka < tlen) ? ((S_sm[0][row][ka] + S_sm[1][row][ka]) * kScale) : -FLT_MAX;
      const float sb = (kb < tlen) ? ((S_sm[0][row][kb] + S_sm[1][row][kb]) * kScale) : -FLT_MAX;
      float mt = fmaxf(sa, sb);
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(half_mask, mt, off, 16));
      float pa = 0.0f, pb = 0.0f;
      if (mt > -1e30f) {
        const float m_old = m_sm[row];
        const float m_new = fmaxf(m_old, mt);
        const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
        pa = (ka < tlen) ? expf(sa - m_new) : 0.0f;
        pb = (kb < tlen) ? expf(sb - m_new) : 0.0f;
        float lt = pa + pb;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) lt += __shfl_xor_sync(half_mask, lt, off, 16);
        if (sub == 0) {
          m_sm[row] = m_new;
          l_sm[row] = fmaf(l_sm[row], alpha, lt);
          alpha_sm[row] = alpha;
        }
      } else if (sub == 0) {
        alpha_sm[row] = 1.0f;
      }
      const __half2 phi = __floats2half2_rn(pa, pb);
      const float2 pf = __half22float2(phi);
      const __half2 plo = __floats2half2_rn(pa - pf.x, pb - pf.y);
      const int c16_p = (sub >> 2) ^ (row & 3);
      const int p_idx = (c16_p << 3) + ((sub & 3) << 1);
      *reinterpret_cast<uint32_t*>(&P_hi_sm[row][p_idx]) = *reinterpret_cast<const uint32_t*>(&phi);
      *reinterpret_cast<uint32_t*>(&P_lo_sm[row][p_idx]) = *reinterpret_cast<const uint32_t*>(&plo);
    }

    if constexpr (FastF16) {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    // 5. Rescale O_acc + Double-FP16 P*V across 8 warps (32 V-cols/warp, V loaded once per tile!)
    const float a_lo = alpha_sm[g];
    const float a_hi = alpha_sm[g + 8];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      o_acc[ni][0] *= a_lo;
      o_acc[ni][1] *= a_lo;
      o_acc[ni][2] *= a_hi;
      o_acc[ni][3] *= a_hi;
    }

    const int col_c16_base = warp * 4;
#pragma unroll
    for (int k0 = 0; k0 < kTile; k0 += 16) {
      const int pc16 = (k0 >> 3) + q_ld_c_hi;
      const int p_off = (pc16 ^ (q_ld_r & 3)) << 3;
      uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
      m5_tc_ldmatrix_x4(ah0, ah1, ah2, ah3, &P_hi_sm[q_ld_r][p_off]);
      m5_tc_ldmatrix_x4(al0, al1, al2, al3, &P_lo_sm[q_ld_r][p_off]);
      const int vr = k0 + v_ld_r_off;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t b0, b1;
        m5_tc_ldmatrix_x2_trans(b0, b1, &KV_sm[vr][((col_c16_base + ni) ^ (vr & 7)) << 3]);
        vx::gpu::mma_m16n8k16_f32_f16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                      ah0, ah1, ah2, ah3, b0, b1);
        vx::gpu::mma_m16n8k16_f32_f16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                      al0, al1, al2, al3, b0, b1);
      }
    }
    __syncthreads();
  }

  // 6. Epilogue: write split partials into split_out[r][sp][qh][0..257]
  const bool valid_lo = (g < qh_cnt);
  const bool valid_hi = (g + 8 < qh_cnt);
  const int64_t sp_base = (static_cast<int64_t>(r) * n_splits + sp) * Q_l;
  float* dst_lo = valid_lo ? (split_out + (sp_base + qh_base + g) * 258) : nullptr;
  float* dst_hi = valid_hi ? (split_out + (sp_base + qh_base + g + 8) * 258) : nullptr;
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int c0 = warp * 32 + ni * 8 + 2 * t4;
    if (valid_lo) {
      dst_lo[c0] = o_acc[ni][0];
      dst_lo[c0 + 1] = o_acc[ni][1];
    }
    if (valid_hi) {
      dst_hi[c0] = o_acc[ni][2];
      dst_hi[c0 + 1] = o_acc[ni][3];
    }
  }
  if (tid < qh_cnt) {
    float* dst_m = split_out + (sp_base + qh_base + tid) * 258;
    dst_m[256] = m_sm[tid];
    dst_m[257] = l_sm[tid];
  }
  m5_pdl_launch_dependents();
#else
  (void)q_in; (void)kv_k_pool; (void)kv_v_pool; (void)kv_k_scale_pool; (void)kv_v_scale_pool;
  (void)slot_ids; (void)pos_ids; (void)sparse_idx; (void)topk;
  (void)R; (void)Q_l; (void)max_ctx; (void)n_kv_layers; (void)kv_l; (void)n_splits;
  (void)k_fmt; (void)v_fmt; (void)split_out;
#endif
}

template <bool FastF16>
__global__ void __launch_bounds__(256, 2) m5_mqa_prefill_tc_kernel(
    const float* __restrict__ q_in, const void* __restrict__ kv_k_slot, const void* __restrict__ kv_v_slot,
    const void* __restrict__ kv_k_scale_slot, const void* __restrict__ kv_v_scale_slot,
    const int32_t* __restrict__ sparse_idx, int topk,
    int T, int pos0, int Q_l, int q_tile, int k_fmt, int v_fmt, float* __restrict__ attn_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kTile = 64;
  __shared__ alignas(16) __half Q_sm[16][256];      //  8.0 KB (XOR-swizzled on 16B chunks: c16 ^ (r & 7))
  __shared__ alignas(16) __half KV_sm[kTile][256];  // 32.0 KB (reused K then V, XOR-swizzled: c16 ^ (r & 7))
  __shared__ alignas(16) float S_sm[16][kTile];     //  4.0 KB
  __shared__ alignas(16) __half P_sm[16][kTile];    //  2.0 KB (XOR-swizzled: c16 ^ (r & 7))
  __shared__ int32_t pos_sm[kTile];                 //  0.25 KB
  __shared__ int32_t row_len_sm[16];                //  0.06 KB
  __shared__ float m_sm[16], l_sm[16], alpha_sm[16];//  0.19 KB

  const int t_base = static_cast<int>(blockIdx.x) * q_tile;
  const int qh_base = static_cast<int>(blockIdx.y) * 16;
  const int qh_cnt = min(16, Q_l - qh_base);
  if (qh_cnt <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int n_rows = min(16, q_tile * qh_cnt);

  const bool single_tok_sparse = (sparse_idx != nullptr) && (q_tile == 1) && (t_base < T) &&
                                 ((pos0 + t_base + 1) > topk);
  const int32_t* row_idx = single_tok_sparse ? (sparse_idx + static_cast<int64_t>(t_base) * topk) : nullptr;

  if (tid < 16) {
    int el = 0;
    if (tid < n_rows) {
      const int qt = tid / qh_cnt;
      const int t = t_base + qt;
      if (t < T) {
        el = single_tok_sparse ? topk : (pos0 + t + 1);
      }
    }
    row_len_sm[tid] = el;
    m_sm[tid] = -FLT_MAX;
    l_sm[tid] = 0.0f;
    alpha_sm[tid] = 1.0f;
  }
  __syncthreads();

  int cta_max_len = 0;
#pragma unroll
  for (int r = 0; r < 16; ++r) cta_max_len = max(cta_max_len, row_len_sm[r]);
  if (cta_max_len <= 0) return;

  // Stage Q[16][256] FP32 -> FP16 into XOR-swizzled Q_sm (apply orthonormal H_256 when K is NVFP4 Q4!).
  if (!FastF16 && k_fmt == 3) {
    for (int r = warp; r < 16; r += 8) {
      const int c16_swz = lane ^ (r & 7);
      uint4 pk = make_uint4(0u, 0u, 0u, 0u);
      if (row_len_sm[r] > 0) {
        const int qt = r / qh_cnt;
        const int qh = qh_base + (r - qt * qh_cnt);
        const float* qp = q_in + (static_cast<int64_t>(t_base + qt) * Q_l + qh) * 256 + lane * 8;
        float q_reg[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qp + k);
        vx::kern::kvq4_hadamard256_warp8(q_reg, lane);
        const __half2 h0 = __floats2half2_rn(q_reg[0], q_reg[1]);
        const __half2 h1 = __floats2half2_rn(q_reg[2], q_reg[3]);
        const __half2 h2 = __floats2half2_rn(q_reg[4], q_reg[5]);
        const __half2 h3 = __floats2half2_rn(q_reg[6], q_reg[7]);
        pk = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
      *reinterpret_cast<uint4*>(&Q_sm[r][c16_swz << 3]) = pk;
    }
  } else {
    for (int idx = tid; idx < 16 * 32; idx += 256) {
      const int r = idx >> 5;
      const int c16 = idx & 31;
      const int c16_swz = c16 ^ (r & 7);
      uint4 pk = make_uint4(0u, 0u, 0u, 0u);
      if (row_len_sm[r] > 0) {
        const int qt = r / qh_cnt;
        const int qh = qh_base + (r - qt * qh_cnt);
        const float* qp = q_in + (static_cast<int64_t>(t_base + qt) * Q_l + qh) * 256 + c16 * 8;
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(qp));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
        const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
        const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
        const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
        const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
        pk = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
      *reinterpret_cast<uint4*>(&Q_sm[r][c16_swz << 3]) = pk;
    }
  }

  // Output accumulator registers: each warp owns 32 columns (4 x 16x8 tiles) of O[16][256] -> 16 regs/thread!
  float o_acc[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f; o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
  }
  constexpr float kScale = 0.0625f;

  // Pre-compute ldmatrix lane indices (constant across entire K/V loop).
  const int q_ld_r = lane & 15;
  const int q_ld_c_hi = lane >> 4;
  const int k_ld_r = warp * 8 + (lane & 7);
  const int k_ld_c_hi = (lane >> 3) & 1;
  const int v_ld_r_off = lane & 15;

  for (int s0 = 0; s0 < cta_max_len; s0 += kTile) {
    const int tlen = min(kTile, cta_max_len - s0);
    if (tid < kTile) {
      pos_sm[tid] = (tid < tlen) ? (single_tok_sparse ? __ldg(row_idx + s0 + tid) : (s0 + tid)) : -1;
    }
    __syncthreads();

    // 1. Load K[64][256] -> XOR-swizzled KV_sm (cp.async 16B for F16, vectorized dequant -> FP16 for all other KV modes!).
    if constexpr (FastF16) {
      const __half* kf16 = static_cast<const __half*>(kv_k_slot);
      for (int idx = tid; idx < kTile * 32; idx += 256) {
        const int j = idx >> 5;
        const int c16 = idx & 31;
        const int c16_swz = c16 ^ (j & 7);
        const int32_t pj = pos_sm[j];
        const bool pj_ok = (pj >= 0);
        const __half* src = pj_ok ? (kf16 + static_cast<int64_t>(pj) * 256 + (c16 << 3)) : kf16;
        m5_tc_cp_async_cg_16(&KV_sm[j][c16_swz << 3], src, pj_ok ? 16 : 0);
      }
      vx::gpu::cp_async_commit();
      vx::gpu::cp_async_wait<0>();
    } else {
      for (int idx = tid; idx < kTile * 32; idx += 256) {
        const int j = idx >> 5;
        const int c16 = idx & 31;
        const int c16_swz = c16 ^ (j & 7);
        const int32_t pj = pos_sm[j];
        const uint4 pk = (pj >= 0) ? m5_kv_load_half8_fast(kv_k_slot, kv_k_scale_slot, pj, c16, k_fmt)
                                   : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&KV_sm[j][c16_swz << 3]) = pk;
      }
    }
    __syncthreads();

    // 2. S[16][64] = Q[16][256] @ K[64][256]^T via 8 warps x 16 mma.m16n8k16 (0 warp shuffles!).
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 1
    for (int k0 = 0; k0 < 256; k0 += 16) {
      const int c16_base = k0 >> 3;
      uint32_t a0, a1, a2, a3, b0, b1;
      m5_tc_ldmatrix_x4(a0, a1, a2, a3, &Q_sm[q_ld_r][((c16_base + q_ld_c_hi) ^ (q_ld_r & 7)) << 3]);
      m5_tc_ldmatrix_x2(b0, b1, &KV_sm[k_ld_r][((c16_base + k_ld_c_hi) ^ (k_ld_r & 7)) << 3]);
      vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    {
      const int c0 = warp * 8 + 2 * t4;
      const int c1 = c0 + 1;
      const int len_lo = row_len_sm[g];
      const int len_hi = row_len_sm[g + 8];
      const bool p0_ok = (pos_sm[c0] >= 0);
      const bool p1_ok = (pos_sm[c1] >= 0);
      S_sm[g][c0]     = (p0_ok && s0 + c0 < len_lo) ? (d0 * kScale) : -FLT_MAX;
      S_sm[g][c1]     = (p1_ok && s0 + c1 < len_lo) ? (d1 * kScale) : -FLT_MAX;
      S_sm[g + 8][c0] = (p0_ok && s0 + c0 < len_hi) ? (d2 * kScale) : -FLT_MAX;
      S_sm[g + 8][c1] = (p1_ok && s0 + c1 < len_hi) ? (d3 * kScale) : -FLT_MAX;
    }
    __syncthreads();

    // 3. Load V[64][256] -> KV_sm FIRST (cp.async overlaps 100% with online softmax for FastF16!).
    if constexpr (FastF16) {
      const __half* vf16 = static_cast<const __half*>(kv_v_slot);
      for (int idx = tid; idx < kTile * 32; idx += 256) {
        const int j = idx >> 5;
        const int c16 = idx & 31;
        const int c16_swz = c16 ^ (j & 7);
        const int32_t pj = pos_sm[j];
        const bool pj_ok = (pj >= 0);
        const __half* src = pj_ok ? (vf16 + static_cast<int64_t>(pj) * 256 + (c16 << 3)) : vf16;
        m5_tc_cp_async_cg_16(&KV_sm[j][c16_swz << 3], src, pj_ok ? 16 : 0);
      }
      vx::gpu::cp_async_commit();
    } else {
      for (int idx = tid; idx < kTile * 32; idx += 256) {
        const int j = idx >> 5;
        const int c16 = idx & 31;
        const int c16_swz = c16 ^ (j & 7);
        const int32_t pj = pos_sm[j];
        const uint4 pk = (pj >= 0) ? m5_kv_load_half8_fast(kv_v_slot, kv_v_scale_slot, pj, c16, v_fmt)
                                   : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&KV_sm[j][c16_swz << 3]) = pk;
      }
    }

    // 4. Parallel 16-row online softmax (16 threads/row, 4 keys/thread) -> XOR-swizzled P_sm[16][64] FP16!
    {
      const int row = tid >> 4;
      const int sub = tid & 15;
      const uint32_t half_mask = 0xffffu << (tid & 16);
      const float4 sv = *reinterpret_cast<const float4*>(&S_sm[row][sub * 4]);
      float mt = fmaxf(fmaxf(sv.x, sv.y), fmaxf(sv.z, sv.w));
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(half_mask, mt, off, 16));
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
      if (mt > -1e30f) {
        const float m_old = m_sm[row];
        const float m_new = fmaxf(m_old, mt);
        const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
        p0 = (sv.x > -1e30f) ? expf(sv.x - m_new) : 0.0f;
        p1 = (sv.y > -1e30f) ? expf(sv.y - m_new) : 0.0f;
        p2 = (sv.z > -1e30f) ? expf(sv.z - m_new) : 0.0f;
        p3 = (sv.w > -1e30f) ? expf(sv.w - m_new) : 0.0f;
        float lt = (p0 + p1) + (p2 + p3);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) lt += __shfl_xor_sync(half_mask, lt, off, 16);
        if (sub == 0) {
          m_sm[row] = m_new;
          l_sm[row] = l_sm[row] * alpha + lt;
          alpha_sm[row] = alpha;
        }
      } else if (sub == 0) {
        alpha_sm[row] = 1.0f;
      }
      const __half2 ph0 = __floats2half2_rn(p0, p1);
      const __half2 ph1 = __floats2half2_rn(p2, p3);
      const int c16_p = (sub >> 1) ^ (row & 7);
      *reinterpret_cast<uint2*>(&P_sm[row][(c16_p << 3) + ((sub & 1) << 2)]) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&ph0), *reinterpret_cast<const uint32_t*>(&ph1));
    }

    if constexpr (FastF16) {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    // 5. Rescale O_acc + accumulate P[16][64] @ V[64][256] across 8 warps (32 V-cols/warp via ldmatrix.x2.trans!).
    const float a_lo = alpha_sm[g];
    const float a_hi = alpha_sm[g + 8];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      o_acc[ni][0] *= a_lo;
      o_acc[ni][1] *= a_lo;
      o_acc[ni][2] *= a_hi;
      o_acc[ni][3] *= a_hi;
    }

    const int col_c16_base = warp * 4;  // 32 cols = 4 x 8-half (16B) chunks
#pragma unroll
    for (int k0 = 0; k0 < kTile; k0 += 16) {
      const int pc16 = (k0 >> 3) + q_ld_c_hi;
      uint32_t a0, a1, a2, a3;
      m5_tc_ldmatrix_x4(a0, a1, a2, a3, &P_sm[q_ld_r][(pc16 ^ (q_ld_r & 7)) << 3]);
      const int vr = k0 + v_ld_r_off;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t b0, b1;
        m5_tc_ldmatrix_x2_trans(b0, b1, &KV_sm[vr][((col_c16_base + ni) ^ (vr & 7)) << 3]);
        vx::gpu::mma_m16n8k16_f32_f16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                      a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  // 6. Epilogue: normalize by l_sm and write O[16][256] directly to attn_out.
  const bool valid_lo = (row_len_sm[g] > 0);
  const bool valid_hi = (row_len_sm[g + 8] > 0);
  const float inv_lo = (valid_lo && l_sm[g] > 0.0f) ? (1.0f / l_sm[g]) : 0.0f;
  const float inv_hi = (valid_hi && l_sm[g + 8] > 0.0f) ? (1.0f / l_sm[g + 8]) : 0.0f;
  const int qt_lo = g / qh_cnt, qh_lo = qh_base + (g - qt_lo * qh_cnt);
  const int qt_hi = (g + 8) / qh_cnt, qh_hi = qh_base + ((g + 8) - qt_hi * qh_cnt);
  float* dst_lo = valid_lo ? (attn_out + (static_cast<int64_t>(t_base + qt_lo) * Q_l + qh_lo) * 256) : nullptr;
  float* dst_hi = valid_hi ? (attn_out + (static_cast<int64_t>(t_base + qt_hi) * Q_l + qh_hi) * 256) : nullptr;
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int c0 = warp * 32 + ni * 8 + 2 * t4;
    if (valid_lo) {
      dst_lo[c0]     = o_acc[ni][0] * inv_lo;
      dst_lo[c0 + 1] = o_acc[ni][1] * inv_lo;
    }
    if (valid_hi) {
      dst_hi[c0]     = o_acc[ni][2] * inv_hi;
      dst_hi[c0 + 1] = o_acc[ni][3] * inv_hi;
    }
  }
#else
  (void)q_in; (void)kv_k_slot; (void)kv_v_slot; (void)kv_k_scale_slot; (void)kv_v_scale_slot;
  (void)sparse_idx; (void)topk; (void)T; (void)pos0; (void)Q_l; (void)q_tile; (void)k_fmt; (void)v_fmt; (void)attn_out;
#endif
}

// Prefill MQA FlashAttention kernel (q_grp <= 8 warps/CTA via blockIdx.y, <= 256 threads; supports all 7 KvModes).
__global__ void __launch_bounds__(256) m5_mqa_prefill_kernel(
    const float* __restrict__ q_in, const void* __restrict__ kv_k_slot, const void* __restrict__ kv_v_slot,
    const void* __restrict__ kv_k_scale_slot, const void* __restrict__ kv_v_scale_slot,
    const int32_t* __restrict__ sparse_idx, int topk,
    int T, int pos0, int Q_l, int q_grp, int k_fmt, int v_fmt, float* __restrict__ attn_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) float k_sm[kTile * 256];
  __shared__ alignas(16) float v_sm[kTile * 256];

  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int qh = static_cast<int>(blockIdx.y) * q_grp + (tid >> 5);
  const int lane = tid & 31;
  const bool active_qh = (qh < Q_l);

  const int kv_len = pos0 + t + 1;
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;
  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(t) * topk) : nullptr;

  float q_reg[8];
  if (active_qh) {
    const float* qr = q_in + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
    if (k_fmt == 3) {
      vx::kern::kvq4_hadamard256_warp8(q_reg, lane);
    }
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;

  float4* k_sm4 = reinterpret_cast<float4*>(k_sm);
  float4* v_sm4 = reinterpret_cast<float4*>(v_sm);
  for (int s0 = 0; s0 < eff_len; s0 += kTile) {
    const int tlen = min(kTile, eff_len - s0);
    for (int idx = tid; idx < tlen * 64; idx += nthreads) {
      const int j = idx >> 6;
      const int c4 = idx & 63;
      const int pos = use_sparse ? row_idx[s0 + j] : (s0 + j);
      k_sm4[idx] = m5_kv_load_vec4(kv_k_slot, kv_k_scale_slot, pos, c4, k_fmt);
      v_sm4[idx] = m5_kv_load_vec4(kv_v_slot, kv_v_scale_slot, pos, c4, v_fmt);
    }
    __syncthreads();

    if (active_qh) {
      for (int j = 0; j < tlen; ++j) {
        const float* kj = k_sm + j * 256 + lane * 8;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(q_reg[k], kj[k], dot);
        const float sc = m5_warp_sum(dot) * kScale;
        const float m_new = fmaxf(m_val, sc);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
        const float pv = expf(sc - m_new);
        l_val = l_val * alpha + pv;
        const float* vj = v_sm + j * 256 + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[k] = fmaf(pv, vj[k], o_acc[k] * alpha);
        m_val = m_new;
      }
    }
    __syncthreads();
  }

  if (active_qh) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* dst = attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = o_acc[k] * inv_l;
  }
}

// Multi-query-token dense causal MQA Prefill (q_grp <= 8 via blockIdx.y, q_tile * q_grp <= 8 warps <= 256 threads!).
__global__ void __launch_bounds__(256) m5_mqa_prefill_dense_multi_kernel(
    const float* __restrict__ q_in, const void* __restrict__ kv_k_slot, const void* __restrict__ kv_v_slot,
    const void* __restrict__ kv_k_scale_slot, const void* __restrict__ kv_v_scale_slot,
    int T, int pos0, int Q_l, int q_grp, int q_tile, int k_fmt, int v_fmt, float* __restrict__ attn_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) float k_sm[kTile * 256];
  __shared__ alignas(16) float v_sm[kTile * 256];

  const int t_base = static_cast<int>(blockIdx.x) * q_tile;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qt = warp / q_grp;
  const int qh = static_cast<int>(blockIdx.y) * q_grp + (warp - qt * q_grp);
  const int t = t_base + qt;
  const bool active = (qt < q_tile) && (t < T) && (qh < Q_l);

  const int t_last = min(T - 1, t_base + q_tile - 1);
  const int max_kv_len = pos0 + t_last + 1;
  const int my_kv_len = active ? (pos0 + t + 1) : 0;

  float q_reg[8];
  if (active) {
    const float* qr = q_in + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
    if (k_fmt == 3) {
      vx::kern::kvq4_hadamard256_warp8(q_reg, lane);
    }
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;

  float4* k_sm4 = reinterpret_cast<float4*>(k_sm);
  float4* v_sm4 = reinterpret_cast<float4*>(v_sm);
  for (int s0 = 0; s0 < max_kv_len; s0 += kTile) {
    const int tlen = min(kTile, max_kv_len - s0);
    for (int idx = tid; idx < tlen * 64; idx += nthreads) {
      const int j = idx >> 6;
      const int c4 = idx & 63;
      const int pos = s0 + j;
      k_sm4[idx] = m5_kv_load_vec4(kv_k_slot, kv_k_scale_slot, pos, c4, k_fmt);
      v_sm4[idx] = m5_kv_load_vec4(kv_v_slot, kv_v_scale_slot, pos, c4, v_fmt);
    }
    __syncthreads();

    if (active) {
      const int j_lim = min(tlen, max(0, my_kv_len - s0));
      for (int j = 0; j < j_lim; ++j) {
        const float* kj = k_sm + j * 256 + lane * 8;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(q_reg[k], kj[k], dot);
        const float sc = m5_warp_sum(dot) * kScale;
        const float m_new = fmaxf(m_val, sc);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
        const float pv = expf(sc - m_new);
        l_val = l_val * alpha + pv;
        const float* vj = v_sm + j * 256 + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[k] = fmaf(pv, vj[k], o_acc[k] * alpha);
        m_val = m_new;
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* dst = attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = o_acc[k] * inv_l;
  }
}

// ---- Router Top-K Kernel (Exact Lowest-Index Tie-Break) ----
__global__ void __launch_bounds__(256) m5_router_topk_kernel(
    const float* M5_PDL_RESTRICT logits, const float* __restrict__ bias,
    int R, int n_exp, int K_top, bool bias_in_logits, bool weights_norm, float routed_scale,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w) {
  __shared__ float scores_sm[1024];
  __shared__ float sel_sm[1024];
  __shared__ float red_v[8];
  __shared__ int red_i[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) {
    m5_pdl_launch_dependents();
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  m5_pdl_wait();

  const float* lr = logits + static_cast<int64_t>(r) * n_exp;
  for (int e = tid; e < n_exp; e += 256) {
    const float lv = lr[e];
    const float sc = m5_sigmoid(lv);
    const float bv = bias ? bias[e] : 0.0f;
    scores_sm[e] = sc;
    sel_sm[e] = (bias_in_logits ? lv : sc) + bv;
  }
  __syncthreads();

  int32_t* dst_ids = top_ids + static_cast<int64_t>(r) * K_top;
  float* dst_w = top_w + static_cast<int64_t>(r) * K_top;

  for (int k = 0; k < K_top; ++k) {
    float bv = -FLT_MAX;
    int bi = n_exp;
    for (int e = tid; e < n_exp; e += 256) {
      const float sv = sel_sm[e];
      if (sv > bv || (sv == bv && e < bi)) {
        bv = sv;
        bi = e;
      }
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      red_v[warp] = bv;
      red_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fv = -FLT_MAX;
      int fi = n_exp;
      for (int w = 0; w < 8; ++w) {
        if (red_v[w] > fv || (red_v[w] == fv && red_i[w] < fi)) {
          fv = red_v[w];
          fi = red_i[w];
        }
      }
      dst_ids[k] = fi;
      dst_w[k] = (fi < n_exp) ? scores_sm[fi] : 0.0f;
      if (fi < n_exp) sel_sm[fi] = -FLT_MAX;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float sum_w = 0.0f;
    for (int k = 0; k < K_top; ++k) sum_w += dst_w[k];
    const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
    for (int k = 0; k < K_top; ++k) dst_w[k] *= scale;
  }
  m5_pdl_launch_dependents();
}

// Ultra-fast Warp-Parallel Zero-Barrier Top-K (R <= 16, n_exp <= 512) + 8-Warp Parallel Prefix-Scan Resident Bucketing + d_ar_buf Zero!
// Warps 0..7 run ALL R rows' Top-K IN PARALLEL in registers (16 experts/lane, ZERO __syncthreads() in Top-K!),
// followed by an 8-warp parallel prefix scan over E_l <= 512 and 256-thread parallel POPC bitmask scatter (bit-identical to serial order!).
__global__ void __launch_bounds__(256) m5_router_topk_bucket_resident_small_kernel(
    const float* M5_PDL_RESTRICT logits, const float* __restrict__ bias,
    int R, int n_exp, int K_top, bool bias_in_logits, bool weights_norm, float routed_scale,
    int e0, int E_l, int D_lat,
    uint64_t up_slab_addr, size_t up_exp_bytes,
    uint64_t down_slab_addr, size_t down_exp_bytes,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w,
    uint64_t* __restrict__ ptrs_up, uint64_t* __restrict__ ptrs_down,
    int32_t* __restrict__ starts, int32_t* __restrict__ cell_row, float* __restrict__ cell_w,
    int32_t* __restrict__ d_counts, float* __restrict__ d_ar_buf_zero,
    const uint64_t* __restrict__ up_off_loc, const uint64_t* __restrict__ dn_off_loc,
    const int32_t* __restrict__ exp_ff_loc, int32_t* __restrict__ exp_ff_active) {
  __shared__ int32_t sh_ids[16 * 32];
  __shared__ float sh_w[16 * 32];
  __shared__ union {
    int32_t cnt[512];
    float sh_sel[512];
  } u_cnt_sel;
  __shared__ union {
    int32_t cur[512];
    float sh_sc[512];
  } u_cur_sc;
  __shared__ uint32_t rmask[512];
  __shared__ int32_t sh_w_ng[9];
  __shared__ int32_t sh_w_tot[9];
  __shared__ int32_t sh_dup;
  auto& cnt = u_cnt_sel.cnt;
  auto& cur = u_cur_sc.cur;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Parallel float4 zeroing of d_ar_buf[0 .. R * D_lat) (runs BEFORE pdl_wait -> overlaps with gate_inp GEMV!).
  if (d_ar_buf_zero != nullptr) {
    const int n4 = (R * D_lat) >> 2;
    float4* dst4 = reinterpret_cast<float4*>(d_ar_buf_zero);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < n4; i += 256) dst4[i] = z4;
  }

  m5_pdl_wait();

  // 2. Top-K:
  //   - R == 1 (1-Barrier Fast Path): all 256 threads compute sigmoid+bias in parallel (1 single __syncthreads()),
  //     then Warp 0 runs zero-barrier register Top-K (16 experts/lane, 0 __syncthreads()!), sorts local buckets,
  //     and coalesces the final global writes across warp 0 lanes!
  //   - R in [2..16]: 8-warp parallel register Top-K (1..2 rows/warp, 0 __syncthreads() in Top-K!).
  if (R == 1) {
    const float* lr = logits;
    const int ea = tid;
    const int eb = tid + 256;
    if (ea < n_exp) {
      const float lv = lr[ea];
      const float sc0 = m5_sigmoid(lv);
      u_cur_sc.sh_sc[ea] = sc0;
      u_cnt_sel.sh_sel[ea] = (bias_in_logits ? lv : sc0) + (bias ? __ldg(bias + ea) : 0.0f);
    } else {
      u_cur_sc.sh_sc[ea] = 0.0f;
      u_cnt_sel.sh_sel[ea] = -FLT_MAX;
    }
    if (eb < n_exp) {
      const float lv = lr[eb];
      const float sc1 = m5_sigmoid(lv);
      u_cur_sc.sh_sc[eb] = sc1;
      u_cnt_sel.sh_sel[eb] = (bias_in_logits ? lv : sc1) + (bias ? __ldg(bias + eb) : 0.0f);
    } else {
      u_cur_sc.sh_sc[eb] = 0.0f;
      u_cnt_sel.sh_sel[eb] = -FLT_MAX;
    }
    __syncthreads();  // ONLY 1 barrier in the entire R==1 kernel!

    if (warp == 0) {
      float sel[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) sel[i] = u_cnt_sel.sh_sel[lane + i * 32];
      float sum_w = 0.0f;
      for (int k = 0; k < K_top; ++k) {
        float bv = sel[0];
        int bi = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
          if (sel[i] > bv) {
            bv = sel[i];
            bi = lane + i * 32;
          }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
          const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (lane + i * 32 == bi) sel[i] = -FLT_MAX;
        }
        if (lane == 0) {
          const float sw = (bi < n_exp) ? u_cur_sc.sh_sc[bi] : 0.0f;
          sh_ids[k] = bi;
          sh_w[k] = sw;
          sum_w += sw;
        }
      }
      int ng_bc = 0;
      if (lane == 0) {
        const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
        int32_t* loc_le = cnt;
        float* loc_w = reinterpret_cast<float*>(cur);
        int ng = 0;
        for (int k = 0; k < K_top; ++k) {
          const float wv = sh_w[k] * scale;
          sh_w[k] = wv;
          const int le = sh_ids[k] - e0;
          if (le >= 0 && le < E_l && (!exp_ff_loc || exp_ff_loc[le] > 0)) {
            int pos = ng++;
            while (pos > 0 && loc_le[pos - 1] > le) {
              loc_le[pos] = loc_le[pos - 1];
              loc_w[pos] = loc_w[pos - 1];
              --pos;
            }
            loc_le[pos] = le;
            loc_w[pos] = wv;
          }
        }
        starts[ng] = ng;
        d_counts[0] = ng;
        d_counts[1] = ng;
        ng_bc = ng;
      }
      __syncwarp();
      ng_bc = __shfl_sync(0xffffffffu, ng_bc, 0);
      if (lane < K_top) {
        top_ids[lane] = sh_ids[lane];
        top_w[lane] = sh_w[lane];
      }
      if (lane < ng_bc) {
        const int le = cnt[lane];
        const float wv = reinterpret_cast<const float*>(cur)[lane];
        ptrs_up[lane] = up_slab_addr + (up_off_loc ? up_off_loc[le]
                                                   : static_cast<uint64_t>(le) * static_cast<uint64_t>(up_exp_bytes));
        ptrs_down[lane] = down_slab_addr + (dn_off_loc ? dn_off_loc[le]
                                                       : static_cast<uint64_t>(le) * static_cast<uint64_t>(down_exp_bytes));
        if (exp_ff_active) exp_ff_active[lane] = exp_ff_loc ? exp_ff_loc[le] : 0;
        starts[lane] = lane;
        cell_row[lane] = 0;
        cell_w[lane] = wv;
      }
    }
    m5_pdl_launch_dependents();
    return;
  } else {
    for (int row = warp; row < R; row += 8) {
      const float* lr = logits + static_cast<int64_t>(row) * n_exp;
      float sel[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int e = lane + i * 32;
        if (e < n_exp) {
          const float lv = lr[e];
          const float bv = bias ? __ldg(bias + e) : 0.0f;
          sel[i] = (bias_in_logits ? lv : m5_sigmoid(lv)) + bv;
        } else {
          sel[i] = -FLT_MAX;
        }
      }

      int32_t* row_ids = sh_ids + row * K_top;
      float* row_w = sh_w + row * K_top;
      float sum_w = 0.0f;

      for (int k = 0; k < K_top; ++k) {
        float bv = sel[0];
        int bi = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
          if (sel[i] > bv) {
            bv = sel[i];
            bi = lane + i * 32;
          }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
          const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
        // Every lane now holds exact global winner `bi` — mask it in registers!
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (lane + i * 32 == bi) sel[i] = -FLT_MAX;
        }
        if (lane == 0) {
          const float sw = (bi < n_exp) ? m5_sigmoid(lr[bi]) : 0.0f;
          row_ids[k] = bi;
          row_w[k] = sw;
          sum_w += sw;
        }
      }

      const float scale = __shfl_sync(
          0xffffffffu, weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale, 0);
      __syncwarp();
      if (lane < K_top) {
        const float wv = row_w[lane] * scale;
        row_w[lane] = wv;
        top_ids[static_cast<int64_t>(row) * K_top + lane] = row_ids[lane];
        top_w[static_cast<int64_t>(row) * K_top + lane] = wv;
      }
    }
  }

  // 3. Emit exact deterministic local resident buckets in parallel (R in [2..16]; R == 1 returned above).
  for (int e = tid; e < E_l; e += 256) {
    cnt[e] = 0;
    cur[e] = -1;
    rmask[e] = 0u;
  }
  if (tid == 0) sh_dup = 0;
  __syncthreads();

  const int n_tot = R * K_top;
  for (int i = tid; i < n_tot; i += 256) {
    const int le = sh_ids[i] - e0;
    if (le >= 0 && le < E_l) {
      atomicAdd(&cnt[le], 1);
      const uint32_t bit = 1u << (i / K_top);
      if (atomicOr(&rmask[le], bit) & bit) sh_dup = 1;
    }
  }
  __syncthreads();

  // 8-warp parallel exclusive prefix scan over E_l <= 512 (2 contiguous experts per thread).
  const int e_a = warp * 64 + lane * 2;
  const int e_b = e_a + 1;
  const int ffe_a = (e_a < E_l) ? (exp_ff_loc ? exp_ff_loc[e_a] : 1) : 0;
  const int ffe_b = (e_b < E_l) ? (exp_ff_loc ? exp_ff_loc[e_b] : 1) : 0;
  const int c_a = (e_a < E_l && ffe_a > 0) ? cnt[e_a] : 0;
  const int c_b = (e_b < E_l && ffe_b > 0) ? cnt[e_b] : 0;
  const int act_a = (c_a > 0) ? 1 : 0;
  const int act_b = (c_b > 0) ? 1 : 0;
  const int l_ng = act_a + act_b;
  const int l_tot = c_a + c_b;
  int scan_ng = l_ng;
  int scan_tot = l_tot;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int up_ng = __shfl_up_sync(0xffffffffu, scan_ng, d);
    const int up_tot = __shfl_up_sync(0xffffffffu, scan_tot, d);
    if (lane >= d) {
      scan_ng += up_ng;
      scan_tot += up_tot;
    }
  }
  if (lane == 31) {
    sh_w_ng[warp] = scan_ng;
    sh_w_tot[warp] = scan_tot;
  }
  __syncthreads();

  if (warp == 0) {
    const int w_ng = (lane < 8) ? sh_w_ng[lane] : 0;
    const int w_tot = (lane < 8) ? sh_w_tot[lane] : 0;
    int incl_ng = w_ng;
    int incl_tot = w_tot;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int up_ng = __shfl_up_sync(0xffffffffu, incl_ng, d);
      const int up_tot = __shfl_up_sync(0xffffffffu, incl_tot, d);
      if (lane >= d) {
        incl_ng += up_ng;
        incl_tot += up_tot;
      }
    }
    if (lane < 8) {
      sh_w_ng[lane] = incl_ng - w_ng;
      sh_w_tot[lane] = incl_tot - w_tot;
    }
    if (lane == 7) {
      sh_w_ng[8] = incl_ng;
      sh_w_tot[8] = incl_tot;
    }
  }
  __syncthreads();

  const int base_ng = sh_w_ng[warp] + (scan_ng - l_ng);
  const int base_tot = sh_w_tot[warp] + (scan_tot - l_tot);
  if (act_a) {
    ptrs_up[base_ng] = up_slab_addr + (up_off_loc ? up_off_loc[e_a]
                                                  : static_cast<uint64_t>(e_a) * static_cast<uint64_t>(up_exp_bytes));
    ptrs_down[base_ng] = down_slab_addr + (dn_off_loc ? dn_off_loc[e_a]
                                                      : static_cast<uint64_t>(e_a) * static_cast<uint64_t>(down_exp_bytes));
    if (exp_ff_active) exp_ff_active[base_ng] = ffe_a;
    starts[base_ng] = base_tot;
    cur[e_a] = base_tot;
  }
  if (act_b) {
    const int ng_b = base_ng + act_a;
    const int tot_b = base_tot + c_a;
    ptrs_up[ng_b] = up_slab_addr + (up_off_loc ? up_off_loc[e_b]
                                               : static_cast<uint64_t>(e_b) * static_cast<uint64_t>(up_exp_bytes));
    ptrs_down[ng_b] = down_slab_addr + (dn_off_loc ? dn_off_loc[e_b]
                                                   : static_cast<uint64_t>(e_b) * static_cast<uint64_t>(down_exp_bytes));
    if (exp_ff_active) exp_ff_active[ng_b] = ffe_b;
    starts[ng_b] = tot_b;
    cur[e_b] = tot_b;
  }
  if (tid == 0) {
    const int ng = sh_w_ng[8];
    const int tot = sh_w_tot[8];
    starts[ng] = tot;
    d_counts[0] = ng;
    d_counts[1] = tot;
  }
  __syncthreads();

  if (sh_dup == 0) {
    for (int i = tid; i < n_tot; i += 256) {
      const int le = sh_ids[i] - e0;
      if (le >= 0 && le < E_l) {
        const int base = cur[le];
        if (base >= 0) {
          const int r = i / K_top;
          const int pos = base + __popc(rmask[le] & ((1u << r) - 1u));
          cell_row[pos] = r;
          cell_w[pos] = sh_w[i];
        }
      }
    }
  } else if (tid == 0) {
    for (int i = 0; i < n_tot; ++i) {
      const int le = sh_ids[i] - e0;
      if (le >= 0 && le < E_l && cur[le] >= 0) {
        const int pos = cur[le]++;
        cell_row[pos] = i / K_top;
        cell_w[pos] = sh_w[i];
      }
    }
  }
  m5_pdl_launch_dependents();
}

// 100% GPU-side resident expert bucketing (ZERO host sync, ZERO H2D copies, CUDA-Graph safe!).
// 8-warp parallel prefix scan over E_l <= 512 + 256-thread parallel 64-bit POPC deterministic scatter (R <= 64) + Hopper PDL!
__global__ void __launch_bounds__(256) m5_moe_bucket_resident_kernel(
    const int32_t* M5_PDL_RESTRICT top_ids, const float* M5_PDL_RESTRICT top_w,
    int R, int K_top, int e0, int E_l,
    uint64_t up_slab_addr, size_t up_exp_bytes,
    uint64_t down_slab_addr, size_t down_exp_bytes,
    uint64_t* __restrict__ ptrs_up, uint64_t* __restrict__ ptrs_down,
    int32_t* __restrict__ starts, int32_t* __restrict__ cell_row, float* __restrict__ cell_w,
    int32_t* __restrict__ d_counts,
    const uint64_t* __restrict__ up_off_loc, const uint64_t* __restrict__ dn_off_loc,
    const int32_t* __restrict__ exp_ff_loc, int32_t* __restrict__ exp_ff_active) {
  __shared__ int32_t cnt[512];
  __shared__ int32_t cur[512];
  __shared__ uint32_t rmask_lo[512];
  __shared__ uint32_t rmask_hi[512];
  __shared__ int32_t sh_w_ng[9];
  __shared__ int32_t sh_w_tot[9];
  __shared__ int32_t sh_dup;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int e = tid; e < E_l; e += 256) {
    cnt[e] = 0;
    cur[e] = -1;
    rmask_lo[e] = 0u;
    rmask_hi[e] = 0u;
  }
  if (tid == 0) sh_dup = 0;
  __syncthreads();

  m5_pdl_wait();

  const int n_tot = R * K_top;
  if (R <= 64) {
    for (int i = tid; i < n_tot; i += 256) {
      const int le = top_ids[i] - e0;
      if (le >= 0 && le < E_l) {
        atomicAdd(&cnt[le], 1);
        const int r = i / K_top;
        if (r < 32) {
          const uint32_t bit = 1u << r;
          if (atomicOr(&rmask_lo[le], bit) & bit) sh_dup = 1;
        } else {
          const uint32_t bit = 1u << (r - 32);
          if (atomicOr(&rmask_hi[le], bit) & bit) sh_dup = 1;
        }
      }
    }
  } else {
    for (int i = tid; i < n_tot; i += 256) {
      const int le = top_ids[i] - e0;
      if (le >= 0 && le < E_l) atomicAdd(&cnt[le], 1);
    }
  }
  __syncthreads();

  // 8-warp parallel exclusive prefix scan over E_l <= 512 (2 contiguous experts per thread).
  const int e_a = warp * 64 + lane * 2;
  const int e_b = e_a + 1;
  const int ffe_a = (e_a < E_l) ? (exp_ff_loc ? exp_ff_loc[e_a] : 1) : 0;
  const int ffe_b = (e_b < E_l) ? (exp_ff_loc ? exp_ff_loc[e_b] : 1) : 0;
  const int c_a = (e_a < E_l && ffe_a > 0) ? cnt[e_a] : 0;
  const int c_b = (e_b < E_l && ffe_b > 0) ? cnt[e_b] : 0;
  const int act_a = (c_a > 0) ? 1 : 0;
  const int act_b = (c_b > 0) ? 1 : 0;
  const int l_ng = act_a + act_b;
  const int l_tot = c_a + c_b;
  int scan_ng = l_ng;
  int scan_tot = l_tot;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int up_ng = __shfl_up_sync(0xffffffffu, scan_ng, d);
    const int up_tot = __shfl_up_sync(0xffffffffu, scan_tot, d);
    if (lane >= d) {
      scan_ng += up_ng;
      scan_tot += up_tot;
    }
  }
  if (lane == 31) {
    sh_w_ng[warp] = scan_ng;
    sh_w_tot[warp] = scan_tot;
  }
  __syncthreads();

  if (warp == 0) {
    const int w_ng = (lane < 8) ? sh_w_ng[lane] : 0;
    const int w_tot = (lane < 8) ? sh_w_tot[lane] : 0;
    int incl_ng = w_ng;
    int incl_tot = w_tot;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int up_ng = __shfl_up_sync(0xffffffffu, incl_ng, d);
      const int up_tot = __shfl_up_sync(0xffffffffu, incl_tot, d);
      if (lane >= d) {
        incl_ng += up_ng;
        incl_tot += up_tot;
      }
    }
    if (lane < 8) {
      sh_w_ng[lane] = incl_ng - w_ng;
      sh_w_tot[lane] = incl_tot - w_tot;
    }
    if (lane == 7) {
      sh_w_ng[8] = incl_ng;
      sh_w_tot[8] = incl_tot;
    }
  }
  __syncthreads();

  const int base_ng = sh_w_ng[warp] + (scan_ng - l_ng);
  const int base_tot = sh_w_tot[warp] + (scan_tot - l_tot);
  if (act_a) {
    ptrs_up[base_ng] = up_slab_addr + (up_off_loc ? up_off_loc[e_a]
                                                  : static_cast<uint64_t>(e_a) * static_cast<uint64_t>(up_exp_bytes));
    ptrs_down[base_ng] = down_slab_addr + (dn_off_loc ? dn_off_loc[e_a]
                                                      : static_cast<uint64_t>(e_a) * static_cast<uint64_t>(down_exp_bytes));
    if (exp_ff_active) exp_ff_active[base_ng] = ffe_a;
    starts[base_ng] = base_tot;
    cur[e_a] = base_tot;
  }
  if (act_b) {
    const int ng_b = base_ng + act_a;
    const int tot_b = base_tot + c_a;
    ptrs_up[ng_b] = up_slab_addr + (up_off_loc ? up_off_loc[e_b]
                                               : static_cast<uint64_t>(e_b) * static_cast<uint64_t>(up_exp_bytes));
    ptrs_down[ng_b] = down_slab_addr + (dn_off_loc ? dn_off_loc[e_b]
                                                   : static_cast<uint64_t>(e_b) * static_cast<uint64_t>(down_exp_bytes));
    if (exp_ff_active) exp_ff_active[ng_b] = ffe_b;
    starts[ng_b] = tot_b;
    cur[e_b] = tot_b;
  }
  if (tid == 0) {
    const int ng = sh_w_ng[8];
    const int tot = sh_w_tot[8];
    starts[ng] = tot;
    d_counts[0] = ng;
    d_counts[1] = tot;
  }
  __syncthreads();

  if (R <= 64) {
    if (sh_dup == 0) {
      // Exact deterministic row-major cell order in 1..3 parallel passes across 256 threads!
      for (int i = tid; i < n_tot; i += 256) {
        const int le = top_ids[i] - e0;
        if (le >= 0 && le < E_l) {
          const int base = cur[le];
          if (base >= 0) {
            const int r = i / K_top;
            const int off = (r < 32)
                ? __popc(rmask_lo[le] & ((1u << r) - 1u))
                : (__popc(rmask_lo[le]) + __popc(rmask_hi[le] & ((1u << (r - 32)) - 1u)));
            const int pos = base + off;
            cell_row[pos] = r;
            cell_w[pos] = top_w[i];
          }
        }
      }
    } else if (tid == 0) {
      for (int i = 0; i < n_tot; ++i) {
        const int le = top_ids[i] - e0;
        if (le >= 0 && le < E_l && cur[le] >= 0) {
          const int pos = cur[le]++;
          cell_row[pos] = i / K_top;
          cell_w[pos] = top_w[i];
        }
      }
    }
  } else {
    for (int i = tid; i < n_tot; i += 256) {
      const int le = top_ids[i] - e0;
      if (le >= 0 && le < E_l && cur[le] >= 0) {
        const int pos = atomicAdd(&cur[le], 1);
        cell_row[pos] = i / K_top;
        cell_w[pos] = top_w[i];
      }
    }
  }
  m5_pdl_launch_dependents();
}

// Deterministic cell reducer into z_out [R, D_lat] (CUDA-Graph safe via optional d_counts[1];
// optional coherent zero-copy host_cell_out for CPU-hybrid cells [host_cell_base..eff_cells)).
__global__ void __launch_bounds__(256) m5_moe_reduce_cells_kernel(
    const float* __restrict__ cell_out, const int* __restrict__ cell_row, int n_cells,
    const int* __restrict__ d_counts, const int* __restrict__ cell_order,
    int R, int D_lat, float* __restrict__ z_out,
    const float* __restrict__ host_cell_out, int host_cell_base) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D_lat) return;
  const int eff_cells = d_counts ? d_counts[1] : n_cells;
  // Accumulate directly onto z_out so multi-chunk deterministic offload matches single-chunk order bit-for-bit.
  float sum = z_out[static_cast<int64_t>(r) * D_lat + d];
  for (int k = 0; k < eff_cells; ++k) {
    const int c = cell_order ? cell_order[k] : k;
    if (cell_row[c] == r) {
      if (host_cell_out != nullptr && c >= host_cell_base) {
        sum += m5_ld_f32_cv(host_cell_out + static_cast<int64_t>(c - host_cell_base) * D_lat + d);
      } else {
        sum += cell_out[static_cast<int64_t>(c) * D_lat + d];
      }
    }
  }
  z_out[static_cast<int64_t>(r) * D_lat + d] = sum;
}

// ---- Zero-Fence LL8 Direct-PUSH AllReduce (Bit-Exact FP32, 4.06 us NVLink, CUDA-Graph Safe!) ----
__device__ __forceinline__ unsigned long long m5_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void m5_st_u32_rel_sys(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("membar.sys;\n\tst.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ uint32_t m5_ld_u32_acq_sys(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];\n\tmembar.sys;" : "=r"(v) : "l"(p) : "memory");
#endif
  return v;
}
// Release/acquire LL8 packet helpers (PTX ISA §8.2.4 / §8.4.2 / §8.9):
// Store payload (.x) first, then publish sequence tag (.y) via st.release.sys;
// receivers poll .y via ld.acquire.sys before reading payload (.x) with cache-bypass cv load.
__device__ __forceinline__ void m5_st_u2_vol(uint2* p, uint2 v) {
  uint32_t* u = reinterpret_cast<uint32_t*>(p);
  asm volatile("st.global.u32 [%0], %1;" ::"l"(u), "r"(v.x) : "memory");
  m5_st_u32_rel_sys(u + 1, v.y);
}
__device__ __forceinline__ uint32_t m5_ld_ll8_seq_acq(const uint2* p) {
  const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
  return m5_ld_u32_acq_sys(u + 1);
}
__device__ __forceinline__ uint32_t m5_ld_ll8_payload(const uint2* p) {
  const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
  uint32_t val;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(val) : "l"(u) : "memory");
  return val;
}
__device__ __forceinline__ uint32_t m5_f32x2_to_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
#else
  const uint32_t ua = __float_as_uint(a);
  const uint32_t ub = __float_as_uint(b);
  const uint32_t ba = ((ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16) & 0xFFFFu;
  const uint32_t bb = ((ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16) & 0xFFFFu;
  return ba | (bb << 16);
#endif
}
__device__ __forceinline__ float2 m5_bf16x2_to_f32x2(uint32_t bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
#else
  return make_float2(__uint_as_float((bits & 0xFFFFu) << 16), __uint_as_float(bits & 0xFFFF0000u));
#endif
}
// Dual-u64 tear-free LL16-BF16 packet helpers (6xBF16 + independent 16-bit seq16 per 64-bit half,
// 2.67 B/elem, zero membar.sys overhead on NVLink, matches vtq_mod verified dual-u64 LL16 protocol).
__device__ __forceinline__ uint16_t m5_ll16_seq16(uint32_t seq32) {
  const uint32_t ep = seq32 >> 8;
  const uint32_t ep_nz = (ep == 0u) ? 1u : ep;
  const uint32_t ep8 = ((ep_nz - 1u) % 255u) + 1u;
  return static_cast<uint16_t>((ep8 << 8) | (seq32 & 0xFFu));
}
__device__ __forceinline__ void m5_st_u64_vol(unsigned long long* p, unsigned long long v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void m5_st_u64_rel_sys(unsigned long long* p, unsigned long long v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
#else
  asm volatile("membar.sys;\n\tst.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
#endif
}
__device__ __forceinline__ unsigned long long m5_ld_u64_acq_sys(const unsigned long long* p) {
  unsigned long long v = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u64 %0, [%1];\n\tmembar.sys;" : "=l"(v) : "l"(p) : "memory");
#endif
  return v;
}
__device__ __forceinline__ void m5_st_ll16_pkt(uint4* p, unsigned long long lo, unsigned long long hi) {
  static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16, "uint4 must be 16B-aligned for dual-u64 LL16");
  unsigned long long* q = reinterpret_cast<unsigned long long*>(p);
  m5_st_u64_vol(q, lo);
  m5_st_u64_vol(q + 1, hi);
}
__device__ __forceinline__ uint4 m5_ld_u4_cv(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ uint2 m5_ld_u2_cv(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
[[maybe_unused]] __device__ __forceinline__ uint32_t m5_ld_u32_cv(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
[[maybe_unused]] __device__ __forceinline__ void m5_st_u2_wt(uint2* p, uint2 v) {
  asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ uint16_t m5_ld_u16_cv(const uint16_t* p) {
  uint16_t v;
  asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void m5_st_u4_wt(uint4* p, uint4 v) {
  asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void m5_st_u32_wt(uint32_t* p, uint32_t v) {
  asm volatile("st.global.wt.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Zero-copy mapped pinned GPU->CPU router handoff (1 CTA, CUDA-Graph safe via monotonic *d_seq_counter).
__global__ void __launch_bounds__(128) m5_publish_router_mapped_kernel(
    const int32_t* __restrict__ d_top_ids, const float* __restrict__ d_top_w,
    int32_t* __restrict__ dst_mapped_ids, float* __restrict__ dst_mapped_w,
    uint32_t* __restrict__ d_seq_counter, uint32_t* __restrict__ dst_mapped_flag, int count) {
  const int tid = static_cast<int>(threadIdx.x);
  uint32_t* dst_ids_u = reinterpret_cast<uint32_t*>(dst_mapped_ids);
  uint32_t* dst_w_u = reinterpret_cast<uint32_t*>(dst_mapped_w);
  for (int i = tid; i < count; i += 128) {
    m5_st_u32_wt(dst_ids_u + i, static_cast<uint32_t>(d_top_ids[i]));
    m5_st_u32_wt(dst_w_u + i, __float_as_uint(d_top_w[i]));
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t next_seq = (*d_seq_counter) + 1u;
    *d_seq_counter = next_seq;
    __threadfence_system();
    m5_st_u32_rel_sys(dst_mapped_flag, next_seq);
  }
}

// Zero-copy mapped pinned GPU->CPU latent bottleneck A8 handoff (1 CTA, 16B coalesced wt stores + sys release flag).
__global__ void __launch_bounds__(256) m5_publish_z_a8_mapped_kernel(
    const int8_t* __restrict__ d_z_i8, const float* __restrict__ d_z_scale, const int32_t* __restrict__ d_z_sum,
    int8_t* __restrict__ dst_mapped_i8, float* __restrict__ dst_mapped_scale, int32_t* __restrict__ dst_mapped_sum,
    uint32_t* __restrict__ d_seq_counter, uint32_t* __restrict__ dst_mapped_flag, int R, int D_lat) {
  const int tid = static_cast<int>(threadIdx.x);
  const int total_b = R * D_lat;
  if (((reinterpret_cast<uintptr_t>(d_z_i8) | reinterpret_cast<uintptr_t>(dst_mapped_i8)) & 15u) == 0u) {
    const int n16 = total_b >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(d_z_i8);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_mapped_i8);
    for (int i = tid; i < n16; i += 256) {
      m5_st_u4_wt(dst4 + i, src4[i]);
    }
    for (int i = (n16 << 4) + tid; i < total_b; i += 256) {
      dst_mapped_i8[i] = d_z_i8[i];
    }
  } else {
    for (int i = tid; i < total_b; i += 256) {
      dst_mapped_i8[i] = d_z_i8[i];
    }
  }
  uint32_t* dst_sc_u = reinterpret_cast<uint32_t*>(dst_mapped_scale);
  uint32_t* dst_su_u = reinterpret_cast<uint32_t*>(dst_mapped_sum);
  for (int r = tid; r < R; r += 256) {
    m5_st_u32_wt(dst_sc_u + r, __float_as_uint(d_z_scale[r]));
    m5_st_u32_wt(dst_su_u + r, static_cast<uint32_t>(d_z_sum[r]));
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t next_seq = (*d_seq_counter) + 1u;
    *d_seq_counter = next_seq;
    __threadfence_system();
    m5_st_u32_rel_sys(dst_mapped_flag, next_seq);
  }
}

__global__ void __launch_bounds__(32) m5_bump_epoch_kernel(uint32_t* d_epoch) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint32_t e = (*d_epoch + 1u) & 0x00FFFFFFu;
    if (e == 0u) e = 1u;
    *d_epoch = e;
  }
}

__device__ __forceinline__ uint2* m5_sel4_u2(int idx, uint2* p0, uint2* p1, uint2* p2, uint2* p3) {
  return (idx == 0) ? p0 : (idx == 1) ? p1 : (idx == 2) ? p2 : p3;
}

__device__ __forceinline__ uint2* m5_sel8_u2(const Ll8Peers8& peers, int idx) {
  switch (idx) {
    case 0: return peers.ptr[0];
    case 1: return peers.ptr[1];
    case 2: return peers.ptr[2];
    case 3: return peers.ptr[3];
    case 4: return peers.ptr[4];
    case 5: return peers.ptr[5];
    case 6: return peers.ptr[6];
    default: return peers.ptr[7];
  }
}

// CUDA-Graph-safe monotonic LL8/LL16 epoch bump with PTX-formal 2-phase sys release/acquire barrier +
// full LL16 upper-ring invalidation on every 255-epoch ep8 wrap boundary (255->256, 510->511, ..., 0x00FFFFFF->1).
__global__ void __launch_bounds__(256) m5_bump_ll8_epoch_kernel(
    Ll8Peers8 peers, int rank, int world, bool is_host_ring,
    uint32_t* __restrict__ d_epoch, size_t ll8_stride) {
  __shared__ uint32_t s_new_ep;
  __shared__ int s_do_clear;
  __shared__ int s_abort;
  __shared__ unsigned long long s_gen;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    const uint32_t prev_ep = *d_epoch;
    uint32_t next_ep = (prev_ep + 1u) & 0x00FFFFFFu;
    if (next_ep == 0u) next_ep = 1u;
    s_new_ep = next_ep;
    s_abort = 0;
    const bool wrap_255 = (prev_ep >= 255u) && (((next_ep - 1u) % 255u) == 0u);
    bool can_clear = wrap_255 && !is_host_ring && world > 1 && world <= 8 &&
                     rank >= 0 && rank < world &&
                     ll8_stride >= 4ULL && ((ll8_stride & 3ULL) == 0ULL);
    if (can_clear) {
      for (int pr = 0; pr < world; ++pr) {
        if (m5_sel8_u2(peers, pr) == nullptr) {
          can_clear = false;
          break;
        }
      }
    }
    s_do_clear = can_clear ? 1 : 0;
    if (!can_clear) {
      *d_epoch = next_ep;
    } else {
      // Phase 1: All-rank arrival barrier (sys release/acquire) before zeroing any LL16 slot.
      const size_t bar_u2 = 4ULL * static_cast<size_t>(world) * ll8_stride;
      unsigned long long* bar_self = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, rank) + bar_u2);
      const unsigned long long gen = bar_self[16] + 1ULL;
      bar_self[16] = gen;
      s_gen = gen;
      for (int pr = 0; pr < world; ++pr) {
        if (pr == rank) continue;
        unsigned long long* bar_peer = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, pr) + bar_u2);
        m5_st_u64_rel_sys(bar_peer + static_cast<size_t>(rank), gen);
      }
      constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
      unsigned long long t_end = 0ULL;
      for (int pr = 0; pr < world; ++pr) {
        if (pr == rank) continue;
        uint32_t spins = 0u;
        while (m5_ld_u64_acq_sys(bar_self + static_cast<size_t>(pr)) < gen) {
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = m5_gtime() + kTimeoutNs;
            else if (m5_gtime() > t_end) {
              s_abort = 1;
#if defined(__CUDA_ARCH__)
              asm("trap;");
#endif
              break;
            }
          }
        }
        if (s_abort) break;
      }
    }
  }
  __syncthreads();
  if (!s_do_clear || s_abort) return;

  // Phase 2: Cooperatively zero own ENTIRE LL16 upper half [ll8_stride/2 .. ll8_stride) across all 4*world
  // blocks (every packet tag becomes 0x0000, unreachable by any valid ep8 in [1..255]).
  // Every writing thread executes __threadfence_system() before __syncthreads() per PTX ISA §8.9.4.
  unsigned long long* own_u64 = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, rank));
  const size_t half_u64 = ll8_stride >> 1;
  const int n_blocks = 4 * world;
  for (int b = 0; b < n_blocks; ++b) {
    unsigned long long* dst = own_u64 + static_cast<size_t>(b) * ll8_stride + half_u64;
    for (size_t i = static_cast<size_t>(tid); i < half_u64; i += 256ULL) {
      dst[i] = 0ULL;
    }
  }
  __threadfence_system();
  __syncthreads();

  // Phase 3: Sys release/acquire clear-complete barrier across all peers before publishing s_new_ep.
  if (tid == 0) {
    const size_t bar_u2 = 4ULL * static_cast<size_t>(world) * ll8_stride;
    unsigned long long* bar_self = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, rank) + bar_u2);
    const unsigned long long gen = s_gen;
    for (int pr = 0; pr < world; ++pr) {
      if (pr == rank) continue;
      unsigned long long* bar_peer = reinterpret_cast<unsigned long long*>(m5_sel8_u2(peers, pr) + bar_u2);
      m5_st_u64_rel_sys(bar_peer + static_cast<size_t>(8 + rank), gen);
    }
    constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
    unsigned long long t_end = 0ULL;
    bool timed_out = false;
    for (int pr = 0; pr < world; ++pr) {
      if (pr == rank) continue;
      uint32_t spins = 0u;
      while (m5_ld_u64_acq_sys(bar_self + static_cast<size_t>(8 + pr)) < gen) {
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = m5_gtime() + kTimeoutNs;
          else if (m5_gtime() > t_end) {
            timed_out = true;
#if defined(__CUDA_ARCH__)
            asm("trap;");
#endif
            break;
          }
        }
      }
      if (timed_out) break;
    }
    if (!timed_out) {
      *d_epoch = s_new_ep;
    }
  }
}

__device__ __forceinline__ uint2 m5_ll8_spin_wait(const uint2* mp, uint32_t seq, bool is_host_ring,
                                                  unsigned long long& t_end, bool& timed_out) {
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  uint32_t spins = 0u;
  while (m5_ld_ll8_seq_acq(mp) != seq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (is_host_ring) __nanosleep(32);
#endif
    if ((++spins & 16383u) == 0u) {
      if (!t_end) t_end = m5_gtime() + kTimeoutNs;
      else if (m5_gtime() > t_end) {
        timed_out = true;
        return make_uint2(0u, 0u);
      }
    }
  }
  return make_uint2(m5_ld_ll8_payload(mp), seq);
}

// Coalesced 128-bit Block-Flag Host-Ring FP16 AllReduce (LL128-F16):
// Each 64-thread CTA owns 512 FP16 elements (1,024 B = 64 x uint4 coalesced PCIe bursts) + 1 release/acquire flag.
// Cuts PCIe traffic 3.75-4.0x vs LL8-FP32 (2.0x vs LL8-F16) and reduces PCIe polling threads by 64x-512x!
// Reuses the existing mapped host ring (`peers.ptr[0]`, slice = ll8_stride * 8 bytes per (slot, rank)):
//   [0 .. ll8_stride*2) : contiguous half2 data (uint4 aligned)
//   [flag_off ..)       : 1 x uint32_t seq flag per 512-element CTA (64B cache-line spaced to avoid false sharing)
template <bool FUSED_WR>
__global__ void __launch_bounds__(64) m5_ll128_host_ar_f16_kernel(
    uint2* ring_base, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
  __shared__ int sm_timed_out;
  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  const int64_t blk = static_cast<int64_t>(blockIdx.x);
  const int64_t elem0 = (blk << 9) + (static_cast<int64_t>(tid) << 3);  // 512 elems/CTA, 8 elems/thread
  const bool active = (elem0 + 8 <= n);

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  const size_t slice_bytes = ll8_stride * sizeof(uint2);
  const size_t flag_byte_off = (ll8_stride * sizeof(__half) + 63ULL) & ~63ULL;
  uint8_t* slot_base = reinterpret_cast<uint8_t*>(ring_base) +
                       static_cast<size_t>(slot) * static_cast<size_t>(world) * slice_bytes;

  float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f, sf3 = 0.0f;
  float sf4 = 0.0f, sf5 = 0.0f, sf6 = 0.0f, sf7 = 0.0f;
  if (active) {
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + elem0);
    const float4 v0 = __ldg(s4 + 0);
    const float4 v1 = __ldg(s4 + 1);
    const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
    const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
    const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
    const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
    const float2 q0 = __half22float2(h0);
    const float2 q1 = __half22float2(h1);
    const float2 q2 = __half22float2(h2);
    const float2 q3 = __half22float2(h3);
    sf0 = q0.x; sf1 = q0.y; sf2 = q1.x; sf3 = q1.y;
    sf4 = q2.x; sf5 = q2.y; sf6 = q3.x; sf7 = q3.y;

    uint4* my_data = reinterpret_cast<uint4*>(slot_base + static_cast<size_t>(rank) * slice_bytes);
    m5_st_u4_wt(my_data + (elem0 >> 3),
                make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3)));
  }
  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    __threadfence_system();
    // 64B cache-line spacing (blk << 4) prevents inter-CTA PCIe false sharing on flags!
    uint32_t* my_flag = reinterpret_cast<uint32_t*>(
        slot_base + static_cast<size_t>(rank) * slice_bytes + flag_byte_off);
    m5_st_u32_rel_sys(my_flag + (blk << 4), seq);

    constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
    unsigned long long t_end = 0ULL;
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const uint32_t* pf = reinterpret_cast<const uint32_t*>(
          slot_base + static_cast<size_t>(p) * slice_bytes + flag_byte_off) + (blk << 4);
      uint32_t spins = 0u;
      while (m5_ld_u32_acq_sys(pf) != seq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(32);
#endif
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = m5_gtime() + kTimeoutNs;
          else if (m5_gtime() > t_end) {
            sm_timed_out = 1;
            break;
          }
        }
      }
      if (sm_timed_out) break;
    }
  }
  __syncthreads();
  if (sm_timed_out || !active) return;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const int64_t u4_idx = elem0 >> 3;
  for (int p = 0; p < world; ++p) {
    if (p == rank) {
      a0 += sf0; a1 += sf1; a2 += sf2; a3 += sf3;
      a4 += sf4; a5 += sf5; a6 += sf6; a7 += sf7;
    } else {
      const uint4* pd = reinterpret_cast<const uint4*>(slot_base + static_cast<size_t>(p) * slice_bytes);
      const uint4 raw = m5_ld_u4_cv(pd + u4_idx);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
      a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
      a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
    }
  }

  if constexpr (!FUSED_WR) {
    float4* d4 = reinterpret_cast<float4*>(dst_buf + elem0);
    d4[0] = make_float4(a0, a1, a2, a3);
    d4[1] = make_float4(a4, a5, a6, a7);
  } else {
    (void)R;
    const int r = static_cast<int>(elem0 / D);
    const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
    float* st = streams + static_cast<int64_t>(r) * 3 * D;
    float4* s0p = reinterpret_cast<float4*>(st + d);
    float4* s1p = reinterpret_cast<float4*>(st + D + d);
    float4* s2p = reinterpret_cast<float4*>(st + 2 * D + d);
    const float4 s0a = s0p[0], s0b = s0p[1];
    const float4 s1a = s1p[0], s1b = s1p[1];
    const float4 s2a = s2p[0], s2b = s2p[1];
    s0p[0] = make_float4(fmaf(ret0, s0a.x, wr0 * a0), fmaf(ret0, s0a.y, wr0 * a1),
                         fmaf(ret0, s0a.z, wr0 * a2), fmaf(ret0, s0a.w, wr0 * a3));
    s0p[1] = make_float4(fmaf(ret0, s0b.x, wr0 * a4), fmaf(ret0, s0b.y, wr0 * a5),
                         fmaf(ret0, s0b.z, wr0 * a6), fmaf(ret0, s0b.w, wr0 * a7));
    s1p[0] = make_float4(fmaf(ret1, s1a.x, wr1 * a0), fmaf(ret1, s1a.y, wr1 * a1),
                         fmaf(ret1, s1a.z, wr1 * a2), fmaf(ret1, s1a.w, wr1 * a3));
    s1p[1] = make_float4(fmaf(ret1, s1b.x, wr1 * a4), fmaf(ret1, s1b.y, wr1 * a5),
                         fmaf(ret1, s1b.z, wr1 * a6), fmaf(ret1, s1b.w, wr1 * a7));
    s2p[0] = make_float4(fmaf(ret2, s2a.x, wr2 * a0), fmaf(ret2, s2a.y, wr2 * a1),
                         fmaf(ret2, s2a.z, wr2 * a2), fmaf(ret2, s2a.w, wr2 * a3));
    s2p[1] = make_float4(fmaf(ret2, s2b.x, wr2 * a4), fmaf(ret2, s2b.y, wr2 * a5),
                         fmaf(ret2, s2b.z, wr2 * a6), fmaf(ret2, s2b.w, wr2 * a7));
  }
}

// Clean-Room Per-32 Micro-Scaled LL128-FP8 (E4M3) Mapped-Host AllReduce (sm_89+ / Blackwell sm_120a):
// - 64 threads/CTA own 512 elements -> 512 B FP8 payload (64 x uint2 = 2.0x smaller PCIe bursts vs LL128-F16!)
// - 16 exact FP16 group scales (1 per 32 elements, outlier-proof!) piggybacked inside bytes [16..47] of the
//   existing 64B cache-line flag record (`my_flag + (blk << 4)`), adding ZERO extra PCIe flag cache lines!
// - Fixed rank-ordered FP32 sum with round-tripped self quantization guarantees bit-identical results across ranks.
template <bool FUSED_WR>
__global__ void __launch_bounds__(64) m5_ll128_host_ar_fp8_kernel(
    uint2* ring_base, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __shared__ int sm_timed_out;
  __shared__ uint16_t sm_my_sc_h[16];
  __shared__ float sm_peer_sc[16];
  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  const int grp = tid >> 2;                        // 0..15 (each group = 4 threads = 32 elems)
  const int64_t blk = static_cast<int64_t>(blockIdx.x);
  const int64_t elem0 = (blk << 9) + (static_cast<int64_t>(tid) << 3);  // 512 elems/CTA, 8 elems/thread
  const bool active = (elem0 + 8 <= n);

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  const size_t slice_bytes = ll8_stride * sizeof(uint2);
  const size_t flag_byte_off = (ll8_stride + 63ULL) & ~63ULL;
  uint8_t* slot_base = reinterpret_cast<uint8_t*>(ring_base) +
                       static_cast<size_t>(slot) * static_cast<size_t>(world) * slice_bytes;

  float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f, sf3 = 0.0f;
  float sf4 = 0.0f, sf5 = 0.0f, sf6 = 0.0f, sf7 = 0.0f;
  float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float amax = 0.0f;
  if (active) {
    const float4* s4 = reinterpret_cast<const float4*>(src_buf + elem0);
    v0 = __ldg(s4 + 0);
    v1 = __ldg(s4 + 1);
    amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                 fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  float sc = 0.0f;
  float inv_sc = 0.0f;
  uint16_t sc_h_bits = 0u;
  if (amax > 0.0f && isfinite(amax)) {
    const float sc_raw = fmaxf(amax * (1.0f / 448.0f), 6.103515625e-5f);
    const __half sc_h = __float2half_ru(sc_raw);
    sc_h_bits = *reinterpret_cast<const uint16_t*>(&sc_h);
    sc = __half2float(sc_h);
    inv_sc = 1.0f / sc;
  }
  if ((tid & 3) == 0) sm_my_sc_h[grp] = sc_h_bits;

  if (active) {
    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0.x * inv_sc, v0.y * inv_sc), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0.z * inv_sc, v0.w * inv_sc), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v1.x * inv_sc, v1.y * inv_sc), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v1.z * inv_sc, v1.w * inv_sc), __NV_SATFINITE, __NV_E4M3));
    uint2* my_data = reinterpret_cast<uint2*>(slot_base + static_cast<size_t>(rank) * slice_bytes);
    m5_st_u2_wt(my_data + (elem0 >> 3),
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                           static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)));
    const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(p0, __NV_E4M3);
    const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(p1, __NV_E4M3);
    const __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(p2, __NV_E4M3);
    const __half2_raw r3 = __nv_cvt_fp8x2_to_halfraw2(p3, __NV_E4M3);
    const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&r0));
    const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&r1));
    const float2 q2 = __half22float2(*reinterpret_cast<const __half2*>(&r2));
    const float2 q3 = __half22float2(*reinterpret_cast<const __half2*>(&r3));
    sf0 = q0.x * sc; sf1 = q0.y * sc; sf2 = q1.x * sc; sf3 = q1.y * sc;
    sf4 = q2.x * sc; sf5 = q2.y * sc; sf6 = q3.x * sc; sf7 = q3.y * sc;
  }
  __syncthreads();

  uint32_t* my_rec = reinterpret_cast<uint32_t*>(
      slot_base + static_cast<size_t>(rank) * slice_bytes + flag_byte_off) + (blk << 4);
  if (tid < 8) {
    const uint32_t pair = static_cast<uint32_t>(sm_my_sc_h[tid * 2]) |
                          (static_cast<uint32_t>(sm_my_sc_h[tid * 2 + 1]) << 16);
    m5_st_u32_wt(my_rec + 4 + tid, pair);
  }
  __syncthreads();
  if (tid == 0) {
    sm_timed_out = 0;
    __threadfence_system();
    m5_st_u32_rel_sys(my_rec, seq);

    constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
    unsigned long long t_end = 0ULL;
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const uint32_t* pf = reinterpret_cast<const uint32_t*>(
          slot_base + static_cast<size_t>(p) * slice_bytes + flag_byte_off) + (blk << 4);
      uint32_t spins = 0u;
      while (m5_ld_u32_acq_sys(pf) != seq) {
        __nanosleep(32);
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = m5_gtime() + kTimeoutNs;
          else if (m5_gtime() > t_end) {
            sm_timed_out = 1;
            break;
          }
        }
      }
      if (sm_timed_out) break;
    }
  }
  __syncthreads();
  if (sm_timed_out) return;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const int64_t u2_idx = elem0 >> 3;
  for (int p = 0; p < world; ++p) {
    if (p == rank) {
      if (active) {
        a0 += sf0; a1 += sf1; a2 += sf2; a3 += sf3;
        a4 += sf4; a5 += sf5; a6 += sf6; a7 += sf7;
      }
    } else {
      if (tid < 8) {
        const uint32_t* pf = reinterpret_cast<const uint32_t*>(
            slot_base + static_cast<size_t>(p) * slice_bytes + flag_byte_off) + (blk << 4);
        const uint32_t pair = m5_ld_u32_cv(pf + 4 + tid);
        const uint16_t lo_h = static_cast<uint16_t>(pair & 0xFFFFu);
        const uint16_t hi_h = static_cast<uint16_t>(pair >> 16);
        sm_peer_sc[tid * 2 + 0] = __half2float(*reinterpret_cast<const __half*>(&lo_h));
        sm_peer_sc[tid * 2 + 1] = __half2float(*reinterpret_cast<const __half*>(&hi_h));
      }
      __syncthreads();
      if (active) {
        const float psc = sm_peer_sc[grp];
        const uint2* pd = reinterpret_cast<const uint2*>(slot_base + static_cast<size_t>(p) * slice_bytes);
        const uint2 raw = m5_ld_u2_cv(pd + u2_idx);
        const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(raw.x & 0xFFFFu), __NV_E4M3);
        const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(raw.x >> 16), __NV_E4M3);
        const __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(raw.y & 0xFFFFu), __NV_E4M3);
        const __half2_raw r3 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(raw.y >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r1));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r2));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r3));
        a0 = fmaf(f0.x, psc, a0); a1 = fmaf(f0.y, psc, a1);
        a2 = fmaf(f1.x, psc, a2); a3 = fmaf(f1.y, psc, a3);
        a4 = fmaf(f2.x, psc, a4); a5 = fmaf(f2.y, psc, a5);
        a6 = fmaf(f3.x, psc, a6); a7 = fmaf(f3.y, psc, a7);
      }
      __syncthreads();
    }
  }
  if (!active) return;

  if constexpr (!FUSED_WR) {
    float4* d4 = reinterpret_cast<float4*>(dst_buf + elem0);
    d4[0] = make_float4(a0, a1, a2, a3);
    d4[1] = make_float4(a4, a5, a6, a7);
  } else {
    (void)R;
    const int r = static_cast<int>(elem0 / D);
    const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
    float* st = streams + static_cast<int64_t>(r) * 3 * D;
    float4* s0p = reinterpret_cast<float4*>(st + d);
    float4* s1p = reinterpret_cast<float4*>(st + D + d);
    float4* s2p = reinterpret_cast<float4*>(st + 2 * D + d);
    const float4 s0a = s0p[0], s0b = s0p[1];
    const float4 s1a = s1p[0], s1b = s1p[1];
    const float4 s2a = s2p[0], s2b = s2p[1];
    s0p[0] = make_float4(fmaf(ret0, s0a.x, wr0 * a0), fmaf(ret0, s0a.y, wr0 * a1),
                         fmaf(ret0, s0a.z, wr0 * a2), fmaf(ret0, s0a.w, wr0 * a3));
    s0p[1] = make_float4(fmaf(ret0, s0b.x, wr0 * a4), fmaf(ret0, s0b.y, wr0 * a5),
                         fmaf(ret0, s0b.z, wr0 * a6), fmaf(ret0, s0b.w, wr0 * a7));
    s1p[0] = make_float4(fmaf(ret1, s1a.x, wr1 * a0), fmaf(ret1, s1a.y, wr1 * a1),
                         fmaf(ret1, s1a.z, wr1 * a2), fmaf(ret1, s1a.w, wr1 * a3));
    s1p[1] = make_float4(fmaf(ret1, s1b.x, wr1 * a4), fmaf(ret1, s1b.y, wr1 * a5),
                         fmaf(ret1, s1b.z, wr1 * a6), fmaf(ret1, s1b.w, wr1 * a7));
    s2p[0] = make_float4(fmaf(ret2, s2a.x, wr2 * a0), fmaf(ret2, s2a.y, wr2 * a1),
                         fmaf(ret2, s2a.z, wr2 * a2), fmaf(ret2, s2a.w, wr2 * a3));
    s2p[1] = make_float4(fmaf(ret2, s2b.x, wr2 * a4), fmaf(ret2, s2b.y, wr2 * a5),
                         fmaf(ret2, s2b.z, wr2 * a6), fmaf(ret2, s2b.w, wr2 * a7));
  }
#else
  (void)ring_base; (void)rank; (void)world; (void)d_epoch; (void)sync_id; (void)ll8_stride;
  (void)src_buf; (void)dst_buf; (void)streams; (void)ret0; (void)ret1; (void)ret2;
  (void)wr0; (void)wr1; (void)wr2; (void)R; (void)D; (void)n;
#endif
}

// Zero-stack-frame specialized LL8 Direct-PUSH AllReduce (WORLD = 2 or 4, optional HALF2 FP16-pair packing,
// optional fused WideResWrite). Uses explicit register peer pointers + cyclic push + fixed rank-ordered FP32 sum!
template <int WORLD, bool IS_HOST, bool HALF2, bool FUSED_WR>
__global__ void __launch_bounds__(256) m5_ll8_ar_fixed_kernel(
    uint2* p0, uint2* p1, uint2* p2, uint2* p3, int rank,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n_pkts = HALF2 ? (n >> 1) : n;
  if (idx >= n_pkts) return;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;

  float self_f0 = 0.0f, self_f1 = 0.0f;
  uint2 pkt;
  if constexpr (HALF2) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const __half2 h2 = __floats2half2_rn(v2.x, v2.y);
    const float2 q2 = __half22float2(h2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h2), seq);
  } else {
    self_f0 = src_buf[idx];
    pkt = make_uint2(__float_as_uint(self_f0), seq);
  }

  const size_t wr_off = (static_cast<size_t>(slot) * WORLD + rank) * ll8_stride + idx;
  if constexpr (IS_HOST) {
    m5_st_u2_vol(p0 + wr_off, pkt);
  } else if constexpr (WORLD == 2) {
    m5_st_u2_vol(((rank == 0) ? p1 : p0) + wr_off, pkt);
  } else {
    if (rank == 0)      { m5_st_u2_vol(p1 + wr_off, pkt); m5_st_u2_vol(p2 + wr_off, pkt); m5_st_u2_vol(p3 + wr_off, pkt); }
    else if (rank == 1) { m5_st_u2_vol(p2 + wr_off, pkt); m5_st_u2_vol(p3 + wr_off, pkt); m5_st_u2_vol(p0 + wr_off, pkt); }
    else if (rank == 2) { m5_st_u2_vol(p3 + wr_off, pkt); m5_st_u2_vol(p0 + wr_off, pkt); m5_st_u2_vol(p1 + wr_off, pkt); }
    else                { m5_st_u2_vol(p0 + wr_off, pkt); m5_st_u2_vol(p1 + wr_off, pkt); m5_st_u2_vol(p2 + wr_off, pkt); }
  }

  uint2* my_base = (IS_HOST ? p0 : m5_sel4_u2(rank, p0, p1, p2, p3)) + static_cast<size_t>(slot) * WORLD * ll8_stride;
  float acc0 = 0.0f, acc1 = 0.0f;
  unsigned long long t_end = 0ULL;
  bool timed_out = false;
#pragma unroll
  for (int p = 0; p < WORLD; ++p) {
    if (p == rank) {
      acc0 += self_f0;
      if constexpr (HALF2) acc1 += self_f1;
    } else {
      const uint2 rv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + idx,
                                        seq, IS_HOST, t_end, timed_out);
      if (timed_out) return;
      if constexpr (HALF2) {
        const float2 pf = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
        acc0 += pf.x;
        acc1 += pf.y;
      } else {
        acc0 += __uint_as_float(rv.x);
      }
    }
  }

  if constexpr (!FUSED_WR) {
    if constexpr (HALF2) {
      reinterpret_cast<float2*>(dst_buf)[idx] = make_float2(acc0, acc1);
    } else {
      dst_buf[idx] = acc0;
    }
  } else {
    (void)R;
    if constexpr (HALF2) {
      const int64_t elem0 = idx << 1;
      const int r = static_cast<int>(elem0 / D);
      const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
      const int D2 = D >> 1;
      const int d2 = d >> 1;
      float2* st2 = reinterpret_cast<float2*>(streams + static_cast<int64_t>(r) * 3 * D);
      const float2 s0 = st2[d2];
      const float2 s1 = st2[D2 + d2];
      const float2 s2 = st2[2 * D2 + d2];
      st2[d2]          = make_float2(fmaf(ret0, s0.x, wr0 * acc0), fmaf(ret0, s0.y, wr0 * acc1));
      st2[D2 + d2]     = make_float2(fmaf(ret1, s1.x, wr1 * acc0), fmaf(ret1, s1.y, wr1 * acc1));
      st2[2 * D2 + d2] = make_float2(fmaf(ret2, s2.x, wr2 * acc0), fmaf(ret2, s2.y, wr2 * acc1));
    } else {
      const int r = static_cast<int>(idx / D);
      const int d = static_cast<int>(idx - static_cast<int64_t>(r) * D);
      float* st = streams + static_cast<int64_t>(r) * 3 * D;
      st[d]         = fmaf(ret0, st[d],         wr0 * acc0);
      st[D + d]     = fmaf(ret1, st[D + d],     wr1 * acc0);
      st[2 * D + d] = fmaf(ret2, st[2 * D + d], wr2 * acc0);
    }
  }
}

// Zero-stack-frame generic LL8 Direct-PUSH AllReduce for any world in [2..8].
template <bool HALF2, bool FUSED_WR>
__global__ void __launch_bounds__(256) m5_ll8_ar_generic_kernel(
    Ll8Peers8 peers, int rank, int world, bool is_host_ring,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n_pkts = HALF2 ? (n >> 1) : n;
  if (idx >= n_pkts) return;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;

  float self_f0 = 0.0f, self_f1 = 0.0f;
  uint2 pkt;
  if constexpr (HALF2) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const __half2 h2 = __floats2half2_rn(v2.x, v2.y);
    const float2 q2 = __half22float2(h2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h2), seq);
  } else {
    self_f0 = src_buf[idx];
    pkt = make_uint2(__float_as_uint(self_f0), seq);
  }

  uint2* my_ring = m5_sel8_u2(peers, rank);
  const size_t wr_off = (static_cast<size_t>(slot) * world + rank) * ll8_stride + idx;
  if (is_host_ring) {
    m5_st_u2_vol(my_ring + wr_off, pkt);
  } else {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world && p != rank) {
        m5_st_u2_vol(peers.ptr[p] + wr_off, pkt);
      }
    }
  }

  uint2* my_base = my_ring + static_cast<size_t>(slot) * world * ll8_stride;
  float acc0 = 0.0f, acc1 = 0.0f;
  unsigned long long t_end = 0ULL;
  bool timed_out = false;
  for (int p = 0; p < world; ++p) {
    if (p == rank) {
      acc0 += self_f0;
      if constexpr (HALF2) acc1 += self_f1;
    } else {
      const uint2 rv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + idx,
                                        seq, is_host_ring, t_end, timed_out);
      if (timed_out) return;
      if constexpr (HALF2) {
        const float2 pf = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
        acc0 += pf.x;
        acc1 += pf.y;
      } else {
        acc0 += __uint_as_float(rv.x);
      }
    }
  }

  if constexpr (!FUSED_WR) {
    if constexpr (HALF2) {
      reinterpret_cast<float2*>(dst_buf)[idx] = make_float2(acc0, acc1);
    } else {
      dst_buf[idx] = acc0;
    }
  } else {
    (void)R;
    if constexpr (HALF2) {
      const int64_t elem0 = idx << 1;
      const int r = static_cast<int>(elem0 / D);
      const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
      const int D2 = D >> 1;
      const int d2 = d >> 1;
      float2* st2 = reinterpret_cast<float2*>(streams + static_cast<int64_t>(r) * 3 * D);
      const float2 s0 = st2[d2];
      const float2 s1 = st2[D2 + d2];
      const float2 s2 = st2[2 * D2 + d2];
      st2[d2]          = make_float2(fmaf(ret0, s0.x, wr0 * acc0), fmaf(ret0, s0.y, wr0 * acc1));
      st2[D2 + d2]     = make_float2(fmaf(ret1, s1.x, wr1 * acc0), fmaf(ret1, s1.y, wr1 * acc1));
      st2[2 * D2 + d2] = make_float2(fmaf(ret2, s2.x, wr2 * acc0), fmaf(ret2, s2.y, wr2 * acc1));
    } else {
      const int r = static_cast<int>(idx / D);
      const int d = static_cast<int>(idx - static_cast<int64_t>(r) * D);
      float* st = streams + static_cast<int64_t>(r) * 3 * D;
      st[d]         = fmaf(ret0, st[d],         wr0 * acc0);
      st[D + d]     = fmaf(ret1, st[D + d],     wr1 * acc0);
      st[2 * D + d] = fmaf(ret2, st[2 * D + d], wr2 * acc0);
    }
  }
}

// ---- Pillar 2C: Full Fused LL16-BF16 (NVLink 16B uint4) / Tear-Free LL8-BF16 (PCIe P2P 8B uint2) ----
// Disjoint ring partition inside d_ll8_ring:
//   - LL8-F16 / FP32 use lower half [0 .. ll8_stride/2) uint2s
//   - LL16-BF16 uses upper half [ll8_stride/2 .. ll8_stride) uint2s (256B-aligned uint4s, 0% seq collision!)
__device__ __forceinline__ uint3 m5_ll16_spin_wait(const uint4* mp, uint16_t seq16, unsigned long long& t_end, bool& timed_out) {
  static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16, "uint4 must be 16B-aligned for dual-u64 LL16");
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  const unsigned long long* q = reinterpret_cast<const unsigned long long*>(mp);
  uint32_t spins = 0u;
  unsigned long long lo = 0ULL;
  for (;;) {
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(lo) : "l"(q) : "memory");
    if (static_cast<uint16_t>(lo >> 48) == seq16) break;
    if ((++spins & 16383u) == 0u) {
      if (!t_end) t_end = m5_gtime() + kTimeoutNs;
      else if (m5_gtime() > t_end) {
        timed_out = true;
#if defined(__CUDA_ARCH__)
        asm("trap;");
#endif
        return make_uint3(0u, 0u, 0u);
      }
    }
  }
  unsigned long long hi = 0ULL;
  for (;;) {
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(hi) : "l"(q + 1) : "memory");
    if (static_cast<uint16_t>(hi >> 48) == seq16) break;
    if ((++spins & 16383u) == 0u) {
      if (!t_end) t_end = m5_gtime() + kTimeoutNs;
      else if (m5_gtime() > t_end) {
        timed_out = true;
#if defined(__CUDA_ARCH__)
        asm("trap;");
#endif
        return make_uint3(0u, 0u, 0u);
      }
    }
  }
  const uint32_t q01 = static_cast<uint32_t>(lo & 0xFFFFFFFFULL);
  const uint32_t q23 = static_cast<uint32_t>((lo >> 32) & 0xFFFFULL) |
                       (static_cast<uint32_t>(hi & 0xFFFFULL) << 16);
  const uint32_t q45 = static_cast<uint32_t>((hi >> 16) & 0xFFFFFFFFULL);
  return make_uint3(q01, q23, q45);
}

// Device-scope PTX ISA §8.2/§8.4 acquire/release/relaxed primitives (sm_70+, 0 MEMBAR.ALL.SYS!).
__device__ __forceinline__ uint32_t m5_atom_add_u32_acq_rel_gpu(uint32_t* p, uint32_t v) {
  uint32_t old;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
#else
  __threadfence();
  old = atomicAdd(p, v);
  __threadfence();
#endif
  return old;
}
__device__ __forceinline__ void m5_st_u32_rel_gpu(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  __threadfence();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ uint32_t m5_ld_u32_acq_gpu(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence();
#endif
  return v;
}
__device__ __forceinline__ void m5_st_u32_rlx_gpu(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ void m5_st_f32_rlx_gpu(float* p, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#else
  asm volatile("st.volatile.global.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#endif
}
__device__ __forceinline__ float m5_ld_f32_rlx_gpu(const float* p) {
  float v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#endif
  return v;
}

__device__ __forceinline__ void m5_rowbar_wait(const uint32_t* p_seq, uint32_t seq, unsigned long long& t_end) {
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  uint32_t spins = 0u;
  while (m5_ld_u32_acq_gpu(p_seq) != seq) {
    if ((++spins & 16383u) == 0u) {
      if (!t_end) t_end = m5_gtime() + kTimeoutNs;
      else if (m5_gtime() > t_end) {
#if defined(__CUDA_ARCH__)
        asm("trap;");
#endif
        return;
      }
    }
  }
}

// Symmetric BF16 Push-All + Poll-All + Fixed-Rank-Order Reduce over `elems_cta` (tail-guarded for LL16!) into SMEM `s_out`.
// `pkt0_arg` is caller-provided disjoint packet offset (in uint4 packets when USE_LL16, or elem_off >> 1 when LL8).
template <int WORLD, bool USE_LL16>
__device__ __forceinline__ bool m5_bf16_ar_slice_smem(
    Ll8Peers8 peers, int rank, int world,
    uint32_t seq, int slot, size_t ll8_stride,
    const float* __restrict__ src_slice, size_t pkt0_arg, int elems_cta,
    float* __restrict__ s_out, unsigned long long& t_end) {
  const int tid = static_cast<int>(threadIdx.x);
  const int eff_w = (WORLD > 0) ? WORLD : world;
  bool timed_out = false;

  if constexpr (USE_LL16) {
    const size_t stride_u4 = ll8_stride >> 1;
    const size_t half_u4 = stride_u4 >> 1;  // upper half: 100% disjoint from LL8!
    const size_t slot_base_u4 = static_cast<size_t>(slot) * static_cast<size_t>(eff_w) * stride_u4;
    const size_t wr_rank_u4 = slot_base_u4 + static_cast<size_t>(rank) * stride_u4 + half_u4;
    const size_t pkt0 = pkt0_arg;
    const int n_pkts = (elems_cta + 5) / 6;

    // Phase 1A: Push-All (dual 8B scalar u64 = 6xBF16 + independent 16-bit seq16 per 64-bit half)
    const uint16_t seq16 = m5_ll16_seq16(seq);
    const unsigned long long seq16_hi = static_cast<unsigned long long>(seq16) << 48;
    for (int p = tid; p < n_pkts; p += 128) {
      const int loc = p * 6;
      float v0, v1, v2, v3, v4, v5;
      if (loc + 6 <= elems_cta) {
        v0 = __ldg(src_slice + loc + 0);
        v1 = __ldg(src_slice + loc + 1);
        v2 = __ldg(src_slice + loc + 2);
        v3 = __ldg(src_slice + loc + 3);
        v4 = __ldg(src_slice + loc + 4);
        v5 = __ldg(src_slice + loc + 5);
      } else {
        v0 = (loc + 0 < elems_cta) ? __ldg(src_slice + loc + 0) : 0.0f;
        v1 = (loc + 1 < elems_cta) ? __ldg(src_slice + loc + 1) : 0.0f;
        v2 = (loc + 2 < elems_cta) ? __ldg(src_slice + loc + 2) : 0.0f;
        v3 = (loc + 3 < elems_cta) ? __ldg(src_slice + loc + 3) : 0.0f;
        v4 = (loc + 4 < elems_cta) ? __ldg(src_slice + loc + 4) : 0.0f;
        v5 = (loc + 5 < elems_cta) ? __ldg(src_slice + loc + 5) : 0.0f;
      }
      const uint32_t q01 = m5_f32x2_to_bf16x2(v0, v1);
      const uint32_t q23 = m5_f32x2_to_bf16x2(v2, v3);
      const uint32_t q45 = m5_f32x2_to_bf16x2(v4, v5);
      const float2 f01 = m5_bf16x2_to_f32x2(q01);
      const float2 f23 = m5_bf16x2_to_f32x2(q23);
      const float2 f45 = m5_bf16x2_to_f32x2(q45);
      if (loc + 6 <= elems_cta) {
        s_out[loc + 0] = f01.x;
        s_out[loc + 1] = f01.y;
        s_out[loc + 2] = f23.x;
        s_out[loc + 3] = f23.y;
        s_out[loc + 4] = f45.x;
        s_out[loc + 5] = f45.y;
      } else {
        if (loc + 0 < elems_cta) s_out[loc + 0] = f01.x;
        if (loc + 1 < elems_cta) s_out[loc + 1] = f01.y;
        if (loc + 2 < elems_cta) s_out[loc + 2] = f23.x;
        if (loc + 3 < elems_cta) s_out[loc + 3] = f23.y;
        if (loc + 4 < elems_cta) s_out[loc + 4] = f45.x;
        if (loc + 5 < elems_cta) s_out[loc + 5] = f45.y;
      }
      const unsigned long long lo = static_cast<unsigned long long>(q01) |
                                    (static_cast<unsigned long long>(q23 & 0xFFFFu) << 32) | seq16_hi;
      const unsigned long long hi = static_cast<unsigned long long>(q23 >> 16) |
                                    (static_cast<unsigned long long>(q45) << 16) | seq16_hi;
      const size_t off = wr_rank_u4 + pkt0 + static_cast<size_t>(p);
      if constexpr (WORLD == 2) {
        uint4* dst_p = reinterpret_cast<uint4*>((rank == 0) ? peers.ptr[1] : peers.ptr[0]);
        m5_st_ll16_pkt(dst_p + off, lo, hi);
      } else if constexpr (WORLD == 4) {
        uint4* p0 = reinterpret_cast<uint4*>(peers.ptr[0]);
        uint4* p1 = reinterpret_cast<uint4*>(peers.ptr[1]);
        uint4* p2 = reinterpret_cast<uint4*>(peers.ptr[2]);
        uint4* p3 = reinterpret_cast<uint4*>(peers.ptr[3]);
        if (rank == 0) {
          m5_st_ll16_pkt(p1 + off, lo, hi); m5_st_ll16_pkt(p2 + off, lo, hi); m5_st_ll16_pkt(p3 + off, lo, hi);
        } else if (rank == 1) {
          m5_st_ll16_pkt(p2 + off, lo, hi); m5_st_ll16_pkt(p3 + off, lo, hi); m5_st_ll16_pkt(p0 + off, lo, hi);
        } else if (rank == 2) {
          m5_st_ll16_pkt(p3 + off, lo, hi); m5_st_ll16_pkt(p0 + off, lo, hi); m5_st_ll16_pkt(p1 + off, lo, hi);
        } else {
          m5_st_ll16_pkt(p0 + off, lo, hi); m5_st_ll16_pkt(p1 + off, lo, hi); m5_st_ll16_pkt(p2 + off, lo, hi);
        }
      } else {
        for (int step = 1; step < eff_w; ++step) {
          int pr = rank + step;
          if (pr >= eff_w) pr -= eff_w;
          uint4* dst_p = reinterpret_cast<uint4*>(m5_sel8_u2(peers, pr));
          m5_st_ll16_pkt(dst_p + off, lo, hi);
        }
      }
    }

    // Phase 1B: Poll-All (dual-u64 seq16) + Fixed-Rank-Order Reduce (bit-exact across all ranks!)
    const uint4* my_slot_u4 = reinterpret_cast<const uint4*>(m5_sel8_u2(peers, rank)) + slot_base_u4 + half_u4;
    for (int p = tid; p < n_pkts; p += 128) {
      const int loc = p * 6;
      const float sf0 = (loc + 0 < elems_cta) ? s_out[loc + 0] : 0.0f;
      const float sf1 = (loc + 1 < elems_cta) ? s_out[loc + 1] : 0.0f;
      const float sf2 = (loc + 2 < elems_cta) ? s_out[loc + 2] : 0.0f;
      const float sf3 = (loc + 3 < elems_cta) ? s_out[loc + 3] : 0.0f;
      const float sf4 = (loc + 4 < elems_cta) ? s_out[loc + 4] : 0.0f;
      const float sf5 = (loc + 5 < elems_cta) ? s_out[loc + 5] : 0.0f;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
      if constexpr (WORLD > 0) {
#pragma unroll
        for (int pr = 0; pr < WORLD; ++pr) {
          if (pr == rank) {
            a0 += sf0; a1 += sf1; a2 += sf2; a3 += sf3; a4 += sf4; a5 += sf5;
          } else {
            const uint3 rv = m5_ll16_spin_wait(
                my_slot_u4 + static_cast<size_t>(pr) * stride_u4 + pkt0 + static_cast<size_t>(p), seq16, t_end, timed_out);
            if (timed_out) break;
            const float2 f01 = m5_bf16x2_to_f32x2(rv.x);
            const float2 f23 = m5_bf16x2_to_f32x2(rv.y);
            const float2 f45 = m5_bf16x2_to_f32x2(rv.z);
            a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y; a4 += f45.x; a5 += f45.y;
          }
        }
      } else {
        for (int pr = 0; pr < eff_w; ++pr) {
          if (pr == rank) {
            a0 += sf0; a1 += sf1; a2 += sf2; a3 += sf3; a4 += sf4; a5 += sf5;
          } else {
            const uint3 rv = m5_ll16_spin_wait(
                my_slot_u4 + static_cast<size_t>(pr) * stride_u4 + pkt0 + static_cast<size_t>(p), seq16, t_end, timed_out);
            if (timed_out) break;
            const float2 f01 = m5_bf16x2_to_f32x2(rv.x);
            const float2 f23 = m5_bf16x2_to_f32x2(rv.y);
            const float2 f45 = m5_bf16x2_to_f32x2(rv.z);
            a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y; a4 += f45.x; a5 += f45.y;
          }
        }
      }
      if (timed_out) return false;
      if (loc + 6 <= elems_cta) {
        s_out[loc + 0] = a0; s_out[loc + 1] = a1;
        s_out[loc + 2] = a2; s_out[loc + 3] = a3;
        s_out[loc + 4] = a4; s_out[loc + 5] = a5;
      } else {
        if (loc + 0 < elems_cta) s_out[loc + 0] = a0;
        if (loc + 1 < elems_cta) s_out[loc + 1] = a1;
        if (loc + 2 < elems_cta) s_out[loc + 2] = a2;
        if (loc + 3 < elems_cta) s_out[loc + 3] = a3;
        if (loc + 4 < elems_cta) s_out[loc + 4] = a4;
        if (loc + 5 < elems_cta) s_out[loc + 5] = a5;
      }
    }
  } else {
    // Tear-free 8B uint2 (2xBF16 + seq) for PCIe P2P (zero 16B TLP split risk!)
    const size_t slot_base_u2 = static_cast<size_t>(slot) * static_cast<size_t>(eff_w) * ll8_stride;
    const size_t wr_rank_u2 = slot_base_u2 + static_cast<size_t>(rank) * ll8_stride;
    const size_t pkt0 = pkt0_arg;
    const int n_pkts = elems_cta >> 1;
    const float2* src2 = reinterpret_cast<const float2*>(src_slice);
    float2* s_out2 = reinterpret_cast<float2*>(s_out);

    for (int p = tid; p < n_pkts; p += 128) {
      const float2 v2 = __ldg(src2 + p);
      const uint32_t b2 = m5_f32x2_to_bf16x2(v2.x, v2.y);
      s_out2[p] = m5_bf16x2_to_f32x2(b2);
      const uint2 pkt = make_uint2(b2, seq);
      const size_t off = wr_rank_u2 + pkt0 + static_cast<size_t>(p);
      if constexpr (WORLD == 2) {
        uint2* dst_p = (rank == 0) ? peers.ptr[1] : peers.ptr[0];
        m5_st_u2_vol(dst_p + off, pkt);
      } else if constexpr (WORLD == 4) {
        if (rank == 0) {
          m5_st_u2_vol(peers.ptr[1] + off, pkt); m5_st_u2_vol(peers.ptr[2] + off, pkt); m5_st_u2_vol(peers.ptr[3] + off, pkt);
        } else if (rank == 1) {
          m5_st_u2_vol(peers.ptr[2] + off, pkt); m5_st_u2_vol(peers.ptr[3] + off, pkt); m5_st_u2_vol(peers.ptr[0] + off, pkt);
        } else if (rank == 2) {
          m5_st_u2_vol(peers.ptr[3] + off, pkt); m5_st_u2_vol(peers.ptr[0] + off, pkt); m5_st_u2_vol(peers.ptr[1] + off, pkt);
        } else {
          m5_st_u2_vol(peers.ptr[0] + off, pkt); m5_st_u2_vol(peers.ptr[1] + off, pkt); m5_st_u2_vol(peers.ptr[2] + off, pkt);
        }
      } else {
        for (int step = 1; step < eff_w; ++step) {
          int pr = rank + step;
          if (pr >= eff_w) pr -= eff_w;
          m5_st_u2_vol(m5_sel8_u2(peers, pr) + off, pkt);
        }
      }
    }

    const uint2* my_slot_u2 = m5_sel8_u2(peers, rank) + slot_base_u2;
    for (int p = tid; p < n_pkts; p += 128) {
      const float2 sf = s_out2[p];
      float a0 = 0.0f, a1 = 0.0f;
      if constexpr (WORLD > 0) {
#pragma unroll
        for (int pr = 0; pr < WORLD; ++pr) {
          if (pr == rank) {
            a0 += sf.x; a1 += sf.y;
          } else {
            const uint2 rv = m5_ll8_spin_wait(
                my_slot_u2 + static_cast<size_t>(pr) * ll8_stride + pkt0 + static_cast<size_t>(p),
                seq, false, t_end, timed_out);
            if (timed_out) {
#if defined(__CUDA_ARCH__)
              asm("trap;");
#endif
              break;
            }
            const float2 f01 = m5_bf16x2_to_f32x2(rv.x);
            a0 += f01.x; a1 += f01.y;
          }
        }
      } else {
        for (int pr = 0; pr < eff_w; ++pr) {
          if (pr == rank) {
            a0 += sf.x; a1 += sf.y;
          } else {
            const uint2 rv = m5_ll8_spin_wait(
                my_slot_u2 + static_cast<size_t>(pr) * ll8_stride + pkt0 + static_cast<size_t>(p),
                seq, false, t_end, timed_out);
            if (timed_out) {
#if defined(__CUDA_ARCH__)
              asm("trap;");
#endif
              break;
            }
            const float2 f01 = m5_bf16x2_to_f32x2(rv.x);
            a0 += f01.x; a1 += f01.y;
          }
        }
      }
      if (timed_out) return false;
      s_out2[p] = make_float2(a0, a1);
    }
  }
  return true;
}

// Deterministic self-resetting multi-CTA RowBar reduction for 1 or 2 norms (blockDim == 128 = 4 warps).
// All cross-CTA barrier payloads use PTX GPU-scoped relaxed/acq_rel/release/acquire ops (bypassing SM L1 to coherent L2).
// Broadcast of inv_a/inv_b across __syncthreads() uses a dedicated volatile shared buffer (`sh_inv[2]`)
// rather than reusing `wsum_a[0]` so nvcc PRE cannot hoist an LDS before BAR.SYNC 0x0 on tid != 0 edges.
template <bool DUAL_BAR>
__device__ __forceinline__ void m5_rowbar_finalize(
    float sq_a, float sq_b, int r, int cta_id, int C, int D, float eps,
    uint32_t seq, M5RowBar* d_row_bars,
    float* wsum_a, float* wsum_b, volatile float* sh_inv,
    unsigned long long& t_end, float& inv_a_out, float& inv_b_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  sq_a = m5_warp_sum(sq_a);
  if constexpr (DUAL_BAR) sq_b = m5_warp_sum(sq_b);
  if (lane == 0) {
    wsum_a[warp] = sq_a;
    if constexpr (DUAL_BAR) wsum_b[warp] = sq_b;
  }
  __syncthreads();
  if (tid == 0) {
    const float cta_a = wsum_a[0] + wsum_a[1] + wsum_a[2] + wsum_a[3];
    const float cta_b = DUAL_BAR ? (wsum_b[0] + wsum_b[1] + wsum_b[2] + wsum_b[3]) : 0.0f;
    if (C == 1) {
      sh_inv[0] = rsqrtf(cta_a / static_cast<float>(D) + eps);
      if constexpr (DUAL_BAR) sh_inv[1] = rsqrtf(cta_b / static_cast<float>(D) + eps);
    } else {
      M5RowBar& bar = d_row_bars[r];
      m5_st_f32_rlx_gpu(&bar.partial_a[cta_id], cta_a);
      if constexpr (DUAL_BAR) m5_st_f32_rlx_gpu(&bar.partial_b[cta_id], cta_b);
      const uint32_t arrived = m5_atom_add_u32_acq_rel_gpu(&bar.cnt, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_a = 0.0f;
        float full_b = 0.0f;
        for (int c = 0; c < C; ++c) {
          full_a += m5_ld_f32_rlx_gpu(&bar.partial_a[c]);
          if constexpr (DUAL_BAR) full_b += m5_ld_f32_rlx_gpu(&bar.partial_b[c]);
        }
        const float ia = rsqrtf(full_a / static_cast<float>(D) + eps);
        const float ib = DUAL_BAR ? rsqrtf(full_b / static_cast<float>(D) + eps) : 0.0f;
        m5_st_u32_rlx_gpu(&bar.cnt, 0u);
        m5_st_f32_rlx_gpu(&bar.inv_a, ia);
        if constexpr (DUAL_BAR) m5_st_f32_rlx_gpu(&bar.inv_b, ib);
        m5_st_u32_rel_gpu(&bar.seq, seq);
        sh_inv[0] = ia;
        if constexpr (DUAL_BAR) sh_inv[1] = ib;
      } else {
        m5_rowbar_wait(&bar.seq, seq, t_end);
        sh_inv[0] = m5_ld_f32_rlx_gpu(&bar.inv_a);
        if constexpr (DUAL_BAR) sh_inv[1] = m5_ld_f32_rlx_gpu(&bar.inv_b);
      }
    }
  }
  __syncthreads();
  inv_a_out = sh_inv[0];
  inv_b_out = DUAL_BAR ? sh_inv[1] : 0.0f;
}

// Kernel A: Full Fused LL16/LL8-BF16 AllReduce + WideResWrite + [Dual]ReadRMSNorm.
// Grid: dim3(C, R), Block: 128, Dynamic SMEM: (DUAL_READ ? 2 : 1) * (D / C) * sizeof(float).
template <int WORLD, bool USE_LL16, bool DUAL_READ>
__global__ void __launch_bounds__(128, 4) m5_ll16_bf16_ar_wide_res_rmsnorm_kernel(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* __restrict__ d_row_bars, int C,
    const float* __restrict__ src_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa, float* __restrict__ out_a,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb, float* __restrict__ out_b,
    float eps, int R, int D) {
  extern __shared__ float s_mem[];
  __shared__ float wsum_a[4];
  __shared__ float wsum_b[4];

  const int cta_id = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || cta_id >= C) return;
  const int tid = static_cast<int>(threadIdx.x);

  const int elems_cta = D / C;
  const int col0 = cta_id * elems_cta;
  float* s_va = s_mem;
  float* s_vb = DUAL_READ ? (s_mem + elems_cta) : nullptr;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  unsigned long long t_end = 0ULL;

  // Step 1: Symmetric BF16 AllReduce into s_va[0..elems_cta).
  const size_t elem_off = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(col0);
  const size_t pkt0 = USE_LL16 ? (static_cast<size_t>(r * C + cta_id) * static_cast<size_t>((elems_cta + 5) / 6))
                               : (elem_off >> 1);
  const bool ar_ok = m5_bf16_ar_slice_smem<WORLD, USE_LL16>(
      peers, rank, world, seq, slot, ll8_stride, src_buf + elem_off, pkt0, elems_cta, s_va, t_end);
  if (__syncthreads_or(!ar_ok)) return;

  // Step 2: Coalesced float4 WideResWrite + [Dual]Read + partial sum-of-squares.
  const int e4 = elems_cta >> 2;
  float* st_row = streams + static_cast<int64_t>(r) * 3 * D;
  float4* s04 = reinterpret_cast<float4*>(st_row + col0);
  float4* s14 = reinterpret_cast<float4*>(st_row + D + col0);
  float4* s24 = reinterpret_cast<float4*>(st_row + 2 * D + col0);
  float4* sva4 = reinterpret_cast<float4*>(s_va);
  float4* svb4 = DUAL_READ ? reinterpret_cast<float4*>(s_vb) : nullptr;

  float sq_a = 0.0f;
  float sq_b = 0.0f;
  for (int i = tid; i < e4; i += 128) {
    const float4 u = sva4[i];
    const float4 oa = s04[i], ob = s14[i], oc = s24[i];
    const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                 fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
    const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                 fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
    const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                 fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
    s04[i] = a;
    s14[i] = b;
    s24[i] = c;
    const float4 va = make_float4(r0a * a.x + r1a * b.x + r2a * c.x, r0a * a.y + r1a * b.y + r2a * c.y,
                                  r0a * a.z + r1a * b.z + r2a * c.z, r0a * a.w + r1a * b.w + r2a * c.w);
    sva4[i] = va;
    sq_a = fmaf(va.x, va.x, fmaf(va.y, va.y, fmaf(va.z, va.z, fmaf(va.w, va.w, sq_a))));
    if constexpr (DUAL_READ) {
      const float4 vb = make_float4(r0b * a.x + r1b * b.x + r2b * c.x, r0b * a.y + r1b * b.y + r2b * c.y,
                                    r0b * a.z + r1b * b.z + r2b * c.z, r0b * a.w + r1b * b.w + r2b * c.w);
      svb4[i] = vb;
      sq_b = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, fmaf(vb.z, vb.z, fmaf(vb.w, vb.w, sq_b))));
    }
  }

  // Step 3: Deterministic self-resetting RowBar reduction.
  __shared__ volatile float sh_inv[2];
  float inv_a = 1.0f, inv_b = 1.0f;
  m5_rowbar_finalize<DUAL_READ>(sq_a, sq_b, r, cta_id, C, D, eps, seq, d_row_bars, wsum_a, wsum_b, sh_inv, t_end, inv_a, inv_b);

  // Step 4: Coalesced float4 normalized output stores.
  const float4* wa4 = reinterpret_cast<const float4*>(nwa + col0);
  float4* ya4 = reinterpret_cast<float4*>(out_a + elem_off);
  const float4* wb4 = DUAL_READ ? reinterpret_cast<const float4*>(nwb + col0) : nullptr;
  float4* yb4 = DUAL_READ ? reinterpret_cast<float4*>(out_b + elem_off) : nullptr;
  for (int i = tid; i < e4; i += 128) {
    const float4 va = sva4[i];
    const float4 wa = __ldg(wa4 + i);
    ya4[i] = make_float4(va.x * inv_a * wa.x, va.y * inv_a * wa.y, va.z * inv_a * wa.z, va.w * inv_a * wa.w);
    if constexpr (DUAL_READ) {
      const float4 vb = svb4[i];
      const float4 wb = __ldg(wb4 + i);
      yb4[i] = make_float4(vb.x * inv_b * wb.x, vb.y * inv_b * wb.y, vb.z * inv_b * wb.z, vb.w * inv_b * wb.w);
    }
  }
}

// Kernel B: Fused MoE AllReduce([z_out (R*D_lat) | u_sh (R*D)]) + routed_norm(z_out -> z_norm_out).
// Grid: dim3(1 + C_u, R), Block: 128, Dynamic SMEM: max(D_lat, D / C_u) * sizeof(float).
template <int WORLD, bool USE_LL16>
__global__ void __launch_bounds__(128, 4) m5_ll16_bf16_ar_moe_routed_norm_kernel(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    int C_u, float* __restrict__ ar_buf,
    const float* __restrict__ routed_norm_w, float eps, float* __restrict__ z_norm_out,
    int R, int D_lat, int D) {
  extern __shared__ float s_buf[];
  __shared__ float wsum[4];
  __shared__ volatile float sh_inv;

  const int bx = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || bx > C_u) return;
  const int tid = static_cast<int>(threadIdx.x);

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  unsigned long long t_end = 0ULL;

  if (bx == 0) {
    const size_t z_off = static_cast<size_t>(r) * static_cast<size_t>(D_lat);
    const size_t pkt0 = USE_LL16 ? (static_cast<size_t>(r) * static_cast<size_t>((D_lat + 5) / 6)) : (z_off >> 1);
    const bool ar_ok = m5_bf16_ar_slice_smem<WORLD, USE_LL16>(
        peers, rank, world, seq, slot, ll8_stride, ar_buf + z_off, pkt0, D_lat, s_buf, t_end);
    if (__syncthreads_or(!ar_ok)) return;

    const int e4 = D_lat >> 2;
    const float4* sz4 = reinterpret_cast<const float4*>(s_buf);
    float sq = 0.0f;
    for (int i = tid; i < e4; i += 128) {
      const float4 v = sz4[i];
      sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    sq = m5_warp_sum(sq);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
      const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
      sh_inv = rsqrtf(ss / static_cast<float>(D_lat) + eps);
    }
    __syncthreads();
    const float inv = sh_inv;
    const float4* nw4 = reinterpret_cast<const float4*>(routed_norm_w);
    float4* dst4 = reinterpret_cast<float4*>(z_norm_out + z_off);
    for (int i = tid; i < e4; i += 128) {
      const float4 v = sz4[i];
      const float4 w = __ldg(nw4 + i);
      dst4[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
    }
  } else {
    const int u_cta = bx - 1;
    const int elems_cta = D / C_u;
    const int col0 = u_cta * elems_cta;
    const size_t u_off = static_cast<size_t>(R) * static_cast<size_t>(D_lat) +
                         static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(col0);
    const size_t pkt0 = USE_LL16 ? (static_cast<size_t>(R) * static_cast<size_t>((D_lat + 5) / 6) +
                                    static_cast<size_t>(r * C_u + u_cta) * static_cast<size_t>((elems_cta + 5) / 6))
                                 : (u_off >> 1);
    const bool ar_ok = m5_bf16_ar_slice_smem<WORLD, USE_LL16>(
        peers, rank, world, seq, slot, ll8_stride, ar_buf + u_off, pkt0, elems_cta, s_buf, t_end);
    if (__syncthreads_or(!ar_ok)) return;
    const int e4 = elems_cta >> 2;
    const float4* sb4 = reinterpret_cast<const float4*>(s_buf);
    float4* dst4 = reinterpret_cast<float4*>(ar_buf + u_off);
    for (int i = tid; i < e4; i += 128) {
      dst4[i] = sb4[i];
    }
  }
}

// Kernel C: Fused MTP AllReduce(ar_buf) + add2(mtp_x -> mtp_res) + RMSNorm(ffn_norm -> x_ffn, sc_norm -> x_sc).
// Grid: dim3(C, R), Block: 128, Dynamic SMEM: 2 * (D / C) * sizeof(float).
template <int WORLD, bool USE_LL16>
__global__ void __launch_bounds__(128, 4) m5_ll16_bf16_ar_add2_rmsnorm_kernel(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* __restrict__ d_row_bars, int C,
    const float* __restrict__ ar_buf, const float* __restrict__ mtp_x, float* __restrict__ mtp_res,
    const float* __restrict__ ffn_norm_w, float* __restrict__ x_ffn_out,
    const float* __restrict__ sc_norm_w, float* __restrict__ x_sc_out,
    float eps, int R, int D) {
  extern __shared__ float s_mem[];
  __shared__ float wsum_a[4];
  __shared__ float wsum_b[4];

  const int cta_id = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || cta_id >= C) return;
  const int tid = static_cast<int>(threadIdx.x);

  const int elems_cta = D / C;
  const int col0 = cta_id * elems_cta;
  float* s_res = s_mem;
  float* s_mx = s_mem + elems_cta;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;
  unsigned long long t_end = 0ULL;

  const size_t elem_off = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(col0);
  const size_t pkt0 = USE_LL16 ? (static_cast<size_t>(r * C + cta_id) * static_cast<size_t>((elems_cta + 5) / 6))
                               : (elem_off >> 1);
  const bool ar_ok = m5_bf16_ar_slice_smem<WORLD, USE_LL16>(
      peers, rank, world, seq, slot, ll8_stride, ar_buf + elem_off, pkt0, elems_cta, s_res, t_end);
  if (__syncthreads_or(!ar_ok)) return;

  const int e4 = elems_cta >> 2;
  const float4* mx4 = reinterpret_cast<const float4*>(mtp_x + elem_off);
  float4* res_dst4 = reinterpret_cast<float4*>(mtp_res + elem_off);
  float4* sres4 = reinterpret_cast<float4*>(s_res);
  float4* smx4 = reinterpret_cast<float4*>(s_mx);

  float sq_a = 0.0f;
  float sq_b = 0.0f;
  for (int i = tid; i < e4; i += 128) {
    const float4 u = sres4[i];
    const float4 mx = __ldg(mx4 + i);
    const float4 rv = make_float4(mx.x + u.x, mx.y + u.y, mx.z + u.z, mx.w + u.w);
    res_dst4[i] = rv;
    sres4[i] = rv;
    smx4[i] = mx;
    sq_a = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, sq_a))));
    sq_b = fmaf(mx.x, mx.x, fmaf(mx.y, mx.y, fmaf(mx.z, mx.z, fmaf(mx.w, mx.w, sq_b))));
  }

  __shared__ volatile float sh_inv[2];
  float inv_a = 1.0f, inv_b = 1.0f;
  m5_rowbar_finalize<true>(sq_a, sq_b, r, cta_id, C, D, eps, seq, d_row_bars, wsum_a, wsum_b, sh_inv, t_end, inv_a, inv_b);

  const float4* wa4 = reinterpret_cast<const float4*>(ffn_norm_w + col0);
  const float4* wb4 = reinterpret_cast<const float4*>(sc_norm_w + col0);
  float4* yffn4 = reinterpret_cast<float4*>(x_ffn_out + elem_off);
  float4* ysc4 = reinterpret_cast<float4*>(x_sc_out + elem_off);
  for (int i = tid; i < e4; i += 128) {
    const float4 rv = sres4[i];
    const float4 mx = smx4[i];
    const float4 wa = __ldg(wa4 + i);
    const float4 wb = __ldg(wb4 + i);
    yffn4[i] = make_float4(rv.x * inv_a * wa.x, rv.y * inv_a * wa.y, rv.z * inv_a * wa.z, rv.w * inv_a * wa.w);
    ysc4[i] = make_float4(mx.x * inv_b * wb.x, mx.y * inv_b * wb.y, mx.z * inv_b * wb.z, mx.w * inv_b * wb.w);
  }
}

__global__ void __launch_bounds__(256) m5_gather_rows_kernel(
    const float* __restrict__ pool, const int32_t* __restrict__ slot_ids,
    float* __restrict__ dst, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D) return;
  const int sl = slot_ids[r];
  dst[static_cast<int64_t>(r) * D + d] = pool[static_cast<int64_t>(sl) * D + d];
}

__global__ void __launch_bounds__(256) m5_scatter_rows_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ slot_ids,
    float* __restrict__ pool, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D) return;
  const int sl = slot_ids[r];
  pool[static_cast<int64_t>(sl) * D + d] = src[static_cast<int64_t>(r) * D + d];
}

// ---- Multi-GPU NVLink P2P AllReduce & Vocab Argmax ----
__global__ void __launch_bounds__(256) m5_f32_to_f16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + idx);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                    *reinterpret_cast<const uint32_t*>(&h1));
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = __float2half_rn(src[i]);
  }
}

__global__ void __launch_bounds__(256) m5_p2p_allreduce_f16_kernel(
    PeerPtrs8 peers, int rank, int world, float* __restrict__ dst, int64_t n) {
  if (world == 2 && (n & 7) == 0) {
    // Specialized 2-GPU 128-bit uint4 (8x FP16) coherent burst load (ideal for both NVLink P2P & Mapped-Host PCIe!).
    const int64_t n8 = n >> 3;
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.ptr[0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.ptr[1]);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n8;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      const uint4 v0 = (rank == 0) ? p0[idx] : m5_ld_u4_cv(p0 + idx);
      const uint4 v1 = (rank == 1) ? p1[idx] : m5_ld_u4_cv(p1 + idx);
      auto add2 = [](uint32_t a, uint32_t b) -> float2 {
        const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
        const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
        return make_float2(fa.x + fb.x, fa.y + fb.y);
      };
      const float2 r0 = add2(v0.x, v1.x);
      const float2 r1 = add2(v0.y, v1.y);
      const float2 r2 = add2(v0.z, v1.z);
      const float2 r3 = add2(v0.w, v1.w);
      d4[idx * 2 + 0] = make_float4(r0.x, r0.y, r1.x, r1.y);
      d4[idx * 2 + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
    }
    return;
  }
  if (world == 4 && (n & 7) == 0) {
    // Specialized 4-GPU NVLink 128-bit uint4 (8x FP16) conflict-free cyclic load + fixed 0..3 sum (0 stack frame!).
    const int64_t n8 = n >> 3;
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.ptr[0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.ptr[1]);
    const uint4* p2 = reinterpret_cast<const uint4*>(peers.ptr[2]);
    const uint4* p3 = reinterpret_cast<const uint4*>(peers.ptr[3]);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n8;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      uint4 v0, v1, v2, v3;
      if (rank == 0)      { v0 = p0[idx]; v1 = m5_ld_u4_cv(p1 + idx); v2 = m5_ld_u4_cv(p2 + idx); v3 = m5_ld_u4_cv(p3 + idx); }
      else if (rank == 1) { v1 = p1[idx]; v2 = m5_ld_u4_cv(p2 + idx); v3 = m5_ld_u4_cv(p3 + idx); v0 = m5_ld_u4_cv(p0 + idx); }
      else if (rank == 2) { v2 = p2[idx]; v3 = m5_ld_u4_cv(p3 + idx); v0 = m5_ld_u4_cv(p0 + idx); v1 = m5_ld_u4_cv(p1 + idx); }
      else                { v3 = p3[idx]; v0 = m5_ld_u4_cv(p0 + idx); v1 = m5_ld_u4_cv(p1 + idx); v2 = m5_ld_u4_cv(p2 + idx); }
      auto add4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> float2 {
        const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
        const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
        const float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&c));
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&d));
        return make_float2(((fa.x + fb.x) + fc.x) + fd.x, ((fa.y + fb.y) + fc.y) + fd.y);
      };
      const float2 r0 = add4(v0.x, v1.x, v2.x, v3.x);
      const float2 r1 = add4(v0.y, v1.y, v2.y, v3.y);
      const float2 r2 = add4(v0.z, v1.z, v2.z, v3.z);
      const float2 r3 = add4(v0.w, v1.w, v2.w, v3.w);
      d4[idx * 2 + 0] = make_float4(r0.x, r0.y, r1.x, r1.y);
      d4[idx * 2 + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
    }
    return;
  }
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        const uint2* pp = reinterpret_cast<const uint2*>(peers.ptr[p]) + idx;
        const uint2 raw = (p == rank) ? *pp : m5_ld_u2_cv(pp);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      }
    }
    reinterpret_cast<float4*>(dst)[idx] = make_float4(s0, s1, s2, s3);
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        if (p == rank) {
          s += __half2float(static_cast<const __half*>(peers.ptr[p])[i]);
        } else {
          const uint16_t raw_h = m5_ld_u16_cv(static_cast<const uint16_t*>(peers.ptr[p]) + i);
          s += __half2float(*reinterpret_cast<const __half*>(&raw_h));
        }
      }
    }
    dst[i] = s;
  }
}

// 1-Root FP16 P2P reduce + round-back: bcast_f16 may alias peers.ptr[p2p_root], so do NOT mark __restrict__.
// Each thread reads all peers at its own index `idx` before writing `bcast_f16[idx]` and `dst_f32[idx]`.
__global__ void __launch_bounds__(256) m5_p2p_allreduce_f16_root_kernel(
    PeerPtrs8 peers, int world, float* __restrict__ dst_f32, __half* bcast_f16, int64_t n) {
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        const uint2 raw = reinterpret_cast<const uint2*>(peers.ptr[p])[idx];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      }
    }
    const __half2 h0 = __floats2half2_rn(s0, s1);
    const __half2 h1 = __floats2half2_rn(s2, s3);
    reinterpret_cast<uint2*>(bcast_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    const float2 q0 = __half22float2(h0);
    const float2 q1 = __half22float2(h1);
    reinterpret_cast<float4*>(dst_f32)[idx] = make_float4(0.0f + q0.x, 0.0f + q0.y, 0.0f + q1.x, 0.0f + q1.y);
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) s += __half2float(static_cast<const __half*>(peers.ptr[p])[i]);
    }
    const __half h = __float2half_rn(s);
    bcast_f16[i] = h;
    dst_f32[i] = 0.0f + __half2float(h);
  }
}

__global__ void __launch_bounds__(256) m5_p2p_allreduce_f32_kernel(
    PeerPtrs8 peers, int rank, int world, float* __restrict__ dst, int64_t n) {
  if (world == 4 && (n & 3) == 0) {
    const int64_t n4 = n >> 2;
    const float4* p0 = reinterpret_cast<const float4*>(peers.ptr[0]);
    const float4* p1 = reinterpret_cast<const float4*>(peers.ptr[1]);
    const float4* p2 = reinterpret_cast<const float4*>(peers.ptr[2]);
    const float4* p3 = reinterpret_cast<const float4*>(peers.ptr[3]);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n4;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      float4 v0, v1, v2, v3;
      if (rank == 0)      { v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; }
      else if (rank == 1) { v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; }
      else if (rank == 2) { v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; }
      else                { v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; }
      d4[idx] = make_float4(((v0.x + v1.x) + v2.x) + v3.x,
                            ((v0.y + v1.y) + v2.y) + v3.y,
                            ((v0.z + v1.z) + v2.z) + v3.z,
                            ((v0.w + v1.w) + v2.w) + v3.w);
    }
    return;
  }
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        const float4 v = reinterpret_cast<const float4*>(peers.ptr[p])[idx];
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
      }
    }
    reinterpret_cast<float4*>(dst)[idx] = make_float4(s0, s1, s2, s3);
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) s += static_cast<const float*>(peers.ptr[p])[i];
    }
    dst[i] = s;
  }
}

__global__ void __launch_bounds__(64) m5_apply_logit_penalties_kernel(
    float* __restrict__ logits, int R, int V_local, int v0,
    const M5PenaltyDesc* __restrict__ descs) {
  const int r = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  if (r >= R) return;
  const M5PenaltyDesc& d = descs[r];
  if (t >= d.n) return;
  const int32_t gid = d.ids[t];
  const int32_t loc = gid - v0;
  if (loc < 0 || loc >= V_local) return;
  float* p = logits + static_cast<int64_t>(r) * V_local + loc;
  float v = *p;
  if (!isfinite(v)) return;
  const float rep_p = (isfinite(d.repeat_penalty) && d.repeat_penalty > 0.0f) ? d.repeat_penalty : 1.0f;
  v = (v > 0.0f) ? (v / rep_p) : (v * rep_p);
  v -= static_cast<float>(d.cnts[t]) * d.frequency_penalty + d.presence_penalty;
  *p = v;
}

__global__ void __launch_bounds__(256) m5_temp_verify_stats_kernel(
    const float* __restrict__ logits, int R, int V_local, int v0, float inv_t,
    const int32_t* __restrict__ probe_tok,
    double* __restrict__ max_out, double* __restrict__ sum_exp_out, float* __restrict__ probe_val_out) {
  __shared__ double sm_buf[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = logits + static_cast<int64_t>(r) * V_local;

  // Pass 1: exact max(z_i * inv_t) over finite entries
  double loc_max = -1.7976931348623157e+308;
  for (int i = tid; i < V_local; i += 256) {
    const float z = __ldg(row + i);
    if (isfinite(z)) {
      const double v = static_cast<double>(z * inv_t);
      if (v > loc_max) loc_max = v;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double ov = __shfl_xor_sync(0xFFFFFFFFu, loc_max, o);
    if (ov > loc_max) loc_max = ov;
  }
  if (lane == 0) sm_buf[warp] = loc_max;
  __syncthreads();
  if (warp == 0) {
    double v = (lane < 8) ? sm_buf[lane] : -1.7976931348623157e+308;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const double ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
      if (ov > v) v = ov;
    }
    if (lane == 0) sm_buf[0] = v;
  }
  __syncthreads();
  const double row_max = sm_buf[0];

  // Pass 2: exact double sum_exp = sum_i exp(double(z_i * inv_t) - row_max)
  double loc_sum = 0.0;
  if (row_max > -1e300) {
    for (int i = tid; i < V_local; i += 256) {
      const float z = __ldg(row + i);
      if (isfinite(z)) {
        loc_sum += exp(static_cast<double>(z * inv_t) - row_max);
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    loc_sum += __shfl_xor_sync(0xFFFFFFFFu, loc_sum, o);
  }
  if (lane == 0) sm_buf[warp] = loc_sum;
  __syncthreads();
  if (warp == 0) {
    double s = (lane < 8) ? sm_buf[lane] : 0.0;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    }
    if (lane == 0) {
      max_out[r] = row_max;
      sum_exp_out[r] = s;
      const int32_t pt = probe_tok ? probe_tok[r] : -1;
      probe_val_out[r] = (pt >= v0 && pt < v0 + V_local) ? row[pt - v0] : -__int_as_float(0x7f800000);
    }
  }
}

__global__ void __launch_bounds__(256) m5_argmax_kernel(
    const float* __restrict__ logits, int R, int V_local, int v0,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out,
    float* __restrict__ sum_exp_out) {
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  __shared__ float sse[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool want_se = (sum_exp_out != nullptr);
  const float* row = logits + static_cast<int64_t>(r) * V_local;
  const uint32_t* mrow = mask_words ? (mask_words + static_cast<int64_t>(r) * mask_stride_words) : nullptr;

  float bv = -FLT_MAX;
  int32_t bi = V_local;
  float bse = 0.0f;
  for (int i = tid; i < V_local; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      if (want_se) {
        if (bi >= V_local) {
          bv = v;
          bi = i;
          bse = 1.0f;
        } else if (v > bv) {
          bse = bse * __expf(bv - v) + 1.0f;
          bv = v;
          bi = i;
        } else {
          bse += __expf(v - bv);
          if (v == bv && i < bi) bi = i;
        }
      } else if (bi >= V_local || v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
      }
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
    const float ose = want_se ? __shfl_xor_sync(0xffffffffu, bse, m) : 0.0f;
    if (oi < V_local) {
      if (want_se) {
        if (bi >= V_local) {
          bv = ov;
          bi = oi;
          bse = ose;
        } else if (ov > bv) {
          bse = bse * __expf(bv - ov) + ose;
          bv = ov;
          bi = oi;
        } else {
          bse += ose * __expf(ov - bv);
          if (ov == bv && oi < bi) bi = oi;
        }
      } else if (bi >= V_local || ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
  }
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
    if (want_se) sse[warp] = bse;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    float fse = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (si[w] < V_local) {
        const float v = sv[w];
        const int32_t id = si[w];
        if (want_se) {
          const float se = sse[w];
          if (fi >= V_local) {
            fv = v;
            fi = id;
            fse = se;
          } else if (v > fv) {
            fse = fse * __expf(fv - v) + se;
            fv = v;
            fi = id;
          } else {
            fse += se * __expf(v - fv);
            if (v == fv && id < fi) fi = id;
          }
        } else if (fi >= V_local || v > fv || (v == fv && id < fi)) {
          fv = v;
          fi = id;
        }
      }
    }
    max_val_out[r] = fv;
    argmax_out[r] = (fi < V_local) ? (v0 + fi) : -1;
    if (sum_exp_out) sum_exp_out[r] = (fi < V_local) ? fse : 0.0f;
  }
}

// Exact deterministic local Top-K (1 <= K_req <= 128) over local vocab shard [v0, v0 + V_local).
// Uses 3-pass 11-11-10 radix histogram in 8 KB SMEM (matches spec::truncate_softmax tie-break & finiteness).
__global__ void __launch_bounds__(256) m5_logits_topk_kernel(
    const float* __restrict__ logits, int R, int V_local, int v0, int K_req,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    const int32_t* __restrict__ id_map,
    float* __restrict__ topk_vals_out, int32_t* __restrict__ topk_ids_out,
    int32_t* __restrict__ topk_cnt_out) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sh_warp_sum[8];
  __shared__ uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ int sh_rem, sh_total_valid, sh_out_cnt, sh_eq_cnt;
  __shared__ int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<int64_t>(r) * V_local;
  const uint32_t* mrow = mask_words ? (mask_words + static_cast<int64_t>(r) * mask_stride_words) : nullptr;
  float* out_v = topk_vals_out + static_cast<int64_t>(r) * K_req;
  int32_t* out_i = topk_ids_out + static_cast<int64_t>(r) * K_req;
  auto row_gid = [&](int idx) -> int { return id_map ? __ldg(id_map + idx) : (v0 + idx); };
  auto row_allowed = [&](int gid) -> bool { return (gid >= 0) && m5_tok_allowed(mrow, gid); };

  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  uint32_t my_valid = 0u;
  for (int i = tid; i < V_local; i += 256) {
    if (!row_allowed(row_gid(i))) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      ++my_valid;
      atomicAdd(&hist[float_to_ordered_u32(v) >> 21], 1u);
    }
  }
  uint32_t wv = my_valid;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) wv += __shfl_xor_sync(0xffffffffu, wv, m);
  if (lane == 0) sh_warp_sum[warp] = wv;
  __syncthreads();
  if (tid == 0) {
    uint32_t tot = 0u;
    for (int w = 0; w < 8; ++w) tot += sh_warp_sum[w];
    sh_total_valid = static_cast<int>(tot);
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const int total_valid = sh_total_valid;
  if (total_valid <= 0) {
    if (tid == 0) topk_cnt_out[r] = 0;
    return;
  }
  if (total_valid <= K_req) {
    for (int base = 0; base < V_local; base += 256) {
      const int i = base + tid;
      float v = 0.0f;
      int32_t gid = -1;
      bool ok = false;
      if (i < V_local) {
        gid = row_gid(i);
        if (row_allowed(gid)) {
          v = __ldg(row + i);
          ok = isfinite(v);
        }
      }
      if (!__syncthreads_or(ok ? 1 : 0)) continue;
      const unsigned mask = __ballot_sync(0xffffffffu, ok);
      if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
      __syncthreads();
      int w_off = 0;
      for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
      const int dst = sh_out_cnt + w_off + __popc(mask & ((1u << lane) - 1u));
      if (ok && dst < K_req) {
        out_v[dst] = v;
        out_i[dst] = gid;
      }
      __syncthreads();
      if (tid == 0) {
        int chunk_c = 0;
        for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
        sh_out_cnt += chunk_c;
      }
      __syncthreads();
    }
    if (tid == 0) topk_cnt_out[r] = sh_out_cnt;
    return;
  }

  m5_hist_find_bin_desc(hist, 2048, K_req, tid, warp, lane, sh_warp_sum, sh_b1, sh_rem);
  const uint32_t b1 = sh_b1;

  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = tid; i < V_local; i += 256) {
    if (!row_allowed(row_gid(i))) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      const uint32_t k = float_to_ordered_u32(v);
      if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047u], 1u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, sh_rem, tid, warp, lane, sh_warp_sum, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;

  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = tid; i < V_local; i += 256) {
    if (!row_allowed(row_gid(i))) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      const uint32_t k = float_to_ordered_u32(v);
      if ((k >> 10) == b12) atomicAdd(&hist[k & 1023u], 1u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 1024, sh_rem, tid, warp, lane, sh_warp_sum, sh_b3, sh_rem);
  if (tid == 0) {
    sh_thresh = (b12 << 10) | sh_b3;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  for (int base = 0; base < V_local; base += 256) {
    const int i = base + tid;
    float v = 0.0f;
    int32_t gid = -1;
    bool gt = false;
    if (i < V_local) {
      gid = row_gid(i);
      if (row_allowed(gid)) {
        v = __ldg(row + i);
        gt = isfinite(v) && (float_to_ordered_u32(v) > thresh);
      }
    }
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int dst = sh_out_cnt + w_off + __popc(mask & ((1u << lane) - 1u));
    if (gt && dst < K_req) {
      out_v[dst] = v;
      out_i[dst] = gid;
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_out_cnt += chunk_c;
    }
    __syncthreads();
  }

  for (int base = 0; base < V_local; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int i = base + tid;
    float v = 0.0f;
    int32_t gid = -1;
    bool eq = false;
    if (i < V_local) {
      gid = row_gid(i);
      if (row_allowed(gid)) {
        v = __ldg(row + i);
        eq = isfinite(v) && (float_to_ordered_u32(v) == thresh);
      }
    }
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int eq_idx = sh_eq_cnt + w_off + __popc(mask & ((1u << lane) - 1u));
    if (eq && eq_idx < need_eq) {
      const int dst = sh_out_cnt + eq_idx;
      if (dst < K_req) {
        out_v[dst] = v;
        out_i[dst] = gid;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_eq_cnt += chunk_c;
    }
    __syncthreads();
  }
  if (tid == 0) topk_cnt_out[r] = min(K_req, sh_out_cnt + min(need_eq, sh_eq_cnt));
}

// Native Ampere BF16 / F16 Tensor Core GEMM (zero cuBLAS DLL dependency, zero x_f16 scratch, CUDA-Graph safe!).
// Computes Y[R, M] = (+=) X[R, K] @ W[M, K]^T using 64x64x32 tiles, 2-stage cp.async.cg.16B for W,
// on-the-fly FP32->{BF16,F16} conversion for X, 32/32 bank-conflict-free XOR swizzle, ldmatrix + mma.m16n8k16.
template <bool IsBf16, bool AddToY>
__global__ void __launch_bounds__(128, 4) m5_gemm_f16_bf16_tc_kernel(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int R, int M, int K, int ld_x, int ld_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  alignas(16) __shared__ uint16_t sm_a[2][64][32];  // 8 KB
  alignas(16) __shared__ uint16_t sm_b[2][64][32];  // 8 KB (Total 16 KB -> 4 CTAs/SM sm_86, 6 sm_80!)

  const int bm0 = static_cast<int>(blockIdx.x) * 64;
  const int bn0 = static_cast<int>(blockIdx.y) * 64;
  if (bm0 >= M || bn0 >= R) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..1 (32 M-rows/warp -> 2 m16)
  const int wn = warp & 1;     // 0..1 (32 N-rows/warp -> 4 n8)
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }
  }

  auto load_stage = [&](int st, int k_base) {
    // 1. Issue cp.async.cg.16B for W[bm0..bm0+63, k_base..k_base+31] first so DMA overlaps with X conversion!
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * 128 + tid;
      const int r = idx >> 2;
      const int k8 = idx & 3;
      const int k8_swz = k8 ^ ((r >> 1) & 3);
      const bool av = (bm0 + r < M);
#if __CUDA_ARCH__ >= 800
      const void* ap = av ? static_cast<const void*>(W + static_cast<int64_t>(bm0 + r) * K + k_base + (k8 << 3))
                          : static_cast<const void*>(W);
      vx::gpu::cp_async_cg_16B_pred(&sm_a[st][r][k8_swz << 3], ap, av);
#else
      if constexpr (IsBf16) {
        uint4 packed_w = make_uint4(0u, 0u, 0u, 0u);
        if (av) {
          const uint4 raw = __ldg(reinterpret_cast<const uint4*>(W + static_cast<int64_t>(bm0 + r) * K + k_base + (k8 << 3)));
          auto bf2_to_f16_2 = [](uint32_t u) -> uint32_t {
            const __half2 h = __floats2half2_rn(__uint_as_float((u & 0xFFFFu) << 16),
                                                __uint_as_float(u & 0xFFFF0000u));
            return *reinterpret_cast<const uint32_t*>(&h);
          };
          packed_w = make_uint4(bf2_to_f16_2(raw.x), bf2_to_f16_2(raw.y),
                                bf2_to_f16_2(raw.z), bf2_to_f16_2(raw.w));
        }
        *reinterpret_cast<uint4*>(&sm_a[st][r][k8_swz << 3]) = packed_w;
      } else {
        const void* ap = av ? static_cast<const void*>(W + static_cast<int64_t>(bm0 + r) * K + k_base + (k8 << 3))
                            : static_cast<const void*>(W);
        vx::gpu::cp_async_cg_16B_pred(&sm_a[st][r][k8_swz << 3], ap, av);
      }
#endif
    }
    vx::gpu::cp_async_commit();

    // 2. Convert X[bn0..bn0+63, k_base..k_base+31] FP32 -> {BF16,F16} on-the-fly into sm_b[st]
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * 128 + tid;
      const int r = idx >> 2;
      const int k8 = idx & 3;
      const int k8_swz = k8 ^ ((r >> 1) & 3);
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (bn0 + r < R) {
        const float* xp = X + static_cast<int64_t>(bn0 + r) * ld_x + k_base + (k8 << 3);
        const float4 f0 = *reinterpret_cast<const float4*>(xp);
        const float4 f1 = *reinterpret_cast<const float4*>(xp + 4);
#if __CUDA_ARCH__ >= 800
        if constexpr (IsBf16) {
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
          const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
          packed = make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                              *reinterpret_cast<const uint32_t*>(&b1),
                              *reinterpret_cast<const uint32_t*>(&b2),
                              *reinterpret_cast<const uint32_t*>(&b3));
        } else {
          const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
          const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
          const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
          const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
          packed = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                              *reinterpret_cast<const uint32_t*>(&h1),
                              *reinterpret_cast<const uint32_t*>(&h2),
                              *reinterpret_cast<const uint32_t*>(&h3));
        }
#else
        const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
        const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
        const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
        const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
        packed = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2),
                            *reinterpret_cast<const uint32_t*>(&h3));
#endif
      }
      *reinterpret_cast<uint4*>(&sm_b[st][r][k8_swz << 3]) = packed;
    }
  };

  const int a_ld_r = wm * 32 + (lane & 15);
  const int a_ld_k8 = lane >> 4;
  const int b_ld_r = wn * 32 + (lane & 7);
  const int b_ld_k8 = (lane >> 3) & 1;

  load_stage(0, 0);
  int st = 0;
#pragma unroll 1
  for (int k = 0; k < K; k += 32) {
    const bool has_next = (k + 32 < K);
    if (has_next) {
      load_stage(st ^ 1, k + 32);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k8_off = ks * 2;
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r = a_ld_r + mi * 16;
        const int k8_swz = (k8_off + a_ld_k8) ^ ((r >> 1) & 3);
        const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_a[st][r][k8_swz << 3]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(af[mi][0]), "=r"(af[mi][1]), "=r"(af[mi][2]), "=r"(af[mi][3]) : "r"(sa));
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r = b_ld_r + ni * 8;
        const int k8_swz = (k8_off + b_ld_k8) ^ ((r >> 1) & 3);
        const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_b[st][r][k8_swz << 3]));
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(sb));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#if __CUDA_ARCH__ >= 800
          if constexpr (IsBf16) {
            vx::gpu::mma_m16n8k16_f32_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                           af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                          af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
          }
#else
          vx::gpu::mma_m16n8k16_f32_f16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                        af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
#endif
        }
      }
    }
    __syncthreads();
    st ^= 1;
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int out_lo = bm0 + wm * 32 + mi * 16 + g_id;
    const int out_hi = out_lo + 8;
    const bool vlo = (out_lo < M);
    const bool vhi = (out_hi < M);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = bn0 + wn * 32 + ni * 8 + 2 * t_id;
      const int c1 = c0 + 1;
      if (c0 < R) {
        if (vlo) {
          float* p = Y + static_cast<int64_t>(c0) * ld_y + out_lo;
          *p = AddToY ? (*p + acc[mi][ni][0]) : acc[mi][ni][0];
        }
        if (vhi) {
          float* p = Y + static_cast<int64_t>(c0) * ld_y + out_hi;
          *p = AddToY ? (*p + acc[mi][ni][2]) : acc[mi][ni][2];
        }
      }
      if (c1 < R) {
        if (vlo) {
          float* p = Y + static_cast<int64_t>(c1) * ld_y + out_lo;
          *p = AddToY ? (*p + acc[mi][ni][1]) : acc[mi][ni][1];
        }
        if (vhi) {
          float* p = Y + static_cast<int64_t>(c1) * ld_y + out_hi;
          *p = AddToY ? (*p + acc[mi][ni][3]) : acc[mi][ni][3];
        }
      }
    }
  }
#else
  (void)W; (void)X; (void)Y; (void)R; (void)M; (void)K; (void)ld_x; (void)ld_y;
#endif
}

__global__ void __launch_bounds__(256) m5_stream_trace_kernel(
    const float* __restrict__ streams, int D, float* __restrict__ out7) {
  __shared__ float sm[32];
  const int tid = static_cast<int>(threadIdx.x);
  for (int s = 0; s < 3; ++s) {
    const float* p = streams + static_cast<int64_t>(s) * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) ss = fmaf(p[i], p[i], ss);
    const float tot = m5_block_sum(ss, sm);
    if (tid == 0) out7[s] = sqrtf(tot);
  }
  if (tid < 4) out7[3 + tid] = streams[tid];
}

}  // namespace

// ---- Public Host Launchers ----

struct M5CublasStreamTrack {
  void* handle = nullptr;
  cudaStream_t stream = nullptr;
  size_t ws_bytes = 0;
};
static std::mutex g_cb_track_mu;
static M5CublasStreamTrack g_cb_tracks[16]{};

static void m5_cublas_track_init(void* handle, cudaStream_t s, size_t ws_bytes) {
  std::lock_guard<std::mutex> lk(g_cb_track_mu);
  for (auto& t : g_cb_tracks) {
    if (t.handle == nullptr || t.handle == handle) {
      t.handle = handle;
      t.stream = s;
      t.ws_bytes = ws_bytes;
      return;
    }
  }
}

static void m5_cublas_track_erase(void* handle) {
  std::lock_guard<std::mutex> lk(g_cb_track_mu);
  for (auto& t : g_cb_tracks) {
    if (t.handle == handle) {
      t = {};
      return;
    }
  }
}

// Avoids redundant cublasSetStream_v2 calls on every GEMM and ALWAYS re-attaches workspace when stream changes!
static void m5_cublas_bind_stream_ws(CublasCtx* cb, cudaStream_t s) {
  if (!cb || !cb->handle) return;
  bool need_bind = true;
  size_t ws_bytes = 0;
  {
    std::lock_guard<std::mutex> lk(g_cb_track_mu);
    for (auto& t : g_cb_tracks) {
      if (t.handle == cb->handle) {
        ws_bytes = t.ws_bytes;
        if (t.stream == s) {
          need_bind = false;
        } else {
          t.stream = s;
        }
        break;
      }
    }
  }
  if (need_bind) {
    g_cb_api.set_stream_fn(cb->handle, s);
    if (cb->ws && ws_bytes > 0 && g_cb_api.set_ws_fn) {
      g_cb_api.set_ws_fn(cb->handle, cb->ws, ws_bytes);
    }
  }
}

static inline int m5_device_cc_fast() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
  static int s_cc[64] = {};
  if (s_cc[dev] > 0) return s_cc[dev];
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && maj > 0) {
    s_cc[dev] = maj * 10 + minr;
    return s_cc[dev];
  }
  return 0;
}

static bool m5_hopper_env_flag(const char* name, bool def_val = true) {
  const char* e = std::getenv(name);
  if (!e || !*e) return def_val;
  return !(e[0] == '0' && e[1] == '\0');
}

static bool m5_hopper_pdl_on() {
#if defined(CX_ARCH_PACK_HOPPER)
  static const bool kEnv = m5_hopper_env_flag("VX_HOPPER_M5_PDL", true);
  if (!kEnv) return false;
  return m5_device_cc_fast() == 90 && vx::arch::hopper::hopper_pdl_enabled();
#else
  return false;
#endif
}

// Cycle 11: Disable PDL launch attribute on short R=1..7 kernels (avoids +246% m5_quant_x_q8 inflation & M=1/MTP stalls!)
// while keeping full PDL overlap for C>=8 / Prefill (override with VX_HOPPER_M5_M1_PDL=1 for A/B).
static bool m5_hopper_pdl_for_r(int R) {
  static const bool kM1Pdl = m5_hopper_env_flag("VX_HOPPER_M5_M1_PDL", false);
  return m5_hopper_pdl_on() && (kM1Pdl || R >= 8);
}

static bool m5_hopper_q8_gemv_on() {
  static const bool kEnv = m5_hopper_env_flag("VX_HOPPER_M5_Q8_GEMV", true);
  return kEnv && m5_device_cc_fast() == 90;
}

static bool m5_hopper_gdp_wy8_on() {
  static const bool kEnv = m5_hopper_env_flag("VX_HOPPER_M5_GDP_WY8", true);
  return kEnv && m5_device_cc_fast() == 90;
}

static bool m5_hopper_gdp_wy_pipe_on() {
  static const bool kEnv = m5_hopper_env_flag("VX_HOPPER_M5_GDP_WY_PIPE", true);
  return kEnv && m5_device_cc_fast() == 90;
}

static bool m5_hopper_moe_batch_enabled() {
  static const bool kEnv = m5_hopper_env_flag("VX_HOPPER_M5_MOE_BATCH", true);
  return kEnv && m5_device_cc_fast() == 90;
}

static int m5_hopper_q8_cublas_min_r() {
  static const int kVal = []() {
    const char* e = std::getenv("VX_M5_HOPPER_Q8_CUBLAS_MIN_R");
    if (!e || !*e) return 32;
    const int v = std::atoi(e);
    return (v < 16) ? 16 : v;
  }();
  return kVal;
}

bool m5_hopper_fuse_q8_enabled() {
  static const bool kEnv = m5_hopper_env_flag("VX_HOPPER_M5_FUSE_Q8", true);
  return kEnv && m5_device_cc_fast() == 90;
}

bool m5_hopper_moe_r1_enabled() {
  // H100 SXM5 A/B proved direct streaming MoE beats SMEM-staged R=1 kernel (+11..21 tok/s on M=1/MTP); keep opt-in.
  static const bool kEnv = m5_hopper_env_flag("VX_HOPPER_M5_MOE_R1", false);
  return kEnv && m5_device_cc_fast() == 90;
}

bool m5_hopper_moe_atomic_r1_enabled() {
  static const bool kEnv = m5_hopper_env_flag("VX_HOPPER_M5_MOE_ATOMIC_R1", true);
  return kEnv && m5_device_cc_fast() == 90;
}

template <typename KernelFn, typename... Args>
static inline void m5_launch_pdl(KernelFn kernel, dim3 grid, dim3 block, size_t smem,
                                 cudaStream_t s, bool use_pdl, Args&&... args) {
#if defined(CX_ARCH_PACK_HOPPER)
  if (use_pdl) {
    (void)vx::arch::hopper::launch_kernel_pdl(kernel, grid, block, smem, s, true, std::forward<Args>(args)...);
    return;
  }
#else
  (void)use_pdl;
#endif
  kernel<<<grid, block, smem, s>>>(std::forward<Args>(args)...);
}

void cublas_init(CublasCtx& ctx, int dev, cudaStream_t s) {
  if (ctx.tried) return;
  ctx.tried = true;
  ctx.dev = dev;
  bool api_ok = false;
  {
    std::lock_guard<std::mutex> lk(g_cb_mu);
    api_ok = g_cb_api.load();
  }
  if (!api_ok) return;
  if (cudaSetDevice(dev) != cudaSuccess) return;
  if (g_cb_api.create_fn(&ctx.handle) != 0 || !ctx.handle) return;
  g_cb_api.set_stream_fn(ctx.handle, s);
  if (g_cb_api.set_math_fn) g_cb_api.set_math_fn(ctx.handle, M5CublasApi::MATH_TC);
  size_t ws_bytes = 0;
  if (g_cb_api.set_ws_fn) {
    // Official NVIDIA cuBLAS 12.x Hopper tuning: >= 32 MiB workspace unlocks nvjet WGMMA heuristics!
    const size_t kReqWs = (m5_device_cc_fast() >= 90) ? (32ULL << 20) : (16ULL << 20);
    if (cudaMalloc(&ctx.ws, kReqWs) == cudaSuccess) {
      ws_bytes = kReqWs;
      g_cb_api.set_ws_fn(ctx.handle, ctx.ws, ws_bytes);
    } else if (kReqWs > (16ULL << 20) && cudaMalloc(&ctx.ws, 16ULL << 20) == cudaSuccess) {
      (void)cudaGetLastError();
      ws_bytes = 16ULL << 20;
      g_cb_api.set_ws_fn(ctx.handle, ctx.ws, ws_bytes);
    } else {
      (void)cudaGetLastError();
      ctx.ws = nullptr;
    }
  }
  m5_cublas_track_init(ctx.handle, s, ws_bytes);
  ctx.usable = true;
}

void cublas_alloc_graph_x(CublasCtx& ctx, size_t elems) {
  if (!ctx.usable || elems == 0 || ctx.x_f16_graph != nullptr) return;
  if (cudaSetDevice(ctx.dev) != cudaSuccess) return;
  if (cudaMalloc(&ctx.x_f16_graph, elems * sizeof(__half)) == cudaSuccess && ctx.x_f16_graph != nullptr) {
    ctx.x_graph_cap = elems;
  } else {
    (void)cudaGetLastError();
    ctx.x_f16_graph = nullptr;
    ctx.x_graph_cap = 0;
  }
}

void cublas_destroy(CublasCtx& ctx) {
  if (!ctx.tried) return;
  (void)cudaSetDevice(ctx.dev);
  if (ctx.handle) {
    m5_cublas_track_erase(ctx.handle);
    if (g_cb_api.destroy_fn) g_cb_api.destroy_fn(ctx.handle);
  }
  if (ctx.ws) cudaFree(ctx.ws);
  if (ctx.w_f16) cudaFree(ctx.w_f16);
  if (ctx.x_f16) cudaFree(ctx.x_f16);
  if (ctx.x_f16_graph) cudaFree(ctx.x_f16_graph);
  ctx = {};
}

void launch_m5_deq_q8_0_to_f16(const void* W_q8, __half* dst_f16, int M, int K, cudaStream_t s) {
  if (!W_q8 || !dst_f16 || M <= 0 || K <= 0 || (K & 31) != 0) return;
  const int64_t blks = static_cast<int64_t>(M) * (K >> 5);
  const int gw = static_cast<int>(std::min<int64_t>((blks + 255) >> 8, 65535));
  m5_deq_q8_0_to_f16_kernel<<<gw, 256, 0, s>>>(static_cast<const uint8_t*>(W_q8), 0, M, K, dst_f16);
}

bool is_supported_m5_ggml_type(uint32_t w_type) {
  switch (static_cast<int>(w_type)) {
    case vx::kern::T_F32:
    case vx::kern::T_F16:
    case vx::kern::T_BF16:
    case vx::kern::T_Q8_0:
    case vx::kern::T_Q4_0:
    case vx::kern::T_Q4_1:
    case vx::kern::T_Q5_0:
    case vx::kern::T_Q5_1:
    case vx::kern::T_Q8_1:
    case vx::kern::T_Q2_K:
    case vx::kern::T_Q3_K:
    case vx::kern::T_Q4_K:
    case vx::kern::T_Q5_K:
    case vx::kern::T_Q6_K:
    case vx::kern::T_Q8_K:
    case vx::kern::T_IQ1_S:
    case vx::kern::T_IQ1_M:
    case vx::kern::T_IQ2_XXS:
    case vx::kern::T_IQ2_XS:
    case vx::kern::T_IQ2_S:
    case vx::kern::T_IQ3_XXS:
    case vx::kern::T_IQ3_S:
    case vx::kern::T_IQ4_NL:
    case vx::kern::T_IQ4_XS:
    case vx::kern::T_TQ1_0:
    case vx::kern::T_TQ2_0:
    case vx::kern::T_MXFP4:
    case vx::kern::T_GGML_NVFP4:
    case vx::kern::T_NVFP4:
    case static_cast<int>(GgmlType::MXFP8):
    case vx::kern::T_VTQ_T2:
    case vx::kern::T_VTQ_T2P5:
    case vx::kern::T_VTQ_T3:
    case vx::kern::T_VTQ_T3P5:
    case vx::kern::T_VTQ_T4:
    case vx::kern::T_VTQ_T5:
    case vx::kern::T_Q1_0:
    case vx::kern::T_Q2_0:
      return true;
    default:
      return false;
  }
}

static bool is_supported_m5_linear_type(uint32_t w_type) {
  return is_supported_m5_ggml_type(w_type);
}

static void require_m5_linear_type(uint32_t w_type) {
  if (!is_supported_m5_linear_type(w_type)) {
    fail("mistral5: unsupported linear weight type {} ({})", ggml_type_name(w_type), w_type);
  }
}

static size_t m5_row_bytes_for_type(uint32_t w_type, int K) {
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    return static_cast<size_t>(K >> 5) * 34ULL;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    return static_cast<size_t>(K) * 4ULL;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F16) ||
      w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    return static_cast<size_t>(K) * 2ULL;
  }
  const auto rb = ggml_tensor_bytes(w_type, static_cast<uint64_t>(K));
  if (rb && *rb > 0) return static_cast<size_t>(*rb);
  fail("mistral5: unsupported linear weight type {} ({}) for K={}", ggml_type_name(w_type), w_type, K);
}

static bool try_cublas_linear(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                              int R, int M, int K, int ld_x, int ld_y, bool add_to_y, cudaStream_t s) {
  const bool is_hopper_f16 = (w_type == static_cast<uint32_t>(GgmlType::F16) && m5_device_cc_fast() >= 90);
  const int min_r = is_hopper_f16 ? 8 : 16;
  if (!cb || !cb->usable || R < min_r || (K & 31) != 0) return false;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool is_capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess &&
                             cap_st != cudaStreamCaptureStatusNone);
  // Exact native FP32 cuBLAS SGEMM for F32 weights (e.g. MoE gate_inp router [512, 3072]).
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    if (is_capturing && cb->ws == nullptr) return false;
    m5_cublas_bind_stream_ws(cb, s);
    const float alpha = 1.0f;
    const float beta = add_to_y ? 1.0f : 0.0f;
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        M, R, K, &alpha,
        W, M5CublasApi::R_32F, K,
        X, M5CublasApi::R_32F, ld_x,
        &beta,
        Y, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, -1 /* CUBLAS_GEMM_DEFAULT */);
    return st == 0;
  }
  const size_t need_x = static_cast<size_t>(R) * static_cast<size_t>(K);
  // CUDA-Graph-safe direct FP16 cuBLAS using fixed non-resizable `cb->x_f16_graph` (zero cudaMalloc/UAF!).
  if (is_capturing) {
    if (w_type != static_cast<uint32_t>(GgmlType::F16) || cb->ws == nullptr ||
        cb->x_f16_graph == nullptr || need_x > cb->x_graph_cap) {
      return false;
    }
    m5_cublas_bind_stream_ws(cb, s);
    const float alpha = 1.0f;
    const float beta = add_to_y ? 1.0f : 0.0f;
    const size_t total_x4 = static_cast<size_t>(R) * (K >> 2);
    const int gx = static_cast<int>(std::min<size_t>((total_x4 + 255) >> 8, 65535));
    m5_x_f32_to_f16_kernel<<<gx, 256, 0, s>>>(X, R, K, ld_x, cb->x_f16_graph);
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        M, R, K, &alpha,
        W, M5CublasApi::R_16F, K,
        cb->x_f16_graph, M5CublasApi::R_16F, K,
        &beta,
        Y, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    return st == 0;
  }
  if (!is_supported_m5_ggml_type(w_type)) {
    return false;
  }

  if (!cb->x_f16 || cb->x_cap < need_x) {
    if (cb->x_f16) {
      (void)cudaStreamSynchronize(s);
      cudaFree(cb->x_f16);
    }
    cb->x_f16 = nullptr;
    cb->x_cap = 0;
    if (cudaMalloc(&cb->x_f16, need_x * sizeof(__half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cb->x_cap = need_x;
  }

  m5_cublas_bind_stream_ws(cb, s);
  const float alpha = 1.0f;
  const float beta = add_to_y ? 1.0f : 0.0f;
  const size_t total_x4 = static_cast<size_t>(R) * (K >> 2);
  const int gx = static_cast<int>(std::min<size_t>((total_x4 + 255) >> 8, 65535));

  // Native Ampere BF16 Tensor Core GEMM (ZERO weight dequantization, ZERO FP16 range overflow!).
  if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    __nv_bfloat16* x_bf16 = reinterpret_cast<__nv_bfloat16*>(cb->x_f16);
    m5_x_f32_to_bf16_kernel<<<gx, 256, 0, s>>>(X, R, K, ld_x, x_bf16);
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        M, R, K, &alpha,
        W, M5CublasApi::R_16BF, K,
        x_bf16, M5CublasApi::R_16BF, K,
        &beta,
        Y, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    return st == 0;
  }

  // Native FP16 direct GEMM (no weight staging needed!).
  if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    m5_x_f32_to_f16_kernel<<<gx, 256, 0, s>>>(X, R, K, ld_x, cb->x_f16);
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        M, R, K, &alpha,
        W, M5CublasApi::R_16F, K,
        cb->x_f16, M5CublasApi::R_16F, K,
        &beta,
        Y, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    return st == 0;
  }

  // Q8_0 / GGML: M-tiled FP16 dequant + cuBLAS Tensor Core GEMM.
  // Round kMTile to a multiple of 128 so `Y + m0` stays 16B-aligned (fixes Hopper `cutlass_80_*_align2` fallback
  // when K = 12288 -> 32M/12288 = 2730 % 4 == 2!). On Hopper (cc >= 90), allow 64M halfs (128 MiB) & raw_tile<=8192
  // so Flash-422B M=5632 and DenseReLU2 ffn_down execute in ONE single nvjet WGMMA GEMM call!
  const bool is_hopper = (m5_device_cc_fast() >= 90);
  const int tile_budget_elems = is_hopper ? (64 * 1024 * 1024) : (32 * 1024 * 1024);
  const int raw_tile = std::min(is_hopper ? 8192 : 4608, tile_budget_elems / std::max(K, 1));
  int kMTile = std::max(128, (raw_tile & ~127));
  int tile_m = std::min(M, kMTile);
  size_t need_w = static_cast<size_t>(tile_m) * static_cast<size_t>(K);
  if (!cb->w_f16 || cb->w_cap < need_w) {
    if (cb->w_f16) {
      (void)cudaStreamSynchronize(s);
      cudaFree(cb->w_f16);
    }
    cb->w_f16 = nullptr;
    cb->w_cap = 0;
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b <= (64ULL << 20)) {
      (void)cudaGetLastError();
      return false;
    }
    const size_t avail_b = free_b - (64ULL << 20);
    size_t req_b = need_w * sizeof(__half);
    if (req_b > avail_b) {
      const int fit_rows = static_cast<int>((avail_b / (static_cast<size_t>(std::max(K, 1)) * sizeof(__half))) & ~size_t(127));
      if (fit_rows < 128) return false;
      kMTile = std::min(kMTile, fit_rows);
      tile_m = std::min(M, kMTile);
      need_w = static_cast<size_t>(tile_m) * static_cast<size_t>(K);
      req_b = need_w * sizeof(__half);
    }
    if (cudaMalloc(&cb->w_f16, req_b) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cb->w_cap = need_w;
  }

  m5_x_f32_to_f16_kernel<<<gx, 256, 0, s>>>(X, R, K, ld_x, cb->x_f16);
  const bool is_q8 = (w_type == static_cast<uint32_t>(GgmlType::Q8_0));
  const size_t rb = is_q8 ? 0ULL : m5_row_bytes_for_type(w_type, K);
  for (int m0 = 0; m0 < M; m0 += kMTile) {
    const int mb = std::min(kMTile, M - m0);
    if (is_q8) {
      const int64_t blks = static_cast<int64_t>(mb) * (K >> 5);
      const int gw = static_cast<int>(std::min<int64_t>((blks + 255) >> 8, 65535));
      m5_deq_q8_0_to_f16_kernel<<<gw, 256, 0, s>>>(static_cast<const uint8_t*>(W), m0, mb, K, cb->w_f16);
    } else {
      M5_DISPATCH_GGML_EXTRA(w_type, call_m5_deq_ggml_f16,
                             static_cast<const uint8_t*>(W), rb, m0, mb, K, cb->w_f16, s);
    }
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        mb, R, K, &alpha,
        cb->w_f16, M5CublasApi::R_16F, K,
        cb->x_f16, M5CublasApi::R_16F, K,
        &beta,
        Y + m0, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    if (st != 0) {
      if (m0 > 0 && add_to_y) {
        // Earlier tiles already accumulated into Y; returning false would re-add rows [0..m0).
        fail("mistral5: cuBLAS Q8_0 GEMM failed mid-tile at m0={}/{} with add_to_y=true (status {})", m0, M, st);
      }
      return false;
    }
  }
  return true;
}

constexpr int kMaxHopperQ8DynBlks8 = 1536;  // 1536 * 36 B = 55,296 B (covers Flash-422B D=5632 -> 1408 blks = 50,688 B!)
constexpr size_t kMaxHopperQ8DynBytes8 = static_cast<size_t>(kMaxHopperQ8DynBlks8) * sizeof(M5Q8Act32);
static std::atomic<uint64_t> g_m5_gemv8_smem_mask[4]{};  // [0]=KS8, [1]=KS4, [2]=KS2, [3]=KS1
static std::atomic<uint64_t> g_m5_lm8_smem_mask[2]{};    // [0]=unmasked, [1]=masked

template <typename KernelFn>
static bool m5_ensure_dyn_smem_once(std::atomic<uint64_t>& mask, KernelFn fn,
                                    size_t smem_bytes, cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const uint64_t bit = 1ULL << dev;
  if ((mask.load(std::memory_order_acquire) & bit) != 0ULL) return true;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(smem_bytes)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  mask.fetch_or(bit, std::memory_order_release);
  return true;
}

template <typename KernelFn>
static void m5_resolve_hopper_q8_r8_smem(std::atomic<uint64_t>& mask, KernelFn fn,
                                         int R, int nb, cudaStream_t s,
                                         size_t& out_smem_bytes, int& out_smem_blks) {
  out_smem_bytes = 0u;
  out_smem_blks = 0;
  const int need_blks = std::min(8, R) * nb;
  if (need_blks <= 0 || need_blks > kMaxHopperQ8DynBlks8) return;
  const size_t need_bytes = static_cast<size_t>(need_blks) * sizeof(M5Q8Act32);
  if (need_bytes <= (46ULL << 10) || m5_ensure_dyn_smem_once(mask, fn, kMaxHopperQ8DynBytes8, s)) {
    out_smem_bytes = need_bytes;
    out_smem_blks = need_blks;
  }
}

template <int R_BLK>
static void launch_gemv_q8_0_dp4a_r(const uint8_t* W, const M5Q8Act32* Xq,
                                    float* Y1, int ld_y1, float* Y2, int ld_y2, int split_m,
                                    int R, int M, int K, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  const int gy = (R + R_BLK - 1) / R_BLK;
  const int nblk1 = (M + 7) >> 3;
  const int nb = K >> 5;
  if (fixed_ks) {
    m5_gemv_q8_0_dp4a_kernel<R_BLK, 1><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y);
    return;
  }
  if (m5_hopper_q8_gemv_on()) {
    const bool pdl = m5_hopper_pdl_for_r(R);
    auto launch_hop_ks = [&]<int KS>(int gx, int mask_idx) {
      size_t smem_b = 0u;
      int smem_blks = 0;
      if constexpr (R_BLK == 8) {
        m5_resolve_hopper_q8_r8_smem(g_m5_gemv8_smem_mask[mask_idx],
                                     m5_gemv_q8_0_dp4a_hopper_kernel<R_BLK, KS>, R, nb, s,
                                     smem_b, smem_blks);
      } else {
        (void)mask_idx;
      }
      m5_launch_pdl(m5_gemv_q8_0_dp4a_hopper_kernel<R_BLK, KS>,
                    dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), dim3(256u), smem_b, s, pdl,
                    W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y, smem_blks);
    };
    // 132-SM wave-balanced Split-K thresholds for H100 SXM5!
    if (nblk1 * gy < 66 && nb >= 64) {
      launch_hop_ks.template operator()<8>(M, 0);
    } else if (nblk1 * gy < 264 && nb >= 32) {
      launch_hop_ks.template operator()<4>((M + 1) >> 1, 1);
    } else if (nblk1 * gy < 528 && nb >= 16) {
      launch_hop_ks.template operator()<2>((M + 3) >> 2, 2);
    } else {
      launch_hop_ks.template operator()<1>(nblk1, 3);
    }
    return;
  }
  if (nblk1 * gy < 32 && nb >= 64) {
    const int gx = M;  // KS=8 -> RG=1
    m5_gemv_q8_0_dp4a_kernel<R_BLK, 8><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y);
  } else if (nblk1 * gy < 224 && nb >= 32) {
    const int gx = (M + 1) >> 1;  // KS=4 -> RG=2 (fills 170-SM Blackwell & large-SM GPUs)
    m5_gemv_q8_0_dp4a_kernel<R_BLK, 4><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y);
  } else if (nblk1 * gy < 448 && nb >= 16) {
    const int gx = (M + 3) >> 2;  // KS=2 -> RG=4
    m5_gemv_q8_0_dp4a_kernel<R_BLK, 2><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y);
  } else {
    m5_gemv_q8_0_dp4a_kernel<R_BLK, 1><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y);
  }
}

template <int T, int R_BLK>
static void launch_gemv_float_r(const void* W, const float* X,
                                float* Y1, int ld_y1, float* Y2, int ld_y2, int split_m,
                                int R, int M, int K, int ld_x, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  const int gy = (R + R_BLK - 1) / R_BLK;
  const int nblk1 = (M + 7) >> 3;
  const int k_vec = (T == 0) ? (K >> 2)
                             : (((K & 7) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0) ? (K >> 3) : (K >> 2));
  const bool pdl = m5_hopper_pdl_for_r(R);
  if (fixed_ks) {
    m5_launch_pdl(m5_gemv_float_kernel<T, R_BLK, 1>,
                  dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), dim3(256u), 0u, s, pdl,
                  W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y);
    return;
  }
  if (nblk1 * gy < 20 && k_vec >= 256) {
    const int gx = M;  // KS=8 -> RG=1 (saturates SMs on tiny M: fused alpha+beta, idx_proj)
    m5_launch_pdl(m5_gemv_float_kernel<T, R_BLK, 8>,
                  dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), dim3(256u), 0u, s, pdl,
                  W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y);
  } else if (nblk1 * gy < 96 && k_vec >= 128) {
    const int gx = (M + 1) >> 1;  // KS=4 -> RG=2 (saturates SMs on gate_inp [512, 3072])
    m5_launch_pdl(m5_gemv_float_kernel<T, R_BLK, 4>,
                  dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), dim3(256u), 0u, s, pdl,
                  W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y);
  } else {
    m5_launch_pdl(m5_gemv_float_kernel<T, R_BLK, 1>,
                  dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), dim3(256u), 0u, s, pdl,
                  W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y);
  }
}

template <int T>
static void launch_gemv_float_t(const void* W, const float* X,
                                float* Y1, int ld_y1, float* Y2, int ld_y2, int split_m,
                                int R, int M, int K, int ld_x, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  if (R == 1) {
    launch_gemv_float_r<T, 1>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y, fixed_ks, s);
  } else if (R == 2) {
    launch_gemv_float_r<T, 2>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y, fixed_ks, s);
  } else {
    launch_gemv_float_r<T, 4>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y, fixed_ks, s);
  }
}

static inline int m5_device_cc() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
  static int s_cc[64] = {};
  if (s_cc[dev] > 0) return s_cc[dev];
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && maj > 0) {
    s_cc[dev] = maj * 10 + minr;
    return s_cc[dev];
  }
  return 0;
}

template <typename KernelPtr>
static bool m5_kernel_sm75_ok(KernelPtr fn, std::atomic<int> (&cache)[64]) {
  if (m5_device_cc() < 75) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const int cached = cache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    cache[dev].store(-1, std::memory_order_release);
    return false;
  }
  const bool ok = (fa.binaryVersion >= 75) && (fa.ptxVersion == 0 || fa.ptxVersion >= 75);
  cache[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

static bool m5_dsa_tc_hw_ok(int idx_H) {
  if (idx_H == 4) {
    static std::atomic<int> s_dsa4_ok[64]{};
    return m5_kernel_sm75_ok(m5_dsa_score_prefill_tc_kernel<4>, s_dsa4_ok);
  }
  if (idx_H == 8) {
    static std::atomic<int> s_dsa8_ok[64]{};
    return m5_kernel_sm75_ok(m5_dsa_score_prefill_tc_kernel<8>, s_dsa8_ok);
  }
  return false;
}

static bool m5_use_q8_imma() {
  static const bool enabled = []() {
    const char* env = std::getenv("VX_M5_Q8_IMMA");
    if (!env || !*env) return true;
    return std::atoi(env) != 0;
  }();
  return enabled;
}

static bool m5_hopper_r16_cublas() {
  static const bool enabled = []() {
    const char* env = std::getenv("VX_M5_HOPPER_R16_CUBLAS");
    return env && *env && std::atoi(env) != 0;
  }();
  return enabled;
}

static void m5_q8_imma_quant_x(const float* X, int R, int K, int ld_x, void* q8_x_scratch,
                               int32_t*& out_x_qs, float*& out_x_sc, cudaStream_t s) {
  out_x_qs = static_cast<int32_t*>(q8_x_scratch);
  out_x_sc = reinterpret_cast<float*>(out_x_qs + static_cast<size_t>(R) * static_cast<size_t>(K >> 2));
  const int64_t total_b = static_cast<int64_t>(R) * static_cast<int64_t>(K >> 5);
  const int g = static_cast<int>((total_b + 7) >> 3);
  m5_q8_imma_quant_x_kernel<<<g, 256, 0, s>>>(X, ld_x, R, K, out_x_qs, out_x_sc);
}

static void m5_q8_imma_gemm(const void* W, const int32_t* x_qs, const float* x_sc,
                            float* Y, int R, int M, int K, int ld_y, bool add_to_y, cudaStream_t s) {
  const int64_t row_bytes = static_cast<int64_t>(K >> 5) * 34LL;
  if (R <= 16) {
    const dim3 grid(static_cast<unsigned>((M + 63) >> 6), 1u);
    if (add_to_y) {
      m5_gemm_q8_0_imma_kernel<true, 16><<<grid, 128, 0, s>>>(
          static_cast<const uint8_t*>(W), row_bytes, x_qs, x_sc, M, R, K, Y, ld_y);
    } else {
      m5_gemm_q8_0_imma_kernel<false, 16><<<grid, 128, 0, s>>>(
          static_cast<const uint8_t*>(W), row_bytes, x_qs, x_sc, M, R, K, Y, ld_y);
    }
    return;
  }
  const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 31) >> 5));
  if (add_to_y) {
    m5_gemm_q8_0_imma_kernel<true, 32><<<grid, 128, 0, s>>>(
        static_cast<const uint8_t*>(W), row_bytes, x_qs, x_sc, M, R, K, Y, ld_y);
  } else {
    m5_gemm_q8_0_imma_kernel<false, 32><<<grid, 128, 0, s>>>(
        static_cast<const uint8_t*>(W), row_bytes, x_qs, x_sc, M, R, K, Y, ld_y);
  }
}

void launch_m5_linear(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y, bool add_to_y, bool exact_mode,
                      bool det_mode, void* q8_x_scratch, cudaStream_t s) {
  require_m5_linear_type(w_type);
  if (R <= 0 || M <= 0 || K <= 0) return;
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_m5_try_linear(w_type, W, X, Y, R, M, K, ld_x, ld_y,
                                            add_to_y, exact_mode, det_mode, s)) {
    return;
  }
#endif
  const bool det = exact_mode || det_mode;
  const int dev_cc = m5_device_cc();
  // Hopper sm_90a pre-dequantized / native FP16 direct cuBLAS Tensor Core GEMM (R >= 8, CUDA-Graph safe via x_f16_graph).
  if (!det && dev_cc == 90 && R >= 8 && w_type == static_cast<uint32_t>(GgmlType::F16) &&
      try_cublas_linear(cb, w_type, W, X, Y, R, M, K, ld_x, ld_y, add_to_y, s)) {
    return;
  }
  // Hopper sm_90a prefill (R >= VX_M5_HOPPER_Q8_CUBLAS_MIN_R, default 32): route Q8_0 to FP16 dequant + cuBLAS Hopper WGMMA
  // rather than Ampere 32x64 IMMA (eliminates 371 ms IMMA bottleneck on C=16 prompt TTFT at R=36..76!).
  if (!det && dev_cc == 90 && R >= m5_hopper_q8_cublas_min_r() && w_type == static_cast<uint32_t>(GgmlType::Q8_0) &&
      try_cublas_linear(cb, w_type, W, X, Y, R, M, K, ld_x, ld_y, add_to_y, s)) {
    return;
  }
  // Hopper sm_90a (132 SMs): avoid under-occupied 64x32/64x64 TC tiles at R < 32;
  // route R=1..31 to 132-SM wave-balanced coalesced streaming dp4a (R_BLK=8, 101 us vs IMMA 118 us at R=16 on H100!).
  const int imma_min_r = (dev_cc == 90) ? 32 : 16;
  const int f16_tc_min_r = (dev_cc == 90) ? 32 : 16;
  // Turing/Ampere+ native direct Q8_0 x INT8 Tensor Core GEMM (zero FP16 weight dequant, 2x peak TOPS, CUDA-Graph safe!).
  if (!det && dev_cc >= 75 && R >= imma_min_r && w_type == static_cast<uint32_t>(GgmlType::Q8_0) && (K & 31) == 0 &&
      q8_x_scratch != nullptr && (reinterpret_cast<uintptr_t>(W) & 1u) == 0 && m5_use_q8_imma()) {
    int32_t* x_qs = nullptr;
    float* x_sc = nullptr;
    m5_q8_imma_quant_x(X, R, K, ld_x, q8_x_scratch, x_qs, x_sc, s);
    m5_q8_imma_gemm(W, x_qs, x_sc, Y, R, M, K, ld_y, add_to_y, s);
    return;
  }
  // On Ampere+ prefill (R >= 64, non-capturing), cuBLAS BF16/F16 Tensor Core GEMM saturates full 312 TFLOPS
  // (up to 5x faster than our 64x64 fallback kernel on exact BF16 attention/indexer/router projections!).
  if (!det && dev_cc >= 80 && R >= 64 &&
      (w_type == static_cast<uint32_t>(GgmlType::BF16) || w_type == static_cast<uint32_t>(GgmlType::F16)) &&
      try_cublas_linear(cb, w_type, W, X, Y, R, M, K, ld_x, ld_y, add_to_y, s)) {
    return;
  }
  // Native Turing/Ampere+ BF16 / F16 Tensor Core GEMM (zero cuBLAS DLL dependency, zero x_f16 scratch, CUDA-Graph safe!).
  // On Hopper (132 SMs), skip tiny grids (< 32 CTAs, e.g. M=128..512 at R=32..63) so split-K cuBLAS or 132-SM float GEMV runs instead.
  if (!det && dev_cc >= 75 && R >= f16_tc_min_r && (K & 31) == 0 && (ld_x & 3) == 0 &&
      (w_type == static_cast<uint32_t>(GgmlType::BF16) || w_type == static_cast<uint32_t>(GgmlType::F16)) &&
      (dev_cc != 90 || (((M + 63) >> 6) * ((R + 63) >> 6)) >= 32) &&
      ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(X)) & 15u) == 0u) {
    const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 63) >> 6));
    const uint16_t* W16 = static_cast<const uint16_t*>(W);
    if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
      if (add_to_y) m5_gemm_f16_bf16_tc_kernel<true, true><<<grid, 128, 0, s>>>(W16, X, Y, R, M, K, ld_x, ld_y);
      else m5_gemm_f16_bf16_tc_kernel<true, false><<<grid, 128, 0, s>>>(W16, X, Y, R, M, K, ld_x, ld_y);
    } else {
      if (add_to_y) m5_gemm_f16_bf16_tc_kernel<false, true><<<grid, 128, 0, s>>>(W16, X, Y, R, M, K, ld_x, ld_y);
      else m5_gemm_f16_bf16_tc_kernel<false, false><<<grid, 128, 0, s>>>(W16, X, Y, R, M, K, ld_x, ld_y);
    }
    return;
  }
  const int cublas_min_r = (dev_cc == 90 && !m5_hopper_r16_cublas()) ? 32 : 16;
  if (!det && R >= cublas_min_r && try_cublas_linear(cb, w_type, W, X, Y, R, M, K, ld_x, ld_y, add_to_y, s)) {
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    if (exact_mode || q8_x_scratch == nullptr) {
      const int gx = (M + 3) >> 2;
      const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(R));
      m5_gemv_q8_0_f32_kernel<<<grid, 128, 0, s>>>(
          static_cast<const uint8_t*>(W), X, Y, ld_y, nullptr, 0, M, R, M, K, ld_x, add_to_y);
    } else {
      M5Q8Act32* xq = static_cast<M5Q8Act32*>(q8_x_scratch);
      const int total_blks = R * (K >> 5);
      m5_launch_pdl(m5_quant_x_q8_kernel, dim3(static_cast<unsigned>((total_blks + 3) >> 2)), dim3(128u), 0u, s,
                    m5_hopper_pdl_for_r(R), X, R, K, ld_x, xq);
      const uint8_t* W8 = static_cast<const uint8_t*>(W);
      if (R == 1) {
        launch_gemv_q8_0_dp4a_r<1>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, det, s);
      } else if (R == 2) {
        launch_gemv_q8_0_dp4a_r<2>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, det, s);
      } else if (R >= 8 && dev_cc == 90 && m5_hopper_q8_gemv_on()) {
        launch_gemv_q8_0_dp4a_r<8>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, det, s);
      } else {
        launch_gemv_q8_0_dp4a_r<4>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, det, s);
      }
    }
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    launch_gemv_float_t<0>(W, X, Y, ld_y, nullptr, 0, M, R, M, K, ld_x, add_to_y, det, s);
  } else if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    launch_gemv_float_t<1>(W, X, Y, ld_y, nullptr, 0, M, R, M, K, ld_x, add_to_y, det, s);
  } else if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    launch_gemv_float_t<30>(W, X, Y, ld_y, nullptr, 0, M, R, M, K, ld_x, add_to_y, det, s);
  } else {
    const size_t rb = m5_row_bytes_for_type(w_type, K);
    M5_DISPATCH_GGML_EXTRA(w_type, call_m5_gemv_ggml,
                           static_cast<const uint8_t*>(W), rb, X, Y, ld_y, nullptr, 0, M,
                           R, M, K, ld_x, add_to_y, s);
  }
}

void launch_m5_linear_split2(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                             float* Y1, int ld_y1, float* Y2, int ld_y2,
                             int R, int split_m, int M, int K, int ld_x,
                             bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s) {
  require_m5_linear_type(w_type);
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool det = exact_mode || det_mode;
  const int m2 = M - split_m;
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_m5_fp4_native_active(w_type) ||
      w_type == static_cast<uint32_t>(GgmlType::MXFP8) ||
      vx::arch::blackwell::bw_m5_q8_mxfp8_prefill_active(w_type, R, K, det)) {
    const uint8_t* W2 = static_cast<const uint8_t*>(W) + static_cast<size_t>(split_m) * m5_row_bytes_for_type(w_type, K);
    if (split_m > 0) launch_m5_linear(cb, w_type, W, X, Y1, R, split_m, K, ld_x, ld_y1, false, exact_mode, det, q8_x_scratch, s);
    if (m2 > 0) launch_m5_linear(cb, w_type, W2, X, Y2, R, m2, K, ld_x, ld_y2, false, exact_mode, det, q8_x_scratch, s);
    return;
  }
#endif
  // Hopper sm_90a direct FP16 dual-output cuBLAS WGMMA/HMMA (R >= 8, CUDA-Graph safe via x_f16_graph).
  if (!det && m5_device_cc() == 90 && cb && cb->usable && R >= 8 &&
      w_type == static_cast<uint32_t>(GgmlType::F16)) {
    const uint8_t* W2 = static_cast<const uint8_t*>(W) + static_cast<size_t>(split_m) * m5_row_bytes_for_type(w_type, K);
    if (split_m > 0) launch_m5_linear(cb, w_type, W, X, Y1, R, split_m, K, ld_x, ld_y1, false, exact_mode, det, q8_x_scratch, s);
    if (m2 > 0) launch_m5_linear(cb, w_type, W2, X, Y2, R, m2, K, ld_x, ld_y2, false, exact_mode, det, q8_x_scratch, s);
    return;
  }
  // Hopper sm_90a prefill (R >= VX_M5_HOPPER_Q8_CUBLAS_MIN_R, default 32): route dual Q8_0 linear to Hopper cuBLAS WGMMA.
  if (!det && m5_device_cc() == 90 && cb && cb->usable && R >= m5_hopper_q8_cublas_min_r() &&
      w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    const uint8_t* W2 = static_cast<const uint8_t*>(W) + static_cast<size_t>(split_m) * m5_row_bytes_for_type(w_type, K);
    if (split_m > 0) launch_m5_linear(cb, w_type, W, X, Y1, R, split_m, K, ld_x, ld_y1, false, exact_mode, det, q8_x_scratch, s);
    if (m2 > 0) launch_m5_linear(cb, w_type, W2, X, Y2, R, m2, K, ld_x, ld_y2, false, exact_mode, det, q8_x_scratch, s);
    return;
  }
  const int split2_min_r = (m5_device_cc() == 90 && !m5_hopper_r16_cublas()) ? 32 : 16;
  if (!det && R >= split2_min_r) {
    const uint8_t* W2 = static_cast<const uint8_t*>(W) + static_cast<size_t>(split_m) * m5_row_bytes_for_type(w_type, K);
    if (w_type == static_cast<uint32_t>(GgmlType::Q8_0) && (K & 31) == 0 &&
        q8_x_scratch != nullptr && (reinterpret_cast<uintptr_t>(W) & 1u) == 0 && m5_use_q8_imma() &&
        (m5_device_cc() != 90 || R >= 32)) {
      int32_t* x_qs = nullptr;
      float* x_sc = nullptr;
      m5_q8_imma_quant_x(X, R, K, ld_x, q8_x_scratch, x_qs, x_sc, s);
      if (split_m > 0) m5_q8_imma_gemm(W, x_qs, x_sc, Y1, R, split_m, K, ld_y1, false, s);
      if (m2 > 0) m5_q8_imma_gemm(W2, x_qs, x_sc, Y2, R, m2, K, ld_y2, false, s);
      return;
    }
    launch_m5_linear(cb, w_type, W, X, Y1, R, split_m, K, ld_x, ld_y1, false, exact_mode, det, q8_x_scratch, s);
    launch_m5_linear(cb, w_type, W2, X, Y2, R, m2, K, ld_x, ld_y2, false, exact_mode, det, q8_x_scratch, s);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    if (exact_mode || q8_x_scratch == nullptr) {
      const int gx = (M + 3) >> 2;
      const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(R));
      m5_gemv_q8_0_f32_kernel<<<grid, 128, 0, s>>>(
          static_cast<const uint8_t*>(W), X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, false);
    } else {
      M5Q8Act32* xq = static_cast<M5Q8Act32*>(q8_x_scratch);
      const int total_blks = R * (K >> 5);
      m5_launch_pdl(m5_quant_x_q8_kernel, dim3(static_cast<unsigned>((total_blks + 3) >> 2)), dim3(128u), 0u, s,
                    m5_hopper_pdl_for_r(R), X, R, K, ld_x, xq);
      const uint8_t* W8 = static_cast<const uint8_t*>(W);
      if (R == 1) {
        launch_gemv_q8_0_dp4a_r<1>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, det, s);
      } else if (R == 2) {
        launch_gemv_q8_0_dp4a_r<2>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, det, s);
      } else if (R >= 8 && m5_device_cc() == 90 && m5_hopper_q8_gemv_on()) {
        launch_gemv_q8_0_dp4a_r<8>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, det, s);
      } else {
        launch_gemv_q8_0_dp4a_r<4>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, det, s);
      }
    }
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    launch_gemv_float_t<0>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, false, det, s);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    launch_gemv_float_t<1>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, false, det, s);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    launch_gemv_float_t<30>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, false, det, s);
    return;
  }
  const size_t rb = m5_row_bytes_for_type(w_type, K);
  M5_DISPATCH_GGML_EXTRA(w_type, call_m5_gemv_ggml,
                         static_cast<const uint8_t*>(W), rb, X, Y1, ld_y1, Y2, ld_y2, split_m,
                         R, M, K, ld_x, false, s);
}

static bool launch_m5_lm_head_q8_0_argmax_impl(
    const void* W, const float* X, int R, int V_local, int v0, int K,
    bool exact_mode, void* q8_x_scratch, bool x_is_preq8,
    float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* max_val_out, int32_t* argmax_out, cudaStream_t s,
    const uint32_t* mask_words, int mask_stride_words,
    float* blk_lse_scratch, float* sum_exp_out) {
  if (R <= 0 || R > 16 || V_local <= 0 || (K & 31) != 0) return false;
  const bool use_hop = !exact_mode && q8_x_scratch != nullptr && m5_hopper_q8_gemv_on();
  // On 132-SM H100, 924 = 7 * 132 CTAs fits cleanly inside the 1024-CTA scratch with ZERO wave tail!
  const int n_ctas = std::min((V_local + 7) >> 3, use_hop ? 924 : 1024);
  const uint8_t* W8 = static_cast<const uint8_t*>(W);
  const bool has_mask = (mask_words != nullptr && mask_stride_words > 0);
  float* lse_s1 = (blk_lse_scratch != nullptr && sum_exp_out != nullptr) ? blk_lse_scratch : nullptr;
  float* se_out = (lse_s1 != nullptr) ? sum_exp_out : nullptr;
  if (!exact_mode && q8_x_scratch != nullptr) {
    M5Q8Act32* xq = static_cast<M5Q8Act32*>(q8_x_scratch);
    if (!x_is_preq8) {
      const int total_blks = R * (K >> 5);
      m5_launch_pdl(m5_quant_x_q8_kernel, dim3(static_cast<unsigned>((total_blks + 3) >> 2)), dim3(128u), 0u, s,
                    m5_hopper_pdl_for_r(R), X, R, K, K, xq);
    }
    if (use_hop) {
      const bool pdl = m5_hopper_pdl_for_r(R);
      if (R == 1) {
        if (has_mask) {
          m5_launch_pdl(m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<1, true>,
                        dim3(static_cast<unsigned>(n_ctas), 1), dim3(256u), 0u, s, pdl,
                        W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1, 0);
        } else {
          m5_launch_pdl(m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<1, false>,
                        dim3(static_cast<unsigned>(n_ctas), 1), dim3(256u), 0u, s, pdl,
                        W8, xq, R, V_local, v0, K, static_cast<const uint32_t*>(nullptr), 0, blk_val_scratch, blk_idx_scratch, lse_s1, 0);
        }
      } else if (R == 2) {
        if (has_mask) {
          m5_launch_pdl(m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<2, true>,
                        dim3(static_cast<unsigned>(n_ctas), 1), dim3(256u), 0u, s, pdl,
                        W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1, 0);
        } else {
          m5_launch_pdl(m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<2, false>,
                        dim3(static_cast<unsigned>(n_ctas), 1), dim3(256u), 0u, s, pdl,
                        W8, xq, R, V_local, v0, K, static_cast<const uint32_t*>(nullptr), 0, blk_val_scratch, blk_idx_scratch, lse_s1, 0);
        }
      } else if (R >= 8) {
        // Hopper Cycle 10+ R_BLK=8 with 50.7 KiB opt-in dynamic SMEM at D=5632 (halves vocab reads at C=16!).
        const int gy = (R + 7) >> 3;
        const int nb = K >> 5;
        size_t smem_b = 0u;
        int smem_blks = 0;
        if (has_mask) {
          m5_resolve_hopper_q8_r8_smem(g_m5_lm8_smem_mask[1],
                                       m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<8, true>, R, nb, s,
                                       smem_b, smem_blks);
          m5_launch_pdl(m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<8, true>,
                        dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), dim3(256u), smem_b, s, pdl,
                        W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1, smem_blks);
        } else {
          m5_resolve_hopper_q8_r8_smem(g_m5_lm8_smem_mask[0],
                                       m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<8, false>, R, nb, s,
                                       smem_b, smem_blks);
          m5_launch_pdl(m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<8, false>,
                        dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), dim3(256u), smem_b, s, pdl,
                        W8, xq, R, V_local, v0, K, static_cast<const uint32_t*>(nullptr), 0, blk_val_scratch, blk_idx_scratch, lse_s1, smem_blks);
        }
      } else {
        const int gy = (R + 3) >> 2;
        if (has_mask) {
          m5_launch_pdl(m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<4, true>,
                        dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), dim3(256u), 0u, s, pdl,
                        W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1, 0);
        } else {
          m5_launch_pdl(m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<4, false>,
                        dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), dim3(256u), 0u, s, pdl,
                        W8, xq, R, V_local, v0, K, static_cast<const uint32_t*>(nullptr), 0, blk_val_scratch, blk_idx_scratch, lse_s1, 0);
        }
      }
    } else if (R == 1) {
      if (has_mask) {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<1, true><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1);
      } else {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<1, false><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, lse_s1);
      }
    } else if (R == 2) {
      if (has_mask) {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<2, true><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1);
      } else {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<2, false><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, lse_s1);
      }
    } else {
      const int gy = (R + 3) >> 2;
      if (has_mask) {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<4, true><<<dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1);
      } else {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<4, false><<<dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, lse_s1);
      }
    }
  } else {
    if (R == 1) {
      if (has_mask) {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<1, true><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1);
      } else {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<1, false><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, lse_s1);
      }
    } else if (R == 2) {
      if (has_mask) {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<2, true><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1);
      } else {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<2, false><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, lse_s1);
      }
    } else {
      const int gy = (R + 3) >> 2;
      if (has_mask) {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<4, true><<<dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1);
      } else {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<4, false><<<dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch, lse_s1);
      }
    }
  }
  m5_launch_pdl(m5_argmax_pairs_stage2_kernel, dim3(static_cast<unsigned>(R)), dim3(256u), 0u, s,
                m5_hopper_pdl_for_r(R), blk_val_scratch, blk_idx_scratch, lse_s1, R, n_ctas, max_val_out, argmax_out, se_out);
  return true;
}

bool launch_m5_lm_head_q8_0_argmax(const void* W, const float* X, int R, int V_local, int v0, int K,
                                   bool exact_mode, void* q8_x_scratch,
                                   float* blk_val_scratch, int32_t* blk_idx_scratch,
                                   float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                   const uint32_t* mask_words, int mask_stride_words,
                                   float* blk_lse_scratch, float* sum_exp_out) {
  return launch_m5_lm_head_q8_0_argmax_impl(
      W, X, R, V_local, v0, K, exact_mode, q8_x_scratch, /*x_is_preq8=*/false,
      blk_val_scratch, blk_idx_scratch, max_val_out, argmax_out, s,
      mask_words, mask_stride_words, blk_lse_scratch, sum_exp_out);
}

bool launch_m5_lm_head_q8_0_argmax_preq8(const void* W, const float* X, int R, int V_local, int v0, int K,
                                         bool exact_mode, void* q8_x_scratch,
                                         float* blk_val_scratch, int32_t* blk_idx_scratch,
                                         float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                         const uint32_t* mask_words, int mask_stride_words,
                                         float* blk_lse_scratch, float* sum_exp_out) {
  return launch_m5_lm_head_q8_0_argmax_impl(
      W, X, R, V_local, v0, K, exact_mode, q8_x_scratch, /*x_is_preq8=*/true,
      blk_val_scratch, blk_idx_scratch, max_val_out, argmax_out, s,
      mask_words, mask_stride_words, blk_lse_scratch, sum_exp_out);
}

// True when Q8_0 dp4a (`M5Q8Act32` in `d_q8_x`) is the active linear path for batch size `R`:
// - Hopper (cc == 90, default VX_M5_HOPPER_R16_CUBLAS=0): R <= 16 (covers C=16 Serve!)
// - Non-Hopper (Ampere/Turing/Volta): R < 16 (since R == 16 enters IMMA/cuBLAS on sm_75..sm_89).
bool m5_q8_dp4a_active_for_r(int R) {
  if (R <= 0) return false;
  if (R < 16) return true;
  return (R <= 16) && (m5_device_cc_fast() == 90) && m5_hopper_q8_gemv_on() && !m5_hopper_r16_cublas();
}

// Pre-configures Hopper 55 KiB opt-in dynamic SMEM on R_BLK=8 Q8_0 GEMV & LM-head kernels ONCE outside graph capture
// so even the very first C=16 captured CUDA Graph at D=5632 hits 50.7 KiB SMEM cleanly.
void m5_hopper_prewarm_q8_smem(int dev, cudaStream_t s) {
  if (dev < 0 || dev >= 64) return;
  if (m5_device_cc_fast() != 90 || !m5_hopper_q8_gemv_on()) return;
  (void)m5_ensure_dyn_smem_once(g_m5_gemv8_smem_mask[0], m5_gemv_q8_0_dp4a_hopper_kernel<8, 8>, kMaxHopperQ8DynBytes8, s);
  (void)m5_ensure_dyn_smem_once(g_m5_gemv8_smem_mask[1], m5_gemv_q8_0_dp4a_hopper_kernel<8, 4>, kMaxHopperQ8DynBytes8, s);
  (void)m5_ensure_dyn_smem_once(g_m5_gemv8_smem_mask[2], m5_gemv_q8_0_dp4a_hopper_kernel<8, 2>, kMaxHopperQ8DynBytes8, s);
  (void)m5_ensure_dyn_smem_once(g_m5_gemv8_smem_mask[3], m5_gemv_q8_0_dp4a_hopper_kernel<8, 1>, kMaxHopperQ8DynBytes8, s);
  (void)m5_ensure_dyn_smem_once(g_m5_lm8_smem_mask[0], m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<8, false>, kMaxHopperQ8DynBytes8, s);
  (void)m5_ensure_dyn_smem_once(g_m5_lm8_smem_mask[1], m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<8, true>, kMaxHopperQ8DynBytes8, s);
}

// Pre-quantized Q8_0 linear entrypoints (skip redundant m5_quant_x_q8_kernel when caller already filled q8_x_scratch!).
void launch_m5_linear_preq8(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                            int R, int M, int K, int ld_x, int ld_y, bool add_to_y, bool exact_mode,
                            bool det_mode, void* q8_x_scratch, cudaStream_t s) {
  if (!exact_mode && !det_mode && m5_q8_dp4a_active_for_r(R) && M > 0 && K > 0 &&
      w_type == static_cast<uint32_t>(GgmlType::Q8_0) && q8_x_scratch != nullptr) {
    const M5Q8Act32* xq = static_cast<const M5Q8Act32*>(q8_x_scratch);
    const uint8_t* W8 = static_cast<const uint8_t*>(W);
    if (R == 1) {
      launch_gemv_q8_0_dp4a_r<1>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, false, s);
    } else if (R == 2) {
      launch_gemv_q8_0_dp4a_r<2>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, false, s);
    } else if (R >= 8 && m5_device_cc_fast() == 90 && m5_hopper_q8_gemv_on()) {
      launch_gemv_q8_0_dp4a_r<8>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, false, s);
    } else {
      launch_gemv_q8_0_dp4a_r<4>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, false, s);
    }
    return;
  }
  launch_m5_linear(cb, w_type, W, X, Y, R, M, K, ld_x, ld_y, add_to_y, exact_mode, det_mode, q8_x_scratch, s);
}

void launch_m5_linear_split2_preq8(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                                   float* Y1, int ld_y1, float* Y2, int ld_y2,
                                   int R, int split_m, int M, int K, int ld_x,
                                   bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s) {
  if (!exact_mode && !det_mode && m5_q8_dp4a_active_for_r(R) && M > 0 && K > 0 &&
      w_type == static_cast<uint32_t>(GgmlType::Q8_0) && q8_x_scratch != nullptr) {
    const M5Q8Act32* xq = static_cast<const M5Q8Act32*>(q8_x_scratch);
    const uint8_t* W8 = static_cast<const uint8_t*>(W);
    if (R == 1) {
      launch_gemv_q8_0_dp4a_r<1>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, false, s);
    } else if (R == 2) {
      launch_gemv_q8_0_dp4a_r<2>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, false, s);
    } else if (R >= 8 && m5_device_cc_fast() == 90 && m5_hopper_q8_gemv_on()) {
      launch_gemv_q8_0_dp4a_r<8>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, false, s);
    } else {
      launch_gemv_q8_0_dp4a_r<4>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, false, s);
    }
    return;
  }
  launch_m5_linear_split2(cb, w_type, W, X, Y1, ld_y1, Y2, ld_y2, R, split_m, M, K, ld_x, exact_mode, det_mode, q8_x_scratch, s);
}

void launch_m5_wide_res_read_rmsnorm_q8(const float* streams, float r0, float r1, float r2,
                                        const float* norm_w, float eps, float* out, void* out_q8,
                                        int R, int D, cudaStream_t s) {
  if (out_q8 != nullptr && (D & 31) == 0 && D <= 8192) {
    m5_launch_pdl(m5_wide_res_read_rmsnorm_q8_kernel, dim3(static_cast<unsigned>(R)), dim3(256u), 0u, s,
                  m5_hopper_pdl_for_r(R), streams, r0, r1, r2, norm_w, eps, out,
                  static_cast<M5Q8Act32*>(out_q8), R, D);
    return;
  }
  launch_m5_wide_res_read_rmsnorm(streams, r0, r1, r2, norm_w, eps, out, R, D, s);
}

void launch_m5_wide_res_write_read_rmsnorm_q8(float* streams,
                                              float ret0, float ret1, float ret2,
                                              float wr0, float wr1, float wr2,
                                              const float* u1, const float* u2,
                                              float r0, float r1, float r2, const float* norm_w,
                                              float eps, float* out, void* out_q8, int R, int D, cudaStream_t s) {
  if (out_q8 != nullptr && (D & 31) == 0 && D <= 8192) {
    m5_launch_pdl(m5_wide_res_write_read_rmsnorm_q8_kernel, dim3(static_cast<unsigned>(R)), dim3(256u), 0u, s,
                  m5_hopper_pdl_for_r(R), streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2,
                  r0, r1, r2, norm_w, eps, out, static_cast<M5Q8Act32*>(out_q8), R, D);
    return;
  }
  launch_m5_wide_res_write_read_rmsnorm(streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2, r0, r1, r2, norm_w, eps, out, R, D, s);
}

void launch_m5_wide_res_write_dual_read_rmsnorm_q8(float* streams,
                                                   float ret0, float ret1, float ret2,
                                                   float wr0, float wr1, float wr2,
                                                   const float* u1, const float* u2,
                                                   float r0_a, float r1_a, float r2_a, const float* nw_a,
                                                   float r0_b, float r1_b, float r2_b, const float* nw_b,
                                                   float eps, float* out_a, float* out_b,
                                                   void* out_q8_a, int R, int D, cudaStream_t s) {
  if (out_q8_a != nullptr && (D & 31) == 0 && D <= 8192) {
    m5_launch_pdl(m5_wide_res_write_dual_read_rmsnorm_q8_kernel, dim3(static_cast<unsigned>(R)), dim3(256u), 0u, s,
                  m5_hopper_pdl_for_r(R), streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2,
                  r0_a, r1_a, r2_a, nw_a, r0_b, r1_b, r2_b, nw_b, eps, out_a, out_b,
                  static_cast<M5Q8Act32*>(out_q8_a), R, D);
    return;
  }
  launch_m5_wide_res_write_dual_read_rmsnorm(streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2,
                                             r0_a, r1_a, r2_a, nw_a, r0_b, r1_b, r2_b, nw_b, eps, out_a, out_b, R, D, s);
}

void launch_m5_rmsnorm_q8(const float* x, const float* norm_w, float eps, float* out, void* out_q8,
                          int R, int D, cudaStream_t s) {
  if (out_q8 != nullptr && (D & 31) == 0 && D <= 8192) {
    m5_launch_pdl(m5_rmsnorm_q8_kernel, dim3(static_cast<unsigned>(R)), dim3(256u), 0u, s,
                  m5_hopper_pdl_for_r(R), x, norm_w, eps, out, static_cast<M5Q8Act32*>(out_q8), R, D);
    return;
  }
  launch_m5_rmsnorm(x, norm_w, eps, out, R, D, s);
}

void launch_m5_clamped_relu2_q8(float* x, void* out_q8, int64_t n, float clamp_c, cudaStream_t s) {
  if (n <= 0) return;
  if (out_q8 != nullptr && (n & 31) == 0) {
    const int64_t n4 = n >> 2;
    const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
    m5_launch_pdl(m5_clamped_relu2_q8_kernel, dim3(static_cast<unsigned>(g)), dim3(256u), 0u, s,
                  m5_hopper_pdl_for_r(n >= 32768 ? 8 : 1), x, static_cast<M5Q8Act32*>(out_q8), n, clamp_c);
    return;
  }
  launch_m5_clamped_relu2_inplace(x, n, clamp_c, s);
}

void launch_m5_gdp_chain_fused_q8(const float* qkv_conv, const float* z_in,
                                  const float* a_in, const float* b_in,
                                  const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                                  float rms_eps, float decay_min, int H_l,
                                  float* S_live_pool, float* ver_replay_pool,
                                  const int32_t* chain_slots, const int32_t* chain_offs,
                                  const int32_t* chain_lens, int n_chains, int max_chain_len,
                                  int n_gdp_layers, int gdp_l, bool write_live,
                                  float* u_out, void* u_q8_out, cudaStream_t s, int R_total) {
  const bool pdl = m5_hopper_pdl_for_r(R_total);
  const dim3 grid(static_cast<unsigned>(H_l), 8u, static_cast<unsigned>(n_chains));
  m5_launch_pdl(m5_gdp_chain_dvsplit_kernel, grid, dim3(128u), 0u, s, pdl,
                qkv_conv, z_in, a_in, b_in, ssm_a, dt_bias, decay_min, H_l,
                S_live_pool, ver_replay_pool, chain_slots, chain_offs, chain_lens, n_chains, max_chain_len,
                n_gdp_layers, gdp_l, write_live, u_out);
  const int norm_blocks = (R_total * H_l + 7) >> 3;
  m5_launch_pdl(m5_gdp_rms_norm_q8_kernel, dim3(static_cast<unsigned>(norm_blocks)), dim3(256u), 0u, s, pdl,
                u_out, ssm_norm, static_cast<M5Q8Act32*>(u_q8_out), rms_eps, R_total, H_l);
}

// Hopper Cycle 6 R=1 Fused MXFP4 MoE Up(+ReLU^2+Q8) & Down (optional atomic reduce directly into ar_sub!).
bool launch_m5_hopper_moe_mxfp4_r1(int ng_max, int K_lat, int exp_ff, float clamp_c, bool atomic_out,
                                   const uint64_t* ptr_up, const uint64_t* ptr_down,
                                   const int* starts, const int* cell_row, const float* cell_w,
                                   const void* z_q8, void* exp_hq, float* down_dst,
                                   const int* d_counts, cudaStream_t s) {
  if (!m5_hopper_moe_r1_enabled()) return false;
  if (ng_max <= 0 || K_lat <= 0 || exp_ff <= 0 || (K_lat & 31) != 0 || (exp_ff & 31) != 0) return false;
  if (!ptr_up || !ptr_down || !starts || !cell_row || !cell_w || !z_q8 || !exp_hq || !down_dst) return false;
  const bool pdl = m5_hopper_pdl_for_r(1);
  const dim3 up_grid(static_cast<unsigned>(exp_ff >> 5), static_cast<unsigned>(ng_max));
  m5_launch_pdl(k_hopper_m5_mxfp4_moe_up_relu2_q8_r1_sm90, up_grid, dim3(256u), 0u, s, pdl,
                ptr_up, starts, cell_row, static_cast<const M5Q8Act32*>(z_q8),
                static_cast<M5Q8Act32*>(exp_hq), ng_max, K_lat, exp_ff, clamp_c, d_counts);
  const dim3 dn_grid(static_cast<unsigned>((K_lat + 7) >> 3), static_cast<unsigned>(ng_max));
  if (atomic_out) {
    m5_launch_pdl(k_hopper_m5_mxfp4_moe_down_r1_sm90<true>, dn_grid, dim3(256u), 0u, s, pdl,
                  ptr_down, starts, cell_row, cell_w, static_cast<const M5Q8Act32*>(exp_hq),
                  down_dst, ng_max, exp_ff, K_lat, d_counts);
  } else {
    m5_launch_pdl(k_hopper_m5_mxfp4_moe_down_r1_sm90<false>, dn_grid, dim3(256u), 0u, s, pdl,
                  ptr_down, starts, cell_row, cell_w, static_cast<const M5Q8Act32*>(exp_hq),
                  down_dst, ng_max, exp_ff, K_lat, d_counts);
  }
  return true;
}

void launch_m5_init_streams(const float* emb, float* streams, int R, int D, cudaStream_t s) {
  const int D4 = D >> 2;
  const dim3 grid(static_cast<unsigned>((D4 + 255) >> 8), static_cast<unsigned>(R));
  m5_init_streams_kernel<<<grid, 256, 0, s>>>(emb, streams, R, D);
}

void launch_m5_wide_res_read_rmsnorm(const float* streams, float r0, float r1, float r2,
                                     const float* norm_w, float eps, float* out, int R, int D,
                                     cudaStream_t s) {
  m5_wide_res_read_rmsnorm_kernel<<<R, 256, 0, s>>>(streams, r0, r1, r2, norm_w, eps, out, R, D);
}

void launch_m5_wide_res_dual_read_rmsnorm(const float* streams,
                                          float r0_a, float r1_a, float r2_a, const float* nw_a,
                                          float r0_b, float r1_b, float r2_b, const float* nw_b,
                                          float eps, float* out_a, float* out_b, int R, int D,
                                          cudaStream_t s) {
  m5_wide_res_dual_read_rmsnorm_kernel<<<R, 256, 0, s>>>(
      streams, r0_a, r1_a, r2_a, nw_a, r0_b, r1_b, r2_b, nw_b, eps, out_a, out_b, R, D);
}

void launch_m5_wide_res_write(float* streams, float ret0, float ret1, float ret2,
                              float wr0, float wr1, float wr2,
                              const float* u1, const float* u2, int R, int D, cudaStream_t s) {
  const int D4 = D >> 2;
  const dim3 grid(static_cast<unsigned>((D4 + 255) >> 8), static_cast<unsigned>(R));
  m5_wide_res_write_kernel<<<grid, 256, 0, s>>>(streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2, R, D);
}

void launch_m5_wide_res_write_read_rmsnorm(float* streams,
                                           float ret0, float ret1, float ret2,
                                           float wr0, float wr1, float wr2,
                                           const float* u1, const float* u2,
                                           float r0, float r1, float r2, const float* norm_w,
                                           float eps, float* out, int R, int D, cudaStream_t s) {
  m5_wide_res_write_read_rmsnorm_kernel<<<R, 256, 0, s>>>(
      streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2, r0, r1, r2, norm_w, eps, out, R, D);
}

void launch_m5_wide_res_write_dual_read_rmsnorm(float* streams,
                                                float ret0, float ret1, float ret2,
                                                float wr0, float wr1, float wr2,
                                                const float* u1, const float* u2,
                                                float r0_a, float r1_a, float r2_a, const float* nw_a,
                                                float r0_b, float r1_b, float r2_b, const float* nw_b,
                                                float eps, float* out_a, float* out_b, int R, int D,
                                                cudaStream_t s) {
  m5_wide_res_write_dual_read_rmsnorm_kernel<<<R, 256, 0, s>>>(
      streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2,
      r0_a, r1_a, r2_a, nw_a, r0_b, r1_b, r2_b, nw_b, eps, out_a, out_b, R, D);
}

void launch_m5_rmsnorm(const float* x, const float* norm_w, float eps, float* out, int R, int D,
                       cudaStream_t s) {
  m5_rmsnorm_kernel<<<R, 256, 0, s>>>(x, norm_w, eps, out, R, D);
}

void launch_m5_rmsnorm_concat2(const float* a, const float* nw_a, const float* b, const float* nw_b,
                               float eps, float* out_2d, int R, int D, cudaStream_t s) {
  m5_rmsnorm_concat2_kernel<<<R, 256, 0, s>>>(a, nw_a, b, nw_b, eps, out_2d, R, D);
}

void launch_m5_layernorm(const float* x, const float* w, const float* b, float eps, float* out,
                         int R, int D, cudaStream_t s) {
  m5_launch_pdl(m5_layernorm_kernel, dim3(static_cast<unsigned>(R)), dim3(256u), 0u, s, m5_hopper_pdl_for_r(R),
                x, w, b, eps, out, R, D);
}

void launch_m5_clamped_relu2_inplace(float* x, int64_t n, float clamp_c, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_launch_pdl(m5_clamped_relu2_kernel, dim3(static_cast<unsigned>(g)), dim3(256u), 0u, s,
                m5_hopper_pdl_for_r(n >= 32768 ? 8 : 1), x, n, clamp_c);
}

void launch_m5_clamped_relu2_counted(float* h, int n_cells_max, int K, float clamp_c, cudaStream_t s,
                                     const int* d_counts) {
  if (n_cells_max <= 0 || K <= 0) return;
  const int64_t n4 = (static_cast<int64_t>(n_cells_max) * static_cast<int64_t>(K)) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_clamped_relu2_counted_kernel<<<g, 256, 0, s>>>(h, n_cells_max, K, clamp_c, d_counts);
}

void launch_m5_add2(float* dst, const float* a, const float* b, const float* c_opt, int64_t n,
                    cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_add2_kernel<<<g, 256, 0, s>>>(dst, a, b, c_opt, n);
}

void launch_m5_add_inplace(float* dst, const float* src, int64_t n, cudaStream_t s, bool src_coherent) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  if (src_coherent) {
    m5_add_inplace_kernel<true><<<g, 256, 0, s>>>(dst, src, n);
  } else {
    m5_add_inplace_kernel<false><<<g, 256, 0, s>>>(dst, src, n);
  }
}

void launch_m5_gdp_conv_decode(const float* qkv_in, const float* conv_w, float* conv_state_pool,
                               const int32_t* slot_ids, int n_gdp_layers, int gdp_l,
                               int R, int conv_C, float* qkv_out, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((conv_C + 255) >> 8), static_cast<unsigned>(R));
  m5_launch_pdl(m5_gdp_conv_decode_kernel, grid, dim3(256u), 0u, s, m5_hopper_pdl_for_r(R),
                qkv_in, conv_w, conv_state_pool, slot_ids, n_gdp_layers, gdp_l, R, conv_C, qkv_out);
}

void launch_m5_gdp_conv_verify(const float* qkv_in, const float* conv_w,
                               const float* conv_state_pool, float* qkv_ver_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, int conv_C, float* qkv_out,
                               cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((conv_C + 255) >> 8), static_cast<unsigned>(n_chains));
  m5_gdp_conv_verify_kernel<<<grid, 256, 0, s>>>(
      qkv_in, conv_w, conv_state_pool, qkv_ver_pool, chain_slots, chain_offs, chain_lens,
      n_chains, max_chain_len, n_gdp_layers, gdp_l, conv_C, qkv_out);
}

void launch_m5_gdp_conv_commit(float* conv_state_pool, const float* qkv_ver_pool,
                               int slot, int ci, int n_acc, int max_chain_len,
                               int n_gdp_layers, int conv_C, cudaStream_t s) {
  if (n_acc <= 0 || n_gdp_layers <= 0 || conv_C <= 0) return;
  const dim3 grid(static_cast<unsigned>((conv_C + 255) >> 8), static_cast<unsigned>(n_gdp_layers));
  m5_gdp_conv_commit_kernel<<<grid, 256, 0, s>>>(
      conv_state_pool, qkv_ver_pool, slot, ci, n_acc, max_chain_len, n_gdp_layers, conv_C);
}

void launch_m5_gdp_conv_prefill(const float* qkv_in, const float* conv_w, float* conv_state_slot,
                                int T, int conv_C, float* qkv_out, cudaStream_t s) {
  if (T <= 0 || conv_C <= 0) return;
  const int gx = (conv_C + 255) >> 8;
  const int gy = (T + 7) >> 3;
  m5_gdp_conv_prefill_par_kernel<<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
      qkv_in, conv_w, conv_state_slot, T, conv_C, qkv_out);
  m5_gdp_conv_save_state_kernel<<<gx, 256, 0, s>>>(qkv_in, conv_state_slot, T, conv_C);
}

void launch_m5_gdp_chain_fused(const float* qkv_conv, const float* z_in,
                               const float* a_in, const float* b_in,
                               const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                               float rms_eps, float decay_min, int H_l,
                               float* S_live_pool, float* ver_replay_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, bool write_live,
                               float* u_out, cudaStream_t s, int R_total) {
  if (R_total > 0) {
    // 16-Lane Gram-Decoupled Dv-split kernel (128 threads = 4 warps x 2 Dv rows -> 48..320 CTAs across Ampere/Hopper SMs!).
    const dim3 grid(static_cast<unsigned>(H_l), 8u, static_cast<unsigned>(n_chains));
    m5_launch_pdl(m5_gdp_chain_dvsplit_kernel, grid, dim3(128u), 0u, s, m5_hopper_pdl_for_r(R_total),
                  qkv_conv, z_in, a_in, b_in, ssm_a, dt_bias, decay_min, H_l,
                  S_live_pool, ver_replay_pool, chain_slots, chain_offs, chain_lens, n_chains, max_chain_len,
                  n_gdp_layers, gdp_l, write_live, u_out);
    const int norm_blocks = (R_total * H_l + 7) >> 3;
    m5_launch_pdl(m5_gdp_rms_norm_kernel, dim3(static_cast<unsigned>(norm_blocks)), dim3(256u), 0u, s,
                  m5_hopper_pdl_for_r(R_total), u_out, ssm_norm, rms_eps, R_total, H_l);
    return;
  }
  // Single-launch fused kernel avoids extra rms_norm launches on R=1 Decode!
  const dim3 grid(static_cast<unsigned>(H_l), static_cast<unsigned>(n_chains));
  m5_gdp_chain_fused_kernel<<<grid, 256, 0, s>>>(
      qkv_conv, z_in, a_in, b_in, ssm_a, dt_bias, ssm_norm, rms_eps, decay_min, H_l,
      S_live_pool, ver_replay_pool, chain_slots, chain_offs, chain_lens, n_chains, max_chain_len,
      n_gdp_layers, gdp_l, write_live, u_out);
}

void launch_m5_gdp_commit_replay(float* S_live_pool, const float* ver_replay_pool,
                                 int slot, int ci, int n_acc, int max_chain_len,
                                 int n_gdp_layers, int H_l, cudaStream_t s) {
  if (n_acc <= 0 || n_gdp_layers <= 0 || H_l <= 0) return;
  const dim3 grid(static_cast<unsigned>(H_l), 8u, static_cast<unsigned>(n_gdp_layers));
  m5_gdp_commit_replay_kernel<<<grid, 128, 0, s>>>(
      S_live_pool, ver_replay_pool, slot, ci, n_acc, max_chain_len, n_gdp_layers, H_l);
}

bool m5_gdp_wy_tc_supported() {
  static std::atomic<int> s_prep_ok[64]{};
  static std::atomic<int> s_sweep_ok[64]{};
  return m5_kernel_sm75_ok(m5_gdp_wy_prep_kernel, s_prep_ok) &&
         m5_kernel_sm75_ok(m5_gdp_wy_sweep_dvsplit_kernel, s_sweep_ok);
}

size_t m5_gdp_wy_workspace_floats(int T, int H_l) {
  const int n_chunks = (T + kWyM - 1) / kWyM;
  return static_cast<size_t>(std::max(1, n_chunks)) * static_cast<size_t>(std::max(1, H_l)) * kWyChunkFloats;
}

void launch_m5_gdp_prefill_wy(const float* qkv_conv, const float* z_in,
                              const float* a_in, const float* b_in,
                              const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                              float rms_eps, float decay_min, int T, int H_l,
                              float* S_live_slot, float* workspace, float* u_out, cudaStream_t s) {
  if (T <= 0 || H_l <= 0) return;
  const int n_chunks = (T + kWyM - 1) / kWyM;
  const dim3 prep_grid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(H_l));
  m5_gdp_wy_prep_kernel<<<prep_grid, 256, 0, s>>>(
      qkv_conv, a_in, b_in, ssm_a, dt_bias, decay_min, T, H_l, n_chunks, workspace);
  bool launched_pipe4 = false;
  if (m5_hopper_gdp_wy_pipe_on() && ((reinterpret_cast<uintptr_t>(workspace) & 15u) == 0u)) {
    static std::atomic<int> s_pipe4_ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
      int st = s_pipe4_ok[dev].load(std::memory_order_acquire);
      if (st == 0) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool is_capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess &&
                                   cap_st != cudaStreamCaptureStatusNone);
        if (!is_capturing) {
          const cudaError_t ae = cudaFuncSetAttribute(
              m5_gdp_wy_sweep_dvsplit4_pipe_sm90_kernel,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              static_cast<int>(sizeof(M5GdpWyPipe4Smem)));
          if (ae == cudaSuccess) {
            st = 1;
            s_pipe4_ok[dev].store(1, std::memory_order_release);
          } else {
            (void)cudaGetLastError();
            st = -1;
            s_pipe4_ok[dev].store(-1, std::memory_order_release);
          }
        }
      }
      if (st > 0) {
        const dim3 sweep_grid(static_cast<unsigned>(H_l), 4u);
        m5_gdp_wy_sweep_dvsplit4_pipe_sm90_kernel<<<sweep_grid, 256, sizeof(M5GdpWyPipe4Smem), s>>>(
            workspace, z_in, T, H_l, n_chunks, S_live_slot, u_out);
        launched_pipe4 = true;
      }
    }
  }
  if (!launched_pipe4) {
    if (m5_hopper_gdp_wy8_on()) {
      const dim3 sweep_grid(static_cast<unsigned>(H_l), 8u);
      m5_gdp_wy_sweep_dvsplit8_sm90_kernel<<<sweep_grid, 128, 0, s>>>(
          workspace, z_in, T, H_l, n_chunks, S_live_slot, u_out);
    } else {
      const dim3 sweep_grid(static_cast<unsigned>(H_l), 4u);
      m5_gdp_wy_sweep_dvsplit_kernel<<<sweep_grid, 256, 0, s>>>(
          workspace, z_in, T, H_l, n_chunks, S_live_slot, u_out);
    }
  }
  const int norm_blocks = (T * H_l + 7) >> 3;
  m5_launch_pdl(m5_gdp_rms_norm_kernel, dim3(static_cast<unsigned>(norm_blocks)), dim3(256u), 0u, s,
                m5_hopper_pdl_for_r(T), u_out, ssm_norm, rms_eps, T, H_l);
}

void launch_m5_kv_append(const float* k_in, const float* v_in, const float* k_idx_in,
                         void* kv_k_pool, void* kv_v_pool, void* idx_k_pool,
                         const int32_t* slot_ids, const int32_t* pos_ids,
                         int R, int max_ctx, int n_kv_layers, int kv_l,
                         KvMode kv_mode, cudaStream_t s,
                         void* kv_k_scale_pool, void* kv_v_scale_pool) {
  if (R <= 0) return;
  const int k_fmt = m5_kv_k_fmt(kv_mode);
  const int v_fmt = m5_kv_v_fmt(kv_mode);
  const bool idx_is_f32 = (kv_mode == KvMode::F32);
  if ((k_fmt >= 2 && kv_k_scale_pool == nullptr) || (v_fmt >= 2 && kv_v_scale_pool == nullptr)) {
    fail("mistral5: launch_m5_kv_append missing scale pool for kv_mode={}", kv_mode_name(kv_mode));
  }
  m5_launch_pdl(m5_kv_append_kernel, dim3(static_cast<unsigned>(R)), dim3(256u), 0u, s, m5_hopper_pdl_for_r(R),
                k_in, v_in, k_idx_in, kv_k_pool, kv_v_pool, idx_k_pool, kv_k_scale_pool, kv_v_scale_pool,
                slot_ids, pos_ids, R, max_ctx, n_kv_layers, kv_l, k_fmt, v_fmt, idx_is_f32);
}

// VX_M5_DSA_SPLIT=0 restores the single-block decode scan and the max_ctx-strided prefill scorer.
static bool m5_dsa_split_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VX_M5_DSA_SPLIT");
    return !(e && *e == '0' && e[1] == '\0');
  }();
  return on;
}

// VX_M5_DSA_SELECT_SPLIT=0 keeps the single-block decode selection; unset, empty or 1 spreads it over kSelSplits blocks.
bool m5_dsa_select_split_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VX_M5_DSA_SELECT_SPLIT");
    if (!e || !*e || std::strcmp(e, "1") == 0) return true;
    if (std::strcmp(e, "0") != 0) fail("mistral5: VX_M5_DSA_SELECT_SPLIT='{}' (expected 0 or 1)", e);
    return false;
  }();
  return on;
}

static bool m5_dsa_uses_tc_prefill(int R, int idx_H, int idx_D, bool idx_is_f32,
                                   bool det_mode, bool single_slot_prefill, int max_kv_len) {
  return !det_mode && single_slot_prefill && !idx_is_f32 && (idx_H == 4 || idx_H == 8) && idx_D == 128 &&
         (R >= 16 || (R >= 2 && max_kv_len >= 4096)) && m5_dsa_tc_hw_ok(idx_H);
}

int m5_dsa_prefill_score_stride(int R, int max_ctx, int idx_H, int idx_D, bool idx_is_f32,
                                bool det_mode, bool single_slot_prefill, int max_kv_len) {
  if (max_kv_len <= 0 || max_kv_len > max_ctx || !m5_dsa_split_enabled() ||
      !m5_dsa_uses_tc_prefill(R, idx_H, idx_D, idx_is_f32, det_mode, single_slot_prefill, max_kv_len)) {
    return 0;
  }
  return static_cast<int>(std::min<int64_t>((static_cast<int64_t>(max_kv_len) + 63) & ~int64_t{63}, max_ctx));
}

void launch_m5_dsa_topk(const float* q_idx, const float* w_idx, const void* idx_k_pool,
                        const int32_t* slot_ids, const int32_t* pos_ids,
                        int R, int max_ctx, int n_kv_layers, int kv_l,
                        int idx_H, int idx_D, int topk, bool idx_is_f32,
                        float* scores_scratch, int32_t* idx_out, cudaStream_t s,
                        bool det_mode, bool single_slot_prefill, int max_kv_len, int score_stride,
                        size_t scores_floats) {
  if (idx_H < 1 || idx_H > 8 || idx_D != 128) {
    fail("mistral5: unsupported DSA indexer shape idx_H={} idx_D={} (supported: idx_H in [1..8], idx_D == 128)",
         idx_H, idx_D);
  }
  if (R <= 0) return;
  const bool tc_prefill =
      m5_dsa_uses_tc_prefill(R, idx_H, idx_D, idx_is_f32, det_mode, single_slot_prefill, max_kv_len);
  if (score_stride > 0 && (!tc_prefill || score_stride < max_kv_len)) {
    fail("mistral5: DSA score_stride={} needs the TC prefill scorer and must cover max_kv_len={}", score_stride, max_kv_len);
  }
  if (tc_prefill) {
    const int stride = (score_stride > 0) ? score_stride : max_ctx;
    const int q_blks = (R + 15) >> 4;
    int k_splits = (R < 16)
                       ? std::clamp((max_kv_len + 1023) / 1024, 1, 16)
                       : ((max_kv_len >= 12288) ? 4 : ((max_kv_len >= 4096) ? 2 : 1));
    // Scores are independent per (row, key), so more key splits only fill more SMs.
    if (max_kv_len > 0 && m5_dsa_split_enabled()) k_splits = std::clamp(128 / q_blks, k_splits, 64);
    const dim3 sgrid(static_cast<unsigned>(q_blks), static_cast<unsigned>(k_splits));
    if (idx_H == 4) {
      constexpr size_t kSmem4 = (4 * 16 + 64) * 128 * sizeof(__half);  // 32 KB
      m5_dsa_score_prefill_tc_kernel<4><<<sgrid, 256, kSmem4, s>>>(
          q_idx, w_idx, static_cast<const __half*>(idx_k_pool), slot_ids, pos_ids,
          R, max_ctx, stride, n_kv_layers, kv_l, topk, k_splits, scores_scratch);
    } else {
      constexpr size_t kSmem8 = (8 * 16 + 64) * 128 * sizeof(__half);  // 48 KB -> 2 CTAs/SM on sm_86!
      (void)cudaFuncSetAttribute(m5_dsa_score_prefill_tc_kernel<8>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kSmem8));
      m5_dsa_score_prefill_tc_kernel<8><<<sgrid, 256, kSmem8, s>>>(
          q_idx, w_idx, static_cast<const __half*>(idx_k_pool), slot_ids, pos_ids,
          R, max_ctx, stride, n_kv_layers, kv_l, topk, k_splits, scores_scratch);
    }
    m5_dsa_radix_select_kernel<<<R, 256, 0, s>>>(pos_ids, R, stride, topk, scores_scratch, idx_out);
    return;
  }
  if (!det_mode && idx_H == 4 && m5_dsa_split_enabled()) {
    // One block per row keeps a single SM busy; 64 position ranges per row spread the scan over the GPU.
    constexpr int kSplits = 64;
    const dim3 grid(static_cast<unsigned>(kSplits), static_cast<unsigned>(R));
    m5_dsa_score_split_kernel<<<grid, 256, 0, s>>>(
        q_idx, w_idx, idx_k_pool, slot_ids, pos_ids, R, max_ctx, n_kv_layers, kv_l, idx_H, idx_D, topk, kSplits,
        idx_is_f32, scores_scratch);
    // Decode only. The workspace is the part of the score buffer behind the R rows scored above.
    constexpr int kSelMinLen = 16384;
    const size_t ws_off = static_cast<size_t>(R) * static_cast<size_t>(max_ctx);
    const size_t ws_n = static_cast<size_t>(R) * kSelRow;
    if (!single_slot_prefill && max_ctx >= kSelMinLen && (max_kv_len == 0 || max_kv_len >= kSelMinLen) &&
        ws_off + ws_n <= scores_floats && m5_dsa_select_split_enabled()) {
      static const bool logged = []() {
        std::fprintf(stderr, "mistral5: DSA select on 64 blocks\n");
        return true;
      }();
      (void)logged;
      const uint32_t* keys = reinterpret_cast<const uint32_t*>(scores_scratch);
      uint32_t* ws = reinterpret_cast<uint32_t*>(scores_scratch) + ws_off;
      const dim3 sel(static_cast<unsigned>(kSelSplits), static_cast<unsigned>(R));
      VX_CK(cudaMemsetAsync(ws, 0, ws_n * sizeof(uint32_t), s));
      m5_dsa_select_split_kernel<0><<<sel, 256, 0, s>>>(pos_ids, R, max_ctx, topk, keys, ws, idx_out);
      m5_dsa_select_split_kernel<1><<<sel, 256, 0, s>>>(pos_ids, R, max_ctx, topk, keys, ws, idx_out);
      m5_dsa_select_split_kernel<2><<<sel, 256, 0, s>>>(pos_ids, R, max_ctx, topk, keys, ws, idx_out);
      m5_dsa_select_split_kernel<3><<<sel, 256, 0, s>>>(pos_ids, R, max_ctx, topk, keys, ws, idx_out);
      m5_dsa_select_split_kernel<4><<<sel, 256, 0, s>>>(pos_ids, R, max_ctx, topk, keys, ws, idx_out);
      return;
    }
    m5_dsa_radix_select_kernel<<<R, 256, 0, s>>>(pos_ids, R, max_ctx, topk, scores_scratch, idx_out);
    return;
  }
  m5_dsa_topk_kernel<<<R, 256, 0, s>>>(
      q_idx, w_idx, idx_k_pool, slot_ids, pos_ids, R, max_ctx, n_kv_layers, kv_l,
      idx_H, idx_D, topk, idx_is_f32, scores_scratch, idx_out);
}

void launch_m5_mqa_decode(const float* q_in, const void* kv_k_pool, const void* kv_v_pool,
                          const int32_t* slot_ids, const int32_t* pos_ids,
                          const int32_t* sparse_idx, int topk,
                          int R, int Q_l, int max_ctx, int n_kv_layers, int kv_l,
                          int max_kv_len, KvMode kv_mode,
                          float* split_scratch, float* attn_out, cudaStream_t s,
                          int fixed_splits,
                          const void* kv_k_scale_pool, const void* kv_v_scale_pool,
                          size_t split_scratch_slots) {
  if (Q_l > 32) {
    fail("mistral5: unsupported local MQA head count Q_l={} (max 32)", Q_l);
  }
  if (R <= 0 || Q_l <= 0) return;
  const int k_fmt = m5_kv_k_fmt(kv_mode);
  const int v_fmt = m5_kv_v_fmt(kv_mode);
  if ((k_fmt >= 2 && kv_k_scale_pool == nullptr) || (v_fmt >= 2 && kv_v_scale_pool == nullptr)) {
    fail("mistral5: launch_m5_mqa_decode missing scale pool for kv_mode={}", kv_mode_name(kv_mode));
  }
  const int eff_max = (sparse_idx && max_kv_len > topk) ? topk : max_kv_len;
  int n_splits = (fixed_splits > 0) ? std::clamp(fixed_splits, 1, 16)
                                    : std::clamp((eff_max + 255) / 256, 1, 16);
  if (split_scratch_slots > 0) {
    if (static_cast<size_t>(R) > split_scratch_slots) {
      fail("mistral5: launch_m5_mqa_decode R={} exceeds split_scratch_slots={}", R, split_scratch_slots);
    }
    const int max_sp = static_cast<int>(std::min<size_t>(16ULL, split_scratch_slots / static_cast<size_t>(R)));
    if (n_splits > max_sp) n_splits = std::max(1, max_sp);
  }
  const bool pdl = m5_hopper_pdl_for_r(R);
  if (m5_device_cc() >= 75 && k_fmt != 0 && Q_l >= 8 && (reinterpret_cast<uintptr_t>(q_in) & 15u) == 0u) {
    const int n_q_blks = (Q_l + 15) >> 4;
    const dim3 sp_grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(R), static_cast<unsigned>(n_q_blks));
    const bool fast_f16 = (kv_mode == KvMode::F16) &&
                          (((reinterpret_cast<uintptr_t>(kv_k_pool) | reinterpret_cast<uintptr_t>(kv_v_pool)) & 15u) == 0u);
    if (fast_f16) {
      m5_launch_pdl(m5_mqa_decode_split_tc_kernel<true>, sp_grid, dim3(256u), 0u, s, pdl,
                    q_in, kv_k_pool, kv_v_pool, kv_k_scale_pool, kv_v_scale_pool, slot_ids, pos_ids, sparse_idx, topk,
                    R, Q_l, max_ctx, n_kv_layers, kv_l, n_splits, k_fmt, v_fmt, split_scratch);
    } else {
      m5_mqa_decode_split_tc_kernel<false><<<sp_grid, 256, 0, s>>>(
          q_in, kv_k_pool, kv_v_pool, kv_k_scale_pool, kv_v_scale_pool, slot_ids, pos_ids, sparse_idx, topk,
          R, Q_l, max_ctx, n_kv_layers, kv_l, n_splits, k_fmt, v_fmt, split_scratch);
    }
  } else {
    const int q_grp = std::min(Q_l, 8);
    const int n_q_blks = (Q_l + q_grp - 1) / q_grp;
    const dim3 sp_grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(R), static_cast<unsigned>(n_q_blks));
    m5_mqa_decode_split_kernel<<<sp_grid, q_grp * 32, 0, s>>>(
        q_in, kv_k_pool, kv_v_pool, kv_k_scale_pool, kv_v_scale_pool, slot_ids, pos_ids, sparse_idx, topk,
        R, Q_l, q_grp, max_ctx, n_kv_layers, kv_l, n_splits, k_fmt, v_fmt, split_scratch);
  }
  const dim3 rd_grid(static_cast<unsigned>(Q_l), static_cast<unsigned>(R));
  m5_launch_pdl(m5_mqa_decode_reduce_kernel, rd_grid, dim3(256u), 0u, s, pdl,
                split_scratch, R, Q_l, n_splits, attn_out);
}

void launch_m5_mqa_prefill(const float* q_in, const void* kv_k_slot, const void* kv_v_slot,
                           const int32_t* sparse_idx, int topk,
                           int T, int pos0, int Q_l, KvMode kv_mode,
                           float* attn_out, cudaStream_t s,
                           const void* kv_k_scale_slot, const void* kv_v_scale_slot) {
  if (Q_l > 32) {
    fail("mistral5: unsupported local MQA head count Q_l={} (max 32)", Q_l);
  }
  if (T <= 0 || Q_l <= 0) return;
  const int k_fmt = m5_kv_k_fmt(kv_mode);
  const int v_fmt = m5_kv_v_fmt(kv_mode);
  if ((k_fmt >= 2 && kv_k_scale_slot == nullptr) || (v_fmt >= 2 && kv_v_scale_slot == nullptr)) {
    fail("mistral5: launch_m5_mqa_prefill missing scale slot for kv_mode={}", kv_mode_name(kv_mode));
  }
  if (m5_device_cc() >= 75 && k_fmt != 0 && (reinterpret_cast<uintptr_t>(q_in) & 15u) == 0u) {
    const int q_tile = (sparse_idx == nullptr && Q_l <= 8) ? (16 / Q_l) : 1;
    const int n_blk = (T + q_tile - 1) / q_tile;
    const int gy = (Q_l + 15) >> 4;
    const dim3 tc_grid(static_cast<unsigned>(n_blk), static_cast<unsigned>(gy));
    const bool fast_f16 = (kv_mode == KvMode::F16) &&
                          ((reinterpret_cast<uintptr_t>(kv_k_slot) | reinterpret_cast<uintptr_t>(kv_v_slot)) & 15u) == 0u;
    if (fast_f16) {
      m5_mqa_prefill_tc_kernel<true><<<tc_grid, 256, 0, s>>>(
          q_in, kv_k_slot, kv_v_slot, kv_k_scale_slot, kv_v_scale_slot,
          sparse_idx, topk, T, pos0, Q_l, q_tile, k_fmt, v_fmt, attn_out);
    } else {
      m5_mqa_prefill_tc_kernel<false><<<tc_grid, 256, 0, s>>>(
          q_in, kv_k_slot, kv_v_slot, kv_k_scale_slot, kv_v_scale_slot,
          sparse_idx, topk, T, pos0, Q_l, q_tile, k_fmt, v_fmt, attn_out);
    }
    return;
  }
  if (sparse_idx == nullptr) {
    const int q_grp = std::min(Q_l, 8);
    const int q_tile = std::clamp(8 / q_grp, 1, 4);
    const int n_t_blk = (T + q_tile - 1) / q_tile;
    const int n_q_blk = (Q_l + q_grp - 1) / q_grp;
    const dim3 grid(static_cast<unsigned>(n_t_blk), static_cast<unsigned>(n_q_blk));
    m5_mqa_prefill_dense_multi_kernel<<<grid, q_tile * q_grp * 32, 0, s>>>(
        q_in, kv_k_slot, kv_v_slot, kv_k_scale_slot, kv_v_scale_slot, T, pos0, Q_l, q_grp, q_tile, k_fmt, v_fmt, attn_out);
    return;
  }
  const int q_grp = std::min(Q_l, 8);
  const int n_q_blk = (Q_l + q_grp - 1) / q_grp;
  const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_q_blk));
  m5_mqa_prefill_kernel<<<grid, q_grp * 32, 0, s>>>(
      q_in, kv_k_slot, kv_v_slot, kv_k_scale_slot, kv_v_scale_slot, sparse_idx, topk, T, pos0, Q_l, q_grp, k_fmt, v_fmt,
      attn_out);
}

void launch_m5_router_topk(const float* router_logits, const float* exp_bias,
                           int R, int n_exp, int K_top, bool bias_in_logits,
                           bool weights_norm, float routed_scale,
                           int32_t* top_ids, float* top_w, cudaStream_t s) {
  if (n_exp < 1 || n_exp > 1024 || K_top < 1 || K_top > n_exp) {
    fail("mistral5: unsupported MoE router shape n_exp={} K_top={} (supported: n_exp in [1..1024], 1 <= K_top <= n_exp)",
         n_exp, K_top);
  }
  if (R <= 0) return;
  m5_launch_pdl(m5_router_topk_kernel, dim3(static_cast<unsigned>(R)), dim3(256u), 0u, s, m5_hopper_pdl_for_r(R),
                router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale, top_ids, top_w);
}

void launch_m5_publish_router_mapped(const int32_t* d_top_ids, const float* d_top_w,
                                     int32_t* dst_mapped_ids, float* dst_mapped_w,
                                     uint32_t* d_seq_counter, uint32_t* dst_mapped_flag,
                                     int count, cudaStream_t s) {
  if (count <= 0) return;
  m5_publish_router_mapped_kernel<<<1, 128, 0, s>>>(
      d_top_ids, d_top_w, dst_mapped_ids, dst_mapped_w, d_seq_counter, dst_mapped_flag, count);
}

void launch_m5_publish_z_a8_mapped(const int8_t* d_z_i8, const float* d_z_scale, const int32_t* d_z_sum,
                                   int8_t* dst_mapped_i8, float* dst_mapped_scale, int32_t* dst_mapped_sum,
                                   uint32_t* d_seq_counter, uint32_t* dst_mapped_flag,
                                   int R, int D_lat, cudaStream_t s) {
  if (R <= 0 || D_lat <= 0) return;
  m5_publish_z_a8_mapped_kernel<<<1, 256, 0, s>>>(
      d_z_i8, d_z_scale, d_z_sum, dst_mapped_i8, dst_mapped_scale, dst_mapped_sum,
      d_seq_counter, dst_mapped_flag, R, D_lat);
}

void launch_m5_moe_bucket_resident(const int32_t* top_ids, const float* top_w,
                                   int R, int K_top, int e0, int E_l,
                                   const uint8_t* d_up_slab, size_t up_exp_bytes,
                                   const uint8_t* d_down_slab, size_t down_exp_bytes,
                                   uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                   int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                   int32_t* d_counts, cudaStream_t s,
                                   const uint64_t* d_up_off_loc, const uint64_t* d_dn_off_loc,
                                   const int32_t* d_exp_ff_loc, int32_t* d_exp_ff_active) {
  if (E_l > 512) {
    fail("mistral5: unsupported local expert count E_l={} (max 512)", E_l);
  }
  if (R <= 0 || E_l <= 0) return;
  m5_launch_pdl(m5_moe_bucket_resident_kernel, dim3(1u), dim3(256u), 0u, s, m5_hopper_pdl_for_r(R),
                top_ids, top_w, R, K_top, e0, E_l,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_up_slab)), up_exp_bytes,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_down_slab)), down_exp_bytes,
                d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, d_counts,
                d_up_off_loc, d_dn_off_loc, d_exp_ff_loc, d_exp_ff_active);
}

void launch_m5_router_topk_bucket_resident(const float* router_logits, const float* exp_bias,
                                           int R, int n_exp, int K_top, bool bias_in_logits,
                                           bool weights_norm, float routed_scale,
                                           int e0, int E_l, int D_lat,
                                           const uint8_t* d_up_slab, size_t up_exp_bytes,
                                           const uint8_t* d_down_slab, size_t down_exp_bytes,
                                           int32_t* top_ids, float* top_w,
                                           uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                           int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                           int32_t* d_counts, float* d_ar_buf_zero, cudaStream_t s,
                                           const uint64_t* d_up_off_loc, const uint64_t* d_dn_off_loc,
                                           const int32_t* d_exp_ff_loc, int32_t* d_exp_ff_active) {
  if (n_exp < 1 || n_exp > 1024 || K_top < 1 || K_top > n_exp || E_l > 512) {
    fail("mistral5: unsupported MoE resident bucket shape n_exp={} K_top={} E_l={}", n_exp, K_top, E_l);
  }
  if (R <= 0 || E_l <= 0) return;
  if (R <= 16 && n_exp <= 512 && K_top <= 32 && (D_lat & 3) == 0) {
    m5_launch_pdl(m5_router_topk_bucket_resident_small_kernel, dim3(1u), dim3(256u), 0u, s, m5_hopper_pdl_for_r(R),
                  router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale,
                  e0, E_l, D_lat,
                  static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_up_slab)), up_exp_bytes,
                  static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_down_slab)), down_exp_bytes,
                  top_ids, top_w, d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, d_counts, d_ar_buf_zero,
                  d_up_off_loc, d_dn_off_loc, d_exp_ff_loc, d_exp_ff_active);
    return;
  }
  launch_m5_router_topk(router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale,
                        top_ids, top_w, s);
  launch_m5_moe_bucket_resident(top_ids, top_w, R, K_top, e0, E_l, d_up_slab, up_exp_bytes, d_down_slab,
                                down_exp_bytes, d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, d_counts, s,
                                d_up_off_loc, d_dn_off_loc, d_exp_ff_loc, d_exp_ff_active);
  if (d_ar_buf_zero != nullptr) {
    (void)cudaMemsetAsync(d_ar_buf_zero, 0, static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float), s);
  }
}

void launch_m5_moe_fitq_quant_act(const float* x, FitqAct128* dst, int n_rows, int K, cudaStream_t s) {
  vx::mistral5::fitq::launch_m5_fitq_quant_act128(x, dst, n_rows, K, s);
}

void launch_m5_moe_fitq_relu2_quant_act(const float* h, FitqAct128* dst, int n_cells, int K,
                                        float clamp_c, cudaStream_t s, const int* d_counts) {
  vx::mistral5::fitq::launch_m5_fitq_relu2_quant_act128(h, dst, n_cells, K, clamp_c, s, d_counts);
}

void launch_m5_moe_fitq_rot_f32(const float* x, float* dst_rot, int n_rows, int K,
                                bool apply_relu2, float clamp_c, cudaStream_t s,
                                const int* d_counts) {
  vx::mistral5::fitq::launch_m5_fitq_rot_f32(x, dst_rot, n_rows, K, apply_relu2, clamp_c, s, d_counts);
}

void launch_m5_moe_fitq_up(int ftype, int ng_max, int K, int M, bool exact_mode,
                           const uint64_t* ptr_up, const int* starts, const int* cell_row,
                           const void* act_in, float* h_out, cudaStream_t s,
                           const int* d_counts, bool decode_fast) {
  if (exact_mode) {
    vx::mistral5::fitq::launch_m5_fitq_exact<false, false>(
        ftype, ng_max, K, M, s, ptr_up, starts, cell_row, nullptr,
        static_cast<const float*>(act_in), h_out, d_counts);
  } else {
    vx::mistral5::fitq::launch_m5_fitq_fast<false, false>(
        ftype, ng_max, K, M, s, ptr_up, starts, cell_row, nullptr,
        static_cast<const FitqAct128*>(act_in), h_out, d_counts, decode_fast);
  }
}

void launch_m5_moe_fitq_down(int ftype, int ng_max, int K, int M, bool exact_mode, bool atomic_out,
                             const uint64_t* ptr_down, const int* starts,
                             const int* cell_row, const float* cell_w,
                             const void* act_in, float* z_out, cudaStream_t s,
                             const int* d_counts, bool decode_fast) {
  if (exact_mode) {
    if (atomic_out) {
      vx::mistral5::fitq::launch_m5_fitq_exact<true, true>(
          ftype, ng_max, K, M, s, ptr_down, starts, cell_row, cell_w,
          static_cast<const float*>(act_in), z_out, d_counts);
    } else {
      vx::mistral5::fitq::launch_m5_fitq_exact<true, false>(
          ftype, ng_max, K, M, s, ptr_down, starts, cell_row, cell_w,
          static_cast<const float*>(act_in), z_out, d_counts);
    }
  } else {
    if (atomic_out) {
      vx::mistral5::fitq::launch_m5_fitq_fast<true, true>(
          ftype, ng_max, K, M, s, ptr_down, starts, cell_row, cell_w,
          static_cast<const FitqAct128*>(act_in), z_out, d_counts, decode_fast);
    } else {
      vx::mistral5::fitq::launch_m5_fitq_fast<true, false>(
          ftype, ng_max, K, M, s, ptr_down, starts, cell_row, cell_w,
          static_cast<const FitqAct128*>(act_in), z_out, d_counts, decode_fast);
    }
  }
}

void launch_m5_moe_q8_quant_act(const float* x, void* dst_q8, int n_rows_max, int K,
                                bool apply_relu2, float clamp_c, cudaStream_t s,
                                const int* d_counts) {
  if (n_rows_max <= 0 || K <= 0 || !dst_q8) return;
  const int total_blks = n_rows_max * (K >> 5);
  m5_launch_pdl(m5_quant_x_q8_counted_kernel, dim3(static_cast<unsigned>((total_blks + 3) >> 2)), dim3(128u), 0u, s,
                m5_hopper_pdl_for_r(n_rows_max >= 64 ? 8 : 1), x, n_rows_max, K, apply_relu2, clamp_c, d_counts, static_cast<M5Q8Act32*>(dst_q8));
}

// VX_M5_MOE_GRP=4 keeps the 4-cell routed-expert kernels everywhere.
static bool m5_moe_grp16_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VX_M5_MOE_GRP");
    return !(e && *e == '4' && e[1] == '\0');
  }();
  return on;
}

// VX_M5_MOE_TC=0 keeps the dp4a routed-expert kernels; unset, empty or 1 allows the tensor-core kernel.
bool m5_moe_tc_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VX_M5_MOE_TC");
    if (!e || !*e || std::strcmp(e, "1") == 0) return true;
    if (std::strcmp(e, "0") != 0) fail("mistral5: VX_M5_MOE_TC='{}' (expected 0 or 1)", e);
    return false;
  }();
  return on;
}

// Verify both the live device CC and the compiled binary/PTX of c7_moe_tc_kernel support sm_75+ INT8 MMA.
template <bool IsDown>
static bool m5_moe_tc_hw_ok() {
  static std::atomic<int> s_tc_ok[64]{};
  return m5_kernel_sm75_ok(c7_moe_tc_kernel<IsDown>, s_tc_ok);
}

// Layout limits of c7_moe_tc_kernel. Its grid is sized from n_cells_hint, which must be the exact cell count of the batch.
template <bool IsDown, bool AtomicOut>
static bool m5_moe_tc_ok(int ng_max, int K, int M, const int* d_counts, const int* exp_ff_opt, int h_stride,
                         int n_cells_hint, bool ptrs_aligned4) {
  return (!IsDown || AtomicOut) && ptrs_aligned4 && d_counts == nullptr && exp_ff_opt == nullptr &&
         (h_stride == 0 || h_stride == (IsDown ? K : M)) && M % 64 == 0 && K % 128 == 0 &&
         n_cells_hint >= 16 * ng_max && m5_moe_grp16_enabled() && m5_moe_tc_enabled() &&
         m5_moe_tc_hw_ok<IsDown>();
}

template <bool IsDown, bool AtomicOut>
static void dispatch_m5_std_moe(uint32_t w_type, int ng_max, int K, int M, bool exact_mode,
                                const uint64_t* ptrs, const int* starts,
                                const int* cell_row, const float* cell_w,
                                const float* x_f32, const void* x_q8, float* out, cudaStream_t s,
                                const int* d_counts,
                                const int* exp_ff_opt, int h_stride, int R_hint, int n_cells_hint, bool ptrs_aligned4) {
  if (ng_max <= 0 || K <= 0 || M <= 0) return;
  const dim3 grid(static_cast<unsigned>((M + 7) >> 3), static_cast<unsigned>(ng_max));
  const M5Q8Act32* q8p = static_cast<const M5Q8Act32*>(x_q8);
  // At 16+ cells per expert on average, decode each weight block once per 16 cells instead of once per 4.
  const bool grp16 = n_cells_hint >= 16 * ng_max && m5_moe_grp16_enabled();
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    if (!exact_mode && q8p != nullptr) {
      if (grp16) {
        m5_std_moe_kernel<8, IsDown, AtomicOut, true, 16><<<grid, 256, 0, s>>>(
            ptrs, starts, cell_row, cell_w, x_f32, q8p, out, ng_max, K, M, d_counts, exp_ff_opt, h_stride);
      } else {
        m5_std_moe_kernel<8, IsDown, AtomicOut, true><<<grid, 256, 0, s>>>(
            ptrs, starts, cell_row, cell_w, x_f32, q8p, out, ng_max, K, M, d_counts, exp_ff_opt, h_stride);
      }
    } else {
      m5_std_moe_kernel<8, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts, exp_ff_opt, h_stride);
    }
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::MXFP4)) {
    if (!exact_mode && q8p != nullptr) {
      if (m5_moe_tc_ok<IsDown, AtomicOut>(ng_max, K, M, d_counts, exp_ff_opt, h_stride, n_cells_hint, ptrs_aligned4)) {
        static const bool logged = []() {
          std::fprintf(stderr, "mistral5: MoE %s on tensor cores\n", IsDown ? "down" : "up");
          return true;
        }();
        (void)logged;
        const dim3 tc_grid(static_cast<unsigned>(M / 64), static_cast<unsigned>(n_cells_hint / 32 + ng_max));
        c7_moe_tc_kernel<IsDown><<<tc_grid, 128, 0, s>>>(ptrs, starts, cell_row, cell_w, q8p, out, ng_max, K, M);
      } else if (m5_hopper_moe_batch_enabled() && (K & 31) == 0 &&
                 (h_stride == 0 || (h_stride & 31) == 0) && R_hint <= 32) {
        const bool pdl = m5_hopper_pdl_for_r(R_hint);
        if constexpr (!IsDown) {
          const int out_stride = (h_stride > 0) ? h_stride : M;
          const dim3 up_grid(static_cast<unsigned>((M + 31) >> 5), static_cast<unsigned>(ng_max));
          m5_launch_pdl(k_hopper_m5_mxfp4_moe_up_batch_sm90, up_grid, dim3(256u), 0u, s, pdl,
                        ptrs, starts, cell_row, q8p, out, out_stride, ng_max, K, M, d_counts, exp_ff_opt);
        } else {
          const int x_stride_k = (h_stride > 0) ? h_stride : K;
          const dim3 dn_grid(static_cast<unsigned>((M + 7) >> 3), static_cast<unsigned>(ng_max));
          m5_launch_pdl(k_hopper_m5_mxfp4_moe_down_batch_sm90<AtomicOut>, dn_grid, dim3(256u), 0u, s, pdl,
                        ptrs, starts, cell_row, cell_w, q8p, x_stride_k, out, ng_max, K, M, d_counts, exp_ff_opt);
        }
      } else if (grp16) {
        m5_std_moe_kernel<39, IsDown, AtomicOut, true, 16><<<grid, 256, 0, s>>>(
            ptrs, starts, cell_row, cell_w, x_f32, q8p, out, ng_max, K, M, d_counts, exp_ff_opt, h_stride);
      } else {
        m5_std_moe_kernel<39, IsDown, AtomicOut, true><<<grid, 256, 0, s>>>(
            ptrs, starts, cell_row, cell_w, x_f32, q8p, out, ng_max, K, M, d_counts, exp_ff_opt, h_stride);
      }
    } else {
      m5_std_moe_kernel<39, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts, exp_ff_opt, h_stride);
    }
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    m5_std_moe_kernel<30, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
        ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts, exp_ff_opt, h_stride);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    m5_std_moe_kernel<1, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
        ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts, exp_ff_opt, h_stride);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    m5_std_moe_kernel<0, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
        ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts, exp_ff_opt, h_stride);
    return;
  }
  if (exp_ff_opt != nullptr) {
    fail("mistral5: ragged ffn_exp_ff MoE {} unsupported for GGML weight type {}",
         IsDown ? "Down" : "Up", ggml_type_name(w_type));
  }
  const size_t rb = m5_row_bytes_for_type(w_type, K);
  if constexpr (!IsDown) {
    M5_DISPATCH_GGML_EXTRA(w_type, call_m5_std_moe_ggml_up,
                           ng_max, K, M, rb, ptrs, starts, cell_row, x_f32, out, d_counts, s);
  } else if constexpr (AtomicOut) {
    M5_DISPATCH_GGML_EXTRA(w_type, call_m5_std_moe_ggml_down_atomic,
                           ng_max, K, M, rb, ptrs, starts, cell_row, cell_w, x_f32, out, d_counts, s);
  } else {
    M5_DISPATCH_GGML_EXTRA(w_type, call_m5_std_moe_ggml_down_cells,
                           ng_max, K, M, rb, ptrs, starts, cell_row, cell_w, x_f32, out, d_counts, s);
  }
}

void launch_m5_moe_std_up(uint32_t w_type, int ng_max, int K, int M, bool exact_mode,
                          const uint64_t* ptr_up, const int* starts, const int* cell_row,
                          const float* x_f32, const void* x_q8, float* h_out, cudaStream_t s,
                          const int* d_counts,
                          const int* exp_ff_opt, int h_stride, int R_hint, int n_cells_hint,
                          bool ptrs_aligned4) {
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_m5_try_moe_up(w_type, ng_max, K, M, exact_mode,
                                            ptr_up, starts, cell_row, exp_ff_opt,
                                            x_f32, h_out, h_stride > 0 ? h_stride : M,
                                            s, d_counts, R_hint, n_cells_hint)) {
    return;
  }
#endif
  // NOTE: Hopper E4M3 QGMMA MXFP4 Up/Down are dispatched directly in mistral5_engine.cu
  // (gated by m5_moe_tc_enabled()) before Q8 activation quantization.
  dispatch_m5_std_moe<false, false>(w_type, ng_max, K, M, exact_mode, ptr_up, starts, cell_row, nullptr,
                                    x_f32, x_q8, h_out, s, d_counts, exp_ff_opt, h_stride, R_hint, n_cells_hint, ptrs_aligned4);
}

void launch_m5_moe_std_down(uint32_t w_type, int ng_max, int K, int M, bool exact_mode, bool atomic_out,
                            const uint64_t* ptr_down, const int* starts,
                            const int* cell_row, const float* cell_w,
                            const float* h_f32, const void* h_q8, float* z_out, cudaStream_t s,
                            const int* d_counts,
                            const int* exp_ff_opt, int h_stride, int R_hint, int n_cells_hint,
                            bool ptrs_aligned4) {
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_m5_try_moe_down(w_type, ng_max, K, M, exact_mode, atomic_out,
                                              ptr_down, starts, cell_row, cell_w, exp_ff_opt,
                                              h_f32, h_stride > 0 ? h_stride : K, z_out,
                                              s, d_counts, R_hint, n_cells_hint)) {
    return;
  }
#endif
  // NOTE: Hopper fused-ReLU^2 MXFP4 Down is dispatched directly in mistral5_engine.cu before Q8 quant.
  // Never bypass ReLU^2 here when h_q8 != nullptr (h_f32 is un-activated in that branch!).
  if (atomic_out) {
    dispatch_m5_std_moe<true, true>(w_type, ng_max, K, M, exact_mode, ptr_down, starts, cell_row, cell_w,
                                    h_f32, h_q8, z_out, s, d_counts, exp_ff_opt, h_stride, R_hint, n_cells_hint, ptrs_aligned4);
  } else {
    dispatch_m5_std_moe<true, false>(w_type, ng_max, K, M, exact_mode, ptr_down, starts, cell_row, cell_w,
                                     h_f32, h_q8, z_out, s, d_counts, exp_ff_opt, h_stride, R_hint, n_cells_hint, ptrs_aligned4);
  }
}

void launch_m5_moe_reduce_cells(const float* cell_out, const int* cell_row, int n_cells,
                                int R, int D_lat, float* z_out, cudaStream_t s,
                                const int* d_counts, const int* cell_order,
                                const float* host_cell_out, int host_cell_base) {
  if ((d_counts == nullptr && n_cells <= 0) || R <= 0) return;
  const dim3 grid(static_cast<unsigned>((D_lat + 255) >> 8), static_cast<unsigned>(R));
  m5_moe_reduce_cells_kernel<<<grid, 256, 0, s>>>(
      cell_out, cell_row, n_cells, d_counts, cell_order, R, D_lat, z_out, host_cell_out, host_cell_base);
}

void launch_m5_bump_epoch(uint32_t* d_epoch, cudaStream_t s) {
  m5_bump_epoch_kernel<<<1, 32, 0, s>>>(d_epoch);
}

void launch_m5_bump_ll8_epoch(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                              uint32_t* d_epoch, size_t ll8_stride, cudaStream_t s) {
  m5_bump_ll8_epoch_kernel<<<1, 256, 0, s>>>(peers, rank, world, is_host_ring, d_epoch, ll8_stride);
}

template <bool HALF2, bool FUSED_WR>
static void dispatch_m5_ll8(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                            const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                            const float* src_buf, float* dst_buf, float* streams,
                            float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
                            int R, int D, int64_t n, cudaStream_t s, bool use_fp8 = false) {
  if constexpr (HALF2) {
    if (is_host_ring && (n & 7) == 0 && (!FUSED_WR || (D & 7) == 0) &&
        ll8_stride >= 64 && (ll8_stride & 7) == 0 && n <= static_cast<int64_t>(ll8_stride) &&
        ((reinterpret_cast<uintptr_t>(src_buf) & 15u) == 0u) &&
        (FUSED_WR ? ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u)
                  : ((reinterpret_cast<uintptr_t>(dst_buf) & 15u) == 0u))) {
      const int g_ll128 = static_cast<int>((n + 511) >> 9);
      if (use_fp8) {
        m5_ll128_host_ar_fp8_kernel<FUSED_WR><<<g_ll128, 64, 0, s>>>(
            peers.ptr[0], rank, world, d_epoch, sync_id, ll8_stride,
            src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
      } else {
        m5_ll128_host_ar_f16_kernel<FUSED_WR><<<g_ll128, 64, 0, s>>>(
            peers.ptr[0], rank, world, d_epoch, sync_id, ll8_stride,
            src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
      }
      return;
    }
  }
  (void)use_fp8;
  const int64_t n_pkts = HALF2 ? (n >> 1) : n;
  const int g = static_cast<int>((n_pkts + 255) >> 8);
  if (world == 4) {
    if (is_host_ring) {
      m5_ll8_ar_fixed_kernel<4, true, HALF2, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], peers.ptr[2], peers.ptr[3], rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    } else {
      m5_ll8_ar_fixed_kernel<4, false, HALF2, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], peers.ptr[2], peers.ptr[3], rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    }
    return;
  }
  if (world == 2) {
    if (is_host_ring) {
      m5_ll8_ar_fixed_kernel<2, true, HALF2, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], nullptr, nullptr, rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    } else {
      m5_ll8_ar_fixed_kernel<2, false, HALF2, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], nullptr, nullptr, rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    }
    return;
  }
  m5_ll8_ar_generic_kernel<HALF2, FUSED_WR><<<g, 256, 0, s>>>(
      peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
      src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
}

void launch_m5_ll8_allreduce(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                             const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                             float* ar_buf, int64_t n, cudaStream_t s, bool use_f16, bool use_fp8) {
  if (n <= 0 || world <= 1) return;
  if (use_f16 && ((n & 1) == 0)) {
    dispatch_m5_ll8<true, false>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                                 ar_buf, ar_buf, nullptr, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0, n, s, use_fp8);
  } else {
    dispatch_m5_ll8<false, false>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                                  ar_buf, ar_buf, nullptr, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0, n, s, false);
  }
}

void launch_m5_ll8_allreduce_wide_res_write(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                            const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                            const float* ar_buf, float* streams,
                                            float ret0, float ret1, float ret2,
                                            float wr0, float wr1, float wr2,
                                            int R, int D, cudaStream_t s, bool use_f16, bool use_fp8) {
  const int64_t total = static_cast<int64_t>(R) * D;
  if (total <= 0) return;
  if (use_f16 && ((D & 1) == 0)) {
    dispatch_m5_ll8<true, true>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                                ar_buf, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, total, s, use_fp8);
  } else {
    dispatch_m5_ll8<false, true>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                                 ar_buf, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, total, s, false);
  }
}

template <int W_T, bool LL16_T>
static void dispatch_m5_ll16_wr(
    Ll8Peers8 peers, int rank, int world,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int C,
    const float* ar_buf, float* streams,
    float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* nwa, float* out_a,
    float r0b, float r1b, float r2b, const float* nwb, float* out_b,
    float eps, int R, int D, bool dual, size_t smem, dim3 grid, cudaStream_t s) {
  if (dual) {
    m5_ll16_bf16_ar_wide_res_rmsnorm_kernel<W_T, LL16_T, true><<<grid, 128, smem, s>>>(
        peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
        ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
        r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D);
  } else {
    m5_ll16_bf16_ar_wide_res_rmsnorm_kernel<W_T, LL16_T, false><<<grid, 128, smem, s>>>(
        peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
        ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
        r0a, r1a, r2a, nwa, out_a, 0.0f, 0.0f, 0.0f, nullptr, nullptr, eps, R, D);
  }
}

void launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int ctas_per_row,
    const float* ar_buf, float* streams,
    float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* nwa, float* out_a,
    float r0b, float r1b, float r2b, const float* nwb, float* out_b,
    float eps, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0 || world <= 1) return;
  const int C = std::max(1, ctas_per_row);
  const bool dual = (nwb != nullptr && out_b != nullptr);
  const int elems_cta = D / C;
  const size_t smem = static_cast<size_t>(dual ? 2 : 1) * static_cast<size_t>(elems_cta) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(R));
  if (use_ll16) {
    if (world == 4) {
      dispatch_m5_ll16_wr<4, true>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                   ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                   r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    } else if (world == 2) {
      dispatch_m5_ll16_wr<2, true>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                   ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                   r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    } else {
      dispatch_m5_ll16_wr<0, true>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                   ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                   r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    }
  } else {
    if (world == 4) {
      dispatch_m5_ll16_wr<4, false>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                    ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                    r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    } else if (world == 2) {
      dispatch_m5_ll16_wr<2, false>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                    ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                    r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    } else {
      dispatch_m5_ll16_wr<0, false>(peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
                                    ar_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2,
                                    r0a, r1a, r2a, nwa, out_a, r0b, r1b, r2b, nwb, out_b, eps, R, D, dual, smem, grid, s);
    }
  }
}

void launch_m5_ll16_bf16_ar_moe_routed_norm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    int u_ctas_per_row,
    float* ar_buf, const float* routed_norm_w, float eps, float* z_norm_out,
    int R, int D_lat, int D, cudaStream_t s) {
  if (R <= 0 || D_lat <= 0 || D <= 0 || world <= 1) return;
  const int C_u = std::max(1, u_ctas_per_row);
  const size_t smem = static_cast<size_t>(std::max(D_lat, D / C_u)) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(1 + C_u), static_cast<unsigned>(R));
  if (use_ll16) {
    if (world == 4) {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<4, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<2, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    } else {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<0, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    }
  } else {
    if (world == 4) {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<4, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<2, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    } else {
      m5_ll16_bf16_ar_moe_routed_norm_kernel<0, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, C_u, ar_buf, routed_norm_w, eps, z_norm_out, R, D_lat, D);
    }
  }
}

void launch_m5_ll16_bf16_ar_add2_rmsnorm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int ctas_per_row,
    const float* ar_buf, const float* mtp_x, float* mtp_res,
    const float* ffn_norm_w, float* x_ffn_out,
    const float* sc_norm_w, float* x_sc_out,
    float eps, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0 || world <= 1) return;
  const int C = std::max(1, ctas_per_row);
  const size_t smem = 2ULL * static_cast<size_t>(D / C) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(R));
  if (use_ll16) {
    if (world == 4) {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<4, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<2, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    } else {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<0, true><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    }
  } else {
    if (world == 4) {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<4, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    } else if (world == 2) {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<2, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    } else {
      m5_ll16_bf16_ar_add2_rmsnorm_kernel<0, false><<<grid, 128, smem, s>>>(
          peers, rank, world, d_epoch, sync_id, ll8_stride, d_row_bars, C,
          ar_buf, mtp_x, mtp_res, ffn_norm_w, x_ffn_out, sc_norm_w, x_sc_out, eps, R, D);
    }
  }
}

void launch_m5_gather_rows(const float* pool, const int32_t* slot_ids, float* dst, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0) return;
  const dim3 grid(static_cast<unsigned>((D + 255) >> 8), static_cast<unsigned>(R));
  m5_gather_rows_kernel<<<grid, 256, 0, s>>>(pool, slot_ids, dst, R, D);
}

void launch_m5_scatter_rows(const float* src, const int32_t* slot_ids, float* pool, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0) return;
  const dim3 grid(static_cast<unsigned>((D + 255) >> 8), static_cast<unsigned>(R));
  m5_scatter_rows_kernel<<<grid, 256, 0, s>>>(src, slot_ids, pool, R, D);
}

void launch_m5_f32_to_f16(const float* src, __half* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_f32_to_f16_kernel<<<g, 256, 0, s>>>(src, dst, n);
}

void launch_m5_p2p_allreduce_f16(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t nv = ((world == 2 || world == 4) && (n & 7) == 0) ? (n >> 3) : ((n + 3) >> 2);
  const int g = static_cast<int>(std::min<int64_t>((nv + 255) >> 8, 65535));
  m5_p2p_allreduce_f16_kernel<<<g, 256, 0, s>>>(peers, rank, world, dst, n);
}

void launch_m5_p2p_allreduce_f16_root(PeerPtrs8 peers, int world, float* dst_f32, __half* bcast_f16,
                                      int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_p2p_allreduce_f16_root_kernel<<<g, 256, 0, s>>>(peers, world, dst_f32, bcast_f16, n);
}

void launch_m5_p2p_allreduce_f32(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_p2p_allreduce_f32_kernel<<<g, 256, 0, s>>>(peers, rank, world, dst, n);
}

void launch_m5_apply_logit_penalties(float* logits, int R, int V_local, int v0,
                                     const M5PenaltyDesc* pen_descs, cudaStream_t s) {
  if (R <= 0 || V_local <= 0 || !pen_descs) return;
  m5_apply_logit_penalties_kernel<<<R, 64, 0, s>>>(logits, R, V_local, v0, pen_descs);
}

void launch_m5_argmax(const float* logits, int R, int V_local, int v0,
                      float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                      const uint32_t* mask_words, int mask_stride_words,
                      float* sum_exp_out) {
  if (R <= 0 || V_local <= 0) return;
  const uint32_t* mw = (mask_words != nullptr && mask_stride_words > 0) ? mask_words : nullptr;
  m5_argmax_kernel<<<R, 256, 0, s>>>(logits, R, V_local, v0, mw, mask_stride_words, max_val_out, argmax_out, sum_exp_out);
}

void launch_m5_temp_verify_stats(const float* logits, int R, int V_local, int v0, float inv_t,
                                 const int32_t* d_probe_tok,
                                 double* max_out, double* sum_exp_out, float* probe_val_out,
                                 cudaStream_t s) {
  if (R <= 0 || V_local <= 0) return;
  m5_temp_verify_stats_kernel<<<R, 256, 0, s>>>(
      logits, R, V_local, v0, inv_t, d_probe_tok, max_out, sum_exp_out, probe_val_out);
}

void launch_m5_logits_topk(const float* logits, int R, int V_local, int v0, int K_req,
                           const uint32_t* mask_words, int mask_stride_words,
                           float* topk_vals_out, int32_t* topk_ids_out, int32_t* topk_cnt_out,
                           cudaStream_t s, const int32_t* id_map) {
  if (R <= 0 || K_req <= 0) return;
  if (V_local <= 0) {
    VX_CK(cudaMemsetAsync(topk_cnt_out, 0, static_cast<size_t>(R) * sizeof(int32_t), s));
    return;
  }
  if (K_req > 128) fail("mistral5: launch_m5_logits_topk K_req={} exceeds max 128", K_req);
  const uint32_t* mw = (mask_words != nullptr && mask_stride_words > 0) ? mask_words : nullptr;
  m5_logits_topk_kernel<<<R, 256, 0, s>>>(
      logits, R, V_local, v0, K_req, mw, mask_stride_words, id_map, topk_vals_out, topk_ids_out, topk_cnt_out);
}

void launch_m5_stream_trace(const float* streams, int D, float* out7, cudaStream_t s) {
  m5_stream_trace_kernel<<<1, 256, 0, s>>>(streams, D, out7);
}

namespace {

__device__ __forceinline__ float m5_ue8m0_full_tr(uint8_t e) {
  return (e == 0u || e == 0xFFu) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float m5_e2m1_nib_to_f32_tr(uint32_t nib) {
  const uint32_t mag2 = __byte_perm(0x03020100u, 0x0C080604u, nib & 7u) & 0xFFu;
  const float v = static_cast<float>(mag2) * 0.5f;
  return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ void m5_ue8m0_scale_from_amax6(float amax, uint8_t& sb_out, float& inv_out) {
  if (amax > 0.0f && isfinite(amax)) {
    const float ratio = amax * (1.0f / 6.0f);
    const uint32_t bits = __float_as_uint(ratio);
    int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    e = max(-126, min(126, e));
    sb_out = static_cast<uint8_t>(e + 127);
    inv_out = __uint_as_float(static_cast<uint32_t>(254 - static_cast<int>(sb_out)) << 23);
  } else {
    sb_out = 0u;
    inv_out = 0.0f;
  }
}

__global__ void __launch_bounds__(128)
k_m5_mxfp4_transpose_nm_portable(const uint8_t* __restrict__ src, int rows, int cols,
                                 uint8_t* __restrict__ dst, float* __restrict__ out_col_ss) {
  const int nb_c = cols >> 5;
  const int nb_r = rows >> 5;
  const int64_t total_tiles = static_cast<int64_t>(nb_r) * nb_c;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (tile >= total_tiles) return;

  const int r_blk = static_cast<int>(tile / nb_c);
  const int c_blk = static_cast<int>(tile - static_cast<int64_t>(r_blk) * nb_c);

  __shared__ float sm[4][32][33];
  __shared__ uint8_t sm_out[4][32][20];

  const int64_t src_row_stride = static_cast<int64_t>(nb_c) * 17;
  const uint8_t* src_tile_base = src + (static_cast<int64_t>(r_blk) * 32 * nb_c + c_blk) * 17;
#pragma unroll 4
  for (int rr = 0; rr < 32; ++rr) {
    const uint8_t* bp = src_tile_base + static_cast<int64_t>(rr) * src_row_stride;
    const uint32_t b = (lane < 17) ? static_cast<uint32_t>(__ldg(bp + lane)) : 0u;
    const uint32_t e = __shfl_sync(0xFFFFFFFFu, b, 0);
    const uint32_t q = __shfl_sync(0xFFFFFFFFu, b, 1 + (lane & 15));
    if (lane < 16) {
      const float sc = m5_ue8m0_full_tr(static_cast<uint8_t>(e));
      sm[warp][rr][lane]      = m5_e2m1_nib_to_f32_tr(q & 0x0Fu) * sc;
      sm[warp][rr][lane + 16] = m5_e2m1_nib_to_f32_tr(q >> 4) * sc;
    }
  }
  __syncwarp();

  float amax = 0.0f;
  float ss = 0.0f;
#pragma unroll 8
  for (int k = 0; k < 32; ++k) {
    const float v = sm[warp][k][lane];
    const float av = fabsf(v);
    if (av > amax) amax = av;
    if (out_col_ss) ss = fmaf(v, v, ss);
  }
  if (out_col_ss) {
    atomicAdd(out_col_ss + (c_blk * 32 + lane), ss);
  }

  uint8_t e = 0u;
  float inv_sc = 0.0f;
  m5_ue8m0_scale_from_amax6(amax, e, inv_sc);
  sm_out[warp][lane][0] = e;
  if (e == 0u) {
#pragma unroll
    for (int j = 0; j < 16; ++j) sm_out[warp][lane][1 + j] = 0u;
  } else {
#pragma unroll 8
    for (int j = 0; j < 16; ++j) {
      sm_out[warp][lane][1 + j] =
          vx::gpu::cvt_f32x2_to_e2m1x2_u8(sm[warp][j][lane] * inv_sc, sm[warp][j + 16][lane] * inv_sc);
    }
  }
  __syncwarp();

  const int64_t dst_row_stride = static_cast<int64_t>(nb_r) * 17;
  uint8_t* dst_tile_base = dst + (static_cast<int64_t>(c_blk) * 32 * nb_r + r_blk) * 17;
#pragma unroll 4
  for (int cc = 0; cc < 32; ++cc) {
    if (lane < 17) {
      dst_tile_base[static_cast<int64_t>(cc) * dst_row_stride + lane] = sm_out[warp][cc][lane];
    }
  }
}

__device__ __forceinline__ void m5_transpose_nm_vec68_cta(
    const uint8_t* __restrict__ src, int rows, int cols,
    uint8_t* __restrict__ dst, float* __restrict__ out_col_ss, int bid) {
  const int nb_c = cols >> 5;
  const int nb_r = rows >> 5;
  const int ncb4 = nb_c >> 2;
  const int nrb4 = nb_r >> 2;
  const int cb4 = bid % ncb4;
  const int rb4 = bid / ncb4;
  if (rb4 >= nrb4) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 27.8 KiB total SMEM -> 8 CTAs/SM on Hopper (228 KiB SMEM).
  // Coalesced 68B (17x uint32) input load ONCE per warp for all 4 c_blks -> 4x fewer GMEM txns & 100% coalesced!
  __shared__ alignas(4) uint32_t sm_in[4][32][17];
  __shared__ float sm[4][32][33];
  __shared__ alignas(4) uint8_t sm_out[32][68];

  const int64_t src_row_stride = static_cast<int64_t>(nb_c) * 17;
  const int64_t dst_row_stride = static_cast<int64_t>(nb_r) * 17;
  const int r_blk = rb4 * 4 + warp;

  // Step 1: Each warp loads its 32 rows x 68B (4 c_blks) in coalesced uint32 transactions once!
  const uint8_t* src_w_base = src + (static_cast<int64_t>(r_blk) * 32 * nb_c + cb4 * 4) * 17;
#pragma unroll 4
  for (int rr = 0; rr < 32; ++rr) {
    if (lane < 17) {
      const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src_w_base + static_cast<int64_t>(rr) * src_row_stride);
      sm_in[warp][rr][lane] = __ldg(s32 + lane);
    }
  }
  __syncwarp();

  const int r_half = lane >> 4;
  const int j_nib = lane & 15;

  for (int ci = 0; ci < 4; ++ci) {
    const int c_blk = cb4 * 4 + ci;
    // Step 2: All 32 lanes unpack 2 rows/iter from L1-speed SMEM (100% lane util, zero shuffles, zero GMEM!).
#pragma unroll 4
    for (int r2 = 0; r2 < 32; r2 += 2) {
      const int rr = r2 + r_half;
      const uint8_t* bp = reinterpret_cast<const uint8_t*>(sm_in[warp][rr]) + ci * 17;
      const float sc = m5_ue8m0_full_tr(bp[0]);
      const uint8_t q = bp[1 + j_nib];
      sm[warp][rr][j_nib]      = m5_e2m1_nib_to_f32_tr(q & 0x0Fu) * sc;
      sm[warp][rr][j_nib + 16] = m5_e2m1_nib_to_f32_tr(q >> 4) * sc;
    }
    __syncwarp();

    float amax = 0.0f;
    float ss = 0.0f;
#pragma unroll 8
    for (int k = 0; k < 32; ++k) {
      const float v = sm[warp][k][lane];
      const float av = fabsf(v);
      if (av > amax) amax = av;
      if (out_col_ss) ss = fmaf(v, v, ss);
    }
    if (out_col_ss) {
      atomicAdd(out_col_ss + (c_blk * 32 + lane), ss);
    }

    uint8_t e = 0u;
    float inv_sc = 0.0f;
    m5_ue8m0_scale_from_amax6(amax, e, inv_sc);
    uint8_t* dst_s = sm_out[lane] + warp * 17;
    dst_s[0] = e;
    if (e == 0u) {
#pragma unroll
      for (int j = 0; j < 16; ++j) dst_s[1 + j] = 0u;
    } else {
#pragma unroll 8
      for (int j = 0; j < 16; ++j) {
        dst_s[1 + j] =
            vx::gpu::cvt_f32x2_to_e2m1x2_u8(sm[warp][j][lane] * inv_sc, sm[warp][j + 16][lane] * inv_sc);
      }
    }
    __syncthreads();

    uint8_t* dst_base = dst + (static_cast<int64_t>(c_blk) * 32 * nb_r + rb4 * 4) * 17;
    for (int idx = tid; idx < 32 * 17; idx += 128) {
      const int cc = idx / 17;
      const int w = idx - cc * 17;
      reinterpret_cast<uint32_t*>(dst_base + static_cast<int64_t>(cc) * dst_row_stride)[w] =
          reinterpret_cast<const uint32_t*>(sm_out[cc])[w];
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(128)
k_m5_mxfp4_transpose_nm_vec68_portable(const uint8_t* __restrict__ src, int rows, int cols,
                                       uint8_t* __restrict__ dst, float* __restrict__ out_col_ss) {
  m5_transpose_nm_vec68_cta(src, rows, cols, dst, out_col_ss, static_cast<int>(blockIdx.x));
}

struct M5NmTrBatch {
  static constexpr int kMax = 16;
  const uint8_t* src[kMax];
  uint8_t* dst[kMax];
  int rows[kMax];
  int tile_end[kMax];
  int cols;
  int n;
};

__global__ void __launch_bounds__(128)
k_m5_mxfp4_transpose_nm_vec68_batch(M5NmTrBatch batch) {
  const int gbid = static_cast<int>(blockIdx.x);
  int ei = 0;
  while (ei < batch.n && gbid >= batch.tile_end[ei]) ++ei;
  if (ei >= batch.n) return;
  const int prev = (ei > 0) ? batch.tile_end[ei - 1] : 0;
  m5_transpose_nm_vec68_cta(batch.src[ei], batch.rows[ei], batch.cols, batch.dst[ei], nullptr, gbid - prev);
}

}  // namespace

void launch_m5_mxfp4_transpose_nm(const uint8_t* d_src, int rows, int cols, uint8_t* d_dst,
                                  float* d_out_col_ss, cudaStream_t s) {
  if (!d_src || !d_dst || rows <= 0 || cols <= 0 || (rows & 31) != 0 || (cols & 31) != 0) return;
  if ((rows & 127) == 0 && (cols & 127) == 0 &&
      ((reinterpret_cast<uintptr_t>(d_src) & 3u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(d_dst) & 3u) == 0u)) {
    const unsigned grid = static_cast<unsigned>((rows >> 7) * (cols >> 7));
    k_m5_mxfp4_transpose_nm_vec68_portable<<<grid, 128, 0, s>>>(d_src, rows, cols, d_dst, d_out_col_ss);
    return;
  }
  const int64_t total_tiles = static_cast<int64_t>(rows >> 5) * (cols >> 5);
  const unsigned grid = static_cast<unsigned>((total_tiles + 3) / 4);
  k_m5_mxfp4_transpose_nm_portable<<<grid, 128, 0, s>>>(d_src, rows, cols, d_dst, d_out_col_ss);
}

void launch_m5_mxfp4_transpose_nm_batch(const uint8_t* const* d_srcs, uint8_t* const* d_dsts,
                                        const int* rows_arr, int cols, int count, cudaStream_t s) {
  if (!d_srcs || !d_dsts || !rows_arr || count <= 0 || cols <= 0 || (cols & 31) != 0) return;
  const bool cols_v68 = ((cols & 127) == 0);
  M5NmTrBatch batch{};
  batch.cols = cols;
  batch.n = 0;
  int tot_tiles = 0;
  auto flush = [&]() {
    if (batch.n <= 0) return;
    if (batch.n == 1) {
      const unsigned grid = static_cast<unsigned>(batch.tile_end[0]);
      k_m5_mxfp4_transpose_nm_vec68_portable<<<grid, 128, 0, s>>>(
          batch.src[0], batch.rows[0], batch.cols, batch.dst[0], nullptr);
    } else {
      k_m5_mxfp4_transpose_nm_vec68_batch<<<static_cast<unsigned>(tot_tiles), 128, 0, s>>>(batch);
    }
    batch.n = 0;
    tot_tiles = 0;
  };
  for (int i = 0; i < count; ++i) {
    const uint8_t* sp = d_srcs[i];
    uint8_t* dp = d_dsts[i];
    const int r = rows_arr[i];
    if (!sp || !dp || r <= 0 || (r & 31) != 0) continue;
    if (cols_v68 && (r & 127) == 0 &&
        ((reinterpret_cast<uintptr_t>(sp) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dp) & 3u) == 0u)) {
      const int nt = (r >> 7) * (cols >> 7);
      tot_tiles += nt;
      batch.src[batch.n] = sp;
      batch.dst[batch.n] = dp;
      batch.rows[batch.n] = r;
      batch.tile_end[batch.n] = tot_tiles;
      ++batch.n;
      if (batch.n == M5NmTrBatch::kMax) flush();
    } else {
      launch_m5_mxfp4_transpose_nm(sp, r, cols, dp, nullptr, s);
    }
  }
  flush();
}

// ---- Synthetic Mistral 5 Kernel Self-Check ----
int run_synthetic_kcheck(int dev) {
  int fails = 0;
  VX_CK(cudaSetDevice(dev));
  int cc_maj = 0, cc_min = 0;
  VX_CK(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev));
  VX_CK(cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev));
  cudaStream_t s = nullptr;
  VX_CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  auto lcg = [](uint32_t& st) -> float {
    st = st * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<int32_t>(st >> 8)) * (1.0f / 8388608.0f) - 1.0f;
  };
  auto check_report = [&](const char* name, bool ok, double max_abs, double rel_l2) {
    std::printf("%s  mistral5-ampere %-38s max_abs=%.3e rel_l2=%.3e\n",
                ok ? "ok  " : "FAIL", name, max_abs, rel_l2);
    if (!ok) ++fails;
  };

  // ---- Track M Portable (sm_70+) Flash-422B Pruned & Multi-GPU Collective Verification Suite ----
  {
    // M1. Flash-422B D=5632 C=11 R=12..16 Collective Plan (2-wave NVLink budget = 264 CTAs on 132-SM H100!)
    {
      vx::multi::ExecTopologyDesc t_h100{};
      t_h100.rank = 0;
      t_h100.world = 4;
      t_h100.sm_count = 132;
      t_h100.arch_cc = 90;
      t_h100.link_kind = vx::multi::CommLinkKind::NvLinkMesh;
      const size_t stride_422 = 16ULL * (1536ULL + 5632ULL);  // 114,688 uint2s -> 28,672 uint4s upper half
      bool plan_ok = true;
      for (int Rr : {1, 4, 8, 12, 14, 16}) {
        const auto p_s = vx::mistral5::plan_m5_fused_collective(
            t_h100, vx::mistral5::M5CollectiveOp::WideResSingleNorm, Rr, 5632, 1536,
            true, false, 4, false, false, true, false, /*allow_tail_ll16=*/true, stride_422);
        const auto p_d = vx::mistral5::plan_m5_fused_collective(
            t_h100, vx::mistral5::M5CollectiveOp::WideResDualNorm, Rr, 5632, 1536,
            true, false, 4, false, false, true, false, /*allow_tail_ll16=*/true, stride_422);
        const auto p_m = vx::mistral5::plan_m5_fused_collective(
            t_h100, vx::mistral5::M5CollectiveOp::MoeRoutedNorm, Rr, 5632, 1536,
            true, false, 4, false, false, true, false, /*allow_tail_ll16=*/true, stride_422);
        const auto p_t = vx::mistral5::plan_m5_fused_collective(
            t_h100, vx::mistral5::M5CollectiveOp::MtpAdd2RmsNorm, Rr, 5632, 1536,
            true, false, 4, false, false, true, false, /*allow_tail_ll16=*/true, stride_422);
        if (!p_s.is_fused() || !p_s.use_ll16_bf16 || p_s.ctas_per_row != 11 || p_s.total_ctas != 11 * Rr || !p_s.use_row_bar)
          plan_ok = false;
        if (!p_d.is_fused() || !p_d.use_ll16_bf16 || p_d.ctas_per_row != 11 || p_d.total_ctas != 11 * Rr || !p_d.use_row_bar)
          plan_ok = false;
        if (!p_m.is_fused() || !p_m.use_ll16_bf16 || p_m.ctas_per_row != 11 || p_m.total_ctas != 12 * Rr || p_m.use_row_bar)
          plan_ok = false;
        if (!p_t.is_fused() || !p_t.use_ll16_bf16 || p_t.ctas_per_row != 11 || p_t.total_ctas != 11 * Rr || !p_t.use_row_bar)
          plan_ok = false;
      }
      // Verify ll8_stride overflow protection fails closed cleanly.
      const auto p_small = vx::mistral5::plan_m5_fused_collective(
          t_h100, vx::mistral5::M5CollectiveOp::WideResSingleNorm, 16, 5632, 1536,
          true, false, 4, false, false, true, false, /*allow_tail_ll16=*/true, /*tiny_stride=*/1024ULL);
      if (p_small.is_fused()) plan_ok = false;
      check_report("Flash-422B D=5632 C=11 R=12..16 plan", plan_ok, plan_ok ? 0.0 : 1.0, 0.0);
    }

    // M2. 255 -> 256 LL16 Wraparound Barrier (`launch_m5_bump_ll8_epoch` + upper-half zeroing)
    {
      bool wrap_ok = true;
      if (vx::mistral5::m5_ll16_epoch_needs_ring_clear(254u, 255u)) wrap_ok = false;
      if (!vx::mistral5::m5_ll16_epoch_needs_ring_clear(255u, 256u)) wrap_ok = false;
      if (!vx::mistral5::m5_ll16_epoch_needs_ring_clear(510u, 511u)) wrap_ok = false;
      if (!vx::mistral5::m5_ll16_epoch_needs_ring_clear(0x00FFFFFFu, 1u)) wrap_ok = false;
      if ((vx::mistral5::m5_ll16_seq16_from_seq32((255u << 8) | 0x3Au) >> 8) != 255u) wrap_ok = false;
      if ((vx::mistral5::m5_ll16_seq16_from_seq32((256u << 8) | 0x3Au) >> 8) != 1u) wrap_ok = false;

      const char* lb_env = std::getenv("CUDA_LAUNCH_BLOCKING");
      const bool launch_blocking = (lb_env && *lb_env && std::atoi(lb_env) != 0);
      constexpr size_t kTestStride = 256ULL;  // 128 u2 lower (LL8) + 128 u2 upper (LL16)
      const size_t ring_bytes = 4ULL * 2ULL * kTestStride * sizeof(uint2);
      const size_t total_bytes = ring_bytes + kM5Ll8WrapBarBytes;
      uint2 *d_r0 = nullptr, *d_r1 = nullptr;
      uint32_t *d_ep0 = nullptr, *d_ep1 = nullptr;
      VX_CK(cudaMalloc(&d_r0, total_bytes));
      VX_CK(cudaMalloc(&d_r1, total_bytes));
      VX_CK(cudaMalloc(&d_ep0, sizeof(uint32_t)));
      VX_CK(cudaMalloc(&d_ep1, sizeof(uint32_t)));
      std::vector<uint64_t> h_init(total_bytes / sizeof(uint64_t), 0ULL);
      for (int b = 0; b < 8; ++b) {
        for (size_t i = 0; i < (kTestStride >> 1); ++i) {
          h_init[static_cast<size_t>(b) * kTestStride + i] = 0x1111222233334444ULL;
          h_init[static_cast<size_t>(b) * kTestStride + (kTestStride >> 1) + i] = 0xFF01CAFEBABE1234ULL;
        }
      }
      VX_CK(cudaMemcpy(d_r0, h_init.data(), total_bytes, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_r1, h_init.data(), total_bytes, cudaMemcpyHostToDevice));
      const uint32_t ep_start = 254u;
      VX_CK(cudaMemcpy(d_ep0, &ep_start, sizeof(uint32_t), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_ep1, &ep_start, sizeof(uint32_t), cudaMemcpyHostToDevice));

      Ll8Peers8 peers{};
      peers.ptr[0] = d_r0;
      peers.ptr[1] = d_r1;
      cudaStream_t s0 = nullptr, s1 = nullptr;
      VX_CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
      VX_CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

      // Step 254 -> 255: no wrap yet, ring untouched.
      launch_m5_bump_ll8_epoch(peers, 0, 2, false, d_ep0, kTestStride, s0);
      launch_m5_bump_ll8_epoch(peers, 1, 2, false, d_ep1, kTestStride, s1);
      VX_CK(cudaStreamSynchronize(s0));
      VX_CK(cudaStreamSynchronize(s1));
      uint32_t h_ep0 = 0u, h_ep1 = 0u;
      VX_CK(cudaMemcpy(&h_ep0, d_ep0, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(&h_ep1, d_ep1, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      if (h_ep0 != 255u || h_ep1 != 255u) wrap_ok = false;
      std::vector<uint64_t> chk0(total_bytes / sizeof(uint64_t), 0ULL), chk1(total_bytes / sizeof(uint64_t), 0ULL);
      VX_CK(cudaMemcpy(chk0.data(), d_r0, total_bytes, cudaMemcpyDeviceToHost));
      if (chk0[kTestStride >> 1] != 0xFF01CAFEBABE1234ULL) wrap_ok = false;

      // Step 255 -> 256: all-rank barrier + full LL16 upper-half zeroing on both ranks!
      if (!launch_blocking) {
        launch_m5_bump_ll8_epoch(peers, 0, 2, false, d_ep0, kTestStride, s0);
        launch_m5_bump_ll8_epoch(peers, 1, 2, false, d_ep1, kTestStride, s1);
        VX_CK(cudaStreamSynchronize(s0));
        VX_CK(cudaStreamSynchronize(s1));
        VX_CK(cudaMemcpy(&h_ep0, d_ep0, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(&h_ep1, d_ep1, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(chk0.data(), d_r0, total_bytes, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(chk1.data(), d_r1, total_bytes, cudaMemcpyDeviceToHost));
        if (h_ep0 != 256u || h_ep1 != 256u) wrap_ok = false;
        for (int b = 0; b < 8; ++b) {
          for (size_t i = 0; i < (kTestStride >> 1); ++i) {
            const size_t lo_i = static_cast<size_t>(b) * kTestStride + i;
            const size_t hi_i = lo_i + (kTestStride >> 1);
            if (chk0[lo_i] != 0x1111222233334444ULL || chk1[lo_i] != 0x1111222233334444ULL) wrap_ok = false;
            if (chk0[hi_i] != 0ULL || chk1[hi_i] != 0ULL) wrap_ok = false;
          }
        }
      }
      check_report("LL16 255->256 wraparound barrier+clear", wrap_ok, wrap_ok ? 0.0 : 1.0, 0.0);
      cudaStreamDestroy(s0);
      cudaStreamDestroy(s1);
      cudaFree(d_r0); cudaFree(d_r1); cudaFree(d_ep0); cudaFree(d_ep1);
    }

    // M3. Flash-422B Ragged Fused 1-Kernel Router+Bucket (E=512, K_top=10, D_lat=1536, R={1,4,16}, pruned ff=0!)
    {
      constexpr int E512 = 512, K10 = 10, D1536 = 1536, Rmax = 16;
      const int32_t ff_pat[5] = {7168, 4096, 1792, 64, 0};
      uint32_t rng = 0x422B5120u;
      std::vector<float> hlg(Rmax * E512), hbi(E512);
      for (auto& v : hlg) v = lcg(rng) * 2.0f;
      for (auto& v : hbi) v = lcg(rng) * 0.25f;
      std::vector<int32_t> h_ff_loc(E512);
      std::vector<uint64_t> h_up_off(E512), h_dn_off(E512);
      uint64_t up_acc = 0ULL, dn_acc = 0ULL;
      for (int e = 0; e < E512; ++e) {
        h_ff_loc[e] = ff_pat[e % 5];
        h_up_off[e] = up_acc;
        h_dn_off[e] = dn_acc;
        up_acc += static_cast<uint64_t>(h_ff_loc[e]) * (D1536 >> 5) * 17ULL;
        dn_acc += static_cast<uint64_t>(D1536) * (h_ff_loc[e] >> 5) * 17ULL;
      }
      float *dlg = nullptr, *dbi = nullptr, *dtw0 = nullptr, *dtw1 = nullptr, *dcw0 = nullptr, *dcw1 = nullptr, *dar = nullptr;
      int32_t *dti0 = nullptr, *dti1 = nullptr, *dst0 = nullptr, *dst1 = nullptr, *dcr0 = nullptr, *dcr1 = nullptr;
      int32_t *dcnt0 = nullptr, *dcnt1 = nullptr, *dff_loc = nullptr, *dff_a0 = nullptr, *dff_a1 = nullptr;
      uint64_t *dpu0 = nullptr, *dpu1 = nullptr, *dpd0 = nullptr, *dpd1 = nullptr, *duoff = nullptr, *ddoff = nullptr;
      VX_CK(cudaMalloc(&dlg, hlg.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dbi, hbi.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dti0, Rmax * K10 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dti1, Rmax * K10 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dtw0, Rmax * K10 * sizeof(float)));
      VX_CK(cudaMalloc(&dtw1, Rmax * K10 * sizeof(float)));
      VX_CK(cudaMalloc(&dpu0, E512 * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&dpu1, E512 * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&dpd0, E512 * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&dpd1, E512 * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&dst0, (E512 + 1) * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dst1, (E512 + 1) * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dcr0, Rmax * K10 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dcr1, Rmax * K10 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dcw0, Rmax * K10 * sizeof(float)));
      VX_CK(cudaMalloc(&dcw1, Rmax * K10 * sizeof(float)));
      VX_CK(cudaMalloc(&dcnt0, 2 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dcnt1, 2 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dff_loc, E512 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dff_a0, E512 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dff_a1, E512 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&duoff, E512 * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&ddoff, E512 * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&dar, Rmax * D1536 * sizeof(float)));
      VX_CK(cudaMemcpyAsync(dlg, hlg.data(), hlg.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dbi, hbi.data(), hbi.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dff_loc, h_ff_loc.data(), E512 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(duoff, h_up_off.data(), E512 * sizeof(uint64_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(ddoff, h_dn_off.data(), E512 * sizeof(uint64_t), cudaMemcpyHostToDevice, s));

      const uint8_t* fake_up = reinterpret_cast<const uint8_t*>(0x100000ULL);
      const uint8_t* fake_dn = reinterpret_cast<const uint8_t*>(0x200000ULL);
      bool ok_rag_rb = true;
      for (int Rr : {1, 4, 16}) {
        VX_CK(cudaMemsetAsync(dar, 0x3F, static_cast<size_t>(Rr) * D1536 * sizeof(float), s));
        launch_m5_router_topk(dlg, dbi, Rr, E512, K10, false, true, 3.16f, dti0, dtw0, s);
        launch_m5_moe_bucket_resident(dti0, dtw0, Rr, K10, 0, E512, fake_up, 0, fake_dn, 0,
                                      dpu0, dpd0, dst0, dcr0, dcw0, dcnt0, s, duoff, ddoff, dff_loc, dff_a0);
        launch_m5_router_topk_bucket_resident(dlg, dbi, Rr, E512, K10, false, true, 3.16f,
                                              0, E512, D1536, fake_up, 0, fake_dn, 0,
                                              dti1, dtw1, dpu1, dpd1, dst1, dcr1, dcw1, dcnt1, dar, s,
                                              duoff, ddoff, dff_loc, dff_a1);
        int32_t c0[2] = {}, c1[2] = {};
        VX_CK(cudaMemcpyAsync(c0, dcnt0, 8, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(c1, dcnt1, 8, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));
        if (c0[0] != c1[0] || c0[1] != c1[1] || c0[0] <= 0 || c0[1] <= 0) {
          ok_rag_rb = false;
          continue;
        }
        const int ng = c0[0], ncells = c0[1];
        std::vector<uint64_t> pu0(ng), pu1(ng), pd0(ng), pd1(ng);
        std::vector<int32_t> st0(ng + 1), st1(ng + 1), cr0(ncells), cr1(ncells), fa0(ng), fa1(ng);
        std::vector<float> cw0(ncells), cw1(ncells), ar_chk(Rr * D1536);
        VX_CK(cudaMemcpyAsync(pu0.data(), dpu0, ng * 8, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(pu1.data(), dpu1, ng * 8, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(pd0.data(), dpd0, ng * 8, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(pd1.data(), dpd1, ng * 8, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(st0.data(), dst0, (ng + 1) * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(st1.data(), dst1, (ng + 1) * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(cr0.data(), dcr0, ncells * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(cr1.data(), dcr1, ncells * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(cw0.data(), dcw0, ncells * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(cw1.data(), dcw1, ncells * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(fa0.data(), dff_a0, ng * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(fa1.data(), dff_a1, ng * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(ar_chk.data(), dar, ar_chk.size() * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));
        for (int g = 0; g < ng; ++g) {
          if (pu0[g] != pu1[g] || pd0[g] != pd1[g] || st0[g] != st1[g] || fa0[g] != fa1[g] || fa1[g] <= 0)
            ok_rag_rb = false;
        }
        if (st0[ng] != st1[ng]) ok_rag_rb = false;
        for (int c = 0; c < ncells; ++c) {
          if (cr0[c] != cr1[c] || std::fabs(cw0[c] - cw1[c]) > 1e-6f) ok_rag_rb = false;
        }
        for (float v : ar_chk) if (v != 0.0f) ok_rag_rb = false;
      }
      check_report("Flash-422B ragged fused router+bucket", ok_rag_rb, ok_rag_rb ? 0.0 : 1.0, 0.0);
      cudaFree(dlg); cudaFree(dbi); cudaFree(dti0); cudaFree(dti1); cudaFree(dtw0); cudaFree(dtw1);
      cudaFree(dpu0); cudaFree(dpu1); cudaFree(dpd0); cudaFree(dpd1); cudaFree(dst0); cudaFree(dst1);
      cudaFree(dcr0); cudaFree(dcr1); cudaFree(dcw0); cudaFree(dcw1); cudaFree(dcnt0); cudaFree(dcnt1);
      cudaFree(dff_loc); cudaFree(dff_a0); cudaFree(dff_a1); cudaFree(duoff); cudaFree(ddoff); cudaFree(dar);
    }

    // M4. Flash-422B Ragged MXFP4 MoE (D_lat=1536, exp_ff={7168,4096,1792,64,0}, R={1,4,16,128}, NaN-tail!)
    {
      constexpr int ng = 5, D_lat = 1536, max_ff = 7168;
      const int32_t h_eff[ng] = {7168, 4096, 1792, 64, 0};
      const float clamp_c = 16.0f;
      uint32_t rng = 0x422B0004u;

      auto pack_mxfp4 = [&](int rows, int cols, std::vector<float>& deq) {
        const int nb = cols >> 5;
        const size_t rb = static_cast<size_t>(nb) * 17ULL;
        std::vector<uint8_t> raw(static_cast<size_t>(rows) * rb, 0u);
        deq.assign(static_cast<size_t>(rows) * cols, 0.0f);
        std::vector<float> tmp(cols);
        for (int r = 0; r < rows; ++r) {
          for (int k = 0; k < cols; ++k) tmp[k] = lcg(rng) * 0.4f;
          vx::quant::nvfp::quantize_row_mxfp4(tmp.data(), cols, raw.data() + static_cast<size_t>(r) * rb);
          for (int b = 0; b < nb; ++b) {
            vx::quant::nvfp::dequant_block_mxfp4(
                raw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 17ULL,
                deq.data() + static_cast<size_t>(r) * cols + b * 32);
          }
        }
        return raw;
      };

      std::vector<uint8_t*> dw_up(ng, nullptr), dw_dn(ng, nullptr);
      std::vector<uint64_t> hp_up(ng, 0ULL), hp_dn(ng, 0ULL);
      std::vector<std::vector<float>> rw_up(ng), rw_dn(ng);
      for (int g = 0; g < ng; ++g) {
        if (h_eff[g] <= 0) continue;
        auto ru = pack_mxfp4(h_eff[g], D_lat, rw_up[g]);
        auto rd = pack_mxfp4(D_lat, h_eff[g], rw_dn[g]);
        VX_CK(cudaMalloc(&dw_up[g], ru.size()));
        VX_CK(cudaMalloc(&dw_dn[g], rd.size()));
        VX_CK(cudaMemcpyAsync(dw_up[g], ru.data(), ru.size(), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(dw_dn[g], rd.data(), rd.size(), cudaMemcpyHostToDevice, s));
        hp_up[g] = reinterpret_cast<uint64_t>(dw_up[g]);
        hp_dn[g] = reinterpret_cast<uint64_t>(dw_dn[g]);
      }
      uint64_t *dpu = nullptr, *dpd = nullptr;
      int32_t* deff = nullptr;
      VX_CK(cudaMalloc(&dpu, ng * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&dpd, ng * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&deff, ng * sizeof(int32_t)));
      VX_CK(cudaMemcpyAsync(dpu, hp_up.data(), ng * sizeof(uint64_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dpd, hp_dn.data(), ng * sizeof(uint64_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(deff, h_eff, ng * sizeof(int32_t), cudaMemcpyHostToDevice, s));

      double worst_up = 0.0, worst_dn = 0.0;
      bool all_fin = true;
      for (int Rr : {1, 4, 16, 128}) {
        // Assign at least 1 cell to every expert (including ff=64 and pruned ff=0!).
        const int nc_per = (Rr == 1) ? 1 : ((Rr == 4) ? 2 : ((Rr == 16) ? 6 : 26));
        const int n_cells = ng * nc_per;
        std::vector<int32_t> hst(ng + 1), hcr(n_cells);
        std::vector<float> hcw(n_cells), hx(static_cast<size_t>(Rr) * D_lat);
        for (int g = 0; g <= ng; ++g) hst[g] = g * nc_per;
        for (int c = 0; c < n_cells; ++c) {
          hcr[c] = (c * 3) % Rr;
          hcw[c] = 0.25f + 0.04f * static_cast<float>(c % 7);
        }
        for (auto& v : hx) v = lcg(rng) * 0.5f;

        std::vector<double> ref_h(static_cast<size_t>(n_cells) * max_ff, 0.0);
        std::vector<double> ref_z(static_cast<size_t>(Rr) * D_lat, 0.0);
        for (int g = 0; g < ng; ++g) {
          const int ff = h_eff[g];
          if (ff <= 0) continue;
          for (int c = hst[g]; c < hst[g + 1]; ++c) {
            const int sr = hcr[c];
            for (int m = 0; m < ff; ++m) {
              double a = 0.0;
              const float* wp = rw_up[g].data() + static_cast<size_t>(m) * D_lat;
              const float* xp = hx.data() + static_cast<size_t>(sr) * D_lat;
              for (int k = 0; k < D_lat; ++k) a += static_cast<double>(xp[k]) * static_cast<double>(wp[k]);
              ref_h[static_cast<size_t>(c) * max_ff + m] = a;
            }
            for (int m = 0; m < D_lat; ++m) {
              double a = 0.0;
              const float* wp = rw_dn[g].data() + static_cast<size_t>(m) * ff;
              for (int k = 0; k < ff; ++k) {
                const double hv = ref_h[static_cast<size_t>(c) * max_ff + k];
                double act = 0.0;
                if (hv > 0.0) {
                  const double y = static_cast<double>(clamp_c) * std::tanh(hv / static_cast<double>(clamp_c));
                  act = y * y;
                }
                a += act * static_cast<double>(wp[k]);
              }
              ref_z[static_cast<size_t>(sr) * D_lat + m] += a * static_cast<double>(hcw[c]);
            }
          }
        }

        int32_t *dst = nullptr, *dcr = nullptr;
        float *dcw = nullptr, *dx = nullptr, *dh = nullptr, *dz = nullptr;
        M5Q8Act32 *dzq = nullptr, *dhq = nullptr;
        VX_CK(cudaMalloc(&dst, hst.size() * sizeof(int32_t)));
        VX_CK(cudaMalloc(&dcr, hcr.size() * sizeof(int32_t)));
        VX_CK(cudaMalloc(&dcw, hcw.size() * sizeof(float)));
        VX_CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
        VX_CK(cudaMalloc(&dh, static_cast<size_t>(n_cells) * max_ff * sizeof(float)));
        VX_CK(cudaMalloc(&dz, static_cast<size_t>(Rr) * D_lat * sizeof(float)));
        VX_CK(cudaMalloc(&dzq, static_cast<size_t>(Rr) * (D_lat >> 5) * sizeof(M5Q8Act32)));
        VX_CK(cudaMalloc(&dhq, static_cast<size_t>(n_cells) * (max_ff >> 5) * sizeof(M5Q8Act32)));
        VX_CK(cudaMemcpyAsync(dst, hst.data(), hst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(dcr, hcr.data(), hcr.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(dcw, hcw.data(), hcw.size() * sizeof(float), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, s));

        // Poison d_h with NaN so any OOB read past eff_k fails loudly!
        std::vector<float> h_nan(static_cast<size_t>(n_cells) * max_ff, std::nanf(""));
        VX_CK(cudaMemcpyAsync(dh, h_nan.data(), h_nan.size() * sizeof(float), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemsetAsync(dz, 0, static_cast<size_t>(Rr) * D_lat * sizeof(float), s));

        launch_m5_moe_q8_quant_act(dx, dzq, Rr, D_lat, false, 0.0f, s);
        if (Rr <= 16) {
          // Exercise the Hopper ragged batch kernels directly (works on sm_70+ as well as sm_90a!).
          const dim3 ug(static_cast<unsigned>((max_ff + 31) >> 5), static_cast<unsigned>(ng));
          k_hopper_m5_mxfp4_moe_up_batch_sm90<<<ug, 256, 0, s>>>(
              dpu, dst, dcr, dzq, dh, max_ff, ng, D_lat, max_ff, nullptr, deff);
          launch_m5_moe_q8_quant_act(dh, dhq, n_cells, max_ff, true, clamp_c, s);
          const dim3 dg(static_cast<unsigned>((D_lat + 7) >> 3), static_cast<unsigned>(ng));
          k_hopper_m5_mxfp4_moe_down_batch_sm90<true><<<dg, 256, 0, s>>>(
              dpd, dst, dcr, dcw, dhq, max_ff, dz, ng, max_ff, D_lat, nullptr, deff);
        } else {
          launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::MXFP4), ng, D_lat, max_ff, false,
                               dpu, dst, dcr, dx, dzq, dh, s, nullptr, deff, max_ff, Rr, n_cells, false);
          launch_m5_moe_q8_quant_act(dh, dhq, n_cells, max_ff, true, clamp_c, s);
          launch_m5_moe_std_down(static_cast<uint32_t>(GgmlType::MXFP4), ng, max_ff, D_lat, false, true,
                                 dpd, dst, dcr, dcw, dh, dhq, dz, s, nullptr, deff, max_ff, Rr, n_cells, false);
        }

        std::vector<float> got_h(static_cast<size_t>(n_cells) * max_ff), got_z(static_cast<size_t>(Rr) * D_lat);
        VX_CK(cudaMemcpyAsync(got_h.data(), dh, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(got_z.data(), dz, got_z.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));

        double eu = 0.0, ru = 0.0, ed = 0.0, rd = 0.0;
        for (int g = 0; g < ng; ++g) {
          const int ff = h_eff[g];
          for (int c = hst[g]; c < hst[g + 1]; ++c) {
            for (int m = 0; m < ff; ++m) {
              const float v = got_h[static_cast<size_t>(c) * max_ff + m];
              if (!std::isfinite(v)) all_fin = false;
              const double d = static_cast<double>(v) - ref_h[static_cast<size_t>(c) * max_ff + m];
              eu += d * d;
              ru += ref_h[static_cast<size_t>(c) * max_ff + m] * ref_h[static_cast<size_t>(c) * max_ff + m];
            }
          }
        }
        for (size_t i = 0; i < got_z.size(); ++i) {
          if (!std::isfinite(got_z[i])) all_fin = false;
          const double d = static_cast<double>(got_z[i]) - ref_z[i];
          ed += d * d;
          rd += ref_z[i] * ref_z[i];
        }
        worst_up = std::max(worst_up, (ru > 0.0) ? std::sqrt(eu / ru) : std::sqrt(eu));
        worst_dn = std::max(worst_dn, (rd > 0.0) ? std::sqrt(ed / rd) : std::sqrt(ed));

        cudaFree(dst); cudaFree(dcr); cudaFree(dcw); cudaFree(dx);
        cudaFree(dh); cudaFree(dz); cudaFree(dzq); cudaFree(dhq);
      }
      for (int g = 0; g < ng; ++g) {
        if (dw_up[g]) cudaFree(dw_up[g]);
        if (dw_dn[g]) cudaFree(dw_dn[g]);
      }
      cudaFree(dpu); cudaFree(dpd); cudaFree(deff);
      check_report("Flash-422B ragged MXFP4 MoE R=1/4/16/128",
                   all_fin && worst_up < 2.5e-2 && worst_dn < 3.5e-2, worst_up, worst_dn);
    }

    // M5. Flash-422B D=5632 Hopper Q8_0 dp4a GEMV (R=4 static 27.6 KiB + R=16 dyn 50.7 KiB SMEM) & LM-Head Argmax
    {
      constexpr int K56 = 5632, M64 = 64, R16 = 16, nb56 = K56 >> 5;
      uint32_t rng = 0x5632A808u;
      std::vector<float> hx(R16 * K56), hw_deq(M64 * K56);
      std::vector<uint8_t> hw_q8(static_cast<size_t>(M64) * nb56 * 34ULL);
      for (auto& v : hx) v = lcg(rng) * 0.5f;
      for (int m = 0; m < M64; ++m) {
        for (int b = 0; b < nb56; ++b) {
          float mx = 0.0f;
          float vals[32];
          for (int k = 0; k < 32; ++k) {
            vals[k] = lcg(rng) * 0.6f;
            mx = std::max(mx, std::fabs(vals[k]));
          }
          const __half dh = __float2half_rn(mx / 127.0f);
          const float df = __half2float(dh);
          const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
          uint8_t* bp = hw_q8.data() + (static_cast<size_t>(m) * nb56 + b) * 34ULL;
          const uint16_t bits = __half_as_ushort(dh);
          std::memcpy(bp, &bits, 2);
          for (int k = 0; k < 32; ++k) {
            const int qi = std::clamp(static_cast<int>(std::lrint(vals[k] * inv)), -127, 127);
            bp[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            hw_deq[static_cast<size_t>(m) * K56 + b * 32 + k] = static_cast<float>(qi) * df;
          }
        }
      }
      std::vector<double> ref_y(R16 * M64, 0.0);
      std::vector<int32_t> ref_arg(R16, 0);
      for (int r = 0; r < R16; ++r) {
        double best = -1e30;
        for (int m = 0; m < M64; ++m) {
          double a = 0.0;
          for (int k = 0; k < K56; ++k) {
            a += static_cast<double>(hx[r * K56 + k]) * static_cast<double>(hw_deq[m * K56 + k]);
          }
          ref_y[r * M64 + m] = a;
          if (a > best) { best = a; ref_arg[r] = m; }
        }
      }
      uint8_t* dw = nullptr;
      float *dx = nullptr, *dy4 = nullptr, *dy16 = nullptr, *dbv = nullptr, *dmv = nullptr;
      int32_t *dbi = nullptr, *dai = nullptr;
      M5Q8Act32* dxq = nullptr;
      VX_CK(cudaMalloc(&dw, hw_q8.size()));
      VX_CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dxq, static_cast<size_t>(R16) * nb56 * sizeof(M5Q8Act32)));
      VX_CK(cudaMalloc(&dy4, 4 * M64 * sizeof(float)));
      VX_CK(cudaMalloc(&dy16, R16 * M64 * sizeof(float)));
      VX_CK(cudaMalloc(&dbv, R16 * 16 * sizeof(float)));
      VX_CK(cudaMalloc(&dbi, R16 * 16 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dmv, R16 * sizeof(float)));
      VX_CK(cudaMalloc(&dai, R16 * sizeof(int32_t)));
      VX_CK(cudaMemcpyAsync(dw, hw_q8.data(), hw_q8.size(), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, s));

      m5_quant_x_q8_kernel<<<(R16 * nb56 + 3) >> 2, 128, 0, s>>>(dx, R16, K56, K56, dxq);
      // R=4 static SMEM (704 <= 768 blks = 27.6 KiB)
      m5_gemv_q8_0_dp4a_hopper_kernel<4, 4><<<dim3((M64 + 1) >> 1, 1), 256, 0, s>>>(
          dw, dxq, dy4, M64, nullptr, 0, M64, 4, M64, K56, false, 0);
      // R=16 dynamic SMEM (1408 blks = 50,688 B opt-in!)
      size_t smem_g = 0u, smem_l = 0u;
      int blks_g = 0, blks_l = 0;
      m5_resolve_hopper_q8_r8_smem(g_m5_gemv8_smem_mask[2], m5_gemv_q8_0_dp4a_hopper_kernel<8, 2>, R16, nb56, s, smem_g, blks_g);
      m5_gemv_q8_0_dp4a_hopper_kernel<8, 2><<<dim3((M64 + 3) >> 2, 2), 256, smem_g, s>>>(
          dw, dxq, dy16, M64, nullptr, 0, M64, R16, M64, K56, false, blks_g);
      m5_resolve_hopper_q8_r8_smem(g_m5_lm8_smem_mask[0], m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<8, false>, R16, nb56, s, smem_l, blks_l);
      const int n_ctas = (M64 + 7) >> 3;
      m5_lm_head_q8_0_dp4a_argmax_stage1_hopper_kernel<8, false><<<dim3(n_ctas, 2), 256, smem_l, s>>>(
          dw, dxq, R16, M64, 0, K56, nullptr, 0, dbv, dbi, nullptr, blks_l);
      m5_argmax_pairs_stage2_kernel<<<R16, 256, 0, s>>>(dbv, dbi, nullptr, R16, n_ctas, dmv, dai, nullptr);

      std::vector<float> got4(4 * M64), got16(R16 * M64);
      std::vector<int32_t> got_arg(R16);
      VX_CK(cudaMemcpyAsync(got4.data(), dy4, got4.size() * 4, cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(got16.data(), dy16, got16.size() * 4, cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(got_arg.data(), dai, R16 * 4, cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));

      double e4 = 0.0, r4 = 0.0, e16 = 0.0, r16 = 0.0;
      for (int i = 0; i < 4 * M64; ++i) {
        const double d = static_cast<double>(got4[i]) - ref_y[i];
        e4 += d * d; r4 += ref_y[i] * ref_y[i];
      }
      for (int i = 0; i < R16 * M64; ++i) {
        const double d = static_cast<double>(got16[i]) - ref_y[i];
        e16 += d * d; r16 += ref_y[i] * ref_y[i];
      }
      const double rl4 = std::sqrt(e4 / std::max(r4, 1e-12));
      const double rl16 = std::sqrt(e16 / std::max(r16, 1e-12));
      bool arg_ok = true;
      for (int r = 0; r < R16; ++r) {
        if (got_arg[r] != ref_arg[r]) arg_ok = false;
      }
      check_report("Flash-422B D=5632 Q8 GEMV+LM 50.7KB SMEM",
                   (blks_g == 1408) && (blks_l == 1408) && rl4 < 2e-2 && rl16 < 2e-2 && arg_ok, rl4, rl16);
      cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy4); cudaFree(dy16);
      cudaFree(dbv); cudaFree(dbi); cudaFree(dmv); cudaFree(dai);
    }
  }

  if (cc_maj * 10 + cc_min < 75) {
    std::printf("skip  mistral5-ampere IMMA suite requires sm_75+ (device %d is sm_%d%d; portable Track M checks ran above)\n",
                dev, cc_maj, cc_min);
    cudaStreamDestroy(s);
    return fails;
  }

  // 1. FITQ-128 (T2..T5) Grouped Up (K=768, M=256) & Down (K=2048, M=128, KS=4 Split-K + IMMA m16n8k32)
  {
    const int ftypes[6] = {
        vx::quant::fitq::kFITQ_T2,   vx::quant::fitq::kFITQ_T2P5, vx::quant::fitq::kFITQ_T3,
        vx::quant::fitq::kFITQ_T3P5, vx::quant::fitq::kFITQ_T4,   vx::quant::fitq::kFITQ_T5};
    const char* fnames[6] = {"FITQ_T2", "FITQ_T2P5", "FITQ_T3", "FITQ_T3P5", "FITQ_T4", "FITQ_T5"};

    constexpr int R = 37;  // Exercises full 32-cell IMMA tile (4 N-tiles) + 5-cell remainder!
    constexpr int K_up = 768;
    constexpr int M_up = 128;
    constexpr int K_dn = 2048;
    constexpr int M_dn = 128;
    constexpr int n_cells = R;

    uint32_t rng = 0x13579BDFu;
    std::vector<float> h_x(R * K_up), h_h(n_cells * K_dn), h_cw(n_cells);
    std::vector<int32_t> h_crow(n_cells);
    for (auto& v : h_x) v = lcg(rng) * 0.5f;
    for (auto& v : h_h) v = lcg(rng) * 0.5f;
    for (int i = 0; i < n_cells; ++i) {
      h_crow[i] = i;
      h_cw[i] = 0.25f + 0.05f * static_cast<float>(i);
    }
    const int32_t h_starts[2] = {0, n_cells};

    float *d_x = nullptr, *d_h = nullptr, *d_x_rot = nullptr, *d_h_rot = nullptr;
    float *d_out_exact = nullptr, *d_out_dp4a = nullptr, *d_out_imma = nullptr;
    float *d_dn_exact = nullptr, *d_dn_dp4a = nullptr, *d_dn_imma = nullptr, *d_cw = nullptr;
    int32_t *d_starts = nullptr, *d_crow = nullptr;
    uint64_t* d_ptr = nullptr;
    FitqAct128 *d_xq = nullptr, *d_hq = nullptr;
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_h, h_h.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_x_rot, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_h_rot, h_h.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_xq, static_cast<size_t>(R) * (K_up >> 7) * sizeof(FitqAct128)));
    VX_CK(cudaMalloc(&d_hq, static_cast<size_t>(n_cells) * (K_dn >> 7) * sizeof(FitqAct128)));
    VX_CK(cudaMalloc(&d_out_exact, static_cast<size_t>(n_cells) * M_up * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_dp4a, static_cast<size_t>(n_cells) * M_up * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_imma, static_cast<size_t>(n_cells) * M_up * sizeof(float)));
    VX_CK(cudaMalloc(&d_dn_exact, static_cast<size_t>(R) * M_dn * sizeof(float)));
    VX_CK(cudaMalloc(&d_dn_dp4a, static_cast<size_t>(R) * M_dn * sizeof(float)));
    VX_CK(cudaMalloc(&d_dn_imma, static_cast<size_t>(R) * M_dn * sizeof(float)));
    VX_CK(cudaMalloc(&d_starts, 2 * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_crow, n_cells * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_cw, n_cells * sizeof(float)));
    VX_CK(cudaMalloc(&d_ptr, sizeof(uint64_t)));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_starts, h_starts, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_crow, h_crow.data(), n_cells * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cw, h_cw.data(), n_cells * sizeof(float), cudaMemcpyHostToDevice, s));

    launch_m5_moe_fitq_rot_f32(d_x, d_x_rot, R, K_up, false, 0.0f, s);
    launch_m5_moe_fitq_quant_act(d_x, d_xq, R, K_up, s);
    launch_m5_moe_fitq_rot_f32(d_h, d_h_rot, n_cells, K_dn, true, 16.0f, s);
    launch_m5_moe_fitq_relu2_quant_act(d_h, d_hq, n_cells, K_dn, 16.0f, s);

    // Precompute CPU clamped_relu2(h) for Down reference
    std::vector<float> h_h_act(h_h.size());
    for (size_t i = 0; i < h_h.size(); ++i) {
      const float x = h_h[i];
      if (x <= 0.0f) h_h_act[i] = 0.0f;
      else {
        const float y = 16.0f * std::tanh(x / 16.0f);
        h_h_act[i] = y * y;
      }
    }

    auto fitq_bb = [](int ft) -> int {
      switch (ft) {
        case vx::quant::fitq::kFITQ_T2: return 34;
        case vx::quant::fitq::kFITQ_T2P5: return 42;
        case vx::quant::fitq::kFITQ_T3: return 50;
        case vx::quant::fitq::kFITQ_T3P5: return 58;
        case vx::quant::fitq::kFITQ_T4: return 66;
        case vx::quant::fitq::kFITQ_T5: return 82;
        default: return 0;
      }
    };
    auto fitq_dequant = [](int ft, const uint8_t* blk, float* y) {
      switch (ft) {
        case vx::quant::fitq::kFITQ_T2: vx::quant::fitq::dequant_block_fitq_t2(blk, y); break;
        case vx::quant::fitq::kFITQ_T2P5: vx::quant::fitq::dequant_block_fitq_t2p5(blk, y); break;
        case vx::quant::fitq::kFITQ_T3: vx::quant::fitq::dequant_block_fitq_t3(blk, y); break;
        case vx::quant::fitq::kFITQ_T3P5: vx::quant::fitq::dequant_block_fitq_t3p5(blk, y); break;
        case vx::quant::fitq::kFITQ_T4: vx::quant::fitq::dequant_block_fitq_t4(blk, y); break;
        case vx::quant::fitq::kFITQ_T5: vx::quant::fitq::dequant_block_fitq_t5(blk, y); break;
        default: break;
      }
    };

    for (int fi = 0; fi < 6; ++fi) {
      const int ft = ftypes[fi];
      const int bb = fitq_bb(ft);
      const size_t up_bytes = static_cast<size_t>(M_up) * (K_up >> 7) * static_cast<size_t>(bb);
      const size_t dn_bytes = static_cast<size_t>(M_dn) * (K_dn >> 7) * static_cast<size_t>(bb);
      std::vector<uint8_t> w_up(up_bytes), w_dn(dn_bytes);
      const uint16_t d_f16 = __half_as_ushort(__float2half(0.02f));
      auto fill_fitq = [&](std::vector<uint8_t>& buf, int M, int K) {
        const int nb = K >> 7;
        for (int r = 0; r < M; ++r) {
          for (int b = 0; b < nb; ++b) {
            uint8_t* blk = buf.data() + (static_cast<size_t>(r) * nb + b) * static_cast<size_t>(bb);
            std::memcpy(blk, &d_f16, 2);
            for (int k = 2; k < bb; ++k) {
              rng = rng * 1664525u + 1013904223u;
              blk[k] = static_cast<uint8_t>(rng >> 24);
            }
          }
        }
      };
      fill_fitq(w_up, M_up, K_up);
      fill_fitq(w_dn, M_dn, K_dn);

      // CPU exact reference via quant::fitq::dequant_block
      std::vector<float> ref_up(n_cells * M_up, 0.0f), wrow(K_up);
      for (int m = 0; m < M_up; ++m) {
        const uint8_t* rowp = w_up.data() + static_cast<size_t>(m) * (K_up >> 7) * static_cast<size_t>(bb);
        for (int b = 0; b < (K_up >> 7); ++b) {
          fitq_dequant(ft, rowp + static_cast<size_t>(b) * bb, wrow.data() + b * 128);
        }
        for (int c = 0; c < n_cells; ++c) {
          double acc = 0.0;
          for (int k = 0; k < K_up; ++k) acc += static_cast<double>(wrow[k]) * static_cast<double>(h_x[c * K_up + k]);
          ref_up[c * M_up + m] = static_cast<float>(acc);
        }
      }
      std::vector<float> ref_dn(R * M_dn, 0.0f), wrow_dn(K_dn);
      for (int m = 0; m < M_dn; ++m) {
        const uint8_t* rowp = w_dn.data() + static_cast<size_t>(m) * (K_dn >> 7) * static_cast<size_t>(bb);
        for (int b = 0; b < (K_dn >> 7); ++b) {
          fitq_dequant(ft, rowp + static_cast<size_t>(b) * bb, wrow_dn.data() + b * 128);
        }
        for (int c = 0; c < n_cells; ++c) {
          double acc = 0.0;
          for (int k = 0; k < K_dn; ++k) acc += static_cast<double>(wrow_dn[k]) * static_cast<double>(h_h_act[c * K_dn + k]);
          ref_dn[c * M_dn + m] = static_cast<float>(acc * h_cw[c]);
        }
      }

      uint8_t *d_wup = nullptr, *d_wdn = nullptr;
      VX_CK(cudaMalloc(&d_wup, up_bytes));
      VX_CK(cudaMalloc(&d_wdn, dn_bytes));
      VX_CK(cudaMemcpyAsync(d_wup, w_up.data(), up_bytes, cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_wdn, w_dn.data(), dn_bytes, cudaMemcpyHostToDevice, s));

      const uint64_t pup = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_wup));
      VX_CK(cudaMemcpyAsync(d_ptr, &pup, sizeof(uint64_t), cudaMemcpyHostToDevice, s));
      launch_m5_moe_fitq_up(ft, 1, K_up, M_up, true, d_ptr, d_starts, d_crow, d_x_rot, d_out_exact, s, nullptr, false);
      launch_m5_moe_fitq_up(ft, 1, K_up, M_up, false, d_ptr, d_starts, d_crow, d_xq, d_out_dp4a, s, nullptr, true);
      launch_m5_moe_fitq_up(ft, 1, K_up, M_up, false, d_ptr, d_starts, d_crow, d_xq, d_out_imma, s, nullptr, false);

      const uint64_t pdn = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_wdn));
      VX_CK(cudaMemcpyAsync(d_ptr, &pdn, sizeof(uint64_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemsetAsync(d_dn_exact, 0, ref_dn.size() * sizeof(float), s));
      VX_CK(cudaMemsetAsync(d_dn_dp4a, 0, ref_dn.size() * sizeof(float), s));
      VX_CK(cudaMemsetAsync(d_dn_imma, 0, ref_dn.size() * sizeof(float), s));
      launch_m5_moe_fitq_down(ft, 1, K_dn, M_dn, true, false, d_ptr, d_starts, d_crow, d_cw, d_h_rot, d_dn_exact, s, nullptr, false);
      launch_m5_moe_fitq_down(ft, 1, K_dn, M_dn, false, true, d_ptr, d_starts, d_crow, d_cw, d_hq, d_dn_dp4a, s, nullptr, true);
      launch_m5_moe_fitq_down(ft, 1, K_dn, M_dn, false, true, d_ptr, d_starts, d_crow, d_cw, d_hq, d_dn_imma, s, nullptr, false);

      std::vector<float> o_ex(ref_up.size()), o_dp(ref_up.size()), o_im(ref_up.size());
      std::vector<float> d_ex(ref_dn.size()), d_dp(ref_dn.size()), d_im(ref_dn.size());
      VX_CK(cudaMemcpyAsync(o_ex.data(), d_out_exact, o_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_dp.data(), d_out_dp4a, o_dp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_im.data(), d_out_imma, o_im.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(d_ex.data(), d_dn_exact, d_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(d_dp.data(), d_dn_dp4a, d_dp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(d_im.data(), d_dn_imma, d_im.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));

      auto cmp = [](const std::vector<float>& a, const std::vector<float>& b, double& ma, double& rl2) {
        ma = 0.0;
        double e2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
          const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
          ma = std::max(ma, std::fabs(d));
          e2 += d * d;
          r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        rl2 = (r2 > 0.0) ? std::sqrt(e2 / r2) : std::sqrt(e2);
      };

      double ma = 0.0, rl2 = 0.0;
      cmp(o_ex, ref_up, ma, rl2);
      check_report((std::string(fnames[fi]) + " Up exact vs CPU").c_str(), ma < 1e-3 && rl2 < 1e-4, ma, rl2);
      cmp(o_dp, o_im, ma, rl2);
      check_report((std::string(fnames[fi]) + " Up IMMA vs dp4a").c_str(), ma < 1e-3 && rl2 < 1e-4, ma, rl2);
      cmp(o_im, ref_up, ma, rl2);
      check_report((std::string(fnames[fi]) + " Up IMMA vs CPU").c_str(), rl2 < 2e-2, ma, rl2);
      cmp(d_ex, ref_dn, ma, rl2);
      check_report((std::string(fnames[fi]) + " Down exact vs CPU").c_str(), ma < 1e-3 && rl2 < 1e-4, ma, rl2);
      cmp(d_dp, d_im, ma, rl2);
      check_report((std::string(fnames[fi]) + " Down IMMA vs KS4-dp4a").c_str(), ma < 1e-3 && rl2 < 1e-4, ma, rl2);
      cmp(d_im, ref_dn, ma, rl2);
      check_report((std::string(fnames[fi]) + " Down IMMA vs CPU").c_str(), rl2 < 2e-2, ma, rl2);

      cudaFree(d_wup);
      cudaFree(d_wdn);
    }

    cudaFree(d_x); cudaFree(d_h); cudaFree(d_x_rot); cudaFree(d_h_rot);
    cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_out_exact); cudaFree(d_out_dp4a); cudaFree(d_out_imma);
    cudaFree(d_dn_exact); cudaFree(d_dn_dp4a); cudaFree(d_dn_imma);
    cudaFree(d_starts); cudaFree(d_crow); cudaFree(d_cw); cudaFree(d_ptr);
  }

  // 2. Native Ampere mma.m16n8k16 Chunked WY GDP Prefill vs Exact Sequential FP32 Chain (T=37, H_l=4)
  {
    constexpr int T = 37;
    constexpr int H_l = 4;
    constexpr int conv_C = H_l * 704;
    uint32_t rng = 0x2468ACE1u;
    std::vector<float> h_qkv(T * conv_C), h_z(T * H_l * 64), h_a(T * H_l), h_b(T * H_l * 3);
    std::vector<float> h_sa(H_l), h_dt(H_l), h_sn(H_l * 64), h_S0(H_l * 64 * 128);
    for (auto& v : h_qkv) v = lcg(rng) * 0.4f;
    for (auto& v : h_z) v = lcg(rng) * 0.5f;
    for (auto& v : h_a) v = lcg(rng) * 0.5f;
    for (auto& v : h_b) v = lcg(rng) * 0.5f;
    for (int h = 0; h < H_l; ++h) { h_sa[h] = -0.15f - 0.05f * h; h_dt[h] = -0.5f; }
    for (auto& v : h_sn) v = 0.8f + 0.2f * lcg(rng);
    for (auto& v : h_S0) v = lcg(rng) * 0.1f;

    float *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr;
    float *d_sa = nullptr, *d_dt = nullptr, *d_sn = nullptr;
    float *d_S_ref = nullptr, *d_S_wy = nullptr, *d_u_ref = nullptr, *d_u_wy = nullptr, *d_ws = nullptr;
    int32_t *d_cs = nullptr, *d_co = nullptr, *d_cl = nullptr;
    const size_t ws_n = m5_gdp_wy_workspace_floats(T, H_l);
    VX_CK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sa, h_sa.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sn, h_sn.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_S_ref, h_S0.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_S_wy, h_S0.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_u_ref, h_z.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_u_wy, h_z.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ws, ws_n * sizeof(float)));
    VX_CK(cudaMalloc(&d_cs, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_co, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_cl, sizeof(int32_t)));
    const int32_t c0 = 0, cl = T;
    VX_CK(cudaMemcpyAsync(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sa, h_sa.data(), h_sa.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sn, h_sn.data(), h_sn.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_S_ref, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_S_wy, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cs, &c0, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_co, &c0, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cl, &cl, sizeof(int32_t), cudaMemcpyHostToDevice, s));

    launch_m5_gdp_chain_fused(d_qkv, d_z, d_a, d_b, d_sa, d_dt, d_sn, 1e-5f, -5.0f, H_l,
                              d_S_ref, nullptr, d_cs, d_co, d_cl, 1, T, 1, 0, true, d_u_ref, s, T);
    launch_m5_gdp_prefill_wy(d_qkv, d_z, d_a, d_b, d_sa, d_dt, d_sn, 1e-5f, -5.0f, T, H_l,
                             d_S_wy, d_ws, d_u_wy, s);

    std::vector<float> u_ref(h_z.size()), u_wy(h_z.size()), S_ref(h_S0.size()), S_wy(h_S0.size());
    VX_CK(cudaMemcpyAsync(u_ref.data(), d_u_ref, u_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(u_wy.data(), d_u_wy, u_wy.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(S_ref.data(), d_S_ref, S_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(S_wy.data(), d_S_wy, S_wy.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    double ma_u = 0.0, e2_u = 0.0, r2_u = 0.0;
    for (size_t i = 0; i < u_ref.size(); ++i) {
      const double d = static_cast<double>(u_wy[i]) - static_cast<double>(u_ref[i]);
      ma_u = std::max(ma_u, std::fabs(d));
      e2_u += d * d;
      r2_u += static_cast<double>(u_ref[i]) * static_cast<double>(u_ref[i]);
    }
    const double rl2_u = std::sqrt(e2_u / std::max(r2_u, 1e-12));
    check_report("GDP WY m16n8k16 u_out vs FP32 chain", ma_u < 2e-2 && rl2_u < 2e-3, ma_u, rl2_u);

    double ma_s = 0.0, e2_s = 0.0, r2_s = 0.0;
    for (size_t i = 0; i < S_ref.size(); ++i) {
      const double d = static_cast<double>(S_wy[i]) - static_cast<double>(S_ref[i]);
      ma_s = std::max(ma_s, std::fabs(d));
      e2_s += d * d;
      r2_s += static_cast<double>(S_ref[i]) * static_cast<double>(S_ref[i]);
    }
    const double rl2_s = std::sqrt(e2_s / std::max(r2_s, 1e-12));
    check_report("GDP WY m16n8k16 state S vs FP32 chain", ma_s < 2e-2 && rl2_s < 2e-3, ma_s, rl2_s);

    // 2b. Bit-exact GDP compact replay commit + conv commit vs sequential decode across n_acc in {1, 2, 3, 7}
    {
      constexpr int n_gdp_t = 2;
      constexpr int max_ch = 12;
      constexpr int ch_len = 10;
      constexpr int conv_C_t = H_l * 704;
      const size_t s_tot = static_cast<size_t>(n_gdp_t) * H_l * 64 * 128;
      const size_t c_tot = static_cast<size_t>(n_gdp_t) * 3 * conv_C_t;
      std::vector<float> h_conv_w(conv_C_t * 4), h_conv0(c_tot), h_S_init(s_tot);
      std::vector<float> h_qkv_in(static_cast<size_t>(ch_len) * conv_C_t);
      for (auto& v : h_conv_w) v = lcg(rng) * 0.3f;
      for (auto& v : h_conv0) v = lcg(rng) * 0.25f;
      for (auto& v : h_S_init) v = lcg(rng) * 0.1f;
      for (auto& v : h_qkv_in) v = lcg(rng) * 0.4f;

      float *d_cw = nullptr, *d_qi = nullptr, *d_qc = nullptr;
      float *d_c_ref = nullptr, *d_c_ver = nullptr, *d_qv = nullptr;
      float *d_Sr = nullptr, *d_Sv = nullptr, *d_rp = nullptr, *d_ut = nullptr;
      int32_t *d_s1 = nullptr, *d_o1 = nullptr, *d_l1 = nullptr;
      VX_CK(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_qi, h_qkv_in.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_qc, h_qkv_in.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_c_ref, c_tot * sizeof(float)));
      VX_CK(cudaMalloc(&d_c_ver, c_tot * sizeof(float)));
      VX_CK(cudaMalloc(&d_qv, static_cast<size_t>(max_ch) * n_gdp_t * conv_C_t * sizeof(float)));
      VX_CK(cudaMalloc(&d_Sr, s_tot * sizeof(float)));
      VX_CK(cudaMalloc(&d_Sv, s_tot * sizeof(float)));
      VX_CK(cudaMalloc(&d_rp, static_cast<size_t>(max_ch) * n_gdp_t * H_l * kGdpReplayFloats * sizeof(float)));
      VX_CK(cudaMalloc(&d_ut, static_cast<size_t>(ch_len) * H_l * 64 * sizeof(float)));
      VX_CK(cudaMalloc(&d_s1, sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_o1, sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_l1, sizeof(int32_t)));
      VX_CK(cudaMemcpyAsync(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_qi, h_qkv_in.data(), h_qkv_in.size() * sizeof(float), cudaMemcpyHostToDevice, s));

      const int test_acc[4] = {1, 2, 3, 7};
      size_t s_bit_diffs = 0, c_bit_diffs = 0;
      std::vector<uint32_t> sr_u(s_tot), sv_u(s_tot), cr_u(c_tot), cv_u(c_tot);
      for (int n_acc : test_acc) {
        VX_CK(cudaMemcpyAsync(d_c_ref, h_conv0.data(), c_tot * sizeof(float), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(d_c_ver, h_conv0.data(), c_tot * sizeof(float), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(d_Sr, h_S_init.data(), s_tot * sizeof(float), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(d_Sv, h_S_init.data(), s_tot * sizeof(float), cudaMemcpyHostToDevice, s));

        // Reference: n_acc sequential decode steps across both GDP layers
        const int32_t zero = 0, one = 1;
        VX_CK(cudaMemcpyAsync(d_s1, &zero, sizeof(int32_t), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(d_o1, &zero, sizeof(int32_t), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(d_l1, &one, sizeof(int32_t), cudaMemcpyHostToDevice, s));
        for (int gl = 0; gl < n_gdp_t; ++gl) {
          for (int t = 0; t < n_acc; ++t) {
            launch_m5_gdp_conv_decode(d_qi + static_cast<size_t>(t) * conv_C_t, d_cw, d_c_ref, d_s1,
                                      n_gdp_t, gl, 1, conv_C_t, d_qc, s);
            launch_m5_gdp_chain_fused(d_qc, d_z + static_cast<size_t>(t) * H_l * 64,
                                      d_a + static_cast<size_t>(t) * H_l, d_b + static_cast<size_t>(t) * H_l * 3,
                                      d_sa, d_dt, d_sn, 1e-5f, -5.0f, H_l,
                                      d_Sr, nullptr, d_s1, d_o1, d_l1, 1, 1, n_gdp_t, gl, true, d_ut, s, 1);
          }
        }

        // Candidate: 10-token verify + compact replay commit of n_acc tokens across both GDP layers
        const int32_t cl_t = ch_len;
        VX_CK(cudaMemcpyAsync(d_l1, &cl_t, sizeof(int32_t), cudaMemcpyHostToDevice, s));
        for (int gl = 0; gl < n_gdp_t; ++gl) {
          launch_m5_gdp_conv_verify(d_qi, d_cw, d_c_ver, d_qv, d_s1, d_o1, d_l1,
                                    1, max_ch, n_gdp_t, gl, conv_C_t, d_qc, s);
          launch_m5_gdp_chain_fused(d_qc, d_z, d_a, d_b, d_sa, d_dt, d_sn, 1e-5f, -5.0f, H_l,
                                    d_Sv, d_rp, d_s1, d_o1, d_l1, 1, max_ch, n_gdp_t, gl, false, d_ut, s, ch_len);
        }
        launch_m5_gdp_commit_replay(d_Sv, d_rp, 0, 0, n_acc, max_ch, n_gdp_t, H_l, s);
        launch_m5_gdp_conv_commit(d_c_ver, d_qv, 0, 0, n_acc, max_ch, n_gdp_t, conv_C_t, s);

        VX_CK(cudaMemcpyAsync(sr_u.data(), d_Sr, s_tot * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(sv_u.data(), d_Sv, s_tot * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(cr_u.data(), d_c_ref, c_tot * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(cv_u.data(), d_c_ver, c_tot * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));
        for (size_t i = 0; i < s_tot; ++i) if (sr_u[i] != sv_u[i]) ++s_bit_diffs;
        for (size_t i = 0; i < c_tot; ++i) if (cr_u[i] != cv_u[i]) ++c_bit_diffs;
      }
      check_report("GDP compact replay & conv commit bit-exact (n_acc=1,2,3,7)",
                   s_bit_diffs == 0 && c_bit_diffs == 0,
                   static_cast<double>(s_bit_diffs), static_cast<double>(c_bit_diffs));

      // 2c. Gram-decoupled 16-lane GDP dvsplit vs single-launch fused (bit-exact) & vs CPU FP64 exact chain!
      {
        std::vector<float> S_cpu = h_S_init;
        std::vector<float> u_cpu(static_cast<size_t>(ch_len) * H_l * 64, 0.0f);
        // Reuse d_qc from last conv_verify (length ch_len on gl=n_gdp_t-1) -> copy to host for CPU ref
        std::vector<float> h_qc_ref(static_cast<size_t>(ch_len) * conv_C_t);
        VX_CK(cudaMemcpyAsync(h_qc_ref.data(), d_qc, h_qc_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(d_Sr, h_S_init.data(), s_tot * sizeof(float), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemcpyAsync(d_Sv, h_S_init.data(), s_tot * sizeof(float), cudaMemcpyHostToDevice, s));
        float* d_ut2 = nullptr;
        VX_CK(cudaMalloc(&d_ut2, static_cast<size_t>(ch_len) * H_l * 64 * sizeof(float)));
        const int32_t cl_t2 = ch_len;
        VX_CK(cudaMemcpyAsync(d_l1, &cl_t2, sizeof(int32_t), cudaMemcpyHostToDevice, s));
        launch_m5_gdp_chain_fused(d_qc, d_z, d_a, d_b, d_sa, d_dt, d_sn, 1e-5f, -5.0f, H_l,
                                  d_Sr, nullptr, d_s1, d_o1, d_l1, 1, ch_len, n_gdp_t, 0, true, d_ut, s, ch_len);
        launch_m5_gdp_chain_fused(d_qc, d_z, d_a, d_b, d_sa, d_dt, d_sn, 1e-5f, -5.0f, H_l,
                                  d_Sv, nullptr, d_s1, d_o1, d_l1, 1, ch_len, n_gdp_t, 0, true, d_ut2, s, 0);
        std::vector<float> u_dv(static_cast<size_t>(ch_len) * H_l * 64), u_fu(static_cast<size_t>(ch_len) * H_l * 64);
        VX_CK(cudaMemcpyAsync(u_dv.data(), d_ut, u_dv.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(u_fu.data(), d_ut2, u_fu.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(sr_u.data(), d_Sr, s_tot * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(sv_u.data(), d_Sv, s_tot * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));
        size_t s_eq_diffs = 0;
        for (size_t i = 0; i < static_cast<size_t>(H_l) * 64 * 128; ++i) if (sr_u[i] != sv_u[i]) ++s_eq_diffs;

        // CPU FP64 exact sequential 3-Householder delta-rule reference on layer 0
        std::vector<double> S64(static_cast<size_t>(H_l) * 64 * 128);
        for (size_t i = 0; i < S64.size(); ++i) S64[i] = static_cast<double>(h_S_init[i]);
        const double inv_s128 = 1.0 / std::sqrt(128.0);
        for (int t = 0; t < ch_len; ++t) {
          const float* qc = h_qc_ref.data() + static_cast<size_t>(t) * conv_C_t;
          for (int h = 0; h < H_l; ++h) {
            double qv[128], kv[3][128];
            double nq = 0.0, nk[3] = {0.0, 0.0, 0.0};
            for (int d = 0; d < 128; ++d) {
              qv[d] = qc[h * 128 + d];
              nq += qv[d] * qv[d];
              for (int p = 0; p < 3; ++p) {
                kv[p][d] = qc[H_l * 128 + (h * 3 + p) * 128 + d];
                nk[p] += kv[p][d] * kv[p][d];
              }
            }
            const double rq = inv_s128 / std::sqrt(nq + 1e-6);
            for (int d = 0; d < 128; ++d) qv[d] *= rq;
            for (int p = 0; p < 3; ++p) {
              const double rk = 1.0 / std::sqrt(nk[p] + 1e-6);
              for (int d = 0; d < 128; ++d) kv[p][d] *= rk;
            }
            const double av = static_cast<double>(h_a[t * H_l + h]) + static_cast<double>(h_dt[h]);
            const double sp = (av > 20.0) ? av : std::log1p(std::exp(av));
            double g = static_cast<double>(h_sa[h]) * sp;
            if (g < -5.0) g = -5.0;
            const double dec = std::exp(g);
            double* Sh = S64.data() + static_cast<size_t>(h) * 64 * 128;
            for (int i = 0; i < 64 * 128; ++i) Sh[i] *= dec;
            for (int p = 0; p < 3; ++p) {
              const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(h_b[t * H_l * 3 + h * 3 + p])));
              for (int dv = 0; dv < 64; ++dv) {
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += Sh[dv * 128 + d] * kv[p][d];
                const double vval = static_cast<double>(qc[H_l * 512 + (h * 3 + p) * 64 + dv]);
                const double delta = beta * (vval - dot);
                for (int d = 0; d < 128; ++d) Sh[dv * 128 + d] += delta * kv[p][d];
              }
            }
            double u64[64], ss_u = 0.0;
            for (int dv = 0; dv < 64; ++dv) {
              double o = 0.0;
              for (int d = 0; d < 128; ++d) o += Sh[dv * 128 + d] * qv[d];
              const double zv = static_cast<double>(h_z[t * H_l * 64 + h * 64 + dv]);
              u64[dv] = o * (zv / (1.0 + std::exp(-zv)));
              ss_u += u64[dv] * u64[dv];
            }
            const double inv_u = 1.0 / std::sqrt(ss_u / 64.0 + 1e-5);
            for (int dv = 0; dv < 64; ++dv) {
              u_cpu[static_cast<size_t>(t) * H_l * 64 + h * 64 + dv] =
                  static_cast<float>(u64[dv] * inv_u * static_cast<double>(h_sn[h * 64 + dv]));
            }
          }
        }
        double ma_u_g = 0.0, ma_u_f = 0.0;
        for (size_t i = 0; i < u_cpu.size(); ++i) {
          ma_u_g = std::max(ma_u_g, std::fabs(static_cast<double>(u_dv[i]) - static_cast<double>(u_cpu[i])));
          ma_u_f = std::max(ma_u_f, std::fabs(static_cast<double>(u_fu[i]) - static_cast<double>(u_cpu[i])));
        }
        check_report("GDP Gram 16-lane dvsplit==fused & vs CPU FP64",
                     s_eq_diffs == 0 && ma_u_g < 1e-4 && ma_u_f < 1e-4,
                     std::max(ma_u_g, ma_u_f), static_cast<double>(s_eq_diffs));
        cudaFree(d_ut2);
      }

      cudaFree(d_cw); cudaFree(d_qi); cudaFree(d_qc);
      cudaFree(d_c_ref); cudaFree(d_c_ver); cudaFree(d_qv);
      cudaFree(d_Sr); cudaFree(d_Sv); cudaFree(d_rp); cudaFree(d_ut);
      cudaFree(d_s1); cudaFree(d_o1); cudaFree(d_l1);
    }

    cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_sa); cudaFree(d_dt); cudaFree(d_sn);
    cudaFree(d_S_ref); cudaFree(d_S_wy); cudaFree(d_u_ref); cudaFree(d_u_wy); cudaFree(d_ws);
    cudaFree(d_cs); cudaFree(d_co); cudaFree(d_cl);
  }

  // 3. Fused Q8_0 LM head argmax + Q8_0 split2 + Native Ampere BF16 cuBLAS (R=32) + DSA top-k determinism
  {
    constexpr int R_lm = 4;
    constexpr int V_l = 4096;
    constexpr int K = 512;
    constexpr int v0 = 100;
    uint32_t rng = 0xCAFEBABEu;
    const int nb = K >> 5;
    std::vector<uint8_t> h_wq8(static_cast<size_t>(V_l) * nb * 34);
    const uint16_t d_f16 = __half_as_ushort(__float2half(0.01f));
    for (int r = 0; r < V_l; ++r) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* blk = h_wq8.data() + (static_cast<size_t>(r) * nb + b) * 34;
        std::memcpy(blk, &d_f16, 2);
        for (int k = 2; k < 34; ++k) {
          rng = rng * 1664525u + 1013904223u;
          blk[k] = static_cast<uint8_t>(static_cast<int8_t>((rng >> 24) & 0x7Fu) - 64);
        }
      }
    }
    std::vector<float> h_x(R_lm * K);
    for (auto& v : h_x) v = lcg(rng);

    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_lg = nullptr, *d_bv = nullptr, *d_mv_ref = nullptr, *d_mv_f = nullptr;
    int32_t *d_bi = nullptr, *d_am_ref = nullptr, *d_am_f = nullptr;
    void* d_q8x = nullptr;
    VX_CK(cudaMalloc(&d_w, h_wq8.size()));
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_lg, static_cast<size_t>(R_lm) * V_l * sizeof(float)));
    VX_CK(cudaMalloc(&d_bv, static_cast<size_t>(R_lm) * 1024 * sizeof(float)));
    VX_CK(cudaMalloc(&d_bi, static_cast<size_t>(R_lm) * 1024 * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_mv_ref, R_lm * sizeof(float)));
    VX_CK(cudaMalloc(&d_mv_f, R_lm * sizeof(float)));
    VX_CK(cudaMalloc(&d_am_ref, R_lm * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_am_f, R_lm * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_q8x, static_cast<size_t>(R_lm) * nb * 36));
    VX_CK(cudaMemcpyAsync(d_w, h_wq8.data(), h_wq8.size(), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));

    launch_m5_linear(nullptr, static_cast<uint32_t>(GgmlType::Q8_0), d_w, d_x, d_lg, R_lm, V_l, K, K, V_l, false, true, true, nullptr, s);
    launch_m5_argmax(d_lg, R_lm, V_l, v0, d_mv_ref, d_am_ref, s);
    const bool ran = launch_m5_lm_head_q8_0_argmax(d_w, d_x, R_lm, V_l, v0, K, true, nullptr, d_bv, d_bi, d_mv_f, d_am_f, s);

    std::vector<float> mv_ref(R_lm), mv_f(R_lm);
    std::vector<int32_t> am_ref(R_lm), am_f(R_lm);
    VX_CK(cudaMemcpyAsync(mv_ref.data(), d_mv_ref, R_lm * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(mv_f.data(), d_mv_f, R_lm * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(am_ref.data(), d_am_ref, R_lm * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(am_f.data(), d_am_f, R_lm * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double max_vd = 0.0;
    bool am_ok = ran;
    for (int i = 0; i < R_lm; ++i) {
      if (am_ref[i] != am_f[i]) am_ok = false;
      max_vd = std::max(max_vd, std::fabs(static_cast<double>(mv_ref[i]) - static_cast<double>(mv_f[i])));
    }
    check_report("Q8_0 fused LM head argmax exact", am_ok && max_vd < 1e-5, max_vd, 0.0);

    // Native BF16 cuBLAS check (R=32, M=256, K=512)
    CublasCtx cb{};
    cublas_init(cb, dev, s);
    if (cb.usable) {
      constexpr int R_bf = 32, M_bf = 256;
      std::vector<uint16_t> h_wbf(M_bf * K);
      std::vector<float> h_xbf(R_bf * K);
      for (auto& v : h_wbf) {
        const __nv_bfloat16 b = __float2bfloat16(lcg(rng) * 0.25f);
        std::memcpy(&v, &b, 2);
      }
      for (auto& v : h_xbf) v = lcg(rng) * 0.5f;
      uint16_t* d_wbf = nullptr;
      float *d_xbf = nullptr, *d_y_cb = nullptr, *d_y_ex = nullptr;
      VX_CK(cudaMalloc(&d_wbf, h_wbf.size() * sizeof(uint16_t)));
      VX_CK(cudaMalloc(&d_xbf, h_xbf.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_y_cb, static_cast<size_t>(R_bf) * M_bf * sizeof(float)));
      VX_CK(cudaMalloc(&d_y_ex, static_cast<size_t>(R_bf) * M_bf * sizeof(float)));
      VX_CK(cudaMemcpyAsync(d_wbf, h_wbf.data(), h_wbf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_xbf, h_xbf.data(), h_xbf.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      launch_m5_linear(&cb, static_cast<uint32_t>(GgmlType::BF16), d_wbf, d_xbf, d_y_cb, R_bf, M_bf, K, K, M_bf, false, false, false, nullptr, s);
      launch_m5_linear(&cb, static_cast<uint32_t>(GgmlType::BF16), d_wbf, d_xbf, d_y_ex, R_bf, M_bf, K, K, M_bf, false, true, true, nullptr, s);
      std::vector<float> y_cb(R_bf * M_bf), y_ex(R_bf * M_bf);
      VX_CK(cudaMemcpyAsync(y_cb.data(), d_y_cb, y_cb.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(y_ex.data(), d_y_ex, y_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      double ma = 0.0, e2 = 0.0, r2 = 0.0;
      for (size_t i = 0; i < y_cb.size(); ++i) {
        const double d = static_cast<double>(y_cb[i]) - static_cast<double>(y_ex[i]);
        ma = std::max(ma, std::fabs(d));
        e2 += d * d;
        r2 += static_cast<double>(y_ex[i]) * static_cast<double>(y_ex[i]);
      }
      const double rl2 = std::sqrt(e2 / std::max(r2, 1e-12));
      check_report("BF16 native cuBLAS R_16BF vs exact", ma < 5e-2 && rl2 < 5e-3, ma, rl2);
      cudaFree(d_wbf); cudaFree(d_xbf); cudaFree(d_y_cb); cudaFree(d_y_ex);
    }
    cublas_destroy(cb);

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_lg); cudaFree(d_bv); cudaFree(d_bi);
    cudaFree(d_mv_ref); cudaFree(d_mv_f); cudaFree(d_am_ref); cudaFree(d_am_f); cudaFree(d_q8x);
  }

  // 3b. Standard GGUF Routed Expert (Q8_0 exact + dp4a & BF16) Up + clamped_relu2_counted + Down
  {
    constexpr int R_m = 4, K_m = 256, M_m = 128;
    uint32_t rng = 0x9E3779B9u;
    std::vector<float> h_x(R_m * K_m), h_cw(R_m);
    std::vector<int32_t> h_crow(R_m);
    for (auto& v : h_x) v = lcg(rng) * 0.5f;
    for (int i = 0; i < R_m; ++i) { h_crow[i] = i; h_cw[i] = 0.5f + 0.1f * i; }
    const int32_t h_starts[2] = {0, R_m};
    const int nb = K_m >> 5;
    std::vector<uint8_t> h_wq8(static_cast<size_t>(M_m) * nb * 34);
    const uint16_t d_f16 = __half_as_ushort(__float2half(0.02f));
    for (int r = 0; r < M_m; ++r) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* blk = h_wq8.data() + (static_cast<size_t>(r) * nb + b) * 34;
        std::memcpy(blk, &d_f16, 2);
        for (int k = 2; k < 34; ++k) {
          rng = rng * 1664525u + 1013904223u;
          blk[k] = static_cast<uint8_t>(static_cast<int8_t>((rng >> 24) & 0x7Fu) - 64);
        }
      }
    }
    std::vector<float> ref(R_m * M_m, 0.0f);
    const float df = __half2float(__ushort_as_half(d_f16));
    for (int r = 0; r < R_m; ++r) {
      for (int m = 0; m < M_m; ++m) {
        double acc = 0.0;
        const uint8_t* wrow = h_wq8.data() + static_cast<size_t>(m) * nb * 34;
        for (int b = 0; b < nb; ++b) {
          for (int k = 0; k < 32; ++k) {
            const int8_t q = static_cast<int8_t>(wrow[b * 34 + 2 + k]);
            acc += static_cast<double>(df * q) * static_cast<double>(h_x[r * K_m + b * 32 + k]);
          }
        }
        ref[r * M_m + m] = static_cast<float>(acc);
      }
    }
    uint8_t* d_wq8 = nullptr;
    float *d_x = nullptr, *d_ex = nullptr, *d_dp = nullptr, *d_cw = nullptr;
    int32_t *d_st = nullptr, *d_cr = nullptr;
    uint64_t* d_ptr = nullptr;
    void* d_xq = nullptr;
    VX_CK(cudaMalloc(&d_wq8, h_wq8.size()));
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ex, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_dp, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_cw, R_m * sizeof(float)));
    VX_CK(cudaMalloc(&d_st, 2 * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_cr, R_m * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_ptr, sizeof(uint64_t)));
    VX_CK(cudaMalloc(&d_xq, static_cast<size_t>(R_m) * nb * 36));
    const uint64_t pw = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_wq8));
    VX_CK(cudaMemcpyAsync(d_wq8, h_wq8.data(), h_wq8.size(), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cw, h_cw.data(), R_m * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st, h_starts, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cr, h_crow.data(), R_m * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_ptr, &pw, sizeof(uint64_t), cudaMemcpyHostToDevice, s));

    launch_m5_moe_q8_quant_act(d_x, d_xq, R_m, K_m, false, 0.0f, s);
    launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::Q8_0), 1, K_m, M_m, true, d_ptr, d_st, d_cr, d_x, nullptr, d_ex, s);
    launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::Q8_0), 1, K_m, M_m, false, d_ptr, d_st, d_cr, d_x, d_xq, d_dp, s);

    std::vector<float> o_ex(ref.size()), o_dp(ref.size());
    VX_CK(cudaMemcpyAsync(o_ex.data(), d_ex, o_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_dp.data(), d_dp, o_dp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double ma_e = 0.0, ma_d = 0.0, e2_d = 0.0, r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      ma_e = std::max(ma_e, std::fabs(static_cast<double>(o_ex[i]) - static_cast<double>(ref[i])));
      const double dd = static_cast<double>(o_dp[i]) - static_cast<double>(ref[i]);
      ma_d = std::max(ma_d, std::fabs(dd));
      e2_d += dd * dd;
      r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rl2_d = std::sqrt(e2_d / std::max(r2, 1e-12));
    check_report("Std MoE Q8_0 Up exact vs CPU", ma_e < 1e-4, ma_e, 0.0);
    check_report("Std MoE Q8_0 Up dp4a vs CPU", rl2_d < 2e-2, ma_d, rl2_d);
    cudaFree(d_wq8); cudaFree(d_x); cudaFree(d_ex); cudaFree(d_dp);
    cudaFree(d_cw); cudaFree(d_st); cudaFree(d_cr); cudaFree(d_ptr); cudaFree(d_xq);
  }

  // 3b. Native MXFP4 Grouped MoE Up (exact FP32 + dp4a INT8) vs CPU reference
  {
    constexpr int K_m = 256, M_m = 64, R_m = 2;
    const int nb = K_m >> 5;
    uint32_t rng = 0x39BEEF11u;
    std::vector<uint8_t> h_wmx(static_cast<size_t>(M_m) * nb * 17);
    std::vector<float> h_wf(static_cast<size_t>(M_m) * K_m);
    for (int m = 0; m < M_m; ++m) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* bp = h_wmx.data() + (static_cast<size_t>(m) * nb + b) * 17;
        bp[0] = static_cast<uint8_t>(124 + ((m + b) & 5));
        for (int j = 0; j < 16; ++j) {
          rng = rng * 1664525u + 1013904223u;
          bp[1 + j] = static_cast<uint8_t>(rng >> 24);
        }
        vx::quant::nvfp::dequant_block_mxfp4(bp, h_wf.data() + static_cast<size_t>(m) * K_m + b * 32);
      }
    }
    std::vector<float> h_x(static_cast<size_t>(R_m) * K_m);
    for (auto& v : h_x) v = lcg(rng);
    std::vector<float> ref(static_cast<size_t>(R_m) * M_m, 0.0f);
    for (int r = 0; r < R_m; ++r) {
      for (int m = 0; m < M_m; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K_m; ++k) acc += static_cast<double>(h_wf[m * K_m + k]) * h_x[r * K_m + k];
        ref[r * M_m + m] = static_cast<float>(acc);
      }
    }
    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_ex = nullptr, *d_dp = nullptr;
    int32_t *d_st = nullptr, *d_cr = nullptr;
    uint64_t* d_ptr = nullptr;
    void* d_xq = nullptr;
    const int32_t h_st[2] = {0, R_m};
    const int32_t h_cr[R_m] = {0, 1};
    VX_CK(cudaMalloc(&d_w, h_wmx.size()));
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ex, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_dp, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_st, 2 * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_cr, R_m * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_ptr, sizeof(uint64_t)));
    VX_CK(cudaMalloc(&d_xq, static_cast<size_t>(R_m) * nb * 36));
    const uint64_t pw = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_w));
    VX_CK(cudaMemcpyAsync(d_w, h_wmx.data(), h_wmx.size(), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st, h_st, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cr, h_cr, R_m * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_ptr, &pw, sizeof(uint64_t), cudaMemcpyHostToDevice, s));
    launch_m5_moe_q8_quant_act(d_x, d_xq, R_m, K_m, false, 0.0f, s);
    launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::MXFP4), 1, K_m, M_m, true, d_ptr, d_st, d_cr, d_x, nullptr, d_ex, s);
    launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::MXFP4), 1, K_m, M_m, false, d_ptr, d_st, d_cr, d_x, d_xq, d_dp, s);
    std::vector<float> o_ex(ref.size()), o_dp(ref.size());
    VX_CK(cudaMemcpyAsync(o_ex.data(), d_ex, o_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_dp.data(), d_dp, o_dp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double ma_e = 0.0, ma_d = 0.0, e2_d = 0.0, r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      ma_e = std::max(ma_e, std::fabs(static_cast<double>(o_ex[i]) - static_cast<double>(ref[i])));
      const double dd = static_cast<double>(o_dp[i]) - static_cast<double>(ref[i]);
      ma_d = std::max(ma_d, std::fabs(dd));
      e2_d += dd * dd;
      r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rl2_d = std::sqrt(e2_d / std::max(r2, 1e-12));
    check_report("Std MoE MXFP4 Up exact vs CPU", ma_e < 1e-4, ma_e, 0.0);
    check_report("Std MoE MXFP4 Up dp4a vs CPU", rl2_d < 2e-2, ma_d, rl2_d);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_ex); cudaFree(d_dp);
    cudaFree(d_st); cudaFree(d_cr); cudaFree(d_ptr); cudaFree(d_xq);
  }

  // 3c. 16-cell vs 4-cell grouped MXFP4 INT8 MoE kernels: every output bit must match. Group sizes 37 and 3 leave tails.
  // The tc cases compare the tensor-core kernel with the 16-cell one. It adds in another order, so scales are 1 or 2 and
  // every sum is an exact integer below 2^24.
  if (!m5_moe_grp16_enabled()) {
    std::printf("skip  mistral5-ampere MoE grp16 checks (VX_M5_MOE_GRP=4)\n");
  } else {
    constexpr int kNg = 2, kCells = 40;
    const int32_t h_st[kNg + 1] = {0, 37, kCells};
    std::vector<int32_t> h_cr(kCells);
    std::vector<float> h_cw(kCells);
    // A permutation: distinct input rows for Up, distinct output rows for the atomic Down (one add per element).
    for (int i = 0; i < kCells; ++i) { h_cr[i] = (i * 7 + 3) % kCells; h_cw[i] = 0.5f + 0.01f * i; }
    const struct { const char* name; int K, M; bool down, atomic, tc; } cases[5] = {
        {"MoE grp16 up", 768, 4096, false, false, false},
        {"MoE grp16 down", 4096, 768, true, false, false},
        {"MoE grp16 down-atomic", 4096, 768, true, true, false},
        {"MoE tc up", 768, 4096, false, false, true},
        {"MoE tc down-atomic", 4096, 768, true, true, true}};
    uint32_t rng = 0x6B1D4C2Fu;
    for (const auto& c : cases) {
      if (c.tc && !m5_moe_tc_enabled()) {
        std::printf("skip  mistral5-ampere %s (VX_M5_MOE_TC=0)\n", c.name);
        continue;
      }
      const int nb = c.K >> 5;
      const size_t exp_bytes = static_cast<size_t>(c.M) * nb * 17;
      const size_t n_out = static_cast<size_t>(kCells) * c.M;
      std::vector<uint8_t> h_w(exp_bytes * kNg);
      for (size_t b = 0; b < h_w.size() / 17; ++b) {
        uint8_t* bp = h_w.data() + b * 17;
        bp[0] = static_cast<uint8_t>(c.tc ? 128 + (b & 1) : 124 + (b & 5));
        for (int j = 1; j < 17; ++j) {
          rng = rng * 1664525u + 1013904223u;
          bp[j] = static_cast<uint8_t>(rng >> 24);
        }
      }
      std::vector<float> h_x(static_cast<size_t>(kCells) * c.K);
      for (auto& v : h_x) v = lcg(rng);
      uint8_t* d_w = nullptr;
      float *d_x = nullptr, *d_cw = nullptr, *d_out = nullptr;
      int32_t *d_st = nullptr, *d_cr = nullptr;
      uint64_t* d_ptr = nullptr;
      void* d_xq = nullptr;
      VX_CK(cudaMalloc(&d_w, h_w.size()));
      VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_cw, kCells * sizeof(float)));
      VX_CK(cudaMalloc(&d_out, n_out * sizeof(float)));
      VX_CK(cudaMalloc(&d_st, sizeof(h_st)));
      VX_CK(cudaMalloc(&d_cr, kCells * sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_ptr, kNg * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&d_xq, static_cast<size_t>(kCells) * nb * sizeof(M5Q8Act32)));
      const uint64_t w0 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_w));
      const uint64_t h_ptr[kNg] = {w0, w0 + exp_bytes};
      VX_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_cw, h_cw.data(), kCells * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_st, h_st, sizeof(h_st), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_cr, h_cr.data(), kCells * sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_ptr, h_ptr, sizeof(h_ptr), cudaMemcpyHostToDevice, s));
      std::vector<M5Q8Act32> h_xq(c.tc ? static_cast<size_t>(kCells) * nb : 0);
      for (auto& a : h_xq) {
        a.d = 1.0f;
        for (auto& q : a.q) {
          uint32_t v = 0;
          for (int k = 0; k < 4; ++k) {
            rng = rng * 1664525u + 1013904223u;
            v = (v << 8) | static_cast<uint8_t>(static_cast<int>((rng >> 8) % 255) - 127);
          }
          q = static_cast<int32_t>(v);
        }
      }
      if (c.tc) VX_CK(cudaMemcpyAsync(d_xq, h_xq.data(), h_xq.size() * sizeof(M5Q8Act32), cudaMemcpyHostToDevice, s));
      else launch_m5_moe_q8_quant_act(d_x, d_xq, kCells, c.K, false, 0.0f, s);
      const int stride = c.tc ? 4096 : 0;   // the engine passes the expert width here
      auto run = [&](int n_cells_hint, bool aligned4) {
        VX_CK(cudaMemsetAsync(d_out, 0, n_out * sizeof(float), s));
        if (c.down) {
          launch_m5_moe_std_down(static_cast<uint32_t>(GgmlType::MXFP4), kNg, c.K, c.M, false, c.atomic, d_ptr, d_st, d_cr,
                                 d_cw, d_x, d_xq, d_out, s, nullptr, nullptr, stride, kCells, n_cells_hint, aligned4);
        } else {
          launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::MXFP4), kNg, c.K, c.M, false, d_ptr, d_st, d_cr,
                               d_x, d_xq, d_out, s, nullptr, nullptr, stride, kCells, n_cells_hint, aligned4);
        }
        std::vector<float> o(n_out);
        VX_CK(cudaMemcpyAsync(o.data(), d_out, n_out * sizeof(float), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));
        return o;
      };
      const bool tc_hw = !c.tc || (c.down ? m5_moe_tc_hw_ok<true>() : m5_moe_tc_hw_ok<false>());
      const std::vector<float> o4 = run(c.tc && tc_hw ? kCells : 0, false), o16 = run(kCells, c.tc);
      // Without this, a tc case that fell back to the 16-cell kernel would compare it with itself and pass.
      const bool picked = (c.down ? m5_moe_tc_ok<true, true>(kNg, c.K, c.M, nullptr, nullptr, stride, kCells, true)
                                  : m5_moe_tc_ok<false, false>(kNg, c.K, c.M, nullptr, nullptr, stride, kCells, true));
      const bool dispatch_ok = !c.tc || (tc_hw ? picked : !picked);
      bool same = dispatch_ok && std::memcmp(o4.data(), o16.data(), n_out * sizeof(float)) == 0;
      double ma = 0.0, e2 = 0.0, r2 = 0.0;
      for (size_t i = 0; i < n_out; ++i) {
        if (!std::isfinite(o4[i]) || !std::isfinite(o16[i])) same = false;
        const double dd = static_cast<double>(o16[i]) - static_cast<double>(o4[i]);
        ma = std::max(ma, std::fabs(dd));
        e2 += dd * dd;
        r2 += static_cast<double>(o4[i]) * static_cast<double>(o4[i]);
      }
      // r2 > 0 rejects a pair of all-zero outputs, which would match without testing anything.
      const std::string lbl = (c.tc && !tc_hw) ? (std::string(c.name) + " (sm_<75 dp4a fallback)") : std::string(c.name);
      check_report(lbl.c_str(), same && r2 > 0.0, ma, std::sqrt(e2 / std::max(r2, 1e-12)));
      cudaFree(d_w); cudaFree(d_x); cudaFree(d_cw); cudaFree(d_out);
      cudaFree(d_st); cudaFree(d_cr); cudaFree(d_ptr); cudaFree(d_xq);
    }
  }

  // 4. Deterministic DSA Top-K (kv_len=3000, topk=2048, idx_H=4, idx_D=128)
  {
    constexpr int kv_len = 3000;
    constexpr int topk = 2048;
    constexpr int idx_H = 4;
    constexpr int idx_D = 128;
    uint32_t rng = 0x55AA33CCu;
    std::vector<float> h_q(idx_H * idx_D), h_w(idx_H), h_k(kv_len * idx_D);
    for (auto& v : h_q) v = lcg(rng);
    for (auto& v : h_w) v = 0.5f + 0.5f * lcg(rng);
    for (auto& v : h_k) v = lcg(rng);
    // Inject deliberate ties to test lowest-index tie-breaking
    for (int i = 0; i < 16; ++i) {
      std::memcpy(h_k.data() + static_cast<size_t>(100 + i) * idx_D, h_k.data() + 100 * idx_D, idx_D * sizeof(float));
    }

    std::vector<std::pair<float, int32_t>> cpu_sc(kv_len);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_H * idx_D));
    for (int s_idx = 0; s_idx < kv_len; ++s_idx) {
      float tot = 0.0f;
      for (int ih = 0; ih < idx_H; ++ih) {
        float dot = 0.0f;
        for (int d = 0; d < idx_D; ++d) dot += h_q[ih * idx_D + d] * h_k[s_idx * idx_D + d];
        tot += (h_w[ih] * w_scale) * std::max(0.0f, dot);
      }
      cpu_sc[s_idx] = {tot, s_idx};
    }
    std::sort(cpu_sc.begin(), cpu_sc.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    std::vector<int32_t> cpu_top(topk);
    for (int i = 0; i < topk; ++i) cpu_top[i] = cpu_sc[i].second;
    std::sort(cpu_top.begin(), cpu_top.end());

    float *d_q = nullptr, *d_w = nullptr, *d_k = nullptr, *d_sc = nullptr;
    int32_t *d_sid = nullptr, *d_pid = nullptr, *d_out = nullptr;
    const int32_t sid0 = 0, pid0 = kv_len - 1;
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sc, kv_len * sizeof(float)));
    VX_CK(cudaMalloc(&d_sid, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pid, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_out, topk * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sid, &sid0, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pid, &pid0, sizeof(int32_t), cudaMemcpyHostToDevice, s));

    launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, 1, kv_len, 1, 0, idx_H, idx_D, topk, true, d_sc, d_out, s);
    std::vector<int32_t> gpu_top(topk);
    VX_CK(cudaMemcpyAsync(gpu_top.data(), d_out, topk * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    std::vector<int32_t> gpu_sorted = gpu_top;
    std::sort(gpu_sorted.begin(), gpu_sorted.end());
    int mismatches = 0;
    for (int i = 0; i < topk; ++i) {
      if (gpu_sorted[i] != cpu_top[i]) ++mismatches;
    }
    check_report("DSA top-k 3000->2048 deterministic", mismatches == 0, static_cast<double>(mismatches), 0.0);

    // 4b. Verify lowered TC threshold (R=4, kv_len=4200, idx_H=4 & 8) + __match_any_sync radix select vs exact!
    for (int ih_t : {4, 8}) {
      constexpr int R_tc = 4, kv_tc = 4200;
      uint32_t rng2 = 0xD5A04200u ^ static_cast<uint32_t>(ih_t * 37);
      std::vector<float> hq2(R_tc * ih_t * idx_D), hw2(R_tc * ih_t);
      std::vector<__half> hk2(kv_tc * idx_D);
      for (auto& v : hq2) v = lcg(rng2);
      for (auto& v : hw2) v = 0.5f + 0.5f * lcg(rng2);
      for (auto& v : hk2) v = __float2half_rn(lcg(rng2));
      std::vector<int32_t> hsid2(R_tc, 0), hpid2(R_tc);
      for (int r = 0; r < R_tc; ++r) hpid2[r] = kv_tc - R_tc + r;
      float *dq2 = nullptr, *dw2 = nullptr, *dsc2 = nullptr;
      __half* dk2 = nullptr;
      int32_t *dsid2 = nullptr, *dpid2 = nullptr, *do_tc = nullptr, *do_ex = nullptr;
      VX_CK(cudaMalloc(&dq2, hq2.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dw2, hw2.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dk2, hk2.size() * sizeof(__half)));
      VX_CK(cudaMalloc(&dsc2, static_cast<size_t>(R_tc) * kv_tc * sizeof(float)));
      VX_CK(cudaMalloc(&dsid2, R_tc * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dpid2, R_tc * sizeof(int32_t)));
      VX_CK(cudaMalloc(&do_tc, static_cast<size_t>(R_tc) * topk * sizeof(int32_t)));
      VX_CK(cudaMalloc(&do_ex, static_cast<size_t>(R_tc) * topk * sizeof(int32_t)));
      VX_CK(cudaMemcpyAsync(dq2, hq2.data(), hq2.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dw2, hw2.data(), hw2.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dk2, hk2.data(), hk2.size() * sizeof(__half), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dsid2, hsid2.data(), R_tc * sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dpid2, hpid2.data(), R_tc * sizeof(int32_t), cudaMemcpyHostToDevice, s));
      launch_m5_dsa_topk(dq2, dw2, dk2, dsid2, dpid2, R_tc, kv_tc, 1, 0, ih_t, idx_D, topk, false, dsc2, do_tc, s,
                         false, true, kv_tc);
      launch_m5_dsa_topk(dq2, dw2, dk2, dsid2, dpid2, R_tc, kv_tc, 1, 0, ih_t, idx_D, topk, false, dsc2, do_ex, s,
                         true, false, kv_tc);
      std::vector<int32_t> otc(static_cast<size_t>(R_tc) * topk), oex(static_cast<size_t>(R_tc) * topk);
      VX_CK(cudaMemcpyAsync(otc.data(), do_tc, otc.size() * 4, cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(oex.data(), do_ex, oex.size() * 4, cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      // Verify strict uniqueness, valid causal bounds [0..pos_r], and high overlap (>= 99.5%) vs exact FP32!
      int bad_idx = 0, overlap_ok = 1;
      for (int r = 0; r < R_tc; ++r) {
        std::vector<int32_t> a(otc.data() + r * topk, otc.data() + (r + 1) * topk);
        const int32_t* b = oex.data() + r * topk;
        std::sort(a.begin(), a.end());
        for (int i = 0; i < topk; ++i) {
          if (a[i] < 0 || a[i] > hpid2[r]) ++bad_idx;
          if (i > 0 && a[i] == a[i - 1]) ++bad_idx;
        }
        std::vector<uint8_t> mark(kv_tc, 0);
        for (int i = 0; i < topk; ++i) if (b[i] >= 0 && b[i] < kv_tc) mark[b[i]] = 1;
        int hit = 0;
        for (int i = 0; i < topk; ++i) if (a[i] >= 0 && a[i] < kv_tc && mark[a[i]]) ++hit;
        if (hit < topk - 16) overlap_ok = 0;
      }
      const std::string lbl = "DSA TC R=4 kv=4200 idx_H=" + std::to_string(ih_t) + " + match_any radix";
      check_report(lbl.c_str(), bad_idx == 0 && overlap_ok == 1, static_cast<double>(bad_idx), 0.0);
      cudaFree(dq2); cudaFree(dw2); cudaFree(dk2); cudaFree(dsc2);
      cudaFree(dsid2); cudaFree(dpid2); cudaFree(do_tc); cudaFree(do_ex);
    }

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_sc);
    cudaFree(d_sid); cudaFree(d_pid); cudaFree(d_out);
  }

  // 5. Native Ampere Q8_0 Direct INT8 IMMA GEMM (R=37, M=131, K=544 -> odd nb32=17, exercises lead==2 & rem<4!)
  {
    constexpr int R_q = 37, M_q = 131, K_q = 544, split_m = 67;
    constexpr int nb = K_q >> 5;  // 17
    uint32_t rng = 0x11223344u;
    std::vector<uint8_t> h_wq8(static_cast<size_t>(M_q) * nb * 34);
    const uint16_t d_f16 = __half_as_ushort(__float2half(0.015f));
    const float df = __half2float(__ushort_as_half(d_f16));
    for (int m = 0; m < M_q; ++m) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* blk = h_wq8.data() + (static_cast<size_t>(m) * nb + b) * 34;
        std::memcpy(blk, &d_f16, 2);
        for (int k = 2; k < 34; ++k) {
          rng = rng * 1664525u + 1013904223u;
          blk[k] = static_cast<uint8_t>(static_cast<int8_t>((rng >> 24) & 0x7Fu) - 64);
        }
      }
    }
    std::vector<float> h_x(R_q * K_q), h_y0(R_q * M_q);
    for (auto& v : h_x) v = lcg(rng) * 0.6f;
    for (auto& v : h_y0) v = lcg(rng) * 0.3f;

    std::vector<float> ref(R_q * M_q, 0.0f), ref_add(R_q * M_q, 0.0f);
    for (int r = 0; r < R_q; ++r) {
      for (int m = 0; m < M_q; ++m) {
        double acc = 0.0;
        const uint8_t* wrow = h_wq8.data() + static_cast<size_t>(m) * nb * 34;
        for (int b = 0; b < nb; ++b) {
          for (int k = 0; k < 32; ++k) {
            const int8_t q = static_cast<int8_t>(wrow[b * 34 + 2 + k]);
            acc += static_cast<double>(df * q) * static_cast<double>(h_x[r * K_q + b * 32 + k]);
          }
        }
        ref[r * M_q + m] = static_cast<float>(acc);
        ref_add[r * M_q + m] = h_y0[r * M_q + m] + static_cast<float>(acc);
      }
    }

    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_ya = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    void* d_q8x = nullptr;
    VX_CK(cudaMalloc(&d_w, h_wq8.size()));
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_y, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ya, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_y1, static_cast<size_t>(R_q) * split_m * sizeof(float)));
    VX_CK(cudaMalloc(&d_y2, static_cast<size_t>(R_q) * (M_q - split_m) * sizeof(float)));
    VX_CK(cudaMalloc(&d_q8x, static_cast<size_t>(R_q) * nb * 36));
    VX_CK(cudaMemcpyAsync(d_w, h_wq8.data(), h_wq8.size(), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_ya, h_y0.data(), h_y0.size() * sizeof(float), cudaMemcpyHostToDevice, s));

    launch_m5_linear(nullptr, static_cast<uint32_t>(GgmlType::Q8_0), d_w, d_x, d_y, R_q, M_q, K_q, K_q, M_q, false, false, false, d_q8x, s);
    launch_m5_linear(nullptr, static_cast<uint32_t>(GgmlType::Q8_0), d_w, d_x, d_ya, R_q, M_q, K_q, K_q, M_q, true, false, false, d_q8x, s);
    launch_m5_linear_split2(nullptr, static_cast<uint32_t>(GgmlType::Q8_0), d_w, d_x, d_y1, split_m, d_y2, M_q - split_m,
                            R_q, split_m, M_q, K_q, K_q, false, false, d_q8x, s);

    std::vector<float> o_y(ref.size()), o_ya(ref.size()), o_y1(R_q * split_m), o_y2(R_q * (M_q - split_m));
    VX_CK(cudaMemcpyAsync(o_y.data(), d_y, o_y.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_ya.data(), d_ya, o_ya.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_y1.data(), d_y1, o_y1.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_y2.data(), d_y2, o_y2.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    auto cmp_l2 = [](const std::vector<float>& a, const std::vector<float>& b, double& ma, double& rl2) {
      ma = 0.0;
      double e2 = 0.0, r2 = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        ma = std::max(ma, std::fabs(d));
        e2 += d * d;
        r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
      }
      rl2 = std::sqrt(e2 / std::max(r2, 1e-12));
    };
    double ma = 0.0, rl2 = 0.0;
    cmp_l2(o_y, ref, ma, rl2);
    check_report("Dense Q8_0 IMMA GEMM vs CPU", rl2 < 2e-2, ma, rl2);
    cmp_l2(o_ya, ref_add, ma, rl2);
    check_report("Dense Q8_0 IMMA add_to_y vs CPU", rl2 < 2e-2, ma, rl2);
    double max_sp = 0.0;
    for (int r = 0; r < R_q; ++r) {
      for (int m = 0; m < split_m; ++m)
        max_sp = std::max(max_sp, std::fabs(static_cast<double>(o_y1[r * split_m + m] - o_y[r * M_q + m])));
      for (int m = split_m; m < M_q; ++m)
        max_sp = std::max(max_sp, std::fabs(static_cast<double>(o_y2[r * (M_q - split_m) + (m - split_m)] - o_y[r * M_q + m])));
    }
    check_report("Dense Q8_0 IMMA split2 exact match", max_sp < 1e-5, max_sp, 0.0);

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_ya); cudaFree(d_y1); cudaFree(d_y2); cudaFree(d_q8x);
  }

  // 6. Ampere 16x64 TC DSA Prefill Scorer + Radix Select (idx_H=4 Nano & idx_H=8 Flash, R=48, kv_len=2560 -> topk=2048)
  for (int idx_H : {4, 8}) {
    constexpr int R_d = 48, max_ctx = 2560, topk = 2048, idx_D = 128;
    uint32_t rng = 0x778899AAu ^ static_cast<uint32_t>(idx_H * 31);
    std::vector<float> h_q(R_d * idx_H * idx_D), h_w(R_d * idx_H);
    std::vector<__half> h_k(max_ctx * idx_D);
    // Use exact FP16-representable values for Q and K so TC MMA matches FP32 reference without FP16 rounding jitter!
    for (auto& v : h_q) v = __half2float(__float2half_rn(lcg(rng) * 0.5f));
    for (auto& v : h_w) v = 0.25f + 0.5f * std::fabs(lcg(rng));
    for (auto& v : h_k) v = __float2half_rn(lcg(rng) * 0.5f);
    std::vector<int32_t> h_sids(R_d, 0), h_pids(R_d);
    for (int r = 0; r < R_d; ++r) h_pids[r] = max_ctx - R_d + r;  // 2512..2559 (> topk)

    float *d_q = nullptr, *d_w = nullptr, *d_sc = nullptr;
    __half* d_k = nullptr;
    int32_t *d_sid = nullptr, *d_pid = nullptr, *d_out_tc = nullptr, *d_out_ref = nullptr;
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(__half)));
    VX_CK(cudaMalloc(&d_sc, static_cast<size_t>(R_d) * max_ctx * sizeof(float)));
    VX_CK(cudaMalloc(&d_sid, R_d * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pid, R_d * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_out_tc, static_cast<size_t>(R_d) * topk * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_out_ref, static_cast<size_t>(R_d) * topk * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(__half), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sid, h_sids.data(), R_d * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pid, h_pids.data(), R_d * sizeof(int32_t), cudaMemcpyHostToDevice, s));

    launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, R_d, max_ctx, 1, 0, idx_H, idx_D, topk, false, d_sc, d_out_tc, s,
                       false, true, max_ctx);
    launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, R_d, max_ctx, 1, 0, idx_H, idx_D, topk, false, d_sc, d_out_ref, s,
                       true, false, max_ctx);

    std::vector<int32_t> o_tc(R_d * topk), o_ref(R_d * topk);
    VX_CK(cudaMemcpyAsync(o_tc.data(), d_out_tc, o_tc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_ref.data(), d_out_ref, o_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    int mismatch_rows = 0;
    for (int r = 0; r < R_d; ++r) {
      std::vector<int32_t> a(o_tc.begin() + r * topk, o_tc.begin() + (r + 1) * topk);
      std::vector<int32_t> b(o_ref.begin() + r * topk, o_ref.begin() + (r + 1) * topk);
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      int diff = 0;
      for (int i = 0; i < topk; ++i) if (a[i] != b[i]) ++diff;
      if (diff > 2) ++mismatch_rows;  // allow tiny ULP boundary tie tolerance at 1e-6
    }
    check_report(idx_H == 8 ? "DSA 16x64 TC prefill (idx_H=8) vs exact" : "DSA 16x64 TC prefill (idx_H=4) vs exact",
                 mismatch_rows == 0, static_cast<double>(mismatch_rows), 0.0);

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_sc);
    cudaFree(d_sid); cudaFree(d_pid); cudaFree(d_out_tc); cudaFree(d_out_ref);
  }

  // 6b. Split decode DSA scorer vs the single-block kernel (det_mode): selected positions must match in order.
  if (!m5_dsa_split_enabled()) {
    std::printf("skip  mistral5-ampere DSA split / stride checks (VX_M5_DSA_SPLIT=0)\n");
  } else {
    constexpr int idx_H = 4, idx_D = 128, topk = 2048, kMaxLen = 131072;
    uint32_t rng = 0x5D5A5B17u;
    std::vector<float> h_q(idx_H * idx_D), h_w(idx_H), h_k(static_cast<size_t>(kMaxLen) * idx_D);
    for (auto& v : h_q) v = lcg(rng);
    for (auto& v : h_w) v = 0.5f + 0.4f * lcg(rng);
    for (auto& v : h_k) v = lcg(rng);
    // Every third key repeats an earlier one (ties at any rank); at n=2049 the cut also falls inside the zero-score ties.
    for (int p = 3; p < kMaxLen; p += 3) {
      std::copy_n(h_k.begin() + static_cast<ptrdiff_t>(p / 6) * idx_D, idx_D, h_k.begin() + static_cast<ptrdiff_t>(p) * idx_D);
    }
    std::vector<__half> h_k16(h_k.size());
    for (size_t i = 0; i < h_k.size(); ++i) h_k16[i] = __float2half_rn(h_k[i]);

    float *d_q = nullptr, *d_w = nullptr, *d_k32 = nullptr, *d_sc = nullptr;
    __half* d_k16 = nullptr;
    int32_t *d_sid = nullptr, *d_pid = nullptr, *d_new = nullptr, *d_ref = nullptr;
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_k32, h_k.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_k16, h_k16.size() * sizeof(__half)));
    VX_CK(cudaMalloc(&d_sc, static_cast<size_t>(kMaxLen) * sizeof(float)));
    VX_CK(cudaMalloc(&d_sid, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pid, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_new, topk * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_ref, topk * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_k32, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_k16, h_k16.data(), h_k16.size() * sizeof(__half), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemsetAsync(d_sid, 0, sizeof(int32_t), s));
    for (int len : {2049, 4096, 33593, kMaxLen}) {
      for (bool f32 : {false, true}) {
        const int32_t pid = len - 1;
        const void* d_k = f32 ? static_cast<const void*>(d_k32) : static_cast<const void*>(d_k16);
        VX_CK(cudaMemcpyAsync(d_pid, &pid, sizeof(int32_t), cudaMemcpyHostToDevice, s));
        // Different poison per output (and stale scores wiped) so a kernel that writes nothing cannot pass.
        VX_CK(cudaMemsetAsync(d_new, 0xFF, topk * sizeof(int32_t), s));
        VX_CK(cudaMemsetAsync(d_ref, 0xFE, topk * sizeof(int32_t), s));
        VX_CK(cudaMemsetAsync(d_sc, 0, static_cast<size_t>(kMaxLen) * sizeof(float), s));
        launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, 1, kMaxLen, 1, 0, idx_H, idx_D, topk, f32, d_sc, d_new, s,
                           false, false, len);
        VX_CK(cudaMemsetAsync(d_sc, 0, static_cast<size_t>(kMaxLen) * sizeof(float), s));
        launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, 1, kMaxLen, 1, 0, idx_H, idx_D, topk, f32, d_sc, d_ref, s,
                           true, false, len);
        std::vector<int32_t> o_new(topk), o_ref(topk);
        VX_CK(cudaMemcpyAsync(o_new.data(), d_new, topk * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(o_ref.data(), d_ref, topk * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));
        int diff = 0;
        for (int i = 0; i < topk; ++i) diff += (o_new[i] != o_ref[i]) ? 1 : 0;
        const std::string lbl = "DSA split n=" + std::to_string(len) + (f32 ? " FP32" : " FP16");
        check_report(lbl.c_str(), diff == 0, static_cast<double>(diff), 0.0);
      }
    }
    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k32); cudaFree(d_k16); cudaFree(d_sc);
    cudaFree(d_sid); cudaFree(d_pid); cudaFree(d_new); cudaFree(d_ref);
  }

  // 6c. TC prefill scorer with the compact score stride vs the same kernel with the max_ctx stride.
  if (m5_dsa_split_enabled()) {
    constexpr int R_s = 48, max_ctx = 65536, kv_len = 4096, idx_H = 4, idx_D = 128, topk = 2048;
    uint32_t rng = 0x57A1DE5u;
    std::vector<float> h_q(R_s * idx_H * idx_D), h_w(R_s * idx_H);
    std::vector<__half> h_k(static_cast<size_t>(kv_len) * idx_D);
    for (auto& v : h_q) v = lcg(rng);
    for (auto& v : h_w) v = 0.5f + 0.4f * lcg(rng);
    for (auto& v : h_k) v = __float2half_rn(lcg(rng));
    std::vector<int32_t> h_pid(R_s);
    for (int r = 0; r < R_s; ++r) h_pid[static_cast<size_t>(r)] = kv_len - R_s + r;
    const int stride = m5_dsa_prefill_score_stride(R_s, max_ctx, idx_H, idx_D, false, false, true, kv_len);

    float *d_q = nullptr, *d_w = nullptr, *d_sc = nullptr;
    __half* d_k = nullptr;
    int32_t *d_sid = nullptr, *d_pid = nullptr, *d_new = nullptr, *d_ref = nullptr;
    const size_t out_n = static_cast<size_t>(R_s) * topk;
    const size_t sc_b = static_cast<size_t>(R_s) * max_ctx * sizeof(float);
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(__half)));
    VX_CK(cudaMalloc(&d_sc, sc_b));
    VX_CK(cudaMalloc(&d_sid, R_s * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pid, R_s * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_new, out_n * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_ref, out_n * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(__half), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pid, h_pid.data(), R_s * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemsetAsync(d_sid, 0, R_s * sizeof(int32_t), s));
    VX_CK(cudaMemsetAsync(d_new, 0xFF, out_n * sizeof(int32_t), s));
    VX_CK(cudaMemsetAsync(d_ref, 0xFE, out_n * sizeof(int32_t), s));
    VX_CK(cudaMemsetAsync(d_sc, 0, sc_b, s));
    launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, R_s, max_ctx, 1, 0, idx_H, idx_D, topk, false, d_sc, d_new, s,
                       false, true, kv_len, stride);
    VX_CK(cudaMemsetAsync(d_sc, 0, sc_b, s));
    launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, R_s, max_ctx, 1, 0, idx_H, idx_D, topk, false, d_sc, d_ref, s,
                       false, true, kv_len);
    std::vector<int32_t> o_new(out_n), o_ref(out_n);
    VX_CK(cudaMemcpyAsync(o_new.data(), d_new, out_n * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_ref.data(), d_ref, out_n * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    int diff = 0;
    for (size_t i = 0; i < out_n; ++i) diff += (o_new[i] != o_ref[i]) ? 1 : 0;
    check_report("DSA stride 4096 vs max_ctx 65536 R=48", stride == kv_len && diff == 0, static_cast<double>(diff), 0.0);
    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_sc);
    cudaFree(d_sid); cudaFree(d_pid); cudaFree(d_new); cudaFree(d_ref);
  }

  // 6d. Split decode DSA selection vs the single-block kernel (det_mode), with the production 1M row stride.
  if (!m5_dsa_split_enabled() || !m5_dsa_select_split_enabled()) {
    std::printf("skip  mistral5-ampere DSA select checks (split switched off)\n");
  } else {
    constexpr int idx_H = 4, idx_D = 128, topk = 2048, kBase = 131072, kCap = 1048576, kRows = 4;
    constexpr size_t sc_n = static_cast<size_t>(kRows) * (static_cast<size_t>(kCap) + kSelRow);
    constexpr size_t out_n = static_cast<size_t>(kRows) * topk;
    uint32_t rng = 0x3C6EF372u;
    std::vector<float> h_q(kRows * idx_H * idx_D), h_w(kRows * idx_H);
    std::vector<__half> h_k(static_cast<size_t>(kBase) * idx_D);
    for (auto& v : h_q) v = lcg(rng);
    for (auto& v : h_w) v = 0.5f + 0.4f * lcg(rng);
    for (auto& v : h_k) v = __float2half_rn(lcg(rng));
    for (int p = 3; p < kBase; p += 3) {  // ties, as in 6b
      std::copy_n(h_k.begin() + static_cast<ptrdiff_t>(p / 6) * idx_D, idx_D, h_k.begin() + static_cast<ptrdiff_t>(p) * idx_D);
    }
    float *d_q = nullptr, *d_w = nullptr, *d_sc = nullptr;
    __half* d_k = nullptr;
    int32_t *d_sid = nullptr, *d_pid = nullptr, *d_new = nullptr, *d_ref = nullptr;
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_k, static_cast<size_t>(kCap) * idx_D * sizeof(__half)));
    VX_CK(cudaMalloc(&d_sc, sc_n * sizeof(float)));
    VX_CK(cudaMalloc(&d_sid, kRows * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pid, kRows * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_new, out_n * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_ref, out_n * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    for (size_t i = 0; i < kCap / kBase; ++i) {  // the 128K keys repeated 8 times fill the 1M pool
      VX_CK(cudaMemcpyAsync(d_k + i * h_k.size(), h_k.data(), h_k.size() * sizeof(__half), cudaMemcpyHostToDevice, s));
    }
    VX_CK(cudaMemsetAsync(d_sid, 0, kRows * sizeof(int32_t), s));

    auto set_lens = [&](const std::vector<int>& lens) {
      std::vector<int32_t> pid;
      for (int n : lens) pid.push_back(n - 1);
      VX_CK(cudaMemcpyAsync(d_pid, pid.data(), pid.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaStreamSynchronize(s));
    };
    auto launch = [&](int R, int32_t* out, bool det, bool prefill, int max_len, size_t floats) {
      launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, R, kCap, 1, 0, idx_H, idx_D, topk, false, d_sc, out, s,
                         det, prefill, max_len, 0, floats);
    };
    // Also checks which path ran: only the split selection writes behind the R score rows.
    auto check = [&](const std::string& name, const std::vector<int>& lens, int max_len, bool prefill = false) {
      const int R = static_cast<int>(lens.size());
      set_lens(lens);
      VX_CK(cudaMemsetAsync(d_new, 0xFF, out_n * sizeof(int32_t), s));
      VX_CK(cudaMemsetAsync(d_ref, 0xFE, out_n * sizeof(int32_t), s));
      VX_CK(cudaMemsetAsync(d_sc, 0, sc_n * sizeof(float), s));
      launch(R, d_new, false, prefill, max_len, sc_n);
      std::vector<uint32_t> ws(static_cast<size_t>(R) * kSelRow);
      VX_CK(cudaMemcpyAsync(ws.data(), d_sc + static_cast<size_t>(R) * kCap, ws.size() * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      launch(R, d_ref, true, false, max_len, 0);
      std::vector<int32_t> o_new(out_n), o_ref(out_n);
      VX_CK(cudaMemcpyAsync(o_new.data(), d_new, out_n * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_ref.data(), d_ref, out_n * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      int diff = 0;
      for (size_t i = 0; i < static_cast<size_t>(R) * topk; ++i) {  // a row of at most topk positions stays untouched
        diff += o_new[i] != (lens[i / topk] > topk ? o_ref[i] : -1);
      }
      const bool split_ran = std::any_of(ws.begin(), ws.end(), [](uint32_t v) { return v != 0u; });
      check_report(name.c_str(), diff == 0 && split_ran != prefill, static_cast<double>(diff), 0.0);
      return o_new;
    };
    const int lens[] = {16384, 33593, kBase, kCap};
    for (int n : lens) check("DSA select n=" + std::to_string(n), {n}, n);
    check("DSA select rows", {kBase - 3, kBase - 2, kBase - 1, kBase}, 0);  // max_kv_len 0 = CUDA graph path
    check("DSA select short", {topk, kBase}, kBase);
    check("DSA select prefill", {kBase}, kBase, true);

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    VX_CK(cudaEventCreate(&e0));
    VX_CK(cudaEventCreate(&e1));
    for (int n : lens) {
      set_lens({n - 2, n - 1, n});
      float med[2] = {};
      for (int split = 0; split < 2; ++split) {
        std::vector<float> ms;
        for (int i = 0; i < 25; ++i) {
          float t = 0.0f;
          VX_CK(cudaEventRecord(e0, s));
          launch(3, d_new, false, false, n, split ? sc_n : 0);
          VX_CK(cudaEventRecord(e1, s));
          VX_CK(cudaEventSynchronize(e1));
          VX_CK(cudaEventElapsedTime(&t, e0, e1));
          if (i >= 5) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        med[split] = 500.0f * (ms[9] + ms[10]);  // median of 20, ms -> us
      }
      std::printf("time  mistral5-ampere DSA select n=%d R=3 single=%.1f split=%.1f\n", n, med[0], med[1]);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    VX_CK(cudaMemsetAsync(d_w, 0, h_w.size() * sizeof(float), s));  // every score 0: the first topk positions win
    const std::vector<int32_t> tie = check("DSA select ties", {kBase}, kBase);
    int off = 0;
    for (int i = 0; i < topk; ++i) off += tie[static_cast<size_t>(i)] != i;
    check_report("DSA select ties order", off == 0, static_cast<double>(off), 0.0);
    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_sc);
    cudaFree(d_sid); cudaFree(d_pid); cudaFree(d_new); cudaFree(d_ref);
  }

  // 7. Fused WideRes Write + [Dual]Read + RMSNorm (D=3072 Nano, D=5632 Flash, D=1024 generic)
  for (int D_wr : {3072, 5632, 1024}) {
    constexpr int R_wr = 5;
    uint32_t rng = 0x31415926u + static_cast<uint32_t>(D_wr);
    std::vector<float> h_st(R_wr * 3 * D_wr), h_u1(R_wr * D_wr), h_u2(R_wr * D_wr), h_nwa(D_wr), h_nwb(D_wr);
    for (auto& v : h_st) v = lcg(rng);
    for (auto& v : h_u1) v = lcg(rng) * 0.5f;
    for (auto& v : h_u2) v = lcg(rng) * 0.5f;
    for (auto& v : h_nwa) v = 0.7f + 0.3f * lcg(rng);
    for (auto& v : h_nwb) v = 0.7f + 0.3f * lcg(rng);

    float *d_st_ref = nullptr, *d_st_f = nullptr, *d_u1 = nullptr, *d_u2 = nullptr, *d_nwa = nullptr, *d_nwb = nullptr;
    float *d_oa_ref = nullptr, *d_ob_ref = nullptr, *d_oa_f = nullptr, *d_ob_f = nullptr;
    VX_CK(cudaMalloc(&d_st_ref, h_st.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_st_f, h_st.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_u1, h_u1.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_u2, h_u2.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_nwa, D_wr * sizeof(float)));
    VX_CK(cudaMalloc(&d_nwb, D_wr * sizeof(float)));
    VX_CK(cudaMalloc(&d_oa_ref, h_u1.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ob_ref, h_u1.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_oa_f, h_u1.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ob_f, h_u1.size() * sizeof(float)));
    VX_CK(cudaMemcpyAsync(d_st_ref, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st_f, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_u1, h_u1.data(), h_u1.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_u2, h_u2.data(), h_u2.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_nwa, h_nwa.data(), D_wr * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_nwb, h_nwb.data(), D_wr * sizeof(float), cudaMemcpyHostToDevice, s));

    // Single read
    launch_m5_wide_res_write(d_st_ref, 0.9f, 0.8f, 0.7f, 0.3f, 0.4f, 0.5f, d_u1, d_u2, R_wr, D_wr, s);
    launch_m5_wide_res_read_rmsnorm(d_st_ref, 0.5f, 0.3f, 0.2f, d_nwa, 1e-5f, d_oa_ref, R_wr, D_wr, s);
    launch_m5_wide_res_write_read_rmsnorm(d_st_f, 0.9f, 0.8f, 0.7f, 0.3f, 0.4f, 0.5f, d_u1, d_u2,
                                          0.5f, 0.3f, 0.2f, d_nwa, 1e-5f, d_oa_f, R_wr, D_wr, s);

    std::vector<float> a_ref(h_u1.size()), a_f(h_u1.size()), st_ref(h_st.size()), st_f(h_st.size());
    VX_CK(cudaMemcpyAsync(a_ref.data(), d_oa_ref, a_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(a_f.data(), d_oa_f, a_f.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(st_ref.data(), d_st_ref, st_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(st_f.data(), d_st_f, st_f.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double ma = 0.0;
    for (size_t i = 0; i < a_ref.size(); ++i) ma = std::max(ma, std::fabs(static_cast<double>(a_f[i] - a_ref[i])));
    for (size_t i = 0; i < st_ref.size(); ++i) ma = std::max(ma, std::fabs(static_cast<double>(st_f[i] - st_ref[i])));
    const char* wr_lbl1 = (D_wr == 3072) ? "Fused WideRes Write+Read (D=3072)"
                        : (D_wr == 5632) ? "Fused WideRes Write+Read (D=5632)"
                                         : "Fused WideRes Write+Read (D=1024)";
    check_report(wr_lbl1, ma < 1e-5, ma, 0.0);

    // Dual read
    VX_CK(cudaMemcpyAsync(d_st_ref, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st_f, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    launch_m5_wide_res_write(d_st_ref, 0.9f, 0.8f, 0.7f, 0.3f, 0.4f, 0.5f, d_u1, nullptr, R_wr, D_wr, s);
    launch_m5_wide_res_dual_read_rmsnorm(d_st_ref, 0.5f, 0.3f, 0.2f, d_nwa, 0.2f, 0.5f, 0.3f, d_nwb,
                                         1e-5f, d_oa_ref, d_ob_ref, R_wr, D_wr, s);
    launch_m5_wide_res_write_dual_read_rmsnorm(d_st_f, 0.9f, 0.8f, 0.7f, 0.3f, 0.4f, 0.5f, d_u1, nullptr,
                                               0.5f, 0.3f, 0.2f, d_nwa, 0.2f, 0.5f, 0.3f, d_nwb,
                                               1e-5f, d_oa_f, d_ob_f, R_wr, D_wr, s);
    std::vector<float> b_ref(h_u1.size()), b_f(h_u1.size());
    VX_CK(cudaMemcpyAsync(a_ref.data(), d_oa_ref, a_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(a_f.data(), d_oa_f, a_f.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(b_ref.data(), d_ob_ref, b_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(b_f.data(), d_ob_f, b_f.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double mab = 0.0;
    for (size_t i = 0; i < a_ref.size(); ++i) {
      mab = std::max(mab, std::fabs(static_cast<double>(a_f[i] - a_ref[i])));
      mab = std::max(mab, std::fabs(static_cast<double>(b_f[i] - b_ref[i])));
    }
    const char* wr_lbl2 = (D_wr == 3072) ? "Fused WideRes Write+DualRead (D=3072)"
                        : (D_wr == 5632) ? "Fused WideRes Write+DualRead (D=5632)"
                                         : "Fused WideRes Write+DualRead (D=1024)";
    check_report(wr_lbl2, mab < 1e-5, mab, 0.0);

    cudaFree(d_st_ref); cudaFree(d_st_f); cudaFree(d_u1); cudaFree(d_u2); cudaFree(d_nwa); cudaFree(d_nwb);
    cudaFree(d_oa_ref); cudaFree(d_ob_ref); cudaFree(d_oa_f); cudaFree(d_ob_f);
  }

  // 8. GPU Logit Penalties + Masked Argmax + 3-Pass Radix Top-K (including all-masked & ties)
  {
    constexpr int R_t = 3, V_l = 4096, v0 = 128, K_req = 16;
    constexpr int mask_stride = (v0 + V_l + 31) / 32;
    uint32_t rng = 0xDEADBEEFu;
    std::vector<float> h_lg(R_t * V_l);
    for (auto& v : h_lg) v = lcg(rng) * 8.0f;
    // Deliberate ties on row 0
    h_lg[50] = 9.5f; h_lg[100] = 9.5f; h_lg[200] = 9.5f;

    std::vector<uint32_t> h_mask(R_t * mask_stride, 0u);
    auto set_bit = [&](int r, int gid) { h_mask[r * mask_stride + (gid >> 5)] |= (1u << (gid & 31)); };
    // Row 0: every 3rd token allowed + tied tokens 50,100,200
    for (int i = 0; i < V_l; ++i) if ((i % 3) == 0 || i == 50 || i == 100 || i == 200) set_bit(0, v0 + i);
    // Row 1: only 5 tokens allowed (exercises total_valid <= K_req fast path!)
    for (int i : {7, 99, 512, 1024, 4095}) set_bit(1, v0 + i);
    // Row 2: 0 tokens allowed (exercises all-masked -> -1 / cnt==0 path!)

    std::vector<M5PenaltyDesc> h_pen(R_t);
    h_pen[0].n = 2;
    h_pen[0].repeat_penalty = 1.25f;
    h_pen[0].presence_penalty = 0.5f;
    h_pen[0].frequency_penalty = 0.2f;
    h_pen[0].ids[0] = v0 + 50; h_pen[0].cnts[0] = 2;
    h_pen[0].ids[1] = v0 + 200; h_pen[0].cnts[1] = 1;

    // CPU reference
    std::vector<float> cpu_lg = h_lg;
    for (int r = 0; r < R_t; ++r) {
      for (int t = 0; t < h_pen[r].n; ++t) {
        const int loc = h_pen[r].ids[t] - v0;
        if (loc >= 0 && loc < V_l) {
          float& v = cpu_lg[r * V_l + loc];
          v = (v > 0.0f) ? (v / h_pen[r].repeat_penalty) : (v * h_pen[r].repeat_penalty);
          v -= static_cast<float>(h_pen[r].cnts[t]) * h_pen[r].frequency_penalty + h_pen[r].presence_penalty;
        }
      }
    }

    float *d_lg = nullptr, *d_mv = nullptr, *d_tkv = nullptr;
    int32_t *d_am = nullptr, *d_tki = nullptr, *d_tkc = nullptr;
    uint32_t* d_mask = nullptr;
    M5PenaltyDesc* d_pen = nullptr;
    VX_CK(cudaMalloc(&d_lg, h_lg.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_mv, R_t * sizeof(float)));
    VX_CK(cudaMalloc(&d_am, R_t * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_tkv, R_t * K_req * sizeof(float)));
    VX_CK(cudaMalloc(&d_tki, R_t * K_req * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_tkc, R_t * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint32_t)));
    VX_CK(cudaMalloc(&d_pen, R_t * sizeof(M5PenaltyDesc)));
    VX_CK(cudaMemcpyAsync(d_lg, h_lg.data(), h_lg.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pen, h_pen.data(), R_t * sizeof(M5PenaltyDesc), cudaMemcpyHostToDevice, s));

    launch_m5_apply_logit_penalties(d_lg, R_t, V_l, v0, d_pen, s);
    launch_m5_argmax(d_lg, R_t, V_l, v0, d_mv, d_am, s, d_mask, mask_stride);
    launch_m5_logits_topk(d_lg, R_t, V_l, v0, K_req, d_mask, mask_stride, d_tkv, d_tki, d_tkc, s);

    std::vector<float> o_mv(R_t), o_tkv(R_t * K_req);
    std::vector<int32_t> o_am(R_t), o_tki(R_t * K_req), o_tkc(R_t);
    VX_CK(cudaMemcpyAsync(o_mv.data(), d_mv, R_t * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_am.data(), d_am, R_t * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_tkv.data(), d_tkv, o_tkv.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_tki.data(), d_tki, o_tki.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_tkc.data(), d_tkc, R_t * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    bool ok_tk = true;
    for (int r = 0; r < R_t; ++r) {
      std::vector<std::pair<float, int32_t>> cand;
      for (int i = 0; i < V_l; ++i) {
        const int gid = v0 + i;
        if ((h_mask[r * mask_stride + (gid >> 5)] & (1u << (gid & 31))) != 0u) {
          cand.emplace_back(cpu_lg[r * V_l + i], gid);
        }
      }
      std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      });
      const int exp_cnt = std::min<int>(K_req, static_cast<int>(cand.size()));
      const int32_t exp_am = cand.empty() ? -1 : cand[0].second;
      if (o_am[r] != exp_am || o_tkc[r] != exp_cnt) ok_tk = false;
      std::vector<std::pair<float, int32_t>> got;
      for (int k = 0; k < o_tkc[r]; ++k) got.emplace_back(o_tkv[r * K_req + k], o_tki[r * K_req + k]);
      std::sort(got.begin(), got.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      });
      for (int k = 0; k < exp_cnt && ok_tk; ++k) {
        if (got[k].second != cand[k].second || std::fabs(got[k].first - cand[k].first) > 1e-5f) ok_tk = false;
      }
    }
    check_report("Logit penalties + masked argmax + topk", ok_tk, ok_tk ? 0.0 : 1.0, 0.0);

    cudaFree(d_lg); cudaFree(d_mv); cudaFree(d_am); cudaFree(d_tkv); cudaFree(d_tki); cudaFree(d_tkc);
    cudaFree(d_mask); cudaFree(d_pen);
  }

  // 9. All 7 KvModes (F32/F16/K32V16/Int8/K16V8/K8V4/Q4) MQA Decode + Prefill (Dense & Sparse)
  {
    constexpr int T_kv = 36, Q_l = 4, D_kv = 256, topk_s = 16;
    uint32_t rng = 0xABCDEF01u;
    std::vector<float> h_k(T_kv * D_kv), h_v(T_kv * D_kv), h_q(T_kv * Q_l * D_kv);
    for (auto& v : h_k) v = lcg(rng) * 0.7f;
    for (auto& v : h_v) v = lcg(rng) * 0.7f;
    for (auto& v : h_q) v = lcg(rng) * 0.7f;
    std::vector<int32_t> h_sids(T_kv, 0), h_pids(T_kv), h_sidx(T_kv * topk_s);
    for (int t = 0; t < T_kv; ++t) {
      h_pids[t] = t;
      for (int j = 0; j < topk_s; ++j) h_sidx[t * topk_s + j] = (j * 2) % (t + 1);
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_sp = nullptr, *d_out_dec = nullptr, *d_out_pre = nullptr, *d_out_sp = nullptr;
    int32_t *d_sids = nullptr, *d_pids = nullptr, *d_sidx = nullptr;
    VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sp, static_cast<size_t>(16) * Q_l * 258 * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_dec, static_cast<size_t>(Q_l) * D_kv * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_pre, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_sp, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sids, T_kv * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pids, T_kv * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_sidx, h_sidx.size() * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sids, h_sids.data(), T_kv * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pids, h_pids.data(), T_kv * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sidx, h_sidx.data(), h_sidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));

    const KvMode modes[7] = {KvMode::F32, KvMode::F16, KvMode::K32V16, KvMode::Int8, KvMode::K16V8, KvMode::K8V4, KvMode::Q4};
    const double tols[7]  = {1e-5,        5e-3,        5e-3,           3e-2,         3e-2,          1.5e-1,       2.0e-1};
    std::vector<float> ref_dec(Q_l * D_kv), ref_pre(h_q.size()), ref_sp(h_q.size());

    for (int mi = 0; mi < 7; ++mi) {
      const KvMode km = modes[mi];
      const size_t k_bytes = kv_k_span_bytes(km, static_cast<size_t>(T_kv) * D_kv);
      const size_t v_bytes = kv_v_span_bytes(km, static_cast<size_t>(T_kv) * D_kv);
      const size_t ks_bytes = kv_k_scale_span_bytes(km, static_cast<size_t>(T_kv) * D_kv);
      const size_t vs_bytes = kv_v_scale_span_bytes(km, static_cast<size_t>(T_kv) * D_kv);
      void *d_kp = nullptr, *d_vp = nullptr, *d_ks = nullptr, *d_vs = nullptr;
      VX_CK(cudaMalloc(&d_kp, k_bytes));
      VX_CK(cudaMalloc(&d_vp, v_bytes));
      if (ks_bytes > 0) VX_CK(cudaMalloc(&d_ks, ks_bytes));
      if (vs_bytes > 0) VX_CK(cudaMalloc(&d_vs, vs_bytes));

      launch_m5_kv_append(d_k, d_v, nullptr, d_kp, d_vp, nullptr, d_sids, d_pids, T_kv, T_kv, 1, 0, km, s, d_ks, d_vs);
      launch_m5_mqa_decode(d_q + static_cast<size_t>(T_kv - 1) * Q_l * D_kv, d_kp, d_vp,
                           d_sids + (T_kv - 1), d_pids + (T_kv - 1), nullptr, topk_s,
                           1, Q_l, T_kv, 1, 0, T_kv, km, d_sp, d_out_dec, s, 0, d_ks, d_vs);
      launch_m5_mqa_prefill(d_q, d_kp, d_vp, nullptr, topk_s, T_kv, 0, Q_l, km, d_out_pre, s, d_ks, d_vs);
      launch_m5_mqa_prefill(d_q, d_kp, d_vp, d_sidx, topk_s, T_kv, 0, Q_l, km, d_out_sp, s, d_ks, d_vs);

      std::vector<float> o_dec(Q_l * D_kv), o_pre(h_q.size()), o_sp(h_q.size());
      VX_CK(cudaMemcpyAsync(o_dec.data(), d_out_dec, o_dec.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_pre.data(), d_out_pre, o_pre.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_sp.data(), d_out_sp, o_sp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));

      if (mi == 0) {
        ref_dec = o_dec; ref_pre = o_pre; ref_sp = o_sp;
        // Verify decode row (T_kv-1) matches prefill last row bit-near-identically
        double md = 0.0;
        for (size_t i = 0; i < ref_dec.size(); ++i)
          md = std::max(md, std::fabs(static_cast<double>(ref_dec[i] - ref_pre[static_cast<size_t>(T_kv - 1) * Q_l * D_kv + i])));
        check_report("KV F32 MQA decode vs prefill", md < 1e-5, md, 0.0);
      } else {
        auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
          double e2 = 0.0, r2 = 0.0;
          for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            e2 += d * d;
            r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
          }
          return std::sqrt(e2 / std::max(r2, 1e-12));
        };
        const double r_dec = rel(o_dec, ref_dec);
        const double r_pre = rel(o_pre, ref_pre);
        const double r_sp = rel(o_sp, ref_sp);
        const double worst = std::max({r_dec, r_pre, r_sp});
        check_report((std::string("KV ") + kv_mode_name(km) + " MQA dec/pre/sparse vs F32").c_str(),
                     worst < tols[mi], r_dec, worst);
      }
      cudaFree(d_kp); cudaFree(d_vp);
      if (d_ks) cudaFree(d_ks);
      if (d_vs) cudaFree(d_vs);
    }

    cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_out_dec); cudaFree(d_out_pre); cudaFree(d_out_sp);
    cudaFree(d_sids); cudaFree(d_pids); cudaFree(d_sidx);
  }

  // 10. Native FP16 Tensor Core MQA Prefill (Flash Q_l=32, odd Q_l=24, Q_l=16, and 3-GPU Q_l=5, T=135, topk=70,
  //     dense & sparse vs F32)
  for (int Q_tc : {32, 24, 16, 5}) {
    constexpr int T_tc = 135, D_kv = 256, topk_tc = 70;
    uint32_t rng = 0x51A7F00Du ^ static_cast<uint32_t>(Q_tc * 97);
    std::vector<float> h_k(T_tc * D_kv), h_v(T_tc * D_kv), h_q(T_tc * Q_tc * D_kv);
    for (auto& v : h_k) v = lcg(rng) * 0.5f;
    for (auto& v : h_v) v = lcg(rng) * 0.5f;
    for (auto& v : h_q) v = lcg(rng) * 0.5f;
    std::vector<int32_t> h_sids(T_tc, 0), h_pids(T_tc), h_sidx(T_tc * topk_tc);
    for (int t = 0; t < T_tc; ++t) {
      h_pids[t] = t;
      for (int j = 0; j < topk_tc; ++j) h_sidx[t * topk_tc + j] = (j * 7 + t) % (t + 1);
    }
    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_od_ref = nullptr, *d_os_ref = nullptr;
    float *d_od_tc = nullptr, *d_os_tc = nullptr;
    void *d_kf16 = nullptr, *d_vf16 = nullptr;
    int32_t *d_sids = nullptr, *d_pids = nullptr, *d_sidx = nullptr;
    VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_kf16, h_k.size() * sizeof(__half)));
    VX_CK(cudaMalloc(&d_vf16, h_v.size() * sizeof(__half)));
    VX_CK(cudaMalloc(&d_od_ref, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_os_ref, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_od_tc, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_os_tc, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sids, T_tc * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pids, T_tc * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_sidx, h_sidx.size() * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sids, h_sids.data(), T_tc * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pids, h_pids.data(), T_tc * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sidx, h_sidx.data(), h_sidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));

    launch_m5_kv_append(d_k, d_v, nullptr, d_kf16, d_vf16, nullptr, d_sids, d_pids, T_tc, T_tc, 1, 0, KvMode::F16, s);
    launch_m5_mqa_prefill(d_q, d_k, d_v, nullptr, topk_tc, T_tc, 0, Q_tc, KvMode::F32, d_od_ref, s);
    launch_m5_mqa_prefill(d_q, d_k, d_v, d_sidx, topk_tc, T_tc, 0, Q_tc, KvMode::F32, d_os_ref, s);
    launch_m5_mqa_prefill(d_q, d_kf16, d_vf16, nullptr, topk_tc, T_tc, 0, Q_tc, KvMode::F16, d_od_tc, s);
    launch_m5_mqa_prefill(d_q, d_kf16, d_vf16, d_sidx, topk_tc, T_tc, 0, Q_tc, KvMode::F16, d_os_tc, s);

    std::vector<float> od_ref(h_q.size()), os_ref(h_q.size()), od_tc(h_q.size()), os_tc(h_q.size());
    VX_CK(cudaMemcpyAsync(od_ref.data(), d_od_ref, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(os_ref.data(), d_os_ref, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(od_tc.data(), d_od_tc, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(os_tc.data(), d_os_tc, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    auto rel_err = [](const std::vector<float>& a, const std::vector<float>& b, double& ma) {
      ma = 0.0;
      double e2 = 0.0, r2 = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        ma = std::max(ma, std::fabs(d));
        e2 += d * d;
        r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
      }
      return std::sqrt(e2 / std::max(r2, 1e-12));
    };
    double ma_d = 0.0, ma_s = 0.0;
    const double rd = rel_err(od_tc, od_ref, ma_d);
    const double rs = rel_err(os_tc, os_ref, ma_s);
    const std::string lbl = std::string("MQA Q") + std::to_string(Q_tc) + " TC F16 prefill dense+sparse vs F32";
    check_report(lbl.c_str(), rd < 5e-3 && rs < 5e-3, std::max(ma_d, ma_s), std::max(rd, rs));

    cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_kf16); cudaFree(d_vf16);
    cudaFree(d_od_ref); cudaFree(d_os_ref); cudaFree(d_od_tc); cudaFree(d_os_tc);
    cudaFree(d_sids); cudaFree(d_pids); cudaFree(d_sidx);
  }

  // 11. Native Ampere BF16 & F16 Tensor Core GEMM (R=135, M=192, K=256, zero cuBLAS, add_to_y false & true)
  {
    constexpr int R_g = 135, M_g = 192, K_g = 256;
    uint32_t rng = 0xBF16F160u;
    std::vector<float> h_x(R_g * K_g), h_w(M_g * K_g), h_y0(R_g * M_g);
    for (auto& v : h_x) v = lcg(rng) * 0.5f;
    for (auto& v : h_w) v = lcg(rng) * 0.5f;
    for (auto& v : h_y0) v = lcg(rng) * 0.25f;

    std::vector<uint16_t> h_wbf(M_g * K_g), h_wf16(M_g * K_g);
    for (size_t i = 0; i < h_w.size(); ++i) {
      const __nv_bfloat16 bv = __float2bfloat16_rn(h_w[i]);
      const __half hv = __float2half_rn(h_w[i]);
      std::memcpy(&h_wbf[i], &bv, 2);
      std::memcpy(&h_wf16[i], &hv, 2);
    }

    float *d_x = nullptr, *d_y = nullptr, *d_ya = nullptr;
    uint16_t *d_wbf = nullptr, *d_wf16 = nullptr;
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_y, h_y0.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ya, h_y0.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_wbf, h_wbf.size() * sizeof(uint16_t)));
    VX_CK(cudaMalloc(&d_wf16, h_wf16.size() * sizeof(uint16_t)));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_wbf, h_wbf.data(), h_wbf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_wf16, h_wf16.data(), h_wf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));

    auto verify_tc = [&](bool is_bf16, const uint16_t* d_w_ptr, const char* label) {
      VX_CK(cudaMemcpyAsync(d_ya, h_y0.data(), h_y0.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      const uint32_t wt = is_bf16 ? static_cast<uint32_t>(GgmlType::BF16) : static_cast<uint32_t>(GgmlType::F16);
      launch_m5_linear(nullptr, wt, d_w_ptr, d_x, d_y, R_g, M_g, K_g, K_g, M_g, false, false, false, nullptr, s);
      launch_m5_linear(nullptr, wt, d_w_ptr, d_x, d_ya, R_g, M_g, K_g, K_g, M_g, true, false, false, nullptr, s);
      std::vector<float> o_y(h_y0.size()), o_ya(h_y0.size());
      VX_CK(cudaMemcpyAsync(o_y.data(), d_y, o_y.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_ya.data(), d_ya, o_ya.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));

      double ma = 0.0, e2 = 0.0, r2 = 0.0;
      for (int r = 0; r < R_g; ++r) {
        for (int m = 0; m < M_g; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_g; ++k) {
            acc += static_cast<double>(h_x[r * K_g + k]) * static_cast<double>(h_w[m * K_g + k]);
          }
          const size_t idx = static_cast<size_t>(r) * M_g + m;
          const double d0 = static_cast<double>(o_y[idx]) - acc;
          const double d1 = static_cast<double>(o_ya[idx]) - (acc + static_cast<double>(h_y0[idx]));
          ma = std::max({ma, std::fabs(d0), std::fabs(d1)});
          e2 += d0 * d0 + d1 * d1;
          r2 += acc * acc + (acc + h_y0[idx]) * (acc + h_y0[idx]);
        }
      }
      const double rl2 = std::sqrt(e2 / std::max(r2, 1e-12));
      check_report(label, rl2 < (is_bf16 ? 1.5e-2 : 2e-3), ma, rl2);
    };
    verify_tc(true, d_wbf, "Native BF16 TC GEMM R=135 (add=0/1) vs CPU");
    verify_tc(false, d_wf16, "Native F16 TC GEMM R=135 (add=0/1) vs CPU");

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_ya); cudaFree(d_wbf); cudaFree(d_wf16);
  }

  // Test 7: LL128-F16 coalesced block-flag host-ring AllReduce (normal + fused WideResWrite) & W=2 128-bit P2P FP16!
  {
    const int R_ar = 8, D_ar = 3072;
    const int64_t N_ar = static_cast<int64_t>(R_ar) * D_ar;
    const size_t stride = static_cast<size_t>(N_ar + 768 * R_ar);
    const size_t slice_b = stride * sizeof(uint2);
    const size_t ring_b = 4ULL * 2ULL * slice_b;
    const size_t flag_off = (stride * sizeof(__half) + 63ULL) & ~63ULL;

    uint2* h_ring = nullptr;
    void* d_ring_v = nullptr;
    VX_CK(cudaHostAlloc(&h_ring, ring_b, cudaHostAllocPortable | cudaHostAllocMapped));
    std::memset(h_ring, 0, ring_b);
    VX_CK(cudaHostGetDevicePointer(&d_ring_v, h_ring, 0));

    uint32_t* d_ep = nullptr;
    float *d_src0 = nullptr, *d_st = nullptr;
    VX_CK(cudaMalloc(&d_ep, sizeof(uint32_t)));
    VX_CK(cudaMalloc(&d_src0, static_cast<size_t>(N_ar) * sizeof(float)));
    VX_CK(cudaMalloc(&d_st, static_cast<size_t>(R_ar) * 3 * D_ar * sizeof(float)));
    const uint32_t ep_val = 1u;
    VX_CK(cudaMemcpy(d_ep, &ep_val, sizeof(uint32_t), cudaMemcpyHostToDevice));

    uint32_t rng = 0x1128F160u;
    std::vector<float> h_r0(static_cast<size_t>(N_ar)), h_r1(static_cast<size_t>(N_ar));
    std::vector<float> h_st0(static_cast<size_t>(R_ar) * 3 * D_ar);
    for (auto& v : h_r0) v = lcg(rng) * 2.0f;
    for (auto& v : h_r1) v = lcg(rng) * 2.0f;
    for (auto& v : h_st0) v = lcg(rng) * 0.5f;

    // Pre-populate rank 1's slot (sync_id = 0 & 1) in mapped host ring so rank 0 completes locally on 1 GPU!
    auto fill_peer1 = [&](int sid) {
      const uint32_t seq = (ep_val << 8) | static_cast<uint32_t>(sid & 0xFF);
      uint8_t* p1_base = reinterpret_cast<uint8_t*>(h_ring) + (static_cast<size_t>(sid & 3) * 2 + 1) * slice_b;
      __half* p1_data = reinterpret_cast<__half*>(p1_base);
      for (int64_t i = 0; i < N_ar; ++i) p1_data[i] = __float2half_rn(h_r1[static_cast<size_t>(i)]);
      uint32_t* p1_flags = reinterpret_cast<uint32_t*>(p1_base + flag_off);
      const int n_blks = static_cast<int>((N_ar + 511) >> 9);
      for (int b = 0; b < n_blks; ++b) p1_flags[b << 4] = seq;
    };
    fill_peer1(0);
    fill_peer1(1);

    Ll8Peers8 peers{};
    peers.ptr[0] = static_cast<uint2*>(d_ring_v);
    peers.ptr[1] = static_cast<uint2*>(d_ring_v);

    // 7a. Normal LL128-F16 AllReduce
    VX_CK(cudaMemcpyAsync(d_src0, h_r0.data(), static_cast<size_t>(N_ar) * sizeof(float), cudaMemcpyHostToDevice, s));
    launch_m5_ll8_allreduce(peers, 0, 2, true, d_ep, 0, stride, d_src0, N_ar, s, true);
    std::vector<float> h_out(static_cast<size_t>(N_ar));
    VX_CK(cudaMemcpyAsync(h_out.data(), d_src0, static_cast<size_t>(N_ar) * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    size_t bdiff_ar = 0;
    for (int64_t i = 0; i < N_ar; ++i) {
      const float ref = __half2float(__float2half_rn(h_r0[static_cast<size_t>(i)])) +
                        __half2float(__float2half_rn(h_r1[static_cast<size_t>(i)]));
      uint32_t ba = 0, bb = 0;
      std::memcpy(&ba, &h_out[static_cast<size_t>(i)], 4);
      std::memcpy(&bb, &ref, 4);
      if (ba != bb) ++bdiff_ar;
    }
    check_report("LL128-F16 host-ring AllReduce (bit-exact vs FP16 ref)", bdiff_ar == 0,
                 static_cast<double>(bdiff_ar), 0.0);

    // 7b. Fused LL128-F16 + WideResWrite
    VX_CK(cudaMemcpyAsync(d_src0, h_r0.data(), static_cast<size_t>(N_ar) * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    const float ret0 = 0.99f, ret1 = 0.98f, ret2 = 0.97f, wr0 = 0.1f, wr1 = -0.05f, wr2 = 0.2f;
    launch_m5_ll8_allreduce_wide_res_write(peers, 0, 2, true, d_ep, 1, stride, d_src0, d_st,
                                           ret0, ret1, ret2, wr0, wr1, wr2, R_ar, D_ar, s, true);
    std::vector<float> h_st_out(h_st0.size());
    VX_CK(cudaMemcpyAsync(h_st_out.data(), d_st, h_st_out.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double max_wr = 0.0;
    for (int r = 0; r < R_ar; ++r) {
      for (int d = 0; d < D_ar; ++d) {
        const size_t e = static_cast<size_t>(r) * D_ar + d;
        const float acc = __half2float(__float2half_rn(h_r0[e])) + __half2float(__float2half_rn(h_r1[e]));
        const size_t base = static_cast<size_t>(r) * 3 * D_ar + d;
        max_wr = std::max(max_wr, static_cast<double>(std::fabs(h_st_out[base] - std::fma(ret0, h_st0[base], wr0 * acc))));
        max_wr = std::max(max_wr, static_cast<double>(std::fabs(h_st_out[base + D_ar] - std::fma(ret1, h_st0[base + D_ar], wr1 * acc))));
        max_wr = std::max(max_wr, static_cast<double>(std::fabs(h_st_out[base + 2 * D_ar] - std::fma(ret2, h_st0[base + 2 * D_ar], wr2 * acc))));
      }
    }
    check_report("LL128-F16 fused WideResWrite (R=8, D=3072)", max_wr < 1e-6, max_wr, 0.0);

    // 7c. Zero-Sync Mapped-Host FP16 Prefill AllReduce (W=2: rank 0 local VRAM + rank 1 mapped host)
    {
      __half* d_f16_0 = nullptr;
      __half* h_f16_1 = nullptr;
      void* d_f16_1 = nullptr;
      VX_CK(cudaMalloc(&d_f16_0, static_cast<size_t>(N_ar) * sizeof(__half)));
      VX_CK(cudaHostAlloc(&h_f16_1, static_cast<size_t>(N_ar) * sizeof(__half),
                          cudaHostAllocPortable | cudaHostAllocMapped));
      VX_CK(cudaHostGetDevicePointer(&d_f16_1, h_f16_1, 0));
      for (int64_t i = 0; i < N_ar; ++i) h_f16_1[i] = __float2half_rn(h_r1[static_cast<size_t>(i)]);
      VX_CK(cudaMemcpyAsync(d_src0, h_r0.data(), static_cast<size_t>(N_ar) * sizeof(float), cudaMemcpyHostToDevice, s));
      launch_m5_f32_to_f16(d_src0, d_f16_0, N_ar, s);
      PeerPtrs8 mp{};
      mp.ptr[0] = d_f16_0;
      mp.ptr[1] = d_f16_1;
      launch_m5_p2p_allreduce_f16(mp, 0, 2, d_src0, N_ar, s);
      VX_CK(cudaMemcpyAsync(h_out.data(), d_src0, static_cast<size_t>(N_ar) * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      size_t bdiff_mh = 0;
      for (int64_t i = 0; i < N_ar; ++i) {
        const float ref = __half2float(__float2half_rn(h_r0[static_cast<size_t>(i)])) +
                          __half2float(__float2half_rn(h_r1[static_cast<size_t>(i)]));
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &h_out[static_cast<size_t>(i)], 4);
        std::memcpy(&bb, &ref, 4);
        if (ba != bb) ++bdiff_mh;
      }
      check_report("Mapped-Host FP16 Prefill AllReduce W=2 (bit-exact vs FP16 ref)", bdiff_mh == 0,
                   static_cast<double>(bdiff_mh), 0.0);
      cudaFree(d_f16_0);
      cudaFreeHost(h_f16_1);
    }

    cudaFree(d_ep); cudaFree(d_src0); cudaFree(d_st);
    cudaFreeHost(h_ring);
  }

  // Test 8: Universal GGML quant linear GEMV + split2 + routed MoE (Q4_0) vs CPU exact reference!
  {
    const int R_q = 3, M_q = 64, K_q = 256;
    const uint32_t q4_t = static_cast<uint32_t>(GgmlType::Q4_0);
    const int nb = K_q / 32;
    std::vector<uint8_t> h_wq4(static_cast<size_t>(M_q) * nb * 18, 0);
    std::vector<float> h_wf(static_cast<size_t>(M_q) * K_q, 0.0f);
    std::vector<float> h_xq(static_cast<size_t>(R_q) * K_q, 0.0f);
    uint32_t qrng = 0x94012345u;
    for (auto& v : h_xq) v = lcg(qrng);
    for (int o = 0; o < M_q; ++o) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* blk = h_wq4.data() + (static_cast<size_t>(o) * nb + b) * 18;
        const float d = 0.05f + 0.05f * std::fabs(lcg(qrng));
        const __half dh = __float2half_rn(d);
        const float df = __half2float(dh);
        std::memcpy(blk, &dh, 2);
        for (int j = 0; j < 16; ++j) {
          const int q0 = static_cast<int>((qrng >> 4) & 15u);
          qrng = qrng * 1664525u + 1013904223u;
          const int q1 = static_cast<int>((qrng >> 4) & 15u);
          qrng = qrng * 1664525u + 1013904223u;
          blk[2 + j] = static_cast<uint8_t>((q1 << 4) | q0);
          h_wf[static_cast<size_t>(o) * K_q + b * 32 + j] = static_cast<float>(q0 - 8) * df;
          h_wf[static_cast<size_t>(o) * K_q + b * 32 + j + 16] = static_cast<float>(q1 - 8) * df;
        }
      }
    }
    uint8_t* d_wq4 = nullptr;
    float *d_xq = nullptr, *d_yq = nullptr, *d_y1 = nullptr, *d_y2 = nullptr, *d_zm = nullptr;
    uint64_t* d_ptrs = nullptr;
    int *d_st = nullptr, *d_cr = nullptr;
    float* d_cw = nullptr;
    VX_CK(cudaMalloc(&d_wq4, h_wq4.size()));
    VX_CK(cudaMalloc(&d_xq, h_xq.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_yq, static_cast<size_t>(R_q) * M_q * sizeof(float)));
    VX_CK(cudaMalloc(&d_y1, static_cast<size_t>(R_q) * (M_q / 2) * sizeof(float)));
    VX_CK(cudaMalloc(&d_y2, static_cast<size_t>(R_q) * (M_q / 2) * sizeof(float)));
    VX_CK(cudaMalloc(&d_zm, static_cast<size_t>(R_q) * M_q * sizeof(float)));
    VX_CK(cudaMalloc(&d_ptrs, sizeof(uint64_t)));
    VX_CK(cudaMalloc(&d_st, 2 * sizeof(int)));
    VX_CK(cudaMalloc(&d_cr, static_cast<size_t>(R_q) * sizeof(int)));
    VX_CK(cudaMalloc(&d_cw, static_cast<size_t>(R_q) * sizeof(float)));
    VX_CK(cudaMemcpyAsync(d_wq4, h_wq4.data(), h_wq4.size(), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_xq, h_xq.data(), h_xq.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    const uint64_t p_addr = reinterpret_cast<uint64_t>(d_wq4);
    const int h_st[2] = {0, R_q};
    const int h_cr[3] = {0, 1, 2};
    const float h_cw[3] = {0.5f, 0.25f, 0.75f};
    VX_CK(cudaMemcpyAsync(d_ptrs, &p_addr, sizeof(uint64_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st, h_st, sizeof(h_st), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cr, h_cr, sizeof(h_cr), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cw, h_cw, sizeof(h_cw), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemsetAsync(d_zm, 0, static_cast<size_t>(R_q) * M_q * sizeof(float), s));

    launch_m5_linear(nullptr, q4_t, d_wq4, d_xq, d_yq, R_q, M_q, K_q, K_q, M_q, false, false, true, nullptr, s);
    launch_m5_linear_split2(nullptr, q4_t, d_wq4, d_xq, d_y1, M_q / 2, d_y2, M_q / 2,
                            R_q, M_q / 2, M_q, K_q, K_q, false, true, nullptr, s);
    launch_m5_moe_std_down(q4_t, 1, K_q, M_q, false, true, d_ptrs, d_st, d_cr, d_cw, d_xq, nullptr, d_zm, s, nullptr);

    std::vector<float> o_yq(static_cast<size_t>(R_q) * M_q), o_y1(static_cast<size_t>(R_q) * (M_q / 2)),
        o_y2(static_cast<size_t>(R_q) * (M_q / 2)), o_zm(static_cast<size_t>(R_q) * M_q);
    VX_CK(cudaMemcpyAsync(o_yq.data(), d_yq, o_yq.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_y1.data(), d_y1, o_y1.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_y2.data(), d_y2, o_y2.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_zm.data(), d_zm, o_zm.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    double ma_q = 0.0;
    for (int r = 0; r < R_q; ++r) {
      for (int o = 0; o < M_q; ++o) {
        double ref = 0.0;
        for (int k = 0; k < K_q; ++k) ref += static_cast<double>(h_xq[r * K_q + k]) * static_cast<double>(h_wf[o * K_q + k]);
        const float ysp = (o < M_q / 2) ? o_y1[r * (M_q / 2) + o] : o_y2[r * (M_q / 2) + (o - M_q / 2)];
        ma_q = std::max(ma_q, std::fabs(o_yq[r * M_q + o] - ref));
        ma_q = std::max(ma_q, std::fabs(ysp - ref));
        ma_q = std::max(ma_q, std::fabs(o_zm[r * M_q + o] - ref * h_cw[r]));
      }
    }
    check_report("Universal GGML Q4_0 linear/split2/MoE vs CPU", ma_q < 1e-4, ma_q, 0.0);
    cudaFree(d_wq4); cudaFree(d_xq); cudaFree(d_yq); cudaFree(d_y1); cudaFree(d_y2); cudaFree(d_zm);
    cudaFree(d_ptrs); cudaFree(d_st); cudaFree(d_cr); cudaFree(d_cw);
  }

  // Test 9: Flash-422B Shapes (Q_l=32 & Q_l=20 MQA decode multi-split across F32/F16/Q4 + D=5632 rmsnorm_concat2 + E=512 router + H_l=40 GDP WY)
  {
    // 9a. Flash-422B Q_l=32 & non-multiple Q_l=20 MQA decode (dense + sparse, n_splits=4) vs F32 prefill reference
    for (int Q_f : {32, 20}) {
      constexpr int T_f = 64, D_kv = 256, topk_f = 32;
      uint32_t rng = 0xF422B001u ^ static_cast<uint32_t>(Q_f * 131);
      std::vector<float> h_k(T_f * D_kv), h_v(T_f * D_kv), h_q(T_f * Q_f * D_kv);
      for (auto& v : h_k) v = lcg(rng) * 0.5f;
      for (auto& v : h_v) v = lcg(rng) * 0.5f;
      for (auto& v : h_q) v = lcg(rng) * 0.5f;
      std::vector<int32_t> h_sids(T_f, 0), h_pids(T_f), h_sidx(T_f * topk_f);
      for (int t = 0; t < T_f; ++t) {
        h_pids[t] = t;
        for (int j = 0; j < topk_f; ++j) h_sidx[t * topk_f + j] = (j * 2 + t) % (t + 1);
      }
      float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_sp = nullptr;
      float *d_dec = nullptr, *d_dec_sp = nullptr, *d_pre = nullptr, *d_pre_sp = nullptr;
      int32_t *d_sids = nullptr, *d_pids = nullptr, *d_sidx = nullptr;
      VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_sp, static_cast<size_t>(16) * Q_f * 258 * sizeof(float)));
      VX_CK(cudaMalloc(&d_dec, static_cast<size_t>(Q_f) * D_kv * sizeof(float)));
      VX_CK(cudaMalloc(&d_dec_sp, static_cast<size_t>(Q_f) * D_kv * sizeof(float)));
      VX_CK(cudaMalloc(&d_pre, h_q.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_pre_sp, h_q.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_sids, T_f * sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_pids, T_f * sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_sidx, h_sidx.size() * sizeof(int32_t)));
      VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_sids, h_sids.data(), T_f * sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_pids, h_pids.data(), T_f * sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_sidx, h_sidx.data(), h_sidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));

      std::vector<float> ref_d(Q_f * D_kv), ref_s(Q_f * D_kv);
      const KvMode qmodes[4] = {KvMode::F32, KvMode::F16, KvMode::Int8, KvMode::Q4};
      const double qtols[4] = {1e-5, 5e-3, 3.0e-2, 2.0e-1};
      for (int mi = 0; mi < 4; ++mi) {
        const KvMode km = qmodes[mi];
        void *d_kp = nullptr, *d_vp = nullptr, *d_ks = nullptr, *d_vs = nullptr;
        VX_CK(cudaMalloc(&d_kp, kv_k_span_bytes(km, static_cast<size_t>(T_f) * D_kv)));
        VX_CK(cudaMalloc(&d_vp, kv_v_span_bytes(km, static_cast<size_t>(T_f) * D_kv)));
        const size_t ksb = kv_k_scale_span_bytes(km, static_cast<size_t>(T_f) * D_kv);
        const size_t vsb = kv_v_scale_span_bytes(km, static_cast<size_t>(T_f) * D_kv);
        if (ksb > 0) VX_CK(cudaMalloc(&d_ks, ksb));
        if (vsb > 0) VX_CK(cudaMalloc(&d_vs, vsb));
        launch_m5_kv_append(d_k, d_v, nullptr, d_kp, d_vp, nullptr, d_sids, d_pids, T_f, T_f, 1, 0, km, s, d_ks, d_vs);
        launch_m5_mqa_decode(d_q + static_cast<size_t>(T_f - 1) * Q_f * D_kv, d_kp, d_vp,
                             d_sids + (T_f - 1), d_pids + (T_f - 1), nullptr, topk_f,
                             1, Q_f, T_f, 1, 0, T_f, km, d_sp, d_dec, s, 4, d_ks, d_vs);
        launch_m5_mqa_decode(d_q + static_cast<size_t>(T_f - 1) * Q_f * D_kv, d_kp, d_vp,
                             d_sids + (T_f - 1), d_pids + (T_f - 1),
                             d_sidx + static_cast<size_t>(T_f - 1) * topk_f, topk_f,
                             1, Q_f, T_f, 1, 0, T_f, km, d_sp, d_dec_sp, s, 4, d_ks, d_vs);
        if (mi == 0) {
          launch_m5_mqa_prefill(d_q, d_kp, d_vp, nullptr, topk_f, T_f, 0, Q_f, km, d_pre, s, d_ks, d_vs);
          launch_m5_mqa_prefill(d_q, d_kp, d_vp, d_sidx, topk_f, T_f, 0, Q_f, km, d_pre_sp, s, d_ks, d_vs);
        }
        std::vector<float> od(Q_f * D_kv), os(Q_f * D_kv);
        VX_CK(cudaMemcpyAsync(od.data(), d_dec, od.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(os.data(), d_dec_sp, os.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        std::vector<float> op, ops;
        if (mi == 0) {
          op.resize(h_q.size()); ops.resize(h_q.size());
          VX_CK(cudaMemcpyAsync(op.data(), d_pre, op.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
          VX_CK(cudaMemcpyAsync(ops.data(), d_pre_sp, ops.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        }
        VX_CK(cudaStreamSynchronize(s));
        if (mi == 0) {
          ref_d = od; ref_s = os;
          double md = 0.0;
          const size_t off = static_cast<size_t>(T_f - 1) * Q_f * D_kv;
          for (size_t i = 0; i < ref_d.size(); ++i) {
            md = std::max(md, std::fabs(static_cast<double>(od[i]) - static_cast<double>(op[off + i])));
            md = std::max(md, std::fabs(static_cast<double>(os[i]) - static_cast<double>(ops[off + i])));
          }
          const std::string lbl = "Flash Q" + std::to_string(Q_f) + " MQA F32 decode(sp=4) vs prefill";
          check_report(lbl.c_str(), md < qtols[0], md, 0.0);
        } else {
          auto rel2 = [](const std::vector<float>& a, const std::vector<float>& b) {
            double e2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
              const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
              e2 += d * d;
              r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
            }
            return std::sqrt(e2 / std::max(r2, 1e-12));
          };
          const double worst = std::max(rel2(od, ref_d), rel2(os, ref_s));
          const std::string lbl = "Flash Q" + std::to_string(Q_f) + " MQA " + kv_mode_name(km) + " decode(sp=4) vs F32";
          check_report(lbl.c_str(), worst < qtols[mi], worst, 0.0);
        }
        cudaFree(d_kp); cudaFree(d_vp);
        if (d_ks) cudaFree(d_ks);
        if (d_vs) cudaFree(d_vs);
      }
      cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_sp);
      cudaFree(d_dec); cudaFree(d_dec_sp); cudaFree(d_pre); cudaFree(d_pre_sp);
      cudaFree(d_sids); cudaFree(d_pids); cudaFree(d_sidx);
    }

    // 9a-2. KvMode::K32V16 FP32-K precision boundary regression (1.0f vs 1.0004f both round to 1.0h in FP16):
    // verifies prefill & decode BOTH preserve FP32 K (never downcast K32 to FP16 TC).
    for (int Q_k : {16, 32}) {
      constexpr int T_k = 66, D_k = 256;
      std::vector<float> h_q(static_cast<size_t>(T_k) * Q_k * D_k, 1.0f);
      std::vector<float> h_k(static_cast<size_t>(T_k) * D_k);
      std::vector<float> h_v(static_cast<size_t>(T_k) * D_k);
      std::vector<int32_t> h_sids(T_k, 0), h_pids(T_k);
      for (int t = 0; t < T_k; ++t) {
        h_pids[t] = t;
        const float kv = (t & 1) ? 1.0004f : 1.0f;
        const float vv = (t & 1) ? 1.0f : -1.0f;
        for (int d = 0; d < D_k; ++d) {
          h_k[static_cast<size_t>(t) * D_k + d] = kv;
          h_v[static_cast<size_t>(t) * D_k + d] = vv;
        }
      }
      float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_sp = nullptr;
      float *d_pre_f32 = nullptr, *d_pre_k32 = nullptr, *d_dec_k32 = nullptr;
      int32_t *d_sids = nullptr, *d_pids = nullptr;
      void *d_kp_f32 = nullptr, *d_vp_f32 = nullptr, *d_kp_k32 = nullptr, *d_vp_k32 = nullptr;
      VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_sp, static_cast<size_t>(16) * Q_k * 258 * sizeof(float)));
      VX_CK(cudaMalloc(&d_pre_f32, h_q.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_pre_k32, h_q.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_dec_k32, static_cast<size_t>(Q_k) * D_k * sizeof(float)));
      VX_CK(cudaMalloc(&d_sids, T_k * sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_pids, T_k * sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_kp_f32, kv_k_span_bytes(KvMode::F32, static_cast<size_t>(T_k) * D_k)));
      VX_CK(cudaMalloc(&d_vp_f32, kv_v_span_bytes(KvMode::F32, static_cast<size_t>(T_k) * D_k)));
      VX_CK(cudaMalloc(&d_kp_k32, kv_k_span_bytes(KvMode::K32V16, static_cast<size_t>(T_k) * D_k)));
      VX_CK(cudaMalloc(&d_vp_k32, kv_v_span_bytes(KvMode::K32V16, static_cast<size_t>(T_k) * D_k)));
      VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_sids, h_sids.data(), T_k * sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_pids, h_pids.data(), T_k * sizeof(int32_t), cudaMemcpyHostToDevice, s));

      launch_m5_kv_append(d_k, d_v, nullptr, d_kp_f32, d_vp_f32, nullptr, d_sids, d_pids, T_k, T_k, 1, 0, KvMode::F32, s);
      launch_m5_kv_append(d_k, d_v, nullptr, d_kp_k32, d_vp_k32, nullptr, d_sids, d_pids, T_k, T_k, 1, 0, KvMode::K32V16, s);
      launch_m5_mqa_prefill(d_q, d_kp_f32, d_vp_f32, nullptr, 0, T_k, 0, Q_k, KvMode::F32, d_pre_f32, s);
      launch_m5_mqa_prefill(d_q, d_kp_k32, d_vp_k32, nullptr, 0, T_k, 0, Q_k, KvMode::K32V16, d_pre_k32, s);
      launch_m5_mqa_decode(d_q + static_cast<size_t>(T_k - 1) * Q_k * D_k, d_kp_k32, d_vp_k32,
                           d_sids + (T_k - 1), d_pids + (T_k - 1), nullptr, 0,
                           1, Q_k, T_k, 1, 0, T_k, KvMode::K32V16, d_sp, d_dec_k32, s, 4);

      std::vector<float> pf32(h_q.size()), pk32(h_q.size()), dk32(static_cast<size_t>(Q_k) * D_k);
      VX_CK(cudaMemcpyAsync(pf32.data(), d_pre_f32, pf32.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(pk32.data(), d_pre_k32, pk32.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(dk32.data(), d_dec_k32, dk32.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));

      double max_diff = 0.0;
      bool all_finite = true;
      const size_t last_off = static_cast<size_t>(T_k - 1) * Q_k * D_k;
      for (size_t i = 0; i < dk32.size(); ++i) {
        if (!std::isfinite(pk32[last_off + i]) || !std::isfinite(dk32[i]) || !std::isfinite(pf32[last_off + i])) {
          all_finite = false;
        }
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(pk32[last_off + i]) - static_cast<double>(pf32[last_off + i])));
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(dk32[i]) - static_cast<double>(pf32[last_off + i])));
      }
      const double signal_ok = std::fabs(static_cast<double>(pk32[last_off]));
      const std::string lbl = "K32V16 FP32-K boundary precision Q" + std::to_string(Q_k) + " (prefill & decode)";
      check_report(lbl.c_str(), all_finite && (max_diff < 1e-5) && (signal_ok > 2e-3), max_diff, 0.0);

      cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_sp);
      cudaFree(d_pre_f32); cudaFree(d_pre_k32); cudaFree(d_dec_k32);
      cudaFree(d_sids); cudaFree(d_pids);
      cudaFree(d_kp_f32); cudaFree(d_vp_f32); cudaFree(d_kp_k32); cudaFree(d_vp_k32);
    }

    // 9b. Flash-422B D=5632 & Nano D=3072 rmsnorm_concat2 vectorized path vs CPU FP64
    for (int Dc : {3072, 5632}) {
      constexpr int Rc = 4;
      uint32_t rng = 0x5632C001u ^ static_cast<uint32_t>(Dc);
      std::vector<float> ha(Rc * Dc), hb(Rc * Dc), hwa(Dc), hwb(Dc);
      for (auto& v : ha) v = lcg(rng) * 1.5f;
      for (auto& v : hb) v = lcg(rng) * 1.5f;
      for (auto& v : hwa) v = 0.5f + 0.5f * lcg(rng);
      for (auto& v : hwb) v = 0.5f + 0.5f * lcg(rng);
      float *da = nullptr, *db = nullptr, *dwa = nullptr, *dwb = nullptr, *do2 = nullptr;
      VX_CK(cudaMalloc(&da, ha.size() * sizeof(float)));
      VX_CK(cudaMalloc(&db, hb.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dwa, hwa.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dwb, hwb.size() * sizeof(float)));
      VX_CK(cudaMalloc(&do2, static_cast<size_t>(Rc) * 2 * Dc * sizeof(float)));
      VX_CK(cudaMemcpyAsync(da, ha.data(), ha.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(db, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dwa, hwa.data(), hwa.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dwb, hwb.data(), hwb.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      launch_m5_rmsnorm_concat2(da, dwa, db, dwb, 1e-5f, do2, Rc, Dc, s);
      std::vector<float> ho(static_cast<size_t>(Rc) * 2 * Dc);
      VX_CK(cudaMemcpyAsync(ho.data(), do2, ho.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      double ma = 0.0;
      for (int r = 0; r < Rc; ++r) {
        double sa = 0.0, sb = 0.0;
        for (int i = 0; i < Dc; ++i) {
          sa += static_cast<double>(ha[r * Dc + i]) * ha[r * Dc + i];
          sb += static_cast<double>(hb[r * Dc + i]) * hb[r * Dc + i];
        }
        const double inva = 1.0 / std::sqrt(sa / Dc + 1e-5);
        const double invb = 1.0 / std::sqrt(sb / Dc + 1e-5);
        for (int i = 0; i < Dc; ++i) {
          ma = std::max(ma, std::fabs(ho[r * 2 * Dc + i] - ha[r * Dc + i] * inva * hwa[i]));
          ma = std::max(ma, std::fabs(ho[r * 2 * Dc + Dc + i] - hb[r * Dc + i] * invb * hwb[i]));
        }
      }
      const std::string lbl = "Flash rmsnorm_concat2 D=" + std::to_string(Dc) + " vs CPU";
      check_report(lbl.c_str(), ma < 1e-5, ma, 0.0);
      cudaFree(da); cudaFree(db); cudaFree(dwa); cudaFree(dwb); cudaFree(do2);
    }

    // 9c. Flash-422B H_l=40 GDP WY prefill vs exact FP32 chain
    {
      constexpr int H40 = 40, T40 = 32, C40 = H40 * 704;
      uint32_t rng = 0x6D940040u;
      std::vector<float> hqkv(T40 * C40), hz(T40 * H40 * 64), ha(T40 * H40), hb(T40 * H40 * 3);
      std::vector<float> hsa(H40), hdb(H40), hsn(H40 * 64);
      for (auto& v : hqkv) v = lcg(rng) * 0.4f;
      for (auto& v : hz) v = lcg(rng) * 0.4f;
      for (auto& v : ha) v = lcg(rng) * 0.5f;
      for (auto& v : hb) v = lcg(rng) * 0.5f;
      for (auto& v : hsa) v = -0.1f - 0.1f * std::fabs(lcg(rng));
      for (auto& v : hdb) v = lcg(rng) * 0.2f;
      for (auto& v : hsn) v = 0.8f + 0.2f * lcg(rng);
      float *dqkv = nullptr, *dz = nullptr, *da = nullptr, *db = nullptr;
      float *dsa = nullptr, *ddb = nullptr, *dsn = nullptr;
      float *dS_ref = nullptr, *dS_wy = nullptr, *dws = nullptr, *du_ref = nullptr, *du_wy = nullptr;
      int32_t *dcs = nullptr, *dco = nullptr, *dcl = nullptr;
      const size_t s_elems = static_cast<size_t>(H40) * 64 * 128;
      const size_t ws_f = m5_gdp_wy_workspace_floats(T40, H40);
      VX_CK(cudaMalloc(&dqkv, hqkv.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dz, hz.size() * sizeof(float)));
      VX_CK(cudaMalloc(&da, ha.size() * sizeof(float)));
      VX_CK(cudaMalloc(&db, hb.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dsa, hsa.size() * sizeof(float)));
      VX_CK(cudaMalloc(&ddb, hdb.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dsn, hsn.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dS_ref, s_elems * sizeof(float)));
      VX_CK(cudaMalloc(&dS_wy, s_elems * sizeof(float)));
      VX_CK(cudaMalloc(&dws, ws_f * sizeof(float)));
      VX_CK(cudaMalloc(&du_ref, hz.size() * sizeof(float)));
      VX_CK(cudaMalloc(&du_wy, hz.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dcs, sizeof(int32_t)));
      VX_CK(cudaMalloc(&dco, sizeof(int32_t)));
      VX_CK(cudaMalloc(&dcl, sizeof(int32_t)));
      const int32_t zero_i = 0, len_i = T40;
      VX_CK(cudaMemcpyAsync(dqkv, hqkv.data(), hqkv.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dz, hz.data(), hz.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(da, ha.data(), ha.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(db, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dsa, hsa.data(), hsa.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(ddb, hdb.data(), hdb.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dsn, hsn.data(), hsn.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dcs, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dco, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dcl, &len_i, sizeof(int32_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemsetAsync(dS_ref, 0, s_elems * sizeof(float), s));
      VX_CK(cudaMemsetAsync(dS_wy, 0, s_elems * sizeof(float), s));
      launch_m5_gdp_chain_fused(dqkv, dz, da, db, dsa, ddb, dsn, 1e-5f, 0.0f, H40,
                                dS_ref, nullptr, dcs, dco, dcl, 1, T40, 1, 0, true, du_ref, s, T40);
      launch_m5_gdp_prefill_wy(dqkv, dz, da, db, dsa, ddb, dsn, 1e-5f, 0.0f, T40, H40,
                               dS_wy, dws, du_wy, s);
      std::vector<float> ur(hz.size()), uw(hz.size());
      VX_CK(cudaMemcpyAsync(ur.data(), du_ref, ur.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(uw.data(), du_wy, uw.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      double ma = 0.0, e2 = 0.0, r2 = 0.0;
      for (size_t i = 0; i < ur.size(); ++i) {
        const double d = static_cast<double>(uw[i]) - static_cast<double>(ur[i]);
        ma = std::max(ma, std::fabs(d));
        e2 += d * d;
        r2 += static_cast<double>(ur[i]) * static_cast<double>(ur[i]);
      }
      const double rl2 = std::sqrt(e2 / std::max(r2, 1e-12));
      check_report("Flash H_l=40 GDP WY prefill vs exact chain", rl2 < 5e-3, ma, rl2);
      cudaFree(dqkv); cudaFree(dz); cudaFree(da); cudaFree(db);
      cudaFree(dsa); cudaFree(ddb); cudaFree(dsn);
      cudaFree(dS_ref); cudaFree(dS_wy); cudaFree(dws); cudaFree(du_ref); cudaFree(du_wy);
      cudaFree(dcs); cudaFree(dco); cudaFree(dcl);
    }

    // 9d. Flash-422B E=512, K_top=10, D_lat=1536 fused router_topk_bucket_resident (R=1 & R=4) vs router_topk
    {
      constexpr int E512 = 512, K10 = 10, D1536 = 1536;
      uint32_t rng = 0xE5120010u;
      std::vector<float> hlg(4 * E512), hbi(E512);
      for (auto& v : hlg) v = lcg(rng) * 2.0f;
      for (auto& v : hbi) v = lcg(rng) * 0.25f;
      float *dlg = nullptr, *dbi = nullptr, *dtw0 = nullptr, *dtw1 = nullptr, *dcw = nullptr, *dar = nullptr;
      int32_t *dti0 = nullptr, *dti1 = nullptr, *dst = nullptr, *dcr = nullptr, *dcnt = nullptr;
      uint64_t *dpu = nullptr, *dpd = nullptr;
      VX_CK(cudaMalloc(&dlg, hlg.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dbi, hbi.size() * sizeof(float)));
      VX_CK(cudaMalloc(&dti0, 4 * K10 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dti1, 4 * K10 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dtw0, 4 * K10 * sizeof(float)));
      VX_CK(cudaMalloc(&dtw1, 4 * K10 * sizeof(float)));
      VX_CK(cudaMalloc(&dpu, E512 * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&dpd, E512 * sizeof(uint64_t)));
      VX_CK(cudaMalloc(&dst, (E512 + 1) * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dcr, 4 * K10 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dcw, 4 * K10 * sizeof(float)));
      VX_CK(cudaMalloc(&dcnt, 2 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&dar, 4 * D1536 * sizeof(float)));
      VX_CK(cudaMemcpyAsync(dlg, hlg.data(), hlg.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(dbi, hbi.data(), hbi.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      bool ok_e512 = true;
      for (int Rr : {1, 4}) {
        VX_CK(cudaMemsetAsync(dar, 0x3F, static_cast<size_t>(Rr) * D1536 * sizeof(float), s));
        launch_m5_router_topk(dlg, dbi, Rr, E512, K10, false, true, 3.16f, dti0, dtw0, s);
        launch_m5_router_topk_bucket_resident(dlg, dbi, Rr, E512, K10, false, true, 3.16f,
                                              0, E512, D1536, nullptr, 64, nullptr, 64,
                                              dti1, dtw1, dpu, dpd, dst, dcr, dcw, dcnt, dar, s);
        std::vector<int32_t> i0(Rr * K10), i1(Rr * K10), cnt(2);
        std::vector<float> w0(Rr * K10), w1(Rr * K10), ar_chk(Rr * D1536);
        VX_CK(cudaMemcpyAsync(i0.data(), dti0, i0.size() * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(i1.data(), dti1, i1.size() * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(w0.data(), dtw0, w0.size() * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(w1.data(), dtw1, w1.size() * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(cnt.data(), dcnt, 8, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(ar_chk.data(), dar, ar_chk.size() * 4, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));
        if (cnt[1] != Rr * K10) ok_e512 = false;
        for (size_t i = 0; i < i0.size(); ++i) {
          if (i0[i] != i1[i] || std::fabs(w0[i] - w1[i]) > 1e-6f) ok_e512 = false;
        }
        for (float v : ar_chk) {
          if (v != 0.0f) ok_e512 = false;
        }
      }
      check_report("Flash E=512 K_top=10 D_lat=1536 fused router+bucket (R=1/4)", ok_e512, ok_e512 ? 0.0 : 1.0, 0.0);
      cudaFree(dlg); cudaFree(dbi); cudaFree(dti0); cudaFree(dti1); cudaFree(dtw0); cudaFree(dtw1);
      cudaFree(dpu); cudaFree(dpd); cudaFree(dst); cudaFree(dcr); cudaFree(dcw); cudaFree(dcnt); cudaFree(dar);
    }
  }

  // Test 12: Zero-Copy Mapped Pinned GPU<->CPU Handoff (publish_router_mapped, publish_z_a8_mapped,
  //          coherent moe_reduce_cells host_cell_out, and coherent add_inplace across multi-iter overwrites!)
  {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.canMapHostMemory) {
      constexpr int kMaxR = 12, kK = 10, kMaxD = 1536;
      int32_t *d_ids = nullptr, *h_ids = nullptr, *d_ids_m = nullptr;
      float *d_w = nullptr, *h_w = nullptr, *d_w_m = nullptr;
      int8_t *d_zi8 = nullptr, *h_zi8 = nullptr, *d_zi8_m = nullptr;
      float *d_zsc = nullptr, *h_zsc = nullptr, *d_zsc_m = nullptr;
      int32_t *d_zsu = nullptr, *h_zsu = nullptr, *d_zsu_m = nullptr;
      uint32_t *d_rseq = nullptr, *d_zseq = nullptr, *h_rflg = nullptr, *h_zflg = nullptr;
      uint32_t *d_rflg_m = nullptr, *d_zflg_m = nullptr;
      VX_CK(cudaMalloc(&d_ids, kMaxR * kK * sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_w, kMaxR * kK * sizeof(float)));
      VX_CK(cudaMalloc(&d_zi8, kMaxR * kMaxD * sizeof(int8_t)));
      VX_CK(cudaMalloc(&d_zsc, kMaxR * sizeof(float)));
      VX_CK(cudaMalloc(&d_zsu, kMaxR * sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_rseq, sizeof(uint32_t)));
      VX_CK(cudaMalloc(&d_zseq, sizeof(uint32_t)));
      VX_CK(cudaMemset(d_rseq, 0, sizeof(uint32_t)));
      VX_CK(cudaMemset(d_zseq, 0, sizeof(uint32_t)));
      const unsigned mf_flags = cudaHostAllocPortable | cudaHostAllocMapped;
      VX_CK(cudaHostAlloc(&h_ids, kMaxR * kK * sizeof(int32_t), mf_flags));
      VX_CK(cudaHostAlloc(&h_w, kMaxR * kK * sizeof(float), mf_flags));
      VX_CK(cudaHostAlloc(&h_zi8, kMaxR * kMaxD * sizeof(int8_t), mf_flags));
      VX_CK(cudaHostAlloc(&h_zsc, kMaxR * sizeof(float), mf_flags));
      VX_CK(cudaHostAlloc(&h_zsu, kMaxR * sizeof(int32_t), mf_flags));
      VX_CK(cudaHostAlloc(&h_rflg, 64, mf_flags));
      VX_CK(cudaHostAlloc(&h_zflg, 64, mf_flags));
      std::memset(h_rflg, 0, 64);
      std::memset(h_zflg, 0, 64);
      VX_CK(cudaHostGetDevicePointer(&d_ids_m, h_ids, 0));
      VX_CK(cudaHostGetDevicePointer(&d_w_m, h_w, 0));
      VX_CK(cudaHostGetDevicePointer(&d_zi8_m, h_zi8, 0));
      VX_CK(cudaHostGetDevicePointer(&d_zsc_m, h_zsc, 0));
      VX_CK(cudaHostGetDevicePointer(&d_zsu_m, h_zsu, 0));
      VX_CK(cudaHostGetDevicePointer(&d_rflg_m, h_rflg, 0));
      VX_CK(cudaHostGetDevicePointer(&d_zflg_m, h_zflg, 0));

      bool pub_ok = true;
      uint32_t seq_exp = 0;
      uint32_t rng = 0xAA991234u;
      for (int D_cur : {768, 1536}) {
        for (int R_cur : {1, 4, 12}) {
          const int cnt = R_cur * kK;
          std::vector<int32_t> src_ids(cnt);
          std::vector<float> src_w(cnt);
          std::vector<int8_t> src_i8(R_cur * D_cur);
          std::vector<float> src_sc(R_cur);
          std::vector<int32_t> src_su(R_cur);
          for (int i = 0; i < cnt; ++i) {
            src_ids[i] = static_cast<int32_t>((rng = rng * 1664525u + 1013904223u) % 512u);
            src_w[i] = lcg(rng);
          }
          for (int i = 0; i < R_cur * D_cur; ++i) {
            src_i8[i] = static_cast<int8_t>(static_cast<int32_t>((rng = rng * 1664525u + 1013904223u) & 255u) - 128);
          }
          for (int r = 0; r < R_cur; ++r) {
            src_sc[r] = 0.01f + 0.05f * std::fabs(lcg(rng));
            src_su[r] = static_cast<int32_t>(r * 17 - 31);
          }
          VX_CK(cudaMemcpyAsync(d_ids, src_ids.data(), cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
          VX_CK(cudaMemcpyAsync(d_w, src_w.data(), cnt * sizeof(float), cudaMemcpyHostToDevice, s));
          VX_CK(cudaMemcpyAsync(d_zi8, src_i8.data(), src_i8.size(), cudaMemcpyHostToDevice, s));
          VX_CK(cudaMemcpyAsync(d_zsc, src_sc.data(), R_cur * sizeof(float), cudaMemcpyHostToDevice, s));
          VX_CK(cudaMemcpyAsync(d_zsu, src_su.data(), R_cur * sizeof(int32_t), cudaMemcpyHostToDevice, s));
          ++seq_exp;
          launch_m5_publish_router_mapped(d_ids, d_w, d_ids_m, d_w_m, d_rseq, d_rflg_m, cnt, s);
          launch_m5_publish_z_a8_mapped(d_zi8, d_zsc, d_zsu, d_zi8_m, d_zsc_m, d_zsu_m, d_zseq, d_zflg_m, R_cur, D_cur, s);
          VX_CK(cudaStreamSynchronize(s));
          if (*reinterpret_cast<const volatile uint32_t*>(h_rflg) != seq_exp ||
              *reinterpret_cast<const volatile uint32_t*>(h_zflg) != seq_exp) {
            pub_ok = false;
          }
          if (std::memcmp(h_ids, src_ids.data(), cnt * sizeof(int32_t)) != 0 ||
              std::memcmp(h_w, src_w.data(), cnt * sizeof(float)) != 0 ||
              std::memcmp(h_zi8, src_i8.data(), src_i8.size()) != 0 ||
              std::memcmp(h_zsc, src_sc.data(), R_cur * sizeof(float)) != 0 ||
              std::memcmp(h_zsu, src_su.data(), R_cur * sizeof(int32_t)) != 0) {
            pub_ok = false;
          }
        }
      }
      check_report("Mapped pinned GPU->CPU router+z_a8 publish (R=1/4/12)", pub_ok, pub_ok ? 0.0 : 1.0, 0.0);

      // Cross-stream transition regression test: copy_stream D2H -> cudaStreamWaitEvent -> compute stream mapped publish
      // (verifies host spin-poll on h_zflg WITHOUT cudaStreamSynchronize never sees stale copy_stream overwrite!).
      {
        cudaStream_t copy_s = nullptr;
        cudaEvent_t ev_d2h = nullptr;
        VX_CK(cudaStreamCreateWithFlags(&copy_s, cudaStreamNonBlocking));
        VX_CK(cudaEventCreateWithFlags(&ev_d2h, cudaEventDisableTiming));
        int8_t* d_stale_i8 = nullptr;
        float* d_stale_sc = nullptr;
        int32_t* d_stale_su = nullptr;
        VX_CK(cudaMalloc(&d_stale_i8, kMaxR * kMaxD * sizeof(int8_t)));
        VX_CK(cudaMalloc(&d_stale_sc, kMaxR * sizeof(float)));
        VX_CK(cudaMalloc(&d_stale_su, kMaxR * sizeof(int32_t)));
        bool xstream_ok = true;
        for (int iter = 0; iter < 8; ++iter) {
          const int R_new = (iter & 1) ? 4 : 1;
          const int D_cur = (iter & 2) ? 1536 : 768;
          std::vector<int8_t> stale_i8(kMaxR * D_cur, static_cast<int8_t>(0x55 ^ iter));
          std::vector<float> stale_sc(kMaxR, -99.0f - static_cast<float>(iter));
          std::vector<int32_t> stale_su(kMaxR, -7777 - iter);
          std::vector<int8_t> fresh_i8(R_new * D_cur);
          std::vector<float> fresh_sc(R_new);
          std::vector<int32_t> fresh_su(R_new);
          for (int i = 0; i < R_new * D_cur; ++i) {
            fresh_i8[i] = static_cast<int8_t>(static_cast<int32_t>((rng = rng * 1664525u + 1013904223u) & 255u) - 128);
          }
          for (int r = 0; r < R_new; ++r) {
            fresh_sc[r] = 0.02f + 0.03f * static_cast<float>(r + iter);
            fresh_su[r] = 1000 + iter * 31 + r;
          }
          VX_CK(cudaMemcpyAsync(d_stale_i8, stale_i8.data(), stale_i8.size(), cudaMemcpyHostToDevice, copy_s));
          VX_CK(cudaMemcpyAsync(d_stale_sc, stale_sc.data(), stale_sc.size() * sizeof(float), cudaMemcpyHostToDevice, copy_s));
          VX_CK(cudaMemcpyAsync(d_stale_su, stale_su.data(), stale_su.size() * sizeof(int32_t), cudaMemcpyHostToDevice, copy_s));
          // Simulate unconsumed prefill D2H on copy_stream into the shared h_zi8/h_zsc/h_zsu buffers!
          VX_CK(cudaMemcpyAsync(h_zi8, d_stale_i8, stale_i8.size(), cudaMemcpyDeviceToHost, copy_s));
          VX_CK(cudaMemcpyAsync(h_zsc, d_stale_sc, stale_sc.size() * sizeof(float), cudaMemcpyDeviceToHost, copy_s));
          VX_CK(cudaMemcpyAsync(h_zsu, d_stale_su, stale_su.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, copy_s));
          VX_CK(cudaEventRecord(ev_d2h, copy_s));

          VX_CK(cudaMemcpyAsync(d_zi8, fresh_i8.data(), fresh_i8.size(), cudaMemcpyHostToDevice, s));
          VX_CK(cudaMemcpyAsync(d_zsc, fresh_sc.data(), R_new * sizeof(float), cudaMemcpyHostToDevice, s));
          VX_CK(cudaMemcpyAsync(d_zsu, fresh_su.data(), R_new * sizeof(int32_t), cudaMemcpyHostToDevice, s));
          // Ordered handoff: compute stream waits on ev_d2h before mapped publish overwrites h_zi8/h_zsc/h_zsu!
          VX_CK(cudaStreamWaitEvent(s, ev_d2h, 0));
          ++seq_exp;
          launch_m5_publish_z_a8_mapped(d_zi8, d_zsc, d_zsu, d_zi8_m, d_zsc_m, d_zsu_m, d_zseq, d_zflg_m, R_new, D_cur, s);
          (void)cudaStreamQuery(copy_s);
          (void)cudaStreamQuery(s);
          const volatile uint32_t* zflg_v = h_zflg;
          uint32_t spins = 0;
          while (static_cast<int32_t>(*zflg_v - seq_exp) < 0) {
            if ((++spins & 4095u) == 0u) {
              if (cudaStreamQuery(s) == cudaSuccess) break;
            }
          }
          std::atomic_thread_fence(std::memory_order_acquire);
          if (static_cast<int32_t>(*zflg_v - seq_exp) < 0 ||
              std::memcmp(h_zi8, fresh_i8.data(), fresh_i8.size()) != 0 ||
              std::memcmp(h_zsc, fresh_sc.data(), R_new * sizeof(float)) != 0 ||
              std::memcmp(h_zsu, fresh_su.data(), R_new * sizeof(int32_t)) != 0) {
            xstream_ok = false;
          }
          VX_CK(cudaStreamSynchronize(copy_s));
          VX_CK(cudaStreamSynchronize(s));
        }
        check_report("Cross-stream copy_stream D2H -> mapped z_a8 publish (8-iter spin)", xstream_ok, xstream_ok ? 0.0 : 1.0, 0.0);
        cudaFree(d_stale_i8); cudaFree(d_stale_sc); cudaFree(d_stale_su);
        cudaEventDestroy(ev_d2h);
        cudaStreamDestroy(copy_s);
      }

      // Multi-iteration CPU->GPU coherent read test (proves zero stale L1/L2 caching on repeated mapped writes!)
      constexpr int R_c = 4, D_c = 768, kGpuC = 3, kCpuC = 5, kTotC = kGpuC + kCpuC;
      float *d_gpu_cells = nullptr, *d_z_out = nullptr, *h_cpu_cells = nullptr, *d_cpu_cells_m = nullptr;
      float *h_cpu_z = nullptr, *d_cpu_z_m = nullptr;
      int32_t *d_crow = nullptr, *d_cord = nullptr;
      VX_CK(cudaMalloc(&d_gpu_cells, kGpuC * D_c * sizeof(float)));
      VX_CK(cudaMalloc(&d_z_out, R_c * D_c * sizeof(float)));
      VX_CK(cudaMalloc(&d_crow, kTotC * sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_cord, kTotC * sizeof(int32_t)));
      VX_CK(cudaHostAlloc(&h_cpu_cells, kCpuC * D_c * sizeof(float), mf_flags));
      VX_CK(cudaHostAlloc(&h_cpu_z, R_c * D_c * sizeof(float), mf_flags));
      VX_CK(cudaHostGetDevicePointer(&d_cpu_cells_m, h_cpu_cells, 0));
      VX_CK(cudaHostGetDevicePointer(&d_cpu_z_m, h_cpu_z, 0));
      const int32_t h_crow[kTotC] = {0, 1, 2, 0, 1, 2, 3, 0};
      const int32_t h_cord[kTotC] = {3, 0, 4, 1, 5, 2, 6, 7};  // interleaved CPU/GPU ascending order!
      VX_CK(cudaMemcpyAsync(d_crow, h_crow, sizeof(h_crow), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_cord, h_cord, sizeof(h_cord), cudaMemcpyHostToDevice, s));
      bool coh_ok = true;
      double max_coh = 0.0;
      for (int iter = 0; iter < 5; ++iter) {
        std::vector<float> gpu_c(kGpuC * D_c);
        for (size_t i = 0; i < gpu_c.size(); ++i) gpu_c[i] = lcg(rng);
        for (int i = 0; i < kCpuC * D_c; ++i) h_cpu_cells[i] = lcg(rng) + static_cast<float>(iter);
        for (int i = 0; i < R_c * D_c; ++i) h_cpu_z[i] = lcg(rng) - static_cast<float>(iter);
        VX_CK(cudaMemcpyAsync(d_gpu_cells, gpu_c.data(), gpu_c.size() * sizeof(float), cudaMemcpyHostToDevice, s));
        VX_CK(cudaMemsetAsync(d_z_out, 0, R_c * D_c * sizeof(float), s));
        launch_m5_moe_reduce_cells(d_gpu_cells, d_crow, kTotC, R_c, D_c, d_z_out, s,
                                   nullptr, d_cord, d_cpu_cells_m, kGpuC);
        launch_m5_add_inplace(d_z_out, d_cpu_z_m, static_cast<int64_t>(R_c) * D_c, s, true);
        std::vector<float> got(R_c * D_c);
        VX_CK(cudaMemcpyAsync(got.data(), d_z_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));
        for (int r = 0; r < R_c; ++r) {
          for (int d = 0; d < D_c; ++d) {
            float ref = 0.0f;
            for (int k = 0; k < kTotC; ++k) {
              const int c = h_cord[k];
              if (h_crow[c] == r) {
                ref += (c >= kGpuC) ? h_cpu_cells[(c - kGpuC) * D_c + d] : gpu_c[c * D_c + d];
              }
            }
            ref += h_cpu_z[r * D_c + d];
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &got[r * D_c + d], 4);
            std::memcpy(&bb, &ref, 4);
            if (ba != bb) coh_ok = false;
            max_coh = std::max(max_coh, std::fabs(static_cast<double>(got[r * D_c + d]) - static_cast<double>(ref)));
          }
        }
      }
      check_report("Mapped CPU->GPU coherent reduce+add_inplace (5-iter bit-exact)", coh_ok, max_coh, 0.0);

      cudaFree(d_ids); cudaFree(d_w); cudaFree(d_zi8); cudaFree(d_zsc); cudaFree(d_zsu);
      cudaFree(d_rseq); cudaFree(d_zseq);
      cudaFreeHost(h_ids); cudaFreeHost(h_w); cudaFreeHost(h_zi8); cudaFreeHost(h_zsc); cudaFreeHost(h_zsu);
      cudaFreeHost(h_rflg); cudaFreeHost(h_zflg);
      cudaFree(d_gpu_cells); cudaFree(d_z_out); cudaFree(d_crow); cudaFree(d_cord);
      cudaFreeHost(h_cpu_cells); cudaFreeHost(h_cpu_z);
    }
  }

  // Portable GPU MXFP4 Row-Major <-> Neuron-Major Transpose parity check (covers both vec68 and ragged non-128 fallback!)
  {
    const int shapes[2][2] = {{1536, 4096}, {1536, 1792}};
    bool tr_ok = true;
    double worst_diff = 0.0;
    double worst_ss_rel = 0.0;
    const float kE2m1Host[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                 -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    auto deq_mxfp4_host = [&](const uint8_t* buf, int r, int c, int cols) -> float {
      const int nb = cols >> 5;
      const uint8_t* blk = buf + (static_cast<size_t>(r) * nb + (c >> 5)) * 17;
      const uint8_t e = blk[0];
      if (e == 0u || e == 0xFFu) return 0.0f;
      uint32_t eb = static_cast<uint32_t>(e) << 23;
      float sc = 0.0f;
      std::memcpy(&sc, &eb, 4);
      const int j = c & 31;
      const uint8_t b = blk[1 + (j & 15)];
      const uint8_t nib = (j < 16) ? (b & 0x0Fu) : (b >> 4);
      return kE2m1Host[nib] * sc;
    };
    for (int si = 0; si < 2; ++si) {
      const int R_t = shapes[si][0], C_t = shapes[si][1];
      const size_t nbytes = static_cast<size_t>(R_t) * static_cast<size_t>(C_t >> 5) * 17;
      std::vector<uint8_t> h_src(nbytes), h_nm(nbytes), h_back(nbytes);
      for (size_t i = 0; i < nbytes; ++i) {
        const uint32_t v = static_cast<uint32_t>((i * 1103515245u + 12345u) >> 16);
        // Set valid UE8M0 exponents [124..129] on scale bytes so values stay clean & finite
        h_src[i] = ((i % 17) == 0) ? static_cast<uint8_t>(124u + (v % 6u)) : static_cast<uint8_t>(v & 0xFFu);
      }
      uint8_t *d_s = nullptr, *d_nm = nullptr, *d_bk = nullptr;
      float* d_ss = nullptr;
      VX_CK(cudaMalloc(&d_s, nbytes));
      VX_CK(cudaMalloc(&d_nm, nbytes));
      VX_CK(cudaMalloc(&d_bk, nbytes));
      VX_CK(cudaMalloc(&d_ss, static_cast<size_t>(C_t) * sizeof(float)));
      VX_CK(cudaMemcpyAsync(d_s, h_src.data(), nbytes, cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemsetAsync(d_ss, 0, static_cast<size_t>(C_t) * sizeof(float), s));
      launch_m5_mxfp4_transpose_nm(d_s, R_t, C_t, d_nm, d_ss, s);
      launch_m5_mxfp4_transpose_nm(d_nm, C_t, R_t, d_bk, nullptr, s);
      VX_CK(cudaMemcpyAsync(h_back.data(), d_bk, nbytes, cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      if (si == 0) {
        // Verify batched launcher produces 100% bit-exact output vs single-expert launcher on 2 vec68 experts.
        uint8_t* d_bk_b = nullptr;
        VX_CK(cudaMalloc(&d_bk_b, nbytes));
        const uint8_t* bs2[2] = {d_nm, d_nm};
        uint8_t* bd2[2] = {d_bk, d_bk_b};
        int br2[2] = {C_t, C_t};
        launch_m5_mxfp4_transpose_nm_batch(bs2, bd2, br2, R_t, 2, s);
        std::vector<uint8_t> h_bk0(nbytes), h_bk1(nbytes);
        VX_CK(cudaMemcpyAsync(h_bk0.data(), d_bk, nbytes, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaMemcpyAsync(h_bk1.data(), d_bk_b, nbytes, cudaMemcpyDeviceToHost, s));
        VX_CK(cudaStreamSynchronize(s));
        if (h_bk0 != h_back || h_bk1 != h_back) tr_ok = false;
        cudaFree(d_bk_b);
      } else {
        const uint8_t* bs1[1] = {d_nm};
        uint8_t* bd1[1] = {d_bk};
        int br1[1] = {C_t};
        launch_m5_mxfp4_transpose_nm_batch(bs1, bd1, br1, R_t, 1, s);
      }
      std::vector<float> h_ss(static_cast<size_t>(C_t), 0.0f);
      VX_CK(cudaMemcpyAsync(h_nm.data(), d_nm, nbytes, cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(h_back.data(), d_bk, nbytes, cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(h_ss.data(), d_ss, static_cast<size_t>(C_t) * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      for (int c = 0; c < C_t; c += 29) {
        double ref_ss = 0.0;
        for (int r = 0; r < R_t; ++r) {
          const float v_src = deq_mxfp4_host(h_src.data(), r, c, C_t);
          ref_ss += static_cast<double>(v_src) * static_cast<double>(v_src);
          if ((r & 31) == 0) {
            const float v_nm = deq_mxfp4_host(h_nm.data(), c, r, R_t);
            if (!std::isfinite(v_nm)) tr_ok = false;
            const double df = std::fabs(static_cast<double>(v_nm) - static_cast<double>(v_src));
            worst_diff = std::max(worst_diff, df);
          }
        }
        const double rel = std::fabs(static_cast<double>(h_ss[static_cast<size_t>(c)]) - ref_ss) / std::max(ref_ss, 1e-6);
        worst_ss_rel = std::max(worst_ss_rel, rel);
        if (rel > 1e-4) tr_ok = false;
      }
      cudaFree(d_s); cudaFree(d_nm); cudaFree(d_bk); cudaFree(d_ss);
    }
    check_report("Portable GPU MXFP4 Row<->NM transpose (vec68 + ragged 1792)", tr_ok && worst_ss_rel < 1e-4, worst_diff, worst_ss_rel);
  }

  cudaStreamDestroy(s);
  return fails;
}

}  // namespace vx::mistral5::kern
