#pragma once
// Device-side basics shared by core execution kernels.
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "core/error.h"
#if defined(__CUDACC__)
#include "gpu/arch_policy.cuh"
#endif

namespace vx {
constexpr const char* vx_file_basename(const char* path) noexcept {
  if (!path) return "";
  const char* base = path;
  for (const char* p = path; *p != '\0'; ++p) {
    if (*p == '/' || *p == '\\') base = p + 1;
  }
  return base;
}
}  // namespace vx

#define VX_CK(x)                                                                                               \
  do {                                                                                                         \
    const cudaError_t vx_e_ = (x);                                                                             \
    if (vx_e_ != cudaSuccess) {                                                                                \
      if (vx_e_ == cudaErrorMemoryAllocation) {                                                                \
        (void)cudaGetLastError();                                                                              \
        ::vx::fail_resource(-1, "CUDA {} at {}:{}: {}", #x, ::vx::vx_file_basename(__FILE__), __LINE__,        \
                            cudaGetErrorString(vx_e_));                                                        \
      }                                                                                                        \
      int vx_dev_ = -1;                                                                                        \
      if (cudaGetDevice(&vx_dev_) != cudaSuccess) vx_dev_ = -1;                                                \
      ::vx::fail_device(vx_dev_, "CUDA {} at {}:{}: {}", #x, ::vx::vx_file_basename(__FILE__), __LINE__,       \
                        cudaGetErrorString(vx_e_));                                                            \
    }                                                                                                          \
  } while (0)

#define VX_CK_ALLOC(x)                                                                                         \
  do {                                                                                                         \
    const cudaError_t vx_pre_ = cudaPeekAtLastError();                                                         \
    if (vx_pre_ != cudaSuccess) {                                                                              \
      int vx_dev_ = -1;                                                                                        \
      if (cudaGetDevice(&vx_dev_) != cudaSuccess) vx_dev_ = -1;                                                \
      ::vx::fail_device(vx_dev_, "CUDA {} at {}:{}: {}", #x, ::vx::vx_file_basename(__FILE__), __LINE__,       \
                        cudaGetErrorString(vx_pre_));                                                          \
    }                                                                                                          \
    const cudaError_t vx_e_ = (x);                                                                             \
    if (vx_e_ != cudaSuccess) {                                                                                \
      if (vx_e_ == cudaErrorMemoryAllocation) {                                                                \
        (void)cudaGetLastError();                                                                              \
        ::vx::fail_resource(-1, "CUDA {} at {}:{}: {}", #x, ::vx::vx_file_basename(__FILE__), __LINE__,        \
                            cudaGetErrorString(vx_e_));                                                        \
      }                                                                                                        \
      int vx_dev_ = -1;                                                                                        \
      if (cudaGetDevice(&vx_dev_) != cudaSuccess) vx_dev_ = -1;                                                \
      ::vx::fail_device(vx_dev_, "CUDA {} at {}:{}: {}", #x, ::vx::vx_file_basename(__FILE__), __LINE__,       \
                        cudaGetErrorString(vx_e_));                                                            \
    }                                                                                                          \
  } while (0)

// Stream priority control: VX_MAIN_PRIO=1 main stream high, 2 = main + S3 pull / refill high; 0 = unchanged
namespace vx_fd {
inline int main_prio_level() {
  // Production default: main stream high priority (1) unless VX_MAIN_PRIO=0
  static const int v = [] { const char* e = std::getenv("VX_MAIN_PRIO"); return e ? std::atoi(e) : 1; }();
  return v;
}
inline cudaError_t create_prio_stream(cudaStream_t* s, bool high) {
  if (!high) return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
  int least = 0, greatest = 0;
  const cudaError_t e = cudaDeviceGetStreamPriorityRange(&least, &greatest);
  if (e != cudaSuccess) return e;
  return cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, greatest);
}
inline unsigned long long graph_inst_flags() {
  return main_prio_level() > 0 ? static_cast<unsigned long long>(cudaGraphInstantiateFlagUseNodePriority) : 0ull;
}
}  // namespace vx_fd

#if defined(__CUDACC__)
namespace vx::kern {

__device__ __forceinline__ float f16f(uint32_t bits) { return __half2float(__ushort_as_half(static_cast<unsigned short>(bits))); }
__device__ __forceinline__ float bf16f(uint32_t bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.f / (1.f + expf(-x)); }

// L2 streaming loads (L2-cs): weight words are read once per window, so with
// VX_L2CS = 1 wld() streams them through L1 / L2 as evict-first (ld.global.cs.nc) and the kernels' code, x and small
// tables stay in L2; sld() / sst() do the same for the GDN state a window reads once and writes once. Only together with
// the expert streams (dense_expert.cuh / hc3_expert.cuh) so both dense and routed-expert weights stream evict-first.
// VX_L2CS = 1 (default) streams weight/GDN-state words; VX_L2CS = 0 keeps the old evict-normal loads / stores. Same words either way: bits unchanged.
#ifndef VX_L2CS
#define VX_L2CS 1
#endif
#if !VX_L2CS
__device__ __forceinline__ uint32_t wld(const uint32_t* p) { return __ldg(p); }
__device__ __forceinline__ uint2 wld(const uint2* p) { return __ldg(p); }
__device__ __forceinline__ uint4 wld(const uint4* p) { return __ldg(p); }
__device__ __forceinline__ float4 wld(const float4* p) { return __ldg(p); }
__device__ __forceinline__ float sld(const float* p) { return *p; }
__device__ __forceinline__ void sst(float* p, float v) { *p = v; }
#else
__device__ __forceinline__ uint32_t wld(const uint32_t* p) { uint32_t v; asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint2 wld(const uint2* p) { uint2 v; asm("ld.global.cs.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ uint4 wld(const uint4* p) {
  uint4 v;
  asm("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ float4 wld(const float4* p) {
  float4 v;
  asm("ld.global.cs.nc.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ float sld(const float* p) { return __ldcs(p); }
__device__ __forceinline__ void sst(float* p, float v) { __stcs(p, v); }
#endif

// Sum over the `W` lanes of a lane group (W a power of two dividing 32), always the same butterfly order.
template <int W>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
  for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Warp-wide max of a non-negative finite float (amax = fabsf(x) >= 0). On sm_80+, IEEE-754 non-negative floats are
// order-isomorphic to uint32_t (+0.0f and -0.0f both map to 0.0f after fabsf), so hardware redux.sync.max.u32 is
// 0-ULP bit-identical to the 5-step fmaxf butterfly in 1 instruction.
__device__ __forceinline__ float warp_max_pos_f32(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t u = __float_as_uint(v);
  uint32_t r;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(u));
  return __uint_as_float(r);
#else
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
#endif
}

// Warp-wide exact integer sum across all 32 lanes (hardware redux.sync.add.s32 on sm_80+).
__device__ __forceinline__ int warp_sum_s32(int v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int r;
  asm volatile("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
  return r;
#else
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
#endif
}

// Block-wide sum of one float per thread (blockDim.x a multiple of 32, <= 1024), fixed order. `sh` holds 32 floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
  v = group_sum<32>(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  float t = l < nw ? sh[l] : 0.f;
  t = group_sum<32>(t);
  return t;  // every thread gets the total
}

// Little-endian bytes [p, p + 4*NW) read as NW aligned 32-bit words even when p is only 2-byte aligned: aligned loads
// plus funnel shifts (the buffers are padded so the extra word read past the end is in bounds).
template <int NW>
struct Words {
  uint32_t w[NW];
  __device__ __forceinline__ void load(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t sh = static_cast<uint32_t>(a & 3) * 8;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && VX_L2CS
    uint32_t prev = wld(q);
#pragma unroll
    for (int i = 0; i < NW; ++i) {
      const uint32_t next = (i + 1 < NW || sh != 0) ? wld(q + i + 1) : 0u;
      w[i] = __funnelshift_r(prev, next, sh);
      prev = next;
    }
#else
    uint32_t prev = __ldg(q);
#pragma unroll
    for (int i = 0; i < NW; ++i) {
      const uint32_t next = (i + 1 < NW || sh != 0) ? __ldg(q + i + 1) : 0u;
      w[i] = __funnelshift_r(prev, next, sh);
      prev = next;
    }
#endif
  }
  __device__ __forceinline__ uint32_t byte(int i) const { return (w[i >> 2] >> ((i & 3) * 8)) & 0xffu; }
  __device__ __forceinline__ uint32_t u16(int i) const { return byte(i) | (byte(i + 1) << 8); }
  __device__ __forceinline__ uint32_t u32(int i) const {
    return byte(i) | (byte(i + 1) << 8) | (byte(i + 2) << 16) | (byte(i + 3) << 24);
  }
};

// i-quant lookup tables (copied from src/quant/ggml_tables.h at init; ggml MIT). Marked static __device__ so multiple
// CUDA translation units (src/gpu/engine.cu, src/gpu/engine_kcheck.cu) can compile in parallel with -rdc=false.
static __device__ uint64_t d_iq2xxs_grid[256];
static __device__ uint64_t d_iq2xs_grid[512];
static __device__ uint64_t d_iq2s_grid[1024];
static __device__ uint32_t d_iq3xxs_grid[256];
static __device__ uint32_t d_iq3s_grid[512];
static __device__ uint8_t d_ksigns_iq2xs[128];
static __device__ int8_t d_kvalues_iq4nl[16];
static __device__ uint32_t d_iq1s_grid_gpu[2048];

}  // namespace vx::kern
#endif
