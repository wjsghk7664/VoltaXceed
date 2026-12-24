#pragma once
// Volta sm_70 2-Stage Column-Decoupled Parallel WY Gated-DeltaNet Prefill
//   Stage 1 (grid = dim3(v_heads, nch_max, ng), 256 threads, 29.8 KB SMEM -> 3 CTAs/SM on V100):
//     Computes K*K^T, Q*K^T -> Pm, T = (I + A)^-1, W = Tp * K, and slice-blocked U0 = Tpp * V
//     in parallel across all 32-token chunks (1x WY math instead of 4x redundant recomputation,
//     1,536..6,144 CTAs at 4K saturating all 80 V100 SMs).
//   Stage 2 (grid = dim3(v_heads, 4, ng), 256 threads, 41.2 KB SMEM <= 48 KB -> 2 CTAs/SM on V100):
//     Minimal sequential 128x32 per-slice state recurrence S + output O write via native Volta
//     mma.sync.aligned.m8n8k4.{row.row, col.row} with T^-1 completely off the critical path.
//   Scratch memory is borrowed from idle MoE workspace buffers (PG.h / PB.h) during GDN layers
//   for zero extra VRAM footprint on tight 16 GB configurations.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "kern/pf_ops.cuh"

namespace vx::gpu {

namespace volta_wy2 {

using namespace vx::kern;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void wy2_mma_row_col(float (&c)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void wy2_mma_row_row(float (&c)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void wy2_mma_col_row(float (&c)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#else
__device__ __forceinline__ uint2 wy2_transpose_4x4(uint2 u) {
  const int l4 = threadIdx.x & 3;
  const uint32_t v0 = (l4 & 2) ? u.y : u.x;
  const uint32_t v1 = __shfl_xor_sync(0xffffffffu, (l4 & 2) ? u.x : u.y, 2);
  const uint32_t r01 = (l4 & 2) ? v1 : v0;
  const uint32_t r23 = (l4 & 2) ? v0 : v1;
  const uint32_t r01_p = __shfl_xor_sync(0xffffffffu, r01, 1);
  const uint32_t r23_p = __shfl_xor_sync(0xffffffffu, r23, 1);
  uint2 out;
  out.x = (l4 & 1) ? __byte_perm(r01_p, r01, 0x7632u) : __byte_perm(r01, r01_p, 0x5410u);
  out.y = (l4 & 1) ? __byte_perm(r23_p, r23, 0x7632u) : __byte_perm(r23, r23_p, 0x5410u);
  return out;
}

__device__ __forceinline__ void wy2_mma_row_col(float (&d)[8], uint2 a, uint2 b) {
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int src_r0 = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int src_r1 = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a.x, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a.y, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a.x, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a.y, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int cD = (lane & 2) + (ci & 1) + 4 * (ci >> 1);
    const int src_c = 4 * q + (cD & 3) + 16 * (cD >> 2);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b.x, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b.y, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
}

__device__ __forceinline__ void wy2_mma_row_row(float (&d)[8], uint2 a, uint2 b) {
  wy2_mma_row_col(d, a, wy2_transpose_4x4(b));
}

__device__ __forceinline__ void wy2_mma_col_row(float (&d)[8], uint2 a, uint2 b) {
  wy2_mma_row_col(d, wy2_transpose_4x4(a), wy2_transpose_4x4(b));
}
#endif

struct PfGdnVoltaChunkMap {
  int32_t slot_off[64];
};

struct PfGdnVoltaBufs {
  __half* W = nullptr;     // [HV][total_slots][32][128]
  __half* U0 = nullptr;    // [HV][total_slots][4][32][32] (slice-blocked for coalesced Stage 2 reads)
  __half* Pm = nullptr;    // [HV][total_slots][32][32]
  __half* Kh = nullptr;    // [HK][total_slots][32][128]
  __half* Qh = nullptr;    // [HK][total_slots][32][128]
  float* scal = nullptr;   // [HV][total_slots][68] ([0..31]=gam, [32..63]=dcv, [64]=gcv)
  int total_slots = 0;
};

struct PfGdnVoltaDevWs {
  std::mutex mu;
  void* base = nullptr;
  size_t bytes = 0;
};

inline PfGdnVoltaDevWs& gdn_volta_ws_dev(int dev) {
  static PfGdnVoltaDevWs ws[64]{};
  return ws[dev];
}

inline bool pf_volta_gdn_wy2_enabled() {
  static const int on = [] {
    const char* e = std::getenv("VX_PF_GDN_WY2");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  return on != 0;
}

inline bool ensure_gdn_volta_ws(int dev, int HK, int HV, int total_slots,
                                void* ext0, size_t ext0_bytes,
                                void* ext1, size_t ext1_bytes,
                                PfGdnVoltaBufs& out, cudaStream_t s) {
  if (dev < 0 || dev >= 64 || HK <= 0 || HV <= 0 || total_slots <= 0) return false;

  auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
  const size_t sz_W = align256(static_cast<size_t>(HV) * static_cast<size_t>(total_slots) * 4096ull * sizeof(__half));
  const size_t sz_U0 = align256(static_cast<size_t>(HV) * static_cast<size_t>(total_slots) * 4096ull * sizeof(__half));
  const size_t sz_Pm = align256(static_cast<size_t>(HV) * static_cast<size_t>(total_slots) * 1024ull * sizeof(__half));
  const size_t sz_Kh = align256(static_cast<size_t>(HK) * static_cast<size_t>(total_slots) * 4096ull * sizeof(__half));
  const size_t sz_Qh = align256(static_cast<size_t>(HK) * static_cast<size_t>(total_slots) * 4096ull * sizeof(__half));
  const size_t sz_sc = align256(static_cast<size_t>(HV) * static_cast<size_t>(total_slots) * 68ull * sizeof(float));

  // Primary zero-VRAM-overhead path: carve from idle MoE workspace buffers (PG.h / PB.h).
  if (ext0 != nullptr && ext0_bytes > 0) {
    auto align_ptr = [](void* base, size_t cap, uint8_t*& p_out, size_t& rem_out) {
      if (!base || cap < 256) {
        p_out = nullptr;
        rem_out = 0;
        return;
      }
      const uintptr_t raw = reinterpret_cast<uintptr_t>(base);
      const uintptr_t aligned = (raw + 255ull) & ~uintptr_t(255ull);
      const size_t pad = static_cast<size_t>(aligned - raw);
      if (pad >= cap) {
        p_out = nullptr;
        rem_out = 0;
        return;
      }
      p_out = reinterpret_cast<uint8_t*>(aligned);
      rem_out = cap - pad;
    };
    uint8_t *p0 = nullptr, *p1 = nullptr;
    size_t r0 = 0, r1 = 0;
    align_ptr(ext0, ext0_bytes, p0, r0);
    align_ptr(ext1, ext1_bytes, p1, r1);
    auto carve = [&](size_t need) -> void* {
      if (p0 && r0 >= need) {
        void* res = p0;
        p0 += need;
        r0 -= need;
        return res;
      }
      if (p1 && r1 >= need) {
        void* res = p1;
        p1 += need;
        r1 -= need;
        return res;
      }
      return nullptr;
    };
    void* bW = carve(sz_W);
    void* bU0 = carve(sz_U0);
    void* bKh = carve(sz_Kh);
    void* bQh = carve(sz_Qh);
    void* bPm = carve(sz_Pm);
    void* bSc = carve(sz_sc);
    if (bW && bU0 && bKh && bQh && bPm && bSc) {
      out.W = static_cast<__half*>(bW);
      out.U0 = static_cast<__half*>(bU0);
      out.Kh = static_cast<__half*>(bKh);
      out.Qh = static_cast<__half*>(bQh);
      out.Pm = static_cast<__half*>(bPm);
      out.scal = static_cast<float*>(bSc);
      out.total_slots = total_slots;
      return true;
    }
    return false;  // Do not inflate permanent VRAM when an engine workspace is active but tight.
  }

  // Standalone fallback (e.g. small synthetic --kcheck test without PfWorkspace borrow):
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
  const size_t need = sz_W + sz_U0 + sz_Pm + sz_Kh + sz_Qh + sz_sc;
  if (need > (128ull << 20)) return false;

  auto& W = gdn_volta_ws_dev(dev);
  std::lock_guard<std::mutex> lk(W.mu);
  if (need > W.bytes) {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    constexpr size_t kGuardB = (128ull << 20);
    if (free_b + W.bytes < need + kGuardB) return false;
    if (W.base) {
      (void)cudaStreamSynchronize(s);
      (void)cudaFree(W.base);
      W.base = nullptr;
      W.bytes = 0;
    }
    if (cudaMalloc(&W.base, need) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    W.bytes = need;
  }
  uint8_t* p = reinterpret_cast<uint8_t*>(W.base);
  out.W = reinterpret_cast<__half*>(p); p += sz_W;
  out.U0 = reinterpret_cast<__half*>(p); p += sz_U0;
  out.Pm = reinterpret_cast<__half*>(p); p += sz_Pm;
  out.Kh = reinterpret_cast<__half*>(p); p += sz_Kh;
  out.Qh = reinterpret_cast<__half*>(p); p += sz_Qh;
  out.scal = reinterpret_cast<float*>(p);
  out.total_slots = total_slots;
  return true;
}

inline bool pf_volta_gdn_wy2_ch64_enabled() {
  static const int on = [] {
    const char* e = std::getenv("VX_PF_GDN_WY2_CH64");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  return on != 0;
}

// CH=64 buffer view: W/U0/Kh/Qh are [64][128], Pm stores 3 lower-triangular 32x32 blocks (P00, P10, P11),
// scal stores [0..63]=gam, [64..127]=dcv, [128]=gcv (132 floats).
inline bool ensure_gdn_volta_ws64(int dev, int HK, int HV, int total_slots64,
                                  void* ext0, size_t ext0_bytes,
                                  void* ext1, size_t ext1_bytes,
                                  PfGdnVoltaBufs& out, cudaStream_t s) {
  if (dev < 0 || dev >= 64 || HK <= 0 || HV <= 0 || total_slots64 <= 0) return false;
  auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
  const size_t sz_W = align256(static_cast<size_t>(HV) * static_cast<size_t>(total_slots64) * 8192ull * sizeof(__half));
  const size_t sz_U0 = align256(static_cast<size_t>(HV) * static_cast<size_t>(total_slots64) * 8192ull * sizeof(__half));
  const size_t sz_Pm = align256(static_cast<size_t>(HV) * static_cast<size_t>(total_slots64) * 3072ull * sizeof(__half));
  const size_t sz_Kh = align256(static_cast<size_t>(HK) * static_cast<size_t>(total_slots64) * 8192ull * sizeof(__half));
  const size_t sz_Qh = align256(static_cast<size_t>(HK) * static_cast<size_t>(total_slots64) * 8192ull * sizeof(__half));
  const size_t sz_sc = align256(static_cast<size_t>(HV) * static_cast<size_t>(total_slots64) * 132ull * sizeof(float));

  if (ext0 != nullptr && ext0_bytes > 0) {
    auto align_ptr = [](void* base, size_t cap, uint8_t*& p_out, size_t& rem_out) {
      if (!base || cap < 256) { p_out = nullptr; rem_out = 0; return; }
      const uintptr_t raw = reinterpret_cast<uintptr_t>(base);
      const uintptr_t aligned = (raw + 255ull) & ~uintptr_t(255ull);
      const size_t pad = static_cast<size_t>(aligned - raw);
      if (pad >= cap) { p_out = nullptr; rem_out = 0; return; }
      p_out = reinterpret_cast<uint8_t*>(aligned);
      rem_out = cap - pad;
    };
    uint8_t *p0 = nullptr, *p1 = nullptr;
    size_t r0 = 0, r1 = 0;
    align_ptr(ext0, ext0_bytes, p0, r0);
    align_ptr(ext1, ext1_bytes, p1, r1);
    auto carve = [&](size_t need) -> void* {
      if (p0 && r0 >= need) { void* res = p0; p0 += need; r0 -= need; return res; }
      if (p1 && r1 >= need) { void* res = p1; p1 += need; r1 -= need; return res; }
      return nullptr;
    };
    void* bW = carve(sz_W);
    void* bU0 = carve(sz_U0);
    void* bKh = carve(sz_Kh);
    void* bQh = carve(sz_Qh);
    void* bPm = carve(sz_Pm);
    void* bSc = carve(sz_sc);
    if (bW && bU0 && bKh && bQh && bPm && bSc) {
      out.W = static_cast<__half*>(bW);
      out.U0 = static_cast<__half*>(bU0);
      out.Kh = static_cast<__half*>(bKh);
      out.Qh = static_cast<__half*>(bQh);
      out.Pm = static_cast<__half*>(bPm);
      out.scal = static_cast<float*>(bSc);
      out.total_slots = total_slots64;
      return true;
    }
    return false;
  }

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
  const size_t need = sz_W + sz_U0 + sz_Pm + sz_Kh + sz_Qh + sz_sc;
  if (need > (128ull << 20)) return false;
  auto& W = gdn_volta_ws_dev(dev);
  std::lock_guard<std::mutex> lk(W.mu);
  if (need > W.bytes) {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    constexpr size_t kGuardB = (128ull << 20);
    if (free_b + W.bytes < need + kGuardB) return false;
    if (W.base) { (void)cudaStreamSynchronize(s); (void)cudaFree(W.base); W.base = nullptr; W.bytes = 0; }
    if (cudaMalloc(&W.base, need) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    W.bytes = need;
  }
  uint8_t* p = reinterpret_cast<uint8_t*>(W.base);
  out.W = reinterpret_cast<__half*>(p); p += sz_W;
  out.U0 = reinterpret_cast<__half*>(p); p += sz_U0;
  out.Pm = reinterpret_cast<__half*>(p); p += sz_Pm;
  out.Kh = reinterpret_cast<__half*>(p); p += sz_Kh;
  out.Qh = reinterpret_cast<__half*>(p); p += sz_Qh;
  out.scal = reinterpret_cast<float*>(p);
  out.total_slots = total_slots64;
  return true;
}

// CH=64 Stage 1 SMEM: 47,872 B (<= 48 KB default SMEM -> 2 CTAs/SM, zero opt-in!)
struct PfGdnVoltaStage1Ch64Smem {
  __half Kh[64 * 128];    // 16,384 B (pf_gch6_a128)
  __half QhVh[64 * 128];  // 16,384 B (Qh in Phase A; T00/T11/A10h/Mh scratch in Phase B; Vh in Phase C)
  union {
    struct {
      float A00[32 * 36];  // 4,608 B
      float A11[32 * 36];  // 4,608 B
      float A10[32 * 36];  // 4,608 B
    } a;
    struct {
      __half Tp00[32 * 32];   // 2,048 B (pf_gch6_a32)
      __half Tp11[32 * 32];   // 2,048 B
      __half Tp10[32 * 32];   // 2,048 B
      __half Tpp00[32 * 32];  // 2,048 B
      __half Tpp11[32 * 32];  // 2,048 B
      __half Tpp10[32 * 32];  // 2,048 B
    } t;
  } u;  // 13,824 B
  float lg[64], gam[64], dcv[64], bet[64], bg[64];  // 1,280 B
};
static_assert(sizeof(PfGdnVoltaStage1Ch64Smem) <= 49152,
              "PfGdnVoltaStage1Ch64Smem must fit inside 48 KB default SMEM");

// CH=64 Stage 2 SMEM: 43,536 B (<= 48 KB default SMEM -> 2 CTAs/SM, zero opt-in!)
struct PfGdnVoltaStage2Ch64Smem {
  __half S0h[128 * 32];   //  8,192 B (pf_gch6_a32)
  __half BufA[64 * 128];  // 16,384 B (sequentially stages Wh, then Qh, then Kh via pf_gch6_a128)
  __half U0h[64 * 32];    //  4,096 B (linear)
  __half Uh[64 * 32];     //  4,096 B (pf_gch6_a32 per 32-row half)
  __half Udh[64 * 32];    //  4,096 B (pf_gch6_a32 per 32-row half)
  __half Pmh[3][32 * 32]; //  6,144 B (P00, P10, P11 via pf_gch6_a32)
  float scal[132];        //    528 B ([0..63]=gam, [64..127]=dcv, [128]=gcv)
};
static_assert(sizeof(PfGdnVoltaStage2Ch64Smem) <= 49152,
              "PfGdnVoltaStage2Ch64Smem must fit inside 48 KB default SMEM");

// Stage 1 SMEM: 29,824 B (<= 32 KB) -> 3 CTAs/SM (24 warps/SM) on V100!
struct PfGdnVoltaStage1Smem {
  __half Kh[32 * 128];  // 8,192 B (pf_gch6_a128)
  __half Qh[32 * 128];  // 8,192 B (pf_gch6_a128)
  __half Vh[32 * 128];  // 8,192 B (pf_gch6_a128)
  union {
    float Af[32 * 36];  // 4,608 B (Phase A -> Phase B read)
    struct {
      __half Tp[32 * 32];   // 2,048 B (pf_gch6_a32)
      __half Tpp[32 * 32];  // 2,048 B (pf_gch6_a32)
    } t;
  } u;
  float lg[32], gam[32], dcv[32], bet[32], bg[32];  // 640 B
};
static_assert(sizeof(PfGdnVoltaStage1Smem) <= 32768, "PfGdnVoltaStage1Smem must fit <= 32 KB for 3 CTAs/SM on V100");

// Stage 2 SMEM: 41,232 B (<= 48 KB default SMEM) -> 2 CTAs/SM (16 warps/SM) on V100!
struct PfGdnVoltaStage2Smem {
  __half Kh[32 * 128];   // 8,192 B (pf_gch6_a128)
  __half Qh[32 * 128];   // 8,192 B (pf_gch6_a128)
  __half Wh[32 * 128];   // 8,192 B (pf_gch6_a128)
  __half S0h[128 * 32];  // 8,192 B (pf_gch6_a32)
  __half U0h[32 * 32];   // 2,048 B (linear)
  __half Pmh[32 * 32];   // 2,048 B (pf_gch6_a32)
  __half Uh[32 * 32];    // 2,048 B (pf_gch6_a32)
  __half Udh[32 * 32];   // 2,048 B (pf_gch6_a32)
  float scal[68];        //   272 B ([0..31]=gam, [32..63]=dcv, [64]=gcv)
};
static_assert(sizeof(PfGdnVoltaStage2Smem) <= 49152, "PfGdnVoltaStage2Smem must fit inside 48 KB default SMEM");

__global__ void __launch_bounds__(256, 3) pf_gdn_volta_wy_prep_kernel(
    const PfGroup* __restrict__ groups,
    const float* __restrict__ conv_out, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ A, const float* __restrict__ dt_bias,
    Dims d, int gch_min, PfGdnVoltaBufs buf, PfGdnVoltaChunkMap cmap,
    unsigned* __restrict__ flag) {
  constexpr int S_ = 128, CH = 32;
  const PfGroup g = groups[blockIdx.z];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * CH;
  if (t0 >= g.n) return;
  const int nt = static_cast<int>(g.n - t0 < CH ? g.n - t0 : CH);

  const int head = static_cast<int>(blockIdx.x);
  const int HK = d.k_heads, HV = d.v_heads, CC = d.conv_dim;
  const int qh = head % HK;
  const int slot = cmap.slot_off[blockIdx.z] + static_cast<int>(blockIdx.y);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, w = tid >> 5;
  const int qp = (lane >> 2) & 3, l4 = lane & 3, hi = lane >> 4, jj = l4 + 4 * hi;
  const int crow = (lane & 1) + 4 * hi, ccol = lane & 2;
  const int rb = w & 3, cb0 = 2 * (w >> 2);
  unsigned fl = 0u;

  extern __shared__ __align__(16) unsigned char sm_wy1_raw[];
  PfGdnVoltaStage1Smem& sm = *reinterpret_cast<PfGdnVoltaStage1Smem*>(sm_wy1_raw);

  const float* h_base = conv_out + static_cast<int64_t>(g.first) * CC;
  const bool write_qk = (head < HK);
  __half* Kh_out = buf.Kh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 4096;
  __half* Qh_out = buf.Qh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 4096;

#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int idx = tid + 256 * u;
    const int t = idx >> 5;     // 0..31
    const int d4 = idx & 31;    // 0..31
    const int col = d4 << 2;
    float4 fq = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 fk = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 fv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < nt) {
      const float* row = h_base + (t0 + t) * CC;
      fq = *reinterpret_cast<const float4*>(row + qh * S_ + col);
      fk = *reinterpret_cast<const float4*>(row + HK * S_ + qh * S_ + col);
      fv = *reinterpret_cast<const float4*>(row + 2 * HK * S_ + head * S_ + col);
    }
    const uint2 uq = make_uint2(pf_gch6_h2u(__floats2half2_rn(fq.x, fq.y)),
                                pf_gch6_h2u(__floats2half2_rn(fq.z, fq.w)));
    const uint2 uk = make_uint2(pf_gch6_h2u(__floats2half2_rn(fk.x, fk.y)),
                                pf_gch6_h2u(__floats2half2_rn(fk.z, fk.w)));
    const uint2 uv = make_uint2(pf_gch6_h2u(pf_gch6_cvt2(fv.x, fv.y, fl, 1u)),
                                pf_gch6_h2u(pf_gch6_cvt2(fv.z, fv.w, fl, 1u)));
    const int sw_idx = pf_gch6_a128(t, col);
    *reinterpret_cast<uint2*>(sm.Qh + sw_idx) = uq;
    *reinterpret_cast<uint2*>(sm.Kh + sw_idx) = uk;
    *reinterpret_cast<uint2*>(sm.Vh + sw_idx) = uv;
    if (write_qk) {
      *reinterpret_cast<uint2*>(Qh_out + t * 128 + col) = uq;
      *reinterpret_cast<uint2*>(Kh_out + t * 128 + col) = uk;
    }
  }

  if (w == 0) {
    const float* a_grp = a_in + static_cast<int64_t>(g.first) * HV;
    const float* b_grp = b_in + static_cast<int64_t>(g.first) * HV;
    float pg = 0.f, pb = 0.f;
    if (lane < nt) {
      const float av = a_grp[(t0 + lane) * HV + head] + dt_bias[head];
      const float sp = av > 20.f ? av : log1pf(expf(av));
      pg = A[head] * sp;
      pb = sigmoid_f(b_grp[(t0 + lane) * HV + head]);
    }
    float x = pg;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    const float lgc = __shfl_sync(0xffffffffu, x, 31);
    const float gm = __expf(x);
    const float dc = __expf(lgc - x);
    sm.lg[lane] = x;
    sm.gam[lane] = gm;
    sm.dcv[lane] = dc;
    sm.bet[lane] = pb;
    sm.bg[lane] = pb * gm;
    float* sc_out = buf.scal + (static_cast<int64_t>(head) * buf.total_slots + slot) * 68;
    sc_out[lane] = gm;
    sc_out[32 + lane] = dc;
    if (lane == 0) sc_out[64] = __expf(lgc);
  }
  __syncthreads();

  // Phase A: K * K^T -> Af (w < 4) and Q * K^T -> Pm (w >= 4)
  {
    const __half* Ab = (w < 4) ? sm.Kh : sm.Qh;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
    for (int ks = 0; ks < S_ / 4; ++ks) {
      wy2_mma_row_col(acc, pf_gch6_l128(Ab, rb * 8 + jj, ks * 4), pf_gch6_l128(sm.Kh, qp * 8 + jj, ks * 4));
    }
    if (w < 4) {
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = rb * 8 + crow + 2 * ((e >> 1) & 1);
        const int j = qp * 8 + ccol + 4 * (e >> 2);
        const float li = sm.lg[i], bi = sm.bet[i];
        sm.u.Af[i * 36 + j] = (j < i) ? bi * __expf(li - sm.lg[j]) * acc[e] : 0.f;
        sm.u.Af[i * 36 + j + 1] = (j + 1 < i) ? bi * __expf(li - sm.lg[j + 1]) * acc[e + 1] : 0.f;
      }
    } else {
      __half* Pm_out = buf.Pm + (static_cast<int64_t>(head) * buf.total_slots + slot) * 1024;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = rb * 8 + crow + 2 * ((e >> 1) & 1);
        const int j = qp * 8 + ccol + 4 * (e >> 2);
        const float li = sm.lg[i];
        const float p0 = (j <= i) ? __expf(li - sm.lg[j]) * acc[e] : 0.f;
        const float p1 = (j + 1 <= i) ? __expf(li - sm.lg[j + 1]) * acc[e + 1] : 0.f;
        *reinterpret_cast<__half2*>(Pm_out + i * 32 + j) = __floats2half2_rn(p0, p1);
      }
    }
  }
  __syncthreads();

  // Phase B: T = (I + A)^-1 on warp 0 -> Tp, Tpp (Af completely read into tc[] before union write)
  if (w == 0) {
    float tc[CH];
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      float s0 = (i == lane) ? 1.f : 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
      for (int j = 0; j < i; ++j) {
        const float a = sm.u.Af[i * 36 + j];
        if ((j & 3) == 0) s0 = fmaf(-a, tc[j], s0);
        else if ((j & 3) == 1) s1 = fmaf(-a, tc[j], s1);
        else if ((j & 3) == 2) s2 = fmaf(-a, tc[j], s2);
        else s3 = fmaf(-a, tc[j], s3);
      }
      tc[i] = (s0 + s1) + (s2 + s3);
    }
    const float sbg = sm.bg[lane], sb = sm.bet[lane];
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      const int idx = pf_gch6_a32(i, lane);
      sm.u.t.Tp[idx] = __float2half_rn(tc[i] * sbg);
      sm.u.t.Tpp[idx] = __float2half_rn(tc[i] * sb);
    }
  }
  __syncthreads();

  // Phase C: W = Tp * K -> buf.W [32][128] and U0 = Tpp * V -> slice-blocked buf.U0 [4][32][32]
  {
    float Wa[2][8], Ua[2][8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      Wa[0][e] = 0.f; Wa[1][e] = 0.f;
      Ua[0][e] = 0.f; Ua[1][e] = 0.f;
    }
#pragma unroll
    for (int ks = 0; ks < CH / 4; ++ks) {
      const uint2 at = pf_gch6_l32(sm.u.t.Tp, rb * 8 + jj, ks * 4);
      const uint2 au = pf_gch6_l32(sm.u.t.Tpp, rb * 8 + jj, ks * 4);
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        const int n0 = (cb0 + x) * 32 + qp * 8 + 4 * hi;
        wy2_mma_row_row(Wa[x], at, pf_gch6_l128(sm.Kh, ks * 4 + l4, n0));
        wy2_mma_row_row(Ua[x], au, pf_gch6_l128(sm.Vh, ks * 4 + l4, n0));
      }
    }
    __half* W_out = buf.W + (static_cast<int64_t>(head) * buf.total_slots + slot) * 4096;
    __half* U0_out = buf.U0 + (static_cast<int64_t>(head) * buf.total_slots + slot) * 4096;
#pragma unroll
    for (int x = 0; x < 2; ++x) {
      const int z = cb0 + x;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = rb * 8 + crow + 2 * ((e >> 1) & 1);
        const int vl = qp * 8 + ccol + 4 * (e >> 2);
        const int d_i = z * 32 + vl;
        *reinterpret_cast<__half2*>(W_out + i * 128 + d_i) = pf_gch6_cvt2(Wa[x][e], Wa[x][e + 1], fl, 8u);
        *reinterpret_cast<__half2*>(U0_out + z * 1024 + i * 32 + vl) = pf_gch6_cvt2(Ua[x][e], Ua[x][e + 1], fl, 4u);
      }
    }
  }

  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
}

__global__ void __launch_bounds__(256, 2) pf_gdn_volta_recurrence_kernel(
    const PfGroup* __restrict__ groups, const exec::RequestSlot* __restrict__ slots,
    Pools p, int gl, Dims d, float* __restrict__ o_out, int gch_min,
    PfGdnVoltaBufs buf, PfGdnVoltaChunkMap cmap, unsigned* __restrict__ flag,
    float* __restrict__ gdn_state_bak = nullptr) {
  constexpr int S_ = 128, CH = 32;
  const PfGroup g = groups[blockIdx.z];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t T = g.n;
  const int head = static_cast<int>(blockIdx.x);
  const int z = static_cast<int>(blockIdx.y);
  const int v_off = z * 32;
  const int HK = d.k_heads, HV = d.v_heads;
  const int qh = head % HK;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, w = tid >> 5;
  const int qp = (lane >> 2) & 3, l4 = lane & 3, hi = lane >> 4, jj = l4 + 4 * hi;
  const int crow = (lane & 1) + 4 * hi, ccol = lane & 2;
  const int rb = w & 3;
  unsigned fl = 0u;

  extern __shared__ __align__(16) unsigned char sm_wy2_raw[];
  PfGdnVoltaStage2Smem& sm = *reinterpret_cast<PfGdnVoltaStage2Smem*>(sm_wy2_raw);

  const exec::RequestSlot rs = slots[g.req];
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * HV + head) * d.kd * d.vd;
  float* S_bak = (gdn_state_bak != nullptr)
                     ? (gdn_state_bak + (static_cast<int64_t>(rs.state) * HV + head) * d.kd * d.vd)
                     : nullptr;
  float* oc = o_out + static_cast<int64_t>(g.first) * HV * S_;

  // Each warp owns 16 rows x 32 cols of state S (16 FP32 regs/thread); fuse state backup into prologue!
  float Sa[2][8];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
      const int vl = 8 * qp + ccol + 4 * (e >> 2);
      const float2 x = *reinterpret_cast<const float2*>(S + d_i * S_ + v_off + vl);
      if (S_bak != nullptr) {
        *reinterpret_cast<float2*>(S_bak + d_i * S_ + v_off + vl) = x;
      }
      Sa[rr][e] = x.x;
      Sa[rr][e + 1] = x.y;
      *reinterpret_cast<__half2*>(sm.S0h + pf_gch6_a32(d_i, vl)) = pf_gch6_cvt2(x.x, x.y, fl, 2u);
    }

  const int64_t nch = (T + CH - 1) / CH;
  const int slot_base = cmap.slot_off[blockIdx.z];

  uint4 p_vk[2], p_vq[2], p_vw[2];
  uint4 p_vu0 = make_uint4(0u, 0u, 0u, 0u), p_vp = make_uint4(0u, 0u, 0u, 0u);
  float4 p_vsc = make_float4(0.f, 0.f, 0.f, 0.f);
  auto prefetch_chunk = [&](int slot) {
    const __half* gKh = buf.Kh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 4096;
    const __half* gQh = buf.Qh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 4096;
    const __half* gWh = buf.W + (static_cast<int64_t>(head) * buf.total_slots + slot) * 4096;
    const __half* gU0 = buf.U0 + (static_cast<int64_t>(head) * buf.total_slots + slot) * 4096 + z * 1024;
    const __half* gPm = buf.Pm + (static_cast<int64_t>(head) * buf.total_slots + slot) * 1024;
    const float* gSc = buf.scal + (static_cast<int64_t>(head) * buf.total_slots + slot) * 68;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + 256 * u;
      const int lin = (idx >> 4) * 128 + ((idx & 15) << 3);
      p_vk[u] = __ldg(reinterpret_cast<const uint4*>(gKh + lin));
      p_vq[u] = __ldg(reinterpret_cast<const uint4*>(gQh + lin));
      p_vw[u] = __ldg(reinterpret_cast<const uint4*>(gWh + lin));
    }
    if (tid < 128) {
      const int lin = (tid >> 2) * 32 + ((tid & 3) << 3);
      p_vu0 = __ldg(reinterpret_cast<const uint4*>(gU0 + lin));
      p_vp = __ldg(reinterpret_cast<const uint4*>(gPm + lin));
    } else if (tid < 128 + 17) {
      p_vsc = __ldg(reinterpret_cast<const float4*>(gSc + (tid - 128) * 4));
    }
  };
  auto commit_chunk_smem = [&]() {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + 256 * u;
      const int row = idx >> 4;
      const int col = (idx & 15) << 3;
      const int sw0 = pf_gch6_a128(row, col);
      const int sw1 = pf_gch6_a128(row, col + 4);
      *reinterpret_cast<uint2*>(sm.Kh + sw0) = make_uint2(p_vk[u].x, p_vk[u].y);
      *reinterpret_cast<uint2*>(sm.Kh + sw1) = make_uint2(p_vk[u].z, p_vk[u].w);
      *reinterpret_cast<uint2*>(sm.Qh + sw0) = make_uint2(p_vq[u].x, p_vq[u].y);
      *reinterpret_cast<uint2*>(sm.Qh + sw1) = make_uint2(p_vq[u].z, p_vq[u].w);
      *reinterpret_cast<uint2*>(sm.Wh + sw0) = make_uint2(p_vw[u].x, p_vw[u].y);
      *reinterpret_cast<uint2*>(sm.Wh + sw1) = make_uint2(p_vw[u].z, p_vw[u].w);
    }
    if (tid < 128) {
      const int row = tid >> 2;
      const int col = (tid & 3) << 3;
      const int lin = row * 32 + col;
      *reinterpret_cast<uint4*>(sm.U0h + lin) = p_vu0;
      *reinterpret_cast<uint2*>(sm.Pmh + pf_gch6_a32(row, col)) = make_uint2(p_vp.x, p_vp.y);
      *reinterpret_cast<uint2*>(sm.Pmh + pf_gch6_a32(row, col + 4)) = make_uint2(p_vp.z, p_vp.w);
    } else if (tid < 128 + 17) {
      *reinterpret_cast<float4*>(sm.scal + (tid - 128) * 4) = p_vsc;
    }
  };

  if (nch > 0) prefetch_chunk(slot_base);
  for (int64_t c = 0; c < nch; ++c) {
    const int64_t t0 = c * CH;
    const int nt = static_cast<int>(T - t0 < CH ? T - t0 : CH);

    commit_chunk_smem();
    __syncthreads();

    // Phase A: warps 0..3 compute Oa = gam * (Q * S0); warps 4..7 compute U = U0 - W * S0 -> Uh, Udh
    float Oa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
      const __half* Ab = (w < 4) ? sm.Qh : sm.Wh;
#pragma unroll 8
      for (int ks = 0; ks < S_ / 4; ++ks) {
        wy2_mma_row_row(Oa, pf_gch6_l128(Ab, rb * 8 + jj, ks * 4),
                        pf_gch6_l32(sm.S0h, ks * 4 + l4, qp * 8 + 4 * hi));
      }
      if (w < 4) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          Oa[e] *= sm.scal[rb * 8 + crow + 2 * ((e >> 1) & 1)];
        }
      } else {
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1);
          const int vl = qp * 8 + ccol + 4 * (e >> 2);
          const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(sm.U0h + i * 32 + vl));
          const float v0 = u0.x - Oa[e], v1 = u0.y - Oa[e + 1];
          const int sw = pf_gch6_a32(i, vl);
          *reinterpret_cast<__half2*>(sm.Uh + sw) = pf_gch6_cvt2(v0, v1, fl, 4u);
          const float dc = sm.scal[32 + i];
          *reinterpret_cast<__half2*>(sm.Udh + sw) = pf_gch6_cvt2(v0 * dc, v1 * dc, fl, 4u);
        }
      }
    }
    __syncthreads();

    // Overlap chunk c+1 global/L2 loads in registers with Phase B1 (O write) + Phase B2 (S update HMMA)!
    if (c + 1 < nch) prefetch_chunk(slot_base + static_cast<int>(c + 1));

    // Phase B1: warps 0..3 finish O = Oa + Pmh * Uh and write to o_out
    if (w < 4) {
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        wy2_mma_row_row(Oa, pf_gch6_l32(sm.Pmh, rb * 8 + jj, ks * 4),
                        pf_gch6_l32(sm.Uh, ks * 4 + l4, qp * 8 + 4 * hi));
      }
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int t = rb * 8 + crow + 2 * ((e >> 1) & 1);
        const int vl = qp * 8 + ccol + 4 * (e >> 2);
        if (t < nt) {
          if (!isfinite(Oa[e]) || !isfinite(Oa[e + 1])) fl |= 8u;
          *reinterpret_cast<float2*>(oc + ((t0 + t) * HV + head) * S_ + v_off + vl) = make_float2(Oa[e], Oa[e + 1]);
        }
      }
    }

    // Phase B2: all 8 warps update S = gcv * S + Kh^T * Udh
    {
      const float gcv = sm.scal[64];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int e = 0; e < 8; ++e) Sa[rr][e] *= gcv;
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 a0 = pf_gch6_l128(sm.Kh, ks * 4 + l4, 16 * w + 4 * hi);
        const uint2 a1 = pf_gch6_l128(sm.Kh, ks * 4 + l4, 16 * w + 8 + 4 * hi);
        const uint2 b = pf_gch6_l32(sm.Udh, ks * 4 + l4, qp * 8 + 4 * hi);
        wy2_mma_col_row(Sa[0], a0, b);
        wy2_mma_col_row(Sa[1], a1, b);
      }
      if (c + 1 < nch) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
          for (int e = 0; e < 8; e += 2) {
            const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
            const int vl = 8 * qp + ccol + 4 * (e >> 2);
            *reinterpret_cast<__half2*>(sm.S0h + pf_gch6_a32(d_i, vl)) = pf_gch6_cvt2(Sa[rr][e], Sa[rr][e + 1], fl, 2u);
          }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
      const int vl = 8 * qp + ccol + 4 * (e >> 2);
      if (!(fabsf(Sa[rr][e]) <= 65504.0f) || !(fabsf(Sa[rr][e + 1]) <= 65504.0f)) fl |= kPfFlagGdnOverflow;
      *reinterpret_cast<float2*>(S + d_i * S_ + v_off + vl) = make_float2(Sa[rr][e], Sa[rr][e + 1]);
    }
  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
}

// =================================================================================================
// Wave 2 (Pillar 5A): CH=64 Chunked Volta WY2 Stage 1 & Stage 2 Kernels (0 spills, <= 96 regs)
//   Uses exact 2x32 lower-triangular block inversion (T00 = (I+A00)^-1 || T11 = (I+A11)^-1 on
//   warps 0 & 1 in parallel, T10 = -T11 * A10 * T00 via HMMA.884), halving Stage 2 HBM writes &
//   barriers and utilizing all 8 warps across all 64 chunk rows in Stage 2.
// =================================================================================================
__global__ void __launch_bounds__(256, 2) pf_gdn_volta_wy_prep_ch64_kernel(
    const PfGroup* __restrict__ groups,
    const float* __restrict__ conv_out, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ A, const float* __restrict__ dt_bias,
    Dims d, int gch_min, PfGdnVoltaBufs buf, PfGdnVoltaChunkMap cmap,
    unsigned* __restrict__ flag) {
  constexpr int S_ = 128, CH = 64;
  const PfGroup g = groups[blockIdx.z];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * CH;
  if (t0 >= g.n) return;
  const int nt = static_cast<int>(g.n - t0 < CH ? g.n - t0 : CH);

  const int head = static_cast<int>(blockIdx.x);
  const int HK = d.k_heads, HV = d.v_heads, CC = d.conv_dim;
  const int qh = head % HK;
  const int slot = cmap.slot_off[blockIdx.z] + static_cast<int>(blockIdx.y);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, w = tid >> 5;
  const int qp = (lane >> 2) & 3, l4 = lane & 3, hi = lane >> 4, jj = l4 + 4 * hi;
  const int crow = (lane & 1) + 4 * hi, ccol = lane & 2;
  const int rb = w & 3, cb0 = 2 * (w >> 2);
  unsigned fl = 0u;

  extern __shared__ __align__(16) unsigned char sm_wy1_64_raw[];
  PfGdnVoltaStage1Ch64Smem& sm = *reinterpret_cast<PfGdnVoltaStage1Ch64Smem*>(sm_wy1_64_raw);

  const float* h_base = conv_out + static_cast<int64_t>(g.first) * CC;
  const bool write_qk = (head < HK);
  __half* Kh_out = buf.Kh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 8192;
  __half* Qh_out = buf.Qh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 8192;

  // Stage Q[64][128] -> sm.QhVh and K[64][128] -> sm.Kh (8 iterations x 256 threads = 2048 float4s)
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int idx = tid + 256 * u;
    const int t = idx >> 5;   // 0..63
    const int col = (idx & 31) << 2;
    float4 fq = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 fk = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < nt) {
      const float* row = h_base + (t0 + t) * CC;
      fq = *reinterpret_cast<const float4*>(row + qh * S_ + col);
      fk = *reinterpret_cast<const float4*>(row + HK * S_ + qh * S_ + col);
    }
    const uint2 uq = make_uint2(pf_gch6_h2u(__floats2half2_rn(fq.x, fq.y)),
                                pf_gch6_h2u(__floats2half2_rn(fq.z, fq.w)));
    const uint2 uk = make_uint2(pf_gch6_h2u(__floats2half2_rn(fk.x, fk.y)),
                                pf_gch6_h2u(__floats2half2_rn(fk.z, fk.w)));
    const int sw_idx = pf_gch6_a128(t, col);
    *reinterpret_cast<uint2*>(sm.QhVh + sw_idx) = uq;
    *reinterpret_cast<uint2*>(sm.Kh + sw_idx) = uk;
    if (write_qk) {
      *reinterpret_cast<uint2*>(Qh_out + t * 128 + col) = uq;
      *reinterpret_cast<uint2*>(Kh_out + t * 128 + col) = uk;
    }
  }

  // 64-element inclusive prefix sum for log-decay lg[0..63] across warps 0 & 1
  if (w < 2) {
    const int t_idx = w * 32 + lane;
    const float* a_grp = a_in + static_cast<int64_t>(g.first) * HV;
    const float* b_grp = b_in + static_cast<int64_t>(g.first) * HV;
    float pg = 0.f, pb = 0.f;
    if (t_idx < nt) {
      const float av = a_grp[(t0 + t_idx) * HV + head] + dt_bias[head];
      const float sp = av > 20.f ? av : log1pf(expf(av));
      pg = A[head] * sp;
      pb = sigmoid_f(b_grp[(t0 + t_idx) * HV + head]);
    }
    float x = pg;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    sm.lg[t_idx] = x;
    sm.bet[t_idx] = pb;
  }
  __syncthreads();

  const float lg31_snap = sm.lg[31];
  const float lgc = lg31_snap + sm.lg[63];
  __syncthreads();

  if (w < 2) {
    const int t_idx = w * 32 + lane;
    const float off_lo = (w == 1) ? lg31_snap : 0.f;
    const float x = sm.lg[t_idx] + off_lo;
    const float gm = __expf(x);
    const float dc = __expf(lgc - x);
    const float pb = sm.bet[t_idx];
    sm.lg[t_idx] = x;
    sm.gam[t_idx] = gm;
    sm.dcv[t_idx] = dc;
    sm.bg[t_idx] = pb * gm;
    float* sc_out = buf.scal + (static_cast<int64_t>(head) * buf.total_slots + slot) * 132;
    sc_out[t_idx] = gm;
    sc_out[64 + t_idx] = dc;
    if (t_idx == 0) sc_out[128] = __expf(lgc);
  }
  __syncthreads();

  // Phase A: compute 3 lower-triangular 32x32 blocks of A (A00, A10, A11) & P (P00, P10, P11)
  __half* Pm_out = buf.Pm + (static_cast<int64_t>(head) * buf.total_slots + slot) * 3072;
#pragma unroll
  for (int blk = 0; blk < 3; ++blk) {
    const int row_base = (blk == 0) ? 0 : 32;
    const int col_base = (blk == 2) ? 32 : 0;
    const __half* Ab = (w < 4) ? sm.Kh : sm.QhVh;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
    for (int ks = 0; ks < S_ / 4; ++ks) {
      wy2_mma_row_col(acc,
                      pf_gch6_l128(Ab, row_base + rb * 8 + jj, ks * 4),
                      pf_gch6_l128(sm.Kh, col_base + qp * 8 + jj, ks * 4));
    }
    if (w < 4) {
      float* dstA = (blk == 0) ? sm.u.a.A00 : ((blk == 1) ? sm.u.a.A10 : sm.u.a.A11);
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = rb * 8 + crow + 2 * ((e >> 1) & 1);
        const int j = qp * 8 + ccol + 4 * (e >> 2);
        const int gi = row_base + i, gj = col_base + j;
        const float li = sm.lg[gi], bi = sm.bet[gi];
        dstA[i * 36 + j] = (gj < gi) ? bi * __expf(li - sm.lg[gj]) * acc[e] : 0.f;
        dstA[i * 36 + j + 1] = (gj + 1 < gi) ? bi * __expf(li - sm.lg[gj + 1]) * acc[e + 1] : 0.f;
      }
    } else {
      __half* dstP = Pm_out + blk * 1024;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = rb * 8 + crow + 2 * ((e >> 1) & 1);
        const int j = qp * 8 + ccol + 4 * (e >> 2);
        const int gi = row_base + i, gj = col_base + j;
        const float li = sm.lg[gi];
        const float p0 = (gj <= gi) ? __expf(li - sm.lg[gj]) * acc[e] : 0.f;
        const float p1 = (gj + 1 <= gi) ? __expf(li - sm.lg[gj + 1]) * acc[e + 1] : 0.f;
        *reinterpret_cast<__half2*>(dstP + i * 32 + j) = __floats2half2_rn(p0, p1);
      }
    }
  }
  __syncthreads();

  // Phase B: Exact 2x32 block inversion T = (I + A)^-1 using dead sm.QhVh as 4x2KB scratch:
  //   sm.QhVh +    0 -> T00 (unscaled __half, pf_gch6_a32)
  //   sm.QhVh + 1024 -> T11 (unscaled __half, pf_gch6_a32)
  //   sm.QhVh + 2048 -> A10h (__half, pf_gch6_a32)
  //   sm.QhVh + 3072 -> Mh = -T11 * A10h (__half, pf_gch6_a32)
  //   sm.QhVh + 4096 -> float tc scratch [2][32][32] (8,192 B, zero spills!)
  __half* sT00 = sm.QhVh;
  __half* sT11 = sm.QhVh + 1024;
  __half* sA10h = sm.QhVh + 2048;
  __half* sMh = sm.QhVh + 3072;
  float* tc_sm0 = reinterpret_cast<float*>(sm.QhVh + 4096);
  if (w < 2) {
    const float* srcA = (w == 0) ? sm.u.a.A00 : sm.u.a.A11;
    __half* dstT = (w == 0) ? sT00 : sT11;
    float* tc_sm = tc_sm0 + w * 1024;
#pragma unroll 1
    for (int i = 0; i < 32; ++i) {
      float s0 = (i == lane) ? 1.f : 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll 4
      for (int j = 0; j < i; ++j) {
        const float a = srcA[i * 36 + j];
        const float tj = tc_sm[j * 32 + lane];
        if ((j & 3) == 0) s0 = fmaf(-a, tj, s0);
        else if ((j & 3) == 1) s1 = fmaf(-a, tj, s1);
        else if ((j & 3) == 2) s2 = fmaf(-a, tj, s2);
        else s3 = fmaf(-a, tj, s3);
      }
      const float ti = (s0 + s1) + (s2 + s3);
      tc_sm[i * 32 + lane] = ti;
      dstT[pf_gch6_a32(i, lane)] = __float2half_rn(ti);
    }
  } else if (w < 6) {
    // Warps 2..5 convert A10 (32x32) -> sA10h in parallel with T00/T11 inversion
    const int rw2 = w - 2;
    for (int r = rw2 * 8; r < rw2 * 8 + 8; ++r) {
      sA10h[pf_gch6_a32(r, lane)] = __float2half_rn(sm.u.a.A10[r * 36 + lane]);
    }
  }
  __syncthreads();

  // M = -T11 * A10h -> sMh (warps 0..3)
  if (w < 4) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      wy2_mma_row_row(acc, pf_gch6_l32(sT11, rb * 8 + jj, ks * 4), pf_gch6_l32(sA10h, ks * 4 + l4, qp * 8 + 4 * hi));
    }
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int i = rb * 8 + crow + 2 * ((e >> 1) & 1);
      const int j = qp * 8 + ccol + 4 * (e >> 2);
      *reinterpret_cast<__half2*>(sMh + pf_gch6_a32(i, j)) = pf_gch6_cvt2(-acc[e], -acc[e + 1], fl, 8u);
    }
  }
  __syncthreads();

  // T10 = Mh * T00 in registers (warps 0..3), then write scaled Tp00/11/10 & Tpp00/11/10 into sm.u.t
  float t10_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (w < 4) {
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      wy2_mma_row_row(t10_acc, pf_gch6_l32(sMh, rb * 8 + jj, ks * 4), pf_gch6_l32(sT00, ks * 4 + l4, qp * 8 + 4 * hi));
    }
  }
  __syncthreads();  // sm.u.a is completely dead now

  if (w < 4) {
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int i = rb * 8 + crow + 2 * ((e >> 1) & 1);
      const int j = qp * 8 + ccol + 4 * (e >> 2);
      const int sw = pf_gch6_a32(i, j);
      *reinterpret_cast<__half2*>(sm.u.t.Tp10 + sw) =
          pf_gch6_cvt2(t10_acc[e] * sm.bg[j], t10_acc[e + 1] * sm.bg[j + 1], fl, 8u);
      *reinterpret_cast<__half2*>(sm.u.t.Tpp10 + sw) =
          pf_gch6_cvt2(t10_acc[e] * sm.bet[j], t10_acc[e + 1] * sm.bet[j + 1], fl, 4u);
    }
  } else if (w < 6) {
    const int half = w - 4;  // 0 -> T00, 1 -> T11
    const __half* srcT = (half == 0) ? sT00 : sT11;
    __half* dstTp = (half == 0) ? sm.u.t.Tp00 : sm.u.t.Tp11;
    __half* dstTpp = (half == 0) ? sm.u.t.Tpp00 : sm.u.t.Tpp11;
    const float sbg = sm.bg[half * 32 + lane], sb = sm.bet[half * 32 + lane];
#pragma unroll 1
    for (int i = 0; i < 32; ++i) {
      const int sw = pf_gch6_a32(i, lane);
      const float tv = __half2float(srcT[sw]);
      dstTp[sw] = __float2half_rn(tv * sbg);
      dstTpp[sw] = __float2half_rn(tv * sb);
    }
  }
  __syncthreads();

  // Stage V[64][128] -> sm.QhVh
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int idx = tid + 256 * u;
    const int t = idx >> 5;
    const int col = (idx & 31) << 2;
    float4 fv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < nt) {
      const float* row = h_base + (t0 + t) * CC;
      fv = *reinterpret_cast<const float4*>(row + 2 * HK * S_ + head * S_ + col);
    }
    const uint2 uv = make_uint2(pf_gch6_h2u(pf_gch6_cvt2(fv.x, fv.y, fl, 1u)),
                                pf_gch6_h2u(pf_gch6_cvt2(fv.z, fv.w, fl, 1u)));
    *reinterpret_cast<uint2*>(sm.QhVh + pf_gch6_a128(t, col)) = uv;
  }
  __syncthreads();

  // Phase C: W = Tp * K -> buf.W [64][128], U0 = Tpp * V -> slice-blocked buf.U0 [4][64][32]
  __half* W_out = buf.W + (static_cast<int64_t>(head) * buf.total_slots + slot) * 8192;
  __half* U0_out = buf.U0 + (static_cast<int64_t>(head) * buf.total_slots + slot) * 8192;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float Wa[2][8], Ua[2][8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { Wa[0][e] = Wa[1][e] = Ua[0][e] = Ua[1][e] = 0.f; }
    const __half* Tp_lo = (half == 0) ? sm.u.t.Tp00 : sm.u.t.Tp10;
    const __half* Tpp_lo = (half == 0) ? sm.u.t.Tpp00 : sm.u.t.Tpp10;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint2 at = pf_gch6_l32(Tp_lo, rb * 8 + jj, ks * 4);
      const uint2 au = pf_gch6_l32(Tpp_lo, rb * 8 + jj, ks * 4);
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        const int n0 = (cb0 + x) * 32 + qp * 8 + 4 * hi;
        wy2_mma_row_row(Wa[x], at, pf_gch6_l128(sm.Kh, ks * 4 + l4, n0));
        wy2_mma_row_row(Ua[x], au, pf_gch6_l128(sm.QhVh, ks * 4 + l4, n0));
      }
    }
    if (half == 1) {
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const uint2 at = pf_gch6_l32(sm.u.t.Tp11, rb * 8 + jj, ks * 4);
        const uint2 au = pf_gch6_l32(sm.u.t.Tpp11, rb * 8 + jj, ks * 4);
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int n0 = (cb0 + x) * 32 + qp * 8 + 4 * hi;
          wy2_mma_row_row(Wa[x], at, pf_gch6_l128(sm.Kh, 32 + ks * 4 + l4, n0));
          wy2_mma_row_row(Ua[x], au, pf_gch6_l128(sm.QhVh, 32 + ks * 4 + l4, n0));
        }
      }
    }
#pragma unroll
    for (int x = 0; x < 2; ++x) {
      const int z = cb0 + x;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = half * 32 + rb * 8 + crow + 2 * ((e >> 1) & 1);
        const int vl = qp * 8 + ccol + 4 * (e >> 2);
        const int d_i = z * 32 + vl;
        *reinterpret_cast<__half2*>(W_out + i * 128 + d_i) = pf_gch6_cvt2(Wa[x][e], Wa[x][e + 1], fl, 8u);
        *reinterpret_cast<__half2*>(U0_out + z * 2048 + i * 32 + vl) = pf_gch6_cvt2(Ua[x][e], Ua[x][e + 1], fl, 4u);
      }
    }
  }
  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
}

__global__ void __launch_bounds__(256, 2) pf_gdn_volta_recurrence_ch64_kernel(
    const PfGroup* __restrict__ groups, const exec::RequestSlot* __restrict__ slots,
    Pools p, int gl, Dims d, float* __restrict__ o_out, int gch_min,
    PfGdnVoltaBufs buf, PfGdnVoltaChunkMap cmap, unsigned* __restrict__ flag,
    float* __restrict__ gdn_state_bak = nullptr) {
  constexpr int S_ = 128, CH = 64;
  const PfGroup g = groups[blockIdx.z];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t T = g.n;
  const int head = static_cast<int>(blockIdx.x);
  const int z = static_cast<int>(blockIdx.y);
  const int v_off = z * 32;
  const int HK = d.k_heads, HV = d.v_heads;
  const int qh = head % HK;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, w = tid >> 5;
  const int qp = (lane >> 2) & 3, l4 = lane & 3, hi = lane >> 4, jj = l4 + 4 * hi;
  const int crow = (lane & 1) + 4 * hi, ccol = lane & 2;
  unsigned fl = 0u;

  extern __shared__ __align__(16) unsigned char sm_wy2_64_raw[];
  PfGdnVoltaStage2Ch64Smem& sm = *reinterpret_cast<PfGdnVoltaStage2Ch64Smem*>(sm_wy2_64_raw);

  const exec::RequestSlot rs = slots[g.req];
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * HV + head) * d.kd * d.vd;
  float* S_bak = (gdn_state_bak != nullptr)
                     ? (gdn_state_bak + (static_cast<int64_t>(rs.state) * HV + head) * d.kd * d.vd)
                     : nullptr;
  float* oc = o_out + static_cast<int64_t>(g.first) * HV * S_;

  float Sa[2][8];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
      const int vl = 8 * qp + ccol + 4 * (e >> 2);
      const float2 x = *reinterpret_cast<const float2*>(S + d_i * S_ + v_off + vl);
      if (S_bak != nullptr) {
        *reinterpret_cast<float2*>(S_bak + d_i * S_ + v_off + vl) = x;
      }
      Sa[rr][e] = x.x;
      Sa[rr][e + 1] = x.y;
      *reinterpret_cast<__half2*>(sm.S0h + pf_gch6_a32(d_i, vl)) = pf_gch6_cvt2(x.x, x.y, fl, 2u);
    }

  const int64_t nch = (T + CH - 1) / CH;
  const int slot_base = cmap.slot_off[blockIdx.z];

  auto load_mat64x128 = [&](const __half* src) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int idx = tid + 256 * u;
      const int row = idx >> 4;
      const int col = (idx & 15) << 3;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(src + row * 128 + col));
      *reinterpret_cast<uint2*>(sm.BufA + pf_gch6_a128(row, col)) = make_uint2(v.x, v.y);
      *reinterpret_cast<uint2*>(sm.BufA + pf_gch6_a128(row, col + 4)) = make_uint2(v.z, v.w);
    }
  };

  for (int64_t c = 0; c < nch; ++c) {
    const int64_t t0 = c * CH;
    const int nt = static_cast<int>(T - t0 < CH ? T - t0 : CH);
    const int slot = slot_base + static_cast<int>(c);

    const __half* gWh = buf.W + (static_cast<int64_t>(head) * buf.total_slots + slot) * 8192;
    const __half* gQh = buf.Qh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 8192;
    const __half* gKh = buf.Kh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 8192;
    const __half* gU0 = buf.U0 + (static_cast<int64_t>(head) * buf.total_slots + slot) * 8192 + z * 2048;
    const __half* gPm = buf.Pm + (static_cast<int64_t>(head) * buf.total_slots + slot) * 3072;
    const float* gSc = buf.scal + (static_cast<int64_t>(head) * buf.total_slots + slot) * 132;

    // 1. Load Wh[64][128], U0h[64][32], Pmh[3][32][32], scal[132]
    load_mat64x128(gWh);
    {
      const int row = tid >> 2;
      const int col = (tid & 3) << 3;
      *reinterpret_cast<uint4*>(sm.U0h + row * 32 + col) = __ldg(reinterpret_cast<const uint4*>(gU0 + row * 32 + col));
    }
    for (int u = tid; u < 384; u += 256) {
      const int blk = u >> 7;
      const int rem = u & 127;
      const int row = rem >> 2;
      const int col = (rem & 3) << 3;
      const uint4 vp = __ldg(reinterpret_cast<const uint4*>(gPm + blk * 1024 + row * 32 + col));
      *reinterpret_cast<uint2*>(sm.Pmh[blk] + pf_gch6_a32(row, col)) = make_uint2(vp.x, vp.y);
      *reinterpret_cast<uint2*>(sm.Pmh[blk] + pf_gch6_a32(row, col + 4)) = make_uint2(vp.z, vp.w);
    }
    if (tid < 33) {
      *reinterpret_cast<float4*>(sm.scal + tid * 4) = __ldg(reinterpret_cast<const float4*>(gSc + tid * 4));
    }
    __syncthreads();

    // 2. All 8 warps (w = 0..7 -> rows 8*w..8*w+7): U = U0 - Wh * S0h -> Uh, Udh
    {
      float Xa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
      for (int ks = 0; ks < S_ / 4; ++ks) {
        wy2_mma_row_row(Xa, pf_gch6_l128(sm.BufA, w * 8 + jj, ks * 4),
                        pf_gch6_l32(sm.S0h, ks * 4 + l4, qp * 8 + 4 * hi));
      }
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = w * 8 + crow + 2 * ((e >> 1) & 1);
        const int vl = qp * 8 + ccol + 4 * (e >> 2);
        const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(sm.U0h + i * 32 + vl));
        const float v0 = u0.x - Xa[e], v1 = u0.y - Xa[e + 1];
        const int half = i >> 5;
        const int sw = half * 1024 + pf_gch6_a32(i & 31, vl);
        *reinterpret_cast<__half2*>(sm.Uh + sw) = pf_gch6_cvt2(v0, v1, fl, 4u);
        const float dc = sm.scal[64 + i];
        *reinterpret_cast<__half2*>(sm.Udh + sw) = pf_gch6_cvt2(v0 * dc, v1 * dc, fl, 4u);
      }
    }
    __syncthreads();

    // 3. Load Qh[64][128] into BufA
    load_mat64x128(gQh);
    __syncthreads();

    // 4. All 8 warps compute O = gam * (Qh * S0h) + Pmh * Uh and write o_out
    {
      float Oa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
      for (int ks = 0; ks < S_ / 4; ++ks) {
        wy2_mma_row_row(Oa, pf_gch6_l128(sm.BufA, w * 8 + jj, ks * 4),
                        pf_gch6_l32(sm.S0h, ks * 4 + l4, qp * 8 + 4 * hi));
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        Oa[e] *= sm.scal[w * 8 + crow + 2 * ((e >> 1) & 1)];
      }
      const int rb_lo = (w & 3) * 8 + jj;
      if (w < 4) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          wy2_mma_row_row(Oa, pf_gch6_l32(sm.Pmh[0], rb_lo, ks * 4),
                          pf_gch6_l32(sm.Uh, ks * 4 + l4, qp * 8 + 4 * hi));
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          wy2_mma_row_row(Oa, pf_gch6_l32(sm.Pmh[1], rb_lo, ks * 4),
                          pf_gch6_l32(sm.Uh, ks * 4 + l4, qp * 8 + 4 * hi));
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          wy2_mma_row_row(Oa, pf_gch6_l32(sm.Pmh[2], rb_lo, ks * 4),
                          pf_gch6_l32(sm.Uh + 1024, ks * 4 + l4, qp * 8 + 4 * hi));
        }
      }
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int t = w * 8 + crow + 2 * ((e >> 1) & 1);
        const int vl = qp * 8 + ccol + 4 * (e >> 2);
        if (t < nt) {
          if (!isfinite(Oa[e]) || !isfinite(Oa[e + 1])) fl |= 8u;
          *reinterpret_cast<float2*>(oc + ((t0 + t) * HV + head) * S_ + v_off + vl) = make_float2(Oa[e], Oa[e + 1]);
        }
      }
    }
    __syncthreads();

    // 5. Load Kh[64][128] into BufA and update S = gcv * S + Kh^T * Udh
    load_mat64x128(gKh);
    __syncthreads();
    {
      const float gcv = sm.scal[128];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int e = 0; e < 8; ++e) Sa[rr][e] *= gcv;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const __half* Udh_h = sm.Udh + half * 1024;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int kr = half * 32 + ks * 4 + l4;
          const uint2 a0 = pf_gch6_l128(sm.BufA, kr, 16 * w + 4 * hi);
          const uint2 a1 = pf_gch6_l128(sm.BufA, kr, 16 * w + 8 + 4 * hi);
          const uint2 b = pf_gch6_l32(Udh_h, ks * 4 + l4, qp * 8 + 4 * hi);
          wy2_mma_col_row(Sa[0], a0, b);
          wy2_mma_col_row(Sa[1], a1, b);
        }
      }
      if (c + 1 < nch) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
          for (int e = 0; e < 8; e += 2) {
            const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
            const int vl = 8 * qp + ccol + 4 * (e >> 2);
            *reinterpret_cast<__half2*>(sm.S0h + pf_gch6_a32(d_i, vl)) = pf_gch6_cvt2(Sa[rr][e], Sa[rr][e + 1], fl, 2u);
          }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
      const int vl = 8 * qp + ccol + 4 * (e >> 2);
      if (!(fabsf(Sa[rr][e]) <= 65504.0f) || !(fabsf(Sa[rr][e + 1]) <= 65504.0f)) fl |= kPfFlagGdnOverflow;
      *reinterpret_cast<float2*>(S + d_i * S_ + v_off + vl) = make_float2(Sa[rr][e], Sa[rr][e + 1]);
    }
  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
}

inline bool try_launch_gdn_volta_wy2(
    int dev, int cc_major, int cc_minor, int ng, cudaStream_t s,
    const PfGroup* groups, const int32_t* host_group_n, int max_group_rows,
    const exec::RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag,
    void* ext0 = nullptr, size_t ext0_bytes = 0,
    void* ext1 = nullptr, size_t ext1_bytes = 0,
    float* gdn_state_bak = nullptr, bool allow_ch64 = true) {
  if (!pf_volta_gdn_wy2_enabled() || cc_major != 7 || cc_minor != 0 || ng <= 0 || ng > 64) return false;
  if (max_group_rows < gch_min || max_group_rows <= 0) return false;
  if (d.kd != 128 || d.vd != 128 || d.k_heads <= 0 || d.v_heads <= 0 || (d.v_heads % d.k_heads) != 0) return false;
  if (d.conv_dim != (2 * d.k_heads + d.v_heads) * 128) return false;

  // Wave 2 (Pillar 5A): Prefer CH=64 tile path when max_group_rows >= 64 and workspace fits (2x HMMA reuse).
  if (allow_ch64 && pf_volta_gdn_wy2_ch64_enabled() && max_group_rows >= 64) {
    const int nch64_max = (max_group_rows + 63) / 64;
    PfGdnVoltaChunkMap cmap64{};
    int total_slots64 = 0;
    if (host_group_n != nullptr) {
      for (int gi = 0; gi < ng; ++gi) {
        cmap64.slot_off[gi] = total_slots64;
        const int gn = host_group_n[gi];
        if (gn >= gch_min && gn > 0) total_slots64 += (gn + 63) / 64;
      }
    } else {
      for (int gi = 0; gi < ng; ++gi) cmap64.slot_off[gi] = gi * nch64_max;
      total_slots64 = ng * nch64_max;
    }
    PfGdnVoltaBufs bufs64{};
    if (total_slots64 > 0 &&
        ensure_gdn_volta_ws64(dev, d.k_heads, d.v_heads, total_slots64, ext0, ext0_bytes, ext1, ext1_bytes, bufs64, s)) {
      const dim3 g1(static_cast<unsigned>(d.v_heads), static_cast<unsigned>(nch64_max), static_cast<unsigned>(ng));
      pf_gdn_volta_wy_prep_ch64_kernel<<<g1, 256, sizeof(PfGdnVoltaStage1Ch64Smem), s>>>(
          groups, conv_out, a_in, b_in, A, dt_bias, d, gch_min, bufs64, cmap64, flag);
      const dim3 g2(static_cast<unsigned>(d.v_heads), 4u, static_cast<unsigned>(ng));
      pf_gdn_volta_recurrence_ch64_kernel<<<g2, 256, sizeof(PfGdnVoltaStage2Ch64Smem), s>>>(
          groups, slots, p, gl, d, o_out, gch_min, bufs64, cmap64, flag, gdn_state_bak);
      return true;
    }
  }

  const int nch_max = (max_group_rows + 31) / 32;
  if (nch_max <= 0) return false;

  PfGdnVoltaChunkMap cmap{};
  int total_slots = 0;
  if (host_group_n != nullptr) {
    for (int gi = 0; gi < ng; ++gi) {
      cmap.slot_off[gi] = total_slots;
      const int gn = host_group_n[gi];
      if (gn >= gch_min && gn > 0) total_slots += (gn + 31) / 32;
    }
  } else {
    for (int gi = 0; gi < ng; ++gi) cmap.slot_off[gi] = gi * nch_max;
    total_slots = ng * nch_max;
  }
  if (total_slots <= 0) return false;

  PfGdnVoltaBufs bufs{};
  if (!ensure_gdn_volta_ws(dev, d.k_heads, d.v_heads, total_slots, ext0, ext0_bytes, ext1, ext1_bytes, bufs, s)) {
    return false;
  }

  const dim3 g1(static_cast<unsigned>(d.v_heads), static_cast<unsigned>(nch_max), static_cast<unsigned>(ng));
  pf_gdn_volta_wy_prep_kernel<<<g1, 256, sizeof(PfGdnVoltaStage1Smem), s>>>(
      groups, conv_out, a_in, b_in, A, dt_bias, d, gch_min, bufs, cmap, flag);

  const dim3 g2(static_cast<unsigned>(d.v_heads), 4u, static_cast<unsigned>(ng));
  pf_gdn_volta_recurrence_kernel<<<g2, 256, sizeof(PfGdnVoltaStage2Smem), s>>>(
      groups, slots, p, gl, d, o_out, gch_min, bufs, cmap, flag, gdn_state_bak);

  return true;
}

}  // namespace volta_wy2
}  // namespace vx::gpu
