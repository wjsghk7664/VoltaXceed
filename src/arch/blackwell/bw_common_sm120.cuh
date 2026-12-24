#pragma once
// src/arch/blackwell/bw_common_sm120.cuh
// Shared NVIDIA Blackwell (sm_120a: RTX 50xx / RTX PRO 6000; sm_121a: DGX Spark GB10 UMA)
// runtime traits, L2/SMEM adaptive policies, and verified PTX primitives for BlackwellXceed MoE.
//
// Design principles (derived from BlackwellXceed-Dense, sm121-kernels, fp4-cuda-kernel, ik_llama.cpp):
//   1. Strictly targets warp-level sm_120a / sm_121a ISA (99 KiB opt-in SMEM, K=64 block-scaled mma.sync).
//      Zero TMA / zero libcuda.so driver-API dependency -> identical build/run on Windows MSVC, Linux x86_64, ARM64.
//   2. Always avoids GeForce sm_120 half-rate FP16->FP32 and plain-FP8->FP32 instructions in hot paths:
//      - 4x rate: mma.m16n8k64.kind::mxf4nvf4.block_scale (NVFP4 UE4M3 scale_vec::4X / MXFP4 UE8M0 scale_vec::2X)
//      - 2x rate: mma.m16n8k32.kind::mxf8f6f4.block_scale.scale_vec::1X (MXFP8 UE8M0, FP32-accum full-rate)
//      - 2x rate: mma.m16n8k32.s32.{s8|u8}.s8.s32 (IMMA full-rate for FITQ-128 / FITQ 1.0 / Q8_0)
//      - 1x full-rate FP16: mma.m16n8k16.f16.f16 (Attention / GDN / GDP / VTQ intra-block)
//   3. ABI-immune device capability probing via cudaDeviceGetAttribute (CUDA 12.8..13.x safe).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "gpu/arch_policy.cuh"
#endif

#include "quant/nvfp4.h"

namespace vx::arch::blackwell {

inline int bw_env_int(const char* name, int def_val) {
  const char* s = std::getenv(name);
  return (s && *s) ? std::atoi(s) : def_val;
}

// ---- FP4 Layout Descriptors (GGUF Split-Half vs Raw HF / ModelOpt Adjacent-Pair) ----
enum class Fp4WeightLayout : int {
  GgmlNvfp4 = 0,  // GgmlType::GGML_NVFP4 (40): 36 B / 64 elems, 4x UE4M3 + 4x 8B SplitHalf16
  GgmlMxfp4 = 1,  // GgmlType::MXFP4      (39): 17 B / 32 elems, 1x UE8M0 + 16B SplitHalf32
  VxNvfp4   = 2,  // GgmlType::NVFP4      (54): 18 B / 32 elems, 2x E4M3  + 16B interleaved lo/hi (SIMD -> SplitHalf16)
  RawMxfp4  = 3,  // Raw HF SafeTensors (DS4.1 384E / Mistral 5): split codes[N,K/2] + scales[N,K/32], Adjacent
  RawNvfp4  = 4,  // Raw ModelOpt / HF NVFP4: split codes[N,K/2] + scales[N,K/16] + tensor_scale, Adjacent
};

enum class Fp4ActOrder : int {
  Adjacent    = 0,  // lo = elem[2i], hi = elem[2i+1]
  SplitHalf16 = 1,  // per 16-elem sub-block s: lo = elem[16s + j], hi = elem[16s + 8 + j] (j=0..7)
  SplitHalf32 = 2,  // per 32-elem block b:     lo = elem[32b + j], hi = elem[32b + 16 + j] (j=0..15)
};

#if defined(__CUDACC__)
#define BW_HD __host__ __device__
#else
#define BW_HD
#endif

BW_HD constexpr Fp4ActOrder act_order_for_weight(Fp4WeightLayout wlay) {
  switch (wlay) {
    case Fp4WeightLayout::GgmlNvfp4:
    case Fp4WeightLayout::VxNvfp4:
      return Fp4ActOrder::SplitHalf16;
    case Fp4WeightLayout::GgmlMxfp4:
      return Fp4ActOrder::SplitHalf32;
    case Fp4WeightLayout::RawMxfp4:
    case Fp4WeightLayout::RawNvfp4:
    default:
      return Fp4ActOrder::Adjacent;
  }
}

BW_HD constexpr bool fp4_layout_is_mxfp4(Fp4WeightLayout wlay) {
  return wlay == Fp4WeightLayout::GgmlMxfp4 || wlay == Fp4WeightLayout::RawMxfp4;
}

#if defined(__CUDACC__)

// ---- L1-Bypass Streaming Read-Only Loads (keeps hot activations/KV/code in L1/L2 while streaming MoE weights) ----
__device__ __forceinline__ uint32_t ld_nc_noalloc_u32(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

__device__ __forceinline__ uint2 ld_nc_noalloc_u64(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
#else
  return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

__device__ __forceinline__ uint4 ld_nc_noalloc_u128(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
#else
  return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

// Byte-safe unaligned 32-bit read-only load for 17B/18B GGUF MXFP4/VX_NVFP4 blocks.
__device__ __forceinline__ uint32_t ld_unaligned_u32(const uint8_t* p) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  const unsigned off = static_cast<unsigned>(addr & 3u);
  const uint32_t* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const uint32_t lo = ld_nc_noalloc_u32(base);
  if (off == 0u) return lo;
  const uint32_t hi = ld_nc_noalloc_u32(base + 1);
  return __funnelshift_r(lo, hi, off * 8u);
}

// Fast-path 32-bit read-only load for naturally 4B-aligned 36B GGML_NVFP4 blocks (falls back safely if unaligned).
__device__ __forceinline__ uint32_t ld_u32_fast_aligned4(const uint8_t* p) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if ((addr & 3u) == 0u) return ld_nc_noalloc_u32(p);
  return ld_unaligned_u32(p);
}

// Native Blackwell 5th-gen Block-Scaled MXFP4 Tensor Core with byte-id selector `BID` in {0, 2}:
// `BID = 0` selects bytes [0..1] of sfa/sfb; `BID = 2` selects bytes [2..3] (allows 1 u32 to hold 4 scales for BK=128!).
template <int BID = 0>
__device__ __forceinline__ void mma_m16n8k64_mxfp4_ue8m0_sel(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
  static_assert(BID == 0 || BID == 2, "scale_vec::2X byte-id must be 0 or 2");
#if VX_ARCH_HAS_MMA_SM120_FP4
  constexpr uint16_t kBid = static_cast<uint16_t>(BID);
  constexpr uint16_t kTid = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Full-rate FP16-accum Tensor Core on GeForce/Workstation Blackwell (2x rate vs half-rate FP16->FP32!).
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Quantize non-negative float `amax` into ceiling UE4M3 micro-scale `sb` (scale * 6.0f >= amax when possible)
// and return both `sb` and `inv_scale = 1 / ue4m3(sb)` (with exact 0 handling).
__device__ __forceinline__ void ue4m3_scale_from_amax(float amax, uint8_t& sb_out, float& s_val_out, float& inv_out) {
  if (amax > 0.0f && isfinite(amax)) {
    const float raw = amax * (1.0f / 6.0f);
    uint8_t sb = static_cast<uint8_t>(vx::gpu::cvt_f32x2_to_e4m3x2_u16(raw, 0.0f) & 0x7Fu);
    if (sb == 0x7Fu) sb = 0x7Eu;
    float sv = vx::quant::nvfp4::ue4m3_to_f32(sb);
    if (sv * 6.0f < amax && sb < 0x7Eu) {
      ++sb;
      sv = vx::quant::nvfp4::ue4m3_to_f32(sb);
    }
    sb_out = sb;
    s_val_out = sv;
    inv_out = (sv > 0.0f) ? __fdividef(1.0f, sv) : 0.0f;
  } else {
    sb_out = 0u;
    s_val_out = 0.0f;
    inv_out = 0.0f;
  }
}

struct DeviceTraits {
  int cc = 0;           // major*10 + minor (120 = sm_120a, 121 = sm_121a)
  int sms = 0;          // 30..188 (36=5060Ti, 48=5070/Spark, 70=5070Ti, 84=5080, 170=5090, 188=PRO 6000)
  int l2_bytes = 0;     // 24MB Spark, 32-64MB 5060Ti-5080, 96MB 5090, 128MB PRO 6000
  int optin_smem = 0;   // 101376 (99 KiB) on sm_120a / sm_121a
  bool is_uma = false;  // true on DGX Spark GB10 (sm_121a integrated LPDDR5X)
  bool has_fp4_tc = false;  // compiled cubin verified to contain VX_ARCH_HAS_MMA_SM120_FP4
};

inline DeviceTraits query_device_traits(int dev = -1, cudaStream_t stream = nullptr) {
  if (dev < 0) {
    dev = 0;
    (void)cudaGetDevice(&dev);
  }
  static std::atomic<int> s_init[64] = {};
  static DeviceTraits s_cache[64] = {};
  if (dev >= 0 && dev < 64 && s_init[dev].load(std::memory_order_acquire) == 2) {
    return s_cache[dev];
  }

  DeviceTraits t{};
  int maj = 0, minr = 0, sms = 0, l2 = 0, smem = 0, integ = 0;
  (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  (void)cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
  (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  (void)cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
  (void)cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  (void)cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);

  t.cc = maj * 10 + minr;
  t.sms = (sms > 0) ? sms : 48;
  t.l2_bytes = (l2 > 0) ? l2 : (32 * 1024 * 1024);
  t.optin_smem = (smem > 0) ? smem : 101376;
  t.is_uma = (integ != 0) || (t.cc == 121);
  if (t.cc == 120 || t.cc == 121) {
    t.has_fp4_tc = vx::gpu::compiled_binary_has_sm120a_fp4(stream);
  }

  if (dev >= 0 && dev < 64) {
    // Only cache permanently once has_fp4_tc could actually be probed outside stream capture.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (stream != nullptr && cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
                            cap != cudaStreamCaptureStatusNone);
    if (!capturing) {
      int expected = 0;
      if (s_init[dev].compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        s_cache[dev] = t;
        s_init[dev].store(2, std::memory_order_release);
      } else if (s_init[dev].load(std::memory_order_acquire) == 2) {
        return s_cache[dev];
      }
    }
  }
  return t;
}

inline bool is_blackwell_sm12x(int cc) {
  return cc == 120 || cc == 121 || cc == 1200 || cc == 1210;
}

// L2-adaptive 2D CTA swizzle group_m sized to active Blackwell SKU L2 cache (24..128 MB).
inline int recommended_group_m(const DeviceTraits& t) {
  const int env_gm = bw_env_int("VX_BW_GROUP_M", 0);
  if (env_gm > 0) return env_gm;
  if (t.l2_bytes >= 90 * 1024 * 1024) return 8;   // RTX 5090 (96 MB) / RTX PRO 6000 (128 MB)
  if (t.l2_bytes >= 44 * 1024 * 1024) return 6;   // RTX 5070 / 5070 Ti / 5080 (48-64 MB)
  return 4;                                        // RTX 5060 / 5060 Ti (32 MB) / DGX Spark (24 MB)
}

// Shape- and L2-aware 2D swizzle `group_m` (ported from BlackwellXceed-Dense bxd-v031):
// Balances active A vs B L2 working set across every Blackwell SKU (32..128 MiB L2, 36..188 SMs).
inline int select_bw_w4a4_group_m(const DeviceTraits& t, int M, int K, bool two_term, bool use_large) {
  const int bm = use_large ? 128 : (two_term ? 64 : 128);
  const int bn = use_large ? (two_term ? 128 : 256) : 128;
  const int tok_tiles = std::max(1, (M + bm - 1) / bm);

  const int env_gm = bw_env_int("VX_BW_GROUP_M", 0);
  if (env_gm > 0) return std::clamp(env_gm, 1, tok_tiles);

  const int active_ctas = use_large ? std::max(1, t.sms) : std::max(1, t.sms * 2);
  const double a_tile_b = static_cast<double>(bm) * static_cast<double>(K) * (two_term ? 1.125 : 0.5625);
  const double b_tile_b = static_cast<double>(bn) * static_cast<double>(K) * 0.5625;
  const double l2_budget = std::max(16.0 * 1024.0 * 1024.0, 0.55 * static_cast<double>(t.l2_bytes));
  const int ideal_gm = static_cast<int>(std::lround(std::sqrt(
      static_cast<double>(active_ctas) * b_tile_b / std::max(1.0, a_tile_b))));
  const int max_a_gm = std::max(4, static_cast<int>((0.35 * l2_budget) / std::max(1.0, a_tile_b)));
  const int cap_gm = std::min({16, tok_tiles, max_a_gm});
  return std::clamp(ideal_gm, std::min(4, tok_tiles), std::max(1, cap_gm));
}

// DGX Spark (24 MB L2, 227 GB/s LPDDR5X) benefits from tighter prefill chunking below 24K ctx
// and wider single-read M=17..32 speculative tree verification.
inline int recommended_prefill_chunk(const DeviceTraits& t, int seq_len) {
  if (t.is_uma || t.cc == 121) {
    return (seq_len >= 24576) ? 2048 : 1024;
  }
  return (t.l2_bytes >= 90 * 1024 * 1024) ? 2048 : 1024;
}

// ---- Bank-conflict-free SMEM XOR Swizzles (verified on sm_120a/121a for cp.async.16B + ldmatrix.x4) ----
__device__ __forceinline__ int sw64_byte(int row, int col_byte) {
  return row * 64 + ((((col_byte >> 4) ^ ((row >> 1) & 3)) << 4) | (col_byte & 15));
}

__device__ __forceinline__ int sw128_byte(int row, int col_byte) {
  return row * 128 + (col_byte ^ ((row & 7) << 4));
}

// ---- Exact Hardware Micro-Scale & FP4/FP8 Conversion Primitives ----
__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint32_t u = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(b));
  return __low2float(*reinterpret_cast<const __half2*>(&u));
#else
  return vx::quant::nvfp4::ue4m3_to_f32(b);
#endif
}

__device__ __forceinline__ __half2 ue4m3_to_half2_dev(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint16_t dup = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
  const uint32_t u = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(dup);
  return *reinterpret_cast<const __half2*>(&u);
#else
  return __float2half2_rn(vx::quant::nvfp4::ue4m3_to_f32(b));
#endif
}

__device__ __forceinline__ float ue8m0_to_f32_dev(uint8_t e) {
  if (e == 0xFFu) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ __half2 fp4x2_to_half2_dev(uint8_t packed2) {
  const uint32_t u = vx::gpu::cvt_e2m1x2_to_f16x2_u32(packed2);
  return *reinterpret_cast<const __half2*>(&u);
}

// Ceiling power-of-two UE8M0 scale byte `sb in [1..253]` (scale = 2^(sb - 127)) and exact `1/scale`
// such that `amax / scale <= max_mag` (`448.0f` for MXFP8 E4M3FN, `6.0f` for MXFP4 E2M1).
template <int MAX_MAG_INT>
__device__ __forceinline__ void ue8m0_scale_from_amax(float amax, uint8_t& sb_out, float& inv_out) {
  if (amax > 0.0f && isfinite(amax)) {
    constexpr float kInvMax = 1.0f / static_cast<float>(MAX_MAG_INT);
    const float ratio = amax * kInvMax;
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

// Sanitize 4 packed UE8M0 scale bytes: map 0xFF (OCP MX NaN) to 0x00 without branching.
__device__ __forceinline__ uint32_t sanitize_ue8m0x4(uint32_t v) {
#if defined(__CUDA_ARCH__)
  return v & ~__vcmpeq4(v, 0xFFFFFFFFu);
#else
  uint32_t out = 0;
  for (int i = 0; i < 4; ++i) {
    const uint32_t b = (v >> (8 * i)) & 0xFFu;
    if (b != 0xFFu) out |= (b << (8 * i));
  }
  return out;
#endif
}

// Sanitize 4 packed UE4M3 scale bytes: strip sign bit and map 0x7F (NaN) to 0x00 without branching.
__device__ __forceinline__ uint32_t sanitize_ue4m3x4(uint32_t v) {
  const uint32_t u = v & 0x7F7F7F7Fu;
#if defined(__CUDA_ARCH__)
  return u & ~__vcmpeq4(u, 0x7F7F7F7Fu);
#else
  uint32_t out = 0;
  for (int i = 0; i < 4; ++i) {
    const uint32_t b = (u >> (8 * i)) & 0x7Fu;
    if (b != 0x7Fu) out |= (b << (8 * i));
  }
  return out;
#endif
}

// Fast activation helpers shared across Qwen4/Flash-Next (SwiGLU), Mistral 5 (clamped ReLU^2), DS4.1 (clamped SwiGLU).
__device__ __forceinline__ float bw_silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float bw_clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(limit, u));
  }
  return bw_silu(g) * u;
}

__device__ __forceinline__ float bw_clamped_relu2(float x, float clamp_c) {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    float t;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x / clamp_c));
#else
    t = tanhf(x / clamp_c);
#endif
    const float y = clamp_c * t;
    return y * y;
  }
  return x * x;
}

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::blackwell
