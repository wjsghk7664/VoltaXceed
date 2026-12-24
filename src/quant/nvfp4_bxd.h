#pragma once
// BlackwellXceed-Dense (`bxd`) Native Blackwell sm_120 FP4 / MXFP4 / MXFP8 Quantization Header.
//
// Exact GGUF & NVIDIA ModelOpt Binary Layouts:
//   1. GGML_NVFP4 (GgmlType::GGML_NVFP4 = 40, 64 elems / 36 B = 4.500 bpw):
//        bytes [0..3]:  uint8_t d[4]    — 4 x FP8 UE4M3 (e4m3fn non-negative) scales for 4 x 16 sub-blocks
//        bytes [4..35]: uint8_t qs[32]  — 64 x FP4 E2M1 nibbles (sub-block s=0..3 at qs[8*s..8*s+7],
//                                         lo nibble = elem 2*i, hi nibble = elem 2*i + 1)
//        Companion per-tensor scalar `weight_scale_2` (FP32, default 1.0f):
//          w_real = e2m1(q) * ue4m3(d[s]) * weight_scale_2
//        Matches `meta-models/Muse-Glimmer-1.5-30B-NVFP4` bit-for-bit AND Blackwell `sm_120a`
//        `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X` (K=64 = 1 block!).
//
//   2. MXFP4 (GgmlType::MXFP4 = 39, 32 elems / 17 B = 4.250 bpw):
//        byte  [0]:     uint8_t e       — UE8M0 exponent (`2^(e - 127)`, 0xFF -> 0)
//        bytes [1..16]: uint8_t qs[16]  — 32 x FP4 E2M1 nibbles (GGML split-half: lo = elem i, hi = elem i + 16)
//
//   3. MXFP8 (GgmlType::MXFP8 = 70, 32 elems / 33 B = 8.250 bpw):
//        byte  [0]:     uint8_t e       — UE8M0 exponent (`2^(e - 127)`)
//        bytes [1..32]: uint8_t qs[32]  — 32 x FP8 E4M3FN signed weights (QAT Vision Tower!)
//
// Copyright 2026 BlackwellXceed-Dense Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#define BXD_HAVE_CUDA_FP4_HDR 1
#endif
#define BXD_HD __host__ __device__
#define BXD_FI __forceinline__
#else
#define BXD_HD
#define BXD_FI inline
#endif

namespace vx::quant::nvfp4 {

inline constexpr int kTypeMXFP4 = 39;
inline constexpr int kTypeNVFP4 = 40;
inline constexpr int kTypeMXFP8 = 70;

BXD_HD constexpr bool is_nvfp4(int type) { return type == kTypeNVFP4; }
BXD_HD constexpr bool is_mxfp4(int type) { return type == kTypeMXFP4; }
BXD_HD constexpr bool is_mxfp8(int type) { return type == kTypeMXFP8; }
BXD_HD constexpr bool is_blackwell_fp(int type) {
  return type == kTypeNVFP4 || type == kTypeMXFP4 || type == kTypeMXFP8;
}

// Exact FP4 E2M1 lookup table (sign bit 3, 2-bit exp, 1-bit mantissa):
// 0..7: +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0
// 8..15: -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
BXD_HD BXD_FI float e2m1_to_f32(uint8_t nib) {
  // Explicit switch avoids CUDA 12.8 sm_120a cicc -O3 local constexpr array spills/miscompiles.
  float mag = 0.0f;
  switch (nib & 0x7u) {
    case 0: mag = 0.0f; break;
    case 1: mag = 0.5f; break;
    case 2: mag = 1.0f; break;
    case 3: mag = 1.5f; break;
    case 4: mag = 2.0f; break;
    case 5: mag = 3.0f; break;
    case 6: mag = 4.0f; break;
    default: mag = 6.0f; break;
  }
  return (nib & 0x8u) ? -mag : mag;
}

// Exact IEEE-754 FP16 bit patterns for FP4 E2M1:
BXD_HD BXD_FI uint16_t e2m1_to_f16_bits(uint8_t nib) {
  uint16_t mag = 0x0000u;
  switch (nib & 0x7u) {
    case 0: mag = 0x0000u; break;
    case 1: mag = 0x3800u; break;
    case 2: mag = 0x3C00u; break;
    case 3: mag = 0x3E00u; break;
    case 4: mag = 0x4000u; break;
    case 5: mag = 0x4200u; break;
    case 6: mag = 0x4400u; break;
    default: mag = 0x4600u; break;
  }
  return static_cast<uint16_t>(mag | ((nib & 0x8u) ? 0x8000u : 0x0000u));
}

// Exact FP8 E4M3FN (bias=7, no Inf, 0x7F/0xFF=NaN -> 0.0f) to FP32:
BXD_HD BXD_FI float fp8_e4m3fn_to_f32(uint8_t b) {
  const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t mant = b & 0x7u;
  if (exp == 0xFu && mant == 0x7u) return 0.0f;  // NaN -> 0
  if (exp == 0u) {
    if (mant == 0u) {
      uint32_t z = sign;
      float f = 0.0f;
      std::memcpy(&f, &z, sizeof(f));
      return f;
    }
    // Subnormal: (-1)^s * 2^(-6) * (mant / 8) = (-1)^s * mant * 2^(-9)
    const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
    return sign ? -mag : mag;
  }
  // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
  const uint32_t f32_exp = (exp + 120u) << 23;  // 127 - 7 = 120
  const uint32_t f32_mant = mant << 20;
  const uint32_t bits = sign | f32_exp | f32_mant;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Unsigned UE4M3 scale (NVIDIA NVFP4 block scale: identical bit layout to positive FP8 E4M3FN, bit 7 = 0):
BXD_HD BXD_FI float ue4m3_to_f32(uint8_t b) {
  return fp8_e4m3fn_to_f32(b & 0x7Fu);
}

// Unsigned UE8M0 power-of-two scale (MXFP4 / MXFP8: 2^(e - 127), e == 0xFF -> NaN -> 0):
BXD_HD BXD_FI float ue8m0_to_f32(uint8_t e) {
  if (e == 0xFFu) return 0.0f;
  if (e == 0u) {
    // 2^-127 is an FP32 subnormal: 0x00400000
    const uint32_t bits = 0x00400000u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
  }
  const uint32_t bits = static_cast<uint32_t>(e) << 23;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Quantize non-negative float `x >= 0` to nearest FP8 UE4M3 (max 448.0f, IEEE round-to-nearest-even):
BXD_HD BXD_FI uint8_t f32_to_ue4m3(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;  // exp=15, mant=6 -> 2^8 * 1.75 = 448
  if (x < (1.0f / 512.0f)) {
    return (x > (1.0f / 1024.0f)) ? 1u : 0u;  // RNE: exact midpoint 2^-10 ties to even (0)
  }
  if (x < (1.0f / 64.0f)) {
    // Subnormal: mant * 2^-9, mant in 1..7 (round-to-nearest-even)
    const float scaled = x * 512.0f;
    int m = static_cast<int>(scaled);
    const float frac = scaled - static_cast<float>(m);
    if (frac > 0.5f || (frac == 0.5f && (m & 1))) ++m;
    if (m >= 8) return 0x08u;  // smallest normal = 2^-6
    return static_cast<uint8_t>(m);
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 120;  // bias 7
  uint32_t mant23 = bits & 0x7FFFFFu;
  // Round-to-nearest-even to 3 mantissa bits (shift 20):
  uint32_t round_bit = 0x7FFFFu + ((mant23 >> 20) & 1u);
  uint32_t r = mant23 + round_bit;
  if (r & 0x800000u) {
    r = 0;
    ++exp;
  }
  uint32_t m3 = (r >> 20) & 0x7u;
  if (exp >= 15 && m3 >= 7u) return 0x7Eu;
  if (exp >= 16) return 0x7Eu;
  if (exp <= 0) return 0x08u;
  return static_cast<uint8_t>((static_cast<uint32_t>(exp) << 3) | m3);
}

// Quantize float `x` to nearest FP4 E2M1 nibble (round-to-nearest-even midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
BXD_HD BXD_FI uint8_t f32_to_e2m1(float x) {
  if (!(x == x)) return 0u;  // NaN -> 0.0
  const uint8_t s = (x < 0.0f) ? 8u : 0u;
  const float a = (x < 0.0f) ? -x : x;
  uint8_t code = 0u;
  if (a <= 0.25f)      code = 0u;  // 0.0 (even ties to 0)
  else if (a < 0.75f)  code = 1u;  // 0.5
  else if (a <= 1.25f) code = 2u;  // 1.0 (even ties to 2)
  else if (a < 1.75f)  code = 3u;  // 1.5
  else if (a <= 2.5f)  code = 4u;  // 2.0 (even ties to 4)
  else if (a < 3.5f)   code = 5u;  // 3.0
  else if (a <= 5.0f)  code = 6u;  // 4.0 (even ties to 6)
  else                 code = 7u;  // 6.0
  return static_cast<uint8_t>(s | code);
}

// Encode 64 floats into one canonical GGML_NVFP4 block (36 B) given per-tensor `scale2` (`> 0`):
inline void encode_block_nvfp4(const float* src64, float scale2, uint8_t* dst36) {
  const float inv_s2 = (scale2 > 1e-30f) ? (1.0f / scale2) : 1.0f;
  for (int sb = 0; sb < 4; ++sb) {
    const float* p = src64 + sb * 16;
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const float v = std::fabs(p[i]);
      if (v > amax) amax = v;
    }
    const uint8_t d_u8 = f32_to_ue4m3((amax / 6.0f) * inv_s2);
    dst36[sb] = d_u8;
    const float eff_d = ue4m3_to_f32(d_u8) * scale2;
    const float inv_d = (eff_d > 1e-30f) ? (1.0f / eff_d) : 0.0f;
    uint8_t* q = dst36 + 4 + sb * 8;
    for (int i = 0; i < 8; ++i) {
      const uint8_t lo = f32_to_e2m1(p[2 * i] * inv_d);
      const uint8_t hi = f32_to_e2m1(p[2 * i + 1] * inv_d);
      q[i] = static_cast<uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
    }
  }
}

// Decode one canonical GGML_NVFP4 block (36 B) into 64 floats (with optional global `scale2`):
inline void decode_block_nvfp4(const uint8_t* src36, float scale2, float* dst64) {
  for (int sb = 0; sb < 4; ++sb) {
    const float d = ue4m3_to_f32(src36[sb]) * scale2;
    const uint8_t* q = src36 + 4 + sb * 8;
    float* out = dst64 + sb * 16;
    for (int i = 0; i < 8; ++i) {
      const uint8_t byte = q[i];
      out[2 * i]     = e2m1_to_f32(byte & 0xFu) * d;
      out[2 * i + 1] = e2m1_to_f32(byte >> 4) * d;
    }
  }
}

// Decode one MXFP4 block (17 B) into 32 floats (standard GGML split-half order):
inline void decode_block_mxfp4(const uint8_t* src17, float* dst32) {
  const float d = ue8m0_to_f32(src17[0]);
  const uint8_t* q = src17 + 1;
  for (int i = 0; i < 16; ++i) {
    const uint8_t byte = q[i];
    dst32[i]      = e2m1_to_f32(byte & 0xFu) * d;
    dst32[i + 16] = e2m1_to_f32(byte >> 4) * d;
  }
}

// Decode one MXFP8 block (33 B) into 32 floats:
inline void decode_block_mxfp8(const uint8_t* src33, float* dst32) {
  const float d = ue8m0_to_f32(src33[0]);
  const uint8_t* q = src33 + 1;
  for (int i = 0; i < 32; ++i) {
    dst32[i] = fp8_e4m3fn_to_f32(q[i]) * d;
  }
}

#if defined(__CUDACC__)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(BXD_HAVE_CUDA_FP4_HDR) && ( \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && ( \
      (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1100) || \
      (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300))))
#define BXD_DEV_HAS_FP4_CVT 1
#else
#define BXD_DEV_HAS_FP4_CVT 0
#endif

// Hardware 1-cycle FP4 E2M1x2 -> FP16x2 conversion on Blackwell sm_100a/sm_120a (fallback LUT on generic/older archs):
__device__ __forceinline__ __half2 e2m1x2_to_half2_dev(uint8_t packed2) {
#if BXD_DEV_HAS_FP4_CVT
  const __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed2), __NV_E2M1);
  return __half2(raw);
#else
  const uint16_t lo = e2m1_to_f16_bits(packed2 & 0xFu);
  const uint16_t hi = e2m1_to_f16_bits(packed2 >> 4);
  const uint32_t h2 = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  return *reinterpret_cast<const __half2*>(&h2);
#endif
}

// Fast device FP8 E4M3FNx2 -> FP16x2 conversion on Ada/Hopper/Blackwell (sm_89+ hardware cvt.rn.f16x2.e4m3x2!):
__device__ __forceinline__ __half2 e4m3x2_to_half2_dev(uint16_t packed2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t out_u32 = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_u32) : "h"(packed2));
  return *reinterpret_cast<const __half2*>(&out_u32);
#else
  const float f0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed2 & 0xFFu));
  const float f1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed2 >> 8));
  return __floats2half2_rn(f0, f1);
#endif
}

// Fast device 2x FP32 -> packed E2M1x2 byte on Blackwell sm_100a/sm_120a:
__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_dev(float f0, float f1) {
#if BXD_DEV_HAS_FP4_CVT
  return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(f0, f1), __NV_E2M1, cudaRoundNearest));
#else
  return static_cast<uint8_t>((f32_to_e2m1(f0) & 0xFu) | ((f32_to_e2m1(f1) & 0xFu) << 4));
#endif
}

#endif  // __CUDACC__

}  // namespace vx::quant::nvfp4
