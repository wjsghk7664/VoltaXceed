#pragma once
// Exact device dequantization of one 32-element group of a GGUF block: the formulas and the operation order of
// src/quant/dequant.cpp (which follows ggml's dequantize_row_*, MIT (c) 2023-2026 The ggml authors), with every
// multiply and subtract rounded separately (__fmul_rn / __fsub_rn: no contraction), so a dequantized weight here is
// bit-identical to the CPU reference's. Kernel tests check that (vx gpu-kcheck).
#include "core/ggml_types.h"
#include "kern/kcommon.cuh"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include <cuda_bf16.h>
#endif

namespace vx::kern {

// ggml type ids (core/ggml_types.h)
enum : int {
  T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9,
  T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
  T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22,
  T_IQ4_XS = 23, T_IQ1_M = 29, T_BF16 = 30, T_TQ1_0 = 34, T_TQ2_0 = 35, T_MXFP4 = 39,
  T_GGML_NVFP4 = 40, T_Q1_0 = 41, T_Q2_0 = 42,
  T_NVFP4 = 54, T_NVFP3 = 55,
  T_FITQ_T2 = 58, T_FITQ_T2P5 = 59, T_FITQ_T3 = 60, T_FITQ_T3P5 = 61, T_FITQ_T4 = 62, T_FITQ_T5 = 63,
  // Runtime-only 16B-aligned split-Q8_0 VRAM layout ([256B int8 qs][16B 8xfp16 d] per 256 cols = 272 B; never on disk).
  T_Q8S = 9001,
};

template <int T> struct Fmt;
template <> struct Fmt<T_F32> { static constexpr int BE = 32, BB = 128; };
template <> struct Fmt<T_F16> { static constexpr int BE = 32, BB = 64; };
template <> struct Fmt<T_BF16> { static constexpr int BE = 32, BB = 64; };
template <> struct Fmt<T_Q4_0> { static constexpr int BE = 32, BB = 18; };
template <> struct Fmt<T_Q4_1> { static constexpr int BE = 32, BB = 20; };
template <> struct Fmt<T_Q5_0> { static constexpr int BE = 32, BB = 22; };
template <> struct Fmt<T_Q5_1> { static constexpr int BE = 32, BB = 24; };
template <> struct Fmt<T_Q8_0> { static constexpr int BE = 32, BB = 34; };
template <> struct Fmt<T_Q8S> { static constexpr int BE = 256, BB = 272; };
template <> struct Fmt<T_Q8_1> { static constexpr int BE = 32, BB = 36; };
template <> struct Fmt<T_IQ4_NL> { static constexpr int BE = 32, BB = 18; };
template <> struct Fmt<T_GGML_NVFP4> { static constexpr int BE = 64, BB = 36; };
template <> struct Fmt<T_Q1_0> { static constexpr int BE = 128, BB = 18; };
template <> struct Fmt<T_Q2_0> { static constexpr int BE = 64, BB = 18; };
template <> struct Fmt<T_Q2_K> { static constexpr int BE = 256, BB = 84; };
template <> struct Fmt<T_Q3_K> { static constexpr int BE = 256, BB = 110; };
template <> struct Fmt<T_IQ4_XS> { static constexpr int BE = 256, BB = 136; };
template <> struct Fmt<T_Q4_K> { static constexpr int BE = 256, BB = 144; };
template <> struct Fmt<T_Q5_K> { static constexpr int BE = 256, BB = 176; };
template <> struct Fmt<T_Q6_K> { static constexpr int BE = 256, BB = 210; };
template <> struct Fmt<T_Q8_K> { static constexpr int BE = 256, BB = 292; };
template <> struct Fmt<T_IQ1_S> { static constexpr int BE = 256, BB = 50; };
template <> struct Fmt<T_IQ1_M> { static constexpr int BE = 256, BB = 56; };
template <> struct Fmt<T_IQ2_XXS> { static constexpr int BE = 256, BB = 66; };
template <> struct Fmt<T_IQ2_XS> { static constexpr int BE = 256, BB = 74; };
template <> struct Fmt<T_IQ2_S> { static constexpr int BE = 256, BB = 82; };
template <> struct Fmt<T_IQ3_XXS> { static constexpr int BE = 256, BB = 98; };
template <> struct Fmt<T_IQ3_S> { static constexpr int BE = 256, BB = 110; };
template <> struct Fmt<T_TQ1_0> { static constexpr int BE = 256, BB = 54; };
template <> struct Fmt<T_TQ2_0> { static constexpr int BE = 256, BB = 66; };
template <> struct Fmt<T_MXFP4> { static constexpr int BE = 32, BB = 17; };
template <> struct Fmt<T_NVFP4> { static constexpr int BE = 32, BB = 18; };
template <> struct Fmt<T_NVFP3> { static constexpr int BE = 32, BB = 14; };
template <> struct Fmt<T_FITQ_T2> { static constexpr int BE = 128, BB = 34; };
template <> struct Fmt<T_FITQ_T2P5> { static constexpr int BE = 128, BB = 42; };
template <> struct Fmt<T_FITQ_T3> { static constexpr int BE = 128, BB = 50; };
template <> struct Fmt<T_FITQ_T3P5> { static constexpr int BE = 128, BB = 58; };
template <> struct Fmt<T_FITQ_T4> { static constexpr int BE = 128, BB = 66; };
template <> struct Fmt<T_FITQ_T5> { static constexpr int BE = 128, BB = 82; };

__device__ __forceinline__ float fm(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float neg_if(float v, uint32_t signs, int j) { return (signs >> j) & 1u ? -v : v; }

// y[0..32) = group g (0 .. BE/32 - 1) of the block at `b`.
template <int T> __device__ __forceinline__ void deq32(const uint8_t* b, int g, float (&y)[32]);

template <> __device__ __forceinline__ void deq32<T_F32>(const uint8_t* b, int, float (&y)[32]) {
  if ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) {
    const float4* p = reinterpret_cast<const float4*>(b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 v = __ldg(p + i);
      y[4 * i] = v.x, y[4 * i + 1] = v.y, y[4 * i + 2] = v.z, y[4 * i + 3] = v.w;
    }
  } else {
    Words<32> w;
    w.load(b);
#pragma unroll
    for (int i = 0; i < 32; ++i) y[i] = __uint_as_float(w.w[i]);
  }
}
template <> __device__ __forceinline__ void deq32<T_F16>(const uint8_t* b, int, float (&y)[32]) {
  if ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) {
    const uint4* p = reinterpret_cast<const uint4*>(b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = __ldg(p + i);
      const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) y[8 * i + 2 * k] = f16f(u[k] & 0xffffu), y[8 * i + 2 * k + 1] = f16f(u[k] >> 16);
    }
  } else {
    Words<16> w;
    w.load(b);
#pragma unroll
    for (int i = 0; i < 16; ++i) y[2 * i] = f16f(w.w[i] & 0xffffu), y[2 * i + 1] = f16f(w.w[i] >> 16);
  }
}
template <> __device__ __forceinline__ void deq32<T_BF16>(const uint8_t* b, int, float (&y)[32]) {
  if ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) {
    const uint4* p = reinterpret_cast<const uint4*>(b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = __ldg(p + i);
      const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[k]));
        y[8 * i + 2 * k] = bf.x;
        y[8 * i + 2 * k + 1] = bf.y;
#else
        y[8 * i + 2 * k] = __uint_as_float(u[k] << 16);
        y[8 * i + 2 * k + 1] = __uint_as_float(u[k] & 0xffff0000u);
#endif
      }
    }
  } else {
    Words<16> w;
    w.load(b);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint32_t u = w.w[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
      y[2 * i] = bf.x;
      y[2 * i + 1] = bf.y;
#else
      y[2 * i] = __uint_as_float(u << 16);
      y[2 * i + 1] = __uint_as_float(u & 0xffff0000u);
#endif
    }
  }
}

// Blackwell sm_120a native NVFP4 (e2m1x2 -> f16x2 raw bits via cvt.rn.f16x2.e2m1x2)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ uint32_t nvfp4_e2m1x2_to_f16x2_bits(uint32_t byte_val) {
  uint32_t f16x2 = 0;
  const uint16_t raw_b = static_cast<uint16_t>(byte_val & 0xffu);
  asm("{\n\t"
      ".reg .b8 b0;\n\t"
      "mov.b16 {b0, _}, %1;\n\t"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
      "}\n"
      : "=r"(f16x2)
      : "h"(raw_b));
  return f16x2;
}
#endif

// Blackwell sm_120a native NVFP4 (e2m1x2 -> f16x2 via cvt.rn.f16x2.e2m1x2) with exact LUT fallback on < sm_120a
__device__ __forceinline__ float2 nvfp4_e2m1x2_to_f32x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
  const uint32_t f16x2 = nvfp4_e2m1x2_to_f16x2_bits(byte_val);
  return __half22float2(*reinterpret_cast<const __half2*>(&f16x2));
#else
  // E2M1 magnitude * 2: {0, 1, 2, 3, 4, 6, 8, 12}
  constexpr uint32_t kLut0 = 0x03020100u, kLut1 = 0x0c080604u;
  auto dec1 = [&](uint32_t nib) -> float {
    const uint32_t mag2 = __byte_perm(kLut0, kLut1, nib & 7u) & 0xffu;
    const float v = static_cast<float>(mag2) * 0.5f;
    return (nib & 8u) ? -v : v;
  };
  return make_float2(dec1(byte_val & 0xfu), dec1((byte_val >> 4) & 0xfu));
#endif
}

__device__ __forceinline__ int mxfp4_val2_dev(uint32_t nib) {
  constexpr uint32_t kLut0 = 0x03020100u, kLut1 = 0x0c080604u;
  const int mag2 = static_cast<int>(__byte_perm(kLut0, kLut1, nib & 7u) & 0xffu);
  return (nib & 8u) ? -mag2 : mag2;  // -0 == 0 in int -> +0.0f when cast to float and multiplied by d >= 0
}

template <> __device__ __forceinline__ void deq32<T_MXFP4>(const uint8_t* b, int, float (&y)[32]) {
  const float d = quant::nvfp::ue8m0_to_f32_half(b[0]);
  Words<4> w;
  w.load(b + 1);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(j);
    y[j] = fm(static_cast<float>(mxfp4_val2_dev(q & 0xfu)), d);
    y[j + 16] = fm(static_cast<float>(mxfp4_val2_dev(q >> 4)), d);
  }
}

template <> __device__ __forceinline__ void deq32<T_GGML_NVFP4>(const uint8_t* b, int g, float (&y)[32]) {
  Words<1> sw;
  sw.load(b);
  Words<4> qw;
  qw.load(b + 4 + 16 * g);
  const float d0 = quant::nvfp::ue4m3_to_f32_half(static_cast<uint8_t>(sw.byte(2 * g)));
  const float d1 = quant::nvfp::ue4m3_to_f32_half(static_cast<uint8_t>(sw.byte(2 * g + 1)));
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t q0 = qw.byte(j);
    const uint32_t q1 = qw.byte(8 + j);
    y[j] = fm(static_cast<float>(mxfp4_val2_dev(q0 & 0xfu)), d0);
    y[j + 8] = fm(static_cast<float>(mxfp4_val2_dev(q0 >> 4)), d0);
    y[16 + j] = fm(static_cast<float>(mxfp4_val2_dev(q1 & 0xfu)), d1);
    y[24 + j] = fm(static_cast<float>(mxfp4_val2_dev(q1 >> 4)), d1);
  }
}

template <> __device__ __forceinline__ void deq32<T_Q1_0>(const uint8_t* b, int g, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0)), neg_d = -d;
  Words<1> qw;
  qw.load(b + 2 + 4 * g);
  const uint32_t bits = qw.u32(0);
#pragma unroll
  for (int j = 0; j < 32; ++j) y[j] = ((bits >> j) & 1u) ? d : neg_d;
}

template <> __device__ __forceinline__ void deq32<T_NVFP4>(const uint8_t* b, int, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  Words<4> w;
  w.load(b + 2);
  const float s0 = quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(h.byte(0)));
  const float s1 = quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(h.byte(1)));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float2 p = nvfp4_e2m1x2_to_f32x2(w.byte(j));
    y[j] = fm(s0, p.x);
    y[j + 16] = fm(s1, p.y);
  }
}

template <> __device__ __forceinline__ void deq32<T_NVFP3>(const uint8_t* b, int, float (&y)[32]) {
  Words<3> w;
  w.load(b);
  Words<1> wh;
  wh.load(b + 10);
  const float s0 = fm(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(w.byte(0))), quant::nvfp::kNvfp3InvScale);
  const float s1 = fm(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(w.byte(1))), quant::nvfp::kNvfp3InvScale);
  const uint32_t L0 = w.u32(2), L1 = w.u32(6), H = wh.w[0];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint32_t q0 = quant::nvfp::nvfp3_unpack_i8x4(L0, H, 0, g);
    const uint32_t q1 = quant::nvfp::nvfp3_unpack_i8x4(L1, H, 1, g);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      y[4 * g + k] = fm(s0, static_cast<float>(static_cast<int8_t>((q0 >> (8 * k)) & 0xffu)));
      y[16 + 4 * g + k] = fm(s1, static_cast<float>(static_cast<int8_t>((q1 >> (8 * k)) & 0xffu)));
    }
  }
}
template <> __device__ __forceinline__ void deq32<T_Q8_0>(const uint8_t* b, int, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  Words<8> w;
  w.load(b + 2);
  const float d = f16f(h.u16(0));
#pragma unroll
  for (int j = 0; j < 32; ++j) y[j] = fm(static_cast<float>(static_cast<int8_t>(w.byte(j))), d);
}
template <> __device__ __forceinline__ void deq32<T_Q8S>(const uint8_t* b, int g, float (&y)[32]) {
  // Split-Q8_0 super-block (272 B, 256 elements): [256B int8 qs (8 x 32B)][16B 8xfp16 d].
  Words<1> h;
  h.load(b + 256 + 2 * g);
  Words<8> w;
  w.load(b + 32 * g);
  const float d = f16f(h.u16(0));
#pragma unroll
  for (int j = 0; j < 32; ++j) y[j] = fm(static_cast<float>(static_cast<int8_t>(w.byte(j))), d);
}
template <> __device__ __forceinline__ void deq32<T_IQ4_NL>(const uint8_t* b, int, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  Words<4> w;
  w.load(b + 2);
  const float d = f16f(h.u16(0));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(j);
    y[j] = fm(d, static_cast<float>(d_kvalues_iq4nl[q & 0xf]));
    y[j + 16] = fm(d, static_cast<float>(d_kvalues_iq4nl[q >> 4]));
  }
}
template <> __device__ __forceinline__ void deq32<T_Q2_0>(const uint8_t* b, int g, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> w;
  w.load(b + 2 + 8 * g);
#pragma unroll
  for (int j = 0; j < 32; ++j) y[j] = fm(static_cast<float>(static_cast<int>((w.byte(j / 4) >> ((j % 4) * 2)) & 3u) - 1), d);
}
template <> __device__ __forceinline__ void deq32<T_IQ4_XS>(const uint8_t* b, int ib, float (&y)[32]) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);  // blocks are 8-byte aligned (136 B)
  const uint32_t w0 = __ldg(p), w1 = __ldg(p + 1);
  const float d = f16f(w0 & 0xffffu);
  const uint32_t sh = w0 >> 16;
  const uint32_t sl = (w1 >> (8 * (ib / 2))) & 0xffu;
  const int ls = static_cast<int>(((sl >> (4 * (ib % 2))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
  const float dl = fm(d, static_cast<float>(ls - 32));
  const uint32_t* q = p + 2 + 4 * ib;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t v = __ldg(q + k);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t qb = (v >> (8 * i)) & 0xffu;
      y[4 * k + i] = fm(dl, static_cast<float>(d_kvalues_iq4nl[qb & 0xf]));
      y[4 * k + i + 16] = fm(dl, static_cast<float>(d_kvalues_iq4nl[qb >> 4]));
    }
  }
}

__device__ __forceinline__ void scale_min_k4(int j, const uint32_t (&s)[3], uint32_t& d, uint32_t& m) {
  auto q = [&](int i) { return (s[i >> 2] >> ((i & 3) * 8)) & 0xffu; };
  if (j < 4) {
    d = q(j) & 63;
    m = q(j + 4) & 63;
  } else {
    d = (q(j + 4) & 0xf) | ((q(j - 4) >> 6) << 4);
    m = (q(j + 4) >> 4) | ((q(j - 0) >> 6) << 4);
  }
}
template <> __device__ __forceinline__ void deq32<T_Q4_K>(const uint8_t* b, int g, float (&y)[32]) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);  // 144 B blocks: 16-byte aligned
  const uint32_t w0 = __ldg(p);
  const uint32_t sc[3] = {__ldg(p + 1), __ldg(p + 2), __ldg(p + 3)};
  const float d = f16f(w0 & 0xffffu), mn = f16f(w0 >> 16);
  uint32_t s, m;
  scale_min_k4(g, sc, s, m);
  const float d1 = fm(d, static_cast<float>(s)), m1 = fm(mn, static_cast<float>(m));
  const uint32_t* q = p + 4 + 8 * (g / 2);
  const int shift = (g & 1) * 4;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t v = __ldg(q + k);
#pragma unroll
    for (int i = 0; i < 4; ++i) y[4 * k + i] = __fsub_rn(fm(d1, static_cast<float>((v >> (8 * i + shift)) & 0xfu)), m1);
  }
}
template <> __device__ __forceinline__ void deq32<T_Q5_K>(const uint8_t* b, int g, float (&y)[32]) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);  // 176 B blocks: 16-byte aligned
  const uint32_t w0 = __ldg(p);
  const uint32_t sc[3] = {__ldg(p + 1), __ldg(p + 2), __ldg(p + 3)};
  const float d = f16f(w0 & 0xffffu), mn = f16f(w0 >> 16);
  uint32_t s, m;
  scale_min_k4(g, sc, s, m);
  const float d1 = fm(d, static_cast<float>(s)), m1 = fm(mn, static_cast<float>(m));
  const int c = g / 2;
  const uint32_t ubit = (g & 1) ? (2u << (2 * c)) : (1u << (2 * c));
  const uint32_t* qh = p + 4;
  const uint32_t* ql = p + 12 + 8 * c;
  const int shift = (g & 1) * 4;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t v = __ldg(ql + k), h = __ldg(qh + k);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q = ((v >> (8 * i + shift)) & 0xfu) + ((((h >> (8 * i)) & 0xffu) & ubit) ? 16u : 0u);
      y[4 * k + i] = __fsub_rn(fm(d1, static_cast<float>(q)), m1);
    }
  }
}
template <> __device__ __forceinline__ void deq32<T_Q6_K>(const uint8_t* b, int g, float (&y)[32]) {
  const int n = g / 4, qq = g % 4;
  Words<8> ql, qh;
  ql.load(b + 64 * n + 32 * (qq & 1));
  qh.load(b + 128 + 32 * n);
  Words<4> t;
  t.load(b + 192);
  Words<1> dw;
  dw.load(b + 206);  // bytes 206..209 end at 210 (exact end of 210 B Q6_K block)
  const float d = f16f(dw.u16(2));
  const float s0 = fm(d, static_cast<float>(static_cast<int8_t>(t.byte(8 * n + 2 * qq)))),
              s1 = fm(d, static_cast<float>(static_cast<int8_t>(t.byte(8 * n + 2 * qq + 1))));
  const int lsh = (qq >> 1) * 4, hsh = 2 * qq;
#pragma unroll
  for (int l = 0; l < 32; ++l) {
    const int q = static_cast<int>(((ql.byte(l) >> lsh) & 0xfu) | (((qh.byte(l) >> hsh) & 3u) << 4)) - 32;
    y[l] = fm(l < 16 ? s0 : s1, static_cast<float>(q));
  }
}
template <> __device__ __forceinline__ void deq32<T_IQ2_XXS>(const uint8_t* b, int ib, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> w;
  w.load(b + 2 + 8 * ib);
  const uint32_t a1 = w.w[1];
  const float db = fm(fm(d, 0.5f + static_cast<float>(a1 >> 28)), 0.25f);
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint64_t gr = d_iq2xxs_grid[w.byte(l)];
    const uint32_t signs = d_ksigns_iq2xs[(a1 >> (7 * l)) & 127];
#pragma unroll
    for (int j = 0; j < 8; ++j) y[8 * l + j] = neg_if(fm(db, static_cast<float>((gr >> (8 * j)) & 0xffu)), signs, j);
  }
}
template <> __device__ __forceinline__ void deq32<T_IQ2_XS>(const uint8_t* b, int ib, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> w;
  w.load(b + 2 + 8 * ib);
  Words<1> s;
  s.load(b + 66 + ib);
  const uint32_t sc = s.byte(0);
  const float db0 = fm(fm(d, 0.5f + static_cast<float>(sc & 0xf)), 0.25f);
  const float db1 = fm(fm(d, 0.5f + static_cast<float>(sc >> 4)), 0.25f);
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t q = w.u16(2 * l);
    const uint64_t gr = d_iq2xs_grid[q & 511];
    const uint32_t signs = d_ksigns_iq2xs[q >> 9];
    const float db = l < 2 ? db0 : db1;
#pragma unroll
    for (int j = 0; j < 8; ++j) y[8 * l + j] = neg_if(fm(db, static_cast<float>((gr >> (8 * j)) & 0xffu)), signs, j);
  }
}
template <> __device__ __forceinline__ void deq32<T_IQ2_S>(const uint8_t* b, int ib, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<1> qs, sg, hs, sc;
  qs.load(b + 2 + 4 * ib);
  sg.load(b + 2 + 32 + 4 * ib);
  hs.load(b + 66 + ib);
  sc.load(b + 74 + ib);
  const uint32_t s = sc.byte(0), qh = hs.byte(0);
  const float db0 = fm(fm(d, 0.5f + static_cast<float>(s & 0xf)), 0.25f);
  const float db1 = fm(fm(d, 0.5f + static_cast<float>(s >> 4)), 0.25f);
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const float dl = l < 2 ? db0 : db1;
    const uint64_t gr = d_iq2s_grid[qs.byte(l) | ((qh << (8 - 2 * l)) & 0x300u)];
    const uint32_t signs = sg.byte(l);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[8 * l + j] = neg_if(fm(dl, static_cast<float>((gr >> (8 * j)) & 0xffu)), signs, j);
  }
}
template <> __device__ __forceinline__ void deq32<T_IQ3_XXS>(const uint8_t* b, int ib, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> qs;
  qs.load(b + 2 + 8 * ib);
  Words<1> sa;
  sa.load(b + 66 + 4 * ib);
  const uint32_t aux32 = sa.w[0];
  const float db = fm(fm(d, 0.5f + static_cast<float>(aux32 >> 28)), 0.5f);
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t signs = d_ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
    const uint32_t g1 = d_iq3xxs_grid[qs.byte(2 * l)], g2 = d_iq3xxs_grid[qs.byte(2 * l + 1)];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[8 * l + j] = neg_if(fm(db, static_cast<float>((g1 >> (8 * j)) & 0xffu)), signs, j);
      y[8 * l + 4 + j] = neg_if(fm(db, static_cast<float>((g2 >> (8 * j)) & 0xffu)), signs, j + 4);
    }
  }
}
template <> __device__ __forceinline__ void deq32<T_IQ3_S>(const uint8_t* b, int g, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  const float d = f16f(h.u16(0));
  Words<2> qs;
  qs.load(b + 2 + 8 * g);
  Words<1> sg, hb, sc;
  sg.load(b + 74 + 4 * g);
  hb.load(b + 66 + g);
  sc.load(b + 106 + g / 2);
  const uint32_t s = sc.byte(0), qh = hb.byte(0);
  const float db = fm(d, static_cast<float>(1 + 2 * static_cast<int>((g & 1) ? (s >> 4) : (s & 0xf))));
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t g1 = d_iq3s_grid[qs.byte(2 * l) | ((qh << (8 - 2 * l)) & 256u)];
    const uint32_t g2 = d_iq3s_grid[qs.byte(2 * l + 1) | ((qh << (7 - 2 * l)) & 256u)];
    const uint32_t signs = sg.byte(l);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[8 * l + j] = neg_if(fm(db, static_cast<float>((g1 >> (8 * j)) & 0xffu)), signs, j);
      y[8 * l + 4 + j] = neg_if(fm(db, static_cast<float>((g2 >> (8 * j)) & 0xffu)), signs, j + 4);
    }
  }
}
template <> __device__ __forceinline__ void deq32<T_Q4_0>(const uint8_t* b, int, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  Words<4> w;
  w.load(b + 2);
  const float d = f16f(h.u16(0));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(j);
    y[j] = fm(static_cast<float>(static_cast<int>(q & 0xfu) - 8), d);
    y[j + 16] = fm(static_cast<float>(static_cast<int>(q >> 4) - 8), d);
  }
}
template <> __device__ __forceinline__ void deq32<T_Q4_1>(const uint8_t* b, int, float (&y)[32]) {
  Words<5> w;
  w.load(b);
  const float d = f16f(w.u16(0)), m = f16f(w.u16(2));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(4 + j);
    y[j] = __fadd_rn(fm(static_cast<float>(q & 0xfu), d), m);
    y[j + 16] = __fadd_rn(fm(static_cast<float>(q >> 4), d), m);
  }
}
template <> __device__ __forceinline__ void deq32<T_Q5_0>(const uint8_t* b, int, float (&y)[32]) {
  Words<1> h;
  h.load(b);
  Words<5> w;
  w.load(b + 2);
  const float d = f16f(h.u16(0));
  const uint32_t qh = w.u32(0);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(4 + j);
    const uint32_t xh0 = ((qh >> (j + 0)) << 4) & 0x10u;
    const uint32_t xh1 = ((qh >> (j + 12))) & 0x10u;
    y[j] = fm(static_cast<float>(static_cast<int>((q & 0xfu) | xh0) - 16), d);
    y[j + 16] = fm(static_cast<float>(static_cast<int>((q >> 4) | xh1) - 16), d);
  }
}
template <> __device__ __forceinline__ void deq32<T_Q5_1>(const uint8_t* b, int, float (&y)[32]) {
  Words<6> w;
  w.load(b);
  const float d = f16f(w.u16(0)), m = f16f(w.u16(2));
  const uint32_t qh = w.u32(4);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t q = w.byte(8 + j);
    const uint32_t xh0 = ((qh >> (j + 0)) << 4) & 0x10u;
    const uint32_t xh1 = ((qh >> (j + 12))) & 0x10u;
    y[j] = __fadd_rn(fm(static_cast<float>((q & 0xfu) | xh0), d), m);
    y[j + 16] = __fadd_rn(fm(static_cast<float>((q >> 4) | xh1), d), m);
  }
}
template <> __device__ __forceinline__ void deq32<T_Q8_1>(const uint8_t* b, int, float (&y)[32]) {
  Words<9> w;
  w.load(b);
  const float d = f16f(w.u16(0));
#pragma unroll
  for (int j = 0; j < 32; ++j) y[j] = fm(static_cast<float>(static_cast<int8_t>(w.byte(4 + j))), d);
}
template <> __device__ __forceinline__ void deq32<T_Q2_K>(const uint8_t* b, int g, float (&y)[32]) {
  const int n = g >> 2, j = g & 3, shift = 2 * j;
  Words<1> sc, dm;
  sc.load(b + 8 * n + 2 * j);
  dm.load(b + 80);
  Words<8> qs;
  qs.load(b + 16 + 32 * n);
  const float dall = f16f(dm.u16(0)), dmin = f16f(dm.u16(2));
  const uint32_t s0 = sc.byte(0), s1 = sc.byte(1);
  const float d0 = fm(dall, static_cast<float>(s0 & 0xfu)), m0 = fm(dmin, static_cast<float>(s0 >> 4));
  const float d1 = fm(dall, static_cast<float>(s1 & 0xfu)), m1 = fm(dmin, static_cast<float>(s1 >> 4));
#pragma unroll
  for (int l = 0; l < 32; ++l) {
    const uint32_t q = (qs.byte(l) >> shift) & 3u;
    y[l] = __fsub_rn(fm(l < 16 ? d0 : d1, static_cast<float>(q)), l < 16 ? m0 : m1);
  }
}
template <> __device__ __forceinline__ void deq32<T_Q3_K>(const uint8_t* b, int g, float (&y)[32]) {
  const int n = g >> 2, j = g & 3, shift = 2 * j;
  const uint32_t m = 1u << g;
  Words<8> hm, qs;
  hm.load(b);
  qs.load(b + 32 + 32 * n);
  const uint8_t* scb = b + 96;  // scales[12] + fp16 d (read directly to avoid runtime-indexed register array spills)
  const float dall = f16f(static_cast<uint32_t>(scb[12]) | (static_cast<uint32_t>(scb[13]) << 8));
  auto unpack_sc = [&](int is) -> int {
    if (is < 4) return static_cast<int>((scb[is] & 0xfu) | (((scb[is + 8] >> 0) & 3u) << 4));
    if (is < 8) return static_cast<int>((scb[is] & 0xfu) | (((scb[is + 4] >> 2) & 3u) << 4));
    if (is < 12) return static_cast<int>((scb[is - 8] >> 4) | (((scb[is + 0] >> 4) & 3u) << 4));
    return static_cast<int>((scb[is - 8] >> 4) | (((scb[is - 4] >> 6) & 3u) << 4));
  };
  const float dl0 = fm(dall, static_cast<float>(unpack_sc(2 * g + 0) - 32));
  const float dl1 = fm(dall, static_cast<float>(unpack_sc(2 * g + 1) - 32));
#pragma unroll
  for (int l = 0; l < 32; ++l) {
    const int q = static_cast<int>((qs.byte(l) >> shift) & 3u) - ((hm.byte(l) & m) ? 0 : 4);
    y[l] = fm(l < 16 ? dl0 : dl1, static_cast<float>(q));
  }
}
template <> __device__ __forceinline__ void deq32<T_Q8_K>(const uint8_t* b, int g, float (&y)[32]) {
  Words<1> dw;
  dw.load(b);
  const float d = __uint_as_float(dw.u32(0));
  Words<8> qs;
  qs.load(b + 4 + 32 * g);
#pragma unroll
  for (int l = 0; l < 32; ++l) y[l] = fm(d, static_cast<float>(static_cast<int8_t>(qs.byte(l))));
}
template <> __device__ __forceinline__ void deq32<T_IQ1_S>(const uint8_t* b, int ib, float (&y)[32]) {
  Words<1> dw, qsw, qhw;
  dw.load(b);
  qsw.load(b + 2 + 4 * ib);
  qhw.load(b + 34 + 2 * ib);
  const float dall = f16f(dw.u16(0));
  const uint32_t qh = qhw.u16(0);
  const float dl = fm(dall, static_cast<float>(2 * ((qh >> 12) & 7u) + 1));
  const float delta = (qh & 0x8000u) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
#pragma unroll
  for (int il = 0; il < 4; ++il) {
    const uint32_t idx = qsw.byte(il) | (((qh >> (3 * il)) & 7u) << 8);
    const uint32_t gr = d_iq1s_grid_gpu[idx];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t nib = (gr >> (((j & 3) * 8) + ((j >> 2) * 4))) & 0xfu;
      y[8 * il + j] = fm(dl, __fadd_rn(static_cast<float>(nib), delta));
    }
  }
}
template <> __device__ __forceinline__ void deq32<T_IQ1_M>(const uint8_t* b, int ib, float (&y)[32]) {
  Words<1> qsw, qhw, sc_ib;
  qsw.load(b + 4 * ib);
  qhw.load(b + 32 + 2 * ib);
  sc_ib.load(b + 48 + 2 * (ib >> 1));
  Words<2> scw;
  scw.load(b + 48);
  const uint32_t sc0 = scw.u16(0), sc1 = scw.u16(2), sc2 = scw.u16(4), sc3 = scw.u16(6);
  const uint32_t scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
  const float dall = f16f(scale_u16);
  const uint32_t s16 = sc_ib.u16(0);
  const int sh_base = 6 * (ib & 1);
#pragma unroll
  for (int il = 0; il < 4; ++il) {
    const float dl = fm(dall, static_cast<float>(2 * ((s16 >> (sh_base + 3 * (il >> 1))) & 7u) + 1));
    const uint32_t qhb = qhw.byte(il >> 1);
    const float delta = (qhb & (0x08u << (4 * (il & 1)))) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
    const uint32_t idx = qsw.byte(il) | (((qhb >> (4 * (il & 1))) & 7u) << 8);
    const uint32_t gr = d_iq1s_grid_gpu[idx];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t nib = (gr >> (((j & 3) * 8) + ((j >> 2) * 4))) & 0xfu;
      y[8 * il + j] = fm(dl, __fadd_rn(static_cast<float>(nib), delta));
    }
  }
}
template <> __device__ __forceinline__ void deq32<T_TQ1_0>(const uint8_t* b, int g, float (&y)[32]) {
  const float d = f16f(static_cast<uint32_t>(b[52]) | (static_cast<uint32_t>(b[53]) << 8));
  const uint32_t pow3_lut = 0x511b0903u;  // bytes: 3, 9, 27, 81
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const int j = 32 * g + k;
    int byte_idx, digit;
    if (j < 160) {
      byte_idx = j & 31;
      digit = j >> 5;
    } else if (j < 240) {
      byte_idx = 32 + ((j - 160) & 15);
      digit = (j - 160) >> 4;
    } else {
      byte_idx = 48 + ((j - 240) & 3);
      digit = (j - 240) >> 2;
    }
    const uint32_t p3 = (digit == 0) ? 1u : ((pow3_lut >> (8 * (digit - 1))) & 0xffu);
    const uint32_t shifted = (static_cast<uint32_t>(b[byte_idx]) * p3) & 0xffu;
    const int code = static_cast<int>((shifted * 3u) >> 8) - 1;
    y[k] = fm(d, static_cast<float>(code));
  }
}
template <> __device__ __forceinline__ void deq32<T_TQ2_0>(const uint8_t* b, int g, float (&y)[32]) {
  Words<8> qs;
  qs.load(b + 32 * (g >> 2));
  Words<1> dw;
  dw.load(b + 64);
  const float d = f16f(dw.u16(0));
  const int shift = 2 * (g & 3);
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const int code = static_cast<int>((qs.byte(k) >> shift) & 3u) - 1;
    y[k] = fm(d, static_cast<float>(code));
  }
}
[[maybe_unused]] static __device__ __noinline__ void deq32_fitq_rt(int ftype, const uint8_t* b, int g, float* y) {
  float full[128];
  switch (ftype) {
    case T_FITQ_T2: quant::fitq::decode_block_rot<T_FITQ_T2>(b, full); break;
    case T_FITQ_T2P5: quant::fitq::decode_block_rot<T_FITQ_T2P5>(b, full); break;
    case T_FITQ_T3: quant::fitq::decode_block_rot<T_FITQ_T3>(b, full); break;
    case T_FITQ_T3P5: quant::fitq::decode_block_rot<T_FITQ_T3P5>(b, full); break;
    case T_FITQ_T4: quant::fitq::decode_block_rot<T_FITQ_T4>(b, full); break;
    default: quant::fitq::decode_block_rot<T_FITQ_T5>(b, full); break;
  }
  quant::fitq::rot128_inv(full);
  const int off = 32 * (g & 3);
#pragma unroll 1
  for (int k = 0; k < 32; ++k) y[k] = full[off + k];
}
template <> __device__ __forceinline__ void deq32<T_FITQ_T2>(const uint8_t* b, int g, float (&y)[32]) { deq32_fitq_rt(T_FITQ_T2, b, g, y); }
template <> __device__ __forceinline__ void deq32<T_FITQ_T2P5>(const uint8_t* b, int g, float (&y)[32]) { deq32_fitq_rt(T_FITQ_T2P5, b, g, y); }
template <> __device__ __forceinline__ void deq32<T_FITQ_T3>(const uint8_t* b, int g, float (&y)[32]) { deq32_fitq_rt(T_FITQ_T3, b, g, y); }
template <> __device__ __forceinline__ void deq32<T_FITQ_T3P5>(const uint8_t* b, int g, float (&y)[32]) { deq32_fitq_rt(T_FITQ_T3P5, b, g, y); }
template <> __device__ __forceinline__ void deq32<T_FITQ_T4>(const uint8_t* b, int g, float (&y)[32]) { deq32_fitq_rt(T_FITQ_T4, b, g, y); }
template <> __device__ __forceinline__ void deq32<T_FITQ_T5>(const uint8_t* b, int g, float (&y)[32]) { deq32_fitq_rt(T_FITQ_T5, b, g, y); }

inline __host__ __device__ bool deq32_rt_supported(int type) {
  return type == T_Q8S || (type >= 0 && vx::ggml_deq32_supported(static_cast<uint32_t>(type)));
}

// Runtime-format 32-element group dequantization: one device helper for any supported GGUF weight format.
__device__ __forceinline__ void deq32_rt(int type, const uint8_t* row, int g, float (&y)[32]) {
#define VX_DEQ_CASE(TT) \
  case TT: deq32<TT>(row + static_cast<int64_t>(g / (Fmt<TT>::BE / 32)) * Fmt<TT>::BB, g % (Fmt<TT>::BE / 32), y); return;
  switch (type) {
    VX_DEQ_CASE(T_F32) VX_DEQ_CASE(T_F16) VX_DEQ_CASE(T_BF16)
    VX_DEQ_CASE(T_Q4_0) VX_DEQ_CASE(T_Q4_1) VX_DEQ_CASE(T_Q5_0) VX_DEQ_CASE(T_Q5_1)
    VX_DEQ_CASE(T_Q8_0) VX_DEQ_CASE(T_Q8S) VX_DEQ_CASE(T_Q8_1)
    VX_DEQ_CASE(T_Q1_0) VX_DEQ_CASE(T_Q2_0) VX_DEQ_CASE(T_Q2_K) VX_DEQ_CASE(T_Q3_K)
    VX_DEQ_CASE(T_Q4_K) VX_DEQ_CASE(T_Q5_K) VX_DEQ_CASE(T_Q6_K) VX_DEQ_CASE(T_Q8_K)
    VX_DEQ_CASE(T_IQ1_S) VX_DEQ_CASE(T_IQ1_M)
    VX_DEQ_CASE(T_IQ2_XXS) VX_DEQ_CASE(T_IQ2_XS) VX_DEQ_CASE(T_IQ2_S)
    VX_DEQ_CASE(T_IQ3_XXS) VX_DEQ_CASE(T_IQ3_S)
    VX_DEQ_CASE(T_IQ4_NL) VX_DEQ_CASE(T_IQ4_XS)
    VX_DEQ_CASE(T_TQ1_0) VX_DEQ_CASE(T_TQ2_0)
    VX_DEQ_CASE(T_MXFP4) VX_DEQ_CASE(T_GGML_NVFP4) VX_DEQ_CASE(T_NVFP4) VX_DEQ_CASE(T_NVFP3)
    VX_DEQ_CASE(T_FITQ_T2) VX_DEQ_CASE(T_FITQ_T2P5) VX_DEQ_CASE(T_FITQ_T3)
    VX_DEQ_CASE(T_FITQ_T3P5) VX_DEQ_CASE(T_FITQ_T4) VX_DEQ_CASE(T_FITQ_T5)
    default:
      for (int j = 0; j < 32; ++j) y[j] = __int_as_float(0x7fc00000);  // unsupported: NaN, caught by the checks
  }
#undef VX_DEQ_CASE
}

}  // namespace vx::kern
