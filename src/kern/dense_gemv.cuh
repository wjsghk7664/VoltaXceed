#pragma once
// Dense-track GEMV v2: batch-invariant GEMV over raw GGUF blocks with
// fp32 activations and exact weights - every weight is the bit pattern src/quant/dequant.cpp (ggml's formulas) gives,
// products and sums are fp32 in a fixed order. No activation quantization: lossless weight decode (same math as the
// reference up to fp32 summation order, verified against an fp64 reference).
//
// Target SASS (per weight and lane, T = window rows): a few integer ops to pull the code out of its word (SIMD within
// a register: 4 codes per LOP3), PRMT + FADD to turn a code byte into an exact float (0x4B000000 | b = 2^23 + b), one
// FMUL (FSUB) for the ggml scale (min), then T FFMA. x is read once per 4 columns per window row and reused for the
// RW output rows a warp owns. Weights are read with wide loads (64 / 128-bit where the block alignment allows,
// funnel-shifted 32-bit words for the 2-byte aligned Q6_K / Q8_0 blocks), all loads of a step issued before use.
//
// Layout of the work ("wide" kernel): a warp owns RW output rows and walks the input in steps of SC columns
// (SC = 32 lanes x E weights). Lane l always takes the same E columns of a step (format-specific map, chosen so that
// its code bytes are contiguous). KS warps of a block split the steps of the same rows (warp ks takes steps ks, ks+KS,
// ...); their partial sums meet in shared memory and are added in ks order. Summation order of an output row:
// lane-local (steps ascending, 4-column groups ascending, columns ascending) -> xor butterfly over 32 lanes -> ks
// ascending. It depends on (format, K, KS) only - never on how many rows the window has.
// The "narrow" kernel serves short rows (K < SC or K % SC != 0): LPR lanes per row, lanes take units li, li + LPR, ...
//
// Borrowed: the warp-per-row split + xor-tree combine of llama.cpp mmvq / dmmv (ggml-cuda, MIT (c) 2023-2026 The ggml
// authors) as carried by Strata (8183c6b6, MIT (c) 2026 Niko1221 and the Strata contributors) and kern/gemv.cuh; the 16-entry PRMT table lookup idea of llama.cpp
// get_int_from_table_16 (ggml-cuda vecdotq.cuh, MIT) - rewritten here (selector bit 3 handled by a third PRMT);
// the 0x4B000000 exact int -> float trick (IEEE-754 2^23 + byte bias). Formulas: ggml dequantize_row_*.
#include <algorithm>
#include <cstdlib>

#include "core/error.h"
#include "kern/fitq_kernels.cuh"
#include "kern/gemv.cuh"

namespace vx::kern::dense {

// ---------------------------------------------------------------------------------------------------------------
// exact small-integer -> float: byte k of w (0..255) as a float, via 2^23 + b
__device__ __forceinline__ float u8f(uint32_t w, int k) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | static_cast<uint32_t>(k))) - 8388608.f;
}
// byte k of w minus `bias` (exact: the result is a small integer)
template <int BIAS>
__device__ __forceinline__ float u8f_minus(uint32_t w, int k) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | static_cast<uint32_t>(k))) - (8388608.f + static_cast<float>(BIAS));
}
// 8 bytes at a 2-byte aligned address as two words (aligned loads + funnel shift; only reads past p + 8 when unaligned)
__device__ __forceinline__ uint2 ld8_unal(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
  const uint32_t sh = static_cast<uint32_t>(a & 3) * 8;
  const uint32_t x0 = wld(q), x1 = wld(q + 1), x2 = sh ? wld(q + 2) : 0u;
  return make_uint2(__funnelshift_r(x0, x1, sh), __funnelshift_r(x1, x2, sh));
}
// 4 bytes at a 2-byte aligned address as one word (aligned loads + funnel shift; only reads past p + 4 when unaligned)
__device__ __forceinline__ uint32_t ld4_unal(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
  const uint32_t sh = static_cast<uint32_t>(a & 3) * 8;
  const uint32_t x0 = wld(q), x1 = sh ? wld(q + 1) : 0u;
  return __funnelshift_r(x0, x1, sh);
}
// 16-bit little-endian value at a 2-byte aligned address
__device__ __forceinline__ uint32_t ld16_al2(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t w = wld(reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3)));
  return (w >> ((a & 2) * 8)) & 0xffffu;
}
__device__ __forceinline__ float byte_i8f(uint32_t w, int k) {  // signed byte k of w as float (exact)
  return u8f_minus<128>(w ^ 0x80808080u, k);
}

// ---------------------------------------------------------------------------------------------------------------
// Per-format decoders for the wide kernel (v2b: every lane-dependent offset, shift and selector is computed once per
// kernel in a Lane record, so a step is only loads + decode + FMA). Each decoder has:
//   E (weights per lane per step), SC = 32 E (columns per step), STEP_BYTES (bytes of one row per step), G = E / 4,
//   Lane (per-lane constants incl. col[g] = first column of 4-column group g inside the step), Raw / Sc registers,
//   load(p = row + step * STEP_BYTES, L, raw), scales(raw, L, sc), dec4(raw, sc, L, g, w[4]) = the 4 exact weights.
// Row starts and STEP_BYTES are multiples of 4 for every (format, K) served (checked by gemv2_supported), so the
// alignment of a lane's bytes inside a step is the same in every step and every row of a matrix.
template <int F> struct Dec;

// byte (selector sel = 0x7540 | k) of w as a float, minus BIAS: exact small integer
template <int BIAS>
__device__ __forceinline__ float sel_f(uint32_t w, uint32_t sel) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, sel)) - (8388608.f + static_cast<float>(BIAS));
}
// aligned 3-word load + funnel shift: 8 bytes at (p + off_al + sh / 8) with off_al 4-aligned, sh in {0, 8, 16, 24}
__device__ __forceinline__ uint2 ld8_sh(const uint8_t* p, int off_al, uint32_t sh) {
  const uint32_t* q = reinterpret_cast<const uint32_t*>(p + off_al);
  const uint32_t x0 = wld(q), x1 = wld(q + 1), x2 = sh ? wld(q + 2) : 0u;
  return make_uint2(__funnelshift_r(x0, x1, sh), __funnelshift_r(x1, x2, sh));
}

template <> struct Dec<T_BF16> {
  static constexpr int E = 8, SC = 256, STEP_BYTES = 512, G = 2;
  struct Lane { int off; int col[G]; };
  struct Raw { uint4 v; };
  struct Sc {};
  static __device__ __forceinline__ Lane lane_init(int lane) { return {16 * lane, {8 * lane, 8 * lane + 4}}; }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) { r.v = wld(reinterpret_cast<const uint4*>(p + L.off)); }
  static __device__ __forceinline__ void scales(const Raw&, const Lane&, Sc&) {}
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc&, const Lane&, int g, float (&w)[4]) {
    const uint32_t a = g ? r.v.z : r.v.x, b = g ? r.v.w : r.v.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    w[0] = b0.x, w[1] = b0.y, w[2] = b1.x, w[3] = b1.y;
#else
    w[0] = __uint_as_float(a << 16), w[1] = __uint_as_float(a & 0xffff0000u);
    w[2] = __uint_as_float(b << 16), w[3] = __uint_as_float(b & 0xffff0000u);
#endif
  }
};

template <> struct Dec<T_F32> {
  static constexpr int E = 8, SC = 256, STEP_BYTES = 1024, G = 2;
  struct Lane { int off; int col[G]; };
  struct Raw { float4 a, b; };
  struct Sc {};
  static __device__ __forceinline__ Lane lane_init(int lane) { return {32 * lane, {8 * lane, 8 * lane + 4}}; }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    const float4* q = reinterpret_cast<const float4*>(p + L.off);
    r.a = wld(q), r.b = wld(q + 1);
  }
  static __device__ __forceinline__ void scales(const Raw&, const Lane&, Sc&) {}
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc&, const Lane&, int g, float (&w)[4]) {
    const float4 v = g ? r.b : r.a;
    w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
  }
};

// Q8_0: 34-byte blocks of 32 (fp16 d, 32 x int8). Step = 8 blocks; lane = (block b = a / 4, bytes 8 (a % 4) .. + 8).
template <> struct Dec<T_Q8_0> {
  static constexpr int E = 8, SC = 256, STEP_BYTES = 272, G = 2;
  struct Lane { int q_al, d_al; uint32_t q_sh, d_sh; int col[G]; };
  struct Raw { uint2 q; uint32_t d; };
  struct Sc { float d; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 2, pp = lane & 3;
    const int od = 34 * b, oq = 34 * b + 2 + 8 * pp;
    const int c = 32 * b + 8 * pp;
    return {oq & ~3, od & ~3, static_cast<uint32_t>(oq & 3) * 8, static_cast<uint32_t>(od & 3) * 8, {c, c + 4}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.q = ld8_sh(p, L.q_al, L.q_sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane&, Sc& s) { s.d = f16f(r.d & 0xffffu); }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint32_t v = (g ? r.q.y : r.q.x) ^ 0x80808080u;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(u8f_minus<128>(v, k), s.d);  // ggml: x * d
  }
};

// Q8S (runtime-only 16B-aligned split-Q8_0 VRAM layout, 0 B extra vs Q8_0, bit-exact weights):
// 272-byte super-blocks of 256 elements = [256B int8 qs][16B 8xfp16 d]. Step = 1 super-block (256 cols = 272 B).
// Each lane reads 8 consecutive int8 weights of one 32-element block with ONE aligned LDG.E.64 (uint2);
// only lanes 0..3 load the 16B of fp16 scales (zero redundant scale loads) and __shfl_sync broadcasts them.
// Zero register spills across T = 1..8 (40..76 regs) -> 892 GB/s (99.2% V100 peak) on large dense projections.
template <> struct Dec<T_Q8S> {
  static constexpr int E = 8, SC = 256, STEP_BYTES = 272, G = 2;
  struct Lane {
    int q_off, d_off, d_src;
    bool d_load, d_hi;
    int col[G];
  };
  struct Raw { uint2 q; uint32_t d_raw; };
  struct Sc { float d; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int c = lane * 8;
    return {lane * 8,
            256 + (lane & 3) * 4,
            lane >> 3,
            lane < 4,
            (lane & 4) != 0,
            {c, c + 4}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.q = wld(reinterpret_cast<const uint2*>(p + L.q_off));
    r.d_raw = L.d_load ? wld(reinterpret_cast<const uint32_t*>(p + L.d_off)) : 0u;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) {
    const uint32_t pair = __shfl_sync(0xffffffffu, r.d_raw, L.d_src);
    s.d = f16f(L.d_hi ? (pair >> 16) : (pair & 0xffffu));
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint32_t v = (g ? r.q.y : r.q.x) ^ 0x80808080u;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(u8f_minus<128>(v, k), s.d);
  }
};

// Q4_K / Q5_K scale + min of sub-block j (0..7) from the 12 packed bytes (ggml get_scale_min_k4), branch-free;
// sel = 0x4440 | (j & 3) picks byte j & 3 of a word.
__device__ __forceinline__ void k4_scale_min(uint32_t sel, bool hi, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t& sc, uint32_t& mn) {
  const uint32_t b0 = __byte_perm(s0, 0, sel), b1 = __byte_perm(s1, 0, sel), b2 = __byte_perm(s2, 0, sel);
  sc = hi ? ((b2 & 0xfu) | ((b0 >> 6) << 4)) : (b0 & 63u);
  mn = hi ? ((b2 >> 4) | ((b1 >> 6) << 4)) : (b1 & 63u);
}
// Lane constants shared by Q4_K / Q5_K: 16 lanes per super-block, lane a' takes code bytes 8 a' .. + 8: sub-block
// j = a' / 4 (columns 64 j + 8 (a' % 4) + (0..7): low nibbles, sub-block 2 j; + 32: high nibbles, sub-block 2 j + 1)
struct KLane {
  int sb, qs_off, qh_off;
  uint32_t sel0, sel1;  // byte selectors of sub-blocks 2 j, 2 j + 1
  bool hi;              // 2 j >= 4
  int bit0;             // Q5_K: bit 2 j of qh
  int col[4];
};
__device__ __forceinline__ KLane klane(int lane, int sb_bytes, int qs_base) {
  KLane L;
  const int a = lane & 15, j = a >> 2, l0 = 8 * (a & 3);
  L.sb = (lane >> 4) * sb_bytes;
  L.qs_off = L.sb + qs_base + 8 * a;
  L.qh_off = L.sb + 16 + l0;
  L.sel0 = 0x4440u | static_cast<uint32_t>((2 * j) & 3);
  L.sel1 = 0x4440u | static_cast<uint32_t>((2 * j + 1) & 3);
  L.hi = 2 * j >= 4;
  L.bit0 = 2 * j;
  const int c = 256 * (lane >> 4) + 64 * j + l0;
  L.col[0] = c, L.col[1] = c + 4, L.col[2] = c + 32, L.col[3] = c + 36;
  return L;
}
__device__ __forceinline__ void k_scales(const uint4& h, const KLane& L, float& d0, float& m0, float& d1, float& m1) {
  const float d = f16f(h.x & 0xffffu), mn = f16f(h.x >> 16);
  uint32_t sc, m;
  k4_scale_min(L.sel0, L.hi, h.y, h.z, h.w, sc, m);
  d0 = __fmul_rn(d, static_cast<float>(sc)), m0 = __fmul_rn(mn, static_cast<float>(m));
  k4_scale_min(L.sel1, L.hi, h.y, h.z, h.w, sc, m);
  d1 = __fmul_rn(d, static_cast<float>(sc)), m1 = __fmul_rn(mn, static_cast<float>(m));
}

// Q4_K: 144-byte super-blocks of 256 (d, dmin, 12 scale bytes, 128 code bytes), 16-byte aligned. Step = 2.
template <> struct Dec<T_Q4_K> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 288, G = 4;
  using Lane = KLane;
  struct Raw { uint4 h; uint2 q; };
  struct Sc { float d0, m0, d1, m1; };
  static __device__ __forceinline__ Lane lane_init(int lane) { return klane(lane, 144, 16); }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.h = wld(reinterpret_cast<const uint4*>(p + L.sb));
    r.q = wld(reinterpret_cast<const uint2*>(p + L.qs_off));
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) { k_scales(r.h, L, s.d0, s.m0, s.d1, s.m1); }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    const uint32_t q = g >= 2 ? (v >> 4) & 0x0f0f0f0fu : v & 0x0f0f0f0fu;
    const float d = g >= 2 ? s.d1 : s.d0, m = g >= 2 ? s.m1 : s.m0;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fsub_rn(__fmul_rn(d, u8f(q, k)), m);
  }
};

// Q5_K: 176-byte super-blocks (d, dmin, 12 scale bytes, qh[32], qs[128]); the fifth bit of column 64 j + l is bit 2 j
// (low nibble) / 2 j + 1 (high nibble) of qh[l].
template <> struct Dec<T_Q5_K> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 352, G = 4;
  using Lane = KLane;
  struct Raw { uint4 h; uint2 q, qh; };
  struct Sc { float d0, m0, d1, m1; };
  static __device__ __forceinline__ Lane lane_init(int lane) { return klane(lane, 176, 48); }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.h = wld(reinterpret_cast<const uint4*>(p + L.sb));
    r.qh = wld(reinterpret_cast<const uint2*>(p + L.qh_off));
    r.q = wld(reinterpret_cast<const uint2*>(p + L.qs_off));
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) { k_scales(r.h, L, s.d0, s.m0, s.d1, s.m1); }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane& L, int g, float (&w)[4]) {
    const uint32_t v = (g & 1) ? r.q.y : r.q.x, h = (g & 1) ? r.qh.y : r.qh.x;
    const uint32_t lo = g >= 2 ? (v >> 4) & 0x0f0f0f0fu : v & 0x0f0f0f0fu;
    const uint32_t q = lo | (((h >> (L.bit0 + (g >= 2 ? 1 : 0))) & 0x01010101u) << 4);
    const float d = g >= 2 ? s.d1 : s.d0, m = g >= 2 ? s.m1 : s.m0;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fsub_rn(__fmul_rn(d, u8f(q, k)), m);
  }
};

// Q6_K: 210-byte super-blocks (ql[128], qh[64], int8 scales[16], fp16 d), 2-byte aligned. 16 lanes per super-block:
// lane a' -> half n = a' / 8, o = 8 (a' % 8): columns 128 n + o + (0..7) (low nibbles of ql[64 n + o ..]) and
// 128 n + 64 + o + (0..7) (high nibbles); the two high bits come from qh[32 n + o % 32 ..] at bit 0/4 (o < 32) or 2/6.
// The second super-block of a step starts 2 bytes past a word: its lanes read funnel-shifted words (sh = 16).
template <> struct Dec<T_Q6_K> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 420, G = 4;
  struct Lane { int ql_al, qh_al, sc_al, d_al; uint32_t sh, d_sh, sel_sc; int hs; int col[G]; };
  struct Raw { uint2 ql, qh, sc; uint32_t d; };
  struct Sc { float s0, s1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    const int sb = 210 * (lane >> 4), a = lane & 15, n = a >> 3, o = 8 * (a & 7);
    const int oql = sb + 64 * n + o, oqh = sb + 128 + 32 * n + (o & 31), osc = sb + 192 + 8 * n, od = sb + 208;
    L.ql_al = oql & ~3, L.qh_al = oqh & ~3, L.sc_al = osc & ~3, L.d_al = od & ~3;
    L.sh = static_cast<uint32_t>(oql & 3) * 8;  // same for ql, qh, sc (all offsets inside a super-block are 0 mod 4)
    L.d_sh = static_cast<uint32_t>(od & 3) * 8;
    L.sel_sc = 0x7540u | static_cast<uint32_t>(o >> 4);  // scale byte of the low columns (word x); high: word y
    L.hs = o >= 32 ? 2 : 0;
    const int c = 256 * (lane >> 4) + 128 * n + o;
    L.col[0] = c, L.col[1] = c + 4, L.col[2] = c + 64, L.col[3] = c + 68;
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.ql = ld8_sh(p, L.ql_al, L.sh);
    r.qh = ld8_sh(p, L.qh_al, L.sh);
    r.sc = ld8_sh(p, L.sc_al, L.sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) {
    const float d = f16f(r.d & 0xffffu);
    s.s0 = __fmul_rn(d, sel_f<128>(r.sc.x ^ 0x80808080u, L.sel_sc));
    s.s1 = __fmul_rn(d, sel_f<128>(r.sc.y ^ 0x80808080u, L.sel_sc));
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane& L, int g, float (&w)[4]) {
    const uint32_t v = (g & 1) ? r.ql.y : r.ql.x, h = (g & 1) ? r.qh.y : r.qh.x;
    const uint32_t lo = g >= 2 ? (v >> 4) & 0x0f0f0f0fu : v & 0x0f0f0f0fu;
    const uint32_t q = lo | (((h >> (L.hs + (g >= 2 ? 4 : 0))) & 0x03030303u) << 4);
    const float sc = g >= 2 ? s.s1 : s.s0;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(sc, u8f_minus<32>(q, k));
  }
};

// IQ4_XS: 136-byte super-blocks (fp16 d, scales_h u16, scales_l[4], qs[128]), 8-byte aligned. 16 lanes per
// super-block: lane a' -> sub-block ib = a' / 2, p = a' % 2: code bytes qs[16 ib + 8 p ..+8]: low nibbles = columns
// 32 ib + 8 p + (0..7), high nibbles = 32 ib + 16 + 8 p + (0..7). Value = d (ls - 32) kvalues_iq4nl[code].
// The 16-entry table is held as 4 words of (value + 128) bytes; PRMT looks 4 codes up at a time.
struct Iq4Table { uint32_t t0, t1, t2, t3; };
__device__ __forceinline__ Iq4Table iq4_table() {
  // kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113} + 128, little-endian bytes
  return {0x3F2D1801u, 0x766A5D4Fu, 0xA6998D81u, 0xF1D9C5B5u};
}
// 4 consecutive nibbles of v (bits 0..15) -> 4 table bytes (value + 128), in nibble order
__device__ __forceinline__ uint32_t iq4_look4(const Iq4Table& t, uint32_t v) {
  const uint32_t idx = v & 0x7777u;
  const uint32_t lo = __byte_perm(t.t0, t.t1, idx), hi = __byte_perm(t.t2, t.t3, idx);
  return __byte_perm(lo, hi, 0x3210u | ((v & 0x8888u) >> 1));
}
template <> struct Dec<T_IQ4_XS> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 272, G = 4;
  struct Lane { int sb, q_off; uint32_t sh_l, sh_h; int col[G]; };
  struct Raw { uint2 h, q; };
  struct Sc { float dl; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    const int a = lane & 15, ib = a >> 1, pp = a & 1;
    L.sb = 136 * (lane >> 4);
    L.q_off = L.sb + 8 + 16 * ib + 8 * pp;
    L.sh_l = static_cast<uint32_t>(8 * (ib >> 1) + 4 * (ib & 1));
    L.sh_h = static_cast<uint32_t>(2 * ib);
    const int c = 256 * (lane >> 4) + 32 * ib + 8 * pp;
    L.col[0] = c, L.col[1] = c + 4, L.col[2] = c + 16, L.col[3] = c + 20;
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.h = wld(reinterpret_cast<const uint2*>(p + L.sb));
    r.q = wld(reinterpret_cast<const uint2*>(p + L.q_off));
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) {
    const float d = f16f(r.h.x & 0xffffu);
    const int ls = static_cast<int>(((r.h.y >> L.sh_l) & 0xfu) | (((r.h.x >> (16 + L.sh_h)) & 3u) << 4));
    s.dl = __fmul_rn(d, static_cast<float>(ls - 32));
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const Iq4Table t = iq4_table();
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    // bytes b0..b3 of v hold (lo, hi) nibble pairs; look up all 8 nibbles, then split low / high codes
    const uint32_t a = iq4_look4(t, v), b = iq4_look4(t, v >> 16);  // a = [lo0 hi0 lo1 hi1], b = [lo2 hi2 lo3 hi3]
    const uint32_t q = g >= 2 ? __byte_perm(a, b, 0x7531u) : __byte_perm(a, b, 0x6420u);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(s.dl, u8f_minus<128>(q, k));
  }
};

// IQ4_NL (wide decoder for MTP drafter experts on gate / up v2): 18-byte blocks of 32 (fp16 d, qs[16]: low
// nibble = value j, high nibble = value 16 + j), IQ4_XS's 16-entry table. A 512-value step = 16 blocks (288 bytes); lane
// l takes block l / 2, bytes 8 (l & 1) .. + 7 of its qs - IQ4_XS's lane shape and lookups, with the block's d as the only
// scale (d x table value is exact in fp32). The blocks are 18 bytes, so half the lanes' qs / d sit 2 mod 4: aligned
// words + funnel shift (Q8_0's loads). Not in WideOk (dense gemv2 keeps its kernels for IQ4_NL).
template <> struct Dec<T_IQ4_NL> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 288, G = 4;
  struct Lane { int q_al, d_al; uint32_t q_sh, d_sh; int col[G]; };
  struct Raw { uint2 q; uint32_t d; };
  struct Sc { float dl; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 1, pp = lane & 1;
    const int od = 18 * b, oq = 18 * b + 2 + 8 * pp;
    const int c = 32 * b + 8 * pp;
    return {oq & ~3, od & ~3, static_cast<uint32_t>(oq & 3) * 8, static_cast<uint32_t>(od & 3) * 8, {c, c + 4, c + 16, c + 20}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.q = ld8_sh(p, L.q_al, L.q_sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane&, Sc& s) { s.dl = f16f(r.d & 0xffffu); }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const Iq4Table t = iq4_table();
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    const uint32_t a = iq4_look4(t, v), b = iq4_look4(t, v >> 16);  // a = [lo0 hi0 lo1 hi1], b = [lo2 hi2 lo3 hi3]
    const uint32_t q = g >= 2 ? __byte_perm(a, b, 0x7531u) : __byte_perm(a, b, 0x6420u);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(s.dl, u8f_minus<128>(q, k));
  }
};

__device__ __forceinline__ Iq4Table nvfp4_table() {
  // 2 * E2M1 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12} + 128, little-endian bytes
  return {0x83828180u, 0x8c888684u, 0x7d7e7f80u, 0x74787a7cu};
}

template <> struct Dec<T_MXFP4> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 272, G = 4;
  struct Lane { int q_al, d_al; uint32_t q_sh, d_sh; int col[G]; };
  struct Raw { uint2 q; uint32_t d; };
  struct Sc { float d; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 1, pp = lane & 1;
    const int od = 17 * b, oq = 17 * b + 1 + 8 * pp;
    const int c = 32 * b + 8 * pp;
    return {oq & ~3, od & ~3, static_cast<uint32_t>(oq & 3) * 8, static_cast<uint32_t>(od & 3) * 8, {c, c + 4, c + 16, c + 20}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.q = ld8_sh(p, L.q_al, L.q_sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane&, Sc& s) {
    s.d = quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>(r.d & 0xffu));
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const Iq4Table t = nvfp4_table();
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    const uint32_t a = iq4_look4(t, v), b = iq4_look4(t, v >> 16);
    const uint32_t q = g >= 2 ? __byte_perm(a, b, 0x7531u) : __byte_perm(a, b, 0x6420u);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(s.d, u8f_minus<128>(q, k));
  }
};

template <> struct Dec<T_NVFP4> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 288, G = 4;
  struct Lane { int q_al, d_al; uint32_t q_sh, d_sh; int col[G]; };
  struct Raw { uint2 q; uint32_t d; };
  struct Sc { float s0, s1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 1, pp = lane & 1;
    const int od = 18 * b, oq = 18 * b + 2 + 8 * pp;
    const int c = 32 * b + 8 * pp;
    return {oq & ~3, od & ~3, static_cast<uint32_t>(oq & 3) * 8, static_cast<uint32_t>(od & 3) * 8, {c, c + 4, c + 16, c + 20}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.q = ld8_sh(p, L.q_al, L.q_sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane&, Sc& s) {
    s.s0 = __fmul_rn(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(r.d & 0xffu)), 0.5f);
    s.s1 = __fmul_rn(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>((r.d >> 8) & 0xffu)), 0.5f);
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const Iq4Table t = nvfp4_table();
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    const uint32_t a = iq4_look4(t, v), b = iq4_look4(t, v >> 16);
    const uint32_t q = g >= 2 ? __byte_perm(a, b, 0x7531u) : __byte_perm(a, b, 0x6420u);
    const float sc = g >= 2 ? s.s1 : s.s0;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(sc, u8f_minus<128>(q, k));
  }
};

template <> struct Dec<T_NVFP3> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 224, G = 4;
  struct Lane { int b_off, pp; int col[G]; };
  struct Raw { uint32_t d, L, H; };
  struct Sc { float sc; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 1, pp = lane & 1;
    const int c = 32 * b + 16 * pp;
    return {14 * b, pp, {c, c + 4, c + 8, c + 12}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    const uint8_t* blk = p + L.b_off;
    r.d = ld16_al2(blk);
    const uint2 lh = ld8_unal(blk + 2 + 4 * L.pp);
    r.L = lh.x;
    r.H = L.pp ? lh.y : ld4_unal(blk + 10);
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) {
    const uint8_t eb = static_cast<uint8_t>((r.d >> (8 * L.pp)) & 0xffu);
    s.sc = __fmul_rn(quant::nvfp::e4m3_to_f32(eb), quant::nvfp::kNvfp3InvScale);
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane& L, int g, float (&w)[4]) {
    const uint32_t q4 = quant::nvfp::nvfp3_unpack_i8x4(r.L, r.H, L.pp, g);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      w[k] = __fmul_rn(s.sc, static_cast<float>(static_cast<int8_t>((q4 >> (8 * k)) & 0xffu)));
    }
  }
};

template <> struct Dec<T_F16> {
  static constexpr int E = 8, SC = 256, STEP_BYTES = 512, G = 2;
  struct Lane { int off; int col[G]; };
  struct Raw { uint4 v; };
  struct Sc {};
  static __device__ __forceinline__ Lane lane_init(int lane) { return {16 * lane, {8 * lane, 8 * lane + 4}}; }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) { r.v = wld(reinterpret_cast<const uint4*>(p + L.off)); }
  static __device__ __forceinline__ void scales(const Raw&, const Lane&, Sc&) {}
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc&, const Lane&, int g, float (&w)[4]) {
    const uint32_t a = g ? r.v.z : r.v.x, b = g ? r.v.w : r.v.y;
    w[0] = f16f(a & 0xffffu), w[1] = f16f(a >> 16);
    w[2] = f16f(b & 0xffffu), w[3] = f16f(b >> 16);
  }
};

// expert / grid weight words read evict-first through the read-only path (ld.global.cs.nc, SASS LDG.E.EF)
__device__ __forceinline__ uint32_t ewld32(const uint32_t* p) {
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ewld64(const uint2* p) {
  uint2 v;
  asm("ld.global.cs.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
// 4 bytes at p + off (off even, the same in every step), two aligned words + funnel shift
struct Off { int al; uint32_t sh; };
__device__ __forceinline__ Off off_of(int o) { return {o & ~3, static_cast<uint32_t>(o & 3) * 8}; }
__device__ __forceinline__ uint32_t ld4_at(const uint8_t* p, const Off& o) {
  const uint32_t* q = reinterpret_cast<const uint32_t*>(p + o.al);
  const uint32_t lo = ewld32(q);
  const uint32_t hi = (o.sh != 0u) ? ewld32(q + 1) : 0u;
  return __funnelshift_r(lo, hi, o.sh);
}
__device__ __forceinline__ uint32_t ld2_at(const uint8_t* p, const Off& o) {  // 16-bit value at an even offset
  return (ewld32(reinterpret_cast<const uint32_t*>(p + o.al)) >> o.sh) & 0xffffu;
}
__device__ __forceinline__ uint32_t ld1_at(const uint8_t* p, const Off& o) {  // 8-bit value at any byte offset
  return static_cast<uint32_t>(__ldg(p + o.al + (o.sh >> 3)));
}
__device__ __forceinline__ float sgn_if(float v, uint32_t signs, int j) { return (signs >> j) & 1u ? -v : v; }
// ggml ksigns_iq2xs[k] = k | (parity(k) << 7) (checked against the table for all 128 entries): no lookup
__device__ __forceinline__ uint32_t ksign(uint32_t k) { return k | ((__popc(k) & 1u) << 7); }
// grid lookups: the device tables (L1-cached global) or a lane-replicated shared copy (expert_gate_up3)
struct GridGlobal {
  __device__ __forceinline__ uint64_t g2xxs(uint32_t i) const { return d_iq2xxs_grid[i]; }
  __device__ __forceinline__ uint64_t g2xs(uint32_t i) const { return d_iq2xs_grid[i]; }
  __device__ __forceinline__ uint32_t g3xxs(uint32_t i) const { return d_iq3xxs_grid[i]; }
  __device__ __forceinline__ uint32_t g3s(uint32_t i) const { return d_iq3s_grid[i]; }
  __device__ __forceinline__ uint64_t g2s(uint32_t i) const { return d_iq2s_grid[i]; }
};
template <int COPIES, class E>
struct GridShared {
  const E* tab;
  int copy;  // lane % COPIES
  __device__ __forceinline__ E at(uint32_t i) const { return tab[i * COPIES + copy]; }
  __device__ __forceinline__ uint32_t g3xxs(uint32_t i) const { return static_cast<uint32_t>(at(i)); }
  __device__ __forceinline__ uint32_t g3s(uint32_t i) const { return static_cast<uint32_t>(at(i)); }
  __device__ __forceinline__ uint64_t g2s(uint32_t i) const { return static_cast<uint64_t>(at(i)); }
};

struct GLane {
  int ib, hl;
  int col[4];
};
__device__ __forceinline__ GLane glane(int lane) {
  GLane L;
  const int a = lane & 15;
  L.ib = a >> 1, L.hl = a & 1;
  const int c = 256 * (lane >> 4) + 32 * L.ib + 16 * L.hl;
  for (int g = 0; g < 4; ++g) L.col[g] = c + 4 * g;
  return L;
}

// IQ2_XXS: 66-byte super-blocks (fp16 d, 8 x (u32 qs, u32 aux)).
template <> struct Dec<T_IQ2_XXS> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 132, G = 4;
  struct Lane : GLane { Off d, qs, aux; };
  struct Raw { uint32_t d, qs, aux; };
  struct Sc { float db; uint32_t s0, s1; uint2 g0, g1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 66 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 8 * L.ib), L.aux = off_of(sb + 6 + 8 * L.ib);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.aux = ld4_at(p, L.aux);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    s.db = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(r.aux >> 28)), 0.25f);
    const int l0 = 2 * L.hl;
    const uint64_t a = lk.g2xxs((r.qs >> (8 * l0)) & 0xffu), b = lk.g2xxs((r.qs >> (8 * (l0 + 1))) & 0xffu);
    s.g0 = make_uint2(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32));
    s.g1 = make_uint2(static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
    s.s0 = ksign((r.aux >> (14 * L.hl)) & 127);
    s.s1 = ksign((r.aux >> (14 * L.hl + 7)) & 127);
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint2 gr = g < 2 ? s.g0 : s.g1;
    const uint32_t word = (g & 1) ? gr.y : gr.x, signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.db, u8f(word, k)), signs, j0 + k);
  }
};

// IQ2_XS: 74-byte super-blocks (fp16 d, qs[64] = 32 x u16, scales[8]).
template <> struct Dec<T_IQ2_XS> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 148, G = 4;
  struct Lane : GLane { Off d, qs, sc; };
  struct Raw { uint32_t d, qs, sc; };
  struct Sc { float db; uint32_t s0, s1; uint2 g0, g1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 74 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 8 * L.ib + 4 * L.hl), L.sc = off_of(sb + 66 + L.ib);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.sc = ld1_at(p, L.sc);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    const uint32_t nib = (r.sc >> (4 * L.hl)) & 0xfu;
    s.db = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(nib)), 0.25f);
    const uint32_t q0 = r.qs & 0xffffu, q1 = r.qs >> 16;
    const uint64_t a = lk.g2xs(q0 & 511u), b = lk.g2xs(q1 & 511u);
    s.g0 = make_uint2(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32));
    s.g1 = make_uint2(static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
    s.s0 = ksign(q0 >> 9);
    s.s1 = ksign(q1 >> 9);
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint2 gr = g < 2 ? s.g0 : s.g1;
    const uint32_t word = (g & 1) ? gr.y : gr.x, signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.db, u8f(word, k)), signs, j0 + k);
  }
};

// IQ3_XXS: 98-byte super-blocks (fp16 d, qs[64] grid indices, 8 x u32 scale + signs).
template <> struct Dec<T_IQ3_XXS> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 196, G = 4;
  struct Lane : GLane { Off d, qs, aux; };
  struct Raw { uint32_t d, qs, aux; };
  struct Sc { float db; uint32_t s0, s1; uint32_t g[4]; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 98 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 8 * L.ib + 4 * L.hl), L.aux = off_of(sb + 66 + 4 * L.ib);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.aux = ld4_at(p, L.aux);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    s.db = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(r.aux >> 28)), 0.5f);
    s.s0 = ksign((r.aux >> (14 * L.hl)) & 127);      // l = 2 hl
    s.s1 = ksign((r.aux >> (14 * L.hl + 7)) & 127);  // l = 2 hl + 1
#pragma unroll
    for (int k = 0; k < 4; ++k) s.g[k] = lk.g3xxs((r.qs >> (8 * k)) & 0xffu);  // codes 2 l, 2 l + 1 of both l
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint32_t gr = s.g[g], signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.db, u8f(gr, k)), signs, j0 + k);
  }
};

// IQ2_S: 82-byte super-blocks (fp16 d, qs[32] grid low bits, signs[32], qh[8], scales[8]).
template <> struct Dec<T_IQ2_S> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 164, G = 4;
  struct Lane : GLane { Off d, qs, sg, qh, sc; };
  struct Raw { uint32_t d, qs, sg, qh, sc; };
  struct Sc { float dl; uint32_t s0, s1; uint2 g0, g1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 82 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 4 * L.ib + 2 * L.hl), L.sg = off_of(sb + 34 + 4 * L.ib + 2 * L.hl);
    L.qh = off_of(sb + 66 + L.ib), L.sc = off_of(sb + 74 + L.ib);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.sg = ld4_at(p, L.sg), r.qh = ld1_at(p, L.qh), r.sc = ld1_at(p, L.sc);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    const uint32_t nib = (r.sc >> (4 * L.hl)) & 0xfu;
    s.dl = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(nib)), 0.25f);
    const uint32_t qh = r.qh & 0xffu;
    const int l0 = 2 * L.hl;
    const uint32_t i0 = (r.qs & 0xffu) | ((qh << (8 - 2 * l0)) & 0x300u);
    const uint32_t i1 = ((r.qs >> 8) & 0xffu) | ((qh << (8 - 2 * (l0 + 1))) & 0x300u);
    const uint64_t a = lk.g2s(i0), b = lk.g2s(i1);
    s.g0 = make_uint2(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32));
    s.g1 = make_uint2(static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
    s.s0 = r.sg & 0xffu, s.s1 = (r.sg >> 8) & 0xffu;
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint2 gr = g < 2 ? s.g0 : s.g1;
    const uint32_t word = (g & 1) ? gr.y : gr.x, signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.dl, u8f(word, k)), signs, j0 + k);
  }
};

// IQ3_S: 110-byte super-blocks (fp16 d, qs[64], qh[8], signs[32], scales[4]).
template <> struct Dec<T_IQ3_S> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 220, G = 4;
  struct Lane : GLane { Off d, qs, qh, sg, sc; };
  struct Raw { uint32_t d, qs, qh, sg, sc; };
  struct Sc { float db; uint32_t s0, s1; uint32_t g[4]; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 110 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 8 * L.ib + 4 * L.hl), L.qh = off_of(sb + 66 + L.ib);
    L.sg = off_of(sb + 74 + 4 * L.ib + 2 * L.hl), L.sc = off_of(sb + 106 + L.ib / 2);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.qh = ld1_at(p, L.qh), r.sg = ld4_at(p, L.sg), r.sc = ld1_at(p, L.sc);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    const uint32_t nib = (r.sc >> (4 * (L.ib & 1))) & 0xfu;
    s.db = __fmul_rn(d, static_cast<float>(1 + 2 * static_cast<int>(nib)));
    const uint32_t qh = r.qh & 0xffu;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int l = 2 * L.hl + m;
      const uint32_t c1 = (r.qs >> (16 * m)) & 0xffu, c2 = (r.qs >> (16 * m + 8)) & 0xffu;
      s.g[2 * m] = lk.g3s(c1 | ((qh << (8 - 2 * l)) & 256u));
      s.g[2 * m + 1] = lk.g3s(c2 | ((qh << (7 - 2 * l)) & 256u));
    }
    s.s0 = r.sg & 0xffu, s.s1 = (r.sg >> 8) & 0xffu;
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint32_t gr = s.g[g], signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.db, u8f(gr, k)), signs, j0 + k);
  }
};

template <int F> struct WideOk { static constexpr bool value = false; };
#define VX_DENSE_WIDE(F) template <> struct WideOk<F> { static constexpr bool value = true; };
VX_DENSE_WIDE(T_BF16) VX_DENSE_WIDE(T_F16) VX_DENSE_WIDE(T_F32) VX_DENSE_WIDE(T_Q8_0) VX_DENSE_WIDE(T_Q8S) VX_DENSE_WIDE(T_Q4_K) VX_DENSE_WIDE(T_Q5_K) VX_DENSE_WIDE(T_Q6_K)
VX_DENSE_WIDE(T_IQ4_XS) VX_DENSE_WIDE(T_IQ3_XXS) VX_DENSE_WIDE(T_IQ3_S) VX_DENSE_WIDE(T_MXFP4) VX_DENSE_WIDE(T_NVFP4) VX_DENSE_WIDE(T_NVFP3)
#undef VX_DENSE_WIDE

// Output stage of a GEMV row value v (window row t, row lo of segment s). EpStore is the plain y = epi(v); the others
// fold the next elementwise step of the layer into the GEMV (one launch fewer, the same arithmetic as the S1 kernel
// they replace, per row - batch invariant).
struct EpStore {
  __device__ __forceinline__ void store(const GemvArgs& a, int s, int lo, int t, float v) const {
    a.seg[s].y[static_cast<int64_t>(t) * a.seg[s].ldy + lo] = epilogue(a.seg[s].epi, v);
  }
};
// The output stages run on a few lanes at the end of a warp's work: their loads are issued together (compile-time
// trip counts), not one dependent round trip per iteration. HC = 4 streams (the S1 kernels assume the same).
inline constexpr int kEpHC = 4, kEpMaxUsed = 16;
// attention / GDN output projection: hyper_s += y * inj_s (S1 inject_kernel); y itself is not stored
struct EpInject {
  float* hyper;
  const float* inj;
  int H, HCH, HC;
  __device__ __forceinline__ void store(const GemvArgs& a, int s, int lo, int t, float v) const {
    const float y = epilogue(a.seg[s].epi, v);
    float* hp = hyper + static_cast<int64_t>(t) * HCH + lo;
    float hv[kEpHC], iv[kEpHC];
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) hv[k] = hp[k * H], iv[k] = inj[t * kEpHC + k];
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) hp[k * H] = hv[k] + y * iv[k];
  }
};
// R=1 fused inject + next-HC hyp4s & ss4 pre-reduction (eliminates HcFfn hc_ss4_hyp4s launch).
struct EpInjectSs4 {
  float* hyper;
  const float* inj;
  const float* next_nw;
  float* next_hyp4s;
  float* ss4_out;
  int H, HCH, HC;
  __device__ __forceinline__ void store(const GemvArgs& a, int s, int lo, int t, float v) const {
    const float y = epilogue(a.seg[s].epi, v);
    const int c_blk = lo >> 8;
    const int n_cblks = H >> 8;
    float* hp = hyper + static_cast<int64_t>(t) * HCH + lo;
    float* h4p = next_hyp4s + static_cast<int64_t>(t) * HCH + lo;
    float hv[kEpHC], iv[kEpHC], nw[kEpHC];
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) {
      hv[k] = hp[k * H];
      iv[k] = inj[t * kEpHC + k];
      nw[k] = __ldg(next_nw + static_cast<size_t>(k) * H + lo);
    }
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) {
      const float h = hv[k] + y * iv[k];
      hp[k * H] = h;
      h4p[k * H] = h * nw[k];
      atomicAdd(ss4_out + (t * kEpHC + k) * n_cblks + c_blk, h * h);
    }
  }
};
// shared-expert down projection: y = sum_k w_k d_k (rank order) + sg * shared; hyper_s += y * inj_s (S1 moe_combine)
struct EpCombine {
  float* hyper;
  const float *inj, *dbuf, *wts, *sg;
  int H, HCH, HC, n_used;
  __device__ __forceinline__ void store(const GemvArgs& a, int s, int lo, int t, float v) const {
    const float shared = epilogue(a.seg[s].epi, v);
    float wv[kEpMaxUsed], dv[kEpMaxUsed];
#pragma unroll
    for (int k = 0; k < kEpMaxUsed; ++k)
      if (k < n_used) wv[k] = wts[t * n_used + k], dv[k] = dbuf[(static_cast<int64_t>(t) * n_used + k) * H + lo];
    float* hp = hyper + static_cast<int64_t>(t) * HCH + lo;
    float hv[kEpHC], iv[kEpHC];
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) hv[k] = hp[k * H], iv[k] = inj[t * kEpHC + k];
    float y = 0.f;
#pragma unroll
    for (int k = 0; k < kEpMaxUsed; ++k)
      if (k < n_used) y += wv[k] * dv[k];
    y += sg[t] * shared;
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) hp[k * H] = hv[k] + y * iv[k];
  }
};

// segment of output row o (rows concatenated in segment order)
__device__ __forceinline__ void seg_of(const GemvArgs& a, int o, int& s, int& lo) {
  s = 0;
  while (s + 1 < a.nseg && o >= a.seg[s].rows) o -= a.seg[s++].rows;
  lo = o;
}

// ---------------------------------------------------------------------------------------------------------------
// The wide kernel. 256 threads = 8 warps = (8 / KS) row groups x KS step splits. Rows of a block: (8 / KS) x RW.
// Branch-free inner loop: rows past the matrix are clamped to its last row and window rows past n_rows read row 0's
// input (their results are not stored), so every lane runs the same straight-line step.
// Q6_K's wide instances at T <= 2 compile to 127-163 registers (2 blocks / 16 warps per SM): the z GEMV 2560 -> 6144 R1
// ran latency-bound at 50 % DRAM bandwidth. A register cap of MINB blocks per SM: same code,
// arithmetic and order (same bits), only the register allocation changes.
#ifndef VX_Q6_MINB_RW2
#define VX_Q6_MINB_RW2 3
#endif
#ifndef VX_Q6_MINB_RW1
#define VX_Q6_MINB_RW1 4
#endif
template <int F, int T, int RW> struct WideMinB { static constexpr int value = 1; };
template <int T, int RW> struct WideMinB<T_Q6_K, T, RW> {
  static constexpr int value = T <= 2 ? (RW == 2 ? VX_Q6_MINB_RW2 : VX_Q6_MINB_RW1) : 1;
};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && (__CUDA_ARCH__ < 700)
__device__ __forceinline__ void quant8_3limb_sm61(const float4& v0, const float4& v1, int32_t (&q0)[2], int32_t (&q1)[2],
                                                  int32_t (&q2)[2], float& d0, float& d1, float& d2, float& xsum) {
  const float xf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  float mx = 0.f;
  xsum = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    mx = fmaxf(mx, fabsf(xf[k]));
    xsum += xf[k];
  }
  const bool nz = mx >= 1e-30f;
  d0 = nz ? (mx * (1.f / 127.f)) : 0.f;
  const float inv0 = nz ? (127.f / mx) : 0.f;
  d1 = d0 * (1.f / 254.f);
  const float inv1 = (nz && d0 >= 1e-30f) ? (254.f / d0) : 0.f;
  d2 = d1 * (1.f / 254.f);
  const float inv2 = (nz && d1 >= 1e-30f) ? (254.f / d1) : 0.f;
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    uint32_t pk0 = 0u, pk1 = 0u, pk2 = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float x = xf[4 * w + b];
      const int c0 = max(-127, min(127, __float2int_rn(x * inv0)));
      const float r1 = fmaf(-static_cast<float>(c0), d0, x);
      const int c1 = max(-127, min(127, __float2int_rn(r1 * inv1)));
      const float r2 = fmaf(-static_cast<float>(c1), d1, r1);
      const int c2 = max(-127, min(127, __float2int_rn(r2 * inv2)));
      pk0 |= (static_cast<uint32_t>(c0) & 0xffu) << (8 * b);
      pk1 |= (static_cast<uint32_t>(c1) & 0xffu) << (8 * b);
      pk2 |= (static_cast<uint32_t>(c2) & 0xffu) << (8 * b);
    }
    q0[w] = static_cast<int32_t>(pk0);
    q1[w] = static_cast<int32_t>(pk1);
    q2[w] = static_cast<int32_t>(pk2);
  }
}
#endif

template <int F, int T, int RW, int KS, class EP = EpStore>
__global__ void __launch_bounds__(256, WideMinB<F, T, RW>::value)
    gemv2_wide_kernel(const GemvArgs a, const EP ep, [[maybe_unused]] const int sm61_dp4a = 1) {
  using D = Dec<F>;
  constexpr int RG = 8 / KS;
  __shared__ float part[KS > 1 ? RG * KS * RW * T : 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int ks = warp % KS, rg = warp / KS;
  const int n = active_rows(a.hdr, a.rows, T);
  const typename D::Lane L = D::lane_init(lane);
  const float* xr[T];
#pragma unroll
  for (int t = 0; t < T; ++t) xr[t] = a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx;
  const int nblk = (a.total_rows + RG * RW - 1) / (RG * RW);
  const int nsteps = a.ncols / D::SC;
  // row groups are taken grid-stride (a launch may have fewer blocks than row groups); which block computes a row
  // does not change the row's summation order
  for (int bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = (bg * RG + rg) * RW;
    const uint8_t* wrow[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      int s, lo;
      seg_of(a, min(o0 + i, a.total_rows - 1), s, lo);
      wrow[i] = a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes;
    }
    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    if constexpr (F == T_Q8S) {
      // Zero-spill aligned LDG.E.64 (uint2) + factored-scale FP32 FMA (892 GB/s = 99.2% V100 peak).
      for (int st = ks; st < nsteps; st += KS) {
        typename D::Raw raw[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) D::load(wrow[i] + st * D::STEP_BYTES, L, raw[i]);
        const int col = st * D::SC + L.col[0];
        float4 x0[T], x1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
          x0[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + col));
          x1[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + col + 4));
        }
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          typename D::Sc sc;
          D::scales(raw[i], L, sc);
          const uint32_t v0 = raw[i].q.x ^ 0x80808080u;
          const uint32_t v1 = raw[i].q.y ^ 0x80808080u;
          const float w0 = u8f_minus<128>(v0, 0), w1 = u8f_minus<128>(v0, 1);
          const float w2 = u8f_minus<128>(v0, 2), w3 = u8f_minus<128>(v0, 3);
          const float w4 = u8f_minus<128>(v1, 0), w5 = u8f_minus<128>(v1, 1);
          const float w6 = u8f_minus<128>(v1, 2), w7 = u8f_minus<128>(v1, 3);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            float dot = 0.f;
            dot = fmaf(w0, x0[t].x, dot);
            dot = fmaf(w1, x0[t].y, dot);
            dot = fmaf(w2, x0[t].z, dot);
            dot = fmaf(w3, x0[t].w, dot);
            dot = fmaf(w4, x1[t].x, dot);
            dot = fmaf(w5, x1[t].y, dot);
            dot = fmaf(w6, x1[t].z, dot);
            dot = fmaf(w7, x1[t].w, dot);
            acc[i][t] = fmaf(sc.d, dot, acc[i][t]);
          }
        }
      }
    } else {
    for (int st = ks; st < nsteps; st += KS) {
      typename D::Raw raw[RW];
#pragma unroll
      for (int i = 0; i < RW; ++i) D::load(wrow[i] + st * D::STEP_BYTES, L, raw[i]);
      typename D::Sc sc[RW];
#pragma unroll
      for (int i = 0; i < RW; ++i) D::scales(raw[i], L, sc[i]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && (__CUDA_ARCH__ < 700)
      if constexpr (F == T_Q8_0 || F == T_Q4_K || F == T_Q6_K) {
        if (sm61_dp4a != 0) {
          constexpr int NSUB = D::G / 2;
#pragma unroll
          for (int sub = 0; sub < NSUB; ++sub) {
            int32_t xq0[T][2], xq1[T][2], xq2[T][2];
            float xd0[T], xd1[T], xd2[T], xsum8[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
              const float4 xv0 = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[2 * sub]));
              const float4 xv1 = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[2 * sub + 1]));
              quant8_3limb_sm61(xv0, xv1, xq0[t], xq1[t], xq2[t], xd0[t], xd1[t], xd2[t], xsum8[t]);
            }
#pragma unroll
            for (int i = 0; i < RW; ++i) {
              int32_t wq0 = 0, wq1 = 0;
              float wsc = 0.f, wmn = 0.f;
              if constexpr (F == T_Q8_0) {
                wq0 = static_cast<int32_t>(raw[i].q.x);
                wq1 = static_cast<int32_t>(raw[i].q.y);
                wsc = sc[i].d;
              } else if constexpr (F == T_Q4_K) {
                wq0 = static_cast<int32_t>(sub ? ((raw[i].q.x >> 4) & 0x0f0f0f0fu) : (raw[i].q.x & 0x0f0f0f0fu));
                wq1 = static_cast<int32_t>(sub ? ((raw[i].q.y >> 4) & 0x0f0f0f0fu) : (raw[i].q.y & 0x0f0f0f0fu));
                wsc = sub ? sc[i].d1 : sc[i].d0;
                wmn = sub ? sc[i].m1 : sc[i].m0;
              } else if constexpr (F == T_Q6_K) {
                const int lsh = sub ? 4 : 0, hsh = L.hs + (sub ? 4 : 0);
                const uint32_t u0 = ((raw[i].ql.x >> lsh) & 0x0f0f0f0fu) | (((raw[i].qh.x >> hsh) & 0x03030303u) << 4);
                const uint32_t u1 = ((raw[i].ql.y >> lsh) & 0x0f0f0f0fu) | (((raw[i].qh.y >> hsh) & 0x03030303u) << 4);
                wq0 = static_cast<int32_t>((u0 + 0x60606060u) ^ 0x80808080u);
                wq1 = static_cast<int32_t>((u1 + 0x60606060u) ^ 0x80808080u);
                wsc = sub ? sc[i].s1 : sc[i].s0;
              }
#pragma unroll
              for (int t = 0; t < T; ++t) {
                const int s0 = __dp4a(wq1, xq0[t][1], __dp4a(wq0, xq0[t][0], 0));
                const int s1 = __dp4a(wq1, xq1[t][1], __dp4a(wq0, xq1[t][0], 0));
                const int s2 = __dp4a(wq1, xq2[t][1], __dp4a(wq0, xq2[t][0], 0));
                const float dot = fmaf(static_cast<float>(s0), xd0[t], fmaf(static_cast<float>(s1), xd1[t], static_cast<float>(s2) * xd2[t]));
                acc[i][t] = fmaf(wsc, dot, acc[i][t]);
                if constexpr (F == T_Q4_K) acc[i][t] = fmaf(-wmn, xsum8[t], acc[i][t]);
              }
            }
          }
          continue;
        }
      }
#endif
#pragma unroll
      for (int g = 0; g < D::G; ++g) {
        float4 xv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) xv[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[g]));
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          float w[4];
          D::dec4(raw[i], sc[i], L, g, w);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            float v = acc[i][t];
            v = fmaf(w[0], xv[t].x, v);
            v = fmaf(w[1], xv[t].y, v);
            v = fmaf(w[2], xv[t].z, v);
            v = fmaf(w[3], xv[t].w, v);
            acc[i][t] = v;
          }
        }
      }
    }
    }  // else (F != T_Q8S)
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = group_sum<32>(acc[i][t]);
    if constexpr (KS == 1) {
      // lane i * T + t stores (row i, window row t): the butterfly left every sum in every lane, and the output stages
      // (inject / combine) then run on RW x T lanes in parallel
      if (lane < RW * T) {
        const int i = lane / T, t = lane % T;
        float v = 0.f;
#pragma unroll
        for (int ii = 0; ii < RW; ++ii)
#pragma unroll
          for (int tt = 0; tt < T; ++tt)
            if (ii * T + tt == lane) v = acc[ii][tt];
        if (o0 + i < a.total_rows && t < n) {
          int s, lo;
          seg_of(a, o0 + i, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
    } else {
      if (lane == 0)
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
          for (int t = 0; t < T; ++t) part[((rg * KS + ks) * RW + i) * T + t] = acc[i][t];
      __syncthreads();
      if (ks == 0 && lane < RW * T) {
        const int i = lane / T, t = lane % T;
        const int o = o0 + i;
        if (o < a.total_rows && t < n) {
          float v = part[((rg * KS + 0) * RW + i) * T + t];
          for (int k = 1; k < KS; ++k) v += part[((rg * KS + k) * RW + i) * T + t];
          int s, lo;
          seg_of(a, o, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
      __syncthreads();  // part[] is reused by the next row group
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// The narrow kernel (short rows): LPR lanes per row, 32 / LPR rows per warp, 8 warps per block. A unit is 8 columns
// (F16 / BF16 / F32) or one 32-column group (all quantized formats); lane li takes units li, li + LPR, ...
__device__ __forceinline__ uint32_t q5_hb4(uint32_t s) {
  return (((s & 0xfu) * 0x00204081u) & 0x01010101u) << 4;
}
template <int F> struct Unit {
  static_assert(Fmt<F>::BE == 256, "primary Unit<F> covers 256-element superblock formats");
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<F>(row + (u >> 3) * Fmt<F>::BB, u & 7, w);
  }
};
template <> struct Unit<T_F16> {
  static constexpr int UC = 8;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
      const uint4 v = wld(reinterpret_cast<const uint4*>(row) + u);
      const uint32_t q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) w[2 * k] = f16f(q[k] & 0xffffu), w[2 * k + 1] = f16f(q[k] >> 16);
    } else {
      const uint8_t* b = row + 16 * u;
      const uint2 q0 = ld8_unal(b), q1 = ld8_unal(b + 8);
      const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
      for (int k = 0; k < 4; ++k) w[2 * k] = f16f(q[k] & 0xffffu), w[2 * k + 1] = f16f(q[k] >> 16);
    }
  }
};
template <> struct Unit<T_BF16> {
  static constexpr int UC = 8;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
      const uint4 v = wld(reinterpret_cast<const uint4*>(row) + u);
      const uint32_t q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) w[2 * k] = __uint_as_float(q[k] << 16), w[2 * k + 1] = __uint_as_float(q[k] & 0xffff0000u);
    } else {
      const uint8_t* b = row + 16 * u;
      const uint2 q0 = ld8_unal(b), q1 = ld8_unal(b + 8);
      const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
      for (int k = 0; k < 4; ++k) w[2 * k] = __uint_as_float(q[k] << 16), w[2 * k + 1] = __uint_as_float(q[k] & 0xffff0000u);
    }
  }
};
template <> struct Unit<T_F32> {
  static constexpr int UC = 8;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
      const float4* p = reinterpret_cast<const float4*>(row) + 2 * u;
      const float4 a = wld(p), b = wld(p + 1);
      w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w, w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
    } else {
      const uint8_t* b = row + 32 * u;
#pragma unroll
      for (int k = 0; k < 8; ++k) w[k] = __uint_as_float(ld4_unal(b + 4 * k));
    }
  }
};
template <> struct Unit<T_Q4_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 18 * u;
    const float d = f16f(ld16_al2(b));
    const uint2 q0 = ld8_unal(b + 2), q1 = ld8_unal(b + 10);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t lo = q[k] & 0x0f0f0f0fu, hi = (q[k] >> 4) & 0x0f0f0f0fu;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fmul_rn(d, u8f_minus<8>(lo, j));
        w[16 + 4 * k + j] = __fmul_rn(d, u8f_minus<8>(hi, j));
      }
    }
  }
};
template <> struct Unit<T_Q4_1> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 20 * u;
    const uint32_t dm = ld4_unal(b);
    const float d = f16f(dm & 0xffffu), m = f16f(dm >> 16);
    const uint2 q0 = ld8_unal(b + 4), q1 = ld8_unal(b + 12);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t lo = q[k] & 0x0f0f0f0fu, hi = (q[k] >> 4) & 0x0f0f0f0fu;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fadd_rn(__fmul_rn(d, u8f(lo, j)), m);
        w[16 + 4 * k + j] = __fadd_rn(__fmul_rn(d, u8f(hi, j)), m);
      }
    }
  }
};
template <> struct Unit<T_Q5_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 22 * u;
    const float d = f16f(ld16_al2(b));
    const uint32_t qh = ld4_unal(b + 2);
    const uint2 q0 = ld8_unal(b + 6), q1 = ld8_unal(b + 14);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t lo = (q[k] & 0x0f0f0f0fu) | q5_hb4(qh >> (4 * k));
      const uint32_t hi = ((q[k] >> 4) & 0x0f0f0f0fu) | q5_hb4(qh >> (16 + 4 * k));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fmul_rn(d, u8f_minus<16>(lo, j));
        w[16 + 4 * k + j] = __fmul_rn(d, u8f_minus<16>(hi, j));
      }
    }
  }
};
template <> struct Unit<T_Q5_1> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 24 * u;
    const uint32_t dm = ld4_unal(b), qh = ld4_unal(b + 4);
    const float d = f16f(dm & 0xffffu), m = f16f(dm >> 16);
    const uint2 q0 = ld8_unal(b + 8), q1 = ld8_unal(b + 16);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t lo = (q[k] & 0x0f0f0f0fu) | q5_hb4(qh >> (4 * k));
      const uint32_t hi = ((q[k] >> 4) & 0x0f0f0f0fu) | q5_hb4(qh >> (16 + 4 * k));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fadd_rn(__fmul_rn(d, u8f(lo, j)), m);
        w[16 + 4 * k + j] = __fadd_rn(__fmul_rn(d, u8f(hi, j)), m);
      }
    }
  }
};
template <> struct Unit<T_Q8_1> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 36 * u;
    const float d = f16f(ld16_al2(b));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint2 q = ld8_unal(b + 4 + 8 * k);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[8 * k + j] = __fmul_rn(byte_i8f(q.x, j), d);
        w[8 * k + 4 + j] = __fmul_rn(byte_i8f(q.y, j), d);
      }
    }
  }
};
template <> struct Unit<T_GGML_NVFP4> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 36 * (u >> 1);
    const int half = u & 1;
    const uint32_t sw = ld16_al2(b + 2 * half);
    const float sc[2] = {quant::nvfp::ue4m3_to_f32_half(static_cast<uint8_t>(sw & 0xffu)),
                         quant::nvfp::ue4m3_to_f32_half(static_cast<uint8_t>(sw >> 8))};
    const Iq4Table t = nvfp4_table();
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint2 q2 = ld8_unal(b + 4 + 16 * half + 8 * sub);
      const uint32_t qw[2] = {q2.x, q2.y};
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint32_t a = iq4_look4(t, qw[k]), c = iq4_look4(t, qw[k] >> 16);
        const uint32_t lo = __byte_perm(a, c, 0x6420u), hi = __byte_perm(a, c, 0x7531u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          w[16 * sub + 4 * k + j] = __fmul_rn(sc[sub], u8f_minus<128>(lo, j));
          w[16 * sub + 8 + 4 * k + j] = __fmul_rn(sc[sub], u8f_minus<128>(hi, j));
        }
      }
    }
  }
};
template <> struct Unit<T_Q1_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 18 * (u >> 2);
    const uint32_t du = __float_as_uint(f16f(ld16_al2(b)));
    const uint32_t nb = ~ld4_unal(b + 2 + 4 * (u & 3));
#pragma unroll
    for (int i = 0; i < 32; ++i) w[i] = __uint_as_float(du ^ (((nb >> i) & 1u) << 31));
  }
};
template <> struct Unit<T_IQ4_NL> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 18 * u;
    const float d = f16f(ld16_al2(b));
    const uint2 q0 = ld8_unal(b + 2), q1 = ld8_unal(b + 10);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
    const Iq4Table t = iq4_table();
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // bytes 4k..4k+3: low nibbles = columns 4k.., high = 16 + 4k..
      const uint32_t a = iq4_look4(t, q[k]), c = iq4_look4(t, q[k] >> 16);
      const uint32_t lo = __byte_perm(a, c, 0x6420u), hi = __byte_perm(a, c, 0x7531u);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fmul_rn(d, u8f_minus<128>(lo, j));
        w[16 + 4 * k + j] = __fmul_rn(d, u8f_minus<128>(hi, j));
      }
    }
  }
};
template <> struct Unit<T_Q8_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 34 * u;
    const float d = f16f(ld16_al2(b));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint2 q = ld8_unal(b + 2 + 8 * k);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[8 * k + j] = __fmul_rn(byte_i8f(q.x, j), d);
        w[8 * k + 4 + j] = __fmul_rn(byte_i8f(q.y, j), d);
      }
    }
  }
};
template <> struct Unit<T_MXFP4> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_MXFP4>(row + 17 * u, 0, w);
  }
};
template <> struct Unit<T_NVFP4> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_NVFP4>(row + 18 * u, 0, w);
  }
};
template <> struct Unit<T_NVFP3> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_NVFP3>(row + 14 * u, 0, w);
  }
};
template <> struct Unit<T_Q2_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q2_K>(row + 84 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_Q3_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q3_K>(row + 110 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_IQ2_S> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_IQ2_S>(row + 82 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_Q4_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q4_K>(row + 144 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_Q5_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q5_K>(row + 176 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_Q6_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q6_K>(row + 210 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_IQ4_XS> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_IQ4_XS>(row + 136 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_IQ3_XXS> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_IQ3_XXS>(row + 98 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_IQ3_S> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_IQ3_S>(row + 110 * (u >> 3), u & 7, w);
  }
};
// Q2_0 (format 42): 18-byte blocks of 64 (fp16 d, 16 code bytes; weight j = bits 2 (j % 4) of byte j / 4, value
// (c - 1) d). Narrow unit = half a block (32 weights): block u / 2, code bytes 8 (u % 2) .. + 8.
template <> struct Unit<T_Q2_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 18 * (u >> 1);
    const float d = f16f(ld16_al2(b));
    const uint2 q = ld8_unal(b + 2 + 8 * (u & 1));
    const uint32_t v[2] = {q.x, q.y};
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint32_t c = (v[h] >> (2 * m)) & 0x03030303u;  // byte k = code of weight 4 k + m of this word
#pragma unroll
        for (int k = 0; k < 4; ++k) w[16 * h + 4 * k + m] = __fmul_rn(u8f_minus<1>(c, k), d);
      }
  }
};

template <int F, int T, int LPR, class EP = EpStore>
__global__ void __launch_bounds__(256) gemv2_narrow_kernel(const GemvArgs a, const EP ep, [[maybe_unused]] const int sm61_dp4a = 1) {
  using U = Unit<F>;
  constexpr int RPW = 32 / LPR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR;
  const int og = (blockIdx.x * 8 + warp) * RPW + lane / LPR;
  const bool valid = og < a.total_rows;
  int s, o;
  seg_of(a, min(og, a.total_rows - 1), s, o);
  const int n = active_rows(a.hdr, a.rows, T);
  const float* xr[T];
#pragma unroll
  for (int t = 0; t < T; ++t) xr[t] = a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
  {
    const uint8_t* row = a.seg[s].w + static_cast<int64_t>(o) * a.seg[s].row_bytes;
    const int nu = a.ncols / U::UC;
    for (int u = li; u < nu; u += LPR) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && (__CUDA_ARCH__ < 700)
      if constexpr (F == T_Q4_0 || F == T_Q8_0) {
        if (sm61_dp4a != 0) {
          const uint8_t* b = row + (F == T_Q8_0 ? 34 : 18) * u;
          const float wd = f16f(ld16_al2(b));
          int32_t wq[8];
          if constexpr (F == T_Q8_0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const uint2 q = ld8_unal(b + 2 + 8 * k);
              wq[2 * k] = static_cast<int32_t>(q.x);
              wq[2 * k + 1] = static_cast<int32_t>(q.y);
            }
          } else {
            const uint2 q0 = ld8_unal(b + 2), q1 = ld8_unal(b + 10);
            const uint32_t qw[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              wq[k] = static_cast<int32_t>(((qw[k] & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
              wq[4 + k] = static_cast<int32_t>((((qw[k] >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
            }
          }
#pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
              const float4 xv0 = __ldg(reinterpret_cast<const float4*>(xr[t] + 32 * u) + 2 * sub);
              const float4 xv1 = __ldg(reinterpret_cast<const float4*>(xr[t] + 32 * u) + 2 * sub + 1);
              int32_t xq0[2], xq1[2], xq2[2];
              float xd0, xd1, xd2, xsum_unused;
              quant8_3limb_sm61(xv0, xv1, xq0, xq1, xq2, xd0, xd1, xd2, xsum_unused);
              const int s0 = __dp4a(wq[2 * sub + 1], xq0[1], __dp4a(wq[2 * sub], xq0[0], 0));
              const int s1 = __dp4a(wq[2 * sub + 1], xq1[1], __dp4a(wq[2 * sub], xq1[0], 0));
              const int s2 = __dp4a(wq[2 * sub + 1], xq2[1], __dp4a(wq[2 * sub], xq2[0], 0));
              const float dot = fmaf(static_cast<float>(s0), xd0, fmaf(static_cast<float>(s1), xd1, static_cast<float>(s2) * xd2));
              acc[t] = fmaf(wd, dot, acc[t]);
            }
          }
          continue;
        }
      }
#endif
      float w[U::UC];
      U::dec(row, u, w);
#pragma unroll
      for (int c4 = 0; c4 < U::UC / 4; ++c4) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(xr[t] + U::UC * u) + c4);
          float v = acc[t];
          v = fmaf(w[4 * c4], xv.x, v);
          v = fmaf(w[4 * c4 + 1], xv.y, v);
          v = fmaf(w[4 * c4 + 2], xv.z, v);
          v = fmaf(w[4 * c4 + 3], xv.w, v);
          acc[t] = v;
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float v = group_sum<LPR>(acc[t]);  // every lane of the group holds the sum: lane li stores rows t = li mod LPR
    if (valid && li == t % LPR && t < n) ep.store(a, s, o, t, v);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Launch shape. KS (step split) depends only on (format, K, M) - it fixes the summation order of the matrix; RW (rows
// per warp) may follow the bucket T. Choices are the dense-track defaults; the registry carries the measured cost.
// Shape sweep hook for standalone microbenchmarks only (0 = the defaults below). Not used by the engine.
inline int g_sweep_rw = 0, g_sweep_ks = 0, g_sweep_blocks = 0;
struct Shape {
  bool wide = true;
  int rw = 1, ks = 1, lpr = 8;
  int blocks = 0;
};
template <int F>
inline Shape gemv2_shape(int ncols, int total_rows, int T) {
  Shape s;
  if constexpr (WideOk<F>::value) {
    if (ncols % Dec<F>::SC == 0) {
      const int steps = ncols / Dec<F>::SC;
      s.rw = T >= 8 ? 2 : (T >= 4 ? 2 : (total_rows >= 4096 ? 2 : 1));
      // enough warps to fill 80 SMs x ~24 resident warps: split the steps when the matrix has few rows
      const long warps1 = total_rows;  // independent of R bucket so KS fixes the summation order
      s.ks = 1;
      while (s.ks < 8 && s.ks * 2 <= steps && warps1 * s.ks < 2048) s.ks *= 2;
      if (g_sweep_rw) s.rw = g_sweep_rw;
      if (g_sweep_ks) s.ks = g_sweep_ks;
      const int rows_per_block = (8 / s.ks) * s.rw;
      s.blocks = (total_rows + rows_per_block - 1) / rows_per_block;
      if (g_sweep_blocks) s.blocks = std::min(s.blocks, g_sweep_blocks);
      return s;
    }
  }
  s.wide = false;
  if constexpr (F == T_Q8S) {
    return s;
  } else {
  constexpr int uc = Unit<F>::UC;
  const int units = ncols / uc;
  s.lpr = 1;  // avoid SM under-fill when units is not power-of-2 (e.g. K=640 Q8_0: units=20 -> LPR=32, batch-invariant)
  for (int l : {32, 16, 8, 4, 2})
    if (units >= (l * 5) / 8 || (units % l == 0)) { s.lpr = l; break; }
  const int rows_per_block = 8 * (32 / s.lpr);
  s.blocks = (total_rows + rows_per_block - 1) / rows_per_block;
  return s;
  }
}

inline thread_local int g_gemv2_disable_sm61_dp4a = 0;
struct ScopedSm61Dp4aDisable {
  bool active = false;
  explicit ScopedSm61Dp4aDisable(bool disable) : active(disable) {
    if (active) ++g_gemv2_disable_sm61_dp4a;
  }
  ~ScopedSm61Dp4aDisable() {
    if (active) --g_gemv2_disable_sm61_dp4a;
  }
};

inline int gemv2_sm61_dp4a_flag() {
  if (g_gemv2_disable_sm61_dp4a > 0) return 0;
  static const int flag = [] {
    const char* s = std::getenv("VX_SM61_DP4A");
    return ((s && *s) ? std::atoi(s) : 1) != 0 ? 1 : 0;
  }();
  return flag;
}

template <int F, int T, class EP = EpStore>
inline void gemv2_launch_t(const GemvArgs& a, const Shape& s, cudaStream_t st, const EP& ep = EP{}) {
  const int dp4a = gemv2_sm61_dp4a_flag();
  if constexpr (WideOk<F>::value) {
    if (s.wide) {
#define VX_W(RW, KS) if (s.rw == RW && s.ks == KS) { gemv2_wide_kernel<F, T, RW, KS, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return; }
      VX_W(1, 1) VX_W(1, 2) VX_W(1, 4) VX_W(1, 8) VX_W(2, 1) VX_W(2, 2) VX_W(2, 4) VX_W(2, 8)
#undef VX_W
      return;
    }
  }
  if constexpr (F == T_F16 || F == T_BF16 || F == T_F32 || F == T_Q4_0 || F == T_Q4_1 || F == T_Q5_0 || F == T_Q5_1 ||
                F == T_Q8_0 || F == T_Q8_1 || F == T_IQ4_NL || F == T_Q2_0 || F == T_GGML_NVFP4 || F == T_Q1_0 ||
                F == T_MXFP4 || F == T_NVFP4 || F == T_NVFP3 || F == T_Q2_K || F == T_Q3_K || F == T_IQ2_S ||
                F == T_Q4_K || F == T_Q5_K || F == T_Q6_K || F == T_IQ4_XS || F == T_IQ3_XXS || F == T_IQ3_S) {
    if (a.ncols <= 0 || (a.ncols % Unit<F>::UC) != 0)
      ::vx::fail("gemv2: column width {} is not a multiple of unit {} for ggml type {}", a.ncols, Unit<F>::UC, F);
    if constexpr (F == T_Q2_K || F == T_Q3_K || F == T_IQ2_S || F == T_Q4_K || F == T_Q5_K || F == T_Q6_K ||
                  F == T_IQ4_XS || F == T_IQ3_XXS || F == T_IQ3_S) {
      if ((a.ncols % 256) != 0)
        ::vx::fail("gemv2: column width {} is not a multiple of 256 for ggml type {}", a.ncols, F);
    }
    switch (s.lpr) {
      case 32: gemv2_narrow_kernel<F, T, 32, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      case 16: gemv2_narrow_kernel<F, T, 16, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      case 8: gemv2_narrow_kernel<F, T, 8, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      case 4: gemv2_narrow_kernel<F, T, 4, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      case 2: gemv2_narrow_kernel<F, T, 2, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      default: gemv2_narrow_kernel<F, T, 1, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
    }
  } else {
    ::vx::fail("gemv2: unsupported narrow shape (ggml type {}, K {}, rows {})", F, a.ncols, a.total_rows);
  }
}

// true when (format, K) has a v2 kernel
inline bool gemv2_supported(int type, int ncols) {
  if (ncols <= 0) return false;
  switch (type) {
    case T_F16: case T_BF16: case T_F32: return ncols % 8 == 0;
    case T_Q8_0: return ncols % 32 == 0 && (ncols / 32 * 34) % 4 == 0;  // rows start 4-aligned (the wide loads)
    case T_Q8S: return ncols % 256 == 0;
    case T_Q2_0: return ncols % 64 == 0 && (ncols / 64 * 18) % 4 == 0;
    case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_1:
    case T_IQ4_NL: case T_MXFP4: return ncols % 32 == 0;
    case T_GGML_NVFP4: return ncols % 64 == 0;
    case T_Q1_0: return ncols % 128 == 0;
    case T_FITQ_T2: case T_FITQ_T2P5: case T_FITQ_T3: case T_FITQ_T3P5: case T_FITQ_T4: case T_FITQ_T5:
      return ncols % 128 == 0;
    case T_NVFP4: return ncols % 32 == 0 && (ncols % 512 != 0 || (ncols / 32 * 18) % 4 == 0);
    case T_NVFP3: return ncols % 32 == 0 && (ncols % 512 != 0 || (ncols / 32 * 14) % 4 == 0);
    case T_Q2_K: case T_Q3_K: case T_IQ2_S: return ncols % 256 == 0;
    case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ4_XS: case T_IQ3_XXS: case T_IQ3_S: return ncols % 512 == 0;
    default: return false;
  }
}

// Bucket 3: a 3-row window runs the T = 3 kernel for formats where T = 3 is faster than T = 4
// (Q4_K / Q5_K / IQ4_XS / IQ4_NL), else the bucket-4 kernel and shape (Q6_K
// 2560 x 10240, Q8_0, BF16, F32 are no faster at 3). A row's summation order depends on (format, K, KS) only, so every
// output is bit-identical to the bucket-4 run.
template <int F>
inline constexpr bool gemv2_t3_slower = F == T_Q6_K || F == T_Q8_0 || F == T_Q8S || F == T_BF16 || F == T_F16 || F == T_F32;
template <int F, class EP = EpStore>
inline void gemv2_launch_f(const GemvArgs& a, int T, cudaStream_t st, const EP& ep = EP{}) {
  const Shape s = gemv2_shape<F>(a.ncols, a.total_rows, T == 3 && gemv2_t3_slower<F> ? 4 : T);
  switch (T) {
    case 1: gemv2_launch_t<F, 1, EP>(a, s, st, ep); break;
    case 2: gemv2_launch_t<F, 2, EP>(a, s, st, ep); break;
    case 3:
      if constexpr (gemv2_t3_slower<F>) gemv2_launch_t<F, 4, EP>(a, s, st, ep);
      else gemv2_launch_t<F, 3, EP>(a, s, st, ep);
      break;
    case 4: gemv2_launch_t<F, 4, EP>(a, s, st, ep); break;
    default: gemv2_launch_t<F, 8, EP>(a, s, st, ep); break;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Patch 10d: Single-weight-read T = 16 wide GEMV kernel (RW = 1, 100% bit-identical FP32 summation order to T = 1..8).
// Reads each dense weight tile ONCE from HBM and accumulates all <= 16 rows in 16 FP32 registers (~50 regs/thread).
template <int F, int KS, class EP = EpStore>
__global__ void __launch_bounds__(256, 2)
    gemv2_wide_t16_kernel(const GemvArgs a, const EP ep) {
  using D = Dec<F>;
  constexpr int T = 16;
  constexpr int RG = 8 / KS;
  __shared__ float part[KS > 1 ? RG * KS * T : 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int ks = warp % KS, rg = warp / KS;
  const int n = active_rows(a.hdr, a.rows, T);
  const typename D::Lane L = D::lane_init(lane);
  const int nblk = (a.total_rows + RG - 1) / RG;
  const int nsteps = a.ncols / D::SC;
  for (int bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = bg * RG + rg;
    int s_w, lo_w;
    seg_of(a, min(o0, a.total_rows - 1), s_w, lo_w);
    const uint8_t* wrow = a.seg[s_w].w + static_cast<int64_t>(lo_w) * a.seg[s_w].row_bytes;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int st = ks; st < nsteps; st += KS) {
      typename D::Raw raw;
      D::load(wrow + st * D::STEP_BYTES, L, raw);
      typename D::Sc sc;
      D::scales(raw, L, sc);
#pragma unroll
      for (int g = 0; g < D::G; ++g) {
        float w[4];
        D::dec4(raw, sc, L, g, w);
        const int col4 = (st * D::SC + L.col[g]) >> 2;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx) + col4);
          float v = acc[t];
          v = fmaf(w[0], xv.x, v);
          v = fmaf(w[1], xv.y, v);
          v = fmaf(w[2], xv.z, v);
          v = fmaf(w[3], xv.w, v);
          acc[t] = v;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = group_sum<32>(acc[t]);
    if constexpr (KS == 1) {
      if (lane < T) {
        float v = 0.f;
#pragma unroll
        for (int tt = 0; tt < T; ++tt)
          if (tt == lane) v = acc[tt];
        if (o0 < a.total_rows && lane < n) ep.store(a, s_w, lo_w, lane, v);
      }
    } else {
      if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) part[(rg * KS + ks) * T + t] = acc[t];
      }
      __syncthreads();
      if (ks == 0 && lane < T) {
        if (o0 < a.total_rows && lane < n) {
          float v = part[(rg * KS + 0) * T + lane];
#pragma unroll
          for (int k = 1; k < KS; ++k) v += part[(rg * KS + k) * T + lane];
          ep.store(a, s_w, lo_w, lane, v);
        }
      }
      __syncthreads();
    }
  }
}

inline bool gemv2_t16_supported(int type, int ncols) {
  switch (type) {
    case T_F16: case T_BF16: case T_F32: case T_Q8_0: case T_Q8S: return ncols > 0 && (ncols % 256) == 0;
    case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ4_XS: return ncols > 0 && (ncols % 512) == 0;
    default: return false;
  }
}

template <int F, class EP = EpStore>
inline void gemv2_launch_t16_f(const GemvArgs& a, cudaStream_t st, const EP& ep = EP{}) {
  const int steps = a.ncols / Dec<F>::SC;
  const long warps1 = a.total_rows;
  int ks = 1;
  while (ks < 8 && ks * 2 <= steps && warps1 * ks < 2048) ks *= 2;
  const int rg = 8 / ks;
  const int blocks = (a.total_rows + rg - 1) / rg;
  switch (ks) {
    case 1: gemv2_wide_t16_kernel<F, 1, EP><<<blocks, 256, 0, st>>>(a, ep); return;
    case 2: gemv2_wide_t16_kernel<F, 2, EP><<<blocks, 256, 0, st>>>(a, ep); return;
    case 4: gemv2_wide_t16_kernel<F, 4, EP><<<blocks, 256, 0, st>>>(a, ep); return;
    default: gemv2_wide_t16_kernel<F, 8, EP><<<blocks, 256, 0, st>>>(a, ep); return;
  }
}

template <class EP = EpStore>
inline void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EP& ep, cudaStream_t st) {
  switch (type) {
    case T_F16: gemv2_launch_t16_f<T_F16, EP>(a, st, ep); break;
    case T_BF16: gemv2_launch_t16_f<T_BF16, EP>(a, st, ep); break;
    case T_F32: gemv2_launch_t16_f<T_F32, EP>(a, st, ep); break;
    case T_Q8_0: gemv2_launch_t16_f<T_Q8_0, EP>(a, st, ep); break;
    case T_Q8S: gemv2_launch_t16_f<T_Q8S, EP>(a, st, ep); break;
    case T_Q4_K: gemv2_launch_t16_f<T_Q4_K, EP>(a, st, ep); break;
    case T_Q5_K: gemv2_launch_t16_f<T_Q5_K, EP>(a, st, ep); break;
    case T_Q6_K: gemv2_launch_t16_f<T_Q6_K, EP>(a, st, ep); break;
    case T_IQ4_XS: gemv2_launch_t16_f<T_IQ4_XS, EP>(a, st, ep); break;
    default: vx::fail("launch_gemv2_t16_ep: unsupported type {}", type);
  }
}

inline void launch_gemv2_t16(int type, const GemvArgs& a, cudaStream_t st) {
  launch_gemv2_t16_ep<EpStore>(type, a, EpStore{}, st);
}

// a.rows (or hdr->n_rows) <= T; T is the window bucket (1, 2, 4, 8)
inline void launch_gemv2(int type, const GemvArgs& a, int T, cudaStream_t st) {
  switch (type) {
    case T_F16: gemv2_launch_f<T_F16>(a, T, st); break;
    case T_BF16: gemv2_launch_f<T_BF16>(a, T, st); break;
    case T_F32: gemv2_launch_f<T_F32>(a, T, st); break;
    case T_Q4_0: gemv2_launch_f<T_Q4_0>(a, T, st); break;
    case T_Q4_1: gemv2_launch_f<T_Q4_1>(a, T, st); break;
    case T_Q5_0: gemv2_launch_f<T_Q5_0>(a, T, st); break;
    case T_Q5_1: gemv2_launch_f<T_Q5_1>(a, T, st); break;
    case T_Q8_0: gemv2_launch_f<T_Q8_0>(a, T, st); break;
    case T_Q8S: gemv2_launch_f<T_Q8S>(a, T, st); break;
    case T_Q8_1: gemv2_launch_f<T_Q8_1>(a, T, st); break;
    case T_Q2_0: gemv2_launch_f<T_Q2_0>(a, T, st); break;
    case T_GGML_NVFP4: gemv2_launch_f<T_GGML_NVFP4>(a, T, st); break;
    case T_Q1_0: gemv2_launch_f<T_Q1_0>(a, T, st); break;
    case T_IQ4_NL: gemv2_launch_f<T_IQ4_NL>(a, T, st); break;
    case T_MXFP4: gemv2_launch_f<T_MXFP4>(a, T, st); break;
    case T_NVFP4: gemv2_launch_f<T_NVFP4>(a, T, st); break;
    case T_NVFP3: gemv2_launch_f<T_NVFP3>(a, T, st); break;
    case T_Q2_K: gemv2_launch_f<T_Q2_K>(a, T, st); break;
    case T_Q3_K: gemv2_launch_f<T_Q3_K>(a, T, st); break;
    case T_Q4_K: gemv2_launch_f<T_Q4_K>(a, T, st); break;
    case T_Q5_K: gemv2_launch_f<T_Q5_K>(a, T, st); break;
    case T_Q6_K: gemv2_launch_f<T_Q6_K>(a, T, st); break;
    case T_IQ2_S: gemv2_launch_f<T_IQ2_S>(a, T, st); break;
    case T_IQ4_XS: gemv2_launch_f<T_IQ4_XS>(a, T, st); break;
    case T_IQ3_XXS: gemv2_launch_f<T_IQ3_XXS>(a, T, st); break;
    case T_IQ3_S: gemv2_launch_f<T_IQ3_S>(a, T, st); break;
    case T_FITQ_T2: fitq_k::launch_fitq_gemv2<T_FITQ_T2>(a, T, st, EpStore{}); break;
    case T_FITQ_T2P5: fitq_k::launch_fitq_gemv2<T_FITQ_T2P5>(a, T, st, EpStore{}); break;
    case T_FITQ_T3: fitq_k::launch_fitq_gemv2<T_FITQ_T3>(a, T, st, EpStore{}); break;
    case T_FITQ_T3P5: fitq_k::launch_fitq_gemv2<T_FITQ_T3P5>(a, T, st, EpStore{}); break;
    case T_FITQ_T4: fitq_k::launch_fitq_gemv2<T_FITQ_T4>(a, T, st, EpStore{}); break;
    case T_FITQ_T5: fitq_k::launch_fitq_gemv2<T_FITQ_T5>(a, T, st, EpStore{}); break;
    default: vx::fail("launch_gemv2: no gemv2 kernel for ggml type {} (K {}, rows {})", type, a.ncols, a.total_rows);
  }
}

// the same with a fused output stage (formats of the projections that feed an inject / combine)
template <class EP>
inline void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EP& ep, cudaStream_t st) {
  switch (type) {
    case T_F16: gemv2_launch_f<T_F16, EP>(a, T, st, ep); break;
    case T_BF16: gemv2_launch_f<T_BF16, EP>(a, T, st, ep); break;
    case T_F32: gemv2_launch_f<T_F32, EP>(a, T, st, ep); break;
    case T_Q4_0: gemv2_launch_f<T_Q4_0, EP>(a, T, st, ep); break;
    case T_Q4_1: gemv2_launch_f<T_Q4_1, EP>(a, T, st, ep); break;
    case T_Q5_0: gemv2_launch_f<T_Q5_0, EP>(a, T, st, ep); break;
    case T_Q5_1: gemv2_launch_f<T_Q5_1, EP>(a, T, st, ep); break;
    case T_Q8_0: gemv2_launch_f<T_Q8_0, EP>(a, T, st, ep); break;
    case T_Q8S: gemv2_launch_f<T_Q8S, EP>(a, T, st, ep); break;
    case T_Q8_1: gemv2_launch_f<T_Q8_1, EP>(a, T, st, ep); break;
    case T_Q2_0: gemv2_launch_f<T_Q2_0, EP>(a, T, st, ep); break;
    case T_GGML_NVFP4: gemv2_launch_f<T_GGML_NVFP4, EP>(a, T, st, ep); break;
    case T_Q1_0: gemv2_launch_f<T_Q1_0, EP>(a, T, st, ep); break;
    case T_IQ4_NL: gemv2_launch_f<T_IQ4_NL, EP>(a, T, st, ep); break;
    case T_MXFP4: gemv2_launch_f<T_MXFP4, EP>(a, T, st, ep); break;
    case T_NVFP4: gemv2_launch_f<T_NVFP4, EP>(a, T, st, ep); break;
    case T_NVFP3: gemv2_launch_f<T_NVFP3, EP>(a, T, st, ep); break;
    case T_Q2_K: gemv2_launch_f<T_Q2_K, EP>(a, T, st, ep); break;
    case T_Q3_K: gemv2_launch_f<T_Q3_K, EP>(a, T, st, ep); break;
    case T_Q4_K: gemv2_launch_f<T_Q4_K, EP>(a, T, st, ep); break;
    case T_Q5_K: gemv2_launch_f<T_Q5_K, EP>(a, T, st, ep); break;
    case T_Q6_K: gemv2_launch_f<T_Q6_K, EP>(a, T, st, ep); break;
    case T_IQ2_S: gemv2_launch_f<T_IQ2_S, EP>(a, T, st, ep); break;
    case T_IQ4_XS: gemv2_launch_f<T_IQ4_XS, EP>(a, T, st, ep); break;
    case T_IQ3_XXS: gemv2_launch_f<T_IQ3_XXS, EP>(a, T, st, ep); break;
    case T_IQ3_S: gemv2_launch_f<T_IQ3_S, EP>(a, T, st, ep); break;
    case T_FITQ_T2: fitq_k::launch_fitq_gemv2<T_FITQ_T2, EP>(a, T, st, ep); break;
    case T_FITQ_T2P5: fitq_k::launch_fitq_gemv2<T_FITQ_T2P5, EP>(a, T, st, ep); break;
    case T_FITQ_T3: fitq_k::launch_fitq_gemv2<T_FITQ_T3, EP>(a, T, st, ep); break;
    case T_FITQ_T3P5: fitq_k::launch_fitq_gemv2<T_FITQ_T3P5, EP>(a, T, st, ep); break;
    case T_FITQ_T4: fitq_k::launch_fitq_gemv2<T_FITQ_T4, EP>(a, T, st, ep); break;
    case T_FITQ_T5: fitq_k::launch_fitq_gemv2<T_FITQ_T5, EP>(a, T, st, ep); break;
    default: vx::fail("launch_gemv2_ep: no gemv2 kernel with an output stage for ggml type {} (K {}, rows {})", type, a.ncols, a.total_rows);
  }
}

// Fused shared-expert gate+up+SiLU*mul for Q8_0 / Q8S:
// R=1: KS=4, 2 rows/CTA -> 256 CTAs for fs=512 (full 80-SM saturation on V100 vs old 64 CTAs), exact FP32.
template <int F>
[[maybe_unused]] static __global__ void __launch_bounds__(256, 4) shared_gu_silu_q8_r1_kernel(
    const exec::WindowHeader* hdr, const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    int64_t row_bytes, int ncols, int fs, const float* __restrict__ x, float* __restrict__ hs) {
  if (hdr && hdr->n_rows <= 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int rg = warp >> 2;   // 0..1 (2 output rows per CTA)
  const int ks = warp & 3;    // 0..3 (4 warps split K)
  const int j = static_cast<int>(blockIdx.x) * 2 + rg;
  const bool valid = (j < fs);
  using D = Dec<F>;
  const typename D::Lane L = D::lane_init(lane);
  const int j_c = valid ? j : (fs - 1);
  const uint8_t* rg_p = wg + static_cast<int64_t>(j_c) * row_bytes;
  const uint8_t* ru_p = wu + static_cast<int64_t>(j_c) * row_bytes;
  const int nsteps = ncols / D::SC;
  float ag = 0.f, au = 0.f;
  if (valid) {
    for (int st = ks; st < nsteps; st += 4) {
      typename D::Raw raw_g, raw_u;
      D::load(rg_p + st * D::STEP_BYTES, L, raw_g);
      D::load(ru_p + st * D::STEP_BYTES, L, raw_u);
      typename D::Sc sc_g, sc_u;
      D::scales(raw_g, L, sc_g);
      D::scales(raw_u, L, sc_u);
      const float4 xv0 = __ldg(reinterpret_cast<const float4*>(x + st * D::SC + L.col[0]));
      const float4 xv1 = __ldg(reinterpret_cast<const float4*>(x + st * D::SC + L.col[1]));
      {
        const uint32_t v0 = raw_g.q.x ^ 0x80808080u, v1 = raw_g.q.y ^ 0x80808080u;
        float p = fmaf(u8f_minus<128>(v0, 0), xv0.x, 0.f);
        p = fmaf(u8f_minus<128>(v0, 1), xv0.y, p);
        p = fmaf(u8f_minus<128>(v0, 2), xv0.z, p);
        p = fmaf(u8f_minus<128>(v0, 3), xv0.w, p);
        p = fmaf(u8f_minus<128>(v1, 0), xv1.x, p);
        p = fmaf(u8f_minus<128>(v1, 1), xv1.y, p);
        p = fmaf(u8f_minus<128>(v1, 2), xv1.z, p);
        p = fmaf(u8f_minus<128>(v1, 3), xv1.w, p);
        ag = fmaf(p, sc_g.d, ag);
      }
      {
        const uint32_t v0 = raw_u.q.x ^ 0x80808080u, v1 = raw_u.q.y ^ 0x80808080u;
        float p = fmaf(u8f_minus<128>(v0, 0), xv0.x, 0.f);
        p = fmaf(u8f_minus<128>(v0, 1), xv0.y, p);
        p = fmaf(u8f_minus<128>(v0, 2), xv0.z, p);
        p = fmaf(u8f_minus<128>(v0, 3), xv0.w, p);
        p = fmaf(u8f_minus<128>(v1, 0), xv1.x, p);
        p = fmaf(u8f_minus<128>(v1, 1), xv1.y, p);
        p = fmaf(u8f_minus<128>(v1, 2), xv1.z, p);
        p = fmaf(u8f_minus<128>(v1, 3), xv1.w, p);
        au = fmaf(p, sc_u.d, au);
      }
    }
    ag = group_sum<32>(ag);
    au = group_sum<32>(au);
  }
  __shared__ float sm_g[2][4], sm_u[2][4];
  if (lane == 0) {
    sm_g[rg][ks] = ag;
    sm_u[rg][ks] = au;
  }
  __syncthreads();
  if (valid && ks == 0 && lane == 0) {
    const float g = (sm_g[rg][0] + sm_g[rg][1]) + (sm_g[rg][2] + sm_g[rg][3]);
    const float u = (sm_u[rg][0] + sm_u[rg][1]) + (sm_u[rg][2] + sm_u[rg][3]);
    hs[j] = (g / (1.f + __expf(-g))) * u;
  }
}

template <int F, int NR>
static __global__ void __launch_bounds__(256) shared_gu_silu_q8_rn_kernel(
    const exec::WindowHeader* __restrict__ hdr,
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, int64_t row_bytes,
    int ncols, int fs, const float* __restrict__ x, float* __restrict__ hs) {
  const int n_live = hdr ? hdr->n_rows : NR;
  if (n_live <= 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  if (j >= fs) return;
  using D = Dec<F>;
  const typename D::Lane L = D::lane_init(lane);
  const uint8_t* rg = wg + static_cast<int64_t>(j) * row_bytes;
  const uint8_t* ru = wu + static_cast<int64_t>(j) * row_bytes;
  const int nsteps = ncols / D::SC;
  float ag[NR], au[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) { ag[r] = 0.f; au[r] = 0.f; }
  for (int st = 0; st < nsteps; ++st) {
    typename D::Raw raw_g, raw_u;
    D::load(rg + st * D::STEP_BYTES, L, raw_g);
    D::load(ru + st * D::STEP_BYTES, L, raw_u);
    typename D::Sc sc_g, sc_u;
    D::scales(raw_g, L, sc_g);
    D::scales(raw_u, L, sc_u);
    const uint32_t gv0 = raw_g.q.x ^ 0x80808080u, gv1 = raw_g.q.y ^ 0x80808080u;
    const uint32_t uv0 = raw_u.q.x ^ 0x80808080u, uv1 = raw_u.q.y ^ 0x80808080u;
    const float g0 = u8f_minus<128>(gv0, 0), g1 = u8f_minus<128>(gv0, 1),
                g2 = u8f_minus<128>(gv0, 2), g3 = u8f_minus<128>(gv0, 3),
                g4 = u8f_minus<128>(gv1, 0), g5 = u8f_minus<128>(gv1, 1),
                g6 = u8f_minus<128>(gv1, 2), g7 = u8f_minus<128>(gv1, 3);
    const float u0 = u8f_minus<128>(uv0, 0), u1 = u8f_minus<128>(uv0, 1),
                u2 = u8f_minus<128>(uv0, 2), u3 = u8f_minus<128>(uv0, 3),
                u4 = u8f_minus<128>(uv1, 0), u5 = u8f_minus<128>(uv1, 1),
                u6 = u8f_minus<128>(uv1, 2), u7 = u8f_minus<128>(uv1, 3);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r < n_live) {
        const float* xr = x + static_cast<int64_t>(r) * ncols;
        const float4 xv0 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[0]));
        const float4 xv1 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[1]));
        float pg = fmaf(g0, xv0.x, 0.f);
        pg = fmaf(g1, xv0.y, pg); pg = fmaf(g2, xv0.z, pg); pg = fmaf(g3, xv0.w, pg);
        pg = fmaf(g4, xv1.x, pg); pg = fmaf(g5, xv1.y, pg); pg = fmaf(g6, xv1.z, pg); pg = fmaf(g7, xv1.w, pg);
        ag[r] = fmaf(pg, sc_g.d, ag[r]);
        float pu = fmaf(u0, xv0.x, 0.f);
        pu = fmaf(u1, xv0.y, pu); pu = fmaf(u2, xv0.z, pu); pu = fmaf(u3, xv0.w, pu);
        pu = fmaf(u4, xv1.x, pu); pu = fmaf(u5, xv1.y, pu); pu = fmaf(u6, xv1.z, pu); pu = fmaf(u7, xv1.w, pu);
        au[r] = fmaf(pu, sc_u.d, au[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r < n_live) {
      const float gsum = group_sum<32>(ag[r]);
      const float usum = group_sum<32>(au[r]);
      if (lane == 0) {
        hs[static_cast<int64_t>(r) * fs + j] = (gsum / (1.f + __expf(-gsum))) * usum;
      }
    }
  }
}

template <int F>
inline bool launch_shared_gu_silu_q8_f(
    const exec::WindowHeader* hdr, const uint8_t* wg, const uint8_t* wu,
    int64_t rb, int ncols, int fs, int R, const float* x, float* hs, cudaStream_t st) {
  if (R == 1) {
    const unsigned grid_r1 = static_cast<unsigned>((fs + 1) / 2);
    shared_gu_silu_q8_r1_kernel<F><<<grid_r1, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
    return true;
  }
  if (R > 8) return false;
  const unsigned grid = static_cast<unsigned>((fs + 7) / 8);
  if (R == 2) {
    shared_gu_silu_q8_rn_kernel<F, 2><<<grid, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
  } else if (R <= 4) {
    shared_gu_silu_q8_rn_kernel<F, 4><<<grid, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
  } else {
    shared_gu_silu_q8_rn_kernel<F, 8><<<grid, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
  }
  return true;
}

inline bool try_launch_shared_gu_silu_q8_r1(
    const exec::WindowHeader* hdr, int t_g, int t_u, const uint8_t* wg, const uint8_t* wu,
    int64_t rb_g, int64_t rb_u, int ncols, int fs, int R, const float* x, float* hs, cudaStream_t st) {
  if (R < 1 || R > 8 || t_g != t_u || rb_g != rb_u || ncols <= 0 || (ncols % 256) != 0 || fs <= 0)
    return false;
  if (t_g == T_Q8S) return launch_shared_gu_silu_q8_f<T_Q8S>(hdr, wg, wu, rb_g, ncols, fs, R, x, hs, st);
  if (t_g == T_Q8_0) return launch_shared_gu_silu_q8_f<T_Q8_0>(hdr, wg, wu, rb_g, ncols, fs, R, x, hs, st);
  return false;
}

template <int F>
inline bool launch_gemv2_q8_r1_inject_ss4_f(const GemvArgs& a, const EpInjectSs4& ep, cudaStream_t st) {
  const int dp4a = gemv2_sm61_dp4a_flag();
  const Shape s = gemv2_shape<F>(a.ncols, a.total_rows, 1);
  if (!s.wide) return false;
#define VX_W_ISS4(RW, KS)                                                                                   \
  if (s.rw == RW && s.ks == KS) {                                                                           \
    gemv2_wide_kernel<F, 1, RW, KS, EpInjectSs4><<<s.blocks, 256, 0, st>>>(a, ep, dp4a);                    \
    return true;                                                                                            \
  }
  VX_W_ISS4(1, 1) VX_W_ISS4(1, 2) VX_W_ISS4(1, 4) VX_W_ISS4(1, 8)
  VX_W_ISS4(2, 1) VX_W_ISS4(2, 2) VX_W_ISS4(2, 4) VX_W_ISS4(2, 8)
#undef VX_W_ISS4
  return false;
}

inline bool launch_gemv2_q8_r1_inject_ss4(int type, const GemvArgs& a, const EpInjectSs4& ep, cudaStream_t st) {
  if (a.ncols <= 0 || (a.ncols % 256) != 0) return false;
  if (type == T_Q8S) return launch_gemv2_q8_r1_inject_ss4_f<T_Q8S>(a, ep, st);
  if (type == T_Q8_0) return launch_gemv2_q8_r1_inject_ss4_f<T_Q8_0>(a, ep, st);
  return false;
}

// Test hook: the decoded weights of rows [0, rows) through the wide decoders (every lane, step and group), scattered
// to their columns - unit tests compare these bits with src/quant/dequant.cpp.
template <int F>
__global__ void dec_wide_test_kernel(const uint8_t* w, int64_t row_bytes, int ncols, float* out) {
  using D = Dec<F>;
  const int r = blockIdx.x, lane = threadIdx.x;
  const typename D::Lane L = D::lane_init(lane);
  const uint8_t* row = w + static_cast<int64_t>(r) * row_bytes;
  for (int st = 0; st < ncols / D::SC; ++st) {
    typename D::Raw raw;
    D::load(row + static_cast<int64_t>(st) * D::STEP_BYTES, L, raw);
    typename D::Sc sc;
    D::scales(raw, L, sc);
#pragma unroll
    for (int g = 0; g < D::G; ++g) {
      float q[4];
      D::dec4(raw, sc, L, g, q);
      const int c = st * D::SC + L.col[g];
      for (int k = 0; k < 4; ++k) out[static_cast<int64_t>(r) * ncols + c + k] = q[k];
    }
  }
}
template <int F>
__global__ void dec_unit_test_kernel(const uint8_t* w, int64_t row_bytes, int ncols, float* out) {
  using U = Unit<F>;
  const int r = blockIdx.x;
  const uint8_t* row = w + static_cast<int64_t>(r) * row_bytes;
  for (int u = threadIdx.x; u < ncols / U::UC; u += blockDim.x) {
    float q[U::UC];
    U::dec(row, u, q);
    for (int k = 0; k < U::UC; ++k) out[static_cast<int64_t>(r) * ncols + U::UC * u + k] = q[k];
  }
}

}  // namespace vx::kern::dense
