#pragma once
// VTQ 1.0 (Volta Tensor-Core Lattice Quantization) Clean-Room Host & CUDA sm_70 Header (GGUF Types 64..69).
//
// Two-Layer All-Topology Architecture:
//   1. Disk / Canonical GGUF Block (128 elements = 2 x R_64, row-independent 34..82 B):
//      100% byte-sliceable across ALL topologies (1xGPU S3 offload, PP-2..5, Asymmetric 16+32G, TP-2,
//      Pure EP-3, TP-4, 1+4 / 2+2 Hybrid, RowSlice, ColSlice, GdnQkvRows, GdnTiledVCols).
//      Block layout (BB = 34, 42, 50, 58, 66, 82 B):
//        [2B fp16 d] + [4 slices (q = 0..3) of 32 weights = 4 steps x 8 E8 weights]:
//          - VTQ_T2   (64, 34 B): [2B d][32B base: q=0..3 x 4 x u16]
//          - VTQ_T2P5 (65, 42 B): [2B d][32B base: q=0..3 x 4 x u16][8B hi: q=0..3 x u16]
//          - VTQ_T3   (66, 50 B): [2B d][32B lo16: q=0..3 x 4 x u16][16B hi8: q=0..3 x u32]
//          - VTQ_T3P5 (67, 58 B): [2B d][32B lo16][16B mid8: q=0..3 x u32][8B hi4: q=0..3 x u16]
//          - VTQ_T4   (68, 66 B): [2B d][64B w32:  q=0..3 x 4 x u32]
//          - VTQ_T5   (69, 82 B): [2B d][64B lo32: q=0..3 x 4 x u32][16B hi8: q=0..3 x u32]
//
//   2. In-Memory Pre-Swizzled Volta Quadpair Super-Tile ([M=8 x K=128], 272..656 B, 100% 16B/64B aligned!):
//      Packed at load time via O(1) pure-memcpy byte swizzling (zero re-encoding, zero extra bytes when M % 8 == 0):
//        [16B fp16 d[0..7]] + [64B-aligned warp-coalesced payload planes indexed by Volta mma.m8n8k4 lane 0..31],
//      where lane -> (row j = (lane & 3) + 4*(lane >> 4), k-slice q = (lane >> 2) & 3).
//      Enables Zero-SMEM, Zero-IMUL, Zero-Warp-Shuffle, Zero-Residual (0x6000 Direct-HMMA) execution on Volta sm_70
//      AND 8-row simultaneous AVX2 broadcast FMA on CPU hybrid offload.
//
// Copyright 2026 VTQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define VTQ_HD __host__ __device__
#define VTQ_FI __forceinline__
#else
#define VTQ_HD
#define VTQ_FI inline
#endif

namespace vx::quant::vtq {

inline constexpr int kVTQ_T2   = 64;
inline constexpr int kVTQ_T2P5 = 65;
inline constexpr int kVTQ_T3   = 66;
inline constexpr int kVTQ_T3P5 = 67;
inline constexpr int kVTQ_T4   = 68;
inline constexpr int kVTQ_T5   = 69;

VTQ_HD constexpr bool is_vtq(int type) { return type >= kVTQ_T2 && type <= kVTQ_T5; }

VTQ_HD constexpr int block_bytes(int type) {
  switch (type) {
    case kVTQ_T2:   return 34;
    case kVTQ_T2P5: return 42;
    case kVTQ_T3:   return 50;
    case kVTQ_T3P5: return 58;
    case kVTQ_T4:   return 66;
    case kVTQ_T5:   return 82;
    default:        return 0;
  }
}

VTQ_HD constexpr int tile_bytes(int type) { return 8 * block_bytes(type); }

template <int TYPE>
struct Traits;

template <> struct Traits<kVTQ_T2>   { static constexpr int kType = kVTQ_T2,   kBlockBytes = 34, kTileBytes = 272; };
template <> struct Traits<kVTQ_T2P5> { static constexpr int kType = kVTQ_T2P5, kBlockBytes = 42, kTileBytes = 336; };
template <> struct Traits<kVTQ_T3>   { static constexpr int kType = kVTQ_T3,   kBlockBytes = 50, kTileBytes = 400; };
template <> struct Traits<kVTQ_T3P5> { static constexpr int kType = kVTQ_T3P5, kBlockBytes = 58, kTileBytes = 464; };
template <> struct Traits<kVTQ_T4>   { static constexpr int kType = kVTQ_T4,   kBlockBytes = 66, kTileBytes = 528; };
template <> struct Traits<kVTQ_T5>   { static constexpr int kType = kVTQ_T5,   kBlockBytes = 82, kTileBytes = 656; };

inline constexpr float kInvSqrt64 = 0.125f;              // Exact 2^-3 (zero mantissa rounding!)
inline constexpr uint32_t kExp6000Mask = 0x60006000u;    // IEEE-754 fp16 512.0 (1 ULP = 0.5)
inline constexpr uint32_t kBias576H2   = 0x60806080u;    // IEEE-754 fp16 576.0 = 512.0 + 0.5 * 128

VTQ_HD VTQ_FI uint32_t sign64_word(int w) {
  constexpr uint32_t S[2] = {0xD4B26E19u, 0x71E8A34Du};
  return S[w & 1];
}

// Volta mma.sync.aligned.m8n8k4 Quadpair fragment mapping for lane in 0..31:
VTQ_HD VTQ_FI constexpr int lane_quadpair(int lane) { return (lane >> 2) & 3; }
VTQ_HD VTQ_FI constexpr int lane_row(int lane) { return (lane & 3) + 4 * (lane >> 4); }
VTQ_HD VTQ_FI constexpr int make_lane(int row_j, int qp_q) {
  return ((row_j >> 2) << 4) | (qp_q << 2) | (row_j & 3);
}

VTQ_HD VTQ_FI uint16_t rd_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

VTQ_HD VTQ_FI uint32_t rd_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

VTQ_HD VTQ_FI uint32_t prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__)
  return __byte_perm(a, b, sel);
#else
  const uint64_t ab = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
  uint32_t out = 0u;
  for (int i = 0; i < 4; ++i) {
    const uint32_t idx = (sel >> (4 * i)) & 7u;
    out |= static_cast<uint32_t>((ab >> (8 * idx)) & 0xFFu) << (8 * i);
  }
  return out;
#endif
}

VTQ_HD VTQ_FI float f16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__)
  return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
#else
  const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t f = 0u;
  if (e == 31u) f = s | 0x7F800000u | (m << 13);
  else if (e != 0u) f = s | ((e + 112u) << 23) | (m << 13);
  else if (m == 0u) f = s;
  else {
    e = 113u;
    while ((m & 1024u) == 0u) { m <<= 1; --e; }
    f = s | (e << 23) | ((m & 1023u) << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
#endif
}

// ============================================================================================================
// Packed 0x6000 Codebook Banks (m in [5..251], exact value = 0.5 * (m - 128) = fp16(0x6000|m) - fp16(576.0))
//   - Device tables live in __constant__ memory (ZERO thread-local stack materialization -> STACK:0 LOCAL:0).
//   - Warp-converged Quadpair kernels additionally hold the active tier's codebook in 1-2 registers/lane
//     (VtqWarpCb<TYPE>) and gather via 1-cycle Volta SHFL.IDX (ZERO divergent constant-cache serialization!).
// ============================================================================================================

#define VTQ_CB_B2_INIT { \
    0xA4876C46u, 0xBA94795Cu, 0xA987693Fu, 0xC1977957u, \
    0xAE886637u, 0xC99A7852u, 0xB389632Fu, 0xD19D774Du  \
}

#define VTQ_CB_B3_INIT { \
    {0x75665335u, 0xB9A39284u}, {0x7C6E5D47u, 0xCBAD9A8Bu}, \
    {0x74634E2Du, 0xC0A79484u}, {0x7C6C5940u, 0xD3B29D8Cu}, \
    {0x73604924u, 0xC6AB9784u}, {0x7C69553Au, 0xDCB7A08Du}, \
    {0x715C431Au, 0xCEAF9985u}, {0x7B675132u, 0xE6BDA48Fu}  \
}

#define VTQ_CB_B4_INIT { \
    {0x5B504129u, 0x7B746C64u, 0x98908982u, 0xC8B7ABA1u}, \
    {0x5F554938u, 0x7E777068u, 0x9C948C85u, 0xD7BFB0A5u}, \
    {0x574A3B20u, 0x7A726A61u, 0x9B928A82u, 0xD0BDAFA4u}, \
    {0x5C514330u, 0x7E766E65u, 0x9F968E86u, 0xE0C5B6A9u}, \
    {0x52453417u, 0x7A71685Eu, 0x9D948B82u, 0xD8C3B4A8u}, \
    {0x584C3D28u, 0x7E756C63u, 0xA2988F86u, 0xE9CCBBAEu}, \
    {0x4E3F2C0Cu, 0x796F655Au, 0xA0958C82u, 0xE1C9B9ACu}, \
    {0x5447371Fu, 0x7E746B60u, 0xA69B9187u, 0xF4D4C1B2u}  \
}

#define VTQ_CB_B5_INIT { \
    {0x483F3421u, 0x5F5A554Fu, 0x6F6B6763u, 0x7D7A7673u, 0x8B888481u, 0x9B97938Fu, 0xAEA8A39Fu, 0xD3C6BCB5u}, \
    {0x4B443A2Du, 0x615D5852u, 0x716D6965u, 0x7F7C7875u, 0x8D8A8683u, 0x9D999591u, 0xB1ABA6A1u, 0xDFCCC1B8u}, \
    {0x42392D18u, 0x5C56514Au, 0x6E696561u, 0x7D797572u, 0x8C898581u, 0x9D999590u, 0xB3ACA7A2u, 0xDBCCC2BAu}, \
    {0x463E3425u, 0x5E59544Du, 0x706B6763u, 0x7F7B7774u, 0x8E8B8783u, 0x9F9B9792u, 0xB6AFAAA4u, 0xE8D3C7BEu}, \
    {0x3D33260Fu, 0x58534C45u, 0x6C67635Eu, 0x7D797570u, 0x8E898581u, 0xA09B9692u, 0xB7B0AAA5u, 0xE3D3C8BFu}, \
    {0x41382D1Du, 0x5B565049u, 0x6E6A6560u, 0x7F7B7772u, 0x908B8783u, 0xA29D9994u, 0xBBB4ADA8u, 0xF1DACDC3u}, \
    {0x372C1E05u, 0x554F4840u, 0x6A65605Bu, 0x7D78736Fu, 0x8F8A8681u, 0xA39D9894u, 0xBCB5AEA8u, 0xECDBCEC4u}, \
    {0x3C322514u, 0x58524B44u, 0x6C68635Du, 0x7F7A7671u, 0x918D8883u, 0xA5A09B96u, 0xC0B8B1ABu, 0xFBE2D4C9u}  \
}

inline constexpr uint32_t kVtqHostB2[8] = VTQ_CB_B2_INIT;
inline constexpr uint32_t kVtqHostB3[8][2] = VTQ_CB_B3_INIT;
inline constexpr uint32_t kVtqHostB4[8][4] = VTQ_CB_B4_INIT;
inline constexpr uint32_t kVtqHostB5[8][8] = VTQ_CB_B5_INIT;

#if defined(__CUDACC__)
static __device__ __constant__ uint32_t kVtqDevB2[8] = VTQ_CB_B2_INIT;
static __device__ __constant__ uint32_t kVtqDevB3[8][2] = VTQ_CB_B3_INIT;
static __device__ __constant__ uint32_t kVtqDevB4[8][4] = VTQ_CB_B4_INIT;
static __device__ __constant__ uint32_t kVtqDevB5[8][8] = VTQ_CB_B5_INIT;
#endif

VTQ_HD VTQ_FI uint32_t bank_b2_u32(int bank) {
#if defined(__CUDA_ARCH__)
  return kVtqDevB2[bank & 7];
#else
  return kVtqHostB2[bank & 7];
#endif
}

VTQ_HD VTQ_FI void bank_b3_u32x2(int bank, uint32_t& lo, uint32_t& hi) {
  const int b = bank & 7;
#if defined(__CUDA_ARCH__)
  lo = kVtqDevB3[b][0];
  hi = kVtqDevB3[b][1];
#else
  lo = kVtqHostB3[b][0];
  hi = kVtqHostB3[b][1];
#endif
}

VTQ_HD VTQ_FI void bank_b4_u32x4(int bank, uint32_t (&w)[4]) {
  const int b = bank & 7;
#if defined(__CUDA_ARCH__)
  w[0] = kVtqDevB4[b][0]; w[1] = kVtqDevB4[b][1]; w[2] = kVtqDevB4[b][2]; w[3] = kVtqDevB4[b][3];
#else
  w[0] = kVtqHostB4[b][0]; w[1] = kVtqHostB4[b][1]; w[2] = kVtqHostB4[b][2]; w[3] = kVtqHostB4[b][3];
#endif
}

VTQ_HD VTQ_FI void bank_b5_u32x8(int bank, uint32_t (&w)[8]) {
  const int b = bank & 7;
#if defined(__CUDA_ARCH__)
  w[0] = kVtqDevB5[b][0]; w[1] = kVtqDevB5[b][1]; w[2] = kVtqDevB5[b][2]; w[3] = kVtqDevB5[b][3];
  w[4] = kVtqDevB5[b][4]; w[5] = kVtqDevB5[b][5]; w[6] = kVtqDevB5[b][6]; w[7] = kVtqDevB5[b][7];
#else
  w[0] = kVtqHostB5[b][0]; w[1] = kVtqHostB5[b][1]; w[2] = kVtqHostB5[b][2]; w[3] = kVtqHostB5[b][3];
  w[4] = kVtqHostB5[b][4]; w[5] = kVtqHostB5[b][5]; w[6] = kVtqHostB5[b][6]; w[7] = kVtqHostB5[b][7];
#endif
}

VTQ_HD VTQ_FI uint32_t lut4_b2_word(uint32_t t, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  const uint32_t sel = (i0 & 3u) | ((i1 & 3u) << 4) | ((i2 & 3u) << 8) | ((i3 & 3u) << 12);
  return prmt_u32(t, t, sel);
}

VTQ_HD VTQ_FI uint32_t lut4_b3_words(uint32_t lo, uint32_t hi, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  const uint32_t sel = (i0 & 7u) | ((i1 & 7u) << 4) | ((i2 & 7u) << 8) | ((i3 & 7u) << 12);
  return prmt_u32(lo, hi, sel);
}

VTQ_HD VTQ_FI uint32_t lut4_b4_words(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                     uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  const uint32_t sel = (i0 & 7u) | ((i1 & 7u) << 4) | ((i2 & 7u) << 8) | ((i3 & 7u) << 12);
  const uint32_t p_lo = prmt_u32(w0, w1, sel);
  const uint32_t p_hi = prmt_u32(w2, w3, sel);
  const uint32_t mask = ((i0 & 8u) ? 0x000000FFu : 0u) | ((i1 & 8u) ? 0x0000FF00u : 0u) |
                        ((i2 & 8u) ? 0x00FF0000u : 0u) | ((i3 & 8u) ? 0xFF000000u : 0u);
  return (p_lo & ~mask) | (p_hi & mask);
}

VTQ_HD VTQ_FI uint32_t lut4_b5_words(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                     uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
                                     uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  const uint32_t sel = (i0 & 7u) | ((i1 & 7u) << 4) | ((i2 & 7u) << 8) | ((i3 & 7u) << 12);
  const uint32_t p0 = prmt_u32(w0, w1, sel);
  const uint32_t p1 = prmt_u32(w2, w3, sel);
  const uint32_t p2 = prmt_u32(w4, w5, sel);
  const uint32_t p3 = prmt_u32(w6, w7, sel);
  const uint32_t m8  = ((i0 & 8u) ? 0xFFu : 0u) | ((i1 & 8u) ? 0xFF00u : 0u) |
                       ((i2 & 8u) ? 0xFF0000u : 0u) | ((i3 & 8u) ? 0xFF000000u : 0u);
  const uint32_t m16 = ((i0 & 16u) ? 0xFFu : 0u) | ((i1 & 16u) ? 0xFF00u : 0u) |
                       ((i2 & 16u) ? 0xFF0000u : 0u) | ((i3 & 16u) ? 0xFF000000u : 0u);
  const uint32_t q_lo = (p0 & ~m8) | (p1 & m8);
  const uint32_t q_hi = (p2 & ~m8) | (p3 & m8);
  return (q_lo & ~m16) | (q_hi & m16);
}

VTQ_HD VTQ_FI uint32_t lut4_b2(int bank, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  return lut4_b2_word(bank_b2_u32(bank), i0, i1, i2, i3);
}

VTQ_HD VTQ_FI uint32_t lut4_b3(int bank, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  uint32_t lo, hi;
  bank_b3_u32x2(bank, lo, hi);
  return lut4_b3_words(lo, hi, i0, i1, i2, i3);
}

VTQ_HD VTQ_FI uint32_t lut4_b4(int bank, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  uint32_t w[4];
  bank_b4_u32x4(bank, w);
  return lut4_b4_words(w[0], w[1], w[2], w[3], i0, i1, i2, i3);
}

VTQ_HD VTQ_FI uint32_t lut4_b5(int bank, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  uint32_t w[8];
  bank_b5_u32x8(bank, w);
  return lut4_b5_words(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], i0, i1, i2, i3);
}

#if defined(__CUDACC__)
// Direct 0x6000 -> zero-residual half2 conversion (2 PRMT + 2 HSUB2 on Volta FP16x2 pipe, ZERO residual!)
__device__ __forceinline__ void bytes4_to_half2x2_0x6000(uint32_t m4, uint32_t& h01, uint32_t& h23) {
#if defined(__CUDA_ARCH__)
  const uint32_t r01 = __byte_perm(m4, kExp6000Mask, 0x5150u);
  const uint32_t r23 = __byte_perm(m4, kExp6000Mask, 0x5352u);
  const uint32_t bias_u = kBias576H2;
  const __half2 bias = *reinterpret_cast<const __half2*>(&bias_u);
  *reinterpret_cast<__half2*>(&h01) = __hsub2(*reinterpret_cast<const __half2*>(&r01), bias);
  *reinterpret_cast<__half2*>(&h23) = __hsub2(*reinterpret_cast<const __half2*>(&r23), bias);
#else
  (void)m4; h01 = 0u; h23 = 0u;
#endif
}
#endif

VTQ_HD VTQ_FI void bytes4_to_f32x4(uint32_t m4, float (&y)[4]) {
#if defined(__CUDA_ARCH__)
  y[0] = __fmul_rn(0.5f, static_cast<float>(static_cast<int>(m4 & 0xFFu) - 128));
  y[1] = __fmul_rn(0.5f, static_cast<float>(static_cast<int>((m4 >> 8) & 0xFFu) - 128));
  y[2] = __fmul_rn(0.5f, static_cast<float>(static_cast<int>((m4 >> 16) & 0xFFu) - 128));
  y[3] = __fmul_rn(0.5f, static_cast<float>(static_cast<int>((m4 >> 24) & 0xFFu) - 128));
#else
  y[0] = 0.5f * static_cast<float>(static_cast<int>(m4 & 0xFFu) - 128);
  y[1] = 0.5f * static_cast<float>(static_cast<int>((m4 >> 8) & 0xFFu) - 128);
  y[2] = 0.5f * static_cast<float>(static_cast<int>((m4 >> 16) & 0xFFu) - 128);
  y[3] = 0.5f * static_cast<float>(static_cast<int>((m4 >> 24) & 0xFFu) - 128);
#endif
}

// ============================================================================================================
// Step Decoders (8 weights per step -> m_lo4 [0..3], m_hi4 [4..7], updating 2-bit state)
// ============================================================================================================

VTQ_HD VTQ_FI void decode_step_t2(uint16_t w16, int& state, uint32_t& m_lo4, uint32_t& m_hi4) {
  const int c = w16 & 1;
  const uint32_t u0 = (w16 >> 1) & 3u, u1 = (w16 >> 3) & 3u, u2 = (w16 >> 5) & 3u, u3 = (w16 >> 7) & 3u;
  const uint32_t u4 = (w16 >> 9) & 3u, u5 = (w16 >> 11) & 3u, u6 = (w16 >> 13) & 3u;
  const uint32_t par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u;
  const uint32_t u7 = (((w16 >> 15) & 1u) << 1) | par;
  const int bank = (state << 1) | c;
  m_lo4 = lut4_b2(bank, u0, u1, u2, u3);
  m_hi4 = lut4_b2(bank, u4, u5, u6, u7);
  state = static_cast<int>((u0 & 1u) | ((u1 & 1u) << 1));
}

VTQ_HD VTQ_FI void decode_step_t2p5(uint16_t base16, uint32_t hi4, int& state, uint32_t& m_lo4, uint32_t& m_hi4) {
  const int c = base16 & 1;
  const uint32_t u0 = ((base16 >> 1) & 3u) | ((hi4 & 1u) << 2);
  const uint32_t u1 = ((base16 >> 3) & 3u) | (((hi4 >> 1) & 1u) << 2);
  const uint32_t u2 = ((base16 >> 5) & 3u) | (((hi4 >> 2) & 1u) << 2);
  const uint32_t u3 = ((base16 >> 7) & 3u) | (((hi4 >> 3) & 1u) << 2);
  const uint32_t u4 = (base16 >> 9) & 3u, u5 = (base16 >> 11) & 3u, u6 = (base16 >> 13) & 3u;
  const uint32_t par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u;
  const uint32_t u7 = (((base16 >> 15) & 1u) << 1) | par;
  const int bank = (state << 1) | c;
  m_lo4 = lut4_b3(bank, u0, u1, u2, u3);
  m_hi4 = lut4_b2(bank, u4, u5, u6, u7);
  state = static_cast<int>((u0 & 1u) | ((u1 & 1u) << 1));
}

VTQ_HD VTQ_FI void decode_step_t3(uint32_t w24, int& state, uint32_t& m_lo4, uint32_t& m_hi4) {
  const int c = static_cast<int>(w24 & 1u);
  const uint32_t u0 = (w24 >> 1) & 7u,  u1 = (w24 >> 4) & 7u,  u2 = (w24 >> 7) & 7u,  u3 = (w24 >> 10) & 7u;
  const uint32_t u4 = (w24 >> 13) & 7u, u5 = (w24 >> 16) & 7u, u6 = (w24 >> 19) & 7u;
  const uint32_t par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u;
  const uint32_t u7 = (((w24 >> 22) & 3u) << 1) | par;
  const int bank = (state << 1) | c;
  m_lo4 = lut4_b3(bank, u0, u1, u2, u3);
  m_hi4 = lut4_b3(bank, u4, u5, u6, u7);
  state = static_cast<int>((u0 & 1u) | ((u1 & 1u) << 1));
}

VTQ_HD VTQ_FI void decode_step_t3p5(uint32_t base24, uint32_t hi4, int& state, uint32_t& m_lo4, uint32_t& m_hi4) {
  const int c = static_cast<int>(base24 & 1u);
  const uint32_t u0 = ((base24 >> 1) & 7u)  | ((hi4 & 1u) << 3);
  const uint32_t u1 = ((base24 >> 4) & 7u)  | (((hi4 >> 1) & 1u) << 3);
  const uint32_t u2 = ((base24 >> 7) & 7u)  | (((hi4 >> 2) & 1u) << 3);
  const uint32_t u3 = ((base24 >> 10) & 7u) | (((hi4 >> 3) & 1u) << 3);
  const uint32_t u4 = (base24 >> 13) & 7u, u5 = (base24 >> 16) & 7u, u6 = (base24 >> 19) & 7u;
  const uint32_t par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u;
  const uint32_t u7 = (((base24 >> 22) & 3u) << 1) | par;
  const int bank = (state << 1) | c;
  m_lo4 = lut4_b4(bank, u0, u1, u2, u3);
  m_hi4 = lut4_b3(bank, u4, u5, u6, u7);
  state = static_cast<int>((u0 & 1u) | ((u1 & 1u) << 1));
}

VTQ_HD VTQ_FI void decode_step_t4(uint32_t w32, int& state, uint32_t& m_lo4, uint32_t& m_hi4) {
  const int c = static_cast<int>(w32 & 1u);
  const uint32_t u0 = (w32 >> 1) & 15u,  u1 = (w32 >> 5) & 15u,  u2 = (w32 >> 9) & 15u,  u3 = (w32 >> 13) & 15u;
  const uint32_t u4 = (w32 >> 17) & 15u, u5 = (w32 >> 21) & 15u, u6 = (w32 >> 25) & 15u;
  const uint32_t par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u;
  const uint32_t u7 = (((w32 >> 29) & 7u) << 1) | par;
  const int bank = (state << 1) | c;
  uint32_t w[4];
  bank_b4_u32x4(bank, w);
  m_lo4 = lut4_b4_words(w[0], w[1], w[2], w[3], u0, u1, u2, u3);
  m_hi4 = lut4_b4_words(w[0], w[1], w[2], w[3], u4, u5, u6, u7);
  state = static_cast<int>((u0 & 1u) | ((u1 & 1u) << 1));
}

VTQ_HD VTQ_FI void decode_step_t5(uint32_t lo32, uint32_t hi8, int& state, uint32_t& m_lo4, uint32_t& m_hi4) {
  const uint64_t w40 = static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(hi8 & 0xFFu) << 32);
  const int c = static_cast<int>(w40 & 1ull);
  const uint32_t u0 = static_cast<uint32_t>((w40 >> 1) & 31ull);
  const uint32_t u1 = static_cast<uint32_t>((w40 >> 6) & 31ull);
  const uint32_t u2 = static_cast<uint32_t>((w40 >> 11) & 31ull);
  const uint32_t u3 = static_cast<uint32_t>((w40 >> 16) & 31ull);
  const uint32_t u4 = static_cast<uint32_t>((w40 >> 21) & 31ull);
  const uint32_t u5 = static_cast<uint32_t>((w40 >> 26) & 31ull);
  const uint32_t u6 = static_cast<uint32_t>((w40 >> 31) & 31ull);
  const uint32_t par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u;
  const uint32_t u7 = (static_cast<uint32_t>((w40 >> 36) & 15ull) << 1) | par;
  const int bank = (state << 1) | c;
  uint32_t w[8];
  bank_b5_u32x8(bank, w);
  m_lo4 = lut4_b5_words(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], u0, u1, u2, u3);
  m_hi4 = lut4_b5_words(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], u4, u5, u6, u7);
  state = static_cast<int>((u0 & 1u) | ((u1 & 1u) << 1));
}

// ============================================================================================================
// Orthonormal R_64 Transform (Non-contracted IEEE-754 order on CUDA for strict CPU/GPU bit parity)
// ============================================================================================================

VTQ_HD inline void fwht64_inplace(float v[64]) {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int stride = 1; stride < 64; stride <<= 1) {
    const int step = stride << 1;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int base = 0; base < 64; base += step) {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
      for (int i = 0; i < stride; ++i) {
        const float a = v[base + i];
        const float b = v[base + i + stride];
#if defined(__CUDA_ARCH__)
        v[base + i] = __fadd_rn(a, b);
        v[base + i + stride] = __fsub_rn(a, b);
#else
        v[base + i] = a + b;
        v[base + i + stride] = a - b;
#endif
      }
    }
  }
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int i = 0; i < 64; ++i) {
#if defined(__CUDA_ARCH__)
    v[i] = __fmul_rn(v[i], kInvSqrt64);
#else
    v[i] *= kInvSqrt64;
#endif
  }
}

VTQ_HD inline void apply_sign64_inplace(float v[64]) {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int w = 0; w < 2; ++w) {
    const uint32_t mask = sign64_word(w);
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int b = 0; b < 32; ++b) {
      if ((mask >> b) & 1u) v[w * 32 + b] = -v[w * 32 + b];
    }
  }
}

VTQ_HD inline void rot128_2x64_fwd(float v[128]) {
  apply_sign64_inplace(&v[0]);
  fwht64_inplace(&v[0]);
  apply_sign64_inplace(&v[64]);
  fwht64_inplace(&v[64]);
}

VTQ_HD inline void rot128_2x64_inv(float v[128]) {
  fwht64_inplace(&v[0]);
  apply_sign64_inplace(&v[0]);
  fwht64_inplace(&v[64]);
  apply_sign64_inplace(&v[64]);
}

#if defined(__CUDACC__)
// 100%-in-register Half-Warp Dual-Block R_64 transform (1 warp = 2 x 64 = 128 elements in 4 shuffles!)
__device__ __forceinline__ void rot128_2x64_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
#if defined(__CUDA_ARCH__)
  const int sub16 = lane & 15;
  const uint32_t sm = (sign64_word(sub16 >> 3) >> ((sub16 & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1);
  const float a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
  v0 = __fadd_rn(a0, a2);
  v1 = __fadd_rn(a1, a3);
  v2 = __fsub_rn(a0, a2);
  v3 = __fsub_rn(a1, a3);

#pragma unroll
  for (int mask = 1; mask <= 8; mask <<= 1) {
    const bool hi = (sub16 & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
    v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
    v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
    v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
  }
  v0 *= kInvSqrt64;
  v1 *= kInvSqrt64;
  v2 *= kInvSqrt64;
  v3 *= kInvSqrt64;
#else
  (void)v0; (void)v1; (void)v2; (void)v3; (void)lane;
#endif
}
#endif

// ============================================================================================================
// Layer 1: Canonical 128-Element Row-Major Block Decoders (GGUF disk/slice contract, types 64..69)
// ============================================================================================================

template <int TYPE>
VTQ_HD inline void decode_slice_canonical(const uint8_t* pay, int q, uint32_t (&mw)[8]) {
  int state = 0;
  if constexpr (TYPE == kVTQ_T2) {
    const uint8_t* sp = pay + q * 8;
    for (int st = 0; st < 4; ++st) decode_step_t2(rd_u16_le(sp + 2 * st), state, mw[2 * st], mw[2 * st + 1]);
  } else if constexpr (TYPE == kVTQ_T2P5) {
    const uint8_t* sp = pay + q * 8;
    const uint16_t hi16 = rd_u16_le(pay + 32 + q * 2);
    for (int st = 0; st < 4; ++st)
      decode_step_t2p5(rd_u16_le(sp + 2 * st), (hi16 >> (4 * st)) & 0xFu, state, mw[2 * st], mw[2 * st + 1]);
  } else if constexpr (TYPE == kVTQ_T3) {
    const uint8_t* sp = pay + q * 8;
    const uint32_t hi32 = rd_u32_le(pay + 32 + q * 4);
    for (int st = 0; st < 4; ++st) {
      const uint32_t w24 = static_cast<uint32_t>(rd_u16_le(sp + 2 * st)) | (((hi32 >> (8 * st)) & 0xFFu) << 16);
      decode_step_t3(w24, state, mw[2 * st], mw[2 * st + 1]);
    }
  } else if constexpr (TYPE == kVTQ_T3P5) {
    const uint8_t* sp = pay + q * 8;
    const uint32_t mid32 = rd_u32_le(pay + 32 + q * 4);
    const uint16_t hi16 = rd_u16_le(pay + 48 + q * 2);
    for (int st = 0; st < 4; ++st) {
      const uint32_t w24 = static_cast<uint32_t>(rd_u16_le(sp + 2 * st)) | (((mid32 >> (8 * st)) & 0xFFu) << 16);
      decode_step_t3p5(w24, (hi16 >> (4 * st)) & 0xFu, state, mw[2 * st], mw[2 * st + 1]);
    }
  } else if constexpr (TYPE == kVTQ_T4) {
    const uint8_t* sp = pay + q * 16;
    for (int st = 0; st < 4; ++st) decode_step_t4(rd_u32_le(sp + 4 * st), state, mw[2 * st], mw[2 * st + 1]);
  } else {
    const uint8_t* sp = pay + q * 16;
    const uint32_t hi32 = rd_u32_le(pay + 64 + q * 4);
    for (int st = 0; st < 4; ++st)
      decode_step_t5(rd_u32_le(sp + 4 * st), (hi32 >> (8 * st)) & 0xFFu, state, mw[2 * st], mw[2 * st + 1]);
  }
}

template <int TYPE>
VTQ_HD inline void decode_block_rot(const uint8_t* blk, float y_rot[128]) {
  const float d = f16_to_f32(rd_u16_le(blk));
  const uint8_t* pay = blk + 2;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int q = 0; q < 4; ++q) {
    uint32_t mw[8];
    decode_slice_canonical<TYPE>(pay, q, mw);
    for (int st = 0; st < 4; ++st) {
      const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
      float flo[4], fhi[4];
      bytes4_to_f32x4(mw[2 * st], flo);
      bytes4_to_f32x4(mw[2 * st + 1], fhi);
      for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__)
        y_rot[col + k]     = __fmul_rn(flo[k], d);
        y_rot[col + 4 + k] = __fmul_rn(fhi[k], d);
#else
        y_rot[col + k]     = flo[k] * d;
        y_rot[col + 4 + k] = fhi[k] * d;
#endif
      }
    }
  }
}

template <int TYPE>
VTQ_HD inline void dequant_block(const uint8_t* blk, float y[128]) {
  decode_block_rot<TYPE>(blk, y);
  rot128_2x64_inv(y);
}

inline void dequant_block_vtq_t2(const uint8_t* blk, float* y)   { dequant_block<kVTQ_T2>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_vtq_t2p5(const uint8_t* blk, float* y) { dequant_block<kVTQ_T2P5>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_vtq_t3(const uint8_t* blk, float* y)   { dequant_block<kVTQ_T3>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_vtq_t3p5(const uint8_t* blk, float* y) { dequant_block<kVTQ_T3P5>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_vtq_t4(const uint8_t* blk, float* y)   { dequant_block<kVTQ_T4>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_vtq_t5(const uint8_t* blk, float* y)   { dequant_block<kVTQ_T5>(blk, reinterpret_cast<float (&)[128]>(*y)); }

// ============================================================================================================
// Layer 2: O(1) Pure-Memcpy Canonical <-> Pre-Swizzled [M=8 x K=128] Volta Quadpair Super-Tile Swizzler!
// Zero extra bytes when M % 8 == 0! (Exactly identical matrix byte footprint as canonical GGUF!)
// ============================================================================================================

template <int TYPE>
inline void pack_vtq_matrix_qp_t(const uint8_t* src, int64_t src_row_stride, uint8_t* dst, int M, int nb) {
  static_assert(TYPE >= kVTQ_T2 && TYPE <= kVTQ_T5, "Invalid VTQ type");
  constexpr int BB = Traits<TYPE>::kBlockBytes;
  constexpr int TB = Traits<TYPE>::kTileBytes;
  const int m_tiles = M >> 3;
  const int64_t tile_row_bytes = static_cast<int64_t>(nb) * TB;

  for (int mt = 0; mt < m_tiles; ++mt) {
    for (int b = 0; b < nb; ++b) {
      uint8_t* td = dst + static_cast<int64_t>(mt) * tile_row_bytes + static_cast<int64_t>(b) * TB;
      // 1) 16B Scale Plane: 8 x fp16 d[j]
      for (int j = 0; j < 8; ++j) {
        const uint8_t* sb = src + static_cast<int64_t>(mt * 8 + j) * src_row_stride + static_cast<int64_t>(b) * BB;
        std::memcpy(td + 2 * j, sb, 2);
      }
      // 2) 64B-aligned Coalesced Warp Payload Planes indexed by lane 0..31:
      uint8_t* pay_d = td + 16;
      for (int lane = 0; lane < 32; ++lane) {
        const int j = lane_row(lane);
        const int q = lane_quadpair(lane);
        const uint8_t* pay_s = src + static_cast<int64_t>(mt * 8 + j) * src_row_stride + static_cast<int64_t>(b) * BB + 2;
        if constexpr (TYPE == kVTQ_T2) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
        } else if constexpr (TYPE == kVTQ_T2P5) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
          std::memcpy(pay_d + 256 + lane * 2, pay_s + 32 + q * 2, 2);
        } else if constexpr (TYPE == kVTQ_T3) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
          std::memcpy(pay_d + 256 + lane * 4, pay_s + 32 + q * 4, 4);
        } else if constexpr (TYPE == kVTQ_T3P5) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
          std::memcpy(pay_d + 256 + lane * 4, pay_s + 32 + q * 4, 4);
          std::memcpy(pay_d + 384 + lane * 2, pay_s + 48 + q * 2, 2);
        } else if constexpr (TYPE == kVTQ_T4) {
          std::memcpy(pay_d + lane * 16, pay_s + q * 16, 16);
        } else {
          std::memcpy(pay_d + lane * 16, pay_s + q * 16, 16);
          std::memcpy(pay_d + 512 + lane * 4, pay_s + 64 + q * 4, 4);
        }
      }
    }
  }
  // If M has tail rows (M % 8 != 0), keep tail rows in canonical row-major right after m_tiles * tile_row_bytes:
  const int r_tail = m_tiles * 8;
  if (r_tail < M) {
    const int64_t row_b = static_cast<int64_t>(nb) * BB;
    uint8_t* tail_dst = dst + static_cast<int64_t>(m_tiles) * tile_row_bytes;
    for (int r = r_tail; r < M; ++r) {
      std::memcpy(tail_dst + static_cast<int64_t>(r - r_tail) * row_b, src + static_cast<int64_t>(r) * src_row_stride, static_cast<size_t>(row_b));
    }
  }
}

template <int TYPE>
inline void unpack_vtq_row_qp_t(const uint8_t* mat, int M, int nb, int r, uint8_t* dst_row) {
  constexpr int BB = Traits<TYPE>::kBlockBytes;
  constexpr int TB = Traits<TYPE>::kTileBytes;
  const int m_tiles = M >> 3;
  const int64_t tile_row_bytes = static_cast<int64_t>(nb) * TB;
  if (r >= m_tiles * 8) {
    const int64_t row_b = static_cast<int64_t>(nb) * BB;
    const uint8_t* tail_src = mat + static_cast<int64_t>(m_tiles) * tile_row_bytes + static_cast<int64_t>(r - m_tiles * 8) * row_b;
    std::memcpy(dst_row, tail_src, static_cast<size_t>(row_b));
    return;
  }
  const int mt = r >> 3;
  const int j  = r & 7;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* ts = mat + static_cast<int64_t>(mt) * tile_row_bytes + static_cast<int64_t>(b) * TB;
    uint8_t* db = dst_row + static_cast<int64_t>(b) * BB;
    std::memcpy(db, ts + 2 * j, 2);
    const uint8_t* pay_s = ts + 16;
    uint8_t* pay_d = db + 2;
    for (int q = 0; q < 4; ++q) {
      const int lane = make_lane(j, q);
      if constexpr (TYPE == kVTQ_T2) {
        std::memcpy(pay_d + q * 8, pay_s + lane * 8, 8);
      } else if constexpr (TYPE == kVTQ_T2P5) {
        std::memcpy(pay_d + q * 8, pay_s + lane * 8, 8);
        std::memcpy(pay_d + 32 + q * 2, pay_s + 256 + lane * 2, 2);
      } else if constexpr (TYPE == kVTQ_T3) {
        std::memcpy(pay_d + q * 8, pay_s + lane * 8, 8);
        std::memcpy(pay_d + 32 + q * 4, pay_s + 256 + lane * 4, 4);
      } else if constexpr (TYPE == kVTQ_T3P5) {
        std::memcpy(pay_d + q * 8, pay_s + lane * 8, 8);
        std::memcpy(pay_d + 32 + q * 4, pay_s + 256 + lane * 4, 4);
        std::memcpy(pay_d + 48 + q * 2, pay_s + 384 + lane * 2, 2);
      } else if constexpr (TYPE == kVTQ_T4) {
        std::memcpy(pay_d + q * 16, pay_s + lane * 16, 16);
      } else {
        std::memcpy(pay_d + q * 16, pay_s + lane * 16, 16);
        std::memcpy(pay_d + 64 + q * 4, pay_s + 512 + lane * 4, 4);
      }
    }
  }
}

inline void pack_vtq_matrix_qp(int type, const uint8_t* src, int64_t src_row_stride, uint8_t* dst, int M, int nb) {
  switch (type) {
    case kVTQ_T2:   pack_vtq_matrix_qp_t<kVTQ_T2>(src, src_row_stride, dst, M, nb); break;
    case kVTQ_T2P5: pack_vtq_matrix_qp_t<kVTQ_T2P5>(src, src_row_stride, dst, M, nb); break;
    case kVTQ_T3:   pack_vtq_matrix_qp_t<kVTQ_T3>(src, src_row_stride, dst, M, nb); break;
    case kVTQ_T3P5: pack_vtq_matrix_qp_t<kVTQ_T3P5>(src, src_row_stride, dst, M, nb); break;
    case kVTQ_T4:   pack_vtq_matrix_qp_t<kVTQ_T4>(src, src_row_stride, dst, M, nb); break;
    case kVTQ_T5:   pack_vtq_matrix_qp_t<kVTQ_T5>(src, src_row_stride, dst, M, nb); break;
    default: break;
  }
}

inline void unpack_vtq_row_qp(int type, const uint8_t* mat, int M, int nb, int r, uint8_t* dst_row) {
  switch (type) {
    case kVTQ_T2:   unpack_vtq_row_qp_t<kVTQ_T2>(mat, M, nb, r, dst_row); break;
    case kVTQ_T2P5: unpack_vtq_row_qp_t<kVTQ_T2P5>(mat, M, nb, r, dst_row); break;
    case kVTQ_T3:   unpack_vtq_row_qp_t<kVTQ_T3>(mat, M, nb, r, dst_row); break;
    case kVTQ_T3P5: unpack_vtq_row_qp_t<kVTQ_T3P5>(mat, M, nb, r, dst_row); break;
    case kVTQ_T4:   unpack_vtq_row_qp_t<kVTQ_T4>(mat, M, nb, r, dst_row); break;
    case kVTQ_T5:   unpack_vtq_row_qp_t<kVTQ_T5>(mat, M, nb, r, dst_row); break;
    default: break;
  }
}

#if defined(__CUDACC__)
// ============================================================================================================
// Device Coalesced Super-Tile Loader & Direct-Register Lane Decoder (ZERO SMEM, ZERO __syncwarp!)
// ============================================================================================================

template <bool STREAM_CS>
__device__ __forceinline__ uint32_t vtq_ld32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  if constexpr (STREAM_CS) {
    uint32_t v;
    asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
  } else {
    return __ldg(p);
  }
#else
  return *p;
#endif
}

template <bool STREAM_CS>
__device__ __forceinline__ uint2 vtq_ld64(const uint2* p) {
#if defined(__CUDA_ARCH__)
  if constexpr (STREAM_CS) {
    uint2 v;
    asm("ld.global.cs.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
  } else {
    return __ldg(p);
  }
#else
  return *p;
#endif
}

template <bool STREAM_CS>
__device__ __forceinline__ uint4 vtq_ld128(const uint4* p) {
#if defined(__CUDA_ARCH__)
  if constexpr (STREAM_CS) {
    uint4 v;
    asm("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
  } else {
    return __ldg(p);
  }
#else
  return *p;
#endif
}

// ============================================================================================================
// VTQ v3 Zero-SHFL, Zero-SEL, Zero-Stack 128-Byte Conflict-Free SMEM Symmetric Codebook (Volta sm_70):
//   - Exploits exact 256-reflection symmetry: M[2*s + 1, (2^B - 1) - u] == 256 - M[2*s, u].
//   - 4 even states x 8 uint32_t words = 128 Bytes = 32 x 4B SMEM banks:
//       state 0 -> banks [0..7], state 1 -> banks [8..15], state 2 -> banks [16..23], state 3 -> banks [24..31].
//     100% disjoint SMEM banks across all 4 states -> ZERO bank conflicts + hardware multicast LDS.128!
//   - Step 0 uses compile-time constant state = 0 (0 LDS, 0 SHFL, 0 SEL!).
//   - Guarantees STACK:0 LOCAL:0 even at __launch_bounds__(256, 6) (<= 40 regs) and (256, 3) (<= 80 regs)!
// ============================================================================================================
struct alignas(16) VtqSmemCb {
  uint4 b5[4][2];   // 128 B: banks 0..31 disjoint across state 0..3!
  uint4 b4[4];      //  64 B: banks 0..15 disjoint across state 0..3!
  uint2 b3[4];      //  32 B: banks 0..7  disjoint across state 0..3!
  uint32_t b2[4];   //  16 B: banks 0..3  disjoint across state 0..3!
};

__device__ __forceinline__ void init_vtq_smem_cb(VtqSmemCb& sm, int tid) {
#if defined(__CUDA_ARCH__)
  if (tid < 32) {
    const int s = tid >> 3;
    const int k = tid & 7;
    reinterpret_cast<uint32_t*>(&sm.b5[0][0])[tid] = kVtqDevB5[s * 2][k];
    if (tid < 16) {
      reinterpret_cast<uint32_t*>(&sm.b4[0])[tid] = kVtqDevB4[(tid >> 2) * 2][tid & 3];
    }
    if (tid < 8) {
      reinterpret_cast<uint32_t*>(&sm.b3[0])[tid] = kVtqDevB3[(tid >> 1) * 2][tid & 1];
    }
    if (tid < 4) {
      sm.b2[tid] = kVtqDevB2[tid * 2];
    }
  }
#else
  (void)sm; (void)tid;
#endif
}

template <int TYPE>
struct VtqWarpCb {
  const VtqSmemCb* sm = nullptr;
  __device__ __forceinline__ void init(int /*lane*/, const VtqSmemCb* p = nullptr) { sm = p; }
};

template <bool STEP0>
__device__ __forceinline__ uint32_t even_b2_sm(int st, const VtqSmemCb* sm) {
  if constexpr (STEP0) return 0xA4876C46u;
#if defined(__CUDA_ARCH__)
  if (sm) return sm->b2[st & 3];
  return kVtqDevB2[(st & 3) * 2];
#else
  (void)sm; return kVtqHostB2[(st & 3) * 2];
#endif
}

template <bool STEP0>
__device__ __forceinline__ void even_b3_sm(int st, const VtqSmemCb* sm, uint32_t& lo, uint32_t& hi) {
  if constexpr (STEP0) {
    lo = 0x75665335u; hi = 0xB9A39284u;
  } else {
#if defined(__CUDA_ARCH__)
    if (sm) {
      const uint2 v = sm->b3[st & 3];
      lo = v.x; hi = v.y;
    } else {
      lo = kVtqDevB3[(st & 3) * 2][0]; hi = kVtqDevB3[(st & 3) * 2][1];
    }
#else
    (void)sm; lo = kVtqHostB3[(st & 3) * 2][0]; hi = kVtqHostB3[(st & 3) * 2][1];
#endif
  }
}

template <bool STEP0>
__device__ __forceinline__ void even_b4_sm(int st, const VtqSmemCb* sm,
                                           uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
  if constexpr (STEP0) {
    w0 = 0x5B504129u; w1 = 0x7B746C64u; w2 = 0x98908982u; w3 = 0xC8B7ABA1u;
  } else {
#if defined(__CUDA_ARCH__)
    if (sm) {
      const uint4 v = sm->b4[st & 3];
      w0 = v.x; w1 = v.y; w2 = v.z; w3 = v.w;
    } else {
      const int eb = (st & 3) * 2;
      w0 = kVtqDevB4[eb][0]; w1 = kVtqDevB4[eb][1]; w2 = kVtqDevB4[eb][2]; w3 = kVtqDevB4[eb][3];
    }
#else
    (void)sm;
    const int eb = (st & 3) * 2;
    w0 = kVtqHostB4[eb][0]; w1 = kVtqHostB4[eb][1]; w2 = kVtqHostB4[eb][2]; w3 = kVtqHostB4[eb][3];
#endif
  }
}

template <bool STEP0>
__device__ __forceinline__ void even_b5_sm(int st, const VtqSmemCb* sm,
                                           uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
                                           uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7) {
  if constexpr (STEP0) {
    w0 = 0x483F3421u; w1 = 0x5F5A554Fu; w2 = 0x6F6B6763u; w3 = 0x7D7A7673u;
    w4 = 0x8B888481u; w5 = 0x9B97938Fu; w6 = 0xAEA8A39Fu; w7 = 0xD3C6BCB5u;
  } else {
#if defined(__CUDA_ARCH__)
    if (sm) {
      const uint4 v0 = sm->b5[st & 3][0];
      const uint4 v1 = sm->b5[st & 3][1];
      w0 = v0.x; w1 = v0.y; w2 = v0.z; w3 = v0.w;
      w4 = v1.x; w5 = v1.y; w6 = v1.z; w7 = v1.w;
    } else {
      const int eb = (st & 3) * 2;
      w0 = kVtqDevB5[eb][0]; w1 = kVtqDevB5[eb][1]; w2 = kVtqDevB5[eb][2]; w3 = kVtqDevB5[eb][3];
      w4 = kVtqDevB5[eb][4]; w5 = kVtqDevB5[eb][5]; w6 = kVtqDevB5[eb][6]; w7 = kVtqDevB5[eb][7];
    }
#else
    (void)sm;
    const int eb = (st & 3) * 2;
    w0 = kVtqHostB5[eb][0]; w1 = kVtqHostB5[eb][1]; w2 = kVtqHostB5[eb][2]; w3 = kVtqHostB5[eb][3];
    w4 = kVtqHostB5[eb][4]; w5 = kVtqHostB5[eb][5]; w6 = kVtqHostB5[eb][6]; w7 = kVtqHostB5[eb][7];
#endif
  }
}

template <bool STEP0>
__device__ __forceinline__ void decode_step_t2_sym(uint16_t raw16, int& state, const VtqSmemCb* sm, uint32_t& m_lo4, uint32_t& m_hi4) {
  const bool c = (raw16 & 1u) != 0u;
  const int next_st = static_cast<int>(((raw16 >> 1) & 1u) | (((raw16 >> 3) & 1u) << 1));
  const uint32_t w = c ? ~static_cast<uint32_t>(raw16) : static_cast<uint32_t>(raw16);
  const uint32_t u0 = (w >> 1) & 3u, u1 = (w >> 3) & 3u, u2 = (w >> 5) & 3u, u3 = (w >> 7) & 3u;
  const uint32_t u4 = (w >> 9) & 3u, u5 = (w >> 11) & 3u, u6 = (w >> 13) & 3u;
  const uint32_t u7 = (((w >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
  const uint32_t t = even_b2_sm<STEP0>(state, sm);
  uint32_t lo = lut4_b2_word(t, u0, u1, u2, u3);
  uint32_t hi = lut4_b2_word(t, u4, u5, u6, u7);
  if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
  m_lo4 = lo; m_hi4 = hi; state = next_st;
}

template <bool STEP0>
__device__ __forceinline__ void decode_step_t2p5_sym(uint16_t base16, uint32_t hi4, int& state, const VtqSmemCb* sm, uint32_t& m_lo4, uint32_t& m_hi4) {
  const bool c = (base16 & 1u) != 0u;
  const int next_st = static_cast<int>(((base16 >> 1) & 1u) | (((base16 >> 3) & 1u) << 1));
  const uint32_t b = c ? ~static_cast<uint32_t>(base16) : static_cast<uint32_t>(base16);
  const uint32_t h = c ? ~hi4 : hi4;
  const uint32_t u0 = ((b >> 1) & 3u) | ((h & 1u) << 2);
  const uint32_t u1 = ((b >> 3) & 3u) | (((h >> 1) & 1u) << 2);
  const uint32_t u2 = ((b >> 5) & 3u) | (((h >> 2) & 1u) << 2);
  const uint32_t u3 = ((b >> 7) & 3u) | (((h >> 3) & 1u) << 2);
  const uint32_t u4 = (b >> 9) & 3u, u5 = (b >> 11) & 3u, u6 = (b >> 13) & 3u;
  const uint32_t u7 = (((b >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
  uint32_t t3_lo, t3_hi;
  even_b3_sm<STEP0>(state, sm, t3_lo, t3_hi);
  const uint32_t t2 = even_b2_sm<STEP0>(state, sm);
  uint32_t lo = lut4_b3_words(t3_lo, t3_hi, u0, u1, u2, u3);
  uint32_t hi = lut4_b2_word(t2, u4, u5, u6, u7);
  if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
  m_lo4 = lo; m_hi4 = hi; state = next_st;
}

template <bool STEP0>
__device__ __forceinline__ void decode_step_t3_sym(uint32_t raw24, int& state, const VtqSmemCb* sm, uint32_t& m_lo4, uint32_t& m_hi4) {
  const bool c = (raw24 & 1u) != 0u;
  const int next_st = static_cast<int>(((raw24 >> 1) & 1u) | (((raw24 >> 4) & 1u) << 1));
  const uint32_t w = c ? ~raw24 : raw24;
  const uint32_t u0 = (w >> 1) & 7u,  u1 = (w >> 4) & 7u,  u2 = (w >> 7) & 7u,  u3 = (w >> 10) & 7u;
  const uint32_t u4 = (w >> 13) & 7u, u5 = (w >> 16) & 7u, u6 = (w >> 19) & 7u;
  const uint32_t u7 = (((w >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
  uint32_t t3_lo, t3_hi;
  even_b3_sm<STEP0>(state, sm, t3_lo, t3_hi);
  uint32_t lo = lut4_b3_words(t3_lo, t3_hi, u0, u1, u2, u3);
  uint32_t hi = lut4_b3_words(t3_lo, t3_hi, u4, u5, u6, u7);
  if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
  m_lo4 = lo; m_hi4 = hi; state = next_st;
}

template <bool STEP0>
__device__ __forceinline__ void decode_step_t3p5_sym(uint32_t base24, uint32_t hi4, int& state, const VtqSmemCb* sm, uint32_t& m_lo4, uint32_t& m_hi4) {
  const bool c = (base24 & 1u) != 0u;
  const int next_st = static_cast<int>(((base24 >> 1) & 1u) | (((base24 >> 4) & 1u) << 1));
  const uint32_t b = c ? ~base24 : base24;
  const uint32_t h = c ? ~hi4 : hi4;
  const uint32_t u0 = ((b >> 1) & 7u)  | ((h & 1u) << 3);
  const uint32_t u1 = ((b >> 4) & 7u)  | (((h >> 1) & 1u) << 3);
  const uint32_t u2 = ((b >> 7) & 7u)  | (((h >> 2) & 1u) << 3);
  const uint32_t u3 = ((b >> 10) & 7u) | (((h >> 3) & 1u) << 3);
  const uint32_t u4 = (b >> 13) & 7u, u5 = (b >> 16) & 7u, u6 = (b >> 19) & 7u;
  const uint32_t u7 = (((b >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
  uint32_t w0, w1, w2, w3, t3_lo, t3_hi;
  even_b4_sm<STEP0>(state, sm, w0, w1, w2, w3);
  even_b3_sm<STEP0>(state, sm, t3_lo, t3_hi);
  uint32_t lo = lut4_b4_words(w0, w1, w2, w3, u0, u1, u2, u3);
  uint32_t hi = lut4_b3_words(t3_lo, t3_hi, u4, u5, u6, u7);
  if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
  m_lo4 = lo; m_hi4 = hi; state = next_st;
}

template <bool STEP0>
__device__ __forceinline__ void decode_step_t4_sym(uint32_t raw32, int& state, const VtqSmemCb* sm, uint32_t& m_lo4, uint32_t& m_hi4) {
  const bool c = (raw32 & 1u) != 0u;
  const int next_st = static_cast<int>(((raw32 >> 1) & 1u) | (((raw32 >> 5) & 1u) << 1));
  const uint32_t w = c ? ~raw32 : raw32;
  const uint32_t u0 = (w >> 1) & 15u,  u1 = (w >> 5) & 15u,  u2 = (w >> 9) & 15u,  u3 = (w >> 13) & 15u;
  const uint32_t u4 = (w >> 17) & 15u, u5 = (w >> 21) & 15u, u6 = (w >> 25) & 15u;
  const uint32_t u7 = (((w >> 29) & 7u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
  uint32_t w0, w1, w2, w3;
  even_b4_sm<STEP0>(state, sm, w0, w1, w2, w3);
  uint32_t lo = lut4_b4_words(w0, w1, w2, w3, u0, u1, u2, u3);
  uint32_t hi = lut4_b4_words(w0, w1, w2, w3, u4, u5, u6, u7);
  if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
  m_lo4 = lo; m_hi4 = hi; state = next_st;
}

template <bool STEP0>
__device__ __forceinline__ void decode_step_t5_sym(uint32_t lo32, uint32_t hi8, int& state, const VtqSmemCb* sm, uint32_t& m_lo4, uint32_t& m_hi4) {
  const bool c = (lo32 & 1u) != 0u;
  const int next_st = static_cast<int>(((lo32 >> 1) & 1u) | (((lo32 >> 6) & 1u) << 1));
  const uint32_t lo_w = c ? ~lo32 : lo32;
  const uint32_t hi_w = c ? ~hi8  : hi8;
  const uint32_t u0 = (lo_w >> 1)  & 31u;
  const uint32_t u1 = (lo_w >> 6)  & 31u;
  const uint32_t u2 = (lo_w >> 11) & 31u;
  const uint32_t u3 = (lo_w >> 16) & 31u;
  const uint32_t u4 = (lo_w >> 21) & 31u;
  const uint32_t u5 = (lo_w >> 26) & 31u;
  const uint32_t u6 = ((lo_w >> 31) | (hi_w << 1)) & 31u;
  const uint32_t u7 = (((hi_w >> 4) & 15u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
  uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
  even_b5_sm<STEP0>(state, sm, w0, w1, w2, w3, w4, w5, w6, w7);
  uint32_t lo = lut4_b5_words(w0, w1, w2, w3, w4, w5, w6, w7, u0, u1, u2, u3);
  uint32_t hi = lut4_b5_words(w0, w1, w2, w3, w4, w5, w6, w7, u4, u5, u6, u7);
  if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
  m_lo4 = lo; m_hi4 = hi; state = next_st;
}

template <int TYPE, bool STREAM_CS = true>
__device__ __forceinline__ void vtq_load_decode_lane_qp(
    const uint8_t* tile_ptr, int lane, const VtqWarpCb<TYPE>& cb, float& d_row_j, uint32_t (&mw)[8]) {
  const int j = lane_row(lane);
  d_row_j = f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile_ptr) + j));
  const uint8_t* pay = tile_ptr + 16;
  const VtqSmemCb* sm = cb.sm;
  int state = 0;

  if constexpr (TYPE == kVTQ_T2) {
    const uint2 u = vtq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(pay) + lane);
    decode_step_t2_sym<true>(static_cast<uint16_t>(u.x & 0xFFFFu),  state, sm, mw[0], mw[1]);
    decode_step_t2_sym<false>(static_cast<uint16_t>(u.x >> 16),     state, sm, mw[2], mw[3]);
    decode_step_t2_sym<false>(static_cast<uint16_t>(u.y & 0xFFFFu), state, sm, mw[4], mw[5]);
    decode_step_t2_sym<false>(static_cast<uint16_t>(u.y >> 16),     state, sm, mw[6], mw[7]);
  } else if constexpr (TYPE == kVTQ_T2P5) {
    const uint2 u = vtq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(pay) + lane);
    const uint16_t hi16 = __ldg(reinterpret_cast<const uint16_t*>(pay + 256) + lane);
    decode_step_t2p5_sym<true>(static_cast<uint16_t>(u.x & 0xFFFFu),  (hi16 >> 0)  & 0xFu, state, sm, mw[0], mw[1]);
    decode_step_t2p5_sym<false>(static_cast<uint16_t>(u.x >> 16),     (hi16 >> 4)  & 0xFu, state, sm, mw[2], mw[3]);
    decode_step_t2p5_sym<false>(static_cast<uint16_t>(u.y & 0xFFFFu), (hi16 >> 8)  & 0xFu, state, sm, mw[4], mw[5]);
    decode_step_t2p5_sym<false>(static_cast<uint16_t>(u.y >> 16),     (hi16 >> 12) & 0xFu, state, sm, mw[6], mw[7]);
  } else if constexpr (TYPE == kVTQ_T3) {
    const uint2 u = vtq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(pay) + lane);
    const uint32_t hi32 = vtq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(pay + 256) + lane);
    decode_step_t3_sym<true>((u.x & 0xFFFFu)  | ((hi32 & 0xFFu) << 16),         state, sm, mw[0], mw[1]);
    decode_step_t3_sym<false>((u.x >> 16)     | (((hi32 >> 8) & 0xFFu) << 16),  state, sm, mw[2], mw[3]);
    decode_step_t3_sym<false>((u.y & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16), state, sm, mw[4], mw[5]);
    decode_step_t3_sym<false>((u.y >> 16)     | (((hi32 >> 24) & 0xFFu) << 16), state, sm, mw[6], mw[7]);
  } else if constexpr (TYPE == kVTQ_T3P5) {
    const uint2 u = vtq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(pay) + lane);
    const uint32_t mid32 = vtq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(pay + 256) + lane);
    const uint16_t hi16  = __ldg(reinterpret_cast<const uint16_t*>(pay + 384) + lane);
    decode_step_t3p5_sym<true>((u.x & 0xFFFFu)  | ((mid32 & 0xFFu) << 16),         (hi16 >> 0)  & 0xFu, state, sm, mw[0], mw[1]);
    decode_step_t3p5_sym<false>((u.x >> 16)     | (((mid32 >> 8) & 0xFFu) << 16),  (hi16 >> 4)  & 0xFu, state, sm, mw[2], mw[3]);
    decode_step_t3p5_sym<false>((u.y & 0xFFFFu) | (((mid32 >> 16) & 0xFFu) << 16), (hi16 >> 8)  & 0xFu, state, sm, mw[4], mw[5]);
    decode_step_t3p5_sym<false>((u.y >> 16)     | (((mid32 >> 24) & 0xFFu) << 16), (hi16 >> 12) & 0xFu, state, sm, mw[6], mw[7]);
  } else if constexpr (TYPE == kVTQ_T4) {
    const uint4 u = vtq_ld128<STREAM_CS>(reinterpret_cast<const uint4*>(pay) + lane);
    decode_step_t4_sym<true>(u.x,  state, sm, mw[0], mw[1]);
    decode_step_t4_sym<false>(u.y, state, sm, mw[2], mw[3]);
    decode_step_t4_sym<false>(u.z, state, sm, mw[4], mw[5]);
    decode_step_t4_sym<false>(u.w, state, sm, mw[6], mw[7]);
  } else {
    const uint4 u = vtq_ld128<STREAM_CS>(reinterpret_cast<const uint4*>(pay) + lane);
    const uint32_t hi32 = vtq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(pay + 512) + lane);
    decode_step_t5_sym<true>(u.x,  (hi32 >> 0)  & 0xFFu, state, sm, mw[0], mw[1]);
    decode_step_t5_sym<false>(u.y, (hi32 >> 8)  & 0xFFu, state, sm, mw[2], mw[3]);
    decode_step_t5_sym<false>(u.z, (hi32 >> 16) & 0xFFu, state, sm, mw[4], mw[5]);
    decode_step_t5_sym<false>(u.w, (hi32 >> 24) & 0xFFu, state, sm, mw[6], mw[7]);
  }
}

template <int TYPE, bool STREAM_CS = true>
__device__ __forceinline__ void vtq_load_decode_lane_qp(
    const uint8_t* tile_ptr, int lane, float& d_row_j, uint32_t (&mw)[8]) {
  VtqWarpCb<TYPE> cb;
  cb.init(lane);
  vtq_load_decode_lane_qp<TYPE, STREAM_CS>(tile_ptr, lane, cb, d_row_j, mw);
}

// ============================================================================================================
// VTQ v4 32-Bank-Replicated 4-State Packed SMEM LUT (VtqSmemLut<TYPE>, 512 B .. 4 KB):
//   - sm_tab[u][lane] holds all 4 even states packed as [B_M[6,u], B_M[4,u], B_M[2,u], B_M[0,u]].
//   - Thread `lane` ALWAYS accesses SMEM bank `lane` -> 100.00% ZERO BANK CONFLICTS for any divergent `u`!
//   - 4 direct LDS.U32 + 3 PRMT per 4 weights (ZERO w0..w7 registers, ZERO m8/m16 mask ops, ZERO LDC, STACK:0)!
//   - Cuts Volta sm_70 SASS instructions per tile by 4.4x (662 -> ~150)!
// ============================================================================================================
static __device__ __constant__ uint32_t kVtqPkEvenB2[4] = {
    0x2F373F46u, 0x6366696Cu, 0x89888787u, 0xB3AEA9A4u
};
static __device__ __constant__ uint32_t kVtqPkEvenB3[8] = {
    0x1A242D35u, 0x43494E53u, 0x5C606366u, 0x71737475u,
    0x85848484u, 0x99979492u, 0xAFABA7A3u, 0xCEC6C0B9u
};
static __device__ __constant__ uint32_t kVtqPkEvenB4[16] = {
    0x0C172029u, 0x2C343B41u, 0x3F454A50u, 0x4E52575Bu,
    0x5A5E6164u, 0x65686A6Cu, 0x6F717274u, 0x797A7A7Bu,
    0x82828282u, 0x8C8B8A89u, 0x95949290u, 0xA09D9B98u,
    0xACA8A4A1u, 0xB9B4AFABu, 0xC9C3BDB7u, 0xE1D8D0C8u
};
static __device__ __constant__ uint32_t kVtqPkEvenB5[32] = {
    0x050F1821u, 0x1E262D34u, 0x2C33393Fu, 0x373D4248u, 0x40454A4Fu, 0x484C5155u, 0x4F53565Au, 0x55585C5Fu,
    0x5B5E6163u, 0x60636567u, 0x6567696Bu, 0x6A6C6E6Fu, 0x6F707273u, 0x73757576u, 0x7879797Au, 0x7D7D7D7Du,
    0x81818181u, 0x86858584u, 0x8A898988u, 0x8F8E8C8Bu, 0x9492908Fu, 0x98969593u, 0x9D9B9997u, 0xA3A09D9Bu,
    0xA8A5A29Fu, 0xAEAAA7A3u, 0xB5B0ACA8u, 0xBCB7B3AEu, 0xC4BFBAB5u, 0xCEC8C2BCu, 0xDBD3CCC6u, 0xECE3DBD3u
};

template <int TYPE> struct VtqSmemLut;
template <> struct alignas(16) VtqSmemLut<kVTQ_T2>   { uint32_t b2[4][32]; };
template <> struct alignas(16) VtqSmemLut<kVTQ_T2P5> { uint32_t b3[8][32]; uint32_t b2[4][32]; };
template <> struct alignas(16) VtqSmemLut<kVTQ_T3>   { uint32_t b3[8][32]; };
template <> struct alignas(16) VtqSmemLut<kVTQ_T3P5> { uint32_t b4[16][32]; uint32_t b3[8][32]; };
template <> struct alignas(16) VtqSmemLut<kVTQ_T4>   { uint32_t b4[16][32]; };
template <> struct alignas(16) VtqSmemLut<kVTQ_T5>   { uint32_t b5[32][32]; };

template <int TYPE>
__device__ __forceinline__ void init_vtq_smem_lut(VtqSmemLut<TYPE>& sm, int tid, int nthreads) {
#if defined(__CUDA_ARCH__)
  if constexpr (TYPE == kVTQ_T2) {
    for (int i = tid; i < 4 * 32; i += nthreads) sm.b2[i >> 5][i & 31] = kVtqPkEvenB2[i >> 5];
  } else if constexpr (TYPE == kVTQ_T2P5) {
    for (int i = tid; i < 8 * 32; i += nthreads) sm.b3[i >> 5][i & 31] = kVtqPkEvenB3[i >> 5];
    for (int i = tid; i < 4 * 32; i += nthreads) sm.b2[i >> 5][i & 31] = kVtqPkEvenB2[i >> 5];
  } else if constexpr (TYPE == kVTQ_T3) {
    for (int i = tid; i < 8 * 32; i += nthreads) sm.b3[i >> 5][i & 31] = kVtqPkEvenB3[i >> 5];
  } else if constexpr (TYPE == kVTQ_T3P5) {
    for (int i = tid; i < 16 * 32; i += nthreads) sm.b4[i >> 5][i & 31] = kVtqPkEvenB4[i >> 5];
    for (int i = tid; i < 8 * 32; i += nthreads)  sm.b3[i >> 5][i & 31] = kVtqPkEvenB3[i >> 5];
  } else if constexpr (TYPE == kVTQ_T4) {
    for (int i = tid; i < 16 * 32; i += nthreads) sm.b4[i >> 5][i & 31] = kVtqPkEvenB4[i >> 5];
  } else {
    for (int i = tid; i < 32 * 32; i += nthreads) sm.b5[i >> 5][i & 31] = kVtqPkEvenB5[i >> 5];
  }
#else
  (void)sm; (void)tid; (void)nthreads;
#endif
}

template <int N>
__device__ __forceinline__ uint32_t lut4_smem_pk(const uint32_t (&tab)[N][32], int lane, uint32_t sel_pair,
                                                 uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
#if defined(__CUDA_ARCH__)
  const uint32_t p01 = __byte_perm(tab[u0][lane], tab[u1][lane], sel_pair);
  const uint32_t p23 = __byte_perm(tab[u2][lane], tab[u3][lane], sel_pair);
  return __byte_perm(p01, p23, 0x5410u);
#else
  (void)tab; (void)lane; (void)sel_pair; (void)u0; (void)u1; (void)u2; (void)u3;
  return 0u;
#endif
}

template <int TYPE, bool STREAM_CS = true>
__device__ __forceinline__ void vtq_load_decode_lane_qp_lut(
    const uint8_t* tile_ptr, int lane, const VtqSmemLut<TYPE>& sm, float& d_row_j, uint32_t (&mw)[8]) {
  const int j = lane_row(lane);
  d_row_j = f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile_ptr) + j));
  const uint8_t* pay = tile_ptr + 16;
  int state = 0;

  if constexpr (TYPE == kVTQ_T2) {
    const uint2 u = vtq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(pay) + lane);
    const uint16_t rw[4] = {
        static_cast<uint16_t>(u.x & 0xFFFFu), static_cast<uint16_t>(u.x >> 16),
        static_cast<uint16_t>(u.y & 0xFFFFu), static_cast<uint16_t>(u.y >> 16)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s];
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
      const uint32_t w = c ? ~r : r;
      const uint32_t u0 = (w >> 1) & 3u, u1 = (w >> 3) & 3u, u2 = (w >> 5) & 3u, u3 = (w >> 7) & 3u;
      const uint32_t u4 = (w >> 9) & 3u, u5 = (w >> 11) & 3u, u6 = (w >> 13) & 3u;
      const uint32_t u7 = (((w >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b2, lane, sp, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b2, lane, sp, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (TYPE == kVTQ_T2P5) {
    const uint2 u = vtq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(pay) + lane);
    const uint32_t hi16 = __ldg(reinterpret_cast<const uint16_t*>(pay + 256) + lane);
    const uint16_t rw[4] = {
        static_cast<uint16_t>(u.x & 0xFFFFu), static_cast<uint16_t>(u.x >> 16),
        static_cast<uint16_t>(u.y & 0xFFFFu), static_cast<uint16_t>(u.y >> 16)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], h4 = (hi16 >> (4 * s)) & 0xFu;
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
      const uint32_t b = c ? ~r : r, h = c ? ~h4 : h4;
      const uint32_t u0 = ((b >> 1) & 3u) | ((h & 1u) << 2);
      const uint32_t u1 = ((b >> 3) & 3u) | (((h >> 1) & 1u) << 2);
      const uint32_t u2 = ((b >> 5) & 3u) | (((h >> 2) & 1u) << 2);
      const uint32_t u3 = ((b >> 7) & 3u) | (((h >> 3) & 1u) << 2);
      const uint32_t u4 = (b >> 9) & 3u, u5 = (b >> 11) & 3u, u6 = (b >> 13) & 3u;
      const uint32_t u7 = (((b >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b3, lane, sp, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b2, lane, sp, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (TYPE == kVTQ_T3) {
    const uint2 u = vtq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(pay) + lane);
    const uint32_t hi32 = vtq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(pay + 256) + lane);
    const uint32_t rw[4] = {
        (u.x & 0xFFFFu) | ((hi32 & 0xFFu) << 16), (u.x >> 16) | (((hi32 >> 8) & 0xFFu) << 16),
        (u.y & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16), (u.y >> 16) | (((hi32 >> 24) & 0xFFu) << 16)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s];
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
      const uint32_t w = c ? ~r : r;
      const uint32_t u0 = (w >> 1) & 7u,  u1 = (w >> 4) & 7u,  u2 = (w >> 7) & 7u,  u3 = (w >> 10) & 7u;
      const uint32_t u4 = (w >> 13) & 7u, u5 = (w >> 16) & 7u, u6 = (w >> 19) & 7u;
      const uint32_t u7 = (((w >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b3, lane, sp, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b3, lane, sp, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (TYPE == kVTQ_T3P5) {
    const uint2 u = vtq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(pay) + lane);
    const uint32_t mid32 = vtq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(pay + 256) + lane);
    const uint32_t hi16  = __ldg(reinterpret_cast<const uint16_t*>(pay + 384) + lane);
    const uint32_t rw[4] = {
        (u.x & 0xFFFFu) | ((mid32 & 0xFFu) << 16), (u.x >> 16) | (((mid32 >> 8) & 0xFFu) << 16),
        (u.y & 0xFFFFu) | (((mid32 >> 16) & 0xFFu) << 16), (u.y >> 16) | (((mid32 >> 24) & 0xFFu) << 16)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], h4 = (hi16 >> (4 * s)) & 0xFu;
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
      const uint32_t b = c ? ~r : r, h = c ? ~h4 : h4;
      const uint32_t u0 = ((b >> 1) & 7u)  | ((h & 1u) << 3);
      const uint32_t u1 = ((b >> 4) & 7u)  | (((h >> 1) & 1u) << 3);
      const uint32_t u2 = ((b >> 7) & 7u)  | (((h >> 2) & 1u) << 3);
      const uint32_t u3 = ((b >> 10) & 7u) | (((h >> 3) & 1u) << 3);
      const uint32_t u4 = (b >> 13) & 7u, u5 = (b >> 16) & 7u, u6 = (b >> 19) & 7u;
      const uint32_t u7 = (((b >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b4, lane, sp, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b3, lane, sp, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (TYPE == kVTQ_T4) {
    const uint4 u = vtq_ld128<STREAM_CS>(reinterpret_cast<const uint4*>(pay) + lane);
    const uint32_t rw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s];
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 5) & 1u) << 1));
      const uint32_t w = c ? ~r : r;
      const uint32_t u0 = (w >> 1) & 15u,  u1 = (w >> 5) & 15u,  u2 = (w >> 9) & 15u,  u3 = (w >> 13) & 15u;
      const uint32_t u4 = (w >> 17) & 15u, u5 = (w >> 21) & 15u, u6 = (w >> 25) & 15u;
      const uint32_t u7 = (((w >> 29) & 7u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b4, lane, sp, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b4, lane, sp, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else {
    const uint4 u = vtq_ld128<STREAM_CS>(reinterpret_cast<const uint4*>(pay) + lane);
    const uint32_t hi32 = vtq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(pay + 512) + lane);
    const uint32_t rw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], h8 = (hi32 >> (8 * s)) & 0xFFu;
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 6) & 1u) << 1));
      const uint32_t lw = c ? ~r : r, hw = c ? ~h8 : h8;
      const uint32_t u0 = (lw >> 1)  & 31u;
      const uint32_t u1 = (lw >> 6)  & 31u;
      const uint32_t u2 = (lw >> 11) & 31u;
      const uint32_t u3 = (lw >> 16) & 31u;
      const uint32_t u4 = (lw >> 21) & 31u;
      const uint32_t u5 = (lw >> 26) & 31u;
      const uint32_t u6 = ((lw >> 31) | (hw << 1)) & 31u;
      const uint32_t u7 = (((hw >> 4) & 15u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b5, lane, sp, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b5, lane, sp, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  }
}

// Zero-bank-conflict SMEM-LUT canonical-layout slice decoder (identical math to decode_slice_canonical,
// using 32-bank-replicated VtqSmemLut<TYPE> indexed by `lane` -> eliminates 32-way constant-cache stalls!).
template <int TYPE>
__device__ __forceinline__ void decode_slice_canonical_smem(
    const uint8_t* __restrict__ pay, int q, int lane,
    const VtqSmemLut<TYPE>& sm, uint32_t (&mw)[8]) {
  int state = 0;
  if constexpr (TYPE == kVTQ_T2) {
    const uint8_t* sp = pay + q * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd_u16_le(sp + 2 * s));
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
      const uint32_t w = c ? ~r : r;
      const uint32_t u0 = (w >> 1) & 3u, u1 = (w >> 3) & 3u, u2 = (w >> 5) & 3u, u3 = (w >> 7) & 3u;
      const uint32_t u4 = (w >> 9) & 3u, u5 = (w >> 11) & 3u, u6 = (w >> 13) & 3u;
      const uint32_t u7 = (((w >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b2, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b2, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (TYPE == kVTQ_T2P5) {
    const uint8_t* sp = pay + q * 8;
    const uint32_t hi16 = static_cast<uint32_t>(rd_u16_le(pay + 32 + q * 2));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd_u16_le(sp + 2 * s));
      const uint32_t h4 = (hi16 >> (4 * s)) & 0xFu;
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
      const uint32_t b = c ? ~r : r, h = c ? ~h4 : h4;
      const uint32_t u0 = ((b >> 1) & 3u) | ((h & 1u) << 2);
      const uint32_t u1 = ((b >> 3) & 3u) | (((h >> 1) & 1u) << 2);
      const uint32_t u2 = ((b >> 5) & 3u) | (((h >> 2) & 1u) << 2);
      const uint32_t u3 = ((b >> 7) & 3u) | (((h >> 3) & 1u) << 2);
      const uint32_t u4 = (b >> 9) & 3u, u5 = (b >> 11) & 3u, u6 = (b >> 13) & 3u;
      const uint32_t u7 = (((b >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b3, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b2, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (TYPE == kVTQ_T3) {
    const uint8_t* sp = pay + q * 8;
    const uint32_t hi32 = rd_u32_le(pay + 32 + q * 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd_u16_le(sp + 2 * s)) | (((hi32 >> (8 * s)) & 0xFFu) << 16);
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
      const uint32_t w = c ? ~r : r;
      const uint32_t u0 = (w >> 1) & 7u,  u1 = (w >> 4) & 7u,  u2 = (w >> 7) & 7u,  u3 = (w >> 10) & 7u;
      const uint32_t u4 = (w >> 13) & 7u, u5 = (w >> 16) & 7u, u6 = (w >> 19) & 7u;
      const uint32_t u7 = (((w >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b3, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b3, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (TYPE == kVTQ_T3P5) {
    const uint8_t* sp = pay + q * 8;
    const uint32_t mid32 = rd_u32_le(pay + 32 + q * 4);
    const uint32_t hi16  = static_cast<uint32_t>(rd_u16_le(pay + 48 + q * 2));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = static_cast<uint32_t>(rd_u16_le(sp + 2 * s)) | (((mid32 >> (8 * s)) & 0xFFu) << 16);
      const uint32_t h4 = (hi16 >> (4 * s)) & 0xFu;
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
      const uint32_t b = c ? ~r : r, h = c ? ~h4 : h4;
      const uint32_t u0 = ((b >> 1) & 7u)  | ((h & 1u) << 3);
      const uint32_t u1 = ((b >> 4) & 7u)  | (((h >> 1) & 1u) << 3);
      const uint32_t u2 = ((b >> 7) & 7u)  | (((h >> 2) & 1u) << 3);
      const uint32_t u3 = ((b >> 10) & 7u) | (((h >> 3) & 1u) << 3);
      const uint32_t u4 = (b >> 13) & 7u, u5 = (b >> 16) & 7u, u6 = (b >> 19) & 7u;
      const uint32_t u7 = (((b >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b4, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b3, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else if constexpr (TYPE == kVTQ_T4) {
    const uint8_t* sp = pay + q * 16;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rd_u32_le(sp + 4 * s);
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 5) & 1u) << 1));
      const uint32_t w = c ? ~r : r;
      const uint32_t u0 = (w >> 1) & 15u,  u1 = (w >> 5) & 15u,  u2 = (w >> 9) & 15u,  u3 = (w >> 13) & 15u;
      const uint32_t u4 = (w >> 17) & 15u, u5 = (w >> 21) & 15u, u6 = (w >> 25) & 15u;
      const uint32_t u7 = (((w >> 29) & 7u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b4, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b4, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  } else {
    const uint8_t* sp = pay + q * 16;
    const uint32_t hi32 = rd_u32_le(pay + 64 + q * 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rd_u32_le(sp + 4 * s);
      const uint32_t h8 = (hi32 >> (8 * s)) & 0xFFu;
      const bool c = (r & 1u) != 0u;
      const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 6) & 1u) << 1));
      const uint32_t lw = c ? ~r : r, hw = c ? ~h8 : h8;
      const uint32_t u0 = (lw >> 1)  & 31u;
      const uint32_t u1 = (lw >> 6)  & 31u;
      const uint32_t u2 = (lw >> 11) & 31u;
      const uint32_t u3 = (lw >> 16) & 31u;
      const uint32_t u4 = (lw >> 21) & 31u;
      const uint32_t u5 = (lw >> 26) & 31u;
      const uint32_t u6 = ((lw >> 31) | (hw << 1)) & 31u;
      const uint32_t u7 = (((hw >> 4) & 15u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
      const uint32_t sp_sel = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      uint32_t lo = lut4_smem_pk(sm.b5, lane, sp_sel, u0, u1, u2, u3);
      uint32_t hi = lut4_smem_pk(sm.b5, lane, sp_sel, u4, u5, u6, u7);
      if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
      mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
    }
  }
}
#endif

}  // namespace vx::quant::vtq
