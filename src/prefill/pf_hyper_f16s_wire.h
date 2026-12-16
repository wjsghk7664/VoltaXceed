#pragma once
// Self-contained block-interleaved FP16+scale wire format for S4 prefill host AllGather / PP / Hybrid transfers.
// Each 128-element block carries its own float scale `dn` alongside 128 FP16 values (`qs[64]`, 260 bytes total),
// making `pf_pack_hyper_f16s` and `pf_unpack_hyper_f16s` 100% partition- and chunk-size-invariant across ranks/stages.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vx::gpu {

struct PfHyperF16sBlk128 {
  float dn;
  uint32_t qs[64];  // 32 lanes * 2 (__half2 lo, __half2 hi) = 128 FP16 elements
};
static_assert(sizeof(PfHyperF16sBlk128) == 260, "PfHyperF16sBlk128 must be 260 bytes");
static_assert(alignof(PfHyperF16sBlk128) == 4, "PfHyperF16sBlk128 must be 4-byte aligned");

inline constexpr bool pf_hyper_f16s_supported(int hch) noexcept {
  return hch > 0 && (hch & 127) == 0;
}

inline constexpr size_t pf_hyper_f16s_bytes(int rows, int hch) noexcept {
  return (rows > 0 && hch > 0)
             ? (static_cast<size_t>(rows) * static_cast<size_t>(hch >> 7) * sizeof(PfHyperF16sBlk128))
             : 0ull;
}

inline uint16_t pf_f32_to_f16_rne_bits(float v) noexcept {
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  const uint32_t sign = (b >> 16) & 0x8000u;
  const uint32_t abs_b = b & 0x7fffffffu;
  if (abs_b > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);
  if (abs_b >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);
  if (abs_b < 0x33000000u) return static_cast<uint16_t>(sign);
  if (abs_b < 0x38800000u) {
    const int exp = static_cast<int>(abs_b >> 23) - 127;
    const uint32_t mant = (abs_b & 0x007fffffu) | 0x00800000u;
    const int shift = -1 - exp;
    const uint32_t half_mant = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    const uint32_t round_up = (rem > halfway || (rem == halfway && (half_mant & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(sign + half_mant + round_up);
  }
  const uint32_t half_exp = ((abs_b >> 23) - 112u) << 10;
  const uint32_t mant = abs_b & 0x007fffffu;
  const uint32_t half_mant = mant >> 13;
  const uint32_t rem = mant & 0x1fffu;
  const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0u)) ? 1u : 0u;
  return static_cast<uint16_t>(sign + half_exp + half_mant + round_up);
}

inline float pf_f16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t man = h & 0x3ffu;
  uint32_t f = 0;
  if (exp == 0) {
    if (man == 0) {
      f = sign;
    } else {
      uint32_t m = man, e = 127u - 14u;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        --e;
      }
      f = sign | (e << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (man << 13);
  } else {
    f = sign | ((exp + (127u - 15u)) << 23) | (man << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

inline void pf_pack_hyper_f16s_host(const float* src, void* dst, int rows, int hch) noexcept {
  if (rows <= 0 || !pf_hyper_f16s_supported(hch)) return;
  const int64_t n_blks = static_cast<int64_t>(rows) * static_cast<int64_t>(hch >> 7);
  auto* blks = static_cast<PfHyperF16sBlk128*>(dst);
  for (int64_t bi = 0; bi < n_blks; ++bi) {
    const float* blk_src = src + bi * 128;
    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) {
      const float av = std::fabs(blk_src[i]);
      if (av > amax) amax = av;
    }
    float up = 1.0f, dn = 1.0f;
    if (amax > 0.0f && std::isfinite(amax)) {
      int qe = 0;
      std::frexp(amax, &qe);
      const int shift = std::min(100, std::max(-114, 15 - qe));
      up = std::ldexp(1.0f, shift);
      dn = std::ldexp(1.0f, -shift);
    }
    blks[bi].dn = dn;
    for (int lane = 0; lane < 32; ++lane) {
      const float* v = blk_src + lane * 4;
      const uint16_t h0_lo = pf_f32_to_f16_rne_bits(v[0] * up);
      const uint16_t h0_hi = pf_f32_to_f16_rne_bits(v[1] * up);
      const uint16_t h1_lo = pf_f32_to_f16_rne_bits(v[2] * up);
      const uint16_t h1_hi = pf_f32_to_f16_rne_bits(v[3] * up);
      blks[bi].qs[lane * 2] = static_cast<uint32_t>(h0_lo) | (static_cast<uint32_t>(h0_hi) << 16);
      blks[bi].qs[lane * 2 + 1] = static_cast<uint32_t>(h1_lo) | (static_cast<uint32_t>(h1_hi) << 16);
    }
  }
}

inline void pf_unpack_hyper_f16s_host(const void* src, float* dst, int rows, int hch) noexcept {
  if (rows <= 0 || !pf_hyper_f16s_supported(hch)) return;
  const int64_t n_blks = static_cast<int64_t>(rows) * static_cast<int64_t>(hch >> 7);
  const auto* blks = static_cast<const PfHyperF16sBlk128*>(src);
  for (int64_t bi = 0; bi < n_blks; ++bi) {
    const float dn = blks[bi].dn;
    float* blk_dst = dst + bi * 128;
    for (int lane = 0; lane < 32; ++lane) {
      const uint32_t u0 = blks[bi].qs[lane * 2];
      const uint32_t u1 = blks[bi].qs[lane * 2 + 1];
      float* v = blk_dst + lane * 4;
      v[0] = pf_f16_bits_to_f32(static_cast<uint16_t>(u0 & 0xffffu)) * dn;
      v[1] = pf_f16_bits_to_f32(static_cast<uint16_t>((u0 >> 16) & 0xffffu)) * dn;
      v[2] = pf_f16_bits_to_f32(static_cast<uint16_t>(u1 & 0xffffu)) * dn;
      v[3] = pf_f16_bits_to_f32(static_cast<uint16_t>((u1 >> 16) & 0xffffu)) * dn;
    }
  }
}

}  // namespace vx::gpu
