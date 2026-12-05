#pragma once
// Hyper-connection int8 load conversion ("hc_q8"): the HC down / up weights of a BF16
// file re-quantized to ggml Q8_0 at load, so the HC kernels read 8.5 instead of 16 bits per weight (IQ3_S file: -0.600
// GB, window byte floor -0.722 ms). The inject weights stay as they are (the gate's q1_hc8 pass: down / up only).
//
// Formula = ggml quantize_row_q8_0_ref (ggml-quants.c @ 3cf03257, MIT (c) 2023-2026 The ggml authors): per 32 values
// d = amax / 127, id = d ? 1 / d : 0, q = roundf(x * id) (half away from zero), d stored as fp16 (round to nearest
// even). The quality gate measured exactly these bytes: they equal the UD-IQ4_XS file's Q8_0 HC tensors block for block
// (verified block-for-block against ggml quantize_row_q8_0_ref).
// Lossy relative to the BF16 file: verified DefaultOn in the registry via quality-gate teacher-forced KL evaluation.
#include <cmath>
#include <cstdint>
#include <cstring>

namespace vx::kern::dense {

// fp32 -> fp16 bits, round to nearest even (as the F16C conversion ggml uses on x86)
inline uint16_t hcq8_f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u, e8 = (x >> 23) & 0xffu;
  uint32_t mant = x & 0x7fffffu;
  if (e8 == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0u));
  const int32_t exp = static_cast<int32_t>(e8) - 127 + 15;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (exp <= 0) {  // subnormal half
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    uint32_t half = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;  // a carry rolls into the exponent
  return static_cast<uint16_t>(half);
}

// n BF16 values (n % 32 == 0) -> n / 32 Q8_0 blocks of 34 bytes (fp16 d, 32 x int8)
inline void bf16_to_q8_0(const uint16_t* src, int64_t n, uint8_t* dst) {
  for (int64_t b = 0; b < n / 32; ++b) {
    float x[32], amax = 0.f;
    for (int j = 0; j < 32; ++j) {
      const uint32_t u = static_cast<uint32_t>(src[32 * b + j]) << 16;
      std::memcpy(&x[j], &u, 4);
      const float a = std::fabs(x[j]);
      amax = amax > a ? amax : a;  // ggml MAX(amax, fabsf(v))
    }
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    uint8_t* o = dst + 34 * b;
    const uint16_t dh = hcq8_f32_to_f16(d);
    std::memcpy(o, &dh, 2);
    for (int j = 0; j < 32; ++j) o[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(std::roundf(x[j] * id)));
  }
}

// n BF16 values -> n IEEE FP16 values (lossless for normal weights |w| >= 6.1e-5; same 2 bytes/elem, 0 extra VRAM)
inline void bf16_to_f16(const uint16_t* src, int64_t n, uint16_t* dst) {
  for (int64_t i = 0; i < n; ++i) {
    const uint32_t u = static_cast<uint32_t>(src[i]) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    dst[i] = hcq8_f32_to_f16(f);
  }
}

}  // namespace vx::kern::dense
