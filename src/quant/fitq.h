#pragma once
// FITQ (Fewest-Instruction Trellis Quantization) self-contained 128-element GGUF superblock codecs (types 58-63).
//
// Each GGUF block encodes 128 weights (32 steps x 4 uint8 codes, zero pad bits) in the rotated basis
// R_128 = D(s_128) * H_128, where D(s_128) is a fixed balanced +/-1 diagonal sign flip and H_128 is the
// orthonormal 128-point Walsh-Hadamard transform (R_128^T R_128 = I_128):
//   - Forward (encoder / runtime activations): x_rot = fwht128(x * s_128)
//   - Inverse (dequant_row -> original weights): w = fwht128(w_rot) * s_128
//   - Block byte layout (little-endian): [fp16 d (2 B) | W128 u32 FITQ 1.0 ring-128 stream (4 * W128 B)]
//     where d already incorporates the FITQ unit so rotated weight w_rot[i] = (float(q[i]) - centre) * f32(d).
//
// Format table (internal VoltaXceed GGUF band 58-63):
//   58 FITQ_T2   : 128 elems, 34 B (2 B d +  8 u32 SyAv kS=8,  2.125 bpw)
//   59 FITQ_T2P5 : 128 elems, 42 B (2 B d + 10 u32 SyAv kS=10, 2.625 bpw)
//   60 FITQ_T3   : 128 elems, 50 B (2 B d + 12 u32 SyAv kS=12, 3.125 bpw)
//   61 FITQ_T3P5 : 128 elems, 58 B (2 B d +  6 u32 Q2 +  8 u32 f=2, 3.625 bpw)
//   62 FITQ_T4   : 128 elems, 66 B (2 B d +  8 u32 Q3 +  8 u32 f=2, 4.125 bpw)
//   63 FITQ_T5   : 128 elems, 82 B (2 B d +  8 u32 Q3 + 12 u32 f=3, 5.125 bpw)
//
// Trellis step decoders conform to FITQ 1.0 (FORMAT.md sections 6.1-6.3, Apache-2.0 reference decoder).
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define VX_FITQ_HD __host__ __device__
#define VX_FITQ_FI __forceinline__
#else
#define VX_FITQ_HD
#define VX_FITQ_FI inline
#endif

namespace vx::quant::fitq {

inline constexpr int kFITQ_T2 = 58;
inline constexpr int kFITQ_T2P5 = 59;
inline constexpr int kFITQ_T3 = 60;
inline constexpr int kFITQ_T3P5 = 61;
inline constexpr int kFITQ_T4 = 62;
inline constexpr int kFITQ_T5 = 63;

VX_FITQ_HD constexpr bool is_fitq(int type) { return type >= kFITQ_T2 && type <= kFITQ_T5; }

inline constexpr float kInvSqrt128 = 0.08838834764831844f;

// Fixed non-periodic balanced 128-bit sign vector (64 ones, 64 zeros; 16 ones per u32 word).
// Bit i == 1 flips coordinate i by -1; bit i == 0 keeps +1.
VX_FITQ_HD VX_FITQ_FI uint32_t sign128_word(int w) {
  constexpr uint32_t S[4] = {
      0xD4B26E19u,
      0x71E8A34Du,
      0x2B95C6E4u,
      0x8F4359B2u,
  };
  return S[w & 3];
}

VX_FITQ_HD VX_FITQ_FI uint32_t k_syav(int phase) {
  constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
  return K[phase & 3];
}

VX_FITQ_HD VX_FITQ_FI uint32_t k_fitq0(int phase) {
  constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  return K0[phase & 3];
}

VX_FITQ_HD VX_FITQ_FI uint32_t k_fitq1(int phase) {
  constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  return K1[phase & 3];
}

VX_FITQ_HD VX_FITQ_FI uint32_t shl_pair(uint32_t lo, uint32_t hi, int sh) {
  // Returns high 32 bits of ((hi:lo) << sh) for 0 < sh < 32 (matches PTX __funnelshift_l).
#if defined(__CUDA_ARCH__)
  return __funnelshift_l(lo, hi, static_cast<unsigned int>(sh));
#else
  return (hi << sh) | (lo >> (32 - sh));
#endif
}

VX_FITQ_HD VX_FITQ_FI float f16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__)
  return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
#else
  const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t f = 0u;
  if (e == 31u) {
    f = s | 0x7F800000u | (m << 13);
  } else if (e != 0u) {
    f = s | ((e + 112u) << 23) | (m << 13);
  } else if (m == 0u) {
    f = s;
  } else {
    e = 113u;
    while ((m & 1024u) == 0u) {
      m <<= 1;
      --e;
    }
    f = s | (e << 23) | ((m & 1023u) << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
#endif
}

VX_FITQ_HD VX_FITQ_FI uint16_t rd_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

VX_FITQ_HD VX_FITQ_FI uint32_t rd_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

template <int TYPE>
struct Traits;

template <>
struct Traits<kFITQ_T2> {
  static constexpr int kType = kFITQ_T2;
  static constexpr int kW128 = 8;
  static constexpr int kBlockBytes = 34;
  static constexpr float kCentre = 32347.0f / 256.0f;
  static constexpr int kBiasInt = 128;
  static constexpr uint16_t kBiasHalfBits = 0x6480u;  // fp16(1024 + 128)
  static constexpr float kCentreRem = kCentre - 128.0f;
  static constexpr float kDefaultUnit = 0.01878814958035946f;

  VX_FITQ_HD VX_FITQ_FI static uint32_t decode_step(const uint32_t* w, int t) {
    const int bp = (t + 29) & 31;
    const int wi = bp >> 2;
    const int bo = bp & 3;
    uint32_t x = w[wi];
    if (bo != 0) {
      const uint32_t wn = w[(wi + 1) & 7];
#if defined(__CUDA_ARCH__)
      const uint32_t sel = (bo == 1) ? 0x6543u : ((bo == 2) ? 0x5432u : 0x4321u);
      x = __byte_perm(wn, x, sel);
#else
      x = shl_pair(wn, x, bo * 8);
#endif
    }
    const uint32_t r1 = x * k_syav(t);
    return (r1 & 0x87878787u) * 0x11u + r1;
  }
};

template <>
struct Traits<kFITQ_T2P5> {
  static constexpr int kType = kFITQ_T2P5;
  static constexpr int kW128 = 10;
  static constexpr int kBlockBytes = 42;
  static constexpr float kCentre = 32347.0f / 256.0f;
  static constexpr int kBiasInt = 128;
  static constexpr uint16_t kBiasHalfBits = 0x6480u;
  static constexpr float kCentreRem = kCentre - 128.0f;
  static constexpr float kDefaultUnit = 0.020539404824376106f;

  VX_FITQ_HD VX_FITQ_FI static uint32_t decode_step(const uint32_t* w, int t) {
    int s = 10 * t - 22;
    if (s < 0) s += 320;
    const int wi = s >> 5;
    const int sh = s & 31;
    uint32_t x = w[wi];
    if (sh != 0) {
      const int wn = (wi + 1 == 10) ? 0 : (wi + 1);
      x = shl_pair(w[wn], x, sh);
    }
    const uint32_t r1 = x * k_syav(t);
    return (r1 & 0x87878787u) * 0x11u + r1;
  }
};

template <>
struct Traits<kFITQ_T3> {
  static constexpr int kType = kFITQ_T3;
  static constexpr int kW128 = 12;
  static constexpr int kBlockBytes = 50;
  static constexpr float kCentre = 32347.0f / 256.0f;
  static constexpr int kBiasInt = 128;
  static constexpr uint16_t kBiasHalfBits = 0x6480u;
  static constexpr float kCentreRem = kCentre - 128.0f;
  static constexpr float kDefaultUnit = 0.02089974470436573f;

  VX_FITQ_HD VX_FITQ_FI static uint32_t decode_step(const uint32_t* w, int t) {
    int s = 12 * t - 20;
    if (s < 0) s += 384;
    const int wi = s >> 5;
    const int sh = s & 31;
    uint32_t x = w[wi];
    if (sh != 0) {
      const int wn = (wi + 1 == 12) ? 0 : (wi + 1);
      x = shl_pair(w[wn], x, sh);
    }
    const uint32_t r1 = x * k_syav(t);
    return (r1 & 0x87878787u) * 0x11u + r1;
  }
};

template <>
struct Traits<kFITQ_T3P5> {
  static constexpr int kType = kFITQ_T3P5;
  static constexpr int kW128 = 14;  // 6 coarse (192 bits) + 8 fine (f=2)
  static constexpr int kBlockBytes = 58;
  static constexpr float kCentre = 5376.0f / 256.0f;  // exact 21.0
  static constexpr int kBiasInt = 21;
  static constexpr uint16_t kBiasHalfBits = 0x6415u;  // fp16(1024 + 21)
  static constexpr float kCentreRem = 0.0f;           // exact zero residual
  static constexpr float kDefaultUnit = 0.14546477794647217f;

  VX_FITQ_HD VX_FITQ_FI static uint32_t decode_step(const uint32_t* w, int t) {
    int s = 6 * t - 18;
    if (s < 0) s += 192;
    const int wi = s >> 5;
    const int sh = s & 31;
    uint32_t xtop = w[wi];
    if (sh != 0) {
      const int wn = (wi + 1 == 6) ? 0 : (wi + 1);
      xtop = shl_pair(w[wn], xtop, sh);
    }
    const uint32_t x = xtop >> 8;
    const uint32_t A = x * k_fitq0(t);
    const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    const uint32_t fv = (w[6 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
    return cv + (fv << 2);
  }
};

template <>
struct Traits<kFITQ_T4> {
  static constexpr int kType = kFITQ_T4;
  static constexpr int kW128 = 16;  // 8 coarse (256 bits) + 8 fine (f=2)
  static constexpr int kBlockBytes = 66;
  static constexpr float kCentre = 7296.0f / 256.0f;  // exact 28.5
  static constexpr int kBiasInt = 28;
  static constexpr uint16_t kBiasHalfBits = 0x641Cu;  // fp16(1024 + 28)
  static constexpr float kCentreRem = 0.5f;
  static constexpr float kDefaultUnit = 0.12019883841276169f;

  VX_FITQ_HD VX_FITQ_FI static uint32_t decode_step(const uint32_t* w, int t) {
    const int bp = (t + 29) & 31;
    const int wi = bp >> 2;
    const int bo = bp & 3;
    uint32_t x = w[wi];
    if (bo != 0) {
      const uint32_t wn = w[(wi + 1) & 7];
#if defined(__CUDA_ARCH__)
      const uint32_t sel = (bo == 1) ? 0x6543u : ((bo == 2) ? 0x5432u : 0x4321u);
      x = __byte_perm(wn, x, sel);
#else
      x = shl_pair(wn, x, bo * 8);
#endif
    }
    const uint32_t A = x * k_fitq0(t);
    const uint32_t B = x * k_fitq1(t);
    const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t fv = (w[8 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
    return cv + (fv << 2);
  }
};

template <>
struct Traits<kFITQ_T5> {
  static constexpr int kType = kFITQ_T5;
  static constexpr int kW128 = 20;  // 8 coarse (256 bits) + 12 fine (f=3)
  static constexpr int kBlockBytes = 82;
  static constexpr float kCentre = 29312.0f / 256.0f;  // exact 114.5
  static constexpr int kBiasInt = 114;
  static constexpr uint16_t kBiasHalfBits = 0x6472u;   // fp16(1024 + 114)
  static constexpr float kCentreRem = 0.5f;
  static constexpr float kDefaultUnit = 0.033017490059137344f;

  VX_FITQ_HD VX_FITQ_FI static uint32_t decode_step(const uint32_t* w, int t) {
    const int bp = (t + 29) & 31;
    const int wi = bp >> 2;
    const int bo = bp & 3;
    uint32_t x = w[wi];
    if (bo != 0) {
      const uint32_t wn = w[(wi + 1) & 7];
#if defined(__CUDA_ARCH__)
      const uint32_t sel = (bo == 1) ? 0x6543u : ((bo == 2) ? 0x5432u : 0x4321u);
      x = __byte_perm(wn, x, sel);
#else
      x = shl_pair(wn, x, bo * 8);
#endif
    }
    const uint32_t A = x * k_fitq0(t);
    const uint32_t B = x * k_fitq1(t);
    const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t* wf = w + 8;
    const int g = t >> 3;
    const int s = t & 7;
    uint32_t fv = 0u;
    switch (s) {
      case 0: fv = wf[3 * g + 0] & 0x07070707u; break;
      case 1: fv = (wf[3 * g + 0] >> 3) & 0x07070707u; break;
      case 2: fv = wf[3 * g + 1] & 0x07070707u; break;
      case 3: fv = (wf[3 * g + 1] >> 3) & 0x07070707u; break;
      case 4: fv = wf[3 * g + 2] & 0x07070707u; break;
      case 5: fv = (wf[3 * g + 2] >> 3) & 0x07070707u; break;
      case 6: fv = ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u); break;
      default: fv = ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u); break;
    }
    return (cv << 2) + 7u * fv;
  }
};

// In-place orthonormal 128-point Walsh-Hadamard transform (non-contracted on CUDA for bit-identical deq32 vs CPU).
VX_FITQ_HD inline void fwht128_inplace(float v[128]) {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int stride = 1; stride < 128; stride <<= 1) {
    const int step = stride << 1;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int base = 0; base < 128; base += step) {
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
  for (int i = 0; i < 128; ++i) {
#if defined(__CUDA_ARCH__)
    v[i] = __fmul_rn(v[i], kInvSqrt128);
#else
    v[i] *= kInvSqrt128;
#endif
  }
}

VX_FITQ_HD inline void apply_sign128_inplace(float v[128]) {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int w = 0; w < 4; ++w) {
    const uint32_t mask = sign128_word(w);
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int b = 0; b < 32; ++b) {
      if ((mask >> b) & 1u) v[w * 32 + b] = -v[w * 32 + b];
    }
  }
}

// Forward rotation (encoder weights & runtime activations): R_128(x) = fwht128(x * s_128).
VX_FITQ_HD inline void rot128_fwd(float v[128]) {
  apply_sign128_inplace(v);
  fwht128_inplace(v);
}

// Inverse rotation (dequant -> original unrotated weights): R_128^T(w_rot) = fwht128(w_rot) * s_128.
VX_FITQ_HD inline void rot128_inv(float v[128]) {
  fwht128_inplace(v);
  apply_sign128_inplace(v);
}

// Decode a single 128-element FITQ block in the rotated basis (before inverse R_128).
template <int TYPE>
VX_FITQ_HD inline void decode_block_rot(const uint8_t* blk, float y_rot[128]) {
  using Tr = Traits<TYPE>;
  const float d = f16_to_f32(rd_u16_le(blk));
  uint32_t w[Tr::kW128];
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int i = 0; i < Tr::kW128; ++i) w[i] = rd_u32_le(blk + 2 + 4 * i);
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int t = 0; t < 32; ++t) {
    const uint32_t q = Tr::decode_step(w, t);
#if defined(__CUDA_ARCH__)
    y_rot[4 * t + 0] = __fmul_rn(__fsub_rn(static_cast<float>(q & 0xFFu), Tr::kCentre), d);
    y_rot[4 * t + 1] = __fmul_rn(__fsub_rn(static_cast<float>((q >> 8) & 0xFFu), Tr::kCentre), d);
    y_rot[4 * t + 2] = __fmul_rn(__fsub_rn(static_cast<float>((q >> 16) & 0xFFu), Tr::kCentre), d);
    y_rot[4 * t + 3] = __fmul_rn(__fsub_rn(static_cast<float>((q >> 24) & 0xFFu), Tr::kCentre), d);
#else
    y_rot[4 * t + 0] = (static_cast<float>(q & 0xFFu) - Tr::kCentre) * d;
    y_rot[4 * t + 1] = (static_cast<float>((q >> 8) & 0xFFu) - Tr::kCentre) * d;
    y_rot[4 * t + 2] = (static_cast<float>((q >> 16) & 0xFFu) - Tr::kCentre) * d;
    y_rot[4 * t + 3] = (static_cast<float>((q >> 24) & 0xFFu) - Tr::kCentre) * d;
#endif
  }
}

// Decode a single 128-element FITQ block to its exact unrotated weights (for dequant_row / reference / fallback).
template <int TYPE>
VX_FITQ_HD inline void dequant_block(const uint8_t* blk, float y[128]) {
  decode_block_rot<TYPE>(blk, y);
  rot128_inv(y);
}

inline void dequant_block_fitq_t2(const uint8_t* blk, float* y) { dequant_block<kFITQ_T2>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_fitq_t2p5(const uint8_t* blk, float* y) { dequant_block<kFITQ_T2P5>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_fitq_t3(const uint8_t* blk, float* y) { dequant_block<kFITQ_T3>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_fitq_t3p5(const uint8_t* blk, float* y) { dequant_block<kFITQ_T3P5>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_fitq_t4(const uint8_t* blk, float* y) { dequant_block<kFITQ_T4>(blk, reinterpret_cast<float (&)[128]>(*y)); }
inline void dequant_block_fitq_t5(const uint8_t* blk, float* y) { dequant_block<kFITQ_T5>(blk, reinterpret_cast<float (&)[128]>(*y)); }

// Normative general ring decoder (FORMAT.md section 6.6) for unit-testing against section 6.8 test vectors (nvals = 32*m).
inline void decode_ring_ref(int type, const uint32_t* w, int nvals, uint8_t* q_out) {
  auto stream_bit = [](const uint32_t* ws, long B, long x) -> uint32_t {
    x %= B;
    if (x < 0) x += B;
    return (ws[x >> 5] >> (31 - (x & 31))) & 1u;
  };
  auto window = [&](const uint32_t* ws, long B, long e, int L) -> uint32_t {
    uint32_t s = 0u;
    for (int i = 0; i < L; ++i) s = (s << 1) | stream_bit(ws, B, e - L + i);
    return s;
  };
  const int n_steps = nvals / 4;
  if (type == kFITQ_T2 || type == kFITQ_T2P5 || type == kFITQ_T3) {
    const int kS = (type == kFITQ_T2) ? 8 : ((type == kFITQ_T2P5) ? 10 : 12);
    const long B = static_cast<long>(n_steps) * kS;
    for (int t = 0; t < n_steps; ++t) {
      const uint32_t x = window(w, B, static_cast<long>(t + 1) * kS, 32);
      const uint32_t r1 = x * k_syav(t);
      const uint32_t r = (r1 & 0x87878787u) * 0x11u + r1;
      for (int v = 0; v < 4; ++v) q_out[4 * t + v] = static_cast<uint8_t>((r >> (8 * v)) & 0xFFu);
    }
    return;
  }
  const int is_q2 = (type == kFITQ_T3P5) ? 1 : 0;
  const int kS_c = is_q2 ? 6 : 8;
  const int L = is_q2 ? 24 : 32;
  const int f_bits = (type == kFITQ_T5) ? 3 : 2;
  const uint32_t sc = (type == kFITQ_T5) ? 4u : 1u;
  const uint32_t delta = (type == kFITQ_T5) ? 7u : 4u;
  const long B_c = static_cast<long>(n_steps) * kS_c;
  const int W_c = static_cast<int>((B_c + 31L) / 32L);
  const uint32_t* wf = w + W_c;
  for (int t = 0; t < n_steps; ++t) {
    const uint32_t x = window(w, B_c, static_cast<long>(t + 1) * kS_c, L);
    const uint32_t A = x * k_fitq0(t);
    uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if (!is_q2) cv += (x * k_fitq1(t)) & 0x0F0F0F0Fu;
    uint32_t fv = 0u;
    if (f_bits == 2) {
      fv = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    } else {
      const int g = t >> 3, s = t & 7;
      switch (s) {
        case 0: fv = wf[3 * g + 0] & 0x07070707u; break;
        case 1: fv = (wf[3 * g + 0] >> 3) & 0x07070707u; break;
        case 2: fv = wf[3 * g + 1] & 0x07070707u; break;
        case 3: fv = (wf[3 * g + 1] >> 3) & 0x07070707u; break;
        case 4: fv = wf[3 * g + 2] & 0x07070707u; break;
        case 5: fv = (wf[3 * g + 2] >> 3) & 0x07070707u; break;
        case 6: fv = ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u); break;
        default: fv = ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u); break;
      }
    }
    const uint32_t r = sc * cv + delta * fv;
    for (int v = 0; v < 4; ++v) q_out[4 * t + v] = static_cast<uint8_t>((r >> (8 * v)) & 0xFFu);
  }
}

}  // namespace vx::quant::fitq
