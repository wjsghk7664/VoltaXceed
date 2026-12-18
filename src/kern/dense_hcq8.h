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
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace vx::kern::dense {

inline float hcq8_f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x3ffu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      float f = static_cast<float>(mant) * (1.0f / 16777216.0f);  // 2^-24
      return (h & 0x8000u) ? -f : f;
    }
  } else if (exp == 31) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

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

// =================================================================================================
// Track D: Opt-in load-time re-quantization of Q8_0 dense / head matrices to ggml Q4_K / Q5_K / Q6_K
// Matches src/quant/dequant.cpp block layouts bit-for-bit (256-element super-blocks).
// =================================================================================================
inline void q8_0_row_to_f32(const uint8_t* src, int nc, float* dst) {
  const int nb = nc / 32;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* p = src + static_cast<size_t>(b) * 34;
    uint16_t dh;
    std::memcpy(&dh, p, 2);
    const float d = hcq8_f16_to_f32(dh);
    float* y = dst + b * 32;
    for (int j = 0; j < 32; ++j) y[j] = d * static_cast<float>(static_cast<int8_t>(p[2 + j]));
  }
}

inline void pack_k4_scales(const uint8_t ls[8], const uint8_t lm[8], uint8_t out[12]) {
  for (int j = 0; j < 4; ++j) {
    out[j] = static_cast<uint8_t>((ls[j] & 63u) | ((ls[j + 4] >> 4) << 6));
    out[j + 4] = static_cast<uint8_t>((lm[j] & 63u) | ((lm[j + 4] >> 4) << 6));
    out[j + 8] = static_cast<uint8_t>((ls[j + 4] & 0xFu) | ((lm[j + 4] & 0xFu) << 4));
  }
}

inline void fit_k4_subblock(const float* x, int nmax, float& out_scale, float& out_min) {
  float vmin = x[0], vmax = x[0];
  for (int i = 1; i < 32; ++i) {
    if (x[i] < vmin) vmin = x[i];
    if (x[i] > vmax) vmax = x[i];
  }
  const float xmin = vmin < 0.0f ? vmin : 0.0f;
  const float span = vmax - xmin;
  if (span <= 1e-12f) {
    out_scale = 0.0f;
    out_min = -xmin;
    return;
  }
  const float fnmax = static_cast<float>(nmax);
  float s = span / fnmax;
  float m = -xmin;
  const float is = 1.0f / s;
  float sum_x = 0.0f, sum_l = 0.0f, sum_xl = 0.0f, sum_l2 = 0.0f, mse0 = 0.0f;
  for (int i = 0; i < 32; ++i) {
    int l = static_cast<int>(std::lround((x[i] + m) * is));
    if (l < 0) l = 0;
    else if (l > nmax) l = nmax;
    const float lf = static_cast<float>(l);
    const float err = s * lf - m - x[i];
    mse0 += err * err;
    sum_x += x[i];
    sum_l += lf;
    sum_xl += x[i] * lf;
    sum_l2 += lf * lf;
  }
  const float det = 32.0f * sum_l2 - sum_l * sum_l;
  if (det > 1e-8f) {
    float s1 = (32.0f * sum_xl - sum_x * sum_l) / det;
    float b1 = (sum_x - s1 * sum_l) * (1.0f / 32.0f);
    if (b1 > 0.0f) {
      b1 = 0.0f;
      s1 = sum_l2 > 0.0f ? (sum_xl / sum_l2) : s;
    }
    if (s1 > 0.0f) {
      const float m1 = -b1;
      const float is1 = 1.0f / s1;
      float mse1 = 0.0f;
      for (int i = 0; i < 32; ++i) {
        int l = static_cast<int>(std::lround((x[i] + m1) * is1));
        if (l < 0) l = 0;
        else if (l > nmax) l = nmax;
        const float err = s1 * static_cast<float>(l) - m1 - x[i];
        mse1 += err * err;
      }
      if (mse1 < mse0) {
        s = s1;
        m = m1;
      }
    }
  }
  out_scale = s;
  out_min = m;
}

// n floats (n % 256 == 0) -> (n / 256) * 144 bytes (ggml Q4_K)
inline void f32_to_q4_k(const float* src, int64_t n, uint8_t* dst) {
  const int64_t nb = n / 256;
  for (int64_t blk = 0; blk < nb; ++blk) {
    const float* x = src + blk * 256;
    uint8_t* out = dst + blk * 144;
    float scales[8], mins[8];
    float max_scale = 0.0f, max_min = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
      fit_k4_subblock(x + ib * 32, 15, scales[ib], mins[ib]);
      if (scales[ib] > max_scale) max_scale = scales[ib];
      if (mins[ib] > max_min) max_min = mins[ib];
    }
    const uint16_t dh = hcq8_f32_to_f16(max_scale / 63.0f);
    const uint16_t mh = hcq8_f32_to_f16(max_min / 63.0f);
    std::memcpy(out, &dh, 2);
    std::memcpy(out + 2, &mh, 2);
    const float d = hcq8_f16_to_f32(dh);
    const float dmin = hcq8_f16_to_f32(mh);
    const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
    const float inv_m = dmin > 0.0f ? (1.0f / dmin) : 0.0f;
    uint8_t ls[8], lm[8], L[256];
    for (int ib = 0; ib < 8; ++ib) {
      const int s_q = std::clamp(static_cast<int>(std::lround(scales[ib] * inv_d)), 0, 63);
      const int m_q = std::clamp(static_cast<int>(std::lround(mins[ib] * inv_m)), 0, 63);
      ls[ib] = static_cast<uint8_t>(s_q);
      lm[ib] = static_cast<uint8_t>(m_q);
      const float dl = d * static_cast<float>(s_q);
      const float ml = dmin * static_cast<float>(m_q);
      const float idl = dl > 0.0f ? (1.0f / dl) : 0.0f;
      for (int l = 0; l < 32; ++l) {
        const int q = dl > 0.0f ? std::clamp(static_cast<int>(std::lround((x[ib * 32 + l] + ml) * idl)), 0, 15) : 0;
        L[ib * 32 + l] = static_cast<uint8_t>(q);
      }
    }
    pack_k4_scales(ls, lm, out + 4);
    for (int g = 0; g < 4; ++g) {
      uint8_t* q = out + 16 + g * 32;
      const int b0 = g * 64;
      for (int l = 0; l < 32; ++l) q[l] = static_cast<uint8_t>((L[b0 + l] & 0xFu) | ((L[b0 + 32 + l] & 0xFu) << 4));
    }
  }
}

// n floats (n % 256 == 0) -> (n / 256) * 176 bytes (ggml Q5_K)
inline void f32_to_q5_k(const float* src, int64_t n, uint8_t* dst) {
  const int64_t nb = n / 256;
  for (int64_t blk = 0; blk < nb; ++blk) {
    const float* x = src + blk * 256;
    uint8_t* out = dst + blk * 176;
    float scales[8], mins[8];
    float max_scale = 0.0f, max_min = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
      fit_k4_subblock(x + ib * 32, 31, scales[ib], mins[ib]);
      if (scales[ib] > max_scale) max_scale = scales[ib];
      if (mins[ib] > max_min) max_min = mins[ib];
    }
    const uint16_t dh = hcq8_f32_to_f16(max_scale / 63.0f);
    const uint16_t mh = hcq8_f32_to_f16(max_min / 63.0f);
    std::memcpy(out, &dh, 2);
    std::memcpy(out + 2, &mh, 2);
    const float d = hcq8_f16_to_f32(dh);
    const float dmin = hcq8_f16_to_f32(mh);
    const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
    const float inv_m = dmin > 0.0f ? (1.0f / dmin) : 0.0f;
    uint8_t ls[8], lm[8], L[256];
    for (int ib = 0; ib < 8; ++ib) {
      const int s_q = std::clamp(static_cast<int>(std::lround(scales[ib] * inv_d)), 0, 63);
      const int m_q = std::clamp(static_cast<int>(std::lround(mins[ib] * inv_m)), 0, 63);
      ls[ib] = static_cast<uint8_t>(s_q);
      lm[ib] = static_cast<uint8_t>(m_q);
      const float dl = d * static_cast<float>(s_q);
      const float ml = dmin * static_cast<float>(m_q);
      const float idl = dl > 0.0f ? (1.0f / dl) : 0.0f;
      for (int l = 0; l < 32; ++l) {
        const int q = dl > 0.0f ? std::clamp(static_cast<int>(std::lround((x[ib * 32 + l] + ml) * idl)), 0, 31) : 0;
        L[ib * 32 + l] = static_cast<uint8_t>(q);
      }
    }
    pack_k4_scales(ls, lm, out + 4);
    uint8_t* qh = out + 16;
    std::memset(qh, 0, 32);
    uint8_t u1 = 1u, u2 = 2u;
    for (int g = 0; g < 4; ++g) {
      uint8_t* ql = out + 48 + g * 32;
      const int b0 = g * 64;
      for (int l = 0; l < 32; ++l) {
        const uint8_t v0 = L[b0 + l], v1 = L[b0 + 32 + l];
        ql[l] = static_cast<uint8_t>((v0 & 0xFu) | ((v1 & 0xFu) << 4));
        if (v0 & 16u) qh[l] = static_cast<uint8_t>(qh[l] | u1);
        if (v1 & 16u) qh[l] = static_cast<uint8_t>(qh[l] | u2);
      }
      u1 = static_cast<uint8_t>(u1 << 2);
      u2 = static_cast<uint8_t>(u2 << 2);
    }
  }
}

// n floats (n % 256 == 0) -> (n / 256) * 210 bytes (ggml Q6_K)
inline void f32_to_q6_k(const float* src, int64_t n, uint8_t* dst) {
  const int64_t nb = n / 256;
  for (int64_t blk = 0; blk < nb; ++blk) {
    const float* x = src + blk * 256;
    uint8_t* out = dst + blk * 210;
    float scales[16];
    float max_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
      float mpos = 0.0f, mneg = 0.0f;
      for (int j = 0; j < 16; ++j) {
        const float v = x[ib * 16 + j];
        if (v > mpos) mpos = v;
        if (v < mneg) mneg = v;
      }
      const float s = std::max(mpos * (1.0f / 31.0f), (-mneg) * (1.0f / 32.0f));
      scales[ib] = s;
      if (s > max_scale) max_scale = s;
    }
    const uint16_t dh = hcq8_f32_to_f16(max_scale / 127.0f);
    std::memcpy(out + 208, &dh, 2);
    const float d = hcq8_f16_to_f32(dh);
    const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
    int8_t* sc = reinterpret_cast<int8_t*>(out + 192);
    uint8_t L[256];
    for (int ib = 0; ib < 16; ++ib) {
      const int sq = std::clamp(static_cast<int>(std::lround(scales[ib] * inv_d)), 0, 127);
      sc[ib] = static_cast<int8_t>(sq);
      const float dl = d * static_cast<float>(sq);
      const float idl = dl > 0.0f ? (1.0f / dl) : 0.0f;
      for (int j = 0; j < 16; ++j) {
        const int q = dl > 0.0f ? std::clamp(static_cast<int>(std::lround(x[ib * 16 + j] * idl)), -32, 31) : 0;
        L[ib * 16 + j] = static_cast<uint8_t>(q + 32);
      }
    }
    for (int h = 0; h < 2; ++h) {
      uint8_t* ql = out + h * 64;
      uint8_t* qh = out + 128 + h * 32;
      const int base = h * 128;
      for (int l = 0; l < 32; ++l) {
        const uint8_t q1 = L[base + l];
        const uint8_t q2 = L[base + l + 32];
        const uint8_t q3 = L[base + l + 64];
        const uint8_t q4 = L[base + l + 96];
        ql[l] = static_cast<uint8_t>((q1 & 0xFu) | ((q3 & 0xFu) << 4));
        ql[l + 32] = static_cast<uint8_t>((q2 & 0xFu) | ((q4 & 0xFu) << 4));
        qh[l] = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                     (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
      }
    }
  }
}

// Parse env value ("q4k"/"Q4_K" -> 12, "q5k"/"Q5_K" -> 13, "q6k"/"Q6_K" -> 14, else 0).
inline uint32_t parse_requant_fmt(const char* env_val) {
  if (!env_val || !*env_val) return 0;
  std::string s(env_val);
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (s == "q4k" || s == "q4_k" || s == "4") return 12u;  // T_Q4_K
  if (s == "q5k" || s == "q5_k" || s == "5") return 13u;  // T_Q5_K
  if (s == "q6k" || s == "q6_k" || s == "6") return 14u;  // T_Q6_K
  return 0u;
}

inline size_t requant_k_row_bytes(uint32_t dst_type, int nc) {
  const size_t nb = static_cast<size_t>(nc / 256);
  if (dst_type == 12u) return nb * 144u;
  if (dst_type == 13u) return nb * 176u;
  if (dst_type == 14u) return nb * 210u;
  return 0u;
}

inline void requant_q8_0_mat_parallel(const uint8_t* src, int nr, int nc, uint32_t dst_type, uint8_t* dst) {
  const size_t src_rb = static_cast<size_t>(nc / 32) * 34u;
  const size_t dst_rb = requant_k_row_bytes(dst_type, nc);
  if (nr <= 0 || nc <= 0 || (nc % 256) != 0 || dst_rb == 0) return;
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const int n_thr = (nr >= 256) ? static_cast<int>(std::min<unsigned>(hw, std::min<unsigned>(16u, static_cast<unsigned>(nr / 64)))) : 1;
  auto worker = [&](int r0, int r1) {
    std::vector<float> fbuf(static_cast<size_t>(nc));
    for (int r = r0; r < r1; ++r) {
      q8_0_row_to_f32(src + static_cast<size_t>(r) * src_rb, nc, fbuf.data());
      uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
      if (dst_type == 12u) f32_to_q4_k(fbuf.data(), nc, drow);
      else if (dst_type == 13u) f32_to_q5_k(fbuf.data(), nc, drow);
      else if (dst_type == 14u) f32_to_q6_k(fbuf.data(), nc, drow);
    }
  };
  if (n_thr <= 1) {
    worker(0, nr);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(n_thr));
  const int chunk = (nr + n_thr - 1) / n_thr;
  for (int t = 0; t < n_thr; ++t) {
    const int r0 = t * chunk;
    const int r1 = std::min(nr, r0 + chunk);
    if (r0 < r1) pool.emplace_back(worker, r0, r1);
  }
  for (auto& th : pool) th.join();
}

}  // namespace vx::kern::dense
