// Reference block dequantizers matching GGUF format specifications in ggml's
// `ggml-quants.c` (https://github.com/ggml-org/ggml, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d).
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "quant/dequant.h"

#include <cstring>
#include <limits>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/expert_lane_layout.h"
#include "quant/fitq.h"
#include "quant/ggml_tables.h"
#include "quant/nl3.h"
#include "quant/nl4.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace vx::quant {
namespace {

inline uint16_t rd16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
inline uint32_t rd32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
inline float sgn(uint8_t signs, int j) { return 1.0f - 2.0f * static_cast<float>((signs >> j) & 1u); }
inline const uint8_t* grid8(const uint64_t* g, int i) { return reinterpret_cast<const uint8_t*>(g + i); }
inline const uint8_t* grid4(const uint32_t* g, int i) { return reinterpret_cast<const uint8_t*>(g + i); }

void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// ---- one block of each format ------------------------------------------------------------------
void q4_0(const uint8_t* b, float* y) {  // 32: fp16 d, nibbles qs[16]
  const float d = f16_to_f32(rd16(b));
  for (int j = 0; j < 16; ++j) {
    y[j] = (static_cast<int>(b[2 + j] & 0xF) - 8) * d;
    y[j + 16] = (static_cast<int>(b[2 + j] >> 4) - 8) * d;
  }
}

void q4_1(const uint8_t* b, float* y) {  // 32: fp16 d, fp16 m, nibbles qs[16]
  const float d = f16_to_f32(rd16(b)), m = f16_to_f32(rd16(b + 2));
  for (int j = 0; j < 16; ++j) {
    y[j] = static_cast<int>(b[4 + j] & 0xF) * d + m;
    y[j + 16] = static_cast<int>(b[4 + j] >> 4) * d + m;
  }
}

void q5_0(const uint8_t* b, float* y) {  // 32: fp16 d, qh[4], qs[16]
  const float d = f16_to_f32(rd16(b));
  const uint32_t qh = rd32(b + 2);
  for (int j = 0; j < 16; ++j) {
    const uint8_t xh0 = ((qh >> (j + 0)) << 4) & 0x10;
    const uint8_t xh1 = ((qh >> (j + 12))) & 0x10;
    y[j] = (static_cast<int>((b[6 + j] & 0xF) | xh0) - 16) * d;
    y[j + 16] = (static_cast<int>((b[6 + j] >> 4) | xh1) - 16) * d;
  }
}

void q5_1(const uint8_t* b, float* y) {  // 32: fp16 d, fp16 m, qh[4], qs[16]
  const float d = f16_to_f32(rd16(b)), m = f16_to_f32(rd16(b + 2));
  const uint32_t qh = rd32(b + 4);
  for (int j = 0; j < 16; ++j) {
    const uint8_t xh0 = ((qh >> (j + 0)) << 4) & 0x10;
    const uint8_t xh1 = ((qh >> (j + 12))) & 0x10;
    y[j] = static_cast<int>((b[8 + j] & 0xF) | xh0) * d + m;
    y[j + 16] = static_cast<int>((b[8 + j] >> 4) | xh1) * d + m;
  }
}

void q8_0(const uint8_t* b, float* y) {  // 32: fp16 d, int8 q[32]
  const float d = f16_to_f32(rd16(b));
  for (int j = 0; j < 32; ++j) y[j] = static_cast<int8_t>(b[2 + j]) * d;
}

void q8_1(const uint8_t* b, float* y) {  // 32: fp16 d, fp16 s, int8 q[32]
  const float d = f16_to_f32(rd16(b));
  for (int j = 0; j < 32; ++j) y[j] = static_cast<int8_t>(b[4 + j]) * d;
}

void q1_0(const uint8_t* b, float* y) {  // 128: fp16 d, 1-bit qs[16]; value bit ? d : -d
  const float d = f16_to_f32(rd16(b)), neg_d = -d;
  for (int j = 0; j < 128; ++j) y[j] = ((b[2 + (j >> 3)] >> (j & 7)) & 1u) ? d : neg_d;
}

void q2_0(const uint8_t* b, float* y) {  // 64: fp16 d, 2-bit q[64]; value (q - 1) * d
  const float d = f16_to_f32(rd16(b));
  for (int j = 0; j < 64; ++j) y[j] = static_cast<float>(((b[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
}

void q2_k(const uint8_t* b, float* y) {  // 256: scales[16], qs[64], fp16 d, fp16 dmin
  const uint8_t* sc = b;
  const uint8_t* qs = b + 16;
  const float dall = f16_to_f32(rd16(b + 80));
  const float dmin = f16_to_f32(rd16(b + 82));
  for (int n = 0; n < 2; ++n) {
    for (int j = 0; j < 4; ++j) {
      const int shift = 2 * j;
      for (int l = 0; l < 32; ++l) {
        const uint8_t s = sc[8 * n + 2 * j + (l >> 4)];
        const uint8_t q = (qs[32 * n + l] >> shift) & 3;
        *y++ = dall * (s & 0xF) * q - dmin * (s >> 4);
      }
    }
  }
}

void q3_k(const uint8_t* b, float* y) {  // 256: hmask[32], qs[64], scales[12], fp16 d
  const uint8_t* hm = b;
  const uint8_t* qs = b + 32;
  const uint8_t* sc = b + 96;
  const float dall = f16_to_f32(rd16(b + 108));
  auto unpack_sc = [&](int is) -> int {
    if (is < 4) return (sc[is] & 0xF) | (((sc[is + 8] >> 0) & 3) << 4);
    if (is < 8) return (sc[is] & 0xF) | (((sc[is + 4] >> 2) & 3) << 4);
    if (is < 12) return (sc[is - 8] >> 4) | (((sc[is + 0] >> 4) & 3) << 4);
    return (sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3) << 4);
  };
  for (int sub = 0; sub < 8; ++sub) {
    const int n = sub >> 2, j = sub & 3, shift = 2 * j;
    const uint8_t m = static_cast<uint8_t>(1u << sub);
    const float dl0 = dall * (unpack_sc(2 * sub + 0) - 32);
    const float dl1 = dall * (unpack_sc(2 * sub + 1) - 32);
    for (int l = 0; l < 32; ++l) {
      const float dl = (l < 16) ? dl0 : dl1;
      const int q = static_cast<int>((qs[32 * n + l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
      *y++ = dl * q;
    }
  }
}

void q8_k(const uint8_t* b, float* y) {  // 256: f32 d, int8 qs[256], int16 bsums[16]
  float d;
  std::memcpy(&d, b, 4);
  for (int j = 0; j < 256; ++j) y[j] = d * static_cast<int8_t>(b[4 + j]);
}

void iq1_s(const uint8_t* b, float* y) {  // 256: fp16 d, qs[32], u16 qh[8]
  const float dall = f16_to_f32(rd16(b));
  const uint8_t* qs = b + 2;
  for (int ib = 0; ib < 8; ++ib) {
    const uint16_t qh = rd16(b + 34 + 2 * ib);
    const float dl = dall * (2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
    for (int il = 0; il < 4; ++il) {
      const uint32_t idx = qs[4 * ib + il] | (((qh >> (3 * il)) & 7) << 8);
      const uint32_t g = iq1s_grid_gpu[idx];
      for (int j = 0; j < 8; ++j) {
        const uint32_t nib = (g >> (((j & 3) * 8) + ((j >> 2) * 4))) & 0xF;
        y[j] = dl * (static_cast<float>(nib) + delta);
      }
      y += 8;
    }
  }
}

void iq1_m(const uint8_t* b, float* y) {  // 256: qs[32], qh[16], scales[8]
  const uint8_t* qs = b;
  const uint8_t* qh = b + 32;
  const uint16_t sc0 = rd16(b + 48), sc1 = rd16(b + 50), sc2 = rd16(b + 52), sc3 = rd16(b + 54);
  const uint16_t sc[4] = {sc0, sc1, sc2, sc3};
  const uint16_t scale_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000));
  const float dall = f16_to_f32(scale_u16);
  for (int ib = 0; ib < 8; ++ib) {
    const uint16_t s16 = sc[ib >> 1];
    const int sh_base = 6 * (ib & 1);
    for (int il = 0; il < 4; ++il) {
      const float dl = dall * (2 * ((s16 >> (sh_base + 3 * (il >> 1))) & 7) + 1);
      const uint8_t qhb = qh[2 * ib + (il >> 1)];
      const float delta = (qhb & (0x08 << (4 * (il & 1)))) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
      const uint32_t idx = qs[4 * ib + il] | (((qhb >> (4 * (il & 1))) & 7) << 8);
      const uint32_t g = iq1s_grid_gpu[idx];
      for (int j = 0; j < 8; ++j) {
        const uint32_t nib = (g >> (((j & 3) * 8) + ((j >> 2) * 4))) & 0xF;
        y[j] = dl * (static_cast<float>(nib) + delta);
      }
      y += 8;
    }
  }
}

void tq1_0(const uint8_t* b, float* y) {  // 256: qs[48], qh[4], fp16 d
  static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
  const float d = f16_to_f32(rd16(b + 52));
  for (int j = 0; j < 256; ++j) {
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
    const uint8_t shifted = static_cast<uint8_t>(b[byte_idx] * kPow3[digit]);
    const int code = ((static_cast<uint16_t>(shifted) * 3) >> 8) - 1;
    y[j] = d * static_cast<float>(code);
  }
}

void tq2_0(const uint8_t* b, float* y) {  // 256: qs[64], fp16 d
  const float d = f16_to_f32(rd16(b + 64));
  for (int j = 0; j < 256; ++j) {
    const int byte_idx = (j >> 7) * 32 + (j & 31);
    const int shift = 2 * ((j & 127) >> 5);
    const int code = ((b[byte_idx] >> shift) & 3) - 1;
    y[j] = d * static_cast<float>(code);
  }
}

void iq4_nl(const uint8_t* b, float* y) {  // 32: fp16 d, nibbles (low = first 16)
  const float d = f16_to_f32(rd16(b));
  for (int j = 0; j < 16; ++j) {
    y[j] = d * kvalues_iq4nl[b[2 + j] & 0xF];
    y[j + 16] = d * kvalues_iq4nl[b[2 + j] >> 4];
  }
}

void iq4_xs(const uint8_t* b, float* y) {  // 256: fp16 d, u16 scales_h, u8 scales_l[4], qs[128]
  const float d = f16_to_f32(rd16(b));
  const uint16_t sh = rd16(b + 2);
  const uint8_t* sl = b + 4;
  const uint8_t* qs = b + 8;
  for (int ib = 0; ib < 8; ++ib) {
    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * (ls - 32);
    for (int j = 0; j < 16; ++j) {
      y[j] = dl * kvalues_iq4nl[qs[j] & 0xF];
      y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
    }
    y += 32;
    qs += 16;
  }
}

void q4_k(const uint8_t* b, float* y) {  // 256: fp16 d, fp16 dmin, scales[12], qs[128]
  const float d = f16_to_f32(rd16(b)), mn = f16_to_f32(rd16(b + 2));
  const uint8_t* sc = b + 4;
  const uint8_t* q = b + 16;
  int is = 0;
  for (int j = 0; j < 256; j += 64) {
    uint8_t s, m;
    scale_min_k4(is, sc, s, m);
    const float d1 = d * s, m1 = mn * m;
    scale_min_k4(is + 1, sc, s, m);
    const float d2 = d * s, m2 = mn * m;
    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
    q += 32;
    is += 2;
  }
}

void q5_k(const uint8_t* b, float* y) {  // 256: fp16 d, fp16 dmin, scales[12], qh[32], qs[128]
  const float d = f16_to_f32(rd16(b)), mn = f16_to_f32(rd16(b + 2));
  const uint8_t* sc = b + 4;
  const uint8_t* qh = b + 16;
  const uint8_t* ql = b + 48;
  int is = 0;
  uint8_t u1 = 1, u2 = 2;
  for (int j = 0; j < 256; j += 64) {
    uint8_t s, m;
    scale_min_k4(is, sc, s, m);
    const float d1 = d * s, m1 = mn * m;
    scale_min_k4(is + 1, sc, s, m);
    const float d2 = d * s, m2 = mn * m;
    for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
    ql += 32;
    is += 2;
    u1 <<= 2;
    u2 <<= 2;
  }
}

void q6_k(const uint8_t* b, float* y) {  // 256: ql[128], qh[64], int8 scales[16], fp16 d
  const uint8_t* ql = b;
  const uint8_t* qh = b + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
  const float d = f16_to_f32(rd16(b + 208));
  for (int n = 0; n < 256; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = static_cast<int>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l] = d * sc[is] * q1;
      y[l + 32] = d * sc[is + 2] * q2;
      y[l + 64] = d * sc[is + 4] * q3;
      y[l + 96] = d * sc[is + 6] * q4;
    }
    y += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

void iq2_xxs(const uint8_t* b, float* y) {  // 256: fp16 d, u16 qs[32]
  const float d = f16_to_f32(rd16(b));
  const uint8_t* qs = b + 2;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const uint8_t* aux8 = qs + 8 * ib32;  // four grid indices, then the u32 of scale (top 4 bits) and signs
    const uint32_t a1 = rd32(qs + 8 * ib32 + 4);
    const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t* g = grid8(iq2xxs_grid, aux8[l]);
      const uint8_t signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
      for (int j = 0; j < 8; ++j) y[j] = db * g[j] * sgn(signs, j);
      y += 8;
    }
  }
}

void iq2_xs(const uint8_t* b, float* y) {  // 256: fp16 d, u16 qs[32], scales[8]
  const float d = f16_to_f32(rd16(b));
  const uint8_t* q8 = b + 2;
  const uint8_t* scales = b + 66;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const float db0 = d * (0.5f + (scales[ib32] & 0xF)) * 0.25f;
    const float db1 = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const uint16_t q = rd16(q8 + 2 * (4 * ib32 + l));
      const uint8_t* g = grid8(iq2xs_grid, q & 511);
      const uint8_t signs = ksigns_iq2xs[q >> 9];
      const float db = l < 2 ? db0 : db1;
      for (int j = 0; j < 8; ++j) y[j] = db * g[j] * sgn(signs, j);
      y += 8;
    }
  }
}

void iq2_s(const uint8_t* b, float* y) {  // 256: fp16 d, qs[64] (32 grid + 32 signs), qh[8], scales[8]
  const float d = f16_to_f32(rd16(b));
  const uint8_t* qs = b + 2;
  const uint8_t* qh = b + 66;
  const uint8_t* scales = b + 74;
  const uint8_t* signs = qs + 32;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const float db0 = d * (0.5f + (scales[ib32] & 0xF)) * 0.25f;
    const float db1 = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const float dl = l < 2 ? db0 : db1;
      const uint8_t* g = grid8(iq2s_grid, qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300));
      for (int j = 0; j < 8; ++j) y[j] = dl * g[j] * sgn(signs[l], j);
      y += 8;
    }
    qs += 4;
    signs += 4;
  }
}

void iq3_xxs(const uint8_t* b, float* y) {  // 256: fp16 d, qs[64] grid, u32[8] scales+signs
  const float d = f16_to_f32(rd16(b));
  const uint8_t* qs = b + 2;
  const uint8_t* sas = b + 2 + 64;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const uint32_t aux32 = rd32(sas + 4 * ib32);
    const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
      const uint8_t* g1 = grid4(iq3xxs_grid, qs[2 * l + 0]);
      const uint8_t* g2 = grid4(iq3xxs_grid, qs[2 * l + 1]);
      for (int j = 0; j < 4; ++j) {
        y[j + 0] = db * g1[j] * sgn(signs, j + 0);
        y[j + 4] = db * g2[j] * sgn(signs, j + 4);
      }
      y += 8;
    }
    qs += 8;
  }
}

void iq3_s(const uint8_t* b, float* y) {  // 256: fp16 d, qs[64], qh[8], signs[32], scales[4]
  const float d = f16_to_f32(rd16(b));
  const uint8_t* qs = b + 2;
  const uint8_t* qh = b + 66;
  const uint8_t* signs = b + 74;
  const uint8_t* scales = b + 106;
  for (int ib32 = 0; ib32 < 8; ib32 += 2) {
    const float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xF));
    const float db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
    for (int half = 0; half < 2; ++half) {
      const float db = half ? db2 : db1;
      for (int l = 0; l < 4; ++l) {
        const uint8_t* g1 = grid4(iq3s_grid, qs[2 * l + 0] | ((qh[half] << (8 - 2 * l)) & 256));
        const uint8_t* g2 = grid4(iq3s_grid, qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256));
        for (int j = 0; j < 4; ++j) {
          y[j + 0] = db * g1[j] * sgn(signs[l], j + 0);
          y[j + 4] = db * g2[j] * sgn(signs[l], j + 4);
        }
        y += 8;
      }
      qs += 8;
      signs += 4;
    }
    qh += 2;
  }
}

}  // namespace

float f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
  if (exp == 0) {
    if (man == 0) {
      f = sign;
    } else {  // subnormal: normalise
      exp = 127 - 15 + 1;
      while (!(man & 0x400)) {
        man <<= 1;
        --exp;
      }
      f = sign | (exp << 23) | ((man & 0x3FF) << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (man << 13) | (man ? 0x00400000u : 0u);
  } else {
    f = sign | ((exp - 15 + 127) << 23) | (man << 13);
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

float bf16_to_f32(uint16_t h) {
  const uint32_t f = static_cast<uint32_t>(h) << 16;
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

bool dequant_supported(uint32_t t) {
  switch (static_cast<GgmlType>(t)) {
    case GgmlType::F32: case GgmlType::F16: case GgmlType::BF16:
    case GgmlType::Q4_0: case GgmlType::Q4_1: case GgmlType::Q5_0: case GgmlType::Q5_1:
    case GgmlType::Q8_0: case GgmlType::Q8_1: case GgmlType::Q1_0: case GgmlType::Q2_0:
    case GgmlType::Q2_K: case GgmlType::Q3_K: case GgmlType::Q4_K: case GgmlType::Q5_K: case GgmlType::Q6_K: case GgmlType::Q8_K:
    case GgmlType::IQ1_S: case GgmlType::IQ1_M:
    case GgmlType::IQ2_XXS: case GgmlType::IQ2_XS: case GgmlType::IQ2_S: case GgmlType::IQ3_XXS: case GgmlType::IQ3_S:
    case GgmlType::IQ4_NL: case GgmlType::IQ4_XS:
    case GgmlType::TQ1_0: case GgmlType::TQ2_0:
    case GgmlType::MXFP4: case GgmlType::GGML_NVFP4: case GgmlType::NVFP4: case GgmlType::NVFP3:
    case GgmlType::FITQ_T2: case GgmlType::FITQ_T2P5: case GgmlType::FITQ_T3:
    case GgmlType::FITQ_T3P5: case GgmlType::FITQ_T4: case GgmlType::FITQ_T5:
    case GgmlType::VTQ_T2: case GgmlType::VTQ_T2P5: case GgmlType::VTQ_T3:
    case GgmlType::VTQ_T3P5: case GgmlType::VTQ_T4: case GgmlType::VTQ_T5:
    case GgmlType::MXFP8:
      return true;
    default:
      return false;
  }
}

void dequant_row(uint32_t t, const uint8_t* src, float* dst, int64_t n) {
  const auto info = ggml_type_info(t);
  if (!info || !dequant_supported(t)) fail("dequant: type {} not supported", ggml_type_name(t));
  if (n < 0) fail("dequant: negative element count {}", n);
  if (n == 0) return;
  if (n % info->block_elems) fail("dequant: {} elements is not a whole number of {} blocks", n, info->name);
  const int64_t nb = n / info->block_elems;
  const uint32_t bb = info->block_bytes, be = info->block_elems;
  switch (static_cast<GgmlType>(t)) {
    case GgmlType::F32:
      std::memcpy(dst, src, static_cast<size_t>(n) * 4);
      return;
    case GgmlType::F16:
      for (int64_t i = 0; i < n; ++i) dst[i] = f16_to_f32(rd16(src + 2 * i));
      return;
    case GgmlType::BF16:
      for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(rd16(src + 2 * i));
      return;
    default:
      break;
  }
  void (*fn)(const uint8_t*, float*) = nullptr;
  switch (static_cast<GgmlType>(t)) {
    case GgmlType::Q4_0: fn = q4_0; break;
    case GgmlType::Q4_1: fn = q4_1; break;
    case GgmlType::Q5_0: fn = q5_0; break;
    case GgmlType::Q5_1: fn = q5_1; break;
    case GgmlType::Q8_0: fn = q8_0; break;
    case GgmlType::Q8_1: fn = q8_1; break;
    case GgmlType::Q1_0: fn = q1_0; break;
    case GgmlType::Q2_0: fn = q2_0; break;
    case GgmlType::Q2_K: fn = q2_k; break;
    case GgmlType::Q3_K: fn = q3_k; break;
    case GgmlType::Q4_K: fn = q4_k; break;
    case GgmlType::Q5_K: fn = q5_k; break;
    case GgmlType::Q6_K: fn = q6_k; break;
    case GgmlType::Q8_K: fn = q8_k; break;
    case GgmlType::IQ1_S: fn = iq1_s; break;
    case GgmlType::IQ1_M: fn = iq1_m; break;
    case GgmlType::IQ4_NL: fn = iq4_nl; break;
    case GgmlType::IQ4_XS: fn = iq4_xs; break;
    case GgmlType::IQ2_XXS: fn = iq2_xxs; break;
    case GgmlType::IQ2_XS: fn = iq2_xs; break;
    case GgmlType::IQ2_S: fn = iq2_s; break;
    case GgmlType::IQ3_XXS: fn = iq3_xxs; break;
    case GgmlType::IQ3_S: fn = iq3_s; break;
    case GgmlType::TQ1_0: fn = tq1_0; break;
    case GgmlType::TQ2_0: fn = tq2_0; break;
    case GgmlType::MXFP4: fn = nvfp::dequant_block_mxfp4; break;
    case GgmlType::GGML_NVFP4: fn = nvfp::dequant_block_ggml_nvfp4; break;
    case GgmlType::NVFP4: fn = nvfp::dequant_block_nvfp4; break;
    case GgmlType::NVFP3: fn = nvfp::dequant_block_nvfp3; break;
    case GgmlType::FITQ_T2: fn = fitq::dequant_block_fitq_t2; break;
    case GgmlType::FITQ_T2P5: fn = fitq::dequant_block_fitq_t2p5; break;
    case GgmlType::FITQ_T3: fn = fitq::dequant_block_fitq_t3; break;
    case GgmlType::FITQ_T3P5: fn = fitq::dequant_block_fitq_t3p5; break;
    case GgmlType::FITQ_T4: fn = fitq::dequant_block_fitq_t4; break;
    case GgmlType::FITQ_T5: fn = fitq::dequant_block_fitq_t5; break;
    case GgmlType::VTQ_T2: fn = vtq::dequant_block_vtq_t2; break;
    case GgmlType::VTQ_T2P5: fn = vtq::dequant_block_vtq_t2p5; break;
    case GgmlType::VTQ_T3: fn = vtq::dequant_block_vtq_t3; break;
    case GgmlType::VTQ_T3P5: fn = vtq::dequant_block_vtq_t3p5; break;
    case GgmlType::VTQ_T4: fn = vtq::dequant_block_vtq_t4; break;
    case GgmlType::VTQ_T5: fn = vtq::dequant_block_vtq_t5; break;
    case GgmlType::MXFP8: fn = nvfp4::decode_block_mxfp8; break;
    default: fail("dequant: type {} not supported", ggml_type_name(t));
  }
  for (int64_t i = 0; i < nb; ++i) fn(src + i * bb, dst + i * be);
}

bool dequant_l4_supported(uint32_t t) {
  const int ty = static_cast<int>(t);
  return kern::lane::is_lane(ty) || kern::lane::is_nl3(ty) || kern::lane::is_nl4(ty);
}

void dequant_row_l4(uint32_t t, const uint8_t* mat, int64_t r, float* dst, int64_t ncols, int64_t nrows) {
  const int ty = static_cast<int>(t);
  if (!dequant_l4_supported(t)) fail("dequant_row_l4: type {} is not a lane-laid type", ggml_type_name(t));
  if (r < 0 || r > static_cast<int64_t>(std::numeric_limits<int>::max()))
    fail("dequant_row_l4: row index {} out of range", r);
  if (ncols != nl3::kCols) fail("dequant_row_l4: lane rows are {} wide, got {}", nl3::kCols, ncols);
  if (nrows >= 0 && ((nrows % 4) != 0 || r >= nrows))
    fail("dequant_row_l4: row {} out of range or nrows {} not divisible by 4", r, nrows);
  if (kern::lane::is_nl3(ty)) {
    nl3::row(ty, mat, static_cast<int>(r), dst);
    return;
  }
  if (kern::lane::is_nl4(ty)) {
    nl4::row(ty, mat, static_cast<int>(r), dst);
    return;
  }
  // 48-50: the row back to its GGUF blocks, then the base type's decoder
  const int base = kern::lane::base(ty);
  thread_local std::vector<uint8_t> canon;
  canon.resize(static_cast<size_t>(ncols / 256 * kern::lane::block_bytes(base)));
  kern::lane::canonical_row(base, mat, static_cast<int>(r), canon.data());
  dequant_row(static_cast<uint32_t>(base), canon.data(), dst, ncols);
}

uint16_t fp32_to_fp16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    const uint32_t half_bit = 1u << (shift - 1);
    uint32_t sub = (mant + half_bit - 1u + ((mant >> shift) & 1u)) >> shift;
    return static_cast<uint16_t>(sign | sub);
  }
  if (exp >= 31) {
    if (((x >> 23) & 0xFFu) == 0xFFu && mant != 0) {
      return static_cast<uint16_t>(sign | 0x7E00u);
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x800000u) {
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

uint16_t fp32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

size_t row_bytes(uint32_t type, int ncols) {
  if (ncols < 0) fail("quant::row_bytes: negative ncols={}", ncols);
  auto ti = ggml_type_info(type);
  if (!ti.has_value()) fail("quant::row_bytes: unknown ggml type {}", type);
  if (static_cast<uint32_t>(ncols) % ti->block_elems != 0) {
    fail("quant::row_bytes: ncols={} is not divisible by block_elems={} for {}",
         ncols, ti->block_elems, ti->name);
  }
  return (static_cast<size_t>(ncols) / ti->block_elems) * ti->block_bytes;
}

void dequant_row_scaled(uint32_t type, const uint8_t* src, int ncols, float scale2, float* dst) {
  if (static_cast<GgmlType>(type) == GgmlType::GGML_NVFP4) {
    if (ncols % 64 != 0) fail("dequant_row_scaled GGML_NVFP4: ncols={} % 64 != 0", ncols);
    for (int b = 0; b < ncols / 64; ++b) {
      nvfp4::decode_block_nvfp4(src + static_cast<size_t>(b) * 36, scale2, dst + b * 64);
    }
    return;
  }
  dequant_row(type, src, ncols, dst);
  if (scale2 != 1.0f) {
    for (int i = 0; i < ncols; ++i) dst[i] *= scale2;
  }
}

void quantize_row_q8_0(const float* src, int ncols, uint8_t* dst) {
  if (ncols % 32 != 0) fail("quantize_row_q8_0: ncols={} % 32 != 0", ncols);
  const int nb = ncols / 32;
  for (int b = 0; b < nb; ++b) {
    const float* x = src + b * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    const uint16_t dh = fp32_to_fp16(d);
    const float df = f16_to_f32(dh);
    const float id = (df > 0.0f) ? (1.0f / df) : 0.0f;
    uint8_t* blk = dst + static_cast<size_t>(b) * 34;
    blk[0] = static_cast<uint8_t>(dh & 0xFFu);
    blk[1] = static_cast<uint8_t>(dh >> 8);
    int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
    for (int j = 0; j < 32; ++j) {
      int q = static_cast<int>(std::nearbyint(x[j] * id));
      q = std::clamp(q, -127, 127);
      qs[j] = static_cast<int8_t>(q);
    }
  }
}

namespace {

template <int TYPE>
void encode_blk_host_1opt(const float* x128, uint8_t* out_blk) {
  using Tr = fitq::Traits<TYPE>;
  float rot[128];
  std::memcpy(rot, x128, sizeof(rot));
  fitq::rot128_fwd(rot);

  double sq = 0.0;
  for (int i = 0; i < 128; ++i) sq += static_cast<double>(rot[i]) * rot[i];
  const float rms = static_cast<float>(std::sqrt(sq / 128.0));
  float d = rms * Tr::kDefaultUnit;
  if (d < 6.0e-8f) {
    std::memset(out_blk, 0, Tr::kBlockBytes);
    return;
  }

  uint32_t w[Tr::kW128] = {};
  for (int i = 0; i < Tr::kW128; ++i) {
    uint32_t seed = 0x9E3779B9u ^ (static_cast<uint32_t>(i) * 0x85EBCA6Bu);
    for (int k = 0; k < 4; ++k) {
      uint32_t bits = 0;
      std::memcpy(&bits, &rot[(i * 4 + k) & 127], 4);
      seed ^= bits + 0x9E3779B9u + (seed << 6) + (seed >> 2);
    }
    w[i] = seed;
  }

  auto eval_mse = [&](const uint32_t* cw, float scale) -> double {
    double err = 0.0;
    for (int t = 0; t < 32; ++t) {
      const uint32_t q = Tr::decode_step(cw, t);
      for (int v = 0; v < 4; ++v) {
        const float qf = (static_cast<float>((q >> (8 * v)) & 0xFFu) - Tr::kCentre) * scale;
        const double df = static_cast<double>(rot[4 * t + v]) - qf;
        err += df * df;
      }
    }
    return err;
  };

  const int coarse_words = (TYPE == fitq::kFITQ_T3P5) ? 6 :
                           ((TYPE == fitq::kFITQ_T4 || TYPE == fitq::kFITQ_T5) ? 8 : Tr::kW128);
  auto solve_fine = [&]() {
    if constexpr (TYPE == fitq::kFITQ_T3P5 || TYPE == fitq::kFITQ_T4) {
      for (int i = 0; i < 8; ++i) w[coarse_words + i] = 0u;
      for (int t = 0; t < 32; ++t) {
        const uint32_t q0 = Tr::decode_step(w, t);
        uint32_t fpack = 0u;
        for (int v = 0; v < 4; ++v) {
          const float base = static_cast<float>((q0 >> (8 * v)) & 0xFFu) - Tr::kCentre;
          const float target = rot[4 * t + v] / d;
          int fv = static_cast<int>(std::nearbyint((target - base) * 0.25f));
          fv = std::clamp(fv, 0, 3);
          fpack |= static_cast<uint32_t>(fv) << (8 * v);
        }
        uint32_t word_bits = 0u;
        for (int v = 0; v < 4; ++v) {
          word_bits |= ((fpack >> (8 * v)) & 3u) << (8 * v + 2 * (t & 3));
        }
        w[coarse_words + (t >> 2)] |= word_bits;
      }
    } else if constexpr (TYPE == fitq::kFITQ_T5) {
      uint32_t* wf = w + 8;
      for (int i = 0; i < 12; ++i) wf[i] = 0u;
      for (int t = 0; t < 32; ++t) {
        const uint32_t q0 = Tr::decode_step(w, t);
        uint32_t fv4 = 0u;
        for (int v = 0; v < 4; ++v) {
          const float base = static_cast<float>((q0 >> (8 * v)) & 0xFFu) - Tr::kCentre;
          const float target = rot[4 * t + v] / d;
          int fv = static_cast<int>(std::nearbyint((target - base) / 7.0f));
          fv = std::clamp(fv, 0, 7);
          fv4 |= static_cast<uint32_t>(fv) << (8 * v);
        }
        const int g = t >> 3;
        const int s = t & 7;
        switch (s) {
          case 0: wf[3 * g + 0] |= fv4 & 0x07070707u; break;
          case 1: wf[3 * g + 0] |= (fv4 & 0x07070707u) << 3; break;
          case 2: wf[3 * g + 1] |= fv4 & 0x07070707u; break;
          case 3: wf[3 * g + 1] |= (fv4 & 0x07070707u) << 3; break;
          case 4: wf[3 * g + 2] |= fv4 & 0x07070707u; break;
          case 5: wf[3 * g + 2] |= (fv4 & 0x07070707u) << 3; break;
          case 6:
            wf[3 * g + 0] |= (fv4 & 0x03030303u) << 6;
            wf[3 * g + 1] |= (fv4 & 0x04040404u) << 4;
            break;
          default:
            wf[3 * g + 1] |= (fv4 & 0x01010101u) << 7;
            wf[3 * g + 2] |= (fv4 & 0x06060606u) << 5;
            break;
        }
      }
    }
  };

  solve_fine();
  double best = eval_mse(w, d);
  for (int round = 0; round < 2; ++round) {
    for (int wi = 0; wi < coarse_words; ++wi) {
      for (int bit = 0; bit < 32; ++bit) {
        w[wi] ^= (1u << bit);
        solve_fine();
        const double cand = eval_mse(w, d);
        if (cand < best) {
          best = cand;
        } else {
          w[wi] ^= (1u << bit);
        }
      }
    }
    solve_fine();
  }

  double xy = 0.0, yy = 0.0;
  for (int t = 0; t < 32; ++t) {
    const uint32_t q = Tr::decode_step(w, t);
    for (int v = 0; v < 4; ++v) {
      const double y = static_cast<double>((q >> (8 * v)) & 0xFFu) - Tr::kCentre;
      xy += static_cast<double>(rot[4 * t + v]) * y;
      yy += y * y;
    }
  }
  const float d_opt = (yy > 1e-20 && xy > 0.0) ? static_cast<float>(xy / yy) : d;
  const uint16_t dh = fp32_to_fp16(d_opt);
  out_blk[0] = static_cast<uint8_t>(dh & 0xFFu);
  out_blk[1] = static_cast<uint8_t>(dh >> 8);
  for (int i = 0; i < Tr::kW128; ++i) {
    out_blk[2 + 4 * i + 0] = static_cast<uint8_t>(w[i] & 0xFFu);
    out_blk[2 + 4 * i + 1] = static_cast<uint8_t>((w[i] >> 8) & 0xFFu);
    out_blk[2 + 4 * i + 2] = static_cast<uint8_t>((w[i] >> 16) & 0xFFu);
    out_blk[2 + 4 * i + 3] = static_cast<uint8_t>((w[i] >> 24) & 0xFFu);
  }
}

}  // namespace

void encode_fitq128_host_test(uint32_t type, const float* src, int ncols, uint8_t* dst) {
  if (ncols % 128 != 0) fail("encode_fitq128_host_test: ncols={} % 128 != 0", ncols);
  const int nb = ncols / 128;
  for (int b = 0; b < nb; ++b) {
    switch (type) {
      case fitq::kFITQ_T2: encode_blk_host_1opt<fitq::kFITQ_T2>(src + b * 128, dst + static_cast<size_t>(b) * 34); break;
      case fitq::kFITQ_T2P5: encode_blk_host_1opt<fitq::kFITQ_T2P5>(src + b * 128, dst + static_cast<size_t>(b) * 42); break;
      case fitq::kFITQ_T3: encode_blk_host_1opt<fitq::kFITQ_T3>(src + b * 128, dst + static_cast<size_t>(b) * 50); break;
      case fitq::kFITQ_T3P5: encode_blk_host_1opt<fitq::kFITQ_T3P5>(src + b * 128, dst + static_cast<size_t>(b) * 58); break;
      case fitq::kFITQ_T4: encode_blk_host_1opt<fitq::kFITQ_T4>(src + b * 128, dst + static_cast<size_t>(b) * 66); break;
      case fitq::kFITQ_T5: encode_blk_host_1opt<fitq::kFITQ_T5>(src + b * 128, dst + static_cast<size_t>(b) * 82); break;
      default: fail("encode_fitq128_host_test: unsupported type={}", type);
    }
  }
}

}  // namespace vx::quant
