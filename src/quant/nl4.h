#pragma once
// NL4 non-linear 4-bit expert gate / up quantization format: host and device decoder and MSE encoder.
// Extends NL3's 4-row interleaved lane-group layout (quant/nl3.h) to 16-level non-linear 4-bit codes
// (kvalues_iq4nl int8 codebook) with zero tail loads (exactly 5 x 16B = 80B coalesced uint4 loads per lane):
//
//   type 56 NL4_32 (4.1875 bpw, 134 B / 256 vals, group 5360 B): per-256 fp16 d, per-32 4-bit odd mult (1 + 2m)
//   type 57 NL4_16 (4.3125 bpw, 138 B / 256 vals, group 5520 B): per-256 fp16 d, per-16 4-bit odd mult (1 + 2m)
//
// Value reconstruction (bit-for-bit identical on host and device):
//   value = (f32(d) * f32(1 + 2m)) * (f32(T4[c]) / 127.0f)
// where T4[0..15] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.
//
// 4-row group layout (K = 2560 = 80 items of 32 values; lane t = k & 15, item j = {0,3,1,4,2}[k >> 4]):
//   W[i][j][t] x 16 B : offset ((i * 5 + j) * 16 + t) * 16, total 5,120 B (byte b: lo nibble = elem b, hi = elem b+16)
//   d                 : offset 5120 + i * 20 + (t >> 3) * 10 + 2 * j (80 B total)
//   m                 : offset 5200 + NL4_32: i * 40 + (4 * (t >> 3) + ((t & 7) >> 1)) * 5 + j (160 B total)
//                                     NL4_16: i * 80 + 5 * t + j (320 B total; lo nibble = 0..15, hi nibble = 16..31)
#include <cmath>
#include <cstdint>
#include <cstring>

#include "kern/expert_lane_layout.h"  // kNL4_32 / kNL4_16, is_nl4, VX_LANE_HD
#include "quant/nl3.h"                // half_float / float_half / bits_float

namespace vx::quant::nl4 {

using kern::lane::is_nl4;
using kern::lane::kNL4_16;
using kern::lane::kNL4_32;

inline constexpr int kCols = 2560, kItems = kCols / 32;
inline constexpr int kDD = 5120, kCC = 5200;

VX_LANE_HD constexpr int grain(int type) { return type == kNL4_32 ? 32 : 16; }
VX_LANE_HD constexpr int block_bytes(int type) { return type == kNL4_32 ? 134 : 138; }
VX_LANE_HD constexpr int group_bytes(int type) { return kCC + 4 * (type == kNL4_32 ? 40 : 80); }
VX_LANE_HD constexpr int row_bytes(int type) { return group_bytes(type) / 4; }

// 16-level non-linear codebook (ggml IQ4_NL kvalues_iq4nl)
VX_LANE_HD constexpr int level_i8(int c) {
  constexpr int8_t kTab[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  return static_cast<int>(kTab[c & 15]);
}

// Exact IEEE-754 float32 bits of float(level_i8(c)) / 127.0f
VX_LANE_HD inline float level(int c) {
  constexpr uint32_t kBits[16] = {
      0xBF800000u,  // -127 / 127
      0xBF51A347u,  // -104 / 127
      0xBF274E9Du,  //  -83 / 127
      0xBF03060Cu,  //  -65 / 127
      0xBEC58B16u,  //  -49 / 127
      0xBE8D1A34u,  //  -35 / 127
      0xBE3162C6u,  //  -22 / 127
      0xBDA14285u,  //  -10 / 127
      0x3C010204u,  //   +1 / 127
      0x3DD1A347u,  //  +13 / 127
      0x3E499326u,  //  +25 / 127
      0x3E993265u,  //  +38 / 127
      0x3ED5AB57u,  //  +53 / 127
      0x3F0B162Cu,  //  +69 / 127
      0x3F3366CEu,  //  +89 / 127
      0x3F63C78Fu,  // +113 / 127
  };
  return nl3::bits_float(kBits[c & 15]);
}

struct Item {
  const uint8_t* gb;
  int i, t, j;
};

VX_LANE_HD inline Item locate(int type, const uint8_t* mat, int r, int k) {
  const int q = k >> 4;
  return {mat + static_cast<int64_t>(r >> 2) * group_bytes(type), r & 3, k & 15,
          q == 0 ? 0 : q == 1 ? 3 : q == 2 ? 1 : q == 3 ? 4 : 2};
}

VX_LANE_HD inline const uint8_t* item_bytes(const Item& it) {
  return it.gb + ((it.i * 5 + it.j) * 16 + it.t) * 16;
}

VX_LANE_HD inline uint16_t item_d(const Item& it) {
  const uint8_t* p = it.gb + kDD + it.i * 20 + (it.t >> 3) * 10 + 2 * it.j;
  return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

VX_LANE_HD inline void item_mults(int type, const Item& it, int (&m)[2]) {
  const uint8_t* cc = it.gb + kCC;
  if (type == kNL4_32) {
    const uint8_t b = cc[it.i * 40 + (4 * (it.t >> 3) + ((it.t & 7) >> 1)) * 5 + it.j];
    const int mv = (it.t & 1) ? (b >> 4) : (b & 15);
    m[0] = mv;
    m[1] = mv;
  } else {
    const uint8_t b = cc[it.i * 80 + 5 * it.t + it.j];
    m[0] = b & 15;
    m[1] = b >> 4;
  }
}

VX_LANE_HD inline void item_codes(const Item& it, uint8_t (&c)[32]) {
  const uint8_t* p = item_bytes(it);
  for (int b = 0; b < 16; ++b) {
    c[b] = static_cast<uint8_t>(p[b] & 0x0fu);
    c[b + 16] = static_cast<uint8_t>(p[b] >> 4);
  }
}

VX_LANE_HD inline void deq32(int type, const uint8_t* mat, int r, int k, float (&y)[32]) {
  const Item it = locate(type, mat, r, k);
  uint8_t c[32];
  int m[2];
  item_codes(it, c);
  item_mults(type, it, m);
  const float d = nl3::half_float(item_d(it));
  const float s0 = d * static_cast<float>(1 + 2 * m[0]);
  const float s1 = d * static_cast<float>(1 + 2 * m[1]);
  for (int v = 0; v < 16; ++v) {
    y[v] = s0 * level(c[v]);
    y[v + 16] = s1 * level(c[v + 16]);
  }
}

VX_LANE_HD inline void row(int type, const uint8_t* mat, int r, float* y) {
  for (int k = 0; k < kItems; ++k) {
    float t[32];
    deq32(type, mat, r, k, t);
    for (int v = 0; v < 32; ++v) y[32 * k + v] = t[v];
  }
}

// Nearest codebook index in T4[0..15] for normalized value u = x / scale (sorted ascending in [-1.0, +113/127])
inline uint8_t nearest_code(float u) {
  // Midpoints between consecutive level(c) values
  constexpr float kMid[15] = {
      (-127.0f - 104.0f) / 254.0f, (-104.0f - 83.0f) / 254.0f, (-83.0f - 65.0f) / 254.0f, (-65.0f - 49.0f) / 254.0f,
      (-49.0f - 35.0f) / 254.0f,   (-35.0f - 22.0f) / 254.0f,  (-22.0f - 10.0f) / 254.0f, (-10.0f + 1.0f) / 254.0f,
      (1.0f + 13.0f) / 254.0f,     (13.0f + 25.0f) / 254.0f,   (25.0f + 38.0f) / 254.0f,  (38.0f + 53.0f) / 254.0f,
      (53.0f + 69.0f) / 254.0f,    (69.0f + 89.0f) / 254.0f,   (89.0f + 113.0f) / 254.0f,
  };
  // Binary search (4 comparisons)
  int lo = 0, hi = 15;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (u > kMid[mid]) lo = mid + 1;
    else hi = mid;
  }
  return static_cast<uint8_t>(lo);
}

// Quantize a 4-row group (4 x 2560 fp32 values) into `gb` (group_bytes(type) bytes) for NL4_32 / NL4_16.
// Optional `imp` (2560 fp32 diagonal importance weights = E[x_k^2]) enables importance-weighted RTN.
inline void quantize_group4_nl4(int type, const float* x4, uint8_t* gb, const float* imp = nullptr) {
  const int gbytes = group_bytes(type);
  std::memset(gb, 0, static_cast<size_t>(gbytes));
  const int g = grain(type);
  const int nsub = 32 / g;  // 1 (NL4_32) or 2 (NL4_16)
  float lv[16];
  for (int c = 0; c < 16; ++c) lv[c] = level(c);
  constexpr float kMaxPos = 113.0f / 127.0f;
  constexpr float kMaxNeg = 1.0f;  // |-127 / 127|

  for (int i = 0; i < 4; ++i) {
    const float* row_x = x4 + static_cast<int64_t>(i) * kCols;
    for (int q = 0; q < 5; ++q) {
      const int j = (q == 0 ? 0 : q == 1 ? 3 : q == 2 ? 1 : q == 3 ? 4 : 2);
      for (int t_hi = 0; t_hi < 2; ++t_hi) {
        // 256-value superblock = 8 items: t = 8 * t_hi + 0..7, item k = 16 * q + t
        float sb_x[8][32];
        float sb_w[8][32];
        float d_need = 0.0f;
        for (int tl = 0; tl < 8; ++tl) {
          const int t = 8 * t_hi + tl;
          const int k = 16 * q + t;
          for (int v = 0; v < 32; ++v) {
            const float val = row_x[32 * k + v];
            sb_x[tl][v] = val;
            sb_w[tl][v] = imp ? imp[32 * k + v] : 1.0f;
            const float req = (val >= 0.0f) ? (val / (31.0f * kMaxPos)) : (-val / (31.0f * kMaxNeg));
            if (req > d_need) d_need = req;
          }
        }
        uint16_t best_dh = 0;
        double best_err = 1e300;
        int best_m[8][2]{};
        uint8_t best_c[8][32]{};

        if (d_need > 0.0f) {
          for (int step = 0; step < 9; ++step) {
            const float alpha = 0.72f + 0.04f * static_cast<float>(step);
            const uint16_t dh = nl3::float_half(d_need * alpha);
            const float d = nl3::half_float(dh);
            if (!(d > 0.0f)) continue;
            double total_err = 0.0;
            int cur_m[8][2]{};
            uint8_t cur_c[8][32]{};
            for (int tl = 0; tl < 8; ++tl) {
              for (int sub = 0; sub < nsub; ++sub) {
                const int v0 = sub * g;
                double best_sub_err = 1e300;
                int bm = 0;
                uint8_t bc[32]{};
                for (int m = 0; m < 16; ++m) {
                  const float sc = d * static_cast<float>(1 + 2 * m);
                  const float isc = 1.0f / sc;
                  double serr = 0.0;
                  uint8_t tc[32];
                  for (int u = 0; u < g; ++u) {
                    const float val = sb_x[tl][v0 + u];
                    const uint8_t cc = nearest_code(val * isc);
                    tc[u] = cc;
                    const double diff = static_cast<double>(val) - static_cast<double>(sc * lv[cc]);
                    serr += static_cast<double>(sb_w[tl][v0 + u]) * diff * diff;
                  }
                  if (serr < best_sub_err) {
                    best_sub_err = serr;
                    bm = m;
                    std::memcpy(bc, tc, static_cast<size_t>(g));
                  }
                }
                cur_m[tl][sub] = bm;
                std::memcpy(cur_c[tl] + v0, bc, static_cast<size_t>(g));
                total_err += best_sub_err;
              }
            }
            if (total_err < best_err) {
              best_err = total_err;
              best_dh = dh;
              std::memcpy(best_m, cur_m, sizeof(best_m));
              std::memcpy(best_c, cur_c, sizeof(best_c));
            }
          }
        }

        // Write d
        uint8_t* dp = gb + kDD + i * 20 + t_hi * 10 + 2 * j;
        dp[0] = static_cast<uint8_t>(best_dh & 0xffu);
        dp[1] = static_cast<uint8_t>(best_dh >> 8);

        // Write W chunks and m bytes
        uint8_t* cc_base = gb + kCC;
        for (int tl = 0; tl < 8; ++tl) {
          const int t = 8 * t_hi + tl;
          uint8_t* dst = gb + ((i * 5 + j) * 16 + t) * 16;
          for (int b = 0; b < 16; ++b) {
            dst[b] = static_cast<uint8_t>((best_c[tl][b] & 0x0fu) | ((best_c[tl][b + 16] & 0x0fu) << 4));
          }
          if (type == kNL4_32) {
            uint8_t& mb = cc_base[i * 40 + (4 * t_hi + (tl >> 1)) * 5 + j];
            if (tl & 1) mb = static_cast<uint8_t>((mb & 0x0fu) | ((best_m[tl][0] & 15) << 4));
            else mb = static_cast<uint8_t>((mb & 0xf0u) | (best_m[tl][0] & 15));
          } else {
            cc_base[i * 80 + 5 * t + j] =
                static_cast<uint8_t>((best_m[tl][0] & 15) | ((best_m[tl][1] & 15) << 4));
          }
        }
      }
    }
  }
}

}  // namespace vx::quant::nl4
