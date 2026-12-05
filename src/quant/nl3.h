#pragma once
// NL3 non-linear 3-bit expert gate / up quantization format: host and device decoder and MSE encoder.
// Uses a 4-row interleaved lane-group layout compatible with warp-coalesced expert GEMV loads.
//
//   type 51 NL3_32 / 52 NL3_16 / 53 NL3_8: per value a 3-bit code c into a fixed int8 table T, per 256 values an fp16 d,
//   per 32 / 16 / 8 values a 4-bit odd multiplier 1 + 2m; value = (f32(d) * f32(1 + 2m)) * (T[c] / 127), multiplied in
//   that order (the quantizer's reconstruction bit for bit). T[c] / 127 is a table of fp32 bits, so a fast-math device
//   build gives the same values as the host.
//
// Rows are 2560 values (80 items of 32) in groups of 4 rows; group bytes 4080 / 4240 / 4560 (= 4 x the row bytes). A row
// has no address of its own: every function takes the matrix base and the row number.
#include <cstdint>
#include <cstring>

#include "kern/expert_lane_layout.h"  // kNL3_32 / 16 / 8, is_nl3, VX_LANE_HD

namespace vx::quant::nl3 {

using kern::lane::is_nl3;
using kern::lane::kNL3_16;
using kern::lane::kNL3_32;
using kern::lane::kNL3_8;

inline constexpr int kCols = 2560, kItems = kCols / 32;
VX_LANE_HD constexpr int grain(int type) { return type == kNL3_32 ? 32 : type == kNL3_16 ? 16 : 8; }
VX_LANE_HD constexpr int block_bytes(int type) { return type == kNL3_32 ? 102 : type == kNL3_16 ? 106 : 114; }
VX_LANE_HD constexpr int group_bytes(int type) { return 3920 + 4 * (type == kNL3_32 ? 40 : type == kNL3_16 ? 80 : 160); }
VX_LANE_HD constexpr int row_bytes(int type) { return group_bytes(type) / 4; }

VX_LANE_HD inline float bits_float(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float f;
  std::memcpy(&f, &u, 4);
  return f;
#endif
}
// T[c] / 127 (fp32 bits of float(T[c]) / 127.f). Tables: NL3_32 +-12 38 68 108, NL3_16 +-13 41 72 113, NL3_8 +-14 43 75 115
VX_LANE_HD inline float level(int type, int c) {
  const int a = c < 4 ? 3 - c : c - 4;  // |level| index 0 = smallest
  uint32_t u;
  if (type == kNL3_32) u = a == 0 ? 0x3DC18306u : a == 1 ? 0x3E993265u : a == 2 ? 0x3F091224u : 0x3F59B367u;
  else if (type == kNL3_16) u = a == 0 ? 0x3DD1A347u : a == 1 ? 0x3EA54A95u : a == 2 ? 0x3F112245u : 0x3F63C78Fu;
  else u = a == 0 ? 0x3DE1C387u : a == 1 ? 0x3EAD5AB5u : a == 2 ? 0x3F172E5Du : 0x3F67CF9Fu;
  return bits_float(c < 4 ? u | 0x80000000u : u);
}
// T[c] as int8 (the kernel's words; for checks)
VX_LANE_HD inline int level_i8(int type, int c) {
  const int a = c < 4 ? 3 - c : c - 4;
  const int m = type == kNL3_32 ? (a == 0 ? 12 : a == 1 ? 38 : a == 2 ? 68 : 108)
              : type == kNL3_16 ? (a == 0 ? 13 : a == 1 ? 41 : a == 2 ? 72 : 113)
                                : (a == 0 ? 14 : a == 1 ? 43 : a == 2 ? 75 : 115);
  return c < 4 ? -m : m;
}
VX_LANE_HD inline float half_float(uint16_t h) {  // exact (subnormals too)
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  uint32_t f;
  if (e == 0) {
    if (m == 0) {
      f = s << 31;
    } else {
      int ee = -1;
      uint32_t mm = m;
      do { ++ee; mm <<= 1; } while (!(mm & 1024));
      f = (s << 31) | (static_cast<uint32_t>(127 - 15 - ee) << 23) | ((mm & 1023) << 13);
    }
  } else if (e == 31) {
    f = (s << 31) | 0x7f800000u | (m << 13);
  } else {
    f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
  }
  return bits_float(f);
}

// Where item k (values 32k..32k+31) of row r lives: pack_g3 puts row item k = t + 8 kbx(j) (kbx = 0 4 8 2 6) at lane t,
// lane item j of row i = r & 3 in group r >> 2.
struct Item {
  const uint8_t* gb;
  int i, t, j;
};
VX_LANE_HD inline Item locate(int type, const uint8_t* mat, int r, int k) {
  const int q = k >> 4;
  return {mat + static_cast<int64_t>(r >> 2) * group_bytes(type), r & 3, k & 15, q == 0 ? 0 : q == 1 ? 3 : q == 2 ? 1 : q == 3 ? 4 : 2};
}
// byte o (0-59) of lane t's chunk in row i: words 0-47 (16 B per lane and word), then the T8 (48-55) and T4 (56-59) tails
VX_LANE_HD inline uint8_t chunk(const Item& it, int o) {
  return o < 48 ? it.gb[((it.i * 3 + (o >> 4)) * 16 + it.t) * 16 + (o & 15)]
       : o < 56 ? it.gb[3072 + it.i * 128 + 8 * it.t + (o - 48)]
                : it.gb[3584 + it.i * 64 + 4 * it.t + (o - 56)];
}
VX_LANE_HD inline uint32_t chunk32(const Item& it, int o) {
  return static_cast<uint32_t>(chunk(it, o)) | static_cast<uint32_t>(chunk(it, o + 1)) << 8 |
         static_cast<uint32_t>(chunk(it, o + 2)) << 16 | static_cast<uint32_t>(chunk(it, o + 3)) << 24;
}
// the 4-bit multiplier codes of the item's 32 values, in sub-blocks of the grain (1 / 2 / 4 codes)
VX_LANE_HD inline void item_mults(int type, const Item& it, int (&m)[4]) {
  const uint8_t* cc = it.gb + 3920;
  if (type == kNL3_32) {
    const uint8_t b = cc[it.i * 40 + (4 * (it.t >> 3) + ((it.t & 7) >> 1)) * 5 + it.j];
    m[0] = (it.t & 1) ? b >> 4 : b & 15;
  } else if (type == kNL3_16) {
    const uint8_t b = cc[it.i * 80 + 5 * it.t + it.j];
    m[0] = b & 15, m[1] = b >> 4;
  } else {
    for (int s = 0; s < 2; ++s) {
      const uint8_t b = cc[it.i * 160 + 10 * it.t + 2 * it.j + s];
      m[2 * s] = b & 15, m[2 * s + 1] = b >> 4;
    }
  }
}
// codes c (0..7) of the item's 32 values: L word w (values 16w..16w+15) bit 4(u & 7) + 2(u >> 3) holds bits 0-1 of value
// u = v & 15; H bit 4(v & 7) + (v >> 3) holds bit 2
VX_LANE_HD inline void item_codes(const Item& it, uint8_t (&c)[32]) {
  const uint32_t L0 = chunk32(it, 8 * it.j), L1 = chunk32(it, 8 * it.j + 4), H = chunk32(it, 40 + 4 * it.j);
  for (int v = 0; v < 32; ++v) {
    const int u = v & 15;
    const uint32_t lw = v < 16 ? L0 : L1;
    c[v] = static_cast<uint8_t>(((lw >> (4 * (u & 7) + 2 * (u >> 3))) & 3u) | (((H >> (4 * (v & 7) + (v >> 3))) & 1u) << 2));
  }
}
VX_LANE_HD inline uint16_t item_d(const Item& it) {
  const uint8_t* p = it.gb + 3840 + it.i * 20 + (it.t >> 3) * 10 + 2 * it.j;
  return static_cast<uint16_t>(p[0] | p[1] << 8);
}
// the 32 values of item k of row r (the deq32 shape of kern/ops.cuh, with the matrix base and the row)
VX_LANE_HD inline void deq32(int type, const uint8_t* mat, int r, int k, float (&y)[32]) {
  const Item it = locate(type, mat, r, k);
  uint8_t c[32];
  int m[4];
  item_codes(it, c);
  item_mults(type, it, m);
  const float d = half_float(item_d(it));
  const int g = grain(type);
  for (int v = 0; v < 32; ++v) y[v] = (d * static_cast<float>(1 + 2 * m[v / g])) * level(type, c[v]);
}
// a whole row (ncols = 2560)
VX_LANE_HD inline void row(int type, const uint8_t* mat, int r, float* y) {
  for (int k = 0; k < kItems; ++k) {
    float t[32];
    deq32(type, mat, r, k, t);
    for (int v = 0; v < 32; ++v) y[32 * k + v] = t[v];
  }
}

// ---- Host/device fp32 -> fp16 (round-to-nearest-even) & NL3 MSE encoder ---------------------------------------------
VX_LANE_HD inline uint16_t float_half(float x) {
  uint32_t f;
#if defined(__CUDA_ARCH__)
  f = __float_as_uint(x);
#else
  std::memcpy(&f, &x, 4);
#endif
  const uint32_t sign = (f >> 16) & 0x8000u;
  const int exp = static_cast<int>((f >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = f & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int sh = 14 - exp;
    const uint32_t half_bit = 1u << (sh - 1);
    const uint32_t mask = (1u << sh) - 1u;
    const uint32_t rem = mant & mask;
    uint32_t h = mant >> sh;
    if (rem > half_bit || (rem == half_bit && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
  const uint32_t rem = mant & 0x1fffu;
  uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
  if (h >= 0x7c00u) h = 0x7bffu;
  return static_cast<uint16_t>(sign | h);
}

VX_LANE_HD inline void set_chunk(uint8_t* gb, int i, int t, int o, uint8_t val) {
  if (o < 48) gb[((i * 3 + (o >> 4)) * 16 + t) * 16 + (o & 15)] = val;
  else if (o < 56) gb[3072 + i * 128 + 8 * t + (o - 48)] = val;
  else gb[3584 + i * 64 + 4 * t + (o - 56)] = val;
}

VX_LANE_HD inline void set_chunk32(uint8_t* gb, int i, int t, int o, uint32_t w) {
  set_chunk(gb, i, t, o + 0, static_cast<uint8_t>(w & 0xffu));
  set_chunk(gb, i, t, o + 1, static_cast<uint8_t>((w >> 8) & 0xffu));
  set_chunk(gb, i, t, o + 2, static_cast<uint8_t>((w >> 16) & 0xffu));
  set_chunk(gb, i, t, o + 3, static_cast<uint8_t>((w >> 24) & 0xffu));
}

// Quantize a 4-row group (4 x 2560 fp32 values) into `gb` (group_bytes(type) bytes) for NL3_32 / NL3_16 / NL3_8.
inline void quantize_group4_nl3(int type, const float* x4, uint8_t* gb) {
  const int gbytes = group_bytes(type);
  std::memset(gb, 0, static_cast<size_t>(gbytes));
  const int g = grain(type);
  const int nsub = 32 / g;
  float lv[8];
  for (int c = 0; c < 8; ++c) lv[c] = level(type, c);
  const float max_lv = lv[7];

  for (int i = 0; i < 4; ++i) {
    const float* row_x = x4 + static_cast<int64_t>(i) * kCols;
    for (int q = 0; q < 5; ++q) {
      const int j = (q == 0 ? 0 : q == 1 ? 3 : q == 2 ? 1 : q == 3 ? 4 : 2);
      for (int t_hi = 0; t_hi < 2; ++t_hi) {
        // 256-value superblock = 8 items: t = 8 * t_hi + 0..7, item k = 16 * q + t
        float sb_x[8][32];
        float amax = 0.0f;
        for (int tl = 0; tl < 8; ++tl) {
          const int t = 8 * t_hi + tl;
          const int k = 16 * q + t;
          for (int v = 0; v < 32; ++v) {
            const float val = row_x[32 * k + v];
            sb_x[tl][v] = val;
            const float a = val < 0.0f ? -val : val;
            if (a > amax) amax = a;
          }
        }
        const float d0 = amax > 0.0f ? amax / (31.0f * max_lv) : 0.0f;
        uint16_t best_dh = 0;
        float best_err = 1e30f;
        int best_m[8][4]{};
        uint8_t best_c[8][32]{};

        for (int step = 0; step < 9; ++step) {
          const float alpha = 0.72f + 0.04f * static_cast<float>(step);
          const uint16_t dh = float_half(d0 * alpha);
          const float d = half_float(dh);
          float total_err = 0.0f;
          int cur_m[8][4]{};
          uint8_t cur_c[8][32]{};
          for (int tl = 0; tl < 8; ++tl) {
            for (int s = 0; s < nsub; ++s) {
              float sub_best_err = 1e30f;
              int sub_best_m = 0;
              uint8_t sub_best_c[32]{};
              for (int mc = 0; mc < 16; ++mc) {
                const float sc = d * static_cast<float>(1 + 2 * mc);
                float err = 0.0f;
                uint8_t tmp_c[32];
                for (int u = 0; u < g; ++u) {
                  const float xv = sb_x[tl][s * g + u];
                  int bc = 0;
                  float be = 1e30f;
                  for (int cc = 0; cc < 8; ++cc) {
                    const float diff = xv - sc * lv[cc];
                    const float e2 = diff * diff;
                    if (e2 < be) {
                      be = e2;
                      bc = cc;
                    }
                  }
                  tmp_c[u] = static_cast<uint8_t>(bc);
                  err += be;
                }
                if (err < sub_best_err) {
                  sub_best_err = err;
                  sub_best_m = mc;
                  for (int u = 0; u < g; ++u) sub_best_c[u] = tmp_c[u];
                }
              }
              cur_m[tl][s] = sub_best_m;
              for (int u = 0; u < g; ++u) cur_c[tl][s * g + u] = sub_best_c[u];
              total_err += sub_best_err;
            }
          }
          if (total_err < best_err) {
            best_err = total_err;
            best_dh = dh;
            std::memcpy(best_m, cur_m, sizeof(cur_m));
            std::memcpy(best_c, cur_c, sizeof(cur_c));
          }
        }

        // Write superblock fp16 scale d
        uint8_t* dp = gb + 3840 + i * 20 + t_hi * 10 + 2 * j;
        dp[0] = static_cast<uint8_t>(best_dh & 0xffu);
        dp[1] = static_cast<uint8_t>((best_dh >> 8) & 0xffu);

        // Write each of the 8 items' codes and multipliers
        for (int tl = 0; tl < 8; ++tl) {
          const int t = 8 * t_hi + tl;
          uint32_t L0 = 0, L1 = 0, H = 0;
          for (int v = 0; v < 32; ++v) {
            const int u = v & 15;
            const uint32_t c_lo = static_cast<uint32_t>(best_c[tl][v] & 3u) << (4 * (u & 7) + 2 * (u >> 3));
            if (v < 16) L0 |= c_lo;
            else L1 |= c_lo;
            H |= static_cast<uint32_t>((best_c[tl][v] >> 2) & 1u) << (4 * (v & 7) + (v >> 3));
          }
          set_chunk32(gb, i, t, 8 * j, L0);
          set_chunk32(gb, i, t, 8 * j + 4, L1);
          set_chunk32(gb, i, t, 40 + 4 * j, H);

          uint8_t* cc = gb + 3920;
          if (type == kNL3_32) {
            uint8_t& b = cc[i * 40 + (4 * (t >> 3) + ((t & 7) >> 1)) * 5 + j];
            if (t & 1) b = static_cast<uint8_t>((b & 0x0fu) | ((best_m[tl][0] & 15) << 4));
            else b = static_cast<uint8_t>((b & 0xf0u) | (best_m[tl][0] & 15));
          } else if (type == kNL3_16) {
            cc[i * 80 + 5 * t + j] = static_cast<uint8_t>((best_m[tl][0] & 15) | ((best_m[tl][1] & 15) << 4));
          } else {
            for (int s = 0; s < 2; ++s) {
              cc[i * 160 + 10 * t + 2 * j + s] =
                  static_cast<uint8_t>((best_m[tl][2 * s] & 15) | ((best_m[tl][2 * s + 1] & 15) << 4));
            }
          }
        }
      }
    }
  }
}

inline void quantize_matrix_nl3(int type, const float* x, int nrows, uint8_t* mat) {
  const int gbytes = group_bytes(type);
  for (int r = 0; r < nrows; r += 4) {
    quantize_group4_nl3(type, x + static_cast<int64_t>(r) * kCols, mat + static_cast<int64_t>(r >> 2) * gbytes);
  }
}

}  // namespace vx::quant::nl3
