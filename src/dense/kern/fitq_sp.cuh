#pragma once
// FITQ-SP8 (`[8-Row x 1-Block]` Contiguous 16B-Aligned Warp Super-Tile + Tail Split-Plane) VRAM layout
// for FITQ-128 (GGUF types 58-63: FITQ_T2 .. FITQ_T5).
//
// Zero extra bytes (`N * nb * kBlockBytes`, identical footprint to GGUF row-major FITQ for ANY `N`):
//   - Rows `0 .. (N & ~7) - 1` (`full_rows`, 100% of rows for all LLM matrices where `N % 8 == 0`):
//     Packed into `(full_rows / 8) * nb` contiguous `[8-row x 1-block]` super-tiles of `8 * BB` bytes
//     (`272, 336, 400, 464, 528, 656` bytes — EVERY tier is an exact multiple of 16 bytes!):
//       * `[0..15]` (`16 B`): `uint16_t d_inter[8] = {d[0], d[4], d[1], d[5], d[2], d[6], d[3], d[7]}`
//       * `[16 .. 8*BB-1]`: 64-bit / 128-bit lane-interleaved `{row_lo = bi, row_hi = 4 + bi}` payloads:
//           - FITQ_T2   (`256 B`): `uint2 w_pair[32]`  (`1 x LDG.E.EF.64` per lane, 100% 32-lane active)
//           - FITQ_T2P5 (`320 B`): `uint2 c_main[32]` + `uint2 c_tail[8]`
//           - FITQ_T3   (`384 B`): `uint2 c_main[32]` + `uint2 c_tail[16]`
//           - FITQ_T3P5 (`448 B`): `uint2 fw_pair[32]` (`256 B`) + `uint2 c_pair[24]` (`192 B = 6 x 32B` sectors!)
//           - FITQ_T4   (`512 B`): `uint4 wf_pair[32]` (`1 x LDG.E.EF.128` per lane, 100% 32-lane active!)
//           - FITQ_T5   (`640 B`): `uint2 w_pair[32]`  + `uint2 f_main[32]` + `uint2 f_tail[16]`
//   - Rows `full_rows .. N - 1` (`tail_rows = N & 7`, `0` on all real models):
//     Packed in row-level split-plane format at `dst + full_rows * nb * BB`.
//
// Eliminates 32B HBM2 sector straddling (`1.00x` fetch efficiency vs `2.21x`), collapses 16 scattered DRAM row streams
// per warp into ONE sequential stream, and feeds Volta `sm_70` `mma.sync.aligned.m8n8k4` directly from registers (`STACK:0`).
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include "quant/fitq.h"

namespace axd::kern::fitq_sp {

template <int FTYPE>
inline void pack_fitq_tail_sp_t(const uint8_t* src_rows,
                                size_t src_row_stride,
                                int tail_rows,
                                uint8_t* dst_tail,
                                int nb) {
  if (tail_rows <= 0) return;
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int P = BB - 2;
  const size_t row_p = static_cast<size_t>(nb) * P;
  uint16_t* d_plane = reinterpret_cast<uint16_t*>(dst_tail + static_cast<size_t>(tail_rows) * row_p);

  for (int i = 0; i < tail_rows; ++i) {
    const uint8_t* srow = src_rows + static_cast<size_t>(i) * src_row_stride;
    uint8_t* prow = dst_tail + static_cast<size_t>(i) * row_p;
    uint16_t* drow = d_plane + static_cast<size_t>(i) * nb;
    if constexpr (FTYPE == vx::quant::fitq::kFITQ_T2 ||
                  FTYPE == vx::quant::fitq::kFITQ_T2P5 ||
                  FTYPE == vx::quant::fitq::kFITQ_T3) {
      for (int b = 0; b < nb; ++b) {
        std::memcpy(drow + b, srow + static_cast<size_t>(b) * BB, 2);
        std::memcpy(prow + static_cast<size_t>(b) * P, srow + static_cast<size_t>(b) * BB + 2, P);
      }
    } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T3P5) {
      uint8_t* dst_fw = prow;
      uint8_t* dst_c = prow + static_cast<size_t>(nb) * 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* sb = srow + static_cast<size_t>(b) * BB;
        std::memcpy(drow + b, sb, 2);
        std::memcpy(dst_c + static_cast<size_t>(b) * 24, sb + 2, 24);
        std::memcpy(dst_fw + static_cast<size_t>(b) * 32, sb + 26, 32);
      }
    } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T4) {
      for (int b = 0; b < nb; ++b) {
        const uint8_t* sb = srow + static_cast<size_t>(b) * BB;
        std::memcpy(drow + b, sb, 2);
        uint32_t w[8], fw[8], inter[16];
        std::memcpy(w, sb + 2, 32);
        std::memcpy(fw, sb + 34, 32);
        for (int s = 0; s < 8; ++s) {
          inter[2 * s + 0] = w[s];
          inter[2 * s + 1] = fw[s];
        }
        std::memcpy(prow + static_cast<size_t>(b) * 64, inter, 64);
      }
    } else {
      uint8_t* dst_w = prow;
      uint8_t* dst_f = prow + static_cast<size_t>(nb) * 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* sb = srow + static_cast<size_t>(b) * BB;
        std::memcpy(drow + b, sb, 2);
        std::memcpy(dst_w + static_cast<size_t>(b) * 32, sb + 2, 32);
        std::memcpy(dst_f + static_cast<size_t>(b) * 48, sb + 34, 48);
      }
    }
  }
}

template <int FTYPE>
inline void pack_fitq_sp8_supertile_t(const uint8_t* const (&srows)[8], int b, uint8_t* tile) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;

  uint16_t d_inter[8];
  for (int bi = 0; bi < 4; ++bi) {
    std::memcpy(&d_inter[2 * bi + 0], srows[bi] + static_cast<size_t>(b) * BB, 2);
    std::memcpy(&d_inter[2 * bi + 1], srows[4 + bi] + static_cast<size_t>(b) * BB, 2);
  }
  std::memcpy(tile, d_inter, 16);

  if constexpr (FTYPE == vx::quant::fitq::kFITQ_T2) {
    uint32_t pair[64];
    for (int bi = 0; bi < 4; ++bi) {
      uint32_t w_lo[8], w_hi[8];
      std::memcpy(w_lo, srows[bi] + static_cast<size_t>(b) * BB + 2, 32);
      std::memcpy(w_hi, srows[4 + bi] + static_cast<size_t>(b) * BB + 2, 32);
      for (int sub = 0; sub < 8; ++sub) {
        const int lane = (bi << 3) | sub;
        pair[2 * lane + 0] = w_lo[sub];
        pair[2 * lane + 1] = w_hi[sub];
      }
    }
    std::memcpy(tile + 16, pair, 256);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T2P5) {
    uint32_t c_main[64], c_tail[16];
    for (int bi = 0; bi < 4; ++bi) {
      uint32_t c_lo[10], c_hi[10];
      std::memcpy(c_lo, srows[bi] + static_cast<size_t>(b) * BB + 2, 40);
      std::memcpy(c_hi, srows[4 + bi] + static_cast<size_t>(b) * BB + 2, 40);
      for (int sub = 0; sub < 8; ++sub) {
        const int lane = (bi << 3) | sub;
        c_main[2 * lane + 0] = c_lo[sub];
        c_main[2 * lane + 1] = c_hi[sub];
      }
      for (int tw = 0; tw < 2; ++tw) {
        const int tl = bi * 2 + tw;
        c_tail[2 * tl + 0] = c_lo[8 + tw];
        c_tail[2 * tl + 1] = c_hi[8 + tw];
      }
    }
    std::memcpy(tile + 16, c_main, 256);
    std::memcpy(tile + 272, c_tail, 64);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T3) {
    uint32_t c_main[64], c_tail[32];
    for (int bi = 0; bi < 4; ++bi) {
      uint32_t c_lo[12], c_hi[12];
      std::memcpy(c_lo, srows[bi] + static_cast<size_t>(b) * BB + 2, 48);
      std::memcpy(c_hi, srows[4 + bi] + static_cast<size_t>(b) * BB + 2, 48);
      for (int sub = 0; sub < 8; ++sub) {
        const int lane = (bi << 3) | sub;
        c_main[2 * lane + 0] = c_lo[sub];
        c_main[2 * lane + 1] = c_hi[sub];
      }
      for (int tw = 0; tw < 4; ++tw) {
        const int tl = bi * 4 + tw;
        c_tail[2 * tl + 0] = c_lo[8 + tw];
        c_tail[2 * tl + 1] = c_hi[8 + tw];
      }
    }
    std::memcpy(tile + 16, c_main, 256);
    std::memcpy(tile + 272, c_tail, 128);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T3P5) {
    uint32_t fw_pair[64], c_pair[48];
    for (int bi = 0; bi < 4; ++bi) {
      uint32_t c_lo[6], c_hi[6], fw_lo[8], fw_hi[8];
      std::memcpy(c_lo, srows[bi] + static_cast<size_t>(b) * BB + 2, 24);
      std::memcpy(fw_lo, srows[bi] + static_cast<size_t>(b) * BB + 26, 32);
      std::memcpy(c_hi, srows[4 + bi] + static_cast<size_t>(b) * BB + 2, 24);
      std::memcpy(fw_hi, srows[4 + bi] + static_cast<size_t>(b) * BB + 26, 32);
      for (int sub = 0; sub < 8; ++sub) {
        const int lane = (bi << 3) | sub;
        fw_pair[2 * lane + 0] = fw_lo[sub];
        fw_pair[2 * lane + 1] = fw_hi[sub];
      }
      for (int wi = 0; wi < 6; ++wi) {
        const int tl = bi * 6 + wi;
        c_pair[2 * tl + 0] = c_lo[wi];
        c_pair[2 * tl + 1] = c_hi[wi];
      }
    }
    std::memcpy(tile + 16, fw_pair, 256);
    std::memcpy(tile + 272, c_pair, 192);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T4) {
    uint32_t wf_pair[128];
    for (int bi = 0; bi < 4; ++bi) {
      uint32_t w_lo[8], fw_lo[8], w_hi[8], fw_hi[8];
      std::memcpy(w_lo, srows[bi] + static_cast<size_t>(b) * BB + 2, 32);
      std::memcpy(fw_lo, srows[bi] + static_cast<size_t>(b) * BB + 34, 32);
      std::memcpy(w_hi, srows[4 + bi] + static_cast<size_t>(b) * BB + 2, 32);
      std::memcpy(fw_hi, srows[4 + bi] + static_cast<size_t>(b) * BB + 34, 32);
      for (int sub = 0; sub < 8; ++sub) {
        const int lane = (bi << 3) | sub;
        wf_pair[4 * lane + 0] = w_lo[sub];
        wf_pair[4 * lane + 1] = fw_lo[sub];
        wf_pair[4 * lane + 2] = w_hi[sub];
        wf_pair[4 * lane + 3] = fw_hi[sub];
      }
    }
    std::memcpy(tile + 16, wf_pair, 512);
  } else {
    // FITQ_T5 (`BB = 82`, super-tile = `656 B`):
    uint32_t w_pair[64], f_main[64], f_tail[32];
    for (int bi = 0; bi < 4; ++bi) {
      uint32_t w_lo[8], f_lo[12], w_hi[8], f_hi[12];
      std::memcpy(w_lo, srows[bi] + static_cast<size_t>(b) * BB + 2, 32);
      std::memcpy(f_lo, srows[bi] + static_cast<size_t>(b) * BB + 34, 48);
      std::memcpy(w_hi, srows[4 + bi] + static_cast<size_t>(b) * BB + 2, 32);
      std::memcpy(f_hi, srows[4 + bi] + static_cast<size_t>(b) * BB + 34, 48);
      for (int sub = 0; sub < 8; ++sub) {
        const int lane = (bi << 3) | sub;
        w_pair[2 * lane + 0] = w_lo[sub];
        w_pair[2 * lane + 1] = w_hi[sub];
        f_main[2 * lane + 0] = f_lo[sub];
        f_main[2 * lane + 1] = f_hi[sub];
      }
      for (int tw = 0; tw < 4; ++tw) {
        const int tl = bi * 4 + tw;
        f_tail[2 * tl + 0] = f_lo[8 + tw];
        f_tail[2 * tl + 1] = f_hi[8 + tw];
      }
    }
    std::memcpy(tile + 16, w_pair, 256);
    std::memcpy(tile + 272, f_main, 256);
    std::memcpy(tile + 528, f_tail, 128);
  }
}

template <int FTYPE>
inline void pack_fitq_concat_sp_t(std::span<const std::pair<const uint8_t*, int>> segs,
                                  size_t src_row_stride,
                                  uint8_t* dst,
                                  int nb) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);

  std::vector<const uint8_t*> row_ptrs;
  int total_rows = 0;
  for (const auto& sg : segs) total_rows += sg.second;
  if (total_rows <= 0 || nb <= 0) return;
  row_ptrs.reserve(static_cast<size_t>(total_rows));
  for (const auto& sg : segs) {
    if (!sg.first || sg.second <= 0) continue;
    for (int i = 0; i < sg.second; ++i) {
      row_ptrs.push_back(sg.first + static_cast<size_t>(i) * src_row_stride);
    }
  }

  const int full_groups = total_rows >> 3;
  const int full_rows = full_groups << 3;
  const int tail_rows = total_rows - full_rows;

  for (int rg = 0; rg < full_groups; ++rg) {
    const uint8_t* srows[8];
    for (int i = 0; i < 8; ++i) srows[i] = row_ptrs[static_cast<size_t>(rg * 8 + i)];
    uint8_t* rg_dst = dst + static_cast<size_t>(rg) * nb * kTileBytes;
    for (int b = 0; b < nb; ++b) {
      pack_fitq_sp8_supertile_t<FTYPE>(srows, b, rg_dst + static_cast<size_t>(b) * kTileBytes);
    }
  }

  if (tail_rows > 0) {
    std::vector<uint8_t> tail_contig(static_cast<size_t>(tail_rows) * src_row_stride);
    for (int i = 0; i < tail_rows; ++i) {
      std::memcpy(tail_contig.data() + static_cast<size_t>(i) * src_row_stride,
                  row_ptrs[static_cast<size_t>(full_rows + i)],
                  src_row_stride);
    }
    pack_fitq_tail_sp_t<FTYPE>(tail_contig.data(), src_row_stride, tail_rows,
                               dst + static_cast<size_t>(full_rows) * nb * BB, nb);
  }
}

inline void pack_fitq_concat_sp(uint32_t ftype,
                                std::span<const std::pair<const uint8_t*, int>> segs,
                                size_t src_row_stride,
                                uint8_t* dst,
                                int nb) {
  switch (ftype) {
    case vx::quant::fitq::kFITQ_T2:
      pack_fitq_concat_sp_t<vx::quant::fitq::kFITQ_T2>(segs, src_row_stride, dst, nb);
      break;
    case vx::quant::fitq::kFITQ_T2P5:
      pack_fitq_concat_sp_t<vx::quant::fitq::kFITQ_T2P5>(segs, src_row_stride, dst, nb);
      break;
    case vx::quant::fitq::kFITQ_T3:
      pack_fitq_concat_sp_t<vx::quant::fitq::kFITQ_T3>(segs, src_row_stride, dst, nb);
      break;
    case vx::quant::fitq::kFITQ_T3P5:
      pack_fitq_concat_sp_t<vx::quant::fitq::kFITQ_T3P5>(segs, src_row_stride, dst, nb);
      break;
    case vx::quant::fitq::kFITQ_T4:
      pack_fitq_concat_sp_t<vx::quant::fitq::kFITQ_T4>(segs, src_row_stride, dst, nb);
      break;
    case vx::quant::fitq::kFITQ_T5:
      pack_fitq_concat_sp_t<vx::quant::fitq::kFITQ_T5>(segs, src_row_stride, dst, nb);
      break;
    default:
      break;
  }
}

inline void pack_fitq_matrix_sp(uint32_t ftype,
                                const uint8_t* src,
                                size_t src_row_stride,
                                uint8_t* dst,
                                int N,
                                int nb) {
  const std::pair<const uint8_t*, int> one{src, N};
  pack_fitq_concat_sp(ftype, std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_row_stride, dst, nb);
}

#if defined(__CUDACC__)
#define AXD_SP_HD __host__ __device__
#define AXD_SP_FINL __forceinline__
#else
#define AXD_SP_HD
#define AXD_SP_FINL inline
#endif

AXD_SP_HD AXD_SP_FINL uint16_t sp_rd_u16(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(reinterpret_cast<const uint16_t*>(p));
#else
  uint16_t v = 0;
  std::memcpy(&v, p, 2);
  return v;
#endif
}

AXD_SP_HD AXD_SP_FINL uint32_t sp_rd_u32(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(reinterpret_cast<const uint32_t*>(p));
#else
  uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return v;
#endif
}

template <int FTYPE>
AXD_SP_HD inline uint32_t fetch_sp_word_host_dev(
    const uint8_t* mat, int N_total, int nb, int r, int b, int wi_slot) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int P = BB - 2;
  constexpr int NW = P >> 2;
  const int full_rows = N_total & ~7;

  if (r < full_rows) {
    const int rg = r >> 3;
    const int bi = r & 3;
    const int hi = (r >> 2) & 1;
    const uint8_t* tile = mat + (static_cast<size_t>(rg) * nb + b) * (8 * BB);
    if (wi_slot == 0) {
      return static_cast<uint32_t>(sp_rd_u16(tile + (2 * bi + hi) * 2)) << 16;
    }
    const int wi = wi_slot - 1;
    if (wi >= NW) return 0u;
    if constexpr (FTYPE == vx::quant::fitq::kFITQ_T2) {
      const int lane = (bi << 3) | wi;
      return sp_rd_u32(tile + 16 + (2 * lane + hi) * 4);
    } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T2P5) {
      if (wi < 8) {
        const int lane = (bi << 3) | wi;
        return sp_rd_u32(tile + 16 + (2 * lane + hi) * 4);
      }
      const int tl = bi * 2 + (wi - 8);
      return sp_rd_u32(tile + 272 + (2 * tl + hi) * 4);
    } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T3) {
      if (wi < 8) {
        const int lane = (bi << 3) | wi;
        return sp_rd_u32(tile + 16 + (2 * lane + hi) * 4);
      }
      const int tl = bi * 4 + (wi - 8);
      return sp_rd_u32(tile + 272 + (2 * tl + hi) * 4);
    } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T3P5) {
      if (wi < 6) {
        const int tl = bi * 6 + wi;
        return sp_rd_u32(tile + 272 + (2 * tl + hi) * 4);
      }
      const int lane = (bi << 3) | (wi - 6);
      return sp_rd_u32(tile + 16 + (2 * lane + hi) * 4);
    } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T4) {
      const int sub = (wi < 8) ? wi : (wi - 8);
      const int is_fw = (wi >= 8) ? 1 : 0;
      const int lane = (bi << 3) | sub;
      return sp_rd_u32(tile + 16 + (4 * lane + 2 * hi + is_fw) * 4);
    } else {
      if (wi < 8) {
        const int lane = (bi << 3) | wi;
        return sp_rd_u32(tile + 16 + (2 * lane + hi) * 4);
      }
      if (wi < 16) {
        const int lane = (bi << 3) | (wi - 8);
        return sp_rd_u32(tile + 272 + (2 * lane + hi) * 4);
      }
      const int tl = bi * 4 + (wi - 16);
      return sp_rd_u32(tile + 528 + (2 * tl + hi) * 4);
    }
  }

  const int tail_rows = N_total - full_rows;
  const int tr = r - full_rows;
  const uint8_t* tail_base = mat + static_cast<size_t>(full_rows) * nb * BB;
  const size_t row_p = static_cast<size_t>(nb) * P;
  if (wi_slot == 0) {
    return static_cast<uint32_t>(
               sp_rd_u16(tail_base + static_cast<size_t>(tail_rows) * row_p + (static_cast<size_t>(tr) * nb + b) * 2))
           << 16;
  }
  const int wi = wi_slot - 1;
  if (wi >= NW) return 0u;
  const uint8_t* prow = tail_base + static_cast<size_t>(tr) * row_p;
  if constexpr (FTYPE == vx::quant::fitq::kFITQ_T2 ||
                FTYPE == vx::quant::fitq::kFITQ_T2P5 ||
                FTYPE == vx::quant::fitq::kFITQ_T3) {
    return sp_rd_u32(prow + static_cast<size_t>(b) * P + wi * 4);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T3P5) {
    if (wi < 6) {
      return sp_rd_u32(prow + static_cast<size_t>(nb) * 32 + static_cast<size_t>(b) * 24 + wi * 4);
    }
    return sp_rd_u32(prow + static_cast<size_t>(b) * 32 + (wi - 6) * 4);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T4) {
    const int src_w = (wi < 8) ? (2 * wi) : (2 * (wi - 8) + 1);
    return sp_rd_u32(prow + static_cast<size_t>(b) * 64 + src_w * 4);
  } else {
    if (wi < 8) {
      return sp_rd_u32(prow + static_cast<size_t>(b) * 32 + wi * 4);
    }
    return sp_rd_u32(prow + static_cast<size_t>(nb) * 32 + static_cast<size_t>(b) * 48 + (wi - 8) * 4);
  }
}

template <int FTYPE>
inline void unpack_fitq_row_sp_t(const uint8_t* mat, int N, int nb, int r, uint8_t* dst_row) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int NW = (BB - 2) >> 2;
  for (int b = 0; b < nb; ++b) {
    uint8_t* db = dst_row + static_cast<size_t>(b) * BB;
    const uint16_t d = static_cast<uint16_t>(fetch_sp_word_host_dev<FTYPE>(mat, N, nb, r, b, 0) >> 16);
    std::memcpy(db, &d, 2);
    for (int wi = 0; wi < NW; ++wi) {
      const uint32_t w = fetch_sp_word_host_dev<FTYPE>(mat, N, nb, r, b, wi + 1);
      std::memcpy(db + 2 + wi * 4, &w, 4);
    }
  }
}

inline void unpack_fitq_row_sp(uint32_t ftype, const uint8_t* mat, int N, int nb, int r, uint8_t* dst_row) {
  switch (ftype) {
    case vx::quant::fitq::kFITQ_T2:
      unpack_fitq_row_sp_t<vx::quant::fitq::kFITQ_T2>(mat, N, nb, r, dst_row);
      break;
    case vx::quant::fitq::kFITQ_T2P5:
      unpack_fitq_row_sp_t<vx::quant::fitq::kFITQ_T2P5>(mat, N, nb, r, dst_row);
      break;
    case vx::quant::fitq::kFITQ_T3:
      unpack_fitq_row_sp_t<vx::quant::fitq::kFITQ_T3>(mat, N, nb, r, dst_row);
      break;
    case vx::quant::fitq::kFITQ_T3P5:
      unpack_fitq_row_sp_t<vx::quant::fitq::kFITQ_T3P5>(mat, N, nb, r, dst_row);
      break;
    case vx::quant::fitq::kFITQ_T4:
      unpack_fitq_row_sp_t<vx::quant::fitq::kFITQ_T4>(mat, N, nb, r, dst_row);
      break;
    case vx::quant::fitq::kFITQ_T5:
      unpack_fitq_row_sp_t<vx::quant::fitq::kFITQ_T5>(mat, N, nb, r, dst_row);
      break;
    default:
      break;
  }
}

#if defined(__CUDACC__)

template <bool STREAM_CS>
__device__ __forceinline__ uint32_t fitq_sp_ld32(const uint32_t* p) {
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
__device__ __forceinline__ uint2 fitq_sp_ld64(const uint2* p) {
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
__device__ __forceinline__ uint4 fitq_sp_ld128(const uint4* p) {
#if defined(__CUDA_ARCH__)
  if constexpr (STREAM_CS) {
    uint4 v;
    asm("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
  } else {
    return __ldg(p);
  }
#else
  return *p;
#endif
}

// ============================================================================================================
// FITQ-SP8 `[8-row x 1-block]` Coalesced Register-Direct Super-Tile Loader & Dual-Row (`lo` + `hi`) Decoder
// ============================================================================================================
template <int FTYPE>
struct FitqSp8Raw {};

template <> struct FitqSp8Raw<vx::quant::fitq::kFITQ_T2>   { uint2 w_pair; uint32_t d_pair; };
template <> struct FitqSp8Raw<vx::quant::fitq::kFITQ_T2P5> { uint2 c_main, c_tail; uint32_t d_pair; };
template <> struct FitqSp8Raw<vx::quant::fitq::kFITQ_T3>   { uint2 c_main, c_tail; uint32_t d_pair; };
template <> struct FitqSp8Raw<vx::quant::fitq::kFITQ_T3P5> { uint2 fw_pair, c_pair; uint32_t d_pair; };
template <> struct FitqSp8Raw<vx::quant::fitq::kFITQ_T4>   { uint4 wf_pair; uint32_t d_pair; };
template <> struct FitqSp8Raw<vx::quant::fitq::kFITQ_T5>   { uint2 w_pair, f_main, f_tail; uint32_t d_pair; };

template <int FTYPE, bool STREAM_CS = true>
__device__ __forceinline__ void fitq_sp8_load(
    const uint8_t* rg_base, int b, int lane, FitqSp8Raw<FTYPE>& r) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr size_t kTileBytes = static_cast<size_t>(8 * Tr::kBlockBytes);
  const uint8_t* tile = rg_base + static_cast<size_t>(b) * kTileBytes;
  r.d_pair = (lane < 4) ? __ldg(reinterpret_cast<const uint32_t*>(tile) + lane) : 0u;

  if constexpr (FTYPE == vx::quant::fitq::kFITQ_T2) {
    r.w_pair = fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 16) + lane);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T2P5) {
    r.c_main = fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    r.c_tail = (lane < 8)
                   ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 272) + lane)
                   : make_uint2(0u, 0u);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T3) {
    r.c_main = fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    r.c_tail = (lane < 16)
                   ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 272) + lane)
                   : make_uint2(0u, 0u);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T3P5) {
    r.fw_pair = fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    r.c_pair = (lane < 24)
                   ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 272) + lane)
                   : make_uint2(0u, 0u);
  } else if constexpr (FTYPE == vx::quant::fitq::kFITQ_T4) {
    r.wf_pair = fitq_sp_ld128<STREAM_CS>(reinterpret_cast<const uint4*>(tile + 16) + lane);
  } else {
    r.w_pair = fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    r.f_main = fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 272) + lane);
    r.f_tail = (lane < 16)
                   ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(tile + 528) + lane)
                   : make_uint2(0u, 0u);
  }
}

template <int FTYPE>
__device__ __forceinline__ void fitq_sp8_decode(
    const FitqSp8Raw<FTYPE>& r, int lane,
    float& sc_lo, float& sc_hi,
    uint32_t (&q_lo)[4], uint32_t (&q_hi)[4]) {
  using namespace vx::quant::fitq;
  const int bi = lane >> 3, sub = lane & 7;
  const int qbase = bi << 3;
  const uint32_t dp = __shfl_sync(0xFFFFFFFFu, r.d_pair, bi);
  sc_lo = f16_to_f32(static_cast<uint16_t>(dp & 0xFFFFu));
  sc_hi = f16_to_f32(static_cast<uint16_t>(dp >> 16));

  if constexpr (FTYPE == kFITQ_T2) {
    auto dec_one = [&](uint32_t w_cur, uint32_t (&q)[4]) {
      const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w_cur, qbase | ((sub + 7) & 7));
      const uint32_t xs[4] = {
          __byte_perm(w_cur, w_prev, 0x6543u),
          __byte_perm(w_cur, w_prev, 0x5432u),
          __byte_perm(w_cur, w_prev, 0x4321u),
          w_cur,
      };
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t r1 = xs[st] * k_syav(st);
        const uint32_t m = r1 & 0x87878787u;
        q[st] = (m << 4) + m + r1;
      }
    };
    dec_one(r.w_pair.x, q_lo);
    dec_one(r.w_pair.y, q_hi);
  } else if constexpr (FTYPE == kFITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    auto dec_one = [&](uint32_t cm, uint32_t ct, uint32_t (&q)[4]) {
      auto get_w = [&](int wi) {
        const uint32_t vm = __shfl_sync(0xFFFFFFFFu, cm, qbase + (wi & 7));
        const uint32_t vt = __shfl_sync(0xFFFFFFFFu, ct, bi * 2 + (wi & 1));
        return (wi < 8) ? vm : vt;
      };
      const uint32_t c0 = get_w(wi0), c1 = get_w(wi1), c2 = get_w(wi2);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int bit = bo0 + 10 * st;
        uint32_t x;
        if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
        else if (bit == 32) x = c1;
        else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
        const uint32_t r1 = x * k_syav(st);
        const uint32_t m = r1 & 0x87878787u;
        q[st] = (m << 4) + m + r1;
      }
    };
    dec_one(r.c_main.x, r.c_tail.x, q_lo);
    dec_one(r.c_main.y, r.c_tail.y, q_hi);
  } else if constexpr (FTYPE == kFITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    auto dec_one = [&](uint32_t cm, uint32_t ct, uint32_t (&q)[4]) {
      auto get_w = [&](int wi) {
        const uint32_t vm = __shfl_sync(0xFFFFFFFFu, cm, qbase + (wi & 7));
        const uint32_t vt = __shfl_sync(0xFFFFFFFFu, ct, bi * 4 + (wi & 3));
        return (wi < 8) ? vm : vt;
      };
      const uint32_t c0 = get_w(wi0), c1 = get_w(wi1), c2 = get_w(wi2);
      uint32_t xs[4];
      if ((sub & 1) == 0) {
        xs[0] = __funnelshift_l(c1, c0, 12u);
        xs[1] = __funnelshift_l(c1, c0, 24u);
        xs[2] = __funnelshift_l(c2, c1, 4u);
        xs[3] = __funnelshift_l(c2, c1, 16u);
      } else {
        xs[0] = __funnelshift_l(c1, c0, 28u);
        xs[1] = __funnelshift_l(c2, c1, 8u);
        xs[2] = __funnelshift_l(c2, c1, 20u);
        xs[3] = c2;
      }
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t r1 = xs[st] * k_syav(st);
        const uint32_t m = r1 & 0x87878787u;
        q[st] = (m << 4) + m + r1;
      }
    };
    dec_one(r.c_main.x, r.c_tail.x, q_lo);
    dec_one(r.c_main.y, r.c_tail.y, q_hi);
  } else if constexpr (FTYPE == kFITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    const int cbase = bi * 6;
    auto dec_one = [&](uint32_t cw, uint32_t fw, uint32_t (&q)[4]) {
      const uint32_t c0 = __shfl_sync(0xFFFFFFFFu, cw, cbase + wi0);
      const uint32_t c1 = __shfl_sync(0xFFFFFFFFu, cw, cbase + wi1);
      const uint32_t c2 = __shfl_sync(0xFFFFFFFFu, cw, cbase + wi2);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int bit = bo0 + 6 * st;
        uint32_t x;
        if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
        else if (bit == 32) x = c1;
        else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
        x >>= 8;
        const uint32_t A = x * k_fitq0(st);
        const uint32_t t = (A >> 4) & 0x0F0F0F0Fu;
        const uint32_t cv = A + t - (t << 4);
        const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
        q[st] = cv + (fv << 2);
      }
    };
    dec_one(r.c_pair.x, r.fw_pair.x, q_lo);
    dec_one(r.c_pair.y, r.fw_pair.y, q_hi);
  } else if constexpr (FTYPE == kFITQ_T4) {
    auto dec_one = [&](uint32_t w_cur, uint32_t fw, uint32_t (&q)[4]) {
      const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w_cur, qbase | ((sub + 7) & 7));
      const uint32_t xs[4] = {
          __byte_perm(w_cur, w_prev, 0x6543u),
          __byte_perm(w_cur, w_prev, 0x5432u),
          __byte_perm(w_cur, w_prev, 0x4321u),
          w_cur,
      };
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t A = xs[st] * k_fitq0(st);
        const uint32_t B = xs[st] * k_fitq1(st);
        const uint32_t t = (A >> 4) & 0x0F0F0F0Fu;
        const uint32_t cv = A + t - (t << 4) + (B & 0x0F0F0F0Fu);
        const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
        q[st] = cv + (fv << 2);
      }
    };
    dec_one(r.wf_pair.x, r.wf_pair.y, q_lo);
    dec_one(r.wf_pair.z, r.wf_pair.w, q_hi);
  } else {
    const int p = sub >> 1;
    const int w0 = 3 * p;
    const bool odd_s = (sub & 1) != 0;
    auto dec_one = [&](uint32_t w_cur, uint32_t fm, uint32_t ft, uint32_t (&q)[4]) {
      auto get_f = [&](int wi) {
        const uint32_t vm = __shfl_sync(0xFFFFFFFFu, fm, qbase + (wi & 7));
        const uint32_t vt = __shfl_sync(0xFFFFFFFFu, ft, bi * 4 + (wi & 3));
        return (wi < 8) ? vm : vt;
      };
      const uint32_t f0 = get_f(w0), f1 = get_f(w0 + 1), f2 = get_f(w0 + 2);
      uint32_t fv[4];
      if (!odd_s) {
        fv[0] = f0 & 0x07070707u;
        fv[1] = (f0 >> 3) & 0x07070707u;
        fv[2] = f1 & 0x07070707u;
        fv[3] = (f1 >> 3) & 0x07070707u;
      } else {
        fv[0] = f2 & 0x07070707u;
        fv[1] = (f2 >> 3) & 0x07070707u;
        fv[2] = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
        fv[3] = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
      }
      const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w_cur, qbase | ((sub + 7) & 7));
      const uint32_t xs[4] = {
          __byte_perm(w_cur, w_prev, 0x6543u),
          __byte_perm(w_cur, w_prev, 0x5432u),
          __byte_perm(w_cur, w_prev, 0x4321u),
          w_cur,
      };
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t A = xs[st] * k_fitq0(st);
        const uint32_t B = xs[st] * k_fitq1(st);
        const uint32_t t = (A >> 4) & 0x0F0F0F0Fu;
        const uint32_t cv = A + t - (t << 4) + (B & 0x0F0F0F0Fu);
        q[st] = (cv << 2) + (fv[st] << 3) - fv[st];
      }
    };
    dec_one(r.w_pair.x, r.f_main.x, r.f_tail.x, q_lo);
    dec_one(r.w_pair.y, r.f_main.y, r.f_tail.y, q_hi);
  }
}

// Generic word fetcher for Ampere sm_86 IMMA / dp4a / exact_fp32 / tail rows (`odd = true` canonical word layout):
template <int FTYPE>
__device__ __forceinline__ uint32_t fitq_sp_fetch_odd_word(
    const uint8_t* mat, int N_total, int nb, int r, int b, int wi_slot) {
  return fetch_sp_word_host_dev<FTYPE>(mat, N_total, nb, r, b, wi_slot);
}

#endif  // __CUDACC__

}  // namespace axd::kern::fitq_sp
