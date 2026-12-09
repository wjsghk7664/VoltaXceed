#pragma once
// FITQ-SP (Matrix-Level Split-Plane) VRAM layout for FITQ-128 (GGUF types 58-63: FITQ_T2 .. FITQ_T5).
//
// Zero extra bytes (exact same byte footprint as GGUF row-major FITQ, GGUF files unchanged):
// For a matrix of M rows x nb blocks (BB = Traits<FTYPE>::kBlockBytes, P = BB - 2 in {32,40,48,56,64,80}):
//   Plane 0 [offset 0          .. M*nb*P      ): M rows of payload; row r at r*(nb*P), ALWAYS >= 8B aligned for ANY nb (4, 5, 16, 20, ...)
//     - T_FITQ_T2   (P=32): [nb * 32B w]                           (32B aligned)
//     - T_FITQ_T2P5 (P=40): [nb * 40B c]                           ( 8B aligned)
//     - T_FITQ_T3   (P=48): [nb * 48B c]                           (16B aligned)
//     - T_FITQ_T3P5 (P=56): [nb * 32B fw][nb * 24B c]              ( 8B aligned)
//     - T_FITQ_T4   (P=64): [nb * 64B uint2{w[s], fw[s]}]          (64B aligned)
//     - T_FITQ_T5   (P=80): [nb * 32B w][nb * 48B f]               (16B aligned)
//   Plane 1 [offset M*nb*P     .. M*nb*BB     ): M*nb fp16 scales (uint16_t), row r block b at (r*nb + b) (2B aligned).
//
// Enables Zero-SMEM Register-Direct coalesced LDG + __shfl_sync decoding across all 6 formats (STACK:0),
// plus 100%-lane-active 4-row simultaneous tail decoding for odd nb (e.g. nb=5, ff=640).

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "kern/kcommon.cuh"
#include "quant/fitq.h"

namespace vx::kern::fitq_k {

inline bool fitq_sp_enabled() {
  static const int env = [] {
    const char* e = std::getenv("VX_FITQ_SP");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : 1;
  }();
  return env != 0;
}

template <int FTYPE>
inline void pack_fitq_matrix_sp_t(const uint8_t* src, int64_t src_row_stride, uint8_t* dst, int M, int nb) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int P = BB - 2;
  const int64_t row_p = static_cast<int64_t>(nb) * P;
  uint16_t* d_plane = reinterpret_cast<uint16_t*>(dst + static_cast<int64_t>(M) * row_p);

  for (int r = 0; r < M; ++r) {
    const uint8_t* srow = src + static_cast<int64_t>(r) * src_row_stride;
    uint8_t* prow = dst + static_cast<int64_t>(r) * row_p;
    uint16_t* drow = d_plane + static_cast<int64_t>(r) * nb;

    if constexpr (FTYPE == T_FITQ_T2 || FTYPE == T_FITQ_T2P5 || FTYPE == T_FITQ_T3) {
      for (int b = 0; b < nb; ++b) {
        std::memcpy(drow + b, srow + static_cast<int64_t>(b) * BB, 2);
        std::memcpy(prow + static_cast<int64_t>(b) * P, srow + static_cast<int64_t>(b) * BB + 2, P);
      }
    } else if constexpr (FTYPE == T_FITQ_T3P5) {
      // Canonical block: [2B d][24B c (6 u32)][32B fw (8 u32)]
      uint8_t* dst_fw = prow;
      uint8_t* dst_c = prow + static_cast<int64_t>(nb) * 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* sb = srow + static_cast<int64_t>(b) * BB;
        std::memcpy(drow + b, sb, 2);
        std::memcpy(dst_c + static_cast<int64_t>(b) * 24, sb + 2, 24);
        std::memcpy(dst_fw + static_cast<int64_t>(b) * 32, sb + 26, 32);
      }
    } else if constexpr (FTYPE == T_FITQ_T4) {
      // Canonical block: [2B d][32B w (8 u32)][32B fw (8 u32)] -> interleave uint2{w[s], fw[s]}
      for (int b = 0; b < nb; ++b) {
        const uint8_t* sb = srow + static_cast<int64_t>(b) * BB;
        std::memcpy(drow + b, sb, 2);
        uint32_t w[8], fw[8], inter[16];
        std::memcpy(w, sb + 2, 32);
        std::memcpy(fw, sb + 34, 32);
        for (int s = 0; s < 8; ++s) {
          inter[2 * s + 0] = w[s];
          inter[2 * s + 1] = fw[s];
        }
        std::memcpy(prow + static_cast<int64_t>(b) * 64, inter, 64);
      }
    } else {
      // T_FITQ_T5: canonical block: [2B d][32B w (8 u32)][48B f (12 u32)]
      uint8_t* dst_w = prow;
      uint8_t* dst_f = prow + static_cast<int64_t>(nb) * 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* sb = srow + static_cast<int64_t>(b) * BB;
        std::memcpy(drow + b, sb, 2);
        std::memcpy(dst_w + static_cast<int64_t>(b) * 32, sb + 2, 32);
        std::memcpy(dst_f + static_cast<int64_t>(b) * 48, sb + 34, 48);
      }
    }
  }
}

inline void pack_fitq_matrix_sp(int ftype, const uint8_t* src, int64_t src_row_stride, uint8_t* dst, int M, int nb) {
  switch (ftype) {
    case T_FITQ_T2: pack_fitq_matrix_sp_t<T_FITQ_T2>(src, src_row_stride, dst, M, nb); break;
    case T_FITQ_T2P5: pack_fitq_matrix_sp_t<T_FITQ_T2P5>(src, src_row_stride, dst, M, nb); break;
    case T_FITQ_T3: pack_fitq_matrix_sp_t<T_FITQ_T3>(src, src_row_stride, dst, M, nb); break;
    case T_FITQ_T3P5: pack_fitq_matrix_sp_t<T_FITQ_T3P5>(src, src_row_stride, dst, M, nb); break;
    case T_FITQ_T4: pack_fitq_matrix_sp_t<T_FITQ_T4>(src, src_row_stride, dst, M, nb); break;
    case T_FITQ_T5: pack_fitq_matrix_sp_t<T_FITQ_T5>(src, src_row_stride, dst, M, nb); break;
    default: break;
  }
}

template <int FTYPE>
inline void unpack_fitq_row_sp_t(const uint8_t* mat, int M, int nb, int r, uint8_t* dst_row) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int P = BB - 2;
  const int64_t row_p = static_cast<int64_t>(nb) * P;
  const uint8_t* prow = mat + static_cast<int64_t>(r) * row_p;
  const uint16_t* drow = reinterpret_cast<const uint16_t*>(mat + static_cast<int64_t>(M) * row_p) + static_cast<int64_t>(r) * nb;

  if constexpr (FTYPE == T_FITQ_T2 || FTYPE == T_FITQ_T2P5 || FTYPE == T_FITQ_T3) {
    for (int b = 0; b < nb; ++b) {
      std::memcpy(dst_row + static_cast<int64_t>(b) * BB, drow + b, 2);
      std::memcpy(dst_row + static_cast<int64_t>(b) * BB + 2, prow + static_cast<int64_t>(b) * P, P);
    }
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    const uint8_t* src_fw = prow;
    const uint8_t* src_c = prow + static_cast<int64_t>(nb) * 32;
    for (int b = 0; b < nb; ++b) {
      uint8_t* db = dst_row + static_cast<int64_t>(b) * BB;
      std::memcpy(db, drow + b, 2);
      std::memcpy(db + 2, src_c + static_cast<int64_t>(b) * 24, 24);
      std::memcpy(db + 26, src_fw + static_cast<int64_t>(b) * 32, 32);
    }
  } else if constexpr (FTYPE == T_FITQ_T4) {
    for (int b = 0; b < nb; ++b) {
      uint8_t* db = dst_row + static_cast<int64_t>(b) * BB;
      std::memcpy(db, drow + b, 2);
      uint32_t inter[16], w[8], fw[8];
      std::memcpy(inter, prow + static_cast<int64_t>(b) * 64, 64);
      for (int s = 0; s < 8; ++s) {
        w[s] = inter[2 * s + 0];
        fw[s] = inter[2 * s + 1];
      }
      std::memcpy(db + 2, w, 32);
      std::memcpy(db + 34, fw, 32);
    }
  } else {
    const uint8_t* src_w = prow;
    const uint8_t* src_f = prow + static_cast<int64_t>(nb) * 32;
    for (int b = 0; b < nb; ++b) {
      uint8_t* db = dst_row + static_cast<int64_t>(b) * BB;
      std::memcpy(db, drow + b, 2);
      std::memcpy(db + 2, src_w + static_cast<int64_t>(b) * 32, 32);
      std::memcpy(db + 34, src_f + static_cast<int64_t>(b) * 48, 48);
    }
  }
}

inline void unpack_fitq_row_sp(int ftype, const uint8_t* mat, int M, int nb, int r, uint8_t* dst_row) {
  switch (ftype) {
    case T_FITQ_T2: unpack_fitq_row_sp_t<T_FITQ_T2>(mat, M, nb, r, dst_row); break;
    case T_FITQ_T2P5: unpack_fitq_row_sp_t<T_FITQ_T2P5>(mat, M, nb, r, dst_row); break;
    case T_FITQ_T3: unpack_fitq_row_sp_t<T_FITQ_T3>(mat, M, nb, r, dst_row); break;
    case T_FITQ_T3P5: unpack_fitq_row_sp_t<T_FITQ_T3P5>(mat, M, nb, r, dst_row); break;
    case T_FITQ_T4: unpack_fitq_row_sp_t<T_FITQ_T4>(mat, M, nb, r, dst_row); break;
    case T_FITQ_T5: unpack_fitq_row_sp_t<T_FITQ_T5>(mat, M, nb, r, dst_row); break;
    default: break;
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

template <int FTYPE>
struct FitqSpRaw {};

template <> struct FitqSpRaw<T_FITQ_T2> { uint32_t w; uint32_t d_u16; };
template <> struct FitqSpRaw<T_FITQ_T2P5> { uint2 c2; uint32_t d_u16; };
template <> struct FitqSpRaw<T_FITQ_T3> { uint2 c2; uint32_t d_u16; };
template <> struct FitqSpRaw<T_FITQ_T3P5> { uint32_t fw, c; uint32_t d_u16; };
template <> struct FitqSpRaw<T_FITQ_T4> { uint2 wf; uint32_t d_u16; };
template <> struct FitqSpRaw<T_FITQ_T5> { uint32_t w; uint2 f2; uint32_t d_u16; };

// Load 4 consecutive blocks [b0 .. b0+3] of one row in Matrix-Level Split-Plane layout (ZERO SMEM).
template <int FTYPE, bool STREAM_CS = true>
__device__ __forceinline__ void fitq_sp_load4(
    const uint8_t* prow, const uint16_t* drow, int nb, int b0, int lane, FitqSpRaw<FTYPE>& r) {
  r.d_u16 = (lane < 4) ? static_cast<uint32_t>(__ldg(drow + b0 + lane)) : 0u;
  if constexpr (FTYPE == T_FITQ_T2) {
    r.w = fitq_sp_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b0) * 32) + lane);
  } else if constexpr (FTYPE == T_FITQ_T2P5) {
    r.c2 = (lane < 20)
               ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(prow + static_cast<int64_t>(b0) * 40) + lane)
               : make_uint2(0u, 0u);
  } else if constexpr (FTYPE == T_FITQ_T3) {
    r.c2 = (lane < 24)
               ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(prow + static_cast<int64_t>(b0) * 48) + lane)
               : make_uint2(0u, 0u);
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    r.fw = fitq_sp_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b0) * 32) + lane);
    r.c = (lane < 24)
              ? fitq_sp_ld32<STREAM_CS>(
                    reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(nb) * 32 + static_cast<int64_t>(b0) * 24) + lane)
              : 0u;
  } else if constexpr (FTYPE == T_FITQ_T4) {
    r.wf = fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(prow + static_cast<int64_t>(b0) * 64) + lane);
  } else {
    // T_FITQ_T5
    r.w = fitq_sp_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b0) * 32) + lane);
    r.f2 = (lane < 24)
               ? fitq_sp_ld64<STREAM_CS>(
                     reinterpret_cast<const uint2*>(prow + static_cast<int64_t>(nb) * 32 + static_cast<int64_t>(b0) * 48) + lane)
               : make_uint2(0u, 0u);
  }
}

// Bounds-safe load of rem (1..4) blocks [b0 .. b0+rem-1] of one row (zero OOB global reads).
template <int FTYPE, bool STREAM_CS = true>
__device__ __forceinline__ void fitq_sp_load_rem(
    const uint8_t* prow, const uint16_t* drow, int nb, int b0, int rem, int lane, FitqSpRaw<FTYPE>& r) {
  if (rem == 4) {
    fitq_sp_load4<FTYPE, STREAM_CS>(prow, drow, nb, b0, lane, r);
    return;
  }
  r.d_u16 = (lane < rem) ? static_cast<uint32_t>(__ldg(drow + b0 + lane)) : 0u;
  if constexpr (FTYPE == T_FITQ_T2) {
    r.w = (lane < rem * 8)
              ? fitq_sp_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b0) * 32) + lane)
              : 0u;
  } else if constexpr (FTYPE == T_FITQ_T2P5) {
    r.c2 = (lane < rem * 5)
               ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(prow + static_cast<int64_t>(b0) * 40) + lane)
               : make_uint2(0u, 0u);
  } else if constexpr (FTYPE == T_FITQ_T3) {
    r.c2 = (lane < rem * 6)
               ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(prow + static_cast<int64_t>(b0) * 48) + lane)
               : make_uint2(0u, 0u);
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    r.fw = (lane < rem * 8)
               ? fitq_sp_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b0) * 32) + lane)
               : 0u;
    r.c = (lane < rem * 6)
              ? fitq_sp_ld32<STREAM_CS>(
                    reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(nb) * 32 + static_cast<int64_t>(b0) * 24) + lane)
              : 0u;
  } else if constexpr (FTYPE == T_FITQ_T4) {
    r.wf = (lane < rem * 8)
               ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(prow + static_cast<int64_t>(b0) * 64) + lane)
               : make_uint2(0u, 0u);
  } else {
    r.w = (lane < rem * 8)
              ? fitq_sp_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b0) * 32) + lane)
              : 0u;
    r.f2 = (lane < rem * 6)
               ? fitq_sp_ld64<STREAM_CS>(
                     reinterpret_cast<const uint2*>(prow + static_cast<int64_t>(nb) * 32 + static_cast<int64_t>(b0) * 48) + lane)
               : make_uint2(0u, 0u);
  }
}

// Register-direct warp-shuffle decoder for 4 blocks loaded by fitq_sp_load4 / fitq_sp_load_rem (ZERO SMEM, STACK:0).
// Bit-identical to decode_4steps_smem across all 6 formats.
template <int FTYPE>
__device__ __forceinline__ void fitq_sp_decode4(const FitqSpRaw<FTYPE>& r, int lane, float& sc, uint32_t (&q)[4]) {
  using namespace quant::fitq;
  const int bi = lane >> 3, sub = lane & 7;
  sc = f16f(__shfl_sync(0xFFFFFFFFu, r.d_u16, bi));

  if constexpr (FTYPE == T_FITQ_T2) {
    const uint32_t w_cur = r.w;
    const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w_cur, (bi << 3) | ((sub + 7) & 7));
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
  } else if constexpr (FTYPE == T_FITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    auto get_w = [&](int wi) {
      const int src_l = 5 * bi + (wi >> 1);
      const uint32_t lo = __shfl_sync(0xFFFFFFFFu, r.c2.x, src_l);
      const uint32_t hi = __shfl_sync(0xFFFFFFFFu, r.c2.y, src_l);
      return (wi & 1) ? hi : lo;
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
  } else if constexpr (FTYPE == T_FITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    auto get_w = [&](int wi) {
      const int src_l = 6 * bi + (wi >> 1);
      const uint32_t lo = __shfl_sync(0xFFFFFFFFu, r.c2.x, src_l);
      const uint32_t hi = __shfl_sync(0xFFFFFFFFu, r.c2.y, src_l);
      return (wi & 1) ? hi : lo;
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
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    const uint32_t c0 = __shfl_sync(0xFFFFFFFFu, r.c, 6 * bi + wi0);
    const uint32_t c1 = __shfl_sync(0xFFFFFFFFu, r.c, 6 * bi + wi1);
    const uint32_t c2 = __shfl_sync(0xFFFFFFFFu, r.c, 6 * bi + wi2);
    const uint32_t fw = r.fw;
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
  } else if constexpr (FTYPE == T_FITQ_T4) {
    const uint32_t w_cur = r.wf.x, fw = r.wf.y;
    const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w_cur, (bi << 3) | ((sub + 7) & 7));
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
  } else {
    // T_FITQ_T5
    const uint32_t w_cur = r.w;
    const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w_cur, (bi << 3) | ((sub + 7) & 7));
    const int p = sub >> 1;
    const int l_a = 6 * bi + ((3 * p) >> 1);
    const int l_b = l_a + 1;
    const uint32_t ax = __shfl_sync(0xFFFFFFFFu, r.f2.x, l_a);
    const uint32_t ay = __shfl_sync(0xFFFFFFFFu, r.f2.y, l_a);
    const uint32_t bx = __shfl_sync(0xFFFFFFFFu, r.f2.x, l_b);
    const uint32_t by = __shfl_sync(0xFFFFFFFFu, r.f2.y, l_b);
    const bool odd_p = (p & 1) != 0;
    const uint32_t f0 = odd_p ? ay : ax;
    const uint32_t f1 = odd_p ? bx : ay;
    const uint32_t f2 = odd_p ? by : bx;
    uint32_t fv[4];
    if ((sub & 1) == 0) {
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
  }
}

// 4-Row Simultaneous Single-Block Load & Decode (100% 32-lane active for odd tail block b, e.g. b=4 of nb=5):
// Quarter-warp bi = lane >> 3 owns row bi (p_row_my, d_row_my), lane sub = lane & 7 owns steps [4*sub .. 4*sub+3].
template <int FTYPE, bool STREAM_CS = true>
__device__ __forceinline__ void fitq_sp_load1_x4(
    const uint8_t* prow_my, const uint16_t* drow_my, int nb, int b, int lane, FitqSpRaw<FTYPE>& r) {
  const int sub = lane & 7;
  r.d_u16 = (sub == 0) ? static_cast<uint32_t>(__ldg(drow_my + b)) : 0u;
  if constexpr (FTYPE == T_FITQ_T2) {
    r.w = fitq_sp_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(prow_my + static_cast<int64_t>(b) * 32) + sub);
  } else if constexpr (FTYPE == T_FITQ_T2P5) {
    r.c2 = (sub < 5)
               ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(prow_my + static_cast<int64_t>(b) * 40) + sub)
               : make_uint2(0u, 0u);
  } else if constexpr (FTYPE == T_FITQ_T3) {
    r.c2 = (sub < 6)
               ? fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(prow_my + static_cast<int64_t>(b) * 48) + sub)
               : make_uint2(0u, 0u);
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    r.fw = fitq_sp_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(prow_my + static_cast<int64_t>(b) * 32) + sub);
    r.c = (sub < 6)
              ? fitq_sp_ld32<STREAM_CS>(
                    reinterpret_cast<const uint32_t*>(prow_my + static_cast<int64_t>(nb) * 32 + static_cast<int64_t>(b) * 24) + sub)
              : 0u;
  } else if constexpr (FTYPE == T_FITQ_T4) {
    r.wf = fitq_sp_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(prow_my + static_cast<int64_t>(b) * 64) + sub);
  } else {
    r.w = fitq_sp_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(prow_my + static_cast<int64_t>(b) * 32) + sub);
    r.f2 = (sub < 6)
               ? fitq_sp_ld64<STREAM_CS>(
                     reinterpret_cast<const uint2*>(prow_my + static_cast<int64_t>(nb) * 32 + static_cast<int64_t>(b) * 48) + sub)
               : make_uint2(0u, 0u);
  }
}

template <int FTYPE>
__device__ __forceinline__ void fitq_sp_decode1_x4(const FitqSpRaw<FTYPE>& r, int lane, float& sc, uint32_t (&q)[4]) {
  using namespace quant::fitq;
  const int bi = lane >> 3, sub = lane & 7;
  const int qbase = bi << 3;
  sc = f16f(__shfl_sync(0xFFFFFFFFu, r.d_u16, qbase));

  if constexpr (FTYPE == T_FITQ_T2) {
    const uint32_t w_cur = r.w;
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
  } else if constexpr (FTYPE == T_FITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    auto get_w = [&](int wi) {
      const int src_l = qbase + (wi >> 1);
      const uint32_t lo = __shfl_sync(0xFFFFFFFFu, r.c2.x, src_l);
      const uint32_t hi = __shfl_sync(0xFFFFFFFFu, r.c2.y, src_l);
      return (wi & 1) ? hi : lo;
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
  } else if constexpr (FTYPE == T_FITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    auto get_w = [&](int wi) {
      const int src_l = qbase + (wi >> 1);
      const uint32_t lo = __shfl_sync(0xFFFFFFFFu, r.c2.x, src_l);
      const uint32_t hi = __shfl_sync(0xFFFFFFFFu, r.c2.y, src_l);
      return (wi & 1) ? hi : lo;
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
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    const uint32_t c0 = __shfl_sync(0xFFFFFFFFu, r.c, qbase + wi0);
    const uint32_t c1 = __shfl_sync(0xFFFFFFFFu, r.c, qbase + wi1);
    const uint32_t c2 = __shfl_sync(0xFFFFFFFFu, r.c, qbase + wi2);
    const uint32_t fw = r.fw;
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
  } else if constexpr (FTYPE == T_FITQ_T4) {
    const uint32_t w_cur = r.wf.x, fw = r.wf.y;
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
  } else {
    const uint32_t w_cur = r.w;
    const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w_cur, qbase | ((sub + 7) & 7));
    const int p = sub >> 1;
    const int l_a = qbase + ((3 * p) >> 1);
    const int l_b = l_a + 1;
    const uint32_t ax = __shfl_sync(0xFFFFFFFFu, r.f2.x, l_a);
    const uint32_t ay = __shfl_sync(0xFFFFFFFFu, r.f2.y, l_a);
    const uint32_t bx = __shfl_sync(0xFFFFFFFFu, r.f2.x, l_b);
    const uint32_t by = __shfl_sync(0xFFFFFFFFu, r.f2.y, l_b);
    const bool odd_p = (p & 1) != 0;
    const uint32_t f0 = odd_p ? ay : ax;
    const uint32_t f1 = odd_p ? bx : ay;
    const uint32_t f2 = odd_p ? by : bx;
    uint32_t fv[4];
    if ((sub & 1) == 0) {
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
  }
}

// Prefill helper: stage block b of row r from FITQ-SP into row_sm[0..P/4] in canonical odd=true SMEM layout:
//   row_sm[0] = uint32_t(d_u16) << 16  (read by fitq_smem_d(..., 0, true))
//   row_sm[1 .. P/4] = canonical payload words (read directly by fitq_smem_w(..., 0, true, i) with zero funnelshift!).
template <int FTYPE>
__device__ __forceinline__ uint32_t fitq_sp_fetch_odd_word(
    const uint8_t* mat, int M, int nb, int r, int b, int lane) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int P = Tr::kBlockBytes - 2;
  constexpr int NW = P >> 2;
  if (lane == 0) {
    const uint16_t* dp = reinterpret_cast<const uint16_t*>(mat + static_cast<int64_t>(M) * nb * P);
    return static_cast<uint32_t>(__ldg(dp + static_cast<int64_t>(r) * nb + b)) << 16;
  }
  const int wi = lane - 1;
  if (wi >= NW) return 0u;
  const uint8_t* prow = mat + static_cast<int64_t>(r) * nb * P;
  if constexpr (FTYPE == T_FITQ_T2 || FTYPE == T_FITQ_T2P5 || FTYPE == T_FITQ_T3) {
    return __ldg(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b) * P) + wi);
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    // Canonical: c[0..5], fw[0..7]. FITQ-SP: [nb*32B fw][nb*24B c].
    if (wi < 6) {
      return __ldg(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(nb) * 32 + static_cast<int64_t>(b) * 24) + wi);
    }
    return __ldg(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b) * 32) + (wi - 6));
  } else if constexpr (FTYPE == T_FITQ_T4) {
    // Canonical: w[0..7], fw[0..7]. FITQ-SP: interleaved uint2{w[s], fw[s]} per block.
    const int src_w = (wi < 8) ? (2 * wi) : (2 * (wi - 8) + 1);
    return __ldg(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b) * 64) + src_w);
  } else {
    // T_FITQ_T5: canonical: w[0..7], f[0..11]. FITQ-SP: [nb*32B w][nb*48B f].
    if (wi < 8) {
      return __ldg(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(b) * 32) + wi);
    }
    return __ldg(reinterpret_cast<const uint32_t*>(prow + static_cast<int64_t>(nb) * 32 + static_cast<int64_t>(b) * 48) + (wi - 8));
  }
}

#endif  // __CUDACC__

}  // namespace vx::kern::fitq_k
