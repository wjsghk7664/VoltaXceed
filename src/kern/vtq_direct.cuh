#pragma once
// No-scan direct Volta sm_70 VTQ 1.0 routed-expert projection across all 6 tiers (VTQ_T2..VTQ_T5, types 64..69),
// arbitrary 128-column / 8-row expert geometries (Qwen4 2048x512, Flash-Next 2560x640, 2048x640, and TP slices),
// and R = 1..256 multi-request batches (1/2-entry dp4a, 3..8-entry 1-tile HMMA, and 9..16-entry 2-tile HMMA).
#include <type_traits>

#include "kern/vtq_kernels.cuh"

namespace vx::kern::vtq_k {

inline int direct_mode(bool down) {
  static const int gu = [] { const char* v = std::getenv("VX_VTQ_DIRECT_GU"); return (v && *v) ? std::atoi(v) : 2; }();
  static const int dn = [] { const char* v = std::getenv("VX_VTQ_DIRECT_DN"); return (v && *v) ? std::atoi(v) : 2; }();
  const int m = down ? dn : gu;
  return (m == 1 || m == 2) ? m : 0;
}

__device__ __forceinline__ uint32_t direct_lookup(uint32_t book, uint32_t sel, uint32_t i0, uint32_t i1,
                                                  uint32_t i2, uint32_t i3) {
  const uint32_t v0 = __shfl_sync(0xffffffffu, book, i0);
  const uint32_t v1 = __shfl_sync(0xffffffffu, book, i1);
  const uint32_t v2 = __shfl_sync(0xffffffffu, book, i2);
  const uint32_t v3 = __shfl_sync(0xffffffffu, book, i3);
  return __byte_perm(__byte_perm(v0, v1, sel), __byte_perm(v2, v3, sel), 0x5410u);
}

template <int VTYPE>
struct DirectRegBook;

template <>
struct DirectRegBook<vx::quant::vtq::kVTQ_T2> {
  uint32_t eb2 = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    eb2 = vx::quant::vtq::kVtqDevB2[(lane & 3) * 2];
#else
    (void)lane;
#endif
  }
};

template <>
struct DirectRegBook<vx::quant::vtq::kVTQ_T2P5> {
  uint32_t eb3_lo = 0u, eb3_hi = 0u, eb2 = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    const int s2 = (lane & 3) * 2;
    eb3_lo = vx::quant::vtq::kVtqDevB3[s2][0];
    eb3_hi = vx::quant::vtq::kVtqDevB3[s2][1];
    eb2    = vx::quant::vtq::kVtqDevB2[s2];
#else
    (void)lane;
#endif
  }
};

template <>
struct DirectRegBook<vx::quant::vtq::kVTQ_T3> {
  uint32_t eb3_lo = 0u, eb3_hi = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    const int s2 = (lane & 3) * 2;
    eb3_lo = vx::quant::vtq::kVtqDevB3[s2][0];
    eb3_hi = vx::quant::vtq::kVtqDevB3[s2][1];
#else
    (void)lane;
#endif
  }
};

template <>
struct DirectRegBook<vx::quant::vtq::kVTQ_T3P5> {
  uint32_t book4 = 0u, eb3_lo = 0u, eb3_hi = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    const int s2 = (lane & 3) * 2;
    book4  = vx::quant::vtq::kVtqPkEvenB4[lane & 15];
    eb3_lo = vx::quant::vtq::kVtqDevB3[s2][0];
    eb3_hi = vx::quant::vtq::kVtqDevB3[s2][1];
#else
    (void)lane;
#endif
  }
};

template <>
struct DirectRegBook<vx::quant::vtq::kVTQ_T4> {
  uint32_t book4 = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    book4 = vx::quant::vtq::kVtqPkEvenB4[lane & 15];
#else
    (void)lane;
#endif
  }
};

template <>
struct DirectRegBook<vx::quant::vtq::kVTQ_T5> {
  uint32_t book5 = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    book5 = vx::quant::vtq::kVtqPkEvenB5[lane];
#else
    (void)lane;
#endif
  }
};

// Zero-SMEM, zero-LDC warp-register decoder for all 6 pre-swizzled [M=8 x K=128] VTQ Quadpair super-tiles.
// Bit-exact with vtq_load_decode_lane_qp_lut<VTYPE>.
template <int VTYPE>
__device__ __forceinline__ void direct_decode_reg(const uint8_t* tile, int lane, const DirectRegBook<VTYPE>& rb,
                                                  float& scale, uint32_t (&d)[8]) {
  using namespace vx::quant::vtq;
  scale = f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + lane_row(lane)));

  if constexpr (VTYPE == kVTQ_T2) {
    const uint2 u = vtq_ld64<true>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    const uint32_t words[4] = {u.x & 0xFFFFu, u.x >> 16, u.y & 0xFFFFu, u.y >> 16};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t last = ((w >> 14) & 2u) | (__popc(w & 0x2AAAu) & 1u);
      const uint32_t t2 = (i == 0) ? 0xA4876C46u : __shfl_sync(0xffffffffu, rb.eb2, state);
      const uint32_t a = lut4_b2_word(t2, (w >> 1) & 3u, (w >> 3) & 3u, (w >> 5) & 3u, (w >> 7) & 3u);
      const uint32_t b = lut4_b2_word(t2, (w >> 9) & 3u, (w >> 11) & 3u, (w >> 13) & 3u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 2) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    const uint2 u = vtq_ld64<true>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    const uint32_t hi16 = __ldg(reinterpret_cast<const uint16_t*>(tile + 272) + lane);
    const uint32_t words[4] = {u.x & 0xFFFFu, u.x >> 16, u.y & 0xFFFFu, u.y >> 16};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], h4 = (hi16 >> (4 * i)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 3u) | ((h & 1u) << 2);
      const uint32_t u1 = ((bw >> 3) & 3u) | ((h & 2u) << 1);
      const uint32_t u2 = ((bw >> 5) & 3u) | (h & 4u);
      const uint32_t u3 = ((bw >> 7) & 3u) | ((h >> 1) & 4u);
      const uint32_t last = ((bw >> 14) & 2u) | (__popc(bw & 0x2AAAu) & 1u);
      const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xffffffffu, rb.eb3_lo, state);
      const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xffffffffu, rb.eb3_hi, state);
      const uint32_t t2    = (i == 0) ? 0xA4876C46u : __shfl_sync(0xffffffffu, rb.eb2,    state);
      const uint32_t a = lut4_b3_words(t3_lo, t3_hi, u0, u1, u2, u3);
      const uint32_t b = lut4_b2_word(t2, (bw >> 9) & 3u, (bw >> 11) & 3u, (bw >> 13) & 3u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 2) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T3) {
    const uint2 u = vtq_ld64<true>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    const uint32_t hi32 = vtq_ld32<true>(reinterpret_cast<const uint32_t*>(tile + 272) + lane);
    const uint32_t words[4] = {
        (u.x & 0xFFFFu) | ((hi32 & 0xFFu) << 16),
        (u.x >> 16)     | (((hi32 >> 8) & 0xFFu) << 16),
        (u.y & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16),
        (u.y >> 16)     | (((hi32 >> 24) & 0xFFu) << 16)};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t last = ((w >> 21) & 6u) | (__popc(w & 0x092492u) & 1u);
      const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xffffffffu, rb.eb3_lo, state);
      const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xffffffffu, rb.eb3_hi, state);
      const uint32_t a = lut4_b3_words(t3_lo, t3_hi, (w >> 1) & 7u, (w >> 4) & 7u, (w >> 7) & 7u, (w >> 10) & 7u);
      const uint32_t b = lut4_b3_words(t3_lo, t3_hi, (w >> 13) & 7u, (w >> 16) & 7u, (w >> 19) & 7u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    const uint2 u = vtq_ld64<true>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    const uint32_t mid32 = vtq_ld32<true>(reinterpret_cast<const uint32_t*>(tile + 272) + lane);
    const uint32_t hi16  = __ldg(reinterpret_cast<const uint16_t*>(tile + 400) + lane);
    const uint32_t words[4] = {
        (u.x & 0xFFFFu) | ((mid32 & 0xFFu) << 16),
        (u.x >> 16)     | (((mid32 >> 8) & 0xFFu) << 16),
        (u.y & 0xFFFFu) | (((mid32 >> 16) & 0xFFu) << 16),
        (u.y >> 16)     | (((mid32 >> 24) & 0xFFu) << 16)};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], h4 = (hi16 >> (4 * i)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 7u)  | ((h & 1u) << 3);
      const uint32_t u1 = ((bw >> 4) & 7u)  | ((h & 2u) << 2);
      const uint32_t u2 = ((bw >> 7) & 7u)  | ((h & 4u) << 1);
      const uint32_t u3 = ((bw >> 10) & 7u) | (h & 8u);
      const uint32_t last = ((bw >> 21) & 6u) | (__popc(bw & 0x092492u) & 1u);
      const uint32_t sel = (i == 0) ? 0x40u : (0x40u + static_cast<uint32_t>(state) * 0x11u);
      const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xffffffffu, rb.eb3_lo, state);
      const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xffffffffu, rb.eb3_hi, state);
      const uint32_t a = direct_lookup(rb.book4, sel, u0, u1, u2, u3);
      const uint32_t b = lut4_b3_words(t3_lo, t3_hi, (bw >> 13) & 7u, (bw >> 16) & 7u, (bw >> 19) & 7u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T4) {
    const uint4 v = vtq_ld128<true>(reinterpret_cast<const uint4*>(tile + 16) + lane);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    uint32_t sel = 0x40u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t last = ((w >> 28) & 14u) | (__popc(w & 0x02222222u) & 1u);
      const uint32_t a = direct_lookup(rb.book4, sel, (w >> 1) & 15u, (w >> 5) & 15u, (w >> 9) & 15u, (w >> 13) & 15u);
      const uint32_t b = direct_lookup(rb.book4, sel, (w >> 17) & 15u, (w >> 21) & 15u, (w >> 25) & 15u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      sel = 0x40u + (((r >> 1) & 1u) | ((r >> 4) & 2u)) * 0x11u;
    }
  } else {
    const uint4 v = vtq_ld128<true>(reinterpret_cast<const uint4*>(tile + 16) + lane);
    const uint32_t high = vtq_ld32<true>(reinterpret_cast<const uint32_t*>(tile + 528) + lane);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    uint32_t sel = 0x40u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t lo = r ^ inv, hi = (high >> (8 * i)) ^ inv;
      const uint32_t last = ((hi >> 3) & 30u) | (__popc(lo & 0x84210842u) & 1u);
      const uint32_t a = direct_lookup(rb.book5, sel, (lo >> 1) & 31u, (lo >> 6) & 31u, (lo >> 11) & 31u, (lo >> 16) & 31u);
      const uint32_t b = direct_lookup(rb.book5, sel, (lo >> 21) & 31u, (lo >> 26) & 31u, ((lo >> 31) | (hi << 1)) & 31u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      sel = 0x40u + (((r >> 1) & 1u) | ((r >> 5) & 2u)) * 0x11u;
    }
  }
}

__device__ __forceinline__ int direct_dot(const uint32_t (&mw)[8], const VtqAct128* x, int q) {
  const int4 a = __ldg(reinterpret_cast<const int4*>(x->qs[q]));
  const int4 b = __ldg(reinterpret_cast<const int4*>(x->qs[q]) + 1);
  int u = dp4a_u8s8(mw[0], a.x, 0), v = dp4a_u8s8(mw[4], b.x, 0);
  u = dp4a_u8s8(mw[1], a.y, u); v = dp4a_u8s8(mw[5], b.y, v);
  u = dp4a_u8s8(mw[2], a.z, u); v = dp4a_u8s8(mw[6], b.z, v);
  u = dp4a_u8s8(mw[3], a.w, u); v = dp4a_u8s8(mw[7], b.w, v);
  int sum = u + v - 128 * static_cast<int>(__ldg(&x->sum_q[q]));
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  sum += __shfl_xor_sync(0xffffffffu, sum, 8);
  return sum;
}

// Each block owns 32 contiguous output channels (4 warps x 8-row Quadpair super-tile) for one group at a time.
// Eliminates scanning over unrelated groups and shared activation staging across all 6 VTQ tiers and all (H, FF).
// For multi-request windows (R = 32..256), groups with 9..16+ routed tokens share one weight decode across two m8n8k4 tiles.
template <int VTYPE, bool Down, bool Register, int H_T = 0, int FF_T = 0>
__global__ void __launch_bounds__(128, 4) vtq_direct_kernel(
    const unsigned long long* __restrict__ ptr, const int* __restrict__ starts, const int* __restrict__ count,
    const int* __restrict__ index, const VtqAct128* __restrict__ x, int64_t offset,
    int n_embd_rt, int n_ff_rt, float* __restrict__ y, float* __restrict__ up,
    const int* __restrict__ ent_tok_opt = nullptr, const float* __restrict__ wts_opt = nullptr,
    float* __restrict__ ybuf_accum_opt = nullptr) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int ng = *count;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int H = (H_T > 0) ? H_T : n_embd_rt;
  const int FF = (FF_T > 0) ? FF_T : n_ff_rt;
  const int NB = (Down ? FF : H) >> 7;
  const int M = Down ? H : FF;
  const int m_tiles = M >> 3;
  const int total_tiles = Down ? m_tiles : (2 * m_tiles);

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane_quadpair(lane), j = lane_row(lane);
  const int tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);

  __shared__ std::conditional_t<Register, uint32_t, VtqSmemLut<VTYPE>> shared_table;
  DirectRegBook<VTYPE> rbook{};
  if constexpr (Register) {
    (void)shared_table;
    rbook.init(lane);
  } else {
    init_vtq_smem_lut<VTYPE>(shared_table, static_cast<int>(threadIdx.x), 128);
    __syncthreads();
  }

  if (tile >= total_tiles) return;

  const bool is_up = !Down && (tile >= m_tiles);
  const int row = tile * 8 - (is_up ? M : 0);
  const int64_t offs = (Down || is_up ? offset : 0) + static_cast<int64_t>(row >> 3) * NB * TB;
  float* out = (is_up ? up : y) + row;
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const int ca = 4 * q + (lane & 2);
  const int rr = 4 * q + (lane & 1) + (lane & 16);
  (void)ra; (void)ca; (void)rr;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const uint8_t* w = reinterpret_cast<const uint8_t*>(ptr[g]) + offs;
    const int end = starts[g + 1];
    for (int ec = starts[g]; ec < end;) {
      const int rem = end - ec;
      const int nc = (rem == 9 || rem == 10) ? 8 : min(rem, 16);
      const int next_ec = ec + nc;
      if (nc <= 2) {
        const int i0 = Down ? ec : index[ec];
        const int i1 = (nc == 2) ? (Down ? (ec + 1) : index[ec + 1]) : i0;
        const VtqAct128* a0_base = x + static_cast<int64_t>(i0) * NB;
        const VtqAct128* a1_base = x + static_cast<int64_t>(i1) * NB;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          float d;
          uint32_t mw[8];
          if constexpr (Register) direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          else vtq_load_decode_lane_qp_lut<VTYPE, true>(w + static_cast<int64_t>(b) * TB, lane, shared_table, d, mw);
          const VtqAct128* a0 = a0_base + b;
          const int diff0 = direct_dot(mw, a0, q);
          const float s0 = __ldg(&a0->scale);
          acc0 += static_cast<float>(diff0) * (Down ? (0.5f * d * s0) : (d * (0.5f * s0)));
          if (nc == 2) {
            const VtqAct128* a1 = a1_base + b;
            const int diff1 = direct_dot(mw, a1, q);
            const float s1 = __ldg(&a1->scale);
            acc1 += static_cast<float>(diff1) * (Down ? (0.5f * d * s1) : (d * (0.5f * s1)));
          }
        }
        if (q == 0) {
          if constexpr (Down) {
            if (ybuf_accum_opt) {
              const int c0 = index[ec];
              atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec]) * M + row + j, __ldg(wts_opt + c0) * acc0);
              if (nc == 2) {
                const int c1 = index[ec + 1];
                atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + 1]) * M + row + j, __ldg(wts_opt + c1) * acc1);
              }
            } else {
              out[static_cast<int64_t>(index[ec]) * M + j] = acc0;
              if (nc == 2) out[static_cast<int64_t>(index[ec + 1]) * M + j] = acc1;
            }
          } else {
            out[static_cast<int64_t>(ec) * M + j] = acc0;
            if (nc == 2) out[static_cast<int64_t>(ec + 1) * M + j] = acc1;
          }
        }
      } else if (nc <= 8) {
        const int src = ec + (j < nc ? j : 0);
        const int id = Down ? src : index[src];
        const VtqAct128* ax_base = x + static_cast<int64_t>(id) * NB;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          float d;
          uint32_t mw[8];
          if constexpr (Register) direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          else vtq_load_decode_lane_qp_lut<VTYPE, true>(w + static_cast<int64_t>(b) * TB, lane, shared_table, d, mw);
          vtq_accum_block_imma8816_sm75(acc0, acc1, mw, d, ax_base + b, lane, q);
        }
        const int r_out = lane >> 2;
        const int c0_out = (lane & 3) * 2;
        auto emit_vd = [&](int c, float val) {
          if (c >= nc) return;
          if constexpr (Down) {
            if (ybuf_accum_opt) {
              const int cell = index[ec + c];
              atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + c]) * M + row + r_out,
                        __ldg(wts_opt + cell) * val);
            } else {
              out[static_cast<int64_t>(index[ec + c]) * M + r_out] = val;
            }
          } else {
            out[static_cast<int64_t>(ec + c) * M + r_out] = val;
          }
        };
        emit_vd(c0_out, acc0);
        emit_vd(c0_out + 1, acc1);
#else
        float acc[8] = {};
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          const VtqAct128* ax = ax_base + b;
          const int4 p = __ldg(reinterpret_cast<const int4*>(ax->qs[q]));
          const int4 t = __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 1);
          const int32_t packed[8] = {p.x, p.y, p.z, p.w, t.x, t.y, t.z, t.w};
          const float sx = __ldg(&ax->scale);
          float d;
          uint32_t mw[8];
          if constexpr (Register) direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          else vtq_load_decode_lane_qp_lut<VTYPE, true>(w + static_cast<int64_t>(b) * TB, lane, shared_table, d, mw);
          float sub[8] = {};
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            uint32_t a0, a1, b0, b1;
            bytes4_to_half2x2_0x6000(mw[z], a0, a1);
            s8x4_to_half2x2(packed[z], b0, b1);
            vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
          }
          const float sa = __shfl_sync(0xffffffffu, d, rr);
          const float sb = __shfl_sync(0xffffffffu, d, rr + 2);
#pragma unroll
          for (int z = 0; z < 4; ++z) {
            const int i = (z & 1) + 2 * (z & 2);
            const float scale = __shfl_sync(0xffffffffu, sx, ca + (z & 1) + 8 * (z & 2));
            acc[i]     = fmaf(sa * scale, sub[i],     acc[i]);
            acc[i + 2] = fmaf(sb * scale, sub[i + 2], acc[i + 2]);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
          acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
          const int c = (lane & 2) + (i & 1) + (i & 4);
          if (q == 0 && c < nc) {
            if constexpr (Down) {
              if (ybuf_accum_opt) {
                const int cell = index[ec + c];
                atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + c]) * M + row + ra + (i & 2),
                          __ldg(wts_opt + cell) * acc[i]);
              } else {
                out[static_cast<int64_t>(index[ec + c]) * M + ra + (i & 2)] = acc[i];
              }
            } else {
              out[static_cast<int64_t>(ec + c) * M + ra + (i & 2)] = acc[i];
            }
          }
        }
#endif
      } else {
        const int nc1 = nc - 8;
        const int src0 = ec + j;
        const int src1 = ec + 8 + (j < nc1 ? j : 0);
        const int id0 = Down ? src0 : index[src0];
        const int id1 = Down ? src1 : index[src1];
        const VtqAct128* ax0_base = x + static_cast<int64_t>(id0) * NB;
        const VtqAct128* ax1_base = x + static_cast<int64_t>(id1) * NB;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        float acc0_0 = 0.0f, acc0_1 = 0.0f, acc1_0 = 0.0f, acc1_1 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          float d;
          uint32_t mw[8];
          if constexpr (Register) direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          else vtq_load_decode_lane_qp_lut<VTYPE, true>(w + static_cast<int64_t>(b) * TB, lane, shared_table, d, mw);
          vtq_accum_block_imma8816_sm75(acc0_0, acc0_1, mw, d, ax0_base + b, lane, q);
          vtq_accum_block_imma8816_sm75(acc1_0, acc1_1, mw, d, ax1_base + b, lane, q);
        }
        const int r_out = lane >> 2;
        const int c0_out = (lane & 3) * 2;
        auto emit_vd2 = [&](int c_abs, float val) {
          if constexpr (Down) {
            if (ybuf_accum_opt) {
              const int cell = index[ec + c_abs];
              atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + c_abs]) * M + row + r_out,
                        __ldg(wts_opt + cell) * val);
            } else {
              out[static_cast<int64_t>(index[ec + c_abs]) * M + r_out] = val;
            }
          } else {
            out[static_cast<int64_t>(ec + c_abs) * M + r_out] = val;
          }
        };
        emit_vd2(c0_out, acc0_0);
        emit_vd2(c0_out + 1, acc0_1);
        if (c0_out < nc1) emit_vd2(8 + c0_out, acc1_0);
        if (c0_out + 1 < nc1) emit_vd2(8 + c0_out + 1, acc1_1);
#else
        float acc0[8] = {}, acc1[8] = {};
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          const VtqAct128* ax0 = ax0_base + b;
          const VtqAct128* ax1 = ax1_base + b;
          const int4 p0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]));
          const int4 t0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
          const int4 p1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]));
          const int4 t1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
          const int32_t pk0[8] = {p0.x, p0.y, p0.z, p0.w, t0.x, t0.y, t0.z, t0.w};
          const int32_t pk1[8] = {p1.x, p1.y, p1.z, p1.w, t1.x, t1.y, t1.z, t1.w};
          const float sx0 = __ldg(&ax0->scale);
          const float sx1 = __ldg(&ax1->scale);
          float d;
          uint32_t mw[8];
          if constexpr (Register) direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          else vtq_load_decode_lane_qp_lut<VTYPE, true>(w + static_cast<int64_t>(b) * TB, lane, shared_table, d, mw);
          float sub0[8] = {}, sub1[8] = {};
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            uint32_t a0, a1, b0, b1;
            bytes4_to_half2x2_0x6000(mw[z], a0, a1);
            s8x4_to_half2x2(pk0[z], b0, b1);
            vtq_mma_m8n8k4(sub0, a0, a1, b0, b1);
            s8x4_to_half2x2(pk1[z], b0, b1);
            vtq_mma_m8n8k4(sub1, a0, a1, b0, b1);
          }
          const float sa = __shfl_sync(0xffffffffu, d, rr);
          const float sb = __shfl_sync(0xffffffffu, d, rr + 2);
#pragma unroll
          for (int z = 0; z < 4; ++z) {
            const int i = (z & 1) + 2 * (z & 2);
            const int sl = ca + (z & 1) + 8 * (z & 2);
            const float sc0 = __shfl_sync(0xffffffffu, sx0, sl);
            const float sc1 = __shfl_sync(0xffffffffu, sx1, sl);
            acc0[i]     = fmaf(sa * sc0, sub0[i],     acc0[i]);
            acc0[i + 2] = fmaf(sb * sc0, sub0[i + 2], acc0[i + 2]);
            acc1[i]     = fmaf(sa * sc1, sub1[i],     acc1[i]);
            acc1[i + 2] = fmaf(sb * sc1, sub1[i + 2], acc1[i + 2]);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
          acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
          acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
          acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
          const int c = (lane & 2) + (i & 1) + (i & 4);
          if (q == 0) {
            if constexpr (Down) {
              if (ybuf_accum_opt) {
                const int c0 = index[ec + c];
                atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + c]) * M + row + ra + (i & 2),
                          __ldg(wts_opt + c0) * acc0[i]);
                if (c < nc1) {
                  const int c1 = index[ec + 8 + c];
                  atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + 8 + c]) * M + row + ra + (i & 2),
                            __ldg(wts_opt + c1) * acc1[i]);
                }
              } else {
                out[static_cast<int64_t>(index[ec + c]) * M + ra + (i & 2)] = acc0[i];
                if (c < nc1) out[static_cast<int64_t>(index[ec + 8 + c]) * M + ra + (i & 2)] = acc1[i];
              }
            } else {
              out[static_cast<int64_t>(ec + c) * M + ra + (i & 2)] = acc0[i];
              if (c < nc1) out[static_cast<int64_t>(ec + 8 + c) * M + ra + (i & 2)] = acc1[i];
            }
          }
        }
#endif
      }
      ec = next_ec;
    }
  }
}

template <int VTYPE, bool Down>
inline void launch_direct(int mode, int cells, int n_embd, int n_ff, cudaStream_t s,
                          const unsigned long long* ptr, const int* starts, const int* count,
                          const int* index, const VtqAct128* x, int64_t offset, float* out, float* up,
                          const int* ent_tok_opt = nullptr, const float* wts_opt = nullptr,
                          float* ybuf_accum_opt = nullptr, int gy_override = 0) {
  const int m_rows = Down ? n_embd : (2 * n_ff);
  const int total_tiles = m_rows >> 3;
  if (total_tiles <= 0) return;
  const int max_gy = (cells <= 160) ? 48 : ((cells <= 640) ? 64 : 128);
  const int eff_gy = (Down && gy_override > 0) ? std::clamp(gy_override, 1, std::max(1, cells))
                                               : std::clamp(cells, 1, max_gy);
  const dim3 grid(static_cast<unsigned>((total_tiles + 3) >> 2), static_cast<unsigned>(eff_gy));
  if (mode == 1) {
    vtq_direct_kernel<VTYPE, Down, false, 0, 0><<<grid, 128, 0, s>>>(
        ptr, starts, count, index, x, offset, n_embd, n_ff, out, up, ent_tok_opt, wts_opt, ybuf_accum_opt);
    return;
  }
  if (n_embd == 2048 && n_ff == 512) {
    vtq_direct_kernel<VTYPE, Down, true, 2048, 512><<<grid, 128, 0, s>>>(
        ptr, starts, count, index, x, offset, 2048, 512, out, up, ent_tok_opt, wts_opt, ybuf_accum_opt);
  } else if (n_embd == 2560 && n_ff == 640) {
    vtq_direct_kernel<VTYPE, Down, true, 2560, 640><<<grid, 128, 0, s>>>(
        ptr, starts, count, index, x, offset, 2560, 640, out, up, ent_tok_opt, wts_opt, ybuf_accum_opt);
  } else if (n_embd == 2048 && n_ff == 640) {
    vtq_direct_kernel<VTYPE, Down, true, 2048, 640><<<grid, 128, 0, s>>>(
        ptr, starts, count, index, x, offset, 2048, 640, out, up, ent_tok_opt, wts_opt, ybuf_accum_opt);
  } else {
    vtq_direct_kernel<VTYPE, Down, true, 0, 0><<<grid, 128, 0, s>>>(
        ptr, starts, count, index, x, offset, n_embd, n_ff, out, up, ent_tok_opt, wts_opt, ybuf_accum_opt);
  }
}

// Legacy 2048x512 T5 convenience overload for backwards source compatibility.
template <bool Down>
inline void launch_direct(int mode, int cells, cudaStream_t s, const unsigned long long* ptr, const int* starts,
                          const int* count, const int* index, const VtqAct128* x, int64_t offset,
                          float* out, float* up) {
  launch_direct<vx::quant::vtq::kVTQ_T5, Down>(mode, cells, 2048, 512, s, ptr, starts, count, index, x, offset, out, up);
}

}  // namespace vx::kern::vtq_k
