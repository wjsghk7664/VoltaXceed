#pragma once
// hc3_expert_g4.cuh - gate/up for the NL4 formats (ggml types 56 NL4_32, 57 NL4_16; 4-bit L4 lane layout).
// Included from kern/hc3_expert.cuh only (after hc3_expert_g3.cuh; reuses GulAct, GulAct8, imma_16832_s8, Layout, GRP_NC).
//
// Design & Hardware Budget:
//   - Weight load: exactly 5 x 128-bit coalesced evict-first loads (`ld.global.cs.nc.v4.u32`), 0 tail loads.
//   - Decode: register-only 16-entry non-linear PRMT lookup (`nl4_tab16`, 0 shared-memory LDS, 0 bank conflicts).
//   - Compute: dp4a (`gulop_g4_kernel`, sm_70+) and sm_80+ INT8 Tensor Core (`gulop_g4_imma16832_cta_kernel`).
//   - Batch invariant: fixed per-entry item order & xor tree identical across all R buckets.
#include "kern/nl3_shfl_lut.cuh"
#include "quant/nl4.h"

namespace vx::kern::hc3 {
namespace g4 {

inline constexpr int kDD = quant::nl4::kDD;  // 5120
inline constexpr int kCC = quant::nl4::kCC;  // 5200

template <int GR> struct Fmt4;
template <> struct Fmt4<32> {
  static constexpr int GB = 5360;
  struct W { int g[8]; int ls; float dw; };
};
template <> struct Fmt4<16> {
  static constexpr int GB = 5520;
  struct W { int g[8]; int ls0, ls1; float dw; };
};

template <int GR> __host__ __device__ constexpr int cc_off(int i, int t) {
  return GR == 32 ? kCC + i * 40 + (4 * (t >> 3) + ((t & 7) >> 1)) * 5 : kCC + i * 80 + 5 * t;
}

// Register-only 0-LDS 16-entry int8 table lookup for kvalues_iq4nl:
//   {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
__device__ __forceinline__ int2 tab16_reg(uint32_t q4) {
  constexpr uint32_t kT0 = 0xBFAD9881u;
  constexpr uint32_t kT1 = 0xF6EADDCFu;
  constexpr uint32_t kT2 = 0x26190D01u;
  constexpr uint32_t kT3 = 0x71594535u;
  const uint32_t q7 = q4 & 0x77777777u;
  const uint32_t sel_lh = 0x32103210u | ((q4 & 0x88888888u) >> 1);
  const uint32_t lo0 = __byte_perm(kT0, kT1, q7);
  const uint32_t hi0 = __byte_perm(kT2, kT3, q7);
  const uint32_t t0 = __byte_perm(lo0, hi0, sel_lh);
  const uint32_t lo1 = __byte_perm(kT0, kT1, q7 >> 16);
  const uint32_t hi1 = __byte_perm(kT2, kT3, q7 >> 16);
  const uint32_t t1 = __byte_perm(lo1, hi1, sel_lh >> 16);
  return make_int2(static_cast<int>(__byte_perm(t0, t1, 0x6420u)),
                   static_cast<int>(__byte_perm(t0, t1, 0x7531u)));
}

// One lane's 5 items of one row: exactly 5 x uint4 (80 B) + d (3 u32) + mults (2 u32)
struct Raw { uint4 w[5]; uint32_t d0, d1, d2, c0, c1; };

template <int GR>
__device__ __forceinline__ void load(const uint8_t* mat, int r, int t, Raw& X) {
  const uint8_t* gb = mat + static_cast<size_t>(r >> 2) * Fmt4<GR>::GB;
  const int i = r & 3, h = t >> 3;
#pragma unroll
  for (int j = 0; j < 5; ++j) X.w[j] = g3::ld128(gb + ((i * 5 + j) * 16 + t) * 16);
  const uint8_t* d4 = gb + kDD + i * 20 + h * 8;
  X.d0 = g3::ld32(d4);
  X.d1 = g3::ld32(d4 + 4);
  X.d2 = g3::ld32(d4 + 8);
  const uint8_t* c4 = gb + (cc_off<GR>(i, t) & ~3);
  X.c0 = g3::ld32(c4);
  X.c1 = g3::ld32(c4 + 4);
}

template <int GR>
__device__ __forceinline__ typename Fmt4<GR>::W dec(const Raw& X, int t, int j) {
  typename Fmt4<GR>::W r;
  const uint4 qw = X.w[j];
  const int2 v0 = tab16_reg(qw.x);
  const int2 v1 = tab16_reg(qw.y);
  const int2 v2 = tab16_reg(qw.z);
  const int2 v3 = tab16_reg(qw.w);
  r.g[0] = v0.x; r.g[1] = v1.x; r.g[2] = v2.x; r.g[3] = v3.x;
  r.g[4] = v0.y; r.g[5] = v1.y; r.g[6] = v2.y; r.g[7] = v3.y;

  const uint32_t dsh = (t >> 3) ? 16u : 0u;
  const uint32_t dw32 = j < 2 ? __funnelshift_r(X.d0, X.d1, dsh)
                      : j < 4 ? __funnelshift_r(X.d1, X.d2, dsh)
                              : (X.d2 >> dsh);
  r.dw = __half2float(__ushort_as_half(static_cast<unsigned short>((dw32 >> (16 * (j & 1))) & 0xFFFFu)));

  const uint32_t csh = static_cast<uint32_t>(cc_off<GR>(0, t) & 3) * 8u;
  const uint32_t cs0 = __funnelshift_r(X.c0, X.c1, csh);
  const uint8_t b = j < 4 ? static_cast<uint8_t>(cs0 >> (8 * j)) : static_cast<uint8_t>(X.c1 >> csh);
  if constexpr (GR == 32) {
    r.ls = 1 + 2 * static_cast<int>((t & 1) ? (b >> 4) : (b & 15u));
  } else {
    r.ls0 = 1 + 2 * static_cast<int>(b & 15u);
    r.ls1 = 1 + 2 * static_cast<int>(b >> 4);
  }
  return r;
}

template <int GR>
__device__ __forceinline__ int sumi(const typename Fmt4<GR>::W& w, const int (&x)[8]) {
  if constexpr (GR == 32) {
    int s = 0;
#pragma unroll
    for (int p = 0; p < 8; ++p) s = ggml_cuda_dp4a(w.g[p], x[p], s);
    return s * w.ls;
  } else {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) s0 = ggml_cuda_dp4a(w.g[p], x[p], s0);
#pragma unroll
    for (int p = 4; p < 8; ++p) s1 = ggml_cuda_dp4a(w.g[p], x[p], s1);
    return s0 * w.ls0 + s1 * w.ls1;
  }
}

template <int GR, int NC, int LIMBS = 1>
__device__ __forceinline__ void row(const Raw& X, const uint8_t* xbuf, int t, float (&s)[NC], int n_active = NC) {
  float s16[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) { s[c] = 0.0f; s16[c] = 0.0f; }
  auto item = [&](int j, int k, float (&acc)[NC]) {
    const typename Fmt4<GR>::W w = dec<GR>(X, t, j);
    auto step_c = [&](int c) {
      auto accum_limb = [&](const uint8_t* xb) {
        int x[8];
        float dlo;
        GulAct::words(xb, c, k, x, dlo);
        acc[c] = __fmaf_rn(__fmul_rn(w.dw, dlo), __int2float_rn(sumi<GR>(w, x)), acc[c]);
      };
      accum_limb(xbuf);
      if constexpr (LIMBS == 2) accum_limb(xbuf + GulAct::bytes);
    };
    step_c(0);
    if constexpr (NC > 1) if (n_active > 1) {
      step_c(1);
      if constexpr (NC > 2) if (n_active > 2) {
        step_c(2);
        if constexpr (NC > 3) if (n_active > 3) step_c(3);
      }
    }
  };
  item(0, t, s);
  item(1, t + 32, s);
  item(2, t + 64, s);
  item(3, t + 16, s16);
  item(4, t + 48, s16);
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    if (c == 0 || c < n_active) {
      s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
      s[c] = __fmul_rn(s[c], 1.0f / 127.0f);
    }
  }
}

}  // namespace g4

template <int GR, int LIMBS = 1, bool MULTI_OPT = true>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__global__ void __launch_bounds__(256, 2)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ void __launch_bounds__(256, LIMBS == 1 ? 2 : 1)
#else
__global__ void __launch_bounds__(256, LIMBS == 1 ? 3 : 2)
#endif
gulop_g4_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                const block_q8_1* __restrict__ xq, const block_q8_1* __restrict__ xq2, Layout L,
                float* __restrict__ gate, float* __restrict__ up, int weighted = 1, int pipe = 1) {
  const int n_ff = L.n_ff, nt = 2 * n_ff / 16;
  __shared__ __align__(16) uint8_t s_x[GulAct::bytes * LIMBS];
  __shared__ int s_u[2];
  const int ng = *n_groups;
  const bool wsplit = weighted && n_groups[1] > ng;
  if (wsplit) {
    if (threadIdx.x == 0) {
      long long W = 0;
      for (int g = 0; g < ng; ++g) W += static_cast<long long>(nt) * (2 + (grp_start[g + 1] - grp_start[g]));
      s_u[0] = gul_first_unit(grp_start, ng, nt, W * blockIdx.x / gridDim.x);
      s_u[1] = gul_first_unit(grp_start, ng, nt, W * (blockIdx.x + 1) / gridDim.x);
    }
    __syncthreads();
  }
  const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
  int sg = -1, se = -1;
  auto load_tile = [&](int g, int tile, g4::Raw& raw) {
    const int row = tile * 16 + subwarp;
    const bool is_up = row >= n_ff;
    const int r = is_up ? row - n_ff : row;
    g4::load<GR>(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + (is_up ? L.up_off : 0), r, t, raw);
  };
  auto stage_entries = [&](int /*g*/, int e, int e1) {
    const int n = min(GRP_NC, e1 - e);
    __syncthreads();
    GulAct::stage_limbs<LIMBS>(s_x, xq, xq2, ent_tok + e, n);
    __syncthreads();
  };
  auto compute_tile = [&](int /*g*/, int e, int e1, int tile, const g4::Raw& raw) {
    const int row = tile * 16 + subwarp;
    const bool is_up = row >= n_ff;
    const int r = is_up ? row - n_ff : row;
    float* dst = is_up ? up : gate;
    const int n = min(GRP_NC, e1 - e);
    float s4[4];
    g4::row<GR, 4, LIMBS>(raw, s_x, t, s4, n);
    if (t < n) dst[static_cast<size_t>(e + t) * n_ff + r] = t == 0 ? s4[0] : t == 1 ? s4[1] : t == 2 ? s4[2] : s4[3];
  };
  const long long total = static_cast<long long>(ng) * nt;
  const int u0 = wsplit ? s_u[0] : static_cast<int>(total * blockIdx.x / gridDim.x);
  const int u1 = wsplit ? s_u[1] : static_cast<int>(total * (blockIdx.x + 1) / gridDim.x);
  if constexpr (MULTI_OPT) {
    if (pipe) {
      vx::kern::lut::run_pipelined_units<g4::Raw>(u0, u1, nt, grp_start, GRP_NC, load_tile, stage_entries, compute_tile);
      return;
    }
    for (int u = u0; u < u1; ++u) {
      const int g = u / nt, tile = u - g * nt;
      const int e0 = grp_start[g], e1 = grp_start[g + 1];
      g4::Raw raw;
      load_tile(g, tile, raw);
      const int step = (g == sg && se > e0) ? -GRP_NC : GRP_NC;
      for (int e = (step < 0 ? se : e0); step < 0 ? (e >= e0) : (e < e1); e += step) {
        if (g != sg || e != se) {
          stage_entries(g, e, e1);
          sg = g;
          se = e;
        }
        compute_tile(g, e, e1, tile, raw);
      }
    }
  } else {
    for (int u = u0; u < u1; ++u) {
      const int g = u / nt, tile = u - g * nt;
      const int e1 = grp_start[g + 1];
      for (int e = grp_start[g]; e < e1; e += GRP_NC) {
        g4::Raw raw;
        load_tile(g, tile, raw);
        if (g != sg || e != se) {
          stage_entries(g, e, e1);
          sg = g;
          se = e;
        }
        compute_tile(g, e, e1, tile, raw);
      }
    }
  }
}

template <int GR, int LIMBS = 1>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__global__ void __launch_bounds__(256, 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
gulop_g4_imma16832_cta_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                              const block_q8_1* __restrict__ xq, const block_q8_1* __restrict__ xq2, Layout L,
                              float* __restrict__ gate, float* __restrict__ up, int weighted = 1) {
  const int n_ff = L.n_ff, nt = 2 * n_ff / 16;
  constexpr int ENT_STEP = (LIMBS == 1) ? 8 : 4;
  __shared__ __align__(16) GulAct8::Smem s_act;
  __shared__ __align__(16) uint32_t s_w[16 * kImmaSwSliceWords];
  __shared__ int s_u[2];
  const int ng = *n_groups;
  const bool wsplit = weighted && n_groups[1] > ng;
  if (wsplit) {
    if (threadIdx.x == 0) {
      long long W = 0;
      for (int g = 0; g < ng; ++g) W += static_cast<long long>(nt) * (2 + (grp_start[g + 1] - grp_start[g]));
      s_u[0] = gul_first_unit(grp_start, ng, nt, W * blockIdx.x / gridDim.x);
      s_u[1] = gul_first_unit(grp_start, ng, nt, W * (blockIdx.x + 1) / gridDim.x);
    }
    __syncthreads();
  }
  const int tid = int(threadIdx.x);
  const int subwarp = tid >> 4, t16 = tid & 15;
  const int w8 = tid >> 5, lane = tid & 31, g_mma = lane >> 2, t4 = lane & 3;
  int sg = -1, se = -1;
  const long long total = static_cast<long long>(ng) * nt;
  const int u0 = wsplit ? s_u[0] : static_cast<int>(total * blockIdx.x / gridDim.x);
  const int u1 = wsplit ? s_u[1] : static_cast<int>(total * (blockIdx.x + 1) / gridDim.x);
  for (int u = u0; u < u1; ++u) {
    const int g = u / nt, tile = u - g * nt;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int row = tile * 16 + subwarp;
    const bool is_up = row >= n_ff;
    const int r_row = is_up ? row - n_ff : row;
    g4::Raw raw_x;
    g4::load<GR>(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + (is_up ? L.up_off : 0), r_row, t16, raw_x);
    const int step = (g == sg && se > e0) ? -ENT_STEP : ENT_STEP;
    for (int e = (step < 0 ? se : e0); step < 0 ? (e >= e0) : (e < e1); e += step) {
      const int n = min(ENT_STEP, e1 - e);
      if (g != sg || e != se) {
        __syncthreads();
        GulAct8::stage<LIMBS>(s_act, xq, xq2, ent_tok + e, n);
        __syncthreads();
        sg = g;
        se = e;
      }
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        const int k_base = (j == 0) ? 0 : (j == 1) ? 32 : (j == 2) ? 64 : (j == 3) ? 16 : 48;
        const typename g4::Fmt4<GR>::W w = g4::dec<GR>(raw_x, t16, j);
        __syncthreads();
        uint32_t* sw_dst = imma_sw_row(s_w, t16, subwarp);
        reinterpret_cast<uint4*>(sw_dst)[0] =
            make_uint4((uint32_t) w.g[0], (uint32_t) w.g[1], (uint32_t) w.g[2], (uint32_t) w.g[3]);
        reinterpret_cast<uint4*>(sw_dst)[1] =
            make_uint4((uint32_t) w.g[4], (uint32_t) w.g[5], (uint32_t) w.g[6], (uint32_t) w.g[7]);
        sw_dst[8] = __float_as_uint(w.dw);
        if constexpr (GR == 32) {
          sw_dst[9] = (uint32_t) w.ls;
        } else {
          sw_dst[9] = (uint32_t) w.ls0;
          sw_dst[10] = (uint32_t) w.ls1;
        }
        __syncthreads();
#pragma unroll
        for (int hq = 0; hq < 2; ++hq) {
          const int q = w8 + 8 * hq;
          const int k = k_base + q;
          const uint32_t* sw_r0 = imma_sw_row(s_w, q, g_mma);
          const uint32_t* sw_r1 = imma_sw_row(s_w, q, g_mma + 8);
          const int a[4] = {(int) sw_r0[t4], (int) sw_r1[t4], (int) sw_r0[t4 + 4], (int) sw_r1[t4 + 4]};
          const uint32_t* b_col = reinterpret_cast<const uint32_t*>(&s_act.q[g_mma * GulAct8::Q_STRIDE_U4]);
          const int b[2] = {(int) b_col[k * 4 + t4], (int) b_col[(GUL_XB + k) * 4 + t4]};
          const uint32_t ds0 = s_act.ds[k * GulAct8::NC8 + 2 * t4];
          const uint32_t ds1 = s_act.ds[k * GulAct8::NC8 + 2 * t4 + 1];
          const float dlo0 = __half2float(__ushort_as_half((unsigned short) (ds0 & 0xFFFFu)));
          const float dlo1 = __half2float(__ushort_as_half((unsigned short) (ds1 & 0xFFFFu)));
          const float dw0 = __uint_as_float(sw_r0[8]);
          const float dw1 = __uint_as_float(sw_r1[8]);
          int s00 = 0, s01 = 0, s10 = 0, s11 = 0;
          if constexpr (GR == 32) {
            int d[4];
            g3::imma_16832_s8(d, a, b);
            const int ls0 = (int) sw_r0[9], ls1 = (int) sw_r1[9];
            s00 = d[0] * ls0;
            s01 = d[1] * ls0;
            s10 = d[2] * ls1;
            s11 = d[3] * ls1;
          } else {
            int d_lo[4], d_hi[4];
            const int a_lo[4] = {a[0], a[1], 0, 0};
            const int a_hi[4] = {0, 0, a[2], a[3]};
            g3::imma_16832_s8(d_lo, a_lo, b);
            g3::imma_16832_s8(d_hi, a_hi, b);
            const int ls0_0 = (int) sw_r0[9], ls1_0 = (int) sw_r0[10];
            const int ls0_1 = (int) sw_r1[9], ls1_1 = (int) sw_r1[10];
            s00 = d_lo[0] * ls0_0 + d_hi[0] * ls1_0;
            s01 = d_lo[1] * ls0_0 + d_hi[1] * ls1_0;
            s10 = d_lo[2] * ls0_1 + d_hi[2] * ls1_1;
            s11 = d_lo[3] * ls0_1 + d_hi[3] * ls1_1;
          }
          acc[0] = __fmaf_rn(__fmul_rn(dw0, dlo0), __int2float_rn(s00), acc[0]);
          acc[1] = __fmaf_rn(__fmul_rn(dw0, dlo1), __int2float_rn(s01), acc[1]);
          acc[2] = __fmaf_rn(__fmul_rn(dw1, dlo0), __int2float_rn(s10), acc[2]);
          acc[3] = __fmaf_rn(__fmul_rn(dw1, dlo1), __int2float_rn(s11), acc[3]);
        }
      }
      __syncthreads();
      float* s_red = reinterpret_cast<float*>(s_w);
      const int rbase = w8 * 128 + lane * 4;
      s_red[rbase + 0] = acc[0];
      s_red[rbase + 1] = acc[1];
      s_red[rbase + 2] = acc[2];
      s_red[rbase + 3] = acc[3];
      __syncthreads();
      if (tid < 128) {
        const int lane_id = tid >> 2, sub = tid & 3;
        const int g_id = lane_id >> 2, t4_id = lane_id & 3;
        const int row_m = g_id + ((sub & 2) ? 8 : 0);
        const int col_c = 2 * t4_id + (sub & 1);
        if (col_c < n) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum = __fadd_rn(sum, s_red[w * 128 + tid]);
          if constexpr (LIMBS == 2) {
            float sum2 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum2 = __fadd_rn(sum2, s_red[w * 128 + (tid + 8)]);
            sum = __fadd_rn(sum, sum2);
          }
          sum = __fmul_rn(sum, 1.0f / 127.0f);
          const int full_row = tile * 16 + row_m;
          const bool out_up = full_row >= n_ff;
          const int out_r = out_up ? full_row - n_ff : full_row;
          (out_up ? up : gate)[static_cast<size_t>(e + col_c) * n_ff + out_r] = sum;
        }
      }
    }
  }
}

}  // namespace vx::kern::hc3
