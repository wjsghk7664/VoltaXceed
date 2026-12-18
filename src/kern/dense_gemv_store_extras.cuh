#pragma once
#include "kern/dense_gemv_impl.cuh"

namespace vx::kern::dense {

// Fused shared-expert gate+up+SiLU*mul for Q8_0 / Q8S:
// R=1: KS=4, 2 rows/CTA -> 256 CTAs for fs=512 (full 80-SM saturation on V100 vs old 64 CTAs), exact FP32.
template <int F>
[[maybe_unused]] static __global__ void __launch_bounds__(256, 4) shared_gu_silu_q8_r1_kernel(
    const exec::WindowHeader* hdr, const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    int64_t row_bytes, int ncols, int fs, const float* __restrict__ x, float* __restrict__ hs) {
  if (hdr && hdr->n_rows <= 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int rg = warp >> 2;   // 0..1 (2 output rows per CTA)
  const int ks = warp & 3;    // 0..3 (4 warps split K)
  const int j = static_cast<int>(blockIdx.x) * 2 + rg;
  const bool valid = (j < fs);
  using D = Dec<F>;
  const typename D::Lane L = D::lane_init(lane);
  const int j_c = valid ? j : (fs - 1);
  const uint8_t* rg_p = wg + static_cast<int64_t>(j_c) * row_bytes;
  const uint8_t* ru_p = wu + static_cast<int64_t>(j_c) * row_bytes;
  const int nsteps = ncols / D::SC;
  float ag = 0.f, au = 0.f;
  if (valid) {
    for (int st = ks; st < nsteps; st += 4) {
      typename D::Raw raw_g, raw_u;
      D::load(rg_p + st * D::STEP_BYTES, L, raw_g);
      D::load(ru_p + st * D::STEP_BYTES, L, raw_u);
      typename D::Sc sc_g, sc_u;
      D::scales(raw_g, L, sc_g);
      D::scales(raw_u, L, sc_u);
      const float4 xv0 = __ldg(reinterpret_cast<const float4*>(x + st * D::SC + L.col[0]));
      const float4 xv1 = __ldg(reinterpret_cast<const float4*>(x + st * D::SC + L.col[1]));
      {
        const uint32_t v0 = raw_g.q.x ^ 0x80808080u, v1 = raw_g.q.y ^ 0x80808080u;
        float p = fmaf(u8f_minus<128>(v0, 0), xv0.x, 0.f);
        p = fmaf(u8f_minus<128>(v0, 1), xv0.y, p);
        p = fmaf(u8f_minus<128>(v0, 2), xv0.z, p);
        p = fmaf(u8f_minus<128>(v0, 3), xv0.w, p);
        p = fmaf(u8f_minus<128>(v1, 0), xv1.x, p);
        p = fmaf(u8f_minus<128>(v1, 1), xv1.y, p);
        p = fmaf(u8f_minus<128>(v1, 2), xv1.z, p);
        p = fmaf(u8f_minus<128>(v1, 3), xv1.w, p);
        ag = fmaf(p, sc_g.d, ag);
      }
      {
        const uint32_t v0 = raw_u.q.x ^ 0x80808080u, v1 = raw_u.q.y ^ 0x80808080u;
        float p = fmaf(u8f_minus<128>(v0, 0), xv0.x, 0.f);
        p = fmaf(u8f_minus<128>(v0, 1), xv0.y, p);
        p = fmaf(u8f_minus<128>(v0, 2), xv0.z, p);
        p = fmaf(u8f_minus<128>(v0, 3), xv0.w, p);
        p = fmaf(u8f_minus<128>(v1, 0), xv1.x, p);
        p = fmaf(u8f_minus<128>(v1, 1), xv1.y, p);
        p = fmaf(u8f_minus<128>(v1, 2), xv1.z, p);
        p = fmaf(u8f_minus<128>(v1, 3), xv1.w, p);
        au = fmaf(p, sc_u.d, au);
      }
    }
    ag = group_sum<32>(ag);
    au = group_sum<32>(au);
  }
  __shared__ float sm_g[2][4], sm_u[2][4];
  if (lane == 0) {
    sm_g[rg][ks] = ag;
    sm_u[rg][ks] = au;
  }
  __syncthreads();
  if (valid && ks == 0 && lane == 0) {
    const float g = (sm_g[rg][0] + sm_g[rg][1]) + (sm_g[rg][2] + sm_g[rg][3]);
    const float u = (sm_u[rg][0] + sm_u[rg][1]) + (sm_u[rg][2] + sm_u[rg][3]);
    hs[j] = (g / (1.f + __expf(-g))) * u;
  }
}

template <int F, int NR>
static __global__ void __launch_bounds__(256) shared_gu_silu_q8_rn_kernel(
    const exec::WindowHeader* __restrict__ hdr,
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, int64_t row_bytes,
    int ncols, int fs, const float* __restrict__ x, float* __restrict__ hs) {
  const int n_live = hdr ? hdr->n_rows : NR;
  if (n_live <= 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  if (j >= fs) return;
  using D = Dec<F>;
  const typename D::Lane L = D::lane_init(lane);
  const uint8_t* rg = wg + static_cast<int64_t>(j) * row_bytes;
  const uint8_t* ru = wu + static_cast<int64_t>(j) * row_bytes;
  const int nsteps = ncols / D::SC;
  float ag[NR], au[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) { ag[r] = 0.f; au[r] = 0.f; }
  for (int st = 0; st < nsteps; ++st) {
    typename D::Raw raw_g, raw_u;
    D::load(rg + st * D::STEP_BYTES, L, raw_g);
    D::load(ru + st * D::STEP_BYTES, L, raw_u);
    typename D::Sc sc_g, sc_u;
    D::scales(raw_g, L, sc_g);
    D::scales(raw_u, L, sc_u);
    const uint32_t gv0 = raw_g.q.x ^ 0x80808080u, gv1 = raw_g.q.y ^ 0x80808080u;
    const uint32_t uv0 = raw_u.q.x ^ 0x80808080u, uv1 = raw_u.q.y ^ 0x80808080u;
    const float g0 = u8f_minus<128>(gv0, 0), g1 = u8f_minus<128>(gv0, 1),
                g2 = u8f_minus<128>(gv0, 2), g3 = u8f_minus<128>(gv0, 3),
                g4 = u8f_minus<128>(gv1, 0), g5 = u8f_minus<128>(gv1, 1),
                g6 = u8f_minus<128>(gv1, 2), g7 = u8f_minus<128>(gv1, 3);
    const float u0 = u8f_minus<128>(uv0, 0), u1 = u8f_minus<128>(uv0, 1),
                u2 = u8f_minus<128>(uv0, 2), u3 = u8f_minus<128>(uv0, 3),
                u4 = u8f_minus<128>(uv1, 0), u5 = u8f_minus<128>(uv1, 1),
                u6 = u8f_minus<128>(uv1, 2), u7 = u8f_minus<128>(uv1, 3);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r < n_live) {
        const float* xr = x + static_cast<int64_t>(r) * ncols;
        const float4 xv0 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[0]));
        const float4 xv1 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[1]));
        float pg = fmaf(g0, xv0.x, 0.f);
        pg = fmaf(g1, xv0.y, pg); pg = fmaf(g2, xv0.z, pg); pg = fmaf(g3, xv0.w, pg);
        pg = fmaf(g4, xv1.x, pg); pg = fmaf(g5, xv1.y, pg); pg = fmaf(g6, xv1.z, pg); pg = fmaf(g7, xv1.w, pg);
        ag[r] = fmaf(pg, sc_g.d, ag[r]);
        float pu = fmaf(u0, xv0.x, 0.f);
        pu = fmaf(u1, xv0.y, pu); pu = fmaf(u2, xv0.z, pu); pu = fmaf(u3, xv0.w, pu);
        pu = fmaf(u4, xv1.x, pu); pu = fmaf(u5, xv1.y, pu); pu = fmaf(u6, xv1.z, pu); pu = fmaf(u7, xv1.w, pu);
        au[r] = fmaf(pu, sc_u.d, au[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r < n_live) {
      const float gsum = group_sum<32>(ag[r]);
      const float usum = group_sum<32>(au[r]);
      if (lane == 0) {
        hs[static_cast<int64_t>(r) * fs + j] = (gsum / (1.f + __expf(-gsum))) * usum;
      }
    }
  }
}

inline bool sh_gu_split8_on() {
  static const bool on = [] {
    const char* v = std::getenv("VX_VTQ_SH_SPLIT8");
    return (!v || !*v) ? true : (std::atoi(v) != 0);
  }();
  return on;
}

template <int F, int NR>
static __global__ void __launch_bounds__(256) shared_gu_silu_q8_split8_rn_kernel(
    const exec::WindowHeader* __restrict__ hdr,
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, int64_t row_bytes,
    int ncols, int fs, const float* __restrict__ x, float* __restrict__ hs) {
  const int n_live = hdr ? hdr->n_rows : NR;
  if (n_live <= 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ks = static_cast<int>(threadIdx.x) >> 5;  // 0..7 (8-warp Split-K, 1 step/warp for K=2048!)
  const int j = static_cast<int>(blockIdx.x);         // 1 output row per CTA -> 128 CTAs across 80 SMs in 1 wave!
  if (j >= fs) return;
  using D = Dec<F>;
  const typename D::Lane L = D::lane_init(lane);
  const uint8_t* rg = wg + static_cast<int64_t>(j) * row_bytes;
  const uint8_t* ru = wu + static_cast<int64_t>(j) * row_bytes;
  const int nsteps = ncols / D::SC;
  float ag[NR], au[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) { ag[r] = 0.f; au[r] = 0.f; }
  for (int st = ks; st < nsteps; st += 8) {
    typename D::Raw raw_g, raw_u;
    D::load(rg + st * D::STEP_BYTES, L, raw_g);
    D::load(ru + st * D::STEP_BYTES, L, raw_u);
    typename D::Sc sc_g, sc_u;
    D::scales(raw_g, L, sc_g);
    D::scales(raw_u, L, sc_u);
    const uint32_t gv0 = raw_g.q.x ^ 0x80808080u, gv1 = raw_g.q.y ^ 0x80808080u;
    const uint32_t uv0 = raw_u.q.x ^ 0x80808080u, uv1 = raw_u.q.y ^ 0x80808080u;
    const float g0 = u8f_minus<128>(gv0, 0), g1 = u8f_minus<128>(gv0, 1),
                g2 = u8f_minus<128>(gv0, 2), g3 = u8f_minus<128>(gv0, 3),
                g4 = u8f_minus<128>(gv1, 0), g5 = u8f_minus<128>(gv1, 1),
                g6 = u8f_minus<128>(gv1, 2), g7 = u8f_minus<128>(gv1, 3);
    const float u0 = u8f_minus<128>(uv0, 0), u1 = u8f_minus<128>(uv0, 1),
                u2 = u8f_minus<128>(uv0, 2), u3 = u8f_minus<128>(uv0, 3),
                u4 = u8f_minus<128>(uv1, 0), u5 = u8f_minus<128>(uv1, 1),
                u6 = u8f_minus<128>(uv1, 2), u7 = u8f_minus<128>(uv1, 3);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r < n_live) {
        const float* xr = x + static_cast<int64_t>(r) * ncols;
        const float4 xv0 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[0]));
        const float4 xv1 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[1]));
        float pg = fmaf(g0, xv0.x, 0.f);
        pg = fmaf(g1, xv0.y, pg); pg = fmaf(g2, xv0.z, pg); pg = fmaf(g3, xv0.w, pg);
        pg = fmaf(g4, xv1.x, pg); pg = fmaf(g5, xv1.y, pg); pg = fmaf(g6, xv1.z, pg); pg = fmaf(g7, xv1.w, pg);
        ag[r] = fmaf(pg, sc_g.d, ag[r]);
        float pu = fmaf(u0, xv0.x, 0.f);
        pu = fmaf(u1, xv0.y, pu); pu = fmaf(u2, xv0.z, pu); pu = fmaf(u3, xv0.w, pu);
        pu = fmaf(u4, xv1.x, pu); pu = fmaf(u5, xv1.y, pu); pu = fmaf(u6, xv1.z, pu); pu = fmaf(u7, xv1.w, pu);
        au[r] = fmaf(pu, sc_u.d, au[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r < n_live) {
      ag[r] = group_sum<32>(ag[r]);
      au[r] = group_sum<32>(au[r]);
    }
  }
  __shared__ float sm_g[8][NR], sm_u[8][NR];
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      sm_g[ks][r] = ag[r];
      sm_u[ks][r] = au[r];
    }
  }
  __syncthreads();
  const int r_out = static_cast<int>(threadIdx.x);
  if (r_out < NR && r_out < n_live) {
    const float g = ((sm_g[0][r_out] + sm_g[1][r_out]) + (sm_g[2][r_out] + sm_g[3][r_out])) +
                    ((sm_g[4][r_out] + sm_g[5][r_out]) + (sm_g[6][r_out] + sm_g[7][r_out]));
    const float u = ((sm_u[0][r_out] + sm_u[1][r_out]) + (sm_u[2][r_out] + sm_u[3][r_out])) +
                    ((sm_u[4][r_out] + sm_u[5][r_out]) + (sm_u[6][r_out] + sm_u[7][r_out]));
    hs[static_cast<int64_t>(r_out) * fs + j] = (g / (1.f + __expf(-g))) * u;
  }
}

template <int F>
inline bool launch_shared_gu_silu_q8_f(
    const exec::WindowHeader* hdr, const uint8_t* wg, const uint8_t* wu,
    int64_t rb, int ncols, int fs, int R, const float* x, float* hs, cudaStream_t st) {
  if (R == 1) {
    const unsigned grid_r1 = static_cast<unsigned>((fs + 1) / 2);
    shared_gu_silu_q8_r1_kernel<F><<<grid_r1, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
    return true;
  }
  if (sh_gu_split8_on() && R <= 16) {
    const unsigned grid_s8 = static_cast<unsigned>(fs);
    if (R == 2) {
      shared_gu_silu_q8_split8_rn_kernel<F, 2><<<grid_s8, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
    } else if (R <= 4) {
      shared_gu_silu_q8_split8_rn_kernel<F, 4><<<grid_s8, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
    } else if (R <= 8) {
      shared_gu_silu_q8_split8_rn_kernel<F, 8><<<grid_s8, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
    } else {
      shared_gu_silu_q8_split8_rn_kernel<F, 16><<<grid_s8, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
    }
    return true;
  }
  if (R > 8) return false;
  const unsigned grid = static_cast<unsigned>((fs + 7) / 8);
  if (R == 2) {
    shared_gu_silu_q8_rn_kernel<F, 2><<<grid, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
  } else if (R <= 4) {
    shared_gu_silu_q8_rn_kernel<F, 4><<<grid, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
  } else {
    shared_gu_silu_q8_rn_kernel<F, 8><<<grid, 256, 0, st>>>(hdr, wg, wu, rb, ncols, fs, x, hs);
  }
  return true;
}

bool try_launch_shared_gu_silu_q8_r1(
    const exec::WindowHeader* hdr, int t_g, int t_u, const uint8_t* wg, const uint8_t* wu,
    int64_t rb_g, int64_t rb_u, int ncols, int fs, int R, const float* x, float* hs, cudaStream_t st) {
  const int max_r = sh_gu_split8_on() ? 16 : 8;
  if (R < 1 || R > max_r || t_g != t_u || rb_g != rb_u || ncols <= 0 || (ncols % 256) != 0 || fs <= 0)
    return false;
  if (t_g == T_Q8S) return launch_shared_gu_silu_q8_f<T_Q8S>(hdr, wg, wu, rb_g, ncols, fs, R, x, hs, st);
  if (t_g == T_Q8_0) return launch_shared_gu_silu_q8_f<T_Q8_0>(hdr, wg, wu, rb_g, ncols, fs, R, x, hs, st);
  return false;
}


// Test hook: the decoded weights of rows [0, rows) through the wide decoders (every lane, step and group), scattered
// to their columns - unit tests compare these bits with src/quant/dequant.cpp.
template <int F>
__global__ void dec_wide_test_kernel(const uint8_t* w, int64_t row_bytes, int ncols, float* out) {
  using D = Dec<F>;
  const int r = blockIdx.x, lane = threadIdx.x;
  const typename D::Lane L = D::lane_init(lane);
  const uint8_t* row = w + static_cast<int64_t>(r) * row_bytes;
  for (int st = 0; st < ncols / D::SC; ++st) {
    typename D::Raw raw;
    D::load(row + static_cast<int64_t>(st) * D::STEP_BYTES, L, raw);
    typename D::Sc sc;
    D::scales(raw, L, sc);
#pragma unroll
    for (int g = 0; g < D::G; ++g) {
      float q[4];
      D::dec4(raw, sc, L, g, q);
      const int c = st * D::SC + L.col[g];
      for (int k = 0; k < 4; ++k) out[static_cast<int64_t>(r) * ncols + c + k] = q[k];
    }
  }
}
template <int F>
__global__ void dec_unit_test_kernel(const uint8_t* w, int64_t row_bytes, int ncols, float* out) {
  using U = Unit<F>;
  const int r = blockIdx.x;
  const uint8_t* row = w + static_cast<int64_t>(r) * row_bytes;
  for (int u = threadIdx.x; u < ncols / U::UC; u += blockDim.x) {
    float q[U::UC];
    U::dec(row, u, q);
    for (int k = 0; k < U::UC; ++k) out[static_cast<int64_t>(r) * ncols + U::UC * u + k] = q[k];
  }
}


void launch_dec_wide_test(int ftype, int nr, const uint8_t* dw, int64_t rb, int ncols, float* dout) {
  if (ftype == T_MXFP4) dec_wide_test_kernel<T_MXFP4><<<nr, 32>>>(dw, rb, ncols, dout);
  else if (ftype == T_NVFP4) dec_wide_test_kernel<T_NVFP4><<<nr, 32>>>(dw, rb, ncols, dout);
  else if (ftype == T_Q8S) dec_wide_test_kernel<T_Q8S><<<nr, 32>>>(dw, rb, ncols, dout);
  else dec_wide_test_kernel<T_NVFP3><<<nr, 32>>>(dw, rb, ncols, dout);
}

}  // namespace vx::kern::dense
