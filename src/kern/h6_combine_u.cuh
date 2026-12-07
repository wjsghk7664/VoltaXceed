#pragma once
// Fused combine -> U/partials -> Q8 down (R=1..8).
// Fused hyper-connection combine and down-projection kernel.
// Admission is in spec/engine_track: explicit env, Default-only per-R/KV grade.
// T2 uses bank-conflict-free smem transpose combine_u_lane_t2 + static-warp down_u<2> (0-ULP bit-identical to 3084ca64291d).
// T1/T2/T3/T4 compile to <=64 regs (0 spill, 32 warps/SM); T8 uses single-base-pointer immediate offsets + streaming xv (80 regs, 0 spill, 24 warps/SM, 0-ULP bit-identical to original down_u<8>).
#include "kern/ops.cuh"
#include "kern/dense_ops.cuh"

namespace vx::kern::dense::h6u {
inline bool supported(bool enabled, const Dims& d) {
  return enabled && (d.H == 2560 || d.H == 2048) && d.HC == 4 && d.HCH == d.H * 4 && d.n_used > 0 && d.n_used <= kCombineU;
}

__global__ void __launch_bounds__(256)
combine_u(const WindowHeader* hdr, const float* dbuf, const float* wts, const float* sg,
          const float* shared, const float* inj, Dims d, float* hyper,
          const float* nw, float* u, float* sums, int capacity) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= hdr->n_rows) return;  // uniform CTA; launcher admits H=2560 with ten complete tiles only
  __shared__ float red[4][8];
  float y = 0.f;
  float wv[kCombineU], dv[kCombineU];
#pragma unroll
  for (int k = 0; k < kCombineU; ++k)
    if (k < d.n_used) wv[k] = wts[r * d.n_used + k], dv[k] = dbuf[(static_cast<int64_t>(r) * d.n_used + k) * d.H + i];
  const float sgr = sg[r], shv = shared[static_cast<int64_t>(r) * d.H + i];
  float hv[4], iv[4];
  float* hp = hyper + static_cast<int64_t>(r) * d.HCH + i;
#pragma unroll
  for (int s = 0; s < 4; ++s) hv[s] = hp[s * d.H], iv[s] = inj[r * d.HC + s];
#pragma unroll
  for (int k = 0; k < kCombineU; ++k) if (k < d.n_used) y += wv[k] * dv[k];
  y += sgr * shv;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float z = hv[s] + y * iv[s];  // original combine expression and rank order
    hp[s * d.H] = z;
    u[static_cast<int64_t>(r) * d.HCH + s * d.H + i] = __fmul_rn(z, nw[s * d.H + i]);
    const float q = group_sum<32>(__fmul_rn(z, z));
    if ((threadIdx.x & 31) == 0) red[s][threadIdx.x >> 5] = q;
  }
  __syncthreads();
  if (threadIdx.x < 4) {
    const int s = threadIdx.x;
    float q = red[s][0];
    for (int w = 1; w < 8; ++w) q += red[s][w];
    sums[(blockIdx.x * capacity + r) * 4 + s] = q;
  }
}

// T2 only: bank-conflict-free shared transpose sm_z[4][8][36] (stride 36 == 4 mod 32), 0 SHFL, 4 coalesced 128-B stores.
// 0-ULP bit-identical to original combine_u_lane_t2.
__global__ void __launch_bounds__(256)
combine_u_lane_t2(const WindowHeader* hdr, const float* dbuf, const float* wts, const float* sg,
                  const float* shared, const float* inj, Dims d, float* hyper,
                  const float* nw, float* u, float* sums, int capacity) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= hdr->n_rows) return;  // uniform CTA; launcher admits H=2560 with ten complete tiles only
  __shared__ float sm_z[4][8][36];
  float y = 0.f;
  float wv[kCombineU], dv[kCombineU];
#pragma unroll
  for (int k = 0; k < kCombineU; ++k)
    if (k < d.n_used) wv[k] = wts[r * d.n_used + k], dv[k] = dbuf[(static_cast<int64_t>(r) * d.n_used + k) * d.H + i];
  const float sgr = sg[r], shv = shared[static_cast<int64_t>(r) * d.H + i];
  float hv[4], iv[4];
  float* hp = hyper + static_cast<int64_t>(r) * d.HCH + i;
#pragma unroll
  for (int s = 0; s < 4; ++s) hv[s] = hp[s * d.H], iv[s] = inj[r * d.HC + s];
#pragma unroll
  for (int k = 0; k < kCombineU; ++k) if (k < d.n_used) y += wv[k] * dv[k];
  y += sgr * shv;

  const int j_idx = threadIdx.x & 7;
  const int rr_lane = threadIdx.x >> 3;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float z = hv[s] + y * iv[s];  // original combine expression and rank order
    hp[s * d.H] = z;
    u[static_cast<int64_t>(r) * d.HCH + s * d.H + i] = __fmul_rn(z, nw[s * d.H + i]);
    sm_z[s][j_idx][rr_lane] = z;
  }
  __syncthreads();
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (w < 4) {
    float v = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float zj = sm_z[w][j][lane];
      v = fmaf(zj, zj, v);  // exact original eight square-FMA order, not a reduction
    }
    sums[((blockIdx.x * capacity + r) * 4 + w) * 32 + lane] = v;
  }
}

template <class DD, int T, int RW, int H_DIM = 2560>
__device__ __forceinline__ void down_group(const GemvArgs& a, int o0, const float* u_base,
                                           const float (&rrs)[T][4], int n, float* part) {
  static_assert(H_DIM == 2560 || H_DIM == 2048, "h6u::down_group supports H=2560 or H=2048");
  constexpr int KS = 8, sps = H_DIM / 256, nsteps = 4 * sps, HCH_DIM = 4 * H_DIM;
  const int lane = threadIdx.x & 31, ks = threadIdx.x >> 5;
  const typename DD::Lane L = DD::lane_init(lane);
  const uint8_t* wrow[RW];
#pragma unroll
  for (int i = 0; i < RW; ++i) {
    int s, lo;
    seg_of(a, min(o0 + i, a.total_rows - 1), s, lo);
    wrow[i] = a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes;
  }
  float acc[RW][T];
#pragma unroll
  for (int i = 0; i < RW; ++i)
#pragma unroll
    for (int t = 0; t < T; ++t) acc[i][t] = 0.f;

  if constexpr (T <= 4) {
    for (int st = ks; st < nsteps; st += KS) {
      typename DD::Raw raw[RW];
#pragma unroll
      for (int i = 0; i < RW; ++i) DD::load(wrow[i] + st * DD::STEP_BYTES, L, raw[i]);
      typename DD::Sc sc[RW];
#pragma unroll
      for (int i = 0; i < RW; ++i) DD::scales(raw[i], L, sc[i]);
      float step[RW][T];
#pragma unroll
      for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) step[i][t] = 0.f;
#pragma unroll
      for (int g = 0; g < DD::G; ++g) {
        const float* u_col = u_base + st * DD::SC + L.col[g];
        float4 xv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) xv[t] = __ldg(reinterpret_cast<const float4*>(u_col + t * HCH_DIM));
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          float w[4];
          DD::dec4(raw[i], sc[i], L, g, w);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            float v = step[i][t];
            v = fmaf(w[0], xv[t].x, v); v = fmaf(w[1], xv[t].y, v);
            v = fmaf(w[2], xv[t].z, v); v = fmaf(w[3], xv[t].w, v);
            step[i][t] = v;
          }
        }
      }
      const int s_idx = st / sps;
#pragma unroll
      for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[i][t] = fmaf(rrs[t][s_idx], step[i][t], acc[i][t]);
    }
  } else {
    for (int st = ks; st < nsteps; st += KS) {
      float w[DD::G][RW][4];
#pragma unroll
      for (int i = 0; i < RW; ++i) {
        typename DD::Raw raw_i;
        DD::load(wrow[i] + st * DD::STEP_BYTES, L, raw_i);
        typename DD::Sc sc_i;
        DD::scales(raw_i, L, sc_i);
#pragma unroll
        for (int g = 0; g < DD::G; ++g) DD::dec4(raw_i, sc_i, L, g, w[g][i]);
      }
      const float* u_col0 = u_base + st * DD::SC + L.col[0];
      const float* u_col1 = u_base + st * DD::SC + L.col[1];
      const int s_idx = st / sps;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const float4 xv0 = __ldg(reinterpret_cast<const float4*>(u_col0 + t * HCH_DIM));
        const float4 xv1 = __ldg(reinterpret_cast<const float4*>(u_col1 + t * HCH_DIM));
        const float rr_val = rrs[t][s_idx];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          float v = 0.f;
          v = fmaf(w[0][i][0], xv0.x, v); v = fmaf(w[0][i][1], xv0.y, v);
          v = fmaf(w[0][i][2], xv0.z, v); v = fmaf(w[0][i][3], xv0.w, v);
          v = fmaf(w[1][i][0], xv1.x, v); v = fmaf(w[1][i][1], xv1.y, v);
          v = fmaf(w[1][i][2], xv1.z, v); v = fmaf(w[1][i][3], xv1.w, v);
          acc[i][t] = fmaf(rr_val, v, acc[i][t]);
        }
      }
    }
  }

#pragma unroll
  for (int i = 0; i < RW; ++i)
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float v = group_sum<32>(acc[i][t]);
      if (lane == 0) part[(ks * RW + i) * T + t] = v;
    }
  __syncthreads();
  if (ks == 0 && lane < RW * T) {
    const int i = lane / T, t = lane % T, o = o0 + i;
    if (o < a.total_rows && t < n) {
      float v = part[(0 * RW + i) * T + t];
      for (int q = 1; q < KS; ++q) v += part[(q * RW + i) * T + t];
      int s, lo; seg_of(a, o, s, lo);
      a.seg[s].y[static_cast<int64_t>(t) * a.seg[s].ldy + lo] = epilogue(a.seg[s].epi, v);
    }
  }
  __syncthreads();
}

template <int T, int RW = 2, bool LaneSums = (T == 2), int H_DIM = 2560>
__global__ void __launch_bounds__(256) down_u(const GemvArgs a, const float* u, const float* sums,
                                             int capacity, float eps, int H, float* rr_out) {
  static_assert(H_DIM == 2560 || H_DIM == 2048, "h6u::down_u supports H=2560 or H=2048");
  constexpr int KS = 8, HC = 4, N_TILES = H_DIM / 256;
  __shared__ float rrs[T][HC];
  __shared__ float part[KS * RW * T];
  const int n = active_rows(a.hdr, a.rows, T);
  if (n == 0) return;  // no stale U/S access or nonuniform barrier
  if constexpr (LaneSums) {
    // Fixed-warp A-1 reduction: each warp ks=0..4*T-1 owns one (t = ks >> 2, k = ks & 3),
    // reproducing the exact original hc_rr_block addition tree with 0 red smem and 1 barrier.
    const int lane = threadIdx.x & 31, ks = threadIdx.x >> 5;
    if (ks < T * HC) {
      const int t = ks >> 2, k = ks & 3;
      const int row = t < n ? t : 0;
      const int stride = capacity * HC * 32;
      const float* sp = sums + (row * HC + k) * 32 + lane;
      float u0 = __ldg(sp + 0 * stride);
      float u1 = __ldg(sp + 1 * stride);
      float u2 = __ldg(sp + 2 * stride);
      float u3 = __ldg(sp + 3 * stride);
      float u4 = __ldg(sp + 4 * stride);
      float u5 = __ldg(sp + 5 * stride);
      float u6 = __ldg(sp + 6 * stride);
      float u7 = __ldg(sp + 7 * stride);
      float s0, s1;
      if constexpr (N_TILES == 10) {
        float u8 = __ldg(sp + 8 * stride);
        float u9 = __ldg(sp + 9 * stride);
        s0 = group_sum<32>(u0 + u8);
        s1 = group_sum<32>(u1 + u9);
      } else {
        s0 = group_sum<32>(u0);
        s1 = group_sum<32>(u1);
      }
      float s2 = group_sum<32>(u2);
      float s3 = group_sum<32>(u3);
      float s4 = group_sum<32>(u4);
      float s5 = group_sum<32>(u5);
      float s6 = group_sum<32>(u6);
      float s7 = group_sum<32>(u7);
      if (lane == 0) {
        float v = (N_TILES == 8)
                ? (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7)
                : ((k == 0) ? (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7)
                 : (k == 1) ? (s6 + s7 + s0 + s1 + s2 + s3 + s4 + s5)
                 : (k == 2) ? (s4 + s5 + s6 + s7 + s0 + s1 + s2 + s3)
                            : (s2 + s3 + s4 + s5 + s6 + s7 + s0 + s1));
        const float rr = 1.f / sqrtf(v / static_cast<float>(H) + eps);
        rrs[t][k] = rr;
        if (blockIdx.x == 0 && t < n) rr_out[t * HC + k] = rr;
      }
    }
    __syncthreads();
  } else {
    if (threadIdx.x < T * HC) {
      const int t = threadIdx.x / HC, s = threadIdx.x % HC, row = t < n ? t : 0;
      float q = sums[row * HC + s];
#pragma unroll
      for (int p = 1; p < N_TILES; ++p) q += sums[(p * capacity + row) * HC + s];
      const float rr = 1.f / sqrtf(q / static_cast<float>(H) + eps);
      rrs[t][s] = rr;
      if (blockIdx.x == 0 && t < n) rr_out[t * HC + s] = rr;
    }
    __syncthreads();
  }
  for (int bg = blockIdx.x; bg < (a.total_rows + RW - 1) / RW; bg += gridDim.x) {
    const int o0 = bg * RW;
    if (o0 >= a.seg[0].rows) down_group<Dec<T_BF16>, T, RW, H_DIM>(a, o0, u, rrs, n, part);
    else down_group<Dec<T_Q8_0>, T, RW, H_DIM>(a, o0, u, rrs, n, part);
  }
}
}  // namespace vx::kern::dense::h6u
