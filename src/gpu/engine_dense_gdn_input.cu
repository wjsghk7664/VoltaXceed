// Separate No-RDC CUDA translation unit for fused GDN input GEMV.
#include "gpu/engine_tu_tables.cuh"
#include "kern/dense_gdn_input.cuh"

namespace vx::gpu {
void dense_gdn_input_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu

// Fused GDN input GEMV candidate: qkv + z + alpha/beta in one launch.
// Candidate only. Preserve each original matrix's GEMV2 FMA/KS/epilogue order.
// Source: dense_gemv.cuh wide kernel (MIT (VoltaXceed); ggml and Strata 8183c6b6 MIT provenance in dense_gemv.cuh).
// No shared API, workspace or format policy. A CTA takes one original matrix grid,
// so its format branch is uniform for every warp and every block barrier.
#include "kern/dense_gemv.cuh"

namespace vx::kern::dense {
namespace gdn_input {
template<int F, int T, int RW, int KS>
__device__ __forceinline__ void wide_piece(const GemvArgs a, int virtual_block, int virtual_grid) {
  const EpStore ep{};
  using D = Dec<F>;
  constexpr int RG = 8 / KS;
  __shared__ float part[KS > 1 ? RG * KS * RW * T : 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int ks = warp % KS, rg = warp / KS;
  const int n = active_rows(a.hdr, a.rows, T);
  const typename D::Lane L = D::lane_init(lane);
  const float* xr[T];
#pragma unroll
  for (int t = 0; t < T; ++t) xr[t] = a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx;
  const int nblk = (a.total_rows + RG * RW - 1) / (RG * RW);
  const int nsteps = a.ncols / D::SC;
  // row groups are taken grid-stride (a launch may have fewer blocks than row groups); which block computes a row
  // does not change the row's summation order
  for (int bg = virtual_block; bg < nblk; bg += virtual_grid) {
    const int o0 = (bg * RG + rg) * RW;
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
    if constexpr (F == T_Q8S) {
      for (int st = ks; st < nsteps; st += KS) {
        typename D::Raw raw[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) D::load(wrow[i] + st * D::STEP_BYTES, L, raw[i]);
        const int col = st * D::SC + L.col[0];
        float4 x0[T], x1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
          x0[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + col));
          x1[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + col + 4));
        }
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          typename D::Sc sc;
          D::scales(raw[i], L, sc);
          const uint32_t v0 = raw[i].q.x ^ 0x80808080u;
          const uint32_t v1 = raw[i].q.y ^ 0x80808080u;
          const float w0 = u8f_minus<128>(v0, 0), w1 = u8f_minus<128>(v0, 1);
          const float w2 = u8f_minus<128>(v0, 2), w3 = u8f_minus<128>(v0, 3);
          const float w4 = u8f_minus<128>(v1, 0), w5 = u8f_minus<128>(v1, 1);
          const float w6 = u8f_minus<128>(v1, 2), w7 = u8f_minus<128>(v1, 3);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            float dot = 0.f;
            dot = fmaf(w0, x0[t].x, dot);
            dot = fmaf(w1, x0[t].y, dot);
            dot = fmaf(w2, x0[t].z, dot);
            dot = fmaf(w3, x0[t].w, dot);
            dot = fmaf(w4, x1[t].x, dot);
            dot = fmaf(w5, x1[t].y, dot);
            dot = fmaf(w6, x1[t].z, dot);
            dot = fmaf(w7, x1[t].w, dot);
            acc[i][t] = fmaf(sc.d, dot, acc[i][t]);
          }
        }
      }
    } else {
    for (int st = ks; st < nsteps; st += KS) {
      typename D::Raw raw[RW];
#pragma unroll
      for (int i = 0; i < RW; ++i) D::load(wrow[i] + st * D::STEP_BYTES, L, raw[i]);
      typename D::Sc sc[RW];
#pragma unroll
      for (int i = 0; i < RW; ++i) D::scales(raw[i], L, sc[i]);
#pragma unroll
      for (int g = 0; g < D::G; ++g) {
        float4 xv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) xv[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[g]));
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          float w[4];
          D::dec4(raw[i], sc[i], L, g, w);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            float v = acc[i][t];
            v = fmaf(w[0], xv[t].x, v);
            v = fmaf(w[1], xv[t].y, v);
            v = fmaf(w[2], xv[t].z, v);
            v = fmaf(w[3], xv[t].w, v);
            acc[i][t] = v;
          }
        }
      }
    }
    }
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = group_sum<32>(acc[i][t]);
    if constexpr (KS == 1) {
      // lane i * T + t stores (row i, window row t): the butterfly left every sum in every lane, and the output stages
      // (inject / combine) then run on RW x T lanes in parallel
      if (lane < RW * T) {
        const int i = lane / T, t = lane % T;
        float v = 0.f;
#pragma unroll
        for (int ii = 0; ii < RW; ++ii)
#pragma unroll
          for (int tt = 0; tt < T; ++tt)
            if (ii * T + tt == lane) v = acc[ii][tt];
        if (o0 + i < a.total_rows && t < n) {
          int s, lo;
          seg_of(a, o0 + i, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
    } else {
      if (lane == 0)
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
          for (int t = 0; t < T; ++t) part[((rg * KS + ks) * RW + i) * T + t] = acc[i][t];
      __syncthreads();
      if (ks == 0 && lane < RW * T) {
        const int i = lane / T, t = lane % T;
        const int o = o0 + i;
        if (o < a.total_rows && t < n) {
          float v = part[((rg * KS + 0) * RW + i) * T + t];
          for (int k = 1; k < KS; ++k) v += part[((rg * KS + k) * RW + i) * T + t];
          int s, lo;
          seg_of(a, o, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
      __syncthreads();  // part[] is reused by the next row group
    }
  }
}

template<int FQ, int FZ, int FAB, int T, int ABRW>
__global__ void __launch_bounds__(256) kernel(GemvArgs q, GemvArgs z, GemvArgs ab,
                                             int bq, int bz, int ba) {
  const int block = blockIdx.x;
  if (block < bq) wide_piece<FQ, T, 2, 1>(q, block, bq);
  else if (block < bq + bz) wide_piece<FZ, T, 2, 1>(z, block - bq, bz);
  else wide_piece<FAB, T, ABRW, 8>(ab, block - bq - bz, ba);
}

template<int FQ, int FZ, int FAB, int T, int ABRW>
inline bool launch(const GemvArgs& q, const GemvArgs& z, const GemvArgs& ab, int rows,
                   cudaStream_t stream) {
  const Shape sq = gemv2_shape<FQ>(q.ncols, q.total_rows, rows);
  const Shape sz = gemv2_shape<FZ>(z.ncols, z.total_rows, rows);
  const Shape sa = gemv2_shape<FAB>(ab.ncols, ab.total_rows, rows);
  if (!sq.wide || sq.rw != 2 || sq.ks != 1 || !sz.wide || sz.rw != 2 || sz.ks != 1 ||
      !sa.wide || sa.rw != ABRW || sa.ks != 8) return false;
  kernel<FQ, FZ, FAB, T, ABRW><<<sq.blocks + sz.blocks + sa.blocks, 256, 0, stream>>>(
      q, z, ab, sq.blocks, sz.blocks, sa.blocks);
  return true;
}

template<int FQ, int FZ, int FAB>
inline bool bucket(const GemvArgs& q, const GemvArgs& z, const GemvArgs& ab, int rows, cudaStream_t s) {
  switch (rows) {
    case 1: return launch<FQ, FZ, FAB, 1, 1>(q, z, ab, rows, s);
    case 2: return launch<FQ, FZ, FAB, 2, 1>(q, z, ab, rows, s);
    // Original launch_gemv2 maps rows=3 to T=8 but retains shape(rows=3), including ABRW=1.
    case 3: return launch<FQ, FZ, FAB, 8, 1>(q, z, ab, rows, s);
    case 4: return launch<FQ, FZ, FAB, 4, 2>(q, z, ab, rows, s);
    default: return launch<FQ, FZ, FAB, 8, 2>(q, z, ab, rows, s);
  }
}
}  // namespace gdn_input

// Return false without launching when the original shape/format family is outside this candidate.
bool try_launch_gdn_inputs(int tq, int tz, int tab, const GemvArgs& q, const GemvArgs& z,
                                  const GemvArgs& ab, int rows, cudaStream_t stream) {
  if (rows < 1 || rows > 8 || (tab != T_BF16 && tab != T_Q8_0 && tab != T_Q8S && tab != T_F32) ||
      q.nseg != 1 || z.nseg != 1 || ab.nseg != 2 ||
      q.ncols != z.ncols || q.ncols != ab.ncols || q.x != z.x || q.x != ab.x ||
      q.hdr != z.hdr || q.hdr != ab.hdr || q.rows != z.rows || q.rows != ab.rows ||
      q.ldx != z.ldx || q.ldx != ab.ldx) return false;
  for (int i = 0; i < ab.nseg; ++i) if (ab.seg[i].epi != EPI_NONE) return false;
  if (q.seg[0].epi != EPI_NONE || z.seg[0].epi != EPI_NONE) return false;
  if (tab == T_Q8_0) {
    if (tq == T_Q8_0 && tz == T_Q8_0) return gdn_input::bucket<T_Q8_0, T_Q8_0, T_Q8_0>(q, z, ab, rows, stream);
    if (tq == T_Q8S && tz == T_Q8S) return gdn_input::bucket<T_Q8S, T_Q8S, T_Q8_0>(q, z, ab, rows, stream);
    return false;
  }
  if (tab == T_Q8S) {
    if (tq == T_Q8S && tz == T_Q8S) return gdn_input::bucket<T_Q8S, T_Q8S, T_Q8S>(q, z, ab, rows, stream);
    if (tq == T_Q8_0 && tz == T_Q8_0) return gdn_input::bucket<T_Q8_0, T_Q8_0, T_Q8S>(q, z, ab, rows, stream);
    return false;
  }
  if (tab == T_F32) {
    if (tq == T_Q8S && tz == T_Q8S) return gdn_input::bucket<T_Q8S, T_Q8S, T_F32>(q, z, ab, rows, stream);
    if (tq == T_Q8_0 && tz == T_Q8_0) return gdn_input::bucket<T_Q8_0, T_Q8_0, T_F32>(q, z, ab, rows, stream);
    if (tq == T_Q6_K && tz == T_Q6_K) return gdn_input::bucket<T_Q6_K, T_Q6_K, T_F32>(q, z, ab, rows, stream);
    if (tq == T_Q5_K && tz == T_Q5_K) return gdn_input::bucket<T_Q5_K, T_Q5_K, T_F32>(q, z, ab, rows, stream);
    if (tq == T_Q4_K && tz == T_Q4_K) return gdn_input::bucket<T_Q4_K, T_Q4_K, T_F32>(q, z, ab, rows, stream);
    return false;
  }
#define GDN_PAIR(Q, Z) if (tq == Q && tz == Z) return gdn_input::bucket<Q, Z, T_BF16>(q, z, ab, rows, stream);
  // Existing IQ3S / Q8 / K-quant qkv/z format pairs; other model paths keep their original calls.
  GDN_PAIR(T_Q6_K, T_Q4_K)
  GDN_PAIR(T_Q5_K, T_Q6_K)
  GDN_PAIR(T_Q6_K, T_IQ4_XS)
  GDN_PAIR(T_Q6_K, T_Q6_K)
  GDN_PAIR(T_Q5_K, T_IQ4_XS)
  GDN_PAIR(T_Q4_K, T_Q4_K)
  GDN_PAIR(T_Q6_K, T_Q5_K)
  GDN_PAIR(T_IQ4_XS, T_Q6_K)
  GDN_PAIR(T_Q5_K, T_Q5_K)
  GDN_PAIR(T_Q5_K, T_Q4_K)
  GDN_PAIR(T_Q6_K, T_IQ3_S)
  GDN_PAIR(T_Q5_K, T_IQ3_S)
  GDN_PAIR(T_Q4_K, T_IQ3_S)
  GDN_PAIR(T_IQ4_XS, T_IQ3_S)
  GDN_PAIR(T_IQ3_S, T_IQ3_S)
  GDN_PAIR(T_Q8_0, T_Q8_0)
  GDN_PAIR(T_Q8S, T_Q8S)
#undef GDN_PAIR
  return false;
}
}  // namespace vx::kern::dense
