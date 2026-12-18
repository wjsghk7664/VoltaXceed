#pragma once
#include "kern/vtq_common.cuh"

namespace vx::kern::vtq_k {

// ============================================================================================================
// 1. Batch-Invariant Dense GEMV Kernels (Canonical GGUF layout, Exact rotated FP32)
// ============================================================================================================

template <int VTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 2)
vtq_gemv2_f32_kernel(const GemvArgs a, const EP ep) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;

  __shared__ float sm_x[T][4][128];
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 2;  // 0..7 (we use 0..3 -> 16 active lanes decode 4 blocks x 4 slices!)
  const int q_sl = lane & 3;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[tok][bj])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int nbytes = rem * BB;
    const uint8_t* gsrc = wrow + static_cast<int64_t>(b0) * BB;
    for (int i = lane * 2; i < nbytes; i += 64) {
      *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(gsrc + i));
    }
    __syncwarp();

    float bsum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) bsum[t] = 0.0f;

    if (bi < rem) {
      const uint8_t* blk = sm_w[warp] + bi * BB;
      const float d = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
      uint32_t mw[8];
      quant::vtq::decode_slice_canonical<VTYPE>(blk + 2, q_sl, mw);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int col = (st < 2) ? (16 * q_sl + 8 * st) : (64 + 16 * q_sl + 8 * (st - 2));
        float flo[4], fhi[4];
        quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
        quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 x0 = *reinterpret_cast<const float4*>(&sm_x[t][bi][col]);
          const float4 x1 = *reinterpret_cast<const float4*>(&sm_x[t][bi][col + 4]);
          float p = bsum[t];
          p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
          p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
          bsum[t] = p;
        }
      }
#pragma unroll
      for (int t = 0; t < T; ++t) bsum[t] *= d;
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = bsum[t];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int VTYPE, class EP>
inline void launch_vtq_gemv2(const GemvArgs& a, int T, cudaStream_t st, const EP& ep) {
  if (a.total_rows <= 0) return;
  const unsigned blocks = static_cast<unsigned>((a.total_rows + 7) / 8);
  switch (T) {
    case 1: vtq_gemv2_f32_kernel<VTYPE, 1, EP><<<blocks, 256, 0, st>>>(a, ep); break;
    case 2: vtq_gemv2_f32_kernel<VTYPE, 2, EP><<<blocks, 256, 0, st>>>(a, ep); break;
    case 3: vtq_gemv2_f32_kernel<VTYPE, 3, EP><<<blocks, 256, 0, st>>>(a, ep); break;
    case 4: vtq_gemv2_f32_kernel<VTYPE, 4, EP><<<blocks, 256, 0, st>>>(a, ep); break;
    default: vtq_gemv2_f32_kernel<VTYPE, 8, EP><<<blocks, 256, 0, st>>>(a, ep); break;
  }
}


}  // namespace vx::kern::vtq_k
