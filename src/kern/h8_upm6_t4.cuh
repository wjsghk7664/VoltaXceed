// Q8_0 centered-PRMT hc_up_mix T4 kernel: explicit default-OFF env and Default-mode-only registry admission after reference verification.
// Preserves exact accumulation, warp reduction, and mix semantics with WindowHeader row masking.
// Uses a centered PRMT byte decoder with modulo-2^32 float bias addition.
#pragma once
#include "kern/dense_ops.cuh"
namespace vx::kern::dense::h8m6 {
// Generic PTX PRMT sign-replication selectors; __byte_perm high selector semantics are not assumed.
template <int Byte>
__device__ __forceinline__ uint32_t signed_byte(uint32_t raw) {
  static_assert(Byte >= 0 && Byte < 4, "byte range");
  uint32_t sx;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(sx) : "r"(raw), "n"(0x8880u + 0x1111u * Byte));
  return sx;
}
template <int Byte>
__device__ __forceinline__ float centered_weight(uint32_t raw, float d, float neg_bias) {
  // Unsigned addition is defined modulo 2^32: [0x4b3fff80,0x4b40007f] is exactly B+q.
  const uint32_t bits = 0x4b400000u + signed_byte<Byte>(raw);
  return __fmaf_rn(__uint_as_float(bits), d, neg_bias);
}
template <int Byte>
__device__ __forceinline__ float original_weight(uint32_t raw, float d) {
  return __fmul_rn(static_cast<float>(static_cast<int8_t>((raw >> (8 * Byte)) & 0xffu)), d);
}

// Production dispatch is T4/WPB8, with WindowHeader and active-row masking.
template <int T, int WPB>
__global__ void __launch_bounds__(32 * WPB) upm6_kernel(const WindowHeader* hdr, int rows_fallback, const uint8_t* wup, int64_t row_bytes, int K, const float* tin,
                                                       int ldt, const float* hyper, const float* rr, const float* nw, int Hd, float* mixed, int row_off = 0) {
  constexpr int HC = 4, LPR = 8, MU = 2;
  extern __shared__ __align__(16) float hcd_sx[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR, sidx = lane / LPR;
  const int i = blockIdx.x * WPB + warp;
  const bool valid = i < Hd;
  const int n_total = active_rows(hdr, rows_fallback, row_off + T);
  const int n = n_total > row_off ? min(T, n_total - row_off) : 0;
  if (row_off > 0 && n == 0) return;
  tin += static_cast<int64_t>(row_off) * ldt;
  hyper += static_cast<int64_t>(row_off) * HC * Hd;
  rr += row_off * HC;
  mixed += static_cast<int64_t>(row_off) * Hd;
  const int nu = K / 32;
  const uint8_t* row = wup + (static_cast<int64_t>(sidx) * Hd + (valid ? i : Hd - 1)) * row_bytes;
  uint32_t W[MU][10];
#pragma unroll
  for (int m = 0; m < MU; ++m) {
    const int u = li + LPR * m;
    W[m][9] = 0u;
    if (u < nu) {
      const uint32_t* q = reinterpret_cast<const uint32_t*>(row + ((34 * u) & ~3));
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        // T8 defers these two m=1 words across first-block consumption to avoid register spills.
        if constexpr (T == 8) { if (m == 1 && k >= 7) continue; }
        W[m][k] = wld(q + k);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float* src = tin + static_cast<int64_t>(t < n ? t : 0) * ldt;
    for (int k = threadIdx.x; k < K; k += blockDim.x) hcd_sx[t * nu * kHcUpPad + (k >> 5) * kHcUpPad + (k & 31)] = __ldg(src + k);
  }
  __syncthreads();
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll
  for (int m = 0; m < MU; ++m) {
    const int u = li + LPR * m;
    if (u >= nu) break;
    if constexpr (T == 8) {
      if (m == 1) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(row + ((34 * u) & ~3));
        W[m][7] = wld(q + 7);
        W[m][8] = wld(q + 8);
      }
    }
    const uint32_t sh = static_cast<uint32_t>((34 * u) & 3) * 8;
    uint32_t B[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) B[k] = __funnelshift_r(W[m][k], W[m][k + 1], sh);
    const uint32_t dh = B[0] & 0xffffu;
    const float d = f16f(dh);  // original scale extraction, before any byte decode
    // Valid only for the same immutable GPU buffer whose actual Q8 bytes passed the host scale check.
    // The caller keeps the original whole kernel for absent/failed proof; no per-block guard in this hot path.
    const float neg_bias = __fmul_rn(-12582912.f, d);
#pragma unroll
    for (int c4 = 0; c4 < 8; ++c4) {
      float w[4];
      w[0] = centered_weight<2>(B[c4], d, neg_bias);
      w[1] = centered_weight<3>(B[c4], d, neg_bias);
      w[2] = centered_weight<0>(B[c4 + 1], d, neg_bias);
      w[3] = centered_weight<1>(B[c4 + 1], d, neg_bias);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const float4 xv = *reinterpret_cast<const float4*>(&hcd_sx[t * nu * kHcUpPad + kHcUpPad * u + 4 * c4]);
        float v = acc[t];
        v = fmaf(w[0], xv.x, v);
        v = fmaf(w[1], xv.y, v);
        v = fmaf(w[2], xv.z, v);
        v = fmaf(w[3], xv.w, v);
        acc[t] = v;
      }
    }
  }
  float mw[HC] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float v = group_sum<LPR>(acc[t]);
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float m = __shfl_sync(0xffffffffu, v, s * LPR);
      if (lane == t) mw[s] = m;
    }
  }
  if (lane < T && valid && lane < n) {
    const int t = lane;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float nrm = __fmul_rn(__fmul_rn(hyper[static_cast<int64_t>(t) * HC * Hd + s * Hd + i], rr[t * HC + s]), nw[s * Hd + i]);
      m += sigmoid_f(mw[s]) * nrm;
    }
    mixed[static_cast<int64_t>(t) * Hd + i] = m / static_cast<float>(HC);
  }
}


}  // namespace vx::kern::dense::h8m6
