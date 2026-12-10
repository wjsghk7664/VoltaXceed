#pragma once
// Batch-invariant GEMV over raw GGUF blocks with fp32 activations (S1, lossless: no activation quantization).
//   y[r][o] = epi( sum_i W[o][i] * x[r][i] )   for the window's active rows r < n_rows (at most kGemvRows per launch)
// One output row is owned by a group of LPR lanes; lane li takes the 32-element groups g = li, li + LPR, ... in
// ascending order, dequantizes each exactly (deq.cuh) and keeps one fp32 accumulator per window row; the LPR partial
// sums are then combined by a fixed butterfly. The lane partition depends only on (format, ncols), never on how many
// rows the window has, so a row's result is the same bits whatever else is in the window (batch invariant).
// Structure (warp-per-row split over block groups + xor-tree combine) follows the dmmv / mmvq kernels of llama.cpp
// (ggml-cuda, MIT (c) 2023-2026 The ggml authors) and Strata (commit 8183c6b6, MIT (c) 2026 Niko1221 and the
// Strata contributors); the inner product is fp32 here instead of dp4a on q8_1 activations.
#include "exec/window.h"
#include "kern/deq.cuh"

namespace vx::kern {

inline constexpr int kGemvRows = 8;  // window rows per launch (the S1 buckets are 1, 2, 4, 8)

enum : int { EPI_NONE = 0, EPI_SILU_DIV4 = 1, EPI_2SIGMOID_DIV4 = 2 };

__device__ __forceinline__ float epilogue(int epi, float v) {
  if (epi == EPI_SILU_DIV4) return silu_f(v / 4.f);
  if (epi == EPI_2SIGMOID_DIV4) return 2.f * sigmoid_f(v / 4.f);
  return v;
}

// Up to kMaxGemvSeg weight matrices of the same format and input width, read against the same input (their outputs are
// concatenated in grid order: segment 0's rows first).
inline constexpr int kMaxGemvSeg = 5;
struct GemvSeg {
  const uint8_t* w = nullptr;
  int64_t row_bytes = 0;
  int rows = 0;
  float* y = nullptr;
  int ldy = 0;
  int epi = EPI_NONE;
};
struct GemvArgs {
  GemvSeg seg[kMaxGemvSeg];
  int nseg = 1;
  int total_rows = 0;
  int ncols = 0;
  const float* x = nullptr;
  int ldx = 0;
  const exec::WindowHeader* hdr = nullptr;  // active rows = hdr->n_rows (capped at kGemvRows); nullptr = `rows`
  int rows = 1;
};

__device__ __forceinline__ int active_rows(const exec::WindowHeader* h, int fallback, int cap) {
  const int n = h ? h->n_rows : fallback;
  return n < cap ? n : cap;
}

template <int T, int LPR>
__global__ void __launch_bounds__(128) gemv_kernel(const GemvArgs a) {
  constexpr int RPW = 32 / LPR;     // output rows per warp
  constexpr int GPB = Fmt<T>::BE / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int li = lane % LPR;
  int o = (blockIdx.x * 4 + warp) * RPW + lane / LPR;
  const bool valid = o < a.total_rows;
  int s = 0;
  if (valid) {
    while (s + 1 < a.nseg && o >= a.seg[s].rows) o -= a.seg[s++].rows;
  }
  const int n = active_rows(a.hdr, a.rows, kGemvRows);
  float acc[kGemvRows];
#pragma unroll
  for (int r = 0; r < kGemvRows; ++r) acc[r] = 0.f;
  if (valid) {
    const uint8_t* wrow = a.seg[s].w + static_cast<int64_t>(o) * a.seg[s].row_bytes;
    const int G = a.ncols / 32;
    for (int g = li; g < G; g += LPR) {
      float wv[32];
      deq32<T>(wrow + static_cast<int64_t>(g / GPB) * Fmt<T>::BB, g % GPB, wv);
#pragma unroll
      for (int r = 0; r < kGemvRows; ++r) {
        if (r >= n) break;
        const float4* xp = reinterpret_cast<const float4*>(a.x + static_cast<int64_t>(r) * a.ldx + 32 * g);
        float t = acc[r];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float4 xv = __ldg(xp + k);
          t = fmaf(wv[4 * k], xv.x, t);
          t = fmaf(wv[4 * k + 1], xv.y, t);
          t = fmaf(wv[4 * k + 2], xv.z, t);
          t = fmaf(wv[4 * k + 3], xv.w, t);
        }
        acc[r] = t;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kGemvRows; ++r) {
    if (r >= n) break;
    const float v = group_sum<LPR>(acc[r]);
    if (valid && li == 0) a.seg[s].y[static_cast<int64_t>(r) * a.seg[s].ldy + o] = epilogue(a.seg[s].epi, v);
  }
}

}  // namespace vx::kern
