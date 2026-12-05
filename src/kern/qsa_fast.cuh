#pragma once
// QSA indexer scores with a capped one-wave grid (VoltaXceed,
// MIT (VoltaXceed)). Same bits as ops.cuh qsa_scores_kernel: each (row, block) cell is computed exactly as there
// (lane dot of 4 dims, group_sum<32>, relu per head in head order, / sqrt(ix_dim)). What changes is the grid: the old
// launch gives max_blocks / 8 CTAs per row whatever the context, so a large max context pays for empty CTAs.
// Here a row gets min(max_blocks / 8, cap) CTAs and warp w of CTA c scores
// blocks c * 8 + w + k * (8 * gridDim.x), U at a time (block-table entries, then the U keys, before any arithmetic),
// with the row's indexer queries in registers. The caller keeps the old kernel when the old grid is within the cap.
#include "kern/ops.cuh"

namespace vx::kern {

// CTAs per row: 256 for buckets up to 2 rows, 128 for 4 or more rows (bit-identical to qsa_scores_kernel across all
// pool sizes, contexts, and row buckets).
inline int qsa_score_cap(int R) { return R <= 2 ? 256 : 128; }

template <int U>
__global__ void __launch_bounds__(256) qsa_scores_fast_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                              Pools p, int ql, const float* iq, Dims d, float* scores) {
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const Row row = rows[r];
  const int n_blocks = (row.pos + 1) / d.ix_ratio;
  const int stride = gridDim.x * 8;
  int b0 = blockIdx.x * 8 + w;
  if (b0 >= n_blocks) return;
  const RequestSlot rs = slots[row.req];
  const int per_page = d.page / d.ix_ratio;
  float4 q[4];  // ix_heads == 4 (the caller checks)
#pragma unroll
  for (int h = 0; h < 4; ++h) q[h] = *reinterpret_cast<const float4*>(iq + (static_cast<int64_t>(r) * 4 + h) * d.ix_dim + 4 * lane);
  const float inv = sqrtf(static_cast<float>(d.ix_dim));
  for (; b0 < n_blocks; b0 += stride * U) {
    int pg[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int b = b0 + u * stride;
      pg[u] = b < n_blocks ? page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]) : 0;
    }
    float4 k4[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int b = b0 + u * stride;
      if (b < n_blocks)
        k4[u] = *reinterpret_cast<const float4*>(p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + pg[u]) * per_page + b % per_page) *
                                                                d.ix_dim + 4 * lane);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int b = b0 + u * stride;
      if (b >= n_blocks) break;
      float s = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float t = q[h].x * k4[u].x;
        t = fmaf(q[h].y, k4[u].y, t);
        t = fmaf(q[h].z, k4[u].z, t);
        t = fmaf(q[h].w, k4[u].w, t);
        t = group_sum<32>(t);
        s += fmaxf(0.f, t);
      }
      if (lane == 0) scores[static_cast<int64_t>(r) * d.max_blocks + b] = s / inv;
    }
  }
}

}  // namespace vx::kern
