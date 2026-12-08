#pragma once
// Drafter top-k over the compact head logits from many CTAs (MIT (VoltaXceed)).
// tree_ops.cuh topk_softmax_kernel gives one 1,024-thread CTA per row and reads the scattered global-vocabulary row
// (248,320 floats, 65,536 of them finite) 2 + K times (~189 us per call on V100). These
// two kernels write the same out_tok / out_p bits from the compact row (65,536 floats):
//   A (grid kTopkFastA x R, 256 threads): per CTA, the max of z * inv_t and the CTA's top-k (value desc, global id asc)
//     over its compact slice. The max is exact in any order, and the row's top-k is inside the union of the CTAs'.
//   B (grid 32 x R, 32 threads): CTA w is warp w of topk_softmax_kernel. Thread t = 32 w + lane there sums
//     exp(z_i * inv_t - m) over i = t, t + 1024, ... ascending; ids outside the selection are -inf there and add
//     exactly +0, so the sum is the selected ids with i % 1024 == t in ascending order: idx[j * 1024 + t] lists their
//     compact indices (-1 past the end). group_sum<32> is block_sum's first stage; the last CTA of the row (counter)
//     runs its second stage over the 32 warp sums, merges the candidates with the same comparison and writes p.
// Same expressions as topk_softmax_kernel (z * inv_t - m, expf, / s), so the build's contraction choices match.
// Degenerate rows (no finite logit, k above the finite count) are where the two differ; the caller keeps the old
// kernel for k > kTopkFastKMax.
#include <algorithm>
#include <vector>

#include "exec/window.h"
#include "kern/kcommon.cuh"

namespace vx::spec::dev {

inline constexpr int kTopkFastA = 64;     // kernel A CTAs per row (n <= kTopkFastA * 256 * kTopkFastV)
inline constexpr int kTopkFastV = 8;      // compact values per thread of kernel A
inline constexpr int kTopkFastKMax = 16;  // largest k served

struct TopkFast {
  const int32_t* idx = nullptr;  // [J][1024] compact index or -1
  int J = 0;
  float* cmax = nullptr;     // [R][kTopkFastA]
  float* cval = nullptr;     // [R][kTopkFastA][k]
  int32_t* cid = nullptr;    // [R][kTopkFastA][k]
  float* wsum = nullptr;     // [R][32]
  uint32_t* cnt = nullptr;   // [R], zero between calls
};

// (v, i) comes before (bv, bi) in (value desc, id asc) order
__device__ __forceinline__ bool tf_better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

__global__ void __launch_bounds__(256) topk_fast_a_kernel(const exec::WindowHeader* hdr, const float* compact,
                                                          const int32_t* ids, int n, float inv_t, int k, TopkFast f) {
  __shared__ float fsh[8];
  __shared__ int ish[8];
  const int r = blockIdx.y, b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (r >= hdr->n_rows) return;
  const int per = (n + gridDim.x - 1) / gridDim.x;
  const int c0 = b * per, c1 = min(n, c0 + per);
  const float* z = compact + static_cast<int64_t>(r) * n;
  float v[kTopkFastV];
  int id[kTopkFastV];
#pragma unroll
  for (int u = 0; u < kTopkFastV; ++u) {
    const int c = c0 + tid + u * 256;
    const bool in = c < c1;
    const float zv = in ? z[c] : -INFINITY;
    const bool ok = in && isfinite(zv);
    v[u] = ok ? zv : -INFINITY;
    id[u] = ok ? ids[c] : 0x7fffffff;
  }
  float m = -INFINITY;
#pragma unroll
  for (int u = 0; u < kTopkFastV; ++u) {
    const float sc = v[u] * inv_t;
    if (isfinite(sc)) m = fmaxf(m, sc);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) fsh[w] = m;
  __syncthreads();
  if (tid == 0) {
    float mm = fsh[0];
    for (int i = 1; i < 8; ++i) mm = fmaxf(mm, fsh[i]);
    f.cmax[r * gridDim.x + b] = mm;
  }
  float prev_v = INFINITY;
  int prev_i = -1;
  for (int kk = 0; kk < k; ++kk) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int u = 0; u < kTopkFastV; ++u) {
      const bool after = v[u] < prev_v || (v[u] == prev_v && id[u] > prev_i);
      if (isfinite(v[u]) && after && tf_better(v[u], id[u], bv, bi)) bv = v[u], bi = id[u];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (tf_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    __syncthreads();
    if (lane == 0) fsh[w] = bv, ish[w] = bi;
    __syncthreads();
    bv = lane < 8 ? fsh[lane] : -INFINITY;
    bi = lane < 8 ? ish[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (tf_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    bv = __shfl_sync(0xffffffffu, bv, 0);  // lanes 8..31 reduced only padding: every thread takes lane 0's
    bi = __shfl_sync(0xffffffffu, bi, 0);
    if (tid == 0) {
      const int64_t at = (static_cast<int64_t>(r) * gridDim.x + b) * k + kk;
      f.cval[at] = bv;
      f.cid[at] = bi;
    }
    prev_v = bv;
    prev_i = bi;
  }
}

__global__ void __launch_bounds__(32) topk_fast_b_kernel(const exec::WindowHeader* hdr, const float* compact, int n, int na,
                                                         float inv_t, int k, TopkFast f, int32_t* out_tok, float* out_p) {
  __shared__ bool last;
  __shared__ float scv[kTopkFastA * kTopkFastKMax];
  __shared__ int sci[kTopkFastA * kTopkFastKMax];
  const int r = blockIdx.y, w = blockIdx.x, lane = threadIdx.x;
  if (r >= hdr->n_rows) return;
  float m = -INFINITY;
  for (int i = lane; i < na; i += 32) {
    const float cm = f.cmax[r * na + i];
    if (isfinite(cm)) m = fmaxf(m, cm);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const bool m_fin = isfinite(m);
  const float* z = compact + static_cast<int64_t>(r) * n;
  const int t = w * 32 + lane;
  float s = 0.f;
  constexpr int B = 16;
  for (int j0 = 0; j0 < f.J; j0 += B) {
    int c[B];
    float x[B];
#pragma unroll
    for (int u = 0; u < B; ++u) c[u] = j0 + u < f.J ? f.idx[(j0 + u) * 1024 + t] : -1;
#pragma unroll
    for (int u = 0; u < B; ++u) x[u] = c[u] >= 0 ? z[c[u]] : 0.f;
#pragma unroll
    for (int u = 0; u < B; ++u) {
      if (m_fin && c[u] >= 0) {
        const float sc = x[u] * inv_t;
        if (isfinite(sc)) s += expf(sc - m);
      }
    }
  }
  s = kern::group_sum<32>(s);  // block_sum, first stage (warp w)
  if (lane == 0) {
    f.wsum[r * 32 + w] = s;
    __threadfence();
    last = atomicAdd(&f.cnt[r], 1u) == 31u;
  }
  __syncwarp();
  if (!last) return;
  __threadfence();
  float tot = reinterpret_cast<volatile const float*>(f.wsum)[r * 32 + lane];
  tot = kern::group_sum<32>(tot);  // block_sum, second stage (32 warps)
  const int nc = na * k;  // <= kTopkFastA * kTopkFastKMax (the caller's na is kTopkFastA)
  const float* cv = f.cval + static_cast<int64_t>(r) * nc;
  const int32_t* ci = f.cid + static_cast<int64_t>(r) * nc;
  for (int i = lane; i < nc; i += 32) scv[i] = cv[i], sci[i] = ci[i];  // written by kernel A: plain loads are fine
  __syncwarp();
  float prev_v = INFINITY;
  int prev_i = -1;
  for (int kk = 0; kk < k; ++kk) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = lane; i < nc; i += 32) {
      const float v = scv[i];
      const int id = sci[i];
      const bool after = v < prev_v || (v == prev_v && id > prev_i);
      if (isfinite(v) && after && tf_better(v, id, bv, bi)) bv = v, bi = id;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (tf_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (lane == 0) {
      const bool valid = (bi >= 0 && bi < 0x7fffffff);
      const float bv_s = bv * inv_t;
      const float p_val = (valid && m_fin && isfinite(bv) && isfinite(bv_s) && isfinite(tot) && tot > 0.f)
                              ? (expf(bv_s - m) / tot)
                              : 0.f;
      const bool keep = valid && isfinite(p_val) && p_val > 0.f;
      out_tok[r * k + kk] = keep ? bi : -1;
      out_p[r * k + kk] = keep ? p_val : 0.f;
    }
    prev_v = bv;
    prev_i = bi;
  }
  if (lane == 0) f.cnt[r] = 0u;
}

// host: the [J][1024] table from the ascending global ids of the selection (J = 0, empty: ids not ascending)
inline std::vector<int32_t> topk_fast_table(const std::vector<int32_t>& ids, int& J) {
  J = 0;
  for (size_t c = 0; c < ids.size(); ++c)
    if (ids[c] < 0 || (c > 0 && ids[c] <= ids[c - 1])) return {};
  std::vector<int> cnt(1024, 0);
  for (const int32_t id : ids) ++cnt[id % 1024];
  J = 0;
  for (const int c : cnt) J = std::max(J, c);
  std::vector<int32_t> idx(static_cast<size_t>(J) * 1024, -1);
  std::fill(cnt.begin(), cnt.end(), 0);
  for (size_t c = 0; c < ids.size(); ++c) {
    const int t = ids[c] % 1024;
    idx[static_cast<size_t>(cnt[t]++) * 1024 + t] = static_cast<int32_t>(c);
  }
  return idx;
}

}  // namespace vx::spec::dev
