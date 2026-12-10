#pragma once
// src/spec/topk_sliced.cuh
// Multi-CTA 2-Stage Vectorized Sliced Top-K Sampler for Mode::Default (non-reproducible, sm_70+).
//
// Replaces single-CTA `ds_build` (1 SM reading V=248,320 floats = 550-1,400 us) with:
//   - Stage 1: kSlices (32) CTAs per job, 256 threads/CTA, 128-bit float4 coalesced loads across V/32 (~31 KB/CTA,
//     L1-resident), 2048-bin radix histogram on fkey(fmul(z, inv_t)), L1-cached compaction + SMEM bitonic sort
//     emitting each slice's exact top-K (K <= 64) 64-bit keys.
//   - Stage 2: 1 CTA per job, 256 threads, merges 32*K <= 2048 keys in SMEM (~3 us), applies exact top_p / min_p /
//     q_min_p matching ds::build() bit-for-bit, and populates RowDist + list_ids + list_e.
//   - Automatic zero-risk fallback to exact ds::build() for masked/penalized/greedy/top_k>64/non-finite/flat rows.
//   - Uses per-engine pre-allocated device scratch (zero lazy cudaMalloc, CUDA-graph safe).
//   - Runtime toggle: VX_SLICED_TOPK (default 1 on sm_70+ in Mode::Default; never used in Mode::Reproducible/Exact).

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "spec/dsampler_dev.cuh"

namespace vx::spec::ds {

inline constexpr int kSlicedTopKSlices = 32;
inline constexpr int kSlicedTopKMaxK = 64;
inline constexpr int kSlicedStage1MaxCand = 256;

inline bool sliced_topk_env_on() {
  static const bool on = [] {
    const char* s = std::getenv("VX_SLICED_TOPK");
    return (!s || !*s) ? true : (std::atoi(s) != 0);
  }();
  return on;
}

__device__ __forceinline__ bool sliced_job_eligible(const BuildJob& j, const Params& p, int cap) {
  if (j.mask >= 0 || j.pen_n > 0) return false;
  if (!(p.temperature > 0.f) || p.top_k <= 0 || p.top_k > kSlicedTopKMaxK) return false;
  if (p.top_k > cap) return false;
  if (p.min_p > 1.f || (j.drafter != 0 && p.q_min_p > 1.f)) return false;
  return true;
}

// Stage 1: grid = (kSlicedTopKSlices, n_jobs), block = 256.
// Scans [v_lo, v_hi) with float4 vectorized loads (L1-resident ~31 KB), builds exact 2048-bin histogram on
// fkey(fmul(z, inv_t)), compacts <= 256 slice candidates, bitonic-sorts descending, and writes top-K keys.
__global__ void __launch_bounds__(256) ds_topk_sliced_stage1_kernel(
    const BuildJob* __restrict__ jobs, const Params* __restrict__ params,
    const float* __restrict__ rows, int V, int cap,
    uint64_t* __restrict__ part_keys, uint32_t* __restrict__ part_fallback) {
  const int slice = static_cast<int>(blockIdx.x);
  const int jidx = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const BuildJob j = jobs[jidx];
  const Params p = params[j.param];
  const int eff_cap = min(p.cap, cap);
  if (!sliced_job_eligible(j, p, eff_cap)) {
    if (slice == 0 && tid == 0) part_fallback[jidx] = 1u;
    return;
  }

  const int K = p.top_k;
  const float inv_t = fdiv(1.f, p.temperature);
  if (!finite(inv_t)) {
    if (slice == 0 && tid == 0) part_fallback[jidx] = 1u;
    return;
  }

  const int per = (V + kSlicedTopKSlices - 1) / kSlicedTopKSlices;
  const int v_lo = min(slice * per, V);
  const int v_hi = min(v_lo + per, V);
  const float* __restrict__ w = rows + static_cast<size_t>(j.row) * V;

  __shared__ uint32_t s_hist[kHist];
  __shared__ uint64_t s_keys[kSlicedStage1MaxCand];
  __shared__ uint32_t s_cnt;
  __shared__ uint32_t s_bad;
  __shared__ uint32_t s_kmin;
  __shared__ uint32_t s_ncand;

  for (int i = tid; i < kHist; i += 256) s_hist[i] = 0u;
  if (tid == 0) {
    s_cnt = 0u;
    s_bad = 0u;
    s_kmin = 0u;
    s_ncand = 0u;
  }
  __syncthreads();

  // Pass 1: 128-bit float4 vectorized load across [v_lo, v_hi), populating L1 cache + histogram.
  uint32_t local_bad = 0u;
  const int v_lo4 = (v_lo + 3) & ~3;
  const int v_hi4 = v_hi & ~3;
  const bool aligned16 = (v_hi4 > v_lo4) && ((reinterpret_cast<uintptr_t>(w + v_lo4) & 15u) == 0u);
  const int n_vec = aligned16 ? ((v_hi4 - v_lo4) >> 2) : 0;
  const float4* __restrict__ w4 = aligned16 ? reinterpret_cast<const float4*>(w + v_lo4) : nullptr;
  if (aligned16) {
    if (v_lo + tid < min(v_lo4, v_hi)) {
      const int t = v_lo + tid;
      const float z = w[t];
      if (finite(z)) {
        const float sc = fmul(z, inv_t);
        if (!finite(sc)) local_bad = 1u;
        else atomicAdd(&s_hist[fkey(sc) >> 21], 1u);
      }
    }
    for (int vi = tid; vi < n_vec; vi += 256) {
      const float4 v = __ldg(w4 + vi);
      const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (finite(vals[u])) {
          const float sc = fmul(vals[u], inv_t);
          if (!finite(sc)) local_bad = 1u;
          else atomicAdd(&s_hist[fkey(sc) >> 21], 1u);
        }
      }
    }
    if (v_hi4 + tid < v_hi) {
      const int t = v_hi4 + tid;
      const float z = w[t];
      if (finite(z)) {
        const float sc = fmul(z, inv_t);
        if (!finite(sc)) local_bad = 1u;
        else atomicAdd(&s_hist[fkey(sc) >> 21], 1u);
      }
    }
  } else {
    for (int t = v_lo + tid; t < v_hi; t += 256) {
      const float z = w[t];
      if (finite(z)) {
        const float sc = fmul(z, inv_t);
        if (!finite(sc)) local_bad = 1u;
        else atomicAdd(&s_hist[fkey(sc) >> 21], 1u);
      }
    }
  }
  if (local_bad) atomicOr(&s_bad, 1u);
  __syncthreads();

  if (s_bad) {
    if (tid == 0) atomicOr(&part_fallback[jidx], 1u);
    return;
  }

  // Find lowest histogram bucket lo so that sum_{b >= lo} hist[b] >= K.
  if (tid == 0) {
    uint32_t tot = 0u;
    uint32_t lo = 0u;
    bool found = false;
    for (int b = kHist - 1; b >= 0; --b) {
      const uint32_t c = s_hist[b];
      if (c) {
        tot += c;
        if (!found && tot >= static_cast<uint32_t>(K)) {
          found = true;
          lo = static_cast<uint32_t>(b);
          s_ncand = tot;
        }
      }
    }
    if (!found) {
      lo = 0u;
      s_ncand = tot;
    }
    s_kmin = (lo << 21);
    if (s_ncand > static_cast<uint32_t>(kSlicedStage1MaxCand)) {
      s_bad = 1u;
      atomicOr(&part_fallback[jidx], 1u);
    }
  }
  __syncthreads();
  if (s_bad) return;

  const uint32_t kmin = s_kmin;
  const uint32_t ncand = s_ncand;
  // Pass 2 (L1 cache hit): compact items with fkey(fmul(z, inv_t)) >= kmin into s_keys.
  if (ncand > 0u) {
    if (aligned16) {
      if (v_lo + tid < min(v_lo4, v_hi)) {
        const int t = v_lo + tid;
        const float z = w[t];
        if (finite(z)) {
          const uint32_t k = fkey(fmul(z, inv_t));
          if (k >= kmin) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < static_cast<uint32_t>(kSlicedStage1MaxCand)) s_keys[pos] = (static_cast<uint64_t>(k) << 32) | (0xffffffffu - static_cast<uint32_t>(t));
          }
        }
      }
      for (int vi = tid; vi < n_vec; vi += 256) {
        const float4 v = __ldg(w4 + vi);
        const float vals[4] = {v.x, v.y, v.z, v.w};
        const int base_t = v_lo4 + (vi << 2);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (finite(vals[u])) {
            const uint32_t k = fkey(fmul(vals[u], inv_t));
            if (k >= kmin) {
              const uint32_t pos = atomicAdd(&s_cnt, 1u);
              if (pos < static_cast<uint32_t>(kSlicedStage1MaxCand)) {
                s_keys[pos] = (static_cast<uint64_t>(k) << 32) | (0xffffffffu - static_cast<uint32_t>(base_t + u));
              }
            }
          }
        }
      }
      if (v_hi4 + tid < v_hi) {
        const int t = v_hi4 + tid;
        const float z = w[t];
        if (finite(z)) {
          const uint32_t k = fkey(fmul(z, inv_t));
          if (k >= kmin) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < static_cast<uint32_t>(kSlicedStage1MaxCand)) s_keys[pos] = (static_cast<uint64_t>(k) << 32) | (0xffffffffu - static_cast<uint32_t>(t));
          }
        }
      }
    } else {
      for (int t = v_lo + tid; t < v_hi; t += 256) {
        const float z = w[t];
        if (finite(z)) {
          const uint32_t k = fkey(fmul(z, inv_t));
          if (k >= kmin) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < static_cast<uint32_t>(kSlicedStage1MaxCand)) s_keys[pos] = (static_cast<uint64_t>(k) << 32) | (0xffffffffu - static_cast<uint32_t>(t));
          }
        }
      }
    }
  }
  __syncthreads();

  const int n_actual = min(static_cast<int>(s_cnt), kSlicedStage1MaxCand);
  int m = 1;
  while (m < n_actual) m <<= 1;
  for (int idx = n_actual + tid; idx < m; idx += 256) s_keys[idx] = 0ull;
  __syncthreads();

  // Bitonic sort descending (up to 256 elements in SMEM)
  for (int size = 2; size <= m; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int idx = tid; idx < (m >> 1); idx += 256) {
        const int lo_i = 2 * stride * (idx / stride) + (idx % stride);
        const int hi_i = lo_i + stride;
        const bool desc = (lo_i & size) == 0;
        const uint64_t a = s_keys[lo_i], b = s_keys[hi_i];
        if ((a < b) == desc) { s_keys[lo_i] = b; s_keys[hi_i] = a; }
      }
      __syncthreads();
    }
  }

  uint64_t* __restrict__ out_p = part_keys + (static_cast<size_t>(jidx) * kSlicedTopKSlices + slice) * kSlicedTopKMaxK;
  if (tid < K) {
    out_p[tid] = (tid < n_actual) ? s_keys[tid] : 0ull;
  }
}

// Stage 2: grid = n_jobs, block = 256.
// Merges 32*K <= 2048 keys in SMEM, applies exact top_p & min_p matching ds::build(), or falls back to exact ds::build().
__global__ void __launch_bounds__(256) ds_topk_sliced_stage2_kernel(
    const BuildJob* __restrict__ jobs, const Params* __restrict__ params,
    float* __restrict__ rows, int V, const uint32_t* __restrict__ masks,
    const int32_t* __restrict__ pen_tok, const int32_t* __restrict__ pen_cnt,
    RowDist* __restrict__ dists, int32_t* __restrict__ list_ids, double* __restrict__ list_e, int cap,
    const uint64_t* __restrict__ part_keys, const uint32_t* __restrict__ part_fallback) {
  const int jidx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const BuildJob j = jobs[jidx];
  Params p = params[j.param];
  p.cap = min(p.cap, cap);

  __shared__ DevExec<256>::Smem sm;
  if (part_fallback[jidx] != 0u || !sliced_job_eligible(j, p, p.cap)) {
    DevExec<256> x(sm);
    RowDist d;
    build(x, rows + static_cast<size_t>(j.row) * V, V,
          j.mask >= 0 ? masks + static_cast<size_t>(j.mask) * ((V + 31) / 32) : nullptr,
          pen_tok + j.pen_off, pen_cnt + j.pen_off, j.pen_n, p, j.drafter != 0,
          list_ids + static_cast<size_t>(j.out) * cap,
          list_e + static_cast<size_t>(j.out) * cap, d);
    if (tid == 0) dists[j.out] = d;
    return;
  }

  const int K = p.top_k;
  const int total_in = kSlicedTopKSlices * K;  // <= 2048 == kMaxList
  const uint64_t* __restrict__ in_p = part_keys + static_cast<size_t>(jidx) * kSlicedTopKSlices * kSlicedTopKMaxK;
  uint64_t* keys = sm.k;
  for (int idx = tid; idx < total_in; idx += 256) {
    const int s = idx / K;
    const int r = idx - s * K;
    keys[idx] = in_p[s * kSlicedTopKMaxK + r];
  }
  __syncthreads();

  DevExec<256> x(sm);
  x.sort_desc(total_in);
  x.sync();

  if (tid == 0) {
    int n_valid = 0;
    for (int i = 0; i < K; ++i) {
      if (keys[i] != 0ull) ++n_valid;
      else break;
    }
    RowDist d{};
    if (n_valid == 0) {
      dists[j.out] = d;
      sm.bi = 0;
    } else {
      const float inv_t = fdiv(1.f, p.temperature);
      const float mx = funkey(static_cast<uint32_t>(keys[0] >> 32));
      d.inv_t = inv_t;
      d.mx = mx;
      double e_rank[kSlicedTopKMaxK];
      int32_t id_rank[kSlicedTopKMaxK];
      double S1 = 0.0;
      for (int i = 0; i < n_valid; ++i) {
        const float sc = funkey(static_cast<uint32_t>(keys[i] >> 32));
        const float di = fsub(sc, mx);
        e_rank[i] = ex(di);
        id_rank[i] = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(keys[i]));
        S1 += e_rank[i];
      }
      int nl = n_valid;
      if (p.top_p < 1.f) {
        const double T = static_cast<double>(p.top_p) * S1;
        double cum = 0.0;
        for (int i = 0; i < n_valid; ++i) {
          cum += e_rank[i];
          if (cum >= T) { nl = i + 1; break; }
        }
      }
      double emin = static_cast<double>(p.min_p);
      if (j.drafter != 0 && static_cast<double>(p.q_min_p) > emin) emin = static_cast<double>(p.q_min_p);
      int kept = 0;
      int32_t k_ids[kSlicedTopKMaxK];
      double k_e[kSlicedTopKMaxK];
      for (int i = 0; i < nl; ++i) {
        if (e_rank[i] >= emin) {
          k_ids[kept] = id_rank[i];
          k_e[kept] = e_rank[i];
          ++kept;
        }
      }
      for (int i = 1; i < kept; ++i) {
        const int32_t ti = k_ids[i];
        const double ei = k_e[i];
        int q = i - 1;
        while (q >= 0 && k_ids[q] > ti) {
          k_ids[q + 1] = k_ids[q];
          k_e[q + 1] = k_e[q];
          --q;
        }
        k_ids[q + 1] = ti;
        k_e[q + 1] = ei;
      }
      int32_t* out_ids = list_ids + static_cast<size_t>(j.out) * cap;
      double* out_e = list_e + static_cast<size_t>(j.out) * cap;
      double S_final = 0.0;
      for (int i = 0; i < kept; ++i) {
        out_ids[i] = k_ids[i];
        out_e[i] = k_e[i];
        S_final += k_e[i];
      }
      d.mode = kList;
      d.n = kept;
      d.S = S_final;
      dists[j.out] = d;
      sm.bi = 1;
    }
  }
}

inline bool try_launch_sliced_ds_build(
    const BuildJob* d_jobs, const Params* d_params, float* d_rows, int V,
    const uint32_t* d_masks, const int32_t* d_pt, const int32_t* d_pc,
    RowDist* d_dists, int32_t* d_ids, double* d_e, int cap,
    int n_jobs, bool any_eligible,
    uint64_t* part_keys, uint32_t* part_fallback, int cap_jobs,
    cudaStream_t st) {
  if (!any_eligible || n_jobs <= 0 || n_jobs > cap_jobs || !part_keys || !part_fallback ||
      V < 16384 || !sliced_topk_env_on())
    return false;
  if (cudaMemsetAsync(part_fallback, 0, static_cast<size_t>(n_jobs) * sizeof(uint32_t), st) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  ds_topk_sliced_stage1_kernel<<<dim3(kSlicedTopKSlices, static_cast<unsigned>(n_jobs)), 256, 0, st>>>(
      d_jobs, d_params, d_rows, V, cap, part_keys, part_fallback);
  ds_topk_sliced_stage2_kernel<<<static_cast<unsigned>(n_jobs), 256, 0, st>>>(
      d_jobs, d_params, d_rows, V, d_masks, d_pt, d_pc, d_dists, d_ids, d_e, cap, part_keys, part_fallback);
  return true;
}

}  // namespace vx::spec::ds
