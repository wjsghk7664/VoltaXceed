#pragma once
// src/spec/topk_sliced.cuh
// Multi-CTA 2-Stage Vectorized Sliced Top-K / Pure-Temp / Top-P / Min-P Sampler for Mode::Default (sm_70+).
//
// Replaces single-CTA `ds_build` (1 SM reading V=248,320 floats = 550-1,400 us) with:
//   - Stage 1: kSlices (32) CTAs per job, 256 threads/CTA, 128-bit float4 coalesced loads across V/32 (~31 KB/CTA,
//     L1-resident):
//       * kSlicedPureTemp : 2-pass L1-cached (mx_s, nfin_s, sum_s) for top_k==0, top_p>=1, min_p<=0 -> exact kWide.
//       * kSlicedTopK     : 2048-bin histogram + L1 compaction + SMEM bitonic sort -> top-K (K <= 64) keys.
//       * kSlicedTopPMinP : fused histogram + (mx_s, nfin_s, sum_s) + top-64 keys -> exact kList when cutoff <= 64.
//   - Stage 2: 1 CTA per job, 256 threads, merges 32*K <= 2048 keys in SMEM (~3 us), applies exact top_p / min_p /
//     q_min_p matching ds::build() bit-for-bit, and populates RowDist + list_ids + list_e.
//   - Automatic zero-risk fallback to exact ds::build() for masked/penalized/greedy/top_k>64/non-finite/flat/wide rows.
//   - Uses per-engine pre-allocated device scratch (zero lazy cudaMalloc, CUDA-graph safe).
//   - Runtime toggle: VX_SLICED_TOPK (default 1 on sm_70+ in Mode::Default; never used in Mode::Reproducible/Exact).

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "spec/dsampler_dev.cuh"
#include "spec/topk_lse_policy.h"

namespace vx::spec::ds {

inline constexpr int kSlicedTopKSlices = 32;
inline constexpr int kSlicedTopKMaxK = 64;
// [0..63]: keys, [64]: (mx<<32)|nfin, [65]: double sum_s, [66]: fbits(dropped_max_sc)
inline constexpr int kSlicedTopKStride = kSlicedTopKMaxK + 3;
static_assert(kSlicedTopKStride == kTopK64ShardStrideU64, "sliced and TP shard strides must match");
inline constexpr int kSlicedStage1MaxCand = 256;

enum SlicedBuildMode : int {
  kSlicedNone = 0,
  kSlicedTopK = 1,      // top_k in [1..64]
  kSlicedPureTemp = 2,  // top_k == 0, top_p >= 1, eff_min_p <= 0 -> exact kWide via 32-slice L1 softmax
  kSlicedTopPMinP = 3,  // top_k == 0, (top_p < 1 || eff_min_p > 0) -> exact kList if cutoff <= 64, else fallback
};

inline bool sliced_topk_env_on() {
  static const bool on = [] {
    const char* s = std::getenv("VX_SLICED_TOPK");
    return (!s || !*s) ? true : (std::atoi(s) != 0);
  }();
  return on;
}

__device__ __forceinline__ int sliced_job_mode(const BuildJob& j, const Params& p, int eff_cap) {
  if (j.mask >= 0 || j.pen_n > 0) return kSlicedNone;
  if (!(p.temperature > 0.f)) return kSlicedNone;
  if (p.min_p > 1.f || (j.drafter != 0 && p.q_min_p > 1.f)) return kSlicedNone;
  if (p.top_k > 0) {
    if (p.top_k > kSlicedTopKMaxK || p.top_k > eff_cap) return kSlicedNone;
    return kSlicedTopK;
  }
  const float eff_emin = (j.drafter != 0 && p.q_min_p > p.min_p) ? p.q_min_p : p.min_p;
  // PureTemp (top_k == 0, top_p >= 1, min_p <= 0) falls back directly to exact 2-pass ds::build()
  // so global `mx` is determined first and `ex(fsub(sc, mx))` matches ds::build() bit-for-bit across all slices.
  if (p.top_p >= 1.f && !(eff_emin > 0.f)) return kSlicedNone;
  if (eff_cap >= kSlicedTopKMaxK) return kSlicedTopPMinP;
  return kSlicedNone;
}

// Stage 1: grid = (kSlicedTopKSlices, n_jobs), block = 256.
// Handles all 3 sliced modes with 128-bit float4 vectorized loads (L1-resident ~31 KB/CTA).
__global__ void __launch_bounds__(256) ds_topk_sliced_stage1_kernel(
    const BuildJob* __restrict__ jobs, const Params* __restrict__ params,
    const float* __restrict__ rows, int V, int cap,
    uint64_t* __restrict__ part_keys, uint32_t* __restrict__ part_fallback,
    int vocab_off = 0) {
  const int slice = static_cast<int>(blockIdx.x);
  const int jidx = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const BuildJob j = jobs[jidx];
  const Params p = params[j.param];
  const int eff_cap = min(p.cap, cap);
  const int mode = sliced_job_mode(j, p, eff_cap);
  if (mode == kSlicedNone) {
    if (slice == 0 && tid == 0) part_fallback[jidx] = 1u;
    return;
  }

  const float inv_t = fdiv(1.f, p.temperature);
  if (!finite(inv_t)) {
    if (slice == 0 && tid == 0) part_fallback[jidx] = 1u;
    return;
  }

  const int per = (V + kSlicedTopKSlices - 1) / kSlicedTopKSlices;
  const int v_lo = min(slice * per, V);
  const int v_hi = min(v_lo + per, V);
  const float* __restrict__ w = rows + static_cast<size_t>(j.row) * V;
  const int v_lo4 = (v_lo + 3) & ~3;
  const int v_hi4 = v_hi & ~3;
  const bool aligned16 = (v_hi4 > v_lo4) && ((reinterpret_cast<uintptr_t>(w + v_lo4) & 15u) == 0u);
  const int n_vec = aligned16 ? ((v_hi4 - v_lo4) >> 2) : 0;
  const float4* __restrict__ w4 = aligned16 ? reinterpret_cast<const float4*>(w + v_lo4) : nullptr;
  uint64_t* __restrict__ out_p = part_keys + (static_cast<size_t>(jidx) * kSlicedTopKSlices + slice) * kSlicedTopKStride;

  __shared__ uint32_t s_hist[kHist];
  __shared__ uint64_t s_keys[kSlicedStage1MaxCand];
  __shared__ float s_wmx[8];
  __shared__ uint32_t s_wnfin[8];
  __shared__ double s_wsum[8];
  __shared__ float s_wdrop[8];
  __shared__ float s_mx;
  __shared__ float s_drop_mx;
  __shared__ uint32_t s_nfin;
  __shared__ uint32_t s_cnt;
  __shared__ uint32_t s_bad;
  __shared__ uint32_t s_kmin;
  __shared__ uint32_t s_ncand;

  const bool need_hist = (mode == kSlicedTopK || mode == kSlicedTopPMinP);
  const bool need_stats = (mode == kSlicedPureTemp || mode == kSlicedTopPMinP);
  if (need_hist) {
    for (int i = tid; i < kHist; i += 256) s_hist[i] = 0u;
  }
  if (tid == 0) {
    s_cnt = 0u;
    s_bad = 0u;
    s_kmin = 0u;
    s_ncand = 0u;
    s_mx = neg_inf();
    s_drop_mx = neg_inf();
    s_nfin = 0u;
  }
  __syncthreads();

  // Pass 1: 128-bit float4 vectorized load across [v_lo, v_hi), populating L1 cache + histogram and/or (mx_s, nfin_s).
  uint32_t local_bad = 0u;
  float t_mx = neg_inf();
  uint32_t t_nfin = 0u;
  auto proc_pass1 = [&](float z) {
    if (finite(z)) {
      const float sc = fmul(z, inv_t);
      if (!finite(sc)) {
        local_bad = 1u;
      } else {
        if (need_hist) atomicAdd(&s_hist[fkey(sc) >> 21], 1u);
        if (need_stats) {
          t_mx = fmaxf(t_mx, sc);
          ++t_nfin;
        }
      }
    }
  };
  if (aligned16) {
    if (v_lo + tid < min(v_lo4, v_hi)) proc_pass1(w[v_lo + tid]);
    for (int vi = tid; vi < n_vec; vi += 256) {
      const float4 v = __ldg(w4 + vi);
      proc_pass1(v.x);
      proc_pass1(v.y);
      proc_pass1(v.z);
      proc_pass1(v.w);
    }
    if (v_hi4 + tid < v_hi) proc_pass1(w[v_hi4 + tid]);
  } else {
    for (int t = v_lo + tid; t < v_hi; t += 256) proc_pass1(w[t]);
  }
  if (local_bad) atomicOr(&s_bad, 1u);
  if (need_stats) {
    for (int o = 16; o > 0; o >>= 1) {
      t_mx = fmaxf(t_mx, __shfl_xor_sync(0xffffffffu, t_mx, o));
      t_nfin += __shfl_xor_sync(0xffffffffu, t_nfin, o);
    }
    if (lane == 0) {
      s_wmx[warp] = t_mx;
      s_wnfin[warp] = t_nfin;
    }
  }
  __syncthreads();

  if (s_bad) {
    if (tid == 0) atomicOr(&part_fallback[jidx], 1u);
    return;
  }

  if (need_stats && tid == 0) {
    float mx = neg_inf();
    uint32_t nf = 0u;
    for (int w_i = 0; w_i < 8; ++w_i) {
      if (s_wnfin[w_i] > 0u) {
        mx = fmaxf(mx, s_wmx[w_i]);
        nf += s_wnfin[w_i];
      }
    }
    s_mx = mx;
    s_nfin = nf;
  }

  const int K = (mode == kSlicedTopK) ? p.top_k : kSlicedTopKMaxK;
  if (need_hist && tid == 0) {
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
  const float slice_mx = s_mx;
  const uint32_t slice_nfin = s_nfin;

  // Pass 2 (L1 cache hit): compact top-K candidates, track exact max dropped score below kmin,
  // and/or accumulate slice softmax sum using exact FP32 fsub(sc, slice_mx) (matching ds::build() on the max slice).
  double t_sum = 0.0;
  float t_drop_mx = neg_inf();
  const bool run_pass2 = (need_hist && ncand > 0u) || (need_stats && slice_nfin > 0u);
  if (run_pass2) {
    auto proc_pass2 = [&](int t, float z) {
      if (finite(z)) {
        const float sc = fmul(z, inv_t);
        if (need_stats) {
          t_sum += exd(static_cast<double>(fsub(sc, slice_mx)));
        }
        if (need_hist && ncand > 0u) {
          const uint32_t k = fkey(sc);
          if (k >= kmin) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < static_cast<uint32_t>(kSlicedStage1MaxCand)) {
              const uint32_t gid = static_cast<uint32_t>(vocab_off + t);
              s_keys[pos] = (static_cast<uint64_t>(k) << 32) | (0xffffffffu - gid);
            }
          } else {
            t_drop_mx = fmaxf(t_drop_mx, sc);
          }
        }
      }
    };
    if (aligned16) {
      if (v_lo + tid < min(v_lo4, v_hi)) proc_pass2(v_lo + tid, w[v_lo + tid]);
      for (int vi = tid; vi < n_vec; vi += 256) {
        const float4 v = __ldg(w4 + vi);
        const int base_t = v_lo4 + (vi << 2);
        proc_pass2(base_t + 0, v.x);
        proc_pass2(base_t + 1, v.y);
        proc_pass2(base_t + 2, v.z);
        proc_pass2(base_t + 3, v.w);
      }
      if (v_hi4 + tid < v_hi) proc_pass2(v_hi4 + tid, w[v_hi4 + tid]);
    } else {
      for (int t = v_lo + tid; t < v_hi; t += 256) proc_pass2(t, w[t]);
    }
  }
  if (need_stats) {
    for (int o = 16; o > 0; o >>= 1) t_sum += __shfl_xor_sync(0xffffffffu, t_sum, o);
    if (lane == 0) s_wsum[warp] = t_sum;
  }
  if (need_hist && ncand > 0u) {
    for (int o = 16; o > 0; o >>= 1) t_drop_mx = fmaxf(t_drop_mx, __shfl_xor_sync(0xffffffffu, t_drop_mx, o));
    if (lane == 0) s_wdrop[warp] = t_drop_mx;
  }
  __syncthreads();

  if (need_stats && tid == 0) {
    double su = 0.0;
    for (int w_i = 0; w_i < 8; ++w_i) su += s_wsum[w_i];
    out_p[kSlicedTopKMaxK] = (static_cast<uint64_t>(fbits(slice_mx)) << 32) | static_cast<uint64_t>(slice_nfin);
    out_p[kSlicedTopKMaxK + 1] = static_cast<uint64_t>(__double_as_longlong(su));
  }
  if (need_hist && ncand > 0u && tid == 0) {
    float dm = neg_inf();
    for (int w_i = 0; w_i < 8; ++w_i) dm = fmaxf(dm, s_wdrop[w_i]);
    s_drop_mx = dm;
  }
  if (!need_hist) {
    if (tid == 0) out_p[kSlicedTopKMaxK + 2] = static_cast<uint64_t>(fbits(neg_inf()));
    return;
  }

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

  if (tid < kSlicedTopKMaxK) {
    out_p[tid] = (tid < K && tid < n_actual) ? s_keys[tid] : 0ull;
  }
  if (tid == 0) {
    float drop_mx = s_drop_mx;
    if (n_actual > K) {
      drop_mx = fmaxf(drop_mx, funkey(static_cast<uint32_t>(s_keys[K] >> 32)));
    }
    out_p[kSlicedTopKMaxK + 2] = static_cast<uint64_t>(fbits(drop_mx));
  }
}

// Pillar 3C: Compact 32 local Stage-1 slices on a TP rank into 1 shard [67 x uint64_t = 536 B] per job
// for tp_push_topk_lse (~8.4 KB for R=16 vs 15.9 MB full logits!). Grid = n_jobs, block = 256.
__global__ void __launch_bounds__(256) ds_topk_lse_reduce_local_kernel(
    const BuildJob* __restrict__ jobs, const Params* __restrict__ params, int cap,
    const uint64_t* __restrict__ part_keys, const uint32_t* __restrict__ part_fallback,
    uint64_t* __restrict__ local_shards) {
  const int jidx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const BuildJob j = jobs[jidx];
  Params p = params[j.param];
  p.cap = min(p.cap, cap);
  const int mode = sliced_job_mode(j, p, p.cap);
  uint64_t* __restrict__ out = local_shards + static_cast<size_t>(jidx) * kSlicedTopKStride;

  if (part_fallback[jidx] != 0u || mode == kSlicedNone || mode == kSlicedPureTemp) {
    if (tid < kSlicedTopKMaxK) out[tid] = 0ull;
    if (tid == 0) {
      out[kSlicedTopKMaxK] = 0xffffffffffffffffull;  // fallback sentinel
      out[kSlicedTopKMaxK + 1] = 0ull;
      out[kSlicedTopKMaxK + 2] = static_cast<uint64_t>(fbits(neg_inf()));
    }
    return;
  }

  const uint64_t* __restrict__ in_p = part_keys + static_cast<size_t>(jidx) * kSlicedTopKSlices * kSlicedTopKStride;
  __shared__ DevExec<256>::Smem sm;
  const int K = (mode == kSlicedTopK) ? p.top_k : kSlicedTopKMaxK;
  const int total_in = kSlicedTopKSlices * K;  // <= 2048
  uint64_t* keys = sm.k;
  for (int idx = tid; idx < total_in; idx += 256) {
    const int s = idx / K;
    const int r = idx - s * K;
    keys[idx] = in_p[s * kSlicedTopKStride + r];
  }
  __syncthreads();
  DevExec<256> x(sm);
  x.sort_desc(total_in);
  x.sync();

  if (tid < kSlicedTopKMaxK) {
    out[tid] = (tid < K) ? keys[tid] : 0ull;
  }
  if (tid == 0) {
    if (mode == kSlicedTopPMinP) {
      uint32_t nfin = 0u;
      float mx = neg_inf();
      for (int s = 0; s < kSlicedTopKSlices; ++s) {
        const uint64_t hdr = in_p[s * kSlicedTopKStride + kSlicedTopKMaxK];
        const uint32_t nf_s = static_cast<uint32_t>(hdr & 0xffffffffull);
        if (nf_s > 0u) {
          const float mx_s = bitsf(static_cast<uint32_t>(hdr >> 32));
          if (nfin == 0u || mx_s > mx) mx = mx_s;
          nfin += nf_s;
        }
      }
      double S = 0.0;
      if (nfin > 0u && finite(mx)) {
        for (int s = 0; s < kSlicedTopKSlices; ++s) {
          const uint64_t hdr = in_p[s * kSlicedTopKStride + kSlicedTopKMaxK];
          const uint32_t nf_s = static_cast<uint32_t>(hdr & 0xffffffffull);
          if (nf_s > 0u) {
            const float mx_s = bitsf(static_cast<uint32_t>(hdr >> 32));
            const double sum_s = __longlong_as_double(static_cast<long long>(in_p[s * kSlicedTopKStride + kSlicedTopKMaxK + 1]));
            S += sum_s * exd(static_cast<double>(mx_s) - static_cast<double>(mx));
          }
        }
      }
      out[kSlicedTopKMaxK] = (static_cast<uint64_t>(fbits(mx)) << 32) | static_cast<uint64_t>(nfin);
      out[kSlicedTopKMaxK + 1] = static_cast<uint64_t>(__double_as_longlong(S));
    } else {
      out[kSlicedTopKMaxK] = 0ull;
      out[kSlicedTopKMaxK + 1] = 0ull;
    }
    float drop_mx = neg_inf();
    for (int s = 0; s < kSlicedTopKSlices; ++s) {
      drop_mx = fmaxf(drop_mx, bitsf(static_cast<uint32_t>(in_p[s * kSlicedTopKStride + kSlicedTopKMaxK + 2])));
    }
    if (K < total_in && keys[K] != 0ull) {
      drop_mx = fmaxf(drop_mx, funkey(static_cast<uint32_t>(keys[K] >> 32)));
    }
    out[kSlicedTopKMaxK + 2] = static_cast<uint64_t>(fbits(drop_mx));
  }
}

// Stage 2: grid = n_jobs, block = 256.
// Completes kSlicedPureTemp / kSlicedTopK / kSlicedTopPMinP in SMEM across `n_slices` shards (32 local or `world` TP),
// or falls back to exact ds::build() (or signals *any_fallback_out when rows == nullptr for TP deferred logits).
__global__ void __launch_bounds__(256) ds_topk_sliced_stage2_kernel(
    const BuildJob* __restrict__ jobs, const Params* __restrict__ params,
    float* __restrict__ rows, int V, const uint32_t* __restrict__ masks,
    const int32_t* __restrict__ pen_tok, const int32_t* __restrict__ pen_cnt,
    RowDist* __restrict__ dists, int32_t* __restrict__ list_ids, double* __restrict__ list_e, int cap,
    const uint64_t* __restrict__ part_keys, const uint32_t* __restrict__ part_fallback,
    int n_slices = kSlicedTopKSlices, uint32_t* __restrict__ any_fallback_out = nullptr) {
  const int jidx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const BuildJob j = jobs[jidx];
  Params p = params[j.param];
  p.cap = min(p.cap, cap);
  const int mode = sliced_job_mode(j, p, p.cap);

  __shared__ DevExec<256>::Smem sm;
  auto run_exact_fallback = [&]() {
    if (rows == nullptr) {
      if (tid == 0 && any_fallback_out) atomicOr(any_fallback_out, 1u);
      return;
    }
    DevExec<256> x(sm);
    RowDist d;
    build(x, rows + static_cast<size_t>(j.row) * V, V,
          j.mask >= 0 ? masks + static_cast<size_t>(j.mask) * ((V + 31) / 32) : nullptr,
          pen_tok + j.pen_off, pen_cnt + j.pen_off, j.pen_n, p, j.drafter != 0,
          list_ids + static_cast<size_t>(j.out) * cap,
          list_e + static_cast<size_t>(j.out) * cap, d);
    if (tid == 0) dists[j.out] = d;
  };

  if (part_fallback[jidx] != 0u || mode == kSlicedNone || n_slices <= 0 || n_slices > kSlicedTopKSlices) {
    run_exact_fallback();
    return;
  }

  const uint64_t* __restrict__ in_p = part_keys + static_cast<size_t>(jidx) * n_slices * kSlicedTopKStride;
  auto reduce_slice_stats = [&](uint32_t& nfin_out, float& mx_out, double& sum_out) {
    uint32_t nfin = 0u;
    float mx = neg_inf();
    for (int s = 0; s < n_slices; ++s) {
      const uint64_t hdr = in_p[s * kSlicedTopKStride + kSlicedTopKMaxK];
      const uint32_t nf_s = static_cast<uint32_t>(hdr & 0xffffffffull);
      if (nf_s > 0u) {
        const float mx_s = bitsf(static_cast<uint32_t>(hdr >> 32));
        if (nfin == 0u || mx_s > mx) mx = mx_s;
        nfin += nf_s;
      }
    }
    double S = 0.0;
    if (nfin > 0u && finite(mx)) {
      for (int s = 0; s < n_slices; ++s) {
        const uint64_t hdr = in_p[s * kSlicedTopKStride + kSlicedTopKMaxK];
        const uint32_t nf_s = static_cast<uint32_t>(hdr & 0xffffffffull);
        if (nf_s > 0u) {
          const float mx_s = bitsf(static_cast<uint32_t>(hdr >> 32));
          const double sum_s = __longlong_as_double(static_cast<long long>(in_p[s * kSlicedTopKStride + kSlicedTopKMaxK + 1]));
          S += sum_s * exd(static_cast<double>(mx_s) - static_cast<double>(mx));
        }
      }
    }
    nfin_out = nfin;
    mx_out = mx;
    sum_out = S;
  };

  if (mode == kSlicedPureTemp) {
    if (tid == 0) {
      uint32_t nfin = 0u;
      float mx = neg_inf();
      double S = 0.0;
      reduce_slice_stats(nfin, mx, S);
      const float inv_t = fdiv(1.f, p.temperature);
      if (nfin == 0u) {
        dists[j.out] = RowDist{};
        sm.bi = 1;
      } else if (nfin <= static_cast<uint32_t>(p.cap) || !finite(inv_t) || !finite(mx) || !(S > 0.0)) {
        sm.bi = 0;
      } else {
        RowDist d{};
        d.mode = kWide;
        d.n = static_cast<int32_t>(nfin);
        d.inv_t = inv_t;
        d.mx = mx;
        d.r_key = 0u;
        d.r_id = kIntMax;
        d.e_min = 0.0;
        d.S = S;
        dists[j.out] = d;
        sm.bi = 1;
      }
    }
    __syncthreads();
    if (sm.bi == 0) run_exact_fallback();
    return;
  }

  const int K = (mode == kSlicedTopK) ? p.top_k : kSlicedTopKMaxK;
  const int total_in = n_slices * K;  // <= 2048 == kMaxList
  uint64_t* keys = sm.k;
  for (int idx = tid; idx < total_in; idx += 256) {
    const int s = idx / K;
    const int r = idx - s * K;
    keys[idx] = in_p[s * kSlicedTopKStride + r];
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
      sm.bi = 1;
    } else {
      const float inv_t = fdiv(1.f, p.temperature);
      const float mx = funkey(static_cast<uint32_t>(keys[0] >> 32));
      d.inv_t = inv_t;
      d.mx = mx;
      // Collect exact maximum score of ANY dropped finite token BEFORE aliasing sm.k[64..255]
      // (since keys[n_valid] aliases sm.k[64] when n_valid == 64!).
      float drop_mx = neg_inf();
      for (int s = 0; s < n_slices; ++s) {
        drop_mx = fmaxf(drop_mx, bitsf(static_cast<uint32_t>(in_p[s * kSlicedTopKStride + kSlicedTopKMaxK + 2])));
      }
      if (n_valid < total_in && keys[n_valid] != 0ull) {
        drop_mx = fmaxf(drop_mx, funkey(static_cast<uint32_t>(keys[n_valid] >> 32)));
      }
      // Re-key and re-sort keys[0..n_valid-1] by exact ds::build() key: (fkey(fsub(sc, mx)) desc, id asc)
      // so distinct raw scores that round to identical FP32 fsub(sc, mx) tie-break by ascending ID!
      for (int i = 0; i < n_valid; ++i) {
        const float sc = funkey(static_cast<uint32_t>(keys[i] >> 32));
        const uint32_t dk = fkey(fsub(sc, mx));
        keys[i] = (static_cast<uint64_t>(dk) << 32) | (keys[i] & 0xffffffffull);
      }
      for (int i = 1; i < n_valid; ++i) {
        const uint64_t kv = keys[i];
        int q = i - 1;
        while (q >= 0 && keys[q] < kv) {
          keys[q + 1] = keys[q];
          --q;
        }
        keys[q + 1] = kv;
      }
      // Alias scratch into unused sm.k[64..255] (sm.k holds 2048 x uint64_t) -> 0 B local stack!
      static_assert(kMaxList >= 4 * kSlicedTopKMaxK, "sm.k must hold top-K + scratch arrays");
      double* const e_rank = reinterpret_cast<double*>(sm.k + kSlicedTopKMaxK);
      double* const k_e = reinterpret_cast<double*>(sm.k + 2 * kSlicedTopKMaxK);
      int32_t* const id_rank = reinterpret_cast<int32_t*>(sm.k + 3 * kSlicedTopKMaxK);
      int32_t* const k_ids = id_rank + kSlicedTopKMaxK;
      double S_top = 0.0;
      for (int i = 0; i < n_valid; ++i) {
        const float di = funkey(static_cast<uint32_t>(keys[i] >> 32));
        e_rank[i] = ex(di);
        id_rank[i] = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(keys[i]));
        S_top += e_rank[i];
      }
      double S1 = S_top;
      double emin = static_cast<double>(p.min_p);
      if (j.drafter != 0 && static_cast<double>(p.q_min_p) > emin) emin = static_cast<double>(p.q_min_p);
      bool exact_ok = true;
      bool check_top_p_margin = false;
      if (mode == kSlicedTopPMinP) {
        uint32_t nfin = 0u;
        float mx_glob = neg_inf();
        double S_glob = 0.0;
        reduce_slice_stats(nfin, mx_glob, S_glob);
        if (nfin == 0u || !finite(mx_glob) || !(S_glob > 0.0)) {
          exact_ok = false;
        } else if (static_cast<uint32_t>(n_valid) == nfin) {
          // All finite tokens are in e_rank[0..n_valid-1] (computed with exact fsub(sc, mx)):
          // keep S1 = S_top for 0-ULP bit-identical top_p cutoff vs ds::build().
          S1 = S_top;
          exact_ok = true;
        } else {
          S1 = S_glob;
          if (p.top_p < 1.f) {
            const double T = static_cast<double>(p.top_p) * S1;
            const double margin = kTopK64TopPBoundaryRelTol * S1;
            exact_ok = (S_top >= T + margin);
            check_top_p_margin = true;
          } else {
            exact_ok = (n_valid == kSlicedTopKMaxK && e_rank[kSlicedTopKMaxK - 1] < emin);
          }
        }
      }
      int nl = n_valid;
      if (exact_ok && p.top_p < 1.f) {
        const double T = static_cast<double>(p.top_p) * S1;
        const double margin = check_top_p_margin ? (kTopK64TopPBoundaryRelTol * S1) : 0.0;
        double cum = 0.0;
        for (int i = 0; i < n_valid; ++i) {
          cum += e_rank[i];
          if (check_top_p_margin && fabs(cum - T) <= margin) {
            exact_ok = false;
            break;
          }
          if (cum >= T) { nl = i + 1; break; }
        }
      }
      // Exact dropped-tie invariant: because fsub(x, mx) is monotonic non-decreasing,
      // fkey(fsub(drop_mx, mx)) < dk_bound mathematically proves NO dropped token can tie or
      // outrank any token up to bound_idx under ds::build()'s (fsub(sc, mx) desc, id asc) order.
      if (exact_ok && finite(drop_mx)) {
        const uint32_t dk_drop = fkey(fsub(drop_mx, mx));
        if (mode == kSlicedTopK) {
          const uint32_t dk_bound = static_cast<uint32_t>(keys[n_valid - 1] >> 32);
          if (dk_drop >= dk_bound) exact_ok = false;
        } else if (mode == kSlicedTopPMinP && p.top_p < 1.f) {
          const uint32_t dk_bound = static_cast<uint32_t>(keys[nl - 1] >> 32);
          if (dk_drop >= dk_bound) exact_ok = false;
        }
      }
      if (!exact_ok) {
        sm.bi = 0;
      } else {
        int kept = 0;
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
  __syncthreads();
  if (sm.bi == 0) run_exact_fallback();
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
