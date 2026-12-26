// SPDX-License-Identifier: MIT
#include "hy4/hy4_cpu_moe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#define VXHY4_MOE_AVX2 1
#else
#define VXHY4_MOE_AVX2 0
#endif

#include "quant/dequant.h"

#if defined(CX_ENABLE_DS41)
#include "ds41/ds41_cpu_moe.h"
#include "ds41/vxds_format.h"
#endif

namespace vx::hy4 {
namespace {

inline float dot_f32_avx2(const float* a, const float* b, int n) {
  int i = 0;
  float sum = 0.0f;
#if VXHY4_MOE_AVX2
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  for (; i + 16 <= n; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; i + 8 <= n; i += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
  }
  __m128 lo = _mm256_castps256_ps128(acc0);
  __m128 hi = _mm256_extractf128_ps(acc0, 1);
  __m128 s4 = _mm_add_ps(lo, hi);
  __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
  sum = _mm_cvtss_f32(s1);
#endif
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

inline float clamped_swiglu_scalar(float g, float u, float limit) {
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    else if (u < -limit) u = -limit;
  }
  return (g / (1.0f + std::exp(-g))) * u;
}

#if defined(CX_ENABLE_DS41)
ds41::DType ggml_to_ds41_vtq(uint32_t gt) {
  switch (static_cast<GgmlType>(gt)) {
    case GgmlType::VTQ_T2: return ds41::DType::VTQ_T2;
    case GgmlType::VTQ_T2P5: return ds41::DType::VTQ_T25;
    case GgmlType::VTQ_T3: return ds41::DType::VTQ_T3;
    case GgmlType::VTQ_T3P5: return ds41::DType::VTQ_T35;
    case GgmlType::VTQ_T4: return ds41::DType::VTQ_T4;
    case GgmlType::VTQ_T5: return ds41::DType::VTQ_T5;
    default: return ds41::DType::F32;
  }
}
#endif

}  // namespace

void run_hy4_single_expert_ref_f32(const float* x_row,
                                   float route_weight,
                                   const uint8_t* w_gate, uint32_t gate_type,
                                   const uint8_t* w_up, uint32_t up_type,
                                   const uint8_t* w_down, uint32_t down_type,
                                   int dim, int inter_dim, float swiglu_limit,
                                   float* y_accum_row) {
  const size_t rb_g = quant::row_bytes(gate_type, dim);
  const size_t rb_u = quant::row_bytes(up_type, dim);
  const size_t rb_d = quant::row_bytes(down_type, inter_dim);

  std::vector<float> dq(static_cast<size_t>(std::max(dim, inter_dim)));
  std::vector<float> mid(static_cast<size_t>(inter_dim));

  for (int r = 0; r < inter_dim; ++r) {
    quant::dequant_row(gate_type, w_gate + static_cast<size_t>(r) * rb_g, dq.data(), dim);
    const float g = dot_f32_avx2(dq.data(), x_row, dim);
    quant::dequant_row(up_type, w_up + static_cast<size_t>(r) * rb_u, dq.data(), dim);
    const float u = dot_f32_avx2(dq.data(), x_row, dim);
    mid[static_cast<size_t>(r)] = clamped_swiglu_scalar(g, u, swiglu_limit);
  }
  for (int r = 0; r < dim; ++r) {
    quant::dequant_row(down_type, w_down + static_cast<size_t>(r) * rb_d, dq.data(), inter_dim);
    y_accum_row[r] += route_weight * dot_f32_avx2(dq.data(), mid.data(), inter_dim);
  }
}

void run_hy4_cold_experts_cpu(const float* x_f32,
                              const uint16_t* x_f16,
                              int M,
                              const Hy4CpuExpertJob* jobs,
                              int n_jobs,
                              int dim,
                              int inter_dim,
                              float swiglu_limit,
                              float* y_f32_out,
                              bool accumulate,
                              int num_threads) {
  if (M <= 0 || n_jobs <= 0 || !jobs || !y_f32_out) return;
  if (!accumulate) {
    std::memset(y_f32_out, 0, static_cast<size_t>(M) * static_cast<size_t>(dim) * sizeof(float));
  }

#if defined(CX_ENABLE_DS41)
  // Fast path: uniform VTQ slabs (VTQ_T2..T5) execute on the persistent NUMA-aware AVX2+FMA+F16C pool!
  if ((dim % 128) == 0 && (inter_dim % 128) == 0) {
    std::vector<ds41::CpuColdExpertJob> vtq_jobs;
    std::vector<int> generic_idxs;
    vtq_jobs.reserve(static_cast<size_t>(n_jobs));
    for (int j = 0; j < n_jobs; ++j) {
      const auto& jb = jobs[j];
      if (jb.n_tok <= 0) continue;
      const ds41::DType dt = ggml_to_ds41_vtq(jb.gate_type);
      const bool same_vtq = ds41::is_vtq_dtype(dt) &&
                            jb.gate_type == jb.up_type && jb.gate_type == jb.down_type &&
                            (jb.packed_vtq_slab != nullptr || jb.ds41_striped_ptr != nullptr);
      if (same_vtq) {
        ds41::CpuColdExpertJob dj{};
        dj.slab = jb.packed_vtq_slab;
        dj.toks = jb.toks;
        dj.wts = jb.wts;
        dj.n_tok = jb.n_tok;
        dj.striped = static_cast<const ds41::NumaStripedSlab*>(jb.ds41_striped_ptr);
        dj.dtype = dt;
        vtq_jobs.push_back(dj);
      } else {
        generic_idxs.push_back(j);
      }
    }
    if (!vtq_jobs.empty()) {
      std::vector<uint16_t> tmp_f16;
      const uint16_t* x16_ptr = x_f16;
      if (!x16_ptr) {
        tmp_f16.resize(static_cast<size_t>(M) * static_cast<size_t>(dim));
        for (size_t i = 0; i < tmp_f16.size(); ++i) tmp_f16[i] = quant::fp32_to_fp16(x_f32[i]);
        x16_ptr = tmp_f16.data();
      }
      ds41::run_cold_experts_mixed_vtq_cpu_avx2(
          x16_ptr, M, vtq_jobs.data(), static_cast<int>(vtq_jobs.size()),
          dim, inter_dim, swiglu_limit, y_f32_out, /*accumulate=*/true, nullptr, false);
      if (generic_idxs.empty()) return;
      // Fall through only for remaining generic jobs
      std::vector<Hy4CpuExpertJob> rem;
      rem.reserve(generic_idxs.size());
      for (int idx : generic_idxs) rem.push_back(jobs[idx]);
      run_hy4_cold_experts_cpu(x_f32, x_f16, M, rem.data(), static_cast<int>(rem.size()),
                               dim, inter_dim, swiglu_limit, y_f32_out, /*accumulate=*/true, num_threads);
      return;
    }
  }
#else
  (void)x_f16;
#endif

  // Generic AVX2+FMA multi-threaded path (Q4_K, Q8_0, BF16, FITQ_T2..T5, or standalone VTQ)
  const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int nt = std::clamp(num_threads > 0 ? num_threads : std::min(hw, 16), 1, std::max(1, n_jobs));

  std::vector<std::vector<float>> partial(static_cast<size_t>(nt));
  std::atomic<int> next_job{0};

  auto worker = [&](int tid) {
    auto& acc = partial[static_cast<size_t>(tid)];
    acc.assign(static_cast<size_t>(M) * static_cast<size_t>(dim), 0.0f);
    std::vector<float> dq(static_cast<size_t>(std::max(dim, inter_dim)));
    std::vector<float> mid;

    for (;;) {
      const int j = next_job.fetch_add(1, std::memory_order_relaxed);
      if (j >= n_jobs) break;
      const auto& jb = jobs[j];
      if (jb.n_tok <= 0 || !jb.w_gate || !jb.w_up || !jb.w_down) continue;
      const size_t rb_g = quant::row_bytes(jb.gate_type, dim);
      const size_t rb_u = quant::row_bytes(jb.up_type, dim);
      const size_t rb_d = quant::row_bytes(jb.down_type, inter_dim);
      mid.resize(static_cast<size_t>(jb.n_tok) * static_cast<size_t>(inter_dim));

      // Gate + Up -> clamped SwiGLU across all routed tokens for this expert (reads each weight row once!)
      for (int r = 0; r < inter_dim; ++r) {
        quant::dequant_row(jb.gate_type, jb.w_gate + static_cast<size_t>(r) * rb_g, dq.data(), dim);
        for (int t = 0; t < jb.n_tok; ++t) {
          const int m = jb.toks[t];
          mid[static_cast<size_t>(t) * static_cast<size_t>(inter_dim) + static_cast<size_t>(r)] =
              dot_f32_avx2(dq.data(), x_f32 + static_cast<size_t>(m) * static_cast<size_t>(dim), dim);
        }
        quant::dequant_row(jb.up_type, jb.w_up + static_cast<size_t>(r) * rb_u, dq.data(), dim);
        for (int t = 0; t < jb.n_tok; ++t) {
          const int m = jb.toks[t];
          const float g = mid[static_cast<size_t>(t) * static_cast<size_t>(inter_dim) + static_cast<size_t>(r)];
          const float u = dot_f32_avx2(dq.data(), x_f32 + static_cast<size_t>(m) * static_cast<size_t>(dim), dim);
          mid[static_cast<size_t>(t) * static_cast<size_t>(inter_dim) + static_cast<size_t>(r)] =
              clamped_swiglu_scalar(g, u, swiglu_limit);
        }
      }
      // Down projection + weighted accumulate
      for (int r = 0; r < dim; ++r) {
        quant::dequant_row(jb.down_type, jb.w_down + static_cast<size_t>(r) * rb_d, dq.data(), inter_dim);
        for (int t = 0; t < jb.n_tok; ++t) {
          const int m = jb.toks[t];
          const float v = dot_f32_avx2(dq.data(), mid.data() + static_cast<size_t>(t) * static_cast<size_t>(inter_dim), inter_dim);
          acc[static_cast<size_t>(m) * static_cast<size_t>(dim) + static_cast<size_t>(r)] += jb.wts[t] * v;
        }
      }
    }
  };

  if (nt == 1) {
    worker(0);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) pool.emplace_back(worker, t);
    worker(0);
    for (auto& th : pool) th.join();
  }

  const size_t total_elems = static_cast<size_t>(M) * static_cast<size_t>(dim);
  for (int t = 0; t < nt; ++t) {
    const float* p = partial[static_cast<size_t>(t)].data();
    for (size_t i = 0; i < total_elems; ++i) y_f32_out[i] += p[i];
  }
}

}  // namespace vx::hy4
