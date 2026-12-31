#include "cli/axd_kcheck.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "arch/rank_route.h"
#include "arch/blackwell/bw_datacenter_policy.h"
#include "arch/blackwell/bw_tma_reduce.cuh"
#if defined(CX_ARCH_PACK_BLACKWELL)
#include "arch/blackwell/bw_tcgen05_sm100.h"
#endif
#if defined(CX_ARCH_PACK_HOPPER)
#include "arch/hopper/hopper_kernels.h"
#endif
#include "core/ggml_types.h"
#include "engine/hybrid_engine.h"
#include "fitq/fitq_dense_model.h"
#include "gpu/device_ctx.cuh"
#include "kern/cpu_fitq1_avx2.h"
#include "kern/cpu_fitq2_avx2.h"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq1.cuh"
#include "kern/gpu_fitq2.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_persistent_decode.cuh"
#include "kern/gpu_xq_kv_v2.cuh"
#include "kern/gpu_tp2_collective.cuh"
#include "kern/gpu_tp2_nvlink.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "model/engram_adapter.h"
#include "plan/dense_planner.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq.h"
#include "quant/vtq_encoder_sm70.h"
#include "quant/xq_encoder.h"
#include "ref/dense_ref.h"
#include "spec/batch_scheduler.h"
#include "spec/dflash_drafter.h"
#include "spec/speculative.h"

namespace axd::cli {

namespace {

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return 0.0;
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double av = static_cast<double>(a[i]);
    const double bv = static_cast<double>(b[i]);
    if (!std::isfinite(av) || !std::isfinite(bv)) return 0.0;
    ab += av * bv;
    aa += av * av;
    bb += bv * bv;
  }
  if (aa <= 1e-30 || bb <= 1e-30) return 0.0;
  return ab / (std::sqrt(aa) * std::sqrt(bb));
}

struct VecMatchStats {
  bool finite = false;
  double cos = 0.0;
  double rel_l2 = 1e30;
  double norm_ref = 0.0;
  double norm_got = 0.0;
};

VecMatchStats eval_vec_match(const std::vector<float>& ref, const std::vector<float>& got) {
  VecMatchStats s{};
  if (ref.size() != got.size() || ref.empty()) return s;
  double ab = 0.0, aa = 0.0, bb = 0.0, dd = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double rv = static_cast<double>(ref[i]);
    const double gv = static_cast<double>(got[i]);
    if (!std::isfinite(rv) || !std::isfinite(gv)) return s;
    ab += rv * gv;
    aa += rv * rv;
    bb += gv * gv;
    const double d = rv - gv;
    dd += d * d;
  }
  s.finite = true;
  s.norm_ref = std::sqrt(aa);
  s.norm_got = std::sqrt(bb);
  if (aa <= 1e-30 && bb <= 1e-30) {
    s.cos = 1.0;
    s.rel_l2 = 0.0;
  } else if (aa <= 1e-30 || bb <= 1e-30) {
    s.cos = 0.0;
    s.rel_l2 = 1e30;
  } else {
    s.cos = ab / (s.norm_ref * s.norm_got);
    s.rel_l2 = std::sqrt(dd) / s.norm_ref;
  }
  return s;
}

bool vec_match_ok(const VecMatchStats& s, double min_cos, double max_rel_l2) {
  return s.finite && (s.norm_ref > 1e-6) && (s.norm_got > 1e-6) &&
         (s.cos >= min_cos) && (s.rel_l2 <= max_rel_l2);
}

double kl_divergence_logits(const float* p_logits, const float* q_logits, int V) {
  float mp = -1e38f, mq = -1e38f;
  for (int i = 0; i < V; ++i) {
    mp = std::max(mp, p_logits[i]);
    mq = std::max(mq, q_logits[i]);
  }
  double sp = 0.0, sq = 0.0;
  for (int i = 0; i < V; ++i) {
    sp += std::exp(static_cast<double>(p_logits[i] - mp));
    sq += std::exp(static_cast<double>(q_logits[i] - mq));
  }
  const double log_zp = mp + std::log(sp);
  const double log_zq = mq + std::log(sq);
  double kl = 0.0;
  for (int i = 0; i < V; ++i) {
    const double lp = p_logits[i] - log_zp;
    const double lq = q_logits[i] - log_zq;
    const double p = std::exp(lp);
    if (p > 1e-15) kl += p * (lp - lq);
  }
  return std::max(0.0, kl);
}

struct SpecNearTieAudit {
  bool verified = false;
  int first_mm = -1;
  double max_tree_kl = 1e30;
  float first_mm_gap = 1e30f;
};

// On Ampere+ (`cc >= 8.0`), `k_flash_spec_m16n8k16_d128_sm86` quantizes per-tile softmax weights `P`
// to FP16 across the history vs. speculative-window boundary (`[0..pos-1]+[pos]` for M=1 vs.
// `[0..prefix-1]+[prefix..pos]` for M=8). Even when linear projections are bit-exact (`M=1 == M=16`),
// synthetic random-weight logits (`std=0.06`) can land on razor-thin top1-vs-top2 margins (`~3e-4`)
// whose tie-break flips under `sm_80` (`kFastF16Acc=false`, FP32 MMA) vs `sm_86` (`kFastF16Acc=true`),
// cascading across the remaining AR rollout (`spec_mm > 0`). Replaying the exact AR chain through
// `evaluate_tree(M=8)` distinguishes a genuine ~1e-6-KL near-tie from a real kernel/KV/SpecTree bug.
SpecNearTieAudit audit_spec_tree_neartie(
    engine::HybridDenseEngine& eng,
    const std::vector<int32_t>& prompt,
    const std::vector<int32_t>& ar_toks,
    const std::vector<int32_t>& spec_toks,
    int vocab_size) {
  SpecNearTieAudit out{};
  if (ar_toks.empty() || spec_toks.size() < ar_toks.size()) return out;
  for (size_t i = 0; i < ar_toks.size(); ++i) {
    if (ar_toks[i] != spec_toks[i]) {
      out.first_mm = static_cast<int>(i);
      break;
    }
  }
  if (out.first_mm <= 0) return out;  // Step 0 is prefill and must match strictly.

  eng.reset_kv();
  std::vector<std::vector<float>> ar_logits(
      ar_toks.size(), std::vector<float>(static_cast<size_t>(vocab_size)));
  const int32_t p0 = eng.prefill(prompt, ar_logits[0].data());
  if (p0 != ar_toks[0]) return out;
  for (size_t i = 1; i < ar_toks.size(); ++i) {
    (void)eng.decode_one(ar_toks[i - 1], ar_logits[i].data());
  }

  eng.reset_kv();
  (void)eng.prefill(prompt, nullptr);
  double max_kl = 0.0;
  for (size_t base = 0; base + 1 < ar_toks.size(); base += 8) {
    const size_t n = std::min<size_t>(8, ar_toks.size() - base);
    engine::TreeWindow tw;
    tw.tokens.resize(n);
    tw.parent.resize(n);
    for (size_t j = 0; j < n; ++j) {
      tw.tokens[j] = ar_toks[base + j];
      tw.parent[j] = (j == 0) ? -1 : static_cast<int32_t>(j - 1);
    }
    std::vector<int32_t> am(n);
    std::vector<float> tlog(n * static_cast<size_t>(vocab_size));
    eng.evaluate_tree(tw, am.data(), tlog.data(), nullptr);
    for (size_t j = 0; j < n && (base + j + 1) < ar_toks.size(); ++j) {
      const size_t step = base + j + 1;
      max_kl = std::max(max_kl,
                        kl_divergence_logits(ar_logits[step].data(),
                                             tlog.data() + j * static_cast<size_t>(vocab_size),
                                             vocab_size));
    }
    std::vector<int32_t> acc(n);
    for (size_t j = 0; j < n; ++j) acc[j] = static_cast<int32_t>(j);
    eng.commit_tree_path(acc);
  }

  const int32_t a_tok = ar_toks[static_cast<size_t>(out.first_mm)];
  const int32_t s_tok = spec_toks[static_cast<size_t>(out.first_mm)];
  if (a_tok < 0 || a_tok >= vocab_size || s_tok < 0 || s_tok >= vocab_size) return out;
  const auto& al = ar_logits[static_cast<size_t>(out.first_mm)];
  out.max_tree_kl = max_kl;
  out.first_mm_gap = al[static_cast<size_t>(a_tok)] - al[static_cast<size_t>(s_tok)];
  out.verified = (max_kl < 5e-5) && (out.first_mm_gap >= 0.0f) && (out.first_mm_gap < 1.5e-2f);
  return out;
}

}  // namespace

namespace {

// Paged KV on one GPU: a prompt must give the same logits on any physical pages, in sliding and in global layers. A long
// prompt runs the prefill attention, a short one the decode attention.
int check_paged_kv_page_placement(int device) {
  const auto rw = ref::make_synthetic_muse_glimmer_fitq(
      4, 512, 1024, 256, static_cast<uint32_t>(vx::GgmlType::VTQ_T4), 16, true);
  const auto V = static_cast<size_t>(rw.spec.n_vocab);
  const plan::HardwareEnvelope hw = plan::make_preset_card("v100-16g");
  int failures = 0;
  for (const bool q8 : {false, true}) {
    plan::PlanOptions po;
    po.max_context = 128;
    po.kv_fp8_or_q8 = q8;
    engine::EngineConfig cfg;
    cfg.device = device;
    cfg.max_context = 128;
    cfg.exact_fp32_fitq = true;
    cfg.kv_int8_override = q8;
    engine::HybridDenseEngine plain(rw, plan::build_split_plan(rw.spec, hw, po), cfg);
    po.paged_kv_pool_tokens = 256;
    cfg.paged_kv_pool_tokens = 256;
    cfg.max_slots = 2;
    engine::HybridDenseEngine paged(rw, plan::build_split_plan(rw.spec, hw, po), cfg);

    bool finite = true;
    double max_kl[2] = {0.0, 0.0};
    const int lengths[2] = {40, 8};
    for (int k = 0; k < 2; ++k) {
      // The two slots hold different pages, so at most one of them can match the unpaged row order.
      for (const int slot : {1, 0}) {
        std::vector<int32_t> prompt;
        for (int i = 0; i < lengths[k]; ++i) prompt.push_back((3 + 7 * i + 90 * slot) % 256);
        std::vector<float> want(V), got(V);
        plain.reset_kv();
        (void)plain.prefill(prompt, want.data());
        (void)paged.prepare_slot_prefix(slot, prompt, /*allow_prefix_share=*/false);
        (void)paged.prefill_slot(slot, prompt, got.data());
        for (size_t i = 0; i < V; ++i) {
          if (!std::isfinite(want[i]) || !std::isfinite(got[i])) finite = false;
        }
        max_kl[k] = std::max(max_kl[k], kl_divergence_logits(want.data(), got.data(), static_cast<int>(V)));
      }
    }
    const bool ok = finite && !plain.uses_paged_kv() && paged.uses_paged_kv() &&
                    plain.uses_int8_kv() == q8 && paged.uses_int8_kv() == q8 &&
                    max_kl[0] < 1e-5 && max_kl[1] < 1e-5;
    if (!ok) ++failures;
    std::printf(" [%s] Paged KV page placement (%s KV) vs unpaged: max_KL %d tokens=%.1e | %d tokens=%.1e\n",
                ok ? "PASS" : "FAIL", q8 ? "INT8" : "FP16", lengths[0], max_kl[0], lengths[1], max_kl[1]);
  }
  return failures;
}

// Q4_K tensor-core product (Volta): accuracy against FP64, and bits that depend on neither the number of rows, the
// segments nor the scratch left by an earlier launch.
int check_q4k_tc_volta() {
  if (kern::gpu::current_device_cc() != 70) {
    std::printf(" [SKIP] Q4_K Tensor Core GEMV (needs sm_70; cc=%d)\n", kern::gpu::current_device_cc());
    return 0;
  }

  const auto tp = static_cast<uint32_t>(vx::GgmlType::Q4_K);
  constexpr int kRows = 32;
  const int cases[][2] = {{8, 256}, {200, 768}, {1376, 6144}, {6144, 1536}, {33024, 256}};
  int failures = 0;

  for (const auto& c : cases) {
    const int N = c[0];
    const int K = c[1];
    std::mt19937 rng(20261226 + N + K);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> unit_dist(0.0f, 1.0f);
    std::normal_distribution<float> normal_dist(0.0f, 1.0f);

    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> hw(static_cast<size_t>(N) * rb);
    for (uint8_t& b : hw) b = static_cast<uint8_t>(byte_dist(rng));
    for (size_t off = 0; off + 144 <= hw.size(); off += 144) {
      const float u = unit_dist(rng);
      const uint16_t d = vx::quant::fp32_to_fp16(0.002f + 0.004f * u);
      const uint16_t dmin = vx::quant::fp32_to_fp16(0.02f * u);
      hw[off] = static_cast<uint8_t>(d & 0xffu);
      hw[off + 1] = static_cast<uint8_t>(d >> 8);
      hw[off + 2] = static_cast<uint8_t>(dmin & 0xffu);
      hw[off + 3] = static_cast<uint8_t>(dmin >> 8);
    }

    std::vector<float> hx(static_cast<size_t>(kRows) * K);
    for (float& v : hx) v = normal_dist(rng);
    for (int k = 0; k < K; ++k) {
      hx[static_cast<size_t>(K) + k] *= 1e5f;
      hx[static_cast<size_t>(2 * K) + k] *= 1e-5f;
      hx[static_cast<size_t>(3 * K) + k] = 0.0f;
    }
    hx[static_cast<size_t>(4 * K) + 7] = 300.0f;

    std::vector<float> ref(static_cast<size_t>(kRows) * N, 0.0f);
    std::vector<float> row_deq(K);
    for (int r = 0; r < N; ++r) {
      vx::quant::dequant_row(tp, hw.data() + static_cast<size_t>(r) * rb, K, row_deq.data());
      for (int m = 0; m < kRows; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<double>(row_deq[k]) * static_cast<double>(hx[static_cast<size_t>(m) * K + k]);
        }
        ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
      }
    }

    uint8_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    bool allocated = true;
    allocated = allocated && cudaMalloc(&d_w, hw.size()) == cudaSuccess;
    allocated = allocated && cudaMalloc(&d_x, hx.size() * sizeof(float)) == cudaSuccess;
    allocated = allocated && cudaMalloc(&d_y, static_cast<size_t>(kRows) * N * sizeof(float)) == cudaSuccess;
    bool copied = allocated;
    copied = copied && cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice) == cudaSuccess;
    copied = copied && cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (!allocated || !copied) {
      std::printf(" [FAIL] Q4_K Tensor Core GEMV N=%d K=%d: allocation or copy failed\n", N, K);
      ++failures;
      if (d_w) (void)cudaFree(d_w);
      if (d_x) (void)cudaFree(d_x);
      if (d_y) (void)cudaFree(d_y);
      continue;
    }

    auto run = [&](int first, int m, const kern::gpu::OutSeg4& segs, bool accumulate) {
      const bool launched = kern::gpu::try_launch_q4k_tc_sm70(nullptr, tp, d_w, rb, N, K,
                                                              d_x + first * K, K, m, segs, accumulate);
      return launched && cudaDeviceSynchronize() == cudaSuccess;
    };

    std::vector<float> base(static_cast<size_t>(kRows) * N, 0.0f);
    bool ok_run = run(0, kRows, kern::gpu::OutSeg4::single(d_y, N, N), false);
    bool copied_base = ok_run &&
                       cudaMemcpy(base.data(), d_y, base.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    bool accuracy = copied_base;
    double largest_rel_l2 = 0.0;
    if (copied_base) {
      for (int m = 0; m < kRows; ++m) {
        const std::vector<float> ref_row(ref.begin() + static_cast<std::ptrdiff_t>(m * N),
                                         ref.begin() + static_cast<std::ptrdiff_t>((m + 1) * N));
        const std::vector<float> got_row(base.begin() + static_cast<std::ptrdiff_t>(m * N),
                                         base.begin() + static_cast<std::ptrdiff_t>(m * N + N));
        if (m == 3) {
          for (float v : got_row) accuracy = accuracy && v == 0.0f;
        } else {
          std::vector<float> scaled_ref = ref_row;
          std::vector<float> scaled_got = got_row;
          if (m == 2) {
            for (float& v : scaled_ref) v *= 1e5f;
            for (float& v : scaled_got) v *= 1e5f;
          }
          const VecMatchStats stats = eval_vec_match(scaled_ref, scaled_got);
          largest_rel_l2 = std::max(largest_rel_l2, stats.rel_l2);
          accuracy = accuracy && vec_match_ok(stats, 0.999999, 1e-3);
        }
      }
    }

    bool rows_ok = copied_base;
    const int row_counts[] = {3, 8, 9, 16, 17, 24};
    for (int m : row_counts) {
      std::vector<float> part(static_cast<size_t>(m) * N, 0.0f);
      const bool part_ran = run(0, m, kern::gpu::OutSeg4::single(d_y, N, N), false);
      const bool part_copied = part_ran &&
                          cudaMemcpy(part.data(), d_y, part.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
      if (!part_copied || std::memcmp(part.data(), base.data(), part.size() * sizeof(float)) != 0) rows_ok = false;
    }
    std::vector<float> got(static_cast<size_t>(3) * N, 0.0f);
    const bool ran = run(5, 3, kern::gpu::OutSeg4::single(d_y, N, N), false);
    const bool got_copied = ran &&
                        cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!got_copied) {
      rows_ok = false;
    } else {
      for (int m = 0; m < 3; ++m) {
        if (std::memcmp(got.data() + static_cast<size_t>(m) * N,
                        base.data() + static_cast<size_t>(5 + m) * N,
                        static_cast<size_t>(N) * sizeof(float)) != 0) {
          rows_ok = false;
        }
      }
    }

    bool segments_ok = true;
    if (N >= 200) {
      std::vector<float> init(static_cast<size_t>(kRows) * N);
      for (size_t i = 0; i < init.size(); ++i) init[i] = 0.25f * static_cast<float>(i % 7);
      const bool init_copied = cudaMemcpy(d_y, init.data(), init.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
      kern::gpu::OutSeg4 segs;
      segs.nseg = 3;
      segs.end_row[0] = N / 4 + 3;
      segs.end_row[1] = N / 2;
      segs.end_row[2] = N;
      segs.scale[0] = 1.0f;
      segs.scale[1] = 0.5f;
      segs.scale[2] = -2.0f;
      for (int s = 0; s < 3; ++s) {
        const int start = s == 0 ? 0 : segs.end_row[s - 1];
        segs.y[s] = d_y + start;
        segs.ldy[s] = N;
      }
      segments_ok = init_copied && run(0, 16, segs, true);
      std::vector<float> sum(init.size(), 0.0f);
      segments_ok = segments_ok &&
                    cudaMemcpy(sum.data(), d_y, sum.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
      if (segments_ok) {
        for (int m = 0; m < 16; ++m) {
          for (int r = 0; r < N; ++r) {
            const int s = r < segs.end_row[0] ? 0 : (r < segs.end_row[1] ? 1 : 2);
            const size_t i = static_cast<size_t>(m) * N + r;
            volatile float product = base[static_cast<size_t>(m) * N + r] * segs.scale[s];
            const float expected = init[i] + product;
            if (std::memcmp(&sum[i], &expected, sizeof(float)) != 0) segments_ok = false;
          }
        }
      }
    }

    bool dispatch_ok = true;
    std::vector<float> dispatched(static_cast<size_t>(8) * N, 0.0f);
    const auto dispatch = [&](int rows, bool exact_fp32, bool enable_tc) {
      kern::gpu::launch_dense_linear_segs_cuda(
          nullptr, tp, d_w, rb, N, K, d_x, K, nullptr, nullptr, nullptr, rows,
          kern::gpu::OutSeg4::single(d_y, N, N, 1.0f), false, exact_fp32, true, nullptr, false,
          nullptr, 0, false, false, false, true, false, false, enable_tc);
    };
    dispatch(8, false, true);
    dispatch_ok = cudaDeviceSynchronize() == cudaSuccess &&
                  cudaMemcpy(dispatched.data(), d_y, dispatched.size() * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess;
    if (dispatch_ok) {
      for (int m = 0; m < 8; ++m) {
        if (std::memcmp(dispatched.data() + static_cast<size_t>(m) * N,
                        base.data() + static_cast<size_t>(m) * N,
                        static_cast<size_t>(N) * sizeof(float)) != 0) {
          dispatch_ok = false;
        }
      }
    }

    std::vector<float> exact(static_cast<size_t>(kRows) * N, 0.0f);
    dispatch(kRows, true, true);
    bool exact_ok = cudaDeviceSynchronize() == cudaSuccess &&
                    cudaMemcpy(exact.data(), d_y, exact.size() * sizeof(float),
                               cudaMemcpyDeviceToHost) == cudaSuccess;
    if (exact_ok) {
      bool different = false;
      for (int m = 0; m < kRows; ++m) {
        const std::vector<float> ref_row(ref.begin() + static_cast<std::ptrdiff_t>(m * N),
                                         ref.begin() + static_cast<std::ptrdiff_t>((m + 1) * N));
        const std::vector<float> got_row(exact.begin() + static_cast<std::ptrdiff_t>(m * N),
                                         exact.begin() + static_cast<std::ptrdiff_t>(m * N + N));
        if (m == 3) {
          for (float v : got_row) exact_ok = exact_ok && v == 0.0f;
        } else {
          std::vector<float> scaled_ref = ref_row;
          std::vector<float> scaled_got = got_row;
          if (m == 2) {
            for (float& v : scaled_ref) v *= 1e5f;
            for (float& v : scaled_got) v *= 1e5f;
          }
          exact_ok = exact_ok && vec_match_ok(eval_vec_match(scaled_ref, scaled_got), 0.999999, 1e-3);
        }
        if (std::memcmp(exact.data() + static_cast<size_t>(m) * N,
                        base.data() + static_cast<size_t>(m) * N,
                        static_cast<size_t>(N) * sizeof(float)) != 0) {
          different = true;
        }
      }
      dispatch_ok = dispatch_ok && exact_ok && different;
    } else {
      dispatch_ok = false;
    }

    const bool case_ok = accuracy && rows_ok && segments_ok && dispatch_ok;
    if (!case_ok) ++failures;
    std::printf(" [%s] Q4_K Tensor Core GEMV N=%-5d K=%-4d: rel_l2=%.1e accuracy=%d rows=%d segments=%d dispatch=%d\n",
                case_ok ? "PASS" : "FAIL", N, K, largest_rel_l2, accuracy, rows_ok, segments_ok, dispatch_ok);

    (void)cudaFree(d_w);
    (void)cudaFree(d_x);
    (void)cudaFree(d_y);
  }
  return failures;
}

// Q4_K product for 33 rows and more (Volta): accuracy against FP64, and bits that depend on neither the number of rows,
// the scratch size, the weight alignment nor the segments.
int check_q4k_mmq_volta() {
  if (kern::gpu::current_device_cc() != 70) {
    std::printf(" [SKIP] Q4_K Tensor Core GEMM (needs sm_70; cc=%d)\n", kern::gpu::current_device_cc());
    return 0;
  }

  const auto tp = static_cast<uint32_t>(vx::GgmlType::Q4_K);
  constexpr int kRows = kern::gpu::kQ4kMmqMaxRows;
  constexpr int kRefRows = 40;
  // {N, K}: rows below, at and off the 64 and 128 row tiles, and both launch shapes.
  const int cases[][2] = {{8, 256}, {131, 512}, {1376, 2048}, {4096, 1536}, {33024, 256}};
  int failures = 0;

  for (const auto& c : cases) {
    const int N = c[0];
    const int K = c[1];
    const int ldx = K + 7;  // rows of x need no alignment
    std::mt19937 rng(20261227 + N + K);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> unit_dist(0.0f, 1.0f);
    std::normal_distribution<float> normal_dist(0.0f, 1.0f);

    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> hw(static_cast<size_t>(N) * rb);
    for (uint8_t& b : hw) b = static_cast<uint8_t>(byte_dist(rng));
    for (size_t off = 0; off + 144 <= hw.size(); off += 144) {
      const float u = unit_dist(rng);
      const uint16_t scales[2] = {vx::quant::fp32_to_fp16(0.002f + 0.004f * u), vx::quant::fp32_to_fp16(0.02f * u)};
      std::memcpy(hw.data() + off, scales, sizeof(scales));
    }

    std::vector<float> hx(static_cast<size_t>(kRows) * ldx, -777.0f);
    const float row_scale[] = {1.0f, 1e5f, 1e-5f, 0.0f};
    for (int m = 0; m < kRows; ++m) {
      for (int k = 0; k < K; ++k) hx[static_cast<size_t>(m) * ldx + k] = normal_dist(rng) * (m < 4 ? row_scale[m] : 1.0f);
    }
    hx[static_cast<size_t>(4) * ldx + 7] = 300.0f;

    const size_t out_floats = static_cast<size_t>(kRows) * N;
    size_t scale_offset = 0;
    const size_t scratch_bytes = kern::gpu::ggml_gpu::q4k_mmq::scratch_layout(kRows, K, scale_offset);
    const size_t small_scratch = kern::gpu::ggml_gpu::q4k_mmq::scratch_layout(64, K, scale_offset);
    uint8_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    void* d_scratch = nullptr;
    const bool ready = cudaMalloc(&d_w, hw.size() + 16) == cudaSuccess &&
                       cudaMalloc(&d_x, hx.size() * sizeof(float)) == cudaSuccess &&
                       cudaMalloc(&d_y, out_floats * sizeof(float)) == cudaSuccess &&
                       cudaMalloc(&d_scratch, scratch_bytes) == cudaSuccess &&
                       cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;

    const auto read = [&](int rows) {
      std::vector<float> v(static_cast<size_t>(rows) * N);
      if (cudaDeviceSynchronize() != cudaSuccess ||
          cudaMemcpy(v.data(), d_y, v.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) v.clear();
      return v;
    };
    const auto launch = [&](const uint8_t* w, int first, int rows, const kern::gpu::OutSeg4& segs, bool accumulate,
                            size_t bytes) {
      return kern::gpu::try_launch_q4k_mmq_sm70(nullptr, tp, w, rb, N, K, d_x + static_cast<size_t>(first) * ldx, ldx,
                                                rows, segs, accumulate, d_scratch, bytes);
    };
    const auto one = kern::gpu::OutSeg4::single(d_y, N, N);

    std::vector<float> base;
    if (ready && launch(d_w, 0, kRows, one, false, scratch_bytes)) base = read(kRows);
    const bool ran = !base.empty();
    // Rows [first, first + rows) computed on their own must have the bits they have in `base`.
    const auto same = [&](int first, const std::vector<float>& got, int rows) {
      return got.size() == static_cast<size_t>(rows) * N &&
             std::memcmp(got.data(), base.data() + static_cast<size_t>(first) * N, got.size() * sizeof(float)) == 0;
    };

    bool accuracy = ran;
    double largest_rel_l2 = 0.0;
    std::vector<float> row_deq(K);
    std::vector<float> ref(static_cast<size_t>(kRefRows) * N);
    for (int r = 0; ran && r < N; ++r) {
      vx::quant::dequant_row(tp, hw.data() + static_cast<size_t>(r) * rb, K, row_deq.data());
      for (int m = 0; m < kRefRows; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<double>(row_deq[k]) * static_cast<double>(hx[static_cast<size_t>(m) * ldx + k]);
        }
        ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
      }
    }
    for (int m = 0; ran && m < kRefRows; ++m) {
      std::vector<float> want(ref.begin() + static_cast<std::ptrdiff_t>(m) * N,
                              ref.begin() + static_cast<std::ptrdiff_t>(m + 1) * N);
      std::vector<float> got(base.begin() + static_cast<std::ptrdiff_t>(m) * N,
                             base.begin() + static_cast<std::ptrdiff_t>(m + 1) * N);
      if (m == 3) {
        for (float v : got) accuracy = accuracy && v == 0.0f;
        continue;
      }
      if (m == 2) {
        for (float& v : want) v *= 1e5f;
        for (float& v : got) v *= 1e5f;
      }
      const VecMatchStats stats = eval_vec_match(want, got);
      largest_rel_l2 = std::max(largest_rel_l2, stats.rel_l2);
      accuracy = accuracy && vec_match_ok(stats, 0.999999, 1e-3);
    }

    bool rows_ok = ran;
    for (int m : {33, 63, 64, 65, 100}) {
      rows_ok = rows_ok && launch(d_w, 0, m, one, false, scratch_bytes) && same(0, read(m), m);
    }
    rows_ok = rows_ok && launch(d_w, 19, 37, one, false, scratch_bytes) && same(19, read(37), 37);
    rows_ok = rows_ok && launch(d_w, 0, kRows, one, false, small_scratch) && same(0, read(kRows), kRows);

    bool dispatch_ok = ran;
    const auto dispatch = [&](int rows, bool exact_fp32, bool mmq) {
      kern::gpu::launch_dense_linear_segs_cuda(nullptr, tp, d_w, rb, N, K, d_x, ldx, nullptr, nullptr, nullptr, rows, one,
                                               false, exact_fp32, true, nullptr, false, d_scratch, scratch_bytes,
                                               false, false, false, true, false, false, false, mmq);
      return read(rows);
    };
    dispatch_ok = dispatch_ok && same(0, dispatch(kRows, false, true), kRows) &&
                  !same(0, dispatch(kRows, true, true), kRows) && !same(0, dispatch(kRows, false, false), kRows);

    bool segments_ok = ran;
    if (N >= 131) {
      constexpr int kSegRows = 45;
      std::vector<float> init(static_cast<size_t>(kSegRows) * N);
      for (size_t i = 0; i < init.size(); ++i) init[i] = 0.25f * static_cast<float>(i % 7);
      kern::gpu::OutSeg4 segs;
      segs.nseg = 3;
      const int ends[] = {N / 4 + 3, N / 2, N};
      const float scales[] = {1.0f, 0.5f, -2.0f};
      for (int s = 0; s < 3; ++s) {
        segs.end_row[s] = ends[s];
        segs.scale[s] = scales[s];
        segs.y[s] = d_y + (s == 0 ? 0 : ends[s - 1]);
        segs.ldy[s] = N;
      }
      segments_ok = segments_ok &&
                    cudaMemcpy(d_y, init.data(), init.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                    launch(d_w, 0, kSegRows, segs, true, scratch_bytes);
      const std::vector<float> sum = segments_ok ? read(kSegRows) : std::vector<float>();
      segments_ok = segments_ok && sum.size() == init.size();
      for (size_t i = 0; segments_ok && i < sum.size(); ++i) {
        const int r = static_cast<int>(i % static_cast<size_t>(N));
        volatile float product = base[i] * scales[r < ends[0] ? 0 : (r < ends[1] ? 1 : 2)];
        const float expected = init[i] + product;
        segments_ok = std::memcmp(&sum[i], &expected, sizeof(float)) == 0;
      }
    }

    // Last, because it overwrites the weights: a matrix that starts 2 bytes off any larger alignment.
    const bool align_ok = ran &&
                          cudaMemcpy(d_w + 2, hw.data(), hw.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                          launch(d_w + 2, 0, 35, one, false, scratch_bytes) && same(0, read(35), 35);

    const bool ok = accuracy && rows_ok && dispatch_ok && segments_ok && align_ok;
    if (!ok) ++failures;
    std::printf(" [%s] Q4_K Tensor Core GEMM N=%d K=%d M=33..%d: rel_l2=%.2e accuracy=%d rows=%d dispatch=%d segments=%d "
                "alignment=%d\n",
                ok ? "PASS" : "FAIL", N, K, kRows, largest_rel_l2, accuracy, rows_ok, dispatch_ok, segments_ok, align_ok);
    (void)cudaFree(d_w);
    (void)cudaFree(d_x);
    (void)cudaFree(d_y);
    (void)cudaFree(d_scratch);
  }
  return failures;
}

}  // namespace

int run_gpu_kcheck(int device) {
  int failures = 0;
  int n_devices = 0;
  const cudaError_t cnt_err = cudaGetDeviceCount(&n_devices);
  if (cnt_err != cudaSuccess || n_devices <= 0 || device < 0 || device >= n_devices) {
    std::fprintf(stderr, "[FAIL] CUDA device %d unavailable (err=%d, count=%d%s)\n",
                 device, static_cast<int>(cnt_err), n_devices,
                 (std::getenv("VX_REQUIRE_GPU") && std::atoi(std::getenv("VX_REQUIRE_GPU")) != 0)
                     ? ", VX_REQUIRE_GPU=1"
                     : "");
    return 1;
  }
  if (cudaSetDevice(device) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaSetDevice(%d) failed\n", device);
    return 1;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaGetDeviceProperties(%d) failed\n", device);
    return 1;
  }
  std::printf("================================================================================\n");
  std::printf(" CUDAXceed Dense Hardware & Kernel Verification (`vx dense kcheck`)\n");
  std::printf(" Device %d: %s (sm_%d%d, %zu MiB VRAM, AVX2=%s)\n",
              device, prop.name, prop.major, prop.minor,
              prop.totalGlobalMem / (1024 * 1024),
              kern::cpu::host_has_avx2_fma() ? "ON" : "OFF");
  std::printf("================================================================================\n");

  auto run_xq_v22_suite = [&]() {
    const int N_xq = 256;
    const int K_xq = 512;
    const int M_xq = 64;
    const int nb_xq = K_xq / 128;
    std::mt19937 xrng(20261227u);
    std::normal_distribution<float> xnd(0.0f, 0.35f);
    std::vector<float> h_w(static_cast<size_t>(N_xq) * K_xq);
    std::vector<float> h_x(static_cast<size_t>(M_xq) * K_xq);
    for (float& v : h_w) v = xnd(xrng);
    for (float& v : h_x) v = xnd(xrng);

    float* d_xx = nullptr; float* d_xxrot = nullptr; __half* d_xxf16 = nullptr;
    kern::gpu::FitqAct128* d_xxq = nullptr;
    float* d_xy_ex = nullptr; float* d_xy_1 = nullptr; float* d_xy_16 = nullptr; float* d_xy_64 = nullptr;
    void* d_xscr = nullptr;
    const size_t xscr_b = static_cast<size_t>(N_xq) * K_xq * sizeof(__half);
    (void)cudaMalloc(&d_xx, h_x.size() * sizeof(float));
    (void)cudaMalloc(&d_xxrot, h_x.size() * sizeof(float));
    (void)cudaMalloc(&d_xxf16, h_x.size() * sizeof(__half));
    (void)cudaMalloc(&d_xxq, static_cast<size_t>(M_xq) * nb_xq * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&d_xy_ex, static_cast<size_t>(M_xq) * N_xq * sizeof(float));
    (void)cudaMalloc(&d_xy_1, static_cast<size_t>(N_xq) * sizeof(float));
    (void)cudaMalloc(&d_xy_16, static_cast<size_t>(16) * N_xq * sizeof(float));
    (void)cudaMalloc(&d_xy_64, static_cast<size_t>(M_xq) * N_xq * sizeof(float));
    (void)cudaMalloc(&d_xscr, xscr_b);
    (void)cudaMemcpy(d_xx, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, d_xx, K_xq, M_xq, K_xq, d_xxq, d_xxrot, nullptr, d_xxf16, false, false);

    const uint32_t xq_types[] = {
        static_cast<uint32_t>(vx::GgmlType::VXQ_T4F),
        static_cast<uint32_t>(vx::GgmlType::ATXQ_T3P5),
        static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F),
        static_cast<uint32_t>(vx::GgmlType::TXQ_T2),
        static_cast<uint32_t>(vx::GgmlType::TXQ_T3),
    };
    for (uint32_t tp : xq_types) {
      const size_t rb = vx::quant::row_bytes(tp, K_xq);
      std::vector<uint8_t> h_q(static_cast<size_t>(N_xq) * rb);
      std::vector<uint8_t> h_sp(static_cast<size_t>(N_xq) * rb);
      std::vector<float> h_rs;
      double sqnr = 0.0;
      int rc = 0;
      if (vx::ggml_is_txq(tp)) {
        h_rs.assign(N_xq, 1.0f);
        rc = xq_v22_encode_txq_f32(device, static_cast<int>(tp), h_w.data(), N_xq, K_xq, h_q.data(), h_rs.data(), &sqnr);
        h_sp = h_q;
      } else {
        rc = xq_v22_encode_trellis128_f32(device, static_cast<int>(tp), h_w.data(),
                                          (static_cast<int64_t>(N_xq) * K_xq) / 128, h_q.data(), &sqnr);
        const std::pair<const uint8_t*, int> one{h_q.data(), N_xq};
        if (vx::ggml_is_vxq2(tp)) {
          kern::xq_gpu::pack_vxq2_concat_qp(tp, std::span<const std::pair<const uint8_t*, int>>(&one, 1), rb, h_sp.data(), nb_xq);
        } else {
          kern::xq_gpu::pack_atxq_concat_aligned(tp, std::span<const std::pair<const uint8_t*, int>>(&one, 1), rb, h_sp.data(), nb_xq);
        }
      }
      std::vector<float> ref_y(static_cast<size_t>(M_xq) * N_xq, 0.0f);
      std::vector<float> w_row(K_xq);
      for (int r = 0; r < N_xq; ++r) {
        if (vx::ggml_is_txq(tp)) {
          vx::quant::dequant_txq_row(tp, h_q.data(), h_rs[r], K_xq, r, w_row.data());
        } else {
          vx::quant::dequant_row(tp, h_q.data() + static_cast<size_t>(r) * rb, K_xq, w_row.data());
        }
        for (int m = 0; m < M_xq; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_xq; ++k) acc += static_cast<double>(w_row[k]) * h_x[static_cast<size_t>(m) * K_xq + k];
          ref_y[static_cast<size_t>(m) * N_xq + r] = static_cast<float>(acc);
        }
      }
      uint8_t* d_wsp = nullptr; float* d_rs = nullptr;
      (void)cudaMalloc(&d_wsp, h_sp.size());
      (void)cudaMemcpy(d_wsp, h_sp.data(), h_sp.size(), cudaMemcpyHostToDevice);
      if (!h_rs.empty()) {
        (void)cudaMalloc(&d_rs, h_rs.size() * sizeof(float));
        (void)cudaMemcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(float), cudaMemcpyHostToDevice);
      }
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_wsp, rb, N_xq, K_xq, d_xx, K_xq, d_xxq, d_xxrot, nullptr,
                                          M_xq, d_xy_ex, N_xq, false, /*exact_fp32=*/true, false, d_xxf16, false, d_xscr, xscr_b, true, false, 1.0f, false, false, d_rs);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_wsp, rb, N_xq, K_xq, d_xx, K_xq, d_xxq, d_xxrot, nullptr,
                                          1, d_xy_1, N_xq, false, false, true, d_xxf16, false, d_xscr, xscr_b, true, false, 1.0f, false, false, d_rs);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_wsp, rb, N_xq, K_xq, d_xx, K_xq, d_xxq, d_xxrot, nullptr,
                                          16, d_xy_16, N_xq, false, false, true, d_xxf16, false, d_xscr, xscr_b, true, false, 1.0f, false, false, d_rs);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_wsp, rb, N_xq, K_xq, d_xx, K_xq, d_xxq, d_xxrot, nullptr,
                                          M_xq, d_xy_64, N_xq, false, false, true, d_xxf16, false, d_xscr, xscr_b, true, false, 1.0f, false, false, d_rs);
      const cudaError_t sync_err = cudaDeviceSynchronize();
      std::vector<float> hy_ex(ref_y.size()), hy_1(N_xq), hy_16(16 * N_xq), hy_64(ref_y.size());
      (void)cudaMemcpy(hy_ex.data(), d_xy_ex, hy_ex.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hy_1.data(), d_xy_1, hy_1.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hy_16.data(), d_xy_16, hy_16.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hy_64.data(), d_xy_64, hy_64.size() * sizeof(float), cudaMemcpyDeviceToHost);

      auto rel_l2 = [](const float* a, const float* b, size_t n) -> double {
        double e = 0.0, s = 0.0;
        for (size_t i = 0; i < n; ++i) {
          const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
          e += d * d; s += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(e / std::max(s, 1e-30));
      };
      const double e_ex = rel_l2(hy_ex.data(), ref_y.data(), ref_y.size());
      const double e_1  = rel_l2(hy_1.data(),  ref_y.data(), N_xq);
      const double e_16 = rel_l2(hy_16.data(), ref_y.data(), 16 * N_xq);
      const double e_64 = rel_l2(hy_64.data(), ref_y.data(), ref_y.size());
      const bool ok_xq = (sync_err == cudaSuccess) && (rc == 0) && (e_ex < 1e-5) && (e_1 < 1.5e-2) && (e_16 < 1.5e-2) && (e_64 < 1.5e-2);
      if (!ok_xq) ++failures;
      std::printf(" [%s] XQ-v2.2 %-9s (SQNR=%5.2f dB): exact=%.1e, M1=%.2e, M16=%.2e, M64=%.2e (cuda=%d)\n",
                  ok_xq ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                  sqnr, e_ex, e_1, e_16, e_64, static_cast<int>(sync_err));
      std::fflush(stdout);
      (void)cudaFree(d_wsp);
      if (d_rs) (void)cudaFree(d_rs);
    }
    (void)cudaFree(d_xx); (void)cudaFree(d_xxrot); (void)cudaFree(d_xxf16);
    (void)cudaFree(d_xxq); (void)cudaFree(d_xy_ex); (void)cudaFree(d_xy_1);
    (void)cudaFree(d_xy_16); (void)cudaFree(d_xy_64); (void)cudaFree(d_xscr);

    const uint32_t e2e_types[] = {
        static_cast<uint32_t>(vx::GgmlType::VXQ_T4F),
        static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F),
        static_cast<uint32_t>(vx::GgmlType::TXQ_T3),
        static_cast<uint32_t>(vx::GgmlType::TXQ_T2),
    };
    for (uint32_t tp : e2e_types) {
      auto rw = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256, tp, /*swa=*/16, true);
      if (vx::ggml_is_txq(tp)) {
        rw.token_embd.type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
        rw.token_embd.row_scales.clear();
        const size_t qrb = vx::quant::row_bytes(rw.token_embd.type, rw.spec.n_embd);
        rw.token_embd.owned.assign(static_cast<size_t>(rw.spec.n_vocab) * qrb, 0u);
        std::mt19937 er(777u);
        std::normal_distribution<float> end(0.0f, 0.05f);
        std::vector<float> erow(rw.spec.n_embd);
        for (int v = 0; v < rw.spec.n_vocab; ++v) {
          for (float& x : erow) x = end(er);
          vx::quant::quantize_row_q8_0(erow.data(), rw.spec.n_embd, rw.token_embd.owned.data() + static_cast<size_t>(v) * qrb);
        }
        rw.spec.embd_type = rw.token_embd.type;
        rw.spec.bytes_embd = rw.token_embd.owned.size();
      }
      plan::HardwareEnvelope hw = plan::make_preset_card("v100-16g");
      plan::PlanOptions popts;
      popts.max_context = 256;
      popts.kv_fp8_or_q8 = false;
      auto sp = plan::build_split_plan(rw.spec, hw, popts);
      engine::EngineConfig ecfg;
      ecfg.device = device;
      ecfg.max_context = 256;
      ecfg.kv_int8_override = 0;
      ecfg.exact_fp32_fitq = true;
      engine::HybridDenseEngine eng_ex(rw, sp, ecfg);
      ecfg.exact_fp32_fitq = false;
      engine::HybridDenseEngine eng(rw, sp, ecfg);
      ref::GoldenCpuReference gold(rw, 256, false);

      const std::vector<int32_t> toks = {5, 17, 42, 99, 12, 3, 64, 128};
      int exact_greedy = 0, fast_greedy = 0;
      double exact_kl = 0.0, fast_kl = 0.0;
      std::vector<float> lg_cpu(rw.spec.n_vocab), lg_ex(rw.spec.n_vocab), lg_gpu(rw.spec.n_vocab);
      for (int32_t tk : toks) {
        gold.forward_token(tk, lg_cpu.data());
        const int32_t ex_tok = eng_ex.decode_one(tk, lg_ex.data());
        const int32_t g_tok = eng.decode_one(tk, lg_gpu.data());
        const int32_t c_tok = static_cast<int32_t>(std::max_element(lg_cpu.begin(), lg_cpu.end()) - lg_cpu.begin());
        if (ex_tok == c_tok) ++exact_greedy;
        if (g_tok == c_tok) ++fast_greedy;
        exact_kl = std::max(exact_kl, kl_divergence_logits(lg_cpu.data(), lg_ex.data(), rw.spec.n_vocab));
        fast_kl  = std::max(fast_kl,  kl_divergence_logits(lg_cpu.data(), lg_gpu.data(), rw.spec.n_vocab));
      }
      eng.reset_kv();
      std::vector<float> lg_pf(rw.spec.n_vocab);
      const int32_t pf_tok = eng.prefill(toks, lg_pf.data());
      const double pf_kl = kl_divergence_logits(lg_cpu.data(), lg_pf.data(), rw.spec.n_vocab);
      const double pf_dec_kl = kl_divergence_logits(lg_gpu.data(), lg_pf.data(), rw.spec.n_vocab);
      const int32_t dec_tok = static_cast<int32_t>(std::max_element(lg_gpu.begin(), lg_gpu.end()) - lg_gpu.begin());
      const bool ok_e2e = (exact_greedy == static_cast<int>(toks.size())) && (exact_kl < 1e-6) &&
                          (fast_kl < 5e-4) && (pf_kl < 5e-4) && (pf_dec_kl < 1e-4) &&
                          (pf_tok == dec_tok || pf_dec_kl < 5e-6);
      if (!ok_e2e) ++failures;
      std::printf(" [%s] XQ-v2.2 End-to-End 2L Dense (%s): exact=%d/%zu (KL=%.1e), fast=%d/%zu (KL=%.2e, pf_KL=%.2e, pf_dec_KL=%.2e, pf=%d/dec=%d)\n",
                  ok_e2e ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                  exact_greedy, toks.size(), exact_kl, fast_greedy, toks.size(), fast_kl, pf_kl, pf_dec_kl, pf_tok, dec_tok);
      std::fflush(stdout);
    }
    // Unaligned output rows (`n_vocab = 259`, `259 % 8 != 0`) regression gate for VXQ/ATXQ FP32 fallback allocation!
    for (uint32_t tp : {static_cast<uint32_t>(vx::GgmlType::VXQ_T4F), static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F)}) {
      auto rw = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/1, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/259, tp, /*swa=*/16, true);
      plan::HardwareEnvelope hw = plan::make_preset_card("v100-16g");
      plan::PlanOptions popts;
      popts.max_context = 64;
      popts.kv_fp8_or_q8 = false;
      auto sp = plan::build_split_plan(rw.spec, hw, popts);
      engine::EngineConfig ecfg;
      ecfg.device = device;
      ecfg.max_context = 64;
      ecfg.kv_int8_override = 0;
      ecfg.exact_fp32_fitq = false;
      engine::HybridDenseEngine eng(rw, sp, ecfg);
      ref::GoldenCpuReference gold(rw, 64, false);
      std::vector<float> lg_cpu(259), lg_gpu(259);
      gold.forward_token(7, lg_cpu.data());
      (void)eng.decode_one(7, lg_gpu.data());
      const double kl_u = kl_divergence_logits(lg_cpu.data(), lg_gpu.data(), 259);
      const bool ok_u = std::isfinite(kl_u) && (kl_u < 5e-4);
      if (!ok_u) ++failures;
      std::printf(" [%s] XQ-v2.2 Unaligned-N=259 (%s): KL=%.2e\n",
                  ok_u ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(), kl_u);
      std::fflush(stdout);
    }

    // Helper: ensure TXQ synthetic models keep token_embd in Q8_0 (matching GGUF converter policy)
    auto fix_txq_embd = [](ref::RawDenseWeights& rw) {
      if (!vx::ggml_is_txq(rw.token_embd.type)) return;
      rw.token_embd.type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
      rw.token_embd.row_scales.clear();
      const size_t qrb = vx::quant::row_bytes(rw.token_embd.type, rw.spec.n_embd);
      rw.token_embd.owned.assign(static_cast<size_t>(rw.spec.n_vocab) * qrb, 0u);
      std::mt19937 er(777u);
      std::normal_distribution<float> end(0.0f, 0.05f);
      std::vector<float> erow(rw.spec.n_embd);
      for (int v = 0; v < rw.spec.n_vocab; ++v) {
        for (float& x : erow) x = end(er);
        vx::quant::quantize_row_q8_0(erow.data(), rw.spec.n_embd, rw.token_embd.owned.data() + static_cast<size_t>(v) * qrb);
      }
      rw.spec.embd_type = rw.token_embd.type;
      rw.spec.bytes_embd = rw.token_embd.owned.size();
    };

    // P1-1 Regression: Aligned VXQ_T4F M=64 Prefill E2E (covers cuBLAS-disabled & Volta M>=64 fallback!)
    {
      auto rw = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256,
                                                      static_cast<uint32_t>(vx::GgmlType::VXQ_T4F), /*swa=*/32, true);
      plan::HardwareEnvelope hw = plan::make_preset_card("v100-16g");
      plan::PlanOptions popts;
      popts.max_context = 128;
      popts.kv_fp8_or_q8 = false;
      auto sp = plan::build_split_plan(rw.spec, hw, popts);
      engine::EngineConfig ecfg;
      ecfg.device = device;
      ecfg.max_context = 128;
      ecfg.kv_int8_override = 0;
      ecfg.exact_fp32_fitq = false;
      engine::HybridDenseEngine eng(rw, sp, ecfg);
      ref::GoldenCpuReference gold(rw, 128, false);
      std::vector<int32_t> ptoks(64);
      for (int i = 0; i < 64; ++i) ptoks[static_cast<size_t>(i)] = (i * 17 + 5) % 256;
      std::vector<float> lg_cpu(256), lg_pf(256);
      for (int32_t tk : ptoks) gold.forward_token(tk, lg_cpu.data());
      (void)eng.prefill(ptoks, lg_pf.data());
      const double kl_m64 = kl_divergence_logits(lg_cpu.data(), lg_pf.data(), 256);
      const bool ok_m64 = std::isfinite(kl_m64) && (kl_m64 < 5e-4);
      if (!ok_m64) ++failures;
      std::printf(" [%s] XQ-v2.2 P1-1 Aligned M=64 Prefill (VXQ_T4F): KL=%.2e\n",
                  ok_m64 ? "PASS" : "FAIL", kl_m64);
      std::fflush(stdout);
    }

    // P1-3 Regression: LayerNorm + Homogeneous ATXQ_T4F + VRAM/DMA FFN Split (both VRAM+DMA & DMA-only!)
    for (int vram_blks : {2, 0}) {
      auto rw = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256,
                                                      static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F), /*swa=*/16, true);
      rw.spec.norm_kind = model::NormKind::LayerNorm;
      plan::HardwareEnvelope hw = plan::make_preset_card("rtx3060-12g");
      plan::PlanOptions popts;
      popts.max_context = 128;
      popts.kv_fp8_or_q8 = false;
      auto sp = plan::build_split_plan(rw.spec, hw, popts);
      for (auto& lp : sp.layers) {
        lp.vram_ffn_blocks128 = vram_blks;
        lp.dma_ffn_blocks128 = 4 - vram_blks;
        lp.cpu_ffn_blocks128 = 0;
        lp.vram_neurons_override = -1;
        lp.dma_neurons_override = -1;
        lp.cpu_neurons_override = -1;
      }
      sp.host_pinned_dma_bytes = 1024ull * 1024;
      sp.host_avx2_ram_bytes = 0;
      engine::EngineConfig ecfg;
      ecfg.device = device;
      ecfg.max_context = 128;
      ecfg.kv_int8_override = 0;
      ecfg.exact_fp32_fitq = false;
      engine::HybridDenseEngine eng(rw, sp, ecfg);
      ref::GoldenCpuReference gold(rw, 128, false);
      const std::vector<int32_t> toks = {9, 21, 55, 104, 17, 63};
      double max_kl = 0.0;
      std::vector<float> lg_cpu(256), lg_gpu(256), lg_pf(256);
      for (int32_t tk : toks) {
        gold.forward_token(tk, lg_cpu.data());
        (void)eng.decode_one(tk, lg_gpu.data());
        max_kl = std::max(max_kl, kl_divergence_logits(lg_cpu.data(), lg_gpu.data(), 256));
      }
      eng.reset_kv();
      (void)eng.prefill(toks, lg_pf.data());
      const double pf_kl = kl_divergence_logits(lg_cpu.data(), lg_pf.data(), 256);
      const bool ok_ln = std::isfinite(max_kl) && std::isfinite(pf_kl) && (max_kl < 5e-4) && (pf_kl < 5e-4);
      if (!ok_ln) ++failures;
      std::printf(" [%s] XQ-v2.2 P1-3 LayerNorm DMA-Split (ATXQ_T4F, vram=%d/dma=%d): dec_KL=%.2e, pf_KL=%.2e\n",
                  ok_ln ? "PASS" : "FAIL", vram_blks * 128, (4 - vram_blks) * 128, max_kl, pf_kl);
      std::fflush(stdout);
    }

    // 3-Way Hybrid (VRAM + PCIe DMA + Dual-NUMA CPU AVX2) E2E for VXQ_T4F, ATXQ_T4F, TXQ_T3!
    for (uint32_t tp : {static_cast<uint32_t>(vx::GgmlType::VXQ_T4F),
                        static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F),
                        static_cast<uint32_t>(vx::GgmlType::TXQ_T3)}) {
      auto rw = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256, tp, /*swa=*/16, true);
      fix_txq_embd(rw);
      plan::HardwareEnvelope hw = plan::make_preset_card("rtx3060-12g");
      plan::PlanOptions popts;
      popts.max_context = 128;
      popts.kv_fp8_or_q8 = false;
      auto sp = plan::build_split_plan(rw.spec, hw, popts);
      for (auto& lp : sp.layers) {
        lp.vram_ffn_blocks128 = 1;  // 128 VRAM
        lp.dma_ffn_blocks128 = 1;   // 128 PCIe DMA
        lp.cpu_ffn_blocks128 = 2;   // 256 CPU AVX2!
        lp.vram_neurons_override = -1;
        lp.dma_neurons_override = -1;
        lp.cpu_neurons_override = -1;
      }
      sp.host_pinned_dma_bytes = 1024ull * 1024;
      sp.host_avx2_ram_bytes = 1024ull * 1024;
      engine::EngineConfig ecfg;
      ecfg.device = device;
      ecfg.max_context = 128;
      ecfg.cpu_threads = 4;
      ecfg.kv_int8_override = 0;
      ecfg.exact_fp32_fitq = false;
      engine::HybridDenseEngine eng(rw, sp, ecfg);
      ref::GoldenCpuReference gold(rw, 128, false);
      const std::vector<int32_t> toks = {5, 19, 41, 88, 13, 72};
      double dec_kl = 0.0;
      std::vector<float> lg_cpu(256), lg_gpu(256), lg_pf(256);
      for (int32_t tk : toks) {
        gold.forward_token(tk, lg_cpu.data());
        (void)eng.decode_one(tk, lg_gpu.data());
        dec_kl = std::max(dec_kl, kl_divergence_logits(lg_cpu.data(), lg_gpu.data(), 256));
      }
      eng.reset_kv();
      (void)eng.prefill(toks, lg_pf.data());
      const double pf_kl = kl_divergence_logits(lg_cpu.data(), lg_pf.data(), 256);
      // Verify DFlash-2 Shared XQ Head exposure & projection parity!
      const bool df_ok = eng.supports_dflash();
      const auto head = eng.shared_output_head();
      bool head_proj_ok = df_ok && (head.d_weight != nullptr) && (head.n_vocab == 256) &&
                          (!vx::ggml_is_txq(tp) || head.d_row_scales != nullptr);
      const bool ok_3w = std::isfinite(dec_kl) && std::isfinite(pf_kl) && (dec_kl < 5e-4) && (pf_kl < 5e-4) && head_proj_ok;
      if (!ok_3w) ++failures;
      std::printf(" [%s] XQ-v2.2 3-Way Hybrid VRAM+DMA+AVX2 + DFlash-Head (%s): dec_KL=%.2e, pf_KL=%.2e, dflash=%d\n",
                  ok_3w ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(), dec_kl, pf_kl, head_proj_ok ? 1 : 0);
      std::fflush(stdout);
    }

    // 2x GPU Tensor-Parallel (`TP=2` NVLink/P2P) E2E for VXQ_T4F, ATXQ_T4F, TXQ_T3!
    int n_devs = 0;
    if (cudaGetDeviceCount(&n_devs) == cudaSuccess && n_devs >= 2) {
      const int dev1 = (device == 0) ? 1 : 0;
      for (uint32_t tp : {static_cast<uint32_t>(vx::GgmlType::VXQ_T4F),
                          static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F),
                          static_cast<uint32_t>(vx::GgmlType::TXQ_T3)}) {
        auto rw = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256, tp, /*swa=*/16, true);
        fix_txq_embd(rw);
        plan::HardwareEnvelope hw = plan::make_preset_card("v100-16g");
        plan::PlanOptions popts;
        popts.max_context = 128;
        popts.kv_fp8_or_q8 = false;
        popts.parallel_pref = plan::ParallelPref::TensorParallel;
        popts.devices = {device, dev1};
        auto sp = plan::build_split_plan(rw.spec, hw, popts);
        engine::EngineConfig ecfg;
        ecfg.device = device;
        ecfg.devices = {device, dev1};
        ecfg.parallel_pref = plan::ParallelPref::TensorParallel;
        ecfg.tp_keep_full_head_on_rank0 = true;
        ecfg.max_context = 128;
        ecfg.kv_int8_override = 0;
        ecfg.exact_fp32_fitq = false;
        engine::HybridDenseEngine eng(rw, sp, ecfg);
        ref::GoldenCpuReference gold(rw, 128, false);
        const std::vector<int32_t> toks = {5, 17, 42, 99, 12, 3, 64, 128};
        double dec_kl = 0.0;
        std::vector<float> lg_cpu(256), lg_tp2(256), lg_pf(256);
        for (int32_t tk : toks) {
          gold.forward_token(tk, lg_cpu.data());
          (void)eng.decode_one(tk, lg_tp2.data());
          dec_kl = std::max(dec_kl, kl_divergence_logits(lg_cpu.data(), lg_tp2.data(), 256));
        }
        eng.reset_kv();
        (void)eng.prefill(toks, lg_pf.data());
        const double pf_kl = kl_divergence_logits(lg_cpu.data(), lg_pf.data(), 256);
        const auto h0 = eng.shared_output_head();
        const bool ok_tp2 = (eng.tp_world() == 2) && eng.supports_dflash() && (h0.d_weight != nullptr) &&
                            (!vx::ggml_is_txq(tp) || h0.d_row_scales != nullptr) &&
                            std::isfinite(dec_kl) && std::isfinite(pf_kl) && (dec_kl < 5e-4) && (pf_kl < 5e-4);
        if (!ok_tp2) ++failures;
        std::printf(" [%s] XQ-v2.2 2-GPU TP=2 NVLink (%s, link=%s): dec_KL=%.2e, pf_KL=%.2e\n",
                    ok_tp2 ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                    eng.tp_link_label().c_str(), dec_kl, pf_kl);
        std::fflush(stdout);
      }
    }

    // XQ v4.0 Regression 1: Zero-barrier 4-warp M=1 dp4a.u32.s32 (`N = 9216 > 8192`) exact parity vs FP32!
    for (uint32_t tp : {static_cast<uint32_t>(vx::GgmlType::VXQ_T2),
                        static_cast<uint32_t>(vx::GgmlType::VXQ_T4F),
                        static_cast<uint32_t>(vx::GgmlType::ATXQ_T2),
                        static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F)}) {
      constexpr int N4 = 9216, K4 = 512, nb4 = K4 / 128;
      std::mt19937 r4(20261229u + tp);
      std::normal_distribution<float> n4(0.0f, 0.05f);
      std::vector<float> hw4(static_cast<size_t>(N4) * K4), hx4(K4);
      for (float& v : hw4) v = n4(r4);
      for (float& v : hx4) v = n4(r4) * 8.0f;
      const size_t rb4 = vx::quant::row_bytes(tp, K4);
      std::vector<uint8_t> hq4(static_cast<size_t>(N4) * rb4), hsp4(static_cast<size_t>(N4) * rb4);
      double sqnr4 = 0.0;
      const int rc4 = xq_v22_encode_trellis128_f32(
          device, static_cast<int>(tp), hw4.data(), (static_cast<int64_t>(N4) * K4) / 128, hq4.data(), &sqnr4);
      const std::pair<const uint8_t*, int> one4{hq4.data(), N4};
      if (vx::ggml_is_vxq2(tp)) {
        kern::xq_gpu::pack_vxq2_concat_qp(tp, std::span<const std::pair<const uint8_t*, int>>(&one4, 1), rb4, hsp4.data(), nb4);
      } else {
        kern::xq_gpu::pack_atxq_concat_aligned(tp, std::span<const std::pair<const uint8_t*, int>>(&one4, 1), rb4, hsp4.data(), nb4);
      }
      uint8_t* dw4 = nullptr;
      float *dx4 = nullptr, *dxr4 = nullptr, *dy_ex4 = nullptr, *dy_m14 = nullptr;
      kern::gpu::FitqAct128* dxq4 = nullptr;
      (void)cudaMalloc(&dw4, hsp4.size());
      (void)cudaMalloc(&dx4, K4 * sizeof(float));
      (void)cudaMalloc(&dxr4, K4 * sizeof(float));
      (void)cudaMalloc(&dxq4, nb4 * sizeof(kern::gpu::FitqAct128));
      (void)cudaMalloc(&dy_ex4, N4 * sizeof(float));
      (void)cudaMalloc(&dy_m14, N4 * sizeof(float));
      (void)cudaMemcpy(dw4, hsp4.data(), hsp4.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dx4, hx4.data(), K4 * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_quantize_fitq_act(nullptr, dx4, K4, 1, K4, dxq4, dxr4, nullptr, nullptr, false, false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw4, rb4, N4, K4, dx4, K4, dxq4, dxr4, nullptr,
                                          1, dy_ex4, N4, false, /*exact_fp32=*/true, false, nullptr, false, nullptr, 0, true);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw4, rb4, N4, K4, dx4, K4, dxq4, dxr4, nullptr,
                                          1, dy_m14, N4, false, /*exact_fp32=*/false, true, nullptr, false, nullptr, 0, true);
      const cudaError_t se4 = cudaDeviceSynchronize();
      std::vector<float> hy_ex4(N4), hy_m14(N4);
      (void)cudaMemcpy(hy_ex4.data(), dy_ex4, N4 * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hy_m14.data(), dy_m14, N4 * sizeof(float), cudaMemcpyDeviceToHost);
      double e4 = 0.0, s4 = 0.0;
      for (int i = 0; i < N4; ++i) {
        const double d = static_cast<double>(hy_m14[i]) - static_cast<double>(hy_ex4[i]);
        e4 += d * d; s4 += static_cast<double>(hy_ex4[i]) * static_cast<double>(hy_ex4[i]);
      }
      const double rel4 = std::sqrt(e4 / std::max(s4, 1e-30));
      const bool ok4 = (rc4 == 0) && (se4 == cudaSuccess) && std::isfinite(rel4) && (rel4 < 1.5e-2);
      if (!ok4) ++failures;
      std::printf(" [%s] XQ-v4.0 4-Warp Zero-Barrier M=1 N=%d (%s): rel_l2=%.2e (cuda=%d)\n",
                  ok4 ? "PASS" : "FAIL", N4, std::string(vx::ggml_type_name(tp)).c_str(), rel4, static_cast<int>(se4));
      std::fflush(stdout);
      (void)cudaFree(dw4); (void)cudaFree(dx4); (void)cudaFree(dxr4);
      (void)cudaFree(dxq4); (void)cudaFree(dy_ex4); (void)cudaFree(dy_m14);
    }

    // XQ v4.0 Regression 2: 1-Launch 32-Warp Fused FlashAttn+Rot128+FitqAct128 (`KV_INT8` + `KV_FP16`) vs Unfused!
    for (const bool kv_i8 : {false, true}) {
      constexpr int n_head = 8, n_hkv = 2, hd = 128, prefix = 128, q_dim = n_head * hd, kv_dim = n_hkv * hd;
      std::mt19937 rfa(20261230u + (kv_i8 ? 1u : 0u));
      std::normal_distribution<float> nfa(0.0f, 0.5f);
      std::vector<float> hq(q_dim);
      for (float& v : hq) v = nfa(rfa);
      float *dq = nullptr, *dout_ref = nullptr, *dout_fus = nullptr;
      kern::gpu::FitqAct128 *dxq_ref = nullptr, *dxq_fus = nullptr;
      (void)cudaMalloc(&dq, q_dim * sizeof(float));
      (void)cudaMalloc(&dout_ref, q_dim * sizeof(float));
      (void)cudaMalloc(&dout_fus, q_dim * sizeof(float));
      (void)cudaMalloc(&dxq_ref, n_head * sizeof(kern::gpu::FitqAct128));
      (void)cudaMalloc(&dxq_fus, n_head * sizeof(kern::gpu::FitqAct128));
      (void)cudaMemcpy(dq, hq.data(), q_dim * sizeof(float), cudaMemcpyHostToDevice);
      void *dk = nullptr, *dv = nullptr;
      __half *dks = nullptr, *dvs = nullptr;
      if (kv_i8) {
        std::vector<int8_t> hk((prefix + 1) * kv_dim), hv((prefix + 1) * kv_dim);
        std::vector<__half> hks((prefix + 1) * n_hkv), hvs((prefix + 1) * n_hkv);
        std::uniform_int_distribution<int> id(-127, 127);
        for (auto& v : hk) v = static_cast<int8_t>(id(rfa));
        for (auto& v : hv) v = static_cast<int8_t>(id(rfa));
        for (auto& v : hks) v = __float2half(0.02f);
        for (auto& v : hvs) v = __float2half(0.02f);
        (void)cudaMalloc(&dk, hk.size()); (void)cudaMalloc(&dv, hv.size());
        (void)cudaMalloc(&dks, hks.size() * sizeof(__half)); (void)cudaMalloc(&dvs, hvs.size() * sizeof(__half));
        (void)cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dks, hks.data(), hks.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dvs, hvs.data(), hvs.size() * sizeof(__half), cudaMemcpyHostToDevice);
        kern::gpu::launch_flash_attention<true>(nullptr, dq, dk, dv, 1, prefix, n_head, n_hkv, hd,
                                                1.0f / std::sqrt(128.0f), 0.0f, false, 0, prefix + 1,
                                                nullptr, nullptr, nullptr, dout_ref, dks, dvs, nullptr, nullptr, nullptr);
        kern::gpu::launch_quantize_fitq_act(nullptr, dout_ref, q_dim, 1, q_dim, dxq_ref, nullptr, nullptr, nullptr, false, false);
        kern::gpu::launch_flash_attention_d128_rot128_m1<true>(
            nullptr, dq, dk, dv, prefix, n_head, n_hkv, 1.0f / std::sqrt(128.0f), 0.0f, false, 0, prefix + 1,
            nullptr, nullptr, nullptr, dout_fus, dks, dvs, nullptr, nullptr, dxq_fus, nullptr, nullptr, nullptr, false, false);
      } else {
        std::vector<__half> hk((prefix + 1) * kv_dim), hv((prefix + 1) * kv_dim);
        for (auto& v : hk) v = __float2half(nfa(rfa));
        for (auto& v : hv) v = __float2half(nfa(rfa));
        (void)cudaMalloc(&dk, hk.size() * sizeof(__half)); (void)cudaMalloc(&dv, hv.size() * sizeof(__half));
        (void)cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dv, hv.data(), hv.size() * sizeof(__half), cudaMemcpyHostToDevice);
        kern::gpu::launch_flash_attention<false>(nullptr, dq, dk, dv, 1, prefix, n_head, n_hkv, hd,
                                                 1.0f / std::sqrt(128.0f), 0.0f, false, 0, prefix + 1,
                                                 nullptr, nullptr, nullptr, dout_ref, nullptr, nullptr, nullptr, nullptr, nullptr);
        kern::gpu::launch_quantize_fitq_act(nullptr, dout_ref, q_dim, 1, q_dim, dxq_ref, nullptr, nullptr, nullptr, false, false);
        kern::gpu::launch_flash_attention_d128_rot128_m1<false>(
            nullptr, dq, dk, dv, prefix, n_head, n_hkv, 1.0f / std::sqrt(128.0f), 0.0f, false, 0, prefix + 1,
            nullptr, nullptr, nullptr, dout_fus, nullptr, nullptr, nullptr, nullptr, dxq_fus, nullptr, nullptr, nullptr, false, false);
      }
      const cudaError_t se_fa = cudaDeviceSynchronize();
      std::vector<float> ho_ref(q_dim), ho_fus(q_dim);
      std::vector<kern::gpu::FitqAct128> hxq_ref(n_head), hxq_fus(n_head);
      (void)cudaMemcpy(ho_ref.data(), dout_ref, q_dim * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(ho_fus.data(), dout_fus, q_dim * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hxq_ref.data(), dxq_ref, n_head * sizeof(kern::gpu::FitqAct128), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hxq_fus.data(), dxq_fus, n_head * sizeof(kern::gpu::FitqAct128), cudaMemcpyDeviceToHost);
      float max_od = 0.0f, max_sd = 0.0f;
      int max_qd = 0;
      bool all_fin = true;
      for (int i = 0; i < q_dim; ++i) {
        if (!std::isfinite(ho_ref[i]) || !std::isfinite(ho_fus[i])) all_fin = false;
        max_od = std::max(max_od, std::fabs(ho_ref[i] - ho_fus[i]));
      }
      for (int h = 0; h < n_head; ++h) {
        if (!std::isfinite(hxq_ref[h].scale) || !std::isfinite(hxq_fus[h].scale)) all_fin = false;
        max_sd = std::max(max_sd, std::fabs(hxq_ref[h].scale - hxq_fus[h].scale) / std::max(hxq_ref[h].scale, 1e-8f));
        const auto* qr = reinterpret_cast<const int8_t*>(hxq_ref[h].qs);
        const auto* qf = reinterpret_cast<const int8_t*>(hxq_fus[h].qs);
        for (int j = 0; j < 128; ++j) max_qd = std::max(max_qd, std::abs(int(qr[j]) - int(qf[j])));
      }
      const bool ok_fa = (se_fa == cudaSuccess) && all_fin && (max_od < 1e-5f) && (max_sd < 1e-4f) && (max_qd <= 1);
      if (!ok_fa) ++failures;
      std::printf(" [%s] XQ-v4.0 Fused FA+Rot128 M=1 (%s): max_out=%.1e, max_sc_rel=%.1e, max_q_diff=%d (cuda=%d)\n",
                  ok_fa ? "PASS" : "FAIL", kv_i8 ? "KV_INT8" : "KV_FP16", max_od, max_sd, max_qd, static_cast<int>(se_fa));
      std::fflush(stdout);
      (void)cudaFree(dq); (void)cudaFree(dout_ref); (void)cudaFree(dout_fus);
      (void)cudaFree(dxq_ref); (void)cudaFree(dxq_fus); (void)cudaFree(dk); (void)cudaFree(dv);
      if (dks) (void)cudaFree(dks);
      if (dvs) (void)cudaFree(dvs);
    }

    // XQ v4.0 Regression 3: 144-Block Engine-Fused 4-Tier Mixed-Precision E2E (`QKV=T2, Wo=T3, GateUp=T2, Down=T2.5`)!
    for (const bool kv_i8 : {false, true}) {
      auto rw = ref::make_synthetic_muse_glimmer_fitq(
          /*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256,
          static_cast<uint32_t>(vx::GgmlType::VXQ_T2), /*swa=*/16, true);
      auto rw_t3 = ref::make_synthetic_muse_glimmer_fitq(
          /*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256,
          static_cast<uint32_t>(vx::GgmlType::VXQ_T3), /*swa=*/16, true);
      auto rw_t25 = ref::make_synthetic_muse_glimmer_fitq(
          /*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256,
          static_cast<uint32_t>(vx::GgmlType::VXQ_T2P5), /*swa=*/16, true);
      for (int l = 0; l < 2; ++l) {
        rw.spec.layers[l].has_attn_gate = false;
        rw.layers[l].wo = std::move(rw_t3.layers[l].wo);
        rw.layers[l].ffn_down = std::move(rw_t25.layers[l].ffn_down);
        rw.spec.layers[l].wo_type = rw.layers[l].wo.type;
        rw.spec.layers[l].ffn_down_type = rw.layers[l].ffn_down.type;
      }
      plan::HardwareEnvelope hw = plan::make_preset_card("v100-16g");
      plan::PlanOptions popts;
      popts.max_context = 128;
      popts.kv_fp8_or_q8 = kv_i8;
      auto sp = plan::build_split_plan(rw.spec, hw, popts);
      engine::EngineConfig ecfg;
      ecfg.device = device;
      ecfg.max_context = 128;
      ecfg.kv_int8_override = kv_i8 ? 1 : 0;
      ecfg.exact_fp32_fitq = false;
      engine::HybridDenseEngine eng(rw, sp, ecfg);
      ref::GoldenCpuReference gold(rw, 128, kv_i8);
      const std::vector<int32_t> toks = {5, 17, 42, 99, 12, 3, 64, 128};
      double dec_kl = 0.0;
      bool all_lg_fin = true;
      std::vector<float> lg_cpu(256), lg_gpu(256), lg_pf(256);
      for (int32_t tk : toks) {
        gold.forward_token(tk, lg_cpu.data());
        (void)eng.decode_one(tk, lg_gpu.data());
        for (float v : lg_gpu) if (!std::isfinite(v)) all_lg_fin = false;
        dec_kl = std::max(dec_kl, kl_divergence_logits(lg_cpu.data(), lg_gpu.data(), 256));
      }
      eng.reset_kv();
      (void)eng.prefill(toks, lg_pf.data());
      for (float v : lg_pf) if (!std::isfinite(v)) all_lg_fin = false;
      const double pf_kl = kl_divergence_logits(lg_cpu.data(), lg_pf.data(), 256);
      const bool ok_144 = all_lg_fin && std::isfinite(dec_kl) && std::isfinite(pf_kl) && (dec_kl < 5e-4) && (pf_kl < 5e-4);
      if (!ok_144) ++failures;
      std::printf(" [%s] XQ-v4.0 144-Group Mixed-VXQ Fused E2E (%s, QKV=T2/Wo=T3/GU=T2/Dn=T2.5): dec_KL=%.2e, pf_KL=%.2e\n",
                  ok_144 ? "PASS" : "FAIL", kv_i8 ? "KV_INT8" : "KV_FP16", dec_kl, pf_kl);
      std::fflush(stdout);
    }

    // ---- Test 6: VXQ_T2 M=64 Prefill Parity (exercises sm_75+ direct INT8 IMMA `k_atxq_imma_gemm<IS_VXQ=true>`!) ----
    {
      auto rw = ref::make_synthetic_muse_glimmer_fitq(
          /*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256,
          static_cast<uint32_t>(vx::GgmlType::VXQ_T2), /*swa=*/32, true);
      for (int l = 0; l < 2; ++l) rw.spec.layers[l].has_attn_gate = false;
      plan::HardwareEnvelope hw = plan::make_preset_card("v100-16g");
      plan::PlanOptions popts;
      popts.max_context = 128;
      popts.kv_fp8_or_q8 = true;
      auto sp = plan::build_split_plan(rw.spec, hw, popts);
      engine::EngineConfig ecfg;
      ecfg.device = device;
      ecfg.max_context = 128;
      ecfg.kv_int8_override = 1;
      ecfg.exact_fp32_fitq = false;
      engine::HybridDenseEngine eng(rw, sp, ecfg);
      ref::GoldenCpuReference gold(rw, 128, true);
      std::vector<int32_t> toks(64);
      for (int i = 0; i < 64; ++i) toks[static_cast<size_t>(i)] = (i * 17 + 5) % 256;
      std::vector<float> lg_cpu(256), lg_pf(256);
      for (int32_t tk : toks) gold.forward_token(tk, lg_cpu.data());
      (void)eng.prefill(toks, lg_pf.data());
      bool fin = true;
      for (float v : lg_pf) if (!std::isfinite(v)) fin = false;
      const double kl = kl_divergence_logits(lg_cpu.data(), lg_pf.data(), 256);
      const bool ok_pf = fin && std::isfinite(kl) && (kl < 5e-4);
      if (!ok_pf) ++failures;
      std::printf(" [%s] VXQ_T2 M=64 Prefill Parity (sm_75+ INT8 IMMA / sm_70 WMMA): pf_KL=%.2e\n",
                  ok_pf ? "PASS" : "FAIL", kl);
      std::fflush(stdout);
    }

    // ---- Test 7: XQ-KV v2 (2/3/4-bit) GPU==CPU Bit-Exact Kernel Parity ----
    for (const int bits : {4, 3, 2}) {
      constexpr int kM = 40;
      constexpr int kNh = 12;
      constexpr int kNhkv = 6;
      const int code_b = kern::gpu::xq_kv2_code_bytes_128(bits);
      std::mt19937 krng(20261229u + static_cast<unsigned>(bits) * 97u);
      std::normal_distribution<float> kn(0.0f, 1.0f);

      std::vector<float> h_q(static_cast<size_t>(kM) * kNh * 128);
      std::vector<__half> h_k16(static_cast<size_t>(kM) * kNhkv * 128);
      std::vector<__half> h_v16(static_cast<size_t>(kM) * kNhkv * 128);
      std::vector<float> h_kf32(static_cast<size_t>(kM) * kNhkv * 128);
      std::vector<float> h_vf32(static_cast<size_t>(kM) * kNhkv * 128);
      std::vector<float> bias_k(static_cast<size_t>(kNhkv) * 128), bias_v(static_cast<size_t>(kNhkv) * 128);
      for (size_t i = 0; i < bias_k.size(); ++i) {
        bias_k[i] = 1.25f * kn(krng);
        bias_v[i] = 1.25f * kn(krng);
      }
      for (float& v : h_q) v = kn(krng);
      for (int m = 0; m < kM; ++m) {
        for (int hkv = 0; hkv < kNhkv; ++hkv) {
          for (int d = 0; d < 128; ++d) {
            const size_t idx = (static_cast<size_t>(m) * kNhkv + hkv) * 128 + d;
            const __half hk = __float2half(bias_k[static_cast<size_t>(hkv) * 128 + d] + 0.5f * kn(krng));
            const __half hv = __float2half(bias_v[static_cast<size_t>(hkv) * 128 + d] + 0.5f * kn(krng));
            h_k16[idx] = hk;
            h_v16[idx] = hv;
            h_kf32[idx] = __half2float(hk);
            h_vf32[idx] = __half2float(hv);
          }
        }
      }

      // Host golden reference via `xq::kv::*`
      std::vector<float> ref_mu_k(static_cast<size_t>(kNhkv) * 128, 0.0f);
      std::vector<float> ref_mu_v(static_cast<size_t>(kNhkv) * 128, 0.0f);
      for (int hkv = 0; hkv < kNhkv; ++hkv) {
        for (int d = 0; d < 128; ++d) {
          double sk = 0.0, sv = 0.0;
          for (int m = 0; m < kM; ++m) {
            const size_t idx = (static_cast<size_t>(m) * kNhkv + hkv) * 128 + d;
            sk += static_cast<double>(h_kf32[idx]);
            sv += static_cast<double>(h_vf32[idx]);
          }
          ref_mu_k[static_cast<size_t>(hkv) * 128 + d] = static_cast<float>(sk / kM);
          ref_mu_v[static_cast<size_t>(hkv) * 128 + d] = static_cast<float>(sv / kM);
        }
      }
      std::vector<uint8_t> ref_kc(static_cast<size_t>(kM) * kNhkv * code_b, 0u);
      std::vector<uint32_t> ref_kq(static_cast<size_t>(kM) * kNhkv * 5, 0u);
      std::vector<uint8_t> ref_vc(static_cast<size_t>(kM) * kNhkv * code_b, 0u);
      std::vector<uint16_t> ref_vu(static_cast<size_t>(kM) * kNhkv, 0u);
      for (int m = 0; m < kM; ++m) {
        for (int hkv = 0; hkv < kNhkv; ++hkv) {
          const size_t ho = static_cast<size_t>(m) * kNhkv + hkv;
          xq::kv::encode_key_head128_tq_qjl_centered(
              h_kf32.data() + ho * 128, ref_mu_k.data() + static_cast<size_t>(hkv) * 128,
              bits, ref_kc.data() + ho * code_b, ref_kq.data() + ho * 5);
          xq::kv::encode_val_head128_centered(
              h_vf32.data() + ho * 128, ref_mu_v.data() + static_cast<size_t>(hkv) * 128,
              bits, ref_vc.data() + ho * code_b, ref_vu[ho]);
        }
      }
      const float attn_scale = 1.0f / std::sqrt(128.0f);
      std::vector<float> ref_out(static_cast<size_t>(kM) * kNh * 128, 0.0f);
      for (int m = 0; m < kM; ++m) {
        for (int h = 0; h < kNh; ++h) {
          const int hkv = (h * kNhkv) / kNh;
          const float* qm = h_q.data() + (static_cast<size_t>(m) * kNh + h) * 128;
          std::vector<float> sc(static_cast<size_t>(m + 1));
          float mx = -1e30f;
          for (int t = 0; t <= m; ++t) {
            const size_t ho = static_cast<size_t>(t) * kNhkv + hkv;
            const float dot = xq::kv::dot_q_key_head128_tq_qjl_centered(
                qm, ref_mu_k.data() + static_cast<size_t>(hkv) * 128,
                bits, ref_kc.data() + ho * code_b, ref_kq.data() + ho * 5);
            sc[static_cast<size_t>(t)] = dot * attn_scale;
            mx = std::max(mx, sc[static_cast<size_t>(t)]);
          }
          double lsum = 0.0;
          std::vector<double> acc(128, 0.0);
          float vdec[128];
          for (int t = 0; t <= m; ++t) {
            const double p = std::exp(static_cast<double>(sc[static_cast<size_t>(t)] - mx));
            lsum += p;
            const size_t ho = static_cast<size_t>(t) * kNhkv + hkv;
            xq::kv::decode_val_head128_centered(
                ref_vc.data() + ho * code_b, ref_vu[ho],
                ref_mu_v.data() + static_cast<size_t>(hkv) * 128, bits, vdec);
            for (int d = 0; d < 128; ++d) acc[static_cast<size_t>(d)] += p * static_cast<double>(vdec[d]);
          }
          float* dst = ref_out.data() + (static_cast<size_t>(m) * kNh + h) * 128;
          for (int d = 0; d < 128; ++d) dst[d] = static_cast<float>(acc[static_cast<size_t>(d)] / lsum);
        }
      }

      // GPU XQ-KV v2 execution
      float *d_q = nullptr, *d_out = nullptr, *d_muk = nullptr, *d_muv = nullptr;
      __half *d_k16 = nullptr, *d_v16 = nullptr;
      int32_t* d_pos = nullptr;
      uint8_t *d_kc = nullptr, *d_vc = nullptr;
      uint32_t* d_kq = nullptr;
      uint16_t* d_vu = nullptr;
      std::vector<int32_t> h_pos(kM);
      for (int i = 0; i < kM; ++i) h_pos[static_cast<size_t>(i)] = i;
      (void)cudaMalloc(&d_q, h_q.size() * sizeof(float));
      (void)cudaMalloc(&d_out, ref_out.size() * sizeof(float));
      (void)cudaMalloc(&d_k16, h_k16.size() * sizeof(__half));
      (void)cudaMalloc(&d_v16, h_v16.size() * sizeof(__half));
      (void)cudaMalloc(&d_muk, ref_mu_k.size() * sizeof(float));
      (void)cudaMalloc(&d_muv, ref_mu_v.size() * sizeof(float));
      (void)cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_kc, ref_kc.size());
      (void)cudaMalloc(&d_vc, ref_vc.size());
      (void)cudaMalloc(&d_kq, ref_kq.size() * sizeof(uint32_t));
      (void)cudaMalloc(&d_vu, ref_vu.size() * sizeof(uint16_t));
      (void)cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_k16, h_k16.data(), h_k16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_v16, h_v16.data(), h_v16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      kern::gpu::k_xq_kv2_compute_head_means<<<kNhkv, 128>>>(d_k16, d_v16, kM, kNhkv, d_muk, d_muv);
      kern::gpu::launch_xq_kv2_quantize_write(
          nullptr, bits, d_k16, d_v16, d_muk, d_muv, kM, kNhkv, false, kM,
          d_pos, nullptr, d_kc, d_kq, d_vc, d_vu);
      kern::gpu::launch_flash_attention_xq_kv2(
          nullptr, bits, d_q, d_kc, d_kq, d_vc, d_vu, d_muk, d_muv,
          nullptr, nullptr, kM, 0, kNh, kNhkv, attn_scale, 0.0f,
          false, 0, kM, d_pos, nullptr, nullptr, d_out,
          nullptr, 0, nullptr, nullptr, 0, /*force_scalar=*/true);
      const cudaError_t cerr = cudaDeviceSynchronize();
      std::vector<float> got_out(ref_out.size(), 0.0f);
      std::vector<float> got_wmma(ref_out.size(), 0.0f);
      std::vector<uint8_t> got_kc(ref_kc.size(), 0u), got_vc(ref_vc.size(), 0u);
      (void)cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(got_kc.data(), d_kc, got_kc.size(), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(got_vc.data(), d_vc, got_vc.size(), cudaMemcpyDeviceToHost);
      // Also test Tensor-Core XQ-KV v2 FlashPrefill (native sm_70 m8n8k4 / sm_75+ m16n8k16 / WMMA) vs CPU golden!
      // Clear `d_out` first so an unwritten buffer (e.g. unsupported arch) can never pass via stale scalar data.
      (void)cudaMemset(d_out, 0, ref_out.size() * sizeof(float));
      kern::gpu::launch_flash_attention_xq_kv2(
          nullptr, bits, d_q, d_kc, d_kq, d_vc, d_vu, d_muk, d_muv,
          nullptr, nullptr, kM, 0, kNh, kNhkv, attn_scale, 0.0f,
          false, 0, kM, d_pos, nullptr, nullptr, d_out,
          nullptr, 0, nullptr, nullptr, 0, /*force_scalar=*/false);
      const cudaError_t cerr_w = cudaDeviceSynchronize();
      (void)cudaMemcpy(got_wmma.data(), d_out, got_wmma.size() * sizeof(float), cudaMemcpyDeviceToHost);

      // Also verify softcap > 0 (`q . mu_k` non-cancelling path!) with multi-tile causal prefill parity!
      std::vector<float> ref_sc(ref_out.size(), 0.0f), got_sc(ref_out.size(), 0.0f);
      constexpr float kTestSoftcap = 30.0f;
      for (int m = 0; m < kM; ++m) {
        for (int h = 0; h < kNh; ++h) {
          const int hkv = (h * kNhkv) / kNh;
          const float* qh = h_q.data() + (static_cast<size_t>(m) * kNh + h) * 128;
          const float* muk = ref_mu_k.data() + static_cast<size_t>(hkv) * 128;
          const float* muv = ref_mu_v.data() + static_cast<size_t>(hkv) * 128;
          std::vector<double> scores(static_cast<size_t>(m + 1), 0.0);
          double smax = -1e30;
          for (int t = 0; t <= m; ++t) {
            const size_t hoff = static_cast<size_t>(t) * kNhkv + hkv;
            double s = static_cast<double>(xq::kv::dot_q_key_head128_tq_qjl_centered(
                qh, muk, bits, ref_kc.data() + hoff * code_b, ref_kq.data() + hoff * 5)) * static_cast<double>(attn_scale);
            s = static_cast<double>(kTestSoftcap) * std::tanh(s / static_cast<double>(kTestSoftcap));
            scores[static_cast<size_t>(t)] = s;
            if (s > smax) smax = s;
          }
          std::vector<double> acc(128, 0.0);
          double lsum = 0.0;
          for (int t = 0; t <= m; ++t) {
            const double p = std::exp(scores[static_cast<size_t>(t)] - smax);
            lsum += p;
            const size_t hoff = static_cast<size_t>(t) * kNhkv + hkv;
            float v_dec[128];
            xq::kv::decode_val_head128_centered(
                ref_vc.data() + hoff * code_b, ref_vu[hoff], muv, bits, v_dec);
            for (int d = 0; d < 128; ++d) acc[static_cast<size_t>(d)] += p * static_cast<double>(v_dec[d]);
          }
          float* dst = ref_sc.data() + (static_cast<size_t>(m) * kNh + h) * 128;
          for (int d = 0; d < 128; ++d) dst[d] = static_cast<float>(acc[static_cast<size_t>(d)] / lsum);
        }
      }
      (void)cudaMemset(d_out, 0, ref_out.size() * sizeof(float));
      kern::gpu::launch_flash_attention_xq_kv2(
          nullptr, bits, d_q, d_kc, d_kq, d_vc, d_vu, d_muk, d_muv,
          nullptr, nullptr, kM, 0, kNh, kNhkv, attn_scale, kTestSoftcap,
          false, 0, kM, d_pos, nullptr, nullptr, d_out,
          nullptr, 0, nullptr, nullptr, 0, /*force_scalar=*/false);
      const cudaError_t cerr_sc = cudaDeviceSynchronize();
      (void)cudaMemcpy(got_sc.data(), d_out, got_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);

      // Verify O(N) Decompress Prefill: (a) Full scratch (all KV heads in 1 shot) + (b) Chunked scratch (1 KV head/pass)!
      const size_t full_sc_b = 2ull * static_cast<size_t>(kM) * static_cast<size_t>(kNhkv) * 128ull * sizeof(__half) + 4096ull;
      const size_t chunk_sc_b =
          2ull * static_cast<size_t>(kM) * 128ull * sizeof(__half) +
          2ull * static_cast<size_t>(kM) * static_cast<size_t>(kNh / kNhkv) * 128ull * sizeof(float) + 2048ull;
      void* d_sc_buf = nullptr;
      (void)cudaMalloc(&d_sc_buf, std::max(full_sc_b, chunk_sc_b));
      std::vector<float> got_dec_full(ref_out.size(), 0.0f), got_dec_chunk(ref_out.size(), 0.0f);
      (void)cudaMemset(d_out, 0, ref_out.size() * sizeof(float));
      kern::gpu::launch_flash_attention_xq_kv2(
          nullptr, bits, d_q, d_kc, d_kq, d_vc, d_vu, d_muk, d_muv,
          nullptr, nullptr, kM, 0, kNh, kNhkv, attn_scale, 0.0f,
          false, 0, kM, d_pos, nullptr, nullptr, d_out,
          nullptr, 0, nullptr, nullptr, 0, /*force_scalar=*/false, 128, d_sc_buf, full_sc_b);
      const cudaError_t cerr_df = cudaDeviceSynchronize();
      (void)cudaMemcpy(got_dec_full.data(), d_out, got_dec_full.size() * sizeof(float), cudaMemcpyDeviceToHost);

      (void)cudaMemset(d_out, 0, ref_out.size() * sizeof(float));
      kern::gpu::launch_flash_attention_xq_kv2(
          nullptr, bits, d_q, d_kc, d_kq, d_vc, d_vu, d_muk, d_muv,
          nullptr, nullptr, kM, 0, kNh, kNhkv, attn_scale, kTestSoftcap,
          false, 0, kM, d_pos, nullptr, nullptr, d_out,
          nullptr, 0, nullptr, nullptr, 0, /*force_scalar=*/false, 128, d_sc_buf, chunk_sc_b);
      const cudaError_t cerr_dc = cudaDeviceSynchronize();
      (void)cudaMemcpy(got_dec_chunk.data(), d_out, got_dec_chunk.size() * sizeof(float), cudaMemcpyDeviceToHost);

      // Verify GQA4-Shared + Split-KV decode (`force_splits=4`, non-empty multi-split `prefix_len = kM - 4, M = 4`, `softcap=0` AND `softcap=30`)!
      constexpr int kDecM = 4;
      constexpr int kDecPref = kM - kDecM;
      const size_t split_sc_b =
          static_cast<size_t>(kDecM) * static_cast<size_t>(kNh) * 4ull * (128ull * sizeof(float) + sizeof(float2)) + 4096ull;
      void* d_sp_buf = nullptr;
      (void)cudaMalloc(&d_sp_buf, split_sc_b);
      const size_t tail_elems = static_cast<size_t>(kDecM) * static_cast<size_t>(kNh) * 128ull;
      const size_t tail_off = static_cast<size_t>(kDecPref) * static_cast<size_t>(kNh) * 128ull;
      std::vector<float> got_split(tail_elems, 0.0f), got_split_sc(tail_elems, 0.0f);
      std::vector<float> ref_tail(ref_out.begin() + static_cast<std::ptrdiff_t>(tail_off), ref_out.end());
      std::vector<float> ref_tail_sc(ref_sc.begin() + static_cast<std::ptrdiff_t>(tail_off), ref_sc.end());
      (void)cudaMemset(d_out, 0, ref_out.size() * sizeof(float));
      kern::gpu::launch_flash_attention_xq_kv2_gqa4_split(
          nullptr, bits, d_q + tail_off, d_kc, d_kq, d_vc, d_vu, d_muk, d_muv,
          kDecM, kDecPref, kNh, kNhkv, attn_scale, 0.0f, false, 0, kM,
          d_pos + kDecPref, nullptr, nullptr, d_out, nullptr, nullptr,
          d_sp_buf, split_sc_b, nullptr, nullptr, nullptr, nullptr, false, false, /*force_splits=*/4);
      const cudaError_t cerr_sp = cudaDeviceSynchronize();
      (void)cudaMemcpy(got_split.data(), d_out, tail_elems * sizeof(float), cudaMemcpyDeviceToHost);

      (void)cudaMemset(d_out, 0, ref_out.size() * sizeof(float));
      kern::gpu::launch_flash_attention_xq_kv2_gqa4_split(
          nullptr, bits, d_q + tail_off, d_kc, d_kq, d_vc, d_vu, d_muk, d_muv,
          kDecM, kDecPref, kNh, kNhkv, attn_scale, kTestSoftcap, false, 0, kM,
          d_pos + kDecPref, nullptr, nullptr, d_out, nullptr, nullptr,
          d_sp_buf, split_sc_b, nullptr, nullptr, nullptr, nullptr, false, false, /*force_splits=*/4);
      const cudaError_t cerr_spsc = cudaDeviceSynchronize();
      (void)cudaMemcpy(got_split_sc.data(), d_out, tail_elems * sizeof(float), cudaMemcpyDeviceToHost);
      // Verify Paged Multi-Slot (slot 1 of 2): quantize_write with un-offset base mu_k/v + single_slot_id=1
      // matches single-slot CPU golden when slot 0 holds distinct non-zero means (guards against double slot offset!).
      bool ok_slot1 = true;
      if (bits == 3) {
        constexpr int kBtStride = 4;  // 4 pages x 16 = 64 >= kM=40
        constexpr int kNumBlocks = 8; // blocks 0..3 for slot 0, blocks 4..7 for slot 1
        constexpr int kPoolToks = kNumBlocks * 16;
        const int32_t h_bt[2 * kBtStride] = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t* d_bt = nullptr;
        float *d_muk2 = nullptr, *d_muv2 = nullptr;
        uint8_t *d_kc2 = nullptr, *d_vc2 = nullptr;
        uint32_t* d_kq2 = nullptr;
        uint16_t* d_vu2 = nullptr;
        const size_t mu_slot_elems = static_cast<size_t>(kNhkv) * 128ull;
        std::vector<float> h_mu_poison(mu_slot_elems, 123.0f);
        (void)cudaMalloc(&d_bt, sizeof(h_bt));
        (void)cudaMalloc(&d_muk2, 2ull * mu_slot_elems * sizeof(float));
        (void)cudaMalloc(&d_muv2, 2ull * mu_slot_elems * sizeof(float));
        (void)cudaMalloc(&d_kc2, static_cast<size_t>(kPoolToks) * kNhkv * code_b);
        (void)cudaMalloc(&d_vc2, static_cast<size_t>(kPoolToks) * kNhkv * code_b);
        (void)cudaMalloc(&d_kq2, static_cast<size_t>(kPoolToks) * kNhkv * 5ull * sizeof(uint32_t));
        (void)cudaMalloc(&d_vu2, static_cast<size_t>(kPoolToks) * kNhkv * sizeof(uint16_t));
        (void)cudaMemcpy(d_bt, h_bt, sizeof(h_bt), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_muk2, h_mu_poison.data(), mu_slot_elems * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_muv2, h_mu_poison.data(), mu_slot_elems * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemset(d_kc2, 0, static_cast<size_t>(kPoolToks) * kNhkv * code_b);
        (void)cudaMemset(d_vc2, 0, static_cast<size_t>(kPoolToks) * kNhkv * code_b);
        (void)cudaMemset(d_kq2, 0, static_cast<size_t>(kPoolToks) * kNhkv * 5ull * sizeof(uint32_t));
        (void)cudaMemset(d_vu2, 0, static_cast<size_t>(kPoolToks) * kNhkv * sizeof(uint16_t));
        kern::gpu::k_xq_kv2_compute_head_means<<<kNhkv, 128>>>(
            d_k16, d_v16, kM, kNhkv, d_muk2 + mu_slot_elems, d_muv2 + mu_slot_elems);
        kern::gpu::launch_xq_kv2_quantize_write(
            nullptr, bits, d_k16, d_v16, d_muk2, d_muv2,
            kM, kNhkv, false, kPoolToks, d_pos, nullptr,
            d_kc2, d_kq2, d_vc2, d_vu2,
            nullptr, nullptr, 0, /*use_paged=*/true, 128,
            d_bt, kBtStride, nullptr, /*single_slot_id=*/1);
        (void)cudaMemset(d_out, 0, ref_out.size() * sizeof(float));
        kern::gpu::launch_flash_attention_xq_kv2(
            nullptr, bits, d_q, d_kc2, d_kq2, d_vc2, d_vu2,
            d_muk2 + mu_slot_elems, d_muv2 + mu_slot_elems,
            nullptr, nullptr, kM, 0, kNh, kNhkv, attn_scale, kTestSoftcap,
            false, 0, kPoolToks, d_pos, nullptr, nullptr, d_out,
            d_bt + kBtStride, 1, nullptr, nullptr, 0, /*force_scalar=*/false,
            128, d_sc_buf, full_sc_b, nullptr, /*single_slot_id=*/0);
        const cudaError_t cerr_s1 = cudaDeviceSynchronize();
        std::vector<float> got_s1(ref_out.size(), 0.0f);
        (void)cudaMemcpy(got_s1.data(), d_out, got_s1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const VecMatchStats ms_s1 = eval_vec_match(ref_sc, got_s1);
        ok_slot1 = (cerr_s1 == cudaSuccess) && vec_match_ok(ms_s1, 0.9999, 1e-2);
        (void)cudaFree(d_bt); (void)cudaFree(d_muk2); (void)cudaFree(d_muv2);
        (void)cudaFree(d_kc2); (void)cudaFree(d_vc2); (void)cudaFree(d_kq2); (void)cudaFree(d_vu2);
      }
      (void)cudaFree(d_sp_buf);
      (void)cudaFree(d_sc_buf);

      (void)cudaFree(d_q); (void)cudaFree(d_out); (void)cudaFree(d_k16); (void)cudaFree(d_v16);
      (void)cudaFree(d_muk); (void)cudaFree(d_muv); (void)cudaFree(d_pos);
      (void)cudaFree(d_kc); (void)cudaFree(d_vc); (void)cudaFree(d_kq); (void)cudaFree(d_vu);

      const VecMatchStats ms = eval_vec_match(ref_out, got_out);
      const VecMatchStats msw = eval_vec_match(ref_out, got_wmma);
      const VecMatchStats ms_sc = eval_vec_match(ref_sc, got_sc);
      const VecMatchStats ms_df = eval_vec_match(ref_out, got_dec_full);
      const VecMatchStats ms_dc = eval_vec_match(ref_sc, got_dec_chunk);
      const VecMatchStats ms_sp = eval_vec_match(ref_tail, got_split);
      const VecMatchStats ms_spsc = eval_vec_match(ref_tail_sc, got_split_sc);
      size_t byte_diffs = 0;
      for (size_t i = 0; i < ref_kc.size(); ++i) if (ref_kc[i] != got_kc[i]) ++byte_diffs;
      for (size_t i = 0; i < ref_vc.size(); ++i) if (ref_vc[i] != got_vc[i]) ++byte_diffs;
      const bool ok_kv = ok_slot1 && (cerr == cudaSuccess) && (cerr_w == cudaSuccess) && (cerr_sc == cudaSuccess) &&
                         (cerr_df == cudaSuccess) && (cerr_dc == cudaSuccess) &&
                         (cerr_sp == cudaSuccess) && (cerr_spsc == cudaSuccess) &&
                         vec_match_ok(ms, 0.99999, 1e-3) && vec_match_ok(msw, 0.9999, 1e-2) &&
                         vec_match_ok(ms_sc, 0.9999, 1e-2) &&
                         vec_match_ok(ms_df, 0.9999, 1e-2) && vec_match_ok(ms_dc, 0.9999, 1e-2) &&
                         vec_match_ok(ms_sp, 0.99999, 1e-3) && vec_match_ok(ms_spsc, 0.99999, 1e-3);
      if (!ok_kv) ++failures;
      std::printf(" [%s] XQ-KV v2 (%d-bit, %d B/head) GPU==CPU Parity: scalar=%.6f, inline_pf=%.6f, decomp=%.6f/%.6f, gqa4_split=%.6f/%.6f, byte_diffs=%zu/%zu\n",
                  ok_kv ? "PASS" : "FAIL", bits,
                  kern::gpu::xq_kv2_k_bytes_per_head(bits) + kern::gpu::xq_kv2_v_bytes_per_head(bits),
                  ms.cos, msw.cos, ms_df.cos, ms_dc.cos, ms_sp.cos, ms_spsc.cos, byte_diffs, ref_kc.size() + ref_vc.size());
      std::fflush(stdout);
    }

    // ---- Test 7b: XQ-KV v2 Multi-Block head_dim=256 & 512 (Gemma-4) Scalar + O(N) Decompress Prefill Parity ----
    for (const int hd : {256, 512}) {
      constexpr int bits = 3;
      constexpr int kM = 24;
      constexpr int kNh = 4;
      constexpr int kNhkv = 2;
      const int B = hd / 128;
      const int n_sub = kNhkv * B;
      const int code_b = kern::gpu::xq_kv2_code_bytes_128(bits);
      std::mt19937 mrng(20261230u + static_cast<unsigned>(hd) * 13u);
      std::normal_distribution<float> mn(0.0f, 1.0f);

      std::vector<float> h_q(static_cast<size_t>(kM) * kNh * hd);
      std::vector<__half> h_k16(static_cast<size_t>(kM) * kNhkv * hd);
      std::vector<__half> h_v16(static_cast<size_t>(kM) * kNhkv * hd);
      std::vector<int32_t> h_pos(kM);
      for (float& x : h_q) x = mn(mrng);
      for (int m = 0; m < kM; ++m) {
        h_pos[m] = m;
        for (int hkv = 0; hkv < kNhkv; ++hkv) {
          for (int d = 0; d < hd; ++d) {
            const float bias_k = 2.0f * std::sin(0.05f * static_cast<float>(d + 7 * hkv));
            const float bias_v = -1.5f * std::cos(0.04f * static_cast<float>(d + 5 * hkv));
            h_k16[(static_cast<size_t>(m) * kNhkv + hkv) * hd + d] = __float2half_rn(bias_k + 0.35f * mn(mrng));
            h_v16[(static_cast<size_t>(m) * kNhkv + hkv) * hd + d] = __float2half_rn(bias_v + 0.35f * mn(mrng));
          }
        }
      }
      // CPU golden (blockwise 128-dim XQ-KV v2 with softcap=30)
      std::vector<float> ref_muk(static_cast<size_t>(n_sub) * 128, 0.0f), ref_muv(static_cast<size_t>(n_sub) * 128, 0.0f);
      for (int sh = 0; sh < n_sub; ++sh) {
        for (int d = 0; d < 128; ++d) {
          double sk = 0.0, sv = 0.0;
          for (int m = 0; m < kM; ++m) {
            sk += __half2float(h_k16[(static_cast<size_t>(m) * n_sub + sh) * 128 + d]);
            sv += __half2float(h_v16[(static_cast<size_t>(m) * n_sub + sh) * 128 + d]);
          }
          ref_muk[static_cast<size_t>(sh) * 128 + d] = static_cast<float>(sk / kM);
          ref_muv[static_cast<size_t>(sh) * 128 + d] = static_cast<float>(sv / kM);
        }
      }
      std::vector<uint8_t> ref_kc(static_cast<size_t>(kM) * n_sub * code_b), ref_vc(static_cast<size_t>(kM) * n_sub * code_b);
      std::vector<uint32_t> ref_kq(static_cast<size_t>(kM) * n_sub * 5);
      std::vector<uint16_t> ref_vu(static_cast<size_t>(kM) * n_sub);
      for (int m = 0; m < kM; ++m) {
        for (int sh = 0; sh < n_sub; ++sh) {
          float kf[128], vf[128];
          for (int d = 0; d < 128; ++d) {
            kf[d] = __half2float(h_k16[(static_cast<size_t>(m) * n_sub + sh) * 128 + d]);
            vf[d] = __half2float(h_v16[(static_cast<size_t>(m) * n_sub + sh) * 128 + d]);
          }
          const size_t hoff = static_cast<size_t>(m) * n_sub + sh;
          xq::kv::encode_key_head128_tq_qjl_centered(
              kf, ref_muk.data() + static_cast<size_t>(sh) * 128, bits,
              ref_kc.data() + hoff * code_b, ref_kq.data() + hoff * 5);
          xq::kv::encode_val_head128_centered(
              vf, ref_muv.data() + static_cast<size_t>(sh) * 128, bits,
              ref_vc.data() + hoff * code_b, ref_vu[hoff]);
        }
      }
      const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
      constexpr float kSc = 30.0f;
      std::vector<float> ref_out(static_cast<size_t>(kM) * kNh * hd, 0.0f);
      for (int m = 0; m < kM; ++m) {
        for (int h = 0; h < kNh; ++h) {
          const int hkv = (h * kNhkv) / kNh;
          std::vector<double> sc(static_cast<size_t>(m + 1), 0.0);
          double smax = -1e30;
          for (int t = 0; t <= m; ++t) {
            double dot = 0.0;
            for (int b = 0; b < B; ++b) {
              const int sh = hkv * B + b;
              const size_t hoff = static_cast<size_t>(t) * n_sub + sh;
              dot += static_cast<double>(xq::kv::dot_q_key_head128_tq_qjl_centered(
                  h_q.data() + (static_cast<size_t>(m) * kNh + h) * hd + b * 128,
                  ref_muk.data() + static_cast<size_t>(sh) * 128, bits,
                  ref_kc.data() + hoff * code_b, ref_kq.data() + hoff * 5));
            }
            double s = dot * static_cast<double>(attn_scale);
            s = static_cast<double>(kSc) * std::tanh(s / static_cast<double>(kSc));
            sc[static_cast<size_t>(t)] = s;
            if (s > smax) smax = s;
          }
          std::vector<double> acc(static_cast<size_t>(hd), 0.0);
          double lsum = 0.0;
          for (int t = 0; t <= m; ++t) {
            const double p = std::exp(sc[static_cast<size_t>(t)] - smax);
            lsum += p;
            for (int b = 0; b < B; ++b) {
              const int sh = hkv * B + b;
              const size_t hoff = static_cast<size_t>(t) * n_sub + sh;
              float vd[128];
              xq::kv::decode_val_head128_centered(
                  ref_vc.data() + hoff * code_b, ref_vu[hoff],
                  ref_muv.data() + static_cast<size_t>(sh) * 128, bits, vd);
              for (int d = 0; d < 128; ++d) acc[static_cast<size_t>(b * 128 + d)] += p * static_cast<double>(vd[d]);
            }
          }
          float* dst = ref_out.data() + (static_cast<size_t>(m) * kNh + h) * hd;
          for (int d = 0; d < hd; ++d) dst[d] = static_cast<float>(acc[static_cast<size_t>(d)] / lsum);
        }
      }

      float *d_q = nullptr, *d_out = nullptr, *d_muk = nullptr, *d_muv = nullptr;
      __half *d_k16 = nullptr, *d_v16 = nullptr;
      int32_t* d_pos = nullptr;
      uint8_t *d_kc = nullptr, *d_vc = nullptr;
      uint32_t* d_kq = nullptr;
      uint16_t* d_vu = nullptr;
      void* d_sc = nullptr;
      const size_t sc_b = 2ull * static_cast<size_t>(kM) * static_cast<size_t>(kNhkv) * static_cast<size_t>(hd) * sizeof(__half) + 4096ull;
      (void)cudaMalloc(&d_q, h_q.size() * sizeof(float));
      (void)cudaMalloc(&d_out, ref_out.size() * sizeof(float));
      (void)cudaMalloc(&d_k16, h_k16.size() * sizeof(__half));
      (void)cudaMalloc(&d_v16, h_v16.size() * sizeof(__half));
      (void)cudaMalloc(&d_muk, ref_muk.size() * sizeof(float));
      (void)cudaMalloc(&d_muv, ref_muv.size() * sizeof(float));
      (void)cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_kc, ref_kc.size());
      (void)cudaMalloc(&d_vc, ref_vc.size());
      (void)cudaMalloc(&d_kq, ref_kq.size() * sizeof(uint32_t));
      (void)cudaMalloc(&d_vu, ref_vu.size() * sizeof(uint16_t));
      (void)cudaMalloc(&d_sc, sc_b);
      (void)cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_k16, h_k16.data(), h_k16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_v16, h_v16.data(), h_v16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      kern::gpu::k_xq_kv2_compute_head_means<<<static_cast<unsigned>(n_sub), 128>>>(d_k16, d_v16, kM, n_sub, d_muk, d_muv);
      kern::gpu::launch_xq_kv2_quantize_write(
          nullptr, bits, d_k16, d_v16, d_muk, d_muv, kM, kNhkv, false, kM,
          d_pos, nullptr, d_kc, d_kq, d_vc, d_vu, nullptr, nullptr, 0, false, hd);

      std::vector<float> got_m(ref_out.size(), 0.0f), got_d(ref_out.size(), 0.0f);
      (void)cudaMemset(d_out, 0, ref_out.size() * sizeof(float));
      kern::gpu::launch_flash_attention_xq_kv2(
          nullptr, bits, d_q, d_kc, d_kq, d_vc, d_vu, d_muk, d_muv,
          nullptr, nullptr, kM, 0, kNh, kNhkv, attn_scale, kSc,
          false, 0, kM, d_pos, nullptr, nullptr, d_out,
          nullptr, 0, nullptr, nullptr, 0, /*force_scalar=*/true, hd);
      const cudaError_t e_m = cudaDeviceSynchronize();
      (void)cudaMemcpy(got_m.data(), d_out, got_m.size() * sizeof(float), cudaMemcpyDeviceToHost);

      (void)cudaMemset(d_out, 0, ref_out.size() * sizeof(float));
      kern::gpu::launch_flash_attention_xq_kv2(
          nullptr, bits, d_q, d_kc, d_kq, d_vc, d_vu, d_muk, d_muv,
          nullptr, nullptr, kM, 0, kNh, kNhkv, attn_scale, kSc,
          false, 0, kM, d_pos, nullptr, nullptr, d_out,
          nullptr, 0, nullptr, nullptr, 0, /*force_scalar=*/false, hd, d_sc, sc_b);
      const cudaError_t e_d = cudaDeviceSynchronize();
      (void)cudaMemcpy(got_d.data(), d_out, got_d.size() * sizeof(float), cudaMemcpyDeviceToHost);

      (void)cudaFree(d_q); (void)cudaFree(d_out); (void)cudaFree(d_k16); (void)cudaFree(d_v16);
      (void)cudaFree(d_muk); (void)cudaFree(d_muv); (void)cudaFree(d_pos);
      (void)cudaFree(d_kc); (void)cudaFree(d_vc); (void)cudaFree(d_kq); (void)cudaFree(d_vu); (void)cudaFree(d_sc);

      const VecMatchStats mm = eval_vec_match(ref_out, got_m);
      const VecMatchStats md = eval_vec_match(ref_out, got_d);
      const bool ok_hd = (e_m == cudaSuccess) && (e_d == cudaSuccess) &&
                         vec_match_ok(mm, 0.99999, 1e-3) && vec_match_ok(md, 0.9999, 1e-2);
      if (!ok_hd) ++failures;
      std::printf(" [%s] XQ-KV v2 head_dim=%d (Gemma4, 3-bit, softcap=30) Parity: multi_cos=%.6f (rel_l2=%.2e), decomp_pf_cos=%.6f (rel_l2=%.2e)\n",
                  ok_hd ? "PASS" : "FAIL", hd, mm.cos, mm.rel_l2, md.cos, md.rel_l2);
      std::fflush(stdout);
    }

    auto calc_max_abs = [](const std::vector<float>& a, const std::vector<float>& b,
                           size_t begin_idx = 0, size_t end_idx = 0) -> double {
      const size_t n = (end_idx > 0 && end_idx <= a.size()) ? end_idx : a.size();
      if (a.size() != b.size() || begin_idx >= n) return 1e30;
      double mx = 0.0;
      for (size_t i = begin_idx; i < n; ++i) {
        const double av = static_cast<double>(a[i]);
        const double bv = static_cast<double>(b[i]);
        if (!std::isfinite(av) || !std::isfinite(bv)) return 1e30;
        const double d = std::fabs(av - bv);
        if (d > mx) mx = d;
      }
      return mx;
    };

    // ---- Test 7c: XQ-KV v2 C=16 Continuous Batching (Linear + Paged, Mixed Prefill+Decode, Split-KV & n_splits=1, Cross-Seq Isolation) ----
    {
      constexpr int bits = 3;
      constexpr int kC = 16;
      constexpr int kNh = 8;
      constexpr int kNhkv = 2;
      constexpr int kHd = 128;
      constexpr int kSlotStride = 384;
      constexpr int kBtStride = 24;  // 24 * 16 == 384
      constexpr int kTotalPages = kC * kBtStride;
      constexpr int kPoolRows = kTotalPages * 16;
      constexpr float kSc = 30.0f;
      const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHd));
      const int code_b = kern::gpu::xq_kv2_code_bytes_128(bits);

      const int h_pref[kC] = {320, 0, 272, 16, 352, 48, 288, 128, 304, 1, 256, 64, 336, 96, 192, 260};
      const int h_tcnt[kC] = {1, 4, 1, 3, 1, 2, 1, 1, 1, 2, 1, 3, 1, 1, 2, 1};
      int cur_M = 0;
      int max_pref = 0;
      int all_toks = 0;
      for (int s = 0; s < kC; ++s) {
        cur_M += h_tcnt[s];
        if (h_pref[s] > max_pref) max_pref = h_pref[s];
        all_toks += h_pref[s] + h_tcnt[s];
      }

      std::mt19937 crng(20261231u);
      std::normal_distribution<float> cn(0.0f, 1.0f);

      std::vector<int32_t> h_bt(static_cast<size_t>(kTotalPages));
      for (int i = 0; i < kTotalPages; ++i) h_bt[static_cast<size_t>(i)] = i;
      std::shuffle(h_bt.begin(), h_bt.end(), crng);

      std::vector<float> h_muk(static_cast<size_t>(kC) * kNhkv * kHd, 0.0f);
      std::vector<float> h_muv(static_cast<size_t>(kC) * kNhkv * kHd, 0.0f);
      for (int s = 0; s < kC; ++s) {
        for (int hkv = 0; hkv < kNhkv; ++hkv) {
          for (int d = 0; d < kHd; ++d) {
            const size_t off = (static_cast<size_t>(s) * kNhkv + hkv) * kHd + d;
            h_muk[off] = 1.6f * std::sin(0.07f * static_cast<float>(d) + 1.3f * static_cast<float>(s) + 0.5f * static_cast<float>(hkv));
            h_muv[off] = -1.4f * std::cos(0.06f * static_cast<float>(d) + 0.9f * static_cast<float>(s) + 0.7f * static_cast<float>(hkv));
          }
        }
      }

      std::vector<kern::gpu::BatchSeqDesc> h_seqs_lin(kC), h_seqs_pag(kC);
      std::vector<int32_t> h_cur_tok_seq(static_cast<size_t>(cur_M));
      std::vector<int32_t> h_cur_pos(static_cast<size_t>(cur_M));
      std::vector<int32_t> h_cur_lin_slot(static_cast<size_t>(cur_M));
      int tok_off = 0;
      for (int s = 0; s < kC; ++s) {
        h_seqs_lin[static_cast<size_t>(s)] = kern::gpu::BatchSeqDesc{tok_off, h_tcnt[s], s * kSlotStride, h_pref[s]};
        h_seqs_pag[static_cast<size_t>(s)] = kern::gpu::BatchSeqDesc{tok_off, h_tcnt[s], s, h_pref[s]};
        for (int j = 0; j < h_tcnt[s]; ++j) {
          const int m = tok_off + j;
          h_cur_tok_seq[static_cast<size_t>(m)] = s;
          h_cur_pos[static_cast<size_t>(m)] = h_pref[s] + j;
          h_cur_lin_slot[static_cast<size_t>(m)] = s * kSlotStride + h_pref[s] + j;
        }
        tok_off += h_tcnt[s];
      }

      std::vector<__half> h_all_k16(static_cast<size_t>(all_toks) * kNhkv * kHd);
      std::vector<__half> h_all_v16(static_cast<size_t>(all_toks) * kNhkv * kHd);
      std::vector<int32_t> h_all_pos(static_cast<size_t>(all_toks));
      std::vector<int32_t> h_all_lin_slot(static_cast<size_t>(all_toks));
      std::vector<int32_t> h_all_pag_slot(static_cast<size_t>(all_toks));
      std::vector<int32_t> h_all_seq_id(static_cast<size_t>(all_toks));
      int idx_all = 0;
      for (int s = 0; s < kC; ++s) {
        const int tot_s = h_pref[s] + h_tcnt[s];
        for (int p = 0; p < tot_s; ++p) {
          h_all_pos[static_cast<size_t>(idx_all)] = p;
          h_all_lin_slot[static_cast<size_t>(idx_all)] = s * kSlotStride + p;
          const int bid = h_bt[static_cast<size_t>(s * kBtStride + (p >> 4))];
          h_all_pag_slot[static_cast<size_t>(idx_all)] = (bid << 4) + (p & 15);
          h_all_seq_id[static_cast<size_t>(idx_all)] = s;
          for (int hkv = 0; hkv < kNhkv; ++hkv) {
            for (int d = 0; d < kHd; ++d) {
              const size_t mu_off = (static_cast<size_t>(s) * kNhkv + hkv) * kHd + d;
              const size_t kv_off = (static_cast<size_t>(idx_all) * kNhkv + hkv) * kHd + d;
              h_all_k16[kv_off] = __float2half_rn(h_muk[mu_off] + 0.35f * cn(crng));
              h_all_v16[kv_off] = __float2half_rn(h_muv[mu_off] + 0.35f * cn(crng));
            }
          }
          ++idx_all;
        }
      }

      std::vector<float> h_q(static_cast<size_t>(cur_M) * kNh * kHd);
      for (float& x : h_q) x = cn(crng);

      // Permuted batch_slot_ids (C=16 pure decode, sid != m)
      std::vector<int32_t> h_bd_slots(kC), h_bd_pos(kC);
      for (int m = 0; m < kC; ++m) {
        const int sid = (m * 5 + 3) % kC;
        h_bd_slots[static_cast<size_t>(m)] = sid;
        h_bd_pos[static_cast<size_t>(m)] = h_pref[sid];
      }

      const size_t kv_codes_b = static_cast<size_t>(kPoolRows) * kNhkv * static_cast<size_t>(code_b);
      const size_t kv_qjl_b = static_cast<size_t>(kPoolRows) * kNhkv * 5ull * sizeof(uint32_t);
      const size_t kv_vu_b = static_cast<size_t>(kPoolRows) * kNhkv * sizeof(uint16_t);
      const size_t out_elems = static_cast<size_t>(cur_M) * kNh * kHd;
      const size_t bd_out_elems = static_cast<size_t>(kC) * kNh * kHd;
      const size_t sc_b = static_cast<size_t>(cur_M) * kNh * 32ull * (static_cast<size_t>(kHd) * sizeof(float) + sizeof(float2)) + 4096ull;

      float *d_q = nullptr, *d_out = nullptr, *d_muk = nullptr, *d_muv = nullptr;
      __half *d_all_k16 = nullptr, *d_all_v16 = nullptr;
      uint8_t *d_kc_lin = nullptr, *d_vc_lin = nullptr, *d_kc_pag = nullptr, *d_vc_pag = nullptr;
      uint32_t *d_kq_lin = nullptr, *d_kq_pag = nullptr;
      uint16_t *d_vu_lin = nullptr, *d_vu_pag = nullptr;
      kern::gpu::BatchSeqDesc *d_seqs_lin = nullptr, *d_seqs_pag = nullptr;
      int32_t *d_all_pos = nullptr, *d_all_lin_slot = nullptr, *d_all_pag_slot = nullptr, *d_all_seq_id = nullptr;
      int32_t *d_cur_tok_seq = nullptr, *d_cur_pos = nullptr, *d_cur_lin_slot = nullptr, *d_bt = nullptr;
      int32_t *d_bd_slots = nullptr, *d_bd_pos = nullptr;
      void* d_sc = nullptr;

      (void)cudaMalloc(&d_q, h_q.size() * sizeof(float));
      (void)cudaMalloc(&d_out, out_elems * sizeof(float));
      (void)cudaMalloc(&d_muk, h_muk.size() * sizeof(float));
      (void)cudaMalloc(&d_muv, h_muv.size() * sizeof(float));
      (void)cudaMalloc(&d_all_k16, h_all_k16.size() * sizeof(__half));
      (void)cudaMalloc(&d_all_v16, h_all_v16.size() * sizeof(__half));
      (void)cudaMalloc(&d_kc_lin, kv_codes_b); (void)cudaMalloc(&d_vc_lin, kv_codes_b);
      (void)cudaMalloc(&d_kq_lin, kv_qjl_b);   (void)cudaMalloc(&d_vu_lin, kv_vu_b);
      (void)cudaMalloc(&d_kc_pag, kv_codes_b); (void)cudaMalloc(&d_vc_pag, kv_codes_b);
      (void)cudaMalloc(&d_kq_pag, kv_qjl_b);   (void)cudaMalloc(&d_vu_pag, kv_vu_b);
      (void)cudaMalloc(&d_seqs_lin, h_seqs_lin.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&d_seqs_pag, h_seqs_pag.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&d_all_pos, h_all_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_all_lin_slot, h_all_lin_slot.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_all_pag_slot, h_all_pag_slot.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_all_seq_id, h_all_seq_id.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_cur_tok_seq, h_cur_tok_seq.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_cur_pos, h_cur_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_cur_lin_slot, h_cur_lin_slot.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_bd_slots, h_bd_slots.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_bd_pos, h_bd_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_sc, sc_b);

      (void)cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_muk, h_muk.data(), h_muk.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_muv, h_muv.data(), h_muv.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_k16, h_all_k16.data(), h_all_k16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_v16, h_all_v16.data(), h_all_v16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seqs_lin, h_seqs_lin.data(), h_seqs_lin.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seqs_pag, h_seqs_pag.data(), h_seqs_pag.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_pos, h_all_pos.data(), h_all_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_lin_slot, h_all_lin_slot.data(), h_all_lin_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_pag_slot, h_all_pag_slot.data(), h_all_pag_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_seq_id, h_all_seq_id.data(), h_all_seq_id.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_cur_tok_seq, h_cur_tok_seq.data(), h_cur_tok_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_cur_pos, h_cur_pos.data(), h_cur_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_cur_lin_slot, h_cur_lin_slot.data(), h_cur_lin_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_bd_slots, h_bd_slots.data(), h_bd_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_bd_pos, h_bd_pos.data(), h_bd_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      (void)cudaMemset(d_kc_lin, 0, kv_codes_b); (void)cudaMemset(d_vc_lin, 0, kv_codes_b);
      (void)cudaMemset(d_kq_lin, 0, kv_qjl_b);   (void)cudaMemset(d_vu_lin, 0, kv_vu_b);
      (void)cudaMemset(d_kc_pag, 0, kv_codes_b); (void)cudaMemset(d_vc_pag, 0, kv_codes_b);
      (void)cudaMemset(d_kq_pag, 0, kv_qjl_b);   (void)cudaMemset(d_vu_pag, 0, kv_vu_b);

      kern::gpu::launch_xq_kv2_quantize_write(
          nullptr, bits, d_all_k16, d_all_v16, d_muk, d_muv,
          all_toks, kNhkv, false, kPoolRows, d_all_pos, d_all_lin_slot,
          d_kc_lin, d_kq_lin, d_vc_lin, d_vu_lin,
          d_seqs_lin, d_all_seq_id, kSlotStride, /*use_paged=*/false, kHd);
      kern::gpu::launch_xq_kv2_quantize_write(
          nullptr, bits, d_all_k16, d_all_v16, d_muk, d_muv,
          all_toks, kNhkv, false, kPoolRows, d_all_pos, d_all_pag_slot,
          d_kc_pag, d_kq_pag, d_vc_pag, d_vu_pag,
          d_seqs_pag, d_all_seq_id, 0, /*use_paged=*/true, kHd);

      std::vector<float> ref_lin(out_elems), got_lin_sp(out_elems), got_lin_ns(out_elems);
      std::vector<float> ref_pag(out_elems), got_pag_sp(out_elems), got_pag_ns(out_elems);
      std::vector<float> ref_bd(bd_out_elems), got_bd_sp(bd_out_elems), got_bd_ns(bd_out_elems);

      auto run_c16 = [&](bool paged, bool force_sc, void* sc_ptr, size_t sc_sz, std::vector<float>& dst) -> cudaError_t {
        (void)cudaMemset(d_out, 0, out_elems * sizeof(float));
        kern::gpu::launch_flash_attention_xq_kv2(
            nullptr, bits, d_q,
            paged ? d_kc_pag : d_kc_lin, paged ? d_kq_pag : d_kq_lin,
            paged ? d_vc_pag : d_vc_lin, paged ? d_vu_pag : d_vu_lin,
            d_muk, d_muv,
            paged ? d_seqs_pag : d_seqs_lin, d_cur_tok_seq,
            cur_M, max_pref, kNh, kNhkv, attn_scale, kSc,
            false, 0, kPoolRows, d_cur_pos,
            paged ? nullptr : d_cur_lin_slot, nullptr, d_out,
            paged ? d_bt : nullptr, paged ? kBtStride : 0,
            nullptr, nullptr, paged ? 0 : kSlotStride,
            force_sc, kHd, sc_ptr, sc_sz);
        const cudaError_t e = cudaDeviceSynchronize();
        (void)cudaMemcpy(dst.data(), d_out, out_elems * sizeof(float), cudaMemcpyDeviceToHost);
        return e;
      };

      const cudaError_t e_rl = run_c16(false, true, nullptr, 0, ref_lin);
      const cudaError_t e_ls = run_c16(false, false, d_sc, sc_b, got_lin_sp);
      const cudaError_t e_ln = run_c16(false, false, nullptr, 0, got_lin_ns);
      const cudaError_t e_rp = run_c16(true, true, nullptr, 0, ref_pag);
      const cudaError_t e_ps = run_c16(true, false, d_sc, sc_b, got_pag_sp);
      const cudaError_t e_pn = run_c16(true, false, nullptr, 0, got_pag_ns);

      // TP2-style d_batch_slot_ids (C=16, prefix_len=0, paged)
      auto run_bd = [&](bool force_sc, void* sc_ptr, size_t sc_sz, std::vector<float>& dst) -> cudaError_t {
        (void)cudaMemset(d_out, 0, bd_out_elems * sizeof(float));
        kern::gpu::launch_flash_attention_xq_kv2(
            nullptr, bits, d_q, d_kc_pag, d_kq_pag, d_vc_pag, d_vu_pag,
            d_muk, d_muv, nullptr, nullptr,
            kC, /*prefix_len=*/0, kNh, kNhkv, attn_scale, kSc,
            false, 0, kPoolRows, d_bd_pos, nullptr, nullptr, d_out,
            d_bt, kBtStride, nullptr, nullptr, 0,
            force_sc, kHd, sc_ptr, sc_sz, d_bd_slots, 0);
        const cudaError_t e = cudaDeviceSynchronize();
        (void)cudaMemcpy(dst.data(), d_out, bd_out_elems * sizeof(float), cudaMemcpyDeviceToHost);
        return e;
      };
      const cudaError_t e_br = run_bd(true, nullptr, 0, ref_bd);
      const cudaError_t e_bs = run_bd(false, d_sc, sc_b, got_bd_sp);
      const cudaError_t e_bn = run_bd(false, nullptr, 0, got_bd_ns);

      // Cross-sequence isolation check: poison slot 0 KV & mu_k/mu_v, verify seqs 1..15 are bit-identical!
      std::vector<float> h_poison(static_cast<size_t>(kNhkv) * kHd, 77.0f);
      (void)cudaMemcpy(d_muk, h_poison.data(), h_poison.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_muv, h_poison.data(), h_poison.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemset(d_kc_lin, 0x55, static_cast<size_t>(kSlotStride) * kNhkv * static_cast<size_t>(code_b));
      (void)cudaMemset(d_vc_lin, 0xAA, static_cast<size_t>(kSlotStride) * kNhkv * static_cast<size_t>(code_b));
      (void)cudaMemset(d_kq_lin, 0x3C, static_cast<size_t>(kSlotStride) * kNhkv * 5ull * sizeof(uint32_t));
      (void)cudaMemset(d_vu_lin, 0x3C, static_cast<size_t>(kSlotStride) * kNhkv * sizeof(uint16_t));
      std::vector<float> iso_sp(out_elems), iso_ns(out_elems);
      const cudaError_t e_is = run_c16(false, false, d_sc, sc_b, iso_sp);
      const cudaError_t e_in = run_c16(false, false, nullptr, 0, iso_ns);

      const size_t seq0_elems = static_cast<size_t>(h_tcnt[0]) * kNh * kHd;
      const double iso_other_sp = calc_max_abs(got_lin_sp, iso_sp, seq0_elems, out_elems);
      const double iso_other_ns = calc_max_abs(got_lin_ns, iso_ns, seq0_elems, out_elems);
      const double iso_seq0_chg = calc_max_abs(got_lin_sp, iso_sp, 0, seq0_elems);

      const VecMatchStats ms_ls = eval_vec_match(ref_lin, got_lin_sp);
      const VecMatchStats ms_ln = eval_vec_match(ref_lin, got_lin_ns);
      const VecMatchStats ms_ps = eval_vec_match(ref_pag, got_pag_sp);
      const VecMatchStats ms_pn = eval_vec_match(ref_pag, got_pag_ns);
      const VecMatchStats ms_bs = eval_vec_match(ref_bd, got_bd_sp);
      const VecMatchStats ms_bn = eval_vec_match(ref_bd, got_bd_ns);
      const double ma_ls = calc_max_abs(ref_lin, got_lin_sp);
      const double ma_ln = calc_max_abs(ref_lin, got_lin_ns);
      const double ma_ps = calc_max_abs(ref_pag, got_pag_sp);
      const double ma_pn = calc_max_abs(ref_pag, got_pag_ns);
      const double ma_bs = calc_max_abs(ref_bd, got_bd_sp);
      const double ma_bn = calc_max_abs(ref_bd, got_bd_ns);

      const bool ok_c16 =
          (e_rl == cudaSuccess) && (e_ls == cudaSuccess) && (e_ln == cudaSuccess) &&
          (e_rp == cudaSuccess) && (e_ps == cudaSuccess) && (e_pn == cudaSuccess) &&
          (e_br == cudaSuccess) && (e_bs == cudaSuccess) && (e_bn == cudaSuccess) &&
          (e_is == cudaSuccess) && (e_in == cudaSuccess) &&
          vec_match_ok(ms_ls, 0.999999, 2e-4) && (ma_ls < 2e-4) &&
          vec_match_ok(ms_ln, 0.999999, 2e-4) && (ma_ln < 2e-4) &&
          vec_match_ok(ms_ps, 0.999999, 2e-4) && (ma_ps < 2e-4) &&
          vec_match_ok(ms_pn, 0.999999, 2e-4) && (ma_pn < 2e-4) &&
          vec_match_ok(ms_bs, 0.999999, 2e-4) && (ma_bs < 2e-4) &&
          vec_match_ok(ms_bn, 0.999999, 2e-4) && (ma_bn < 2e-4) &&
          (iso_other_sp == 0.0) && (iso_other_ns == 0.0) && (iso_seq0_chg > 1e-2);
      if (!ok_c16) ++failures;
      std::printf(
          " [%s] XQ-KV v2 C=16 Continuous Batching (M=%d mixed, Linear+Paged+SlotIDs, 3-bit, softcap=30): "
          "lin(sp/ns)=%.7f/%.7f(%.1e/%.1e) pag(sp/ns)=%.7f/%.7f(%.1e/%.1e) bd(sp/ns)=%.7f/%.7f(%.1e/%.1e) iso=%.1e/%.1e\n",
          ok_c16 ? "PASS" : "FAIL", cur_M,
          ms_ls.cos, ms_ln.cos, ma_ls, ma_ln,
          ms_ps.cos, ms_pn.cos, ma_ps, ma_pn,
          ms_bs.cos, ms_bn.cos, ma_bs, ma_bn,
          iso_other_sp, iso_other_ns);
      std::fflush(stdout);

      (void)cudaFree(d_q); (void)cudaFree(d_out); (void)cudaFree(d_muk); (void)cudaFree(d_muv);
      (void)cudaFree(d_all_k16); (void)cudaFree(d_all_v16);
      (void)cudaFree(d_kc_lin); (void)cudaFree(d_vc_lin); (void)cudaFree(d_kq_lin); (void)cudaFree(d_vu_lin);
      (void)cudaFree(d_kc_pag); (void)cudaFree(d_vc_pag); (void)cudaFree(d_kq_pag); (void)cudaFree(d_vu_pag);
      (void)cudaFree(d_seqs_lin); (void)cudaFree(d_seqs_pag);
      (void)cudaFree(d_all_pos); (void)cudaFree(d_all_lin_slot); (void)cudaFree(d_all_pag_slot); (void)cudaFree(d_all_seq_id);
      (void)cudaFree(d_cur_tok_seq); (void)cudaFree(d_cur_pos); (void)cudaFree(d_cur_lin_slot); (void)cudaFree(d_bt);
      (void)cudaFree(d_bd_slots); (void)cudaFree(d_bd_pos); (void)cudaFree(d_sc);
    }

    // ---- Test 7d: XQ-KV v2 Multi-Block head_dim=256 & 512 GQA-Split Decode + C=4 Continuous Batching Parity ----
    {
      struct MultiGqaCase { int hd; int nh; int nhkv; };
      const MultiGqaCase mg_cases[] = {
          {256, 8, 2},  // B=2, GQA=4 -> GQA_G=4
          {256, 4, 2},  // B=2, GQA=2 -> GQA_G=2
          {512, 6, 2},  // B=4, GQA=3 -> GQA_G=2 (multi-group + tail g_cnt=1)
      };
      for (const MultiGqaCase& mc : mg_cases) {
        constexpr int bits = 3;
        constexpr int kC = 4;
        constexpr int kSlotStride = 320;
        constexpr int kBtStride = 20;  // 20 * 16 == 320
        constexpr int kTotalPages = kC * kBtStride;
        constexpr int kPoolRows = kTotalPages * 16;
        constexpr int kSinglePref = 280;
        constexpr int kSingleDecM = 4;
        constexpr int kSingleTot = kSinglePref + kSingleDecM;
        constexpr float kSc = 30.0f;
        const int hd = mc.hd;
        const int kNh = mc.nh;
        const int kNhkv = mc.nhkv;
        const int B = hd / 128;
        const int n_sub = kNhkv * B;
        const int code_b = kern::gpu::xq_kv2_code_bytes_128(bits);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::mt19937 mrng(20261232u + static_cast<unsigned>(hd) * 31u + static_cast<unsigned>(kNh) * 7u);
        std::normal_distribution<float> mn(0.0f, 1.0f);

        // --- Part A: Single-seq decode (M=4, prefix_len=280 -> Split-KV & n_splits=1) ---
        std::vector<float> hs_muk(static_cast<size_t>(kNhkv) * hd), hs_muv(static_cast<size_t>(kNhkv) * hd);
        for (int hkv = 0; hkv < kNhkv; ++hkv) {
          for (int d = 0; d < hd; ++d) {
            const size_t off = static_cast<size_t>(hkv) * hd + d;
            hs_muk[off] = 1.5f * std::sin(0.04f * static_cast<float>(d) + 0.8f * static_cast<float>(hkv));
            hs_muv[off] = -1.2f * std::cos(0.03f * static_cast<float>(d) + 0.6f * static_cast<float>(hkv));
          }
        }
        std::vector<__half> hs_k16(static_cast<size_t>(kSingleTot) * kNhkv * hd);
        std::vector<__half> hs_v16(static_cast<size_t>(kSingleTot) * kNhkv * hd);
        std::vector<int32_t> hs_pos(kSingleTot);
        for (int t = 0; t < kSingleTot; ++t) {
          hs_pos[static_cast<size_t>(t)] = t;
          for (int hkv = 0; hkv < kNhkv; ++hkv) {
            for (int d = 0; d < hd; ++d) {
              const size_t mu_off = static_cast<size_t>(hkv) * hd + d;
              const size_t kv_off = (static_cast<size_t>(t) * kNhkv + hkv) * hd + d;
              hs_k16[kv_off] = __float2half_rn(hs_muk[mu_off] + 0.35f * mn(mrng));
              hs_v16[kv_off] = __float2half_rn(hs_muv[mu_off] + 0.35f * mn(mrng));
            }
          }
        }
        std::vector<float> hs_q(static_cast<size_t>(kSingleDecM) * kNh * hd);
        for (float& x : hs_q) x = mn(mrng);

        // --- Part B: Batched C=4 (mixed prefill+decode, linear + paged) ---
        const int h_pref[kC] = {264, 128, 304, 0};
        const int h_tcnt[kC] = {1, 2, 1, 3};
        int cur_M = 0;
        int max_pref = 0;
        int all_toks = 0;
        for (int s = 0; s < kC; ++s) {
          cur_M += h_tcnt[s];
          if (h_pref[s] > max_pref) max_pref = h_pref[s];
          all_toks += h_pref[s] + h_tcnt[s];
        }
        std::vector<int32_t> hb_bt(static_cast<size_t>(kTotalPages));
        for (int i = 0; i < kTotalPages; ++i) hb_bt[static_cast<size_t>(i)] = i;
        std::shuffle(hb_bt.begin(), hb_bt.end(), mrng);

        std::vector<float> hb_muk(static_cast<size_t>(kC) * kNhkv * hd), hb_muv(static_cast<size_t>(kC) * kNhkv * hd);
        for (int s = 0; s < kC; ++s) {
          for (int hkv = 0; hkv < kNhkv; ++hkv) {
            for (int d = 0; d < hd; ++d) {
              const size_t off = (static_cast<size_t>(s) * kNhkv + hkv) * hd + d;
              hb_muk[off] = 1.4f * std::sin(0.05f * static_cast<float>(d) + 1.1f * static_cast<float>(s) + 0.4f * static_cast<float>(hkv));
              hb_muv[off] = -1.3f * std::cos(0.04f * static_cast<float>(d) + 0.7f * static_cast<float>(s) + 0.5f * static_cast<float>(hkv));
            }
          }
        }
        std::vector<kern::gpu::BatchSeqDesc> hb_seqs_lin(kC), hb_seqs_pag(kC);
        std::vector<int32_t> hb_cur_tok_seq(static_cast<size_t>(cur_M));
        std::vector<int32_t> hb_cur_pos(static_cast<size_t>(cur_M));
        std::vector<int32_t> hb_cur_lin_slot(static_cast<size_t>(cur_M));
        int tok_off = 0;
        for (int s = 0; s < kC; ++s) {
          hb_seqs_lin[static_cast<size_t>(s)] = kern::gpu::BatchSeqDesc{tok_off, h_tcnt[s], s * kSlotStride, h_pref[s]};
          hb_seqs_pag[static_cast<size_t>(s)] = kern::gpu::BatchSeqDesc{tok_off, h_tcnt[s], s, h_pref[s]};
          for (int j = 0; j < h_tcnt[s]; ++j) {
            const int m = tok_off + j;
            hb_cur_tok_seq[static_cast<size_t>(m)] = s;
            hb_cur_pos[static_cast<size_t>(m)] = h_pref[s] + j;
            hb_cur_lin_slot[static_cast<size_t>(m)] = s * kSlotStride + h_pref[s] + j;
          }
          tok_off += h_tcnt[s];
        }
        std::vector<__half> hb_k16(static_cast<size_t>(all_toks) * kNhkv * hd);
        std::vector<__half> hb_v16(static_cast<size_t>(all_toks) * kNhkv * hd);
        std::vector<int32_t> hb_pos(static_cast<size_t>(all_toks));
        std::vector<int32_t> hb_lin_slot(static_cast<size_t>(all_toks));
        std::vector<int32_t> hb_pag_slot(static_cast<size_t>(all_toks));
        std::vector<int32_t> hb_seq_id(static_cast<size_t>(all_toks));
        int idx_all = 0;
        for (int s = 0; s < kC; ++s) {
          const int tot_s = h_pref[s] + h_tcnt[s];
          for (int p = 0; p < tot_s; ++p) {
            hb_pos[static_cast<size_t>(idx_all)] = p;
            hb_lin_slot[static_cast<size_t>(idx_all)] = s * kSlotStride + p;
            const int bid = hb_bt[static_cast<size_t>(s * kBtStride + (p >> 4))];
            hb_pag_slot[static_cast<size_t>(idx_all)] = (bid << 4) + (p & 15);
            hb_seq_id[static_cast<size_t>(idx_all)] = s;
            for (int hkv = 0; hkv < kNhkv; ++hkv) {
              for (int d = 0; d < hd; ++d) {
                const size_t mu_off = (static_cast<size_t>(s) * kNhkv + hkv) * hd + d;
                const size_t kv_off = (static_cast<size_t>(idx_all) * kNhkv + hkv) * hd + d;
                hb_k16[kv_off] = __float2half_rn(hb_muk[mu_off] + 0.35f * mn(mrng));
                hb_v16[kv_off] = __float2half_rn(hb_muv[mu_off] + 0.35f * mn(mrng));
              }
            }
            ++idx_all;
          }
        }
        std::vector<float> hb_q(static_cast<size_t>(cur_M) * kNh * hd);
        for (float& x : hb_q) x = mn(mrng);

        const size_t s_out_elems = static_cast<size_t>(kSingleDecM) * kNh * hd;
        const size_t b_out_elems = static_cast<size_t>(cur_M) * kNh * hd;
        const size_t kv_codes_b = static_cast<size_t>(kPoolRows) * static_cast<size_t>(n_sub) * static_cast<size_t>(code_b);
        const size_t kv_qjl_b = static_cast<size_t>(kPoolRows) * static_cast<size_t>(n_sub) * 5ull * sizeof(uint32_t);
        const size_t kv_vu_b = static_cast<size_t>(kPoolRows) * static_cast<size_t>(n_sub) * sizeof(uint16_t);
        const size_t sc_b = static_cast<size_t>(cur_M) * static_cast<size_t>(kNh) * 32ull *
                            (static_cast<size_t>(hd) * sizeof(float) + sizeof(float2)) + 4096ull;

        float *ds_q = nullptr, *db_q = nullptr, *d_out = nullptr;
        float *ds_muk = nullptr, *ds_muv = nullptr, *db_muk = nullptr, *db_muv = nullptr;
        __half *ds_k16 = nullptr, *ds_v16 = nullptr, *db_k16 = nullptr, *db_v16 = nullptr;
        uint8_t *d_kc_lin = nullptr, *d_vc_lin = nullptr, *d_kc_pag = nullptr, *d_vc_pag = nullptr;
        uint32_t *d_kq_lin = nullptr, *d_kq_pag = nullptr;
        uint16_t *d_vu_lin = nullptr, *d_vu_pag = nullptr;
        int32_t *ds_pos = nullptr, *db_pos = nullptr, *db_lin_slot = nullptr, *db_pag_slot = nullptr, *db_seq_id = nullptr;
        int32_t *db_cur_tok_seq = nullptr, *db_cur_pos = nullptr, *db_cur_lin_slot = nullptr, *db_bt = nullptr;
        kern::gpu::BatchSeqDesc *db_seqs_lin = nullptr, *db_seqs_pag = nullptr;
        void* d_sc = nullptr;

        (void)cudaMalloc(&ds_q, hs_q.size() * sizeof(float));
        (void)cudaMalloc(&db_q, hb_q.size() * sizeof(float));
        (void)cudaMalloc(&d_out, b_out_elems * sizeof(float));
        (void)cudaMalloc(&ds_muk, hs_muk.size() * sizeof(float));
        (void)cudaMalloc(&ds_muv, hs_muv.size() * sizeof(float));
        (void)cudaMalloc(&db_muk, hb_muk.size() * sizeof(float));
        (void)cudaMalloc(&db_muv, hb_muv.size() * sizeof(float));
        (void)cudaMalloc(&ds_k16, hs_k16.size() * sizeof(__half));
        (void)cudaMalloc(&ds_v16, hs_v16.size() * sizeof(__half));
        (void)cudaMalloc(&db_k16, hb_k16.size() * sizeof(__half));
        (void)cudaMalloc(&db_v16, hb_v16.size() * sizeof(__half));
        (void)cudaMalloc(&d_kc_lin, kv_codes_b); (void)cudaMalloc(&d_vc_lin, kv_codes_b);
        (void)cudaMalloc(&d_kq_lin, kv_qjl_b);   (void)cudaMalloc(&d_vu_lin, kv_vu_b);
        (void)cudaMalloc(&d_kc_pag, kv_codes_b); (void)cudaMalloc(&d_vc_pag, kv_codes_b);
        (void)cudaMalloc(&d_kq_pag, kv_qjl_b);   (void)cudaMalloc(&d_vu_pag, kv_vu_b);
        (void)cudaMalloc(&ds_pos, hs_pos.size() * sizeof(int32_t));
        (void)cudaMalloc(&db_pos, hb_pos.size() * sizeof(int32_t));
        (void)cudaMalloc(&db_lin_slot, hb_lin_slot.size() * sizeof(int32_t));
        (void)cudaMalloc(&db_pag_slot, hb_pag_slot.size() * sizeof(int32_t));
        (void)cudaMalloc(&db_seq_id, hb_seq_id.size() * sizeof(int32_t));
        (void)cudaMalloc(&db_cur_tok_seq, hb_cur_tok_seq.size() * sizeof(int32_t));
        (void)cudaMalloc(&db_cur_pos, hb_cur_pos.size() * sizeof(int32_t));
        (void)cudaMalloc(&db_cur_lin_slot, hb_cur_lin_slot.size() * sizeof(int32_t));
        (void)cudaMalloc(&db_bt, hb_bt.size() * sizeof(int32_t));
        (void)cudaMalloc(&db_seqs_lin, hb_seqs_lin.size() * sizeof(kern::gpu::BatchSeqDesc));
        (void)cudaMalloc(&db_seqs_pag, hb_seqs_pag.size() * sizeof(kern::gpu::BatchSeqDesc));
        (void)cudaMalloc(&d_sc, sc_b);

        (void)cudaMemcpy(ds_q, hs_q.data(), hs_q.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_q, hb_q.data(), hb_q.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(ds_muk, hs_muk.data(), hs_muk.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(ds_muv, hs_muv.data(), hs_muv.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_muk, hb_muk.data(), hb_muk.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_muv, hb_muv.data(), hb_muv.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(ds_k16, hs_k16.data(), hs_k16.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(ds_v16, hs_v16.data(), hs_v16.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_k16, hb_k16.data(), hb_k16.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_v16, hb_v16.data(), hb_v16.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(ds_pos, hs_pos.data(), hs_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_pos, hb_pos.data(), hb_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_lin_slot, hb_lin_slot.data(), hb_lin_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_pag_slot, hb_pag_slot.data(), hb_pag_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_seq_id, hb_seq_id.data(), hb_seq_id.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_cur_tok_seq, hb_cur_tok_seq.data(), hb_cur_tok_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_cur_pos, hb_cur_pos.data(), hb_cur_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_cur_lin_slot, hb_cur_lin_slot.data(), hb_cur_lin_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_bt, hb_bt.data(), hb_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_seqs_lin, hb_seqs_lin.data(), hb_seqs_lin.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db_seqs_pag, hb_seqs_pag.data(), hb_seqs_pag.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);

        // Part A: Single-seq decode (reuse d_kc_lin..d_vu_lin)
        (void)cudaMemset(d_kc_lin, 0, kv_codes_b); (void)cudaMemset(d_vc_lin, 0, kv_codes_b);
        (void)cudaMemset(d_kq_lin, 0, kv_qjl_b);   (void)cudaMemset(d_vu_lin, 0, kv_vu_b);
        kern::gpu::launch_xq_kv2_quantize_write(
            nullptr, bits, ds_k16, ds_v16, ds_muk, ds_muv,
            kSingleTot, kNhkv, false, kPoolRows, ds_pos, nullptr,
            d_kc_lin, d_kq_lin, d_vc_lin, d_vu_lin,
            nullptr, nullptr, 0, false, hd);

        std::vector<float> ref_s(s_out_elems), got_s_sp(s_out_elems), got_s_ns(s_out_elems);
        auto run_single = [&](bool force_sc, void* sc_ptr, size_t sc_sz, std::vector<float>& dst) -> cudaError_t {
          (void)cudaMemset(d_out, 0, s_out_elems * sizeof(float));
          kern::gpu::launch_flash_attention_xq_kv2(
              nullptr, bits, ds_q, d_kc_lin, d_kq_lin, d_vc_lin, d_vu_lin,
              ds_muk, ds_muv, nullptr, nullptr,
              kSingleDecM, kSinglePref, kNh, kNhkv, attn_scale, kSc,
              false, 0, kPoolRows, ds_pos + kSinglePref, nullptr, nullptr, d_out,
              nullptr, 0, nullptr, nullptr, 0, force_sc, hd, sc_ptr, sc_sz);
          const cudaError_t e = cudaDeviceSynchronize();
          (void)cudaMemcpy(dst.data(), d_out, s_out_elems * sizeof(float), cudaMemcpyDeviceToHost);
          return e;
        };
        const cudaError_t es_r = run_single(true, nullptr, 0, ref_s);
        const cudaError_t es_s = run_single(false, d_sc, sc_b, got_s_sp);
        const cudaError_t es_n = run_single(false, nullptr, 0, got_s_ns);

        // Part B: Batched C=4 (linear + paged)
        (void)cudaMemset(d_kc_lin, 0, kv_codes_b); (void)cudaMemset(d_vc_lin, 0, kv_codes_b);
        (void)cudaMemset(d_kq_lin, 0, kv_qjl_b);   (void)cudaMemset(d_vu_lin, 0, kv_vu_b);
        (void)cudaMemset(d_kc_pag, 0, kv_codes_b); (void)cudaMemset(d_vc_pag, 0, kv_codes_b);
        (void)cudaMemset(d_kq_pag, 0, kv_qjl_b);   (void)cudaMemset(d_vu_pag, 0, kv_vu_b);
        kern::gpu::launch_xq_kv2_quantize_write(
            nullptr, bits, db_k16, db_v16, db_muk, db_muv,
            all_toks, kNhkv, false, kPoolRows, db_pos, db_lin_slot,
            d_kc_lin, d_kq_lin, d_vc_lin, d_vu_lin,
            db_seqs_lin, db_seq_id, kSlotStride, /*use_paged=*/false, hd);
        kern::gpu::launch_xq_kv2_quantize_write(
            nullptr, bits, db_k16, db_v16, db_muk, db_muv,
            all_toks, kNhkv, false, kPoolRows, db_pos, db_pag_slot,
            d_kc_pag, d_kq_pag, d_vc_pag, d_vu_pag,
            db_seqs_pag, db_seq_id, 0, /*use_paged=*/true, hd);

        std::vector<float> ref_bl(b_out_elems), got_bl_sp(b_out_elems), got_bl_ns(b_out_elems);
        std::vector<float> ref_bp(b_out_elems), got_bp_sp(b_out_elems), got_bp_ns(b_out_elems);
        auto run_batch = [&](bool paged, bool force_sc, void* sc_ptr, size_t sc_sz, std::vector<float>& dst) -> cudaError_t {
          (void)cudaMemset(d_out, 0, b_out_elems * sizeof(float));
          kern::gpu::launch_flash_attention_xq_kv2(
              nullptr, bits, db_q,
              paged ? d_kc_pag : d_kc_lin, paged ? d_kq_pag : d_kq_lin,
              paged ? d_vc_pag : d_vc_lin, paged ? d_vu_pag : d_vu_lin,
              db_muk, db_muv,
              paged ? db_seqs_pag : db_seqs_lin, db_cur_tok_seq,
              cur_M, max_pref, kNh, kNhkv, attn_scale, kSc,
              false, 0, kPoolRows, db_cur_pos,
              paged ? nullptr : db_cur_lin_slot, nullptr, d_out,
              paged ? db_bt : nullptr, paged ? kBtStride : 0,
              nullptr, nullptr, paged ? 0 : kSlotStride,
              force_sc, hd, sc_ptr, sc_sz);
          const cudaError_t e = cudaDeviceSynchronize();
          (void)cudaMemcpy(dst.data(), d_out, b_out_elems * sizeof(float), cudaMemcpyDeviceToHost);
          return e;
        };
        const cudaError_t ebl_r = run_batch(false, true, nullptr, 0, ref_bl);
        const cudaError_t ebl_s = run_batch(false, false, d_sc, sc_b, got_bl_sp);
        const cudaError_t ebl_n = run_batch(false, false, nullptr, 0, got_bl_ns);
        const cudaError_t ebp_r = run_batch(true, true, nullptr, 0, ref_bp);
        const cudaError_t ebp_s = run_batch(true, false, d_sc, sc_b, got_bp_sp);
        const cudaError_t ebp_n = run_batch(true, false, nullptr, 0, got_bp_ns);

        const VecMatchStats ms_ss = eval_vec_match(ref_s, got_s_sp);
        const VecMatchStats ms_sn = eval_vec_match(ref_s, got_s_ns);
        const VecMatchStats ms_bls = eval_vec_match(ref_bl, got_bl_sp);
        const VecMatchStats ms_bln = eval_vec_match(ref_bl, got_bl_ns);
        const VecMatchStats ms_bps = eval_vec_match(ref_bp, got_bp_sp);
        const VecMatchStats ms_bpn = eval_vec_match(ref_bp, got_bp_ns);
        const double ma_ss = calc_max_abs(ref_s, got_s_sp);
        const double ma_sn = calc_max_abs(ref_s, got_s_ns);
        const double ma_bls = calc_max_abs(ref_bl, got_bl_sp);
        const double ma_bln = calc_max_abs(ref_bl, got_bl_ns);
        const double ma_bps = calc_max_abs(ref_bp, got_bp_sp);
        const double ma_bpn = calc_max_abs(ref_bp, got_bp_ns);

        const bool ok_mg =
            (es_r == cudaSuccess) && (es_s == cudaSuccess) && (es_n == cudaSuccess) &&
            (ebl_r == cudaSuccess) && (ebl_s == cudaSuccess) && (ebl_n == cudaSuccess) &&
            (ebp_r == cudaSuccess) && (ebp_s == cudaSuccess) && (ebp_n == cudaSuccess) &&
            vec_match_ok(ms_ss, 0.999999, 2e-4) && (ma_ss < 2e-4) &&
            vec_match_ok(ms_sn, 0.999999, 2e-4) && (ma_sn < 2e-4) &&
            vec_match_ok(ms_bls, 0.999999, 2e-4) && (ma_bls < 2e-4) &&
            vec_match_ok(ms_bln, 0.999999, 2e-4) && (ma_bln < 2e-4) &&
            vec_match_ok(ms_bps, 0.999999, 2e-4) && (ma_bps < 2e-4) &&
            vec_match_ok(ms_bpn, 0.999999, 2e-4) && (ma_bpn < 2e-4);
        if (!ok_mg) ++failures;
        std::printf(
            " [%s] XQ-KV v2 Multi-Block GQA-Split (D=%d, H=%d/%d, 3-bit, softcap=30): "
            "single(sp/ns)=%.7f/%.7f(%.1e/%.1e) C4-lin(sp/ns)=%.7f/%.7f(%.1e/%.1e) C4-pag(sp/ns)=%.7f/%.7f(%.1e/%.1e)\n",
            ok_mg ? "PASS" : "FAIL", hd, kNh, kNhkv,
            ms_ss.cos, ms_sn.cos, ma_ss, ma_sn,
            ms_bls.cos, ms_bln.cos, ma_bls, ma_bln,
            ms_bps.cos, ms_bpn.cos, ma_bps, ma_bpn);
        std::fflush(stdout);

        (void)cudaFree(ds_q); (void)cudaFree(db_q); (void)cudaFree(d_out);
        (void)cudaFree(ds_muk); (void)cudaFree(ds_muv); (void)cudaFree(db_muk); (void)cudaFree(db_muv);
        (void)cudaFree(ds_k16); (void)cudaFree(ds_v16); (void)cudaFree(db_k16); (void)cudaFree(db_v16);
        (void)cudaFree(d_kc_lin); (void)cudaFree(d_vc_lin); (void)cudaFree(d_kq_lin); (void)cudaFree(d_vu_lin);
        (void)cudaFree(d_kc_pag); (void)cudaFree(d_vc_pag); (void)cudaFree(d_kq_pag); (void)cudaFree(d_vu_pag);
        (void)cudaFree(ds_pos); (void)cudaFree(db_pos); (void)cudaFree(db_lin_slot); (void)cudaFree(db_pag_slot); (void)cudaFree(db_seq_id);
        (void)cudaFree(db_cur_tok_seq); (void)cudaFree(db_cur_pos); (void)cudaFree(db_cur_lin_slot); (void)cudaFree(db_bt);
        (void)cudaFree(db_seqs_lin); (void)cudaFree(db_seqs_pag); (void)cudaFree(d_sc);
      }
    }

    // ---- Test 7e: XQ-KV v2 Batched Prefill Tensor-Core Parity (C=4, M=4x64, mixed prefix_len, Linear+Paged+Poison) + Short-KV Guard + E2E prefill_batch ----
    {
      constexpr int bits = 3;
      constexpr int kC = 4;
      constexpr int kSeqM = 64;
      constexpr int kCurM = kC * kSeqM;
      constexpr int kNh = 8;
      constexpr int kNhkv = 2;
      constexpr int kHd = 128;
      constexpr int kSlotStride = 128;
      constexpr int kBtStride = 8;  // 8 * 16 == 128 >= max(prefix_len) + kSeqM = 96
      constexpr int kTotalPages = kC * kBtStride;
      constexpr int kPoolRows = kTotalPages * 16;
      constexpr float kSc = 30.0f;
      const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHd));
      const int code_b = kern::gpu::xq_kv2_code_bytes_128(bits);

      const int h_pref[kC] = {0, 32, 0, 16};
      const int h_tcnt[kC] = {kSeqM, kSeqM, kSeqM, kSeqM};
      int max_pref = 0;
      int all_toks = 0;
      for (int s = 0; s < kC; ++s) {
        if (h_pref[s] > max_pref) max_pref = h_pref[s];
        all_toks += h_pref[s] + h_tcnt[s];
      }

      std::mt19937 prng(20261233u);
      std::normal_distribution<float> pn(0.0f, 1.0f);

      std::vector<int32_t> h_bt(static_cast<size_t>(kTotalPages));
      for (int i = 0; i < kTotalPages; ++i) h_bt[static_cast<size_t>(i)] = i;
      std::shuffle(h_bt.begin(), h_bt.end(), prng);

      std::vector<float> h_muk(static_cast<size_t>(kC) * kNhkv * kHd, 0.0f);
      std::vector<float> h_muv(static_cast<size_t>(kC) * kNhkv * kHd, 0.0f);
      for (int s = 0; s < kC; ++s) {
        for (int hkv = 0; hkv < kNhkv; ++hkv) {
          for (int d = 0; d < kHd; ++d) {
            const size_t off = (static_cast<size_t>(s) * kNhkv + hkv) * kHd + d;
            h_muk[off] = 1.5f * std::sin(0.06f * static_cast<float>(d) + 1.4f * static_cast<float>(s) + 0.5f * static_cast<float>(hkv));
            h_muv[off] = -1.3f * std::cos(0.05f * static_cast<float>(d) + 1.1f * static_cast<float>(s) + 0.6f * static_cast<float>(hkv));
          }
        }
      }

      std::vector<kern::gpu::BatchSeqDesc> h_seqs_lin(kC), h_seqs_pag(kC);
      std::vector<int32_t> h_cur_tok_seq(static_cast<size_t>(kCurM));
      std::vector<int32_t> h_cur_pos(static_cast<size_t>(kCurM));
      std::vector<int32_t> h_cur_lin_slot(static_cast<size_t>(kCurM));
      int tok_off = 0;
      for (int s = 0; s < kC; ++s) {
        h_seqs_lin[static_cast<size_t>(s)] = kern::gpu::BatchSeqDesc{tok_off, h_tcnt[s], s * kSlotStride, h_pref[s]};
        h_seqs_pag[static_cast<size_t>(s)] = kern::gpu::BatchSeqDesc{tok_off, h_tcnt[s], s, h_pref[s]};
        for (int j = 0; j < h_tcnt[s]; ++j) {
          const int m = tok_off + j;
          h_cur_tok_seq[static_cast<size_t>(m)] = s;
          h_cur_pos[static_cast<size_t>(m)] = h_pref[s] + j;
          h_cur_lin_slot[static_cast<size_t>(m)] = s * kSlotStride + h_pref[s] + j;
        }
        tok_off += h_tcnt[s];
      }

      std::vector<__half> h_all_k16(static_cast<size_t>(all_toks) * kNhkv * kHd);
      std::vector<__half> h_all_v16(static_cast<size_t>(all_toks) * kNhkv * kHd);
      std::vector<int32_t> h_all_pos(static_cast<size_t>(all_toks));
      std::vector<int32_t> h_all_lin_slot(static_cast<size_t>(all_toks));
      std::vector<int32_t> h_all_pag_slot(static_cast<size_t>(all_toks));
      std::vector<int32_t> h_all_seq_id(static_cast<size_t>(all_toks));
      std::vector<int> seq_all_base(kC, 0);
      int idx_all = 0;
      for (int s = 0; s < kC; ++s) {
        seq_all_base[static_cast<size_t>(s)] = idx_all;
        const int tot_s = h_pref[s] + h_tcnt[s];
        for (int p = 0; p < tot_s; ++p) {
          h_all_pos[static_cast<size_t>(idx_all)] = p;
          h_all_lin_slot[static_cast<size_t>(idx_all)] = s * kSlotStride + p;
          const int bid = h_bt[static_cast<size_t>(s * kBtStride + (p >> 4))];
          h_all_pag_slot[static_cast<size_t>(idx_all)] = (bid << 4) + (p & 15);
          h_all_seq_id[static_cast<size_t>(idx_all)] = s;
          for (int hkv = 0; hkv < kNhkv; ++hkv) {
            for (int d = 0; d < kHd; ++d) {
              const size_t mu_off = (static_cast<size_t>(s) * kNhkv + hkv) * kHd + d;
              const size_t kv_off = (static_cast<size_t>(idx_all) * kNhkv + hkv) * kHd + d;
              h_all_k16[kv_off] = __float2half_rn(h_muk[mu_off] + 0.35f * pn(prng));
              h_all_v16[kv_off] = __float2half_rn(h_muv[mu_off] + 0.35f * pn(prng));
            }
          }
          ++idx_all;
        }
      }

      std::vector<float> h_q(static_cast<size_t>(kCurM) * kNh * kHd);
      for (float& x : h_q) x = pn(prng);

      // Exact CPU golden reference via `xq::kv::*` (per-sequence independent attention + distinct per-slot mu_k/mu_v)
      std::vector<uint8_t> ref_kc(static_cast<size_t>(all_toks) * kNhkv * static_cast<size_t>(code_b), 0u);
      std::vector<uint32_t> ref_kq(static_cast<size_t>(all_toks) * kNhkv * 5ull, 0u);
      std::vector<uint8_t> ref_vc(static_cast<size_t>(all_toks) * kNhkv * static_cast<size_t>(code_b), 0u);
      std::vector<uint16_t> ref_vu(static_cast<size_t>(all_toks) * kNhkv, 0u);
      std::vector<float> ref_vdec(static_cast<size_t>(all_toks) * kNhkv * kHd, 0.0f);
      for (int s = 0; s < kC; ++s) {
        const int tot_s = h_pref[s] + h_tcnt[s];
        const int base_s = seq_all_base[static_cast<size_t>(s)];
        for (int p = 0; p < tot_s; ++p) {
          for (int hkv = 0; hkv < kNhkv; ++hkv) {
            const size_t ho = static_cast<size_t>(base_s + p) * kNhkv + hkv;
            const size_t mu_off = (static_cast<size_t>(s) * kNhkv + hkv) * kHd;
            float kf[kHd], vf[kHd];
            for (int d = 0; d < kHd; ++d) {
              kf[d] = __half2float(h_all_k16[ho * kHd + d]);
              vf[d] = __half2float(h_all_v16[ho * kHd + d]);
            }
            xq::kv::encode_key_head128_tq_qjl_centered(
                kf, h_muk.data() + mu_off, bits, ref_kc.data() + ho * code_b, ref_kq.data() + ho * 5);
            xq::kv::encode_val_head128_centered(
                vf, h_muv.data() + mu_off, bits, ref_vc.data() + ho * code_b, ref_vu[ho]);
            xq::kv::decode_val_head128_centered(
                ref_vc.data() + ho * code_b, ref_vu[ho], h_muv.data() + mu_off, bits, ref_vdec.data() + ho * kHd);
          }
        }
      }
      const size_t out_elems = static_cast<size_t>(kCurM) * kNh * kHd;
      std::vector<float> ref_cpu(out_elems, 0.0f);
      for (int s = 0; s < kC; ++s) {
        const int base_s = seq_all_base[static_cast<size_t>(s)];
        const int q_base = h_seqs_lin[static_cast<size_t>(s)].tok_offset;
        for (int j = 0; j < h_tcnt[s]; ++j) {
          const int m = q_base + j;
          const int pos_m = h_pref[s] + j;
          for (int h = 0; h < kNh; ++h) {
            const int hkv = (h * kNhkv) / kNh;
            const float* qh = h_q.data() + (static_cast<size_t>(m) * kNh + h) * kHd;
            const float* muk = h_muk.data() + (static_cast<size_t>(s) * kNhkv + hkv) * kHd;
            std::vector<double> sc(static_cast<size_t>(pos_m + 1), 0.0);
            double smax = -1e30;
            for (int t = 0; t <= pos_m; ++t) {
              const size_t ho = static_cast<size_t>(base_s + t) * kNhkv + hkv;
              double sv = static_cast<double>(xq::kv::dot_q_key_head128_tq_qjl_centered(
                  qh, muk, bits, ref_kc.data() + ho * code_b, ref_kq.data() + ho * 5)) * static_cast<double>(attn_scale);
              sv = static_cast<double>(kSc) * std::tanh(sv / static_cast<double>(kSc));
              sc[static_cast<size_t>(t)] = sv;
              if (sv > smax) smax = sv;
            }
            double acc[kHd] = {};
            double lsum = 0.0;
            for (int t = 0; t <= pos_m; ++t) {
              const double p = std::exp(sc[static_cast<size_t>(t)] - smax);
              lsum += p;
              const size_t ho = static_cast<size_t>(base_s + t) * kNhkv + hkv;
              const float* vd = ref_vdec.data() + ho * kHd;
              for (int d = 0; d < kHd; ++d) acc[d] += p * static_cast<double>(vd[d]);
            }
            float* dst = ref_cpu.data() + (static_cast<size_t>(m) * kNh + h) * kHd;
            for (int d = 0; d < kHd; ++d) dst[d] = static_cast<float>(acc[d] / lsum);
          }
        }
      }

      const size_t kv_codes_b = static_cast<size_t>(kPoolRows) * kNhkv * static_cast<size_t>(code_b);
      const size_t kv_qjl_b = static_cast<size_t>(kPoolRows) * kNhkv * 5ull * sizeof(uint32_t);
      const size_t kv_vu_b = static_cast<size_t>(kPoolRows) * kNhkv * sizeof(uint16_t);
      const size_t sc_b_seq = 2ull * static_cast<size_t>(max_pref + kSeqM) * static_cast<size_t>(kNhkv) *
                              static_cast<size_t>(kHd) * sizeof(__half) + 4096ull;
      const size_t sc_b = 2ull * static_cast<size_t>(all_toks) * static_cast<size_t>(kNhkv) *
                          static_cast<size_t>(kHd) * sizeof(__half) + 4096ull;

      float *d_q = nullptr, *d_out = nullptr, *d_muk = nullptr, *d_muv = nullptr;
      __half *d_all_k16 = nullptr, *d_all_v16 = nullptr;
      uint8_t *d_kc_lin = nullptr, *d_vc_lin = nullptr, *d_kc_pag = nullptr, *d_vc_pag = nullptr;
      uint32_t *d_kq_lin = nullptr, *d_kq_pag = nullptr;
      uint16_t *d_vu_lin = nullptr, *d_vu_pag = nullptr;
      kern::gpu::BatchSeqDesc *d_seqs_lin = nullptr, *d_seqs_pag = nullptr;
      int32_t *d_all_pos = nullptr, *d_all_lin_slot = nullptr, *d_all_pag_slot = nullptr, *d_all_seq_id = nullptr;
      int32_t *d_cur_tok_seq = nullptr, *d_cur_pos = nullptr, *d_cur_lin_slot = nullptr, *d_bt = nullptr;
      void* d_sc = nullptr;

      (void)cudaMalloc(&d_q, h_q.size() * sizeof(float));
      (void)cudaMalloc(&d_out, out_elems * sizeof(float));
      (void)cudaMalloc(&d_muk, h_muk.size() * sizeof(float));
      (void)cudaMalloc(&d_muv, h_muv.size() * sizeof(float));
      (void)cudaMalloc(&d_all_k16, h_all_k16.size() * sizeof(__half));
      (void)cudaMalloc(&d_all_v16, h_all_v16.size() * sizeof(__half));
      (void)cudaMalloc(&d_kc_lin, kv_codes_b); (void)cudaMalloc(&d_vc_lin, kv_codes_b);
      (void)cudaMalloc(&d_kq_lin, kv_qjl_b);   (void)cudaMalloc(&d_vu_lin, kv_vu_b);
      (void)cudaMalloc(&d_kc_pag, kv_codes_b); (void)cudaMalloc(&d_vc_pag, kv_codes_b);
      (void)cudaMalloc(&d_kq_pag, kv_qjl_b);   (void)cudaMalloc(&d_vu_pag, kv_vu_b);
      (void)cudaMalloc(&d_seqs_lin, h_seqs_lin.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&d_seqs_pag, h_seqs_pag.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&d_all_pos, h_all_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_all_lin_slot, h_all_lin_slot.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_all_pag_slot, h_all_pag_slot.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_all_seq_id, h_all_seq_id.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_cur_tok_seq, h_cur_tok_seq.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_cur_pos, h_cur_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_cur_lin_slot, h_cur_lin_slot.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_sc, sc_b);

      (void)cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_muk, h_muk.data(), h_muk.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_muv, h_muv.data(), h_muv.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_k16, h_all_k16.data(), h_all_k16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_v16, h_all_v16.data(), h_all_v16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seqs_lin, h_seqs_lin.data(), h_seqs_lin.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seqs_pag, h_seqs_pag.data(), h_seqs_pag.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_pos, h_all_pos.data(), h_all_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_lin_slot, h_all_lin_slot.data(), h_all_lin_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_pag_slot, h_all_pag_slot.data(), h_all_pag_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_all_seq_id, h_all_seq_id.data(), h_all_seq_id.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_cur_tok_seq, h_cur_tok_seq.data(), h_cur_tok_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_cur_pos, h_cur_pos.data(), h_cur_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_cur_lin_slot, h_cur_lin_slot.data(), h_cur_lin_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      (void)cudaMemset(d_kc_lin, 0, kv_codes_b); (void)cudaMemset(d_vc_lin, 0, kv_codes_b);
      (void)cudaMemset(d_kq_lin, 0, kv_qjl_b);   (void)cudaMemset(d_vu_lin, 0, kv_vu_b);
      (void)cudaMemset(d_kc_pag, 0, kv_codes_b); (void)cudaMemset(d_vc_pag, 0, kv_codes_b);
      (void)cudaMemset(d_kq_pag, 0, kv_qjl_b);   (void)cudaMemset(d_vu_pag, 0, kv_vu_b);

      kern::gpu::launch_xq_kv2_quantize_write(
          nullptr, bits, d_all_k16, d_all_v16, d_muk, d_muv,
          all_toks, kNhkv, false, kPoolRows, d_all_pos, d_all_lin_slot,
          d_kc_lin, d_kq_lin, d_vc_lin, d_vu_lin,
          d_seqs_lin, d_all_seq_id, kSlotStride, /*use_paged=*/false, kHd);
      kern::gpu::launch_xq_kv2_quantize_write(
          nullptr, bits, d_all_k16, d_all_v16, d_muk, d_muv,
          all_toks, kNhkv, false, kPoolRows, d_all_pos, d_all_pag_slot,
          d_kc_pag, d_kq_pag, d_vc_pag, d_vu_pag,
          d_seqs_pag, d_all_seq_id, 0, /*use_paged=*/true, kHd);

      auto run_bpf = [&](bool paged, bool force_sc, void* sc_ptr, size_t sc_sz, std::vector<float>& dst) -> cudaError_t {
        (void)cudaMemset(d_out, 0, out_elems * sizeof(float));
        kern::gpu::launch_flash_attention_xq_kv2(
            nullptr, bits, d_q,
            paged ? d_kc_pag : d_kc_lin, paged ? d_kq_pag : d_kq_lin,
            paged ? d_vc_pag : d_vc_lin, paged ? d_vu_pag : d_vu_lin,
            d_muk, d_muv,
            paged ? d_seqs_pag : d_seqs_lin, d_cur_tok_seq,
            kCurM, max_pref, kNh, kNhkv, attn_scale, kSc,
            false, 0, kPoolRows, d_cur_pos,
            paged ? nullptr : d_cur_lin_slot, nullptr, d_out,
            paged ? d_bt : nullptr, paged ? kBtStride : 0,
            nullptr, nullptr, paged ? 0 : kSlotStride,
            force_sc, kHd, sc_ptr, sc_sz,
            /*d_batch_slot_ids=*/nullptr, /*single_slot_id=*/0,
            paged ? h_seqs_pag.data() : h_seqs_lin.data(), kC, kSeqM);
        const cudaError_t e = cudaDeviceSynchronize();
        (void)cudaMemcpy(dst.data(), d_out, out_elems * sizeof(float), cudaMemcpyDeviceToHost);
        return e;
      };

      std::vector<float> got_lin_tc(out_elems), got_pag_tc(out_elems), got_pag_tc_seq(out_elems),
          got_pag_inl(out_elems), got_lin_sc(out_elems);
      const cudaError_t e_ltc = run_bpf(false, false, d_sc, sc_b, got_lin_tc);
      const cudaError_t e_ptc = run_bpf(true, false, d_sc, sc_b, got_pag_tc);
      const cudaError_t e_ptc_seq = run_bpf(true, false, d_sc, sc_b_seq, got_pag_tc_seq);
      const cudaError_t e_pin = run_bpf(true, false, nullptr, 0, got_pag_inl);
      const cudaError_t e_lsc = run_bpf(false, true, nullptr, 0, got_lin_sc);

      // Cross-sequence poison slot isolation: poison slot 0 mu_k/mu_v + linear slot 0 + paged slot 0 blocks!
      std::vector<float> h_poison(static_cast<size_t>(kNhkv) * kHd, 89.0f);
      (void)cudaMemcpy(d_muk, h_poison.data(), h_poison.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_muv, h_poison.data(), h_poison.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemset(d_kc_lin, 0x55, static_cast<size_t>(kSlotStride) * kNhkv * static_cast<size_t>(code_b));
      (void)cudaMemset(d_vc_lin, 0xAA, static_cast<size_t>(kSlotStride) * kNhkv * static_cast<size_t>(code_b));
      (void)cudaMemset(d_kq_lin, 0x3C, static_cast<size_t>(kSlotStride) * kNhkv * 5ull * sizeof(uint32_t));
      (void)cudaMemset(d_vu_lin, 0x3C, static_cast<size_t>(kSlotStride) * kNhkv * sizeof(uint16_t));
      for (int p = 0; p < kBtStride; ++p) {
        const size_t blk_row = static_cast<size_t>(h_bt[static_cast<size_t>(p)]) * 16ull;
        (void)cudaMemset(d_kc_pag + blk_row * kNhkv * static_cast<size_t>(code_b), 0x55,
                         16ull * kNhkv * static_cast<size_t>(code_b));
        (void)cudaMemset(d_vc_pag + blk_row * kNhkv * static_cast<size_t>(code_b), 0xAA,
                         16ull * kNhkv * static_cast<size_t>(code_b));
        (void)cudaMemset(d_kq_pag + blk_row * kNhkv * 5ull, 0x3C,
                         16ull * kNhkv * 5ull * sizeof(uint32_t));
        (void)cudaMemset(d_vu_pag + blk_row * kNhkv, 0x3C,
                         16ull * kNhkv * sizeof(uint16_t));
      }
      std::vector<float> iso_lin(out_elems), iso_pag(out_elems);
      const cudaError_t e_il = run_bpf(false, false, d_sc, sc_b, iso_lin);
      const cudaError_t e_ip = run_bpf(true, false, d_sc, sc_b, iso_pag);

      const size_t seq0_elems = static_cast<size_t>(kSeqM) * kNh * kHd;
      const double iso_lin_leak = calc_max_abs(got_lin_tc, iso_lin, seq0_elems, out_elems);
      const double iso_pag_leak = calc_max_abs(got_pag_tc, iso_pag, seq0_elems, out_elems);
      const double iso_lin_s0 = calc_max_abs(got_lin_tc, iso_lin, 0, seq0_elems);
      const double iso_pag_s0 = calc_max_abs(got_pag_tc, iso_pag, 0, seq0_elems);

      const VecMatchStats ms_ltc = eval_vec_match(ref_cpu, got_lin_tc);
      const VecMatchStats ms_ptc = eval_vec_match(ref_cpu, got_pag_tc);
      const VecMatchStats ms_ptc_seq = eval_vec_match(ref_cpu, got_pag_tc_seq);
      const VecMatchStats ms_pin = eval_vec_match(ref_cpu, got_pag_inl);
      const VecMatchStats ms_lsc = eval_vec_match(ref_cpu, got_lin_sc);

      // Part B: Short-KV small-batch under-occupancy guard parity (`M=4, prefix=128 < 256, H=32/8`)
      bool ok_short_guard = true;
      {
        constexpr int sNh = 32, sNhkv = 8, sM = 4, sPref = 128, sTot = sPref + sM;
        std::vector<float> sq(static_cast<size_t>(sM) * sNh * kHd);
        for (float& x : sq) x = pn(prng);
        std::vector<__half> sk(static_cast<size_t>(sTot) * sNhkv * kHd), sv(static_cast<size_t>(sTot) * sNhkv * kHd);
        std::vector<int32_t> spos(static_cast<size_t>(sTot));
        for (int i = 0; i < sTot; ++i) spos[static_cast<size_t>(i)] = i;
        for (size_t i = 0; i < sk.size(); ++i) {
          sk[i] = __float2half_rn(0.4f * pn(prng));
          sv[i] = __float2half_rn(0.4f * pn(prng));
        }
        float *dsq = nullptr, *dso = nullptr;
        __half *dsk = nullptr, *dsv = nullptr;
        int32_t* dspos = nullptr;
        uint8_t *dskc = nullptr, *dsvc = nullptr;
        uint32_t* dskq = nullptr;
        uint16_t* dsvu = nullptr;
        const size_t s_out_e = static_cast<size_t>(sM) * sNh * kHd;
        (void)cudaMalloc(&dsq, sq.size() * sizeof(float));
        (void)cudaMalloc(&dso, s_out_e * sizeof(float));
        (void)cudaMalloc(&dsk, sk.size() * sizeof(__half));
        (void)cudaMalloc(&dsv, sv.size() * sizeof(__half));
        (void)cudaMalloc(&dspos, spos.size() * sizeof(int32_t));
        (void)cudaMalloc(&dskc, static_cast<size_t>(sTot) * sNhkv * static_cast<size_t>(code_b));
        (void)cudaMalloc(&dsvc, static_cast<size_t>(sTot) * sNhkv * static_cast<size_t>(code_b));
        (void)cudaMalloc(&dskq, static_cast<size_t>(sTot) * sNhkv * 5ull * sizeof(uint32_t));
        (void)cudaMalloc(&dsvu, static_cast<size_t>(sTot) * sNhkv * sizeof(uint16_t));
        (void)cudaMemcpy(dsq, sq.data(), sq.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dsk, sk.data(), sk.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dsv, sv.data(), sv.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dspos, spos.data(), spos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        kern::gpu::launch_xq_kv2_quantize_write(
            nullptr, bits, dsk, dsv, nullptr, nullptr, sTot, sNhkv, false, sTot,
            dspos, nullptr, dskc, dskq, dsvc, dsvu);
        std::vector<float> so_ref(s_out_e), so_auto(s_out_e);
        (void)cudaMemset(dso, 0, s_out_e * sizeof(float));
        kern::gpu::launch_flash_attention_xq_kv2(
            nullptr, bits, dsq, dskc, dskq, dsvc, dsvu, nullptr, nullptr,
            nullptr, nullptr, sM, sPref, sNh, sNhkv, attn_scale, 0.0f,
            false, 0, sTot, dspos + sPref, nullptr, nullptr, dso,
            nullptr, 0, nullptr, nullptr, 0, /*force_scalar=*/true, kHd);
        const cudaError_t es0 = cudaDeviceSynchronize();
        (void)cudaMemcpy(so_ref.data(), dso, s_out_e * sizeof(float), cudaMemcpyDeviceToHost);

        (void)cudaMemset(dso, 0, s_out_e * sizeof(float));
        kern::gpu::launch_flash_attention_xq_kv2(
            nullptr, bits, dsq, dskc, dskq, dsvc, dsvu, nullptr, nullptr,
            nullptr, nullptr, sM, sPref, sNh, sNhkv, attn_scale, 0.0f,
            false, 0, sTot, dspos + sPref, nullptr, nullptr, dso,
            nullptr, 0, nullptr, nullptr, 0, /*force_scalar=*/false, kHd, d_sc, sc_b);
        const cudaError_t es1 = cudaDeviceSynchronize();
        (void)cudaMemcpy(so_auto.data(), dso, s_out_e * sizeof(float), cudaMemcpyDeviceToHost);

        const kern::gpu::AxdGpuDevInfo ginfo = kern::gpu::axd_current_gpu_info();
        const int sm_cnt = (ginfo.sms > 0) ? ginfo.sms : 80;
        const bool gqa_ran = kern::gpu::launch_flash_attention_xq_kv2_gqa4_split(
            nullptr, bits, dsq, dskc, dskq, dsvc, dsvu, nullptr, nullptr,
            sM, sPref, sNh, sNhkv, attn_scale, 0.0f, false, 0, sTot,
            dspos + sPref, nullptr, nullptr, dso, nullptr, nullptr, d_sc, sc_b);
        const cudaError_t es2 = cudaDeviceSynchronize();
        const char* ns_env = std::getenv("VX_XQ_KV2_NO_SPLIT_DECODE");
        const bool split_dis = (ns_env != nullptr && ns_env[0] == '1');
        const bool guard_dir_ok = split_dis ? (!gqa_ran) : ((sm_cnt > 32) ? (!gqa_ran) : gqa_ran);
        const VecMatchStats ms_sg = eval_vec_match(so_ref, so_auto);
        ok_short_guard = (es0 == cudaSuccess) && (es1 == cudaSuccess) && (es2 == cudaSuccess) &&
                         guard_dir_ok && vec_match_ok(ms_sg, 0.999999, 2e-4);
        (void)cudaFree(dsq); (void)cudaFree(dso); (void)cudaFree(dsk); (void)cudaFree(dsv);
        (void)cudaFree(dspos); (void)cudaFree(dskc); (void)cudaFree(dsvc); (void)cudaFree(dskq); (void)cudaFree(dsvu);
      }

      // Part C: HybridDenseEngine 2L E2E Chunked `prefill_batch` (`tok_count = 24 + 20 >= 16`, SWA=16 + Global, Linear & Paged)
      double e2e_kl_lin = 0.0, e2e_kl_pag = 0.0;
      bool ok_e2e_bpf = true;
      {
        auto rw_bp = ref::make_synthetic_muse_glimmer_fitq(
            /*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256,
            static_cast<uint32_t>(vx::GgmlType::VXQ_T2), /*swa=*/16, true);
        for (int l = 0; l < 2; ++l) rw_bp.spec.layers[l].has_attn_gate = false;
        plan::HardwareEnvelope hw_bp = plan::make_preset_card("v100-16g");
        std::vector<int32_t> s0_c1(24), s0_c2(20), s1_c1(24), s1_c2(20);
        for (int i = 0; i < 24; ++i) {
          s0_c1[static_cast<size_t>(i)] = (i * 11 + 5) % 256;
          s1_c1[static_cast<size_t>(i)] = (i * 17 + 19) % 256;
        }
        for (int i = 0; i < 20; ++i) {
          s0_c2[static_cast<size_t>(i)] = (i * 13 + 71) % 256;
          s1_c2[static_cast<size_t>(i)] = (i * 23 + 37) % 256;
        }
        for (const bool paged_e2e : {false, true}) {
          plan::PlanOptions po_bp;
          po_bp.max_context = 128;
          po_bp.max_slots = 2;
          po_bp.kv_fp8_or_q8 = false;
          po_bp.kv_xq_bits = bits;
          engine::EngineConfig cfg_bp;
          cfg_bp.device = device;
          cfg_bp.max_context = 128;
          cfg_bp.max_slots = 2;
          cfg_bp.exact_fp32_fitq = true;
          cfg_bp.kv_xq_bits = bits;
          cfg_bp.paged_kv_pool_tokens = paged_e2e ? 256 : 0;
          auto sp_bp = plan::build_split_plan(rw_bp.spec, hw_bp, po_bp);
          if (!paged_e2e) {
            sp_bp.paged_kv_global_blocks = 0;
            sp_bp.paged_kv_swa_blocks = 0;
          }
          engine::HybridDenseEngine eng_bp(rw_bp, sp_bp, cfg_bp);

          std::vector<float> lg_s0_ref(256), lg_s1_ref(256), lg_s0_bat(256), lg_s1_bat(256);
          (void)eng_bp.prefill_slot(0, s0_c1, nullptr);
          (void)eng_bp.prefill_slot(0, s0_c2, lg_s0_ref.data());
          (void)eng_bp.prefill_slot(1, s1_c1, nullptr);
          (void)eng_bp.prefill_slot(1, s1_c2, lg_s1_ref.data());

          eng_bp.reset_slot_kv(0);
          eng_bp.reset_slot_kv(1);
          const engine::BatchPrefillSlice sl_c1[2] = {{0, s0_c1, false}, {1, s1_c1, false}};
          const engine::BatchPrefillSlice sl_c2[2] = {{0, s0_c2, true}, {1, s1_c2, true}};
          int32_t am1[2] = {-1, -1}, am2[2] = {-1, -1};
          const int nf1 = eng_bp.prefill_batch(sl_c1, am1, /*keep_device_logits=*/false);
          const int nf2 = eng_bp.prefill_batch(sl_c2, am2, /*keep_device_logits=*/true);
          eng_bp.copy_logit_row(0, lg_s0_bat.data());
          eng_bp.copy_logit_row(1, lg_s1_bat.data());
          const double kl0 = kl_divergence_logits(lg_s0_ref.data(), lg_s0_bat.data(), 256);
          const double kl1 = kl_divergence_logits(lg_s1_ref.data(), lg_s1_bat.data(), 256);
          const double kl_m = std::max(kl0, kl1);
          if (paged_e2e) e2e_kl_pag = kl_m;
          else e2e_kl_lin = kl_m;
          if (!(nf1 == 0 && nf2 == 2 && std::isfinite(kl0) && std::isfinite(kl1) && kl_m < 5e-4)) {
            ok_e2e_bpf = false;
          }
        }
      }

      const bool ok_7e =
          (e_ltc == cudaSuccess) && (e_ptc == cudaSuccess) && (e_ptc_seq == cudaSuccess) &&
          (e_pin == cudaSuccess) && (e_lsc == cudaSuccess) &&
          (e_il == cudaSuccess) && (e_ip == cudaSuccess) &&
          vec_match_ok(ms_ltc, 0.9999, 1e-2) && vec_match_ok(ms_ptc, 0.9999, 1e-2) &&
          vec_match_ok(ms_ptc_seq, 0.9999, 1e-2) &&
          vec_match_ok(ms_pin, 0.9999, 1e-2) && vec_match_ok(ms_lsc, 0.99999, 1e-3) &&
          (iso_lin_leak == 0.0) && (iso_pag_leak == 0.0) &&
          (iso_lin_s0 > 1e-2) && (iso_pag_s0 > 1e-2) &&
          ok_short_guard && ok_e2e_bpf;
      if (!ok_7e) ++failures;
      std::printf(
          " [%s] XQ-KV v2 Batched Prefill TC (C=4, M=4x64, pref={0,32,0,16}, 3-bit, softcap=30): "
          "lin_tc=%.6f pag_tc=%.6f pag_inl=%.6f sc=%.6f iso(lin/pag)=%.1e/%.1e guard=%d e2e_KL(lin/pag)=%.2e/%.2e\n",
          ok_7e ? "PASS" : "FAIL",
          ms_ltc.cos, ms_ptc.cos, ms_pin.cos, ms_lsc.cos,
          iso_lin_leak, iso_pag_leak, ok_short_guard ? 1 : 0, e2e_kl_lin, e2e_kl_pag);
      std::fflush(stdout);

      (void)cudaFree(d_q); (void)cudaFree(d_out); (void)cudaFree(d_muk); (void)cudaFree(d_muv);
      (void)cudaFree(d_all_k16); (void)cudaFree(d_all_v16);
      (void)cudaFree(d_kc_lin); (void)cudaFree(d_vc_lin); (void)cudaFree(d_kq_lin); (void)cudaFree(d_vu_lin);
      (void)cudaFree(d_kc_pag); (void)cudaFree(d_vc_pag); (void)cudaFree(d_kq_pag); (void)cudaFree(d_vu_pag);
      (void)cudaFree(d_seqs_lin); (void)cudaFree(d_seqs_pag);
      (void)cudaFree(d_all_pos); (void)cudaFree(d_all_lin_slot); (void)cudaFree(d_all_pag_slot); (void)cudaFree(d_all_seq_id);
      (void)cudaFree(d_cur_tok_seq); (void)cudaFree(d_cur_pos); (void)cudaFree(d_cur_lin_slot); (void)cudaFree(d_bt);
      (void)cudaFree(d_sc);
    }

    // ---- Test 8: XQ-KV v2 2-Layer Dense E2E (Single + Tree Commit + C=2 Multi-Slot Isolation) ----
    {
      auto rw = ref::make_synthetic_muse_glimmer_fitq(
          /*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256,
          static_cast<uint32_t>(vx::GgmlType::VXQ_T2), /*swa=*/16, true);
      for (int l = 0; l < 2; ++l) rw.spec.layers[l].has_attn_gate = false;
      plan::HardwareEnvelope hw = plan::make_preset_card("v100-16g");
      plan::PlanOptions po_ref;
      po_ref.max_context = 128;
      po_ref.kv_fp8_or_q8 = false;
      engine::EngineConfig cfg_ref;
      cfg_ref.device = device;
      cfg_ref.max_context = 128;
      cfg_ref.exact_fp32_fitq = true;
      cfg_ref.kv_int8_override = 0;
      engine::HybridDenseEngine eng_f16(rw, plan::build_split_plan(rw.spec, hw, po_ref), cfg_ref);
      const std::vector<int32_t> p0 = {5, 17, 42, 99, 12, 3, 64, 128, 7, 23, 55, 101};
      const std::vector<int32_t> p1 = {9, 31, 77, 13, 88, 4, 19, 200, 11, 45, 66, 120};
      const std::vector<int32_t> dec_toks = {21, 37, 81, 14};
      std::vector<float> lg_f16(256);
      (void)eng_f16.prefill(p0, nullptr);
      for (int32_t tk : dec_toks) (void)eng_f16.decode_one(tk, lg_f16.data());

      for (const int bits : {4, 3, 2}) {
        plan::PlanOptions po;
        po.max_context = 128;
        po.max_slots = 2;
        po.kv_fp8_or_q8 = false;
        po.kv_xq_bits = bits;
        engine::EngineConfig cfg;
        cfg.device = device;
        cfg.max_context = 128;
        cfg.max_slots = 2;
        cfg.exact_fp32_fitq = true;
        cfg.kv_xq_bits = bits;
        engine::HybridDenseEngine eng(rw, plan::build_split_plan(rw.spec, hw, po), cfg);

        // Single-slot prefill + 4x decode_one (triggers CUDA Graph decode capture on step 2!) + post-commit probe
        constexpr int32_t kPostCommitTok = 53;
        std::vector<float> lg_ar(256), lg_ar_next(256);
        (void)eng.prefill_slot(0, p0, nullptr);
        for (int32_t tk : dec_toks) (void)eng.decode_one(tk, lg_ar.data());
        (void)eng.decode_one(kPostCommitTok, lg_ar_next.data());

        // Tree verify + commit_tree_path parity vs sequential decode_one (incl. post-commit KV copy verification!)
        eng.reset_slot_kv(0);
        (void)eng.prefill_slot(0, p0, nullptr);
        engine::TreeWindow tw;
        tw.tokens = dec_toks;
        tw.parent = {0, 0, 1, 2};
        std::vector<int32_t> am_tree(dec_toks.size());
        std::vector<float> lg_tree(dec_toks.size() * 256);
        eng.evaluate_tree(tw, am_tree.data(), lg_tree.data(), nullptr);
        eng.commit_tree_path(std::vector<int32_t>{0, 1, 2, 3});
        std::vector<float> lg_tree_next(256);
        (void)eng.decode_one(kPostCommitTok, lg_tree_next.data());
        const double tree_kl = kl_divergence_logits(
            lg_ar.data(), lg_tree.data() + (dec_toks.size() - 1) * 256, 256);
        const double post_commit_kl = kl_divergence_logits(lg_ar_next.data(), lg_tree_next.data(), 256);
        const bool reuse_disabled = !eng.can_reuse_kv_prefix(4);

        // C=2 multi-slot batch isolation (prefill_batch + evaluate_batch + commit_batch_paths with distinct prompts/means!)
        eng.reset_slot_kv(0);
        eng.reset_slot_kv(1);
        const engine::BatchPrefillSlice bp_slices[2] = {{0, p0, true}, {1, p1, true}};
        int32_t bp_am[2] = {-1, -1};
        const int bp_nfin = eng.prefill_batch(bp_slices, bp_am, /*keep_device_logits=*/false);
        std::vector<float> lg_s0_batch(256);
        for (size_t si = 0; si < dec_toks.size(); ++si) {
          std::vector<engine::BatchSeqWindow> bw(2);
          bw[0].slot_id = 0; bw[0].tokens = {dec_toks[si]};
          bw[1].slot_id = 1; bw[1].tokens = {static_cast<int32_t>((dec_toks[si] + 5) % 256)};
          int32_t bam[2] = {};
          eng.evaluate_batch(bw, bam, /*keep_device_logits=*/true);
          if (si + 1 == dec_toks.size()) eng.copy_logit_row(0, lg_s0_batch.data());
          std::vector<engine::BatchSlotCommit> bc(2);
          bc[0].slot_id = 0; bc[0].accepted_nodes = {0};
          bc[1].slot_id = 1; bc[1].accepted_nodes = {0};
          eng.commit_batch_paths(bc);
        }
        const double batch_kl = kl_divergence_logits(lg_ar.data(), lg_s0_batch.data(), 256);
        const double vs_f16_kl = kl_divergence_logits(lg_f16.data(), lg_ar.data(), 256);
        bool fin = true;
        for (float v : lg_ar) if (!std::isfinite(v)) fin = false;
        for (float v : lg_s0_batch) if (!std::isfinite(v)) fin = false;
        const bool ok_e2e = fin && (eng.kv_xq_bits() == bits) && eng.supports_batched_prefill() && (bp_nfin == 2) &&
                            reuse_disabled && (tree_kl < 1e-4) && (post_commit_kl < 1e-4) &&
                            (batch_kl < 1e-4) && (vs_f16_kl < 0.25);
        if (!ok_e2e) ++failures;
        std::printf(" [%s] XQ-KV v2 (%d-bit) 2L E2E (Tree+Commit+PostCommit+BatchedPrefill+C=2): tree_KL=%.2e, post_KL=%.2e, c2_iso_KL=%.2e, vs_FP16_KL=%.2e\n",
                    ok_e2e ? "PASS" : "FAIL", bits, tree_kl, post_commit_kl, batch_kl, vs_f16_kl);
        std::fflush(stdout);
      }

      // ---- Test 8b: XQ-KV v2 TP=2 Multi-GPU E2E Parity vs Single-GPU (when >= 2 CUDA GPUs visible) ----
      int n_devs = 0;
      if (cudaGetDeviceCount(&n_devs) == cudaSuccess && n_devs >= 2) {
        const int dev0 = device;
        const int dev1 = (device == 0) ? 1 : 0;
        plan::PlanOptions po1;
        po1.max_context = 128;
        po1.kv_fp8_or_q8 = false;
        po1.kv_xq_bits = 3;
        engine::EngineConfig cfg1;
        cfg1.device = dev0;
        cfg1.max_context = 128;
        cfg1.exact_fp32_fitq = true;
        cfg1.kv_xq_bits = 3;
        engine::HybridDenseEngine eng1(rw, plan::build_split_plan(rw.spec, hw, po1), cfg1);
        std::vector<float> lg_s1(256), lg_s1_next(256);
        (void)eng1.prefill(p0, nullptr);
        for (int32_t tk : dec_toks) (void)eng1.decode_one(tk, lg_s1.data());
        (void)eng1.decode_one(53, lg_s1_next.data());

        plan::PlanOptions po2 = po1;
        po2.max_slots = 2;
        po2.devices = {dev0, dev1};
        po2.tp_world = 2;
        po2.parallel_pref = plan::ParallelPref::TensorParallel;
        engine::EngineConfig cfg2 = cfg1;
        cfg2.max_slots = 2;
        cfg2.devices = {dev0, dev1};
        engine::HybridDenseEngine eng2(rw, plan::build_split_plan(rw.spec, hw, po2), cfg2);
        std::vector<float> lg_tp(256), lg_tp_next(256);
        (void)eng2.prefill(p0, nullptr);
        for (int32_t tk : dec_toks) (void)eng2.decode_one(tk, lg_tp.data());
        (void)eng2.decode_one(53, lg_tp_next.data());

        // Also test TP=2 tree verify + commit_tree_path!
        eng2.reset_kv();
        (void)eng2.prefill(p0, nullptr);
        engine::TreeWindow tw2;
        tw2.tokens = dec_toks;
        tw2.parent = {0, 0, 1, 2};
        std::vector<int32_t> am2(dec_toks.size());
        std::vector<float> lgt2(dec_toks.size() * 256);
        eng2.evaluate_tree(tw2, am2.data(), lgt2.data(), nullptr);
        eng2.commit_tree_path(std::vector<int32_t>{0, 1, 2, 3});
        std::vector<float> lg_tp_tree_next(256);
        (void)eng2.decode_one(53, lg_tp_tree_next.data());

        // Regression (R1 P0-1): TP=2 prefill_slot(1) with max_slots=2 must match single-GPU prefill(p1) without OOB mu!
        eng1.reset_kv();
        std::vector<float> lg_s1_p1(256), lg_tp_s1(256);
        (void)eng1.prefill(p1, lg_s1_p1.data());
        eng2.reset_slot_kv(0);
        eng2.reset_slot_kv(1);
        (void)eng2.prefill_slot(0, p0, nullptr);
        (void)eng2.prefill_slot(1, p1, lg_tp_s1.data());

        // Regression (R1 P1-2): Sequential 32-tok requests sharing identical 16-tok prefix but distinct 16-tok suffix
        // must NOT deduplicate physical KV pages across different per-request mean vectors!
        std::vector<int32_t> req_a(32), req_b(32);
        for (int i = 0; i < 16; ++i) {
          req_a[static_cast<size_t>(i)] = 10 + i;
          req_b[static_cast<size_t>(i)] = 10 + i;
        }
        for (int i = 0; i < 16; ++i) {
          req_a[static_cast<size_t>(16 + i)] = 60 + i * 3;
          req_b[static_cast<size_t>(16 + i)] = 150 + i * 5;
        }
        eng1.reset_kv();
        std::vector<float> lg_s1_seqb(256), lg_tp_seqb(256);
        (void)eng1.prefill(req_b, nullptr);
        (void)eng1.decode_one(77, lg_s1_seqb.data());
        eng2.reset_slot_kv(0);
        (void)eng2.prefill_slot(0, req_a, nullptr);
        eng2.reset_slot_kv(0);
        (void)eng2.prefill_slot(0, req_b, nullptr);
        (void)eng2.decode_one(77, lg_tp_seqb.data());

        // Regression (R1 P1-5): Mixed-type TP (ffn_gate/up=VXQ_T2, ffn_down=GGML_NVFP4) on fast WMMA path
        // must NOT feed stale rotated FP16 buffer into NVFP4 decode!
        auto rw_mix = rw;
        auto rw_nvfp4 = ref::make_synthetic_muse_glimmer_fitq(
            /*n_layer=*/2, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/256,
            static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4), /*swa=*/16, true);
        for (int l = 0; l < 2; ++l) {
          rw_mix.layers[static_cast<size_t>(l)].ffn_down = rw_nvfp4.layers[static_cast<size_t>(l)].ffn_down;
        }
        plan::PlanOptions po_m1 = po1;
        po_m1.kv_xq_bits = 0;
        engine::EngineConfig cfg_m1 = cfg1;
        cfg_m1.exact_fp32_fitq = false;
        cfg_m1.kv_xq_bits = 0;
        cfg_m1.kv_int8_override = 0;
        engine::HybridDenseEngine eng_m1(rw_mix, plan::build_split_plan(rw_mix.spec, hw, po_m1), cfg_m1);
        plan::PlanOptions po_m2 = po_m1;
        po_m2.devices = {dev0, dev1};
        po_m2.tp_world = 2;
        po_m2.parallel_pref = plan::ParallelPref::TensorParallel;
        engine::EngineConfig cfg_m2 = cfg_m1;
        cfg_m2.devices = {dev0, dev1};
        engine::HybridDenseEngine eng_m2(rw_mix, plan::build_split_plan(rw_mix.spec, hw, po_m2), cfg_m2);
        std::vector<float> lg_m1(256), lg_m2(256);
        (void)eng_m1.prefill(p0, nullptr);
        (void)eng_m1.decode_one(21, lg_m1.data());
        (void)eng_m2.prefill(p0, nullptr);
        (void)eng_m2.decode_one(21, lg_m2.data());

        const double tp_ar_kl = kl_divergence_logits(lg_s1.data(), lg_tp.data(), 256);
        const double tp_post_kl = kl_divergence_logits(lg_s1_next.data(), lg_tp_next.data(), 256);
        const double tp_tree_kl = kl_divergence_logits(lg_tp_next.data(), lg_tp_tree_next.data(), 256);
        const double tp_slot1_kl = kl_divergence_logits(lg_s1_p1.data(), lg_tp_s1.data(), 256);
        const double tp_seqb_kl = kl_divergence_logits(lg_s1_seqb.data(), lg_tp_seqb.data(), 256);
        const double tp_mix_nvfp4_kl = kl_divergence_logits(lg_m1.data(), lg_m2.data(), 256);
        const bool ok_tp = (eng2.kv_xq_bits() == 3) && (tp_ar_kl < 1e-4) && (tp_post_kl < 1e-4) &&
                           (tp_tree_kl < 1e-4) && (tp_slot1_kl < 1e-4) && (tp_seqb_kl < 1e-4) &&
                           (tp_mix_nvfp4_kl < 1e-3);
        if (!ok_tp) ++failures;
        std::printf(" [%s] XQ-KV v2 (3-bit) TP=2 Multi-GPU E2E vs Single-GPU: ar_KL=%.2e, post_KL=%.2e, tree_KL=%.2e, slot1_KL=%.2e, seqAB_KL=%.2e, mixNVFP4_KL=%.2e\n",
                    ok_tp ? "PASS" : "FAIL", tp_ar_kl, tp_post_kl, tp_tree_kl, tp_slot1_kl, tp_seqb_kl, tp_mix_nvfp4_kl);
        std::fflush(stdout);
      }
    }
  };
  if (const char* only_xq = std::getenv("AXD_KCHECK_ONLY_XQ"); only_xq != nullptr && only_xq[0] == '1') {
    run_xq_v22_suite();
    std::printf("================================================================================\n");
    std::printf(" kcheck XQ-v2.2 summary: %d failure(s)\n", failures);
    std::printf("================================================================================\n");
    return failures == 0 ? 0 : 1;
  }

  std::mt19937 rng(1337);
  std::normal_distribution<float> nd(0.0f, 0.05f);

  // ---- Suite 1: All 6 FITQ-128 Tiers (Encoder SQNR + AVX2 Bit-Invariance + Volta sm_70 FP16 WMMA + dp4a + sm_86 IMMA) ----
  const int N = 128;
  const int K = 512;
  const int M = 16;
  std::vector<float> w_f32(static_cast<size_t>(N) * K);
  std::vector<float> x_f32(static_cast<size_t>(M) * K);
  for (float& v : w_f32) v = nd(rng);
  for (float& v : x_f32) v = nd(rng) * 8.0f;

  float *d_x = nullptr, *d_y_imma = nullptr, *d_y_wmma = nullptr, *d_y_dp4a = nullptr, *d_y_exact = nullptr, *d_x_rot = nullptr, *d_x_sum = nullptr;
  __half* d_x_rot_f16 = nullptr;
  kern::gpu::FitqAct128* d_xq = nullptr;
  (void)cudaMalloc(&d_x, x_f32.size() * sizeof(float));
  (void)cudaMalloc(&d_y_imma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_wmma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_dp4a, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_exact, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_xq, static_cast<size_t>(M) * (K / 128) * sizeof(kern::gpu::FitqAct128));
  (void)cudaMalloc(&d_x_rot, static_cast<size_t>(M) * K * sizeof(float));
  (void)cudaMalloc(&d_x_sum, static_cast<size_t>(M) * (K / 128) * sizeof(float));
  (void)cudaMalloc(&d_x_rot_f16, static_cast<size_t>(M) * K * sizeof(__half));
  (void)cudaMemcpy(d_x, x_f32.data(), x_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
  kern::gpu::launch_quantize_fitq_act(nullptr, d_x, K, M, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16);

  const uint32_t fitq_types[6] = {58, 59, 60, 61, 62, 63};
  const double min_sqnr[6] = {9.5, 12.0, 14.8, 18.0, 21.0, 26.8};

  for (int ti = 0; ti < 6; ++ti) {
    const uint32_t tp = fitq_types[ti];
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    const int rc = fitq128_encode_f32(device, static_cast<int>(tp), w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    // Golden reference dequantized matmul
    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> row_deq(static_cast<size_t>(K));
    for (int r = 0; r < N; ++r) {
      vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K, row_deq.data());
      for (int m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(row_deq[k]) * x_f32[static_cast<size_t>(m) * K + k];
        y_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
      }
    }

    // CPU AVX2 M=16 batched vs M=1 row-by-row strict bit invariance (BOTH Exact FP32 FMA & Fast vpmaddubsw INT8!)
    std::vector<float> y_avx_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_avx_m1(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m1(static_cast<size_t>(M) * N, 0.0f);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_avx_m16.data(), N, false, /*exact_fp32=*/true);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_i8_m16.data(), N, false, /*exact_fp32=*/false);
    for (int m = 0; m < M; ++m) {
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_avx_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/true);
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_i8_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/false);
    }
    float max_batch_invar_diff = 0.0f;
    float max_avx_vs_ref_diff = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_avx_m16[i] - y_avx_m1[i]));
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_i8_m16[i] - y_i8_m1[i]));
      max_avx_vs_ref_diff = std::max(max_avx_vs_ref_diff, std::fabs(y_avx_m16[i] - y_ref[i]));
    }
    const double cos_avx_i8 = cosine_similarity(y_i8_m16, y_ref);

    // GPU Exact FP32, dp4a, and sm_86 INT8 IMMA Tensor Core (mma.m16n8k32.u8.s8)
    uint8_t* d_w = nullptr;
    uint8_t* d_w_sp = nullptr;
    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(tp, w_q.data(), rb, w_sp.data(), N, K / 128);
    (void)cudaMalloc(&d_w, w_q.size() + 64);
    (void)cudaMalloc(&d_w_sp, w_sp.size() + 64);
    (void)cudaMemset(d_w + w_q.size(), 0, 64);
    (void)cudaMemset(d_w_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(d_w, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);

    float *d_y_sp_m16 = nullptr, *d_y_sp_m1 = nullptr, *d_y_sp8_imma = nullptr, *d_y_sp8_dp4a = nullptr;
    (void)cudaMalloc(&d_y_sp_m16, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp_m1, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp8_imma, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp8_dp4a, static_cast<size_t>(M) * N * sizeof(float));

    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_exact, N, false, /*exact_fp32=*/true, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_dp4a, N, false, /*exact_fp32=*/false, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_imma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_wmma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true);
    // Native Ampere sm_86 coalesced `FITQ-SP8` IMMA (`M=16`) + `FITQ-SP8` dp4a (`M=1, 4`) parity check:
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K, d_x, K, d_xq, nullptr, nullptr,
                                        M, d_y_sp8_imma, N, false, false, /*allow_tc=*/true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/false, nullptr, 0, /*fitq_sp=*/true);
    for (int m = 0; m < M; m += 4) {
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K,
                                          d_x + static_cast<size_t>(m) * K, K, d_xq + static_cast<size_t>(m) * (K / 128),
                                          nullptr, nullptr, 4, d_y_sp8_dp4a + static_cast<size_t>(m) * N, N,
                                          false, false, /*allow_tc=*/false, nullptr,
                                          /*force_wmma_fp16=*/false, nullptr, 0, /*fitq_sp=*/true);
    }
    // FITQ-SP + Volta m8n8k4 Tensor Core: M=16 (NP=2) vs 16 x M=1 (NP=1) strict batch invariance!
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K, d_x, K, nullptr, nullptr, nullptr,
                                        M, d_y_sp_m16, N, false, false, true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    for (int m = 0; m < M; ++m) {
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K,
                                          d_x + static_cast<size_t>(m) * K, K, nullptr, nullptr, nullptr,
                                          1, d_y_sp_m1 + static_cast<size_t>(m) * N, N,
                                          false, false, true, d_x_rot_f16 + static_cast<size_t>(m) * K,
                                          /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    }
    (void)cudaDeviceSynchronize();

    std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_imma(y_ref.size()), h_wmma(y_ref.size());
    std::vector<float> h_sp_m16(y_ref.size()), h_sp_m1(y_ref.size()), h_sp8_imma(y_ref.size()), h_sp8_dp4a(y_ref.size());
    (void)cudaMemcpy(h_exact.data(), d_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_dp4a.data(), d_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_imma.data(), d_y_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_wmma.data(), d_y_wmma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m16.data(), d_y_sp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m1.data(), d_y_sp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp8_imma.data(), d_y_sp8_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp8_dp4a.data(), d_y_sp8_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaFree(d_w);
    (void)cudaFree(d_w_sp);
    (void)cudaFree(d_y_sp_m16);
    (void)cudaFree(d_y_sp_m1);
    (void)cudaFree(d_y_sp8_imma);
    (void)cudaFree(d_y_sp8_dp4a);

    float max_gpu_exact_diff = 0.0f;
    float max_sp_vs_ref_diff = 0.0f;
    float max_sp_invar_diff = 0.0f;
    float max_sp8_imma_vs_dp4a = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_gpu_exact_diff = std::max(max_gpu_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
      max_sp_vs_ref_diff = std::max(max_sp_vs_ref_diff, std::fabs(h_sp_m16[i] - y_ref[i]));
      max_sp_invar_diff = std::max(max_sp_invar_diff, std::fabs(h_sp_m16[i] - h_sp_m1[i]));
      max_sp8_imma_vs_dp4a = std::max(max_sp8_imma_vs_dp4a, std::fabs(h_sp8_imma[i] - h_sp8_dp4a[i]));
    }
    const double cos_tc = cosine_similarity(h_imma, y_ref);
    const double cos_wmma = cosine_similarity(h_wmma, y_ref);
    const double cos_sp = cosine_similarity(h_sp_m16, y_ref);
    const double cos_sp8_imma = cosine_similarity(h_sp8_imma, y_ref);
    const double cos_sp8_dp4a = cosine_similarity(h_sp8_dp4a, y_ref);

    const bool ok = (rc == 0) &&
                    (sqnr >= min_sqnr[ti]) &&
                    (max_batch_invar_diff == 0.0f) &&
                    (max_avx_vs_ref_diff < 1e-4f) &&
                    (cos_avx_i8 > 0.99992) &&
                    (max_gpu_exact_diff < 1e-4f) &&
                    (cos_tc > 0.99992) &&
                    (cos_wmma > 0.999995) &&
                    (cos_sp > 0.999995) &&
                    (cos_sp8_imma > 0.99992) &&
                    (cos_sp8_dp4a > 0.99992) &&
                    ((prop.major * 10 + prop.minor < 75) ? (cos_sp8_imma > 0.999995) : (max_sp8_imma_vs_dp4a < 2e-4f)) &&
                    (max_sp_invar_diff == 0.0f);
    if (!ok) ++failures;
    std::printf(" [%s] %-10s SQNR=%5.2f dB | SP8-IMMA cos=%.7f (vs dp4a=%.1e) | SP-m8n8k4 cos=%.7f (M1/M16=%.1e)\n",
                ok ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                sqnr, cos_sp8_imma, max_sp8_imma_vs_dp4a, cos_sp, max_sp_invar_diff);
  }

  // Also test M = 140 Strip-Unpacked Prefill Tensor Core (`k_wmma_gemm_f16_sm70` 128x128x32 & `k_imma_gemm_u8_sm86` 64x64)!
  {
    const int M_pf = 140;  // Non-multiple of 128 & 64 to exercise boundary predicates + multi-strip unpacking!
    std::vector<float> x_pf(static_cast<size_t>(M_pf) * K);
    for (float& v : x_pf) v = nd(rng) * 5.0f;
    const size_t rb = vx::quant::row_bytes(62, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    (void)fitq128_encode_f32(device, 62, w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(62, w_q.data(), rb, w_sp.data(), N, K / 128);

    float *dx64 = nullptr, *dy64 = nullptr, *dy64_wmma = nullptr;
    __half* dxr64 = nullptr;
    kern::gpu::FitqAct128* dxq64 = nullptr;
    uint8_t *dw64 = nullptr, *dw64_sp = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_b = static_cast<size_t>(K) * sizeof(__half) * 128;
    (void)cudaMalloc(&dx64, x_pf.size() * sizeof(float));
    (void)cudaMalloc(&dy64, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dy64_wmma, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dxq64, static_cast<size_t>(M_pf) * (K / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dxr64, x_pf.size() * sizeof(__half));
    (void)cudaMalloc(&dw64, w_q.size() + 64);
    (void)cudaMalloc(&dw64_sp, w_sp.size() + 64);
    (void)cudaMalloc(&d_scratch, scratch_b);
    (void)cudaMemset(dw64 + w_q.size(), 0, 64);
    (void)cudaMemset(dw64_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(dx64, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dx64, K, M_pf, K, dxq64, nullptr, nullptr, dxr64);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, dxq64, nullptr, nullptr,
                                        M_pf, dy64, N, false, false, true, dxr64, /*force_wmma_fp16=*/false,
                                        d_scratch, scratch_b, /*fitq_sp=*/true);
    // Also exercise `k_fitq_sp8_imma_sm86<MTILE=32>` (`M=28`, Wide SpecTree offload path!) vs exact reference:
    float* dy32 = nullptr;
    (void)cudaMalloc(&dy32, static_cast<size_t>(28) * N * sizeof(float));
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, dxq64, nullptr, nullptr,
                                        28, dy32, N, false, false, true, dxr64, /*force_wmma_fp16=*/false,
                                        nullptr, 0, /*fitq_sp=*/true);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, nullptr, nullptr, nullptr,
                                        M_pf, dy64_wmma, N, false, false, true, dxr64, /*force_wmma_fp16=*/true,
                                        d_scratch, scratch_b, /*fitq_sp=*/true);
    (void)cudaDeviceSynchronize();
    std::vector<float> hy64(static_cast<size_t>(M_pf) * N), hy64_wmma(static_cast<size_t>(M_pf) * N), href64(static_cast<size_t>(M_pf) * N);
    std::vector<float> hy32(static_cast<size_t>(28) * N), href32(static_cast<size_t>(28) * N);
    (void)cudaMemcpy(hy64.data(), dy64, hy64.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hy64_wmma.data(), dy64_wmma, hy64_wmma.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hy32.data(), dy32, hy32.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaFree(dy32);
    kern::cpu::dense_linear_cpu(62, w_q.data(), rb, 0, N, K, x_pf.data(), K, M_pf, href64.data(), N, false, /*exact_fp32=*/true);
    std::copy(href64.begin(), href64.begin() + static_cast<std::ptrdiff_t>(href32.size()), href32.begin());
    const double cos64 = cosine_similarity(hy64, href64);
    const double cos32 = cosine_similarity(hy32, href32);
    const double cos64_wmma = cosine_similarity(hy64_wmma, href64);
    const bool ok64 = (cos64 > 0.99992) && (cos32 > 0.99992) && (cos64_wmma > 0.999995);
    if (!ok64) ++failures;
    std::printf(" [%s] FITQ-SP8 Tensor Core (M=28/M=%d): Ampere SP8-IMMA cos=%.7f / %.7f | Volta WMMA cos=%.7f\n",
                ok64 ? "PASS" : "FAIL", M_pf, cos32, cos64, cos64_wmma);
    (void)cudaFree(dx64); (void)cudaFree(dy64); (void)cudaFree(dy64_wmma);
    (void)cudaFree(dxq64); (void)cudaFree(dxr64); (void)cudaFree(dw64); (void)cudaFree(dw64_sp); (void)cudaFree(d_scratch);
  }

  (void)cudaFree(d_x); (void)cudaFree(d_y_imma); (void)cudaFree(d_y_wmma); (void)cudaFree(d_y_dp4a);
  (void)cudaFree(d_y_exact); (void)cudaFree(d_xq); (void)cudaFree(d_x_rot); (void)cudaFree(d_x_sum); (void)cudaFree(d_x_rot_f16);

  // ---- Suite 2: End-to-End Heterogeneous Gemma-4-Topology 3-Way Hybrid + SWA Ring Wrap + B=16 Speculative Tree ----
  {
    // 4 layers: L0, L1 Local SWA (window=8, D=256), L2, L3 Global Unified K==V (D=512, p-RoPE=128), GeGLU, 4-Norm, QK-Norm!
    // n_ff = 1536 (12 FITQ-128 blocks -> forced 3-Way split: 4 VRAM blocks + 4 PCIe DMA blocks + 4 CPU AVX2 blocks!)
    auto synth = ref::make_synthetic_gemma4_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                 /*fitq_type=*/62, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan forced_plan{};
    forced_plan.attn_layers_in_vram = 4;
    forced_plan.pinned_head_vram_bytes = synth.spec.bytes_head + synth.spec.bytes_norms;
    forced_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      forced_plan.layers[l].layer_idx = l;
      forced_plan.layers[l].attn_in_vram = true;
      forced_plan.layers[l].total_ffn_blocks128 = 12;
      forced_plan.layers[l].vram_ffn_blocks128 = 4;  // 512 neurons Static GPU VRAM
      forced_plan.layers[l].dma_ffn_blocks128 = 4;   // 512 neurons Async PCIe Ping-Pong H2D DMA
      forced_plan.layers[l].cpu_ffn_blocks128 = 4;   // 512 neurons Multi-Core 8-Wide AVX2 Zero-Copy
    }

    // 2a) Golden CPU FP32 vs v0.2 3-Way Hybrid Engine (INT8 KV + Dual-NUMA vpmaddubsw INT8-AVX2 + Exact Gemma-4 v_norm/layer_scalar!)
    ref::GoldenCpuReference golden(synth, 128, /*kv_int8=*/true);
    engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = 128;
    ecfg.cpu_threads = 4;
    ecfg.exact_fp32_fitq = false;  // Fast INT8 IMMA / dp4a + vpmaddubsw INT8-AVX2 + INT8 KV mode!
    ecfg.allow_imma = true;
    engine::HybridDenseEngine eng(synth, forced_plan, ecfg);

    const std::vector<int32_t> seq_tokens = {
        3, 17, 42, 9, 17, 42, 9, 88, 17, 42, 9, 88, 5, 19, 23, 64, 17, 42, 9, 88, 5, 19, 101, 77
    };
    double max_kl = 0.0;
    int greedy_matches = 0;
    std::vector<float> ref_logits(256), hyb_logits(256);
    for (size_t t = 0; t < seq_tokens.size(); ++t) {
      golden.forward_token(seq_tokens[t], ref_logits.data());
      const int32_t hyb_top = eng.decode_one(seq_tokens[t], hyb_logits.data());
      const int32_t ref_top = static_cast<int32_t>(
          std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
      if (hyb_top == ref_top) ++greedy_matches;
      max_kl = std::max(max_kl, kl_divergence_logits(ref_logits.data(), hyb_logits.data(), 256));
    }
    const bool ok_gold = (max_kl < 1.5e-3) && (greedy_matches >= static_cast<int>(seq_tokens.size()) - 1);
    if (!ok_gold) ++failures;
    std::printf(" [%s] 3-Way Hybrid Gemma-4 (SWA Ring Wrap + Global K==V + p-RoPE + 4-Norm + GeGLU): max_KL=%.2e, greedy=%d/%zu\n",
                ok_gold ? "PASS" : "FAIL", max_kl, greedy_matches, seq_tokens.size());

    // 2b) Chunked Prefill (M=24 > 16 -> triggers double-buffered H2D streaming of CPU FFN slab into Volta WMMA / Ampere IMMA!)
    eng.reset_kv();
    std::vector<float> pf_logits(256);
    const int32_t pf_top = eng.prefill(seq_tokens, pf_logits.data());
    const double pf_kl = kl_divergence_logits(hyb_logits.data(), pf_logits.data(), 256);
    const double pf_gold_kl = kl_divergence_logits(ref_logits.data(), pf_logits.data(), 256);
    const int32_t seq_top = static_cast<int32_t>(
        std::max_element(hyb_logits.begin(), hyb_logits.end()) - hyb_logits.begin());
    const bool ok_pf = (pf_kl < 5e-4) && (pf_gold_kl < 1e-3) && (pf_top == seq_top);
    if (!ok_pf) ++failures;
    std::printf(" [%s] Double-Buffered H2D + Tensor-Core Prefill Parity: KL=%.2e (gold=%.2e), top1=%d (expected %d)\n",
                ok_pf ? "PASS" : "FAIL", pf_kl, pf_gold_kl, pf_top, seq_top);

    // 2b-1b) Layer-First Super-Chunk Offload Prefill Parity (`sc_ffn` 4-norm Gemma-4 + `direct_res` 2-norm Muse-Glimmer!)
    {
      engine::EngineConfig sc_cfg = ecfg;
      sc_cfg.prefill_superchunk_micro = 12;  // 24 tokens -> 2 micro-tiles inside Layer-First Super-Chunk!
      engine::HybridDenseEngine sc_gemma(synth, forced_plan, sc_cfg);
      std::vector<float> sc_g_logits(256);
      const int32_t sc_g_top = sc_gemma.prefill(seq_tokens, sc_g_logits.data());
      const double sc_g_kl = kl_divergence_logits(hyb_logits.data(), sc_g_logits.data(), 256);

      // 2-norm Muse-Glimmer 3-way split (`direct_res_mode`, M = 48, micro = 24 -> 2 micro-tiles!)
      auto muse_sc = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                           /*fitq_type=*/61, /*swa_window=*/16, /*use_gpu_encoder=*/true);
      plan::SplitPlan muse_3way{};
      muse_3way.attn_layers_in_vram = 4;
      muse_3way.pinned_head_vram_bytes = muse_sc.spec.bytes_head + muse_sc.spec.bytes_norms;
      muse_3way.layers.resize(4);
      for (int l = 0; l < 4; ++l) {
        muse_3way.layers[l].layer_idx = l;
        muse_3way.layers[l].attn_in_vram = true;
        muse_3way.layers[l].total_ffn_blocks128 = 12;
        muse_3way.layers[l].vram_ffn_blocks128 = 6;
        muse_3way.layers[l].dma_ffn_blocks128 = 3;
        muse_3way.layers[l].cpu_ffn_blocks128 = 3;
      }
      std::vector<int32_t> sc_m_toks(48);
      for (int i = 0; i < 48; ++i) sc_m_toks[static_cast<size_t>(i)] = (i * 37 + 13) % 256;

      engine::EngineConfig m_base_cfg;
      m_base_cfg.device = device;
      m_base_cfg.max_context = 128;
      m_base_cfg.allow_imma = true;
      engine::HybridDenseEngine m_ref_eng(muse_sc, muse_3way, m_base_cfg);
      std::vector<float> m_ref_logits(256);
      const int32_t m_ref_top = m_ref_eng.prefill(sc_m_toks, m_ref_logits.data());

      engine::EngineConfig m_sc_cfg = m_base_cfg;
      m_sc_cfg.prefill_superchunk_micro = 24;
      engine::HybridDenseEngine m_sc_eng(muse_sc, muse_3way, m_sc_cfg);
      std::vector<float> m_sc_logits(256);
      const int32_t m_sc_top = m_sc_eng.prefill(sc_m_toks, m_sc_logits.data());
      const double sc_m_kl = kl_divergence_logits(m_ref_logits.data(), m_sc_logits.data(), 256);

      const bool ok_sc = (sc_g_kl < 5e-4) && (sc_g_top == seq_top) &&
                         (sc_m_kl < 2e-4) && (m_sc_top == m_ref_top);
      if (!ok_sc) ++failures;
      std::printf(" [%s] Layer-First Super-Chunk Offload Prefill (4-Norm sc_ffn + 2-Norm direct_res): KL=%.2e / %.2e, top1=%d/%d\n",
                  ok_sc ? "PASS" : "FAIL", sc_g_kl, sc_m_kl, sc_g_top, m_sc_top);
    }

    // 2b-2) VRAM-Gated GeGLU Router + Transposed W_down^T Sparse Mode (`skip_ratio = 0.0` lossless & `0.45` sparse!)
    plan::SplitPlan router_plan = forced_plan;
    router_plan.opts.cpu_geglu_skip_ratio = 0.0;  // First verify transposed W_down^T + VRAM Gate Router at 0% skip!
    for (auto& lp : router_plan.layers) lp.cpu_gate_in_vram = true;
    engine::HybridDenseEngine eng_router(synth, router_plan, ecfg);
    std::vector<float> router_logits(256);
    int32_t router_top = 0;
    for (int32_t tk : seq_tokens) router_top = eng_router.decode_one(tk, router_logits.data());
    const double router_kl = kl_divergence_logits(hyb_logits.data(), router_logits.data(), 256);
    const bool ok_router = (router_kl < 1.5e-3) && (router_top == seq_top);
    if (!ok_router) ++failures;
    std::printf(" [%s] VRAM-Gated GeGLU Router + Transposed W_down^T Parity: KL=%.2e, top1=%d (expected %d)\n",
                ok_router ? "PASS" : "FAIL", router_kl, router_top, seq_top);

    // 2c) Strict Speculative Tree B=16 Invariance (`exact_fp32_fitq = true` guarantees 0 batch-size quantization drift,
    //     and we also check default fast IMMA/dp4a mode!)
    engine::EngineConfig exact_cfg = ecfg;
    exact_cfg.exact_fp32_fitq = true;
    engine::HybridDenseEngine eng_exact(synth, forced_plan, exact_cfg);

    // Pure M=1 greedy sequence of 20 tokens
    const std::vector<int32_t> prompt = {7, 14, 21, 28, 14, 21, 28, 35, 14, 21};
    eng_exact.reset_kv();
    std::vector<int32_t> ar_out;
    int32_t cur = eng_exact.prefill(prompt, nullptr);
    ar_out.push_back(cur);
    while (ar_out.size() < 20) {
      cur = eng_exact.decode_one(cur, nullptr);
      ar_out.push_back(cur);
    }

    // Companion all-VRAM drafter (self-copy or smaller model) + SuffixTree B=16 verification!
    plan::SplitPlan all_vram_plan = forced_plan;
    for (auto& lp : all_vram_plan.layers) {
      lp.vram_ffn_blocks128 = 12;
      lp.dma_ffn_blocks128 = 0;
      lp.cpu_ffn_blocks128 = 0;
    }
    engine::HybridDenseEngine drafter_vram(synth, all_vram_plan, exact_cfg);

    spec::SpecConfig scfg;
    scfg.window_size = 16;
    scfg.draft_chain_len = 6;
    scfg.temperature = 0.0f;
    const auto spec_res = spec::generate_speculative(eng_exact, &drafter_vram, prompt, 20, -1, scfg);

    int mismatches = 0;
    for (size_t i = 0; i < ar_out.size(); ++i) {
      if (i >= spec_res.tokens.size() || ar_out[i] != spec_res.tokens[i]) ++mismatches;
    }
    const bool ok_spec = (mismatches == 0) && (spec_res.mean_tau() > 4.0);
    if (!ok_spec) ++failures;
    std::printf(" [%s] Speculative Tree B=16 Lossless Verification: invariance_mismatches=%d/%zu, E[tau]=%.2f (%llu rounds)\n",
                ok_spec ? "PASS" : "FAIL", mismatches, ar_out.size(), spec_res.mean_tau(),
                static_cast<unsigned long long>(spec_res.rounds));
  }

  // ---- Suite 3: End-to-End Muse Glimmer 1.5 Topology (embed_norm + Sigmoid Attn Gate + QK-Scale 3.87 + NoPE + Volta WMMA-sm70) ----
  {
    auto muse = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                      /*fitq_type=*/61, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan v100_plan{};
    v100_plan.attn_layers_in_vram = 4;
    v100_plan.pinned_head_vram_bytes = muse.spec.bytes_head + muse.spec.bytes_norms;
    v100_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      v100_plan.layers[l].layer_idx = l;
      v100_plan.layers[l].attn_in_vram = true;
      v100_plan.layers[l].total_ffn_blocks128 = 12;
      v100_plan.layers[l].vram_ffn_blocks128 = 12;  // 100% Full-VRAM like V100 16GB!
      v100_plan.layers[l].dma_ffn_blocks128 = 0;
      v100_plan.layers[l].cpu_ffn_blocks128 = 0;
    }

    ref::GoldenCpuReference muse_golden(muse, 128, /*kv_int8=*/true);
    engine::EngineConfig mcfg;
    mcfg.device = device;
    mcfg.max_context = 128;
    mcfg.allow_imma = true;
    mcfg.force_wmma_fp16 = true;  // Force Volta sm_70 FP16 WMMA Tensor Core execution!
    engine::HybridDenseEngine muse_eng(muse, v100_plan, mcfg);

    const std::vector<int32_t> m_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_m_kl = 0.0;
    int m_greedy_ok = 0;
    std::vector<float> m_ref_l(256), m_gpu_l(256);
    for (int32_t tk : m_toks) {
      muse_golden.forward_token(tk, m_ref_l.data());
      const int32_t g_top = muse_eng.decode_one(tk, m_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
      if (g_top == r_top) ++m_greedy_ok;
      max_m_kl = std::max(max_m_kl, kl_divergence_logits(m_ref_l.data(), m_gpu_l.data(), 256));
    }

    // Verify M=20 prefill via Volta sm_70 FP16 WMMA Tensor Core (`MTILE=64`) against exact Golden CPU FP32 & M=1 dp4a!
    muse_eng.reset_kv();
    std::vector<float> m_pf_l(256);
    const int32_t m_pf_top = muse_eng.prefill(m_toks, m_pf_l.data());
    const int32_t m_ref_last_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
    const double m_pf_vs_gold_kl = kl_divergence_logits(m_ref_l.data(), m_pf_l.data(), 256);
    const double m_pf_vs_dp4a_kl = kl_divergence_logits(m_gpu_l.data(), m_pf_l.data(), 256);

    const bool ok_muse = (max_m_kl < 1.5e-3) &&
                         (m_greedy_ok >= static_cast<int>(m_toks.size()) - 1) &&
                         (m_pf_vs_gold_kl < 2e-4) &&
                         (m_pf_vs_dp4a_kl < 1.5e-3) &&
                         (m_pf_top == m_ref_last_top);

    // Also verify Volta FITQ-SP m8n8k4 M=1 Pure AR vs B=16 Speculative Tree strict bit-invariance on Muse-Glimmer!
    muse_eng.reset_kv();
    std::vector<int32_t> muse_ar;
    int32_t mc = muse_eng.prefill(m_toks, nullptr);
    muse_ar.push_back(mc);
    while (muse_ar.size() < 16) {
      mc = muse_eng.decode_one(mc, nullptr);
      muse_ar.push_back(mc);
    }
    engine::HybridDenseEngine muse_drafter(muse, v100_plan, mcfg);
    spec::SpecConfig mscfg;
    mscfg.window_size = 16;
    mscfg.draft_chain_len = 7;
    mscfg.temperature = 0.0f;
    const auto mspec_res = spec::generate_speculative(muse_eng, &muse_drafter, m_toks, 16, -1, mscfg);
    int m_spec_mm = 0;
    for (size_t i = 0; i < muse_ar.size(); ++i) {
      if (i >= mspec_res.tokens.size() || muse_ar[i] != mspec_res.tokens[i]) ++m_spec_mm;
    }
    SpecNearTieAudit m_audit{};
    const bool m_spec_ok =
        (m_spec_mm == 0) ||
        (prop.major >= 8 && mspec_res.mean_tau() > 2.0 &&
         (m_audit = audit_spec_tree_neartie(muse_eng, m_toks, muse_ar, mspec_res.tokens, 256)).verified);
    const bool ok_muse_all = ok_muse && m_spec_ok;
    if (!ok_muse_all) ++failures;
    if (m_spec_mm == 0) {
      std::printf(" [%s] Muse Glimmer 1.5 + Volta FITQ-SP m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e, pf_KL=%.2e, spec_mm=%d/%zu\n",
                  ok_muse_all ? "PASS" : "FAIL", max_m_kl, m_pf_vs_gold_kl, m_spec_mm, muse_ar.size());
    } else {
      std::printf(" [%s] Muse Glimmer 1.5 + Volta FITQ-SP m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e, pf_KL=%.2e, spec_mm=%d/%zu (near-tie@%d tree_KL=%.2e gap=%.2e)\n",
                  ok_muse_all ? "PASS" : "FAIL", max_m_kl, m_pf_vs_gold_kl, m_spec_mm, muse_ar.size(),
                  m_audit.first_mm, m_audit.max_tree_kl, m_audit.first_mm_gap);
    }
  }

  // ---- Suite 4: Native Volta `sm_70` `VTQ 1.0` (`VTQ_T2..VTQ_T5`, Quadpair m8n8k4 + Non-Mult-8 Tail + Strip-Unpack + Muse SpecTree) ----
  {
    const int N_vtq = 131;  // Exercises both 8-row Quadpair super-tiles (0..127) AND canonical 3-row tail (128..130)!
    const int K_vtq = 512;
    const int M_vtq = 16;
    std::vector<float> vw_f32(static_cast<size_t>(N_vtq) * K_vtq);
    std::vector<float> vx_f32(static_cast<size_t>(M_vtq) * K_vtq);
    for (float& v : vw_f32) v = nd(rng);
    for (float& v : vx_f32) v = nd(rng) * 8.0f;

    float *dv_x = nullptr, *dv_x_rot = nullptr, *dv_y_exact = nullptr, *dv_y_dp4a = nullptr, *dv_y_qp_m16 = nullptr, *dv_y_qp_m1 = nullptr;
    __half* dv_x_rot_f16 = nullptr;
    kern::gpu::FitqAct128* dv_xq = nullptr;
    (void)cudaMalloc(&dv_x, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot_f16, vx_f32.size() * sizeof(__half));
    (void)cudaMalloc(&dv_xq, static_cast<size_t>(M_vtq) * (K_vtq / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dv_y_exact, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_dp4a, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m16, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m1, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMemcpy(dv_x, vx_f32.data(), vx_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dv_x, K_vtq, M_vtq, K_vtq, dv_xq, dv_x_rot, nullptr, dv_x_rot_f16, /*vtq_r64=*/true, /*allow_adapair=*/false);

    const uint32_t vtq_types[6] = {64, 65, 66, 67, 68, 69};
    const double vtq_min_sqnr[6] = {10.0, 12.5, 15.8, 18.8, 21.8, 27.5};

    for (int ti = 0; ti < 6; ++ti) {
      const uint32_t tp = vtq_types[ti];
      const size_t rb = vx::quant::row_bytes(tp, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      const int rc = vtq128_encode_f32(device, static_cast<int>(tp), vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr);

      std::vector<float> y_ref(static_cast<size_t>(M_vtq) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int m = 0; m < M_vtq; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * vx_f32[static_cast<size_t>(m) * K_vtq + k];
          y_ref[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
        }
      }

      std::vector<uint8_t> w_qp(w_q.size());
      kern::vtq_gpu::pack_vtq_qp(tp, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);

      uint8_t *dw_canon = nullptr, *dw_qp = nullptr;
      (void)cudaMalloc(&dw_canon, w_q.size() + 64);
      (void)cudaMalloc(&dw_qp, w_qp.size() + 64);
      (void)cudaMemset(dw_canon + w_q.size(), 0, 64);
      (void)cudaMemset(dw_qp + w_qp.size(), 0, 64);
      (void)cudaMemcpy(dw_canon, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_qp, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, dv_x_rot, nullptr,
                                          M_vtq, dv_y_exact, N_vtq, false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/true, /*allow_adapair=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_canon, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, nullptr, nullptr,
                                          M_vtq, dv_y_dp4a, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/false, /*allow_adapair=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, nullptr, nullptr, nullptr,
                                          M_vtq, dv_y_qp_m16, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          dv_x_rot_f16, /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true, /*allow_adapair=*/false);
      // Check M=2..8 vs M=16 strict HMMA.884 batch invariance (`0.0f` diff), Ampere INT8 IMMA VTQ-QP (`vs dp4a`),
      // AND M=1 power-cool HFMA2 fast path (`cos > 0.999995`):
      float* dv_y_qp_m2 = nullptr;
      float* dv_y_qp_imma = nullptr;
      (void)cudaMalloc(&dv_y_qp_m2, y_ref.size() * sizeof(float));
      (void)cudaMalloc(&dv_y_qp_imma, y_ref.size() * sizeof(float));
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, nullptr, nullptr,
                                          M_vtq, dv_y_qp_imma, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          nullptr, /*force_wmma_fp16=*/false, nullptr, 0, /*fitq_sp=*/true, /*allow_adapair=*/false);
      for (int m = 0; m < M_vtq; m += 2) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            2, dv_y_qp_m2 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true, /*allow_adapair=*/false);
      }
      for (int m = 0; m < M_vtq; ++m) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            1, dv_y_qp_m1 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true, /*allow_adapair=*/false);
      }
      // Verify GPU VTQ batch embedding dequant (`launch_dequant_vtq_rows_f32`) vs CPU `dequant_row`:
      float* dv_emb_gpu = nullptr;
      (void)cudaMalloc(&dv_emb_gpu, static_cast<size_t>(N_vtq) * K_vtq * sizeof(float));
      (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(nullptr, tp, dw_canon, N_vtq, K_vtq, 1.5f, dv_emb_gpu);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_qp_m16(y_ref.size()),
          h_qp_m2(y_ref.size()), h_qp_m1(y_ref.size()), h_qp_imma(y_ref.size()),
          h_emb_gpu(static_cast<size_t>(N_vtq) * K_vtq);
      (void)cudaMemcpy(h_exact.data(), dv_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_dp4a.data(), dv_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m16.data(), dv_y_qp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m2.data(), dv_y_qp_m2, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m1.data(), dv_y_qp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_imma.data(), dv_y_qp_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_emb_gpu.data(), dv_emb_gpu, h_emb_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(dv_y_qp_m2);
      (void)cudaFree(dv_y_qp_imma);
      (void)cudaFree(dv_emb_gpu);
      (void)cudaFree(dw_canon);
      (void)cudaFree(dw_qp);

      float max_emb_diff = 0.0f;
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int k = 0; k < K_vtq; ++k) {
          max_emb_diff = std::max(max_emb_diff, std::fabs(h_emb_gpu[static_cast<size_t>(r) * K_vtq + k] - row_deq[k] * 1.5f));
        }
      }

      float max_exact_diff = 0.0f, max_qp_vs_ref = 0.0f, max_qp_m2_invar = 0.0f, max_imma_vs_dp4a = 0.0f;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_exact_diff = std::max(max_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
        max_qp_vs_ref = std::max(max_qp_vs_ref, std::fabs(h_qp_m16[i] - y_ref[i]));
        max_qp_m2_invar = std::max(max_qp_m2_invar, std::fabs(h_qp_m16[i] - h_qp_m2[i]));
        max_imma_vs_dp4a = std::max(max_imma_vs_dp4a, std::fabs(h_qp_imma[i] - h_dp4a[i]));
      }
      const double cos_qp = cosine_similarity(h_qp_m16, y_ref);
      const double cos_m1 = cosine_similarity(h_qp_m1, y_ref);
      const double cos_dp4a = cosine_similarity(h_dp4a, y_ref);
      const double cos_imma = cosine_similarity(h_qp_imma, y_ref);
      const bool ok_v = (rc == 0) &&
                        (sqnr >= vtq_min_sqnr[ti]) &&
                        (max_exact_diff < 1e-4f) &&
                        (max_emb_diff < 1e-5f) &&
                        (cos_qp > 0.999995) &&
                        (cos_m1 > 0.999995) &&
                        (cos_dp4a > 0.99992) &&
                        (cos_imma > 0.99992) &&
                        (max_imma_vs_dp4a < 1e-3f) &&
                        (max_qp_m2_invar == 0.0f);
      if (!ok_v) ++failures;
      std::printf(" [%s] %-10s SQNR=%5.2f dB | QP-m8n8k4 cos=%.7f (M2/M16=%.1e) | QP-IMMA=%.7f (vs dp4a=%.1e) | M1-f16dot=%.7f | gpu_deq=%.1e\n",
                  ok_v ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                  sqnr, cos_qp, max_qp_m2_invar, cos_imma, max_imma_vs_dp4a, cos_m1, max_emb_diff);
    }

    // M = 140 VTQ-QP Strip-Unpacked Prefill Tensor Core (`k_unpack_vtq_strip_f16` + cuBLAS/WMMA-sm70, N = 131 non-mult-8!):
    {
      const int M_pf = 140;
      std::vector<float> x_pf(static_cast<size_t>(M_pf) * K_vtq);
      for (float& v : x_pf) v = nd(rng) * 5.0f;
      const size_t rb = vx::quant::row_bytes(68, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb), w_qp(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      bool vpf_cu_ok = (vtq128_encode_f32(device, 68, vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr) == 0);
      auto vpf_ck = [&](cudaError_t err, const char* what) -> bool {
        if (err != cudaSuccess) {
          std::printf(" [FAIL] VTQ-QP Large-M CUDA error at %s: %s\n", what, cudaGetErrorString(err));
          ++failures;
          return false;
        }
        return true;
      };
      if (!vpf_cu_ok) {
        std::printf(" [FAIL] VTQ-QP Large-M: vtq128_encode_f32 failed\n");
        ++failures;
      }

      std::vector<float> y_ref_pf(static_cast<size_t>(M_pf) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      if (vpf_cu_ok) {
        kern::vtq_gpu::pack_vtq_qp(68, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);
        for (int r = 0; r < N_vtq; ++r) {
          vx::quant::dequant_row(68, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
          for (int m = 0; m < M_pf; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * x_pf[static_cast<size_t>(m) * K_vtq + k];
            y_ref_pf[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
          }
        }
      }

      float *dx_pf = nullptr, *dy_pf = nullptr, *dy_pf_imma = nullptr, *dy_pf_dp4a = nullptr;
      __half* dxr_pf = nullptr;
      kern::gpu::FitqAct128* dxq_pf = nullptr;
      uint8_t *dw_qp_pf = nullptr, *dw_canon_pf = nullptr;
      void* d_scratch = nullptr;
      const size_t scratch_b = static_cast<size_t>(K_vtq) * sizeof(__half) * 128;  // Forces 2 strips (128 + 3 tail rows!)
      if (vpf_cu_ok) {
        vpf_cu_ok &= vpf_ck(cudaMalloc(&dx_pf, x_pf.size() * sizeof(float)), "malloc dx_pf");
        vpf_cu_ok &= vpf_ck(cudaMalloc(&dy_pf, y_ref_pf.size() * sizeof(float)), "malloc dy_pf");
        vpf_cu_ok &= vpf_ck(cudaMalloc(&dy_pf_imma, y_ref_pf.size() * sizeof(float)), "malloc dy_pf_imma");
        vpf_cu_ok &= vpf_ck(cudaMalloc(&dy_pf_dp4a, y_ref_pf.size() * sizeof(float)), "malloc dy_pf_dp4a");
        vpf_cu_ok &= vpf_ck(cudaMalloc(&dxr_pf, x_pf.size() * sizeof(__half)), "malloc dxr_pf");
        vpf_cu_ok &= vpf_ck(cudaMalloc(&dxq_pf, static_cast<size_t>(M_pf) * (K_vtq / 128) * sizeof(kern::gpu::FitqAct128)), "malloc dxq_pf");
        vpf_cu_ok &= vpf_ck(cudaMalloc(&dw_qp_pf, w_qp.size() + 64), "malloc dw_qp_pf");
        vpf_cu_ok &= vpf_ck(cudaMalloc(&dw_canon_pf, w_q.size() + 64), "malloc dw_canon_pf");
        vpf_cu_ok &= vpf_ck(cudaMalloc(&d_scratch, scratch_b), "malloc d_scratch");
      }
      if (vpf_cu_ok) {
        vpf_cu_ok &= vpf_ck(cudaMemset(dw_qp_pf + w_qp.size(), 0, 64), "memset dw_qp_pf");
        vpf_cu_ok &= vpf_ck(cudaMemset(dw_canon_pf + w_q.size(), 0, 64), "memset dw_canon_pf");
        vpf_cu_ok &= vpf_ck(cudaMemcpy(dx_pf, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d dx_pf");
        vpf_cu_ok &= vpf_ck(cudaMemcpy(dw_qp_pf, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice), "h2d dw_qp_pf");
        vpf_cu_ok &= vpf_ck(cudaMemcpy(dw_canon_pf, w_q.data(), w_q.size(), cudaMemcpyHostToDevice), "h2d dw_canon_pf");
      }
      if (vpf_cu_ok) {
        kern::gpu::launch_quantize_fitq_act(nullptr, dx_pf, K_vtq, M_pf, K_vtq, dxq_pf, nullptr, nullptr, dxr_pf, /*vtq_r64=*/true, /*allow_adapair=*/false);
        kern::gpu::launch_dense_linear_cuda(nullptr, 68, dw_qp_pf, rb, N_vtq, K_vtq, dx_pf, K_vtq, nullptr, nullptr, nullptr,
                                            M_pf, dy_pf, N_vtq, false, false, true, dxr_pf, /*force_wmma_fp16=*/true,
                                            d_scratch, scratch_b, /*fitq_sp=*/true, /*allow_adapair=*/false);
        // Native Ampere 64x64 INT8 IMMA VTQ-QP (`k_vtq_qp_imma_64x64_sm86`, M=140 > 32, N=131 non-mult-64!)
        kern::gpu::launch_dense_linear_cuda(nullptr, 68, dw_qp_pf, rb, N_vtq, K_vtq, dx_pf, K_vtq, dxq_pf, nullptr, nullptr,
                                            M_pf, dy_pf_imma, N_vtq, false, false, true, nullptr, /*force_wmma_fp16=*/false,
                                            nullptr, 0, /*fitq_sp=*/true, /*allow_adapair=*/false);
        kern::gpu::launch_dense_linear_cuda(nullptr, 68, dw_canon_pf, rb, N_vtq, K_vtq, dx_pf, K_vtq, dxq_pf, nullptr, nullptr,
                                            M_pf, dy_pf_dp4a, N_vtq, false, false, false, nullptr, /*force_wmma_fp16=*/false,
                                            nullptr, 0, /*fitq_sp=*/false, /*allow_adapair=*/false);
        vpf_cu_ok &= vpf_ck(cudaGetLastError(), "vtq large-m launch");
        vpf_cu_ok &= vpf_ck(cudaDeviceSynchronize(), "vtq large-m sync");
      }
      std::vector<float> hy_pf(y_ref_pf.size(), 0.0f), hy_pf_imma(y_ref_pf.size(), 0.0f), hy_pf_dp4a(y_ref_pf.size(), 0.0f);
      if (vpf_cu_ok) {
        vpf_cu_ok &= vpf_ck(cudaMemcpy(hy_pf.data(), dy_pf, hy_pf.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dy_pf");
        vpf_cu_ok &= vpf_ck(cudaMemcpy(hy_pf_imma.data(), dy_pf_imma, hy_pf_imma.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dy_pf_imma");
        vpf_cu_ok &= vpf_ck(cudaMemcpy(hy_pf_dp4a.data(), dy_pf_dp4a, hy_pf_dp4a.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dy_pf_dp4a");
      }
      const auto st_pf = eval_vec_match(y_ref_pf, hy_pf);
      const auto st_pf_imma = eval_vec_match(y_ref_pf, hy_pf_imma);
      const auto st_pf_dp4a = eval_vec_match(y_ref_pf, hy_pf_dp4a);
      bool pf_diff_finite = true;
      float max_imma64_vs_dp4a = 0.0f;
      for (size_t i = 0; i < y_ref_pf.size(); ++i) {
        const float d = std::fabs(hy_pf_imma[i] - hy_pf_dp4a[i]);
        if (!std::isfinite(d)) { pf_diff_finite = false; break; }
        max_imma64_vs_dp4a = std::max(max_imma64_vs_dp4a, d);
      }
      const bool ok_vpf = vpf_cu_ok &&
                          vec_match_ok(st_pf, 0.999995, 5e-3) &&
                          vec_match_ok(st_pf_imma, 0.99992, 2.5e-2) &&
                          vec_match_ok(st_pf_dp4a, 0.99992, 2.5e-2) &&
                          pf_diff_finite && (max_imma64_vs_dp4a < 1e-3f);
      if (!ok_vpf && vpf_cu_ok) ++failures;
      std::printf(" [%s] VTQ-QP Large-M Tensor Core (M=%d, N=%d): Volta WMMA=%.7f | Ampere IMMA-64x64=%.7f (vs dp4a=%.1e)\n",
                  ok_vpf ? "PASS" : "FAIL", M_pf, N_vtq, st_pf.cos, st_pf_imma.cos, max_imma64_vs_dp4a);
      if (dx_pf) (void)cudaFree(dx_pf);
      if (dy_pf) (void)cudaFree(dy_pf);
      if (dy_pf_imma) (void)cudaFree(dy_pf_imma);
      if (dy_pf_dp4a) (void)cudaFree(dy_pf_dp4a);
      if (dxr_pf) (void)cudaFree(dxr_pf);
      if (dxq_pf) (void)cudaFree(dxq_pf);
      if (dw_qp_pf) (void)cudaFree(dw_qp_pf);
      if (dw_canon_pf) (void)cudaFree(dw_canon_pf);
      if (d_scratch) (void)cudaFree(d_scratch);
    }

    (void)cudaFree(dv_x); (void)cudaFree(dv_x_rot); (void)cudaFree(dv_x_rot_f16); (void)cudaFree(dv_xq);
    (void)cudaFree(dv_y_exact); (void)cudaFree(dv_y_dp4a); (void)cudaFree(dv_y_qp_m16); (void)cudaFree(dv_y_qp_m1);

    // End-to-End Muse Glimmer 1.5 All-`VTQ_T4` (`4.125 bpw`) Golden Parity + Prefill + B=16 SpecTree Invariance:
    auto muse_vtq = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                          /*fitq_type=*/68, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan vtq_plan{};
    vtq_plan.attn_layers_in_vram = 4;
    vtq_plan.pinned_head_vram_bytes = muse_vtq.spec.bytes_head + muse_vtq.spec.bytes_norms;
    vtq_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      vtq_plan.layers[l].layer_idx = l;
      vtq_plan.layers[l].attn_in_vram = true;
      vtq_plan.layers[l].total_ffn_blocks128 = 12;
      vtq_plan.layers[l].vram_ffn_blocks128 = 12;
    }
    ref::GoldenCpuReference vtq_golden(muse_vtq, 128, /*kv_int8=*/true);
    engine::EngineConfig vcfg;
    vcfg.device = device;
    vcfg.max_context = 128;
    vcfg.allow_imma = true;
    vcfg.force_wmma_fp16 = true;
    engine::HybridDenseEngine vtq_eng(muse_vtq, vtq_plan, vcfg);

    const std::vector<int32_t> v_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_v_kl = 0.0;
    int v_greedy_ok = 0;
    std::vector<float> v_ref_l(256), v_gpu_l(256);
    for (int32_t tk : v_toks) {
      vtq_golden.forward_token(tk, v_ref_l.data());
      const int32_t g_top = vtq_eng.decode_one(tk, v_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
      if (g_top == r_top) ++v_greedy_ok;
      max_v_kl = std::max(max_v_kl, kl_divergence_logits(v_ref_l.data(), v_gpu_l.data(), 256));
    }
    vtq_eng.reset_kv();
    std::vector<float> v_pf_l(256);
    const int32_t v_pf_top = vtq_eng.prefill(v_toks, v_pf_l.data());
    const int32_t v_ref_last_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
    const double v_pf_kl = kl_divergence_logits(v_ref_l.data(), v_pf_l.data(), 256);

    vtq_eng.reset_kv();
    std::vector<int32_t> vtq_ar;
    int32_t vc = vtq_eng.prefill(v_toks, nullptr);
    vtq_ar.push_back(vc);
    while (vtq_ar.size() < 16) {
      vc = vtq_eng.decode_one(vc, nullptr);
      vtq_ar.push_back(vc);
    }
    engine::HybridDenseEngine vtq_drafter(muse_vtq, vtq_plan, vcfg);
    spec::SpecConfig vscfg;
    vscfg.window_size = 16;
    vscfg.draft_chain_len = 7;
    vscfg.temperature = 0.0f;
    const auto vspec_res = spec::generate_speculative(vtq_eng, &vtq_drafter, v_toks, 16, -1, vscfg);
    int v_spec_mm = 0;
    for (size_t i = 0; i < vtq_ar.size(); ++i) {
      if (i >= vspec_res.tokens.size() || vtq_ar[i] != vspec_res.tokens[i]) ++v_spec_mm;
    }
    SpecNearTieAudit v_audit{};
    const bool v_spec_ok =
        (v_spec_mm == 0) ||
        (prop.major >= 8 && vspec_res.mean_tau() > 2.0 &&
         (v_audit = audit_spec_tree_neartie(vtq_eng, v_toks, vtq_ar, vspec_res.tokens, 256)).verified);
    const bool ok_vtq_muse = (max_v_kl < 1.5e-3) &&
                             (v_greedy_ok >= static_cast<int>(v_toks.size()) - 1 ||
                              (max_v_kl < 1e-4 && v_greedy_ok >= static_cast<int>(v_toks.size()) - 2)) &&
                             (v_pf_kl < 2e-4) &&
                             (v_pf_top == v_ref_last_top || (prop.major >= 8 && v_pf_kl < 1e-4)) &&
                             v_spec_ok;
    if (!ok_vtq_muse) ++failures;
    if (v_spec_mm == 0) {
      std::printf(" [%s] Muse Glimmer 1.5 + Volta VTQ_T4 Quadpair m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e (greedy=%d/%zu), pf_KL=%.2e (top=%d/%d), spec_mm=%d/%zu\n",
                  ok_vtq_muse ? "PASS" : "FAIL", max_v_kl, v_greedy_ok, v_toks.size(), v_pf_kl, v_pf_top, v_ref_last_top, v_spec_mm, vtq_ar.size());
    } else {
      std::printf(" [%s] Muse Glimmer 1.5 + Volta VTQ_T4 Quadpair m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e (greedy=%d/%zu), pf_KL=%.2e (top=%d/%d), spec_mm=%d/%zu (near-tie@%d tree_KL=%.2e gap=%.2e)\n",
                  ok_vtq_muse ? "PASS" : "FAIL", max_v_kl, v_greedy_ok, v_toks.size(), v_pf_kl, v_pf_top, v_ref_last_top, v_spec_mm, vtq_ar.size(),
                  v_audit.first_mm, v_audit.max_tree_kl, v_audit.first_mm_gap);
    }

    // Regression Test for Global-KV Multi-Branch Commit Race (`k_commit_kv_all_layers`, accepted_nodes = {0, 2, 3, 4} & {0, 4, 5, 6}):
    {
      const std::vector<int32_t> path1 = {11, 22, 33, 44};
      const std::vector<int32_t> path2 = {55, 66, 77, 88};
      const std::vector<int32_t> probe = {99, 101, 102, 103};

      // Reference 1: contiguous linear M=8 tree commits `{0, 1, 2, 3}` (same `m8n8k4` kernel -> exact 0.0 KL parity!).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow ref_tw1;
      ref_tw1.tokens = {path1[0], path1[1], path1[2], path1[3], 1, 2, 3, 4};
      ref_tw1.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      std::vector<int32_t> ref_am(8);
      vtq_eng.evaluate_tree(ref_tw1, ref_am.data(), nullptr, nullptr);
      const std::array<int32_t, 4> ref_acc = {0, 1, 2, 3};
      vtq_eng.commit_tree_path(ref_acc);
      engine::TreeWindow ref_tw2;
      ref_tw2.tokens = {path2[0], path2[1], path2[2], path2[3], 7, 8, 9, 10};
      ref_tw2.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      vtq_eng.evaluate_tree(ref_tw2, ref_am.data(), nullptr, nullptr);
      vtq_eng.commit_tree_path(ref_acc);
      std::vector<float> ref_tree_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_tree_logits.data() + i * 256);
      }

      // Reference 2: sequential `decode_one` (`m1` kernel -> cross-kernel KL < 1e-4).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      for (int32_t tk : path1) (void)vtq_eng.decode_one(tk, nullptr);
      for (int32_t tk : path2) (void)vtq_eng.decode_one(tk, nullptr);
      std::vector<float> ref_seq_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_seq_logits.data() + i * 256);
      }

      // Test: multi-branch tree commit with non-contiguous Global-KV indices `{0, 2, 3, 4}` then `{0, 4, 5, 6}`:
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow tw1;
      tw1.tokens = {path1[0], 1, path1[1], path1[2], path1[3], 2, 3, 4};
      tw1.parent = {-1,       0, 0,        2,        3,        1, 0, 6};
      std::vector<int32_t> am1(tw1.tokens.size());
      vtq_eng.evaluate_tree(tw1, am1.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc1 = {0, 2, 3, 4};
      vtq_eng.commit_tree_path(acc1);

      engine::TreeWindow tw2;
      tw2.tokens = {path2[0], 7, 8, 9, path2[1], path2[2], path2[3], 10};
      tw2.parent = {-1,       0, 1, 2, 0,        4,        5,        0};
      std::vector<int32_t> am2(tw2.tokens.size());
      vtq_eng.evaluate_tree(tw2, am2.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc2 = {0, 4, 5, 6};
      vtq_eng.commit_tree_path(acc2);

      double max_tree_kl = 0.0, max_seq_kl = 0.0;
      std::vector<float> test_l(256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], test_l.data());
        max_tree_kl = std::max(max_tree_kl,
                               kl_divergence_logits(ref_tree_logits.data() + i * 256, test_l.data(), 256));
        max_seq_kl = std::max(max_seq_kl,
                              kl_divergence_logits(ref_seq_logits.data() + i * 256, test_l.data(), 256));
      }
      const bool ok_commit = (max_tree_kl < 1e-5) && (max_seq_kl < 1e-4);
      if (!ok_commit) ++failures;
      std::printf(" [%s] Global-KV Multi-Branch Commit Race Regression ({0,2,3,4}+{0,4,5,6}): tree_KL=%.2e, seq_KL=%.2e\n",
                  ok_commit ? "PASS" : "FAIL", max_tree_kl, max_seq_kl);
    }

    // GPU Zero-Full-Vocab-D2H Top-20 (`launch_logit_softcap_and_topk20`) Bit-Exact Parity Check (`M=4, V=202048`):
    {
      const int M_tk = 4;
      const int V_tk = 202048;
      std::vector<float> h_log(static_cast<size_t>(M_tk) * V_tk);
      for (float& v : h_log) v = nd(rng) * 3.0f;
      // Inject exact tie pair to verify ascending token-ID tie-breaking!
      h_log[1234] = 25.0f;
      h_log[99999] = 25.0f;
      float *d_log = nullptr, *d_s1v = nullptr, *d_ov = nullptr;
      int32_t *d_s1i = nullptr, *d_oi = nullptr, *d_am = nullptr;
      (void)cudaMalloc(&d_log, h_log.size() * sizeof(float));
      (void)cudaMalloc(&d_s1v, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_s1i, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_ov, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_oi, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_am, static_cast<size_t>(M_tk) * sizeof(int32_t));
      (void)cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_logit_softcap_and_topk20(nullptr, d_log, M_tk, V_tk, /*softcap=*/30.0f, /*mult=*/0.8f,
                                                 /*need_scaled_logits=*/false, d_s1v, d_s1i, d_ov, d_oi, d_am);
      (void)cudaDeviceSynchronize();
      std::vector<float> h_ov(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_oi(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_am(static_cast<size_t>(M_tk));
      (void)cudaMemcpy(h_ov.data(), d_ov, h_ov.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_oi.data(), d_oi, h_oi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_am.data(), d_am, h_am.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaFree(d_log); (void)cudaFree(d_s1v); (void)cudaFree(d_s1i);
      (void)cudaFree(d_ov); (void)cudaFree(d_oi); (void)cudaFree(d_am);

      int tk_mismatches = 0;
      float tk_max_vdiff = 0.0f;
      for (int m = 0; m < M_tk; ++m) {
        std::vector<std::pair<float, int32_t>> ref_row(static_cast<size_t>(V_tk));
        for (int i = 0; i < V_tk; ++i) {
          float v = h_log[static_cast<size_t>(m) * V_tk + i] * 0.8f;
          v = 30.0f * std::tanh(v / 30.0f);
          ref_row[static_cast<size_t>(i)] = {v, i};
        }
        std::partial_sort(ref_row.begin(), ref_row.begin() + kern::gpu::kTopK20, ref_row.end(),
                          [](const auto& a, const auto& b) {
                            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                          });
        if (h_am[static_cast<size_t>(m)] != ref_row[0].second) ++tk_mismatches;
        for (int k = 0; k < kern::gpu::kTopK20; ++k) {
          const int32_t gi = h_oi[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          const float gv = h_ov[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          if (gi != ref_row[static_cast<size_t>(k)].second) ++tk_mismatches;
          tk_max_vdiff = std::max(tk_max_vdiff, std::fabs(gv - ref_row[static_cast<size_t>(k)].first));
        }
      }
      const bool ok_tk = (tk_mismatches == 0) && (tk_max_vdiff < 1e-5f);
      if (!ok_tk) ++failures;
      std::printf(" [%s] GPU Top-20 Relaxed Verifier (M=%d, V=%d, softcap=30, ties): id_mm=%d/84, max_vdiff=%.1e\n",
                  ok_tk ? "PASS" : "FAIL", M_tk, V_tk, tk_mismatches, tk_max_vdiff);
    }

    // ---- Suite 7: Native FITQ 1.0 (`.fitq`) Kernel Suite (all 7 codes t2..t6, plain8, rot_a8, inv_rot_out, LM-argmax) ----
    {
      const int f1_fails = vx::dense_fitq1::run_fitq1_synthetic_kcheck(device);
      if (f1_fails != 0) ++failures;
      std::printf(" [%s] Native FITQ 1.0 (.fitq) Ampere GPU Kernel Suite: %d failure(s)\n",
                  f1_fails == 0 ? "PASS" : "FAIL", f1_fails);

      // Verify Batched Plain8 IMMA Fused LM-Argmax (`R=135`, partial R-block & partial M-block `V=1041`, zero d_logits!)
      const int R_am = 135;
      const int V_am = 1041;
      const int K_am = 512;
      std::mt19937 am_rng(20261222u);
      std::uniform_int_distribution<int> u8_am(0, 255);
      std::uniform_int_distribution<int> i8_am(-127, 127);
      std::vector<uint8_t> hw_am(static_cast<size_t>(V_am) * K_am);
      for (uint8_t& b : hw_am) b = static_cast<uint8_t>(u8_am(am_rng));
      std::vector<uint16_t> hsr_am(static_cast<size_t>(V_am));
      for (int i = 0; i < V_am; ++i) {
        const __half hh = __float2half(0.01f + 0.02f * static_cast<float>((i * 13) % 17) / 17.0f);
        std::memcpy(&hsr_am[static_cast<size_t>(i)], &hh, 2);
      }
      std::vector<int8_t> hx_am(static_cast<size_t>(R_am) * K_am);
      std::vector<float> hxs_am(static_cast<size_t>(R_am));
      std::vector<int32_t> hxu_am(static_cast<size_t>(R_am), 0);
      for (int r = 0; r < R_am; ++r) {
        hxs_am[static_cast<size_t>(r)] = 0.015f + 0.005f * static_cast<float>(r % 7);
        int32_t s = 0;
        for (int c = 0; c < K_am; ++c) {
          const int8_t q = static_cast<int8_t>(i8_am(am_rng));
          hx_am[static_cast<size_t>(r) * K_am + c] = q;
          s += static_cast<int32_t>(q);
        }
        hxu_am[static_cast<size_t>(r)] = s;
      }
      uint8_t* dw_am = nullptr; uint16_t* dsr_am = nullptr;
      int8_t* dx_am = nullptr; float* dxs_am = nullptr; int32_t* dxu_am = nullptr;
      float *dy_am = nullptr, *dblk_v = nullptr, *dmax_v = nullptr;
      int32_t *dblk_i = nullptr, *darg_am = nullptr;
      const int n_mblk = (V_am + 127) / 128;
      (void)cudaMalloc(&dw_am, hw_am.size());
      (void)cudaMalloc(&dsr_am, hsr_am.size() * sizeof(uint16_t));
      (void)cudaMalloc(&dx_am, hx_am.size());
      (void)cudaMalloc(&dxs_am, hxs_am.size() * sizeof(float));
      (void)cudaMalloc(&dxu_am, hxu_am.size() * sizeof(int32_t));
      (void)cudaMalloc(&dy_am, static_cast<size_t>(R_am) * V_am * sizeof(float));
      (void)cudaMalloc(&dblk_v, static_cast<size_t>(R_am) * n_mblk * sizeof(float));
      (void)cudaMalloc(&dblk_i, static_cast<size_t>(R_am) * n_mblk * sizeof(int32_t));
      (void)cudaMalloc(&darg_am, static_cast<size_t>(R_am) * sizeof(int32_t));
      (void)cudaMalloc(&dmax_v, static_cast<size_t>(R_am) * sizeof(float));
      (void)cudaMemcpy(dw_am, hw_am.data(), hw_am.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dsr_am, hsr_am.data(), hsr_am.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dx_am, hx_am.data(), hx_am.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dxs_am, hxs_am.data(), hxs_am.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dxu_am, hxu_am.data(), hxu_am.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
          dw_am, dsr_am, nullptr, 1, dx_am, dxs_am, dxu_am, nullptr,
          R_am, V_am, K_am, V_am, false, false, false, dy_am, nullptr, nullptr);
      const bool sm80_ok_am = vx::gpu::device_arch_traits(device).cc >= 80;
      const bool ran_imma_am = vx::dense_fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(
          dw_am, dsr_am, dx_am, dxs_am, dxu_am, R_am, V_am, 0, K_am,
          dblk_v, dblk_i, dmax_v, darg_am, nullptr);
      (void)cudaDeviceSynchronize();

      if (!sm80_ok_am && !ran_imma_am) {
        std::printf(" [SKIP] FITQ 1.0 Batched Plain8 IMMA Fused LM-Argmax (requires sm_80+; cc=%d uses fallback)\n",
                    vx::gpu::device_arch_traits(device).cc);
      } else {
        std::vector<float> hy_am(static_cast<size_t>(R_am) * V_am);
        std::vector<int32_t> harg_am(static_cast<size_t>(R_am));
        std::vector<float> hmax_am(static_cast<size_t>(R_am));
        (void)cudaMemcpy(hy_am.data(), dy_am, hy_am.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(harg_am.data(), darg_am, harg_am.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(hmax_am.data(), dmax_v, hmax_am.size() * sizeof(float), cudaMemcpyDeviceToHost);

        int am_mm = 0;
        float am_vdiff = 0.0f;
        for (int r = 0; r < R_am; ++r) {
          int32_t best_id = 0;
          float best_v = -1e38f;
          for (int v = 0; v < V_am; ++v) {
            const float val = hy_am[static_cast<size_t>(r) * V_am + v];
            if (val > best_v) { best_v = val; best_id = v; }
          }
          if (harg_am[static_cast<size_t>(r)] != best_id) ++am_mm;
          am_vdiff = std::max(am_vdiff, std::fabs(hmax_am[static_cast<size_t>(r)] - best_v));
        }
        const bool ok_imma_am = ran_imma_am && (am_mm == 0) && (am_vdiff == 0.0f);
        if (!ok_imma_am) ++failures;
        std::printf(" [%s] FITQ 1.0 Batched Plain8 IMMA Fused LM-Argmax (R=%d, V=%d, K=%d): id_mm=%d/%d, val_diff=%.1e\n",
                    ok_imma_am ? "PASS" : "FAIL", R_am, V_am, K_am, am_mm, R_am, am_vdiff);
      }

      (void)cudaFree(dw_am); (void)cudaFree(dsr_am); (void)cudaFree(dx_am);
      (void)cudaFree(dxs_am); (void)cudaFree(dxu_am); (void)cudaFree(dy_am);
      (void)cudaFree(dblk_v); (void)cudaFree(dblk_i); (void)cudaFree(darg_am); (void)cudaFree(dmax_v);
    }

    // ---- Suite 8: Native FITQ 1.0 Bit-Exact 3-Way Horizontal FFN Slicing + Fitq1DenseFfnCpuPool (Compressed & Pre-Unpacked u8) ----
    for (const auto& f1_case : std::array<std::pair<vx::fitq::CodeType, const char*>, 2>{
             {{vx::fitq::CodeType::T3P5, "t3p5/maddubs"}, {vx::fitq::CodeType::T2P5, "t2p5/u8-i16"}}}) {
      const int H = 512;
      const int FF = 1536;  // 3 x 512 (exact rot_block = 512 slices: VRAM=512, DMA=512, CPU=512!)
      const int rot_in = 512;
      const int rot_out = 128;
      const uint8_t code = (f1_case.first == vx::fitq::CodeType::T3P5)
                               ? vx::dense_fitq1::kCodeT3P5
                               : vx::dense_fitq1::kCodeT2P5;
      const auto* cs = vx::fitq::code_spec(f1_case.first);
      const float unit = 0.025f;

      std::mt19937 f1_rng(20261220u + static_cast<uint32_t>(code));
      auto make_packed_mat = [&](int M_r, int K_c, const std::vector<uint32_t>& sin) {
        (void)sin;
        fitq::Fitq1MatrixView v;
        v.kind = vx::fitq::StorageKind::Packed;
        v.code = code;
        v.nrows = M_r;
        v.ncols = K_c;
        v.rot_in = rot_in;
        v.rot_out = rot_out;
        v.unit = unit;
        v.c256 = cs->c256;
        v.tile_words = cs->W;
        return v;
      };

      std::vector<uint32_t> sin_gu(static_cast<size_t>(H / 32));
      std::vector<uint32_t> sin_dn(static_cast<size_t>(FF / 32));
      std::vector<uint32_t> os_gu(static_cast<size_t>(FF / 32));
      std::vector<uint32_t> os_dn(static_cast<size_t>(H / 32));
      for (auto& w : sin_gu) w = f1_rng();
      for (auto& w : sin_dn) w = f1_rng();
      for (auto& w : os_gu) w = f1_rng();
      for (auto& w : os_dn) w = f1_rng();

      const size_t gu_st_words = static_cast<size_t>(FF / 16) * static_cast<size_t>(H / 16) * static_cast<size_t>(cs->W);
      const size_t dn_st_words = static_cast<size_t>(H / 16) * static_cast<size_t>(FF / 16) * static_cast<size_t>(cs->W);
      std::vector<uint32_t> g_st(gu_st_words), u_st(gu_st_words), d_st(dn_st_words);
      for (auto& w : g_st) w = f1_rng();
      for (auto& w : u_st) w = f1_rng();
      for (auto& w : d_st) w = f1_rng();

      // Half-precision positive scales (~0.02 .. 0.05)
      auto make_srow = [&](int n) {
        std::vector<uint16_t> sr(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
          const float sv = 0.02f + 0.01f * static_cast<float>((i * 7) % 13) / 13.0f;
          __half h = __float2half(sv);
          std::memcpy(&sr[static_cast<size_t>(i)], &h, 2);
        }
        return sr;
      };
      auto g_sr = make_srow(FF);
      auto u_sr = make_srow(FF);
      auto d_sr = make_srow(H);

      fitq::Fitq1MatrixView mv_g = make_packed_mat(FF, H, sin_gu);
      mv_g.streams = g_st.data(); mv_g.s_row = g_sr.data(); mv_g.out_signs = os_gu.data(); mv_g.sign_in = sin_gu.data();
      fitq::Fitq1MatrixView mv_u = make_packed_mat(FF, H, sin_gu);
      mv_u.streams = u_st.data(); mv_u.s_row = u_sr.data(); mv_u.out_signs = os_gu.data(); mv_u.sign_in = sin_gu.data();
      fitq::Fitq1MatrixView mv_d = make_packed_mat(H, FF, sin_dn);
      mv_d.streams = d_st.data(); mv_d.s_row = d_sr.data(); mv_d.out_signs = os_dn.data(); mv_d.sign_in = sin_dn.data();

      const int n_gpu = 1024;
      const int n_cpu = 512;
      std::vector<uint32_t> g_st_gpu(fitq::packed_row_slice_streams_bytes(mv_g, n_gpu) / 4);
      std::vector<uint16_t> g_sr_gpu(static_cast<size_t>(n_gpu));
      std::vector<uint32_t> g_os_gpu(static_cast<size_t>(n_gpu / 32));
      fitq::copy_packed_row_slice(mv_g, 0, n_gpu, g_st_gpu.data(), g_sr_gpu.data(), g_os_gpu.data());

      std::vector<uint32_t> u_st_gpu(fitq::packed_row_slice_streams_bytes(mv_u, n_gpu) / 4);
      std::vector<uint16_t> u_sr_gpu(static_cast<size_t>(n_gpu));
      std::vector<uint32_t> u_os_gpu(static_cast<size_t>(n_gpu / 32));
      fitq::copy_packed_row_slice(mv_u, 0, n_gpu, u_st_gpu.data(), u_sr_gpu.data(), u_os_gpu.data());

      std::vector<uint32_t> d_st_gpu(fitq::packed_col_slice_streams_bytes(mv_d, n_gpu) / 4);
      std::vector<uint32_t> d_si_gpu(static_cast<size_t>(n_gpu / 32));
      fitq::copy_packed_col_slice(mv_d, 0, n_gpu, d_st_gpu.data(), d_si_gpu.data());

      std::vector<uint32_t> g_st_cpu(fitq::packed_row_slice_streams_bytes(mv_g, n_cpu) / 4);
      std::vector<uint16_t> g_sr_cpu(static_cast<size_t>(n_cpu));
      std::vector<uint32_t> g_os_cpu(static_cast<size_t>(n_cpu / 32));
      fitq::copy_packed_row_slice(mv_g, n_gpu, n_cpu, g_st_cpu.data(), g_sr_cpu.data(), g_os_cpu.data());

      std::vector<uint32_t> u_st_cpu(fitq::packed_row_slice_streams_bytes(mv_u, n_cpu) / 4);
      std::vector<uint16_t> u_sr_cpu(static_cast<size_t>(n_cpu));
      std::vector<uint32_t> u_os_cpu(static_cast<size_t>(n_cpu / 32));
      fitq::copy_packed_row_slice(mv_u, n_gpu, n_cpu, u_st_cpu.data(), u_sr_cpu.data(), u_os_cpu.data());

      std::vector<uint32_t> d_st_cpu(fitq::packed_col_slice_streams_bytes(mv_d, n_cpu) / 4);
      std::vector<uint32_t> d_si_cpu(static_cast<size_t>(n_cpu / 32));
      fitq::copy_packed_col_slice(mv_d, n_gpu, n_cpu, d_st_cpu.data(), d_si_cpu.data());

      // Pre-unpacked row-major uint8_t weights for CPU slice (must be bit-identical to compressed CPU path!)
      const auto cpu_isa = vx::dense_fitq1_cpu::select_cpu_isa();
      std::vector<uint8_t> g_u8_cpu(static_cast<size_t>(n_cpu) * H);
      std::vector<uint8_t> u_u8_cpu(static_cast<size_t>(n_cpu) * H);
      std::vector<uint8_t> d_u8_cpu(static_cast<size_t>(H) * n_cpu);
      vx::dense_fitq1_cpu::unpack_packed_to_u8_mt(code, g_st_cpu.data(), n_cpu, H, g_u8_cpu.data(), cpu_isa, 4);
      vx::dense_fitq1_cpu::unpack_packed_to_u8_mt(code, u_st_cpu.data(), n_cpu, H, u_u8_cpu.data(), cpu_isa, 4);
      vx::dense_fitq1_cpu::unpack_packed_to_u8_mt(code, d_st_cpu.data(), H, n_cpu, d_u8_cpu.data(), cpu_isa, 4);

      const int R_f1 = 16;
      std::vector<float> h_x_f1(static_cast<size_t>(R_f1) * H);
      for (float& v : h_x_f1) v = nd(f1_rng) * 4.0f;

      auto dev_up = [](const auto& vec) {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        T* p = nullptr;
        (void)cudaMalloc(&p, vec.size() * sizeof(T));
        (void)cudaMemcpy(p, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice);
        return p;
      };
      float* d_xf1 = dev_up(h_x_f1);
      uint32_t* d_sin_gu = dev_up(sin_gu);
      uint32_t* d_sin_dn = dev_up(sin_dn);
      uint32_t* d_os_gu = dev_up(os_gu);
      uint32_t* d_os_dn = dev_up(os_dn);
      uint32_t* d_gst = dev_up(g_st); uint16_t* d_gsr = dev_up(g_sr);
      uint32_t* d_ust = dev_up(u_st); uint16_t* d_usr = dev_up(u_sr);
      uint32_t* d_dst = dev_up(d_st); uint16_t* d_dsr = dev_up(d_sr);
      uint32_t* d_gst_g = dev_up(g_st_gpu); uint16_t* d_gsr_g = dev_up(g_sr_gpu); uint32_t* d_gos_g = dev_up(g_os_gpu);
      uint32_t* d_ust_g = dev_up(u_st_gpu); uint16_t* d_usr_g = dev_up(u_sr_gpu); uint32_t* d_uos_g = dev_up(u_os_gpu);
      uint32_t* d_dst_g = dev_up(d_st_gpu); uint32_t* d_dsi_g = dev_up(d_si_gpu);

      int8_t* d_xi8 = nullptr; float* d_xs = nullptr; int32_t* d_xsum = nullptr;
      int8_t* d_hi8 = nullptr; float* d_hs = nullptr; int32_t* d_hsum = nullptr;
      float *d_g = nullptr, *d_u = nullptr, *d_y_full = nullptr, *d_y_gpu = nullptr;
      (void)cudaMalloc(&d_xi8, static_cast<size_t>(R_f1) * H);
      (void)cudaMalloc(&d_xs, static_cast<size_t>(R_f1) * sizeof(float));
      (void)cudaMalloc(&d_xsum, static_cast<size_t>(R_f1) * sizeof(int32_t));
      (void)cudaMalloc(&d_hi8, static_cast<size_t>(R_f1) * FF);
      (void)cudaMalloc(&d_hs, static_cast<size_t>(R_f1) * sizeof(float));
      (void)cudaMalloc(&d_hsum, static_cast<size_t>(R_f1) * sizeof(int32_t));
      (void)cudaMalloc(&d_g, static_cast<size_t>(R_f1) * FF * sizeof(float));
      (void)cudaMalloc(&d_u, static_cast<size_t>(R_f1) * FF * sizeof(float));
      (void)cudaMalloc(&d_y_full, static_cast<size_t>(R_f1) * H * sizeof(float));
      (void)cudaMalloc(&d_y_gpu, static_cast<size_t>(R_f1) * H * sizeof(float));

      vx::dense_fitq1::launch_m5_fitq1_rot_a8(d_xf1, d_sin_gu, R_f1, H, rot_in, false, 0.0f,
                                                  d_xi8, d_xs, d_xsum, nullptr, nullptr);
      // Full GPU reference FFN
      vx::dense_fitq1::launch_m5_fitq1_packed_linear(
          code, d_gst, d_gsr, d_os_gu, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, FF, H, FF, false, false, false, d_g, nullptr, nullptr);
      vx::dense_fitq1::launch_m5_fitq1_packed_linear(
          code, d_ust, d_usr, d_os_gu, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, FF, H, FF, false, false, false, d_u, nullptr, nullptr);
      kern::gpu::k_glu_activate<<<(R_f1 * FF + 255) / 256, 256>>>(d_g, d_u, R_f1 * FF, false, d_g);
      vx::dense_fitq1::launch_m5_fitq1_rot_a8(d_g, d_sin_dn, R_f1, FF, rot_in, false, 0.0f,
                                                  d_hi8, d_hs, d_hsum, nullptr, nullptr);
      vx::dense_fitq1::launch_m5_fitq1_packed_linear(
          code, d_dst, d_dsr, d_os_dn, unit, cs->c256, rot_out, d_hi8, d_hs, d_hsum, nullptr,
          R_f1, H, FF, H, false, false, false, d_y_full, nullptr, nullptr);

      // Sliced GPU part [0..1024)
      vx::dense_fitq1::launch_m5_fitq1_packed_linear(
          code, d_gst_g, d_gsr_g, d_gos_g, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, n_gpu, H, n_gpu, false, false, false, d_g, nullptr, nullptr);
      vx::dense_fitq1::launch_m5_fitq1_packed_linear(
          code, d_ust_g, d_usr_g, d_uos_g, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, n_gpu, H, n_gpu, false, false, false, d_u, nullptr, nullptr);
      kern::gpu::k_glu_activate<<<(R_f1 * n_gpu + 255) / 256, 256>>>(d_g, d_u, R_f1 * n_gpu, false, d_g);
      vx::dense_fitq1::launch_m5_fitq1_rot_a8(d_g, d_dsi_g, R_f1, n_gpu, rot_in, false, 0.0f,
                                                  d_hi8, d_hs, d_hsum, nullptr, nullptr);
      vx::dense_fitq1::launch_m5_fitq1_packed_linear(
          code, d_dst_g, d_dsr, d_os_dn, unit, cs->c256, rot_out, d_hi8, d_hs, d_hsum, nullptr,
          R_f1, H, n_gpu, H, false, false, false, d_y_gpu, nullptr, nullptr);
      (void)cudaDeviceSynchronize();

      std::vector<int8_t> h_xi8(static_cast<size_t>(R_f1) * H);
      std::vector<float> h_xs(static_cast<size_t>(R_f1));
      std::vector<int32_t> h_xsum(static_cast<size_t>(R_f1));
      std::vector<float> h_y_full(static_cast<size_t>(R_f1) * H);
      std::vector<float> h_y_gpu(static_cast<size_t>(R_f1) * H);
      std::vector<float> h_y_cpu_cmp(static_cast<size_t>(R_f1) * H, 0.0f);
      std::vector<float> h_y_cpu_u8(static_cast<size_t>(R_f1) * H, 0.0f);
      std::vector<float> h_y_cpu_cmp1(static_cast<size_t>(H), 0.0f);
      std::vector<float> h_y_cpu_u8_1(static_cast<size_t>(H), 0.0f);
      (void)cudaMemcpy(h_xi8.data(), d_xi8, h_xi8.size(), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_xs.data(), d_xs, h_xs.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_xsum.data(), d_xsum, h_xsum.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y_full.data(), d_y_full, h_y_full.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y_gpu.data(), d_y_gpu, h_y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

      vx::dense_fitq1_cpu::Fitq1DenseFfnCpuPool pool(4, {}, cpu_isa);
      vx::dense_fitq1_cpu::DenseFfnJob job;
      job.gate_streams = g_st_cpu.data(); job.gate_s_row = g_sr_cpu.data(); job.gate_out_signs = g_os_cpu.data();
      job.gate_unit = unit; job.gate_c256 = cs->c256; job.gate_code = code; job.gate_rot_out = rot_out;
      job.up_streams = u_st_cpu.data(); job.up_s_row = u_sr_cpu.data(); job.up_out_signs = u_os_cpu.data();
      job.up_unit = unit; job.up_c256 = cs->c256; job.up_code = code; job.up_rot_out = rot_out;
      job.dn_streams = d_st_cpu.data(); job.dn_s_row = d_sr.data(); job.dn_out_signs = os_dn.data();
      job.dn_sign_in = d_si_cpu.data(); job.dn_unit = unit; job.dn_c256 = cs->c256; job.dn_code = code;
      job.dn_rot_in = rot_in; job.dn_rot_out = rot_out;
      job.x_i8 = h_xi8.data(); job.x_scale = h_xs.data(); job.x_sum = h_xsum.data();
      job.R = R_f1; job.n_embd = H; job.n_cpu = n_cpu; job.is_geglu = false;
      job.ld_y = H;

      // 1) Compressed CPU path (R=8 and R=1)
      job.y_out = h_y_cpu_cmp.data();
      pool.submit(job);
      (void)pool.wait();
      job.R = 1;
      job.y_out = h_y_cpu_cmp1.data();
      pool.submit(job);
      (void)pool.wait();

      // 2) Pre-unpacked zero-decode u8 CPU path (R=8 and R=1)
      job.gate_u8 = g_u8_cpu.data();
      job.up_u8 = u_u8_cpu.data();
      job.dn_u8 = d_u8_cpu.data();
      job.R = R_f1;
      job.y_out = h_y_cpu_u8.data();
      pool.submit(job);
      (void)pool.wait();
      job.R = 1;
      job.y_out = h_y_cpu_u8_1.data();
      pool.submit(job);
      (void)pool.wait();

      float max_u8_diff_r8 = 0.0f, max_u8_diff_r1 = 0.0f;
      for (size_t i = 0; i < h_y_cpu_cmp.size(); ++i) {
        max_u8_diff_r8 = std::max(max_u8_diff_r8, std::fabs(h_y_cpu_cmp[i] - h_y_cpu_u8[i]));
      }
      for (size_t i = 0; i < h_y_cpu_cmp1.size(); ++i) {
        max_u8_diff_r1 = std::max(max_u8_diff_r1, std::fabs(h_y_cpu_cmp1[i] - h_y_cpu_u8_1[i]));
      }

      std::vector<float> h_y_comb(h_y_full.size());
      for (size_t i = 0; i < h_y_full.size(); ++i) h_y_comb[i] = h_y_gpu[i] + h_y_cpu_u8[i];
      const double cos_f1_3way = cosine_similarity(h_y_comb, h_y_full);
      const bool ok_f1_3way = (cos_f1_3way > 0.9999) && (max_u8_diff_r8 < 1e-5f) && (max_u8_diff_r1 < 1e-5f);
      if (!ok_f1_3way) ++failures;
      std::printf(" [%s] FITQ 1.0 3-Way FFN (%s, R=1/%d, rot=512): cos=%.6f, u8_diff(R=1/8)=%.1e/%.1e\n",
                  ok_f1_3way ? "PASS" : "FAIL", f1_case.second, R_f1, cos_f1_3way, max_u8_diff_r1, max_u8_diff_r8);

      (void)cudaFree(d_xf1); (void)cudaFree(d_sin_gu); (void)cudaFree(d_sin_dn);
      (void)cudaFree(d_os_gu); (void)cudaFree(d_os_dn);
      (void)cudaFree(d_gst); (void)cudaFree(d_gsr); (void)cudaFree(d_ust); (void)cudaFree(d_usr);
      (void)cudaFree(d_dst); (void)cudaFree(d_dsr);
      (void)cudaFree(d_gst_g); (void)cudaFree(d_gsr_g); (void)cudaFree(d_gos_g);
      (void)cudaFree(d_ust_g); (void)cudaFree(d_usr_g); (void)cudaFree(d_uos_g);
      (void)cudaFree(d_dst_g); (void)cudaFree(d_dsi_g);
      (void)cudaFree(d_xi8); (void)cudaFree(d_xs); (void)cudaFree(d_xsum);
      (void)cudaFree(d_hi8); (void)cudaFree(d_hs); (void)cudaFree(d_hsum);
      (void)cudaFree(d_g); (void)cudaFree(d_u); (void)cudaFree(d_y_full); (void)cudaFree(d_y_gpu);
    }

    // Large-K (K=6656, rot_in=512) warp-register `cta_rot512_a8_large_k` bit-exact parity vs exact FP32 rotation:
    {
      const int R_rk = 4, K_rk = 6656;
      std::mt19937 rk_rng(777888);
      std::vector<float> hx(static_cast<size_t>(R_rk) * K_rk);
      for (float& v : hx) v = nd(rk_rng) * 3.0f;
      std::vector<uint32_t> hsin(static_cast<size_t>(K_rk / 32));
      for (uint32_t& w : hsin) w = rk_rng();
      float *dx = nullptr, *df32 = nullptr, *d_f32_ref = nullptr, *d_sc = nullptr;
      uint32_t* dsin = nullptr;
      int8_t* di8 = nullptr;
      int32_t* dsum = nullptr;
      (void)cudaMalloc(&dx, hx.size() * sizeof(float));
      (void)cudaMalloc(&df32, hx.size() * sizeof(float));
      (void)cudaMalloc(&d_f32_ref, hx.size() * sizeof(float));
      (void)cudaMalloc(&dsin, hsin.size() * sizeof(uint32_t));
      (void)cudaMalloc(&di8, hx.size());
      (void)cudaMalloc(&d_sc, R_rk * sizeof(float));
      (void)cudaMalloc(&dsum, R_rk * sizeof(int32_t));
      (void)cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dsin, hsin.data(), hsin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
      vx::dense_fitq1::launch_m5_fitq1_rot_a8(dx, dsin, R_rk, K_rk, 512, false, 0.0f, di8, d_sc, dsum, df32, nullptr);
      vx::dense_fitq1::launch_m5_fitq1_rot_f32(dx, dsin, R_rk, K_rk, 512, false, 0.0f, d_f32_ref, nullptr);
      (void)cudaDeviceSynchronize();
      std::vector<int8_t> hi8(hx.size());
      std::vector<float> hsc(R_rk), href(hx.size());
      std::vector<int32_t> hsum(R_rk);
      (void)cudaMemcpy(hi8.data(), di8, hi8.size(), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hsc.data(), d_sc, hsc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hsum.data(), dsum, hsum.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(href.data(), d_f32_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost);
      int max_qdiff = 0;
      int sum_mm = 0;
      for (int r = 0; r < R_rk; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < K_rk; ++c) amax = std::max(amax, std::fabs(href[static_cast<size_t>(r) * K_rk + c]));
        const float inv = 127.0f / std::max(amax, 1e-8f);
        int32_t sref = 0;
        for (int c = 0; c < K_rk; ++c) {
          const int qref = std::clamp(static_cast<int>(std::lrintf(href[static_cast<size_t>(r) * K_rk + c] * inv)), -127, 127);
          const int qgot = static_cast<int>(hi8[static_cast<size_t>(r) * K_rk + c]);
          max_qdiff = std::max(max_qdiff, std::abs(qref - qgot));
          sref += qgot;
        }
        if (sref != hsum[static_cast<size_t>(r)]) ++sum_mm;
      }
      const bool ok_rk = (max_qdiff <= 1) && (sum_mm == 0);
      if (!ok_rk) ++failures;
      std::printf(" [%s] FITQ 1.0 Large-K Warp-Reg rot512_a8 (K=%d, R=%d): max_qdiff=%d, sum_mm=%d\n",
                  ok_rk ? "PASS" : "FAIL", K_rk, R_rk, max_qdiff, sum_mm);
      (void)cudaFree(dx); (void)cudaFree(df32); (void)cudaFree(d_f32_ref);
      (void)cudaFree(dsin); (void)cudaFree(di8); (void)cudaFree(d_sc); (void)cudaFree(dsum);
    }
  }

  // ---- Suite 7: Universal Dense Models (All 30 GGML Formats GEMV + cuBLAS FP16 Prefill, Fast GEMV Sweep, LayerNorm, Non-Gated GELU, head_dim=80, YaRN, Heterogeneous Engine) ----
  {
    // 7a) All 30 GGML quant formats: M=5 GEMV AND M=64 cuBLAS FP16 strip prefill (N=131 non-mult-8, M=64 > 32 exercises cuBLAS FP16 prefill on fast-GEMV formats too!)
    const int N_u = 131;
    const int K_u = 512;
    const int M_gemv = 5;
    const int M_pf = 64;
    std::mt19937 urng(20261221);
    std::uniform_int_distribution<int> u8d(0, 255);
    std::vector<float> hx_u(static_cast<size_t>(M_pf) * K_u);
    for (float& v : hx_u) v = nd(urng) * 4.0f;

    float *dx_u = nullptr, *dy_gemv = nullptr, *dy_pf = nullptr;
    void* d_sc_u = nullptr;
    const size_t sc_u_bytes = 4ull << 20;
    (void)cudaMalloc(&dx_u, hx_u.size() * sizeof(float));
    (void)cudaMalloc(&dy_gemv, static_cast<size_t>(M_gemv) * N_u * sizeof(float));
    (void)cudaMalloc(&dy_pf, static_cast<size_t>(M_pf) * N_u * sizeof(float));
    (void)cudaMalloc(&d_sc_u, sc_u_bytes);
    (void)cudaMemcpy(dx_u, hx_u.data(), hx_u.size() * sizeof(float), cudaMemcpyHostToDevice);

    const uint32_t u_types[] = {
        static_cast<uint32_t>(vx::GgmlType::F32),     static_cast<uint32_t>(vx::GgmlType::F16),
        static_cast<uint32_t>(vx::GgmlType::BF16),    static_cast<uint32_t>(vx::GgmlType::Q4_0),
        static_cast<uint32_t>(vx::GgmlType::Q4_1),    static_cast<uint32_t>(vx::GgmlType::Q5_0),
        static_cast<uint32_t>(vx::GgmlType::Q5_1),    static_cast<uint32_t>(vx::GgmlType::Q8_0),
        static_cast<uint32_t>(vx::GgmlType::Q8_1),    static_cast<uint32_t>(vx::GgmlType::Q1_0),
        static_cast<uint32_t>(vx::GgmlType::Q2_0),    static_cast<uint32_t>(vx::GgmlType::Q2_K),
        static_cast<uint32_t>(vx::GgmlType::Q3_K),    static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q5_K),    static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::Q8_K),    static_cast<uint32_t>(vx::GgmlType::IQ1_S),
        static_cast<uint32_t>(vx::GgmlType::IQ1_M),   static_cast<uint32_t>(vx::GgmlType::IQ2_XXS),
        static_cast<uint32_t>(vx::GgmlType::IQ2_XS),  static_cast<uint32_t>(vx::GgmlType::IQ2_S),
        static_cast<uint32_t>(vx::GgmlType::IQ3_XXS), static_cast<uint32_t>(vx::GgmlType::IQ3_S),
        static_cast<uint32_t>(vx::GgmlType::IQ4_NL),  static_cast<uint32_t>(vx::GgmlType::IQ4_XS),
        static_cast<uint32_t>(vx::GgmlType::TQ1_0),   static_cast<uint32_t>(vx::GgmlType::TQ2_0),
        static_cast<uint32_t>(vx::GgmlType::MXFP4),   static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
    };

    auto set_f16_le = [](uint8_t* p, float v) {
      const uint16_t h = vx::quant::fp32_to_fp16(v);
      p[0] = static_cast<uint8_t>(h & 0xFFu);
      p[1] = static_cast<uint8_t>(h >> 8);
    };

    int u_pass = 0;
    int u_total = 0;
    for (uint32_t tp : u_types) {
      ++u_total;
      const size_t rb = vx::quant::row_bytes(tp, K_u);
      std::vector<uint8_t> hw(static_cast<size_t>(N_u) * rb);
      if (tp == static_cast<uint32_t>(vx::GgmlType::F32)) {
        auto* fp = reinterpret_cast<float*>(hw.data());
        for (int i = 0; i < N_u * K_u; ++i) fp[i] = nd(urng) * 0.5f;
      } else if (tp == static_cast<uint32_t>(vx::GgmlType::F16)) {
        for (int i = 0; i < N_u * K_u; ++i) set_f16_le(hw.data() + static_cast<size_t>(i) * 2, nd(urng));
      } else if (tp == static_cast<uint32_t>(vx::GgmlType::BF16)) {
        for (int i = 0; i < N_u * K_u; ++i) {
          const uint16_t b = vx::quant::fp32_to_bf16(nd(urng));
          hw[static_cast<size_t>(i) * 2 + 0] = static_cast<uint8_t>(b & 0xFFu);
          hw[static_cast<size_t>(i) * 2 + 1] = static_cast<uint8_t>(b >> 8);
        }
      } else {
        // Fill payload bytes randomly, then overwrite header scales with clean finite values!
        for (uint8_t& b : hw) b = static_cast<uint8_t>(u8d(urng));
        const auto ti = vx::ggml_type_info(tp);
        const int nb = K_u / static_cast<int>(ti->block_elems);
        for (int r = 0; r < N_u; ++r) {
          for (int b = 0; b < nb; ++b) {
            uint8_t* blk = hw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * ti->block_bytes;
            const float sc_d = 0.005f + 0.015f * std::fabs(nd(urng));
            const float sc_m = 0.01f * nd(urng);
            switch (static_cast<vx::GgmlType>(tp)) {
              case vx::GgmlType::Q4_0:
              case vx::GgmlType::Q5_0:
              case vx::GgmlType::Q8_0:
              case vx::GgmlType::Q1_0:
              case vx::GgmlType::Q2_0:
              case vx::GgmlType::IQ4_NL:
              case vx::GgmlType::IQ4_XS:
              case vx::GgmlType::IQ1_S:
              case vx::GgmlType::IQ2_XXS:
              case vx::GgmlType::IQ2_XS:
              case vx::GgmlType::IQ2_S:
              case vx::GgmlType::IQ3_XXS:
              case vx::GgmlType::IQ3_S:
                set_f16_le(blk, sc_d * 0.25f);
                break;
              case vx::GgmlType::Q4_1:
              case vx::GgmlType::Q5_1:
              case vx::GgmlType::Q8_1:
              case vx::GgmlType::Q4_K:
              case vx::GgmlType::Q5_K:
                set_f16_le(blk, sc_d * 0.25f);
                set_f16_le(blk + 2, std::fabs(sc_m));
                break;
              case vx::GgmlType::Q2_K:
                set_f16_le(blk + 80, sc_d * 0.25f);
                set_f16_le(blk + 82, std::fabs(sc_m));
                break;
              case vx::GgmlType::Q3_K:
                set_f16_le(blk + 108, sc_d * 0.125f);
                break;
              case vx::GgmlType::Q6_K:
                set_f16_le(blk + 208, sc_d * 0.0625f);
                break;
              case vx::GgmlType::Q8_K: {
                const float sf = sc_d * 0.0625f;
                std::memcpy(blk, &sf, sizeof(sf));
                break;
              }
              case vx::GgmlType::IQ1_M: {
                const uint16_t h16 = vx::quant::fp32_to_fp16(sc_d * 0.125f);
                blk[49] = static_cast<uint8_t>((blk[49] & 0x0Fu) | ((h16 & 0x000Fu) << 4));
                blk[51] = static_cast<uint8_t>((blk[51] & 0x0Fu) | (h16 & 0x00F0u));
                blk[53] = static_cast<uint8_t>((blk[53] & 0x0Fu) | ((h16 >> 4) & 0x00F0u));
                blk[55] = static_cast<uint8_t>((blk[55] & 0x0Fu) | ((h16 >> 8) & 0x00F0u));
                break;
              }
              case vx::GgmlType::TQ1_0:
                set_f16_le(blk + 52, sc_d);
                break;
              case vx::GgmlType::TQ2_0:
                set_f16_le(blk + 64, sc_d);
                break;
              case vx::GgmlType::MXFP4:
                blk[0] = static_cast<uint8_t>(124 + ((r + b) & 3));
                break;
              case vx::GgmlType::GGML_NVFP4:
                blk[0] = static_cast<uint8_t>(0x30u + ((r + b) & 7));
                blk[1] = static_cast<uint8_t>(0x38u + ((r + b + 1) & 7));
                blk[2] = static_cast<uint8_t>(0x28u + ((r + b + 2) & 7));
                blk[3] = static_cast<uint8_t>(0x34u + ((r + b + 3) & 7));
                break;
              default:
                break;
            }
          }
        }
      }

      std::vector<float> ref_pf(static_cast<size_t>(M_pf) * N_u, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_u));
      for (int r = 0; r < N_u; ++r) {
        vx::quant::dequant_row(tp, hw.data() + static_cast<size_t>(r) * rb, K_u, row_deq.data());
        for (int m = 0; m < M_pf; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_u; ++k) acc += static_cast<double>(row_deq[static_cast<size_t>(k)]) * hx_u[static_cast<size_t>(m) * K_u + k];
          ref_pf[static_cast<size_t>(m) * N_u + r] = static_cast<float>(acc);
        }
      }
      std::vector<float> ref_gemv(ref_pf.begin(), ref_pf.begin() + static_cast<std::ptrdiff_t>(M_gemv * N_u));

      uint8_t* dw_u = nullptr;
      (void)cudaMalloc(&dw_u, hw.size() + 64);
      (void)cudaMemset(dw_u + hw.size(), 0, 64);
      (void)cudaMemcpy(dw_u, hw.data(), hw.size(), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_u, rb, N_u, K_u, dx_u, K_u,
                                          nullptr, nullptr, nullptr, M_gemv, dy_gemv, N_u,
                                          false, /*exact_fp32=*/true, /*allow_tc=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_u, rb, N_u, K_u, dx_u, K_u,
                                          nullptr, nullptr, nullptr, M_pf, dy_pf, N_u,
                                          false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          nullptr, false, d_sc_u, sc_u_bytes, false);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_gemv(ref_gemv.size()), h_pf(ref_pf.size());
      (void)cudaMemcpy(h_gemv.data(), dy_gemv, h_gemv.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_pf.data(), dy_pf, h_pf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(dw_u);

      float max_gemv_err = 0.0f;
      for (size_t i = 0; i < ref_gemv.size(); ++i) {
        max_gemv_err = std::max(max_gemv_err, std::fabs(h_gemv[i] - ref_gemv[i]));
      }
      const double cos_gemv = cosine_similarity(h_gemv, ref_gemv);
      const double cos_pf = cosine_similarity(h_pf, ref_pf);
      // On Hopper sm_90a, Q8_0 M>=32 dispatches directly to native Block-128 FP8 E4M3 WGMMA (3-bit mantissa -> cos ~0.9993).
      const bool hopper_q8_fp8 =
          (tp == static_cast<uint32_t>(vx::GgmlType::Q8_0)) && (kern::gpu::current_device_cc() == 90);
      const double min_cos_pf = hopper_q8_fp8 ? 0.9985 : 0.9999;
      const bool ok_tp = (cos_gemv > 0.99999) && (cos_pf > min_cos_pf);
      if (ok_tp) ++u_pass;
      else {
        ++failures;
        std::printf(" [FAIL] Universal %-7s GEMV err=%.2e cos=%.7f | cuBLAS-FP16-Prefill cos=%.7f\n",
                    std::string(vx::ggml_type_name(tp)).c_str(), max_gemv_err, cos_gemv, cos_pf);
      }
    }
    (void)cudaFree(dx_u); (void)cudaFree(dy_gemv); (void)cudaFree(dy_pf); (void)cudaFree(d_sc_u);
    std::printf(" [%s] Universal GGML-28 + MXFP4 + NVFP4 Formats (GEMV M=5 + cuBLAS FP16 Prefill M=64, N=131): %d/%d passed\n",
                (u_pass == u_total) ? "PASS" : "FAIL", u_pass, u_total);

    // 7a-fast) Exhaustive Fast-GEMV Sweep: M in {1,2,4,5,8,12} x K in {512,768} x accumulate in {false,true}
    //          + OutSeg4 (nseg=3) with non-unit scales across {Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL, Q4_0}
    {
      const uint32_t fast_types[] = {
          static_cast<uint32_t>(vx::GgmlType::Q4_K),
          static_cast<uint32_t>(vx::GgmlType::Q5_K),
          static_cast<uint32_t>(vx::GgmlType::Q6_K),
          static_cast<uint32_t>(vx::GgmlType::Q8_0),
          static_cast<uint32_t>(vx::GgmlType::IQ4_XS),
          static_cast<uint32_t>(vx::GgmlType::IQ4_NL),
          static_cast<uint32_t>(vx::GgmlType::Q4_0),
      };
      const int sweep_ks[] = {512, 768};
      const int sweep_ms[] = {1, 2, 4, 5, 8, 12};
      const int N_f = 131;
      const int seg_n[3] = {47, 39, 45};  // 47 + 39 + 45 = 131
      const float seg_sc[3] = {0.75f, 1.25f, 0.5f};
      int fast_pass = 0;
      int fast_total = 0;

      for (int K_f : sweep_ks) {
        std::vector<float> hx_f(static_cast<size_t>(12) * K_f);
        for (float& v : hx_f) v = nd(urng) * 4.0f;
        float* dx_f = nullptr;
        float* dy_f = nullptr;
        float* dy_s0 = nullptr;
        float* dy_s1 = nullptr;
        float* dy_s2 = nullptr;
        (void)cudaMalloc(&dx_f, hx_f.size() * sizeof(float));
        (void)cudaMalloc(&dy_f, static_cast<size_t>(12) * N_f * sizeof(float));
        (void)cudaMalloc(&dy_s0, static_cast<size_t>(12) * seg_n[0] * sizeof(float));
        (void)cudaMalloc(&dy_s1, static_cast<size_t>(12) * seg_n[1] * sizeof(float));
        (void)cudaMalloc(&dy_s2, static_cast<size_t>(12) * seg_n[2] * sizeof(float));
        (void)cudaMemcpy(dx_f, hx_f.data(), hx_f.size() * sizeof(float), cudaMemcpyHostToDevice);

        std::vector<float> h_bias(static_cast<size_t>(12) * N_f);
        for (float& v : h_bias) v = nd(urng) * 2.0f;

        for (uint32_t tp : fast_types) {
          const size_t rb = vx::quant::row_bytes(tp, K_f);
          std::vector<uint8_t> hw(static_cast<size_t>(N_f) * rb);
          for (uint8_t& b : hw) b = static_cast<uint8_t>(u8d(urng));
          const auto ti = vx::ggml_type_info(tp);
          const int nb = K_f / static_cast<int>(ti->block_elems);
          for (int r = 0; r < N_f; ++r) {
            for (int b = 0; b < nb; ++b) {
              uint8_t* blk = hw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * ti->block_bytes;
              const float sc_d = 0.005f + 0.015f * std::fabs(nd(urng));
              const float sc_m = 0.01f * nd(urng);
              switch (static_cast<vx::GgmlType>(tp)) {
                case vx::GgmlType::Q4_0:
                case vx::GgmlType::Q8_0:
                case vx::GgmlType::IQ4_NL:
                case vx::GgmlType::IQ4_XS:
                  set_f16_le(blk, sc_d * 0.25f);
                  break;
                case vx::GgmlType::Q4_K:
                case vx::GgmlType::Q5_K:
                  set_f16_le(blk, sc_d * 0.25f);
                  set_f16_le(blk + 2, std::fabs(sc_m));
                  break;
                case vx::GgmlType::Q6_K:
                  set_f16_le(blk + 208, sc_d * 0.0625f);
                  break;
                default:
                  break;
              }
            }
          }

          std::vector<float> ref_all(static_cast<size_t>(12) * N_f, 0.0f);
          std::vector<float> row_deq(static_cast<size_t>(K_f));
          for (int r = 0; r < N_f; ++r) {
            vx::quant::dequant_row(tp, hw.data() + static_cast<size_t>(r) * rb, K_f, row_deq.data());
            for (int m = 0; m < 12; ++m) {
              double acc = 0.0;
              for (int k = 0; k < K_f; ++k) {
                acc += static_cast<double>(row_deq[static_cast<size_t>(k)]) * hx_f[static_cast<size_t>(m) * K_f + k];
              }
              ref_all[static_cast<size_t>(m) * N_f + r] = static_cast<float>(acc);
            }
          }

          uint8_t* dw_f = nullptr;
          (void)cudaMalloc(&dw_f, hw.size() + 64);
          (void)cudaMemset(dw_f + hw.size(), 0, 64);
          (void)cudaMemcpy(dw_f, hw.data(), hw.size(), cudaMemcpyHostToDevice);

          for (int M_f : sweep_ms) {
            for (bool acc_mode : {false, true}) {
              ++fast_total;
              const size_t n_el = static_cast<size_t>(M_f) * N_f;
              if (acc_mode) {
                (void)cudaMemcpy(dy_f, h_bias.data(), n_el * sizeof(float), cudaMemcpyHostToDevice);
              } else {
                (void)cudaMemset(dy_f, 0, n_el * sizeof(float));
              }
              kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_f, rb, N_f, K_f, dx_f, K_f,
                                                  nullptr, nullptr, nullptr, M_f, dy_f, N_f,
                                                  acc_mode, /*exact_fp32=*/true, /*allow_tc=*/false);
              (void)cudaDeviceSynchronize();
              std::vector<float> h_out(n_el), h_ref(n_el);
              (void)cudaMemcpy(h_out.data(), dy_f, n_el * sizeof(float), cudaMemcpyDeviceToHost);
              for (size_t i = 0; i < n_el; ++i) {
                h_ref[i] = acc_mode ? (h_bias[i] + ref_all[i]) : ref_all[i];
              }
              const double cos_v = cosine_similarity(h_out, h_ref);
              if (cos_v > 0.99999) {
                ++fast_pass;
              } else {
                ++failures;
                std::printf(" [FAIL] Fast-GEMV %-7s K=%d M=%d acc=%d cos=%.7f\n",
                            std::string(vx::ggml_type_name(tp)).c_str(), K_f, M_f, acc_mode ? 1 : 0, cos_v);
              }
            }
          }

          // OutSeg4 (nseg=3) test at M=5 & M=12 with non-unit segment scales and accumulate=true
          for (int M_seg : {5, 12}) {
            ++fast_total;
            std::vector<float> hb0(static_cast<size_t>(M_seg) * seg_n[0]);
            std::vector<float> hb1(static_cast<size_t>(M_seg) * seg_n[1]);
            std::vector<float> hb2(static_cast<size_t>(M_seg) * seg_n[2]);
            for (float& v : hb0) v = nd(urng);
            for (float& v : hb1) v = nd(urng);
            for (float& v : hb2) v = nd(urng);
            (void)cudaMemcpy(dy_s0, hb0.data(), hb0.size() * sizeof(float), cudaMemcpyHostToDevice);
            (void)cudaMemcpy(dy_s1, hb1.data(), hb1.size() * sizeof(float), cudaMemcpyHostToDevice);
            (void)cudaMemcpy(dy_s2, hb2.data(), hb2.size() * sizeof(float), cudaMemcpyHostToDevice);

            kern::gpu::OutSeg4 segs;
            segs.nseg = 3;
            segs.y[0] = dy_s0; segs.end_row[0] = seg_n[0]; segs.ldy[0] = seg_n[0]; segs.scale[0] = seg_sc[0];
            segs.y[1] = dy_s1; segs.end_row[1] = seg_n[0] + seg_n[1]; segs.ldy[1] = seg_n[1]; segs.scale[1] = seg_sc[1];
            segs.y[2] = dy_s2; segs.end_row[2] = N_f; segs.ldy[2] = seg_n[2]; segs.scale[2] = seg_sc[2];

            kern::gpu::launch_dense_linear_segs_cuda(
                nullptr, tp, dw_f, rb, N_f, K_f, dx_f, K_f,
                nullptr, nullptr, nullptr, M_seg, segs, /*accumulate=*/true,
                /*exact_fp32=*/true, /*allow_tc=*/false);
            (void)cudaDeviceSynchronize();

            std::vector<float> ho0(hb0.size()), ho1(hb1.size()), ho2(hb2.size());
            (void)cudaMemcpy(ho0.data(), dy_s0, ho0.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho1.data(), dy_s1, ho1.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho2.data(), dy_s2, ho2.size() * sizeof(float), cudaMemcpyDeviceToHost);

            std::vector<float> flat_out, flat_ref;
            flat_out.reserve(static_cast<size_t>(M_seg) * N_f);
            flat_ref.reserve(static_cast<size_t>(M_seg) * N_f);
            for (int m = 0; m < M_seg; ++m) {
              for (int r = 0; r < seg_n[0]; ++r) {
                flat_out.push_back(ho0[static_cast<size_t>(m) * seg_n[0] + r]);
                flat_ref.push_back(hb0[static_cast<size_t>(m) * seg_n[0] + r] +
                                   ref_all[static_cast<size_t>(m) * N_f + r] * seg_sc[0]);
              }
              for (int r = 0; r < seg_n[1]; ++r) {
                flat_out.push_back(ho1[static_cast<size_t>(m) * seg_n[1] + r]);
                flat_ref.push_back(hb1[static_cast<size_t>(m) * seg_n[1] + r] +
                                   ref_all[static_cast<size_t>(m) * N_f + seg_n[0] + r] * seg_sc[1]);
              }
              for (int r = 0; r < seg_n[2]; ++r) {
                flat_out.push_back(ho2[static_cast<size_t>(m) * seg_n[2] + r]);
                flat_ref.push_back(hb2[static_cast<size_t>(m) * seg_n[2] + r] +
                                   ref_all[static_cast<size_t>(m) * N_f + seg_n[0] + seg_n[1] + r] * seg_sc[2]);
              }
            }
            const double cos_seg = cosine_similarity(flat_out, flat_ref);
            if (cos_seg > 0.99999) {
              ++fast_pass;
            } else {
              ++failures;
              std::printf(" [FAIL] Fast-GEMV OutSeg4(nseg=3) %-7s K=%d M=%d cos=%.7f\n",
                          std::string(vx::ggml_type_name(tp)).c_str(), K_f, M_seg, cos_seg);
            }
          }
          (void)cudaFree(dw_f);
        }
        (void)cudaFree(dx_f); (void)cudaFree(dy_f);
        (void)cudaFree(dy_s0); (void)cudaFree(dy_s1); (void)cudaFree(dy_s2);
      }
      std::printf(" [%s] Community GGUF Fast-GEMV Sweep (7 fmts x K={512,768} x M={1,2,4,5,8,12} x acc + OutSeg4 nseg=3): %d/%d passed\n",
                  (fast_pass == fast_total) ? "PASS" : "FAIL", fast_pass, fast_total);
    }

    failures += check_q4k_tc_volta();
    failures += check_q4k_mmq_volta();

    // Direct independent GGML ground-truth vector check on GPU for MXFP4 (32 elems) & GGML_NVFP4 (64 elems)
    // using unit basis vectors e_k so a shared CPU+GPU indexing error can never cancel out!
    {
      uint8_t h_mxfp4[17]{};
      h_mxfp4[0] = 128u;  // d = 2.0
      h_mxfp4[1] = 0x92u; // y[0]=+2.0, y[16]=-1.0
      h_mxfp4[2] = 0xB3u; // y[1]=+3.0, y[17]=-3.0

      uint8_t h_nvfp4[36]{};
      h_nvfp4[0] = 0x38u;  // sb0 d = 1.0
      h_nvfp4[1] = 0x40u;  // sb1 d = 2.0
      h_nvfp4[4 + 0] = 0x92u;  // y[0]=+1.0, y[8]=-0.5
      h_nvfp4[4 + 8] = 0xC4u;  // y[16]=+4.0, y[24]=-4.0

      std::vector<float> h_eye64(64 * 64, 0.0f);
      for (int k = 0; k < 64; ++k) h_eye64[static_cast<size_t>(k) * 64 + k] = 1.0f;
      std::vector<float> h_eye32(32 * 32, 0.0f);
      for (int k = 0; k < 32; ++k) h_eye32[static_cast<size_t>(k) * 32 + k] = 1.0f;

      uint8_t *d_mx = nullptr, *d_nv = nullptr;
      float *d_e32 = nullptr, *d_e64 = nullptr, *d_o32 = nullptr, *d_o64 = nullptr;
      (void)cudaMalloc(&d_mx, 64); (void)cudaMemset(d_mx, 0, 64);
      (void)cudaMalloc(&d_nv, 64); (void)cudaMemset(d_nv, 0, 64);
      (void)cudaMalloc(&d_e32, 32 * 32 * sizeof(float));
      (void)cudaMalloc(&d_e64, 64 * 64 * sizeof(float));
      (void)cudaMalloc(&d_o32, 32 * sizeof(float));
      (void)cudaMalloc(&d_o64, 64 * sizeof(float));
      (void)cudaMemcpy(d_mx, h_mxfp4, sizeof(h_mxfp4), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_nv, h_nvfp4, sizeof(h_nvfp4), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_e32, h_eye32.data(), h_eye32.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_e64, h_eye64.data(), h_eye64.size() * sizeof(float), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, static_cast<uint32_t>(vx::GgmlType::MXFP4),
                                          d_mx, 17, 1, 32, d_e32, 32, nullptr, nullptr, nullptr, 32, d_o32, 1,
                                          false, /*exact_fp32=*/true, /*allow_tc=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
                                          d_nv, 36, 1, 64, d_e64, 64, nullptr, nullptr, nullptr, 64, d_o64, 1,
                                          false, /*exact_fp32=*/true, /*allow_tc=*/false);
      (void)cudaDeviceSynchronize();
      float g_mx[32]{}, g_nv[64]{};
      (void)cudaMemcpy(g_mx, d_o32, sizeof(g_mx), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(g_nv, d_o64, sizeof(g_nv), cudaMemcpyDeviceToHost);
      (void)cudaFree(d_mx); (void)cudaFree(d_nv); (void)cudaFree(d_e32);
      (void)cudaFree(d_e64); (void)cudaFree(d_o32); (void)cudaFree(d_o64);

      const bool ok_mx = (std::fabs(g_mx[0] - 2.0f) < 1e-5f) && (std::fabs(g_mx[1] - 3.0f) < 1e-5f) &&
                         (std::fabs(g_mx[2]) < 1e-5f) && (std::fabs(g_mx[16] - (-1.0f)) < 1e-5f) &&
                         (std::fabs(g_mx[17] - (-3.0f)) < 1e-5f);
      const bool ok_nv = (std::fabs(g_nv[0] - 1.0f) < 1e-5f) && (std::fabs(g_nv[1]) < 1e-5f) &&
                         (std::fabs(g_nv[8] - (-0.5f)) < 1e-5f) && (std::fabs(g_nv[16] - 4.0f) < 1e-5f) &&
                         (std::fabs(g_nv[24] - (-4.0f)) < 1e-5f);
      if (!ok_mx || !ok_nv) ++failures;
      std::printf(" [%s] GPU Direct GGML Ground-Truth Indexing (MXFP4 y[0]=%.1f,y[16]=%.1f | NVFP4 y[0]=%.1f,y[8]=%.1f,y[16]=%.1f,y[24]=%.1f)\n",
                  (ok_mx && ok_nv) ? "PASS" : "FAIL", g_mx[0], g_mx[16], g_nv[0], g_nv[8], g_nv[16], g_nv[24]);
    }

    // 7b) End-to-End Heterogeneous Q4_K / Q6_K / Q8_0 + LayerNorm + Non-Gated GELU + Biases + head_dim=80 + YaRN RoPE Engine vs Golden CPU!
    {
      ref::RawDenseWeights rw;
      auto& sp = rw.spec;
      sp.name = "synthetic-hetero-q4km-ln-d80-yarn";
      sp.family = model::Family::GenericDense;
      sp.act = model::ActKind::GELU;
      sp.norm_kind = model::NormKind::LayerNorm;
      sp.n_layer = 2;
      sp.n_embd = 256;
      sp.n_vocab = 128;
      sp.rms_eps = 1e-5f;
      sp.embd_type = static_cast<uint32_t>(vx::GgmlType::F16);
      sp.head_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);
      sp.attn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
      sp.ffn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);

      auto make_quant_mat = [&](uint32_t tp, int rows, int cols) {
        ref::RawTensor t;
        t.type = tp;
        t.nrows = rows;
        t.ncols = cols;
        const size_t rb = vx::quant::row_bytes(tp, cols);
        t.owned.resize(static_cast<size_t>(rows) * rb);
        if (tp == static_cast<uint32_t>(vx::GgmlType::F16)) {
          for (int i = 0; i < rows * cols; ++i) set_f16_le(t.owned.data() + static_cast<size_t>(i) * 2, nd(urng));
          return t;
        }
        for (uint8_t& b : t.owned) b = static_cast<uint8_t>(u8d(urng));
        const auto ti = vx::ggml_type_info(tp);
        const int nb = cols / static_cast<int>(ti->block_elems);
        for (int r = 0; r < rows; ++r) {
          for (int b = 0; b < nb; ++b) {
            uint8_t* blk = t.owned.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * ti->block_bytes;
            const float sc_d = 0.004f + 0.006f * std::fabs(nd(urng));
            if (tp == static_cast<uint32_t>(vx::GgmlType::Q4_K)) {
              set_f16_le(blk, sc_d * 0.25f);
              set_f16_le(blk + 2, sc_d * 0.5f);
            } else if (tp == static_cast<uint32_t>(vx::GgmlType::Q6_K)) {
              set_f16_le(blk + 208, sc_d * 0.05f);
            } else if (tp == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
              set_f16_le(blk, sc_d * 0.08f);
            }
          }
        }
        return t;
      };
      auto make_vec = [&](int n, float base) {
        std::vector<float> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = base + nd(urng) * 0.1f;
        return v;
      };

      rw.token_embd = make_quant_mat(sp.embd_type, sp.n_vocab, sp.n_embd);
      rw.output_norm = make_vec(sp.n_embd, 1.0f);
      rw.output_norm_bias = make_vec(sp.n_embd, 0.02f);
      rw.output_head = make_quant_mat(sp.head_type, sp.n_vocab, sp.n_embd);
      sp.bytes_embd = rw.token_embd.owned.size();
      sp.bytes_head = rw.output_head.owned.size();
      sp.bytes_norms = static_cast<uint64_t>(sp.n_embd) * 8u;

      for (int l = 0; l < sp.n_layer; ++l) {
        model::LayerSpec ls;
        ls.layer_idx = l;
        ls.n_head = 4;
        ls.n_head_kv = 2;
        ls.head_dim = 80;       // Non-32-multiple head_dim!
        ls.rope_dim = 64;       // Partial RoPE (64 of 80)!
        ls.rope_base = 10000.0f;
        ls.rope_scaling_kind = model::RopeScalingKind::YaRN;
        ls.rope_llama3_factor = 4.0f;
        ls.rope_llama3_orig_ctx = 4096;
        ls.n_ff = 512;
        ls.has_ffn_gate = false;
        ls.has_qkv_bias = true;
        ls.has_o_bias = true;
        ls.has_ffn_bias = true;
        ls.has_norm_bias = true;
        ls.layer_attn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.wq_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.wk_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.wv_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);  // Heterogeneous Attn (Q4_K_M style)!
        ls.wo_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);  // K=320 (divisible by 32)
        ls.layer_ffn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.ffn_up_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.ffn_down_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);  // Heterogeneous FFN (Q4_K_M style)!

        ref::RawLayerWeights lw;
        lw.attn_norm = make_vec(sp.n_embd, 1.0f);
        lw.attn_norm_bias = make_vec(sp.n_embd, -0.02f);
        lw.ffn_norm = make_vec(sp.n_embd, 1.0f);
        lw.ffn_norm_bias = make_vec(sp.n_embd, 0.03f);
        lw.wq = make_quant_mat(ls.wq_type, ls.q_dim(), sp.n_embd);
        lw.wk = make_quant_mat(ls.wk_type, ls.kv_dim(), sp.n_embd);
        lw.wv = make_quant_mat(ls.wv_type, ls.kv_dim(), sp.n_embd);
        lw.wo = make_quant_mat(ls.wo_type, sp.n_embd, ls.q_dim());
        lw.bq = make_vec(ls.q_dim(), 0.01f);
        lw.bk = make_vec(ls.kv_dim(), -0.01f);
        lw.bv = make_vec(ls.kv_dim(), 0.015f);
        lw.bo = make_vec(sp.n_embd, 0.02f);
        lw.ffn_up = make_quant_mat(ls.ffn_up_type, ls.n_ff, sp.n_embd);
        lw.ffn_down = make_quant_mat(ls.ffn_down_type, sp.n_embd, ls.n_ff);
        lw.b_ffn_up = make_vec(ls.n_ff, 0.01f);
        lw.b_ffn_down = make_vec(sp.n_embd, -0.01f);

        const uint64_t ab = lw.wq.owned.size() + lw.wk.owned.size() + lw.wv.owned.size() + lw.wo.owned.size();
        const uint64_t fb = lw.ffn_up.owned.size() + lw.ffn_down.owned.size();
        sp.layer_attn_bytes.push_back(ab);
        sp.layer_ffn_bytes.push_back(fb);
        sp.bytes_attn_total += ab;
        sp.bytes_ffn_total += fb;
        sp.layers.push_back(ls);
        rw.layers.push_back(std::move(lw));
      }

      plan::SplitPlan hplan{};
      hplan.attn_layers_in_vram = 2;
      hplan.pinned_head_vram_bytes = sp.bytes_head + sp.bytes_norms;
      hplan.layers.resize(2);
      for (int l = 0; l < 2; ++l) {
        hplan.layers[l].layer_idx = l;
        hplan.layers[l].attn_in_vram = true;
        hplan.layers[l].total_ffn_blocks128 = 4;  // 512 neurons -> split 256 VRAM + 256 CPU on L1!
        hplan.layers[l].vram_ffn_blocks128 = (l == 0) ? 4 : 2;
        hplan.layers[l].dma_ffn_blocks128 = 0;
        hplan.layers[l].cpu_ffn_blocks128 = (l == 0) ? 0 : 2;
      }

      ref::GoldenCpuReference gold(rw, 64, /*kv_int8=*/true);
      engine::EngineConfig hcfg;
      hcfg.device = device;
      hcfg.max_context = 64;
      hcfg.cpu_threads = 2;
      hcfg.exact_fp32_fitq = false;
      hcfg.allow_imma = true;
      engine::HybridDenseEngine heng(rw, hplan, hcfg);

      const std::vector<int32_t> htoks = {
          2, 11, 27, 45, 63, 19, 88, 7, 102, 33, 14, 51, 90, 22, 6, 41, 79, 13, 55, 117
      };
      std::vector<float> r_lg(128), g_lg(128), pf_lg(128);
      double max_dec_kl = 0.0;
      int dec_top_ok = 0;
      for (int32_t tk : htoks) {
        gold.forward_token(tk, r_lg.data());
        const int32_t gt = heng.decode_one(tk, g_lg.data());
        const int32_t rt = static_cast<int32_t>(std::max_element(r_lg.begin(), r_lg.end()) - r_lg.begin());
        if (gt == rt) ++dec_top_ok;
        max_dec_kl = std::max(max_dec_kl, kl_divergence_logits(r_lg.data(), g_lg.data(), 128));
      }
      heng.reset_kv();
      const int32_t pf_top = heng.prefill(htoks, pf_lg.data());
      const int32_t last_rt = static_cast<int32_t>(std::max_element(r_lg.begin(), r_lg.end()) - r_lg.begin());
      const double pf_kl = kl_divergence_logits(r_lg.data(), pf_lg.data(), 128);
      const bool ok_het = (max_dec_kl < 1e-3) && (pf_kl < 1e-3) &&
                          (dec_top_ok >= static_cast<int>(htoks.size()) - 1) && (pf_top == last_rt);
      if (!ok_het) ++failures;
      std::printf(" [%s] End-to-End Heterogeneous Q4_K/Q6_K/Q8_0 + LayerNorm + Non-Gated GELU + Biases + head_dim=80 + YaRN + Hybrid Offload: dec_KL=%.2e, pf_KL=%.2e, greedy=%d/%zu\n",
                  ok_het ? "PASS" : "FAIL", max_dec_kl, pf_kl, dec_top_ok, htoks.size());
    }

    // ---- Suite 7: GPU Zero-Full-Vocab-D2H Exact SpecInfer Softmax Query & Residual Sampler Parity (M=16, V=202048, T=0.7) ----
    {
      const int M_sp = 16;
      const int V_sp = 202048;
      std::mt19937 sp_rng(202607);
      std::normal_distribution<float> sp_nd(0.0f, 3.2f);
      std::vector<float> h_raw(static_cast<size_t>(M_sp) * V_sp);
      for (float& v : h_raw) v = sp_nd(sp_rng);
      // Plant a few sharp high-probability peaks per row to exercise softmax tails, min_p, and sparse residual subtraction!
      for (int m = 0; m < M_sp; ++m) {
        h_raw[static_cast<size_t>(m) * V_sp + (m * 997 + 13) % V_sp] = 18.5f;
        h_raw[static_cast<size_t>(m) * V_sp + (m * 4093 + 77) % V_sp] = 17.8f;
        h_raw[static_cast<size_t>(m) * V_sp + (m * 8191 + 5) % V_sp] = 16.4f;
      }

      float* d_raw = nullptr;
      (void)cudaMalloc(&d_raw, h_raw.size() * sizeof(float));
      (void)cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice);

      kern::gpu::GpuSpecSamplerState st{};
      const bool init_ok = (st.init() == cudaSuccess);

      // Build synthetic 15-edge tree query + grammar mask (masking ~70% of vocab)
      kern::gpu::DevEdgeQuery64 dq{};
      dq.count = M_sp - 1;
      for (int c = 1; c < M_sp; ++c) {
        dq.row[c - 1] = c - 1;
        dq.tok[c - 1] = ((c - 1) * 997 + 13) % V_sp;
      }
      const int mw = (V_sp + 63) / 64;
      std::vector<std::vector<uint64_t>> masks(static_cast<size_t>(M_sp), std::vector<uint64_t>(static_cast<size_t>(mw), 0ull));
      std::vector<const uint64_t*> mask_ptrs(static_cast<size_t>(M_sp));
      for (int m = 0; m < M_sp; ++m) {
        for (int w = 0; w < mw; ++w) {
          masks[static_cast<size_t>(m)][static_cast<size_t>(w)] =
              (static_cast<uint64_t>(sp_rng()) << 32) ^ static_cast<uint64_t>(sp_rng());
          masks[static_cast<size_t>(m)][static_cast<size_t>(w)] &=
              ((static_cast<uint64_t>(sp_rng()) << 32) ^ static_cast<uint64_t>(sp_rng()));
        }
        // Guarantee peak tokens are allowed
        const int pk0 = (m * 997 + 13) % V_sp;
        const int pk1 = (m * 4093 + 77) % V_sp;
        masks[static_cast<size_t>(m)][static_cast<size_t>(pk0 >> 6)] |= (1ull << (pk0 & 63));
        masks[static_cast<size_t>(m)][static_cast<size_t>(pk1 >> 6)] |= (1ull << (pk1 & 63));
        mask_ptrs[static_cast<size_t>(m)] = masks[static_cast<size_t>(m)].data();
      }

      double worst_prob_err = 0.0;
      int sample_mismatches = 0;
      int sample_total = 0;
      double worst_copy_err = 0.0;

      struct CaseCfg { float mult; float cap; float temp; float min_p; bool use_mask; };
      const CaseCfg cases[3] = {
          {1.0f, 0.0f, 0.7f, 0.0f, false},   // Muse-Glimmer T=0.7 unguided
          {1.0f, 30.0f, 0.7f, 0.05f, false}, // Gemma-4 softcap + min_p=0.05
          {1.0f, 0.0f, 0.7f, 0.0f, true},    // T=0.7 Grammar-Guided JSON bitmask
      };
      for (int ci = 0; ci < 3; ++ci) {
        const auto& cc = cases[ci];
        float rmax[engine::kMaxSpecWindow] = {};
        double rZ[engine::kMaxSpecWindow] = {};
        float eprob[engine::GpuLogitQuery::kMaxEdges] = {};
        (void)kern::gpu::gpu_query_tree_probs(
            nullptr, st, d_raw, M_sp, V_sp, cc.mult, cc.cap, cc.temp, cc.min_p, dq,
            rmax, rZ, eprob, cc.use_mask ? mask_ptrs.data() : nullptr, cc.use_mask ? mw : 0);

        // Compare edge probs + single-row residual sample against exact FP64 CPU reference!
        const float inv_t = 1.0f / cc.temp;
        for (int c = 1; c < M_sp; ++c) {
          const int r = dq.row[c - 1];
          const int tk = dq.tok[c - 1];
          const float* row_ptr = h_raw.data() + static_cast<size_t>(r) * V_sp;
          float mx = -1e38f;
          std::vector<float> scaled(static_cast<size_t>(V_sp), -1e38f);
          for (int i = 0; i < V_sp; ++i) {
            if (cc.use_mask && ((masks[static_cast<size_t>(r)][static_cast<size_t>(i >> 6)] >> (i & 63)) & 1ull) == 0ull) continue;
            float v = row_ptr[i] * cc.mult;
            if (cc.cap > 0.0f) v = cc.cap * std::tanh(v / cc.cap);
            scaled[static_cast<size_t>(i)] = v;
            mx = std::max(mx, v * inv_t);
          }
          double Z_ref = 0.0;
          std::vector<float> p_ref(static_cast<size_t>(V_sp), 0.0f);
          for (int i = 0; i < V_sp; ++i) {
            if (scaled[static_cast<size_t>(i)] <= -1e30f) continue;
            const float e = std::exp(scaled[static_cast<size_t>(i)] * inv_t - mx);
            if (cc.min_p > 0.0f && e < cc.min_p) continue;
            p_ref[static_cast<size_t>(i)] = e;
            Z_ref += static_cast<double>(e);
          }
          const float inv_z = static_cast<float>(1.0 / std::max(1e-30, Z_ref));
          for (float& pv : p_ref) pv *= inv_z;
          worst_prob_err = std::max(worst_prob_err, std::fabs(static_cast<double>(eprob[c - 1]) - static_cast<double>(p_ref[static_cast<size_t>(tk)])));

          if (c == 4) {
            // Verify copy_logit_row on softcapped row too
            if (ci == 1) {
              std::vector<float> h_cp(static_cast<size_t>(V_sp));
              (void)kern::gpu::gpu_copy_logit_row(nullptr, st, d_raw, r, V_sp, cc.mult, cc.cap, h_cp.data());
              for (int i = 0; i < V_sp; ++i) {
                worst_copy_err = std::max(worst_copy_err, std::fabs(static_cast<double>(h_cp[static_cast<size_t>(i)]) - static_cast<double>(scaled[static_cast<size_t>(i)])));
              }
            }
            // Verify exact residual categorical draw across 6 u_rand draws with sparse subtraction!
            kern::gpu::DevSparseSub64 dsub{};
            const int pk0 = (r * 997 + 13) % V_sp;
            const int pk1 = (r * 4093 + 77) % V_sp;
            dsub.count = 3;
            dsub.ids[0] = pk0; dsub.probs[0] = 0.45f;
            dsub.ids[1] = pk1; dsub.probs[1] = 2.0f;  // zeroed deterministic backup!
            dsub.ids[2] = 17;  dsub.probs[2] = 0.01f;

            std::vector<float> p_rem = p_ref;
            for (int k = 0; k < dsub.count; ++k) {
              p_rem[static_cast<size_t>(dsub.ids[k])] = std::max(0.0f, p_rem[static_cast<size_t>(dsub.ids[k])] - dsub.probs[k]);
            }
            double rem_sum = 0.0;
            for (float v : p_rem) rem_sum += static_cast<double>(v);
            const std::vector<float>& dist = (rem_sum > 1e-12) ? p_rem : p_ref;
            const double dist_tot = (rem_sum > 1e-12) ? rem_sum : 1.0;

            for (double u : {0.0, 0.05, 0.27, 0.53, 0.81, 0.9999}) {
              int32_t gpu_tok = -1;
              (void)kern::gpu::gpu_sample_residual_row(
                  nullptr, st, d_raw, r, V_sp, cc.mult, cc.cap, cc.temp, cc.min_p,
                  rmax[r], rZ[r], dsub, u, gpu_tok,
                  cc.use_mask ? mask_ptrs[static_cast<size_t>(r)] : nullptr, cc.use_mask ? mw : 0);
              double rem_t = u * dist_tot;
              int32_t cpu_tok = 0;
              for (int i = 0; i < V_sp; ++i) {
                if (dist[static_cast<size_t>(i)] > 0.0f) cpu_tok = i;
                rem_t -= static_cast<double>(dist[static_cast<size_t>(i)]);
                if (rem_t <= 0.0 && dist[static_cast<size_t>(i)] > 0.0f) { cpu_tok = i; break; }
              }
              ++sample_total;
              if (gpu_tok != cpu_tok) ++sample_mismatches;
            }
          }
        }
      }

      st.free_all();
      (void)cudaFree(d_raw);
      const bool ok_sp = init_ok && (worst_prob_err < 1e-6) && (worst_copy_err < 1e-5) && (sample_mismatches == 0);
      if (!ok_sp) ++failures;
      std::printf(" [%s] GPU SpecInfer Exact Softmax & Residual Sampler (M=%d, V=%d, T=0.7/softcap/min_p/grammar): max_p_err=%.2e, copy_err=%.2e, sample=%d/%d\n",
                  ok_sp ? "PASS" : "FAIL", M_sp, V_sp, worst_prob_err, worst_copy_err,
                  sample_total - sample_mismatches, sample_total);
    }
  }

  // ---- Suite 8: v0.7.0 Commercial Engine (Batched/Paged FlashAttn, FP4-KV+FWHT32, GPU LoRA, Gemma4 PLE, Multi-GPU Pipeline, ContinuousBatchScheduler + Logprobs + Embeddings) ----
  {
    if (kern::gpu::current_device_cc() == 70) failures += check_paged_kv_page_placement(device);

    // 8a) Batched FlashAttention (`k_flash_batch_m16n8k16_d128_sm86`) — Contiguous vs Paged KV (`block_tables`) bit-exact & FP32 CPU parity
    {
      constexpr int C_b = 4;
      constexpr int n_head = 4;
      constexpr int n_kv = 2;
      constexpr int D = 128;
      constexpr int kv_dim = n_kv * D;
      constexpr int q_dim = n_head * D;
      constexpr int max_ctx = 128;
      constexpr int n_blocks = 32;  // 32 * 16 = 512 rows in paged pool
      constexpr int bt_stride = 8;  // 128 / 16 = 8 blocks/slot
      const int prefix_lens[C_b] = {20, 37, 15, 48};
      const int m_lens[C_b] = {1, 4, 2, 3};
      int total_m = 0;
      for (int c = 0; c < C_b; ++c) total_m += m_lens[c];

      std::mt19937 brng(20260801);
      std::normal_distribution<float> bnd(0.0f, 0.35f);

      std::vector<float> h_q(static_cast<size_t>(total_m) * q_dim);
      for (float& v : h_q) v = bnd(brng);

      // Contiguous KV layout: [C_b * max_ctx, kv_dim] FP16
      std::vector<__half> h_kc(static_cast<size_t>(C_b) * max_ctx * kv_dim, __float2half(0.0f));
      std::vector<__half> h_vc(static_cast<size_t>(C_b) * max_ctx * kv_dim, __float2half(0.0f));
      // Paged KV layout: [n_blocks * 16, kv_dim] FP16 with scrambled non-contiguous block permutation!
      std::vector<__half> h_kp(static_cast<size_t>(n_blocks) * 16 * kv_dim, __float2half(0.0f));
      std::vector<__half> h_vp(static_cast<size_t>(n_blocks) * 16 * kv_dim, __float2half(0.0f));
      std::vector<int32_t> h_bt(static_cast<size_t>(C_b) * bt_stride, -1);

      int perm[n_blocks];
      for (int b = 0; b < n_blocks; ++b) perm[b] = (b * 11 + 5) % n_blocks;
      int next_pblk = 0;

      std::vector<kern::gpu::BatchSeqDesc> descs_c(C_b), descs_p(C_b);
      std::vector<int32_t> h_tok_seq(static_cast<size_t>(total_m));
      std::vector<int32_t> h_pos(static_cast<size_t>(total_m));
      std::vector<int32_t> h_slots_c(static_cast<size_t>(total_m));
      std::vector<int32_t> h_slots_p(static_cast<size_t>(total_m));
      std::vector<uint32_t> h_mask(static_cast<size_t>(total_m));

      int rcur = 0;
      int max_seq_toks = 0;
      int max_pref = 0;
      for (int c = 0; c < C_b; ++c) {
        max_seq_toks = std::max(max_seq_toks, m_lens[c]);
        max_pref = std::max(max_pref, prefix_lens[c]);
        const int tot_len = prefix_lens[c] + m_lens[c];
        const int need_b = (tot_len + 15) / 16;
        for (int b = 0; b < need_b; ++b) h_bt[static_cast<size_t>(c) * bt_stride + b] = perm[next_pblk++];
        for (int t = 0; t < tot_len; ++t) {
          const int crow = c * max_ctx + t;
          const int pblk = h_bt[static_cast<size_t>(c) * bt_stride + (t / 16)];
          const int prow = pblk * 16 + (t & 15);
          for (int d = 0; d < kv_dim; ++d) {
            const __half kh = __float2half(bnd(brng));
            const __half vh = __float2half(bnd(brng));
            h_kc[static_cast<size_t>(crow) * kv_dim + d] = kh;
            h_vc[static_cast<size_t>(crow) * kv_dim + d] = vh;
            h_kp[static_cast<size_t>(prow) * kv_dim + d] = kh;
            h_vp[static_cast<size_t>(prow) * kv_dim + d] = vh;
          }
        }
        descs_c[static_cast<size_t>(c)] = kern::gpu::BatchSeqDesc{rcur, m_lens[c], c * max_ctx, prefix_lens[c]};
        descs_p[static_cast<size_t>(c)] = kern::gpu::BatchSeqDesc{rcur, m_lens[c], c, prefix_lens[c]};
        for (int j = 0; j < m_lens[c]; ++j) {
          h_tok_seq[static_cast<size_t>(rcur + j)] = c;
          h_pos[static_cast<size_t>(rcur + j)] = prefix_lens[c] + j;
          h_slots_c[static_cast<size_t>(rcur + j)] = c * max_ctx + prefix_lens[c] + j;
          const int pblk = h_bt[static_cast<size_t>(c) * bt_stride + ((prefix_lens[c] + j) / 16)];
          h_slots_p[static_cast<size_t>(rcur + j)] = pblk * 16 + ((prefix_lens[c] + j) & 15);
          h_mask[static_cast<size_t>(rcur + j)] = (1u << (j + 1)) - 1u;
        }
        rcur += m_lens[c];
      }

      float *dq = nullptr, *do_c = nullptr, *do_p = nullptr;
      __half *dkc = nullptr, *dvc = nullptr, *dkp = nullptr, *dvp = nullptr;
      kern::gpu::BatchSeqDesc *ddesc_c = nullptr, *ddesc_p = nullptr;
      int32_t *dtseq = nullptr, *dpos = nullptr, *dsc = nullptr, *dsp = nullptr, *dbt = nullptr;
      uint32_t* dmask = nullptr;
      (void)cudaMalloc(&dq, h_q.size() * sizeof(float));
      (void)cudaMalloc(&do_c, h_q.size() * sizeof(float));
      (void)cudaMalloc(&do_p, h_q.size() * sizeof(float));
      (void)cudaMalloc(&dkc, h_kc.size() * sizeof(__half));
      (void)cudaMalloc(&dvc, h_vc.size() * sizeof(__half));
      (void)cudaMalloc(&dkp, h_kp.size() * sizeof(__half));
      (void)cudaMalloc(&dvp, h_vp.size() * sizeof(__half));
      (void)cudaMalloc(&ddesc_c, descs_c.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&ddesc_p, descs_p.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&dtseq, h_tok_seq.size() * sizeof(int32_t));
      (void)cudaMalloc(&dpos, h_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&dsc, h_slots_c.size() * sizeof(int32_t));
      (void)cudaMalloc(&dsp, h_slots_p.size() * sizeof(int32_t));
      (void)cudaMalloc(&dbt, h_bt.size() * sizeof(int32_t));
      (void)cudaMalloc(&dmask, h_mask.size() * sizeof(uint32_t));
      (void)cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dkc, h_kc.data(), h_kc.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dvc, h_vc.data(), h_vc.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dkp, h_kp.data(), h_kp.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dvp, h_vp.data(), h_vp.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(ddesc_c, descs_c.data(), descs_c.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(ddesc_p, descs_p.data(), descs_p.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dtseq, h_tok_seq.data(), h_tok_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dpos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dsc, h_slots_c.data(), h_slots_c.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dsp, h_slots_p.data(), h_slots_p.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dbt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dmask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      const float inv_s = 1.0f / std::sqrt(static_cast<float>(D));
      kern::gpu::launch_flash_attention_batch<false>(
          nullptr, dq, dkc, dvc, total_m, ddesc_c, dtseq, C_b, max_seq_toks, max_pref,
          n_head, n_kv, D, inv_s, 0.0f, false, max_ctx, max_ctx,
          dpos, dsc, dmask, do_c, nullptr, nullptr, nullptr, nullptr, 0);
      kern::gpu::launch_flash_attention_batch<false>(
          nullptr, dq, dkp, dvp, total_m, ddesc_p, dtseq, C_b, max_seq_toks, max_pref,
          n_head, n_kv, D, inv_s, 0.0f, false, max_ctx, max_ctx,
          dpos, dsp, dmask, do_p, nullptr, nullptr, nullptr, dbt, bt_stride);
      (void)cudaDeviceSynchronize();

      std::vector<float> hoc(h_q.size()), hop(h_q.size());
      (void)cudaMemcpy(hoc.data(), do_c, hoc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hop.data(), do_p, hop.size() * sizeof(float), cudaMemcpyDeviceToHost);

      float max_cp = 0.0f;
      for (size_t i = 0; i < hoc.size(); ++i) max_cp = std::max(max_cp, std::fabs(hoc[i] - hop[i]));

      // Verify against exact FP32 CPU attention reference
      float max_ref = 0.0f;
      for (int c = 0; c < C_b; ++c) {
        const auto& sd = descs_c[static_cast<size_t>(c)];
        for (int j = 0; j < sd.tok_count; ++j) {
          const int row = sd.tok_offset + j;
          const int kv_len = sd.prefix_len + j + 1;
          for (int h = 0; h < n_head; ++h) {
            const int kv_h = h / (n_head / n_kv);
            const float* qv = h_q.data() + static_cast<size_t>(row) * q_dim + h * D;
            std::vector<double> sc(static_cast<size_t>(kv_len));
            double mx = -1e30;
            for (int t = 0; t < kv_len; ++t) {
              const __half* kv = h_kc.data() + static_cast<size_t>(c * max_ctx + t) * kv_dim + kv_h * D;
              double dot = 0.0;
              for (int d = 0; d < D; ++d) dot += static_cast<double>(qv[d]) * __half2float(kv[d]);
              sc[static_cast<size_t>(t)] = dot * inv_s;
              mx = std::max(mx, sc[static_cast<size_t>(t)]);
            }
            double sum = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); sum += s; }
            for (int d = 0; d < D; ++d) {
              double acc = 0.0;
              for (int t = 0; t < kv_len; ++t) {
                const __half* vv = h_vc.data() + static_cast<size_t>(c * max_ctx + t) * kv_dim + kv_h * D;
                acc += (sc[static_cast<size_t>(t)] / sum) * __half2float(vv[d]);
              }
              max_ref = std::max(max_ref, std::fabs(static_cast<float>(acc) - hoc[static_cast<size_t>(row) * q_dim + h * D + d]));
            }
          }
        }
      }
      const bool ok_battn = (max_cp == 0.0f) && (max_ref < 5e-3f);
      if (!ok_battn) ++failures;
      std::printf(" [%s] Batched FlashAttention (C=%d, M=%d, D=128): Contig-vs-Paged diff=%.1e, vs-CPU=%.2e\n",
                  ok_battn ? "PASS" : "FAIL", C_b, total_m, max_cp, max_ref);

      (void)cudaFree(dq); (void)cudaFree(do_c); (void)cudaFree(do_p);
      (void)cudaFree(dkc); (void)cudaFree(dvc); (void)cudaFree(dkp); (void)cudaFree(dvp);
      (void)cudaFree(ddesc_c); (void)cudaFree(ddesc_p); (void)cudaFree(dtseq);
      (void)cudaFree(dpos); (void)cudaFree(dsc); (void)cudaFree(dsp);
      (void)cudaFree(dbt); (void)cudaFree(dmask);
    }

    // 8a-2) Batched Multi-Sequence Prefill FlashAttention (`k_flash_batch_prefill_m16n8k16_d128_sm86`, max_seq_toks > 32, Contig vs Paged!)
    {
      constexpr int C_bp = 4;
      constexpr int n_head = 4;
      constexpr int n_kv = 2;
      constexpr int D = 128;
      constexpr int kv_dim = n_kv * D;
      constexpr int q_dim = n_head * D;
      constexpr int max_ctx = 192;
      constexpr int n_blocks = 64;
      constexpr int bt_stride = 12;  // 192 / 16 = 12 blocks/slot
      const int prefix_lens[C_bp] = {0, 19, 32, 7};
      const int m_lens[C_bp] = {48, 65, 37, 80};  // max_seq_toks = 80 > 32 -> dispatches m16n8k16 batched prefill!
      int total_m = 0;
      for (int c = 0; c < C_bp; ++c) total_m += m_lens[c];

      std::mt19937 bprng(20260811);
      std::normal_distribution<float> bpnd(0.0f, 0.35f);
      std::vector<float> h_q(static_cast<size_t>(total_m) * q_dim);
      for (float& v : h_q) v = bpnd(bprng);

      std::vector<__half> h_kc(static_cast<size_t>(C_bp) * max_ctx * kv_dim, __float2half(0.0f));
      std::vector<__half> h_vc(static_cast<size_t>(C_bp) * max_ctx * kv_dim, __float2half(0.0f));
      std::vector<__half> h_kp(static_cast<size_t>(n_blocks) * 16 * kv_dim, __float2half(0.0f));
      std::vector<__half> h_vp(static_cast<size_t>(n_blocks) * 16 * kv_dim, __float2half(0.0f));
      std::vector<int32_t> h_bt(static_cast<size_t>(C_bp) * bt_stride, -1);

      int perm[n_blocks];
      for (int b = 0; b < n_blocks; ++b) perm[b] = (b * 13 + 7) % n_blocks;
      int next_pblk = 0;

      std::vector<kern::gpu::BatchSeqDesc> descs_c(C_bp), descs_p(C_bp);
      std::vector<int32_t> h_tok_seq(static_cast<size_t>(total_m));
      std::vector<int32_t> h_pos(static_cast<size_t>(total_m));
      int rcur = 0, max_seq_toks = 0, max_pref = 0;
      for (int c = 0; c < C_bp; ++c) {
        max_seq_toks = std::max(max_seq_toks, m_lens[c]);
        max_pref = std::max(max_pref, prefix_lens[c]);
        const int tot_len = prefix_lens[c] + m_lens[c];
        const int need_b = (tot_len + 15) / 16;
        for (int b = 0; b < need_b; ++b) h_bt[static_cast<size_t>(c) * bt_stride + b] = perm[next_pblk++];
        for (int t = 0; t < tot_len; ++t) {
          const int crow = c * max_ctx + t;
          const int pblk = h_bt[static_cast<size_t>(c) * bt_stride + (t / 16)];
          const int prow = pblk * 16 + (t & 15);
          for (int d = 0; d < kv_dim; ++d) {
            const __half kh = __float2half(bpnd(bprng));
            const __half vh = __float2half(bpnd(bprng));
            h_kc[static_cast<size_t>(crow) * kv_dim + d] = kh;
            h_vc[static_cast<size_t>(crow) * kv_dim + d] = vh;
            h_kp[static_cast<size_t>(prow) * kv_dim + d] = kh;
            h_vp[static_cast<size_t>(prow) * kv_dim + d] = vh;
          }
        }
        descs_c[static_cast<size_t>(c)] = kern::gpu::BatchSeqDesc{rcur, m_lens[c], c * max_ctx, prefix_lens[c]};
        descs_p[static_cast<size_t>(c)] = kern::gpu::BatchSeqDesc{rcur, m_lens[c], c, prefix_lens[c]};
        for (int j = 0; j < m_lens[c]; ++j) {
          h_tok_seq[static_cast<size_t>(rcur + j)] = c;
          h_pos[static_cast<size_t>(rcur + j)] = prefix_lens[c] + j;
        }
        rcur += m_lens[c];
      }

      float *dq = nullptr, *do_c = nullptr, *do_p = nullptr;
      __half *dkc = nullptr, *dvc = nullptr, *dkp = nullptr, *dvp = nullptr;
      kern::gpu::BatchSeqDesc *ddesc_c = nullptr, *ddesc_p = nullptr;
      int32_t *dtseq = nullptr, *dpos = nullptr, *dbt = nullptr;
      (void)cudaMalloc(&dq, h_q.size() * sizeof(float));
      (void)cudaMalloc(&do_c, h_q.size() * sizeof(float));
      (void)cudaMalloc(&do_p, h_q.size() * sizeof(float));
      (void)cudaMalloc(&dkc, h_kc.size() * sizeof(__half));
      (void)cudaMalloc(&dvc, h_vc.size() * sizeof(__half));
      (void)cudaMalloc(&dkp, h_kp.size() * sizeof(__half));
      (void)cudaMalloc(&dvp, h_vp.size() * sizeof(__half));
      (void)cudaMalloc(&ddesc_c, descs_c.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&ddesc_p, descs_p.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&dtseq, h_tok_seq.size() * sizeof(int32_t));
      (void)cudaMalloc(&dpos, h_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&dbt, h_bt.size() * sizeof(int32_t));
      (void)cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dkc, h_kc.data(), h_kc.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dvc, h_vc.data(), h_vc.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dkp, h_kp.data(), h_kp.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dvp, h_vp.data(), h_vp.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(ddesc_c, descs_c.data(), descs_c.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(ddesc_p, descs_p.data(), descs_p.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dtseq, h_tok_seq.data(), h_tok_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dpos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dbt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      const float inv_s = 1.0f / std::sqrt(static_cast<float>(D));
      kern::gpu::launch_flash_attention_batch<false>(
          nullptr, dq, dkc, dvc, total_m, ddesc_c, dtseq, C_bp, max_seq_toks, max_pref,
          n_head, n_kv, D, inv_s, 0.0f, false, max_ctx, max_ctx,
          dpos, nullptr, nullptr, do_c, nullptr, nullptr, nullptr, nullptr, 0);
      kern::gpu::launch_flash_attention_batch<false>(
          nullptr, dq, dkp, dvp, total_m, ddesc_p, dtseq, C_bp, max_seq_toks, max_pref,
          n_head, n_kv, D, inv_s, 0.0f, false, max_ctx, max_ctx,
          dpos, nullptr, nullptr, do_p, nullptr, nullptr, nullptr, dbt, bt_stride);
      (void)cudaDeviceSynchronize();

      std::vector<float> hoc(h_q.size()), hop(h_q.size());
      (void)cudaMemcpy(hoc.data(), do_c, hoc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hop.data(), do_p, hop.size() * sizeof(float), cudaMemcpyDeviceToHost);

      float max_cp = 0.0f;
      for (size_t i = 0; i < hoc.size(); ++i) max_cp = std::max(max_cp, std::fabs(hoc[i] - hop[i]));

      float max_ref = 0.0f;
      for (int c = 0; c < C_bp; ++c) {
        const auto& sd = descs_c[static_cast<size_t>(c)];
        for (int j = 0; j < sd.tok_count; ++j) {
          const int row = sd.tok_offset + j;
          const int kv_len = sd.prefix_len + j + 1;
          for (int h = 0; h < n_head; ++h) {
            const int kv_h = h / (n_head / n_kv);
            const float* qv = h_q.data() + static_cast<size_t>(row) * q_dim + h * D;
            std::vector<double> sc(static_cast<size_t>(kv_len));
            double mx = -1e30;
            for (int t = 0; t < kv_len; ++t) {
              const __half* kv = h_kc.data() + static_cast<size_t>(c * max_ctx + t) * kv_dim + kv_h * D;
              double dot = 0.0;
              for (int d = 0; d < D; ++d) dot += static_cast<double>(qv[d]) * __half2float(kv[d]);
              sc[static_cast<size_t>(t)] = dot * inv_s;
              mx = std::max(mx, sc[static_cast<size_t>(t)]);
            }
            double sum = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); sum += s; }
            for (int d = 0; d < D; ++d) {
              double acc = 0.0;
              for (int t = 0; t < kv_len; ++t) {
                const __half* vv = h_vc.data() + static_cast<size_t>(c * max_ctx + t) * kv_dim + kv_h * D;
                acc += (sc[static_cast<size_t>(t)] / sum) * __half2float(vv[d]);
              }
              max_ref = std::max(max_ref, std::fabs(static_cast<float>(acc) - hoc[static_cast<size_t>(row) * q_dim + h * D + d]));
            }
          }
        }
      }
      const bool ok_bpf = (max_cp == 0.0f) && (max_ref < 5e-3f);
      if (!ok_bpf) ++failures;
      std::printf(" [%s] Batched Prefill FlashAttention m16n8k16 (C=%d, M=%d, max_seq=%d, D=128): Contig-vs-Paged=%.1e, vs-CPU=%.2e\n",
                  ok_bpf ? "PASS" : "FAIL", C_bp, total_m, max_seq_toks, max_cp, max_ref);

      (void)cudaFree(dq); (void)cudaFree(do_c); (void)cudaFree(do_p);
      (void)cudaFree(dkc); (void)cudaFree(dvc); (void)cudaFree(dkp); (void)cudaFree(dvp);
      (void)cudaFree(ddesc_c); (void)cudaFree(ddesc_p); (void)cudaFree(dtseq); (void)cudaFree(dpos); (void)cudaFree(dbt);
    }

    // 8b) 4-bit NVFP4-E2M1 + FWHT-32 KV Cache Attention vs FP16 Reference
    {
      constexpr int S_f4 = 64;
      constexpr int n_h = 4, n_kv = 2, D = 128;
      constexpr int q_d = n_h * D, kv_d = n_kv * D;
      constexpr int n_grp = kv_d / 32;
      std::mt19937 f4rng(20260802);
      std::normal_distribution<float> f4nd(0.0f, 0.5f);

      std::vector<float> hq(q_d), hk(static_cast<size_t>(S_f4) * kv_d), hv(static_cast<size_t>(S_f4) * kv_d);
      std::vector<__half> hk16(hk.size()), hv16(hv.size());
      for (float& v : hq) v = f4nd(f4rng);
      for (size_t i = 0; i < hk.size(); ++i) { hk[i] = f4nd(f4rng); hk16[i] = __float2half(hk[i]); }
      for (size_t i = 0; i < hv.size(); ++i) { hv[i] = f4nd(f4rng); hv16[i] = __float2half(hv[i]); }

      float *dq = nullptr, *do_f4 = nullptr;
      __half *dk16 = nullptr, *dv16 = nullptr, *dks = nullptr, *dvs = nullptr;
      uint8_t *dk4 = nullptr, *dv4 = nullptr;
      int32_t *dslots = nullptr, *dpos_all = nullptr;
      (void)cudaMalloc(&dq, q_d * sizeof(float));
      (void)cudaMalloc(&do_f4, q_d * sizeof(float));
      (void)cudaMalloc(&dk16, hk16.size() * sizeof(__half));
      (void)cudaMalloc(&dv16, hv16.size() * sizeof(__half));
      (void)cudaMalloc(&dk4, static_cast<size_t>(S_f4) * (kv_d / 2));
      (void)cudaMalloc(&dv4, static_cast<size_t>(S_f4) * (kv_d / 2));
      (void)cudaMalloc(&dks, static_cast<size_t>(S_f4) * n_grp * sizeof(__half));
      (void)cudaMalloc(&dvs, static_cast<size_t>(S_f4) * n_grp * sizeof(__half));
      (void)cudaMalloc(&dslots, S_f4 * sizeof(int32_t));
      (void)cudaMalloc(&dpos_all, S_f4 * sizeof(int32_t));
      std::vector<int32_t> hsl(S_f4);
      for (int i = 0; i < S_f4; ++i) hsl[static_cast<size_t>(i)] = i;
      (void)cudaMemcpy(dq, hq.data(), q_d * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dk16, hk16.data(), hk16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dv16, hv16.data(), hv16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dslots, hsl.data(), S_f4 * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dpos_all, hsl.data(), S_f4 * sizeof(int32_t), cudaMemcpyHostToDevice);

      // Quantize all S_f4 KV rows to NVFP4-E2M1 + FWHT-32 (0 Q heads in this call), then rotate single Q row in-place!
      kern::gpu::k_quantize_kv_fp4_fwht32_and_rot_q<<<(S_f4 * n_kv + 7) / 8, 256>>>(
          nullptr, dk16, dv16, S_f4, 0, n_kv, D, false, S_f4, dpos_all, dslots, dk4, dv4, dks, dvs);
      kern::gpu::k_quantize_kv_fp4_fwht32_and_rot_q<<<1, 256>>>(
          dq, nullptr, nullptr, 1, n_h, 0, D, false, S_f4, dpos_all + (S_f4 - 1), dslots + (S_f4 - 1),
          dk4, dv4, dks, dvs);
      const float inv_s = 1.0f / std::sqrt(static_cast<float>(D));
      kern::gpu::k_flash_attention_fp4<<<dim3(n_h, 1), 256>>>(
          dq, dk4, dv4, dks, dvs, nullptr, nullptr, 1, S_f4 - 1,
          n_h, n_kv, D, inv_s, 0.0f, false, S_f4, S_f4,
          dpos_all + (S_f4 - 1), dslots + (S_f4 - 1), nullptr, do_f4, nullptr, 0, nullptr);
      (void)cudaDeviceSynchronize();

      std::vector<float> ho_f4(q_d), ho_ref(q_d, 0.0f);
      (void)cudaMemcpy(ho_f4.data(), do_f4, q_d * sizeof(float), cudaMemcpyDeviceToHost);
      for (int h = 0; h < n_h; ++h) {
        const int kv_h = h / (n_h / n_kv);
        std::vector<double> sc(S_f4);
        double mx = -1e30;
        for (int t = 0; t < S_f4; ++t) {
          double dot = 0.0;
          for (int d = 0; d < D; ++d) dot += static_cast<double>(hq[h * D + d]) * hk[static_cast<size_t>(t) * kv_d + kv_h * D + d];
          sc[static_cast<size_t>(t)] = dot * inv_s;
          mx = std::max(mx, sc[static_cast<size_t>(t)]);
        }
        double sum = 0.0;
        for (double& s : sc) { s = std::exp(s - mx); sum += s; }
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int t = 0; t < S_f4; ++t) acc += (sc[static_cast<size_t>(t)] / sum) * hv[static_cast<size_t>(t) * kv_d + kv_h * D + d];
          ho_ref[static_cast<size_t>(h * D + d)] = static_cast<float>(acc);
        }
      }
      const double cos_f4 = cosine_similarity(ho_f4, ho_ref);
      const bool ok_f4 = (cos_f4 > 0.985);
      if (!ok_f4) ++failures;
      std::printf(" [%s] NVFP4-E2M1 + FWHT-32 4-bit KV Attention (S=%d, D=128): cos=%.6f vs FP32\n",
                  ok_f4 ? "PASS" : "FAIL", S_f4, cos_f4);

      (void)cudaFree(dq); (void)cudaFree(do_f4);
      (void)cudaFree(dk16); (void)cudaFree(dv16); (void)cudaFree(dk4); (void)cudaFree(dv4);
      (void)cudaFree(dks); (void)cudaFree(dvs); (void)cudaFree(dslots); (void)cudaFree(dpos_all);
    }

    // 8c) GPU Runtime LoRA (`launch_lora_add`) parity vs CPU reference
    {
      constexpr int M_l = 4, K_l = 128, N_l = 256, R_l = 8;
      std::mt19937 lrng(20260803);
      std::normal_distribution<float> lnd(0.0f, 0.5f);
      std::vector<float> hx(M_l * K_l), hA(R_l * K_l), hB(N_l * R_l), hY0(M_l * N_l);
      for (float& v : hx) v = lnd(lrng);
      for (float& v : hA) v = lnd(lrng);
      for (float& v : hB) v = lnd(lrng);
      for (float& v : hY0) v = lnd(lrng);
      const float lscale = 0.75f;

      std::vector<float> href = hY0;
      for (int m = 0; m < M_l; ++m) {
        float tmp[R_l] = {};
        for (int r = 0; r < R_l; ++r) {
          double acc = 0.0;
          for (int k = 0; k < K_l; ++k) acc += static_cast<double>(hx[m * K_l + k]) * hA[r * K_l + k];
          tmp[r] = static_cast<float>(acc);
        }
        for (int n = 0; n < N_l; ++n) {
          double acc = 0.0;
          for (int r = 0; r < R_l; ++r) acc += static_cast<double>(tmp[r]) * hB[n * R_l + r];
          href[m * N_l + n] += lscale * static_cast<float>(acc);
        }
      }

      float *dx = nullptr, *dA = nullptr, *dB = nullptr, *dtmp = nullptr, *dY = nullptr;
      (void)cudaMalloc(&dx, hx.size() * sizeof(float));
      (void)cudaMalloc(&dA, hA.size() * sizeof(float));
      (void)cudaMalloc(&dB, hB.size() * sizeof(float));
      (void)cudaMalloc(&dtmp, M_l * R_l * sizeof(float));
      (void)cudaMalloc(&dY, hY0.size() * sizeof(float));
      (void)cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dY, hY0.data(), hY0.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_lora_add(nullptr, dx, K_l, dA, dB, dtmp, M_l, R_l, K_l, N_l, lscale, dY, N_l, K_l);
      (void)cudaDeviceSynchronize();
      std::vector<float> hgot(hY0.size());
      (void)cudaMemcpy(hgot.data(), dY, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost);
      float max_lerr = 0.0f;
      for (size_t i = 0; i < href.size(); ++i) max_lerr = std::max(max_lerr, std::fabs(href[i] - hgot[i]));
      const bool ok_lora = (max_lerr < 1e-4f);
      if (!ok_lora) ++failures;
      std::printf(" [%s] GPU Runtime LoRA (M=%d, K=%d, N=%d, r=%d): max_err=%.2e\n",
                  ok_lora ? "PASS" : "FAIL", M_l, K_l, N_l, R_l, max_lerr);
      (void)cudaFree(dx); (void)cudaFree(dA); (void)cudaFree(dB); (void)cudaFree(dtmp); (void)cudaFree(dY);
    }

    // 8d) End-to-End Gemma 4 PLE (`ple_dim=32`) + Multi-GPU Pipeline (`devices={0,0}`) + ContinuousBatchScheduler (Paged Radix KV + Logprobs + Embeddings)
    {
      auto syn = ref::make_synthetic_gemma4_fitq(
          4, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 64, /*use_gpu_encoder=*/false);
      // Enable Gemma 4 Per-Layer Embeddings (PLE) on all 4 layers
      syn.spec.ple_dim = 32;
      const int P = syn.spec.ple_dim;
      const int H = syn.spec.n_embd;
      const int V = syn.spec.n_vocab;
      const int L = syn.spec.n_layer;
      std::mt19937 erng(20260804);
      std::normal_distribution<float> end(0.0f, 0.15f);
      auto fill_rt = [&](ref::RawTensor& rt, int rows, int cols) {
        rt.type = static_cast<uint32_t>(vx::GgmlType::F32);
        rt.nrows = rows;
        rt.ncols = cols;
        rt.owned.resize(static_cast<size_t>(rows) * cols * sizeof(float));
        float* p = reinterpret_cast<float*>(rt.owned.data());
        for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) p[i] = end(erng);
      };
      fill_rt(syn.ple_table, V, L * P);
      fill_rt(syn.ple_model_proj, L * P, H);
      syn.ple_proj_norm.assign(static_cast<size_t>(P), 1.0f);
      for (int l = 0; l < L; ++l) {
        fill_rt(syn.layers[static_cast<size_t>(l)].ple_gate, P, H);
        fill_rt(syn.layers[static_cast<size_t>(l)].ple_proj, H, P);
        syn.layers[static_cast<size_t>(l)].ple_post_norm.assign(static_cast<size_t>(H), 1.0f);
      }

      plan::SplitPlan p1{};
      p1.opts.max_context = 128;
      p1.opts.kv_fp8_or_q8 = false;
      p1.attn_layers_in_vram = L;
      p1.pinned_head_vram_bytes = syn.spec.bytes_head + syn.spec.bytes_norms;
      p1.layers.resize(static_cast<size_t>(L));
      for (int l = 0; l < L; ++l) {
        p1.layers[static_cast<size_t>(l)].layer_idx = l;
        p1.layers[static_cast<size_t>(l)].attn_in_vram = true;
        p1.layers[static_cast<size_t>(l)].total_ffn_blocks128 = 2;
        p1.layers[static_cast<size_t>(l)].vram_ffn_blocks128 = 2;
      }

      // 1) Gemma 4 PLE GPU vs Golden CPU parity
      ref::GoldenCpuReference gold(syn, 128, /*kv_int8=*/false);
      engine::EngineConfig cfg1;
      cfg1.device = device;
      cfg1.max_context = 128;
      cfg1.kv_int8_override = 0;
      cfg1.exact_fp32_fitq = true;
      engine::HybridDenseEngine eng1(syn, p1, cfg1);

      const std::vector<int32_t> ptoks = {2, 5, 9, 14, 21, 3, 17, 29};
      std::vector<float> r_lg(V), g_lg(V);
      for (int32_t t : ptoks) gold.forward_token(t, r_lg.data());
      const int32_t g_top = eng1.prefill(ptoks, g_lg.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(r_lg.begin(), r_lg.end()) - r_lg.begin());
      const double ple_kl = kl_divergence_logits(r_lg.data(), g_lg.data(), V);
      const bool ok_ple = (ple_kl < 1e-4) && (g_top == r_top);
      if (!ok_ple) ++failures;
      std::printf(" [%s] Gemma 4 PLE (ple_dim=%d, %dL) GPU vs Golden CPU: KL=%.2e, greedy=%s\n",
                  ok_ple ? "PASS" : "FAIL", P, L, ple_kl, (g_top == r_top) ? "EXACT" : "DIFF");

      // 2) Virtual 2-Stage Multi-GPU Pipeline (`devices={device, device}`) vs Single-Stage parity
      plan::SplitPlan p2 = p1;
      p2.opts.devices = {device, device};
      p2.layer_device = {device, device, device, device};  // split 0..1 on stage 0, 2..3 on stage 1
      engine::EngineConfig cfg2 = cfg1;
      cfg2.devices = {device, device};
      engine::HybridDenseEngine eng2(syn, p2, cfg2);
      std::vector<float> pipe_lg(V);
      const int32_t pipe_top = eng2.prefill(ptoks, pipe_lg.data());
      float max_pipe_diff = 0.0f;
      for (int i = 0; i < V; ++i) max_pipe_diff = std::max(max_pipe_diff, std::fabs(g_lg[static_cast<size_t>(i)] - pipe_lg[static_cast<size_t>(i)]));
      std::vector<float> emb1(H), emb2(H);
      eng1.extract_embedding(ptoks, emb1.data(), true, true);
      eng2.extract_embedding(ptoks, emb2.data(), true, true);
      const double cos_emb = cosine_similarity(emb1, emb2);
      const bool ok_pipe = (max_pipe_diff < 1e-4f) && (pipe_top == g_top) && (cos_emb > 0.999999);
      if (!ok_pipe) ++failures;
      std::printf(" [%s] Multi-GPU PipelineEngineBackend (2-stage virtual) vs 1-Stage: max_logit_diff=%.2e, emb_cos=%.7f\n",
                  ok_pipe ? "PASS" : "FAIL", max_pipe_diff, cos_emb);

      // 2b) Tier 2 Virtual Heterogeneous Multi-Rank Parity (`devices={device, device}`, 75:25 asymmetric split
      //     via `per_device_budgets` + virtual CC override verification `sm_86` vs `sm_70` + decode_one + eval_batch)
      {
        const auto phys_info = vx::gpu::query_device_exec_info(device);
        vx::gpu::set_virtual_device_override(device, 70, 28);
        const auto virt_v100 = vx::gpu::query_device_exec_info(device);
        const auto virt_route = vx::arch::resolve_rank_route(
            vx::arch::ModelFamily::Dense, 1, device, virt_v100.cc_major, virt_v100.cc_minor, virt_v100.sm_count);
        vx::gpu::clear_virtual_device_override(device);
        const auto restored_info = vx::gpu::query_device_exec_info(device);
        const bool ok_vov = (virt_v100.cc == 70 && virt_v100.sm_count == 28 &&
                             !virt_route.supports_bf16_wire &&
                             restored_info.cc == phys_info.cc && restored_info.sm_count == phys_info.sm_count);

        plan::SplitPlan p_het = p1;
        p_het.opts.devices = {device, device};
        p_het.layer_device = {device, device, device, device};
        plan::DeviceStageBudget b0{}, b1{};
        b0.device = device;
        b0.layer_begin = 0;
        b0.layer_end = 3;  // 75% fast primary stage (3 layers)
        b0.route = vx::arch::resolve_rank_route(vx::arch::ModelFamily::Dense, 0, device,
                                                phys_info.cc_major, phys_info.cc_minor, phys_info.sm_count);
        b1.device = device;
        b1.layer_begin = 3;
        b1.layer_end = 4;  // 25% compact secondary stage (1 layer)
        b1.route = virt_route;
        p_het.per_device_budgets = {b0, b1};
        p_het.route_summary = vx::arch::summarize_cluster_routes({b0.route, b1.route}, /*deterministic_fp32=*/true);

        engine::EngineConfig cfg_het = cfg1;
        cfg_het.devices = {device, device};
        engine::HybridDenseEngine eng_het(syn, p_het, cfg_het);

        std::vector<float> het_lg(V), ref_dec_lg(V), het_dec_lg(V);
        const int32_t het_top = eng_het.prefill(ptoks, het_lg.data());
        // Verify AR decode_one step parity across the asymmetric 3L->1L pinned bounce boundary
        eng1.reset_kv();
        (void)eng1.prefill(ptoks, nullptr);
        const int32_t ref_dec_tok = eng1.decode_one(g_top, ref_dec_lg.data());
        const int32_t het_dec_tok = eng_het.decode_one(het_top, het_dec_lg.data());

        float max_pf_diff = 0.0f, max_dec_diff = 0.0f;
        for (int i = 0; i < V; ++i) {
          max_pf_diff = std::max(max_pf_diff, std::fabs(g_lg[static_cast<size_t>(i)] - het_lg[static_cast<size_t>(i)]));
          max_dec_diff = std::max(max_dec_diff, std::fabs(ref_dec_lg[static_cast<size_t>(i)] - het_dec_lg[static_cast<size_t>(i)]));
        }
        std::vector<float> emb_het(H);
        eng_het.extract_embedding(ptoks, emb_het.data(), true, true);
        const double cos_het_emb = cosine_similarity(emb1, emb_het);
        const bool ok_het = ok_vov && (max_pf_diff < 1e-4f) && (max_dec_diff < 1e-4f) &&
                            (het_top == g_top) && (het_dec_tok == ref_dec_tok) && (cos_het_emb > 0.999999);
        if (!ok_het) ++failures;
        std::printf(" [%s] Tier 2 Virtual Hetero Asymmetric Pipeline (75:25 3L+1L, sm_%d%d+vsm_70): pf_diff=%.2e, dec_diff=%.2e, emb_cos=%.7f\n",
                    ok_het ? "PASS" : "FAIL", phys_info.cc_major, phys_info.cc_minor, max_pf_diff, max_dec_diff, cos_het_emb);
      }

      // 3) ContinuousBatchScheduler (C=4, Paged KV + Radix Prefix Sharing + Logprobs) vs C=1 exact parity
      plan::SplitPlan pbatch = p1;
      pbatch.opts.max_slots = 4;
      pbatch.opts.paged_kv_pool_tokens = 256;
      engine::EngineConfig cfgb = cfg1;
      cfgb.max_slots = 4;
      cfgb.paged_kv_pool_tokens = 256;
      engine::HybridDenseEngine engb(syn, pbatch, cfgb);
      {
        spec::ContinuousBatchScheduler sched(engb, nullptr, nullptr, /*prefill_chunk=*/32);

        // Build 2 prompts sharing a 24-token prefix (triggers >= 16-token zero-copy Radix Prefix hit!)
        std::vector<int32_t> sp_a(28), sp_b(28);
        for (int i = 0; i < 24; ++i) { sp_a[static_cast<size_t>(i)] = 1 + (i % 50); sp_b[static_cast<size_t>(i)] = sp_a[static_cast<size_t>(i)]; }
        for (int i = 24; i < 28; ++i) { sp_a[static_cast<size_t>(i)] = 5 + i; sp_b[static_cast<size_t>(i)] = 20 + i; }

        spec::BatchRequest r_ref_a{}, r_ref_b{};
        r_ref_a.prompt_tokens = sp_a; r_ref_a.max_new_tokens = 8; r_ref_a.cfg.temperature = 0.0f; r_ref_a.want_logprobs = true; r_ref_a.top_logprobs = 5;
        r_ref_b.prompt_tokens = sp_b; r_ref_b.max_new_tokens = 8; r_ref_b.cfg.temperature = 0.0f; r_ref_b.want_logprobs = true; r_ref_b.top_logprobs = 5;
        const auto res_ref_a = sched.run(r_ref_a);
        const auto res_ref_b = sched.run(r_ref_b);

        // Now run 4 concurrent requests simultaneously via atomic `submit_batch` (2x sp_a + 2x sp_b)!
        auto hs = sched.submit_batch({r_ref_a, r_ref_b, r_ref_a, r_ref_b});
        const auto c0 = hs[0]->wait();
        const auto c1 = hs[1]->wait();
        const auto c2 = hs[2]->wait();
        const auto c3 = hs[3]->wait();

        const bool par_ok = (c0.spec.tokens == res_ref_a.spec.tokens) &&
                            (c1.spec.tokens == res_ref_b.spec.tokens) &&
                            (c2.spec.tokens == res_ref_a.spec.tokens) &&
                            (c3.spec.tokens == res_ref_b.spec.tokens) &&
                            (c0.logprobs.size() == c0.spec.tokens.size()) &&
                            (!c0.logprobs.empty() && c0.logprobs[0].top_logprobs.size() == 5 && std::isfinite(c0.logprobs[0].logprob)) &&
                            (c0.spec.reused_prefix_tokens >= 16 && c1.spec.reused_prefix_tokens >= 16);
        if (!par_ok) ++failures;
        std::printf(" [%s] ContinuousBatchScheduler (C=4 Paged+Radix KV + Logprobs): C=1-vs-C=4=%s, reused=%d/%d tok, top_lp=%zu\n",
                    par_ok ? "PASS" : "FAIL",
                    (c0.spec.tokens == res_ref_a.spec.tokens && c1.spec.tokens == res_ref_b.spec.tokens) ? "EXACT" : "DIFF",
                    c0.spec.reused_prefix_tokens, c1.spec.reused_prefix_tokens,
                    c0.logprobs.empty() ? 0 : c0.logprobs[0].top_logprobs.size());
      }

      // 3b) 1-GPU Paged-KV slot_id=1 Isolation + truncate_slot_kv() + COW + release_slot_kv() Check
      {
        for (int s = 0; s < 4; ++s) engb.release_slot_kv(s);

        // Two 36-token prompts sharing a 32-token (2-block) prefix and diverging at tokens [32..35]
        std::vector<int32_t> p_iso0(36), p_iso1(36);
        for (int i = 0; i < 32; ++i) {
          p_iso0[static_cast<size_t>(i)] = 2 + ((i * 5) % (V - 4));
          p_iso1[static_cast<size_t>(i)] = p_iso0[static_cast<size_t>(i)];
        }
        for (int i = 32; i < 36; ++i) {
          p_iso0[static_cast<size_t>(i)] = 3 + ((i * 3) % (V - 6));
          p_iso1[static_cast<size_t>(i)] = 4 + ((i * 7) % (V - 6));
        }
        const int32_t tok_s0_a = 7 % V;
        const int32_t tok_s0_b = 11 % V;
        const int32_t tok_s1_a = 13 % V;
        const int32_t tok_s1_b = 19 % V;

        // Reference logits from single-slot unpaged eng1
        std::vector<float> ref_s0_a(V), ref_s0_b(V), ref_s1_a(V), ref_s1_b(V);
        eng1.reset_kv();
        (void)eng1.prefill(p_iso0, nullptr);
        const int32_t ref_am_s0_a = eng1.decode_one(tok_s0_a, ref_s0_a.data());
        const int32_t ref_am_s0_b = eng1.decode_one(tok_s0_b, ref_s0_b.data());

        eng1.reset_kv();
        (void)eng1.prefill(std::span<const int32_t>(p_iso1.data(), 20), nullptr);
        const int32_t ref_am_s1_a = eng1.decode_one(tok_s1_a, ref_s1_a.data());
        const int32_t ref_am_s1_b = eng1.decode_one(tok_s1_b, ref_s1_b.data());

        // Populate slot 0 (full 36 tokens) and non-zero slot 1 (shares 32-tok prefix -> 2 shared/sealed blocks + tail block)
        const int sh0 = engb.prepare_slot_prefix(0, p_iso0, /*allow_prefix_share=*/false);
        (void)engb.prefill_slot(0, p_iso0, nullptr);
        engb.commit_slot_prefix_tokens(0, p_iso0, true);

        const int sh1 = engb.prepare_slot_prefix(1, p_iso1, /*allow_prefix_share=*/true);
        const auto s1_suffix = std::span<const int32_t>(p_iso1).subspan(static_cast<size_t>(sh1));
        (void)engb.prefill_slot(1, s1_suffix, nullptr);
        engb.commit_slot_prefix_tokens(1, s1_suffix, true);

        const bool pre_trunc_ok = (sh0 == 0) && (sh1 == 32) &&
                                  (engb.slot_seq_len(0) == 36) && (engb.slot_seq_len(1) == 36) &&
                                  (engb.slot_allocated_kv_blocks(0) == 3) && (engb.slot_allocated_kv_blocks(1) == 3);

        // Truncate non-zero slot 1 to pos 20 (mid-block inside shared/sealed block 1; frees tail block 2)
        engb.truncate_slot_kv(1, 20);
        const bool trunc_ok = (engb.slot_seq_len(1) == 20) && (engb.slot_allocated_kv_blocks(1) == 2) &&
                              (engb.slot_seq_len(0) == 36) && (engb.slot_allocated_kv_blocks(0) == 3);

        // Step A: simultaneous decode on slot 0 & truncated slot 1 -> commit_batch_paths COW-clones slot 1's shared block 1!
        const engine::BatchSeqWindow win_a[2] = {{0, {tok_s0_a}, {}}, {1, {tok_s1_a}, {}}};
        int32_t am_a[2] = {-1, -1};
        engb.evaluate_batch(win_a, am_a, /*keep_device_logits=*/true);
        std::vector<float> got_s0_a(V), got_s1_a(V);
        engb.copy_logit_row(0, got_s0_a.data());
        engb.copy_logit_row(1, got_s1_a.data());
        const engine::BatchSlotCommit com_a[2] = {{0, {0}}, {1, {0}}};
        engb.commit_batch_paths(com_a);

        // Step B: second decode verifying committed COW KV on slot 1 AND untouched shared KV on slot 0!
        const engine::BatchSeqWindow win_b[2] = {{0, {tok_s0_b}, {}}, {1, {tok_s1_b}, {}}};
        int32_t am_b[2] = {-1, -1};
        engb.evaluate_batch(win_b, am_b, /*keep_device_logits=*/true);
        std::vector<float> got_s0_b(V), got_s1_b(V);
        engb.copy_logit_row(0, got_s0_b.data());
        engb.copy_logit_row(1, got_s1_b.data());

        // Release slot 1 and verify slot 0 remains completely intact
        engb.release_slot_kv(1);
        const bool rel1_ok = (engb.slot_seq_len(1) == 0) && (engb.slot_allocated_kv_blocks(1) == 0) &&
                             (engb.slot_seq_len(0) == 37) && (engb.slot_allocated_kv_blocks(0) == 3);

        // Re-verify slot 0 after slot 1 release
        const engine::BatchSeqWindow win_s0_only[1] = {{0, {tok_s0_b}, {}}};
        int32_t am_s0_post[1] = {-1};
        engb.evaluate_batch(win_s0_only, am_s0_post, /*keep_device_logits=*/true);
        std::vector<float> got_s0_post(V);
        engb.copy_logit_row(0, got_s0_post.data());

        engb.release_slot_kv(0);
        const bool rel0_ok = (engb.slot_seq_len(0) == 0) && (engb.slot_allocated_kv_blocks(0) == 0) &&
                             (engb.paged_kv_stats().blocks_active == 0);

        float max_iso_diff = 0.0f;
        bool iso_fin = true;
        auto cmp_vec = [&](const std::vector<float>& a, const std::vector<float>& b) {
          for (int i = 0; i < V; ++i) {
            const float d = std::fabs(a[static_cast<size_t>(i)] - b[static_cast<size_t>(i)]);
            if (!std::isfinite(d)) { iso_fin = false; return; }
            max_iso_diff = std::max(max_iso_diff, d);
          }
        };
        cmp_vec(ref_s0_a, got_s0_a);
        cmp_vec(ref_s0_b, got_s0_b);
        cmp_vec(ref_s0_b, got_s0_post);
        cmp_vec(ref_s1_a, got_s1_a);
        cmp_vec(ref_s1_b, got_s1_b);

        const bool ok_slot1_iso = pre_trunc_ok && trunc_ok && rel1_ok && rel0_ok && iso_fin &&
                                  (max_iso_diff < 1e-4f) &&
                                  (am_a[0] == ref_am_s0_a) && (am_a[1] == ref_am_s1_a) &&
                                  (am_b[0] == ref_am_s0_b) && (am_b[1] == ref_am_s1_b) &&
                                  (am_s0_post[0] == ref_am_s0_b);
        if (!ok_slot1_iso) ++failures;
        std::printf(" [%s] Paged-KV slot_id=1 Isolation + truncate_slot_kv() + COW + release_slot_kv(): sh1=%d, max_diff=%.2e\n",
                    ok_slot1_iso ? "PASS" : "FAIL", sh1, max_iso_diff);
      }

      // 4) Regression checks for `supports_batched_prefill` gating (LongRoPE & non-uniform SWA) +
      //    sequential fallback `keep_device_logits` preservation (`kv_fp4` / `!supports_batched_prefill`)!
      {
        // 4a) Sequential fallback (kv_fp4 => supports_batched_prefill() == false) must preserve d_logits[0..n_fin-1]!
        engine::EngineConfig cfg_fb = cfg1;
        cfg_fb.max_slots = 4;
        cfg_fb.paged_kv_pool_tokens = 0;
        cfg_fb.kv_fp4 = true;  // Force FP4 KV -> disables batched prefill -> exercises sequential fallback!
        plan::SplitPlan p_fb = p1;
        p_fb.opts.max_slots = 4;
        engine::HybridDenseEngine eng_fb(syn, p_fb, cfg_fb);
        const bool fb_gate_ok = !eng_fb.supports_batched_prefill();
        const std::vector<int32_t> s0_tok = {2, 5, 9, 14};
        const std::vector<int32_t> s1_tok = {3, 7, 11, 19};
        const std::vector<int32_t> s2_tok = {4, 8, 12, 23};
        std::vector<float> ref_l0(V), ref_l2(V);
        eng_fb.reset_slot_kv(0);
        const int32_t ref_a0 = eng_fb.prefill_slot(0, s0_tok, ref_l0.data(), {}, false);
        eng_fb.reset_slot_kv(2);
        const int32_t ref_a2 = eng_fb.prefill_slot(2, s2_tok, ref_l2.data(), {}, false);

        // Now run 3 slices via prefill_batch sequential fallback: [slot0 compute=true, slot1 compute=false, slot2 compute=true]
        eng_fb.reset_slot_kv(0);
        eng_fb.reset_slot_kv(1);
        eng_fb.reset_slot_kv(2);
        const engine::BatchPrefillSlice fb_slices[3] = {
            {0, s0_tok, true}, {1, s1_tok, false}, {2, s2_tok, true}};
        int32_t fb_am[3] = {-1, -1, -1};
        const int n_fin = eng_fb.prefill_batch(fb_slices, fb_am, /*keep_device_logits=*/true);
        std::vector<float> got_l0(V, 0.0f), got_l2(V, 0.0f);
        eng_fb.copy_logit_row(0, got_l0.data());
        eng_fb.copy_logit_row(1, got_l2.data());
        float fb_diff = 0.0f;
        bool fb_finite = true;
        for (int i = 0; i < V; ++i) {
          const float d0 = std::fabs(ref_l0[static_cast<size_t>(i)] - got_l0[static_cast<size_t>(i)]);
          const float d2 = std::fabs(ref_l2[static_cast<size_t>(i)] - got_l2[static_cast<size_t>(i)]);
          if (!std::isfinite(d0) || !std::isfinite(d2)) { fb_finite = false; break; }
          fb_diff = std::max({fb_diff, d0, d2});
        }

        // 4b) Non-uniform SWA windows (non-paged, 16/64): unified SWA ring/stride must support both
        //     sequential prefill + evaluate_batch AND batched prefill + evaluate_batch with exact slot-1 decode logits!
        auto syn_swa = syn;
        syn_swa.spec.layers[0].is_sliding = true; syn_swa.spec.layers[0].sliding_window = 16;
        syn_swa.spec.layers[1].is_sliding = true; syn_swa.spec.layers[1].sliding_window = 64;
        engine::EngineConfig cfg_swa = cfg1;
        cfg_swa.max_slots = 4;
        cfg_swa.paged_kv_pool_tokens = 0;
        engine::HybridDenseEngine eng_swa(syn_swa, p_fb, cfg_swa);
        const bool swa_gate_ok = eng_swa.supports_batched_prefill();
        const std::vector<int32_t> swa_p0 = {1, 2, 3, 4};
        const std::vector<int32_t> swa_p1 = {5, 6, 7, 8};
        const int32_t swa_next = 9;
        // Single-slot reference for slot 0 running swa_p1 + decode_one(swa_next):
        std::vector<float> ref_swa_dec(V, 0.0f);
        eng_swa.reset_slot_kv(0);
        (void)eng_swa.prefill_slot(0, swa_p1, nullptr, {}, false);
        const int32_t ref_swa_am = eng_swa.decode_one(swa_next, ref_swa_dec.data(), false);
        // Case 1: sequential prefill_slot on slots 0 & 1 -> evaluate_batch decode on slot 1:
        eng_swa.reset_slot_kv(0);
        eng_swa.reset_slot_kv(1);
        (void)eng_swa.prefill_slot(0, swa_p0, nullptr, {}, false);
        (void)eng_swa.prefill_slot(1, swa_p1, nullptr, {}, false);
        const engine::BatchSeqWindow swa_win[1] = {{1, {swa_next}, {}}};
        int32_t swa_seq_am[1] = {-1};
        eng_swa.evaluate_batch(swa_win, swa_seq_am, /*keep_device_logits=*/true);
        std::vector<float> got_swa_seq(V, 0.0f);
        eng_swa.copy_logit_row(0, got_swa_seq.data());
        // Case 2: batched prefill_batch on slots 0 & 1 -> evaluate_batch decode on slot 1:
        eng_swa.reset_slot_kv(0);
        eng_swa.reset_slot_kv(1);
        const engine::BatchPrefillSlice swa_slices[2] = {{0, swa_p0, true}, {1, swa_p1, true}};
        int32_t swa_bp_am[2] = {-1, -1};
        (void)eng_swa.prefill_batch(swa_slices, swa_bp_am, /*keep_device_logits=*/false);
        int32_t swa_bat_am[1] = {-1};
        eng_swa.evaluate_batch(swa_win, swa_bat_am, /*keep_device_logits=*/true);
        std::vector<float> got_swa_bat(V, 0.0f);
        eng_swa.copy_logit_row(0, got_swa_bat.data());
        float swa_dec_diff = 0.0f;
        bool swa_finite = true;
        for (int i = 0; i < V; ++i) {
          const float d_seq = std::fabs(ref_swa_dec[static_cast<size_t>(i)] - got_swa_seq[static_cast<size_t>(i)]);
          const float d_bat = std::fabs(ref_swa_dec[static_cast<size_t>(i)] - got_swa_bat[static_cast<size_t>(i)]);
          if (!std::isfinite(d_seq) || !std::isfinite(d_bat)) { swa_finite = false; break; }
          swa_dec_diff = std::max({swa_dec_diff, d_seq, d_bat});
        }
        const bool swa_parity_ok = swa_gate_ok && swa_finite && (swa_dec_diff < 1e-5f) &&
                                   (swa_seq_am[0] == ref_swa_am) && (swa_bat_am[0] == ref_swa_am);

        // 4c) LongRoPE model must disable batched prefill
        auto syn_lr = syn;
        for (int l = 0; l < L; ++l) {
          auto& ls = syn_lr.spec.layers[static_cast<size_t>(l)];
          ls.rope_scaling_kind = model::RopeScalingKind::LongRoPE;
          ls.rope_llama3_orig_ctx = 64;
          ls.rope_short_factor.assign(static_cast<size_t>(ls.rope_dim / 2), 1.0f);
          ls.rope_long_factor.assign(static_cast<size_t>(ls.rope_dim / 2), 2.0f);
        }
        engine::HybridDenseEngine eng_lr(syn_lr, p_fb, cfg_swa);
        const bool lr_gate_ok = !eng_lr.supports_batched_prefill();

        const bool ok_bp_reg = fb_gate_ok && swa_parity_ok && lr_gate_ok &&
                               (n_fin == 2) && (fb_am[0] == ref_a0) && (fb_am[1] == 0) && (fb_am[2] == ref_a2) &&
                               fb_finite && (fb_diff < 1e-5f);
        if (!ok_bp_reg) ++failures;
        std::printf(" [%s] Batched Prefill Gates (LongRoPE=%d, NonUnifSWA=%d swa_diff=%.2e) & Fallback Device Logits: diff=%.2e\n",
                    ok_bp_reg ? "PASS" : "FAIL", lr_gate_ok ? 1 : 0, swa_parity_ok ? 1 : 0, swa_dec_diff, fb_diff);
      }
    }
  }

  // ---- Suite Ada-Dual-8: Zero-SMEM AdaPair-S8 Direct-IMMA (sm_80+) & Adaptive FP8 E4M3 NVFP4 Bridge (sm_89+) ----
  if (prop.major >= 8) {
    const auto ada_tel = vx::arch::ada::query_ada_telemetry(device, nullptr);
    const auto& ada_env = vx::arch::ada::cached_ada_env_config();
    const auto acc_mode = vx::arch::ada::resolve_fp8_accum_mode(ada_tel, ada_env);
    std::printf(" [INFO] Ada Telemetry (dev %d, sm_%d%d): %d SMs, L2=%.1f MiB (maxPersist=%.1f MiB), "
                "FP8_compiled=%d, f32/f16_ratio=%.2f -> %s\n",
                device, ada_tel.cc_major, ada_tel.cc_minor, ada_tel.sm_count,
                ada_tel.l2_bytes / 1048576.0, ada_tel.max_persisting_l2_bytes / 1048576.0,
                ada_tel.compiled_has_fp8 ? 1 : 0, ada_tel.fp8_f32_vs_f16_ratio,
                (acc_mode == vx::arch::ada::Fp8AccumMode::F16Block128) ? "F16Block128(2x GeForce)" : "F32Direct");

    // 0) Negative self-test: verify zero-filled and NaN outputs are strictly rejected against nonzero ref!
    {
      const std::vector<float> ref_nz = {1.0f, -2.0f, 3.0f, -4.0f};
      const std::vector<float> got_zero(4, 0.0f);
      const std::vector<float> got_nan = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, -4.0f};
      const bool rej_zero = !vec_match_ok(eval_vec_match(ref_nz, got_zero), 0.99, 0.1) &&
                            !vec_match_ok(eval_vec_match(got_zero, got_zero), 0.99, 0.1) &&
                            (cosine_similarity(ref_nz, got_zero) == 0.0) &&
                            (cosine_similarity(got_zero, got_zero) == 0.0);
      const bool rej_nan = !vec_match_ok(eval_vec_match(ref_nz, got_nan), 0.99, 0.1) &&
                           (cosine_similarity(ref_nz, got_nan) == 0.0);
      if (!rej_zero || !rej_nan) {
        ++failures;
        std::printf(" [FAIL] Ada kcheck metric negative self-test failed (rej_zero=%d rej_nan=%d)\n",
                    rej_zero ? 1 : 0, rej_nan ? 1 : 0);
      }
    }

    auto ada_ck = [&](cudaError_t err, const char* what) -> bool {
      if (err != cudaSuccess) {
        std::printf(" [FAIL] Ada kcheck CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        ++failures;
        return false;
      }
      return true;
    };

    // 1) AdaPair-S8 Direct-IMMA verification across all 6 VTQ tiers (M=1 dp4a, M=4 vs M=16 diff==0.0f, M=64 prefill)
    const int aN = 128, aK = 512, aM = 64;
    std::vector<float> aw_f32(static_cast<size_t>(aN) * aK);
    std::vector<float> ax_f32(static_cast<size_t>(aM) * aK);
    for (float& v : aw_f32) v = nd(rng);
    for (float& v : ax_f32) v = nd(rng) * 6.0f;

    float *d_ax = nullptr, *d_ay1 = nullptr, *d_ay4 = nullptr, *d_ay16 = nullptr, *d_ay64 = nullptr, *d_ayex = nullptr;
    float *d_axrot = nullptr;
    vx::arch::ada::AdapairAct128* d_axq = nullptr;
    bool ada_setup_ok = true;
    ada_setup_ok &= ada_ck(cudaMalloc(&d_ax, ax_f32.size() * sizeof(float)), "malloc d_ax");
    ada_setup_ok &= ada_ck(cudaMalloc(&d_axrot, ax_f32.size() * sizeof(float)), "malloc d_axrot");
    ada_setup_ok &= ada_ck(cudaMalloc(&d_axq, static_cast<size_t>(aM) * (aK / 128) * sizeof(vx::arch::ada::AdapairAct128)), "malloc d_axq");
    ada_setup_ok &= ada_ck(cudaMalloc(&d_ay1, static_cast<size_t>(aN) * sizeof(float)), "malloc d_ay1");
    ada_setup_ok &= ada_ck(cudaMalloc(&d_ay4, static_cast<size_t>(4) * aN * sizeof(float)), "malloc d_ay4");
    ada_setup_ok &= ada_ck(cudaMalloc(&d_ay16, static_cast<size_t>(16) * aN * sizeof(float)), "malloc d_ay16");
    ada_setup_ok &= ada_ck(cudaMalloc(&d_ay64, static_cast<size_t>(aM) * aN * sizeof(float)), "malloc d_ay64");
    ada_setup_ok &= ada_ck(cudaMalloc(&d_ayex, static_cast<size_t>(aM) * aN * sizeof(float)), "malloc d_ayex");
    if (ada_setup_ok) {
      ada_setup_ok &= ada_ck(cudaMemcpy(d_ax, ax_f32.data(), ax_f32.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy d_ax");
    }
    if (ada_setup_ok) {
      const int nb = aK / 128;
      const int gq = std::min(1024, (aM * nb + 7) / 8);
      vx::arch::ada::k_quant_act_adapair_s8_sm89<float><<<gq, 256>>>(d_ax, aK, aM, aK, d_axq);
      ada_setup_ok &= ada_ck(cudaGetLastError(), "k_quant_act_adapair_s8_sm89");
      // Also compute canonical rotated FP32 activations for exact reference check
      kern::gpu::launch_quantize_fitq_act(nullptr, d_ax, aK, aM, aK, nullptr, d_axrot, nullptr, nullptr, /*vtq_r64=*/true);
      ada_setup_ok &= ada_ck(cudaGetLastError(), "launch_quantize_fitq_act");
    }

    const uint32_t vtq_types[6] = {64, 65, 66, 67, 68, 69};
    for (int ti = 0; ti < 6 && ada_setup_ok; ++ti) {
      const uint32_t tp = vtq_types[ti];
      const size_t rb = vx::quant::row_bytes(tp, aK);
      std::vector<uint8_t> w_can(static_cast<size_t>(aN) * rb);
      double sqnr = 0.0;
      const bool enc_ok = (vtq128_encode_f32(device, static_cast<int>(tp), aw_f32.data(), (aN * aK) / 128, w_can.data(), &sqnr) == 0);
      std::vector<uint8_t> w_ada(w_can.size());
      const std::pair<const uint8_t*, int> seg{w_can.data(), aN};
      vx::arch::ada::pack_vtq_concat_adapair(tp, std::span<const std::pair<const uint8_t*, int>>(&seg, 1), rb, w_ada.data(), aK / 128);

      uint8_t* d_wada = nullptr;
      bool tier_cu_ok = enc_ok;
      if (!enc_ok) {
        std::printf(" [FAIL] vtq128_encode_f32 failed for type=%u\n", tp);
        ++failures;
      } else {
        tier_cu_ok &= ada_ck(cudaMalloc(&d_wada, w_ada.size()), "malloc d_wada");
        if (tier_cu_ok) tier_cu_ok &= ada_ck(cudaMemcpy(d_wada, w_ada.data(), w_ada.size(), cudaMemcpyHostToDevice), "memcpy d_wada");
      }

      if (tier_cu_ok) {
        auto run_vtq_tier = [&]<int VT>() {
          vx::arch::ada::k_adapair_exact_fp32_gemv<VT, kern::gpu::OutSeg4><<<(aN + 7) / 8, 256>>>(
              d_wada, aN, aK, d_axrot, aM, kern::gpu::OutSeg4::single(d_ayex, aN, aN), false);
          vx::arch::ada::launch_adapair_s8_linear_sm89<VT, kern::gpu::OutSeg4>(
              nullptr, d_wada, aN, aK, d_axq, 1, kern::gpu::OutSeg4::single(d_ay1, aN, aN), false);
          vx::arch::ada::launch_adapair_s8_linear_sm89<VT, kern::gpu::OutSeg4>(
              nullptr, d_wada, aN, aK, d_axq, 4, kern::gpu::OutSeg4::single(d_ay4, aN, aN), false);
          vx::arch::ada::launch_adapair_s8_linear_sm89<VT, kern::gpu::OutSeg4>(
              nullptr, d_wada, aN, aK, d_axq, 16, kern::gpu::OutSeg4::single(d_ay16, aN, aN), false);
          vx::arch::ada::launch_adapair_s8_linear_sm89<VT, kern::gpu::OutSeg4>(
              nullptr, d_wada, aN, aK, d_axq, aM, kern::gpu::OutSeg4::single(d_ay64, aN, aN), false);
        };
        switch (tp) {
          case 64: run_vtq_tier.template operator()<64>(); break;
          case 65: run_vtq_tier.template operator()<65>(); break;
          case 66: run_vtq_tier.template operator()<66>(); break;
          case 67: run_vtq_tier.template operator()<67>(); break;
          case 68: run_vtq_tier.template operator()<68>(); break;
          case 69: run_vtq_tier.template operator()<69>(); break;
          default: break;
        }
        tier_cu_ok &= ada_ck(cudaGetLastError(), "AdaPair launch");
        tier_cu_ok &= ada_ck(cudaDeviceSynchronize(), "AdaPair sync");
      }
      std::vector<float> hy_ex(static_cast<size_t>(aM) * aN, 0.0f), hy_1(aN, 0.0f),
          hy_4(static_cast<size_t>(4) * aN, 0.0f), hy_16(static_cast<size_t>(16) * aN, 0.0f),
          hy_64(static_cast<size_t>(aM) * aN, 0.0f);
      if (tier_cu_ok) {
        tier_cu_ok &= ada_ck(cudaMemcpy(hy_ex.data(), d_ayex, hy_ex.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ayex");
        tier_cu_ok &= ada_ck(cudaMemcpy(hy_1.data(), d_ay1, hy_1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ay1");
        tier_cu_ok &= ada_ck(cudaMemcpy(hy_4.data(), d_ay4, hy_4.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ay4");
        tier_cu_ok &= ada_ck(cudaMemcpy(hy_16.data(), d_ay16, hy_16.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ay16");
        tier_cu_ok &= ada_ck(cudaMemcpy(hy_64.data(), d_ay64, hy_64.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ay64");
      }

      // Compute golden CPU reference on decoded canonical rows
      std::vector<float> y_cpu(static_cast<size_t>(aM) * aN, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(aK));
      for (int r = 0; r < aN; ++r) {
        vx::quant::dequant_row(tp, w_can.data() + static_cast<size_t>(r) * rb, aK, row_deq.data());
        for (int m = 0; m < aM; ++m) {
          double acc = 0.0;
          for (int k = 0; k < aK; ++k) acc += static_cast<double>(row_deq[k]) * ax_f32[static_cast<size_t>(m) * aK + k];
          y_cpu[static_cast<size_t>(m) * aN + r] = static_cast<float>(acc);
        }
      }
      bool invar_finite = true;
      float max_invar_4_16 = 0.0f, max_1_vs_16 = 0.0f;
      for (size_t i = 0; i < hy_4.size(); ++i) {
        const float d = std::fabs(hy_4[i] - hy_16[i]);
        if (!std::isfinite(d)) { invar_finite = false; break; }
        max_invar_4_16 = std::max(max_invar_4_16, d);
      }
      for (size_t i = 0; i < hy_1.size() && invar_finite; ++i) {
        const float d = std::fabs(hy_1[i] - hy_16[i]);
        if (!std::isfinite(d)) { invar_finite = false; break; }
        max_1_vs_16 = std::max(max_1_vs_16, d);
      }
      const std::vector<float> y_cpu_1(y_cpu.begin(), y_cpu.begin() + static_cast<ptrdiff_t>(aN));
      const std::vector<float> y_cpu_4(y_cpu.begin(), y_cpu.begin() + static_cast<ptrdiff_t>(4 * aN));
      const std::vector<float> y_cpu_16(y_cpu.begin(), y_cpu.begin() + static_cast<ptrdiff_t>(16 * aN));
      const auto st_ex = eval_vec_match(y_cpu, hy_ex);
      const auto st_1 = eval_vec_match(y_cpu_1, hy_1);
      const auto st_4 = eval_vec_match(y_cpu_4, hy_4);
      const auto st_16 = eval_vec_match(y_cpu_16, hy_16);
      const auto st_64 = eval_vec_match(y_cpu, hy_64);
      const bool ok_ada = tier_cu_ok &&
                          vec_match_ok(st_ex, 0.999999, 1e-3) &&
                          vec_match_ok(st_1, 0.9998, 2.5e-2) &&
                          vec_match_ok(st_4, 0.9998, 2.5e-2) &&
                          vec_match_ok(st_16, 0.9998, 2.5e-2) &&
                          vec_match_ok(st_64, 0.9998, 2.5e-2) &&
                          invar_finite && (max_invar_4_16 == 0.0f) && (max_1_vs_16 < 1e-4f);
      if (!ok_ada && tier_cu_ok) ++failures;
      std::printf(" [%s] AdaPair-S8 Zero-SMEM IMMA (VTQ type=%u): cos_exact=%.7f, cos(M1/4/16/64)=%.6f/%.6f/%.6f/%.6f, M4-vs-M16=%.1e, M1-vs-M16=%.2e\n",
                  ok_ada ? "PASS" : "FAIL", tp, st_ex.cos, st_1.cos, st_4.cos, st_16.cos, st_64.cos, max_invar_4_16, max_1_vs_16);
      if (d_wada) (void)cudaFree(d_wada);
    }

    // 1b) Concurrent 2-stream nonblocking Split-K isolation regression test (P1-01):
    //     Scales N with GPU SM count so `plan_adaptive_split_k` is guaranteed to choose S >= 2 on
    //     both low-SM and high-SM (28..256+ SM) GPUs, verifying zero cross-stream scratch/counter interference!
    if (ada_setup_ok) {
      const int target_tiles = std::max(2, (ada_tel.sm_count + 1) / 2);
      const int sN = std::clamp(target_tiles * 64, 128, 8192);
      const int sK = 4096;
      const uint32_t stp = vx::quant::vtq::kVTQ_T4;
      const size_t srb = vx::quant::row_bytes(stp, sK);
      std::vector<float> sw0(static_cast<size_t>(sN) * sK), sw1(static_cast<size_t>(sN) * sK);
      std::vector<float> sx0(static_cast<size_t>(sK)), sx1(static_cast<size_t>(sK));
      for (size_t i = 0; i < sw0.size(); ++i) {
        sw0[i] = std::sin(0.013f * static_cast<float>(i + 1)) * 0.5f;
        sw1[i] = std::cos(0.017f * static_cast<float>(i + 5)) * 0.5f;
      }
      for (int k = 0; k < sK; ++k) {
        sx0[static_cast<size_t>(k)] = std::cos(0.023f * static_cast<float>(k + 2)) * 2.5f;
        sx1[static_cast<size_t>(k)] = -std::sin(0.029f * static_cast<float>(k + 7)) * 3.0f;
      }
      std::vector<uint8_t> wc0(static_cast<size_t>(sN) * srb), wc1(static_cast<size_t>(sN) * srb);
      double sq0 = 0.0, sq1 = 0.0;
      bool sk_ok = (vtq128_encode_f32(device, static_cast<int>(stp), sw0.data(), (sN * sK) / 128, wc0.data(), &sq0) == 0) &&
                   (vtq128_encode_f32(device, static_cast<int>(stp), sw1.data(), (sN * sK) / 128, wc1.data(), &sq1) == 0);
      if (!sk_ok) {
        std::printf(" [FAIL] Concurrent Split-K test: vtq128_encode_f32 failed\n");
        ++failures;
      } else {
        std::vector<uint8_t> wa0(wc0.size()), wa1(wc1.size());
        const std::pair<const uint8_t*, int> seg0{wc0.data(), sN}, seg1{wc1.data(), sN};
        vx::arch::ada::pack_vtq_concat_adapair(stp, std::span<const std::pair<const uint8_t*, int>>(&seg0, 1), srb, wa0.data(), sK / 128);
        vx::arch::ada::pack_vtq_concat_adapair(stp, std::span<const std::pair<const uint8_t*, int>>(&seg1, 1), srb, wa1.data(), sK / 128);

        cudaStream_t s0 = nullptr, s1 = nullptr;
        uint8_t *dw0 = nullptr, *dw1 = nullptr;
        float *dx0 = nullptr, *dx1 = nullptr, *dy0 = nullptr, *dy1 = nullptr;
        vx::arch::ada::AdapairAct128 *dq0 = nullptr, *dq1 = nullptr;
        sk_ok &= ada_ck(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "create s0");
        sk_ok &= ada_ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "create s1");
        sk_ok &= ada_ck(cudaMalloc(&dw0, wa0.size()), "malloc dw0");
        sk_ok &= ada_ck(cudaMalloc(&dw1, wa1.size()), "malloc dw1");
        sk_ok &= ada_ck(cudaMalloc(&dx0, sx0.size() * sizeof(float)), "malloc dx0");
        sk_ok &= ada_ck(cudaMalloc(&dx1, sx1.size() * sizeof(float)), "malloc dx1");
        sk_ok &= ada_ck(cudaMalloc(&dq0, static_cast<size_t>(sK / 128) * sizeof(vx::arch::ada::AdapairAct128)), "malloc dq0");
        sk_ok &= ada_ck(cudaMalloc(&dq1, static_cast<size_t>(sK / 128) * sizeof(vx::arch::ada::AdapairAct128)), "malloc dq1");
        sk_ok &= ada_ck(cudaMalloc(&dy0, static_cast<size_t>(sN) * sizeof(float)), "malloc dy0");
        sk_ok &= ada_ck(cudaMalloc(&dy1, static_cast<size_t>(sN) * sizeof(float)), "malloc dy1");
        if (sk_ok) {
          sk_ok &= ada_ck(cudaMemcpyAsync(dw0, wa0.data(), wa0.size(), cudaMemcpyHostToDevice, s0), "h2d dw0");
          sk_ok &= ada_ck(cudaMemcpyAsync(dw1, wa1.data(), wa1.size(), cudaMemcpyHostToDevice, s1), "h2d dw1");
          sk_ok &= ada_ck(cudaMemcpyAsync(dx0, sx0.data(), sx0.size() * sizeof(float), cudaMemcpyHostToDevice, s0), "h2d dx0");
          sk_ok &= ada_ck(cudaMemcpyAsync(dx1, sx1.data(), sx1.size() * sizeof(float), cudaMemcpyHostToDevice, s1), "h2d dx1");
          vx::arch::ada::k_quant_act_adapair_s8_sm89<float><<<(sK / 128 + 7) / 8, 256, 0, s0>>>(dx0, sK, 1, sK, dq0);
          vx::arch::ada::k_quant_act_adapair_s8_sm89<float><<<(sK / 128 + 7) / 8, 256, 0, s1>>>(dx1, sK, 1, sK, dq1);
          const auto sc0 = kern::gpu::get_volta_splitk_scratch(s0);
          const auto sc1 = kern::gpu::get_volta_splitk_scratch(s1);
          const bool distinct_ws = (sc0.d_ws != nullptr) && (sc1.d_ws != nullptr) &&
                                   (sc0.d_ws != sc1.d_ws) && (sc0.d_cnt != sc1.d_cnt);
          const int sn_tiles = (sN + 63) / 64;
          const int ws_cap0 = (sc0.d_ws && sc0.d_cnt && sN <= sc0.max_rows && sn_tiles <= sc0.max_tiles) ? sc0.max_splits : 1;
          const int ws_cap1 = (sc1.d_ws && sc1.d_cnt && sN <= sc1.max_rows && sn_tiles <= sc1.max_tiles) ? sc1.max_splits : 1;
          const int plan_s0 = vx::arch::ada::plan_adaptive_split_k(sN, sK, 1, 64, 1, 128, ada_tel, ws_cap0, 4);
          const int plan_s1 = vx::arch::ada::plan_adaptive_split_k(sN, sK, 1, 64, 1, 128, ada_tel, ws_cap1, 4);
          const bool splitk_active = (plan_s0 >= 2) && (plan_s1 >= 2);
          for (int rep = 0; rep < 8; ++rep) {
            vx::arch::ada::launch_adapair_s8_linear_sm89<vx::quant::vtq::kVTQ_T4, kern::gpu::OutSeg4>(
                s0, dw0, sN, sK, dq0, 1, kern::gpu::OutSeg4::single(dy0, sN, sN), false,
                sc0.d_ws, sc0.d_cnt, sc0.max_splits, sc0.max_rows, sc0.ws_elems, nullptr, 0, sc0.max_tiles);
            vx::arch::ada::launch_adapair_s8_linear_sm89<vx::quant::vtq::kVTQ_T4, kern::gpu::OutSeg4>(
                s1, dw1, sN, sK, dq1, 1, kern::gpu::OutSeg4::single(dy1, sN, sN), false,
                sc1.d_ws, sc1.d_cnt, sc1.max_splits, sc1.max_rows, sc1.ws_elems, nullptr, 0, sc1.max_tiles);
          }
          sk_ok &= ada_ck(cudaGetLastError(), "concurrent splitk launch");
          sk_ok &= ada_ck(cudaStreamSynchronize(s0), "sync s0");
          sk_ok &= ada_ck(cudaStreamSynchronize(s1), "sync s1");
          std::vector<float> hy0(static_cast<size_t>(sN), 0.0f), hy1(static_cast<size_t>(sN), 0.0f);
          if (sk_ok) {
            sk_ok &= ada_ck(cudaMemcpy(hy0.data(), dy0, hy0.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dy0");
            sk_ok &= ada_ck(cudaMemcpy(hy1.data(), dy1, hy1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dy1");
          }
          std::vector<float> ref0(static_cast<size_t>(sN), 0.0f), ref1(static_cast<size_t>(sN), 0.0f);
          std::vector<float> rdeq(static_cast<size_t>(sK));
          for (int r = 0; r < sN; ++r) {
            vx::quant::dequant_row(stp, wc0.data() + static_cast<size_t>(r) * srb, sK, rdeq.data());
            double a0 = 0.0;
            for (int k = 0; k < sK; ++k) a0 += static_cast<double>(rdeq[static_cast<size_t>(k)]) * sx0[static_cast<size_t>(k)];
            ref0[static_cast<size_t>(r)] = static_cast<float>(a0);
            vx::quant::dequant_row(stp, wc1.data() + static_cast<size_t>(r) * srb, sK, rdeq.data());
            double a1 = 0.0;
            for (int k = 0; k < sK; ++k) a1 += static_cast<double>(rdeq[static_cast<size_t>(k)]) * sx1[static_cast<size_t>(k)];
            ref1[static_cast<size_t>(r)] = static_cast<float>(a1);
          }
          const auto m0 = eval_vec_match(ref0, hy0);
          const auto m1 = eval_vec_match(ref1, hy1);
          const bool ok_sk = sk_ok && distinct_ws && splitk_active &&
                             vec_match_ok(m0, 0.9998, 2.5e-2) && vec_match_ok(m1, 0.9998, 2.5e-2);
          if (!ok_sk && sk_ok) ++failures;
          std::printf(" [%s] Concurrent 2-Stream NonBlocking AdaPair Split-K (N=%d, K=%d, S=%d/%d): distinct_ws=%d, cos0=%.6f, cos1=%.6f\n",
                      ok_sk ? "PASS" : "FAIL", sN, sK, plan_s0, plan_s1, distinct_ws ? 1 : 0, m0.cos, m1.cos);
        }
        if (s0) { kern::gpu::release_volta_splitk_scratch(device, s0); (void)cudaStreamDestroy(s0); }
        if (s1) { kern::gpu::release_volta_splitk_scratch(device, s1); (void)cudaStreamDestroy(s1); }
        if (dw0) (void)cudaFree(dw0); if (dw1) (void)cudaFree(dw1);
        if (dx0) (void)cudaFree(dx0); if (dx1) (void)cudaFree(dx1);
        if (dq0) (void)cudaFree(dq0); if (dq1) (void)cudaFree(dq1);
        if (dy0) (void)cudaFree(dy0); if (dy1) (void)cudaFree(dy1);
      }
    }

    // 2) On sm_89+ with compiled FP8 (and enabled policy): verify NVFP4 -> E4M3/128 Full-Rate FP8 GEMM
    if (ada_setup_ok && ada_tel.cc() >= 89 && ada_tel.compiled_has_fp8) {
      const bool nvfp4_fp8_elig = vx::arch::ada::ada_feature_enabled(
          ada_env.enable_ada_pack, ada_env.enable_nvfp4_fp8, true);
      if (!nvfp4_fp8_elig) {
        std::printf(" [SKIP] Ada NVFP4->E4M3/128 Full-Rate FP8 GEMM (disabled via VX_ADA_ENABLE / VX_ADA_NVFP4_FP8)\n");
      } else {
        const size_t nv_rb = static_cast<size_t>(aK / 64) * 36u;
        std::vector<uint8_t> w_nv(static_cast<size_t>(aN) * nv_rb, 0u);
        for (int r = 0; r < aN; ++r) {
          for (int b64 = 0; b64 < aK / 64; ++b64) {
            uint8_t* blk = w_nv.data() + static_cast<size_t>(r) * nv_rb + static_cast<size_t>(b64) * 36u;
            for (int s = 0; s < 4; ++s) blk[s] = static_cast<uint8_t>(0x30u + ((r + b64 + s) & 0x1Fu));
            for (int i = 0; i < 32; ++i) blk[4 + i] = static_cast<uint8_t>(((r * 7 + b64 * 3 + i) & 0xFFu));
          }
        }
        std::vector<uint8_t> w_sp(w_nv.size());
        const std::pair<const uint8_t*, int> nv_seg{w_nv.data(), aN};
        kern::nvfp4_gpu::pack_nvfp4_concat_sp(std::span<const std::pair<const uint8_t*, int>>(&nv_seg, 1), nv_rb, w_sp.data(), aK / 64);

        uint8_t* d_wnv = nullptr;
        void* d_sc = nullptr;
        const size_t sc_bytes = 4ull * 1024 * 1024;
        bool cu_ok = true;
        cu_ok &= ada_ck(cudaMalloc(&d_wnv, w_sp.size()), "malloc d_wnv");
        cu_ok &= ada_ck(cudaMalloc(&d_sc, sc_bytes), "malloc d_sc");
        if (cu_ok) cu_ok &= ada_ck(cudaMemcpy(d_wnv, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice), "memcpy d_wnv");

        bool launched_fp8 = false;
        if (cu_ok) {
          kern::nvfp4_gpu::k_nvfp4_exact_fp32_gemv<kern::gpu::OutSeg4><<<(aN + 7) / 8, 256>>>(
              d_wnv, aN, aK, d_ax, aK, aM, kern::gpu::OutSeg4::single(d_ayex, aN, aN), false, true);
          cu_ok &= ada_ck(cudaGetLastError(), "k_nvfp4_exact_fp32_gemv");
          launched_fp8 = vx::arch::ada::launch_ada_nvfp4_fp8_gemm(
              nullptr, d_wnv, aN, aK, nullptr, d_ax, aK, aM,
              kern::gpu::OutSeg4::single(d_ay64, aN, aN), false, d_sc, sc_bytes, true);
          cu_ok &= ada_ck(cudaGetLastError(), "launch_ada_nvfp4_fp8_gemm");
          cu_ok &= ada_ck(cudaDeviceSynchronize(), "NVFP4 FP8 sync");
        }
        std::vector<float> h_ex(static_cast<size_t>(aM) * aN, 0.0f), h_f8(static_cast<size_t>(aM) * aN, 0.0f);
        if (cu_ok) {
          cu_ok &= ada_ck(cudaMemcpy(h_ex.data(), d_ayex, h_ex.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h nv_ex");
          cu_ok &= ada_ck(cudaMemcpy(h_f8.data(), d_ay64, h_f8.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h nv_f8");
        }
        const auto st_nv = eval_vec_match(h_ex, h_f8);
        const bool ok_nv_f8 = cu_ok && launched_fp8 && vec_match_ok(st_nv, 0.996, 0.10);
        if (!ok_nv_f8 && cu_ok) ++failures;
        std::printf(" [%s] Ada NVFP4->E4M3/128 Full-Rate FP8 GEMM (M=%d, N=%d, K=%d): launched=%d, cos=%.6f, relL2=%.2e\n",
                    ok_nv_f8 ? "PASS" : "FAIL", aM, aN, aK, launched_fp8 ? 1 : 0, st_nv.cos, st_nv.rel_l2);
        if (d_wnv) (void)cudaFree(d_wnv);
        if (d_sc) (void)cudaFree(d_sc);

        // 2b) Thorough Zero-Scratch Fused NVFP4->E4M3 QMMA parity:
        //     Case A: M=65, N=192 (BM=64, NVFP4-SP aligned, M-tail)
        //     Case B: M=140, N=133 (BM=64, NVFP4-SP non-8-aligned tail rows)
        //     Case C: M=80, N=133 (canonical 36B non-SP, accumulate=true)
        //     Case D: M=140, N=max(256, sm_count*64) (guaranteed BM=128 tile coverage across all Ada SKUs!)
        struct FusedCase { int M; int N; int K; bool is_sp; bool acc; };
        const int bm128_n = std::max(256, ada_tel.sm_count * 64);
        const FusedCase fcases[4] = {
            {65, 192, 512, true, false},
            {140, 133, 512, true, false},
            {80, 133, 512, false, true},
            {140, bm128_n, 128, true, false},
        };
        bool ok_fus = true;
        double min_fus_cos = 1.0;
        double max_fus_rel = 0.0;
        const uint32_t fnv_tp = static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
        void* d_fsc = nullptr;
        const size_t fsc_bytes = 512ull * 1024;  // Deliberately tiny 512 KiB scratch -> proves 0 B weight scratch!
        bool fcu_ok = ada_ck(cudaMalloc(&d_fsc, fsc_bytes), "malloc d_fsc");
        for (const auto& fc : fcases) {
          if (!fcu_ok) break;
          const int fK = fc.K;
          const int fNb64 = fK / 64;
          const size_t fnv_rb = vx::quant::row_bytes(fnv_tp, fK);
          std::vector<float> hx(static_cast<size_t>(fc.M) * fK);
          for (size_t i = 0; i < hx.size(); ++i) {
            hx[i] = 0.55f * std::sin(0.019f * static_cast<float>(i + 5)) +
                    0.25f * std::cos(0.037f * static_cast<float>(i + 11));
          }
          std::vector<uint8_t> hw_can(static_cast<size_t>(fc.N) * fnv_rb);
          for (int r = 0; r < fc.N; ++r) {
            for (int b = 0; b < fNb64; ++b) {
              uint8_t* blk = hw_can.data() + static_cast<size_t>(r) * fnv_rb + static_cast<size_t>(b) * 36;
              for (int sb = 0; sb < 4; ++sb) blk[sb] = static_cast<uint8_t>(0x28u + ((r * 3 + b * 5 + sb * 7) & 0x27u));
              for (int i = 0; i < 32; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
            }
          }
          std::vector<uint8_t> hw_dev = hw_can;
          if (fc.is_sp) {
            hw_dev.assign(hw_can.size(), 0u);
            const std::pair<const uint8_t*, int> seg{hw_can.data(), fc.N};
            kern::nvfp4_gpu::pack_nvfp4_concat_sp(std::span<const std::pair<const uint8_t*, int>>(&seg, 1),
                                                  fnv_rb, hw_dev.data(), fNb64);
          }
          std::vector<float> hy_init(static_cast<size_t>(fc.M) * fc.N, 0.0f);
          if (fc.acc) {
            for (size_t i = 0; i < hy_init.size(); ++i) hy_init[i] = 0.25f * std::cos(0.013f * static_cast<float>(i + 1));
          }
          uint8_t* d_fw = nullptr;
          float *d_fx = nullptr, *d_fy_ref = nullptr, *d_fy_fus = nullptr;
          fcu_ok &= ada_ck(cudaMalloc(&d_fw, hw_dev.size() + 64), "malloc d_fw");
          fcu_ok &= ada_ck(cudaMalloc(&d_fx, hx.size() * sizeof(float)), "malloc d_fx");
          fcu_ok &= ada_ck(cudaMalloc(&d_fy_ref, hy_init.size() * sizeof(float)), "malloc d_fy_ref");
          fcu_ok &= ada_ck(cudaMalloc(&d_fy_fus, hy_init.size() * sizeof(float)), "malloc d_fy_fus");
          if (fcu_ok) {
            fcu_ok &= ada_ck(cudaMemcpy(d_fw, hw_dev.data(), hw_dev.size(), cudaMemcpyHostToDevice), "h2d fw");
            fcu_ok &= ada_ck(cudaMemcpy(d_fx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d fx");
            fcu_ok &= ada_ck(cudaMemcpy(d_fy_ref, hy_init.data(), hy_init.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d fy_ref");
            fcu_ok &= ada_ck(cudaMemcpy(d_fy_fus, hy_init.data(), hy_init.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d fy_fus");
            kern::nvfp4_gpu::k_nvfp4_exact_fp32_gemv<kern::gpu::OutSeg4><<<(fc.N + 7) / 8, 256>>>(
                d_fw, fc.N, fK, d_fx, fK, fc.M, kern::gpu::OutSeg4::single(d_fy_ref, fc.N, fc.N), fc.acc, fc.is_sp);
            const bool lf = vx::arch::ada::launch_ada_nvfp4_fused_fp8_gemm(
                nullptr, d_fw, fc.N, fK, nullptr, d_fx, fK, fc.M,
                kern::gpu::OutSeg4::single(d_fy_fus, fc.N, fc.N), fc.acc, d_fsc, fsc_bytes, fc.is_sp);
            fcu_ok &= ada_ck(cudaGetLastError(), "fused nvfp4 fp8 launch");
            fcu_ok &= ada_ck(cudaDeviceSynchronize(), "fused nvfp4 fp8 sync");
            std::vector<float> h_ref(hy_init.size()), h_fus(hy_init.size());
            if (fcu_ok) {
              fcu_ok &= ada_ck(cudaMemcpy(h_ref.data(), d_fy_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h fref");
              fcu_ok &= ada_ck(cudaMemcpy(h_fus.data(), d_fy_fus, h_fus.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ffus");
            }
            if (fcu_ok) {
              const auto st_fc = eval_vec_match(h_ref, h_fus);
              min_fus_cos = std::min(min_fus_cos, st_fc.cos);
              max_fus_rel = std::max(max_fus_rel, st_fc.rel_l2);
              if (!lf || !vec_match_ok(st_fc, 0.996, 0.10)) ok_fus = false;
            } else {
              ok_fus = false;
            }
          }
          if (d_fw) (void)cudaFree(d_fw);
          if (d_fx) (void)cudaFree(d_fx);
          if (d_fy_ref) (void)cudaFree(d_fy_ref);
          if (d_fy_fus) (void)cudaFree(d_fy_fus);
        }
        if (d_fsc) (void)cudaFree(d_fsc);
        if (!ok_fus && fcu_ok) ++failures;
        std::printf(" [%s] Ada Fused Zero-Scratch NVFP4->E4M3 QMMA (SP/Tail/Canon/BM128 N=%d, 512KiB sc): min_cos=%.6f, max_relL2=%.2e\n",
                    ok_fus ? "PASS" : "FAIL", bm128_n, min_fus_cos, max_fus_rel);

        // 2c) P0-1 Boundary Regression (`M=511` Fused vs `M=512` 2-Pass on low-amax + zero-subblock-max-scale weights):
        //     Row 0..31: E2M1=0.5 everywhere, sub0 scale=8.0 (0x50), sub1..7 scale=1/64 (0x08), act=1.0 on sub1 -> exact 0.125!
        //     Row 32..63: sub0 scale=448.0 (0x7E) with all-zero nibbles (0x00), sub1 scale=1/64 with E2M1=0.5 -> tests 0*inf NaN guard!
        {
          const int bN = 64, bK = 128, bM = 512;
          const size_t b_rb = vx::quant::row_bytes(fnv_tp, bK);
          std::vector<uint8_t> bw_can(static_cast<size_t>(bN) * b_rb, 0u);
          for (int r = 0; r < bN; ++r) {
            uint8_t* b0 = bw_can.data() + static_cast<size_t>(r) * b_rb;
            uint8_t* b1 = b0 + 36;
            if (r < 32) {
              b0[0] = 0x50u; b0[1] = 0x08u; b0[2] = 0x08u; b0[3] = 0x08u;
              b1[0] = 0x08u; b1[1] = 0x08u; b1[2] = 0x08u; b1[3] = 0x08u;
              std::memset(b0 + 4, 0x11, 32);
              std::memset(b1 + 4, 0x11, 32);
            } else {
              b0[0] = 0x7Eu; b0[1] = 0x08u; b0[2] = 0x08u; b0[3] = 0x08u;
              b1[0] = 0x08u; b1[1] = 0x08u; b1[2] = 0x08u; b1[3] = 0x08u;
              std::memset(b0 + 4, 0x00, 8);
              std::memset(b0 + 12, 0x11, 24);
              std::memset(b1 + 4, 0x11, 32);
            }
          }
          std::vector<uint8_t> bw_sp(bw_can.size(), 0u);
          const std::pair<const uint8_t*, int> seg{bw_can.data(), bN};
          kern::nvfp4_gpu::pack_nvfp4_concat_sp(std::span<const std::pair<const uint8_t*, int>>(&seg, 1),
                                                b_rb, bw_sp.data(), bK / 64);
          std::vector<float> bx(static_cast<size_t>(bM) * bK, 0.0f);
          for (int m = 0; m < bM; ++m) {
            for (int c = 16; c < 32; ++c) bx[static_cast<size_t>(m) * bK + c] = 1.0f;
          }
          const size_t bsc_bytes = 36ull * 1024 * 1024;  // >= 32 MiB so M=511 -> Fused, M=512 -> 2-Pass!
          uint8_t* d_bw = nullptr;
          float *d_bx = nullptr, *d_by511 = nullptr, *d_by512 = nullptr;
          void* d_bsc = nullptr;
          bool bcu_ok = true;
          bcu_ok &= ada_ck(cudaMalloc(&d_bw, bw_sp.size() + 64), "malloc d_bw");
          bcu_ok &= ada_ck(cudaMalloc(&d_bx, bx.size() * sizeof(float)), "malloc d_bx");
          bcu_ok &= ada_ck(cudaMalloc(&d_by511, static_cast<size_t>(511) * bN * sizeof(float)), "malloc d_by511");
          bcu_ok &= ada_ck(cudaMalloc(&d_by512, static_cast<size_t>(bM) * bN * sizeof(float)), "malloc d_by512");
          bcu_ok &= ada_ck(cudaMalloc(&d_bsc, bsc_bytes), "malloc d_bsc");
          bool l511 = false, l512 = false;
          if (bcu_ok) {
            bcu_ok &= ada_ck(cudaMemcpy(d_bw, bw_sp.data(), bw_sp.size(), cudaMemcpyHostToDevice), "h2d bw");
            bcu_ok &= ada_ck(cudaMemcpy(d_bx, bx.data(), bx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d bx");
            l511 = vx::arch::ada::launch_ada_nvfp4_fp8_gemm(
                nullptr, d_bw, bN, bK, nullptr, d_bx, bK, 511,
                kern::gpu::OutSeg4::single(d_by511, bN, bN), false, d_bsc, bsc_bytes, true);
            l512 = vx::arch::ada::launch_ada_nvfp4_fp8_gemm(
                nullptr, d_bw, bN, bK, nullptr, d_bx, bK, 512,
                kern::gpu::OutSeg4::single(d_by512, bN, bN), false, d_bsc, bsc_bytes, true);
            bcu_ok &= ada_ck(cudaGetLastError(), "nvfp4 M=511/512 launch");
            bcu_ok &= ada_ck(cudaDeviceSynchronize(), "nvfp4 M=511/512 sync");
          }
          std::vector<float> hy511(static_cast<size_t>(511) * bN, 0.0f);
          std::vector<float> hy512(static_cast<size_t>(bM) * bN, 0.0f);
          if (bcu_ok) {
            bcu_ok &= ada_ck(cudaMemcpy(hy511.data(), d_by511, hy511.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h by511");
            bcu_ok &= ada_ck(cudaMemcpy(hy512.data(), d_by512, hy512.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h by512");
          }
          float max_err_511 = 0.0f, max_err_512 = 0.0f, max_bdiff = 0.0f;
          bool b_finite = true;
          if (bcu_ok) {
            for (size_t i = 0; i < hy511.size(); ++i) {
              const float v1 = hy511[i], v2 = hy512[i];
              if (!std::isfinite(v1) || !std::isfinite(v2)) { b_finite = false; break; }
              max_err_511 = std::max(max_err_511, std::fabs(v1 - 0.125f));
              max_err_512 = std::max(max_err_512, std::fabs(v2 - 0.125f));
              max_bdiff = std::max(max_bdiff, std::fabs(v1 - v2));
            }
            for (size_t i = hy511.size(); b_finite && i < hy512.size(); ++i) {
              const float v2 = hy512[i];
              if (!std::isfinite(v2)) { b_finite = false; break; }
              max_err_512 = std::max(max_err_512, std::fabs(v2 - 0.125f));
            }
          }
          const bool ok_bnd = bcu_ok && l511 && l512 && b_finite &&
                              (max_err_511 < 1e-3f) && (max_err_512 < 1e-3f) && (max_bdiff < 1e-4f);
          if (!ok_bnd && bcu_ok) ++failures;
          std::printf(" [%s] Ada NVFP4 M=511(Fused) vs M=512(2-Pass) Exact-Amax & ZeroSub NaN Guard: err=%.2e/%.2e, diff=%.2e\n",
                      ok_bnd ? "PASS" : "FAIL", max_err_511, max_err_512, max_bdiff);
          if (d_bw) (void)cudaFree(d_bw);
          if (d_bx) (void)cudaFree(d_bx);
          if (d_by511) (void)cudaFree(d_by511);
          if (d_by512) (void)cudaFree(d_by512);
          if (d_bsc) (void)cudaFree(d_bsc);
        }
      }
    }

    // 3) On sm_89 / sm_120+ (and enabled policy): verify Ada VTQ_T3P5 -> E4M3/128 Full-Rate FP8 Prefill (M=128, N=128, K=512)
    if (ada_setup_ok && (ada_tel.is_ada_exact() || ada_tel.cc() >= 120) && ada_tel.compiled_has_fp8) {
      const bool vtq_fp8_hw = (ada_env.enable_vtq_fp8_pf == vx::arch::ada::AdaTriState::On) ||
                              (vx::arch::ada::resolve_fp8_accum_mode(ada_tel, ada_env) == vx::arch::ada::Fp8AccumMode::F16Block128);
      const bool vtq_fp8_elig = vx::arch::ada::ada_feature_enabled(
          ada_env.enable_ada_pack, ada_env.enable_vtq_fp8_pf, vtq_fp8_hw);
      if (!vtq_fp8_elig) {
        std::printf(" [SKIP] Ada VTQ_T3P5->E4M3/128 Full-Rate FP8 Prefill (disabled via env or non-F16Block128 auto)\n");
      } else {
        const int vM = 128;
        std::vector<float> vx_f32(static_cast<size_t>(vM) * aK);
        for (size_t i = 0; i < vx_f32.size(); ++i) {
          vx_f32[i] = std::sin(0.017f * static_cast<float>(i + 13)) * 0.75f;
        }
        float *d_vx = nullptr, *d_vxrot = nullptr, *d_vyex = nullptr, *d_vyf8 = nullptr;
        vx::arch::ada::AdapairAct128* d_vxq = nullptr;
        void* d_vsc = nullptr;
        uint8_t* d_wada = nullptr;
        const size_t vsc_bytes = 4ull * 1024 * 1024;
        bool cu_ok = true;
        cu_ok &= ada_ck(cudaMalloc(&d_vx, vx_f32.size() * sizeof(float)), "malloc d_vx");
        cu_ok &= ada_ck(cudaMalloc(&d_vxrot, vx_f32.size() * sizeof(float)), "malloc d_vxrot");
        cu_ok &= ada_ck(cudaMalloc(&d_vxq, static_cast<size_t>(vM) * (aK / 128) * sizeof(vx::arch::ada::AdapairAct128)), "malloc d_vxq");
        cu_ok &= ada_ck(cudaMalloc(&d_vyex, static_cast<size_t>(vM) * aN * sizeof(float)), "malloc d_vyex");
        cu_ok &= ada_ck(cudaMalloc(&d_vyf8, static_cast<size_t>(vM) * aN * sizeof(float)), "malloc d_vyf8");
        cu_ok &= ada_ck(cudaMalloc(&d_vsc, vsc_bytes), "malloc d_vsc");
        if (cu_ok) {
          cu_ok &= ada_ck(cudaMemcpy(d_vx, vx_f32.data(), vx_f32.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy d_vx");
          kern::gpu::launch_quantize_fitq_act(nullptr, d_vx, aK, vM, aK, nullptr, d_vxrot, nullptr, nullptr, /*vtq_r64=*/true);
          cu_ok &= ada_ck(cudaGetLastError(), "vtq fp8 quant fitq");
          vx::arch::ada::k_quant_act_adapair_s8_sm89<float><<<(vM * (aK / 128) + 7) / 8, 256>>>(d_vx, aK, vM, aK, d_vxq);
          cu_ok &= ada_ck(cudaGetLastError(), "vtq fp8 quant adapair");
        }

        const uint32_t tp = vx::quant::vtq::kVTQ_T3P5;
        const size_t rb = vx::quant::row_bytes(tp, aK);
        std::vector<uint8_t> w_can(static_cast<size_t>(aN) * rb, 0u);
        double sqnr_v = 0.0;
        if (cu_ok && (vtq128_encode_f32(device, static_cast<int>(tp), aw_f32.data(), (aN * aK) / 128, w_can.data(), &sqnr_v) != 0)) {
          std::printf(" [FAIL] vtq128_encode_f32 failed for VTQ_T3P5 FP8 prefill test\n");
          ++failures;
          cu_ok = false;
        }
        if (cu_ok) {
          std::vector<uint8_t> w_ada(w_can.size());
          const std::pair<const uint8_t*, int> seg{w_can.data(), aN};
          vx::arch::ada::pack_vtq_concat_adapair_typed<vx::quant::vtq::kVTQ_T3P5>(
              std::span<const std::pair<const uint8_t*, int>>(&seg, 1), rb, w_ada.data(), aK / 128);
          cu_ok &= ada_ck(cudaMalloc(&d_wada, w_ada.size()), "malloc d_wada_vf8");
          if (cu_ok) cu_ok &= ada_ck(cudaMemcpy(d_wada, w_ada.data(), w_ada.size(), cudaMemcpyHostToDevice), "memcpy d_wada_vf8");
        }

        bool launched_vf8 = false;
        if (cu_ok) {
          vx::arch::ada::k_adapair_exact_fp32_gemv<vx::quant::vtq::kVTQ_T3P5, kern::gpu::OutSeg4><<<(aN + 7) / 8, 256>>>(
              d_wada, aN, aK, d_vxrot, vM, kern::gpu::OutSeg4::single(d_vyex, aN, aN), false);
          cu_ok &= ada_ck(cudaGetLastError(), "vtq fp8 exact ref");
          launched_vf8 = vx::arch::ada::launch_ada_vtq_fp8_prefill_sm89<vx::quant::vtq::kVTQ_T3P5>(
              nullptr, d_wada, aN, aK, d_vxq, vM,
              kern::gpu::OutSeg4::single(d_vyf8, aN, aN), false, d_vsc, vsc_bytes, ada_tel, ada_env);
          cu_ok &= ada_ck(cudaGetLastError(), "launch_ada_vtq_fp8_prefill_sm89");
          cu_ok &= ada_ck(cudaDeviceSynchronize(), "vtq fp8 sync");
        }
        std::vector<float> hv_ex(static_cast<size_t>(vM) * aN, 0.0f), hv_f8(static_cast<size_t>(vM) * aN, 0.0f);
        if (cu_ok) {
          cu_ok &= ada_ck(cudaMemcpy(hv_ex.data(), d_vyex, hv_ex.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h vyex");
          cu_ok &= ada_ck(cudaMemcpy(hv_f8.data(), d_vyf8, hv_f8.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h vyf8");
        }
        const auto st_vf8 = eval_vec_match(hv_ex, hv_f8);
        const bool ok_vf8 = cu_ok && launched_vf8 && vec_match_ok(st_vf8, 0.996, 0.10);
        if (!ok_vf8 && cu_ok) ++failures;
        std::printf(" [%s] Ada VTQ_T3P5->E4M3/128 Full-Rate FP8 Prefill (M=%d, N=%d, K=%d): launched=%d, cos=%.6f, relL2=%.2e\n",
                    ok_vf8 ? "PASS" : "FAIL", vM, aN, aK, launched_vf8 ? 1 : 0, st_vf8.cos, st_vf8.rel_l2);

        // 3b) Verify fused GeGLU + 2xR_64 -> AdaPair E4M3/128 pre-quantization directly into d_scratch!
        {
          const int pqM = std::max(vM, vx::arch::ada::plan_vtq_fp8_min_m(ada_tel, ada_env));
          std::vector<float> vg_f32(static_cast<size_t>(pqM) * aK), vu_f32(static_cast<size_t>(pqM) * aK), vh_f32(static_cast<size_t>(pqM) * aK);
          for (size_t i = 0; i < vg_f32.size(); ++i) {
            const float g = std::sin(0.019f * static_cast<float>(i + 5)) * 1.1f;
            const float u = std::cos(0.023f * static_cast<float>(i + 11)) * 0.9f;
            vg_f32[i] = g;
            vu_f32[i] = u;
            const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
            vh_f32[i] = 0.5f * g * (1.0f + std::tanh(inner)) * u;
          }
          float *d_vg = nullptr, *d_vu = nullptr, *d_vh = nullptr;
          float *d_pq_xrot = nullptr, *d_pq_yex = nullptr, *d_pq_yf8 = nullptr;
          bool g_ok = cu_ok;
          g_ok &= ada_ck(cudaMalloc(&d_vg, vg_f32.size() * sizeof(float)), "malloc d_vg");
          g_ok &= ada_ck(cudaMalloc(&d_vu, vu_f32.size() * sizeof(float)), "malloc d_vu");
          g_ok &= ada_ck(cudaMalloc(&d_vh, vh_f32.size() * sizeof(float)), "malloc d_vh");
          g_ok &= ada_ck(cudaMalloc(&d_pq_xrot, vh_f32.size() * sizeof(float)), "malloc d_pq_xrot");
          g_ok &= ada_ck(cudaMalloc(&d_pq_yex, static_cast<size_t>(pqM) * aN * sizeof(float)), "malloc d_pq_yex");
          g_ok &= ada_ck(cudaMalloc(&d_pq_yf8, static_cast<size_t>(pqM) * aN * sizeof(float)), "malloc d_pq_yf8");
          std::vector<float> hpq_ex(static_cast<size_t>(pqM) * aN, 0.0f), hpq_f8(static_cast<size_t>(pqM) * aN, 0.0f);
          bool launched_pq = false;
          if (g_ok) {
            g_ok &= ada_ck(cudaMemcpy(d_vg, vg_f32.data(), vg_f32.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy d_vg");
            g_ok &= ada_ck(cudaMemcpy(d_vu, vu_f32.data(), vu_f32.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy d_vu");
            g_ok &= ada_ck(cudaMemcpy(d_vh, vh_f32.data(), vh_f32.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy d_vh");
            kern::gpu::launch_quantize_fitq_act(nullptr, d_vh, aK, pqM, aK, nullptr, d_pq_xrot, nullptr, nullptr, /*vtq_r64=*/true);
            vx::arch::ada::k_adapair_exact_fp32_gemv<vx::quant::vtq::kVTQ_T3P5, kern::gpu::OutSeg4><<<(aN + 7) / 8, 256>>>(
                d_wada, aN, aK, d_pq_xrot, pqM, kern::gpu::OutSeg4::single(d_pq_yex, aN, aN), false);
            const bool can_pq = vx::arch::ada::can_ada_vtq_fp8_pre_quant_a(aN, aK, pqM, vsc_bytes, device, nullptr);
            vx::arch::ada::launch_ada_glu_rot128_quantize_adapair_e4m3_128_sm89(
                nullptr, d_vg, d_vu, pqM, aK, /*is_geglu=*/true, d_vsc);
            launched_pq = can_pq && vx::arch::ada::launch_ada_vtq_fp8_prefill_sm89<vx::quant::vtq::kVTQ_T3P5>(
                nullptr, d_wada, aN, aK, nullptr, pqM,
                kern::gpu::OutSeg4::single(d_pq_yf8, aN, aN), false, d_vsc, vsc_bytes, ada_tel, ada_env,
                /*pre_quant_a=*/true);
            g_ok &= ada_ck(cudaGetLastError(), "vtq fp8 pre_quant_a launch");
            g_ok &= ada_ck(cudaDeviceSynchronize(), "vtq fp8 pre_quant_a sync");
            if (g_ok) {
              g_ok &= ada_ck(cudaMemcpy(hpq_ex.data(), d_pq_yex, hpq_ex.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h vyex pq");
              g_ok &= ada_ck(cudaMemcpy(hpq_f8.data(), d_pq_yf8, hpq_f8.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h vyf8 pq");
            }
          }
          const auto st_pq = eval_vec_match(hpq_ex, hpq_f8);
          const bool ok_pq = g_ok && launched_pq && vec_match_ok(st_pq, 0.997, 0.08);
          if (!ok_pq && g_ok) ++failures;
          std::printf(" [%s] Ada Fused GeGLU+Rot128->AdaPair E4M3 Prefill (VTQ_T3P5, M=%d, N=%d, K=%d): launched=%d, cos=%.6f, relL2=%.2e\n",
                      ok_pq ? "PASS" : "FAIL", pqM, aN, aK, launched_pq ? 1 : 0, st_pq.cos, st_pq.rel_l2);
          if (d_vg) (void)cudaFree(d_vg);
          if (d_vu) (void)cudaFree(d_vu);
          if (d_vh) (void)cudaFree(d_vh);
          if (d_pq_xrot) (void)cudaFree(d_pq_xrot);
          if (d_pq_yex) (void)cudaFree(d_pq_yex);
          if (d_pq_yf8) (void)cudaFree(d_pq_yf8);
        }
        if (d_wada) (void)cudaFree(d_wada);
        if (d_vx) (void)cudaFree(d_vx);
        if (d_vxrot) (void)cudaFree(d_vxrot);
        if (d_vxq) (void)cudaFree(d_vxq);
        if (d_vyex) (void)cudaFree(d_vyex);
        if (d_vyf8) (void)cudaFree(d_vyf8);
        if (d_vsc) (void)cudaFree(d_vsc);
      }
    }

    // 4) Verify GPU Dense SpecInfer Multi-Row Sampler & Dense Residual Sampler (V=262144, T=0.7, softcap=30)
    {
      const int dV = 262144;
      const float temp = 0.7f, sc = 30.0f;
      std::vector<float> ht(static_cast<size_t>(dV)), hd(static_cast<size_t>(dV));
      for (int i = 0; i < dV; ++i) {
        ht[static_cast<size_t>(i)] = -4.0f + 7.5f * std::sin(0.013f * static_cast<float>(i + 7));
        hd[static_cast<size_t>(i)] = -4.0f + 7.2f * std::cos(0.011f * static_cast<float>(i + 3));
      }
      ht[12345] = 18.0f; ht[54321] = 17.4f; ht[200001] = 16.9f;
      hd[12345] = 19.0f; hd[54321] = 16.5f; hd[200001] = 16.1f;

      auto cpu_softmax = [&](const std::vector<float>& lg, std::vector<double>& p, float& rmax, double& rZ) {
        p.resize(static_cast<size_t>(dV));
        rmax = -1e38f;
        for (int i = 0; i < dV; ++i) {
          const float v = sc * std::tanh(lg[static_cast<size_t>(i)] / sc) / temp;
          if (v > rmax) rmax = v;
        }
        rZ = 0.0;
        for (int i = 0; i < dV; ++i) {
          const float v = sc * std::tanh(lg[static_cast<size_t>(i)] / sc) / temp;
          const double e = static_cast<double>(std::exp(v - rmax));
          p[static_cast<size_t>(i)] = e;
          rZ += e;
        }
        for (int i = 0; i < dV; ++i) p[static_cast<size_t>(i)] /= rZ;
      };
      std::vector<double> pt_cpu, qd_cpu;
      float tm_cpu = 0.0f, dm_cpu = 0.0f;
      double tZ_cpu = 0.0, dZ_cpu = 0.0;
      cpu_softmax(ht, pt_cpu, tm_cpu, tZ_cpu);
      cpu_softmax(hd, qd_cpu, dm_cpu, dZ_cpu);

      float *d_lt = nullptr, *d_ld = nullptr;
      bool dr_cu_ok = true;
      dr_cu_ok &= ada_ck(cudaMalloc(&d_lt, static_cast<size_t>(dV) * sizeof(float)), "malloc d_lt");
      dr_cu_ok &= ada_ck(cudaMalloc(&d_ld, static_cast<size_t>(dV) * sizeof(float)), "malloc d_ld");
      if (dr_cu_ok) {
        dr_cu_ok &= ada_ck(cudaMemcpy(d_lt, ht.data(), static_cast<size_t>(dV) * sizeof(float), cudaMemcpyHostToDevice), "h2d d_lt");
        dr_cu_ok &= ada_ck(cudaMemcpy(d_ld, hd.data(), static_cast<size_t>(dV) * sizeof(float), cudaMemcpyHostToDevice), "h2d d_ld");
      }

      kern::gpu::GpuSpecSamplerState st{};
      if (dr_cu_ok) dr_cu_ok &= ada_ck(st.init(), "GpuSpecSamplerState::init");
      const double u_samp = 0.37;
      int32_t g_dtok = -1;
      float g_dprob = 0.0f, g_dmax = 0.0f, g_tmax = 0.0f;
      double g_dZ = 0.0, g_tZ = 0.0;
      if (dr_cu_ok) {
        dr_cu_ok &= ada_ck(kern::gpu::gpu_sample_multi_rows(nullptr, st, d_ld, 1, dV, 1.0f, sc, temp, &u_samp,
                                                            &g_dtok, &g_dprob, &g_dmax, &g_dZ),
                           "gpu_sample_multi_rows");
        kern::gpu::DevEdgeQuery64 empty_q{};
        dr_cu_ok &= ada_ck(kern::gpu::gpu_query_tree_probs(nullptr, st, d_lt, 1, dV, 1.0f, sc, temp, 0.0f, empty_q,
                                                           &g_tmax, &g_tZ, nullptr),
                           "gpu_query_tree_probs");
      }
      const double p_err = (dr_cu_ok && g_dtok >= 0 && g_dtok < dV && std::isfinite(g_dprob))
                               ? std::fabs(static_cast<double>(g_dprob) - qd_cpu[static_cast<size_t>(g_dtok)])
                               : 1.0;

      int matches = 0;
      const double test_us[4] = {0.05, 0.27, 0.61, 0.93};
      for (double u_res : test_us) {
        if (!dr_cu_ok) break;
        double tot = 0.0;
        for (int i = 0; i < dV; ++i) tot += std::max(0.0, pt_cpu[static_cast<size_t>(i)] - qd_cpu[static_cast<size_t>(i)]);
        const double tgt = u_res * tot;
        double cum = 0.0;
        int32_t cpu_tok = 0;
        for (int i = 0; i < dV; ++i) {
          const double w = std::max(0.0, pt_cpu[static_cast<size_t>(i)] - qd_cpu[static_cast<size_t>(i)]);
          if (w > 0.0) {
            cum += w;
            if (cum >= tgt) { cpu_tok = i; break; }
          }
        }
        int32_t gpu_tok = -1;
        dr_cu_ok &= ada_ck(kern::gpu::gpu_sample_dense_residual_row(
                               nullptr, st, d_lt, 0, dV, 1.0f, sc, d_ld, 1.0f, sc, temp, 0.0f,
                               g_tmax, g_tZ, g_dmax, g_dZ, u_res, gpu_tok),
                           "gpu_sample_dense_residual_row");
        if (dr_cu_ok && gpu_tok == cpu_tok) ++matches;
      }
      st.free_all();
      if (d_lt) (void)cudaFree(d_lt);
      if (d_ld) (void)cudaFree(d_ld);
      const bool ok_dr = dr_cu_ok && std::isfinite(p_err) && (p_err < 1e-5) && (matches == 4);
      if (!ok_dr && dr_cu_ok) ++failures;
      std::printf(" [%s] GPU Dense SpecInfer Sampler (V=%d, T=0.7, softcap=30): d_p_err=%.2e, residual_match=%d/4\n",
                  ok_dr ? "PASS" : "FAIL", dV, p_err, matches);
    }

    // 5) Verify GPU Masked Greedy Argmax (V=262144, T=0.0, grammar mask) + FlashPrefill head_dim=512 (KV_INT8 & FP16)!
    {
      const int dV = 262144;
      const int mwords = (dV + 63) / 64;
      std::vector<float> hl(static_cast<size_t>(dV));
      for (int i = 0; i < dV; ++i) hl[static_cast<size_t>(i)] = -3.0f + 6.0f * std::sin(0.017f * static_cast<float>(i + 5));
      hl[12345] = 25.0f;  // Disallowed by mask
      hl[77777] = 19.5f;  // Allowed argmax!
      hl[199999] = 19.5f; // Tie at higher idx -> lower idx (77777) must win!
      std::vector<uint64_t> mask(static_cast<size_t>(mwords), 0ULL);
      mask[77777 / 64] |= (1ULL << (77777 & 63));
      mask[199999 / 64] |= (1ULL << (199999 & 63));
      mask[100 / 64] |= (1ULL << (100 & 63));

      float* d_lg = nullptr;
      bool mg_cu_ok = true;
      mg_cu_ok &= ada_ck(cudaMalloc(&d_lg, static_cast<size_t>(dV) * sizeof(float)), "malloc d_lg");
      if (mg_cu_ok) {
        mg_cu_ok &= ada_ck(cudaMemcpy(d_lg, hl.data(), static_cast<size_t>(dV) * sizeof(float), cudaMemcpyHostToDevice), "h2d d_lg");
      }
      kern::gpu::GpuSpecSamplerState st{};
      if (mg_cu_ok) mg_cu_ok &= ada_ck(st.init(), "GpuSpecSamplerState::init masked");
      const uint64_t* mptr = mask.data();
      int32_t g_tok = -1;
      float g_prob = 0.0f, g_rmax = 0.0f;
      double g_rZ = 0.0, u0 = 0.0;
      std::vector<uint64_t> zmask(static_cast<size_t>(mwords), 0ULL);
      const uint64_t* zmptr = zmask.data();
      int32_t z_tok = -1;
      double z_rZ = 1.0;
      if (mg_cu_ok) {
        mg_cu_ok &= ada_ck(kern::gpu::gpu_sample_multi_rows(nullptr, st, d_lg, 1, dV, 1.0f, 30.0f, 0.0f, &u0,
                                                            &g_tok, &g_prob, &g_rmax, &g_rZ, &mptr, mwords),
                           "gpu_sample_multi_rows masked");
        mg_cu_ok &= ada_ck(kern::gpu::gpu_sample_multi_rows(nullptr, st, d_lg, 1, dV, 1.0f, 30.0f, 0.0f, &u0,
                                                            &z_tok, nullptr, nullptr, &z_rZ, &zmptr, mwords),
                           "gpu_sample_multi_rows empty mask");
      }
      st.free_all();
      if (d_lg) (void)cudaFree(d_lg);
      const bool ok_mg = mg_cu_ok && (g_tok == 77777) && std::isfinite(g_rZ) && (g_rZ > 0.5) && (z_rZ == 0.0);
      if (!ok_mg && mg_cu_ok) ++failures;
      std::printf(" [%s] GPU Masked Greedy Argmax (V=%d, T=0.0): tok=%d (want 77777), dead_rZ=%.1f\n",
                  ok_mg ? "PASS" : "FAIL", dV, g_tok, z_rZ);
    }

    if (ada_tel.cc_major >= 8) {
      const int fM = 64, fNH = 8, fNKV = 2, fD = 512;
      const float fScale = 1.0f / std::sqrt(static_cast<float>(fD));
      const float fCap = 30.0f;
      std::vector<float> hq(static_cast<size_t>(fM) * fNH * fD);
      std::vector<float> hk(static_cast<size_t>(fM) * fNKV * fD);
      std::vector<float> hv(static_cast<size_t>(fM) * fNKV * fD);
      for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.45f * std::sin(0.011f * static_cast<float>(i + 1));
      for (size_t i = 0; i < hk.size(); ++i) hk[i] = 0.45f * std::cos(0.013f * static_cast<float>(i + 3));
      for (size_t i = 0; i < hv.size(); ++i) hv[i] = 0.45f * std::sin(0.019f * static_cast<float>(i + 7));

      // Quantize K & V to per-head INT8 + FP16 scale (matching production KV_INT8 path)
      std::vector<int8_t> hk_i8(hk.size()), hv_i8(hv.size());
      std::vector<__half> hks(static_cast<size_t>(fM) * fNKV), hvs(static_cast<size_t>(fM) * fNKV);
      std::vector<float> hk_deq(hk.size()), hv_deq(hv.size());
      for (int t = 0; t < fM; ++t) {
        for (int h = 0; h < fNKV; ++h) {
          const size_t hi = static_cast<size_t>(t) * fNKV + h;
          float amk = 0.0f, amv = 0.0f;
          for (int d = 0; d < fD; ++d) {
            amk = std::max(amk, std::fabs(hk[hi * fD + d]));
            amv = std::max(amv, std::fabs(hv[hi * fD + d]));
          }
          const float sk = amk / 127.0f, sv = amv / 127.0f;
          hks[hi] = __float2half_rn(sk);
          hvs[hi] = __float2half_rn(sv);
          const float sk_h = __half2float(hks[hi]);
          const float sv_h = __half2float(hvs[hi]);
          for (int d = 0; d < fD; ++d) {
            const int qk = std::clamp(static_cast<int>(std::lrint(hk[hi * fD + d] / std::max(sk, 1e-12f))), -127, 127);
            const int qv = std::clamp(static_cast<int>(std::lrint(hv[hi * fD + d] / std::max(sv, 1e-12f))), -127, 127);
            hk_i8[hi * fD + d] = static_cast<int8_t>(qk);
            hv_i8[hi * fD + d] = static_cast<int8_t>(qv);
            hk_deq[hi * fD + d] = static_cast<float>(qk) * sk_h;
            hv_deq[hi * fD + d] = static_cast<float>(qv) * sv_h;
          }
        }
      }

      // Golden FP32 CPU reference on dequantized INT8 KV with causal mask + softcap=30
      std::vector<float> ho_cpu(hq.size(), 0.0f);
      const int gqa = fNH / fNKV;
      for (int m = 0; m < fM; ++m) {
        for (int h = 0; h < fNH; ++h) {
          const int hkv = h / gqa;
          std::vector<double> scs(static_cast<size_t>(m + 1));
          double mx = -1e30;
          for (int t = 0; t <= m; ++t) {
            double dot = 0.0;
            for (int d = 0; d < fD; ++d) {
              dot += static_cast<double>(hq[(static_cast<size_t>(m) * fNH + h) * fD + d]) *
                     static_cast<double>(hk_deq[(static_cast<size_t>(t) * fNKV + hkv) * fD + d]);
            }
            const double v = static_cast<double>(fCap) * std::tanh((dot * static_cast<double>(fScale)) / static_cast<double>(fCap));
            scs[static_cast<size_t>(t)] = v;
            if (v > mx) mx = v;
          }
          double denom = 0.0;
          for (int t = 0; t <= m; ++t) { scs[static_cast<size_t>(t)] = std::exp(scs[static_cast<size_t>(t)] - mx); denom += scs[static_cast<size_t>(t)]; }
          for (int d = 0; d < fD; ++d) {
            double acc = 0.0;
            for (int t = 0; t <= m; ++t) {
              acc += (scs[static_cast<size_t>(t)] / denom) *
                     static_cast<double>(hv_deq[(static_cast<size_t>(t) * fNKV + hkv) * fD + d]);
            }
            ho_cpu[(static_cast<size_t>(m) * fNH + h) * fD + d] = static_cast<float>(acc);
          }
        }
      }

      float *d_fq = nullptr, *d_fo = nullptr;
      int8_t *d_fk = nullptr, *d_fv = nullptr;
      __half *d_fks = nullptr, *d_fvs = nullptr;
      bool d512_cu_ok = true;
      d512_cu_ok &= ada_ck(cudaMalloc(&d_fq, hq.size() * sizeof(float)), "malloc d_fq");
      d512_cu_ok &= ada_ck(cudaMalloc(&d_fo, hq.size() * sizeof(float)), "malloc d_fo");
      d512_cu_ok &= ada_ck(cudaMalloc(&d_fk, hk_i8.size()), "malloc d_fk");
      d512_cu_ok &= ada_ck(cudaMalloc(&d_fv, hv_i8.size()), "malloc d_fv");
      d512_cu_ok &= ada_ck(cudaMalloc(&d_fks, hks.size() * sizeof(__half)), "malloc d_fks");
      d512_cu_ok &= ada_ck(cudaMalloc(&d_fvs, hvs.size() * sizeof(__half)), "malloc d_fvs");
      if (d512_cu_ok) {
        d512_cu_ok &= ada_ck(cudaMemcpy(d_fq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy d_fq");
        d512_cu_ok &= ada_ck(cudaMemcpy(d_fk, hk_i8.data(), hk_i8.size(), cudaMemcpyHostToDevice), "memcpy d_fk");
        d512_cu_ok &= ada_ck(cudaMemcpy(d_fv, hv_i8.data(), hv_i8.size(), cudaMemcpyHostToDevice), "memcpy d_fv");
        d512_cu_ok &= ada_ck(cudaMemcpy(d_fks, hks.data(), hks.size() * sizeof(__half), cudaMemcpyHostToDevice), "memcpy d_fks");
        d512_cu_ok &= ada_ck(cudaMemcpy(d_fvs, hvs.data(), hvs.size() * sizeof(__half), cudaMemcpyHostToDevice), "memcpy d_fvs");
      }

      cudaError_t d512_err = cudaSuccess;
      cudaError_t d512_sync = cudaSuccess;
      std::vector<float> ho_gpu(hq.size(), 0.0f);
      if (d512_cu_ok) {
        kern::gpu::launch_flash_attention<true>(
            nullptr, d_fq, d_fk, d_fv, fM, /*prefix_len=*/0, fNH, fNKV, fD,
            fScale, fCap, /*is_sliding=*/false, 0, fM, nullptr, nullptr, nullptr, d_fo, d_fks, d_fvs);
        d512_err = cudaGetLastError();
        d512_sync = cudaDeviceSynchronize();
        d512_cu_ok &= ada_ck(d512_err, "launch_flash_attention d512");
        d512_cu_ok &= ada_ck(d512_sync, "sync d512");
        if (d512_cu_ok) {
          d512_cu_ok &= ada_ck(cudaMemcpy(ho_gpu.data(), d_fo, ho_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h d_fo");
        }
      }
      float max_diff = 0.0f;
      for (size_t i = 0; i < ho_cpu.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(ho_cpu[i] - ho_gpu[i]));
      }
      const auto st_d512 = eval_vec_match(ho_cpu, ho_gpu);
      const bool ok_d512 = d512_cu_ok && (max_diff < 5e-3f) && vec_match_ok(st_d512, 0.9999, 1e-2);
      if (!ok_d512 && d512_cu_ok) ++failures;
      std::printf(" [%s] FlashPrefill m16n8k16 D=512 (M=%d, GQA=%d, INT8-KV, softcap=30): max_diff=%.2e, cos=%.7f, relL2=%.2e\n",
                  ok_d512 ? "PASS" : "FAIL", fM, gqa, max_diff, st_d512.cos, st_d512.rel_l2);
      if (d_fq) (void)cudaFree(d_fq);
      if (d_fo) (void)cudaFree(d_fo);
      if (d_fk) (void)cudaFree(d_fk);
      if (d_fv) (void)cudaFree(d_fv);
      if (d_fks) (void)cudaFree(d_fks);
      if (d_fvs) (void)cudaFree(d_fvs);
    }

    // 6) Verify Ada `k_nvfp4_sp_m1_2st_sm89` (2-ST/warp 64 rows/CTA, S=1 & S=4 Split-K, aligned N=192 & tail N=133)
    //    + bit-exact fused `k_postnorm_res_rmsnorm_f16` / `k_rmsnorm_rows(..., y_f16)` / `k_glu_activate(..., y_f16)`!
    {
      const int n_cases[2] = {192, 133};
      const int m1K = 512;
      bool ok_m1_2st = true;
      double worst_cos = 1.0;
      float worst_sk = 0.0f;
      std::vector<float> hx_f32(static_cast<size_t>(m1K));
      std::vector<__half> hx_f16(static_cast<size_t>(m1K));
      for (int k = 0; k < m1K; ++k) {
        hx_f32[static_cast<size_t>(k)] = 0.35f * std::sin(0.031f * static_cast<float>(k + 1));
        hx_f16[static_cast<size_t>(k)] = __float2half_rn(hx_f32[static_cast<size_t>(k)]);
        hx_f32[static_cast<size_t>(k)] = __half2float(hx_f16[static_cast<size_t>(k)]);
      }
      __half* d_m1x = nullptr;
      bool m1_cu_ok = ada_ck(cudaMalloc(&d_m1x, hx_f16.size() * sizeof(__half)), "malloc d_m1x");
      if (m1_cu_ok) {
        m1_cu_ok &= ada_ck(cudaMemcpy(d_m1x, hx_f16.data(), hx_f16.size() * sizeof(__half), cudaMemcpyHostToDevice), "h2d d_m1x");
      }
      const uint32_t nv_tp = static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
      const size_t nv_rb = vx::quant::row_bytes(nv_tp, m1K);

      for (int m1N : n_cases) {
        if (!m1_cu_ok) { ok_m1_2st = false; break; }
        std::vector<uint8_t> w_can(static_cast<size_t>(m1N) * nv_rb);
        const int nb64 = m1K / 64;
        for (int r = 0; r < m1N; ++r) {
          for (int b = 0; b < nb64; ++b) {
            uint8_t* blk = w_can.data() + static_cast<size_t>(r) * nv_rb + static_cast<size_t>(b) * 36;
            for (int sb = 0; sb < 4; ++sb) blk[sb] = static_cast<uint8_t>(0x30u + ((r + b + sb) & 0x1Fu));
            for (int i = 0; i < 32; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
          }
        }
        std::vector<float> y_ref(static_cast<size_t>(m1N), 0.0f);
        std::vector<float> row_deq(static_cast<size_t>(m1K));
        for (int r = 0; r < m1N; ++r) {
          vx::quant::dequant_row_scaled(nv_tp, w_can.data() + static_cast<size_t>(r) * nv_rb, m1K, 1.0f, row_deq.data());
          double acc = 0.0;
          for (int k = 0; k < m1K; ++k) acc += static_cast<double>(row_deq[static_cast<size_t>(k)]) * hx_f32[static_cast<size_t>(k)];
          y_ref[static_cast<size_t>(r)] = static_cast<float>(acc);
        }
        std::vector<uint8_t> w_sp(w_can.size(), 0u);
        const std::pair<const uint8_t*, int> seg{w_can.data(), m1N};
        kern::nvfp4_gpu::pack_nvfp4_concat_sp(std::span<const std::pair<const uint8_t*, int>>(&seg, 1),
                                              nv_rb, w_sp.data(), nb64);
        uint8_t* d_wsp = nullptr;
        float *d_y1 = nullptr, *d_y4 = nullptr, *d_ws = nullptr;
        unsigned int* d_cnt = nullptr;
        const size_t cnt_bytes = static_cast<size_t>((m1N + 15) / 16) * sizeof(unsigned int);
        m1_cu_ok &= ada_ck(cudaMalloc(&d_wsp, w_sp.size() + 64), "malloc d_wsp");
        m1_cu_ok &= ada_ck(cudaMalloc(&d_y1, static_cast<size_t>(m1N) * sizeof(float)), "malloc d_y1");
        m1_cu_ok &= ada_ck(cudaMalloc(&d_y4, static_cast<size_t>(m1N) * sizeof(float)), "malloc d_y4");
        m1_cu_ok &= ada_ck(cudaMalloc(&d_ws, 4ull * static_cast<size_t>(m1N) * sizeof(float)), "malloc d_ws");
        m1_cu_ok &= ada_ck(cudaMalloc(&d_cnt, cnt_bytes), "malloc d_cnt");
        if (m1_cu_ok) {
          m1_cu_ok &= ada_ck(cudaMemset(d_cnt, 0, cnt_bytes), "memset d_cnt 2st");
          m1_cu_ok &= ada_ck(cudaMemcpy(d_wsp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice), "h2d d_wsp");
        }
        if (m1_cu_ok) {
          vx::arch::ada::launch_ada_nvfp4_sp_m1_2st_sm89<kern::gpu::OutSeg4>(
              nullptr, d_wsp, m1N, m1K, d_m1x, kern::gpu::OutSeg4::single(d_y1, m1N, m1N), false, 1, nullptr, nullptr);
          vx::arch::ada::launch_ada_nvfp4_sp_m1_2st_sm89<kern::gpu::OutSeg4>(
              nullptr, d_wsp, m1N, m1K, d_m1x, kern::gpu::OutSeg4::single(d_y4, m1N, m1N), false, 4, d_ws, d_cnt);
          m1_cu_ok &= ada_ck(cudaGetLastError(), "m1_2st launch");
          m1_cu_ok &= ada_ck(cudaDeviceSynchronize(), "m1_2st sync");
        }
        std::vector<float> hy1(static_cast<size_t>(m1N), 0.0f), hy4(static_cast<size_t>(m1N), 0.0f);
        if (m1_cu_ok) {
          m1_cu_ok &= ada_ck(cudaMemcpy(hy1.data(), d_y1, hy1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hy1 2st");
          m1_cu_ok &= ada_ck(cudaMemcpy(hy4.data(), d_y4, hy4.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hy4 2st");
        }
        if (m1_cu_ok) {
          const auto st1 = eval_vec_match(y_ref, hy1);
          const auto st4 = eval_vec_match(y_ref, hy4);
          float sk_diff = 0.0f;
          bool sk_fin = true;
          for (int r = 0; r < m1N; ++r) {
            const float v1 = hy1[static_cast<size_t>(r)], v4 = hy4[static_cast<size_t>(r)];
            if (!std::isfinite(v1) || !std::isfinite(v4)) { sk_fin = false; break; }
            sk_diff = std::max(sk_diff, std::fabs(v1 - v4));
          }
          worst_cos = std::min({worst_cos, st1.cos, st4.cos});
          worst_sk = std::max(worst_sk, sk_diff);
          if (!sk_fin || !vec_match_ok(st1, 0.99995, 5e-3) || !vec_match_ok(st4, 0.99995, 5e-3) || sk_diff > 1e-3f) {
            ok_m1_2st = false;
          }
        } else {
          ok_m1_2st = false;
        }

        // Also verify high-occupancy 16-row/CTA M=1 NVFP4-SP kernel (S=1 & S=4, aligned & tail) with fresh host buffers!
        if (m1_cu_ok) {
          m1_cu_ok &= ada_ck(cudaMemset(d_cnt, 0, cnt_bytes), "memset d_cnt 16r");
          m1_cu_ok &= ada_ck(cudaMemset(d_y1, 0, static_cast<size_t>(m1N) * sizeof(float)), "memset d_y1 16r");
          m1_cu_ok &= ada_ck(cudaMemset(d_y4, 0, static_cast<size_t>(m1N) * sizeof(float)), "memset d_y4 16r");
        }
        if (m1_cu_ok) {
          vx::arch::ada::launch_ada_nvfp4_sp_m1_16r_sm89<kern::gpu::OutSeg4>(
              nullptr, d_wsp, m1N, m1K, d_m1x, kern::gpu::OutSeg4::single(d_y1, m1N, m1N), false, 1, nullptr, nullptr);
          vx::arch::ada::launch_ada_nvfp4_sp_m1_16r_sm89<kern::gpu::OutSeg4>(
              nullptr, d_wsp, m1N, m1K, d_m1x, kern::gpu::OutSeg4::single(d_y4, m1N, m1N), false, 4, d_ws, d_cnt);
          m1_cu_ok &= ada_ck(cudaGetLastError(), "m1_16r launch");
          m1_cu_ok &= ada_ck(cudaDeviceSynchronize(), "m1_16r sync");
        }
        std::vector<float> hy16_1(static_cast<size_t>(m1N), 0.0f), hy16_4(static_cast<size_t>(m1N), 0.0f);
        if (m1_cu_ok) {
          m1_cu_ok &= ada_ck(cudaMemcpy(hy16_1.data(), d_y1, hy16_1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hy1 16r");
          m1_cu_ok &= ada_ck(cudaMemcpy(hy16_4.data(), d_y4, hy16_4.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hy4 16r");
        }
        if (m1_cu_ok) {
          const auto st16_1 = eval_vec_match(y_ref, hy16_1);
          const auto st16_4 = eval_vec_match(y_ref, hy16_4);
          float sk16_diff = 0.0f;
          bool sk16_fin = true;
          for (int r = 0; r < m1N; ++r) {
            const float v1 = hy16_1[static_cast<size_t>(r)], v4 = hy16_4[static_cast<size_t>(r)];
            if (!std::isfinite(v1) || !std::isfinite(v4)) { sk16_fin = false; break; }
            sk16_diff = std::max(sk16_diff, std::fabs(v1 - v4));
          }
          worst_cos = std::min({worst_cos, st16_1.cos, st16_4.cos});
          worst_sk = std::max(worst_sk, sk16_diff);
          if (!sk16_fin || !vec_match_ok(st16_1, 0.99995, 5e-3) || !vec_match_ok(st16_4, 0.99995, 5e-3) || sk16_diff > 1e-3f) {
            ok_m1_2st = false;
          }
        } else {
          ok_m1_2st = false;
        }
        if (d_wsp) (void)cudaFree(d_wsp);
        if (d_y1) (void)cudaFree(d_y1);
        if (d_y4) (void)cudaFree(d_y4);
        if (d_ws) (void)cudaFree(d_ws);
        if (d_cnt) (void)cudaFree(d_cnt);
      }
      if (d_m1x) (void)cudaFree(d_m1x);
      ok_m1_2st = ok_m1_2st && m1_cu_ok;
      if (!ok_m1_2st && m1_cu_ok) ++failures;
      std::printf(" [%s] Ada NVFP4-SP M=1 2-ST & 16-row (N=192 & tail N=133, S=1 & S=4): min_cos=%.7f, max_sk_diff=%.2e\n",
                  ok_m1_2st ? "PASS" : "FAIL", worst_cos, worst_sk);

      // Verify fused `k_postnorm_res_rmsnorm_f16` matches separate `k_sublayer_postnorm_residual` + `k_rmsnorm_rows` + cast!
      const int fD = 512, fRows = 4;
      std::vector<float> h_res(static_cast<size_t>(fRows) * fD), h_sub(static_cast<size_t>(fRows) * fD);
      std::vector<float> h_pw(static_cast<size_t>(fD)), h_nw(static_cast<size_t>(fD));
      const float h_sc = 0.875f;
      for (size_t i = 0; i < h_res.size(); ++i) {
        h_res[i] = 0.7f * std::sin(0.017f * static_cast<float>(i + 1));
        h_sub[i] = 0.5f * std::cos(0.023f * static_cast<float>(i + 3));
      }
      for (int i = 0; i < fD; ++i) {
        h_pw[static_cast<size_t>(i)] = 0.1f * std::sin(0.011f * static_cast<float>(i));
        h_nw[static_cast<size_t>(i)] = 0.1f * std::cos(0.013f * static_cast<float>(i));
      }
      float *d_r_ref = nullptr, *d_r_fus = nullptr, *d_sub = nullptr, *d_pw = nullptr, *d_nw = nullptr, *d_sc = nullptr;
      float *d_y_ref = nullptr, *d_y_fus = nullptr;
      __half *d_h_ref = nullptr, *d_h_fus = nullptr;
      bool fus_cu_ok = true;
      fus_cu_ok &= ada_ck(cudaMalloc(&d_r_ref, h_res.size() * sizeof(float)), "malloc d_r_ref");
      fus_cu_ok &= ada_ck(cudaMalloc(&d_r_fus, h_res.size() * sizeof(float)), "malloc d_r_fus");
      fus_cu_ok &= ada_ck(cudaMalloc(&d_sub, h_sub.size() * sizeof(float)), "malloc d_sub");
      fus_cu_ok &= ada_ck(cudaMalloc(&d_pw, h_pw.size() * sizeof(float)), "malloc d_pw");
      fus_cu_ok &= ada_ck(cudaMalloc(&d_nw, h_nw.size() * sizeof(float)), "malloc d_nw");
      fus_cu_ok &= ada_ck(cudaMalloc(&d_sc, sizeof(float)), "malloc d_sc");
      fus_cu_ok &= ada_ck(cudaMalloc(&d_y_ref, h_res.size() * sizeof(float)), "malloc d_y_ref");
      fus_cu_ok &= ada_ck(cudaMalloc(&d_y_fus, h_res.size() * sizeof(float)), "malloc d_y_fus");
      fus_cu_ok &= ada_ck(cudaMalloc(&d_h_ref, h_res.size() * sizeof(__half)), "malloc d_h_ref");
      fus_cu_ok &= ada_ck(cudaMalloc(&d_h_fus, h_res.size() * sizeof(__half)), "malloc d_h_fus");
      if (fus_cu_ok) {
        fus_cu_ok &= ada_ck(cudaMemcpy(d_r_ref, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d d_r_ref");
        fus_cu_ok &= ada_ck(cudaMemcpy(d_r_fus, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d d_r_fus");
        fus_cu_ok &= ada_ck(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d d_sub");
        fus_cu_ok &= ada_ck(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d d_pw");
        fus_cu_ok &= ada_ck(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d d_nw");
        fus_cu_ok &= ada_ck(cudaMemcpy(d_sc, &h_sc, sizeof(float), cudaMemcpyHostToDevice), "h2d d_sc");
      }
      if (fus_cu_ok) {
        kern::gpu::k_sublayer_postnorm_residual<<<fRows, 256>>>(
            d_r_ref, fD, d_sub, fD, nullptr, 0, d_pw, d_sc, fD, 1e-6f, true);
        kern::gpu::k_rmsnorm_rows<<<fRows, 256>>>(
            d_r_ref, fD, d_nw, fD, 1e-6f, true, d_y_ref, fD, nullptr, 0, d_h_ref);
        kern::gpu::k_postnorm_res_rmsnorm_f16<<<fRows, 256>>>(
            d_r_fus, fD, d_sub, fD, nullptr, 0, d_pw, d_sc, d_nw, fD, 1e-6f, 1e-6f, true, d_y_fus, fD, d_h_fus);
        fus_cu_ok &= ada_ck(cudaGetLastError(), "postnorm_res_rmsnorm_f16 launch");
        fus_cu_ok &= ada_ck(cudaDeviceSynchronize(), "postnorm_res_rmsnorm_f16 sync");
      }
      std::vector<float> hr1(h_res.size(), 0.0f), hr2(h_res.size(), 0.0f), hy1(h_res.size(), 0.0f), hy2(h_res.size(), 0.0f);
      std::vector<__half> hh1(h_res.size()), hh2(h_res.size());
      if (fus_cu_ok) {
        fus_cu_ok &= ada_ck(cudaMemcpy(hr1.data(), d_r_ref, hr1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hr1");
        fus_cu_ok &= ada_ck(cudaMemcpy(hr2.data(), d_r_fus, hr2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hr2");
        fus_cu_ok &= ada_ck(cudaMemcpy(hy1.data(), d_y_ref, hy1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hy1");
        fus_cu_ok &= ada_ck(cudaMemcpy(hy2.data(), d_y_fus, hy2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hy2");
        fus_cu_ok &= ada_ck(cudaMemcpy(hh1.data(), d_h_ref, hh1.size() * sizeof(__half), cudaMemcpyDeviceToHost), "d2h hh1");
        fus_cu_ok &= ada_ck(cudaMemcpy(hh2.data(), d_h_fus, hh2.size() * sizeof(__half), cudaMemcpyDeviceToHost), "d2h hh2");
      }
      float max_rd = 0.0f, max_yd = 0.0f, max_hd = 0.0f;
      bool fus_finite = true;
      if (fus_cu_ok) {
        for (size_t i = 0; i < h_res.size(); ++i) {
          const float h1f = __half2float(hh1[i]), h2f = __half2float(hh2[i]);
          if (!std::isfinite(hr1[i]) || !std::isfinite(hr2[i]) ||
              !std::isfinite(hy1[i]) || !std::isfinite(hy2[i]) ||
              !std::isfinite(h1f) || !std::isfinite(h2f)) {
            fus_finite = false;
            break;
          }
          max_rd = std::max(max_rd, std::fabs(hr1[i] - hr2[i]));
          max_yd = std::max(max_yd, std::fabs(hy1[i] - hy2[i]));
          max_hd = std::max(max_hd, std::fabs(h1f - h2f));
        }
      }
      const bool ok_fus = fus_cu_ok && fus_finite && (max_rd < 1e-6f) && (max_yd < 1e-6f) && (max_hd == 0.0f);
      if (!ok_fus && fus_cu_ok) ++failures;
      std::printf(" [%s] Fused PostNorm+Res+RMSNorm+FP16 (M=%d, D=%d): res_diff=%.1e, y_diff=%.1e, f16_diff=%.1e\n",
                  ok_fus ? "PASS" : "FAIL", fRows, fD, max_rd, max_yd, max_hd);
      if (d_r_ref) (void)cudaFree(d_r_ref);
      if (d_r_fus) (void)cudaFree(d_r_fus);
      if (d_sub) (void)cudaFree(d_sub);
      if (d_pw) (void)cudaFree(d_pw);
      if (d_nw) (void)cudaFree(d_nw);
      if (d_sc) (void)cudaFree(d_sc);
      if (d_y_ref) (void)cudaFree(d_y_ref);
      if (d_y_fus) (void)cudaFree(d_y_fus);
      if (d_h_ref) (void)cudaFree(d_h_ref);
      if (d_h_fus) (void)cudaFree(d_h_fus);
    }

    (void)cudaFree(d_ax); (void)cudaFree(d_axrot); (void)cudaFree(d_axq);
    (void)cudaFree(d_ay1); (void)cudaFree(d_ay4); (void)cudaFree(d_ay16);
    (void)cudaFree(d_ay64); (void)cudaFree(d_ayex);
  }

  // ---- Suite 9: Multi-Model Ampere sm_86 Extreme Optimization Suite (Gemma 4 D256/D512, Qwen3-32B, Llama-3.3-70B) ----
  {
    std::printf("\n--- Suite 9: Multi-Model Ampere sm_86 Kernels (Gemma 4 31B/12B, Qwen3-32B, Llama-3.3-70B) ---\n");
    std::mt19937 rng9(90210);
    std::uniform_real_distribution<float> u_f(-1.2f, 1.2f);
    std::uniform_real_distribution<float> u_w(0.5f, 1.5f);

    auto fwht_cpu = [](std::vector<float>& v, int b) {
      const float inv_s = 1.0f / std::sqrt(static_cast<float>(b));
      for (size_t off = 0; off < v.size(); off += static_cast<size_t>(b)) {
        for (int len = 1; len < b; len <<= 1) {
          for (int i = 0; i < b; i += len << 1) {
            for (int j = 0; j < len; ++j) {
              const float a = v[off + static_cast<size_t>(i + j)];
              const float c = v[off + static_cast<size_t>(i + j + len)];
              v[off + static_cast<size_t>(i + j)] = a + c;
              v[off + static_cast<size_t>(i + j + len)] = a - c;
            }
          }
        }
        for (int i = 0; i < b; ++i) v[off + static_cast<size_t>(i)] *= inv_s;
      }
    };
    auto ref_rot_a8 = [&](const std::vector<float>& x, const std::vector<uint32_t>& signs,
                          int R, int K, int rot_in,
                          std::vector<int8_t>& out_i8, std::vector<float>& out_sc, std::vector<int32_t>& out_sum) {
      out_i8.assign(static_cast<size_t>(R) * K, 0);
      out_sc.assign(static_cast<size_t>(R), 0.0f);
      out_sum.assign(static_cast<size_t>(R), 0);
      for (int r = 0; r < R; ++r) {
        std::vector<float> row(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
          float v = x[static_cast<size_t>(r) * K + k];
          if (!signs.empty() && ((signs[static_cast<size_t>(k >> 5)] >> (k & 31)) & 1u)) v = -v;
          row[static_cast<size_t>(k)] = v;
        }
        fwht_cpu(row, rot_in);
        float amax = 0.0f;
        for (float v : row) amax = std::max(amax, std::fabs(v));
        amax = std::max(amax, 1e-8f);
        const float inv = 127.0f / amax;
        int32_t sm = 0;
        for (int k = 0; k < K; ++k) {
          const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(row[static_cast<size_t>(k)] * inv))));
          out_i8[static_cast<size_t>(r) * K + k] = static_cast<int8_t>(q);
          sm += q;
        }
        out_sc[static_cast<size_t>(r)] = amax / 127.0f;
        out_sum[static_cast<size_t>(r)] = sm;
      }
    };

    // 9a) Gemma 4 Zero-SMEM QKV-Prep (d256_vnorm & d512_keqv_pRoPE, INT8 KV) vs generic k_qkv_prep_and_cache_write
    for (int is_d512 : {0, 1}) {
      const int D = is_d512 ? 512 : 256;
      const int M = 16;
      const int n_h = is_d512 ? 16 : 32;
      const int n_hkv = is_d512 ? 2 : 8;
      const int q_dim = n_h * D;
      const int kv_dim = n_hkv * D;
      const int rope_dim = is_d512 ? 128 : 256;
      const float rope_base = is_d512 ? 1000000.0f : 10000.0f;
      const bool rope_prop = (is_d512 != 0);
      const bool k_eq_v = (is_d512 != 0);
      const int kv_cap = 64;

      std::vector<float> h_q(static_cast<size_t>(M) * q_dim), h_k(static_cast<size_t>(M) * kv_dim),
          h_v(static_cast<size_t>(M) * kv_dim), h_qn(static_cast<size_t>(D)), h_kn(static_cast<size_t>(D));
      for (float& v : h_q) v = u_f(rng9);
      for (float& v : h_k) v = u_f(rng9);
      for (float& v : h_v) v = u_f(rng9);
      for (float& v : h_qn) v = u_w(rng9) - 0.5f;
      for (float& v : h_kn) v = u_w(rng9) - 0.5f;
      std::vector<int32_t> h_pos(M);
      for (int m = 0; m < M; ++m) h_pos[static_cast<size_t>(m)] = 10 + m;

      float *dp_qf = nullptr, *dp_qg = nullptr, *dp_k = nullptr, *dp_v = nullptr, *dp_qn = nullptr, *dp_kn = nullptr;
      int32_t* dp_pos = nullptr;
      int8_t *dp_kf = nullptr, *dp_vf = nullptr, *dp_kg = nullptr, *dp_vg = nullptr;
      __half *dp_ksf = nullptr, *dp_vsf = nullptr, *dp_ksg = nullptr, *dp_vsg = nullptr;
      const size_t kv_sz = static_cast<size_t>(kv_cap) * kv_dim;
      const size_t sc_sz = static_cast<size_t>(kv_cap) * n_hkv;
      cudaMalloc(&dp_qf, h_q.size() * sizeof(float)); cudaMalloc(&dp_qg, h_q.size() * sizeof(float));
      cudaMalloc(&dp_k, h_k.size() * sizeof(float));  cudaMalloc(&dp_v, h_v.size() * sizeof(float));
      cudaMalloc(&dp_qn, h_qn.size() * sizeof(float)); cudaMalloc(&dp_kn, h_kn.size() * sizeof(float));
      cudaMalloc(&dp_pos, h_pos.size() * sizeof(int32_t));
      cudaMalloc(&dp_kf, kv_sz); cudaMalloc(&dp_vf, kv_sz); cudaMalloc(&dp_kg, kv_sz); cudaMalloc(&dp_vg, kv_sz);
      cudaMalloc(&dp_ksf, sc_sz * sizeof(__half)); cudaMalloc(&dp_vsf, sc_sz * sizeof(__half));
      cudaMalloc(&dp_ksg, sc_sz * sizeof(__half)); cudaMalloc(&dp_vsg, sc_sz * sizeof(__half));
      cudaMemcpy(dp_qf, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_qg, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_qn, h_qn.data(), h_qn.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_kn, h_kn.data(), h_kn.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      cudaMemset(dp_kf, 0, kv_sz); cudaMemset(dp_vf, 0, kv_sz); cudaMemset(dp_kg, 0, kv_sz); cudaMemset(dp_vg, 0, kv_sz);
      cudaMemset(dp_ksf, 0, sc_sz * sizeof(__half)); cudaMemset(dp_vsf, 0, sc_sz * sizeof(__half));
      cudaMemset(dp_ksg, 0, sc_sz * sizeof(__half)); cudaMemset(dp_vsg, 0, sc_sz * sizeof(__half));

      const int pgrid = (M * (n_h + n_hkv) + 7) / 8;
      kern::gpu::launch_qkv_prep_and_cache_write<true>(
          nullptr, pgrid, dp_qf, dp_k, k_eq_v ? nullptr : dp_v,
          nullptr, nullptr, nullptr, dp_qn, dp_kn,
          M, n_h, n_hkv, D, rope_dim, rope_base, true, rope_prop, 1e-6f, true,
          k_eq_v, true, false, kv_cap, dp_pos, nullptr, dp_kf, dp_vf, dp_ksf, dp_vsf);
      kern::gpu::k_qkv_prep_and_cache_write<true><<<pgrid, 256>>>(
          dp_qg, dp_k, k_eq_v ? nullptr : dp_v,
          nullptr, nullptr, nullptr, dp_qn, dp_kn,
          M, n_h, n_hkv, D, rope_dim, rope_base, true, rope_prop, 1e-6f, true,
          k_eq_v, true, false, kv_cap, dp_pos, nullptr, dp_kg, dp_vg, dp_ksg, dp_vsg);
      cudaDeviceSynchronize();

      std::vector<float> qf(h_q.size()), qg(h_q.size());
      std::vector<int8_t> kf(kv_sz), vf(kv_sz), kg(kv_sz), vg(kv_sz);
      cudaMemcpy(qf.data(), dp_qf, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(qg.data(), dp_qg, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(kf.data(), dp_kf, kv_sz, cudaMemcpyDeviceToHost);
      cudaMemcpy(vf.data(), dp_vf, kv_sz, cudaMemcpyDeviceToHost);
      cudaMemcpy(kg.data(), dp_kg, kv_sz, cudaMemcpyDeviceToHost);
      cudaMemcpy(vg.data(), dp_vg, kv_sz, cudaMemcpyDeviceToHost);

      float max_qe = 0.0f;
      for (size_t i = 0; i < qf.size(); ++i) max_qe = std::max(max_qe, std::fabs(qf[i] - qg[i]));
      int max_kd = 0, max_vd = 0, kv_diff_cnt = 0;
      for (size_t i = 0; i < kv_sz; ++i) {
        max_kd = std::max(max_kd, std::abs(static_cast<int>(kf[i]) - static_cast<int>(kg[i])));
        max_vd = std::max(max_vd, std::abs(static_cast<int>(vf[i]) - static_cast<int>(vg[i])));
        if (kf[i] != vf[i]) ++kv_diff_cnt;
      }
      const bool ok_prep = (max_qe < 2e-5f) && (max_kd <= 1) && (max_vd <= 1) && (kv_diff_cnt > 0);
      if (!ok_prep) ++failures;
      std::printf(" [%s] Gemma4 Zero-SMEM QKV-Prep (%s, INT8-KV): q_err=%.2e | k_diff=%d | v_diff=%d | K!=V=%s\n",
                  ok_prep ? "PASS" : "FAIL", is_d512 ? "d512_keqv_pRoPE" : "d256_vnorm",
                  max_qe, max_kd, max_vd, (kv_diff_cnt > 0) ? "OK" : "ALIAS_BUG");

      cudaFree(dp_qf); cudaFree(dp_qg); cudaFree(dp_k); cudaFree(dp_v); cudaFree(dp_qn); cudaFree(dp_kn);
      cudaFree(dp_pos); cudaFree(dp_kf); cudaFree(dp_vf); cudaFree(dp_kg); cudaFree(dp_vg);
      cudaFree(dp_ksf); cudaFree(dp_vsf); cudaFree(dp_ksg); cudaFree(dp_vsg);
    }

    // 9b & 9c & 9d) Gemma 4 Ampere sm_86 FlashPrefill + Split-KV SpecDecode + Batched Continuous Batching (D=256 & D=512)
    for (int is_d512 : {0, 1}) {
      const int D = is_d512 ? 512 : 256;
      const int n_h = is_d512 ? 16 : 32;
      const int n_hkv = is_d512 ? 2 : 8;
      const int prefix = 1024;
      const int M_pf = 128;
      const int kv_tot = prefix + M_pf + 64;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      const float softcap = is_d512 ? 30.0f : 0.0f;
      const bool is_swa = !is_d512;
      const int swa_w = is_swa ? 512 : 0;
      const int ring_cap = is_swa ? 576 : kv_tot;

      std::vector<float> h_q(static_cast<size_t>(M_pf) * n_h * D);
      std::vector<int8_t> h_k(static_cast<size_t>(ring_cap) * n_hkv * D), h_v(static_cast<size_t>(ring_cap) * n_hkv * D);
      std::vector<__half> h_ks(static_cast<size_t>(ring_cap) * n_hkv), h_vs(static_cast<size_t>(ring_cap) * n_hkv);
      for (float& v : h_q) v = u_f(rng9);
      for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = static_cast<int8_t>((static_cast<int>(rng9()) % 201) - 100);
        h_v[i] = static_cast<int8_t>((static_cast<int>(rng9()) % 201) - 100);
      }
      for (size_t i = 0; i < h_ks.size(); ++i) {
        h_ks[i] = __float2half_rn(0.008f + 0.004f * u_w(rng9));
        h_vs[i] = __float2half_rn(0.008f + 0.004f * u_w(rng9));
      }
      std::vector<int32_t> h_pos(M_pf);
      for (int m = 0; m < M_pf; ++m) h_pos[static_cast<size_t>(m)] = prefix + m;

      float *d_q = nullptr, *d_ofast = nullptr, *d_oref = nullptr;
      int8_t *d_k = nullptr, *d_v = nullptr;
      __half *d_ks = nullptr, *d_vs = nullptr;
      int32_t* d_pos = nullptr;
      cudaMalloc(&d_q, h_q.size() * sizeof(float));
      cudaMalloc(&d_ofast, h_q.size() * sizeof(float));
      cudaMalloc(&d_oref, h_q.size() * sizeof(float));
      cudaMalloc(&d_k, h_k.size()); cudaMalloc(&d_v, h_v.size());
      cudaMalloc(&d_ks, h_ks.size() * sizeof(__half)); cudaMalloc(&d_vs, h_vs.size() * sizeof(__half));
      cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t));
      cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(__half), cudaMemcpyHostToDevice);
      cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(__half), cudaMemcpyHostToDevice);
      cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      // 9b) FlashPrefill (M=128, prefix=1024) vs scalar k_flash_tree_attention + timing!
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0); cudaEventCreate(&e1);
      kern::gpu::launch_flash_attention<true>(
          nullptr, d_q, d_k, d_v, M_pf, prefix, n_h, n_hkv, D,
          scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, nullptr, d_ofast, d_ks, d_vs);
      cudaDeviceSynchronize();
      cudaEventRecord(e0);
      for (int it = 0; it < 5; ++it) {
        kern::gpu::launch_flash_attention<true>(
            nullptr, d_q, d_k, d_v, M_pf, prefix, n_h, n_hkv, D,
            scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, nullptr, d_ofast, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_fast = cudaEventSynchronize(e1);
      float ms_pf_fast = 0.0f; cudaEventElapsedTime(&ms_pf_fast, e0, e1); ms_pf_fast /= 5.0f;

      const dim3 ref_pf_grid(static_cast<unsigned>(n_h), static_cast<unsigned>(M_pf));
      cudaEventRecord(e0);
      kern::gpu::k_flash_tree_attention<true><<<ref_pf_grid, 256>>>(
          d_q, d_k, d_v, M_pf, prefix, n_h, n_hkv, D,
          scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, nullptr, d_oref, d_ks, d_vs);
      const cudaError_t err_ref_launch = cudaGetLastError();
      cudaEventRecord(e1);
      const cudaError_t err_ref = cudaEventSynchronize(e1);
      float ms_pf_ref = 0.0f; cudaEventElapsedTime(&ms_pf_ref, e0, e1);

      if (err_fast != cudaSuccess || err_ref_launch != cudaSuccess || err_ref != cudaSuccess) {
        std::printf(" [CUDA-ERR] d=%d fast=%s | ref_launch=%s | ref_sync=%s\n",
                    D, cudaGetErrorString(err_fast), cudaGetErrorString(err_ref_launch), cudaGetErrorString(err_ref));
      }
      std::vector<float> ofast(h_q.size()), oref(h_q.size());
      cudaMemcpy(ofast.data(), d_ofast, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(oref.data(), d_oref, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
      double norm_f = 0.0;
      for (float v : ofast) norm_f += static_cast<double>(v) * v;
      const double cos_pf = cosine_similarity(ofast, oref);
      const bool ok_pf = (err_fast == cudaSuccess) && (err_ref == cudaSuccess) && (norm_f > 1e-6) && (cos_pf > 0.9999);
      if (!ok_pf) ++failures;
      std::printf(" [%s] Gemma4 sm_86 FlashPrefill (%s, M=%d+pfx=%d, INT8-KV): cos=%.7f | %.3f ms vs %.3f ms (%.1fx)\n",
                  ok_pf ? "PASS" : "FAIL", is_d512 ? "d512-Global-Soft30" : "d256-SWA512",
                  M_pf, prefix, cos_pf, ms_pf_fast, ms_pf_ref, ms_pf_ref / std::max(1e-4f, ms_pf_fast));

      // 9c) Split-KV Tensor-Core SpecDecode (M=8 tree, prefix=1024) vs scalar k_flash_tree_attention + timing!
      const int M_sp = 8;
      std::vector<uint32_t> h_tm(M_sp);
      for (int m = 0; m < M_sp; ++m) h_tm[static_cast<size_t>(m)] = (1u << (m + 1)) - 1u;
      uint32_t* d_tm = nullptr;
      cudaMalloc(&d_tm, h_tm.size() * sizeof(uint32_t));
      cudaMemcpy(d_tm, h_tm.data(), h_tm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      kern::gpu::launch_flash_attention<true>(
          nullptr, d_q, d_k, d_v, M_sp, prefix, n_h, n_hkv, D,
          scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, d_tm, d_ofast, d_ks, d_vs);
      cudaDeviceSynchronize();
      cudaEventRecord(e0);
      for (int it = 0; it < 20; ++it) {
        kern::gpu::launch_flash_attention<true>(
            nullptr, d_q, d_k, d_v, M_sp, prefix, n_h, n_hkv, D,
            scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, d_tm, d_ofast, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_sp_f = cudaEventSynchronize(e1);
      float ms_sp_fast = 0.0f; cudaEventElapsedTime(&ms_sp_fast, e0, e1); ms_sp_fast /= 20.0f;

      const dim3 ref_sp_grid(static_cast<unsigned>(n_h), static_cast<unsigned>(M_sp));
      cudaEventRecord(e0);
      for (int it = 0; it < 5; ++it) {
        kern::gpu::k_flash_tree_attention<true><<<ref_sp_grid, 256>>>(
            d_q, d_k, d_v, M_sp, prefix, n_h, n_hkv, D,
            scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, d_tm, d_oref, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_sp_r = cudaEventSynchronize(e1);
      float ms_sp_ref = 0.0f; cudaEventElapsedTime(&ms_sp_ref, e0, e1); ms_sp_ref /= 5.0f;

      std::vector<float> osf(static_cast<size_t>(M_sp) * n_h * D), osr(static_cast<size_t>(M_sp) * n_h * D);
      cudaMemcpy(osf.data(), d_ofast, osf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(osr.data(), d_oref, osr.size() * sizeof(float), cudaMemcpyDeviceToHost);
      double norm_sp = 0.0;
      for (float v : osf) norm_sp += static_cast<double>(v) * v;
      const double cos_sp = cosine_similarity(osf, osr);
      const bool ok_sp = (err_sp_f == cudaSuccess) && (err_sp_r == cudaSuccess) && (norm_sp > 1e-6) && (cos_sp > 0.9999);
      if (!ok_sp) ++failures;
      std::printf(" [%s] Gemma4 sm_86 TC Split-KV SpecDecode (%s, M=%d, pfx=%d): cos=%.7f | %.3f ms vs %.3f ms (%.1fx)\n",
                  ok_sp ? "PASS" : "FAIL", is_d512 ? "d512-Global" : "d256-SWA",
                  M_sp, prefix, cos_sp, ms_sp_fast, ms_sp_ref, ms_sp_ref / std::max(1e-4f, ms_sp_fast));

      // 9d) Multi-Request Continuous Batching (C=8, tok/seq=4 => total_M=32) vs k_flash_batch_generic + timing!
      const int n_seqs = 8;
      const int tok_per_seq = 4;
      const int tot_b = n_seqs * tok_per_seq;
      const int slot_stride = is_swa ? 72 : 128;  // 8 * 72 = 576 <= ring_cap!
      const int b_pfx = is_swa ? 48 : 96;
      std::vector<kern::gpu::BatchSeqDesc> h_seqs(n_seqs);
      std::vector<int32_t> h_tsid(tot_b), h_bpos(tot_b), h_bslots(tot_b);
      for (int s = 0; s < n_seqs; ++s) {
        h_seqs[static_cast<size_t>(s)] = {s * tok_per_seq, tok_per_seq, s * slot_stride, b_pfx};
        for (int j = 0; j < tok_per_seq; ++j) {
          const int m = s * tok_per_seq + j;
          h_tsid[static_cast<size_t>(m)] = s;
          h_bpos[static_cast<size_t>(m)] = b_pfx + j;
          h_bslots[static_cast<size_t>(m)] = s * slot_stride + b_pfx + j;
        }
      }
      kern::gpu::BatchSeqDesc* d_seqs = nullptr;
      int32_t *d_tsid = nullptr, *d_bpos = nullptr, *d_bslots = nullptr;
      cudaMalloc(&d_seqs, h_seqs.size() * sizeof(kern::gpu::BatchSeqDesc));
      cudaMalloc(&d_tsid, h_tsid.size() * sizeof(int32_t));
      cudaMalloc(&d_bpos, h_bpos.size() * sizeof(int32_t));
      cudaMalloc(&d_bslots, h_bslots.size() * sizeof(int32_t));
      cudaMemcpy(d_seqs, h_seqs.data(), h_seqs.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      cudaMemcpy(d_tsid, h_tsid.data(), h_tsid.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      cudaMemcpy(d_bpos, h_bpos.data(), h_bpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      cudaMemcpy(d_bslots, h_bslots.data(), h_bslots.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      kern::gpu::launch_flash_attention_batch<true>(
          nullptr, d_q, d_k, d_v, tot_b, d_seqs, d_tsid, n_seqs, tok_per_seq, b_pfx,
          n_h, n_hkv, D, scale, softcap, is_swa, swa_w, slot_stride,
          d_bpos, d_bslots, nullptr, d_ofast, d_ks, d_vs);
      cudaDeviceSynchronize();
      cudaEventRecord(e0);
      for (int it = 0; it < 20; ++it) {
        kern::gpu::launch_flash_attention_batch<true>(
            nullptr, d_q, d_k, d_v, tot_b, d_seqs, d_tsid, n_seqs, tok_per_seq, b_pfx,
            n_h, n_hkv, D, scale, softcap, is_swa, swa_w, slot_stride,
            d_bpos, d_bslots, nullptr, d_ofast, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_bf = cudaEventSynchronize(e1);
      float ms_bf = 0.0f; cudaEventElapsedTime(&ms_bf, e0, e1); ms_bf /= 20.0f;

      const dim3 ref_b_grid(static_cast<unsigned>(n_h), static_cast<unsigned>(tot_b));
      cudaEventRecord(e0);
      for (int it = 0; it < 5; ++it) {
        kern::gpu::k_flash_batch_generic<true><<<ref_b_grid, 256>>>(
            d_q, d_k, d_v, d_seqs, d_tsid, n_h, n_hkv, D,
            scale, softcap, is_swa, swa_w, slot_stride, d_bpos, d_bslots, nullptr, d_oref, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_br = cudaEventSynchronize(e1);
      float ms_br = 0.0f; cudaEventElapsedTime(&ms_br, e0, e1); ms_br /= 5.0f;

      std::vector<float> obf(static_cast<size_t>(tot_b) * n_h * D), obr(static_cast<size_t>(tot_b) * n_h * D);
      cudaMemcpy(obf.data(), d_ofast, obf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(obr.data(), d_oref, obr.size() * sizeof(float), cudaMemcpyDeviceToHost);
      double norm_b = 0.0;
      for (float v : obf) norm_b += static_cast<double>(v) * v;
      const double cos_b = cosine_similarity(obf, obr);
      const bool ok_b = (err_bf == cudaSuccess) && (err_br == cudaSuccess) && (norm_b > 1e-6) && (cos_b > 0.9999);
      if (!ok_b) ++failures;
      std::printf(" [%s] Gemma4 sm_86 TC Batched Decode (%s, C=%dx%d): cos=%.7f | %.3f ms vs %.3f ms (%.1fx)\n",
                  ok_b ? "PASS" : "FAIL", is_d512 ? "d512-Global" : "d256-SWA",
                  n_seqs, tok_per_seq, cos_b, ms_bf, ms_br, ms_br / std::max(1e-4f, ms_bf));

      cudaFree(d_seqs); cudaFree(d_tsid); cudaFree(d_bpos); cudaFree(d_bslots);
      cudaFree(d_tm); cudaFree(d_q); cudaFree(d_ofast); cudaFree(d_oref);
      cudaFree(d_k); cudaFree(d_v); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_pos);
      cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    // 9f.1) FITQ 1.0 Zero-SMEM `rot_in == 256` 4-Norm PostNorm+Res+NextRMSNorm+FWHT-256+A8 (Gemma 4 31B K=5376 & 12B K=3840!)
    for (int K : {3840, 5376}) {
      const int R = 8;
      std::vector<float> h_x(static_cast<size_t>(R) * K), h_pa(static_cast<size_t>(R) * K),
          h_pw(static_cast<size_t>(K)), h_nw(static_cast<size_t>(K));
      for (float& v : h_x) v = u_f(rng9);
      for (float& v : h_pa) v = u_f(rng9);
      for (float& v : h_pw) v = u_f(rng9) * 0.25f;
      for (float& v : h_nw) v = u_f(rng9) * 0.25f;
      const float l_scalar = 0.875f;
      std::vector<uint32_t> h_signs(static_cast<size_t>(K >> 5));
      for (uint32_t& sw : h_signs) sw = rng9();

      // Exact CPU reference for 4-Norm Gemma 4 update + Next Pre-RMSNorm + FWHT-256 + A8
      std::vector<float> ref_x = h_x;
      std::vector<float> ref_next_in(static_cast<size_t>(R) * K);
      for (int r = 0; r < R; ++r) {
        double sq_p = 0.0;
        for (int k = 0; k < K; ++k) {
          const double v = h_pa[static_cast<size_t>(r) * K + k];
          sq_p += v * v;
        }
        const float inv_p = 1.0f / std::sqrt(static_cast<float>(sq_p / K) + 1e-6f);
        double sq_x = 0.0;
        for (int k = 0; k < K; ++k) {
          const float upd = (ref_x[static_cast<size_t>(r) * K + k] +
                             h_pa[static_cast<size_t>(r) * K + k] * inv_p * (1.0f + h_pw[static_cast<size_t>(k)])) *
                            l_scalar;
          ref_x[static_cast<size_t>(r) * K + k] = upd;
          sq_x += static_cast<double>(upd) * upd;
        }
        const float inv_x = 1.0f / std::sqrt(static_cast<float>(sq_x / K) + 1e-6f);
        for (int k = 0; k < K; ++k) {
          ref_next_in[static_cast<size_t>(r) * K + k] =
              ref_x[static_cast<size_t>(r) * K + k] * inv_x * (1.0f + h_nw[static_cast<size_t>(k)]);
        }
      }
      std::vector<int8_t> ref_i8; std::vector<float> ref_sc; std::vector<int32_t> ref_sum;
      ref_rot_a8(ref_next_in, h_signs, R, K, 256, ref_i8, ref_sc, ref_sum);

      float *dx = nullptr, *dpa = nullptr, *dpw = nullptr, *dnw = nullptr, *dls = nullptr, *dsc = nullptr;
      uint32_t* dsi = nullptr; int8_t* di8 = nullptr; int32_t* dsm = nullptr;
      cudaMalloc(&dx, h_x.size() * sizeof(float)); cudaMalloc(&dpa, h_pa.size() * sizeof(float));
      cudaMalloc(&dpw, h_pw.size() * sizeof(float)); cudaMalloc(&dnw, h_nw.size() * sizeof(float));
      cudaMalloc(&dls, sizeof(float)); cudaMalloc(&dsi, h_signs.size() * sizeof(uint32_t));
      cudaMalloc(&di8, static_cast<size_t>(R) * K); cudaMalloc(&dsc, R * sizeof(float)); cudaMalloc(&dsm, R * sizeof(int32_t));
      cudaMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dpa, h_pa.data(), h_pa.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dpw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dnw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dls, &l_scalar, sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dsi, h_signs.data(), h_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      const bool fused_ok = vx::dense_fitq1::launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
          dx, dpa, nullptr, dpw, dls, 1e-6f, dnw, 1e-6f, true, dsi, R, K, 256, di8, dsc, dsm, nullptr);
      cudaDeviceSynchronize();

      std::vector<float> gx(h_x.size()), gsc(R);
      std::vector<int8_t> gi8(static_cast<size_t>(R) * K);
      std::vector<int32_t> gsm(R);
      cudaMemcpy(gx.data(), dx, h_x.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(gi8.data(), di8, gi8.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsc.data(), dsc, R * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsm.data(), dsm, R * sizeof(int32_t), cudaMemcpyDeviceToHost);

      float max_xe = 0.0f, max_se = 0.0f;
      int max_i8d = 0;
      for (size_t i = 0; i < gx.size(); ++i) max_xe = std::max(max_xe, std::fabs(gx[i] - ref_x[i]));
      for (int r = 0; r < R; ++r) max_se = std::max(max_se, std::fabs(gsc[static_cast<size_t>(r)] - ref_sc[static_cast<size_t>(r)]));
      for (size_t i = 0; i < gi8.size(); ++i) max_i8d = std::max(max_i8d, std::abs(static_cast<int>(gi8[i]) - static_cast<int>(ref_i8[i])));
      bool sum_ok = true;
      for (int r = 0; r < R; ++r) {
        int32_t chk = 0;
        for (int k = 0; k < K; ++k) chk += static_cast<int32_t>(gi8[static_cast<size_t>(r) * K + k]);
        if (chk != gsm[static_cast<size_t>(r)]) sum_ok = false;
      }
      const bool ok_256 = fused_ok && (max_xe < 1e-5f) && (max_se < 1e-4f) && (max_i8d <= 1) && sum_ok;
      if (!ok_256) ++failures;
      std::printf(" [%s] FITQ1 Zero-SMEM 4-Norm+FWHT-256+A8 (Gemma4 K=%d): res_err=%.2e | sc_err=%.2e | i8_diff=%d\n",
                  ok_256 ? "PASS" : "FAIL", K, max_xe, max_se, max_i8d);
      cudaFree(dx); cudaFree(dpa); cudaFree(dpw); cudaFree(dnw); cudaFree(dls);
      cudaFree(dsi); cudaFree(di8); cudaFree(dsc); cudaFree(dsm);
    }

    // 9f.2) Zero-SMEM / Zero-DRAM-Spill Fused SwiGLU & GeGLU + FWHT-512 + A8 (`f32_tmp == nullptr`!)
    // Covers Gemma 4 31B (K=21504 GeGLU), Qwen3-32B (K=25600 SwiGLU), Llama-3.3-70B (K=28672 SwiGLU)!
    struct GluCase { const char* name; int K; bool geglu; };
    const GluCase glu_cases[] = {
        {"Gemma4-31B-GeGLU",  21504, true},
        {"Qwen3-32B-SwiGLU",  25600, false},
        {"Llama70B-SwiGLU",   28672, false},
    };
    for (const auto& gc : glu_cases) {
      const int R = 4;
      const int K = gc.K;
      std::vector<float> hg(static_cast<size_t>(R) * K), hu(static_cast<size_t>(R) * K), hglu(static_cast<size_t>(R) * K);
      for (size_t i = 0; i < hg.size(); ++i) {
        hg[i] = u_f(rng9);
        hu[i] = u_f(rng9);
        if (gc.geglu) {
          const float g = hg[i];
          const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
          hglu[i] = 0.5f * g * (1.0f + std::tanh(inner)) * hu[i];
        } else {
          const float g = hg[i];
          hglu[i] = (g / (1.0f + std::exp(-g))) * hu[i];
        }
      }
      std::vector<uint32_t> h_signs(static_cast<size_t>(K >> 5));
      for (uint32_t& sw : h_signs) sw = rng9();
      std::vector<int8_t> ref_i8; std::vector<float> ref_sc; std::vector<int32_t> ref_sum;
      ref_rot_a8(hglu, h_signs, R, K, 512, ref_i8, ref_sc, ref_sum);

      float *dg = nullptr, *du = nullptr, *dsc = nullptr;
      uint32_t* dsi = nullptr; int8_t* di8 = nullptr; int32_t* dsm = nullptr;
      cudaMalloc(&dg, hg.size() * sizeof(float)); cudaMalloc(&du, hu.size() * sizeof(float));
      cudaMalloc(&dsi, h_signs.size() * sizeof(uint32_t));
      cudaMalloc(&di8, static_cast<size_t>(R) * K); cudaMalloc(&dsc, R * sizeof(float)); cudaMalloc(&dsm, R * sizeof(int32_t));
      cudaMemcpy(dg, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(du, hu.data(), hu.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dsi, h_signs.data(), h_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      // Pass `f32_tmp = nullptr` explicitly to PROVE 0 SMEM and 0 global DRAM spill!
      vx::dense_fitq1::launch_m5_fitq1_glu_rot_a8(
          dg, du, dsi, R, K, 512, gc.geglu, di8, dsc, dsm, /*f32_tmp=*/nullptr, nullptr);
      cudaDeviceSynchronize();

      std::vector<int8_t> gi8(static_cast<size_t>(R) * K); std::vector<float> gsc(R); std::vector<int32_t> gsm(R);
      cudaMemcpy(gi8.data(), di8, gi8.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsc.data(), dsc, R * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsm.data(), dsm, R * sizeof(int32_t), cudaMemcpyDeviceToHost);

      int max_i8d = 0; float max_se = 0.0f; bool sum_ok = true;
      for (size_t i = 0; i < gi8.size(); ++i) max_i8d = std::max(max_i8d, std::abs(static_cast<int>(gi8[i]) - static_cast<int>(ref_i8[i])));
      for (int r = 0; r < R; ++r) {
        max_se = std::max(max_se, std::fabs(gsc[static_cast<size_t>(r)] - ref_sc[static_cast<size_t>(r)]));
        int32_t chk = 0;
        for (int k = 0; k < K; ++k) chk += static_cast<int32_t>(gi8[static_cast<size_t>(r) * K + k]);
        if (chk != gsm[static_cast<size_t>(r)]) sum_ok = false;
      }
      const bool ok_g = (max_i8d <= 1) && (max_se < 1e-4f) && sum_ok;
      if (!ok_g) ++failures;
      std::printf(" [%s] FITQ1 Zero-SMEM/Zero-Spill GLU+FWHT-512+A8 (%-16s K=%d, f32_tmp=null): sc_err=%.2e | i8_diff=%d\n",
                  ok_g ? "PASS" : "FAIL", gc.name, K, max_se, max_i8d);
      cudaFree(dg); cudaFree(du); cudaFree(dsi); cudaFree(di8); cudaFree(dsc); cudaFree(dsm);
    }

    // 9f.3) Universal Zero-SMEM Fused Split-KV Combine + FWHT-512 + A8 (`Gemma4 D=256/512 K=8192`, `Qwen3/Llama D=128 K=8192`)
    struct CombCase { const char* name; int n_h; int D; };
    const CombCase comb_cases[] = {
        {"Qwen3/Llama70B-D128", 64, 128},
        {"Gemma4-31B-SWA-D256", 32, 256},
        {"Gemma4-31B-Glb-D512", 16, 512},
    };
    for (const auto& cc : comb_cases) {
      const int R = 4, n_sp = 8, K = cc.n_h * cc.D;
      std::vector<float> po(static_cast<size_t>(R) * cc.n_h * n_sp * cc.D),
          pm(static_cast<size_t>(R) * cc.n_h * n_sp), pl(static_cast<size_t>(R) * cc.n_h * n_sp);
      for (float& v : po) v = u_f(rng9);
      for (float& v : pm) v = u_f(rng9) * 3.0f;
      for (float& v : pl) v = 0.2f + std::fabs(u_f(rng9));
      std::vector<uint32_t> h_signs(static_cast<size_t>(K >> 5));
      for (uint32_t& sw : h_signs) sw = rng9();

      std::vector<float> ref_comb(static_cast<size_t>(R) * K, 0.0f);
      for (int r = 0; r < R; ++r) {
        for (int h = 0; h < cc.n_h; ++h) {
          const size_t mb = static_cast<size_t>(r * cc.n_h + h) * n_sp;
          float gm = -1e30f;
          for (int s = 0; s < n_sp; ++s) if (pl[mb + s] > 0.0f) gm = std::max(gm, pm[mb + s]);
          float gs = 0.0f;
          std::vector<float> ws(n_sp, 0.0f);
          for (int s = 0; s < n_sp; ++s) {
            if (pl[mb + s] > 0.0f) { ws[static_cast<size_t>(s)] = std::exp(pm[mb + s] - gm); gs += pl[mb + s] * ws[static_cast<size_t>(s)]; }
          }
          const float inv_s = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
          for (int d = 0; d < cc.D; ++d) {
            float acc = 0.0f;
            for (int s = 0; s < n_sp; ++s) acc += po[(mb + s) * cc.D + d] * ws[static_cast<size_t>(s)];
            ref_comb[static_cast<size_t>(r) * K + h * cc.D + d] = acc * inv_s;
          }
        }
      }
      std::vector<int8_t> ref_i8; std::vector<float> ref_sc; std::vector<int32_t> ref_sum;
      ref_rot_a8(ref_comb, h_signs, R, K, 512, ref_i8, ref_sc, ref_sum);

      float *dpo = nullptr, *dpm = nullptr, *dpl = nullptr, *dsc = nullptr;
      uint32_t* dsi = nullptr; int8_t* di8 = nullptr; int32_t* dsm = nullptr;
      cudaMalloc(&dpo, po.size() * sizeof(float)); cudaMalloc(&dpm, pm.size() * sizeof(float)); cudaMalloc(&dpl, pl.size() * sizeof(float));
      cudaMalloc(&dsi, h_signs.size() * sizeof(uint32_t));
      cudaMalloc(&di8, static_cast<size_t>(R) * K); cudaMalloc(&dsc, R * sizeof(float)); cudaMalloc(&dsm, R * sizeof(int32_t));
      cudaMemcpy(dpo, po.data(), po.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dpm, pm.data(), pm.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dpl, pl.data(), pl.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dsi, h_signs.data(), h_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      const bool ok_launch = vx::dense_fitq1::launch_m5_fitq1_flash_combine_rot_a8(
          dpo, dpm, dpl, n_sp, cc.n_h, cc.D, nullptr, dsi, R, K, 512, di8, dsc, dsm, nullptr);
      cudaDeviceSynchronize();
      std::vector<int8_t> gi8(static_cast<size_t>(R) * K); std::vector<float> gsc(R);
      cudaMemcpy(gi8.data(), di8, gi8.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsc.data(), dsc, R * sizeof(float), cudaMemcpyDeviceToHost);
      int max_i8d = 0; float max_se = 0.0f;
      for (size_t i = 0; i < gi8.size(); ++i) max_i8d = std::max(max_i8d, std::abs(static_cast<int>(gi8[i]) - static_cast<int>(ref_i8[i])));
      for (int r = 0; r < R; ++r) max_se = std::max(max_se, std::fabs(gsc[static_cast<size_t>(r)] - ref_sc[static_cast<size_t>(r)]));
      const bool ok_c = ok_launch && (max_i8d <= 1) && (max_se < 1e-4f);
      if (!ok_c) ++failures;
      std::printf(" [%s] FITQ1 Zero-SMEM Fused SplitKV-Combine+FWHT-512+A8 (%-19s K=%d): sc_err=%.2e | i8_diff=%d\n",
                  ok_c ? "PASS" : "FAIL", cc.name, K, max_se, max_i8d);
      cudaFree(dpo); cudaFree(dpm); cudaFree(dpl); cudaFree(dsi); cudaFree(di8); cudaFree(dsc); cudaFree(dsm);
    }

    // 9g) FITQ 1.0 Persistent Plain8 IMMA R=2..32 Fused LM-Argmax (`K=5376` Gemma4, 0 global `d_logits`!)
    {
      const int K = 5376, V = 65536, R_max = 32;
      std::vector<uint8_t> h_u8(static_cast<size_t>(V) * K);
      std::vector<uint16_t> h_sr(static_cast<size_t>(V));
      std::vector<int8_t> h_xi8(static_cast<size_t>(R_max) * K);
      std::vector<float> h_xsc(R_max);
      std::vector<int32_t> h_xsm(R_max, 0);
      for (size_t i = 0; i < h_u8.size(); ++i) h_u8[i] = static_cast<uint8_t>((rng9() & 0x7Fu) + 64u);
      for (int v = 0; v < V; ++v) h_sr[static_cast<size_t>(v)] = __half_as_ushort(__float2half(0.01f + 0.002f * (v % 13)));
      for (int r = 0; r < R_max; ++r) {
        h_xsc[static_cast<size_t>(r)] = 0.02f + 0.001f * r;
        int32_t sm_r = 0;
        for (int k = 0; k < K; ++k) {
          int8_t q = static_cast<int8_t>(static_cast<int>(rng9() % 255u) - 127);
          h_xi8[static_cast<size_t>(r) * K + k] = q;
          sm_r += q;
        }
        h_xsm[static_cast<size_t>(r)] = sm_r;
      }
      uint8_t* du8 = nullptr; uint16_t* dsr = nullptr; int8_t* dxi = nullptr;
      float *dxs = nullptr, *dlogits = nullptr, *dblk_v = nullptr, *dmax_v = nullptr, *dpv = nullptr;
      int32_t *dxsm = nullptr, *dblk_i = nullptr, *darg_f = nullptr, *darg_r = nullptr, *dpi = nullptr;
      cudaMalloc(&du8, h_u8.size()); cudaMalloc(&dsr, h_sr.size() * 2);
      cudaMalloc(&dxi, h_xi8.size()); cudaMalloc(&dxs, R_max * 4); cudaMalloc(&dxsm, R_max * 4);
      cudaMalloc(&dlogits, static_cast<size_t>(R_max) * V * 4);
      cudaMalloc(&dblk_v, static_cast<size_t>(R_max) * 1024 * 4);
      cudaMalloc(&dblk_i, static_cast<size_t>(R_max) * 1024 * 4);
      cudaMalloc(&dmax_v, R_max * 4); cudaMalloc(&darg_f, R_max * 4); cudaMalloc(&darg_r, R_max * 4);
      cudaMalloc(&dpv, static_cast<size_t>(R_max) * kern::gpu::kFastArgmaxChunks * 4);
      cudaMalloc(&dpi, static_cast<size_t>(R_max) * kern::gpu::kFastArgmaxChunks * 4);
      cudaMemcpy(du8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(dsr, h_sr.data(), h_sr.size() * 2, cudaMemcpyHostToDevice);
      cudaMemcpy(dxi, h_xi8.data(), h_xi8.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(dxs, h_xsc.data(), R_max * 4, cudaMemcpyHostToDevice);
      cudaMemcpy(dxsm, h_xsm.data(), R_max * 4, cudaMemcpyHostToDevice);

      const bool sm80_ok_9g = vx::gpu::device_arch_traits(device).cc >= 80;
      for (int R : {8, 16, 32}) {
        const bool ok_f = vx::dense_fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(
            du8, dsr, dxi, dxs, dxsm, R, V, 0, K, dblk_v, dblk_i, dmax_v, darg_f, nullptr);
        if (!sm80_ok_9g && !ok_f) {
          std::printf(" [SKIP] FITQ1 Persistent IMMA Fused LM-Argmax (Gemma4 K=%d, V=%d, R=%2d; requires sm_80+)\n", K, V, R);
          continue;
        }
        vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
            du8, dsr, nullptr, 1, dxi, dxs, dxsm, nullptr, R, V, K, V, false, false, false, dlogits, nullptr, nullptr);
        kern::gpu::launch_logit_softcap_and_argmax(nullptr, dlogits, R, V, 0.0f, darg_r, 1.0f, false, dpv, dpi);
        const cudaError_t err_lm = cudaDeviceSynchronize();
        std::vector<int32_t> af(R, -1), ar(R, -2);
        cudaMemcpy(af.data(), darg_f, R * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ar.data(), darg_r, R * 4, cudaMemcpyDeviceToHost);
        int mm = 0;
        for (int r = 0; r < R; ++r) if (af[static_cast<size_t>(r)] != ar[static_cast<size_t>(r)] || af[static_cast<size_t>(r)] < 0) ++mm;

        cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        for (int w = 0; w < 2; ++w) {
          vx::dense_fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(du8, dsr, dxi, dxs, dxsm, R, V, 0, K, dblk_v, dblk_i, dmax_v, darg_f, nullptr);
        }
        cudaEventRecord(ev0);
        for (int it = 0; it < 5; ++it) {
          vx::dense_fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(du8, dsr, dxi, dxs, dxsm, R, V, 0, K, dblk_v, dblk_i, dmax_v, darg_f, nullptr);
        }
        cudaEventRecord(ev1);
        const cudaError_t err_lm_f = cudaEventSynchronize(ev1);
        float ms_f = 0.0f; cudaEventElapsedTime(&ms_f, ev0, ev1); ms_f /= 5.0f;

        cudaEventRecord(ev0);
        for (int it = 0; it < 5; ++it) {
          vx::dense_fitq1::launch_m5_fitq1_plain8_linear(du8, dsr, nullptr, 1, dxi, dxs, dxsm, nullptr, R, V, K, V, false, false, false, dlogits, nullptr, nullptr);
          kern::gpu::launch_logit_softcap_and_argmax(nullptr, dlogits, R, V, 0.0f, darg_r, 1.0f, false, dpv, dpi);
        }
        cudaEventRecord(ev1);
        const cudaError_t err_lm_r = cudaEventSynchronize(ev1);
        float ms_r = 0.0f; cudaEventElapsedTime(&ms_r, ev0, ev1); ms_r /= 5.0f;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);

        const bool ok = ok_f && (err_lm == cudaSuccess) && (err_lm_f == cudaSuccess) && (err_lm_r == cudaSuccess) && (mm == 0);
        if (!ok) ++failures;
        std::printf(" [%s] FITQ1 Persistent IMMA Fused LM-Argmax (Gemma4 K=%d, V=%d, R=%2d): id_mm=%d/%d | %.3f ms vs %.3f ms (%.2fx)\n",
                    ok ? "PASS" : "FAIL", K, V, R, mm, R, ms_f, ms_r, ms_r / std::max(ms_f, 1e-4f));
      }
      cudaFree(du8); cudaFree(dsr); cudaFree(dxi); cudaFree(dxs); cudaFree(dxsm);
      cudaFree(dlogits); cudaFree(dblk_v); cudaFree(dblk_i); cudaFree(dmax_v);
      cudaFree(darg_f); cudaFree(darg_r); cudaFree(dpv); cudaFree(dpi);
    }

    // 9h) Gemma 4 Vision Bidirectional Block FlashPrefill (`d256`, FP16 + INT8 KV, SWA=64, 2 contiguous image blocks `[10..55]` & `[72..120]`)
    {
      const int D = 256, M_fa = 140, prefix = 32, total_t = prefix + M_fa, n_h = 16, n_hkv = 8, gqa = 2, win = 64;
      const float scale = 1.0f;
      std::vector<float> q_h(static_cast<size_t>(M_fa) * n_h * D);
      std::vector<float> k_f32(static_cast<size_t>(total_t) * n_hkv * D);
      std::vector<float> v_f32(static_cast<size_t>(total_t) * n_hkv * D);
      for (float& x : q_h) x = u_f(rng9) * 0.25f;
      for (float& x : k_f32) x = u_f(rng9) * 0.25f;
      for (float& x : v_f32) x = u_f(rng9) * 0.5f;

      std::vector<__half> k_f16(k_f32.size()), v_f16(v_f32.size());
      for (size_t i = 0; i < k_f32.size(); ++i) {
        k_f16[i] = __float2half_rn(k_f32[i]);
        v_f16[i] = __float2half_rn(v_f32[i]);
      }
      std::vector<int8_t> k_i8(k_f32.size()), v_i8(v_f32.size());
      std::vector<__half> ks_h(static_cast<size_t>(total_t) * n_hkv), vs_h(static_cast<size_t>(total_t) * n_hkv);
      for (int t = 0; t < total_t; ++t) {
        for (int hk = 0; hk < n_hkv; ++hk) {
          const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
          float km = 0.0f, vm = 0.0f;
          for (int d = 0; d < D; ++d) {
            km = std::max(km, std::fabs(k_f32[hidx * D + d]));
            vm = std::max(vm, std::fabs(v_f32[hidx * D + d]));
          }
          const float ksc = (km > 0.0f) ? (km / 127.0f) : 1.0f;
          const float vsc = (vm > 0.0f) ? (vm / 127.0f) : 1.0f;
          ks_h[hidx] = __float2half_rn(ksc);
          vs_h[hidx] = __float2half_rn(vsc);
          for (int d = 0; d < D; ++d) {
            k_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(k_f32[hidx * D + d] / ksc)), -127, 127));
            v_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(v_f32[hidx * D + d] / vsc)), -127, 127));
          }
        }
      }
      std::vector<int32_t> h_vbid(static_cast<size_t>(M_fa), -1);
      for (int m = 10; m <= 55; ++m) h_vbid[static_cast<size_t>(m)] = 0;
      for (int m = 72; m <= 120; ++m) h_vbid[static_cast<size_t>(m)] = 1;

      float *d_q = nullptr, *d_out = nullptr;
      __half *d_kf = nullptr, *d_vf = nullptr, *d_ks = nullptr, *d_vs = nullptr;
      int8_t *d_ki = nullptr, *d_vi = nullptr;
      int32_t* d_vbid = nullptr;
      (void)cudaMalloc(&d_q, q_h.size() * sizeof(float));
      (void)cudaMalloc(&d_out, q_h.size() * sizeof(float));
      (void)cudaMalloc(&d_kf, k_f16.size() * sizeof(__half));
      (void)cudaMalloc(&d_vf, v_f16.size() * sizeof(__half));
      (void)cudaMalloc(&d_ki, k_i8.size());
      (void)cudaMalloc(&d_vi, v_i8.size());
      (void)cudaMalloc(&d_ks, ks_h.size() * sizeof(__half));
      (void)cudaMalloc(&d_vs, vs_h.size() * sizeof(__half));
      (void)cudaMalloc(&d_vbid, h_vbid.size() * sizeof(int32_t));
      (void)cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_kf, k_f16.data(), k_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_vf, v_f16.data(), v_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_ki, k_i8.data(), k_i8.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_vi, v_i8.data(), v_i8.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_ks, ks_h.data(), ks_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_vs, vs_h.data(), vs_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_vbid, h_vbid.data(), h_vbid.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      for (bool kv_int8 : {false, true}) {
        std::vector<float> ref_o(q_h.size(), 0.0f);
        for (int m = 0; m < M_fa; ++m) {
          const int pos_q = prefix + m;
          const int min_p = std::max(0, pos_q - win + 1);
          const int vb_q = h_vbid[static_cast<size_t>(m)];
          int max_t = pos_q;
          if (vb_q >= 0) {
            for (int t = pos_q + 1; t < total_t; ++t) {
              if (h_vbid[static_cast<size_t>(t - prefix)] == vb_q && (t - pos_q < win)) max_t = t;
            }
          }
          for (int h = 0; h < n_h; ++h) {
            const int hk = h / gqa;
            const float* qp = q_h.data() + (static_cast<size_t>(m) * n_h + h) * D;
            std::vector<double> scores(static_cast<size_t>(max_t - min_p + 1), -1e30);
            double mx = -1e30;
            for (int t = min_p; t <= max_t; ++t) {
              const int vb_t = (t >= prefix) ? h_vbid[static_cast<size_t>(t - prefix)] : -1;
              if (!((t <= pos_q) || (vb_q >= 0 && vb_t == vb_q && (t - pos_q < win)))) continue;
              const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
              double dot = 0.0;
              for (int d = 0; d < D; ++d) {
                const double kv = kv_int8 ? (static_cast<double>(k_i8[hidx * D + d]) * __half2float(ks_h[hidx]))
                                          : static_cast<double>(__half2float(k_f16[hidx * D + d]));
                dot += static_cast<double>(qp[d]) * kv;
              }
              const double s = dot * scale;
              scores[static_cast<size_t>(t - min_p)] = s;
              mx = std::max(mx, s);
            }
            double lsum = 0.0;
            std::vector<double> out_d(static_cast<size_t>(D), 0.0);
            for (int t = min_p; t <= max_t; ++t) {
              const double sv = scores[static_cast<size_t>(t - min_p)];
              if (sv <= -1e29) continue;
              const double p = std::exp(sv - mx);
              lsum += p;
              const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
              for (int d = 0; d < D; ++d) {
                const double vv = kv_int8 ? (static_cast<double>(v_i8[hidx * D + d]) * __half2float(vs_h[hidx]))
                                          : static_cast<double>(__half2float(v_f16[hidx * D + d]));
                out_d[static_cast<size_t>(d)] += p * vv;
              }
            }
            float* op = ref_o.data() + (static_cast<size_t>(m) * n_h + h) * D;
            for (int d = 0; d < D; ++d) op[d] = static_cast<float>(out_d[static_cast<size_t>(d)] / lsum);
          }
        }
        if (kv_int8) {
          kern::gpu::launch_flash_attention<true>(
              nullptr, d_q, d_ki, d_vi, M_fa, prefix, n_h, n_hkv, D,
              scale, 0.0f, true, win, total_t,
              nullptr, nullptr, nullptr, d_out, d_ks, d_vs, nullptr, nullptr, nullptr, d_vbid);
        } else {
          kern::gpu::launch_flash_attention<false>(
              nullptr, d_q, d_kf, d_vf, M_fa, prefix, n_h, n_hkv, D,
              scale, 0.0f, true, win, total_t,
              nullptr, nullptr, nullptr, d_out, nullptr, nullptr, nullptr, nullptr, nullptr, d_vbid);
        }
        (void)cudaDeviceSynchronize();
        std::vector<float> got_o(q_h.size());
        (void)cudaMemcpy(got_o.data(), d_out, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const double cfa = cosine_similarity(ref_o, got_o);
        float max_e = 0.0f;
        for (size_t i = 0; i < ref_o.size(); ++i) max_e = std::max(max_e, std::fabs(ref_o[i] - got_o[i]));
        const bool ok_vb = (cfa > 0.9999) && (max_e < 3e-3f);
        if (!ok_vb) ++failures;
        std::printf(" [%s] Gemma4 Vision Bidir FlashPrefill (d256-%s-SWA64, 2 blocks): cos=%.7f | max_err=%.2e\n",
                    ok_vb ? "PASS" : "FAIL", kv_int8 ? "INT8" : "FP16", cfa, max_e);
      }
      (void)cudaFree(d_q); (void)cudaFree(d_out); (void)cudaFree(d_kf); (void)cudaFree(d_vf);
      (void)cudaFree(d_ki); (void)cudaFree(d_vi); (void)cudaFree(d_ks); (void)cudaFree(d_vs);
      (void)cudaFree(d_vbid);
    }

    // 9i) M=32 Wide SpecTree Verification (`evaluate_tree` + `commit_tree_path`) Parity vs Sequential `decode_one`
    {
      auto g4_m32 = ref::make_synthetic_gemma4_fitq(
          2, 256, 512, 128, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/16, false);
      axd::plan::PlanOptions po32;
      po32.max_context = 256;
      po32.spec_window_m = 32;
      po32.kv_fp8_or_q8 = true;
      const auto pl32 = axd::plan::build_split_plan(g4_m32.spec, axd::plan::make_preset_card("rtx3090-24g"), po32);
      engine::EngineConfig cfg32;
      cfg32.device = device;
      cfg32.max_context = 256;
      cfg32.exact_fp32_fitq = true;
      engine::HybridDenseEngine eng32(g4_m32, pl32, cfg32);

      const std::vector<int32_t> pfx32 = {1, 5, 9, 13, 17, 21, 25, 29};
      const std::vector<int32_t> path32 = {31, 37, 41, 43, 47, 53};
      const std::vector<int32_t> probe32 = {61, 67, 71};

      eng32.reset_kv();
      (void)eng32.prefill(pfx32, nullptr);
      for (int32_t tk : path32) (void)eng32.decode_one(tk, nullptr);
      std::vector<float> ref_l32(probe32.size() * 128);
      for (size_t i = 0; i < probe32.size(); ++i) {
        (void)eng32.decode_one(probe32[i], ref_l32.data() + i * 128);
      }

      // Build a full 32-node multi-branch tree embedding `path32` at non-contiguous indices `{0, 2, 7, 15, 22, 31}`!
      engine::TreeWindow tw32;
      tw32.tokens.assign(32, 3);
      tw32.parent.assign(32, 0);
      tw32.parent[0] = -1;
      const std::array<int32_t, 6> acc32 = {0, 2, 7, 15, 22, 31};
      for (size_t i = 0; i < acc32.size(); ++i) {
        tw32.tokens[static_cast<size_t>(acc32[i])] = path32[i];
        if (i > 0) tw32.parent[static_cast<size_t>(acc32[i])] = acc32[i - 1];
      }
      for (int i = 1; i < 32; ++i) {
        if (i == 2 || i == 7 || i == 15 || i == 22 || i == 31) continue;
        tw32.tokens[static_cast<size_t>(i)] = (i * 7 + 11) % 128;
        tw32.parent[static_cast<size_t>(i)] = (i > 16) ? 7 : ((i > 8) ? 2 : 0);
      }

      eng32.reset_kv();
      (void)eng32.prefill(pfx32, nullptr);
      std::vector<int32_t> am32(32);
      eng32.evaluate_tree(tw32, am32.data(), nullptr, nullptr);
      eng32.commit_tree_path(acc32);
      double max_kl32 = 0.0;
      std::vector<float> got_l32(128);
      for (size_t i = 0; i < probe32.size(); ++i) {
        (void)eng32.decode_one(probe32[i], got_l32.data());
        max_kl32 = std::max(max_kl32, kl_divergence_logits(ref_l32.data() + i * 128, got_l32.data(), 128));
      }
      const bool ok_m32 = (max_kl32 < 1e-5);
      if (!ok_m32) ++failures;
      std::printf(" [%s] M=32 Wide SpecTree Commit Parity (non-contiguous {0,2,7,15,22,31}): max_KL=%.2e\n",
                  ok_m32 ? "PASS" : "FAIL", max_kl32);
    }

    // 9j) FITQ-SP8 Ampere IMMA (MTILE=8/16/32, 128x64, 128x128 + Split-K) + Fused LM-Argmax + Fused Combine+Rot128 + GPU FITQ Embed + TC FP4-KV Prefill + GGUF Batched Prefill/Graph!
    if (prop.major >= 8) {
      std::mt19937 frng(202699);
      std::normal_distribution<float> fnd(0.0f, 0.35f);
      std::uniform_int_distribution<int> fu8(0, 255);
      const bool sp_imma4_enabled = (kern::gpu::fitq_sp_imma4_env_mode() >= 1) && (prop.major >= 8);
      if (!sp_imma4_enabled) {
        std::printf(" [SKIP] FITQ-SP8 IMMA4 accuracy, Split-K+Graph & microbench (AXD_IMMA4_MODE=%d, cc=%d.x)\n",
                    kern::gpu::fitq_sp_imma4_env_mode(), prop.major);
      }

      // (a0) COLD First-Ever Un-Preallocated Capture Fallback + Preallocated IMMA4 Split-K (`N=512, K=2048, S>=2` on SM 14..108) + Graph Replay!
      // Uses `FITQ_T5` BEFORE step (a) so `128x64` (>48 KiB SMEM) has ZERO prior calls in the process, verifying true first-capture fallback!
      {
        const uint32_t ftype_sk = static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
        const int N_sk = 512;   // base_ctas=16 -> selects S=2 across 14..108 SMs (RTX 3060 / 3090 / A100)!
        const int K_sk = 2048;  // nb=16 -> exercises Split-K (`S>=2`) on both 64x128 and 64x256!
        const int M_sk_max = 260;
        const size_t rb_sk = vx::quant::row_bytes(ftype_sk, K_sk);
        const auto ti_sk = vx::ggml_type_info(ftype_sk);
        const int nb_sk = K_sk / 128;

        std::vector<uint8_t> h_w_raw_sk(static_cast<size_t>(N_sk) * rb_sk);
        for (uint8_t& b : h_w_raw_sk) b = static_cast<uint8_t>(fu8(frng));
        for (int r = 0; r < N_sk; ++r) {
          for (int b = 0; b < nb_sk; ++b) {
            uint8_t* blk = h_w_raw_sk.data() + static_cast<size_t>(r) * rb_sk + static_cast<size_t>(b) * ti_sk->block_bytes;
            const uint16_t h16 = vx::quant::fp32_to_fp16(0.008f + 0.012f * std::fabs(fnd(frng)));
            blk[0] = static_cast<uint8_t>(h16 & 0xFFu);
            blk[1] = static_cast<uint8_t>(h16 >> 8);
          }
        }
        std::vector<uint8_t> h_w_sp_sk(h_w_raw_sk.size());
        kern::fitq_sp::pack_fitq_matrix_sp(ftype_sk, h_w_raw_sk.data(), rb_sk, h_w_sp_sk.data(), N_sk, nb_sk);
        std::vector<float> h_x_sk(static_cast<size_t>(M_sk_max) * K_sk);
        for (float& v : h_x_sk) v = fnd(frng);

        uint8_t* d_w_sk = nullptr;
        float *d_x_sk = nullptr, *d_xr_sk = nullptr, *d_xs_sk = nullptr;
        float *d_yref_sk = nullptr, *d_ygot_sk = nullptr, *d_yacc_sk = nullptr, *d_ygr_sk = nullptr, *d_yfb_sk = nullptr;
        kern::gpu::FitqAct128* d_xq_sk = nullptr;
        (void)cudaMalloc(&d_w_sk, h_w_sp_sk.size() + 64);
        (void)cudaMemset(d_w_sk + h_w_sp_sk.size(), 0, 64);
        (void)cudaMemcpy(d_w_sk, h_w_sp_sk.data(), h_w_sp_sk.size(), cudaMemcpyHostToDevice);
        (void)cudaMalloc(&d_x_sk, h_x_sk.size() * sizeof(float));
        (void)cudaMemcpy(d_x_sk, h_x_sk.data(), h_x_sk.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMalloc(&d_xq_sk, static_cast<size_t>(M_sk_max) * nb_sk * sizeof(kern::gpu::FitqAct128));
        (void)cudaMalloc(&d_xr_sk, static_cast<size_t>(M_sk_max) * K_sk * sizeof(float));
        (void)cudaMalloc(&d_xs_sk, static_cast<size_t>(M_sk_max) * nb_sk * sizeof(float));
        (void)cudaMalloc(&d_yref_sk, static_cast<size_t>(M_sk_max) * N_sk * sizeof(float));
        (void)cudaMalloc(&d_ygot_sk, static_cast<size_t>(M_sk_max) * N_sk * sizeof(float));
        (void)cudaMalloc(&d_yacc_sk, static_cast<size_t>(M_sk_max) * N_sk * sizeof(float));
        (void)cudaMalloc(&d_ygr_sk, static_cast<size_t>(M_sk_max) * N_sk * sizeof(float));
        (void)cudaMalloc(&d_yfb_sk, static_cast<size_t>(M_sk_max) * N_sk * sizeof(float));

        cudaStream_t s_nb = nullptr, s_nocap = nullptr;
        (void)cudaStreamCreateWithFlags(&s_nb, cudaStreamNonBlocking);
        (void)cudaStreamCreateWithFlags(&s_nocap, cudaStreamNonBlocking);
        kern::gpu::launch_quantize_fitq_act(s_nocap, d_x_sk, K_sk, M_sk_max, K_sk, d_xq_sk, d_xr_sk, d_xs_sk, nullptr, false);
        (void)cudaStreamSynchronize(s_nocap);

        // 1) TRUE COLD Un-Preallocated Capture + Instantiate + Double Replay BEFORE any eager FITQ-SP8 warmup!
        bool cold_fb_all_ok = true;
        double cold_fb_min_cos = 1.0;
        for (int mt_sk : {140, 260}) {
          const size_t y_elems = static_cast<size_t>(mt_sk) * N_sk;
          kern::gpu::launch_dense_linear_cuda(s_nocap, ftype_sk, d_w_sk, rb_sk, N_sk, K_sk, d_x_sk, K_sk,
                                              d_xq_sk, d_xr_sk, d_xs_sk, mt_sk, d_yref_sk, N_sk,
                                              false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true,
                                              /*allow_adapair=*/false, /*out_scale=*/1.0f, /*allow_imma4=*/false);
          (void)cudaStreamSynchronize(s_nocap);
          cudaGraph_t gr_fb = nullptr;
          cudaGraphExec_t gre_fb = nullptr;
          kern::gpu::FitqSpDispatchDiag d_fb{};
          bool fb_ok = (cudaStreamBeginCapture(s_nocap, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
          if (fb_ok) {
            kern::gpu::launch_dense_linear_cuda(s_nocap, ftype_sk, d_w_sk, rb_sk, N_sk, K_sk, d_x_sk, K_sk,
                                                d_xq_sk, d_xr_sk, d_xs_sk, mt_sk, d_yfb_sk, N_sk,
                                                false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                                nullptr, false, nullptr, 0, /*fitq_sp=*/true,
                                                /*allow_adapair=*/false, /*out_scale=*/1.0f, /*allow_imma4=*/true);
            d_fb = kern::gpu::fitq_sp_last_dispatch();
            fb_ok = (cudaStreamEndCapture(s_nocap, &gr_fb) == cudaSuccess) && (gr_fb != nullptr) &&
                    !d_fb.used_imma4 && (d_fb.tile_n == 64) && (d_fb.tile_m == 128) && (d_fb.split_k == 1);
          }
          if (fb_ok) fb_ok = (cudaGraphInstantiate(&gre_fb, gr_fb, nullptr, nullptr, 0) == cudaSuccess) && (gre_fb != nullptr);
          if (fb_ok) {
            (void)cudaMemsetAsync(d_yfb_sk, 0, y_elems * sizeof(float), s_nocap);
            fb_ok = (cudaGraphLaunch(gre_fb, s_nocap) == cudaSuccess) &&
                    (cudaGraphLaunch(gre_fb, s_nocap) == cudaSuccess) &&
                    (cudaStreamSynchronize(s_nocap) == cudaSuccess);
          }
          if (gre_fb) (void)cudaGraphExecDestroy(gre_fb);
          if (gr_fb) (void)cudaGraphDestroy(gr_fb);
          (void)cudaGetLastError();
          std::vector<float> h_r(y_elems), h_fb(y_elems);
          (void)cudaMemcpy(h_r.data(), d_yref_sk, y_elems * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_fb.data(), d_yfb_sk, y_elems * sizeof(float), cudaMemcpyDeviceToHost);
          const double c_fb = cosine_similarity(h_r, h_fb);
          cold_fb_min_cos = std::min(cold_fb_min_cos, c_fb);
          if (!fb_ok || c_fb < 0.999) cold_fb_all_ok = false;
        }
        if (!cold_fb_all_ok) ++failures;
        std::printf(" [%s] FITQ-SP8 Cold Un-Preallocated Graph Capture+Replay (FITQ_T5, M=140/260 N=%d K=%d): min_cos=%.6f\n",
                    cold_fb_all_ok ? "PASS" : "FAIL", N_sk, K_sk, cold_fb_min_cos);

        // 2) Preallocated Non-Blocking Stream IMMA4 Split-K (`S>=2`) + Graph Capture + Double Replay!
        if (sp_imma4_enabled) {
          kern::gpu::prealloc_fitq_sp_imma4_scratch(M_sk_max, K_sk, s_nb, /*alloc_imma4=*/true, /*large_splitk=*/true);
          for (int mt_sk : {140, 260}) {
            const int exp_tm = (mt_sk >= 193) ? 256 : 128;
            const size_t y_elems = static_cast<size_t>(mt_sk) * N_sk;
            kern::gpu::launch_dense_linear_cuda(s_nb, ftype_sk, d_w_sk, rb_sk, N_sk, K_sk, d_x_sk, K_sk,
                                                d_xq_sk, d_xr_sk, d_xs_sk, mt_sk, d_yref_sk, N_sk,
                                                false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                                nullptr, false, nullptr, 0, /*fitq_sp=*/true,
                                                /*allow_adapair=*/false, /*out_scale=*/1.0f, /*allow_imma4=*/false);
            kern::gpu::launch_dense_linear_cuda(s_nb, ftype_sk, d_w_sk, rb_sk, N_sk, K_sk, d_x_sk, K_sk,
                                                d_xq_sk, d_xr_sk, d_xs_sk, mt_sk, d_ygot_sk, N_sk,
                                                false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                                nullptr, false, nullptr, 0, /*fitq_sp=*/true,
                                                /*allow_adapair=*/false, /*out_scale=*/1.0f, /*allow_imma4=*/true);
            const auto d_sk = kern::gpu::fitq_sp_last_dispatch();
            std::vector<float> h_init_sk(y_elems, 0.25f);
            (void)cudaMemcpyAsync(d_yacc_sk, h_init_sk.data(), y_elems * sizeof(float), cudaMemcpyHostToDevice, s_nb);
            kern::gpu::launch_dense_linear_cuda(s_nb, ftype_sk, d_w_sk, rb_sk, N_sk, K_sk, d_x_sk, K_sk,
                                                d_xq_sk, d_xr_sk, d_xs_sk, mt_sk, d_yacc_sk, N_sk,
                                                true, /*exact_fp32=*/false, /*allow_tc=*/true,
                                                nullptr, false, nullptr, 0, /*fitq_sp=*/true,
                                                /*allow_adapair=*/false, /*out_scale=*/1.0f, /*allow_imma4=*/true);
            const auto d_ska = kern::gpu::fitq_sp_last_dispatch();
            (void)cudaStreamSynchronize(s_nb);

            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gre = nullptr;
            kern::gpu::FitqSpDispatchDiag d_gr{};
            bool gr_ok = (cudaStreamBeginCapture(s_nb, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
            if (gr_ok) {
              kern::gpu::launch_dense_linear_cuda(s_nb, ftype_sk, d_w_sk, rb_sk, N_sk, K_sk, d_x_sk, K_sk,
                                                  d_xq_sk, d_xr_sk, d_xs_sk, mt_sk, d_ygr_sk, N_sk,
                                                  false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                                  nullptr, false, nullptr, 0, /*fitq_sp=*/true,
                                                  /*allow_adapair=*/false, /*out_scale=*/1.0f, /*allow_imma4=*/true);
              d_gr = kern::gpu::fitq_sp_last_dispatch();
              gr_ok = (cudaStreamEndCapture(s_nb, &gr) == cudaSuccess) && (gr != nullptr);
            }
            if (gr_ok) gr_ok = (cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0) == cudaSuccess) && (gre != nullptr);
            if (gr_ok) {
              (void)cudaMemsetAsync(d_ygr_sk, 0, y_elems * sizeof(float), s_nb);
              gr_ok = (cudaGraphLaunch(gre, s_nb) == cudaSuccess) && (cudaGraphLaunch(gre, s_nb) == cudaSuccess) &&
                      (cudaStreamSynchronize(s_nb) == cudaSuccess);
            }
            if (gre) (void)cudaGraphExecDestroy(gre);
            if (gr) (void)cudaGraphDestroy(gr);

            std::vector<float> h_r(y_elems), h_g(y_elems), h_a(y_elems), h_gr(y_elems);
            (void)cudaMemcpy(h_r.data(), d_yref_sk, y_elems * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(h_g.data(), d_ygot_sk, y_elems * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(h_a.data(), d_yacc_sk, y_elems * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(h_gr.data(), d_ygr_sk, y_elems * sizeof(float), cudaMemcpyDeviceToHost);
            const double cos_sk = cosine_similarity(h_r, h_g);
            double n_r = 0.0, n_g = 0.0, add_e = 0.0, gr_diff = 0.0;
            for (size_t i = 0; i < y_elems; ++i) {
              n_r += static_cast<double>(h_r[i]) * static_cast<double>(h_r[i]);
              n_g += static_cast<double>(h_g[i]) * static_cast<double>(h_g[i]);
              add_e = std::max(add_e, std::fabs(static_cast<double>(h_a[i]) - (static_cast<double>(h_g[i]) + 0.25)));
              gr_diff = std::max(gr_diff, std::fabs(static_cast<double>(h_gr[i]) - static_cast<double>(h_g[i])));
            }
            const double nr_sk = (n_r > 0.0) ? std::sqrt(n_g / n_r) : 0.0;
            const bool ok_sk = d_sk.used_imma4 && d_sk.tile_m == exp_tm && d_sk.split_k >= 2 &&
                               d_ska.used_imma4 && d_ska.tile_m == exp_tm && d_ska.split_k >= 2 &&
                               d_gr.used_imma4 && d_gr.tile_m == exp_tm && d_gr.split_k >= 2 &&
                               gr_ok && (gr_diff == 0.0) &&
                               (cos_sk > 0.980) && (nr_sk > 0.95 && nr_sk < 1.05) && (add_e < 1e-4);
            if (!ok_sk) ++failures;
            std::printf(" [%s] FITQ-SP8 IMMA4 Split-K+Graph 64x%d (FITQ_T5, M=%d N=%d K=%d S=%d): cos=%.5f add=%.1e gr_diff=%.1e\n",
                        ok_sk ? "PASS" : "FAIL", exp_tm, mt_sk, N_sk, K_sk, d_sk.split_k,
                        cos_sk, add_e, gr_diff);
          }
        }

        kern::gpu::release_fitq_sp_scratch(s_nb);
        kern::gpu::release_fitq_sp_scratch(s_nocap);
        (void)cudaStreamDestroy(s_nb);
        (void)cudaStreamDestroy(s_nocap);
        (void)cudaFree(d_w_sk); (void)cudaFree(d_x_sk); (void)cudaFree(d_xq_sk);
        (void)cudaFree(d_xr_sk); (void)cudaFree(d_xs_sk);
        (void)cudaFree(d_yref_sk); (void)cudaFree(d_ygot_sk); (void)cudaFree(d_yacc_sk);
        (void)cudaFree(d_ygr_sk); (void)cudaFree(d_yfb_sk);
      }

      // (a) FITQ-SP8 IMMA across M = {4, 16, 32, 48, 140} + Fused LM-Argmax (M = {1, 4, 16, 64}) + GPU FITQ Row Dequant
      for (uint32_t ftype : {static_cast<uint32_t>(vx::GgmlType::FITQ_T2),
                             static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
                             static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
                             static_cast<uint32_t>(vx::GgmlType::FITQ_T5)}) {
        const int N_f = 1024;
        const int K_f = 1024;  // nb=8 -> triggers both normal and Split-K paths when N small / K large
        const int M_max = 260;
        const size_t rb_f = vx::quant::row_bytes(ftype, K_f);
        const auto ti_f = vx::ggml_type_info(ftype);
        const int nb_f = K_f / 128;

        std::vector<uint8_t> h_w_raw(static_cast<size_t>(N_f) * rb_f);
        for (uint8_t& b : h_w_raw) b = static_cast<uint8_t>(fu8(frng));
        for (int r = 0; r < N_f; ++r) {
          for (int b = 0; b < nb_f; ++b) {
            uint8_t* blk = h_w_raw.data() + static_cast<size_t>(r) * rb_f + static_cast<size_t>(b) * ti_f->block_bytes;
            const uint16_t h16 = vx::quant::fp32_to_fp16(0.008f + 0.012f * std::fabs(fnd(frng)));
            blk[0] = static_cast<uint8_t>(h16 & 0xFFu);
            blk[1] = static_cast<uint8_t>(h16 >> 8);
          }
        }
        std::vector<uint8_t> h_w_sp(h_w_raw.size());
        kern::fitq_sp::pack_fitq_matrix_sp(ftype, h_w_raw.data(), rb_f, h_w_sp.data(), N_f, nb_f);

        std::vector<float> h_x(static_cast<size_t>(M_max) * K_f);
        for (float& v : h_x) v = fnd(frng);

        // GPU FITQ row embedding dequant parity vs CPU `dequant_row`
        {
          const int M_deq = 17;
          const float emb_sc = 73.3212f;
          std::vector<float> ref_deq(static_cast<size_t>(M_deq) * K_f);
          for (int r = 0; r < M_deq; ++r) {
            vx::quant::dequant_row(ftype, h_w_raw.data() + static_cast<size_t>(r) * rb_f, K_f,
                                   ref_deq.data() + static_cast<size_t>(r) * K_f);
            for (int k = 0; k < K_f; ++k) ref_deq[static_cast<size_t>(r) * K_f + k] *= emb_sc;
          }
          uint8_t* d_raw = nullptr;
          float* d_deq = nullptr;
          (void)cudaMalloc(&d_raw, static_cast<size_t>(M_deq) * rb_f + 64);
          (void)cudaMalloc(&d_deq, ref_deq.size() * sizeof(float));
          (void)cudaMemcpy(d_raw, h_w_raw.data(), static_cast<size_t>(M_deq) * rb_f, cudaMemcpyHostToDevice);
          const bool ok_launch = kern::gpu::launch_dequant_fitq_rows_f32(nullptr, ftype, d_raw, rb_f, M_deq, K_f, emb_sc, d_deq);
          (void)cudaDeviceSynchronize();
          std::vector<float> got_deq(ref_deq.size());
          (void)cudaMemcpy(got_deq.data(), d_deq, got_deq.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaFree(d_raw); (void)cudaFree(d_deq);
          const double cos_d = cosine_similarity(ref_deq, got_deq);
          float max_deq_e = 0.0f;
          for (size_t i = 0; i < ref_deq.size(); ++i) max_deq_e = std::max(max_deq_e, std::fabs(ref_deq[i] - got_deq[i]));
          const bool ok_d = ok_launch && (cos_d > 0.999999) && (max_deq_e < 2e-4f);
          if (!ok_d) ++failures;
          std::printf(" [%s] GPU FITQ Row Embedding Dequant (%s, M=%d, K=%d): cos=%.7f max_err=%.2e\n",
                      ok_d ? "PASS" : "FAIL", std::string(vx::ggml_type_name(ftype)).c_str(), M_deq, K_f, cos_d, max_deq_e);
        }

        uint8_t* d_w_sp = nullptr;
        float *d_x = nullptr, *d_x_rot = nullptr, *d_x_sum = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr;
        kern::gpu::FitqAct128* d_xq = nullptr;
        (void)cudaMalloc(&d_w_sp, h_w_sp.size() + 64);
        (void)cudaMemset(d_w_sp + h_w_sp.size(), 0, 64);
        (void)cudaMemcpy(d_w_sp, h_w_sp.data(), h_w_sp.size(), cudaMemcpyHostToDevice);
        (void)cudaMalloc(&d_x, h_x.size() * sizeof(float));
        (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMalloc(&d_xq, static_cast<size_t>(M_max) * nb_f * sizeof(kern::gpu::FitqAct128));
        (void)cudaMalloc(&d_x_rot, static_cast<size_t>(M_max) * K_f * sizeof(float));
        (void)cudaMalloc(&d_x_sum, static_cast<size_t>(M_max) * nb_f * sizeof(float));
        (void)cudaMalloc(&d_y_ref, static_cast<size_t>(M_max) * N_f * sizeof(float));
        (void)cudaMalloc(&d_y_got, static_cast<size_t>(M_max) * N_f * sizeof(float));
        kern::gpu::launch_quantize_fitq_act(nullptr, d_x, K_f, M_max, K_f, d_xq, d_x_rot, d_x_sum, nullptr, false);
        (void)cudaDeviceSynchronize();

        bool all_m_ok = true;
        double worst_cos = 1.0;
        for (int mt : {4, 16, 32, 48, 140}) {
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, d_x_rot, d_x_sum, mt, d_y_ref, N_f,
                                              false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, d_x_rot, d_x_sum, mt, d_y_got, N_f,
                                              false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          (void)cudaDeviceSynchronize();
          std::vector<float> h_ref(static_cast<size_t>(mt) * N_f), h_got(static_cast<size_t>(mt) * N_f);
          (void)cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_got.data(), d_y_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
          const double c = cosine_similarity(h_ref, h_got);
          worst_cos = std::min(worst_cos, c);
          if (c < 0.999) all_m_ok = false;
        }
        // Test accumulate=true on 128x64 (M=48) and 128x128 (M=140)
        for (int mt : {48, 140}) {
          std::vector<float> h_init(static_cast<size_t>(mt) * N_f, 0.25f);
          (void)cudaMemcpy(d_y_ref, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_y_got, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice);
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, d_x_rot, d_x_sum, mt, d_y_ref, N_f,
                                              true, /*exact_fp32=*/true, /*allow_tc=*/false,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, d_x_rot, d_x_sum, mt, d_y_got, N_f,
                                              true, /*exact_fp32=*/false, /*allow_tc=*/true,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          (void)cudaDeviceSynchronize();
          std::vector<float> h_ref(static_cast<size_t>(mt) * N_f), h_got(static_cast<size_t>(mt) * N_f);
          (void)cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_got.data(), d_y_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
          const double c = cosine_similarity(h_ref, h_got);
          worst_cos = std::min(worst_cos, c);
          if (c < 0.999) all_m_ok = false;
        }
        if (!all_m_ok) ++failures;
        std::printf(" [%s] FITQ-SP8 IMMA ldmatrix + 128x64 + 128x128 (%s, M=4/16/32/48/140 + acc): worst_cos=%.7f\n",
                    all_m_ok ? "PASS" : "FAIL", std::string(vx::ggml_type_name(ftype)).c_str(), worst_cos);

        // Native Ampere INT4 Tensor Core (`mma.m16n8k64.s4.s4`, 64x128 + 64x256) parity + accumulate=true + dispatch verification!
        if (sp_imma4_enabled) {
          for (int mt4 : {140, 260}) {
            if (mt4 > M_max) continue;
            const int expected_tile_m = (mt4 >= 193) ? 256 : 128;
            kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                                d_xq, d_x_rot, d_x_sum, mt4, d_y_ref, N_f,
                                                false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                                nullptr, false, nullptr, 0, /*fitq_sp=*/true,
                                                /*allow_adapair=*/false, /*out_scale=*/1.0f, /*allow_imma4=*/false);
            kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                                d_xq, d_x_rot, d_x_sum, mt4, d_y_got, N_f,
                                                false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                                nullptr, false, nullptr, 0, /*fitq_sp=*/true,
                                                /*allow_adapair=*/false, /*out_scale=*/1.0f, /*allow_imma4=*/true);
            const auto d4 = kern::gpu::fitq_sp_last_dispatch();
            (void)cudaDeviceSynchronize();
            std::vector<float> h_ref4(static_cast<size_t>(mt4) * N_f), h_got4(static_cast<size_t>(mt4) * N_f);
            (void)cudaMemcpy(h_ref4.data(), d_y_ref, h_ref4.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(h_got4.data(), d_y_got, h_got4.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const double c4 = cosine_similarity(h_ref4, h_got4);
            double n_ref4 = 0.0, n_got4 = 0.0;
            for (size_t i = 0; i < h_ref4.size(); ++i) {
              n_ref4 += static_cast<double>(h_ref4[i]) * static_cast<double>(h_ref4[i]);
              n_got4 += static_cast<double>(h_got4[i]) * static_cast<double>(h_got4[i]);
            }
            const double nr4 = (n_ref4 > 0.0) ? std::sqrt(n_got4 / n_ref4) : 0.0;
            std::vector<float> h_init4(h_got4.size(), 0.25f);
            (void)cudaMemcpy(d_y_got, h_init4.data(), h_init4.size() * sizeof(float), cudaMemcpyHostToDevice);
            kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                                d_xq, d_x_rot, d_x_sum, mt4, d_y_got, N_f,
                                                true, /*exact_fp32=*/false, /*allow_tc=*/true,
                                                nullptr, false, nullptr, 0, /*fitq_sp=*/true,
                                                /*allow_adapair=*/false, /*out_scale=*/1.0f, /*allow_imma4=*/true);
            const auto d4a = kern::gpu::fitq_sp_last_dispatch();
            (void)cudaDeviceSynchronize();
            std::vector<float> h_acc4(h_got4.size());
            (void)cudaMemcpy(h_acc4.data(), d_y_got, h_acc4.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double add_err4 = 0.0;
            for (size_t i = 0; i < h_got4.size(); ++i) {
              add_err4 = std::max(add_err4, std::fabs(static_cast<double>(h_acc4[i]) - (static_cast<double>(h_got4[i]) + 0.25)));
            }
            const bool ok_i4 = d4.used_imma4 && d4a.used_imma4 &&
                               (d4.tile_m == expected_tile_m) && (d4a.tile_m == expected_tile_m) &&
                               (c4 > 0.980) && (nr4 > 0.95 && nr4 < 1.05) && (add_err4 < 1e-4);
            if (!ok_i4) ++failures;
            std::printf(" [%s] FITQ-SP8 IMMA4 %dx%d (%s, M=%d S=%d + acc): cos=%.5f norm_r=%.4f add_err=%.1e\n",
                        ok_i4 ? "PASS" : "FAIL", d4.tile_n, d4.tile_m,
                        std::string(vx::ggml_type_name(ftype)).c_str(), mt4, d4.split_k, c4, nr4, add_err4);
          }
        }

        // Fused FITQ-SP8 LM-Head + Argmax parity vs materialized IMMA/dp4a logits at M = {1, 4, 16, 64}
        float* d_pv = nullptr;
        int32_t *d_pi = nullptr, *d_am_fused = nullptr;
        (void)cudaMalloc(&d_pv, static_cast<size_t>(64) * kern::gpu::kFitqLmArgmaxMaxChunks * sizeof(float));
        (void)cudaMalloc(&d_pi, static_cast<size_t>(64) * kern::gpu::kFitqLmArgmaxMaxChunks * sizeof(int32_t));
        (void)cudaMalloc(&d_am_fused, 64 * sizeof(int32_t));
        int lm_match = 0, lm_tot = 0;
        for (int mt : {1, 4, 16, 64}) {
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, nullptr, nullptr, mt, d_y_got, N_f,
                                              false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          const bool ok_lm = kern::gpu::launch_fitq_sp8_lm_argmax_sm86(
              nullptr, ftype, d_w_sp, N_f, K_f, d_xq, mt, kern::gpu::kFitqLmArgmaxMaxChunks,
              d_pv, d_pi, d_am_fused);
          (void)cudaDeviceSynchronize();
          std::vector<float> h_lg(static_cast<size_t>(mt) * N_f);
          std::vector<int32_t> h_am(static_cast<size_t>(mt));
          (void)cudaMemcpy(h_lg.data(), d_y_got, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_am.data(), d_am_fused, h_am.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
          for (int m = 0; m < mt; ++m) {
            ++lm_tot;
            const float* row = h_lg.data() + static_cast<size_t>(m) * N_f;
            const int32_t ref_i = static_cast<int32_t>(std::max_element(row, row + N_f) - row);
            if (ok_lm && h_am[static_cast<size_t>(m)] == ref_i) ++lm_match;
          }
        }
        (void)cudaFree(d_pv); (void)cudaFree(d_pi); (void)cudaFree(d_am_fused);
        (void)cudaFree(d_w_sp); (void)cudaFree(d_x); (void)cudaFree(d_xq);
        (void)cudaFree(d_x_rot); (void)cudaFree(d_x_sum); (void)cudaFree(d_y_ref); (void)cudaFree(d_y_got);
        const bool ok_lm_all = (lm_match == lm_tot);
        if (!ok_lm_all) ++failures;
        std::printf(" [%s] Fused FITQ-SP8 LM-Head+Argmax (%s, M=1/4/16/64): %d/%d exact argmax\n",
                    ok_lm_all ? "PASS" : "FAIL", std::string(vx::ggml_type_name(ftype)).c_str(), lm_match, lm_tot);
      }

      // (a2) Real-silicon FITQ-SP8 INT8 vs INT4 Tensor Core TOP/s microbench on Gemma 4 31B FFN shapes!
      if (sp_imma4_enabled) {
        struct SpBenchCase { const char* name; uint32_t ftype; int N; int K; int M; };
        const SpBenchCase sp_cases[] = {
            {"FITQ_T3P5 GU [21504x5376, M=512]", vx::quant::fitq::kFITQ_T3P5, 21504,  5376, 512},
            {"FITQ_T4   GU [21504x5376, M=512]", vx::quant::fitq::kFITQ_T4,   21504,  5376, 512},
            {"FITQ_T4   DN [ 5376x21504,M=512]", vx::quant::fitq::kFITQ_T4,    5376, 21504, 512},
            {"FITQ_T3P5 DF [ 5376x5376, M=128]", vx::quant::fitq::kFITQ_T3P5,  5376,  5376, 128},
        };
        const size_t max_w_b = static_cast<size_t>(21504) * (5376 / 128) * 66u;
        const size_t max_xq_b = static_cast<size_t>(512) * (21504 / 128) * sizeof(kern::gpu::FitqAct128);
        const size_t max_y_b = static_cast<size_t>(512) * 21504 * sizeof(float);
        uint8_t* d_wb = nullptr;
        kern::gpu::FitqAct128* d_xqb = nullptr;
        float* d_yb = nullptr;
        if (cudaMalloc(&d_wb, max_w_b) == cudaSuccess &&
            cudaMalloc(&d_xqb, max_xq_b) == cudaSuccess &&
            cudaMalloc(&d_yb, max_y_b) == cudaSuccess) {
          (void)cudaMemset(d_wb, 0x3C, max_w_b);
          (void)cudaMemset(d_xqb, 0x15, max_xq_b);
          cudaEvent_t ev0 = nullptr, ev1 = nullptr;
          (void)cudaEventCreate(&ev0);
          (void)cudaEventCreate(&ev1);
          for (const auto& bc : sp_cases) {
            const size_t rb_b = static_cast<size_t>(bc.K / 128) *
                                ((bc.ftype == vx::quant::fitq::kFITQ_T3P5) ? 58u : 66u);
            const double ops = 2.0 * static_cast<double>(bc.N) * static_cast<double>(bc.K) * static_cast<double>(bc.M);
            for (int w = 0; w < 2; ++w) {
              kern::gpu::launch_dense_linear_cuda(nullptr, bc.ftype, d_wb, rb_b, bc.N, bc.K, nullptr, bc.K,
                                                  d_xqb, nullptr, nullptr, bc.M, d_yb, bc.N,
                                                  false, false, true, nullptr, false, nullptr, 0, true, false, 1.0f, false);
            }
            (void)cudaDeviceSynchronize();
            (void)cudaEventRecord(ev0, nullptr);
            constexpr int kSpIters = 10;
            for (int it = 0; it < kSpIters; ++it) {
              kern::gpu::launch_dense_linear_cuda(nullptr, bc.ftype, d_wb, rb_b, bc.N, bc.K, nullptr, bc.K,
                                                  d_xqb, nullptr, nullptr, bc.M, d_yb, bc.N,
                                                  false, false, true, nullptr, false, nullptr, 0, true, false, 1.0f, false);
            }
            (void)cudaEventRecord(ev1, nullptr);
            (void)cudaEventSynchronize(ev1);
            float ms8 = 0.0f;
            (void)cudaEventElapsedTime(&ms8, ev0, ev1);
            ms8 /= kSpIters;

            bool bench_used_i4 = true;
            int bench_sk = 1;
            for (int w = 0; w < 2; ++w) {
              kern::gpu::launch_dense_linear_cuda(nullptr, bc.ftype, d_wb, rb_b, bc.N, bc.K, nullptr, bc.K,
                                                  d_xqb, nullptr, nullptr, bc.M, d_yb, bc.N,
                                                  false, false, true, nullptr, false, nullptr, 0, true, false, 1.0f, true);
              const auto bd = kern::gpu::fitq_sp_last_dispatch();
              bench_used_i4 = bench_used_i4 && bd.used_imma4;
              bench_sk = bd.split_k;
            }
            (void)cudaDeviceSynchronize();
            (void)cudaEventRecord(ev0, nullptr);
            for (int it = 0; it < kSpIters; ++it) {
              kern::gpu::launch_dense_linear_cuda(nullptr, bc.ftype, d_wb, rb_b, bc.N, bc.K, nullptr, bc.K,
                                                  d_xqb, nullptr, nullptr, bc.M, d_yb, bc.N,
                                                  false, false, true, nullptr, false, nullptr, 0, true, false, 1.0f, true);
            }
            (void)cudaEventRecord(ev1, nullptr);
            (void)cudaEventSynchronize(ev1);
            float ms4 = 0.0f;
            (void)cudaEventElapsedTime(&ms4, ev0, ev1);
            ms4 /= kSpIters;

            if (!bench_used_i4) ++failures;
            const double t8 = (ms8 > 0.0f) ? (ops / (ms8 * 1e9)) : 0.0;
            const double t4 = (ms4 > 0.0f) ? (ops / (ms4 * 1e9)) : 0.0;
            std::printf(" [BENCH] %s: INT8=%.2f ms (%.1f TOP/s) -> INT4=%.2f ms (%.1f TOP/s, %.2fx, S=%d)%s\n",
                        bc.name, ms8, t8, ms4, t4, (ms4 > 0.0f) ? (ms8 / ms4) : 0.0,
                        bench_sk, bench_used_i4 ? "" : " [FAIL:FALLBACK]");
          }
          (void)cudaEventDestroy(ev0);
          (void)cudaEventDestroy(ev1);
        } else {
          (void)cudaGetLastError();
        }
        if (d_wb) (void)cudaFree(d_wb);
        if (d_xqb) (void)cudaFree(d_xqb);
        if (d_yb) (void)cudaFree(d_yb);
      }

      // (b) Fused Split-KV Combine + Optional Sigmoid Gate + Rot128 parity (`D=128/256/512`)
      {
        bool comb_ok = true;
        double comb_min_cos = 1.0;
        const int M_c = 8, nh_c = 4, ns_c = 5;
        for (int D_c : {128, 256, 512}) {
          const int q_tot = M_c * nh_c;
          const int qdim = nh_c * D_c;
          std::vector<float> h_po(static_cast<size_t>(q_tot) * ns_c * D_c);
          std::vector<float> h_pm(static_cast<size_t>(q_tot) * ns_c);
          std::vector<float> h_pl(static_cast<size_t>(q_tot) * ns_c);
          std::vector<float> h_gate(static_cast<size_t>(M_c) * qdim);
          for (float& v : h_po) v = fnd(frng);
          for (float& v : h_pm) v = fnd(frng) * 4.0f;
          for (size_t i = 0; i < h_pl.size(); ++i) h_pl[i] = ((i % 7) == 0) ? 0.0f : (0.5f + std::fabs(fnd(frng)));
          for (float& v : h_gate) v = fnd(frng);

          float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_gate = nullptr;
          float *d_ao = nullptr, *d_rot_ref = nullptr, *d_rot_got = nullptr, *d_sum_ref = nullptr, *d_sum_got = nullptr;
          (void)cudaMalloc(&d_po, h_po.size() * sizeof(float));
          (void)cudaMalloc(&d_pm, h_pm.size() * sizeof(float));
          (void)cudaMalloc(&d_pl, h_pl.size() * sizeof(float));
          (void)cudaMalloc(&d_gate, h_gate.size() * sizeof(float));
          (void)cudaMalloc(&d_ao, static_cast<size_t>(M_c) * qdim * sizeof(float));
          (void)cudaMalloc(&d_rot_ref, static_cast<size_t>(M_c) * qdim * sizeof(float));
          (void)cudaMalloc(&d_rot_got, static_cast<size_t>(M_c) * qdim * sizeof(float));
          (void)cudaMalloc(&d_sum_ref, static_cast<size_t>(M_c) * (qdim / 128) * sizeof(float));
          (void)cudaMalloc(&d_sum_got, static_cast<size_t>(M_c) * (qdim / 128) * sizeof(float));
          (void)cudaMemcpy(d_po, h_po.data(), h_po.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_pm, h_pm.data(), h_pm.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_pl, h_pl.data(), h_pl.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice);

          for (bool use_gate : {false, true}) {
            if (D_c == 128) {
              kern::gpu::k_flash_spec_combine_d128<<<static_cast<unsigned>((q_tot + 7) / 8), 256>>>(d_po, d_pm, d_pl, q_tot, ns_c, d_ao);
            } else if (D_c == 256) {
              kern::gpu::k_flash_spec_combine_wide<256><<<static_cast<unsigned>((q_tot + 7) / 8), 256>>>(d_po, d_pm, d_pl, q_tot, ns_c, d_ao);
            } else {
              kern::gpu::k_flash_spec_combine_wide<512><<<static_cast<unsigned>((q_tot + 7) / 8), 256>>>(d_po, d_pm, d_pl, q_tot, ns_c, d_ao);
            }
            if (use_gate) {
              kern::gpu::launch_sigmoid_gate_and_fitq_act(nullptr, d_ao, d_gate, M_c, qdim, false,
                                                          nullptr, d_rot_ref, d_sum_ref, nullptr, false, 0);
            } else {
              kern::gpu::launch_quantize_fitq_act(nullptr, d_ao, qdim, M_c, qdim,
                                                  nullptr, d_rot_ref, d_sum_ref, nullptr, false);
            }
            kern::gpu::launch_flash_spec_combine_and_fitq_act(
                nullptr, d_po, d_pm, d_pl, M_c, nh_c, D_c, ns_c,
                use_gate ? d_gate : nullptr, 0,
                nullptr, d_rot_got, d_sum_got, nullptr, false);
            (void)cudaDeviceSynchronize();
            std::vector<float> hr(static_cast<size_t>(M_c) * qdim), hg(static_cast<size_t>(M_c) * qdim);
            (void)cudaMemcpy(hr.data(), d_rot_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(hg.data(), d_rot_got, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const double c = cosine_similarity(hr, hg);
            comb_min_cos = std::min(comb_min_cos, c);
            if (c < 0.999999) comb_ok = false;

            // P0 regression check: vtq_r64=true + allow_adapair=true MUST emit identical xq layout to launch_quantize_fitq_act
            // on both Ada (AdapairAct128) and non-Ada/Blackwell/Ampere (VtqAct128)!
            if (!use_gate) {
              const size_t n_xq = static_cast<size_t>(M_c) * static_cast<size_t>(qdim / 128);
              kern::gpu::FitqAct128 *d_xq_ref = nullptr, *d_xq_got = nullptr;
              (void)cudaMalloc(&d_xq_ref, n_xq * sizeof(kern::gpu::FitqAct128));
              (void)cudaMalloc(&d_xq_got, n_xq * sizeof(kern::gpu::FitqAct128));
              kern::gpu::launch_quantize_fitq_act(nullptr, d_ao, qdim, M_c, qdim,
                                                  d_xq_ref, nullptr, nullptr, nullptr, /*vtq_r64=*/true, /*allow_adapair=*/true);
              kern::gpu::launch_flash_spec_combine_and_fitq_act(
                  nullptr, d_po, d_pm, d_pl, M_c, nh_c, D_c, ns_c,
                  nullptr, 0,
                  d_xq_got, nullptr, nullptr, nullptr, /*vtq_r64=*/true, /*allow_adapair=*/true);
              (void)cudaDeviceSynchronize();
              std::vector<kern::gpu::FitqAct128> hxr(n_xq), hxg(n_xq);
              (void)cudaMemcpy(hxr.data(), d_xq_ref, n_xq * sizeof(kern::gpu::FitqAct128), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(hxg.data(), d_xq_got, n_xq * sizeof(kern::gpu::FitqAct128), cudaMemcpyDeviceToHost);
              if (!vx::arch::ada::device_uses_adapair_s8(-1, nullptr)) {
                std::vector<float> dr(n_xq * 128), dg(n_xq * 128);
                for (size_t bi = 0; bi < n_xq; ++bi) {
                  const auto* vr = reinterpret_cast<const kern::vtq_gpu::VtqAct128*>(&hxr[bi]);
                  const auto* vg = reinterpret_cast<const kern::vtq_gpu::VtqAct128*>(&hxg[bi]);
                  const int8_t* pr = reinterpret_cast<const int8_t*>(vr->qs);
                  const int8_t* pg = reinterpret_cast<const int8_t*>(vg->qs);
                  for (int k = 0; k < 128; ++k) {
                    dr[bi * 128 + k] = static_cast<float>(pr[k]) * vr->scale;
                    dg[bi * 128 + k] = static_cast<float>(pg[k]) * vg->scale;
                  }
                }
                const double cx = cosine_similarity(dr, dg);
                comb_min_cos = std::min(comb_min_cos, cx);
                if (cx < 0.9995) comb_ok = false;
              }
              (void)cudaFree(d_xq_ref);
              (void)cudaFree(d_xq_got);
            }
          }
          (void)cudaFree(d_po); (void)cudaFree(d_pm); (void)cudaFree(d_pl); (void)cudaFree(d_gate);
          (void)cudaFree(d_ao); (void)cudaFree(d_rot_ref); (void)cudaFree(d_rot_got);
          (void)cudaFree(d_sum_ref); (void)cudaFree(d_sum_got);
        }
        if (!comb_ok) ++failures;
        std::printf(" [%s] Fused SplitKV-Combine+Gate+Rot128 (D=128/256/512): min_cos=%.7f\n",
                    comb_ok ? "PASS" : "FAIL", comb_min_cos);
      }

      // (c) Ampere Tensor-Core FP4-KV FlashPrefill Parity vs scalar `k_flash_attention_fp4` (`D=128/256/512` single + `D=256/512` batched)
      {
        bool fp4_tc_ok = true;
        double fp4_min_cos = 1.0;
        for (int D_f : {128, 256, 512}) {
          const int M_f = 64, pfx_f = 64, tot_t = M_f + pfx_f;
          const int nh_f = 8, nhkv_f = 2;
          const float sc_f = 1.0f / std::sqrt(static_cast<float>(D_f));
          const int kv_dim = nhkv_f * D_f;
          std::vector<float> hq(static_cast<size_t>(M_f) * nh_f * D_f);
          for (float& v : hq) v = fnd(frng);
          std::vector<uint8_t> hk(static_cast<size_t>(tot_t) * (kv_dim >> 1));
          std::vector<uint8_t> hv(static_cast<size_t>(tot_t) * (kv_dim >> 1));
          for (uint8_t& b : hk) b = static_cast<uint8_t>(fu8(frng));
          for (uint8_t& b : hv) b = static_cast<uint8_t>(fu8(frng));
          std::vector<__half> hks(static_cast<size_t>(tot_t) * (kv_dim >> 5));
          std::vector<__half> hvs(static_cast<size_t>(tot_t) * (kv_dim >> 5));
          for (__half& h : hks) h = __float2half(0.05f + 0.1f * std::fabs(fnd(frng)));
          for (__half& h : hvs) h = __float2half(0.05f + 0.1f * std::fabs(fnd(frng)));

          float *dq = nullptr, *do_ref = nullptr, *do_tc = nullptr;
          uint8_t *dk = nullptr, *dv = nullptr;
          __half *dks = nullptr, *dvs = nullptr;
          (void)cudaMalloc(&dq, hq.size() * sizeof(float));
          (void)cudaMalloc(&do_ref, hq.size() * sizeof(float));
          (void)cudaMalloc(&do_tc, hq.size() * sizeof(float));
          (void)cudaMalloc(&dk, hk.size());
          (void)cudaMalloc(&dv, hv.size());
          (void)cudaMalloc(&dks, hks.size() * sizeof(__half));
          (void)cudaMalloc(&dvs, hvs.size() * sizeof(__half));
          (void)cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dks, hks.data(), hks.size() * sizeof(__half), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dvs, hvs.data(), hvs.size() * sizeof(__half), cudaMemcpyHostToDevice);

          const dim3 rg(static_cast<unsigned>(nh_f), static_cast<unsigned>(M_f));
          kern::gpu::k_flash_attention_fp4<<<rg, 256>>>(
              dq, dk, dv, dks, dvs, nullptr, nullptr, M_f, pfx_f, nh_f, nhkv_f, D_f,
              sc_f, 0.0f, false, 0, tot_t, nullptr, nullptr, nullptr, do_ref, nullptr, 0, nullptr, nullptr);
          kern::gpu::launch_flash_attention_fp4(
              nullptr, dq, dk, dv, dks, dvs, nullptr, nullptr, 1, M_f, M_f, pfx_f, nh_f, nhkv_f, D_f,
              sc_f, 0.0f, false, 0, tot_t, nullptr, nullptr, nullptr, do_tc, nullptr, 0, nullptr, nullptr);
          (void)cudaDeviceSynchronize();
          std::vector<float> hr(hq.size()), hg(hq.size());
          (void)cudaMemcpy(hr.data(), do_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(hg.data(), do_tc, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
          const double c = cosine_similarity(hr, hg);
          fp4_min_cos = std::min(fp4_min_cos, c);
          if (c < 0.9995) fp4_tc_ok = false;

          if (D_f == 256 || D_f == 512) {
            // Also test batched FP4-KV Tensor-Core Prefill (2 seqs of 40 + 24 tokens with different prefixes)!
            std::vector<kern::gpu::BatchSeqDesc> h_bs = {
                {0, 40, 0, 16},
                {40, 24, 64, 24},
            };
            std::vector<int32_t> h_tsid(64, 0);
            for (int i = 40; i < 64; ++i) h_tsid[static_cast<size_t>(i)] = 1;
            kern::gpu::BatchSeqDesc* d_bs = nullptr;
            int32_t* d_tsid = nullptr;
            (void)cudaMalloc(&d_bs, h_bs.size() * sizeof(kern::gpu::BatchSeqDesc));
            (void)cudaMalloc(&d_tsid, h_tsid.size() * sizeof(int32_t));
            (void)cudaMemcpy(d_bs, h_bs.data(), h_bs.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
            (void)cudaMemcpy(d_tsid, h_tsid.data(), h_tsid.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            kern::gpu::k_flash_attention_fp4<<<rg, 256>>>(
                dq, dk, dv, dks, dvs, d_bs, d_tsid, 64, 24, nh_f, nhkv_f, D_f,
                sc_f, 0.0f, false, 0, tot_t, nullptr, nullptr, nullptr, do_ref, nullptr, 0, nullptr, nullptr);
            kern::gpu::launch_flash_attention_fp4(
                nullptr, dq, dk, dv, dks, dvs, d_bs, d_tsid, 2, 40, 64, 24, nh_f, nhkv_f, D_f,
                sc_f, 0.0f, false, 0, tot_t, nullptr, nullptr, nullptr, do_tc, nullptr, 0, nullptr, nullptr);
            (void)cudaDeviceSynchronize();
            (void)cudaMemcpy(hr.data(), do_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(hg.data(), do_tc, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const double cb = cosine_similarity(hr, hg);
            fp4_min_cos = std::min(fp4_min_cos, cb);
            if (cb < 0.9995) fp4_tc_ok = false;
            (void)cudaFree(d_bs); (void)cudaFree(d_tsid);
          }
          (void)cudaFree(dq); (void)cudaFree(do_ref); (void)cudaFree(do_tc);
          (void)cudaFree(dk); (void)cudaFree(dv); (void)cudaFree(dks); (void)cudaFree(dvs);
        }
        if (!fp4_tc_ok) ++failures;
        std::printf(" [%s] Ampere TC FP4-KV FlashPrefill (D=128/256/512 single + D=256/512 batch): min_cos=%.7f\n",
                    fp4_tc_ok ? "PASS" : "FAIL", fp4_min_cos);
      }

      // (d) End-to-End GGUF Batched Prefill (`prefill_batch`) + Batched CUDA Graph + Paged KV + Fused LM-Argmax Parity!
      {
        auto g4_bp = ref::make_synthetic_gemma4_fitq(
            2, 256, 512, 128, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/32, false);
        axd::plan::PlanOptions po_bp;
        po_bp.max_context = 256;
        po_bp.kv_fp8_or_q8 = true;
        const auto pl_bp = axd::plan::build_split_plan(g4_bp.spec, axd::plan::make_preset_card("rtx3090-24g"), po_bp);
        engine::EngineConfig cfg_s;
        cfg_s.device = device;
        cfg_s.max_context = 256;
        cfg_s.max_slots = 1;
        engine::HybridDenseEngine eng_s(g4_bp, pl_bp, cfg_s);

        engine::EngineConfig cfg_b = cfg_s;
        cfg_b.max_slots = 4;
        cfg_b.paged_kv_pool_tokens = 512;
        engine::HybridDenseEngine eng_b(g4_bp, pl_bp, cfg_b);

        const std::vector<std::vector<int32_t>> prompts = {
            {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77,
             81, 85, 89, 93, 97, 101, 105, 109, 113, 117, 121, 125, 3, 7, 11, 15, 19, 23},
            {2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74, 78,
             82, 86, 90, 94, 98, 102, 106, 110, 114, 118, 122, 126, 4, 8, 12, 16},
        };
        std::vector<int32_t> ref_first(2), ref_next(2);
        std::vector<std::vector<int32_t>> ref_steps(2);
        for (int s = 0; s < 2; ++s) {
          eng_s.reset_kv();
          int32_t tok = eng_s.prefill(prompts[static_cast<size_t>(s)], nullptr);
          ref_first[static_cast<size_t>(s)] = tok;
          for (int step = 0; step < 5; ++step) {
            tok = eng_s.decode_one(tok, nullptr);
            ref_steps[static_cast<size_t>(s)].push_back(tok);
          }
        }
        for (int s = 0; s < 2; ++s) (void)eng_b.prepare_slot_prefix(s, prompts[static_cast<size_t>(s)], false);
        std::array<engine::BatchPrefillSlice, 2> sls = {{
            {0, prompts[0], true},
            {1, prompts[1], true},
        }};
        std::array<int32_t, 2> got_first{};
        const int nfin = eng_b.prefill_batch(sls, got_first.data(), false);
        bool bp_ok = eng_b.supports_batched_prefill() && (nfin == 2) &&
                     (got_first[0] == ref_first[0]) && (got_first[1] == ref_first[1]);
        std::array<int32_t, 2> cur_tok = got_first;
        // Run 5 batched decode steps to exercise eager (step 0) + CUDA Graph capture (step 1) + replay (steps 2..4)!
        for (int step = 0; step < 5; ++step) {
          std::array<engine::BatchSeqWindow, 2> wins = {{
              {0, {cur_tok[0]}, {}},
              {1, {cur_tok[1]}, {}},
          }};
          std::array<int32_t, 2> am{};
          eng_b.evaluate_batch(wins, am.data(), false);
          std::array<engine::BatchSlotCommit, 2> cms = {{
              {0, {0}},
              {1, {0}},
          }};
          eng_b.commit_batch_paths(cms);
          cur_tok = am;
          if (cur_tok[0] != ref_steps[0][static_cast<size_t>(step)] ||
              cur_tok[1] != ref_steps[1][static_cast<size_t>(step)]) {
            bp_ok = false;
          }
        }
        if (!bp_ok) ++failures;
        std::printf(" [%s] GGUF Batched Prefill + Batched CUDA Graph + Paged KV + Fused LM-Argmax Parity (2 seqs x 5 steps)\n",
                    bp_ok ? "PASS" : "FAIL");
      }

      // (e) TP=2 Block-Scaled LL128-F16 / Exact LL128-F32 AllReduce + AllGather + Bulk Row-Scaled FP16 Prefill Collectives
      {
        bool tp2_ok = true;
        double min_cos_ar_f16 = 1.0, min_cos_ar_f32 = 1.0, min_cos_ag_f16 = 1.0, min_cos_bulk = 1.0;

        // 1) Co-scheduled 2-stream LL128 AllReduce & AllGather (M=2, D=2048 -> 8 CTAs/rank, 100% safe on any GPU!)
        constexpr int kM = 2;
        constexpr int kD = 2048;
        constexpr int kN = kM * kD;
        constexpr int kDLoc = 1024;

        std::mt19937 trng(20260901);
        std::normal_distribution<float> tnd(0.0f, 1.0f);
        std::vector<float> h_a(kN), h_b(kN);
        for (int i = 0; i < kN; ++i) {
          // Exercise extreme dynamic range (>16384 AND <1e-2) across 512-elem blocks to force dynamic block scaling!
          const float blk_mul = ((i / 512) % 3 == 0) ? 20000.0f : (((i / 512) % 3 == 1) ? 0.0005f : 1.0f);
          h_a[static_cast<size_t>(i)] = tnd(trng) * blk_mul;
          h_b[static_cast<size_t>(i)] = tnd(trng) * blk_mul;
        }
        std::vector<float> h_ar_ref(kN);
        for (int i = 0; i < kN; ++i) h_ar_ref[static_cast<size_t>(i)] = h_a[static_cast<size_t>(i)] + h_b[static_cast<size_t>(i)];

        std::vector<float> h_ag_ref(kN);
        for (int m = 0; m < kM; ++m) {
          for (int c = 0; c < kDLoc; ++c) {
            h_ag_ref[static_cast<size_t>(m * (2 * kDLoc) + c)] = h_a[static_cast<size_t>(m * kDLoc + c)];
            h_ag_ref[static_cast<size_t>(m * (2 * kDLoc) + kDLoc + c)] = h_b[static_cast<size_t>(m * kDLoc + c)];
          }
        }

        cudaStream_t s0 = nullptr, s1 = nullptr;
        (void)cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
        (void)cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);

        float *da = nullptr, *db = nullptr, *do0 = nullptr, *do1 = nullptr;
        uint32_t *dep0 = nullptr, *dep1 = nullptr, *dto0 = nullptr, *dto1 = nullptr;
        (void)cudaMalloc(&da, kN * sizeof(float));
        (void)cudaMalloc(&db, kN * sizeof(float));
        (void)cudaMalloc(&do0, kN * sizeof(float));
        (void)cudaMalloc(&do1, kN * sizeof(float));
        (void)cudaMalloc(&dep0, sizeof(uint32_t));
        (void)cudaMalloc(&dep1, sizeof(uint32_t));
        (void)cudaMalloc(&dto0, sizeof(uint32_t));
        (void)cudaMalloc(&dto1, sizeof(uint32_t));
        (void)cudaMemcpy(da, h_a.data(), kN * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db, h_b.data(), kN * sizeof(float), cudaMemcpyHostToDevice);

        for (bool exact_f32 : {false, true}) {
          const auto lo = kern::tp2::Ll128RingLayout::make(exact_f32);
          uint8_t* h_ring = nullptr;
          uint8_t* d_ring = nullptr;
          (void)cudaHostAlloc(&h_ring, lo.host_ring_bytes(), cudaHostAllocMapped | cudaHostAllocPortable);
          std::memset(h_ring, 0, lo.host_ring_bytes());
          (void)cudaHostGetDevicePointer(&d_ring, h_ring, 0);
          (void)cudaMemset(dep0, 0, sizeof(uint32_t));
          (void)cudaMemset(dep1, 0, sizeof(uint32_t));
          (void)cudaMemset(dto0, 0, sizeof(uint32_t));
          (void)cudaMemset(dto1, 0, sizeof(uint32_t));

          kern::tp2::k_tp2_bump_epoch<<<1, 1, 0, s0>>>(dep0);
          kern::tp2::k_tp2_bump_epoch<<<1, 1, 0, s1>>>(dep1);
          kern::tp2::launch_tp2_ll128_allreduce(
              /*is_host_ring=*/true, exact_f32, /*add_to_dst=*/false,
              d_ring, d_ring, lo, 0, dep0, 0, da, do0, kN, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
          kern::tp2::launch_tp2_ll128_allreduce(
              /*is_host_ring=*/true, exact_f32, /*add_to_dst=*/false,
              d_ring, d_ring, lo, 1, dep1, 0, db, do1, kN, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
          (void)cudaStreamSynchronize(s0);
          (void)cudaStreamSynchronize(s1);

          uint32_t to0 = 1u, to1 = 1u;
          std::vector<float> ho0(kN), ho1(kN);
          (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
          const bool sym_ar = (ho0 == ho1) && (to0 == 0u) && (to1 == 0u);
          const double cos_ar = cosine_similarity(ho0, h_ar_ref);
          if (exact_f32) min_cos_ar_f32 = std::min(min_cos_ar_f32, cos_ar);
          else min_cos_ar_f16 = std::min(min_cos_ar_f16, cos_ar);
          if (!sym_ar || cos_ar < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;

          // AllGather test on sync_id = 1
          kern::tp2::launch_tp2_ll128_allgather(
              /*is_host_ring=*/true, exact_f32,
              d_ring, d_ring, lo, 0, dep0, 1, da, do0, kM, kDLoc, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
          kern::tp2::launch_tp2_ll128_allgather(
              /*is_host_ring=*/true, exact_f32,
              d_ring, d_ring, lo, 1, dep1, 1, db, do1, kM, kDLoc, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
          (void)cudaStreamSynchronize(s0);
          (void)cudaStreamSynchronize(s1);
          (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
          const bool sym_ag = (ho0 == ho1) && (to0 == 0u) && (to1 == 0u);
          const double cos_ag = cosine_similarity(ho0, h_ag_ref);
          if (!exact_f32) min_cos_ag_f16 = std::min(min_cos_ag_f16, cos_ag);
          if (!sym_ag || cos_ag < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;

          // 1CTA Single-Flag LL128-F16 AllReduce & AllGather (sync_id = 2, 3)
          if (!exact_f32) {
            kern::tp2::k_tp2_ll128_1cta_allreduce_f16<false><<<1, 256, 0, s0>>>(
                d_ring, lo.slice_bytes, lo.flag_byte_off, 0, dep0, 2, da, do0, kN, dto0, 2000ULL * 1000ULL * 1000ULL);
            kern::tp2::k_tp2_ll128_1cta_allreduce_f16<false><<<1, 256, 0, s1>>>(
                d_ring, lo.slice_bytes, lo.flag_byte_off, 1, dep1, 2, db, do1, kN, dto1, 2000ULL * 1000ULL * 1000ULL);
            (void)cudaStreamSynchronize(s0);
            (void)cudaStreamSynchronize(s1);
            (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
            const double cos_1cta_ar = cosine_similarity(ho0, h_ar_ref);
            min_cos_ar_f16 = std::min(min_cos_ar_f16, cos_1cta_ar);
            if ((ho0 != ho1) || to0 != 0u || to1 != 0u || cos_1cta_ar < 0.99999) tp2_ok = false;

            kern::tp2::k_tp2_ll128_1cta_allgather_f16<<<1, 256, 0, s0>>>(
                d_ring, lo.slice_bytes, lo.flag_byte_off, 0, dep0, 3, da, do0, kM, kDLoc, dto0, 2000ULL * 1000ULL * 1000ULL);
            kern::tp2::k_tp2_ll128_1cta_allgather_f16<<<1, 256, 0, s1>>>(
                d_ring, lo.slice_bytes, lo.flag_byte_off, 1, dep1, 3, db, do1, kM, kDLoc, dto1, 2000ULL * 1000ULL * 1000ULL);
            (void)cudaStreamSynchronize(s0);
            (void)cudaStreamSynchronize(s1);
            (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
            const double cos_1cta_ag = cosine_similarity(ho0, h_ag_ref);
            min_cos_ag_f16 = std::min(min_cos_ag_f16, cos_1cta_ag);
            if ((ho0 != ho1) || to0 != 0u || to1 != 0u || cos_1cta_ag < 0.99999) tp2_ok = false;
          }

          // Bounded-CTA Direct-Push P2P (Tier 1 grid=1, Tier 2 grid=8, AND odd tail n=1003 grid=4) via 2 local VRAM inboxes!
          {
            uint8_t* d_inb0 = nullptr;
            uint8_t* d_inb1 = nullptr;
            (void)cudaMalloc(&d_inb0, lo.p2p_inbox_bytes());
            (void)cudaMalloc(&d_inb1, lo.p2p_inbox_bytes());
            (void)cudaMemset(d_inb0, 0, lo.p2p_inbox_bytes());
            (void)cudaMemset(d_inb1, 0, lo.p2p_inbox_bytes());
            for (const int test_g : {1, 8}) {
              const int sid_ar = (test_g == 1) ? 4 : 5;
              const int sid_ag = (test_g == 1) ? 6 : 7;
              kern::tp2::launch_tp2_bounded_allreduce(
                  /*is_host_ring=*/false, exact_f32, /*add_to_dst=*/false, test_g,
                  d_inb1, d_inb0, lo, 0, dep0, sid_ar, da, do0, kN, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
              kern::tp2::launch_tp2_bounded_allreduce(
                  /*is_host_ring=*/false, exact_f32, /*add_to_dst=*/false, test_g,
                  d_inb0, d_inb1, lo, 1, dep1, sid_ar, db, do1, kN, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
              (void)cudaStreamSynchronize(s0);
              (void)cudaStreamSynchronize(s1);
              (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
              const double c_bar = cosine_similarity(ho0, h_ar_ref);
              if (exact_f32) min_cos_ar_f32 = std::min(min_cos_ar_f32, c_bar);
              else min_cos_ar_f16 = std::min(min_cos_ar_f16, c_bar);
              if ((ho0 != ho1) || to0 != 0u || to1 != 0u || c_bar < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;

              kern::tp2::launch_tp2_bounded_allgather(
                  /*is_host_ring=*/false, exact_f32, test_g,
                  d_inb1, d_inb0, lo, 0, dep0, sid_ag, da, do0, kM, kDLoc, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
              kern::tp2::launch_tp2_bounded_allgather(
                  /*is_host_ring=*/false, exact_f32, test_g,
                  d_inb0, d_inb1, lo, 1, dep1, sid_ag, db, do1, kM, kDLoc, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
              (void)cudaStreamSynchronize(s0);
              (void)cudaStreamSynchronize(s1);
              (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
              const double c_bag = cosine_similarity(ho0, h_ag_ref);
              if (!exact_f32) min_cos_ag_f16 = std::min(min_cos_ag_f16, c_bag);
              if ((ho0 != ho1) || to0 != 0u || to1 != 0u || c_bag < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;
            }
            // Odd non-multiple-of-8 tail (n = 1003, grid = 4)
            constexpr int kOddN = 1003;
            kern::tp2::launch_tp2_bounded_allreduce(
                /*is_host_ring=*/false, exact_f32, /*add_to_dst=*/false, 4,
                d_inb1, d_inb0, lo, 0, dep0, 8, da, do0, kOddN, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
            kern::tp2::launch_tp2_bounded_allreduce(
                /*is_host_ring=*/false, exact_f32, /*add_to_dst=*/false, 4,
                d_inb0, d_inb1, lo, 1, dep1, 8, db, do1, kOddN, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
            (void)cudaStreamSynchronize(s0);
            (void)cudaStreamSynchronize(s1);
            std::vector<float> ho0_odd(kOddN), ho1_odd(kOddN), ref_odd(h_ar_ref.begin(), h_ar_ref.begin() + kOddN);
            (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho0_odd.data(), do0, kOddN * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho1_odd.data(), do1, kOddN * sizeof(float), cudaMemcpyDeviceToHost);
            const double c_odd = cosine_similarity(ho0_odd, ref_odd);
            if ((ho0_odd != ho1_odd) || to0 != 0u || to1 != 0u || c_odd < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;

            // Tier 3 P2P DMA 1-thread VRAM flag handshake + timeout fault-latch stale-RX blocking regression!
            kern::tp2::Ll128Flag *df0 = nullptr, *df1 = nullptr;
            (void)cudaMalloc(&df0, sizeof(kern::tp2::Ll128Flag));
            (void)cudaMalloc(&df1, sizeof(kern::tp2::Ll128Flag));
            (void)cudaMemset(df0, 0, sizeof(kern::tp2::Ll128Flag));
            (void)cudaMemset(df1, 0, sizeof(kern::tp2::Ll128Flag));
            kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, s0>>>(df1, df0, dep0, 9, dto0, 2000ULL * 1000ULL * 1000ULL);
            kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, s1>>>(df0, df1, dep1, 9, dto1, 2000ULL * 1000ULL * 1000ULL);
            (void)cudaStreamSynchronize(s0);
            (void)cudaStreamSynchronize(s1);
            (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            if (to0 != 0u || to1 != 0u) tp2_ok = false;

            // Timeout fault-latch: peer never signals (sid=10, 1ms watchdog) -> consumer MUST NOT read stale RX (`13.0f`)!
            if (!exact_f32) {
              constexpr int kToN = 256;
              std::vector<float> h_src_t(kToN, 2.0f), h_rx_stale(kToN, 13.0f), h_dst_init(kToN, 777.0f), h_dst_after(kToN, 0.0f);
              float *dt_src = nullptr, *dt_rx = nullptr, *dt_dst = nullptr;
              (void)cudaMalloc(&dt_src, kToN * sizeof(float));
              (void)cudaMalloc(&dt_rx, kToN * sizeof(float));
              (void)cudaMalloc(&dt_dst, kToN * sizeof(float));
              (void)cudaMemcpy(dt_src, h_src_t.data(), kToN * sizeof(float), cudaMemcpyHostToDevice);
              (void)cudaMemcpy(dt_rx, h_rx_stale.data(), kToN * sizeof(float), cudaMemcpyHostToDevice);
              (void)cudaMemcpy(dt_dst, h_dst_init.data(), kToN * sizeof(float), cudaMemcpyHostToDevice);
              kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, s0>>>(df1, df0, dep0, 10, dto0, 1000ULL * 1000ULL);
              // Subsequent sticky wait with 15s timeout MUST return immediately without stalling,
              // and consumer kernels MUST skip stale RX data!
              kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, s0>>>(df1, df0, dep0, 11, dto0, 15ULL * 1000ULL * 1000ULL * 1000ULL);
              kern::tp2::k_tp2_add_f32<<<1, 256, 0, s0>>>(dt_src, dt_rx, kToN, dt_dst, dto0);
              kern::tp2::k_tp2_unpack_allgather_f32<<<1, 256, 0, s0>>>(dt_src, dt_rx, 1, kToN / 2, dt_dst, dto0);
              (void)cudaStreamSynchronize(s0);
              (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(h_dst_after.data(), dt_dst, kToN * sizeof(float), cudaMemcpyDeviceToHost);
              if (to0 == 0u || h_dst_after != h_dst_init) tp2_ok = false;
              (void)cudaMemset(dto0, 0, sizeof(uint32_t));
              (void)cudaFree(dt_src); (void)cudaFree(dt_rx); (void)cudaFree(dt_dst);
            }
            (void)cudaFree(df0);
            (void)cudaFree(df1);
            (void)cudaFree(d_inb0);
            (void)cudaFree(d_inb1);
          }

          (void)cudaFreeHost(h_ring);
        }

        // 2) Vectorized Row-Scaled FP16 + Block-128 INT8 Host-DMA Pack / Symmetric Add (M=64, D=6656!)
        double min_cos_i8 = 1.0;
        {
          constexpr int bR = 64, bD = 6656, bN = bR * bD;
          std::vector<float> ba(bN), bb(bN), bref(bN);
          for (int r = 0; r < bR; ++r) {
            const float rmul = (r % 3 == 0) ? 10000.0f : ((r % 3 == 1) ? 0.0005f : 1.0f);
            for (int c = 0; c < bD; ++c) {
              const size_t idx = static_cast<size_t>(r) * bD + c;
              ba[idx] = tnd(trng) * rmul;
              bb[idx] = tnd(trng) * rmul;
              bref[idx] = ba[idx] + bb[idx];
            }
          }
          float *dba = nullptr, *dbb = nullptr, *dbout = nullptr, *dsc0 = nullptr, *dsc1 = nullptr;
          __half *dh0 = nullptr, *dh1 = nullptr;
          int8_t *di0 = nullptr, *di1 = nullptr;
          float *dis0 = nullptr, *dis1 = nullptr;
          constexpr int bBlks = bN >> 7;
          (void)cudaMalloc(&dba, bN * sizeof(float));
          (void)cudaMalloc(&dbb, bN * sizeof(float));
          (void)cudaMalloc(&dbout, bN * sizeof(float));
          (void)cudaMalloc(&dsc0, bR * sizeof(float));
          (void)cudaMalloc(&dsc1, bR * sizeof(float));
          (void)cudaMalloc(&dh0, bN * sizeof(__half));
          (void)cudaMalloc(&dh1, bN * sizeof(__half));
          (void)cudaMalloc(&di0, bN * sizeof(int8_t));
          (void)cudaMalloc(&di1, bN * sizeof(int8_t));
          (void)cudaMalloc(&dis0, bBlks * sizeof(float));
          (void)cudaMalloc(&dis1, bBlks * sizeof(float));
          (void)cudaMemcpy(dba, ba.data(), bN * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dbb, bb.data(), bN * sizeof(float), cudaMemcpyHostToDevice);
          kern::tp2::k_tp2_pack_row_scaled_f16_vec<<<bR, 256>>>(dba, bR, bD, dh0, dsc0);
          kern::tp2::k_tp2_pack_row_scaled_f16_vec<<<bR, 256>>>(dbb, bR, bD, dh1, dsc1);
          kern::tp2::k_tp2_add_row_scaled_f16_vec<false><<<((bN >> 3) + 255) / 256, 256>>>(dh0, dsc0, dh1, dsc1, bR, bD, dbout);
          (void)cudaDeviceSynchronize();
          std::vector<float> bgot(bN), bgot_swap(bN);
          (void)cudaMemcpy(bgot.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          min_cos_bulk = cosine_similarity(bgot, bref);
          kern::tp2::k_tp2_add_row_scaled_f16_vec<false><<<((bN >> 3) + 255) / 256, 256>>>(dh1, dsc1, dh0, dsc0, bR, bD, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot_swap.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          if (min_cos_bulk < 0.99999 || std::memcmp(bgot.data(), bgot_swap.data(), bN * sizeof(float)) != 0) tp2_ok = false;

          // Also verify scalar row-scaled F16 swapped-operand bit equality
          kern::tp2::k_tp2_add_row_scaled_f16_sym<<<(bN + 255) / 256, 256>>>(dh0, dsc0, dh1, dsc1, bR, bD, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          kern::tp2::k_tp2_add_row_scaled_f16_sym<<<(bN + 255) / 256, 256>>>(dh1, dsc1, dh0, dsc0, bR, bD, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot_swap.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          if (std::memcmp(bgot.data(), bgot_swap.data(), bN * sizeof(float)) != 0) tp2_ok = false;

          // Block-128 INT8 swapped-operand bit equality (0 mismatches across Rank 0 vs Rank 1!)
          kern::tp2::k_tp2_pack_blk128_i8<<<(bBlks + 7) / 8, 256>>>(dba, bN, di0, dis0);
          kern::tp2::k_tp2_pack_blk128_i8<<<(bBlks + 7) / 8, 256>>>(dbb, bN, di1, dis1);
          kern::tp2::k_tp2_add_blk128_i8_sym<false><<<((bN >> 2) + 255) / 256, 256>>>(di0, dis0, di1, dis1, bN, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          min_cos_i8 = cosine_similarity(bgot, bref);
          kern::tp2::k_tp2_add_blk128_i8_sym<false><<<((bN >> 2) + 255) / 256, 256>>>(di1, dis1, di0, dis0, bN, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot_swap.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          if (min_cos_i8 < 0.9995 || std::memcmp(bgot.data(), bgot_swap.data(), bN * sizeof(float)) != 0) tp2_ok = false;

          (void)cudaFree(dba); (void)cudaFree(dbb); (void)cudaFree(dbout);
          (void)cudaFree(dsc0); (void)cudaFree(dsc1); (void)cudaFree(dh0); (void)cudaFree(dh1);
          (void)cudaFree(di0); (void)cudaFree(di1); (void)cudaFree(dis0); (void)cudaFree(dis1);
        }

        (void)cudaFree(da); (void)cudaFree(db); (void)cudaFree(do0); (void)cudaFree(do1);
        (void)cudaFree(dep0); (void)cudaFree(dep1); (void)cudaFree(dto0); (void)cudaFree(dto1);
        (void)cudaStreamDestroy(s0); (void)cudaStreamDestroy(s1);

        if (!tp2_ok) ++failures;
        std::printf(" [%s] TP=2 LL128-F16/F32 + 1CTA-LL128 + Vec-F16 & Blk128-I8 Host-DMA (ar16=%.7f, ar32=%.7f, ag16=%.7f, f16=%.7f, i8=%.7f)\n",
                    tp2_ok ? "PASS" : "FAIL", min_cos_ar_f16, min_cos_ar_f32, min_cos_ag_f16, min_cos_bulk, min_cos_i8);
      }
      kern::gpu::release_fitq_sp_scratch(nullptr);
    }

    // ---- Suite 14: Post-Hoc Conditional Memory Engram Adapter Fused CUDA Kernel Parity (Muse-30B D=6656, C=1536) ----
    {
      const int eM = 7;
      const int eD = 6656;
      const int eC = 1536;
      const float eAlpha = 0.2f;
      std::mt19937 eng_rng(260829327u);
      std::normal_distribution<float> nd(0.0f, 0.25f);
      std::vector<float> h_u(static_cast<size_t>(eM) * eD);
      std::vector<float> h_c(static_cast<size_t>(eM) * eC);
      std::vector<uint8_t> h_act = {1u, 0u, 1u, 1u, 0u, 1u, 0u};
      std::vector<__half> h_wp(static_cast<size_t>(eD) * eC);
      std::vector<float> h_wm(static_cast<size_t>(eC));
      std::vector<float> h_wu(static_cast<size_t>(eD));
      for (auto& v : h_u) v = nd(eng_rng);
      for (auto& v : h_c) v = nd(eng_rng);
      for (int m = 0; m < eM; ++m) {
        if (h_act[static_cast<size_t>(m)] == 0u) {
          std::fill(h_c.begin() + static_cast<size_t>(m) * eC, h_c.begin() + static_cast<size_t>(m + 1) * eC, 0.0f);
        }
      }
      for (auto& v : h_wp) v = __float2half(nd(eng_rng) * 0.2f);
      for (auto& v : h_wm) v = nd(eng_rng) * 0.1f;
      for (auto& v : h_wu) v = nd(eng_rng) * 0.1f;

      std::vector<float> h_ref = h_u;
      const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(eD));
      for (int m = 0; m < eM; ++m) {
        if (h_act[static_cast<size_t>(m)] == 0u) continue;
        std::vector<double> mem_m(static_cast<size_t>(eD), 0.0);
        for (int d = 0; d < eD; ++d) {
          double acc = 0.0;
          for (int k = 0; k < eC; ++k) {
            acc += static_cast<double>(h_c[static_cast<size_t>(m) * eC + k]) *
                   static_cast<double>(__half2float(h_wp[static_cast<size_t>(d) * eC + k]));
          }
          mem_m[static_cast<size_t>(d)] = acc;
        }
        double s_cm = 0.0;
        for (int k = 0; k < eC; ++k) s_cm += static_cast<double>(h_c[static_cast<size_t>(m) * eC + k]) * h_wm[k];
        double s_dot = 0.0;
        for (int d = 0; d < eD; ++d) {
          s_dot += static_cast<double>(h_u[static_cast<size_t>(m) * eD + d]) * h_wu[d] * mem_m[static_cast<size_t>(d)];
        }
        const double z = s_cm + s_dot * inv_sqrt_d;
        const double g = 1.0 / (1.0 + std::exp(-z));
        const double sc = static_cast<double>(eAlpha) * g;
        for (int d = 0; d < eD; ++d) {
          h_ref[static_cast<size_t>(m) * eD + d] =
              static_cast<float>(static_cast<double>(h_u[static_cast<size_t>(m) * eD + d]) + sc * mem_m[static_cast<size_t>(d)]);
        }
      }

      float *d_eu = nullptr, *d_ec = nullptr, *d_emem = nullptr, *d_ewm = nullptr, *d_ewu = nullptr;
      uint8_t* d_eact = nullptr;
      __half* d_ewp = nullptr;
      (void)cudaMalloc(&d_eu, h_u.size() * sizeof(float));
      (void)cudaMalloc(&d_ec, h_c.size() * sizeof(float));
      (void)cudaMalloc(&d_eact, h_act.size() * sizeof(uint8_t));
      (void)cudaMalloc(&d_ewp, h_wp.size() * sizeof(__half));
      (void)cudaMalloc(&d_ewm, h_wm.size() * sizeof(float));
      (void)cudaMalloc(&d_ewu, h_wu.size() * sizeof(float));
      (void)cudaMalloc(&d_emem, h_u.size() * sizeof(float));
      (void)cudaMemcpy(d_eu, h_u.data(), h_u.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_ec, h_c.data(), h_c.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_eact, h_act.data(), h_act.size() * sizeof(uint8_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_ewp, h_wp.data(), h_wp.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_ewm, h_wm.data(), h_wm.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_ewu, h_wu.data(), h_wu.size() * sizeof(float), cudaMemcpyHostToDevice);

      kern::gpu::launch_engram_adapter_inject(
          nullptr, d_eu, eD, d_ec, d_eact, d_ewp, d_ewm, d_ewu, d_emem, eM, eD, eC, eAlpha);
      (void)cudaDeviceSynchronize();
      std::vector<float> h_out(h_u.size());
      (void)cudaMemcpy(h_out.data(), d_eu, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

      float max_act_diff = 0.0f;
      float max_ood_diff = 0.0f;
      for (int m = 0; m < eM; ++m) {
        for (int d = 0; d < eD; ++d) {
          const size_t idx = static_cast<size_t>(m) * eD + d;
          const float diff = std::fabs(h_out[idx] - h_ref[idx]);
          if (h_act[static_cast<size_t>(m)] != 0u) max_act_diff = std::max(max_act_diff, diff);
          else max_ood_diff = std::max(max_ood_diff, diff);
        }
      }
      const bool ok_eg = (max_act_diff < 5e-5f) && (max_ood_diff == 0.0f);
      if (!ok_eg) ++failures;
      std::printf(" [%s] Fused Engram Adapter Kernel (M=%d, D=%d, C=%d): act_max_diff=%.2e, ood_zero_diff=%.1e\n",
                  ok_eg ? "PASS" : "FAIL", eM, eD, eC, max_act_diff, max_ood_diff);
      (void)cudaFree(d_eu); (void)cudaFree(d_ec); (void)cudaFree(d_eact);
      (void)cudaFree(d_ewp); (void)cudaFree(d_ewm); (void)cudaFree(d_ewu); (void)cudaFree(d_emem);
    }

    // ---- Suite 14b: End-to-End HybridDenseEngine Engram Adapter (1-GPU & TP=2: OOD 0-KL + Prefill/Decode/Tree Parity) ----
    {
      const auto rw_eg = ref::make_synthetic_muse_glimmer_fitq(
          4, 512, 1024, 256, static_cast<uint32_t>(vx::GgmlType::VTQ_T4), 16, true);
      const int V = rw_eg.spec.n_vocab;
      const int D = rw_eg.spec.n_embd;

      auto ad = std::make_shared<model::EngramAdapter>();
      ad->hidden_size = D;
      ad->table_size = 197;
      ad->per_hash_dim = 8;
      ad->num_hashes = 4;
      ad->alpha = 0.25f;
      ad->hash_mode = 1u;
      ad->ngram_orders = {2, 3};
      ad->prev_ngram_orders = {3};
      ad->inject_layers = {1, 3};
      ad->num_groups = 3;
      ad->num_tables = 12;
      ad->concat_dim = 96;
      ad->occ_row_bytes = (ad->table_size + 7) / 8;
      ad->max_history_need = 3;
      ad->occ_bits.assign(static_cast<size_t>(ad->num_tables) * static_cast<size_t>(ad->occ_row_bytes), 0u);
      ad->tables_fp16.resize(static_cast<size_t>(ad->num_tables) * static_cast<size_t>(ad->table_size) *
                             static_cast<size_t>(ad->per_hash_dim));
      std::mt19937 eg_rng(20261223u);
      std::normal_distribution<float> eg_nd(0.0f, 0.5f);
      for (auto& h : ad->tables_fp16) {
        const __half hv = __float2half(eg_nd(eg_rng));
        std::memcpy(&h, &hv, sizeof(uint16_t));
      }
      for (int l : ad->inject_layers) {
        model::EngramLayerWeights lw;
        lw.layer = l;
        lw.w_proj_fp16.resize(static_cast<size_t>(D) * static_cast<size_t>(ad->concat_dim));
        for (auto& h : lw.w_proj_fp16) {
          const __half hv = __float2half(eg_nd(eg_rng) * 0.5f);
          std::memcpy(&h, &hv, sizeof(uint16_t));
        }
        lw.w_m_f32.resize(static_cast<size_t>(ad->concat_dim));
        for (auto& v : lw.w_m_f32) v = eg_nd(eg_rng);
        lw.w_u_f32.resize(static_cast<size_t>(D));
        for (auto& v : lw.w_u_f32) v = eg_nd(eg_rng);
        ad->layers.push_back(std::move(lw));
      }

      const std::vector<int32_t> id_toks = {11, 22, 33, 44, 55, 66, 77, 88};
      const std::vector<int32_t> ood_toks = {101, 102, 103, 104, 105, 106};
      auto mark_b = [&](int ti, int32_t b) {
        ad->occ_bits[static_cast<size_t>(ti) * static_cast<size_t>(ad->occ_row_bytes) + static_cast<size_t>(b >> 3)] |=
            static_cast<uint8_t>(1u << (b & 7));
      };
      for (size_t t = 1; t < id_toks.size(); ++t) {
        int32_t rev2[2] = {id_toks[t], id_toks[t - 1]};
        for (int h = 0; h < ad->num_hashes; ++h) mark_b(h, ad->hash_ngram(rev2, 2, h, false));
        if (t >= 2) {
          int32_t rev3[3] = {id_toks[t], id_toks[t - 1], id_toks[t - 2]};
          for (int h = 0; h < ad->num_hashes; ++h) mark_b(4 + h, ad->hash_ngram(rev3, 3, h, false));
        }
        if (t >= 3) {
          int32_t prev3[3] = {id_toks[t - 1], id_toks[t - 2], id_toks[t - 3]};
          for (int h = 0; h < ad->num_hashes; ++h) mark_b(8 + h, ad->hash_ngram(prev3, 3, h, true));
        }
      }

      plan::HardwareEnvelope hw1 = plan::make_preset_card("v100-16g");
      plan::PlanOptions po1;
      po1.max_context = 128;
      po1.kv_fp8_or_q8 = false;
      po1.drafter_vram_bytes = 0;
      const auto sp1 = plan::build_split_plan(rw_eg.spec, hw1, po1);
      engine::EngineConfig c_base;
      c_base.device = device;
      c_base.max_context = 128;
      c_base.exact_fp32_fitq = true;
      engine::EngineConfig c_eg = c_base;
      c_eg.engram_adapter = ad;

      engine::HybridDenseEngine eng_base(rw_eg, sp1, c_base);
      engine::HybridDenseEngine eng_eg(rw_eg, sp1, c_eg);

      std::vector<float> l_base(static_cast<size_t>(V)), l_eg(static_cast<size_t>(V));
      (void)eng_base.prefill(ood_toks, l_base.data());
      (void)eng_eg.prefill(ood_toks, l_eg.data());
      const double ood_kl = kl_divergence_logits(l_base.data(), l_eg.data(), V);

      eng_base.reset_kv();
      eng_eg.reset_kv();
      std::vector<float> id_base(static_cast<size_t>(V)), id_pf(static_cast<size_t>(V)), id_dec(static_cast<size_t>(V));
      (void)eng_base.prefill(id_toks, id_base.data());
      (void)eng_eg.prefill(id_toks, id_pf.data());
      const double id_shift_kl = kl_divergence_logits(id_base.data(), id_pf.data(), V);

      eng_eg.reset_kv();
      for (int32_t tk : id_toks) (void)eng_eg.decode_one(tk, id_dec.data());
      const double pf_vs_dec_kl = kl_divergence_logits(id_pf.data(), id_dec.data(), V);

      eng_eg.reset_kv();
      (void)eng_eg.prefill(std::span<const int32_t>(id_toks.data(), 5), nullptr);
      engine::TreeWindow tw;
      tw.tokens = {id_toks[5], id_toks[6], id_toks[7]};
      tw.parent = {-1, 0, 1};
      std::vector<float> tree_l(3u * static_cast<size_t>(V));
      eng_eg.evaluate_tree(tw, nullptr, tree_l.data(), nullptr);
      const double pf_vs_tree_kl = kl_divergence_logits(id_pf.data(), tree_l.data() + 2u * static_cast<size_t>(V), V);

      double tp_kl = 0.0;
      int dev_cnt = 0;
      const bool run_tp2 = (device == 0) && (cudaGetDeviceCount(&dev_cnt) == cudaSuccess) && (dev_cnt >= 2);
      if (run_tp2) {
        plan::PlanOptions po2 = po1;
        po2.devices = {0, 1};
        po2.parallel_pref = plan::ParallelPref::TensorParallel;
        po2.tp_world = 2;
        const auto sp2 = plan::build_split_plan(rw_eg.spec, hw1, po2);
        engine::EngineConfig c_tp = c_eg;
        c_tp.devices = {0, 1};
        c_tp.parallel_pref = plan::ParallelPref::TensorParallel;
        engine::HybridDenseEngine eng_tp(rw_eg, sp2, c_tp);
        std::vector<float> tp_pf(static_cast<size_t>(V)), tp_dec(static_cast<size_t>(V));
        (void)eng_tp.prefill(id_toks, tp_pf.data());
        tp_kl = kl_divergence_logits(id_pf.data(), tp_pf.data(), V);
        eng_tp.reset_kv();
        for (int32_t tk : id_toks) (void)eng_tp.decode_one(tk, tp_dec.data());
        tp_kl = std::max(tp_kl, kl_divergence_logits(id_pf.data(), tp_dec.data(), V));
      }

      const bool ok_e2e = (ood_kl < 1e-12) && (id_shift_kl > 1e-5) &&
                          (pf_vs_dec_kl < 1e-6) && (pf_vs_tree_kl < 1e-6) && (tp_kl < 1e-5);
      if (!ok_e2e) ++failures;
      std::printf(
          " [%s] End-to-End Engram Adapter (1-GPU & TP=%d): ood_KL=%.1e | id_shift_KL=%.2e | pf_vs_dec=%.1e | pf_vs_tree=%.1e | tp_KL=%.1e\n",
          ok_e2e ? "PASS" : "FAIL", run_tp2 ? 2 : 1, ood_kl, id_shift_kl, pf_vs_dec_kl, pf_vs_tree_kl, tp_kl);
    }
  }

#if defined(CX_ARCH_PACK_TURING)
  // ---- TuringQ (TQ4) Bit-Sliced W4xA8 (IMMA.8832) Parity (cos >= 0.9999) + Throughput Microbench ----
  if (prop.major * 10 + prop.minor >= 75) {
    using namespace vx::arch::turingq;
    std::mt19937 tq_rng(20261225u);
    std::normal_distribution<float> tq_nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> tq_s4(-7, 7);

    // 1. Exact dequantized TQ4 W4xA8 parity on non-aligned tail shape (M=135, N=37, K=512) & aligned (M=512, N=64, K=1024)
    auto run_tq4_parity = [&](int M_t, int N_t, int K_t, bool apply_fwht) -> VecMatchStats {
      const int nb128 = K_t / 128;
      std::vector<float> h_x(static_cast<size_t>(N_t) * K_t);
      for (float& v : h_x) v = tq_nd(tq_rng) * 2.0f;

      std::vector<Tq4Block16x128> h_wblk(tq4_num_blocks(M_t, K_t));
      std::vector<float> h_w_deq(static_cast<size_t>(M_t) * K_t, 0.0f);
      if (apply_fwht) {
        std::vector<float> h_wf(static_cast<size_t>(M_t) * K_t);
        for (float& v : h_wf) v = tq_nd(tq_rng) * 0.5f;
        pack_turingq_tq4_weights(h_wf.data(), M_t, K_t, h_wblk.data(), /*apply_fwht=*/true);
        // Reconstruct exact quantized rotated weights for golden CPU dot product against FWHT(x)
        for (int r = 0; r < M_t; ++r) {
          for (int b = 0; b < nb128; ++b) {
            float tmp[128];
            std::memcpy(tmp, h_wf.data() + static_cast<size_t>(r) * K_t + static_cast<size_t>(b) * 128, 128 * sizeof(float));
            fwht128_sign_host(tmp);
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(tmp[i]));
            const float sc = (amax > 0.0f) ? __half2float(__float2half_rn(amax / 7.0f)) : 0.0f;
            const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            for (int i = 0; i < 128; ++i) {
              const int qi = std::max(-7, std::min(7, static_cast<int>(std::lrintf(tmp[i] * inv))));
              h_w_deq[static_cast<size_t>(r) * K_t + static_cast<size_t>(b) * 128 + i] = static_cast<float>(qi) * sc;
            }
          }
        }
      } else {
        std::vector<int8_t> h_qs4(static_cast<size_t>(M_t) * K_t);
        std::vector<float> h_sc(static_cast<size_t>(M_t) * nb128);
        for (int8_t& v : h_qs4) v = static_cast<int8_t>(tq_s4(tq_rng));
        for (float& s : h_sc) s = 0.02f + 0.08f * std::fabs(tq_nd(tq_rng));
        pack_turingq_tq4_from_s4(h_qs4.data(), h_sc.data(), M_t, K_t, h_wblk.data());
        for (int r = 0; r < M_t; ++r) {
          for (int b = 0; b < nb128; ++b) {
            const float sc = __half2float(__float2half_rn(h_sc[static_cast<size_t>(r) * nb128 + b]));
            for (int i = 0; i < 128; ++i) {
              h_w_deq[static_cast<size_t>(r) * K_t + static_cast<size_t>(b) * 128 + i] =
                  static_cast<float>(h_qs4[static_cast<size_t>(r) * K_t + static_cast<size_t>(b) * 128 + i]) * sc;
            }
          }
        }
      }

      std::vector<float> h_x_rot = h_x;
      if (apply_fwht) {
        for (int n = 0; n < N_t; ++n) {
          for (int b = 0; b < nb128; ++b) {
            float tmp[128];
            std::memcpy(tmp, h_x_rot.data() + static_cast<size_t>(n) * K_t + static_cast<size_t>(b) * 128, 128 * sizeof(float));
            fwht128_sign_host(tmp);
            std::memcpy(h_x_rot.data() + static_cast<size_t>(n) * K_t + static_cast<size_t>(b) * 128, tmp, 128 * sizeof(float));
          }
        }
      }
      std::vector<float> h_ref(static_cast<size_t>(N_t) * M_t, 0.0f);
      for (int n = 0; n < N_t; ++n) {
        for (int r = 0; r < M_t; ++r) {
          double acc = 0.0;
          const float* xr = h_x_rot.data() + static_cast<size_t>(n) * K_t;
          const float* wr = h_w_deq.data() + static_cast<size_t>(r) * K_t;
          for (int k = 0; k < K_t; ++k) acc += static_cast<double>(xr[k]) * wr[k];
          h_ref[static_cast<size_t>(n) * M_t + r] = static_cast<float>(acc);
        }
      }

      Tq4Block16x128* d_w = nullptr;
      Tq4Act128BS* d_act = nullptr;
      float *d_x = nullptr, *d_y = nullptr;
      (void)cudaMalloc(&d_w, h_wblk.size() * sizeof(Tq4Block16x128));
      (void)cudaMalloc(&d_act, static_cast<size_t>(N_t) * nb128 * sizeof(Tq4Act128BS));
      (void)cudaMalloc(&d_x, h_x.size() * sizeof(float));
      (void)cudaMalloc(&d_y, h_ref.size() * sizeof(float));
      (void)cudaMemcpy(d_w, h_wblk.data(), h_wblk.size() * sizeof(Tq4Block16x128), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemset(d_y, 0, h_ref.size() * sizeof(float));

      launch_turingq_tq4_gemm(d_w, d_x, K_t, d_act, M_t, N_t, K_t, d_y, M_t, nullptr,
                              /*force_w4a4=*/false, apply_fwht);
      const cudaError_t err = cudaDeviceSynchronize();
      std::vector<float> h_got(h_ref.size(), 0.0f);
      if (err == cudaSuccess) {
        (void)cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      }
      (void)cudaFree(d_w); (void)cudaFree(d_act); (void)cudaFree(d_x); (void)cudaFree(d_y);
      return (err == cudaSuccess) ? eval_vec_match(h_ref, h_got) : VecMatchStats{};
    };

    const auto st_tail = run_tq4_parity(135, 37, 512, /*apply_fwht=*/false);
    const auto st_fwht = run_tq4_parity(512, 64, 1024, /*apply_fwht=*/true);

    // 2. TuringQ TQ4 W4xA8 & W4xA4 throughput microbench (M=4096, N=512, K=4096)
    const int Mb = 4096, Nb = 512, Kb = 4096;
    const size_t wb_cnt = tq4_num_blocks(Mb, Kb);
    Tq4Block16x128* d_wb = nullptr;
    Tq4Act128BS* d_ab = nullptr;
    float *d_xb = nullptr, *d_yb = nullptr;
    double tops_w4a8 = 0.0, tops_w4a4 = 0.0;
    bool bench_ok = false;
    if (cudaMalloc(&d_wb, wb_cnt * sizeof(Tq4Block16x128)) == cudaSuccess &&
        cudaMalloc(&d_ab, static_cast<size_t>(Nb) * (Kb / 128) * sizeof(Tq4Act128BS)) == cudaSuccess &&
        cudaMalloc(&d_xb, static_cast<size_t>(Nb) * Kb * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&d_yb, static_cast<size_t>(Nb) * Mb * sizeof(float)) == cudaSuccess) {
      (void)cudaMemset(d_wb, 0x35, wb_cnt * sizeof(Tq4Block16x128));
      (void)cudaMemset(d_xb, 0, static_cast<size_t>(Nb) * Kb * sizeof(float));
      cudaEvent_t ev0{}, ev1{};
      (void)cudaEventCreate(&ev0);
      (void)cudaEventCreate(&ev1);
      const double ops = 2.0 * static_cast<double>(Mb) * Nb * Kb;
      auto bench_mode = [&](bool w4a4) -> double {
        for (int i = 0; i < 3; ++i) {
          launch_turingq_tq4_gemm(d_wb, d_xb, Kb, d_ab, Mb, Nb, Kb, d_yb, Mb, nullptr, w4a4, true);
        }
        (void)cudaEventRecord(ev0, nullptr);
        constexpr int kIters = 10;
        for (int i = 0; i < kIters; ++i) {
          launch_turingq_tq4_gemm(d_wb, d_xb, Kb, d_ab, Mb, Nb, Kb, d_yb, Mb, nullptr, w4a4, true);
        }
        (void)cudaEventRecord(ev1, nullptr);
        if (cudaEventSynchronize(ev1) != cudaSuccess) return 0.0;
        float ms = 0.0f;
        (void)cudaEventElapsedTime(&ms, ev0, ev1);
        return (ms > 0.0f) ? (ops * kIters / (static_cast<double>(ms) * 1e9)) : 0.0;
      };
      tops_w4a8 = bench_mode(false);
      tops_w4a4 = bench_mode(true);
      bench_ok = (tops_w4a8 > 0.0) && (tops_w4a4 > 0.0) && (cudaGetLastError() == cudaSuccess);
      (void)cudaEventDestroy(ev0);
      (void)cudaEventDestroy(ev1);
    }
    if (d_wb) (void)cudaFree(d_wb);
    if (d_ab) (void)cudaFree(d_ab);
    if (d_xb) (void)cudaFree(d_xb);
    if (d_yb) (void)cudaFree(d_yb);

    const bool ok_tq4 = vec_match_ok(st_tail, 0.9999, 2e-2) &&
                        vec_match_ok(st_fwht, 0.9999, 2e-2) && bench_ok;
    if (!ok_tq4) ++failures;
    std::printf(
        " [%s] TuringQ TQ4 Bit-Sliced W4xA8 (IMMA.8832): tail(135x37x512) cos=%.6f relL2=%.2e | FWHT(512x64x1024) cos=%.6f relL2=%.2e | microbench(4096x512x4096): W4A8=%.1f TOPS, W4A4=%.1f TOPS\n",
        ok_tq4 ? "PASS" : "FAIL", st_tail.cos, st_tail.rel_l2, st_fwht.cos, st_fwht.rel_l2, tops_w4a8, tops_w4a4);
  }
#endif

  // Paged-SWA non-zero physical block regression test (D=128, is_sliding=true):
  // Poisons physical blocks [0..15] while mapping logical blocks [0..9] to [16..25] so any kernel that
  // skips `block_table` for sliding-window layers reads poisoned slot-0 KV and immediately fails!
  {
    constexpr int n_h = 32, n_hkv = 2, D = 128, swa_w = 64, pfx = 96, M_pf = 48, M_sp = 4;
    constexpr int n_log_blks = (pfx + M_pf + 15) / 16;  // 9 logical blocks
    constexpr int phys_off = 16;
    constexpr int tot_phys_rows = (phys_off + n_log_blks + 2) * 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng_swa(0x57A128u);
    std::uniform_real_distribution<float> uq(-0.8f, 0.8f);
    std::uniform_int_distribution<int> ui8(-90, 90);
    std::vector<float> h_q(static_cast<size_t>(M_pf) * n_h * D);
    for (float& v : h_q) v = uq(rng_swa);
    std::vector<int8_t> h_k(static_cast<size_t>(tot_phys_rows) * n_hkv * D, static_cast<int8_t>(120));
    std::vector<int8_t> h_v(static_cast<size_t>(tot_phys_rows) * n_hkv * D, static_cast<int8_t>(-120));
    std::vector<__half> h_ks(static_cast<size_t>(tot_phys_rows) * n_hkv, __float2half_rn(0.5f));
    std::vector<__half> h_vs(static_cast<size_t>(tot_phys_rows) * n_hkv, __float2half_rn(0.5f));
    // Fill actual mapped physical rows [phys_off*16 .. (phys_off+n_log_blks)*16) with distinct random KV.
    for (int r = phys_off * 16; r < (phys_off + n_log_blks) * 16; ++r) {
      for (int h = 0; h < n_hkv; ++h) {
        const size_t hidx = static_cast<size_t>(r) * n_hkv + h;
        h_ks[hidx] = __float2half_rn(0.015f + 0.002f * static_cast<float>(r & 7));
        h_vs[hidx] = __float2half_rn(0.012f + 0.002f * static_cast<float>((r + h) & 7));
        for (int d = 0; d < D; ++d) {
          h_k[hidx * D + d] = static_cast<int8_t>(ui8(rng_swa));
          h_v[hidx * D + d] = static_cast<int8_t>(ui8(rng_swa));
        }
      }
    }
    std::vector<int32_t> h_bt(n_log_blks);
    for (int b = 0; b < n_log_blks; ++b) h_bt[static_cast<size_t>(b)] = phys_off + b;
    std::vector<int32_t> h_pos(M_pf);
    for (int m = 0; m < M_pf; ++m) h_pos[static_cast<size_t>(m)] = pfx + m;
    std::vector<uint32_t> h_tm(M_sp);
    for (int m = 0; m < M_sp; ++m) h_tm[static_cast<size_t>(m)] = (1u << (m + 1)) - 1u;

    float *d_q = nullptr, *d_of = nullptr, *d_or = nullptr;
    int8_t *d_k = nullptr, *d_v = nullptr;
    __half *d_ks = nullptr, *d_vs = nullptr;
    int32_t *d_bt = nullptr, *d_pos = nullptr;
    uint32_t* d_tm = nullptr;
    cudaMalloc(&d_q, h_q.size() * sizeof(float));
    cudaMalloc(&d_of, h_q.size() * sizeof(float));
    cudaMalloc(&d_or, h_q.size() * sizeof(float));
    cudaMalloc(&d_k, h_k.size());
    cudaMalloc(&d_v, h_v.size());
    cudaMalloc(&d_ks, h_ks.size() * sizeof(__half));
    cudaMalloc(&d_vs, h_vs.size() * sizeof(__half));
    cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
    cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t));
    cudaMalloc(&d_tm, h_tm.size() * sizeof(uint32_t));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tm, h_tm.data(), h_tm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

    // 1) Prefill (M=48) with paged SWA block_table (ring_cap=swa_w+M_pf, physical blocks offset +16)
    kern::gpu::launch_flash_attention<true>(
        nullptr, d_q, d_k, d_v, M_pf, pfx, n_h, n_hkv, D,
        scale, 0.0f, true, swa_w, swa_w + M_pf, d_pos, nullptr, nullptr, d_of, d_ks, d_vs,
        nullptr, nullptr, d_bt, nullptr);
    kern::gpu::k_flash_tree_attention<true><<<dim3(n_h, M_pf), 256>>>(
        d_q, d_k, d_v, M_pf, pfx, n_h, n_hkv, D,
        scale, 0.0f, true, swa_w, swa_w + M_pf, d_pos, nullptr, nullptr, d_or, d_ks, d_vs,
        nullptr, d_bt, nullptr);
    const cudaError_t e_pf = cudaDeviceSynchronize();
    std::vector<float> of_pf(h_q.size()), or_pf(h_q.size());
    cudaMemcpy(of_pf.data(), d_of, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(or_pf.data(), d_or, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    const double cos_pf = cosine_similarity(of_pf, or_pf);

    // 2) Spec/Decode (M=4) with paged SWA block_table
    kern::gpu::launch_flash_attention<true>(
        nullptr, d_q, d_k, d_v, M_sp, pfx, n_h, n_hkv, D,
        scale, 0.0f, true, swa_w, swa_w + M_pf, d_pos, nullptr, d_tm, d_of, d_ks, d_vs,
        nullptr, nullptr, d_bt, nullptr);
    kern::gpu::k_flash_tree_attention<true><<<dim3(n_h, M_sp), 256>>>(
        d_q, d_k, d_v, M_sp, pfx, n_h, n_hkv, D,
        scale, 0.0f, true, swa_w, swa_w + M_pf, d_pos, nullptr, d_tm, d_or, d_ks, d_vs,
        nullptr, d_bt, nullptr);
    const cudaError_t e_sp = cudaDeviceSynchronize();
    std::vector<float> of_sp(static_cast<size_t>(M_sp) * n_h * D), or_sp(static_cast<size_t>(M_sp) * n_h * D);
    cudaMemcpy(of_sp.data(), d_of, of_sp.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(or_sp.data(), d_or, or_sp.size() * sizeof(float), cudaMemcpyDeviceToHost);
    const double cos_sp = cosine_similarity(of_sp, or_sp);

    const bool ok_pswa = (e_pf == cudaSuccess) && (e_sp == cudaSuccess) && (cos_pf > 0.9999) && (cos_sp > 0.9999);
    if (!ok_pswa) ++failures;
    std::printf(" [%s] Paged-SWA Non-Zero Block Table (d128, off=+%d): Prefill cos=%.7f | Spec cos=%.7f\n",
                ok_pswa ? "PASS" : "FAIL", phys_off, cos_pf, cos_sp);

    cudaFree(d_q); cudaFree(d_of); cudaFree(d_or);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(d_bt); cudaFree(d_pos); cudaFree(d_tm);
  }

  failures += axd::spec::run_dflash_svd_and_ddtree_kcheck(device);
  failures += vx::dense_fitq2::run_fitq2_synthetic_kcheck(device);
#if defined(CX_ARCH_PACK_HOPPER)
  failures += vx::arch::hopper::run_hopper_sm90_kcheck(device);
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
  failures += vx::arch::blackwell::run_blackwell_wave4_kcheck(device);
#else
  {
    // Portable Wave 4 fail-closed & deterministic Split-K fallback verification on non-Blackwell builds (sm_70..90a).
    const auto info = vx::gpu::query_device_exec_info(device);
    const auto caps = vx::arch::blackwell::query_blackwell_silicon_caps(
        info.cc_major, info.cc_minor, info.acc_f32_halved, info.optin_smem_bytes);
    const bool has_tma_bin = vx::arch::blackwell::compiled_binary_has_tma_reduce_add();
    const auto p_det = vx::arch::blackwell::plan_blackwell_splitk_tma_reduce(
        info.cc, has_tma_bin, /*det_mode=*/true, /*split_k=*/4, /*n_segs=*/1,
        /*elem_bytes=*/4, 0x1000u, 8, 256, 256, /*accumulate=*/false, /*linear_epilogue=*/true);
    const auto p_live = vx::arch::blackwell::plan_blackwell_splitk_tma_reduce(
        info.cc, has_tma_bin, /*det_mode=*/false, /*split_k=*/4, /*n_segs=*/1,
        /*elem_bytes=*/4, 0x1000u, 8, 256, 256, /*accumulate=*/false, /*linear_epilogue=*/true);
    const bool ok_w4 = !p_det.use_tma_reduce &&
                       (info.cc >= 90 ? (caps.has_tma_reduce_add && (p_live.use_tma_reduce == has_tma_bin))
                                      : (!caps.has_tma_reduce_add && !has_tma_bin && !p_live.use_tma_reduce)) &&
                       (caps.has_tcgen05 == (info.cc == 100 || info.cc == 103));
    if (!ok_w4) ++failures;
    std::printf(" [%s] Wave 4 Split-K TMA Reduce-Add Fail-Closed Fallback Gate (cc=%d.%d, tma_bin=%d, det_reject=%s)\n",
                ok_w4 ? "PASS" : "FAIL", info.cc_major, info.cc_minor, has_tma_bin ? 1 : 0, p_det.reject_reason);
  }
#endif

  run_xq_v22_suite();

  // Persistent Megakernel M=1 Quantized Decode (`ATXQ_T2` SwiGLU & `VXQ_T2` GeGLU + Green Context SM subset + replay)
  {
    const int H = 512;
    const int I = 1024;
    const int L = 2;
    const int nb_H = H / 128;
    const int nb_I = I / 128;
    const float eps = 1e-6f;
    struct PersistCase {
      const char* name;
      uint32_t gtype;
      bool is_geglu;
      bool add_unit;
    };
    const PersistCase cases[2] = {
        {"ATXQ_T2 SwiGLU", static_cast<uint32_t>(vx::GgmlType::ATXQ_T2), false, false},
        {"VXQ_T2 GeGLU+unit", static_cast<uint32_t>(vx::GgmlType::VXQ_T2), true, true},
    };
    std::mt19937 prng(20261231u);
    std::normal_distribution<float> pnd(0.0f, 0.22f);
    std::vector<float> h_x0(H);
    for (float& v : h_x0) v = pnd(prng);

    axd::kern::persistent::PersistentDecodeWorkspace ws;
    const cudaError_t ws_err = ws.allocate(H, I, nullptr, /*min_layer_slots=*/4);
    float* d_x_ref = nullptr;
    float* d_x_det = nullptr;
    float* d_x_fast = nullptr;
    float* d_x_gc = nullptr;
    float* d_x_rep = nullptr;
    float* d_gate_ref = nullptr;
    float* d_up_ref = nullptr;
    kern::gpu::FitqAct128* d_xq_ref = nullptr;
    (void)cudaMalloc(&d_x_ref, H * sizeof(float));
    (void)cudaMalloc(&d_x_det, H * sizeof(float));
    (void)cudaMalloc(&d_x_fast, H * sizeof(float));
    (void)cudaMalloc(&d_x_gc, H * sizeof(float));
    (void)cudaMalloc(&d_x_rep, H * sizeof(float));
    (void)cudaMalloc(&d_gate_ref, I * sizeof(float));
    (void)cudaMalloc(&d_up_ref, I * sizeof(float));
    (void)cudaMalloc(&d_xq_ref, std::max(nb_H, nb_I) * sizeof(kern::gpu::FitqAct128));

    for (const auto& tc : cases) {
      const size_t rb_gu = vx::quant::row_bytes(tc.gtype, H);
      const size_t rb_dn = vx::quant::row_bytes(tc.gtype, I);
      std::vector<float*> d_nws(L, nullptr);
      std::vector<uint8_t*> d_gus(L, nullptr);
      std::vector<uint8_t*> d_dns(L, nullptr);
      std::vector<axd::kern::persistent::PersistentFfnLayerDesc> h_descs(L);
      bool enc_ok = (ws_err == cudaSuccess);

      for (int l = 0; l < L; ++l) {
        std::vector<float> h_nw(H);
        for (float& v : h_nw) v = tc.add_unit ? (0.05f * pnd(prng)) : (1.0f + 0.05f * pnd(prng));
        std::vector<float> h_wgu(static_cast<size_t>(2 * I) * H);
        std::vector<float> h_wdn(static_cast<size_t>(H) * I);
        for (float& v : h_wgu) v = 0.25f * pnd(prng);
        for (float& v : h_wdn) v = 0.15f * pnd(prng);
        std::vector<uint8_t> raw_gu(static_cast<size_t>(2 * I) * rb_gu);
        std::vector<uint8_t> sp_gu(static_cast<size_t>(2 * I) * rb_gu);
        std::vector<uint8_t> raw_dn(static_cast<size_t>(H) * rb_dn);
        std::vector<uint8_t> sp_dn(static_cast<size_t>(H) * rb_dn);
        double sq1 = 0.0, sq2 = 0.0;
        if (xq_v22_encode_trellis128_f32(device, static_cast<int>(tc.gtype), h_wgu.data(),
                                         (static_cast<int64_t>(2 * I) * H) / 128, raw_gu.data(), &sq1) != 0 ||
            xq_v22_encode_trellis128_f32(device, static_cast<int>(tc.gtype), h_wdn.data(),
                                         (static_cast<int64_t>(H) * I) / 128, raw_dn.data(), &sq2) != 0) {
          enc_ok = false;
        }
        const std::pair<const uint8_t*, int> gu_one{raw_gu.data(), 2 * I};
        const std::pair<const uint8_t*, int> dn_one{raw_dn.data(), H};
        if (vx::ggml_is_vxq2(tc.gtype)) {
          kern::xq_gpu::pack_vxq2_concat_qp(tc.gtype, std::span<const std::pair<const uint8_t*, int>>(&gu_one, 1), rb_gu, sp_gu.data(), nb_H);
          kern::xq_gpu::pack_vxq2_concat_qp(tc.gtype, std::span<const std::pair<const uint8_t*, int>>(&dn_one, 1), rb_dn, sp_dn.data(), nb_I);
        } else {
          kern::xq_gpu::pack_atxq_concat_aligned(tc.gtype, std::span<const std::pair<const uint8_t*, int>>(&gu_one, 1), rb_gu, sp_gu.data(), nb_H);
          kern::xq_gpu::pack_atxq_concat_aligned(tc.gtype, std::span<const std::pair<const uint8_t*, int>>(&dn_one, 1), rb_dn, sp_dn.data(), nb_I);
        }
        (void)cudaMalloc(&d_nws[l], H * sizeof(float));
        (void)cudaMalloc(&d_gus[l], sp_gu.size());
        (void)cudaMalloc(&d_dns[l], sp_dn.size());
        (void)cudaMemcpy(d_nws[l], h_nw.data(), H * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_gus[l], sp_gu.data(), sp_gu.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_dns[l], sp_dn.data(), sp_dn.size(), cudaMemcpyHostToDevice);
        h_descs[l].norm_w = d_nws[l];
        h_descs[l].w_gate_up = d_gus[l];
        h_descs[l].w_down = d_dns[l];
        h_descs[l].gate_scale2 = 1.0f;
        h_descs[l].up_scale2 = 1.0f;
        h_descs[l].down_scale2 = 1.0f;
        h_descs[l].rms_eps = eps;
      }

      axd::kern::persistent::PersistentFfnLayerDesc* d_descs = nullptr;
      (void)cudaMalloc(&d_descs, L * sizeof(axd::kern::persistent::PersistentFfnLayerDesc));
      (void)cudaMemcpy(d_descs, h_descs.data(), L * sizeof(axd::kern::persistent::PersistentFfnLayerDesc), cudaMemcpyHostToDevice);

      // Reference multi-kernel stack
      (void)cudaMemcpy(d_x_ref, h_x0.data(), H * sizeof(float), cudaMemcpyHostToDevice);
      for (int l = 0; l < L; ++l) {
        kern::gpu::launch_rmsnorm_and_fitq_act(
            nullptr, d_x_ref, H, d_nws[l], H, 1, eps, tc.add_unit,
            nullptr, H, nullptr, 0, d_xq_ref, nullptr, nullptr, nullptr, false);
        kern::gpu::OutSeg4 gu_segs{};
        gu_segs.y[0] = d_gate_ref; gu_segs.end_row[0] = I;     gu_segs.ldy[0] = I; gu_segs.scale[0] = 1.0f;
        gu_segs.y[1] = d_up_ref;   gu_segs.end_row[1] = 2 * I; gu_segs.ldy[1] = I; gu_segs.scale[1] = 1.0f;
        gu_segs.nseg = 2;
        kern::gpu::launch_dense_linear_segs_cuda(
            nullptr, tc.gtype, d_gus[l], rb_gu, 2 * I, H, nullptr, H, d_xq_ref, nullptr, nullptr,
            1, gu_segs, false, false, true, nullptr, false, nullptr, 0, true, false, false);
        kern::gpu::launch_glu_and_fitq_act(
            nullptr, d_gate_ref, d_up_ref, 1, I, tc.is_geglu,
            nullptr, d_xq_ref, nullptr, nullptr, nullptr, false, false);
        kern::gpu::launch_dense_linear_cuda(
            nullptr, tc.gtype, d_dns[l], rb_dn, H, I, nullptr, I, d_xq_ref, nullptr, nullptr,
            1, d_x_ref, H, /*accumulate=*/true, false, true, nullptr, false, nullptr, 0, true, false, 1.0f, false, false, nullptr);
      }

      // Persistent launches: det=1, det=0, Green Context sm_count_override=4 (det=1), and replay without reset
      axd::kern::persistent::PersistentDecodeConfig pcfg{};
      pcfg.is_geglu = tc.is_geglu;
      pcfg.add_unit_offset = tc.add_unit;

      (void)cudaMemcpy(d_x_det, h_x0.data(), H * sizeof(float), cudaMemcpyHostToDevice);
      pcfg.deterministic_down = true;
      pcfg.sm_count_override = 0;
      const cudaError_t e_det = axd::kern::persistent::launch_persistent_decode_ffn(
          nullptr, tc.gtype, d_descs, L, H, I, d_x_det, ws, pcfg);

      (void)cudaMemcpy(d_x_fast, h_x0.data(), H * sizeof(float), cudaMemcpyHostToDevice);
      pcfg.deterministic_down = false;
      pcfg.sm_count_override = 0;
      const cudaError_t e_fast = axd::kern::persistent::launch_persistent_decode_ffn(
          nullptr, tc.gtype, d_descs, L, H, I, d_x_fast, ws, pcfg);

      (void)cudaMemcpy(d_x_gc, h_x0.data(), H * sizeof(float), cudaMemcpyHostToDevice);
      pcfg.deterministic_down = true;
      pcfg.sm_count_override = 4;
      const cudaError_t e_gc = axd::kern::persistent::launch_persistent_decode_ffn(
          nullptr, tc.gtype, d_descs, L, H, I, d_x_gc, ws, pcfg);

      (void)cudaMemcpy(d_x_rep, h_x0.data(), H * sizeof(float), cudaMemcpyHostToDevice);
      pcfg.deterministic_down = true;
      pcfg.sm_count_override = 0;
      const cudaError_t e_rep = axd::kern::persistent::launch_persistent_decode_ffn(
          nullptr, tc.gtype, d_descs, L, H, I, d_x_rep, ws, pcfg);

      const cudaError_t e_sync = cudaDeviceSynchronize();
      std::vector<float> h_ref(H), h_det(H), h_fast(H), h_gc(H), h_rep(H);
      (void)cudaMemcpy(h_ref.data(), d_x_ref, H * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_det.data(), d_x_det, H * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_fast.data(), d_x_fast, H * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_gc.data(), d_x_gc, H * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_rep.data(), d_x_rep, H * sizeof(float), cudaMemcpyDeviceToHost);

      auto max_diff = [&](const std::vector<float>& a, const std::vector<float>& b) {
        float mx = 0.0f;
        for (int i = 0; i < H; ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
        return mx;
      };
      const double cos_det = cosine_similarity(h_ref, h_det);
      const double cos_fast = cosine_similarity(h_ref, h_fast);
      const float md_det = max_diff(h_ref, h_det);
      const float md_gc = max_diff(h_det, h_gc);
      const float md_rep = max_diff(h_det, h_rep);
      const bool ok_p = enc_ok && e_det == cudaSuccess && e_fast == cudaSuccess &&
                        e_gc == cudaSuccess && e_rep == cudaSuccess && e_sync == cudaSuccess &&
                        cos_det > 0.99999 && cos_fast > 0.99999 && md_det < 5e-4f &&
                        md_gc == 0.0f && md_rep == 0.0f;
      if (!ok_p) ++failures;
      std::printf(" [%s] Persistent Decode Megakernel (%s, L=%d): cos_det=%.7f cos_fast=%.7f max_diff=%.2e gc_sm4_diff=%.1e replay_diff=%.1e\n",
                  ok_p ? "PASS" : "FAIL", tc.name, L, cos_det, cos_fast, md_det, md_gc, md_rep);

      (void)cudaFree(d_descs);
      for (int l = 0; l < L; ++l) {
        (void)cudaFree(d_nws[l]);
        (void)cudaFree(d_gus[l]);
        (void)cudaFree(d_dns[l]);
      }
    }
    ws.release();
    (void)cudaFree(d_x_ref);
    (void)cudaFree(d_x_det);
    (void)cudaFree(d_x_fast);
    (void)cudaFree(d_x_gc);
    (void)cudaFree(d_x_rep);
    (void)cudaFree(d_gate_ref);
    (void)cudaFree(d_up_ref);
    (void)cudaFree(d_xq_ref);
  }

  std::printf("================================================================================\n");
  std::printf(" kcheck summary: %d failure(s)\n", failures);
  std::printf("================================================================================\n");
  return failures == 0 ? 0 : 1;
}

// Wave 3B: Force real CUDA 12.9 SASS compilation of all new/modified kernels for ptxas zero-spill auditing.
[[maybe_unused]] void axd_hyper_w3_link_verify_kernels(cudaStream_t stream) {
  if (stream != reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1))) return;
  axd::multi::ExecTopologyDesc topo{};
  topo.world = 4;
  topo.sm_count = 82;
  topo.link_kind = axd::multi::CommLinkKind::NvLinkMesh;
  axd::kern::tp2::TpPeerPtrs4 peers{};
  axd::kern::tp2::launch_tp_direct_push_ll16_epilogue(stream, true, 2, nullptr, 1, 128, 1, peers, 0, nullptr, 0);
  axd::kern::tp2::launch_tp_direct_push_ll16_epilogue(stream, false, 3, nullptr, 1, 128, 1, peers, 0, nullptr, 0);
  axd::kern::tp2::launch_tp_direct_push_ll16_epilogue(stream, true, 4, nullptr, 1, 128, 1, peers, 0, nullptr, 0);
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, false, false, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, true, true, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  // Non-128-aligned NVLink fallback (exercises k_tp_ll16_elem_allreduce for world in {2,3,4})
  for (int w = 2; w <= 4; ++w) {
    topo.world = w;
    axd::kern::tp2::launch_tp_collective_fused(
        stream, topo, false, false, nullptr, nullptr, 1, 192, peers, 0, nullptr, 0,
        nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, false, nullptr, 1e-6f, false,
        nullptr, nullptr, nullptr, nullptr, false);
    axd::kern::tp2::launch_tp_collective_fused(
        stream, topo, true, false, nullptr, nullptr, 1, 192, peers, 0, nullptr, 0,
        nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, false, nullptr, 1e-6f, false,
        nullptr, nullptr, nullptr, nullptr, false);
  }
  topo.world = 4;
  topo.link_kind = axd::multi::CommLinkKind::PcieP2P;
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, false, false, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  topo.link_kind = axd::multi::CommLinkKind::HostMailbox;
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, true, false, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  axd::kern::tp2::launch_tp_push_and_merge_topk64_lse(
      stream, 2, 0, 1, 0, nullptr, nullptr, nullptr, static_cast<const double*>(nullptr), peers, 0, nullptr, 0,
      0.95f, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  axd::kern::tp2::launch_tp_push_and_merge_topk64_lse(
      stream, 3, 1, 1, 0, nullptr, nullptr, nullptr, static_cast<const double*>(nullptr), peers, 0, nullptr, 0,
      0.95f, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  axd::kern::tp2::launch_tp_push_and_merge_topk64_lse(
      stream, 4, 2, 1, 0, nullptr, nullptr, nullptr, static_cast<const double*>(nullptr), peers, 0, nullptr, 0,
      0.95f, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  axd::kern::gpu::launch_fitq_direct_push_ll16_epilogue(stream, true, 2, nullptr, 1, 128, 1, nullptr, nullptr, nullptr, nullptr, 0);
  axd::kern::gpu::launch_fitq_direct_push_ll16_epilogue(stream, false, 4, nullptr, 1, 128, 1, nullptr, nullptr, nullptr, nullptr, 0);
  axd::kern::gpu::launch_logit_softcap_and_topk64_lse(
      stream, nullptr, 1, 1024, 0.0f, 1.0f, false,
      nullptr, nullptr, nullptr, static_cast<double*>(nullptr),
      nullptr, nullptr, nullptr, static_cast<double*>(nullptr), nullptr, nullptr);
  axd::kern::gpu::launch_flash_paged_splitk_d128(
      stream, 82, nullptr, nullptr, nullptr, 4, 1024, 8, 2, 0.088f, 0.0f,
      false, 0, 0, nullptr, nullptr, 16, 0, 2, nullptr, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr);
  axd::kern::gpu::launch_dcp_merge_lse_shards(stream, nullptr, nullptr, 3, 1, 8, 128, nullptr);
}

}  // namespace axd::cli
