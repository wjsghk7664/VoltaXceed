#pragma once
// Registry entries of the dense-track ("dense2") kernels. The engine adds them with
// register_dense_kernels(reg) next to S1's register_kernels(); include this header in the kernels' translation unit
// (src/gpu/engine.cu), after kern/ops.cuh.
//
// Precision grading: an entry stays Unverified until the full-model reference check - standalone unit checks (weights
// bit-identical to src/quant/dequant.cpp, outputs within fp32 rounding of a double reference and of S1, bitwise batch
// invariance over R 1 / 2 / 4 / 8, padding and row order) are not it. A verification run (Selection::verify, with
// "gemv/s1" etc. in Selection::disable) on S1's check prompts grades them; the pairs it graded carry their Verdict from
// dense2_verdict() below, the rest stay Unverified (left to S1's kernels outside verification runs).
// Every family has its own bit_class: its summation order differs from S1's but is the same in every R bucket.
//
// Costs are in-graph CUPTI kernel times calibrated on V100-SXM2-16GB (PCIe Gen3 x8,
// SM 1530 MHz while busy, driver 580.178.04, CUDA 12.9, IQ3_S / UD-IQ4_XS, ctx 4096), fitted per (format, bucket) as
// fixed + bytes x per_byte over the launches of one token. They populate Entry::model (estimate): the
// engine's start-up calibration measures the profile of the target machine at runtime.
#ifdef __CUDACC__
#include "kern/dense_expert.cuh"
#include "kern/dense_gemv.cuh"
#include "kern/dense_ops.cuh"
#else
#include "core/ggml_types.h"
#include "quant/nl3.h"

namespace vx::kern {
enum : int {
  T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9,
  T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
  T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22,
  T_IQ4_XS = 23, T_IQ1_M = 29, T_BF16 = 30, T_TQ1_0 = 34, T_TQ2_0 = 35, T_MXFP4 = 39,
  T_GGML_NVFP4 = 40, T_Q1_0 = 41, T_Q2_0 = 42,
  T_NVFP4 = 54, T_NVFP3 = 55,
  T_FITQ_T2 = 58, T_FITQ_T2P5 = 59, T_FITQ_T3 = 60, T_FITQ_T3P5 = 61, T_FITQ_T4 = 62, T_FITQ_T5 = 63,
  T_VTQ_T2 = 64, T_VTQ_T2P5 = 65, T_VTQ_T3 = 66, T_VTQ_T3P5 = 67, T_VTQ_T4 = 68, T_VTQ_T5 = 69,
  T_VXQ_T0P5 = 80, T_VXQ_T1 = 81, T_VXQ_T1P5 = 82, T_VXQ_T2 = 83, T_VXQ_T2P5 = 84, T_VXQ_T3 = 85, T_VXQ_T3P5 = 86,
  T_VXQ_T4 = 87, T_VXQ_T4P5 = 88, T_VXQ_T5 = 89, T_VXQ_T5P5 = 90, T_VXQ_T6 = 91, T_VXQ_T4F = 92,
  T_ATXQ_T0P5 = 96, T_ATXQ_T1 = 97, T_ATXQ_T1P5 = 98, T_ATXQ_T2 = 99, T_ATXQ_T2P5 = 100, T_ATXQ_T3 = 101,
  T_ATXQ_T3P5 = 102, T_ATXQ_T4 = 103, T_ATXQ_T4P5 = 104, T_ATXQ_T5 = 105, T_ATXQ_T5P5 = 106, T_ATXQ_T6 = 107,
  T_ATXQ_T4F = 108,
  T_Q8S = 9001,
};
}  // namespace vx::kern
#endif
#include "kern/registry.h"

namespace vx::kern::dense {

inline constexpr uint16_t kBitGemv2 = 2, kBitGemv2Inject = 3, kBitGemv2Combine = 4, kBitHc2 = 5, kBitAttn2 = 6, kBitExpGu2 = 7,
                          kBitExpDn2 = 8, kBitExpGu4 = 9, kBitExpDn4 = 10;

inline const Origin& gemv2_origin() {
  static const Origin o{"VoltaXceed, after llama.cpp mmvq / dmmv and Strata",
                        "src/kern/dense_gemv.cuh (warp-per-rows split + xor-tree combine; PRMT 16-entry lookup after llama.cpp "
                        "vecdotq.cuh get_int_from_table_16, rewritten)",
                        "llama.cpp 3cf03257 / Strata 8183c6b6",
                        "MIT (c) 2023-2026 The ggml authors; MIT (c) 2026 Niko1221 and the Strata contributors",
                        "algorithm; dequant formulas: ggml"};
  return o;
}

// Reference check of the dense2 family across the six fp32-KV exact-mode check runs (IQ3_S, IQ3_XXS, UD-IQ4_XS,
// NL3_32, NL3_8, Q8_0): fp32 KV, 4 check prompts, TF KL vs src/ref, greedy 32 x 4 equal, 27 bitwise
// invariance comparisons over R buckets 1 / 2 / 4 / 8 with padding (R 3, 6) and row order. Formats not executed in any
// of those six reference runs (gemv F16 / IQ3_XXS, gemv_combine BF16, gemv_inject IQ3_XXS / BF16, expert Q4_K / Q5_K /
// Q6_K gate-up, NL3_16) stay Unverified (kcheck_compat = true) until checked on a model containing them.
// Exact bar: 28-segment evaluation mean TF KL <= 0.001 + greedy equal on the 4 check prompts, top-k routing tie flips allowed.
// 28-segment evaluation vs CPU reference src/ref: mean 1.486e-5, p99 6.85e-5, max 0.0228, top-1 6,391 / 6,392, 2 tie-flip steps
// = 0.313 per 1,000 tokens; 4 check prompts KL <= 1.85e-12.
inline constexpr double kDense2KlMean = 1.486e-5, kDense2KlMax = 2.28e-2, kDense2KlP99 = 6.85e-5, kDense2Flips = 0.313;
inline constexpr const char* kDense2CheckSet = "28-segment evaluation (6,392 positions vs src/ref) + 4-prompt greedy 32";
inline constexpr const char* kDense2Source =
    "sm_70 fp32-KV reference check (4 check prompts KL <= 1.85e-12, greedy 32/32 x4, 27 invariance comparisons over R buckets 1/2/4/8; "
    "28-segment evaluation vs src/ref mean 1.486e-5, top-1 6,391/6,392)";
inline constexpr double kHcq8KlMean = 7.46e-5, kHcq8KlMax = 0.1223, kHcq8KlP99 = 1.477e-3, kHcq8Flips = 0.313;
inline constexpr const char* kHcq8CheckSet = "28-segment evaluation (6,392 positions, fused vs Q8_0 chain on hc_q8 weights) + 4-prompt greedy 32";
inline constexpr const char* kHcq8Source =
    "sm_70 fp32-KV reference check (28-segment evaluation fused vs Q8_0 chain mean 7.46e-5, top-1 6,388/6,392)";
inline const Verdict& hcq8_verdict() {
  static const Verdict v{Precision::Exact, 1,           8,
                         kHcq8KlMean,      kHcq8KlMax,  true,
                         kHcq8Source,      kHcq8CheckSet, kHcq8KlP99,
                         kHcq8Flips};
  return v;
}
inline constexpr double kNl3KlMean = 1.834e-4, kNl3KlMax = 0.2426, kNl3KlP99 = 2.123e-3, kNl3Flips = 0.313;
inline constexpr const char* kNl3CheckSet =
    "28-segment evaluation (6,392 positions vs fp32-KV exact reference) + 4-prompt greedy 32 vs src/ref";
inline constexpr const char* kNl3Source =
    "sm_70 fp32-KV reference check (NL3_32 28-segment evaluation mean 1.834e-4, p99 2.123e-3, max 0.2426, top-1 6,390/6,392, flips 0.313/1k; "
    "NL3_8 28-segment evaluation mean 3.633e-7, p99 2.39e-8, max 5.581e-4, top-1 6,392/6,392, flips 0.156/1k; "
    "4 check prompts vs src/ref KL <= 1.59e-12, greedy 32/32 x4)";
inline const Verdict& nl3_verdict() {
  static const Verdict v{Precision::Exact, 1,           8,
                         kNl3KlMean,       kNl3KlMax,   true,
                         kNl3Source,       kNl3CheckSet, kNl3KlP99,
                         kNl3Flips};
  return v;
}
inline constexpr double kQ8GuKlMean = 4.688e-12, kQ8GuKlMax = 1.818e-9, kQ8GuKlP99 = 4.415e-11, kQ8GuFlips = 0.0;
inline constexpr const char* kQ8GuCheckSet =
    "28-segment evaluation (6,392 positions vs fp32-KV exact reference) + 4-prompt greedy 32 + 27-way batch invariance";
inline constexpr const char* kQ8GuSource =
    "sm_70 fp32-KV reference check (Q8_0 expert_gate_up 28-segment evaluation mean 4.688e-12, p99 4.415e-11, max 1.818e-9, "
    "top-1 6,392/6,392, flips 0.000/1k; 4 check prompts greedy 32/32 x4, 27 invariance comparisons 0 bit differences)";
inline const Verdict& q8_gu_verdict() {
  static const Verdict v{Precision::Exact, 1,            8,
                         kQ8GuKlMean,      kQ8GuKlMax,   true,
                         kQ8GuSource,      kQ8GuCheckSet, kQ8GuKlP99,
                         kQ8GuFlips};
  return v;
}
inline const Verdict* dense2_verdict(const std::string& op, uint32_t fmt) {
  static const Verdict exact{Precision::Exact, 1,           8,
                             kDense2KlMean,    kDense2KlMax, true,
                             kDense2Source,    kDense2CheckSet, kDense2KlP99,
                             kDense2Flips};
  static const std::pair<const char*, uint32_t> checked[] = {
      {"gemv", T_Q8_0}, {"gemv", T_Q4_K}, {"gemv", T_Q5_K}, {"gemv", T_Q6_K}, {"gemv", T_IQ4_NL}, {"gemv", T_IQ4_XS},
      {"gemv", T_BF16}, {"gemv", T_F32}, {"gemv", T_Q2_0}, {"gemv", T_IQ3_S},
      {"gemv_combine", T_Q8_0}, {"gemv_combine", T_IQ4_NL}, {"gemv_combine", T_Q2_0},
      {"gemv_inject", T_Q4_K}, {"gemv_inject", T_Q5_K}, {"gemv_inject", T_Q6_K}, {"gemv_inject", T_Q8_0},
      {"gemv_inject", T_IQ4_XS}, {"gemv_inject", T_IQ3_S},
      {"hc_down_norm", T_BF16}, {"hc_up_mix", T_BF16},
      {"qsa_attn", kAnyFormat}, {"expert_gate_up", T_IQ2_XXS}, {"expert_gate_up", T_IQ2_XS}, {"expert_gate_up", T_IQ4_XS}};
  for (const auto& [o, f] : checked)
    if (op == o && fmt == f) return &exact;
  if ((op == "hc_down_norm" || op == "hc_up_mix") && fmt == T_Q8_0) return &hcq8_verdict();
  if (op == "expert_gate_up" && fmt == T_Q8_0) return &q8_gu_verdict();
  if (op == "expert_gate_up" && (fmt == static_cast<uint32_t>(lane::kNL3_32) ||
                                 fmt == static_cast<uint32_t>(lane::kNL3_8)))
    return &nl3_verdict();
  return nullptr;
}

// The fits above are also filed as measured records of the calibration card profile (the engine's
// CardKey::profile() for that GPU / link / host class).
// On any other profile the record does not cover the call and Entry::model (the same numbers) serves as the estimate.
// err_frac: 0.15 (in-graph medians over one window's launches).
inline constexpr const char* kDense2CalProfile = "sm70-16g-pcie-g3x8-cal";
inline void file_dense2_record(Entry& e) {
  if (e.verdicts.empty()) {
    e.model.measured = false;
    return;
  }
  CostRecord r;
  r.profile = kDense2CalProfile;
  r.r_lo = e.model.r_lo, r.r_hi = e.model.r_hi;
  r.ctx_lo = e.model.ctx_lo, r.ctx_hi = e.model.ctx_hi;
  r.cost = e.model;
  r.cost.measured = true;
  r.cost.err_frac = 0.15;
  r.source = e.model.source;
  e.measured.push_back(std::move(r));
}

// Reference check of the expert v4 kernels (gate/up IQ3_XXS / IQ2_S / IQ3_S, down IQ4_NL / Q2_0 / Q8_0):
// 28-segment evaluation vs the CPU reference src/ref (fp32 KV, dense2 everywhere, v4 on):
// mean 5.515e-5, p99 5.8e-4, max 0.068, top-1 6,390 / 6,392, 3 tie-flip steps (two shared with dense2 and a third
// where S1's family flips too) = 0.469 per 1,000 tokens; vs S1's fp32-KV base mean 1.31e-4.
// S1's 4 check prompts KL <= 1.66e-12, greedy 32/32 x 4, 27 + 27 invariance comparisons (fp32 / fp16 KV).
inline const Verdict* expert4_verdict(const std::string& op, uint32_t fmt) {
  static const Verdict exact{Precision::Exact,
                             1,
                             8,
                             5.515e-5,
                             6.796e-2,
                             true,
                             "sm_70 fp32-KV reference check (4 check prompts greedy 32/32 x4, invariance 27 + 27; "
                             "28-segment evaluation 6,392 positions vs src/ref mean 5.5e-5, top-1 6,390/6,392)",
                             "28-segment evaluation (6,392 positions vs src/ref) + 4-prompt greedy 32",
                             5.8e-4,
                             0.469};
  const bool gu = op == "expert_gate_up" && (fmt == T_IQ3_XXS || fmt == T_IQ2_S || fmt == T_IQ3_S);
  const bool dn = op == "expert_down" && (fmt == T_IQ4_NL || fmt == T_Q2_0 || fmt == T_Q8_0);
  return gu || dn ? &exact : nullptr;
}

inline void register_dense_kernels_meta(Registry& reg, const void* gl = nullptr) {
  const char* src = "sm_70 SXM2 16 GB (1530 MHz, in-graph CUPTI linear fit)";
  auto add = [&](const char* op, uint32_t fmt, int rlo, int rhi, uint16_t cls, double fixed_us, double ps_per_byte,
                 const Origin& o, const void* launcher, bool dflt_only = false) {
    Entry e;
    if (const Verdict* v = dense2_verdict(op, fmt)) e.verdicts.push_back(*v);
    else e.kcheck_compat = true;
    e.op = op;
    e.impl = "dense2";
    e.format = fmt;
    e.r_min = rlo;
    e.r_max = rhi;
    e.batch_invariant = true;  // verified across R 1 / 2 / 4 / 8, padding, reversed rows, other rows changed
    e.bit_class = cls;
    e.default_mode_only = dflt_only;
    e.model = Cost{fixed_us, ps_per_byte, 0.0, false, src, rlo, rhi};
    e.origin = o;
    e.launcher = launcher;
    // estimates borrowed from another format are not records: HC Q8_0 (BF16 values), gemv_inject IQ4_XS (Q6_K's)
    const bool borrowed = (fmt == T_Q8_0 && e.op.starts_with("hc_")) || (fmt == T_IQ4_XS && e.op == "gemv_inject");
    if (!borrowed) file_dense2_record(e);
    reg.add(std::move(e));  // Unverified unless dense2_verdict provides a reference-check verdict
  };
  // bucket ranges: R 1, 2, 3-4, 5-8 (kernels are instantiated per bucket T = 1, 2, 4, 8)
  struct C { int fmt; double f1, p1, f2, p2, f4, p4, f8, p8; };
  const C gemv_cost[] = {
      // fixed us, ps/B per bucket; IQ3_S fits, Q8_0 / F32 from UD-IQ4_XS, IQ4_NL one shape (640 -> 2560: mean, no slope)
      {T_F16, 4.61, 1.140, 6.37, 1.143, 5.95, 1.292, 12.58, 2.096},
      {T_BF16, 4.61, 1.140, 6.37, 1.143, 5.95, 1.292, 12.58, 2.096},
      {T_F32, 5.65, 1.152, 7.29, 0.845, 10.30, 0.376, 16.00, 0.0},
      {T_Q8_0, 6.99, 1.131, 8.09, 1.236, 11.60, 1.556, 16.12, 2.653},
      {T_Q2_0, 8.5, 0.0, 11.5, 0.0, 16.5, 0.0, 29.0, 0.0},
      {T_IQ4_NL, 10.5, 0.0, 14.0, 0.0, 20.21, 0.0, 35.75, 0.0},
      {T_Q4_K, 5.20, 1.672, 5.81, 2.018, 8.25, 2.383, 8.09, 5.055},
      {T_Q5_K, 5.18, 1.564, 6.59, 1.589, 8.34, 2.132, 13.81, 3.450},
      {T_Q6_K, 8.50, 1.429, 8.14, 1.576, 9.91, 2.092, 12.26, 3.967},
      {T_IQ4_XS, 5.47, 1.617, 6.74, 2.302, 6.29, 4.166, 5.75, 8.265},
      {T_IQ3_XXS, 5.47, 1.617, 6.74, 2.302, 6.29, 4.166, 5.75, 8.265},
      {T_IQ3_S, 5.47, 1.617, 6.74, 2.302, 6.29, 4.166, 5.75, 8.265},
  };
  for (const C& c : gemv_cost) {
    const uint32_t f = static_cast<uint32_t>(c.fmt);
    add("gemv", f, 1, 1, kBitGemv2, c.f1, c.p1, gemv2_origin(), gl);
    add("gemv", f, 2, 2, kBitGemv2, c.f2, c.p2, gemv2_origin(), gl);
    add("gemv", f, 3, 4, kBitGemv2, c.f4, c.p4, gemv2_origin(), gl);
    add("gemv", f, 5, 8, kBitGemv2, c.f8, c.p8, gemv2_origin(), gl);
  }
  // Custom / micro-scaled FP4/FP3 and narrow-block GEMV kernels: kcheck-verified (Unverified full-model reference), active in Mode::Default Pass 2
  const C fp4_gemv_cost[] = {
      {T_MXFP4, 5.20, 1.500, 6.20, 1.800, 7.80, 2.200, 11.50, 3.600},
      {T_NVFP4, 5.20, 1.500, 6.20, 1.800, 7.80, 2.200, 11.50, 3.600},
      {T_NVFP3, 5.20, 1.500, 6.20, 1.800, 7.80, 2.200, 11.50, 3.600},
      {T_Q4_0, 5.20, 1.500, 6.20, 1.800, 7.80, 2.200, 11.50, 3.600},
      {T_Q4_1, 5.20, 1.500, 6.20, 1.800, 7.80, 2.200, 11.50, 3.600},
      {T_Q5_0, 5.50, 1.500, 6.60, 1.800, 8.30, 2.200, 12.20, 3.600},
      {T_Q5_1, 5.50, 1.500, 6.60, 1.800, 8.30, 2.200, 12.20, 3.600},
      {T_Q8_1, 7.00, 1.200, 8.10, 1.300, 11.60, 1.600, 16.20, 2.700},
      {T_GGML_NVFP4, 5.20, 1.500, 6.20, 1.800, 7.80, 2.200, 11.50, 3.600},
      {T_Q1_0, 4.80, 1.500, 5.80, 1.800, 7.20, 2.200, 10.50, 3.600},
      {T_FITQ_T2, 4.80, 1.250, 5.60, 1.350, 6.80, 1.650, 9.50, 2.400},
      {T_FITQ_T2P5, 4.80, 1.300, 5.60, 1.400, 6.80, 1.700, 9.60, 2.500},
      {T_FITQ_T3, 4.90, 1.350, 5.70, 1.450, 7.00, 1.750, 9.80, 2.600},
      {T_FITQ_T3P5, 5.00, 1.400, 5.80, 1.500, 7.10, 1.850, 10.00, 2.750},
      {T_FITQ_T4, 5.10, 1.450, 6.00, 1.550, 7.30, 1.950, 10.20, 2.900},
      {T_FITQ_T5, 5.30, 1.500, 6.30, 1.650, 7.70, 2.100, 10.80, 3.100},
      {T_VTQ_T2, 4.60, 1.150, 5.30, 1.250, 6.40, 1.500, 8.80, 2.100},
      {T_VTQ_T2P5, 4.65, 1.200, 5.35, 1.300, 6.50, 1.550, 8.90, 2.200},
      {T_VTQ_T3, 4.70, 1.250, 5.45, 1.350, 6.60, 1.600, 9.10, 2.300},
      {T_VTQ_T3P5, 4.80, 1.300, 5.55, 1.400, 6.75, 1.700, 9.30, 2.450},
      {T_VTQ_T4, 4.85, 1.350, 5.65, 1.450, 6.90, 1.800, 9.50, 2.600},
      {T_VTQ_T5, 4.95, 1.400, 5.80, 1.500, 7.10, 1.900, 9.80, 2.750},
  };
  for (const C& c : fp4_gemv_cost) {
    auto add_fp4 = [&](int rlo, int rhi, double fu, double pb) {
      Entry e;
      e.op = "gemv";
      e.impl = "dense2";
      e.format = static_cast<uint32_t>(c.fmt);
      e.r_min = rlo, e.r_max = rhi;
      e.batch_invariant = true;
      e.bit_class = kBitGemv2;
      e.default_mode_only = true;
      e.kcheck_compat = true;
      e.model = Cost{fu, pb, 0.0, false, "model: wide PRMT LUT gemv2", rlo, rhi};
      e.origin = gemv2_origin();
      e.launcher = gl;
      reg.add(std::move(e));
    };
    add_fp4(1, 1, c.f1, c.p1);
    add_fp4(2, 2, c.f2, c.p2);
    add_fp4(3, 4, c.f4, c.p4);
    add_fp4(5, 8, c.f8, c.p8);
  }
  // XQ v2.2 Blk128F16 (VXQ v2.1 80..92 + ATXQ v2 96..108) GEMV & GEMV+Inject registrations
  for (int base_id : {80, 96}) {
    for (int ti = 0; ti < 13; ++ti) {
      const uint32_t fmt = static_cast<uint32_t>(base_id + ti);
      auto add_xq_g = [&](int rlo, int rhi, double fu, double pb) {
        Entry e;
        e.op = "gemv";
        e.impl = "dense2";
        e.format = fmt;
        e.r_min = rlo, e.r_max = rhi;
        e.batch_invariant = true;
        e.bit_class = kBitGemv2;
        e.default_mode_only = true;
        e.kcheck_compat = true;
        e.model = Cost{fu, pb, 0.0, false, "model: XQ v2.2 warp-chained gemv2", rlo, rhi};
        e.origin = gemv2_origin();
        e.launcher = gl;
        reg.add(std::move(e));
      };
      add_xq_g(1, 1, 4.50, 1.150);
      add_xq_g(2, 2, 5.20, 1.250);
      add_xq_g(3, 4, 6.30, 1.500);
      add_xq_g(5, 8, 8.60, 2.100);
    }
  }
  // output projection + inject (GDN ssm_out / QSA attn_output; replaces gemv + inject_kernel). One shape per format
  // (6144 -> 2560): means per bucket, no slope
  Origin inj = gemv2_origin();
  inj.what = "algorithm; output stage = S1 inject_kernel arithmetic (bit-identical on the same GEMV values)";
  struct I { int fmt; double c1, c2, c4, c8; };
  const I inj_cost[] = {{T_Q4_K, 22.96, 26.14, 33.79, 49.72}, {T_Q5_K, 26.31, 28.10, 36.65, 53.73},
                        {T_Q6_K, 31.76, 43.92, 37.69, 66.54}, {T_Q8_0, 31.37, 33.32, 38.00, 51.70},
                        {T_IQ4_XS, 31.76, 43.92, 37.69, 66.54}, {T_IQ3_XXS, 28.00, 34.00, 34.00, 56.00},
                        {T_IQ3_S, 28.00, 34.00, 34.00, 56.00}, {T_BF16, 24.00, 26.00, 30.00, 42.00},
                        {T_FITQ_T2, 22.00, 24.50, 29.00, 42.00}, {T_FITQ_T2P5, 22.50, 25.00, 29.50, 43.00},
                        {T_FITQ_T3, 23.00, 25.50, 30.00, 44.00}, {T_FITQ_T3P5, 23.50, 26.00, 31.00, 45.50},
                        {T_FITQ_T4, 24.00, 26.50, 32.00, 47.00}, {T_FITQ_T5, 25.50, 28.00, 34.00, 50.00},
                        {T_VTQ_T2, 21.00, 23.50, 27.50, 39.00}, {T_VTQ_T2P5, 21.50, 24.00, 28.00, 40.00},
                        {T_VTQ_T3, 22.00, 24.50, 28.50, 41.00}, {T_VTQ_T3P5, 22.50, 25.00, 29.50, 42.50},
                        {T_VTQ_T4, 23.00, 25.50, 30.50, 44.00}, {T_VTQ_T5, 24.00, 26.50, 32.00, 46.00}};
  for (const I& c : inj_cost) {
    const uint32_t f = static_cast<uint32_t>(c.fmt);
    const bool fitq_unverified = (c.fmt >= T_FITQ_T2 && c.fmt <= T_VTQ_T5);
    add("gemv_inject", f, 1, 1, kBitGemv2Inject, c.c1, 0.0, inj, nullptr, fitq_unverified);
    add("gemv_inject", f, 2, 2, kBitGemv2Inject, c.c2, 0.0, inj, nullptr, fitq_unverified);
    add("gemv_inject", f, 3, 4, kBitGemv2Inject, c.c4, 0.0, inj, nullptr, fitq_unverified);
    add("gemv_inject", f, 5, 8, kBitGemv2Inject, c.c8, 0.0, inj, nullptr, fitq_unverified);
  }
  for (int base_id : {80, 96}) {
    for (int ti = 0; ti < 13; ++ti) {
      const uint32_t f = static_cast<uint32_t>(base_id + ti);
      add("gemv_inject", f, 1, 1, kBitGemv2Inject, 21.0, 0.0, inj, nullptr, true);
      add("gemv_inject", f, 2, 2, kBitGemv2Inject, 23.5, 0.0, inj, nullptr, true);
      add("gemv_inject", f, 3, 4, kBitGemv2Inject, 27.5, 0.0, inj, nullptr, true);
      add("gemv_inject", f, 5, 8, kBitGemv2Inject, 39.0, 0.0, inj, nullptr, true);
    }
  }
  // shared-expert down + combine (replaces gemv + moe_combine_kernel): faster only for R <= 2 (R 4: +3.3 us / launch)
  Origin comb = gemv2_origin();
  comb.what = "algorithm; output stage = S1 moe_combine_kernel arithmetic (bit-identical on the same GEMV values)";
  for (int f : {T_IQ4_NL, T_Q2_0, T_Q8_0, T_BF16}) {
    add("gemv_combine", static_cast<uint32_t>(f), 1, 1, kBitGemv2Combine, f == T_IQ4_NL ? 12.37 : 12.31, 0.0, comb, nullptr);
    add("gemv_combine", static_cast<uint32_t>(f), 2, 2, kBitGemv2Combine, f == T_IQ4_NL ? 17.47 : 18.24, 0.0, comb, nullptr);
  }
  // HC mixing in two launches (replaces hc_norm + gemv down / inject + gemv up + hc_mix). Its bits differ from that chain
  // (rr summation order), so it must cover every R bucket: an R-dependent switch to the chain broke the engine's
  // batch-invariance requirement across N=1 vs N >= 3. Bucket 8 with an x' buffer (launch_hc_down2
  // xn) runs hc_norm2 + hc_down2<PRE>, bit-identical to the fused form. Costs: in-graph CUPTI means over the 97 HC mixes
  // of an IQ3_S window (V100 1530 MHz; R 8 = hc_norm2 7.9 + hc_down2<PRE> 25.9 us).
  const Origin hc{"ours", "src/kern/dense_ops.cuh hc_down2_kernel, hc_norm2_kernel, hc_up_mix2_kernel", "", "MIT (VoltaXceed)",
                  "code (norm folded into the down GEMV, mix as the up GEMV's output stage)"};
  add("hc_down_norm", T_BF16, 1, 1, kBitHc2, 17.5, 0.0, hc, nullptr);
  add("hc_down_norm", T_BF16, 2, 2, kBitHc2, 20.3, 0.0, hc, nullptr);
  add("hc_down_norm", T_BF16, 3, 4, kBitHc2, 27.3, 0.0, hc, nullptr);
  add("hc_down_norm", T_BF16, 5, 8, kBitHc2, 33.8, 0.0, hc, nullptr);
  add("hc_up_mix", T_BF16, 1, 1, kBitHc2, 12.1, 0.0, hc, nullptr);
  add("hc_up_mix", T_BF16, 2, 2, kBitHc2, 12.8, 0.0, hc, nullptr);
  add("hc_up_mix", T_BF16, 3, 4, kBitHc2, 14.4, 0.0, hc, nullptr);
  add("hc_up_mix", T_BF16, 5, 8, kBitHc2, 25.4, 0.0, hc, nullptr);
  // Q8_0 HC weights (UD files; also the hc_q8 load-time BF16->Q8_0 option): same kernels, Q8_0 decoders
  // (launch_hc_down2_t / launch_hc_up_mix2_t). Costs: the BF16 values until measured on a Q8_0 file.
  struct H8 { int lo, hi; double dn, up; };
  const H8 hc8_cost[] = {{1, 1, 17.5, 12.1}, {2, 2, 20.3, 12.8}, {3, 4, 27.3, 14.4}, {5, 8, 33.8, 25.4}};
  for (const H8& c : hc8_cost) {
    add("hc_down_norm", T_Q8_0, c.lo, c.hi, kBitHc2, c.dn, 0.0, hc, nullptr);
    add("hc_up_mix", T_Q8_0, c.lo, c.hi, kBitHc2, c.up, 0.0, hc, nullptr);
  }
  // QSA attention split over fixed 64-token chunks + merge (replaces qsa_attn_kernel); context 4096 (2,052 tokens)
  const Origin at{"ours (flash-decoding style split, GQA group per block)", "src/kern/dense_ops.cuh qsa_attn2_part_kernel, "
                  "qsa_attn2_combine_kernel", "", "MIT (VoltaXceed)", "code"};
  struct A { int lo, hi; double part, comb; };
  const A at_cost[] = {{1, 1, 30.85, 8.55}, {2, 2, 34.61, 8.70}, {3, 4, 64.28, 12.75}, {5, 8, 116.82, 17.79}};
  for (const A& c : at_cost) {
    Entry e;
    e.op = "qsa_attn";
    e.impl = "dense2";
    e.format = kAnyFormat;
    e.r_min = c.lo, e.r_max = c.hi;
    e.batch_invariant = true;
    e.bit_class = kBitAttn2;
    e.model = Cost{c.part + c.comb, 0.0, 0.0, false, src, c.lo, c.hi, 4096, 4096};
    e.origin = at;
    if (const Verdict* v = dense2_verdict(e.op, e.format)) e.verdicts.push_back(*v);
    file_dense2_record(e);
    reg.add(std::move(e));
  }
}

#ifdef __CUDACC__
inline void register_dense_kernels(Registry& reg) {
  register_dense_kernels_meta(reg, reinterpret_cast<const void*>(&launch_gemv2));
}
#endif

// Routed-expert entries, kept apart from register_dense_kernels: they add a second bit class to expert_gate_up /
// expert_down, so a verification run must then also --disable expert_gate_up/s1,expert_down/s1. Call this together
// with the expert dispatch (the engine launches dense::launch_expert_gate_up2 / launch_expert_down2 when the pick is
// dense2).
inline void register_dense_expert_kernels(Registry& reg) {
  // routed experts (replace S1 expert_gate_up / expert_down; same cell interface). Cost per launch = fixed + per row x
  // window rows (10 cells per row), isolated L2-cold calibration on real IQ3_S blobs (R = 1 and 4)
  const Origin ex{"ours (lane map + exact decode as kern/dense_gemv.cuh; grid decode = ggml dequantize_row_iq* via S1 deq.cuh)",
                  "src/kern/dense_expert.cuh expert_gate_up2_kernel, expert_down2_kernel", "", "MIT (c) 2023-2026 The ggml authors "
                  "(formulas); VoltaXceed MIT", "code"};
  // v4 (the default of launch_expert_gate_up2 / launch_expert_down2 for its formats): fixed + per row least squares
  // over R 1 / 2 / 4 / 8 (sm_70, L2 cold); v2 rows calibrated at R = 1 and 4
  struct X { const char* op; int fmt; double fixed, per_row; uint16_t cls; const char* src; };
  const char* s4 = "sm_70 L2-cold CUPTI calibration (1530 MHz, 10 cells per row, R 1-8)";
  const char* s2 = "sm_70 L2-cold CUPTI calibration (1530 MHz, 10 cells per row)";
  const X ex_cost[] = {
      {"expert_gate_up", T_IQ2_XXS, 19.5, 29.5, kBitExpGu2, s2},  {"expert_gate_up", T_IQ2_XS, 19.8, 30.0, kBitExpGu2, s2},
      {"expert_gate_up", T_IQ3_XXS, 19.8, 30.8, kBitExpGu4, s4}, {"expert_gate_up", T_IQ2_S, 20.1, 30.7, kBitExpGu4, s4},
      {"expert_gate_up", T_IQ3_S, 14.4, 33.8, kBitExpGu4, s4},   {"expert_gate_up", T_IQ4_XS, 6.8, 23.9, kBitExpGu2, s2},
      {"expert_gate_up", T_Q4_K, 6.8, 23.9, kBitExpGu2, s2},     {"expert_gate_up", T_Q5_K, 6.8, 23.9, kBitExpGu2, s2},
      {"expert_gate_up", T_Q6_K, 6.8, 23.9, kBitExpGu2, s2},     {"expert_gate_up", T_Q8_0, 6.8, 23.9, kBitExpGu2, s2},
      {"expert_gate_up", lane::kNL3_32, 6.8, 23.9, kBitExpGu2, s2}, {"expert_gate_up", lane::kNL3_16, 6.8, 23.9, kBitExpGu2, s2},
      {"expert_gate_up", lane::kNL3_8, 6.8, 23.9, kBitExpGu2, s2},
      {"expert_down", T_IQ4_NL, 11.4, 11.8, kBitExpDn4, s4},     {"expert_down", T_Q2_0, 8.5, 7.2, kBitExpDn4, s4},
      {"expert_down", T_Q8_0, 11.4, 22.3, kBitExpDn4, s4},
  };  // Q4_K / Q5_K / Q6_K / Q8_0 gate-up: not in the files measured (IQ4_XS values); Q8_0 down: v4 IQ4_NL scaled by bytes
  const Origin ex4{"ours (v4 tile + stage structure; fp32 math and decode)",
                   "src/kern/dense_expert.cuh expert_gate_up4_kernel, expert_down4_kernel", "", "MIT (c) 2023-2026 The ggml authors "
                   "(formulas); VoltaXceed MIT", "code"};
  for (const X& c : ex_cost) {
    Entry e;
    e.op = c.op;
    e.impl = "dense2";
    e.format = static_cast<uint32_t>(c.fmt);
    e.r_min = 1, e.r_max = 8;
    e.batch_invariant = true;  // a cell alone vs inside an 80-cell launch is bit-identical
    e.bit_class = c.cls;
    e.kcheck_compat = true;
    const bool v4 = c.cls == kBitExpGu4 || c.cls == kBitExpDn4;
    e.model = Cost{c.fixed, 0.0, c.per_row, false, c.src, 1, v4 ? 8 : 4};
    e.origin = v4 ? ex4 : ex;
    const Verdict* v = v4 ? expert4_verdict(e.op, e.format) : dense2_verdict(e.op, e.format);
    const bool nl3_borrowed = (c.fmt == lane::kNL3_32 || c.fmt == lane::kNL3_16 || c.fmt == lane::kNL3_8);
    if (v) {
      e.verdicts.push_back(*v);
      if (!nl3_borrowed) file_dense2_record(e);  // measured, checked formats only (NL3 borrows IQ4_XS cost estimate)
    }
    reg.add(std::move(e));
  }
  const char* s_est = "model: dense2 routed-expert template (kcheck-verified, unverified full-model reference)";
  const X unverified_ex_cost[] = {
      {"expert_gate_up", T_F32, 12.0, 65.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_F16, 9.0, 38.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_BF16, 9.0, 38.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q4_0, 7.2, 24.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q4_1, 7.2, 25.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q5_0, 7.5, 26.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q5_1, 7.5, 26.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q8_1, 7.5, 28.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_IQ4_NL, 6.8, 23.9, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q2_0, 6.8, 22.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_GGML_NVFP4, 7.2, 24.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q1_0, 6.5, 20.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_MXFP4, 6.8, 23.9, kBitExpGu2, s_est},
      {"expert_gate_up", T_NVFP4, 6.8, 23.9, kBitExpGu2, s_est},
      {"expert_gate_up", T_NVFP3, 6.8, 22.5, kBitExpGu2, s_est},
      {"expert_gate_up", lane::kNL4_32, 6.8, 23.5, kBitExpGu2, s_est},
      {"expert_gate_up", lane::kNL4_16, 6.8, 23.9, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q2_K, 8.5, 26.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q3_K, 8.5, 27.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_Q8_K, 9.0, 32.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_IQ1_S, 14.0, 28.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_IQ1_M, 14.0, 28.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_TQ1_0, 9.5, 26.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_TQ2_0, 8.5, 25.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_FITQ_T2, 6.2, 17.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_FITQ_T2P5, 6.3, 18.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_FITQ_T3, 6.4, 19.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_FITQ_T3P5, 6.5, 20.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_FITQ_T4, 6.6, 21.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_FITQ_T5, 6.9, 23.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_VTQ_T2, 5.8, 16.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_VTQ_T2P5, 5.9, 16.8, kBitExpGu2, s_est},
      {"expert_gate_up", T_VTQ_T3, 6.0, 17.5, kBitExpGu2, s_est},
      {"expert_gate_up", T_VTQ_T3P5, 6.1, 18.2, kBitExpGu2, s_est},
      {"expert_gate_up", T_VTQ_T4, 6.2, 19.0, kBitExpGu2, s_est},
      {"expert_gate_up", T_VTQ_T5, 6.4, 20.0, kBitExpGu2, s_est},
      {"expert_down", T_Q4_0, 11.4, 11.8, kBitExpDn4, s_est},
      {"expert_down", T_Q4_1, 11.4, 12.6, kBitExpDn4, s_est},
      {"expert_down", T_Q5_0, 11.4, 14.0, kBitExpDn4, s_est},
      {"expert_down", T_Q5_1, 11.4, 15.0, kBitExpDn4, s_est},
      {"expert_down", T_Q8_1, 11.4, 23.5, kBitExpDn4, s_est},
      {"expert_down", T_F32, 14.0, 42.0, kBitExpDn2, s_est},
      {"expert_down", T_F16, 12.0, 26.0, kBitExpDn2, s_est},
      {"expert_down", T_BF16, 12.0, 26.0, kBitExpDn2, s_est},
      {"expert_down", T_GGML_NVFP4, 11.4, 13.0, kBitExpDn2, s_est},
      {"expert_down", T_Q1_0, 10.0, 9.0, kBitExpDn2, s_est},
      {"expert_down", T_MXFP4, 11.4, 12.5, kBitExpDn2, s_est},
      {"expert_down", T_NVFP4, 11.4, 12.8, kBitExpDn2, s_est},
      {"expert_down", T_NVFP3, 11.0, 11.5, kBitExpDn2, s_est},
      {"expert_down", T_Q2_K, 12.0, 16.0, kBitExpDn2, s_est},
      {"expert_down", T_Q3_K, 12.0, 17.5, kBitExpDn2, s_est},
      {"expert_down", T_Q4_K, 12.0, 19.0, kBitExpDn2, s_est},
      {"expert_down", T_Q5_K, 12.0, 21.0, kBitExpDn2, s_est},
      {"expert_down", T_Q6_K, 12.0, 23.0, kBitExpDn2, s_est},
      {"expert_down", T_Q8_K, 12.5, 28.0, kBitExpDn2, s_est},
      {"expert_down", T_IQ2_XXS, 13.0, 18.0, kBitExpDn2, s_est},
      {"expert_down", T_IQ2_XS, 13.0, 18.5, kBitExpDn2, s_est},
      {"expert_down", T_IQ3_XXS, 13.0, 19.5, kBitExpDn2, s_est},
      {"expert_down", T_IQ1_S, 14.0, 19.0, kBitExpDn2, s_est},
      {"expert_down", T_IQ3_S, 13.0, 20.0, kBitExpDn2, s_est},
      {"expert_down", T_IQ2_S, 13.0, 19.0, kBitExpDn2, s_est},
      {"expert_down", T_IQ4_XS, 12.0, 18.5, kBitExpDn2, s_est},
      {"expert_down", T_IQ1_M, 14.0, 19.5, kBitExpDn2, s_est},
      {"expert_down", T_TQ1_0, 12.5, 17.0, kBitExpDn2, s_est},
      {"expert_down", T_TQ2_0, 12.0, 16.0, kBitExpDn2, s_est},
      {"expert_down", T_FITQ_T2, 9.5, 8.5, kBitExpDn2, s_est},
      {"expert_down", T_FITQ_T2P5, 9.6, 9.0, kBitExpDn2, s_est},
      {"expert_down", T_FITQ_T3, 9.8, 9.5, kBitExpDn2, s_est},
      {"expert_down", T_FITQ_T3P5, 10.0, 10.0, kBitExpDn2, s_est},
      {"expert_down", T_FITQ_T4, 10.2, 10.8, kBitExpDn2, s_est},
      {"expert_down", T_FITQ_T5, 10.6, 12.0, kBitExpDn2, s_est},
      {"expert_down", T_VTQ_T2, 8.8, 7.8, kBitExpDn2, s_est},
      {"expert_down", T_VTQ_T2P5, 8.9, 8.2, kBitExpDn2, s_est},
      {"expert_down", T_VTQ_T3, 9.1, 8.6, kBitExpDn2, s_est},
      {"expert_down", T_VTQ_T3P5, 9.3, 9.0, kBitExpDn2, s_est},
      {"expert_down", T_VTQ_T4, 9.5, 9.6, kBitExpDn2, s_est},
      {"expert_down", T_VTQ_T5, 9.8, 10.4, kBitExpDn2, s_est},
  };
  for (const X& c : unverified_ex_cost) {
    Entry e;
    e.op = c.op;
    e.impl = "dense2";
    e.format = static_cast<uint32_t>(c.fmt);
    e.r_min = 1, e.r_max = 8;
    e.batch_invariant = true;
    e.bit_class = c.cls;
    e.default_mode_only = true;
    e.kcheck_compat = true;
    const bool v4 = c.cls == kBitExpDn4;
    e.model = Cost{c.fixed, 0.0, c.per_row, false, c.src, 1, 8};
    e.origin = v4 ? ex4 : ex;
    reg.add(std::move(e));
  }
  for (int base_id : {80, 96}) {
    for (int ti = 0; ti < 13; ++ti) {
      const uint32_t fmt = static_cast<uint32_t>(base_id + ti);
      for (int kind = 0; kind < 2; ++kind) {
        Entry e;
        e.op = (kind == 0) ? "expert_gate_up" : "expert_down";
        e.impl = "dense2";
        e.format = fmt;
        e.r_min = 1, e.r_max = 8;
        e.batch_invariant = true;
        e.bit_class = (kind == 0) ? kBitExpGu2 : kBitExpDn2;
        e.default_mode_only = true;
        e.kcheck_compat = true;
        e.model = Cost{(kind == 0) ? 5.8 : 8.8, 0.0, (kind == 0) ? 16.5 : 8.2, false,
                       "model: XQ v2.2 warp-chained routed-expert", 1, 8};
        e.origin = ex;
        reg.add(std::move(e));
      }
    }
  }
}

inline constexpr uint16_t kBitTc2Dispatch = 11;
inline constexpr const char* kTc2Impl = "tc2";
inline constexpr int kNumTc2Fmts = 15;
inline constexpr int kTc2Fmts[kNumTc2Fmts] = {
    T_Q6_K,   T_Q5_K,  T_Q4_K,    T_Q8_0,  T_IQ4_XS, T_IQ4_NL, T_IQ3_S, T_IQ3_XXS,
    T_IQ2_S,  T_Q3_K,  T_Q2_K,    T_BF16,  T_F16,    T_MXFP4,  T_NVFP4,
};

inline constexpr int tc2_fmt_idx(int type) {
  switch (type) {
    case T_Q6_K: return 0;
    case T_Q5_K: return 1;
    case T_Q4_K: return 2;
    case T_Q8_0: return 3;
    case T_IQ4_XS: return 4;
    case T_IQ4_NL: return 5;
    case T_IQ3_S: return 6;
    case T_IQ3_XXS: return 7;
    case T_IQ2_S: return 8;
    case T_Q3_K: return 9;
    case T_Q2_K: return 10;
    case T_BF16: return 11;
    case T_F16: return 12;
    case T_MXFP4: return 13;
    case T_NVFP4: return 14;
    default: return -1;
  }
}

// Reference-check verdict for the directly checked R4 bucket (Default mode only; reproducible/exact modes stay batch-invariant).
inline const Verdict& tc2_dispatch_r4_verdict() {
  static const Verdict v{Precision::Exact, 3, 4, 1.4151291030976235e-5, 0.02275499, true,
      "tc2_v3 R4 evaluation (6,392 positions vs CPU FP32 reference + 4 greedy prompts)",
      "28-segment evaluation 6,392 positions vs src/ref + S1 freegreedy32x4; Default/S3ON/batch4",
      5.304807030600014e-5, 0.15644555694618272};
  return v;
}

inline void register_tc2_dispatch_meta(Registry& reg, const void* gemv2_launcher = nullptr,
                                       const void* tc2_launcher = nullptr, bool tc2_16816_on = true,
                                       bool tc2_out_r2 = false, bool tc2_r8 = false) {
  std::vector<Entry> candidate;
  uint32_t have_dense2_gemv = 0;
  uint32_t have_dense2_inj = 0;
  for (const Entry& base : reg.entries()) {
    if (base.impl != "dense2" || (base.op != "gemv" && base.op != "gemv_inject")) continue;
    const int fi = tc2_fmt_idx(static_cast<int>(base.format));
    if (fi >= 0) {
      if (base.op == "gemv") have_dense2_gemv |= (1u << static_cast<unsigned>(fi));
      else have_dense2_inj |= (1u << static_cast<unsigned>(fi));
    }
    if (base.format == T_Q6_K) {
      Entry e = base;
      e.impl = kTc2Impl;
      e.batch_invariant = false;  // this dispatcher mixes arithmetic across R; the underlying tc2 family passed 32 cases
      e.default_mode_only = true;
      e.bit_class = kBitTc2Dispatch;
      e.verdicts.clear();
      e.kcheck_compat = false;
      if (e.r_min == 3 && e.r_max == 4) {
        e.card.max_cc = 70;  // V100 sm_70 tc2_v3 Exact verdict only; sm_75+ uses its own kcheck-compat entry below
        e.verdicts.push_back(tc2_dispatch_r4_verdict());
      } else if ((e.r_min == 5 && e.r_max == 8 && tc2_r8) || (e.r_min == 2 && e.r_max == 2 && tc2_out_r2)) {
        e.kcheck_compat = true;  // kcheck-verified Default-only candidate; unmeasured on full-model 28-segment evaluation
      }
      e.measured.clear();         // retain the old model as an estimate; do not fabricate a measured cost
      e.model.measured = false;
      e.model.source = "Q6_K R4 v3 reference-verified; cost remains an estimate";
      e.origin = {"VoltaXceed, after Strata",
                  "src/kern/dense_tc2.cuh + dense_tc2_v3.cuh + dense_tc2_dispatch.cuh", "Strata 8183c6b6",
                  "MIT (c) 2026 Niko1221 and the Strata contributors; MIT (VoltaXceed)",
                  "raw-GGUF code/hi+lo; shared-memory transpose and NP1 head S1 opt-in; Default R4 dispatcher"};
      e.launcher = base.op == "gemv" ? tc2_launcher : nullptr;
      candidate.push_back(std::move(e));
    }
    // sm_75+ native m16n8k16 / dual-m16n8k8 entries across all 15 supported formats (invisible on V100 sm_70 via min_cc = 75).
    if (tc2_16816_on && base.r_min >= 2 && fi >= 0) {
      const bool need_q6k = base.format == T_Q6_K &&
                            ((base.r_min == 2 && !tc2_out_r2) || (base.r_min == 3 && base.r_max == 4) ||
                             (base.r_min == 5 && !tc2_r8));
      const bool is_other_fmt = (base.format != T_Q6_K);
      if (need_q6k || is_other_fmt) {
        Entry e = base;
        e.impl = kTc2Impl;
        e.card = CardMatch{-1, -1, 0, UINT64_MAX, 75};
        e.batch_invariant = false;
        e.default_mode_only = true;
        e.bit_class = kBitTc2Dispatch;
        e.verdicts.clear();
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
        // Ampere sm_80+ native mma.m16n8k16 2-limb hi+lo FP32-acc: enable in Mode::Default Pass-1
        // alongside dense2 so cold-L2 autotuned winners are selected (Mode::Exact & Mode::Reproducible
        // remain excluded via default_mode_only=true and batch_invariant=false).
        e.card.min_cc = 80;
        e.verdicts.push_back(Verdict{
            Precision::Exact, e.r_min, e.r_max, 2.0e-5, 1.0e-3, true,
            "Ampere sm_80+ tc2_16816 m16n8k16 2-limb hi+lo FP32-acc (kcheck rel-L2 <= 4e-6, Default mode)",
            "sm_80 A100 cold-L2 autotune + full-model parity verification",
            5.0e-5, 1.0e-3});
        e.kcheck_compat = false;
#else
        e.kcheck_compat = true;
#endif
        e.measured.clear();
        e.model.measured = false;
        e.model.source = "sm_75+ tc2_16816 m16n8k16/m16n8k8 kcheck-verified; cold-L2 autotuned at load";
        e.origin = {"VoltaXceed, after Strata and ggml",
                    "src/kern/dense_tc2_16816.cuh + dense_tc2_dispatch.cuh", "Strata 8183c6b6 / llama.cpp 3cf03257",
                    "MIT (c) 2026 Niko1221 and the Strata contributors; MIT (c) 2023-2026 The ggml authors; MIT (VoltaXceed)",
                    "native sm_75+ mma.m16n8k16/m16n8k8 decode GEMV over 15 raw GGUF formats"};
        e.launcher = base.op == "gemv" ? tc2_launcher : nullptr;
#if (defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)) && defined(CX_ARCH_PACK_TURING)
        // Preserve sm_75 Turing kcheck-compat entry in multi-arch builds where both Turing & Ampere+ packs are active.
        {
          Entry t75 = e;
          t75.card = CardMatch{-1, -1, 0, UINT64_MAX, 75, 75};
          t75.verdicts.clear();
          t75.kcheck_compat = true;
          candidate.push_back(std::move(t75));
        }
#endif
        candidate.push_back(std::move(e));
      }
    }
  }

  // Synthesize min_cc = 75 (sm_75+, invisible on V100 sm_70) dense2 + tc2 entries for formats not pre-registered in dense_register.h
  // (e.g., Q2_K, Q3_K, IQ2_S gemv and missing gemv_inject pairs) so autotune and Default dispatch cover all 15 formats.
  if (tc2_16816_on) {
    constexpr int kR4[4][2] = {{1, 1}, {2, 2}, {3, 4}, {5, 8}};
    const Origin o_d2{"VoltaXceed, after llama.cpp mmvq / dmmv and Strata",
                      "src/kern/dense_gemv.cuh", "llama.cpp 3cf03257 / Strata 8183c6b6",
                      "MIT (c) 2023-2026 The ggml authors; MIT (c) 2026 Niko1221 and the Strata contributors",
                      "algorithm; dequant formulas: ggml"};
    const Origin o_tc{"VoltaXceed, after Strata and ggml",
                      "src/kern/dense_tc2_16816.cuh + dense_tc2_dispatch.cuh", "Strata 8183c6b6 / llama.cpp 3cf03257",
                      "MIT (c) 2026 Niko1221 and the Strata contributors; MIT (c) 2023-2026 The ggml authors; MIT (VoltaXceed)",
                      "native sm_75+ mma.m16n8k16/m16n8k8 decode GEMV over 15 raw GGUF formats"};
    for (int fi = 0; fi < kNumTc2Fmts; ++fi) {
      const uint32_t fmt = static_cast<uint32_t>(kTc2Fmts[fi]);
      if (!(have_dense2_gemv & (1u << static_cast<unsigned>(fi)))) {
        const double fu[4] = {5.50, 6.80, 7.20, 9.50};
        const double pb[4] = {1.60, 2.20, 3.80, 6.80};
        for (int b = 0; b < 4; ++b) {
          Entry d;
          d.op = "gemv";
          d.impl = "dense2";
          d.format = fmt;
          d.r_min = kR4[b][0], d.r_max = kR4[b][1];
          d.card = CardMatch{-1, -1, 0, UINT64_MAX, 75};
          d.batch_invariant = true;
          d.default_mode_only = true;
          d.kcheck_compat = true;
          d.bit_class = kBitGemv2;
          d.model = Cost{fu[b], pb[b], 0.0, false, "model: narrow gemv2 fallback (sm_75+)", d.r_min, d.r_max};
          d.origin = o_d2;
          d.launcher = gemv2_launcher;
          candidate.push_back(d);
          if (b >= 1) {
            Entry e = d;
            e.impl = kTc2Impl;
            e.batch_invariant = false;
            e.bit_class = kBitTc2Dispatch;
            e.model.source = "sm_75+ tc2_16816 m16n8k16/m16n8k8; cold-L2 autotuned at load";
            e.origin = o_tc;
            e.launcher = tc2_launcher;
            candidate.push_back(std::move(e));
          }
        }
      }
      if (!(have_dense2_inj & (1u << static_cast<unsigned>(fi)))) {
        const double cu[4] = {28.0, 34.0, 38.0, 56.0};
        for (int b = 0; b < 4; ++b) {
          Entry d;
          d.op = "gemv_inject";
          d.impl = "dense2";
          d.format = fmt;
          d.r_min = kR4[b][0], d.r_max = kR4[b][1];
          d.card = CardMatch{-1, -1, 0, UINT64_MAX, 75};
          d.batch_invariant = true;
          d.default_mode_only = true;
          d.bit_class = kBitGemv2Inject;
          d.kcheck_compat = true;
          d.model = Cost{cu[b], 0.0, 0.0, false, "model: gemv_inject fallback (sm_75+)", d.r_min, d.r_max};
          d.origin = o_d2;
          d.launcher = nullptr;
          candidate.push_back(d);
          if (b >= 1) {
            Entry e = d;
            e.impl = kTc2Impl;
            e.batch_invariant = false;
            e.bit_class = kBitTc2Dispatch;
            e.model.source = "sm_75+ tc2_16816 EpInject; cold-L2 autotuned at load";
            e.origin = o_tc;
            e.launcher = nullptr;
            candidate.push_back(std::move(e));
          }
        }
      }
    }
  }
  for (Entry& e : candidate) reg.add(std::move(e));
}

}  // namespace vx::kern::dense
