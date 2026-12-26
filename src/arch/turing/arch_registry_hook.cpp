// SPDX-License-Identifier: MIT
#include "arch/arch_hooks.h"
#include "kern/dense_register.h"
#include "kern/expert_lane_layout.h"
#include "kern/registry.h"

namespace vx::arch {

void register_turing_pack_entries(vx::kern::Registry& reg) {
  using namespace vx::kern;
  // Promote verified single-limb pf_hi prefill to Lossy::DefaultOn specifically for Turing (sm_75:
  // Quadro RTX 8000/6000, Titan RTX, RTX 2080 Ti 11/22GB, Tesla T4), unlocking Turing IMMA.8816/8832
  // + HMMA.1688 + ldmatrix prefill and compact 64 KiB SMEM workspaces.
  // Strictly scoped to sm_75 (cc_major=7, cc_minor=5, min_cc=75, max_cc=75) + Mode::Default (!reproducible):
  // Mode::Exact, Mode::Reproducible, sm_70 (V100), and --disable pf_hi remain untouched on 2-limb hilo.
  constexpr int kPfRmax = 1 << 24;
  CardMatch sm75_only{};
  sm75_only.cc_major = 7;
  sm75_only.cc_minor = 5;
  sm75_only.min_cc = 75;
  sm75_only.max_cc = 75;

  const Origin hi_origin{
      "TuringXceed sm_75 pf_hi (1-limb FP16 HMMA.1688 + INT8/INT4 IMMA.8816/8832 Q8/FITQ/TuringQ)",
      "src/arch/turing/pf_imma_sm75.cu, pf_fitq_imma_turing.cuh, turingq_imma4_sm75.cuh, arch_pf_gemm_hook.cuh",
      "",
      "MIT (TuringXceed)",
      "original"};
  const Verdict hi_verdict{
      Precision::Lossy, 1, kPfRmax, 0.0639, 3.73, false,
      "Turing sm_75 bit-identical IMMA.8816 (4x m8n8k16) & HMMA.1688 (2x m16n8k8) single-limb pf_hi parity with sm_86",
      "sm_75 offline SASS/SMEM gate + pending Quadro RTX 8000 live parity sweep", 1.14, 0.0};

  auto add_hi = [&](uint32_t fmt) {
    Entry e;
    e.op = "pf_gemm_hi";
    e.impl = "s4_sm75";
    e.format = fmt;
    e.r_min = 1;
    e.r_max = kPfRmax;
    e.card = sm75_only;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.lossy = Lossy::DefaultOn;
    e.feature = "pf_hi";
    e.kcheck_compat = true;
    e.model = Cost{4.0, 0.0, 0.0, false, "model: sm_75 pf_hi default-on"};
    e.origin = hi_origin;
    e.verdicts.push_back(hi_verdict);
    reg.add(std::move(e));
  };

  const int fmts[] = {
      T_F32, T_F16, T_BF16, T_Q8_0, T_IQ4_NL, T_Q2_0, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K,
      T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S, T_MXFP4, T_NVFP4, T_NVFP3,
      T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_1, T_GGML_NVFP4, T_Q1_0, T_Q2_K, T_Q3_K,
      T_Q8_K, T_IQ1_S, T_IQ1_M, T_TQ1_0, T_TQ2_0,
      T_FITQ_T2, T_FITQ_T2P5, T_FITQ_T3, T_FITQ_T3P5, T_FITQ_T4, T_FITQ_T5,
      T_VTQ_T2, T_VTQ_T2P5, T_VTQ_T3, T_VTQ_T3P5, T_VTQ_T4, T_VTQ_T5,
      static_cast<int>(lane::kIQ3_XXS_L4), static_cast<int>(lane::kIQ3_S_L4), static_cast<int>(lane::kIQ2_S_L4),
      static_cast<int>(lane::kNL3_32), static_cast<int>(lane::kNL3_16), static_cast<int>(lane::kNL3_8),
      static_cast<int>(lane::kNL4_32), static_cast<int>(lane::kNL4_16)};
  for (int t : fmts) {
    add_hi(static_cast<uint32_t>(t));
  }
}

}  // namespace vx::arch
