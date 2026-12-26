#include "arch/arch_hooks.h"
#include "kern/dense_register.h"
#include "kern/registry.h"

namespace vx::arch {

void register_blackwell_pack_entries(vx::kern::Registry& reg) {
  using namespace vx::kern;
  // Blackwell sm_120a (RTX 50xx / RTX PRO 6000) & sm_121a (DGX Spark GB10 UMA):
  // Register 5th-gen block-scaled FP4 (mxf4nvf4) & full-rate MXFP8 (mxf8f6f4) prefill/decode entries.
  constexpr int kPfRmax = 1 << 24;
  CardMatch sm12x{};
  sm12x.cc_major = 12;
  sm12x.cc_minor = -1;
  sm12x.min_cc = 120;

  const Origin fp4_origin{
      "BlackwellXceed sm_120a/121a 5th-gen block-scaled FP4 (m16n8k64.kind::mxf4nvf4)",
      "src/arch/blackwell/bw_fp4_moe_sm120.cuh, arch_pf_gemm_hook.cuh",
      "",
      "MIT (BlackwellXceed)",
      "original"};
  const Verdict fp4_verdict{
      Precision::Lossy, 1, kPfRmax, 0.0, 0.0, false,
      "Blackwell sm_120a/121a native W4A4 1-Term (pf_hi) & 2-Term Residual (HILO) block-scaled FP4 MoE/Dense",
      "sm_120a/121a SASS & kcheck synthetic parity", 1.0, 0.0};

  auto add_bw_pf = [&](const char* op, const char* impl, uint32_t fmt, bool default_only, Lossy lossy,
                       const char* feat, const Origin& orig, const Verdict& verd) {
    Entry e;
    e.op = op;
    e.impl = impl;
    e.format = fmt;
    e.r_min = 1;
    e.r_max = kPfRmax;
    e.card = sm12x;
    e.batch_invariant = false;
    e.default_mode_only = default_only;
    e.lossy = lossy;
    e.feature = feat;
    e.kcheck_compat = true;
    e.model = Cost{2.0, 0.0, 0.0, false, "model: sm_120a/121a 5th-gen block-scaled TC"};
    e.origin = orig;
    e.verdicts.push_back(verd);
    reg.add(std::move(e));
  };

  for (uint32_t fmt : {static_cast<uint32_t>(T_GGML_NVFP4),
                       static_cast<uint32_t>(T_MXFP4),
                       static_cast<uint32_t>(T_NVFP4)}) {
    add_bw_pf("pf_gemm_hi", "bw_mxf4nvf4_sm120", fmt, true, Lossy::DefaultOn, "pf_hi", fp4_origin, fp4_verdict);
  }

  const Origin mxfp8_origin{
      "BlackwellXceed sm_120a/121a full-rate MXFP8 (m16n8k32.kind::mxf8f6f4) VTQ/FP8 MoE",
      "src/arch/blackwell/bw_mxfp8_vtq_moe_sm120.cuh, arch_pf_gemm_hook.cuh",
      "",
      "MIT (BlackwellXceed)",
      "original"};
  const Verdict mxfp8_verdict{
      Precision::Lossy, 1, kPfRmax, 0.0004, 0.0, false,
      "Blackwell sm_120a/121a full-rate MXFP8 VTQ 1.0 MoE prefill (2x full-rate FP32-accum vs GeForce half-rate FP16)",
      "sm_120a/121a SASS & kcheck synthetic parity", 1.0, 0.0};

  for (uint32_t fmt : {static_cast<uint32_t>(T_VTQ_T2), static_cast<uint32_t>(T_VTQ_T2P5),
                       static_cast<uint32_t>(T_VTQ_T3), static_cast<uint32_t>(T_VTQ_T3P5),
                       static_cast<uint32_t>(T_VTQ_T4), static_cast<uint32_t>(T_VTQ_T5)}) {
    add_bw_pf("pf_gemm_hi", "bw_mxfp8_vtq_sm120", fmt, true, Lossy::DefaultOn, "pf_hi", mxfp8_origin, mxfp8_verdict);
  }
}

}  // namespace vx::arch
