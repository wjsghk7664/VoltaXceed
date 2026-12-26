#pragma once
// src/arch/ampere/arch_tc2_table.cuh
// AmpereXceed (sm_80 GA100) static per-shape decode TC2 winner table.
//
// Populated from physical A100 SXM4 80GB (sm_80, CUDA 13.4, 108 SMs, 1,697 GB/s HBM2e)
// cold-L2 autotune sweeps (kcheck_sm80_r1.log) across Q8_0(8), Q6_K(14), Q5_K(13), Q4_K(12),
// IQ4_XS(23), IQ4_NL(20), IQ3_S(21), MXFP4(39), NVFP4(54), BF16(30), F16(1).
// Runtime cold-L2 autotune cache (schema 3) remains primary; this table provides accurate static fallback
// when VX_AUTOTUNE_TC2=0 is requested.

namespace vx::arch::ampere_tc2 {

inline constexpr bool tc2_static_winner(int type, int K, int M, int T,
                                        int cc_major, int cc_minor,
                                        bool /*out_r2_on*/, bool force_tc2) {
  if (force_tc2) return true;
  if (cc_major < 8 || (cc_major == 8 && cc_minor < 0) || T < 2) return false;
  // Never pick tc2 on tiny-M shapes (e.g. M <= 1024 shared gate/up) where FP16 staging overhead exceeds TC win.
  if (M <= 1024 && K <= 2560) return false;
  // R=4..16: tc2_16816 wins decisively (1.19x..1.94x cold-L2) across all wide dense projections on sm_80.
  if (T >= 4) {
    return type == 8 || type == 14 || type == 13 || type == 12 ||
           type == 23 || type == 20 || type == 21 ||
           type == 39 || type == 54 || type == 30 || type == 1;
  }
  // R=2: only shapes with >= 1.07x cold-L2 speedup (out_proj K>=4096, Q4_K/Q8_0 medium-M).
  if (K >= 4096) {
    return type == 8 || type == 14 || type == 12 || type == 23 || type == 39;
  }
  return (type == 8 && M >= 4096 && M <= 10240) || (type == 12 && M >= 4096);
}

inline constexpr bool tc2_static_use_v3(int /*R*/, int /*K*/, int /*M*/, bool /*out_r2_on*/) {
  return false;  // sm_80 uses m16n8k16 (code=3), never Volta sm_70 m8n8k4 v3
}

}  // namespace vx::arch::ampere_tc2
