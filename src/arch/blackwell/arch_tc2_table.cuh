#pragma once
// src/arch/blackwell/arch_tc2_table.cuh
// BlackwellXceed (sm_120a: RTX 50xx / RTX PRO 6000; sm_121a: DGX Spark GB10 UMA)
// Static per-shape decode TC2 winner table.
//
// Accounting for Blackwell consumer/workstation hardware ratios:
//   - GeForce/Workstation sm_120a (GDDR7 448..1,792 GB/s) has half-rate FP16->FP32 MMA vs 4x NVFP4/MXFP4
//     and 2x IMMA/MXFP8; TC2 m16n8k16 wins at T >= 4 on wide projections and T >= 2 on K >= 4096.
//   - DGX Spark sm_121a (227 GB/s LPDDR5X UMA, high compute-to-bandwidth ratio) wins with TC2 at T >= 2
//     across nearly all projections (DFlash2 B=16 / SpecTree single-weight-read batching!).

namespace vx::arch::blackwell_tc2 {

inline constexpr bool tc2_static_winner(int type, int K, int M, int T,
                                        int cc_major, int cc_minor,
                                        bool /*out_r2_on*/, bool force_tc2) {
  if (force_tc2) return true;
  if (cc_major != 12 || T < 2) return false;
  if (M <= 512 && K <= 2048) return false;

  const bool is_spark = (cc_minor == 1);
  const bool supported = (type == 8 || type == 14 || type == 13 || type == 12 ||
                          type == 23 || type == 20 || type == 21 ||
                          type == 39 || type == 40 || type == 54 || type == 30 || type == 1);
  if (!supported) return false;

  // DGX Spark (sm_121a, 227 GB/s UMA): memory-bound -> TC2 single-read wins even at T >= 2!
  if (is_spark) {
    return (M >= 1024 || K >= 2048);
  }
  // RTX 50xx / RTX PRO 6000 (sm_120a, GDDR7):
  if (T >= 4) {
    return (M >= 1024 || K >= 2560);
  }
  // T == 2..3: win on wide projections (out_proj / FFN / QKV)
  return (K >= 4096) || (M >= 4096 && (type == 8 || type == 12 || type == 39 || type == 40 || type == 54));
}

inline constexpr bool tc2_static_use_v3(int /*R*/, int /*K*/, int /*M*/, bool /*out_r2_on*/) {
  return false;
}

}  // namespace vx::arch::blackwell_tc2
