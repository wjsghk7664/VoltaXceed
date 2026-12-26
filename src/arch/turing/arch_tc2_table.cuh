// SPDX-License-Identifier: MIT
#pragma once
// src/arch/turing/arch_tc2_table.cuh
// TuringXceed (sm_75: Quadro RTX 8000/6000, Titan RTX, RTX 2080 Ti, T4) static per-shape decode TC2 winner table.
// Runtime cold-L2 autotune cache remains primary; this table provides conservative static fallback
// when VX_AUTOTUNE_TC2=0 is requested, always routing Turing to HMMA.1688 (code=3) / IMMA.8816 (never Volta v3).

namespace vx::arch::turing_tc2 {

inline constexpr bool tc2_static_winner(int type, int K, int M, int T,
                                        int cc_major, int cc_minor,
                                        bool /*out_r2_on*/, bool force_tc2) {
  if (force_tc2) return true;
  if (cc_major != 7 || cc_minor != 5 || T < 2) return false;
  if (M <= 1024 && K <= 2560) return false;
  if (T >= 4) {
    return type == 8 || type == 14 || type == 13 || type == 12 ||
           type == 23 || type == 20 || type == 21 ||
           type == 39 || type == 54 || type == 30 || type == 1;
  }
  if (K >= 4096) {
    return type == 8 || type == 14 || type == 12 || type == 23 || type == 39;
  }
  return (type == 8 && M >= 4096 && M <= 10240) || (type == 12 && M >= 4096);
}

inline constexpr bool tc2_static_use_v3(int /*R*/, int /*K*/, int /*M*/, bool /*out_r2_on*/) {
  return false;  // sm_75 uses m16n8k16 (2x HMMA.1688, code=3) / IMMA.8816, never Volta sm_70 m8n8k4 v3
}

}  // namespace vx::arch::turing_tc2
