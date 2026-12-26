#pragma once
// src/arch/arch_tc2_table.cuh
// Unified multi-pack runtime TC2 decode winner dispatcher.

#if defined(CX_ARCH_PACK_VOLTA)
#include "volta/arch_tc2_table.cuh"
#endif
#if defined(CX_ARCH_PACK_TURING)
#include "turing/arch_tc2_table.cuh"
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
#include "blackwell/arch_tc2_table.cuh"
#endif
#if defined(CX_ARCH_PACK_AMPERE)
#include "ampere/arch_tc2_table.cuh"
#endif

namespace vx::arch {

inline bool tc2_static_winner(int type, int K, int M, int T,
                              int cc_major, int cc_minor,
                              bool out_r2_on, bool force_tc2) {
  if (force_tc2) return true;
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc_major == 7 && cc_minor == 0) {
    return volta_tc2::tc2_static_winner(type, K, M, T, cc_major, cc_minor, out_r2_on, force_tc2);
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc_major == 7 && cc_minor == 5) {
    return turing_tc2::tc2_static_winner(type, K, M, T, cc_major, cc_minor, out_r2_on, force_tc2);
  }
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (cc_major == 12) {
    return blackwell_tc2::tc2_static_winner(type, K, M, T, cc_major, cc_minor, out_r2_on, force_tc2);
  }
#endif
#if defined(CX_ARCH_PACK_AMPERE)
  if (cc_major >= 8) {
    return ampere_tc2::tc2_static_winner(type, K, M, T, cc_major, cc_minor, out_r2_on, force_tc2);
  }
#endif
  (void)type; (void)K; (void)M; (void)T; (void)cc_major; (void)cc_minor; (void)out_r2_on;
  return false;
}

inline bool tc2_static_use_v3(int R, int K, int M, bool out_r2_on, int cc_major = 0, int cc_minor = 0) {
#if defined(CX_ARCH_PACK_VOLTA)
  if ((cc_major == 7 && cc_minor == 0) || cc_major == 0) {
    return volta_tc2::tc2_static_use_v3(R, K, M, out_r2_on);
  }
#endif
  (void)R; (void)K; (void)M; (void)out_r2_on; (void)cc_major; (void)cc_minor;
  return false;
}

}  // namespace vx::arch
