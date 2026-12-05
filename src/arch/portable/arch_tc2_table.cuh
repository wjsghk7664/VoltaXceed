#pragma once
// src/arch/portable/arch_tc2_table.cuh
// Portable CUDAXceed default: no hardcoded GPU-specific static TC2 winner table.
// Portable mode relies on generic dense2 GEMV + runtime L2-cold autotuning
// (VX_AUTOTUNE_TC2=1) and sm_75+/sm_80+ native m16n8k16 kernels.

namespace vx::arch {

inline constexpr bool tc2_static_winner(int /*type*/, int /*K*/, int /*M*/, int /*T*/,
                                        int /*cc_major*/, int /*cc_minor*/,
                                        bool /*out_r2_on*/, bool /*force_tc2*/) {
  return false;
}

inline constexpr bool tc2_static_use_v3(int /*R*/, int /*K*/, int /*M*/, bool /*out_r2_on*/) {
  return false;
}

}  // namespace vx::arch
