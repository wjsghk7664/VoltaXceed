#include "arch/arch_hooks.h"
#include "kern/registry.h"

namespace vx::arch {

void register_ada_pack_entries(vx::kern::Registry& /*reg*/) {
  // Ada Lovelace sm_89 specialized Ada-Dual-8 kernels:
  //   - Adaptive per-device hardware telemetry & L2 Persistence policy (`src/arch/ada/ada_policy.h`, `ada_l2_policy.cuh`)
  //   - Zero-SMEM AdaPair-S8 Direct-IMMA (`src/arch/ada/adapair_s8_imma_sm89.cuh`) for VTQ 1.0 / ATQ 1.0
  //   - Adaptive Full-Rate FP8 E4M3 (f16-acc per-K=128 -> f32 / L40S f32-acc) GEMM (`src/arch/ada/ada_fp8_gemm_sm89.cuh`)
  //   - L2-Resident QAT NVFP4 -> E4M3/128 bridge (`src/arch/ada/ada_nvfp4_e4m3_sm89.cuh`)
}

}  // namespace vx::arch
