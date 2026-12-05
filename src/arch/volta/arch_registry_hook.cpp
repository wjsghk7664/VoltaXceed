#include "arch/arch_hooks.h"
#include "kern/registry.h"

namespace vx::arch {

const char* pack_name() { return "volta"; }

void register_arch_pack_entries(vx::kern::Registry& /*reg*/) {
  // Volta sm_70 specialized decode (hc_tc_volta, l1x_tc2_volta), static Q6_K TC2 table,
  // and T64/dynamic-NB Volta TC MoE prefill kernels are active via arch_decode_hooks.cuh,
  // arch_tc2_table.cuh, and arch_pf_gemm_hook.cuh.
}

}  // namespace vx::arch
