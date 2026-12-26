#include "arch/arch_hooks.h"
#include "kern/registry.h"

namespace vx::arch {

void register_portable_pack_entries(vx::kern::Registry& /*reg*/) {
  // Base portable kernels across sm_61..sm_121a are registered in src/kern/registry.cpp.
}

}  // namespace vx::arch
