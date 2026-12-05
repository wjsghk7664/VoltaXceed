#include "arch/arch_hooks.h"
#include "kern/registry.h"

namespace vx::arch {

const char* pack_name() { return "portable"; }

void register_arch_pack_entries(vx::kern::Registry& /*reg*/) {
  // Portable upstream base registers no GPU-generation-specific overrides.
  // Architecture forks (VoltaXceed, AmpereXceed, BlackwellXceed) add their
  // specialized kernel entries, measured costs, and reference verdicts here.
}

}  // namespace vx::arch
