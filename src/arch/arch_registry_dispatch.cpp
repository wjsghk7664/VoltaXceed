#include "arch/arch_hooks.h"
#include "kern/registry.h"

#include <cstring>

namespace vx::arch {

const char* active_packs_csv() {
#if defined(CX_ARCH_PACK_NAME)
  return CX_ARCH_PACK_NAME;
#else
  return "portable";
#endif
}

const char* pack_name() {
  return active_packs_csv();
}

bool is_pack_compiled(std::string_view pack) {
  if (pack == "portable") return true;
#if defined(CX_ARCH_PACK_VOLTA)
  if (pack == "volta") return true;
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (pack == "turing") return true;
#endif
#if defined(CX_ARCH_PACK_AMPERE)
  if (pack == "ampere") return true;
#endif
#if defined(CX_ARCH_PACK_ADA)
  if (pack == "ada") return true;
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (pack == "blackwell") return true;
#endif
  return false;
}

void register_arch_pack_entries(vx::kern::Registry& reg) {
  register_portable_pack_entries(reg);
#if defined(CX_ARCH_PACK_VOLTA)
  register_volta_pack_entries(reg);
#endif
#if defined(CX_ARCH_PACK_TURING)
  register_turing_pack_entries(reg);
#endif
#if defined(CX_ARCH_PACK_AMPERE)
  register_ampere_pack_entries(reg);
#endif
#if defined(CX_ARCH_PACK_ADA)
  register_ada_pack_entries(reg);
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
  register_blackwell_pack_entries(reg);
#endif
}

}  // namespace vx::arch
