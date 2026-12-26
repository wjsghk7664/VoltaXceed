#pragma once
// src/arch/arch_hooks.h
// Unified multi-pack extension contract between CUDAXceed core and per-architecture packs
// (volta, ampere, ada_hopper, blackwell, portable).
//
// Upstream CUDAXceed links multiple architecture packs into a single binary and dispatches
// dynamically by runtime GPU compute capability (cc_major, cc_minor), falling back cleanly
// to the portable pack whenever an op or model has not yet been specialized for a given SM.

#include <string_view>

namespace vx::kern { class Registry; }

namespace vx::arch {

// Comma-separated active architecture pack list compiled into this binary
// (e.g. "volta,ampere,blackwell,portable" or "ampere,portable").
const char* pack_name();
const char* active_packs_csv();
bool is_pack_compiled(std::string_view pack);

// Per-pack registration hooks (invoked by register_arch_pack_entries for all active packs).
void register_portable_pack_entries(vx::kern::Registry& reg);
void register_volta_pack_entries(vx::kern::Registry& reg);
void register_turing_pack_entries(vx::kern::Registry& reg);
void register_ampere_pack_entries(vx::kern::Registry& reg);
void register_ada_pack_entries(vx::kern::Registry& reg);
void register_blackwell_pack_entries(vx::kern::Registry& reg);

// Master entrypoint called during Registry construction.
void register_arch_pack_entries(vx::kern::Registry& reg);

}  // namespace vx::arch
