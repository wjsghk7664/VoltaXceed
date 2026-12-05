#pragma once
// src/arch/arch_hooks.h
// Public extension contract between CUDAXceed core and per-architecture forks
// (VoltaXceed, AmpereXceed, BlackwellXceed, or community hardware forks).
//
// Each fork places its overrides inside src/arch/<pack>/ and sets -DCX_ARCH_PACK=<pack>:
//   1. arch_pack.cmake          : CMake hook adding arch-specific .cpp/.cu sources & default SM targets
//   2. arch_decode_hooks.cuh    : Specialized decode HC-TC / router / L1X kernel hooks
//   3. arch_tc2_table.cuh       : Static per-shape TC2 decode GEMV dispatch overrides
//   4. arch_pf_gemm_hook.cuh    : Specialized MoE / dense prefill Tensor-Core GEMM dispatch
//   5. arch_registry_hook.cpp   : Registers fork kernel Entry/CardMatch/Cost/Verdict into kern::Registry

namespace vx::kern { class Registry; }

namespace vx::arch {

// Active architecture pack name (e.g. "portable", "volta", "ampere", "blackwell").
const char* pack_name();

// Called at the end of default/validation Registry construction so forks register
// architecture-specific kernels without editing upstream src/kern/registry.cpp.
void register_arch_pack_entries(vx::kern::Registry& reg);

}  // namespace vx::arch
