#pragma once
// src/arch/arch_decode_hooks.cuh
// Unified multi-pack decode hook router.
// Note: Ampere decode hooks already check runtime device_cc_code() >= 80 and fall back
// cleanly to portable kernels on pre-Ampere devices. When Volta pack is co-compiled,
// Volta sm_70 decode hooks are dispatched on cc == 70.

#if defined(CX_ARCH_PACK_BLACKWELL)
#include "blackwell/arch_decode_hooks.cuh"
#elif defined(CX_ARCH_PACK_AMPERE)
#include "ampere/arch_decode_hooks.cuh"
#elif defined(CX_ARCH_PACK_VOLTA)
#include "volta/arch_decode_hooks.cuh"
#else
#include "portable/arch_decode_hooks.cuh"
#endif
