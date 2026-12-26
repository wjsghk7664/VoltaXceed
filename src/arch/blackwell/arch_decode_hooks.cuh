#pragma once
// src/arch/blackwell/arch_decode_hooks.cuh
// BlackwellXceed (sm_120a / sm_121a) specialized decode hooks.
// Inherits Ampere+ full-rate IMMA Q8S HC + R5 cooperative mega-kernels while forwarding
// Blackwell 5th-gen FP4 (NVFP4/MXFP4) & MXFP8/VTQ MoE kernels to the dedicated sm_120a/121a TU.

#if !defined(CX_ARCH_DECODE_HOOKS_UNIFIED)
#if defined(CX_ARCH_PACK_AMPERE)
#include "ampere/arch_decode_hooks.cuh"
#else
#include "portable/arch_decode_hooks.cuh"
#endif
#endif

#include "blackwell/bw_common_sm120.cuh"
#include "blackwell/bw_moe_kernels_sm120.h"
