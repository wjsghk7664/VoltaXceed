#pragma once
// src/arch/portable/arch_pf_gemm_hook.cuh
// Portable CUDAXceed default: delegate all prefill GEMMs to the portable multi-SM
// pf_gemm_kernel / pf_gemm_nl3_kernel (supports sm_61..sm_121a including cp.async on sm_80+).
// Architecture forks override these hooks to inject custom MoE/dense prefill kernels
// (e.g. Volta T64/dynamic-NB, Ampere cp.async BF16, Blackwell TMA + NVFP4).

#include <cuda_runtime.h>
#include "kern/pf_gemm.cuh"

namespace vx::arch {

template <int T, bool HILO, bool L4>
inline bool try_launch_pf_ggml(vx::kern::PfGemmArgs& /*a*/, dim3& /*grid*/, cudaStream_t /*s*/, int /*cc*/) {
  return false;
}

template <int NT, bool HILO>
inline bool try_launch_pf_nl3(vx::kern::PfGemmArgs& /*a*/, dim3& /*grid*/, cudaStream_t /*s*/, int /*cc*/) {
  return false;
}

inline bool pf_fitq_t64_supported(int /*cc*/) { return false; }

template <int FTYPE, bool HILO>
inline bool try_launch_pf_fitq(vx::kern::PfGemmArgs& /*a*/, dim3& /*grid*/, cudaStream_t /*s*/, int /*cc*/) {
  return false;
}

template <int VTYPE, bool HILO>
inline bool try_launch_pf_vtq(vx::kern::PfGemmArgs& /*a*/, dim3& /*grid*/, cudaStream_t /*s*/, int /*cc*/) {
  return false;
}

template <int VTYPE>
inline bool try_launch_pf_vtq_gu_silu(const vx::kern::PfGemmArgs& /*a*/, int64_t /*slab_gu*/, float* /*hbuf*/,
                                      dim3 /*grid*/, cudaStream_t /*s*/, int /*cc*/) {
  return false;
}

}  // namespace vx::arch
