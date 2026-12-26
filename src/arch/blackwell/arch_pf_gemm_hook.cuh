#pragma once
// src/arch/blackwell/arch_pf_gemm_hook.cuh
// BlackwellXceed (sm_120a: RTX 50xx / RTX PRO 6000; sm_121a: DGX Spark GB10 UMA)
// Lightweight forwarders into the dedicated sm_120a/121a TU (bw_moe_kernels_sm120.cu).

#include <cuda_runtime.h>

#include "arch/blackwell/bw_common_sm120.cuh"
#include "arch/blackwell/bw_moe_kernels_sm120.h"
#include "kern/pf_gemm.cuh"

namespace vx::gpu {
bool pf_tpep_is_bucketed_ntiles(const int32_t* n_tiles);
bool pf_tpep_is_t64_ntiles(const int32_t* n_tiles);
}  // namespace vx::gpu

namespace vx::arch::blackwell_pf {
using namespace vx::kern;
using namespace vx::arch::blackwell;

template <int T, bool HILO, bool L4>
inline bool try_launch_pf_ggml(PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  if constexpr (!L4 && (T == T_GGML_NVFP4 || T == T_MXFP4 || T == T_NVFP4)) {
    if (!is_blackwell_sm12x(cc)) return false;
    const bool is_t64 = (a.tiles && a.n_tiles && vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles));
    return bw_try_launch_pf_ggml(T, HILO, false, a, grid, s, cc, is_t64);
  } else {
    (void)a; (void)grid; (void)s; (void)cc;
    return false;
  }
}

template <int VTYPE, bool HILO>
inline bool try_launch_pf_vtq(PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  if (!is_blackwell_sm12x(cc)) return false;
  const bool is_t64 = (a.tiles && a.n_tiles && vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles));
  return bw_try_launch_pf_vtq(VTYPE, HILO, a, grid, s, cc, is_t64);
}

inline bool try_launch_pf_kcheck_t64(uint32_t type, PfGemmArgs a, dim3 grid, cudaStream_t s, int cc) {
  if (!is_blackwell_sm12x(cc)) return false;
  return bw_try_launch_pf_kcheck_t64(type, a, grid, s, cc);
}

}  // namespace vx::arch::blackwell_pf
