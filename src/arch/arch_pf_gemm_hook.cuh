#pragma once
// src/arch/arch_pf_gemm_hook.cuh
// Unified multi-pack runtime prefill Tensor-Core GEMM dispatcher.
// Selects Volta (sm_70), Ampere+ (sm_80+), or Blackwell (sm_100a/120a/121a) specialized
// prefill kernels at runtime by GPU compute capability `cc`, falling back cleanly to the
// portable multi-SM pf_gemm_kernel across sm_61..sm_121a.

#include <cuda_runtime.h>
#include "kern/pf_gemm.cuh"

#if defined(CX_ARCH_PACK_VOLTA)
#include "volta/arch_pf_gemm_hook.cuh"
#endif
#if defined(CX_ARCH_PACK_TURING)
#include "turing/arch_pf_gemm_hook.cuh"
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
#include "blackwell/arch_pf_gemm_hook.cuh"
#endif
#if defined(CX_ARCH_PACK_AMPERE)
#include "ampere/arch_pf_gemm_hook.cuh"
#endif

namespace vx::arch {

template <int T, bool HILO, bool L4>
inline bool try_launch_pf_ggml(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 700 || cc == 70) {
    return volta_pf::try_launch_pf_ggml<T, HILO, L4>(a, grid, s, cc);
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 750 || cc == 75) {
    return turing_pf::try_launch_pf_ggml<T, HILO, L4>(a, grid, s, cc);
  }
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (cc == 120 || cc == 121 || cc == 1200 || cc == 1210) {
    if (blackwell_pf::try_launch_pf_ggml<T, HILO, L4>(a, grid, s, cc)) return true;
  }
#endif
#if defined(CX_ARCH_PACK_AMPERE)
  if (cc >= 800 || (cc >= 80 && cc < 200)) {
    return ampere_pf::try_launch_pf_ggml<T, HILO, L4>(a, grid, s, cc);
  }
#endif
  (void)a; (void)grid; (void)s; (void)cc;
  return false;
}

template <int NT, bool HILO>
inline bool try_launch_pf_nl3(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 700 || cc == 70) {
    return volta_pf::try_launch_pf_nl3<NT, HILO>(a, grid, s, cc);
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 750 || cc == 75) {
    return turing_pf::try_launch_pf_nl3<NT, HILO>(a, grid, s, cc);
  }
#endif
#if defined(CX_ARCH_PACK_AMPERE)
  if (cc >= 800 || (cc >= 80 && cc < 200)) {
    return ampere_pf::try_launch_pf_nl3<NT, HILO>(a, grid, s, cc);
  }
#endif
  (void)a; (void)grid; (void)s; (void)cc;
  return false;
}

inline bool pf_fitq_t64_supported(int cc) {
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 700 || cc == 70) {
    return volta_pf::pf_fitq_t64_supported(cc);
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 750 || cc == 75) {
    return turing_pf::pf_fitq_t64_supported(cc);
  }
#endif
#if defined(CX_ARCH_PACK_AMPERE)
  if (cc >= 800 || (cc >= 80 && cc < 200)) {
    return ampere_pf::pf_fitq_t64_supported(cc);
  }
#endif
  (void)cc;
  return false;
}

template <int FTYPE, bool HILO>
inline bool try_launch_pf_fitq(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 700 || cc == 70) {
    return volta_pf::try_launch_pf_fitq<FTYPE, HILO>(a, grid, s, cc);
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 750 || cc == 75) {
    return turing_pf::try_launch_pf_fitq<FTYPE, HILO>(a, grid, s, cc);
  }
#endif
#if defined(CX_ARCH_PACK_AMPERE)
  if (cc >= 800 || (cc >= 80 && cc < 200)) {
    return ampere_pf::try_launch_pf_fitq<FTYPE, HILO>(a, grid, s, cc);
  }
#endif
  (void)a; (void)grid; (void)s; (void)cc;
  return false;
}

template <int VTYPE, bool HILO>
inline bool try_launch_pf_vtq(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 700 || cc == 70) {
    return volta_pf::try_launch_pf_vtq<VTYPE, HILO>(a, grid, s, cc);
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 750 || cc == 75) {
    if (turing_pf::try_launch_pf_vtq<VTYPE, HILO>(a, grid, s, cc)) return true;
  }
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (cc == 120 || cc == 121 || cc == 1200 || cc == 1210) {
    if (blackwell_pf::try_launch_pf_vtq<VTYPE, HILO>(a, grid, s, cc)) return true;
  }
#endif
  (void)a; (void)grid; (void)s; (void)cc;
  return false;
}

template <int VTYPE>
inline bool try_launch_pf_vtq_gu_silu(const vx::kern::PfGemmArgs& a, int64_t slab_gu, float* hbuf,
                                      dim3 grid, cudaStream_t s, int cc) {
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 700 || cc == 70) {
    return volta_pf::try_launch_pf_vtq_gu_silu<VTYPE>(a, slab_gu, hbuf, grid, s, cc);
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 750 || cc == 75) {
    if (turing_pf::try_launch_pf_vtq_gu_silu<VTYPE>(a, slab_gu, hbuf, grid, s, cc)) return true;
  }
#endif
  (void)a; (void)slab_gu; (void)hbuf; (void)grid; (void)s; (void)cc;
  return false;
}

inline bool try_launch_pf_kcheck_t64(uint32_t type, vx::kern::PfGemmArgs a, dim3 grid, cudaStream_t s, int cc) {
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70 || cc == 700) {
    if (volta_pf::try_launch_pf_kcheck_t64(type, a, grid, s, cc)) return true;
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75 || cc == 750) {
    if (turing_pf::try_launch_pf_kcheck_t64(type, a, grid, s, cc)) return true;
  }
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (cc == 120 || cc == 121 || cc == 1200 || cc == 1210) {
    if (blackwell_pf::try_launch_pf_kcheck_t64(type, a, grid, s, cc)) return true;
  }
#endif
#if defined(CX_ARCH_PACK_AMPERE)
  if (cc >= 800 || (cc >= 80 && cc < 200)) {
    return ampere_pf::try_launch_pf_kcheck_t64(type, a, grid, s, cc);
  }
#endif
  (void)type; (void)a; (void)grid; (void)s; (void)cc;
  return false;
}

}  // namespace vx::arch
