#pragma once
// src/arch/arch_decode_hooks.cuh
// Unified multi-pack decode hook router.
// Supports any combination of CX_ARCH_PACK_VOLTA, CX_ARCH_PACK_TURING, CX_ARCH_PACK_AMPERE, and CX_ARCH_PACK_BLACKWELL
// (as well as portable-only builds) with zero ODR collisions and runtime dispatch by device_cc_code().

#if defined(CX_ARCH_PACK_VOLTA) || defined(CX_ARCH_PACK_TURING) || defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

#include "gpu/arch_policy.cuh"
#include "kern/dense_ops.cuh"
#include "kern/dense_tc2_dispatch.cuh"
#include "multi/collective_policy.h"

namespace vx::kern::dense::p15 {

inline int current_device_cc() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
  return vx::gpu::device_arch_traits(dev).cc;
}

// Shared Q8_0 -> 16B-aligned Split-Q8_0 (Q8S) layout constants and host packers.
inline constexpr int kQ8sDownRowBytes = 40 * 272;
inline constexpr int kQ8sUpRowBytes = 352;
inline constexpr int q8s_down_row_bytes(int K) { return (K / 256) * 272; }
inline constexpr int q8s_up_row_bytes(int K) {
  return (K == 256) ? 272 : (((K + (K / 32) * 2) + 15) & ~15);
}

inline void pack_q8_to_q8s_down(const uint8_t* q8, uint8_t* q8s, int M, int K) {
  const int nsb = K / 256;
  const size_t rb = static_cast<size_t>(nsb) * 272;
  for (int r = 0; r < M; ++r) {
    const uint8_t* srow = q8 + static_cast<size_t>(r) * rb;
    uint8_t* drow = q8s + static_cast<size_t>(r) * rb;
    for (int sb = 0; sb < nsb; ++sb) {
      const uint8_t* sp = srow + static_cast<size_t>(sb) * 272;
      uint8_t* dp = drow + static_cast<size_t>(sb) * 272;
      for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = sp + b * 34;
        std::memcpy(dp + 256 + b * 2, blk, 2);
        std::memcpy(dp + b * 32, blk + 2, 32);
      }
    }
  }
}

inline void pack_q8_to_q8s_up(const uint8_t* q8, uint8_t* q8s, int M, int K) {
  const int nb = K / 32;
  const size_t srb = static_cast<size_t>(nb) * 34;
  const size_t drb = static_cast<size_t>(q8s_up_row_bytes(K));
  for (int r = 0; r < M; ++r) {
    const uint8_t* sp = q8 + static_cast<size_t>(r) * srb;
    uint8_t* dp = q8s + static_cast<size_t>(r) * drb;
    for (int b = 0; b < nb; ++b) {
      const uint8_t* blk = sp + b * 34;
      std::memcpy(dp + static_cast<size_t>(K) + b * 2, blk, 2);
      std::memcpy(dp + b * 32, blk + 2, 32);
    }
    if (drb > srb) std::memset(dp + srb, 0, drb - srb);
  }
}

// Shared SS4 partial-sum buffers (written by multi-GPU fused allreduce_inject_ss4 kernels and
// consumed by both Volta sm_70 and Ampere+ sm_80+ Q8S HC kernels).
inline constexpr int kQ8sSlots = kTc2Slots;
inline constexpr int kQ8sSs4MaxRows = vx::multi::kSs4MaxRows;
inline constexpr size_t kQ8sSs4SlotElems = static_cast<size_t>(kQ8sSs4MaxRows) * 4 * 10;
__device__ float g_q8s_ss4[kQ8sSlots][kQ8sSs4SlotElems];
static __device__ float g_q8s_ss4_ffn[kQ8sSlots][kQ8sSs4SlotElems];
static_assert(sizeof(g_q8s_ss4[0]) == kQ8sSs4SlotElems * sizeof(float));
static_assert(sizeof(g_q8s_ss4_ffn[0]) == kQ8sSs4SlotElems * sizeof(float));

inline float* hc_q8s_ffn_ss4_ptr(int slot) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot >= kQ8sSlots) return nullptr;
  static std::atomic<uintptr_t> s_base[64] = {};
  uintptr_t base = s_base[dev].load(std::memory_order_relaxed);
  if (!base) {
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_q8s_ss4_ffn) != cudaSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    base = reinterpret_cast<uintptr_t>(p);
    s_base[dev].store(base, std::memory_order_relaxed);
  }
  return reinterpret_cast<float*>(base) + static_cast<size_t>(slot) * kQ8sSs4SlotElems;
}

inline float* hc_q8s_ss4_ptr(int slot) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot >= kQ8sSlots) return nullptr;
  static std::atomic<uintptr_t> s_base[64] = {};
  uintptr_t base = s_base[dev].load(std::memory_order_relaxed);
  if (!base) {
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_q8s_ss4) != cudaSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    base = reinterpret_cast<uintptr_t>(p);
    s_base[dev].store(base, std::memory_order_relaxed);
  }
  return reinterpret_cast<float*>(base) + static_cast<size_t>(slot) * kQ8sSs4SlotElems;
}

}  // namespace vx::kern::dense::p15

namespace vx::kern::dense::hc_tc {

inline constexpr int kSlots = kTc2Slots;
#if defined(CX_ARCH_PACK_VOLTA)
__device__ __half g_hc_xnh[kSlots][8 * 10240];
__device__ float g_hc_xnscl[kSlots][8 * 4];
#else
__device__ __half g_hc_xnh[1][1];
__device__ float g_hc_xnscl[1][1];
#endif

}  // namespace vx::kern::dense::hc_tc

#if defined(CX_ARCH_PACK_VOLTA)
#include "volta/arch_decode_hooks.cuh"
#endif

#if defined(CX_ARCH_PACK_TURING)
#include "turing/arch_decode_hooks.cuh"
#endif

#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
#include "ampere/arch_decode_hooks.cuh"
#endif

#if defined(CX_ARCH_PACK_HOPPER) && defined(CX_ARCH_PACK_AMPERE)
#include "hopper/hopper_hc_q8s_sm90.cuh"
#endif

namespace vx::kern::dense::p15 {

inline bool hc_q8s_on() {
  const int cc = current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) return volta::hc_q8s_on();
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) return turing::hc_q8s_on();
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) return ampere::hc_q8s_on();
#endif
  (void)cc;
  return false;
}

inline bool ss4_on() {
  const int cc = current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) return volta::ss4_on();
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) return turing::ss4_on();
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) return ampere::ss4_on();
#endif
  (void)cc;
  return false;
}

inline bool l1x_on() {
#if defined(CX_ARCH_PACK_VOLTA)
  return current_device_cc() == 70 ? volta::l1x_on() : false;
#else
  return false;
#endif
}

inline bool rtf16_on() {
#if defined(CX_ARCH_PACK_VOLTA)
  return current_device_cc() == 70 ? volta::rtf16_on() : false;
#else
  return false;
#endif
}

inline bool fused_rp_on() {
  const int cc = current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) return volta::fused_rp_on();
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) return turing::fused_rp_on();
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) return ampere::fused_rp_on();
#endif
  (void)cc;
  return false;
}

inline bool hc_q8s_r1_dp4a_on() {
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  return current_device_cc() >= 80 ? ampere::hc_q8s_r1_dp4a_on() : false;
#else
  return false;
#endif
}

inline bool hc_q8s_supported(int dn_nc, int dn_nr, int up_nc, int up_nr, int H, int HC,
                             bool has_inject = false, int inj_type = T_F16, int inj_nc = 10240, int inj_nr = 4) {
  const int cc = current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) return volta::hc_q8s_supported(dn_nc, dn_nr, up_nc, up_nr, H, HC, has_inject, inj_type, inj_nc, inj_nr);
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) return turing::hc_q8s_supported(dn_nc, dn_nr, up_nc, up_nr, H, HC, has_inject, inj_type, inj_nc, inj_nr);
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) return ampere::hc_q8s_supported(dn_nc, dn_nr, up_nc, up_nr, H, HC, has_inject, inj_type, inj_nc, inj_nr);
#endif
  (void)cc; (void)dn_nc; (void)dn_nr; (void)up_nc; (void)up_nr; (void)H; (void)HC;
  (void)has_inject; (void)inj_type; (void)inj_nc; (void)inj_nr;
  return false;
}

inline void launch_hc_q8s(
    const exec::WindowHeader* hdr, int R,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper, int ldx,
    float* hyp4s, float* t320, int ldt, float* inj, float* mixed,
    bool pre_ss, cudaStream_t st, int H = 2560,
    bool use_ffn_ss4 = false, bool clear_ffn_ss4 = false, bool allow_r1_fuse = false) {
  const int cc = current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) {
    (void)allow_r1_fuse;
    volta::launch_hc_q8s(hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
                         norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st, H,
                         /*allow_r1=*/true, use_ffn_ss4, clear_ffn_ss4, /*allow_hi_only=*/false);
    return;
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) {
    turing::launch_hc_q8s(hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
                          norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st, H,
                          use_ffn_ss4, clear_ffn_ss4, allow_r1_fuse);
    return;
  }
#endif
#if defined(CX_ARCH_PACK_HOPPER) && defined(CX_ARCH_PACK_AMPERE)
  if (cc == 90 && hopper::try_launch_hc_q8s_hopper_sm90(
                      hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
                      norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st, H,
                      use_ffn_ss4, clear_ffn_ss4)) {
    return;
  }
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) {
    ampere::launch_hc_q8s(hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
                          norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st, H,
                          use_ffn_ss4, clear_ffn_ss4, allow_r1_fuse);
    return;
  }
#endif
  (void)cc; (void)hdr; (void)R; (void)wdn_q8s; (void)wup_q8s; (void)winj; (void)inj_type;
  (void)inj_rb; (void)has_inject; (void)norm; (void)eps; (void)hyper; (void)ldx;
  (void)hyp4s; (void)t320; (void)ldt; (void)inj; (void)mixed; (void)pre_ss; (void)st;
  (void)H; (void)use_ffn_ss4; (void)clear_ffn_ss4; (void)allow_r1_fuse;
}

inline void launch_moe_combine_ss4(
    const exec::WindowHeader* hdr, int R, int H,
    const float* dbuf, const float* wts, const float* sg, const float* shared,
    const float* inj, int n_used, float* hyper, const float* next_nw,
    float* next_hyp4s, cudaStream_t st) {
  const int cc = current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) {
    volta::launch_moe_combine_ss4(hdr, R, H, dbuf, wts, sg, shared, inj, n_used, hyper, next_nw, next_hyp4s, st);
    return;
  }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) {
    turing::launch_moe_combine_ss4(hdr, R, H, dbuf, wts, sg, shared, inj, n_used, hyper, next_nw, next_hyp4s, st);
    return;
  }
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) {
    ampere::launch_moe_combine_ss4(hdr, R, H, dbuf, wts, sg, shared, inj, n_used, hyper, next_nw, next_hyp4s, st);
    return;
  }
#endif
  (void)cc; (void)hdr; (void)R; (void)H; (void)dbuf; (void)wts; (void)sg; (void)shared;
  (void)inj; (void)n_used; (void)hyper; (void)next_nw; (void)next_hyp4s; (void)st;
}

#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
inline void launch_hc_up_mix_q4k(
    const exec::WindowHeader* hdr, int R, const uint8_t* wup,
    const float* tin, int ldt, const float* normed, int H, float* mixed, cudaStream_t st) {
  ampere::launch_hc_up_mix_q4k(hdr, R, wup, tin, ldt, normed, H, mixed, st);
}
#endif

// Rows from which l1x_try_launch() serves T_Q8S matrices on this device (above every window where it never does).
inline int l1x_q8s_min_rows() {
#if defined(CX_ARCH_PACK_VOLTA)
  if (current_device_cc() == 70) return volta::l1x_q8s_min_r();
#endif
  return 1 << 30;
}

inline bool l1x_try_launch(int type, const GemvArgs& a, int R, cudaStream_t st) {
#if defined(CX_ARCH_PACK_VOLTA)
  return current_device_cc() == 70 ? volta::l1x_try_launch(type, a, R, st) : false;
#else
  (void)type; (void)a; (void)R; (void)st;
  return false;
#endif
}

inline bool try_launch_router_f16_hilo(int t, const GemvArgs& a, int R, cudaStream_t st) {
#if defined(CX_ARCH_PACK_VOLTA)
  return current_device_cc() == 70 ? volta::try_launch_router_f16_hilo(t, a, R, st) : false;
#else
  (void)t; (void)a; (void)R; (void)st;
  return false;
#endif
}

inline void init_device() {
  const int cc = current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) { volta::init_device(); return; }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) { turing::init_device(); return; }
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) { ampere::init_device(); return; }
#endif
  (void)cc;
}

}  // namespace vx::kern::dense::p15

namespace vx::kern::dense::hc_tc {

inline bool hc_tc_on() {
#if defined(CX_ARCH_PACK_VOLTA)
  return p15::current_device_cc() == 70 ? volta::hc_tc_on() : false;
#else
  return false;
#endif
}

inline bool hc_tc_fp16_on() {
#if defined(CX_ARCH_PACK_VOLTA)
  return p15::current_device_cc() == 70 ? volta::hc_tc_fp16_on() : false;
#else
  return false;
#endif
}

inline int hc_tc_min_r() {
#if defined(CX_ARCH_PACK_VOLTA)
  return p15::current_device_cc() == 70 ? volta::hc_tc_min_r() : 999;
#else
  return 999;
#endif
}

inline bool router_f16_tc_on() {
#if defined(CX_ARCH_PACK_VOLTA)
  return p15::current_device_cc() == 70 ? volta::router_f16_tc_on() : false;
#else
  return false;
#endif
}

inline int router_f16_min_r() {
#if defined(CX_ARCH_PACK_VOLTA)
  return p15::current_device_cc() == 70 ? volta::router_f16_min_r() : 999;
#else
  return 999;
#endif
}

inline bool q8_tc_on() {
#if defined(CX_ARCH_PACK_VOLTA)
  return p15::current_device_cc() == 70 ? volta::q8_tc_on() : false;
#else
  return false;
#endif
}

inline int router_bf16_tc_mode() {
  const int cc = p15::current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) return volta::router_bf16_tc_mode();
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) return turing::router_bf16_tc_mode();
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) return ampere::router_bf16_tc_mode();
#endif
  (void)cc;
  return 0;
}

inline bool hc_tc_supported(int down_type, int up_type, int inj_type, bool has_inject,
                            int ncols_down, int nrows_down, int H, int HC, int R) {
#if defined(CX_ARCH_PACK_VOLTA)
  return p15::current_device_cc() == 70
             ? volta::hc_tc_supported(down_type, up_type, inj_type, has_inject, ncols_down, nrows_down, H, HC, R)
             : false;
#else
  (void)down_type; (void)up_type; (void)inj_type; (void)has_inject;
  (void)ncols_down; (void)nrows_down; (void)H; (void)HC; (void)R;
  return false;
#endif
}

inline bool try_launch_router_bf16_tc(int type, const GemvArgs& a, int rc, cudaStream_t st) {
  const int cc = p15::current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) return volta::try_launch_router_bf16_tc(type, a, rc, st);
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) return turing::try_launch_router_bf16_tc(type, a, rc, st);
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) return ampere::try_launch_router_bf16_tc(type, a, rc, st);
#endif
  (void)cc; (void)type; (void)a; (void)rc; (void)st;
  return false;
}

inline bool try_launch_f16_or_q8_tc(int type, const GemvArgs& a, int rc, cudaStream_t st) {
  const int cc = p15::current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) return volta::try_launch_f16_or_q8_tc(type, a, rc, st);
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) return turing::try_launch_f16_or_q8_tc(type, a, rc, st);
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) return ampere::try_launch_f16_or_q8_tc(type, a, rc, st);
#endif
  (void)cc; (void)type; (void)a; (void)rc; (void)st;
  return false;
}

inline void launch_hc_tc(
    const GemvArgs& a_down, const uint8_t* wup, int64_t up_row_bytes,
    const float* nw, float eps, int H, float* rr_out, float* xn, int ldn,
    const float* tin, int ldt, float* mixed, int rc, cudaStream_t st,
    bool pre_normed = false) {
#if defined(CX_ARCH_PACK_VOLTA)
  if (p15::current_device_cc() == 70) {
    volta::launch_hc_tc(a_down, wup, up_row_bytes, nw, eps, H, rr_out, xn, ldn, tin, ldt, mixed, rc, st, pre_normed);
    return;
  }
#endif
  (void)a_down; (void)wup; (void)up_row_bytes; (void)nw; (void)eps; (void)H;
  (void)rr_out; (void)xn; (void)ldn; (void)tin; (void)ldt; (void)mixed;
  (void)rc; (void)st; (void)pre_normed;
}

inline void init_device() {
  const int cc = p15::current_device_cc();
#if defined(CX_ARCH_PACK_VOLTA)
  if (cc == 70) { volta::init_device(); return; }
#endif
#if defined(CX_ARCH_PACK_TURING)
  if (cc == 75) { turing::init_device(); return; }
#endif
#if defined(CX_ARCH_PACK_AMPERE) || defined(CX_ARCH_HAS_SM80_PLUS)
  if (cc >= 80) { ampere::init_device(); return; }
#endif
  (void)cc;
}

}  // namespace vx::kern::dense::hc_tc

#else
#include "portable/arch_decode_hooks.cuh"
#endif

#if defined(CX_ARCH_PACK_BLACKWELL)
#define CX_ARCH_DECODE_HOOKS_UNIFIED 1
#include "blackwell/arch_decode_hooks.cuh"
#endif
