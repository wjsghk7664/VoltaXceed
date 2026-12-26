#pragma once
// src/multi/peer_link_policy.h
// Unified cross-architecture and IOMMU-safe multi-GPU interconnect policy shared across all
// 5 CUDAXceed engines (qwen4exp, mistral5, gemma4, ds41, and Universal Dense/VLM).

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "arch/rank_route.h"

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace vx::multi {

enum class PeerLinkKind {
  SameDevice = 0,          // Virtual multi-rank on the same physical GPU
  NvLinkP2P = 1,           // Same-arch NVLink / native-atomic P2P clique (>= 40 GB/s)
  PcieP2POptIn = 2,        // Explicit opt-in same-arch PCIe BAR1 P2P
  MappedHostZeroSync = 3,  // Default safe cross-arch / PCIe IOMMU zero-sync mapped host ring
  PinnedAsyncCopy = 4,     // Fallback staged host-pinned async DMA when mapped host memory is unavailable
};

inline const char* peer_link_kind_name(PeerLinkKind k) {
  switch (k) {
    case PeerLinkKind::SameDevice: return "SameDevice";
    case PeerLinkKind::NvLinkP2P: return "NvLinkP2P";
    case PeerLinkKind::PcieP2POptIn: return "PcieP2P(opt-in)";
    case PeerLinkKind::MappedHostZeroSync: return "MappedHostZeroSync";
    case PeerLinkKind::PinnedAsyncCopy: return "PinnedAsyncCopy";
  }
  return "MappedHostZeroSync";
}

struct PairLinkInput {
  int dev_a = 0;
  int dev_b = 0;
  int cc_a = 80;
  int cc_b = 80;
  bool can_p2p_ab = false;
  bool can_p2p_ba = false;
  bool native_atomic_ab = false;
  bool native_atomic_ba = false;
  double bi_p2p_gbs = 0.0;  // 0.0 = unmeasured (trust native_atomic)
  bool can_map_host_a = true;
  bool can_map_host_b = true;
  bool p2p_force_on = false;
  bool p2p_force_off = false;
  bool deterministic_fp32 = false;
};

struct PairLinkDecision {
  PeerLinkKind kind = PeerLinkKind::MappedHostZeroSync;
  bool allow_bar1_p2p = false;
  bool is_nvlink = false;
  bool cross_arch = false;
  bool bf16_wire_allowed = false;
  arch::WireDtype wire_dtype = arch::WireDtype::Fp16;
  const char* reason = "";
};

inline PairLinkDecision evaluate_pair_link(const PairLinkInput& in) {
  PairLinkDecision d{};
  d.cross_arch = (in.cc_a != in.cc_b);
  d.bf16_wire_allowed = (in.cc_a >= 80 && in.cc_b >= 80);
  d.wire_dtype = in.deterministic_fp32 ? arch::WireDtype::Fp32 : arch::WireDtype::Fp16;

  if (in.dev_a == in.dev_b) {
    d.kind = PeerLinkKind::SameDevice;
    d.allow_bar1_p2p = false;
    d.is_nvlink = false;
    d.reason = "same physical device (local virtual multi-rank)";
    return d;
  }

  const bool sym_p2p = in.can_p2p_ab && in.can_p2p_ba;
  const bool sym_atomic = in.native_atomic_ab && in.native_atomic_ba;
  const bool bw_nvlink = (in.bi_p2p_gbs <= 0.0 || in.bi_p2p_gbs >= 40.0);

  if (!in.p2p_force_off && !d.cross_arch && sym_p2p && sym_atomic && bw_nvlink) {
    d.kind = PeerLinkKind::NvLinkP2P;
    d.allow_bar1_p2p = true;
    d.is_nvlink = true;
    d.reason = "same-arch native-atomic NVLink P2P";
    return d;
  }

  if (in.p2p_force_on && !in.p2p_force_off && !d.cross_arch && sym_p2p) {
    d.kind = PeerLinkKind::PcieP2POptIn;
    d.allow_bar1_p2p = true;
    d.is_nvlink = false;
    d.reason = "explicit same-arch PCIe BAR1 P2P opt-in";
    return d;
  }

  if (in.can_map_host_a && in.can_map_host_b) {
    d.kind = PeerLinkKind::MappedHostZeroSync;
    d.allow_bar1_p2p = false;
    d.is_nvlink = false;
    if (d.cross_arch) {
      d.reason = "cross-arch safe zero-sync mapped host ring";
    } else if (in.p2p_force_off) {
      d.reason = "P2P disabled by policy (mapped host ring)";
    } else {
      d.reason = "IOMMU-safe PCIe mapped host ring";
    }
    return d;
  }

  d.kind = PeerLinkKind::PinnedAsyncCopy;
  d.allow_bar1_p2p = false;
  d.is_nvlink = false;
  d.reason = "host-pinned async staged copy fallback";
  return d;
}

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)

// Evaluates live CUDA P2P safety for a pair of physical devices without enabling unsafe PCIe BAR1 writes.
inline PairLinkDecision probe_live_pair_link(int dev_a,
                                             int dev_b,
                                             bool p2p_force_on = false,
                                             bool p2p_force_off = false,
                                             bool deterministic_fp32 = false) {
  PairLinkInput in{};
  in.dev_a = dev_a;
  in.dev_b = dev_b;
  in.p2p_force_on = p2p_force_on;
  in.p2p_force_off = p2p_force_off;
  in.deterministic_fp32 = deterministic_fp32;

  auto get_cc = [](int dev) -> int {
    int maj = 7, minr = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
    if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || minr < 0) minr = 0;
    return maj * 10 + minr;
  };
  auto get_map = [](int dev) -> bool {
    int v = 0;
    return cudaDeviceGetAttribute(&v, cudaDevAttrCanMapHostMemory, dev) == cudaSuccess && v != 0;
  };
  in.cc_a = get_cc(dev_a);
  in.cc_b = get_cc(dev_b);
  in.can_map_host_a = get_map(dev_a);
  in.can_map_host_b = get_map(dev_b);

  if (dev_a != dev_b) {
    int c_ab = 0, c_ba = 0, na_ab = 0, na_ba = 0;
    in.can_p2p_ab = (cudaDeviceCanAccessPeer(&c_ab, dev_a, dev_b) == cudaSuccess && c_ab != 0);
    in.can_p2p_ba = (cudaDeviceCanAccessPeer(&c_ba, dev_b, dev_a) == cudaSuccess && c_ba != 0);
    if (in.can_p2p_ab && in.can_p2p_ba) {
      in.native_atomic_ab =
          (cudaDeviceGetP2PAttribute(&na_ab, cudaDevP2PAttrNativeAtomicSupported, dev_a, dev_b) == cudaSuccess &&
           na_ab > 0);
      in.native_atomic_ba =
          (cudaDeviceGetP2PAttribute(&na_ba, cudaDevP2PAttrNativeAtomicSupported, dev_b, dev_a) == cudaSuccess &&
           na_ba > 0);
    }
    (void)cudaGetLastError();
  }
  return evaluate_pair_link(in);
}

#endif  // __CUDACC__ || VX_HAVE_CUDA || AXD_HAVE_CUDA

}  // namespace vx::multi
