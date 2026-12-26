#pragma once
// Multi-GPU (`W in {2, 4}`) Tensor-Parallel backend declarations and single-source collective
// ring / bulk staging layout helpers (`src/dense/engine/tp2_engine.cu`).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "dense/engine/engine_backend.h"

namespace axd::engine {

enum class TpCommTransport : int {
  NvLinkTorq = 0,     // Direct NVLink full-mesh thread-owned release-acquire TORQ / LL16 RS-AG
  PcieP2pLl8 = 1,     // Direct PCIe P2P tear-free scalar-u64 LL8 / CTA-TORQ
  HostMailboxLl8 = 2, // Mapped pinned host RAM mailbox LL8 / Cross-DMA / Token-Ring D2H
};

// Single-source TP=2/4 collective ring & bulk staging layout helpers.
// Shared identically by CUDA kernel headers (`gpu_tp2_nvlink.cuh`), runtime allocation/recovery
// (`tp2_engine.cu`, `dflash_drafter.cu`), and host regression tests (`dense_hyper_w3_fixture.cpp`).
inline constexpr int kTpCommSlots = 4;
inline constexpr int kTpCommMaxLlRows = 32;
inline constexpr int kTpCommMaxRowCtas = 16;
inline constexpr size_t kTpCommTorqFlagsPerSlot =
    static_cast<size_t>(kTpCommMaxLlRows) * static_cast<size_t>(kTpCommMaxRowCtas) * 128ull;
inline constexpr int kTpCommCtaFlagStride = 16;  // 64 B cacheline per CTA flag
inline constexpr size_t kTpCommCtaFlagsU32PerSlot =
    static_cast<size_t>(kTpCommMaxLlRows) * static_cast<size_t>(kTpCommMaxRowCtas) *
    static_cast<size_t>(kTpCommCtaFlagStride);

inline constexpr size_t tp_comm_flag_slot_stride_u32(TpCommTransport transport) noexcept {
  return (transport == TpCommTransport::NvLinkTorq) ? kTpCommTorqFlagsPerSlot : kTpCommCtaFlagsU32PerSlot;
}

inline constexpr size_t tp_comm_flag_ring_bytes(size_t flag_slot_stride_u32, size_t world_mult = 1) noexcept {
  return static_cast<size_t>(kTpCommSlots) * world_mult * flag_slot_stride_u32 * sizeof(uint32_t);
}

inline constexpr size_t tp_align64(size_t bytes) noexcept {
  return (bytes + 63ull) & ~size_t(63);
}

inline constexpr size_t tp_bulk_row_bytes(int n_embd, bool peer_fp16) noexcept {
  const size_t d = (n_embd > 0) ? static_cast<size_t>(n_embd) : size_t(0);
  return peer_fp16 ? (d * sizeof(uint16_t) + sizeof(float)) : (d * sizeof(float));
}

inline constexpr size_t tp_bulk_flat_bytes(int n_rows, int n_embd, bool peer_fp16) noexcept {
  const size_t rows = (n_rows > 0) ? static_cast<size_t>(n_rows) : size_t(0);
  return rows * tp_bulk_row_bytes(n_embd, peer_fp16);
}

inline constexpr size_t tp4_bulk_quarter_stride_bytes(int n_rows, int n_embd, bool peer_fp16) noexcept {
  const size_t max_ql = (n_rows > 0) ? static_cast<size_t>((n_rows + 3) / 4) : size_t(0);
  return tp_align64(max_ql * tp_bulk_row_bytes(n_embd, peer_fp16));
}

inline constexpr size_t tp_bulk_tx_alloc_bytes(int bulk_tile_rows, int n_embd) noexcept {
  const size_t flat_fp16 = tp_bulk_flat_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/true);
  const size_t rsag4_fp16 = size_t(4) * tp4_bulk_quarter_stride_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/true);
  const size_t rsag1_fp32 = tp4_bulk_quarter_stride_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/false);
  size_t need = size_t(64);
  if (flat_fp16 > need) need = flat_fp16;
  if (rsag4_fp16 > need) need = rsag4_fp16;
  if (rsag1_fp32 > need) need = rsag1_fp32;
  return need + size_t(64);
}

inline constexpr size_t tp_bulk_rx_buf_bytes(int bulk_tile_rows, int n_embd, bool exact_fp32) noexcept {
  const size_t flat_fp32 = tp_bulk_flat_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/false);
  const size_t flat_fp16 = tp_bulk_flat_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/true);
  const size_t q_fp32 = tp4_bulk_quarter_stride_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/false);
  const size_t q_fp16 = tp4_bulk_quarter_stride_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/true);
  size_t need = size_t(64);
  if (exact_fp32) {
    if (flat_fp32 > need) need = flat_fp32;
  } else {
    const size_t half_fp32 = (flat_fp32 + size_t(1)) / size_t(2);
    if (flat_fp16 > need) need = flat_fp16;
    if (half_fp32 > need) need = half_fp32;
  }
  if (q_fp32 > need) need = q_fp32;
  if (q_fp16 > need) need = q_fp16;
  return need;
}

bool prepare_tp_p2p(std::span<const int> devices,
                    plan::TpLinkMode link_mode = plan::TpLinkMode::Auto,
                    TpCommTransport* out_transport = nullptr);

bool prepare_tp2_p2p(int dev0,
                     int dev1,
                     plan::TpLinkMode link_mode = plan::TpLinkMode::Auto);

bool can_use_gguf_tp(const ref::RawDenseWeights& weights,
                     const plan::SplitPlan& split_plan,
                     const EngineConfig& cfg,
                     std::string* why_not = nullptr);

std::unique_ptr<EngineBackend> make_gguf_tp_engine_backend(const ref::RawDenseWeights& weights,
                                                           const plan::SplitPlan& split_plan,
                                                           const EngineConfig& cfg);

}  // namespace axd::engine
