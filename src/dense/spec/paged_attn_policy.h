#pragma once
// Wave 3B (Pillar 5B) — SM-Adaptive Split-K PagedAttn & Multi-Row Verify Grouping Policy.
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under *_CUDA=OFF).
// Adapts smoothly across variable SM counts: 48 (GB10), 68 (3080), 80 (V100), 108 (A100), 128+ (5090/B200).

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>

#include "multi/exec_topology.h"

namespace axd::spec {

struct PagedAttnSplitKPlan {
  int n_splits = 1;            // Split-K partitions per (head, row_group)
  int row_group = 1;           // Speculative verify query rows grouped per CTA: min(R, 4)
  bool use_inplace_reduce = false;  // Last-CTA atomic in-place reduction (off under exact/repro/verify)
};

// Compute SM-adaptive Split-K partition count:
//   n_splits = clamp((sm_count * 2) / max(1, R * kv_heads), 2, min(64, ceil(n_tok / 64)))
// Returns 1 when n_tok < 128 (single-CTA decode is already optimal).
inline int compute_paged_attn_splits(int sm_count, int R, int kv_heads, int n_tok) noexcept {
  if (n_tok < 128) return 1;
  const int sms = (sm_count > 0) ? sm_count : 80;
  const int rows = std::max(1, R);
  const int kvh = std::max(1, kv_heads);
  const int denom = std::max(1, rows * kvh);
  const int max_by_tok = std::max(2, std::min(64, (n_tok + 63) / 64));
  const int raw = (sms * 2) / denom;
  return std::clamp(raw, 2, max_by_tok);
}

// Compute multi-row verify grouping S = min(R, 4) so each loaded KV page serves up to 4 query rows
// simultaneously (up to 4x less KV HBM reads on speculative verify).
inline int compute_paged_attn_row_group(int R) noexcept {
  if (R <= 1) return 1;
  return std::min(R, 4);
}

inline PagedAttnSplitKPlan plan_paged_attn_splitk(const axd::multi::ExecTopologyDesc& topo,
                                                  int R,
                                                  int kv_heads,
                                                  int n_tok,
                                                  int max_chunks,
                                                  bool default_mode,
                                                  bool lossless_preset,
                                                  bool require_batch_invariance,
                                                  bool verify,
                                                  bool env_fused_on) noexcept {
  PagedAttnSplitKPlan out{};
  out.row_group = compute_paged_attn_row_group(R);
  const int raw_splits = compute_paged_attn_splits(topo.sm_count, R, kv_heads, n_tok);
  const int cap = std::max(1, max_chunks);
  out.n_splits = std::min(raw_splits, cap);
  const bool mode_ok = (default_mode || lossless_preset) && !require_batch_invariance && !verify;
  out.use_inplace_reduce = (out.n_splits >= 2) && env_fused_on && mode_ok;
  return out;
}

// Validates that direct SWA ring decode/verify (`M >= 1`, both linear and tree modes, when
// `d_cur_kv_slots == nullptr && d_block_table == nullptr`) has enough ring slack so writing the
// `M` current tokens at `(prefix_len + j) % kv_ring_cap` NEVER overwrites live history tokens
// within `[max(0, prefix_len - (sliding_window - 1)), prefix_len - 1]`.
inline bool paged_attn_swa_tree_ring_safe(bool is_tree,
                                          bool has_cur_kv_slots,
                                          bool has_block_table,
                                          bool is_sliding,
                                          int sliding_window,
                                          int kv_ring_cap,
                                          int M,
                                          int prefix_len) noexcept {
  (void)is_tree;
  if (has_cur_kv_slots || has_block_table || !is_sliding || kv_ring_cap <= 0 || M <= 0) {
    return true;
  }
  const int clamped_prefix = std::max(0, prefix_len);
  const int live_hist =
      (sliding_window > 0) ? std::min(clamped_prefix, std::max(0, sliding_window - 1)) : clamped_prefix;
  const int64_t required = static_cast<int64_t>(live_hist) + static_cast<int64_t>(M);
  return static_cast<int64_t>(kv_ring_cap) >= required;
}

// Parses Split-K Flash-Decoding split factor (`CX_DECODE_SPLIT` / `VXD_DECODE_SPLIT`, Volta PR #8).
// Returns 0 (disabled) when null, empty, non-positive, or malformed; otherwise clamps strictly into [1, 64].
inline int parse_decode_split_env_str(const char* raw) noexcept {
  if (!raw || raw[0] == '\0') return 0;
  errno = 0;
  char* endp = nullptr;
  const long v = std::strtol(raw, &endp, 10);
  if (errno == ERANGE || !endp || endp == raw || *endp != '\0' || v <= 0) {
    return 0;
  }
  return static_cast<int>(std::clamp<long>(v, 1, 64));
}

// Resolves Split-K Flash-Decoding split factor from `CX_DECODE_SPLIT` (preferred) or `VXD_DECODE_SPLIT` (legacy alias).
inline int parse_decode_split_env() noexcept {
  if (const char* cx = std::getenv("CX_DECODE_SPLIT"); cx && cx[0] != '\0') {
    return parse_decode_split_env_str(cx);
  }
  if (const char* vxd = std::getenv("VXD_DECODE_SPLIT"); vxd && vxd[0] != '\0') {
    return parse_decode_split_env_str(vxd);
  }
  return 0;
}

}  // namespace axd::spec
