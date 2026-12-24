#pragma once
// Wave 2 (Pillar 5B) — SM-adaptive Split-K PagedAttn & multi-row verify grouping policy.
// Pure C++20 header with zero CUDA runtime dependency (compiles cleanly under -DVX_CUDA=OFF).

#include <algorithm>
#include <cstdint>

#include "multi/exec_topology.h"

namespace vx::spec {

struct PagedAttnSplitKPlan {
  int n_splits = 1;            // Split-K partitions per (head, row_group)
  int row_group = 1;           // Speculative verify query rows grouped per CTA: min(R, 4)
  bool use_inplace_reduce = false;  // Last-CTA atomic in-place reduction + sigmoid gate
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
// simultaneously (4x less KV HBM traffic on speculative verify).
inline int compute_paged_attn_row_group(int R) noexcept {
  if (R <= 1) return 1;
  return std::min(R, 4);
}

// Full runtime dispatch plan for SM-adaptive Split-K PagedAttn with optional last-CTA atomic
// in-place reduction (auto-falls back to deterministic 2-pass combine under exact/reproducible/verify).
inline PagedAttnSplitKPlan plan_paged_attn_splitk(const vx::multi::ExecTopologyDesc& topo,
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
  // In-place last-CTA atomic completion preserves exact fixed-order sp=0..n_splits-1 accumulation
  // and eliminates the separate qsa_attn2_combine_kernel launch, while keeping deterministic 2-pass
  // combine strictly intact under --mode exact / --mode reproducible / --verify / batch-invariance.
  const bool mode_ok = (default_mode || lossless_preset) && !require_batch_invariance && !verify;
  out.use_inplace_reduce = (out.n_splits >= 2) && env_fused_on && mode_ok;
  return out;
}

// Host mirror of kv_encode_off / kv_decode_off and the fused Split-K KV-sharing invariant.
// RAM KV offsets are encoded via bitwise NOT (`~off < 0`, including `~0 == -1`), so token
// validity MUST be tracked independently of offset sign in both load checks and KV-sharing tests.
inline int64_t splitk_kv_encode_off(int64_t off, bool is_ram) noexcept {
  return is_ram ? ~off : off;
}

inline int64_t splitk_kv_decode_off(int64_t enc, bool has_ram, bool& is_ram) noexcept {
  is_ram = has_ram && (enc < 0);
  return is_ram ? ~enc : enc;
}

template <int S_MAX, int MT>
inline bool splitk_tile_kv_shared_host(int nr,
                                       int mt,
                                       const int64_t (&koff)[S_MAX][MT],
                                       const uint8_t (&kvalid)[S_MAX][MT],
                                       const uint8_t (*kpg)[MT] = nullptr) noexcept {
  for (int rr = 1; rr < nr; ++rr) {
    for (int u = 0; u < mt; ++u) {
      if (kvalid[rr][u] != kvalid[0][u]) return false;
      if (kvalid[rr][u] != 0u &&
          (koff[rr][u] != koff[0][u] || (kpg != nullptr && kpg[rr][u] != kpg[0][u]))) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace vx::spec
