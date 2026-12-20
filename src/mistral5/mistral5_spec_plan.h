#pragma once
// Host-only, zero-CUDA speculative batch eligibility & layout planner for Mistral 5.
// Shared between mistral5_engine_spec.cu, mistral5_backend.cpp, and host unit tests
// (tests/serve_protocol_fixture.cpp).
#include <algorithm>
#include <cstdint>
#include <vector>

namespace vx::mistral5 {

struct M5FusedVerifyPlan {
  bool eligible = false;
  int batch_size = 0;       // B = number of chains (1..max_ver_chains)
  int depth = 0;            // uniform draft depth d >= 1
  int chain_len = 0;        // d + 1
  int total_rows = 0;       // B * (d + 1)
  int total_drafts = 0;     // B * d
  bool need_sparse = false; // true iff any slot's verify window exceeds idx_topk
};

// Plans a 1-Graph GPU-Fused MtpChain + Verify batch across `req_slots.size()` concurrent slots.
// Rejects duplicate slots, invalid/inactive slots, overflow of kLl8MaxRows / max_verify_chain /
// max_ver_chains / min_cells_cap / max_context, pp_hybrid with B > 1, and boundary straddling
// where MTP draft steps are dense (max_mp0 < idx_topk) while verify steps cross into sparse.
inline M5FusedVerifyPlan plan_m5_fused_verify_batch(
    const std::vector<int>& req_slots,
    const std::vector<int>& slot_positions,
    const std::vector<uint8_t>& slot_active,
    int depth,
    int verify_top_k,
    int max_ll8_rows,
    int max_verify_chain,
    int max_ver_chains,
    int min_cells_cap,
    int k_top,
    int max_gpu_topk,
    int max_context,
    int idx_topk,
    bool pp_hybrid) {
  M5FusedVerifyPlan plan;
  const int B = static_cast<int>(req_slots.size());
  if (B < 1 || B > max_ver_chains || B > 8) return plan;
  if (pp_hybrid && B > 1) return plan;
  if (depth < 1) return plan;
  const int chain_len = depth + 1;
  if (chain_len > max_verify_chain) return plan;
  const int total_rows = B * chain_len;
  if (total_rows > max_ll8_rows) return plan;
  if (k_top <= 0 || total_rows * k_top > min_cells_cap) return plan;
  if (verify_top_k < 0 || verify_top_k > max_gpu_topk) return plan;

  const int max_requests = static_cast<int>(slot_positions.size());
  if (static_cast<int>(slot_active.size()) != max_requests) return plan;

  int max_end_pos = 0;
  int max_mp0 = 0;
  for (int b = 0; b < B; ++b) {
    const int sl = req_slots[static_cast<size_t>(b)];
    if (sl < 0 || sl >= max_requests || !slot_active[static_cast<size_t>(sl)]) return plan;
    for (int prev = 0; prev < b; ++prev) {
      if (req_slots[static_cast<size_t>(prev)] == sl) return plan;  // Reject duplicate slot in wave.
    }
    const int old_pos = slot_positions[static_cast<size_t>(sl)];
    const int mp0 = old_pos - 1;
    if (mp0 < 0 || old_pos + chain_len > max_context) return plan;
    max_mp0 = std::max(max_mp0, mp0);
    max_end_pos = std::max(max_end_pos, old_pos + chain_len);
  }

  const bool need_sparse = (max_end_pos > idx_topk);
  // If the longest slot's verify window crosses idx_topk while its MTP step-0 is still strictly below idx_topk,
  // fall back cleanly to the host loop for that single boundary round.
  if (need_sparse && max_mp0 < idx_topk) return plan;

  plan.eligible = true;
  plan.batch_size = B;
  plan.depth = depth;
  plan.chain_len = chain_len;
  plan.total_rows = total_rows;
  plan.total_drafts = B * depth;
  plan.need_sparse = need_sparse;
  return plan;
}

// Resolves a uniform positive draft depth for a speculative wave when all items qualify for
// multi-slot 1-Graph fused MtpChain + Verify (returns 0 if depths are non-uniform or rows exceed max_ll8_rows).
inline int resolve_m5_fused_wave_depth(const std::vector<int>& item_depths, int max_ll8_rows) {
  const int B = static_cast<int>(item_depths.size());
  if (B < 1 || B > 8) return 0;
  const int d0 = item_depths[0];
  if (d0 < 1) return 0;
  for (int b = 1; b < B; ++b) {
    if (item_depths[static_cast<size_t>(b)] != d0) return 0;
  }
  if (B * (d0 + 1) > max_ll8_rows) return 0;
  return d0;
}

}  // namespace vx::mistral5
