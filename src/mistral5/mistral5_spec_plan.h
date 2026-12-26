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
  if (B < 1 || B > max_ver_chains || B > 16) return plan;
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
  if (B < 1 || B > 16) return 0;
  const int d0 = item_depths[0];
  if (d0 < 1) return 0;
  for (int b = 1; b < B; ++b) {
    if (item_depths[static_cast<size_t>(b)] != d0) return 0;
  }
  if (B * (d0 + 1) > max_ll8_rows) return 0;
  return d0;
}

// Pure decision policy for DFlash2 / D2TAP02 prefix snapshot & restore lifecycle on Mistral 5.
enum class M5D2RestoreAction {
  None,          // No live DFlash2 KV action (e.g. no session, or tap-dump-only session restoring pos > 0)
  ResetSlot,     // Restoring pos == 0 onto a live/tap session: reset DFlash2 slot state cleanly
  RestoreKv,     // Live DFlash2 session at pos > 0 with valid D2 snapshot: attempt restore_req()
  InvalidateKv,  // Live DFlash2 session at pos > 0 without valid snapshot: invalidate & fall back to Native MTP
};

inline bool m5_d2_should_snapshot(bool d2_active, bool has_sess, int slot_pos, bool d2_invalid) {
  return d2_active && has_sess && slot_pos > 0 && !d2_invalid;
}

inline M5D2RestoreAction plan_m5_d2_restore_action(bool d2_active, bool has_sess, int restore_pos, bool snap_valid) {
  if (!has_sess) return M5D2RestoreAction::None;
  if (restore_pos <= 0) return M5D2RestoreAction::ResetSlot;
  if (!d2_active) return M5D2RestoreAction::None;  // Tap-dump-only sessions have no live drafter KV to restore/invalidate.
  return snap_valid ? M5D2RestoreAction::RestoreKv : M5D2RestoreAction::InvalidateKv;
}

inline bool m5_d2_should_commit(bool has_sess, bool has_tap_buf, bool d2_active, bool d2_tap_dump, bool d2_invalid) {
  return has_sess && has_tap_buf && ((d2_active && !d2_invalid) || d2_tap_dump);
}

inline bool m5_backend_snapshots_allowed(bool has_dflash2_tap_dump) {
  // Disable scheduler prefix-cache snapshot reuse when D2TAP02 recording is active so every trajectory
  // prefills contiguously from pos == 0..T-1 without missing prefix taps.
  return !has_dflash2_tap_dump;
}

// Returns true iff a greedy speculative item has no probability or depth-rule gating that conflicts
// with 1-Graph GPU-fused MtpChain + Verify (Fast Path A).
inline bool m5_fused_policy_eligible(bool fast_greedy, bool has_forced_jump, bool d2_done,
                                     float q_conf, bool has_depth_rule,
                                     double expand_min_path_q, double d2_qconf,
                                     double d3_qconf, double d3_path_q) {
  return fast_greedy && !has_forced_jump && !d2_done &&
         !(q_conf > 0.0f) && !has_depth_rule &&
         !(expand_min_path_q > 0.0) && !(d2_qconf >= 0.0) &&
         !(d3_qconf >= 0.0) && !(d3_path_q >= 0.0);
}

}  // namespace vx::mistral5
