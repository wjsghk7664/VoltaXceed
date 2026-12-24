#pragma once
// Wave 3B (Pillars 1A & 1B) — Adaptive DFlash2 K Controller & Exact 2,048-Token Sliding Ring KV Policy.
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under *_CUDA=OFF).
//
// Shared across speculative.cpp, batch_scheduler.cpp, dflash_drafter.cu, and host unit tests:
//   - Pillar 1A: Per-slot AdaptiveDraftKController choosing B in {4/(5), 8, 16} (K in {3/(4), 7, 15})
//     with rolling EMA ema_tau (alpha=0.25, init=7.0), +/-0.6 deadband 2-round hysteresis,
//     prose & offload/PCIe penalty, right-censoring compensation, and eager graph buckets {4, 5, 8, 16}.
//   - Pillar 1B: Exact power-of-2 sliding-window KV ring capacity (`2048`, mask `& 2047`,
//     `eff_sliding_window = 2032` for `spec_margin=16` / `2016` for `chain2` `spec_margin=32`),
//     halving draft KV VRAM and enabling single-cycle bitmask wrap!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace axd::spec::dflash2 {

inline constexpr int kMaxBatchReqs = 64;
inline constexpr int kKvRingSpecMargin = 16;
inline constexpr std::array<int, 4> kEagerDraftGraphBuckets = {4, 5, 8, 16};

// Unified worst-case uncommitted speculative proposal width for SWA ring safety margin.
// Ensures `propose_block`, `propose_batch`, chained continuation (`chain2`), and prefix coverage
// all reserve the exact same upper bound so a long proposal followed by a short proposal never
// reads overwritten uncommitted KV history.
inline int kv_max_proposal_margin(int block_size,
                                  bool supports_chain2 = false,
                                  int max_spec_window = 32) noexcept {
  const int base = std::max(kKvRingSpecMargin, block_size);
  const int req = supports_chain2 ? std::max(base, max_spec_window) : base;
  return std::max(1, req);
}

inline bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
    const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
    if (la != lb) return false;
  }
  return true;
}

// Exact power-of-2 sliding-window ring-buffer capacity for DFlash2 KV cache:
// When `sliding_window > 0`, caps physical KV storage to the smallest power-of-2 >= sliding_window
// (exact 2048 for window=2048, replacing 2560/2600/4096 and halving draft KV VRAM).
// Uncommitted speculative safety is enforced via kv_effective_sliding_window()
// (`2032` for `spec_margin=16`, or `2016` when `chain2` `spec_margin=32` on a 2048 ring).
inline int kv_ring_capacity(int max_ctx, int sliding_window = 2048) noexcept {
  const int eff_ctx = std::max(1, max_ctx);
  if (sliding_window <= 0) return eff_ctx;
  int ring = 1;
  while (ring < sliding_window && ring < (1 << 20)) ring <<= 1;
  return (eff_ctx > ring) ? ring : eff_ctx;
}

// Effective attention sliding window inside a wrapping power-of-2 KV ring buffer:
// Reserves `max(kKvRingSpecMargin, spec_margin)` slots (default 16) whenever wrapping is active
// (`kv_ring_cap < max_ctx` or `kv_ring_cap == sliding_window`) so uncommitted speculative writes
// wrapped with `& (kv_ring_cap - 1)` never overwrite readable live KV history.
inline int kv_effective_sliding_window(int sliding_window,
                                       int kv_ring_cap,
                                       int max_ctx,
                                       int spec_margin = kKvRingSpecMargin) noexcept {
  if (sliding_window <= 0) return sliding_window;
  const bool pow2_ring = (kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0);
  const bool ring_active = pow2_ring && (kv_ring_cap <= sliding_window || kv_ring_cap < max_ctx);
  if (!ring_active) return sliding_window;
  const int margin = std::clamp(spec_margin, 1, std::max(1, kv_ring_cap - 1));
  const int max_safe = std::max(1, kv_ring_cap - margin);
  return std::min(sliding_window, max_safe);
}

// Exact ring-coverage predicate shared by DFlashDrafter::can_reuse_kv_prefix() and unit tests.
// `written_end` is EXCLUSIVE: positions `[0, written_end)` have been written into the SWA ring
// (including uncommitted speculative proposals `start + q_len` and prefill writes).
// `first_draft_pos` (when > `prefix_len`) is the scheduler's guaranteed first draft position
// after prefilling the unshared suffix `[prefix_len, first_draft_pos)`.
// Surviving ring positions at first draft are `[max(0, max(written_end, check_pos) - kv_ring_cap), check_pos)`.
// First draft at `check_pos` needs surviving history `[max(0, check_pos - (eff_w - 1)), check_pos)`.
inline bool kv_ring_covers_bounds(int prefix_len,
                                  int written_end,
                                  int eff_window,
                                  int kv_ring_cap,
                                  int kv_ring_mask,
                                  int first_draft_pos = -1) noexcept {
  if (kv_ring_mask <= 0 || kv_ring_cap <= 0) return true;
  const int eff_w = std::max(1, eff_window);
  const int check_pos = (first_draft_pos > prefix_len) ? first_draft_pos : prefix_len;
  const int eff_written = std::max(written_end, check_pos);
  const int k_lo = std::max(0, check_pos - (eff_w - 1));
  const int min_valid = std::max(0, eff_written - kv_ring_cap);
  return k_lo >= min_valid;
}

// Descriptor for copying a surviving SWA ring slice `[copy_lo, n_tokens)` from `src_slot` to `dst_slot`
// at identical physical `% ring_cap` offsets (at most 2 contiguous D2D memcpy segments!).
struct SwaRingCopySeg {
  int phys_offset = 0;
  int count = 0;
};

struct SwaRingCopyPlan {
  int copy_lo = 0;
  int total_rows = 0;
  int dst_written_end = 0;
  int n_segs = 0;
  std::array<SwaRingCopySeg, 2> segs{};
};

inline SwaRingCopyPlan plan_swa_ring_copy_segments(int n_tokens,
                                                   int src_written_end,
                                                   int ring_cap) noexcept {
  SwaRingCopyPlan plan{};
  if (n_tokens <= 0 || ring_cap <= 0) return plan;
  const int eff_src_end = std::max(n_tokens, src_written_end);
  const int copy_lo = std::max(0, std::max(n_tokens - ring_cap, eff_src_end - ring_cap));
  const int total_rows = std::max(0, n_tokens - copy_lo);
  plan.copy_lo = copy_lo;
  plan.total_rows = total_rows;
  // Exact minimum-valid floor preservation: max(0, dst_written_end - ring_cap) == copy_lo.
  plan.dst_written_end = (copy_lo > 0) ? (copy_lo + ring_cap) : n_tokens;
  if (total_rows <= 0) return plan;
  if (total_rows >= ring_cap) {
    plan.n_segs = 1;
    plan.segs[0] = SwaRingCopySeg{0, ring_cap};
    return plan;
  }
  const int start_phys = copy_lo % ring_cap;
  const int first_len = std::min(total_rows, ring_cap - start_phys);
  plan.segs[0] = SwaRingCopySeg{start_phys, first_len};
  if (total_rows > first_len) {
    plan.segs[1] = SwaRingCopySeg{0, total_rows - first_len};
    plan.n_segs = 2;
  } else {
    plan.n_segs = 1;
  }
  return plan;
}

// Splits a flat sequence of `(slot_id, pos)` KV ingest rows into sequential stream-ordered chunks
// `[beg, end)` such that:
//   1) `end - beg <= max(1, ingest_cap)`, AND
//   2) when `min_swa_ring_cap > 0`, no two rows in the same chunk share the same `(slot_id, pos % min_swa_ring_cap)`
//      physical ring slot (eliminating intra-kernel warp write races on small SWA rings < 256!).
inline std::vector<std::pair<int, int>> plan_safe_batch_ingest_chunks(
    std::span<const int32_t> slot_ids,
    std::span<const int32_t> positions,
    int ingest_cap,
    int min_swa_ring_cap) {
  std::vector<std::pair<int, int>> chunks;
  const int n = static_cast<int>(std::min(slot_ids.size(), positions.size()));
  if (n <= 0) return chunks;
  const int cap = std::max(1, ingest_cap);
  const bool check_ring = (min_swa_ring_cap > 0);
  if (!check_ring) {
    for (int off = 0; off < n; off += cap) {
      chunks.emplace_back(off, std::min(n, off + cap));
    }
    return chunks;
  }
  // Track `(slot_id, phys_ring_pos)` collisions within the current chunk (O(chunk) small flat scan).
  std::vector<uint64_t> seen_keys;
  seen_keys.reserve(static_cast<size_t>(cap));
  int beg = 0;
  for (int i = 0; i < n; ++i) {
    const uint32_t sid = static_cast<uint32_t>(std::max<int32_t>(0, slot_ids[static_cast<size_t>(i)]));
    const int32_t raw_pos = positions[static_cast<size_t>(i)];
    const int32_t mod_pos = ((raw_pos % min_swa_ring_cap) + min_swa_ring_cap) % min_swa_ring_cap;
    const uint64_t key = (static_cast<uint64_t>(sid) << 32) | static_cast<uint32_t>(mod_pos);
    bool collide = (i - beg) >= cap;
    if (!collide) {
      for (uint64_t k : seen_keys) {
        if (k == key) {
          collide = true;
          break;
        }
      }
    }
    if (collide && i > beg) {
      chunks.emplace_back(beg, i);
      beg = i;
      seen_keys.clear();
    }
    seen_keys.push_back(key);
  }
  if (beg < n) chunks.emplace_back(beg, n);
  return chunks;
}

// Exact per-slot fp16 (elem_bytes=2) or int8 (elem_bytes=1) KV cache footprint of DFlash2.
inline uint64_t kv_bytes_per_slot(int layers,
                                  int kv_heads,
                                  int head_dim,
                                  int max_ctx,
                                  int sliding_window = 2048,
                                  int elem_bytes = 2) noexcept {
  const uint64_t l = static_cast<uint64_t>(std::max(1, layers));
  const uint64_t kv_dim = static_cast<uint64_t>(std::max(1, kv_heads)) *
                          static_cast<uint64_t>(std::max(1, head_dim));
  const uint64_t ctx = static_cast<uint64_t>(kv_ring_capacity(max_ctx, sliding_window));
  return l * 2ull * ctx * kv_dim * static_cast<uint64_t>(std::max(1, elem_bytes));
}

// Auto-off gate for AdaptiveDraftKController under explicit --draft / exact / reproducible / verify.
inline bool resolve_adaptive_draft_k_enabled(bool preset_default_or_lossless,
                                             bool require_batch_invariance,
                                             bool verify_mode,
                                             bool draft_explicitly_pinned,
                                             bool block_env_explicit,
                                             const char* env_val = nullptr) noexcept {
  if (require_batch_invariance || verify_mode) return false;
  if (env_val && *env_val) {
    if (iequals_ascii(env_val, "0") || iequals_ascii(env_val, "off") ||
        iequals_ascii(env_val, "false") || iequals_ascii(env_val, "no")) {
      return false;
    }
    if (iequals_ascii(env_val, "1") || iequals_ascii(env_val, "on") ||
        iequals_ascii(env_val, "true") || iequals_ascii(env_val, "yes") ||
        iequals_ascii(env_val, "5")) {
      return true;
    }
    return std::atoi(env_val) != 0;
  }
  if (!preset_default_or_lossless) return false;
  if (draft_explicitly_pinned || block_env_explicit) return false;
  return true;
}

struct AdaptiveDraftKConfig {
  bool enabled = true;
  bool allow_b5 = false;               // optional K=4 / B=5 (exact R=5 graph bucket)
  int max_block_size = 16;             // session upper bound (typically 16)
  int min_block_size = 4;              // lower bound (B=4 -> K=3 -> R=4)
  float ema_alpha = 0.25f;             // rolling EMA smoothing factor
  float ema_init = 7.0f;               // initial E[tau] estimate
  float low_thresh = 4.5f;             // ema_tau < 4.5 -> low bucket (B=4 or B=5)
  float high_thresh = 9.5f;            // ema_tau >= 9.5 -> high bucket (B=16)
  float hysteresis_band = 0.6f;        // +/- 0.6 deadband around thresholds
  int hysteresis_rounds = 2;           // consecutive rounds required before switching bucket
  double weight_vram_residency = 1.0;  // 1.0 = All-VRAM / UnifiedMemory, < 1.0 = PCIe/CPU offload
  double h2d_gbs = 12.0;               // host-to-device bandwidth (GB/s) for offload penalty scaling
  double miss_cost_ms = 8.0;           // nominal cold-miss penalty weight
};

struct AdaptiveDraftKController {
  struct SlotState {
    float ema_tau = 7.0f;
    int current_B = 16;
    int pending_B = 0;
    int pending_streak = 0;
    uint32_t rounds = 0;
    int last_drafted_k = 0;
    int last_draft_B = 16;
    bool last_prose = false;
    bool last_grammar = false;
    bool initialized = false;
  };

  AdaptiveDraftKConfig cfg{};
  std::array<SlotState, kMaxBatchReqs> slots{};
  uint64_t count_b4 = 0;
  uint64_t count_b5 = 0;
  uint64_t count_b8 = 0;
  uint64_t count_b16 = 0;

  int low_bucket(bool has_grammar = false) const noexcept {
    const int max_b = std::clamp(cfg.max_block_size, 2, 16);
    int lo = cfg.allow_b5 ? 5 : std::clamp(cfg.min_block_size, 2, 16);
    if (has_grammar && cfg.weight_vram_residency >= 0.70) {
      lo = std::max(lo, 8);
    }
    return std::min(lo, max_b);
  }

  int mid_bucket() const noexcept {
    const int max_b = std::clamp(cfg.max_block_size, 2, 16);
    return std::min(8, max_b);
  }

  int high_bucket() const noexcept {
    return std::clamp(cfg.max_block_size, 2, 16);
  }

  double offload_reject_penalty() const noexcept {
    const double res = std::isfinite(cfg.weight_vram_residency)
                           ? std::clamp(cfg.weight_vram_residency, 0.0, 1.0)
                           : 1.0;
    if (res >= 0.99) return 0.0;
    const double bw = (std::isfinite(cfg.h2d_gbs) && cfg.h2d_gbs > 1.0) ? cfg.h2d_gbs : 1.0;
    const double cost = (std::isfinite(cfg.miss_cost_ms) && cfg.miss_cost_ms > 0.0) ? cfg.miss_cost_ms : 8.0;
    return (1.0 - res) * cost / bw;
  }

  void effective_thresholds(bool prose_now, bool has_grammar,
                            float& out_low, float& out_high) const noexcept {
    float lo = cfg.low_thresh;
    float hi = cfg.high_thresh;
    const double raw_pen = offload_reject_penalty();
    const double res = std::isfinite(cfg.weight_vram_residency)
                           ? std::clamp(cfg.weight_vram_residency, 0.0, 1.0)
                           : 1.0;
    if (raw_pen > 0.0) {
      const float off_shift = (res < 0.90)
                                  ? std::clamp(static_cast<float>(std::max(1.5, 4.5 * raw_pen)), 0.0f, 2.5f)
                                  : std::clamp(static_cast<float>(4.5 * raw_pen), 0.0f, 1.5f);
      lo += off_shift;
      hi += off_shift * 1.2f;
    }
    if (prose_now && !has_grammar) {
      lo += 0.5f;
      hi += 0.5f;
    }
    out_low = lo;
    out_high = std::max(lo + 2.0f, hi);
  }

  void configure(const AdaptiveDraftKConfig& c) noexcept {
    cfg = c;
    cfg.max_block_size = std::clamp(cfg.max_block_size, 2, 16);
    cfg.min_block_size = std::clamp(cfg.min_block_size, 2, cfg.max_block_size);
    cfg.ema_alpha = std::clamp(cfg.ema_alpha, 0.01f, 0.95f);
    cfg.hysteresis_band = std::max(0.0f, cfg.hysteresis_band);
    cfg.hysteresis_rounds = std::max(1, cfg.hysteresis_rounds);
    reset_all();
  }

  void set_offload(double weight_vram_residency, double h2d_gbs = 0.0) noexcept {
    if (std::isfinite(weight_vram_residency)) {
      cfg.weight_vram_residency = std::clamp(weight_vram_residency, 0.0, 1.0);
    }
    if (std::isfinite(h2d_gbs) && h2d_gbs > 0.0) {
      cfg.h2d_gbs = h2d_gbs;
    }
  }

  void reset_slot(int req) noexcept {
    if (req < 0 || req >= kMaxBatchReqs) return;
    auto& st = slots[static_cast<size_t>(req)];
    st = SlotState{};
    st.ema_tau = cfg.ema_init;
    st.current_B = high_bucket();
    st.last_draft_B = st.current_B;
    st.initialized = true;
  }

  void reset_all() noexcept {
    for (int r = 0; r < kMaxBatchReqs; ++r) reset_slot(r);
    count_b4 = count_b5 = count_b8 = count_b16 = 0;
  }

  void note_slot_context(int req, bool prose_now, bool has_grammar) noexcept {
    if (req < 0 || req >= kMaxBatchReqs) return;
    auto& st = slots[static_cast<size_t>(req)];
    if (!st.initialized) reset_slot(req);
    st.last_prose = prose_now;
    st.last_grammar = has_grammar;
  }

  void note_draft_emitted(int req, int drafted_k, int draft_B) noexcept {
    if (req < 0 || req >= kMaxBatchReqs) return;
    auto& st = slots[static_cast<size_t>(req)];
    if (!st.initialized) reset_slot(req);
    st.last_drafted_k = std::max(0, drafted_k);
    st.last_draft_B = std::clamp(draft_B, 2, high_bucket());
    if (st.last_draft_B <= 4) ++count_b4;
    else if (st.last_draft_B == 5) ++count_b5;
    else if (st.last_draft_B <= 8) ++count_b8;
    else ++count_b16;
  }

  int target_B(int req, bool prose_now, bool has_grammar, bool draft_pinned = false) const noexcept {
    const int hi_b = high_bucket();
    if (!cfg.enabled || draft_pinned || hi_b <= cfg.min_block_size) return hi_b;
    if (req < 0 || req >= kMaxBatchReqs) return hi_b;
    const auto& st = slots[static_cast<size_t>(req)];
    if (!st.initialized) return hi_b;
    const int lo_b = low_bucket(has_grammar);
    const int cur = std::clamp(st.current_B, lo_b, hi_b);
    if (has_grammar && cur < lo_b) return lo_b;
    (void)prose_now;
    return cur;
  }

  int target_B(int req, bool draft_pinned = false) const noexcept {
    if (req < 0 || req >= kMaxBatchReqs) return high_bucket();
    const auto& st = slots[static_cast<size_t>(req)];
    return target_B(req, st.last_prose, st.last_grammar, draft_pinned);
  }

  int observe_commit(int req, int committed_tokens,
                     std::optional<bool> prose_override = std::nullopt,
                     std::optional<bool> grammar_override = std::nullopt,
                     int drafted_k_override = -1) noexcept {
    const int hi_b = high_bucket();
    if (req < 0 || req >= kMaxBatchReqs) return hi_b;
    auto& st = slots[static_cast<size_t>(req)];
    if (!st.initialized) reset_slot(req);
    if (prose_override.has_value()) st.last_prose = *prose_override;
    if (grammar_override.has_value()) st.last_grammar = *grammar_override;

    const int tau_raw = std::clamp(committed_tokens, 1, 16);
    const int drafted_k = (drafted_k_override >= 0) ? drafted_k_override : st.last_drafted_k;
    const int accepted_drafts = std::max(0, tau_raw - 1);
    const int rejected_drafts = std::max(0, drafted_k - accepted_drafts);

    float tau_eff = static_cast<float>(tau_raw);
    const bool full_block_hit = (st.current_B < hi_b && drafted_k >= (st.current_B - 1) &&
                                 accepted_drafts >= (st.current_B - 1));
    if (full_block_hit) {
      tau_eff = static_cast<float>(std::min(hi_b, st.current_B * 2));
    } else if (rejected_drafts > 0) {
      const double raw_pen = offload_reject_penalty();
      if (raw_pen > 0.0) {
        const float pen = std::min(1.75f, static_cast<float>(rejected_drafts) * static_cast<float>(raw_pen) * 0.25f);
        tau_eff = std::max(1.0f, tau_eff - pen);
      }
    }

    st.ema_tau = (1.0f - cfg.ema_alpha) * st.ema_tau + cfg.ema_alpha * tau_eff;
    ++st.rounds;

    if (!cfg.enabled || hi_b <= cfg.min_block_size) {
      st.current_B = hi_b;
      st.pending_B = 0;
      st.pending_streak = 0;
      return st.current_B;
    }

    const int lo_b = low_bucket(st.last_grammar);
    const int mid_b = std::clamp(mid_bucket(), lo_b, hi_b);
    float lo_thr = cfg.low_thresh;
    float hi_thr = cfg.high_thresh;
    effective_thresholds(st.last_prose, st.last_grammar, lo_thr, hi_thr);
    const float db = cfg.hysteresis_band;

    int desired = st.current_B;
    if (st.current_B >= hi_b) {
      if (st.ema_tau < lo_thr - db) desired = lo_b;
      else if (st.ema_tau < hi_thr - db) desired = mid_b;
    } else if (st.current_B > lo_b) {
      if (st.ema_tau < lo_thr - db) desired = lo_b;
      else if (st.ema_tau >= hi_thr + db) desired = hi_b;
    } else {
      if (st.ema_tau >= hi_thr + db) desired = hi_b;
      else if (st.ema_tau >= lo_thr + db) desired = mid_b;
    }

    if (desired < st.current_B) {
      const float stay_thr = (st.current_B >= hi_b) ? hi_thr : lo_thr;
      if (tau_eff >= stay_thr) {
        desired = st.current_B;
      }
    }

    if (desired == st.current_B) {
      st.pending_B = 0;
      st.pending_streak = 0;
    } else if (desired == st.pending_B) {
      ++st.pending_streak;
      if (st.pending_streak >= cfg.hysteresis_rounds) {
        st.current_B = desired;
        st.pending_B = 0;
        st.pending_streak = 0;
      }
    } else {
      st.pending_B = desired;
      st.pending_streak = 1;
      if (cfg.hysteresis_rounds <= 1) {
        st.current_B = desired;
        st.pending_B = 0;
        st.pending_streak = 0;
      }
    }
    return st.current_B;
  }
};

}  // namespace axd::spec::dflash2
