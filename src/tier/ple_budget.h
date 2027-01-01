#pragma once
// Shared pure-math helpers for partial PLE RAM residency budgeting (--ple-ram-gb, --ple-pin-heads)
// and compact flat CLOCK cache capacity accounting. Header-only so host fixtures, split_plan,
// PleTier, and GPU engine share one exact source of truth.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"

namespace vx::tier {

// Shared parser for optional GB budget values accepting "auto" (std::nullopt) or a finite number in [0, 1e6].
inline std::optional<double> parse_optional_gb_or_auto(std::string_view raw, const char* src) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string_view trimmed = raw.substr(b, e - b);
  if (trimmed.empty()) fail("{}: empty value (expected non-negative GB or 'auto')", src);
  std::string lo;
  lo.reserve(trimmed.size());
  for (unsigned char ch : trimmed) lo.push_back(static_cast<char>(std::tolower(ch)));
  if (lo == "auto") return std::nullopt;
  const std::string s(trimmed);
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (!end || *end != '\0' || !std::isfinite(v) || v < 0.0 || v > 1e6) {
    fail("{}: invalid value '{}' (expected number in [0, 1000000] or 'auto')", src, s);
  }
  return v;
}

// Single source of truth for paged KV enablement shared between split_plan and Engine::alloc_state().
inline bool env_paged_kv_enabled() noexcept {
  const char* env_pkv = std::getenv("VX_PAGED_KV");
  return !env_pkv || !*env_pkv || std::atoi(env_pkv) != 0;
}

struct PinnedRange {
  uint64_t row_begin = 0;   // inclusive row index in [0, n_rows)
  uint64_t row_count = 0;   // number of contiguous rows pinned flat in RAM
  int head_index = -1;      // optional head index for diagnostics
};

enum class PlePinPolicy : uint8_t {
  Auto = 0,     // default: prioritize highest-miss n-gram heads (trigram first, then bigram)
  Trigram = 1,  // explicit trigram-first head pinning
  Bigram = 2,   // explicit bigram-first head pinning
  None = 3,     // pin 0 heads; dedicate entire PLE RAM budget to compact CLOCK row cache
  Explicit = 4  // user-specified explicit head indices
};

struct PlePinSpec {
  PlePinPolicy policy = PlePinPolicy::Auto;
  std::vector<int> explicit_heads;
};

inline PlePinSpec parse_ple_pin_heads(std::string_view raw, int n_heads = -1, const char* src = "--ple-pin-heads") {
  PlePinSpec out{};
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string_view trimmed = raw.substr(b, e - b);
  if (trimmed.empty()) {
    out.policy = PlePinPolicy::Auto;
    return out;
  }
  std::string lo;
  lo.reserve(trimmed.size());
  for (unsigned char ch : trimmed) lo.push_back(static_cast<char>(std::tolower(ch)));
  if (lo == "auto") {
    out.policy = PlePinPolicy::Auto;
    return out;
  }
  if (lo == "trigram" || lo == "trigrams" || lo == "n3") {
    out.policy = PlePinPolicy::Trigram;
    return out;
  }
  if (lo == "bigram" || lo == "bigrams" || lo == "n2") {
    out.policy = PlePinPolicy::Bigram;
    return out;
  }
  if (lo == "none" || lo == "off" || lo == "false") {
    out.policy = PlePinPolicy::None;
    return out;
  }
  out.policy = PlePinPolicy::Explicit;
  std::vector<bool> seen;
  if (n_heads > 0) seen.assign(static_cast<size_t>(n_heads), false);
  size_t p = 0;
  while (p <= trimmed.size()) {
    size_t q = trimmed.find(',', p);
    if (q == std::string_view::npos) q = trimmed.size();
    std::string_view tok = trimmed.substr(p, q - p);
    size_t tb = 0, te = tok.size();
    while (tb < te && std::isspace(static_cast<unsigned char>(tok[tb]))) ++tb;
    while (te > tb && std::isspace(static_cast<unsigned char>(tok[te - 1]))) --te;
    tok = tok.substr(tb, te - tb);
    if (tok.empty()) fail("{}: empty head index in '{}'", src, std::string(raw));
    int64_t val = 0;
    for (char ch : tok) {
      if (ch < '0' || ch > '9')
        fail("{}: invalid head token '{}' (expected auto, trigram, bigram, none, or comma-separated head indices)",
             src, std::string(tok));
      if (val > 1000000) fail("{}: head index overflow in '{}'", src, std::string(tok));
      val = val * 10 + (ch - '0');
    }
    if (n_heads > 0 && (val < 0 || val >= n_heads)) {
      fail("{}: head index {} out of range [0, {})", src, val, n_heads);
    }
    const int hi = static_cast<int>(val);
    if (n_heads > 0) {
      if (!seen[static_cast<size_t>(hi)]) {
        seen[static_cast<size_t>(hi)] = true;
        out.explicit_heads.push_back(hi);
      }
    } else if (std::find(out.explicit_heads.begin(), out.explicit_heads.end(), hi) == out.explicit_heads.end()) {
      out.explicit_heads.push_back(hi);
    }
    if (q == trimmed.size()) break;
    p = q + 1;
  }
  return out;
}

// Hash table bucket count for `cap` cached rows at <= 70% load factor (power of 2, >= 16 when cap > 0).
inline uint64_t ple_hash_capacity(uint64_t cap) noexcept {
  if (cap == 0) return 0;
  // min_buckets = ceil(cap * 10 / 7) + 1
  const uint64_t max_safe = (std::numeric_limits<uint64_t>::max() - 16ULL) / 10ULL;
  if (cap > max_safe) return 0;
  const uint64_t need = (cap * 10ULL + 6ULL) / 7ULL + 1ULL;
  uint64_t p2 = 16ULL;
  while (p2 < need) {
    if (p2 > (std::numeric_limits<uint64_t>::max() >> 1)) return 0;
    p2 <<= 1;
  }
  return p2;
}

// Total resident RAM bytes consumed by a compact CLOCK row cache of `cap` rows (arena + slot_row + ref/pre + flat hash).
inline uint64_t ple_clock_total_ram_bytes(uint64_t cap, uint64_t row_bytes) noexcept {
  if (cap == 0 || row_bytes == 0) return 0;
  const uint64_t ht_cap = ple_hash_capacity(cap);
  if (ht_cap == 0) return std::numeric_limits<uint64_t>::max();
  // Per-slot: row_bytes + 8 (slot_row_) + 1 (ref_) + 1 (pre_); per-bucket: 8 (ht_key_) + 4 (ht_val_) = 12 bytes.
  const uint64_t per_slot = row_bytes + 10ULL;
  if (cap > std::numeric_limits<uint64_t>::max() / per_slot) return std::numeric_limits<uint64_t>::max();
  const uint64_t slot_bytes = cap * per_slot;
  if (ht_cap > std::numeric_limits<uint64_t>::max() / 12ULL) return std::numeric_limits<uint64_t>::max();
  const uint64_t ht_bytes = ht_cap * 12ULL;
  if (slot_bytes > std::numeric_limits<uint64_t>::max() - ht_bytes) return std::numeric_limits<uint64_t>::max();
  return slot_bytes + ht_bytes;
}

// Largest CLOCK row count `cap` whose total resident RAM (data + flat hash + metadata) fits inside `budget_bytes`.
inline uint64_t ple_clock_slots_for_budget(uint64_t budget_bytes, uint64_t row_bytes) noexcept {
  if (budget_bytes == 0 || row_bytes == 0) return 0;
  const uint64_t max_hi = budget_bytes / (row_bytes + 10ULL);
  if (max_hi == 0) return 0;
  uint64_t lo = 0, hi = max_hi;
  while (lo < hi) {
    const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1);
    if (ple_clock_total_ram_bytes(mid, row_bytes) <= budget_bytes) lo = mid;
    else hi = mid - 1ULL;
  }
  return lo;
}

struct PlePartialPlan {
  std::vector<PinnedRange> pinned_ranges;
  uint64_t pinned_bytes = 0;
  uint64_t cache_budget_bytes = 0;  // total RAM budget (data + metadata) for compact CLOCK cache
  uint64_t total_ram_bytes = 0;     // pinned_bytes + actual CLOCK RAM
  int pinned_heads = 0;
  int total_heads = 0;
};

// Partition a partial PLE RAM budget (`total_budget_bytes < table_bytes`) into zero-overhead flat pinned head
// partitions + a compact flat-hashed CLOCK row cache for the remaining unpinned heads.
// - `head_offsets`, `head_sizes`: per-head [offset, rows) in `per_layer_token_embd` (ordered n=2..ngram, h=0..H-1).
// - `heads_per_ngram`: number of heads per n-gram order (e.g., 8 for 16-head bigram+trigram PLE).
// - `explicit_cache_bytes`: if >= 0 (caller explicitly set --ple-cache-gb), honor as the CLOCK cache budget floor.
inline PlePartialPlan plan_ple_partial_budget(uint64_t total_budget_bytes, uint64_t row_bytes, uint64_t n_rows,
                                              const std::vector<int64_t>& head_offsets,
                                              const std::vector<int64_t>& head_sizes, int heads_per_ngram,
                                              std::string_view pin_heads_opt = "auto",
                                              int64_t explicit_cache_bytes = -1) {
  PlePartialPlan plan{};
  const int n_heads = static_cast<int>(std::min(head_offsets.size(), head_sizes.size()));
  plan.total_heads = n_heads;
  if (row_bytes == 0 || n_rows == 0 || total_budget_bytes == 0) return plan;

  const PlePinSpec spec = parse_ple_pin_heads(pin_heads_opt, n_heads > 0 ? n_heads : -1);
  if (n_heads == 0 || spec.policy == PlePinPolicy::None) {
    const uint64_t eff_b = (explicit_cache_bytes >= 0)
                               ? std::min<uint64_t>(total_budget_bytes, static_cast<uint64_t>(explicit_cache_bytes))
                               : total_budget_bytes;
    const uint64_t cap = ple_clock_slots_for_budget(eff_b, row_bytes);
    plan.cache_budget_bytes = eff_b;
    plan.total_ram_bytes = ple_clock_total_ram_bytes(cap, row_bytes);
    return plan;
  }

  auto head_bytes = [&](int h) -> uint64_t {
    if (h < 0 || h >= n_heads) return 0;
    const int64_t off = head_offsets[static_cast<size_t>(h)];
    const int64_t sz = head_sizes[static_cast<size_t>(h)];
    if (off < 0 || sz <= 0 || static_cast<uint64_t>(off) >= n_rows) return 0;
    const uint64_t cnt = std::min<uint64_t>(static_cast<uint64_t>(sz), n_rows - static_cast<uint64_t>(off));
    if (cnt > std::numeric_limits<uint64_t>::max() / row_bytes) return 0;
    return cnt * row_bytes;
  };

  if (spec.policy == PlePinPolicy::Explicit) {
    uint64_t pinned = 0;
    for (int h : spec.explicit_heads) {
      const uint64_t hb = head_bytes(h);
      if (hb == 0) continue;
      if (hb > total_budget_bytes || pinned > total_budget_bytes - hb) {
        fail("PLE: --ple-pin-heads exceeds available PLE RAM budget ({:.2f} GB)",
             static_cast<double>(total_budget_bytes) / 1e9);
      }
      pinned += hb;
      const uint64_t off = static_cast<uint64_t>(head_offsets[static_cast<size_t>(h)]);
      const uint64_t cnt = hb / row_bytes;
      plan.pinned_ranges.push_back(PinnedRange{off, cnt, h});
      ++plan.pinned_heads;
    }
    plan.pinned_bytes = pinned;
    const uint64_t rem = total_budget_bytes - pinned;
    const uint64_t cache_b = (explicit_cache_bytes >= 0)
                                 ? std::min<uint64_t>(rem, static_cast<uint64_t>(explicit_cache_bytes))
                                 : rem;
    const uint64_t cap = (plan.pinned_heads < n_heads) ? ple_clock_slots_for_budget(cache_b, row_bytes) : 0ULL;
    plan.cache_budget_bytes = (plan.pinned_heads < n_heads) ? cache_b : 0ULL;
    plan.total_ram_bytes = plan.pinned_bytes + ple_clock_total_ram_bytes(cap, row_bytes);
    return plan;
  }

  // Build priority ordering across heads:
  // - Auto / Trigram: highest n-gram order first (e.g., trigram heads 8..15 have the lowest temporal reuse and highest
  //   cold SSD miss rate; pinning them eliminates random cold NVMe reads while a compact CLOCK cache serves bigrams at
  //   high hit rate), then lower n-gram orders (bigram heads 0..7).
  // - Bigram: lowest n-gram order first (heads 0..7), then higher n-gram orders (8..15).
  std::vector<int> order;
  order.reserve(static_cast<size_t>(n_heads));
  const int hpn = (heads_per_ngram > 0 && heads_per_ngram <= n_heads) ? heads_per_ngram : n_heads;
  if (spec.policy == PlePinPolicy::Bigram) {
    for (int h = 0; h < n_heads; ++h) order.push_back(h);
  } else {
    // Higher n-gram groups first, preserving ascending head order inside each group.
    const int n_groups = (n_heads + hpn - 1) / hpn;
    for (int g = n_groups - 1; g >= 0; --g) {
      const int g0 = g * hpn;
      const int g1 = std::min(n_heads, g0 + hpn);
      for (int h = g0; h < g1; ++h) order.push_back(h);
    }
  }

  // Determine CLOCK cache floor reserved for unpinned heads.
  uint64_t cache_floor = 0;
  if (explicit_cache_bytes >= 0) {
    cache_floor = std::min<uint64_t>(total_budget_bytes, static_cast<uint64_t>(explicit_cache_bytes));
  } else {
    // Default: reserve min(2.0 GB, max(512 MB, 15% of budget)) so unpinned bigram/trigram heads maintain a hot CLOCK
    // working set, while still allowing >= 1 head to pin whenever budget >= first_head + 256 MB.
    uint64_t first_hb = 0;
    for (int h : order) {
      first_hb = head_bytes(h);
      if (first_hb > 0) break;
    }
    const uint64_t pct15 = static_cast<uint64_t>(static_cast<double>(total_budget_bytes) * 0.15);
    const uint64_t target_floor = std::clamp<uint64_t>(pct15, 512'000'000ULL, 2'000'000'000ULL);
    if (first_hb > 0 && total_budget_bytes >= first_hb + 256'000'000ULL) {
      cache_floor = std::min<uint64_t>(target_floor, total_budget_bytes - first_hb);
    } else {
      cache_floor = total_budget_bytes;
    }
  }

  // If the entire table fits in total_budget_bytes, pin every head with 0 cache overhead.
  uint64_t all_heads_b = 0;
  for (int h = 0; h < n_heads; ++h) {
    const uint64_t hb = head_bytes(h);
    if (hb > std::numeric_limits<uint64_t>::max() - all_heads_b) {
      all_heads_b = std::numeric_limits<uint64_t>::max();
      break;
    }
    all_heads_b += hb;
  }
  const uint64_t pin_budget = (explicit_cache_bytes < 0 && all_heads_b <= total_budget_bytes)
                                  ? total_budget_bytes
                                  : (total_budget_bytes > cache_floor ? total_budget_bytes - cache_floor : 0ULL);

  uint64_t pinned = 0;
  for (int h : order) {
    const uint64_t hb = head_bytes(h);
    if (hb == 0) continue;
    if (pinned <= pin_budget && hb <= pin_budget - pinned) {
      pinned += hb;
      const uint64_t off = static_cast<uint64_t>(head_offsets[static_cast<size_t>(h)]);
      plan.pinned_ranges.push_back(PinnedRange{off, hb / row_bytes, h});
      ++plan.pinned_heads;
    }
  }
  plan.pinned_bytes = pinned;
  // Return any sub-head remainder (< 1 full head) to the compact CLOCK cache so 0 GB of budget is wasted.
  if (plan.pinned_heads < n_heads) {
    const uint64_t rem = total_budget_bytes > pinned ? (total_budget_bytes - pinned) : 0ULL;
    const uint64_t cache_b = (explicit_cache_bytes >= 0)
                                 ? std::min<uint64_t>(rem, static_cast<uint64_t>(explicit_cache_bytes))
                                 : rem;
    const uint64_t cap = ple_clock_slots_for_budget(cache_b, row_bytes);
    plan.cache_budget_bytes = cache_b;
    plan.total_ram_bytes = plan.pinned_bytes + ple_clock_total_ram_bytes(cap, row_bytes);
  } else {
    plan.cache_budget_bytes = 0;
    plan.total_ram_bytes = plan.pinned_bytes;
  }
  return plan;
}

}  // namespace vx::tier
