#pragma once
// s3_fifo.h - Scan-Resistant S3-FIFO Cache Policy (SOSP '23) for 3-Tier Expert
//             RAM Market (L2) and Dynamic VRAM (L1) Cache Management.
//
// Design Overview (Yang et al., SOSP 2023):
//   MoE expert routing exhibits bursts of single-use ("one-hit-wonder") experts
//   during domain transitions. S3-FIFO protects the resident core working set
//   without LRU list splicing:
//     1. 10% Small Queue (S) Scan Filter: Cold misses enter `S` (10% of class
//        slots) rather than `M` (90% of class slots), unless the expert ID is
//        recognized in the metadata-only Ghost FIFO (`G`).
//     2. Immediate One-Hit-Wonder Eviction: When `S` overflows, any tail item
//        with `freq == 0` is evicted directly to `G` without displacing `M`.
//     3. Zero-Mutation Hit Path: `on_access(item)` performs a saturating 2-bit
//        increment `freq[item] = min(3, freq[item] + 1)` with no queue mutation.
//
// Host Metadata & Complexity:
//   - Footprint: 4 B per expert (`tag`, `freq`, `class_of`) + `last_win` + per-class
//     FIFO queues (~290 KB for 48 layers x 512 experts = 24,576 items).
//   - Hit path: O(1) saturating byte increment per window.
//   - Eviction path: O(1) amortized FIFO pop (bounded by 2-bit `freq` in 0..3).
//   - Partition: `Small (S)` = 10%, `Main (M)` = 90%, `Ghost (G)` = 90% (IDs only).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <vector>

namespace vx::offload {

// Runtime switch: VX_S3_FIFO
//   0 = disabled (default, uses existing UseModel / waterfill)
//   1 = S3-FIFO (opt-in, 10% Small, 90% Main, 90% Ghost)
inline int env_s3_fifo_mode() {
  static const int mode = [] {
    const char* s = std::getenv("VX_S3_FIFO");
    return (s && *s) ? std::atoi(s) : 0;
  }();
  return mode;
}

class S3FifoPolicy {
 public:
  enum QueueTag : uint8_t {
    kOut = 0,    // Not resident in RAM L2 (and not in Ghost)
    kSmall = 1,  // Resident in Small FIFO (10% scan filter)
    kMain = 2,   // Resident in Main FIFO (90% protected core)
    kGhost = 3   // Evicted from Small FIFO, ID tracked in Ghost FIFO
  };

  struct Stats {
    uint64_t hits_small = 0;
    uint64_t hits_main = 0;
    uint64_t ghost_hits = 0;
    uint64_t inserts_small = 0;
    uint64_t inserts_main = 0;
    uint64_t promotions_s_to_m = 0;
    uint64_t evictions_small = 0;
    uint64_t evictions_main = 0;
  };

  S3FifoPolicy() = default;

  S3FifoPolicy(size_t n_items, const std::vector<size_t>& class_capacities, double small_ratio = 0.10) {
    init(n_items, class_capacities, small_ratio);
  }

  void init(size_t n_items, const std::vector<size_t>& class_capacities, double small_ratio = 0.10) {
    n_items_ = n_items;
    small_ratio_ = std::isfinite(small_ratio) ? std::clamp(small_ratio, 0.05, 0.25) : 0.10;
    tag_.assign(n_items, kOut);
    freq_.assign(n_items, 0);
    class_of_.assign(n_items, 0);
    last_win_.assign(n_items, -100000);

    classes_.clear();
    classes_.resize(class_capacities.size());
    for (size_t c = 0; c < class_capacities.size(); ++c) {
      const size_t cap = class_capacities[c];
      const size_t s_cap = (cap >= 10) ? std::max<size_t>(1, static_cast<size_t>(cap * small_ratio_)) : (cap > 1 ? 1 : 0);
      const size_t m_cap = (cap > s_cap) ? (cap - s_cap) : cap;
      const size_t g_cap = std::max<size_t>(1, m_cap);
      classes_[c].total_cap = cap;
      classes_[c].small_cap = s_cap;
      classes_[c].main_cap = m_cap;
      classes_[c].ghost_cap = g_cap;
    }
    stats_ = Stats{};
  }

  // Seed initial static placement (S1 waterfill / prior core experts) directly into Main (M)
  // with an initial protection frequency (`init_freq` in 1..3).
  void seed_core_resident(size_t item, size_t cls, uint8_t init_freq = 2) {
    if (item >= n_items_ || cls >= classes_.size()) return;
    remove_from_queues(item);
    class_of_[item] = static_cast<uint16_t>(cls);
    tag_[item] = kMain;
    freq_[item] = std::min<uint8_t>(3, init_freq);
    classes_[cls].main_q.push_back(item);
  }

  // O(1) cache hit handler: saturating 2-bit counter (0..3), zero queue mutation.
  void on_access(size_t item, int current_window = -1) noexcept {
    if (item >= n_items_) return;
    if (current_window >= 0 && current_window == last_win_[item]) return;
    const QueueTag t = tag_[item];
    if (t == kSmall) {
      ++stats_.hits_small;
      if (freq_[item] < 3) ++freq_[item];
    } else if (t == kMain) {
      ++stats_.hits_main;
      if (freq_[item] < 3) ++freq_[item];
    }
    if (current_window >= 0) last_win_[item] = current_window;
  }

  // Promote any Small-queue items with freq > 0 to Main queue before price-based victim scans.
  void sweep_small(size_t cls) {
    if (cls >= classes_.size()) return;
    auto& cq = classes_[cls];
    const size_t n = cq.small_q.size();
    for (size_t i = 0; i < n; ++i) {
      const size_t cand = cq.small_q.front();
      cq.small_q.pop_front();
      if (tag_[cand] != kSmall) continue;
      if (freq_[cand] > 0) {
        freq_[cand] = 0;
        tag_[cand] = kMain;
        cq.main_q.push_back(cand);
        ++stats_.promotions_s_to_m;
      } else {
        cq.small_q.push_back(cand);
      }
    }
  }

  // Insert a newly promoted item into class `cls`.
  QueueTag on_miss_insert(size_t item, size_t cls, int current_window = -1) {
    if (item >= n_items_ || cls >= classes_.size()) return kOut;
    auto& cq = classes_[cls];
    const bool was_ghost = (tag_[item] == kGhost);
    remove_from_queues(item);
    class_of_[item] = static_cast<uint16_t>(cls);
    freq_[item] = 0;
    if (current_window >= 0) last_win_[item] = current_window;

    if (was_ghost || cq.small_cap == 0) {
      if (was_ghost) ++stats_.ghost_hits;
      ++stats_.inserts_main;
      tag_[item] = kMain;
      cq.main_q.push_back(item);
      return kMain;
    } else {
      ++stats_.inserts_small;
      tag_[item] = kSmall;
      cq.small_q.push_back(item);
      return kSmall;
    }
  }

  // Select a victim to evict from class `cls` using S3-FIFO rules.
  size_t select_victim(size_t cls,
                       const std::function<bool(size_t)>& is_evictable = nullptr,
                       int current_window = -1,
                       int recency_pin_windows = 0) {
    if (cls >= classes_.size()) return static_cast<size_t>(-1);
    auto& cq = classes_[cls];

    auto can_evict = [&](size_t item) -> bool {
      if (recency_pin_windows > 0 && current_window >= 0) {
        if (current_window - last_win_[item] <= recency_pin_windows) return false;
      }
      return !is_evictable || is_evictable(item);
    };

    // Step 1: Prefer sweeping Small queue while it is at/above target capacity (or if Main is empty).
    const size_t max_s_steps = cq.small_q.size() * 2 + 4;
    size_t s_steps = 0;
    while (!cq.small_q.empty() && (cq.small_q.size() >= cq.small_cap || cq.main_q.empty()) &&
           s_steps < max_s_steps) {
      ++s_steps;
      const size_t cand = cq.small_q.front();
      cq.small_q.pop_front();
      if (tag_[cand] != kSmall) continue;

      if (freq_[cand] > 0) {
        freq_[cand] = 0;
        tag_[cand] = kMain;
        cq.main_q.push_back(cand);
        ++stats_.promotions_s_to_m;
        // If Main is now over its target capacity, break to Step 2 and evict from Main;
        // otherwise continue sweeping Small so Small stays bounded at small_cap.
        if (cq.main_q.size() > cq.main_cap) break;
        continue;
      }
      if (!can_evict(cand)) {
        cq.small_q.push_back(cand);
        continue;
      }
      freq_[cand] = 0;
      push_ghost(cq, cand);
      ++stats_.evictions_small;
      return cand;
    }

    // Step 2: Sweep Main queue using 2-bit clock hand (decrement freq > 0, evict when freq == 0).
    const size_t max_m_steps = cq.main_q.size() * 4 + 8;
    size_t m_steps = 0;
    while (!cq.main_q.empty() && m_steps < max_m_steps) {
      ++m_steps;
      const size_t cand = cq.main_q.front();
      cq.main_q.pop_front();
      if (tag_[cand] != kMain) continue;

      if (freq_[cand] > 0) {
        --freq_[cand];
        cq.main_q.push_back(cand);
        continue;
      }
      if (!can_evict(cand)) {
        cq.main_q.push_back(cand);
        continue;
      }
      tag_[cand] = kOut;
      freq_[cand] = 0;
      ++stats_.evictions_main;
      return cand;
    }

    // Step 3: Fallback scan of Small queue if Main had no evictable items.
    for (size_t i = 0, n = cq.small_q.size(); i < n; ++i) {
      const size_t cand = cq.small_q.front();
      cq.small_q.pop_front();
      if (tag_[cand] != kSmall) continue;
      if (can_evict(cand)) {
        freq_[cand] = 0;
        push_ghost(cq, cand);
        ++stats_.evictions_small;
        return cand;
      }
      cq.small_q.push_back(cand);
    }

    return static_cast<size_t>(-1);
  }

  // Synchronize S3-FIFO state when an external caller (e.g. RamMarket::drop) evicts `item`.
  void on_evict_external(size_t item, bool to_ghost = true) {
    if (item >= n_items_) return;
    const QueueTag prev = tag_[item];
    const size_t cls = class_of_[item];
    remove_from_queues(item);
    freq_[item] = 0;
    if (prev == kSmall) {
      ++stats_.evictions_small;
      if (to_ghost && cls < classes_.size()) push_ghost(classes_[cls], item);
    } else if (prev == kMain) {
      ++stats_.evictions_main;
    }
  }

  // Adapter for `RamMarket::make_free` price-based victim selection.
  double effective_price(size_t item, double base_price) const noexcept {
    if (!std::isfinite(base_price) || base_price < 0.0) return 0.0;
    if (item >= n_items_) return base_price;
    const QueueTag t = tag_[item];
    const uint8_t f = freq_[item];
    double out = base_price;
    if (t == kSmall && f == 0) {
      out = base_price * 1e-6;
    } else if (t == kSmall && f > 0) {
      out = 1e-3 + base_price * (1.0 + 0.5 * f);
    } else if (t == kMain) {
      out = 2e-3 * (1.0 + 0.5 * f) + base_price * (2.0 + 1.5 * f);
    }
    return std::isfinite(out) ? out : std::numeric_limits<double>::max();
  }

  QueueTag tag(size_t item) const noexcept {
    return (item < n_items_) ? tag_[item] : kOut;
  }

  uint8_t freq(size_t item) const noexcept {
    return (item < n_items_) ? freq_[item] : 0;
  }

  bool is_resident(size_t item) const noexcept {
    if (item >= n_items_) return false;
    return tag_[item] == kSmall || tag_[item] == kMain;
  }

  size_t small_size(size_t cls) const noexcept {
    return (cls < classes_.size()) ? classes_[cls].small_q.size() : 0;
  }

  size_t main_size(size_t cls) const noexcept {
    return (cls < classes_.size()) ? classes_[cls].main_q.size() : 0;
  }

  size_t ghost_size(size_t cls) const noexcept {
    return (cls < classes_.size()) ? classes_[cls].ghost_q.size() : 0;
  }

  const Stats& stats() const noexcept { return stats_; }

 private:
  struct ClassQueues {
    size_t total_cap = 0;
    size_t small_cap = 0;
    size_t main_cap = 0;
    size_t ghost_cap = 0;
    std::deque<size_t> small_q;
    std::deque<size_t> main_q;
    std::deque<size_t> ghost_q;
  };

  void push_ghost(ClassQueues& cq, size_t item) {
    tag_[item] = kGhost;
    cq.ghost_q.push_back(item);
    while (cq.ghost_q.size() > cq.ghost_cap) {
      const size_t old = cq.ghost_q.front();
      cq.ghost_q.pop_front();
      if (old < n_items_ && tag_[old] == kGhost) {
        tag_[old] = kOut;
      }
    }
  }

  void remove_from_queues(size_t item) {
    if (item >= n_items_ || tag_[item] == kOut) return;
    const size_t cls = class_of_[item];
    if (cls < classes_.size()) {
      auto& cq = classes_[cls];
      auto erase_one = [](std::deque<size_t>& q, size_t val) {
        for (auto it = q.begin(); it != q.end(); ++it) {
          if (*it == val) {
            q.erase(it);
            return;
          }
        }
      };
      if (tag_[item] == kSmall) erase_one(cq.small_q, item);
      else if (tag_[item] == kMain) erase_one(cq.main_q, item);
      else if (tag_[item] == kGhost) erase_one(cq.ghost_q, item);
    }
    tag_[item] = kOut;
  }

  size_t n_items_ = 0;
  double small_ratio_ = 0.10;
  std::vector<QueueTag> tag_;
  std::vector<uint8_t> freq_;
  std::vector<uint16_t> class_of_;
  std::vector<int32_t> last_win_;
  std::vector<ClassQueues> classes_;
  Stats stats_{};
};

}  // namespace vx::offload

namespace vx::tier {
using S3FifoPolicy = vx::offload::S3FifoPolicy;
}  // namespace vx::tier
