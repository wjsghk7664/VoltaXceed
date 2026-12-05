#pragma once
// Host RAM market and ARC-style usage estimator for the RAM tier.
//
// Unified valuation: the per-window value of keeping an item in RAM equals
// P(used within horizon) * P(not resident in VRAM) * (saved SSD service time: bytes / sustained bandwidth + read latency)
// * critical-path exposure fraction. Per-byte value = value / bytes; the rent of a size class is the lowest per-byte
// value among unleased residents. Because the GGUF file on SSD is immutable and authoritative, RAM eviction never writes back.
//
// UseModel = ARC-style estimate of P(used in a window) with per-conversation weighting:
//  - two exponentially decayed counters per item: short-term (half-life h_short windows: recency) and long-term
//    (h_long windows: frequency, optionally seeded from a prior popularity snapshot containing only numeric weights);
//  - p = alpha * rate_short + (1 - alpha) * rate_long, where rate = count * (1 - decay);
//  - alpha adapts via ghost lists: every eviction records whether recency or frequency dominated the item's score;
//    a subsequent demand miss on a recency ghost increases alpha, whereas a miss on a frequency ghost decreases it;
//  - conversation weighting: short-term counts are tracked per active conversation (request) and blended by each
//    conversation's recent window-row share, preserving idle conversations' statistics for idle re-layout.
//
// RamMarket: a mem::Market (Tier::Ram) partitioned into fixed-size slot classes. Two admission paths:
//  - bid() (between windows only, for background prefetch and idle re-layout): takes a free slot, or evicts the lowest-value
//    unleased Ready resident when the newcomer exceeds it by the hysteresis margin.
//  - bid_demand() (any time on the SSD demand path): takes a free slot only; active residents are never evicted mid-window
//    because in-flight GPU kernels may read their mapped device pointers. Free reserves are replenished between windows
//    via make_free().
// Threading: owned serially by the tier's window thread, with concurrent demand-miss allocation serialized under the tier mutex.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

#include "mem/market.h"
#include "offload/s3_fifo.h"

namespace vx::tier {

struct UseParams {
  double h_short = 16;     // windows (recency)
  double h_long = 1024;    // windows (frequency)
  double alpha0 = 0.5;     // starting recency weight
  double conv_tau = 64;    // windows: activity share averaging of a conversation
  size_t ghosts = 0;       // ghost list length (0 = number of items / 8)
};

class UseModel {
 public:
  UseModel(size_t n_items, const UseParams& p);
  void set_prior(size_t item, double p_per_window);  // before the first window: the last run's popularity
  void begin_window();                               // advances the window clock
  uint64_t window() const { return w_; }
  // item used in this window by conversation `conv` (several uses in one window count once per conversation)
  void use(size_t item, int conv);
  void activity(int conv, double rows);              // rows of the conversation in this window
  void end_conversation(int conv);                   // forget its short counts (its long counts stay global)
  double p_use(size_t item) const;
  double rate_short(size_t item) const;
  double rate_long(size_t item) const;
  // ARC adaptation
  void evicted(size_t item);
  void demand_miss(size_t item);
  double alpha() const { return alpha_; }
  uint64_t ghost_hits_r() const { return gh_r_; }
  uint64_t ghost_hits_f() const { return gh_f_; }
  uint32_t last_use_window(size_t item) const { return item < long_last_.size() ? long_last_[item] : 0u; }
  size_t n_items() const { return long_.size(); }

 private:
  struct Count {
    float v = 0;
    uint32_t w = 0;    // window of the last update
  };
  struct Conv {
    std::vector<Count> s;
    std::vector<uint32_t> last_use;   // window of the last counted use (+1; 0 = never)
    double share = 0;                 // EWMA of the conversation's row share
    double rows_now = 0;
  };
  double decayed(const Count& c, double d) const;
  void bump(Count& c, double d);
  UseParams p_;
  double ds_, dl_;                    // per-window decay factors
  uint64_t w_ = 0;
  std::vector<Count> long_;
  std::vector<uint32_t> long_last_;
  std::unordered_map<int, Conv> conv_;
  double alpha_;
  // ghosts: item -> {label (1 = recency, 2 = frequency), FIFO node iterator}
  struct GhostEntry {
    uint8_t label = 0;
    std::list<size_t>::iterator it;
  };
  std::list<size_t> ghost_fifo_;
  std::unordered_map<size_t, GhostEntry> ghost_;
  size_t ghost_cap_;
  uint64_t gh_r_ = 0, gh_f_ = 0;
};

struct RamClass {
  uint64_t bytes = 0;        // slot size of the class
  int n_slots = 0;
};

struct RamStats {
  uint64_t admitted = 0, demand = 0, refused = 0, evicted = 0, demand_no_room = 0;
  uint64_t guard_fallback = 0;  // make_free evictions of guarded residents (no other candidate was left)
  uint64_t recency_pin_held = 0;       // residents protected by VX_S5_RECENCY_PIN during make_free
  uint64_t recency_pin_deflected = 0;  // protected residents that would have been evicted by per_byte order
  uint64_t recency_pin_fallback = 0;   // protected residents evicted because un-pinned cand was not enough
};

class RamMarket final : public mem::Market {
 public:
  // n_items items, item_class(i) gives the class of item i; Item <-> index by index_of / item_of
  RamMarket(std::string name, std::vector<RamClass> classes, size_t n_items, std::function<int(size_t)> item_class,
            std::function<size_t(const mem::Item&)> index_of, std::function<mem::Item(size_t)> item_of);

  // ---- mem::Market -------------------------------------------------------------------------------------------------
  std::string name() const override { return name_; }
  mem::Tier tier() const override { return mem::Tier::Ram; }
  uint64_t capacity() const override { return cap_; }
  uint64_t used() const override { return used_; }
  bool bid(const mem::Bid& b) override;
  double rent() const override;
  mem::State state(const mem::Item& it) const override;
  mem::Acquire acquire(const mem::Item& it, uint32_t epoch, mem::Lease* out) override;
  void release(const mem::Lease& l) override;
  void release_epoch(uint32_t epoch) override;
  void moving(const mem::Item& it) override;
  void ready(const mem::Item& it, bool ok) override;
  bool evict(const mem::Item& it, mem::Tier to) override;

  // ---- tier protocol ---------------------------------------------------------------------------------------------
  bool bid_demand(size_t item, double value_us);        // free slot only; Reserved on success
  bool bid_keep(const mem::Bid& b, int keep_free);      // bid() that leaves at least keep_free slots of the class free
  void set_value(size_t item, double value_us) { val_[item] = (std::isfinite(value_us) && value_us >= 0.0) ? value_us : 0.0; }
  double value(size_t item) const { return val_[item]; }
  double per_byte(size_t item) const;
  // between windows: make at least `want[c]` slots of every class free by evicting the cheapest unleased residents;
  // the evicted items are appended to `out` (the caller takes them out of its tables)
  // Optional S4b MF-only temporary ranking; no stored value or eligibility is changed.
  struct CoreZeroStats {
    uint64_t classes = 0, eligible = 0, selected = 0, nonfinite = 0;
  };
  void make_free(const std::vector<int>& want, std::vector<size_t>* out,
                 const std::vector<uint8_t>* zero_core = nullptr, CoreZeroStats* core_stats = nullptr);
  void set_hysteresis(double h) { hyst_ = (std::isfinite(h) && h >= 0.0) ? std::min(h, 1e6) : 0.10; }
  // Admission guard (s3:tier_guard=N): a resident admitted within the last N windows is evicted by make_free()
  // only when no unguarded candidate remains, and is never evicted by bid_keep(), preventing newly fetched experts
  // with low single-touch history from thrashing out at the next window boundary.
  // set_tick(completed_windows) advances the clock at each window end; initial load-time residents are not guarded.
  void set_guard(int windows) { guard_ = windows > 0 ? static_cast<uint32_t>(windows) : 0u; }
  void set_recency_pin(int windows) { recency_pin_ = windows > 0 ? static_cast<uint32_t>(windows) : 0u; }
  uint32_t recency_pin() const { return recency_pin_; }
  void set_last_use(size_t item, uint32_t window) {
    if (s3_fifo_on_ && window > 0 && window != last_use_[item]) s3_fifo_.on_access(item, static_cast<int>(window));
    last_use_[item] = window;
  }
  bool s3_fifo_on() const { return s3_fifo_on_; }
  const S3FifoPolicy& s3_fifo() const { return s3_fifo_; }
  void set_tick(uint32_t completed_windows) { tick_ = completed_windows, ticking_ = true; }
  void clear_guard_history() {
    std::fill(admit_.begin(), admit_.end(), 0u);
    std::fill(last_use_.begin(), last_use_.end(), 0u);
  }
  bool guarded(size_t item) const {
    return guard_ && admit_[item] && tick_ + 1 >= admit_[item] && tick_ + 1 - admit_[item] <= guard_;
  }
  bool recency_pinned(size_t item) const {
    return recency_pin_ && last_use_[item] && tick_ + 1 >= last_use_[item] && tick_ + 1 - last_use_[item] <= recency_pin_;
  }
  int slot_of(size_t item) const { return slot_[item]; }
  int class_of_item(size_t item) const { return cls_of_(item); }
  bool resident(size_t item) const { return slot_[item] >= 0 && (st_[item] == mem::State::Ready); }
  bool placed(size_t item) const { return slot_[item] >= 0; }
  int free_slots(int c) const { return static_cast<int>(free_[static_cast<size_t>(c)].size()); }
  int n_classes() const { return static_cast<int>(cls_.size()); }
  const RamClass& cls(int c) const { return cls_[static_cast<size_t>(c)]; }
  size_t residents() const;
  // the cheapest per byte among unleased residents of class c (the rent of the class), -1 if none
  double class_rent(int c) const;
  // the same ignoring free slots (class_rent is 0 while one is free): what a bid_keep that leaves the free demand
  // reserve alone has to beat (s3:excl write-backs)
  double cheapest_resident(int c) const;
  const RamStats& stats() const { return stats_; }
  void on_evicted(std::function<void(size_t, bool)> f) { evicted_fn_ = std::move(f); }

 private:
  bool take_slot(size_t item, int slot);
  void drop(size_t item, bool record_ghost = true);   // resident -> Absent, slot to the free list
  std::string name_;
  std::vector<RamClass> cls_;
  std::function<int(size_t)> cls_of_;
  std::function<size_t(const mem::Item&)> index_of_;
  std::function<mem::Item(size_t)> item_of_;
  std::vector<std::vector<int>> owner_;          // class -> slot -> item (-1 free)
  std::vector<std::vector<uint32_t>> gen_;       // class -> slot -> generation
  std::vector<std::vector<int>> free_;           // class -> free slots (LIFO)
  std::vector<int> slot_;                        // item -> slot (-1)
  std::vector<mem::State> st_;
  std::vector<uint32_t> leases_;
  std::vector<double> val_;
  std::vector<uint32_t> admit_;                  // item -> 1-based window of its admission (0 = before the first window)
  std::vector<uint32_t> last_use_;               // item -> 1-based window of its last use (0 = never)
  uint32_t guard_ = 0, recency_pin_ = 0, tick_ = 0;
  bool ticking_ = false;
  std::unordered_map<uint32_t, std::vector<std::pair<size_t, uint32_t>>> epoch_leases_;
  uint64_t cap_ = 0, used_ = 0;
  double hyst_ = 0.10;
  RamStats stats_;
  std::function<void(size_t, bool)> evicted_fn_;
  S3FifoPolicy s3_fifo_;
  bool s3_fifo_on_ = false;
};

}  // namespace vx::tier
