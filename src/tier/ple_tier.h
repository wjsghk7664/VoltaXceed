#pragma once
// Per-layer embedding (PLE) SSD tier: serves PLE rows for each decode window via:
//  1. Optional flat pinned contiguous head/row partitions in RAM (zero hash overhead, 100% lock-free hit path,
//     bulk-loaded sequentially via O_DIRECT without polluting OS page cache), and
//  2. Asynchronous direct I/O through a compact flat open-addressed CLOCK row cache for unpinned rows, with
//     read-ahead as soon as the next token ID is known.
//  - Implements the same bit-exact gather() contract as mem::PleReader so the engine can substitute either reader
//    and share a single PleTier instance safely across all TP+EP ranks.
//  - prefetch(ids): skips pinned rows immediately and queues unpinned next-window PLE rows on the O_DIRECT SSD queue
//    (default QD 32, minimum 16) right after token commitment.
//  - Cache valuation: CLOCK replacement over fixed row_bytes slots indexed by a tombstone-free flat open-addressed
//    hash table (~2.5-3x lower metadata RAM than std::unordered_map, zero per-node heap allocations).
// Threads: gather() and prefetch() may be called safely from one or multiple TP+EP rank threads; pinned rows take a
// lock-free fast path, while unpinned rows serialize through mu_ and one internal thread collects completions.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "tier/ple_budget.h"
#include "tier/ssd_io.h"

namespace vx::tier {

class PleTier {
 public:
  struct Stats {
    uint64_t calls = 0, rows = 0, hits = 0, pinned_hits = 0, reads = 0, bytes_read = 0;
    uint64_t prefetched = 0, prefetch_hits = 0, waited = 0, cold = 0;  // rows read ahead / later used / still in flight / not asked
    double read_us = 0;   // time gather() waited for reads, summed
  };
  PleTier(const std::filesystem::path& file, uint64_t table_offset, uint64_t row_bytes, uint64_t n_rows,
          uint64_t cache_bytes, int qd = 32, std::vector<PinnedRange> pinned_ranges = {},
          bool use_budget_accounting = false);
  ~PleTier();
  PleTier(const PleTier&) = delete;
  PleTier& operator=(const PleTier&) = delete;

  void gather(const int64_t* ids, uint8_t* const* dst, int n);
  void prefetch(const int64_t* ids, int n);
  Stats stats() const;
  uint64_t cache_rows() const { return cap_; }
  uint64_t cache_bytes() const { return cap_ * row_bytes_; }
  uint64_t pinned_rows() const { return pinned_rows_; }
  uint64_t pinned_bytes() const { return pinned_bytes_; }
  int pinned_heads() const { return pinned_heads_; }
  uint64_t total_ram_bytes() const;
  int queue_depth() const { return q_ ? q_->depth() : 0; }
  double ssd_gbs() const;
  // the RAM market's view: value per byte of the cache's marginal slot (reuse rate of the coldest quarter x SSD time
  // of one read x exposure), us per byte and window
  double value_per_byte(double windows_per_s) const;

 private:
  struct PinnedSeg {
    uint64_t row_begin = 0;
    uint64_t row_end = 0;
    size_t byte_off = 0;
  };
  const uint8_t* pinned_ptr(int64_t row) const noexcept;
  void load_pinned_ranges();

  // Compact power-of-2 open-addressed linear-probing row map (tombstone-free Knuth backward-shift erase).
  static uint64_t hash_row(int64_t row) noexcept;
  bool ht_find(int64_t row, uint32_t& out_slot) const noexcept;
  void ht_insert(int64_t row, uint32_t slot) noexcept;
  void ht_erase(int64_t row) noexcept;

  void issue(int64_t row, bool demand, std::unique_lock<std::mutex>* lk = nullptr, bool allow_bg_submit = true);
  void collect(bool wait, bool allow_bg_submit = true);  // under mu_
  void insert(int64_t row, const uint8_t* src);
  void loop();

  uint64_t off_, row_bytes_, n_rows_, cap_, span_;
  std::unique_ptr<SsdQueue> q_;
  int file_ = 0;
  // Immutable flat pinned head/range storage (lock-free reads after construction).
  std::vector<PinnedSeg> pinned_segs_;
  std::vector<uint8_t> pinned_arena_;
  uint64_t min_pinned_row_ = 0, max_pinned_row_ = 0;
  uint64_t pinned_rows_ = 0, pinned_bytes_ = 0;
  int pinned_heads_ = 0;

  std::vector<uint8_t*> bounce_;
  std::vector<int> bfree_;
  std::unordered_map<int64_t, int> inflight_;   // row -> bounce
  std::vector<int64_t> bounce_row_;
  std::vector<int64_t> wanted_;                 // prefetch rows waiting for a bounce
  // Compact flat-hashed CLOCK row cache
  std::vector<int64_t> ht_key_;                 // -1 = empty
  std::vector<uint32_t> ht_val_;                // slot index in [0, cap_)
  uint64_t ht_mask_ = 0;
  std::vector<int64_t> slot_row_;
  std::vector<uint8_t> ref_, pre_;              // reference bit; 1 = arrived by prefetch, not used yet
  std::vector<uint8_t> arena_;
  uint64_t used_ = 0, hand_ = 0;
  Stats st_;
  std::atomic<uint64_t> fast_calls_{0};         // lock-free all-pinned gather calls
  std::atomic<uint64_t> fast_rows_{0};          // rows served lock-free from pinned_arena_
  uint64_t reuse_hits_ = 0, reuse_rows_ = 0;    // hits on rows read more than a window ago (the cache's reuse)
  std::unordered_map<int64_t, std::vector<uint8_t*>> direct_dst_;
  mutable std::mutex gather_mu_;  // serializes concurrent gather() calls while allowing mu_ release during IOCP waits
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::thread th_;
  uint32_t bg_waiters_ = 0;
  bool stop_ = false;
  bool fault_ = false;
};

}  // namespace vx::tier
