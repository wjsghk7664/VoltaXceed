#pragma once
// Per-layer embedding (PLE) SSD tier: serves PLE rows for each decode window via direct I/O through a CLOCK row cache
// whose slots participate in the RAM market (mem::ItemKind::PlePage), with asynchronous read-ahead as soon as the next
// token ID is known.
//  - Implements the same bit-exact gather() contract as mem::PleReader so the engine can substitute either reader.
//  - prefetch(ids): queues next-window PLE rows on the O_DIRECT SSD queue (QD >= 16) right after token commitment
//    (the root row after verification/acceptance, and draft rows after each draft step). gather() copies hits from the
//    cache, awaits in-flight prefetches, and issues synchronous demand reads for any unprefetched misses.
//  - Cache valuation: CLOCK replacement over fixed row_bytes slots. Each slot's marginal RAM value equals
//    P(reuse within horizon) * (4 KiB SSD read service time) * critical-path exposure; when read-ahead hides latency,
//    exposure approaches zero so the cache retains only active conversation working-set rows while releasing remaining
//    host RAM to experts. value_per_byte() reports the current marginal value.
// Threads: gather() and prefetch() from the engine's window thread; one internal thread collects completions while
// reads are in flight.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "tier/ssd_io.h"

namespace vx::tier {

class PleTier {
 public:
  struct Stats {
    uint64_t calls = 0, rows = 0, hits = 0, reads = 0, bytes_read = 0;
    uint64_t prefetched = 0, prefetch_hits = 0, waited = 0, cold = 0;  // rows read ahead / later used / still in flight / not asked
    double read_us = 0;   // time gather() waited for reads, summed
  };
  PleTier(const std::filesystem::path& file, uint64_t table_offset, uint64_t row_bytes, uint64_t n_rows, uint64_t cache_bytes, int qd = 32);
  ~PleTier();
  PleTier(const PleTier&) = delete;
  PleTier& operator=(const PleTier&) = delete;

  void gather(const int64_t* ids, uint8_t* const* dst, int n);
  void prefetch(const int64_t* ids, int n);
  Stats stats() const {
    std::lock_guard<std::mutex> g(mu_);
    return st_;
  }
  uint64_t cache_rows() const { return cap_; }
  uint64_t cache_bytes() const { return cap_ * row_bytes_; }
  double ssd_gbs() const;
  // the RAM market's view: value per byte of the cache's marginal slot (reuse rate of the coldest quarter x SSD time
  // of one read x exposure), us per byte and window
  double value_per_byte(double windows_per_s) const;

 private:
  struct Flight {
    int64_t row;
    int bounce;
    bool demand;
  };
  void issue(int64_t row, bool demand);
  void collect(bool wait);           // under mu_
  void insert(int64_t row, const uint8_t* src);
  void loop();
  uint64_t off_, row_bytes_, n_rows_, cap_, span_;
  std::unique_ptr<SsdQueue> q_;
  int file_ = 0;
  std::vector<uint8_t*> bounce_;
  std::vector<int> bfree_;
  std::unordered_map<int64_t, int> inflight_;   // row -> bounce
  std::vector<int64_t> bounce_row_;
  std::vector<int64_t> wanted_;                 // prefetch rows waiting for a bounce
  // CLOCK row cache
  std::unordered_map<int64_t, uint32_t> where_;
  std::vector<int64_t> slot_row_;
  std::vector<uint8_t> ref_, pre_;              // reference bit; 1 = arrived by prefetch, not used yet
  std::vector<uint8_t> arena_;
  uint64_t used_ = 0, hand_ = 0;
  Stats st_;
  uint64_t reuse_hits_ = 0, reuse_rows_ = 0;    // hits on rows read more than a window ago (the cache's reuse)
  std::unordered_map<int64_t, std::vector<uint8_t*>> direct_dst_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::thread th_;
  bool stop_ = false;
  bool fault_ = false;
};

}  // namespace vx::tier
