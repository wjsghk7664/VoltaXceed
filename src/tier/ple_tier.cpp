// S5 PLE tier, see ple_tier.h.
#include "tier/ple_tier.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <set>

#include "core/error.h"
#include "platform/platform.h"

namespace vx::tier {

uint64_t PleTier::hash_row(int64_t row) noexcept {
  uint64_t x = static_cast<uint64_t>(row);
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

bool PleTier::ht_find(int64_t row, uint32_t& out_slot) const noexcept {
  if (row < 0 || ht_key_.empty()) return false;
  size_t i = static_cast<size_t>(hash_row(row) & ht_mask_);
  for (;;) {
    const int64_t k = ht_key_[i];
    if (k < 0) return false;
    if (k == row) {
      out_slot = ht_val_[i];
      return true;
    }
    i = (i + 1) & static_cast<size_t>(ht_mask_);
  }
}

void PleTier::ht_insert(int64_t row, uint32_t slot) noexcept {
  if (ht_key_.empty()) return;
  size_t i = static_cast<size_t>(hash_row(row) & ht_mask_);
  for (;;) {
    const int64_t k = ht_key_[i];
    if (k < 0 || k == row) {
      ht_key_[i] = row;
      ht_val_[i] = slot;
      return;
    }
    i = (i + 1) & static_cast<size_t>(ht_mask_);
  }
}

void PleTier::ht_erase(int64_t row) noexcept {
  if (row < 0 || ht_key_.empty()) return;
  const size_t mask = static_cast<size_t>(ht_mask_);
  size_t i = static_cast<size_t>(hash_row(row) & ht_mask_);
  for (;;) {
    const int64_t k = ht_key_[i];
    if (k < 0) return;
    if (k == row) break;
    i = (i + 1) & mask;
  }
  // Knuth Algorithm R backward-shift deletion (zero tombstones).
  size_t hole = i;
  size_t j = (hole + 1) & mask;
  while (ht_key_[j] >= 0) {
    const size_t natural = static_cast<size_t>(hash_row(ht_key_[j]) & ht_mask_);
    if (((hole - natural) & mask) < ((j - natural) & mask)) {
      ht_key_[hole] = ht_key_[j];
      ht_val_[hole] = ht_val_[j];
      hole = j;
    }
    j = (j + 1) & mask;
  }
  ht_key_[hole] = -1;
}

const uint8_t* PleTier::pinned_ptr(int64_t row) const noexcept {
  if (pinned_segs_.empty() || row < 0) return nullptr;
  const uint64_t ur = static_cast<uint64_t>(row);
  if (ur < min_pinned_row_ || ur >= max_pinned_row_) return nullptr;
  for (const auto& seg : pinned_segs_) {
    if (ur < seg.row_begin) break;
    if (ur < seg.row_end) {
      return pinned_arena_.data() + seg.byte_off + static_cast<size_t>(ur - seg.row_begin) * static_cast<size_t>(row_bytes_);
    }
  }
  return nullptr;
}

void PleTier::load_pinned_ranges() {
  if (pinned_segs_.empty() || pinned_bytes_ == 0) return;
  pinned_arena_.resize(static_cast<size_t>(pinned_bytes_));
  constexpr uint64_t kChunkBytes = 2ULL << 20;  // 2 MiB aligned direct sequential chunks
  const int n_bufs = std::clamp(q_->depth() / 4, 1, 8);
  std::vector<uint8_t*> bulk_bufs;
  bulk_bufs.reserve(static_cast<size_t>(n_bufs));
  struct BulkGuard {
    std::vector<uint8_t*>& v;
    bool armed = true;
    ~BulkGuard() {
      if (!armed) return;
      for (uint8_t* p : v) platform::free_aligned_bytes(p);
      v.clear();
    }
  } guard{bulk_bufs};
  for (int i = 0; i < n_bufs; ++i) {
    bulk_bufs.push_back(static_cast<uint8_t*>(platform::aligned_bytes(kChunkBytes + kAlign, kAlign)));
  }
  struct BulkSlot {
    bool active = false;
    uint64_t page_off = 0;
    uint64_t copy_start = 0;  // absolute file offset to start copying from
    uint64_t copy_end = 0;    // absolute file offset (exclusive) to stop copying at
    size_t dst_off = 0;       // byte offset in pinned_arena_
  };
  std::vector<BulkSlot> slots(static_cast<size_t>(n_bufs));
  std::vector<int> free_slots;
  free_slots.reserve(static_cast<size_t>(n_bufs));
  for (int i = n_bufs - 1; i >= 0; --i) free_slots.push_back(i);
  int active_cnt = 0;

  auto drain_bulk = [&](bool wait) {
    std::vector<SsdDone> done;
    q_->poll(done, wait && active_cnt > 0);
    bool saw_err = false;
    int64_t err_res = 0;
    for (const SsdDone& d : done) {
      const int s = static_cast<int>(d.tag);
      BulkSlot& bs = slots[static_cast<size_t>(s)];
      const uint64_t need_bytes = bs.copy_end - bs.page_off;
      if (d.res < static_cast<int64_t>(need_bytes)) {
        if (!saw_err) {
          saw_err = true;
          err_res = d.res;
        }
      } else {
        const size_t src_skip = static_cast<size_t>(bs.copy_start - bs.page_off);
        const size_t copy_len = static_cast<size_t>(bs.copy_end - bs.copy_start);
        std::memcpy(pinned_arena_.data() + bs.dst_off, bulk_bufs[static_cast<size_t>(s)] + src_skip, copy_len);
      }
      bs.active = false;
      --active_cnt;
      free_slots.push_back(s);
    }
    if (saw_err) fail("PLE tier: short read while loading pinned RAM partition ({} bytes)", err_res);
  };

  try {
    for (const auto& seg : pinned_segs_) {
      const uint64_t seg_file_begin = off_ + seg.row_begin * row_bytes_;
      const uint64_t seg_file_end = off_ + seg.row_end * row_bytes_;
      uint64_t cur = seg_file_begin;
      while (cur < seg_file_end) {
        while (free_slots.empty()) drain_bulk(true);
        const int s = free_slots.back();
        free_slots.pop_back();
        const uint64_t p0 = align_down(cur);
        const uint64_t raw_end = std::min<uint64_t>(seg_file_end, p0 + kChunkBytes);
        const uint64_t aligned_end = align_up(raw_end);
        const uint64_t req_len = aligned_end - p0;
        SsdRead r;
        r.file = file_;
        r.off = p0;
        r.len = static_cast<uint32_t>(req_len);
        r.dst = bulk_bufs[static_cast<size_t>(s)];
        r.tag = static_cast<uint64_t>(s);
        r.grade = 2;
        BulkSlot& bs = slots[static_cast<size_t>(s)];
        bs.active = true;
        bs.page_off = p0;
        bs.copy_start = cur;
        bs.copy_end = raw_end;
        bs.dst_off = seg.byte_off + static_cast<size_t>(cur - seg_file_begin);
        q_->submit(r);
        ++active_cnt;
        cur = raw_end;
        drain_bulk(false);
      }
    }
    while (active_cnt > 0) drain_bulk(true);
  } catch (...) {
    // Drain all in-flight DMA before BulkGuard frees bulk_bufs; disarm if stuck to avoid freeing under active DMA.
    while (active_cnt > 0 && q_->in_flight() > 0) {
      const int before = q_->in_flight();
      try {
        drain_bulk(true);
      } catch (...) {
        if (q_->in_flight() >= before) {
          guard.armed = false;
          break;
        }
      }
    }
    if (active_cnt > 0 && q_->in_flight() > 0) guard.armed = false;
    throw;
  }
}

PleTier::PleTier(const std::filesystem::path& file, uint64_t table_offset, uint64_t row_bytes, uint64_t n_rows,
                 uint64_t cache_bytes, int qd, std::vector<PinnedRange> pinned_ranges, bool use_budget_accounting)
    : off_(table_offset),
      row_bytes_(row_bytes),
      n_rows_(n_rows),
      cap_(row_bytes ? (use_budget_accounting ? ple_clock_slots_for_budget(cache_bytes, row_bytes) : (cache_bytes / row_bytes)) : 0) {
  if (!row_bytes_) fail("PLE tier: row size 0");
  if (n_rows_ > std::numeric_limits<uint64_t>::max() / row_bytes_)
    fail("PLE tier: table size overflow");
  const uint64_t table_bytes = n_rows_ * row_bytes_;
  if (off_ > std::numeric_limits<uint64_t>::max() - table_bytes)
    fail("PLE tier: table offset overflow");
  if (cap_ > std::numeric_limits<size_t>::max() / row_bytes_)
    fail("PLE tier: cache size overflow");
  if (cap_ > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
    fail("PLE tier: cache row capacity {} exceeds 32-bit slot index limit", cap_);

  // Validate, sort, and merge pinned ranges before opening I/O.
  if (!pinned_ranges.empty()) {
    std::set<int> distinct_heads;
    std::vector<std::pair<uint64_t, uint64_t>> intervals;
    intervals.reserve(pinned_ranges.size());
    for (const auto& pr : pinned_ranges) {
      if (pr.row_count == 0) continue;
      if (pr.row_begin >= n_rows_ || pr.row_count > n_rows_ - pr.row_begin)
        fail("PLE tier: pinned range [{}, +{}) outside table ({} rows)", pr.row_begin, pr.row_count, n_rows_);
      intervals.emplace_back(pr.row_begin, pr.row_begin + pr.row_count);
      if (pr.head_index >= 0) distinct_heads.insert(pr.head_index);
    }
    std::sort(intervals.begin(), intervals.end());
    size_t byte_off = 0;
    for (const auto& [b, e] : intervals) {
      if (!pinned_segs_.empty() && b <= pinned_segs_.back().row_end) {
        if (e > pinned_segs_.back().row_end) {
          const uint64_t extra = e - pinned_segs_.back().row_end;
          if (extra > (std::numeric_limits<size_t>::max() - byte_off) / row_bytes_)
            fail("PLE tier: pinned partition size overflow");
          pinned_segs_.back().row_end = e;
          pinned_rows_ += extra;
          byte_off += static_cast<size_t>(extra * row_bytes_);
        }
      } else {
        const uint64_t cnt = e - b;
        if (cnt > (std::numeric_limits<size_t>::max() - byte_off) / row_bytes_)
          fail("PLE tier: pinned partition size overflow");
        pinned_segs_.push_back(PinnedSeg{b, e, byte_off});
        pinned_rows_ += cnt;
        byte_off += static_cast<size_t>(cnt * row_bytes_);
      }
    }
    pinned_bytes_ = static_cast<uint64_t>(byte_off);
    pinned_heads_ = !distinct_heads.empty() ? static_cast<int>(distinct_heads.size())
                                            : static_cast<int>(pinned_segs_.size());
    if (!pinned_segs_.empty()) {
      min_pinned_row_ = pinned_segs_.front().row_begin;
      max_pinned_row_ = pinned_segs_.back().row_end;
    }
  }

  q_ = std::make_unique<SsdQueue>(std::max(16, qd));
  file_ = q_->open(file);
  if (off_ + table_bytes > q_->file_size(file_)) fail("PLE tier: table beyond the file");

  // Bulk-load pinned flat partitions sequentially before starting the background async thread.
  if (pinned_bytes_ > 0) load_pinned_ranges();

  span_ = align_up(row_bytes_) + kAlign;  // a row starting anywhere spans at most this many bytes of pages
  struct BounceGuard {
    std::vector<uint8_t*>& v;
    bool armed = true;
    ~BounceGuard() {
      if (!armed) return;
      for (uint8_t* b : v) platform::free_aligned_bytes(b);
      v.clear();
    }
  } bg{bounce_};
  for (int b = 0; b < q_->depth(); ++b) {
    bounce_.push_back(static_cast<uint8_t*>(platform::aligned_bytes(span_, kAlign)));
    bfree_.push_back(b);
  }
  bounce_row_.assign(bounce_.size(), -1);
  arena_.resize(static_cast<size_t>(cap_ * row_bytes_));
  slot_row_.assign(static_cast<size_t>(cap_), -1);
  ref_.assign(static_cast<size_t>(cap_), 0);
  pre_.assign(static_cast<size_t>(cap_), 0);
  if (cap_ > 0) {
    const uint64_t ht_cap = ple_hash_capacity(cap_);
    if (ht_cap == 0 || ht_cap > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(int64_t)))
      fail("PLE tier: hash table size overflow");
    ht_key_.assign(static_cast<size_t>(ht_cap), -1);
    ht_val_.assign(static_cast<size_t>(ht_cap), 0);
    ht_mask_ = ht_cap - 1ULL;
  }
  th_ = std::thread([this] { loop(); });
  bg.armed = false;
}

PleTier::~PleTier() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  th_.join();
  std::lock_guard<std::mutex> g(mu_);
  wanted_.clear();
  bool drained_ok = true;
  while (!inflight_.empty() && q_->in_flight() > 0) {
    const int before = q_->in_flight();
    try {
      collect(true);  // drain in-flight reads before freeing bounce buffers
    } catch (...) {
      // collect() already erased a failed entry when a completion was drained; if the
      // queue made no progress, stop spinning and avoid freeing bounce buffers under DMA.
      if (q_->in_flight() >= before) {
        drained_ok = false;
        break;
      }
    }
  }
  inflight_.clear();
  if (drained_ok) {
    for (uint8_t* b : bounce_) platform::free_aligned_bytes(b);
  }
}

PleTier::Stats PleTier::stats() const {
  std::lock_guard<std::mutex> g(mu_);
  Stats s = st_;
  const uint64_t fc = fast_calls_.load(std::memory_order_relaxed);
  const uint64_t fr = fast_rows_.load(std::memory_order_relaxed);
  s.calls += fc;
  s.rows += fr;
  s.hits += fr;
  s.pinned_hits += fr;
  return s;
}

uint64_t PleTier::total_ram_bytes() const {
  return pinned_bytes_ + ple_clock_total_ram_bytes(cap_, row_bytes_);
}

double PleTier::ssd_gbs() const {
  std::lock_guard<std::mutex> g(mu_);
  return q_->meter().service_gbs();
}

void PleTier::issue(int64_t row, bool demand, std::unique_lock<std::mutex>* lk, bool allow_bg_submit) {
  if (row < 0 || static_cast<uint64_t>(row) >= n_rows_) fail("PLE tier: row {} outside the table ({} rows)", row, n_rows_);
  if (pinned_ptr(row) != nullptr) return;
  uint32_t existing_slot = 0;
  if (ht_find(row, existing_slot) || inflight_.count(row)) return;
  if (bfree_.empty()) {
    if (!demand) {
      wanted_.push_back(row);
      return;
    }
    while (bfree_.empty()) {
      if (fault_) fail("PLE tier: background IO fault");
      if (!allow_bg_submit && q_->in_flight() == 0 && (q_->has_bg_queued() || !wanted_.empty()) && lk != nullptr) {
        ++bg_waiters_;
        cv_.notify_all();
        cv_.wait(*lk, [&] {
          return stop_ || fault_ || q_->in_flight() > 0 || (!q_->has_bg_queued() && wanted_.empty());
        });
        --bg_waiters_;
        continue;
      }
      collect(true, allow_bg_submit);
    }
    if (ht_find(row, existing_slot) || inflight_.count(row)) return;
  }
  const int b = bfree_.back();
  bfree_.pop_back();
  const uint64_t at = off_ + static_cast<uint64_t>(row) * row_bytes_;
  const uint64_t page = align_down(at);
  SsdRead r;
  r.file = file_;
  r.off = page;
  r.len = static_cast<uint32_t>(std::min<uint64_t>(span_, align_up(at + row_bytes_) - page));
  r.dst = bounce_[static_cast<size_t>(b)];
  r.tag = static_cast<uint64_t>(b);
  r.grade = demand ? 0 : 2;
  q_->submit(r);
  inflight_[row] = b;
  bounce_row_[static_cast<size_t>(b)] = row;
  ++st_.reads;
  st_.bytes_read += r.len;
  if (!demand) ++st_.prefetched;
}

void PleTier::insert(int64_t row, const uint8_t* src) {
  if (!cap_) return;
  uint32_t existing = 0;
  if (ht_find(row, existing)) {
    ref_[existing] = 1;
    std::memcpy(arena_.data() + static_cast<uint64_t>(existing) * row_bytes_, src, row_bytes_);
    return;
  }
  uint64_t s;
  if (used_ < cap_) {
    s = used_++;
  } else {  // CLOCK: the first slot whose reference bit is clear, clearing bits on the way
    while (ref_[hand_]) ref_[hand_] = 0, hand_ = (hand_ + 1) % cap_;
    s = hand_;
    hand_ = (hand_ + 1) % cap_;
    ht_erase(slot_row_[s]);
  }
  slot_row_[s] = row;
  ref_[s] = 1;
  pre_[s] = 1;
  ht_insert(row, static_cast<uint32_t>(s));
  std::memcpy(arena_.data() + s * row_bytes_, src, row_bytes_);
}

void PleTier::collect(bool wait, bool allow_bg_submit) {
  std::vector<SsdDone> done;
  q_->poll(done, wait && !inflight_.empty(), allow_bg_submit);
  bool saw_err = false;
  int64_t err_row = -1;
  int64_t err_res = 0;
  for (const SsdDone& d : done) {
    const int b = static_cast<int>(d.tag);
    const int64_t row = bounce_row_[static_cast<size_t>(b)];
    const uint64_t at = off_ + static_cast<uint64_t>(row) * row_bytes_;
    const uint64_t page = align_down(at);
    if (d.res < static_cast<int64_t>(at - page + row_bytes_)) {
      inflight_.erase(row);
      bounce_row_[static_cast<size_t>(b)] = -1;
      bfree_.push_back(b);
      fault_ = true;
      if (!saw_err) {
        saw_err = true;
        err_row = row;
        err_res = d.res;
      }
      continue;
    }
    const uint8_t* row_ptr = bounce_[static_cast<size_t>(b)] + (at - page);
    insert(row, row_ptr);
    if (auto dit = direct_dst_.find(row); dit != direct_dst_.end()) {
      for (uint8_t* p : dit->second) std::memcpy(p, row_ptr, row_bytes_);
      direct_dst_.erase(dit);
      uint32_t wslot = 0;
      if (ht_find(row, wslot)) {
        ref_[wslot] = 1;
        pre_[wslot] = 0;
      }
    }
    inflight_.erase(row);
    bounce_row_[static_cast<size_t>(b)] = -1;
    bfree_.push_back(b);
  }
  if (saw_err) fail("PLE tier: short read of row {} ({} bytes)", err_row, err_res);
  // prefetch rows waiting for a bounce (only on threads allowed to submit background OS reads)
  if (allow_bg_submit) {
    while (!wanted_.empty() && !bfree_.empty()) {
      const int64_t r = wanted_.back();
      wanted_.pop_back();
      issue(r, false, nullptr, true);
    }
  }
}

void PleTier::prefetch(const int64_t* ids, int n) {
  if (n <= 0) return;
  for (int i = 0; i < n; ++i) {
    if (ids[i] < 0 || static_cast<uint64_t>(ids[i]) >= n_rows_)
      fail("PLE tier: row {} outside the table ({} rows)", ids[i], n_rows_);
  }
  if (!pinned_segs_.empty()) {
    // Fast lock-free filter so pinned rows never contend on mu_ or touch SsdQueue.
    bool any_unpinned = false;
    for (int i = 0; i < n; ++i) {
      if (pinned_ptr(ids[i]) == nullptr) {
        any_unpinned = true;
        break;
      }
    }
    if (!any_unpinned) return;
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    if (fault_) fail("PLE tier: background IO fault");
    const bool allow_bg = !q_->bg_submit_requires_owner_thread();
    for (int i = 0; i < n; ++i) issue(ids[i], false, nullptr, allow_bg);
    collect(false, allow_bg);  // pushes submissions to the device (or defers bg submit to loop() on Win IOCP)
  }
  cv_.notify_one();
}

void PleTier::gather(const int64_t* ids, uint8_t* const* dst, int n) {
  if (n <= 0) return;
  for (int i = 0; i < n; ++i) {
    const int64_t id = ids[i];
    if (id < 0 || static_cast<uint64_t>(id) >= n_rows_)
      fail("PLE tier: row {} outside the table ({} rows)", id, n_rows_);
  }
  // Lock-free fast path for pinned contiguous head/range partitions.
  std::vector<int> unpinned;
  uint64_t pinned_now = 0;
  if (!pinned_segs_.empty()) {
    unpinned.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      const int64_t id = ids[i];
      if (const uint8_t* p = pinned_ptr(id)) {
        std::memcpy(dst[i], p, row_bytes_);
        ++pinned_now;
      } else {
        unpinned.push_back(i);
      }
    }
    if (unpinned.empty()) {
      fast_calls_.fetch_add(1ULL, std::memory_order_relaxed);
      fast_rows_.fetch_add(pinned_now, std::memory_order_relaxed);
      return;
    }
  }

  // Serialize concurrent unpinned gather() callers across TP+EP shared ranks so releasing mu_
  // during Windows IOCP bg_waiters_ waits never interleaves another rank's direct_dst_/collect().
  std::lock_guard<std::mutex> gather_lk(gather_mu_);
  std::unique_lock<std::mutex> lk(mu_);
  if (fault_) fail("PLE tier: background IO fault");
  ++st_.calls;
  st_.rows += static_cast<uint64_t>(n);
  st_.hits += pinned_now;
  st_.pinned_hits += pinned_now;
  const uint64_t unpinned_cnt = pinned_segs_.empty() ? static_cast<uint64_t>(n) : static_cast<uint64_t>(unpinned.size());
  const bool allow_bg = !q_->bg_submit_requires_owner_thread();
  bool notify_bg = false;
  try {
    collect(false, allow_bg);
    auto handle_idx = [&](int i) {
      const int64_t row = ids[i];
      uint32_t slot = 0;
      if (ht_find(row, slot)) {
        std::memcpy(dst[i], arena_.data() + static_cast<uint64_t>(slot) * row_bytes_, row_bytes_);
        ref_[slot] = 1;
        ++st_.hits;
        if (pre_[slot]) ++st_.prefetch_hits, pre_[slot] = 0;
        else ++reuse_hits_;
        return;
      }
      auto& waiters = direct_dst_[row];
      const bool already_waiting = !waiters.empty();
      waiters.push_back(dst[i]);
      if (!already_waiting) {
        if (inflight_.count(row)) ++st_.waited;
        else ++st_.cold, issue(row, true, &lk, allow_bg);
      }
    };
    if (pinned_segs_.empty()) {
      for (int i = 0; i < n; ++i) handle_idx(i);
    } else {
      for (int idx : unpinned) handle_idx(idx);
    }
    if (!direct_dst_.empty()) {
      const uint64_t t0 = platform::now_ns();
      while (!direct_dst_.empty()) {
        if (fault_) fail("PLE tier: background IO fault");
        if (!allow_bg && q_->in_flight() == 0 && (q_->has_bg_queued() || !wanted_.empty())) {
          ++bg_waiters_;
          cv_.notify_all();
          cv_.wait(lk, [&] {
            return stop_ || fault_ || q_->in_flight() > 0 || (!q_->has_bg_queued() && wanted_.empty());
          });
          --bg_waiters_;
          continue;
        }
        collect(true, allow_bg);
      }
      st_.read_us += static_cast<double>(platform::now_ns() - t0) * 1e-3;
    }
    notify_bg = !allow_bg && (!wanted_.empty() || q_->has_bg_queued());
  } catch (...) {
    direct_dst_.clear();
    fault_ = true;
    throw;
  }
  reuse_rows_ += unpinned_cnt;
  lk.unlock();
  if (notify_bg) cv_.notify_one();
}

void PleTier::loop() {
  std::unique_lock<std::mutex> lk(mu_);
  while (!stop_) {
    if (inflight_.empty() && wanted_.empty() && !q_->has_bg_queued()) {
      cv_.wait_for(lk, std::chrono::milliseconds(20));
      continue;
    }
    try {
      collect(false, true);
    } catch (...) {
      fault_ = true;
      cv_.notify_all();
      break;
    }
    const bool wake_waiters = (bg_waiters_ > 0);
    if (wake_waiters) cv_.notify_all();
    const bool more_work = q_->has_bg_queued() || !wanted_.empty();
    lk.unlock();
    if (!wake_waiters && !more_work) {
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    } else {
      std::this_thread::yield();
    }
    lk.lock();
  }
}

double PleTier::value_per_byte(double windows_per_s) const {
  std::lock_guard<std::mutex> g(mu_);
  if (!reuse_rows_ || windows_per_s <= 0) return 0.0;
  const double reuse = static_cast<double>(reuse_hits_) / static_cast<double>(reuse_rows_);  // rows served from earlier windows
  const double exposure = st_.rows ? static_cast<double>(st_.waited + st_.cold) / static_cast<double>(st_.rows) : 1.0;
  const double t_us = static_cast<double>(kAlign) / (std::max(0.01, q_->meter().service_gbs()) * 1e3) + 100.0;
  // per window: rows of the window x reuse share x saved read time x exposure, spread over the cache's bytes
  const double rows_per_window = st_.calls ? static_cast<double>(st_.rows) / static_cast<double>(st_.calls) : 0.0;
  return cap_ ? rows_per_window * reuse * t_us * exposure / static_cast<double>(cap_ * row_bytes_) : 0.0;
}

}  // namespace vx::tier
