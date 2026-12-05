// S5 PLE tier, see ple_tier.h.
#include "tier/ple_tier.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>

#include "core/error.h"
#include "platform/platform.h"

namespace vx::tier {

PleTier::PleTier(const std::filesystem::path& file, uint64_t table_offset, uint64_t row_bytes, uint64_t n_rows, uint64_t cache_bytes, int qd)
    : off_(table_offset), row_bytes_(row_bytes), n_rows_(n_rows), cap_(row_bytes ? cache_bytes / row_bytes : 0) {
  if (!row_bytes_) fail("PLE tier: row size 0");
  if (n_rows_ > std::numeric_limits<uint64_t>::max() / row_bytes_)
    fail("PLE tier: table size overflow");
  const uint64_t table_bytes = n_rows_ * row_bytes_;
  if (off_ > std::numeric_limits<uint64_t>::max() - table_bytes)
    fail("PLE tier: table offset overflow");
  if (cap_ > std::numeric_limits<size_t>::max() / row_bytes_)
    fail("PLE tier: cache size overflow");
  q_ = std::make_unique<SsdQueue>(std::max(16, qd));
  file_ = q_->open(file);
  if (off_ + table_bytes > q_->file_size(file_)) fail("PLE tier: table beyond the file");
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
  where_.reserve(static_cast<size_t>(cap_));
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

double PleTier::ssd_gbs() const {
  std::lock_guard<std::mutex> g(mu_);
  return q_->meter().service_gbs();
}

void PleTier::issue(int64_t row, bool demand) {
  if (row < 0 || static_cast<uint64_t>(row) >= n_rows_) fail("PLE tier: row {} outside the table ({} rows)", row, n_rows_);
  if (where_.count(row) || inflight_.count(row)) return;
  if (bfree_.empty()) {
    if (!demand) {
      wanted_.push_back(row);
      return;
    }
    while (bfree_.empty()) collect(true);
    if (where_.count(row) || inflight_.count(row)) return;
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
  uint64_t s;
  if (used_ < cap_) {
    s = used_++;
  } else {  // CLOCK: the first slot whose reference bit is clear, clearing bits on the way
    while (ref_[hand_]) ref_[hand_] = 0, hand_ = (hand_ + 1) % cap_;
    s = hand_;
    hand_ = (hand_ + 1) % cap_;
    where_.erase(slot_row_[s]);
  }
  slot_row_[s] = row;
  ref_[s] = 1;
  pre_[s] = 1;
  where_[row] = static_cast<uint32_t>(s);
  std::memcpy(arena_.data() + s * row_bytes_, src, row_bytes_);
}

void PleTier::collect(bool wait) {
  std::vector<SsdDone> done;
  q_->poll(done, wait && !inflight_.empty());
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
      if (auto wit = where_.find(row); wit != where_.end()) {
        ref_[wit->second] = 1;
        pre_[wit->second] = 0;
      }
    }
    inflight_.erase(row);
    bounce_row_[static_cast<size_t>(b)] = -1;
    bfree_.push_back(b);
  }
  if (saw_err) fail("PLE tier: short read of row {} ({} bytes)", err_row, err_res);
  // prefetch rows waiting for a bounce
  while (!wanted_.empty() && !bfree_.empty()) {
    const int64_t r = wanted_.back();
    wanted_.pop_back();
    issue(r, false);
  }
}

void PleTier::prefetch(const int64_t* ids, int n) {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (fault_) fail("PLE tier: background IO fault");
    for (int i = 0; i < n; ++i) issue(ids[i], false);
    collect(false);  // pushes the submissions to the device
  }
  cv_.notify_one();
}

void PleTier::gather(const int64_t* ids, uint8_t* const* dst, int n) {
  std::unique_lock<std::mutex> lk(mu_);
  if (fault_) fail("PLE tier: background IO fault");
  if (n <= 0) return;
  ++st_.calls;
  st_.rows += static_cast<uint64_t>(n);
  try {
    collect(false);
    for (int i = 0; i < n; ++i) {
      const auto it = where_.find(ids[i]);
      if (it != where_.end()) {
        std::memcpy(dst[i], arena_.data() + static_cast<uint64_t>(it->second) * row_bytes_, row_bytes_);
        ref_[it->second] = 1;
        ++st_.hits;
        if (pre_[it->second]) ++st_.prefetch_hits, pre_[it->second] = 0;
        else ++reuse_hits_;
        continue;
      }
      auto& waiters = direct_dst_[ids[i]];
      const bool already_waiting = !waiters.empty();
      waiters.push_back(dst[i]);
      if (!already_waiting) {
        if (inflight_.count(ids[i])) ++st_.waited;
        else ++st_.cold, issue(ids[i], true);
      }
    }
    if (!direct_dst_.empty()) {
      const uint64_t t0 = platform::now_ns();
      while (!direct_dst_.empty()) {
        if (fault_) fail("PLE tier: background IO fault");
        collect(true);
      }
      st_.read_us += static_cast<double>(platform::now_ns() - t0) * 1e-3;
    }
  } catch (...) {
    direct_dst_.clear();
    fault_ = true;
    throw;
  }
  reuse_rows_ += static_cast<uint64_t>(n);
}

void PleTier::loop() {
  std::unique_lock<std::mutex> lk(mu_);
  while (!stop_) {
    if (inflight_.empty() && wanted_.empty()) {
      cv_.wait_for(lk, std::chrono::milliseconds(20));
      continue;
    }
    try {
      collect(false);
    } catch (...) {
      fault_ = true;
      cv_.notify_all();
      break;
    }
    lk.unlock();
    std::this_thread::sleep_for(std::chrono::microseconds(20));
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
