#pragma once
// Conservative P1 replacement set: Ready VRAM table entries after victim selection.
// Newly landed entries are excluded until the next leased window. S3 only; tier P1 is rejected.
#include <cstddef>
#include <stdexcept>
#include <vector>
#include "offload/market_dyn.h"

namespace vx::offload {
class P1WindowLease {
 public:
  P1WindowLease() = default;
  P1WindowLease(const P1WindowLease&) = delete;
  P1WindowLease& operator=(const P1WindowLease&) = delete;
  void acquire_ready(MovingMarket& market, uint32_t epoch, int layers, int experts) {
    if (active_) throw std::logic_error("P1 lease: previous window not drained");
    if (layers <= 0 || experts <= 0) throw std::invalid_argument("P1 lease: invalid shape");
    // Allocate before any acquire: push_back cannot throw after a lease was taken.
    const size_t cells = static_cast<size_t>(layers) * static_cast<size_t>(experts);
    leases_.reserve(cells);
    pointers_.assign(cells, 0);
    market_ = &market; epoch_ = epoch;
    try {
      for (int l = 0; l < layers; ++l) for (int e = 0; e < experts; ++e) {
        if (!market.resident(l, e)) continue;  // excludes this window's victims
        mem::Lease lease;
        if (market.acquire({mem::ItemKind::Expert, l, e}, epoch, &lease) != mem::Acquire::Ok)
          throw std::logic_error("P1 lease: Ready table entry could not be acquired");
        leases_.push_back(lease);
        pointers_[static_cast<size_t>(l) * static_cast<size_t>(experts) + static_cast<size_t>(e)] = market.ptr(l, e);
      }
    } catch (...) {
      // No GPU work has been submitted yet.
      for (const auto& lease : leases_) market.release(lease);
      leases_.clear(); pointers_.clear(); market_ = nullptr;
      throw;
    }
    active_ = true;
  }
  void finish(uint32_t epoch, bool gpu_and_side_drained) {
    if (!active_ || epoch != epoch_ || !gpu_and_side_drained)
      throw std::logic_error("P1 lease: release requires matching epoch and completed GPU/side streams");
    if (!market_->release_ready_leases(epoch_, leases_))
      throw std::logic_error("P1 lease: owned receipt identity/count changed; no partial release");
    leases_.clear(); pointers_.clear(); market_ = nullptr; active_ = false;
  }
  bool active() const { return active_; }
  uint32_t epoch() const { return epoch_; }
  size_t count() const { return leases_.size(); }
  const std::vector<uint64_t>& pointers() const { return pointers_; }
  // No implicit destructor release: cancellation/unload must drain and call finish.
  // The containing stage must remain alive while active(), including its market.
 private:
  MovingMarket* market_ = nullptr;
  uint32_t epoch_ = 0;
  bool active_ = false;
  std::vector<mem::Lease> leases_;
  std::vector<uint64_t> pointers_;
};
}  // namespace vx::offload
