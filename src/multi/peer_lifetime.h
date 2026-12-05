#pragma once
// Serialized control owner, lane 0. A binding retains both endpoint records.
// Closing seals the connected pipeline before polling; successful stream query
// after that seal is a stable watermark for every earlier PP submission.
// The adapter queries every stream that submitted/captured S7 PP work. This
// never substitutes for the CPU/SSD/MTP or other owners' non-PP work drains.
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "exec/layer_drain.h"

namespace vx::multi {

struct PeerIdentity {
  uint64_t engine = 0;
  uint64_t generation = 0;
  uint32_t lane = 0;
};

inline bool same_peer(PeerIdentity a, PeerIdentity b) {
  return a.engine == b.engine && a.generation == b.generation && a.lane == b.lane;
}

class PeerBinding;

class PeerLifetime {
 public:
  using Poll = std::function<exec::DrainState()>;
  PeerLifetime(PeerIdentity id, std::function<void()> seal, Poll query)
      : id_(id), seal_(std::move(seal)), query_(std::move(query)) {
    if (!id.engine || !id.generation || id.lane != 0 || !seal_ || !query_)
      throw std::invalid_argument("s7: invalid peer lifetime or unsupported lane");
  }
  PeerIdentity identity() const { return id_; }
  bool accepts_work() const { return !closing_ && !failed_ && !released_; }
  bool released() const { return released_; }
  void require_submission() const;
  void begin_close();
  exec::DrainState drain();
  void release();

 private:
  friend class PeerBinding;
  exec::DrainState own_drain();
  const PeerIdentity id_;
  std::function<void()> seal_;
  Poll query_;
  std::vector<std::weak_ptr<PeerBinding>> bindings_;
  bool closing_ = false, quiet_ = false, failed_ = false, released_ = false;
};

class PeerBinding {
 public:
  static std::shared_ptr<PeerBinding> bind(const std::shared_ptr<PeerLifetime>& from,
                                         const std::shared_ptr<PeerLifetime>& to) {
    if (!from || !to || !from->accepts_work() || !to->accepts_work() ||
        from->id_.engine == to->id_.engine)
      throw std::logic_error("s7: invalid, duplicate-engine, or closing peer bind");
    auto edge = std::shared_ptr<PeerBinding>(new PeerBinding(from, to));
    from->bindings_.push_back(edge);
    try { to->bindings_.push_back(edge); }
    catch (...) { from->bindings_.pop_back(); throw; }
    return edge;
  }
  void publish() {
    if (published_ || !from_->accepts_work() || !to_->accepts_work())
      throw std::logic_error("s7: duplicate or closing peer publication");
    published_ = true;
  }
  bool published() const { return published_; }
  PeerLifetime& other(const PeerLifetime& endpoint) const {
    if (same_peer(endpoint.identity(), from_id_) && &endpoint == from_.get()) return *to_;
    if (same_peer(endpoint.identity(), to_id_) && &endpoint == to_.get()) return *from_;
    throw std::logic_error("s7: stale peer binding identity");
  }

 private:
  PeerBinding(std::shared_ptr<PeerLifetime> from, std::shared_ptr<PeerLifetime> to)
      : from_(std::move(from)), to_(std::move(to)), from_id_(from_->identity()), to_id_(to_->identity()) {}
  std::shared_ptr<PeerLifetime> from_, to_;  // record stays valid after one Stage is freed
  const PeerIdentity from_id_, to_id_;
  bool published_ = false;
};

inline void PeerLifetime::require_submission() const {
  if (!accepts_work()) throw std::logic_error("s7: peer is closing");
  for (const auto& weak : bindings_) {
    const auto edge = weak.lock();
    if (!edge || !edge->published() || !edge->other(*this).accepts_work())
      throw std::logic_error("s7: unpublished, stale, or closing peer edge");
  }
}

inline void PeerLifetime::begin_close() {
  if (closing_) return;  // break recursion before calling the engine's seal
  closing_ = true;
  std::exception_ptr error;
  try { seal_(); } catch (...) { error = std::current_exception(); }
  // Begin every connected endpoint even if a different owner failed to seal.
  // No query/wait/worker stop is permitted in these callbacks.
  for (const auto& weak : bindings_) {
    try {
      const auto edge = weak.lock();
      if (!edge) throw std::logic_error("s7: lost binding before close");
      edge->other(*this).begin_close();
    } catch (...) { if (!error) error = std::current_exception(); }
  }
  if (error) { failed_ = true; std::rethrow_exception(error); }
}

inline exec::DrainState PeerLifetime::own_drain() {
  using exec::DrainState;
  if (failed_) return DrainState::Failed;
  if (released_ || quiet_) return DrainState::Complete;
  if (!closing_) return DrainState::Missing;
  DrainState state = DrainState::Failed;
  try { state = query_(); } catch (...) { failed_ = true; return DrainState::Failed; }
  if (state == DrainState::Complete) quiet_ = true;
  else if (state != DrainState::Pending) failed_ = true;
  return state;
}

inline exec::DrainState PeerLifetime::drain() {
  using exec::DrainState;
  DrainState state = own_drain();
  if (state != DrainState::Complete && state != DrainState::Pending) return state;
  if (released_) return DrainState::Complete;
  bool complete = state == DrainState::Complete;
  for (const auto& weak : bindings_) {
    const auto edge = weak.lock();
    if (!edge) { failed_ = true; return DrainState::Stale; }
    state = edge->other(*this).own_drain();
    if (state != DrainState::Complete && state != DrainState::Pending) return state;
    complete = complete && state == DrainState::Complete;
  }
  return complete ? DrainState::Complete : DrainState::Pending;
}

inline void PeerLifetime::release() {
  if (released_) return;
  if (drain() != exec::DrainState::Complete)
    throw std::logic_error("s7: cannot release live or unproven peer users");
  released_ = true;
  // Surviving bindings keep the terminal identity, never a dangling Impl callback.
  seal_ = {};
  query_ = {};
  bindings_.clear();
}

// Used by MultiEngine and the host fixture: all begin callbacks precede any
// blocking close, including an error in an earlier begin callback.
template <class Range, class Begin>
void begin_all_peers(Range& engines, Begin begin) {
  std::exception_ptr error;
  for (auto& engine : engines) {
    try { begin(engine); }
    catch (...) { if (!error) error = std::current_exception(); }
  }
  if (error) std::rethrow_exception(error);
}

}  // namespace vx::multi
