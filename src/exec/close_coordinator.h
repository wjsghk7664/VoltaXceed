#pragma once
// One control owner per engine. Closing blocks new submissions but keeps the
// participants alive until GPU quiescence AND every participant's actual drain.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "exec/layer_drain.h"

namespace vx::exec {

enum class CloseState { Running, Closing, Draining, Drained, Released, Failed };
// Dependency order after every drain has completed (not Track registration order).
inline constexpr int kReleasePrefill = 100;
inline constexpr int kReleaseSpec = 200;
inline constexpr int kReleasePipeline = 300;
inline constexpr int kReleaseOffload = 400;
inline constexpr int kReleaseTier = 500;

class CloseCoordinator {
 public:
  void add(std::string name, int release_order, std::function<void()> begin,
           std::function<DrainState()> poll, std::function<void()> release) {
    if (state_ != CloseState::Running) throw std::logic_error("cannot register an owner after closing");
    if (!poll && release) throw std::logic_error("resource owner has no drain callback: " + name);
    for (const auto& p : owners_)
      if (p.name == name) throw std::logic_error("duplicate close owner: " + name);
    owners_.push_back({std::move(name), release_order, std::move(begin), std::move(poll), std::move(release)});
  }

  CloseState state() const { return state_; }
  bool accepts_work() const { return state_ == CloseState::Running; }
  const std::string& error() const { return error_; }
  size_t owner_count() const { return owners_.size(); }

  bool begin() {
    if (state_ != CloseState::Running) return state_ != CloseState::Failed;
    state_ = CloseState::Closing;  // visible before callbacks; callbacks may reject reentry
    try {
      for (auto& p : owners_) if (p.begin) p.begin();
    } catch (const std::exception& e) { return fail(e.what()); }
    catch (...) { return fail("unknown begin-close failure"); }
    return true;
  }

  CloseState poll(bool gpu_quiescent) {
    if (state_ == CloseState::Running) return state_;
    if (state_ == CloseState::Failed || state_ == CloseState::Released || state_ == CloseState::Drained) return state_;
    if (!gpu_quiescent) return state_;  // do not stop CPU/SSD that may be serving GPU waits
    state_ = CloseState::Draining;
    bool complete = true;
    try {
      for (auto& p : owners_) {
        if (p.drained) continue;
        const DrainState result = p.poll ? p.poll() : DrainState::Complete;
        if (result == DrainState::Failed || result == DrainState::Stale || result == DrainState::Missing) {
          fail("drain is not proven: " + p.name);
          return state_;
        }
        p.drained = result == DrainState::Complete;
        complete = complete && p.drained;
      }
    } catch (const std::exception& e) { fail(e.what()); }
    catch (...) { fail("unknown drain failure"); }
    if (state_ != CloseState::Failed && complete) state_ = CloseState::Drained;
    return state_;
  }

  bool release() {
    if (state_ == CloseState::Released) return true;
    if (state_ != CloseState::Drained) return false;
    std::stable_sort(owners_.begin(), owners_.end(), [](const auto& a, const auto& b) { return a.order < b.order; });
    try {
      for (auto& p : owners_) {
        if (!p.released && p.release) p.release();
        p.released = true;
      }
    } catch (const std::exception& e) { return fail(e.what()); }
    catch (...) { return fail("unknown release failure"); }
    state_ = CloseState::Released;
    return true;
  }

  // CUDA/IO failure or timeout preserves every resource not already released.
  // The destructor does not turn a failed drain into a successful unload.
  bool fail(std::string why) { error_ = std::move(why); state_ = CloseState::Failed; return false; }

 private:
  struct Owner {
    std::string name;
    int order;
    std::function<void()> begin;
    std::function<DrainState()> poll;
    std::function<void()> release;
    bool drained = false, released = false;
  };
  std::vector<Owner> owners_;
  CloseState state_ = CloseState::Running;
  std::string error_;
};

}  // namespace vx::exec
