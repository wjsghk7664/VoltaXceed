#pragma once
// Shared host-testable worker lifecycle & fatal-cleanup exception isolation helpers for
// ContinuousBatchScheduler (zero CUDA dependency; guarantees secondary cleanup failures can
// NEVER escape worker_loop() into std::terminate() and stop() ALWAYS reclaims a joinable thread!).

#include <atomic>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace axd::spec {

// Isolates secondary exceptions during GPU/slot fatal cleanup so cleanup failures NEVER abort
// handle completion or escape worker_loop() into std::terminate().
inline void isolate_cleanup_step(const std::function<void()>& fn) noexcept {
  if (!fn) return;
  try {
    fn();
  } catch (...) {
  }
}

// Reclaims a joinable worker thread cleanly under `join_mu` even if the worker already set
// `stop_flag = true` on a fatal exception or multiple threads invoke `stop()` concurrently.
inline void reclaim_worker_thread_once(std::mutex& join_mu, std::thread& worker) noexcept {
  std::lock_guard<std::mutex> jlk(join_mu);
  if (worker.joinable() && worker.get_id() != std::this_thread::get_id()) {
    try {
      worker.join();
    } catch (...) {
    }
  }
}

}  // namespace axd::spec
