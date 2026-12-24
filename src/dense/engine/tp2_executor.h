#pragma once
// Persistent sticky-device multi-GPU executor (`W in {2, 4}`: Rank 0 on caller thread,
// Ranks `1..W-1` on dedicated worker threads) with lock-free hot atomic spin-wakeup (~100 ns)
// and lockstep host barrier. Shared between `HybridDenseEngine::Tp2Impl` and `DFlashDrafter::Tp2Impl`
// so target verify & draft execute back-to-back on the exact same already-hot worker threads.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <utility>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"

namespace axd::engine {

inline constexpr int kMaxTpWorld = 4;

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional alignas(64) cacheline separation on hot spin atomics
#endif
class DualRankExecutor {
 public:
  explicit DualRankExecutor(std::span<const int> devices) {
    const int w = static_cast<int>(devices.size());
    if (w != 2 && w != 4) {
      vx::fail("DualRankExecutor: expected 2 or 4 devices (got {})", w);
    }
    for (int r = 0; r < w; ++r) {
      dev_[r] = devices[static_cast<size_t>(r)];
    }
    world_ = w;
    for (int r = 1; r < world_; ++r) {
      workers_[r - 1] = std::thread([this, r]() { worker_loop(r); });
    }
    std::exception_ptr first_init_err = nullptr;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() { return ready_workers_ == world_ - 1; });
      for (int r = 1; r < world_; ++r) {
        if (!first_init_err && worker_init_err_[r]) {
          first_init_err = worker_init_err_[r];
        }
        worker_init_err_[r] = nullptr;
      }
    }
    if (first_init_err) {
      stop();
      std::rethrow_exception(first_init_err);
    }
  }

  explicit DualRankExecutor(int dev0, int dev1)
      : DualRankExecutor(std::span<const int>(std::array<int, 2>{dev0, dev1})) {}

  ~DualRankExecutor() { stop(); }

  DualRankExecutor(const DualRankExecutor&) = delete;
  DualRankExecutor& operator=(const DualRankExecutor&) = delete;

  int world() const { return world_; }
  int device(int rank) const { return dev_[rank >= 0 && rank < world_ ? rank : 0]; }
  bool aborted() const { return job_aborted_.load(std::memory_order_acquire); }

  template <typename Fn>
  void run_both(Fn&& fn) {
    run_all(std::forward<Fn>(fn));
  }

  template <typename Fn>
  void run_all(Fn&& fn) {
    std::function<void(int)> job = std::forward<Fn>(fn);
    for (int r = 0; r < world_; ++r) err_[r] = nullptr;
    job_aborted_.store(false, std::memory_order_release);

    cur_job_ = &job;
    const uint64_t next_gen = job_gen_ + 1;
    job_gen_ = next_gen;
    job_gen_fast_.store(next_gen, std::memory_order_seq_cst);

    bool any_sleeping = false;
    for (int r = 1; r < world_; ++r) {
      if (worker_sleeping_[r].v.load(std::memory_order_seq_cst)) {
        any_sleeping = true;
        break;
      }
    }
    if (any_sleeping) {
      {
        std::lock_guard<std::mutex> lk(mu_);
      }
      cv_start_.notify_all();
    }

    try {
      const cudaError_t e0 = cudaSetDevice(dev_[0]);
      if (e0 != cudaSuccess) {
        vx::fail("DualRankExecutor: cudaSetDevice({}) failed: {}", dev_[0], cudaGetErrorString(e0));
      }
      job(0);
    } catch (...) {
      job_aborted_.store(true, std::memory_order_release);
      err_[0] = std::current_exception();
    }

    auto all_workers_done = [&]() {
      for (int r = 1; r < world_; ++r) {
        if (worker_done_fast_[r].v.load(std::memory_order_acquire) != next_gen) return false;
      }
      return true;
    };

    for (int spin = 0; spin < 60000; ++spin) {
      if (all_workers_done()) break;
      pause_hint();
    }
    if (!all_workers_done()) {
      caller_waiting_done_.store(true, std::memory_order_seq_cst);
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() {
        for (int r = 1; r < world_; ++r) {
          if (worker_done_fast_[r].v.load(std::memory_order_seq_cst) != next_gen) return false;
        }
        return true;
      });
      caller_waiting_done_.store(false, std::memory_order_release);
    }
    cur_job_ = nullptr;

    if (job_aborted_.load(std::memory_order_acquire)) {
      uint64_t sync_g = 0;
      for (int r = 0; r < world_; ++r) sync_g = std::max(sync_g, barrier_gen_[r]);
      for (int r = 0; r < world_; ++r) {
        barrier_gen_[r] = sync_g;
        barrier_arrived_[r].v.store(sync_g, std::memory_order_release);
      }
    }

    for (int r = 0; r < world_; ++r) {
      if (err_[r]) std::rethrow_exception(err_[r]);
    }
  }

  void host_barrier(int rank) {
    if (job_aborted_.load(std::memory_order_acquire)) {
      vx::fail("DualRankExecutor: peer rank aborted before host_barrier");
    }
    const uint64_t g = barrier_gen_[rank] + 1;
    barrier_gen_[rank] = g;
    barrier_arrived_[rank].v.store(g, std::memory_order_release);
    for (int peer = 0; peer < world_; ++peer) {
      if (peer == rank) continue;
      while (barrier_arrived_[peer].v.load(std::memory_order_acquire) < g) {
        if (job_aborted_.load(std::memory_order_acquire)) {
          vx::fail("DualRankExecutor: peer rank aborted during host_barrier");
        }
        pause_hint();
      }
    }
  }

 private:
  struct alignas(64) PaddedAtomicU64 {
    std::atomic<uint64_t> v{0};
  };
  struct alignas(64) PaddedAtomicBool {
    std::atomic<bool> v{false};
  };

  static inline void pause_hint() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }

  void stop() {
    bool any_joinable = false;
    for (int r = 1; r < world_; ++r) {
      if (workers_[r - 1].joinable()) any_joinable = true;
    }
    if (!any_joinable) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++job_gen_;
      job_gen_fast_.store(job_gen_, std::memory_order_seq_cst);
    }
    cv_start_.notify_all();
    for (int r = 1; r < world_; ++r) {
      if (workers_[r - 1].joinable()) workers_[r - 1].join();
    }
  }

  void worker_loop(int rank) {
    std::exception_ptr local_init_err = nullptr;
    try {
      const cudaError_t er = cudaSetDevice(dev_[rank]);
      if (er != cudaSuccess) {
        vx::fail("DualRankExecutor: cudaSetDevice({}) failed: {}", dev_[rank], cudaGetErrorString(er));
      }
    } catch (...) {
      local_init_err = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      worker_init_err_[rank] = local_init_err;
      ++ready_workers_;
    }
    cv_done_.notify_one();
    if (local_init_err) return;

    uint64_t seen_gen = 0;
    for (;;) {
      uint64_t g = job_gen_fast_.load(std::memory_order_acquire);
      if (g == seen_gen) {
        for (int spin = 0; spin < 80000; ++spin) {
          g = job_gen_fast_.load(std::memory_order_acquire);
          if (g != seen_gen) break;
          pause_hint();
        }
      }
      if (g == seen_gen) {
        worker_sleeping_[rank].v.store(true, std::memory_order_seq_cst);
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&]() { return job_gen_fast_.load(std::memory_order_seq_cst) != seen_gen || stop_; });
        worker_sleeping_[rank].v.store(false, std::memory_order_release);
        g = job_gen_fast_.load(std::memory_order_acquire);
      }
      seen_gen = g;
      if (stop_) return;
      std::function<void(int)>* job = cur_job_;
      try {
        (*job)(rank);
      } catch (...) {
        job_aborted_.store(true, std::memory_order_release);
        err_[rank] = std::current_exception();
      }
      worker_done_fast_[rank].v.store(seen_gen, std::memory_order_seq_cst);
      if (caller_waiting_done_.load(std::memory_order_seq_cst)) {
        {
          std::lock_guard<std::mutex> lk(mu_);
        }
        cv_done_.notify_one();
      }
    }
  }

  int world_ = 2;
  int dev_[kMaxTpWorld] = {0, 1, 2, 3};
  std::thread workers_[kMaxTpWorld - 1];
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  int ready_workers_ = 0;
  bool stop_ = false;
  uint64_t job_gen_ = 0;
  alignas(64) std::atomic<uint64_t> job_gen_fast_{0};
  alignas(64) std::atomic<bool> caller_waiting_done_{false};
  alignas(64) std::atomic<bool> job_aborted_{false};
  PaddedAtomicU64 worker_done_fast_[kMaxTpWorld];
  PaddedAtomicBool worker_sleeping_[kMaxTpWorld];
  std::function<void(int)>* cur_job_ = nullptr;
  std::exception_ptr worker_init_err_[kMaxTpWorld] = {};
  std::exception_ptr err_[kMaxTpWorld] = {};
  PaddedAtomicU64 barrier_arrived_[kMaxTpWorld];
  uint64_t barrier_gen_[kMaxTpWorld] = {0, 0, 0, 0};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

}  // namespace axd::engine
