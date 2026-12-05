#pragma once
// A small fixed thread pool for host-side loops (reference path, probes, loaders).
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace vx {

class ThreadPool {
 public:
  explicit ThreadPool(int n) : n_(std::max(1, n)) {
    try {
      for (int k = 1; k < n_; ++k) workers_.emplace_back([this, k] { loop(k); });
    } catch (...) {
      {
        std::lock_guard<std::mutex> g(m_);
        stop_ = true;
        ++gen_;
      }
      cv_.notify_all();
      for (auto& t : workers_)
        if (t.joinable()) t.join();
      throw;
    }
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> g(m_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& t : workers_)
      if (t.joinable()) t.join();
  }
  int size() const { return n_; }

  // fn(begin, end, worker) over [0, n) split into contiguous chunks, one per worker.
  void parallel_for(int64_t n, const std::function<void(int64_t, int64_t, int)>& fn) {
    if (n <= 0) return;
    if (n_ == 1 || n < 2) {
      fn(0, n, 0);
      return;
    }
    {
      std::lock_guard<std::mutex> g(m_);
      job_ = &fn;
      total_ = n;
      pending_ = n_ - 1;
      err_ = nullptr;
      ++gen_;
    }
    cv_.notify_all();
    std::exception_ptr err0;
    try {
      run_chunk(0);
    } catch (...) {
      err0 = std::current_exception();
    }
    std::exception_ptr first_err;
    {
      std::unique_lock<std::mutex> lk(m_);
      done_cv_.wait(lk, [this] { return pending_ == 0; });
      job_ = nullptr;
      first_err = err0 ? err0 : err_;
      err_ = nullptr;
    }
    if (first_err) std::rethrow_exception(first_err);
  }

 private:
  void run_chunk(int k) {
    const int64_t per = total_ / n_ + (total_ % n_ != 0 ? 1 : 0);
    const int64_t b = (k > 0 && per > total_ / k) ? total_ : std::min<int64_t>(total_, per * k);
    const int64_t e = (b >= total_ || per > total_ - b) ? total_ : (b + per);
    if (b < e) (*job_)(b, e, k);
  }
  void loop(int k) {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return gen_ != seen; });
        seen = gen_;
        if (stop_) return;
      }
      std::exception_ptr ep;
      try {
        run_chunk(k);
      } catch (...) {
        ep = std::current_exception();
      }
      std::lock_guard<std::mutex> g(m_);
      if (ep && !err_) err_ = ep;
      if (--pending_ == 0) done_cv_.notify_one();
    }
  }

  int n_;
  std::vector<std::thread> workers_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  const std::function<void(int64_t, int64_t, int)>* job_ = nullptr;
  int64_t total_ = 0;
  int pending_ = 0;
  uint64_t gen_ = 0;
  bool stop_ = false;
  std::exception_ptr err_;
};

}  // namespace vx
