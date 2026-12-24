#pragma once
// Wave 3B (Pillar 3A) — Clean-Room Persistent NUMA-Aware Host-RAM PLE Prefetch Worker.
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under *_CUDA=OFF).
//
// Overlaps Gemma 4 Host-RAM Per-Layer Embedding (PLE) row gathers/dequantization behind GPU work
// using a persistent, optionally NUMA-pinned worker thread writing into double-buffered pinned host
// staging buffers (indexed by epoch parity) and transferring only active R rows (`ple_active_copy_bytes`).
// Safe under ASan/TSan with deterministic RAII join.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <fstream>
#include <pthread.h>
#include <sched.h>
#endif

namespace axd::spec {

// Compute exact active H2D copy bytes for Host-RAM PLE so only R active rows are transferred
// instead of the full max_batch / rows_cap allocation.
inline size_t ple_active_copy_bytes(size_t in_bytes,
                                    size_t ple_off_b,
                                    int ple_layer,
                                    bool has_vram_ple,
                                    size_t ple_id_stride,
                                    size_t ple_stride,
                                    int R) noexcept {
  if (ple_layer < 0) return in_bytes;
  const size_t rows = (R > 0) ? static_cast<size_t>(R) : 0u;
  const size_t row_stride = has_vram_ple ? ple_id_stride : ple_stride;
  const size_t need = ple_off_b + row_stride * rows;
  return std::min(in_bytes, need);
}

// Persistent double-buffered Host-RAM PLE gather & optional custom-dequant worker
// (NUMA-pinned on Linux, portable C++20 on Windows/macOS/ARM64).
class HostRamPleWorker {
 public:
  using RowTransformFn = std::function<void(const uint8_t* src_row, uint8_t* dst_row, size_t row_idx)>;

  struct Job {
    std::vector<int64_t> ids;
    std::vector<uint8_t*> dsts;
    const uint8_t* ple_tab = nullptr;
    int64_t ple_table_rows = 0;
    size_t ple_row_bytes = 0;
    uint32_t epoch = 0;
    uint32_t* ready_host = nullptr;
    RowTransformFn row_transform;  // Optional quantized dequant+scale callback; null = raw memcpy
  };

  struct SlotResult {
    bool ran = false;
    double gather_us = 0.0;
    std::exception_ptr err;
  };

  HostRamPleWorker() = default;
  ~HostRamPleWorker() { stop(); }

  HostRamPleWorker(const HostRamPleWorker&) = delete;
  HostRamPleWorker& operator=(const HostRamPleWorker&) = delete;

  void start(int numa_node = -1) {
    std::lock_guard<std::mutex> lk(mu_);
    if (th_.joinable()) return;
    stop_ = false;
    numa_node_ = numa_node;
    for (int s = 0; s < 2; ++s) {
      pending_[s] = false;
      running_[s] = false;
      pending_gen_[s] = submitted_gen_[s];
      done_gen_[s] = submitted_gen_[s];
      completed_[s].clear();
    }
    th_ = std::thread([this] { run_loop(); });
  }

  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!th_.joinable()) return;
      stop_ = true;
    }
    cv_work_.notify_all();
    cv_done_.notify_all();
    if (th_.joinable()) th_.join();
  }

  bool active() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return th_.joinable() && !stop_;
  }

  int numa_node() const noexcept { return numa_node_; }

  uint64_t submit(int slot, Job job) {
    const int s = slot & 1;
    std::unique_lock<std::mutex> lk(mu_);
    if (!th_.joinable() || stop_) {
      lk.unlock();
      execute_job(job);
      return 0;
    }
    cv_done_.wait(lk, [&] { return stop_ || (!pending_[s] && !running_[s]); });
    if (stop_) {
      lk.unlock();
      execute_job(job);
      return 0;
    }
    jobs_[s] = std::move(job);
    const uint64_t gen = ++submitted_gen_[s];
    pending_gen_[s] = gen;
    pending_[s] = true;
    lk.unlock();
    cv_work_.notify_one();
    return gen;
  }

  SlotResult wait_generation(int slot, uint64_t target_gen) {
    const int s = slot & 1;
    if (target_gen == 0) return {};
    std::unique_lock<std::mutex> lk(mu_);
    auto it = completed_[s].find(target_gen);
    if (it != completed_[s].end()) {
      SlotResult out = std::move(it->second);
      completed_[s].erase(it);
      return out;
    }
    if (!th_.joinable()) return {};
    cv_done_.wait(lk, [&] {
      return completed_[s].find(target_gen) != completed_[s].end() ||
             done_gen_[s] >= target_gen ||
             (stop_ && !pending_[s] && !running_[s]);
    });
    it = completed_[s].find(target_gen);
    if (it == completed_[s].end()) return {};
    SlotResult out = std::move(it->second);
    completed_[s].erase(it);
    return out;
  }

  SlotResult wait_slot(int slot) {
    const int s = slot & 1;
    uint64_t target = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      target = submitted_gen_[s];
    }
    return wait_generation(s, target);
  }

  // Batch-barrier semantics: atomically snapshots both parity slots' submitted generations at entry,
  // waits until those generations finish, and reclaims ONLY completed records `<= targets[s]` so
  // concurrent submissions arriving on slot 1 while waiting on slot 0 are NEVER prematurely drained!
  void wait_all() {
    std::unique_lock<std::mutex> lk(mu_);
    const uint64_t targets[2] = {submitted_gen_[0], submitted_gen_[1]};
    for (int s = 0; s < 2; ++s) {
      const uint64_t target = targets[s];
      if (target == 0) continue;
      if (th_.joinable()) {
        cv_done_.wait(lk, [&] {
          return done_gen_[s] >= target || (stop_ && !pending_[s] && !running_[s]);
        });
      }
      auto& mp = completed_[s];
      mp.erase(mp.begin(), mp.upper_bound(target));
    }
  }

  size_t retained_completed_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return completed_[0].size() + completed_[1].size();
  }

 private:
  static void execute_job(const Job& j) {
    std::exception_ptr err;
    try {
      const size_t n = std::min(j.ids.size(), j.dsts.size());
      if (n > 0 && j.ple_tab != nullptr && j.ple_row_bytes > 0) {
        for (size_t k = 0; k < n; ++k) {
          const int64_t id = j.ids[k];
          if (id < 0 || id >= j.ple_table_rows) {
            throw std::runtime_error("spec: async Host-RAM PLE row id " + std::to_string(id) +
                                     " out of range [0, " + std::to_string(j.ple_table_rows) + ")");
          }
          if (k + 8 < n) {
            const int64_t pid = j.ids[k + 8];
            if (pid >= 0 && pid < j.ple_table_rows) {
              const uint8_t* pf = j.ple_tab + static_cast<uint64_t>(pid) * j.ple_row_bytes;
#if defined(__GNUC__) || defined(__clang__)
              __builtin_prefetch(pf, 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
              _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T2);
#else
              (void)pf;
#endif
            }
          }
          const uint8_t* src_row = j.ple_tab + static_cast<uint64_t>(id) * j.ple_row_bytes;
          if (j.row_transform) {
            j.row_transform(src_row, j.dsts[k], k);
          } else {
            std::memcpy(j.dsts[k], src_row, j.ple_row_bytes);
          }
        }
      }
    } catch (...) {
      err = std::current_exception();
    }
    if (j.ready_host != nullptr && j.epoch != 0u) {
      std::atomic_ref<uint32_t>(*j.ready_host).store(j.epoch, std::memory_order_release);
    }
    if (err) std::rethrow_exception(err);
  }

  void run_loop() {
#if defined(__linux__)
    if (numa_node_ >= 0) {
      std::ifstream f("/sys/devices/system/node/node" + std::to_string(numa_node_) + "/cpulist");
      std::string line;
      if (f && std::getline(f, line) && !line.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        int count = 0;
        const char* p = line.c_str();
        while (*p) {
          while (*p == ',' || *p == ' ' || *p == '\t') ++p;
          if (!*p) break;
          char* end = nullptr;
          long lo = std::strtol(p, &end, 10);
          if (end == p) break;
          long hi = lo;
          p = end;
          if (*p == '-') {
            ++p;
            hi = std::strtol(p, &end, 10);
            if (end == p) break;
            p = end;
          }
          for (long c = lo; c <= hi && c < CPU_SETSIZE; ++c) {
            if (c >= 0) {
              CPU_SET(static_cast<int>(c), &set);
              ++count;
            }
          }
        }
        if (count > 0) (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
      }
    }
#endif
    int rr = 0;
    while (true) {
      int pick = -1;
      uint64_t job_gen = 0;
      Job job{};
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [&] { return stop_ || pending_[0] || pending_[1]; });
        if (stop_ && !pending_[0] && !pending_[1]) break;
        if (pending_[rr]) pick = rr;
        else if (pending_[rr ^ 1]) pick = rr ^ 1;
        else continue;
        rr = pick ^ 1;
        pending_[pick] = false;
        running_[pick] = true;
        job_gen = pending_gen_[pick];
        job = std::move(jobs_[pick]);
      }

      const auto t0 = std::chrono::steady_clock::now();
      std::exception_ptr err;
      try {
        execute_job(job);
      } catch (...) {
        err = std::current_exception();
      }
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

      {
        std::lock_guard<std::mutex> lk(mu_);
        SlotResult r{};
        r.ran = true;
        r.gather_us = us;
        r.err = err;
        completed_[pick][job_gen] = std::move(r);
        running_[pick] = false;
        if (job_gen > done_gen_[pick]) done_gen_[pick] = job_gen;
      }
      cv_done_.notify_all();
    }
  }

  // Every completed generation is preserved in `completed_[slot]` until explicitly consumed by
  // `wait_generation(slot, gen)` / `wait_slot(slot)` (or cleared on restart / destruction),
  // guaranteeing that delayed waits across 65+ queued generations never lose results or exceptions.

  mutable std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::thread th_;
  int numa_node_ = -1;
  bool stop_ = false;
  Job jobs_[2]{};
  std::map<uint64_t, SlotResult> completed_[2];
  bool pending_[2] = {false, false};
  bool running_[2] = {false, false};
  uint64_t pending_gen_[2] = {0, 0};
  uint64_t submitted_gen_[2] = {0, 0};
  uint64_t done_gen_[2] = {0, 0};
};

}  // namespace axd::spec
