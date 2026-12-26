#include <algorithm>
#include <atomic>
#include <barrier>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <sched.h>
#include <unistd.h>
#endif

#include "core/json.h"
#include "platform/ram_probe.h"
#include "probe/probe.h"

namespace vx::probe {
namespace {

bool probe_respect_affinity_on() {
  const char* env = std::getenv("VX_PROBE_RESPECT_AFFINITY");
  return !env || !*env || std::atoi(env) != 0;
}

bool probe_use_ecores_on() {
  const char* env = std::getenv("VX_CPU_USE_ECORES");
  return env && *env && std::atoi(env) != 0;
}

int probe_hbm_wake_ms_host() {
  const char* env = std::getenv("VX_PROBE_HBM_WAKE_MS");
  if (env && *env) return std::clamp(std::atoi(env), 0, 2000);
  return 60;
}

std::vector<int> effective_probe_cpus(const Options& o) {
  if (!o.cpus.empty()) return o.cpus;
  if (!probe_respect_affinity_on()) return {};
  return platform::allowed_cpu_ids();
}

std::string hash_cpu_mask_hex(const std::vector<int>& cpus) {
  std::vector<int> sorted = cpus;
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  uint64_t h = 1469598103934665603ull;
  for (int id : sorted) {
    const uint32_t u = static_cast<uint32_t>(id);
    for (int b = 0; b < 4; ++b) {
      h ^= static_cast<uint8_t>((u >> (b * 8)) & 0xffu);
      h *= 1099511628211ull;
    }
  }
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
  return buf;
}

// One logical CPU per physical core (the first sibling), optionally restricted to `allow`.
std::vector<platform::LogicalCpu> one_per_core(const platform::CpuInfo& ci, const std::vector<int>& allow, int node) {
  const std::set<int> ok(allow.begin(), allow.end());
  const bool keep_ecores = probe_use_ecores_on();
  bool has_non_eff = false;
  if (!keep_ecores) {
    for (const auto& c : ci.cpus) {
      if (node >= 0 && c.numa_node != node) continue;
      if (!ok.empty() && !ok.count(c.id)) continue;
      if (c.kind != platform::CoreKind::Efficiency) {
        has_non_eff = true;
        break;
      }
    }
  }
  std::set<int> seen;
  std::vector<platform::LogicalCpu> out;
  for (const auto& c : ci.cpus) {
    if (node >= 0 && c.numa_node != node) continue;
    if (!ok.empty() && !ok.count(c.id)) continue;
    if (!keep_ecores && has_non_eff && c.kind == platform::CoreKind::Efficiency) continue;
    if (seen.insert(c.core).second) out.push_back(c);
  }
  return out;
}

struct AffinityGuard {
#if defined(_WIN32)
  GROUP_AFFINITY saved{};
  bool have = false;
  AffinityGuard() { have = GetThreadGroupAffinity(GetCurrentThread(), &saved) != 0; }
  ~AffinityGuard() { if (have) SetThreadGroupAffinity(GetCurrentThread(), &saved, nullptr); }
#elif defined(__linux__)
  cpu_set_t saved{};
  bool have = false;
  AffinityGuard() { CPU_ZERO(&saved); have = sched_getaffinity(0, sizeof(saved), &saved) == 0; }
  ~AffinityGuard() { if (have) (void)sched_setaffinity(0, sizeof(saved), &saved); }
#else
  AffinityGuard() = default;
  ~AffinityGuard() = default;
#endif
};

// Streaming read bandwidth of `cpus` together: each thread first-touches its own buffer (so the pages
// land on its node), then all read their buffers `passes` times between two barriers.
double read_bandwidth(const std::vector<platform::LogicalCpu>& cpus, uint64_t bytes_per_thread, int passes) {
  if (cpus.empty()) return 0;
  const size_t n = cpus.size();
  const uint64_t words = bytes_per_thread / sizeof(uint64_t);
  std::barrier sync(static_cast<std::ptrdiff_t>(n + 1));
  std::atomic<uint64_t> sink{0};
  std::atomic<bool> failed{false};
  std::vector<std::thread> th;
  th.reserve(n);
  struct Guard {
    std::vector<std::thread>& threads;
    std::barrier<>& bar;
    size_t expected;
    std::atomic<bool>& fail_flag;
    bool joined = false;
    ~Guard() {
      if (joined) return;
      fail_flag.store(true, std::memory_order_release);
      const size_t drops = (expected - threads.size()) + 1;
      for (size_t d = 0; d < drops; ++d) bar.arrive_and_drop();
      for (auto& t : threads)
        if (t.joinable()) t.join();
    }
  } guard{th, sync, n, failed};
  for (size_t k = 0; k < n; ++k) {
    th.emplace_back([&, k] {
      try {
        platform::pin_current_thread(cpus[k]);
        std::unique_ptr<uint64_t[]> buf(new uint64_t[words]);
        for (uint64_t w = 0; w < words; ++w) buf[w] = w ^ k;
        sync.arrive_and_wait();  // all buffers touched
        if (failed.load(std::memory_order_acquire)) return;
        uint64_t acc = 0;
        for (int p = 0; p < passes; ++p) {
          uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
          for (uint64_t w = 0; w + 4 <= words; w += 4) {
            a0 += buf[w];
            a1 += buf[w + 1];
            a2 += buf[w + 2];
            a3 += buf[w + 3];
          }
          acc += a0 ^ a1 ^ a2 ^ a3;
        }
        sink += acc;
        sync.arrive_and_wait();  // all done
      } catch (...) {
        failed.store(true, std::memory_order_release);
        sync.arrive_and_drop();
      }
    });
  }
  sync.arrive_and_wait();
  if (failed.load(std::memory_order_acquire)) {
    for (auto& t : th)
      if (t.joinable()) t.join();
    guard.joined = true;
    return 0;
  }
  const uint64_t t0 = platform::now_ns();
  sync.arrive_and_wait();
  const uint64_t t1 = platform::now_ns();
  for (auto& t : th)
    if (t.joinable()) t.join();
  guard.joined = true;
  if (failed.load(std::memory_order_acquire)) return 0;
  const double secs = static_cast<double>(t1 - t0) * 1e-9;
  return secs > 0 ? static_cast<double>(n) * static_cast<double>(words * sizeof(uint64_t)) * passes / secs / 1e9 : 0;
}

std::vector<platform::LogicalCpu> p_cores_for_sweep(const platform::CpuInfo& ci, const std::vector<int>& allow) {
  const std::set<int> ok(allow.begin(), allow.end());
  const bool keep_ecores = probe_use_ecores_on();
  bool has_non_eff = false;
  if (!keep_ecores) {
    for (const auto& c : ci.cpus) {
      if (!ok.empty() && !ok.count(c.id)) continue;
      if (c.kind != platform::CoreKind::Efficiency) {
        has_non_eff = true;
        break;
      }
    }
  }
  std::set<int> seen;
  std::vector<platform::LogicalCpu> out;
  for (const auto& c : ci.cpus) {
    if (!ok.empty() && !ok.count(c.id)) continue;
    if (!keep_ecores && has_non_eff && c.kind == platform::CoreKind::Efficiency) continue;
    if (seen.insert(c.core).second) out.push_back(c);
  }
  std::stable_sort(out.begin(), out.end(), [](const platform::LogicalCpu& a, const platform::LogicalCpu& b) {
    if (a.numa_node != b.numa_node) return a.numa_node < b.numa_node;
    if (a.package != b.package) return a.package < b.package;
    return a.id < b.id;
  });
  return out;
}

std::vector<MemBwMeasure> sweep_worker_bandwidth(const platform::CpuInfo& ci, const std::vector<int>& allow,
                                                 uint64_t eff_avail) {
  const auto p_cores = p_cores_for_sweep(ci, allow);
  if (p_cores.empty()) return {};
  const int n_phys_total = static_cast<int>(p_cores.size());
  std::map<int, int> per_numa, per_pkg;
  for (const auto& c : p_cores) {
    per_numa[c.numa_node]++;
    per_pkg[c.package]++;
  }
  int n_per_numa = 1;
  for (const auto& kv : per_numa) n_per_numa = std::max(n_per_numa, kv.second);
  int n_phys_per_socket = 1;
  for (const auto& kv : per_pkg) n_phys_per_socket = std::max(n_phys_per_socket, kv.second);

  std::vector<int> w_list;
  for (int cand : {1, 2, 4, n_per_numa, n_phys_per_socket, n_phys_total}) {
    w_list.push_back(std::clamp(cand, 1, n_phys_total));
  }
  std::sort(w_list.begin(), w_list.end());
  w_list.erase(std::unique(w_list.begin(), w_list.end()), w_list.end());
  while (w_list.size() > 5) {
    size_t best_i = 1;
    double best_ratio = 1e30;
    for (size_t i = 1; i + 1 < w_list.size(); ++i) {
      const double ratio = static_cast<double>(w_list[i + 1]) / static_cast<double>(w_list[i - 1]);
      if (ratio < best_ratio) {
        best_ratio = ratio;
        best_i = i;
      }
    }
    w_list.erase(w_list.begin() + static_cast<std::ptrdiff_t>(best_i));
  }

  const uint64_t pass_cap =
      eff_avail > 0 ? std::clamp<uint64_t>(eff_avail / 8, 128ull << 20, 512ull << 20) : (256ull << 20);
  auto pass_words_for_w = [&](int w) -> uint64_t {
    const uint64_t total_b = std::min<uint64_t>(
        pass_cap, std::max<uint64_t>(128ull << 20, static_cast<uint64_t>(w) * (16ull << 20)));
    const uint64_t per_w_b = (total_b + static_cast<uint64_t>(w) - 1) / static_cast<uint64_t>(w);
    return (per_w_b + sizeof(uint64_t) - 1) / sizeof(uint64_t);
  };

  const size_t max_w = static_cast<size_t>(w_list.back());
  const bool double_buf = (eff_avail == 0 || eff_avail >= (2ull << 30));
  std::barrier sync(static_cast<std::ptrdiff_t>(max_w + 1));
  std::atomic<uint64_t> sink{0};
  std::atomic<bool> failed{false};
  std::vector<std::thread> th;
  th.reserve(max_w);
  struct Guard {
    std::vector<std::thread>& threads;
    std::barrier<>& bar;
    size_t expected;
    std::atomic<bool>& fail_flag;
    bool joined = false;
    ~Guard() {
      if (joined) return;
      fail_flag.store(true, std::memory_order_release);
      const size_t drops = (expected - threads.size()) + 1;
      for (size_t d = 0; d < drops; ++d) bar.arrive_and_drop();
      for (auto& t : threads)
        if (t.joinable()) t.join();
    }
  } guard{th, sync, max_w, failed};
  for (size_t k = 0; k < max_w; ++k) {
    th.emplace_back([&, k] {
      try {
        platform::pin_current_thread(p_cores[k]);
        uint64_t max_words = 0;
        for (int w : w_list) {
          if (static_cast<int>(k) < w) max_words = std::max(max_words, pass_words_for_w(w));
        }
        const uint64_t alloc_words = double_buf ? max_words * 2 : max_words;
        std::unique_ptr<uint64_t[]> buf(alloc_words > 0 ? new uint64_t[alloc_words] : nullptr);
        for (uint64_t idx = 0; idx < alloc_words; ++idx) buf[idx] = idx ^ k;
        sync.arrive_and_wait();
        if (failed.load(std::memory_order_acquire)) return;

        constexpr int kSweepReps = 5;
        uint64_t local_acc = 0;
        for (size_t s = 0; s < w_list.size(); ++s) {
          const int w_s = w_list[s];
          const uint64_t words_s = pass_words_for_w(w_s);
          for (int rep = 0; rep < kSweepReps; ++rep) {
            const uint64_t base =
                (double_buf && ((s + static_cast<size_t>(rep)) & 1u) != 0 && alloc_words >= words_s) ? (alloc_words - words_s) : 0;
            sync.arrive_and_wait();
            if (failed.load(std::memory_order_acquire)) return;
            if (static_cast<int>(k) < w_s && buf) {
              uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
              const uint64_t* ptr = buf.get() + base;
              for (uint64_t idx = 0; idx + 4 <= words_s; idx += 4) {
                a0 += ptr[idx];
                a1 += ptr[idx + 1];
                a2 += ptr[idx + 2];
                a3 += ptr[idx + 3];
              }
              local_acc += a0 ^ a1 ^ a2 ^ a3;
            }
            sync.arrive_and_wait();
          }
        }
        sink.fetch_add(local_acc, std::memory_order_relaxed);
      } catch (...) {
        failed.store(true, std::memory_order_release);
        sync.arrive_and_drop();
      }
    });
  }

  sync.arrive_and_wait();
  if (failed.load(std::memory_order_acquire)) {
    for (auto& t : th)
      if (t.joinable()) t.join();
    guard.joined = true;
    return {};
  }
  constexpr int kSweepReps = 5;
  std::vector<MemBwMeasure> out;
  out.reserve(w_list.size());
  for (size_t s = 0; s < w_list.size(); ++s) {
    const int w_s = w_list[s];
    const uint64_t words_s = pass_words_for_w(w_s);
    const double bytes_read =
        static_cast<double>(w_s) * static_cast<double>((words_s & ~uint64_t{3}) * sizeof(uint64_t));
    double rep_gbs[kSweepReps] = {};
    for (int rep = 0; rep < kSweepReps; ++rep) {
      const uint64_t t0 = platform::now_ns();
      sync.arrive_and_wait();
      sync.arrive_and_wait();
      const uint64_t t1 = platform::now_ns();
      const double secs = static_cast<double>(t1 - t0) * 1e-9;
      rep_gbs[rep] = secs > 0.0 ? (bytes_read / secs / 1e9) : 0.0;
    }
    std::sort(rep_gbs, rep_gbs + kSweepReps);
    double gbs = rep_gbs[kSweepReps / 2];
    int nd = p_cores[0].numa_node;
    for (int k = 1; k < w_s; ++k) {
      if (p_cores[static_cast<size_t>(k)].numa_node != nd) {
        nd = -1;
        break;
      }
    }
    if (!out.empty() && out.back().node == nd) {
      gbs = std::max(gbs, out.back().read_gbs * 0.98);
    }
    out.push_back({nd, w_s, gbs});
  }
  for (auto& t : th)
    if (t.joinable()) t.join();
  guard.joined = true;
  return out;
}

std::string isa_string(const platform::IsaFlags& f) {
  std::string s;
  auto add = [&](bool b, const char* n) { if (b) { if (!s.empty()) s += ' '; s += n; } };
  add(f.sse42, "sse4.2"); add(f.avx, "avx"); add(f.avx2, "avx2"); add(f.fma, "fma"); add(f.f16c, "f16c");
  add(f.avxvnni, "avxvnni");
  add(f.avx512f, "avx512f"); add(f.avx512dq, "avx512dq"); add(f.avx512bw, "avx512bw"); add(f.avx512vl, "avx512vl");
  add(f.avx512vnni, "avx512vnni"); add(f.avx512bf16, "avx512bf16");
  add(f.neon, "neon"); add(f.arm_dotprod, "dotprod");
  return s;
}

double gb(uint64_t b) { return static_cast<double>(b) / 1e9; }

}  // namespace

Result probe_host(const Options& o) {
  const uint64_t t0 = platform::now_ns();
  Result r;
#ifdef VX_VERSION_STR
  r.engine_version = VX_VERSION_STR;
#else
  r.engine_version = "0.1.7";
#endif
  r.os = platform::os_name();
  r.host = platform::hostname();
  r.cpu = platform::cpu_info();
  r.mem = platform::memory_info();
  if (!o.model_path.empty()) r.model_storage = platform::storage_for(o.model_path);

  if (o.measure_memory) {
    // Per node, then all nodes together. Total stream buffer must exceed 2 * total_llc_bytes
    // (at least max(128 MiB, threads * 16 MiB), default 64 MiB/thread within 1/4 of free/cgroup RAM)
    // so probe always measures DRAM bandwidth rather than L3 cache.
    const std::vector<int> eff_cpus = effective_probe_cpus(o);
    const auto all = one_per_core(r.cpu, eff_cpus, -1);
    const uint64_t eff_avail = std::min(r.mem.available, platform::ram_probe().avail);
    auto stream_bytes_per_thread = [&](size_t threads) -> uint64_t {
      if (threads == 0) return 0;
      const uint64_t min_total = std::max<uint64_t>(128ull << 20, static_cast<uint64_t>(threads) * (16ull << 20));
      uint64_t total = std::max<uint64_t>(min_total, static_cast<uint64_t>(threads) * (64ull << 20));
      if (eff_avail > 0 && total > eff_avail / 4)
        total = std::max<uint64_t>(min_total, eff_avail / 4);
      return (total + threads - 1) / threads;
    };
    if (r.mem.nodes.size() > 1) {
      for (const auto& node : r.mem.nodes) {
        const auto cpus = one_per_core(r.cpu, eff_cpus, node.id);
        if (cpus.empty()) continue;
        r.membw.push_back({node.id, static_cast<int>(cpus.size()), read_bandwidth(cpus, stream_bytes_per_thread(cpus.size()), 3)});
      }
    }
    r.membw.push_back({-1, static_cast<int>(all.size()), read_bandwidth(all, stream_bytes_per_thread(all.size()), 3)});
    r.worker_bw_curve = sweep_worker_bandwidth(r.cpu, eff_cpus, eff_avail);
  }
  r.seconds = static_cast<double>(platform::now_ns() - t0) * 1e-9;
  r.fingerprint = fingerprint(r);
  return r;
}

void probe_gpus_driver_fallback(Result& r, const Options& o) {
#if defined(_WIN32)
  struct LibGuard {
    HMODULE h = nullptr;
    ~LibGuard() { if (h) FreeLibrary(h); }
  };
  LibGuard cu_guard{LoadLibraryA("nvcuda.dll")};
  HMODULE cu = cu_guard.h;
  auto sym = [](HMODULE m, const char* n) -> void* {
    return m ? reinterpret_cast<void*>(GetProcAddress(m, n)) : nullptr;
  };
#else
  struct LibGuard {
    void* h = nullptr;
    ~LibGuard() { if (h) dlclose(h); }
  };
  LibGuard cu_guard{dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)};
  void* cu = cu_guard.h;
  auto sym = [](void* m, const char* n) -> void* { return m ? dlsym(m, n) : nullptr; };
#endif
  if (!cu) {
    r.gpu_error = "built without CUDA (driver library not found)";
    return;
  }

  using CuInitFn = int (*)(unsigned);
  using CuDeviceGetCountFn = int (*)(int*);
  using CuDeviceGetFn = int (*)(int*, int);
  using CuDeviceGetNameFn = int (*)(char*, int, int);
  using CuDeviceGetUuidFn = int (*)(unsigned char*, int);
  using CuDeviceGetAttributeFn = int (*)(int*, int, int);
  using CuCtxCreateFn = int (*)(void**, unsigned, int);
  using CuCtxDestroyFn = int (*)(void*);
  using CuMemGetInfoFn = int (*)(size_t*, size_t*);
  using CuMemAllocFn = int (*)(uint64_t*, size_t);
  using CuMemFreeFn = int (*)(uint64_t);
  using CuMemHostAllocFn = int (*)(void**, size_t, unsigned);
  using CuMemFreeHostFn = int (*)(void*);
  using CuMemHostGetDevPtrFn = int (*)(uint64_t*, void*, unsigned);
  using CuMemcpyHtoDFn = int (*)(uint64_t, const void*, size_t);
  using CuMemcpyHtoDAsyncFn = int (*)(uint64_t, const void*, size_t, void*);
  using CuMemcpyDtoHAsyncFn = int (*)(void*, uint64_t, size_t, void*);
  using CuMemcpyDtoDAsyncFn = int (*)(uint64_t, uint64_t, size_t, void*);
  using CuEventCreateFn = int (*)(void**, unsigned);
  using CuEventDestroyFn = int (*)(void*);
  using CuEventRecordFn = int (*)(void*, void*);
  using CuEventSyncFn = int (*)(void*);
  using CuEventElapsedFn = int (*)(float*, void*, void*);
  using CuModuleLoadDataFn = int (*)(void**, const void*);
  using CuModuleUnloadFn = int (*)(void*);
  using CuModuleGetFuncFn = int (*)(void**, void*, const char*);
  using CuLaunchKernelFn = int (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
  using CuStreamQueryFn = int (*)(void*);
  using CuCtxSyncFn = int (*)();

  auto cuInit_p = reinterpret_cast<CuInitFn>(sym(cu, "cuInit"));
  auto cuDriverGetVersion_p = reinterpret_cast<int (*)(int*)>(sym(cu, "cuDriverGetVersion"));
  auto cuDeviceGetCount_p = reinterpret_cast<CuDeviceGetCountFn>(sym(cu, "cuDeviceGetCount"));
  auto cuDeviceGet_p = reinterpret_cast<CuDeviceGetFn>(sym(cu, "cuDeviceGet"));
  auto cuDeviceGetName_p = reinterpret_cast<CuDeviceGetNameFn>(sym(cu, "cuDeviceGetName"));
  auto cuDeviceGetUuid_p = reinterpret_cast<CuDeviceGetUuidFn>(sym(cu, "cuDeviceGetUuid"));
  auto cuDeviceGetAttribute_p = reinterpret_cast<CuDeviceGetAttributeFn>(sym(cu, "cuDeviceGetAttribute"));
  auto cuCtxCreate_p = reinterpret_cast<CuCtxCreateFn>(sym(cu, "cuCtxCreate_v2"));
  auto cuCtxDestroy_p = reinterpret_cast<CuCtxDestroyFn>(sym(cu, "cuCtxDestroy_v2"));
  auto cuMemGetInfo_p = reinterpret_cast<CuMemGetInfoFn>(sym(cu, "cuMemGetInfo_v2"));
  auto cuMemAlloc_p = reinterpret_cast<CuMemAllocFn>(sym(cu, "cuMemAlloc_v2"));
  auto cuMemFree_p = reinterpret_cast<CuMemFreeFn>(sym(cu, "cuMemFree_v2"));
  auto cuMemHostAlloc_p = reinterpret_cast<CuMemHostAllocFn>(sym(cu, "cuMemHostAlloc"));
  auto cuMemFreeHost_p = reinterpret_cast<CuMemFreeHostFn>(sym(cu, "cuMemFreeHost"));
  auto cuMemHostGetDevPtr_p = reinterpret_cast<CuMemHostGetDevPtrFn>(sym(cu, "cuMemHostGetDevicePointer_v2"));
  auto cuMemcpyHtoD_p = reinterpret_cast<CuMemcpyHtoDFn>(sym(cu, "cuMemcpyHtoD_v2"));
  auto cuMemcpyHtoDAsync_p = reinterpret_cast<CuMemcpyHtoDAsyncFn>(sym(cu, "cuMemcpyHtoDAsync_v2"));
  auto cuMemcpyDtoHAsync_p = reinterpret_cast<CuMemcpyDtoHAsyncFn>(sym(cu, "cuMemcpyDtoHAsync_v2"));
  auto cuMemcpyDtoDAsync_p = reinterpret_cast<CuMemcpyDtoDAsyncFn>(sym(cu, "cuMemcpyDtoDAsync_v2"));
  auto cuEventCreate_p = reinterpret_cast<CuEventCreateFn>(sym(cu, "cuEventCreate"));
  auto cuEventDestroy_p = reinterpret_cast<CuEventDestroyFn>(sym(cu, "cuEventDestroy_v2"));
  auto cuEventRecord_p = reinterpret_cast<CuEventRecordFn>(sym(cu, "cuEventRecord"));
  auto cuEventSync_p = reinterpret_cast<CuEventSyncFn>(sym(cu, "cuEventSynchronize"));
  auto cuEventElapsed_p = reinterpret_cast<CuEventElapsedFn>(sym(cu, "cuEventElapsedTime"));
  auto cuModuleLoadData_p = reinterpret_cast<CuModuleLoadDataFn>(sym(cu, "cuModuleLoadData"));
  auto cuModuleUnload_p = reinterpret_cast<CuModuleUnloadFn>(sym(cu, "cuModuleUnload"));
  auto cuModuleGetFunc_p = reinterpret_cast<CuModuleGetFuncFn>(sym(cu, "cuModuleGetFunction"));
  auto cuLaunchKernel_p = reinterpret_cast<CuLaunchKernelFn>(sym(cu, "cuLaunchKernel"));
  auto cuStreamQuery_p = reinterpret_cast<CuStreamQueryFn>(sym(cu, "cuStreamQuery"));
  auto cuCtxSync_p = reinterpret_cast<CuCtxSyncFn>(sym(cu, "cuCtxSynchronize"));

  if (!cuInit_p || !cuDeviceGetCount_p || !cuDeviceGet_p || !cuDeviceGetName_p || !cuDeviceGetAttribute_p ||
      cuInit_p(0) != 0) {
    r.gpu_error = "CUDA driver initialization failed";
    return;
  }

  int count = 0;
  if (cuDeviceGetCount_p(&count) != 0 || count <= 0) {
    r.gpu_error = "no CUDA devices found";
    return;
  }

  // Optional NVML for PCIe gen/width, power limit, driver model
#if defined(_WIN32)
  auto load_nvml_w = []() -> HMODULE {
    if (HMODULE h = LoadLibraryW(L"nvml.dll")) return h;
    wchar_t sys_dir[MAX_PATH] = {};
    if (GetSystemDirectoryW(sys_dir, MAX_PATH) > 0) {
      if (HMODULE h = LoadLibraryW((std::wstring(sys_dir) + L"\\nvml.dll").c_str())) return h;
    }
    for (const wchar_t* env_k : {L"ProgramW6432", L"ProgramFiles"}) {
      DWORD need = GetEnvironmentVariableW(env_k, nullptr, 0);
      if (need == 0) continue;
      std::wstring base(static_cast<size_t>(need), L'\0');
      const DWORD got = GetEnvironmentVariableW(env_k, base.data(), need);
      if (got > 0 && got < need) {
        base.resize(static_cast<size_t>(got));
        if (HMODULE h = LoadLibraryW((base + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll").c_str())) return h;
      }
    }
    return nullptr;
  };
  LibGuard nvml_guard{load_nvml_w()};
  HMODULE nvml = nvml_guard.h;
#else
  LibGuard nvml_guard{dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL)};
  void* nvml = nvml_guard.h;
#endif
  using NvmlDevice = struct nvmlDevice_st*;
  struct NvmlMem { unsigned long long total, free, used; };
  struct NvmlProcV1 { unsigned int pid; unsigned long long used_gpu_memory; };
  struct NvmlProcV2 {
    unsigned int pid;
    unsigned long long used_gpu_memory;
    unsigned int gpu_instance_id;
    unsigned int compute_instance_id;
  };
  auto nvmlInit_p = reinterpret_cast<int (*)()>(sym(nvml, "nvmlInit_v2"));
  auto nvmlShutdown_p = reinterpret_cast<int (*)()>(sym(nvml, "nvmlShutdown"));
  auto nvmlByPci_p = reinterpret_cast<int (*)(const char*, NvmlDevice*)>(sym(nvml, "nvmlDeviceGetHandleByPciBusId_v2"));
  auto nvmlMem_p = reinterpret_cast<int (*)(NvmlDevice, NvmlMem*)>(sym(nvml, "nvmlDeviceGetMemoryInfo"));
  auto nvmlCurGen_p = reinterpret_cast<int (*)(NvmlDevice, unsigned*)>(sym(nvml, "nvmlDeviceGetCurrPcieLinkGeneration"));
  auto nvmlCurWid_p = reinterpret_cast<int (*)(NvmlDevice, unsigned*)>(sym(nvml, "nvmlDeviceGetCurrPcieLinkWidth"));
  auto nvmlMaxGen_p = reinterpret_cast<int (*)(NvmlDevice, unsigned*)>(sym(nvml, "nvmlDeviceGetMaxPcieLinkGeneration"));
  auto nvmlMaxWid_p = reinterpret_cast<int (*)(NvmlDevice, unsigned*)>(sym(nvml, "nvmlDeviceGetMaxPcieLinkWidth"));
  auto nvmlPower_p = reinterpret_cast<int (*)(NvmlDevice, unsigned*)>(sym(nvml, "nvmlDeviceGetPowerManagementLimit"));
  auto nvmlClock_p = reinterpret_cast<int (*)(NvmlDevice, int, unsigned*)>(sym(nvml, "nvmlDeviceGetClockInfo"));
  auto nvmlDriverModel_p = reinterpret_cast<int (*)(NvmlDevice, int*, int*)>(sym(nvml, "nvmlDeviceGetDriverModel"));
  auto nvmlComputeMode_p = reinterpret_cast<int (*)(NvmlDevice, int*)>(sym(nvml, "nvmlDeviceGetComputeMode"));
  auto nvmlProcsV2_p = reinterpret_cast<int (*)(NvmlDevice, unsigned int*, NvmlProcV2*)>(
      sym(nvml, "nvmlDeviceGetComputeRunningProcesses_v3"));
  if (!nvmlProcsV2_p) {
    nvmlProcsV2_p = reinterpret_cast<int (*)(NvmlDevice, unsigned int*, NvmlProcV2*)>(
        sym(nvml, "nvmlDeviceGetComputeRunningProcesses_v2"));
  }
  auto nvmlProcsV1_p = nvmlProcsV2_p
                           ? nullptr
                           : reinterpret_cast<int (*)(NvmlDevice, unsigned int*, NvmlProcV1*)>(
                                 sym(nvml, "nvmlDeviceGetComputeRunningProcesses"));
  const bool nvml_ok = nvmlInit_p && nvmlByPci_p && nvmlInit_p() == 0;
  struct NvmlShutdownGuard {
    bool active;
    int (*fn)();
    ~NvmlShutdownGuard() { if (active && fn) fn(); }
  } nvml_sd{nvml_ok, nvmlShutdown_p};
#if defined(_WIN32)
  const unsigned int self_pid = static_cast<unsigned int>(::GetCurrentProcessId());
#else
  const unsigned int self_pid = static_cast<unsigned int>(::getpid());
#endif
  auto nvml_busy_other = [&](NvmlDevice nh) -> bool {
    if (nvmlProcsV2_p) {
      std::vector<NvmlProcV2> infos(32);
      unsigned int cnt = static_cast<unsigned int>(infos.size());
      int rc = nvmlProcsV2_p(nh, &cnt, infos.data());
      if (rc == 7 && cnt > infos.size()) {
        infos.resize(std::min<size_t>(static_cast<size_t>(cnt) + 16, 4096));
        cnt = static_cast<unsigned int>(infos.size());
        rc = nvmlProcsV2_p(nh, &cnt, infos.data());
      }
      if (rc != 0 || cnt == 0) return false;
      cnt = std::min<unsigned int>(cnt, static_cast<unsigned int>(infos.size()));
      for (unsigned int k = 0; k < cnt; ++k) {
        if (infos[k].pid == self_pid) return false;
      }
      return true;
    }
    if (nvmlProcsV1_p) {
      std::vector<NvmlProcV1> infos(32);
      unsigned int cnt = static_cast<unsigned int>(infos.size());
      int rc = nvmlProcsV1_p(nh, &cnt, infos.data());
      if (rc == 7 && cnt > infos.size()) {
        infos.resize(std::min<size_t>(static_cast<size_t>(cnt) + 16, 4096));
        cnt = static_cast<unsigned int>(infos.size());
        rc = nvmlProcsV1_p(nh, &cnt, infos.data());
      }
      if (rc != 0 || cnt == 0) return false;
      cnt = std::min<unsigned int>(cnt, static_cast<unsigned int>(infos.size()));
      for (unsigned int k = 0; k < cnt; ++k) {
        if (infos[k].pid == self_pid) return false;
      }
      return true;
    }
    return false;
  };

  int drv_ver = 0;
  if (cuDriverGetVersion_p) (void)cuDriverGetVersion_p(&drv_ver);
  for (int i = 0; i < count; ++i) {
    int dev = 0;
    if (cuDeviceGet_p(&dev, i) != 0) continue;
    GpuInfo g;
    g.index = i;
    g.driver_version = drv_ver;
    char name_buf[256] = {};
    if (cuDeviceGetName_p(name_buf, sizeof(name_buf), dev) == 0) g.name = name_buf;
    if (cuDeviceGetUuid_p) {
      unsigned char u[16] = {};
      if (cuDeviceGetUuid_p(u, dev) == 0) {
        char us[64];
        std::snprintf(us, sizeof(us), "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                      u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
        g.uuid = us;
      }
    }
    auto attr = [&](int id) -> int {
      int v = 0;
      cuDeviceGetAttribute_p(&v, id, dev);
      return v;
    };
    const int dom = attr(50), bus = attr(33), d_id = attr(34);
    char pci_buf[32];
    std::snprintf(pci_buf, sizeof(pci_buf), "%04x:%02x:%02x.0", dom, bus, d_id);
    g.pci_bus_id = pci_buf;
    g.cc_major = attr(75);
    g.cc_minor = attr(76);
    g.sm_count = attr(16);
    g.sm_clock_max_mhz = attr(13) / 1000;
    g.sm_clock_cur_mhz = g.sm_clock_max_mhz;
    g.mem_clock_max_mhz = attr(36) / 1000;
    g.integrated = (attr(18) != 0);

    bool have_nvml_mem = false;
    NvmlDevice nh_dev = nullptr;
    if (nvml_ok) {
      NvmlDevice nh = nullptr;
      if (nvmlByPci_p(g.pci_bus_id.c_str(), &nh) == 0 && nh) {
        nh_dev = nh;
        if (nvmlComputeMode_p) {
          int cm = 0;
          if (nvmlComputeMode_p(nh, &cm) == 0) {
            if (cm == 2) {
              g.error = "compute mode PROHIBITED";
            } else if ((cm == 1 || cm == 3) && nvml_busy_other(nh)) {
              g.error = "compute mode EXCLUSIVE (busy)";
            }
          }
        }
        NvmlMem nm{};
        if (nvmlMem_p && nvmlMem_p(nh, &nm) == 0) {
          g.vram_total = nm.total;
          g.vram_free = nm.free;
          have_nvml_mem = true;
        }
        unsigned v = 0;
        if (nvmlCurGen_p && nvmlCurGen_p(nh, &v) == 0) g.pcie_gen = static_cast<int>(v);
        if (nvmlCurWid_p && nvmlCurWid_p(nh, &v) == 0) g.pcie_width = static_cast<int>(v);
        if (nvmlMaxGen_p && nvmlMaxGen_p(nh, &v) == 0) g.pcie_gen_max = static_cast<int>(v);
        if (nvmlMaxWid_p && nvmlMaxWid_p(nh, &v) == 0) g.pcie_width_max = static_cast<int>(v);
        if (nvmlPower_p && nvmlPower_p(nh, &v) == 0) g.power_limit_w = static_cast<double>(v) / 1000.0;
        if (nvmlClock_p && nvmlClock_p(nh, 1, &v) == 0 && v > 0) g.sm_clock_cur_mhz = static_cast<int>(v);
        int cur_dm = 0, pend_dm = 0;
        if (nvmlDriverModel_p && nvmlDriverModel_p(nh, &cur_dm, &pend_dm) == 0)
          g.driver_model = cur_dm == 0 ? "WDDM" : cur_dm == 1 ? "TCC" : cur_dm == 2 ? "MCDM" : "?";
      }
    }
#if defined(_WIN32)
    if (g.driver_model.empty()) {
      g.driver_model = attr(35) ? "TCC" : "WDDM";
    }
#endif

    const bool dev_selected =
        o.devices.empty() || std::find(o.devices.begin(), o.devices.end(), i) != o.devices.end();
    void* ctx = nullptr;
    if (g.error.empty() && dev_selected && (o.measure_links || !have_nvml_mem) &&
        cuCtxCreate_p && cuCtxCreate_p(&ctx, 0x04u /*CU_CTX_MAP_HOST*/, dev) == 0 && ctx) {
      size_t fr = 0, tot = 0;
      if (cuMemGetInfo_p && cuMemGetInfo_p(&fr, &tot) == 0) {
        g.vram_free = fr;
        g.vram_total = tot;
      }
      if (o.measure_links && g.vram_free >= (32ull << 20) && cuMemAlloc_p && cuMemFree_p &&
          cuMemHostAlloc_p && cuMemFreeHost_p &&
          cuMemcpyHtoDAsync_p && cuMemcpyDtoHAsync_p && cuEventCreate_p && cuEventDestroy_p &&
          cuEventRecord_p && cuEventSync_p && cuEventElapsed_p) {
        LinkMeasure lm;
        lm.gpu = g.index;
        const std::vector<int> eff_cpus = effective_probe_cpus(o);
        const std::set<int> eff_set(eff_cpus.begin(), eff_cpus.end());
        const platform::LogicalCpu* chosen = nullptr;
        for (const auto& c : r.cpu.cpus) {
          if (!eff_set.empty() && !eff_set.count(c.id)) continue;
          if (!chosen) chosen = &c;
          if (g.numa_node < 0 || c.numa_node == g.numa_node) { chosen = &c; break; }
        }
        AffinityGuard aff_guard;
        if (chosen && platform::pin_current_thread(*chosen)) lm.handshake_cpu = chosen->id;

        constexpr size_t kAlign1M = (1ull << 20) - 1;
        size_t link_bytes = std::min<size_t>(128ull << 20, (g.vram_free / 4) & ~kAlign1M);
        size_t hbm_bytes = std::min<size_t>(256ull << 20, (g.vram_free / 3) & ~kAlign1M);
        size_t dev_bytes = std::max(link_bytes, hbm_bytes);
        void* h_buf = nullptr;
        uint64_t d_buf = 0;
        void *e0 = nullptr, *e1 = nullptr;
        if (link_bytes > 0 && dev_bytes > 0 &&
            cuMemHostAlloc_p(&h_buf, link_bytes, 0) == 0 && cuMemAlloc_p(&d_buf, dev_bytes) == 0 &&
            cuEventCreate_p(&e0, 0) == 0 && cuEventCreate_p(&e1, 0) == 0) {
          std::memset(h_buf, 1, link_bytes);
          constexpr int passes = 4;
          cuMemcpyHtoDAsync_p(d_buf, h_buf, link_bytes, nullptr);
          cuEventRecord_p(e0, nullptr);
          for (int p = 0; p < passes; ++p) cuMemcpyHtoDAsync_p(d_buf, h_buf, link_bytes, nullptr);
          cuEventRecord_p(e1, nullptr);
          cuEventSync_p(e1);
          float ms = 0;
          cuEventElapsed_p(&ms, e0, e1);
          if (ms > 0) lm.h2d_gbs = static_cast<double>(link_bytes) * passes / (ms * 1e-3) / 1e9;

          cuMemcpyDtoHAsync_p(h_buf, d_buf, link_bytes, nullptr);
          cuEventRecord_p(e0, nullptr);
          for (int p = 0; p < passes; ++p) cuMemcpyDtoHAsync_p(h_buf, d_buf, link_bytes, nullptr);
          cuEventRecord_p(e1, nullptr);
          cuEventSync_p(e1);
          ms = 0;
          cuEventElapsed_p(&ms, e0, e1);
          if (ms > 0) lm.d2h_gbs = static_cast<double>(link_bytes) * passes / (ms * 1e-3) / 1e9;

          if (cuMemcpyDtoDAsync_p && hbm_bytes >= (2ull << 20)) {
            const size_t half = hbm_bytes / 2;
            const uint64_t d0 = d_buf;
            const uint64_t d1 = d_buf + half;
            const int wake_ms = probe_hbm_wake_ms_host();
            if (wake_ms > 0) {
              const int sub_burst = std::max<int>(4, static_cast<int>((1ull << 30) / std::max<size_t>(half, 1ull << 20)));
              cuEventRecord_p(e0, nullptr);
              for (int rep = 0; rep < 32; ++rep) {
                for (int b = 0; b < sub_burst; ++b) cuMemcpyDtoDAsync_p(d1, d0, half, nullptr);
                cuEventRecord_p(e1, nullptr);
                cuEventSync_p(e1);
                float wms = 0.0f;
                cuEventElapsed_p(&wms, e0, e1);
                if (wms >= static_cast<float>(wake_ms)) break;
              }
            }
            if (nh_dev && nvmlClock_p) {
              unsigned v = 0;
              if (nvmlClock_p(nh_dev, 1, &v) == 0 && v > 0) g.sm_clock_cur_mhz = static_cast<int>(v);
            }
            constexpr int hbm_passes = 2;
            if (cuMemcpyDtoDAsync_p(d1, d0, half, nullptr) == 0) {
              cuEventRecord_p(e0, nullptr);
              for (int p = 0; p < hbm_passes; ++p) cuMemcpyDtoDAsync_p(d1, d0, half, nullptr);
              cuEventRecord_p(e1, nullptr);
              cuEventSync_p(e1);
              ms = 0;
              cuEventElapsed_p(&ms, e0, e1);
              if (ms > 0) lm.hbm_gbs = 2.0 * static_cast<double>(half) * hbm_passes / (ms * 1e-3) / 1e9;
            }
          }

          if (cuMemcpyHtoD_p && cuCtxSync_p) {
            constexpr int small_reps = 64;
            cuMemcpyHtoD_p(d_buf, h_buf, 4096);
            cuCtxSync_p();
            const uint64_t t0 = platform::now_ns();
            for (int k = 0; k < small_reps; ++k) cuMemcpyHtoD_p(d_buf, h_buf, 4096);
            cuCtxSync_p();
            lm.small_copy_us = static_cast<double>(platform::now_ns() - t0) * 1e-3 / small_reps;
          }

          // Mapped word RTT via PTX JIT if available
          if (cuModuleLoadData_p && cuModuleUnload_p && cuModuleGetFunc_p && cuLaunchKernel_p && cuMemHostGetDevPtr_p) {
            static const char* kHandshakePtx =
                ".version 6.4\n"
                ".target sm_60\n"
                ".address_size 64\n"
                ".visible .entry handshake_echo(.param .u64 p_words, .param .u32 p_n) {\n"
                "  .reg .pred %p<3>;\n"
                "  .reg .b32 %r<6>;\n"
                "  .reg .b64 %rd<6>;\n"
                "  ld.param.u64 %rd1, [p_words];\n"
                "  ld.param.u32 %r1, [p_n];\n"
                "  mov.u32 %r2, 1;\n"
                "L_outer:\n"
                "  setp.gt.u32 %p1, %r2, %r1;\n"
                "  @%p1 bra L_done;\n"
                "  mov.u64 %rd2, %globaltimer;\n"
                "L_spin:\n"
                "  ld.volatile.global.u32 %r3, [%rd1];\n"
                "  setp.eq.u32 %p2, %r3, %r2;\n"
                "  @%p2 bra L_got;\n"
                "  mov.u64 %rd3, %globaltimer;\n"
                "  sub.u64 %rd4, %rd3, %rd2;\n"
                "  setp.gt.u64 %p2, %rd4, 1000000000;\n"
                "  @%p2 bra L_done;\n"
                "  bra L_spin;\n"
                "L_got:\n"
                "  membar.sys;\n"
                "  st.volatile.global.u32 [%rd1 + 64], %r2;\n"
                "  membar.sys;\n"
                "  add.u32 %r2, %r2, 1;\n"
                "  bra L_outer;\n"
                "L_done:\n"
                "  ret;\n"
                "}\n";
            void* mod = nullptr;
            void* fn = nullptr;
            void* hs_host = nullptr;
            uint64_t hs_dev = 0;
            if (cuModuleLoadData_p(&mod, kHandshakePtx) == 0 && mod &&
                cuModuleGetFunc_p(&fn, mod, "handshake_echo") == 0 && fn &&
                cuMemHostAlloc_p(&hs_host, 128, 0x02u /*CU_MEMHOSTALLOC_DEVICEMAP*/) == 0 &&
                cuMemHostGetDevPtr_p(&hs_dev, hs_host, 0) == 0) {
              std::memset(hs_host, 0, 128);
              auto* req_p = reinterpret_cast<uint32_t*>(hs_host);
              auto* rep_p = reinterpret_cast<uint32_t*>(static_cast<char*>(hs_host) + 64);
              constexpr int warm = 16, samples = 128;
              int total_n = warm + samples;
              void* args[2] = {&hs_dev, &total_n};
              if (cuLaunchKernel_p(fn, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr) == 0) {
                if (cuStreamQuery_p) (void)cuStreamQuery_p(nullptr);  // flush Windows WDDM command buffer before spinning
                std::vector<double> times;
                times.reserve(samples);
                for (int s_i = 1; s_i <= total_n; ++s_i) {
                  const uint64_t t0 = platform::now_ns();
                  std::atomic_ref<uint32_t>(*req_p).store(static_cast<uint32_t>(s_i), std::memory_order_release);
                  bool timeout = false;
                  while (std::atomic_ref<uint32_t>(*rep_p).load(std::memory_order_acquire) != static_cast<uint32_t>(s_i)) {
                    if (platform::now_ns() - t0 > 1000000000ull) { timeout = true; break; }
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                  }
                  const uint64_t t1 = platform::now_ns();
                  if (timeout) { lm.handshake_error = "mapped word RTT timeout"; break; }
                  if (s_i > warm) times.push_back(static_cast<double>(t1 - t0) * 1e-3);
                }
                if (cuCtxSync_p) cuCtxSync_p();
                if (lm.handshake_error.empty() && static_cast<int>(times.size()) == samples) {
                  std::sort(times.begin(), times.end());
                  lm.handshake_samples = samples;
                  lm.handshake_min_us = times.front();
                  lm.handshake_p50_us = (times[63] + times[64]) * 0.5;
                  lm.handshake_p99_us = times[126];
                  lm.handshake_max_us = times.back();
                }
              }
            }
            if (hs_host) cuMemFreeHost_p(hs_host);
            if (mod) cuModuleUnload_p(mod);
          }
        }
        if (e0) cuEventDestroy_p(e0);
        if (e1) cuEventDestroy_p(e1);
        if (d_buf) cuMemFree_p(d_buf);
        if (h_buf) cuMemFreeHost_p(h_buf);
        r.links.push_back(lm);
      }
      if (cuCtxDestroy_p) cuCtxDestroy_p(ctx);
    }
    r.gpus.push_back(std::move(g));
  }
}

std::string fingerprint(const Result& r) {
  const uint64_t cg_lim = platform::ram_probe().cg_limit;
  std::string s = r.engine_version + "|" + platform::build_id() + "|" + r.cpu.model + "|" + std::to_string(r.cpu.cpus.size()) + "|" +
                  std::to_string(r.mem.total >> 30) + "|" + std::to_string(r.mem.nodes.size()) + "|cg:" +
                  std::to_string(cg_lim >> 20);
  for (const auto& g : r.gpus) {
    const int gen_key = g.pcie_gen_max > 0 ? g.pcie_gen_max : g.pcie_gen;
    const int wid_key = g.pcie_width_max > 0 ? g.pcie_width_max : g.pcie_width;
    s += "|" + g.uuid + ":" + std::to_string(gen_key) + "x" + std::to_string(wid_key) + "(cur" +
         std::to_string(g.pcie_width) + "):" + std::to_string(g.driver_version) + ":" + g.driver_model + ":" +
         (g.integrated ? "1" : "0");
  }
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(h));
  return b;
}

std::string to_json(const Result& r) {
  constexpr int kProbeCacheSchemaVersion = 2;
  const uint64_t now_epoch = r.created_unix_sec > 0
                                 ? r.created_unix_sec
                                 : static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                                                             std::chrono::system_clock::now().time_since_epoch())
                                                             .count());
  const std::string bid = !r.build_id.empty() ? r.build_id : std::string(platform::build_id());
  JsonWriter j;
  j.begin_object();
  j.key("schema_version").value(r.schema_version > 0 ? r.schema_version : kProbeCacheSchemaVersion);
  j.key("build_id").value(bid).key("created_unix_sec").value(now_epoch);
  j.key("engine_version").value(r.engine_version).key("os").value(r.os).key("host").value(r.host);
  j.key("fingerprint").value(r.fingerprint).key("seconds").value(r.seconds);
  j.key("cpu").begin_object();
  j.key("vendor").value(r.cpu.vendor).key("model").value(r.cpu.model);
  j.key("logical").value(static_cast<int64_t>(r.cpu.cpus.size())).key("physical_cores").value(r.cpu.physical_cores);
  j.key("packages").value(r.cpu.packages).key("hybrid").value(r.cpu.hybrid).key("isa").value(isa_string(r.cpu.isa));
  int p = 0, e = 0;
  for (const auto& c : r.cpu.cpus) {
    p += c.kind == platform::CoreKind::Performance;
    e += c.kind == platform::CoreKind::Efficiency;
  }
  j.key("p_logical").value(p).key("e_logical").value(e);
  j.end_object();
  j.key("memory").begin_object();
  j.key("total").value(r.mem.total).key("available").value(r.mem.available).key("commit_limit").value(r.mem.commit_limit);
  j.key("nodes").begin_array();
  for (const auto& n : r.mem.nodes) {
    j.begin_object().key("id").value(n.id).key("cpus").value(static_cast<int64_t>(n.cpus.size()));
    j.key("mem_total").value(n.mem_total).key("mem_free").value(n.mem_free).end_object();
  }
  j.end_array().end_object();
  j.key("model_storage").begin_object().key("device").value(r.model_storage.device);
  j.key("kind").value(platform::storage_kind_name(r.model_storage.kind)).end_object();
  j.key("membw").begin_array();
  for (const auto& m : r.membw)
    j.begin_object().key("node").value(m.node).key("threads").value(m.threads).key("read_gbs").value(m.read_gbs).end_object();
  j.end_array();
  j.key("worker_bw_curve").begin_array();
  for (const auto& m : r.worker_bw_curve)
    j.begin_object().key("node").value(m.node).key("threads").value(m.threads).key("read_gbs").value(m.read_gbs).end_object();
  j.end_array();
  j.key("gpus").begin_array();
  for (const auto& g : r.gpus) {
    j.begin_object().key("index").value(g.index).key("name").value(g.name).key("uuid").value(g.uuid);
    j.key("pci").value(g.pci_bus_id).key("cc").value(std::to_string(g.cc_major) + "." + std::to_string(g.cc_minor));
    j.key("sm").value(g.sm_count).key("vram_total").value(g.vram_total).key("vram_free").value(g.vram_free);
    j.key("sm_clock_max_mhz").value(g.sm_clock_max_mhz).key("sm_clock_cur_mhz").value(g.sm_clock_cur_mhz)
        .key("mem_clock_max_mhz").value(g.mem_clock_max_mhz);
    j.key("pcie_gen").value(g.pcie_gen).key("pcie_width").value(g.pcie_width);
    j.key("pcie_gen_max").value(g.pcie_gen_max).key("pcie_width_max").value(g.pcie_width_max);
    j.key("numa_node").value(g.numa_node).key("power_limit_w").value(g.power_limit_w);
    j.key("driver_version").value(g.driver_version).key("integrated").value(g.integrated);
    j.key("driver_model").value(g.driver_model).key("error").value(g.error).end_object();
  }
  j.end_array();
  j.key("links").begin_array();
  for (const auto& l : r.links) {
    j.begin_object().key("gpu").value(l.gpu).key("h2d_gbs").value(l.h2d_gbs).key("d2h_gbs").value(l.d2h_gbs)
        .key("hbm_gbs").value(l.hbm_gbs).key("small_copy_us").value(l.small_copy_us);
    j.key("mapped_word_rtt").begin_object().key("cpu").value(l.handshake_cpu).key("samples").value(l.handshake_samples);
    j.key("min_us").value(l.handshake_min_us).key("p50_us").value(l.handshake_p50_us);
    j.key("p99_us").value(l.handshake_p99_us).key("max_us").value(l.handshake_max_us);
    j.key("error").value(l.handshake_error).end_object().end_object();
  }
  j.end_array();
  j.key("gpu_error").value(r.gpu_error);
  j.end_object();
  return j.str();
}

namespace {

std::string env_string(const char* name) {
#if defined(_WIN32)
  char* buf = nullptr;
  size_t len = 0;
  if (_dupenv_s(&buf, &len, name) == 0 && buf) {
    std::string s(buf);
    std::free(buf);
    return s;
  }
  return {};
#else
  const char* v = std::getenv(name);
  return v ? std::string(v) : std::string{};
#endif
}

struct JVal {
  enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
  bool b = false;
  double num = 0.0;
  int64_t i64 = 0;
  uint64_t u64 = 0;
  bool has_i64 = false;
  bool has_u64 = false;
  std::string str;
  std::vector<JVal> arr;
  std::map<std::string, JVal> obj;

  const JVal* get(const char* k) const {
    if (kind != Obj) return nullptr;
    auto it = obj.find(k);
    return it == obj.end() ? nullptr : &it->second;
  }
  std::string get_str(const char* k, std::string_view def = {}) const {
    const JVal* v = get(k);
    return (v && v->kind == Str) ? v->str : std::string(def);
  }
  double get_f64(const char* k, double def = 0.0) const {
    const JVal* v = get(k);
    return (v && v->kind == Num) ? v->num : def;
  }
  int get_int(const char* k, int def = 0) const {
    const JVal* v = get(k);
    if (!v || v->kind != Num) return def;
    if (v->has_i64) return static_cast<int>(std::clamp<int64_t>(v->i64, -2147483647LL - 1LL, 2147483647LL));
    return (v->num >= -2147483648.0 && v->num <= 2147483647.0) ? static_cast<int>(v->num) : def;
  }
  uint64_t get_u64(const char* k, uint64_t def = 0) const {
    const JVal* v = get(k);
    if (!v || v->kind != Num) return def;
    if (v->has_u64) return v->u64;
    if (v->has_i64 && v->i64 >= 0) return static_cast<uint64_t>(v->i64);
    if (std::isfinite(v->num) && v->num >= 0.0 && v->num < 18446744073709551616.0)
      return static_cast<uint64_t>(v->num);
    return def;
  }
  bool get_bool(const char* k, bool def = false) const {
    const JVal* v = get(k);
    return (v && v->kind == Bool) ? v->b : def;
  }
};

struct JParser {
  std::string_view s;
  size_t p = 0;

  void skip_ws() {
    while (p < s.size()) {
      const char c = s[p];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
        ++p;
      else
        break;
    }
  }

  static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  }

  bool parse_str(std::string& out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
      const unsigned char c = static_cast<unsigned char>(s[p++]);
      if (c == '"') return true;
      if (c < 0x20u) return false;
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        continue;
      }
      if (p >= s.size()) return false;
      const char esc = s[p++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (p + 4 > s.size()) return false;
          int cp = 0;
          for (int k = 0; k < 4; ++k) {
            const int hv = hex_val(s[p + static_cast<size_t>(k)]);
            if (hv < 0) return false;
            cp = (cp << 4) | hv;
          }
          p += 4;
          if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
          } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          }
          break;
        }
        default:
          return false;
      }
    }
    return false;
  }

  bool parse_num(JVal& out) {
    const size_t start = p;
    if (p < s.size() && s[p] == '-') ++p;
    if (p >= s.size()) return false;
    if (s[p] == '0') {
      ++p;
    } else if (s[p] >= '1' && s[p] <= '9') {
      while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    } else {
      return false;
    }
    bool is_float = false;
    if (p < s.size() && s[p] == '.') {
      is_float = true;
      ++p;
      if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
      while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    }
    if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
      is_float = true;
      ++p;
      if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
      if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
      while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    }
    const std::string_view tok = s.substr(start, p - start);
    if (tok.size() > 64) return false;
    double dv = 0.0;
    const auto res_d = std::from_chars(tok.data(), tok.data() + tok.size(), dv);
    if (res_d.ec != std::errc{} || res_d.ptr != tok.data() + tok.size() || !std::isfinite(dv)) return false;
    out.kind = JVal::Num;
    out.num = dv;
    if (!is_float) {
      if (tok[0] != '-') {
        uint64_t uv = 0;
        const auto res_u = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
        if (res_u.ec == std::errc{} && res_u.ptr == tok.data() + tok.size()) {
          out.u64 = uv;
          out.has_u64 = true;
        }
      }
      int64_t iv = 0;
      const auto res_i = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
      if (res_i.ec == std::errc{} && res_i.ptr == tok.data() + tok.size()) {
        out.i64 = iv;
        out.has_i64 = true;
      }
    }
    return true;
  }

  bool parse_val(JVal& out, int depth) {
    if (depth > 32) return false;
    skip_ws();
    if (p >= s.size()) return false;
    const char c = s[p];
    if (c == '"') {
      out.kind = JVal::Str;
      return parse_str(out.str);
    }
    if (c == '{') {
      ++p;
      out.kind = JVal::Obj;
      skip_ws();
      if (p < s.size() && s[p] == '}') {
        ++p;
        return true;
      }
      size_t count = 0;
      while (p < s.size()) {
        if (++count > 4096) return false;
        skip_ws();
        std::string key;
        if (!parse_str(key)) return false;
        skip_ws();
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        JVal val;
        if (!parse_val(val, depth + 1)) return false;
        out.obj[std::move(key)] = std::move(val);
        skip_ws();
        if (p >= s.size()) return false;
        if (s[p] == '}') {
          ++p;
          return true;
        }
        if (s[p] != ',') return false;
        ++p;
      }
      return false;
    }
    if (c == '[') {
      ++p;
      out.kind = JVal::Arr;
      skip_ws();
      if (p < s.size() && s[p] == ']') {
        ++p;
        return true;
      }
      size_t count = 0;
      while (p < s.size()) {
        if (++count > 16384) return false;
        JVal elem;
        if (!parse_val(elem, depth + 1)) return false;
        out.arr.push_back(std::move(elem));
        skip_ws();
        if (p >= s.size()) return false;
        if (s[p] == ']') {
          ++p;
          return true;
        }
        if (s[p] != ',') return false;
        ++p;
      }
      return false;
    }
    if (c == 't') {
      if (s.substr(p, 4) != "true") return false;
      p += 4;
      out.kind = JVal::Bool;
      out.b = true;
      return true;
    }
    if (c == 'f') {
      if (s.substr(p, 5) != "false") return false;
      p += 5;
      out.kind = JVal::Bool;
      out.b = false;
      return true;
    }
    if (c == 'n') {
      if (s.substr(p, 4) != "null") return false;
      p += 4;
      out.kind = JVal::Null;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_num(out);
    return false;
  }
};

void parse_isa_flags(std::string_view s, platform::IsaFlags& f) {
  f = {};
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && s[i] == ' ') ++i;
    const size_t j = s.find(' ', i);
    const std::string_view tok = s.substr(i, j == std::string_view::npos ? s.size() - i : j - i);
    if (tok == "sse4.2") f.sse42 = true;
    else if (tok == "avx") f.avx = true;
    else if (tok == "avx2") f.avx2 = true;
    else if (tok == "fma") f.fma = true;
    else if (tok == "f16c") f.f16c = true;
    else if (tok == "avxvnni") f.avxvnni = true;
    else if (tok == "avx512f") f.avx512f = true;
    else if (tok == "avx512dq") f.avx512dq = true;
    else if (tok == "avx512bw") f.avx512bw = true;
    else if (tok == "avx512vl") f.avx512vl = true;
    else if (tok == "avx512vnni") f.avx512vnni = true;
    else if (tok == "avx512bf16") f.avx512bf16 = true;
    else if (tok == "neon") f.neon = true;
    else if (tok == "dotprod") f.arm_dotprod = true;
    if (j == std::string_view::npos) break;
    i = j + 1;
  }
}

platform::StorageKind parse_storage_kind(std::string_view k) {
  for (auto cand : {platform::StorageKind::Unknown, platform::StorageKind::NVMe, platform::StorageKind::SataSsd,
                    platform::StorageKind::Hdd, platform::StorageKind::Network, platform::StorageKind::Other}) {
    if (k == platform::storage_kind_name(cand)) return cand;
  }
  return platform::StorageKind::Unknown;
}

void parse_bw_array(const JVal* arr_v, std::vector<MemBwMeasure>& dst) {
  dst.clear();
  if (!arr_v || arr_v->kind != JVal::Arr) return;
  dst.reserve(arr_v->arr.size());
  for (const auto& elem : arr_v->arr) {
    if (elem.kind != JVal::Obj) continue;
    MemBwMeasure m;
    m.node = elem.get_int("node", -1);
    m.threads = elem.get_int("threads", 0);
    m.read_gbs = elem.get_f64("read_gbs", 0.0);
    dst.push_back(m);
  }
}

}  // namespace

std::filesystem::path default_cache_path(const std::string& fp) {
  std::string safe_fp;
  safe_fp.reserve(fp.size());
  for (unsigned char c : fp) {
    if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '-')
      safe_fp.push_back(static_cast<char>(c));
  }
  if (safe_fp.empty()) safe_fp = "default";
  const std::string fname = "probe_" + safe_fp + ".json";

  const std::string custom = env_string("VX_PROBE_CACHE_DIR");
  if (!custom.empty()) return std::filesystem::path(custom) / fname;

#if defined(_WIN32)
  const std::string local_app = env_string("LOCALAPPDATA");
  if (!local_app.empty()) return std::filesystem::path(local_app) / "voltaxceed" / fname;
  const std::string user_prof = env_string("USERPROFILE");
  if (!user_prof.empty()) return std::filesystem::path(user_prof) / ".cache" / "voltaxceed" / fname;
#else
  const std::string xdg = env_string("XDG_CACHE_HOME");
  if (!xdg.empty()) return std::filesystem::path(xdg) / "voltaxceed" / fname;
  const std::string home = env_string("HOME");
  if (!home.empty()) return std::filesystem::path(home) / ".cache" / "voltaxceed" / fname;
#endif
  const auto fallback = platform::cache_dir();
  return fallback.empty() ? std::filesystem::path(fname) : (fallback / fname);
}

bool from_json(std::string_view json, Result& out) {
  if (json.empty() || json.size() > (16u << 20)) return false;
  JParser parser{json, 0};
  JVal root;
  if (!parser.parse_val(root, 0)) return false;
  parser.skip_ws();
  if (parser.p != json.size() || root.kind != JVal::Obj) return false;
  if (!root.get("fingerprint") && !root.get("engine_version")) return false;

  Result r;
  r.schema_version = root.get_int("schema_version", 0);
  r.build_id = root.get_str("build_id");
  r.created_unix_sec = root.get_u64("created_unix_sec", 0);
  r.engine_version = root.get_str("engine_version");
  r.os = root.get_str("os");
  r.host = root.get_str("host");
  r.fingerprint = root.get_str("fingerprint");
  r.seconds = root.get_f64("seconds", 0.0);
  r.gpu_error = root.get_str("gpu_error");

  if (const JVal* cv = root.get("cpu"); cv && cv->kind == JVal::Obj) {
    r.cpu.vendor = cv->get_str("vendor");
    r.cpu.model = cv->get_str("model");
    r.cpu.physical_cores = cv->get_int("physical_cores", 0);
    r.cpu.packages = cv->get_int("packages", 0);
    r.cpu.hybrid = cv->get_bool("hybrid", false);
    parse_isa_flags(cv->get_str("isa"), r.cpu.isa);
    const int n_log = std::clamp(cv->get_int("logical", 0), 0, 16384);
    const int p_log = std::clamp(cv->get_int("p_logical", 0), 0, n_log);
    const int e_log = std::clamp(cv->get_int("e_logical", 0), 0, n_log - p_log);
    r.cpu.cpus.resize(static_cast<size_t>(n_log));
    for (int i = 0; i < n_log; ++i) {
      r.cpu.cpus[static_cast<size_t>(i)].id = i;
      r.cpu.cpus[static_cast<size_t>(i)].core = i;
      if (i < p_log) r.cpu.cpus[static_cast<size_t>(i)].kind = platform::CoreKind::Performance;
      else if (i < p_log + e_log) r.cpu.cpus[static_cast<size_t>(i)].kind = platform::CoreKind::Efficiency;
    }
  }

  if (const JVal* mv = root.get("memory"); mv && mv->kind == JVal::Obj) {
    r.mem.total = mv->get_u64("total", 0);
    r.mem.available = mv->get_u64("available", 0);
    r.mem.commit_limit = mv->get_u64("commit_limit", 0);
    if (const JVal* nv = mv->get("nodes"); nv && nv->kind == JVal::Arr) {
      r.mem.nodes.reserve(nv->arr.size());
      for (const auto& elem : nv->arr) {
        if (elem.kind != JVal::Obj) continue;
        platform::NumaNode nd;
        nd.id = elem.get_int("id", 0);
        const int n_cpus = std::clamp(elem.get_int("cpus", 0), 0, 16384);
        nd.cpus.resize(static_cast<size_t>(n_cpus), 0);
        nd.mem_total = elem.get_u64("mem_total", 0);
        nd.mem_free = elem.get_u64("mem_free", 0);
        r.mem.nodes.push_back(std::move(nd));
      }
    }
  }

  if (const JVal* sv = root.get("model_storage"); sv && sv->kind == JVal::Obj) {
    r.model_storage.device = sv->get_str("device");
    r.model_storage.kind = parse_storage_kind(sv->get_str("kind"));
  }

  parse_bw_array(root.get("membw"), r.membw);
  parse_bw_array(root.get("worker_bw_curve"), r.worker_bw_curve);

  if (const JVal* gv_arr = root.get("gpus"); gv_arr && gv_arr->kind == JVal::Arr) {
    r.gpus.reserve(gv_arr->arr.size());
    for (const auto& gv : gv_arr->arr) {
      if (gv.kind != JVal::Obj) continue;
      GpuInfo g;
      g.index = gv.get_int("index", -1);
      g.name = gv.get_str("name");
      g.uuid = gv.get_str("uuid");
      g.pci_bus_id = gv.get_str("pci");
      const std::string cc_s = gv.get_str("cc");
      if (!cc_s.empty()) {
        const size_t dot = cc_s.find('.');
        if (dot != std::string::npos) {
          int maj = 0, minv = 0;
          std::from_chars(cc_s.data(), cc_s.data() + dot, maj);
          std::from_chars(cc_s.data() + dot + 1, cc_s.data() + cc_s.size(), minv);
          g.cc_major = maj;
          g.cc_minor = minv;
        }
      }
      g.sm_count = gv.get_int("sm", 0);
      g.vram_total = gv.get_u64("vram_total", 0);
      g.vram_free = gv.get_u64("vram_free", 0);
      g.sm_clock_max_mhz = gv.get_int("sm_clock_max_mhz", 0);
      g.sm_clock_cur_mhz = gv.get_int("sm_clock_cur_mhz", g.sm_clock_max_mhz);
      g.mem_clock_max_mhz = gv.get_int("mem_clock_max_mhz", 0);
      g.pcie_gen = gv.get_int("pcie_gen", 0);
      g.pcie_width = gv.get_int("pcie_width", 0);
      g.pcie_gen_max = gv.get_int("pcie_gen_max", 0);
      g.pcie_width_max = gv.get_int("pcie_width_max", 0);
      g.numa_node = gv.get_int("numa_node", -1);
      g.power_limit_w = gv.get_f64("power_limit_w", 0.0);
      g.driver_version = gv.get_int("driver_version", 0);
      g.integrated = gv.get_bool("integrated", false);
      g.driver_model = gv.get_str("driver_model");
      g.error = gv.get_str("error");
      r.gpus.push_back(std::move(g));
    }
  }

  if (const JVal* lv_arr = root.get("links"); lv_arr && lv_arr->kind == JVal::Arr) {
    r.links.reserve(lv_arr->arr.size());
    for (const auto& lv : lv_arr->arr) {
      if (lv.kind != JVal::Obj) continue;
      LinkMeasure lm;
      lm.gpu = lv.get_int("gpu", -1);
      lm.h2d_gbs = lv.get_f64("h2d_gbs", 0.0);
      lm.d2h_gbs = lv.get_f64("d2h_gbs", 0.0);
      lm.hbm_gbs = lv.get_f64("hbm_gbs", 0.0);
      lm.small_copy_us = lv.get_f64("small_copy_us", 0.0);
      if (const JVal* hs = lv.get("mapped_word_rtt"); hs && hs->kind == JVal::Obj) {
        lm.handshake_cpu = hs->get_int("cpu", -1);
        lm.handshake_samples = hs->get_int("samples", 0);
        lm.handshake_min_us = hs->get_f64("min_us", 0.0);
        lm.handshake_p50_us = hs->get_f64("p50_us", 0.0);
        lm.handshake_p99_us = hs->get_f64("p99_us", 0.0);
        lm.handshake_max_us = hs->get_f64("max_us", 0.0);
        lm.handshake_error = hs->get_str("error");
      }
      r.links.push_back(std::move(lm));
    }
  }

  out = std::move(r);
  return true;
}

Result load_or_run_cached(const Options& o, GpuProbeFn gpu_fn, bool* from_cache) {
  if (from_cache) *from_cache = false;
  const uint64_t t_start = platform::now_ns();

  Options inv = o;
  inv.measure_memory = false;
  inv.measure_links = false;
  Result inv_r = probe_host(inv);
  if (gpu_fn) gpu_fn(inv_r, inv);
  inv_r.fingerprint = fingerprint(inv_r);
  inv_r.seconds = static_cast<double>(platform::now_ns() - t_start) * 1e-9;

  if (!o.measure_memory && !o.measure_links) return inv_r;

  const std::vector<int> eff_cpus = effective_probe_cpus(o);
  const std::set<int> eff_set(eff_cpus.begin(), eff_cpus.end());
  bool affinity_restricted = false;
  if (o.cpus.empty() && !eff_set.empty()) {
    for (const auto& c : inv_r.cpu.cpus) {
      if (!eff_set.count(c.id)) {
        affinity_restricted = true;
        break;
      }
    }
  }
  const std::string mask_suffix = affinity_restricted ? ("_mask_" + hash_cpu_mask_hex(eff_cpus)) : std::string{};

  constexpr int kProbeCacheSchemaVersion = 2;
  const uint64_t now_epoch = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
  uint64_t ttl_sec = 7ull * 86400ull;  // Default 7-day probe cache TTL
  if (const std::string ttl_env = env_string("VX_PROBE_CACHE_TTL_SEC"); !ttl_env.empty()) {
    const long long v = std::atoll(ttl_env.c_str());
    if (v >= 0) ttl_sec = static_cast<uint64_t>(v);
  }
  const std::string cur_build_id(platform::build_id());
  const bool cache_allowed =
      o.measure_memory && o.measure_links && env_string("VX_NO_PROBE_CACHE") != "1";
  std::vector<int> req_devs = o.devices;
  std::sort(req_devs.begin(), req_devs.end());
  req_devs.erase(std::unique(req_devs.begin(), req_devs.end()), req_devs.end());
  std::string dev_suffix;
  if (!req_devs.empty()) {
    dev_suffix = "_devs";
    for (int d : req_devs) dev_suffix += "_" + std::to_string(d);
  }
  auto write_cache_file = [](const std::filesystem::path& cpath, const Result& res) {
    std::error_code ec;
    if (!cpath.parent_path().empty()) std::filesystem::create_directories(cpath.parent_path(), ec);
    ec.clear();
#if defined(_WIN32)
    const unsigned long pid_tag = static_cast<unsigned long>(::GetCurrentProcessId());
#else
    const unsigned long pid_tag = static_cast<unsigned long>(::getpid());
#endif
    auto tmp_path = cpath;
    tmp_path += ".tmp." + std::to_string(pid_tag) + "." + std::to_string(platform::now_ns());
    bool wrote_ok = false;
    {
      std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
      if (ofs) {
        const std::string js = to_json(res);
        ofs.write(js.data(), static_cast<std::streamsize>(js.size()));
        ofs.flush();
        wrote_ok = static_cast<bool>(ofs);
      }
    }
    if (wrote_ok) {
      std::filesystem::rename(tmp_path, cpath, ec);
      if (ec) {
        ec.clear();
        std::filesystem::remove(cpath, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, cpath, ec);
        if (ec) std::filesystem::remove(tmp_path, ec);
      }
    } else {
      std::filesystem::remove(tmp_path, ec);
    }
  };
  auto is_transient_compute_mode_err = [](const std::string& e) {
    return e.rfind("compute mode ", 0) == 0;
  };
  auto is_vram_usable = [](const GpuInfo& g) {
    return g.vram_free == 0 ? (g.vram_total >= (32ull << 20)) : (g.vram_free >= (32ull << 20));
  };

  if (cache_allowed) {
    std::vector<std::filesystem::path> cand_cpaths;
    cand_cpaths.push_back(default_cache_path(inv_r.fingerprint + mask_suffix));
    if (!dev_suffix.empty()) {
      cand_cpaths.push_back(default_cache_path(inv_r.fingerprint + mask_suffix + dev_suffix));
    }
    for (const auto& cpath : cand_cpaths) {
      std::error_code ec;
      if (!std::filesystem::exists(cpath, ec) || ec) continue;
      std::ifstream ifs(cpath, std::ios::binary);
      if (!ifs) continue;
      std::ostringstream oss;
      oss << ifs.rdbuf();
      Result cached;
      const bool ok_parse = from_json(oss.str(), cached);
      const bool fresh_schema =
          ok_parse && cached.schema_version == kProbeCacheSchemaVersion && cached.build_id == cur_build_id &&
          cached.created_unix_sec > 0 &&
          (now_epoch < cached.created_unix_sec || (now_epoch - cached.created_unix_sec) <= ttl_sec);
      if (fresh_schema && cached.fingerprint == inv_r.fingerprint && !cached.membw.empty() &&
          cached.gpus.size() == inv_r.gpus.size()) {
        bool has_usable_gpu = false;
        bool uuids_match = true;
        bool hbm_sane = true;
        std::vector<int> missing_devs;
        for (size_t i = 0; i < inv_r.gpus.size(); ++i) {
          const int gidx = inv_r.gpus[i].index;
          const bool need_this =
              req_devs.empty() || std::find(req_devs.begin(), req_devs.end(), gidx) != req_devs.end();
          if (need_this && inv_r.gpus[i].error.empty() && is_vram_usable(inv_r.gpus[i])) {
            const bool found_lm = std::any_of(cached.links.begin(), cached.links.end(),
                                              [gidx](const LinkMeasure& lm) { return lm.gpu == gidx && lm.h2d_gbs > 0.0; });
            const bool prev_link_failed =
                req_devs.empty() && !found_lm && !cached.gpus[i].error.empty() &&
                !is_transient_compute_mode_err(cached.gpus[i].error);
            if (!prev_link_failed) {
              has_usable_gpu = true;
              if (!found_lm) missing_devs.push_back(gidx);
            }
          }
          if (cached.gpus[i].uuid != inv_r.gpus[i].uuid) {
            uuids_match = false;
            break;
          }
          if (!inv_r.gpus[i].integrated && inv_r.gpus[i].vram_total >= (15ull << 30) && inv_r.gpus[i].sm_count >= 56) {
            for (const auto& lm : cached.links) {
              if (lm.gpu == gidx && lm.hbm_gbs > 0.0 && lm.hbm_gbs < 200.0) {
                hbm_sane = false;
                break;
              }
            }
          }
        }
        const int expected_threads = static_cast<int>(one_per_core(inv_r.cpu, eff_cpus, -1).size());
        const bool cpus_match = !cached.membw.empty() && cached.membw.back().threads == expected_threads;
        if (uuids_match && cpus_match && hbm_sane) {
          cached.os = inv_r.os;
          cached.host = inv_r.host;
          cached.cpu = inv_r.cpu;
          cached.mem = inv_r.mem;
          cached.model_storage = inv_r.model_storage;
          cached.gpu_error = inv_r.gpu_error;
          for (size_t i = 0; i < inv_r.gpus.size(); ++i) {
            const int gidx = inv_r.gpus[i].index;
            const bool found_lm = std::any_of(cached.links.begin(), cached.links.end(),
                                              [gidx](const LinkMeasure& lm) { return lm.gpu == gidx && lm.h2d_gbs > 0.0; });
            cached.gpus[i].vram_free = inv_r.gpus[i].vram_free;
            cached.gpus[i].vram_total = inv_r.gpus[i].vram_total;
            if (!inv_r.gpus[i].error.empty()) {
              cached.gpus[i].error = inv_r.gpus[i].error;
            } else if (found_lm || is_transient_compute_mode_err(cached.gpus[i].error)) {
              cached.gpus[i].error.clear();
            }
            if (inv_r.gpus[i].sm_clock_cur_mhz > 0) cached.gpus[i].sm_clock_cur_mhz = inv_r.gpus[i].sm_clock_cur_mhz;
            if (inv_r.gpus[i].numa_node >= 0) cached.gpus[i].numa_node = inv_r.gpus[i].numa_node;
          }
          if (missing_devs.empty() && (!has_usable_gpu || !cached.links.empty())) {
            cached.seconds = static_cast<double>(platform::now_ns() - t_start) * 1e-9;
            if (from_cache) *from_cache = true;
            return cached;
          }
          if (!missing_devs.empty() && gpu_fn) {
            Options o_delta = o;
            o_delta.measure_memory = false;
            o_delta.measure_links = true;
            o_delta.devices = missing_devs;
            Result delta;
            delta.cpu = inv_r.cpu;
            delta.mem = inv_r.mem;
            gpu_fn(delta, o_delta);
            if (delta.gpu_error.empty() && delta.gpus.size() == cached.gpus.size()) {
              for (int mdev : missing_devs) {
                auto git = std::find_if(delta.gpus.begin(), delta.gpus.end(),
                                        [mdev](const GpuInfo& g) { return g.index == mdev; });
                auto cit = std::find_if(cached.gpus.begin(), cached.gpus.end(),
                                        [mdev](const GpuInfo& g) { return g.index == mdev; });
                if (cit == cached.gpus.end()) continue;
                if (git != delta.gpus.end()) {
                  *cit = *git;
                }
                auto lit = std::find_if(delta.links.begin(), delta.links.end(),
                                        [mdev](const LinkMeasure& lm) { return lm.gpu == mdev && lm.h2d_gbs > 0.0; });
                if (lit != delta.links.end() && cit->error.empty()) {
                  auto clit = std::find_if(cached.links.begin(), cached.links.end(),
                                           [mdev](const LinkMeasure& lm) { return lm.gpu == mdev; });
                  if (clit != cached.links.end()) *clit = *lit;
                  else cached.links.push_back(*lit);
                } else if (cit->error.empty()) {
                  cit->error = "link probe unavailable";
                }
              }
              cached.fingerprint = fingerprint(cached);
              cached.created_unix_sec = now_epoch;
              cached.seconds = static_cast<double>(platform::now_ns() - t_start) * 1e-9;
              if (o.cpus.empty() && cached.gpu_error.empty()) {
                write_cache_file(cpath, cached);
                if (cached.fingerprint != inv_r.fingerprint) {
                  write_cache_file(default_cache_path(cached.fingerprint + mask_suffix + dev_suffix), cached);
                }
              }
              return cached;
            }
          }
        }
      }
    }
  }

  Result r = probe_host(o);
  const uint64_t t_gpu0 = platform::now_ns();
  if (gpu_fn) gpu_fn(r, o);
  if (o.measure_links) {
    for (auto& g : r.gpus) {
      const bool need_this =
          req_devs.empty() || std::find(req_devs.begin(), req_devs.end(), g.index) != req_devs.end();
      if (need_this && g.error.empty() && is_vram_usable(g)) {
        const bool found_lm = std::any_of(r.links.begin(), r.links.end(),
                                          [gidx = g.index](const LinkMeasure& lm) { return lm.gpu == gidx && lm.h2d_gbs > 0.0; });
        if (!found_lm) g.error = "link probe unavailable";
      }
    }
  }
  r.seconds += static_cast<double>(platform::now_ns() - t_gpu0) * 1e-9;
  r.fingerprint = fingerprint(r);
  r.schema_version = kProbeCacheSchemaVersion;
  r.build_id = cur_build_id;
  r.created_unix_sec = now_epoch;

  if (cache_allowed && r.gpu_error.empty() && o.cpus.empty()) {
    write_cache_file(default_cache_path(r.fingerprint + mask_suffix + dev_suffix), r);
  }
  return r;
}

double interpolate_worker_bw_gbs(const std::vector<MemBwMeasure>& curve, int workers, int numa_node) {
  if (curve.empty() || workers <= 0) return 0.0;

  struct Pt {
    int w = 0;
    double sum_gbs = 0.0;
    int count = 0;
  };
  auto build_pts = [&](int filter_node, bool exact_node) {
    std::vector<Pt> pts;
    for (const auto& m : curve) {
      if (m.threads <= 0 || m.read_gbs < 0.0) continue;
      if (exact_node && m.node != filter_node) continue;
      auto it = std::find_if(pts.begin(), pts.end(), [&](const Pt& p) { return p.w == m.threads; });
      if (it == pts.end()) {
        pts.push_back({m.threads, m.read_gbs, 1});
      } else {
        it->sum_gbs += m.read_gbs;
        it->count += 1;
      }
    }
    std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) { return a.w < b.w; });
    return pts;
  };

  std::vector<Pt> pts;
  if (numa_node >= 0) {
    pts = build_pts(numa_node, true);
    if (pts.empty()) {
      for (const auto& m : curve) {
        if (m.threads <= 0 || m.read_gbs < 0.0 || m.node < 0) continue;
        auto it = std::find_if(pts.begin(), pts.end(), [&](const Pt& p) { return p.w == m.threads; });
        if (it == pts.end()) {
          pts.push_back({m.threads, m.read_gbs, 1});
        } else {
          it->sum_gbs += m.read_gbs;
          it->count += 1;
        }
      }
      std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) { return a.w < b.w; });
    }
  }
  if (pts.empty()) pts = build_pts(-1, false);
  if (pts.empty()) return 0.0;

  auto val = [](const Pt& p) { return p.sum_gbs / static_cast<double>(p.count); };
  if (workers <= pts.front().w) {
    if (pts.front().w <= 1 || workers == pts.front().w) return val(pts.front());
    return val(pts.front()) * (static_cast<double>(workers) / static_cast<double>(pts.front().w));
  }
  if (workers >= pts.back().w) return val(pts.back());

  for (size_t i = 0; i + 1 < pts.size(); ++i) {
    if (workers >= pts[i].w && workers <= pts[i + 1].w) {
      const double denom = static_cast<double>(pts[i + 1].w - pts[i].w);
      if (denom <= 0.0) return val(pts[i]);
      const double t = static_cast<double>(workers - pts[i].w) / denom;
      return val(pts[i]) + t * (val(pts[i + 1]) - val(pts[i]));
    }
  }
  return val(pts.back());
}

#ifndef CX_BRAND_NAME
#define CX_BRAND_NAME "CUDAXceed"
#endif
void print(const Result& r) {
  std::printf("%s probe %s  (%s, %s, %.1f s, fingerprint %s)\n", CX_BRAND_NAME, r.engine_version.c_str(), r.os.c_str(),
              r.host.c_str(), r.seconds, r.fingerprint.c_str());
  int p = 0, e = 0;
  std::set<int> pc, ec;
  for (const auto& c : r.cpu.cpus) {
    if (c.kind == platform::CoreKind::Performance) { ++p; pc.insert(c.core); }
    if (c.kind == platform::CoreKind::Efficiency) { ++e; ec.insert(c.core); }
  }
  std::printf("CPU   %s  %zu logical / %d cores / %d package(s)%s\n", r.cpu.model.c_str(), r.cpu.cpus.size(),
              r.cpu.physical_cores, r.cpu.packages, r.cpu.hybrid ? "  hybrid" : "");
  if (r.cpu.hybrid) std::printf("      P-cores %zu (%d logical), E-cores %zu (%d logical)\n", pc.size(), p, ec.size(), e);
  std::printf("      ISA: %s\n", isa_string(r.cpu.isa).c_str());
  std::printf("RAM   %.1f GB total, %.1f GB available", gb(r.mem.total), gb(r.mem.available));
  if (r.mem.commit_limit) std::printf(", commit limit %.1f GB", gb(r.mem.commit_limit));
  std::printf(", %zu NUMA node(s)\n", r.mem.nodes.size());
  for (const auto& m : r.membw) {
    if (m.node < 0) std::printf("      read bandwidth, all nodes: %.1f GB/s (%d threads)\n", m.read_gbs, m.threads);
    else std::printf("      read bandwidth, node %d: %.1f GB/s (%d threads)\n", m.node, m.read_gbs, m.threads);
  }
  if (!r.model_storage.device.empty() || r.model_storage.kind != platform::StorageKind::Unknown)
    std::printf("Disk  model files on %s (%s)%s\n", r.model_storage.device.c_str(), platform::storage_kind_name(r.model_storage.kind),
                r.model_storage.kind == platform::StorageKind::Hdd ? "  - an HDD cannot hold offloaded experts" : "");
  if (!r.gpu_error.empty()) std::printf("GPU   %s\n", r.gpu_error.c_str());
  for (const auto& g : r.gpus) {
    std::printf("GPU %d %s  %s  pci %s  cc %d.%d  %d SM  VRAM %.1f GB (%.1f free)\n", g.index, g.name.c_str(), g.uuid.c_str(),
                g.pci_bus_id.c_str(), g.cc_major, g.cc_minor, g.sm_count, gb(g.vram_total), gb(g.vram_free));
    std::printf("      PCIe gen %d x%d (max gen %d x%d), NUMA node %d, SM clock max %d MHz, power limit %.0f W%s%s\n", g.pcie_gen,
                g.pcie_width, g.pcie_gen_max, g.pcie_width_max, g.numa_node, g.sm_clock_max_mhz, g.power_limit_w,
                g.driver_model.empty() ? "" : ", driver model ", g.driver_model.c_str());
    if (!g.error.empty()) std::printf("      ERROR: %s\n", g.error.c_str());
    for (const auto& l : r.links)
      if (l.gpu == g.index) {
        if (l.hbm_gbs > 0.0)
          std::printf("      link: H2D %.2f GB/s, D2H %.2f GB/s, HBM %.0f GB/s, 4 KiB copy %.1f us\n", l.h2d_gbs,
                      l.d2h_gbs, l.hbm_gbs, l.small_copy_us);
        else
          std::printf("      link: H2D %.2f GB/s, D2H %.2f GB/s, 4 KiB copy %.1f us\n", l.h2d_gbs, l.d2h_gbs,
                      l.small_copy_us);
        if (l.handshake_samples > 0)
          std::printf("      mapped word RTT (CPU -> GPU -> CPU): min %.3f, p50 %.3f, p99 %.3f, max %.3f us; %d samples on CPU %d\n",
                      l.handshake_min_us, l.handshake_p50_us, l.handshake_p99_us, l.handshake_max_us, l.handshake_samples, l.handshake_cpu);
        else if (!l.handshake_error.empty()) std::printf("      mapped word RTT unavailable: %s\n", l.handshake_error.c_str());
      }
  }
}

}  // namespace vx::probe
