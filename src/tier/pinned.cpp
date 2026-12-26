// S5 pinned host arenas, see pinned.h.
#include "tier/pinned.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>

#include "core/error.h"

#if defined(__linux__)
#include <sys/mman.h>
#else
#include <malloc.h>
#endif

namespace vx::tier {
namespace {
constexpr uint64_t k2M = 2ull << 20;

#if defined(__linux__)
// Adapted from Strata (src/core/pinned.cu:60-86, 276-316, Copyright (c) 2026 Niko1221 and the Strata contributors, MIT
// License): by default advise MADV_HUGEPAGE on the 2 MiB-aligned arena (preserving baseline pinned pool behavior);
// when VX_THP=auto is set, skip MADV_HUGEPAGE when THP=[always]/[never] or when /proc/buddyinfo shows fewer than half
// the requested bytes in order >= 9 (2 MiB+) free blocks, avoiding synchronous direct compaction stalls on fragmented
// hosts. VX_THP=0 disables MADV_HUGEPAGE unconditionally.
bool should_use_madv_hugepage(uint64_t bytes) {
  const char* env = std::getenv("VX_THP");
  if (env && *env) {
    if (*env == '0') return false;
    if (*env == '1') return true;
    if (std::strcmp(env, "auto") != 0) return true;
  }
  {
    std::ifstream thp("/sys/kernel/mm/transparent_hugepage/enabled");
    std::string line;
    if (std::getline(thp, line)) {
      if (line.find("[always]") != std::string::npos || line.find("[never]") != std::string::npos) return false;
    }
  }
  bool sync_defrag = false;
  {
    std::ifstream df("/sys/kernel/mm/transparent_hugepage/defrag");
    std::string line;
    if (std::getline(df, line)) {
      sync_defrag = (line.find("[madvise]") != std::string::npos || line.find("[always]") != std::string::npos);
    }
  }
  // On multi-NUMA / container hosts with defrag=[madvise]|[always], MADV_HUGEPAGE on multi-GB arenas
  // triggers synchronous kernel direct-compaction spinlock storms (3-5 min stalls) even when global
  // /proc/buddyinfo appears sufficient across remote nodes; keep 4 KB pages + MADV_NOHUGEPAGE instead.
  if (sync_defrag && bytes > (256ull << 20)) return false;
  {
    std::ifstream bi("/proc/buddyinfo");
    std::string line;
    uint64_t free_huge_bytes = 0;
    bool parsed_any = false;
    while (std::getline(bi, line)) {
      const size_t pos = line.find("zone");
      if (pos == std::string::npos) continue;
      std::istringstream ss(line.substr(pos + 4));
      std::string zone_name;
      if (!(ss >> zone_name)) continue;
      uint64_t count = 0;
      for (int order = 0; ss >> count; ++order) {
        parsed_any = true;
        if (order >= 9) free_huge_bytes += count * (4096ull << order);
      }
    }
    const uint64_t need = sync_defrag ? bytes : (bytes / 2ull);
    if (parsed_any && free_huge_bytes < need) return false;
  }
  return true;
}
#endif
}  // namespace

PinnedArena::PinnedArena(uint64_t bytes, const std::vector<platform::LogicalCpu>& cpus, int max_threads) {
  if (bytes > std::numeric_limits<uint64_t>::max() - (k2M - 1))
    fail("tier: pinned arena size overflow ({} bytes)", bytes);
  bytes_ = (bytes + k2M - 1) / k2M * k2M;
  if (!bytes_) return;
#if defined(__linux__)
  void* p = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) fail("tier: mmap of {:.2f} GB failed", static_cast<double>(bytes_) / 1e9);
  if (should_use_madv_hugepage(bytes_)) madvise(p, bytes_, MADV_HUGEPAGE);
  else madvise(p, bytes_, MADV_NOHUGEPAGE);
#else
  void* p = _aligned_malloc(bytes_, k2M);
  if (!p) fail("tier: allocation of {:.2f} GB failed", static_cast<double>(bytes_) / 1e9);
#endif
  base_ = static_cast<uint8_t*>(p);
  struct CtorGuard {
    PinnedArena* self;
    ~CtorGuard() { if (self) self->release(); }
  } mem_guard{this};
  // first touch, 2 MiB pages handed out to the threads
  const uint64_t t0 = platform::now_ns();
  const int nt = std::max(1, std::min(max_threads, cpus.empty() ? 8 : static_cast<int>(cpus.size())));
  std::atomic<uint64_t> next{0};
  const uint64_t n_pages = bytes_ / k2M;
  std::vector<std::thread> th;
  struct JoinGuard {
    std::vector<std::thread>& v;
    ~JoinGuard() {
      for (auto& x : v)
        if (x.joinable()) x.join();
    }
  } jg{th};
  for (int t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      if (!cpus.empty()) platform::pin_current_thread(cpus[static_cast<size_t>(t) % cpus.size()]);
      for (;;) {
        const uint64_t q = next.fetch_add(1);
        if (q >= n_pages) break;
        uint8_t* pg = base_ + q * k2M;
        for (uint64_t o = 0; o < k2M; o += 4096) pg[o] = 0;
      }
    });
  for (auto& x : th) x.join();
  touch_s_ = static_cast<double>(platform::now_ns() - t0) * 1e-9;
  mem_guard.self = nullptr;
}

PinnedArena::~PinnedArena() { release(); }

PinnedArena::PinnedArena(PinnedArena&& o) noexcept { *this = std::move(o); }

PinnedArena& PinnedArena::operator=(PinnedArena&& o) noexcept {
  if (this != &o) {
    release();
    base_ = o.base_, bytes_ = o.bytes_, dev_ = o.dev_, touch_s_ = o.touch_s_, reg_s_ = o.reg_s_, ops_ = std::move(o.ops_);
    o.base_ = nullptr, o.bytes_ = 0, o.dev_ = 0;
  }
  return *this;
}

bool PinnedArena::register_with(const RegisterOps& ops) {
  if (!base_ || dev_) return dev_ != 0;
  const uint64_t t0 = platform::now_ns();
  dev_ = ops.reg ? ops.reg(base_, bytes_) : 0;
  reg_s_ = static_cast<double>(platform::now_ns() - t0) * 1e-9;
  if (dev_) ops_ = ops;
  return dev_ != 0;
}

void PinnedArena::unregister() {
  if (dev_ && ops_.unreg) ops_.unreg(base_);
  dev_ = 0;
}

void PinnedArena::release() {
  unregister();
  if (!base_) return;
#if defined(__linux__)
  munmap(base_, bytes_);
#else
  _aligned_free(base_);
#endif
  base_ = nullptr;
  bytes_ = 0;
}

RegisterLimit probe_register_limit(PinnedArena& a, const RegisterOps& ops, uint64_t step_min) {
  RegisterLimit r;
  r.asked = a.bytes();
  const uint64_t t0 = platform::now_ns();
  auto try_size = [&](uint64_t n) -> bool {
    ++r.tries;
    const uint64_t d = ops.reg(a.base(), n);
    if (d) ops.unreg(a.base());
    return d != 0;
  };
  if (r.asked && try_size(r.asked)) {
    r.ok = r.asked;
  } else {
    uint64_t lo = 0, hi = r.asked;  // ok(lo), !ok(hi)
    while (hi - lo > step_min) {
      const uint64_t mid = (lo + (hi - lo) / 2) / k2M * k2M;
      if (mid <= lo) break;
      if (try_size(mid)) lo = mid;
      else hi = mid;
    }
    r.ok = lo;
  }
  r.seconds = static_cast<double>(platform::now_ns() - t0) * 1e-9;
  r.note = std::format("pinned register limit: asked {:.2f} GB, registers {:.2f} GB ({} tries, {:.2f} s)", static_cast<double>(r.asked) / 1e9,
                       static_cast<double>(r.ok) / 1e9, r.tries, r.seconds);
  return r;
}

}  // namespace vx::tier
