#pragma once
// Available host RAM query shared by the expert pool sizing probe and the MTP drafter host-copy budget check,
// accounting for both OS MemAvailable and active cgroup memory limits.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>

#include "platform/platform.h"

namespace vx::platform {

// Available host RAM for this process: MemAvailable capped by every memory cgroup level on the way to the
// root (v2: memory.max - memory.current + its page cache; v1: limit_in_bytes - usage_in_bytes + cache). A systemd scope,
// container, or desktop session slice can cap memory below MemAvailable and trigger the cgroup OOM killer during model
// loading if cgroup limits are ignored. On Windows and other platforms, MemAvailable (and commit limit) is used.
struct RamProbe {
  uint64_t avail = 0, mem_available = 0;
  uint64_t cg_limit = 0, cg_used = 0, cg_file = 0;  // the binding cgroup level (cg_limit 0 = none binds)
  std::string cg_path;
};

inline RamProbe ram_probe() {
  RamProbe p;
  const MemoryInfo mi = memory_info();
  p.mem_available = p.avail = mi.available;
#if defined(_WIN32)
  if (mi.commit_avail > 0 && mi.commit_avail < p.avail) {
    p.avail = mi.commit_avail;
  }
#endif
#if defined(__linux__)
  // ZFS ARC is reclaimable under memory pressure, but old kernels/ZFS versions do not include it in MemAvailable.
  {
    std::ifstream arc("/proc/spl/kstat/zfs/arcstats");
    if (arc) {
      std::string arc_line;
      uint64_t arc_size = 0, arc_cmin = 0;
      while (std::getline(arc, arc_line)) {
        std::istringstream ls(arc_line);
        std::string name;
        uint64_t type = 0, val = 0;
        if (ls >> name >> type >> val) {
          if (name == "size") arc_size = val;
          else if (name == "c_min") arc_cmin = val;
        }
      }
      if (arc_size > arc_cmin) {
        const uint64_t reclaimable = arc_size - arc_cmin;
        const uint64_t cap = mi.total > 0 ? mi.total : p.mem_available + reclaimable;
        p.mem_available = std::min(cap, p.mem_available + reclaimable);
        p.avail = p.mem_available;
      }
    }
  }
#endif
  if (const char* sr = std::getenv("VX_SIM_RAM_GB"); sr && *sr) {
    const double sim_gb = std::atof(sr);
    if (std::isfinite(sim_gb) && sim_gb > 0.0 && sim_gb <= 1e6) {
      const uint64_t sim_b = static_cast<uint64_t>(sim_gb * 1073741824.0);
      p.mem_available = std::min(p.mem_available, sim_b);
      p.avail = std::min(p.avail, sim_b);
    }
  }
#if defined(__linux__)
  auto read_u64 = [](const std::filesystem::path& f, uint64_t* v) {  // false: missing or "max"
    std::ifstream in(f);
    std::string t;
    if (!(in >> t) || t == "max") return false;
    try { *v = std::stoull(t); } catch (...) { return false; }
    return true;
  };
  auto stat_sum = [](const std::filesystem::path& f, std::initializer_list<const char*> keys) {
    std::ifstream in(f);
    std::string k;
    uint64_t v = 0, s = 0;
    while (in >> k >> v)
      for (const char* want : keys)
        if (k == want) s += v;
    return s;
  };
  std::ifstream f("/proc/self/cgroup");
  std::string line;
  while (std::getline(f, line)) {  // v2 "0::/path", v1 "N:memory:/path" (controllers may be listed with commas)
    const size_t a = line.find(':'), b = a == std::string::npos ? a : line.find(':', a + 1);
    if (b == std::string::npos) continue;
    const std::string ctl = line.substr(a + 1, b - a - 1), path = line.substr(b + 1);
    bool v1 = false;
    {
      std::stringstream ss(ctl);
      std::string c;
      while (std::getline(ss, c, ',')) v1 |= c == "memory";
    }
    if (!ctl.empty() && !v1) continue;
    const std::filesystem::path root = v1 ? "/sys/fs/cgroup/memory" : "/sys/fs/cgroup";
    std::filesystem::path d = root / std::filesystem::path(path).relative_path();
    for (int depth = 0; depth < 32; ++depth) {
      uint64_t lim = 0, used = 0;
      const bool has = v1 ? read_u64(d / "memory.limit_in_bytes", &lim) && read_u64(d / "memory.usage_in_bytes", &used)
                          : read_u64(d / "memory.max", &lim) && read_u64(d / "memory.current", &used);
      if (has && lim < (1ull << 60)) {
        const uint64_t file = v1 ? stat_sum(d / "memory.stat", {"total_inactive_file", "total_active_file"})
                                 : stat_sum(d / "memory.stat", {"inactive_file", "active_file"});
        const uint64_t taken = used > file ? used - file : 0;  // the page cache is reclaimed before the OOM killer runs
        const uint64_t left = lim > taken ? lim - taken : 0;
        if (left < p.avail) p.avail = left, p.cg_limit = lim, p.cg_used = used, p.cg_file = file, p.cg_path = d.string();
      }
      if (d == root || !d.has_parent_path() || d.parent_path() == d || d.string().size() <= root.string().size()) break;
      d = d.parent_path();
    }
  }
#endif
  return p;
}

// Safety headroom left free by planned host allocations for subsequent staging buffers and mapped-file page cache:
// both the host expert pool and the MTP host copy reserve this margin out of ram_probe().avail.
inline double ram_margin_gb(double avail_gb) { return std::max(1.5, 0.03 * avail_gb); }

// Returns the cgroup CPU quota in cores (quota / period), or <= 0.0 when uncapped.
inline double cpu_quota_cores() {
#if defined(__linux__)
  double best = 0.0;
  std::ifstream f("/proc/self/cgroup");
  std::string line;
  while (std::getline(f, line)) {
    const size_t a = line.find(':'), b = a == std::string::npos ? a : line.find(':', a + 1);
    if (b == std::string::npos) continue;
    const std::string ctl = line.substr(a + 1, b - a - 1), path = line.substr(b + 1);
    bool v1 = false;
    {
      std::stringstream ss(ctl);
      std::string c;
      while (std::getline(ss, c, ',')) v1 |= (c == "cpu" || c == "cpuacct");
    }
    if (!ctl.empty() && !v1) continue;
    const std::filesystem::path root = v1 ? "/sys/fs/cgroup/cpu" : "/sys/fs/cgroup";
    std::filesystem::path d = root / std::filesystem::path(path).relative_path();
    for (int depth = 0; depth < 32; ++depth) {
      if (v1) {
        std::ifstream qf(d / "cpu.cfs_quota_us"), pf(d / "cpu.cfs_period_us");
        int64_t q = -1, p = 0;
        if ((qf >> q) && (pf >> p) && q > 0 && p > 0) {
          const double cores = static_cast<double>(q) / static_cast<double>(p);
          if (best <= 0.0 || cores < best) best = cores;
        }
      } else {
        std::ifstream mf(d / "cpu.max");
        std::string qs;
        int64_t p = 0;
        if ((mf >> qs >> p) && qs != "max" && p > 0) {
          try {
            const int64_t q = std::stoll(qs);
            if (q > 0) {
              const double cores = static_cast<double>(q) / static_cast<double>(p);
              if (best <= 0.0 || cores < best) best = cores;
            }
          } catch (...) {}
        }
      }
      if (d == root || !d.has_parent_path() || d.parent_path() == d || d.string().size() <= root.string().size()) break;
      d = d.parent_path();
    }
  }
  return best;
#else
  return 0.0;
#endif
}

}  // namespace vx::platform
