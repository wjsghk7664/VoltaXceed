#include "plan/dense_planner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <format>
#include <mutex>
#include <numeric>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "core/error.h"
#include "core/version.h"
#if defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace axd::plan {

namespace {

// On Windows WDDM, `cudaMemGetInfo` reports per-process virtual WDDM quota even when other desktop
// processes hold 2+ GiB of physical GDDR6, risking silent WDDM paging over PCIe.
// Querying `nvml.dll` via PCI bus ID (`nvmlDeviceGetHandleByPciBusId_v2`) returns the TRUE physical
// free GDDR for the exact CUDA device (never mixing up CUDA vs NVML ordinals) and cleanly shuts down NVML.
uint64_t query_nvml_physical_free_vram(std::string_view pci_bus_id, int fallback_gpu_idx) {
#if defined(_WIN32)
  struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
  };
  HMODULE h = LoadLibraryW(L"nvml.dll");
  if (!h) {
    wchar_t pf[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(L"ProgramFiles", pf, MAX_PATH);
    if (n > 0 && n < MAX_PATH - 40) {
      std::wstring nvsmi = std::wstring(pf) + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
      h = LoadLibraryExW(nvsmi.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
  }
  if (!h) return 0;
  using FnInit = int (*)();
  using FnShutdown = int (*)();
  using FnGetByPci = int (*)(const char*, void**);
  using FnGetDev = int (*)(unsigned int, void**);
  using FnGetMem = int (*)(void*, NvmlMemory*);
  auto fn_init = reinterpret_cast<FnInit>(GetProcAddress(h, "nvmlInit_v2"));
  auto fn_shutdown = reinterpret_cast<FnShutdown>(GetProcAddress(h, "nvmlShutdown"));
  auto fn_by_pci = reinterpret_cast<FnGetByPci>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2"));
  auto fn_dev = reinterpret_cast<FnGetDev>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2"));
  auto fn_mem = reinterpret_cast<FnGetMem>(GetProcAddress(h, "nvmlDeviceGetMemoryInfo"));
  uint64_t phys_free = 0;
  if (fn_init && fn_mem && fn_init() == 0) {
    void* dev = nullptr;
    bool got_dev = false;
    if (!pci_bus_id.empty() && fn_by_pci) {
      std::string pci_s(pci_bus_id);
      got_dev = (fn_by_pci(pci_s.c_str(), &dev) == 0 && dev != nullptr);
    }
    if (!got_dev && fn_dev) {
      got_dev = (fn_dev(static_cast<unsigned int>(std::max(0, fallback_gpu_idx)), &dev) == 0 && dev != nullptr);
    }
    NvmlMemory mem{};
    if (got_dev && fn_mem(dev, &mem) == 0) {
      phys_free = static_cast<uint64_t>(mem.free);
    }
    if (fn_shutdown) fn_shutdown();
  }
  FreeLibrary(h);
  return phys_free;
#else
  (void)pci_bus_id;
  (void)fallback_gpu_idx;
  return 0;
#endif
}

struct ProbedSmEntry {
  int device = -1;
  std::string gpu_name;
  int cc_major = 0;
  int cc_minor = 0;
  uint64_t vram_total_bytes = 0;
  int sm_count = 0;
};

std::mutex& probed_sm_mutex() {
  static std::mutex mu;
  return mu;
}

std::vector<ProbedSmEntry>& probed_sm_entries() {
  static std::vector<ProbedSmEntry> entries;
  return entries;
}

void record_probed_sm_count(int device, const std::string& gpu_name,
                            int cc_major, int cc_minor, uint64_t vram_total_bytes,
                            int sm_count) {
  if (sm_count <= 0) return;
  std::lock_guard<std::mutex> lk(probed_sm_mutex());
  auto& vec = probed_sm_entries();
  for (auto& e : vec) {
    if (e.device == device && e.cc_major == cc_major && e.cc_minor == cc_minor &&
        e.gpu_name == gpu_name) {
      e.vram_total_bytes = vram_total_bytes;
      e.sm_count = sm_count;
      return;
    }
  }
  vec.push_back({device, gpu_name, cc_major, cc_minor, vram_total_bytes, sm_count});
}

int resolve_live_gpu_sm_count(int dev_idx, int probed_sm) {
  if (probed_sm > 0) return probed_sm;
#if defined(AXD_HAVE_CUDA)
  if (dev_idx >= 0) {
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_idx) == cudaSuccess && sm > 0) {
      return sm;
    }
    (void)cudaGetLastError();
  }
#else
  (void)dev_idx;
#endif
  return 0;
}

int lookup_probed_sm_count(int device, const std::string& gpu_name,
                           int cc_major, int cc_minor, uint64_t vram_total_bytes) {
  std::lock_guard<std::mutex> lk(probed_sm_mutex());
  const auto& vec = probed_sm_entries();
  for (const auto& e : vec) {
    if (e.device == device && e.cc_major == cc_major && e.cc_minor == cc_minor &&
        e.gpu_name == gpu_name) {
      return e.sm_count;
    }
  }
  for (const auto& e : vec) {
    if (e.cc_major == cc_major && e.cc_minor == cc_minor &&
        e.vram_total_bytes == vram_total_bytes && e.gpu_name == gpu_name) {
      return e.sm_count;
    }
  }
  for (const auto& e : vec) {
    if (e.cc_major == cc_major && e.cc_minor == cc_minor &&
        !gpu_name.empty() && e.gpu_name == gpu_name) {
      return e.sm_count;
    }
  }
  for (const auto& e : vec) {
    if (e.device == device && e.cc_major == cc_major && e.cc_minor == cc_minor &&
        e.vram_total_bytes == vram_total_bytes) {
      return e.sm_count;
    }
  }
  if (device >= 0) {
    for (const auto& e : vec) {
      if (e.device == device && e.cc_major == cc_major && e.cc_minor == cc_minor) {
        return e.sm_count;
      }
    }
  }
  return 0;
}

}  // namespace

uint64_t query_physical_free_vram_bytes(int gpu_idx, std::string_view pci_bus_id) {
  return query_nvml_physical_free_vram(pci_bus_id, gpu_idx);
}

HardwareEnvelope envelope_from_probe(const vx::probe::Result& pr, int gpu_idx) {
  HardwareEnvelope env;
  uint64_t avail_ram = pr.mem.available > 0 ? pr.mem.available : pr.mem.total;
  if (pr.mem.commit_limit > 0) {
    avail_ram = std::min(avail_ram, pr.mem.commit_avail);
  }
  env.host_ram_avail_bytes = avail_ram;

  // Deterministic Memory-Controller NUMA Node Selector:
  // On multi-die systems (e.g. Threadripper 2970WX: Nodes {0, 2} own local quad-channel DDR4 while Nodes {1, 3} have 0 local DRAM!),
  // select ALL NUMA nodes that physically own local DRAM and count exact physical cores on those DRAM dies (12P = 6+6 on {0, 2}).
  // On Linux, `n.mem_total` reports exact hardware DRAM per node. On Windows multi-NUMA (`highest > 0`), `n.mem_total` is 0
  // and `n.mem_free` (`GetNumaAvailableMemoryNodeEx`) only reports live free+standby bytes which can transiently dip < 512 MiB
  // right after large model I/O; therefore when `mem_total == 0`, union `n.mem_free > 64 MiB` with `pr.membw >= 72% max_node_bw`
  // so DRAM-owning dies are NEVER dropped to single-NUMA by transient Windows page-cache pressure!
  bool has_exact_mem_total = false;
  for (const auto& n : pr.mem.nodes) {
    if (n.mem_total > 0) {
      has_exact_mem_total = true;
      break;
    }
  }
  double max_node_bw = 0.0;
  for (const auto& mb : pr.membw) {
    if (mb.node >= 0) max_node_bw = std::max(max_node_bw, mb.read_gbs);
  }
  std::unordered_set<int> valid_cpu_nodes;
  for (const auto& n : pr.mem.nodes) {
    if (!n.cpus.empty()) valid_cpu_nodes.insert(n.id);
  }
  std::unordered_set<int> dram_node_set;
  for (const auto& n : pr.mem.nodes) {
    const uint64_t thresh = has_exact_mem_total ? (512ull * 1024 * 1024) : (64ull * 1024 * 1024);
    if (std::max(n.mem_total, n.mem_free) > thresh && !n.cpus.empty()) {
      dram_node_set.insert(n.id);
    }
  }
  if (!has_exact_mem_total && max_node_bw > 1.0 && pr.membw.size() > 1) {
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0 && mb.read_gbs >= max_node_bw * 0.72 &&
          (valid_cpu_nodes.empty() || valid_cpu_nodes.count(mb.node) > 0)) {
        dram_node_set.insert(mb.node);
      }
    }
  }
  env.active_numa_nodes.assign(dram_node_set.begin(), dram_node_set.end());
  std::sort(env.active_numa_nodes.begin(), env.active_numa_nodes.end());

  double sum_selected_nodes_bw = 0.0;
  int selected_workers = 0;
  if (!dram_node_set.empty()) {
    std::unordered_set<int> seen_phys;
    for (const auto& lc : pr.cpu.cpus) {
      if (lc.kind == vx::platform::CoreKind::Efficiency) continue;
      if (dram_node_set.count(lc.numa_node) == 0) continue;
      const int core_key = (lc.core >= 0) ? (lc.package * 65536 + lc.core) : lc.id;
      if (seen_phys.insert(core_key).second) ++selected_workers;
    }
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0 && dram_node_set.count(mb.node) > 0) {
        sum_selected_nodes_bw += mb.read_gbs;
      }
    }
  } else if (max_node_bw > 1.0 && pr.membw.size() > 1) {
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0 && mb.read_gbs >= max_node_bw * 0.72) {
        env.active_numa_nodes.push_back(mb.node);
        sum_selected_nodes_bw += mb.read_gbs;
        selected_workers += std::max(1, mb.threads);
      }
    }
  }

  double all_bw = 0.0;
  for (const auto& mb : pr.worker_bw_curve) all_bw = std::max(all_bw, mb.read_gbs);
  for (const auto& mb : pr.membw) if (mb.node < 0) all_bw = std::max(all_bw, mb.read_gbs);

  const double raw_ram_bw = std::max(sum_selected_nodes_bw, all_bw);
  if (!env.active_numa_nodes.empty() && selected_workers > 0) {
    env.cpu_workers = selected_workers;
  } else {
    env.active_numa_nodes.clear();
    env.cpu_workers = std::max(1, pr.cpu.physical_cores > 0 ? pr.cpu.physical_cores : 8);
  }
  env.cpu_total_phys_cores = std::max(env.cpu_workers, pr.cpu.physical_cores > 0 ? pr.cpu.physical_cores : env.cpu_workers);
  // Under concurrent PCIe H2D DMA (~13 GB/s sharing DDR4 channels with CPU cores!), net concurrent Dual-NUMA
  // `vpmaddubsw` INT8 AVX2 read rate is ~66% of unloaded raw DRAM stream BW (~35 GB/s on 2970WX {0,2}).
  env.cpu_avx2_bw_gbs = std::max(18.0, (raw_ram_bw > 5.0 ? raw_ram_bw : 50.0) * 0.66);

  for (const auto& pg : pr.gpus) {
    const int pg_sm = resolve_live_gpu_sm_count(pg.index, pg.sm_count);
    if (pg_sm > 0) {
      const std::string pg_fmt = std::format("{} (sm_{}{})", pg.name, pg.cc_major, pg.cc_minor);
      record_probed_sm_count(pg.index, pg_fmt, pg.cc_major, pg.cc_minor, pg.vram_total, pg_sm);
      if (!pg.name.empty()) {
        record_probed_sm_count(pg.index, pg.name, pg.cc_major, pg.cc_minor, pg.vram_total, pg_sm);
      }
    }
  }

  const vx::probe::GpuInfo* found_gpu = nullptr;
  for (const auto& g : pr.gpus) {
    if (g.index == gpu_idx) { found_gpu = &g; break; }
  }
  if (!found_gpu && gpu_idx >= 0 && static_cast<size_t>(gpu_idx) < pr.gpus.size()) {
    found_gpu = &pr.gpus[gpu_idx];
  }
  if (!found_gpu && !pr.gpus.empty()) {
    found_gpu = &pr.gpus[0];
  }
  int resolved_gpu_idx = gpu_idx;
  if (found_gpu) {
    const auto& g = *found_gpu;
    resolved_gpu_idx = g.index;
    env.gpu_name = std::format("{} (sm_{}{})", g.name, g.cc_major, g.cc_minor);
    env.cc_major = g.cc_major;
    env.cc_minor = g.cc_minor;
    env.is_wddm = (g.driver_model == "WDDM");
    env.is_unified = g.integrated || (g.cc_major == 12 && g.cc_minor == 1);
    env.vram_total_bytes = g.vram_total;
    env.vram_free_bytes = g.vram_free > 0 ? g.vram_free : static_cast<uint64_t>(g.vram_total * 0.94);
    const int resolved_sm = resolve_live_gpu_sm_count(resolved_gpu_idx, g.sm_count);
    record_probed_sm_count(resolved_gpu_idx, env.gpu_name, env.cc_major, env.cc_minor,
                           env.vram_total_bytes, resolved_sm);
    const uint64_t nvml_free = query_nvml_physical_free_vram(g.pci_bus_id, g.index);
    if (nvml_free > 0 && nvml_free < env.vram_free_bytes) {
      env.vram_free_bytes = nvml_free;
    }
    if (const char* sim_env = std::getenv("VX_SIM_VRAM_GB"); sim_env && *sim_env) {
      char* end_p = nullptr;
      const double sim_gb = std::strtod(sim_env, &end_p);
      if (end_p != sim_env && std::isfinite(sim_gb) && sim_gb > 0.0) {
        const uint64_t sim_bytes = static_cast<uint64_t>(sim_gb * 1024.0 * 1024.0 * 1024.0);
        if (sim_bytes < env.vram_total_bytes) env.vram_total_bytes = sim_bytes;
        if (sim_bytes < env.vram_free_bytes) env.vram_free_bytes = sim_bytes;
        record_probed_sm_count(resolved_gpu_idx, env.gpu_name, env.cc_major, env.cc_minor,
                               env.vram_total_bytes, resolved_sm);
      }
    }
    // Note: Do NOT subtract a second WDDM margin here — `build_split_plan` applies the single physical
    // `opts.wddm_margin_bytes` guard above `env.vram_free_bytes` (fixes prior double-counted -1856 MiB loss!).
  }
  for (const auto& lk : pr.links) {
    if (lk.gpu == resolved_gpu_idx) {
      if (lk.hbm_gbs > 10.0) env.gddr_bw_gbs = lk.hbm_gbs;
      if (lk.h2d_gbs > 1.0) env.pcie_h2d_bw_gbs = lk.h2d_gbs;
      break;
    }
  }
  return env;
}

HardwareEnvelope make_preset_card(std::string_view slug) {
  HardwareEnvelope e;
  int preset_sm = 0;
  if (slug == "v100-16g" || slug == "v100") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    preset_sm = 80;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 830.0;  // Practical sustained HBM2 BW on V100 SXM2 (900 GB/s peak)
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 65.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-pcie-16g") {
    e.gpu_name = "NVIDIA Tesla V100-PCIE-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    preset_sm = 80;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 810.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-32g") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-32GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    preset_sm = 80;
    e.is_wddm = false;
    e.vram_total_bytes = 32ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 31800ull * 1024 * 1024;
    e.gddr_bw_gbs = 835.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 70.0;
    e.cpu_workers = 16;
  } else if (slug == "t4-16g") {
    e.gpu_name = "NVIDIA Tesla T4 16GB (sm_75, GDDR6 320 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 5;
    preset_sm = 40;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15700ull * 1024 * 1024;
    e.gddr_bw_gbs = 295.0;
    e.pcie_h2d_bw_gbs = 12.5;
    e.cpu_avx2_bw_gbs = 55.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3060-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 3060 12GB (sm_86, PCIe 3.0/4.0)";
    preset_sm = 28;
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11500ull * 1024 * 1024;
    e.gddr_bw_gbs = 328.0;
    e.pcie_h2d_bw_gbs = 13.0;
    e.cpu_avx2_bw_gbs = 50.0;
    e.cpu_workers = 12;
    e.active_numa_nodes = {0, 2};
  } else if (slug == "rtx3070-8g" || slug == "rtx3060ti-8g") {
    e.gpu_name = "NVIDIA GeForce RTX 3070 8GB (sm_86, PCIe 4.0)";
    preset_sm = 46;
    e.vram_total_bytes = 8ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 7550ull * 1024 * 1024;
    e.gddr_bw_gbs = 415.0;
    e.pcie_h2d_bw_gbs = 24.0;
    e.cpu_avx2_bw_gbs = 54.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3080-10g") {
    e.gpu_name = "NVIDIA GeForce RTX 3080 10GB (sm_86, GDDR6X)";
    preset_sm = 68;
    e.vram_total_bytes = 10ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 9450ull * 1024 * 1024;
    e.gddr_bw_gbs = 690.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 58.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3090-24g") {
    e.gpu_name = "NVIDIA GeForce RTX 3090 24GB (sm_86, GDDR6X)";
    preset_sm = 82;
    e.vram_total_bytes = 24ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 23000ull * 1024 * 1024;
    e.gddr_bw_gbs = 850.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 62.0;
    e.cpu_workers = 16;
  } else if (slug == "a100-80g") {
    e.gpu_name = "NVIDIA A100-SXM4-80GB (sm_80, HBM2e)";
    e.cc_major = 8;
    e.cc_minor = 0;
    preset_sm = 108;
    e.is_wddm = false;
    e.vram_total_bytes = 80ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 79200ull * 1024 * 1024;
    e.gddr_bw_gbs = 1935.0;
    e.pcie_h2d_bw_gbs = 26.0;
    e.cpu_avx2_bw_gbs = 80.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx4060-8g") {
    e.gpu_name = "NVIDIA GeForce RTX 4060 8GB (sm_89, GDDR6, 24MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    preset_sm = 24;
    e.vram_total_bytes = 8ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 7550ull * 1024 * 1024;
    e.gddr_bw_gbs = 250.0;
    e.pcie_h2d_bw_gbs = 12.5;  // PCIe Gen4 x8
    e.cpu_avx2_bw_gbs = 54.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx4060ti-16g") {
    e.gpu_name = "NVIDIA GeForce RTX 4060 Ti 16GB (sm_89, GDDR6, 32MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    preset_sm = 34;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 268.0;
    e.pcie_h2d_bw_gbs = 12.5;  // PCIe Gen4 x8
    e.cpu_avx2_bw_gbs = 58.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx4070-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 4070 12GB (sm_89, GDDR6X, 36MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    preset_sm = 46;
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11400ull * 1024 * 1024;
    e.gddr_bw_gbs = 465.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx4070s-12g" || slug == "rtx4070super-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 4070 Super 12GB (sm_89, GDDR6X, 48MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    preset_sm = 56;
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11400ull * 1024 * 1024;
    e.gddr_bw_gbs = 470.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx4070tis-16g" || slug == "rtx4070tisuper-16g") {
    e.gpu_name = "NVIDIA GeForce RTX 4070 Ti Super 16GB (sm_89, GDDR6X, 48MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    preset_sm = 66;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 620.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 62.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx4080-16g" || slug == "rtx4080s-16g") {
    e.gpu_name = "NVIDIA GeForce RTX 4080 Super 16GB (sm_89, GDDR6X, 64MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    preset_sm = 80;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 685.0;
    e.pcie_h2d_bw_gbs = 25.0;
    e.cpu_avx2_bw_gbs = 64.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx4090-24g") {
    e.gpu_name = "NVIDIA GeForce RTX 4090 24GB (sm_89, GDDR6X, 72MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    preset_sm = 128;
    e.vram_total_bytes = 24ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 23000ull * 1024 * 1024;
    e.gddr_bw_gbs = 960.0;
    e.pcie_h2d_bw_gbs = 25.0;
    e.cpu_avx2_bw_gbs = 64.0;
    e.cpu_workers = 16;
  } else if (slug == "l40s-48g") {
    e.gpu_name = "NVIDIA L40S 48GB (sm_89, GDDR6, 96MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    preset_sm = 142;
    e.is_wddm = false;
    e.vram_total_bytes = 48ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 47200ull * 1024 * 1024;
    e.gddr_bw_gbs = 810.0;
    e.pcie_h2d_bw_gbs = 25.5;
    e.cpu_avx2_bw_gbs = 80.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx6000ada-48g") {
    e.gpu_name = "NVIDIA RTX 6000 Ada 48GB (sm_89, GDDR6 ECC, 96MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    preset_sm = 142;
    e.is_wddm = false;
    e.vram_total_bytes = 48ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 47200ull * 1024 * 1024;
    e.gddr_bw_gbs = 890.0;
    e.pcie_h2d_bw_gbs = 25.5;
    e.cpu_avx2_bw_gbs = 80.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5070-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 5070 12GB (sm_120a, GDDR7)";
    e.cc_major = 12;
    e.cc_minor = 0;
    preset_sm = 48;
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11400ull * 1024 * 1024;
    e.gddr_bw_gbs = 672.0;
    e.pcie_h2d_bw_gbs = 32.0;
    e.cpu_avx2_bw_gbs = 64.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5080-16g") {
    e.gpu_name = "NVIDIA GeForce RTX 5080 16GB (sm_120a, GDDR7)";
    e.cc_major = 12;
    e.cc_minor = 0;
    preset_sm = 84;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 960.0;
    e.pcie_h2d_bw_gbs = 45.0;
    e.cpu_avx2_bw_gbs = 64.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5090-32g") {
    e.gpu_name = "NVIDIA GeForce RTX 5090 32GB (sm_120a, GDDR7)";
    e.cc_major = 12;
    e.cc_minor = 0;
    preset_sm = 170;
    e.vram_total_bytes = 32ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 31000ull * 1024 * 1024;
    e.gddr_bw_gbs = 1792.0;
    e.pcie_h2d_bw_gbs = 50.0;
    e.cpu_avx2_bw_gbs = 80.0;
    e.cpu_workers = 16;
  } else {
    vx::fail("make_preset_card: unknown card '{}' (expected v100-16g, v100-32g, t4-16g, rtx3060-12g, rtx3070-8g, rtx3080-10g, rtx3090-24g, a100-80g, rtx4090-24g, rtx5070-12g, rtx5080-16g, rtx5090-32g)", slug);
  }
  if (preset_sm > 0) {
    record_probed_sm_count(-1, e.gpu_name, e.cc_major, e.cc_minor, e.vram_total_bytes, preset_sm);
  }
  return e;
}

void validate_xq_kv_options(const model::DenseModelSpec& m,
                            const PlanOptions& opts,
                            bool /*is_tp*/,
                            std::string_view context_label) {
  if (opts.kv_xq_bits == 0) return;
  if (opts.kv_xq_bits != 2 && opts.kv_xq_bits != 3 && opts.kv_xq_bits != 4) {
    vx::fail("{}: --kv-mode xq{} unsupported (expected xq2, xq3, or xq4)",
             context_label, opts.kv_xq_bits);
  }
  if (m.is_fitq_container()) {
    vx::fail("{}: --kv-mode xq{} is currently supported on GGUF models only",
             context_label, opts.kv_xq_bits);
  }
  for (int l = 0; l < m.n_layer; ++l) {
    const int hd = m.layers[static_cast<size_t>(l)].head_dim;
    if (hd != 128 && hd != 256 && hd != 512) {
      vx::fail("{}: --kv-mode xq{} requires head_dim in {{128, 256, 512}} across all layers (layer {} has {})",
               context_label, opts.kv_xq_bits, l, hd);
    }
  }
}

uint64_t effective_head_and_norms_bytes(const model::DenseModelSpec& m,
                                        int active_tp,
                                        bool tp_keep_full_head_on_rank0) {
  const uint64_t eff_head =
      (active_tp > 1 && !tp_keep_full_head_on_rank0)
          ? ((m.bytes_head + static_cast<uint64_t>(active_tp) - 1ull) / static_cast<uint64_t>(active_tp))
          : m.bytes_head;
  return eff_head + m.bytes_norms;
}

SplitPlan build_split_plan(const model::DenseModelSpec& m, const HardwareEnvelope& hw, const PlanOptions& opts) {
  validate_xq_kv_options(m, opts, /*is_tp=*/false, "dense_planner");
  SplitPlan p;
  p.hw = hw;
  p.opts = opts;
  p.layers.resize(m.n_layer);

  // 1. Strict physical GDDR6 WDDM safety margin (prevents Windows WDDM from silently paging weights to PCIe shared RAM!).
  // Honor explicit `--vram-margin-mb` on Linux/TCC too while keeping Linux's lean 256 MiB default when unspecified.
  const uint64_t margin = (hw.is_wddm || opts.vram_margin_explicit) ? opts.wddm_margin_bytes : (256ull * 1024 * 1024);
  const uint64_t cap_total = (hw.vram_total_bytes > margin) ? (hw.vram_total_bytes - margin) : 0;
  const uint64_t free_safe = (hw.vram_free_bytes > margin) ? (hw.vram_free_bytes - margin) : (hw.vram_free_bytes / 2);
  p.usable_vram_budget = std::min(cap_total, free_safe);

  const uint64_t eff_vision_vram = std::max(opts.vision_vram_bytes, opts.mmproj_vram_bytes);
  p.mmproj_vram_bytes = eff_vision_vram;
  const int eff_pool_tokens = (opts.paged_kv_pool_tokens > 0) ? opts.paged_kv_pool_tokens : opts.kv_pool_tokens;

  // 1b. Resolve Tensor Parallelism (`TP=2` / `TP=4`) vs Pipeline Parallelism (`PP`):
  validate_parallel_devices(opts.parallel_pref, opts.devices, "dense_planner");
  if ((opts.tp_world == 2 || opts.tp_world == 4) && !opts.devices.empty() &&
      static_cast<int>(opts.devices.size()) != opts.tp_world) {
    vx::fail("dense_planner: TP={} requires exactly {} distinct GPUs, got {}",
             opts.tp_world, opts.tp_world, opts.devices.size());
  }
  int req_tp_world = 1;
  if (opts.tp_world == 2 || opts.tp_world == 4) {
    req_tp_world = opts.tp_world;
  } else if (opts.parallel_pref == ParallelPref::TensorParallel) {
    req_tp_world = static_cast<int>(opts.devices.size());
  }
  const bool explicit_tp = (req_tp_world == 2 || req_tp_world == 4);
  const bool distinct_pair = (opts.devices.size() == 2 && opts.devices[0] != opts.devices[1]);
  if (explicit_tp && !model_heads_tp_compatible(m, req_tp_world)) {
    vx::fail("dense_planner: TP={} requires compatible n_head / n_head_kv across all layers", req_tp_world);
  }
  const int ctx = std::max(64, opts.max_context);
  const int slots = std::clamp(opts.max_slots, 1, 128);
  const int spec_pad = std::max(32, opts.spec_window_m) + 8;  // matches kMaxSpecWindow (32) + 8
  const double elem_bytes =
      (opts.kv_xq_bits == 2) ? (86.0 / 256.0)
      : (opts.kv_xq_bits == 3) ? (118.0 / 256.0)
      : (opts.kv_xq_bits == 4) ? (150.0 / 256.0)
      : ((opts.kv_fp4 || opts.kv_q4_fwht) ? 0.5625 : (opts.kv_fp8_or_q8 ? 1.03125 : 2.0));
  const uint64_t eff_drafter_reserve = (opts.spec_window_m > 1 || opts.drafter_loaded) ? opts.drafter_vram_bytes : 0ull;

  int active_tp = explicit_tp ? req_tp_world : 1;
  if (!explicit_tp && distinct_pair && m.is_fitq_container() &&
      model_heads_tp2_compatible(m) && opts.parallel_pref == ParallelPref::Auto) {
    uint64_t min_avail = p.usable_vram_budget;
    bool symmetric_ok = true;
    if (opts.device_vram_free_bytes.size() >= 2) {
      const uint64_t r0 = opts.device_vram_free_bytes[0];
      const uint64_t r1 = opts.device_vram_free_bytes[1];
      if (r0 > 0 && r1 > 0) {
        const uint64_t lo = std::min(r0, r1);
        const uint64_t hi = std::max(r0, r1);
        if (static_cast<double>(lo) / static_cast<double>(hi) < 0.70) symmetric_ok = false;
      }
      for (size_t g = 0; g < 2; ++g) {
        const uint64_t raw_g = opts.device_vram_free_bytes[g];
        if (raw_g > 0) {
          const uint64_t av = (raw_g > margin) ? (raw_g - margin) : (raw_g / 2);
          min_avail = std::min(min_avail, av);
        }
      }
    }
    const uint64_t est_half_weights =
        (m.bytes_attn_total + m.bytes_ffn_total) / 2ull +
        (opts.tp_keep_full_head_on_rank0 ? m.bytes_head : (m.bytes_head / 2ull)) +
        m.bytes_norms;
    const uint64_t est_ws = (m.is_fitq_container() ? (416ull << 20) : (272ull << 20)) +
                            ((slots > 1) ? (128ull << 20) : 0ull) + eff_vision_vram;
    uint64_t est_kv_half = 0;
    for (int l = 0; l < m.n_layer; ++l) {
      const auto& ls = m.layers[static_cast<size_t>(l)];
      const bool kv_sh = (ls.n_head_kv >= 2 && (ls.n_head_kv % 2) == 0);
      const uint64_t rows0 = (slots > 1 && eff_pool_tokens > 0)
                                 ? (static_cast<uint64_t>((std::max(ctx, eff_pool_tokens) + 15) / 16) * 16ull +
                                    static_cast<uint64_t>(slots * spec_pad))
                                 : (static_cast<uint64_t>(ls.is_sliding ? (ls.sliding_window + 512 + spec_pad) : (ctx + spec_pad)) *
                                    static_cast<uint64_t>(slots));
      const int kvd_eff = kv_sh ? (ls.kv_dim() / 2) : ls.kv_dim();
      est_kv_half += static_cast<uint64_t>(std::ceil(static_cast<double>(rows0) * 2.0 * kvd_eff * elem_bytes));
    }
    if (symmetric_ok && (est_half_weights + est_ws + est_kv_half + eff_drafter_reserve) <= min_avail) {
      active_tp = 2;
    }
  }

  p.tp_world = active_tp;
  if (opts.kv_xq_bits != 0 && active_tp > 1) {
    validate_xq_kv_options(m, opts, /*is_tp=*/true, "dense_planner");
  }
  // GGUF TP=2/4 (`tp2_engine.cu`) supports FP16 and INT8 KV only (FP4/Q4 KV is supported on single-GPU,
  // Pipeline Parallelism `--pp`, and FITQ TP=2). Reject explicit FP4/Q4 requests fail-closed so the
  // planner, `--ctx auto`, paged KV pool sizing, and `tp2_engine.cu` runtime allocation never disagree.
  if (!m.is_fitq_container() && active_tp > 1 && (p.opts.kv_fp4 || p.opts.kv_q4_fwht)) {
    vx::fail("dense_planner: --kv-fp4/--kv-q4 is not supported on GGUF TP={} "
             "(supported on single-GPU, --pp, and FITQ TP=2); use --kv-q8 or --kv-f16 instead",
             active_tp);
  }
  const double eff_elem_bytes = elem_bytes;
  if (active_tp > 1) {
    if (opts.tp_link_mode == TpLinkMode::Host) {
      p.tp_nvlink = false;
      p.tp_p2p = false;
      p.tp_link_label = "PCIe-Host-DMA";
    } else {
      p.tp_nvlink = opts.tp_nvlink;
      p.tp_p2p = opts.tp_p2p || opts.tp_nvlink;
      if (opts.tp_nvlink) p.tp_link_label = "NVLink-P2P";
      else if (opts.tp_p2p || opts.tp_link_mode == TpLinkMode::P2P || opts.tp_link_mode == TpLinkMode::PcieP2P) p.tp_link_label = "PCIe-P2P";
      else p.tp_link_label = (active_tp == 4) ? "TP4-Auto" : "TP2-Auto";
    }
    if (opts.device_vram_free_bytes.size() >= static_cast<size_t>(active_tp)) {
      uint64_t min_avail = UINT64_MAX;
      for (size_t g = 0; g < static_cast<size_t>(active_tp); ++g) {
        const uint64_t raw_g = opts.device_vram_free_bytes[g];
        if (raw_g > 0) {
          const uint64_t av = (raw_g > margin) ? (raw_g - margin) : (raw_g / 2);
          min_avail = std::min(min_avail, av);
        }
      }
      if (min_avail != UINT64_MAX) p.usable_vram_budget = min_avail;
    }
  } else if (opts.devices.size() > 1) {
    p.tp_link_label = "Pipeline-PP";
  }

  // 2. Exact per-layer KV Cache sizing matching HybridDenseEngine / Fitq1EngineBackend / Tp2Engine allocations.
  uint64_t kv_opt = 0;
  uint64_t kv_naive = 0;
  const bool gguf_tp = (!m.is_fitq_container() && active_tp > 1);
  if (slots > 1 && eff_pool_tokens > 0) {
    const int pool_toks = std::max(ctx, eff_pool_tokens);
    p.paged_kv_global_blocks = (pool_toks + 15) / 16;
    p.paged_kv_swa_blocks = gguf_tp ? 0 : ((pool_toks + 15) / 16);
    p.kv_pool_tokens = pool_toks;
  } else {
    p.kv_pool_tokens = ctx * slots;
  }
  std::vector<uint64_t> layer_kv_bytes(static_cast<size_t>(m.n_layer), 0);
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    kv_naive += static_cast<uint64_t>(ctx) * 2ull * ls.kv_dim() * 2ull * static_cast<uint64_t>(slots);

    uint64_t layer_tok_rows = 0;
    // GGUF TP (`tp2_engine.cu`) uses the dynamic paged pool for global layers only; sliding-window layers
    // allocate per-slot ring buffers matching `compute_swa_kv_alloc_tokens(sliding_window, ctx, 512, spec)`.
    if (gguf_tp && ls.is_sliding) {
      const int eff_win = std::min(std::max(1, ls.sliding_window), ctx);
      const int eff_chunk = std::min(512, ctx);
      const int swa_rows_per_slot = std::max(1, eff_win + eff_chunk) + spec_pad;
      layer_tok_rows = static_cast<uint64_t>(swa_rows_per_slot) * static_cast<uint64_t>(slots);
    } else if (slots > 1 && eff_pool_tokens > 0) {
      const int pool_blks = ls.is_sliding ? p.paged_kv_swa_blocks : p.paged_kv_global_blocks;
      layer_tok_rows = static_cast<uint64_t>(pool_blks) * 16ull + static_cast<uint64_t>(slots) * static_cast<uint64_t>(spec_pad);
    } else {
      const int eff_tokens = ls.is_sliding
                                 ? (ls.sliding_window + 512 + spec_pad)
                                 : (ctx + spec_pad);
      layer_tok_rows = static_cast<uint64_t>(eff_tokens) * static_cast<uint64_t>(slots);
    }
    const bool tp_kv_sharded = (active_tp > 1) && (ls.n_head_kv >= active_tp) && ((ls.n_head_kv % active_tp) == 0);
    const int eff_kv_dim = tp_kv_sharded ? (ls.kv_dim() / active_tp) : ls.kv_dim();
    const uint64_t lkv = static_cast<uint64_t>(std::ceil(static_cast<double>(layer_tok_rows) * 2.0 * eff_kv_dim * eff_elem_bytes));
    layer_kv_bytes[static_cast<size_t>(l)] = lkv;
    kv_opt += lkv;
  }
  p.kv_cache_vram_bytes = kv_opt;
  p.naive_kv_cache_bytes = kv_naive;

  // 3. Exact Activation + Prefill/DMA Staging Workspace:
  uint64_t max_l_ffn = 0;
  for (uint64_t fb : m.layer_ffn_bytes) max_l_ffn = std::max(max_l_ffn, fb / static_cast<uint64_t>(active_tp));
  const uint64_t tp_ring_ws = (active_tp > 1) ? (48ull * 1024 * 1024) : 0ull;
  const uint64_t batch_ws_extra = (slots > 1) ? (128ull * 1024 * 1024) : 0ull;
  const uint64_t core_stage_ws =
      (m.is_fitq_container() ? (368ull * 1024 * 1024) : (224ull * 1024 * 1024)) + batch_ws_extra + tp_ring_ws;
  const uint64_t base_ws = core_stage_ws + eff_vision_vram;
  p.drafter_vram_bytes = eff_drafter_reserve;

  // Build per-device descriptors & independent RankRoutes (TP uses single per-GPU symmetric budget; PP shards across devices!).
  const bool multi_gpu = (active_tp == 1 && opts.devices.size() > 1 && m.n_layer >= static_cast<int>(opts.devices.size()));
  const size_t ng = multi_gpu ? opts.devices.size() : 1u;
  std::vector<DeviceHint> devs(ng);
  std::vector<uint64_t> dev_usable(ng, p.usable_vram_budget);
  std::vector<vx::arch::RankRoute> rank_routes;
  rank_routes.reserve(ng);

  if (!multi_gpu) {
    devs[0].device = opts.devices.empty()
                         ? (!opts.device_hints.empty() ? opts.device_hints[0].device : 0)
                         : opts.devices[0];
    devs[0].name = hw.gpu_name;
    devs[0].cc_major = hw.cc_major;
    devs[0].cc_minor = hw.cc_minor;
    devs[0].is_wddm = hw.is_wddm;
    devs[0].vram_total_bytes = hw.vram_total_bytes;
    devs[0].vram_free_bytes = hw.vram_free_bytes;
    devs[0].gddr_bw_gbs = std::max(10.0, hw.gddr_bw_gbs);
    for (const auto& h : opts.device_hints) {
      if (h.device == devs[0].device && h.sm_count > 0) {
        devs[0].sm_count = h.sm_count;
        break;
      }
    }
    if (devs[0].sm_count <= 0 && !opts.device_hints.empty() && opts.device_hints[0].sm_count > 0) {
      devs[0].sm_count = opts.device_hints[0].sm_count;
    }
    if (devs[0].sm_count <= 0) {
      devs[0].sm_count = lookup_probed_sm_count(
          devs[0].device, devs[0].name, devs[0].cc_major, devs[0].cc_minor, devs[0].vram_total_bytes);
    }
    rank_routes.push_back(vx::arch::resolve_rank_route(
        vx::arch::ModelFamily::Dense, 0, devs[0].device, devs[0].cc_major, devs[0].cc_minor,
        devs[0].sm_count, 0, devs[0].vram_total_bytes, devs[0].gddr_bw_gbs, devs[0].name));
  } else {
    uint64_t total_multi_vram = 0;
    for (size_t g = 0; g < ng; ++g) {
      DeviceHint dh{};
      dh.device = opts.devices[g];
      dh.name = hw.gpu_name;
      dh.cc_major = hw.cc_major;
      dh.cc_minor = hw.cc_minor;
      dh.is_wddm = hw.is_wddm;
      dh.vram_total_bytes = hw.vram_total_bytes;
      dh.vram_free_bytes = hw.vram_free_bytes;
      dh.gddr_bw_gbs = std::max(10.0, hw.gddr_bw_gbs);
      if (g < opts.device_hints.size()) {
        const auto& h = opts.device_hints[g];
        if (!h.name.empty()) dh.name = h.name;
        if (h.cc_major > 0) { dh.cc_major = h.cc_major; dh.cc_minor = h.cc_minor; }
        if (h.sm_count > 0) dh.sm_count = h.sm_count;
        dh.is_wddm = h.is_wddm;
        if (h.vram_total_bytes > 0) dh.vram_total_bytes = h.vram_total_bytes;
        if (h.vram_free_bytes > 0) dh.vram_free_bytes = h.vram_free_bytes;
        if (h.gddr_bw_gbs > 0.0) dh.gddr_bw_gbs = h.gddr_bw_gbs;
      } else if (g < opts.device_vram_free_bytes.size() && opts.device_vram_free_bytes[g] > 0) {
        dh.vram_free_bytes = opts.device_vram_free_bytes[g];
        dh.vram_total_bytes = dh.vram_free_bytes;
        uint64_t max_listed_vram = dh.vram_free_bytes;
        for (uint64_t v : opts.device_vram_free_bytes) max_listed_vram = std::max(max_listed_vram, v);
        if (max_listed_vram > 0 && dh.vram_free_bytes < max_listed_vram) {
          // Without explicit DeviceHints, scale estimated GDDR BW sublinearly with VRAM tier
          // (e.g. 12 GB 192-bit card paired with 24 GB 384-bit card -> ~0.64x BW).
          const double v_ratio = static_cast<double>(dh.vram_free_bytes) / static_cast<double>(max_listed_vram);
          dh.gddr_bw_gbs = std::max(64.0, std::max(10.0, hw.gddr_bw_gbs) * std::pow(v_ratio, 0.65));
        }
      }
      if (dh.sm_count <= 0) {
        dh.sm_count = lookup_probed_sm_count(
            dh.device, dh.name, dh.cc_major, dh.cc_minor, dh.vram_total_bytes);
      }
      const uint64_t mg = (dh.is_wddm || opts.vram_margin_explicit) ? opts.wddm_margin_bytes : (256ull * 1024 * 1024);
      const uint64_t ct = (dh.vram_total_bytes > mg) ? (dh.vram_total_bytes - mg) : 0;
      const uint64_t fs = (dh.vram_free_bytes > mg) ? (dh.vram_free_bytes - mg) : (dh.vram_free_bytes / 2);
      dev_usable[g] = std::min(ct > 0 ? ct : fs, fs);
      total_multi_vram += dev_usable[g];
      devs[g] = dh;
      rank_routes.push_back(vx::arch::resolve_rank_route(
          vx::arch::ModelFamily::Dense, static_cast<int>(g), dh.device, dh.cc_major, dh.cc_minor,
          dh.sm_count, 0, dh.vram_total_bytes, dh.gddr_bw_gbs, dh.name));
    }
    p.usable_vram_budget = total_multi_vram;
  }
  p.route_summary = vx::arch::summarize_cluster_routes(std::move(rank_routes));

  // Assign contiguous layers across GPUs (Heterogeneous 2-Pass Capacity x Bandwidth DP or explicit --gpu-share).
  p.layer_device.assign(static_cast<size_t>(m.n_layer), devs[0].device);
  std::vector<int> layer_owner_stage(static_cast<size_t>(m.n_layer), 0);
  std::vector<int> stage_l_begin(ng, 0), stage_l_end(ng, m.n_layer);

  if (multi_gpu) {
    const int NL = m.n_layer;
    const uint64_t head_and_norms_est = m.bytes_head + m.bytes_norms;
    bool explicit_share_ok = (opts.gpu_share.size() == ng);
    double share_sum = 0.0;
    if (explicit_share_ok) {
      for (double s : opts.gpu_share) {
        if (!std::isfinite(s) || s <= 0.0) { explicit_share_ok = false; break; }
        share_sum += s;
      }
    }

    if (explicit_share_ok && share_sum > 0.0) {
      int assigned = 0;
      for (size_t g = 0; g < ng; ++g) {
        const int end_l = (g + 1 == ng)
                              ? NL
                              : std::clamp(assigned + std::max(1, static_cast<int>(std::llround(
                                              static_cast<double>(NL) * (opts.gpu_share[g] / share_sum)))),
                                           assigned + 1,
                                           NL - static_cast<int>(ng - 1 - g));
        stage_l_begin[g] = assigned;
        stage_l_end[g] = end_l;
        assigned = end_l;
      }
    } else {
      // Prefix sums for O(1) slice cost queries inside DP.
      std::vector<uint64_t> pref_kv(static_cast<size_t>(NL + 1), 0);
      std::vector<uint64_t> pref_wt(static_cast<size_t>(NL + 1), 0);
      for (int l = 0; l < NL; ++l) {
        pref_kv[static_cast<size_t>(l + 1)] = pref_kv[static_cast<size_t>(l)] + layer_kv_bytes[static_cast<size_t>(l)];
        pref_wt[static_cast<size_t>(l + 1)] = pref_wt[static_cast<size_t>(l)] + m.layer_attn_bytes[l] + m.layer_ffn_bytes[l];
      }

      auto run_hetero_dp = [&](bool require_full_vram) -> std::vector<int> {
        struct DpSt { double obj = std::numeric_limits<double>::infinity(); double sum_ms = 0.0; double max_ms = 0.0; int prev = -1; };
        std::vector<std::vector<DpSt>> dp(ng + 1, std::vector<DpSt>(static_cast<size_t>(NL + 1)));
        dp[0][0] = {0.0, 0.0, 0.0, -1};
        const double pcie_bw = std::max(4.0, hw.pcie_h2d_bw_gbs);

        for (size_t k = 1; k <= ng; ++k) {
          const size_t g = k - 1;
          const bool is_first = (g == 0);
          const bool is_last = (k == ng);
          const uint64_t fixed_extra = core_stage_ws + (is_first ? opts.vision_vram_bytes : 0ull) +
                                       (is_last ? (head_and_norms_est + p.drafter_vram_bytes) : 0ull);
          const double bw_g = std::max(10.0, devs[g].gddr_bw_gbs);
          for (int j = static_cast<int>(k); j <= NL - static_cast<int>(ng - k); ++j) {
            for (int i = static_cast<int>(k - 1); i < j; ++i) {
              if (!std::isfinite(dp[k - 1][static_cast<size_t>(i)].obj)) continue;
              const uint64_t kv_g = pref_kv[static_cast<size_t>(j)] - pref_kv[static_cast<size_t>(i)];
              const uint64_t wt_g = pref_wt[static_cast<size_t>(j)] - pref_wt[static_cast<size_t>(i)];
              const uint64_t need_fixed = kv_g + fixed_extra;
              if (need_fixed > dev_usable[g]) continue;
              const uint64_t rem_g = dev_usable[g] - need_fixed;
              if (require_full_vram && wt_g > rem_g) continue;

              const uint64_t res_wt = std::min(wt_g, rem_g);
              const uint64_t spill_wt = (wt_g > rem_g) ? (wt_g - rem_g) : 0ull;
              const double stage_ms = (static_cast<double>(res_wt + (is_last ? head_and_norms_est : 0ull)) / 1e9) / bw_g * 1000.0 +
                                      (static_cast<double>(spill_wt) / 1e9) / pcie_bw * 1000.0;
              const auto& prev = dp[k - 1][static_cast<size_t>(i)];
              const double n_sum = prev.sum_ms + stage_ms;
              const double n_max = std::max(prev.max_ms, stage_ms);
              // Balance pipeline stage latency (0.75 * max * K) + total decode latency (0.25 * sum):
              const double n_obj = 0.75 * n_max * static_cast<double>(k) + 0.25 * n_sum;
              if (n_obj < dp[k][static_cast<size_t>(j)].obj) {
                dp[k][static_cast<size_t>(j)] = {n_obj, n_sum, n_max, i};
              }
            }
          }
        }
        if (!std::isfinite(dp[ng][static_cast<size_t>(NL)].obj)) return {};
        std::vector<int> cuts(ng + 1, 0);
        cuts[ng] = NL;
        int cur = NL;
        for (size_t k = ng; k >= 1; --k) {
          cur = dp[k][static_cast<size_t>(cur)].prev;
          cuts[k - 1] = cur;
        }
        return cuts;
      };

      std::vector<int> cuts = run_hetero_dp(/*require_full_vram=*/true);
      if (cuts.empty()) cuts = run_hetero_dp(/*require_full_vram=*/false);
      if (cuts.size() == ng + 1) {
        for (size_t g = 0; g < ng; ++g) {
          stage_l_begin[g] = cuts[g];
          stage_l_end[g] = cuts[g + 1];
        }
      } else {
        // Capacity-weighted proportional fallback if even fixed reservations are extremely tight.
        std::vector<double> w_share(ng, 1.0);
        double w_sum = 0.0;
        for (size_t g = 0; g < ng; ++g) {
          w_share[g] = std::max(1.0, static_cast<double>(dev_usable[g]) * std::sqrt(std::max(10.0, devs[g].gddr_bw_gbs)));
          w_sum += w_share[g];
        }
        int assigned = 0;
        for (size_t g = 0; g < ng; ++g) {
          const int end_l = (g + 1 == ng)
                                ? NL
                                : std::clamp(assigned + std::max(1, static_cast<int>(std::llround(
                                                static_cast<double>(NL) * (w_share[g] / w_sum)))),
                                             assigned + 1,
                                             NL - static_cast<int>(ng - 1 - g));
          stage_l_begin[g] = assigned;
          stage_l_end[g] = end_l;
          assigned = end_l;
        }
      }
    }

    for (size_t g = 0; g < ng; ++g) {
      for (int l = stage_l_begin[g]; l < stage_l_end[g]; ++l) {
        p.layer_device[static_cast<size_t>(l)] = devs[g].device;
        layer_owner_stage[static_cast<size_t>(l)] = static_cast<int>(g);
      }
    }
  }

  // Per-stage independent VRAM budgets (eliminates lumped-pool silent OOM on smaller heterogeneous GPUs!).
  const uint64_t head_and_norms =
      effective_head_and_norms_bytes(m, active_tp, opts.tp_keep_full_head_on_rank0);
  auto layer_attn_eff = [&](int l) -> uint64_t {
    return (active_tp > 1) ? ((m.layer_attn_bytes[l] + static_cast<uint64_t>(active_tp) - 1ull) / static_cast<uint64_t>(active_tp))
                           : m.layer_attn_bytes[l];
  };
  auto layer_ffn_eff = [&](int l) -> uint64_t {
    return (active_tp > 1) ? ((m.layer_ffn_bytes[l] + static_cast<uint64_t>(active_tp) - 1ull) / static_cast<uint64_t>(active_tp))
                           : m.layer_ffn_bytes[l];
  };
  std::vector<uint64_t> stage_kv(ng, 0);
  std::vector<uint64_t> stage_ws(ng, 0);
  std::vector<uint64_t> stage_wt_total(ng, 0);
  std::vector<uint64_t> stage_weight_vram(ng, 0);
  std::vector<uint64_t> dev_rem(ng, 0);
  uint64_t total_ws_sum = 0;
  uint64_t total_pp_sum = 0;

  for (size_t g = 0; g < ng; ++g) {
    const bool is_first = (g == 0);
    const bool is_last = (g + 1 == ng);
    uint64_t kv_g = 0, wt_g = 0, max_ffn_g = 0;
    for (int l = stage_l_begin[g]; l < stage_l_end[g]; ++l) {
      kv_g += layer_kv_bytes[static_cast<size_t>(l)];
      wt_g += layer_attn_eff(l) + layer_ffn_eff(l);
      max_ffn_g = std::max(max_ffn_g, layer_ffn_eff(l));
    }
    stage_kv[g] = kv_g;
    stage_wt_total[g] = wt_g;
    const uint64_t ws_base_g = core_stage_ws + (is_first ? eff_vision_vram : 0ull);
    const uint64_t draft_g = is_last ? p.drafter_vram_bytes : 0ull;
    const uint64_t head_g = is_last ? head_and_norms : 0ull;
    const bool fits_all_g = (kv_g + ws_base_g + draft_g + head_g + wt_g <= dev_usable[g]);
    const uint64_t pp_g = (!fits_all_g)
                              ? std::min<uint64_t>(360ull * 1024 * 1024, max_ffn_g * 3 + 16ull * 1024 * 1024)
                              : 0ull;
    stage_ws[g] = ws_base_g + pp_g;
    total_ws_sum += stage_ws[g];
    total_pp_sum += pp_g;

    auto gib_d = [](uint64_t b) { return static_cast<double>(b) / 1073741824.0; };
    if (kv_g + stage_ws[g] > dev_usable[g]) {
      const uint64_t min_need = kv_g + stage_ws[g] + draft_g;
      vx::fail(
          "dense_planner: VRAM insufficient on GPU {} (stage {}) — usable={:.2f} GiB, "
          "required>={:.2f} GiB (weights={:.2f} GiB, KV cache={:.2f} GiB, workspace={:.2f} GiB, drafter={:.2f} GiB). "
          "Remediation: try --kv-mode int8 or --kv-mode fp4, smaller --ctx (or --ctx auto), or lower --max-slots.",
          devs[g].device, g, gib_d(dev_usable[g]), gib_d(min_need),
          gib_d(wt_g + head_g), gib_d(kv_g), gib_d(stage_ws[g]), gib_d(draft_g));
    }
    dev_rem[g] = dev_usable[g] - (kv_g + stage_ws[g]);
    if (is_last && p.drafter_vram_bytes > 0) {
      if (dev_rem[g] >= p.drafter_vram_bytes) {
        dev_rem[g] -= p.drafter_vram_bytes;
        stage_weight_vram[g] += p.drafter_vram_bytes;
      } else if (opts.drafter_loaded) {
        vx::fail(
            "dense_planner: VRAM insufficient for active drafter on GPU {} (stage {}) — usable={:.2f} GiB, "
            "weights={:.2f} GiB, KV cache={:.2f} GiB, workspace={:.2f} GiB, drafter={:.2f} GiB (remaining={:.2f} GiB). "
            "Remediation: try --ctx auto (or smaller --ctx), --kv-mode int8 or --kv-mode fp4, lower --max-slots, or --no-drafter.",
            devs[g].device, g, gib_d(dev_usable[g]), gib_d(wt_g + head_g),
            gib_d(kv_g), gib_d(stage_ws[g]), gib_d(p.drafter_vram_bytes), gib_d(dev_rem[g]));
      } else {
        vx::fail(
            "dense_planner: VRAM insufficient for drafter reserve on GPU {} (stage {}) — usable={:.2f} GiB, "
            "weights={:.2f} GiB, KV cache={:.2f} GiB, workspace={:.2f} GiB, drafter={:.2f} GiB (remaining={:.2f} GiB). "
            "Remediation: try --ctx auto (or smaller --ctx), --kv-mode int8 or --kv-mode fp4, lower --max-slots, or --no-drafter.",
            devs[g].device, g, gib_d(dev_usable[g]), gib_d(wt_g + head_g),
            gib_d(kv_g), gib_d(stage_ws[g]), gib_d(p.drafter_vram_bytes), gib_d(dev_rem[g]));
      }
    }
  }
  p.dma_pingpong_vram_bytes = total_pp_sum;
  p.workspace_vram_bytes = total_ws_sum;
  p.host_embd_ple_bytes = m.bytes_embd + m.bytes_ple_ram;

  auto consume_dev_vram = [&](size_t g, uint64_t need) -> bool {
    if (dev_rem[g] >= need) {
      dev_rem[g] -= need;
      stage_weight_vram[g] += need;
      return true;
    }
    return false;
  };

  // Pin Head + Norms on the terminal stage (stage ng - 1), and All Attention layers on their owning GPU.
  const size_t last_stage = ng - 1;
  if (consume_dev_vram(last_stage, head_and_norms)) {
    p.pinned_head_vram_bytes = head_and_norms;
  } else {
    const uint64_t norms_fit = std::min(dev_rem[last_stage], m.bytes_norms);
    p.pinned_head_vram_bytes = norms_fit;
    consume_dev_vram(last_stage, norms_fit);
    p.host_avx2_ram_bytes += m.bytes_head + (m.bytes_norms - norms_fit);
  }

  std::vector<int> attn_order;
  for (int l = 0; l < m.n_layer; ++l) if (!m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l = 0; l < m.n_layer; ++l) if (m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l : attn_order) {
    const size_t g = static_cast<size_t>(layer_owner_stage[static_cast<size_t>(l)]);
    const uint64_t lab = layer_attn_eff(l);
    if (consume_dev_vram(g, lab)) {
      p.layers[l].attn_in_vram = true;
      p.pinned_attn_vram_bytes += lab;
      ++p.attn_layers_in_vram;
    } else {
      p.layers[l].attn_in_vram = false;
      p.host_avx2_ram_bytes += lab;
    }
  }

  // 4. Hybrid FFN split across VRAM, Async PCIe DMA (GPU), and Dual-NUMA INT8-AVX2 (CPU, FITQ-128, XQ v2.2 & FITQ 1.0).
  // Non-FITQ/non-XQ types (e.g. VTQ, K-quants) lack pre-unpacked INT8 AVX2 CPU kernels and fall back to scalar dequant on CPU,
  // so route 100% of spilled non-FITQ/non-XQ blocks through fast GPU PCIe DMA slabs instead of scalar CPU offload!
  bool all_layers_gated = true;
  bool all_fitq1_packed = true;
  bool all_layers_fitq_gguf = true;
  bool all_layers_cpu_avx2_gguf = true;
  std::vector<bool> layer_has_xq(static_cast<size_t>(m.n_layer), false);
  std::vector<bool> layer_has_txq(static_cast<size_t>(m.n_layer), false);
  auto is_fitq128_t = [](uint32_t t) {
    return t >= static_cast<uint32_t>(vx::GgmlType::FITQ_T2) &&
           t <= static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
  };
  auto is_cpu_avx2_t = [&](uint32_t t) {
    return is_fitq128_t(t) || vx::ggml_is_xq_v22(t);
  };
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    if (!ls.has_ffn_gate) all_layers_gated = false;
    const uint32_t gt = ls.has_ffn_gate ? ls.eff_ffn_gate_type() : ls.eff_ffn_up_type();
    const uint32_t ut = ls.eff_ffn_up_type();
    const uint32_t dt = ls.eff_ffn_down_type();
    if (!is_fitq128_t(dt)) {
      all_fitq1_packed = false;
    }
    if (!is_fitq128_t(gt) || !is_fitq128_t(ut) || !is_fitq128_t(dt)) {
      all_layers_fitq_gguf = false;
    }
    if (!is_cpu_avx2_t(gt) || !is_cpu_avx2_t(ut) || !is_cpu_avx2_t(dt) ||
        gt != ut || ut != dt) {
      all_layers_cpu_avx2_gguf = false;
    }
    if (vx::ggml_is_xq_v22(gt) || vx::ggml_is_xq_v22(ut) || vx::ggml_is_xq_v22(dt)) {
      layer_has_xq[static_cast<size_t>(l)] = true;
    }
    if (vx::ggml_is_txq(gt) || vx::ggml_is_txq(ut) || vx::ggml_is_txq(dt)) {
      layer_has_txq[static_cast<size_t>(l)] = true;
    }
  }
  const bool is_fitq_c = m.is_fitq_container();
  const bool ffn_is_fitq = all_layers_gated &&
                           ((is_fitq_c && all_fitq1_packed) ||
                            (!is_fitq_c && all_layers_cpu_avx2_gguf));
  const bool allow_cpu_ffn = opts.enable_cpu_avx2_overlap && (ffn_is_fitq || !opts.enable_pcie_dma_overlap);
  const double skip_r = (!is_fitq_c && all_layers_gated && all_layers_fitq_gguf && m.act == model::ActKind::GeGLU)
                            ? std::clamp(opts.cpu_geglu_skip_ratio, 0.0, 0.85)
                            : 0.0;
  const bool use_vram_gate_router = allow_cpu_ffn && (skip_r > 0.01);

  std::vector<int> layer_eff_align(static_cast<size_t>(m.n_layer), 1);
  std::vector<bool> layer_atomic_unsplit(static_cast<size_t>(m.n_layer), false);
  int64_t total_blocks_all = 0;
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    p.layers[l].layer_idx = l;
    int eff_align = std::max(1, ls.ffn_slice_align_blocks128);
    if (!is_fitq_c) {
      const auto dinfo = vx::ggml_type_info(ls.eff_ffn_down_type());
      if (dinfo && dinfo->block_elems == 256) {
        eff_align = std::lcm(eff_align, 2);
      }
    }
    const bool splittable = (ls.n_ff >= 128 * eff_align) && ((ls.n_ff % (128 * eff_align)) == 0) &&
                            (!is_fitq_c || all_fitq1_packed);
    layer_eff_align[static_cast<size_t>(l)] = eff_align;
    layer_atomic_unsplit[static_cast<size_t>(l)] = !splittable;
    if (splittable) {
      p.layers[l].total_ffn_blocks128 = ls.n_ff / 128;
      total_blocks_all += p.layers[l].total_ffn_blocks128;
    } else {
      p.layers[l].total_ffn_blocks128 = std::max(1, (ls.n_ff + 127) / 128);
      total_blocks_all += p.layers[l].total_ffn_blocks128;
    }
  }

  // Effective CPU read throughput (accounting for pre-unpacked zero-decode INT8/uint8 weights in DDR4 vs compressed FITQ over PCIe!):
  double avg_fitq_blk_b = 50.0;
  if (total_blocks_all > 0 && m.n_embd > 0) {
    avg_fitq_blk_b = static_cast<double>(m.bytes_ffn_total) /
                     (3.0 * static_cast<double>(total_blocks_all) * static_cast<double>(m.n_embd));
  }
  const bool can_unpack_i8 = ffn_is_fitq && (hw.host_ram_avail_bytes > (12ull * 1024 * 1024 * 1024));
  const double unpack_ratio = can_unpack_i8
                                  ? ((is_fitq_c ? 128.0 : 132.0) / std::max(34.0, avg_fitq_blk_b))
                                  : 1.0;

  // When a dedicated VRAM block drafter (e.g. DFlash `B = 16`, `drafter_vram_bytes > 512 MiB`) executes sustained `M = 16..32`
  // verification windows every round, `sm_86` IMMA Tensor Core compute over PCIe DMA remains M-invariant while AVX2 CPU
  // scales across ALL physical cores (`cpu_total_phys_cores`, e.g. 24 cores on 2970WX) with `MR=2` bias-free `u8` GEMM!
  const bool sustained_large_m = (p.drafter_vram_bytes >= (512ull * 1024 * 1024)) && (opts.spec_window_m >= 8);
  const double core_compute_boost =
      std::clamp(static_cast<double>(std::max(hw.cpu_total_phys_cores, hw.cpu_workers)) / std::max(1, hw.cpu_workers), 1.0, 2.0);
  // Calibrated on Dual-NUMA L1-blocked MR=2 u8 AVX2 + async DMA/CPU FFN overlap (Threadripper 2970WX + RTX 3060):
  // balances `DMA == Attention + CPU` overlap (~75% DMA on FITQ 1.0 DFlash-2, ~62% DMA on GGUF DFlash, ~50% on AR M=1).
  const double mr2_u8_boost = is_fitq_c ? 0.82 : 1.15;
  const double batch_cpu_factor = sustained_large_m
                                      ? std::min(1.0, (core_compute_boost * mr2_u8_boost) /
                                                          (1.0 + 0.14 * static_cast<double>(std::min(opts.spec_window_m, 24) - 1)))
                                      : (is_fitq_c ? 0.75 : ((opts.spec_window_m > 4) ? 0.92 : 1.0));
  const double m_cpu_eff = batch_cpu_factor * (use_vram_gate_router ? 0.68 : 1.0);
  const double active_frac = use_vram_gate_router ? (1.0 - skip_r) : 1.0;
  const double bw_dma = opts.enable_pcie_dma_overlap ? hw.pcie_h2d_bw_gbs : 0.0;
  const double cpu_bytes_factor = (use_vram_gate_router ? ((2.0 / 3.0) * active_frac) : 1.0) * unpack_ratio;
  const double eff_bw_cpu_logical = allow_cpu_ffn
                                        ? ((hw.cpu_avx2_bw_gbs * m_cpu_eff) / std::max(0.1, cpu_bytes_factor))
                                        : 0.0;
  const double auto_dma_share = (bw_dma + eff_bw_cpu_logical > 1e-6) ? (bw_dma / (bw_dma + eff_bw_cpu_logical)) : 0.0;
  const double dma_share = (opts.dma_share_override >= 0.0)
                               ? std::clamp(opts.dma_share_override, 0.0, 1.0)
                               : auto_dma_share;

  // Compute per-device FFN VRAM fraction independently so no single GPU can silently exceed its own budget!
  std::vector<uint64_t> stage_ffn_bytes(ng, 0);
  for (int l = 0; l < m.n_layer; ++l) {
    stage_ffn_bytes[static_cast<size_t>(layer_owner_stage[static_cast<size_t>(l)])] += layer_ffn_eff(l);
  }
  std::vector<double> stage_vram_frac(ng, 1.0);
  for (size_t g = 0; g < ng; ++g) {
    if (stage_ffn_bytes[g] > dev_rem[g] && stage_ffn_bytes[g] > 0) {
      if (use_vram_gate_router) {
        const double gate_tax = (1.0 - dma_share) * (1.0 / 3.0);
        const double rhs = static_cast<double>(dev_rem[g]) / static_cast<double>(stage_ffn_bytes[g]);
        stage_vram_frac[g] = std::clamp((rhs - gate_tax) / std::max(1e-6, 1.0 - gate_tax), 0.0, 1.0);
      } else {
        stage_vram_frac[g] = std::clamp(static_cast<double>(dev_rem[g]) / static_cast<double>(stage_ffn_bytes[g]), 0.0, 1.0);
      }
    }
  }

  int64_t vram_blks_sum = 0, dma_blks_sum = 0, cpu_blks_sum = 0;
  uint64_t max_single_layer_dma = 0;

  for (int l = 0; l < m.n_layer; ++l) {
    const size_t g = static_cast<size_t>(layer_owner_stage[static_cast<size_t>(l)]);
    uint64_t& rem_vram = dev_rem[g];
    const double vram_frac = stage_vram_frac[g];
    auto& lp = p.layers[l];
    const int tot = lp.total_ffn_blocks128;
    const int align = layer_eff_align[static_cast<size_t>(l)];
    if (layer_atomic_unsplit[static_cast<size_t>(l)]) {
      const uint64_t fbytes = layer_ffn_eff(l);
      const int nff = m.layers[l].n_ff;
      if (fbytes <= rem_vram) {
        rem_vram -= fbytes;
        stage_weight_vram[g] += fbytes;
        lp.vram_ffn_blocks128 = tot;
        lp.vram_neurons_override = nff;
        lp.dma_neurons_override = 0;
        lp.cpu_neurons_override = 0;
        p.static_ffn_vram_bytes += fbytes;
        vram_blks_sum += tot;
      } else if (opts.enable_pcie_dma_overlap && !is_fitq_c) {
        lp.dma_ffn_blocks128 = tot;
        lp.vram_neurons_override = 0;
        lp.dma_neurons_override = nff;
        lp.cpu_neurons_override = 0;
        p.host_pinned_dma_bytes += fbytes;
        max_single_layer_dma = std::max(max_single_layer_dma, fbytes);
        dma_blks_sum += tot;
      } else {
        lp.cpu_ffn_blocks128 = tot;
        lp.vram_neurons_override = 0;
        lp.dma_neurons_override = 0;
        lp.cpu_neurons_override = nff;
        p.host_avx2_ram_bytes += fbytes;
        p.host_avx2_active_bytes += fbytes;
        cpu_blks_sum += tot;
      }
      continue;
    }
    const uint64_t b_per_blk = (tot > 0) ? (layer_ffn_eff(l) / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b_per_blk = b_per_blk / 3;
    const bool layer_allow_cpu = allow_cpu_ffn;

    int v_blk = (static_cast<int>(std::floor(tot * vram_frac + 1e-9)) / align) * align;
    int over = tot - v_blk;
    int d_blk = 0, c_blk = 0;
    if (over > 0) {
      if (opts.enable_pcie_dma_overlap && layer_allow_cpu) {
        const int max_d_aligned = (over / align) * align;
        d_blk = std::clamp(static_cast<int>(std::nearbyint((over * dma_share) / align)) * align, 0, max_d_aligned);
        c_blk = over - d_blk;
      } else if (opts.enable_pcie_dma_overlap) {
        d_blk = over;
      } else {
        c_blk = over;
      }
    }

    uint64_t vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                           (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    while (v_blk > 0 && vram_need_l > rem_vram) {
      const int step = std::min(v_blk, align);
      v_blk -= step;
      if (opts.enable_pcie_dma_overlap && !layer_allow_cpu) d_blk += step;
      else c_blk += step;
      vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                    (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    }
    const bool gate_fits = (vram_need_l <= rem_vram);
    if (gate_fits) {
      rem_vram -= vram_need_l;
      stage_weight_vram[g] += vram_need_l;
      lp.cpu_gate_in_vram = (use_vram_gate_router && c_blk > 0);
    } else {
      const uint64_t plain_v = static_cast<uint64_t>(v_blk) * b_per_blk;
      const uint64_t take_v = std::min(rem_vram, plain_v);
      rem_vram -= take_v;
      stage_weight_vram[g] += take_v;
      lp.cpu_gate_in_vram = false;
    }

    lp.vram_ffn_blocks128 = v_blk;
    lp.dma_ffn_blocks128 = d_blk;
    lp.cpu_ffn_blocks128 = c_blk;

    p.static_ffn_vram_bytes += static_cast<uint64_t>(v_blk) * b_per_blk;
    const uint64_t l_dma_bytes = static_cast<uint64_t>(d_blk) * b_per_blk;
    p.host_pinned_dma_bytes += l_dma_bytes;
    max_single_layer_dma = std::max(max_single_layer_dma, l_dma_bytes);

    if (lp.cpu_gate_in_vram) {
      const uint64_t gb = static_cast<uint64_t>(c_blk) * gate_b_per_blk;
      const uint64_t udb = static_cast<uint64_t>(c_blk) * (b_per_blk - gate_b_per_blk);
      p.vram_cpu_gate_router_bytes += gb;
      p.host_avx2_ram_bytes += udb;
      p.host_avx2_active_bytes += static_cast<uint64_t>(std::ceil(udb * active_frac));
    } else {
      const uint64_t cb = static_cast<uint64_t>(c_blk) * b_per_blk;
      p.host_avx2_ram_bytes += cb;
      p.host_avx2_active_bytes += cb;
    }

    vram_blks_sum += v_blk;
    dma_blks_sum += d_blk;
    cpu_blks_sum += c_blk;
  }

  // Exact-size the 2-slot DMA + 2-slot Prefill CPU ping-pong buffers (single-GPU exact parity + per-GPU multi-GPU!).
  if (!multi_gpu) {
    uint64_t max_single_layer_cpu = 0;
    for (int l = 0; l < m.n_layer; ++l) {
      const int tot = p.layers[l].total_ffn_blocks128;
      const uint64_t b_per_blk = (tot > 0) ? (layer_ffn_eff(l) / static_cast<uint64_t>(tot)) : 0;
      max_single_layer_cpu = std::max(max_single_layer_cpu, static_cast<uint64_t>(p.layers[l].cpu_ffn_blocks128) * b_per_blk);
    }
    const uint64_t exact_pp = ((dma_blks_sum > 0) ? (2ull * max_single_layer_dma) : 0ull) +
                              ((cpu_blks_sum > 0) ? (2ull * max_single_layer_cpu) : 0ull) +
                              ((dma_blks_sum + cpu_blks_sum > 0) ? (4ull * 1024 * 1024) : 0ull);
    if (exact_pp < p.dma_pingpong_vram_bytes) {
      const uint64_t refund = p.dma_pingpong_vram_bytes - exact_pp;
      p.dma_pingpong_vram_bytes = exact_pp;
      p.workspace_vram_bytes = base_ws + exact_pp;
      stage_ws[0] = p.workspace_vram_bytes;
      dev_rem[0] += refund;
    }
  }

  for (int l : attn_order) {
    const size_t g = static_cast<size_t>(layer_owner_stage[static_cast<size_t>(l)]);
    uint64_t& rem_vram = dev_rem[g];
    if (rem_vram == 0) continue;
    if (layer_atomic_unsplit[static_cast<size_t>(l)]) continue;
    auto& lp = p.layers[l];
    const int tot = lp.total_ffn_blocks128;
    const int align = layer_eff_align[static_cast<size_t>(l)];
    const uint64_t b_per_blk = (tot > 0) ? (layer_ffn_eff(l) / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b = b_per_blk / 3;
    if (b_per_blk == 0) continue;

    while (lp.cpu_ffn_blocks128 >= align || lp.dma_ffn_blocks128 >= align) {
      const double cur_spill = static_cast<double>(lp.cpu_ffn_blocks128 + lp.dma_ffn_blocks128);
      const bool can_cpu = (lp.cpu_ffn_blocks128 >= align);
      const bool can_dma = (lp.dma_ffn_blocks128 >= align);
      const bool prefer_cpu = (!can_dma) ||
                              (can_cpu &&
                               (static_cast<double>(lp.cpu_ffn_blocks128) / cur_spill) >= (1.0 - dma_share));
      const bool take_cpu = prefer_cpu && can_cpu;
      const uint64_t step_b = static_cast<uint64_t>(align) * b_per_blk;
      const uint64_t step_gb = static_cast<uint64_t>(align) * gate_b;
      const uint64_t net_vram_cost = (take_cpu && lp.cpu_gate_in_vram) ? (step_b - step_gb) : step_b;
      if (rem_vram < net_vram_cost) break;
      rem_vram -= net_vram_cost;
      stage_weight_vram[g] += net_vram_cost;
      p.static_ffn_vram_bytes += step_b;
      lp.vram_ffn_blocks128 += align;
      vram_blks_sum += align;
      if (take_cpu) {
        lp.cpu_ffn_blocks128 -= align;
        cpu_blks_sum -= align;
        if (lp.cpu_gate_in_vram) {
          p.vram_cpu_gate_router_bytes -= step_gb;
          const uint64_t udb = step_b - step_gb;
          p.host_avx2_ram_bytes -= udb;
          p.host_avx2_active_bytes = (p.host_avx2_active_bytes > static_cast<uint64_t>(udb * active_frac))
                                         ? (p.host_avx2_active_bytes - static_cast<uint64_t>(udb * active_frac))
                                         : 0;
          if (lp.cpu_ffn_blocks128 == 0) lp.cpu_gate_in_vram = false;
        } else {
          p.host_avx2_ram_bytes -= step_b;
          p.host_avx2_active_bytes -= step_b;
        }
      } else {
        lp.dma_ffn_blocks128 -= align;
        dma_blks_sum -= align;
        p.host_pinned_dma_bytes -= step_b;
      }
    }
  }

  // Record exact per-GPU stage budgets & per-stage estimated latency for inspection and verification.
  p.per_device_budgets.resize(ng);
  for (size_t g = 0; g < ng; ++g) {
    auto& b = p.per_device_budgets[g];
    b.device = devs[g].device;
    b.layer_begin = stage_l_begin[g];
    b.layer_end = stage_l_end[g];
    b.usable_vram_bytes = dev_usable[g];
    b.kv_vram_bytes = stage_kv[g];
    b.workspace_vram_bytes = stage_ws[g];
    b.weight_vram_bytes = stage_weight_vram[g];
    uint64_t ov_g = 0;
    for (int l = b.layer_begin; l < b.layer_end; ++l) {
      if (!p.layers[l].attn_in_vram) ov_g += m.layer_attn_bytes[l];
      const int tot = p.layers[l].total_ffn_blocks128;
      if (tot > 0) {
        const uint64_t b_per_blk = layer_ffn_eff(l) / static_cast<uint64_t>(tot);
        ov_g += static_cast<uint64_t>(p.layers[l].dma_ffn_blocks128 + p.layers[l].cpu_ffn_blocks128) * b_per_blk;
      }
    }
    b.overflow_ram_bytes = ov_g;
    b.est_stage_ms = (static_cast<double>(b.weight_vram_bytes) / 1e9) / std::max(10.0, devs[g].gddr_bw_gbs) * 1000.0 +
                     (static_cast<double>(b.overflow_ram_bytes) / 1e9) / std::max(4.0, hw.pcie_h2d_bw_gbs) * 1000.0;
    if (g < p.route_summary.ranks.size()) b.route = p.route_summary.ranks[g];
  }

  p.total_vram_used_bytes = p.kv_cache_vram_bytes + p.workspace_vram_bytes + p.drafter_vram_bytes +
                            p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes +
                            p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes;

  if (total_blocks_all > 0) {
    p.ffn_vram_ratio = static_cast<double>(vram_blks_sum) / total_blocks_all;
    p.ffn_dma_ratio = static_cast<double>(dma_blks_sum) / total_blocks_all;
    p.ffn_cpu_ratio = static_cast<double>(cpu_blks_sum) / total_blocks_all;
  }

  // Host RAM preflight check against hw.host_ram_avail_bytes (warn >85%, actionable error >100% when enforced).
  const uint64_t host_offload_bytes = p.host_pinned_dma_bytes + p.host_avx2_ram_bytes + p.host_embd_ple_bytes;
  if (hw.host_ram_avail_bytes > 0 && host_offload_bytes > 0) {
    const double need_gib = static_cast<double>(host_offload_bytes) / 1073741824.0;
    const double avail_gib = static_cast<double>(hw.host_ram_avail_bytes) / 1073741824.0;
    if (host_offload_bytes > hw.host_ram_avail_bytes) {
      if (opts.enforce_host_ram_preflight) {
        vx::fail(
            "dense_planner: host RAM insufficient for offload — required={:.2f} GiB "
            "(pinned DMA={:.2f} GiB, CPU AVX2={:.2f} GiB, embd/PLE={:.2f} GiB), available={:.2f} GiB. "
            "Remediation: use a lower-bpw quantization (e.g. FITQ 2.0-3.0 bpw), close memory-heavy apps, "
            "or reduce --ctx / --kv-mode fp4 to keep more weights in VRAM before the OS OOM-killer terminates the process.",
            need_gib,
            static_cast<double>(p.host_pinned_dma_bytes) / 1073741824.0,
            static_cast<double>(p.host_avx2_ram_bytes) / 1073741824.0,
            static_cast<double>(p.host_embd_ple_bytes) / 1073741824.0,
            avail_gib);
      }
      std::fprintf(stderr,
                   "[PLAN] Warning: host RAM offload requires %.2f GiB (pinned DMA=%.2f GiB, CPU AVX2=%.2f GiB, embd/PLE=%.2f GiB), "
                   "exceeding available host RAM (%.2f GiB); loading may trigger OS OOM-killer.\n",
                   need_gib,
                   static_cast<double>(p.host_pinned_dma_bytes) / 1073741824.0,
                   static_cast<double>(p.host_avx2_ram_bytes) / 1073741824.0,
                   static_cast<double>(p.host_embd_ple_bytes) / 1073741824.0,
                   avail_gib);
    } else if (host_offload_bytes * 100ull > hw.host_ram_avail_bytes * 85ull) {
      std::fprintf(stderr,
                   "[PLAN] Warning: host RAM offload requires %.2f GiB (%.0f%% of %.2f GiB available host RAM); "
                   "free system RAM or use --kv-mode fp4 / smaller --ctx to avoid swapping.\n",
                   need_gib, 100.0 * need_gib / std::max(0.01, avail_gib), avail_gib);
    }
  }

  // 5. Roofline timing with Zero-Copy Spin-Doorbell (2.6 us RTT!) + Dual-NUMA `vpmaddubsw` + PCIe Full-Step Overlap:
  const uint64_t active_kv_bytes = std::min<uint64_t>(p.kv_cache_vram_bytes, 256ull * 1024 * 1024);
  const uint64_t gpu_bytes_read = p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes +
                                  p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes +
                                  p.host_pinned_dma_bytes + active_kv_bytes;
  p.est_gpu_compute_ms = (static_cast<double>(gpu_bytes_read) / 1e9) / std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  p.est_pcie_dma_ms = (p.host_pinned_dma_bytes > 0 && bw_dma > 0.1)
                          ? ((static_cast<double>(p.host_pinned_dma_bytes) / 1e9) / bw_dma * 1000.0)
                          : 0.0;
  const double cpu_phys_bw = hw.cpu_avx2_bw_gbs * m_cpu_eff;
  p.est_cpu_avx2_ms = (p.host_avx2_active_bytes > 0 && cpu_phys_bw > 0.1)
                          ? ((static_cast<double>(p.host_avx2_active_bytes) * unpack_ratio / 1e9) / cpu_phys_bw * 1000.0)
                          : 0.0;

  const double attn_head_ms = (static_cast<double>(p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes + active_kv_bytes) / 1e9) /
                              std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  const double gpu_ffn_ms = std::max(0.0, p.est_gpu_compute_ms - attn_head_ms);
  // Zero-copy spin-doorbell (`2.6 us` measured on 2970WX + RTX 3060!) * 60 layers = only `0.16 ms` total sync overhead!
  const double sync_overhead_ms = (p.host_avx2_active_bytes > 0) ? (m.n_layer * 0.004) : 0.15;

  p.est_ar_step_ms = std::max(attn_head_ms + std::max(gpu_ffn_ms, p.est_cpu_avx2_ms), p.est_pcie_dma_ms) + sync_overhead_ms;
  p.est_ar_tok_s = 1000.0 / std::max(0.1, p.est_ar_step_ms);

  p.est_draft_ms = (p.drafter_vram_bytes > 0)
                       ? ((static_cast<double>(p.drafter_vram_bytes) / 1e9) / std::max(50.0, hw.gddr_bw_gbs) * 1000.0 * 3.0 + 0.8)
                       : 0.20;
  const double verify_compute_ms = attn_head_ms * 1.05 + std::max(gpu_ffn_ms * 1.04, p.est_cpu_avx2_ms);
  p.est_verify_step_ms = std::max(p.est_draft_ms + verify_compute_ms, p.est_pcie_dma_ms) + sync_overhead_ms;

  p.est_spec_prose_tok_s = 4.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);
  p.est_spec_code_tok_s = 8.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);

  const uint64_t prefill_h2d_bytes = p.host_pinned_dma_bytes + p.host_avx2_ram_bytes;
  const double pf_chunks_4k = 4096.0 / 512.0;
  const double prefill_h2d_s = (prefill_h2d_bytes > 0)
                                   ? (pf_chunks_4k * (static_cast<double>(prefill_h2d_bytes) / 1e9) /
                                      std::max(1.0, hw.pcie_h2d_bw_gbs))
                                   : 0.0;
  double eff_tc_tops = std::max(40.0, hw.gddr_bw_gbs * 0.125);
  if (hw.cc_major == 7 && hw.cc_minor == 0) {
    eff_tc_tops = 102.0;  // Volta GV100 (Tesla V100): 125 TFLOPS HMMA.884 FP16->FP32 peak (~102 TFLOPS sustained + strip unpack)
  } else if (hw.cc_major == 7) {
    eff_tc_tops = 52.0;   // Turing TU104 (Tesla T4): 65 TFLOPS FP16 Tensor Core peak
  }
  const double prefill_4k_ops = 2.0 * static_cast<double>(m.total_params()) * 4096.0;
  const double prefill_compute_s = prefill_4k_ops / (eff_tc_tops * 1e12) + 0.12;
  p.est_prefill_tok_s = 4096.0 / (std::max(prefill_compute_s, prefill_h2d_s) + 0.02);

  return p;
}

std::string format_split_plan(const model::DenseModelSpec& m, const SplitPlan& p) {
  auto gib = [](uint64_t b) { return static_cast<double>(b) / 1073741824.0; };
  auto mib = [](uint64_t b) { return static_cast<double>(b) / 1048576.0; };

  std::string numa_str = "all";
  if (!p.hw.active_numa_nodes.empty()) {
    numa_str = "";
    for (size_t i = 0; i < p.hw.active_numa_nodes.size(); ++i) {
      if (i > 0) numa_str += ",";
      numa_str += std::to_string(p.hw.active_numa_nodes[i]);
    }
  }

  std::string out;
  const char* brand_name =
#ifdef CX_BRAND_NAME
      CX_BRAND_NAME;
#else
      "CUDAXceed-Dense";
#endif
  const char* ver_str = VX_VERSION_STR;
  const std::string arch_tag = std::format("sm_{}{}", p.hw.cc_major, p.hw.cc_minor);
  out += std::format("================================================================================\n");
  out += std::format(" {} v{} ({}) Full-VRAM & 3-Way Offload Plan\n", brand_name, ver_str, arch_tag);
  out += std::format("================================================================================\n");
  out += std::format(" Model          : {} ({}, {}, {:.2f}B params, {} layers)\n",
                     m.name, model::family_name(m.family), model::act_name(m.act),
                     m.total_params() / 1e9, m.n_layer);
  out += std::format(" Attention Topo : {} Local SWA + {} Global ({} K==V unified) | Tied Head: {}\n",
                     m.count_sliding_layers(), m.count_global_layers(), m.count_k_eq_v_layers(),
                     m.tied_lm_head ? "yes" : "no");
  if (m.is_fitq_container() && !m.fitq1_recipe_summary.empty()) {
    out += std::format(" Weight Recipe  : {} ({}) | Eff={:.2f} bpw ({:.2f} GiB)\n",
                       m.is_fitq2_container ? "FITQ 2.0" : "FITQ 1.0",
                       m.fitq1_recipe_summary, m.effective_bpw(), gib(m.total_model_bytes()));
  } else {
    out += std::format(" Weight Recipe  : Attn={} | LocalFFN={} | GlobalFFN={} | Eff={:.2f} bpw ({:.2f} GiB)\n",
                       vx::ggml_type_name(m.attn_type), vx::ggml_type_name(m.ffn_type),
                       vx::ggml_type_name(m.global_ffn_type), m.effective_bpw(), gib(m.total_model_bytes()));
  }
  const int n_dev = std::max(1, static_cast<int>(p.opts.devices.size()));
  if (p.tp_world > 1) {
    out += std::format(" Target GPU     : {}x {} [TP={} {}] | Usable {:.2f} GiB/GPU ({:.2f} GiB total, {})\n",
                       p.tp_world, p.hw.gpu_name, p.tp_world, p.tp_link_label,
                       gib(p.usable_vram_budget), gib(p.usable_vram_budget * static_cast<uint64_t>(p.tp_world)),
                       p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM");
  } else if (n_dev > 1) {
    uint64_t sum_phys = 0;
    for (const auto& r : p.route_summary.ranks) sum_phys += r.vram_bytes;
    if (sum_phys == 0) sum_phys = p.hw.vram_total_bytes * static_cast<uint64_t>(n_dev);
    if (p.route_summary.is_heterogeneous() && !p.route_summary.ranks.empty()) {
      std::string names;
      for (size_t i = 0; i < p.route_summary.ranks.size(); ++i) {
        if (i > 0) names += " + ";
        names += p.route_summary.ranks[i].name.empty() ? "CUDA GPU" : p.route_summary.ranks[i].name;
      }
      out += std::format(" Target GPU     : {} GPUs ({}) | Usable {:.2f} / {:.2f} GiB ({})\n",
                         n_dev, names, gib(p.usable_vram_budget), gib(sum_phys),
                         p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
    } else {
      out += std::format(" Target GPU     : {}x {} | Usable {:.2f} / {:.2f} GiB ({})\n",
                         n_dev, p.hw.gpu_name, gib(p.usable_vram_budget), gib(sum_phys),
                         p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
    }
  } else {
    out += std::format(" Target GPU     : {} | Usable {:.2f} / {:.2f} GiB ({})\n",
                       p.hw.gpu_name, gib(p.usable_vram_budget), gib(p.hw.vram_total_bytes),
                       p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
  }
  out += std::format(" Bandwidths     : HBM/GDDR {:.1f} GB/s | PCIe H2D {:.2f} GB/s | NUMA[{}] INT8-AVX2 {:.1f} GB/s ({} cores)\n",
                     p.hw.gddr_bw_gbs, p.hw.pcie_h2d_bw_gbs, numa_str, p.hw.cpu_avx2_bw_gbs, p.hw.cpu_workers);
  out += std::format("--------------------------------------------------------------------------------\n");
  out += std::format(" VRAM Allocation Ledger ({:.2f} / {:.2f} GiB used):\n",
                     gib(p.total_vram_used_bytes), gib(p.usable_vram_budget));
  const char* kv_lbl =
      (p.opts.kv_xq_bits == 2) ? "XQ-KV2"
      : (p.opts.kv_xq_bits == 3) ? "XQ-KV3"
      : (p.opts.kv_xq_bits == 4) ? "XQ-KV4"
      : (p.opts.kv_fp4 ? "FP4" : (p.opts.kv_fp8_or_q8 ? "INT8" : "FP16"));
  const int disp_slots = std::clamp(p.opts.max_slots, 1, 128);
  if (p.paged_kv_global_blocks > 0) {
    out += std::format("   - {} Paged KV ({}x, pool={} tok) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, disp_slots, p.paged_kv_global_blocks * 16, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  } else if (disp_slots > 1) {
    out += std::format("   - {} KV Cache ({}x ctx={}) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, disp_slots, p.opts.max_context, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  } else {
    out += std::format("   - {} KV Cache (ctx={}) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, p.opts.max_context, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  }
  out += std::format("   - Workspace + PingPong   : {:6.1f} MiB  (Exact 2-layer DMA ring: {:.1f} MiB)\n",
                     mib(p.workspace_vram_bytes), mib(p.dma_pingpong_vram_bytes));
  out += std::format("   - VRAM Drafter (M={:2d})    : {:6.1f} MiB\n",
                     p.opts.spec_window_m, mib(p.drafter_vram_bytes));
  out += std::format("   - Pinned Head + Norms    : {:6.2f} GiB\n", gib(p.pinned_head_vram_bytes));
  out += std::format("   - Pinned Attention       : {:6.2f} GiB  ({}/{} layers 100% in VRAM)\n",
                     gib(p.pinned_attn_vram_bytes), p.attn_layers_in_vram, m.n_layer);
  out += std::format("   - Static VRAM FFN        : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks)\n",
                     gib(p.static_ffn_vram_bytes), p.ffn_vram_ratio * 100.0);
  if (p.vram_cpu_gate_router_bytes > 0) {
    out += std::format("   - VRAM GeGLU Gate Router : {:6.2f} GiB  (Routes CPU FFN -> skips {:.0f}% cold channels!)\n",
                       gib(p.vram_cpu_gate_router_bytes), p.opts.cpu_geglu_skip_ratio * 100.0);
  }
  out += std::format(" Host Memory-Controller NUMA RAM Ledger:\n");
  out += std::format("   - Async PCIe DMA FFN     : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks -> Stream 1 H2D)\n",
                     gib(p.host_pinned_dma_bytes), p.ffn_dma_ratio * 100.0);
  out += std::format("   - Dual-NUMA INT8-AVX2    : {:6.2f} GiB  ({:5.1f}% of FFN -> Active read {:.2f} GiB/step!)\n",
                     gib(p.host_avx2_ram_bytes), p.ffn_cpu_ratio * 100.0, gib(p.host_avx2_active_bytes));
  if (p.host_embd_ple_bytes > 0) {
    out += std::format("   - Host TokenEmbd / PLE   : {:6.2f} GiB  (O(1) row gather)\n", gib(p.host_embd_ple_bytes));
  }
  out += std::format("--------------------------------------------------------------------------------\n");
  out += std::format(" Roofline Timing & Throughput Projection:\n");
  out += std::format("   - Step Overlap           : GPU {:.1f} ms || PCIe DMA {:.1f} ms || CPU AVX2 {:.1f} ms (+Draft {:.1f} ms)\n",
                     p.est_gpu_compute_ms, p.est_pcie_dma_ms, p.est_cpu_avx2_ms, p.est_draft_ms);
  out += std::format("   - Pure AR Decode (M=1)   : {:6.1f} tok/s  ({:.1f} ms/tok)\n",
                     p.est_ar_tok_s, p.est_ar_step_ms);
  out += std::format("   - SpecDecode Prose       : {:6.1f} tok/s  (E[tau] = 4.5, M = {})\n",
                     p.est_spec_prose_tok_s, p.opts.spec_window_m);
  out += std::format("   - SpecDecode Code/JSON   : {:6.1f} tok/s  (E[tau] = 8.5, M = {})\n",
                     p.est_spec_code_tok_s, p.opts.spec_window_m);
  out += std::format("   - Pure Prefill (4K)      : {:6.0f} tok/s  ({})\n",
                     p.est_prefill_tok_s,
                     (p.hw.cc_major == 7) ? "Volta sm_70 FP16 WMMA Tensor Core" : "Double-Buffered H2D + Tensor Core");
  if (!p.per_device_budgets.empty()) {
    out += std::format("--------------------------------------------------------------------------------\n");
    out += p.route_summary.format_report(
        p.per_device_budgets.size() > 1 ? "hetero-pp" : "single",
        p.per_device_budgets.size() > 1 ? "Pinned Portable Host / Same-Arch NVLink P2P" : "local");
    if (p.per_device_budgets.size() > 1) {
      for (size_t g = 0; g < p.per_device_budgets.size(); ++g) {
        const auto& b = p.per_device_budgets[g];
        const uint64_t used_g = b.kv_vram_bytes + b.workspace_vram_bytes + b.weight_vram_bytes;
        out += std::format("   Stage {} (GPU {}): layers [{:2d}, {:2d}) | VRAM {:.2f}/{:.2f} GiB | Overflow {:.2f} GiB | Est {:.1f} ms\n",
                           g, b.device, b.layer_begin, b.layer_end, gib(used_g), gib(b.usable_vram_bytes),
                           gib(b.overflow_ram_bytes), b.est_stage_ms);
      }
    }
  }
  out += std::format("================================================================================\n");
  return out;
}

AutoContextRecommendation recommend_auto_context_length(
    const model::DenseModelSpec& model,
    const HardwareEnvelope& hw,
    const PlanOptions& base_opts,
    const std::function<bool(int)>& extra_fit_check,
    const std::function<void(int, PlanOptions&)>& customize_opts) {
  validate_xq_kv_options(model, base_opts, /*is_tp=*/false, "dense_planner");
  {
    const int req_tp = (base_opts.tp_world == 2 || base_opts.tp_world == 4)
                           ? base_opts.tp_world
                           : ((base_opts.parallel_pref == ParallelPref::TensorParallel &&
                               (base_opts.devices.size() == 2 || base_opts.devices.size() == 4))
                                  ? static_cast<int>(base_opts.devices.size())
                                  : 1);
    if (!model.is_fitq_container() && req_tp > 1 && (base_opts.kv_fp4 || base_opts.kv_q4_fwht)) {
      vx::fail("dense_planner: --kv-fp4/--kv-q4 is not supported on GGUF TP={} "
               "(supported on single-GPU, --pp, and FITQ TP=2); use --kv-q8 or --kv-f16 instead",
               req_tp);
    }
  }
  AutoContextRecommendation rec;
  const int model_cap = (model.ctx_train > 0) ? model.ctx_train : 131072;
  rec.max_model_context = model_cap;

  auto per_gpu_vram_ok = [](const SplitPlan& sp) -> bool {
    if (sp.total_vram_used_bytes > sp.usable_vram_budget) return false;
    for (const auto& b : sp.per_device_budgets) {
      if (b.kv_vram_bytes + b.workspace_vram_bytes + b.weight_vram_bytes > b.usable_vram_bytes) {
        return false;
      }
    }
    return true;
  };

  auto try_build = [&](int cand, SplitPlan& sp_out) -> bool {
    try {
      PlanOptions po = base_opts;
      po.max_context = cand;
      if (customize_opts) customize_opts(cand, po);
      sp_out = build_split_plan(model, hw, po);
      return true;
    } catch (const std::exception&) {
      return false;
    }
  };

  auto mandatory_vram_ok = [&](const SplitPlan& sp) -> bool {
    if (sp.attn_layers_in_vram != model.n_layer) return false;
    const uint64_t required_head_and_norms =
        effective_head_and_norms_bytes(model, sp.tp_world, sp.opts.tp_keep_full_head_on_rank0);
    if (sp.pinned_head_vram_bytes < required_head_and_norms) return false;
    return per_gpu_vram_ok(sp);
  };

  // Probe baseline at 4096 first. When 4096 does not fit (e.g., high --max-slots + FP16 KV),
  // prefer the largest compact tier in {2048, 1024, 512} that still achieves 100% Full-VRAM
  // before falling back to a heavily spilled hybrid compact tier (e.g. 2% VRAM FFN at 19x slower speed).
  SplitPlan baseline{};
  bool has_baseline = false;
  if (4096 <= model_cap) {
    SplitPlan bsp;
    if (try_build(4096, bsp) && mandatory_vram_ok(bsp)) {
      baseline = std::move(bsp);
      has_baseline = true;
    }
  }
  if (!has_baseline) {
    static constexpr int kCompactFullVramTiers[] = {2048, 1024, 512};
    for (int bctx : kCompactFullVramTiers) {
      if (bctx > model_cap) continue;
      SplitPlan bsp;
      if (try_build(bctx, bsp) && mandatory_vram_ok(bsp) && bsp.ffn_vram_ratio >= 0.999) {
        baseline = std::move(bsp);
        has_baseline = true;
        break;
      }
    }
  }
  if (!has_baseline) {
    static constexpr int kCompactFallbackTiers[] = {2048, 1024, 512, 256, 128};
    for (int bctx : kCompactFallbackTiers) {
      if (bctx > model_cap) continue;
      SplitPlan bsp;
      if (try_build(bctx, bsp) && mandatory_vram_ok(bsp)) {
        baseline = std::move(bsp);
        has_baseline = true;
        break;
      }
    }
  }

  auto eval_cand = [&](int cand, bool check_ffn_preserved, SplitPlan& sp_out) -> bool {
    if (extra_fit_check && !extra_fit_check(cand)) return false;
    if (!try_build(cand, sp_out)) return false;
    if (!mandatory_vram_ok(sp_out)) return false;
    if (check_ffn_preserved && has_baseline) {
      if (base_opts.drafter_vram_bytes > 0 && baseline.drafter_vram_bytes > 0 && sp_out.drafter_vram_bytes == 0) {
        return false;
      }
      const bool ffn_preserved =
          (baseline.ffn_vram_ratio >= 0.999)
              ? (sp_out.ffn_vram_ratio >= 0.999)
              : (sp_out.ffn_vram_ratio + 0.10 >= baseline.ffn_vram_ratio);
      if (!ffn_preserved) return false;
    }
    return true;
  };

  // All context tiers from 131072 down to 128 (compact tiers ALWAYS evaluated even when extra_fit_check is null!).
  static constexpr int kAllTiers[] = {131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024, 512, 256, 128};

  // Pass 1: preserve 100% Full-VRAM or hybrid FFN balance across all context tiers
  if (has_baseline) {
    for (int cand : kAllTiers) {
      if (cand > model_cap) continue;
      SplitPlan sp;
      if (eval_cand(cand, /*check_ffn_preserved=*/true, sp)) {
        rec.recommended_context = cand;
        rec.kv_vram_bytes = sp.kv_cache_vram_bytes;
        rec.ffn_vram_ratio = sp.ffn_vram_ratio;
        rec.reason = (sp.ffn_vram_ratio >= 0.999)
                         ? "largest context preserving 100% Full-VRAM weights"
                         : "largest context preserving VRAM attention + hybrid FFN balance";
        return rec;
      }
    }
  }

  // Pass 2: relax FFN preservation while still enforcing full VRAM attention + strict per-GPU VRAM fit
  for (int cand : kAllTiers) {
    if (cand > model_cap) continue;
    SplitPlan sp;
    if (eval_cand(cand, /*check_ffn_preserved=*/false, sp)) {
      rec.recommended_context = cand;
      rec.kv_vram_bytes = sp.kv_cache_vram_bytes;
      rec.ffn_vram_ratio = sp.ffn_vram_ratio;
      rec.reason = (cand < 4096)
                       ? "largest compact context tier fitting per-GPU VRAM constraints"
                       : "largest context fitting VRAM + caller fit constraints";
      return rec;
    }
  }

  vx::fail("dense_planner: --ctx auto could not find a context length fitting VRAM and per-GPU budgets "
           "(tested down to 128 tokens for '{}'; reduce --max-slots, enable --kv-q8/--kv-fp4, or adjust --tensor-split)",
           model.name);
}

int compute_auto_paged_kv_pool_tokens(int user_slots,
                                      int ctx,
                                      bool has_explicit_pool,
                                      int explicit_pool_tokens) {
  if (has_explicit_pool) return std::max(0, explicit_pool_tokens);
  const int64_t lo = static_cast<int64_t>(std::max(128, ctx));
  const int64_t hi = std::max<int64_t>(lo, 65536LL);  // Always lo <= hi (zero std::clamp UB for ctx > 65536!)
  const int64_t scaled = static_cast<int64_t>(std::max(1, user_slots)) * lo;
  return static_cast<int>(std::clamp<int64_t>(scaled, lo, hi));
}

AutoContextAndPoolResult resolve_auto_context_and_paged_pool(
    const model::DenseModelSpec& model,
    const HardwareEnvelope& hw,
    const PlanOptions& base_opts,
    int user_slots,
    bool ctx_is_auto,
    int explicit_ctx,
    bool has_explicit_pool,
    int explicit_pool_tokens,
    const std::function<bool(int)>& extra_fit_check,
    const std::function<void(int, PlanOptions&)>& customize_opts) {
  auto compute_pool = [&](int ctx) -> int {
    return compute_auto_paged_kv_pool_tokens(user_slots, ctx, has_explicit_pool, explicit_pool_tokens);
  };

  AutoContextAndPoolResult out{};
  if (ctx_is_auto) {
    out.rec = recommend_auto_context_length(
        model, hw, base_opts, extra_fit_check,
        [&](int cand_ctx, PlanOptions& po) {
          po.paged_kv_pool_tokens = compute_pool(cand_ctx);
          if (customize_opts) customize_opts(cand_ctx, po);
        });
    out.context = out.rec.recommended_context;
  } else {
    out.context = std::max(128, explicit_ctx);
  }
  out.paged_kv_pool_tokens = compute_pool(out.context);
  return out;
}


// ============================================================================
// Multi-GPU Auto Topology Selector & Serving Plan (TP=1 / TP=2 / TP=4)
// ============================================================================
uint64_t estimate_companion_drafter_vram_bytes(const model::DenseModelSpec& drafter_spec) {
  return drafter_spec.total_model_bytes() + kCompanionDrafterWorkspaceReserveBytes;
}

TopologySelection select_optimal_gpu_topology(const model::DenseModelSpec& model,
                                              const std::vector<GpuCandidate>& gpus,
                                              const std::vector<GpuPairLink>& links,
                                              const PlanOptions& base_opts,
                                              uint64_t drafter_vram_tp1,
                                              uint64_t drafter_vram_tp2,
                                              bool allow_tp2,
                                              uint64_t lora_vram_tp2,
                                              DrafterTopologyKind drafter_kind,
                                              bool tp_link_force_p2p,
                                              uint64_t drafter_vram_tp4,
                                              uint64_t lora_vram_tp4) {
  TopologySelection sel;
  if (gpus.empty()) {
    sel.devices = {0};
    sel.tp_world = 1;
    sel.link_label = "single-gpu";
    sel.reason = "no probed GPUs; defaulting to device 0";
    return sel;
  }

  auto make_env_single = [](const GpuCandidate& g) {
    HardwareEnvelope e;
    e.gpu_name = g.name;
    e.cc_major = g.cc_major > 0 ? g.cc_major : 7;
    e.cc_minor = g.cc_minor;
    e.is_wddm = g.is_wddm;
    e.vram_total_bytes = g.vram_total_bytes;
    e.vram_free_bytes = g.vram_free_bytes > 0 ? g.vram_free_bytes : g.vram_total_bytes;
    e.gddr_bw_gbs = g.hbm_bw_gbs > 10.0 ? g.hbm_bw_gbs : 320.0;
    return e;
  };

  bool is_dflash = false;
  bool can_shard_dflash_tp2 = false;
  bool can_shard_dflash_tp4 = false;
  switch (drafter_kind) {
    case DrafterTopologyKind::None:
    case DrafterTopologyKind::Companion:
      is_dflash = false;
      can_shard_dflash_tp2 = false;
      can_shard_dflash_tp4 = false;
      break;
    case DrafterTopologyKind::DFlashTp1:
      is_dflash = true;
      can_shard_dflash_tp2 = false;
      can_shard_dflash_tp4 = false;
      break;
    case DrafterTopologyKind::DFlashTp2:
      is_dflash = true;
      can_shard_dflash_tp2 = (drafter_vram_tp2 > 0);
      can_shard_dflash_tp4 = false;
      break;
    case DrafterTopologyKind::DFlashTp4:
      is_dflash = true;
      can_shard_dflash_tp2 = (drafter_vram_tp2 > 0);
      can_shard_dflash_tp4 = (drafter_vram_tp4 > 0);
      break;
    case DrafterTopologyKind::AutoLegacy:
    default:
      can_shard_dflash_tp2 = (drafter_vram_tp1 > 0 && drafter_vram_tp2 > 0 && drafter_vram_tp2 < drafter_vram_tp1);
      can_shard_dflash_tp4 = (drafter_vram_tp1 > 0 && drafter_vram_tp4 > 0 && drafter_vram_tp4 < drafter_vram_tp1);
      is_dflash = can_shard_dflash_tp2 || can_shard_dflash_tp4;
      break;
  }

  const bool force_drafter_reserve =
      (drafter_kind == DrafterTopologyKind::Companion ||
       drafter_kind == DrafterTopologyKind::DFlashTp1 ||
       drafter_kind == DrafterTopologyKind::DFlashTp2 ||
       drafter_kind == DrafterTopologyKind::DFlashTp4 ||
       (drafter_kind == DrafterTopologyKind::AutoLegacy &&
        (drafter_vram_tp1 > 0 || drafter_vram_tp2 > 0 || drafter_vram_tp4 > 0)));

  auto try_eval = [&](const HardwareEnvelope& env, int tp, bool nvlink, uint64_t df_vram,
                      bool keep_full_head_rank0,
                      bool& out_full_vram, double& out_ffn_ratio, uint64_t& out_spare) -> bool {
    PlanOptions o = base_opts;
    o.tp_world = tp;
    o.tp_nvlink = (tp > 1) && nvlink;
    o.max_slots = std::max(1, base_opts.max_slots);
    o.drafter_vram_bytes = df_vram;
    o.drafter_loaded = base_opts.drafter_loaded || (force_drafter_reserve && df_vram > 0);
    if (tp == 4 && (lora_vram_tp4 > 0 || lora_vram_tp2 > 0)) {
      o.lora_vram_bytes = (lora_vram_tp4 > 0) ? lora_vram_tp4 : lora_vram_tp2;
    } else if (tp > 1 && lora_vram_tp2 > 0) {
      o.lora_vram_bytes = lora_vram_tp2;
    }
    o.tp_keep_full_head_on_rank0 = (tp > 1) && keep_full_head_rank0;
    try {
      const auto sp = build_split_plan(model, env, o);
      out_full_vram = (sp.ffn_vram_ratio >= 0.999 && sp.attn_layers_in_vram == model.n_layer);
      out_ffn_ratio = sp.ffn_vram_ratio;
      out_spare = (sp.usable_vram_budget > sp.total_vram_used_bytes)
                      ? (sp.usable_vram_budget - sp.total_vram_used_bytes)
                      : 0ull;
      return true;
    } catch (...) {
      out_full_vram = false;
      out_ffn_ratio = 0.0;
      out_spare = 0ull;
      return false;
    }
  };

  // 1) Pick the best single GPU (most Full-VRAM fit -> highest free VRAM -> highest BW/CC).
  size_t best_single_idx = 0;
  bool best_single_full = false;
  double best_single_ffn = -1.0;
  uint64_t best_single_spare = 0;
  double best_single_score = -1e18;
  for (size_t i = 0; i < gpus.size(); ++i) {
    const auto env = make_env_single(gpus[i]);
    bool full = false;
    double ffn_r = 0.0;
    uint64_t spare = 0;
    const bool ok = try_eval(env, 1, false, drafter_vram_tp1, false, full, ffn_r, spare);
    const double free_gib = static_cast<double>(env.vram_free_bytes) / 1073741824.0;
    const double score = (ok ? 1e6 : 0.0) + (full ? 5e5 : 0.0) + ffn_r * 1e5 +
                         free_gib * 100.0 + env.gddr_bw_gbs * 0.25 + env.cc_major * 20.0;
    if (score > best_single_score) {
      best_single_score = score;
      best_single_idx = i;
      best_single_full = full;
      best_single_ffn = ffn_r;
      best_single_spare = spare;
    }
  }

  if (gpus.size() < 2 || !allow_tp2) {
    const auto& g = gpus[best_single_idx];
    sel.devices = {g.device_id};
    sel.tp_world = 1;
    sel.link_label = "single-gpu";
    sel.reason = std::format("single GPU {} ({:.1f} GiB free, {:.0f}% FFN VRAM)",
                             g.device_id, g.vram_free_bytes / 1073741824.0,
                             std::max(0.0, best_single_ffn) * 100.0);
    return sel;
  }

  auto find_link = [&](int a, int b) -> GpuPairLink {
    for (const auto& lk : links) {
      if ((lk.dev_a == a && lk.dev_b == b) || (lk.dev_a == b && lk.dev_b == a)) return lk;
    }
    GpuPairLink def;
    def.dev_a = a;
    def.dev_b = b;
    return def;
  };

  // 2) Evaluate every candidate 2-GPU pair (preferring NVLink > PCIe P2P > Host-LL8, matching CC, max symmetric free VRAM).
  bool have_valid_pair = false;
  size_t best_a = 0, best_b = 1;
  GpuPairLink best_link{};
  bool best_eff_p2p = false;
  bool best_eff_nvlink = false;
  uint64_t best_pair_spare = 0;
  double best_pair_score = -1e18;
  for (size_t i = 0; i < gpus.size(); ++i) {
    for (size_t j = i + 1; j < gpus.size(); ++j) {
      const auto& ga = gpus[i];
      const auto& gb = gpus[j];
      const auto lk = find_link(ga.device_id, gb.device_id);
      // Mirror `prepare_tp_p2p()` Auto policy: require bidirectional native P2P atomics or PIX switch unless forced.
      const bool eff_p2p = lk.p2p_supported &&
                           (tp_link_force_p2p || lk.p2p_atomic ||
                            lk.topo == vx::probe::PairTopo::Pix);
      const bool eff_nvlink = lk.nvlink_active && eff_p2p;

      HardwareEnvelope env = make_env_single(ga);
      const auto env_b = make_env_single(gb);
      env.vram_total_bytes = std::min(env.vram_total_bytes, env_b.vram_total_bytes);
      env.vram_free_bytes = std::min(env.vram_free_bytes, env_b.vram_free_bytes);
      env.gddr_bw_gbs = std::min(env.gddr_bw_gbs, env_b.gddr_bw_gbs);

      const bool dflash_sharded = is_dflash && can_shard_dflash_tp2 && eff_p2p;
      const uint64_t df_vram = dflash_sharded ? drafter_vram_tp2 : drafter_vram_tp1;
      const bool need_full_head_rank0 = is_dflash && !dflash_sharded;
      bool full = false;
      double ffn_r = 0.0;
      uint64_t spare = 0;
      if (!try_eval(env, 2, eff_nvlink, df_vram, need_full_head_rank0, full, ffn_r, spare) || !full) {
        continue;
      }

      const double sym_free_gib = static_cast<double>(env.vram_free_bytes) / 1073741824.0;
      const double link_bonus = eff_nvlink ? 1e6
                              : (eff_p2p ? (4e5 + lk.p2p_bi_gbs * 1000.0) : 0.0);
      const double arch_bonus = (ga.cc_major == gb.cc_major) ? 5e4 : 0.0;
      const double sym_ratio = static_cast<double>(std::min(ga.vram_total_bytes, gb.vram_total_bytes)) /
                               static_cast<double>(std::max<uint64_t>(1ull, std::max(ga.vram_total_bytes, gb.vram_total_bytes)));
      const double score = link_bonus + arch_bonus + sym_free_gib * 500.0 + sym_ratio * 2e4 + env.gddr_bw_gbs;
      if (!have_valid_pair || score > best_pair_score) {
        have_valid_pair = true;
        best_pair_score = score;
        best_a = i;
        best_b = j;
        best_link = lk;
        best_eff_p2p = eff_p2p;
        best_eff_nvlink = eff_nvlink;
        best_pair_spare = spare;
      }
    }
  }

  // 2b) Evaluate 4-GPU TP=4 cliques when >= 4 GPUs are visible (preferring full-mesh 4x NVLink > 4x PCIe-P2P > 4x Host-LL8):
  bool have_valid_quad = false;
  std::array<size_t, 4> best_quad = {0, 1, 2, 3};
  bool best_quad_eff_p2p = false;
  bool best_quad_eff_nvlink = false;
  uint64_t best_quad_spare = 0;
  double best_quad_score = -1e18;
  if (gpus.size() >= 4) {
    const size_t n = gpus.size();
    for (size_t a = 0; a < n; ++a) {
      for (size_t b = a + 1; b < n; ++b) {
        for (size_t c = b + 1; c < n; ++c) {
          for (size_t d = c + 1; d < n; ++d) {
            const std::array<size_t, 4> idx = {a, b, c, d};
            bool all_p2p = true;
            bool all_nvlink = true;
            double min_bi_gbs = 1e9;
            for (int p = 0; p < 4; ++p) {
              for (int q = p + 1; q < 4; ++q) {
                const auto lk = find_link(gpus[idx[p]].device_id, gpus[idx[q]].device_id);
                const bool ep = lk.p2p_supported &&
                                (tp_link_force_p2p || lk.p2p_atomic ||
                                 lk.topo == vx::probe::PairTopo::Pix);
                const bool env = lk.nvlink_active && ep;
                all_p2p = all_p2p && ep;
                all_nvlink = all_nvlink && env;
                if (lk.p2p_bi_gbs > 0.0) min_bi_gbs = std::min(min_bi_gbs, lk.p2p_bi_gbs);
              }
            }
            if (min_bi_gbs > 1e8) min_bi_gbs = 0.0;

            HardwareEnvelope env4 = make_env_single(gpus[a]);
            uint64_t max_tot = gpus[a].vram_total_bytes;
            bool same_cc = true;
            for (int k = 1; k < 4; ++k) {
              const auto ek = make_env_single(gpus[idx[k]]);
              env4.vram_total_bytes = std::min(env4.vram_total_bytes, ek.vram_total_bytes);
              env4.vram_free_bytes = std::min(env4.vram_free_bytes, ek.vram_free_bytes);
              env4.gddr_bw_gbs = std::min(env4.gddr_bw_gbs, ek.gddr_bw_gbs);
              max_tot = std::max(max_tot, gpus[idx[k]].vram_total_bytes);
              if (gpus[idx[k]].cc_major != gpus[a].cc_major) same_cc = false;
            }

            const bool dflash_sharded4 = is_dflash && can_shard_dflash_tp4 && all_p2p;
            const uint64_t df_vram4 = dflash_sharded4 ? drafter_vram_tp4 : drafter_vram_tp1;
            const bool need_full_head_rank0_4 = is_dflash && !dflash_sharded4;
            bool full4 = false;
            double ffn_r4 = 0.0;
            uint64_t spare4 = 0;
            if (!try_eval(env4, 4, all_nvlink, df_vram4, need_full_head_rank0_4, full4, ffn_r4, spare4) || !full4) {
              continue;
            }

            const double sym_free_gib = static_cast<double>(env4.vram_free_bytes) / 1073741824.0;
            const double link_bonus = all_nvlink ? 1e6 : (all_p2p ? (4e5 + min_bi_gbs * 1000.0) : 0.0);
            const double arch_bonus = same_cc ? 5e4 : 0.0;
            const double sym_ratio = static_cast<double>(env4.vram_total_bytes) /
                                     static_cast<double>(std::max<uint64_t>(1ull, max_tot));
            const double score = link_bonus + arch_bonus + sym_free_gib * 500.0 + sym_ratio * 2e4 + env4.gddr_bw_gbs;
            if (!have_valid_quad || score > best_quad_score) {
              have_valid_quad = true;
              best_quad_score = score;
              best_quad = idx;
              best_quad_eff_p2p = all_p2p;
              best_quad_eff_nvlink = all_nvlink;
              best_quad_spare = spare4;
            }
          }
        }
      }
    }
  }

  // 3) Choose 4-GPU TP=4 vs 2-GPU TP=2 vs Best 1-GPU:
  //    - Neither 1-GPU nor 2-GPU fits 100% Full-VRAM, and 4-GPU fits -> ALWAYS pick TP=4! (e.g. Llama-70B on 4x V100-16GB)
  //    - Full-mesh 4x NVLink when 2-GPU is non-NVLink or VRAM-tight (<2.5 GiB spare) -> upgrade to 4x NVLink TP=4!
  const bool pair_tight = !have_valid_pair || (best_pair_spare < (2560ull * 1024 * 1024));
  const bool prefer_tp4 = have_valid_quad &&
                          ((!best_single_full && !have_valid_pair) ||
                           (best_quad_eff_nvlink && (!have_valid_pair || !best_eff_nvlink || pair_tight)));
  if (prefer_tp4) {
    sel.devices = {gpus[best_quad[0]].device_id, gpus[best_quad[1]].device_id,
                   gpus[best_quad[2]].device_id, gpus[best_quad[3]].device_id};
    sel.tp_world = 4;
    sel.tp_p2p = best_quad_eff_p2p;
    sel.tp_nvlink = best_quad_eff_nvlink;
    sel.link_label = best_quad_eff_nvlink
                         ? "NVLink-P2P"
                         : (best_quad_eff_p2p ? "PCIe-P2P" : "PCIe-Host-LL8");
    uint64_t sym_free = gpus[best_quad[0]].vram_free_bytes;
    for (int k = 1; k < 4; ++k) sym_free = std::min(sym_free, gpus[best_quad[k]].vram_free_bytes);
    sel.reason = std::format("4x TP=4 ({},{},{},{}) via {} ({:.1f} GiB/GPU sym free, {:.1f} GiB/GPU spare)",
                             sel.devices[0], sel.devices[1], sel.devices[2], sel.devices[3], sel.link_label,
                             sym_free / 1073741824.0, best_quad_spare / 1073741824.0);
    return sel;
  }

  //    - Model does NOT fit 100% Full-VRAM on best 1-GPU, and DOES fit on best 2-GPU pair -> ALWAYS pick TP=2!
  //    - Active NVLink P2P pair -> ALWAYS pick TP=2 (doubles HBM2 BW + doubles KV/DFlash capacity)!
  //    - Fast PCIe P2P pair (>= 18 GB/s bi or PIX switch) when 1-GPU has < 2.5 GiB spare VRAM (tight for batching/DFlash) -> pick TP=2!
  //    - Non-P2P (Host-LL8) when 1-GPU ALREADY fits 100% Full-VRAM -> stay on 1-GPU (avoids cross-PCIe Host-LL8 penalty)!
  const bool fast_pcie_p2p =
      best_eff_p2p && (best_link.p2p_bi_gbs >= 18.0 || best_link.topo == vx::probe::PairTopo::Pix);
  const bool single_tight = (best_single_spare < (2560ull * 1024 * 1024));
  const bool prefer_tp2 = have_valid_pair &&
                          (!best_single_full || best_eff_nvlink || (fast_pcie_p2p && single_tight));

  if (prefer_tp2) {
    const auto& ga = gpus[best_a];
    const auto& gb = gpus[best_b];
    sel.devices = {ga.device_id, gb.device_id};
    sel.tp_world = 2;
    sel.tp_p2p = best_eff_p2p;
    sel.tp_nvlink = best_eff_nvlink;
    sel.link_label = best_eff_nvlink
                         ? "NVLink-P2P"
                         : (best_eff_p2p ? "PCIe-P2P" : "PCIe-Host-LL8");
    const uint64_t sym_free = std::min(ga.vram_free_bytes, gb.vram_free_bytes);
    sel.reason = std::format("2x TP=2 ({},{}) via {} ({:.1f} GiB/GPU sym free, {:.1f} GiB/GPU spare)",
                             ga.device_id, gb.device_id, sel.link_label,
                             sym_free / 1073741824.0, best_pair_spare / 1073741824.0);
    return sel;
  }

  const auto& g = gpus[best_single_idx];
  sel.devices = {g.device_id};
  sel.tp_world = 1;
  sel.link_label = "single-gpu";
  sel.reason = have_valid_pair
                   ? std::format("1x GPU {} ({:.1f} GiB free, {:.1f} GiB spare; skipped non-NVLink TP=2)",
                                 g.device_id, g.vram_free_bytes / 1073741824.0, best_single_spare / 1073741824.0)
                   : std::format("1x GPU {} ({:.1f} GiB free, {:.0f}% FFN VRAM; TP=2 Full-VRAM infeasible)",
                                 g.device_id, g.vram_free_bytes / 1073741824.0, std::max(0.0, best_single_ffn) * 100.0);
  return sel;
}

ServingTopologyPlan build_serving_topology_plan(const model::DenseModelSpec& model,
                                                const HardwareEnvelope& hw,
                                                const PlanOptions& base_opts,
                                                int requested_max_slots,
                                                int requested_dflash_slots,
                                                bool has_dflash,
                                                uint64_t dflash_base_vram_bytes,
                                                uint64_t dflash_kv_per_slot_bytes,
                                                bool tp_p2p_active) {
  ServingTopologyPlan tp_plan;
  tp_plan.tp_world = std::max(1, base_opts.tp_world);
  tp_plan.tp_p2p = (tp_plan.tp_world > 1) && tp_p2p_active;
  tp_plan.tp_nvlink = (tp_plan.tp_world > 1) && base_opts.tp_nvlink && tp_p2p_active;

  // Baseline single-slot plan (guarantees we NEVER sacrifice FFN VRAM residency when auto-sizing batch/DFlash slots!).
  PlanOptions o1 = base_opts;
  o1.max_slots = 1;
  o1.drafter_vram_bytes = has_dflash ? (dflash_base_vram_bytes + dflash_kv_per_slot_bytes) : base_opts.drafter_vram_bytes;
  o1.drafter_loaded = base_opts.drafter_loaded || has_dflash;
  const auto sp1 = build_split_plan(model, hw, o1);
  const bool full_vram = (sp1.ffn_vram_ratio >= 0.999 && sp1.attn_layers_in_vram == model.n_layer);

  // Batch verify M_cap:
  //  - Full-VRAM Volta sm_70 (`k_vtq_qp_tc_m32_sm70`) & Ampere+ sm_80+ (`IMMA`): M_cap = 32!
  //  - CPU/DMA Hybrid offload (PCIe-bound): M_cap = 16 (keeps hybrid step latency tight).
  tp_plan.batch_spec_m_cap = (full_vram && hw.cc_major >= 7) ? 32 : 16;

  // 1) Resolve `max_slots` (preserving baseline `ffn_vram_ratio`):
  if (requested_max_slots > 0) {
    tp_plan.max_slots = std::clamp(requested_max_slots, 1, 128);
  } else {
    const std::vector<int> cands = base_opts.kv_q4_fwht ? std::vector<int>{32, 16, 8, 4, 2, 1}
                                                        : std::vector<int>{16, 8, 4, 2, 1};
    tp_plan.max_slots = 1;
    for (int cand : cands) {
      if (cand == 1) { tp_plan.max_slots = 1; break; }
      PlanOptions oc = o1;
      oc.max_slots = cand;
      if (has_dflash && requested_dflash_slots > 0 && dflash_kv_per_slot_bytes > 0) {
        const int df_c = std::clamp(requested_dflash_slots, 1, std::min(cand, 16));
        oc.drafter_vram_bytes = dflash_base_vram_bytes + static_cast<uint64_t>(df_c) * dflash_kv_per_slot_bytes;
      }
      const uint64_t expected_df_vram = (oc.spec_window_m > 1 || oc.drafter_loaded) ? oc.drafter_vram_bytes : 0ull;
      try {
        const auto spc = build_split_plan(model, hw, oc);
        if (spc.ffn_vram_ratio >= sp1.ffn_vram_ratio - 1e-3 &&
            spc.drafter_vram_bytes >= expected_df_vram) {
          tp_plan.max_slots = cand;
          break;
        }
      } catch (...) {
      }
    }
  }

  // Check whether switching to Q4-FWHT KV would unlock higher concurrency on tight cards:
  if (!base_opts.kv_q4_fwht && tp_plan.max_slots < 16 && requested_max_slots == 0) {
    PlanOptions oq4 = o1;
    oq4.kv_q4_fwht = true;
    oq4.kv_fp8_or_q8 = false;
    oq4.max_slots = std::min(32, std::max(8, tp_plan.max_slots * 2));
    if (has_dflash && requested_dflash_slots > 0 && dflash_kv_per_slot_bytes > 0) {
      const int df_c = std::clamp(requested_dflash_slots, 1, std::min(oq4.max_slots, 16));
      oq4.drafter_vram_bytes = dflash_base_vram_bytes + static_cast<uint64_t>(df_c) * dflash_kv_per_slot_bytes;
    }
    const uint64_t expected_q4_df = (oq4.spec_window_m > 1 || oq4.drafter_loaded) ? oq4.drafter_vram_bytes : 0ull;
    try {
      const auto spq4 = build_split_plan(model, hw, oq4);
      if (spq4.ffn_vram_ratio >= sp1.ffn_vram_ratio - 1e-3 &&
          spq4.drafter_vram_bytes >= expected_q4_df) {
        tp_plan.prefer_q4_kv_hint = true;
      }
    } catch (...) {
    }
  }

  // 2) Resolve `dflash_slots` (`1 .. min(max_slots, 16)`) strictly from spare VRAM AFTER target KV + weights + 256 MiB reserve!
  if (!has_dflash || requested_dflash_slots < 0) {
    tp_plan.dflash_slots = 0;
  } else if (requested_dflash_slots > 0) {
    tp_plan.dflash_slots = std::clamp(requested_dflash_slots, 1, std::min(tp_plan.max_slots, 16));
  } else {
    const int max_df_cap = std::min(tp_plan.max_slots, tp_plan.batch_spec_m_cap / 2);  // Up to 16 when M_cap=32!
    tp_plan.dflash_slots = 1;
    constexpr uint64_t kHeadroomGuardBytes = 256ull * 1024 * 1024;
    if (max_df_cap >= 2 && dflash_kv_per_slot_bytes > 0) {
      for (int cand = max_df_cap; cand >= 2; --cand) {
        PlanOptions od = base_opts;
        od.max_slots = tp_plan.max_slots;
        od.drafter_loaded = true;
        od.drafter_vram_bytes = dflash_base_vram_bytes +
                                static_cast<uint64_t>(cand) * dflash_kv_per_slot_bytes +
                                kHeadroomGuardBytes;
        try {
          const auto spd = build_split_plan(model, hw, od);
          if (spd.ffn_vram_ratio >= sp1.ffn_vram_ratio - 1e-3 && spd.drafter_vram_bytes >= od.drafter_vram_bytes) {
            tp_plan.dflash_slots = cand;
            break;
          }
        } catch (...) {
        }
      }
    }
  }

  tp_plan.use_batched_spec = (tp_plan.max_slots >= 2) && (tp_plan.batch_spec_m_cap >= 4);
  const std::string link_str =
      (tp_plan.tp_world == 1)
          ? std::string("1x-GPU")
          : std::format("{}x-{}", tp_plan.tp_world,
                        tp_plan.tp_nvlink ? "NVLink-P2P" : (tp_plan.tp_p2p ? "PCIe-P2P" : "Host-LL8"));
  tp_plan.summary = std::format(
      "{} (sm_{}{}, {:.1f} GiB/GPU usable) -> max_slots={}, dflash_slots={}, M_cap={}, batch_spec={}",
      link_str, hw.cc_major, hw.cc_minor, sp1.usable_vram_budget / 1073741824.0,
      tp_plan.max_slots, tp_plan.dflash_slots, tp_plan.batch_spec_m_cap,
      (tp_plan.dflash_slots >= 2) ? "DFlash2+Suffix" : "Suffix");
  return tp_plan;
}

int choose_batch_spec_window(int active_batch_size,
                             const ServingTopologyPlan& topo,
                             int drafter_block_size,
                             bool slot_has_dflash,
                             bool slot_has_suffix_hit) {
  if (!topo.use_batched_spec || active_batch_size < 2) return 1;
  const int m_cap = std::max(2, topo.batch_spec_m_cap);
  const int k_budget = m_cap / active_batch_size;
  if (k_budget < 2) return 1;  // e.g. B = 17..32 at M_cap = 32 -> pure single-pass m32 AR!
  if (slot_has_dflash && active_batch_size <= topo.dflash_slots) {
    const int blk_cap = std::max(2, drafter_block_size);
    return std::clamp(k_budget, 2, blk_cap);
  }
  if (slot_has_suffix_hit) {
    return std::clamp(k_budget, 2, 4);
  }
  return 1;
}

HardwareEnvelope remaining_vram_envelope_for_companion(const HardwareEnvelope& base_hw,
                                                       const SplitPlan& target_plan) {
  HardwareEnvelope rem = base_hw;
  // `target_plan.total_vram_used_bytes` already includes `target_plan.drafter_vram_bytes` (reserved specifically for
  // this companion) and `target_plan.mmproj_vram_bytes`. Deduct everything else on Rank 0 from the usable budget.
  const uint64_t target_non_drafter =
      (target_plan.total_vram_used_bytes > target_plan.drafter_vram_bytes)
          ? (target_plan.total_vram_used_bytes - target_plan.drafter_vram_bytes)
          : 0ull;
  const uint64_t budget_base =
      (target_plan.usable_vram_budget > 0)
          ? target_plan.usable_vram_budget
          : std::min(base_hw.vram_total_bytes, base_hw.vram_free_bytes);
  const uint64_t rem_usable = (budget_base > target_non_drafter) ? (budget_base - target_non_drafter) : 0ull;
  rem.vram_total_bytes = rem_usable;
  rem.vram_free_bytes = rem_usable;
  return rem;
}


// ============================================================================
// TP=2 SWA/Paged KV Layout & Asymmetric Heterogeneous Split Planner
// ============================================================================
namespace {

int tp2_plan_quant_block_cols(uint32_t t) {
  const auto ti = vx::ggml_type_info(t);
  return ti ? std::max(1, static_cast<int>(ti->block_elems)) : 1;
}

}  // namespace

Tp2KvLayout compute_tp2_kv_layout(const model::DenseModelSpec& m,
                                  int max_context,
                                  int parallel_slots,
                                  bool force_paged_kv,
                                  int max_batch,
                                  int spec_scratch_pad) {
  Tp2KvLayout ly{};
  const int ctx = std::max(128, max_context);
  const int slots = std::max(1, parallel_slots);
  ly.use_paged_kv = force_paged_kv || (slots > 1);
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[static_cast<size_t>(l)];
    if (ls.is_sliding && ls.sliding_window > 0 && ls.sliding_window < ctx) {
      ly.max_swa_win = std::max(ly.max_swa_win, ls.sliding_window);
    }
  }
  ly.uniform_swa_ring_cap = (ly.max_swa_win > 0) ? (ly.max_swa_win + max_batch) : 0;
  ly.swa_snap_cap = (ly.max_swa_win > 0) ? (ly.max_swa_win + 512) : 0;
  ly.num_swa_snaps = (ly.use_paged_kv && slots > 1 && ly.max_swa_win > 0) ? 4 : 0;
  ly.swa_snap_base = slots * ly.uniform_swa_ring_cap;
  ly.swa_scratch_base = ly.swa_snap_base + ly.num_swa_snaps * ly.swa_snap_cap;
  ly.total_kv_pages = ((ctx + 63) / 64) + slots;
  ly.max_pages_per_slot = ((ctx + 63) / 64) + 2;
  ly.glob_scratch_base = ly.total_kv_pages * 64;
  ly.swa_kv_cap_tokens = ly.use_paged_kv
                             ? (ly.swa_scratch_base + spec_scratch_pad)
                             : ((ly.max_swa_win > 0) ? (ly.uniform_swa_ring_cap + spec_scratch_pad) : 0);
  ly.glob_kv_cap_tokens = ly.use_paged_kv ? (ly.glob_scratch_base + spec_scratch_pad) : (ctx + spec_scratch_pad);
  return ly;
}

Tp2SplitDecision resolve_tp2_asymmetric_split(const model::DenseModelSpec& m,
                                              int max_context,
                                              vx::KvMode kv_mode,
                                              int parallel_slots,
                                              uint64_t gpu0_free_bytes,
                                              double gpu0_bw_gbs,
                                              uint64_t gpu1_free_bytes,
                                              double gpu1_bw_gbs,
                                              const std::vector<float>& user_split,
                                              uint64_t gpu0_extra_reserve,
                                              uint64_t gpu1_extra_reserve,
                                              bool force_paged_kv) {
  const int ctx = std::max(128, max_context);
  const int slots = std::max(1, parallel_slots);
  const Tp2KvLayout kv_ly = compute_tp2_kv_layout(m, ctx, slots, force_paged_kv, 512, 40);

  // Exact per-GPU VRAM estimator mirroring `tp2_engine.cu`'s integer GQA, aligned FFN, 8-aligned vocab,
  // and unified `compute_tp2_kv_layout` SWA ring + multi-slot SWA snapshots + paged global KV + scratch!
  auto estimate_pair = [&](double r0) -> std::pair<uint64_t, uint64_t> {
    uint64_t b0 = m.bytes_norms;
    uint64_t b1 = m.bytes_norms;

    // 8-aligned LM head split:
    if (m.n_vocab > 1) {
      const int raw_v0 = static_cast<int>(std::lround(m.n_vocab * r0));
      const int aligned_v0 = ((raw_v0 + 4) / 8) * 8;
      const int v0 = (m.n_vocab >= 16) ? std::clamp(aligned_v0, 8, m.n_vocab - 8)
                                       : std::clamp(raw_v0, 1, m.n_vocab - 1);
      const double vf0 = static_cast<double>(v0) / static_cast<double>(m.n_vocab);
      b0 += static_cast<uint64_t>(std::llround(static_cast<double>(m.bytes_head) * vf0));
      b1 += static_cast<uint64_t>(std::llround(static_cast<double>(m.bytes_head) * (1.0 - vf0)));
    } else {
      b0 += m.bytes_head;
      b1 += m.bytes_head;
    }

    // Per-layer sharded attention + FFN + KV cache:
    const bool kv_is_nvfp4 = (kv_mode == vx::KvMode::Q4);
    const bool kv_is_int8 = (kv_mode == vx::KvMode::Int8);
    for (int l = 0; l < m.n_layer; ++l) {
      const auto& ls = m.layers[static_cast<size_t>(l)];
      double attn_f0 = r0;
      int kv0 = 1, kv1 = 1;
      if (ls.n_head_kv >= 2) {
        kv0 = std::clamp(static_cast<int>(std::lround(ls.n_head_kv * r0)), 1, ls.n_head_kv - 1);
        kv1 = ls.n_head_kv - kv0;
        attn_f0 = static_cast<double>(kv0) / static_cast<double>(ls.n_head_kv);
      } else if (ls.n_head >= 2) {
        const int h0 = std::clamp(static_cast<int>(std::lround(ls.n_head * r0)), 1, ls.n_head - 1);
        attn_f0 = static_cast<double>(h0) / static_cast<double>(ls.n_head);
      }
      const uint64_t la = (static_cast<size_t>(l) < m.layer_attn_bytes.size()) ? m.layer_attn_bytes[static_cast<size_t>(l)] : 0ull;
      b0 += static_cast<uint64_t>(std::llround(static_cast<double>(la) * attn_f0));
      b1 += static_cast<uint64_t>(std::llround(static_cast<double>(la) * (1.0 - attn_f0)));

      const int ag = tp2_plan_quant_block_cols(ls.eff_ffn_gate_type());
      const int au = tp2_plan_quant_block_cols(ls.eff_ffn_up_type());
      const int ad = tp2_plan_quant_block_cols(ls.eff_ffn_down_type());
      const int ffn_align = std::lcm(std::lcm(ag, au), ad);
      int n_ff0 = static_cast<int>(std::lround((ls.n_ff * r0) / ffn_align)) * ffn_align;
      if (ls.n_ff >= 2 * ffn_align) {
        n_ff0 = std::clamp(n_ff0, ffn_align, ls.n_ff - ffn_align);
      } else if (ls.n_ff >= 2) {
        n_ff0 = std::clamp(static_cast<int>(std::lround(ls.n_ff * r0)), 1, ls.n_ff - 1);
      } else {
        n_ff0 = ls.n_ff;
      }
      const double ff_f0 = (ls.n_ff > 0) ? (static_cast<double>(n_ff0) / static_cast<double>(ls.n_ff)) : 0.5;
      const uint64_t lf = (static_cast<size_t>(l) < m.layer_ffn_bytes.size()) ? m.layer_ffn_bytes[static_cast<size_t>(l)] : 0ull;
      b0 += static_cast<uint64_t>(std::llround(static_cast<double>(lf) * ff_f0));
      b1 += static_cast<uint64_t>(std::llround(static_cast<double>(lf) * (1.0 - ff_f0)));

      // KV cache (exact match with `tp2_engine.cu` via `kv_ly`):
      {
        const bool is_swa = ls.is_sliding && ls.sliding_window > 0 && ls.sliding_window < ctx;
        const uint64_t kv_toks =
            is_swa
                ? static_cast<uint64_t>(kv_ly.use_paged_kv ? kv_ly.swa_kv_cap_tokens
                                                           : (ls.sliding_window + 512 + 40))
                : static_cast<uint64_t>(kv_ly.glob_kv_cap_tokens);
        auto kv_bytes_for_heads = [&](int n_kv_h) -> uint64_t {
          const uint64_t dim = static_cast<uint64_t>(n_kv_h) * static_cast<uint64_t>(ls.head_dim);
          uint64_t per_tok = 0;
          if (kv_is_nvfp4 && (ls.head_dim % 32) == 0) {
            per_tok = dim / 2 + dim / 16;  // 0.5625 B/elem per tensor (K or V)
          } else if (kv_is_int8) {
            per_tok = dim + static_cast<uint64_t>(n_kv_h) * 4ull;
          } else {
            per_tok = dim * 2ull;
          }
          return kv_toks * per_tok * 2ull;  // K + V
        };
        b0 += kv_bytes_for_heads(kv0);
        b1 += kv_bytes_for_heads(kv1);
      }
    }

    // Per-rank activation workspace + TP2 communication staging + per-GPU reserves (drafter/vision on GPU0):
    const uint64_t ws_and_tp = 384ull << 20;
    b0 += ws_and_tp + gpu0_extra_reserve;
    b1 += ws_and_tp + gpu1_extra_reserve;
    return {b0, b1};
  };

  const uint64_t margin = 512ull << 20;
  const uint64_t usable0 = (gpu0_free_bytes > margin) ? (gpu0_free_bytes - margin) : gpu0_free_bytes;
  const uint64_t usable1 = (gpu1_free_bytes > margin) ? (gpu1_free_bytes - margin) : gpu1_free_bytes;

  Tp2SplitDecision dec{};
  if (!user_split.empty()) {
    if (user_split.size() != 2) {
      vx::fail("TP2: --tensor-split expects exactly 2 weights for 2 GPUs (got {})", user_split.size());
    }
    const double w0 = static_cast<double>(user_split[0]);
    const double w1 = static_cast<double>(user_split[1]);
    if (w0 <= 0.0 || w1 <= 0.0 || !std::isfinite(w0) || !std::isfinite(w1)) {
      vx::fail("TP2: --tensor-split weights must be positive finite numbers");
    }
    const double r0 = std::clamp(w0 / (w0 + w1), 0.10, 0.90);
    const auto [e0, e1] = estimate_pair(r0);
    dec.ratio0 = static_cast<float>(r0);
    dec.est_gpu0_bytes = e0;
    dec.est_gpu1_bytes = e1;
    dec.fits_both_gpus = (gpu0_free_bytes == 0 || e0 <= usable0) && (gpu1_free_bytes == 0 || e1 <= usable1);
    return dec;
  }

  const double r_vram = (gpu0_free_bytes + gpu1_free_bytes > 0)
                            ? (static_cast<double>(gpu0_free_bytes) /
                               static_cast<double>(gpu0_free_bytes + gpu1_free_bytes))
                            : 0.5;
  const double r_bw = (gpu0_bw_gbs > 0.0 && gpu1_bw_gbs > 0.0)
                          ? (gpu0_bw_gbs / (gpu0_bw_gbs + gpu1_bw_gbs))
                          : r_vram;
  const double target_r = (std::abs(r_bw - 0.5) <= 0.05 && std::abs(r_vram - 0.5) <= 0.05) ? 0.5 : std::clamp(r_bw, 0.15, 0.85);

  if (gpu0_free_bytes == 0 || gpu1_free_bytes == 0) {
    const auto [e0, e1] = estimate_pair(target_r);
    dec.ratio0 = static_cast<float>(target_r);
    dec.est_gpu0_bytes = e0;
    dec.est_gpu1_bytes = e1;
    dec.fits_both_gpus = true;
    return dec;
  }

  // Search fine grid in `[0.15, 0.85]` for the ratio closest to `target_r` (BW-optimal) that fits BOTH GPUs
  // (including weights + KV cache + workspace + extra reserves!). If none fits both, minimize peak utilization ratio.
  bool found_feasible = false;
  double best_feas_r = target_r;
  double best_feas_dist = 1e9;
  uint64_t best_feas_e0 = 0, best_feas_e1 = 0;

  double best_fallback_r = std::clamp(r_vram, 0.15, 0.85);
  double best_fallback_peak = 1e9;
  uint64_t best_fb_e0 = 0, best_fb_e1 = 0;

  for (int pct = 15; pct <= 85; ++pct) {
    const double cand = static_cast<double>(pct) / 100.0;
    const auto [e0, e1] = estimate_pair(cand);
    const bool ok = (e0 <= usable0) && (e1 <= usable1);
    if (ok) {
      const double dist = std::abs(cand - target_r);
      if (!found_feasible || dist < best_feas_dist) {
        found_feasible = true;
        best_feas_dist = dist;
        best_feas_r = cand;
        best_feas_e0 = e0;
        best_feas_e1 = e1;
      }
    }
    const double u0 = usable0 > 0 ? (static_cast<double>(e0) / static_cast<double>(usable0)) : 1e6;
    const double u1 = usable1 > 0 ? (static_cast<double>(e1) / static_cast<double>(usable1)) : 1e6;
    const double pk = std::max(u0, u1);
    if (pk < best_fallback_peak) {
      best_fallback_peak = pk;
      best_fallback_r = cand;
      best_fb_e0 = e0;
      best_fb_e1 = e1;
    }
  }

  if (found_feasible) {
    dec.ratio0 = static_cast<float>(best_feas_r);
    dec.est_gpu0_bytes = best_feas_e0;
    dec.est_gpu1_bytes = best_feas_e1;
    dec.fits_both_gpus = true;
  } else {
    dec.ratio0 = static_cast<float>(best_fallback_r);
    dec.est_gpu0_bytes = best_fb_e0;
    dec.est_gpu1_bytes = best_fb_e1;
    dec.fits_both_gpus = false;
  }
  return dec;
}


}  // namespace axd::plan
