#pragma once
// Host/SSD tier <-> offload stage bridge (engine translation unit only): constructs the expert tier beneath the VRAM
// market and builds the SSD gate's device view. The offload track invokes these helpers while tier policy stays in src/tier.
// Track options (the S3 track's channel, --track-opt s3:...):
//   tier=auto|1|0     auto (default): on when the RAM budget (ram_gb / --expert-ram-gb) cannot hold every expert outside
//                     VRAM - the machines S3 alone refused. 1 = on whatever the budget, 0 = off (S3 alone).
//   tier_qd=N         SSD reads in flight (default 32, at least 16)
//   tier_cpu=N        logical CPU of the tier's service thread (default: not pinned)
//   tier_tr=N         transient slots per size class (default 80 = one 8-row decode window's misses)
//   tier_gbs=X        the SSD rate before the meter has a second of busy time (default by device kind)
//   tier_shadow=FILE  device emulation: reads (same offsets, sizes, depth) go to FILE on another device - the NVMe class
//                     without the model on the NVMe; the bytes come from the model's page-cached mapping
//   tier_idle=0       no idle re-layout (A/B); tier_idle_ms=X: the idle time that starts one (default 50 ms)
//   tier_idle_chunk_ms=X  SSD time per re-layout chunk (default 10 ms; the next chunk when it landed and no window came)
//   tier_bg=N         background reads on the device while a window runs (default 4; cold fill, re-layout, bids)
//   tier_stats=FILE   at exit (sleep) write what the tier learned as a popularity file: the next start's --popularity
//   tier_pc=0         no page-cache reuse at load (every load read O_DIRECT: what a machine without the file cached sees)
//   tier_pc_drop=1    fadvise(DONTNEED) on what was read from the page cache (drops it for every process)
//   tier_policy=static  ablation: keep the load-time RAM set fixed and serve demand reads through transient slots only
//   tier_cold=1       cold start: skip load-time expert reads; early windows fetch experts on demand while background
//                     reads warm RAM in prior popularity order and the VRAM market warms by usage
//   ssd_pf=N          SSD prefetch: prefetch up to N predicted SSD-only experts of the next layer into free RAM slots
//                     ahead of that layer's gate (using the FFN-time predictor; default 0 = off) | ssd_pf_keep=N (slots
//                     per class freed at each window boundary for prefetch reads above the demand reserve; default 8) |
//                     ssd_pf_inflight=N (max prefetch reads in flight while a window runs, default 8)
//   tier_log=FILE     diagnostic (off): binary per-window SSD-tier event trace (reads, evictions, RAM-resident bitmaps;
//                     records 9 and 10, layout in TierConfig::log)
//   tier_guard=N      lossless (default 64; 0 = off): protect RAM residents admitted within the last N windows from
//                     boundary eviction unless no unguarded candidate remains
//   gds=0|1|auto      runtime dlopen("libcufile.so") GPUDirect Storage (default follows VX_GDS=0; 1/auto enables GDS)
//   stripe=P1;P2      multi-NVMe replica directories/files (also VX_TIER_STRIPE_PATHS; ':' allowed on Linux, ';'/'|' everywhere)
//   tier_coalesce_gap=N  max byte gap (default 65536) to coalesce same-file expert slabs into one page-aligned read
#include <cuda_runtime.h>

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>
#include <string>

#include "prefill/host_plan.h"
#include "tier/expert_tier.h"
#include "tier/page_cache.h"
#include "tier/ssd_gate.cuh"

namespace vx::tier {

inline DeviceOps cuda_device_ops(int device = -1) {
  struct ScopedDev {
    int prev = -1;
    bool switched = false;
    explicit ScopedDev(int target) {
      if (target < 0) return;
      if (cudaGetDevice(&prev) == cudaSuccess) {
        if (prev != target && cudaSetDevice(target) == cudaSuccess) switched = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    ~ScopedDev() {
      if (switched) (void)cudaSetDevice(prev);
    }
  };
  DeviceOps o;
  o.reg.reg = [device](void* p, uint64_t bytes) -> uint64_t {
    ScopedDev sd(device);
    if (cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
      (void)cudaGetLastError();
      (void)cudaHostUnregister(p);
      return 0;
    }
    return reinterpret_cast<uint64_t>(d);
  };
  o.reg.unreg = [device](void* p) {
    ScopedDev sd(device);
    (void)cudaHostUnregister(p);
  };
  o.dalloc = [device](size_t n) -> uint64_t {
    ScopedDev sd(device);
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) fail("tier: cudaMalloc of {} bytes failed", n);
    if (cudaMemset(p, 0, n) != cudaSuccess) {
      (void)cudaFree(p);
      fail("tier: cudaMemset of {} bytes failed", n);
    }
    return reinterpret_cast<uint64_t>(p);
  };
  o.dfree = [device](uint64_t p) {
    ScopedDev sd(device);
    (void)cudaFree(reinterpret_cast<void*>(p));
  };
  o.h2d = [device](uint64_t dst, const void* src, size_t n) {
    ScopedDev sd(device);
    if (cudaMemcpy(reinterpret_cast<void*>(dst), src, n, cudaMemcpyHostToDevice) != cudaSuccess) fail("tier: table upload failed");
  };
  o.d2h = [device](void* dst, uint64_t src, size_t n) {
    ScopedDev sd(device);
    if (cudaMemcpy(dst, reinterpret_cast<const void*>(src), n, cudaMemcpyDeviceToHost) != cudaSuccess) fail("tier: table download failed");
  };
  return o;
}

inline conservative_gate::Policies policies_for_s3(const gpu::Engine::Impl& e, const offload::StageConfig& sc) {
  conservative_gate::Policies policies;
  policies.q2_rank = sc.q2_rank;
  policies.q2_mask_present = !sc.q2_mask.empty();
  policies.tail_rank = sc.tail_rank;
  policies.tail_mode = sc.tail_mode;
  policies.tail_where = sc.tail_where;
  policies.p1_rank = sc.p1_rank;
  policies.exact = e.cfg.sel.mode == kern::Mode::Exact;
  policies.other_lossy = !sc.layer_topk.empty() || sc.p2_thr > 0 || sc.q2_live >= 0;
  return policies;
}

// Whether make_for_s3 builds a tier for these options: tier=1, or tier=auto (the default) when the host RAM + static VRAM
// expert budget cannot hold every expert in the model. Queried before stage lossy defaults are finalized for gate admission.
// Estimate the static VRAM expert capacity available on >= 24 GB cards before MoeStage::alloc_device().
// 16 GB cards return 0 so their S5 auto activation threshold is unchanged.
inline uint64_t gb_to_bytes_checked(double gb, const char* what) {
  if (!std::isfinite(gb) || gb < 0.0 || gb > 1e6)
    fail("S5 tier: invalid {}={} GB (must be finite in [0, 1e6])", what, gb);
  return static_cast<uint64_t>(gb * 1e9);
}

inline uint64_t static_vram_cap_for_s3(const gpu::Engine::Impl& e, const offload::StageConfig& sc) {
  size_t free_b = 0, total_b = 0;
  if (cudaSetDevice(e.cfg.device) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
  const uint64_t sim_vram_b = e.cfg.card.vram > 0 ? e.cfg.card.vram : gpu::sim_vram_bytes_for_device(e.cfg.device, total_b);
#if defined(_WIN32)
  uint64_t wddm_clamped_off = 0;
  if (!e.cfg.sim_vram_applied && (sim_vram_b == 0 || sim_vram_b == total_b) && total_b > 0) {
    int tcc = 0;
    (void)cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, e.cfg.device);
    if (!tcc) {
      const size_t raw_free_b = free_b;
      const uint64_t used_b = e.dev_bytes + e.cfg.loss_mtp_bytes + e.cfg.loss_workspace_bytes;
      const size_t wddm_proc_cap = ::vx::gpu::wddm_proc_cap_bytes(total_b, false);
      const size_t cap_free = wddm_proc_cap > used_b ? static_cast<size_t>(wddm_proc_cap - used_b) : 0;
      free_b = std::min(free_b, cap_free);
      if (raw_free_b > free_b) wddm_clamped_off = static_cast<uint64_t>(raw_free_b - free_b);
    }
  }
#endif
  if (sim_vram_b > 0 && sim_vram_b < total_b) {
    const uint64_t used_b = e.dev_bytes + e.cfg.loss_mtp_bytes + e.cfg.loss_workspace_bytes;
    total_b = sim_vram_b;
    free_b = std::min(free_b, sim_vram_b > used_b ? static_cast<size_t>(sim_vram_b - used_b) : 0);
  }
  constexpr uint64_t kStageDevBytes = 450'000'000ULL;
  const uint64_t free_after_dev = free_b > kStageDevBytes ? static_cast<uint64_t>(free_b) - kStageDevBytes : 0;
#if defined(_WIN32)
  const uint64_t post_margin = wddm_clamped_off >= 600'000'000ULL ? 300'000'000ULL : (600'000'000ULL - std::min<uint64_t>(300'000'000ULL, wddm_clamped_off));
#else
  constexpr uint64_t post_margin = 600'000'000ULL;
#endif
  uint64_t budget = (!std::isfinite(sc.vram_budget_gb) || sc.vram_budget_gb >= 0.0)
                        ? gb_to_bytes_checked(sc.vram_budget_gb, "vram_gb")
                        : (free_after_dev > post_margin + 100'000'000ULL ? free_after_dev - post_margin : 0);
  if (budget + 300'000'000ULL > free_after_dev)
    budget = free_after_dev > 300'000'000ULL ? free_after_dev - 300'000'000ULL : 0;
  const uint64_t reserve = (!std::isfinite(sc.vram_reserve_gb) || sc.vram_reserve_gb > 0.0)
                               ? gb_to_bytes_checked(sc.vram_reserve_gb, "reserve_gb")
                               : 0;
  const double extra_mb = sc.grow_margin_mb >= 0 ? std::max(sc.vram_reserve_extra_mb, offload::kGrowPlaceExtraMb) : sc.vram_reserve_extra_mb;
  const uint64_t extra = reserve ? static_cast<uint64_t>(std::max(0.0, extra_mb) * 1e6) : 0;
  if (reserve && budget + reserve + extra + 300'000'000ULL > free_after_dev)
    budget = free_after_dev > reserve + extra + 300'000'000ULL ? free_after_dev - reserve - extra - 300'000'000ULL : 0;
  constexpr uint64_t kMinDynamicVram = 100'000'000ULL;
  return budget > kMinDynamicVram ? budget - kMinDynamicVram : 0;
}

inline bool wanted_for_s3(const gpu::Engine::Impl& e, const std::map<std::string, std::string>& o, const offload::StageConfig& sc) {
  const auto it = o.find("tier");
  const std::string mode = it == o.end() ? std::string("auto") : it->second;
  if (mode == "0") return false;
  uint64_t total = 0;
  for (const auto& w : e.L) total += static_cast<uint64_t>(w.blob) * static_cast<uint64_t>(e.D.n_expert);
  const double cap_gb = sc.ram_budget_gb;
  if (mode == "auto") {
    if (std::isfinite(cap_gb) && cap_gb < 0.0) return false;
    const uint64_t ram_cap = gb_to_bytes_checked(cap_gb, "ram_gb");
    const uint64_t static_vram_cap = ram_cap < total ? static_vram_cap_for_s3(e, sc) : 0;
    if (ram_cap + static_vram_cap >= total) return false;
  }
  return true;
}

// The tier for S3's stage, or nullptr when it is off. `sc` is S3's stage configuration (RAM budget, CPU lane cores).
inline std::unique_ptr<ExpertTier> make_for_s3(gpu::Engine::Impl& e, const std::map<std::string, std::string>& o,
                                               const offload::StageConfig& sc, std::string& note, bool defer_pool = false) {
  auto get = [&](const char* k, const std::string& d) {
    const auto it = o.find(k);
    return it == o.end() ? d : it->second;
  };
  if (!wanted_for_s3(e, o, sc)) return nullptr;
  const int NL = static_cast<int>(e.L.size()), E = e.D.n_expert;
  uint64_t total = 0;
  for (const auto& w : e.L) total += static_cast<uint64_t>(w.blob) * static_cast<uint64_t>(E);
  const double cap_gb = sc.ram_budget_gb;
  if (!std::isfinite(cap_gb) || cap_gb < 0.0) fail("tier=1 needs a finite non-negative RAM budget (ram_gb / --expert-ram-gb)");
  // Source-owner objects are created by stage.place below. Check policies now;
  // admit_for_s3 checks actual bindings before starting service/capturing graphs.
  if (const char* error = conservative_gate::policy_error(policies_for_s3(e, sc)))
    fail("S5 conservative gate v1: {}", error);
  if (e.cfg.max_requests > kMaxConv)
    fail("S5 conservative gate v1: request count {} exceeds per-conversation accounting capacity {}", e.cfg.max_requests, kMaxConv);
  note += sc.gate_elide
      ? "S5 gate with EffectiveCells (s3:gate_elide=1): experts whose every cell S3's fixed P3 / Q2 / static tail policy skips are not read. "
      : "S5 conservative gate v1: tail/Q2/P3 read elision off; raw missing addresses fetched; extra-read bytes unavailable until EffectiveCells integration. ";
  if (sc.q2_live >= 0)
    note += std::format("S5 gate Q2 live set (s3:q2_live, candidate): SSD-only experts whose computed cells all have rank >= {} "
                        "are not read; S3 skips those cells. ", sc.q2_live);
  // The S4 tier caller gathers source bytes into its own bounded host buffers. Its same-engine binding and
  // local source layout are checked before setup_stream; Mixed/decode riders are rejected before run_begin work.
  // Reserve those buffers inside the existing expert RAM cap only when this engine can actually use them.
  const uint64_t cap_bytes = gb_to_bytes_checked(cap_gb, "ram_gb");
  uint64_t prefill_host_bytes = 0;
  if (e.cfg.prefill_allowed)
    for (const gpu::Track* t : e.active)
      if (std::string(t->name) == "s4") {
        prefill_host_bytes = gpu::pf_host::kTierPrefillHostBytes;
        break;
      }
  if (prefill_host_bytes && cap_bytes <= prefill_host_bytes)
    fail("S5 tier: expert RAM cap {} bytes leaves no tier RAM after S4 host bounce {} bytes", cap_bytes, prefill_host_bytes);
  // where the experts are in the files: offsets from the shard mappings the binding points into
  const auto& shards = e.mf.shards();
  auto locate = [&](const uint8_t* p, int* shard) -> uint64_t {
    for (size_t s = 0; s < shards.size(); ++s) {
      const uint8_t* b = shards[s].map.data();
      if (p >= b && p < b + shards[s].map.size()) {
        *shard = static_cast<int>(s);
        return static_cast<uint64_t>(p - b);
      }
    }
    fail("tier: an expert tensor is outside every shard mapping");
  };
  std::vector<ExpertSource> src(static_cast<size_t>(NL));
  for (int l = 0; l < NL; ++l) {
    const auto& w = e.L[static_cast<size_t>(l)];
    ExpertSource& x = src[static_cast<size_t>(l)];
    int sg = -1, su = -1, sd = -1;
    x.off_gate = locate(w.gate_host, &sg);
    x.off_up = locate(w.up_host, &su);
    x.off_down = locate(w.down_host, &sd);
    x.file = sg;
    x.file_up = su;
    x.file_down = sd;
    x.slab_gu = static_cast<uint64_t>(w.slab_gu);
    x.slab_down = static_cast<uint64_t>(w.slab_down);
    x.t_gu = static_cast<uint32_t>(w.t_gu);
    x.lane_from_canon = w.lane_from_canon;
    x.rows = e.D.ff > 0 ? e.D.ff : 640;
    if (x.blob() != static_cast<uint64_t>(w.blob)) fail("tier: layer {} blob {} != 2 x {} + {}", l, w.blob, w.slab_gu, w.slab_down);
  }
  std::vector<std::filesystem::path> files;
  for (const auto& s : shards) files.push_back(s.path);
  auto parse_i = [](const char* k, const std::string& sv) -> int {
    size_t pos = 0;
    int v = 0;
    try {
      v = std::stoi(sv, &pos);
    } catch (const std::exception&) {
      fail("VX_S3 {}={}: invalid integer", k, sv);
    }
    if (pos != sv.size()) fail("VX_S3 {}={}: invalid integer", k, sv);
    return v;
  };
  auto parse_u64 = [](const char* k, const std::string& sv) -> uint64_t {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    if (b >= sv.size() || sv[b] == '-') fail("VX_S3 {}={}: non-negative integer required", k, sv);
    size_t pos = 0;
    unsigned long long v = 0;
    try {
      v = std::stoull(sv.substr(b), &pos);
    } catch (const std::exception&) {
      fail("VX_S3 {}={}: non-negative integer required", k, sv);
    }
    if (pos != sv.size() - b) fail("VX_S3 {}={}: non-negative integer required", k, sv);
    return static_cast<uint64_t>(v);
  };
  auto parse_d = [](const char* k, const std::string& sv) -> double {
    size_t pos = 0;
    double v = 0.0;
    try {
      v = std::stod(sv, &pos);
    } catch (const std::exception&) {
      fail("VX_S3 {}={}: invalid floating-point value", k, sv);
    }
    if (pos != sv.size() || !std::isfinite(v)) fail("VX_S3 {}={}: finite floating-point value required", k, sv);
    return v;
  };
  TierConfig tc;
  tc.ram_bytes = cap_bytes - prefill_host_bytes;
  const double l2_gb = parse_d("tier_l2_gb", get("tier_l2_gb", "0"));
  if (!std::isfinite(l2_gb) || l2_gb < 0.0 || l2_gb > 1e6)
    fail("S5 tier: invalid tier_l2_gb={} GB (must be finite in [0, 1e6])", l2_gb);
  tc.l2_bytes = static_cast<uint64_t>(l2_gb * 1e9);
#if defined(_WIN32)
  auto parse_env_double = [](const char* s, double& out) -> bool {
    if (!s || !*s) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
  };
  const char* s_win_auto_l2 = std::getenv("VX_WIN_AUTO_L2");
  const bool win_auto_l2 = !(s_win_auto_l2 && *s_win_auto_l2 && std::atoi(s_win_auto_l2) == 0);
  if (!o.count("tier_l2_gb") && win_auto_l2) {
    const auto mi_s5 = platform::memory_info();
    const uint64_t sys_total = mi_s5.total;
    const uint64_t avail_commit = platform::ram_probe().avail;
    const uint64_t avail_phys = mi_s5.available > 0 ? mi_s5.available : avail_commit;
    const char* s_win_buf = std::getenv("VX_WIN_BUFFERED_IO");
    const bool win_buf = !(s_win_buf && *s_win_buf && std::atoi(s_win_buf) == 0);
    const char* s_win_dc = std::getenv("VX_WIN_DIRECT_COLD");
    const bool win_direct_cold = s_win_dc && *s_win_dc && std::atoi(s_win_dc) != 0;
    const char* s_win_os_sb = std::getenv("VX_WIN_OS_STANDBY");
    const bool force_os_standby = s_win_os_sb && *s_win_os_sb && std::atoi(s_win_os_sb) > 0;
    const bool cold_over_avail = win_direct_cold && !force_os_standby && avail_phys > 0 && total > avail_phys + 2'000'000'000ULL;
    const bool use_standby = win_buf && !cold_over_avail;
    const uint64_t commit_cap = (use_standby && sys_total > 0) ? static_cast<uint64_t>(0.56 * static_cast<double>(sys_total)) : 0;
    const uint64_t host_avail = use_standby ? avail_phys : (avail_phys > 0 ? std::min(avail_phys, avail_commit > 0 ? avail_commit : avail_phys) : avail_commit);
    const uint64_t host_margin = use_standby ? 2'200'000'000ULL : (prefill_host_bytes + 3'500'000'000ULL);
    const uint64_t safe_host_cap = std::max<uint64_t>(
        host_avail > host_margin ? host_avail - host_margin : (use_standby ? (host_avail * 3) / 4 : 0ULL), commit_cap);
    const uint64_t pin_avail = avail_commit > 0 ? std::min(avail_phys, avail_commit) : avail_phys;
    const uint64_t safe_phys_pin = pin_avail > 3'500'000'000ULL ? pin_avail - 3'500'000'000ULL : (pin_avail * 3) / 4;
    double pin_frac = 0.42;
    if (double v = 0.0; parse_env_double(std::getenv("VX_WIN_PIN_CAP_FRAC"), v) && v > 0.05) {
      pin_frac = std::clamp(v, 0.10, 0.48);
    }
    uint64_t wddm_pin_cap = sys_total > 0
                                ? std::min<uint64_t>(safe_phys_pin, static_cast<uint64_t>(pin_frac * static_cast<double>(sys_total)))
                                : safe_phys_pin;
    if (double v = 0.0; parse_env_double(std::getenv("VX_WIN_PIN_CAP_GB"), v) && v > 0.0 && v <= 1e6) {
      wddm_pin_cap = std::min<uint64_t>(safe_phys_pin, static_cast<uint64_t>(v * 1e9));
    }
    if (tc.ram_bytes > wddm_pin_cap) {
      if (use_standby) tc.l2_bytes += tc.ram_bytes - wddm_pin_cap;
      tc.ram_bytes = wddm_pin_cap;
    }
    double cl2_gb = -1.0;
    if (double v = 0.0; parse_env_double(std::getenv("VX_WIN_COLD_L2_GB"), v) && v >= 0.0 && v <= 1e6) {
      cl2_gb = v;
    }
    if (cl2_gb >= 0.0) {
      tc.l2_bytes = static_cast<uint64_t>(cl2_gb * 1e9);
    } else if (win_auto_l2 && tc.ram_bytes + tc.l2_bytes < total && safe_host_cap > tc.ram_bytes) {
      const uint64_t req_ram = cap_bytes;
      const uint64_t target_l2 = req_ram <= 9'000'000'000ULL ? 4'000'000'000ULL
                               : req_ram <= 17'000'000'000ULL ? 8'000'000'000ULL
                               : 11'500'000'000ULL;
      const uint64_t auto_l2 = std::min<uint64_t>(target_l2, safe_host_cap - tc.ram_bytes);
      if (auto_l2 > tc.l2_bytes)
        tc.l2_bytes = std::min(total - tc.ram_bytes, auto_l2);
      else if (tc.ram_bytes + tc.l2_bytes > safe_host_cap)
        tc.l2_bytes = safe_host_cap - tc.ram_bytes;
    } else if (!use_standby && tc.ram_bytes >= safe_host_cap) {
      tc.l2_bytes = 0;
    }
  }
#endif
  const char* s_tier_qd = std::getenv("VX_TIER_QD");
  tc.qd = std::clamp(parse_i("tier_qd", get("tier_qd", (s_tier_qd && *s_tier_qd) ? s_tier_qd : "32")), 16, 4096);
  const int default_tr = e.rows_cap > 8 ? std::max(80, ((e.rows_cap + 7) / 8) * 80) : 0;
  tc.transient_per_class = std::clamp(parse_i("tier_tr", get("tier_tr", std::to_string(default_tr))), 0, 4096);
  tc.service_cpu = parse_i("tier_cpu", get("tier_cpu", "-1"));
  tc.touch_cpus = sc.cpu.p_cpus;
  tc.global_layer_begin = sc.global_layer_begin;
  const bool req_cold = get("tier_cold", "0") == "1";
  tc.cold = req_cold && !sc.reproducible;
  if (req_cold && sc.reproducible)
    note += "S5: tier_cold=1 ignored in reproducible/exact mode (fixed placement required). ";
  tc.static_ram = get("tier_policy", "arc") == "static";
  tc.idle_relayout = get("tier_idle", "1") != "0";
  tc.stats_out = platform::utf8_path(get("tier_stats", ""));
  tc.page_cache = get("tier_pc", "1") != "0";
  tc.page_cache_drop = get("tier_pc_drop", "0") == "1";
  tc.idle_ms = parse_d("tier_idle_ms", get("tier_idle_ms", "50"));
  if (!std::isfinite(tc.idle_ms) || tc.idle_ms < 0.0 || tc.idle_ms > 1e9)
    fail("VX_S3 tier_idle_ms={}: finite value in [0, 1e9] ms required", tc.idle_ms);
  tc.idle_chunk_ms = parse_d("tier_idle_chunk_ms", get("tier_idle_chunk_ms", "10"));
  if (!std::isfinite(tc.idle_chunk_ms) || tc.idle_chunk_ms <= 0.0 || tc.idle_chunk_ms > 1e6)
    fail("VX_S3 tier_idle_chunk_ms={}: finite value in (0, 1e6] ms required", tc.idle_chunk_ms);
  tc.bg_window_inflight = std::clamp(parse_i("tier_bg", get("tier_bg", "4")), 0, 4096);
  tc.prefetch = parse_i("ssd_pf", get("ssd_pf", std::to_string(sc.ssd_pf))) > 0;
  tc.pf_keep = std::clamp(parse_i("ssd_pf_keep", get("ssd_pf_keep", "8")), 0, 4096);
  tc.pf_inflight = std::clamp(parse_i("ssd_pf_inflight", get("ssd_pf_inflight", "8")), 1, 4096);
  tc.log = platform::utf8_path(get("tier_log", ""));
  tc.guard = std::clamp(parse_i("tier_guard", get("tier_guard", "64")), 0, 1000000);
  tc.coalesce_gap = std::min<uint64_t>(parse_u64("tier_coalesce_gap", get("tier_coalesce_gap", "65536")), 32ull << 20);
  if (o.count("gds") || o.count("tier_gds")) {
    const std::string gm = o.count("gds") ? get("gds", "0") : get("tier_gds", "0");
    if (gm == "0" || gm == "off" || gm == "false") tc.gds = -1;
    else if (gm == "1" || gm == "on" || gm == "true" || gm == "auto") tc.gds = 1;
  }
  if (o.count("stripe") || o.count("tier_stripe")) {
    const std::string sp = o.count("stripe") ? get("stripe", "") : get("tier_stripe", "");
    size_t pos = 0;
    while (pos < sp.size()) {
      size_t end = pos;
      while (end < sp.size()) {
        const char ch = sp[end];
        if (ch == ';' || ch == '|') break;
#if !defined(_WIN32)
        if (ch == ':') break;
#endif
        ++end;
      }
      if (end > pos) tc.stripe_paths.emplace_back(sp.substr(pos, end - pos));
      pos = end + 1;
    }
  }
  if (o.count("tier_shadow")) {  // device emulation (NVMe class): the expert shard must be fully page-cached
    tc.shadow = get("tier_shadow", "");
    const auto& sh = shards.at(static_cast<size_t>(src[0].file));
    const auto res = residency(sh.path, 0, sh.map.size());
    note += std::format("S5 device emulation: reads on {} ({}), expert shard {:.1f} % page-cached. ", tc.shadow.string(),
                        platform::storage_kind_name(platform::storage_for(tc.shadow).kind),
                        100.0 * static_cast<double>(res.cached_bytes) / static_cast<double>(std::max<uint64_t>(1, sh.map.size())));
  }
  // Initial storage bandwidth estimate by device class (NVMe 1.35 GB/s, SATA SSD 0.55 GB/s sustained) used until
  // RateMeter accumulates at least 1 s of active I/O measurements.
  const char* env_allow_hdd = std::getenv("VX_ALLOW_HDD");
  const bool allow_hdd = env_allow_hdd && *env_allow_hdd && std::atoi(env_allow_hdd) != 0;
  const auto target_path = o.count("tier_shadow") ? std::filesystem::path(get("tier_shadow", ""))
                                                  : files.at(static_cast<size_t>(src[0].file));
  const auto st_info = platform::storage_for(target_path);
  const auto kind = st_info.kind;
  if (!allow_hdd) {
    if (o.count("tier_shadow")) {
      if (kind == platform::StorageKind::Hdd)
        fail("s5: refusing live SSD-tier expert swapping on rotational HDD ({}: {}); move the model to SSD/RAM or set VX_ALLOW_HDD=1",
             st_info.device.empty() ? "hdd" : st_info.device, target_path.string());
    } else {
      for (const auto& fp : files) {
        const auto si = platform::storage_for(fp);
        if (si.kind == platform::StorageKind::Hdd)
          fail("s5: refusing live SSD-tier expert swapping on rotational HDD ({}: {}); move the model to SSD/RAM or set VX_ALLOW_HDD=1",
               si.device.empty() ? "hdd" : si.device, fp.string());
      }
      for (const auto& fp : tc.stripe_paths) {
        const auto si = platform::storage_for(fp);
        if (si.kind == platform::StorageKind::Hdd)
          fail("s5: refusing live SSD-tier stripe replica on rotational HDD ({}: {}); move the replica to SSD or set VX_ALLOW_HDD=1",
               si.device.empty() ? "hdd" : si.device, fp.string());
      }
    }
  }
  const double dflt = kind == platform::StorageKind::NVMe ? 1.35 : kind == platform::StorageKind::SataSsd ? 0.55 : 0.5;
  tc.ssd_fallback_gbs = parse_d("tier_gbs", get("tier_gbs", std::to_string(dflt)));
  if (!std::isfinite(tc.ssd_fallback_gbs) || tc.ssd_fallback_gbs <= 0.0 || tc.ssd_fallback_gbs > 1e4)
    fail("VX_S3 tier_gbs={}: finite value in (0, 1e4] GB/s required", tc.ssd_fallback_gbs);
  if (prefill_host_bytes)
    note += std::format("S5 prefill host bounce {} bytes reserved inside expert RAM cap {} bytes; tier RAM {} bytes. ",
                        prefill_host_bytes, cap_bytes, tc.ram_bytes);
  auto t = std::make_unique<ExpertTier>(tc, NL, E, std::move(src), std::move(files), cuda_device_ops(e.cfg.device), defer_pool);
  note += std::format("S5 tier: experts {:.2f} GB, RAM budget {:.2f} GB{}, SSD {} ({:.2f} GB/s until measured){}{}{}. ",
                      static_cast<double>(total) / 1e9, static_cast<double>(tc.ram_bytes + tc.l2_bytes) / 1e9,
                      tc.l2_bytes ? std::format(" (L1 pinned {:.2f} GB + L2 RAM {:.2f} GB)", static_cast<double>(tc.ram_bytes) / 1e9,
                                                static_cast<double>(tc.l2_bytes) / 1e9)
                                  : std::string(),
                      platform::storage_kind_name(kind), tc.ssd_fallback_gbs, tc.cold ? ", cold start" : "",
                      t->gds_active() ? ", GDS on" : (tc.gds > 0 ? ", GDS fallback->io_uring" : ""),
                      !tc.stripe_paths.empty() ? std::format(", {} stripe paths", tc.stripe_paths.size()) : std::string());
  return t;
}

// Deferred-pool preparation keeps the actual control/source endpoints while deferring the large expert RAM arena.
inline std::unique_ptr<ExpertTier> prepare_for_s3(gpu::Engine::Impl& e, const std::map<std::string, std::string>& o,
                                                const offload::StageConfig& sc, std::string& note) {
  return make_for_s3(e, o, sc, note, true);
}

// Called by the sealed S3 load path. Registration failure never changes a common parent's slot plan.
inline void materialize_for_s3(ExpertTier& tier) { tier.materialize_pool(); }

// Bind only after placement creates S3's actual shared owner, before service or
// any window starts. Resident load fills precede this binding; their slots are
// retained through the existing whole-window quiescence contract.
inline void bind_for_s3(ExpertTier& t, const offload::MoeStage& stage) {
  const auto id = stage.layer_drain_identity();
  TierDrainBinding b;
  b.engine = id.engine;
  b.owner_generation = id.owner_generation;
  b.lane = id.lane;
  b.global_layer_begin = id.global_layer;
  b.owner = stage.layer_drain_lifetime();
  b.cpu = stage.layer_drain_source();
  b.source = stage.layer_source_endpoint();
  t.bind_drain_source(std::move(b));
}

// Device pointer consumed by S3 with acquire before any source dispatch.
inline const uint32_t* gate_error_device(const ExpertTier& t) {
  const auto* ring = reinterpret_cast<const GateRegion*>(t.gate_dev());
  return ring ? &ring->w.err : nullptr;
}

inline GateDev gate_for(const gpu::Engine::Impl& e, const ExpertTier& t, const uint64_t* vram_ptr) {
  GateDev g;
  g.vram_ptr = vram_ptr;
  g.host_ptr = reinterpret_cast<uint64_t*>(t.dev_table());
  g.ssd_bits = reinterpret_cast<const uint32_t*>(t.dev_ssd_bits());
  g.conv_bits = reinterpret_cast<uint32_t*>(t.dev_conv_bits());
  g.seq = reinterpret_cast<uint32_t*>(t.dev_seq());
  g.ring = reinterpret_cast<GateRegion*>(t.gate_dev());
  g.rows = e.d_rows;
  g.NL = t.n_layers();
  g.E = t.n_expert();
  g.NU = e.D.n_used;
  g.rows_cap = e.rows_cap;
  g.requests = e.cfg.max_requests;
  return g;
}

inline void admit_for_s3(const gpu::Engine::Impl& e, const offload::StageConfig& sc,
                         const offload::MoeStage& stage, const ExpertTier& tier, const GateDev& gate) {
  if (!tier.pool_materialized()) fail("S5 post-placement admission before expert pool materialization");
  const auto id = stage.layer_drain_identity();
  const auto owner = stage.layer_drain_lifetime();
  const auto cpu = stage.layer_drain_source();
  const auto source = stage.layer_source_endpoint();
  const bool same_owner = owner && owner.get() == cpu.context && source.context == cpu.context &&
      id.engine == e.engine_id && id.owner_generation && id.lane == sc.drain_identity.lane &&
      id.global_layer == e.cfg.layer_begin;
  conservative_gate::Integration integration{conservative_gate::kVersion, 0};
  // Read the actual post-placement owner, not the caller's pre-placement identity
  // seed. S3 verifies the sealed masks and the owned device views used by k_plan.
  const auto fixed = stage.fixed_loss_binding();
  const bool fixed_scope = same_owner && fixed.ready &&
      fixed.global_layer_begin == e.cfg.layer_begin && fixed.global_layer_begin == sc.global_layer_begin &&
      fixed.layers == static_cast<int>(e.L.size()) && fixed.layers == sc.n_layers &&
      fixed.experts == e.D.n_expert && fixed.experts == sc.n_expert &&
      fixed.q2_rank == sc.q2_rank && fixed.tail_rank == sc.tail_rank &&
      fixed.tail_mode == sc.tail_mode && fixed.tail_where == sc.tail_where;
  const bool q2_bound = sc.q2_rank < 0 ||
      (fixed.identity && fixed.q2_mask && fixed.q2_targets.words &&
       fixed.q2_mask->parent_sha256() == sc.q2_payload_sha256);
  const char* s_wt = std::getenv("VX_S5_WINDOW_TAIL");
  const int wt_val = (s_wt && *s_wt) ? std::atoi(s_wt) : 0;
  const bool allow_wt =
      same_owner && sc.tier == &tier && sc.tier_active && sc.layer_drain &&
      sc.tail_mode == 2 && sc.tail_where == 0 &&
      (wt_val >= 1 && (wt_val == 1 ? sc.tail_rank >= 7 : sc.tail_rank >= wt_val));
  const bool tail_bound = sc.tail_rank < 0 || allow_wt ||
      (fixed.identity && fixed.protected_mask && fixed.protected_at_plan.words);
  if (fixed_scope && q2_bound && tail_bound)
    integration.capabilities |= conservative_gate::FixedLossMasks;
  if (same_owner && sc.tier == &tier && sc.tier_active && sc.layer_drain &&
      sc.tier_error_device && sc.tier_error_device == gate_error_device(tier) && source.publish)
    integration.capabilities |= conservative_gate::DispatchReadyGuard;
  if (same_owner && cpu.capture && cpu.poll && source.publish && source.readers_done)
    integration.capabilities |= conservative_gate::LayerReaderDrain;
  if (same_owner && source.quiescent)
    integration.capabilities |= conservative_gate::WindowLifetime;
  if (gate.rows && gate.rows == e.d_rows && gate.NL == static_cast<int>(e.L.size()) &&
      gate.E == e.D.n_expert && gate.NU == e.D.n_used && gate.rows_cap == e.rows_cap &&
      gate.requests == e.cfg.max_requests && gate.requests > 0 && gate.requests <= kMaxConv)
    integration.capabilities |= conservative_gate::ExactRowMapping;
  if (const char* error = conservative_gate::admission_error(integration, policies_for_s3(e, sc)))
    fail("S5 post-placement admission: {}", error);
  std::printf("S5 fixed-loss binding admitted: layers [%d,%d), experts %d, Q2 rank %d, tail rank %d/mode %d/where %d; plan %s; Q2 parent %s slice %s.\n",
              fixed.global_layer_begin, fixed.global_layer_begin + fixed.layers, fixed.experts,
              fixed.q2_rank, fixed.tail_rank, fixed.tail_mode, fixed.tail_where,
              fixed.identity ? fixed.identity->plan_sha256.c_str() : "off",
              fixed.q2_mask ? fixed.q2_mask->parent_sha256().c_str() : "off",
              fixed.q2_mask ? fixed.q2_mask->sha256().c_str() : "off");
}

// Old call sites may pass ranks. The gate ignores those loss-policy inputs by
// design; the admission check above still requires the new S3 integration.
inline GateDev gate_for(const gpu::Engine::Impl& e, const ExpertTier& t, const uint64_t* vram_ptr, int, int) {
  return gate_for(e, t, vram_ptr);
}

}  // namespace vx::tier
