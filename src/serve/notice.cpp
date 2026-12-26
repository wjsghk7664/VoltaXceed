#include "serve/notice.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <format>
#include <fstream>
#include <sstream>

#include "plan/hw_profile.h"

namespace vx::serve {

namespace {

std::array<int, 3> parse_version(const std::string& v) {
  std::array<int, 3> out{0, 0, 0};
  size_t i = 0;
  for (int k = 0; k < 3 && i < v.size(); ++k) {
    int x = 0;
    while (i < v.size() && v[i] >= '0' && v[i] <= '9') x = x * 10 + (v[i++] - '0');
    out[static_cast<size_t>(k)] = x;
    if (i < v.size() && v[i] == '.') ++i;
    else break;
  }
  return out;
}

double gb(uint64_t b) { return static_cast<double>(b) / 1e9; }

// Per-token floor [computed] = dense reads + resident experts (HBM) + misses over the faster of link pull and CPU.
struct Floor {
  double dense_ms = 0, hit_ms = 0, miss_ms = 0;
  std::string miss_path;
  double total() const { return dense_ms + hit_ms + miss_ms; }
};
Floor floor_of(const plan::Inputs& in, const plan::Result& r) {
  Floor f;
  f.dense_ms = r.t_dense_ms;
  f.hit_ms = r.t_hit_ms;
  const double b_e = static_cast<double>(in.n_layer) * in.n_expert_used * in.expert_avg;
  const double miss_b = (1 - r.hit) * b_e;
  const double link_ms = in.bw_link > 0 ? miss_b / (in.bw_link * 1e9) * 1e3 : 0;
  const double cpu_ms = r.t_miss_cpu_ms;
  if (miss_b <= 0) {
    f.miss_path = "none";
  } else if (link_ms > 0 && (cpu_ms <= 0 || link_ms <= cpu_ms)) {
    f.miss_ms = link_ms;
    f.miss_path = "PCIe link (expert pulls)";
  } else {
    f.miss_ms = cpu_ms;
    f.miss_path = "CPU (RAM experts)";
  }
  return f;
}

}  // namespace

#if defined(VX_CUDA_VERSION_MAJOR) && VX_CUDA_VERSION_MAJOR >= 13
#define VX_BUILT_WITH_CUDA13_PLUS 1
#else
#define VX_BUILT_WITH_CUDA13_PLUS 0
#endif

DriverVerdict driver_verdict_linux(const std::string& text, bool has_volta, bool is_wsl2_or_container,
                                   bool any_usable_gpu) {
  (void)any_usable_gpu;
  DriverVerdict d;
  if (text.empty()) {
    if (is_wsl2_or_container) {
      d.level = DriverVerdict::Level::Ok;
      d.message = "driver: WSL2 / container environment (/proc/driver/nvidia/version absent; CUDA runtime active)";
      return d;
    }
#if VX_BUILT_WITH_CUDA13_PLUS
    d.message = std::format(
        "NVIDIA driver not found (/proc/driver/nvidia/version missing): install a CUDA 13+ compatible driver (580.65.06+ minimum{})",
        has_volta ? "; R580 recommended for Volta" : "");
#else
    d.message = std::format(
        "NVIDIA driver not found (/proc/driver/nvidia/version missing): install a CUDA 12.8-12.9 compatible driver (525.60.13+ minimum{})",
        has_volta ? "; R580 recommended for Volta" : "");
#endif
    d.level = DriverVerdict::Level::Refuse;
    return d;
  }
  d.open_module = text.find("Open Kernel Module") != std::string::npos;
  // the version is the first token that looks like N.N or N.N.N after "Kernel Module"
  size_t p = text.find("Kernel Module");
  if (p == std::string::npos) p = 0;
  std::istringstream is(text.substr(p));
  std::string w;
  while (is >> w)
    if (!w.empty() && w[0] >= '0' && w[0] <= '9' && w.find('.') != std::string::npos) {
      d.version = w;
      break;
    }
  if (d.version.empty()) {
    d.message = "NVIDIA driver version not recognised: " + text.substr(0, std::min<size_t>(text.size(), 120));
    return d;
  }
  const auto v = parse_version(d.version);
  auto less = [&](std::array<int, 3> b) { return v < b; };
  if (d.open_module && has_volta) {
    d.level = DriverVerdict::Level::Refuse;
    d.message = std::format("driver {} uses the open kernel module (-open), which does not support Volta (sm_70): install the proprietary R580 module", d.version);
#if VX_BUILT_WITH_CUDA13_PLUS
  } else if (!any_usable_gpu && less({580, 65, 6})) {
    d.level = DriverVerdict::Level::Refuse;
    d.message = std::format("driver {} is older than 580.65.06 (CUDA 13 static runtime minimum): refusing to start; install R580 (580.65.06+)", d.version);
  } else if (less({525, 60, 13})) {
    d.level = DriverVerdict::Level::Refuse;
    d.message = std::format("driver {} is older than 525.60.13 (CUDA forward-compat minimum): refusing to start; install R580 (580.65.06+)", d.version);
#else
  } else if (less({525, 60, 13})) {
    d.level = DriverVerdict::Level::Refuse;
    d.message = std::format("driver {} is older than 525.60.13 (CUDA 12.8-12.9 minimum): refusing to start; install 575.52+{}",
                            d.version, has_volta ? " (R580 for Volta)" : "");
#endif
  } else if (v[0] >= 590 && has_volta) {
    d.level = DriverVerdict::Level::Unsupported;
    d.message = std::format("driver {}: Volta (sm_70) is not supported from R590 - install the R580 branch (recommended 580.178.04+)", d.version);
  } else if (less({575, 52, 0})) {
    d.level = DriverVerdict::Level::Limited;
    d.message = std::format("driver {}: limited features (525 .. 575.51); recommended: 575.52+{}",
                            d.version, has_volta ? " (R580 for Volta)" : "");
  } else {
    d.level = DriverVerdict::Level::Ok;
    if (has_volta) {
      d.message = std::format("driver {}: OK{}", d.version, v[0] == 580 ? "" : " (recommended: latest R580 for Volta)");
    } else {
      d.message = std::format("driver {}{}: OK", d.version, d.open_module ? " (open kernel module)" : "");
    }
  }
  return d;
}

DriverVerdict detect_driver(const probe::Result* probe) {
  bool has_volta = false;
  bool any_usable_gpu = false;
  if (probe && !probe->gpus.empty()) {
    for (const auto& g : probe->gpus) {
      if (!g.error.empty()) continue;
      any_usable_gpu = true;
      if (g.cc_major < 7 || (g.cc_major == 7 && g.cc_minor == 0)) has_volta = true;
    }
  } else {
    has_volta = false;  // do not assume Volta when GPU probing was skipped (--no-probe / --no-gpu)
  }
#if defined(__linux__)
  std::ifstream f("/proc/driver/nvidia/version");
  std::stringstream ss;
  if (f) ss << f.rdbuf();
  bool is_wsl2_or_container = any_usable_gpu;
  if (!is_wsl2_or_container) {
    std::ifstream osrel("/proc/sys/kernel/osrelease");
    std::string rel;
    if (osrel) {
      std::getline(osrel, rel);
      if (rel.find("microsoft") != std::string::npos || rel.find("WSL") != std::string::npos)
        is_wsl2_or_container = true;
    }
  }
  return driver_verdict_linux(ss.str(), has_volta, is_wsl2_or_container, any_usable_gpu);
#else
  DriverVerdict d;
  d.level = DriverVerdict::Level::Ok;
  bool has_wddm = false, has_tcc = false;
  if (probe) {
    for (const auto& g : probe->gpus) {
      if (g.driver_model == "WDDM") has_wddm = true;
      else if (g.driver_model == "TCC" || g.driver_model == "MCDM") has_tcc = true;
    }
  }
  if (has_wddm && !has_tcc) {
    d.message = "driver check: Windows WDDM mode active (TCC/MCDM reduces launch overhead where supported)";
  } else if (has_tcc) {
    d.message = "driver check: Windows TCC/MCDM mode active";
  } else {
    d.message = "driver check: Windows runtime active";
  }
  return d;
#endif
}

Notice startup_notice(const NoticeInput& ni) {
  Notice n;
  std::string& t = n.text;
  n.driver = detect_driver(ni.probe);
  n.refuse = n.driver.level == DriverVerdict::Level::Refuse || n.driver.level == DriverVerdict::Level::Unsupported;
#ifndef CX_BRAND_NAME
#define CX_BRAND_NAME "CUDAXceed"
#endif
  t += CX_BRAND_NAME " start-up\n";
  bool hbm_probed = false;
  double probed_hbm_gbs = 0.0;
  // hardware
  if (ni.probe) {
    const auto& p = *ni.probe;
    const uint64_t eff_avail = (ni.plan_in.ram_available > 0 && ni.plan_in.ram_available < p.mem.available)
                                   ? ni.plan_in.ram_available
                                   : p.mem.available;
    t += std::format("  host      {} ({} cores, {} sockets{}), RAM {:.1f} GB ({:.1f} available), {} NUMA node(s)\n", p.cpu.model, p.cpu.physical_cores,
                     p.cpu.packages, p.cpu.hybrid ? ", hybrid P/E" : "", gb(p.mem.total), gb(eff_avail), p.mem.nodes.size());
    for (const auto& g : p.gpus) {
      const bool pcie_degraded = g.pcie_gen_max > 0 && g.pcie_width_max > 0 &&
                                 (g.pcie_gen_max > g.pcie_gen || g.pcie_width_max > g.pcie_width);
      const std::string pcie_max = pcie_degraded ? std::format(" (card max Gen{} x{})", g.pcie_gen_max, g.pcie_width_max)
                                                 : std::string{};
      t += std::format("  GPU {}     {} {:.1f} GB, PCIe Gen{} x{}{}{}{}\n", g.index, g.name, gb(g.vram_total),
                       g.pcie_gen, g.pcie_width, pcie_max,
                       g.numa_node >= 0 ? std::format(", NUMA {}", g.numa_node) : "",
                       g.error.empty() ? "" : " - " + g.error);
    }
    for (const auto& l : p.links) {
      if (l.hbm_gbs > 0.0) {
        hbm_probed = true;
        probed_hbm_gbs = std::max(probed_hbm_gbs, l.hbm_gbs);
        t += std::format("  link {}    H2D {:.1f} GB/s, D2H {:.1f} GB/s, HBM {:.0f} GB/s\n",
                         l.gpu, l.h2d_gbs, l.d2h_gbs, l.hbm_gbs);
      } else {
        t += std::format("  link {}    H2D {:.1f} GB/s, D2H {:.1f} GB/s\n", l.gpu, l.h2d_gbs, l.d2h_gbs);
      }
    }
    for (const auto& m : p.membw)
      if (m.node < 0) t += std::format("  memory    {:.1f} GB/s read ({} threads)\n", m.read_gbs, m.threads);
    if (!p.gpu_error.empty()) t += "  GPU probe: " + p.gpu_error + "\n";
  }
  t += "  " + n.driver.message + "\n";
  // placement
  plan::Inputs eff_plan_in = ni.plan_in;
  if (hbm_probed && probed_hbm_gbs > 0.0) {
    eff_plan_in.bw_hbm = probed_hbm_gbs;
  } else if (ni.probe && !ni.probe->gpus.empty() && (eff_plan_in.bw_hbm <= 0.0 || eff_plan_in.bw_hbm == 830.0)) {
    double est_hbm = 0.0;
    for (const auto& g : ni.probe->gpus) {
      if (!g.error.empty()) continue;
      est_hbm = std::max(est_hbm, plan::estimate_unprobed_hbm_gbs(
                                      g.cc_major, g.cc_minor, g.vram_total, g.mem_clock_max_mhz, g.integrated));
    }
    if (est_hbm > 0.0) eff_plan_in.bw_hbm = est_hbm;
  }
  const plan::Result r = plan::compute(eff_plan_in);
  t += std::format("  placement {} : experts VRAM {:.1f} GB / RAM {:.1f} GB / SSD {:.1f} GB, PLE RAM {:.1f} / SSD {:.1f} GB, KV {:.1f} GB\n", r.regime,
                   gb(r.expert_vram), gb(r.expert_ram), gb(r.expert_ssd), gb(r.ple_ram), gb(r.ple_ssd), gb(r.kv));
  if (ni.max_requests > 0) t += std::format("  requests  at most {} concurrent at context {} (ledger v2)\n", ni.max_requests, eff_plan_in.ctx);
  for (const auto& note : r.notes) t += "            note: " + note + "\n";
  // expectations [computed]
  const Floor f = floor_of(eff_plan_in, r);
  n.est_tok_s = f.total() > 0 ? 1000.0 / f.total() : 0;
  const double nonres = static_cast<double>(r.expert_ram + r.expert_ssd);
  const double pass_s = eff_plan_in.bw_link > 0 ? nonres / (eff_plan_in.bw_link * 1e9) : 0;
  n.est_ttft_s_1k = pass_s;  // lower bound: one pass streams every non-resident expert over the link once
  struct Part {
    const char* name;
    double ms;
  };
  std::array<Part, 3> parts{{{"HBM (dense weights)", f.dense_ms}, {"HBM (resident experts)", f.hit_ms}, {f.miss_path.c_str(), f.miss_ms}}};
  const auto top = *std::max_element(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.ms < b.ms; });
  n.bottleneck = top.name;
  const char* floor_basis = hbm_probed ? "computed from probed bandwidths" : "estimated, unprobed";
  t += std::format("  expected  decode <= {:.1f} tok/s per request [{}: dense {:.1f} + hit {:.1f} + miss {:.1f} ms/token], "
                   "TTFT >= {:.1f} s [one expert pass over the link]\n",
                   n.est_tok_s, floor_basis, f.dense_ms, f.hit_ms, f.miss_ms, n.est_ttft_s_1k);
  t += std::format("  costliest {} ({:.0f} % of the floor)\n", n.bottleneck, f.total() > 0 ? 100.0 * top.ms / f.total() : 0.0);
  // upgrades: the same plan with one thing changed
  auto what_if = [&](const char* name, plan::Inputs in) {
    const plan::Result r2 = plan::compute(in);
    const Floor f2 = floor_of(in, r2);
    if (f2.total() > 0 && f.total() > 0) t += std::format("            {:<28} x{:.2f}\n", name, f.total() / f2.total());
  };
  t += "  upgrades  (expected factor on decode tok/s per request) [computed]\n";
  {
    plan::Inputs in = eff_plan_in;
    in.ram_total *= 2;
    in.ram_available *= 2;
    what_if("RAM x2", in);
  }
  if (!eff_plan_in.cards.empty()) {
    plan::Inputs in = eff_plan_in;
    in.cards.push_back(in.cards.front());
    what_if("one more card like card 0", in);
    in = eff_plan_in;
    if (in.cards.front().vram < (30ull << 30)) {
      in.cards.front().vram = 32ull << 30;
      what_if("card 0 -> 32 GB", in);
    }
  }
  // engine
  if (ni.backend) {
    const auto& b = *ni.backend;
    t += std::format("  engine    {}, mode {}, {} slots x {} positions, {} rows/window, device sampler {}, drafter {}\n", b.name, b.mode,
                     b.max_slots, b.max_context, b.max_rows, b.device_sampler ? "on" : "off", b.drafter ? "on" : "off");
    std::string lossy;
    for (const auto& l : b.lossy) lossy += (lossy.empty() ? "" : ", ") + l;
    const std::string empty_label = (b.mode == "exact") ? "none (exact)" : "none";
    t += "  lossy on  " + (lossy.empty() ? empty_label : lossy) + "\n";
  }
  t += ni.mtp_found ? "  MTP       drafter " + ni.mtp_path + "\n"
                    : "  MTP       not found: running without speculation (vx fetch-mtp downloads the MTP tensors after your consent)\n";
  t += "  serve     interactive HTTP mode (batching / KV-prefix reuse / SSE framing); use `vx bench` for raw peak tok/s\n";
  if (!ni.backend_notes.empty()) {
    std::istringstream is(ni.backend_notes);
    std::string line;
    while (std::getline(is, line)) t += "            " + line + "\n";
  }
  return n;
}

}  // namespace vx::serve
