#pragma once
// Post-placement SSD regime summary across S3 stages: indicates whether an S5 SSD tier is active and what fraction
// of expert bytes reside outside VRAM and RAM at startup. Used by vx-spec --policies auto to select speculative draft
// depth - in SSD-backed regimes, deeper draft chains route more distinct experts per window and expose cold SSD reads
// on the window critical path faster than accepted tokens per window grow.
#include <algorithm>
#include <format>
#include <string>

namespace vx::offload {

struct SsdRegime {
  bool stage = false;         // an S3 stage is placed
  bool tier = false, excl = false, live_skip = false;
  double expert_gb = 0, vram_gb = 0, ram_gb = 0, l2_gb = 0, unique_gb = 0;
  double ssd_only = 0;        // share of the expert bytes in neither VRAM nor RAM at the start
  double ssd_gbs = 0;         // the tier's SSD rate (the device class value until it has measured a second of busy time)
};

// The stage with the largest SSD-only share (pipeline stages: the slowest one sets the pace); stage = false without S3.
SsdRegime ssd_regime();

// Draft policy selected by `auto`. Without an SSD tier (RAM holds every expert outside VRAM, e.g. >= 64 GB hosts),
// defaults to chain3c0.5. With an SSD tier, x = SSD-only share x (1.35 GB/s / measured SSD rate) normalizes SSD
// exposure against a baseline PCIe Gen3 NVMe rate so faster desktop SSDs select deeper chains, shortening the chain as
// x grows. When speculative row SSD elision (live_skip_rows) is active or L1+L2+VRAM holds >= 60% of experts (ssd_only <= 0.40),
// speculative rows never trigger SSD reads on the critical path, so chain3c0.5 is selected.
// kChain2 / kChain1 < 0: the defaults below (vx-spec --draft-auto X2,X1 sets them per run).
inline std::string auto_draft_policy(const SsdRegime& r, std::string* why = nullptr, double x2 = -1, double x1 = -1) {
  constexpr double kGen3 = 1.35;
  const double kChain2 = x2 >= 0 ? x2 : 0.06, kChain1 = x1 >= 0 ? x1 : 0.25;
  const double x = r.tier ? r.ssd_only * kGen3 / std::max(0.05, r.ssd_gbs) : 0.0;
  const bool fast_ssd_spec = r.tier && x2 < 0 && x1 < 0 && r.live_skip && r.ssd_only <= 0.55 && r.ssd_gbs >= 1.0;
  const std::string p = (!r.tier || fast_ssd_spec || x <= kChain2) ? "chain3c0.5" : x <= kChain1 ? "chain2c0.5" : "chain1";
  if (why)
    *why = !r.stage ? std::string("no S3 stage")
         : !r.tier  ? std::string("no SSD tier (RAM holds every expert outside VRAM)")
                    : std::format("SSD tier: {:.1f} % of the {:.2f} GB of experts SSD-only at the start (VRAM {:.2f} + RAM {:.2f} + L2 {:.2f} GB{}{}), "
                                  "SSD {:.2f} GB/s -> x {:.3f} (chain2 above {:.2f}, chain1 above {:.2f})",
                                  100.0 * r.ssd_only, r.expert_gb, r.vram_gb, r.ram_gb - r.l2_gb, r.l2_gb,
                                  r.excl ? ", exclusive" : ", RAM copies of VRAM",
                                  r.live_skip ? ", live_skip_rows=on" : "",
                                  r.ssd_gbs, x, kChain2, kChain1);
  return p;
}

}  // namespace vx::offload
