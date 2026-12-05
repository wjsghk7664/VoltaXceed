#pragma once
// Startup diagnostic summary and driver compatibility check:
//   reports probed hardware, planned tier placement (VRAM / RAM / SSD shares, operating regime, max concurrent
//   requests), analytical tok/s and TTFT estimates, primary bottleneck, active lossy approximations, MTP drafter
//   status, and NVIDIA driver compatibility:
//     Linux driver < 525.60.13            -> refuse to start
//     525.60.13 .. 575.51.x               -> 'limited features' warning
//     >= 590                              -> "Volta is not supported from R590: install the R580 branch"
//     open kernel module (-open)          -> not usable with Volta: install the proprietary module
//   Windows driver model checks are reported as informational diagnostics.
#include <string>
#include <vector>

#include "plan/ledger.h"
#include "probe/probe.h"
#include "serve/backend.h"

namespace vx::serve {

struct DriverVerdict {
  enum class Level { Unknown, Ok, Limited, Refuse, Unsupported } level = Level::Unknown;
  std::string version;   // "580.95.05"
  bool open_module = false;
  std::string message;   // one line for the notice
};
// From the text of /proc/driver/nvidia/version (pure: unit-tested with sample strings).
// `has_volta`: true when any active GPU is Volta or older (cc <= 7.0), where -open and R590+ are unsupported.
// `is_wsl2_or_container`: true when WSL2 (/dev/dxg) or a container without /proc/driver/nvidia/version still has working CUDA GPUs.
DriverVerdict driver_verdict_linux(const std::string& proc_version_text, bool has_volta = true,
                                   bool is_wsl2_or_container = false, bool any_usable_gpu = false);
DriverVerdict detect_driver(const probe::Result* probe = nullptr);  // this machine

struct NoticeInput {
  const probe::Result* probe = nullptr;  // may be null (no probe)
  plan::Inputs plan_in;                  // ledger inputs (model + machine)
  const BackendInfo* backend = nullptr;
  std::string backend_notes;             // engine load report lines
  bool mtp_found = false;
  std::string mtp_path;
  int max_requests = 0;                  // from the ledger (state per request) for the configured context
  std::string mode;                      // default / exact / reproducible
};

struct Notice {
  std::string text;
  DriverVerdict driver;
  double est_tok_s = 0;                  // [computed] floor-based
  double est_ttft_s_1k = 0;              // [computed] one pass of the non-resident experts + 1K prompt
  std::string bottleneck;
  bool refuse = false;                   // the driver verdict says do not start
};
Notice startup_notice(const NoticeInput& in);

}  // namespace vx::serve
