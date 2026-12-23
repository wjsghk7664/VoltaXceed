#pragma once
// Serving CLI subcommands: vx serve (daemon), vx chat (interactive daemon client), vx plan (startup hardware/plan report
// without serving), vx probe [--remeasure] (fingerprint-cached hardware probe), vx bench (in-process scheduler benchmark
// and batch-invariance check), vx fetch-mtp (download MTP drafter weights after explicit user confirmation), vx ctl
// (status / sleep / wake / cancel daemon control), and vx export-tokenizer. CUDA builds pass a GPU backend factory;
// host-only builds use the mock backend.
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "serve/backend.h"

namespace vx::gguf {
class ModelFiles;
}
namespace vx::model {
struct ModelBinding;
}
namespace vx::probe {
struct GpuInfo;
struct MultiGpuProbe;
struct PairTopologyInfo;
struct Result;
struct Options;
}

namespace vx::serve {

struct VocabData;

struct GpuHooks {
  // engine backend on the model (options: the command line's --key value pairs); notes: lines for the start-up notice
  std::unique_ptr<Backend> (*make_backend)(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const std::map<std::string, std::string>& opt,
                                           std::string& notes) = nullptr;
  // GPU part of the probe (inventory, links)
  void (*probe_gpus)(probe::Result& r, const probe::Options& o) = nullptr;
  // Pairwise NVLink/PCIe topology probe for multi-GPU DP replica island grouping
  probe::MultiGpuProbe (*probe_multi_topology)(const std::vector<int>& devs, const std::vector<probe::GpuInfo>& inventory,
                                               const std::vector<double>& solo_h2d_gbs) = nullptr;
  // DeepSeek-V4.1 Volta (`sm_70`) backend factory (VTQ GGUF v3, Raw HF Safetensors, `.vxds`).
  // `preloaded_vocab` passes CLI's already-validated VocabData so CLI and GPU backend never diverge!
  std::unique_ptr<Backend> (*make_ds41_backend)(const std::string& model_path, const std::vector<int32_t>& eos_tokens,
                                                const std::map<std::string, std::string>& opt, std::string& notes,
                                                const VocabData* preloaded_vocab) = nullptr;
};

// Partition `devs` into `n_rep` equal-sized DP replica groups while preserving NVLink islands intact.
std::vector<std::vector<int>> group_dp_replicas_by_topology(
    const std::vector<int>& devs, int n_rep, const std::vector<probe::PairTopologyInfo>& pairs);

// Validate backend-specific --kv and --lora options using the canonical KvMode parser.
void validate_backend_kv_and_lora(const std::string& kind, bool is_mistral5,
                                  const std::string& kv_raw, bool has_lora,
                                  bool is_ds41 = false);

// Default slot count assumed by `vx bench` when sizing auto-concurrency for multi-item prompt sets.
int auto_bench_default_slots(bool want_gpu, bool is_mistral5, bool is_ds41 = false);

// Resolved auto-raised slot count for `vx bench` when --slots/--n/--concurrency/--each-item are omitted (0 = keep default).
int resolve_auto_bench_slots(bool want_gpu, bool is_mistral5, bool is_ds41, int max_auto_set_n);

// True when Mistral 5 single-session RemoteAux replica guard applies to the active model.
bool is_m5_remote_aux_active_for_model(bool is_ds41, bool has_mb, bool is_mistral5,
                                       const std::string& cli_remote_aux,
                                       const std::string& cli_aux_peer,
                                       const std::optional<std::string>& env_m5_remote_aux);

void usage();
// Parses serving CLI argv options (exposed for host unit tests validating real argv handling).
std::map<std::string, std::string> parse_serve_argv(int argc, char** argv, int from = 0);
// -1 = not an S6 command
int command(const std::string& cmd, int argc, char** argv, const GpuHooks* gpu);

}  // namespace vx::serve
