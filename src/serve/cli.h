#pragma once
// Serving CLI subcommands: vx serve (daemon), vx chat (interactive daemon client), vx plan (startup hardware/plan report
// without serving), vx probe [--remeasure] (fingerprint-cached hardware probe), vx bench (in-process scheduler benchmark
// and batch-invariance check), vx fetch-mtp (download MTP drafter weights after explicit user confirmation), vx ctl
// (status / sleep / wake / cancel daemon control), and vx export-tokenizer. CUDA builds pass a GPU backend factory;
// host-only builds use the mock backend.
#include <filesystem>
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

struct GpuHooks {
  // engine backend on the model (options: the command line's --key value pairs); notes: lines for the start-up notice
  std::unique_ptr<Backend> (*make_backend)(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const std::map<std::string, std::string>& opt,
                                           std::string& notes) = nullptr;
  // GPU part of the probe (inventory, links)
  void (*probe_gpus)(probe::Result& r, const probe::Options& o) = nullptr;
  // Pairwise NVLink/PCIe topology probe for multi-GPU DP replica island grouping
  probe::MultiGpuProbe (*probe_multi_topology)(const std::vector<int>& devs, const std::vector<probe::GpuInfo>& inventory,
                                               const std::vector<double>& solo_h2d_gbs) = nullptr;
  // DeepSeek-V4.1 (`deepseek_v41`) multi-format (VTQ GGUF / Raw HF Safetensors / `.vxds`) GPU backend factory
  std::unique_ptr<Backend> (*make_ds41_backend)(
      const std::string& model_path,
      const std::vector<int32_t>& eos_tokens,
      const std::map<std::string, std::string>& opt,
      std::string& notes) = nullptr;
  // Universal Dense / VLM (`Xceed-Dense`: GGUF + FITQ 1.0) GPU backend factory
  std::unique_ptr<Backend> (*make_dense_backend)(
      const std::string& model_path,
      const std::vector<int32_t>& eos_tokens,
      const std::map<std::string, std::string>& opt,
      std::string& notes) = nullptr;
};

// Partition `devs` into `n_rep` equal-sized DP replica groups while preserving NVLink islands intact.
std::vector<std::vector<int>> group_dp_replicas_by_topology(
    const std::vector<int>& devs, int n_rep, const std::vector<probe::PairTopologyInfo>& pairs);

// Validate a hot-swap file/model path against optional `--swap-dir` containment.
// When `allow_fitq_dir` is true, also accepts a FITQ model directory containing a single `.fitq` regular file.
// When `allow_dflash_dir` is true, also accepts an official HuggingFace DFlash SafeTensors directory
// containing `config.json` and `model.safetensors` regular files (verifying containment under `swap_root`).
bool validate_swap_path(const std::string& raw, const char* kind, const std::filesystem::path& swap_root,
                        bool loopback_host, bool allow_fitq_dir, std::string& err_out,
                        bool allow_dflash_dir = false);

void usage();
// Parses serving CLI argv options (exposed for host unit tests validating real argv handling).
std::map<std::string, std::string> parse_serve_argv(int argc, char** argv, int from = 0);
// -1 = not an S6 command
int command(const std::string& cmd, int argc, char** argv, const GpuHooks* gpu);

}  // namespace vx::serve
