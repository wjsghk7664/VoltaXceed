#pragma once
// Unified Dense CLI & model detection bridge for CUDAXceed (`CX_MODEL_SCOPE=all` & `CX_MODEL_SCOPE=dense`).
#include <cstdint>
#include <filesystem>
#include <string>

namespace vx::gguf {
class ModelFiles;
}
namespace vx::probe {
struct Result;
}

namespace axd::cli {

struct DenseModelMeta {
  std::string name;
  std::string arch;
  std::string family;
  std::string quant_summary;
  int n_layer = 0;
  int n_embd = 0;
  int n_vocab = 0;
  int ctx_train = 0;
  uint64_t total_bytes = 0;
  bool is_fitq1_container = false;
  std::filesystem::path tokenizer_json_path;
};

// Returns true if `mf` is a Universal Dense/VLM GGUF (expert_count == 0, not mmproj/clip, not ds41).
bool is_dense_gguf(const vx::gguf::ModelFiles& mf);

// Returns true if `path` points to a Universal Dense/VLM `.gguf` or `.fitq` file/directory.
bool is_dense_model_path(const std::filesystem::path& path);

// Inspects a Dense `.gguf` or `.fitq` model without loading tensor payloads.
DenseModelMeta inspect_dense_model_meta(const std::filesystem::path& path);

// Prints `vx inspect` report for a Dense `.gguf` or `.fitq` model (and optional `--json` file).
int print_dense_inspect(const std::filesystem::path& path, const std::string& json_out_path = "");

// Prints `vx plan` 3-Way Hybrid Split Plan report for a Dense `.gguf` or `.fitq` model.
int print_dense_plan(const std::filesystem::path& path,
                     const vx::probe::Result& pr,
                     int max_ctx,
                     int max_slots,
                     bool kv_int8,
                     bool kv_fp4);

// Executes the full Xceed-Dense CLI (`probe`, `plan`, `kcheck`, `vision-check`, `speedbench`,
// `quantize`, `run`, `bench`, `bench-serve`, `chat`, `serve`).
int run_dense_cli(int argc, char** argv);

}  // namespace axd::cli
