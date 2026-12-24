#pragma once
// Runtime GGUF LoRA Adapter Loader & Low-Rank Sidecar Specification (`--lora <adapter.gguf>[:scale]`).
//
// Supports standard `llama.cpp` / PEFT GGUF v3 LoRA adapters (`*.lora_a[.weight]` / `*.lora_b[.weight]`,
// `adapter.lora.alpha`, NVFP4 `.scale2`), multiple stacked adapters, fused QKV / GateUp auto-slicing,
// `token_embd` (+ tied `output`), `output`, Gemma 4 PLE (`per_layer_model_proj`, `inp_gate`, `proj`),
// and zero-requantization GPU low-rank sidecar execution (`y += scale * ((x @ A^T) @ B^T)`).
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dense/model/dense_model.h"

namespace axd::model {

enum class LoraTarget : uint8_t {
  AttnQ = 0,
  AttnK = 1,
  AttnV = 2,
  AttnO = 3,
  FfnGate = 4,
  FfnUp = 5,
  FfnDown = 6,
  AttnGate = 7,
  PleInpGate = 8,
  PleProj = 9,
  TokenEmbd = 10,
  OutputHead = 11,
  PleModelProj = 12,
  Count = 13,
};

struct LoraPair {
  int layer = -1;               // -1 for model-level targets (TokenEmbd, OutputHead, PleModelProj)
  LoraTarget target = LoraTarget::AttnQ;
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 1.0f;           // effective `(alpha / rank) * user_scale`
  std::vector<float> a_f32;     // [rank, in_dim] row-major
  std::vector<float> b_f32;     // [out_dim, rank] row-major
};

struct LoraAdapter {
  std::string name;
  std::filesystem::path path;
  float user_scale = 1.0f;
  float alpha = 0.0f;
  std::vector<LoraPair> pairs;
};

struct LoraSpecArg {
  std::string path;
  float scale = 1.0f;
};

struct LoraLinearAdapter {
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 1.0f;            // Effective `(alpha / rank) * user_scale`
  std::vector<float> a_f32;      // Row-major `[rank, in_dim]`
  std::vector<float> b_f32;      // Row-major `[out_dim, rank]`
};

struct BoundLoraLayer {
  std::vector<LoraLinearAdapter> wq;
  std::vector<LoraLinearAdapter> wk;
  std::vector<LoraLinearAdapter> wv;
  std::vector<LoraLinearAdapter> wgate;
  std::vector<LoraLinearAdapter> wo;
  std::vector<LoraLinearAdapter> ffn_gate;
  std::vector<LoraLinearAdapter> ffn_up;
  std::vector<LoraLinearAdapter> ffn_down;
  std::vector<LoraLinearAdapter> ple_inp_gate;
  std::vector<LoraLinearAdapter> ple_proj;

  bool empty() const {
    return wq.empty() && wk.empty() && wv.empty() && wgate.empty() && wo.empty() &&
           ffn_gate.empty() && ffn_up.empty() && ffn_down.empty() &&
           ple_inp_gate.empty() && ple_proj.empty();
  }
};

struct BoundLoraSet {
  std::vector<std::string> adapter_names;
  std::vector<LoraLinearAdapter> token_embd;      // `in_dim = n_vocab, out_dim = n_embd` (`a_f32` = `[rank, n_vocab]`)
  std::vector<LoraLinearAdapter> output_head;     // `in_dim = n_embd, out_dim = n_vocab`
  std::vector<LoraLinearAdapter> ple_model_proj;  // `in_dim = n_embd, out_dim = n_layer * ple_dim`
  std::vector<BoundLoraLayer> layers;
  size_t total_pairs = 0;

  bool empty() const { return total_pairs == 0; }
};

// Parses `"path/to/adapter.gguf"` or `"path/to/adapter.gguf:0.75"` (handles Windows drive `C:\...` safely!).
LoraSpecArg parse_lora_cli_arg(std::string_view arg);

// Parses `"path/to/adapter.gguf"` or `"path/to/adapter.gguf:0.75"` (preserving Windows `C:\...` drive prefixes).
std::pair<std::string, float> parse_lora_cli_spec(std::string_view arg, float default_scale = 1.0f);

// Loads a GGUF LoRA adapter file, validates dimensions against `spec`, and dequantizes A/B to FP32.
LoraAdapter load_lora_gguf(const std::filesystem::path& path,
                           const DenseModelSpec& spec,
                           float user_scale = 1.0f);

// Loads and validates a GGUF LoRA file against `model_spec` and appends its adapted tensors to `dst`.
void append_lora_gguf(BoundLoraSet& dst,
                      const DenseModelSpec& model_spec,
                      const std::filesystem::path& lora_path,
                      float user_scale = 1.0f);

// CPU reference helper: adds `sum_k scale_k * ((x @ A_k^T) @ B_k^T)` into `y[M, out_dim]` (stride `ldy`).
void apply_lora_linear_cpu(std::span<const LoraLinearAdapter> adapters,
                           const float* x, int ldx,
                           int M,
                           float* y, int ldy);

// CPU reference helper for `token_embd` LoRA: adds `sum_k scale_k * (B_k @ A_k[:, token_id])` into `y_embd[n_embd]`
// (applied BEFORE `embed_norm` and `embd_scale`, matching HuggingFace PEFT `nn.Embedding` LoRA!).
void apply_lora_token_embd_cpu(std::span<const LoraLinearAdapter> adapters,
                               int32_t token_id,
                               float* y_embd);

// Generates a deterministic GGUF v3 LoRA adapter matching `model_spec` (for unit & integration tests).
void write_synthetic_lora_gguf(const std::filesystem::path& out_path,
                               const DenseModelSpec& model_spec,
                               int rank = 4,
                               float alpha = 8.0f);

}  // namespace axd::model
