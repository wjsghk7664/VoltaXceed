#pragma once
// Runtime GGUF LoRA Adapter Loader (`--lora <adapter.gguf>[:scale]`) for AmpereXceed-Dense.
//
// Parses standard llama.cpp / PEFT GGUF LoRA adapters (`blk.L.<proj>.weight.lora_a` & `.lora_b`)
// for all Attention (`wq`, `wk`, `wv`, `wo`) and FFN (`ffn_gate`, `ffn_up`, `ffn_down`) projections.
// Applies `y += scale * B @ (A @ x)` directly on GPU without re-quantizing or mutating base weights!
#include <cstdint>
#include <filesystem>
#include <string>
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
  Count = 7,
};

struct LoraPair {
  int layer = -1;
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

// Parses `"path/to/adapter.gguf"` or `"path/to/adapter.gguf:0.75"` (handles Windows drive `C:\...` safely!).
LoraSpecArg parse_lora_cli_arg(std::string_view arg);

// Loads a GGUF LoRA adapter file, validates dimensions against `spec`, and dequantizes A/B to FP32.
LoraAdapter load_lora_gguf(const std::filesystem::path& path,
                           const DenseModelSpec& spec,
                           float user_scale = 1.0f);

}  // namespace axd::model
