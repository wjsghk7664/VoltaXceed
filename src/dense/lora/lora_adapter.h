#pragma once
// Runtime GGUF LoRA Adapter Loader (`--lora <adapter.gguf>[:scale]`, repeatable) for VoltaXceed-Dense.
//
// Supports standard llama.cpp GGUF LoRA tensors (`blk.L.<proj>.weight.lora_a` & `.lora_b`,
// `adapter.lora.alpha` metadata, F32/F16/BF16/Q8_0/etc. weights) across all attention & FFN projections
// (`attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`),
// executing with exact mathematical parity on Golden CPU Ref, 1-GPU, and 2-GPU NVLink TP=2!
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "model/dense_model.h"

namespace axd::lora {

struct LoraPair {
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 1.0f;          // Effective `(alpha / rank) * user_scale`
  std::vector<float> a_f32;    // [rank, in_dim] row-major
  std::vector<float> b_f32;    // [out_dim, rank] row-major
};

struct LoraLayer {
  std::vector<LoraPair> wq;
  std::vector<LoraPair> wk;
  std::vector<LoraPair> wv;
  std::vector<LoraPair> wgate;
  std::vector<LoraPair> wo;
  std::vector<LoraPair> ffn_gate;
  std::vector<LoraPair> ffn_up;
  std::vector<LoraPair> ffn_down;

  bool empty() const {
    return wq.empty() && wk.empty() && wv.empty() && wgate.empty() &&
           wo.empty() && ffn_gate.empty() && ffn_up.empty() && ffn_down.empty();
  }
};

struct LoraAdapterStack {
  std::vector<LoraLayer> layers;
  int total_pairs = 0;
  int max_rank = 0;

  bool empty() const { return total_pairs == 0; }

  // Estimates per-GPU FP32 VRAM bytes for all loaded LoRA A/B weights plus activation scratch (`d_lora_tmp`).
  uint64_t estimate_vram_bytes(int tp_world = 1,
                               int max_batch_tokens = 512,
                               const model::DenseModelSpec* model_spec = nullptr) const;
};

// Parses `"<path.gguf>"` or `"<path.gguf>:<scale>"` (Windows drive-letter safe!).
std::pair<std::string, float> parse_lora_spec(std::string_view spec);

// Loads a llama.cpp GGUF LoRA adapter file into `stack`, validating dimensions against `model_spec`.
void load_gguf_lora_into_stack(std::string_view path_and_scale,
                               const model::DenseModelSpec& model_spec,
                               LoraAdapterStack& stack);

// Applies `y[out_dim] += scale * B[out_dim, rank] @ (A[rank, in_dim] @ x[in_dim])` on CPU (for GoldenCpuReference).
void apply_lora_vec_cpu(const std::vector<LoraPair>& pairs, const float* x, float* y);

}  // namespace axd::lora
