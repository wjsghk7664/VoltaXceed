#pragma once
// Official `z-lab/gemma-4-26B-A4B-it-DFlash` (`B=16`) Native GPU Block-Diffusion Drafter
// for AmpereXceed Gemma 4 MoE engine.
//
// Architecture:
//   - 5-layer Qwen3-style decoder (`H=2816`, `inter=5632`, `32Q/8KV`, `hd=128`, `sliding×4 + full×1`,
//     `win=2048`, `rope_base=1e6`, `rms_eps=1e-6`, `mask_token_id=4`, `final_logit_softcap=30.0`)
//   - Taps 6 target layer outputs (`dflash.target_layer_ids`, e.g. `[1, 6, 11, 17, 22, 27]`)
//   - Projects concatenated `[6 * 2816] -> [2816]` via `fc.weight` + `hidden_norm.weight`
//   - Stores projected context K/V per slot; runs 1 parallel non-autoregressive block pass of length `B=16`
//   - Shares target `token_embd` and `lm_head` (zero duplicate 262K vocab table in VRAM!)
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gemma4/gemma4_kernels.cuh"

namespace vx::gguf {
class ModelFiles;
}

namespace vx::gemma4 {

struct DFlashSpec {
  std::string name;
  int n_layer = 5;
  int n_embd = 2816;
  int n_ff = 5632;
  int n_head = 32;
  int n_head_kv = 8;
  int head_dim = 128;
  int block_size = 16;
  int32_t mask_token_id = 4;
  std::vector<int32_t> target_layer_ids;
  std::vector<bool> layer_is_sliding;
  std::vector<bool> layer_is_causal;
  float rms_eps = 1e-6f;
  float rope_base = 1000000.0f;
  int sliding_window = 2048;
  float final_logit_softcap = 30.0f;
  float input_embedding_scale = 0.0f;  // 0 = 1.0f (raw unscaled embeddings per z-lab/dflash)

  int q_dim() const { return n_head * head_dim; }
  int kv_dim() const { return n_head_kv * head_dim; }
  int concat_tap_dim() const { return static_cast<int>(target_layer_ids.size()) * n_embd; }
};

bool is_dflash_gguf(const gguf::ModelFiles& mf);
// Returns true if `path` is a HuggingFace DFlash SafeTensors directory (or model.safetensors file with sibling config.json),
// e.g. `z-lab/gemma-4-26B-A4B-it-DFlash`.
bool is_dflash_safetensors_dir(const std::filesystem::path& path);
DFlashSpec parse_dflash_safetensors_spec(const std::filesystem::path& path);

// Target callbacks so DFlash reuses target's token_embd & lm_head directly on GPU with zero duplicate VRAM!
struct DFlashTargetHooks {
  int n_vocab = 0;
  float target_embd_scale = 1.0f;
  // Lookup & write `[n_tok, n_embd]` FP32 embeddings on `stream` for device `d_tokens` (scaled by `scale`).
  std::function<void(const int32_t* d_tokens, int n_tok, float scale, float* d_out, cudaStream_t s)> embed_fn;
  // Project `[R, n_embd]` FP32 normalized hidden states -> `[R, n_vocab]` FP32 logits (before softcap) on `stream`.
  std::function<void(const float* d_h_norm, int R, float* d_logits_out, cudaStream_t s)> lm_head_fn;
};

struct DFlashSlotSnapshot {
  int committed = -1;  // >= 0 when valid snapshot captured
  std::vector<std::vector<uint8_t>> k;
  std::vector<std::vector<uint8_t>> v;
};

class Gemma4DFlash {
 public:
  Gemma4DFlash(const gguf::ModelFiles& mf, int device, int max_slots, int max_context,
               DFlashTargetHooks hooks);
  Gemma4DFlash(const std::filesystem::path& hf_safetensors_path, int device, int max_slots, int max_context,
               DFlashTargetHooks hooks);
  ~Gemma4DFlash();
  Gemma4DFlash(const Gemma4DFlash&) = delete;
  Gemma4DFlash& operator=(const Gemma4DFlash&) = delete;

  const DFlashSpec& spec() const;
  int block_size() const;
  int committed_len(int slot) const;
  void reset_slot(int slot);
  void invalidate_slot(int slot);
  void truncate_slot(int slot, int new_len);

  // Per-slot DFlash KV snapshot / restore (prevents cross-request KV contamination on prefix/conversation restore!).
  DFlashSlotSnapshot snapshot_slot(int slot, cudaStream_t s) const;
  bool restore_slot(const DFlashSlotSnapshot& snap, int dst_slot, cudaStream_t s);

  // Ingests `n_tokens` contiguous BF16 tapped hidden states `[n_tokens, n_taps * n_embd]` starting at `start_pos`.
  // Strictly verifies `committed_len(slot) == start_pos`; on mismatch, invalidates `slot` instead of corrupting KV.
  void ingest_taps(int slot, const uint16_t* d_taps_bf16, int start_pos, int n_tokens, cudaStream_t s);

  // Proposes `n_draft` (1 .. block_size - 1) tokens for `slot` rooted at `root_token`.
  // Writes `draft_out[0..n_draft-1]` on host; optionally copies `[n_draft * n_vocab]` FP32 logits to `logits_out`.
  void propose_block(int slot, int32_t root_token, int n_draft,
                     std::vector<int32_t>& draft_out,
                     bool want_logits, std::vector<float>* logits_out,
                     cudaStream_t s);

  // Zero-D2H GPU logits path for lossless GPU dsampler (returns eff_draft; post-softcap logits stay in d_logits_ptr()).
  int propose_block_gpu_logits(int slot, int32_t root_token, int n_draft, cudaStream_t s);
  float* d_logits_ptr() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::gemma4
