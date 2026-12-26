#pragma once
// Host-portable multimodal vision types shared across vision/, gpu/, prefill/, spec/, and serve/.
// Kept free of CUDA and GGUF headers so host-only builds and all layers can include it directly.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vx::vision {

// One encoded visual span spliced into a prompt's token stream.
// Tokens in [token_offset, token_offset + n_tokens) are vision pad placeholders (<|image_pad|>)
// whose token_embd lookup is replaced by `embeds` ([n_tokens * hidden_dim] FP32) and whose QSA
// attention uses exact 3D interleaved M-RoPE coordinates (T, H, W).
struct VisionSpan {
  int32_t token_offset = 0;   // 0-based index inside the prompt token sequence
  int32_t n_tokens = 0;       // number of contiguous vision tokens covered by this span
  int32_t embed_offset = 0;   // starting token row inside `embeds` (for row-split Pixtral [IMG_BREAK] spans or sliced chunks)
  int32_t grid_t = 1;         // temporal grid size (1 for still images)
  int32_t grid_h = 0;         // unmerged patch rows (multiple of merge_size)
  int32_t grid_w = 0;         // unmerged patch cols (multiple of merge_size)
  int32_t merge_size = 2;     // spatial merge factor (2 for Qwen4 / Mistral5; 3 for Gemma4)
  int32_t hidden_dim = 0;     // LLM hidden dimension (2048 for Qwen4-35B-A3B, 3072 for NemoChonk-Nano)
  std::shared_ptr<const std::vector<float>> embeds;  // [total_img_tokens * hidden_dim] FP32
  std::string digest_hex;     // SHA-256 hex digest of raw image bytes for prefix-cache isolation
};

// Computed 3D M-RoPE schedule for a prompt segment of `seq_len` tokens.
// `pos3d` has length 3 * seq_len: token r has (T, H, W) = (pos3d[3*r+0], pos3d[3*r+1], pos3d[3*r+2]).
// `mrope_delta` = next_rope_pos - (start_kv_pos + seq_len) is added to kv_pos during subsequent text decode.
struct MropeSchedule {
  std::vector<int32_t> pos3d;
  int32_t next_rope_pos = 0;
  int32_t mrope_delta = 0;
  bool has_vision = false;
};

// Computes exact Qwen4 / Qwen3-VL 3D M-RoPE coordinates matching HuggingFace `get_rope_index()`.
// `start_kv_pos` is the slot's existing committed KV length before this segment;
// `start_rope_pos` is the next text RoPE coordinate (= start_kv_pos + prev_mrope_delta).
MropeSchedule compute_mrope_schedule(int32_t seq_len,
                                     const std::vector<VisionSpan>& spans,
                                     int32_t start_kv_pos = 0,
                                     int32_t start_rope_pos = 0);

// Builds a deterministic cache key summarizing all visual spans in a prompt (empty when text-only).
std::string build_vision_cache_key(const std::vector<VisionSpan>& spans);

}  // namespace vx::vision
