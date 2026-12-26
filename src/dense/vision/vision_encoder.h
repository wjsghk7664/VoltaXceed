#pragma once
// VoltaXceed-Dense Native Vision Encoder (`Muse-Glimmer-1.5` 50L ViT + Adapter + Projection + perception_emb_norm)
// with Automatic 3-Tier VRAM / Hybrid / Pinned-RAM Async Ping-Pong Placement.
//
// Placement Policy (queried live against free GPU VRAM after Text Model + KV + DFlash-2 load):
//   - FULL-VRAM  : All 50 encoder layers resident in GPU VRAM (auto when lower bpw, no drafter, or 24-32GB GPU).
//   - HYBRID     : Prefix of layers pinned in spare VRAM + remaining layers async ping-pong streamed from pinned RAM.
//   - RAM-STREAM : All 50 layers in pinned Host RAM streamed layer-by-layer through 2 ping-pong VRAM slots (~37 MiB).
//
// Zero eviction of the 30B Text Model, 32K KV cache, or DFlash-2 drafter.
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gguf/gguf.h"
#include "vision/vision_image.h"

namespace axd::vision {

enum class VisionOffloadMode {
  Auto,    // Automatically choose Full-VRAM -> Hybrid -> RAM-Stream based on live spare VRAM
  Vram,    // Force 100% Full-VRAM placement (errors if insufficient VRAM)
  Hybrid,  // Same as Auto, preferring partial VRAM pinning + async RAM streaming
  Stream,  // Force 0 VRAM encoder layers (100% pinned Host RAM streaming, minimal VRAM footprint)
};

inline const char* vision_mode_name(VisionOffloadMode m) {
  switch (m) {
    case VisionOffloadMode::Auto: return "auto";
    case VisionOffloadMode::Vram: return "vram";
    case VisionOffloadMode::Hybrid: return "hybrid";
    case VisionOffloadMode::Stream: return "stream";
  }
  return "auto";
}

VisionOffloadMode parse_vision_offload_mode(std::string_view s);

enum class VisionArch : uint8_t {
  MuseGlimmer = 0,
  Gemma4 = 1,
};

struct VisionSpec {
  VisionArch vision_arch = VisionArch::MuseGlimmer;
  std::string arch;
  std::string name;
  int n_layer = 50;
  int n_embd = 1536;
  int n_ff = 8960;
  int n_head = 16;
  int head_dim = 96;
  int patch_size = 14;
  int patch_temporal = 2;
  int merge_size = 2;
  int pos_emb_height = 32;
  int pos_emb_width = 32;
  int position_embedding_size = 10240;  // Gemma 4 2D lookup table size `[2, position_embedding_size, n_embd]`
  bool standardize = false;             // Gemma 4 `(h - std_bias) * std_scale` after spatial pooling
  float layer_norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
  int out_hidden_size = 6144;
  int projector_hidden_size = 4096;
  int text_hidden_size = 6656;
  float text_rms_norm_eps = 1e-5f;
  int32_t image_token_id = 200092;
  int32_t image_start_token_id = 200080;
  int32_t image_end_token_id = 200081;
  int max_image_tokens = 4096;          // Muse max_image_tokens or Gemma 4 max_soft_tokens (70/140/280/560/1120)
  uint32_t layer_weight_type = 0;
  std::vector<uint8_t> layer_is_full;  // [n_layer], 1 = full_attention, 0 = window_attention
};

struct VisionEncoderConfig {
  int device = 0;
  VisionOffloadMode offload_mode = VisionOffloadMode::Auto;
  int explicit_vram_layers = -1;  // >= 0 overrides automatic layer count
  uint64_t vram_margin_bytes = 0; // Optional extra VRAM headroom to preserve (0 = auto WDDM margin)
  int max_soft_tokens = 0;        // Optional runtime override for Gemma 4 soft token budget / Muse max_image_tokens
  int max_soft_tokens_cap = 0;    // Optional hard upper bound (e.g. Gemma 4 single-chunk prefill `max_batch` ceiling)
};

struct VisionPlacementSummary {
  VisionOffloadMode effective_mode = VisionOffloadMode::Stream;
  int total_layers = 0;
  int vram_layers = 0;
  int ram_stream_layers = 0;
  uint64_t total_weight_bytes = 0;
  uint64_t vram_weight_bytes = 0;
  uint64_t ram_weight_bytes = 0;
  uint64_t pingpong_vram_bytes = 0;
  uint64_t scratch_vram_bytes = 0;
  uint64_t vram_free_before = 0;
  uint64_t vram_free_after = 0;
};

struct VisionEncodeResult {
  int grid_h = 0;
  int grid_w = 0;
  int num_patches = 0;
  int num_merged_tokens = 0;
  int text_hidden_size = 0;
  double preprocess_ms = 0.0;
  double encode_ms = 0.0;
  // [num_merged_tokens, text_hidden_size] FP32 embeddings (post perception_emb_norm)
  std::vector<float> embeds_f32;
};

// Returns true if `mf` is a supported vision mmproj GGUF (`muse_glimmer_vision` or `gemma4_vision`).
bool is_vision_mmproj_gguf(const vx::gguf::ModelFiles& mf);

class VisionEncoder {
 public:
  VisionEncoder(const vx::gguf::ModelFiles& mf, const VisionEncoderConfig& cfg = {});
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  const VisionSpec& spec() const;
  const VisionPlacementSummary& placement() const;

  // Encode an already-decoded RGB image into [num_merged_tokens, text_hidden_size] FP32 text embeddings.
  VisionEncodeResult encode_rgb(const RgbImage& img);

  // Convenience: load from file path, HTTP(S) URL (when allowed), or data:image/...;base64 URI and encode.
  VisionEncodeResult encode_source(std::string_view src,
                                   bool allow_local_files = true,
                                   bool allow_remote_urls = false);

  // Format a concise one-line placement summary for CLI / server logs.
  std::string format_summary() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace axd::vision
