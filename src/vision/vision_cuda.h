#pragma once
// CUDA backend hook for Qwen4 / Qwen3-VL ViT vision encoding.
// Declared host-only so vxhost has zero dependency on CUDA; vxcuda registers the implementation.
#include <cstdint>
#include <string>
#include <vector>

namespace vx::vision {

enum class VisionArch : uint8_t {
  Qwen4VL = 0,
  Gemma4 = 1,
  Mistral5 = 2,
};

// Host storage format for linear vision weights (FP16 default for small ViTs; Int8Row -52% / Q4_0 -72% for 30L Pixtral).
enum class VisionWeightQuant : uint8_t {
  FP16 = 0,
  Int8Row = 1,  // offset-128 uint8 [M, K] + FP32 scale [M]: w[r,c] = s[r] * (float(u8[r,c]) - 128.0f)
  Q4_0 = 2,     // GGML Q4_0 blocks (18 bytes per 32 weights: f16 scale + 16 packed nibbles)
};

struct VisionLayerWeights {
  VisionWeightQuant weight_quant = VisionWeightQuant::FP16;
  // Compact FP16 row-major linear weights [out, in] + FP32 biases/norms (used when weight_quant == FP16).
  std::vector<uint16_t> qkv_w;   // [3*H, H]
  std::vector<float> qkv_b;      // [3*H] (Qwen4VL only)
  std::vector<uint16_t> out_w;   // [H, H]
  std::vector<float> out_b;      // [H] (Qwen4VL only)
  std::vector<float> ln1_w;      // [H] (Qwen4VL: ln1_w; Gemma4: input_norm; Mistral5: attention_norm)
  std::vector<float> ln1_b;      // [H] (Qwen4VL only)
  std::vector<float> ln2_w;      // [H] (Qwen4VL: ln2_w; Gemma4: pre_ffn_norm; Mistral5: ffn_norm)
  std::vector<float> ln2_b;      // [H] (Qwen4VL only)
  std::vector<uint16_t> up_w;    // [FF, H] (Qwen4VL) or [2*FF, H] fused [gate; up] (Gemma4 / Mistral5)
  std::vector<float> up_b;       // [FF] (Qwen4VL only)
  std::vector<uint16_t> dn_w;    // [H, FF]
  std::vector<float> dn_b;       // [H] (Qwen4VL only)
  // Compact quantized linear weights (used when weight_quant == Int8Row or Q4_0).
  std::vector<uint8_t> qkv_q;
  std::vector<float> qkv_s;      // [3*H] for Int8Row; empty for Q4_0
  std::vector<uint8_t> out_q;
  std::vector<float> out_s;      // [H] for Int8Row
  std::vector<uint8_t> up_q;     // [2*FF, H] fused [w1(gate); w3(up)]
  std::vector<float> up_s;       // [2*FF] for Int8Row
  std::vector<uint8_t> dn_q;     // [H, FF]
  std::vector<float> dn_s;       // [H] for Int8Row
  // Gemma 4 Vision extra RMSNorm weights (empty on Qwen4VL / Mistral5)
  std::vector<float> post_attn_norm_w;  // [H]
  std::vector<float> post_ffn_norm_w;   // [H]
  std::vector<float> q_norm_w;          // [d_head]
  std::vector<float> k_norm_w;          // [d_head]
};

struct VisionCudaRequest {
  VisionArch vision_arch = VisionArch::Qwen4VL;
  VisionWeightQuant weight_quant = VisionWeightQuant::FP16;
  int device = 0;
  int n_patches = 0;
  int n_merged = 0;
  int grid_h = 0;      // Gemma 4 / Mistral 5 patch grid height
  int grid_w = 0;      // Gemma 4 / Mistral 5 patch grid width
  int pool_k = 3;      // Gemma 4 spatial pooling kernel size / Mistral 5 spatial_merge_size
  int n_layer = 0;
  int hidden = 0;      // 1152 (Qwen4/Gemma4) or 2048 (Mistral5)
  int n_head = 0;      // 16
  int d_head = 0;      // 72 or 128
  int inter = 0;       // 4304 or 6144
  int merge_dim = 0;   // 4608 (= hidden * merge_size^2) for Qwen4VL; 8192 for Mistral5
  int out_dim = 0;     // 2048 (Qwen4), 2816 (Gemma 4 26B-A4B), 3072 (NemoChonk-Nano), 5632 (Flash)
  int patch_dim = 0;   // 768 (= 3 * 16 * 16) or 588 (= 3 * 14 * 14)
  float ln_eps = 1e-6f;
  bool use_gelu_tanh = true;

  // Inputs (host pointers):
  const float* patches = nullptr;      // [n_patches, patch_dim] FP32
  const float* pos_emb = nullptr;      // [n_patches, hidden] FP32 (nullptr on Mistral5)
  const float* rope_cos = nullptr;     // Qwen4VL/Mistral5: [n_patches, d_head/2]; Gemma4: [n_patches, d_head]
  const float* rope_sin = nullptr;     // Qwen4VL/Mistral5: [n_patches, d_head/2]; Gemma4: [n_patches, d_head]

  // Weights (host pointers):
  const uint16_t* patch_w = nullptr;   // [hidden, patch_dim] FP16 (W0 + W1 for still images)
  const float* patch_b = nullptr;      // [hidden] FP32 (optional on Gemma 4 / Mistral 5)
  const float* pre_ln_w = nullptr;     // Mistral 5 `vision_encoder.ln_pre.weight` [hidden] FP32
  const VisionLayerWeights* layers = nullptr;  // [n_layer]
  const float* post_ln_w = nullptr;    // Qwen4VL post_ln / Mistral5 pre_mm_projector_norm [hidden] FP32 (optional)
  const float* post_ln_b = nullptr;    // Qwen4VL post_ln bias [hidden] FP32 (optional)
  // Mistral 5 spatial patch merger (`patch_merger.merging_layer.weight` [hidden, merge_dim])
  const uint16_t* mm_merger_w = nullptr;
  const uint8_t* mm_merger_q = nullptr;
  const float* mm_merger_s = nullptr;
  // Qwen4VL: mm0 [merge_dim, merge_dim], mm2 [out_dim, merge_dim]
  // Gemma4:  mm2 [out_dim, hidden]
  // Mistral5: mm0 = w_in [out_dim, hidden], mm2 = w_out [out_dim, out_dim]
  const uint16_t* mm0_w = nullptr;
  const uint8_t* mm0_q = nullptr;
  const float* mm0_s = nullptr;
  const float* mm0_b = nullptr;
  const uint16_t* mm2_w = nullptr;
  const uint8_t* mm2_q = nullptr;
  const float* mm2_s = nullptr;
  const float* mm2_b = nullptr;
  const float* std_bias = nullptr;     // Gemma 4 optional [hidden] FP32
  const float* std_scale = nullptr;    // Gemma 4 optional [hidden] FP32

  // Output (host buffer pre-allocated to [n_merged * out_dim] FP32):
  float* out_embeds = nullptr;
};

using CudaVisionForwardFn = bool (*)(const VisionCudaRequest& req, std::string* err_out);

// Registered by vxcuda (vision_cuda.cu). Returns true if CUDA executed the forward pass;
// returns false (populating err_out) if CUDA is unavailable or VRAM is exhausted so the caller
// can cleanly fall back to multi-threaded CPU FP32 without crashing.
void register_cuda_vision_forward(CudaVisionForwardFn fn);
CudaVisionForwardFn get_cuda_vision_forward();

#ifdef VX_HAVE_CUDA
// Implemented in src/vision/vision_cuda.cu (vxcuda). Calling this guarantees MSVC/LD pulls in vision_cuda.cu.obj.
void init_cuda_vision_backend();
// Returns true iff at least one CUDA device is present in the runtime environment.
bool cuda_vision_has_device();
#endif

}  // namespace vx::vision
