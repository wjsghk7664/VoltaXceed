#pragma once
// Raw in-memory model weights representation (populated either from a GGUF file or a synthetic generator)
// + Golden CPU FP32 Reference Forward Engine for bit-accuracy & speculative invariance verification.
#include <cstdint>
#include <string>
#include <vector>

#include "dense/model/dense_model.h"

namespace axd::ref {

struct RawTensor {
  uint32_t type = 0;
  int nrows = 0;
  int ncols = 0;
  float scale2 = 1.0f;       // ModelOpt NVFP4 per-tensor global scale (`<name>.scale2`)
  float input_scale = 0.0f;  // Optional QAT activation scale (`<name>.input_scale`)
  const uint8_t* data = nullptr;
  std::vector<uint8_t> owned;

  const uint8_t* ptr() const { return data ? data : owned.data(); }
  size_t row_bytes() const;
};

struct RawLayerWeights {
  std::vector<float> attn_norm;
  std::vector<float> attn_norm_bias;
  RawTensor wq, wk, wv, wgate, wo;
  std::vector<float> bq, bk, bv, bo;
  std::vector<float> q_norm, k_norm;
  std::vector<float> post_attn_norm;
  std::vector<float> ffn_norm;
  std::vector<float> ffn_norm_bias;
  RawTensor ffn_gate, ffn_up, ffn_down;
  std::vector<float> b_ffn_gate, b_ffn_up, b_ffn_down;
  std::vector<float> post_ffn_norm;
  float layer_scalar = 1.0f;
  bool has_layer_scalar = false;
  // Gemma 4 E2B / E4B Per-Layer Embeddings (PLE) layer weights:
  RawTensor ple_gate;              // [ple_dim, n_embd]
  RawTensor ple_proj;              // [n_embd, ple_dim]
  std::vector<float> ple_post_norm; // [n_embd]
};

struct RawDenseWeights {
  model::DenseModelSpec spec;
  RawTensor token_embd;
  std::vector<float> output_norm;
  std::vector<float> output_norm_bias;
  RawTensor output_head;
  // Gemma 4 E2B / E4B Per-Layer Embeddings (PLE) global weights:
  RawTensor ple_table;             // [n_vocab, n_layer * ple_dim]
  RawTensor ple_model_proj;        // [n_layer * ple_dim, n_embd]
  std::vector<float> ple_proj_norm; // [ple_dim]
  std::vector<float> rope_freqs;    // Optional per-frequency-pair divisors from standard GGUF `rope_freqs.weight`
  std::vector<RawLayerWeights> layers;
};

RawDenseWeights load_raw_weights_from_gguf(const vx::gguf::ModelFiles& mf, const model::BoundDenseModel& bm);

RawDenseWeights make_synthetic_gemma4_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                           uint32_t fitq_type, int swa_window = 8, bool use_gpu_encoder = true);

RawDenseWeights make_synthetic_muse_glimmer_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                                 uint32_t fitq_type, int swa_window = 8, bool use_gpu_encoder = true);

// Golden single-token FP32 CPU reference runner with exact KV cache (supports Muse Glimmer & Gemma 4).
class GoldenCpuReference {
 public:
  explicit GoldenCpuReference(const RawDenseWeights& weights, int max_seq = 512, bool kv_int8 = false);

  void reset();
  int seq_len() const { return seq_len_; }

  void forward_token(int32_t token_id, float* logits_out);

 private:
  const RawDenseWeights& w_;
  int max_seq_ = 512;
  int seq_len_ = 0;
  bool kv_int8_ = false;
  std::vector<std::vector<float>> k_hist_;
  std::vector<std::vector<float>> v_hist_;
};

}  // namespace axd::ref
