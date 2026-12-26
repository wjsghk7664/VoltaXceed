// SPDX-License-Identifier: MIT
#pragma once
// Hy4.1-flash DFly2.1 5-Layer Speculative Drafter (Schema v1 + Schema v2).
// Reuses target `token_embd` (host/GPU), `output.weight` (BF16), compressed MLA `K_cache`,
// and captured DSA top-511 group selections from target layers [25, 29, 33, 37, 41].
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "hy4/hy4_config.h"

namespace vx::hy4 {

struct Q8PWeight {
  int8_t* i8 = nullptr;
  __half* scales = nullptr;
  int rows = 0;
  int cols = 0;
};

struct DflyLayerWeights {
  float* attn_norm = nullptr;        // [3072]
  Q8PWeight wq_a;                    // [1024, 3072]
  float* attn_q_a_norm = nullptr;    // [1024]
  Q8PWeight wq_b;                    // [32*256, 1024]
  Q8PWeight wkv_a_mqa;               // [576, 3072]
  float* attn_kv_a_norm = nullptr;   // [512]
  Q8PWeight wk_b;                    // [32*512, 192] (batched [32, 512, 192])
  Q8PWeight wv_b;                    // [32*256, 512] (batched [32, 256, 512])
  float* attn_sinks = nullptr;       // [32]
  Q8PWeight wqkv_gate;               // [8192, 3072]
  Q8PWeight wo;                      // [3072, 8192]
  float* attn_post_norm = nullptr;   // [3072]
  float* ffn_norm = nullptr;         // [3072]
  Q8PWeight ffn_gate;                // [9216, 3072]
  Q8PWeight ffn_up;                  // [9216, 3072]
  Q8PWeight ffn_down;                // [3072, 9216]
};

struct DflyConfig {
  int schema_version = 2;
  int block_size = 8;
  int n_layer = 5;
  int hidden_size = 3072;
  int ffn_dim = 9216;
  int n_heads = 32;
  int q_lora_rank = 1024;
  int kv_lora_rank = 512;
  int qk_nope = 192;
  int qk_rope = 64;
  int v_dim = 256;
  int mask_token_id = 120009;
  float rope_theta = 10000000.0f;
  float rms_norm_eps = 1e-5f;
  bool causal = true;
  bool has_confidence_head = true;
  bool confidence_head_with_lc = true;
  bool enable_logit_correction = true;
  int logit_correction_length = 3072;
  int logit_correction_rank = 128;
  int logit_correction_num_slots = 7;
  bool sample_from_anchor = true;
  bool fuse012 = true;
  int target_kv_layers[5] = {25, 29, 33, 37, 41};
  int target_index_layers[5] = {25, 29, 33, 37, 41};
};

// Target-side read-only handles passed into each DFly2.1 propose call (zero extra copies!).
struct DflyTargetHandles {
  const uint16_t* target_output_bf16 = nullptr;   // [V, 3072] BF16 on GPU 0
  const __half* target_tok_emb_f16 = nullptr;     // optional GPU-resident [V, 3072] FP16 token embeddings on GPU 0
  const __half* target_output_f16 = nullptr;      // [V, 3072] FP16 on GPU 0 (sm_70 TC fast path)
  int vocab_size = 120832;
  // Function callback to fetch 1 token embedding row [3072] FP16 into dst_host_f16
  void (*fetch_token_emb_f16)(void* ctx, int32_t tok_id, __half* dst_host_f16) = nullptr;
  void* fetch_ctx = nullptr;
  // Target compressed MLA K caches for the 5 target layers (each [max_ctx, 576] FP16 on GPU 0)
  const __half* target_kv_caches[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  // Captured DSA prior group indices for the anchor's preceding token on the 5 target layers
  const int32_t* target_sel_groups[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  int32_t target_n_sel[5] = {0, 0, 0, 0, 0};
  int32_t target_prev_pos = 0;  // last committed context position in target KV cache
};

struct DflyProposal {
  std::vector<int32_t> tokens;        // K drafted token IDs
  std::vector<float> confidences;     // per-slot confidence in [0, 1]
  // Device pointer to K * vocab_size FP32 draft logits (valid until next propose(), for lossless dsampler!)
  const float* draft_logits_dev = nullptr;
};

class Hy4DflyDrafter {
 public:
  Hy4DflyDrafter() = default;
  ~Hy4DflyDrafter();

  Hy4DflyDrafter(const Hy4DflyDrafter&) = delete;
  Hy4DflyDrafter& operator=(const Hy4DflyDrafter&) = delete;

  bool load(const std::string& gguf_path, int device, int cc, std::string* err_out = nullptr);
  void unload();
  bool is_loaded() const { return loaded_; }
  const DflyConfig& config() const { return cfg_; }

  // Run 5-layer DFly2.1 draft proposal starting from `anchor_tok` at position `anchor_pos`
  // with target's post-output_norm hidden state `h_t_dev` [3072] FP16 on GPU `device_`.
  // If temperature <= 0: greedy argmax; else samples from softmax(logits / temp) using rng_state.
  bool propose(int32_t anchor_tok,
               int32_t anchor_pos,
               const __half* h_t_dev,
               const DflyTargetHandles& target,
               int max_draft_k,
               float temperature,
               float top_p,
               float conf_threshold,
               uint64_t& rng_state,
               DflyProposal& out,
               cudaStream_t stream);

 private:
  bool loaded_ = false;
  int device_ = 0;
  int cc_ = 70;
  DflyConfig cfg_{};
  std::vector<void*> owned_allocs_;

  DflyLayerWeights layers_[5]{};
  float* output_norm_ = nullptr;        // [3072]

  // Input fusion weights
  float* fusion_enorm_ = nullptr;       // [3072]
  float* fusion_hnorm_ = nullptr;       // [3072]
  Q8PWeight fusion_eh_;                 // [3072, 6144]
  float* fusion_gate0_ = nullptr;       // [3072]
  float* fusion_gate1_ = nullptr;       // [3072] (schema v2 fuse012)
  float* fusion_gate2_ = nullptr;       // [3072] (schema v2 fuse012)

  // Serial correction head (schema v1 hidden correction OR schema v2 rank-128 logit correction)
  float* corr_hnorm_ = nullptr;         // [3072]
  float* corr_enorm_ = nullptr;         // [3072]
  Q8PWeight corr_gate_;                 // [corr_len, 6144]
  Q8PWeight corr_up_;                   // [corr_len, 6144]
  Q8PWeight corr_down_;                 // [128 or 3072, corr_len]
  Q8PWeight corr_out_;                  // [V, 128] (schema v2 only)
  float* corr_slot_scale_ = nullptr;    // [7] (schema v2 only)
  std::vector<float> h_slot_scale_;

  // Confidence head
  float* conf_w_ = nullptr;             // [3200] (v2) or [3072] (v1)
  float* conf_b_ = nullptr;             // [1]

  // Scratch buffers (allocated once at load for W <= 8)
  __half* sc_emb_ = nullptr;            // [8, 3072]
  __half* sc_x_ = nullptr;              // [8, 3072]
  __half* sc_u_ = nullptr;              // [8, 3072]
  __half* sc_qr_ = nullptr;             // [8, 1024]
  __half* sc_q_ = nullptr;              // [8, 32, 256]
  __half* sc_q_nope_ = nullptr;         // [8, 32, 192]
  __half* sc_q_pe_ = nullptr;           // [8, 32, 64]
  __half* sc_q_abs_ = nullptr;          // [8, 32, 512]
  __half* sc_kv_raw_ = nullptr;         // [8, 576]
  __half* sc_k_blk_ = nullptr;          // [8, 576]
  __half* sc_o_lat_ = nullptr;          // [8, 32, 512]
  __half* sc_o_ = nullptr;              // [8, 32, 256]
  __half* sc_gate_ = nullptr;           // [8, 8192]
  __half* sc_attn_ = nullptr;           // [8, 3072]
  __half* sc_ffn_g_ = nullptr;          // [8, 9216]
  __half* sc_ffn_u_ = nullptr;          // [8, 9216]
  __half* sc_hd_ = nullptr;             // [8, 3072]
  __half* sc_fusion_in_ = nullptr;      // [6144]
  __half* sc_eh_out_ = nullptr;         // [3072]
  __half* sc_corr_in_ = nullptr;        // [6144]
  __half* sc_corr_g_ = nullptr;         // [3072]
  __half* sc_corr_u_ = nullptr;         // [3072]
  __half* sc_corr_z_ = nullptr;         // [3072] (128 for v2, 3072 for v1)
  __half* sc_e_prev_ = nullptr;         // [3072]
  float* sc_base_logits_ = nullptr;     // [7, V]
  float* sc_corr_logits_ = nullptr;     // [V]
  float* sc_final_logits_ = nullptr;    // [7, V]
  float* sc_conf_prob_ = nullptr;       // [1]
  int32_t* sc_pos_dev_ = nullptr;       // [8]
  int32_t* sc_ids_dev_ = nullptr;       // [8]
  int32_t* sc_argmax_dev_ = nullptr;    // [8] (all K slots for zero-sync greedy & GPU-temp loops!)
  int32_t* sc_dfly_meta_ = nullptr;     // [8]: [target_prev_pos, target_n_sel[0..4]] for CUDA-Graph capture!
  void* sc_samp_params_ = nullptr;      // GpuSampleParams for CUDA-Graph T>0 sampling!
  float* sc_argmax_blk_v_ = nullptr;
  int32_t* sc_argmax_blk_i_ = nullptr;
  std::vector<__half> h_emb_stage_;
  std::vector<float> h_logits_stage_;
  struct DflyGraphKey {
    int K = 0;
    bool sample_mode = false;
    const __half* h_t = nullptr;
    const __half* kv0 = nullptr;
    const int32_t* sel0 = nullptr;
    bool operator<(const DflyGraphKey& o) const {
      if (K != o.K) return K < o.K;
      if (sample_mode != o.sample_mode) return sample_mode < o.sample_mode;
      if (h_t != o.h_t) return h_t < o.h_t;
      if (kv0 != o.kv0) return kv0 < o.kv0;
      return sel0 < o.sel0;
    }
  };
  std::map<DflyGraphKey, cudaGraphExec_t> dfly_graph_cache_;
  bool dfly_graphs_enabled_ = true;
  __half* h_emb_pin_ = nullptr;
  int32_t* h_pos_pin_ = nullptr;
  int32_t* h_meta_pin_ = nullptr;
  int32_t* h_next_tok_pin_ = nullptr;
  float* h_conf_pin_ = nullptr;
  std::vector<void*> pinned_allocs_;
  cudaGraphExec_t backbone_graph_exec_ = nullptr;
  const __half* graph_ht_key_ = nullptr;
  const __half* graph_kv0_key_ = nullptr;
  const int32_t* graph_sel0_key_ = nullptr;
  int graph_w_key_ = 0;
  int graph_soff_key_ = -1;
  int graph_v_key_ = 0;
  int graph_state_ = 0;

  void* gpu_alloc(size_t bytes);
};

}  // namespace vx::hy4
