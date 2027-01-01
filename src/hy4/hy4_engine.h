// SPDX-License-Identifier: MIT
#pragma once
// Hy4.1-flash (`hy_v4_flash`) Full-Stack Multi-Architecture Multi-GPU Inference Engine.
// Supports:
//   - All 5 GPU architectures: Volta sm_70, Turing sm_75, Ampere sm_80/86, Ada sm_89, Blackwell sm_120a
//   - All 3 weight formats: VTQ 1.0 GGUF (VTQ_T2..T5), FITQ 1.0 (.fitq), and standard GGUF (Q4_K/Q8_0/BF16)
//   - 0-VRAM Engram (Hy4EngramHostRuntime), iHC 4-stream, Hybrid Gated-MLA (12L DSA + 30L SWA-512),
//     LatentMoE (3072->1536->512E Top-16->1536->3072, clamped SwiGLU 10.0),
//     Multi-GPU Asymmetric TP+EP + 2-Tier GpuExpertPool RAM-Offload, and DFly2.1 (v1+v2) speculative decoding.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gguf/gguf.h"
#include "hy4/hy4_config.h"
#include "hy4/hy4_cpu_moe.h"
#include "hy4/hy4_dfly.h"
#include "hy4/hy4_engram.h"
#include "hy4/hy4_kernels.cuh"
#include "model/qwen4exp.h"

namespace vx::hy4 {

// Dense linear matrix stored on a GPU rank (supports Q8P_BLK32 or Q4_K).
struct DenseWeight {
  bool is_q4k = false;
  int rows = 0;
  int cols = 0;
  int8_t* q8_i8 = nullptr;
  __half* q8_s = nullptr;
  uint8_t* q4k = nullptr;
};

struct LayerRankWeights {
  bool is_swa = false;
  bool has_indexer = false;
  bool has_engram = false;
  bool is_dense_mlp = false;
  int h_start = 0;
  int h_local = 0;
  int ff_start = 0;
  int ff_local = 0;

  // iHC (replicated, tiny FP32)
  float* hc_attn_fn = nullptr;     // [8, 4*D]
  float* hc_attn_base = nullptr;   // [8]
  float* hc_attn_scale = nullptr;  // [2]
  float* hc_ffn_fn = nullptr;      // [8, 4*D]
  float* hc_ffn_base = nullptr;    // [8]
  float* hc_ffn_scale = nullptr;   // [2]

  // Engram GPU weights (at layers 1, 11, 21, 31)
  float* engram_lookup_norm = nullptr;  // [16, 96]
  DenseWeight engram_kv;                // [5*D, 1536]
  float* engram_kv_b = nullptr;         // [5, D]
  float* engram_gate = nullptr;         // [4, D]
  float* engram_pre_gamma = nullptr;    // [D]
  float* engram_hc_scale = nullptr;     // [4, D]

  // Hybrid Gated-MLA
  float* attn_norm = nullptr;        // [D]
  DenseWeight wq_a;                  // [1024, D]
  float* attn_q_a_norm = nullptr;    // [1024]
  DenseWeight wq_b;                  // [h_local*256, 1024]
  DenseWeight wkv_a_mqa;             // [576, D]
  float* attn_kv_a_norm = nullptr;   // [512]
  DenseWeight wk_b;                  // [h_local*512, 192]
  DenseWeight wv_b;                  // [h_local*256, 512]
  float* attn_sinks = nullptr;       // [h_local]
  DenseWeight wqkv_gate;             // [h_local*256, D]
  DenseWeight wo;                    // [D, h_local*256]
  float* attn_post_norm = nullptr;   // [D]

  // Compressed DSA Indexer (replicated on rank 0 / all ranks for DSA layers)
  DenseWeight idx_q_b;        // [16*128, 1024]
  DenseWeight idx_k;          // [128, D]
  float* idx_k_norm = nullptr;    // [128]
  float* idx_proj = nullptr;      // [16, D] F32
  float* idx_comp_v = nullptr;    // [128, 128] F32
  float* idx_comp_g = nullptr;    // [128, 128] F32
  float* idx_comp_ape = nullptr;  // [4, 128] F32
  float* idx_comp_norm = nullptr; // [128] F32

  // FFN / LatentMoE
  float* ffn_norm = nullptr;       // [D]
  float* ffn_post_norm = nullptr;  // [D]
  DenseWeight dense_gate;          // L0: [ff_local, D]
  DenseWeight dense_up;            // L0: [ff_local, D]
  DenseWeight dense_down;          // L0: [D, ff_local]

  float* moe_router = nullptr;     // [512, D] F32
  float* moe_bias = nullptr;       // [512] F32
  DenseWeight routed_down;         // [1536, D]
  DenseWeight routed_up;           // [D, 1536]
  DenseWeight shexp_gate;          // [ff_local, D]
  DenseWeight shexp_up;            // [ff_local, D]
  DenseWeight shexp_down;          // [D, ff_local]

  // Contiguous GPU-resident VTQ expert slab metadata for zero-sync GPU-grouped MoE
  uint8_t* exp_slab_base = nullptr;
  int exp_e0 = 0;
  int exp_cnt = 0;
  size_t exp_slab_bytes = 0;
  uint32_t exp_type = 0;
};

// Resident location of a routed expert (layer, expert_id) across ranks + host RAM!
struct ExpertPlacement {
  int owner_rank = -1;              // >= 0: statically resident on rank `owner_rank`; -1: host RAM cold!
  uint32_t ggml_type = 0;           // VTQ_T2..T5, Q8_0, Q4_K, etc.
  uint8_t* gpu_slab = nullptr;      // VTQ QP slab OR Q4_K [gate|up|down] slab
  int8_t* gpu_q8_i8 = nullptr;      // Q8P [gate|up|down] int8
  __half* gpu_q8_s = nullptr;       // Q8P [gate|up|down] scales
  const uint8_t* host_gate = nullptr;
  const uint8_t* host_up = nullptr;
  const uint8_t* host_down = nullptr;
};

struct LayerSlotKv {
  __half* kv_cache = nullptr;       // DSA: [max_ctx, 576] OR SWA: [ring_cap, 576]
  // DSA Indexer state (only allocated for 12 DSA layers on rank 0 or all ranks)
  float* idx_iv_ring = nullptr;     // [max_ctx, 128] (or small rolling buffer)
  float* idx_ig_ring = nullptr;     // [max_ctx, 128]
  __half* idx_pooled_k = nullptr;   // [max_ctx/4, 128]
  int pooled_groups = 0;
  // Captured DSA top-511 selection of the last committed position (for DFly2.1 layers [25,29,33,37,41])
  int32_t* last_sel_groups = nullptr;  // [511]
  int32_t last_n_sel = 0;
};

struct RankCtx {
  int rank = 0;
  int device = 0;
  int cc = 70;
  std::string gpu_name;
  cudaStream_t stream = nullptr;
  std::vector<void*> owned_allocs;

  std::vector<LayerRankWeights> layers;
  float* hc_head_fn = nullptr;     // [4, 4*D]
  float* hc_head_base = nullptr;   // [4]
  float* hc_head_scale = nullptr;  // [1]
  float* output_norm = nullptr;    // [D]
  uint16_t* output_bf16 = nullptr; // [V, D] BF16 (rank 0 full) or [V-V/2, D] (rank 1 TP-sharded greedy!)
  int output_v_offset = 0;         // 0 on rank 0, V/2 on rank 1
  int output_v_rows = 0;           // V on rank 0, V-V/2 on rank 1
  __half* output_f16 = nullptr;    // [V, D] FP16 (rank 0 only, sm_70 TC fast path)

  // Per-slot KV caches: kv[slot][layer]
  std::vector<std::vector<LayerSlotKv>> slot_kv;

  // Scratch buffers (sized for max_batch Mmax = 256)
  float* sc_h4 = nullptr;            // [Mmax, 4, D]
  float* sc_pre = nullptr;           // [Mmax, 4]
  float* sc_post = nullptr;          // [Mmax, 4]
  __half* sc_emb = nullptr;          // [Mmax, D]
  __half* sc_x = nullptr;            // [Mmax, D]
  __half* sc_qr = nullptr;           // [Mmax, 1024]
  __half* sc_q = nullptr;            // [Mmax, Hmax*256]
  __half* sc_q_nope = nullptr;       // [Mmax, Hmax*192]
  __half* sc_q_pe = nullptr;         // [Mmax, Hmax*64]
  __half* sc_q_abs = nullptr;        // [Mmax, Hmax*512]
  __half* sc_kv_raw = nullptr;       // [Mmax, 576]
  __half* sc_kv = nullptr;           // [Mmax, 576]
  __half* sc_o_lat = nullptr;        // [Mmax, Hmax*512]
  __half* sc_o = nullptr;            // [Mmax, Hmax*256]
  __half* sc_gate = nullptr;         // [Mmax, Hmax*256]
  __half* sc_sub = nullptr;          // [Mmax, D]
  float* sc_split_attn = nullptr;    // [Mmax, Hmax, 4, 514]
  __half* sc_idx_q = nullptr;        // [Mmax, 16, 128]
  __half* sc_idx_k = nullptr;        // [Mmax, 128]
  float* sc_idx_w = nullptr;         // [Mmax, 16]
  float* sc_idx_iv = nullptr;        // [Mmax, 128]
  float* sc_idx_ig = nullptr;        // [Mmax, 128]
  float* sc_idx_scores = nullptr;    // [Mmax, max_groups]
  int32_t* sc_sel_groups = nullptr;  // [Mmax, 511]
  int32_t* sc_n_sel = nullptr;       // [Mmax]
  float* sc_eng_raw = nullptr;       // [Mmax, 1536]
  float* sc_eng_raw_4[4] = {};       // 4 dedicated buffers for graph-capturable decode/verify
  float* sc_eng_valid = nullptr;     // [Mmax]
  __half* sc_eng_r = nullptr;        // [Mmax, 1536]
  __half* sc_eng_kv = nullptr;       // [Mmax, 5, D]
  __half* sc_ffn_g = nullptr;        // [Mmax, max(13824/W, 1536)]
  __half* sc_ffn_u = nullptr;        // [Mmax, max(13824/W, 1536)]
  float* sc_router_logits = nullptr; // [Mmax, 512]
  int32_t* sc_topk_idx = nullptr;    // [Mmax, 16]
  float* sc_topk_w = nullptr;        // [Mmax, 16]
  __half* sc_lat_in = nullptr;       // [Mmax, 1536]
  float* sc_lat_out = nullptr;       // [Mmax, 1536]
  __half* sc_lat_out16 = nullptr;    // [Mmax, 1536]
  __half* sc_exp_mid = nullptr;      // [Mmax * topk, 1536]
  int32_t* sc_exp_toks = nullptr;    // [Mmax * topk]
  float* sc_exp_wts = nullptr;       // [Mmax * topk]
  void* sc_lat_act128 = nullptr;     // [Mmax, lat/128] VtqAct128
  void* sc_mid_act128 = nullptr;     // [Mmax * topk, eff/128] VtqAct128
  int32_t* sc_exp_counts = nullptr;  // [512]
  int32_t* sc_exp_offsets = nullptr; // [513]
  int32_t* sc_tok_ids = nullptr;     // [Mmax]
  int32_t* sc_argmax_ids = nullptr;  // [max_ver]
  float* sc_argmax_vals = nullptr;   // [max_ver] (for 2x TP-sharded greedy lm_head merge!)
  int32_t* sc_verify_pair = nullptr; // [2]: {n_acc, bonus} for zero-D2H GPU temp verify (rank 0 only)
  int32_t* sc_draft_toks = nullptr;  // [16]: draft token IDs for GPU temp verify (rank 0 only)
  __half* tok_emb_f16 = nullptr;     // optional GPU-resident [V, D] FP16 embeddings
  __half* d_p2p_f16 = nullptr;       // [Mmax, D] GPU-direct NVLink/P2P staging
  float* d_p2p_f32 = nullptr;        // [Mmax, lat] GPU-direct NVLink/P2P staging
  void* d_ar2_stage = nullptr;       // [8 * 16 * D * 4B] rotating NVLink one-shot AR staging (M <= 16)
  uint32_t* d_ar2_flags = nullptr;   // [8] system-scope peer arrival flags
  uint32_t* d_ar2_seq = nullptr;     // [1] GPU-resident step counter (CUDA-Graph safe!)
  cudaEvent_t ev_ar = nullptr;
  cudaEvent_t ev_ar2 = nullptr;
  cudaEvent_t ev_fork = nullptr;
  cudaEvent_t ev_join = nullptr;
  cudaEvent_t ev_pre = nullptr;
  __half* sc_shexp_out = nullptr;    // [Mmax, D]
  __half* sc_final_h = nullptr;      // [Mmax, D] (rank 0 keeps last h_t for DFly2.1!)
  float* sc_logits = nullptr;        // [max_verify_rows, V] (rank 0 only!)
  int32_t* sc_pos = nullptr;         // [Mmax]
  float* sc_ihc_part = nullptr;      // [Mmax, 9, 8] multi-CTA split-K iHC partials
  float* sc_eng_raw_4_flat = nullptr; // [4, Mmax, 1536] contiguous pre-gathered Engram rows (sm_70 6-GPU path)
  float* sc_moe_inter_f32 = nullptr; // [sc_moe_inter_cap, 1536] batched VTQ prefill scratch
  int sc_moe_inter_cap = 0;
  kern::Hy4BatchedExpertTask* sc_moe_tasks = nullptr;  // [512] batched VTQ prefill task table
  kern::Hy4GpuMoeScratch moe_gpu_scr{};                // Zero-sync on-GPU grouped VTQ MoE (M <= 16)
  uint4* lamport_f16 = nullptr;                        // 128-bit P2P Lamport F16 staging
  uint4* lamport_f32 = nullptr;                        // 128-bit P2P Lamport F32 staging
  uint8_t* p2p_dma_buf[2] = {nullptr, nullptr};        // Double-buffered Hierarchical DMA AR staging
  uint8_t* p2p_pcie_buf = nullptr;                     // Dedicated Stage-1 PCIe fold buffer (ranks 0,1)
  size_t p2p_dma_bytes = 0;
  cudaEvent_t ev_ar_in = nullptr;
  cudaEvent_t ev_ar_rs = nullptr;
  cudaEvent_t ev_ar_ag = nullptr;
  cudaEvent_t ev_ar_bc = nullptr;
  int exp_begin = 0;
  int exp_end = 0;
  std::vector<uint8_t*> layer_exp_pool;                // [n_layers] contiguous slab base on this rank
  int32_t* sc_idx_meta = nullptr;                      // [2] device [g_begin, g_end] for graph-safe DSA indexer
  int32_t* sc_prefill_cnt = nullptr;                   // [512] on-GPU prefill MoE bucket counts
  int32_t* sc_prefill_cur = nullptr;                   // [512] on-GPU prefill MoE bucket write cursors
  __half* output_shard_f16 = nullptr;                  // [v_local, D] FP16 sharded lm_head (rank 0 aliases output_f16)
  float* sc_logits_shard = nullptr;                    // [max_ver, v_local] FP32 sharded logits (rank 0 aliases sc_logits)
  int v_begin = 0;
  int v_local = 0;
  float* sc_argmax_val = nullptr;                      // [16] device per-row max logit on this rank
  int32_t* sc_argmax_idx = nullptr;                    // [16] device per-row global argmax id on this rank
  float* h_argmax_val = nullptr;                       // [16] pinned host max logit
  int32_t* h_argmax_idx = nullptr;                     // [16] pinned host global argmax id

  void* gpu_alloc(size_t bytes);
};

struct Hy4EngineStats {
  uint64_t total_experts = 0;
  uint64_t gpu_hot_experts = 0;
  uint64_t cpu_cold_experts = 0;
  uint64_t prefill_tokens = 0;
  uint64_t decode_tokens = 0;
  uint64_t draft_proposed = 0;
  uint64_t draft_accepted = 0;
  double expert_residency() const {
    return total_experts > 0 ? static_cast<double>(gpu_hot_experts) / static_cast<double>(total_experts) : 1.0;
  }
};

class Hy4Engine {
 public:
  Hy4Engine() = default;
  ~Hy4Engine();

  Hy4Engine(const Hy4Engine&) = delete;
  Hy4Engine& operator=(const Hy4Engine&) = delete;

  bool load(const gguf::ModelFiles& mf,
            const model::ModelBinding& mb,
            const Hy4EngineConfig& cfg,
            std::string* err_out = nullptr);
  void unload();

  bool is_loaded() const { return loaded_; }
  const Hy4EngineConfig& config() const { return cfg_; }
  const Hy4EngineStats& stats() const { return stats_; }
  int vocab_size() const { return vocab_size_; }
  int hidden_size() const { return hidden_size_; }
  int world_size() const { return static_cast<int>(ranks_.size()); }
  bool has_dfly() const { return dfly_.is_loaded(); }
  bool has_engram() const { return engram_.initialized; }
  Hy4DflyDrafter& dfly() { return dfly_; }
  const Hy4DflyDrafter& dfly() const { return dfly_; }

  // Slot lifecycle
  int open_slot();
  void close_slot(int slot);
  void reset_slot(int slot);
  int slot_pos(int slot) const;
  void rollback_slot(int slot, int new_pos);

  // Forward pass over `tokens` starting at slot's current `pos`.
  // - If `all_row_logits == false`: writes ONLY the last token's FP32 logits `[V]` into `out_logits_host` (prefill/step).
  // - If `all_row_logits == true`: writes ALL `M * V` FP32 logits into `out_logits_host` AND leaves them in `logits_dev()`.
  bool forward(int slot,
               const std::vector<int32_t>& tokens,
               std::vector<float>* out_logits_host,
               bool all_row_logits = false,
               std::string* err_out = nullptr);

  // Fast zero-D2H greedy forward: computes argmax on GPU and copies only n_out int32 token IDs!
  bool forward_greedy(int slot,
                      const std::vector<int32_t>& tokens,
                      std::vector<int32_t>* out_argmax_ids,
                      bool all_row_logits = false,
                      std::string* err_out = nullptr);

  // Fast zero-D2H GPU lossless temperature/top-p sampling & Leviathan/Chen verification (T > 0, CUDA-Graph safe!).
  // If rare >512-cand flat dist occurs, sets out_need_host_fallback=true (caller reads last_logits_dev() without re-running).
  bool forward_verify_temp(int slot,
                           const std::vector<int32_t>& tokens,
                           const float* draft_logits_dev,
                           const int32_t* draft_toks,
                           int K,
                           float temperature, float top_p, float min_p, int top_k,
                           uint64_t seed, int32_t start_pos,
                           int& out_n_acc, int32_t& out_bonus, bool& out_need_host_fallback,
                           std::string* err_out = nullptr);

  bool supports_gpu_temp_verify() const { return !sharded_lm_head_ok_ && !ranks_.empty() && ranks_[0]->sc_verify_pair != nullptr; }
  // After a speculative verify forward (all_row_logits=true) where row `row_idx` (in 0..M-1)
  // at position `row_pos` is the last accepted token, promote its h_t & DSA selections for the next DFly propose!
  void select_verify_row(int slot, int row_idx, int row_pos);

  // DFly2.1 target handles for proposing after a forward pass on `slot`!
  DflyTargetHandles make_dfly_handles(int slot) const;
  const __half* last_h_t_dev(int slot) const {
    if (ranks_.empty() || slot < 0 || slot >= static_cast<int>(slot_last_h_t_dev_.size())) return nullptr;
    return slot_last_h_t_dev_[static_cast<size_t>(slot)];
  }
  const float* last_logits_dev() const { return ranks_.empty() ? nullptr : ranks_[0]->sc_logits; }
  cudaStream_t primary_stream() const { return ranks_.empty() ? nullptr : ranks_[0]->stream; }

  // Fetch one token embedding row [D] into FP16 buffer (used by engine + DFly2.1).
  void fetch_token_emb_f16(int32_t tok_id, __half* dst_f16) const;

 private:
  bool loaded_ = false;
  Hy4EngineConfig cfg_{};
  Hy4EngineStats stats_{};
  int vocab_size_ = Hy4Constants::kVocab;
  int hidden_size_ = Hy4Constants::kDim;
  int n_layers_ = Hy4Constants::kNumLayers;
  int max_ctx_ = 8192;
  int max_slots_ = 2;
  int max_batch_ = 256;
  int swa_ring_cap_ = 512;

  std::vector<std::unique_ptr<RankCtx>> ranks_;
  std::vector<int> slot_positions_;
  std::vector<bool> slot_in_use_;

  // Host token embedding view (zero VRAM!)
  const uint8_t* tok_emb_raw_ = nullptr;
  uint32_t tok_emb_type_ = 0;
  size_t tok_emb_row_bytes_ = 0;
  std::vector<uint8_t> tok_emb_owned_;  // used if loaded from FITQ

  // Expert placement table: [layer][expert_id]
  std::vector<std::vector<ExpertPlacement>> experts_;
  // Host-owned pre-swizzled VTQ slabs for cold experts (aligned for AVX2!)
  std::vector<std::vector<uint8_t>> cold_vtq_slabs_;

  // 0-VRAM Engram + DFly2.1
  Hy4EngramHostRuntime engram_;
  Hy4DflyDrafter dfly_;

  // Host staging buffers for multi-GPU AllReduce & CPU/GPU expert/Engram exchange
  bool all_experts_vtq_resident_ = false;
  bool p2p_enabled_ = false;
  bool cuda_graphs_enabled_ = true;
  struct GraphKey {
    int slot = 0;
    int M = 0;
    int idx_bucket = 0;
    bool compute_logits = false;
    bool all_row_logits = false;
    bool greedy = false;
    bool operator<(const GraphKey& o) const {
      if (slot != o.slot) return slot < o.slot;
      if (M != o.M) return M < o.M;
      if (idx_bucket != o.idx_bucket) return idx_bucket < o.idx_bucket;
      if (compute_logits != o.compute_logits) return compute_logits < o.compute_logits;
      if (all_row_logits != o.all_row_logits) return all_row_logits < o.all_row_logits;
      return greedy < o.greedy;
    }
  };
  struct GraphExecPair {
    cudaGraphExec_t exec[2] = {nullptr, nullptr};
    bool dual = false;
  };
  std::map<GraphKey, GraphExecPair> graph_cache_;
  void clear_graph_cache();
  void emit_model_body_gpu(int slot, int M, int idx_max_groups, bool use_pos_pool,
                           int start_pos, bool compute_logits, bool all_row_logits,
                           bool greedy_argmax, bool use_preloaded_eng4, int only_rank = -1);
  float* h_eng_raw_pinned_[4] = {};
  float* h_eng_valid_pinned_ = nullptr;
  std::vector<float> h_allreduce_buf_;
  std::vector<uint16_t> h_ar_f16_;
  std::vector<int32_t> h_pos_;
  std::vector<__half> h_emb_stage_;
  std::vector<int32_t> h_topk_idx_;
  std::vector<float> h_topk_w_;
  std::vector<float> h_lat_in_;
  std::vector<uint16_t> h_lat_in16_;
  std::vector<float> h_lat_cold_out_;
  std::vector<int64_t> h_eng_ids_;
  std::vector<float> h_eng_raw_;
  std::vector<float> h_eng_valid_;
  std::vector<int32_t> h_flat_exp_toks_;
  std::vector<float> h_flat_exp_wts_;
  std::vector<__half*> slot_last_h_t_dev_;  // [max_slots_], each [D] on rank 0 (owned by ranks_[0]->owned_allocs)
  int32_t* verify_sel_groups_[5] = {};      // [max_verify_rows, 511] on rank 0 for DFly target layers

  // P2P Lamport AllReduce + Zero-Sync MoE + Pinned Host Staging state
  bool p2p_all_ok_ = false;
  kern::Hy4PeerBufs peer_lamport_f16_{};
  kern::Hy4PeerBufs peer_lamport_f32_{};
  uint64_t lamport_seq_f16_ = 0;
  uint64_t lamport_seq_f32_ = 0;
  size_t exp_slab_bytes_ = 0;
  uint32_t exp_ggml_type_ = 0;
  bool exp_is_vtq_ = false;
  bool all_ranks_have_router_ = false;
  std::vector<void*> pinned_host_allocs_;
  __half* h_emb_pin_ = nullptr;
  int32_t* h_pos_pin_ = nullptr;
  float* h_eng_valid_pin_ = nullptr;
  float* h_eng_raw_4_pin_ = nullptr;
  int32_t* h_flat_exp_toks_pin_ = nullptr;
  float* h_flat_exp_wts_pin_ = nullptr;
  kern::Hy4BatchedExpertTask* h_moe_tasks_pin_ = nullptr;
  int32_t* h_idx_meta_pin_ = nullptr;
  int max_idx_groups_ = 0;
  int first_dsa_layer_ = -1;
  bool sharded_lm_head_ok_ = false;

  // Persistent W-1 rank worker pool (main thread runs rank 0; <1 us wakeup!)
  std::vector<std::thread> rank_workers_;
  const std::function<void(int)>* rank_fn_ = nullptr;
  std::atomic<uint64_t> rank_gen_{0};
  std::atomic<int> rank_done_{0};
  std::atomic<bool> rank_stop_{false};
  std::atomic<int> rank_sleeping_{0};
  std::mutex rank_mu_;
  std::condition_variable rank_cv_;
  void start_rank_workers();
  void stop_rank_workers();
  void run_parallel_ranks(const std::function<void(int)>& fn);

  // Per-rank CUDA Graph cache for small-M (M<=16: RAW M=1 & DFly2.1 M=8!)
  struct GraphCacheEntry {
    int state = 0;  // 0=unseen(warmup), 1=warmed(capture), 2=ready(replay), -1=disabled
    std::vector<cudaGraphExec_t> execs;
  };
  std::unordered_map<uint64_t, GraphCacheEntry> v100_graph_cache_;
  void destroy_graph_cache();
  void enqueue_rank_forward_small_m(int r, int slot, int M, bool compute_logits, bool all_row_logits);

  void* alloc_pinned(size_t bytes);

  bool load_dense_weight(RankCtx& rk, const gguf::ModelFiles& mf, const std::string& name,
                         int row_start, int row_count, int col_start, int col_count,
                         DenseWeight& dst, bool required, std::string* err_out, bool force_q8p = false);
  float* load_f32_slice(RankCtx& rk, const gguf::ModelFiles& mf, const std::string& name,
                        size_t elem_offset, size_t elem_count, bool required, std::string* err_out);
  bool forward_chunk(int slot, const int32_t* toks, int M, int start_pos,
                     bool compute_logits, bool all_row_logits, std::vector<float>* out_logits_host,
                     std::vector<int32_t>* out_argmax_host = nullptr);
  uint64_t dma_ar_slot_ = 0;
  void allreduce_f16_inplace(std::vector<__half*>& rank_bufs, int elems);
  void allreduce_f32_inplace(std::vector<float*>& rank_bufs, int elems);
  void allreduce_dual_f32_f16_inplace(std::vector<float*>& bufs_f32, int elems_f32,
                                      std::vector<__half*>& bufs_f16, int elems_f16);
  void allreduce_hier_dma(std::vector<void*>& bufs, int elems, bool is_f32);
};

}  // namespace vx::hy4
