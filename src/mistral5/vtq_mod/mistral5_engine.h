#pragma once
// Volta sm_70 native execution engine and serving backend for Mistral 5 / NemoChonk
// (GGUF general.architecture = "mistral5" + optional sidecar "mistral5_mtp").
//
// Host-only header (no CUDA runtime includes) so both CUDA and host-only translation units
// can include it cleanly on Linux (GCC/Clang) and Windows (MSVC).
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/kv_mode.h"
#include "lora/lora.h"
#include "mistral5/mistral5_engine.h"

namespace vx::gguf {
class ModelFiles;
}
namespace vx::model {
struct ModelBinding;
}
namespace vx::serve {
class Backend;
}

namespace vx::mistral5::vtq_mod {

struct Mistral5Config {
  std::vector<int> devices = {0};   // CUDA device ordinals for TP+EP (1, 2, 3, 4, 6, ...)
  int max_requests = 4;             // concurrent request slots
  int max_context = 8192;           // max tokens per slot
  bool max_context_explicit = false; // true when user passed explicit numeric --ctx / --max-context
  int max_rows = 64;                // max rows per batched decode/verify window
  int prefill_chunk = 512;          // chunk size for chunked prefill
  bool prefill_chunk_explicit = false; // true when user passed explicit --chunk
  bool prefill_only = false;        // true in `vx-prefill` CLI (enables auto 2048/4096 chunk without stealing decode VRAM)
  KvMode kv_mode = KvMode::F16;     // F16 (default), F32 (exact), Int8, or K16V8
  bool kv_ram = false;              // legacy bool alias for KvRamPolicy::ForceOn (--kv-ram)
  KvRamPolicy kv_ram_policy = KvRamPolicy::Unset;  // --kv-ram[=auto|0|1] / VX_KV_RAM
  double kv_ram_gb = -1.0;          // < 0: auto host RAM KV budget; 0: disable RAM KV; > 0: cap total host RAM KV in GB
  bool kv_ram_gb_explicit = false;  // true when user explicitly passed --kv-ram-gb
  int64_t kv_vram_mb = 0;           // >0: explicit VRAM KV budget in MiB (VX_KV_BUDGET_MB)
  int32_t kv_pool_pages = 0;        // explicit VRAM KV page count (VX_KV_POOL_PAGES; honored when kv_pool_pages_set)
  int32_t kv_ram_pages = 0;         // explicit RAM KV page count (VX_KV_RAM_PAGES; honored when kv_ram_pages_set)
  bool kv_pool_pages_set = false;   // distinguishes explicit VX_KV_POOL_PAGES=0 (pure RAM) from unset
  bool kv_ram_pages_set = false;    // distinguishes explicit VX_KV_RAM_PAGES from unset
  double expert_vram_gb = -1.0;     // < 0: auto-size per GPU from free VRAM minus margin
  double vram_margin_gb = 0.35;     // VRAM safety margin left free per GPU (lazy prefill scratch needs ~0.1 GB)
  std::string drafter_path;         // "" = auto-discover via mistral5.mtp.file; "none"/"off" = disable
  std::string remote_aux;           // "" = disabled; "HOST:PORT" = 40GbE RemoteAux worker (e.g. 10.254.42.2:19800)
  std::string pp_peer;              // "" = disabled; "HOST:PORT" = 40GbE RoCEv2 PP tail worker (e.g. 10.254.42.2:19810)
  bool pp_enable = false;           // true => multi-stage topology-adaptive Hybrid TP x PP (also via --parallel pp / VX_M5_PP)
  bool pp_pure_1gpu = false;        // true => pure 1-GPU/stage PP-N (when VX_M5_PP=pure or explicit 1-GPU stages)
  struct M5PpTailInit {
    bool active = false;            // true when instantiated inside `vx m5-pp-worker` as remote worker
    bool is_head = false;           // true when worker owns HEAD stages (L0..L_cut-1) instead of TAIL stages
    int layer_beg = 0;
    int layer_end = 0;
    std::vector<std::vector<int>> stage_gpus;
    std::vector<int> stage_layer_begs;
    std::vector<int> stage_layer_ends;
    int mb_rows = 512;
  } pp_tail{};
  int draft_depth = 3;              // native mistral5_mtp draft depth (0 = disable)
  bool draft_depth_explicit = false; // true when user passed explicit numeric --draft / --draft-depth
  int load_threads = 0;             // 0 = auto CPU thread count for parallel loading + VTQ swizzle
  bool exact_mode = false;          // FP32 KV, FP32 VTQ dequant, FP32 AllReduce, sequential GDP
  bool reproducible = false;        // deterministic reductions and exact greedy/sampling replay
  bool timing = false;              // collect per-phase timing counters
  bool trace_layers = false;        // print per-layer L2 norms and s0_head4 (also via VX_M5_TRACE=1)
  std::vector<std::string> lora_specs;  // --lora <path.gguf>[:scale] runtime LoRA adapters
};

// Shared TopKRow definition (unified across vx::mistral5, vx::mistral5::vtq_mod, and vx::gemma4).
using TopKRow = vx::mistral5::TopKRow;

// Optional per-row GPU logit shaping (grammar bitmask + <=64 token repeat/presence/frequency penalties
// + optional temperature for exact GPU FP64 Z_sum reduction) so full-vocab [R, V] logits never cross PCIe.
struct LogitShapeRow {
  std::vector<uint32_t> mask_words;  // empty = unmasked; otherwise (V + 31) / 32 bitset words (1 = allowed)
  std::vector<int32_t> pen_ids;      // <= 64 unique token ids in penalty window
  std::vector<int32_t> pen_cnts;     // occurrence counts matching pen_ids
  float repeat_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  float temperature = 0.0f;          // > 0 => GPU Top-K also emits exact per-shard (max_scaled, z_sum)
  bool has_mask() const { return !mask_words.empty(); }
  bool has_penalties() const {
    return !pen_ids.empty() &&
           (repeat_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f);
  }
  bool has_temperature() const { return temperature > 0.0f; }
};

struct StepRowIn {
  int slot = -1;
  int32_t token = 0;
  bool want_logits = false;
  int top_k = 0;            // 0 = argmax only; 1..128 = return exact global top-K in StepOut::topk
  LogitShapeRow shape{};    // optional GPU grammar mask / <=64 penalty shaping (ignored if want_logits)
};

struct StepOut {
  std::vector<int32_t> argmax;
  std::vector<std::vector<float>> logits;  // populated for rows with want_logits == true
  std::vector<TopKRow> topk;               // populated for rows with !want_logits && top_k > 0
};

struct ChainVerifyIn {
  int slot = -1;
  std::vector<int32_t> tokens;      // [root, draft_1, ..., draft_d] (length >= 1)
  bool want_logits = true;          // compute and return full vocab logits for every token in chain
  int top_k = 0;                    // when !want_logits: 0 = argmax only; 1..128 = exact global top-K per token
  std::vector<LogitShapeRow> shapes;  // optional per-token GPU shaping (empty or size == tokens.size())
  bool is_relaxed = false;          // hint for DFlash2 early-tap speculative lookahead
};

struct ChainVerifyOut {
  std::vector<int32_t> argmax;             // [chain_len]
  std::vector<std::vector<float>> logits;  // [chain_len][V] if want_logits
  std::vector<TopKRow> topk;               // [chain_len] if !want_logits && top_k > 0
};

struct ChainCommitIn {
  int slot = -1;
  std::vector<int32_t> tokens;  // exact same chain passed to verify_chains
  int n_accept_total = 1;       // committed count in [1, tokens.size()] (root + accepted drafts)
  int32_t bonus_token = -1;     // optional next root token (kicks async DFlash2 pre-draft on aux GPU)
};

struct DFlash2DraftReq {
  int slot = -1;
  int32_t root_token = -1;
  int max_draft = 15;
  const int32_t* hist = nullptr;
  int hist_len = 0;
  int32_t eos_token = -1;
  bool allow_suffix = true;
  bool prose_now = false;
  bool relax_on = false;
  bool greedy_unshaped = true;
  bool has_grammar = false;
};

struct EngineInfo {
  int n_vocab = 0;
  int n_layer = 0;
  int n_embd = 0;
  int max_requests = 0;
  int max_context = 0;
  int max_rows = 0;
  int prefill_chunk = 0;  // effective chunk after the VRAM-slack/env decision
  int world_size = 1;
  int mtp_depth = 0;
  int mtp_max_adaptive_depth = 0;
  bool has_mtp = false;
  bool mtp_graphs = false;
  bool has_dflash2 = false;
  bool has_dflash2_tap_dump = false;
  bool is_dmtp = false;
  int dflash2_block = 0;
  bool offloading = false;
  bool tp_ep = false;
  bool p2p_nvlink = false;
  bool has_remote_pp = false;
  double expert_residency = 1.0;
  uint64_t kv_bytes_per_token = 0;
  uint64_t kv_vram_bytes = 0;
  uint64_t kv_ram_bytes = 0;
  int32_t kv_vram_pages = 0;
  int32_t kv_ram_pages = 0;
  bool kv_paged = false;
  bool kv_idx_in_vram = true;
  uint64_t snapshot_bytes = 0;
  KvMode kv_mode = KvMode::F16;
  std::string drafter_path;
  std::string load_report;
};

struct EngineStats {
  uint64_t prefill_tokens = 0;
  uint64_t decode_tokens = 0;
  uint64_t decode_windows = 0;
  uint64_t expert_cells = 0;
  uint64_t expert_misses = 0;
  uint64_t expert_miss_bytes = 0;
  uint64_t mtp_drafted = 0;
  uint64_t mtp_accepted = 0;
  uint64_t mtp_windows = 0;
  uint64_t mtp_chains = 0;
  uint64_t fused_draft_calls = 0;
  uint64_t fused_verify_calls = 0;
  uint64_t fused_verify_chains = 0;
  uint64_t fused_fallbacks = 0;
  uint64_t d2_restore_snapshots = 0;
  uint64_t d2_restore_fallbacks = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double load_s = 0.0;
};

class Mistral5Engine {
 public:
  Mistral5Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Mistral5Config& cfg);
  ~Mistral5Engine();
  Mistral5Engine(const Mistral5Engine&) = delete;
  Mistral5Engine& operator=(const Mistral5Engine&) = delete;

  const EngineInfo& info() const;
  EngineStats stats() const;
  void reset_stats();

  int open_slot();
  void close_slot(int slot);
  int position(int slot) const;

  // Chunked prefill for one slot (appending after slot's committed position).
  void prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
               std::vector<float>* logits_out, int32_t* argmax_out = nullptr,
               bool want_all_logits = false, std::vector<std::vector<float>>* all_logits_out = nullptr);

  // Standard 1-token-per-slot batched decode (commits immediately).
  void decode_batch(const std::vector<StepRowIn>& rows, StepOut& out);

  // Native mistral5_mtp / DFlash2 / DMTP speculative drafting + batched target verification + exact rollback.
  bool can_draft(int slot) const;
  bool has_dflash2() const;
  bool has_dmtp() const;
  int max_verify_chains() const;
  int max_verify_rows() const;
  float dmtp_min_t1_p(bool is_relaxed) const;
  void dmtp_note_skip_low_t1();
  bool dmtp_kick_async(int slot, int32_t root_token, int32_t t1_token);
  bool dmtp_propose_chain(int slot, int32_t root_token, int32_t t1_token, float t1_prob,
                          int cap, int32_t eos_token, bool is_relaxed,
                          std::vector<int32_t>& out_ext_tokens,
                          std::vector<float>& out_ext_q,
                          std::vector<int32_t>* out_topi = nullptr,
                          bool return_all_raw = false);
  // Runs standalone DFlash2 block-diffusion drafting for one or more slots in a single GPU pass.
  // When `out_topi != nullptr`, also returns top-16 candidate IDs per drafted position for grammar-guided drafting.
  bool dflash2_draft_batch(const std::vector<DFlash2DraftReq>& reqs,
                           std::vector<std::vector<int32_t>>& out_tokens,
                           std::vector<std::vector<float>>& out_q,
                           std::vector<uint8_t>& out_handled,
                           std::vector<std::vector<int32_t>>* out_topi = nullptr);
  std::string dflash2_stats_report() const;
  // Runs one single-stream MTP draft step for one or more slots in parallel.
  // `use_trunk_h`: true for draft step 0 (reads slot's committed trunk h_final);
  //                false for draft steps 1..depth-1 (reads slot's previous h_mtp).
  void mtp_draft_batch(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                       bool use_trunk_h, bool want_logits,
                       std::vector<std::vector<float>>& logits_out,
                       std::vector<int32_t>& argmax_out,
                       std::vector<float>* argmax_prob_out = nullptr);
  // Zero-copy GPU-shaped MTP draft step (masked argmax when top_k == 0, or exact global top-K when 1..128).
  void mtp_draft_batch_shaped(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                              bool use_trunk_h, int top_k,
                              const std::vector<LogitShapeRow>& shapes,
                              std::vector<TopKRow>& topk_out,
                              std::vector<int32_t>& argmax_out,
                              std::vector<float>* argmax_prob_out = nullptr);
  // 1-Graph GPU-Fused K-step greedy MTP drafting (ZERO inter-step CPU sync/H2D; returns false if unsupported).
  bool mtp_draft_chain_greedy(int slot, int32_t root_token, int depth,
                              std::vector<int32_t>& draft_toks_out,
                              std::vector<float>* draft_probs_out = nullptr);
  // Wave 6A Rank #2: 1-Graph GPU-Fused K-step T>0 Philox Top-128 sampled MTP drafting (100% lossless via stored Dist!).
  bool mtp_draft_chain_sampled(int slot, int32_t root_token, int depth,
                               int32_t root_pos, uint64_t seed,
                               float temperature, int top_k, float top_p, float min_p,
                               std::vector<int32_t>& draft_toks_out,
                               std::vector<std::vector<int32_t>>& dist_toks_out,
                               std::vector<std::vector<double>>& dist_probs_out);
  // 1-Graph GPU-Fused K-step greedy MTP drafting + Target Verify (LITERALLY 1 CPU sync per round!
  // Supports both T=0.0 Lossless [verify_top_k == 0] and T=0.0 Relaxed [verify_top_k > 0]; returns false if unsupported).
  bool mtp_chain_and_verify_greedy(int slot, int32_t root_token, int depth, int verify_top_k,
                                   std::vector<int32_t>& draft_toks_out, ChainVerifyOut& vout);
  // Multi-slot (B = 1..4, B*(depth+1) <= 16) 1-Graph GPU-Fused K-step greedy MTP drafting + Target Verify.
  // Eliminates all inter-step CPU syncs across concurrent serving waves (C=1..4, lossless or relaxed).
  bool mtp_chain_and_verify_greedy_batch(const std::vector<int>& slots,
                                         const std::vector<int32_t>& root_tokens,
                                         int depth, int verify_top_k,
                                         std::vector<std::vector<int32_t>>& draft_toks_out,
                                         std::vector<ChainVerifyOut>& vout);
  // Verifies speculative chains for one or more slots in a single batched trunk forward pass
  // without mutating committed GDP/conv states until commit_chains() is called.
  void verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out);
  // Zero-recompute single-row pinned D2H fetch from the last LM-head pass's device logits buffer
  // (used on rare ultra-flat tail or lazy-tail rejection fallbacks; returns false if row not cached).
  bool fetch_last_lm_logits_row(int row_idx, std::vector<float>& out_logits);
  // Commits the accepted prefix [0, n_accept_total) of each verified chain, restoring the exact
  // post-accept GDP S + conv1d states, KV length, last_h_final, and exact MTP KV positions.
  void commit_chains(const std::vector<ChainCommitIn>& commits);

  // Host-RAM slot snapshots (GDP S, conv state, KV cache + scales, Indexer K cache, MTP KV cache, h_final).
  int64_t snapshot_slot(int slot);
  bool restore_slot(int64_t snap_id, int slot);
  void drop_snapshot(int64_t snap_id);
  int snapshot_position(int64_t snap_id) const;
  uint64_t snapshot_host_bytes(int64_t snap_id = -1) const;

  // L2-normalized mean-pooled post-final-RMSNorm embedding vector (dim = info().n_embd).
  bool compute_embedding(const std::vector<int32_t>& tokens, std::vector<float>& out_vec, std::string& err);

  // Runtime LoRA adapters (live GPU scale adjustment across all TP ranks & captured CUDA Graphs).
  bool set_lora_scale(const std::string& name_or_idx, float scale);
  std::vector<lora::AdapterInfo> lora_adapters() const;

  // Quick kernel self-check on loaded model weights (returns 0 on pass).
  int run_kcheck();

  // Remote PP tail execution interface (used by `vx m5-pp-worker` when `cfg.pp_tail.active == true`).
  void pp_tail_open_slot(int slot);
  void pp_tail_close_slot(int slot);
  void pp_tail_begin_wave(int slot);
  void pp_tail_submit_mb(int slot, int pos0, int cb, const void* streams_data, bool is_f16,
                         bool is_final, bool want_last_logits, bool want_argmax,
                         bool want_all_logits = false, const int32_t* tokens = nullptr);
  void pp_tail_finish_wave(int32_t* argmax_out, std::vector<float>* last_logits_out,
                           std::vector<std::vector<float>>* all_logits_out = nullptr,
                           std::vector<float>* stage_ms_out = nullptr);
  void pp_tail_decode_batch(const std::vector<StepRowIn>& rows, const std::vector<int32_t>& pos_ids,
                            const void* streams_data, bool is_f16, StepOut& out);
  void pp_tail_verify_chains(const std::vector<ChainVerifyIn>& chains,
                             const std::vector<int32_t>& pos_ids,
                             const std::vector<int32_t>& ch_slots,
                             const std::vector<int32_t>& ch_offs,
                             const std::vector<int32_t>& ch_lens,
                             const void* streams_data, bool is_f16,
                             std::vector<ChainVerifyOut>& out);
  void pp_tail_commit_chains(const std::vector<ChainCommitIn>& commits);

  // Remote PP head execution interface (used by `vx m5-pp-worker` when `cfg.pp_tail.active && cfg.pp_tail.is_head`).
  using PpHeadMbCallback =
      std::function<bool(int mb_idx, int cb, const void* streams_data, uint64_t streams_bytes, bool is_f16,
                         const std::vector<float>& stage_ms, std::string* err)>;
  void pp_head_prefill_wave(int slot, int pos0, const int32_t* tokens, int n_tokens, int mb_rows,
                            const PpHeadMbCallback& on_mb);
  void pp_head_decode_batch(const std::vector<int32_t>& slots, const std::vector<int32_t>& pos_ids,
                            const std::vector<int32_t>& tokens,
                            std::vector<uint8_t>& out_streams, bool& out_is_f16);
  void pp_head_verify_chains(const std::vector<int32_t>& tokens, const std::vector<int32_t>& pos_ids,
                             const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                             const std::vector<int32_t>& ch_lens,
                             std::vector<uint8_t>& out_streams, bool& out_is_f16);
  void pp_head_commit_chains(const std::vector<ChainCommitIn>& commits);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Serving backend factory for vx serve / vx chat / vx bench.
std::unique_ptr<serve::Backend> make_gpu_backend(
    const gguf::ModelFiles& mf, const model::ModelBinding& mb,
    const std::map<std::string, std::string>& opt, std::string& notes);

// CLI dispatch helpers for vx run, vx prefill / vx-prefill, and vx gpu-kcheck.
int run_cli_run(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt);
int run_cli_prefill(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt);
int run_cli_kcheck(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                   const std::map<std::string, std::string>& opt);

// Fast persistent-pool AVX2/F16C host-pinned AllReduce helpers (in-place into bufs[0]).
void m5_host_allreduce_f16(uint16_t* const* bufs, int world, int64_t n_elems, int max_threads);
void m5_host_allreduce_f32(float* const* bufs, int world, int64_t n_elems, int max_threads);

// Single-GPU simulated-4-rank loopback synthetic kernel check for Mistral 5 fused LL8/LL16 RowBar collectives.
// Returns the number of failed subtests (0 = all pass).
int run_m5_synthetic_kcheck(int device);

}  // namespace vx::mistral5::vtq_mod
