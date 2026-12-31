#pragma once
// Lossless Speculative Decoding Controller (`T=0.0` Exact Greedy & `T>0` SpecInfer Multi-Branch Rejection Sampling)
// for VoltaXceed-Dense (`vxd`).
//
// Supports:
//   1. `DFlashDrafter` (`DFlash-2` / `DFlash` v1): Volta `sm_70` block-diffusion drafter with `ProseState`
//      regime detection, live EWMA hardware bucket-cost optimizer (`cutoff_mode = 2`, `R in {2, 4, 8, 16}`),
//      and multi-branch Rank-2/Rank-3 trilinear-walked tree packing.
//   2. Companion VRAM-Resident AR Draft Model (`HybridDenseEngine* companion_drafter`).
//   3. Zero-VRAM Online Suffix / N-Gram Tree Drafter (`SuffixTreeDrafter`).
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "engine/hybrid_engine.h"
#include "spec/dflash_drafter.h"
#include "spec/json_grammar.h"
#include "tokenizer/tokenizer.h"

namespace axd::spec {

struct SpecConfig {
  int window_size = 16;      // Total verification window M (root + up to M-1 drafted nodes, max 32)
  int draft_chain_len = 8;   // Depth when using a companion VRAM draft model
  float temperature = 0.0f;  // 0.0f = greedy; > 0.0f = lossless SpecInfer rejection sampling
  float top_p = 1.0f;        // Nucleus sampling threshold in (0, 1]; 1.0 disables
  int top_k = 0;             // Top-K cutoff (> 0 enables)
  float min_p = 0.0f;        // Min-P relative probability cutoff in (0, 1)
  float presence_penalty = 0.0f;    // OpenAI presence_penalty in [-2, 2]
  float frequency_penalty = 0.0f;   // OpenAI frequency_penalty in [-2, 2]
  float repetition_penalty = 1.0f;  // Standard repetition_penalty (> 1.0 penalizes seen tokens)
  std::vector<std::pair<int32_t, float>> logit_bias;  // Additive logit bias per token ID
  uint64_t seed = 42;
  float relax_r = 0.0f;       // 0.0f = 100% strict lossless; > 0.0f (e.g. 0.30) = VoltaXceed quality-gated relaxed greedy
  float relax_r_prose = 0.0f; // Prose relaxed threshold (e.g. 0.10 when ProseState detects prose)
  bool adaptive_relax = true; // VoltaXceed Adaptive Variable Relaxed Acceptance (VXD_ADAPTIVE_RELAX=1)
  bool ignore_eos = false;                     // Do not stop generation when an EOS/stop token is sampled
  int min_tokens = 0;                          // Minimum generated tokens before EOS/stop tokens are allowed (0 = off)
  std::vector<int32_t> extra_eos_ids;          // Additional stop tokens (e.g. `<|eot|>`, `<turn|>`)
  const JsonSchemaGrammar* grammar = nullptr;  // Optional Grammar-Guided JSON Schema constraint
  const tok::Tokenizer* tokenizer = nullptr;   // Optional tokenizer enabling VoltaXceed `ProseState` & special-token guard
  int reuse_prefix_len = 0;                    // Number of prefix tokens `0 .. reuse_prefix_len - 1` already in KV cache
  bool preserve_kv_on_exit = false;            // Keep target & DFlash KV synchronized on exit for multi-turn reuse
  std::vector<engine::MultimodalEmbedSpan> mm_spans;  // Optional pre-encoded vision embeddings aligned to `prompt`
  std::function<bool(int32_t)> on_token;       // Streaming callback for non-EOS tokens; return false to stop early
};

struct SpecResult {
  std::vector<int32_t> tokens;
  uint64_t rounds = 0;
  uint64_t total_accepted = 0;  // sum of tau across rounds (tau >= 1 every round)
  uint64_t relaxed_accepts = 0; // non-argmax relaxed token acceptances (0 in strict lossless / T>0 / grammar)
  uint64_t suffix_bypasses = 0; // rounds where Pre-DFlash2 CPU Suffix Bypass skipped DFlash-2
  double prefill_ms = 0.0;
  double gen_ms = 0.0;
  double draft_ms = 0.0;
  int reused_prefix_tokens = 0;
  int prefilled_tokens = 0;
  int committed_kv_len = 0;
  bool hit_stop_token = false;
  bool stopped_by_callback = false;

  double mean_tau() const { return rounds > 0 ? (static_cast<double>(total_accepted) / rounds) : 1.0; }
  double tok_per_sec() const {
    if (gen_ms <= 0.0 || tokens.size() <= 1) return 0.0;
    return static_cast<double>(tokens.size() - 1) * 1000.0 / gen_ms;
  }
};

class SuffixTreeDrafter {
 public:
  void reset(std::span<const int32_t> prompt);
  void append(int32_t tok);

  const std::vector<int32_t>& history() const { return history_; }
  engine::TreeWindow draft_tree(int32_t root_token, int max_nodes, bool linear_only = false) const;

 private:
  std::vector<int32_t> history_;
};

// Bit-exact GPU Top-20 equivalent of VoltaXceed `spec::verify_relaxed` (zero full-vocab D2H).
// Accepts exact argmax first; else accepts first child in Top-20 with `exp(z_t - z_max) >= eff_relax_r`
// (and optional `VX_MTP3_RUNNER_UP` runner-up `0.65 * R`), never overriding or emitting protected/special tokens.
int verify_relaxed_from_topk20(const engine::TreeWindow& tree,
                               const engine::Top20Row* top20,
                               double eff_relax_r,
                               int max_accept_draft,
                               const std::function<bool(int32_t)>& is_stop_tok,
                               const std::function<bool(int32_t)>& is_protected_tok,
                               std::vector<int32_t>& accepted_nodes,
                               int32_t& bonus_tok);

// Lossless SpecInfer Multi-Branch Tree Rejection Sampler (`T > 0`, Miao et al. ASPLOS 2024 Theorem 3.1).
// Guarantees exact target distribution (`KL == 0.0`) for arbitrary trees combining a stochastic primary child
// (`node_stoch_step[m] >= 0`) and any number of deterministic point-mass backup branches (`node_stoch_step[m] < 0`).
void verify_specinfer_tree_sample(const engine::TreeWindow& tree,
                                  const float* target_logits,
                                  int V,
                                  float temperature,
                                  const int32_t* node_stoch_step,
                                  const int32_t* sparse_ids,
                                  const float* sparse_probs,
                                  int sel_top_k,
                                  const float* dense_chain_probs,
                                  int early_reject_leaf_node,
                                  int early_reject_step,
                                  int max_accept_draft,
                                  const std::function<bool(int32_t)>& is_stop_tok,
                                  std::mt19937_64& rng,
                                  std::vector<int32_t>& accepted_nodes,
                                  int32_t& bonus_tok,
                                  float top_p = 1.0f,
                                  int top_k = 0,
                                  float min_p = 0.0f);

// Zero-copy GPU SpecInfer Theorem 3.1 multi-branch tree verifier (`top_p >= 1.0 && top_k <= 0`).
// Guarantees exact target distribution (`KL == 0.0`) using device-resident target logits (`~384 B` D2H).
void verify_specinfer_tree_sample_gpu(engine::HybridDenseEngine& target,
                                      const engine::TreeWindow& tree,
                                      int V,
                                      float temperature,
                                      float min_p,
                                      const int32_t* node_stoch_step,
                                      const int32_t* sparse_ids,
                                      const float* sparse_probs,
                                      int sel_top_k,
                                      int early_reject_leaf_node,
                                      int early_reject_step,
                                      int max_accept_draft,
                                      const JsonSchemaGrammar* grammar,
                                      const std::vector<JsonGrammarState>* node_states,
                                      const std::function<bool(int32_t)>& is_stop_tok,
                                      std::mt19937_64& rng,
                                      std::vector<float>& single_row_logits,
                                      std::vector<float>& p_fallback,
                                      std::vector<int32_t>& accepted_nodes,
                                      int32_t& bonus_tok);

class TokenRecyclingCache;

struct DFlashTreeBuildInput {
  int32_t cur_tok = 0;
  int32_t prev_root_tok = -1;
  int win_budget = 16;
  bool greedy = true;
  bool force_full_chain = false;
  bool prose_now = false;
  bool is_target_offloading = false;
  float eff_relax_r = 0.0f;
  bool gram_jump_on = true;
  bool dflash_suffix_on = false;
  const JsonSchemaGrammar* grammar = nullptr;
  JsonGrammarState g_state = {};
  const int32_t* df_sparse_ids = nullptr;
  int sel_top_k = 0;
  const SuffixTreeDrafter* suffix_drafter = nullptr;
  TokenRecyclingCache* recycling = nullptr;
  double dms = 1.0;
  double ema_pred_p0 = 0.78;
  double ema_true_hit0 = 0.78;
  int cal_obs = 0;
  // Optional full pairwise-selector candidates for `DDTree` + `DForkTree` (COLM 2026 / arXiv:2611.12356).
  // Completely deterministic (independent of target RNG) so valid & 100% lossless at BOTH `T=0.0` and `T>0`!
  const DFlashDdTreeCandidates* ddtree = nullptr;
  float temperature = 0.0f;
};

// Builds the verification tree from a `DFlashProposal` (`DFlash-1` or `DFlash-2`).
// At `T > 0` (`!in.greedy`), strictly preserves the full unpruned stochastic chain (`in.force_full_chain || !in.greedy`)
// so sample-dependent EV pruning / branch competition can never bias SpecInfer rejection sampling.
void build_dflash_verification_tree(const DFlashProposal& df_prop,
                                    const DFlashTreeBuildInput& in,
                                    const std::function<bool(int32_t)>& is_stop_tok,
                                    const std::function<double(int)>& estimate_verify_ms,
                                    engine::TreeWindow& tree_out,
                                    std::vector<JsonGrammarState>& node_states_out,
                                    std::vector<int32_t>& node_stoch_step_out,
                                    int& primary_chain_len_out,
                                    int& early_reject_leaf_out,
                                    int& early_reject_step_out);

SpecResult generate_speculative(engine::HybridDenseEngine& target,
                                engine::HybridDenseEngine* companion_drafter,
                                std::span<const int32_t> prompt,
                                int max_new_tokens,
                                int32_t eos_id = -1,
                                const SpecConfig& cfg = {},
                                DFlashDrafter* dflash_drafter = nullptr);

}  // namespace axd::spec
