#pragma once
// CPU reference forward pass of Qwen3.8-Flash-Next. fp32 activations, weights
// dequantized exactly row by row on every use; one token per step. Slow by design: it is the
// correctness anchor that every GPU/CPU path of the engine is checked against.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/parallel.h"
#include "gguf/gguf.h"
#include "model/qwen4exp.h"

namespace vx::ref {

struct Options {
  int threads = 0;            // 0 = hardware concurrency
  int max_context = 8192;     // positions the caches are sized for
  bool lookahead_probe = false;  // measure how well routers of later layers predict their experts early
  // ---- quality-evaluation variants; all off by default = the exact fp32 reference ----
  // Q1: take the HC projections (blk.*.hc_{attn,ffn}_{down,up,inject}, output_hc_{down,up}) from this file instead
  // (UD-IQ4_XS stores them as Q8_0, byte-identical to ggml's Q8_0 of IQ3_S's BF16; its F32 inject equals the BF16).
  const gguf::ModelFiles* hc_from = nullptr;
  // Q2: skip a routed expert that is in skip_mask (n_layer x n_expert, 1 = SSD-only) when its normalized weight is
  // below skip_w (> 0 turns the weight test on) and its rank (0 = largest weight) is >= skip_rank (>= 0 turns the rank
  // test on); both tests on = both must hold.  Skipped = neither computed nor added; the other experts keep their
  // weights unless skip_renorm (then the kept weights are renormalized to sum 1).
  std::vector<uint8_t> skip_mask;
  float skip_w = 0.f;
  int skip_rank = -1;
  bool skip_renorm = false;
  // Q3 expert deferral (KTransformers kt-kernel `max_deferred_experts_per_token`, python/experts_base.py
  // select_deferred_experts + forward_on_pinned_buffers): the defer_n lowest-ranked routed experts of a token
  // (rank >= n_expert_used - defer_n) that are in defer_mask (n_layer x n_expert, 1 = not in VRAM, i.e. computed
  // on the CPU; empty = every expert) are computed with layer l's input as usual, but their weighted output is added
  // to layer l+1's MoE output instead of layer l's. The last layer does not defer.
  std::vector<uint8_t> defer_mask;
  int defer_n = 0;
  // Noise-floor control: relative noise of size perturb_eps (uniform in [-eps, eps), hashed from seed, position,
  // layer, element) on the residual streams after every layer. 0 = off.
  float perturb_eps = 0.f;
  uint64_t perturb_seed = 1;
  // ---- routing foresight and causal perturbation probes; off by default ----
  // Stage-2 foresight (needs lookahead_probe): after layer l's MoE, router_{l+1} on two estimates of layer l+1's FFN
  // input built from a partial MoE output y': (A) layer l's FFN input + y'; (B) layer l+1's FFN mix of the residual
  // plus y' (layer l+1's attention skipped). y' = the routed experts in stage2_masks[m] (n_layer x n_expert, 1 = in
  // VRAM) + the shared expert, then the whole MoE output. Slots: A per mask, A whole, B per mask, B whole.
  bool stage2_probe = false;
  std::vector<std::vector<uint8_t>> stage2_masks;
  // Causal check: at positions causal_pos and layers causal_layers, follow altered layer-l MoE outputs (CausalRecord)
  // through layers l+1 and l+2 on a copy of their state, record the routing there, then go on unaltered.
  std::vector<int> causal_pos, causal_layers;
};

// One altered MoE output of layer `layer` at `pos` and the routing it leads to at layer+1 and layer+2.
//   kind 0: unchanged (control, equals the real routing); 1 / 3: the rank-0 / rank-(K-1) expert swapped for rank K;
//   2 / 4: the rank-0 / rank-(K-1) expert dropped; 5: every routed expert dropped (shared expert only).
//   Weights are the router probabilities renormalized over the kept / new set.
struct CausalRecord {
  static constexpr int kKinds = 6;
  int pos = 0, layer = 0, kind = 0, swapped_in = -1;
  float rel_dy = 0.f;                 // |y_alt - y| / |y|
  std::vector<int> ids1, ids2;        // routed experts at layer+1, layer+2 (descending weight)
  std::vector<float> w1, w2;
};

// Q2 / Q3 bookkeeping: routed (token, layer, slot) cells, cells whose expert is in the mask, skipped cells and their
// weight; deferred cells and their weight.
struct SkipStats {
  double cells = 0, masked = 0, skipped = 0, mass = 0;
  double deferred = 0, deferred_mass = 0;
};

// Lookahead routing probe: predictor p applied before layer l's true routing is known.
//   0: router_l on layer l's attention input (same layer, one sub-block early)
//   1: router_{l+1} on layer l's FFN input (one layer ahead)
//   2: router_{l+2} on layer l's FFN input (two layers ahead)
// recall[p][k] = mean share of the true top-n_used experts found in the predictor's top-K[k].
struct LookaheadStats {
  static constexpr int kPredictors = 3;
  static constexpr int kK[4] = {10, 16, 24, 32};
  double hit[kPredictors][4] = {};
  double total[kPredictors] = {};
};

class RefModel {
 public:
  RefModel(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Options& o);
  ~RefModel();

  // Feed one token at the next position; returns the logits for the following token.
  const std::vector<float>& step(int32_t token);
  int position() const { return pos_; }
  void reset();

  // Per-layer probes of the last step (for comparing layer by layer): L2 norm of the residual
  // after each layer, and the routed experts of each layer.
  const std::vector<double>& layer_norms() const { return layer_norms_; }
  const std::vector<std::vector<int>>& layer_experts() const { return layer_experts_; }
  // Normalized routing weights of the last step, same order as layer_experts (descending).
  const std::vector<std::vector<float>>& layer_weights() const;
  // With lookahead_probe: predictor p's top-32 for each layer of the last step (empty where it has no input).
  const std::vector<std::vector<int>>& lookahead_pred(int p) const;
  const LookaheadStats& lookahead() const;
  // Routing foresight probes of the last step: stage-2 top-32 per slot (Options::stage2_masks order) and layer, and the
  // causal-check records.
  int stage2_slots() const;
  const std::vector<std::vector<int>>& stage2_pred(int slot) const;
  const std::vector<CausalRecord>& causal() const;

  // Teacher forcing in chunks: feed tokens[0..n) at the next n positions, layer by layer for the whole chunk (each
  // weight row is dequantized once per chunk). Every value is computed with the same operations in the same order as
  // step(), so the logits are bit-identical to n calls of step(). Returns n x vocab logits (position-major).
  // No lookahead probe in this path; layer_experts / layer_weights are not updated.
  const std::vector<float>& step_chunk(const int32_t* tokens, int n);
  const SkipStats& skip_stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int pos_ = 0;
  std::vector<double> layer_norms_;
  std::vector<std::vector<int>> layer_experts_;
};

// Text of token ids using the GGUF vocabulary (byte-level BPE decoding).
std::string detokenize(const gguf::ModelFiles& mf, const std::vector<int32_t>& ids);

}  // namespace vx::ref
