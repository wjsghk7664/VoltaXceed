#pragma once
// Drafting, verification, and speculative sampler contract: guarantees exact target-distribution preservation across
// speculative tree verification and stochastic sampling.
//
// Rules
//  1. The proposal is what was actually proposed. Every sampled draft node carries a reference to the distribution q'
//     it was drawn from *after* every transformation the drafting side applied before drawing: temperature, top-k /
//     top-p / min-p, grammar mask, repetition penalties. Acceptance uses p(x) / q'(x) and the residual
//     norm(max(0, p - q')). Using the pre-transformation distribution breaks exact target recovery (e.g.,
//     p = (0.5, 0.5), q' = (1, 0), q = (0.9, 0.1) gives 5/9 instead of 1/2 for the first token).
//  2. Pruning. A sampled draft may be pruned only by (a) information known before it was drawn - depth, the
//     parent's cumulative q, the predicted cost of the parent's subtree - or (b) a rule on q alone (min-p and the like),
//     because only then is q' = q * keep / Z computable. Pruning by the drawn token's routing or miss cost, and
//     SpecFit-style choice of a subtree among drawn siblings, is allowed only for Deterministic candidates (rule 3):
//     choosing sampled siblings as a set breaks the i.i.d. assumption of multi-draft acceptance (p = (1/2, 1/2),
//     q = (0.9, 0.1), keep A only and accept with q -> P(A) = 0.55). A position whose candidates were all removed
//     samples from the target distribution p at that position - or from the residual left by candidates already tried
//     and rejected at the same position; after an accepted parent the next position starts from its own p.
//  3. Deterministic candidates (q' = a point mass on candidate c, e.g. a greedy or routing-chosen draft): accept c with
//     probability p(c); on rejection remove c from p, renormalise, and try the next candidate in order; with no candidate
//     left sample from the renormalised p. Plain token comparison is exact only when the target itself is greedy
//     (temperature 0).
//  4. One transformation order for target and draft: grammar mask -> repetition / presence / DRY penalties ->
//     temperature -> top-k -> top-p -> min-p. The verifier applies the same order to the target logits.
//  5. Multi-draft trees of sampled siblings (SpecInfer family) resample the residual sibling by sibling in the order the
//     drafts were drawn.
//  6. Randomness is counter-based per request: u = Philox(seed, position, node, draw) - reproducible, independent of
//     the batch, and a rollback needs no RNG state. In the reproducible mode the tree shape and T follow a fixed rule,
//     not measured timings, so the same (seed, position, node, draw) addresses the same sample path.
//  7. Grammar state and repetition history are per-request state: tree nodes advance private copies (window scratch,
//     window.h), the commit keeps the accepted path's, a rollback drops the rest.
//  8. Test: a small-vocabulary model where every probability can be enumerated exactly - pruning, first rejection,
//     all accepted, tree siblings, deterministic candidates - must reproduce the target distribution exactly.
#include <cstdint>

namespace vx::exec {

// How a draft node's proposal can be rebuilt exactly.
enum class ProposalKind : uint8_t {
  Deterministic = 0,  // q' = point mass on the drafted token (rule 3)
  Stored = 1,         // the full proposal over `support` tokens is stored at `off` (token ids + probabilities, fp32)
  Recompute = 2,      // rebuilt from the drafter logits at `off` plus the transform record `xform`
};

struct ProposalRef {
  ProposalKind kind;
  uint8_t reserved[3];
  uint32_t xform;    // index of the transform record (temperature, k, p, min-p, mask id, penalty state, pruning rule)
  uint32_t off;      // offset of the stored proposal or of the drafter logits in the window's proposal arena
  uint32_t support;  // tokens in the stored proposal (Stored), 0 otherwise
  float q_token;     // q'(drafted token), kept for the common case and for checks (1 for Deterministic)
};
static_assert(sizeof(ProposalRef) == 20, "ProposalRef is shared with device code");

// Per-request sampler state (committed part; tree nodes work on window-scratch copies).
struct SamplerSlot {
  uint64_t seed;
  float temperature, top_p, min_p;
  int32_t top_k;
  uint32_t grammar_state;   // grammar engine state id (S6), 0 = none
  uint32_t history_off;     // repetition-penalty history in the sampler pool
  uint32_t history_len;
  uint32_t reserved;
};

// Compact device-side verification output for one request in a window, written by the device sampler after the LM head
// step so the host reads only a small fixed record per request instead of copying full-vocabulary logits. The device
// sampler applies the canonical transform order (rule 4), double-precision acceptance and residual resampling (rules
// 1-3, 5), and counter-based Philox draws (rule 6). Any request requiring host-only penalties (such as DRY) or complex
// grammar masks sets kVerifyHost so the host sampler (src/spec/sampler.cpp) finishes that request from its rows alone.
inline constexpr int kVerifyMaxPath = 32;  // accepted nodes per request per window (deepest tree + 1)
inline constexpr uint32_t kVerifyEos = 1u << 0;      // the accepted path or the bonus token ends the request (EOS / stop)
inline constexpr uint32_t kVerifyGrammarEnd = 1u << 1;  // the grammar accepts no further token
inline constexpr uint32_t kVerifyHost = 1u << 2;    // not decided on the device: the host sampler finishes this request

struct VerifyOut {
  int32_t req;                     // request slot
  int32_t n_accept;                // accepted draft nodes, root first (0 = only the bonus token)
  int32_t path[kVerifyMaxPath];    // window row of each accepted node (path[0 .. n_accept)); the commit replays these rows
  int32_t bonus;                   // token drawn after the last accepted node: from p, or from the residual (rules 2, 3)
  uint32_t flags;                  // kVerify*
};
static_assert(sizeof(VerifyOut) == 144, "VerifyOut is shared with device code");

}  // namespace vx::exec
