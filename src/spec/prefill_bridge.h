#pragma once
// Internal call site for the existing S4 executor, kept out of SpecEngine's public API.
#include "gpu/engine.h"
#include "prefill/prefill.h"
namespace vx::spec { class SpecEngine; }
namespace vx::spec::internal {
// Returns only after S4 finish and its actual reader events. On failure, drained
// is true only if S4 cancellation finished; the caller still drains its MTP stream.
void run_hch_prefill(gpu::Engine::Impl&, std::vector<gpu::PfRequest>&, bool& drained);
// S7 pipelined S4 (VX_PF_PP=1): one executor per stage engine, passes flowing stage to stage; requests[k] = stage k's.
void run_hch_prefill_pp(const std::vector<gpu::Engine::Impl*>&, std::vector<std::vector<gpu::PfRequest>*>&, bool& drained,
                        double* out_wall = nullptr);
// TP+EP S4 prefill (VX_PF_TPEP=1): all TP+EP ranks run in lockstep over NVLink P2P; requests[k] = rank k's.
void run_hch_prefill_tpep(const std::vector<gpu::Engine::Impl*>&, std::vector<std::vector<gpu::PfRequest>*>&, bool& drained, bool host_link = false);
struct HybridPrefillGroup {
  size_t stage_begin = 0;
  size_t stage_end = 0;
  bool host_link = false;
};
// Hybrid / multi-group StageGroup S4 prefill (VX_PF_HYBRID=1): arbitrary PP + TP+EP chains over pinned host staging.
void run_hch_prefill_hybrid(const std::vector<gpu::Engine::Impl*>&, const std::vector<HybridPrefillGroup>&,
                            std::vector<std::vector<gpu::PfRequest>*>&, bool& drained, double* out_wall = nullptr);
// Existing check diagnostic: identical S4 producer, independent scalar MTP replay.
struct HchCheckResult {
  bool target_logits = false, target_state = false, mtp_state = false, pending = false;
  int tokens = 0, true_steps = 0, pending_rows = 0;
};
HchCheckResult check_hch_consumer(SpecEngine&, const std::vector<int32_t>&);
}
