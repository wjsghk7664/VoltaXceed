#pragma once
// Internal S2/S7 attachment. This is not a public SpecEngine control API.
// Allocate before gpu::Engine construction; cfg.spec_stage retains storage until
// the per-engine close coordinator has drained and released the S2 owner.
#include "spec/spec_engine.h"

namespace vx::spec {
struct StageLedger {
  int device = -1, layer_begin = 0, layer_end = 0;
  int gdn_layers = 0, qsa_layers = 0, verify_rows = 0, mtp_rows = 0;
  bool last_stage = false, has_drafter = false;
  uint64_t window_bytes = 0, activation_bytes = 0, local_scratch_bytes = 0;
  uint64_t mtp_bytes = 0, sampler_bytes = 0, total_device_bytes = 0;
};
struct StageAttachment {
  StageLedger ledger;
  std::shared_ptr<SpecEngine::Impl> state;
  uint64_t engine_id = 0;
  StageAttachment();
  ~StageAttachment();
  StageAttachment(const StageAttachment&) = delete;
  StageAttachment& operator=(const StageAttachment&) = delete;
};
namespace internal {
// Runs the SAME allocation expressions with a counting allocator, without a CUDA
// call or weight payload read. Used by S7 before selecting a layer range; padding
// is preserved, so compare exact candidate ranges rather than old GB constants.
StageLedger measure_stage(const gguf::ModelFiles&, const model::ModelBinding&,
                          const gpu::Config&, const SpecConfig&);
// cfg.layer_begin/end selects the local scratch. Only the terminal stage loads
// the supplied drafter. Ledger values count actual padded cudaMalloc allocations.
std::shared_ptr<StageAttachment> prepare_stage(const gguf::ModelFiles&, const model::ModelBinding&,
                                              const gpu::Config&, const SpecConfig&);
// on_load invokes this before graph capture. A post-constructor call is an
// identity check, not another allocation or another graph capture.
void attach_stage(StageAttachment&, gpu::Engine::Impl&);
void attach_stage(StageAttachment&, gpu::Engine&);

// Immutable, borrowed for one synchronous MultiEngine::run_window. Row order and
// base request IDs are exactly WindowIn.rows. No cross-device pointers occur here.
struct TreeRowMeta {
  int base = 0, slot = -1, save = -1;
  std::vector<int32_t> ancestors;
};
struct TreeRequestMeta { int first = 0, count = 0, certain = 0, base_req = -1; };
struct TreeWindow {
  static constexpr uint64_t tag = 0x5332545245453031ull;
  uint64_t identity = tag;
  bool allow_pruning = false;
  std::vector<TreeRowMeta> rows;
  std::vector<TreeRequestMeta> requests;
};
// The original controller calls this after every stage has completed the same
// Tree window. Accepted row indices include the root and stay in path order.
// It commits target state/history once per stage; only last-stage state has MTP.
struct AcceptedPath { int base_req = -1; std::vector<int32_t> rows; int32_t next_token = -1; };
void commit_stage(StageAttachment&, const std::vector<AcceptedPath>&);
}  // namespace internal
}  // namespace vx::spec
