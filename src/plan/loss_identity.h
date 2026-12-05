#pragma once
// Fixed-loss identity production. The supplied shard hashes are prior verified
// provenance, not a request to reread large model payloads at engine startup.
#include <span>
#include <string>
#include "gguf/gguf.h"
#include "model/qwen4exp.h"
#include "offload/fixed_loss_policy.h"

namespace vx::plan {
struct VerifiedShardIdentity {
  std::string filename;
  std::string sha256;
  uint64_t bytes = 0;
};

// Bind ordered prior provenance to the mapped shard names/sizes and hash the
// actual bound tensor table. The returned seed deliberately has no plan SHA.
offload::loss::PlanIdentity loss_model_identity(
    const gguf::ModelFiles&, const model::ModelBinding&,
    std::span<const VerifiedShardIdentity>, offload::loss::DigestFn);

// Call once at the full-model placement boundary. Input workspace_bytes covers
// the other owners' actual allocations/reservations; add S3's actual dev_bytes.
// Preserve actual MTP/KV fields. IDs retain planned placement order and are global.
// PP must supply a common full-model parent; a local subset is not that parent.
offload::loss::PlanIdentity finalize_loss_identity(
    offload::loss::PlanIdentity seed, uint64_t placement_budget_bytes,
    uint64_t stage_workspace_bytes, std::span<const size_t> planned_global_ids,
    offload::loss::DigestFn sha256);

// F1-A: supplied records contain actual allocations/reservations and frozen placement orders from every stage.
offload::loss::PlanIdentity finalize_pipeline_loss_identity(
    offload::loss::PlanIdentity seed, std::span<const offload::loss::StagePlanRecord> stages,
    offload::loss::DigestFn sha256);
void require_stage_plan(const offload::loss::PlanIdentity& parent,
                        const offload::loss::StagePlanRecord& actual);
}  // namespace vx::plan
