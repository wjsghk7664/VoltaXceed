#include "plan/loss_identity.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>
#include "core/json.h"

namespace vx::plan {
namespace {
void require_model_identity(const offload::loss::PlanIdentity& id, offload::loss::DigestFn hash) {
  if (!hash || id.model_layers <= 0 || id.experts <= 0 || id.model_shard_sha256.empty() ||
      !offload::loss::is_sha256(id.format_table_sha256))
    throw std::invalid_argument("fixed-loss identity: model/format/hash provider missing");
  for (const auto& s : id.model_shard_sha256)
    if (!offload::loss::is_sha256(s)) throw std::invalid_argument("fixed-loss identity: invalid shard SHA-256");
}
std::string digest(const JsonWriter& json, offload::loss::DigestFn hash) {
  if (!hash) throw std::invalid_argument("fixed-loss identity: SHA-256 provider missing");
  const auto out = hash(json.str().data(), json.str().size());
  if (!offload::loss::is_sha256(out)) throw std::invalid_argument("fixed-loss identity: invalid SHA-256 result");
  return out;
}
}  // namespace

offload::loss::PlanIdentity loss_model_identity(
    const gguf::ModelFiles& mf, const model::ModelBinding& mb,
    std::span<const VerifiedShardIdentity> verified, offload::loss::DigestFn hash) {
  if (verified.size() != mf.shards().size() || verified.empty() || mb.tensors.empty())
    throw std::invalid_argument("fixed-loss identity: complete ordered shard provenance required");
  offload::loss::PlanIdentity id;
  id.model_layers = mb.hp.n_layer;
  id.experts = mb.hp.n_expert;
  for (size_t i = 0; i < verified.size(); ++i) {
    const auto& s = mf.shards()[i];
    const auto& v = verified[i];
    if (v.filename != s.path.filename().string() || v.bytes != s.file_size ||
        !offload::loss::is_sha256(v.sha256))
      throw std::invalid_argument("fixed-loss identity: shard name/size/provenance mismatch");
    id.model_shard_sha256.push_back(v.sha256);
  }
  std::vector<const model::BoundTensor*> tensors;
  tensors.reserve(mb.tensors.size());
  for (const auto& t : mb.tensors) {
    if (!t.info) throw std::invalid_argument("fixed-loss identity: unbound tensor");
    tensors.push_back(&t);
  }
  std::sort(tensors.begin(), tensors.end(), [](const auto* a, const auto* b) { return a->info->name < b->info->name; });
  JsonWriter j;
  j.begin_object().key("schema").value("vx.format-table.v1").key("tensors").begin_array();
  std::string previous;
  for (const auto* b : tensors) {
    const auto& t = *b->info;
    if ((!previous.empty() && t.name == previous) || t.shard < 0 || static_cast<size_t>(t.shard) >= verified.size())
      throw std::invalid_argument("fixed-loss identity: duplicate tensor or invalid shard");
    previous = t.name;
    j.begin_object().key("name").value(t.name).key("type").value(static_cast<uint64_t>(t.type))
      .key("shape").begin_array();
    for (uint64_t n : t.shape) j.value(n);
    j.end_array().key("shard").value(t.shard).key("abs_offset").value(t.abs_offset)
      .key("nbytes").value(t.nbytes).key("size_from_gap").value(t.size_from_gap)
      .key("layer").value(b->layer).key("role").value(b->role)
      .key("category").value(static_cast<int>(b->category)).end_object();
  }
  j.end_array().end_object();
  id.format_table_sha256 = digest(j, hash);
  require_model_identity(id, hash);
  return id;
}

offload::loss::PlanIdentity finalize_loss_identity(
    offload::loss::PlanIdentity seed, uint64_t placement_budget_bytes,
    uint64_t stage_workspace_bytes, std::span<const size_t> planned_global_ids,
    offload::loss::DigestFn hash) {
  require_model_identity(seed, hash);
  if (!seed.plan_sha256.empty()) throw std::invalid_argument("fixed-loss identity: placement seed already finalized");
  if (stage_workspace_bytes > std::numeric_limits<uint64_t>::max() - seed.workspace_bytes)
    throw std::overflow_error("fixed-loss identity: workspace byte overflow");
  const uint64_t cells = static_cast<uint64_t>(seed.model_layers) * static_cast<uint64_t>(seed.experts);
  std::vector<size_t> unique(planned_global_ids.begin(), planned_global_ids.end());
  std::sort(unique.begin(), unique.end());
  if ((!unique.empty() && static_cast<uint64_t>(unique.back()) >= cells) ||
      std::adjacent_find(unique.begin(), unique.end()) != unique.end())
    throw std::invalid_argument("fixed-loss identity: duplicate or out-of-model planned expert");
  seed.placement_budget_bytes = placement_budget_bytes;
  seed.workspace_bytes += stage_workspace_bytes;
  JsonWriter j;
  j.begin_object().key("schema").value("vx.fixed-loss-plan.v1")
    .key("model_shard_sha256").begin_array();
  for (const auto& s : seed.model_shard_sha256) j.value(s);
  j.end_array().key("format_table_sha256").value(seed.format_table_sha256)
    .key("model_layers").value(seed.model_layers).key("experts").value(seed.experts)
    .key("placement_budget_bytes").value(seed.placement_budget_bytes)
    .key("mtp_bytes").value(seed.mtp_bytes).key("workspace_bytes").value(seed.workspace_bytes)
    .key("kv_bytes").value(seed.kv_bytes).key("planned_global_ids").begin_array();
  for (size_t i : planned_global_ids) j.value(static_cast<uint64_t>(i));
  j.end_array().end_object();
  seed.plan_sha256 = digest(j, hash);
  seed.validate();
  return seed;
}
offload::loss::PlanIdentity finalize_pipeline_loss_identity(
    offload::loss::PlanIdentity seed, std::span<const offload::loss::StagePlanRecord> stages,
    offload::loss::DigestFn hash) {
  require_model_identity(seed, hash);
  if (!seed.plan_sha256.empty() || !seed.stage_records.empty() || stages.empty())
    throw std::invalid_argument("pipeline identity: need an unfinalized model seed and all stage records");
  seed.placement_budget_bytes = seed.mtp_bytes = seed.workspace_bytes = seed.kv_bytes = 0;
  auto add = [](uint64_t& total, uint64_t n) {
    if (n > std::numeric_limits<uint64_t>::max() - total) throw std::overflow_error("pipeline identity: byte sum overflow");
    total += n;
  };
  int group_begin = 0;
  int end = 0;
  std::vector<size_t> all;
  for (size_t k = 0; k < stages.size(); ++k) {
    const auto& s = stages[k];
    const bool same_group = k > 0 && s.layer_begin == group_begin && s.layer_end == end;
    const bool next_group = s.layer_begin == end;
    if (s.device < 0 || (!same_group && !next_group) || s.layer_end <= s.layer_begin || s.layer_end > seed.model_layers)
      throw std::invalid_argument("pipeline identity: stage ranges are not an ordered full-model partition");
    if (s.mtp_bytes && s.layer_end != seed.model_layers)
      throw std::invalid_argument("pipeline identity: only terminal-group stages can own MTP");
    if (s.prefill_reserve_bytes > s.workspace_bytes || s.state_bytes > s.workspace_bytes)
      throw std::invalid_argument("pipeline identity: workspace does not include its state/prefill reservation");
    for (size_t id : s.planned_global_ids) {
      const size_t layer = id / static_cast<size_t>(seed.experts);
      if (layer < static_cast<size_t>(s.layer_begin) || layer >= static_cast<size_t>(s.layer_end))
        throw std::invalid_argument("pipeline identity: planned GLOBAL id outside its stage");
      all.push_back(id);
    }
    add(seed.placement_budget_bytes, s.placement_budget_bytes);
    add(seed.mtp_bytes, s.mtp_bytes);
    add(seed.workspace_bytes, s.workspace_bytes);
    add(seed.kv_bytes, s.kv_bytes);
    if (next_group) {
      group_begin = s.layer_begin;
      end = s.layer_end;
    }
  }
  if (end != seed.model_layers) throw std::invalid_argument("pipeline identity: stages do not cover the full model");
  std::sort(all.begin(), all.end());
  if (std::adjacent_find(all.begin(), all.end()) != all.end())
    throw std::invalid_argument("pipeline identity: duplicate planned GLOBAL id");
  seed.stage_records.assign(stages.begin(), stages.end());
  JsonWriter j;
  j.begin_object().key("schema").value("vx.fixed-loss-plan.v2-stages")
    .key("model_shard_sha256").begin_array();
  for (const auto& s : seed.model_shard_sha256) j.value(s);
  j.end_array().key("format_table_sha256").value(seed.format_table_sha256)
    .key("model_layers").value(seed.model_layers).key("experts").value(seed.experts)
    .key("placement_budget_bytes").value(seed.placement_budget_bytes)
    .key("mtp_bytes").value(seed.mtp_bytes).key("workspace_bytes").value(seed.workspace_bytes)
    .key("kv_bytes").value(seed.kv_bytes).key("stage_records").begin_array();
  for (const auto& s : stages) {
    j.begin_object().key("device").value(s.device).key("layer_begin").value(s.layer_begin).key("layer_end").value(s.layer_end)
      .key("dense_bytes").value(s.dense_bytes).key("state_bytes").value(s.state_bytes)
      .key("kv_bytes").value(s.kv_bytes).key("mtp_bytes").value(s.mtp_bytes).key("workspace_bytes").value(s.workspace_bytes)
      .key("prefill_reserve_bytes").value(s.prefill_reserve_bytes)
      .key("placement_budget_bytes").value(s.placement_budget_bytes).key("ram_budget_bytes").value(s.ram_budget_bytes)
      .key("planned_global_ids").begin_array();
    for (size_t id : s.planned_global_ids) j.value(static_cast<uint64_t>(id));
    j.end_array().end_object();
  }
  j.end_array().end_object();
  seed.plan_sha256 = digest(j, hash);
  seed.validate();
  return seed;
}

void require_stage_plan(const offload::loss::PlanIdentity& parent, const offload::loss::StagePlanRecord& actual) {
  parent.validate();
  const auto found = std::find_if(parent.stage_records.begin(), parent.stage_records.end(), [&](const auto& s) {
    return s.device == actual.device && s.layer_begin == actual.layer_begin && s.layer_end == actual.layer_end;
  });
  if (found == parent.stage_records.end() || !(*found == actual))
    throw std::invalid_argument("pipeline identity: actual stage record/order differs from the canonical parent");
}
}  // namespace vx::plan
