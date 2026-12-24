#pragma once
// Multi-GPU Pipeline Parallelism (`PP`) backend declarations and stage partitioning (`src/dense/engine/pp_engine.cu`).
#include <memory>
#include <utility>
#include <vector>

#include "dense/engine/engine_backend.h"

namespace axd::engine {

// Partition `n_layer` contiguous transformer layers across `cfg.devices`, honoring explicit
// heterogeneous `split_plan.per_device_budgets` when valid, then `split_plan.layer_device`,
// else balanced fallback. Works for both physical multi-GPU and virtual multi-rank configs.
inline std::vector<std::pair<int, StageSlice>> compute_pipeline_stages(
    int n_layer, const plan::SplitPlan& split_plan, const EngineConfig& cfg) {
  std::vector<std::pair<int, StageSlice>> out;
  const int n_dev = static_cast<int>(cfg.devices.size());
  if (n_dev <= 1 || n_layer <= 0) return out;

  if (static_cast<int>(split_plan.per_device_budgets.size()) == n_dev) {
    bool budgets_ok = true;
    int expected_l = 0;
    for (int i = 0; i < n_dev; ++i) {
      const auto& b = split_plan.per_device_budgets[static_cast<size_t>(i)];
      if (b.device != cfg.devices[static_cast<size_t>(i)] ||
          b.layer_begin != expected_l || b.layer_end <= b.layer_begin || b.layer_end > n_layer) {
        budgets_ok = false;
        break;
      }
      expected_l = b.layer_end;
    }
    if (budgets_ok && expected_l == n_layer) {
      for (int i = 0; i < n_dev; ++i) {
        const auto& b = split_plan.per_device_budgets[static_cast<size_t>(i)];
        StageSlice sl;
        sl.l_begin = b.layer_begin;
        sl.l_end = b.layer_end;
        sl.is_first = (i == 0);
        sl.is_last = (i + 1 == n_dev);
        out.emplace_back(b.device, sl);
      }
      return out;
    }
  }

  std::vector<int> counts(static_cast<size_t>(n_dev), 0);
  bool plan_ok = (static_cast<int>(split_plan.layer_device.size()) == n_layer);
  if (plan_ok) {
    int cur_idx = 0;
    for (int l = 0; l < n_layer; ++l) {
      const int dev = split_plan.layer_device[static_cast<size_t>(l)];
      while (cur_idx + 1 < n_dev && cfg.devices[static_cast<size_t>(cur_idx)] != dev) ++cur_idx;
      if (cfg.devices[static_cast<size_t>(cur_idx)] != dev) {
        plan_ok = false;
        break;
      }
      ++counts[static_cast<size_t>(cur_idx)];
    }
    for (int c : counts) {
      if (c <= 0) plan_ok = false;
    }
  }
  if (!plan_ok) {
    counts.assign(static_cast<size_t>(n_dev), 0);
    for (int l = 0; l < n_layer; ++l) ++counts[static_cast<size_t>((l * n_dev) / n_layer)];
  }
  int cursor = 0;
  for (int i = 0; i < n_dev; ++i) {
    if (counts[static_cast<size_t>(i)] <= 0) continue;
    StageSlice sl;
    sl.l_begin = cursor;
    sl.l_end = cursor + counts[static_cast<size_t>(i)];
    cursor = sl.l_end;
    out.emplace_back(cfg.devices[static_cast<size_t>(i)], sl);
  }
  if (!out.empty()) {
    for (size_t i = 0; i < out.size(); ++i) {
      out[i].second.is_first = (i == 0);
      out[i].second.is_last = (i + 1 == out.size());
    }
  }
  return out;
}

std::unique_ptr<EngineBackend> make_pipeline_engine_backend(
    std::vector<std::unique_ptr<EngineBackend>> stages,
    const plan::SplitPlan& full_plan);

}  // namespace axd::engine
