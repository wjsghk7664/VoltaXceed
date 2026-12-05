#pragma once
// CPU-only P3 table validation/remapping. The input uses model-global layers; each output uses stage-local layers.
// Validate the entire table and partition before probing/loading a GPU, including rows outside a given stage.
#include <cstddef>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/error.h"

namespace vx::multi {

struct LayerRange {
  int begin;
  int end;
};

inline void validate_layer_partition(const std::vector<LayerRange>& stages, int n_layers) {
  if (n_layers <= 0 || stages.empty()) fail("s7: positive layer count and at least one stage required");
  bool all_full = stages.size() > 1;
  for (const auto& [lb, le] : stages)
    if (lb != 0 || le != n_layers) all_full = false;
  if (all_full) return;
  int next = 0;
  for (size_t i = 0; i < stages.size(); ++i) {
    const auto [lb, le] = stages[i];
    if (lb < 0 || lb >= le || le > n_layers)
      fail("s7: invalid stage {} [{}, {}) for {} model layers", i, lb, le, n_layers);
    if (lb != next) fail("s7: stage {} begins at {}, expected {} (gap/overlap/order)", i, lb, next);
    next = le;
  }
  if (next != n_layers) fail("s7: stages end at {}, expected {} model layers", next, n_layers);
}

inline std::vector<std::string> remap_layer_topk(const std::string& text, int n_layers, int n_used,
                                                const std::vector<LayerRange>& stages) {
  validate_layer_partition(stages, n_layers);
  // S3 stores each entry in uint8_t. Preserve 1 <= k <= model's routed expert count.
  if (n_used < 1 || n_used > 255) fail("s7: P3 requires n_used in [1, 255], got {}", n_used);
  std::vector<int> table(static_cast<size_t>(n_layers), -1);
  std::istringstream in(text);
  std::string line;
  size_t line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    std::istringstream row(line);
    row >> std::ws;
    if (row.eof() || row.peek() == '#') continue;
    int layer = -1, k = -1;
    if (!(row >> layer >> k)) fail("s7: topk line {}: expected integer 'layer k'", line_no);
    row >> std::ws;
    if (!row.eof() && row.peek() != '#') fail("s7: topk line {}: unexpected trailing data", line_no);
    if (layer < 0 || layer >= n_layers) fail("s7: topk line {}: layer {} outside [0, {})", line_no, layer, n_layers);
    if (k < 1 || k > n_used) fail("s7: topk line {}: k {} outside [1, {}]", line_no, k, n_used);
    if (table[static_cast<size_t>(layer)] != -1) fail("s7: topk line {}: duplicate model layer {}", line_no, layer);
    table[static_cast<size_t>(layer)] = k;
  }
  for (int layer = 0; layer < n_layers; ++layer)
    if (table[static_cast<size_t>(layer)] == -1) fail("s7: topk missing model layer {}", layer);

  std::vector<std::string> local;
  local.reserve(stages.size());
  for (const auto& [lb, le] : stages) {
    std::string rows;
    for (int layer = lb; layer < le; ++layer)
      rows += std::to_string(layer - lb) + " " + std::to_string(table[static_cast<size_t>(layer)]) + "\n";
    local.push_back(std::move(rows));
  }
  return local;
}

}  // namespace vx::multi
