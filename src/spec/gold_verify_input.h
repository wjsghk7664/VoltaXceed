#pragma once
// One caller adapter for the original gold-prefix TF set. No proposal generation or new target definition.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include "spec/tree.h"

namespace vx::spec::gold_tf {
inline DraftTree make_chain(const std::vector<int32_t>& tokens, size_t first, size_t count) {
  if (!count || first >= tokens.size() || count > tokens.size() - first ||
      first > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      count > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
    throw std::invalid_argument("gold verify: invalid fixed corpus slice");
  DraftTree t;
  t.root_pos = static_cast<int32_t>(first);
  t.nodes.resize(count);
  for (size_t j = 0; j < count; ++j) {
    auto& node = t.nodes[j];
    node.id = static_cast<int32_t>(j);
    node.token = tokens[first + j];
    node.parent = j ? static_cast<int32_t>(j - 1) : -1;
    node.depth = static_cast<int32_t>(j);
    if (j + 1 < count) {
      node.children.push_back(static_cast<int32_t>(j + 1));
      node.order = node.children;
      node.expanded = true;
    }
    if (j) t.inclusion.push_back(static_cast<int32_t>(j));
  }
  return t;
}
}  // namespace vx::spec::gold_tf
