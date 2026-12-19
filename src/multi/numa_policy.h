#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vx::multi::numa {

struct StageNumaInfo {
    int device = -1;
    int numa_node = -1;
};

// Selects the NUMA node with the highest occurrence count among valid stages.
// Tie-breaker: prefer the node of the earliest stage index achieving the max count.
// This is critical on dual-socket PCIe workstations where GPUs may span NUMA nodes
// (e.g., GPU0/1 on NUMA 0, GPU2 on NUMA 1). Choosing the majority node minimizes
// cross-socket memory traffic for the dominant set of stages.
inline int pick_majority_numa_node(const std::vector<StageNumaInfo>& stages) noexcept {
    if (stages.empty()) {
        return -1;
    }

    // Collect valid numa nodes and their counts, preserving first-occurrence order for tie-breaking.
    // We use a simple O(N^2) approach to avoid heap allocation.
    // For each unique valid numa_node, count occurrences and track the first index it appears.

    int best_node = -1;
    int best_count = 0;
    int best_first_index = -1;

    for (std::size_t i = 0; i < stages.size(); ++i) {
        const int node = stages[i].numa_node;
        if (node < 0) {
            continue;
        }

        // Check if we've already processed this node as a candidate
        bool already_processed = false;
        for (std::size_t j = 0; j < i; ++j) {
            if (stages[j].numa_node == node) {
                already_processed = true;
                break;
            }
        }
        if (already_processed) {
            continue;
        }

        // Count occurrences of this node
        int count = 0;
        int first_index = -1;
        for (std::size_t k = 0; k < stages.size(); ++k) {
            if (stages[k].numa_node == node) {
                if (first_index == -1) {
                    first_index = static_cast<int>(k);
                }
                ++count;
            }
        }

        // Update best if this node has higher count, or same count but earlier first index
        if (count > best_count || (count == best_count && first_index < best_first_index)) {
            best_count = count;
            best_node = node;
            best_first_index = first_index;
        }
    }

    return best_node;
}

// Returns the device ID of the earliest stage whose numa_node matches the majority node.
// If no valid numa_node exists, returns the device of the first stage.
inline int pick_majority_numa_device(const std::vector<StageNumaInfo>& stages) noexcept {
    if (stages.empty()) {
        return -1;
    }

    const int winning_node = pick_majority_numa_node(stages);

    if (winning_node < 0) {
        return stages[0].device;
    }

    for (std::size_t i = 0; i < stages.size(); ++i) {
        if (stages[i].numa_node == winning_node) {
            return stages[i].device;
        }
    }

    // Should not reach here if winning_node >= 0 and was found in stages
    return stages[0].device;
}

// Returns true if at least two stages have valid (>= 0) and distinct numa_node values.
// Useful for detecting cross-socket configurations that may require special handling.
inline bool is_cross_socket_group(const std::vector<StageNumaInfo>& stages) noexcept {
    if (stages.size() < 2) {
        return false;
    }

    for (std::size_t i = 0; i < stages.size(); ++i) {
        const int node_i = stages[i].numa_node;
        if (node_i < 0) {
            continue;
        }
        for (std::size_t j = i + 1; j < stages.size(); ++j) {
            const int node_j = stages[j].numa_node;
            if (node_j >= 0 && node_j != node_i) {
                return true;
            }
        }
    }

    return false;
}

} // namespace vx::multi::numa
