#pragma once
// GGUF v3 single-file and multi-shard (`*-00001-of-0000N.gguf`) writer.
// Compatible with `vx::gguf::ModelFiles::open` and standard GGUF split metadata
// (`split.no`, `split.count`, `split.tensors.count`).
#include <cstdint>
#include <filesystem>
#include <functional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gguf/gguf.h"

namespace vx::gguf {

struct OutTensorSlice {
  std::string name;
  std::vector<uint64_t> shape;  // GGUF order: shape[0] is fastest-moving innermost dimension
  uint32_t type = 0;
  uint64_t nbytes = 0;
  const uint8_t* raw_data = nullptr;                   // Optional direct memory pointer
  std::function<void(std::ostream&)> stream_writer;    // Used when `raw_data == nullptr`
};

// Parses human byte size suffixes ("0", "500M", "20G", "4GiB", "1048576"). Returns 0 for single-file mode.
uint64_t parse_split_size_bytes(std::string_view spec);

// Formats shard path `<stem>-00001-of-0000N.gguf` (1-based `shard_idx_1based` in `[1, shard_count]`).
std::filesystem::path format_split_shard_path(const std::filesystem::path& base_out_path,
                                              int shard_idx_1based,
                                              int shard_count);

// Writes a single GGUF file (when `split_max_bytes == 0` or 1 shard suffices) or `N >= 2` split shards.
// Returns the ordered list of written file paths.
std::vector<std::filesystem::path> write_gguf_file_or_shards(
    const std::filesystem::path& out_path,
    const std::vector<std::pair<std::string, Value>>& base_kvs,
    const std::vector<OutTensorSlice>& tensors,
    uint64_t split_max_bytes = 0,
    uint64_t alignment = 32);

}  // namespace vx::gguf
