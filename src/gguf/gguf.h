#pragma once
// GGUF reader (format v3): metadata key/values and tensor table of a model split over shards.
// Our own implementation (no gguf-py / ggml). Files are memory-mapped read-only; parsing touches
// only the headers, tensor data is reached through the mapping when it is loaded.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "platform/platform.h"

namespace vx::gguf {

enum class ValueType : uint32_t {
  U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, BOOL = 7, STRING = 8, ARRAY = 9, U64 = 10, I64 = 11, F64 = 12,
};

struct Value {
  ValueType type = ValueType::U8;
  ValueType elem = ValueType::U8;   // element type when type == ARRAY
  int64_t i = 0;                    // integer and bool scalars
  double f = 0;                     // float scalars
  std::string s;                    // string scalar
  std::vector<int64_t> ints;        // integer / bool arrays
  std::vector<double> floats;       // float arrays
  std::vector<std::string> strings; // string arrays
  uint64_t count = 0;               // array length

  bool is_int() const;
  int64_t as_int() const;           // integer / bool scalar; throws otherwise
  double as_float() const;          // any numeric scalar
  const std::string& as_string() const;
};

struct TensorInfo {
  std::string name;
  uint32_t type = 0;                // ggml type id
  std::vector<uint64_t> shape;      // ne[0] is the fastest-moving dimension, as GGUF stores it
  uint64_t n_elems = 0;
  uint64_t offset = 0;              // relative to the shard's data start
  uint64_t abs_offset = 0;          // in the shard file
  uint64_t nbytes = 0;
  bool size_from_gap = false;       // type unknown to our table: size taken from the offsets
  int shard = 0;
};

struct Shard {
  std::filesystem::path path;
  uint64_t file_size = 0;
  uint32_t version = 0;
  uint64_t alignment = 32;
  uint64_t data_start = 0;
  std::vector<std::pair<std::string, Value>> kv;
  std::vector<TensorInfo> tensors;
  platform::MappedFile map;
};

class ModelFiles {
 public:
  // `path` is any shard of a split model ("…-00001-of-00003.gguf") or a single-file model.
  static ModelFiles open(const std::filesystem::path& path);

  const std::vector<Shard>& shards() const { return shards_; }
  const Value* kv(std::string_view key) const;      // first shard that has it
  const TensorInfo* tensor(std::string_view name) const;
  std::vector<const TensorInfo*> tensors() const;   // all, shard by shard, in file order
  const uint8_t* tensor_data(const TensorInfo& t) const;

  // Checks that every shard's tensor bytes plus header add up to the file size and that the
  // table size of every known-type tensor fits its slot. Returns a list of problems (empty = OK).
  std::vector<std::string> validate() const;

 private:
  std::vector<Shard> shards_;
  std::unordered_map<std::string, std::pair<int, size_t>> by_name_;  // name -> (shard, index)
};

Shard read_shard(const std::filesystem::path& p, int shard_index);

}  // namespace vx::gguf
