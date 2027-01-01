#pragma once
// Native Morrowmake FITQ 2.0 Container Reader & Validator.
//
// Implements FORMAT.md §§1–7 (container version 2, standard Hugging Face sharded safetensors
// + compact canonical fitq_manifest.json + model.safetensors.index.json):
//   - Zero-copy MappedFile mapping across single-shard and multi-shard .safetensors files
//   - Strict 256-byte header/tensor alignment and 16 KiB shard-size alignment + zero-pad verification
//   - Strict duplicate-key-rejecting RFC 8259 JSON parsing + meta schema & fail-closed guards
//     (meta.names, meta.partial, meta.trim, meta.required_features, meta.a8_block_size,
//      forbidden meta.sizes/meta.stats, meta.source_files filename safety + SHA-256)
//   - All 6 orthogonal storage kinds (packed, plain8, int8row, packedrow, exact, signs) and
//     unconditional refusal of legacy FITQ 1.0 codes (t2..t6) and retired kinds
//   - Cryptographic verification: meta.signature, normative float-free meta.weights_sha256,
//     lazy per-tensor verify_tensor_sha256(name), and full verify_all()
//   - Zero-copy typed raw pointer accessors and reference FP32 decoding / FP64->FP32 unrotation
//
// Host-only (zero CUDA dependencies); compiles cleanly on Linux (GCC 13+) and Windows (MSVC 2022+).

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "fitq/fitq2_codec.h"
#include "platform/platform.h"

namespace vx::fitq2 {

inline constexpr uint64_t kFitq2AlignBytes = 256ULL;
inline constexpr uint64_t kFitq2ShardAlignBytes = 16384ULL;
inline constexpr const char* kFitq2ManifestName = "fitq_manifest.json";
inline constexpr const char* kFitq2TileOrder = "input_major";

enum class StorageKind : uint8_t {
  Packed = 0,
  Plain8 = 1,
  Int8Row = 2,
  PackedRow = 3,
  Exact = 4,
  Signs = 5,
  Unknown = 6,
};

enum class ExactDtype : uint8_t {
  BOOL = 0,
  U8,
  I8,
  U16,
  I16,
  U32,
  I32,
  U64,
  I64,
  F16,
  BF16,
  F32,
  F64,
  F8_E4M3,
  F8_E5M2,
  Unknown,
};

const char* storage_kind_name(StorageKind k);
bool is_retired_storage_kind(std::string_view kind_name);
const char* exact_dtype_name(ExactDtype d);
ExactDtype parse_exact_dtype(std::string_view name);
size_t exact_dtype_bytes(ExactDtype d);

// Exact IEEE-754 / BF16 / OCP FP8 scalar conversions.
float f16_bits_to_f32(uint16_t bits);
float bf16_bits_to_f32(uint16_t bits);
float f8_e4m3_to_f32(uint8_t v);
float f8_e5m2_to_f32(uint8_t v);

// Normative float-free FITQ 2.0 weights_sha256 helpers (FORMAT.md §1.2).
// Accepts JSON object strings for `meta.tensor_sha256` and `tensors` (omitting "parts"/"shard" and
// replacing numeric "unit" with 8-char lowercase big-endian IEEE-754 binary32 hex).
std::string canonical_weights_preimage_v2(std::string_view tensor_sha256_json,
                                          std::string_view tensors_json);
std::string compute_weights_sha256_v2(std::string_view tensor_sha256_json,
                                      std::string_view tensors_json);

// Returns true iff `path` is a directory containing `fitq_manifest.json` with `"format":"FITQ"` and `"version":2`.
// Never throws.
bool is_fitq2_dir(const std::filesystem::path& path);

// Returns true iff `path` is either a FITQ 2.0 directory (`is_fitq2_dir`) or a regular file named
// `fitq_manifest.json` containing `"format":"FITQ"` and `"version":2`. Never throws.
bool is_fitq2_path(const std::filesystem::path& path);

struct ShardDescriptor {
  std::string file;
  uint64_t bytes = 0;
  uint64_t data_offset = 0;
  std::string sha256;
  std::string group;  // optional writer storage group
};

struct PartLocation {
  std::string st_name;
  uint64_t file_offset = 0;  // absolute byte offset inside the shard's MappedFile
  uint64_t nbytes = 0;
};

struct TensorRecord {
  std::string name;
  StorageKind kind = StorageKind::Unknown;
  int layer = -1;
  std::string role;
  std::vector<int64_t> shape;
  int shard = 0;  // 0-based index into Fitq2Model::shards()
  std::map<std::string, PartLocation> parts;
  std::string tensor_sha256;

  // Code fields (packed / packedrow)
  Fitq2Code code = Fitq2Code::None;
  std::string effort;
  float unit = 0.0f;
  std::string tile_order;  // "input_major" on packed

  // Rotation fields (packed / plain8)
  int rot_in = 1;
  int rot_out = 1;
  std::string sign_in;  // empty when rot_in == 1

  // Exact dtype (exact)
  ExactDtype dtype = ExactDtype::Unknown;

  // Signs fields (signs)
  int64_t n = 0;
  int block = 1;

  // Fast typed part locations
  bool has_streams = false;
  PartLocation streams{};
  bool has_u8 = false;
  PartLocation u8{};
  bool has_s_row = false;
  PartLocation s_row{};
  bool has_scale = false;
  PartLocation scale{};
  bool has_out_signs = false;
  PartLocation out_signs{};
  bool has_data = false;
  PartLocation data{};
  bool has_bits = false;
  PartLocation bits{};
};

struct ModelNames {
  std::string embedding;
  std::string experts;
  std::string head;
  std::string layers;
};

struct SourceFileEntry {
  uint64_t bytes = 0;
  std::string sha256;
};

struct OpenOptions {
  // Partial / trimmed checkpoints are non-complete models and MUST fail closed by default.
  bool allow_partial = false;
  bool allow_trim = false;

  // Integrity & value verification knobs on open().
  // Note: meta.signature, meta.weights_sha256, safetensors headers/alignment/contiguity,
  // index weight_map, and all schema rules ALWAYS run on open().
  bool verify_shard_hashes = false;
  bool verify_tensor_hashes = false;
  bool verify_source_files = true;
  bool verify_values = false;
  bool verify_pad_zeros = true;
};

class Fitq2Model {
 public:
  static bool is_fitq2_dir(const std::filesystem::path& path);
  static bool is_fitq2_path(const std::filesystem::path& path);

  // Opens a FITQ 2.0 model folder, `fitq_manifest.json`, or shard `.safetensors` beside `fitq_manifest.json`.
  // Refuses legacy `.fitq` binaries, ambiguous folders, and any FORMAT.md violation by throwing vx::Error.
  static Fitq2Model open(const std::filesystem::path& path, const OpenOptions& opt = {});

  const std::filesystem::path& folder() const { return folder_; }
  const std::filesystem::path& manifest_path() const { return manifest_path_; }
  uint64_t manifest_bytes() const { return manifest_text_.size(); }
  const std::string& manifest_text() const { return manifest_text_; }

  const std::string& snapshot() const { return snapshot_; }
  const std::string& tile_order() const { return tile_order_; }
  const std::string& signature() const { return signature_; }
  const std::string& weights_sha256() const { return weights_sha256_; }
  const std::string& model_type() const { return model_type_; }
  const std::string& config_sha256() const { return config_sha256_; }
  const std::string& meta_model_json() const { return meta_model_json_; }
  const std::string& meta_drafter_json() const { return meta_drafter_json_; }
  const ModelNames& names() const { return names_; }
  const std::vector<ShardDescriptor>& shards() const { return shards_; }
  const std::map<std::string, SourceFileEntry>& source_files() const { return source_files_; }

  bool is_partial() const { return is_partial_; }
  const std::vector<int>& partial_layers() const { return partial_layers_; }
  bool partial_ends() const { return partial_ends_; }
  bool is_trimmed() const { return is_trimmed_; }

  // Returns std::nullopt when meta.a8_block_size is explicitly null (whole-token A8); defaults to 128 when absent.
  std::optional<int> a8_block_size() const { return a8_block_size_; }
  int64_t effective_a8_block_size(int64_t K) const {
    return vx::fitq2::effective_a8_block_size(K, a8_block_size_.value_or(0));
  }

  const TensorRecord* find(std::string_view name) const;
  const TensorRecord& require(std::string_view name) const;
  const std::vector<TensorRecord>& records() const { return records_; }
  size_t num_tensors() const { return records_.size(); }

  const platform::MappedFile& shard_mapping(size_t shard_idx) const;

  // ---- Zero-copy raw pointer accessors ----
  const uint8_t* part_bytes(const TensorRecord& rec, const PartLocation& loc) const;
  const uint8_t* part_bytes(const TensorRecord& rec, std::string_view part_name, uint64_t* out_nbytes = nullptr) const;

  const uint32_t* streams_ptr(const TensorRecord& rec) const;
  const float* s_row_ptr(const TensorRecord& rec) const;
  const uint32_t* out_signs_ptr(const TensorRecord& rec) const;
  const uint8_t* out_signs_bytes(const TensorRecord& rec) const;
  const uint8_t* u8_ptr(const TensorRecord& rec) const;
  const uint16_t* scales_ptr(const TensorRecord& rec) const;
  const uint8_t* data_ptr(const TensorRecord& rec) const;
  const uint32_t* signs_bits_ptr(const TensorRecord& rec) const;
  const uint8_t* signs_bits_bytes(const TensorRecord& rec) const;

  const uint32_t* streams_ptr(std::string_view name) const { return streams_ptr(require(name)); }
  const float* s_row_ptr(std::string_view name) const { return s_row_ptr(require(name)); }
  const uint32_t* out_signs_ptr(std::string_view name) const { return out_signs_ptr(require(name)); }
  const uint8_t* u8_ptr(std::string_view name) const { return u8_ptr(require(name)); }
  const uint16_t* scales_ptr(std::string_view name) const { return scales_ptr(require(name)); }
  const uint8_t* data_ptr(std::string_view name) const { return data_ptr(require(name)); }
  const uint32_t* signs_bits_ptr(std::string_view name) const { return signs_bits_ptr(require(name)); }

  // ---- Cryptographic & value verification ----
  // Lazy per-tensor SHA-256 verification for serving loaders. Throws vx::Error on mismatch.
  void verify_tensor_sha256(std::string_view name) const;
  void verify_tensor_sha256(const TensorRecord& rec) const;
  // Verifies one shard file's SHA-256 against meta.shards[shard_idx].sha256.
  void verify_shard_sha256(size_t shard_idx) const;
  // Verifies one companion file listed in meta.source_files (byte-exact size & SHA-256).
  void verify_source_file(std::string_view filename) const;
  // Verifies one tensor's value invariants (finite normal FP32 s_row, finite non-zero FP16 scale,
  // zero unused sign bits, packedrow tail pad bits, BOOL in {0, 1}).
  void check_record_values(const TensorRecord& rec) const;
  // Full offline verifier: checks every shard SHA-256, every pad zero span, every tensor SHA-256,
  // every tensor's value invariants, and every meta.source_files entry. Throws vx::Error on first violation.
  void verify_all() const;

  // ---- Reference decoders (for conformance testing and CPU bring-up) ----
  // Decodes a `packed` matrix's input-major [K/16, N/16, W] tiles to row-major [N, K] unsigned q codes.
  void decode_packed_q_u8(const TensorRecord& rec, std::vector<uint8_t>& out_q) const;
  void decode_packed_rotated_f32(const TensorRecord& rec, float* out_f32) const;
  void decode_plain8_rotated_f32(const TensorRecord& rec, float* out_f32) const;
  void decode_int8row_row_f32(const TensorRecord& rec, int64_t row_idx, float* out_f32) const;
  void decode_packedrow_row_f32(const TensorRecord& rec, int64_t row_idx, float* out_f32) const;

  // Decodes any tensor kind to flat row-major FP32. When `unrotate == true`, applies FP64->FP32
  // unrotation W = diag(s_out) H_{rot_out} W_tilde H_{rot_in} diag(s_in) for packed/plain8 matrices.
  void decode_tensor_to_fp32(const TensorRecord& rec, std::vector<float>& out_f32, bool unrotate = true) const;
  void decode_tensor_to_fp32(std::string_view name, std::vector<float>& out_f32, bool unrotate = true) const {
    decode_tensor_to_fp32(require(name), out_f32, unrotate);
  }
  std::vector<float> decode_tensor_to_fp32(std::string_view name, bool unrotate = true) const {
    std::vector<float> out;
    decode_tensor_to_fp32(require(name), out, unrotate);
    return out;
  }

 private:
  struct PadSpan {
    size_t shard_idx = 0;
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
    std::string name;
  };

  std::filesystem::path folder_;
  std::filesystem::path manifest_path_;
  std::string manifest_text_;

  std::string snapshot_;
  std::string tile_order_;
  std::string signature_;
  std::string weights_sha256_;
  std::string model_type_;
  std::string config_sha256_;
  std::string meta_model_json_;
  std::string meta_drafter_json_;
  ModelNames names_;
  std::vector<ShardDescriptor> shards_;
  std::vector<platform::MappedFile> shard_maps_;
  std::vector<PadSpan> pad_spans_;
  std::map<std::string, SourceFileEntry> source_files_;

  bool is_partial_ = false;
  std::vector<int> partial_layers_;
  bool partial_ends_ = false;
  bool is_trimmed_ = false;
  std::optional<int> a8_block_size_ = 128;

  std::vector<TensorRecord> records_;  // sorted by tensor name
  std::unordered_map<std::string, size_t> by_name_;
};

}  // namespace vx::fitq2
