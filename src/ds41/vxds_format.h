#pragma once
// Unified DeepSeek-V4.1-Flash ("deepseek_v41") zero-copy shard & checkpoint loader for VoltaXceed:
//   1. VTQ GGUF v3 (`VX-DeepSeek-V4.1-Flash-1214-VTQ-T2..T5`: sharded core GGUFs + DSpark + Vision + Engram sidecars)
//   2. 0-Conversion Raw HuggingFace Safetensors (`model.safetensors.index.json` + 48 `.safetensors` shards)
//   3. Legacy VXDS v1 (`*.vxds` / `*.vxengram` / `*.vxvis`, 64-byte aligned binary shards)
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vx::ds41 {

inline constexpr char kVxdsMagic[8] = {'V', 'X', 'D', 'S', '0', '0', '0', '1'};
inline constexpr uint32_t kVxdsVersion = 1;
inline constexpr uint64_t kVxdsAlign = 64;

enum class ShardKind : uint32_t {
  Unknown = 0,
  Node0Encoder = 1,
  Node1Decoder = 2,
  EngramTables = 3,
  DsparkDraft = 4,
  VisionTower = 5,
  FullSingleNode = 6,
};

enum class DType : uint32_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  // DeepSeek native block-scaled FP8 E4M3 weight stored alongside its UE8M0 scale tensor (or interleaved)
  FP8_E4M3 = 3,
  UE8M0 = 4,
  // Packed 2x E2M1 per byte (logical [N, K], stored [N, K/2] uint8; raw safetensors expert .weight = I8)
  FP4_E2M1_X2 = 5,
  // Interleaved MXFP4 block-32 (17 B/block: 1B UE8M0 + 16B E2M1x2 — matches vx::quant::nvfp::kMxfp4BlockBytes)
  MXFP4_BLK32 = 6,
  // Interleaved NVFP3 block-32 (14 B/block: 2B dual E4M3 + 12B 3-bit NL3_16 codes — matches vx::quant::nvfp::kNvfp3BlockBytes)
  NVFP3_BLK32 = 7,
  // Interleaved NVFP4 block-32 (18 B/block: 2B dual E4M3 + 16B E2M1x2 — matches vx::quant::nvfp::kNvfp4BlockBytes)
  NVFP4_BLK32 = 8,
  // Int32 / Int64 metadata tables (e.g. Engram compressed token_map, primes, multipliers)
  I32 = 9,
  I64 = 10,
  // GGUF Q8_0 (34 B per 32 weights: uint16_t d_f16 + int8_t qs[32], GGUF type = 8)
  GGUF_Q8_0 = 11,
  // Volta Planar Q8 (W_i8[N, K] + S_f16[N, K/32], 0-ULP unpacked from GGUF_Q8_0 for HMMA.884 & dp4a)
  Q8P_BLK32 = 12,
  // Volta Trellis Quantization (VTQ) 128-element super-blocks (matches GGUF custom type IDs 64..69)
  VTQ_T2 = 64,   // 34 B / 128 weights (2.125 bpw)
  VTQ_T25 = 65,  // 42 B / 128 weights (2.625 bpw)
  VTQ_T3 = 66,   // 50 B / 128 weights (3.125 bpw)
  VTQ_T35 = 67,  // 58 B / 128 weights (3.625 bpw)
  VTQ_T4 = 68,   // 66 B / 128 weights (4.125 bpw)
  VTQ_T5 = 69,   // 82 B / 128 weights (5.125 bpw)
};

inline constexpr bool is_vtq_dtype(DType dt) {
  return static_cast<uint32_t>(dt) >= static_cast<uint32_t>(DType::VTQ_T2) &&
         static_cast<uint32_t>(dt) <= static_cast<uint32_t>(DType::VTQ_T5);
}

// Codex R4 P0-1: Determine whether deferred GPU-cold execution must re-prequantize `x_dev` into
// `DevQ8Scratch::x_q8/x_sc` before running an expert of dtype `item_dt`.
// All VTQ tiers (VTQ_T2..T5) share dedicated `DevVtqScratch` and never collide with MXFP4/NVFP3;
// MXFP4_BLK32 ([0,1,2,3]) and NVFP3_BLK32 ([0,2,4,6]) share `DevQ8Scratch::x_q8` with incompatible
// packing layouts, so each non-VTQ dtype group MUST re-prequantize whenever `active_q8_dt != item_dt`.
inline constexpr bool ds41_deferred_cold_needs_q8_reprequant(DType active_q8_dt, DType item_dt) {
  return !is_vtq_dtype(item_dt) && (active_q8_dt != item_dt);
}

inline constexpr size_t vtq_block_bytes_for(DType dt) {
  switch (dt) {
    case DType::VTQ_T2: return 34;
    case DType::VTQ_T25: return 42;
    case DType::VTQ_T3: return 50;
    case DType::VTQ_T35: return 58;
    case DType::VTQ_T4: return 66;
    case DType::VTQ_T5: return 82;
    default: return 0;
  }
}

// Codex R5 P0-1: Single-source exact expert slab byte-size calculator for all supported MoE expert formats.
// Returns 0 if `dt` is not a valid expert slab format or `(dim, inter_dim)` violate block/tile alignment.
//   - MXFP4_BLK32: 17 B / 32 weights -> w1[I, D/32] + w3[I, D/32] + w2[D, I/32] = 3 * I * (D/32) * 17
//   - NVFP3_BLK32: 14 B / 32 weights -> 3 * I * (D/32) * 14
//   - VTQ_T2..T5 : blk_b / 128 weights -> canonical & QP both = 3 * I * (D/128) * blk_b
//                  (requires dim % 128 == 0 && inter_dim % 128 == 0 for [M=8 x K=128] quadpair tiles)
inline constexpr size_t ds41_expected_expert_slab_bytes(DType dt, int dim, int inter_dim) {
  if (dim <= 0 || inter_dim <= 0) return 0;
  if (dt == DType::MXFP4_BLK32 || dt == DType::NVFP3_BLK32) {
    if ((dim & 31) != 0 || (inter_dim & 31) != 0) return 0;
    const size_t blk_b = (dt == DType::MXFP4_BLK32) ? 17ULL : 14ULL;
    return 3ULL * static_cast<size_t>(inter_dim) * static_cast<size_t>(dim >> 5) * blk_b;
  }
  if (is_vtq_dtype(dt)) {
    if ((dim & 127) != 0 || (inter_dim & 127) != 0) return 0;
    const size_t blk_b = vtq_block_bytes_for(dt);
    if (blk_b == 0) return 0;
    return 3ULL * static_cast<size_t>(inter_dim) * static_cast<size_t>(dim >> 7) * blk_b;
  }
  return 0;
}

// Matches local GpuExpertPool loader (`ds41_expert_pool.cu`): `.packed` shards are valid ONLY for
// pre-packed MXFP4_BLK32 / NVFP3_BLK32; canonical VTQ experts MUST come from `.w1/.w3/.w2.weight`.
inline constexpr bool ds41_is_valid_packed_expert_dtype(DType dt) {
  return dt == DType::MXFP4_BLK32 || dt == DType::NVFP3_BLK32;
}

struct alignas(8) FileHeader {
  char magic[8];
  uint32_t version;
  uint32_t shard_kind;
  uint64_t json_len;
  uint64_t n_tensors;
  uint64_t toc_offset;
  uint64_t data_offset;
  uint64_t total_file_bytes;
  uint64_t reserved;
};
static_assert(sizeof(FileHeader) == 64, "FileHeader must be 64 bytes");

struct alignas(8) TensorDesc {
  char name[128];        // null-terminated tensor name (e.g. "layers.0.attn.wq_a.weight")
  uint32_t dtype;        // DType
  uint32_t ndim;         // 1..4
  int64_t shape[4];      // logical dimensions (unused dims = 1)
  uint64_t data_offset;  // byte offset relative to start of file (64-byte aligned)
  uint64_t nbytes;       // exact byte length in file
};
static_assert(sizeof(TensorDesc) == 184, "TensorDesc must be 184 bytes");

struct TensorView {
  std::string name;
  DType dtype = DType::F32;
  uint32_t ndim = 0;
  int64_t shape[4] = {1, 1, 1, 1};
  uint64_t file_offset = 0;      // exact byte offset from start of mapped file
  uint64_t nbytes = 0;
  const uint8_t* ptr = nullptr;  // populated when mapped
  int fd = -1;                   // underlying OS fd (>= 0 on Linux when backed by a file, for pread / fadvise)
};

enum class SourceFormat : uint32_t {
  Unknown = 0,
  Vxds = 1,
  VtqGguf = 2,
  RawSafetensors = 3,
};

struct ResolvedDs41Paths {
  SourceFormat format = SourceFormat::Unknown;
  std::vector<std::filesystem::path> core_paths;  // 1..N core files (or 1 raw safetensors dir)
  std::filesystem::path dspark_path;
  std::filesystem::path engram_path;
  std::filesystem::path vision_path;
  std::filesystem::path tokenizer_path;           // dir with tokenizer.json or GGUF file
  std::filesystem::path popularity_path;
  std::filesystem::path engram_meta_bin_path;
};

struct ResolveDs41Options {
  bool discover_dspark = true;
  bool discover_engram = true;
  bool discover_vision = true;
};

// Fast non-mmap check used by CLI / Serve router to dispatch DeepSeek-V4.1 models automatically.
bool is_deepseek_v41_model_path(const std::filesystem::path& path);

// Auto-discover all core shards + requested DSpark/Engram/Vision sidecars + bundled popularity/engram_meta assets.
bool resolve_deepseek_v41_paths(const std::filesystem::path& input_path,
                                ResolvedDs41Paths* out,
                                std::string* err = nullptr,
                                const ResolveDs41Options& opts = ResolveDs41Options{});

class VxdsShard {
 public:
  VxdsShard() = default;
  ~VxdsShard();
  VxdsShard(const VxdsShard&) = delete;
  VxdsShard& operator=(const VxdsShard&) = delete;
  VxdsShard(VxdsShard&& other) noexcept;
  VxdsShard& operator=(VxdsShard&& other) noexcept;

  // Unified entry point: opens a `.vxds` / `.vxengram` / `.vxvis`, a `.gguf` file, a VTQ GGUF directory,
  // or a 0-conversion Raw HuggingFace Safetensors directory or explicit `model.safetensors[.index.json]` file!
  bool open_any(const std::filesystem::path& path,
                std::string* err = nullptr,
                const std::filesystem::path& engram_meta_bin_opt = {});

  // Attach an additional `.vxds` or `.gguf` shard into this unified index.
  // When `allow_override == true`, tensors in `path` cleanly override matching tensor names already loaded
  // (priority overlay mode, e.g. hot-VTQ_T3 expert overlay on top of a base VTQ_T2 checkpoint).
  bool open_extra_any(const std::filesystem::path& path, std::string* err = nullptr, bool allow_override = false);

  // Legacy `.vxds` open/open_extra (delegates to open_any / open_extra_any when non-VXDS is passed!).
  bool open(const std::filesystem::path& path, std::string* err = nullptr);
  bool open_extra(const std::filesystem::path& path, std::string* err = nullptr, bool allow_override = false);

  // Specific format loaders
  bool open_gguf(const std::filesystem::path& path, std::string* err = nullptr);
  bool open_extra_gguf(const std::filesystem::path& path, std::string* err = nullptr, bool allow_override = false);
  // Opens a Raw Safetensors directory (auto: index.json -> model.safetensors) or an explicit
  // `model.safetensors.index.json` / `*.safetensors` entrypoint file without overriding the chosen entrypoint.
  bool open_safetensors_dir(const std::filesystem::path& dir_or_entry_path,
                            const std::filesystem::path& engram_meta_bin_opt = {},
                            std::string* err = nullptr);

  // In-memory streamed shard builder (used by 2-Node PP worker `vx ds41-pp-worker` for 0-disk 1-hop RDMA loading).
  void open_memory_begin(SourceFormat fmt,
                         ShardKind kind = ShardKind::Node1Decoder,
                         const std::string& label = "<memory>");
  bool add_memory_tensor(const std::string& name, DType dtype, uint32_t ndim,
                         const int64_t shape[4], std::vector<uint8_t>&& data,
                         bool allow_override = false);
  void open_memory_finish();
  // Release owned memory buffers after GPU VRAM upload, preserving any pointers in `keep_ptrs` (e.g. cold raw refs).
  void release_memory_buffers(const std::unordered_set<const uint8_t*>* keep_ptrs = nullptr);
  bool is_memory_backed() const { return memory_backed_ || !mem_bufs_.empty(); }

  // Evict OS page-cache pages backing routed expert tensors (`.experts.` / `_exps.`) after VRAM + NUMA packing.
  // Never touches `engram.embed` or dense tensors.
  void evict_expert_mmap_pages() const;

  void close();

  bool is_open() const { return !tensors_.empty() || base_ != nullptr; }
  SourceFormat source_format() const { return format_; }
  ShardKind kind() const { return kind_; }
  const std::string& metadata_json() const { return meta_json_; }
  const std::filesystem::path& path() const { return path_; }
  uint64_t file_bytes() const { return size_; }
  const uint8_t* base_ptr() const { return base_; }

  const std::vector<TensorView>& tensors() const { return tensors_; }
  const TensorView* find(const std::string& name) const;
  const TensorView& require(const std::string& name) const;

  static const char* dtype_name(DType dt);
  static const char* shard_kind_name(ShardKind k);
  static const char* source_format_name(SourceFormat f);

 private:
  struct ExtraMapping {
    uint8_t* base = nullptr;
    uint64_t size = 0;
    int fd = -1;
    void* win_file = nullptr;
    void* win_map = nullptr;
  };

  bool map_file_ro(const std::filesystem::path& p, ExtraMapping* out, std::string* err);
  void unmap_one(ExtraMapping* em);
  bool parse_vxds_mapping(const ExtraMapping& em, const std::filesystem::path& p, bool is_primary, std::string* err,
                          bool allow_override = false);
  bool parse_gguf_mapping(const ExtraMapping& em, const std::filesystem::path& p, bool is_primary, std::string* err,
                          bool allow_override = false);
  bool attach_engram_meta_bin(const std::filesystem::path& meta_bin_path, std::string* err);
  void add_tensor_if_absent(TensorView&& tv);
  bool add_tensor_unique(TensorView&& tv, const std::filesystem::path& src_path, std::string* err);
  void add_tensor_override(TensorView&& tv, std::vector<std::pair<size_t, TensorView>>* saved_overrides);

  std::filesystem::path path_;
  SourceFormat format_ = SourceFormat::Unknown;
  ShardKind kind_ = ShardKind::Unknown;
  std::string meta_json_;
  std::vector<TensorView> tensors_;
  std::unordered_map<std::string, size_t> index_;
  uint8_t* base_ = nullptr;
  uint64_t size_ = 0;
  int fd_ = -1;
  void* win_file_ = nullptr;
  void* win_map_ = nullptr;
  std::vector<ExtraMapping> extras_;
  std::vector<uint8_t> meta_blob_;  // holds `deepseek_v41_engram_meta.bin` when opening raw Safetensors
  std::vector<std::vector<uint8_t>> mem_bufs_;
  bool memory_backed_ = false;
  uint32_t expected_split_count_ = 0;
  std::vector<uint8_t> seen_split_nos_;
};

// Locate a bundled DeepSeek-V4.1 asset (e.g. `deepseek_v41_engram_meta.bin`, `deepseek_v41_popularity_L0_39.bin`)
// checking: explicit env override (`env_name`), `model_dir`, `VX_ASSETS_DIR`, `./assets`, and executable-relative
// `assets/` or `share/voltaxceed/assets/` (installed & Docker layouts).
std::filesystem::path find_bundled_asset(const std::filesystem::path& model_dir,
                                         const char* env_name,
                                         const char* filename);

}  // namespace vx::ds41
