#pragma once
// Zero-friction local bundle auto-discovery (GGUF single/split + FITQ 1.0),
// Hugging Face `hf:org/repo[:quant]` atomic pull hub, TOML/JSON config loader,
// strict CLI parsing helpers, and Levenshtein typo suggestions for CUDAXceed Dense.

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace axd::cli {

enum class GgufRole : uint8_t {
  Unknown = 0,
  MainModel = 1,
  DFlashDrafter = 2,
  VisionMmproj = 3,
  LoraAdapter = 4,
};

struct DiscoveredBundle {
  std::filesystem::path model_path;    // Primary .gguf (shard 1 for split GGUF) or .fitq file
  std::filesystem::path drafter_path;  // Auto-discovered DFlash / MTP drafter (optional)
  std::filesystem::path vision_path;   // Auto-discovered mmproj vision projector (optional)
  std::string model_id;                // Clean alias / invariant display ID derived from bundle
  std::string display_name;            // Short base stem (without -00001-of-NNNNN for split GGUF)
  std::string quant_tag;               // Inferred quant tag (e.g., Q4_K_M, FITQ_T3P5, VTQ_T3P5)
  std::string architecture;            // GGUF general.architecture (when readable)
  std::string source_dir;              // Canonical directory holding primary model file
  uint64_t total_bytes = 0;            // Combined size across shards / primary model file
  int shard_count = 1;                 // >1 for split GGUF bundles
  std::vector<std::filesystem::path> shard_paths;  // Exact verified 1-per-index shard paths when shard_count > 1
  bool is_fitq = false;                // True when model_path is a FITQ 1.0 container
};

struct CachedBundleInfo {
  std::string id;
  std::filesystem::path dir;
  DiscoveredBundle bundle;
  int64_t modified_unix = 0;
};

struct HfSpec {
  std::string repo;           // "org/repo"
  std::string quant_filter;   // Optional ":Q4_K_M" or ":FITQ" filter (empty = auto)
  std::string revision = "main";
  bool explicit_revision = false;  // True when user explicitly passed `@rev` / `@tag` / `@sha`
  bool valid = false;
};

struct PullOptions {
  std::filesystem::path cache_dir;
  std::string hf_token;
  std::string api_base = "https://huggingface.co";
  bool verify_sha256 = true;
  bool force_redownload = false;
  bool quiet = false;
};

struct PullResult {
  bool ok = false;
  std::string error;
  DiscoveredBundle bundle;
  std::filesystem::path bundle_dir;
  std::vector<std::string> downloaded_files;
  std::vector<std::string> skipped_files;
};

// Default model cache directory:
//   $VX_CACHE_DIR -> $AXD_CACHE_DIR -> $BXD_CACHE_DIR
//   -> %LOCALAPPDATA%/CUDAXceed/models (Windows)
//   -> $XDG_CACHE_HOME/cudaxceed/models or $HOME/.cache/cudaxceed/models (POSIX)
std::filesystem::path resolve_cache_dir(const std::filesystem::path& override_dir = {});

// Parse `hf:org/repo[:quant]` or `org/repo[:quant]` (rejects existing local paths / drive letters).
HfSpec parse_hf_spec(std::string_view spec);

// Inspect GGUF header metadata (read-only mmap) with filename fallback to classify role.
GgufRole classify_gguf_role(const std::filesystem::path& path,
                            std::string* out_arch = nullptr,
                            std::string* out_quant_hint = nullptr);

// Auto-discover model (.gguf single/split OR .fitq) + compatible sibling drafter + vision mmproj
// from a file, directory, or cached bundle name.
// When `preferred_filter` is non-empty, only models matching that exact split/filter are considered.
DiscoveredBundle discover_local_bundle(const std::filesystem::path& input_path,
                                       bool disable_drafter = false,
                                       bool disable_vision = false,
                                       const std::filesystem::path& cache_dir = {},
                                       std::string_view preferred_filter = {});

// Scan a `--models-dir` directory (root + direct child subdirectories) for all runnable .gguf and .fitq bundles.
// Uses OS canonical paths, `(base_stem, shard_total)` split completeness validation, and invariant shard-1 stem IDs.
std::vector<DiscoveredBundle> scan_models_dir(const std::filesystem::path& dir,
                                              bool disable_drafter = false,
                                              bool disable_vision = false);

// List all cached bundles in cache_dir (sorted newest first).
std::vector<CachedBundleInfo> list_cached_bundles(const std::filesystem::path& cache_dir = {});

// Remove a cached bundle by exact listed ID, unambiguous qualified alias, or explicit `hf:org/repo`.
// Refuses ambiguous queries or repository/model-ID collisions rather than deleting the wrong bundle.
bool remove_cached_bundle(std::string_view query,
                          std::string& removed_id_out,
                          std::string& err_out,
                          const std::filesystem::path& cache_dir = {});

// Pull a model bundle from Hugging Face (`hf:org/repo[:quant]`) via argv-safe `curl` (`-K -` auth stdin),
// immutable 40-hex commit pinning, split shard expansion, SHA-256 + LFS OID cross-verification,
// and atomic multi-file transactional commit with rollback.
PullResult pull_hf_model(std::string_view spec, const PullOptions& opts = {});

// Atomic pull & split-selection hardening primitives (used by pull_hf_model and unit tests).
std::vector<std::string> expand_and_validate_split_selection(
    const std::vector<std::string>& all_repo_files,
    const std::vector<std::string>& initial_selected);

std::string resolve_verified_expected_sha(std::string_view sha256sums_hex,
                                          std::string_view lfs_oid_hex,
                                          bool verify_enabled,
                                          std::string_view filename);

void require_verifiable_pull_identity(std::string_view expected_sha_hex,
                                      std::string_view provenance_token,
                                      std::string_view filename);

void commit_staged_files_atomic(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& swaps,
    const std::vector<std::filesystem::path>& removals = {});

// Streaming SHA-256 hex digest of a file (returns empty string on I/O failure).
std::string sha256_file_hex(const std::filesystem::path& path);

// Load `.toml` or `.json` server/CLI configuration into flat `key -> value` pairs (normalized with `-`).
bool load_config_file(const std::filesystem::path& path,
                      std::map<std::string, std::string>& out_kv,
                      std::string& err_out);

// Strict numeric & flag parsers (throw std::runtime_error on invalid input).
int parse_strict_int_flag(std::string_view raw, const char* flag_name);
double parse_strict_double_flag(std::string_view raw, const char* flag_name);

// Parse `--ctx` flag: accepts positive integer or `"auto"` (returns true and sets out_auto=true).
bool parse_ctx_flag(std::string_view raw, int& out_ctx, bool& out_auto, std::string& err_out);

// Parse `--tensor-split` / `--gpu-share`: accepts `"auto"`, comma-separated (`75,25`),
// or colon-separated (`70:30`) positive weights. Normalizes weights to sum to 1.0 (empty vector for `"auto"`).
bool parse_tensor_split_flag(std::string_view raw,
                             std::vector<double>& out_weights,
                             bool& out_auto,
                             std::string& err_out);

// Damerau-Levenshtein edit distance & closest flag/subcommand suggestion (`did you mean '...'?`).
size_t levenshtein_distance(std::string_view a, std::string_view b);
std::string suggest_closest_flag(std::string_view unknown,
                                 const std::vector<std::string>& known,
                                 size_t max_dist = 3);

// Human-readable byte size formatter (e.g., "14.2 GB").
std::string format_bytes(uint64_t bytes);

}  // namespace axd::cli
