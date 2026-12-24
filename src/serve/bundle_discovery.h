#pragma once
// Self-contained host-only model bundle discovery, cache management (`vx list` / `vx rm`),
// `--models-dir` Router Mode scanning, `.toml`/`.json` config loading, and Levenshtein CLI
// typo suggestions for the unified CUDAXceed server (`vx`).
// Intentionally has zero dependency on `src/dense/` so `CX_ENABLE_DENSE_MODELS=0` builds cleanly.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace vx::serve {

struct DiscoveredServeBundle {
  std::filesystem::path model_path;    // Primary .gguf (shard 1), .fitq file, or DS41 model directory
  std::filesystem::path drafter_path;  // Auto-discovered .vxd / GGUF MTP / Gemma 4 HF DFlash drafter (optional)
  std::filesystem::path dflash_dir;    // Auto-discovered Qwen HF DFlash2 directory (routed to DFlash2 path, never GGUF MTP)
  std::filesystem::path vision_path;   // Auto-discovered verified-compatible sibling mmproj vision projector (optional)
  std::vector<std::filesystem::path> shard_paths;  // Exact verified 1-per-index shard paths (1..N) for split GGUF
  std::string model_id;                // Stable canonical ID (<subdir>/<stem> in subdirs, shard-1 stem for splits)
  std::string display_name;            // Short base stem (without -00001-of-NNNNN for split GGUF)
  std::string source_dir;              // Canonical directory holding primary model file
  std::string quant_tag;               // Inferred quantization tag (e.g., Q4_K_M, FITQ_T3P5)
  uint64_t total_bytes = 0;            // Combined size across shards / primary file
  int shard_count = 1;                 // >1 for split GGUF bundles
  bool is_fitq = false;
  bool is_ds41_dir = false;
  bool vision_external_suppressed = false;  // True when dir was scanned and incompatible external mmproj(s) were rejected
};

struct CachedServeModelInfo {
  std::string id;
  std::filesystem::path entry_path;  // Primary model path or bundle directory
  DiscoveredServeBundle bundle;
  int64_t modified_unix = 0;
};

// Default CUDAXceed model cache directory:
//   override_dir -> $VX_CACHE_DIR -> %LOCALAPPDATA%/CUDAXceed/models (Win32)
//   -> $XDG_CACHE_HOME/cudaxceed/models or $HOME/.cache/cudaxceed/models (POSIX).
std::filesystem::path default_vx_cache_dir(const std::filesystem::path& override_dir = {});

// Auto-discover main model (.gguf single/split with completeness check, .fitq, or DS41 directory)
// + sibling drafter + sibling mmproj.
DiscoveredServeBundle discover_serve_bundle(const std::filesystem::path& input,
                                            bool no_drafter = false,
                                            bool no_vision = false);

// Scan a `--models-dir` directory (root + up to 2 levels deep) for all runnable bundles.
// Uses OS canonical paths, `(base_stem, shard_total)` split completeness validation, and invariant shard-1 stem IDs.
std::vector<DiscoveredServeBundle> scan_serve_models_dir(const std::filesystem::path& dir,
                                                         bool no_drafter = false,
                                                         bool no_vision = false);

// Scan multiple `--models-dir` roots with deterministic root-qualified ID disambiguation
// whenever two distinct roots expose models with the same canonical ID (never silently shadows).
std::vector<DiscoveredServeBundle> scan_serve_models_dirs(const std::vector<std::filesystem::path>& dirs,
                                                          bool no_drafter = false,
                                                          bool no_vision = false);

// List cached bundles from cache dir (+ optional extra directories).
std::vector<CachedServeModelInfo> list_cached_serve_models(
    const std::vector<std::filesystem::path>& extra_dirs = {},
    const std::filesystem::path& cache_dir_override = {});

// Remove a cached model bundle strictly within canonical cache root by exact listed ID,
// unambiguous qualified alias, or explicit `hf:org/repo`.
// Checks ambiguity across all bundles (single, dup-ext, split, DS41, and optional `extra_list_dirs`
// such as `./models` displayed by `vx list`) and uses atomic staged removal for split GGUFs.
bool remove_cached_serve_model(std::string_view query,
                               std::string& removed_id_out,
                               std::string& err_out,
                               const std::filesystem::path& cache_dir_override = {},
                               const std::vector<std::filesystem::path>& extra_list_dirs = {});

// Load `.toml` or `.json` configuration into flat `kebab-case -> string` pairs.
bool load_serve_config_file(const std::filesystem::path& path,
                            std::map<std::string, std::string>& out_kv,
                            std::string& err_out);

// Damerau-Levenshtein edit distance & closest CLI flag/subcommand suggestion.
size_t levenshtein_distance(std::string_view a, std::string_view b);
std::string suggest_closest_option(std::string_view unknown,
                                   const std::vector<std::string>& known,
                                   size_t max_dist = 3);

// Human-readable byte size formatter (e.g., "14.2 GB").
std::string format_serve_bytes(uint64_t bytes);

namespace detail {
// Injectable file operations for deterministic unit testing of transactional delete / rollback error paths.
struct DeleteTxOps {
  std::function<void(const std::filesystem::path&, const std::filesystem::path&, std::error_code&)> rename_fn;
  std::function<bool(const std::filesystem::path&, std::error_code&)> remove_fn;
};

// Stage -> atomic logical commit into `<cache_root>/.vx_trash/<nonce>` -> physical unlink.
// Verifies every staging rename AND every rollback rename error (`rbec`) cleanly.
bool transactional_delete_files_in_root(const std::vector<std::filesystem::path>& files,
                                        const std::filesystem::path& parent_dir,
                                        const std::filesystem::path& canon_cache_root,
                                        const std::string& label,
                                        std::string& err_out,
                                        const std::function<void(const std::filesystem::path&)>& on_file_removed = {},
                                        const DeleteTxOps* ops = nullptr);
}  // namespace detail

}  // namespace vx::serve
