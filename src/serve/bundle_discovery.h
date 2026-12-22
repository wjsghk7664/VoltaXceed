#pragma once
// Self-contained host-only model bundle discovery, cache management (`vx list` / `vx rm`),
// `--models-dir` Router Mode scanning, `.toml`/`.json` config loading, and Damerau-Levenshtein CLI
// typo suggestions for VoltaXceed (`vx`).

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace vx::serve {

struct DiscoveredServeBundle {
  std::filesystem::path model_path;    // Primary .gguf (shard 1), .fitq file, .vxds file, or DS41 model directory
  std::filesystem::path drafter_path;  // Auto-discovered sibling DFlash / MTP drafter (optional)
  std::filesystem::path vision_path;   // Auto-discovered sibling mmproj vision projector (optional)
  std::vector<std::filesystem::path> shard_paths;  // Exact verified 1-per-index shard paths for split GGUF bundles
  std::string model_id;                // Stable canonical ID (root: stem/shard-1 stem; subdir: <subdir>/<stem>)
  std::string display_name;            // Short base stem (without -00001-of-NNNNN for split GGUF)
  std::string source_dir;              // Canonical directory holding primary model file
  std::string quant_tag;               // Inferred quantization tag (e.g., Q4_K_M, FITQ_T3P5, DS41)
  uint64_t total_bytes = 0;            // Combined size across shards / primary file
  int shard_count = 1;                 // >1 for split GGUF bundles
  bool is_fitq = false;
  bool is_ds41_dir = false;
};

struct CachedServeModelInfo {
  std::string id;
  std::filesystem::path entry_path;  // Primary model path or bundle directory
  DiscoveredServeBundle bundle;
  int64_t modified_unix = 0;
};

// Default VoltaXceed model cache directory:
//   override_dir -> $VX_CACHE_DIR -> %LOCALAPPDATA%/VoltaXceed/models (Win32)
//   -> $XDG_CACHE_HOME/voltaxceed/models or $HOME/.cache/voltaxceed/models (POSIX).
std::filesystem::path default_vx_cache_dir(const std::filesystem::path& override_dir = {});

// Auto-discover main model (.gguf single/split with completeness & duplicate-shard check, .fitq, .vxds, or DS41 directory)
// + sibling drafter + sibling mmproj.
DiscoveredServeBundle discover_serve_bundle(const std::filesystem::path& input,
                                            bool no_drafter = false,
                                            bool no_vision = false);

// Scan a `--models-dir` directory (root + up to 2 levels deep) for all runnable bundles.
// Uses OS canonical paths, refuses cache-escaping symlink/junction traversal, validates `(base_stem, shard_total)`
// split completeness & duplicate-shard absence, and assigns stable directory-qualified IDs for subdirectory models.
std::vector<DiscoveredServeBundle> scan_serve_models_dir(const std::filesystem::path& dir,
                                                         bool no_drafter = false,
                                                         bool no_vision = false);

// List cached bundles from cache dir (+ optional extra directories).
std::vector<CachedServeModelInfo> list_cached_serve_models(
    const std::vector<std::filesystem::path>& extra_dirs = {},
    const std::filesystem::path& cache_dir_override = {});

// Remove a cached model bundle strictly within canonical cache root by exact listed ID,
// unambiguous bare short stem / qualified alias, or explicit `hf:org/repo`.
// Refuses symlinks/junctions escaping cache root, duplicate-shard split groups, ambiguous queries,
// or repository/model-ID collisions rather than deleting unintended files.
bool remove_cached_serve_model(std::string_view query,
                               std::string& removed_id_out,
                               std::string& err_out,
                               const std::filesystem::path& cache_dir_override = {});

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

}  // namespace vx::serve
