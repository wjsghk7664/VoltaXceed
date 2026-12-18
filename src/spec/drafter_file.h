#pragma once
// The drafter file: the MTP block fetched from Hugging Face (BF16 tensors,
// one `<name>.bin` per tensor + manifest_part*.json with sha256) converted once into a GGUF v3 file the engine loads.
// It is a derived cache: the fingerprint covers the format version, the recipe, every source tensor's sha256 and the
// main model's head bytes (the small draft head is derived from it); a mismatch rebuilds it.
// Precision only moves the acceptance rate, never the output: verification always uses the exact main head and the
// target distribution is preserved whatever the drafter proposes. So this is not a lossy feature.
//   recipe (default):
//     norms F32 (stored as 1 + w, Gemma style), HC mixers BF16 (as the main GGUF), router + shared-expert gate BF16,
//     other dense Q8_0, the 512 routed experts IQ4_NL (all resident), draft head Q4_K from the main Q6_K head
//     (4-bit full-vocabulary head preserves exact head acceptance; 521 -> 358 MB per draft step)
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "gguf/gguf.h"

namespace vx::spec {

inline constexpr uint32_t kDrafterFormat = 1;

// Returns true iff `spec` names the main model's embedded GGUF MTP block rather than an external drafter path.
inline bool is_embedded_drafter_spec(std::string_view spec) {
  return spec == "@embedded" || spec == "embedded";
}

struct DrafterRecipe {
  uint32_t dense = 8;     // ggml type for the dense projections (Q8_0 = 8, BF16 = 30)
  uint32_t experts = 20;  // routed experts (IQ4_NL = 20, Q8_0 = 8)
  uint32_t head = 12;     // draft head (Q4_K = 12; 0 = none, draft with the main head)
  std::string describe() const;
};

// Identity of the inputs: format, recipe, sorted source sha256 list, main head checksum (when the head is derived).
std::string drafter_fingerprint(const std::filesystem::path& mtp_dir, const gguf::ModelFiles& main, const DrafterRecipe& r);

struct ConvertReport {
  std::string fingerprint;
  uint64_t bytes = 0;
  double seconds = 0;
  double max_rel_err_experts = 0, max_rel_err_dense = 0, max_rel_err_head = 0;  // round-trip checks on sample rows
};
ConvertReport convert_drafter(const std::filesystem::path& mtp_dir, const gguf::ModelFiles& main, const DrafterRecipe& r,
                              const std::filesystem::path& out, int threads);

// Target model parameters used to validate candidate drafters consistently across discovery and loading.
struct DrafterTargetSpec {
  const gguf::ModelFiles* main = nullptr;
  int preferred_mtp_layer = -1;
  std::string arch;
  int hc_count = 0;
  int hc_low_rank = 0;
  int ix_ratio = 0;
  // Target model tensor dimensions (0 = skip shape validation when caller has no bound dims).
  int n_embd = 0;
  int n_vocab = 0;
  int n_head = 0;
  int n_head_kv = 0;
  int head_dim = 0;
  int ix_heads = 0;
  int ix_dim = 0;
  int n_expert = 0;
  int expert_ff = 0;
  int max_hc_low_rank = 640;
  uint64_t min_file_bytes = 64ULL << 20;
};

// Returns the physical row count of the target model's output head (`output(.weight)` else `token_embd(.weight)`),
// falling back to `fallback_vocab` when unavailable. Matches SpecEngine's runtime D.vocab for padded heads.
int target_head_vocab(const gguf::ModelFiles& main, int fallback_vocab = 0);

// Canonical drafter head tensor selection shared across shape validation, weight identity check, fingerprinting,
// and GPU upload. Rejects duplicate bare + `.weight` aliases for any candidate tensor name.
struct ResolvedDrafterHead {
  const gguf::ModelFiles* mf = nullptr;
  const gguf::TensorInfo* tensor = nullptr;
  std::string name;
};
// Resolves unique `<base>.weight` or `<base>` in `mf`; returns empty string if absent and throws if both exist.
std::string resolve_unique_gguf_tensor_name(const gguf::ModelFiles& mf, const std::string& base,
                                            const std::string& context_path = "");
ResolvedDrafterHead resolve_drafter_head_tensor(const gguf::ModelFiles& src, bool is_vxd,
                                                const gguf::ModelFiles* fallback_main = nullptr);
// Resolves the main model's output head (`output(.weight)` else `token_embd(.weight)`), rejecting duplicate aliases.
ResolvedDrafterHead resolve_main_head_tensor(const gguf::ModelFiles& main);

// Returns the GGUF block index (>= `min_layer`) carrying a complete MTP block (`blk.<L>.nextn.eh_proj(.weight)` plus
// all mandatory raw GGUF MTP tensors with valid target-independent ranks, and compatible with `target` when non-null),
// or -1 if absent.
int find_gguf_mtp_layer(const gguf::ModelFiles& mf, int preferred_layer = -1, int min_layer = 0,
                        const DrafterTargetSpec* target = nullptr, bool is_embedded = false);

// Returns true iff `mf` carries a complete embedded MTP block at index >= `body_layers`, passes structural drafter
// metadata validation, optional target tensor-shape validation (when `target` is non-null), and has a compatible
// embedded indexer compression ratio (checking both `bound_nextn_ratio` when >= 0 and all trailing nextn entries in
// metadata), so automatic `@embedded` discovery will not hide a valid adjacent external drafter behind an unloadable
// embedded block.
bool has_usable_embedded_mtp(const gguf::ModelFiles& mf, int body_layers,
                             int expected_ix_ratio = 0, int bound_nextn_ratio = -1,
                             const DrafterTargetSpec* target = nullptr);

// Verifies external raw GGUF drafter target-specific architecture metadata (general.architecture,
// hyper_connection.count, hyper_connection.low_rank, attention.compress_ratios) against `target`.
void check_raw_drafter_target_compat(const gguf::ModelFiles& dmf, const std::string& drafter_path,
                                     int mtp_layer, const DrafterTargetSpec& target);

// Verifies all mandatory (and optional head) drafter tensor shapes and upload alignment against `target` dimensions.
// Shared across discovery (`pick_valid_drafter_file`, `has_usable_embedded_mtp`) and `SpecEngine::load_drafter`.
void check_drafter_tensor_shapes(const gguf::ModelFiles& dmf, const std::string& drafter_path,
                                 int mtp_layer, const DrafterTargetSpec& target);

// Returns true iff `mf` is a complete converted format-1 `.vxd` drafter (non-boolean integer
// `vx.drafter.format == kDrafterFormat` AND carries all mandatory `.vxd` layout tensors with valid ranks).
// Used consistently across discovery, opening, and loading.
bool is_vxd_drafter(const gguf::ModelFiles& mf);

// Computes a content-based fingerprint over all bytes of GGUF MTP tensors (and optional shared main LM head).
std::string gguf_drafter_content_fingerprint(const gguf::ModelFiles& src, int mtp_layer, bool is_embedded,
                                             const gguf::ModelFiles* main_head_src = nullptr);

// Opens a drafter file (`.vxd` format-1 or GGUF with an embedded `blk.<L>.nextn.*` MTP block) and checks its format/fingerprint.
// Raw GGUF drafters are always verified against their canonical full-content digest (including the shared main LM head when
// `main_head_src` is provided). When `computed_fingerprint_out` is non-null, receives the verified effective fingerprint so
// callers do not re-hash the tensors. When `selected_mtp_layer_out` is non-null, receives the validated raw MTP block index
// (or -1 for `.vxd`). When `target` is non-null, multi-block raw GGUFs select the first target-compatible MTP block.
gguf::ModelFiles open_drafter(const std::filesystem::path& path, const std::string& expect_fingerprint,
                              const gguf::ModelFiles* main_head_src = nullptr,
                              std::string* computed_fingerprint_out = nullptr,
                              int preferred_mtp_layer = -1,
                              int* selected_mtp_layer_out = nullptr,
                              const DrafterTargetSpec* target = nullptr);

// Returns the first loadable drafter candidate file (regular file >= `target.min_file_bytes`, GGUF magic, valid
// header/structure, complete format-1 `.vxd` or raw GGUF MTP block with valid metadata, and compatible with `target`),
// or empty string.
std::string pick_valid_drafter_file(const std::vector<std::filesystem::path>& candidates,
                                    const DrafterTargetSpec& target = {});

// Verifies optional model/tokenizer metadata stored in a drafter file against the target model.
void check_drafter_matches_model(const gguf::ModelFiles& dmf, const gguf::ModelFiles& main,
                                 const std::string& drafter_path = "", int selected_mtp_layer = -1);

// fp32 -> fp16 / bf16 with round to nearest even (host)
uint16_t f32_to_f16(float f);

}  // namespace vx::spec
