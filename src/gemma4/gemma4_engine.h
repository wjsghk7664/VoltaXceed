#pragma once
// Ampere sm_80/sm_86 native execution engine and serving backend for Gemma 4 MoE (26B-A4B)
// (GGUF general.architecture = "gemma4" + optional DFlash B=16 drafter + 27L SigLIP Vision).
//
// Host-only header (no CUDA runtime includes) so both CUDA and host-only translation units
// can include it cleanly on Linux (GCC/Clang) and Windows (MSVC).
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/kv_mode.h"
#include "spec/dsampler.h"
#include "mistral5/mistral5_engine.h"
#include "vision/vision_types.h"

namespace vx::gguf {
class ModelFiles;
}
namespace vx::model {
struct ModelBinding;
}
namespace vx::serve {
class Backend;
}

namespace vx::gemma4 {

// Reuse host-only logit shaping & step I/O structs cleanly from mistral5 namespace.
using TopKRow = vx::mistral5::TopKRow;
using LogitShapeRow = vx::mistral5::LogitShapeRow;
using StepRowIn = vx::mistral5::StepRowIn;
using StepOut = vx::mistral5::StepOut;
using ChainVerifyIn = vx::mistral5::ChainVerifyIn;
using ChainVerifyOut = vx::mistral5::ChainVerifyOut;
using ChainCommitIn = vx::mistral5::ChainCommitIn;

struct Gemma4Config {
  std::vector<int> devices = {0};       // CUDA device ordinals for TP+EP (1, 2, 4, ...)
  int max_requests = 4;                 // concurrent request slots
  int max_context = 8192;               // max tokens per slot
  int max_rows = 64;                    // max rows per batched decode/verify window
  int prefill_chunk = 512;              // chunk size for chunked prefill
  bool prefill_chunk_explicit = false;  // true if --chunk was explicitly provided
  int vision_max_tokens = 0;            // > 0: ensure max_batch & SWA ring fit intact bidirectional image spans
  KvMode kv_mode = KvMode::F16;         // F16 (default), Int8, Q4, K16V8, K8V4, K32V16, or F32
  bool kv_ram = false;                  // Force zero-copy mapped pinned-RAM KV allocation (auto-rescues on low VRAM if VX_KV_RAM!=0)
  KvRamPolicy kv_ram_policy = KvRamPolicy::Unset;  // --kv-ram / VX_KV_RAM policy (ForceOff/Auto/ForceOn override VX_KV_RAM)
  double expert_vram_gb = -1.0;         // < 0: auto-size per GPU from free VRAM minus margin
  double vram_margin_gb = 0.35;         // VRAM safety margin left free per GPU
  bool vram_margin_explicit = false;
  std::string drafter_path;             // optional DFlash GGUF path ("" = none unless VX_DFLASH_MODEL/VX_DRAFTER set)
  int draft_depth = 15;                 // max speculative draft tokens (DFlash B-1 or Suffix)
  bool draft_depth_explicit = false;
  int load_threads = 0;                 // 0 = auto CPU thread count
  bool exact_mode = false;              // FP32 KV, FP32 dequant, deterministic reductions
  bool reproducible = false;            // batch-invariant deterministic mode
  bool timing = false;
  bool trace_layers = false;
};

struct EngineInfo {
  int n_vocab = 0;
  int n_layer = 0;
  int n_embd = 0;
  int max_requests = 0;
  int max_context = 0;
  int max_rows = 0;
  int world_size = 1;
  int dflash_block_size = 0;
  bool has_dflash = false;
  bool offloading = false;
  bool tp_ep = false;
  bool p2p_nvlink = false;
  int kv_ram_layers = 0;                // number of layers whose KV cache resides in zero-copy mapped pinned host RAM
  double expert_residency = 1.0;
  uint64_t kv_bytes_per_token = 0;
  uint64_t snapshot_bytes = 0;
  KvMode kv_mode = KvMode::F16;
  std::string drafter_path;
  std::string load_report;
};

struct EngineStats {
  uint64_t prefill_tokens = 0;
  uint64_t decode_tokens = 0;
  uint64_t decode_windows = 0;
  uint64_t expert_cells = 0;
  uint64_t expert_misses = 0;
  uint64_t expert_miss_bytes = 0;
  uint64_t dflash_drafted = 0;
  uint64_t dflash_accepted = 0;
  uint64_t dflash_windows = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double load_s = 0.0;
};

class Gemma4Engine {
 public:
  Gemma4Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Gemma4Config& cfg);
  ~Gemma4Engine();
  Gemma4Engine(const Gemma4Engine&) = delete;
  Gemma4Engine& operator=(const Gemma4Engine&) = delete;

  const EngineInfo& info() const;
  EngineStats stats() const;
  void reset_stats();

  int open_slot();
  void close_slot(int slot);
  int position(int slot) const;

  void prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
               std::vector<float>* logits_out, int32_t* argmax_out = nullptr,
               bool want_all_logits = false, std::vector<std::vector<float>>* all_logits_out = nullptr,
               int chunk_override = 0,
               const std::vector<vision::VisionSpan>* vision_spans = nullptr,
               const std::function<bool()>& cancel_fn = {});

  // Computes an L2-normalized contextual embedding `[n_embd]` from the post-final-RMSNorm hidden state
  // of the last prompt token (used by `POST /v1/embeddings`).
  void embed(const std::vector<int32_t>& tokens, std::vector<float>& out_hidden);

  void decode_batch(const std::vector<StepRowIn>& rows, StepOut& out);

  // Single-GPU lossless GPU dsampler fast paths (eliminates 32.5 MB/round D2H + CPU make_dist at T>0!).
  bool decode_batch_ds(const std::vector<StepRowIn>& rows,
                       const std::vector<spec::ds::Params>& params,
                       const std::vector<int32_t>& draw_pos,
                       std::vector<int32_t>& out_tokens);
  bool dflash_propose_and_verify_ds(int slot, int32_t root_token, int n_draft, int root_pos,
                                    const spec::ds::Params& param,
                                    std::vector<int32_t>& out_chain_toks,
                                    int& out_n_accept_drafts, int32_t& out_bonus,
                                    const std::function<bool(int32_t, std::vector<uint32_t>&)>& grammar_step_fn = {});

  // Speculative verify + commit/rollback (used by both DFlash B=16 and Suffix Decoding 2.0).
  bool has_dflash() const;
  bool can_dflash(int slot) const;
  int dflash_block_size() const;
  int max_verify_chains() const;
  int max_verify_chain_len() const;

  // Proposes `n_draft` (up to `dflash_block_size() - 1`) tokens for `slot` rooted at `root_token`.
  // When `want_logits` is true, writes `[n_draft * n_vocab]` float logits for lossless T>0 verification.
  void dflash_propose(int slot, int32_t root_token, int n_draft,
                      std::vector<int32_t>& draft_out,
                      bool want_logits = false, std::vector<float>* logits_out = nullptr);

  void verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out);
  void commit_chains(const std::vector<ChainCommitIn>& commits);

  // Per-slot KV state snapshot / restore (host-RAM snapshots for conversation reuse & prefix cache).
  int64_t snapshot_slot(int slot);
  bool restore_slot(int64_t snap_id, int dst_slot);
  void free_snapshot(int64_t snap_id);
  int snapshot_position(int64_t snap_id) const;

  int run_kcheck();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Host-testable config parser (mirrors mistral5::parse_mistral5_config).
Gemma4Config parse_gemma4_config(const std::map<std::string, std::string>& o,
                                 int default_slots, int default_ctx, int default_draft_depth,
                                 std::string* resolved_mode_label = nullptr,
                                 bool probe_devices = true);

// Serving backend factory (`vx serve`, `vx chat`, `vx bench`).
std::unique_ptr<serve::Backend> make_gpu_backend(
    const gguf::ModelFiles& mf, const model::ModelBinding& mb,
    const std::map<std::string, std::string>& opt, std::string& notes);

// CLI subcommand runners (`vx run`, `vx-prefill prefill`, `vx gpu-kcheck`).
int run_cli_run(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt);
int run_cli_prefill(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt);
int run_cli_kcheck(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                   const std::map<std::string, std::string>& opt);

// Synthetic Ampere GPU parity test (returns 0 on 100% pass).
int run_synthetic_kcheck(int dev);

}  // namespace vx::gemma4
