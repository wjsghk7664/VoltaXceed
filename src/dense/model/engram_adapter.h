#pragma once
// Post-Hoc Conditional Memory Engram Adapter (`--engram-adapter <file.vxeg>`) for CUDAXceed Dense (1-GPU & TP=2/4).
//
// Implements the EMNLP 2026 Engram Adapter (`arXiv:2608.29327`) zero-overhead inference runtime:
//   - Loads 64-byte-aligned `"VXEG0001"` binary sidecars exported by `engram_adapter.py::export_vxeg()`.
//   - Keeps shared multi-head hash tables (`tables_fp16`) & packed occupancy bitsets (`occ_bits`) in Host RAM (0 VRAM!).
//   - Per-layer projection (`w_proj_fp16 [D, C]`) + learned scalar gate (`w_m [C]`, `w_u [D]`) live on GPU only for
//     injected layers (e.g., 4 of 52 layers on Muse-Glimmer-1.5-30B: L={3,7,15,23}, ~82 MB/GPU, 0 NVLink comm in TP=2/4).
//   - Fast OOD early-exit: checks packed occupancy bitsets in <50 ns/token on CPU; when all groups are inactive
//     (OOD English/Code tokens), returns `n_active == 0` so the GPU skips H2D and stays on CUDA Graph fast-path (0% overhead).
//   - Supports linear prefill/decode, arbitrary DFlash-2 speculative trees (`parent[m]`), and multi-slot continuous batching.
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "dense/model/dense_model.h"

namespace axd::model {

inline constexpr int64_t kEngramHashMultBase = 1000003LL;
inline constexpr int64_t kEngramHashMultStep = 97LL;
inline constexpr int64_t kEngramPrevSeedOffset = 1000000LL;

struct EngramLayerWeights {
  int layer = -1;
  std::vector<uint16_t> w_proj_fp16;  // [hidden_size, concat_dim] row-major IEEE FP16
  std::vector<float> w_m_f32;         // [concat_dim]
  std::vector<float> w_u_f32;         // [hidden_size]
};

struct EngramAdapter {
  std::filesystem::path path;
  int hidden_size = 0;   // D (must match spec.n_embd)
  int table_size = 0;    // Prime M (e.g. 524287 or 90007)
  int per_hash_dim = 0;  // d_h (e.g. 128 or 256)
  int num_hashes = 0;    // k (e.g. 4)
  float alpha = 0.2f;
  uint8_t hash_mode = 0; // 0 = Paper Eq.(2) verbatim, 1 = Independent SplitMix64 k-head Bloom-fixed

  std::vector<int> ngram_orders;       // Suffix orders (e.g. {2, 3})
  std::vector<int> prev_ngram_orders;  // Previous-context orders (e.g. {3})
  std::vector<int> inject_layers;      // Injected decoder layer indices (e.g. {3, 7, 15, 23})

  int num_groups = 0;       // ngram_orders.size() + prev_ngram_orders.size()
  int num_tables = 0;       // num_groups * num_hashes
  int concat_dim = 0;       // num_tables * per_hash_dim
  int occ_row_bytes = 0;    // (table_size + 7) / 8
  int max_history_need = 0; // max(max(ngram_orders) - 1, max(prev_ngram_orders))

  // Host-RAM resident structures (0 VRAM!):
  std::vector<uint8_t> occ_bits;        // [num_tables * occ_row_bytes], LSB-first bit j = bucket j
  std::vector<uint16_t> tables_fp16;    // [num_tables * table_size * per_hash_dim] IEEE FP16

  // Per-injected-layer weights (replicated on GPU per rank for injected layers only; 0 NVLink comm):
  std::vector<EngramLayerWeights> layers;

  // Deterministic int64 bucket hash matching `engram_adapter.py::compute_engram_hashes_np` bit-for-bit.
  int32_t hash_ngram(const int32_t* rev_toks, int n, int h, bool is_prev) const noexcept;

  // Occupancy test: returns true iff bucket `bucket` in table `table_idx` was marked during training.
  bool is_occupied(int table_idx, int32_t bucket) const noexcept {
    const uint8_t b = occ_bits[static_cast<size_t>(table_idx) * static_cast<size_t>(occ_row_bytes) +
                               static_cast<size_t>(bucket >> 3)];
    return ((b >> (bucket & 7)) & 1u) != 0u;
  }

  // Gathers masked FP32 `c[m, 0..concat_dim-1]` for a single token `m` whose suffix tokens are
  // `rev_ctx[0]=x_t, rev_ctx[1]=x_{t-1}, ...` (total `avail >= 1` tokens available up to and including `x_t`).
  // Returns true iff at least one n-gram group passed joint occupancy masking (else zeroes row and returns false).
  bool gather_one_token(const int32_t* rev_ctx, int avail, float* out_row_f32) const noexcept;

  // Gathers `M` contiguous tokens appended after `history` (prefill chunk or single AR decode token).
  // `out_c_f32` must hold `M * concat_dim` floats; `out_active_u8` holds `M` flags (0/1).
  // Returns total number of active tokens `n_active` in `[0, M]`.
  int gather_linear(std::span<const int32_t> history,
                    const int32_t* tokens,
                    int M,
                    float* out_c_f32,
                    uint8_t* out_active_u8) const noexcept;

  // Gathers `M` nodes of a speculative tree appended after `history`.
  // Node 0's parent is the last token of `history`; node `m > 0`'s parent is `parent[m]` in `[0, m - 1]`.
  // If `parent == nullptr`, treats tokens as a linear chain (`parent[m] = m - 1`).
  // Returns total number of active tokens `n_active` in `[0, M]`.
  int gather_tree(std::span<const int32_t> history,
                  const int32_t* tokens,
                  const int32_t* parent,
                  int M,
                  float* out_c_f32,
                  uint8_t* out_active_u8) const noexcept;

  // Finds per-layer weights for decoder layer `l`, or nullptr if `l` is not in `inject_layers`.
  const EngramLayerWeights* find_layer(int l) const noexcept;

  // Diagnostic fill rate fraction across all occupancy bits in [0, 1].
  double occupancy_fill_rate() const noexcept;

  // Per-GPU VRAM footprint estimate (layer projection weights + staging buffer for `max_batch` tokens).
  uint64_t estimate_vram_bytes(int max_batch = 512) const noexcept;
};

// Loads and validates a `"VXEG0001"` binary Engram Adapter against `spec`.
std::shared_ptr<EngramAdapter> load_engram_vxeg(const std::filesystem::path& path,
                                                const DenseModelSpec& spec);

// Serializes an `EngramAdapter` into `"VXEG0001"` 64-byte-aligned format (used by host tests & tools).
void write_engram_vxeg(const std::filesystem::path& path, const EngramAdapter& adapter);

}  // namespace axd::model
