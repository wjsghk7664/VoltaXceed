// SPDX-License-Identifier: MIT
#pragma once
// Hy4.1-flash (`hy_v4_flash`) 0-VRAM Engram Conditional Memory Host Runtime.
// Supports:
//   - 4 Engram layers at 0-based indices [1, 11, 21, 31] (running BEFORE hc_attn.pre)
//   - 3-gram (2-gram + 3-gram), 8 heads/ngram -> 16 columns x 96-dim = 1536-dim per token
//   - Table: `Hy4.1-flash-Engram-Q8_0.gguf` (`per_layer_token_embd.weight [96, 660006416]` Q8_0, 102 B/row)
//     OR FITQ 1.0 `int8row` Engram tensors
//   - 2-Mode Adaptive Storage:
//       * Mode A (default on high-RAM hosts): Zero-copy mmap + AVX2+F16C Q8_0 dequant (< 4 us/tok)
//       * Mode B (`VX_HY4_ENGRAM_IO=ssd|pread|direct` or tight-RAM host):
//           Linux batched async `io_uring` / `O_DIRECT` / `pread` fallback with 0 GiB page-cache bloat
//   - Multi-slot sequence token history ring + rollback for concurrent serving & speculative verify.
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "hy4/hy4_config.h"
#include "platform/platform.h"

namespace vx::hy4 {

struct Hy4EngramHostRuntime {
  static constexpr int32_t kDeadToken = -1;
  static constexpr int kNumLayers = Hy4Constants::kNumEngramLayers;      // 4
  static constexpr int kNgramSize = Hy4Constants::kEngramNgramSize;      // 3
  static constexpr int kOrders = Hy4Constants::kEngramOrders;            // 2
  static constexpr int kHeadsPerNgram = Hy4Constants::kEngramHeadsPerNgram;  // 8
  static constexpr int kHashCols = Hy4Constants::kEngramHashCols;        // 16
  static constexpr int kHeadDim = Hy4Constants::kEngramHeadDim;          // 96
  static constexpr int kRowDim = Hy4Constants::kEngramRowDim;            // 1536
  static constexpr int kQ8RowBytes = Hy4Constants::kEngramQ8RowBytes;    // 102

  // Metadata from core GGUF or Engram sidecar GGUF
  std::vector<int32_t> token_map;  // [vocab_size = 120832]
  int32_t pad_token_id = Hy4Constants::kPadTokenId;
  int32_t image_token_id = Hy4Constants::kImageTokenId;
  int32_t pad_compressed_id = 0;
  std::array<int, kNumLayers> layer_ids = Hy4Constants::kEngramLayers;
  std::array<std::array<uint64_t, kNgramSize>, kNumLayers> multipliers{};
  std::array<std::array<uint64_t, kHashCols>, kNumLayers> primes{};
  std::array<std::array<uint64_t, kHashCols>, kNumLayers> offsets{};
  uint64_t total_rows = 0;

  // Mode A: zero-copy mmap into Hy4.1-flash-Engram-Q8_0.gguf (0 VRAM)
  std::unique_ptr<platform::MappedFile> mapped_file;
  const uint8_t* table_q8_base = nullptr;  // [total_rows, 102] Q8_0

  // Mode B: Linux pread / O_DIRECT / io_uring file descriptor & base offset
  int table_fd = -1;
  int direct_fd = -1;
  uint64_t table_file_off = 0;
  bool use_pread_mode = false;
  bool use_direct_io = false;
  bool use_io_uring = false;

  // Optional synthetic/test in-memory table (for unit tests without 63 GiB file on disk)
  std::vector<uint8_t> owned_q8_table;

  // Multi-slot raw token history (raw token IDs per slot so pad/image dead checks are exact)
  std::vector<std::vector<int32_t>> slot_tokens;
  std::vector<std::vector<uint8_t>> slot_is_embd;

  bool initialized = false;

  Hy4EngramHostRuntime() = default;
  ~Hy4EngramHostRuntime();
  Hy4EngramHostRuntime(const Hy4EngramHostRuntime&) = delete;
  Hy4EngramHostRuntime& operator=(const Hy4EngramHostRuntime&) = delete;
  Hy4EngramHostRuntime(Hy4EngramHostRuntime&& other) noexcept;
  Hy4EngramHostRuntime& operator=(Hy4EngramHostRuntime&& other) noexcept;

  void close_fds();

  // Initialize from core ModelFiles metadata + external `Hy4.1-flash-Engram-Q8_0.gguf` path.
  // If `engram_gguf_path` is empty, auto-discovers `hy_v4_flash.engram.file` / `Hy4.1-flash-Engram-Q8_0.gguf`
  // beside `core_mf` (or in `../VX-Hy4.1-flash-Shared/`).
  bool init_from_gguf(const gguf::ModelFiles& core_mf,
                      const std::filesystem::path& engram_gguf_path,
                      int max_slots = 16,
                      std::string* err = nullptr);

  // Initialize from synthetic arrays in memory (for unit tests & verification fixtures).
  bool init_synthetic(std::vector<int32_t> tok_map,
                      int32_t pad_id,
                      int32_t img_id,
                      const std::array<std::array<uint64_t, kNgramSize>, kNumLayers>& mults,
                      const std::array<std::array<uint64_t, kHashCols>, kNumLayers>& prms,
                      const std::array<std::array<uint64_t, kHashCols>, kNumLayers>& offs,
                      std::vector<uint8_t> q8_table,
                      uint64_t n_rows,
                      int max_slots = 4);

  void ensure_slot(int slot_id);
  void reset_slot(int slot_id);
  void rollback_slot_to(int slot_id, int new_pos);

  // Compress raw token id -> compressed id or kDeadToken (-1) for pad/image/out-of-range.
  int32_t compress_token(int32_t raw_tok) const;

  // Commit accepted tokens into slot history at [start_pos, start_pos + n).
  void commit_tokens_slot(int slot_id, const int32_t* tokens, int n, int start_pos,
                          const uint8_t* is_embd = nullptr);

  // Compute exact Engram row IDs [4, M, 16] and per-token valid flag [M] (1.0f valid, 0.0f dead)
  // for a contiguous batch of `M` tokens at positions [start_pos, start_pos + M) of `slot_id`.
  // Does NOT mutate slot history if `preview_only == true` (for speculative verify before commit).
  void compute_hashes_slot(int slot_id, const int32_t* tokens, int M, int start_pos,
                           const uint8_t* is_embd,
                           int64_t* out_ids_4xMx16,
                           float* out_valid_M,
                           bool preview_only = false);

  // Compute exact Engram hashes for heterogeneous decode rows (each row has its own slot_id, pos, token).
  void compute_hashes_batch(const int* slot_ids, const int* positions, const int32_t* tokens,
                            const uint8_t* is_embd, int M,
                            int64_t* out_ids_4xMx16, float* out_valid_M) const;

  // Gather & dequantize Q8_0 rows for `engram_layer_idx` in [0..3] into FP32 [M, 16, 96] (= [M, 1536]).
  void gather_dequant_f32(int engram_layer_idx, const int64_t* ids_4xMx16,
                          int M, float* out_f32) const;
  void gather_dequant_f32_range(int engram_layer_idx, const int64_t* ids_4xMx16,
                                int M, int m_begin, int m_end, float* out_f32) const;

  // Dequantize one Q8_0 row (96 floats = 3 blocks x 34 B = 102 bytes) with AVX2+F16C fast path.
  static void dequant_q8_0_row_96(const uint8_t* src_102b, float* dst_96f);

  std::string mode_summary() const;
};

}  // namespace vx::hy4
