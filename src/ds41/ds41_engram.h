#pragma once
// DeepSeek-V4.1-Flash Engram conditional memory runtime (0 VRAM).
// Supports:
//   - Multi-slot sequence compressed token history (`slot_id` in `[0, max_slots)`) for concurrent serving
//   - 2-Mode Adaptive Storage:
//       * Mode A (RAM >= 256 GiB, default on high-RAM nodes): Zero-copy mmap + register-only AVX2+F16C gather (< 5 us/tok)
//       * Mode B (RAM < 256 GiB or `VX_DS41_ENGRAM_IO=ssd` / `VXDS_ENGRAM_MODE=ssd`):
//           Batched async `io_uring` NVMe reads (single `io_uring_enter` per batch, fallback to `pread`)
//           with optional `VX_DS41_ENGRAM_DIRECT=1` (`O_DIRECT` 4096B-aligned bounce buffer, 0 GiB page-cache bloat)
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "ds41/ds41_config.h"
#include "ds41/vxds_format.h"

namespace vx::ds41 {

struct EngramHostRuntime {
  static constexpr int kDeadToken = -1;
  static constexpr int kNumLayers = Config::kNumEngramLayers;      // 2 (L1, L14)
  static constexpr int kMaxNgram = Config::kEngramMaxNgram;        // 4 (2,3,4-gram)
  static constexpr int kNumOrders = kMaxNgram - 1;                 // 3
  static constexpr int kNumHeads = Config::kEngramNumHeads;        // 8
  static constexpr int kHashCols = Config::kEngramHashCols;        // 24
  static constexpr int kHeadDim = Config::kEngramHeadDim;          // 256
  static constexpr int kOutDim = kHashCols * kHeadDim;             // 6144
  static constexpr int kScaleCols = kHeadDim / Config::kFp8BlockSize;  // 8

  // Loaded from Engram GGUF, `.vxengram`, or bundled `deepseek_v41_engram_meta.bin` (raw Safetensors)
  std::vector<int32_t> token_map;  // [vocab_size = 129280] -> [0..99091]
  int32_t pad_compressed_id = 0;
  int64_t primes[kNumLayers][kNumOrders][kNumHeads] = {};
  int64_t offsets[kNumLayers][kHashCols] = {};
  int64_t multipliers[kNumLayers][kMaxNgram] = {};

  // Mode A: direct pointers into mmap'd DDR4 Engram tables (0 VRAM)
  const uint8_t* weight_fp8[kNumLayers] = {nullptr, nullptr};  // [num_embeddings, 256] uint8 E4M3
  const uint8_t* scale_e8m0[kNumLayers] = {nullptr, nullptr};  // [num_embeddings, 8]   uint8 UE8M0
  // Mode B: direct `io_uring` / `pread` file descriptors & base offsets for low-RAM (< 256 GiB) hosts
  int weight_fd[kNumLayers] = {-1, -1};
  int scale_fd[kNumLayers] = {-1, -1};
  int direct_weight_fd[kNumLayers] = {-1, -1};
  int direct_scale_fd[kNumLayers] = {-1, -1};
  std::vector<int> owned_direct_fds;
  uint64_t weight_file_off[kNumLayers] = {0, 0};
  uint64_t scale_file_off[kNumLayers] = {0, 0};
  bool use_pread_mode = false;
  bool use_direct_io = false;
  bool use_io_uring = false;
  int64_t num_embeddings[kNumLayers] = {0, 0};

  // Multi-slot compressed token history caches (`slots[0]` is default single-stream slot)
  std::vector<std::vector<int32_t>> slot_caches;

  EngramHostRuntime() = default;
  ~EngramHostRuntime();
  EngramHostRuntime(const EngramHostRuntime&) = delete;
  EngramHostRuntime& operator=(const EngramHostRuntime&) = delete;
  EngramHostRuntime(EngramHostRuntime&& other) noexcept;
  EngramHostRuntime& operator=(EngramHostRuntime&& other) noexcept;

  void close_direct_fds();

  bool init_from_shard(const VxdsShard& engram_shard, int max_seq_len,
                       std::string* err = nullptr, int max_slots = 16);

  void ensure_slot(int slot_id);
  void reset_slot(int slot_id);
  void reset_sequence() { reset_slot(0); }

  void rollback_slot_to(int slot_id, int new_pos);
  void rollback_to(int new_pos) { rollback_slot_to(0, new_pos); }

  void compute_hashes_slot(int slot_id, const int32_t* input_ids, int seqlen, int start_pos,
                           const uint8_t* token_mask, int64_t* out_hashes);
  void compute_hashes(const int32_t* input_ids, int seqlen, int start_pos,
                      const uint8_t* token_mask, int64_t* out_hashes) {
    compute_hashes_slot(0, input_ids, seqlen, start_pos, token_mask, out_hashes);
  }

  void compute_hashes_tree_slot(int slot_id, const int32_t* input_ids, const int8_t* parent,
                                int M, int start_pos, int64_t* out_hashes) const;
  void compute_hashes_tree(const int32_t* input_ids, const int8_t* parent, int M, int start_pos,
                           int64_t* out_hashes) const {
    compute_hashes_tree_slot(0, input_ids, parent, M, start_pos, out_hashes);
  }

  void commit_tokens_slot(int slot_id, const int32_t* accepted_ids, int n_acc, int start_pos);
  void commit_tokens(const int32_t* accepted_ids, int n_acc, int start_pos) {
    commit_tokens_slot(0, accepted_ids, n_acc, start_pos);
  }

  void gather_dequant_f32(int engram_layer_idx, const int64_t* hashes_all_layers,
                          int seqlen, float* out_f32) const;
  void gather_dequant_f16(int engram_layer_idx, const int64_t* hashes_all_layers,
                          int seqlen, uint16_t* out_f16) const;
  void gather_dequant_f16_range(int engram_layer_idx, const int64_t* hashes_all_layers,
                                int t_begin, int t_end, uint16_t* out_f16) const;
};

}  // namespace vx::ds41
