// SPDX-License-Identifier: MIT
#pragma once
// CUDAXceed Hy4.1-flash (`hy_v4_flash`) canonical architecture & runtime configuration.
// Supports:
//   - VTQ 1.0 GGUF (`VX-Hy4.1-flash-VTQ-{3.1,4.2,5.1}bpw` + Shared Engram Q8_0 + Shared DFly2.1 Q8_0)
//   - FITQ 1.0 (`.fitq` container)
//   - Standard GGUF (`Q4_K`/`Q8_0`/`BF16`)
// Native specialized across all 5 GPU architectures:
//   Volta (sm_70), Turing (sm_75), Ampere (sm_80/86), Ada (sm_89), Blackwell (sm_120a).
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "core/kv_mode.h"

namespace vx::hy4 {

// The standalone benchmark historically defaults to 1024. Serving uses auto (0).
inline int prefill_chunk_option(const std::map<std::string, std::string>& opts, int fallback) {
  for (const char* key : {"prefill-chunk", "chunk"}) {
    const auto it = opts.find(key);
    if (it != opts.end() && !it->second.empty()) return std::atoi(it->second.c_str());
  }
  return fallback;
}

struct Hy4Constants {
  static constexpr int kNumLayers = 42;
  static constexpr int kDim = 3072;
  static constexpr int kVocab = 120832;
  static constexpr int kHcStreams = 4;
  static constexpr int kHcFlatDim = kHcStreams * kDim;  // 12288

  // Hybrid Gated-MLA geometry (12 DSA layers + 30 SWA-512 layers)
  static constexpr int kQLoraRank = 1024;
  static constexpr int kKvLoraRank = 512;
  static constexpr int kQkNopeDim = 192;
  static constexpr int kQkRopeDim = 64;
  static constexpr int kQkHeadDim = kQkNopeDim + kQkRopeDim;  // 256
  static constexpr int kVHeadDim = 256;
  static constexpr int kKvCacheDim = kKvLoraRank + kQkRopeDim;  // 576
  static constexpr int kDsaHeads = 32;
  static constexpr int kSwaHeads = 64;
  static constexpr int kMaxHeads = 64;
  static constexpr int kSwaWindow = 512;
  static constexpr float kAttnScale = 0.0625f;  // 1 / sqrt(256)
  static constexpr float kRmsEps = 1e-5f;
  static constexpr float kRopeThetaDsa = 10000000.0f;
  static constexpr float kRopeThetaSwa = 10000.0f;

  // Compressed DSA Indexer (12 DSA layers: {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41})
  static constexpr int kNumDsaLayers = 12;
  static constexpr int kNumSwaLayers = 30;
  static constexpr int kIdxHeads = 16;
  static constexpr int kIdxDim = 128;
  static constexpr int kIdxRopeDim = 64;
  static constexpr int kIdxCompressStride = 4;
  static constexpr int kIdxTopK = 2048;
  static constexpr int kIdxGroupTopK = 512;  // 511 prior groups + own causal group
  static constexpr int kIdxPriorGroupTopK = 511;

  // MLP & LatentMoE
  static constexpr int kDenseFf = 13824;      // L0 dense SwiGLU (unclamped)
  static constexpr int kMoeLatentDim = 1536;  // 3072 -> 1536 -> 512E -> 1536 -> 3072
  static constexpr int kNumExperts = 512;
  static constexpr int kTopK = 16;
  static constexpr int kExpertFf = 1536;
  static constexpr int kSharedFf = 1536;      // L1..L41 shared expert (unclamped)
  static constexpr float kRoutedScale = 3.998f;
  static constexpr float kSwigluLimit = 10.0f;

  // 0-VRAM Engram (0-based layers [1, 11, 21, 31], runs BEFORE hc_attn.pre)
  static constexpr int kNumEngramLayers = 4;
  static constexpr int kEngramNgramSize = 3;      // 2-gram + 3-gram
  static constexpr int kEngramOrders = 2;         // kEngramNgramSize - 1
  static constexpr int kEngramHeadsPerNgram = 8;
  static constexpr int kEngramHashCols = 16;      // 2 * 8
  static constexpr int kEngramHeadDim = 96;       // 3 Q8_0 blocks (102 B/row)
  static constexpr int kEngramRowDim = kEngramHashCols * kEngramHeadDim;  // 1536
  static constexpr int kEngramQ8RowBytes = (kEngramHeadDim / 32) * 34;    // 102
  static constexpr float kEngramEps = 1.1920929e-7f;  // FLT_EPSILON (CRITICAL on all 4 Engram norms!)
  static constexpr int32_t kBosTokenId = 120000;
  static constexpr int32_t kPadTokenId = 120002;
  static constexpr int32_t kMaskTokenId = 120009;
  static constexpr int32_t kEosTokenId = 120025;
  static constexpr int32_t kImageTokenId = 120120;

  // DFly2.1 5-layer speculative drafter (schema v1 + v2)
  static constexpr int kDflyLayers = 5;
  static constexpr int kDflyFf = 9216;
  static constexpr int kDflyBlockSize = 8;
  static constexpr int kDflyMaxDraft = 7;  // block_size - 1
  static constexpr int kDflyLcInter = 3072;
  static constexpr int kDflyLcRank = 128;
  static constexpr int kDflyConfDim = kDim + kDflyLcRank;  // 3200
  static constexpr std::array<int, kDflyLayers> kDflyTargetLayers = {25, 29, 33, 37, 41};
  static constexpr std::array<int, kNumEngramLayers> kEngramLayers = {1, 11, 21, 31};
  static constexpr std::array<int, kNumDsaLayers> kDsaLayers = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41};

  static constexpr bool is_dsa_layer(int l) {
    return (l == 0) || (l > 0 && ((l - 1) % 4 == 0));
  }

  static constexpr int dsa_layer_index(int l) {
    if (l == 0) return 0;
    if (l > 0 && ((l - 1) % 4 == 0)) return 1 + (l - 1) / 4;
    return -1;
  }

  static constexpr int swa_layer_index(int l) {
    if (l < 0 || l >= kNumLayers || is_dsa_layer(l)) return -1;
    int idx = 0;
    for (int i = 0; i < l; ++i) {
      if (!is_dsa_layer(i)) ++idx;
    }
    return idx;
  }

  static constexpr int engram_layer_index(int l) {
    for (int i = 0; i < kNumEngramLayers; ++i) {
      if (kEngramLayers[static_cast<size_t>(i)] == l) return i;
    }
    return -1;
  }
};

struct Hy4EngineConfig {
  std::vector<int> devices = {0};
  int max_slots = 4;
  int max_context = 8192;
  int max_rows = 16;
  int prefill_chunk = 512;
  KvMode kv_mode = KvMode::F16;
  double vram_margin_gb = 0.6;
  double expert_vram_gb = -1.0;  // <0 = auto fill remaining VRAM after dense + KV + DFly
  int cpu_moe_threads = 0;       // 0 = auto (physical cores / 2..32)
  bool enable_engram = true;
  bool enable_dfly = true;
  int dfly_draft_depth = 7;      // 0 = disabled, 1..7 (default 7 = block_size-1)
  float dfly_conf_thresh = 0.0f; // optional dynamic early cutoff on confidence head (0 = always full depth)
  bool dfly_exact_tree = true;   // lossless verification (T=0.0 greedy + T>0 GPU dsampler)
  bool exact_mode = false;
  std::filesystem::path engram_path_override;
  std::filesystem::path dfly_path_override;
  std::string popularity_path;
};

}  // namespace vx::hy4
