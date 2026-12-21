#pragma once
// DeepSeek-V4.1-Flash (deepseek_v41) architectural constants for VoltaXceed (Volta sm_70).
// Supports both VTQ GGUF v3 (VTQ_T2..T5 + Q8_0/BF16) and unmodified HuggingFace safetensors (MXFP4 + FP8 E4M3/UE8M0)
// as well as pre-packed .vxds/.vxengram/.vxvis shards.
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace vx::ds41 {

struct Config {
  // Core text backbone (40L Causal Encoder-Decoder: L0..19 Encoder, L20..39 Decoder)
  static constexpr int kVocabSize = 129280;
  static constexpr int kDim = 5120;
  static constexpr int kMoeInterDim = 2304;
  static constexpr int kNumLayers = 40;
  static constexpr int kEncLayers = 20;
  static constexpr int kDecLayers = 20;
  static constexpr int kNumHeads = 64;
  static constexpr int kNumKvHeads = 1;
  static constexpr int kHeadDim = 512;
  static constexpr int kRopeHeadDim = 64;
  static constexpr int kNopeHeadDim = kHeadDim - kRopeHeadDim;  // 448
  static constexpr int kQLoraRank = 1280;
  static constexpr int kOLoraRank = 1024;
  static constexpr int kOGroups = 8;
  static constexpr int kHeadsPerOGroup = kNumHeads / kOGroups;  // 8
  static constexpr float kSwigluLimit = 10.0f;
  static constexpr float kRmsNormEps = 1e-20f;
  static constexpr int kMaxPosEmbed = 1048576;

  // RoPE & YaRN
  static constexpr float kRopeTheta = 10000.0f;
  static constexpr float kCompressRopeTheta = 160000.0f;
  static constexpr float kYarnFactor = 16.0f;
  static constexpr float kYarnBetaFast = 32.0f;
  static constexpr float kYarnBetaSlow = 1.0f;
  static constexpr int kYarnOrigMaxPos = 65536;

  // MoE routing
  static constexpr int kNumRoutedExperts = 384;
  static constexpr int kNumSharedExperts = 1;
  static constexpr int kNumExpertsPerTok = 6;
  static constexpr float kRoutedScalingFactor = 1.5f;

  // CSA2 (Compressed Sparse Attention 2)
  static constexpr int kSlidingWindow = 128;
  static constexpr int kIndexNumHeads = 32;
  static constexpr int kIndexHeadDim = 128;
  static constexpr int kIndexTopK = 512;
  static constexpr int kCandidateSourceLayer = 20;
  static constexpr int kCandidateTopKBlocks = 2048;
  static constexpr int kCandidateBlockSize = 8;

  // Manifold-Constrained Hyper-Connections (mHC)
  static constexpr int kHcMult = 4;
  static constexpr int kHcMixDim = (2 + kHcMult) * kHcMult;  // 24
  static constexpr int kHcSinkhornIters = 20;
  static constexpr float kHcEps = 1e-6f;

  // Engram conditional memory (0 VRAM: host DDR4 RAM mmap or NVMe direct pread)
  static constexpr int kNumEngramLayers = 2;
  static constexpr std::array<int, kNumEngramLayers> kEngramLayerIds = {1, 14};
  static constexpr std::array<int64_t, kNumEngramLayers> kEngramNumEmbeddings = {384006168LL, 384016682LL};
  static constexpr int kEngramMaxNgram = 4;        // 2-gram, 3-gram, 4-gram -> 3 orders
  static constexpr int kEngramVocabBucket = 16000000;
  static constexpr int kEngramNumHeads = 8;
  static constexpr int kEngramHashCols = (kEngramMaxNgram - 1) * kEngramNumHeads;  // 24
  static constexpr int kEngramHeadDim = 256;
  static constexpr int kEngramPadTokenId = 2;
  static constexpr int kEngramCompressedVocab = 99092;
  static constexpr float kEngramClampVal = 1e-6f;

  // DSpark 3-layer speculative drafter (L40..42)
  static constexpr int kNumMtpLayers = 3;
  static constexpr int kTotalLayers = kNumLayers + kNumMtpLayers;  // 43
  static constexpr int kDsparkBlockSize = 5;
  static constexpr int kMaxDsparkBlock = 10;
  static constexpr int kMaxSpecWindow = 16;
  static constexpr int kDsparkNoiseTokenId = 128799;
  static constexpr std::array<int, 3> kDsparkTargetLayers = {37, 38, 39};
  static constexpr int kDsparkMarkovRank = 256;
  static constexpr int kDsparkRoutedExperts = 128;
  static constexpr int kDsparkExpertsPerTok = 3;

  // Native Vision Tower (32L ViT + 3x3 Aligner)
  static constexpr int kVisionLayers = 32;
  static constexpr int kVisionDim = 1024;
  static constexpr int kVisionHeads = 16;
  static constexpr int kVisionHeadDim = kVisionDim / kVisionHeads;  // 64
  static constexpr int kVisionInterDim = 2816;
  static constexpr int kVisionPatchSize = 14;
  static constexpr float kVisionRopeTheta = 10000.0f;
  static constexpr int kVisionDownsample = 3;
  static constexpr int kVisionMaxTokens = 1024;
  static constexpr int kVisionMinPixels = 295936;
  static constexpr int kImageTokenId = 129264;

  // Quantization block sizes (native FP8 E4M3 / Q8P + MXFP4 E2M1 / VTQ 128-elem)
  static constexpr int kFp8BlockSize = 32;
  static constexpr int kFp4BlockSize = 32;
  static constexpr int kVtqBlockSize = 128;
  static constexpr int kCompressKvGroupSize = 16;  // FP4 compressed KV uses group-16 E4M3 scales

  // Special token IDs
  static constexpr int kBosTokenId = 0;
  static constexpr int kEosTokenId = 1;
  static constexpr int kPadTokenId = 2;

  static constexpr int compress_ratio(int layer_id) {
    if (layer_id < 2 || layer_id >= kNumLayers) return 0;
    return (layer_id < kEncLayers) ? 2 : 1;
  }

  static constexpr bool is_kv_source(int layer_id) {
    return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20;
  }

  static constexpr int kv_source_of(int layer_id) {
    if (layer_id < 2 || layer_id >= kNumLayers) return -1;
    if (layer_id < 8) return 2;
    if (layer_id < 14) return 8;
    if (layer_id < 20) return 14;
    return 20;
  }

  static constexpr int kv_source_slot(int layer_id) {
    switch (layer_id) {
      case 2: return 0;
      case 8: return 1;
      case 14: return 2;
      case 20: return 3;
      default: return -1;
    }
  }

  static constexpr bool is_index_source(int layer_id) {
    return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20 ||
           layer_id == 24 || layer_id == 28 || layer_id == 32 || layer_id == 36;
  }

  static constexpr int engram_index(int layer_id) {
    if (layer_id == 1) return 0;
    if (layer_id == 14) return 1;
    return -1;
  }

  static constexpr int num_routed_experts(int layer_id) {
    return (layer_id < kNumLayers) ? kNumRoutedExperts : kDsparkRoutedExperts;
  }

  static constexpr int num_experts_per_tok(int layer_id) {
    return (layer_id < kNumLayers) ? kNumExpertsPerTok : kDsparkExpertsPerTok;
  }
};

// Shared canonical boolean parser for DeepSeek-V4.1 env/CLI flags across engine, serve backend, prefill CLI, and RemoteAux.
// Recognizes 1/true/yes/on -> true, 0/false/no/off -> false (case-insensitive, ASCII-trimmed), with numeric fallback.
inline std::optional<bool> parse_bool_str(std::string_view raw) {
  size_t b = 0;
  size_t e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  if (b >= e) return std::nullopt;
  std::string lo;
  lo.reserve(e - b);
  for (size_t i = b; i < e; ++i) {
    lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
  }
  if (lo == "1" || lo == "true" || lo == "yes" || lo == "on") return true;
  if (lo == "0" || lo == "false" || lo == "no" || lo == "off") return false;
  char* endp = nullptr;
  const long v = std::strtol(lo.c_str(), &endp, 10);
  if (endp != lo.c_str() && *endp == '\0') return v != 0;
  return std::nullopt;
}

inline std::optional<bool> parse_env_bool(const char* name) {
  if (!name || !*name) return std::nullopt;
  const char* raw = std::getenv(name);
  if (!raw || !*raw) return std::nullopt;
  return parse_bool_str(raw);
}

}  // namespace vx::ds41
