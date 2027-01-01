#pragma once
// General Topology-Adaptive Multi-Stage Hybrid TP x PP & 2-Node RoCEv2 PP Planner + Wire Protocol
// for Mistral 5 / NemoChonk (Volta sm_70).
//
// Host-only header (zero CUDA dependencies) so vxhost, vxcuda, vx CLI, and host unit tests compile
// cleanly on both Linux (GCC/Clang/NVCC) and Windows (MSVC /W4 /WX).
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mistral5/mistral5_remote_aux.h"

namespace vx::mistral5 {

inline constexpr uint16_t kM5PpDefaultPort = 19810u;
inline constexpr uint32_t kM5PpProtoVer = 2u;
inline constexpr int kM5PpMaxStages = 16;
inline constexpr int kM5PpMaxGpusPerStage = 8;
inline constexpr int kM5PpMaxNodeGpus = 16;

// Flags for M5PpPrefillMbHdr::flags and M5PpDecodeReqHdr::flags
enum M5PpFlags : uint32_t {
  kM5PpFlagFp16 = 1u << 0,            // Activation streams payload is FP16 [R, 3, D] (else FP32)
  kM5PpFlagIsFirst = 1u << 1,         // First micro-batch of a prefill wave
  kM5PpFlagIsFinal = 1u << 2,         // Final micro-batch of a prefill wave (worker replies with PpPrefillResp)
  kM5PpFlagWantLastLogits = 1u << 3,  // Return [V] FP32 logits for last row of final MB
  kM5PpFlagWantArgmax = 1u << 4,      // Compute and return argmax for last row of final MB
  kM5PpFlagWantAllLogits = 1u << 5,   // Return [cb, V] FP32 logits for all rows (single-MB sync mode)
  kM5PpFlagExact = 1u << 6,           // Exact FP32 mode
  kM5PpFlagDet = 1u << 7,             // Reproducible / deterministic mode
  kM5PpFlagHasTokens = 1u << 8,       // Prefill MB carries trailing cb * int32_t token IDs for tail MTP KV warmup
  kM5PpFlagWantMtp = 1u << 9,         // Primary requests tail worker to load mistral5_mtp drafter
  kM5PpFlagAdaptiveMtp = 1u << 10,    // Forward adaptive MTP depth policy to tail worker
  kM5PpFlagRemoteHead = 1u << 11,     // Worker owns HEAD stages (L0..L_cut-1) while primary owns TAIL (NVLink + lm_head + MTP)
  kM5PpFlagKvRamForceOn = 1u << 12,   // Forward --kv-ram=1 (KvRamPolicy::ForceOn) to remote PP worker
  kM5PpFlagKvRamForceOff = 1u << 13,  // Forward --kv-ram=0 (KvRamPolicy::ForceOff) to remote PP worker
};

// ---- Packed 8-byte-aligned Wire Protocol Messages (carried over M5RemoteAuxLink RoCEv2/TCP) ----

struct alignas(8) M5PpHelloReq {
  uint32_t proto_ver = kM5PpProtoVer;
  int32_t n_layer = 0;
  int32_t n_embd = 0;
  int32_t n_vocab = 0;
  int32_t max_context = 0;
  int32_t max_requests = 0;
  int32_t mb_rows = 512;
  uint32_t kv_mode = 0u;
  uint32_t flags = 0u;  // kM5PpFlagExact, kM5PpFlagDet, plus kM5RaCapRdma in high bits if needed
  uint32_t reserved0 = 0u;
  uint64_t checkpoint_fp_lo = 0ULL;
  uint64_t checkpoint_fp_hi = 0ULL;
};
static_assert(sizeof(M5PpHelloReq) == 56, "M5PpHelloReq must be 56 bytes");

struct alignas(8) M5PpHelloAck {
  int32_t status = 0;  // 0 = ok, -1 = arch/proto mismatch, -2 = checkpoint fp mismatch, -3 = no GPUs
  int32_t n_gpus = 0;
  int32_t strict_iommu = 0;
  uint32_t cap_flags = 0u;  // bit 0: kM5RaCapRdma
  int32_t gpu_ids[kM5PpMaxNodeGpus] = {};
  int32_t sm_arch[kM5PpMaxNodeGpus] = {};
  uint64_t total_bytes[kM5PpMaxNodeGpus] = {};
  uint64_t free_bytes[kM5PpMaxNodeGpus] = {};
  // Bitmasks of NVLink and P2P adjacency among worker GPUs [0..n_gpus): bit j set in mask[i] iff link(i, j).
  uint32_t nvlink_mask[kM5PpMaxNodeGpus] = {};
  uint32_t p2p_mask[kM5PpMaxNodeGpus] = {};
  uint64_t checkpoint_fp_lo = 0ULL;
  uint64_t checkpoint_fp_hi = 0ULL;
  int32_t has_mtp = 0;                // 1 if worker found a valid mistral5_mtp sidecar GGUF
  int32_t mtp_reserved = 0;
  uint64_t mtp_total_bytes = 0ULL;    // total tensor bytes of mistral5_mtp sidecar for exact DP VRAM planning
};
static_assert(sizeof(M5PpHelloAck) == 560, "M5PpHelloAck must be 560 bytes");

struct alignas(8) M5PpStageWire {
  int32_t layer_beg = 0;
  int32_t layer_end = 0;
  int32_t n_gpus = 0;
  int32_t reserved0 = 0;
  int32_t gpu_ids[kM5PpMaxGpusPerStage] = {};
};
static_assert(sizeof(M5PpStageWire) == 48, "M5PpStageWire must be 48 bytes");

struct alignas(8) M5PpAssignReq {
  int32_t layer_beg = 0;
  int32_t layer_end = 0;
  int32_t n_stages = 0;
  int32_t max_context = 0;
  int32_t max_requests = 0;
  int32_t max_rows = 64;
  int32_t mb_rows = 512;
  uint32_t kv_mode = 0u;
  uint32_t flags = 0u;  // kM5PpFlagExact, kM5PpFlagDet, kM5PpFlagWantMtp, kM5PpFlagAdaptiveMtp
  int32_t load_threads = 0;
  double vram_margin_gb = 0.35;
  double expert_vram_gb = -1.0;
  int32_t draft_depth = 0;
  int32_t max_verify_chain = 4;
  M5PpStageWire stages[kM5PpMaxStages] = {};
};
static_assert(sizeof(M5PpAssignReq) == 832, "M5PpAssignReq must be 832 bytes");

struct alignas(8) M5PpAssignAck {
  int32_t status = 0;
  int32_t n_stages = 0;
  int32_t n_gpus = 0;
  int32_t all_vram = 0;
  double expert_residency = 1.0;
  double load_sec = 0.0;
  uint32_t report_bytes = 0u;  // trailing UTF-8 load report bytes
  uint32_t err_bytes = 0u;     // trailing UTF-8 error bytes (when status != 0)
  int32_t has_mtp = 0;
  int32_t mtp_depth = 0;
  int32_t mtp_max_adaptive_depth = 0;
  int32_t mtp_graphs = 0;
  int32_t max_ver_chains = 0;
  int32_t max_ver_rows = 0;
};
static_assert(sizeof(M5PpAssignAck) == 64, "M5PpAssignAck must be 64 bytes");

struct alignas(8) M5PpSlotMsg {
  int32_t slot = -1;
  uint32_t reserved0 = 0u;
};
static_assert(sizeof(M5PpSlotMsg) == 8, "M5PpSlotMsg must be 8 bytes");

struct alignas(8) M5PpSlotAck {
  int32_t status = 0;
  int32_t slot = -1;
};
static_assert(sizeof(M5PpSlotAck) == 8, "M5PpSlotAck must be 8 bytes");

struct alignas(8) M5PpPrefillMbHdr {
  int32_t slot = 0;
  int32_t pos0 = 0;
  int32_t cb = 0;
  int32_t mb_idx = 0;
  uint32_t flags = 0u;
  uint32_t payload_bytes = 0u;
};
static_assert(sizeof(M5PpPrefillMbHdr) == 24, "M5PpPrefillMbHdr must be 24 bytes");

struct alignas(8) M5PpPrefillRespHdr {
  int32_t status = 0;
  int32_t argmax = -1;
  int32_t n_logits_rows = 0;  // 0, 1 (last row), or cb (all rows)
  int32_t n_stages = 0;
  float stage_ms[kM5PpMaxStages] = {};
  uint32_t err_bytes = 0u;
  uint32_t reserved0 = 0u;
};
static_assert(sizeof(M5PpPrefillRespHdr) == 88, "M5PpPrefillRespHdr must be 88 bytes");

struct alignas(8) M5PpDecodeReqHdr {
  int32_t R = 0;
  uint32_t flags = 0u;          // kM5PpFlagFp16
  uint32_t streams_bytes = 0u;  // [R, 3, D] in FP16 or FP32
  uint32_t meta_bytes = 0u;     // serialized row metas + optional masks/penalties
};
static_assert(sizeof(M5PpDecodeReqHdr) == 16, "M5PpDecodeReqHdr must be 16 bytes");

struct alignas(8) M5PpDecodeRowMeta {
  int32_t slot = 0;
  int32_t pos = 0;
  int32_t token = 0;
  int32_t want_logits = 0;
  int32_t top_k = 0;
  int32_t mask_words = 0;
  int32_t pen_n = 0;
  int32_t reserved0 = 0;
  float repeat_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  float temperature = 0.0f;
};
static_assert(sizeof(M5PpDecodeRowMeta) == 48, "M5PpDecodeRowMeta must be 48 bytes");

struct alignas(8) M5PpDecodeRespHdr {
  int32_t status = 0;
  int32_t R = 0;
  uint32_t payload_bytes = 0u;  // argmax[R] + per-row logits/topk payloads
  uint32_t err_bytes = 0u;
};
static_assert(sizeof(M5PpDecodeRespHdr) == 16, "M5PpDecodeRespHdr must be 16 bytes");

struct alignas(8) M5PpMtpDraftChainReq {
  int32_t slot = 0;
  int32_t root_token = 0;
  int32_t depth = 0;
  int32_t want_probs = 0;
};
static_assert(sizeof(M5PpMtpDraftChainReq) == 16, "M5PpMtpDraftChainReq must be 16 bytes");

struct alignas(8) M5PpMtpDraftChainResp {
  int32_t status = 0;
  int32_t ok_fused = 0;
  int32_t depth = 0;
  uint32_t err_bytes = 0u;
};
static_assert(sizeof(M5PpMtpDraftChainResp) == 16, "M5PpMtpDraftChainResp must be 16 bytes");

struct alignas(8) M5PpMtpDraftSampledReq {
  int32_t slot = 0;
  int32_t root_token = 0;
  int32_t depth = 0;
  int32_t root_pos = 0;
  uint64_t seed = 0ULL;
  float temperature = 0.0f;
  int32_t top_k = 0;
  float top_p = 1.0f;
  float min_p = 0.0f;
};
static_assert(sizeof(M5PpMtpDraftSampledReq) == 40, "M5PpMtpDraftSampledReq must be 40 bytes");

struct alignas(8) M5PpMtpDraftSampledResp {
  int32_t status = 0;
  int32_t ok_fused = 0;
  int32_t depth = 0;
  uint32_t payload_bytes = 0u;
  uint32_t err_bytes = 0u;
  uint32_t reserved0 = 0u;
};
static_assert(sizeof(M5PpMtpDraftSampledResp) == 24, "M5PpMtpDraftSampledResp must be 24 bytes");

struct alignas(8) M5PpMtpDraftStepReq {
  int32_t B = 0;
  int32_t use_trunk_h = 0;
  int32_t want_logits = 0;
  int32_t top_k = 0;
  int32_t want_probs = 0;
  uint32_t meta_bytes = 0u;
};
static_assert(sizeof(M5PpMtpDraftStepReq) == 24, "M5PpMtpDraftStepReq must be 24 bytes");

struct alignas(8) M5PpMtpDraftStepResp {
  int32_t status = 0;
  int32_t B = 0;
  uint32_t payload_bytes = 0u;
  uint32_t err_bytes = 0u;
};
static_assert(sizeof(M5PpMtpDraftStepResp) == 16, "M5PpMtpDraftStepResp must be 16 bytes");

struct alignas(8) M5PpVerifyReqHdr {
  int32_t R = 0;
  int32_t n_chains = 0;
  uint32_t flags = 0u;          // kM5PpFlagFp16
  uint32_t streams_bytes = 0u;  // [R, 3, D] in FP16 or FP32
  uint32_t meta_bytes = 0u;     // ch_slots/ch_offs/ch_lens + M5PpDecodeRowMeta[R] + masks/penalties
  uint32_t reserved0 = 0u;
};
static_assert(sizeof(M5PpVerifyReqHdr) == 24, "M5PpVerifyReqHdr must be 24 bytes");

struct alignas(8) M5PpCommitReqHdr {
  int32_t n_commits = 0;
  uint32_t payload_bytes = 0u;
};
static_assert(sizeof(M5PpCommitReqHdr) == 8, "M5PpCommitReqHdr must be 8 bytes");

struct alignas(8) M5PpCommitItemWire {
  int32_t slot = -1;
  int32_t n_accept_total = 1;
  int32_t n_tokens = 0;
  int32_t bonus_token = -1;
};
static_assert(sizeof(M5PpCommitItemWire) == 16, "M5PpCommitItemWire must be 16 bytes");

struct alignas(8) M5PpCommitRespHdr {
  int32_t status = 0;
  uint32_t err_bytes = 0u;
};
static_assert(sizeof(M5PpCommitRespHdr) == 8, "M5PpCommitRespHdr must be 8 bytes");

struct alignas(8) M5PpFetchLogitsReq {
  int32_t row_idx = 0;
  uint32_t reserved0 = 0u;
};
static_assert(sizeof(M5PpFetchLogitsReq) == 8, "M5PpFetchLogitsReq must be 8 bytes");

struct alignas(8) M5PpFetchLogitsResp {
  int32_t status = 0;
  int32_t n_vocab = 0;
  uint32_t err_bytes = 0u;
  uint32_t reserved0 = 0u;
};
static_assert(sizeof(M5PpFetchLogitsResp) == 16, "M5PpFetchLogitsResp must be 16 bytes");

struct alignas(8) M5PpHeadPrefillWaveHdr {
  int32_t slot = 0;
  int32_t pos0 = 0;
  int32_t n_tokens = 0;
  int32_t mb_rows = 512;
};
static_assert(sizeof(M5PpHeadPrefillWaveHdr) == 16, "M5PpHeadPrefillWaveHdr must be 16 bytes");

struct alignas(8) M5PpHeadStreamsRespHdr {
  int32_t status = 0;
  int32_t mb_idx = 0;
  int32_t R = 0;
  uint32_t flags = 0u;          // kM5PpFlagFp16
  uint32_t streams_bytes = 0u;  // [R, 3, D] in FP16 or FP32
  uint32_t err_bytes = 0u;
  int32_t n_stage_ms = 0;
  uint32_t reserved0 = 0u;
  float stage_ms[kM5PpMaxStages] = {};
};
static_assert(sizeof(M5PpHeadStreamsRespHdr) == 96, "M5PpHeadStreamsRespHdr must be 96 bytes");

struct alignas(8) M5PpHeadDecodeReqHdr {
  int32_t R = 0;
  uint32_t reserved0 = 0u;
};
static_assert(sizeof(M5PpHeadDecodeReqHdr) == 8, "M5PpHeadDecodeReqHdr must be 8 bytes");

struct alignas(8) M5PpHeadVerifyReqHdr {
  int32_t R = 0;
  int32_t n_chains = 0;
  int32_t n_prev_commits = 0;
  uint32_t payload_bytes = 0u;
};
static_assert(sizeof(M5PpHeadVerifyReqHdr) == 16, "M5PpHeadVerifyReqHdr must be 16 bytes");

struct alignas(8) M5PpHeadCommitPair {
  int32_t slot = -1;
  int32_t n_accept_total = 1;
};
static_assert(sizeof(M5PpHeadCommitPair) == 8, "M5PpHeadCommitPair must be 8 bytes");

// ---- CLI / Env Parsers ----

inline bool parse_m5_pp_peer_spec(const std::string& spec, std::string* out_host, uint16_t* out_port,
                                  uint16_t default_port = kM5PpDefaultPort) {
  return parse_m5_remote_aux_spec(spec, out_host, out_port, default_port);
}

inline std::string resolve_m5_pp_peer_spec(const std::string& cli_pp_peer,
                                           const std::optional<std::string>& env_val) {
  auto trim_copy = [](const std::string& raw) -> std::string {
    size_t b = 0;
    while (b < raw.size() && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    size_t e = raw.size();
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    return raw.substr(b, e - b);
  };
  auto is_disable = [](const std::string& s) -> bool {
    std::string lo = s;
    for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return lo == "none" || lo == "off" || lo == "0" || lo == "false";
  };
  const std::string c = trim_copy(cli_pp_peer);
  if (!c.empty()) return is_disable(c) ? std::string{} : c;
  if (env_val.has_value()) {
    const std::string e = trim_copy(*env_val);
    if (!e.empty()) return is_disable(e) ? std::string{} : e;
  }
  return {};
}

// Parses "0,5|1,2,3,4" -> {{0, 5}, {1, 2, 3, 4}}. Returns false on malformed syntax.
inline bool parse_m5_pp_stages_spec(const std::string& spec, std::vector<std::vector<int>>& out_stages) {
  out_stages.clear();
  std::string trimmed;
  for (char c : spec) {
    if (!std::isspace(static_cast<unsigned char>(c))) trimmed.push_back(c);
  }
  if (trimmed.empty()) return false;
  size_t pos = 0;
  while (pos < trimmed.size()) {
    size_t bar = trimmed.find('|', pos);
    if (bar == std::string::npos) bar = trimmed.size();
    const std::string grp = trimmed.substr(pos, bar - pos);
    if (grp.empty()) return false;
    std::vector<int> gids;
    size_t gp = 0;
    while (gp < grp.size()) {
      size_t cm = grp.find(',', gp);
      if (cm == std::string::npos) cm = grp.size();
      const std::string tok = grp.substr(gp, cm - gp);
      if (tok.empty()) return false;
      int v = 0;
      for (char ch : tok) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + (ch - '0');
        if (v > 64) return false;
      }
      gids.push_back(v);
      gp = (cm < grp.size()) ? (cm + 1) : grp.size();
    }
    if (gids.empty() || static_cast<int>(gids.size()) > kM5PpMaxGpusPerStage) return false;
    out_stages.push_back(std::move(gids));
    if (bar == trimmed.size()) break;
    pos = bar + 1;
    if (pos == trimmed.size()) return false;  // trailing '|'
  }
  return !out_stages.empty() && static_cast<int>(out_stages.size()) <= kM5PpMaxStages;
}

// Parses "14,34,44" -> {14, 34, 44}. Strictly ascending positive integers.
inline bool parse_m5_pp_cuts_spec(const std::string& spec, std::vector<int>& out_cuts) {
  out_cuts.clear();
  std::string trimmed;
  for (char c : spec) {
    if (!std::isspace(static_cast<unsigned char>(c))) trimmed.push_back(c);
  }
  if (trimmed.empty()) return false;
  size_t pos = 0;
  while (pos < trimmed.size()) {
    size_t cm = trimmed.find(',', pos);
    if (cm == std::string::npos) cm = trimmed.size();
    const std::string tok = trimmed.substr(pos, cm - pos);
    if (tok.empty()) return false;
    int v = 0;
    for (char ch : tok) {
      if (ch < '0' || ch > '9') return false;
      v = v * 10 + (ch - '0');
      if (v > 10000) return false;
    }
    if (v <= 0 || (!out_cuts.empty() && v <= out_cuts.back())) return false;
    out_cuts.push_back(v);
    if (cm == trimmed.size()) break;
    pos = cm + 1;
    if (pos == trimmed.size()) return false;  // trailing ','
  }
  return !out_cuts.empty();
}

// ---- Topology-Adaptive Stage Grouping & Exact DP Layer Cut Planner ----

struct M5PpNodeGpu {
  int dev_id = 0;
  int sm_arch = 70;
  uint64_t total_bytes = 0ULL;
  uint64_t free_bytes = 0ULL;
};

struct M5PpNodeTopology {
  int node_id = 0;
  std::vector<M5PpNodeGpu> gpus;
  std::vector<std::vector<uint8_t>> nvlink_adj;  // [n][n]
  std::vector<std::vector<uint8_t>> p2p_adj;     // [n][n]
  bool strict_iommu = false;
};

struct M5PpLayerDesc {
  int layer_idx = 0;
  bool is_gdp = false;
  bool is_moe = false;
  bool is_dense = false;
  uint64_t sharded_dense_bytes = 0ULL;     // divides by stage world w
  uint64_t replicated_dense_bytes = 0ULL;  // stays 1x per GPU (except TP-sharded SegRoute on NVLink w>=4)
  uint64_t seg_route_bytes = 0ULL;         // gate_inp + routed_down (subset of replicated_dense_bytes that shards on NVLink w>=4)
  uint64_t exp_bytes = 0ULL;               // routed experts (divides by stage world w)
};

struct M5PpStageSpec {
  int node_id = 0;
  std::vector<int> gpu_ids;
  bool has_nvlink = false;
  bool has_p2p = false;
  uint64_t min_gpu_free_bytes = 0ULL;
  uint64_t min_gpu_total_bytes = 0ULL;
  int layer_beg = 0;
  int layer_end = 0;
  uint64_t est_weights_bytes = 0ULL;
  uint64_t est_kv_state_bytes = 0ULL;
  uint64_t est_scratch_bytes = 0ULL;
  uint64_t est_total_vram_bytes = 0ULL;
  double est_ms_per_mb512 = 0.0;
};

struct M5PpPlanParams {
  int n_embd = 5632;
  int d_lat = 1536;
  int n_expert = 512;
  int k_top = 10;
  int max_exp_ff = 4096;
  int h_gdp = 24;
  int h_q = 16;
  int dense_ff = 12288;
  int shared_ff = 4096;
  int n_vocab = 262144;
  int n_slots = 2;
  int max_context = 32768;
  int mb_rows = 512;
  int idx_topk = 2048;
  uint64_t lm_head_bytes = 0ULL;
  uint64_t mtp_bytes = 0ULL;             // optional mistral5_mtp sidecar total tensor bytes on final stage
  uint64_t mtp_replicated_bytes = 0ULL;  // subset of mtp_bytes replicated per GPU (norms/indexer/router/routed_up/kv)
  uint64_t kv_bytes_per_mqa_tok = 0ULL;  // K + V + scales + idx_k per token per MQA layer
  uint64_t vram_margin_bytes = 350000000ULL;
  int max_ver_rows = 0;                  // >0 when MTP speculative verification snapshots (d_gdp_S_ver/d_h_final_ver) are allocated
  bool exact_mode = false;
  bool det_mode = false;
  bool has_remote_peer = false;
  bool is_vtq_nm = false;
  uint8_t kv_ram_policy = 1u;  // 0=Unset, 1=Auto, 2=ForceOn, 3=ForceOff (matches vx::KvRamPolicy)
};

struct M5PpPlanResult {
  bool feasible = false;
  bool used_relaxed_margin = false;
  uint64_t effective_margin_bytes = 0ULL;
  double bottleneck_ms = 0.0;
  double decode_sum_ms = 0.0;
  std::vector<M5PpStageSpec> stages;
  std::string error;
};

// Groups GPUs on a single node into pipeline stages.
// - If `explicit_stages_spec` is non-empty (e.g. "0,5|1,2,3,4"), uses exact user-specified grouping.
// - If `pure_pp_1gpu` is true, creates 1 stage per GPU (smallest VRAM first -> largest VRAM last).
// - Otherwise (Topology-Adaptive Hybrid TP x PP):
//     1) Keeps largest NVLink clique (>=2 GPUs) intact as a single fast TP stage.
//     2) Groups remaining non-NVLink GPUs by VRAM tier (within 15% of total_bytes).
//     3) Within each VRAM tier of size k:
//        - k==1 -> 1-GPU stage (zero AR)
//        - k==2 -> 1x TP-2 stage (eliminates bin-packing fragmentation across 16 GiB cards!)
//        - k==3 -> 1x TP-2 + 1x 1-GPU stage (even H_gdp=24 & H_q=16 sharding!)
//        - k>=4 -> groups of 2 (or 4 if full P2P and k%4==0)
//     4) Orders PCIe stages before NVLink on Node 0 (early pruned layers -> PCIe, heavy mid layers -> NVLink),
//        and smallest VRAM tier first -> largest VRAM tier last on Node 1 (largest GPU holds lm_head + tail!).
inline std::vector<M5PpStageSpec> group_m5_node_stages(
    const M5PpNodeTopology& topo,
    bool pure_pp_1gpu,
    const std::string& explicit_stages_spec = {},
    bool is_remote_node = false) {
  const int n = static_cast<int>(topo.gpus.size());
  if (n <= 0) return {};

  auto find_local_idx = [&](int dev_id) -> int {
    for (int i = 0; i < n; ++i) {
      if (topo.gpus[static_cast<size_t>(i)].dev_id == dev_id) return i;
    }
    return -1;
  };

  auto make_stage = [&](const std::vector<int>& local_idxs) -> M5PpStageSpec {
    M5PpStageSpec st{};
    st.node_id = topo.node_id;
    st.min_gpu_free_bytes = std::numeric_limits<uint64_t>::max();
    st.min_gpu_total_bytes = std::numeric_limits<uint64_t>::max();
    const int sw = static_cast<int>(local_idxs.size());
    st.has_nvlink = (sw > 1);
    st.has_p2p = (sw > 1);
    for (int li : local_idxs) {
      const auto& g = topo.gpus[static_cast<size_t>(li)];
      st.gpu_ids.push_back(g.dev_id);
      st.min_gpu_free_bytes = std::min(st.min_gpu_free_bytes, g.free_bytes);
      st.min_gpu_total_bytes = std::min(st.min_gpu_total_bytes, g.total_bytes);
    }
    if (sw > 1) {
      for (int a = 0; a < sw; ++a) {
        const int ia = local_idxs[static_cast<size_t>(a)];
        for (int b = 0; b < sw; ++b) {
          if (a == b) continue;
          const int ib = local_idxs[static_cast<size_t>(b)];
          const bool nv = (static_cast<size_t>(ia) < topo.nvlink_adj.size() &&
                           static_cast<size_t>(ib) < topo.nvlink_adj[static_cast<size_t>(ia)].size() &&
                           topo.nvlink_adj[static_cast<size_t>(ia)][static_cast<size_t>(ib)] != 0u);
          const bool p2p = (static_cast<size_t>(ia) < topo.p2p_adj.size() &&
                            static_cast<size_t>(ib) < topo.p2p_adj[static_cast<size_t>(ia)].size() &&
                            topo.p2p_adj[static_cast<size_t>(ia)][static_cast<size_t>(ib)] != 0u);
          if (!nv) st.has_nvlink = false;
          if (!p2p && !nv) st.has_p2p = false;
        }
      }
      if (!st.has_nvlink && topo.strict_iommu) {
        st.has_p2p = false;
      }
    }
    if (st.min_gpu_free_bytes == std::numeric_limits<uint64_t>::max()) st.min_gpu_free_bytes = 0ULL;
    if (st.min_gpu_total_bytes == std::numeric_limits<uint64_t>::max()) st.min_gpu_total_bytes = 0ULL;
    return st;
  };

  if (!explicit_stages_spec.empty()) {
    std::vector<std::vector<int>> parsed;
    if (!parse_m5_pp_stages_spec(explicit_stages_spec, parsed)) return {};
    std::vector<uint8_t> used(static_cast<size_t>(n), 0u);
    std::vector<M5PpStageSpec> out;
    for (const auto& grp : parsed) {
      std::vector<int> idxs;
      for (int gid : grp) {
        const int li = find_local_idx(gid);
        if (li < 0 || used[static_cast<size_t>(li)]) return {};
        used[static_cast<size_t>(li)] = 1u;
        idxs.push_back(li);
      }
      out.push_back(make_stage(idxs));
    }
    return out;
  }

  if (pure_pp_1gpu || n == 1) {
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return topo.gpus[static_cast<size_t>(a)].total_bytes < topo.gpus[static_cast<size_t>(b)].total_bytes;
    });
    std::vector<M5PpStageSpec> out;
    out.reserve(static_cast<size_t>(n));
    for (int idx : order) out.push_back(make_stage({idx}));
    return out;
  }

  // 1. Find all NVLink cliques greedily (largest first, size >= 2).
  std::vector<uint8_t> used(static_cast<size_t>(n), 0u);
  std::vector<std::vector<int>> nv_groups;
  while (true) {
    std::vector<int> best_clique;
    for (int seed = 0; seed < n; ++seed) {
      if (used[static_cast<size_t>(seed)]) continue;
      std::vector<int> clq{seed};
      for (int cand = 0; cand < n; ++cand) {
        if (cand == seed || used[static_cast<size_t>(cand)]) continue;
        bool ok = true;
        for (int m : clq) {
          const bool fwd = (static_cast<size_t>(m) < topo.nvlink_adj.size() &&
                            static_cast<size_t>(cand) < topo.nvlink_adj[static_cast<size_t>(m)].size() &&
                            topo.nvlink_adj[static_cast<size_t>(m)][static_cast<size_t>(cand)] != 0u);
          const bool rev = (static_cast<size_t>(cand) < topo.nvlink_adj.size() &&
                            static_cast<size_t>(m) < topo.nvlink_adj[static_cast<size_t>(cand)].size() &&
                            topo.nvlink_adj[static_cast<size_t>(cand)][static_cast<size_t>(m)] != 0u);
          if (!fwd || !rev) {
            ok = false;
            break;
          }
        }
        // Only keep GPUs of matching VRAM tier (within 15%) inside a single TP stage.
        if (ok) {
          const uint64_t t0 = topo.gpus[static_cast<size_t>(seed)].total_bytes;
          const uint64_t tc = topo.gpus[static_cast<size_t>(cand)].total_bytes;
          const uint64_t hi = std::max(t0, tc);
          const uint64_t lo = std::min(t0, tc);
          if (hi > 0 && static_cast<double>(hi - lo) / static_cast<double>(hi) > 0.15) ok = false;
        }
        if (ok) clq.push_back(cand);
      }
      if (clq.size() > best_clique.size()) best_clique = std::move(clq);
    }
    if (best_clique.size() < 2u) break;
    std::sort(best_clique.begin(), best_clique.end());
    for (int idx : best_clique) used[static_cast<size_t>(idx)] = 1u;
    nv_groups.push_back(std::move(best_clique));
  }

  // 2. Group remaining (non-NVLink) GPUs into VRAM tiers (within 15% of tier leader).
  std::vector<int> rem;
  for (int i = 0; i < n; ++i) {
    if (!used[static_cast<size_t>(i)]) rem.push_back(i);
  }
  std::stable_sort(rem.begin(), rem.end(), [&](int a, int b) {
    return topo.gpus[static_cast<size_t>(a)].total_bytes < topo.gpus[static_cast<size_t>(b)].total_bytes;
  });

  std::vector<std::vector<int>> tiers;
  for (int idx : rem) {
    const uint64_t tb = topo.gpus[static_cast<size_t>(idx)].total_bytes;
    bool placed = false;
    for (auto& tier : tiers) {
      const uint64_t tb0 = topo.gpus[static_cast<size_t>(tier[0])].total_bytes;
      const uint64_t hi = std::max(tb, tb0);
      const uint64_t lo = std::min(tb, tb0);
      if (hi == 0 || static_cast<double>(hi - lo) / static_cast<double>(hi) <= 0.15) {
        tier.push_back(idx);
        placed = true;
        break;
      }
    }
    if (!placed) tiers.push_back({idx});
  }

  std::vector<M5PpStageSpec> pcie_stages;
  for (auto& tier : tiers) {
    const size_t k = tier.size();
    size_t i = 0;
    while (i < k) {
      const size_t left = k - i;
      if (left == 1u) {
        pcie_stages.push_back(make_stage({tier[i]}));
        i += 1u;
      } else {
        // Pair into TP-2 stages (even H_gdp=24 & H_q=16 sharding, eliminates 16 GiB bin-packing waste!).
        pcie_stages.push_back(make_stage({tier[i], tier[i + 1u]}));
        i += 2u;
      }
    }
  }

  std::vector<M5PpStageSpec> nv_stages;
  for (const auto& clq : nv_groups) nv_stages.push_back(make_stage(clq));
  std::stable_sort(nv_stages.begin(), nv_stages.end(), [](const M5PpStageSpec& a, const M5PpStageSpec& b) {
    return a.min_gpu_total_bytes < b.min_gpu_total_bytes;
  });

  // Order stages cleanly:
  // - On remote node (tail) or single-node with mixed VRAM: sort by ascending min_gpu_total_bytes so
  //   largest VRAM GPU (e.g. 32 GiB on epyc2) sits LAST and owns lm_head + tail layers with zero AR!
  // - Among equal-VRAM stages: PCIe stages first (early pruned layers) -> NVLink clique after (heavy mid layers).
  std::vector<M5PpStageSpec> out;
  out.reserve(pcie_stages.size() + nv_stages.size());
  for (auto& s : pcie_stages) out.push_back(std::move(s));
  for (auto& s : nv_stages) out.push_back(std::move(s));
  std::stable_sort(out.begin(), out.end(), [&](const M5PpStageSpec& a, const M5PpStageSpec& b) {
    const uint64_t hi = std::max(a.min_gpu_total_bytes, b.min_gpu_total_bytes);
    const uint64_t lo = std::min(a.min_gpu_total_bytes, b.min_gpu_total_bytes);
    if (hi > 0 && static_cast<double>(hi - lo) / static_cast<double>(hi) > 0.15) {
      return a.min_gpu_total_bytes < b.min_gpu_total_bytes;
    }
    if (a.has_nvlink != b.has_nvlink) {
      // On Node 0 (primary): PCIe first, NVLink second (early pruned layers on TP2-PCIe, big mid layers on NVLink4).
      // On Node 1 (remote): NVLink first (if epyc2 16G+16G SXM2 has NVLink!), then PCIe 16G, then 32G (handled above).
      return is_remote_node ? a.has_nvlink : !a.has_nvlink;
    }
    return false;
  });
  return out;
}

inline uint64_t estimate_m5_pp_stage_scratch_bytes(const M5PpStageSpec& st, bool is_final_stage,
                                                   bool has_gdp, bool has_mqa, const M5PpPlanParams& p,
                                                   bool is_first_stage = false, bool has_dense = true,
                                                   int n_gdp_local = 0) {
  const int sw = std::max(1, static_cast<int>(st.gpu_ids.size()));
  const int br = std::max(64, p.mb_rows);
  const int H_l = (p.h_gdp + sw - 1) / sw;
  const int Q_l = (p.h_q + sw - 1) / sw;
  const int F_l = (p.dense_ff + sw - 1) / sw;
  const int SF_l = (p.shared_ff + sw - 1) / sw;
  const int eff_f_l = has_dense ? std::max(F_l, SF_l) : SF_l;
  const int V_l = (p.n_vocab + sw - 1) / sw;
  const bool stage_has_mtp = is_final_stage && (p.mtp_bytes > 0ULL);

  uint64_t b = 0ULL;
  // Core FP32 activations (d_emb only on stage 0 or final stage with MTP; d_ff_h sized to eff_f_l)
  const uint64_t emb_mult = (is_first_stage || stage_has_mtp) ? 9ULL : 8ULL;
  const uint64_t row_floats =
      static_cast<uint64_t>(p.n_embd) * emb_mult +
      (has_gdp ? (static_cast<uint64_t>(H_l) * (704ULL * 2ULL + 64ULL * 2ULL + 4ULL)) : 0ULL) +
      ((has_mqa || stage_has_mtp) ? (static_cast<uint64_t>(Q_l) * 512ULL + 1280ULL) : 0ULL) +
      static_cast<uint64_t>(eff_f_l) +
      static_cast<uint64_t>(p.n_expert) +
      static_cast<uint64_t>(p.d_lat) * 3ULL;
  b += static_cast<uint64_t>(br) * row_floats * 4ULL;
  // d_ar_buf + d_split_attn
  b += static_cast<uint64_t>(br) * static_cast<uint64_t>(p.d_lat + p.n_embd) * 4ULL;
  b += static_cast<uint64_t>(std::max(1024, br)) * static_cast<uint64_t>(Q_l) * 258ULL * 4ULL;

  // Multi-GPU AR + LL8 rings
  if (sw > 1) {
    const uint64_t ar_elems = static_cast<uint64_t>(br) * static_cast<uint64_t>(p.d_lat + p.n_embd);
    b += 2ULL * ar_elems * 2ULL;  // d_ar_f16[2]
    if (st.has_nvlink && sw == 4 && !p.det_mode) {
      b += 2ULL * ((ar_elems + 3ULL) / 4ULL) * 2ULL;  // d_ar_rs_f16[2]
    }
    if (p.det_mode) b += 2ULL * ar_elems * 4ULL;  // d_ar_f32[2]
    if (st.has_p2p || st.has_nvlink) {
      b += 4ULL * static_cast<uint64_t>(sw) * 32ULL * static_cast<uint64_t>(p.d_lat + p.n_embd) * 8ULL;  // LL8 ring
    }
  }

  // Q8 scratch + MoE grouped VTQ scratch (VTQ-NM fast prefill uses FusedRelu2F16 2 B/elem d_exp_h & skips d_exp_hq/d_exp_h_rot_f16)
  const int mtp_k_q8 = stage_has_mtp ? (2 * p.n_embd) : 0;
  const int max_k_q8 = std::max({p.n_embd, eff_f_l, SF_l, has_mqa ? (Q_l * 256) : 0, mtp_k_q8});
  b += static_cast<uint64_t>(br) * static_cast<uint64_t>((max_k_q8 + 31) / 32) * 36ULL;
  const bool nm_f16 = p.is_vtq_nm && !p.det_mode;
  const uint64_t h_eb = nm_f16 ? 2ULL : 4ULL;
  const int eff_exp_ff = std::max(128, p.max_exp_ff);
  int max_cells = std::min(br * p.k_top, 10240);
  if (st.min_gpu_total_bytes <= (20ULL << 30)) {
    const int byte_cap = std::max(std::max(64 * p.k_top, 1024),
                                  static_cast<int>((144ULL << 20) / (static_cast<size_t>(eff_exp_ff) * h_eb)));
    max_cells = std::min(max_cells, byte_cap);
  } else if (eff_exp_ff > 4096) {
    const int byte_cap = std::max(std::max(64 * p.k_top, 1024),
                                  static_cast<int>((288ULL << 20) / (static_cast<size_t>(eff_exp_ff) * h_eb)));
    max_cells = std::min(max_cells, byte_cap);
  }
  b += static_cast<uint64_t>(max_cells) * static_cast<uint64_t>(eff_exp_ff) * h_eb;  // d_exp_h
  if (!p.is_vtq_nm) {
    b += static_cast<uint64_t>(max_cells) * static_cast<uint64_t>(std::max(1, eff_exp_ff >> 7)) * 144ULL;  // d_exp_hq
    if (!p.det_mode) {
      b += static_cast<uint64_t>(max_cells) * static_cast<uint64_t>(eff_exp_ff) * 2ULL;  // d_exp_h_rot_f16
    }
  }
  if (!p.det_mode) {
    b += static_cast<uint64_t>(br) * static_cast<uint64_t>(p.d_lat) * 2ULL;  // d_z_rot_f16
  }

  // Lazy DSA (capped at 64 MiB dynamically, min 32 rows) + WY + cuBLAS scratch
  if (has_mqa && p.max_context > p.idx_topk) {
    const uint64_t row_b = std::max<uint64_t>(1ULL, static_cast<uint64_t>(p.max_context) * 4ULL);
    const uint64_t cap_rows = std::max<uint64_t>(32ULL, (64ULL << 20) / row_b);
    const uint64_t dsa_rows = std::min<uint64_t>(static_cast<uint64_t>(br), cap_rows);
    b += dsa_rows * row_b;
    b += static_cast<uint64_t>(br) * static_cast<uint64_t>(p.idx_topk) * 4ULL;
  }
  if (has_gdp) {
    const uint64_t n_chunks = static_cast<uint64_t>((br + 15) / 16);
    b += n_chunks * static_cast<uint64_t>(H_l) * 18208ULL * 4ULL;
  }
  if (!p.det_mode) {
    // cuBLAS scratch: dense/GDP/MQA use temporary w_f16 (up to 64 MiB) + x_f16; VTQ-NM auto-gates cuBLAS MoE off.
    b += (has_dense || sw <= 2) ? (64ULL << 20) : (48ULL << 20);
    b += static_cast<uint64_t>(br) * static_cast<uint64_t>(max_k_q8) * 2ULL;  // cuBLAS x_f16
    b += p.is_vtq_nm ? (16ULL << 20) : (40ULL << 20);  // cuBLAS handle + workspace (+ moe_out_f32 for non-NM)
  }

  // Double-buffered PP handoff scratch (split RX on s_rank==0 & TX on s_rank==sw-1 for sw>1!)
  const uint64_t pp_f32_pair = 2ULL * static_cast<uint64_t>(br) * 3ULL * static_cast<uint64_t>(p.n_embd) * 4ULL;
  const uint64_t pp_f16_pair = 2ULL * static_cast<uint64_t>(br) * 3ULL * static_cast<uint64_t>(p.n_embd) * 2ULL;
  const uint64_t rx_b = is_first_stage ? 0ULL : pp_f32_pair;
  const uint64_t tx_b = is_final_stage ? 0ULL : (pp_f32_pair + (p.has_remote_peer ? pp_f16_pair : 0ULL));
  b += (sw > 1) ? std::max(rx_b, tx_b) : (rx_b + tx_b);

  // Final stage logits + topk + MTP scratch
  if (is_final_stage) {
    b += 32ULL * static_cast<uint64_t>(V_l) * 4ULL;  // d_logits
    b += static_cast<uint64_t>(br) * static_cast<uint64_t>(p.n_embd) * 4ULL;  // d_h_final
    if (stage_has_mtp) {
      b += static_cast<uint64_t>(br) * 4ULL * static_cast<uint64_t>(p.n_embd) * 4ULL;  // d_mtp_cat/x/res
      b += static_cast<uint64_t>(std::max(1, p.max_ver_rows)) * static_cast<uint64_t>(p.n_embd) * 4ULL;  // d_h_final_ver
      if (!p.det_mode && (p.n_embd % 256) == 0) {
        // Reserve space for private Q4S drafter lm_head (+ runtime slack on multi-GPU tail) so
        // draft_lm_head_q4 always activates cleanly with 100% All-VRAM & CUDA graphs enabled.
        b += static_cast<uint64_t>(V_l) * (static_cast<uint64_t>(p.n_embd >> 1) + static_cast<uint64_t>(p.n_embd >> 4));
        if (sw >= 2) b += (128ULL << 20);
      }
    }
  }
  // Speculative verify GDP state snapshots (d_gdp_S_ver + d_gdp_qkv_ver) when MTP is active
  if (p.max_ver_rows > 0 && has_gdp && n_gdp_local > 0) {
    const uint64_t per_row_gdp = static_cast<uint64_t>(n_gdp_local) * static_cast<uint64_t>(H_l) *
                                 (64ULL * 128ULL + (p.det_mode ? (3ULL * 704ULL) : 704ULL)) * 4ULL;
    b += static_cast<uint64_t>(p.max_ver_rows) * per_row_gdp;
  }

  // Small runtime buffers / allocator fragmentation / lazy WY workspace pad (CUDA context already excluded from free_bytes)
  b += (is_final_stage && sw >= 2) ? (160ULL << 20) : (48ULL << 20);
  return b;
}

// Exact DP layer-cut planner minimizing max-stage compute time subject to per-GPU VRAM budgets.
inline M5PpPlanResult plan_m5_pp_layer_cuts(
    std::vector<M5PpStageSpec> stages,
    const std::vector<M5PpLayerDesc>& layers,
    const M5PpPlanParams& params,
    const std::vector<int>& explicit_cuts = {}) {
  M5PpPlanResult res{};
  const int S = static_cast<int>(stages.size());
  const int L = static_cast<int>(layers.size());
  if (S <= 0 || L <= 0 || S > L) {
    res.error = "invalid stage/layer count for PP planner";
    return res;
  }

  // Prefix sums for O(1) range queries over [a, b).
  std::vector<uint64_t> pref_sh_dense(static_cast<size_t>(L + 1), 0ULL);
  std::vector<uint64_t> pref_rep_dense(static_cast<size_t>(L + 1), 0ULL);
  std::vector<uint64_t> pref_seg_rt(static_cast<size_t>(L + 1), 0ULL);
  std::vector<uint64_t> pref_exp(static_cast<size_t>(L + 1), 0ULL);
  std::vector<int> pref_gdp(static_cast<size_t>(L + 1), 0);
  std::vector<int> pref_mqa(static_cast<size_t>(L + 1), 0);
  std::vector<int> pref_moe(static_cast<size_t>(L + 1), 0);
  std::vector<int> pref_dense(static_cast<size_t>(L + 1), 0);
  for (int i = 0; i < L; ++i) {
    const auto& ld = layers[static_cast<size_t>(i)];
    pref_sh_dense[static_cast<size_t>(i + 1)] = pref_sh_dense[static_cast<size_t>(i)] + ld.sharded_dense_bytes;
    pref_rep_dense[static_cast<size_t>(i + 1)] = pref_rep_dense[static_cast<size_t>(i)] + ld.replicated_dense_bytes;
    pref_seg_rt[static_cast<size_t>(i + 1)] = pref_seg_rt[static_cast<size_t>(i)] + ld.seg_route_bytes;
    pref_exp[static_cast<size_t>(i + 1)] = pref_exp[static_cast<size_t>(i)] + ld.exp_bytes;
    pref_gdp[static_cast<size_t>(i + 1)] = pref_gdp[static_cast<size_t>(i)] + (ld.is_gdp ? 1 : 0);
    pref_mqa[static_cast<size_t>(i + 1)] = pref_mqa[static_cast<size_t>(i)] + (ld.is_gdp ? 0 : 1);
    pref_moe[static_cast<size_t>(i + 1)] = pref_moe[static_cast<size_t>(i)] + (ld.is_moe ? 1 : 0);
    pref_dense[static_cast<size_t>(i + 1)] = pref_dense[static_cast<size_t>(i)] + (ld.is_dense ? 1 : 0);
  }

  // Per-head GDP state bytes per slot (S [64, 128] + conv [3, 704] in FP32)
  const uint64_t gdp_bytes_per_head = (64ULL * 128ULL + 3ULL * 704ULL) * 4ULL;

  struct RangeCost {
    uint64_t weights_b = 0ULL;
    uint64_t kv_state_b = 0ULL;
    uint64_t scratch_b = 0ULL;
    uint64_t total_vram_b = 0ULL;
    double est_ms = 0.0;
    double est_dec_ms = 0.0;
  };

  auto eval_stage_range = [&](int s, int a, int b) -> RangeCost {
    RangeCost c{};
    const auto& st = stages[static_cast<size_t>(s)];
    const int sw = std::max(1, static_cast<int>(st.gpu_ids.size()));
    const bool is_final = (s == S - 1);
    const uint64_t sh_d = pref_sh_dense[static_cast<size_t>(b)] - pref_sh_dense[static_cast<size_t>(a)];
    const uint64_t rep_d = pref_rep_dense[static_cast<size_t>(b)] - pref_rep_dense[static_cast<size_t>(a)];
    const uint64_t seg_rt = pref_seg_rt[static_cast<size_t>(b)] - pref_seg_rt[static_cast<size_t>(a)];
    const uint64_t exp_b = pref_exp[static_cast<size_t>(b)] - pref_exp[static_cast<size_t>(a)];
    const int n_g = pref_gdp[static_cast<size_t>(b)] - pref_gdp[static_cast<size_t>(a)];
    const int n_m = pref_mqa[static_cast<size_t>(b)] - pref_mqa[static_cast<size_t>(a)];
    const int n_e = pref_moe[static_cast<size_t>(b)] - pref_moe[static_cast<size_t>(a)];
    const int n_df = pref_dense[static_cast<size_t>(b)] - pref_dense[static_cast<size_t>(a)];

    // TP-sharded SegRoute activates on NVLink stages with sw >= 4 and !det_mode
    const bool tp_seg_rt = (st.has_nvlink && sw >= 4 && !params.det_mode);
    const uint64_t eff_rep = tp_seg_rt ? (rep_d - seg_rt + (seg_rt + static_cast<uint64_t>(sw) - 1ULL) / static_cast<uint64_t>(sw)) : rep_d;
    const uint64_t head_b = is_final ? ((params.lm_head_bytes + static_cast<uint64_t>(sw) - 1ULL) / static_cast<uint64_t>(sw)) : 0ULL;
    const uint64_t mtp_rep = std::min(params.mtp_bytes, params.mtp_replicated_bytes);
    const uint64_t mtp_sh = params.mtp_bytes - mtp_rep;
    const uint64_t mtp_b =
        is_final ? (((mtp_sh + static_cast<uint64_t>(sw) - 1ULL) / static_cast<uint64_t>(sw)) + mtp_rep) : 0ULL;
    // Small ~0.4% alignment/padding factor for ragged VTQ slabs (2 MiB slab granularity)
    const uint64_t sh_exp = (exp_b + static_cast<uint64_t>(sw) - 1ULL) / static_cast<uint64_t>(sw);
    c.weights_b = (sh_d + static_cast<uint64_t>(sw) - 1ULL) / static_cast<uint64_t>(sw) +
                  eff_rep + sh_exp + (sh_exp / 256ULL) + head_b + mtp_b;

    const int H_l = (params.h_gdp + sw - 1) / sw;
    const uint64_t gdp_b = static_cast<uint64_t>(params.n_slots) * static_cast<uint64_t>(n_g) *
                           static_cast<uint64_t>(H_l) * gdp_bytes_per_head;
    const int eff_mqa = n_m + ((is_final && params.mtp_bytes > 0ULL) ? 1 : 0);
    const uint64_t full_kv_b = static_cast<uint64_t>(params.n_slots) * static_cast<uint64_t>(eff_mqa) *
                               static_cast<uint64_t>(params.max_context) * params.kv_bytes_per_mqa_tok;
    c.scratch_b = estimate_m5_pp_stage_scratch_bytes(st, is_final, n_g > 0, n_m > 0, params, s == 0, n_df > 0, n_g);
    uint64_t kv_vram_b = full_kv_b;
    if (eff_mqa > 0 && full_kv_b > 0ULL && params.kv_ram_policy != 3u) {  // !ForceOff
      const uint64_t page_b = static_cast<uint64_t>(eff_mqa) * static_cast<uint64_t>(64) * params.kv_bytes_per_mqa_tok;
      const uint64_t min_hot_b = std::min<uint64_t>(full_kv_b, static_cast<uint64_t>(65) * page_b);  // 64 hot + 1 sink page (4K tokens)
      if (params.kv_ram_policy == 2u) {  // ForceOn (--kv-ram=1): lean <= 2% VRAM hot ring
        const uint64_t cap2 = static_cast<uint64_t>(0.02 * static_cast<double>(st.min_gpu_total_bytes));
        const uint64_t lean_b = std::min<uint64_t>(
            full_kv_b, std::min<uint64_t>(static_cast<uint64_t>(129) * page_b, std::max<uint64_t>(min_hot_b, cap2)));
        kv_vram_b = (st.min_gpu_free_bytes > c.weights_b + gdp_b + c.scratch_b + lean_b) ? lean_b : 0ULL;
      } else {  // Auto / Unset: spill cold KV pages to RAM when full static KV would overflow or steal >6% VRAM
        const uint64_t cap6 = static_cast<uint64_t>(0.06 * static_cast<double>(st.min_gpu_total_bytes));
        const uint64_t full_tot = c.weights_b + gdp_b + full_kv_b + c.scratch_b;
        const uint64_t avail_for_kv =
            (st.min_gpu_free_bytes > c.weights_b + gdp_b + c.scratch_b + params.vram_margin_bytes)
                ? (st.min_gpu_free_bytes - c.weights_b - gdp_b - c.scratch_b - params.vram_margin_bytes)
                : 0ULL;
        if (st.min_gpu_free_bytes > 0ULL &&
            (full_tot + params.vram_margin_bytes > st.min_gpu_free_bytes) &&
            full_kv_b > cap6) {
          const uint64_t hot_cap = std::max(min_hot_b, std::min(cap6, avail_for_kv));
          kv_vram_b = std::min(full_kv_b, hot_cap);
        }
      }
    }
    c.kv_state_b = gdp_b + kv_vram_b;
    c.total_vram_b = c.weights_b + c.kv_state_b + c.scratch_b;

    // Empirically calibrated Volta V100 MB=512 prefill latency model (ms) from live 9x V100 Flash-422B profiling:
    // Matches live S0(L0-13)=121ms, S1(L14-33)=107ms, R0(L34-42)=116.5ms, R1(L43-51)=120.5ms within ~3%!
    const double inv_w = 1.0 / static_cast<double>(sw);
    const double exp_gb_per_gpu = static_cast<double>(exp_b) * inv_w / 1e9;
    const double ar_per_ar =
        (sw == 1) ? 0.0 : (st.has_nvlink ? 0.25 : (st.has_p2p ? 0.70 : 1.75));
    const int n_ars = (b - a) + n_df + n_e;
    const double mixer_ms = static_cast<double>(n_g) * (0.40 + 3.80 * inv_w) +
                            static_cast<double>(n_m) * (2.50 + 4.00 * inv_w);
    const double ffn_ms = static_cast<double>(n_df) * (0.40 + 4.90 * inv_w) +
                          static_cast<double>(n_e) * (0.50 + 1.45 * inv_w) +
                          exp_gb_per_gpu * 2.95;
    const double ar_ms = static_cast<double>(n_ars) * ar_per_ar;
    const double head_ms = is_final ? (1.2 * inv_w) : 0.0;
    c.est_ms = mixer_ms + ffn_ms + ar_ms + head_ms;
    // Calibrated R=4 decode/verify latency model (ms) for stage-order selection & tie-breaking:
    // Every layer placed on TP=1 (~1.12 ms/MoE) costs ~2.8x more decode latency than TP=4 NVLink (~0.39 ms/MoE).
    const double base_dec_l = (sw == 1) ? 1.12 : (st.has_nvlink ? (1.56 * inv_w) : (1.20 * inv_w));
    const double dec_ar_l = (sw == 1) ? 0.0 : (st.has_nvlink ? 0.02 : (st.has_p2p ? 0.06 : 0.09));
    const double n_non_moe = static_cast<double>((b - a) - n_e);
    c.est_dec_ms = static_cast<double>(n_e) * base_dec_l + n_non_moe * (base_dec_l * 0.55) +
                   static_cast<double>(n_ars) * dec_ar_l +
                   (is_final ? (6.20 * inv_w) : 0.0);
    return c;
  };

  // Explicit VX_M5_PP_CUTS override path
  if (!explicit_cuts.empty()) {
    if (static_cast<int>(explicit_cuts.size()) != S - 1) {
      res.error = "explicit VX_M5_PP_CUTS count does not match (num_stages - 1)";
      return res;
    }
    int prev = 0;
    double max_ms = 0.0;
    double dec_sum = 0.0;
    for (int s = 0; s < S; ++s) {
      const int cur_end = (s < S - 1) ? explicit_cuts[static_cast<size_t>(s)] : L;
      if (cur_end <= prev || cur_end > L) {
        res.error = "explicit VX_M5_PP_CUTS boundaries out of range";
        return res;
      }
      const RangeCost rc = eval_stage_range(s, prev, cur_end);
      auto& st = stages[static_cast<size_t>(s)];
      st.layer_beg = prev;
      st.layer_end = cur_end;
      st.est_weights_bytes = rc.weights_b;
      st.est_kv_state_bytes = rc.kv_state_b;
      st.est_scratch_bytes = rc.scratch_b;
      st.est_total_vram_bytes = rc.total_vram_b;
      st.est_ms_per_mb512 = rc.est_ms;
      max_ms = std::max(max_ms, rc.est_ms);
      dec_sum += rc.est_dec_ms;
      prev = cur_end;
    }
    res.feasible = true;
    res.effective_margin_bytes = params.vram_margin_bytes;
    res.bottleneck_ms = max_ms;
    res.decode_sum_ms = dec_sum;
    res.stages = std::move(stages);
    return res;
  }

  // Exact DP solver over (stage s, end layer b):
  // Evaluate safe margin tiers (down to 64 MiB free headroom above weights + KV + full scratch) and adopt
  // a tighter safe margin whenever it cuts max-stage bottleneck latency by >= 1.5% (e.g., avoiding an
  // imbalanced 6-MoE tail stage on tight 9x V100 packing). Fall back to 0-margin only if no safe tier fits.
  const uint64_t margin_trials[5] = {
      params.vram_margin_bytes,
      params.vram_margin_bytes / 2ULL,
      128ULL << 20,
      64ULL << 20,
      0ULL,
  };

  bool best_found = false;
  M5PpPlanResult best_res{};
  double best_max = 1e30;
  double best_sum = 1e30;

  for (int mt = 0; mt < 5; ++mt) {
    if (mt == 4 && best_found) break;  // Never drop to 0-margin if a >= 64 MiB safe plan already fits!
    const uint64_t margin = margin_trials[mt];
    const double kInf = 1e30;
    std::vector<std::vector<double>> dp_max(static_cast<size_t>(S + 1),
                                            std::vector<double>(static_cast<size_t>(L + 1), kInf));
    std::vector<std::vector<double>> dp_sum(static_cast<size_t>(S + 1),
                                            std::vector<double>(static_cast<size_t>(L + 1), kInf));
    std::vector<std::vector<int>> parent(static_cast<size_t>(S + 1),
                                         std::vector<int>(static_cast<size_t>(L + 1), -1));
    dp_max[0][0] = 0.0;
    dp_sum[0][0] = 0.0;

    for (int s = 0; s < S; ++s) {
      const uint64_t free_b = stages[static_cast<size_t>(s)].min_gpu_free_bytes;
      const uint64_t usable = (free_b > margin) ? (free_b - margin) : 0ULL;
      const int min_a = s;
      const int max_a = L - (S - s);
      for (int a = min_a; a <= max_a; ++a) {
        if (dp_max[static_cast<size_t>(s)][static_cast<size_t>(a)] >= kInf * 0.5) continue;
        const int max_b = L - (S - 1 - s);
        for (int b = a + 1; b <= max_b; ++b) {
          const RangeCost rc = eval_stage_range(s, a, b);
          if (usable > 0ULL && rc.total_vram_b > usable) {
            // Weights & KV are monotonically non-decreasing in b; can break early once exceeded!
            break;
          }
          const double cand_max = std::max(dp_max[static_cast<size_t>(s)][static_cast<size_t>(a)], rc.est_ms);
          const double cand_sum = dp_sum[static_cast<size_t>(s)][static_cast<size_t>(a)] + rc.est_ms;
          const double cur_max = dp_max[static_cast<size_t>(s + 1)][static_cast<size_t>(b)];
          const double cur_sum = dp_sum[static_cast<size_t>(s + 1)][static_cast<size_t>(b)];
          if (cand_max + 1e-6 < cur_max || (std::fabs(cand_max - cur_max) <= 1e-6 && cand_sum + 1e-6 < cur_sum)) {
            dp_max[static_cast<size_t>(s + 1)][static_cast<size_t>(b)] = cand_max;
            dp_sum[static_cast<size_t>(s + 1)][static_cast<size_t>(b)] = cand_sum;
            parent[static_cast<size_t>(s + 1)][static_cast<size_t>(b)] = a;
          }
        }
      }
    }

    if (dp_max[static_cast<size_t>(S)][static_cast<size_t>(L)] < kInf * 0.5) {
      const double cand_bn = dp_max[static_cast<size_t>(S)][static_cast<size_t>(L)];
      const double cand_sm = dp_sum[static_cast<size_t>(S)][static_cast<size_t>(L)];
      const bool take = !best_found || (cand_bn < best_max * 0.985) ||
                        (std::fabs(cand_bn - best_max) <= 1e-6 && cand_sm < best_sum * 0.99);
      if (take) {
        std::vector<int> bounds(static_cast<size_t>(S + 1), 0);
        bounds[static_cast<size_t>(S)] = L;
        for (int s = S; s >= 1; --s) {
          bounds[static_cast<size_t>(s - 1)] = parent[static_cast<size_t>(s)][static_cast<size_t>(bounds[static_cast<size_t>(s)])];
        }
        std::vector<M5PpStageSpec> cand_stages = stages;
        double cand_dec_sum = 0.0;
        for (int s = 0; s < S; ++s) {
          const int a = bounds[static_cast<size_t>(s)];
          const int b = bounds[static_cast<size_t>(s + 1)];
          const RangeCost rc = eval_stage_range(s, a, b);
          auto& st = cand_stages[static_cast<size_t>(s)];
          st.layer_beg = a;
          st.layer_end = b;
          st.est_weights_bytes = rc.weights_b;
          st.est_kv_state_bytes = rc.kv_state_b;
          st.est_scratch_bytes = rc.scratch_b;
          st.est_total_vram_bytes = rc.total_vram_b;
          st.est_ms_per_mb512 = rc.est_ms;
          cand_dec_sum += rc.est_dec_ms;
        }
        best_res = M5PpPlanResult{};
        best_res.feasible = true;
        best_res.used_relaxed_margin = (mt > 0);
        best_res.effective_margin_bytes = margin;
        best_res.bottleneck_ms = cand_bn;
        best_res.decode_sum_ms = cand_dec_sum;
        best_res.stages = std::move(cand_stages);
        best_found = true;
        best_max = cand_bn;
        best_sum = cand_sm;
      }
    }
  }
  if (best_found) return best_res;

  // Fallback proportional-to-free-VRAM cut so single-node S3 offload can still run if caller permits it.
  uint64_t total_free = 0ULL;
  for (const auto& st : stages) {
    total_free += st.min_gpu_free_bytes * static_cast<uint64_t>(std::max<size_t>(1, st.gpu_ids.size()));
  }
  uint64_t acc_free = 0ULL;
  int prev = 0;
  double max_ms = 0.0;
  for (int s = 0; s < S; ++s) {
    acc_free += stages[static_cast<size_t>(s)].min_gpu_free_bytes *
                static_cast<uint64_t>(std::max<size_t>(1, stages[static_cast<size_t>(s)].gpu_ids.size()));
    int cur_end = (s == S - 1) ? L : std::clamp(
        total_free > 0ULL ? static_cast<int>(std::llround(static_cast<double>(L) * static_cast<double>(acc_free) /
                                                          static_cast<double>(total_free)))
                          : ((s + 1) * L) / S,
        prev + 1, L - (S - 1 - s));
    const RangeCost rc = eval_stage_range(s, prev, cur_end);
    auto& st = stages[static_cast<size_t>(s)];
    st.layer_beg = prev;
    st.layer_end = cur_end;
    st.est_weights_bytes = rc.weights_b;
    st.est_kv_state_bytes = rc.kv_state_b;
    st.est_scratch_bytes = rc.scratch_b;
    st.est_total_vram_bytes = rc.total_vram_b;
    st.est_ms_per_mb512 = rc.est_ms;
    max_ms = std::max(max_ms, rc.est_ms);
    prev = cur_end;
  }
  res.feasible = false;
  res.bottleneck_ms = max_ms;
  res.stages = std::move(stages);
  res.error = "model weights + KV + scratch exceed 100% All-VRAM across planned PP stages";
  return res;
}

}  // namespace vx::mistral5
