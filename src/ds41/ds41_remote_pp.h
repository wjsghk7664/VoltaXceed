#pragma once
// 2-Node 40GbE RoCEv2 Pipeline Parallel (`--pp-peer <host:port>` <-> `vx ds41-pp-worker`) for DeepSeek-V4.1.
// Built directly on `QsfpLink` (MsgType 40..56), leaving `--aux-peer` / `RemoteAux` (MsgType 1..33) 100% intact.
//   - Master (`epyc-server` 6x V100-16G): runs L0..l_split-1 (default L0..23: Hybrid PIX TP+EP-2 L0..7 + NVLink TP+EP-4 L8..23,
//     or pure PP-6 with VXDS_FORCE_PP=1) at 100.0% All-VRAM VTQ-T2 + HotT3 overlay.
//   - Worker (`epyc2` 2x V100-16G + 1x V100-32G): runs L[l_split..39] + lm_head + DSpark as PP-3
//     (GPU 0 PHB L24..27, GPU 1 L28..31, GPU 2 32G L32..39 + lm_head + DSpark) with 1-hop zero-disk RDMA tensor streaming
//     or optional local `--model <dir>`.
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "ds41/ds41_config.h"
#include "ds41/ds41_qsfp.h"
#include "ds41/vxds_format.h"

namespace vx::ds41 {

struct SpecTree;
struct SamplingParams;
struct Csa2Handoff;
struct DecoderStepProfile;
struct PipelineConfig;
struct ExpertCacheStats;

inline constexpr uint32_t kPpProtocolVer = 1u;
inline constexpr uint16_t kPpDefaultPort = 29420;
inline constexpr int kMaxRemotePpGpus = 16;

// PpCapsReqMsg::flags
inline constexpr uint32_t kPpCapsFlagWantDspark     = 1u << 0;
inline constexpr uint32_t kPpCapsFlagWantOverlay    = 1u << 1;
inline constexpr uint32_t kPpCapsFlagStrictLossless = 1u << 2;
inline constexpr uint32_t kPpCapsFlagExactHead      = 1u << 3;
inline constexpr uint32_t kPpCapsFlagCedMin         = 1u << 4;
inline constexpr uint32_t kPpCapsFlagW2Q8           = 1u << 5;

// PpCapsRespMsg::cap_flags
inline constexpr uint32_t kPpWorkerCapLocalModel    = 1u << 0;  // Worker opened --model <dir> locally
inline constexpr uint32_t kPpWorkerCapLocalDspark   = 1u << 1;  // Worker has local DSpark sidecar
inline constexpr uint32_t kPpWorkerCapLocalOverlay  = 1u << 2;  // Worker has local overlay
inline constexpr uint32_t kPpWorkerCapBitpackedCand = 1u << 3;  // Worker accepts bit-packed cand_mask
inline constexpr uint32_t kPpWorkerCapCedSkip       = 1u << 4;  // Worker supports CED-min L20 KV-only skip
inline constexpr uint32_t kPpWorkerCapStreamTensors = 1u << 5;  // Worker accepts 1-hop PpLoadTensor streaming
inline constexpr uint32_t kPpWorkerCapMicrobatch    = 1u << 6;  // Worker supports PpPrefillMbReq micro-batches

// PpLoadBeginMsg::flags
inline constexpr uint32_t kPpLoadFlagHasDspark      = 1u << 0;
inline constexpr uint32_t kPpLoadFlagUseLocalModel  = 1u << 1;
inline constexpr uint32_t kPpLoadFlagStrictLossless = 1u << 2;
inline constexpr uint32_t kPpLoadFlagExactHead      = 1u << 3;
inline constexpr uint32_t kPpLoadFlagCedMin         = 1u << 4;
inline constexpr uint32_t kPpLoadFlagW2Q8           = 1u << 5;
inline constexpr uint32_t kPpLoadFlagOverlayFitVram = 1u << 6;
inline constexpr uint32_t kPpLoadFlagTailSkipRenorm = 1u << 7;
inline constexpr uint32_t kPpLoadFlagEnableProfile  = 1u << 8;  // Wave 6A: Forward VXDS_PROFILE=1 to remote PP worker

// PpLoadAckMsg::flags
inline constexpr uint32_t kPpAckFlagHasDspark  = 1u << 0;
inline constexpr uint32_t kPpAckFlagExactHead  = 1u << 1;
inline constexpr uint32_t kPpAckFlagAllVram    = 1u << 2;
inline constexpr uint32_t kPpAckFlagNeedStream = 1u << 3;

// PpForwardReqMsg::flags (shared by PpForwardReq & PpPrefillMbReq)
inline constexpr uint32_t kPpFwdFlagIsPrefill        = 1u << 0;
inline constexpr uint32_t kPpFwdFlagRunDspark        = 1u << 1;
inline constexpr uint32_t kPpFwdFlagReturnLastLogits = 1u << 2;
inline constexpr uint32_t kPpFwdFlagReturnEvalLogits = 1u << 3;  // Return [n_eval, V] logits & defer commit until PpCommitReq
inline constexpr uint32_t kPpFwdFlagHasTree          = 1u << 4;
inline constexpr uint32_t kPpFwdFlagHasImageMask     = 1u << 5;
inline constexpr uint32_t kPpFwdFlagCandBitpacked    = 1u << 6;
inline constexpr uint32_t kPpFwdFlagCedSkippedTail   = 1u << 7;
inline constexpr uint32_t kPpFwdFlagHasInputIds      = 1u << 8;
inline constexpr uint32_t kPpFwdFlagPipelinedNoReply = 1u << 9;  // Unidirectional pipelined prefill MB (no reply until final MB)

// PpForwardRespMsg::flags
inline constexpr uint32_t kPpRespFlagHasNextTree = 1u << 0;
inline constexpr uint32_t kPpRespFlagHasErrorMsg = 1u << 1;

// PpCommitReqMsg::flags
inline constexpr uint32_t kPpCommitFlagIsTree    = 1u << 0;
inline constexpr uint32_t kPpCommitFlagRunDspark = 1u << 1;
inline constexpr uint32_t kPpCommitFlagIsPrefill = 1u << 2;

// PpCommitRespMsg / PpDraftInitRespMsg::flags
inline constexpr uint32_t kPpDraftFlagHasNextTree = 1u << 0;
inline constexpr uint32_t kPpDraftFlagKvMutated   = 1u << 1;
inline constexpr uint32_t kPpDraftFlagHasErrorMsg = 1u << 2;

struct alignas(8) SpecTreeWire {
  int32_t M = 0;
  int32_t is_tree = 0;
  int32_t tok[Config::kMaxSpecWindow] = {};
  int8_t parent[Config::kMaxSpecWindow] = {};
  int8_t depth[Config::kMaxSpecWindow] = {};
};
static_assert(sizeof(SpecTreeWire) == 104, "SpecTreeWire must be 104 bytes");

struct alignas(8) PpCapsReqMsg {
  uint32_t protocol_ver = kPpProtocolVer;
  uint32_t flags = 0u;
  int32_t max_ctx = 32768;
  int32_t max_chunk = 512;
  uint32_t expert_dtype = 0u;
  int32_t explicit_split_layer = 0;  // 0 = auto
  uint32_t reserved0 = 0u;
  uint32_t reserved1 = 0u;
};
static_assert(sizeof(PpCapsReqMsg) == 32, "PpCapsReqMsg must be 32 bytes");

struct alignas(8) PpCapsRespMsg {
  int32_t status = 0;
  int32_t n_gpus = 0;
  uint32_t cap_flags = 0u;
  uint32_t reserved0 = 0u;
  int32_t gpu_ids[kMaxRemotePpGpus] = {};
  int32_t sm_arch[kMaxRemotePpGpus] = {};
  uint64_t free_bytes[kMaxRemotePpGpus] = {};
  uint64_t total_bytes[kMaxRemotePpGpus] = {};
};
static_assert(sizeof(PpCapsRespMsg) == 400, "PpCapsRespMsg must be 400 bytes");

struct alignas(8) PpLoadBeginMsg {
  int32_t l_begin = 24;
  int32_t l_end = Config::kNumLayers;
  int32_t max_ctx = 32768;
  int32_t max_chunk = 512;
  uint32_t flags = 0u;
  uint32_t source_format = 0u;
  uint32_t expert_dtype = 0u;
  int32_t pf_far_topk = 0;
  int32_t pf_far_near = 4096;
  int32_t tail_skip = 0;
  float route_tau = 0.0f;
  uint32_t n_core_tensors = 0u;
  uint32_t n_overlay_tensors = 0u;
  uint32_t pop_entries = 0u;
  uint32_t reserved0 = 0u;
  uint32_t reserved1 = 0u;
};
static_assert(sizeof(PpLoadBeginMsg) == 64, "PpLoadBeginMsg must be 64 bytes");

struct alignas(8) PpLoadTensorHdr {
  char name[128] = {};
  uint32_t dtype = 0u;
  uint32_t ndim = 0u;
  int64_t shape[4] = {1, 1, 1, 1};
  uint64_t nbytes = 0ULL;
  uint32_t target_shard = 0u;  // 0 = core/dspark shard_, 1 = overlay_shard_
  uint32_t flags = 0u;
};
static_assert(sizeof(PpLoadTensorHdr) == 184, "PpLoadTensorHdr must be 184 bytes");

struct alignas(8) PpLoadAckMsg {
  int32_t status = 0;
  int32_t l_begin = 0;
  int32_t l_end = 0;
  int32_t vram_slots = 0;
  int32_t total_experts = 0;
  int32_t n_stages = 0;
  uint32_t flags = 0u;
  uint32_t detail_bytes = 0u;
  double init_sec = 0.0;
  uint64_t reserved0 = 0ULL;
  uint64_t reserved1 = 0ULL;
  uint64_t reserved2 = 0ULL;
};
static_assert(sizeof(PpLoadAckMsg) == 64, "PpLoadAckMsg must be 64 bytes");

struct alignas(8) PpForwardReqMsg {
  int32_t start_pos = 0;
  int32_t seqlen = 0;
  int32_t prompt_total_end_pos = -1;
  uint32_t flags = 0u;
  float temperature = 0.0f;
  float top_p = 1.0f;
  float relax_r = 0.0f;
  int32_t dspark_block = 0;
  uint64_t rng_seed = 0ULL;
  int32_t comp_len = 0;
  int32_t topk_k = 0;
  int32_t cand_rows = 0;
  int32_t out_start_pos = 0;
  int32_t out_seqlen = 0;
  uint32_t x_bytes = 0u;
  uint32_t pre_bytes = 0u;
  uint32_t comp_kv_bytes = 0u;
  uint32_t idx_k_bytes = 0u;
  uint32_t cand_mask_bytes = 0u;
  uint32_t topk_idxs_bytes = 0u;
  uint32_t input_ids_bytes = 0u;
  uint32_t image_mask_bytes = 0u;
  uint32_t reserved0 = 0u;
  SpecTreeWire in_tree{};
};
static_assert(sizeof(PpForwardReqMsg) == 200, "PpForwardReqMsg must be 200 bytes");

struct alignas(8) PpForwardRespMsg {
  int32_t status = 0;
  int32_t n_accepted = 0;
  int32_t n_eval_logits_rows = 0;
  uint32_t flags = 0u;
  int32_t accepted_ids[Config::kMaxSpecWindow] = {};
  int8_t accepted_nodes[Config::kMaxSpecWindow] = {};
  float draft_conf[Config::kMaxSpecWindow] = {};
  SpecTreeWire next_tree{};
  float layers_ms = 0.0f;
  float head_ms = 0.0f;
  float dspark_ms = 0.0f;
  float total_ms = 0.0f;
  uint64_t worker_lookups = 0ULL;
  uint64_t worker_vram_hits = 0ULL;
  uint64_t worker_ram_h2d_misses = 0ULL;
  uint64_t worker_ram_cpu_misses = 0ULL;
  uint32_t worker_graph_hits = 0u;
  uint32_t worker_graph_misses = 0u;
  uint64_t err_bytes = 0ULL;
};
static_assert(sizeof(PpForwardRespMsg) == 328, "PpForwardRespMsg must be 328 bytes");

struct alignas(8) PpCommitReqMsg {
  int32_t start_pos = 0;
  int32_t seqlen = 0;
  int32_t n_accepted = 0;
  int32_t dspark_block = 0;
  uint32_t flags = 0u;
  float temperature = 0.0f;
  float top_p = 1.0f;
  float relax_r = 0.0f;
  uint64_t rng_seed = 0ULL;
  int32_t accepted_ids[Config::kMaxSpecWindow] = {};
  int8_t accepted_nodes[Config::kMaxSpecWindow] = {};
  SpecTreeWire in_tree{};
  uint64_t reserved0 = 0ULL;
};
static_assert(sizeof(PpCommitReqMsg) == 232, "PpCommitReqMsg must be 232 bytes");

struct alignas(8) PpCommitRespMsg {
  int32_t status = 0;
  int32_t reserved0 = 0;
  uint32_t flags = 0u;
  uint32_t err_bytes = 0u;
  float draft_conf[Config::kMaxSpecWindow] = {};
  SpecTreeWire next_tree{};
  float dspark_ms = 0.0f;
  float reserved1 = 0.0f;
  uint64_t reserved2 = 0ULL;
  uint64_t reserved3 = 0ULL;
};
static_assert(sizeof(PpCommitRespMsg) == 208, "PpCommitRespMsg must be 208 bytes");

struct alignas(8) PpDraftInitReqMsg {
  int32_t first_token_id = 0;
  int32_t last_prompt_pos = 0;
  int32_t dspark_block = 0;
  int32_t reserved0 = 0;
  float temperature = 0.0f;
  float top_p = 1.0f;
  float relax_r = 0.0f;
  float reserved1 = 0.0f;
  uint64_t rng_seed = 0ULL;
};
static_assert(sizeof(PpDraftInitReqMsg) == 40, "PpDraftInitReqMsg must be 40 bytes");

struct alignas(8) PpDraftInitRespMsg {
  int32_t status = 0;
  int32_t reserved0 = 0;
  uint32_t flags = 0u;
  uint32_t err_bytes = 0u;
  float draft_conf[Config::kMaxSpecWindow] = {};
  SpecTreeWire next_tree{};
  float dspark_ms = 0.0f;
  float reserved1 = 0.0f;
  uint64_t reserved2 = 0ULL;
  uint64_t reserved3 = 0ULL;
};
static_assert(sizeof(PpDraftInitRespMsg) == 208, "PpDraftInitRespMsg must be 208 bytes");

struct alignas(8) PpResetKvAckMsg {
  int32_t status = 0;
  uint32_t flags = 0u;
  uint64_t reserved0 = 0ULL;
};
static_assert(sizeof(PpResetKvAckMsg) == 16, "PpResetKvAckMsg must be 16 bytes");

// Parse "HOST[:PORT]" or "[IPv6]:PORT" for `--pp-peer` / `VXDS_PP_PEER` (default port 29420).
inline bool parse_pp_peer_spec(const std::string& spec, std::string* out_host,
                               uint16_t* out_port, uint16_t default_port = kPpDefaultPort) {
  if (!out_host || !out_port) return false;
  size_t b = 0;
  while (b < spec.size() && (spec[b] == ' ' || spec[b] == '\t' || spec[b] == '\r' || spec[b] == '\n')) ++b;
  size_t e = spec.size();
  while (e > b && (spec[e - 1] == ' ' || spec[e - 1] == '\t' || spec[e - 1] == '\r' || spec[e - 1] == '\n')) --e;
  if (b >= e) return false;
  const std::string s = spec.substr(b, e - b);
  std::string host;
  uint16_t port = default_port;
  if (s.front() == '[') {
    const size_t rb = s.find(']');
    if (rb == std::string::npos || rb <= 1) return false;
    host = s.substr(1, rb - 1);
    if (rb + 1 < s.size()) {
      if (s[rb + 1] != ':') return false;
      const std::string ps = s.substr(rb + 2);
      if (ps.empty()) return false;
      int pv = 0;
      for (char ch : ps) {
        if (ch < '0' || ch > '9') return false;
        pv = pv * 10 + (ch - '0');
        if (pv > 65535) return false;
      }
      if (pv <= 0) return false;
      port = static_cast<uint16_t>(pv);
    }
  } else {
    const size_t colon = s.rfind(':');
    if (colon != std::string::npos && s.find(':') == colon) {
      host = s.substr(0, colon);
      const std::string ps = s.substr(colon + 1);
      if (host.empty() || ps.empty()) return false;
      int pv = 0;
      for (char ch : ps) {
        if (ch < '0' || ch > '9') return false;
        pv = pv * 10 + (ch - '0');
        if (pv > 65535) return false;
      }
      if (pv <= 0) return false;
      port = static_cast<uint16_t>(pv);
    } else {
      host = s;
    }
  }
  if (host.empty()) return false;
  *out_host = host;
  *out_port = port;
  return true;
}

// Pure-host sequential disk-read order key for 1-hop PP tensor streaming:
// Sorting by `(target_shard, fd, file_offset)` guarantees monotonic forward OS readahead on cold SATA/NVMe disks
// (`500 MB/s..3+ GB/s` instead of random 4K seeks!).
struct Ds41PpStreamOrderKey {
  uint32_t target_shard = 0u;
  int fd = -1;
  uint64_t file_offset = 0ULL;
};

inline constexpr bool ds41_pp_stream_order_less(const Ds41PpStreamOrderKey& a,
                                                const Ds41PpStreamOrderKey& b) {
  if (a.target_shard != b.target_shard) return a.target_shard < b.target_shard;
  if (a.fd != b.fd) return a.fd < b.fd;
  return a.file_offset < b.file_offset;
}

// Pure-host automatic 2-node split layer planner:
// Computes VRAM-weighted layer boundary between local master and remote worker (accounting for lm_head + DSpark
// on worker and optional Vision tower on master). Prefers a `Config::is_index_source(l)` boundary (0 B `topk_idxs`
// handoff). Live 9x V100 telemetry (epyc-server 6x16G=96G + epyc2 16+16+32=64G, VTQ-T2: 384 * 7.97 MiB = 3,060 MiB
// experts + ~160 MiB dense = 3,220 MiB/layer; GPU 2 32G at 7L+DSpark+FP16 head used only 24,582/31,430 MiB with
// 6,848 MiB free) proves L24 fits BOTH nodes at 100.0% All-VRAM (Master L0..23: 8L TP2 + 16L NVLink4; Worker L24..39:
// 4+4+8 = 14.5 / 14.5 / 28.2 GiB, S3-FIFO=OFF everywhere, 0 B topk_idxs handoff)! Only bumps `best_l -> best_l + 1`
// if the remote worker truly overflows AND the local master still fits cleanly without spilling into S3-FIFO.
inline int ds41_choose_pp_split_layer(uint64_t local_total_vram_bytes,
                                      uint64_t remote_total_vram_bytes,
                                      bool has_dspark,
                                      bool has_vision,
                                      int explicit_split_opt = 0,
                                      DType expert_dtype = DType::VTQ_T2,
                                      bool exact_head = true) {
  if (explicit_split_opt > 0) {
    return std::clamp(explicit_split_opt, 1, Config::kNumLayers - 1);
  }
  constexpr uint64_t kGiB = 1ULL << 30;
  const uint64_t local_fixed = has_vision ? (2560ULL << 20) : 0ULL;
  uint64_t dspark_b = 0ULL;
  uint64_t est_layer_b = 3220ULL << 20;  // VTQ-T2: 384 * 7.969 MiB = 3,060 MiB experts + ~160 MiB dense
  switch (expert_dtype) {
    case DType::VTQ_T2:
      dspark_b = 3600ULL << 20;
      est_layer_b = 3220ULL << 20;  // 3.145 GiB/layer (verified live on 9x V100)
      break;
    case DType::VTQ_T3:
    case DType::NVFP3_BLK32:
      dspark_b = 6100ULL << 20;
      est_layer_b = 5274ULL << 20;  // 5.15 GiB
      break;
    default:
      dspark_b = 7000ULL << 20;
      est_layer_b = 6502ULL << 20;  // 6.35 GiB
      break;
  }
  const uint64_t head_b = exact_head ? (1280ULL << 20) : (640ULL << 20);
  const uint64_t remote_fixed = head_b + (has_dspark ? dspark_b : 0ULL);
  const double loc_eff = static_cast<double>(
      (local_total_vram_bytes > local_fixed + kGiB) ? (local_total_vram_bytes - local_fixed) : kGiB);
  const double rem_eff = static_cast<double>(
      (remote_total_vram_bytes > remote_fixed + kGiB) ? (remote_total_vram_bytes - remote_fixed) : kGiB);
  const double raw = static_cast<double>(Config::kNumLayers) * loc_eff / std::max(1.0, loc_eff + rem_eff);

  // Snap to a CSA2 index-source layer (0 B topk_idxs handoff); for decoder range [20..36], prefer L24 on ties
  // because L20 KV slot 3 completes cleanly on Master before L24 begins.
  static constexpr int kIndexCandidates[] = {4, 8, 12, 16, 20, 24, 28, 32, 36};
  int best_l = 24;
  double best_dist = 1e9;
  for (int cand : kIndexCandidates) {
    if (!Config::is_index_source(cand)) continue;
    const double d = std::fabs(raw - static_cast<double>(cand));
    if (d + 1e-6 < best_dist || (std::fabs(d - best_dist) <= 1e-6 && cand == 24)) {
      best_dist = d;
      best_l = cand;
    }
  }
  // Only bump `best_l -> best_l + 1` if DSpark genuinely overflows remote total VRAM at `best_l`,
  // fits cleanly at `best_l + 1`, AND does not push local master over its own All-VRAM budget!
  if (has_dspark && best_l < Config::kNumLayers - 1 && est_layer_b > 0ULL) {
    const uint64_t rem_runtime = 1800ULL << 20;   // ~600 MiB/GPU runtime + KV reserve across 3 worker GPUs
    const uint64_t loc_runtime = 3600ULL << 20;   // ~600 MiB/GPU runtime + KV reserve across master GPUs
    const uint64_t need_rem_best =
        static_cast<uint64_t>(Config::kNumLayers - best_l) * est_layer_b + remote_fixed + rem_runtime;
    const uint64_t need_rem_next =
        static_cast<uint64_t>(Config::kNumLayers - (best_l + 1)) * est_layer_b + remote_fixed + rem_runtime;
    const uint64_t need_loc_next =
        static_cast<uint64_t>(best_l + 1) * est_layer_b + local_fixed + loc_runtime;
    if (need_rem_best > remote_total_vram_bytes && need_rem_next <= remote_total_vram_bytes &&
        need_loc_next <= local_total_vram_bytes) {
      best_l += 1;
    }
  }
  return std::clamp(best_l, 1, Config::kNumLayers - 1);
}

// Pure-host 1-hop tensor filter deciding which canonical `VxdsShard` tensors must be streamed to the PP worker
// owning `[l_split, Config::kNumLayers)` + `norm` + `head` + optional `DSpark` (`mtp.*` + `embed.*`).
inline bool ds41_pp_worker_needs_tensor(const std::string& name, int l_split, bool want_dspark) {
  if (name.empty()) return false;
  if (name.rfind("layers.", 0) == 0) {
    const size_t dot = name.find('.', 7);
    if (dot == std::string::npos || dot == 7) return false;
    int lid = 0;
    for (size_t i = 7; i < dot; ++i) {
      const char ch = name[i];
      if (ch < '0' || ch > '9') return false;
      lid = lid * 10 + (ch - '0');
      if (lid >= Config::kNumLayers) return false;
    }
    return lid >= l_split && lid < Config::kNumLayers;
  }
  if (name == "norm.weight" || name == "final_norm.weight" || name == "model.norm.weight" ||
      name == "output_norm.weight" ||
      name.rfind("head.", 0) == 0 || name.rfind("lm_head.", 0) == 0 || name.rfind("output.", 0) == 0) {
    return true;
  }
  if (want_dspark) {
    if (name.rfind("mtp.", 0) == 0) return true;
    if (name == "embed.weight" || name == "tok_embeddings.weight" || name == "token_embd.weight" ||
        name == "embed.scale" || name == "model.embed_tokens.weight") {
      return true;
    }
  }
  return false;
}

// Phase 3: Pure-host micro-batch prefill planner (`VXDS_PP_MB`, default 256, tunable 128..512).
// Computes exact causal micro-batch slices and predicts whether CED-min skips L20..39 compute on each slice.
struct Ds41PpMicrobatchPlan {
  int start_pos = 0;
  int len = 0;
  bool is_last = false;
  bool ced_skips_l20_plus = false;
};

inline std::vector<Ds41PpMicrobatchPlan> ds41_plan_pp_microbatches(int start_pos,
                                                                   int total_len,
                                                                   int mb_size,
                                                                   int prompt_total_end_pos,
                                                                   bool ced_min) {
  std::vector<Ds41PpMicrobatchPlan> out;
  if (total_len <= 0 || start_pos < 0) return out;
  const int eff_mb = std::max(1, mb_size);
  const int eff_end = (prompt_total_end_pos > 0)
                          ? std::max(prompt_total_end_pos, start_pos + total_len)
                          : (start_pos + total_len);
  const int l20_keep_begin = eff_end - Config::kSlidingWindow * 20;
  for (int off = 0; off < total_len; off += eff_mb) {
    const int len = std::min(eff_mb, total_len - off);
    const int sp = start_pos + off;
    const int ce = sp + len;
    Ds41PpMicrobatchPlan p{};
    p.start_pos = sp;
    p.len = len;
    p.is_last = (off + len >= total_len);
    p.ced_skips_l20_plus = ced_min && (prompt_total_end_pos > 0) && (ce <= l20_keep_begin);
    out.push_back(p);
  }
  return out;
}

// Phase 3: Bounded depth-K thread-safe SPSC queue with clean close() & abort() wakeups (zero busy-spin).
template <typename T>
class Ds41SpscQueue {
 public:
  explicit Ds41SpscQueue(size_t capacity = 2) : cap_(std::max<size_t>(1, capacity)) {}

  bool push(T&& item) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_not_full_.wait(lk, [&]() { return aborted_ || closed_ || q_.size() < cap_; });
    if (aborted_ || closed_) return false;
    q_.push_back(std::move(item));
    lk.unlock();
    cv_not_empty_.notify_one();
    return true;
  }

  bool pop(T* out) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_not_empty_.wait(lk, [&]() { return aborted_ || !q_.empty() || closed_; });
    if (aborted_) return false;
    if (q_.empty()) return false;
    *out = std::move(q_.front());
    q_.pop_front();
    lk.unlock();
    cv_not_full_.notify_one();
    return true;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      closed_ = true;
    }
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
  }

  void abort() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      aborted_ = true;
      closed_ = true;
      q_.clear();
    }
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
  }

  bool is_aborted() const {
    std::lock_guard<std::mutex> lk(mu_);
    return aborted_;
  }

 private:
  size_t cap_ = 2;
  mutable std::mutex mu_;
  std::condition_variable cv_not_empty_;
  std::condition_variable cv_not_full_;
  std::deque<T> q_;
  bool closed_ = false;
  bool aborted_ = false;
};

struct RemotePpCaps {
  int n_gpus = 0;
  uint32_t cap_flags = 0u;
  int gpu_ids[kMaxRemotePpGpus] = {};
  int sm_arch[kMaxRemotePpGpus] = {};
  uint64_t free_bytes[kMaxRemotePpGpus] = {};
  uint64_t total_bytes[kMaxRemotePpGpus] = {};
  uint64_t sum_free_bytes() const {
    uint64_t s = 0ULL;
    for (int i = 0; i < n_gpus && i < kMaxRemotePpGpus; ++i) s += free_bytes[i];
    return s;
  }
  uint64_t sum_total_bytes() const {
    uint64_t s = 0ULL;
    for (int i = 0; i < n_gpus && i < kMaxRemotePpGpus; ++i) s += total_bytes[i];
    return s;
  }
};

struct RemotePpLoadInfo {
  int l_begin = 24;
  int l_end = Config::kNumLayers;
  int vram_slots = 0;
  int total_experts = 0;
  int n_stages = 0;
  bool has_dspark = false;
  bool actual_exact_head = false;
  bool all_vram = false;
  bool used_local_model = false;
  double stream_sec = 0.0;
  double worker_init_sec = 0.0;
  uint64_t streamed_bytes = 0ULL;
  uint32_t streamed_tensors = 0u;
  std::string worker_topology;
};

struct RemotePpStats {
  uint64_t lookups = 0ULL;
  uint64_t vram_hits = 0ULL;
  uint64_t ram_h2d_misses = 0ULL;
  uint64_t ram_cpu_misses = 0ULL;
  uint64_t forward_calls = 0ULL;
  uint64_t tx_bytes = 0ULL;
  uint64_t rx_bytes = 0ULL;
  double total_rtt_ms = 0.0;
  std::string transport_name = "TCP";
};

struct RemotePpWorkerConfig {
  std::string bind_ip = "0.0.0.0";
  uint16_t port = kPpDefaultPort;
  std::vector<int> gpu_ids;
  std::filesystem::path model_path;  // Optional local model dir/file (skips 1-hop RDMA streaming when present)
  bool once = false;
};

class RemotePpClient {
 public:
  RemotePpClient();
  ~RemotePpClient();
  RemotePpClient(const RemotePpClient&) = delete;
  RemotePpClient& operator=(const RemotePpClient&) = delete;

  bool connect_and_probe(const std::string& host, uint16_t port,
                         const PpCapsReqMsg& req, std::string* err = nullptr);

  bool load_remote_stage(const PipelineConfig& master_cfg, int l_split,
                         const VxdsShard& core_shard,
                         const VxdsShard* overlay_shard,
                         const VxdsShard* dspark_shard,
                         const std::vector<uint32_t>* pop_order,
                         bool overlay_fit_vram,
                         std::string* err = nullptr);

  // Run one remote decoder forward step (decode or prefill micro-batch).
  // When `return_eval_logits == true`, worker skips local commit/dspark and returns `[n_eval, V]` logits in
  // `*out_eval_logits`; caller must follow up with `commit_and_draft()`.
  bool forward_step(const uint16_t* x_fp16, size_t x_elems,
                    const float* pre_mix, size_t pre_elems,
                    const int32_t* input_ids, int seqlen, int start_pos,
                    const uint8_t* image_mask, bool is_prefill, bool run_dspark,
                    bool return_last_logits, bool return_eval_logits,
                    const SamplingParams& samp,
                    const Csa2Handoff* csa2,
                    const SpecTree* in_tree,
                    int prompt_total_end_pos,
                    int32_t* out_n_accepted,
                    int32_t out_accepted[Config::kMaxSpecWindow],
                    int8_t out_accepted_nodes[Config::kMaxSpecWindow],
                    SpecTree* out_next_tree,
                    float out_draft_conf[Config::kMaxSpecWindow],
                    std::vector<float>* out_last_logits,
                    std::vector<float>* out_eval_logits,
                    DecoderStepProfile* out_prof = nullptr,
                    std::string* err = nullptr);

  bool commit_and_draft(int start_pos, int seqlen, bool is_prefill, bool run_dspark,
                        const SpecTree* in_tree,
                        int n_accepted,
                        const int32_t accepted_ids[Config::kMaxSpecWindow],
                        const int8_t accepted_nodes[Config::kMaxSpecWindow],
                        const SamplingParams& samp,
                        SpecTree* out_next_tree,
                        float out_draft_conf[Config::kMaxSpecWindow],
                        float* out_dspark_ms = nullptr,
                        std::string* err = nullptr);

  bool draft_initial_tree(int32_t first_token_id, int last_prompt_pos,
                          const SamplingParams& samp,
                          SpecTree* out_tree,
                          float out_draft_conf[Config::kMaxSpecWindow],
                          bool* out_kv_mutated = nullptr,
                          std::string* err = nullptr);

  bool reset_kv(std::string* err = nullptr);
  void shutdown();

  // Phase 3: Unidirectional pipelined micro-batch prefill over single-owner QsfpLink (zero concurrent send+recv!):
  // Caller sends micro-batches 0..N-2 with `expect_reply=false` (sets `kPpFwdFlagPipelinedNoReply`),
  // sends micro-batch N-1 with `expect_reply=true`, then calls `recv_prefill_mb_final()` ONCE!
  bool is_pipelined_capable() const;
  bool send_prefill_mb_pipelined(const uint16_t* x_fp16, size_t x_elems,
                                 const float* pre_mix, size_t pre_elems,
                                 int seqlen, int start_pos,
                                 bool run_dspark, bool return_last_logits,
                                 bool expect_reply,
                                 const SamplingParams& samp,
                                 const Csa2Handoff* csa2,
                                 int prompt_total_end_pos,
                                 std::string* err = nullptr);
  bool recv_prefill_mb_final(int32_t* out_n_accepted,
                             int32_t out_accepted[Config::kMaxSpecWindow],
                             int8_t out_accepted_nodes[Config::kMaxSpecWindow],
                             SpecTree* out_next_tree,
                             float out_draft_conf[Config::kMaxSpecWindow],
                             std::vector<float>* out_last_logits,
                             DecoderStepProfile* out_prof = nullptr,
                             std::string* err = nullptr);

  bool is_connected() const;
  bool is_ready() const;
  const RemotePpCaps& caps() const;
  const RemotePpLoadInfo& load_info() const;
  RemotePpStats stats() const;
  std::string peer_label() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Persistent worker daemon (`vx ds41-pp-worker [--bind IP] [--port 29420] [--gpus 0,1,2] [--model DIR] [--once]`).
bool run_remote_pp_worker(const RemotePpWorkerConfig& cfg, std::string* err = nullptr);

}  // namespace vx::ds41
