#pragma once
// Wave 4: 2-Server 40GbE RemoteAux for Mistral 5 / NemoChonk (`epyc-server` <-> `epyc2`).
//
// Host-safe header (no CUDA runtime includes) so vxhost, vxcuda, vx CLI, and host-only
// unit tests compile cleanly under both Linux GCC/Clang/NVCC and Windows MSVC (/W4 /WX).
//
// Design:
// - Mistral 5 routed MoE inputs/outputs live in latent space (D_lat = 1536 on Flash-422B,
//   768 on Nano-95B): FP16 activation payload is only 3 KB/token (~24 KB for R=8 MTP verify).
// - Over 40GbE TCP_NODELAY + TCP_QUICKACK + SO_BUSY_POLL + scatter sendmsg, round-trip wire
//   transfer is ~15-25 us and is 100% hidden behind Shortcut-MoE Lookahead (local GDP/MQA +
//   AllReduce + Shared Expert + Local VRAM experts).
// - Supports full Per-Expert Ragged pad128 (ff_e per expert, skipping ff_e == 0) and
//   asymmetric multi-GPU remote workers (e.g., epyc2: 16 GiB + 16 GiB + 32 GiB = 64 GiB).
#include "mistral5/mistral5_ep_aux.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vx::gguf {
class ModelFiles;
}
namespace vx::model {
struct HParams;
}

namespace vx::mistral5 {

inline constexpr uint32_t kM5RaMagic = 0x4152354Du;  // "M5RA"
inline constexpr uint32_t kM5RaProtoVer = 2u;
inline constexpr uint16_t kM5RaDefaultPort = 19800u;
inline constexpr int kM5RaMaxGpus = 16;

enum class M5RaMsgType : uint32_t {
  Ping = 1,
  Pong = 2,
  Hello = 10,
  HelloAck = 11,
  Assign = 12,
  AssignAck = 13,
  ExecReq = 14,
  ExecResp = 15,
  Shutdown = 16,
  RdmaHandshake = 32,
  // Multi-Stage 2-Node Pipeline Parallel (`--pp-peer` <-> `vx m5-pp-worker`)
  PpHello = 60,
  PpHelloAck = 61,
  PpAssign = 62,
  PpAssignAck = 63,
  PpOpenSlot = 64,
  PpOpenSlotAck = 65,
  PpCloseSlot = 66,
  PpCloseSlotAck = 67,
  PpPrefillMb = 68,
  PpPrefillResp = 69,
  PpDecodeReq = 70,
  PpDecodeResp = 71,
  PpShutdown = 72,
  PpMtpDraftChain = 73,
  PpMtpDraftChainResp = 74,
  PpMtpDraftSampled = 75,
  PpMtpDraftSampledResp = 76,
  PpMtpDraftStep = 77,
  PpMtpDraftStepResp = 78,
  PpVerifyReq = 79,
  PpVerifyResp = 80,
  PpCommitReq = 81,
  PpCommitResp = 82,
  PpFetchLogitsReq = 83,
  PpFetchLogitsResp = 84,
  PpHeadPrefillWave = 85,
  PpHeadPrefillResp = 86,
  PpHeadDecodeReq = 87,
  PpHeadDecodeResp = 88,
  PpHeadVerifyReq = 89,
  PpHeadVerifyResp = 90,
};

// Capability bits exchanged in M5RaHelloReq::reserved0 / M5RaHelloAck::reserved0 (kM5RaProtoVer = 2u compatible).
enum M5RaCaps : uint32_t {
  kM5RaCapRdma = 1u << 0,      // Peer supports post-HelloAck RoCEv2 ibverbs RDMA upgrade (M5RaMsgType::RdmaHandshake)
  kM5RaCapWorkerUs = 1u << 1,  // Worker packs 24-bit execution microseconds into M5RaExecRespHdr::flags[31:8]
};

enum M5RaExecFlags : uint32_t {
  kM5RaFlagInputFp16 = 1u << 0,
  kM5RaFlagWantOutFp16 = 1u << 1,
  kM5RaFlagExactMode = 1u << 2,
  kM5RaFlagDetReduce = 1u << 3,
  kM5RaFlagUsePfF16 = 1u << 4,
  kM5RaFlagHasWorkerUs = 1u << 7,  // M5RaExecRespHdr::flags[31:8] carries 24-bit worker_us (0..16.77s)
};

inline constexpr uint32_t m5_ra_pack_worker_us(uint32_t us) {
  const uint32_t clamped = (us > 0x00FFFFFFu) ? 0x00FFFFFFu : us;
  return kM5RaFlagHasWorkerUs | (clamped << 8);
}

inline constexpr bool m5_ra_unpack_worker_us(uint32_t flags, uint32_t* out_us) {
  if ((flags & kM5RaFlagHasWorkerUs) == 0u) return false;
  if (out_us) *out_us = (flags >> 8) & 0x00FFFFFFu;
  return true;
}

inline constexpr uint32_t kM5RaRdmaHandshakeMagic = 0x52444D41u;  // "RDMA"

struct alignas(8) M5RaRdmaHandshakeMsg {
  uint32_t magic;      // kM5RaRdmaHandshakeMagic
  uint32_t status;     // 0 = ready, non-zero = decline / fallback to TCP
  uint32_t qpn;
  uint32_t psn;
  uint16_t lid;
  uint8_t mtu;         // enum ibv_mtu (1..5)
  uint8_t flags;       // bit 0: Ethernet/RoCE (use GRH), bit 1: RoCE v2
  uint32_t rkey_rx;
  uint64_t raddr_rx;
  uint64_t buf_bytes;  // RX ring size in bytes (must match peer)
  uint8_t gid[16];     // 16-byte RoCEv2/IB GID
};
static_assert(sizeof(M5RaRdmaHandshakeMsg) == 56, "M5RaRdmaHandshakeMsg must be 56 bytes");

struct alignas(8) M5RaFrameHdr {
  uint32_t magic;
  uint32_t type;
  uint64_t payload_bytes;
};
static_assert(sizeof(M5RaFrameHdr) == 16, "M5RaFrameHdr must be 16 bytes");

struct M5CheckpointFingerprint {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool valid() const { return lo != 0ULL || hi != 0ULL; }
  bool operator==(const M5CheckpointFingerprint& o) const { return lo == o.lo && hi == o.hi; }
  bool operator!=(const M5CheckpointFingerprint& o) const { return !(*this == o); }
};

struct alignas(8) M5RaHelloReq {
  uint32_t proto_ver;
  int32_t n_layer;
  int32_t n_moe;
  int32_t n_expert;
  int32_t d_lat;
  int32_t max_rows;
  float clamp_c;
  uint32_t reserved0;
  uint64_t checkpoint_fp_lo;
  uint64_t checkpoint_fp_hi;
};
static_assert(sizeof(M5RaHelloReq) == 48, "M5RaHelloReq must be 48 bytes");

struct alignas(8) M5RaHelloAck {
  int32_t status;  // 0 = ok, -1 = arch/proto mismatch, -2 = checkpoint fingerprint mismatch, -3 = clamp_c mismatch
  int32_t n_gpus;
  int32_t n_layer;
  int32_t n_expert;
  int32_t d_lat;
  uint32_t reserved0;
  uint64_t total_usable_bytes;
  int32_t sm_arch[kM5RaMaxGpus];
  uint64_t free_bytes[kM5RaMaxGpus];
  uint64_t usable_bytes[kM5RaMaxGpus];
  float clamp_c;
  uint32_t reserved1;
  uint64_t checkpoint_fp_lo;
  uint64_t checkpoint_fp_hi;
};
static_assert(sizeof(M5RaHelloAck) == 376, "M5RaHelloAck must be 376 bytes");

struct alignas(8) M5RaAssignHdr {
  uint32_t n_entries;
  uint32_t reserved0;
  uint64_t expected_bytes;
};
static_assert(sizeof(M5RaAssignHdr) == 16, "M5RaAssignHdr must be 16 bytes");

struct alignas(8) M5RaAssignEntry {
  int32_t layer;
  int32_t expert;
  int32_t exp_ff;
  int32_t vtype_up;
  int32_t vtype_dn;
  int32_t target_gpu;  // -1 = worker byte-balances proportionally across its GPUs; >= 0 = explicit worker GPU
};
static_assert(sizeof(M5RaAssignEntry) == 24, "M5RaAssignEntry must be 24 bytes");

struct alignas(8) M5RaAssignAck {
  int32_t status;
  int32_t n_gpus;
  uint32_t loaded_experts;
  uint32_t reserved0;
  uint64_t loaded_bytes;
  uint32_t per_gpu_experts[kM5RaMaxGpus];
  uint64_t per_gpu_bytes[kM5RaMaxGpus];
};
static_assert(sizeof(M5RaAssignAck) == 216, "M5RaAssignAck must be 216 bytes");

struct alignas(8) M5RaExecReqHdr {
  int32_t layer;
  int32_t R;
  int32_t n_groups;
  int32_t total_cells;
  int32_t d_lat;
  uint32_t flags;
  uint64_t seq;
};
static_assert(sizeof(M5RaExecReqHdr) == 32, "M5RaExecReqHdr must be 32 bytes");

struct alignas(8) M5RaExecGroupDesc {
  int32_t expert;
  int32_t cell_off;
  int32_t n_cells;
  int32_t reserved;
};
static_assert(sizeof(M5RaExecGroupDesc) == 16, "M5RaExecGroupDesc must be 16 bytes");

struct alignas(8) M5RaExecRespHdr {
  int32_t status;
  int32_t R;
  int32_t d_lat;
  uint32_t flags;  // bit 0 (kM5RaFlagWantOutFp16): 1 => payload is FP16, 0 => payload is FP32
  uint64_t seq;
};
static_assert(sizeof(M5RaExecRespHdr) == 24, "M5RaExecRespHdr must be 24 bytes");

// Aligns expert slab size to 256 bytes for coalesced Quadpair VRAM arenas.
inline constexpr uint64_t m5_ra_align256(uint64_t n) {
  return (n + 255ULL) & ~255ULL;
}

// Exact post-MTP VRAM budget for rank `r` (shared between selector and Step 5 S3 staging sizing).
inline uint64_t m5_post_mtp_budget(uint64_t raw_bud, uint64_t mtp_b, bool mtp_offloaded) {
  if (mtp_offloaded || mtp_b == 0ULL) return raw_bud;
  return (raw_bud > mtp_b) ? (raw_bud - mtp_b) : 0ULL;
}

// Exact S3 staging buffer reservation formula shared between candidate shard selection and loader.
inline uint64_t m5_compute_s3_stage_bytes(uint64_t post_mtp_bud, uint64_t max_up_b, uint64_t max_dn_b,
                                          int* out_per_buf = nullptr) {
  const uint64_t s_u = std::max<uint64_t>(max_up_b, 256ULL);
  const uint64_t s_d = std::max<uint64_t>(max_dn_b, 256ULL);
  int per_buf = 8;
  const uint64_t limit = std::max<uint64_t>(post_mtp_bud / 4ULL, 32ULL << 20);
  while (per_buf > 2 && static_cast<uint64_t>(4 * per_buf + 1) * (s_u + s_d) > limit) {
    per_buf /= 2;
  }
  if (out_per_buf) *out_per_buf = per_buf;
  return static_cast<uint64_t>(4 * per_buf + 1) * (s_u + s_d);
}

// Exact MTP VRAM residency rule shared between candidate shard selection and loader:
// keep MTP full-resident when it fits with >= 1 GiB remaining OR fits alongside 100% of the rank's trunk experts.
inline bool m5_mtp_fits_resident(uint64_t raw_bud, uint64_t mtp_b, uint64_t rank_trunk_b) {
  return (mtp_b == 0ULL) ||
         (raw_bud >= mtp_b && (raw_bud >= mtp_b + (1ULL << 30) || raw_bud >= mtp_b + rank_trunk_b));
}

// Parse "HOST:PORT" or "HOST" (default port = default_port).
bool parse_m5_remote_aux_spec(const std::string& spec, std::string* out_host, uint16_t* out_port,
                              uint16_t default_port = kM5RaDefaultPort);

// Resolve effective RemoteAux peer spec from CLI (--remote-aux / --aux-peer) and VX_M5_REMOTE_AUX,
// treating "none" / "off" / "0" as disabled (returns empty string).
std::string resolve_m5_remote_aux_spec(const std::string& cli_remote_aux,
                                       const std::string& cli_aux_peer,
                                       const std::optional<std::string>& env_val);

// Deterministic 128-bit weight-content fingerprint across all shards and tensors (independent of shard layout).
// By default uses fast parallel structural + 8-window sampled per-tensor digest (< 1 s even over sshfs);
// set VX_M5_FP_FULL=1 (or pass full_content_override = 1) for parallel full-byte content hashing.
M5CheckpointFingerprint compute_m5_checkpoint_fingerprint(const gguf::ModelFiles& mf,
                                                          const model::HParams& hp,
                                                          int full_content_override = -1);
std::string format_m5_checkpoint_fingerprint(M5CheckpointFingerprint fp);

// Overflow-proof FP32->FP16 finiteness & range guard: true iff every element satisfies
// std::isfinite(v) && std::fabs(v) <= 32768.0f.
bool m5_ra_fp32_safe_for_fp16(const float* src, size_t n);
void m5_ra_f32_to_f16(const float* src, uint16_t* dst, size_t n);
void m5_ra_f16_to_f32(const uint16_t* src, float* dst, size_t n);
void m5_ra_vec_add_f32(float* dst, const float* src, size_t n);
bool m5_ra_force_fp32_env();
int m5_ra_timeout_ms_env();
bool m5_ra_rdma_enabled_env();
bool m5_profile_enabled_env();

// ---- Pure Host Placement & Asymmetric Multi-GPU Worker Partition Planners ----

enum class M5ExpertTier : uint8_t {
  Dead = 0,
  LocalVram = 1,
  RemoteAux = 2,
  LocalRam = 3,
};

struct M5PlacementExpert {
  int32_t rank = 0;      // owning primary local rank [0..W)
  int32_t layer = 0;     // trunk layer index
  int32_t local_exp = 0; // local expert index in rank [0..E_l)
  int32_t global_exp = 0;
  int32_t exp_ff = 0;
  int32_t vtype_up = 0;
  int32_t vtype_dn = 0;
  uint64_t up_bytes = 0;
  uint64_t dn_bytes = 0;
  float prior_pop = 1.0f;

  uint64_t pair_bytes() const { return up_bytes + dn_bytes; }
  uint64_t aligned_pair_bytes() const { return m5_ra_align256(up_bytes) + m5_ra_align256(dn_bytes); }
};

struct M5WorkerPartitionResult {
  std::vector<int32_t> gpu_of_item;  // [items.size()]: assigned worker GPU idx, or -1 if dead/unfit
  std::vector<uint64_t> bytes_per_gpu;
  std::vector<uint32_t> count_per_gpu;
  uint64_t total_assigned_bytes = 0;
  uint32_t total_assigned_count = 0;
  uint32_t unfit_count = 0;
};

// Assigns ragged live experts across asymmetric worker GPUs proportionally to each GPU's free VRAM
// budget so BOTH total bytes and per-layer compute fan-out match GPU VRAM ratios (e.g. 16:16:32 = 25%:25%:50%).
M5WorkerPartitionResult plan_m5_worker_gpu_partition(const std::vector<M5PlacementExpert>& items,
                                                     const std::vector<uint64_t>& worker_gpu_budgets);

struct M5ThreeTierPlan {
  std::vector<M5ExpertTier> tier;       // [experts.size()]
  std::vector<int32_t> remote_gpu;      // [experts.size()]: assigned worker GPU if tier==RemoteAux, else -1
  bool all_vram_2server = false;        // true iff 0 experts spill to LocalRam!
  uint64_t local_vram_bytes = 0;
  uint64_t remote_vram_bytes = 0;
  uint64_t local_ram_bytes = 0;
  uint32_t local_vram_count = 0;
  uint32_t remote_vram_count = 0;
  uint32_t local_ram_count = 0;
  uint32_t dead_count = 0;
  bool returned_pass1 = false;  // true iff Pass 1 (optimistic All-VRAM, ignoring preserve_cannot_stage_static) returned
};

// Global popularity-per-byte 3-tier placement across ALL primary ranks + asymmetric RemoteAux GPUs + Local RAM:
// 1. Optimistic Pass: if Local VRAM (100% static, 0 staging, 0 dynamic carve-out) + RemoteAux fits 100% of
//    all live trunk experts, locks in 100% All-VRAM across the 2 servers with ZERO host RAM copies!
// 2. Overflow Pass: otherwise subtracts local S3 staging + optional dynamic cache reserve per rank, packs top
//    popularity-per-byte experts into Local VRAM, packs the NEXT highest popularity-per-byte experts into
//    RemoteAux up to each remote GPU's exact aligned budget, and leaves only overflow in LocalRam.
M5ThreeTierPlan plan_m5_3tier_experts(const std::vector<M5PlacementExpert>& experts,
                                      const std::vector<uint64_t>& local_rank_budgets_all_vram,
                                      const std::vector<uint64_t>& local_rank_budgets_with_offload,
                                      double local_dyn_cache_frac,
                                      const std::vector<uint64_t>& worker_gpu_budgets,
                                      const std::vector<uint8_t>* rank_cannot_stage = nullptr,
                                      bool ffd_cannot_stage = false,
                                      bool preserve_cannot_stage_static = true);

struct M5ThreeTierFeasibility {
  bool stage_feasible = true;      // every rank fits resident_mtp + static_local_vram + (needs_stage ? stage_b : 0) <= raw_bud
  bool loadable = true;            // local_ram_count == 0 || remote_vram_count > 0
  bool feasible = true;            // stage_feasible && loadable
  int overcommit_rank = -1;        // first rank violating stage_feasible (or -1)
  uint64_t overcommit_need = 0;    // total GPU bytes required on overcommit_rank
  uint64_t overcommit_budget = 0;  // raw_bud available on overcommit_rank
};

// Pure-host loader feasibility verifier shared by select_best_m5_3tier_shard_plan() and load_all_ranks_with_remote_aux().
M5ThreeTierFeasibility m5_check_3tier_plan_feasible(
    int W,
    const std::vector<M5PlacementExpert>& experts,
    const M5ThreeTierPlan& plan,
    const std::vector<uint64_t>& raw_rank_budgets,
    const std::vector<uint64_t>& rank_mtp_bytes,
    const std::vector<uint8_t>& rank_mtp_offload,
    const std::vector<uint64_t>& rank_stage_bytes);

struct M5ThreeTierLayerSpec {
  int32_t layer = 0;
  int32_t exp_ff = 0;
  int32_t vtype_up = 0;
  int32_t vtype_dn = 0;
  uint64_t up_bytes = 0;
  uint64_t dn_bytes = 0;
  std::vector<float> prior_pop;  // optional size E; empty => 1.0f for all experts
};

struct M5ThreeTierShardOptions {
  // Optional per-rank MTP expert bytes [W] (0 on non-MTP / aux ranks).
  // When size == W, `local_budgets_all_vram` is interpreted as pre-MTP `raw_bud[0..W)`, and each
  // candidate evaluates `m5_mtp_fits_resident(raw_bud[r], rank_mtp_bytes[r], cand_rank_trunk_b[r])`
  // + `m5_compute_s3_stage_bytes(...)` to compute exact post-MTP budgets and MTP RAM spill.
  std::vector<uint64_t> rank_mtp_bytes;
  // Optional per-rank max single-expert up/down byte sizes [W] (including MTP when loaded) for S3 staging.
  std::vector<uint64_t> rank_max_up_bytes;
  std::vector<uint64_t> rank_max_dn_bytes;
  // Optional per-rank RemoteAux lead buffer reserve [W] already subtracted from `local_budgets_all_vram`
  // (used to also generate pre-lead-reserve historical candidates for strict dominance).
  std::vector<uint64_t> rank_lead_ra_reserve;
  // Optional caller-supplied initial shard plan (guaranteed to be included in candidate evaluation if valid).
  M5EpAuxShardPlan initial_shards;
};

struct M5ThreeTierShardChoice {
  M5EpAuxShardPlan shards;
  std::vector<M5PlacementExpert> experts;
  M5ThreeTierPlan placement;
  std::vector<uint8_t> rank_mtp_offload;  // [W]: 1 if rank's MTP must offload to RAM under chosen shards
  std::vector<uint64_t> local_bud_all_vram;
  std::vector<uint64_t> local_bud_with_offload;
  std::vector<uint64_t> rank_stage_bytes; // [W]: exact Step 5 S3 staging bytes if rank needs staging
  uint64_t mtp_ram_bytes = 0;
  bool mtp_all_resident = true;
  bool all_vram_with_mtp = false;         // placement.all_vram_2server && mtp_all_resident
  bool stage_feasible = false;            // true iff every rank fits resident_mtp + static_local_vram + stage_need <= raw_bud
  bool loadable = false;                  // true iff local_ram_count == 0 || remote_vram_count > 0
  bool feasible = false;                  // true iff stage_feasible && loadable
  int overcommit_rank = -1;
  uint64_t overcommit_need = 0;
  uint64_t overcommit_budget = 0;
};

// Evaluates candidate ep_aux shard plans (exact per-layer marginal-byte-gain, tight-MTP preserving,
// average-layer-cost marginal-gain on post-lead & pre-lead & offload budgets, pure Hamilton proportional,
// legacy equal-NVLink/waterfill-Aux baselines, and optional initial shards) across both per-rank loader
// prior_pop (PCIe aux = 1.0f) and uniform router prior_pop, plus both physically-fitting MTP-resident
// mode and heuristic 1 GiB MTP-offload mode through the exact `plan_m5_3tier_experts()` oracle, selecting
// the provably lexicographically dominant plan:
//   (feasible: stage_feasible && loadable) > (stage_feasible) > (loadable) >
//   (all_vram_with_mtp) > (smaller total_ram_bytes) > (all_vram_2server) > (mtp_all_resident) >
//   (fewer local_ram_count) > (smaller local_ram_bytes) > (smaller mtp_ram_bytes) >
//   (more local_vram_count) > (more local_vram_bytes) > (heur_mtp_ok).
M5ThreeTierShardChoice select_best_m5_3tier_shard_plan(
    int E, int n_nv, int n_aux, int explicit_aux_exps,
    const std::vector<M5ThreeTierLayerSpec>& layers,
    const std::vector<uint64_t>& local_budgets_all_vram,
    const std::vector<uint64_t>& local_budgets_with_offload,
    double local_dyn_cache_frac,
    const std::vector<uint64_t>& worker_gpu_budgets,
    const M5ThreeTierShardOptions& opts = {});

struct M5LocalOffloadItem {
  int32_t layer_idx = 0;    // caller-defined layer/ref index [0..n_layers)
  int32_t local_exp = 0;    // local expert index within layer
  uint64_t pair_bytes = 0;  // up + down bytes for this expert (0 => dead)
  float prior_pop = 1.0f;   // router prior popularity (>= 0)
};

struct M5LocalOffloadPlan {
  std::vector<uint8_t> static_pick;        // [items.size()]: 1 iff statically resident in VRAM
  std::vector<uint64_t> layer_dyn_budget;  // [n_layers]: byte-density-weighted dynamic S3 cache budget
  uint64_t static_used_bytes = 0;
  uint64_t dyn_total_budget = 0;
  uint32_t static_count = 0;
  uint32_t live_count = 0;
  double expected_static_hit_rate = 0.0;   // sum_{picked} prior_pop / sum_{live} prior_pop
};

// Pure host Byte-Density (Hit / Byte = prior_pop / pair_bytes) static packing + byte-density-weighted
// dynamic S3 cache budgeting for single-server / VRAM-constrained MoE offload.
// On layer-asymmetric models (e.g. Mistral 5 Flash 422B where lower layers have 40-75.6% dead neurons ->
// 2x-4x smaller experts than upper layers), packs small lower-layer experts into VRAM first and weights
// dynamic S3 cache budgets toward higher hit-per-byte offloaded layers.
M5LocalOffloadPlan plan_m5_local_offload_by_byte_density(
    const std::vector<M5LocalOffloadItem>& items,
    int n_layers,
    uint64_t total_budget,
    double dyn_cache_frac);

struct M5RemoteRebalanceStats {
  uint32_t moved_count = 0;
  uint64_t moved_bytes = 0;
  uint32_t moved_from_aux = 0;
  uint32_t moved_from_nv = 0;
  uint32_t moved_overbudget = 0;
  uint32_t moved_nv_to_aux = 0;
  uint64_t moved_nv_to_aux_bytes = 0;
  uint32_t swapped_cross_layer = 0;
  uint64_t remote_bytes_before = 0;
  uint64_t remote_bytes_after = 0;
  uint64_t remote_budget_total = 0;
  double crit_path_before = 0.0;
  double crit_path_after = 0.0;
};

// Evaluates the calibrated per-layer 3-tier critical-path latency proxy (in equivalent PCIeAux-GPU bytes):
//   J = sum_{l} max(nv_w * max_{r < n_nv} rl_bytes[r][l],
//                   max_{n_nv <= ar < W} rl_bytes[ar][l],
//                   0.85 * rem_layer_bytes[l] * max_g(worker_gpu_budgets[g]) / sum_g(worker_gpu_budgets[g])).
double evaluate_m5_3tier_crit_path_cost(
    const std::vector<M5PlacementExpert>& experts,
    const M5ThreeTierPlan& plan,
    const std::vector<uint64_t>& worker_gpu_budgets,
    int n_nv,
    int n_aux,
    double nv_load_weight = 3.5,
    const std::vector<int32_t>* reassigned_rank = nullptr);

// Post-placement 3-tier per-layer critical-path equalizer for 100% 2-server All-VRAM plans
// (`plan.all_vram_2server && remote_vram_count > 0`):
// Step 0 (mandatory over-budget relief, when `local_rank_budgets` is supplied): if any local rank `r` exceeds its
//   safe post-workspace budget (`loc_used[r] > local_rank_budgets[r]`), drain experts from the most over-budget
//   rank(s) into spare RemoteAux worker VRAM FIRST (critical-path aware, respecting `cap_g[g]`) until safe.
// Step 1 (NVLink bottleneck relief): drains overloaded local GPUs (weighted by `nv_load_weight`, default 3.5x on NVLink
//   ranks) into remaining RemoteAux worker VRAM up to `max_remote_fill_frac * worker_gpu_budgets[g]` (capped at
//   `max_remote_share_frac`), prioritizing layers where Local->Remote reduces per-layer critical-path cost.
// Step 2 (optional, when `local_rank_budgets` & `out_reassigned_rank` are supplied and `n_aux > 0`): moves up to
//   `max_nv_to_aux_moves` NVLink LocalVram experts to underloaded PCIeAux GPUs strictly within `0.98 * local_rank_budgets[ar]`.
// Step 3 (Zero-Net-VRAM Cross-Layer Critical-Path Equalizer): on layer-asymmetric models (e.g. Mistral 5 Flash 422B
//   with ~2.2 MiB lower-layer experts vs ~7.5 MiB upper-layer experts), performs same-rank 1-for-k (or m-for-k)
//   LocalVram <-> RemoteAux swaps pulling large Remote-bottlenecked upper-layer experts back to LocalVram and pushing
//   small Local-bottlenecked lower-layer experts to RemoteAux, strictly decreasing total per-layer critical-path cost J
//   while preserving `local_ram_count == 0`, exact expert/byte conservation, and all GPU VRAM safety budgets.
M5RemoteRebalanceStats rebalance_m5_3tier_remote_first(
    const std::vector<M5PlacementExpert>& experts,
    M5ThreeTierPlan& plan,
    const std::vector<uint64_t>& worker_gpu_budgets,
    int n_nv,
    int n_aux,
    double max_remote_fill_frac = 0.985,
    double max_remote_share_frac = 0.58,
    double nv_load_weight = 3.5,
    const std::vector<uint64_t>* local_rank_budgets = nullptr,
    std::vector<int32_t>* out_reassigned_rank = nullptr,
    uint32_t max_nv_to_aux_moves = 360u);

// ---- Low-Latency 40GbE RoCEv2 RDMA + TCP Transport (Linux ibverbs dlopen + POSIX / Windows Winsock2) ----

enum class M5RdmaUpgradeStatus : uint8_t {
  RdmaActive = 0,     // RoCEv2 RDMA verified and active on this link
  NegotiatedTcp = 1,  // Both peers cleanly agreed to continue on the existing synchronized TCP socket
  Fatal = 2,          // Control-channel I/O, timeout, or framing error; socket was closed and MUST NOT be reused
};

class M5RemoteAuxLink {
 public:
  struct RdmaState;

  M5RemoteAuxLink();
  ~M5RemoteAuxLink();
  M5RemoteAuxLink(const M5RemoteAuxLink&) = delete;
  M5RemoteAuxLink& operator=(const M5RemoteAuxLink&) = delete;

  bool bind_and_listen(const std::string& bind_ip, uint16_t port, std::string* err = nullptr);
  bool accept_next(std::string* err = nullptr, std::string* peer_ip_out = nullptr);
  void close_client();

  bool connect_to(const std::string& host, uint16_t port, int timeout_ms = 10000, std::string* err = nullptr);

  // Attempts 3-phase TCP->RoCEv2 ibverbs RC QP upgrade + 16B wire probe.
  // Distinguishes clean peer refusal/unavailability (NegotiatedTcp, safe to continue on TCP) from
  // control-channel I/O/framing/timeout errors (Fatal, socket closed to prevent transport desynchronization).
  M5RdmaUpgradeStatus try_upgrade_rdma(bool is_server, bool rdma_allowed = true, std::string* err = nullptr);
  bool is_rdma() const;
  const char* transport_name() const;
  std::string transport_detail() const;

  void set_io_timeout_ms(int timeout_ms) { io_timeout_ms_.store(timeout_ms, std::memory_order_relaxed); }
  int io_timeout_ms() const { return io_timeout_ms_.load(std::memory_order_relaxed); }

  void interrupt();
  void clear_interrupt() { aborted_.store(false, std::memory_order_release); }
  bool is_aborted() const { return aborted_.load(std::memory_order_acquire); }

  void close();
  bool is_connected() const { return sock_.load(std::memory_order_acquire) != -1; }
  bool is_listening() const { return listen_fd_.load(std::memory_order_acquire) != -1; }
  uint16_t local_listen_port() const;

  bool send_frame(M5RaMsgType type, const void* payload, uint64_t nbytes, std::string* err = nullptr);
  bool send_frame_iov(M5RaMsgType type, const void* const* ptrs, const uint64_t* lens, int count,
                      std::string* err = nullptr);
  bool recv_header(M5RaFrameHdr* out_hdr, std::string* err = nullptr);
  bool recv_payload(void* dst, uint64_t nbytes, std::string* err = nullptr);
  bool recv_frame(M5RaMsgType* out_type, std::vector<uint8_t>* out_payload, std::string* err = nullptr);

 private:
  static void tune_socket(intptr_t fd);
  void teardown_rdma();
  bool send_all(const void* data, uint64_t nbytes, std::string* err);
  bool recv_all(void* data, uint64_t nbytes, std::string* err);
  bool tcp_send_frame_iov(M5RaMsgType type, const void* const* ptrs, const uint64_t* lens, int count, std::string* err);
  bool tcp_send_frame(M5RaMsgType type, const void* payload, uint64_t nbytes, std::string* err);
  bool tcp_recv_header(M5RaFrameHdr* out_hdr, std::string* err);
  bool tcp_recv_payload(void* dst, uint64_t nbytes, std::string* err);
  bool tcp_recv_frame(M5RaMsgType* out_type, std::vector<uint8_t>* out_payload, std::string* err);
  bool rdma_send_frame_iov(M5RaMsgType type, const void* const* ptrs, const uint64_t* lens, int count, std::string* err);
  bool rdma_recv_bytes(void* dst, uint64_t nbytes, int timeout_ms, std::string* err);

  std::atomic<intptr_t> listen_fd_{-1};
  std::atomic<intptr_t> sock_{-1};
  std::atomic<int> io_timeout_ms_{30000};
  std::atomic<bool> aborted_{false};
  std::unique_ptr<RdmaState> rdma_;
};

// ---- Primary Client (Persistent Async I/O Thread for Shortcut-MoE Lookahead Overlap) ----

struct M5RemoteAuxStats {
  uint64_t exec_calls = 0;
  uint64_t exec_cells = 0;
  uint64_t tx_bytes = 0;
  uint64_t rx_bytes = 0;
  double total_send_ms = 0.0;
  double total_wait_ms = 0.0;
  double total_worker_ms = 0.0;
  std::string transport_name = "TCP";
};

class M5RemoteAuxClient {
 public:
  M5RemoteAuxClient();
  ~M5RemoteAuxClient();
  M5RemoteAuxClient(const M5RemoteAuxClient&) = delete;
  M5RemoteAuxClient& operator=(const M5RemoteAuxClient&) = delete;

  bool connect_and_hello(const std::string& host, uint16_t port,
                         int n_layer, int n_moe, int n_expert, int d_lat,
                         int max_rows, float clamp_c,
                         M5CheckpointFingerprint checkpoint_fp,
                         M5RaHelloAck* out_ack, std::string* err = nullptr);

  bool assign_experts(const std::vector<M5RaAssignEntry>& entries, uint64_t expected_bytes,
                      M5RaAssignAck* out_ack, std::string* err = nullptr);

  // Non-blocking async dispatch onto the persistent I/O worker thread.
  // Caller MUST keep `z_in_f32` (and optional pre-checked `z_in_f16`) valid until `wait_and_receive` or
  // `wait_no_throw` returns. When `z_in_f16` is non-null in fast mode, CPU FP32->FP16 conversion is skipped.
  // `out_buf` must hold at least R * d_lat * sizeof(float) bytes (will receive either FP16 or FP32
  // depending on `*out_is_fp16` returned by `wait_and_receive`).
  void dispatch_async(int layer, int R, int d_lat, const float* z_in_f32,
                      const M5RaExecGroupDesc* groups, int n_groups,
                      const int32_t* cell_rows, const float* cell_w, int total_cells,
                      bool exact_mode, bool det_reduce, bool use_pf_f16,
                      void* out_buf, const uint16_t* z_in_f16 = nullptr);

  bool wait_and_receive(bool* out_is_fp16, std::string* err = nullptr);
  void wait_no_throw() noexcept;

  void shutdown();
  void set_rpc_timeout_ms(int timeout_ms);
  int rpc_timeout_ms() const;

  bool is_connected() const;
  bool is_ready() const;
  bool is_faulted() const;
  bool is_rdma() const;
  bool force_fp32_wire() const;
  const char* transport_name() const;
  std::string transport_detail() const;
  double last_rpc_send_us() const;
  double last_rpc_wait_us() const;
  double last_rpc_worker_us() const;
  std::string last_error() const;
  const std::string& peer_label() const;
  const M5RaHelloAck& caps() const;
  const M5RaAssignAck& assigned() const;
  const M5RemoteAuxStats& stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---- Remote Worker Daemon (`vx m5-aux-worker`) ----

struct M5AuxWorkerConfig {
  std::string model_path;
  std::string bind_ip = "0.0.0.0";
  uint16_t port = kM5RaDefaultPort;
  std::vector<int> gpu_ids;       // empty = auto-detect all sm_70+ GPUs
  uint64_t vram_reserve_mb = 384; // per-GPU VRAM reserve floor (auto-raised to exec_scratch + 256 MiB if larger)
  int load_threads = 0;           // 0 = auto
  bool once = false;              // true = exit after first primary disconnects
};

// True O(ng * 64) bit-exact batch Worst-Fit Decreasing run distributor for `left` identical items of
// size `need > 0` across `n_bins` (<= 8) bins in tie-break order `tord[0..n_bins-1]`.
// Provably matches item-by-item WFD bit-for-bit via exact pre-take threshold binary search.
inline void m5_batch_wfd_run(uint64_t* rem_t, const uint64_t* budgets, const size_t* tord,
                             size_t n_bins, uint64_t need, size_t& left) noexcept {
  if (need == 0ULL || left == 0u || n_bins == 0u) return;
  uint64_t total_cap = 0ULL;
  uint64_t max_rem = 0ULL;
  for (size_t j = 0; j < n_bins; ++j) {
    if (budgets[j] == 0ULL || rem_t[j] < need) continue;
    const uint64_t cap = rem_t[j] / need;
    if (total_cap <= static_cast<uint64_t>(left)) {
      total_cap = (cap > static_cast<uint64_t>(left) + 1ULL - total_cap)
                      ? (static_cast<uint64_t>(left) + 1ULL)
                      : (total_cap + cap);
    }
    if (rem_t[j] > max_rem) max_rem = rem_t[j];
  }
  if (total_cap == 0ULL) return;
  if (total_cap <= static_cast<uint64_t>(left)) {
    for (size_t j = 0; j < n_bins; ++j) {
      if (budgets[j] == 0ULL || rem_t[j] < need) continue;
      const uint64_t cap = rem_t[j] / need;
      rem_t[j] -= cap * need;
      left -= static_cast<size_t>(cap);
    }
    return;
  }
  if (left > n_bins) {
    const uint64_t left_u64 = static_cast<uint64_t>(left);
    auto count_above = [&](uint64_t V) -> uint64_t {
      uint64_t sum = 0ULL;
      for (size_t j = 0; j < n_bins; ++j) {
        if (budgets[j] == 0ULL || rem_t[j] < need || rem_t[j] <= V) continue;
        const uint64_t cap = rem_t[j] / need;
        const uint64_t cnt = ((rem_t[j] - 1ULL - V) / need) + 1ULL;
        const uint64_t add = (cnt < cap) ? cnt : cap;
        if (add > left_u64 + 1ULL - sum) return left_u64 + 1ULL;
        sum += add;
      }
      return sum;
    };
    uint64_t lo = need - 1ULL;
    uint64_t hi = max_rem;
    while (lo + 1ULL < hi) {
      const uint64_t mid = lo + ((hi - lo) >> 1);
      if (count_above(mid) <= left_u64) hi = mid;
      else lo = mid;
    }
    for (size_t j = 0; j < n_bins; ++j) {
      if (budgets[j] == 0ULL || rem_t[j] < need || rem_t[j] <= hi) continue;
      const uint64_t cap = rem_t[j] / need;
      const uint64_t cnt = ((rem_t[j] - 1ULL - hi) / need) + 1ULL;
      const uint64_t take = (cnt < cap) ? cnt : cap;
      rem_t[j] -= take * need;
      left -= static_cast<size_t>(take);
    }
  }
  while (left > 0u) {
    int best_g = -1;
    uint64_t max_r = 0ULL;
    for (size_t oi = 0; oi < n_bins; ++oi) {
      const size_t j = tord[oi];
      if (budgets[j] == 0ULL || rem_t[j] < need) continue;
      if (best_g < 0 || rem_t[j] > max_r) {
        best_g = static_cast<int>(j);
        max_r = rem_t[j];
      }
    }
    if (best_g < 0) break;
    rem_t[static_cast<size_t>(best_g)] -= need;
    --left;
  }
}

// True O(ng * 64) bit-exact batch Proportional remaining-fraction distributor for `left` identical
// items of size `need > 0` across `n_bins` (<= 8) bins. Provably matches the scalar 1e-12 tie-break
// proportional loop bit-for-bit even on slightly unequal/fractional remainders.
inline void m5_batch_prop_run(uint64_t* rem_t, const uint64_t* budgets,
                              size_t n_bins, uint64_t need, size_t& left) noexcept {
  if (need == 0ULL || left == 0u || n_bins == 0u) return;
  uint64_t total_cap = 0ULL;
  uint64_t common_bud = 0ULL;
  bool eq_buds = true;
  double max_frac = 0.0;
  for (size_t j = 0; j < n_bins; ++j) {
    if (budgets[j] == 0ULL || rem_t[j] < need) continue;
    if (common_bud == 0ULL) common_bud = budgets[j];
    else if (budgets[j] != common_bud) eq_buds = false;
    const uint64_t cap = rem_t[j] / need;
    if (total_cap <= static_cast<uint64_t>(left)) {
      total_cap = (cap > static_cast<uint64_t>(left) + 1ULL - total_cap)
                      ? (static_cast<uint64_t>(left) + 1ULL)
                      : (total_cap + cap);
    }
    const double frac = static_cast<double>(rem_t[j]) / static_cast<double>(budgets[j]);
    if (frac > max_frac) max_frac = frac;
  }
  if (total_cap == 0ULL) return;
  if (total_cap <= static_cast<uint64_t>(left)) {
    for (size_t j = 0; j < n_bins; ++j) {
      if (budgets[j] == 0ULL || rem_t[j] < need) continue;
      const uint64_t cap = rem_t[j] / need;
      rem_t[j] -= cap * need;
      left -= static_cast<size_t>(cap);
    }
    return;
  }
  if (eq_buds) {
    // Equal active worker budgets => scalar 1e-12 proportional is bit-exact WFD in id order 0..n_bins-1!
    size_t ord_id[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    m5_batch_wfd_run(rem_t, budgets, ord_id, n_bins, need, left);
    return;
  }
  if (left > n_bins) {
    const uint64_t left_u64 = static_cast<uint64_t>(left);
    auto count_gt_bin = [&](size_t j, double T) -> uint64_t {
      if (budgets[j] == 0ULL || rem_t[j] < need) return 0ULL;
      const double b_d = static_cast<double>(budgets[j]);
      if (static_cast<double>(rem_t[j]) / b_d <= T) return 0ULL;
      const uint64_t cap = rem_t[j] / need;
      if (static_cast<double>(rem_t[j] - (cap - 1ULL) * need) / b_d > T) return cap;
      const double r_d = static_cast<double>(rem_t[j]);
      const double thresh_r = T * b_d;
      uint64_t m = 1ULL;
      if (r_d > thresh_r) {
        const double est = (r_d - thresh_r) / static_cast<double>(need);
        if (est >= static_cast<double>(cap)) m = cap;
        else if (est > 1.0) m = static_cast<uint64_t>(est);
      }
      int adj = 0;
      while (m > 0ULL && adj < 8 &&
             (static_cast<double>(rem_t[j] - (m - 1ULL) * need) / b_d) <= T) {
        --m;
        ++adj;
      }
      adj = 0;
      while (m < cap && adj < 8 &&
             (static_cast<double>(rem_t[j] - m * need) / b_d) > T) {
        ++m;
        ++adj;
      }
      if ((m > 0ULL && (static_cast<double>(rem_t[j] - (m - 1ULL) * need) / b_d) <= T) ||
          (m < cap && (static_cast<double>(rem_t[j] - m * need) / b_d) > T)) {
        uint64_t b_lo = 0ULL;
        uint64_t b_hi = cap;
        while (b_lo < b_hi) {
          const uint64_t b_mid = b_lo + ((b_hi - b_lo + 1ULL) >> 1);
          if (static_cast<double>(rem_t[j] - (b_mid - 1ULL) * need) / b_d > T) b_lo = b_mid;
          else b_hi = b_mid - 1ULL;
        }
        m = b_lo;
      }
      return m;
    };
    auto count_gt_all = [&](double T) -> uint64_t {
      uint64_t sum = 0ULL;
      for (size_t j = 0; j < n_bins; ++j) {
        const uint64_t add = count_gt_bin(j, T);
        if (add > left_u64 + 1ULL - sum) return left_u64 + 1ULL;
        sum += add;
      }
      return sum;
    };
    double lo = 0.0;
    double hi = max_frac;
    for (int it = 0; it < 60; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (count_gt_all(mid) <= left_u64) hi = mid;
      else lo = mid;
    }
    // Every step > hi + n_bins * 1e-12 strictly dominates all <= hi steps even across n_bins-1 hops
    // of the scalar 1e-12 tie-break rule, while sum(count_gt(hi)) <= left proves all such steps are taken!
    const double t_safe = hi + static_cast<double>(n_bins) * 1e-12;
    for (size_t j = 0; j < n_bins && left > 0u; ++j) {
      uint64_t take = count_gt_bin(j, t_safe);
      if (take > static_cast<uint64_t>(left)) take = static_cast<uint64_t>(left);
      if (take > 0ULL) {
        rem_t[j] -= take * need;
        left -= static_cast<size_t>(take);
      }
    }
  }
  while (left > 0u) {
    int best_g = -1;
    double best_frac = -1.0;
    uint64_t best_rem = 0ULL;
    for (size_t j = 0; j < n_bins; ++j) {
      if (budgets[j] == 0ULL || rem_t[j] < need) continue;
      const double frac = static_cast<double>(rem_t[j]) / static_cast<double>(budgets[j]);
      if (best_g < 0 || frac > best_frac + 1e-12 ||
          (std::fabs(frac - best_frac) <= 1e-12 && rem_t[j] > best_rem)) {
        best_g = static_cast<int>(j);
        best_frac = frac;
        best_rem = rem_t[j];
      }
    }
    if (best_g < 0) break;
    rem_t[static_cast<size_t>(best_g)] -= need;
    --left;
  }
}

// Runs persistent multi-GPU remote MoE worker daemon (CUDA build); stubbed cleanly when VX_CUDA=OFF.
bool run_m5_aux_worker(const M5AuxWorkerConfig& cfg, std::string* err = nullptr);

}  // namespace vx::mistral5
