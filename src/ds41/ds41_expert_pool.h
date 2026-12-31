#pragma once
// 2-Tier VRAM <-> NUMA-Local DDR4 Expert Pool for VoltaXceed DeepSeek-V4.1 (`sm_70`).
// Supports all three checkpoint representations natively:
//   1. VTQ GGUF v3 (`VTQ_T2..T5`): pre-swizzled `[M=8 x K=128]` Volta Quadpair super-tiles in HBM2 VRAM
//      + canonical 1D row-major NUMA-striped `MPOL_BIND` slabs in DDR4 for lock-free EPYC AVX2 cold execution.
//   2. 0-Conversion Raw HuggingFace Safetensors (`FP4_E2M1_X2 + UE8M0`): packed on load with split-half
//      nibble transpose into native `MXFP4_BLK32` (and optional Smart-Tier `NVFP3_BLK32` in VRAM).
//   3. Legacy `.vxds` pre-packed `MXFP4_BLK32` / `NVFP3_BLK32` slabs.
// Wave 2 additions:
//   - Explicit Ownership Mask (`custom_owner_mask`: 0 = not owned, 1 = VRAM-priority owned, 2 = host-cold owned)
//     & Pure Aux Mode (`vram_only_aux = true`: zero host cold slabs allocated).
//   - Non-blocking background S3-FIFO dynamic VRAM promotion (`VXDS_S3_PROMO=1` default ON): top 80% static-hot
//     slots pinned (`VXDS_S3_PIN_PCT=80`), bottom 20% dynamic S3-FIFO with admission filter (`is_gh || fq >= 3`)
//     and per-pool cooldown (`VXDS_S3_COOLDOWN=4`) on dedicated `promo_stream_` + persistent `promo_thread_`.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_set>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ds41/ds41_config.h"
#include "ds41/ds41_cpu_moe.h"
#include "ds41/vxds_format.h"

namespace vx::ds41 {

struct ExpertCacheStats {
  uint64_t lookups = 0;
  uint64_t vram_hits = 0;
  uint64_t ram_h2d_misses = 0;
  uint64_t ram_cpu_misses = 0;
  uint64_t h2d_bytes = 0;
  uint64_t s3_promotions = 0;
};

// Cross-pool cold-RAM budget coordinator for parallel `GpuExpertPool::init()` (Codex R3 P1-03):
// Synchronizes exact post-VRAM canonical cold requirements across sibling stage pools before any pool decides
// whether to expand cold VTQ_T2/VTQ_T3 slabs into Vtq2Fast40/Vtq3Fast, preventing multi-pool RAM/cgroup OOM.
struct ColdRamBudgetCoord {
  std::mutex mu;
  std::condition_variable cv;
  int expected_participants = 0;
  int arrived = 0;
  bool aborted = false;
  uint64_t pending_canon_bytes = 0ULL;

  void register_and_wait(uint64_t self_canon_bytes) {
    std::unique_lock<std::mutex> lk(mu);
    pending_canon_bytes += self_canon_bytes;
    ++arrived;
    if (arrived >= expected_participants) {
      cv.notify_all();
    } else {
      cv.wait(lk, [&]() { return aborted || arrived >= expected_participants; });
    }
  }

  void abort_waiters() {
    std::lock_guard<std::mutex> lk(mu);
    aborted = true;
    cv.notify_all();
  }

  uint64_t other_pending_bytes(uint64_t self_canon_bytes) {
    std::lock_guard<std::mutex> lk(mu);
    return (pending_canon_bytes > self_canon_bytes) ? (pending_canon_bytes - self_canon_bytes) : 0ULL;
  }

  void release_self(uint64_t self_canon_bytes) {
    std::lock_guard<std::mutex> lk(mu);
    pending_canon_bytes = (pending_canon_bytes > self_canon_bytes) ? (pending_canon_bytes - self_canon_bytes) : 0ULL;
  }
};

class GpuExpertPool {
 public:
  GpuExpertPool() = default;
  ~GpuExpertPool();
  GpuExpertPool(const GpuExpertPool&) = delete;
  GpuExpertPool& operator=(const GpuExpertPool&) = delete;

  // Exact single-expert slab bytes (w1 | w3 | w2) and usable VRAM estimators for Global Top-K Waterfill.
  static size_t slab_bytes_for_dtype(DType dt);
  static uint64_t estimate_usable_vram_bytes(uint64_t vram_budget_bytes, DType max_expert_dtype,
                                             bool vram_only_aux = false, bool s3_promo = false);
  static int estimate_vram_slots(uint64_t vram_budget_bytes, DType expert_dtype,
                                 bool vram_only_aux = false, bool s3_promo = false);

  // Initialize expert pool on `device_id` for layers [l_begin, l_end).
  // `vram_budget_bytes`: HBM2 bytes dedicated to resident hot expert cache on this GPU.
  // `popularity_order`: optional flat list of (layer * 384 + expert) sorted hottest-first.
  // `ep_rank, ep_size`: legacy EP shard (`e % ep_size == ep_rank`; used when `custom_owner_mask == nullptr`).
  // `custom_owner_mask`: optional flat `[n_layers * experts_per_layer]` mask:
  //   0 = not owned by this GPU, 1 = owned (VRAM-priority), 2 = owned (host-cold, S3-FIFO promotable).
  // `vram_only_aux`: when true, allocates ZERO host cold slabs and ignores non-owned experts cleanly.
  bool init(int device_id, int l_begin, int l_end, const VxdsShard& shard,
            uint64_t vram_budget_bytes, DType expert_dtype,
            const std::vector<uint32_t>* popularity_order = nullptr,
            bool pin_host_ram = true, std::string* err = nullptr,
            int ep_rank = 0, int ep_size = 1,
            const std::vector<uint8_t>* custom_owner_mask = nullptr,
            bool vram_only_aux = false,
            bool forbid_lossy_vram_pack = false,
            uint64_t extra_live_reserve_bytes = 0,
            ColdRamBudgetCoord* cold_ram_coord = nullptr,
            const VxdsShard* overlay_shard = nullptr,
            bool overlay_fit_vram = false,
            uint64_t overlay_headroom_bytes = 0,
            int init_max_chunk = 512);

  void shutdown();
  void release_prefill_det_scratch();
  void release_unused_all_vram_dispatch_scratch();

  // Execute all routed experts owned by this pool for `M` tokens at layer `layer_id`:
  //   x_dev: [M, dim] FP16 on device
  //   indices_host: [M * topk] int32 on host (copied from router)
  //   weights_host: [M * topk] float on host
  //   y_accum_dev: [M, dim] FP32 on device (zeroed by caller, accumulated in-place)
  //   x_host_opt: optional pre-copied [M, dim] FP16 on host (zero D2H overhead for CPU AVX2 cold experts!)
  //   out_deferred_cpu_cold: if non-null, appends light cold experts instead of running CPU immediately
  //   d_imp_mid_dev / h_imp_mid_host: optional FP64 [kMoeInterDim] W2 iMatrix accumulators (only during calibration!)
  void dispatch_layer_moe(int layer_id, const __half* x_dev,
                          const int32_t* indices_host, const float* weights_host,
                          int M, int topk, float* y_accum_dev,
                          cudaStream_t compute_stream,
                          const uint16_t* x_host_opt = nullptr,
                          std::vector<DeferredColdGroup>* out_deferred_cpu_cold = nullptr,
                          double* d_imp_mid_dev = nullptr,
                          double* h_imp_mid_host = nullptr,
                          bool defer_gpu_cold = false,
                          int override_cpu_max_nt = -1,
                          bool skip_cpu_cold_dispatch = false,
                          int force_gpu_cold_expert = -1,
                          const uint8_t* force_gpu_cold_mask = nullptr);

  // Non-blocking poll of any completed background S3-FIFO promotion (freezes `vram_ptrs_` before early cold scan).
  void poll_s3_promo();

  // Lightweight host-side S3-FIFO frequency tracking & async background promotion for CUDA-Graphed MoE paths
  // (Zero-Cold Graph & Split-MoE Graph 2A). MUST be called AFTER the layer's CUDA Graph launch on `compute_stream`
  // so `promo_compute_ev_` & `evict_one` order strictly after the active graph read!
  void track_s3_for_graph(int layer_id, const int32_t* indices_host, const float* weights_host,
                          int M, int topk, cudaStream_t compute_stream, bool allow_promote);

  // Reap any in-flight background S3-FIFO promotion synchronously (for accurate final stats before shutdown).
  void flush_s3_promo();

  // Monotonic generation bumped on every S3-FIFO VRAM eviction or promotion (for CUDA Graph invalidation).
  uint64_t s3_generation() const { return s3_gen_; }
  uint64_t s3_layer_generation(int layer_idx) const {
    if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < s3_layer_gen_.size()) {
      return s3_layer_gen_[static_cast<size_t>(layer_idx)];
    }
    return s3_gen_;
  }

  // Optional binding of GPU-driven expert pointer & tier tables so S3-FIFO promotion/eviction keeps them synchronized.
  void bind_gpu_expert_tables(const std::vector<const uint8_t**>& d_ptrs,
                              const std::vector<uint8_t*>& d_tiers,
                              const std::vector<std::array<DType, 2>>& layer_tier_dts,
                              const std::vector<uint8_t>& layer_n_tiers);

  // Query host cold slab metadata for an owned non-VRAM expert (returns false if VRAM-resident, unowned, or missing host copy).
  bool get_cold_expert_info(int layer_id, int global_e,
                            const uint8_t** out_slab,
                            const NumaStripedSlab** out_striped,
                            DType* out_dtype) const;

  // Stream & execute GPU cold experts deferred by `dispatch_layer_moe(..., defer_gpu_cold=true)`
  // concurrently while EPYC CPU executes `all_cpu_cold` on host DDR4!
  bool has_deferred_gpu_cold() const { return !deferred_gpu_cold_.empty(); }
  size_t deferred_gpu_cold_count() const { return deferred_gpu_cold_.size(); }
  void run_deferred_gpu_cold();

  const ExpertCacheStats& stats() const { return stats_; }
  int vram_slots() const { return vram_cap_; }
  int vram_mx4_slots() const { return vram_mx4_cnt_; }
  int vram_nv3_slots() const { return vram_nv3_cnt_; }
  int vram_vtq_slots() const { return vram_vtq_cnt_; }
  bool is_mixed_dtype() const {
    const int kinds = (total_mx4_cnt_ > 0 ? 1 : 0) + (total_nv3_cnt_ > 0 ? 1 : 0) + (total_vtq_cnt_ > 0 ? 1 : 0);
    return kinds > 1 || mixed_vtq_tiers_;
  }
  // Returns true iff at least one expert is VRAM-resident and all VRAM-resident experts share a single
  // uniform post-pack DType (written to `*out_dt` when non-null).
  bool vram_dtype_uniform(DType* out_dt = nullptr) const {
    bool seen = false;
    DType dt = dtype_;
    const size_t n = std::min(vram_ptrs_.size(), expert_dtypes_.size());
    for (size_t i = 0; i < n; ++i) {
      if (vram_ptrs_[i] == nullptr) continue;
      if (!seen) {
        dt = expert_dtypes_[i];
        seen = true;
      } else if (expert_dtypes_[i] != dt) {
        return false;
      }
    }
    if (!seen) return false;
    if (out_dt) *out_dt = dt;
    return true;
  }
  // Wave B.6: Returns distinct post-pack VRAM DTypes (0 = empty, 1 = uniform, 2 = two-tier e.g. VTQ_T3 + VTQ_T2, 3 = >2).
  int vram_distinct_dtypes(DType out_dts[2]) const {
    int n_dt = 0;
    const size_t n = std::min(vram_ptrs_.size(), expert_dtypes_.size());
    for (size_t i = 0; i < n; ++i) {
      if (vram_ptrs_[i] == nullptr) continue;
      const DType dt = expert_dtypes_[i];
      bool found = false;
      for (int k = 0; k < n_dt; ++k) {
        if (out_dts[k] == dt) { found = true; break; }
      }
      if (!found) {
        if (n_dt >= 2) return 3;
        out_dts[n_dt++] = dt;
      }
    }
    return n_dt;
  }
  // Wave E.1: Per-layer distinct VRAM-resident DTypes (0 = empty, 1 = uniform, 2 = two-tier, 3 = >2).
  int vram_distinct_dtypes_layer(int layer_id, DType out_dts[2]) const {
    if (layer_id < l_begin_ || layer_id >= l_end_) return 0;
    int n_dt = 0;
    for (int ge = 0; ge < global_experts_per_layer_; ++ge) {
      if (!owns_expert(layer_id, ge)) continue;
      const int idx = key_to_idx(layer_id, ge);
      if (idx < 0 || static_cast<size_t>(idx) >= vram_ptrs_.size() ||
          static_cast<size_t>(idx) >= expert_dtypes_.size()) {
        continue;
      }
      if (vram_ptrs_[static_cast<size_t>(idx)] == nullptr) continue;
      const DType dt = expert_dtypes_[static_cast<size_t>(idx)];
      bool found = false;
      for (int k = 0; k < n_dt; ++k) {
        if (out_dts[k] == dt) { found = true; break; }
      }
      if (!found) {
        if (n_dt >= 2) return 3;
        out_dts[n_dt++] = dt;
      }
    }
    return n_dt;
  }
  // Wave E.1: Per-layer distinct DTypes across BOTH VRAM-resident and host-cold experts owned on this pool.
  int all_distinct_dtypes_layer(int layer_id, DType out_dts[2]) const {
    if (layer_id < l_begin_ || layer_id >= l_end_) return 0;
    int n_dt = 0;
    for (int ge = 0; ge < global_experts_per_layer_; ++ge) {
      if (!owns_expert(layer_id, ge)) continue;
      const int idx = key_to_idx(layer_id, ge);
      if (idx < 0 || static_cast<size_t>(idx) >= expert_dtypes_.size()) continue;
      const DType dt = expert_dtypes_[static_cast<size_t>(idx)];
      bool found = false;
      for (int k = 0; k < n_dt; ++k) {
        if (out_dts[k] == dt) { found = true; break; }
      }
      if (!found) {
        if (n_dt >= 2) return 3;
        out_dts[n_dt++] = dt;
      }
    }
    return n_dt;
  }
  DType vram_dtype_of(int layer_id, int global_e) const {
    if (!owns_expert(layer_id, global_e)) return dtype_;
    const int idx = key_to_idx(layer_id, global_e);
    return (idx >= 0 && static_cast<size_t>(idx) < expert_dtypes_.size())
               ? expert_dtypes_[static_cast<size_t>(idx)]
               : dtype_;
  }
  // Wave B.1: True iff any cold expert still references raw GGUF mmap pointers (`raw_cold_w1_`).
  // Prevents `evict_expert_mmap_pages()` from evicting pages still read by PCIe H2D / S3 promotion!
  bool has_raw_mmap_cold_refs() const {
    for (const uint8_t* p : raw_cold_w1_) {
      if (p != nullptr) return true;
    }
    return false;
  }
  void collect_raw_cold_ptrs(std::unordered_set<const uint8_t*>* out) const {
    if (!out) return;
    for (const uint8_t* p : raw_cold_w1_) {
      if (p != nullptr) out->insert(p);
    }
    for (const uint8_t* p : raw_cold_w3_) {
      if (p != nullptr) out->insert(p);
    }
    for (const uint8_t* p : raw_cold_w2_) {
      if (p != nullptr) out->insert(p);
    }
  }
  cudaError_t last_error() const { return last_err_; }
  bool has_error() const { return last_err_ != cudaSuccess; }
  const std::string& last_error_msg() const { return last_err_msg_; }
  int total_experts() const { return static_cast<int>(host_ptrs_.size()); }
  int l_begin() const { return l_begin_; }
  int l_end() const { return l_end_; }
  int ep_rank() const { return ep_rank_; }
  int ep_size() const { return ep_size_; }
  bool use_custom_mask() const { return use_custom_mask_; }
  bool vram_only_aux() const { return vram_only_aux_; }
  bool has_vtq2_fast() const { return has_vtq2_fast_; }
  bool has_vtq3_fast() const { return has_vtq3_fast_; }
  bool has_pinned_zc_cold() const { return has_pinned_zc_cold_; }
  bool s3_promo_enabled() const { return s3_promo_enabled_; }
  int vram_pinned_slots() const { return vram_pinned_cnt_; }
  size_t dyn_slot_stride() const { return dyn_slot_stride_; }
  int experts_per_layer() const { return global_experts_per_layer_; }
  int local_experts_per_layer() const { return local_experts_per_layer_; }
  int local_to_global_expert(int local_e) const { return local_e * ep_size_ + ep_rank_; }
  const std::vector<uint32_t>& idx_to_global_key() const { return idx_to_global_key_; }
  const std::vector<uint64_t>& expert_hits() const { return expert_hits_; }
  size_t expert_slab_bytes() const { return max_slab_bytes_; }
  size_t expert_slab_bytes_of(int layer_id, int global_e) const {
    if (!owns_expert(layer_id, global_e)) return max_slab_bytes_;
    const int idx = key_to_idx(layer_id, global_e);
    return (idx >= 0 && static_cast<size_t>(idx) < expert_slabs_.size() &&
            expert_slabs_[static_cast<size_t>(idx)] > 0)
               ? expert_slabs_[static_cast<size_t>(idx)]
               : max_slab_bytes_;
  }
  bool has_vtq_fast_of(int layer_id, int global_e) const {
    if (!owns_expert(layer_id, global_e)) return has_vtq2_fast_ || has_vtq3_fast_;
    const int idx = key_to_idx(layer_id, global_e);
    if (idx >= 0 && static_cast<size_t>(idx) < striped_slabs_.size()) {
      const auto& ss = striped_slabs_[static_cast<size_t>(idx)];
      return ss.vtq2_fast || ss.vtq3_fast;
    }
    return has_vtq2_fast_ || has_vtq3_fast_;
  }
  DType expert_dtype() const { return dtype_; }
  const uint8_t* vram_ptr(int layer_id, int global_e) const {
    if (!owns_expert(layer_id, global_e)) return nullptr;
    const int idx = key_to_idx(layer_id, global_e);
    return (idx >= 0 && static_cast<size_t>(idx) < vram_ptrs_.size()) ? vram_ptrs_[static_cast<size_t>(idx)] : nullptr;
  }

 private:
  bool owns_expert(int layer_id, int global_e) const {
    if (layer_id < l_begin_ || layer_id >= l_end_ || global_e < 0 || global_e >= global_experts_per_layer_) return false;
    if (use_custom_mask_) {
      const size_t k = static_cast<size_t>(layer_id - l_begin_) * static_cast<size_t>(global_experts_per_layer_) +
                       static_cast<size_t>(global_e);
      return k < key_to_idx_map_.size() && key_to_idx_map_[k] >= 0;
    }
    return (ep_size_ <= 1) || ((global_e % ep_size_) == ep_rank_);
  }
  int key_to_idx(int layer_id, int global_e) const {
    if (use_custom_mask_) {
      const size_t k = static_cast<size_t>(layer_id - l_begin_) * static_cast<size_t>(global_experts_per_layer_) +
                       static_cast<size_t>(global_e);
      return key_to_idx_map_[k];
    }
    return (layer_id - l_begin_) * local_experts_per_layer_ + (global_e / ep_size_);
  }

  void copy_cold_expert_to_buf(int idx, uint8_t* dst) const;
  const uint8_t* pinned_zc_cold_ptr(int idx) const {
    if (idx < 0 || static_cast<size_t>(idx) >= expert_pinned_zc_.size() ||
        !expert_pinned_zc_[static_cast<size_t>(idx)]) {
      return nullptr;
    }
    return striped_slabs_[static_cast<size_t>(idx)].w1[0];
  }
  bool has_host_copy(int idx) const;
  uint8_t* dyn_slot_ptr(int slot) const {
    return dyn_arena_base_ + static_cast<size_t>(slot - vram_pinned_cnt_) * dyn_slot_stride_;
  }
  bool can_promote_s3(int idx) const;
  void sync_gpu_expert_table_entry(int idx, const uint8_t* dev_ptr, cudaStream_t stream);
  void evict_one(int vic_slot, bool evict_to_ghost, cudaStream_t stream);
  void start_promo_worker();
  void stop_promo_worker();
  void reap_s3_promo(bool block);
  bool select_s3_victim(int cur_layer, const uint8_t active_e[Config::kNumRoutedExperts],
                        int* out_slot, bool* out_to_ghost);

  int dev_ = 0;
  int cc_major_ = 0;
  int cc_minor_ = 0;
  int gpu_numa_node_ = -1;
  int stage_numa_node_ = -1;
  int l_begin_ = 0;
  int l_end_ = 0;
  int ep_rank_ = 0;
  int ep_size_ = 1;
  bool use_custom_mask_ = false;
  bool vram_only_aux_ = false;
  bool strict_lossless_ = false;
  int global_experts_per_layer_ = Config::kNumRoutedExperts;
  int local_experts_per_layer_ = Config::kNumRoutedExperts;
  DType dtype_ = DType::MXFP4_BLK32;
  size_t max_slab_bytes_ = 0;
  int total_mx4_cnt_ = 0;
  int total_nv3_cnt_ = 0;
  int total_vtq_cnt_ = 0;
  int vram_mx4_cnt_ = 0;
  int vram_nv3_cnt_ = 0;
  int vram_vtq_cnt_ = 0;
  bool mixed_vtq_tiers_ = false;
  bool has_vtq2_fast_ = false;
  bool has_vtq3_fast_ = false;

  std::vector<int32_t> key_to_idx_map_;     // [n_layers * global_experts_per_layer_] -> local idx or -1
  std::vector<uint32_t> idx_to_global_key_; // [total] -> global (layer * global_experts_per_layer_ + ge)

  std::vector<const uint8_t*> host_ptrs_;
  std::vector<const uint8_t*> raw_cold_w1_;
  std::vector<const uint8_t*> raw_cold_w3_;
  std::vector<const uint8_t*> raw_cold_w2_;
  std::vector<NumaStripedSlab> striped_slabs_;
  std::vector<DType> expert_dtypes_;
  std::vector<size_t> expert_slabs_;
  std::vector<void*> pinned_chunks_;
  std::vector<std::pair<void*, size_t>> numa_arenas_;
  std::vector<void*> registered_chunks_;
  std::vector<uint8_t> expert_pinned_zc_;
  bool has_pinned_zc_cold_ = false;

  // Resident VRAM cache: vram_ptrs_[idx] != nullptr if resident in VRAM, nullptr if host-only
  int vram_cap_ = 0;
  uint8_t* vram_arena_ = nullptr;
  std::vector<uint8_t*> vram_ptrs_;

  // Non-blocking background S3-FIFO dynamic VRAM promotion state (Wave E.2 Two-Region Arena:
  //   Region 0 [0 .. vram_pinned_cnt_): tightly packed 256B-aligned static-hot experts (0% padding waste)
  //   Region 1 [vram_pinned_cnt_ .. vram_cap_): uniform `dyn_slot_stride_` dynamic S3-FIFO slots starting at `dyn_arena_base_`)
  bool s3_promo_enabled_ = false;
  uint64_t s3_gen_ = 0;
  std::vector<uint64_t> s3_layer_gen_;
  size_t dyn_arena_off_ = 0;
  uint8_t* dyn_arena_base_ = nullptr;
  size_t dyn_slot_stride_ = 0;
  int vram_pinned_cnt_ = 0;
  std::vector<const uint8_t**> gpu_d_expert_ptrs_;
  std::vector<uint8_t*> gpu_d_expert_tiers_;
  std::vector<std::array<DType, 2>> gpu_layer_tier_dtypes_;
  std::vector<uint8_t> gpu_layer_num_tiers_;
  const uint8_t* evict_null_ptr_ = nullptr;
  uint8_t evict_null_tier_ = 255u;
  const uint8_t* promo_sync_ptr_ = nullptr;
  uint8_t promo_sync_tier_ = 0u;
  int s3_small_cap_ = 0;
  int s3_main_cap_ = 0;
  int s3_ghost_cap_ = 0;
  int s3_cooldown_cfg_ = 4;
  int s3_cooldown_rem_ = 0;
  int s3_spec_rows_ = 1;
  std::vector<int32_t> slot_owner_;
  std::vector<int32_t> vram_slot_;
  std::vector<uint8_t> pinned_slot_;
  std::vector<uint8_t> s3_freq_;
  std::vector<uint8_t> s3_queue_;
  std::deque<int32_t> s3_small_q_;
  std::deque<int32_t> s3_main_q_;
  std::deque<int32_t> s3_ghost_q_;

  struct PromoJob {
    int cand_idx = -1;
    int vic_slot = -1;
  };
  cudaStream_t promo_stream_ = nullptr;
  cudaEvent_t promo_done_ev_ = nullptr;
  cudaEvent_t promo_compute_ev_ = nullptr;
  uint8_t* promo_stage_host_ = nullptr;
  uint8_t* promo_stage_dev_raw_ = nullptr;
  std::thread promo_thread_;
  std::mutex promo_mu_;
  std::condition_variable promo_cv_;
  std::condition_variable promo_done_cv_;
  std::deque<PromoJob> promo_q_;
  bool promo_stop_ = false;
  bool promo_inflight_ = false;
  bool promo_to_main_ = false;
  int promo_cand_idx_ = -1;
  int promo_vic_slot_ = -1;
  std::atomic<bool> promo_gpu_recorded_{false};
  std::atomic<int> promo_err_{0};

  // Double-buffered H2D staging slots (2 x max_slab_bytes_ host+device) + optional raw VTQ H2D buffer for GPU swizzle
  uint8_t* stage_host_[2] = {nullptr, nullptr};
  uint8_t* stage_dev_[2] = {nullptr, nullptr};
  uint8_t* stage_dev_raw_[2] = {nullptr, nullptr};
  cudaStream_t h2d_stream_ = nullptr;
  cudaEvent_t stage_ready_[2] = {nullptr, nullptr};
  cudaEvent_t stage_done_[2] = {nullptr, nullptr};
  cudaEvent_t stage_h2d_done_[2] = {nullptr, nullptr};
  bool stage_h2d_inflight_[2] = {false, false};
  bool stage_dev_inflight_[2] = {false, false};
  int stage_next_slot_ = 0;
  cudaEvent_t x_d2h_done_ = nullptr;
  cudaEvent_t y_h2d_done_ = nullptr;
  bool y_h2d_pending_ = false;

  // Pinned buffers for hybrid EPYC AVX2+FMA cold-expert execution (parallel with GPU hot experts)
  uint16_t* x_host_pin_ = nullptr;       // [max_cpu_m_, dim] FP16
  float* y_cold_pin_ = nullptr;          // [max_cpu_m_, dim] FP32
  float* y_cold_dev_ = nullptr;          // [max_cpu_m_, dim] FP32
  int max_cpu_m_ = 0;

  // Device scratch for batched expert execution
  float* scratch_inter_dev_ = nullptr;   // [max_tok_per_exp, moe_inter_dim]
  int32_t* tok_ids_dev_ = nullptr;
  int32_t* tok_slots_dev_ = nullptr;
  float* tok_weights_dev_ = nullptr;
  int32_t* tok_ids_pin_ = nullptr;
  int32_t* tok_slots_pin_ = nullptr;
  float* tok_weights_pin_ = nullptr;
  float* det_y_slots_dev_ = nullptr;     // [det_y_slots_cap_, dim] FP32 compacted deterministic prefill MoE slots
  size_t det_y_slots_cap_ = 0;
  int32_t* det_slot_to_row_dev_ = nullptr;  // [det_slot_to_row_cap_] maps canonical (m*topk+k) -> compact row or -1
  int32_t* det_slot_to_row_pin_ = nullptr;
  size_t det_slot_to_row_cap_ = 0;
  void* hot_tasks_dev_ = nullptr;        // HotExpertTask[max_hot_tasks_]
  void* hot_tasks_pin_ = nullptr;
  int max_hot_tasks_ = 0;
  int max_tok_pairs_ = 0;
  int max_scratch_toks_ = 0;

  struct DeferredGpuColdItem {
    int idx = 0;
    int tok_off = 0;
    int nt = 0;
    DType dt = DType::VTQ_T3;
  };
  std::vector<DeferredGpuColdItem> deferred_gpu_cold_;
  const __half* deferred_x_dev_ = nullptr;
  float* deferred_y_accum_dev_ = nullptr;
  double* deferred_d_imp_mid_dev_ = nullptr;
  cudaStream_t deferred_compute_stream_ = nullptr;
  int deferred_layer_M_ = 0;
  int deferred_topk_ = 0;
  bool deferred_use_det_slots_ = false;

  std::vector<uint64_t> expert_hits_;
  ExpertCacheStats stats_;
  cudaError_t last_err_ = cudaSuccess;
  std::string last_err_msg_;
};

// Runtime-controllable cold-only window tail-skip rank (0 = lossless off; 1..5 = skip cold RAM experts at rank >= R)
void set_runtime_tail_skip(int rank);
int get_runtime_tail_skip();
void set_runtime_tail_skip_renorm(int enabled);
bool get_runtime_tail_skip_renorm();

// Host CPU reference fallback for a single MXFP4/NVFP3/VTQ expert (used for unit verification)
void run_expert_cpu_f32(const float* x_row, float route_weight, const uint8_t* packed_slab,
                        DType dtype, float* y_accum_row, int dim, int inter_dim, float swiglu_limit);

}  // namespace vx::ds41
