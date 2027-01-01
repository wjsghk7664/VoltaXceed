// SPDX-License-Identifier: MIT
// Hy4.1-flash (`hy_v4_flash`) Multi-GPU TP+EP + 2-Tier GpuExpertPool Engine Orchestrator.
// Compiled as host C++ (no <<< >>> launches; calls vx::hy4::kern::* & Hy4DflyDrafter).
#include "hy4/hy4_engine.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <numeric>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <vector>

#include "core/ggml_types.h"
#include "hy4/hy4_kernels.cuh"
#include "plan/super_chunk_policy.h"
#include "quant/dequant.h"
#include "quant/vtq.h"

namespace vx::hy4 {
namespace {

uint16_t f32_to_f16_u16(float f) {
  return quant::fp32_to_fp16(f);
}

float f16_u16_to_f32(uint16_t h) {
  return quant::fp16_to_fp32(h);
}

void dense_linear(const DenseWeight& w, const __half* A, __half* C,
                  int M, int cc, cudaStream_t stream) {
  if (w.is_q4k) {
    kern::launch_linear_q4k(A, w.q4k, C, M, w.rows, w.cols, stream);
  } else {
    kern::launch_linear_q8p(A, w.q8_i8, w.q8_s, C, M, w.rows, w.cols, cc, stream);
  }
}

void dense_linear_prequant(const DenseWeight& w, const __half* A_fb, __half* C,
                           int M, int cc, cudaStream_t stream) {
  if (w.is_q4k) {
    kern::launch_linear_q4k(A_fb, w.q4k, C, M, w.rows, w.cols, stream);
  } else {
    kern::launch_linear_q8p_prequant(A_fb, w.q8_i8, w.q8_s, C, M, w.rows, w.cols, cc, stream);
  }
}

// Quantize a float row [cols] into planar Q8P_BLK32 (int8[cols], uint16_t[cols/32])
void quant_row_f32_to_q8p(const float* src, int cols, int8_t* dst_i8, uint16_t* dst_s16) {
  const int nb = cols / 32;
  for (int b = 0; b < nb; ++b) {
    const float* bp = src + b * 32;
    float amax = 0.0f;
    for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(bp[k]));
    const float sc = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    dst_s16[b] = f32_to_f16_u16(sc);
    int8_t* qi = dst_i8 + b * 32;
    for (int k = 0; k < 32; ++k) {
      int q = static_cast<int>(std::lrintf(bp[k] * inv));
      qi[k] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
  }
}

// Auto-discover DFly2.1 sidecar file near core GGUF
std::filesystem::path discover_dfly_path(const gguf::ModelFiles& mf, const Hy4EngineConfig& cfg) {
  namespace fs = std::filesystem;
  if (!cfg.dfly_path_override.empty() && fs::exists(cfg.dfly_path_override)) {
    return cfg.dfly_path_override;
  }
  if (mf.shards().empty()) return {};
  const fs::path core_dir = mf.shards()[0].path.parent_path();
  std::string fname = "VX-Hy4.1-flash-DFly21-Q8_0.gguf";
  if (const auto* v = mf.kv("hy_v4_flash.dfly.file")) {
    if (!v->as_string().empty()) fname = v->as_string();
  }
  const std::vector<fs::path> cands = {
      core_dir / fname,
      core_dir / "VX-Hy4.1-flash-DFly21-Q8_0.gguf",
      core_dir.parent_path() / "VX-Hy4.1-flash-Shared" / fname,
      core_dir.parent_path() / "VX-Hy4.1-flash-Shared" / "VX-Hy4.1-flash-DFly21-Q8_0.gguf",
  };
  for (const auto& p : cands) {
    std::error_code ec;
    if (fs::exists(p, ec)) return p;
  }
  return {};
}

void fetch_emb_trampoline(void* ctx, int32_t tok_id, __half* dst_f16) {
  static_cast<const Hy4Engine*>(ctx)->fetch_token_emb_f16(tok_id, dst_f16);
}

}  // namespace

void* RankCtx::gpu_alloc(size_t bytes) {
  if (bytes == 0) return nullptr;
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
  owned_allocs.push_back(p);
  return p;
}

Hy4Engine::~Hy4Engine() {
  unload();
}

void Hy4Engine::start_rank_workers() {
  stop_rank_workers();
  const int W = static_cast<int>(ranks_.size());
  if (W <= 1) return;
  rank_stop_.store(false, std::memory_order_relaxed);
  rank_gen_.store(0, std::memory_order_relaxed);
  rank_done_.store(0, std::memory_order_relaxed);
  rank_workers_.reserve(W - 1);
  for (int r = 1; r < W; ++r) {
    const int dev = ranks_[r]->device;
    rank_workers_.emplace_back([this, r, dev]() {
      (void)cudaSetDevice(dev);
      uint64_t my_gen = 0;
      for (;;) {
        uint64_t g = rank_gen_.load(std::memory_order_acquire);
        if (g == my_gen) {
          const auto t_idle0 = std::chrono::steady_clock::now();
          int spins = 0;
          while ((g = rank_gen_.load(std::memory_order_acquire)) == my_gen) {
            if (spins < 4096) {
#if defined(__x86_64__) || defined(_M_X64)
              _mm_pause();
#endif
              ++spins;
            } else {
              spins = 0;
              if (std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t_idle0)
                      .count() >= 50) {
                std::unique_lock<std::mutex> lk(rank_mu_);
                rank_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                rank_cv_.wait(lk, [&]() {
                  return rank_gen_.load(std::memory_order_seq_cst) != my_gen;
                });
                rank_sleeping_.fetch_sub(1, std::memory_order_relaxed);
                g = rank_gen_.load(std::memory_order_acquire);
                break;
              }
            }
          }
        }
        my_gen = g;
        if (rank_stop_.load(std::memory_order_acquire)) break;
        (*rank_fn_)(r);
        rank_done_.fetch_add(1, std::memory_order_release);
      }
    });
  }
}

void Hy4Engine::stop_rank_workers() {
  if (rank_workers_.empty()) return;
  {
    std::lock_guard<std::mutex> lk(rank_mu_);
    rank_stop_.store(true, std::memory_order_release);
    rank_gen_.fetch_add(1, std::memory_order_release);
  }
  rank_cv_.notify_all();
  for (auto& th : rank_workers_) {
    if (th.joinable()) th.join();
  }
  rank_workers_.clear();
  rank_stop_.store(false, std::memory_order_relaxed);
}

void Hy4Engine::run_parallel_ranks(const std::function<void(int)>& fn) {
  const int W = static_cast<int>(ranks_.size());
  if (W <= 0) return;
  if (W == 1 || rank_workers_.empty()) {
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      fn(r);
    }
    return;
  }
  rank_fn_ = &fn;
  rank_done_.store(0, std::memory_order_relaxed);
  rank_gen_.fetch_add(1, std::memory_order_seq_cst);
  if (rank_sleeping_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard<std::mutex> lk(rank_mu_);
    rank_cv_.notify_all();
  }
  cudaSetDevice(ranks_[0]->device);
  fn(0);
  int spins = 0;
  while (rank_done_.load(std::memory_order_acquire) < W - 1) {
    if (spins < 4000) {
#if defined(__x86_64__) || defined(_M_X64)
      _mm_pause();
#endif
      ++spins;
    } else {
      std::this_thread::yield();
    }
  }
  rank_fn_ = nullptr;
}

void Hy4Engine::destroy_graph_cache() {
  for (auto& kv : v100_graph_cache_) {
    for (size_t r = 0; r < kv.second.execs.size(); ++r) {
      if (kv.second.execs[r]) {
        if (r < ranks_.size() && ranks_[r]) (void)cudaSetDevice(ranks_[r]->device);
        (void)cudaGraphExecDestroy(kv.second.execs[r]);
        kv.second.execs[r] = nullptr;
      }
    }
  }
  v100_graph_cache_.clear();
}


void Hy4Engine::clear_graph_cache() {
  for (auto& kv : graph_cache_) {
    for (int r = 0; r < 2; ++r) {
      if (kv.second.exec[r]) {
        if (r < static_cast<int>(ranks_.size())) (void)cudaSetDevice(ranks_[r]->device);
        (void)cudaGraphExecDestroy(kv.second.exec[r]);
      }
    }
  }
  graph_cache_.clear();
}

void Hy4Engine::unload() {
  stop_rank_workers();
  clear_graph_cache();
  destroy_graph_cache();
  dfly_.unload();
  engram_.close_fds();
  engram_.initialized = false;
  for (auto& rk : ranks_) {
    if (!rk) continue;
    (void)cudaSetDevice(rk->device);
    if (rk->stream) {
      (void)cudaStreamSynchronize(rk->stream);
      (void)cudaStreamDestroy(rk->stream);
      rk->stream = nullptr;
    }
    if (rk->ev_ar) { (void)cudaEventDestroy(rk->ev_ar); rk->ev_ar = nullptr; }
    if (rk->ev_ar2) { (void)cudaEventDestroy(rk->ev_ar2); rk->ev_ar2 = nullptr; }
    if (rk->ev_fork) { (void)cudaEventDestroy(rk->ev_fork); rk->ev_fork = nullptr; }
    if (rk->ev_join) { (void)cudaEventDestroy(rk->ev_join); rk->ev_join = nullptr; }
    if (rk->ev_pre) { (void)cudaEventDestroy(rk->ev_pre); rk->ev_pre = nullptr; }
    if (rk->ev_ar_in) { (void)cudaEventDestroy(rk->ev_ar_in); rk->ev_ar_in = nullptr; }
    if (rk->ev_ar_rs) { (void)cudaEventDestroy(rk->ev_ar_rs); rk->ev_ar_rs = nullptr; }
    if (rk->ev_ar_ag) { (void)cudaEventDestroy(rk->ev_ar_ag); rk->ev_ar_ag = nullptr; }
    if (rk->ev_ar_bc) { (void)cudaEventDestroy(rk->ev_ar_bc); rk->ev_ar_bc = nullptr; }
    for (void* p : rk->owned_allocs) {
      if (p) (void)cudaFree(p);
    }
    rk->owned_allocs.clear();
  }
  ranks_.clear();
  for (int i = 0; i < 4; ++i) {
    if (h_eng_raw_pinned_[i]) {
      (void)cudaFreeHost(h_eng_raw_pinned_[i]);
      h_eng_raw_pinned_[i] = nullptr;
    }
  }
  if (h_eng_valid_pinned_) {
    (void)cudaFreeHost(h_eng_valid_pinned_);
    h_eng_valid_pinned_ = nullptr;
  }
  for (void* p : pinned_host_allocs_) {
    if (p) (void)cudaFreeHost(p);
  }
  pinned_host_allocs_.clear();
  h_emb_pin_ = nullptr;
  h_pos_pin_ = nullptr;
  h_eng_valid_pin_ = nullptr;
  h_eng_raw_4_pin_ = nullptr;
  h_flat_exp_toks_pin_ = nullptr;
  h_flat_exp_wts_pin_ = nullptr;
  h_moe_tasks_pin_ = nullptr;
  h_idx_meta_pin_ = nullptr;
  max_idx_groups_ = 0;
  first_dsa_layer_ = -1;
  sharded_lm_head_ok_ = false;
  p2p_all_ok_ = false;
  lamport_seq_f16_ = 0;
  lamport_seq_f32_ = 0;
  exp_slab_bytes_ = 0;
  exp_ggml_type_ = 0;
  exp_is_vtq_ = false;
  all_ranks_have_router_ = false;
  all_experts_vtq_resident_ = false;
  p2p_enabled_ = false;
  experts_.clear();
  cold_vtq_slabs_.clear();
  slot_last_h_t_dev_.clear();
  for (int i = 0; i < 5; ++i) verify_sel_groups_[i] = nullptr;
  loaded_ = false;
}

void* Hy4Engine::alloc_pinned(size_t bytes) {
  if (bytes == 0) return nullptr;
  void* p = nullptr;
  if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) return nullptr;
  pinned_host_allocs_.push_back(p);
  return p;
}

float* Hy4Engine::load_f32_slice(RankCtx& rk, const gguf::ModelFiles& mf, const std::string& name,
                                 size_t elem_offset, size_t elem_count, bool required, std::string* err_out) {
  const auto* t = mf.tensor(name);
  if (!t) {
    if (required && err_out) *err_out = "hy4: missing F32 tensor " + name;
    return nullptr;
  }
  const uint8_t* raw = mf.tensor_data(*t);
  const size_t total = static_cast<size_t>(t->n_elems);
  const size_t cnt = (elem_count == 0) ? (total - elem_offset) : elem_count;
  std::vector<float> buf(total);
  quant::dequant_row(t->type, raw, buf.data(), static_cast<int>(total));
  auto* dev = static_cast<float*>(rk.gpu_alloc(cnt * sizeof(float)));
  if (!dev) {
    if (err_out) *err_out = "hy4: OOM allocating " + name;
    return nullptr;
  }
  cudaMemcpy(dev, buf.data() + elem_offset, cnt * sizeof(float), cudaMemcpyHostToDevice);
  return dev;
}

bool Hy4Engine::load_dense_weight(RankCtx& rk, const gguf::ModelFiles& mf, const std::string& name,
                                  int row_start, int row_count, int col_start, int col_count,
                                  DenseWeight& dst, bool required, std::string* err_out, bool force_q8p) {
  const auto* t = mf.tensor(name);
  if (!t) {
    if (required && err_out) *err_out = "hy4: missing dense tensor " + name;
    return !required;
  }
  const int full_cols = static_cast<int>(t->shape[0]);
  int full_rows = 1;
  for (size_t i = 1; i < t->shape.size(); ++i) full_rows *= static_cast<int>(t->shape[i]);
  const int r0 = row_start;
  const int nr = (row_count > 0) ? row_count : (full_rows - r0);
  const int c0 = col_start;
  const int nc = (col_count > 0) ? col_count : (full_cols - c0);

  const uint8_t* raw = mf.tensor_data(*t);
  const auto gt = static_cast<GgmlType>(t->type);
  dst.rows = nr;
  dst.cols = nc;

  // Fast path 1: Native Q4_K when 256-col aligned (unless batched-head Q8P required)
  if (!force_q8p && gt == GgmlType::Q4_K && (c0 % 256) == 0 && (nc % 256) == 0) {
    dst.is_q4k = true;
    const size_t full_rb = static_cast<size_t>(full_cols / 256) * 144;
    const size_t slice_rb = static_cast<size_t>(nc / 256) * 144;
    const size_t col_off_b = static_cast<size_t>(c0 / 256) * 144;
    std::vector<uint8_t> buf(static_cast<size_t>(nr) * slice_rb);
    for (int r = 0; r < nr; ++r) {
      std::memcpy(buf.data() + static_cast<size_t>(r) * slice_rb,
                  raw + static_cast<size_t>(r0 + r) * full_rb + col_off_b, slice_rb);
    }
    dst.q4k = static_cast<uint8_t*>(rk.gpu_alloc(buf.size()));
    if (!dst.q4k) {
      if (err_out) *err_out = "hy4: OOM allocating Q4_K " + name;
      return false;
    }
    cudaMemcpy(dst.q4k, buf.data(), buf.size(), cudaMemcpyHostToDevice);
    return true;
  }

  // Fast path 2: Planar Q8P_BLK32 (directly unpacked from Q8_0 or converted from F32/F16/BF16/FITQ)
  dst.is_q4k = false;
  const int nblk = nc / 32;
  std::vector<int8_t> hi8(static_cast<size_t>(nr) * nc);
  std::vector<uint16_t> hs16(static_cast<size_t>(nr) * nblk);

  if (gt == GgmlType::Q8_0 && (c0 % 32) == 0 && (nc % 32) == 0) {
    const int full_nb = full_cols / 32;
    const int b0 = c0 / 32;
    for (int r = 0; r < nr; ++r) {
      const uint8_t* rptr = raw + static_cast<size_t>(r0 + r) * full_nb * 34;
      for (int b = 0; b < nblk; ++b) {
        const uint8_t* bp = rptr + static_cast<size_t>(b0 + b) * 34;
        uint16_t d = 0;
        std::memcpy(&d, bp, 2);
        hs16[static_cast<size_t>(r) * nblk + b] = d;
        std::memcpy(hi8.data() + (static_cast<size_t>(r) * nblk + b) * 32, bp + 2, 32);
      }
    }
  } else {
    const size_t full_rb = quant::row_bytes(t->type, full_cols);
    std::vector<float> tmp_row(full_cols);
    for (int r = 0; r < nr; ++r) {
      quant::dequant_row(t->type, raw + static_cast<size_t>(r0 + r) * full_rb, tmp_row.data(), full_cols);
      quant_row_f32_to_q8p(tmp_row.data() + c0, nc,
                           hi8.data() + static_cast<size_t>(r) * nc,
                           hs16.data() + static_cast<size_t>(r) * nblk);
    }
  }

  dst.q8_i8 = static_cast<int8_t*>(rk.gpu_alloc(hi8.size()));
  dst.q8_s = static_cast<__half*>(rk.gpu_alloc(hs16.size() * sizeof(__half)));
  if (!dst.q8_i8 || !dst.q8_s) {
    if (err_out) *err_out = "hy4: OOM allocating Q8P " + name;
    return false;
  }
  cudaMemcpy(dst.q8_i8, hi8.data(), hi8.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dst.q8_s, hs16.data(), hs16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
  return true;
}

bool Hy4Engine::load(const gguf::ModelFiles& mf,
                     const model::ModelBinding& mb,
                     const Hy4EngineConfig& cfg,
                     std::string* err_out) {
  unload();
  cfg_ = cfg;
  stats_ = Hy4EngineStats{};
  vocab_size_ = mb.hp.n_vocab > 0 ? mb.hp.n_vocab : Hy4Constants::kVocab;
  hidden_size_ = mb.hp.n_embd > 0 ? mb.hp.n_embd : Hy4Constants::kDim;
  n_layers_ = mb.hp.n_layer > 0 ? mb.hp.n_layer : Hy4Constants::kNumLayers;
  max_ctx_ = std::max(512, cfg.max_context);
  max_slots_ = std::max(1, cfg.max_slots);
  max_batch_ = (cfg.prefill_chunk > 0) ? std::max(16, std::min(cfg.prefill_chunk, 4096)) : 1024;
  swa_ring_cap_ = Hy4Constants::kSwaWindow;

  std::vector<int> devs = cfg.devices;
  if (devs.empty()) devs = {0};
  const int W = static_cast<int>(devs.size());

  // 1) Initialize per-GPU RankCtx
  ranks_.resize(W);
  for (int r = 0; r < W; ++r) {
    auto rk = std::make_unique<RankCtx>();
    rk->rank = r;
    rk->device = devs[r];
    if (cudaSetDevice(rk->device) != cudaSuccess) {
      if (err_out) *err_out = "hy4: cudaSetDevice failed";
      unload();
      return false;
    }
    cudaDeviceProp prop{};
    (void)cudaGetDeviceProperties(&prop, rk->device);
    rk->cc = prop.major * 10 + prop.minor;
    rk->gpu_name = prop.name;
    if (cudaStreamCreate(&rk->stream) != cudaSuccess) {
      if (err_out) *err_out = "hy4: cudaStreamCreate failed";
      unload();
      return false;
    }
    (void)cudaEventCreateWithFlags(&rk->ev_ar, cudaEventDisableTiming);
    (void)cudaEventCreateWithFlags(&rk->ev_ar2, cudaEventDisableTiming);
    (void)cudaEventCreateWithFlags(&rk->ev_fork, cudaEventDisableTiming);
    (void)cudaEventCreateWithFlags(&rk->ev_join, cudaEventDisableTiming);
    (void)cudaEventCreateWithFlags(&rk->ev_pre, cudaEventDisableTiming);
    kern::warmup_dev_scratch();
    rk->layers.resize(n_layers_);
    rk->layer_exp_pool.assign(n_layers_, nullptr);
    ranks_[r] = std::move(rk);
  }
  if (W > 1) {
    for (int r = 1; r < W; ++r) {
      if ((ranks_[r]->cc == 70) != (ranks_[0]->cc == 70)) {
        if (err_out) {
          *err_out = "hy4: mixed Volta (sm_70) and non-Volta multi-GPU configurations are not supported; select homogeneous --gpus";
        }
        unload();
        return false;
      }
    }
  }
  if (cfg.prefill_chunk <= 0) {
    size_t min_free_b = SIZE_MAX;
    size_t min_tot_b = SIZE_MAX;
    int min_sm = 64;
    int cc_maj = 8, cc_min = 0;
    bool integrated = false;
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      size_t fb = 0, tb = 0;
      if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
        if (fb < min_free_b) min_free_b = fb;
        if (tb < min_tot_b) min_tot_b = tb;
      }
      cudaDeviceProp rp{};
      if (cudaGetDeviceProperties(&rp, ranks_[r]->device) == cudaSuccess) {
        if (r == 0 || rp.multiProcessorCount < min_sm) min_sm = rp.multiProcessorCount;
        if (r == 0) {
          cc_maj = rp.major;
          cc_min = rp.minor;
          integrated = (rp.integrated != 0);
        }
      }
    }
    const uint64_t eff_free = (min_free_b == SIZE_MAX) ? 0ULL : static_cast<uint64_t>(min_free_b);
    const uint64_t eff_tot = (min_tot_b == SIZE_MAX) ? 0ULL : static_cast<uint64_t>(min_tot_b);
    const double min_free_gb = static_cast<double>(eff_free) / (1024.0 * 1024.0 * 1024.0);
    // Reserve model/KV headroom before sizing prefill activation workspace (~1.25 MiB/token across 4-stream iHC + MoE)
    const uint64_t model_kv_reserve = (W == 1) ? (60ULL << 30) : (34ULL << 30);
    vx::plan::SuperChunkPlanInput sc_in{};
    sc_in.cc_major = cc_maj;
    sc_in.cc_minor = cc_min;
    sc_in.sm_count = min_sm;
    sc_in.vram_total_bytes = eff_tot;
    sc_in.vram_free_bytes = eff_free;
    sc_in.integrated = integrated;
    sc_in.weight_bpw = 4.2;
    sc_in.n_experts = Hy4Constants::kNumExperts;
    sc_in.top_k = Hy4Constants::kTopK;
    sc_in.per_token_ws_bytes = 1280ULL * 1024ULL;
    sc_in.vram_reserve_bytes = model_kv_reserve;
    sc_in.free_vram_fraction = 0.65;
    sc_in.min_chunk = 1024;
    sc_in.max_chunk = std::min(max_ctx_, 4096);
    sc_in.align = 512;
    const auto sc_plan = vx::plan::plan_moe_super_chunk(sc_in);
    max_batch_ = std::clamp(sc_plan.chunk, 1024, std::min(max_ctx_, 4096));
    std::fprintf(stderr,
                 "[hy4] SuperChunk-Auto prefill_chunk=%d (M_ridge=%d, target=%d, vram_cap=%d, min_free=%.1f GiB across %d GPU(s))\n",
                 max_batch_, sc_plan.m_ridge, sc_plan.raw_target, sc_plan.c_vram_max, min_free_gb, W);
  }
  // Physical SWA ring holds the 512-token logical lookback window PLUS an entire
  // prefill/verify batch (up to max_batch_) without wraparound overwrite or CTA write races.
  swa_ring_cap_ = std::min(max_ctx_, Hy4Constants::kSwaWindow + max_batch_);
  {
    const char* s = std::getenv("VX_HY4_NO_GRAPH");
    cuda_graphs_enabled_ = !(s && std::atoi(s) != 0);
  }

  // Enable bidirectional CUDA P2P (NVLink / PCIe P2P) for zero-host-bounce GPU AllReduce
  p2p_enabled_ = (W > 1);
  if (W > 1) {
    for (int i = 0; i < W && p2p_enabled_; ++i) {
      cudaSetDevice(ranks_[i]->device);
      for (int j = 0; j < W; ++j) {
        if (i == j) continue;
        int can = 0;
        cudaDeviceCanAccessPeer(&can, ranks_[i]->device, ranks_[j]->device);
        if (!can) {
          p2p_enabled_ = false;
          break;
        }
        const cudaError_t pe = cudaDeviceEnablePeerAccess(ranks_[j]->device, 0);
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
          p2p_enabled_ = false;
          break;
        }
        (void)cudaGetLastError();
      }
    }
    if (p2p_enabled_) {
      std::fprintf(stderr, "[hy4] Enabled GPU-direct P2P/NVLink AllReduce across %d GPUs\n", W);
    }
  }

  p2p_all_ok_ = false;
  if (p2p_enabled_ && (ranks_[0]->cc == 70 || W > 2) && W <= kern::kHy4LamportMaxRanks) {
    const size_t lbytes = kern::hy4_lamport_plane_buf_bytes(W);
    bool l_ok = true;
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      ranks_[r]->lamport_f16 = static_cast<uint4*>(ranks_[r]->gpu_alloc(lbytes));
      ranks_[r]->lamport_f32 = static_cast<uint4*>(ranks_[r]->gpu_alloc(lbytes));
      if (!ranks_[r]->lamport_f16 || !ranks_[r]->lamport_f32) {
        l_ok = false;
        break;
      }
      peer_lamport_f16_.ptr[r] = ranks_[r]->lamport_f16;
      peer_lamport_f32_.ptr[r] = ranks_[r]->lamport_f32;
      kern::launch_hy4_lamport_init(ranks_[r]->lamport_f16, ranks_[r]->lamport_f32, W, ranks_[r]->stream);
    }
    if (l_ok) {
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaStreamSynchronize(ranks_[r]->stream);
      }
      const size_t dma_b = std::max(
          static_cast<size_t>(max_batch_) * hidden_size_ * sizeof(__half),
          static_cast<size_t>(max_batch_) * Hy4Constants::kMoeLatentDim * sizeof(float));
      bool dma_ok = true;
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        ranks_[r]->p2p_dma_bytes = dma_b;
        ranks_[r]->p2p_dma_buf[0] = static_cast<uint8_t*>(ranks_[r]->gpu_alloc(dma_b + 4096));
        ranks_[r]->p2p_dma_buf[1] = static_cast<uint8_t*>(ranks_[r]->gpu_alloc(dma_b + 4096));
        if (!ranks_[r]->p2p_dma_buf[0] || !ranks_[r]->p2p_dma_buf[1]) dma_ok = false;
        if (r < 2) {
          ranks_[r]->p2p_pcie_buf = static_cast<uint8_t*>(ranks_[r]->gpu_alloc(dma_b + 4096));
          if (!ranks_[r]->p2p_pcie_buf) dma_ok = false;
        }
        (void)cudaEventCreateWithFlags(&ranks_[r]->ev_ar_in, cudaEventDisableTiming);
        (void)cudaEventCreateWithFlags(&ranks_[r]->ev_ar_rs, cudaEventDisableTiming);
        (void)cudaEventCreateWithFlags(&ranks_[r]->ev_ar_ag, cudaEventDisableTiming);
        (void)cudaEventCreateWithFlags(&ranks_[r]->ev_ar_bc, cudaEventDisableTiming);
      }
      if (!dma_ok) {
        for (int r = 0; r < W; ++r) ranks_[r]->p2p_dma_bytes = 0;
      }
      p2p_all_ok_ = true;
    }
  }

  // 2) Host token_embd (0 VRAM!)
  const auto* t_emb = mf.tensor("token_embd.weight");
  if (!t_emb) {
    if (err_out) *err_out = "hy4: missing token_embd.weight";
    unload();
    return false;
  }
  tok_emb_type_ = t_emb->type;
  tok_emb_row_bytes_ = quant::row_bytes(tok_emb_type_, hidden_size_);
  {
    const size_t emb_bytes = static_cast<size_t>(vocab_size_) * tok_emb_row_bytes_;
    tok_emb_owned_.resize(emb_bytes);
    std::memcpy(tok_emb_owned_.data(), mf.tensor_data(*t_emb), emb_bytes);
    tok_emb_raw_ = tok_emb_owned_.data();
  }

  // 3) 0-VRAM Engram Host Runtime
  if (cfg.enable_engram) {
    std::string e_err;
    if (!engram_.init_from_gguf(mf, cfg.engram_path_override, max_slots_, &e_err)) {
      std::fprintf(stderr, "[hy4] Warning: Engram disabled (%s)\n", e_err.c_str());
    } else {
      std::fprintf(stderr, "[hy4] Engram ready (0 VRAM): %s\n", engram_.mode_summary().c_str());
    }
  }

  // 4) Load global output + dense per-layer weights across all TP ranks
  const int D = hidden_size_;
  for (int r = 0; r < W; ++r) {
    auto& rk = *ranks_[r];
    cudaSetDevice(rk.device);

    rk.hc_head_fn = load_f32_slice(rk, mf, "output_hc_fn.weight", 0, 0, true, err_out);
    rk.hc_head_base = load_f32_slice(rk, mf, "output_hc_base.weight", 0, 0, true, err_out);
    rk.hc_head_scale = load_f32_slice(rk, mf, "output_hc_scale.weight", 0, 0, true, err_out);
    rk.output_norm = load_f32_slice(rk, mf, "output_norm.weight", 0, 0, true, err_out);
    if (!rk.hc_head_fn || !rk.hc_head_base || !rk.hc_head_scale || !rk.output_norm) {
      unload();
      return false;
    }

    // Rank 0 holds FP16 (sm_70 HMMA.884 TC) or BF16 (sm_75+) output.weight [V, D] (708 MiB) + DFly2.1 reuse!
    if (r == 0) {
      const auto* t_out = mf.tensor("output.weight");
      if (!t_out) {
        if (err_out) *err_out = "hy4: missing output.weight";
        unload();
        return false;
      }
      const size_t n_el = static_cast<size_t>(vocab_size_) * D;
      if (rk.cc == 70) {
        rk.output_f16 = static_cast<__half*>(rk.gpu_alloc(n_el * sizeof(__half)));
        if (!rk.output_f16) {
          if (err_out) *err_out = "hy4: OOM allocating output.weight (FP16)";
          unload();
          return false;
        }
        std::vector<uint16_t> f16_all(n_el);
        if (static_cast<GgmlType>(t_out->type) == GgmlType::BF16) {
          const uint16_t* bf_src = reinterpret_cast<const uint16_t*>(mf.tensor_data(*t_out));
          for (size_t i = 0; i < n_el; ++i) {
            const uint32_t u = static_cast<uint32_t>(bf_src[i]) << 16;
            float fv = 0.0f;
            std::memcpy(&fv, &u, 4);
            f16_all[i] = f32_to_f16_u16(fv);
          }
        } else {
          const size_t rb = quant::row_bytes(t_out->type, D);
          const uint8_t* src = mf.tensor_data(*t_out);
          std::vector<float> frow(D);
          for (int v = 0; v < vocab_size_; ++v) {
            quant::dequant_row(t_out->type, src + static_cast<size_t>(v) * rb, frow.data(), D);
            for (int d = 0; d < D; ++d) {
              f16_all[static_cast<size_t>(v) * D + d] = f32_to_f16_u16(frow[d]);
            }
          }
        }
        cudaMemcpy(rk.output_f16, f16_all.data(), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice);
      } else {
        rk.output_bf16 = static_cast<uint16_t*>(rk.gpu_alloc(n_el * sizeof(uint16_t)));
        if (!rk.output_bf16) {
          if (err_out) *err_out = "hy4: OOM allocating output.weight";
          unload();
          return false;
        }
        if (static_cast<GgmlType>(t_out->type) == GgmlType::BF16) {
          cudaMemcpy(rk.output_bf16, mf.tensor_data(*t_out), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice);
        } else {
          const size_t rb = quant::row_bytes(t_out->type, D);
          const uint8_t* src = mf.tensor_data(*t_out);
          std::vector<float> frow(D);
          std::vector<uint16_t> bf_all(n_el);
          for (int v = 0; v < vocab_size_; ++v) {
            quant::dequant_row(t_out->type, src + static_cast<size_t>(v) * rb, frow.data(), D);
            for (int d = 0; d < D; ++d) {
              uint32_t u = 0;
              std::memcpy(&u, &frow[d], 4);
              bf_all[static_cast<size_t>(v) * D + d] = static_cast<uint16_t>(u >> 16);
            }
          }
          cudaMemcpy(rk.output_bf16, bf_all.data(), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice);
        }
      }
      rk.output_v_offset = 0;
      rk.output_v_rows = vocab_size_;
    } else if (r == 1 && W == 2 && p2p_enabled_ && ranks_[0]->output_bf16) {
      // TP-shard upper half [V/2 .. V-1] of BF16 lm_head onto GPU1 (2x faster greedy lm_head on 2x A100!)
      const int v_mid = vocab_size_ / 2;
      const int v_hi = vocab_size_ - v_mid;
      const size_t hi_bytes = static_cast<size_t>(v_hi) * D * sizeof(uint16_t);
      size_t fb = 0, tb = 0;
      cudaMemGetInfo(&fb, &tb);
      if (fb > hi_bytes + (4ull << 30)) {
        rk.output_bf16 = static_cast<uint16_t*>(rk.gpu_alloc(hi_bytes));
        if (rk.output_bf16) {
          if (cudaMemcpyPeer(rk.output_bf16, rk.device,
                             ranks_[0]->output_bf16 + static_cast<size_t>(v_mid) * D,
                             ranks_[0]->device, hi_bytes) == cudaSuccess) {
            rk.output_v_offset = v_mid;
            rk.output_v_rows = v_hi;
          } else {
            rk.output_bf16 = nullptr;
            (void)cudaGetLastError();
          }
        }
      }
    }

    for (int l = 0; l < n_layers_; ++l) {
      auto& lw = rk.layers[l];
      const std::string p = "blk." + std::to_string(l) + ".";
      lw.is_swa = !Hy4Constants::is_dsa_layer(l);
      lw.has_indexer = !lw.is_swa && (mf.tensor(p + "indexer.attn_q_b.weight") != nullptr);
      lw.has_engram = (Hy4Constants::engram_layer_index(l) >= 0) && (mf.tensor(p + "engram_kv.weight") != nullptr);
      lw.is_dense_mlp = (l == 0);

      const int total_h = lw.is_swa ? Hy4Constants::kSwaHeads : Hy4Constants::kDsaHeads;
      const int h_base = total_h / W;
      const int h_rem = total_h % W;
      lw.h_start = r * h_base + std::min(r, h_rem);
      lw.h_local = h_base + (r < h_rem ? 1 : 0);

      const int total_ff = lw.is_dense_mlp ? Hy4Constants::kDenseFf : Hy4Constants::kSharedFf;
      // Align TP FFN splits to 32-row multiples for clean Q8P/Q4_K col slicing!
      const int ff_chunks = total_ff / 32;
      const int fc_base = ff_chunks / W;
      const int fc_rem = ff_chunks % W;
      lw.ff_start = (r * fc_base + std::min(r, fc_rem)) * 32;
      lw.ff_local = (fc_base + (r < fc_rem ? 1 : 0)) * 32;

      bool ok = true;
      // iHC
      lw.hc_attn_fn = load_f32_slice(rk, mf, p + "hc_attn_fn.weight", 0, 0, true, err_out);
      lw.hc_attn_base = load_f32_slice(rk, mf, p + "hc_attn_base.weight", 0, 0, true, err_out);
      lw.hc_attn_scale = load_f32_slice(rk, mf, p + "hc_attn_scale.weight", 0, 0, true, err_out);
      lw.hc_ffn_fn = load_f32_slice(rk, mf, p + "hc_ffn_fn.weight", 0, 0, true, err_out);
      lw.hc_ffn_base = load_f32_slice(rk, mf, p + "hc_ffn_base.weight", 0, 0, true, err_out);
      lw.hc_ffn_scale = load_f32_slice(rk, mf, p + "hc_ffn_scale.weight", 0, 0, true, err_out);
      ok &= (lw.hc_attn_fn && lw.hc_attn_base && lw.hc_attn_scale &&
             lw.hc_ffn_fn && lw.hc_ffn_base && lw.hc_ffn_scale);

      // Engram GPU weights
      if (lw.has_engram) {
        lw.engram_lookup_norm = load_f32_slice(rk, mf, p + "engram_lookup_norm.weight", 0, 0, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "engram_kv.weight", 0, 0, 0, 0, lw.engram_kv, true, err_out);
        lw.engram_kv_b = load_f32_slice(rk, mf, p + "engram_kv_b.weight", 0, 0, true, err_out);
        lw.engram_gate = load_f32_slice(rk, mf, p + "engram_gate.weight", 0, 0, true, err_out);
        lw.engram_pre_gamma = load_f32_slice(rk, mf, p + "engram_pre_gamma.weight", 0, 0, true, err_out);
        lw.engram_hc_scale = load_f32_slice(rk, mf, p + "engram_hc_scale.weight", 0, 0, true, err_out);
        ok &= (lw.engram_lookup_norm && lw.engram_kv_b && lw.engram_gate && lw.engram_pre_gamma && lw.engram_hc_scale);
      }

      // Hybrid Gated-MLA
      lw.attn_norm = load_f32_slice(rk, mf, p + "attn_norm.weight", 0, 0, true, err_out);
      lw.attn_q_a_norm = load_f32_slice(rk, mf, p + "attn_q_a_norm.weight", 0, 0, true, err_out);
      lw.attn_kv_a_norm = load_f32_slice(rk, mf, p + "attn_kv_a_norm.weight", 0, 0, true, err_out);
      lw.attn_sinks = load_f32_slice(rk, mf, p + "attn_sinks.weight", lw.h_start, lw.h_local, true, err_out);
      lw.attn_post_norm = load_f32_slice(rk, mf, p + "post_attention_norm.weight", 0, 0, true, err_out);
      ok &= (lw.attn_norm && lw.attn_q_a_norm && lw.attn_kv_a_norm && lw.attn_sinks && lw.attn_post_norm);
      ok &= load_dense_weight(rk, mf, p + "attn_q_a.weight", 0, 0, 0, 0, lw.wq_a, true, err_out);
      ok &= load_dense_weight(rk, mf, p + "attn_q_b.weight", lw.h_start * 256, lw.h_local * 256, 0, 0, lw.wq_b, true, err_out);
      ok &= load_dense_weight(rk, mf, p + "attn_kv_a_mqa.weight", 0, 0, 0, 0, lw.wkv_a_mqa, true, err_out);
      ok &= load_dense_weight(rk, mf, p + "attn_k_b.weight", lw.h_start * 512, lw.h_local * 512, 0, 0, lw.wk_b, true, err_out, true);
      ok &= load_dense_weight(rk, mf, p + "attn_v_b.weight", lw.h_start * 256, lw.h_local * 256, 0, 0, lw.wv_b, true, err_out, true);
      ok &= load_dense_weight(rk, mf, p + "attn_gate.weight", lw.h_start * 256, lw.h_local * 256, 0, 0, lw.wqkv_gate, true, err_out);
      ok &= load_dense_weight(rk, mf, p + "attn_output.weight", 0, D, lw.h_start * 256, lw.h_local * 256, lw.wo, true, err_out);

      // Compressed DSA Indexer
      if (lw.has_indexer) {
        ok &= load_dense_weight(rk, mf, p + "indexer.attn_q_b.weight", 0, 0, 0, 0, lw.idx_q_b, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "indexer.attn_k.weight", 0, 0, 0, 0, lw.idx_k, true, err_out);
        lw.idx_k_norm = load_f32_slice(rk, mf, p + "indexer.k_norm.weight", 0, 0, true, err_out);
        lw.idx_proj = load_f32_slice(rk, mf, p + "indexer.proj.weight", 0, 0, true, err_out);
        lw.idx_comp_v = load_f32_slice(rk, mf, p + "indexer_compressor_value.weight", 0, 0, true, err_out);
        lw.idx_comp_g = load_f32_slice(rk, mf, p + "indexer_compressor_gate.weight", 0, 0, true, err_out);
        lw.idx_comp_ape = load_f32_slice(rk, mf, p + "indexer_compressor_ape.weight", 0, 0, true, err_out);
        lw.idx_comp_norm = load_f32_slice(rk, mf, p + "indexer_compressor_norm.weight", 0, 0, true, err_out);
        ok &= (lw.idx_k_norm && lw.idx_proj && lw.idx_comp_v && lw.idx_comp_g && lw.idx_comp_ape && lw.idx_comp_norm);
      }

      // FFN / LatentMoE
      lw.ffn_norm = load_f32_slice(rk, mf, p + "ffn_norm.weight", 0, 0, true, err_out);
      lw.ffn_post_norm = load_f32_slice(rk, mf, p + "post_ffw_norm.weight", 0, 0, false, err_out);
      if (!lw.ffn_post_norm) {
        lw.ffn_post_norm = load_f32_slice(rk, mf, p + "ffn_post_norm.weight", 0, 0, true, err_out);
      }
      ok &= (lw.ffn_norm && lw.ffn_post_norm);

      if (lw.is_dense_mlp) {
        ok &= load_dense_weight(rk, mf, p + "ffn_gate.weight", lw.ff_start, lw.ff_local, 0, 0, lw.dense_gate, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_up.weight", lw.ff_start, lw.ff_local, 0, 0, lw.dense_up, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_down.weight", 0, D, lw.ff_start, lw.ff_local, lw.dense_down, true, err_out);
      } else {
        lw.moe_router = load_f32_slice(rk, mf, p + "ffn_gate_inp.weight", 0, 0, true, err_out);
        lw.moe_bias = load_f32_slice(rk, mf, p + "exp_probs_b.bias", 0, 0, false, err_out);
        if (!lw.moe_bias) lw.moe_bias = load_f32_slice(rk, mf, p + "exp_probs_b.weight", 0, 0, false, err_out);
        if (!lw.moe_bias) lw.moe_bias = load_f32_slice(rk, mf, p + "ffn_exp_probs_b.bias", 0, 0, false, err_out);
        ok &= (lw.moe_router != nullptr);
        ok &= load_dense_weight(rk, mf, p + "ffn_routed_down.weight", 0, 0, 0, 0, lw.routed_down, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_routed_up.weight", 0, 0, 0, 0, lw.routed_up, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_gate_shexp.weight", lw.ff_start, lw.ff_local, 0, 0, lw.shexp_gate, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_up_shexp.weight", lw.ff_start, lw.ff_local, 0, 0, lw.shexp_up, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_down_shexp.weight", 0, D, lw.ff_start, lw.ff_local, lw.shexp_down, true, err_out);
      }
      if (!ok) {
        unload();
        return false;
      }
    }

    // 5) Allocate Per-Slot KV Caches + Compressed Indexer Caches + Scratch on this rank
    const int max_groups = (max_ctx_ + 3) / 4;
    rk.slot_kv.resize(max_slots_);
    for (int s = 0; s < max_slots_; ++s) {
      rk.slot_kv[s].resize(n_layers_);
      for (int l = 0; l < n_layers_; ++l) {
        auto& kv = rk.slot_kv[s][l];
        const bool is_swa = rk.layers[l].is_swa;
        const size_t cap = static_cast<size_t>(is_swa ? swa_ring_cap_ : max_ctx_);
        kv.kv_cache = static_cast<__half*>(rk.gpu_alloc(cap * Hy4Constants::kKvCacheDim * sizeof(__half)));
        if (!kv.kv_cache) {
          if (err_out) *err_out = "hy4: OOM allocating KV cache";
          unload();
          return false;
        }
        if (rk.layers[l].has_indexer) {
          kv.idx_iv_ring = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ctx_) * 128 * sizeof(float)));
          kv.idx_ig_ring = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ctx_) * 128 * sizeof(float)));
          kv.idx_pooled_k = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(max_groups) * 128 * sizeof(__half)));
          kv.last_sel_groups = static_cast<int32_t*>(rk.gpu_alloc(Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t)));
          if (!kv.idx_iv_ring || !kv.idx_ig_ring || !kv.idx_pooled_k || !kv.last_sel_groups) {
            if (err_out) *err_out = "hy4: OOM allocating indexer cache";
            unload();
            return false;
          }
        }
      }
    }

    const int M = max_batch_;
    const int Hmax = (Hy4Constants::kSwaHeads + W - 1) / W;
    const int FFmax = std::max((Hy4Constants::kDenseFf + W - 1) / W + 32, Hy4Constants::kSharedFf);
    bool scratch_alloc_ok = true;
    auto req_alloc = [&](size_t bytes) -> void* {
      void* p = rk.gpu_alloc(bytes);
      if (bytes > 0 && !p) scratch_alloc_ok = false;
      return p;
    };
    rk.sc_h4 = static_cast<float*>(req_alloc(static_cast<size_t>(M) * 4 * D * sizeof(float)));
    rk.sc_pre = static_cast<float*>(req_alloc(static_cast<size_t>(M) * 4 * sizeof(float)));
    rk.sc_post = static_cast<float*>(req_alloc(static_cast<size_t>(M) * 4 * sizeof(float)));
    rk.sc_emb = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_x = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_qr = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * 1024 * sizeof(__half)));
    rk.sc_q = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hmax * 256 * sizeof(__half)));
    rk.sc_q_nope = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hmax * 192 * sizeof(__half)));
    rk.sc_q_pe = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hmax * 64 * sizeof(__half)));
    rk.sc_q_abs = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hmax * 512 * sizeof(__half)));
    rk.sc_kv_raw = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * 576 * sizeof(__half)));
    rk.sc_kv = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * 576 * sizeof(__half)));
    rk.sc_o_lat = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hmax * 512 * sizeof(__half)));
    rk.sc_o = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hmax * 256 * sizeof(__half)));
    rk.sc_gate = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hmax * 256 * sizeof(__half)));
    rk.sc_sub = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_split_attn = static_cast<float*>(req_alloc(static_cast<size_t>(std::min(M, 8)) * Hmax * 8 * 514 * sizeof(float)));
    rk.sc_idx_q = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * 16 * 128 * sizeof(__half)));
    rk.sc_idx_k = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * 128 * sizeof(__half)));
    rk.sc_idx_w = static_cast<float*>(req_alloc(static_cast<size_t>(M) * 16 * sizeof(float)));
    rk.sc_idx_iv = static_cast<float*>(req_alloc(static_cast<size_t>(M) * 128 * sizeof(float)));
    rk.sc_idx_ig = static_cast<float*>(req_alloc(static_cast<size_t>(M) * 128 * sizeof(float)));
    rk.sc_idx_scores = static_cast<float*>(req_alloc(static_cast<size_t>(M) * max_groups * sizeof(float)));
    rk.sc_sel_groups = static_cast<int32_t*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t)));
    rk.sc_n_sel = static_cast<int32_t*>(req_alloc(static_cast<size_t>(M) * sizeof(int32_t)));
    max_idx_groups_ = max_groups;
    rk.sc_eng_raw = static_cast<float*>(req_alloc(static_cast<size_t>(M) * 1536 * sizeof(float)));
    rk.sc_eng_valid = static_cast<float*>(req_alloc(static_cast<size_t>(M) * sizeof(float)));
    rk.sc_eng_r = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * 1536 * sizeof(__half)));
    rk.sc_eng_kv = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * 5 * D * sizeof(__half)));
    rk.sc_ffn_g = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * FFmax * sizeof(__half)));
    rk.sc_ffn_u = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * FFmax * sizeof(__half)));
    rk.sc_router_logits = static_cast<float*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kNumExperts * sizeof(float)));
    rk.sc_topk_idx = static_cast<int32_t*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(int32_t)));
    rk.sc_topk_w = static_cast<float*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(float)));
    rk.sc_lat_in = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kMoeLatentDim * sizeof(__half)));
    rk.sc_lat_out = static_cast<float*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kMoeLatentDim * sizeof(float)));
    rk.sc_lat_out16 = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kMoeLatentDim * sizeof(__half)));
    rk.sc_exp_toks = static_cast<int32_t*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(int32_t)));
    rk.sc_exp_wts = static_cast<float*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(float)));
    rk.sc_shexp_out = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_final_h = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_pos = static_cast<int32_t*>(req_alloc(static_cast<size_t>(M) * sizeof(int32_t)));

    if (rk.cc == 70) {
      rk.sc_exp_mid = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kExpertFf * sizeof(__half)));
      rk.sc_ihc_part = static_cast<float*>(req_alloc(static_cast<size_t>(M) * 9 * 8 * sizeof(float)));
      rk.sc_eng_raw_4_flat = static_cast<float*>(req_alloc(static_cast<size_t>(4) * M * 1536 * sizeof(float)));
      rk.sc_moe_tasks = static_cast<kern::Hy4BatchedExpertTask*>(
          req_alloc(Hy4Constants::kNumExperts * sizeof(kern::Hy4BatchedExpertTask)));
      rk.sc_idx_meta = static_cast<int32_t*>(req_alloc(2 * sizeof(int32_t)));
      rk.sc_prefill_cnt = static_cast<int32_t*>(req_alloc(Hy4Constants::kNumExperts * sizeof(int32_t)));
      rk.sc_prefill_cur = static_cast<int32_t*>(req_alloc(Hy4Constants::kNumExperts * sizeof(int32_t)));
      rk.sc_moe_inter_cap = M * Hy4Constants::kTopK;
      rk.sc_moe_inter_f32 = static_cast<float*>(
          req_alloc(static_cast<size_t>(rk.sc_moe_inter_cap) * Hy4Constants::kExpertFf * sizeof(float)));
      if (rk.sc_moe_inter_f32) {
        cudaMemset(rk.sc_moe_inter_f32, 0, static_cast<size_t>(rk.sc_moe_inter_cap) * Hy4Constants::kExpertFf * sizeof(float));
      }
      const size_t act_b = kern::hy4_vtq_act128_bytes();
      const int nb_lat = Hy4Constants::kMoeLatentDim / 128;
      rk.moe_gpu_scr.d_x_vtq = req_alloc(16ULL * nb_lat * act_b);
      rk.moe_gpu_scr.d_mid_f16 = static_cast<__half*>(req_alloc(256ULL * Hy4Constants::kExpertFf * sizeof(__half)));
      rk.moe_gpu_scr.d_mid_vtq = req_alloc(256ULL * nb_lat * act_b);
      rk.moe_gpu_scr.d_n_active_e = static_cast<int32_t*>(req_alloc(sizeof(int32_t)));
      rk.moe_gpu_scr.d_total_pairs = static_cast<int32_t*>(req_alloc(sizeof(int32_t)));
      rk.moe_gpu_scr.d_active_local_e = static_cast<int32_t*>(req_alloc(256 * sizeof(int32_t)));
      rk.moe_gpu_scr.d_e_tok_off = static_cast<int32_t*>(req_alloc(256 * sizeof(int32_t)));
      rk.moe_gpu_scr.d_e_tok_cnt = static_cast<int32_t*>(req_alloc(256 * sizeof(int32_t)));
      rk.moe_gpu_scr.d_pair_tok = static_cast<int32_t*>(req_alloc(256 * sizeof(int32_t)));
      rk.moe_gpu_scr.d_pair_wt = static_cast<float*>(req_alloc(256 * sizeof(float)));
      rk.sc_argmax_val = static_cast<float*>(rk.gpu_alloc(16 * sizeof(float)));
      rk.sc_argmax_idx = static_cast<int32_t*>(rk.gpu_alloc(16 * sizeof(int32_t)));
      rk.h_argmax_val = static_cast<float*>(alloc_pinned(16 * sizeof(float)));
      rk.h_argmax_idx = static_cast<int32_t*>(alloc_pinned(16 * sizeof(int32_t)));
    } else {
      for (int ei = 0; ei < 4; ++ei) {
        rk.sc_eng_raw_4[ei] = static_cast<float*>(req_alloc(static_cast<size_t>(16) * 1536 * sizeof(float)));
      }
      rk.sc_exp_mid = static_cast<__half*>(req_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * Hy4Constants::kExpertFf * sizeof(__half)));
      const size_t act128_sz = kern::hy4_vtq_act128_sizeof();
      rk.sc_lat_act128 = req_alloc(static_cast<size_t>(M) * (Hy4Constants::kMoeLatentDim / 128) * act128_sz);
      rk.sc_mid_act128 = req_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * (Hy4Constants::kExpertFf / 128) * act128_sz);
      rk.sc_exp_counts = static_cast<int32_t*>(req_alloc(Hy4Constants::kNumExperts * sizeof(int32_t)));
      rk.sc_exp_offsets = static_cast<int32_t*>(req_alloc((Hy4Constants::kNumExperts + 1) * sizeof(int32_t)));
      rk.sc_tok_ids = static_cast<int32_t*>(req_alloc(static_cast<size_t>(M) * sizeof(int32_t)));
      if (W > 1) {
        rk.d_p2p_f16 = static_cast<__half*>(
            p2p_enabled_ ? req_alloc(static_cast<size_t>(M) * D * sizeof(__half))
                         : rk.gpu_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
        rk.d_p2p_f32 = static_cast<float*>(
            p2p_enabled_ ? req_alloc(static_cast<size_t>(M) * Hy4Constants::kMoeLatentDim * sizeof(float))
                         : rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kMoeLatentDim * sizeof(float)));
        if (W == 2) {
          const size_t ar2_slot_bytes = static_cast<size_t>(16) * static_cast<size_t>(D) * sizeof(float);
          rk.d_ar2_stage = rk.gpu_alloc(8 * ar2_slot_bytes);
          rk.d_ar2_flags = static_cast<uint32_t*>(rk.gpu_alloc(8 * sizeof(uint32_t)));
          rk.d_ar2_seq = static_cast<uint32_t*>(rk.gpu_alloc(16 * sizeof(uint32_t)));
          if (rk.d_ar2_stage) {
            kern::launch_nvlink_ar2_init_sentinel(rk.d_ar2_stage, 8 * ar2_slot_bytes, rk.stream);
            cudaStreamSynchronize(rk.stream);
          }
          if (rk.d_ar2_flags) cudaMemset(rk.d_ar2_flags, 0, 8 * sizeof(uint32_t));
          if (rk.d_ar2_seq) cudaMemset(rk.d_ar2_seq, 0, 16 * sizeof(uint32_t));
        }
      }
    }

    if (r == 0) {
      const int max_ver = std::max(16, cfg.max_rows);
      rk.sc_logits = static_cast<float*>(req_alloc(static_cast<size_t>(max_ver) * vocab_size_ * sizeof(float)));
      rk.sc_argmax_ids = static_cast<int32_t*>(req_alloc(static_cast<size_t>(max_ver) * sizeof(int32_t)));
      rk.sc_argmax_vals = static_cast<float*>(req_alloc(static_cast<size_t>(max_ver) * sizeof(float)));
      rk.sc_verify_pair = static_cast<int32_t*>(req_alloc(2 * sizeof(int32_t)));
      rk.sc_draft_toks = static_cast<int32_t*>(req_alloc(16 * sizeof(int32_t)));
      slot_last_h_t_dev_.assign(static_cast<size_t>(max_slots_), nullptr);
      for (int s = 0; s < max_slots_; ++s) {
        slot_last_h_t_dev_[static_cast<size_t>(s)] =
            static_cast<__half*>(req_alloc(static_cast<size_t>(D) * sizeof(__half)));
      }
      for (int i = 0; i < 5; ++i) {
        verify_sel_groups_[i] = static_cast<int32_t*>(
            req_alloc(static_cast<size_t>(max_ver) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t)));
      }
    } else if (r == 1 && rk.output_bf16 && rk.output_v_rows > 0) {
      const int max_ver = std::max(16, cfg.max_rows);
      rk.sc_logits = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ver) * rk.output_v_rows * sizeof(float)));
      rk.sc_argmax_ids = static_cast<int32_t*>(rk.gpu_alloc(static_cast<size_t>(max_ver) * sizeof(int32_t)));
      rk.sc_argmax_vals = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ver) * sizeof(float)));
      if (!rk.sc_logits || !rk.sc_argmax_ids || !rk.sc_argmax_vals) {
        rk.output_bf16 = nullptr;
        rk.output_v_rows = 0;
      }
    }
    if (!scratch_alloc_ok) {
      if (err_out) *err_out = "hy4: OOM allocating scratch buffers";
      unload();
      return false;
    }
  }

  // 6) Load optional DFly2.1 5-layer drafter on rank 0 BEFORE sizing remaining VRAM for experts!
  if (cfg.enable_dfly && cfg.dfly_draft_depth > 0) {
    const auto dfly_p = discover_dfly_path(mf, cfg);
    if (!dfly_p.empty()) {
      std::string derr;
      if (dfly_.load(dfly_p.string(), ranks_[0]->device, ranks_[0]->cc, &derr)) {
        std::fprintf(stderr, "[hy4] DFly2.1 loaded on GPU %d (schema v%d, block=%d, fuse012=%d, lc_rank=%d)\n",
                     ranks_[0]->device, dfly_.config().schema_version, dfly_.config().block_size,
                     dfly_.config().fuse012 ? 1 : 0, dfly_.config().logit_correction_rank);
      } else {
        std::fprintf(stderr, "[hy4] Warning: DFly2.1 load failed (%s); running raw target\n", derr.c_str());
      }
    }
  }

  // 7) 2-Tier Asymmetric Multi-GPU GpuExpertPool + Host RAM Cold Experts!
  const int n_moe_layers = n_layers_ - 1;
  const int E = Hy4Constants::kNumExperts;
  const int lat = Hy4Constants::kMoeLatentDim;
  const int eff = Hy4Constants::kExpertFf;
  experts_.assign(n_layers_, std::vector<ExpertPlacement>(E));

  // Probe expert type & per-expert VRAM slab size from layer 1
  const auto* t_g1 = mf.tensor("blk.1.ffn_gate_exps.weight");
  if (!t_g1) {
    if (err_out) *err_out = "hy4: missing blk.1.ffn_gate_exps.weight";
    unload();
    return false;
  }
  const uint32_t exp_type = t_g1->type;
  const bool is_vtq_exp = quant::vtq::is_vtq(static_cast<int>(exp_type));
  const bool is_q4k_exp = (static_cast<GgmlType>(exp_type) == GgmlType::Q4_K);
  size_t mat_bytes_gpu = 0;
  size_t q8_i8_mat = 0, q8_s_mat = 0;
  if (is_vtq_exp) {
    const int tb = quant::vtq::tile_bytes(static_cast<int>(exp_type));
    mat_bytes_gpu = static_cast<size_t>(eff / 8) * static_cast<size_t>(lat / 128) * tb;
  } else if (is_q4k_exp) {
    mat_bytes_gpu = static_cast<size_t>(eff) * static_cast<size_t>(lat / 256) * 144;
  } else {
    q8_i8_mat = static_cast<size_t>(eff) * lat;
    q8_s_mat = static_cast<size_t>(eff) * (lat / 32) * sizeof(__half);
    mat_bytes_gpu = q8_i8_mat + q8_s_mat;
  }
  const size_t exp_slab_bytes = 3 * mat_bytes_gpu;

  // Query real free VRAM on EACH GPU to assign asymmetric expert quotas!
  std::vector<int> per_rank_per_layer(W, 0);
  const size_t margin_b = static_cast<size_t>(std::max(0.3, cfg.vram_margin_gb) * 1024.0 * 1024.0 * 1024.0);
  std::vector<size_t> rank_budget(W, 0);
  size_t total_budget = 0;
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    rank_budget[r] = (free_b > margin_b) ? (free_b - margin_b) : 0;
    total_budget += rank_budget[r];
  }
  if (cfg.expert_vram_gb >= 0.0) {
    const size_t cap = static_cast<size_t>(cfg.expert_vram_gb * 1024.0 * 1024.0 * 1024.0);
    if (cap < total_budget && total_budget > 0) {
      for (int r = 0; r < W; ++r) {
        rank_budget[r] = static_cast<size_t>((static_cast<double>(rank_budget[r]) / total_budget) * cap);
      }
    }
  }
  exp_slab_bytes_ = exp_slab_bytes;
  exp_ggml_type_ = exp_type;
  exp_is_vtq_ = is_vtq_exp;
  std::vector<int> cap_per_layer(W, 0);
  int total_cap = 0;
  int sum_per_layer = 0;
  if (ranks_[0]->cc == 70) {
    // V100: reserve ~300 MiB on non-zero ranks for sharded lm_head + cuBLAS scratch when full-VRAM fits
    for (int r = 0; r < W; ++r) {
      const size_t lm_res = (W > 1 && r > 0) ? (300ULL * 1024 * 1024) : 0ULL;
      const size_t eff_b = (rank_budget[r] > lm_res) ? (rank_budget[r] - lm_res) : rank_budget[r];
      const int tot_e = (exp_slab_bytes > 0) ? static_cast<int>(eff_b / exp_slab_bytes) : 0;
      cap_per_layer[r] = tot_e / std::max(1, n_moe_layers);
      total_cap += cap_per_layer[r];
    }
    if (total_cap >= E) {
      int rem = E;
      while (rem > 0) {
        bool progressed = false;
        for (int r = 0; r < W && rem > 0; ++r) {
          if (per_rank_per_layer[r] < cap_per_layer[r]) {
            ++per_rank_per_layer[r];
            ++sum_per_layer;
            --rem;
            progressed = true;
          }
        }
        if (!progressed) break;
      }
    } else {
      for (int r = 0; r < W; ++r) {
        const int tot_e = (exp_slab_bytes > 0) ? static_cast<int>(rank_budget[r] / exp_slab_bytes) : 0;
        per_rank_per_layer[r] = std::min(E - sum_per_layer, tot_e / std::max(1, n_moe_layers));
        sum_per_layer += per_rank_per_layer[r];
      }
    }
  } else {
    // Distribute E experts proportionally across all GPUs by free VRAM capacity (50/50 on 2x A100!).
    for (int r = 0; r < W; ++r) {
      const int tot_e = (exp_slab_bytes > 0) ? static_cast<int>(rank_budget[r] / exp_slab_bytes) : 0;
      cap_per_layer[r] = tot_e / std::max(1, n_moe_layers);
      total_cap += cap_per_layer[r];
    }
    const int target_e = std::min(E, total_cap);
    if (total_cap > 0 && target_e > 0) {
      for (int r = 0; r < W; ++r) {
        const int share = static_cast<int>((static_cast<int64_t>(target_e) * cap_per_layer[r]) / total_cap);
        per_rank_per_layer[r] = std::min(cap_per_layer[r], share);
        sum_per_layer += per_rank_per_layer[r];
      }
      while (sum_per_layer < target_e) {
        bool added = false;
        for (int r = 0; r < W && sum_per_layer < target_e; ++r) {
          if (per_rank_per_layer[r] < cap_per_layer[r]) {
            ++per_rank_per_layer[r];
            ++sum_per_layer;
            added = true;
          }
        }
        if (!added) break;
      }
    }
  }
  {
    int e_off = 0;
    for (int r = 0; r < W; ++r) {
      ranks_[r]->exp_begin = e_off;
      e_off += per_rank_per_layer[r];
      ranks_[r]->exp_end = e_off;
    }
  }
  if (W > 1) {
    std::fprintf(stderr, "[hy4] Proportional expert split per layer (%d/%d VRAM):", sum_per_layer, E);
    for (int r = 0; r < W; ++r) std::fprintf(stderr, " r%d=%d", r, per_rank_per_layer[r]);
    std::fprintf(stderr, "\n");
  }

  const bool pack_cold_vtq = is_vtq_exp && ([]() {
    const char* s = std::getenv("VX_HY4_COLD_DIRECT_MMAP");
    return !(s && std::atoi(s) != 0);
  }());

  static_assert(Hy4Constants::kExpertFf == Hy4Constants::kMoeLatentDim,
                "Hy4 routed expert gate/up/down matrices must have matching dimensions");
  const size_t src_row_b = quant::row_bytes(exp_type, lat);
  const size_t src_mat_b = static_cast<size_t>(eff) * src_row_b;
  const size_t need_exp_bytes = static_cast<size_t>(E) * src_mat_b;
  std::vector<int> rank_e0(W, 0);
  {
    int acc_e = 0;
    for (int r = 0; r < W; ++r) {
      rank_e0[r] = acc_e;
      acc_e += per_rank_per_layer[r];
    }
  }
  const int n_pack_threads = std::min(32, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
  std::vector<uint8_t> layer_vtq_pack(is_vtq_exp ? static_cast<size_t>(sum_per_layer) * exp_slab_bytes : 0);
  std::vector<uint8_t> tmp_slab(is_q4k_exp ? exp_slab_bytes : 0);
  std::vector<int8_t> tmp_q8_i8(!is_vtq_exp && !is_q4k_exp ? 3 * q8_i8_mat : 0);
  std::vector<uint16_t> tmp_q8_s(!is_vtq_exp && !is_q4k_exp ? 3 * (q8_s_mat / 2) : 0);
  std::vector<float> tmp_f32(!is_vtq_exp && !is_q4k_exp ? lat : 0);

  for (int l = 1; l < n_layers_; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const auto* tg = mf.tensor(p + "ffn_gate_exps.weight");
    const auto* tu = mf.tensor(p + "ffn_up_exps.weight");
    const auto* td = mf.tensor(p + "ffn_down_exps.weight");
    if (!tg || !tu || !td) {
      if (err_out) *err_out = "hy4: missing routed expert tensors at layer " + std::to_string(l);
      unload();
      return false;
    }
    if (tg->type != exp_type || tu->type != exp_type || td->type != exp_type) {
      if (err_out) {
        *err_out = "hy4: mixed routed expert types at layer " + std::to_string(l) +
                   " are not supported (gate/up/down must share one uniform type)";
      }
      unload();
      return false;
    }
    if (tg->nbytes < need_exp_bytes || tu->nbytes < need_exp_bytes || td->nbytes < need_exp_bytes) {
      if (err_out) {
        *err_out = "hy4: routed expert tensor byte size smaller than expected at layer " + std::to_string(l);
      }
      unload();
      return false;
    }
    const uint8_t* raw_g = mf.tensor_data(*tg);
    const uint8_t* raw_u = mf.tensor_data(*tu);
    const uint8_t* raw_d = mf.tensor_data(*td);
    if (!raw_g || !raw_u || !raw_d) {
      if (err_out) *err_out = "hy4: missing routed expert tensor data at layer " + std::to_string(l);
      unload();
      return false;
    }

    // Allocate one contiguous GPU expert pool per rank for layer l
    std::vector<uint8_t*> rank_pool_slab(W, nullptr);
    std::vector<int8_t*> rank_pool_i8(W, nullptr);
    std::vector<__half*> rank_pool_s(W, nullptr);
    for (int r = 0; r < W; ++r) {
      const int cnt = per_rank_per_layer[r];
      if (cnt <= 0) continue;
      cudaSetDevice(ranks_[r]->device);
      if (is_vtq_exp || is_q4k_exp) {
        rank_pool_slab[r] = static_cast<uint8_t*>(ranks_[r]->gpu_alloc(static_cast<size_t>(cnt) * exp_slab_bytes));
        ranks_[r]->layer_exp_pool[l] = rank_pool_slab[r];
        ranks_[r]->layers[l].exp_slab_base = rank_pool_slab[r];
        ranks_[r]->layers[l].exp_e0 = rank_e0[r];
        ranks_[r]->layers[l].exp_cnt = cnt;
        ranks_[r]->layers[l].exp_slab_bytes = exp_slab_bytes;
        ranks_[r]->layers[l].exp_type = exp_type;
      } else {
        rank_pool_i8[r] = static_cast<int8_t*>(ranks_[r]->gpu_alloc(static_cast<size_t>(cnt) * 3 * q8_i8_mat));
        rank_pool_s[r] = static_cast<__half*>(ranks_[r]->gpu_alloc(static_cast<size_t>(cnt) * 3 * q8_s_mat));
        if (!rank_pool_i8[r] || !rank_pool_s[r]) {
          rank_pool_i8[r] = nullptr;
          rank_pool_s[r] = nullptr;
        }
      }
    }

    if (is_vtq_exp && sum_per_layer > 0) {
      // Multi-threaded parallel VTQ packing + single bulk H2D per rank (6x faster model load!)
      const int n_thr = std::min(n_pack_threads, sum_per_layer);
      std::vector<std::thread> workers;
      workers.reserve(n_thr);
      for (int t = 0; t < n_thr; ++t) {
        const int eb = (t * sum_per_layer) / n_thr;
        const int ee = ((t + 1) * sum_per_layer) / n_thr;
        workers.emplace_back([&, eb, ee]() {
          for (int e = eb; e < ee; ++e) {
            uint8_t* dst = layer_vtq_pack.data() + static_cast<size_t>(e) * exp_slab_bytes;
            const uint8_t* eg = raw_g + static_cast<size_t>(e) * src_mat_b;
            const uint8_t* eu = raw_u + static_cast<size_t>(e) * src_mat_b;
            const uint8_t* ed = raw_d + static_cast<size_t>(e) * src_mat_b;
            quant::vtq::pack_vtq_matrix_qp(static_cast<int>(exp_type), eg, src_row_b, dst, eff, lat / 128);
            quant::vtq::pack_vtq_matrix_qp(static_cast<int>(exp_type), eu, src_row_b, dst + mat_bytes_gpu, eff, lat / 128);
            quant::vtq::pack_vtq_matrix_qp(static_cast<int>(exp_type), ed, src_row_b, dst + 2 * mat_bytes_gpu, eff, lat / 128);
          }
        });
      }
      for (auto& th : workers) th.join();

      for (int r = 0; r < W; ++r) {
        const int cnt = per_rank_per_layer[r];
        if (cnt <= 0 || !rank_pool_slab[r]) continue;
        cudaSetDevice(ranks_[r]->device);
        cudaMemcpy(rank_pool_slab[r],
                   layer_vtq_pack.data() + static_cast<size_t>(rank_e0[r]) * exp_slab_bytes,
                   static_cast<size_t>(cnt) * exp_slab_bytes,
                   cudaMemcpyHostToDevice);
      }
    }

    int cur_r = 0;
    int cur_slot = 0;
    while (cur_r < W && per_rank_per_layer[cur_r] == 0) ++cur_r;

    for (int e = 0; e < E; ++e) {
      auto& ep = experts_[l][e];
      ep.ggml_type = exp_type;
      const uint8_t* eg = raw_g + static_cast<size_t>(e) * src_mat_b;
      const uint8_t* eu = raw_u + static_cast<size_t>(e) * src_mat_b;
      const uint8_t* ed = raw_d + static_cast<size_t>(e) * src_mat_b;
      ep.host_gate = eg;
      ep.host_up = eu;
      ep.host_down = ed;
      ++stats_.total_experts;

      if (cur_r < W && (rank_pool_slab[cur_r] || (rank_pool_i8[cur_r] && rank_pool_s[cur_r]))) {
        ep.owner_rank = cur_r;
        if (is_vtq_exp) {
          ep.gpu_slab = rank_pool_slab[cur_r] + static_cast<size_t>(cur_slot) * exp_slab_bytes;
        } else if (is_q4k_exp) {
          cudaSetDevice(ranks_[cur_r]->device);
          std::memcpy(tmp_slab.data(), eg, mat_bytes_gpu);
          std::memcpy(tmp_slab.data() + mat_bytes_gpu, eu, mat_bytes_gpu);
          std::memcpy(tmp_slab.data() + 2 * mat_bytes_gpu, ed, mat_bytes_gpu);
          ep.gpu_slab = rank_pool_slab[cur_r] + static_cast<size_t>(cur_slot) * exp_slab_bytes;
          cudaMemcpy(ep.gpu_slab, tmp_slab.data(), exp_slab_bytes, cudaMemcpyHostToDevice);
        } else {
          cudaSetDevice(ranks_[cur_r]->device);
          const uint8_t* mats[3] = {eg, eu, ed};
          for (int k = 0; k < 3; ++k) {
            for (int r = 0; r < eff; ++r) {
              quant::dequant_row(exp_type, mats[k] + static_cast<size_t>(r) * src_row_b, tmp_f32.data(), lat);
              quant_row_f32_to_q8p(tmp_f32.data(), lat,
                                   tmp_q8_i8.data() + k * q8_i8_mat + static_cast<size_t>(r) * lat,
                                   tmp_q8_s.data() + k * (q8_s_mat / 2) + static_cast<size_t>(r) * (lat / 32));
            }
          }
          ep.gpu_q8_i8 = rank_pool_i8[cur_r] + static_cast<size_t>(cur_slot) * 3 * q8_i8_mat;
          ep.gpu_q8_s = rank_pool_s[cur_r] + static_cast<size_t>(cur_slot) * 3 * (q8_s_mat / sizeof(__half));
          cudaMemcpy(ep.gpu_q8_i8, tmp_q8_i8.data(), tmp_q8_i8.size(), cudaMemcpyHostToDevice);
          cudaMemcpy(ep.gpu_q8_s, tmp_q8_s.data(), tmp_q8_s.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        }
        ++stats_.gpu_hot_experts;
        if (++cur_slot >= per_rank_per_layer[cur_r]) {
          ++cur_r;
          cur_slot = 0;
          while (cur_r < W && per_rank_per_layer[cur_r] == 0) ++cur_r;
        }
      } else {
        ep.owner_rank = -1;
        if (pack_cold_vtq) {
          // ds41::run_cold_experts_mixed_vtq_cpu_avx2 consumes CANONICAL row-major VTQ [W1, W3, W2]!
          std::vector<uint8_t> slab(3 * src_mat_b);
          std::memcpy(slab.data(), eg, src_mat_b);
          std::memcpy(slab.data() + src_mat_b, eu, src_mat_b);
          std::memcpy(slab.data() + 2 * src_mat_b, ed, src_mat_b);
          cold_vtq_slabs_.push_back(std::move(slab));
          ep.gpu_slab = cold_vtq_slabs_.back().data();  // canonical host VTQ slab when owner_rank == -1!
        }
        ++stats_.cpu_cold_experts;
      }
    }
  }
  all_experts_vtq_resident_ = is_vtq_exp && (stats_.cpu_cold_experts == 0) && (stats_.gpu_hot_experts == stats_.total_experts);

  // Every rank already loaded moe_router/moe_bias in Step 4 -> zero duplicate VRAM allocation!
  all_ranks_have_router_ = true;
  for (int r = 0; r < W && all_ranks_have_router_; ++r) {
    for (int l = 1; l < n_layers_; ++l) {
      if (!ranks_[r]->layers[l].moe_router) { all_ranks_have_router_ = false; break; }
    }
  }

  first_dsa_layer_ = -1;
  for (int l = 0; l < n_layers_; ++l) {
    if (ranks_[0]->layers[l].has_indexer) { first_dsa_layer_ = l; break; }
  }

  // Multi-GPU TP-Sharded FP16 lm_head on sm_70 (preserving rank 0 full output_f16 for DFly2.1!)
  sharded_lm_head_ok_ = false;
  if (W > 1 && stats_.cpu_cold_experts == 0 && ranks_[0]->output_f16 != nullptr && (vocab_size_ % 8) == 0) {
    const int n_blk8 = vocab_size_ / 8;
    const int base_b8 = n_blk8 / W;
    const int rem_b8 = n_blk8 % W;
    const int max_ver = std::max(16, cfg.max_rows);
    bool s_ok = true;
    int v_off = 0;
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const int my_v = (base_b8 + (r < rem_b8 ? 1 : 0)) * 8;
      rk.v_begin = v_off;
      rk.v_local = my_v;
      v_off += my_v;
      if (r == 0) {
        rk.output_shard_f16 = rk.output_f16;
        rk.sc_logits_shard = rk.sc_logits;
      } else {
        cudaSetDevice(rk.device);
        size_t free_b = 0, tot_b = 0;
        const size_t w_bytes = static_cast<size_t>(my_v) * D * sizeof(__half);
        const size_t l_bytes = static_cast<size_t>(max_ver) * my_v * sizeof(float);
        if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < w_bytes + l_bytes + (256ULL << 20)) {
          s_ok = false;
          break;
        }
        rk.output_shard_f16 = static_cast<__half*>(rk.gpu_alloc(w_bytes));
        rk.sc_logits_shard = static_cast<float*>(rk.gpu_alloc(l_bytes));
        if (!rk.output_shard_f16 || !rk.sc_logits_shard) {
          s_ok = false;
          break;
        }
        const cudaError_t cerr = cudaMemcpyPeer(
            rk.output_shard_f16, rk.device,
            ranks_[0]->output_f16 + static_cast<size_t>(rk.v_begin) * D, ranks_[0]->device,
            w_bytes);
        if (cerr != cudaSuccess) {
          s_ok = false;
          break;
        }
      }
    }
    sharded_lm_head_ok_ = s_ok && (v_off == vocab_size_);
  }

  // Optional GPU-resident FP16 token_embd table (~708 MiB/GPU) on sm_80+ when >= 2.5 GiB VRAM remains free!
  {
    bool all_have_headroom = (ranks_[0]->cc >= 80);
    const size_t emb_bytes = static_cast<size_t>(vocab_size_) * D * sizeof(__half);
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      size_t free_b = 0, tot_b = 0;
      cudaMemGetInfo(&free_b, &tot_b);
      if (free_b < emb_bytes + (2ull << 30)) {
        all_have_headroom = false;
        break;
      }
    }
    if (all_have_headroom) {
      std::vector<uint16_t> h_emb_all(static_cast<size_t>(vocab_size_) * D);
      const int n_thr = std::min(32, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
      std::vector<std::thread> workers;
      workers.reserve(n_thr);
      for (int t = 0; t < n_thr; ++t) {
        const int vb = (t * vocab_size_) / n_thr;
        const int ve = ((t + 1) * vocab_size_) / n_thr;
        workers.emplace_back([&, vb, ve]() {
          std::vector<float> frow(D);
          for (int v = vb; v < ve; ++v) {
            quant::dequant_row(tok_emb_type_, tok_emb_raw_ + static_cast<size_t>(v) * tok_emb_row_bytes_, frow.data(), D);
            uint16_t* dst = h_emb_all.data() + static_cast<size_t>(v) * D;
            for (int d = 0; d < D; ++d) dst[d] = f32_to_f16_u16(frow[d]);
          }
        });
      }
      for (auto& th : workers) th.join();
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        ranks_[r]->tok_emb_f16 = static_cast<__half*>(ranks_[r]->gpu_alloc(emb_bytes));
        if (ranks_[r]->tok_emb_f16) {
          cudaMemcpy(ranks_[r]->tok_emb_f16, h_emb_all.data(), emb_bytes, cudaMemcpyHostToDevice);
        }
      }
      std::fprintf(stderr, "[hy4] GPU-resident FP16 tok_emb loaded (%.0f MiB/GPU)\n",
                   static_cast<double>(emb_bytes) / (1024.0 * 1024.0));
    }
  }

  // Pinned host staging buffers for zero-stall overlapped Engram H2D
  if (engram_.initialized) {
    for (int i = 0; i < 4; ++i) {
      (void)cudaHostAlloc(&h_eng_raw_pinned_[i],
                          static_cast<size_t>(max_batch_) * Hy4Constants::kEngramRowDim * sizeof(float),
                          cudaHostAllocDefault);
    }
    (void)cudaHostAlloc(&h_eng_valid_pinned_, static_cast<size_t>(max_batch_) * sizeof(float), cudaHostAllocDefault);
  }

  // Host staging buffers
  h_allreduce_buf_.resize(static_cast<size_t>(max_batch_) * D * W);
  h_ar_f16_.resize(static_cast<size_t>(max_batch_) * D * W);
  h_pos_.resize(static_cast<size_t>(max_batch_));
  h_emb_stage_.resize(static_cast<size_t>(max_batch_) * D);
  h_topk_idx_.resize(static_cast<size_t>(max_batch_) * Hy4Constants::kTopK);
  h_topk_w_.resize(static_cast<size_t>(max_batch_) * Hy4Constants::kTopK);
  h_lat_in_.resize(static_cast<size_t>(max_batch_) * lat);
  h_lat_in16_.resize(static_cast<size_t>(max_batch_) * lat);
  h_lat_cold_out_.resize(static_cast<size_t>(max_batch_) * lat);
  h_eng_ids_.resize(static_cast<size_t>(4) * max_batch_ * Hy4Constants::kEngramHashCols);
  h_eng_raw_.resize(static_cast<size_t>(max_batch_) * Hy4Constants::kEngramRowDim);
  h_eng_valid_.resize(static_cast<size_t>(max_batch_));
  h_flat_exp_toks_.resize(static_cast<size_t>(W) * max_batch_ * Hy4Constants::kTopK);
  h_flat_exp_wts_.resize(static_cast<size_t>(W) * max_batch_ * Hy4Constants::kTopK);

  if (ranks_[0]->cc == 70) {
    h_emb_pin_ = static_cast<__half*>(alloc_pinned(static_cast<size_t>(max_batch_) * D * sizeof(__half)));
    h_pos_pin_ = static_cast<int32_t*>(alloc_pinned(static_cast<size_t>(max_batch_) * sizeof(int32_t)));
    h_eng_valid_pin_ = static_cast<float*>(alloc_pinned(static_cast<size_t>(max_batch_) * sizeof(float)));
    h_eng_raw_4_pin_ = static_cast<float*>(alloc_pinned(static_cast<size_t>(4) * max_batch_ * Hy4Constants::kEngramRowDim * sizeof(float)));
    h_flat_exp_toks_pin_ = static_cast<int32_t*>(alloc_pinned(static_cast<size_t>(W) * max_batch_ * Hy4Constants::kTopK * sizeof(int32_t)));
    h_flat_exp_wts_pin_ = static_cast<float*>(alloc_pinned(static_cast<size_t>(W) * max_batch_ * Hy4Constants::kTopK * sizeof(float)));
    h_moe_tasks_pin_ = static_cast<kern::Hy4BatchedExpertTask*>(
        alloc_pinned(static_cast<size_t>(W) * Hy4Constants::kNumExperts * sizeof(kern::Hy4BatchedExpertTask)));
    h_idx_meta_pin_ = static_cast<int32_t*>(alloc_pinned(2 * sizeof(int32_t)));
    start_rank_workers();
  }

  slot_positions_.assign(max_slots_, 0);
  slot_in_use_.assign(max_slots_, false);
  loaded_ = true;

  std::fprintf(stderr, "[hy4] Loaded %dL Hy4.1-flash on %d GPU(s): experts=%llu/%llu VRAM (%.1f%%), %llu CPU-AVX2 | P2P-Lamport=%d, GpuRouter=%d, ShardLm=%d, max_batch=%d\n",
               n_layers_, W,
               static_cast<unsigned long long>(stats_.gpu_hot_experts),
               static_cast<unsigned long long>(stats_.total_experts),
               100.0 * stats_.expert_residency(),
               static_cast<unsigned long long>(stats_.cpu_cold_experts),
               p2p_all_ok_ ? 1 : 0, all_ranks_have_router_ ? 1 : 0, sharded_lm_head_ok_ ? 1 : 0, max_batch_);
  return true;
}

int Hy4Engine::open_slot() {
  for (int i = 0; i < max_slots_; ++i) {
    if (!slot_in_use_[i]) {
      slot_in_use_[i] = true;
      reset_slot(i);
      return i;
    }
  }
  return -1;
}

void Hy4Engine::close_slot(int slot) {
  if (slot >= 0 && slot < max_slots_) {
    slot_in_use_[slot] = false;
    reset_slot(slot);
  }
}

void Hy4Engine::reset_slot(int slot) {
  if (slot < 0 || slot >= max_slots_) return;
  slot_positions_[slot] = 0;
  if (engram_.initialized) engram_.reset_slot(slot);
  for (auto& rk : ranks_) {
    for (int l = 0; l < n_layers_; ++l) {
      rk->slot_kv[slot][l].pooled_groups = 0;
      rk->slot_kv[slot][l].last_n_sel = 0;
    }
  }
}

int Hy4Engine::slot_pos(int slot) const {
  return (slot >= 0 && slot < max_slots_) ? slot_positions_[slot] : 0;
}

void Hy4Engine::rollback_slot(int slot, int new_pos) {
  if (slot < 0 || slot >= max_slots_) return;
  const int p = std::max(0, std::min(new_pos, slot_positions_[slot]));
  slot_positions_[slot] = p;
  if (engram_.initialized) engram_.rollback_slot_to(slot, p);
  const int g = p / 4;
  for (auto& rk : ranks_) {
    for (int l = 0; l < n_layers_; ++l) {
      rk->slot_kv[slot][l].pooled_groups = std::min(rk->slot_kv[slot][l].pooled_groups, g);
    }
  }
}

void Hy4Engine::fetch_token_emb_f16(int32_t tok_id, __half* dst_f16) const {
  const int id = std::max(0, std::min(tok_id, vocab_size_ - 1));
  float frow_stk[Hy4Constants::kDim];
  std::vector<float> frow_heap;
  float* frow = frow_stk;
  if (hidden_size_ > Hy4Constants::kDim) {
    frow_heap.resize(hidden_size_);
    frow = frow_heap.data();
  }
  quant::dequant_row(tok_emb_type_, tok_emb_raw_ + static_cast<size_t>(id) * tok_emb_row_bytes_,
                     frow, hidden_size_);
  for (int d = 0; d < hidden_size_; ++d) {
    const uint16_t h = f32_to_f16_u16(frow[d]);
    std::memcpy(static_cast<void*>(&dst_f16[d]), &h, 2);
  }
}

void Hy4Engine::select_verify_row(int slot, int row_idx, int row_pos) {
  if (ranks_.empty() || slot < 0 || slot >= max_slots_ ||
      slot >= static_cast<int>(slot_last_h_t_dev_.size()) || !slot_last_h_t_dev_[static_cast<size_t>(slot)] ||
      row_idx < 0) {
    return;
  }
  auto& rk0 = *ranks_[0];
  cudaSetDevice(rk0.device);
  cudaMemcpyAsync(slot_last_h_t_dev_[static_cast<size_t>(slot)],
                  rk0.sc_final_h + static_cast<size_t>(row_idx) * hidden_size_,
                  static_cast<size_t>(hidden_size_) * sizeof(__half), cudaMemcpyDeviceToDevice, rk0.stream);
  const auto& dc = dfly_.config();
  for (int i = 0; i < 5; ++i) {
    const int tl = dc.target_kv_layers[i];
    if (tl >= 0 && tl < n_layers_ && verify_sel_groups_[i] && rk0.slot_kv[slot][tl].last_sel_groups) {
      cudaMemcpyAsync(rk0.slot_kv[slot][tl].last_sel_groups,
                      verify_sel_groups_[i] + static_cast<size_t>(row_idx) * Hy4Constants::kIdxPriorGroupTopK,
                      Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, rk0.stream);
      rk0.slot_kv[slot][tl].last_n_sel = std::min(row_pos / 4, Hy4Constants::kIdxPriorGroupTopK);
    }
  }
}

DflyTargetHandles Hy4Engine::make_dfly_handles(int slot) const {
  DflyTargetHandles h{};
  if (ranks_.empty() || slot < 0 || slot >= max_slots_) return h;
  h.target_output_bf16 = ranks_[0]->output_bf16;
  h.target_tok_emb_f16 = ranks_[0]->tok_emb_f16;
  h.target_output_f16 = ranks_[0]->output_f16;
  h.vocab_size = vocab_size_;
  h.fetch_token_emb_f16 = &fetch_emb_trampoline;
  h.fetch_ctx = const_cast<Hy4Engine*>(this);
  h.target_prev_pos = slot_positions_[slot] - 1;
  const auto& dc = dfly_.config();
  for (int i = 0; i < 5; ++i) {
    const int tl = dc.target_kv_layers[i];
    if (tl >= 0 && tl < n_layers_) {
      h.target_kv_caches[i] = ranks_[0]->slot_kv[slot][tl].kv_cache;
      h.target_sel_groups[i] = ranks_[0]->slot_kv[slot][tl].last_sel_groups;
      h.target_n_sel[i] = ranks_[0]->slot_kv[slot][tl].last_n_sel;
    }
  }
  return h;
}

// 3-Stage Hierarchical DMA AllReduce for Prefill (M >= 32):
//   - W == 6 (NVLink-4 GPUs 0..3 + PCIe PIX GPUs 4,5):
//       Stage 1: GPU4->GPU0 & GPU5->GPU1 hardware DMA (1x PCIe transfer each, NOT 5x!) + local add
//       Stage 2: 4-GPU NVLink-4 Reduce-Scatter + All-Gather across GPUs 0..3 (100 GB/s full duplex)
//       Stage 3: GPU0->GPU4 & GPU1->GPU5 hardware DMA broadcast
//   - W == 4 (NVLink-4): Stage 2 directly!
void Hy4Engine::allreduce_hier_dma(std::vector<void*>& bufs, int elems, bool is_f32) {
  const int W = static_cast<int>(ranks_.size());
  const size_t elem_sz = is_f32 ? sizeof(float) : sizeof(__half);
  const size_t nbytes = static_cast<size_t>(elems) * elem_sz;
  const int slot = static_cast<int>(dma_ar_slot_++ & 1ULL);

  // Record ready events on all ranks
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaEventRecord(ranks_[r]->ev_ar_in, ranks_[r]->stream);
  }

  // Stage 1: For W == 6, fold PCIe ranks 4->0 and 5->1 via 1-hop hardware DMA!
  if (W == 6) {
    // GPU0 pulls GPU4 into dma_buf[0][slot] and adds to buf[0]
    cudaSetDevice(ranks_[0]->device);
    cudaStreamWaitEvent(ranks_[0]->stream, ranks_[4]->ev_ar_in, 0);
    cudaMemcpyPeerAsync(ranks_[0]->p2p_pcie_buf, ranks_[0]->device,
                        bufs[4], ranks_[4]->device, nbytes, ranks_[0]->stream);
    if (is_f32) {
      kern::launch_add_f32_inplace(static_cast<float*>(bufs[0]),
                                   reinterpret_cast<const float*>(ranks_[0]->p2p_pcie_buf),
                                   elems, ranks_[0]->stream);
    } else {
      kern::launch_add_f16(static_cast<__half*>(bufs[0]),
                           static_cast<const __half*>(bufs[0]),
                           reinterpret_cast<const __half*>(ranks_[0]->p2p_pcie_buf),
                           elems, ranks_[0]->stream);
    }
    cudaEventRecord(ranks_[0]->ev_ar_in, ranks_[0]->stream);

    // GPU1 pulls GPU5 into dma_buf[1][slot] and adds to buf[1]
    cudaSetDevice(ranks_[1]->device);
    cudaStreamWaitEvent(ranks_[1]->stream, ranks_[5]->ev_ar_in, 0);
    cudaMemcpyPeerAsync(ranks_[1]->p2p_pcie_buf, ranks_[1]->device,
                        bufs[5], ranks_[5]->device, nbytes, ranks_[1]->stream);
    if (is_f32) {
      kern::launch_add_f32_inplace(static_cast<float*>(bufs[1]),
                                   reinterpret_cast<const float*>(ranks_[1]->p2p_pcie_buf),
                                   elems, ranks_[1]->stream);
    } else {
      kern::launch_add_f16(static_cast<__half*>(bufs[1]),
                           static_cast<const __half*>(bufs[1]),
                           reinterpret_cast<const __half*>(ranks_[1]->p2p_pcie_buf),
                           elems, ranks_[1]->stream);
    }
    cudaEventRecord(ranks_[1]->ev_ar_in, ranks_[1]->stream);
  }

  // Stage 2: 4-GPU NVLink-4 Reduce-Scatter + All-Gather across ranks 0..3!
  // Divide elems into 4 quarters (aligned to 8 elems for uint4 vectorization)
  int q_off[5];
  const int q_base = ((elems / 4) & ~7);
  q_off[0] = 0;
  q_off[1] = q_base;
  q_off[2] = q_base * 2;
  q_off[3] = q_base * 3;
  q_off[4] = elems;

  // Phase 2A: Each rank r in 0..3 pushes its quarter q into dma_buf[q][slot] + r * q_stride
  // Note: wait on ev_ar_in[q] isn't needed for dma_buf[q][slot] because double-buffered slot is free
  // ONLY after q finished the previous AR (which all ranks synced on ev_ar_ag)!
  for (int r = 0; r < 4; ++r) {
    cudaSetDevice(ranks_[r]->device);
    for (int q = 0; q < 4; ++q) {
      const int q_cnt = q_off[q + 1] - q_off[q];
      if (q_cnt <= 0) continue;
      const size_t q_bytes = static_cast<size_t>(q_cnt) * elem_sz;
      const size_t src_off = static_cast<size_t>(q_off[q]) * elem_sz;
      const size_t dst_off = static_cast<size_t>(r) * q_bytes;
      if (q == r) {
        // Local copy not needed; k_reduce4 reads bufs[r] directly for r!
      } else {
        cudaMemcpyPeerAsync(ranks_[q]->p2p_dma_buf[slot] + dst_off, ranks_[q]->device,
                            static_cast<uint8_t*>(bufs[r]) + src_off, ranks_[r]->device,
                            q_bytes, ranks_[r]->stream);
      }
    }
    cudaEventRecord(ranks_[r]->ev_ar_rs, ranks_[r]->stream);
  }

  // Phase 2B: Each rank r waits for all 4 senders' Phase 2A push, reduces quarter r into bufs[r] + q_off[r],
  // then pushes reduced quarter r to all peers p != r in 0..3!
  for (int r = 0; r < 4; ++r) {
    cudaSetDevice(ranks_[r]->device);
    for (int p = 0; p < 4; ++p) {
      if (p != r) cudaStreamWaitEvent(ranks_[r]->stream, ranks_[p]->ev_ar_rs, 0);
    }
    const int q_cnt = q_off[r + 1] - q_off[r];
    if (q_cnt > 0) {
      const size_t q_bytes = static_cast<size_t>(q_cnt) * elem_sz;
      const size_t my_off = static_cast<size_t>(q_off[r]) * elem_sz;
      const uint8_t* ptrs[4];
      for (int p = 0; p < 4; ++p) {
        ptrs[p] = (p == r) ? (static_cast<const uint8_t*>(bufs[r]) + my_off)
                           : (ranks_[r]->p2p_dma_buf[slot] + static_cast<size_t>(p) * q_bytes);
      }
      if (is_f32) {
        kern::launch_reduce4_f32(
            reinterpret_cast<const float*>(ptrs[0]), reinterpret_cast<const float*>(ptrs[1]),
            reinterpret_cast<const float*>(ptrs[2]), reinterpret_cast<const float*>(ptrs[3]),
            reinterpret_cast<float*>(static_cast<uint8_t*>(bufs[r]) + my_off), q_cnt, ranks_[r]->stream);
      } else {
        kern::launch_reduce4_f16(
            reinterpret_cast<const __half*>(ptrs[0]), reinterpret_cast<const __half*>(ptrs[1]),
            reinterpret_cast<const __half*>(ptrs[2]), reinterpret_cast<const __half*>(ptrs[3]),
            reinterpret_cast<__half*>(static_cast<uint8_t*>(bufs[r]) + my_off), q_cnt, ranks_[r]->stream);
      }
      // All-Gather PUSH: safe to write peers' bufs[p] + my_off because p already passed ev_ar_rs!
      for (int p = 0; p < 4; ++p) {
        if (p != r) {
          cudaMemcpyPeerAsync(static_cast<uint8_t*>(bufs[p]) + my_off, ranks_[p]->device,
                              static_cast<uint8_t*>(bufs[r]) + my_off, ranks_[r]->device,
                              q_bytes, ranks_[r]->stream);
        }
      }
    }
    cudaEventRecord(ranks_[r]->ev_ar_ag, ranks_[r]->stream);
  }

  // Wait for All-Gather completion on ranks 0..3
  for (int r = 0; r < 4; ++r) {
    cudaSetDevice(ranks_[r]->device);
    for (int p = 0; p < 4; ++p) {
      if (p != r) cudaStreamWaitEvent(ranks_[r]->stream, ranks_[p]->ev_ar_ag, 0);
    }
  }

  // Stage 3: For W == 6, GPU0 broadcasts to GPU4 and GPU1 broadcasts to GPU5 via 1-hop hardware DMA!
  if (W == 6) {
    cudaSetDevice(ranks_[0]->device);
    cudaMemcpyPeerAsync(bufs[4], ranks_[4]->device, bufs[0], ranks_[0]->device, nbytes, ranks_[0]->stream);
    cudaEventRecord(ranks_[0]->ev_ar_bc, ranks_[0]->stream);

    cudaSetDevice(ranks_[1]->device);
    cudaMemcpyPeerAsync(bufs[5], ranks_[5]->device, bufs[1], ranks_[1]->device, nbytes, ranks_[1]->stream);
    cudaEventRecord(ranks_[1]->ev_ar_bc, ranks_[1]->stream);

    cudaSetDevice(ranks_[4]->device);
    cudaStreamWaitEvent(ranks_[4]->stream, ranks_[0]->ev_ar_bc, 0);
    cudaSetDevice(ranks_[5]->device);
    cudaStreamWaitEvent(ranks_[5]->stream, ranks_[1]->ev_ar_bc, 0);
  }
}


void Hy4Engine::allreduce_f16_inplace(std::vector<__half*>& rank_bufs, int elems) {
  const int W = static_cast<int>(ranks_.size());
  if (W <= 1 || elems <= 0) return;
  if (p2p_all_ok_) {
    const size_t nbytes = static_cast<size_t>(elems) * sizeof(__half);
    if ((W == 6 || W == 4) && elems >= 65536 && ranks_[0]->p2p_dma_buf[0] && nbytes <= ranks_[0]->p2p_dma_bytes) {
      std::vector<void*> vbufs(W);
      for (int r = 0; r < W; ++r) vbufs[r] = rank_bufs[r];
      allreduce_hier_dma(vbufs, elems, /*is_f32=*/false);
      return;
    }
    const uint64_t seq = lamport_seq_f16_;
    lamport_seq_f16_ += kern::hy4_lamport_chunks_f16(elems);
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      kern::launch_hy4_lamport_allreduce_f16(
          r, W, rank_bufs[r], rank_bufs[r], peer_lamport_f16_, elems, seq, ranks_[r]->stream);
    }
    return;
  }

  // Fast GPU-direct P2P / NVLink path: ZERO host bounce, ZERO CPU sync, 100% race-free!
  const bool p2p_f16_ready =
      p2p_enabled_ && elems <= max_batch_ * hidden_size_ && ranks_[0]->d_p2p_f16 &&
      (W != 2 || ranks_[1]->d_p2p_f16 != nullptr);
  if (p2p_f16_ready) {
    static const bool no_ar2 = []() {
      const char* s = std::getenv("VX_HY4_NO_NVLINK_AR2");
      return (s && s[0] == '1');
    }();
    static const bool use_lamport_ar = []() {
      const char* s = std::getenv("VX_HY4_NO_LAMPORT");
      return !(s && s[0] == '1');
    }();
    const int ar2_stride_f16 = 16 * hidden_size_ * 2;
    const bool ar2_ready =
        !no_ar2 && W == 2 && elems <= 16 * hidden_size_ &&
        ranks_[0]->d_ar2_stage && ranks_[1]->d_ar2_stage &&
        ranks_[0]->d_ar2_seq && ranks_[1]->d_ar2_seq &&
        ranks_[0]->d_ar2_flags && ranks_[1]->d_ar2_flags;
    if (ar2_ready) {
      auto& rk0 = *ranks_[0];
      auto& rk1 = *ranks_[1];
      if (use_lamport_ar && (elems & 7) == 0) {
        cudaSetDevice(rk0.device);
        kern::launch_nvlink_ar2_lamport_f16(rank_bufs[0], static_cast<__half*>(rk1.d_ar2_stage),
                                            static_cast<__half*>(rk0.d_ar2_stage),
                                            rk0.d_ar2_seq, ar2_stride_f16, elems, rk0.stream);
        cudaSetDevice(rk1.device);
        kern::launch_nvlink_ar2_lamport_f16(rank_bufs[1], static_cast<__half*>(rk0.d_ar2_stage),
                                            static_cast<__half*>(rk1.d_ar2_stage),
                                            rk1.d_ar2_seq, ar2_stride_f16, elems, rk1.stream);
      } else {
        cudaSetDevice(rk0.device);
        kern::launch_nvlink_ar2_f16(rank_bufs[0], static_cast<__half*>(rk1.d_ar2_stage),
                                    static_cast<const __half*>(rk0.d_ar2_stage),
                                    rk0.d_ar2_seq, rk0.d_ar2_flags, rk1.d_ar2_flags,
                                    ar2_stride_f16, elems, rk0.stream);
        cudaSetDevice(rk1.device);
        kern::launch_nvlink_ar2_f16(rank_bufs[1], static_cast<__half*>(rk0.d_ar2_stage),
                                    static_cast<const __half*>(rk1.d_ar2_stage),
                                    rk1.d_ar2_seq, rk1.d_ar2_flags, rk0.d_ar2_flags,
                                    ar2_stride_f16, elems, rk1.stream);
      }
      return;
    }
    const size_t bytes = static_cast<size_t>(elems) * sizeof(__half);
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      cudaEventRecord(ranks_[r]->ev_ar, ranks_[r]->stream);
    }
    if (W == 2) {
      // Direct NVLink peer-read sum kernel + local D2D copy: ZERO cudaMemcpyPeerAsync, 100% multi-GPU CUDA Graph safe!
      auto& rk0 = *ranks_[0];
      auto& rk1 = *ranks_[1];
      cudaSetDevice(rk0.device);
      cudaStreamWaitEvent(rk0.stream, rk1.ev_ar, 0);
      kern::launch_p2p_sum_to_buf_f16(rk0.d_p2p_f16, rank_bufs[0], rank_bufs[1], elems, rk0.stream);
      cudaEventRecord(rk0.ev_ar2, rk0.stream);

      cudaSetDevice(rk1.device);
      cudaStreamWaitEvent(rk1.stream, rk0.ev_ar, 0);
      kern::launch_p2p_sum_to_buf_f16(rk1.d_p2p_f16, rank_bufs[1], rank_bufs[0], elems, rk1.stream);
      cudaEventRecord(rk1.ev_ar2, rk1.stream);

      cudaSetDevice(rk0.device);
      cudaStreamWaitEvent(rk0.stream, rk1.ev_ar2, 0);
      cudaMemcpyAsync(rank_bufs[0], rk0.d_p2p_f16, bytes, cudaMemcpyDeviceToDevice, rk0.stream);

      cudaSetDevice(rk1.device);
      cudaStreamWaitEvent(rk1.stream, rk0.ev_ar2, 0);
      cudaMemcpyAsync(rank_bufs[1], rk1.d_p2p_f16, bytes, cudaMemcpyDeviceToDevice, rk1.stream);
    } else {
      auto& rk0 = *ranks_[0];
      cudaSetDevice(rk0.device);
      for (int r = 1; r < W; ++r) {
        cudaStreamWaitEvent(rk0.stream, ranks_[r]->ev_ar, 0);
        cudaMemcpyPeerAsync(rk0.d_p2p_f16, rk0.device, rank_bufs[r], ranks_[r]->device, bytes, rk0.stream);
        kern::launch_p2p_add_f16(rank_bufs[0], rk0.d_p2p_f16, elems, rk0.stream);
      }
      cudaEventRecord(rk0.ev_ar2, rk0.stream);
      for (int r = 1; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaStreamWaitEvent(ranks_[r]->stream, rk0.ev_ar2, 0);
        cudaMemcpyPeerAsync(rank_bufs[r], ranks_[r]->device, rank_bufs[0], rk0.device, bytes, ranks_[r]->stream);
      }
    }
    return;
  }

  if (h_ar_f16_.size() < static_cast<size_t>(elems) * W) {
    h_ar_f16_.resize(static_cast<size_t>(elems) * W);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaMemcpyAsync(h_ar_f16_.data() + static_cast<size_t>(r) * elems, rank_bufs[r],
                    static_cast<size_t>(elems) * sizeof(uint16_t), cudaMemcpyDeviceToHost, ranks_[r]->stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaStreamSynchronize(ranks_[r]->stream);
  }
  for (int i = 0; i < elems; ++i) {
    float s = 0.0f;
    for (int r = 0; r < W; ++r) s += f16_u16_to_f32(h_ar_f16_[static_cast<size_t>(r) * elems + i]);
    h_ar_f16_[i] = f32_to_f16_u16(s);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaMemcpyAsync(rank_bufs[r], h_ar_f16_.data(), static_cast<size_t>(elems) * sizeof(uint16_t),
                    cudaMemcpyHostToDevice, ranks_[r]->stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaStreamSynchronize(ranks_[r]->stream);
  }
}

void Hy4Engine::allreduce_f32_inplace(std::vector<float*>& rank_bufs, int elems) {
  const int W = static_cast<int>(ranks_.size());
  if (W <= 1 || elems <= 0) return;
  if (p2p_all_ok_) {
    const size_t nbytes = static_cast<size_t>(elems) * sizeof(float);
    if ((W == 6 || W == 4) && elems >= 32768 && ranks_[0]->p2p_dma_buf[0] && nbytes <= ranks_[0]->p2p_dma_bytes) {
      std::vector<void*> vbufs(W);
      for (int r = 0; r < W; ++r) vbufs[r] = rank_bufs[r];
      allreduce_hier_dma(vbufs, elems, /*is_f32=*/true);
      return;
    }
    const uint64_t seq = lamport_seq_f32_;
    lamport_seq_f32_ += kern::hy4_lamport_chunks_f32(elems);
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      kern::launch_hy4_lamport_allreduce_f32(
          r, W, rank_bufs[r], rank_bufs[r], peer_lamport_f32_, elems, seq, ranks_[r]->stream);
    }
    return;
  }

  // Fast GPU-direct P2P / NVLink path: ZERO host bounce, ZERO CPU sync, 100% race-free!
  const bool p2p_f32_ready =
      p2p_enabled_ && elems <= max_batch_ * Hy4Constants::kMoeLatentDim && ranks_[0]->d_p2p_f32 &&
      (W != 2 || ranks_[1]->d_p2p_f32 != nullptr);
  if (p2p_f32_ready) {
    static const bool no_ar2 = []() {
      const char* s = std::getenv("VX_HY4_NO_NVLINK_AR2");
      return (s && s[0] == '1');
    }();
    const int ar2_stride_f32 = 16 * hidden_size_;
    const bool ar2_ready =
        !no_ar2 && W == 2 && elems <= 16 * Hy4Constants::kMoeLatentDim &&
        ranks_[0]->d_ar2_stage && ranks_[1]->d_ar2_stage &&
        ranks_[0]->d_ar2_seq && ranks_[1]->d_ar2_seq &&
        ranks_[0]->d_ar2_flags && ranks_[1]->d_ar2_flags;
    if (ar2_ready) {
      auto& rk0 = *ranks_[0];
      auto& rk1 = *ranks_[1];
      cudaSetDevice(rk0.device);
      kern::launch_nvlink_ar2_f32(rank_bufs[0], static_cast<float*>(rk1.d_ar2_stage),
                                  static_cast<const float*>(rk0.d_ar2_stage),
                                  rk0.d_ar2_seq, rk0.d_ar2_flags, rk1.d_ar2_flags,
                                  ar2_stride_f32, elems, rk0.stream);
      cudaSetDevice(rk1.device);
      kern::launch_nvlink_ar2_f32(rank_bufs[1], static_cast<float*>(rk0.d_ar2_stage),
                                  static_cast<const float*>(rk1.d_ar2_stage),
                                  rk1.d_ar2_seq, rk1.d_ar2_flags, rk0.d_ar2_flags,
                                  ar2_stride_f32, elems, rk1.stream);
      return;
    }
    const size_t bytes = static_cast<size_t>(elems) * sizeof(float);
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      cudaEventRecord(ranks_[r]->ev_ar, ranks_[r]->stream);
    }
    if (W == 2) {
      // Direct NVLink peer-read sum kernel + local D2D copy: ZERO cudaMemcpyPeerAsync, 100% multi-GPU CUDA Graph safe!
      auto& rk0 = *ranks_[0];
      auto& rk1 = *ranks_[1];
      cudaSetDevice(rk0.device);
      cudaStreamWaitEvent(rk0.stream, rk1.ev_ar, 0);
      kern::launch_p2p_sum_to_buf_f32(rk0.d_p2p_f32, rank_bufs[0], rank_bufs[1], elems, rk0.stream);
      cudaEventRecord(rk0.ev_ar2, rk0.stream);

      cudaSetDevice(rk1.device);
      cudaStreamWaitEvent(rk1.stream, rk0.ev_ar, 0);
      kern::launch_p2p_sum_to_buf_f32(rk1.d_p2p_f32, rank_bufs[1], rank_bufs[0], elems, rk1.stream);
      cudaEventRecord(rk1.ev_ar2, rk1.stream);

      cudaSetDevice(rk0.device);
      cudaStreamWaitEvent(rk0.stream, rk1.ev_ar2, 0);
      cudaMemcpyAsync(rank_bufs[0], rk0.d_p2p_f32, bytes, cudaMemcpyDeviceToDevice, rk0.stream);

      cudaSetDevice(rk1.device);
      cudaStreamWaitEvent(rk1.stream, rk0.ev_ar2, 0);
      cudaMemcpyAsync(rank_bufs[1], rk1.d_p2p_f32, bytes, cudaMemcpyDeviceToDevice, rk1.stream);
    } else {
      auto& rk0 = *ranks_[0];
      cudaSetDevice(rk0.device);
      for (int r = 1; r < W; ++r) {
        cudaStreamWaitEvent(rk0.stream, ranks_[r]->ev_ar, 0);
        cudaMemcpyPeerAsync(rk0.d_p2p_f32, rk0.device, rank_bufs[r], ranks_[r]->device, bytes, rk0.stream);
        kern::launch_p2p_add_f32(rank_bufs[0], rk0.d_p2p_f32, elems, rk0.stream);
      }
      cudaEventRecord(rk0.ev_ar2, rk0.stream);
      for (int r = 1; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaStreamWaitEvent(ranks_[r]->stream, rk0.ev_ar2, 0);
        cudaMemcpyPeerAsync(rank_bufs[r], ranks_[r]->device, rank_bufs[0], rk0.device, bytes, ranks_[r]->stream);
      }
    }
    return;
  }

  if (h_allreduce_buf_.size() < static_cast<size_t>(elems) * W) {
    h_allreduce_buf_.resize(static_cast<size_t>(elems) * W);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaMemcpyAsync(h_allreduce_buf_.data() + static_cast<size_t>(r) * elems, rank_bufs[r],
                    static_cast<size_t>(elems) * sizeof(float), cudaMemcpyDeviceToHost, ranks_[r]->stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaStreamSynchronize(ranks_[r]->stream);
  }
  for (int i = 0; i < elems; ++i) {
    float s = 0.0f;
    for (int r = 0; r < W; ++r) s += h_allreduce_buf_[static_cast<size_t>(r) * elems + i];
    h_allreduce_buf_[i] = s;
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaMemcpyAsync(rank_bufs[r], h_allreduce_buf_.data(), static_cast<size_t>(elems) * sizeof(float),
                    cudaMemcpyHostToDevice, ranks_[r]->stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaStreamSynchronize(ranks_[r]->stream);
  }
}

void Hy4Engine::allreduce_dual_f32_f16_inplace(std::vector<float*>& bufs_f32, int elems_f32,
                                                 std::vector<__half*>& bufs_f16, int elems_f16) {
  const int W = static_cast<int>(ranks_.size());
  if (W <= 1) return;
  const int pkts_f32 = (elems_f32 + 3) >> 2;
  const int pkts_f16 = (elems_f16 + 7) >> 3;
  if (p2p_all_ok_ && pkts_f32 <= kern::kHy4LamportChunkPkts && pkts_f16 <= kern::kHy4LamportChunkPkts &&
      (pkts_f32 + pkts_f16) <= kern::kHy4LamportChunkPkts) {
    const uint64_t s32 = lamport_seq_f32_++;
    const uint64_t s16 = lamport_seq_f16_++;
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      kern::launch_hy4_lamport_allreduce_dual_f32_f16(
          r, W,
          bufs_f32[r], bufs_f32[r], peer_lamport_f32_, elems_f32, s32,
          bufs_f16[r], bufs_f16[r], peer_lamport_f16_, elems_f16, s16,
          ranks_[r]->stream);
    }
    return;
  }
  allreduce_f32_inplace(bufs_f32, elems_f32);
  allreduce_f16_inplace(bufs_f16, elems_f16);
}


bool Hy4Engine::forward(int slot,
                        const std::vector<int32_t>& tokens,
                        std::vector<float>* out_logits_host,
                        bool all_row_logits,
                        std::string* err_out) {
  if (!loaded_ || slot < 0 || slot >= max_slots_ || tokens.empty()) {
    if (err_out) *err_out = "hy4: invalid forward arguments";
    return false;
  }
  const int total_n = static_cast<int>(tokens.size());
  if (slot_positions_[slot] + total_n > max_ctx_) {
    if (err_out) *err_out = "hy4: context length exceeded";
    return false;
  }

  int offset = 0;
  while (offset < total_n) {
    const int chunk = std::min(max_batch_, total_n - offset);
    const bool is_last = (offset + chunk == total_n);
    const bool need_logits = is_last || all_row_logits;
    if (!forward_chunk(slot, tokens.data() + offset, chunk, slot_positions_[slot],
                       need_logits, all_row_logits && is_last, out_logits_host)) {
      if (err_out) *err_out = "hy4: forward_chunk failed";
      return false;
    }
    slot_positions_[slot] += chunk;
    offset += chunk;
  }
  if (total_n > 1 && !all_row_logits) stats_.prefill_tokens += total_n;
  else stats_.decode_tokens += total_n;
  return true;
}

bool Hy4Engine::forward_greedy(int slot,
                               const std::vector<int32_t>& tokens,
                               std::vector<int32_t>* out_argmax_ids,
                               bool all_row_logits,
                               std::string* err_out) {
  if (!loaded_ || slot < 0 || slot >= max_slots_ || tokens.empty() || !out_argmax_ids) {
    if (err_out) *err_out = "hy4: invalid forward_greedy arguments";
    return false;
  }
  const int total_n = static_cast<int>(tokens.size());
  if (slot_positions_[slot] + total_n > max_ctx_) {
    if (err_out) *err_out = "hy4: context length exceeded";
    return false;
  }
  int offset = 0;
  while (offset < total_n) {
    const int chunk = std::min(max_batch_, total_n - offset);
    const bool is_last = (offset + chunk == total_n);
    const bool need_logits = is_last || all_row_logits;
    if (!forward_chunk(slot, tokens.data() + offset, chunk, slot_positions_[slot],
                       need_logits, all_row_logits && is_last, nullptr,
                       is_last ? out_argmax_ids : nullptr)) {
      if (err_out) *err_out = "hy4: forward_chunk failed";
      return false;
    }
    slot_positions_[slot] += chunk;
    offset += chunk;
  }
  if (total_n > 1 && !all_row_logits) stats_.prefill_tokens += total_n;
  else stats_.decode_tokens += total_n;
  return true;
}

bool Hy4Engine::forward_verify_temp(int slot,
                                    const std::vector<int32_t>& tokens,
                                    const float* draft_logits_dev,
                                    const int32_t* draft_toks,
                                    int K,
                                    float temperature, float top_p, float min_p, int top_k,
                                    uint64_t seed, int32_t start_pos,
                                    int& out_n_acc, int32_t& out_bonus, bool& out_need_host_fallback,
                                    std::string* err_out) {
  out_n_acc = 0;
  out_bonus = -1;
  out_need_host_fallback = false;
  if (!loaded_ || slot < 0 || slot >= max_slots_ || tokens.empty() || K < 0 || K > 15 ||
      sharded_lm_head_ok_ || !ranks_[0]->sc_verify_pair || !ranks_[0]->sc_draft_toks) {
    if (err_out) {
      *err_out = sharded_lm_head_ok_
                     ? "hy4: forward_verify_temp unsupported with sharded lm_head"
                     : "hy4: invalid forward_verify_temp arguments";
    }
    return false;
  }
  const int M = static_cast<int>(tokens.size());
  if (M > max_batch_ || slot_positions_[slot] + M > max_ctx_) {
    if (err_out) *err_out = "hy4: context length exceeded";
    return false;
  }
  if (!forward_chunk(slot, tokens.data(), M, slot_positions_[slot],
                     /*compute_logits=*/true, /*all_row_logits=*/(K > 0),
                     /*out_logits_host=*/nullptr, /*out_argmax_host=*/nullptr)) {
    if (err_out) *err_out = "hy4: forward_chunk failed";
    return false;
  }
  slot_positions_[slot] += M;
  stats_.decode_tokens += M;

  auto& rk0 = *ranks_[0];
  cudaSetDevice(rk0.device);
  if (K > 0 && draft_toks) {
    cudaMemcpyAsync(rk0.sc_draft_toks, draft_toks, static_cast<size_t>(K) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, rk0.stream);
  }
  kern::launch_verify_spec_temp_gpu(rk0.sc_logits, draft_logits_dev, rk0.sc_draft_toks,
                                    K, vocab_size_, temperature, top_p, min_p, top_k,
                                    seed, start_pos, rk0.sc_verify_pair, rk0.stream);
  int32_t h_pair[2] = {-1, -1};
  cudaMemcpyAsync(h_pair, rk0.sc_verify_pair, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, rk0.stream);
  cudaStreamSynchronize(rk0.stream);
  if (h_pair[0] < 0) {
    out_need_host_fallback = true;
    return true;
  }
  out_n_acc = h_pair[0];
  out_bonus = h_pair[1];
  return true;
}

void Hy4Engine::emit_model_body_gpu(int slot, int M, int idx_max_groups, bool use_pos_pool,
                                    int start_pos, bool compute_logits, bool all_row_logits,
                                    bool greedy_argmax, bool use_preloaded_eng4, int only_rank) {
  (void)use_pos_pool;
  (void)start_pos;
  (void)use_preloaded_eng4;
  const int W = static_cast<int>(ranks_.size());
  const int r_beg = (only_rank >= 0) ? only_rank : 0;
  const int r_end = (only_rank >= 0) ? (only_rank + 1) : W;
  const int D = hidden_size_;
  const int lat = Hy4Constants::kMoeLatentDim;
  const int eff = Hy4Constants::kExpertFf;
  const float eps = Hy4Constants::kRmsEps;
  const int ar2_stride_f16 = 16 * D * 2;

  for (int r = r_beg; r < r_end; ++r) {
    auto& rk = *ranks_[r];
    cudaSetDevice(rk.device);
    kern::launch_gather_emb_f16(rk.tok_emb_f16, rk.sc_tok_ids, rk.sc_emb, M, D, vocab_size_, rk.stream);
    kern::launch_ihc_broadcast(rk.sc_emb, rk.sc_h4, M, D, rk.stream);
  }

  std::vector<__half*> ar_f16(W);
  static const bool use_lamport_ar = []() {
    const char* s = std::getenv("VX_HY4_NO_LAMPORT");
    return !(s && s[0] == '1');
  }();

  auto emit_ar_f16_rmsnorm = [&](int elems, const float* norm_w_layer_ptr) {
    if (W <= 1) {
      auto& rk = *ranks_[0];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_f16_inplace(rk.sc_sub, norm_w_layer_ptr, M, D, eps, rk.stream);
      return;
    }
    if (only_rank >= 0 && W == 2) {
      auto& rk = *ranks_[only_rank];
      auto& peer = *ranks_[only_rank ^ 1];
      cudaSetDevice(rk.device);
      if (use_lamport_ar && (elems & 7) == 0) {
        kern::launch_nvlink_ar2_lamport_rmsnorm_f16(rk.sc_sub, static_cast<__half*>(peer.d_ar2_stage),
                                                    static_cast<__half*>(rk.d_ar2_stage),
                                                    rk.d_ar2_seq, norm_w_layer_ptr,
                                                    ar2_stride_f16, M, D, eps, rk.stream);
      } else {
        kern::launch_nvlink_ar2_f16(rk.sc_sub, static_cast<__half*>(peer.d_ar2_stage),
                                    static_cast<const __half*>(rk.d_ar2_stage),
                                    rk.d_ar2_seq, rk.d_ar2_flags, peer.d_ar2_flags,
                                    ar2_stride_f16, elems, rk.stream);
        kern::launch_rmsnorm_f16_inplace(rk.sc_sub, norm_w_layer_ptr, M, D, eps, rk.stream);
      }
      return;
    }
    for (int r = 0; r < W; ++r) ar_f16[r] = ranks_[r]->sc_sub;
    allreduce_f16_inplace(ar_f16, elems);
    for (int r = r_beg; r < r_end; ++r) {
      auto& rk = *ranks_[r];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_f16_inplace(rk.sc_sub, norm_w_layer_ptr, M, D, eps, rk.stream);
    }
  };

  for (int l = 0; l < n_layers_; ++l) {
    const int e_idx = Hy4Constants::engram_layer_index(l);
    if (e_idx >= 0 && engram_.initialized && ranks_[0]->layers[l].has_engram) {
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        kern::launch_engram_lookup_norm(rk.sc_eng_raw_4[e_idx], lw.engram_lookup_norm, rk.sc_eng_valid,
                                        rk.sc_eng_r, M, rk.stream);
        dense_linear(lw.engram_kv, rk.sc_eng_r, rk.sc_eng_kv, M, rk.cc, rk.stream);
        kern::launch_engram_gate_delta(rk.sc_h4, rk.sc_eng_kv, lw.engram_kv_b, lw.engram_gate,
                                       lw.engram_pre_gamma, lw.engram_hc_scale, rk.sc_eng_valid,
                                       M, D, rk.stream);
      }
    }

    for (int r = r_beg; r < r_end; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      auto& kv = rk.slot_kv[slot][l];
      cudaSetDevice(rk.device);

      if (M == 1) {
        kern::launch_ihc_pre_rmsnorm_q8p(rk.sc_h4, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                                         lw.attn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
      } else {
        kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                                     lw.attn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
        kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
      }
      if (M <= 16 && lw.wq_a.q8_i8 && lw.wkv_a_mqa.q8_i8 && lw.wqkv_gate.q8_i8 &&
          (!lw.has_indexer || lw.idx_k.q8_i8)) {
        kern::Q8PMultiTarget mt[4] = {
            {lw.wq_a.q8_i8, lw.wq_a.q8_s, rk.sc_qr, lw.wq_a.rows},
            {lw.wkv_a_mqa.q8_i8, lw.wkv_a_mqa.q8_s, rk.sc_kv_raw, lw.wkv_a_mqa.rows},
            {lw.wqkv_gate.q8_i8, lw.wqkv_gate.q8_s, rk.sc_gate, lw.wqkv_gate.rows},
            {lw.has_indexer ? lw.idx_k.q8_i8 : nullptr, lw.has_indexer ? lw.idx_k.q8_s : nullptr,
             rk.sc_idx_k, lw.has_indexer ? lw.idx_k.rows : 0},
        };
        kern::launch_linear_q8p_multi(rk.sc_x, mt, lw.has_indexer ? 4 : 3, M, D, rk.cc, rk.stream);
      } else {
        dense_linear_prequant(lw.wq_a, rk.sc_x, rk.sc_qr, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.wkv_a_mqa, rk.sc_x, rk.sc_kv_raw, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.wqkv_gate, rk.sc_x, rk.sc_gate, M, rk.cc, rk.stream);
        if (lw.has_indexer) {
          dense_linear_prequant(lw.idx_k, rk.sc_x, rk.sc_idx_k, M, rk.cc, rk.stream);
        }
      }

      if (M == 1) {
        kern::launch_rmsnorm_f16_inplace_q8p(rk.sc_qr, lw.attn_q_a_norm, M, Hy4Constants::kQLoraRank, eps, rk.stream);
      } else {
        kern::launch_rmsnorm_f16_inplace(rk.sc_qr, lw.attn_q_a_norm, M, Hy4Constants::kQLoraRank, eps, rk.stream);
        kern::launch_quant_act_q8p(rk.sc_qr, M, Hy4Constants::kQLoraRank, rk.stream);
      }
      if (M <= 16 && lw.has_indexer && lw.wq_b.q8_i8 && lw.idx_q_b.q8_i8) {
        kern::Q8PMultiTarget mt2[2] = {
            {lw.wq_b.q8_i8, lw.wq_b.q8_s, rk.sc_q, lw.wq_b.rows},
            {lw.idx_q_b.q8_i8, lw.idx_q_b.q8_s, rk.sc_idx_q, lw.idx_q_b.rows},
        };
        kern::launch_linear_q8p_multi(rk.sc_qr, mt2, 2, M, Hy4Constants::kQLoraRank, rk.cc, rk.stream);
      } else {
        dense_linear_prequant(lw.wq_b, rk.sc_qr, rk.sc_q, M, rk.cc, rk.stream);
        if (lw.has_indexer) {
          dense_linear_prequant(lw.idx_q_b, rk.sc_qr, rk.sc_idx_q, M, rk.cc, rk.stream);
        }
      }

      kern::launch_split_q_nope_pe(rk.sc_q, rk.sc_q_nope, rk.sc_q_pe, M, lw.h_local,
                                   Hy4Constants::kQkNopeDim, Hy4Constants::kQkRopeDim, rk.stream);
      const float theta = lw.is_swa ? Hy4Constants::kRopeThetaSwa : Hy4Constants::kRopeThetaDsa;
      kern::launch_rope_trailing64_f16(rk.sc_q_pe, rk.sc_pos, M, lw.h_local,
                                       Hy4Constants::kQkRopeDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_batched_head_q8p(rk.sc_q_nope, lw.wk_b.q8_i8, lw.wk_b.q8_s,
                                    rk.sc_q_abs, M, lw.h_local, Hy4Constants::kKvLoraRank,
                                    Hy4Constants::kQkNopeDim, rk.cc, rk.stream);

      kern::launch_rmsnorm_kv_split(rk.sc_kv_raw, lw.attn_kv_a_norm, rk.sc_kv,
                                    M, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim, eps, rk.stream);
      kern::launch_rope_trailing64_f16(rk.sc_kv, rk.sc_pos, M, 1,
                                       Hy4Constants::kKvCacheDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_kv_cache_write(rk.sc_kv, kv.kv_cache, rk.sc_pos, M, Hy4Constants::kKvCacheDim,
                                  lw.is_swa ? swa_ring_cap_ : 0, rk.stream);

      if (lw.has_indexer) {
        kern::launch_rope_trailing64_f16(rk.sc_idx_q, rk.sc_pos, M, Hy4Constants::kIdxHeads,
                                         Hy4Constants::kIdxDim, Hy4Constants::kIdxRopeDim,
                                         Hy4Constants::kRopeThetaDsa, rk.stream);
        kern::launch_rmsnorm_f16_inplace(rk.sc_idx_k, lw.idx_k_norm, M, Hy4Constants::kIdxDim, eps, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_v, rk.sc_idx_iv, M, 128, 128, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_g, rk.sc_idx_ig, M, 128, 128, rk.stream);
        kern::launch_scatter_idx_iv_ig(rk.sc_idx_iv, rk.sc_idx_ig, kv.idx_iv_ring, kv.idx_ig_ring,
                                       rk.sc_pos, M, 0, rk.stream);
        kern::launch_indexer_pool_groups_from_pos(kv.idx_iv_ring, kv.idx_ig_ring, lw.idx_comp_ape, lw.idx_comp_norm,
                                                  kv.idx_pooled_k, rk.sc_pos, M, 0,
                                                  eps, Hy4Constants::kRopeThetaDsa, rk.stream);
        kern::launch_linear_f32(rk.sc_x, lw.idx_proj, rk.sc_idx_w, M, Hy4Constants::kIdxHeads, D, rk.stream);
        kern::launch_scale_f32(rk.sc_idx_w, 1.0f / std::sqrt(2048.0f), M * Hy4Constants::kIdxHeads, rk.stream);
        kern::launch_indexer_score_topk(rk.sc_idx_q, rk.sc_idx_w, kv.idx_pooled_k, rk.sc_pos,
                                        rk.sc_idx_scores, idx_max_groups,
                                        rk.sc_sel_groups, rk.sc_n_sel, M, rk.stream);
        if (r == 0 && kv.last_sel_groups) {
          cudaMemcpyAsync(kv.last_sel_groups,
                          rk.sc_sel_groups + static_cast<size_t>(M - 1) * Hy4Constants::kIdxPriorGroupTopK,
                          Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, rk.stream);
          if (all_row_logits) {
            const auto& dc = dfly_.config();
            for (int di = 0; di < 5; ++di) {
              if (dc.target_kv_layers[di] == l && verify_sel_groups_[di]) {
                cudaMemcpyAsync(verify_sel_groups_[di], rk.sc_sel_groups,
                                static_cast<size_t>(M) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, rk.stream);
              }
            }
          }
        }
      }

      kern::launch_absorbed_mla_attn(rk.sc_q_abs, rk.sc_q_pe, kv.kv_cache, lw.attn_sinks,
                                     rk.sc_pos,
                                     lw.has_indexer ? rk.sc_sel_groups : nullptr,
                                     lw.has_indexer ? rk.sc_n_sel : nullptr,
                                     rk.sc_o_lat, M <= 8 ? rk.sc_split_attn : nullptr,
                                     M, lw.h_local, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim,
                                     Hy4Constants::kAttnScale, lw.is_swa, Hy4Constants::kSwaWindow,
                                     lw.is_swa ? swa_ring_cap_ : 0, rk.device, rk.cc, rk.stream);
      kern::launch_batched_head_q8p(rk.sc_o_lat, lw.wv_b.q8_i8, lw.wv_b.q8_s,
                                    rk.sc_o, M, lw.h_local, Hy4Constants::kVHeadDim,
                                    Hy4Constants::kKvLoraRank, rk.cc, rk.stream);
      kern::launch_apply_sigmoid_gate_f16(rk.sc_o, rk.sc_gate, M * lw.h_local * Hy4Constants::kVHeadDim, rk.stream);
      dense_linear(lw.wo, rk.sc_o, rk.sc_sub, M, rk.cc, rk.stream);
    }

    if (only_rank >= 0) {
      emit_ar_f16_rmsnorm(M * D, ranks_[only_rank]->layers[l].attn_post_norm);
    } else {
      for (int r = 0; r < W; ++r) ar_f16[r] = ranks_[r]->sc_sub;
      allreduce_f16_inplace(ar_f16, M * D);
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        cudaSetDevice(rk.device);
        kern::launch_rmsnorm_f16_inplace(rk.sc_sub, rk.layers[l].attn_post_norm, M, D, eps, rk.stream);
      }
    }
    for (int r = r_beg; r < r_end; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, rk.sc_post, M, D, rk.stream);
      if (M == 1) {
        kern::launch_ihc_pre_rmsnorm_q8p(rk.sc_h4, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale,
                                         lw.ffn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
      } else {
        kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale,
                                     lw.ffn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
      }
    }

    if (ranks_[0]->layers[l].is_dense_mlp) {
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        if (M != 1) kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
        if (M <= 16 && lw.dense_gate.q8_i8 && lw.dense_up.q8_i8) {
          kern::Q8PMultiTarget mt[2] = {
              {lw.dense_gate.q8_i8, lw.dense_gate.q8_s, rk.sc_ffn_g, lw.dense_gate.rows},
              {lw.dense_up.q8_i8, lw.dense_up.q8_s, rk.sc_ffn_u, lw.dense_up.rows},
          };
          kern::launch_linear_q8p_multi(rk.sc_x, mt, 2, M, D, rk.cc, rk.stream);
        } else {
          dense_linear_prequant(lw.dense_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
          dense_linear_prequant(lw.dense_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        }
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.dense_down, rk.sc_ffn_g, rk.sc_sub, M, rk.cc, rk.stream);
      }
    } else {
      // Exact Linearity Fusion: routed_up(lat0+lat1) + (shexp0+shexp1) == (routed_up(lat0)+shexp0) + (routed_up(lat1)+shexp1)
      // Eliminates ALL 41 allreduce_f32 calls (-33% NVLink barriers!) with zero extra memory!
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        if (M != 1) kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
        if (M <= 16 && lw.routed_down.q8_i8 && lw.shexp_gate.q8_i8 && lw.shexp_up.q8_i8) {
          kern::Q8PMultiTarget mt[3] = {
              {lw.routed_down.q8_i8, lw.routed_down.q8_s, rk.sc_lat_in, lw.routed_down.rows},
              {lw.shexp_gate.q8_i8, lw.shexp_gate.q8_s, rk.sc_ffn_g, lw.shexp_gate.rows},
              {lw.shexp_up.q8_i8, lw.shexp_up.q8_s, rk.sc_ffn_u, lw.shexp_up.rows},
          };
          kern::launch_linear_q8p_multi(rk.sc_x, mt, 3, M, D, rk.cc, rk.stream);
        } else {
          dense_linear_prequant(lw.routed_down, rk.sc_x, rk.sc_lat_in, M, rk.cc, rk.stream);
          dense_linear_prequant(lw.shexp_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
          dense_linear_prequant(lw.shexp_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        }
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.shexp_down, rk.sc_ffn_g, rk.sc_shexp_out, M, rk.cc, rk.stream);
        if (M > 16) {
          cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
        }
        kern::launch_linear_f32(rk.sc_x, lw.moe_router, rk.sc_router_logits,
                                M, Hy4Constants::kNumExperts, D, rk.stream);
        kern::launch_latent_moe_router(rk.sc_router_logits, lw.moe_bias,
                                       rk.sc_topk_idx, rk.sc_topk_w,
                                       M, Hy4Constants::kNumExperts, Hy4Constants::kTopK,
                                       Hy4Constants::kRoutedScale, true, rk.stream);
        if (lw.exp_cnt > 0 && lw.exp_slab_base) {
          kern::launch_hy4_vtq_moe_grouped(rk.sc_lat_in, rk.sc_topk_idx, rk.sc_topk_w,
                                           M, Hy4Constants::kTopK,
                                           lw.exp_slab_base, lw.exp_e0, lw.exp_cnt,
                                           lw.exp_slab_bytes, lw.exp_type,
                                           rk.sc_lat_out, rk.sc_exp_mid,
                                           rk.sc_lat_act128, rk.sc_mid_act128,
                                           rk.sc_exp_counts, rk.sc_exp_offsets,
                                           rk.sc_exp_toks, rk.sc_exp_wts,
                                           lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
        } else if (M <= 16) {
          cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
        }
        kern::launch_f32_to_f16(rk.sc_lat_out, rk.sc_lat_out16, M * lat, rk.stream);
        dense_linear(lw.routed_up, rk.sc_lat_out16, rk.sc_sub, M, rk.cc, rk.stream);
        kern::launch_add_f16(rk.sc_sub, rk.sc_sub, rk.sc_shexp_out, M * D, rk.stream);
      }
    }

    if (only_rank >= 0) {
      emit_ar_f16_rmsnorm(M * D, ranks_[only_rank]->layers[l].ffn_post_norm);
    } else {
      for (int r = 0; r < W; ++r) ar_f16[r] = ranks_[r]->sc_sub;
      allreduce_f16_inplace(ar_f16, M * D);
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        cudaSetDevice(rk.device);
        kern::launch_rmsnorm_f16_inplace(rk.sc_sub, rk.layers[l].ffn_post_norm, M, D, eps, rk.stream);
      }
    }
    for (int r = r_beg; r < r_end; ++r) {
      auto& rk = *ranks_[r];
      cudaSetDevice(rk.device);
      kern::launch_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, rk.sc_post, M, D, rk.stream);
    }
  }

  const bool tp2_lm = (compute_logits && greedy_argmax && W == 2 && only_rank >= 0 &&
                       ranks_[1]->output_bf16 != nullptr && ranks_[1]->output_v_rows > 0 &&
                       ranks_[0]->sc_argmax_vals != nullptr && ranks_[1]->sc_argmax_vals != nullptr);
  if (tp2_lm) {
    auto& rk = *ranks_[only_rank];
    cudaSetDevice(rk.device);
    kern::launch_ihc_final_head(rk.sc_h4, rk.hc_head_fn, rk.hc_head_base, rk.hc_head_scale,
                                rk.output_norm, rk.sc_final_h, rk.sc_pre, M, D, eps, rk.stream);
    if (only_rank == 0) {
      cudaMemcpyAsync(slot_last_h_t_dev_[static_cast<size_t>(slot)], rk.sc_final_h + static_cast<size_t>(M - 1) * D,
                      D * sizeof(__half), cudaMemcpyDeviceToDevice, rk.stream);
    }
    const int n_out = all_row_logits ? M : 1;
    const __half* h_in = all_row_logits ? rk.sc_final_h : (rk.sc_final_h + static_cast<size_t>(M - 1) * D);
    const int v_rows = (only_rank == 0) ? ranks_[1]->output_v_offset : rk.output_v_rows;
    const int v_off = (only_rank == 0) ? 0 : rk.output_v_offset;
    kern::launch_linear_bf16_to_f32(h_in, rk.output_bf16, rk.sc_logits, n_out, v_rows, D, rk.stream);
    kern::launch_argmax_rows_val_idx_f32(rk.sc_logits, rk.sc_argmax_vals, rk.sc_argmax_ids,
                                         n_out, v_rows, v_off, rk.stream);
  } else if (compute_logits && (only_rank < 0 || only_rank == 0)) {
    auto& rk0 = *ranks_[0];
    cudaSetDevice(rk0.device);
    kern::launch_ihc_final_head(rk0.sc_h4, rk0.hc_head_fn, rk0.hc_head_base, rk0.hc_head_scale,
                                rk0.output_norm, rk0.sc_final_h, rk0.sc_pre, M, D, eps, rk0.stream);
    cudaMemcpyAsync(slot_last_h_t_dev_[static_cast<size_t>(slot)], rk0.sc_final_h + static_cast<size_t>(M - 1) * D,
                    D * sizeof(__half), cudaMemcpyDeviceToDevice, rk0.stream);
    const int n_out = all_row_logits ? M : 1;
    const __half* h_in = all_row_logits ? rk0.sc_final_h : (rk0.sc_final_h + static_cast<size_t>(M - 1) * D);
    kern::launch_linear_bf16_to_f32(h_in, rk0.output_bf16, rk0.sc_logits, n_out, vocab_size_, D, rk0.stream);
    if (greedy_argmax) {
      kern::launch_argmax_rows_f32(rk0.sc_logits, rk0.sc_argmax_ids, n_out, vocab_size_, rk0.stream);
    }
  }
}

void Hy4Engine::enqueue_rank_forward_small_m(int r, int slot, int M, bool compute_logits, bool all_row_logits) {
  auto& rk = *ranks_[r];
  const int W = static_cast<int>(ranks_.size());
  const int D = hidden_size_;
  const int lat = Hy4Constants::kMoeLatentDim;
  const int eff = Hy4Constants::kExpertFf;
  const float eps = Hy4Constants::kRmsEps;
  const size_t eng_layer_stride = static_cast<size_t>(M) * Hy4Constants::kEngramRowDim;
  const int max_new_groups = (M + 3) / 4 + 1;
  uint64_t seq = 0;
  const uint64_t ar_step = (W > 1) ? kern::hy4_lamport_chunks_f16(M * D) : 0ULL;

  // Fixed-pointer pinned HtoD DMA (100% CUDA Graph capturable!)
  cudaMemcpyAsync(rk.sc_emb, h_emb_pin_, static_cast<size_t>(M) * D * sizeof(__half),
                  cudaMemcpyHostToDevice, rk.stream);
  cudaMemcpyAsync(rk.sc_pos, h_pos_pin_, M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
  cudaMemcpyAsync(rk.sc_idx_meta, h_idx_meta_pin_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
  if (engram_.initialized) {
    cudaMemcpyAsync(rk.sc_eng_valid, h_eng_valid_pin_, M * sizeof(float), cudaMemcpyHostToDevice, rk.stream);
    cudaMemcpyAsync(rk.sc_eng_raw_4_flat, h_eng_raw_4_pin_,
                    4ULL * eng_layer_stride * sizeof(float), cudaMemcpyHostToDevice, rk.stream);
  }
  kern::launch_ihc_broadcast(rk.sc_emb, rk.sc_h4, M, D, rk.stream);

  for (int l = 0; l < n_layers_; ++l) {
    const auto& lw = rk.layers[l];
    auto& kv = rk.slot_kv[slot][l];

    // 2A) Engram
    const int e_idx = Hy4Constants::engram_layer_index(l);
    if (e_idx >= 0 && engram_.initialized && lw.has_engram) {
      const float* eng_raw_dev = rk.sc_eng_raw_4_flat + e_idx * eng_layer_stride;
      kern::launch_engram_lookup_norm(eng_raw_dev, lw.engram_lookup_norm, rk.sc_eng_valid,
                                      rk.sc_eng_r, M, rk.stream);
      dense_linear(lw.engram_kv, rk.sc_eng_r, rk.sc_eng_kv, M, rk.cc, rk.stream);
      kern::launch_engram_gate_delta(rk.sc_h4, rk.sc_eng_kv, lw.engram_kv_b, lw.engram_gate,
                                     lw.engram_pre_gamma, lw.engram_hc_scale, rk.sc_eng_valid,
                                     M, D, rk.stream);
    }

    // 2B) iHC Attn Pre + MLA
    kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                                 lw.attn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream, rk.sc_ihc_part);
    const float theta = lw.is_swa ? Hy4Constants::kRopeThetaSwa : Hy4Constants::kRopeThetaDsa;
    dense_linear(lw.wq_a, rk.sc_x, rk.sc_qr, M, rk.cc, rk.stream);
    kern::launch_rmsnorm_f16_inplace(rk.sc_qr, lw.attn_q_a_norm, M, Hy4Constants::kQLoraRank, eps, rk.stream);
    dense_linear(lw.wq_b, rk.sc_qr, rk.sc_q, M, rk.cc, rk.stream);
    kern::launch_split_q_nope_pe(rk.sc_q, rk.sc_q_nope, rk.sc_q_pe, M, lw.h_local,
                                 Hy4Constants::kQkNopeDim, Hy4Constants::kQkRopeDim, rk.stream);
    kern::launch_rope_trailing64_f16(rk.sc_q_pe, rk.sc_pos, M, lw.h_local,
                                     Hy4Constants::kQkRopeDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
    kern::launch_batched_head_q8p(rk.sc_q_nope, lw.wk_b.q8_i8, lw.wk_b.q8_s, rk.sc_q_abs,
                                  M, lw.h_local, Hy4Constants::kKvLoraRank, Hy4Constants::kQkNopeDim, rk.cc, rk.stream);

    dense_linear(lw.wkv_a_mqa, rk.sc_x, rk.sc_kv_raw, M, rk.cc, rk.stream);
    kern::launch_rmsnorm_kv_split(rk.sc_kv_raw, lw.attn_kv_a_norm, rk.sc_kv,
                                  M, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim, eps, rk.stream);
    kern::launch_rope_trailing64_f16(rk.sc_kv, rk.sc_pos, M, 1,
                                     Hy4Constants::kKvCacheDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
    kern::launch_kv_cache_write(rk.sc_kv, kv.kv_cache, rk.sc_pos, M, Hy4Constants::kKvCacheDim,
                                lw.is_swa ? swa_ring_cap_ : 0, rk.stream);

    if (lw.has_indexer) {
      dense_linear(lw.idx_q_b, rk.sc_qr, rk.sc_idx_q, M, rk.cc, rk.stream);
      kern::launch_rope_trailing64_f16(rk.sc_idx_q, rk.sc_pos, M, Hy4Constants::kIdxHeads,
                                       Hy4Constants::kIdxDim, Hy4Constants::kIdxRopeDim,
                                       Hy4Constants::kRopeThetaDsa, rk.stream);
      dense_linear(lw.idx_k, rk.sc_x, rk.sc_idx_k, M, rk.cc, rk.stream);
      kern::launch_rmsnorm_f16_inplace(rk.sc_idx_k, lw.idx_k_norm, M, Hy4Constants::kIdxDim, eps, rk.stream);
      kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_v, rk.sc_idx_iv, M, 128, 128, rk.stream);
      kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_g, rk.sc_idx_ig, M, 128, 128, rk.stream);
      kern::launch_scatter_idx_iv_ig(rk.sc_idx_iv, rk.sc_idx_ig, kv.idx_iv_ring, kv.idx_ig_ring,
                                     rk.sc_pos, M, 0, rk.stream);
      kern::launch_indexer_pool_groups_dev(kv.idx_iv_ring, kv.idx_ig_ring, lw.idx_comp_ape, lw.idx_comp_norm,
                                           kv.idx_pooled_k, rk.sc_idx_meta, max_new_groups, 0,
                                           eps, Hy4Constants::kRopeThetaDsa, rk.stream);
      kern::launch_linear_f32(rk.sc_x, lw.idx_proj, rk.sc_idx_w, M, Hy4Constants::kIdxHeads, D, rk.stream);
      kern::launch_scale_f32(rk.sc_idx_w, 1.0f / std::sqrt(2048.0f), M * Hy4Constants::kIdxHeads, rk.stream);
      kern::launch_indexer_score_topk_dev(rk.sc_idx_q, rk.sc_idx_w, kv.idx_pooled_k, rk.sc_pos,
                                          rk.sc_idx_scores, rk.sc_idx_meta + 1, max_idx_groups_,
                                          rk.sc_sel_groups, rk.sc_n_sel, M, rk.stream);
      if (r == 0 && kv.last_sel_groups) {
        cudaMemcpyAsync(kv.last_sel_groups,
                        rk.sc_sel_groups + static_cast<size_t>(M - 1) * Hy4Constants::kIdxPriorGroupTopK,
                        Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, rk.stream);
        if (all_row_logits) {
          const auto& dc = dfly_.config();
          for (int di = 0; di < 5; ++di) {
            if (dc.target_kv_layers[di] == l && verify_sel_groups_[di]) {
              cudaMemcpyAsync(verify_sel_groups_[di], rk.sc_sel_groups,
                              static_cast<size_t>(M) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t),
                              cudaMemcpyDeviceToDevice, rk.stream);
            }
          }
        }
      }
    }

    kern::launch_absorbed_mla_attn(rk.sc_q_abs, rk.sc_q_pe, kv.kv_cache, lw.attn_sinks,
                                   rk.sc_pos,
                                   lw.has_indexer ? rk.sc_sel_groups : nullptr,
                                   lw.has_indexer ? rk.sc_n_sel : nullptr,
                                   rk.sc_o_lat, M <= 8 ? rk.sc_split_attn : nullptr,
                                   M, lw.h_local, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim,
                                   Hy4Constants::kAttnScale, lw.is_swa, Hy4Constants::kSwaWindow,
                                   lw.is_swa ? swa_ring_cap_ : 0, rk.device, rk.cc, rk.stream, -1);

    kern::launch_batched_head_q8p(rk.sc_o_lat, lw.wv_b.q8_i8, lw.wv_b.q8_s, rk.sc_o,
                                  M, lw.h_local, Hy4Constants::kVHeadDim, Hy4Constants::kKvLoraRank, rk.cc, rk.stream);
    dense_linear(lw.wqkv_gate, rk.sc_x, rk.sc_gate, M, rk.cc, rk.stream);
    kern::launch_apply_sigmoid_gate_f16(rk.sc_o, rk.sc_gate, M * lw.h_local * Hy4Constants::kVHeadDim, rk.stream);
    dense_linear(lw.wo, rk.sc_o, rk.sc_sub, M, rk.cc, rk.stream);

    if (W > 1) {
      kern::launch_hy4_lamport_allreduce_f16(r, W, rk.sc_sub, rk.sc_sub, peer_lamport_f16_, M * D, seq, rk.stream);
      seq += ar_step;
    }

    kern::launch_rmsnorm_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, lw.attn_post_norm, rk.sc_post, M, D, eps, rk.stream);

    // 2C) iHC FFN Pre + L0 Dense OR L1..L41 LatentMoE + Fused Pre-AR routed_up+shexp Single FP16 AR!
    kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale,
                                 lw.ffn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream, rk.sc_ihc_part);

    if (lw.is_dense_mlp) {
      if (!lw.dense_gate.is_q4k && !lw.dense_up.is_q4k) {
        kern::launch_fused_gate_up_swiglu_q8p(
            rk.sc_x, lw.dense_gate.q8_i8, lw.dense_gate.q8_s,
            lw.dense_up.q8_i8, lw.dense_up.q8_s,
            rk.sc_ffn_g, rk.sc_ffn_g, rk.sc_ffn_u, M, lw.ff_local, D, 0.0f, rk.cc, rk.stream);
      } else {
        dense_linear(lw.dense_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
        dense_linear(lw.dense_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
      }
      dense_linear(lw.dense_down, rk.sc_ffn_g, rk.sc_sub, M, rk.cc, rk.stream);
    } else {
      dense_linear(lw.routed_down, rk.sc_x, rk.sc_lat_in, M, rk.cc, rk.stream);
      cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
      kern::launch_linear_f32(rk.sc_x, lw.moe_router, rk.sc_router_logits,
                              M, Hy4Constants::kNumExperts, D, rk.stream);
      kern::launch_latent_moe_router(rk.sc_router_logits, lw.moe_bias,
                                     rk.sc_topk_idx, rk.sc_topk_w,
                                     M, Hy4Constants::kNumExperts, Hy4Constants::kTopK,
                                     Hy4Constants::kRoutedScale, true, rk.stream);
      if (rk.exp_end > rk.exp_begin && rk.layer_exp_pool[l] != nullptr) {
        kern::launch_hy4_vtq_moe_gpu_grouped(
            rk.sc_lat_in, rk.sc_topk_idx, rk.sc_topk_w,
            M, Hy4Constants::kTopK, rk.exp_begin, rk.exp_end,
            rk.layer_exp_pool[l], exp_slab_bytes_, exp_ggml_type_,
            rk.sc_lat_out, rk.moe_gpu_scr,
            lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
      }
      if (!lw.shexp_gate.is_q4k && !lw.shexp_up.is_q4k) {
        kern::launch_fused_gate_up_swiglu_q8p(
            rk.sc_x, lw.shexp_gate.q8_i8, lw.shexp_gate.q8_s,
            lw.shexp_up.q8_i8, lw.shexp_up.q8_s,
            rk.sc_ffn_g, rk.sc_ffn_g, rk.sc_ffn_u, M, lw.ff_local, D, 0.0f, rk.cc, rk.stream);
      } else {
        dense_linear(lw.shexp_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
        dense_linear(lw.shexp_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
      }
      dense_linear(lw.shexp_down, rk.sc_ffn_g, rk.sc_shexp_out, M, rk.cc, rk.stream);
      // Linearity fusion: routed_up(sum_r lat_r) + sum_r shexp_r == sum_r (routed_up(lat_r) + shexp_r)!
      kern::launch_f32_to_f16(rk.sc_lat_out, rk.sc_lat_out16, M * lat, rk.stream);
      dense_linear(lw.routed_up, rk.sc_lat_out16, rk.sc_sub, M, rk.cc, rk.stream);
      kern::launch_add_f16(rk.sc_sub, rk.sc_sub, rk.sc_shexp_out, M * D, rk.stream);
    }

    if (W > 1) {
      kern::launch_hy4_lamport_allreduce_f16(r, W, rk.sc_sub, rk.sc_sub, peer_lamport_f16_, M * D, seq, rk.stream);
      seq += ar_step;
    }

    kern::launch_rmsnorm_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, lw.ffn_post_norm, rk.sc_post, M, D, eps, rk.stream);
  }

  // 3) Final Head + 6-GPU TP-Sharded lm_head (or Rank 0 full lm_head)
  if (compute_logits && (sharded_lm_head_ok_ || r == 0)) {
    kern::launch_ihc_final_head(rk.sc_h4, rk.hc_head_fn, rk.hc_head_base, rk.hc_head_scale,
                                rk.output_norm, rk.sc_final_h, rk.sc_pre, M, D, eps, rk.stream, rk.sc_ihc_part);
    if (r == 0) {
      cudaMemcpyAsync(slot_last_h_t_dev_[static_cast<size_t>(slot)], rk.sc_final_h + static_cast<size_t>(M - 1) * D,
                      D * sizeof(__half), cudaMemcpyDeviceToDevice, rk.stream);
    }
    const int n_out = all_row_logits ? M : 1;
    const __half* h_in = all_row_logits ? rk.sc_final_h : (rk.sc_final_h + static_cast<size_t>(M - 1) * D);
    if (sharded_lm_head_ok_) {
      kern::launch_linear_f16_to_f32(h_in, rk.output_shard_f16, rk.sc_logits_shard, n_out, rk.v_local, D, rk.cc, rk.stream);
    } else if (rk.output_f16) {
      kern::launch_linear_f16_to_f32(h_in, rk.output_f16, rk.sc_logits, n_out, vocab_size_, D, rk.cc, rk.stream);
    } else {
      kern::launch_linear_bf16_to_f32(h_in, rk.output_bf16, rk.sc_logits, n_out, vocab_size_, D, rk.stream);
    }
  }
}


bool Hy4Engine::forward_chunk(int slot, const int32_t* toks, int M, int start_pos,
                              bool compute_logits, bool all_row_logits, std::vector<float>* out_logits_host,
                              std::vector<int32_t>* out_argmax_host) {
  const int W = static_cast<int>(ranks_.size());
  const int D = hidden_size_;
  const int lat = Hy4Constants::kMoeLatentDim;
  const int eff = Hy4Constants::kExpertFf;
  const float eps = Hy4Constants::kRmsEps;

  // Volta sm_70 specialized multi-GPU (1..6x V100) Lamport + Hier6 + Batched VTQ TC + 6-GPU Sharded lm_head path!
  if (ranks_[0]->cc == 70) {
  // 1) Host embedding gather + positions + parallel 4-layer Engram gather into pinned memory BEFORE Layer 0!
  __half* emb_src = h_emb_pin_ ? h_emb_pin_ : h_emb_stage_.data();
  int32_t* pos_src = h_pos_pin_ ? h_pos_pin_ : h_pos_.data();
  float* eng_valid_src = h_eng_valid_pin_ ? h_eng_valid_pin_ : h_eng_valid_.data();

  if (M >= 64) {
    const int n_th = std::min(8, M / 16);
    std::vector<std::thread> ths;
    ths.reserve(n_th);
    for (int t = 0; t < n_th; ++t) {
      const int m0 = (M * t) / n_th;
      const int m1 = (M * (t + 1)) / n_th;
      ths.emplace_back([this, toks, emb_src, pos_src, start_pos, D, m0, m1]() {
        for (int m = m0; m < m1; ++m) {
          fetch_token_emb_f16(toks[m], emb_src + static_cast<size_t>(m) * D);
          pos_src[m] = start_pos + m;
        }
      });
    }
    for (auto& th : ths) th.join();
  } else {
    for (int m = 0; m < M; ++m) {
      fetch_token_emb_f16(toks[m], emb_src + static_cast<size_t>(m) * D);
      pos_src[m] = start_pos + m;
    }
  }

  const bool pregather_eng = engram_.initialized && (h_eng_raw_4_pin_ != nullptr) && (ranks_[0]->sc_eng_raw_4_flat != nullptr);
  if (engram_.initialized) {
    engram_.compute_hashes_slot(slot, toks, M, start_pos, nullptr,
                                h_eng_ids_.data(), eng_valid_src, /*preview_only=*/false);
    if (pregather_eng) {
      const size_t layer_stride = static_cast<size_t>(M) * Hy4Constants::kEngramRowDim;
      if (M >= 64 && !engram_.use_pread_mode) {
        std::vector<std::thread> ths;
        ths.reserve(16);
        for (int ei = 0; ei < 4; ++ei) {
          float* dst_l = h_eng_raw_4_pin_ + ei * layer_stride;
          for (int s = 0; s < 4; ++s) {
            const int m0 = (M * s) / 4;
            const int m1 = (M * (s + 1)) / 4;
            ths.emplace_back([this, ei, M, m0, m1, dst_l]() {
              engram_.gather_dequant_f32_range(ei, h_eng_ids_.data(), M, m0, m1, dst_l);
            });
          }
        }
        for (auto& th : ths) th.join();
      } else if (M >= 16) {
        std::thread ths[4];
        for (int ei = 0; ei < 4; ++ei) {
          ths[ei] = std::thread([this, ei, M, layer_stride]() {
            engram_.gather_dequant_f32(ei, h_eng_ids_.data(), M, h_eng_raw_4_pin_ + ei * layer_stride);
          });
        }
        for (int ei = 0; ei < 4; ++ei) ths[ei].join();
      } else {
        for (int ei = 0; ei < 4; ++ei) {
          engram_.gather_dequant_f32(ei, h_eng_ids_.data(), M, h_eng_raw_4_pin_ + ei * layer_stride);
        }
      }
    }
  }

  // FAST PATH (M <= 16, 100% VRAM): 6-Rank Parallel Persistent Worker Pool + Per-Rank CUDA Graphs!
  const bool can_graph_small_m =
      (M <= 16) && (stats_.cpu_cold_experts == 0) && all_ranks_have_router_ && exp_is_vtq_ &&
      (W == 1 || p2p_all_ok_) && (!engram_.initialized || pregather_eng) &&
      (h_emb_pin_ != nullptr) && (h_pos_pin_ != nullptr) && (h_idx_meta_pin_ != nullptr) &&
      (ranks_[0]->sc_idx_meta != nullptr);
  if (can_graph_small_m) {
    const int g_begin = (first_dsa_layer_ >= 0) ? ranks_[0]->slot_kv[slot][first_dsa_layer_].pooled_groups : 0;
    const int g_end_raw = (start_pos + M) / 4;
    const int g_end = std::max(g_begin, g_end_raw);
    h_idx_meta_pin_[0] = g_begin;
    h_idx_meta_pin_[1] = g_end;
    const int new_last_n_sel = std::min((start_pos + M - 1) / 4, Hy4Constants::kIdxPriorGroupTopK);
    for (int l = 0; l < n_layers_; ++l) {
      if (!ranks_[0]->layers[l].has_indexer) continue;
      for (int r = 0; r < W; ++r) {
        auto& kv = ranks_[r]->slot_kv[slot][l];
        kv.pooled_groups = g_end;
        if (r == 0 && kv.last_sel_groups) kv.last_n_sel = new_last_n_sel;
      }
    }

    const uint64_t gkey = (static_cast<uint64_t>(slot) << 32) |
                          (static_cast<uint64_t>(M) << 8) |
                          (compute_logits ? 2ULL : 0ULL) |
                          (all_row_logits ? 1ULL : 0ULL);
    auto& ge = v100_graph_cache_[gkey];
    if (!cuda_graphs_enabled_ && ge.state == 0) ge.state = -1;
    const int n_out = all_row_logits ? M : 1;
    bool all_argmax_ready = (compute_logits && out_argmax_host != nullptr && out_logits_host == nullptr && n_out <= 16);
    if (all_argmax_ready) {
      const int n_check = sharded_lm_head_ok_ ? W : 1;
      for (int rc = 0; rc < n_check; ++rc) {
        const auto& rkc = *ranks_[rc];
        if (!rkc.sc_argmax_val || !rkc.sc_argmax_idx || !rkc.h_argmax_val || !rkc.h_argmax_idx) {
          all_argmax_ready = false;
          break;
        }
      }
    }
    const bool fast_argmax = all_argmax_ready;
    const bool need_host_logits = compute_logits && (out_logits_host != nullptr || (out_argmax_host != nullptr && !fast_argmax));
    std::vector<float> tmp_logits_host;
    float* host_logits_dst = nullptr;
    if (need_host_logits) {
      if (out_logits_host) {
        out_logits_host->resize(static_cast<size_t>(n_out) * vocab_size_);
        host_logits_dst = out_logits_host->data();
      } else {
        tmp_logits_host.resize(static_cast<size_t>(n_out) * vocab_size_);
        host_logits_dst = tmp_logits_host.data();
      }
    }
    auto copy_logits_and_sync = [&](int r) {
      auto& rk = *ranks_[r];
      if (fast_argmax) {
        if (sharded_lm_head_ok_) {
          kern::launch_sharded_argmax_rows_f32(rk.sc_logits_shard, n_out, rk.v_local, rk.v_begin,
                                               rk.sc_argmax_val, rk.sc_argmax_idx, rk.stream);
          cudaMemcpyAsync(rk.h_argmax_val, rk.sc_argmax_val, static_cast<size_t>(n_out) * sizeof(float),
                          cudaMemcpyDeviceToHost, rk.stream);
          cudaMemcpyAsync(rk.h_argmax_idx, rk.sc_argmax_idx, static_cast<size_t>(n_out) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, rk.stream);
        } else if (r == 0) {
          kern::launch_sharded_argmax_rows_f32(rk.sc_logits, n_out, vocab_size_, 0,
                                               rk.sc_argmax_val, rk.sc_argmax_idx, rk.stream);
          cudaMemcpyAsync(rk.h_argmax_val, rk.sc_argmax_val, static_cast<size_t>(n_out) * sizeof(float),
                          cudaMemcpyDeviceToHost, rk.stream);
          cudaMemcpyAsync(rk.h_argmax_idx, rk.sc_argmax_idx, static_cast<size_t>(n_out) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, rk.stream);
        }
      } else if (need_host_logits && host_logits_dst != nullptr) {
        if (sharded_lm_head_ok_) {
          if (n_out == 1) {
            cudaMemcpyAsync(host_logits_dst + rk.v_begin, rk.sc_logits_shard,
                            static_cast<size_t>(rk.v_local) * sizeof(float),
                            cudaMemcpyDeviceToHost, rk.stream);
          } else {
            cudaMemcpy2DAsync(host_logits_dst + rk.v_begin,
                              static_cast<size_t>(vocab_size_) * sizeof(float),
                              rk.sc_logits_shard,
                              static_cast<size_t>(rk.v_local) * sizeof(float),
                              static_cast<size_t>(rk.v_local) * sizeof(float),
                              static_cast<size_t>(n_out),
                              cudaMemcpyDeviceToHost, rk.stream);
          }
        } else if (r == 0) {
          cudaMemcpyAsync(host_logits_dst, rk.sc_logits,
                          static_cast<size_t>(n_out) * vocab_size_ * sizeof(float),
                          cudaMemcpyDeviceToHost, rk.stream);
        }
      }
      cudaStreamSynchronize(rk.stream);
    };

    if (ge.state == 2) {
      // Steady-state parallel 6-GPU CUDA Graph Replay!
      run_parallel_ranks([&](int r) {
        cudaGraphLaunch(ge.execs[r], ranks_[r]->stream);
        copy_logits_and_sync(r);
      });
    } else if (ge.state == 1) {
      // Capture per-rank graphs sequentially (zero host mutex contention), then launch in parallel!
      bool cap_ok = true;
      ge.execs.assign(W, nullptr);
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        cudaSetDevice(rk.device);
        cudaStreamSynchronize(rk.stream);
        if (cudaStreamBeginCapture(rk.stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
          cap_ok = false;
          break;
        }
        enqueue_rank_forward_small_m(r, slot, M, compute_logits, all_row_logits);
        cudaGraph_t gr = nullptr;
        if (cudaStreamEndCapture(rk.stream, &gr) != cudaSuccess || !gr) {
          cap_ok = false;
          break;
        }
        cudaGraphExec_t ex = nullptr;
        const cudaError_t ic = cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0);
        cudaGraphDestroy(gr);
        if (ic != cudaSuccess || !ex) {
          cap_ok = false;
          break;
        }
        ge.execs[r] = ex;
      }
      if (cap_ok) {
        ge.state = 2;
        std::fprintf(stderr, "[hy4] CUDA Graph captured (slot=%d, M=%d, W=%d, logits=%d, all_rows=%d)\n",
                     slot, M, W, compute_logits ? 1 : 0, all_row_logits ? 1 : 0);
        run_parallel_ranks([&](int r) {
          cudaGraphLaunch(ge.execs[r], ranks_[r]->stream);
          copy_logits_and_sync(r);
        });
      } else {
        for (int r = 0; r < W; ++r) {
          if (ge.execs[r]) {
            cudaSetDevice(ranks_[r]->device);
            cudaGraphExecDestroy(ge.execs[r]);
            ge.execs[r] = nullptr;
          }
        }
        ge.execs.clear();
        ge.state = -1;
        std::fprintf(stderr, "[hy4] CUDA Graph capture FAILED (slot=%d, M=%d, W=%d): %s — falling back to parallel eager\n",
                     slot, M, W, cudaGetErrorString(cudaPeekAtLastError()));
        // Clear any capture error and run eager parallel fallback
        for (int r = 0; r < W; ++r) { cudaSetDevice(ranks_[r]->device); (void)cudaGetLastError(); }
        run_parallel_ranks([&](int r) {
          enqueue_rank_forward_small_m(r, slot, M, compute_logits, all_row_logits);
          copy_logits_and_sync(r);
        });
      }
    } else {
      // First invocation (warmup) or graph-disabled fallback: parallel eager enqueue!
      run_parallel_ranks([&](int r) {
        enqueue_rank_forward_small_m(r, slot, M, compute_logits, all_row_logits);
        copy_logits_and_sync(r);
      });
      if (ge.state == 0) ge.state = 1;
    }

    if (fast_argmax) {
      out_argmax_host->resize(static_cast<size_t>(n_out));
      const int n_red = sharded_lm_head_ok_ ? W : 1;
      for (int m = 0; m < n_out; ++m) {
        float bv = ranks_[0]->h_argmax_val[m];
        int32_t bi = ranks_[0]->h_argmax_idx[m];
        for (int r = 1; r < n_red; ++r) {
          const float rv = ranks_[r]->h_argmax_val[m];
          const int32_t ri = ranks_[r]->h_argmax_idx[m];
          if (rv > bv || (rv == bv && ri < bi)) { bv = rv; bi = ri; }
        }
        (*out_argmax_host)[static_cast<size_t>(m)] = bi;
      }
    } else if (compute_logits && out_argmax_host != nullptr && host_logits_dst != nullptr) {
      out_argmax_host->resize(static_cast<size_t>(n_out));
      for (int m = 0; m < n_out; ++m) {
        const float* row = host_logits_dst + static_cast<size_t>(m) * vocab_size_;
        float bv = -FLT_MAX;
        int32_t bi = 0;
        for (int v = 0; v < vocab_size_; ++v) {
          if (row[v] > bv) { bv = row[v]; bi = v; }
        }
        (*out_argmax_host)[static_cast<size_t>(m)] = bi;
      }
    }
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      const cudaError_t cerr = cudaGetLastError();
      if (cerr != cudaSuccess) {
        std::fprintf(stderr, "[hy4] CUDA error on rank %d (dev %d): %s\n",
                     r, ranks_[r]->device, cudaGetErrorString(cerr));
        return false;
      }
    }
    return true;
  }

    // Copy embeddings + positions + all 4 Engram layers ONCE to all ranks & broadcast to 4 iHC streams
  const size_t eng_layer_stride = static_cast<size_t>(M) * Hy4Constants::kEngramRowDim;
  for (int r = 0; r < W; ++r) {
    auto& rk = *ranks_[r];
    cudaSetDevice(rk.device);
    cudaMemcpyAsync(rk.sc_emb, emb_src, static_cast<size_t>(M) * D * sizeof(__half),
                    cudaMemcpyHostToDevice, rk.stream);
    cudaMemcpyAsync(rk.sc_pos, pos_src, M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
    if (engram_.initialized) {
      cudaMemcpyAsync(rk.sc_eng_valid, eng_valid_src, M * sizeof(float), cudaMemcpyHostToDevice, rk.stream);
      if (pregather_eng) {
        cudaMemcpyAsync(rk.sc_eng_raw_4_flat, h_eng_raw_4_pin_,
                        4ULL * eng_layer_stride * sizeof(float),
                        cudaMemcpyHostToDevice, rk.stream);
      }
    }
    kern::launch_ihc_broadcast(rk.sc_emb, rk.sc_h4, M, D, rk.stream);
  }

  // 2) 42 Transformer Layers
  std::vector<__half*> ar_f16(W);

  for (int l = 0; l < n_layers_; ++l) {
    // 2A) 0-VRAM Engram (layers 1, 11, 21, 31 — runs BEFORE hc_attn.pre!)
    const int e_idx = Hy4Constants::engram_layer_index(l);
    if (e_idx >= 0 && engram_.initialized && ranks_[0]->layers[l].has_engram) {
      if (!pregather_eng) {
        engram_.gather_dequant_f32(e_idx, h_eng_ids_.data(), M, h_eng_raw_.data());
      }
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        const float* eng_raw_dev = pregather_eng ? (rk.sc_eng_raw_4_flat + e_idx * eng_layer_stride) : rk.sc_eng_raw;
        if (!pregather_eng) {
          cudaMemcpyAsync(rk.sc_eng_raw, h_eng_raw_.data(),
                          eng_layer_stride * sizeof(float),
                          cudaMemcpyHostToDevice, rk.stream);
        }
        kern::launch_engram_lookup_norm(eng_raw_dev, lw.engram_lookup_norm, rk.sc_eng_valid,
                                        rk.sc_eng_r, M, rk.stream);
        dense_linear(lw.engram_kv, rk.sc_eng_r, rk.sc_eng_kv, M, rk.cc, rk.stream);
        kern::launch_engram_gate_delta(rk.sc_h4, rk.sc_eng_kv, lw.engram_kv_b, lw.engram_gate,
                                       lw.engram_pre_gamma, lw.engram_hc_scale, rk.sc_eng_valid,
                                       M, D, rk.stream);
      }
    }

    // 2B) iHC Attn Pre + RMSNorm + Hybrid Gated-MLA + Compressed Indexer
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      auto& kv = rk.slot_kv[slot][l];
      cudaSetDevice(rk.device);

      kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                                   lw.attn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream, rk.sc_ihc_part);

      // Q path
      dense_linear(lw.wq_a, rk.sc_x, rk.sc_qr, M, rk.cc, rk.stream);
      kern::launch_rmsnorm_f16_inplace(rk.sc_qr, lw.attn_q_a_norm, M, Hy4Constants::kQLoraRank, eps, rk.stream);
      dense_linear(lw.wq_b, rk.sc_qr, rk.sc_q, M, rk.cc, rk.stream);
      kern::launch_split_q_nope_pe(rk.sc_q, rk.sc_q_nope, rk.sc_q_pe, M, lw.h_local,
                                   Hy4Constants::kQkNopeDim, Hy4Constants::kQkRopeDim, rk.stream);
      const float theta = lw.is_swa ? Hy4Constants::kRopeThetaSwa : Hy4Constants::kRopeThetaDsa;
      kern::launch_rope_trailing64_f16(rk.sc_q_pe, rk.sc_pos, M, lw.h_local,
                                       Hy4Constants::kQkRopeDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_batched_head_q8p(rk.sc_q_nope, lw.wk_b.q8_i8, lw.wk_b.q8_s,
                                    rk.sc_q_abs, M, lw.h_local, Hy4Constants::kKvLoraRank,
                                    Hy4Constants::kQkNopeDim, rk.cc, rk.stream);

      // Compressed KV path (576 = 512 latent + 64 RoPE)
      dense_linear(lw.wkv_a_mqa, rk.sc_x, rk.sc_kv_raw, M, rk.cc, rk.stream);
      kern::launch_rmsnorm_kv_split(rk.sc_kv_raw, lw.attn_kv_a_norm, rk.sc_kv,
                                    M, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim, eps, rk.stream);
      kern::launch_rope_trailing64_f16(rk.sc_kv, rk.sc_pos, M, 1,
                                       Hy4Constants::kKvCacheDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_kv_cache_write(rk.sc_kv, kv.kv_cache, rk.sc_pos, M, Hy4Constants::kKvCacheDim,
                                  lw.is_swa ? swa_ring_cap_ : 0, rk.stream);

      // Compressed DSA Indexer (12 DSA layers)
      if (lw.has_indexer) {
        dense_linear(lw.idx_q_b, rk.sc_qr, rk.sc_idx_q, M, rk.cc, rk.stream);
        kern::launch_rope_trailing64_f16(rk.sc_idx_q, rk.sc_pos, M, Hy4Constants::kIdxHeads,
                                         Hy4Constants::kIdxDim, Hy4Constants::kIdxRopeDim,
                                         Hy4Constants::kRopeThetaDsa, rk.stream);
        dense_linear(lw.idx_k, rk.sc_x, rk.sc_idx_k, M, rk.cc, rk.stream);
        kern::launch_rmsnorm_f16_inplace(rk.sc_idx_k, lw.idx_k_norm, M, Hy4Constants::kIdxDim, eps, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_v, rk.sc_idx_iv, M, 128, 128, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_g, rk.sc_idx_ig, M, 128, 128, rk.stream);
        kern::launch_scatter_idx_iv_ig(rk.sc_idx_iv, rk.sc_idx_ig, kv.idx_iv_ring, kv.idx_ig_ring,
                                       rk.sc_pos, M, 0, rk.stream);
        const int g_end = (start_pos + M) / 4;
        if (g_end > kv.pooled_groups) {
          kern::launch_indexer_pool_groups(kv.idx_iv_ring, kv.idx_ig_ring, lw.idx_comp_ape, lw.idx_comp_norm,
                                           kv.idx_pooled_k, kv.pooled_groups, g_end, 0,
                                           eps, Hy4Constants::kRopeThetaDsa, rk.stream);
          kv.pooled_groups = g_end;
        }
        kern::launch_linear_f32(rk.sc_x, lw.idx_proj, rk.sc_idx_w, M, Hy4Constants::kIdxHeads, D, rk.stream);
        kern::launch_scale_f32(rk.sc_idx_w, 1.0f / std::sqrt(2048.0f), M * Hy4Constants::kIdxHeads, rk.stream);
        kern::launch_indexer_score_topk(rk.sc_idx_q, rk.sc_idx_w, kv.idx_pooled_k, rk.sc_pos,
                                        rk.sc_idx_scores, kv.pooled_groups,
                                        rk.sc_sel_groups, rk.sc_n_sel, M, rk.stream);
        if (r == 0 && kv.last_sel_groups) {
          cudaMemcpyAsync(kv.last_sel_groups,
                          rk.sc_sel_groups + static_cast<size_t>(M - 1) * Hy4Constants::kIdxPriorGroupTopK,
                          Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, rk.stream);
          kv.last_n_sel = std::min((start_pos + M - 1) / 4, Hy4Constants::kIdxPriorGroupTopK);
          if (all_row_logits) {
            const auto& dc = dfly_.config();
            for (int di = 0; di < 5; ++di) {
              if (dc.target_kv_layers[di] == l && verify_sel_groups_[di]) {
                cudaMemcpyAsync(verify_sel_groups_[di], rk.sc_sel_groups,
                                static_cast<size_t>(M) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, rk.stream);
              }
            }
          }
        }
      }

      // Absorbed Split-K FlashMLA + Raw-Logit Learnable Sink (Ada L2 pinning on SWA!)
      kern::launch_absorbed_mla_attn(rk.sc_q_abs, rk.sc_q_pe, kv.kv_cache, lw.attn_sinks,
                                     rk.sc_pos,
                                     lw.has_indexer ? rk.sc_sel_groups : nullptr,
                                     lw.has_indexer ? rk.sc_n_sel : nullptr,
                                     rk.sc_o_lat, M <= 8 ? rk.sc_split_attn : nullptr,
                                     M, lw.h_local, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim,
                                     Hy4Constants::kAttnScale, lw.is_swa, Hy4Constants::kSwaWindow,
                                     lw.is_swa ? swa_ring_cap_ : 0, rk.device, rk.cc, rk.stream, start_pos);

      // Expand V + Elementwise Sigmoid Gate (reads post-attn_norm sc_x!) + O_proj (TP partial)
      kern::launch_batched_head_q8p(rk.sc_o_lat, lw.wv_b.q8_i8, lw.wv_b.q8_s,
                                    rk.sc_o, M, lw.h_local, Hy4Constants::kVHeadDim,
                                    Hy4Constants::kKvLoraRank, rk.cc, rk.stream);
      dense_linear(lw.wqkv_gate, rk.sc_x, rk.sc_gate, M, rk.cc, rk.stream);
      kern::launch_apply_sigmoid_gate_f16(rk.sc_o, rk.sc_gate, M * lw.h_local * Hy4Constants::kVHeadDim, rk.stream);
      dense_linear(lw.wo, rk.sc_o, rk.sc_sub, M, rk.cc, rk.stream);
      ar_f16[r] = rk.sc_sub;
    }

    // AllReduce attention partial across TP ranks -> Sandwich post_attention_norm -> iHC post add
    allreduce_f16_inplace(ar_f16, M * D);
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, lw.attn_post_norm, rk.sc_post, M, D, eps, rk.stream);
    }

    // 2C) iHC FFN Pre + RMSNorm + L0 Dense SwiGLU OR L1..L41 LatentMoE + Shared Expert
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale,
                                   lw.ffn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream, rk.sc_ihc_part);
    }

    if (ranks_[0]->layers[l].is_dense_mlp) {
      // L0 Dense SwiGLU (13824, UNCLAMPED!)
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        if (!lw.dense_gate.is_q4k && !lw.dense_up.is_q4k) {
          kern::launch_fused_gate_up_swiglu_q8p(
              rk.sc_x, lw.dense_gate.q8_i8, lw.dense_gate.q8_s,
              lw.dense_up.q8_i8, lw.dense_up.q8_s,
              rk.sc_ffn_g, rk.sc_ffn_g, rk.sc_ffn_u, M, lw.ff_local, D, 0.0f, rk.cc, rk.stream);
        } else {
          dense_linear(lw.dense_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
          dense_linear(lw.dense_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
          kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        }
        dense_linear(lw.dense_down, rk.sc_ffn_g, rk.sc_sub, M, rk.cc, rk.stream);
        ar_f16[r] = rk.sc_sub;
      }
      allreduce_f16_inplace(ar_f16, M * D);
    } else {
      // L1..L41 LatentMoE (3072->1536->512E Top-16 clamped 10.0->1536->3072) + Unclamped Shared Expert!
      // Fast Path 1: 100% On-GPU Zero-Sync Grouped VTQ MoE (M <= 16, 100% VRAM residency!)
      const bool use_gpu_grouped = (stats_.cpu_cold_experts == 0) && all_ranks_have_router_ && exp_is_vtq_ && (M <= 16);
      bool all_prefill_vtq_ready =
          (!use_gpu_grouped) && (stats_.cpu_cold_experts == 0) && all_ranks_have_router_ && exp_is_vtq_ &&
          kern::hy4_vtq_moe_batched_sm70_supported(exp_ggml_type_);
      for (int r = 0; r < W && all_prefill_vtq_ready; ++r) {
        const auto& rkc = *ranks_[r];
        if (rkc.cc != 70 || !rkc.sc_prefill_cnt || !rkc.sc_prefill_cur ||
            !rkc.sc_moe_tasks || !rkc.sc_moe_inter_f32 || M * Hy4Constants::kTopK > rkc.sc_moe_inter_cap) {
          all_prefill_vtq_ready = false;
        }
      }
      const bool use_gpu_prefill_vtq = all_prefill_vtq_ready;
      bool fast_moe_done = false;
      if (use_gpu_grouped || use_gpu_prefill_vtq) {
        bool fast_ok = true;
        for (int r = 0; r < W; ++r) {
          auto& rk = *ranks_[r];
          const auto& lw = rk.layers[l];
          cudaSetDevice(rk.device);
          dense_linear(lw.routed_down, rk.sc_x, rk.sc_lat_in, M, rk.cc, rk.stream);
          cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
          kern::launch_linear_f32(rk.sc_x, lw.moe_router, rk.sc_router_logits,
                                  M, Hy4Constants::kNumExperts, D, rk.stream);
          kern::launch_latent_moe_router(rk.sc_router_logits, lw.moe_bias,
                                         rk.sc_topk_idx, rk.sc_topk_w,
                                         M, Hy4Constants::kNumExperts, Hy4Constants::kTopK,
                                         Hy4Constants::kRoutedScale, true, rk.stream);
          if (rk.exp_end > rk.exp_begin && rk.layer_exp_pool[l] != nullptr) {
            if (use_gpu_grouped) {
              kern::launch_hy4_vtq_moe_gpu_grouped(
                  rk.sc_lat_in, rk.sc_topk_idx, rk.sc_topk_w,
                  M, Hy4Constants::kTopK, rk.exp_begin, rk.exp_end,
                  rk.layer_exp_pool[l], exp_slab_bytes_, exp_ggml_type_,
                  rk.sc_lat_out, rk.moe_gpu_scr,
                  lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
            } else {
              // Zero-Sync On-GPU Prefill Bucketing + Volta TC Batched VTQ MoE (ZERO cudaStreamSynchronize!)
              kern::launch_hy4_prefill_moe_bucket_gpu(
                  rk.sc_topk_idx, rk.sc_topk_w, M, Hy4Constants::kTopK,
                  rk.exp_begin, rk.exp_end, rk.layer_exp_pool[l], exp_slab_bytes_,
                  rk.sc_prefill_cnt, rk.sc_prefill_cur,
                  rk.sc_exp_toks, rk.sc_exp_wts, rk.sc_moe_tasks, rk.stream);
              const bool ok_batched = kern::launch_hy4_vtq_moe_batched_sm70(
                  rk.sc_lat_in, rk.sc_exp_toks, rk.sc_exp_wts,
                  rk.sc_moe_tasks, rk.exp_end - rk.exp_begin,
                  (M >= 64 ? 32 : 16), M * Hy4Constants::kTopK, M, exp_ggml_type_,
                  rk.sc_lat_out, rk.sc_moe_inter_f32,
                  lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
              if (!ok_batched) {
                fast_ok = false;
                break;
              }
            }
          }
          // Shared expert (unclamped!) on same stream, zero host sync!
          if (!lw.shexp_gate.is_q4k && !lw.shexp_up.is_q4k) {
            kern::launch_fused_gate_up_swiglu_q8p(
                rk.sc_x, lw.shexp_gate.q8_i8, lw.shexp_gate.q8_s,
                lw.shexp_up.q8_i8, lw.shexp_up.q8_s,
                rk.sc_ffn_g, rk.sc_ffn_g, rk.sc_ffn_u, M, lw.ff_local, D, 0.0f, rk.cc, rk.stream);
          } else {
            dense_linear(lw.shexp_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
            dense_linear(lw.shexp_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
            kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
          }
          dense_linear(lw.shexp_down, rk.sc_ffn_g, rk.sc_shexp_out, M, rk.cc, rk.stream);
        }
        fast_moe_done = fast_ok;
      }
      if (!fast_moe_done) {
        // Step 1: Router on rank 0 + Latent down projection + Shared expert TP slice on all ranks!
        for (int r = 0; r < W; ++r) {
          auto& rk = *ranks_[r];
          const auto& lw = rk.layers[l];
          cudaSetDevice(rk.device);
          dense_linear(lw.routed_down, rk.sc_x, rk.sc_lat_in, M, rk.cc, rk.stream);
          cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
          if (r == 0) {
            kern::launch_linear_f32(rk.sc_x, lw.moe_router, rk.sc_router_logits,
                                    M, Hy4Constants::kNumExperts, D, rk.stream);
            kern::launch_latent_moe_router(rk.sc_router_logits, lw.moe_bias,
                                           rk.sc_topk_idx, rk.sc_topk_w,
                                           M, Hy4Constants::kNumExperts, Hy4Constants::kTopK,
                                           Hy4Constants::kRoutedScale, true, rk.stream);
            cudaMemcpyAsync(h_topk_idx_.data(), rk.sc_topk_idx,
                            static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, rk.stream);
            cudaMemcpyAsync(h_topk_w_.data(), rk.sc_topk_w,
                            static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(float),
                            cudaMemcpyDeviceToHost, rk.stream);
          }
          // Overlap shared expert (unclamped!) while router D2H finishes
          if (!lw.shexp_gate.is_q4k && !lw.shexp_up.is_q4k) {
            kern::launch_fused_gate_up_swiglu_q8p(
                rk.sc_x, lw.shexp_gate.q8_i8, lw.shexp_gate.q8_s,
                lw.shexp_up.q8_i8, lw.shexp_up.q8_s,
                rk.sc_ffn_g, rk.sc_ffn_g, rk.sc_ffn_u, M, lw.ff_local, D, 0.0f, rk.cc, rk.stream);
          } else {
            dense_linear(lw.shexp_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
            dense_linear(lw.shexp_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
            kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
          }
          dense_linear(lw.shexp_down, rk.sc_ffn_g, rk.sc_shexp_out, M, rk.cc, rk.stream);
        }

        cudaSetDevice(ranks_[0]->device);
        cudaStreamSynchronize(ranks_[0]->stream);

        // Group routed (token, weight) pairs by expert_id
        std::vector<std::vector<int32_t>> exp_toks(Hy4Constants::kNumExperts);
        std::vector<std::vector<float>> exp_wts(Hy4Constants::kNumExperts);
        std::vector<int> active_exps;
        active_exps.reserve(M * Hy4Constants::kTopK);
        bool any_cold = false;
        for (int m = 0; m < M; ++m) {
          for (int k = 0; k < Hy4Constants::kTopK; ++k) {
            const int e = h_topk_idx_[m * Hy4Constants::kTopK + k];
            const float wt = h_topk_w_[m * Hy4Constants::kTopK + k];
            if (e < 0 || e >= Hy4Constants::kNumExperts) continue;
            if (exp_toks[e].empty()) active_exps.push_back(e);
            exp_toks[e].push_back(m);
            exp_wts[e].push_back(wt);
            if (experts_[l][e].owner_rank < 0) any_cold = true;
          }
        }

        // If any cold experts triggered, pull sc_lat_in [M, 1536] FP16 to host ONCE and launch CPU AVX2 asynchronously!
        std::future<void> cold_fut;
        if (any_cold) {
          cudaSetDevice(ranks_[0]->device);
          cudaMemcpyAsync(h_lat_in16_.data(), ranks_[0]->sc_lat_in,
                          static_cast<size_t>(M) * lat * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost, ranks_[0]->stream);
          cudaStreamSynchronize(ranks_[0]->stream);
          for (int i = 0; i < M * lat; ++i) h_lat_in_[i] = f16_u16_to_f32(h_lat_in16_[i]);

          std::vector<Hy4CpuExpertJob> cold_jobs;
          cold_jobs.reserve(active_exps.size());
          for (int e : active_exps) {
            const auto& ep = experts_[l][e];
            if (ep.owner_rank >= 0) continue;
            Hy4CpuExpertJob jb{};
            jb.w_gate = ep.host_gate;
            jb.w_up = ep.host_up;
            jb.w_down = ep.host_down;
            jb.gate_type = ep.ggml_type;
            jb.up_type = ep.ggml_type;
            jb.down_type = ep.ggml_type;
            jb.toks = exp_toks[e].data();
            jb.wts = exp_wts[e].data();
            jb.n_tok = static_cast<int>(exp_toks[e].size());
            jb.packed_vtq_slab = ep.gpu_slab;
            cold_jobs.push_back(jb);
          }
          cold_fut = std::async(std::launch::async, [this, M, lat, eff, jobs = std::move(cold_jobs)]() {
            run_hy4_cold_experts_cpu(h_lat_in_.data(), h_lat_in16_.data(), M,
                                     jobs.data(), static_cast<int>(jobs.size()),
                                     lat, eff, Hy4Constants::kSwigluLimit,
                                     h_lat_cold_out_.data(), /*accumulate=*/false, cfg_.cpu_moe_threads);
          });
        }

        // Launch GPU-resident hot experts across all ranks (Volta TC batched VTQ for Prefill!)
        const size_t rank_flat_stride = static_cast<size_t>(max_batch_) * Hy4Constants::kTopK;
        for (int r = 0; r < W; ++r) {
          auto& rk = *ranks_[r];
          cudaSetDevice(rk.device);
          int32_t* r_toks = (h_flat_exp_toks_pin_ ? h_flat_exp_toks_pin_ : h_flat_exp_toks_.data()) +
                            static_cast<size_t>(r) * rank_flat_stride;
          float* r_wts = (h_flat_exp_wts_pin_ ? h_flat_exp_wts_pin_ : h_flat_exp_wts_.data()) +
                         static_cast<size_t>(r) * rank_flat_stride;
          kern::Hy4BatchedExpertTask* r_tasks =
              h_moe_tasks_pin_ ? (h_moe_tasks_pin_ + static_cast<size_t>(r) * Hy4Constants::kNumExperts) : nullptr;
          int flat_n = 0;
          int n_tasks = 0;
          int max_nt = 0;
          std::vector<std::pair<int, int>> rank_jobs;
          for (int e : active_exps) {
            if (experts_[l][e].owner_rank != r) continue;
            const int nt = static_cast<int>(exp_toks[e].size());
            rank_jobs.push_back({e, flat_n});
            if (r_tasks) {
              r_tasks[n_tasks++] = kern::Hy4BatchedExpertTask{experts_[l][e].gpu_slab, flat_n, nt, flat_n};
            }
            max_nt = std::max(max_nt, nt);
            std::memcpy(r_toks + flat_n, exp_toks[e].data(), nt * sizeof(int32_t));
            std::memcpy(r_wts + flat_n, exp_wts[e].data(), nt * sizeof(float));
            flat_n += nt;
          }
          if (flat_n > 0) {
            cudaMemcpyAsync(rk.sc_exp_toks, r_toks, flat_n * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
            cudaMemcpyAsync(rk.sc_exp_wts, r_wts, flat_n * sizeof(float), cudaMemcpyHostToDevice, rk.stream);
            bool batched_done = false;
            if (exp_is_vtq_ && rk.cc == 70 && r_tasks && rk.sc_moe_tasks && rk.sc_moe_inter_f32 &&
                flat_n <= rk.sc_moe_inter_cap && n_tasks > 0) {
              cudaMemcpyAsync(rk.sc_moe_tasks, r_tasks,
                              static_cast<size_t>(n_tasks) * sizeof(kern::Hy4BatchedExpertTask),
                              cudaMemcpyHostToDevice, rk.stream);
              batched_done = kern::launch_hy4_vtq_moe_batched_sm70(
                  rk.sc_lat_in, rk.sc_exp_toks, rk.sc_exp_wts,
                  rk.sc_moe_tasks, n_tasks, max_nt, flat_n, M, exp_ggml_type_,
                  rk.sc_lat_out, rk.sc_moe_inter_f32,
                  lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
            }
            if (!batched_done) {
              for (const auto& [e, off] : rank_jobs) {
                const auto& ep = experts_[l][e];
                const int nt = static_cast<int>(exp_toks[e].size());
                if (quant::vtq::is_vtq(static_cast<int>(ep.ggml_type))) {
                  kern::launch_hy4_vtq_expert_accum(rk.sc_lat_in, rk.sc_exp_toks + off, rk.sc_exp_wts + off, nt,
                                                    ep.gpu_slab, ep.ggml_type,
                                                    rk.sc_lat_out, rk.sc_exp_mid,
                                                    lat, eff, Hy4Constants::kSwigluLimit, rk.cc, rk.stream);
                } else if (static_cast<GgmlType>(ep.ggml_type) == GgmlType::Q4_K) {
                  const size_t mb = static_cast<size_t>(eff) * static_cast<size_t>(lat / 256) * 144;
                  kern::launch_hy4_q4k_expert_accum(rk.sc_lat_in, rk.sc_exp_toks + off, rk.sc_exp_wts + off, nt,
                                                    ep.gpu_slab, ep.gpu_slab + mb, ep.gpu_slab + 2 * mb,
                                                    rk.sc_lat_out, rk.sc_exp_mid,
                                                    lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
                } else {
                  const size_t mi = static_cast<size_t>(eff) * lat;
                  const size_t ms = static_cast<size_t>(eff) * (lat / 32);
                  kern::launch_hy4_q8p_expert_accum(rk.sc_lat_in, rk.sc_exp_toks + off, rk.sc_exp_wts + off, nt,
                                                    ep.gpu_q8_i8, ep.gpu_q8_s,
                                                    ep.gpu_q8_i8 + mi, ep.gpu_q8_s + ms,
                                                    ep.gpu_q8_i8 + 2 * mi, ep.gpu_q8_s + 2 * ms,
                                                    rk.sc_lat_out, rk.sc_exp_mid,
                                                    lat, eff, Hy4Constants::kSwigluLimit, rk.cc, rk.stream);
                }
              }
            }
          }
        }

        // Join CPU cold experts and add onto rank 0 before AllReduce of 1536-dim latent output!
        if (any_cold) {
          cold_fut.wait();
          cudaSetDevice(ranks_[0]->device);
          cudaMemcpyAsync(ranks_[0]->sc_eng_raw, h_lat_cold_out_.data(),
                          static_cast<size_t>(M) * lat * sizeof(float),
                          cudaMemcpyHostToDevice, ranks_[0]->stream);
          kern::launch_add_f32_inplace(ranks_[0]->sc_lat_out, ranks_[0]->sc_eng_raw, M * lat, ranks_[0]->stream);
          if (W == 1) cudaStreamSynchronize(ranks_[0]->stream);
        }
      }

      // Linearity fusion: routed_up(sum_r lat_r) + sum_r shexp_r == sum_r (routed_up(lat_r) + shexp_r)!
      // Eliminates 41 full FP32 Hierarchical DMA AllReduces in Prefill and halves Decode MoE AR traffic!
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        kern::launch_f32_to_f16(rk.sc_lat_out, rk.sc_lat_out16, M * lat, rk.stream);
        dense_linear(lw.routed_up, rk.sc_lat_out16, rk.sc_sub, M, rk.cc, rk.stream);
        kern::launch_add_f16(rk.sc_sub, rk.sc_sub, rk.sc_shexp_out, M * D, rk.stream);
        ar_f16[r] = rk.sc_sub;
      }
      allreduce_f16_inplace(ar_f16, M * D);
    }

    // Sandwich post_ffw_norm + iHC FFN post add
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, lw.ffn_post_norm, rk.sc_post, M, D, eps, rk.stream);
    }
  }

  // 3) Final iHC Head Collapse + output_norm + BF16 lm_head -> FP32 logits (on rank 0!)
  if (compute_logits) {
    auto& rk0 = *ranks_[0];
    cudaSetDevice(rk0.device);
    kern::launch_ihc_final_head(rk0.sc_h4, rk0.hc_head_fn, rk0.hc_head_base, rk0.hc_head_scale,
                                rk0.output_norm, rk0.sc_final_h, rk0.sc_pre, M, D, eps, rk0.stream, rk0.sc_ihc_part);
    // Capture last token's post-output_norm hidden state for DFly2.1!
    cudaMemcpyAsync(slot_last_h_t_dev_[static_cast<size_t>(slot)], rk0.sc_final_h + static_cast<size_t>(M - 1) * D,
                    D * sizeof(__half), cudaMemcpyDeviceToDevice, rk0.stream);

    const int n_out = all_row_logits ? M : 1;
    const __half* h_in = all_row_logits ? rk0.sc_final_h : (rk0.sc_final_h + static_cast<size_t>(M - 1) * D);
    if (rk0.output_f16) {
      kern::launch_linear_f16_to_f32(h_in, rk0.output_f16, rk0.sc_logits, n_out, vocab_size_, D, rk0.cc, rk0.stream);
    } else {
      kern::launch_linear_bf16_to_f32(h_in, rk0.output_bf16, rk0.sc_logits, n_out, vocab_size_, D, rk0.stream);
    }

    const bool fast_argmax_prefill =
        (out_argmax_host && !out_logits_host && n_out <= 16 &&
         rk0.sc_argmax_val && rk0.sc_argmax_idx && rk0.h_argmax_idx);
    if (fast_argmax_prefill) {
      kern::launch_sharded_argmax_rows_f32(rk0.sc_logits, n_out, vocab_size_, 0,
                                           rk0.sc_argmax_val, rk0.sc_argmax_idx, rk0.stream);
      cudaMemcpyAsync(rk0.h_argmax_idx, rk0.sc_argmax_idx, static_cast<size_t>(n_out) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost, rk0.stream);
      cudaStreamSynchronize(rk0.stream);
      out_argmax_host->assign(rk0.h_argmax_idx, rk0.h_argmax_idx + n_out);
    } else if (out_argmax_host && !out_logits_host) {
      std::vector<float> tmp_logits(static_cast<size_t>(n_out) * vocab_size_);
      cudaMemcpyAsync(tmp_logits.data(), rk0.sc_logits,
                      static_cast<size_t>(n_out) * vocab_size_ * sizeof(float),
                      cudaMemcpyDeviceToHost, rk0.stream);
      cudaStreamSynchronize(rk0.stream);
      out_argmax_host->resize(static_cast<size_t>(n_out));
      for (int m = 0; m < n_out; ++m) {
        const float* row = tmp_logits.data() + static_cast<size_t>(m) * vocab_size_;
        float bv = -FLT_MAX;
        int32_t bi = 0;
        for (int v = 0; v < vocab_size_; ++v) {
          if (row[v] > bv) { bv = row[v]; bi = v; }
        }
        (*out_argmax_host)[static_cast<size_t>(m)] = bi;
      }
    } else {
      if (out_logits_host) {
        out_logits_host->resize(static_cast<size_t>(n_out) * vocab_size_);
        cudaMemcpyAsync(out_logits_host->data(), rk0.sc_logits,
                        static_cast<size_t>(n_out) * vocab_size_ * sizeof(float),
                        cudaMemcpyDeviceToHost, rk0.stream);
      }
      cudaStreamSynchronize(rk0.stream);
      if (out_argmax_host && out_logits_host) {
        out_argmax_host->resize(static_cast<size_t>(n_out));
        for (int m = 0; m < n_out; ++m) {
          const float* row = out_logits_host->data() + static_cast<size_t>(m) * vocab_size_;
          float bv = -FLT_MAX;
          int32_t bi = 0;
          for (int v = 0; v < vocab_size_; ++v) {
            if (row[v] > bv) { bv = row[v]; bi = v; }
          }
          (*out_argmax_host)[static_cast<size_t>(m)] = bi;
        }
      }
    }
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    if (!compute_logits || r > 0) cudaStreamSynchronize(ranks_[r]->stream);
    const cudaError_t cerr = cudaGetLastError();
    if (cerr != cudaSuccess) {
      std::fprintf(stderr, "[hy4] CUDA error on rank %d (dev %d): %s\n",
                   r, ranks_[r]->device, cudaGetErrorString(cerr));
      return false;
    }
  }
  return true;
  }

  const bool use_gpu_emb = (ranks_[0]->tok_emb_f16 != nullptr);

  // Full-model Single-GPU & Multi-GPU (NVLink P2P) CUDA Graph fast path for M <= 16 decode/verify!
  const bool can_graph = cuda_graphs_enabled_ && all_experts_vtq_resident_ && use_gpu_emb &&
                         (M <= 16) && (W == 1 || (W == 2 && p2p_enabled_)) &&
                         (ranks_[0]->sc_eng_raw_4[0] != nullptr);
  if (can_graph) {
    for (int m = 0; m < M; ++m) h_pos_[m] = start_pos + m;
    if (engram_.initialized) {
      float* valid_dst = h_eng_valid_pinned_ ? h_eng_valid_pinned_ : h_eng_valid_.data();
      engram_.compute_hashes_slot(slot, toks, M, start_pos, nullptr,
                                  h_eng_ids_.data(), valid_dst, /*preview_only=*/false);
      for (int ei = 0; ei < Hy4Constants::kNumEngramLayers; ++ei) {
        float* dst_b = h_eng_raw_pinned_[ei] ? h_eng_raw_pinned_[ei] : h_eng_raw_.data();
        engram_.gather_dequant_f32(ei, h_eng_ids_.data(), M, dst_b);
        for (int r = 0; r < W; ++r) {
          cudaSetDevice(ranks_[r]->device);
          cudaMemcpyAsync(ranks_[r]->sc_eng_raw_4[ei], dst_b,
                          static_cast<size_t>(M) * Hy4Constants::kEngramRowDim * sizeof(float),
                          cudaMemcpyHostToDevice, ranks_[r]->stream);
        }
      }
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaMemcpyAsync(ranks_[r]->sc_eng_valid, valid_dst, M * sizeof(float),
                        cudaMemcpyHostToDevice, ranks_[r]->stream);
      }
    }
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      cudaSetDevice(rk.device);
      cudaMemcpyAsync(rk.sc_pos, h_pos_.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
      cudaMemcpyAsync(rk.sc_tok_ids, toks, M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
    }
    static const bool no_ar2 = []() {
      const char* s = std::getenv("VX_HY4_NO_NVLINK_AR2");
      return (s && s[0] == '1');
    }();
    const bool use_dual_native = (W == 2 && p2p_enabled_ && !no_ar2 &&
                                  ranks_[0]->d_ar2_stage != nullptr && ranks_[1]->d_ar2_stage != nullptr &&
                                  ranks_[0]->d_ar2_seq != nullptr && ranks_[1]->d_ar2_seq != nullptr &&
                                  ranks_[0]->d_ar2_flags != nullptr && ranks_[1]->d_ar2_flags != nullptr);
    if (W == 2 && !use_dual_native) {
      cudaSetDevice(ranks_[1]->device);
      cudaEventRecord(ranks_[1]->ev_pre, ranks_[1]->stream);
      cudaSetDevice(ranks_[0]->device);
      cudaStreamWaitEvent(ranks_[0]->stream, ranks_[1]->ev_pre, 0);
    }

    const int max_groups = (max_ctx_ + 3) / 4;
    const int need_groups = (start_pos + M) / 4 + 1;
    int idx_bucket = 256;
    while (idx_bucket < need_groups && idx_bucket < max_groups) idx_bucket <<= 1;
    if (idx_bucket > max_groups) idx_bucket = max_groups;

    const bool greedy = (out_argmax_host != nullptr);
    const GraphKey key{slot, M, idx_bucket, compute_logits, all_row_logits, greedy};
    auto it = graph_cache_.find(key);
    GraphExecPair gep = (it != graph_cache_.end()) ? it->second : GraphExecPair{};

    if (!gep.exec[0]) {
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaStreamSynchronize(ranks_[r]->stream);
      }
      cudaError_t cap_err = cudaSuccess;
      if (use_dual_native) {
        // Capture 2 INDEPENDENT native single-GPU CUDA graphs (ZERO cross-GPU event skew, pure NVLink AR2 sync!)
        bool ok_both = true;
        for (int r = 0; r < 2; ++r) {
          auto& rk = *ranks_[r];
          cudaSetDevice(rk.device);
          cap_err = cudaStreamBeginCapture(rk.stream, cudaStreamCaptureModeRelaxed);
          if (cap_err != cudaSuccess) { ok_both = false; break; }
          emit_model_body_gpu(slot, M, idx_bucket, true, start_pos, compute_logits, all_row_logits, greedy, true, r);
          cudaSetDevice(rk.device);
          cudaGraph_t g = nullptr;
          cap_err = cudaStreamEndCapture(rk.stream, &g);
          if (cap_err == cudaSuccess && g != nullptr) {
            cap_err = cudaGraphInstantiate(&gep.exec[r], g, 0);
            (void)cudaGraphDestroy(g);
          }
          if (cap_err != cudaSuccess || !gep.exec[r]) { ok_both = false; break; }
        }
        if (ok_both) {
          gep.dual = true;
          graph_cache_[key] = gep;
        } else {
          for (int r = 0; r < 2; ++r) {
            if (gep.exec[r]) {
              cudaSetDevice(ranks_[r]->device);
              (void)cudaGraphExecDestroy(gep.exec[r]);
              gep.exec[r] = nullptr;
            }
          }
        }
      } else {
        auto& rk0 = *ranks_[0];
        cudaSetDevice(rk0.device);
        cap_err = cudaStreamBeginCapture(rk0.stream, cudaStreamCaptureModeRelaxed);
        if (cap_err == cudaSuccess) {
          if (W == 2) {
            cudaEventRecord(rk0.ev_fork, rk0.stream);
            cudaSetDevice(ranks_[1]->device);
            cudaStreamWaitEvent(ranks_[1]->stream, rk0.ev_fork, 0);
          }
          emit_model_body_gpu(slot, M, idx_bucket, true, start_pos, compute_logits, all_row_logits, greedy, true, -1);
          if (W == 2) {
            cudaSetDevice(ranks_[1]->device);
            cudaEventRecord(ranks_[1]->ev_join, ranks_[1]->stream);
            cudaSetDevice(rk0.device);
            cudaStreamWaitEvent(rk0.stream, ranks_[1]->ev_join, 0);
          }
          cudaSetDevice(rk0.device);
          cudaGraph_t g = nullptr;
          cap_err = cudaStreamEndCapture(rk0.stream, &g);
          if (cap_err == cudaSuccess && g != nullptr) {
            cap_err = cudaGraphInstantiate(&gep.exec[0], g, 0);
            (void)cudaGraphDestroy(g);
            if (cap_err == cudaSuccess && gep.exec[0] != nullptr) {
              gep.dual = false;
              graph_cache_[key] = gep;
            } else {
              gep.exec[0] = nullptr;
            }
          }
        }
      }
      if (!gep.exec[0]) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "[hy4] CUDA Graph capture unavailable (%s); falling back to eager\n",
                     cudaGetErrorString(cap_err));
        cuda_graphs_enabled_ = false;
        emit_model_body_gpu(slot, M, idx_bucket, true, start_pos, compute_logits, all_row_logits, greedy, true, -1);
      }
    }

    auto& rk0 = *ranks_[0];
    if (gep.exec[0]) {
      if (gep.dual && W == 2) {
        // Launch BOTH independent native graphs immediately -> hardware NVLink rendezvous with zero skew!
        cudaSetDevice(rk0.device);
        cudaGraphLaunch(gep.exec[0], rk0.stream);
        cudaSetDevice(ranks_[1]->device);
        cudaGraphLaunch(gep.exec[1], ranks_[1]->stream);
        cudaSetDevice(rk0.device);
      } else {
        cudaSetDevice(rk0.device);
        cudaGraphLaunch(gep.exec[0], rk0.stream);
      }
    }

    // Keep host-side DSA indexer metadata in sync for DFly2.1 & rollback_slot
    const int new_g_end = (start_pos + M) / 4;
    const int new_last_sel = std::min((start_pos + M - 1) / 4, Hy4Constants::kIdxPriorGroupTopK);
    for (int r = 0; r < W; ++r) {
      for (int l = 0; l < n_layers_; ++l) {
        if (ranks_[r]->layers[l].has_indexer) {
          auto& kv = ranks_[r]->slot_kv[slot][l];
          if (new_g_end > kv.pooled_groups) kv.pooled_groups = new_g_end;
          if (r == 0 && kv.last_sel_groups) kv.last_n_sel = new_last_sel;
        }
      }
    }

    const bool tp2_lm_merge = (compute_logits && out_argmax_host && gep.dual && W == 2 &&
                               ranks_[1]->output_bf16 != nullptr && ranks_[1]->output_v_rows > 0 &&
                               rk0.sc_argmax_vals != nullptr && ranks_[1]->sc_argmax_vals != nullptr);
    float h_v0[16] = {}, h_v1[16] = {};
    int32_t h_i0[16] = {}, h_i1[16] = {};
    if (compute_logits) {
      const int n_out = all_row_logits ? M : 1;
      if (tp2_lm_merge) {
        cudaSetDevice(rk0.device);
        cudaMemcpyAsync(h_v0, rk0.sc_argmax_vals, static_cast<size_t>(n_out) * sizeof(float),
                        cudaMemcpyDeviceToHost, rk0.stream);
        cudaMemcpyAsync(h_i0, rk0.sc_argmax_ids, static_cast<size_t>(n_out) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, rk0.stream);
        auto& rk1 = *ranks_[1];
        cudaSetDevice(rk1.device);
        cudaMemcpyAsync(h_v1, rk1.sc_argmax_vals, static_cast<size_t>(n_out) * sizeof(float),
                        cudaMemcpyDeviceToHost, rk1.stream);
        cudaMemcpyAsync(h_i1, rk1.sc_argmax_ids, static_cast<size_t>(n_out) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, rk1.stream);
        cudaSetDevice(rk0.device);
      } else if (out_argmax_host) {
        out_argmax_host->resize(static_cast<size_t>(n_out));
        cudaMemcpyAsync(out_argmax_host->data(), rk0.sc_argmax_ids,
                        static_cast<size_t>(n_out) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, rk0.stream);
      } else if (out_logits_host) {
        out_logits_host->resize(static_cast<size_t>(n_out) * vocab_size_);
        cudaMemcpyAsync(out_logits_host->data(), rk0.sc_logits,
                        static_cast<size_t>(n_out) * vocab_size_ * sizeof(float),
                        cudaMemcpyDeviceToHost, rk0.stream);
      }
    }
    cudaStreamSynchronize(rk0.stream);
    if (gep.dual && W == 2) {
      cudaSetDevice(ranks_[1]->device);
      cudaStreamSynchronize(ranks_[1]->stream);
      cudaSetDevice(rk0.device);
    }
    if (tp2_lm_merge) {
      const int n_out = all_row_logits ? M : 1;
      out_argmax_host->resize(static_cast<size_t>(n_out));
      for (int m = 0; m < n_out; ++m) {
        (*out_argmax_host)[m] = (h_v1[m] > h_v0[m]) ? h_i1[m] : h_i0[m];
      }
    }
    const cudaError_t cerr = cudaGetLastError();
    if (cerr != cudaSuccess) {
      std::fprintf(stderr, "[hy4] CUDA Graph error: %s\n", cudaGetErrorString(cerr));
      return false;
    }
    return true;
  }

  // 1) Positions + GPU-resident FP16 embedding gather (or host fallback) & broadcast to 4 iHC streams!
  for (int m = 0; m < M; ++m) h_pos_[m] = start_pos + m;
  if (!use_gpu_emb) {
    for (int m = 0; m < M; ++m) {
      fetch_token_emb_f16(toks[m], h_emb_stage_.data() + static_cast<size_t>(m) * D);
    }
  }
  for (int r = 0; r < W; ++r) {
    auto& rk = *ranks_[r];
    cudaSetDevice(rk.device);
    cudaMemcpyAsync(rk.sc_pos, h_pos_.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
    if (use_gpu_emb && rk.tok_emb_f16) {
      cudaMemcpyAsync(rk.sc_tok_ids, toks, M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
      kern::launch_gather_emb_f16(rk.tok_emb_f16, rk.sc_tok_ids, rk.sc_emb, M, D, vocab_size_, rk.stream);
    } else {
      cudaMemcpyAsync(rk.sc_emb, h_emb_stage_.data(), static_cast<size_t>(M) * D * sizeof(__half),
                      cudaMemcpyHostToDevice, rk.stream);
    }
    kern::launch_ihc_broadcast(rk.sc_emb, rk.sc_h4, M, D, rk.stream);
  }

  // 2) 42 Transformer Layers (Engram CPU hash+4-layer gather is overlapped with GPU Layer 0!)
  std::vector<__half*> ar_f16(W);
  std::vector<float*> ar_f32(W);
  bool engram_gathered = false;

  for (int l = 0; l < n_layers_; ++l) {
    // 2A) 0-VRAM Engram (layers 1, 11, 21, 31 — runs BEFORE hc_attn.pre!)
    const int e_idx = Hy4Constants::engram_layer_index(l);
    if (e_idx >= 0 && engram_.initialized && ranks_[0]->layers[l].has_engram) {
      const float* raw_src = nullptr;
      if (engram_gathered && h_eng_raw_pinned_[e_idx]) {
        raw_src = h_eng_raw_pinned_[e_idx];
      } else {
        if (!engram_gathered) {
          float* valid_dst = h_eng_valid_pinned_ ? h_eng_valid_pinned_ : h_eng_valid_.data();
          engram_.compute_hashes_slot(slot, toks, M, start_pos, nullptr,
                                      h_eng_ids_.data(), valid_dst, /*preview_only=*/false);
          for (int r = 0; r < W; ++r) {
            cudaSetDevice(ranks_[r]->device);
            cudaMemcpyAsync(ranks_[r]->sc_eng_valid, valid_dst, M * sizeof(float),
                            cudaMemcpyHostToDevice, ranks_[r]->stream);
          }
          engram_gathered = true;
        }
        float* dst_buf = h_eng_raw_pinned_[e_idx] ? h_eng_raw_pinned_[e_idx] : h_eng_raw_.data();
        engram_.gather_dequant_f32(e_idx, h_eng_ids_.data(), M, dst_buf);
        raw_src = dst_buf;
      }
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        cudaMemcpyAsync(rk.sc_eng_raw, raw_src,
                        static_cast<size_t>(M) * Hy4Constants::kEngramRowDim * sizeof(float),
                        cudaMemcpyHostToDevice, rk.stream);
        kern::launch_engram_lookup_norm(rk.sc_eng_raw, lw.engram_lookup_norm, rk.sc_eng_valid,
                                        rk.sc_eng_r, M, rk.stream);
        dense_linear(lw.engram_kv, rk.sc_eng_r, rk.sc_eng_kv, M, rk.cc, rk.stream);
        kern::launch_engram_gate_delta(rk.sc_h4, rk.sc_eng_kv, lw.engram_kv_b, lw.engram_gate,
                                       lw.engram_pre_gamma, lw.engram_hc_scale, rk.sc_eng_valid,
                                       M, D, rk.stream);
      }
    }

    // 2B) iHC Attn Pre + RMSNorm + Hybrid Gated-MLA + Compressed Indexer
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      auto& kv = rk.slot_kv[slot][l];
      cudaSetDevice(rk.device);

      kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                                   lw.attn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);

      // Share ONE sc_x quantization across wq_a, wkv_a_mqa, wqkv_gate, and idx_k (saves 3 quants/layer!)
      kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
      dense_linear_prequant(lw.wq_a, rk.sc_x, rk.sc_qr, M, rk.cc, rk.stream);
      dense_linear_prequant(lw.wkv_a_mqa, rk.sc_x, rk.sc_kv_raw, M, rk.cc, rk.stream);
      dense_linear_prequant(lw.wqkv_gate, rk.sc_x, rk.sc_gate, M, rk.cc, rk.stream);
      if (lw.has_indexer) {
        dense_linear_prequant(lw.idx_k, rk.sc_x, rk.sc_idx_k, M, rk.cc, rk.stream);
      }

      kern::launch_rmsnorm_f16_inplace(rk.sc_qr, lw.attn_q_a_norm, M, Hy4Constants::kQLoraRank, eps, rk.stream);
      kern::launch_quant_act_q8p(rk.sc_qr, M, Hy4Constants::kQLoraRank, rk.stream);
      dense_linear_prequant(lw.wq_b, rk.sc_qr, rk.sc_q, M, rk.cc, rk.stream);
      if (lw.has_indexer) {
        dense_linear_prequant(lw.idx_q_b, rk.sc_qr, rk.sc_idx_q, M, rk.cc, rk.stream);
      }

      kern::launch_split_q_nope_pe(rk.sc_q, rk.sc_q_nope, rk.sc_q_pe, M, lw.h_local,
                                   Hy4Constants::kQkNopeDim, Hy4Constants::kQkRopeDim, rk.stream);
      const float theta = lw.is_swa ? Hy4Constants::kRopeThetaSwa : Hy4Constants::kRopeThetaDsa;
      kern::launch_rope_trailing64_f16(rk.sc_q_pe, rk.sc_pos, M, lw.h_local,
                                       Hy4Constants::kQkRopeDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_batched_head_q8p(rk.sc_q_nope, lw.wk_b.q8_i8, lw.wk_b.q8_s,
                                    rk.sc_q_abs, M, lw.h_local, Hy4Constants::kKvLoraRank,
                                    Hy4Constants::kQkNopeDim, rk.cc, rk.stream);

      // Compressed KV path (576 = 512 latent + 64 RoPE)
      kern::launch_rmsnorm_kv_split(rk.sc_kv_raw, lw.attn_kv_a_norm, rk.sc_kv,
                                    M, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim, eps, rk.stream);
      kern::launch_rope_trailing64_f16(rk.sc_kv, rk.sc_pos, M, 1,
                                       Hy4Constants::kKvCacheDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_kv_cache_write(rk.sc_kv, kv.kv_cache, rk.sc_pos, M, Hy4Constants::kKvCacheDim,
                                  lw.is_swa ? swa_ring_cap_ : 0, rk.stream);

      // Compressed DSA Indexer (12 DSA layers)
      if (lw.has_indexer) {
        kern::launch_rope_trailing64_f16(rk.sc_idx_q, rk.sc_pos, M, Hy4Constants::kIdxHeads,
                                         Hy4Constants::kIdxDim, Hy4Constants::kIdxRopeDim,
                                         Hy4Constants::kRopeThetaDsa, rk.stream);
        kern::launch_rmsnorm_f16_inplace(rk.sc_idx_k, lw.idx_k_norm, M, Hy4Constants::kIdxDim, eps, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_v, rk.sc_idx_iv, M, 128, 128, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_g, rk.sc_idx_ig, M, 128, 128, rk.stream);
        kern::launch_scatter_idx_iv_ig(rk.sc_idx_iv, rk.sc_idx_ig, kv.idx_iv_ring, kv.idx_ig_ring,
                                       rk.sc_pos, M, 0, rk.stream);
        const int g_end = (start_pos + M) / 4;
        if (g_end > kv.pooled_groups) {
          kern::launch_indexer_pool_groups(kv.idx_iv_ring, kv.idx_ig_ring, lw.idx_comp_ape, lw.idx_comp_norm,
                                           kv.idx_pooled_k, kv.pooled_groups, g_end, 0,
                                           eps, Hy4Constants::kRopeThetaDsa, rk.stream);
          kv.pooled_groups = g_end;
        }
        kern::launch_linear_f32(rk.sc_x, lw.idx_proj, rk.sc_idx_w, M, Hy4Constants::kIdxHeads, D, rk.stream);
        kern::launch_scale_f32(rk.sc_idx_w, 1.0f / std::sqrt(2048.0f), M * Hy4Constants::kIdxHeads, rk.stream);
        kern::launch_indexer_score_topk(rk.sc_idx_q, rk.sc_idx_w, kv.idx_pooled_k, rk.sc_pos,
                                        rk.sc_idx_scores, kv.pooled_groups,
                                        rk.sc_sel_groups, rk.sc_n_sel, M, rk.stream);
        if (r == 0 && kv.last_sel_groups) {
          cudaMemcpyAsync(kv.last_sel_groups,
                          rk.sc_sel_groups + static_cast<size_t>(M - 1) * Hy4Constants::kIdxPriorGroupTopK,
                          Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, rk.stream);
          kv.last_n_sel = std::min((start_pos + M - 1) / 4, Hy4Constants::kIdxPriorGroupTopK);
          if (all_row_logits) {
            const auto& dc = dfly_.config();
            for (int di = 0; di < 5; ++di) {
              if (dc.target_kv_layers[di] == l && verify_sel_groups_[di]) {
                cudaMemcpyAsync(verify_sel_groups_[di], rk.sc_sel_groups,
                                static_cast<size_t>(M) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, rk.stream);
              }
            }
          }
        }
      }

      // Absorbed Split-K FlashMLA + Raw-Logit Learnable Sink (Ada L2 pinning on SWA!)
      kern::launch_absorbed_mla_attn(rk.sc_q_abs, rk.sc_q_pe, kv.kv_cache, lw.attn_sinks,
                                     rk.sc_pos,
                                     lw.has_indexer ? rk.sc_sel_groups : nullptr,
                                     lw.has_indexer ? rk.sc_n_sel : nullptr,
                                     rk.sc_o_lat, M <= 8 ? rk.sc_split_attn : nullptr,
                                     M, lw.h_local, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim,
                                     Hy4Constants::kAttnScale, lw.is_swa, Hy4Constants::kSwaWindow,
                                     lw.is_swa ? swa_ring_cap_ : 0, rk.device, rk.cc, rk.stream);

      // Expand V + Elementwise Sigmoid Gate + O_proj (TP partial)
      kern::launch_batched_head_q8p(rk.sc_o_lat, lw.wv_b.q8_i8, lw.wv_b.q8_s,
                                    rk.sc_o, M, lw.h_local, Hy4Constants::kVHeadDim,
                                    Hy4Constants::kKvLoraRank, rk.cc, rk.stream);
      kern::launch_apply_sigmoid_gate_f16(rk.sc_o, rk.sc_gate, M * lw.h_local * Hy4Constants::kVHeadDim, rk.stream);
      dense_linear(lw.wo, rk.sc_o, rk.sc_sub, M, rk.cc, rk.stream);
      ar_f16[r] = rk.sc_sub;
    }

    // AllReduce attention partial across TP ranks -> Sandwich post_attention_norm + vec4 iHC post add
    allreduce_f16_inplace(ar_f16, M * D);
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_f16_inplace(rk.sc_sub, lw.attn_post_norm, M, D, eps, rk.stream);
      kern::launch_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, rk.sc_post, M, D, rk.stream);
    }

    // 2C) iHC FFN Pre + RMSNorm + L0 Dense SwiGLU OR L1..L41 LatentMoE + Shared Expert
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale,
                                   lw.ffn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
    }

    if (ranks_[0]->layers[l].is_dense_mlp) {
      // L0 Dense SwiGLU (13824, UNCLAMPED!)
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
        dense_linear_prequant(lw.dense_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.dense_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.dense_down, rk.sc_ffn_g, rk.sc_sub, M, rk.cc, rk.stream);
        ar_f16[r] = rk.sc_sub;
      }
      allreduce_f16_inplace(ar_f16, M * D);
    } else if (all_experts_vtq_resident_) {
      // FAST PATH: 100% GPU-resident VTQ experts -> ZERO host sync, ZERO router D2H, shared sc_x quant!
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
        dense_linear_prequant(lw.routed_down, rk.sc_x, rk.sc_lat_in, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.shexp_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.shexp_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.shexp_down, rk.sc_ffn_g, rk.sc_shexp_out, M, rk.cc, rk.stream);
        cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
        kern::launch_linear_f32(rk.sc_x, lw.moe_router, rk.sc_router_logits,
                                M, Hy4Constants::kNumExperts, D, rk.stream);
        kern::launch_latent_moe_router(rk.sc_router_logits, lw.moe_bias,
                                       rk.sc_topk_idx, rk.sc_topk_w,
                                       M, Hy4Constants::kNumExperts, Hy4Constants::kTopK,
                                       Hy4Constants::kRoutedScale, true, rk.stream);
        if (lw.exp_cnt > 0 && lw.exp_slab_base) {
          kern::launch_hy4_vtq_moe_grouped(rk.sc_lat_in, rk.sc_topk_idx, rk.sc_topk_w,
                                           M, Hy4Constants::kTopK,
                                           lw.exp_slab_base, lw.exp_e0, lw.exp_cnt,
                                           lw.exp_slab_bytes, lw.exp_type,
                                           rk.sc_lat_out, rk.sc_exp_mid,
                                           rk.sc_lat_act128, rk.sc_mid_act128,
                                           rk.sc_exp_counts, rk.sc_exp_offsets,
                                           rk.sc_exp_toks, rk.sc_exp_wts,
                                           lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
        }
        kern::launch_f32_to_f16(rk.sc_lat_out, rk.sc_lat_out16, M * lat, rk.stream);
        dense_linear(lw.routed_up, rk.sc_lat_out16, rk.sc_sub, M, rk.cc, rk.stream);
        kern::launch_add_f16(rk.sc_sub, rk.sc_sub, rk.sc_shexp_out, M * D, rk.stream);
        ar_f16[r] = rk.sc_sub;
      }
      allreduce_f16_inplace(ar_f16, M * D);
    } else {
      // L1..L41 LatentMoE (3072->1536->512E Top-16 clamped 10.0->1536->3072) + Unclamped Shared Expert!
      // Step 1: Router on rank 0 + Latent down projection + Shared expert TP slice on all ranks!
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        dense_linear(lw.routed_down, rk.sc_x, rk.sc_lat_in, M, rk.cc, rk.stream);
        cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
        if (r == 0) {
          kern::launch_linear_f32(rk.sc_x, lw.moe_router, rk.sc_router_logits,
                                  M, Hy4Constants::kNumExperts, D, rk.stream);
          kern::launch_latent_moe_router(rk.sc_router_logits, lw.moe_bias,
                                         rk.sc_topk_idx, rk.sc_topk_w,
                                         M, Hy4Constants::kNumExperts, Hy4Constants::kTopK,
                                         Hy4Constants::kRoutedScale, true, rk.stream);
          cudaMemcpyAsync(h_topk_idx_.data(), rk.sc_topk_idx,
                          static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, rk.stream);
          cudaMemcpyAsync(h_topk_w_.data(), rk.sc_topk_w,
                          static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(float),
                          cudaMemcpyDeviceToHost, rk.stream);
        }
        // Overlap shared expert (unclamped!) while router D2H finishes
        dense_linear(lw.shexp_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
        dense_linear(lw.shexp_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.shexp_down, rk.sc_ffn_g, rk.sc_shexp_out, M, rk.cc, rk.stream);
      }

      cudaSetDevice(ranks_[0]->device);
      cudaStreamSynchronize(ranks_[0]->stream);

      // Group routed (token, weight) pairs by expert_id
      std::vector<std::vector<int32_t>> exp_toks(Hy4Constants::kNumExperts);
      std::vector<std::vector<float>> exp_wts(Hy4Constants::kNumExperts);
      std::vector<int> active_exps;
      active_exps.reserve(M * Hy4Constants::kTopK);
      bool any_cold = false;
      for (int m = 0; m < M; ++m) {
        for (int k = 0; k < Hy4Constants::kTopK; ++k) {
          const int e = h_topk_idx_[m * Hy4Constants::kTopK + k];
          const float wt = h_topk_w_[m * Hy4Constants::kTopK + k];
          if (e < 0 || e >= Hy4Constants::kNumExperts) continue;
          if (exp_toks[e].empty()) active_exps.push_back(e);
          exp_toks[e].push_back(m);
          exp_wts[e].push_back(wt);
          if (experts_[l][e].owner_rank < 0) any_cold = true;
        }
      }

      // If any cold experts triggered, pull sc_lat_in [M, 1536] FP16 to host ONCE and launch CPU AVX2 asynchronously!
      std::future<void> cold_fut;
      if (any_cold) {
        cudaSetDevice(ranks_[0]->device);
        cudaMemcpyAsync(h_lat_in16_.data(), ranks_[0]->sc_lat_in,
                        static_cast<size_t>(M) * lat * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, ranks_[0]->stream);
        cudaStreamSynchronize(ranks_[0]->stream);
        for (int i = 0; i < M * lat; ++i) h_lat_in_[i] = f16_u16_to_f32(h_lat_in16_[i]);

        std::vector<Hy4CpuExpertJob> cold_jobs;
        cold_jobs.reserve(active_exps.size());
        for (int e : active_exps) {
          const auto& ep = experts_[l][e];
          if (ep.owner_rank >= 0) continue;
          Hy4CpuExpertJob jb{};
          jb.w_gate = ep.host_gate;
          jb.w_up = ep.host_up;
          jb.w_down = ep.host_down;
          jb.gate_type = ep.ggml_type;
          jb.up_type = ep.ggml_type;
          jb.down_type = ep.ggml_type;
          jb.toks = exp_toks[e].data();
          jb.wts = exp_wts[e].data();
          jb.n_tok = static_cast<int>(exp_toks[e].size());
          jb.packed_vtq_slab = ep.gpu_slab;  // pre-swizzled host VTQ slab if packed
          cold_jobs.push_back(jb);
        }
        cold_fut = std::async(std::launch::async, [this, M, lat, eff, jobs = std::move(cold_jobs)]() {
          run_hy4_cold_experts_cpu(h_lat_in_.data(), h_lat_in16_.data(), M,
                                   jobs.data(), static_cast<int>(jobs.size()),
                                   lat, eff, Hy4Constants::kSwigluLimit,
                                   h_lat_cold_out_.data(), /*accumulate=*/false, cfg_.cpu_moe_threads);
        });
      }

      // Launch GPU-resident hot experts across all ranks in parallel WITH CPU cold experts!
      // Flatten per-rank (tok_id, wt) arrays into per-rank disjoint host slices so async H2D never races across ranks.
      const size_t rank_flat_stride = static_cast<size_t>(max_batch_) * Hy4Constants::kTopK;
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        cudaSetDevice(rk.device);
        int32_t* r_toks = h_flat_exp_toks_.data() + static_cast<size_t>(r) * rank_flat_stride;
        float* r_wts = h_flat_exp_wts_.data() + static_cast<size_t>(r) * rank_flat_stride;
        int flat_n = 0;
        std::vector<std::pair<int, int>> rank_jobs;  // (expert_id, flat_offset)
        for (int e : active_exps) {
          if (experts_[l][e].owner_rank != r) continue;
          const int nt = static_cast<int>(exp_toks[e].size());
          rank_jobs.push_back({e, flat_n});
          std::memcpy(r_toks + flat_n, exp_toks[e].data(), nt * sizeof(int32_t));
          std::memcpy(r_wts + flat_n, exp_wts[e].data(), nt * sizeof(float));
          flat_n += nt;
        }
        if (flat_n > 0) {
          cudaMemcpyAsync(rk.sc_exp_toks, r_toks, flat_n * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
          cudaMemcpyAsync(rk.sc_exp_wts, r_wts, flat_n * sizeof(float), cudaMemcpyHostToDevice, rk.stream);
          for (const auto& [e, off] : rank_jobs) {
            const auto& ep = experts_[l][e];
            const int nt = static_cast<int>(exp_toks[e].size());
            if (quant::vtq::is_vtq(static_cast<int>(ep.ggml_type))) {
              kern::launch_hy4_vtq_expert_accum(rk.sc_lat_in, rk.sc_exp_toks + off, rk.sc_exp_wts + off, nt,
                                                ep.gpu_slab, ep.ggml_type,
                                                rk.sc_lat_out, rk.sc_exp_mid,
                                                lat, eff, Hy4Constants::kSwigluLimit, rk.cc, rk.stream);
            } else if (static_cast<GgmlType>(ep.ggml_type) == GgmlType::Q4_K) {
              const size_t mb = static_cast<size_t>(eff) * static_cast<size_t>(lat / 256) * 144;
              kern::launch_hy4_q4k_expert_accum(rk.sc_lat_in, rk.sc_exp_toks + off, rk.sc_exp_wts + off, nt,
                                                ep.gpu_slab, ep.gpu_slab + mb, ep.gpu_slab + 2 * mb,
                                                rk.sc_lat_out, rk.sc_exp_mid,
                                                lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
            } else {
              const size_t mi = static_cast<size_t>(eff) * lat;
              const size_t ms = static_cast<size_t>(eff) * (lat / 32);
              kern::launch_hy4_q8p_expert_accum(rk.sc_lat_in, rk.sc_exp_toks + off, rk.sc_exp_wts + off, nt,
                                                ep.gpu_q8_i8, ep.gpu_q8_s,
                                                ep.gpu_q8_i8 + mi, ep.gpu_q8_s + ms,
                                                ep.gpu_q8_i8 + 2 * mi, ep.gpu_q8_s + 2 * ms,
                                                rk.sc_lat_out, rk.sc_exp_mid,
                                                lat, eff, Hy4Constants::kSwigluLimit, rk.cc, rk.stream);
            }
          }
        }
        ar_f32[r] = rk.sc_lat_out;
      }

      // Join CPU cold experts and add onto rank 0 before AllReduce of 1536-dim latent output!
      if (any_cold) {
        cold_fut.wait();
        cudaSetDevice(ranks_[0]->device);
        // Copy cold output to rank 0 scratch (reuse sc_eng_raw which is >= M * 1536 floats!)
        cudaMemcpyAsync(ranks_[0]->sc_eng_raw, h_lat_cold_out_.data(),
                        static_cast<size_t>(M) * lat * sizeof(float),
                        cudaMemcpyHostToDevice, ranks_[0]->stream);
        kern::launch_add_f32_inplace(ranks_[0]->sc_lat_out, ranks_[0]->sc_eng_raw, M * lat, ranks_[0]->stream);
        if (W == 1) cudaStreamSynchronize(ranks_[0]->stream);
      }

      allreduce_f32_inplace(ar_f32, M * lat);

      // Project latent_out [M, 1536] -> routed_up [M, 3072] + AllReduce shared expert -> sum!
      for (int r = 0; r < W; ++r) {
        ar_f16[r] = ranks_[r]->sc_shexp_out;
      }
      allreduce_f16_inplace(ar_f16, M * D);
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        kern::launch_f32_to_f16(rk.sc_lat_out, rk.sc_lat_out16, M * lat, rk.stream);
        dense_linear(lw.routed_up, rk.sc_lat_out16, rk.sc_sub, M, rk.cc, rk.stream);
        kern::launch_add_f16(rk.sc_sub, rk.sc_sub, rk.sc_shexp_out, M * D, rk.stream);
      }
    }

    // Sandwich post_ffw_norm + vec4 iHC FFN post add
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_f16_inplace(rk.sc_sub, lw.ffn_post_norm, M, D, eps, rk.stream);
      kern::launch_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, rk.sc_post, M, D, rk.stream);
    }

    // Overlap CPU Engram hash + 4-layer gather into pinned RAM WHILE GPUs execute Layer 0!
    if (l == 0 && engram_.initialized && !engram_gathered) {
      float* valid_dst = h_eng_valid_pinned_ ? h_eng_valid_pinned_ : h_eng_valid_.data();
      engram_.compute_hashes_slot(slot, toks, M, start_pos, nullptr,
                                  h_eng_ids_.data(), valid_dst, /*preview_only=*/false);
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaMemcpyAsync(ranks_[r]->sc_eng_valid, valid_dst, M * sizeof(float),
                        cudaMemcpyHostToDevice, ranks_[r]->stream);
      }
      if (h_eng_raw_pinned_[0] && h_eng_raw_pinned_[1] && h_eng_raw_pinned_[2] && h_eng_raw_pinned_[3]) {
        for (int ei = 0; ei < Hy4Constants::kNumEngramLayers; ++ei) {
          engram_.gather_dequant_f32(ei, h_eng_ids_.data(), M, h_eng_raw_pinned_[ei]);
        }
      }
      engram_gathered = true;
    }
  }

  // 3) Final iHC Head Collapse + output_norm + BF16 lm_head -> FP32 logits (on rank 0!)
  if (compute_logits) {
    auto& rk0 = *ranks_[0];
    cudaSetDevice(rk0.device);
    kern::launch_ihc_final_head(rk0.sc_h4, rk0.hc_head_fn, rk0.hc_head_base, rk0.hc_head_scale,
                                rk0.output_norm, rk0.sc_final_h, rk0.sc_pre, M, D, eps, rk0.stream);
    // Capture last token's post-output_norm hidden state for DFly2.1!
    cudaMemcpyAsync(slot_last_h_t_dev_[static_cast<size_t>(slot)], rk0.sc_final_h + static_cast<size_t>(M - 1) * D,
                    D * sizeof(__half), cudaMemcpyDeviceToDevice, rk0.stream);

    const int n_out = all_row_logits ? M : 1;
    const __half* h_in = all_row_logits ? rk0.sc_final_h : (rk0.sc_final_h + static_cast<size_t>(M - 1) * D);
    kern::launch_linear_bf16_to_f32(h_in, rk0.output_bf16, rk0.sc_logits, n_out, vocab_size_, D, rk0.stream);

    if (out_argmax_host) {
      out_argmax_host->resize(static_cast<size_t>(n_out));
      kern::launch_argmax_rows_f32(rk0.sc_logits, rk0.sc_argmax_ids, n_out, vocab_size_, rk0.stream);
      cudaMemcpyAsync(out_argmax_host->data(), rk0.sc_argmax_ids,
                      static_cast<size_t>(n_out) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost, rk0.stream);
    } else if (out_logits_host) {
      out_logits_host->resize(static_cast<size_t>(n_out) * vocab_size_);
      cudaMemcpyAsync(out_logits_host->data(), rk0.sc_logits,
                      static_cast<size_t>(n_out) * vocab_size_ * sizeof(float),
                      cudaMemcpyDeviceToHost, rk0.stream);
    }
    cudaStreamSynchronize(rk0.stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    if (!compute_logits) cudaStreamSynchronize(ranks_[r]->stream);
    const cudaError_t cerr = cudaGetLastError();
    if (cerr != cudaSuccess) {
      std::fprintf(stderr, "[hy4] CUDA error on rank %d (dev %d): %s\n",
                   r, ranks_[r]->device, cudaGetErrorString(cerr));
      return false;
    }
  }
  return true;
}

}  // namespace vx::hy4
