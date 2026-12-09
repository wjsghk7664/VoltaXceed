// S1 execution skeleton: loading, expert placement, CUDA graphs per R bucket, the step loop and the kernel check.
// One translation unit holds every S1 kernel (src/kern/*.cuh) so the device tables need no relocatable device code.
#define VX_ENGINE_TU 1
#include "gpu/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "exec/lane.h"
#include "exec/close_coordinator.h"
#include "exec/window.h"
#include "exec/work.h"
#include "gpu/track.h"
#include "gpu/weight_cache.h"  // bench --arms: weights the next engine of this process takes over
#include "kern/ops.cuh"
#include "kern/qsa_fast.cuh"
#include "kern/dense_register.h"
#include "kern/hc3_expert.cuh"   // q8_1 routed experts on the S3 cell layout (Default mode)
#include "kern/dense_tc2_dispatch.cuh"  // dense track kernels v2 (impl "dense2"), after ops.cuh
#include "kern/dense_gdn_input.cuh"  // candidate launch grouping; existing selected GEMV2 precision class only
#include "kern/dense_hcq8.h"     // "HC int8": BF16 HC down / up re-quantized to Q8_0 at load (dense track)
#include "kern/pf_gemm.cuh"
#include "prefill/tpep_pf_ops.h"
#include "kern/registry.h"
#include "mem/market.h"
#include "tier/ple_tier.h"  // S5: PLE rows read ahead
#include "plan/ledger.h"
#include "plan/loss_identity.h"
#include "platform/platform.h"
#include "platform/ram_probe.h"
#include "prefill/host_plan.h"
#include "quant/dequant.h"
#include "quant/ggml_tables.h"

namespace vx::gpu {
void pf_init_gemm_tables();
void pf_prepare_smem_for_capture();
void pf_launch(uint32_t type, const kern::PfGemmArgs& a, dim3 grid, cudaStream_t s);
void kcheck_init_device_tables();
void engine_init_device_tables() {
  using namespace vx::kern;
  VX_CK(cudaMemcpyToSymbol(d_iq1s_grid_gpu, quant::iq1s_grid_gpu, sizeof quant::iq1s_grid_gpu));
  VX_CK(cudaMemcpyToSymbol(d_iq2xxs_grid, quant::iq2xxs_grid, sizeof quant::iq2xxs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq2xs_grid, quant::iq2xs_grid, sizeof quant::iq2xs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq2s_grid, quant::iq2s_grid, sizeof quant::iq2s_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq3xxs_grid, quant::iq3xxs_grid, sizeof quant::iq3xxs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq3s_grid, quant::iq3s_grid, sizeof quant::iq3s_grid));
  VX_CK(cudaMemcpyToSymbol(d_ksigns_iq2xs, quant::ksigns_iq2xs, sizeof quant::ksigns_iq2xs));
  VX_CK(cudaMemcpyToSymbol(d_kvalues_iq4nl, quant::kvalues_iq4nl, sizeof quant::kvalues_iq4nl));
}
}  // namespace vx::gpu

namespace vx::kern {
namespace {

void init_device_tables() {
  vx::gpu::engine_init_device_tables();
  vx::gpu::pf_init_gemm_tables();
  vx::gpu::kcheck_init_device_tables();
}

// Lanes per output row: the largest power of two <= 32 that divides the number of 32-element groups.
int gemv_lpr(int ncols) {
  const int g = ncols / 32;
  for (int l : {32, 16, 8, 4, 2})
    if (g % l == 0) return l;
  return 1;
}

#define VX_FORMATS(X) VX_ALL_FORMAT_IDS(X)

[[maybe_unused]] bool gemv_supported(int type) {
  switch (type) {
#define X(T) case T:
    VX_FORMATS(X)
#undef X
    return true;
    default:
      return false;
  }
}

template <int T>
void gemv_t(int lpr, const GemvArgs& a, int blocks, cudaStream_t s) {
  switch (lpr) {
    case 32: gemv_kernel<T, 32><<<blocks, 128, 0, s>>>(a); break;
    case 16: gemv_kernel<T, 16><<<blocks, 128, 0, s>>>(a); break;
    case 8: gemv_kernel<T, 8><<<blocks, 128, 0, s>>>(a); break;
    case 4: gemv_kernel<T, 4><<<blocks, 128, 0, s>>>(a); break;
    case 2: gemv_kernel<T, 2><<<blocks, 128, 0, s>>>(a); break;
    default: gemv_kernel<T, 1><<<blocks, 128, 0, s>>>(a); break;
  }
}

void launch_gemv(int type, const GemvArgs& a, cudaStream_t s) {
  if (a.total_rows <= 0 || a.ncols <= 0 || !a.seg[0].w) fail("gemv: empty matrix ({} rows x {} cols)", a.total_rows, a.ncols);
  const int lpr = gemv_lpr(a.ncols);
  const int rows_per_block = 4 * (32 / lpr);
  const int blocks = (a.total_rows + rows_per_block - 1) / rows_per_block;
  switch (type) {
#define X(T) case T: gemv_t<T>(lpr, a, blocks, s); break;
    VX_FORMATS(X)
#undef X
    default:
      fail("gemv: weight format {} not supported", ggml_type_name(static_cast<uint32_t>(type)));
  }
  VX_CK(cudaGetLastError());
}

// Formats accepted by the fallback expert gate/up path (L4 types 48-50 as their base formats; NL3 51-53 via dense2),
// kept for load-time format validation (maybe_unused until invoked directly).
[[maybe_unused]] bool expert_gate_up_accepts(int type) {
  if (vx::kern::lane::is_nl3(type) || vx::kern::lane::is_nl4(type)) return true;
  type = vx::kern::lane::base(type);
  return gemv_supported(type);
}
void launch_expert_gate_up(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab, const float* x,
                           const Dims& d, float* h, int cells, cudaStream_t s, const vx::kern::lane::CanonBuf* canon = nullptr,
                           bool fitq_sp = false) {
  if (vx::kern::lane::is_nl3(type) || vx::kern::lane::is_nl4(type))
    return dense::launch_expert_gate_up2(type, hdr, cell_ptr, slab, x, d, h, cells, s, canon);
  if (fitq_sp && vx::quant::fitq::is_fitq(type))
    return dense::launch_expert_gate_up2(type, hdr, cell_ptr, slab, x, d, h, cells, s, canon, true);
  // Convert a lane-layout tensor (L4 layout-marked type) back to canonical GGUF rows in lane scratch for row decoding
  if (vx::kern::lane::is_lane(type)) {
    cell_ptr = vx::kern::lane::canon_cells(type, cell_ptr, cells, slab, s, canon);
    type = vx::kern::lane::base(type);
  }
  if (d.H / 32 % 16) {
    launch_expert_gate_up_rt(type, hdr, cell_ptr, slab, x, d, h, cells, s);
    VX_CK(cudaGetLastError());
    return;
  }
  const dim3 grid(static_cast<unsigned>((d.ff + 7) / 8), static_cast<unsigned>(cells));
  switch (type) {
#define X(T) case T: expert_gate_up_kernel<T, 16><<<grid, 128, 0, s>>>(hdr, cell_ptr, slab, x, d, h); break;
    VX_FORMATS(X)
#undef X
    default:
      fail("expert gate/up: format {} not supported", ggml_type_name(static_cast<uint32_t>(type)));
  }
  VX_CK(cudaGetLastError());
}

void launch_expert_down(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab, int64_t down_row,
                        const float* h, const Dims& d, float* out, int cells, cudaStream_t s, bool fitq_sp = false) {
  if (fitq_sp && vx::quant::fitq::is_fitq(type))
    return dense::launch_expert_down2(type, hdr, cell_ptr, gu_slab, down_row, h, d, out, cells, s, true);
  if (d.ff / 32 % 4) {
    launch_expert_down_rt(type, hdr, cell_ptr, gu_slab, down_row, h, d, out, cells, s);
    VX_CK(cudaGetLastError());
    return;
  }
  const dim3 grid(static_cast<unsigned>((d.H + 31) / 32), static_cast<unsigned>(cells));
  switch (type) {
#define X(T) case T: expert_down_kernel<T, 4><<<grid, 128, 0, s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out); break;
    VX_FORMATS(X)
#undef X
    default:
      fail("expert down: format {} not supported", ggml_type_name(static_cast<uint32_t>(type)));
  }
  VX_CK(cudaGetLastError());
}

void register_kernels(Registry& reg) { register_s1_kernels(reg, kGemvRows); }

}  // namespace
}  // namespace vx::kern

namespace vx::gpu {
void pf_launch_gemv_f32_s1(const kern::GemvArgs& a, cudaStream_t s) { kern::launch_gemv(kern::T_F32, a, s); }
// ---- engine hook v1: track registry ---------------------------------------------------------------------------------
namespace {
std::vector<Track>& track_store() {
  static std::vector<Track> v;  // function-local: the tracks register at static initialisation, in include order
  return v;
}
}  // namespace
bool add_track(const Track& t) {
  for (const Track& o : track_store())
    if (std::string(o.name) == t.name) fail("engine hook: track {} registered twice", t.name);
  track_store().push_back(t);
  return true;
}
const std::vector<Track>& tracks() { return track_store(); }
void register_engine_kernels(kern::Registry& reg) {
  kern::register_s1_kernels(reg, kern::kGemvRows);
  kern::apply_s1_verdicts(reg, kern::kGemvRows);
  kern::Registry dense_candidates;
  kern::dense::register_dense_kernels(dense_candidates);
  kern::dense::register_tc2_dispatch(dense_candidates);
  for (const kern::Entry& e : dense_candidates.entries())
    if (e.impl == kern::dense::kTc2Impl) reg.add(e);
  for (const kern::Entry& e : dense_candidates.entries())
    if (e.impl != kern::dense::kTc2Impl) reg.add(e);
  kern::dense::register_dense_expert_kernels(reg);
  for (const Track& t : tracks())
    if (t.add_kernels) t.add_kernels(reg);
}
const char* step_name(Step s) {
  static const char* const n[] = {"Input", "Ple", "HcAttn", "Gdn", "Qsa", "Inject", "HcFfn", "Moe", "Head", "Output"};
  return s < Step::Count ? n[static_cast<int>(s)] : "?";
}
size_t set_weight_cache(bool on) {
  auto& c = weight_cache();
  size_t taken = 0;
  {
    std::lock_guard<std::mutex> g(c.mu);
    taken = c.taken;
    c.taken = c.given = 0;
  }
  weight_cache_reset(on);
  return taken;
}
}  // namespace vx::gpu

#include "gpu/engine_impl.cuh"
#include "gpu/engine_api.cuh"
#include "gpu/tracks.cuh"  // the tracks' engine code (hook v1), one include per track in merge order

namespace vx::gpu {

uint64_t Engine::release_prefill_workspace() {
  if (!impl_ || !impl_->cfg.prefill_allowed) return 0;
  int prev = 0;
  VX_CK(cudaGetDevice(&prev));
  uint64_t gained = 0;
  try {
    auto* owner = pf_offload_owner(*impl_);
    if (owner && owner->ws_lend_enabled()) {
      const uint64_t before = impl_->expert_vram_bytes;
      VX_CK(cudaSetDevice(impl_->cfg.device));
      pf_executor(*impl_).ws_lend_now();
      impl_->expert_vram_bytes = owner->vram_bytes();
      if (impl_->expert_vram_bytes > before) gained = impl_->expert_vram_bytes - before;
    }
  } catch (...) {
    (void)cudaSetDevice(prev);
    throw;
  }
  VX_CK(cudaSetDevice(prev));
  return gained;
}

void Engine::acquire_prefill_workspace() {
  if (!impl_ || !impl_->cfg.prefill_allowed || !pf_offload_owner(*impl_)) return;
  int prev = 0;
  VX_CK(cudaGetDevice(&prev));
  try {
    VX_CK(cudaSetDevice(impl_->cfg.device));
    auto& pf = pf_executor(*impl_);
    if (pf.ws_lent && pf.placement_owner) {
      pf.placement_owner->ws_reclaim();
      for (const auto& r : pf.ws_regions) VX_CK(cudaMemset(r.first, 0, r.second));
      VX_CK(cudaDeviceSynchronize());
      pf.ws_lent = false;
      impl_->expert_vram_bytes = pf.placement_owner->vram_bytes();
    }
  } catch (...) {
    (void)cudaSetDevice(prev);
    throw;
  }
  VX_CK(cudaSetDevice(prev));
}

void Engine::Impl::clear_attached_spec_state() noexcept {
  if (auto* p = vx::spec::step_track::state(*this)) {
    p->attached_window_live = false;
    p->attached_window_done = false;
    p->attached_rows.clear();
    p->attached_tree = {};
  }
}

void Engine::stage_run(const WindowIn& w, bool timed) { impl_->stage_run(w, timed); }
void Engine::launch_staged_run() { impl_->launch_staged_run(); }
bool Engine::s1_logits_deferred(int R) const { return impl_->s1_dist_argmax_on(R); }
void Engine::materialize_s1_logits(int R) {
  if (!impl_ || !impl_->tp_dense_active) return;
  int prev = -1;
  const bool restore = (cudaGetDevice(&prev) == cudaSuccess && prev != impl_->cfg.device);
  struct DevGuard {
    int dev;
    bool restore;
    ~DevGuard() {
      if (restore) (void)cudaSetDevice(dev);
    }
  } guard{prev, restore};
  VX_CK(cudaSetDevice(impl_->cfg.device));
  s7track::tp_push_gather_logits(*impl_, impl_->d_hdr, impl_->tp_sync_logits() + 10, R, impl_->logits_local,
                                 impl_->tp_head_off, impl_->head.nrows, impl_->D.vocab,
                                 impl_->last_stage ? impl_->logits : nullptr, 0, impl_->st);
}
void Engine::abort_staged_run() noexcept {
  if (impl_) impl_->abort_staged_run();
}
void Engine::abort_unstaged_window() noexcept {
  if (impl_) impl_->abort_unstaged_window();
}
void Engine::advance_epoch_to(uint32_t target_ep) noexcept {
  if (impl_) impl_->advance_epoch_to(target_ep);
}
void Engine::clear_attached_spec_window() noexcept {
  if (impl_) impl_->clear_attached_spec_state();
}
std::vector<Engine::ReqStateSnap> Engine::snapshot_window_requests(const WindowIn& w) const {
  return impl_ ? impl_->snapshot_window_requests(w) : std::vector<ReqStateSnap>{};
}
void Engine::restore_window_requests(const std::vector<ReqStateSnap>& snaps) noexcept {
  if (impl_) impl_->restore_window_requests(snaps);
}

namespace {

void write_synthetic_qwen4exp_gguf(const std::filesystem::path& path) {
  struct KvRec {
    std::string key;
    uint32_t type = 0;
    uint32_t u32 = 0;
    float f32 = 0.0f;
    std::string str;
    std::vector<int32_t> i32_arr;
  };
  struct TensorSpec {
    std::string name;
    std::vector<uint64_t> shape;
    float fill_val = 0.0f;
    uint64_t offset = 0;
    uint64_t n_elems = 0;
  };

  auto kv_str = [](std::string k, std::string v) {
    KvRec r;
    r.key = std::move(k);
    r.type = 8u;  // STRING
    r.str = std::move(v);
    return r;
  };
  auto kv_u32 = [](std::string k, uint32_t v) {
    KvRec r;
    r.key = std::move(k);
    r.type = 4u;  // U32
    r.u32 = v;
    return r;
  };
  auto kv_f32 = [](std::string k, float v) {
    KvRec r;
    r.key = std::move(k);
    r.type = 6u;  // F32
    r.f32 = v;
    return r;
  };
  auto kv_i32_arr = [](std::string k, std::vector<int32_t> v) {
    KvRec r;
    r.key = std::move(k);
    r.type = 9u;  // ARRAY
    r.i32_arr = std::move(v);
    return r;
  };

  const std::vector<KvRec> kvs = {
      kv_str("general.architecture", "qwen4exp"),
      kv_u32("general.alignment", 32u),
      kv_u32("qwen4exp.block_count", 2u),
      kv_u32("qwen4exp.embedding_length", 64u),
      kv_u32("qwen4exp.context_length", 256u),
      kv_u32("qwen4exp.vocab_size", 64u),
      kv_u32("qwen4exp.attention.head_count", 12u),
      kv_u32("qwen4exp.attention.head_count_kv", 1u),
      kv_u32("qwen4exp.attention.key_length", 256u),
      kv_u32("qwen4exp.attention.value_length", 256u),
      kv_u32("qwen4exp.rope.dimension_count", 64u),
      kv_u32("qwen4exp.expert_count", 512u),
      kv_u32("qwen4exp.expert_used_count", 2u),
      kv_u32("qwen4exp.expert_feed_forward_length", 32u),
      kv_u32("qwen4exp.expert_shared_feed_forward_length", 32u),
      kv_u32("qwen4exp.ssm.conv_kernel", 4u),
      kv_u32("qwen4exp.ssm.state_size", 128u),
      kv_u32("qwen4exp.ssm.group_count", 1u),
      kv_u32("qwen4exp.ssm.time_step_rank", 1u),
      kv_u32("qwen4exp.ssm.inner_size", 128u),
      kv_u32("qwen4exp.full_attention_interval", 2u),
      kv_u32("qwen4exp.hyper_connection.count", 4u),
      kv_u32("qwen4exp.hyper_connection.low_rank", 32u),
      kv_u32("qwen4exp.attention.indexer.head_count", 1u),
      kv_u32("qwen4exp.attention.indexer.key_length", 128u),
      kv_u32("qwen4exp.attention.indexer.top_k", 64u),
      kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f),
      kv_f32("qwen4exp.rope.freq_base", 1e7f),
      kv_i32_arr("qwen4exp.attention.compress_ratios", {0, 4}),
  };

  std::vector<TensorSpec> tensors;
  auto add_t = [&](std::string name, std::initializer_list<uint64_t> dims, float fill_val = 1e-3f) {
    TensorSpec t;
    t.name = std::move(name);
    t.shape.assign(dims.begin(), dims.end());
    t.fill_val = fill_val;
    t.n_elems = 1;
    for (uint64_t d : t.shape) t.n_elems *= d;
    tensors.push_back(std::move(t));
  };

  add_t("token_embd.weight", {64, 64}, 0.02f);
  add_t("per_layer_token_embd.weight", {64, 64}, 0.01f);
  add_t("output_hc_norm.weight", {256}, 1.0f);
  add_t("output_hc_down.weight", {256, 32}, 0.01f);
  add_t("output_hc_up.weight", {32, 256}, 0.01f);
  add_t("output.weight", {64, 64}, 0.02f);

  for (int l = 0; l < 2; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_t(p + "hc_attn_norm.weight", {256}, 1.0f);
    add_t(p + "hc_attn_down.weight", {256, 32}, 0.01f);
    add_t(p + "hc_attn_up.weight", {32, 256}, 0.01f);
    add_t(p + "hc_attn_inject.weight", {256, 4}, 0.01f);
    add_t(p + "hc_ffn_norm.weight", {256}, 1.0f);
    add_t(p + "hc_ffn_down.weight", {256, 32}, 0.01f);
    add_t(p + "hc_ffn_up.weight", {32, 256}, 0.01f);
    add_t(p + "hc_ffn_inject.weight", {256, 4}, 0.01f);
    add_t(p + "ffn_gate_inp.weight", {64, 512}, 0.005f);
    add_t(p + "ffn_gate_inp_shexp.weight", {64, 1}, 0.005f);
    add_t(p + "ffn_gate_shexp.weight", {64, 32}, 0.01f);
    add_t(p + "ffn_up_shexp.weight", {64, 32}, 0.01f);
    add_t(p + "ffn_down_shexp.weight", {32, 64}, 0.01f);
    add_t(p + "ffn_gate_exps.weight", {64, 32, 512}, 0.005f);
    add_t(p + "ffn_up_exps.weight", {64, 32, 512}, 0.005f);
    add_t(p + "ffn_down_exps.weight", {32, 64, 512}, 0.005f);
    if (l == 0) {
      add_t(p + "attn_qkv.weight", {64, 384}, 0.01f);
      add_t(p + "attn_gate.weight", {64, 128}, 0.01f);
      add_t(p + "ssm_alpha.weight", {64, 1}, 0.01f);
      add_t(p + "ssm_beta.weight", {64, 1}, 0.01f);
      add_t(p + "ssm_out.weight", {128, 64}, 0.01f);
      add_t(p + "ssm_a", {1}, -1.0f);
      add_t(p + "ssm_dt.bias", {1}, 0.1f);
      add_t(p + "ssm_conv1d.weight", {4, 384}, 0.05f);
      add_t(p + "ssm_norm.weight", {128}, 1.0f);
    } else {
      add_t(p + "attn_q.weight", {64, 6144}, 0.01f);
      add_t(p + "attn_k.weight", {64, 256}, 0.01f);
      add_t(p + "attn_v.weight", {64, 256}, 0.01f);
      add_t(p + "attn_output.weight", {3072, 64}, 0.01f);
      add_t(p + "indexer.q_proj.weight", {64, 128}, 0.01f);
      add_t(p + "indexer.k_proj.weight", {64, 128}, 0.01f);
      add_t(p + "attn_q_norm.weight", {256}, 1.0f);
      add_t(p + "attn_k_norm.weight", {256}, 1.0f);
      add_t(p + "indexer.q_norm.weight", {128}, 1.0f);
      add_t(p + "indexer.k_norm.weight", {128}, 1.0f);
    }
  }

  auto align32 = [](uint64_t x) { return (x + 31ull) & ~31ull; };
  uint64_t data_off = 0;
  for (auto& t : tensors) {
    data_off = align32(data_off);
    t.offset = data_off;
    data_off += t.n_elems * sizeof(float);
  }

  std::vector<uint8_t> hdr;
  hdr.reserve(8192);
  auto put_raw = [&](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    hdr.insert(hdr.end(), b, b + n);
  };
  auto put_u32 = [&](uint32_t v) { put_raw(&v, sizeof(v)); };
  auto put_i32 = [&](int32_t v) { put_raw(&v, sizeof(v)); };
  auto put_u64 = [&](uint64_t v) { put_raw(&v, sizeof(v)); };
  auto put_f32 = [&](float v) { put_raw(&v, sizeof(v)); };
  auto put_str = [&](const std::string& s) {
    put_u64(static_cast<uint64_t>(s.size()));
    put_raw(s.data(), s.size());
  };

  put_u32(0x46554747u);  // "GGUF"
  put_u32(3u);           // version 3
  put_u64(static_cast<uint64_t>(tensors.size()));
  put_u64(static_cast<uint64_t>(kvs.size()));

  for (const auto& kv : kvs) {
    put_str(kv.key);
    put_u32(kv.type);
    if (kv.type == 8u) {
      put_str(kv.str);
    } else if (kv.type == 4u) {
      put_u32(kv.u32);
    } else if (kv.type == 6u) {
      put_f32(kv.f32);
    } else if (kv.type == 9u) {
      put_u32(5u);  // I32 element type
      put_u64(static_cast<uint64_t>(kv.i32_arr.size()));
      for (int32_t x : kv.i32_arr) put_i32(x);
    }
  }

  for (const auto& t : tensors) {
    put_str(t.name);
    put_u32(static_cast<uint32_t>(t.shape.size()));
    for (uint64_t d : t.shape) put_u64(d);
    put_u32(0u);  // F32
    put_u64(t.offset);
  }

  const uint64_t padded_hdr = align32(static_cast<uint64_t>(hdr.size()));
  hdr.resize(static_cast<size_t>(padded_hdr), 0u);

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) fail("selftest: cannot create synthetic GGUF {}", path.string());
  out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

  constexpr size_t kChunkFloats = 16384;
  std::vector<float> chunk(kChunkFloats);
  const char zeros[32] = {};
  uint64_t cur_off = 0;
  for (const auto& t : tensors) {
    if (t.offset > cur_off) {
      out.write(zeros, static_cast<std::streamsize>(t.offset - cur_off));
      cur_off = t.offset;
    }
    std::fill(chunk.begin(), chunk.end(), t.fill_val);
    uint64_t rem = t.n_elems;
    while (rem > 0) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, kChunkFloats));
      out.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(n * sizeof(float)));
      rem -= n;
    }
    cur_off += t.n_elems * sizeof(float);
  }
  out.flush();
  if (!out) fail("selftest: failed writing synthetic GGUF {}", path.string());
}

}  // namespace

void selftest_engine_repairs(int device) {
  auto check = [](bool cond, const char* msg) {
    if (!cond) fail("selftest_engine_repairs: {}", msg);
  };

  int prev_dev = 0;
  VX_CK(cudaGetDevice(&prev_dev));
  struct RestoreCallerDev {
    int prev;
    ~RestoreCallerDev() { (void)cudaSetDevice(prev); }
  } restore_caller_dev{prev_dev};
  VX_CK(cudaSetDevice(device));

  cudaDeviceProp prop{};
  VX_CK(cudaGetDeviceProperties(&prop, device));

  const std::filesystem::path tmp_gguf =
      std::filesystem::temp_directory_path() /
      std::format("vx_selftest_repairs_{}_{}.gguf", device, platform::now_ns());
  struct TempGgufGuard {
    std::filesystem::path p;
    ~TempGgufGuard() {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } gguf_guard{tmp_gguf};

  write_synthetic_qwen4exp_gguf(tmp_gguf);

  {
    const gguf::ModelFiles mf = gguf::ModelFiles::open(tmp_gguf);
    check(mf.validate().empty(), "synthetic 2-layer qwen4exp GGUF must pass ModelFiles::validate()");
    const model::ModelBinding mb = model::bind_qwen4exp(mf);
    check(mb.missing.empty() && mb.unknown.empty(), "synthetic qwen4exp ModelBinding must have zero missing/unknown tensors");

    Config base_cfg;
    base_cfg.device = device;
    base_cfg.sel.mode = kern::Mode::Reproducible;
    base_cfg.max_context = 256;
    base_cfg.max_requests = 1;
    base_cfg.max_rows = 2;
    base_cfg.prefill_allowed = false;
    base_cfg.ple_direct = false;
    base_cfg.tracks_off = {"s3", "s4", "s5"};
    base_cfg.card.name = prop.name;
    base_cfg.card.vram = prop.totalGlobalMem;
    base_cfg.card.cc_major = prop.major;
    base_cfg.card.cc_minor = prop.minor;
    base_cfg.card.set_pcie_link(3, 16, 3, 16, true);
    base_cfg.cached_h2d_gbs = 12.0;
    base_cfg.cached_d2h_gbs = 12.0;
    base_cfg.cached_hbm_gbs = 800.0;

    // 1. Real Engine::open_request() rollback with kv_pool_pages = 1.
    {
      Config c1 = base_cfg;
      c1.max_requests = 1;
      c1.max_rows = 1;
      c1.kv_pool_pages = 1;
      Engine eng(mf, mb, c1);
      check(eng.paged_kv_enabled() && eng.kv_total_pages() == 1 && eng.kv_free_pages() == 1,
            "open_request rollback setup must initialize 1 usable KV page");

      const int r0 = eng.open_request();
      check(r0 == 0 && eng.kv_free_pages() == 0, "initial open_request must allocate the sole KV page");
      const auto retained = eng.get_request_kv_pages(r0, 1);
      check(retained.size() == 1 && retained[0] == 0, "get_request_kv_pages must return page 0");
      eng.retain_kv_pages(retained);
      eng.close_request(r0);
      check(!eng.impl().reqs[0].used && eng.kv_free_pages() == 0,
            "closing slot 0 with external prefix retention must leave 0 free pages");

      bool threw_exhausted = false;
      try {
        (void)eng.open_request();
      } catch (const ResourceExhaustedError& e) {
        threw_exhausted = (e.slot == 0);
      }
      check(threw_exhausted, "open_request with 0 free KV pages must throw ResourceExhaustedError");
      check(!eng.impl().reqs[0].used, "open_request failure must roll back reqs[0].used to false");

      eng.release_kv_pages(retained);
      check(eng.kv_free_pages() == 1, "releasing retained KV page must restore free page count to 1");
      const int r1 = eng.open_request();
      check(r1 == 0, "open_request must succeed on slot 0 after rollback and page release");
      std::vector<int32_t> next;
      eng.step({{r1, 1, false}}, next, nullptr, false);
      check(next.size() == 1 && next[0] >= 0 && next[0] < 64 && eng.position(r1) == 1,
            "reopened slot 0 must execute a real GPU decode step cleanly");
      eng.close();
    }

    // 2. Real Engine::ensure_kv_pages() 2-phase CoW rollback + evict_cb + D2H P.block_table check
    //    (with kv_pool_pages = 2 and direct Phase 2 upload failure rollback verification).
    {
      Config c2 = base_cfg;
      c2.max_requests = 2;
      c2.max_rows = 2;
      c2.kv_pool_pages = 2;
      Engine eng(mf, mb, c2);
      check(eng.paged_kv_enabled() && eng.kv_total_pages() == 2 && eng.kv_free_pages() == 2,
            "CoW rollback setup must initialize 2 usable KV pages");

      const int r0 = eng.open_request();
      check(r0 == 0 && eng.kv_free_pages() == 1, "r0 must take physical page 0");
      eng.ensure_kv_pages(r0, 128, 0);
      check(eng.kv_free_pages() == 0, "r0 spanning 2 pages must consume both physical pages");
      const auto orig_pages = eng.get_request_kv_pages(r0, 2);
      check(orig_pages.size() == 2 && orig_pages[0] == 0 && orig_pages[1] == 1,
            "r0 must own physical pages {0, 1}");

      eng.retain_kv_pages(orig_pages);

      int evict_calls = 0;
      eng.set_kv_evict_callback([&](int) -> int {
        ++evict_calls;
        if (evict_calls == 1) {
          eng.release_kv_pages({orig_pages[0]});
          return 1;
        }
        return 0;
      });

      bool cow_threw = false;
      try {
        eng.ensure_kv_pages(r0, 128, 0);
      } catch (const ResourceExhaustedError& e) {
        cow_threw = (e.slot == r0);
      }
      check(cow_threw && evict_calls >= 1,
            "CoW ensure_kv_pages must throw ResourceExhaustedError when page 1 cannot split");
      check(eng.get_request_kv_pages(r0, 2) == orig_pages && eng.kv_free_pages() == 0,
            "failed CoW ensure_kv_pages must keep slot_pages[r0] == {0, 1} and leak zero pages");

      eng.set_kv_evict_callback(nullptr);
      eng.release_kv_pages({orig_pages[1]});
      eng.set_position(r0, 1, -1, {1});
      check(eng.kv_free_pages() == 1, "releasing logical page 1 must return physical page 1 to free_pages");
      eng.retain_kv_pages({orig_pages[0]});

      int evict_calls_2 = 0;
      eng.set_kv_evict_callback([&](int) -> int {
        ++evict_calls_2;
        return 0;
      });
      bool cow_d2d_threw = false;
      try {
        eng.ensure_kv_pages(r0, 128, 0);
      } catch (const ResourceExhaustedError&) {
        cow_d2d_threw = true;
      }
      check(cow_d2d_threw && evict_calls_2 >= 1,
            "2-page CoW with 1 free page must throw after Phase 1 D2D copy on page 0");
      check(eng.kv_free_pages() == 1 && eng.impl().kv_pool.ref_count[0] == 2 && eng.impl().kv_pool.ref_count[1] == 0,
            "Phase 1 unwind must return fresh physical page 1 to free_pages and preserve ref_count[0] == 2");

      VX_CK(cudaStreamSynchronize(eng.impl().st));
      const int max_pg = eng.impl().D.max_pages;
      std::vector<int32_t> dev_bt(static_cast<size_t>(max_pg), -1);
      VX_CK(cudaMemcpy(dev_bt.data(), eng.impl().P.block_table, dev_bt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
      const int32_t exp_p0 = static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, 0u));
      const int32_t exp_sink =
          static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, static_cast<uint32_t>(eng.impl().kv_pool.sink_page)));
      check(dev_bt[0] == exp_p0 && dev_bt[1] == exp_sink,
            "device P.block_table must remain unchanged at {phys 0, sink} after Phase 1 CoW rollback");

      {
        KvPagePool pool;
        std::vector<int32_t> host_bt(4, 0);
        pool.init(1, 1, 4, 64, 2, 3, 2, false, host_bt.data());
        pool.ensure_pages(0, 64, 0, [](int32_t, int32_t) {}, [](int) {});
        pool.retain_pages({0});
        bool upload_threw = false;
        try {
          pool.ensure_pages(
              0, 64, 0,
              [](int32_t, int32_t) {},
              [](int) { fail_device(0, "simulated block-table upload fault"); });
        } catch (const DeviceFaultError&) {
          upload_threw = true;
        }
        const int32_t ent0 = static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, 0u));
        const int32_t ent_sink = static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, 2u));
        check(upload_threw && pool.free_page_count() == 1 && pool.ref_count[0] == 2 && pool.ref_count[1] == 0,
              "Phase 2 upload throw must release new_phys back to free_pages and keep prev_phys ref_count");
        check(host_bt[0] == ent0 && host_bt[1] == ent_sink,
              "Phase 2 upload throw must rebuild h_bt so freed new_phys IDs never remain in host_bt");
      }

      eng.release_kv_pages({orig_pages[0]});
      eng.close();
    }

    // 3. 2-stage MultiEngine pre-launch and mid-window RequestError recovery.
    {
      multi::PipelineConfig pc;
      pc.base = base_cfg;
      pc.base.max_requests = 2;
      pc.base.max_rows = 2;
      pc.link = "auto";
      multi::StageSpec s0, s1;
      s0.device = device;
      s0.layer_begin = 0;
      s0.layer_end = 1;
      s1.device = device;
      s1.layer_begin = 1;
      s1.layer_end = 2;
      pc.stages = {s0, s1};

      multi::MultiEngine pipe(mf, mb, pc);
      const int req = pipe.open_request();
      check(req == 0, "2-stage MultiEngine open_request must return slot 0");

      auto make_win = [&](int r_id, int pos, int32_t tok) {
        WindowIn w;
        w.kind = WindowKind::Decode;
        w.rows.push_back({r_id, pos, 0, -1, tok, exec::kRowCommit});
        return w;
      };

      StepOut out;
      pipe.run_window(make_win(req, 0, 1), out, false);
      check(out.next.size() == 1 && pipe.position(req) == 1 &&
                multi::stage_epoch(pipe.stage(0)) == 1u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)),
            "baseline 2-stage window must advance both stages to epoch 1 and position 1");

      bool pre1_threw = false;
      try {
        pipe.run_window(make_win(req, 1, 999999), out, false);
      } catch (const RequestError&) {
        pre1_threw = true;
      }
      check(pre1_threw && multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)) &&
                pipe.position(req) == 1,
            "Phase 1 pre-launch RequestError must preserve stage_epoch equality and request position");

      pipe.stage(1).impl().before_stage = [](Engine::Impl& e) {
        e.before_stage = nullptr;
        fail_request(0, "selftest injected stage 1 stage_run RequestError");
      };
      bool pre2_threw = false;
      try {
        pipe.run_window(make_win(req, 1, 2), out, false);
      } catch (const RequestError&) {
        pre2_threw = true;
      }
      const uint32_t ep_after_pre2 = multi::stage_epoch(pipe.stage(0));
      check(pre2_threw && ep_after_pre2 == 2u && ep_after_pre2 == multi::stage_epoch(pipe.stage(1)) &&
                pipe.position(req) == 1,
            "Phase 2 stage_run RequestError on stage 1 must abort stage 0 and align both stages to epoch 2");

      pipe.run_window(make_win(req, 1, 2), out, false);
      check(out.next.size() == 1 && pipe.position(req) == 2 &&
                multi::stage_epoch(pipe.stage(0)) == 3u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)),
            "window following Phase 2 recovery must succeed at epoch 3");

      pipe.stage(0).impl().before_sync = [](Engine::Impl& e) {
        e.before_sync = nullptr;
        fail_request(0, "selftest injected stage 0 mid-window RequestError");
      };
      bool mid0_threw = false;
      try {
        pipe.run_window(make_win(req, 2, 3), out, false);
      } catch (const RequestError&) {
        mid0_threw = true;
      }
      check(mid0_threw && multi::stage_epoch(pipe.stage(0)) == 4u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)) &&
                pipe.stage(0).position(req) == 2 && pipe.stage(1).position(req) == 2,
            "Phase 4 mid-window RequestError on stage 0 must drain all stages, keep epochs equal, and roll back position");

      pipe.stage(1).impl().before_sync = [](Engine::Impl& e) {
        e.before_sync = nullptr;
        fail_request(0, "selftest injected stage 1 mid-window RequestError");
      };
      bool mid1_threw = false;
      try {
        pipe.run_window(make_win(req, 2, 3), out, false);
      } catch (const RequestError&) {
        mid1_threw = true;
      }
      check(mid1_threw && multi::stage_epoch(pipe.stage(0)) == 5u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)) &&
                pipe.stage(0).position(req) == 2 && pipe.stage(1).position(req) == 2,
            "Phase 4 mid-window RequestError on stage 1 must roll back stage 0 position and keep epochs equal");

      const int req_clean = pipe.open_request();
      check(req_clean == 1, "pipeline must remain unsealed and admit a new request after mid-window RequestError");
      pipe.run_window(make_win(req_clean, 0, 4), out, false);
      check(out.next.size() == 1 && pipe.position(req_clean) == 1 &&
                multi::stage_epoch(pipe.stage(0)) == 6u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)),
            "next run_window after mid-window RequestError recovery must succeed at epoch 6");

      pipe.close();
    }
  }
}

void kcheck_volta_p15(int& fails) {
#if defined(CX_ARCH_PACK_VOLTA)
  using namespace vx::kern;
  auto line = [&](bool ok, const std::string& msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
    if (!ok) ++fails;
  };
  auto dev_copy = [](const void* p, size_t n) {
    void* d = nullptr;
    VX_CK(cudaMalloc(&d, n));
    VX_CK(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice));
    return d;
  };
  std::mt19937 rng(20261209u);
  std::normal_distribution<float> nd(0.f, 1.f);

  // 1) Verify l1x_q8s_tc2_kernel (NP=1,2) and l1x_q8s_tc2_128_kernel (NP=4) directly across R={4,8,16}
  {
    const int K = 2048, M = 512, Rmax = 16;
    const int64_t rb = (K / 32) * 34;
    std::vector<uint8_t> h_q8(static_cast<size_t>(M) * rb);
    for (int r = 0; r < M; ++r) {
      for (int b = 0; b < K / 32; ++b) {
        uint8_t* blk = h_q8.data() + static_cast<size_t>(r) * rb + b * 34;
        const __half dh = __float2half((0.02f + 0.08f * static_cast<float>((r * 7 + b * 13) % 19) / 19.f) *
                                       (((r + b) & 1) ? 1.f : -1.f));
        std::memcpy(blk, &dh, 2);
        for (int j = 0; j < 32; ++j)
          blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 31 + b * 17 + j * 11) % 251) - 125));
      }
    }
    std::vector<uint8_t> h_q8s(h_q8.size());
    dense::p15::pack_q8_to_q8s_down(h_q8.data(), h_q8s.data(), M, K);
    std::vector<float> h_wf(static_cast<size_t>(M) * K);
    for (int r = 0; r < M; ++r)
      quant::dequant_row(T_Q8_0, h_q8.data() + static_cast<size_t>(r) * rb, h_wf.data() + static_cast<size_t>(r) * K, K);
    std::vector<float> h_x(static_cast<size_t>(Rmax) * K);
    for (auto& v : h_x) v = nd(rng);
    std::vector<double> h_ref(static_cast<size_t>(Rmax) * M, 0.0), h_den(h_ref.size(), 0.0);
    for (int t = 0; t < Rmax; ++t) {
      for (int o = 0; o < M; ++o) {
        double s = 0.0, a = 0.0;
        for (int k = 0; k < K; ++k) {
          const double p = static_cast<double>(h_wf[static_cast<size_t>(o) * K + k]) *
                           static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
          s += p;
          a += std::fabs(p);
        }
        h_ref[static_cast<size_t>(t) * M + o] = s;
        h_den[static_cast<size_t>(t) * M + o] = a;
      }
    }
    auto* d_q8s = static_cast<uint8_t*>(dev_copy(h_q8s.data(), h_q8s.size()));
    auto* d_x = static_cast<float*>(dev_copy(h_x.data(), h_x.size() * sizeof(float)));
    float* d_y = nullptr;
    VX_CK(cudaMalloc(&d_y, h_ref.size() * sizeof(float)));
    for (int rtest : {4, 8, 16}) {
      GemvArgs a{};
      a.nseg = 1;
      a.seg[0] = {d_q8s, rb, M, d_y, M, EPI_NONE};
      a.total_rows = M;
      a.ncols = K;
      a.x = d_x;
      a.ldx = K;
      a.rows = rtest;
      dense::p15::l1x_launch_q8s(a, rtest, nullptr);
      VX_CK(cudaGetLastError());
      std::vector<float> h_got(static_cast<size_t>(rtest) * M);
      VX_CK(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double err_tc = 0.0;
      bool fin = true;
      for (size_t i = 0; i < h_got.size(); ++i) {
        fin &= std::isfinite(h_got[i]);
        err_tc = std::max(err_tc, std::fabs(h_got[i] - h_ref[i]) / std::max(h_den[i], 1e-30));
      }
      line(fin && err_tc <= 1e-5, std::format("q8s l1x_tc2 R={} ({}x{}): max |err|/sum|wx| = {:.2e}", rtest, M, K, err_tc));
    }
    cudaFree(d_q8s), cudaFree(d_x), cudaFree(d_y);
  }

  // 2) Verify hc_down_q8s_r1 (4-CTA inject, F32 & Q8_0 inject weights) + hc_up_q8s_r1 vs FP64 for H=2048, pre_ss={0,1}
  for (int H_hc : {2048}) {
    const int M_hc = H_hc / 8, K_hc = 4 * H_hc;
    const int64_t dn_rb = (K_hc / 32) * 34;
    const int64_t up_rb_q8 = (M_hc / 32) * 34;
    const int64_t up_rb_q8s = dense::p15::q8s_up_row_bytes(M_hc);
    std::vector<uint8_t> h_dn_q8(static_cast<size_t>(M_hc) * dn_rb);
    std::vector<uint8_t> h_up_q8(static_cast<size_t>(K_hc) * up_rb_q8);
    std::vector<uint8_t> h_inj_q8(static_cast<size_t>(4) * dn_rb);
    for (int r = 0; r < M_hc; ++r)
      for (int b = 0; b < K_hc / 32; ++b) {
        uint8_t* p = h_dn_q8.data() + static_cast<size_t>(r) * dn_rb + b * 34;
        const __half dh = __float2half(0.03f * (((r + b) & 1) ? 1.f : -1.f));
        std::memcpy(p, &dh, 2);
        for (int j = 0; j < 32; ++j) p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 13 + b * 7 + j * 5) % 121) - 60));
      }
    for (int r = 0; r < K_hc; ++r)
      for (int b = 0; b < M_hc / 32; ++b) {
        uint8_t* p = h_up_q8.data() + static_cast<size_t>(r) * up_rb_q8 + b * 34;
        const __half dh = __float2half(0.02f * (((r + b) & 1) ? 1.f : -1.f));
        std::memcpy(p, &dh, 2);
        for (int j = 0; j < 32; ++j) p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 11 + b * 19 + j * 3) % 121) - 60));
      }
    for (int r = 0; r < 4; ++r)
      for (int b = 0; b < K_hc / 32; ++b) {
        uint8_t* p = h_inj_q8.data() + static_cast<size_t>(r) * dn_rb + b * 34;
        const __half dh = __float2half(0.015f * (((r + b) & 1) ? 1.f : -1.f));
        std::memcpy(p, &dh, 2);
        for (int j = 0; j < 32; ++j) p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 17 + b * 23 + j * 7) % 121) - 60));
      }
    std::vector<uint8_t> h_dn_q8s(h_dn_q8.size()), h_up_q8s(static_cast<size_t>(K_hc) * up_rb_q8s);
    dense::p15::pack_q8_to_q8s_down(h_dn_q8.data(), h_dn_q8s.data(), M_hc, K_hc);
    dense::p15::pack_q8_to_q8s_up(h_up_q8.data(), h_up_q8s.data(), K_hc, M_hc);
    std::vector<float> h_dn_f(static_cast<size_t>(M_hc) * K_hc), h_up_f(static_cast<size_t>(K_hc) * M_hc);
    std::vector<float> h_inj_f32(static_cast<size_t>(4) * K_hc);
    for (int r = 0; r < M_hc; ++r) quant::dequant_row(T_Q8_0, h_dn_q8.data() + static_cast<size_t>(r) * dn_rb, h_dn_f.data() + static_cast<size_t>(r) * K_hc, K_hc);
    for (int r = 0; r < K_hc; ++r) quant::dequant_row(T_Q8_0, h_up_q8.data() + static_cast<size_t>(r) * up_rb_q8, h_up_f.data() + static_cast<size_t>(r) * M_hc, M_hc);
    for (int r = 0; r < 4; ++r) quant::dequant_row(T_Q8_0, h_inj_q8.data() + static_cast<size_t>(r) * dn_rb, h_inj_f32.data() + static_cast<size_t>(r) * K_hc, K_hc);
    std::vector<float> h_hyp(K_hc), h_nw(K_hc);
    for (auto& v : h_hyp) v = nd(rng) * 0.5f;
    for (auto& v : h_nw) v = 0.7f + 0.2f * nd(rng);
    const float eps_hc = 1e-6f;
    double rv_ref[4] = {};
    std::vector<double> hyp4_ref(K_hc);
    for (int s = 0; s < 4; ++s) {
      double ss = 0.0;
      for (int i = 0; i < H_hc; ++i) {
        const double hv = h_hyp[s * H_hc + i];
        ss += hv * hv;
        hyp4_ref[s * H_hc + i] = hv * h_nw[s * H_hc + i];
      }
      rv_ref[s] = 1.0 / std::sqrt(ss / H_hc + eps_hc);
    }
    std::vector<double> t320_ref(M_hc, 0.0), inj_ref(4, 0.0), mix_ref(H_hc, 0.0);
    for (int o = 0; o < M_hc; ++o) {
      double tot = 0.0;
      for (int s = 0; s < 4; ++s) {
        double acc = 0.0;
        for (int i = 0; i < H_hc; ++i) acc += h_dn_f[static_cast<size_t>(o) * K_hc + s * H_hc + i] * hyp4_ref[s * H_hc + i];
        tot += acc * rv_ref[s];
      }
      const double z = tot * 0.25;
      t320_ref[o] = z / (1.0 + std::exp(-z));
    }
    for (int r = 0; r < 4; ++r) {
      double tot = 0.0;
      for (int s = 0; s < 4; ++s) {
        double acc = 0.0;
        for (int i = 0; i < H_hc; ++i) acc += h_inj_f32[static_cast<size_t>(r) * K_hc + s * H_hc + i] * hyp4_ref[s * H_hc + i];
        tot += acc * rv_ref[s];
      }
      inj_ref[r] = 2.0 / (1.0 + std::exp(-(tot * 0.25)));
    }
    for (int i = 0; i < H_hc; ++i) {
      double m = 0.0;
      for (int s = 0; s < 4; ++s) {
        double acc = 0.0;
        for (int o = 0; o < M_hc; ++o) acc += h_up_f[static_cast<size_t>(s * H_hc + i) * M_hc + o] * t320_ref[o];
        m += (1.0 / (1.0 + std::exp(-acc))) * (rv_ref[s] * 0.25) * hyp4_ref[s * H_hc + i];
      }
      mix_ref[i] = m;
    }
    auto* d_dn = static_cast<uint8_t*>(dev_copy(h_dn_q8s.data(), h_dn_q8s.size()));
    auto* d_up = static_cast<uint8_t*>(dev_copy(h_up_q8s.data(), h_up_q8s.size()));
    auto* d_iw_f32 = static_cast<uint8_t*>(dev_copy(h_inj_f32.data(), h_inj_f32.size() * 4));
    auto* d_iw_q8 = static_cast<uint8_t*>(dev_copy(h_inj_q8.data(), h_inj_q8.size()));
    auto* d_hyp = static_cast<float*>(dev_copy(h_hyp.data(), h_hyp.size() * sizeof(float)));
    auto* d_nw = static_cast<float*>(dev_copy(h_nw.data(), h_nw.size() * sizeof(float)));
    float *d_hyp4s = nullptr, *d_t320 = nullptr, *d_inj = nullptr, *d_mix = nullptr;
    VX_CK(cudaMalloc(&d_hyp4s, K_hc * 4));
    VX_CK(cudaMalloc(&d_t320, M_hc * 4));
    VX_CK(cudaMalloc(&d_inj, 16));
    VX_CK(cudaMalloc(&d_mix, H_hc * 4));
    for (int inj_t : {static_cast<int>(T_F32), static_cast<int>(T_Q8_0)}) {
      const uint8_t* d_iw = (inj_t == T_Q8_0) ? d_iw_q8 : d_iw_f32;
      const int64_t irb = (inj_t == T_Q8_0) ? dn_rb : static_cast<int64_t>(K_hc) * 4;
      for (int pre : {0, 1}) {
        VX_CK(cudaMemset(d_t320, 0, M_hc * 4));
        VX_CK(cudaMemset(d_inj, 0, 16));
        VX_CK(cudaMemset(d_mix, 0, H_hc * 4));
        if (pre == 1) {
          const int slot_hc = dense::tc2_slot(nullptr);
          if (H_hc == 2048) dense::p15::hc_ss4_hyp4s_kernel<2048><<<dim3(8, 1), 256>>>(nullptr, 0, 1, slot_hc, d_hyp, d_nw, d_hyp4s);
          else dense::p15::hc_ss4_hyp4s_kernel<2560><<<dim3(10, 1), 256>>>(nullptr, 0, 1, slot_hc, d_hyp, d_nw, d_hyp4s);
        }
        dense::p15::launch_hc_q8s(nullptr, 1, d_dn, d_up, d_iw, inj_t, irb, true,
                                  d_nw, eps_hc, d_hyp, K_hc, d_hyp4s, d_t320, M_hc, d_inj, d_mix, pre != 0, nullptr, H_hc, true);
        VX_CK(cudaGetLastError());
        std::vector<float> got_t(M_hc), got_i(4), got_m(H_hc);
        VX_CK(cudaMemcpy(got_t.data(), d_t320, M_hc * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(got_i.data(), d_inj, 16, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(got_m.data(), d_mix, H_hc * 4, cudaMemcpyDeviceToHost));
        double em_t = 0.0, em_i = 0.0, em_m = 0.0;
        bool fin_ok = true;
        for (int o = 0; o < M_hc; ++o) { fin_ok &= std::isfinite(got_t[o]); em_t = std::max(em_t, std::fabs(got_t[o] - t320_ref[o])); }
        for (int r = 0; r < 4; ++r) { fin_ok &= std::isfinite(got_i[r]); em_i = std::max(em_i, std::fabs(got_i[r] - inj_ref[r])); }
        for (int i = 0; i < H_hc; ++i) { fin_ok &= std::isfinite(got_m[i]); em_m = std::max(em_m, std::fabs(got_m[i] - mix_ref[i])); }
        line(fin_ok && em_t <= 1e-4 && em_i <= 1e-4 && em_m <= 1e-4,
             std::format("hc_q8s_r1 H={} inj={} pre_ss={}: max_t {:.2e}, max_inj {:.2e}, max_mix {:.2e}",
                         H_hc, inj_t == T_Q8_0 ? "Q8_0" : "F32", pre, em_t, em_i, em_m));
      }
    }
    cudaFree(d_dn), cudaFree(d_up), cudaFree(d_iw_f32), cudaFree(d_iw_q8), cudaFree(d_hyp), cudaFree(d_nw);
    cudaFree(d_hyp4s), cudaFree(d_t320), cudaFree(d_inj), cudaFree(d_mix);
  }
#else
  (void)fails;
#endif
}

}  // namespace vx::gpu
