// Wave 4: Multi-GPU Asymmetric 40GbE RemoteAux Worker Daemon for Mistral 5 / NemoChonk (`vx m5-aux-worker`).
//
// Runs on secondary GPU server (e.g., `epyc2`: 2x V100-16G + 1x V100-32G = 64 GiB VRAM):
// - Opens <model.gguf> (local SSD or NFS mount), validates Mistral 5 architecture & optional ragged
//   `blk.L.ffn_exp_ff` (`I32[E]`) tensors.
// - Probes local GPUs and reports per-GPU usable expert VRAM budgets on HELLO.
// - On ASSIGN, partitions assigned (layer, expert) pairs across local GPUs proportionally to free VRAM
//   (so every layer fans out across all GPUs in parallel!), swizzles ONLY assigned live experts straight
//   from GGUF via `quant::vtq::pack_vtq_matrix_qp` into compact zero-fragmentation Quadpair VRAM arenas.
// - On EXEC, runs the exact same `vx::mistral5::kern::launch_m5_moe_vtq_*` kernels as local VRAM experts
//   across all active GPUs in parallel, deterministically AVX2-sums partial [R, D_lat] outputs, and
//   returns overflow-guarded FP16 (or exact FP32 in det/exact mode).
#include "mistral5/mistral5_remote_aux.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "gguf/gguf.h"
#include "mistral5/mistral5_env.h"
#include "mistral5/vtq_mod/mistral5_kernels.cuh"
#include "mistral5/mistral5_wave6_helpers.h"
#include "model/qwen4exp.h"
#include "platform/platform.h"
#include "quant/vtq.h"

namespace vx::mistral5 {
namespace kern = vx::mistral5::vtq_mod::kern;

namespace {

inline void worker_cpu_pause() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  asm volatile("pause" ::: "memory");
#endif
}

// Detects active translating Linux host IOMMU (AMD-Vi / Intel VT-d) without passthrough (`iommu=pt` / `*_iommu=off`).
// Identical guard to mistral5_engine_impl.cuh: on strict-IOMMU hosts, direct PCIe P2P BAR1 writes can trigger
// AMD-Vi IO_PAGE_FAULT / Xid 154 while native NVLink and host-mediated reduction remain 100% safe.
inline bool worker_host_iommu_strict_pcie() {
#if defined(__linux__)
  std::error_code ec;
  bool has_groups = false;
  if (std::filesystem::exists("/sys/kernel/iommu_groups", ec)) {
    for (auto it = std::filesystem::directory_iterator("/sys/kernel/iommu_groups", ec);
         !ec && it != std::filesystem::directory_iterator(); ++it) {
      has_groups = true;
      break;
    }
  }
  if (!has_groups) return false;
  std::ifstream f("/proc/cmdline");
  std::string cmdline;
  if (f && std::getline(f, cmdline)) {
    std::istringstream iss(cmdline);
    std::string tok;
    while (iss >> tok) {
      if (tok == "iommu=pt" || tok == "iommu.passthrough=1" ||
          tok == "amd_iommu=off" || tok == "intel_iommu=off") {
        return false;
      }
    }
  }
  return true;
#else
  return false;
#endif
}

const gguf::TensorInfo* find_m5_role(const gguf::ModelFiles& mf, const std::string& pfx,
                                     const std::string& role, bool required = true) {
  if (const auto* t = mf.tensor(pfx + role + ".weight")) return t;
  if (const auto* t = mf.tensor(pfx + role)) return t;
  if (required) fail("m5-aux-worker: missing required tensor '{}{}'", pfx, role);
  return nullptr;
}

struct WorkerLayerMeta {
  bool is_moe = false;
  bool is_ragged = false;
  int vtype_up = 0;
  int vtype_dn = 0;
  int layer_max_ff = 0;
  size_t up_row_bytes = 0;
  size_t dn_blk_bytes = 0;
  const uint8_t* src_up_base = nullptr;
  const uint8_t* src_dn_base = nullptr;
  std::vector<int32_t> exp_ff;
  std::vector<uint64_t> gguf_up_off;
  std::vector<uint64_t> gguf_dn_off;
};

struct WorkerModelIndex {
  gguf::ModelFiles mf;
  model::ModelBinding mb;
  int n_layer = 0;
  int n_moe = 0;
  int E = 0;
  int D_lat = 0;
  int max_exp_ff = 128;
  float clamp_c = 16.0f;
  bool w_dn_neuron_major = false;  // Wave 6C-2: GGUF mistral5.vtq_w_dn_layout == "neuron_major"
  M5CheckpointFingerprint checkpoint_fp{};
  std::vector<WorkerLayerMeta> layers;
};

bool load_worker_model_index(const std::string& path, WorkerModelIndex* out, std::string* err) {
  try {
    out->mf = gguf::ModelFiles::open(platform::utf8_path(path));
    out->mb = model::bind_model(out->mf);
    const auto& hp = out->mb.hp;
    if (!hp.is_mistral5()) {
      if (err) *err = "m5-aux-worker: model architecture '" + hp.arch + "' is not mistral5";
      return false;
    }
    out->n_layer = hp.n_layer;
    out->E = hp.n_expert > 0 ? hp.n_expert : 512;
    out->D_lat = hp.moe_latent_dim > 0 ? hp.moe_latent_dim : hp.n_embd;
    out->clamp_c = static_cast<float>(hp.relu_sqr_clamp);
    const auto* kv_wdn = out->mf.kv(kM5VtqWDnLayoutKey);
    out->w_dn_neuron_major =
        kv_wdn && kv_wdn->type == gguf::ValueType::STRING && m5_is_vtq_w_dn_neuron_major(kv_wdn->s.c_str());
    out->n_moe = 0;
    out->max_exp_ff = 128;
    out->layers.assign(static_cast<size_t>(out->n_layer), WorkerLayerMeta{});

    const int def_exp_ff = hp.expert_ff > 0 ? hp.expert_ff : 4096;
    for (int l = 0; l < out->n_layer; ++l) {
      if (out->mb.ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
      ++out->n_moe;
      WorkerLayerMeta& lm = out->layers[static_cast<size_t>(l)];
      lm.is_moe = true;
      const std::string pfx = std::format("blk.{}.", l);
      const auto* tu = find_m5_role(out->mf, pfx, "ffn_up_exps");
      const auto* td = find_m5_role(out->mf, pfx, "ffn_down_exps");
      if (!quant::vtq::is_vtq(static_cast<int>(tu->type)) ||
          !quant::vtq::is_vtq(static_cast<int>(td->type))) {
        if (err) *err = "m5-aux-worker: routed experts in layer " + std::to_string(l) + " must be VTQ";
        return false;
      }
      lm.vtype_up = static_cast<int>(tu->type);
      lm.vtype_dn = static_cast<int>(td->type);
      lm.up_row_bytes = static_cast<size_t>(out->D_lat >> 7) * static_cast<size_t>(quant::vtq::block_bytes(lm.vtype_up));
      lm.dn_blk_bytes = static_cast<size_t>(out->D_lat) * static_cast<size_t>(quant::vtq::block_bytes(lm.vtype_dn));
      lm.src_up_base = out->mf.tensor_data(*tu);
      lm.src_dn_base = out->mf.tensor_data(*td);

      if (const auto* teff = find_m5_role(out->mf, pfx, "ffn_exp_ff", false)) {
        if (teff->type != static_cast<uint32_t>(GgmlType::I32) ||
            teff->n_elems != static_cast<uint64_t>(out->E) ||
            teff->nbytes < static_cast<uint64_t>(out->E) * sizeof(int32_t)) {
          if (err) *err = "m5-aux-worker: invalid ffn_exp_ff tensor in layer " + std::to_string(l);
          return false;
        }
        lm.exp_ff.resize(static_cast<size_t>(out->E));
        std::memcpy(lm.exp_ff.data(), out->mf.tensor_data(*teff), static_cast<size_t>(out->E) * sizeof(int32_t));
        int mn = std::numeric_limits<int>::max();
        int mx = 0;
        for (int e = 0; e < out->E; ++e) {
          const int32_t ffe = lm.exp_ff[static_cast<size_t>(e)];
          if (ffe < 0 || ffe > 262144 || (ffe % 128) != 0) {
            if (err) *err = "m5-aux-worker: invalid ffn_exp_ff value in layer " + std::to_string(l);
            return false;
          }
          mn = std::min(mn, static_cast<int>(ffe));
          mx = std::max(mx, static_cast<int>(ffe));
        }
        lm.layer_max_ff = mx;
        lm.is_ragged = (mn != mx) || (mn == 0);
      } else {
        int eff = def_exp_ff;
        if (static_cast<size_t>(l) < hp.exp_ff_lengths.size() && hp.exp_ff_lengths[static_cast<size_t>(l)] >= 0) {
          eff = hp.exp_ff_lengths[static_cast<size_t>(l)];
        }
        if (eff < 0 || eff > 262144 || (eff % 128) != 0) {
          if (err) *err = "m5-aux-worker: invalid expert_feed_forward_length in layer " + std::to_string(l);
          return false;
        }
        lm.exp_ff.assign(static_cast<size_t>(out->E), eff);
        lm.layer_max_ff = eff;
        lm.is_ragged = (eff == 0);
      }
      out->max_exp_ff = std::max(out->max_exp_ff, lm.layer_max_ff);
      lm.gguf_up_off.assign(static_cast<size_t>(out->E + 1), 0ULL);
      lm.gguf_dn_off.assign(static_cast<size_t>(out->E + 1), 0ULL);
      for (int e = 0; e < out->E; ++e) {
        const int ffe = lm.exp_ff[static_cast<size_t>(e)];
        lm.gguf_up_off[static_cast<size_t>(e + 1)] =
            lm.gguf_up_off[static_cast<size_t>(e)] + static_cast<uint64_t>(ffe) * static_cast<uint64_t>(lm.up_row_bytes);
        lm.gguf_dn_off[static_cast<size_t>(e + 1)] =
            lm.gguf_dn_off[static_cast<size_t>(e)] + static_cast<uint64_t>(ffe >> 7) * static_cast<uint64_t>(lm.dn_blk_bytes);
      }
      if (lm.gguf_up_off[static_cast<size_t>(out->E)] > tu->nbytes ||
          lm.gguf_dn_off[static_cast<size_t>(out->E)] > td->nbytes) {
        if (err) *err = "m5-aux-worker: routed expert tensor truncated in layer " + std::to_string(l);
        return false;
      }
    }
    out->checkpoint_fp = compute_m5_checkpoint_fingerprint(out->mf, out->mb.hp);
    return true;
  } catch (const std::exception& e) {
    if (err) *err = std::string("m5-aux-worker: failed to open model: ") + e.what();
    return false;
  }
}

uint64_t compute_worker_exec_scratch_bytes(int max_rows, int d_lat, int max_exp_ff, size_t total_vram) {
  const int mr = std::max(max_rows, 64);
  int cells_cap = (total_vram <= (20ULL << 30) || max_exp_ff > 4096)
                      ? std::max(1024, static_cast<int>((128ULL << 20) / (static_cast<size_t>(max_exp_ff) * sizeof(float))))
                      : 8192;
  cells_cap = std::min(cells_cap, std::max(mr * 16, 1024));
  const int det_cap = std::min(cells_cap, 640);
  uint64_t b = 0;
  b += static_cast<uint64_t>(mr) * static_cast<uint64_t>(d_lat) * sizeof(float) * 3ULL;      // z_in, z_out, z_rot_f32
  b += static_cast<uint64_t>(mr) * static_cast<uint64_t>(d_lat) * sizeof(__half) * 3ULL;     // z_in_f16, z_rot_f16, z_out_f16
  b += static_cast<uint64_t>(mr) * static_cast<uint64_t>(d_lat >> 7) * sizeof(kern::VtqAct128);
  b += static_cast<uint64_t>(cells_cap) * static_cast<uint64_t>(max_exp_ff) * sizeof(float); // d_exp_h
  b += static_cast<uint64_t>(cells_cap) * static_cast<uint64_t>(max_exp_ff >> 7) * sizeof(kern::VtqAct128);
  b += static_cast<uint64_t>(cells_cap) * static_cast<uint64_t>(max_exp_ff) * sizeof(__half); // d_exp_h_rot_f16
  b += static_cast<uint64_t>(det_cap) * static_cast<uint64_t>(d_lat) * sizeof(float);        // d_exp_cell_out
  b += (40ULL << 20);  // cuBLAS workspace (16 MiB) + VTQ FP16 dequant slab + moe_out_f32
  b += (16ULL << 20);  // metadata + CUDA allocator alignment cushion
  return b;
}

uint64_t compute_worker_usable_bytes(size_t free_b, size_t total_b, uint64_t vram_reserve_mb,
                                     int max_rows, int d_lat, int max_exp_ff) {
  const uint64_t scratch_b = compute_worker_exec_scratch_bytes(max_rows, d_lat, max_exp_ff, total_b);
  const uint64_t reserve_b = std::max<uint64_t>(vram_reserve_mb << 20, scratch_b + (uint64_t{256} << 20));
  if (static_cast<uint64_t>(free_b) <= reserve_b) return 0ULL;
  return (static_cast<uint64_t>(free_b) - reserve_b) & ~((1ULL << 20) - 1ULL);
}

struct WorkerExpertSlot {
  int8_t gpu_idx = -1;
  int32_t exp_ff = 0;
  const uint8_t* d_up = nullptr;
  const uint8_t* d_dn = nullptr;
};

struct WorkerGpuState {
  int dev = 0;
  int sm_arch = 70;
  uint8_t* vram_arena = nullptr;
  size_t arena_bytes = 0;
  uint32_t loaded_experts = 0;

  cudaStream_t stream = nullptr;
  cudaEvent_t done_ev = nullptr;
  cudaEvent_t meta_done[2] = {};
  bool meta_inflight[2] = {false, false};
  int meta_parity = 0;
  kern::CublasCtx cublas{};

  // Execution scratch
  int max_r = 0;
  int max_cells_cap = 0;
  int det_cells_cap = 0;
  int max_exp_ff = 0;
  int max_e = 512;

  float* d_z_in = nullptr;
  __half* d_z_in_f16 = nullptr;
  float* d_z_out = nullptr;
  __half* d_z_out_f16 = nullptr;
  uint32_t* d_z_out_ovf = nullptr;
  float* h_z_out_pin = nullptr;
  uint16_t* h_z_out_f16_pin = nullptr;
  uint32_t* h_z_out_ovf_pin = nullptr;
  kern::VtqAct128* d_z_xq = nullptr;
  float* d_z_rot_f32 = nullptr;
  __half* d_z_rot_f16 = nullptr;

  float* d_exp_h = nullptr;
  kern::VtqAct128* d_exp_hq = nullptr;
  float* d_exp_h_rot = nullptr;
  __half* d_exp_h_rot_f16 = nullptr;
  float* d_exp_cell_out = nullptr;

  uint64_t* d_ptrs_up = nullptr;
  uint64_t* d_ptrs_dn = nullptr;
  int32_t* d_starts = nullptr;
  int32_t* d_cell_row = nullptr;
  float* d_cell_w = nullptr;
  int32_t* d_g_ff = nullptr;
  int32_t* d_cell_nb = nullptr;

  // Double-buffered pinned metadata staging (overlaps multi-subbatch launches with zero cudaStreamSynchronize!)
  uint64_t* h_ptrs_up[2] = {};
  uint64_t* h_ptrs_dn[2] = {};
  int32_t* h_starts[2] = {};
  int32_t* h_cell_row[2] = {};
  float* h_cell_w[2] = {};
  int32_t* h_g_ff[2] = {};
  int32_t* h_cell_nb[2] = {};

  void shutdown() {
    if (stream || vram_arena || d_z_in || cublas.tried) (void)cudaSetDevice(dev);
    if (stream) {
      (void)cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    kern::cublas_destroy(cublas);
    if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
    for (int i = 0; i < 2; ++i) {
      if (meta_done[i]) { cudaEventDestroy(meta_done[i]); meta_done[i] = nullptr; }
      meta_inflight[i] = false;
    }
    meta_parity = 0;
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    cf(vram_arena);
    cf(d_z_in);
    cf(d_z_in_f16);
    cf(d_z_out);
    cf(d_z_out_f16);
    cf(d_z_out_ovf);
    cfh(h_z_out_pin);
    cfh(h_z_out_f16_pin);
    cfh(h_z_out_ovf_pin);
    cf(d_z_xq);
    cf(d_z_rot_f32);
    cf(d_z_rot_f16);
    cf(d_exp_h);
    cf(d_exp_hq);
    cf(d_exp_h_rot);
    cf(d_exp_h_rot_f16);
    cf(d_exp_cell_out);
    cf(d_ptrs_up);
    cf(d_ptrs_dn);
    cf(d_starts);
    cf(d_cell_row);
    cf(d_cell_w);
    cf(d_g_ff);
    cf(d_cell_nb);
    for (int i = 0; i < 2; ++i) {
      cfh(h_ptrs_up[i]);
      cfh(h_ptrs_dn[i]);
      cfh(h_starts[i]);
      cfh(h_cell_row[i]);
      cfh(h_cell_w[i]);
      cfh(h_g_ff[i]);
      cfh(h_cell_nb[i]);
    }
    arena_bytes = 0;
    loaded_experts = 0;
    max_r = max_cells_cap = det_cells_cap = max_exp_ff = 0;
  }

  bool init_exec_scratch(int req_max_r, int d_lat, int req_max_ff, int n_exp) {
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    if (!stream && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return false;
    if (!done_ev && cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming) != cudaSuccess) return false;
    for (int i = 0; i < 2; ++i) {
      if (!meta_done[i] && cudaEventCreateWithFlags(&meta_done[i], cudaEventDisableTiming) != cudaSuccess) return false;
      meta_inflight[i] = false;
    }
    meta_parity = 0;
    kern::cublas_init(cublas, dev, stream);
    size_t vf = 0, vt = 0;
    if (cudaMemGetInfo(&vf, &vt) != cudaSuccess) return false;
    max_r = std::max(req_max_r, 64);
    max_exp_ff = std::max(req_max_ff, 128);
    max_e = std::max(n_exp, 512);
    int ccap = (vt <= (20ULL << 30) || max_exp_ff > 4096)
                   ? std::max(1024, static_cast<int>((128ULL << 20) / (static_cast<size_t>(max_exp_ff) * sizeof(float))))
                   : 8192;
    ccap = std::min(ccap, std::max(max_r * 16, 1024));
    max_cells_cap = ccap;
    det_cells_cap = std::min(ccap, 640);

    const size_t z_f32_b = static_cast<size_t>(max_r) * static_cast<size_t>(d_lat) * sizeof(float);
    const size_t z_f16_b = static_cast<size_t>(max_r) * static_cast<size_t>(d_lat) * sizeof(__half);
    const size_t z_xq_b = static_cast<size_t>(max_r) * static_cast<size_t>(d_lat >> 7) * sizeof(kern::VtqAct128);
    const size_t h_f32_b = static_cast<size_t>(max_cells_cap) * static_cast<size_t>(max_exp_ff) * sizeof(float);
    const size_t h_f16_b = static_cast<size_t>(max_cells_cap) * static_cast<size_t>(max_exp_ff) * sizeof(__half);
    const size_t h_xq_b = static_cast<size_t>(max_cells_cap) * static_cast<size_t>(max_exp_ff >> 7) * sizeof(kern::VtqAct128);
    const size_t cout_b = static_cast<size_t>(det_cells_cap) * static_cast<size_t>(d_lat) * sizeof(float);

    if (cudaMalloc(&d_z_in, z_f32_b) != cudaSuccess ||
        cudaMalloc(&d_z_in_f16, z_f16_b) != cudaSuccess ||
        cudaMalloc(&d_z_out, z_f32_b) != cudaSuccess ||
        cudaMalloc(&d_z_out_f16, z_f16_b) != cudaSuccess ||
        cudaMalloc(&d_z_out_ovf, sizeof(uint32_t)) != cudaSuccess ||
        cudaMallocHost(&h_z_out_pin, z_f32_b) != cudaSuccess ||
        cudaMallocHost(&h_z_out_f16_pin, z_f16_b) != cudaSuccess ||
        cudaMallocHost(&h_z_out_ovf_pin, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_z_xq, z_xq_b) != cudaSuccess ||
        cudaMalloc(&d_z_rot_f16, z_f16_b) != cudaSuccess ||
        cudaMalloc(&d_exp_h, h_f32_b) != cudaSuccess ||
        cudaMalloc(&d_exp_hq, h_xq_b) != cudaSuccess ||
        cudaMalloc(&d_exp_h_rot_f16, h_f16_b) != cudaSuccess ||
        cudaMalloc(&d_exp_cell_out, cout_b) != cudaSuccess ||
        cudaMalloc(&d_ptrs_up, static_cast<size_t>(max_e) * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_ptrs_dn, static_cast<size_t>(max_e) * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_starts, static_cast<size_t>(max_e + 1) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_cell_row, static_cast<size_t>(max_cells_cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_cell_w, static_cast<size_t>(max_cells_cap) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_g_ff, static_cast<size_t>(max_e) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_cell_nb, static_cast<size_t>(max_cells_cap) * sizeof(int32_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    for (int i = 0; i < 2; ++i) {
      if (cudaMallocHost(&h_ptrs_up[i], static_cast<size_t>(max_e) * sizeof(uint64_t)) != cudaSuccess ||
          cudaMallocHost(&h_ptrs_dn[i], static_cast<size_t>(max_e) * sizeof(uint64_t)) != cudaSuccess ||
          cudaMallocHost(&h_starts[i], static_cast<size_t>(max_e + 1) * sizeof(int32_t)) != cudaSuccess ||
          cudaMallocHost(&h_cell_row[i], static_cast<size_t>(max_cells_cap) * sizeof(int32_t)) != cudaSuccess ||
          cudaMallocHost(&h_cell_w[i], static_cast<size_t>(max_cells_cap) * sizeof(float)) != cudaSuccess ||
          cudaMallocHost(&h_g_ff[i], static_cast<size_t>(max_e) * sizeof(int32_t)) != cudaSuccess ||
          cudaMallocHost(&h_cell_nb[i], static_cast<size_t>(max_cells_cap) * sizeof(int32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    return true;
  }

  bool ensure_exact_scratch(int d_lat) {
    if (d_z_rot_f32 && d_exp_h_rot) return true;
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    if (!d_z_rot_f32 &&
        cudaMalloc(&d_z_rot_f32, static_cast<size_t>(max_r) * static_cast<size_t>(d_lat) * sizeof(float)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (!d_exp_h_rot &&
        cudaMalloc(&d_exp_h_rot, static_cast<size_t>(max_cells_cap) * static_cast<size_t>(max_exp_ff) * sizeof(float)) !=
            cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  }

  bool ensure_rows_cap(int R, int d_lat) {
    if (R <= max_r) return true;
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    if (stream) (void)cudaStreamSynchronize(stream);
    const int new_r = std::max(R, max_r * 2);
    const size_t z_f32_b = static_cast<size_t>(new_r) * static_cast<size_t>(d_lat) * sizeof(float);
    const size_t z_f16_b = static_cast<size_t>(new_r) * static_cast<size_t>(d_lat) * sizeof(__half);
    const size_t z_xq_b = static_cast<size_t>(new_r) * static_cast<size_t>(d_lat >> 7) * sizeof(kern::VtqAct128);
    float* n_in = nullptr;
    __half* n_in_f16 = nullptr;
    float* n_out = nullptr;
    __half* n_out_f16 = nullptr;
    float* n_hout = nullptr;
    uint16_t* n_hout_f16 = nullptr;
    kern::VtqAct128* n_xq = nullptr;
    __half* n_rf16 = nullptr;
    if (cudaMalloc(&n_in, z_f32_b) != cudaSuccess ||
        cudaMalloc(&n_in_f16, z_f16_b) != cudaSuccess ||
        cudaMalloc(&n_out, z_f32_b) != cudaSuccess ||
        cudaMalloc(&n_out_f16, z_f16_b) != cudaSuccess ||
        cudaMallocHost(&n_hout, z_f32_b) != cudaSuccess ||
        cudaMallocHost(&n_hout_f16, z_f16_b) != cudaSuccess ||
        cudaMalloc(&n_xq, z_xq_b) != cudaSuccess ||
        cudaMalloc(&n_rf16, z_f16_b) != cudaSuccess) {
      (void)cudaGetLastError();
      if (n_in) cudaFree(n_in);
      if (n_in_f16) cudaFree(n_in_f16);
      if (n_out) cudaFree(n_out);
      if (n_out_f16) cudaFree(n_out_f16);
      if (n_hout) cudaFreeHost(n_hout);
      if (n_hout_f16) cudaFreeHost(n_hout_f16);
      if (n_xq) cudaFree(n_xq);
      if (n_rf16) cudaFree(n_rf16);
      return false;
    }
    if (d_z_in) cudaFree(d_z_in);
    if (d_z_in_f16) cudaFree(d_z_in_f16);
    if (d_z_out) cudaFree(d_z_out);
    if (d_z_out_f16) cudaFree(d_z_out_f16);
    if (h_z_out_pin) cudaFreeHost(h_z_out_pin);
    if (h_z_out_f16_pin) cudaFreeHost(h_z_out_f16_pin);
    if (d_z_xq) cudaFree(d_z_xq);
    if (d_z_rot_f16) cudaFree(d_z_rot_f16);
    if (d_z_rot_f32) { cudaFree(d_z_rot_f32); d_z_rot_f32 = nullptr; }
    d_z_in = n_in;
    d_z_in_f16 = n_in_f16;
    d_z_out = n_out;
    d_z_out_f16 = n_out_f16;
    h_z_out_pin = n_hout;
    h_z_out_f16_pin = n_hout_f16;
    d_z_xq = n_xq;
    d_z_rot_f16 = n_rf16;
    max_r = new_r;
    return true;
  }
};

// Lightweight persistent 3-worker host pool for parallel prefill FP32 reduction & checked FP16 packing.
struct WorkerCpuPool {
  enum class Op { None, VecAdd, F32ToF16Checked, SumF16ToF16Checked };
  std::mutex mu;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  std::vector<std::thread> workers;
  bool stop = false;
  uint64_t gen = 0;
  int active_bg = 0;
  int remaining = 0;
  int n_parts = 1;
  Op op = Op::None;
  float* dst_f32 = nullptr;
  const float* src_f32 = nullptr;
  uint16_t* dst_f16 = nullptr;
  const uint16_t* const* src_f16_list = nullptr;
  int n_f16_srcs = 0;
  size_t total_n = 0;
  std::atomic<bool> safe_ok{true};

  void start(int n_bg = 3) {
    if (n_bg <= 0) return;
    std::lock_guard<std::mutex> lk(mu);
    if (!workers.empty()) return;
    stop = false;
    const uint64_t init_gen = gen;
    workers.reserve(static_cast<size_t>(n_bg));
    for (int id = 0; id < n_bg; ++id) {
      try {
        workers.emplace_back([this, id, init_gen] { loop(id + 1, init_gen); });
      } catch (const std::system_error&) {
        break;
      }
    }
  }

  void shutdown() noexcept {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_start.notify_all();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    workers.clear();
  }

  ~WorkerCpuPool() { shutdown(); }

  void run_part(int part) noexcept {
    const size_t i0 = (static_cast<size_t>(part) * total_n) / static_cast<size_t>(n_parts);
    const size_t i1 = (static_cast<size_t>(part + 1) * total_n) / static_cast<size_t>(n_parts);
    const size_t cnt = i1 - i0;
    if (cnt == 0) return;
    if (op == Op::VecAdd) {
      m5_ra_vec_add_f32(dst_f32 + i0, src_f32 + i0, cnt);
    } else if (op == Op::F32ToF16Checked) {
      if (!m5_ra_fp32_safe_for_fp16(src_f32 + i0, cnt)) {
        safe_ok.store(false, std::memory_order_relaxed);
      } else if (safe_ok.load(std::memory_order_relaxed)) {
        m5_ra_f32_to_f16(src_f32 + i0, dst_f16 + i0, cnt);
      }
    } else if (op == Op::SumF16ToF16Checked) {
      // L1-cache-resident 256-elem tiled FP16 partial accumulation -> overflow-checked FP16 output (ZERO P2P!).
      constexpr size_t kTile = 256;
      float acc[kTile];
      float tmp[kTile];
      for (size_t pos = i0; pos < i1; pos += kTile) {
        if (!safe_ok.load(std::memory_order_relaxed)) return;
        const size_t n_cur = std::min(kTile, i1 - pos);
        m5_ra_f16_to_f32(src_f16_list[0] + pos, acc, n_cur);
        for (int s = 1; s < n_f16_srcs; ++s) {
          m5_ra_f16_to_f32(src_f16_list[s] + pos, tmp, n_cur);
          m5_ra_vec_add_f32(acc, tmp, n_cur);
        }
        if (!m5_ra_fp32_safe_for_fp16(acc, n_cur)) {
          safe_ok.store(false, std::memory_order_relaxed);
          return;
        }
        m5_ra_f32_to_f16(acc, dst_f16 + pos, n_cur);
      }
    }
  }

  void loop(int part_id, uint64_t init_gen) noexcept {
    uint64_t my_gen = init_gen;
    while (true) {
      std::unique_lock<std::mutex> lk(mu);
      cv_start.wait(lk, [&] { return stop || gen != my_gen; });
      if (stop) return;
      my_gen = gen;
      const bool active = (part_id <= active_bg);
      lk.unlock();
      if (active) {
        run_part(part_id);
        lk.lock();
        if (--remaining == 0) cv_done.notify_one();
      }
    }
  }

  void vec_add(float* dst, const float* src, size_t n) {
    if (n == 0) return;
    if (n < 65536 || workers.empty()) {
      m5_ra_vec_add_f32(dst, src, n);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      op = Op::VecAdd;
      dst_f32 = dst;
      src_f32 = src;
      total_n = n;
      active_bg = static_cast<int>(workers.size());
      n_parts = active_bg + 1;
      remaining = active_bg;
      ++gen;
    }
    cv_start.notify_all();
    run_part(0);
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return remaining == 0; });
  }

  bool f32_to_f16_checked(const float* src, uint16_t* dst, size_t n) {
    if (n == 0) return true;
    if (n < 65536 || workers.empty()) {
      if (!m5_ra_fp32_safe_for_fp16(src, n)) return false;
      m5_ra_f32_to_f16(src, dst, n);
      return true;
    }
    safe_ok.store(true, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mu);
      op = Op::F32ToF16Checked;
      src_f32 = src;
      dst_f16 = dst;
      total_n = n;
      active_bg = static_cast<int>(workers.size());
      n_parts = active_bg + 1;
      remaining = active_bg;
      ++gen;
    }
    cv_start.notify_all();
    run_part(0);
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return remaining == 0; });
    return safe_ok.load(std::memory_order_relaxed);
  }

  bool sum_f16_to_f16_checked(const uint16_t* const* srcs, int n_srcs, uint16_t* dst, size_t n) {
    if (n == 0 || n_srcs <= 0) return true;
    if (n_srcs == 1) {
      std::memcpy(dst, srcs[0], n * sizeof(uint16_t));
      return true;
    }
    if (n < 65536 || workers.empty()) {
      constexpr size_t kTile = 256;
      float acc[kTile];
      float tmp[kTile];
      for (size_t pos = 0; pos < n; pos += kTile) {
        const size_t n_cur = std::min(kTile, n - pos);
        m5_ra_f16_to_f32(srcs[0] + pos, acc, n_cur);
        for (int s = 1; s < n_srcs; ++s) {
          m5_ra_f16_to_f32(srcs[s] + pos, tmp, n_cur);
          m5_ra_vec_add_f32(acc, tmp, n_cur);
        }
        if (!m5_ra_fp32_safe_for_fp16(acc, n_cur)) return false;
        m5_ra_f32_to_f16(acc, dst + pos, n_cur);
      }
      return true;
    }
    safe_ok.store(true, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mu);
      op = Op::SumF16ToF16Checked;
      src_f16_list = srcs;
      n_f16_srcs = n_srcs;
      dst_f16 = dst;
      total_n = n;
      active_bg = static_cast<int>(workers.size());
      n_parts = active_bg + 1;
      remaining = active_bg;
      ++gen;
    }
    cv_start.notify_all();
    run_part(0);
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return remaining == 0; });
    return safe_ok.load(std::memory_order_relaxed);
  }
};

struct WorkerSession {
  std::vector<int> devs;
  std::vector<WorkerGpuState> gpus;
  std::vector<WorkerExpertSlot> slot_map;  // [n_layer * E]
  int max_rows_hint = 512;
  bool p2p_all = false;
  WorkerCpuPool cpu_pool;

  // Wave 6B Rank #8: Persistent zero-alloc EXEC scheduling scratch
  struct SubItem {
    int gd_idx = 0;
    int c0 = 0;
    int cn = 0;
  };
  std::vector<std::vector<int>> sched_gpu_groups;
  std::vector<int> sched_gpu_cells;
  std::vector<SubItem> sched_sub_items;
  std::vector<SubItem> sched_mid_items;
  std::vector<SubItem> sched_cold_items;
  std::vector<SubItem> sched_hot_items;

  // Reusable host buffers
  static constexpr size_t kFastRxBytes = 512ULL * 1024ULL;
  uint8_t* h_rx_fast_pin = nullptr;
  float* h_z_in_pin = nullptr;
  uint16_t* h_z_in_f16_pin = nullptr;
  int h_z_in_cap_r = 0;
  std::vector<M5RaExecGroupDesc> rx_groups;
  std::vector<int32_t> rx_rows;
  std::vector<float> rx_w;
  std::vector<float> tx_y_f32;
  std::vector<uint16_t> tx_y_f16;

  ~WorkerSession() {
    cpu_pool.shutdown();
    clear_vram();
  }

  void clear_vram() {
    for (auto& g : gpus) g.shutdown();
    gpus.clear();
    slot_map.clear();
    p2p_all = false;
    if (h_rx_fast_pin) { cudaFreeHost(h_rx_fast_pin); h_rx_fast_pin = nullptr; }
    if (h_z_in_pin) { cudaFreeHost(h_z_in_pin); h_z_in_pin = nullptr; }
    if (h_z_in_f16_pin) { cudaFreeHost(h_z_in_f16_pin); h_z_in_f16_pin = nullptr; }
    h_z_in_cap_r = 0;
  }

  bool ensure_host_z_in(int R, int d_lat) {
    if (!h_rx_fast_pin) {
      if (cudaMallocHost(&h_rx_fast_pin, kFastRxBytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    if (R <= h_z_in_cap_r && h_z_in_pin != nullptr && h_z_in_f16_pin != nullptr) return true;
    if (h_z_in_pin) { cudaFreeHost(h_z_in_pin); h_z_in_pin = nullptr; }
    if (h_z_in_f16_pin) { cudaFreeHost(h_z_in_f16_pin); h_z_in_f16_pin = nullptr; }
    h_z_in_cap_r = std::max(R, std::max(64, h_z_in_cap_r * 2));
    const size_t n_elems = static_cast<size_t>(h_z_in_cap_r) * static_cast<size_t>(d_lat);
    if (cudaMallocHost(&h_z_in_pin, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_z_in_f16_pin, n_elems * sizeof(uint16_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      if (h_z_in_pin) { cudaFreeHost(h_z_in_pin); h_z_in_pin = nullptr; }
      if (h_z_in_f16_pin) { cudaFreeHost(h_z_in_f16_pin); h_z_in_f16_pin = nullptr; }
      h_z_in_cap_r = 0;
      return false;
    }
    return true;
  }
};

}  // namespace

bool run_m5_aux_worker(const M5AuxWorkerConfig& cfg, std::string* err) {
  if (cfg.model_path.empty()) {
    if (err) *err = "m5-aux-worker: missing <model.gguf> path";
    return false;
  }
  int n_dev = 0;
  if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
    if (err) *err = "m5-aux-worker: no CUDA GPUs available";
    return false;
  }
  std::vector<int> devs = cfg.gpu_ids;
  if (devs.empty()) {
    for (int d = 0; d < n_dev; ++d) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.major >= 7) {
        devs.push_back(d);
      }
    }
  } else {
    for (int d : devs) {
      if (d < 0 || d >= n_dev) {
        if (err) *err = "m5-aux-worker: invalid GPU id " + std::to_string(d);
        return false;
      }
    }
  }
  if (devs.empty()) {
    if (err) *err = "m5-aux-worker: no sm_70+ CUDA GPUs found";
    return false;
  }
  if (static_cast<int>(devs.size()) > kM5RaMaxGpus) {
    devs.resize(static_cast<size_t>(kM5RaMaxGpus));
  }

  WorkerModelIndex model;
  if (!load_worker_model_index(cfg.model_path, &model, err)) {
    return false;
  }

  const unsigned hw = std::thread::hardware_concurrency();
  const int load_threads =
      cfg.load_threads > 0 ? cfg.load_threads : static_cast<int>(std::clamp<unsigned>(hw ? hw : 4, 1, 16));

  const std::string fp_hex = format_m5_checkpoint_fingerprint(model.checkpoint_fp);
  std::fprintf(stderr,
               "[m5-aux-worker] Model: %s (%d layers, %d MoE, E=%d, D_lat=%d, max_exp_ff=%d, clamp_c=%.4g%s, fp=%s)\n",
               cfg.model_path.c_str(), model.n_layer, model.n_moe, model.E, model.D_lat, model.max_exp_ff,
               static_cast<double>(model.clamp_c), model.w_dn_neuron_major ? ", w_dn=vtq-nm" : "", fp_hex.c_str());
  uint64_t total_usable = 0;
  std::vector<uint64_t> startup_usable_per_gpu(devs.size(), 0ULL);
  for (size_t di = 0; di < devs.size(); ++di) {
    const int d = devs[di];
    cudaSetDevice(d);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, d);
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    const uint64_t ub = compute_worker_usable_bytes(fb, tb, cfg.vram_reserve_mb, 512, model.D_lat, model.max_exp_ff);
    startup_usable_per_gpu[di] = ub;
    total_usable += ub;
    std::fprintf(stderr, "  GPU %d (%s, sm_%d%d): %.2f / %.2f GiB free -> %.2f GiB usable (reserve=%llu MiB)\n",
                 d, prop.name, prop.major, prop.minor,
                 static_cast<double>(fb) / static_cast<double>(1ULL << 30),
                 static_cast<double>(tb) / static_cast<double>(1ULL << 30),
                 static_cast<double>(ub) / static_cast<double>(1ULL << 30),
                 static_cast<unsigned long long>(cfg.vram_reserve_mb));
  }
  std::fprintf(stderr, "[m5-aux-worker] Total usable expert VRAM: %.2f GiB across %zu GPU(s) | listening on %s:%u ...\n",
               static_cast<double>(total_usable) / static_cast<double>(1ULL << 30),
               devs.size(), cfg.bind_ip.c_str(), static_cast<unsigned>(cfg.port));
  std::fflush(stderr);

  M5RemoteAuxLink link;
  if (!link.bind_and_listen(cfg.bind_ip, cfg.port, err)) {
    return false;
  }

  const bool worker_force_fp32 = m5_ra_force_fp32_env();
  const int rpc_tmo_ms = m5_ra_timeout_ms_env();
  bool shutdown_requested = false;

  while (!shutdown_requested) {
    std::string peer_ip;
    std::string aerr;
    if (!link.accept_next(&aerr, &peer_ip)) {
      if (err) *err = aerr;
      return false;
    }
    std::fprintf(stderr, "[m5-aux-worker] Primary connected from %s\n", peer_ip.empty() ? "peer" : peer_ip.c_str());
    std::fflush(stderr);

    WorkerSession sess;
    sess.devs = devs;
    sess.cpu_pool.start(3);
    uint64_t sess_execs = 0;
    std::vector<uint8_t> scratch;
    std::vector<uint64_t> last_usable_per_gpu = startup_usable_per_gpu;

    while (true) {
      M5RaFrameHdr hdr{};
      std::string rerr;
      link.set_io_timeout_ms(-1);
      if (!link.recv_header(&hdr, &rerr)) {
        std::fprintf(stderr, "[m5-aux-worker] Primary disconnected (%s) after %llu execs; releasing VRAM\n",
                     rerr.c_str(), static_cast<unsigned long long>(sess_execs));
        std::fflush(stderr);
        break;
      }
      link.set_io_timeout_ms(rpc_tmo_ms);
      const auto mt = static_cast<M5RaMsgType>(hdr.type);

      if (mt == M5RaMsgType::Ping) {
        scratch.resize(static_cast<size_t>(hdr.payload_bytes));
        if (hdr.payload_bytes > 0 && !link.recv_payload(scratch.data(), hdr.payload_bytes, &rerr)) break;
        if (!link.send_frame(M5RaMsgType::Pong, scratch.data(), hdr.payload_bytes, &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::Shutdown) {
        if (hdr.payload_bytes > 0) {
          scratch.resize(static_cast<size_t>(hdr.payload_bytes));
          (void)link.recv_payload(scratch.data(), hdr.payload_bytes, &rerr);
        }
        (void)link.send_frame(M5RaMsgType::Pong, nullptr, 0, &rerr);
        shutdown_requested = true;
        break;
      }

      if (mt == M5RaMsgType::Hello) {
        if (hdr.payload_bytes != sizeof(M5RaHelloReq)) break;
        M5RaHelloReq hreq{};
        if (!link.recv_payload(&hreq, sizeof(hreq), &rerr)) break;
        sess.clear_vram();
        sess.max_rows_hint = std::clamp(hreq.max_rows, 64, 4096);

        M5RaHelloAck ack{};
        const bool arch_match = (hreq.proto_ver == kM5RaProtoVer) &&
                                (hreq.n_layer == model.n_layer) &&
                                (hreq.n_moe == model.n_moe) &&
                                (hreq.n_expert == model.E) &&
                                (hreq.d_lat == model.D_lat);
        const M5CheckpointFingerprint req_fp{hreq.checkpoint_fp_lo, hreq.checkpoint_fp_hi};
        const bool fp_match = req_fp.valid() && (req_fp == model.checkpoint_fp);
        const bool clamp_match = std::isfinite(hreq.clamp_c) && std::isfinite(model.clamp_c) &&
                                 (std::fabs(hreq.clamp_c - model.clamp_c) <= 1e-6f);
        if (!arch_match) ack.status = -1;
        else if (!fp_match) ack.status = -2;
        else if (!clamp_match) ack.status = -3;
        else ack.status = 0;
        const bool match = (ack.status == 0);
        const bool rdma_want = match && ((hreq.reserved0 & kM5RaCapRdma) != 0u) && m5_ra_rdma_enabled_env();
        ack.reserved0 = kM5RaCapWorkerUs | (rdma_want ? kM5RaCapRdma : 0u);
        ack.n_gpus = static_cast<int32_t>(devs.size());
        ack.n_layer = model.n_layer;
        ack.n_expert = model.E;
        ack.d_lat = model.D_lat;
        ack.clamp_c = model.clamp_c;
        ack.checkpoint_fp_lo = model.checkpoint_fp.lo;
        ack.checkpoint_fp_hi = model.checkpoint_fp.hi;
        ack.total_usable_bytes = 0;
        for (size_t i = 0; i < devs.size(); ++i) {
          cudaSetDevice(devs[i]);
          cudaDeviceProp prop{};
          cudaGetDeviceProperties(&prop, devs[i]);
          size_t fb = 0, tb = 0;
          cudaMemGetInfo(&fb, &tb);
          const uint64_t ub =
              compute_worker_usable_bytes(fb, tb, cfg.vram_reserve_mb, sess.max_rows_hint, model.D_lat, model.max_exp_ff);
          ack.sm_arch[i] = prop.major * 10 + prop.minor;
          ack.free_bytes[i] = static_cast<uint64_t>(fb);
          ack.usable_bytes[i] = ub;
          ack.total_usable_bytes += ub;
          last_usable_per_gpu[i] = ub;
        }
        if (!link.send_frame(M5RaMsgType::HelloAck, &ack, sizeof(ack), &rerr)) break;
        if (!match) {
          std::fprintf(stderr,
                       "[m5-aux-worker] Hello mismatch (status=%d): primary(ver=%u,L=%d,MoE=%d,E=%d,D_lat=%d,clamp=%.4g,fp=%s) "
                       "vs worker(ver=%u,L=%d,MoE=%d,E=%d,D_lat=%d,clamp=%.4g,fp=%s)\n",
                       ack.status, hreq.proto_ver, hreq.n_layer, hreq.n_moe, hreq.n_expert, hreq.d_lat,
                       static_cast<double>(hreq.clamp_c), format_m5_checkpoint_fingerprint(req_fp).c_str(),
                       kM5RaProtoVer, model.n_layer, model.n_moe, model.E, model.D_lat,
                       static_cast<double>(model.clamp_c), fp_hex.c_str());
          std::fflush(stderr);
        } else if (rdma_want) {
          std::string rdma_detail;
          const M5RdmaUpgradeStatus ust =
              link.try_upgrade_rdma(/*is_server=*/true, /*rdma_allowed=*/true, &rdma_detail);
          if (ust == M5RdmaUpgradeStatus::Fatal) {
            std::fprintf(stderr, "[m5-aux-worker] RDMA handshake fatal (%s); closing client session\n",
                         rdma_detail.c_str());
            std::fflush(stderr);
            break;
          }
          std::fprintf(stderr, "[m5-aux-worker] Active transport: %s%s\n",
                       link.transport_name(),
                       rdma_detail.empty() ? "" : (std::string(" [") + rdma_detail + "]").c_str());
          std::fflush(stderr);
        } else {
          std::fprintf(stderr, "[m5-aux-worker] Active transport: TCP\n");
          std::fflush(stderr);
        }
        continue;
      }

      if (mt == M5RaMsgType::Assign) {
        if (hdr.payload_bytes < sizeof(M5RaAssignHdr)) break;
        M5RaAssignHdr ah{};
        if (!link.recv_payload(&ah, sizeof(ah), &rerr)) break;
        const uint64_t expect_entries_b = static_cast<uint64_t>(ah.n_entries) * sizeof(M5RaAssignEntry);
        if (hdr.payload_bytes != sizeof(ah) + expect_entries_b) {
          std::fprintf(stderr, "[m5-aux-worker] Invalid Assign payload size\n");
          break;
        }
        std::vector<M5RaAssignEntry> entries(ah.n_entries);
        if (expect_entries_b > 0 && !link.recv_payload(entries.data(), expect_entries_b, &rerr)) break;

        const auto t_load0 = std::chrono::steady_clock::now();
        sess.clear_vram();
        const int ng = static_cast<int>(devs.size());
        sess.gpus.resize(static_cast<size_t>(ng));
        sess.slot_map.assign(static_cast<size_t>(model.n_layer) * static_cast<size_t>(model.E), WorkerExpertSlot{});

        // Validate every assigned entry against worker's GGUF metadata & compute exact per-GPU offsets.
        bool valid = true;
        std::vector<M5PlacementExpert> place_items;
        place_items.reserve(entries.size());
        std::vector<size_t> live_entry_idxs;
        live_entry_idxs.reserve(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
          const auto& e = entries[i];
          if (e.layer < 0 || e.layer >= model.n_layer || e.expert < 0 || e.expert >= model.E) {
            valid = false;
            break;
          }
          const WorkerLayerMeta& lm = model.layers[static_cast<size_t>(e.layer)];
          if (!lm.is_moe || lm.exp_ff[static_cast<size_t>(e.expert)] != e.exp_ff ||
              lm.vtype_up != e.vtype_up || lm.vtype_dn != e.vtype_dn) {
            std::fprintf(stderr,
                         "[m5-aux-worker] Assign metadata mismatch at L%d E%d (primary ff=%d vt=%d/%d vs worker ff=%d vt=%d/%d)\n",
                         e.layer, e.expert, e.exp_ff, e.vtype_up, e.vtype_dn,
                         lm.is_moe ? lm.exp_ff[static_cast<size_t>(e.expert)] : -1, lm.vtype_up, lm.vtype_dn);
            valid = false;
            break;
          }
          if (e.exp_ff <= 0) continue;  // dead expert skipped cleanly!
          const uint64_t ub = lm.gguf_up_off[static_cast<size_t>(e.expert + 1)] - lm.gguf_up_off[static_cast<size_t>(e.expert)];
          const uint64_t db = lm.gguf_dn_off[static_cast<size_t>(e.expert + 1)] - lm.gguf_dn_off[static_cast<size_t>(e.expert)];
          M5PlacementExpert pe{};
          pe.layer = e.layer;
          pe.global_exp = e.expert;
          pe.exp_ff = e.exp_ff;
          pe.vtype_up = e.vtype_up;
          pe.vtype_dn = e.vtype_dn;
          pe.up_bytes = ub;
          pe.dn_bytes = db;
          place_items.push_back(pe);
          live_entry_idxs.push_back(i);
        }

        struct GpuLoadItem {
          int layer;
          int expert;
          int exp_ff;
          uint64_t up_off;
          uint64_t dn_off;
          uint64_t up_bytes;
          uint64_t dn_bytes;
        };
        std::vector<std::vector<GpuLoadItem>> per_gpu_items(static_cast<size_t>(ng));
        std::vector<uint64_t> arena_bytes_per_gpu(static_cast<size_t>(ng), 0ULL);

        if (valid && !place_items.empty()) {
          bool all_explicit = true;
          for (size_t idx : live_entry_idxs) {
            if (entries[idx].target_gpu < 0 || entries[idx].target_gpu >= ng) {
              all_explicit = false;
              break;
            }
          }
          std::vector<int32_t> gpu_of(place_items.size(), -1);
          if (all_explicit) {
            for (size_t k = 0; k < place_items.size(); ++k) {
              gpu_of[k] = entries[live_entry_idxs[k]].target_gpu;
            }
          } else {
            const M5WorkerPartitionResult wp = plan_m5_worker_gpu_partition(place_items, last_usable_per_gpu);
            if (wp.unfit_count > 0) {
              std::fprintf(stderr, "[m5-aux-worker] Assign overflow: %u experts did not fit in worker VRAM\n",
                           wp.unfit_count);
              valid = false;
            } else {
              gpu_of = wp.gpu_of_item;
            }
          }
          if (valid) {
            for (size_t k = 0; k < place_items.size(); ++k) {
              const int g = gpu_of[k];
              const auto& it = place_items[k];
              uint64_t& cur = arena_bytes_per_gpu[static_cast<size_t>(g)];
              const uint64_t uo = cur;
              cur += m5_ra_align256(it.up_bytes);
              const uint64_t doff = cur;
              cur += m5_ra_align256(it.dn_bytes);
              per_gpu_items[static_cast<size_t>(g)].push_back(
                  {it.layer, it.global_exp, it.exp_ff, uo, doff, it.up_bytes, it.dn_bytes});
            }
          }
        }

        // Allocate exec scratch FIRST, then compact VRAM arena, then swizzle & upload in parallel across all GPUs!
        std::atomic<bool> load_ok{valid};
        if (valid) {
          if (!sess.ensure_host_z_in(sess.max_rows_hint, model.D_lat)) {
            load_ok.store(false, std::memory_order_relaxed);
          }
        }
        if (load_ok.load()) {
          const int per_gpu_threads = std::max(1, load_threads / std::max(1, ng));
          std::vector<std::thread> gpu_ths;
          gpu_ths.reserve(static_cast<size_t>(ng));
          for (int g = 0; g < ng; ++g) {
            gpu_ths.emplace_back([&, g]() {
              auto& w = sess.gpus[static_cast<size_t>(g)];
              w.dev = devs[static_cast<size_t>(g)];
              const uint64_t ab = arena_bytes_per_gpu[static_cast<size_t>(g)];
              if (ab == 0) return;
              if (!w.init_exec_scratch(sess.max_rows_hint, model.D_lat, model.max_exp_ff, model.E)) {
                load_ok.store(false, std::memory_order_relaxed);
                return;
              }
              w.arena_bytes = static_cast<size_t>(ab);
              if (cudaMalloc(&w.vram_arena, w.arena_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                load_ok.store(false, std::memory_order_relaxed);
                return;
              }
              const auto& items = per_gpu_items[static_cast<size_t>(g)];
              // Stream-swizzle in <= 64 MiB chunks to bound worker host RAM usage!
              constexpr size_t kChunkCapBytes = 64ULL << 20;
              std::vector<uint8_t> h_chunk;
              size_t pos = 0;
              const int nb_up = model.D_lat >> 7;
              while (pos < items.size() && load_ok.load(std::memory_order_relaxed)) {
                const uint64_t c_base = items[pos].up_off;
                size_t end_i = pos;
                uint64_t c_end = c_base;
                while (end_i < items.size()) {
                  const uint64_t nxt_end = items[end_i].dn_off + m5_ra_align256(items[end_i].dn_bytes);
                  if (end_i > pos && (nxt_end - c_base) > kChunkCapBytes) break;
                  c_end = nxt_end;
                  ++end_i;
                }
                const size_t c_bytes = static_cast<size_t>(c_end - c_base);
                h_chunk.assign(c_bytes, 0u);
                const size_t n_it = end_i - pos;
                const int nt = std::min(per_gpu_threads, static_cast<int>(n_it));
                auto swizzle_slice = [&](int tid) {
                  for (size_t k = static_cast<size_t>(tid); k < n_it; k += static_cast<size_t>(nt)) {
                    const auto& it = items[pos + k];
                    const WorkerLayerMeta& lm = model.layers[static_cast<size_t>(it.layer)];
                    const uint8_t* su = lm.src_up_base + lm.gguf_up_off[static_cast<size_t>(it.expert)];
                    const uint8_t* sd = lm.src_dn_base + lm.gguf_dn_off[static_cast<size_t>(it.expert)];
                    uint8_t* du = h_chunk.data() + static_cast<size_t>(it.up_off - c_base);
                    uint8_t* dd = h_chunk.data() + static_cast<size_t>(it.dn_off - c_base);
                    const int64_t rs_up = static_cast<int64_t>(nb_up) * quant::vtq::block_bytes(lm.vtype_up);
                    const int nb_dn = it.exp_ff >> 7;
                    const int64_t rs_dn = static_cast<int64_t>(nb_dn) * quant::vtq::block_bytes(lm.vtype_dn);
                    quant::vtq::pack_vtq_matrix_qp(lm.vtype_up, su, rs_up, du, it.exp_ff, nb_up);
                    if (model.w_dn_neuron_major) {
                      m5_pack_vtq_nm_to_qp_host(lm.vtype_dn, sd, dd, it.exp_ff, model.D_lat >> 7);
                    } else {
                      quant::vtq::pack_vtq_matrix_qp(lm.vtype_dn, sd, rs_dn, dd, model.D_lat, nb_dn);
                    }
                  }
                };
                if (nt > 1) {
                  std::vector<std::thread> sths;
                  sths.reserve(static_cast<size_t>(nt - 1));
                  for (int t = 1; t < nt; ++t) sths.emplace_back(swizzle_slice, t);
                  swizzle_slice(0);
                  for (auto& th : sths) th.join();
                } else {
                  swizzle_slice(0);
                }
                if (cudaMemcpyAsync(w.vram_arena + c_base, h_chunk.data(), c_bytes,
                                    cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
                    cudaStreamSynchronize(w.stream) != cudaSuccess) {
                  (void)cudaGetLastError();
                  load_ok.store(false, std::memory_order_relaxed);
                  return;
                }
                pos = end_i;
              }
              w.loaded_experts = static_cast<uint32_t>(items.size());
            });
          }
          for (auto& th : gpu_ths) th.join();
        }

        M5RaAssignAck ack{};
        ack.status = load_ok.load() ? 0 : -1;
        ack.n_gpus = ng;
        if (load_ok.load()) {
          for (int g = 0; g < ng; ++g) {
            const auto& w = sess.gpus[static_cast<size_t>(g)];
            ack.per_gpu_experts[g] = w.loaded_experts;
            ack.per_gpu_bytes[g] = static_cast<uint64_t>(w.arena_bytes);
            ack.loaded_experts += w.loaded_experts;
            ack.loaded_bytes += static_cast<uint64_t>(w.arena_bytes);
            for (const auto& it : per_gpu_items[static_cast<size_t>(g)]) {
              const size_t key = static_cast<size_t>(it.layer) * static_cast<size_t>(model.E) +
                                 static_cast<size_t>(it.expert);
              sess.slot_map[key] = {static_cast<int8_t>(g), it.exp_ff,
                                    w.vram_arena + it.up_off, w.vram_arena + it.dn_off};
            }
          }
          // Wave 6B Rank #8 (Strict-IOMMU P0 Safety Guard): Probe peer capability & NVLink native-atomic
          // BEFORE calling cudaDeviceEnablePeerAccess. Never enable PCIe P2P under strict Linux AMD-Vi / Intel VT-d
          // IOMMU unless explicitly forced via VX_M5_P2P=1 (matches mistral5_engine_load.cu).
          int p2p_env_mode = 0;
          try {
            const M5TriState st = parse_m5_tristate_env("VX_M5_P2P", std::getenv("VX_M5_P2P"));
            p2p_env_mode = (st == M5TriState::Off) ? -1 : ((st == M5TriState::On) ? 1 : 0);
          } catch (const std::exception& e) {
            std::fprintf(stderr, "[m5-aux-worker] warning: %s; defaulting VX_M5_P2P=off\n", e.what());
            p2p_env_mode = -1;
          }
          bool can_all_pairs = (ng > 1);
          bool all_nvlink = (ng > 1);
          for (int ga = 0; ga < ng && can_all_pairs; ++ga) {
            for (int gb = 0; gb < ng; ++gb) {
              if (ga == gb) continue;
              int can = 0;
              if (cudaDeviceCanAccessPeer(&can, devs[static_cast<size_t>(ga)], devs[static_cast<size_t>(gb)]) !=
                      cudaSuccess ||
                  !can) {
                (void)cudaGetLastError();
                can_all_pairs = false;
                all_nvlink = false;
                break;
              }
              int native_atomic = 0;
              if (cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported,
                                            devs[static_cast<size_t>(ga)], devs[static_cast<size_t>(gb)]) !=
                      cudaSuccess ||
                  native_atomic <= 0) {
                (void)cudaGetLastError();
                all_nvlink = false;
              }
            }
          }
          const bool strict_iommu = worker_host_iommu_strict_pcie();
          const bool allow_p2p = m5_worker_allow_p2p(ng, can_all_pairs, all_nvlink, strict_iommu, p2p_env_mode);
          sess.p2p_all = allow_p2p;
          if (sess.p2p_all) {
            for (int ga = 0; ga < ng && sess.p2p_all; ++ga) {
              if (cudaSetDevice(devs[static_cast<size_t>(ga)]) != cudaSuccess) {
                (void)cudaGetLastError();
                sess.p2p_all = false;
                break;
              }
              for (int gb = 0; gb < ng; ++gb) {
                if (ga == gb) continue;
                cudaError_t pe = cudaDeviceEnablePeerAccess(devs[static_cast<size_t>(gb)], 0);
                if (pe == cudaErrorPeerAccessAlreadyEnabled) {
                  (void)cudaGetLastError();
                } else if (pe != cudaSuccess) {
                  (void)cudaGetLastError();
                  sess.p2p_all = false;
                  break;
                }
              }
            }
          }
          const char* p2p_desc = sess.p2p_all
                                     ? (all_nvlink ? "nvlink" : "pcie")
                                     : ((ng > 1 && can_all_pairs && !all_nvlink && strict_iommu && p2p_env_mode == 0)
                                            ? "off(iommu-strict)"
                                            : "off");
          const double dt_s =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
          std::fprintf(stderr,
                       "[m5-aux-worker] Loaded %u experts (%.2f GiB) in %.2f s across %d GPU(s) (p2p=%s):",
                       ack.loaded_experts,
                       static_cast<double>(ack.loaded_bytes) / static_cast<double>(1ULL << 30),
                       dt_s, ng, p2p_desc);
          for (int g = 0; g < ng; ++g) {
            std::fprintf(stderr, " GPU%d=%u(%.2fGiB)", devs[static_cast<size_t>(g)],
                         ack.per_gpu_experts[g],
                         static_cast<double>(ack.per_gpu_bytes[g]) / static_cast<double>(1ULL << 30));
          }
          std::fprintf(stderr, "\n");
          std::fflush(stderr);
        } else {
          sess.clear_vram();
        }
        if (!link.send_frame(M5RaMsgType::AssignAck, &ack, sizeof(ack), &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::ExecReq) {
        if (hdr.payload_bytes < sizeof(M5RaExecReqHdr)) break;
        M5RaExecReqHdr rm{};
        const M5RaExecGroupDesc* groups_ptr = nullptr;
        const int32_t* rows_ptr = nullptr;
        const float* w_ptr = nullptr;
        bool in_is_f16 = false;
        const void* z_raw_ptr = nullptr;

        if (hdr.payload_bytes <= WorkerSession::kFastRxBytes && sess.h_rx_fast_pin != nullptr) {
          if (!link.recv_payload(sess.h_rx_fast_pin, hdr.payload_bytes, &rerr)) break;
          std::memcpy(&rm, sess.h_rx_fast_pin, sizeof(rm));
          if (rm.layer < 0 || rm.layer >= model.n_layer || rm.R <= 0 || rm.d_lat != model.D_lat ||
              rm.n_groups < 0 || rm.total_cells < 0) {
            break;
          }
          in_is_f16 = (rm.flags & kM5RaFlagInputFp16) != 0u;
          const uint64_t zb = static_cast<uint64_t>(rm.R) * static_cast<uint64_t>(rm.d_lat) *
                              (in_is_f16 ? sizeof(uint16_t) : sizeof(float));
          const uint64_t gb = static_cast<uint64_t>(rm.n_groups) * sizeof(M5RaExecGroupDesc);
          const uint64_t rb = static_cast<uint64_t>(rm.total_cells) * sizeof(int32_t);
          const uint64_t wb = static_cast<uint64_t>(rm.total_cells) * sizeof(float);
          if (hdr.payload_bytes != sizeof(rm) + zb + gb + rb + wb) break;
          const uint8_t* p = sess.h_rx_fast_pin + sizeof(rm);
          z_raw_ptr = p;
          p += zb;
          if ((zb & 7u) == 0u) {
            groups_ptr = reinterpret_cast<const M5RaExecGroupDesc*>(p);
            rows_ptr = reinterpret_cast<const int32_t*>(p + gb);
            w_ptr = reinterpret_cast<const float*>(p + gb + rb);
          } else {
            sess.rx_groups.resize(static_cast<size_t>(rm.n_groups));
            sess.rx_rows.resize(static_cast<size_t>(rm.total_cells));
            sess.rx_w.resize(static_cast<size_t>(rm.total_cells));
            if (gb > 0) std::memcpy(sess.rx_groups.data(), p, static_cast<size_t>(gb));
            if (rb > 0) std::memcpy(sess.rx_rows.data(), p + gb, static_cast<size_t>(rb));
            if (wb > 0) std::memcpy(sess.rx_w.data(), p + gb + rb, static_cast<size_t>(wb));
            groups_ptr = sess.rx_groups.data();
            rows_ptr = sess.rx_rows.data();
            w_ptr = sess.rx_w.data();
          }
        } else {
          if (!link.recv_payload(&rm, sizeof(rm), &rerr)) break;
          if (rm.layer < 0 || rm.layer >= model.n_layer || rm.R <= 0 || rm.d_lat != model.D_lat ||
              rm.n_groups < 0 || rm.total_cells < 0) {
            break;
          }
          in_is_f16 = (rm.flags & kM5RaFlagInputFp16) != 0u;
          const uint64_t zb = static_cast<uint64_t>(rm.R) * static_cast<uint64_t>(rm.d_lat) *
                              (in_is_f16 ? sizeof(uint16_t) : sizeof(float));
          const uint64_t gb = static_cast<uint64_t>(rm.n_groups) * sizeof(M5RaExecGroupDesc);
          const uint64_t rb = static_cast<uint64_t>(rm.total_cells) * sizeof(int32_t);
          const uint64_t wb = static_cast<uint64_t>(rm.total_cells) * sizeof(float);
          if (hdr.payload_bytes != sizeof(rm) + zb + gb + rb + wb) break;
          if (!sess.ensure_host_z_in(rm.R, rm.d_lat)) break;
          if (in_is_f16) {
            if (zb > 0 && !link.recv_payload(sess.h_z_in_f16_pin, zb, &rerr)) break;
            z_raw_ptr = sess.h_z_in_f16_pin;
          } else {
            if (zb > 0 && !link.recv_payload(sess.h_z_in_pin, zb, &rerr)) break;
            z_raw_ptr = sess.h_z_in_pin;
          }
          sess.rx_groups.resize(static_cast<size_t>(rm.n_groups));
          sess.rx_rows.resize(static_cast<size_t>(rm.total_cells));
          sess.rx_w.resize(static_cast<size_t>(rm.total_cells));
          if (gb > 0 && !link.recv_payload(sess.rx_groups.data(), gb, &rerr)) break;
          if (rb > 0 && !link.recv_payload(sess.rx_rows.data(), rb, &rerr)) break;
          if (wb > 0 && !link.recv_payload(sess.rx_w.data(), wb, &rerr)) break;
          groups_ptr = sess.rx_groups.data();
          rows_ptr = sess.rx_rows.data();
          w_ptr = sess.rx_w.data();
        }

        const auto exec_t0 = std::chrono::steady_clock::now();
        const size_t z_elems = static_cast<size_t>(rm.R) * static_cast<size_t>(rm.d_lat);
        const size_t z_f32_bytes = z_elems * sizeof(float);
        const size_t z_f16_bytes = z_elems * sizeof(uint16_t);
        if (!sess.ensure_host_z_in(rm.R, rm.d_lat)) break;

        const WorkerLayerMeta& lm = model.layers[static_cast<size_t>(rm.layer)];
        const int ng = static_cast<int>(sess.gpus.size());
        const size_t loff = static_cast<size_t>(rm.layer) * static_cast<size_t>(model.E);
        const bool exact_mode = (rm.flags & kM5RaFlagExactMode) != 0u;
        const bool det_reduce = (rm.flags & kM5RaFlagDetReduce) != 0u;
        const bool use_pf_f16 = ((rm.flags & kM5RaFlagUsePfF16) != 0u) && !det_reduce && !exact_mode && (rm.R >= 64);
        const bool decode_fast = det_reduce || (rm.R < 9);
        const bool direct_f16_h2d = in_is_f16 && !exact_mode;
        const void* z_h2d_f16_ptr = nullptr;
        if (direct_f16_h2d) {
          // z_raw_ptr is already in pinned memory (either h_rx_fast_pin or h_z_in_f16_pin) -> zero CPU copy & zero f16->f32!
          z_h2d_f16_ptr = z_raw_ptr;
        } else if (in_is_f16) {
          m5_ra_f16_to_f32(static_cast<const uint16_t*>(z_raw_ptr), sess.h_z_in_pin, z_elems);
        } else if (z_raw_ptr != sess.h_z_in_pin) {
          std::memcpy(sess.h_z_in_pin, z_raw_ptr, z_f32_bytes);
        }

        auto& gpu_group_idxs = sess.sched_gpu_groups;
        auto& gpu_total_cells = sess.sched_gpu_cells;
        gpu_group_idxs.resize(static_cast<size_t>(ng));
        for (int g = 0; g < ng; ++g) gpu_group_idxs[static_cast<size_t>(g)].clear();
        gpu_total_cells.assign(static_cast<size_t>(ng), 0);
        for (int i = 0; i < rm.n_groups; ++i) {
          const auto& gd = groups_ptr[i];
          if (gd.expert < 0 || gd.expert >= model.E || gd.n_cells <= 0 ||
              gd.cell_off < 0 || gd.cell_off + gd.n_cells > rm.total_cells) {
            continue;
          }
          const auto& sl = sess.slot_map[loff + static_cast<size_t>(gd.expert)];
          if (sl.gpu_idx < 0 || sl.gpu_idx >= ng || !sl.d_up || !sl.d_dn || sl.exp_ff <= 0) continue;
          gpu_group_idxs[static_cast<size_t>(sl.gpu_idx)].push_back(i);
          gpu_total_cells[static_cast<size_t>(sl.gpu_idx)] += gd.n_cells;
        }

        struct GpuSchedCursor {
          size_t gi = 0;
          int slice_c0 = 0;
          int batch_cells_cap = 0;
          bool d2h_queued = false;
        };
        std::vector<GpuSchedCursor> cursors(static_cast<size_t>(ng));
        int active_gpus[kM5RaMaxGpus] = {};
        int n_active = 0;
        bool exec_ok = true;
        std::string exec_err;

        // Pass 0: Enqueue input H2D (2x smaller direct FP16 when !exact) + memset(d_z_out, 0) + rot/quant across ALL GPUs!
        for (int g = 0; g < ng; ++g) {
          const auto& g_lst = gpu_group_idxs[static_cast<size_t>(g)];
          if (g_lst.empty() || lm.layer_max_ff <= 0) continue;
          auto& w = sess.gpus[static_cast<size_t>(g)];
          if (!w.ensure_rows_cap(rm.R, rm.d_lat) || (exact_mode && !w.ensure_exact_scratch(rm.d_lat))) {
            exec_ok = false;
            exec_err = "GPU " + std::to_string(w.dev) + " scratch alloc failed";
            break;
          }
          cudaError_t ce = cudaSetDevice(w.dev);
          if (ce == cudaSuccess) {
            ce = direct_f16_h2d
                     ? cudaMemcpyAsync(w.d_z_in_f16, z_h2d_f16_ptr, z_f16_bytes, cudaMemcpyHostToDevice, w.stream)
                     : cudaMemcpyAsync(w.d_z_in, sess.h_z_in_pin, z_f32_bytes, cudaMemcpyHostToDevice, w.stream);
          }
          if (ce == cudaSuccess) ce = cudaMemsetAsync(w.d_z_out, 0, z_f32_bytes, w.stream);
          if (ce != cudaSuccess) {
            exec_ok = false;
            exec_err = "GPU " + std::to_string(w.dev) + " H2D/memset failed: " + cudaGetErrorString(ce);
            break;
          }
          if (use_pf_f16) {
            if (direct_f16_h2d) {
              kern::launch_m5_moe_vtq_rot_f16_from_f16(w.d_z_in_f16, w.d_z_rot_f16, rm.R, rm.d_lat, w.stream);
            } else {
              kern::launch_m5_moe_vtq_rot_f16(w.d_z_in, w.d_z_rot_f16, rm.R, rm.d_lat, false, 0.0f, w.stream);
            }
          } else if (exact_mode) {
            kern::launch_m5_moe_vtq_rot_f32(w.d_z_in, w.d_z_rot_f32, rm.R, rm.d_lat, false, 0.0f, w.stream);
          } else {
            if (direct_f16_h2d) {
              kern::launch_m5_moe_vtq_quant_act_from_f16(w.d_z_in_f16, w.d_z_xq, rm.R, rm.d_lat, w.stream);
            } else {
              kern::launch_m5_moe_vtq_quant_act(w.d_z_in, w.d_z_xq, rm.R, rm.d_lat, w.stream);
            }
          }
          cursors[static_cast<size_t>(g)].batch_cells_cap = det_reduce ? w.det_cells_cap : w.max_cells_cap;
          active_gpus[n_active++] = g;
        }

        const int lff = lm.layer_max_ff;
        // Wave 3 (Flash-422B epyc2 prefill): Enable sorted-bucket StridedBatched cuBLAS MoE (min_nc=8)
        // across both Quadpair and VTQ_NM unless disabled via VX_M5_RES_CUBLAS_BATCHED=0.
        static const bool worker_batched_on = [] {
          const char* e = std::getenv("VX_M5_RES_CUBLAS_BATCHED");
          return !(e && *e == '0' && e[1] == '\0');
        }();
        static const bool min_nc_env_set = (std::getenv("VX_M5_VTQ_CUBLAS_MIN_NC") != nullptr);
        const int base_min_nc = use_pf_f16 ? kern::m5_vtq_cublas_min_nc() : 0;
        const bool use_worker_batched = use_pf_f16 && !det_reduce && !exact_mode && worker_batched_on && rm.R >= 128;
        const int cublas_min_nc =
            (!min_nc_env_set && use_worker_batched && base_min_nc > 8)
                ? 8
                : ((!min_nc_env_set && use_pf_f16 && rm.R >= 512 && base_min_nc > 32) ? 32 : base_min_nc);

        // Pass 1: Round-robin sub-batch scheduling across ALL active GPUs with double-buffered pinned metadata
        // (ZERO cudaStreamSynchronize between GPUs; persistent zero-alloc SubItem scratch!).
        using SubItem = WorkerSession::SubItem;
        auto& sub_items = sess.sched_sub_items;
        sub_items.reserve(static_cast<size_t>(model.E));

        bool any_rem = exec_ok && (n_active > 0);
        while (any_rem && exec_ok) {
          any_rem = false;
          for (int ai = 0; ai < n_active && exec_ok; ++ai) {
            const int g = active_gpus[ai];
            const auto& g_lst = gpu_group_idxs[static_cast<size_t>(g)];
            auto& cur = cursors[static_cast<size_t>(g)];
            if (cur.gi >= g_lst.size()) continue;
            auto& w = sess.gpus[static_cast<size_t>(g)];
            cudaError_t ce = cudaSetDevice(w.dev);
            if (ce != cudaSuccess) {
              exec_ok = false;
              exec_err = "GPU " + std::to_string(w.dev) + " setDevice failed: " + cudaGetErrorString(ce);
              break;
            }

            sub_items.clear();
            int sub_cells = 0;
            const auto& first_gd = groups_ptr[g_lst[cur.gi]];
            if (cur.slice_c0 > 0 || first_gd.n_cells > cur.batch_cells_cap) {
              const int cn = std::min(cur.batch_cells_cap, first_gd.n_cells - cur.slice_c0);
              sub_items.push_back({g_lst[cur.gi], cur.slice_c0, cn});
              sub_cells = cn;
              cur.slice_c0 += cn;
              if (cur.slice_c0 >= first_gd.n_cells) {
                cur.slice_c0 = 0;
                ++cur.gi;
              }
            } else {
              while (cur.gi < g_lst.size() && static_cast<int>(sub_items.size()) < w.max_e) {
                const auto& gd = groups_ptr[g_lst[cur.gi]];
                if (!sub_items.empty() && sub_cells + gd.n_cells > cur.batch_cells_cap) break;
                sub_items.push_back({g_lst[cur.gi], 0, gd.n_cells});
                sub_cells += gd.n_cells;
                ++cur.gi;
              }
            }
            if (cur.gi < g_lst.size()) any_rem = true;

            int sub_ng = static_cast<int>(sub_items.size());
            if (sub_ng <= 0) continue;

            // Wave 3.4 + Wave 6C-2.1: Decouple W_dn VTQ_NM cuBLAS cutoff (default 8) from W_up Quadpair cuBLAS cutoff
            // (32/48) across BOTH prefill (use_pf_f16) AND short prefill (R >= 16), preserving LPT order for W_up!
            const bool split_cublas = use_pf_f16 && (cublas_min_nc > 0) && w.cublas.usable;
            const int nm_cublas_min_nc =
                (!det_reduce && !exact_mode && model.w_dn_neuron_major && w.cublas.usable && (use_pf_f16 || rm.R >= 16))
                    ? kern::m5_vtq_nm_cublas_min_nc()
                    : 0;
            int n_mid = 0;
            int n_cold_up = sub_ng;
            if ((use_pf_f16 || nm_cublas_min_nc > 0) && !det_reduce) {
              auto& mid_items = sess.sched_mid_items;
              auto& cold_items = sess.sched_cold_items;
              auto& hot_items = sess.sched_hot_items;
              mid_items.clear();
              cold_items.clear();
              hot_items.clear();
              mid_items.reserve(static_cast<size_t>(w.max_e));
              cold_items.reserve(static_cast<size_t>(w.max_e));
              hot_items.reserve(static_cast<size_t>(sub_ng));
              int extra_budget = use_pf_f16 ? std::max(0, w.max_e - sub_ng) : 0;
              for (const auto& it : sub_items) {
                if (split_cublas && it.cn >= cublas_min_nc) {
                  hot_items.push_back(it);
                } else if (nm_cublas_min_nc > 0 && it.cn >= nm_cublas_min_nc) {
                  if (use_pf_f16 && it.cn > 32 && extra_budget > 0) {
                    const int n_chunks = std::min((it.cn + 31) / 32, 1 + extra_budget);
                    if (it.cn / n_chunks >= nm_cublas_min_nc) {
                      extra_budget -= (n_chunks - 1);
                      const int base_sz = it.cn / n_chunks;
                      const int rem_sz = it.cn % n_chunks;
                      int cur_c0 = it.c0;
                      for (int ci = 0; ci < n_chunks; ++ci) {
                        const int csz = base_sz + (ci < rem_sz ? 1 : 0);
                        mid_items.push_back({it.gd_idx, cur_c0, csz});
                        cur_c0 += csz;
                      }
                    } else {
                      mid_items.push_back(it);
                    }
                  } else {
                    mid_items.push_back(it);
                  }
                } else if (use_pf_f16 && it.cn > 32 && extra_budget > 0) {
                  const int n_chunks = std::min((it.cn + 31) / 32, 1 + extra_budget);
                  extra_budget -= (n_chunks - 1);
                  const int base_sz = it.cn / n_chunks;
                  const int rem_sz = it.cn % n_chunks;
                  int cur_c0 = it.c0;
                  for (int ci = 0; ci < n_chunks; ++ci) {
                    const int csz = base_sz + (ci < rem_sz ? 1 : 0);
                    cold_items.push_back({it.gd_idx, cur_c0, csz});
                    cur_c0 += csz;
                  }
                } else {
                  cold_items.push_back(it);
                }
              }
              auto lpt_cmp = [&](const SubItem& a, const SubItem& b) {
                const int ffa = sess.slot_map[loff + static_cast<size_t>(groups_ptr[a.gd_idx].expert)].exp_ff;
                const int ffb = sess.slot_map[loff + static_cast<size_t>(groups_ptr[b.gd_idx].expert)].exp_ff;
                const int64_t wa = static_cast<int64_t>(ffa) * static_cast<int64_t>((a.cn + 7) >> 3);
                const int64_t wb = static_cast<int64_t>(ffb) * static_cast<int64_t>((b.cn + 7) >> 3);
                if (wa != wb) return wa > wb;
                if (a.cn != b.cn) return a.cn > b.cn;
                return a.gd_idx < b.gd_idx;
              };
              if (mid_items.size() > 1) std::sort(mid_items.begin(), mid_items.end(), lpt_cmp);
              if (use_pf_f16 && cold_items.size() > 1) std::sort(cold_items.begin(), cold_items.end(), lpt_cmp);
              if (use_pf_f16 && hot_items.size() > 1) std::sort(hot_items.begin(), hot_items.end(), lpt_cmp);
              n_mid = static_cast<int>(mid_items.size());
              n_cold_up = n_mid + static_cast<int>(cold_items.size());
              sub_items.clear();
              sub_items.insert(sub_items.end(), mid_items.begin(), mid_items.end());
              sub_items.insert(sub_items.end(), cold_items.begin(), cold_items.end());
              sub_items.insert(sub_items.end(), hot_items.begin(), hot_items.end());
              sub_ng = static_cast<int>(sub_items.size());
            } else if (split_cublas) {
              auto mid = std::stable_partition(sub_items.begin(), sub_items.end(),
                                               [&](const SubItem& it) { return it.cn < cublas_min_nc; });
              n_cold_up = static_cast<int>(mid - sub_items.begin());
            }

            const int mp = w.meta_parity;
            w.meta_parity ^= 1;
            if (w.meta_inflight[mp]) {
              ce = cudaEventSynchronize(w.meta_done[mp]);
              w.meta_inflight[mp] = false;
              if (ce != cudaSuccess) {
                exec_ok = false;
                exec_err = "GPU " + std::to_string(w.dev) + " meta sync failed: " + cudaGetErrorString(ce);
                break;
              }
            }

            w.h_starts[mp][0] = 0;
            int cpos = 0;
            for (int k = 0; k < sub_ng; ++k) {
              const auto& it = sub_items[static_cast<size_t>(k)];
              const auto& gd = groups_ptr[it.gd_idx];
              const auto& sl = sess.slot_map[loff + static_cast<size_t>(gd.expert)];
              w.h_ptrs_up[mp][k] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sl.d_up));
              w.h_ptrs_dn[mp][k] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sl.d_dn));
              w.h_g_ff[mp][k] = sl.exp_ff;
              std::memcpy(w.h_cell_row[mp] + cpos, rows_ptr + gd.cell_off + it.c0,
                          static_cast<size_t>(it.cn) * sizeof(int32_t));
              std::memcpy(w.h_cell_w[mp] + cpos, w_ptr + gd.cell_off + it.c0,
                          static_cast<size_t>(it.cn) * sizeof(float));
              if (lm.is_ragged) {
                std::fill(w.h_cell_nb[mp] + cpos, w.h_cell_nb[mp] + cpos + it.cn, sl.exp_ff >> 7);
              }
              cpos += it.cn;
              w.h_starts[mp][k + 1] = cpos;
            }

            ce = cudaMemcpyAsync(w.d_ptrs_up, w.h_ptrs_up[mp], static_cast<size_t>(sub_ng) * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, w.stream);
            if (ce == cudaSuccess)
              ce = cudaMemcpyAsync(w.d_ptrs_dn, w.h_ptrs_dn[mp], static_cast<size_t>(sub_ng) * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, w.stream);
            if (ce == cudaSuccess)
              ce = cudaMemcpyAsync(w.d_starts, w.h_starts[mp], static_cast<size_t>(sub_ng + 1) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, w.stream);
            if (ce == cudaSuccess)
              ce = cudaMemcpyAsync(w.d_cell_row, w.h_cell_row[mp], static_cast<size_t>(sub_cells) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, w.stream);
            if (ce == cudaSuccess)
              ce = cudaMemcpyAsync(w.d_cell_w, w.h_cell_w[mp], static_cast<size_t>(sub_cells) * sizeof(float),
                                   cudaMemcpyHostToDevice, w.stream);
            if (ce == cudaSuccess && lm.is_ragged) {
              ce = cudaMemcpyAsync(w.d_g_ff, w.h_g_ff[mp], static_cast<size_t>(sub_ng) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, w.stream);
              if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(w.d_cell_nb, w.h_cell_nb[mp], static_cast<size_t>(sub_cells) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, w.stream);
            }
            if (ce == cudaSuccess) {
              ce = cudaEventRecord(w.meta_done[mp], w.stream);
              if (ce == cudaSuccess) w.meta_inflight[mp] = true;
            }
            if (ce != cudaSuccess) {
              exec_ok = false;
              exec_err = "GPU " + std::to_string(w.dev) + " meta H2D failed: " + cudaGetErrorString(ce);
              break;
            }

            const int32_t* d_g_ff = lm.is_ragged ? w.d_g_ff : nullptr;
            const int32_t* d_c_nb = lm.is_ragged ? w.d_cell_nb : nullptr;
            const void* z_act = exact_mode ? static_cast<const void*>(w.d_z_rot_f32)
                                           : static_cast<const void*>(w.d_z_xq);

            auto run_worker_nm_cublas_one = [&](int k) {
              const int c_off = w.h_starts[mp][k];
              const int nc = w.h_starts[mp][k + 1] - c_off;
              const int ff_e = w.h_g_ff[mp][k];
              const auto* w_dn = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w.h_ptrs_dn[mp][k]));
              int done_cells = 0;
              if (!kern::launch_m5_moe_vtq_nm_cublas_down_f16(
                      &w.cublas, lm.vtype_dn, w_dn, ff_e, rm.d_lat,
                      w.d_exp_h + static_cast<size_t>(c_off) * static_cast<size_t>(lff), lff, model.clamp_c,
                      w.d_cell_row + c_off, w.d_cell_w + c_off, nc, w.d_z_out, w.stream, &done_cells)) {
                if (done_cells < nc) {
                  const int32_t* fb_starts = w.d_starts + k;
                  if (done_cells > 0) {
                    if (w.cublas.d_fallback_starts) {
                      kern::launch_m5_set_i32_pair(w.cublas.d_fallback_starts, c_off + done_cells, c_off + nc,
                                                   w.stream);
                      fb_starts = w.cublas.d_fallback_starts;
                    } else {
                      kern::launch_m5_set_i32_pair(w.d_starts + k, c_off + done_cells, c_off + nc, w.stream);
                    }
                  }
                  kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, 1, lff, rm.d_lat, model.clamp_c, true,
                                                  w.d_ptrs_dn + k, fb_starts, w.d_cell_row, w.d_cell_w,
                                                  w.d_exp_h, w.d_z_out, w.stream, nullptr, false,
                                                  d_g_ff ? (d_g_ff + k) : nullptr);
                }
              }
            };

            if (use_pf_f16) {
              const int n_hot_up = sub_ng - n_cold_up;
              if (use_worker_batched && w.cublas.usable && n_hot_up >= 2 && (rm.d_lat & 127) == 0) {
                // 1. Run all cold experts (k < n_cold_up) first so w.d_exp_h & w.d_exp_h_rot_f16 are 100% free!
                if (n_cold_up > 0) {
                  const int cold_cells = w.h_starts[mp][n_cold_up];
                  kern::launch_m5_moe_vtq_up_f16(lm.vtype_up, n_cold_up, rm.d_lat, lff,
                                                 w.d_ptrs_up, w.d_starts, w.d_cell_row,
                                                 w.d_z_rot_f16, w.d_exp_h, w.stream, nullptr, d_g_ff);
                  if (model.w_dn_neuron_major) {
                    const int n_dn_cold = n_cold_up - n_mid;
                    if (n_dn_cold > 0) {
                      kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, n_dn_cold, lff, rm.d_lat, model.clamp_c, true,
                                                      w.d_ptrs_dn + n_mid, w.d_starts + n_mid, w.d_cell_row, w.d_cell_w,
                                                      w.d_exp_h, w.d_z_out, w.stream, nullptr, false,
                                                      d_g_ff ? (d_g_ff + n_mid) : nullptr);
                    }
                    for (int k = 0; k < n_mid; ++k) run_worker_nm_cublas_one(k);
                  } else if (cold_cells > 0) {
                    kern::launch_m5_moe_vtq_rot_f16(w.d_exp_h, w.d_exp_h_rot_f16, cold_cells, lff, true, model.clamp_c,
                                                    w.stream, nullptr, d_c_nb);
                    kern::launch_m5_moe_vtq_down_f16(lm.vtype_dn, n_cold_up, lff, rm.d_lat, true,
                                                     w.d_ptrs_dn, w.d_starts, w.d_cell_row, w.d_cell_w,
                                                     w.d_exp_h_rot_f16, w.d_z_out, w.stream, nullptr, d_g_ff);
                  }
                }
                // 2. Wave 3B: Banded ragged ff_e + nc grouping -> StridedBatched cuBLAS Up+Down (mixed vtype_up/dn safe!)
                struct WorkerHotJob {
                  int k = 0;
                  int ff_e = 0;
                  int c_off = 0;
                  int nc = 0;
                  uint64_t w_up = 0;
                  uint64_t w_dn = 0;
                };
                std::vector<WorkerHotJob> hot_jobs;
                hot_jobs.reserve(static_cast<size_t>(n_hot_up));
                for (int k = n_cold_up; k < sub_ng; ++k) {
                  const int c_off = w.h_starts[mp][k];
                  const int nc = w.h_starts[mp][k + 1] - c_off;
                  const int ff_e = w.h_g_ff[mp][k];
                  if (nc > 0 && ff_e > 0) {
                    hot_jobs.push_back({k, ff_e, c_off, nc, w.h_ptrs_up[mp][k], w.h_ptrs_dn[mp][k]});
                  }
                }
                std::sort(hot_jobs.begin(), hot_jobs.end(), [](const WorkerHotJob& a, const WorkerHotJob& b) {
                  if (a.ff_e != b.ff_e) return a.ff_e < b.ff_e;
                  if (a.nc != b.nc) return a.nc < b.nc;
                  return a.k < b.k;
                });
                const size_t scratch_f32_elems =
                    static_cast<size_t>(w.max_cells_cap) * static_cast<size_t>(w.max_exp_ff);
                std::vector<WorkerHotJob> fb_jobs;
                size_t hi = 0;
                while (hi < hot_jobs.size()) {
                  const WorkerHotJob& j0 = hot_jobs[hi];
                  if ((j0.ff_e & 127) != 0) {
                    fb_jobs.push_back(j0);
                    ++hi;
                    continue;
                  }
                  const int min_ff = j0.ff_e;
                  const int min_nc = j0.nc;
                  const size_t w0_per_exp = static_cast<size_t>(min_ff) * static_cast<size_t>(rm.d_lat);
                  const int max_g0 = static_cast<int>(std::min<size_t>(8ULL, (32ULL << 20) / std::max<size_t>(1ULL, w0_per_exp)));
                  if (max_g0 < 2 ||
                      static_cast<size_t>(min_nc) * static_cast<size_t>(std::max(min_ff, rm.d_lat)) > scratch_f32_elems) {
                    fb_jobs.push_back(j0);
                    ++hi;
                    continue;
                  }
                  kern::M5VtqCublasBatchItem items[8]{};
                  int g_cnt = 0;
                  int n_pad = 0;
                  int ff_pad = min_ff;
                  const size_t start_hi = hi;
                  while (hi < hot_jobs.size() && g_cnt < 8) {
                    const WorkerHotJob& jc = hot_jobs[hi];
                    if ((jc.ff_e & 127) != 0) break;
                    if (!model.w_dn_neuron_major && jc.ff_e != min_ff) break;
                    if (model.w_dn_neuron_major && jc.ff_e > (min_ff * 5) / 4) break;
                    const int next_ff = std::max(ff_pad, jc.ff_e);
                    const int next_npad = std::max(n_pad, jc.nc);
                    if (g_cnt >= 2 && next_npad > min_nc * 2) break;
                    if (static_cast<size_t>(g_cnt + 1) * static_cast<size_t>(next_ff) * static_cast<size_t>(rm.d_lat) >
                        (32ULL << 20)) {
                      break;
                    }
                    const int next_dim = std::max(next_ff, rm.d_lat);
                    if (static_cast<size_t>(g_cnt + 1) * static_cast<size_t>(next_npad) * static_cast<size_t>(next_dim) >
                        scratch_f32_elems) {
                      break;
                    }
                    items[g_cnt++] = {jc.w_up, jc.w_dn, jc.c_off, jc.nc, jc.ff_e};
                    n_pad = next_npad;
                    ff_pad = next_ff;
                    ++hi;
                  }
                  if (g_cnt >= 2) {
                    if (!kern::launch_m5_moe_vtq_cublas_batched_up_down_f16(
                            &w.cublas, lm.vtype_up, lm.vtype_dn, model.w_dn_neuron_major,
                            items, g_cnt, n_pad, ff_pad, rm.d_lat, model.clamp_c,
                            w.d_z_rot_f16, w.d_cell_row, w.d_cell_w,
                            w.d_exp_h, w.d_exp_h_rot_f16, w.d_z_out, w.stream)) {
                      for (size_t fi = start_hi; fi < hi; ++fi) fb_jobs.push_back(hot_jobs[fi]);
                    }
                  } else {
                    fb_jobs.push_back(j0);
                  }
                }
                for (const WorkerHotJob& jb : fb_jobs) {
                  const int k = jb.k;
                  const int c_off = jb.c_off;
                  const int nc = jb.nc;
                  const int ff_e = jb.ff_e;
                  const auto* w_up = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(jb.w_up));
                  const auto* w_dn = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(jb.w_dn));
                  if (!kern::launch_m5_moe_vtq_cublas_up_f16(
                          &w.cublas, lm.vtype_up, w_up, ff_e, rm.d_lat,
                          w.d_z_rot_f16, w.d_cell_row + c_off, nc,
                          w.d_exp_h, ff_e, w.stream)) {
                    kern::launch_m5_moe_vtq_up_f16(lm.vtype_up, 1, rm.d_lat, lff,
                                                   w.d_ptrs_up + k, w.d_starts + k, w.d_cell_row,
                                                   w.d_z_rot_f16, w.d_exp_h, w.stream, nullptr,
                                                   d_g_ff ? (d_g_ff + k) : nullptr);
                    if (model.w_dn_neuron_major) {
                      kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, 1, lff, rm.d_lat, model.clamp_c, true,
                                                      w.d_ptrs_dn + k, w.d_starts + k, w.d_cell_row, w.d_cell_w,
                                                      w.d_exp_h, w.d_z_out, w.stream, nullptr, false,
                                                      d_g_ff ? (d_g_ff + k) : nullptr);
                    } else {
                      kern::launch_m5_moe_vtq_rot_f16(w.d_exp_h + static_cast<size_t>(c_off) * static_cast<size_t>(lff),
                                                      w.d_exp_h_rot_f16 + static_cast<size_t>(c_off) * static_cast<size_t>(lff),
                                                      nc, lff, true, model.clamp_c, w.stream, nullptr,
                                                      d_c_nb ? (d_c_nb + c_off) : nullptr);
                      kern::launch_m5_moe_vtq_down_f16(lm.vtype_dn, 1, lff, rm.d_lat, true,
                                                       w.d_ptrs_dn + k, w.d_starts + k, w.d_cell_row, w.d_cell_w,
                                                       w.d_exp_h_rot_f16, w.d_z_out, w.stream, nullptr,
                                                       d_g_ff ? (d_g_ff + k) : nullptr);
                    }
                  } else if (model.w_dn_neuron_major) {
                    int done_cells = 0;
                    if (!kern::launch_m5_moe_vtq_nm_cublas_down_f16(
                            &w.cublas, lm.vtype_dn, w_dn, ff_e, rm.d_lat,
                            w.d_exp_h, ff_e, model.clamp_c,
                            w.d_cell_row + c_off, w.d_cell_w + c_off, nc, w.d_z_out, w.stream, &done_cells)) {
                      if (done_cells < nc && w.cublas.d_fallback_starts) {
                        kern::launch_m5_set_i32_pair(w.cublas.d_fallback_starts, done_cells, nc, w.stream);
                        kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, 1, ff_e, rm.d_lat, model.clamp_c, true,
                                                        w.d_ptrs_dn + k, w.cublas.d_fallback_starts,
                                                        w.d_cell_row + c_off, w.d_cell_w + c_off,
                                                        w.d_exp_h, w.d_z_out, w.stream, nullptr, false, nullptr);
                      }
                    }
                  } else {
                    kern::launch_m5_moe_vtq_rot_f16(w.d_exp_h, w.d_exp_h_rot_f16, nc, ff_e, true, model.clamp_c, w.stream);
                    int done_cells = 0;
                    if (!kern::launch_m5_moe_vtq_cublas_down_f16(
                            &w.cublas, lm.vtype_dn, w_dn, ff_e, rm.d_lat,
                            w.d_exp_h_rot_f16, ff_e, w.d_cell_row + c_off, w.d_cell_w + c_off,
                            nc, w.d_z_out, w.stream, &done_cells)) {
                      if (done_cells < nc && w.cublas.d_fallback_starts) {
                        kern::launch_m5_set_i32_pair(w.cublas.d_fallback_starts, done_cells, nc, w.stream);
                        kern::launch_m5_moe_vtq_down_f16(lm.vtype_dn, 1, ff_e, rm.d_lat, true,
                                                         w.d_ptrs_dn + k, w.cublas.d_fallback_starts,
                                                         w.d_cell_row + c_off, w.d_cell_w + c_off,
                                                         w.d_exp_h_rot_f16, w.d_z_out, w.stream, nullptr, nullptr);
                      }
                    }
                  }
                }
              } else {
              if (n_cold_up > 0) {
                kern::launch_m5_moe_vtq_up_f16(lm.vtype_up, n_cold_up, rm.d_lat, lff,
                                               w.d_ptrs_up, w.d_starts, w.d_cell_row,
                                               w.d_z_rot_f16, w.d_exp_h, w.stream, nullptr, d_g_ff);
              }
              for (int k = n_cold_up; k < sub_ng; ++k) {
                const int c_off = w.h_starts[mp][k];
                const int nc = w.h_starts[mp][k + 1] - c_off;
                const int ff_e = w.h_g_ff[mp][k];
                const auto* w_up = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w.h_ptrs_up[mp][k]));
                if (!kern::launch_m5_moe_vtq_cublas_up_f16(
                        &w.cublas, lm.vtype_up, w_up, ff_e, rm.d_lat,
                        w.d_z_rot_f16, w.d_cell_row + c_off, nc,
                        w.d_exp_h + static_cast<size_t>(c_off) * static_cast<size_t>(lff), lff, w.stream)) {
                  kern::launch_m5_moe_vtq_up_f16(lm.vtype_up, 1, rm.d_lat, lff,
                                                 w.d_ptrs_up + k, w.d_starts + k, w.d_cell_row,
                                                 w.d_z_rot_f16, w.d_exp_h, w.stream, nullptr,
                                                 d_g_ff ? (d_g_ff + k) : nullptr);
                }
              }
              if (model.w_dn_neuron_major) {
                if (nm_cublas_min_nc == 0) {
                  // Wave 6C-2.3: Split hot (nc>=48, small count -> ks=10..16!) from cold (nc<=32, LPT -> ks=2..4!)
                  // so heavy un-chunked hot experts NEVER stall the tail wave at ks=1!
                  const int n_hot = sub_ng - n_cold_up;
                  if (n_hot > 0) {
                    kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, n_hot, lff, rm.d_lat, model.clamp_c, true,
                                                    w.d_ptrs_dn + n_cold_up, w.d_starts + n_cold_up,
                                                    w.d_cell_row, w.d_cell_w,
                                                    w.d_exp_h, w.d_z_out, w.stream, nullptr, false,
                                                    d_g_ff ? (d_g_ff + n_cold_up) : nullptr);
                  }
                  if (n_cold_up > 0) {
                    kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, n_cold_up, lff, rm.d_lat, model.clamp_c, true,
                                                    w.d_ptrs_dn, w.d_starts, w.d_cell_row, w.d_cell_w,
                                                    w.d_exp_h, w.d_z_out, w.stream, nullptr, false, d_g_ff);
                  }
                } else {
                  const int n_dn_cold = n_cold_up - n_mid;
                  if (n_dn_cold > 0) {
                    kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, n_dn_cold, lff, rm.d_lat, model.clamp_c, true,
                                                    w.d_ptrs_dn + n_mid, w.d_starts + n_mid, w.d_cell_row, w.d_cell_w,
                                                    w.d_exp_h, w.d_z_out, w.stream, nullptr, false,
                                                    d_g_ff ? (d_g_ff + n_mid) : nullptr);
                  }
                  for (int k = 0; k < n_mid; ++k) {
                    run_worker_nm_cublas_one(k);
                  }
                  for (int k = n_cold_up; k < sub_ng; ++k) {
                    const int nc = w.h_starts[mp][k + 1] - w.h_starts[mp][k];
                    if (nc >= nm_cublas_min_nc) {
                      run_worker_nm_cublas_one(k);
                    } else {
                      kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, 1, lff, rm.d_lat, model.clamp_c, true,
                                                      w.d_ptrs_dn + k, w.d_starts + k, w.d_cell_row, w.d_cell_w,
                                                      w.d_exp_h, w.d_z_out, w.stream, nullptr, false,
                                                      d_g_ff ? (d_g_ff + k) : nullptr);
                    }
                  }
                }
              } else {
                kern::launch_m5_moe_vtq_rot_f16(w.d_exp_h, w.d_exp_h_rot_f16, sub_cells, lff, true, model.clamp_c,
                                                w.stream, nullptr, d_c_nb);
                if (n_cold_up > 0) {
                  kern::launch_m5_moe_vtq_down_f16(lm.vtype_dn, n_cold_up, lff, rm.d_lat, true,
                                                   w.d_ptrs_dn, w.d_starts, w.d_cell_row, w.d_cell_w,
                                                   w.d_exp_h_rot_f16, w.d_z_out, w.stream, nullptr, d_g_ff);
                }
                for (int k = n_cold_up; k < sub_ng; ++k) {
                  const int c_off = w.h_starts[mp][k];
                  const int nc = w.h_starts[mp][k + 1] - c_off;
                  const int ff_e = w.h_g_ff[mp][k];
                  const auto* w_dn = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w.h_ptrs_dn[mp][k]));
                  int done_cells = 0;
                  if (!kern::launch_m5_moe_vtq_cublas_down_f16(
                          &w.cublas, lm.vtype_dn, w_dn, ff_e, rm.d_lat,
                          w.d_exp_h_rot_f16 + static_cast<size_t>(c_off) * static_cast<size_t>(lff), lff,
                          w.d_cell_row + c_off, w.d_cell_w + c_off, nc, w.d_z_out, w.stream, &done_cells)) {
                    if (done_cells < nc) {
                      const int32_t* fb_starts = w.d_starts + k;
                      if (done_cells > 0) {
                        if (w.cublas.d_fallback_starts) {
                          kern::launch_m5_set_i32_pair(w.cublas.d_fallback_starts, c_off + done_cells, c_off + nc,
                                                       w.stream);
                          fb_starts = w.cublas.d_fallback_starts;
                        } else {
                          // Ultra-rare fallback if 8B d_fallback_starts alloc failed: update d_starts[k] safely in-stream.
                          kern::launch_m5_set_i32_pair(w.d_starts + k, c_off + done_cells, c_off + nc, w.stream);
                        }
                      }
                      kern::launch_m5_moe_vtq_down_f16(lm.vtype_dn, 1, lff, rm.d_lat, true,
                                                       w.d_ptrs_dn + k, fb_starts, w.d_cell_row, w.d_cell_w,
                                                       w.d_exp_h_rot_f16, w.d_z_out, w.stream, nullptr,
                                                       d_g_ff ? (d_g_ff + k) : nullptr);
                    }
                  }
                }
              }
              }
            } else {
              kern::launch_m5_moe_vtq_up(lm.vtype_up, sub_ng, rm.d_lat, lff, exact_mode,
                                         w.d_ptrs_up, w.d_starts, w.d_cell_row,
                                         z_act, w.d_exp_h, w.stream, nullptr, decode_fast, d_g_ff);
              if (model.w_dn_neuron_major) {
                if (det_reduce) {
                  kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, sub_ng, lff, rm.d_lat, model.clamp_c, false,
                                                  w.d_ptrs_dn, w.d_starts, w.d_cell_row, w.d_cell_w,
                                                  w.d_exp_h, w.d_exp_cell_out, w.stream, nullptr, decode_fast, d_g_ff);
                  kern::launch_m5_moe_reduce_cells(w.d_exp_cell_out, w.d_cell_row, sub_cells, rm.R, rm.d_lat,
                                                   w.d_z_out, w.stream);
                } else {
                  const int n_dn_cold = sub_ng - n_mid;
                  if (n_dn_cold > 0) {
                    kern::launch_m5_moe_vtq_nm_down(lm.vtype_dn, n_dn_cold, lff, rm.d_lat, model.clamp_c, true,
                                                    w.d_ptrs_dn + n_mid, w.d_starts + n_mid, w.d_cell_row, w.d_cell_w,
                                                    w.d_exp_h, w.d_z_out, w.stream, nullptr, decode_fast,
                                                    d_g_ff ? (d_g_ff + n_mid) : nullptr);
                  }
                  for (int k = 0; k < n_mid; ++k) {
                    run_worker_nm_cublas_one(k);
                  }
                }
              } else {
                const void* h_act = nullptr;
                if (exact_mode) {
                  kern::launch_m5_moe_vtq_rot_f32(w.d_exp_h, w.d_exp_h_rot, sub_cells, lff, true, model.clamp_c,
                                                  w.stream, nullptr, d_c_nb);
                  h_act = w.d_exp_h_rot;
                } else {
                  kern::launch_m5_moe_vtq_relu2_quant_act(w.d_exp_h, w.d_exp_hq, sub_cells, lff, model.clamp_c,
                                                          w.stream, nullptr, d_c_nb);
                  h_act = w.d_exp_hq;
                }
                if (det_reduce) {
                  kern::launch_m5_moe_vtq_down(lm.vtype_dn, sub_ng, lff, rm.d_lat, exact_mode, false,
                                               w.d_ptrs_dn, w.d_starts, w.d_cell_row, w.d_cell_w,
                                               h_act, w.d_exp_cell_out, w.stream, nullptr, decode_fast, d_g_ff);
                  kern::launch_m5_moe_reduce_cells(w.d_exp_cell_out, w.d_cell_row, sub_cells, rm.R, rm.d_lat,
                                                   w.d_z_out, w.stream);
                } else {
                  kern::launch_m5_moe_vtq_down(lm.vtype_dn, sub_ng, lff, rm.d_lat, exact_mode, true,
                                               w.d_ptrs_dn, w.d_starts, w.d_cell_row, w.d_cell_w,
                                               h_act, w.d_z_out, w.stream, nullptr, decode_fast, d_g_ff);
                }
              }
            }
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
              exec_ok = false;
              exec_err = "GPU " + std::to_string(w.dev) + " VTQ kernel failed: " + cudaGetErrorString(ce);
              break;
            }
          }
        }

        // Pass 2: Wave 6B Rank #8 — Decoupled GPU-side checked FP16 cast (ZERO P2P on strict-IOMMU PCIe rigs!)
        // + verified-P2P GPU reduction ONLY when sess.p2p_all == true (NVLink / non-strict-IOMMU).
        static const bool worker_gpu_f16_on = [] {
          const char* s = std::getenv("VX_M5_WORKER_GPU_F16");
          return !s || !*s || std::atoi(s) != 0;
        }();
        const bool req_f16 = ((rm.flags & kM5RaFlagWantOutFp16) != 0u) && !det_reduce && !exact_mode;
        bool gpu_f16_bufs_ready = (n_active > 0);
        for (int ai = 0; ai < n_active && gpu_f16_bufs_ready; ++ai) {
          const auto& wg = sess.gpus[static_cast<size_t>(active_gpus[ai])];
          if (!wg.d_z_out_f16 || !wg.d_z_out_ovf || !wg.h_z_out_f16_pin || !wg.h_z_out_ovf_pin) {
            gpu_f16_bufs_ready = false;
          }
        }
        const M5WorkerOutMode out_mode = m5_worker_select_out_mode(
            n_active, rm.R, worker_gpu_f16_on, req_f16, worker_force_fp32, sess.p2p_all, gpu_f16_bufs_ready);
        int gpu_f16_lead = -1;
        if (out_mode == M5WorkerOutMode::GpuFp16Single) {
          gpu_f16_lead = active_gpus[0];
        } else if (out_mode == M5WorkerOutMode::GpuFp16P2pReduce) {
          // Pick heaviest active GPU as reduction lead so lighter peers finish first and overlap P2P copy!
          int lead_idx = 0;
          for (int ai = 1; ai < n_active; ++ai) {
            if (gpu_total_cells[static_cast<size_t>(active_gpus[ai])] >
                gpu_total_cells[static_cast<size_t>(active_gpus[lead_idx])]) {
              lead_idx = ai;
            }
          }
          gpu_f16_lead = active_gpus[lead_idx];
        }

        if ((out_mode == M5WorkerOutMode::GpuFp16Single || out_mode == M5WorkerOutMode::GpuFp16P2pReduce) && exec_ok) {
          auto& w0 = sess.gpus[static_cast<size_t>(gpu_f16_lead)];
          if (out_mode == M5WorkerOutMode::GpuFp16P2pReduce) {
            // Verified safe P2P ONLY: record peer completion events (no FP32 D2H on peers).
            for (int ai = 0; ai < n_active && exec_ok; ++ai) {
              const int g = active_gpus[ai];
              if (g == gpu_f16_lead) continue;
              auto& wg = sess.gpus[static_cast<size_t>(g)];
              cudaError_t ce = cudaSetDevice(wg.dev);
              if (ce == cudaSuccess) ce = cudaEventRecord(wg.done_ev, wg.stream);
              if (ce != cudaSuccess) {
                exec_ok = false;
                exec_err = "GPU " + std::to_string(wg.dev) + " peer event failed: " + cudaGetErrorString(ce);
                break;
              }
              cursors[static_cast<size_t>(g)].d2h_queued = true;
            }
          }
          if (exec_ok) {
            cudaError_t ce = cudaSetDevice(w0.dev);
            if (out_mode == M5WorkerOutMode::GpuFp16P2pReduce) {
              for (int ai = 0; ai < n_active && ce == cudaSuccess; ++ai) {
                const int g = active_gpus[ai];
                if (g == gpu_f16_lead) continue;
                auto& wg = sess.gpus[static_cast<size_t>(g)];
                // w0.d_z_in is dead after Pass 0 rot/quant -> reuse as zero-alloc P2P staging buffer!
                ce = cudaStreamWaitEvent(w0.stream, wg.done_ev, 0);
                if (ce == cudaSuccess) {
                  ce = cudaMemcpyPeerAsync(w0.d_z_in, w0.dev, wg.d_z_out, wg.dev, z_f32_bytes, w0.stream);
                }
                if (ce == cudaSuccess) {
                  kern::launch_m5_add_inplace(w0.d_z_out, w0.d_z_in, static_cast<int64_t>(z_elems), w0.stream);
                  ce = cudaGetLastError();
                }
              }
            }
            if (ce == cudaSuccess) ce = cudaMemsetAsync(w0.d_z_out_ovf, 0, sizeof(uint32_t), w0.stream);
            if (ce == cudaSuccess) {
              kern::launch_m5_f32_to_f16_checked(w0.d_z_out, w0.d_z_out_f16, w0.d_z_out_ovf,
                                                 static_cast<int64_t>(z_elems), w0.stream);
              ce = cudaGetLastError();
            }
            if (ce == cudaSuccess) {
              ce = cudaMemcpyAsync(w0.h_z_out_f16_pin, w0.d_z_out_f16, z_f16_bytes, cudaMemcpyDeviceToHost, w0.stream);
            }
            if (ce == cudaSuccess) {
              ce = cudaMemcpyAsync(w0.h_z_out_ovf_pin, w0.d_z_out_ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost, w0.stream);
            }
            if (ce == cudaSuccess) ce = cudaEventRecord(w0.done_ev, w0.stream);
            if (ce != cudaSuccess) {
              exec_ok = false;
              exec_err = "GPU " + std::to_string(w0.dev) + " GPU-FP16 D2H failed: " + cudaGetErrorString(ce);
            } else {
              cursors[static_cast<size_t>(gpu_f16_lead)].d2h_queued = true;
            }
          }
        } else if (out_mode == M5WorkerOutMode::GpuFp16HostReduce && exec_ok) {
          // ZERO-P2P path (strict-IOMMU PCIe workers): every active GPU casts its own partial output to FP16 on-GPU
          // with overflow check and performs 2x-smaller FP16 D2H concurrently (ZERO cudaMemcpyPeerAsync!).
          for (int ai = 0; ai < n_active && exec_ok; ++ai) {
            const int g = active_gpus[ai];
            auto& w = sess.gpus[static_cast<size_t>(g)];
            cudaError_t ce = cudaSetDevice(w.dev);
            if (ce == cudaSuccess) ce = cudaMemsetAsync(w.d_z_out_ovf, 0, sizeof(uint32_t), w.stream);
            if (ce == cudaSuccess) {
              kern::launch_m5_f32_to_f16_checked(w.d_z_out, w.d_z_out_f16, w.d_z_out_ovf,
                                                 static_cast<int64_t>(z_elems), w.stream);
              ce = cudaGetLastError();
            }
            if (ce == cudaSuccess) {
              ce = cudaMemcpyAsync(w.h_z_out_f16_pin, w.d_z_out_f16, z_f16_bytes, cudaMemcpyDeviceToHost, w.stream);
            }
            if (ce == cudaSuccess) {
              ce = cudaMemcpyAsync(w.h_z_out_ovf_pin, w.d_z_out_ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost, w.stream);
            }
            if (ce == cudaSuccess) ce = cudaEventRecord(w.done_ev, w.stream);
            if (ce != cudaSuccess) {
              exec_ok = false;
              exec_err = "GPU " + std::to_string(w.dev) + " zero-P2P FP16 D2H failed: " + cudaGetErrorString(ce);
              break;
            }
            cursors[static_cast<size_t>(g)].d2h_queued = true;
          }
        } else {
          for (int ai = 0; ai < n_active && exec_ok; ++ai) {
            const int g = active_gpus[ai];
            auto& w = sess.gpus[static_cast<size_t>(g)];
            cudaError_t ce = cudaSetDevice(w.dev);
            if (ce == cudaSuccess)
              ce = cudaMemcpyAsync(w.h_z_out_pin, w.d_z_out, z_f32_bytes, cudaMemcpyDeviceToHost, w.stream);
            if (ce == cudaSuccess) ce = cudaEventRecord(w.done_ev, w.stream);
            if (ce != cudaSuccess) {
              exec_ok = false;
              exec_err = "GPU " + std::to_string(w.dev) + " D2H/event failed: " + cudaGetErrorString(ce);
              break;
            }
            cursors[static_cast<size_t>(g)].d2h_queued = true;
          }
        }

        const bool fast_decode = (rm.R <= 16);
        auto wait_gpu = [&](WorkerGpuState& wg, cudaError_t* out_ce) -> bool {
          cudaError_t ce = cudaSetDevice(wg.dev);
          if (ce != cudaSuccess) { if (out_ce) *out_ce = ce; return false; }
          if (fast_decode) {
            const auto wt0 = std::chrono::steady_clock::now();
            int iter = 0;
            while (true) {
              ce = cudaEventQuery(wg.done_ev);
              if (ce == cudaSuccess) {
                wg.meta_inflight[0] = wg.meta_inflight[1] = false;
                if (out_ce) *out_ce = cudaSuccess;
                return true;
              }
              if (ce != cudaErrorNotReady) { if (out_ce) *out_ce = ce; return false; }
              worker_cpu_pause();
              if ((++iter & 255) == 0) {
                if (std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - wt0)
                        .count() > 2000) {
                  ce = cudaEventSynchronize(wg.done_ev);
                  wg.meta_inflight[0] = wg.meta_inflight[1] = false;
                  if (out_ce) *out_ce = ce;
                  return ce == cudaSuccess;
                }
              }
            }
          }
          ce = cudaEventSynchronize(wg.done_ev);
          wg.meta_inflight[0] = wg.meta_inflight[1] = false;
          if (out_ce) *out_ce = ce;
          return ce == cudaSuccess;
        };

        if (!exec_ok) {
          for (int ai = 0; ai < n_active; ++ai) {
            const int g = active_gpus[ai];
            auto& wg = sess.gpus[static_cast<size_t>(g)];
            if (cursors[static_cast<size_t>(g)].d2h_queued) {
              cudaError_t dummy = cudaSuccess;
              (void)wait_gpu(wg, &dummy);
            } else {
              (void)cudaSetDevice(wg.dev);
              (void)cudaStreamSynchronize(wg.stream);
              wg.meta_inflight[0] = wg.meta_inflight[1] = false;
            }
          }
          std::fprintf(stderr, "[m5-aux-worker] ExecReq failed on L%d: %s\n", rm.layer, exec_err.c_str());
          std::fflush(stderr);
          M5RaExecRespHdr er{-1, rm.R, rm.d_lat, 0u, rm.seq};
          if (!link.send_frame(M5RaMsgType::ExecResp, &er, sizeof(er), &rerr)) break;
          continue;
        }

        const float* out_f32 = nullptr;
        const uint16_t* out_f16_direct = nullptr;
        if (n_active == 0) {
          sess.tx_y_f32.assign(z_elems, 0.0f);
          out_f32 = sess.tx_y_f32.data();
        } else if (out_mode == M5WorkerOutMode::GpuFp16Single || out_mode == M5WorkerOutMode::GpuFp16P2pReduce) {
          auto& w0 = sess.gpus[static_cast<size_t>(gpu_f16_lead)];
          cudaError_t wce = cudaSuccess;
          if (!wait_gpu(w0, &wce)) {
            exec_ok = false;
            exec_err = "GPU " + std::to_string(w0.dev) + " sync failed: " + cudaGetErrorString(wce);
          } else {
            // Clear peer meta_inflight flags too since w0 waited on all peers' done_ev!
            for (int ai = 0; ai < n_active; ++ai) {
              auto& wg = sess.gpus[static_cast<size_t>(active_gpus[ai])];
              wg.meta_inflight[0] = wg.meta_inflight[1] = false;
            }
            if (*w0.h_z_out_ovf_pin == 0u) {
              out_f16_direct = w0.h_z_out_f16_pin;
            } else {
              // Ultra-rare FP16 range overflow (> 32768 or non-finite): safely D2H FP32 fallback!
              cudaError_t fce = cudaSetDevice(w0.dev);
              if (fce == cudaSuccess)
                fce = cudaMemcpyAsync(w0.h_z_out_pin, w0.d_z_out, z_f32_bytes, cudaMemcpyDeviceToHost, w0.stream);
              if (fce == cudaSuccess) fce = cudaStreamSynchronize(w0.stream);
              if (fce != cudaSuccess) {
                exec_ok = false;
                exec_err = "GPU " + std::to_string(w0.dev) + " FP32 overflow fallback D2H failed: " +
                           cudaGetErrorString(fce);
              } else {
                out_f32 = w0.h_z_out_pin;
              }
            }
          }
        } else if (out_mode == M5WorkerOutMode::GpuFp16HostReduce) {
          // Wait all active GPUs (ZERO P2P!), accumulate FP16 partials in L1-tiled FP32 -> checked FP16!
          const uint16_t* f16_ptrs[kM5RaMaxGpus] = {};
          bool any_ovf = false;
          for (int ai = 0; ai < n_active; ++ai) {
            auto& wg = sess.gpus[static_cast<size_t>(active_gpus[ai])];
            cudaError_t wce = cudaSuccess;
            if (!wait_gpu(wg, &wce)) {
              exec_ok = false;
              if (exec_err.empty()) {
                exec_err = "GPU " + std::to_string(wg.dev) + " sync failed: " + cudaGetErrorString(wce);
              }
              continue;
            }
            f16_ptrs[ai] = wg.h_z_out_f16_pin;
            if (*wg.h_z_out_ovf_pin != 0u) any_ovf = true;
          }
          if (exec_ok) {
            bool sum_f16_ok = false;
            if (!any_ovf) {
              sess.tx_y_f16.resize(z_elems);
              sum_f16_ok = sess.cpu_pool.sum_f16_to_f16_checked(f16_ptrs, n_active, sess.tx_y_f16.data(), z_elems);
            }
            if (sum_f16_ok) {
              out_f16_direct = sess.tx_y_f16.data();
            } else {
              // Ultra-rare partial or sum FP16 range overflow: safely D2H exact FP32 from each GPU & sum!
              float* acc_pin = nullptr;
              for (int ai = 0; ai < n_active && exec_ok; ++ai) {
                auto& wg = sess.gpus[static_cast<size_t>(active_gpus[ai])];
                cudaError_t fce = cudaSetDevice(wg.dev);
                if (fce == cudaSuccess)
                  fce = cudaMemcpyAsync(wg.h_z_out_pin, wg.d_z_out, z_f32_bytes, cudaMemcpyDeviceToHost, wg.stream);
                if (fce == cudaSuccess) fce = cudaStreamSynchronize(wg.stream);
                if (fce != cudaSuccess) {
                  exec_ok = false;
                  exec_err = "GPU " + std::to_string(wg.dev) + " zero-P2P FP32 overflow fallback D2H failed: " +
                             cudaGetErrorString(fce);
                  break;
                }
                if (!acc_pin) acc_pin = wg.h_z_out_pin;
                else sess.cpu_pool.vec_add(acc_pin, wg.h_z_out_pin, z_elems);
              }
              out_f32 = acc_pin;
            }
          }
        } else if (n_active == 1) {
          auto& w0 = sess.gpus[static_cast<size_t>(active_gpus[0])];
          cudaError_t wce = cudaSuccess;
          if (!wait_gpu(w0, &wce)) {
            exec_ok = false;
            exec_err = "GPU " + std::to_string(w0.dev) + " sync failed: " + cudaGetErrorString(wce);
          } else {
            out_f32 = w0.h_z_out_pin;
          }
        } else {
          // Wait lightest GPU first (unless det/exact requires fixed GPU order) and reduce IN-PLACE into its pinned buffer!
          if (!det_reduce && !exact_mode) {
            for (int ii = 1; ii < n_active; ++ii) {
              const int key = active_gpus[ii];
              int jj = ii;
              while (jj > 0 &&
                     gpu_total_cells[static_cast<size_t>(key)] <
                         gpu_total_cells[static_cast<size_t>(active_gpus[jj - 1])]) {
                active_gpus[jj] = active_gpus[jj - 1];
                --jj;
              }
              active_gpus[jj] = key;
            }
          }
          float* acc_pin = nullptr;
          for (int ai = 0; ai < n_active; ++ai) {
            auto& wg = sess.gpus[static_cast<size_t>(active_gpus[ai])];
            cudaError_t wce = cudaSuccess;
            if (!wait_gpu(wg, &wce)) {
              exec_ok = false;
              if (exec_err.empty()) {
                exec_err = "GPU " + std::to_string(wg.dev) + " sync failed: " + cudaGetErrorString(wce);
              }
              continue;
            }
            if (!exec_ok) continue;
            if (!acc_pin) {
              acc_pin = wg.h_z_out_pin;
            } else {
              sess.cpu_pool.vec_add(acc_pin, wg.h_z_out_pin, z_elems);
            }
          }
          out_f32 = acc_pin;
        }

        if (!exec_ok) {
          std::fprintf(stderr, "[m5-aux-worker] ExecReq sync failed on L%d: %s\n", rm.layer, exec_err.c_str());
          std::fflush(stderr);
          M5RaExecRespHdr er{-1, rm.R, rm.d_lat, 0u, rm.seq};
          if (!link.send_frame(M5RaMsgType::ExecResp, &er, sizeof(er), &rerr)) break;
          continue;
        }

        bool want_f16 = (out_f16_direct != nullptr);
        const uint16_t* send_f16_ptr = out_f16_direct;
        if (!want_f16 && req_f16 && !worker_force_fp32 && out_mode == M5WorkerOutMode::CpuFp32) {
          sess.tx_y_f16.resize(z_elems);
          want_f16 = sess.cpu_pool.f32_to_f16_checked(out_f32, sess.tx_y_f16.data(), z_elems);
          send_f16_ptr = sess.tx_y_f16.data();
        }
        const uint32_t worker_us = static_cast<uint32_t>(std::max<int64_t>(
            0, std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - exec_t0)
                   .count()));
        const uint32_t resp_flags = (want_f16 ? kM5RaFlagWantOutFp16 : 0u) | m5_ra_pack_worker_us(worker_us);
        M5RaExecRespHdr rh{0, rm.R, rm.d_lat, resp_flags, rm.seq};
        if (want_f16) {
          const void* ptrs[2] = {&rh, send_f16_ptr};
          const uint64_t lens[2] = {sizeof(rh), z_elems * sizeof(uint16_t)};
          if (!link.send_frame_iov(M5RaMsgType::ExecResp, ptrs, lens, 2, &rerr)) break;
        } else {
          const void* ptrs[2] = {&rh, out_f32};
          const uint64_t lens[2] = {sizeof(rh), z_f32_bytes};
          if (!link.send_frame_iov(M5RaMsgType::ExecResp, ptrs, lens, 2, &rerr)) break;
        }
        ++sess_execs;
        continue;
      }

      std::fprintf(stderr, "[m5-aux-worker] Unexpected msg type %u; closing session\n", hdr.type);
      break;
    }

    sess.clear_vram();
    link.close_client();
    if (cfg.once) break;
  }

  link.close();
  return true;
}

}  // namespace vx::mistral5
