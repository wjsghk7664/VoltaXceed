#pragma once
// Internal implementation header for Mistral 5 Volta sm_70 engine (shared across modular engine_*.cu TUs).
// Mistral 5 / NemoChonk Volta sm_70 execution engine (multi-GPU TP+EP, S3 VRAM/RAM routed expert offload,
// fast chunked WY GDP + FlashAttention NoPE MQA + DSA topk=2048 prefill, and native mistral5_mtp depth=3).
#include "mistral5/vtq_mod/mistral5_engine.h"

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
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__AVX2__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "gguf/gguf.h"
#include "kern/kcommon.cuh"
#include "mistral5/mistral5_collective_plan.h"
#include "mistral5/mistral5_wave6_helpers.h"
#include "mistral5/mistral5_cpu_moe.h"
#include "mistral5/mistral5_env.h"
#include "mistral5/mistral5_ep_aux.h"
#include "mistral5/vtq_mod/mistral5_kernels.cuh"
#include "mistral5/vtq_mod/mistral5_pp_plan.h"
#include "mistral5/vtq_mod/mistral5_pp_remote.h"
#include "mistral5/mistral5_remote_aux.h"
#include "mistral5/mistral5_spec_plan.h"
#include "mistral5/mistral5_topk_sampler.h"
#include "model/qwen4exp.h"
#include "multi/exec_topology.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/vtq.h"
#include "spec/dflash2_bridge.h"
#include "tier/ple_budget.h"

namespace vx::mistral5::vtq_mod {
namespace detail {

constexpr int kMaxWorld = 8;
constexpr int kMaxVerifyChainMtp = 4;
constexpr int kMaxVerifyChainAdaptiveMtp = kM5AdaptiveMtpMaxVerifyChain;  // 7 (1 root + up to 6 drafts)
constexpr int kMaxVerifyChainD2 = 16;

inline double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// RAII parallel slice helper: guarantees every spawned worker thread is joined on normal exit
// or exception, and if thread creation fails with std::system_error (e.g. tight PID ulimit),
// executes remaining slices inline on the calling thread instead of calling std::terminate().
template <typename Fn>
void run_parallel_slices(int nt, Fn&& slice_fn) {
  if (nt <= 1) {
    slice_fn(0, 1);
    return;
  }
  struct ThreadGroup {
    std::vector<std::thread> ths;
    explicit ThreadGroup(size_t cap) { ths.reserve(cap); }
    ~ThreadGroup() {
      for (auto& th : ths) {
        if (th.joinable()) th.join();
      }
    }
  } tg(static_cast<size_t>(nt - 1));
  std::exception_ptr first_exc;
  std::mutex exc_mu;
  int next_inline = nt;
  for (int t = 1; t < nt; ++t) {
    try {
      tg.ths.emplace_back([&, t, nt]() {
        try {
          slice_fn(t, nt);
        } catch (...) {
          std::lock_guard<std::mutex> lk(exc_mu);
          if (!first_exc) first_exc = std::current_exception();
        }
      });
    } catch (const std::system_error&) {
      next_inline = t;
      break;
    }
  }
  try {
    slice_fn(0, nt);
    for (int t = next_inline; t < nt; ++t) {
      slice_fn(t, nt);
    }
  } catch (...) {
    std::lock_guard<std::mutex> lk(exc_mu);
    if (!first_exc) first_exc = std::current_exception();
  }
  for (auto& th : tg.ths) {
    if (th.joinable()) th.join();
  }
  tg.ths.clear();
  if (first_exc) std::rethrow_exception(first_exc);
}

inline float host_sigmoid(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

// Detects active translating Linux host IOMMU (AMD-Vi / Intel VT-d) without passthrough (`iommu=pt` / `*_iommu=off`).
// On strict-IOMMU hosts, direct PCIe BAR1 peer writes can trigger IO_PAGE_FAULT driver hangs while native NVLink
// and mapped host-RAM (`ll8=host`) remain 100% safe.
inline bool host_iommu_strict_pcie() {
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

inline int detect_cuda_gpu_numa_node(int dev) {
#if defined(__linux__)
  char bdf[64] = {};
  if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  std::string s(bdf);
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  std::ifstream f("/sys/bus/pci/devices/" + s + "/numa_node");
  int node = -1;
  if (f >> node && node >= 0) return node;
  return -1;
#else
  (void)dev;
  return -1;
#endif
}

inline const gguf::TensorInfo* find_role(const gguf::ModelFiles& mf, const std::string& prefix,
                                  const std::string& role, bool required = true) {
  if (const auto* t = mf.tensor(prefix + role + ".weight")) return t;
  if (const auto* t = mf.tensor(prefix + role)) return t;
  if (required) fail("mistral5: missing required tensor '{}{}'", prefix, role);
  return nullptr;
}

inline const gguf::TensorInfo* find_role_any(const gguf::ModelFiles& mf, const std::string& prefix,
                                      std::initializer_list<const char*> roles, bool required = true) {
  for (const char* r : roles) {
    if (const auto* t = find_role(mf, prefix, r, false)) return t;
  }
  if (required) {
    std::string first = roles.size() ? std::string(*roles.begin()) : "";
    fail("mistral5: missing required tensor '{}{}'", prefix, first);
  }
  return nullptr;
}

inline bool is_supported_linear_ggml_type(uint32_t type) {
  return type == static_cast<uint32_t>(GgmlType::F32) ||
         type == static_cast<uint32_t>(GgmlType::F16) ||
         type == static_cast<uint32_t>(GgmlType::BF16) ||
         type == static_cast<uint32_t>(GgmlType::Q8_0);
}

inline void require_linear_type(const gguf::TensorInfo* t, const char* what) {
  if (!t) fail("mistral5: null tensor pointer for {}", what);
  if (!is_supported_linear_ggml_type(t->type)) {
    fail("mistral5: unsupported linear weight type {} ({}) for tensor '{}' ({}); supported: F32, F16, BF16, Q8_0",
         ggml_type_name(t->type), t->type, t->name, what);
  }
}

inline uint64_t row_bytes_checked(uint32_t type, int cols, const char* what) {
  const auto rb = ggml_tensor_bytes(type, static_cast<uint64_t>(cols));
  if (!rb || *rb == 0) {
    fail("mistral5: unsupported type {} or unaligned cols {} for {}", ggml_type_name(type), cols, what);
  }
  return *rb;
}

inline std::vector<float> dequant_tensor_f32_host(const gguf::ModelFiles& mf, const gguf::TensorInfo* t) {
  if (!t) return {};
  if (t->type != static_cast<uint32_t>(GgmlType::F32) && !quant::dequant_supported(t->type)) {
    fail("mistral5: unsupported tensor type {} ({}) for '{}'", ggml_type_name(t->type), t->type, t->name);
  }
  const auto need_b = ggml_tensor_bytes(t->type, t->n_elems);
  if (!need_b || *need_b > t->nbytes) {
    fail("mistral5: tensor '{}' byte size {} invalid for {} elems of type {}",
         t->name, t->nbytes, t->n_elems, ggml_type_name(t->type));
  }
  const uint8_t* src = mf.tensor_data(*t);
  std::vector<float> out(static_cast<size_t>(t->n_elems), 0.0f);
  if (t->type == static_cast<uint32_t>(GgmlType::F32)) {
    std::memcpy(out.data(), src, out.size() * sizeof(float));
  } else {
    quant::dequant_row(t->type, src, out.data(), static_cast<int64_t>(t->n_elems));
  }
  return out;
}

inline bool is_gguf_vtq_w_dn_neuron_major(const gguf::ModelFiles& mf) {
  const auto* kv = mf.kv(kM5VtqWDnLayoutKey);
  return kv && kv->type == gguf::ValueType::STRING && m5_is_vtq_w_dn_neuron_major(kv->s.c_str());
}

struct DevMatrix {
  void* ptr = nullptr;
  uint32_t type = 0;
  int rows = 0;
  int cols = 0;
  size_t bytes = 0;
  int lora_slot = -1;
};

inline void free_dev(void*& p) {
  if (p) {
    cudaFree(p);
    p = nullptr;
  }
}

inline void free_dev_mat(DevMatrix& m) {
  free_dev(m.ptr);
  m = {};
}

// Parallel host Q8_0 -> 32B-aligned Row-Planar Q8S repack (0 B extra VRAM, bit-exact weights!).
// Supports ANY cols % 128 == 0:
//   [0 .. cols)              : contiguous int8_t qs[cols]
//   [cols .. cols + cols/16) : contiguous uint16_t d[cols / 32]
// For cols % 512 == 0 (D=1536, 3072, 5632, 11264), both qs and d start on 32-byte L2 cache sector boundaries!
inline void pack_q8_0_to_q8s(const uint8_t* src, uint8_t* dst, int rows, int cols, int n_threads) {
  const size_t row_bytes = m5_q8s_row_bytes(cols);
  auto worker = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const uint8_t* srow = src + static_cast<size_t>(r) * row_bytes;
      uint8_t* drow = dst + static_cast<size_t>(r) * row_bytes;
      m5_pack_q8_0_to_q8s_planar_row(srow, drow, cols);
    }
  };
  if (rows >= 256 && n_threads > 1) {
    const int nt = std::min(n_threads, rows / 64);
    run_parallel_slices(nt, [&](int t, int n) {
      worker((t * rows) / n, ((t + 1) * rows) / n);
    });
  } else {
    worker(0, rows);
  }
}

inline uint16_t host_f32_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - e);
    uint32_t res = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t res = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return static_cast<uint16_t>(sign | res);
}

inline DevMatrix upload_row_slice(const gguf::ModelFiles& mf, const gguf::TensorInfo* t,
                           int r0, int nr, int cols, const char* what, int n_threads = 4,
                           bool convert_f32_to_f16 = false) {
  require_linear_type(t, what);
  if ((cols & 3) != 0) {
    fail("mistral5: linear weight '{}' ({}) cols={} must be divisible by 4", t->name, what, cols);
  }
  DevMatrix m;
  m.type = t->type;
  m.rows = nr;
  m.cols = cols;
  const uint64_t rb = row_bytes_checked(t->type, cols, what);
  if (r0 < 0 || nr <= 0 || static_cast<uint64_t>(r0 + nr) * rb > t->nbytes) {
    fail("mistral5: tensor '{}' ({}) byte size {} too small for rows [{}..{}) x cols {}",
         t->name, what, t->nbytes, r0, r0 + nr, cols);
  }
  m.bytes = static_cast<size_t>(nr) * static_cast<size_t>(rb);
  const uint8_t* src = mf.tensor_data(*t) + static_cast<size_t>(r0) * static_cast<size_t>(rb);
  std::vector<uint8_t> tmp;
  std::vector<uint16_t> f16_tmp;
  const void* h_src = src;
  uint32_t dev_type = t->type;
  if (t->type == static_cast<uint32_t>(GgmlType::Q8_0) && (cols & 127) == 0) {
    tmp.resize(m.bytes);
    pack_q8_0_to_q8s(src, tmp.data(), nr, cols, n_threads);
    h_src = tmp.data();
    dev_type = kern::kM5TypeQ8S;
  } else if (convert_f32_to_f16 && t->type == static_cast<uint32_t>(GgmlType::F32)) {
    const size_t n_elem = static_cast<size_t>(nr) * static_cast<size_t>(cols);
    f16_tmp.resize(n_elem);
    const float* fsrc = reinterpret_cast<const float*>(src);
    for (size_t i = 0; i < n_elem; ++i) f16_tmp[i] = host_f32_to_f16(fsrc[i]);
    m.bytes = n_elem * sizeof(uint16_t);
    h_src = f16_tmp.data();
    dev_type = static_cast<uint32_t>(GgmlType::F16);
  }
  VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
  try {
    VX_CK(cudaMemcpy(m.ptr, h_src, m.bytes, cudaMemcpyHostToDevice));
  } catch (...) {
    free_dev(m.ptr);
    throw;
  }
  m.type = dev_type;
  return m;
}

inline DevMatrix upload_col_slice(const gguf::ModelFiles& mf, const gguf::TensorInfo* t,
                           int c0, int nc, int total_cols, int rows, const char* what, int n_threads = 4) {
  require_linear_type(t, what);
  if ((nc & 3) != 0) {
    fail("mistral5: linear weight '{}' ({}) slice cols={} must be divisible by 4", t->name, what, nc);
  }
  DevMatrix m;
  m.type = t->type;
  m.rows = rows;
  m.cols = nc;
  const uint64_t full_rb = row_bytes_checked(t->type, total_cols, what);
  const uint64_t off_b = (c0 > 0) ? row_bytes_checked(t->type, c0, what) : 0ULL;
  const uint64_t slice_rb = row_bytes_checked(t->type, nc, what);
  if (c0 < 0 || nc <= 0 || rows <= 0 || c0 + nc > total_cols ||
      static_cast<uint64_t>(rows) * full_rb > t->nbytes) {
    fail("mistral5: tensor '{}' ({}) byte size {} too small for {} rows x cols [{}..{}) of {}",
         t->name, what, t->nbytes, rows, c0, c0 + nc, total_cols);
  }
  m.bytes = static_cast<size_t>(rows) * static_cast<size_t>(slice_rb);
  const uint8_t* src = mf.tensor_data(*t);
  std::vector<uint8_t> tmp(m.bytes);
  for (int r = 0; r < rows; ++r) {
    std::memcpy(tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(slice_rb),
                src + static_cast<size_t>(r) * static_cast<size_t>(full_rb) + static_cast<size_t>(off_b),
                static_cast<size_t>(slice_rb));
  }
  std::vector<uint8_t> q8s;
  const void* h_src = tmp.data();
  uint32_t dev_type = t->type;
  if (t->type == static_cast<uint32_t>(GgmlType::Q8_0) && (nc & 127) == 0) {
    q8s.resize(m.bytes);
    pack_q8_0_to_q8s(tmp.data(), q8s.data(), rows, nc, n_threads);
    h_src = q8s.data();
    dev_type = kern::kM5TypeQ8S;
  }
  VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
  try {
    VX_CK(cudaMemcpy(m.ptr, h_src, m.bytes, cudaMemcpyHostToDevice));
  } catch (...) {
    free_dev(m.ptr);
    throw;
  }
  m.type = dev_type;
  return m;
}

inline float* upload_f32_slice(const std::vector<float>& vec, int off, int count) {
  if (off < 0 || count <= 0 || static_cast<size_t>(off) + static_cast<size_t>(count) > vec.size()) {
    fail("mistral5: f32 slice [{}..{}) out of bounds for vector of size {}", off, off + count, vec.size());
  }
  float* d = nullptr;
  VX_CK_ALLOC(cudaMalloc(&d, static_cast<size_t>(count) * sizeof(float)));
  try {
    VX_CK(cudaMemcpy(d, vec.data() + off, static_cast<size_t>(count) * sizeof(float), cudaMemcpyHostToDevice));
  } catch (...) {
    free_dev(reinterpret_cast<void*&>(d));
    throw;
  }
  return d;
}

inline float* upload_f32_tensor(const gguf::ModelFiles& mf, const gguf::TensorInfo* t, int off = 0, int count = -1) {
  const auto v = dequant_tensor_f32_host(mf, t);
  if (count < 0) count = static_cast<int>(v.size()) - off;
  if (off < 0 || count <= 0 || static_cast<size_t>(off) + static_cast<size_t>(count) > v.size()) {
    fail("mistral5: tensor '{}' has {} elements, cannot slice [{}..{})",
         t ? t->name : std::string("<null>"), v.size(), off, off + count);
  }
  return upload_f32_slice(v, off, count);
}

struct WideResWeights {
  float read_w[3] = {1.0f, 1.0f, 1.0f};
  float write_w[3] = {1.0f, 1.0f, 1.0f};
  float ret_w[3] = {1.0f, 1.0f, 1.0f};
};

inline WideResWeights precompute_wide_res(const gguf::ModelFiles& mf, const std::string& prefix,
                                   const std::string& base, float max_forget) {
  WideResWeights w;
  const auto r_raw = dequant_tensor_f32_host(mf, find_role(mf, prefix, base + "_wide_res_read"));
  const auto w_raw = dequant_tensor_f32_host(mf, find_role(mf, prefix, base + "_wide_res_write"));
  const auto ret_raw = dequant_tensor_f32_host(mf, find_role(mf, prefix, base + "_wide_res_retention"));
  if (r_raw.size() < 3 || w_raw.size() < 3 || ret_raw.size() < 3) {
    fail("mistral5: wide_res tensors '{}{}_wide_res_*' must have at least 3 elements (got {}, {}, {})",
         prefix, base, r_raw.size(), w_raw.size(), ret_raw.size());
  }
  for (int s = 0; s < 3; ++s) {
    w.read_w[s] = host_sigmoid(r_raw[static_cast<size_t>(s)]);
    w.write_w[s] = 2.0f * host_sigmoid(w_raw[static_cast<size_t>(s)]);
    w.ret_w[s] = 1.0f - max_forget * host_sigmoid(-ret_raw[static_cast<size_t>(s)]);
  }
  return w;
}

// Per-layer routed expert weights on one rank (EP slice [e0, e1)).
struct MoeLayerWeights {
  static constexpr uint64_t kNoOff = ~uint64_t{0};

  struct DynSizeClass {
    int max_ff = 0;
    size_t slot_up_bytes = 0;
    size_t slot_dn_bytes = 0;
    size_t up_base_off = 0;
    size_t dn_base_off = 0;
    int n_slots = 0;
    std::vector<int32_t> slot_exp;  // [n_slots]: local expert id in each slot (-1 while promotion overwrites)
  };

  bool shortcut_moe = true;  // false for Flash-422B MTP when ffn_shortcut_norm is absent or KV=false
  bool route_tp_sharded = false;  // Wave 6A Rank #3: gate_inp & routed_down row-sharded across s_world (-404 MB/GPU!)
  int e_rt0 = 0, e_rt_l = 0;
  int dlat_rt0 = 0, dlat_rt_l = 0;
  float* ffn_norm = nullptr;
  float* sc_norm = nullptr;
  DevMatrix gate_inp;     // [512, D] F32/F16
  float* exp_bias = nullptr;  // [512] F32
  DevMatrix routed_down;  // [D_lat, D] Q8_0
  float* routed_norm = nullptr;  // [D_lat] F32
  DevMatrix routed_up;    // [D, D_lat] Q8_0
  DevMatrix sh_up;        // [SF_l, D] Q8_0
  DevMatrix sh_down;      // [D, SF_l] Q8_0

  int vtype_up = 0;
  int vtype_down = 0;
  bool w_dn_neuron_major = false;  // Wave 6C-2: W_dn stored as canonical Neuron-Major [F_exp, D_lat/128]
  bool is_ragged = false;
  bool all_live_resident = false;
  bool has_remote = false;
  int layer_max_ff = 0;
  size_t up_row_bytes = 0;
  size_t dn_blk_bytes = 0;
  size_t up_exp_bytes = 0;        // max expert up bytes in this layer (layer_max_ff * up_row_bytes)
  size_t down_exp_bytes = 0;      // max expert down bytes in this layer ((layer_max_ff >> 7) * dn_blk_bytes)
  int e0 = 0;
  int E_l = 0;
  int n_res = 0;                  // uniform VRAM slot count (or total static+dyn VRAM slots when is_ragged)
  std::vector<int32_t> exp_ff_all;     // [E]: per-expert ff (multiple of 128, or 0 for dead experts)
  std::vector<uint64_t> gguf_up_off;   // [E+1]: exact byte prefix sums in GGUF ffn_up_exps
  std::vector<uint64_t> gguf_dn_off;   // [E+1]: exact byte prefix sums in GGUF ffn_down_exps
  std::vector<float> exp_prior_pop;    // [E]: prior popularity (sigmoid(exp_bias) or 1.0f) for waterfill packing
  std::vector<uint64_t> h_up_off;      // [E_l+1]: compact byte prefix sums in h_up_raw (when is_ragged && offloaded)
  std::vector<uint64_t> h_dn_off;      // [E_l+1]: compact byte prefix sums in h_down_raw (when is_ragged && offloaded)
  std::vector<uint64_t> static_up_off; // [E_l]: compact offset in d_up_slab (kNoOff if not statically resident)
  std::vector<uint64_t> static_dn_off; // [E_l]: compact offset in d_down_slab (kNoOff if not statically resident)
  std::vector<DynSizeClass> dyn_classes; // size-class dynamic S3 cache buckets (when is_ragged && offloaded)
  std::vector<int8_t> exp_dyn_class;   // [E_l]: dynamic class idx (-1 if static/dead/unbucketed)
  uint8_t* d_up_slab = nullptr;
  uint8_t* d_down_slab = nullptr;
  uint8_t* d_dyn_up_slab = nullptr;
  uint8_t* d_dyn_dn_slab = nullptr;
  int32_t* d_exp_ff_loc = nullptr;     // [E_l]: device table for GPU-side ragged bucketing (100%-resident / static 2-server)
  uint64_t* d_vram_up_off = nullptr;   // [E_l]: device offset table into d_up_slab (kNoOff for dead)
  uint64_t* d_vram_dn_off = nullptr;   // [E_l]: device offset table into d_down_slab (kNoOff for dead)
  uint64_t* d_static_up_ptr = nullptr; // [E_l]: direct static device pointer table (0 = dead/remote, 2-server All-VRAM GPU bucketing)
  uint64_t* d_static_dn_ptr = nullptr; // [E_l]: direct static device pointer table (0 = dead/remote, 2-server All-VRAM GPU bucketing)
  uint8_t* h_up_raw = nullptr;     // NUMA-interleaved canonical VTQ in host RAM (when offloaded)
  uint8_t* h_down_raw = nullptr;   // NUMA-interleaved canonical VTQ in host RAM (when offloaded)
  size_t h_up_raw_bytes = 0;
  size_t h_down_raw_bytes = 0;
  int8_t host_numa_node = -1;
  std::vector<int32_t> vram_slot;     // [E_l]: -1 if RAM-only (or static in ragged mode), [0..n_slots) if in dyn cache
  std::vector<int32_t> slot_exp;      // [n_res]: local expert id in uniform VRAM slab (-1 while promotion overwrites)
  std::vector<uint32_t> exp_hits;     // [E_l]: LFU access frequency (aged periodically)
  std::vector<uint64_t> exp_last_used;  // [E_l]: LRU timestamp
  std::vector<uint8_t> remote_exp;      // [E_l]: 1 if owned by 40GbE RemoteAux worker
  std::vector<int8_t> exp_numa;         // [E_l]: OS NUMA node owning host_up_raw/host_down_raw (-1 = interleaved)
  uint64_t cache_tick = 0;
  inline int exp_numa_loc(int le) const {
    return (le >= 0 && static_cast<size_t>(le) < exp_numa.size()) ? static_cast<int>(exp_numa[static_cast<size_t>(le)]) : static_cast<int>(host_numa_node);
  }

  bool is_all_resident() const { return all_live_resident; }
  bool has_gpu_static_table() const {
    return all_live_resident ||
           (d_static_up_ptr != nullptr && d_static_dn_ptr != nullptr && d_exp_ff_loc != nullptr);
  }
  bool is_remote(int le) const {
    return has_remote && le >= 0 && static_cast<size_t>(le) < remote_exp.size() &&
           remote_exp[static_cast<size_t>(le)] != 0u;
  }

  int exp_ff_loc(int le) const {
    if (le < 0 || le >= E_l) return 0;
    const size_t ge = static_cast<size_t>(e0 + le);
    return (ge < exp_ff_all.size()) ? exp_ff_all[ge] : layer_max_ff;
  }
  size_t exp_up_bytes_loc(int le) const {
    if (!is_ragged) return up_exp_bytes;
    return static_cast<size_t>(exp_ff_loc(le)) * up_row_bytes;
  }
  size_t exp_dn_bytes_loc(int le) const {
    if (!is_ragged) return down_exp_bytes;
    return static_cast<size_t>(exp_ff_loc(le) >> 7) * dn_blk_bytes;
  }
  size_t exp_pair_bytes_loc(int le) const { return exp_up_bytes_loc(le) + exp_dn_bytes_loc(le); }

  bool is_static_resident(int le) const {
    if (le < 0 || le >= E_l) return false;
    if (!is_ragged) return all_live_resident;
    return static_cast<size_t>(le) < static_up_off.size() && static_up_off[static_cast<size_t>(le)] != kNoOff;
  }

  uint8_t* dyn_slot_up(int cls, int slot) const {
    if (!d_dyn_up_slab || cls < 0 || static_cast<size_t>(cls) >= dyn_classes.size() || slot < 0) return nullptr;
    const auto& dc = dyn_classes[static_cast<size_t>(cls)];
    if (slot >= dc.n_slots) return nullptr;
    return d_dyn_up_slab + dc.up_base_off + static_cast<size_t>(slot) * dc.slot_up_bytes;
  }
  uint8_t* dyn_slot_dn(int cls, int slot) const {
    if (!d_dyn_dn_slab || cls < 0 || static_cast<size_t>(cls) >= dyn_classes.size() || slot < 0) return nullptr;
    const auto& dc = dyn_classes[static_cast<size_t>(cls)];
    if (slot >= dc.n_slots) return nullptr;
    return d_dyn_dn_slab + dc.dn_base_off + static_cast<size_t>(slot) * dc.slot_dn_bytes;
  }

  const uint8_t* dev_up(int le) const {
    if (le < 0 || le >= E_l) return nullptr;
    if (is_ragged) {
      if (d_up_slab && static_cast<size_t>(le) < static_up_off.size() &&
          static_up_off[static_cast<size_t>(le)] != kNoOff) {
        return d_up_slab + static_up_off[static_cast<size_t>(le)];
      }
      if (!vram_slot.empty() && static_cast<size_t>(le) < exp_dyn_class.size()) {
        const int slot = vram_slot[static_cast<size_t>(le)];
        const int cls = static_cast<int>(exp_dyn_class[static_cast<size_t>(le)]);
        if (slot >= 0 && cls >= 0) return dyn_slot_up(cls, slot);
      }
      return nullptr;
    }
    if (!d_up_slab) return nullptr;
    const int slot = vram_slot.empty() ? (le < n_res ? le : -1) : vram_slot[static_cast<size_t>(le)];
    return (slot >= 0) ? (d_up_slab + static_cast<size_t>(slot) * up_exp_bytes) : nullptr;
  }
  const uint8_t* dev_down(int le) const {
    if (le < 0 || le >= E_l) return nullptr;
    if (is_ragged) {
      if (d_down_slab && static_cast<size_t>(le) < static_dn_off.size() &&
          static_dn_off[static_cast<size_t>(le)] != kNoOff) {
        return d_down_slab + static_dn_off[static_cast<size_t>(le)];
      }
      if (!vram_slot.empty() && static_cast<size_t>(le) < exp_dyn_class.size()) {
        const int slot = vram_slot[static_cast<size_t>(le)];
        const int cls = static_cast<int>(exp_dyn_class[static_cast<size_t>(le)]);
        if (slot >= 0 && cls >= 0) return dyn_slot_dn(cls, slot);
      }
      return nullptr;
    }
    if (!d_down_slab) return nullptr;
    const int slot = vram_slot.empty() ? (le < n_res ? le : -1) : vram_slot[static_cast<size_t>(le)];
    return (slot >= 0) ? (d_down_slab + static_cast<size_t>(slot) * down_exp_bytes) : nullptr;
  }
  const uint8_t* host_up_raw(int le) const {
    if (!h_up_raw || le < 0 || le >= E_l) return nullptr;
    if (is_ragged && static_cast<size_t>(le) < h_up_off.size()) {
      return h_up_raw + h_up_off[static_cast<size_t>(le)];
    }
    return h_up_raw + static_cast<size_t>(le) * up_exp_bytes;
  }
  const uint8_t* host_down_raw(int le) const {
    if (!h_down_raw || le < 0 || le >= E_l) return nullptr;
    if (is_ragged && static_cast<size_t>(le) < h_dn_off.size()) {
      return h_down_raw + h_dn_off[static_cast<size_t>(le)];
    }
    return h_down_raw + static_cast<size_t>(le) * down_exp_bytes;
  }
};

struct MqaLayerWeights {
  float* attn_norm = nullptr;
  bool qkv_fused = false;       // true => qkv_w packs [attn_k (256), attn_v (256), (idx_k if qkv_idx_fused), attn_q (Q_l*256)]
  bool qkv_idx_fused = false;   // true => idx_k (idx_D) is packed inside qkv_w right after attn_v
  DevMatrix qkv_w;
  DevMatrix attn_q;       // [Q_l * 256, D] (empty if qkv_fused)
  DevMatrix attn_k;       // [256, D] (empty if qkv_fused)
  DevMatrix attn_v;       // [256, D] (empty if qkv_fused)
  DevMatrix attn_output;  // [D, Q_l * 256]
  DevMatrix idx_q_b;      // [512, D]
  DevMatrix idx_k;        // [128, D] (empty if qkv_idx_fused)
  DevMatrix idx_proj;     // [4, D]
  float* idx_q_norm_w = nullptr;
  float* idx_q_norm_b = nullptr;
  float* idx_k_norm_w = nullptr;
  float* idx_k_norm_b = nullptr;
  // Per-component LoRA slots (used regardless of QKV/idx_k fusion)
  int lora_q = -1;
  int lora_k = -1;
  int lora_v = -1;
  int lora_idx_k = -1;
};

struct GdpLayerWeights {
  float* attn_norm = nullptr;
  bool qkv_fused = false;
  bool qkv_gate_fused = false;  // true => qkv_w packs [q, k, v, attn_gate] = H_l * 768 rows
  bool qkv_ab_fused = false;    // true => qkv_w packs [q, k, v, attn_gate, ssm_alpha, ssm_beta] = H_l * 772 rows
  DevMatrix qkv_w;        // [H_l * 772, D] when qkv_ab_fused, [H_l * 768, D] when qkv_gate_fused, or [H_l * 704, D] when qkv_fused
  DevMatrix attn_q;       // fallback if mixed types
  DevMatrix attn_k;
  DevMatrix attn_v;
  DevMatrix attn_gate;    // [H_l * 64, D] (empty if qkv_gate_fused)
  DevMatrix ssm_out;      // [D, H_l * 64]
  bool ab_fused = false;  // true => ab_w packs [ssm_alpha, ssm_beta] = H_l * 4 rows
  DevMatrix ab_w;         // [H_l * 4, D] when ab_fused
  DevMatrix ssm_alpha;    // [H_l, D] (empty if ab_fused)
  DevMatrix ssm_beta;     // [H_l * 3, D] (empty if ab_fused)
  float* conv_w = nullptr;    // [H_l * 704, 4] F32
  float* ssm_a = nullptr;     // [H_l] F32
  float* dt_bias = nullptr;   // [H_l] F32
  float* ssm_norm = nullptr;  // [H_l * 64] F32
  // Per-component LoRA slots (used regardless of QKV/gate or alpha/beta fusion)
  int lora_q = -1;
  int lora_k = -1;
  int lora_v = -1;
  int lora_gate = -1;
  int lora_alpha = -1;
  int lora_beta = -1;
};

struct DenseFfnWeights {
  float* ffn_norm = nullptr;
  DevMatrix ffn_up;    // [F_l, D]
  DevMatrix ffn_down;  // [D, F_l]
};

struct LayerWeights {
  bool is_gdp = false;
  int mixer_idx = -1;  // index into gdp_layers or kv_layers
  model::FfnKind ffn_kind = model::FfnKind::None;
  WideResWeights attn_wr;
  WideResWeights ffn_wr;
  float sc_read_w[3] = {1.0f, 1.0f, 1.0f};
  GdpLayerWeights gdp;
  MqaLayerWeights mqa;
  DenseFfnWeights dense;
  MoeLayerWeights moe;
};

struct MtpWeights {
  bool loaded = false;
  bool shortcut_moe = true;  // false when mistral5_mtp.shortcut_moe=false or ffn_shortcut_norm is absent
  bool proj_tp_sharded = false;  // Wave 6A Rank #2: proj [D, 2*D/s_world] col-sharded (-50.5 MB/GPU!)
  int proj_c0 = 0;
  int proj_nc = 0;
  float* norm_e = nullptr;
  float* norm_h = nullptr;
  DevMatrix proj;      // [D, 2*D] or [D, 2*D/s_world] when proj_tp_sharded
  MqaLayerWeights mqa;
  MoeLayerWeights moe;
  float* final_norm = nullptr;
};

inline KvRamPolicy resolve_m5_kv_ram_policy(const Mistral5Config& cfg) noexcept {
  if (cfg.kv_ram_policy != KvRamPolicy::Unset) return cfg.kv_ram_policy;
  if (cfg.kv_ram_gb == 0.0) return KvRamPolicy::ForceOff;
  if (cfg.kv_ram_gb > 0.0) return KvRamPolicy::ForceOn;
  if (cfg.kv_ram) return KvRamPolicy::ForceOn;
  return KvRamPolicy::Auto;
}

// Per-rank Paged Hybrid VRAM + Zero-Copy Mapped Pinned RAM KV Page Pool (page = 64 tokens).
// Shared by trunk MQA layers (n_mqa_local) and optional MTP MQA layer (1) on the same rank so both
// share one compact [max_requests, max_pages] block table with CUDA-Graph-safe fixed device address `d_bt`.
// Physical page ID layout:
//   - If n_vram_pages > 0:
//       [0 .. n_vram_pages - 2]                        : usable VRAM pages
//       n_vram_pages - 1                               : reserved VRAM sink_page (unmapped entries point here)
//       [n_vram_pages .. n_vram_pages + n_ram_pages-1] : usable mapped pinned host RAM pages
//   - If n_vram_pages == 0 (pure all-RAM mode, 0 B VRAM KV):
//       0                                              : reserved RAM sink_page
//       [1 .. n_ram_pages - 1]                         : usable mapped pinned host RAM pages
struct M5KvPagePool {
  struct DirtyRange {
    int32_t lo = std::numeric_limits<int32_t>::max();
    int32_t hi = 0;
  };

  bool enabled = false;
  int32_t max_requests = 0;
  int32_t max_pages = 0;
  int32_t n_vram_pages = 0;
  int32_t n_ram_pages = 0;
  int32_t usable_vram_pages = 0;
  int32_t usable_ram_pages = 0;
  int32_t ram_page_base = 0;
  int32_t sink_page = 0;
  bool idx_in_vram = true;
  int32_t n_idx_vram_pages = 0;

  std::vector<int32_t> free_vram_pages;
  std::vector<int32_t> free_ram_pages;
  std::vector<std::vector<int32_t>> slot_pages;  // [max_requests][max_pages], -1 = unmapped
  std::vector<DirtyRange> slot_dirty;            // [max_requests] pending [lo, hi) H2D block-table sync
  int32_t* h_bt = nullptr;                       // pinned [max_requests * max_pages]
  int32_t* d_bt = nullptr;                       // device [max_requests * max_pages]

  void init(int32_t max_req, int32_t max_ctx, int32_t alloc_vram_pg, int32_t alloc_ram_pg,
            bool idx_vram, int32_t* pinned_bt, int32_t* dev_bt) {
    enabled = true;
    max_requests = max_req;
    max_pages = (max_ctx + kern::kM5KvPage - 1) >> kern::kM5KvPageShift;
    n_vram_pages = alloc_vram_pg;
    n_ram_pages = alloc_ram_pg;
    ram_page_base = alloc_vram_pg;
    free_vram_pages.clear();
    free_ram_pages.clear();
    if (alloc_vram_pg > 0) {
      sink_page = alloc_vram_pg - 1;
      usable_vram_pages = alloc_vram_pg - 1;
      usable_ram_pages = alloc_ram_pg;
      free_vram_pages.reserve(static_cast<size_t>(usable_vram_pages));
      for (int32_t p = usable_vram_pages - 1; p >= 0; --p) free_vram_pages.push_back(p);
      free_ram_pages.reserve(static_cast<size_t>(usable_ram_pages));
      for (int32_t p = alloc_vram_pg + alloc_ram_pg - 1; p >= alloc_vram_pg; --p) free_ram_pages.push_back(p);
    } else {
      sink_page = 0;
      usable_vram_pages = 0;
      usable_ram_pages = std::max<int32_t>(0, alloc_ram_pg - 1);
      free_ram_pages.reserve(static_cast<size_t>(usable_ram_pages));
      for (int32_t p = alloc_ram_pg - 1; p >= 1; --p) free_ram_pages.push_back(p);
    }
    idx_in_vram = idx_vram && (alloc_vram_pg > 0);
    n_idx_vram_pages = idx_in_vram ? (alloc_vram_pg + alloc_ram_pg) : alloc_vram_pg;
    slot_pages.assign(static_cast<size_t>(max_req),
                      std::vector<int32_t>(static_cast<size_t>(max_pages), -1));
    slot_dirty.assign(static_cast<size_t>(max_req), DirtyRange{});
    h_bt = pinned_bt;
    d_bt = dev_bt;
    const size_t total_entries = static_cast<size_t>(max_req) * static_cast<size_t>(max_pages);
    if (h_bt) {
      for (size_t i = 0; i < total_entries; ++i) h_bt[i] = sink_page;
    }
  }

  int32_t total_usable_pages() const noexcept { return usable_vram_pages + usable_ram_pages; }
  int32_t free_page_count() const noexcept {
    return static_cast<int32_t>(free_vram_pages.size() + free_ram_pages.size());
  }

  int32_t pages_needed(int32_t slot, int32_t end_pos) const noexcept {
    if (!enabled || end_pos <= 0 || slot < 0 || slot >= max_requests) return 0;
    const int32_t need_pg = std::min(max_pages, (end_pos + kern::kM5KvPage - 1) >> kern::kM5KvPageShift);
    const auto& sp = slot_pages[static_cast<size_t>(slot)];
    int32_t missing = 0;
    for (int32_t lp = 0; lp < need_pg; ++lp) {
      if (sp[static_cast<size_t>(lp)] < 0) ++missing;
    }
    return missing;
  }

  bool has_mapped_pages(int32_t slot, int32_t from_page = 0) const noexcept {
    if (!enabled || slot < 0 || slot >= max_requests) return false;
    const auto& sp = slot_pages[static_cast<size_t>(slot)];
    const int32_t start = std::max<int32_t>(0, from_page);
    for (int32_t lp = start; lp < max_pages; ++lp) {
      if (sp[static_cast<size_t>(lp)] >= 0) return true;
    }
    return false;
  }

  bool has_dirty(int32_t slot) const noexcept {
    if (!enabled || slot < 0 || slot >= max_requests) return false;
    const auto& dr = slot_dirty[static_cast<size_t>(slot)];
    return dr.lo < dr.hi;
  }

  int32_t alloc_page() noexcept {
    if (!free_vram_pages.empty()) {
      const int32_t p = free_vram_pages.back();
      free_vram_pages.pop_back();
      return p;
    }
    if (!free_ram_pages.empty()) {
      const int32_t p = free_ram_pages.back();
      free_ram_pages.pop_back();
      return p;
    }
    return -1;
  }

  void free_page(int32_t phys) {
    if (phys < 0 || phys == sink_page) return;
    if (phys < ram_page_base) {
      free_vram_pages.push_back(phys);
    } else {
      free_ram_pages.push_back(phys);
    }
  }

  // Ensures pages [0 .. ceil(end_pos/64)) are mapped for `slot`. Atomic on pool exhaustion (returns false).
  bool ensure_pages(int32_t slot, int32_t end_pos) {
    if (!enabled || end_pos <= 0 || slot < 0 || slot >= max_requests) return true;
    const int32_t need_pg = std::min(max_pages, (end_pos + kern::kM5KvPage - 1) >> kern::kM5KvPageShift);
    const int32_t missing = pages_needed(slot, end_pos);
    if (missing <= 0) return true;
    if (missing > free_page_count()) return false;
    auto& sp = slot_pages[static_cast<size_t>(slot)];
    auto& dr = slot_dirty[static_cast<size_t>(slot)];
    int32_t* bt_row = h_bt + static_cast<size_t>(slot) * static_cast<size_t>(max_pages);
    for (int32_t lp = 0; lp < need_pg; ++lp) {
      if (sp[static_cast<size_t>(lp)] >= 0) continue;
      const int32_t phys = alloc_page();
      sp[static_cast<size_t>(lp)] = phys;
      bt_row[lp] = phys;
      if (lp < dr.lo) dr.lo = lp;
      if (lp + 1 > dr.hi) dr.hi = lp + 1;
    }
    return true;
  }

  // Releases pages [from_page .. max_pages) for `slot`. Caller MUST sync GPU stream first if mapped!
  void release_slot(int32_t slot, int32_t from_page = 0) {
    if (!enabled || slot < 0 || slot >= max_requests) return;
    auto& sp = slot_pages[static_cast<size_t>(slot)];
    auto& dr = slot_dirty[static_cast<size_t>(slot)];
    int32_t* bt_row = h_bt + static_cast<size_t>(slot) * static_cast<size_t>(max_pages);
    const int32_t start = std::max<int32_t>(0, from_page);
    for (int32_t lp = start; lp < max_pages; ++lp) {
      const int32_t phys = sp[static_cast<size_t>(lp)];
      if (phys >= 0) {
        free_page(phys);
        sp[static_cast<size_t>(lp)] = -1;
        bt_row[lp] = sink_page;
        if (lp < dr.lo) dr.lo = lp;
        if (lp + 1 > dr.hi) dr.hi = lp + 1;
      }
    }
  }

  void sync_dirty_h2d(int32_t slot, cudaStream_t stream) {
    if (!enabled || !d_bt || !h_bt || slot < 0 || slot >= max_requests) return;
    auto& dr = slot_dirty[static_cast<size_t>(slot)];
    if (dr.lo >= dr.hi) return;
    const size_t off = static_cast<size_t>(slot) * static_cast<size_t>(max_pages) + static_cast<size_t>(dr.lo);
    const size_t cnt = static_cast<size_t>(dr.hi - dr.lo);
    VX_CK(cudaMemcpyAsync(d_bt + off, h_bt + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    dr.lo = std::numeric_limits<int32_t>::max();
    dr.hi = 0;
  }
};

struct RankCtx {
  int rank = 0;
  int dev = 0;
  bool dev_initialized = false;
  cudaStream_t stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaStream_t pp_tx_stream = nullptr;
  cudaStream_t promo_stream = nullptr;
  cudaStream_t route_stream = nullptr;
  cudaStream_t shared_stream = nullptr;
  cudaEvent_t shared_start = nullptr;
  cudaEvent_t shared_done = nullptr;
  cudaEvent_t ar_ready[2] = {};
  cudaEvent_t ar_rs_done[2] = {};
  cudaEvent_t ar_done[2] = {};
  cudaEvent_t copy_done[2] = {};
  cudaEvent_t stage_free[2] = {};
  cudaEvent_t h2d_stage_done[2] = {};
  bool h2d_stage_inflight[2] = {false, false};
  cudaEvent_t meta_done[2] = {};
  int meta_parity = 0;
  bool meta_inflight[2] = {false, false};
  // Cycle 3B: 64-slot HBM2 VRAM Packed Single-Memcpy Metadata Ring (320 KB VRAM + 320 KB pinned host).
  // Packs all 7 metadata arrays into 1 contiguous 68..4800 B burst -> 1x HtoD memcpy into L2-cached HBM2,
  // eliminating 7x tiny HtoD copies, 2-slot host stalls, AND Volta sm_70 PCIe mapped-read stalls!
  static constexpr int kZcMetaSlots = 64;
  static constexpr int kZcMetaMaxNg = 64;
  static constexpr int kZcMetaMaxCells = 256;
  static constexpr size_t kZcMetaSlotBytes = 5120;  // >= 64*(8+8+4)+4+256*(4+4+4) + alignment slack
  struct alignas(64) ZcMetaSlot {
    uint8_t raw[kZcMetaSlotBytes];
  };
  ZcMetaSlot* h_zc_meta = nullptr;
  ZcMetaSlot* d_zc_meta = nullptr;
  cudaEvent_t zc_meta_done[kZcMetaSlots] = {};
  bool zc_meta_inflight[kZcMetaSlots] = {};
  int zc_meta_pos = 0;
  // Cycle 3B: Mapped device aliases for h_cpu_z_out[0..1] (zero-copy PCIe fold for decode/MTP R <= 16)
  float* d_cpu_z_out_mapped[2] = {};
  // Cycle 4A: 32-slot pinned ring for live 8-byte d_static_up_ptr / d_static_dn_ptr LFU+LRU updates
  static constexpr int kPromoPtrSlots = 32;
  uint64_t* h_promo_ptrs = nullptr;
  int promo_ptr_pos = 0;
  cudaEvent_t sc_ready = nullptr;
  cudaEvent_t router_ready = nullptr;
  cudaEvent_t d2h_ready = nullptr;
  cudaEvent_t promo_done = nullptr;
  cudaEvent_t compute_done = nullptr;
  cudaEvent_t cpu_h2d_done[2] = {};
  bool cpu_h2d_inflight[2] = {false, false};
  int cpu_out_parity = 0;
  cudaEvent_t remote_h2d_done[2] = {};
  bool remote_h2d_inflight[2] = {false, false};
  int remote_out_parity = 0;
  cudaEvent_t emb_done = nullptr;
  bool emb_inflight = false;
  cudaEvent_t warmup_h2d_done = nullptr;
  cudaEvent_t host_ar_h2d_done = nullptr;
  cudaEvent_t host_ar_ch_d2h[8] = {};
  cudaEvent_t pp_s0_done[2] = {};
  cudaEvent_t pp_s1_recv[2] = {};
  cudaEvent_t pp_s1_read_done[2] = {};
  cudaEvent_t pp_meta_done[2] = {};
  cudaEvent_t pp_s1_mtp_done = nullptr;
  float* d_pp_streams[2] = {};  // [pp_buf_rows, 3, D] double-buffered PP INPUT staging (stage leads)
  float* d_pp_out[2] = {};      // [pp_buf_rows, 3, D] double-buffered PP OUTPUT snapshot (stage leads, disjoint from d_pp_streams!)
  __half* d_pp_f16[2] = {};     // [pp_buf_rows, 3, D] FP16 remote PP wire staging
  uint32_t* d_pp_ovf[2] = {};   // [1] overflow flag for remote PP FP16 wire conversion
  // Asymmetric TP(N)-NVLink + EP(N+K)-Asym (PCIe Routed-MoE Co-Processor) state
  bool is_ep_aux = false;
  int ep_owner_rank = -1;            // NVLink partner rank r in [0, tp_end()) for this aux rank
  int ep_owner_dev = -1;             // CUDA device ID of ep_owner_rank (for cross-device cleanup)
  bool owns_ep_aux_peers = false;    // true on NVLink rank r if >= 1 aux rank has ep_owner_rank == r
  bool ep_aux_p2p = false;           // bidirectional PCIe P2P active between owner <-> this aux rank
  bool ep_aux_ring_is_host = false;  // true if Direct-PUSH ring uses mapped host memory
  uint32_t* d_ep_epoch = nullptr;    // on this rank's dev (both aux ranks and NVLink owner ranks)
  uint2* d_ep_in_ring = nullptr;     // [4, ep_in_stride] on aux dev (or mapped host ptr on aux dev)
  uint2* d_ep_out_ring = nullptr;    // [4, ep_out_stride] on owner dev (or mapped host ptr on owner dev)
  uint2* d_ep_in_ring_tx = nullptr;  // write ptr usable from owner dev
  uint2* d_ep_out_ring_tx = nullptr; // write ptr usable from aux dev
  bool owns_ep_ring = false;         // true if d_ep_in_ring (aux dev) and d_ep_out_ring (owner dev) are cudaMalloc'd
  uint2* h_ep_in_ring = nullptr;     // mapped host ring (only when !ep_aux_p2p)
  uint2* h_ep_out_ring = nullptr;    // mapped host ring (only when !ep_aux_p2p)
  int32_t* h_ep_top_ids = nullptr;   // pinned prefill staging (only when !ep_aux_p2p)
  float* h_ep_top_w = nullptr;
  void* h_ep_z_in = nullptr;
  float* h_ep_z_out = nullptr;
  float* d_ep_out_f32 = nullptr;     // [buf_rows, D_lat] on ep_owner_dev (Prefill/det aux return)
  __half* d_ep_out_f16 = nullptr;    // [buf_rows, D_lat] on ep_owner_dev (Prefill FP16 aux return)
  cudaEvent_t ep_in_done = nullptr;         // created on aux dev (host-staged H2D done)
  cudaEvent_t ep_out_done = nullptr;        // created on aux dev (P2P out or D2H out done)
  cudaEvent_t ep_out_done2 = nullptr;       // created on aux dev (2-slice Slice 1 P2P out done)
  cudaEvent_t ep_in_ready2 = nullptr;       // created on owner dev (2-slice Slice 1 router ready)
  cudaEvent_t ep_owner_in_done = nullptr;   // created on ep_owner_dev (P2P in or D2H in done)
  cudaEvent_t ep_owner_in_done2 = nullptr;  // created on ep_owner_dev (2-slice Slice 1 P2P in done)
  cudaEvent_t ep_owner_out_done = nullptr;  // created on ep_owner_dev (host-staged H2D out done)
  kern::CublasCtx cublas{};
  kern::CublasCtx route_cublas{};  // Dedicated lead-rank cuBLAS ctx on route_stream for async prefill lookahead!

  // Pipeline stage topology (non-PP: stage=0, s_rank=rank, s_world=W, [0..n_layer), owns_head_and_mtp=true)
  int stage = 0;
  int s_rank = 0;
  int s_world = 1;
  int layer_beg = 0;
  int layer_end = 0;
  int gdp_beg = 0;
  int n_gdp_local = 0;
  int mqa_beg = 0;
  int n_mqa_local = 0;
  bool owns_head_and_mtp = true;

  // Per-rank shard ranges
  int h0 = 0, H_l = 0;
  int q0 = 0, Q_l = 0;
  int f0 = 0, F_l = 0;
  int sf0 = 0, SF_l = 0;
  int e0 = 0, E_l = 0;
  int v0 = 0, V_l = 0;

  // Weights
  std::vector<LayerWeights> layers;
  float* output_norm = nullptr;
  float readout_w[3] = {1.0f, 1.0f, 1.0f};
  DevMatrix lm_head;  // [V_l, D]
  DevMatrix draft_lm_head_q4;  // Wave 6A Rank #2: optional private Row-Planar Q4S drafter lm_head [V_l, D]
  MtpWeights mtp;

  // Per-slot state pools
  float* d_gdp_S = nullptr;         // [max_req, n_gdp, H_l, 64, 128]
  float* d_gdp_conv = nullptr;      // [max_req, n_gdp, 3, H_l * 704]
  M5KvPagePool kv_pool{};           // Paged Hybrid VRAM + mapped pinned RAM KV page pool (disabled => legacy flat)
  void* d_kv_k = nullptr;           // Flat: [max_req, n_mqa, max_ctx, 256] | Paged: [n_vram_pg, n_mqa, 64, 256]
  void* d_kv_v = nullptr;           // Flat: [max_req, n_mqa, max_ctx, 256] | Paged: [n_vram_pg, n_mqa, 64, 256]
  __half* d_kv_k_scale = nullptr;   // Flat: [max_req, n_mqa, max_ctx, 4]   | Paged: [n_vram_pg, n_mqa, 64, 4]
  __half* d_kv_v_scale = nullptr;   // Flat: [max_req, n_mqa, max_ctx, 4]   | Paged: [n_vram_pg, n_mqa, 64, 4]
  void* d_idx_k = nullptr;          // Flat: [max_req, n_mqa, max_ctx, 128] | Paged: [n_idx_vram_pg, n_mqa, 64, 128]
  void* h_kv_k_ram = nullptr;       // Mapped pinned host RAM [n_ram_pg, n_mqa, 64, 256] (freed via cudaFreeHost)
  void* h_kv_v_ram = nullptr;
  __half* h_kv_k_scale_ram = nullptr;
  __half* h_kv_v_scale_ram = nullptr;
  void* h_idx_k_ram = nullptr;      // Mapped pinned host RAM [n_ram_pg, n_mqa, 64, 128] (only when !kv_pool.idx_in_vram)
  void* d_kv_k_ram = nullptr;       // Zero-copy device pointer alias for h_kv_k_ram (do NOT cudaFree!)
  void* d_kv_v_ram = nullptr;
  __half* d_kv_k_scale_ram = nullptr;
  __half* d_kv_v_scale_ram = nullptr;
  void* d_idx_k_ram = nullptr;
  float* d_slot_h_final = nullptr;  // [max_req, D]
  float* d_slot_h_mtp = nullptr;    // [max_req, D]
  void* d_mtp_kv_k = nullptr;       // Flat: [max_req, 1, max_ctx, 256] | Paged: [n_vram_pg, 1, 64, 256]
  void* d_mtp_kv_v = nullptr;       // Flat: [max_req, 1, max_ctx, 256] | Paged: [n_vram_pg, 1, 64, 256]
  __half* d_mtp_kv_k_scale = nullptr;  // Flat: [max_req, 1, max_ctx, 4] | Paged: [n_vram_pg, 1, 64, 4]
  __half* d_mtp_kv_v_scale = nullptr;  // Flat: [max_req, 1, max_ctx, 4] | Paged: [n_vram_pg, 1, 64, 4]
  void* d_mtp_idx_k = nullptr;      // Flat: [max_req, 1, max_ctx, 128] | Paged: [n_idx_vram_pg, 1, 64, 128]
  void* h_mtp_kv_k_ram = nullptr;   // Mapped pinned host RAM [n_ram_pg, 1, 64, 256] (freed via cudaFreeHost)
  void* h_mtp_kv_v_ram = nullptr;
  __half* h_mtp_kv_k_scale_ram = nullptr;
  __half* h_mtp_kv_v_scale_ram = nullptr;
  void* h_mtp_idx_k_ram = nullptr;
  void* d_mtp_kv_k_ram = nullptr;   // Zero-copy device pointer alias for h_mtp_kv_k_ram (do NOT cudaFree!)
  void* d_mtp_kv_v_ram = nullptr;
  __half* d_mtp_kv_k_scale_ram = nullptr;
  __half* d_mtp_kv_v_scale_ram = nullptr;
  void* d_mtp_idx_k_ram = nullptr;
  uint64_t kv_vram_bytes = 0;       // Actual VRAM KV + block-table bytes allocated on this rank
  uint64_t kv_ram_bytes = 0;        // Actual mapped pinned RAM KV bytes allocated on this rank
  int32_t flat_kv_ctx_stride = 0;   // Contiguous flat KV token stride when !kv_pool.enabled

  kern::M5KvPoolView make_kv_view(bool is_mtp, int32_t kv_l, int32_t max_ctx) const noexcept {
    const int32_t n_kv_l = is_mtp ? 1 : n_mqa_local;
    void* kv_k_v = is_mtp ? d_mtp_kv_k : d_kv_k;
    void* kv_v_v = is_mtp ? d_mtp_kv_v : d_kv_v;
    __half* kv_ks_v = is_mtp ? d_mtp_kv_k_scale : d_kv_k_scale;
    __half* kv_vs_v = is_mtp ? d_mtp_kv_v_scale : d_kv_v_scale;
    void* idx_v = is_mtp ? d_mtp_idx_k : d_idx_k;
    if (!kv_pool.enabled) {
      const int32_t eff_stride = (flat_kv_ctx_stride > 0) ? flat_kv_ctx_stride : max_ctx;
      return kern::M5KvPoolView::make_flat(kv_k_v, kv_v_v, kv_ks_v, kv_vs_v, idx_v, n_kv_l, kv_l, eff_stride);
    }
    kern::M5KvPoolView v{};
    v.k_vram = kv_k_v;
    v.v_vram = kv_v_v;
    v.ks_vram = kv_ks_v;
    v.vs_vram = kv_vs_v;
    v.idx_vram = idx_v;
    v.k_ram = is_mtp ? d_mtp_kv_k_ram : d_kv_k_ram;
    v.v_ram = is_mtp ? d_mtp_kv_v_ram : d_kv_v_ram;
    v.ks_ram = is_mtp ? d_mtp_kv_k_scale_ram : d_kv_k_scale_ram;
    v.vs_ram = is_mtp ? d_mtp_kv_v_scale_ram : d_kv_v_scale_ram;
    v.idx_ram = kv_pool.idx_in_vram ? nullptr : (is_mtp ? d_mtp_idx_k_ram : d_idx_k_ram);
    v.block_table = kv_pool.d_bt;
    v.n_vram_pages = kv_pool.n_vram_pages;
    v.n_ram_pages = kv_pool.n_ram_pages;
    v.n_idx_vram_pages = kv_pool.n_idx_vram_pages;
    v.max_pages = kv_pool.max_pages;
    v.n_kv_layers = n_kv_l;
    v.kv_l = kv_l;
    v.max_ctx = max_ctx;
    return v;
  }

  // Runtime LoRA GPU state on this rank (only allocated when --lora adapters are loaded)
  std::vector<std::vector<kern::M5LoraBinding>> lora_slots;
  float* d_lora_scales = nullptr;
  float* d_lora_tmp = nullptr;

  // Speculative verify temporary state pools (flat row index `chain_offs[ci] + t`, sized for max_ver_rows)
  int max_ver_chains = 0;
  int max_ver_rows = 0;
  float* d_gdp_S_ver = nullptr;     // [max_ver_rows, n_gdp, H_l, 64, 128]
  float* d_gdp_conv_ver = nullptr;  // [max_ver_rows, n_gdp, 3, H_l * 704] (det/fallback)
  float* d_gdp_qkv_ver = nullptr;   // [max_ver_rows, n_gdp, H_l * 704] (Wave 6A Rank #6: 3x smaller!)
  float* d_h_final_ver = nullptr;   // [max_ver_rows, D]

  // Activation scratch buffers (sized for max_buf_rows = max(max_rows, prefill_chunk))
  int buf_rows = 0;
  float* d_emb = nullptr;           // [buf_rows, D]
  float* d_streams = nullptr;       // [buf_rows, 3, D]
  float* d_x_mix = nullptr;         // [buf_rows, D]
  float* d_x_sc = nullptr;          // [buf_rows, D]
  float* d_x_ffn = nullptr;         // [buf_rows, D]
  float* d_qkv = nullptr;           // [buf_rows, H_l * 704]
  float* d_qkv_conv = nullptr;      // [buf_rows, H_l * 704]
  float* d_z_gate = nullptr;        // [buf_rows, H_l * 64]
  float* d_a_buf = nullptr;         // [buf_rows, H_l]
  float* d_b_buf = nullptr;         // [buf_rows, H_l * 3]
  float* d_u_gdp = nullptr;         // [buf_rows, H_l * 64]
  float* d_q_mqa = nullptr;         // [buf_rows, Q_l * 256]
  float* d_k_mqa = nullptr;         // [buf_rows, 256]
  float* d_v_mqa = nullptr;         // [buf_rows, 256]
  float* d_attn_out = nullptr;      // [buf_rows, Q_l * 256]
  float* d_k_idx_raw = nullptr;     // [buf_rows, 128]
  float* d_k_idx = nullptr;         // [buf_rows, 128]
  float* d_q_ln = nullptr;          // [buf_rows, D]
  float* d_idx_q = nullptr;         // [buf_rows, 512]
  float* d_idx_w = nullptr;         // [buf_rows, 4]
  float* d_idx_scores = nullptr;       // [buf_rows, max_ctx] (non-graph DSA scores, grown lazily)
  size_t idx_scores_cap = 0;
  int32_t* d_idx_topk = nullptr;       // [buf_rows, idx_topk] (non-graph DSA topk, grown lazily)
  size_t idx_topk_cap = 0;
  float* d_idx_scores_graph = nullptr; // [kLl8MaxRows, max_ctx] fixed-address DSA scores for captured CUDA graphs
  int32_t* d_idx_topk_graph = nullptr; // [kLl8MaxRows, idx_topk] fixed-address DSA topk for captured CUDA graphs
  float* d_split_attn = nullptr;    // [min(buf_rows, 64), 16, Q_l, 258]
  float* d_ff_h = nullptr;          // [buf_rows, max(F_l, SF_l)]
  float* d_router_logits = nullptr; // [buf_rows, E]
  int32_t* d_top_ids = nullptr;     // [buf_rows, K_top]
  float* d_top_w = nullptr;         // [buf_rows, K_top]
  float* d_z_in = nullptr;          // [buf_rows, D_lat]
  float* d_z_norm = nullptr;        // [buf_rows, D_lat]
  float* d_u_routed = nullptr;      // [buf_rows, D]
  float* d_h_final = nullptr;       // [buf_rows, D]
  float* d_mtp_cat = nullptr;       // [buf_rows, 2 * D]
  float* d_mtp_x = nullptr;         // [buf_rows, D]
  float* d_mtp_res = nullptr;       // [buf_rows, D]
  float* d_ar_buf = nullptr;        // [buf_rows, D_lat + D]
  __half* d_ar_f16[2] = {};         // [buf_rows, D_lat + D]
  __half* d_ar_rs_f16[2] = {};      // [ceil(buf_rows * (D_lat + D) / 4)] Wave 6B Rank #9 RS+AG slice
  float* d_ar_f32[2] = {};          // [buf_rows, D_lat + D]
  void* d_q8_x = nullptr;           // [buf_rows, max_K / 32 * 36]
  void* d_q8_x_route = nullptr;     // [buf_rows, D / 32 * 36] dedicated lookahead route_stream Q8 scratch
  void* d_q8_x_shared = nullptr;    // [kLl8MaxRows, max(D, SF_l) / 32 * 36] dedicated concurrent shared_stream Q8 scratch
  float* d_wy_ws = nullptr;         // GDP WY workspace (allocated lazily on first prefill)
  size_t wy_ws_floats = 0;

  // MoE execution scratch
  int max_exp_ff = 0;                 // actual max layer_max_ff across layers on this rank
  bool all_local_moe_nm = false;      // true iff all local MoE layers (+ MTP if loaded) use W_dn neuron-major layout
  bool has_dense_ffn_local = false;   // true iff any layer in [layer_beg, layer_end) is DenseReLU2
  bool exp_h_is_f16_prefill = false;  // true iff d_exp_h uses 2 B/elem FusedRelu2F16 in prefill (4 B/elem for R<=64)
  size_t exp_h_bytes = 0;             // allocated bytes of d_exp_h
  kern::VtqAct128* d_z_xq = nullptr;  // [buf_rows, D_lat / 128]
  float* d_z_rot_f32 = nullptr;       // [buf_rows, D_lat] (exact mode)
  __half* d_z_rot_f16 = nullptr;      // [buf_rows, D_lat] (lazy prefill 32-cell HMMA)
  float* d_exp_h = nullptr;           // [max_batch_cells, max_exp_ff] (FP16 in VTQ-NM prefill, FP32 in decode/exact)
  kern::VtqAct128* d_exp_hq = nullptr; // [max_batch_cells, max_exp_ff / 128]
  float* d_exp_h_rot = nullptr;       // [max_batch_cells, max_exp_ff] (exact mode)
  __half* d_exp_h_rot_f16 = nullptr;  // [max_batch_cells, max_exp_ff] (lazy prefill 32-cell HMMA)
  bool vtq_f16_z_tried = false;
  bool vtq_f16_tried = false;
  float* d_exp_cell_out = nullptr;    // [det_cells_cap, D_lat]
  int max_cells_cap = 0;
  int max_cells_cap_f32 = 0;
  int bucket_cells_cap = 0;
  int det_cells_cap = 0;
  uint64_t* d_exp_ptrs_up = nullptr;
  uint64_t* d_exp_ptrs_down = nullptr;
  int32_t* d_exp_starts = nullptr;
  int32_t* d_cold_starts = nullptr;   // [2 * E]: per-expert [0, nc] bounds for resident cold-expert fallback
  int32_t* d_exp_cell_row = nullptr;
  float* d_exp_cell_w = nullptr;
  int32_t* d_exp_counts = nullptr;    // [2] = {ng, n_cells} (GPU-side resident MoE!)
  int32_t* d_exp_ff_active = nullptr; // [E]: per-active-expert ff for ragged VTQ Up/Down
  int32_t* d_exp_cell_nb = nullptr;   // [max_cells_cap]: per-cell (ff >> 7) for ragged Relu2/Rot

  // Zero-fence LL8 Direct-PUSH AllReduce ring & epoch counter
  uint2* d_ll8_ring = nullptr;        // [4][W][ll8_stride] (VRAM if p2p_all, mapped host ptr if host ring)
  bool owns_ll8_ring = false;
  uint32_t* d_ll8_epoch = nullptr;    // [1] monotonically incremented inside graph / pass
  kern::M5RowBar* d_row_bars = nullptr;  // [kLl8MaxRows] self-resetting multi-CTA RowBar for Pillar 2C fusion
  kern::M5GdpNormBar* d_gdp_norm_bar = nullptr;  // [kLl8MaxRows * max(1, H_l)] inline RMSNorm barrier for GDP Dv-split

  // Fused Q8S LM head argmax Stage-1 block scratch ([16, 1024])
  float* d_lm_blk_val = nullptr;
  int32_t* d_lm_blk_idx = nullptr;
  float* d_lm_blk_zsum = nullptr;

  // S3 Offload double-buffered staging & async promotion buffers (only allocated when offloading active)
  int stage_slots_per_buf = 0;
  size_t stage_up_buf_bytes = 0;
  size_t stage_dn_buf_bytes = 0;
  uint8_t* d_stage_up[2] = {};
  uint8_t* d_stage_down[2] = {};
  uint8_t* d_stage_raw_up[2] = {};
  uint8_t* d_stage_raw_down[2] = {};
  uint8_t* h_stage_raw_up[2] = {};
  uint8_t* h_stage_raw_down[2] = {};
  uint8_t* d_promo_raw_up = nullptr;
  uint8_t* d_promo_raw_down = nullptr;
  uint8_t* h_promo_raw_up = nullptr;
  uint8_t* h_promo_raw_down = nullptr;
  bool promo_inflight = false;
  MoeLayerWeights* promo_moe = nullptr;
  int promo_le = -1;
  int promo_slot = -1;
  int promo_cls = -1;
  float* d_cpu_z_out = nullptr;
  float* h_cpu_z_in = nullptr;
  float* h_cpu_z_out[2] = {};
  float* d_remote_z_out = nullptr;
  __half* d_remote_z_out_f16 = nullptr;
  void* h_remote_z_out[2] = {};
  __half* d_z_in_f16 = nullptr;
  uint16_t* h_z_in_f16 = nullptr;
  uint32_t* d_z_in_f16_ovf = nullptr;
  uint32_t* h_z_in_f16_ovf = nullptr;

  // Small metadata, logits, and zero-copy GPU Top-K / grammar / penalty buffers
  int32_t* d_slot_ids = nullptr;
  int32_t* d_pos_ids = nullptr;
  int32_t* d_chain_slots = nullptr;
  int32_t* d_chain_offs = nullptr;
  int32_t* d_chain_lens = nullptr;
  const uint8_t* d_tok_embd = nullptr;    // Mapped pinned host token_embd ptr (0 B VRAM!)
  float* d_emb_ver = nullptr;             // [kLl8MaxRows, D] fused MtpChain+Verify embedding buffer
  int32_t* d_mtp_pos_ids = nullptr;       // [kLl8MaxRows] GPU-incremented MTP positions inside fused graph
  int32_t* d_mtp_root_tok = nullptr;      // [kLl8MaxRows] Wave 6A Rank #2 GPU root token lookup (0 CPU dequant!)
  int32_t* d_mtp_chain_toks = nullptr;    // [kLl8MaxRows]
  float* d_mtp_chain_probs = nullptr;     // [kLl8MaxRows]
  int32_t* d_mtp_sampled_root_pos = nullptr;  // [1]
  uint64_t* d_mtp_sampled_seed = nullptr;     // [1]
  float* d_mtp_sampled_params = nullptr;      // [4] = {inv_t, top_k_f, top_p, min_p}
  int32_t* d_mtp_sampled_n = nullptr;         // [kLl8MaxRows]
  int32_t* d_mtp_sampled_toks = nullptr;      // [kLl8MaxRows * kMaxGpuTopK]
  double* d_mtp_sampled_probs = nullptr;      // [kLl8MaxRows * kMaxGpuTopK]
  float* d_logits = nullptr;        // [logits_rows_cap, V_l]
  int logits_rows_cap = 0;
  float* d_argmax_val = nullptr;    // [buf_rows]
  int32_t* d_argmax_idx = nullptr;  // [buf_rows]
  float* d_argmax_zsum = nullptr;   // [buf_rows]
  uint32_t* d_mask_words = nullptr;       // [kLl8MaxRows, mask_stride_words]
  kern::M5PenaltyDesc* d_pen_desc = nullptr;  // [kLl8MaxRows]
  float* d_topk_vals = nullptr;           // [kLl8MaxRows, kMaxGpuTopK]
  int32_t* d_topk_ids = nullptr;          // [kLl8MaxRows, kMaxGpuTopK]
  int32_t* d_topk_cnt = nullptr;          // [kLl8MaxRows]
  float* d_topk_inv_t = nullptr;          // [kLl8MaxRows] per-row 1/T for exact GPU FP64 Z_sum
  kern::M5TopKStats* d_topk_stats = nullptr;  // [kLl8MaxRows] exact per-shard (z_sum, max_scaled, total_valid)
  float* d_topk_part_vals = nullptr;          // [kLl8MaxRows, kM5TopKParts, kMaxGpuTopK] 2-stage parallel Top-K scratch
  int32_t* d_topk_part_ids = nullptr;         // [kLl8MaxRows, kM5TopKParts, kMaxGpuTopK]
  int32_t* d_topk_part_cnt = nullptr;         // [kLl8MaxRows, kM5TopKParts]
  kern::M5TopKStats* d_topk_part_stats = nullptr;  // [kLl8MaxRows, kM5TopKParts]
  kern::M5TopKScratch topk_scratch() const {
    return {d_topk_part_vals, d_topk_part_ids, d_topk_part_cnt, d_topk_part_stats};
  }
  float* d_trace7 = nullptr;        // [7]

  // Pinned host buffers for low-latency H2D/D2H
  int32_t* h_top_ids = nullptr;
  float* h_top_w = nullptr;
  float* h_ar_buf = nullptr;
  float* h_argmax_val = nullptr;
  int32_t* h_argmax_idx = nullptr;
  float* h_argmax_zsum = nullptr;
  int32_t* h_mtp_chain_toks = nullptr;
  float* h_mtp_chain_probs = nullptr;
  int32_t* h_mtp_sampled_n = nullptr;
  int32_t* h_mtp_sampled_toks = nullptr;
  double* h_mtp_sampled_probs = nullptr;
  float* h_topk_vals = nullptr;
  int32_t* h_topk_ids = nullptr;
  int32_t* h_topk_cnt = nullptr;
  kern::M5TopKStats* h_topk_stats = nullptr;
  float* h_logits_pinned = nullptr;       // [logits_rows_cap, V_l] pinned D2H logits staging (zero pageable stall)
  // Double-buffered pinned offload/overflow expert metadata (eliminates pageable cudaMemcpyAsync stalls!)
  uint64_t* h_exp_ptrs_up[2] = {};
  uint64_t* h_exp_ptrs_down[2] = {};
  int32_t* h_exp_starts[2] = {};
  int32_t* h_exp_counts[2] = {};
  int32_t* h_exp_cell_row[2] = {};
  float* h_exp_cell_w[2] = {};
  int32_t* h_exp_ff_active[2] = {};
  int32_t* h_exp_cell_nb[2] = {};
};

struct SlotMeta {
  bool active = false;
  int pos = 0;
  int mtp_draft_pos = 0;
  int mtp_kv_pos = 0;
  bool has_h_final = false;
  bool d2_invalid = false;
};

struct HostSnapshot {
  int pos = 0;
  bool has_h_final = false;
  // Per-rank flat copies of live slot state (GDP S, conv, KV K/V + scales, Idx K, h_final, MTP KV)
  std::vector<std::vector<uint8_t>> gdp_S;
  std::vector<std::vector<uint8_t>> gdp_conv;
  std::vector<uint8_t> kv_k;
  std::vector<uint8_t> kv_v;
  std::vector<uint8_t> kv_k_scale;
  std::vector<uint8_t> kv_v_scale;
  std::vector<uint8_t> idx_k;
  std::vector<uint8_t> h_final;
  std::vector<uint8_t> mtp_kv_k;
  std::vector<uint8_t> mtp_kv_v;
  std::vector<uint8_t> mtp_kv_k_scale;
  std::vector<uint8_t> mtp_kv_v_scale;
  std::vector<uint8_t> mtp_idx_k;
  spec::dflash2::SlotSnapshot d2_snap;

  uint64_t total_host_bytes() const {
    uint64_t b = 0;
    for (const auto& v : gdp_S) b += static_cast<uint64_t>(v.size());
    for (const auto& v : gdp_conv) b += static_cast<uint64_t>(v.size());
    b += static_cast<uint64_t>(kv_k.size()) + static_cast<uint64_t>(kv_v.size());
    b += static_cast<uint64_t>(kv_k_scale.size()) + static_cast<uint64_t>(kv_v_scale.size());
    b += static_cast<uint64_t>(idx_k.size()) + static_cast<uint64_t>(h_final.size());
    b += static_cast<uint64_t>(mtp_kv_k.size()) + static_cast<uint64_t>(mtp_kv_v.size());
    b += static_cast<uint64_t>(mtp_kv_k_scale.size()) + static_cast<uint64_t>(mtp_kv_v_scale.size());
    b += static_cast<uint64_t>(mtp_idx_k.size());
    b += static_cast<uint64_t>(d2_snap.k_data.size()) + static_cast<uint64_t>(d2_snap.v_data.size());
    return b;
  }
};

constexpr int kLl8MaxRows = 32;
constexpr int kMaxGpuTopK = 128;

enum class FastPassKind : int {
  Decode = 0,
  Verify = 1,
  MtpTrunk = 2,
  MtpSelf = 3,
  MtpWarmupVer = 4,
  MtpWarmupSlot = 5,
  MtpChain = 6,
  MtpChainVerify = 7,
  MtpWarmupVerIdx = 8,
  MtpChainSampled = 9,
};

struct GraphKey {
  int kind = 0;
  int R = 0;
  int n_chains = 0;
  int sparse = 0;
  int want_logits = 0;
  int has_mask = 0;
  int top_k = 0;
  int has_temp = 0;
  int stage_id = -1;
  bool operator<(const GraphKey& o) const {
    if (kind != o.kind) return kind < o.kind;
    if (R != o.R) return R < o.R;
    if (n_chains != o.n_chains) return n_chains < o.n_chains;
    if (sparse != o.sparse) return sparse < o.sparse;
    if (want_logits != o.want_logits) return want_logits < o.want_logits;
    if (has_mask != o.has_mask) return has_mask < o.has_mask;
    if (top_k != o.top_k) return top_k < o.top_k;
    if (has_temp != o.has_temp) return has_temp < o.has_temp;
    return stage_id < o.stage_id;
  }
};

struct GraphEntry {
  cudaGraphExec_t exec[kMaxWorld] = {};
};

struct SegGraphKey {
  int mode = 0;
  int R = 0;
  int n_chains = 0;
  int sparse = 0;
  bool operator<(const SegGraphKey& o) const {
    if (mode != o.mode) return mode < o.mode;
    if (R != o.R) return R < o.R;
    if (n_chains != o.n_chains) return n_chains < o.n_chains;
    return sparse < o.sparse;
  }
};

struct SegMoeGraphs {
  int layer_idx = -1;
  int ep_sid = -1;
  bool merged_mix_moe = false;       // Wave 6A Rank #4: mix_moe[r] fuses SegMix+SegMoELocal!
  cudaGraphExec_t route_rl = nullptr;
  cudaGraphExec_t route[kMaxWorld] = {};
  cudaGraphExec_t mix[kMaxWorld] = {};
  cudaGraphExec_t moe_local[kMaxWorld] = {};
  cudaGraphExec_t mix_moe[kMaxWorld] = {};
  cudaGraphExec_t post[kMaxWorld] = {};
};

struct SegPassEntry {
  cudaGraphExec_t init[kMaxWorld] = {};
  std::vector<SegMoeGraphs> moe_segs;
  int final_sync_id = 0;
};

}  // namespace detail
using namespace detail;

struct Mistral5Engine::Impl {
  const gguf::ModelFiles* mf = nullptr;
  model::HParams hp{};
  std::vector<model::LayerKind> kinds;
  std::vector<model::FfnKind> ffn_kinds;
  Mistral5Config cfg;
  EngineInfo info{};
  EngineStats st{};

  int W = 1;
  int n_gdp = 0;
  int n_mqa = 0;
  int n_moe = 0;
  int D = 3072;
  int V = 262144;
  int D_lat = 768;
  int E = 512;
  int K_top = 10;
  int exp_ff = 4096;
  int shared_ff = 4096;
  int dense_ff = 12288;
  int H_gdp = 24;
  int H_q = 16;
  int idx_H = 4;
  int idx_D = 128;
  int idx_topk = 2048;
  float rms_eps = 1e-5f;
  float ln_eps = 1e-6f;
  float clamp_c = 16.0f;
  float routed_scale = 3.16f;
  float max_forget = 0.1f;
  float decay_min = 0.0f;
  bool weights_norm = true;
  bool bias_in_logits = false;
  KvMode kv_mode = KvMode::F16;
  bool kv_is_f32() const { return kv_mode == KvMode::F32; }
  static constexpr int kLoraTileRows = 512;
  lora::LoraSet lora_set;
  int lora_max_rank = 0;
  mutable std::mutex lora_mu;
  bool p2p_all = false;
  bool p2p_nvlink = false;
  int p2p_root = 0;
  // True 1+4 PP-Hybrid (Stage 0 = 1x PCIe GPU [L0..pp_split-1], Stage 1 = (W-1)x NVLink clique [pp_split..L-1 + MTP + LM Head])
  bool pp_hybrid = false;
  int pp_split = 0;
  bool pp_p2p_handoff = false;
  int pp_prefill_chunk = 512;
  int pp_buf_rows = 0;
  bool pp_s1_read_inflight[2] = {false, false};
  float* h_pp_streams[2] = {};
  int32_t* h_pp_sids[2] = {};
  int32_t* h_pp_pids[2] = {};
  int32_t* h_pp_ch[2] = {};  // [3] = {slot, off, len}
  float* h_emb_pinned_s1 = nullptr;
  // General Topology-Adaptive Multi-Stage Hybrid TP x PP & 2-Node 40GbE RoCEv2 PP state
  struct PpStageJob {
    int mb_idx = 0;
    int slot = 0;
    int pos0 = 0;
    int cb = 0;
    bool is_final = false;
    bool want_last_logits = false;
    bool want_argmax = false;
    bool want_all_logits = false;
    std::vector<int32_t> tokens;
    const void* rx_streams_ptr = nullptr;
    bool rx_is_f16 = false;
  };
  struct PpStageDesc {
    int stage_id = 0;
    int r_beg = 0;
    int r_end = 0;
    int s_world = 1;
    int tx_rank() const noexcept { return (s_world > 1) ? (r_end - 1) : r_beg; }
    int layer_beg = 0;
    int layer_end = 0;
    int gdp_beg = 0;
    int n_gdp_local = 0;
    int mqa_beg = 0;
    int n_mqa_local = 0;
    bool owns_head = false;
    bool p2p_all = false;
    bool p2p_nvlink = false;
    int p2p_root = 0;
    bool ll8_enabled = false;
    bool ll8_is_host = false;
    int ll8_pack_mode = 0;
    size_t ll8_stride = 0;
    kern::Ll8Peers8 ll8_peers{};
    uint2* h_ll8_ring = nullptr;
    int cur_sync_id = 0;
    int ll8_next_slot = 0;
    bool ll8_eager_pending = false;
    int ar_parity = 0;
    bool ar_buf_in_use[2] = {false, false};
    bool host_ar_h2d_inflight = false;
    multi::ExecTopologyDesc topo{};
    bool next_handoff_p2p = false;
    float* h_handoff[2] = {};
    int32_t* h_meta_sids[2] = {};
    int32_t* h_meta_pids[2] = {};
    int32_t* h_meta_ch[2] = {};
    std::mutex slot_mu;
    std::condition_variable slot_cv;
    bool out_slot_free[2] = {true, true};
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<PpStageJob> q;
    bool stop = false;
    bool busy = false;
    std::thread worker;
    std::atomic<uint64_t> expert_cells{0};
    double wave_ms = 0.0;
    double gpu_ms = 0.0;
    cudaEvent_t prof_beg[2] = {};
    cudaEvent_t prof_end[2] = {};
    bool prof_inflight[2] = {false, false};
  };
  struct PpTxJob {
    int mb_idx = 0;
    int slot = 0;
    int pos0 = 0;
    int cb = 0;
    bool is_final = false;
    bool want_last_logits = false;
    bool want_argmax = false;
    bool want_all_logits = false;
    bool use_f16 = true;
    std::vector<int32_t> tokens;
  };
  bool pp_multi = false;
  bool remote_pp_active = false;
  bool remote_pp_is_head = false;   // true on primary when remote peer owns HEAD stages (L0..L_cut-1) and primary owns TAIL (NVLink + lm_head + MTP)
  bool is_remote_tail = false;      // true on worker when acting as remote TAIL (owns lm_head)
  bool is_remote_head = false;      // true on worker when acting as remote HEAD (owns L0..L_cut-1 + token_embd)
  bool remote_pp_has_mtp = false;
  bool remote_pp_mtp_graphs = false;
  int remote_pp_max_ver_chains = 0;
  int remote_pp_max_ver_rows = 0;
  bool pp_stage_graphs_enabled = false;
  std::vector<ChainCommitIn> pending_head_commits;
  const Mistral5Engine::PpHeadMbCallback* pp_head_mb_cb = nullptr;
  bool pp_owns_entry() const { return !is_remote_tail && !remote_pp_is_head; }
  bool pp_owns_exit() const { return !is_remote_head && !(remote_pp_active && !remote_pp_is_head); }
  bool is_remote_worker() const { return is_remote_tail || is_remote_head; }
  int pp_mb_cap = 512;
  bool pp_mb_explicit = false;
  bool pp_force_fp32_wire = false;
  int pp_remote_gpus = 0;
  int pp_remote_stages = 0;
  std::string pp_remote_report;
  std::vector<M5PpStageSpec> pp_full_plan_stages;
  std::vector<std::unique_ptr<PpStageDesc>> stages;
  std::unique_ptr<M5PpClient> pp_client;
  std::mutex pp_s3_mu;
  uint16_t* h_pp_tx_f16[2] = {};
  float* h_pp_tx_f32[2] = {};
  uint32_t* h_pp_tx_ovf[2] = {};
  std::mutex pp_tx_slot_mu;
  std::condition_variable pp_tx_slot_cv;
  bool pp_tx_slot_free[2] = {true, true};
  std::mutex pp_tx_q_mu;
  std::condition_variable pp_tx_q_cv;
  std::deque<PpTxJob> pp_tx_q;
  bool pp_tx_stop = false;
  bool pp_tx_busy = false;
  std::thread pp_tx_thread;
  double pp_tx_wave_ms = 0.0;
  void* h_tail_rx[2] = {};
  std::mutex tail_rx_mu;
  std::condition_variable tail_rx_cv;
  bool tail_rx_free[2] = {true, true};
  int tail_wave_slot = -1;
  int tail_wave_mb_count = 0;
  std::mutex kv_pool_mu;
  std::mutex pp_wave_mu;
  std::condition_variable pp_wave_cv;
  bool pp_wave_done = false;
  bool pp_wave_failed = false;
  std::exception_ptr pp_wave_exc;
  int32_t pp_wave_argmax = -1;
  std::vector<float> pp_wave_last_logits;
  std::vector<std::vector<float>> pp_wave_all_logits;
  std::vector<float> pp_wave_remote_stage_ms;
  // Asymmetric TP(N)-NVLink + EP(N+K)-Asym (DEFAULT for Kx PCIe + Nx NVLink, e.g. 5x 4+1, 6x 4+2!):
  // ranks[0..N-1] = pure NVLink clique (TP=N, all GDP/MQA/Dense/Shared/MTP/LM Head, LL128_BF16, 0 PCIe AR!)
  // ranks[N..W-1] = Kx PCIe pure Routed-MoE Co-Processors paired 1:1 with owner = a % N (parallel PCIe & HBM!)
  struct EpAuxFallbackSignal {
    std::string reason;
  };
  bool ep_aux = false;
  bool ep_aux_explicit_on = false;
  int ep_aux_count = 0;         // K >= 1 when ep_aux is active, 0 otherwise
  int ep_aux_exps = 112;        // total routed experts across all K PCIe aux GPUs
  bool ep_aux_exps_explicit = false;
  size_t ep_in_stride = 0;
  size_t ep_out_stride = 0;
  int s1_beg() const { return pp_hybrid ? 1 : 0; }
  int tp_end() const { return ep_aux ? (W - ep_aux_count) : W; }
  int ep_aux_beg() const { return tp_end(); }
  int ep_aux_end() const { return W; }
  int s1_world() const { return pp_hybrid ? (W - 1) : tp_end(); }
  int s0_end() const { return (pp_multi && !stages.empty()) ? stages[0]->r_end : (pp_hybrid ? 1 : tp_end()); }
  int head_beg() const { return (pp_multi && !stages.empty()) ? stages.back()->r_beg : s1_beg(); }
  int head_end() const { return (pp_multi && !stages.empty()) ? stages.back()->r_end : tp_end(); }
  bool stage_p2p_all(int stage_id) const {
    if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      return stages[static_cast<size_t>(stage_id)]->p2p_all;
    }
    return p2p_all;
  }
  bool stage_p2p_nvlink(int stage_id) const {
    if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      return stages[static_cast<size_t>(stage_id)]->p2p_nvlink;
    }
    return p2p_nvlink;
  }
  bool stage_ll8_enabled(int stage_id) const {
    if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      return stages[static_cast<size_t>(stage_id)]->ll8_enabled;
    }
    return ll8_enabled;
  }
  bool stage_ll8_is_host(int stage_id) const {
    if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      return stages[static_cast<size_t>(stage_id)]->ll8_is_host;
    }
    return ll8_is_host;
  }
  size_t stage_ll8_stride(int stage_id) const {
    if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      return stages[static_cast<size_t>(stage_id)]->ll8_stride;
    }
    return ll8_stride;
  }
  const kern::Ll8Peers8& stage_ll8_peers(int stage_id) const {
    if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      return stages[static_cast<size_t>(stage_id)]->ll8_peers;
    }
    return ll8_peers;
  }
  int stage_ll8_pack_mode(int stage_id) const {
    if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      return stages[static_cast<size_t>(stage_id)]->ll8_pack_mode;
    }
    return ll8_pack_mode;
  }
  bool& stage_ll8_eager_pending_ref(int stage_id) {
    if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      return stages[static_cast<size_t>(stage_id)]->ll8_eager_pending;
    }
    return ll8_eager_pending;
  }
  bool stage_can_graph(int stage_id) const {
    if (!pp_multi || !pp_stage_graphs_enabled || stage_id < 0 || static_cast<size_t>(stage_id) >= stages.size()) {
      return false;
    }
    const PpStageDesc& st = *stages[static_cast<size_t>(stage_id)];
    if (st.s_world > 1 && !st.ll8_enabled) return false;
    for (int r = st.r_beg; r < st.r_end; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      for (int l = st.layer_beg; l < st.layer_end; ++l) {
        if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE &&
            !Rk.layers[static_cast<size_t>(l)].moe.is_all_resident()) {
          return false;
        }
      }
    }
    return true;
  }
  bool can_fused_mtp_draft() const {
    return fused_mtp_enabled && mtp_graphs_enabled && gpu_emb_ready && (mtp_mf != nullptr) && !dflash2_sess;
  }
  bool can_fused_mtp_verify() const {
    return !pp_multi && fused_mtp_enabled && graphs_enabled && gpu_emb_ready && (mtp_mf != nullptr) && !dflash2_sess &&
           (!pp_hybrid || pp_p2p_handoff);
  }
  bool trace_on = false;
  bool prof_on = false;
  bool vx_profile_on = false;
  bool emb_inflight = false;
  struct ProfAcc {
    double wide_res = 0, gdp_proj = 0, gdp_ssm = 0, mqa_proj = 0, mqa_attn = 0;
    double dense_ffn = 0, moe_route = 0, moe_shared = 0, moe_vtq = 0, moe_vtq_up = 0, moe_vtq_dn = 0, allreduce = 0, lm_head = 0;
    int calls = 0;
    void reset() { *this = {}; }
  } prof{};
  int prof_rank() const { return (pp_multi && !stages.empty()) ? stages.back()->r_beg : s1_beg(); }
  cudaEvent_t prof_e0 = nullptr, prof_e1 = nullptr;

  // Zero-overhead deferred microsecond per-phase profiler (VX_M5_PROFILE=1).
  // Never calls cudaEventSynchronize mid-layer and never disables sc_lookahead or ep_aux!
  enum class VxpGpuSlot : int {
    Mixer = 0,
    Dense = 1,
    ArMix = 2,
    ArFfn = 3,
    LocalMoE = 4,
    PCIeAux = 5,
    Count = 6,
  };
  struct VxpAcc {
    double step_wall_us = 0.0;
    double mixer_us = 0.0;
    double dense_us = 0.0;
    double nvlink_ar_us = 0.0;
    double local_moe_us = 0.0;
    double pcie_aux_us = 0.0;
    double ra_send_us = 0.0;
    double ra_wait_us = 0.0;
    double ra_worker_us = 0.0;
    double mtp_draft_us = 0.0;
    double host_sync_us = 0.0;
    uint64_t steps = 0;
    uint64_t total_layers = 0;
    uint64_t total_moe_layers = 0;
    uint64_t total_rows = 0;
    void reset() { *this = {}; }
  };
  struct VxpState {
    int max_layers = 0;
    int main_dev = -1;
    std::vector<int> aux_devs;            // all ep_aux GPU devices (captures slowest straggler across 4+K!)
    std::vector<cudaEvent_t> ev_beg;      // [max_layers * VxpGpuSlot::Count] (main_dev slots)
    std::vector<cudaEvent_t> ev_end;      // [max_layers * VxpGpuSlot::Count] (main_dev slots)
    std::vector<uint8_t> ev_used;         // [max_layers * VxpGpuSlot::Count]
    std::vector<cudaEvent_t> aux_ev_beg;  // [max_layers * aux_devs.size()]
    std::vector<cudaEvent_t> aux_ev_end;  // [max_layers * aux_devs.size()]
    std::vector<uint8_t> aux_ev_used;     // [max_layers * aux_devs.size()]
    int cur_layer = -1;
    bool in_step = false;
    bool cur_is_prefill = false;
    std::chrono::steady_clock::time_point step_t0{};
    double cur_ra_send_us = 0.0;
    double cur_ra_wait_us = 0.0;
    double cur_ra_worker_us = 0.0;
    double cur_host_sync_us = 0.0;
    VxpAcc dec_acc{};
    VxpAcc pf_acc{};
    double pending_mtp_draft_us = 0.0;
  } vxp{};
  int ar_parity = 0;
  bool ar_buf_in_use[2] = {false, false};
  bool host_ar_h2d_inflight = false;
  bool all_resident = false;
  bool mtp_all_resident = false;
  bool mtp_graphs_enabled = false;
  bool ll8_enabled = false;
  bool ll8_is_host = false;
  int ll8_pack_mode = 0;  // 0 = FP32, 1 = FP16 pair, 2 = warp-scaled INT16 Q16, 3 = BF16 pair, 4 = LL128_BF16
  bool ll128_force_ll8 = false;  // true when VX_M5_LL128=0 explicitly forces LL8 (blocks NVLink LL16 upgrade)
  bool fused_ar_enabled = true;  // diagnostic toggle VX_M5_FUSED_AR=0 forces unfused AR+WideRes+Norm fallback
  bool tail_ll16_enabled = true;       // Wave 6A Rank #5: tail-guarded LL16-BF16 for D=5632 (VX_M5_TAIL_LL16=0 disables)
  bool fused_gdp_conv_enabled = true;  // Wave 6A Rank #6: fused GDP conv+dvsplit+1x qkv_ver (VX_M5_FUSED_GDP_CONV=0 disables)
  bool tp_seg_route_enabled = true;    // Wave 6A Rank #3: TP-sharded SegRoute (-404 MB/GPU, VX_M5_TP_SEG_ROUTE=0 disables)
  bool tp_mtp_proj_enabled = true;     // Wave 6A Rank #2: TP-sharded mtp.proj (-50.5 MB/GPU, VX_M5_TP_MTP_PROJ=0 disables)
  bool rs_ag_ar_enabled = true;        // Wave 6B Rank #9: 2-stage RS+AG NVLink FP16 AR (VX_M5_RS_AG_AR=0 disables)
  bool prefill_2slice_enabled = true;  // Wave 6B Rank #8: 2-slice RemoteAux+PCIeAux+LocalMoE (VX_M5_PREFILL_2SLICE=0 disables)
  bool draft_q4_head_ready = false;    // Wave 6A Rank #2: private Row-Planar Q4S drafter lm_head active on all head ranks
  int32_t* h_mtp_root_tok_pinned = nullptr;  // [kLl8MaxRows] pinned root token staging for GPU emb lookup
  // Wave 6B Rank #8: persistent zero-alloc scratch for exec_vtq_batch (eliminates per-layer heap allocs!)
  struct VtqPackItem {
    int le = 0;
    int ge = 0;
    int c0 = 0;
    int nc = 0;
    int ff = 0;
  };
  std::vector<VtqPackItem> s3_vtq_cold;
  std::vector<VtqPackItem> s3_vtq_mid;
  std::vector<VtqPackItem> s3_vtq_hot;
  std::vector<int> s3_rank_res_les[kMaxWorld];
  std::vector<int> s3_rank_off_les[kMaxWorld];
  multi::ExecTopologyDesc tp_topo{};  // Probed primary TP group topology for Pillar 2C adaptive collective dispatch
  int vtq_grouped_min_r = 9;  // R >= vtq_grouped_min_r uses HMMA grouped VTQ kernel (env VX_M5_VTQ_GROUPED_MIN_R)
  bool router_f16 = false;
  bool vtq_prefill_f16 = true;
  bool graphs_enabled = false;
  bool seg_graphs_enabled = false;
  bool seg_s3_enabled = false;
  bool ra_balance_enabled = true;
  // S3 Hybrid CPU MoE + Dynamic LFU/LRU VRAM Cache controls & reusable host scratch
  std::unique_ptr<M5CpuMoePool> cpu_moe;
  std::mutex cpu_moe_mu;
  bool cpu_moe_enabled = true;
  M5CpuMoePool* ensure_cpu_moe(int gpu_dev, bool prefill_only_mode) {
    if (!cpu_moe_enabled) return nullptr;
    std::lock_guard<std::mutex> lk(cpu_moe_mu);
    if (!cpu_moe) {
      cpu_moe = std::make_unique<M5CpuMoePool>(detect_cuda_gpu_numa_node(gpu_dev), 0, prefill_only_mode);
    }
    return cpu_moe.get();
  }
  bool cpu_moe_i8 = true;
  bool dynamic_cache_enabled = true;
  bool sc_lookahead_enabled = true;  // Upgrade 3: Shortcut-MoE lookahead overlap for S3 offload (VX_M5_SC_LOOKAHEAD=0 disables)
  bool cache_stats_on = false;
  bool prof_s3_on = false;
  int prefill_cpu_pct = 74;  // auto default overwritten per topology & CPU core count unless VX_M5_PREFILL_CPU_PCT is set
  bool prefill_cpu_pct_explicit = false;
  // Rows per DSA score slice (VX_M5_DSA_SLICE overrides; otherwise dynamically capped so
  // dsa_score_rows(R) * max_context * 4 <= 64 MiB, min 32, aligned to 32-row tiles).
  int dsa_slice_rows() const {
    static const int env_v = []() {
      const char* e = std::getenv("VX_M5_DSA_SLICE");
      if (!e || !*e) return -1;
      const int x = std::atoi(e);
      return x <= 0 ? (1 << 28) : std::max(32, x & ~31);
    }();
    if (env_v > 0) return env_v;
    const uint64_t row_bytes = static_cast<uint64_t>(std::max(1, cfg.max_context)) * sizeof(float);
    const uint64_t cap_rows = (64ULL << 20) / row_bytes;
    const int capped = static_cast<int>(std::min<uint64_t>(512ULL, cap_rows));
    return std::max(32, capped & ~31);
  }
  // Extra tail rows (0..31) absorbed by the final slice without exceeding the 64 MiB cap (unless VX_M5_DSA_SLICE is set).
  int dsa_slice_absorb() const {
    static const bool has_env = []() {
      const char* e = std::getenv("VX_M5_DSA_SLICE");
      return e && *e;
    }();
    if (has_env) return 31;
    const uint64_t row_bytes = static_cast<uint64_t>(std::max(1, cfg.max_context)) * sizeof(float);
    const uint64_t cap_rows = (64ULL << 20) / row_bytes;
    const int step = dsa_slice_rows();
    const int spare = (cap_rows > static_cast<uint64_t>(step))
                          ? static_cast<int>(std::min<uint64_t>(31ULL, cap_rows - static_cast<uint64_t>(step)))
                          : 0;
    return std::clamp(spare, 0, 31);
  }
  // Score-table rows needed for a chunk of R rows.
  size_t dsa_score_rows(int R) const {
    return static_cast<size_t>(std::min<int64_t>(
        std::max(0, R), static_cast<int64_t>(dsa_slice_rows()) + static_cast<int64_t>(dsa_slice_absorb())));
  }
  int prefill_cpu_max_cells = 10500;  // auto cell-count budget per layer (tuned for T=32 decode-once AVX2 CPU MoE!)
  bool prefill_cpu_max_cells_explicit = false;
  static constexpr int kS3PromoMaxR = 64;   // keep dynamic LFU+LRU VRAM cache promotion active for decode/verify/c16 (R < 64)
  static int s3_hybrid_min_r() noexcept {
    static const int v = [] {
      const char* s = std::getenv("VX_M5_HYBRID_MIN_R");
      return (s && *s) ? std::max(1, std::atoi(s)) : 64;
    }();
    return v;
  }
  // Persistent 3-worker copy pool (caller + 3 workers = 4 streams) pinned to reserved GPU-local cores so
  // mmap->pinned copies NEVER contend with the 60 spinning M5CpuMoePool workers!
  struct S3CopyPool {
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    bool stop = false;
    uint64_t gen = 0;
    int active_workers = 0;
    int remaining = 0;
    int total_parts = 1;
    int ob = 0;
    const int* les = nullptr;
    const MoeLayerWeights* moe = nullptr;
    uint8_t* dst_up = nullptr;
    uint8_t* dst_dn = nullptr;
    const uint64_t* dst_up_offs = nullptr;
    const uint64_t* dst_dn_offs = nullptr;

    void start(int n_bg = 3, const std::vector<int>& pin_cpus = {}) {
      if (n_bg <= 0) return;
      std::lock_guard<std::mutex> lk(mu);
      if (!workers.empty()) return;
      stop = false;
      const uint64_t init_gen = gen;
      workers.reserve(static_cast<size_t>(n_bg));
      for (int id = 0; id < n_bg; ++id) {
        int pin_cpu = -1;
        if (pin_cpus.size() >= 2) {
          // Leave pin_cpus[0] free for the CUDA/main thread; spread background copy workers across pin_cpus[1..]
          pin_cpu = pin_cpus[1 + (static_cast<size_t>(id) % (pin_cpus.size() - 1))];
        } else if (pin_cpus.size() == 1) {
          pin_cpu = pin_cpus[0];
        }
        try {
          workers.emplace_back([this, id, init_gen, pin_cpu] { worker_loop(id + 1, init_gen, pin_cpu); });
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

    ~S3CopyPool() { shutdown(); }

    static inline void nt_memcpy(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
      M5CpuMoePool::nt_memcpy(dst, src, n);
    }

    static inline void copy_slice(uint8_t* dst, const uint8_t* src, size_t n, int part, int total_parts) noexcept {
      if (n == 0) return;
      const size_t b0 = ((static_cast<size_t>(part) * n) / static_cast<size_t>(total_parts)) & ~size_t(63);
      const size_t b1 = (part + 1 == total_parts)
                            ? n
                            : (((static_cast<size_t>(part + 1) * n) / static_cast<size_t>(total_parts)) & ~size_t(63));
      if (b1 > b0) nt_memcpy(dst + b0, src + b0, b1 - b0);
    }

    void copy_part(int part) const noexcept {
      if (ob < total_parts) {
        // Byte-stripe every expert across all threads (eliminates ragged size skew & single-expert stall!)
        for (int k = 0; k < ob; ++k) {
          const int le = les[k];
          const size_t ub = (dst_up_offs && dst_dn_offs) ? moe->exp_up_bytes_loc(le) : moe->up_exp_bytes;
          const size_t db = (dst_up_offs && dst_dn_offs) ? moe->exp_dn_bytes_loc(le) : moe->down_exp_bytes;
          const size_t uo = (dst_up_offs && dst_dn_offs) ? dst_up_offs[k] : (static_cast<size_t>(k) * ub);
          const size_t doff = (dst_up_offs && dst_dn_offs) ? dst_dn_offs[k] : (static_cast<size_t>(k) * db);
          if (ub > 0) copy_slice(dst_up + uo, moe->host_up_raw(le), ub, part, total_parts);
          if (db > 0) copy_slice(dst_dn + doff, moe->host_down_raw(le), db, part, total_parts);
        }
        return;
      }
      const int k0 = (part * ob) / total_parts;
      const int k1 = ((part + 1) * ob) / total_parts;
      if (dst_up_offs && dst_dn_offs) {
        for (int k = k0; k < k1; ++k) {
          const int le = les[k];
          const size_t ub = moe->exp_up_bytes_loc(le);
          const size_t db = moe->exp_dn_bytes_loc(le);
          if (ub > 0) nt_memcpy(dst_up + dst_up_offs[k], moe->host_up_raw(le), ub);
          if (db > 0) nt_memcpy(dst_dn + dst_dn_offs[k], moe->host_down_raw(le), db);
        }
      } else {
        const size_t ub = moe->up_exp_bytes;
        const size_t db = moe->down_exp_bytes;
        for (int k = k0; k < k1; ++k) {
          const int le = les[k];
          nt_memcpy(dst_up + static_cast<size_t>(k) * ub, moe->host_up_raw(le), ub);
          nt_memcpy(dst_dn + static_cast<size_t>(k) * db, moe->host_down_raw(le), db);
        }
      }
    }

    void worker_loop(int part_id, uint64_t init_gen, int pin_cpu) noexcept {
#if defined(__linux__)
      char tname[32];
      std::snprintf(tname, sizeof(tname), "m5-s3-copy-%d", part_id);
      tname[15] = '\0';
      (void)::prctl(PR_SET_NAME, tname, 0UL, 0UL, 0UL);
      if (pin_cpu >= 0 && pin_cpu < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(pin_cpu, &set);
        if (::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) != 0) {
          (void)::sched_setaffinity(0, sizeof(set), &set);
        }
      }
#else
      (void)pin_cpu;
#endif
      uint64_t my_gen = init_gen;
      while (true) {
        std::unique_lock<std::mutex> lk(mu);
        cv_start.wait(lk, [&] { return stop || gen != my_gen; });
        if (stop) return;
        my_gen = gen;
        const bool active = (part_id <= active_workers);
        lk.unlock();
        if (active) {
          copy_part(part_id);
          lk.lock();
          if (--remaining == 0) cv_done.notify_one();
        }
      }
    }

    void copy_batch(const int* les_ptr, int n_exp, const MoeLayerWeights& m,
                    uint8_t* h_up, uint8_t* h_dn,
                    const uint64_t* up_offs = nullptr, const uint64_t* dn_offs = nullptr) noexcept {
      if (n_exp <= 0) return;
      const int n_bg = static_cast<int>(workers.size());
      if (n_bg <= 0) {
        if (up_offs && dn_offs) {
          for (int k = 0; k < n_exp; ++k) {
            const int le = les_ptr[k];
            const size_t ub = m.exp_up_bytes_loc(le);
            const size_t db = m.exp_dn_bytes_loc(le);
            if (ub > 0) std::memcpy(h_up + up_offs[k], m.host_up_raw(le), ub);
            if (db > 0) std::memcpy(h_dn + dn_offs[k], m.host_down_raw(le), db);
          }
        } else {
          const size_t ub = m.up_exp_bytes;
          const size_t db = m.down_exp_bytes;
          for (int k = 0; k < n_exp; ++k) {
            const int le = les_ptr[k];
            std::memcpy(h_up + static_cast<size_t>(k) * ub, m.host_up_raw(le), ub);
            std::memcpy(h_dn + static_cast<size_t>(k) * db, m.host_down_raw(le), db);
          }
        }
        return;
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        les = les_ptr;
        ob = n_exp;
        moe = &m;
        dst_up = h_up;
        dst_dn = h_dn;
        dst_up_offs = up_offs;
        dst_dn_offs = dn_offs;
        total_parts = n_bg + 1;
        active_workers = n_bg;
        remaining = n_bg;
        ++gen;
      }
      cv_start.notify_all();
      copy_part(0);
      std::unique_lock<std::mutex> lk(mu);
      cv_done.wait(lk, [&] { return remaining == 0; });
    }
  } s3_copy_pool;

  // Persistent 1-thread async launcher for CPU MoE during hybrid S3 prefill (0 pthread_create per layer!).
  struct S3CpuAsyncRunner {
    struct Job {
      M5CpuMoePool* pool = nullptr;
      const CpuMoeTask* tasks = nullptr;
      int n_tasks = 0;
      const int32_t* cell_rows = nullptr;
      const float* cell_w = nullptr;
      const float* z_in = nullptr;
      int R = 0;
      int D_lat = 0;
      int exp_ff = 0;
      float clamp_c = 0.0f;
      bool use_i8 = true;
      bool det_reduce = false;
      float* z_out = nullptr;
    };
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::thread worker;
    bool stop = false;
    bool pending = false;
    bool running = false;
    Job job{};
    std::exception_ptr exc;

    void start() {
      std::lock_guard<std::mutex> lk(mu);
      if (worker.joinable()) return;
      stop = false;
      try {
        worker = std::thread([this] { loop(); });
      } catch (const std::system_error&) {
      }
    }

    void shutdown() noexcept {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      cv_start.notify_one();
      if (worker.joinable()) worker.join();
    }

    ~S3CpuAsyncRunner() { shutdown(); }

    void loop() noexcept {
      while (true) {
        Job cur{};
        {
          std::unique_lock<std::mutex> lk(mu);
          cv_start.wait(lk, [&] { return stop || pending; });
          if (stop) return;
          cur = job;
          pending = false;
          running = true;
        }
        std::exception_ptr local_exc;
        try {
          cur.pool->execute(cur.tasks, cur.n_tasks, cur.cell_rows, cur.cell_w, cur.z_in,
                            cur.R, cur.D_lat, cur.exp_ff, cur.clamp_c, cur.use_i8, cur.det_reduce, cur.z_out);
        } catch (...) {
          local_exc = std::current_exception();
        }
        {
          std::lock_guard<std::mutex> lk(mu);
          exc = local_exc;
          running = false;
        }
        cv_done.notify_one();
      }
    }

    void submit(const Job& j) {
      if (!worker.joinable()) {
        exc = nullptr;
        try {
          j.pool->execute(j.tasks, j.n_tasks, j.cell_rows, j.cell_w, j.z_in,
                          j.R, j.D_lat, j.exp_ff, j.clamp_c, j.use_i8, j.det_reduce, j.z_out);
        } catch (...) {
          exc = std::current_exception();
        }
        return;
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        job = j;
        exc = nullptr;
        pending = true;
      }
      cv_start.notify_one();
    }

    void wait_no_throw() noexcept {
      if (!worker.joinable()) return;
      std::unique_lock<std::mutex> lk(mu);
      cv_done.wait(lk, [&] { return !pending && !running; });
    }

    void wait_and_rethrow() {
      wait_no_throw();
      std::exception_ptr e;
      {
        std::lock_guard<std::mutex> lk(mu);
        e = exc;
        exc = nullptr;
      }
      if (e) std::rethrow_exception(e);
    }
  } s3_cpu_runner;
  uint64_t s3_cache_hits = 0;
  uint64_t s3_cache_misses = 0;
  uint64_t s3_cache_promos = 0;
  struct S3ProfAcc {
    double d2h_ms = 0, hits_enq_ms = 0, cpu_ms = 0, stage_copy_ms = 0, ar_ms = 0, promo_ms = 0;
    uint64_t calls = 0;
  } s3_prof{};
  // Persistent background hot-expert promotion worker (eliminates main-thread 3.24 MB memcpy stall!)
  struct PromoJob {
    int rank = -1;
    MoeLayerWeights* moe = nullptr;
    int cand_le = -1;
    int vic_slot = -1;
    int vic_cls = -1;  // >= 0 for ragged size-class dynamic cache, -1 for uniform slab
  };
  std::mutex promo_mu;
  std::condition_variable promo_cv;
  std::condition_variable promo_done_cv;
  std::deque<PromoJob> promo_q;
  bool promo_stop = false;
  bool trunk_w_dn_neuron_major = false;  // Wave 6C-2: trunk GGUF declares mistral5.vtq_w_dn_layout = "neuron_major"
  std::thread promo_thread;
  std::atomic<bool> promo_gpu_recorded[kMaxWorld]{};
  std::atomic<int> promo_err[kMaxWorld]{};
  std::vector<int32_t> s3_e_cnt;
  std::vector<int32_t> s3_e_off;
  std::vector<int32_t> s3_cur_pos;
  std::vector<int32_t> s3_all_row;
  std::vector<float> s3_all_w;
  std::vector<uint8_t> s3_active_le;
  std::vector<CpuMoeTask> s3_cpu_tasks;
  std::vector<uint64_t> s3_res_up, s3_res_dn;
  std::vector<int32_t> s3_res_st, s3_res_row;
  std::vector<float> s3_res_w;
  std::vector<int32_t> s3_res_ff, s3_res_cell_nb;
  std::vector<uint64_t> s3_st_up, s3_st_dn;
  std::vector<int32_t> s3_st_starts, s3_st_row;
  std::vector<float> s3_st_w;
  std::vector<int32_t> s3_st_ff, s3_st_cell_nb;
  std::vector<uint64_t> s3_st_up_off, s3_st_dn_off;
  // 40GbE 2-Server RemoteAux client state (Wave 4)
  std::unique_ptr<M5RemoteAuxClient> remote_aux;
  bool remote_aux_active = false;
  uint64_t remote_res_bytes_all = 0;
  uint32_t remote_res_count_all = 0;
  bool remote_all_vram_2server = false;
  std::vector<std::vector<uint8_t>> layer_is_remote_global;  // [n_layer][E] = 1 iff global expert owned by RemoteAux
  std::vector<M5RaExecGroupDesc> s3_remote_groups;
  std::vector<int32_t> s3_remote_rows;
  std::vector<float> s3_remote_w;
  // Shortcut-MoE Lookahead Overlap state (Upgrade 3 + Wave 4: overlaps RemoteAux + CPU AVX2 MoE behind GDP/MQA mixer!)
  struct LookaheadState {
    bool active = false;
    bool cpu_kicked = false;
    bool remote_kicked = false;
    bool used_route_stream = false;
    bool used_gpu_f16_z = false;
    bool all_ranks_routed = false;
    bool remote_2slice = false;
    bool remote_z_f16_ok = false;
    bool allow_promo = false;
    int layer_idx = -1;
    int r_beg = 0;
    int r_end = 0;
    int all_r_end = 0;
    int R = 0;
    int cpu_cp = -1;
    int remote_rp = -1;
    int remote_slice_half = 0;
    std::vector<M5RaExecGroupDesc> s3_remote_groups_s0;
    std::vector<int32_t> s3_remote_rows_s0;
    std::vector<float> s3_remote_w_s0;
    std::vector<M5RaExecGroupDesc> s3_remote_groups_s1;
    std::vector<int32_t> s3_remote_rows_s1;
    std::vector<float> s3_remote_w_s1;
    std::vector<int> rank_res_les[kMaxWorld];
    std::vector<int> gpu_off_les[kMaxWorld];
    int promo_cand_le[kMaxWorld] = {};
    int promo_vic_slot[kMaxWorld] = {};
    int promo_vic_cls[kMaxWorld] = {};
  } sc_la{};
  uint2* h_ll8_ring = nullptr;
  size_t ll8_stride = 0;
  kern::Ll8Peers8 ll8_peers{};
  int cur_sync_id = 0;
  int ll8_next_slot = 0;
  bool ll8_eager_pending = false;
  std::map<GraphKey, GraphEntry> graph_cache;
  std::map<SegGraphKey, SegPassEntry> seg_graph_cache;

  // Host token embedding table (zero VRAM!) & pinned host staging buffers
  const uint8_t* h_tok_embd = nullptr;
  uint8_t* h_tok_embd_pinned = nullptr;        // Optional pinned mapped copy for 1-graph GPU-fused MtpChain+Verify
  bool gpu_emb_ready = false;
  bool fused_mtp_enabled = true;
  uint32_t tok_embd_type = 0;
  uint64_t tok_embd_row_bytes = 0;
  float* h_emb_pinned = nullptr;
  float* h_warmup_emb_pinned = nullptr;      // [kLl8MaxRows * D] dedicated async MTP warmup staging
  int32_t* h_warmup_meta_pinned = nullptr;   // [3 * kLl8MaxRows] dedicated async MTP warmup slot/pos/ver_row staging
  int32_t* h_mtp_pos_pinned = nullptr;       // [kLl8MaxRows] pinned start positions for fused MtpChain / MtpChainVerify
  bool warmup_h2d_inflight = false;
  int mask_stride_words = 0;
  int32_t* h_meta_pinned = nullptr;          // [5 * kLl8MaxRows] pinned step metadata (sids/pids/ch_*)
  uint32_t* h_mask_pinned = nullptr;         // [kLl8MaxRows * mask_stride_words] pinned grammar bitmasks
  kern::M5PenaltyDesc* h_pen_pinned = nullptr;  // [kLl8MaxRows] pinned penalty descriptors
  float* h_topk_inv_t_pinned = nullptr;      // [kLl8MaxRows] pinned per-row 1/T for GPU Z_sum
  int last_logits_r0 = 0;                    // valid cached row range [last_logits_r0, last_logits_r1) in Rk.d_logits
  int last_logits_r1 = 0;
  int load_threads = 4;

  // Optional sidecar MTP file & DFlash2 block-diffusion session
  std::unique_ptr<gguf::ModelFiles> mtp_mf;
  spec::dflash2::Session* dflash2_sess = nullptr;
  spec::dflash2::TapConfig d2_tap_cfg{};
  void* d_dflash2_tap_buf = nullptr;  // [buf_rows, d2_tap_row_layers, D] fp16 on ranks[0].dev
  int d2_tap_row_layers = spec::dflash2::kNumTapLayers;
  bool d2_want_live = false;
  bool d2_active = false;
  bool d2_tap_only = false;
  bool d2_tap_dump = false;
  int max_verify_chain = kMaxVerifyChainMtp;

  bool d2_should_commit(const SlotMeta& sm) const {
    return m5_d2_should_commit(dflash2_sess != nullptr, d_dflash2_tap_buf != nullptr,
                               d2_active, d2_tap_dump, sm.d2_invalid);
  }

  int d2_tap_slot_for_layer(int l) const {
    if (!dflash2_sess) return -1;
    for (int i = 0; i < spec::dflash2::kNumTapLayers; ++i) {
      if (d2_tap_cfg.layers[static_cast<size_t>(i)] == l) return i;
    }
    return -1;
  }

  std::vector<RankCtx> ranks;
  std::vector<SlotMeta> slots;
  std::map<int64_t, HostSnapshot> snaps;
  int64_t next_snap_id = 1;

  // Cached last verify metadata for commit_chains
  std::vector<int32_t> last_ver_slots;
  std::vector<int32_t> last_ver_offs;
  std::vector<int32_t> last_ver_lens;

  Impl(const gguf::ModelFiles& mf_in, const model::ModelBinding& mb_in, const Mistral5Config& cfg_in)
      : mf(&mf_in), hp(mb_in.hp), kinds(mb_in.kinds), ffn_kinds(mb_in.ffn_kinds), cfg(cfg_in) {}


  // Unified RAII CUDA Graph capture helper (shared across MTP warmup, fast decode/verify,
  // fused MtpChain, and fused MtpChainVerify; guarantees zero leaked graphs or stuck streams on error).
  template <typename RecordFn>
  const GraphEntry& capture_or_get_graph(const GraphKey& key, int c_beg, int c_end, RecordFn&& record_rank) {
    auto it = graph_cache.find(key);
    if (it != graph_cache.end()) return it->second;
    GraphEntry entry{};
    try {
      for (int r = c_beg; r < c_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaStreamSynchronize(Rk.stream));
        VX_CK(cudaStreamBeginCapture(Rk.stream, cudaStreamCaptureModeThreadLocal));
        cudaGraph_t g = nullptr;
        try {
          record_rank(r, Rk);
          VX_CK(cudaStreamEndCapture(Rk.stream, &g));
          VX_CK(cudaGraphInstantiate(&entry.exec[r], g, nullptr, nullptr, 0));
          VX_CK(cudaGraphDestroy(g));
          g = nullptr;
        } catch (...) {
          if (g) {
            cudaGraphDestroy(g);
          } else {
            cudaGraph_t tmp_g = nullptr;
            if (cudaStreamEndCapture(Rk.stream, &tmp_g) == cudaSuccess && tmp_g) {
              cudaGraphDestroy(tmp_g);
            }
            (void)cudaGetLastError();
          }
          throw;
        }
      }
      return graph_cache.emplace(key, entry).first->second;
    } catch (...) {
      for (int r = c_beg; r < c_end; ++r) {
        if (entry.exec[r]) {
          (void)cudaSetDevice(ranks[static_cast<size_t>(r)].dev);
          cudaGraphExecDestroy(entry.exec[r]);
          entry.exec[r] = nullptr;
        }
      }
      throw;
    }
  }

  enum class RunMode { Decode, Verify, Prefill };

  // ---- mistral5_engine_load.cu ----
  void init(bool allow_ep_aux = true);
  void invalidate_graph_cache();
  ~Impl();
  void destroy_rank(RankCtx& Rk);
  int bind_lora_slice(RankCtx& Rk, const std::string& base_name, bool is_col_slice,
                      int off, int len, int full_rows, int full_cols,
                      std::vector<uint8_t>& matched);
  void load_mqa_block(const gguf::ModelFiles& src_mf, const std::string& pfx,
                      RankCtx& Rk, MqaLayerWeights& m, std::vector<uint8_t>& lora_matched);
  void load_moe_dense_part(const gguf::ModelFiles& src_mf, const std::string& pfx,
                           RankCtx& Rk, MoeLayerWeights& m, std::vector<uint8_t>& lora_matched,
                           bool is_mtp = false, int layer_idx = -1);
  void load_rank_dense_and_scratch(RankCtx& Rk, std::vector<uint8_t>& lora_matched);
  void allocate_all_ranks_kv_cache();
  void ensure_kv_pages(int slot, int end_pos);
  void release_kv_pages(int slot, int32_t from_page = 0);
  bool set_lora_scale(const std::string& name_or_idx, float scale);
  std::vector<lora::AdapterInfo> lora_adapters() const;
  void swizzle_experts_parallel(const gguf::ModelFiles& src_mf, const std::string& pfx,
                                MoeLayerWeights& m, int le_beg, int le_count,
                                uint8_t* dst_up, uint8_t* dst_down);
  void swizzle_experts_list_parallel(const gguf::ModelFiles& src_mf, const std::string& pfx,
                                     const MoeLayerWeights& m, const std::vector<int>& les,
                                     const std::vector<uint64_t>& dst_up_offs,
                                     const std::vector<uint64_t>& dst_dn_offs,
                                     uint8_t* dst_up, uint8_t* dst_down);
  void copy_experts_raw_parallel(const gguf::ModelFiles& src_mf, const std::string& pfx,
                                 const MoeLayerWeights& m, uint8_t* dst_up, uint8_t* dst_down,
                                 int target_numa_node = -1);
  void upload_full_resident_moe_layer(RankCtx& Rk, const gguf::ModelFiles& src_mf, const std::string& pfx,
                                      MoeLayerWeights& m, std::vector<uint8_t>& tmp_up,
                                      std::vector<uint8_t>& tmp_dn, uint64_t& out_res_bytes);
  void load_rank_experts(RankCtx& Rk, uint64_t& out_total_bytes, uint64_t& out_res_bytes);
  uint64_t compute_rank_remote_aux_lead_reserve(int r) const;
  uint64_t compute_rank_base_exp_budget(const RankCtx& Rk, uint64_t* out_phys_bud = nullptr) const;
  void load_all_ranks_with_remote_aux(uint64_t& out_total_bytes, uint64_t& out_local_res_bytes,
                                      uint64_t& out_remote_res_bytes, bool& out_any_local_ram_offload);
  void ensure_dsa_graph_scratch(RankCtx& Rk);
  void ensure_dsa_scratch(RankCtx& Rk, int R);
  void ensure_wy_scratch(RankCtx& Rk, int T);
  size_t lazy_prefill_scratch_reserve_bytes(const RankCtx& Rk) const;
  bool ensure_vtq_f16_scratch(RankCtx& Rk, bool need_h_rot = true);
  int open_slot();
  void close_slot(int slot);
  void pp_tail_open_slot(int slot);
  void pp_tail_close_slot(int slot);
  std::vector<M5PpLayerDesc> build_pp_layer_descs(uint64_t& out_lm_head_bytes) const;
  M5PpNodeTopology probe_local_pp_topology(const std::vector<int>& devs) const;
  void init_stage_collectives_and_handoffs(bool p2p_disabled, bool p2p_force_pcie, bool launch_blocking, bool ll8_env_on);
  void free_pp_multi_resources() noexcept;

  // ---- mistral5_engine_collectives.cu ----
  void prof_begin();
  void prof_end(double& dst_ms);
  void prof_print(const char* tag);
  void vxp_init();
  void vxp_destroy() noexcept;
  void vxp_begin_step(bool is_prefill);
  void vxp_rec_beg(int layer_idx, VxpGpuSlot slot);
  void vxp_rec_beg_aux_rank(int layer_idx, int ar);
  void vxp_rec_end(int layer_idx, VxpGpuSlot slot);
  void vxp_rec_end_nothrow(int layer_idx, VxpGpuSlot slot) noexcept;
  void vxp_finish_step(const char* tag, int R, int n_layers, int n_moe_layers, bool is_prefill);
  void vxp_print_acc(const char* tag, VxpAcc& acc);
  void vxp_flush_all();
  bool det_mode() const;
  bool can_use_ll8(int64_t n_elems, int stage_id = -1) const;
  M5CollectivePlan plan_fused_ar(M5CollectiveOp op, int R, int stage_id = -1) const;
  void begin_ll8_pass(int stage_id = -1);
  void allreduce_ar_buf(int64_t n_elems, bool force_f32 = false, int stage_id = 1);
  void sp_prefill_ar_wide_res_to_ffn(int r_beg, int r_end, int l, int R, int stage_id = -1);
  void sp_prefill_ar_wide_res_to_next(int r_beg, int r_end, int l, bool is_ffn_wr, int R, int stage_id = -1);
  void sp_prefill_local_wide_res_to_next(int r_beg, int r_end, int l, int R, int stage_id = -1);
  void sp_prefill_rs_moe_buf(int r_beg, int r_end, int l, int R, int stage_id = -1);
  bool try_run_resident_moe_cublas_prefill(int R, int layer_idx, int r_beg, int r_end, int stage_id = -1);
  bool try_eager_fused_ar_wide_res_to_ffn(int r_beg, int r_end, int stage_id, int l, int R);
  bool try_eager_fused_ar_wide_res_to_next(int r_beg, int r_end, int stage_id, int l, bool is_ffn_wr, int R);
  bool try_eager_fused_ar_moe_routed_norm(int r_beg, int r_end, int stage_id, int layer_idx, bool is_mtp, int R);
  bool try_eager_fused_ar_mtp_add2_norm(int r_beg, int r_end, int stage_id, int R);
  bool try_eager_fused_ar_mtp_copy_norm(int r_beg, int r_end, int stage_id, int R);
  void allgather_seg_route(int r_beg, int r_end, int R, int stage_id = -1);
  void enqueue_seg_route_shard_rank(RankCtx& Rk, const MoeLayerWeights& m, const float* x_in, int R,
                                    bool use_det, cudaStream_t s, void* q8_scratch, kern::CublasCtx* cb);
  void gather_embeddings_to_gpus(const std::vector<int32_t>& tokens, int r_beg = 0, int r_end = -1,
                                 bool use_s1_buf = false);
  void handoff_s0_to_s1_direct(int R);
  void handoff_s0_to_s1_pipe(int R, int b, bool b_s0_used);
  void prepare_gpu_shapes(const LogitShapeRow* shapes, int R, int row_off,
                          bool& any_mask, bool& any_pen, bool& any_temp);
  void upload_rank_mask_slice(RankCtx& Rk, int R);
  void merge_global_topk_rows(int R, int K_fetch, int K_out, int row_off,
                              std::vector<TopKRow>& topk_out, std::vector<int32_t>& argmax_out,
                              bool has_stats = false);
  bool fetch_last_lm_logits_row(int row_idx, std::vector<float>& out_logits);
  void run_lm_head(const float* const* h_in_per_rank, int n_rows, bool want_logits,
                   std::vector<int32_t>& argmax_out, std::vector<std::vector<float>>* logits_out,
                   int top_k = 0, const LogitShapeRow* shapes = nullptr,
                   std::vector<TopKRow>* topk_out = nullptr,
                   std::vector<float>* argmax_prob_out = nullptr);
  void apply_lora(RankCtx& Rk, int slot, const float* x, int ldx, float* y, int ldy, int R);
  void launch_linear(RankCtx& Rk, const DevMatrix& W, const float* X, float* Y,
                     int R, int ld_x, int ld_y, bool add_to_y, bool det, bool use_q8_scratch = true);
  void enqueue_gdp_qkv_ab(RankCtx& Rk, const GdpLayerWeights& g, int R, bool det);
  void enqueue_mqa_qkv_idx(RankCtx& Rk, const MqaLayerWeights& m, int R, bool det, bool kv_only = false);
  void trace_streams_row0(const char* tag, int stage_id = 0);

  // ---- mistral5_engine_moe.cu ----
  void start_promo_worker();
  void stop_promo_worker();
  void reap_rank_promo(RankCtx& Rk, bool block);
  void run_mqa_dsa(int R, int max_kv_len, bool is_prefill_single, int pf_slot, int pf_pos0,
                   int n_kv_layers_unused, int kv_l, bool is_mtp, int r_beg = 0, int r_end = -1,
                   int stage_id = 1, bool skip_ar = false);
  void enqueue_resident_moe_routed_chunk(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                         int r0, int rb, bool use_det, bool route_ready = false);
  void enqueue_resident_moe_vtq_body(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                     int r0, int rb, bool use_det, bool use_pf_f16);
  bool enqueue_shared_expert_concurrent(RankCtx& Rk, const MoeLayerWeights& m, int R, bool det);
  void enqueue_resident_moe_rank(int r, int R, int layer_idx, bool is_mtp, bool use_ll8, int& sync_id,
                                 int ep_sid = -1);
  void begin_sc_lookahead(int R, int layer_idx, int r_beg, int r_end);
  void kick_sc_lookahead_cpu_moe();
  void cancel_sc_lookahead() noexcept;
  void run_latent_moe(int R, int layer_idx, bool is_mtp, int r_beg = 0, int r_end = -1, int stage_id = 1,
                      bool sp_pf = false);

  // ---- mistral5_engine_decode.cu ----
  void enqueue_wide_res_write_and_next(RankCtx& Rk, const WideResWeights& wr,
                                       const float* u1, const float* u2,
                                       int next_l, int R);
  bool enqueue_rank_fused_ar_wide_res_to_ffn(RankCtx& Rk, const LayerWeights& lw, int R, int& sync_id);
  bool enqueue_rank_fused_ar_wide_res_to_next(RankCtx& Rk, const WideResWeights& wr, int next_l, int R, int& sync_id);
  void mtp_warmup_kv_pairs_graph(FastPassKind gkind, const std::vector<int32_t>& tokens,
                                 const std::vector<int32_t>& slot_ids,
                                 const std::vector<int32_t>& mtp_pos_ids,
                                 const std::vector<int32_t>* ver_row_ids = nullptr);
  void mtp_warmup_kv_pairs(const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& slot_ids,
                           const std::vector<int32_t>& mtp_pos_ids,
                           const float* const* h_prev_per_rank);
  void run_trunk_stage_body(int stage_id, RunMode mode, int R, int max_kv_len, int n_chains,
                            int pf_slot, int pf_pos0);
  bool can_use_segmented_graphs(RunMode mode, int R) const;
  void run_trunk_stage_body_segmented_graphs(RunMode mode, int R, int max_kv_len, int n_chains);
  void run_trunk_chunk(RunMode mode, const std::vector<int32_t>& tokens,
                       const std::vector<int32_t>& slot_ids, const std::vector<int32_t>& pos_ids,
                       const std::vector<int32_t>& chain_slots, const std::vector<int32_t>& chain_offs,
                       const std::vector<int32_t>& chain_lens, int pf_slot, int pf_pos0);
  void prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
               std::vector<float>* logits_out, int32_t* argmax_out,
               bool want_all_logits, std::vector<std::vector<float>>* all_logits_out);
  bool compute_embedding(const std::vector<int32_t>& tokens, std::vector<float>& out_vec, std::string& err);
  void enqueue_mqa_dsa_rank(int r, int R, bool need_sparse, int n_kv_layers, int kv_l, bool is_mtp,
                            const int32_t* pos_ids_override = nullptr,
                            const int32_t* slot_ids_override = nullptr);
  void enqueue_mtp_single_step_rank(int r, int R, bool use_trunk_h, bool need_sparse,
                                    const int32_t* pos_ids_override, int& sync_id,
                                    const int32_t* slot_ids_override = nullptr);
  void enqueue_fast_pass_rank(int r, FastPassKind kind, int R, int n_chains, bool need_sparse,
                              bool want_logits, bool has_mask, int top_k = 0, bool has_temp = false);
  void run_fast_graph_pass(FastPassKind kind, const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& sids, const std::vector<int32_t>& pids,
                           const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                           const std::vector<int32_t>& ch_lens, int max_kv_len, bool want_logits,
                           std::vector<int32_t>& argmax_out, std::vector<std::vector<float>>* logits_out,
                           int top_k = 0, const LogitShapeRow* shapes = nullptr,
                           std::vector<TopKRow>* topk_out = nullptr,
                           std::vector<float>* argmax_prob_out = nullptr);
  void decode_batch(const std::vector<StepRowIn>& rows, StepOut& out);
  void start_pp_workers();
  void stop_pp_workers() noexcept;
  void pp_fail_wave(std::exception_ptr e) noexcept;
  void pp_stage_worker_loop(int stage_id) noexcept;
  void pp_tx_worker_loop() noexcept;
  void handoff_stage_to_next_direct(int stage_id, int R);
  void prefill_multistage_pp(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
                             std::vector<float>* logits_out, int32_t* argmax_out,
                             bool want_all_logits, std::vector<std::vector<float>>* all_logits_out);
  void decode_batch_multistage_pp(const std::vector<StepRowIn>& rows, StepOut& out);
  void pp_tail_begin_wave(int slot);
  void pp_tail_submit_mb(int slot, int pos0, int cb, const void* streams_data, bool is_f16,
                         bool is_final, bool want_last_logits, bool want_argmax,
                         bool want_all_logits, const int32_t* tokens = nullptr);
  void pp_tail_finish_wave(int32_t* argmax_out, std::vector<float>* last_logits_out,
                           std::vector<std::vector<float>>* all_logits_out,
                           std::vector<float>* stage_ms_out);
  void pp_tail_decode_batch(const std::vector<StepRowIn>& rows, const std::vector<int32_t>& pos_ids,
                            const void* streams_data, bool is_f16, StepOut& out);
  void pp_tail_verify_chains(const std::vector<ChainVerifyIn>& chains,
                             const std::vector<int32_t>& pos_ids,
                             const std::vector<int32_t>& ch_slots,
                             const std::vector<int32_t>& ch_offs,
                             const std::vector<int32_t>& ch_lens,
                             const void* streams_data, bool is_f16,
                             std::vector<ChainVerifyOut>& out);
  void pp_tail_commit_chains(const std::vector<ChainCommitIn>& commits);
  void pp_head_prefill_wave(int slot, int pos0, const int32_t* tokens, int n_tokens, int mb_rows,
                            const Mistral5Engine::PpHeadMbCallback& on_mb);
  void pp_head_decode_batch(const std::vector<int32_t>& req_slots, const std::vector<int32_t>& pos_ids,
                            const std::vector<int32_t>& tokens,
                            std::vector<uint8_t>& out_streams, bool& out_is_f16);
  void pp_head_verify_chains(const std::vector<int32_t>& tokens, const std::vector<int32_t>& pos_ids,
                             const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                             const std::vector<int32_t>& ch_lens,
                             std::vector<uint8_t>& out_streams, bool& out_is_f16);
  void pp_head_commit_chains(const std::vector<ChainCommitIn>& commits);
  void flush_pending_head_commits();
  bool run_pp_stage_graph_body(int stage_id, RunMode mode, int R, int max_kv_len, int n_chains);

  // ---- mistral5_engine_spec.cu ----
  void mtp_draft_batch_impl(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                            bool use_trunk_h, bool want_logits, int top_k,
                            const LogitShapeRow* shapes,
                            std::vector<std::vector<float>>* logits_out,
                            std::vector<TopKRow>* topk_out,
                            std::vector<int32_t>& argmax_out,
                            std::vector<float>* argmax_prob_out = nullptr);
  void mtp_draft_batch(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                       bool use_trunk_h, bool want_logits,
                       std::vector<std::vector<float>>& logits_out,
                       std::vector<int32_t>& argmax_out,
                       std::vector<float>* argmax_prob_out = nullptr);
  void mtp_draft_batch_shaped(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                              bool use_trunk_h, int top_k,
                              const std::vector<LogitShapeRow>& shapes,
                              std::vector<TopKRow>& topk_out,
                              std::vector<int32_t>& argmax_out,
                              std::vector<float>* argmax_prob_out = nullptr);
  bool mtp_draft_chain_greedy(int sl, int32_t root_token, int depth,
                              std::vector<int32_t>& draft_toks_out,
                              std::vector<float>* draft_probs_out = nullptr);
  bool mtp_draft_chain_sampled(int sl, int32_t root_token, int depth,
                               int32_t root_pos, uint64_t seed,
                               float temperature, int top_k, float top_p, float min_p,
                               std::vector<int32_t>& draft_toks_out,
                               std::vector<std::vector<int32_t>>& dist_toks_out,
                               std::vector<std::vector<double>>& dist_probs_out);
  bool mtp_chain_and_verify_greedy(int sl, int32_t root_token, int depth, int verify_top_k,
                                   std::vector<int32_t>& draft_toks_out, ChainVerifyOut& vout);
  bool mtp_chain_and_verify_greedy_batch(const std::vector<int>& req_slots,
                                         const std::vector<int32_t>& root_tokens,
                                         int depth, int verify_top_k,
                                         std::vector<std::vector<int32_t>>& draft_toks_out,
                                         std::vector<ChainVerifyOut>& vout);
  void verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out);
  void commit_chains(const std::vector<ChainCommitIn>& commits);
  int64_t snapshot_slot(int slot);
  bool restore_slot(int64_t snap_id, int slot);
  uint64_t snapshot_host_bytes(int64_t snap_id) const;
  bool dflash2_draft_batch(const std::vector<DFlash2DraftReq>& reqs,
                           std::vector<std::vector<int32_t>>& out_tokens,
                           std::vector<std::vector<float>>& out_q,
                           std::vector<uint8_t>& out_handled,
                           std::vector<std::vector<int32_t>>* out_topi);
  float dmtp_min_t1_p(bool is_relaxed) const;
  void dmtp_note_skip_low_t1();
  bool dmtp_kick_async(int slot, int32_t root_token, int32_t t1_token);
  bool dmtp_propose_chain(int slot, int32_t root_token, int32_t t1_token, float t1_prob,
                          int cap, int32_t eos_token, bool is_relaxed,
                          std::vector<int32_t>& out_ext_tokens,
                          std::vector<float>& out_ext_q,
                          std::vector<int32_t>* out_topi,
                          bool return_all_raw);
  int replay_mtphid_from_d2tap_list(const std::string& list_path);
  int run_kcheck();

};

}  // namespace vx::mistral5::vtq_mod
