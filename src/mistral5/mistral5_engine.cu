// Mistral 5 / NemoChonk Volta sm_70 execution engine (multi-GPU TP+EP, S3 VRAM/RAM routed expert offload,
// fast chunked WY GDP + FlashAttention NoPE MQA + DSA topk=2048 prefill, and native mistral5_mtp depth=3).
#include "mistral5/mistral5_engine.h"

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
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/prctl.h>
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "gguf/gguf.h"
#include "kern/kcommon.cuh"
#include "mistral5/mistral5_cpu_moe.h"
#include "mistral5/mistral5_env.h"
#include "mistral5/mistral5_ep_aux.h"
#include "mistral5/mistral5_kernels.cuh"
#include "model/qwen4exp.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/vtq.h"
#include "spec/dflash2_bridge.h"

namespace vx::mistral5 {
namespace {

constexpr int kMaxWorld = 8;
constexpr int kMaxVerifyChainMtp = 4;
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

const gguf::TensorInfo* find_role(const gguf::ModelFiles& mf, const std::string& prefix,
                                  const std::string& role, bool required = true) {
  if (const auto* t = mf.tensor(prefix + role + ".weight")) return t;
  if (const auto* t = mf.tensor(prefix + role)) return t;
  if (required) fail("mistral5: missing required tensor '{}{}'", prefix, role);
  return nullptr;
}

const gguf::TensorInfo* find_role_any(const gguf::ModelFiles& mf, const std::string& prefix,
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

bool is_supported_linear_ggml_type(uint32_t type) {
  return type == static_cast<uint32_t>(GgmlType::F32) ||
         type == static_cast<uint32_t>(GgmlType::F16) ||
         type == static_cast<uint32_t>(GgmlType::BF16) ||
         type == static_cast<uint32_t>(GgmlType::Q8_0);
}

void require_linear_type(const gguf::TensorInfo* t, const char* what) {
  if (!t) fail("mistral5: null tensor pointer for {}", what);
  if (!is_supported_linear_ggml_type(t->type)) {
    fail("mistral5: unsupported linear weight type {} ({}) for tensor '{}' ({}); supported: F32, F16, BF16, Q8_0",
         ggml_type_name(t->type), t->type, t->name, what);
  }
}

uint64_t row_bytes_checked(uint32_t type, int cols, const char* what) {
  const auto rb = ggml_tensor_bytes(type, static_cast<uint64_t>(cols));
  if (!rb || *rb == 0) {
    fail("mistral5: unsupported type {} or unaligned cols {} for {}", ggml_type_name(type), cols, what);
  }
  return *rb;
}

std::vector<float> dequant_tensor_f32_host(const gguf::ModelFiles& mf, const gguf::TensorInfo* t) {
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

struct DevMatrix {
  void* ptr = nullptr;
  uint32_t type = 0;
  int rows = 0;
  int cols = 0;
  size_t bytes = 0;
};

void free_dev(void*& p) {
  if (p) {
    cudaFree(p);
    p = nullptr;
  }
}

void free_dev_mat(DevMatrix& m) {
  free_dev(m.ptr);
  m = {};
}

// Parallel host Q8_0 -> Volta Q8S repack (0 B extra VRAM, bit-exact weights, 892 GB/s coalesced HBM2!).
// Supports ANY cols % 128 == 0:
//   - Every 8 consecutive Q8_0 blocks (256 elems = 272 B) -> [256 B int8 qs][16 B 8xfp16 d]
//   - Optional trailing 4 Q8_0 blocks (128 elems = 136 B) -> [128 B int8 qs][8 B 4xfp16 d]
void pack_q8_0_to_q8s(const uint8_t* src, uint8_t* dst, int rows, int cols, int n_threads) {
  const int nsteps = cols >> 8;
  const bool has_tail128 = ((cols & 255) == 128);
  const size_t row_bytes = static_cast<size_t>(nsteps) * 272ULL + (has_tail128 ? 136ULL : 0ULL);
  auto worker = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const uint8_t* srow = src + static_cast<size_t>(r) * row_bytes;
      uint8_t* drow = dst + static_cast<size_t>(r) * row_bytes;
      for (int st = 0; st < nsteps; ++st) {
        const uint8_t* sb = srow + static_cast<size_t>(st) * 272ULL;
        uint8_t* db = drow + static_cast<size_t>(st) * 272ULL;
        for (int b = 0; b < 8; ++b) {
          std::memcpy(db + b * 32, sb + b * 34 + 2, 32);
          std::memcpy(db + 256 + b * 2, sb + b * 34, 2);
        }
      }
      if (has_tail128) {
        const uint8_t* sb = srow + static_cast<size_t>(nsteps) * 272ULL;
        uint8_t* db = drow + static_cast<size_t>(nsteps) * 272ULL;
        for (int b = 0; b < 4; ++b) {
          std::memcpy(db + b * 32, sb + b * 34 + 2, 32);
          std::memcpy(db + 128 + b * 2, sb + b * 34, 2);
        }
      }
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

uint16_t host_f32_to_f16(float f) {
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

DevMatrix upload_row_slice(const gguf::ModelFiles& mf, const gguf::TensorInfo* t,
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

DevMatrix upload_col_slice(const gguf::ModelFiles& mf, const gguf::TensorInfo* t,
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

float* upload_f32_slice(const std::vector<float>& vec, int off, int count) {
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

float* upload_f32_tensor(const gguf::ModelFiles& mf, const gguf::TensorInfo* t, int off = 0, int count = -1) {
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

WideResWeights precompute_wide_res(const gguf::ModelFiles& mf, const std::string& prefix,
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
  float* ffn_norm = nullptr;
  float* sc_norm = nullptr;
  DevMatrix gate_inp;     // [512, D] F32
  float* exp_bias = nullptr;  // [512] F32
  DevMatrix routed_down;  // [768, D] Q8_0
  float* routed_norm = nullptr;  // [768] F32
  DevMatrix routed_up;    // [D, 768] Q8_0
  DevMatrix sh_up;        // [SF_l, D] Q8_0
  DevMatrix sh_down;      // [D, SF_l] Q8_0

  int vtype_up = 0;
  int vtype_down = 0;
  size_t up_exp_bytes = 0;
  size_t down_exp_bytes = 0;
  int e0 = 0;
  int E_l = 0;
  int n_res = 0;          // number of VRAM cache slots in d_up_slab / d_down_slab
  uint8_t* d_up_slab = nullptr;
  uint8_t* d_down_slab = nullptr;
  uint8_t* h_up_raw = nullptr;     // [E_l * up_exp_bytes] NUMA-interleaved canonical VTQ in host RAM (when n_res < E_l)
  uint8_t* h_down_raw = nullptr;   // [E_l * down_exp_bytes] NUMA-interleaved canonical VTQ in host RAM (when n_res < E_l)
  size_t h_up_raw_bytes = 0;
  size_t h_down_raw_bytes = 0;
  std::vector<int32_t> vram_slot;     // [E_l]: -1 if RAM-only, [0..n_res) if resident in d_up_slab[slot] (empty => static [0..n_res))
  std::vector<int32_t> slot_exp;      // [n_res]: local expert id in each VRAM slot (-1 while promotion overwrites slot)
  std::vector<uint32_t> exp_hits;     // [E_l]: LFU access frequency (aged periodically)
  std::vector<uint64_t> exp_last_used;  // [E_l]: LRU timestamp
  uint64_t cache_tick = 0;

  const uint8_t* dev_up(int le) const {
    if (!d_up_slab || le < 0 || le >= E_l) return nullptr;
    const int slot = vram_slot.empty() ? (le < n_res ? le : -1) : vram_slot[static_cast<size_t>(le)];
    return (slot >= 0) ? (d_up_slab + static_cast<size_t>(slot) * up_exp_bytes) : nullptr;
  }
  const uint8_t* dev_down(int le) const {
    if (!d_down_slab || le < 0 || le >= E_l) return nullptr;
    const int slot = vram_slot.empty() ? (le < n_res ? le : -1) : vram_slot[static_cast<size_t>(le)];
    return (slot >= 0) ? (d_down_slab + static_cast<size_t>(slot) * down_exp_bytes) : nullptr;
  }
  const uint8_t* host_up_raw(int le) const {
    return (h_up_raw && le >= 0 && le < E_l) ? (h_up_raw + static_cast<size_t>(le) * up_exp_bytes) : nullptr;
  }
  const uint8_t* host_down_raw(int le) const {
    return (h_down_raw && le >= 0 && le < E_l) ? (h_down_raw + static_cast<size_t>(le) * down_exp_bytes) : nullptr;
  }
};

struct MqaLayerWeights {
  float* attn_norm = nullptr;
  DevMatrix attn_q;       // [Q_l * 256, D]
  DevMatrix attn_k;       // [256, D]
  DevMatrix attn_v;       // [256, D]
  DevMatrix attn_output;  // [D, Q_l * 256]
  DevMatrix idx_q_b;      // [512, D]
  DevMatrix idx_k;        // [128, D]
  DevMatrix idx_proj;     // [4, D]
  float* idx_q_norm_w = nullptr;
  float* idx_q_norm_b = nullptr;
  float* idx_k_norm_w = nullptr;
  float* idx_k_norm_b = nullptr;
};

struct GdpLayerWeights {
  float* attn_norm = nullptr;
  bool qkv_fused = false;
  bool qkv_gate_fused = false;  // true => qkv_w packs [q, k, v, attn_gate] = H_l * 768 rows
  DevMatrix qkv_w;        // [H_l * 768, D] when qkv_gate_fused, or [H_l * 704, D] when qkv_fused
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
  float* norm_e = nullptr;
  float* norm_h = nullptr;
  DevMatrix proj;      // [D, 2*D]
  MqaLayerWeights mqa;
  MoeLayerWeights moe;
  float* final_norm = nullptr;
};

struct RankCtx {
  int rank = 0;
  int dev = 0;
  bool dev_initialized = false;
  cudaStream_t stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaStream_t promo_stream = nullptr;
  cudaEvent_t ar_ready[2] = {};
  cudaEvent_t ar_done[2] = {};
  cudaEvent_t copy_done[2] = {};
  cudaEvent_t stage_free[2] = {};
  cudaEvent_t h2d_stage_done[2] = {};
  bool h2d_stage_inflight[2] = {false, false};
  cudaEvent_t meta_done[2] = {};
  int meta_parity = 0;
  bool meta_inflight[2] = {false, false};
  cudaEvent_t router_ready = nullptr;
  cudaEvent_t d2h_ready = nullptr;
  cudaEvent_t promo_done = nullptr;
  cudaEvent_t compute_done = nullptr;
  cudaEvent_t cpu_h2d_done[2] = {};
  bool cpu_h2d_inflight[2] = {false, false};
  int cpu_out_parity = 0;
  cudaEvent_t emb_done = nullptr;
  bool emb_inflight = false;
  cudaEvent_t warmup_h2d_done = nullptr;
  cudaEvent_t host_ar_h2d_done = nullptr;
  cudaEvent_t pp_s0_done[2] = {};
  cudaEvent_t pp_s1_recv[2] = {};
  cudaEvent_t pp_s1_read_done[2] = {};
  cudaEvent_t pp_s1_mtp_done = nullptr;
  float* d_pp_streams[2] = {};  // [pp_buf_rows, 3, D] double-buffered PP handoff scratch (R0 & S1 lead)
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
  MtpWeights mtp;

  // Per-slot state pools
  float* d_gdp_S = nullptr;         // [max_req, n_gdp, H_l, 64, 128]
  float* d_gdp_conv = nullptr;      // [max_req, n_gdp, 3, H_l * 704]
  void* d_kv_k = nullptr;           // [max_req, n_mqa, max_ctx, 256] (FP16 or FP32)
  void* d_kv_v = nullptr;           // [max_req, n_mqa, max_ctx, 256]
  void* d_idx_k = nullptr;          // [max_req, n_mqa, max_ctx, 128]
  float* d_slot_h_final = nullptr;  // [max_req, D]
  float* d_slot_h_mtp = nullptr;    // [max_req, D]
  void* d_mtp_kv_k = nullptr;       // [max_req, 1, max_ctx, 256]
  void* d_mtp_kv_v = nullptr;       // [max_req, 1, max_ctx, 256]
  void* d_mtp_idx_k = nullptr;      // [max_req, 1, max_ctx, 128]

  // Speculative verify temporary state pools (sized for max_verify_chains * max_chain_len)
  int max_ver_chains = 0;
  float* d_gdp_S_ver = nullptr;     // [max_ver_chains, kMaxVerifyChain, n_gdp, H_l, 64, 128]
  float* d_gdp_conv_ver = nullptr;  // [max_ver_chains, kMaxVerifyChain, n_gdp, 3, H_l * 704]
  float* d_h_final_ver = nullptr;   // [max_ver_chains * kMaxVerifyChain, D]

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
  float* d_ar_f32[2] = {};          // [buf_rows, D_lat + D]
  void* d_q8_x = nullptr;           // [buf_rows, max_K / 32 * 36]
  float* d_wy_ws = nullptr;         // GDP WY workspace (allocated lazily on first prefill)
  size_t wy_ws_floats = 0;

  // MoE execution scratch
  kern::VtqAct128* d_z_xq = nullptr;  // [buf_rows, D_lat / 128]
  float* d_z_rot_f32 = nullptr;       // [buf_rows, D_lat] (exact mode)
  __half* d_z_rot_f16 = nullptr;      // [buf_rows, D_lat] (lazy prefill 32-cell HMMA)
  float* d_exp_h = nullptr;           // [max_batch_cells, exp_ff]
  kern::VtqAct128* d_exp_hq = nullptr; // [max_batch_cells, exp_ff / 128]
  float* d_exp_h_rot = nullptr;       // [max_batch_cells, exp_ff] (exact mode)
  __half* d_exp_h_rot_f16 = nullptr;  // [max_batch_cells, exp_ff] (lazy prefill 32-cell HMMA)
  bool vtq_f16_tried = false;
  float* d_exp_cell_out = nullptr;    // [det_cells_cap, D_lat]
  int max_cells_cap = 0;
  int det_cells_cap = 0;
  uint64_t* d_exp_ptrs_up = nullptr;
  uint64_t* d_exp_ptrs_down = nullptr;
  int32_t* d_exp_starts = nullptr;
  int32_t* d_exp_cell_row = nullptr;
  float* d_exp_cell_w = nullptr;
  int32_t* d_exp_counts = nullptr;    // [2] = {ng, n_cells} (GPU-side resident MoE!)

  // Zero-fence LL8 Direct-PUSH AllReduce ring & epoch counter
  uint2* d_ll8_ring = nullptr;        // [4][W][ll8_stride] (VRAM if p2p_all, mapped host ptr if host ring)
  bool owns_ll8_ring = false;
  uint32_t* d_ll8_epoch = nullptr;    // [1] monotonically incremented inside graph / pass

  // Fused Q8S LM head argmax Stage-1 block scratch ([16, 1024])
  float* d_lm_blk_val = nullptr;
  int32_t* d_lm_blk_idx = nullptr;
  float* d_lm_blk_zsum = nullptr;

  // S3 Offload double-buffered staging & async promotion buffers (only allocated when offloading active)
  int stage_slots_per_buf = 0;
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
  float* d_cpu_z_out = nullptr;
  float* h_cpu_z_in = nullptr;
  float* h_cpu_z_out[2] = {};

  // Small metadata, logits, and zero-copy GPU Top-K / grammar / penalty buffers
  int32_t* d_slot_ids = nullptr;
  int32_t* d_pos_ids = nullptr;
  int32_t* d_chain_slots = nullptr;
  int32_t* d_chain_offs = nullptr;
  int32_t* d_chain_lens = nullptr;
  const uint8_t* d_tok_embd = nullptr;    // Mapped pinned host token_embd ptr (0 B VRAM!)
  float* d_emb_ver = nullptr;             // [kLl8MaxRows, D] fused MtpChain+Verify embedding buffer
  int32_t* d_mtp_pos_ids = nullptr;       // [1] GPU-incremented MTP position inside fused graph
  int32_t* d_mtp_chain_toks = nullptr;    // [kLl8MaxRows]
  float* d_mtp_chain_probs = nullptr;     // [kLl8MaxRows]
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
  float* h_topk_vals = nullptr;
  int32_t* h_topk_ids = nullptr;
  int32_t* h_topk_cnt = nullptr;
  // Double-buffered pinned offload/overflow expert metadata (eliminates pageable cudaMemcpyAsync stalls!)
  uint64_t* h_exp_ptrs_up[2] = {};
  uint64_t* h_exp_ptrs_down[2] = {};
  int32_t* h_exp_starts[2] = {};
  int32_t* h_exp_cell_row[2] = {};
  float* h_exp_cell_w[2] = {};
};

struct SlotMeta {
  bool active = false;
  int pos = 0;
  int mtp_draft_pos = 0;
  int mtp_kv_pos = 0;
  bool has_h_final = false;
};

struct HostSnapshot {
  int pos = 0;
  bool has_h_final = false;
  // Per-rank flat copies of live slot state (GDP S, conv, KV K/V, Idx K, h_final, MTP KV)
  std::vector<std::vector<uint8_t>> gdp_S;
  std::vector<std::vector<uint8_t>> gdp_conv;
  std::vector<uint8_t> kv_k;
  std::vector<uint8_t> kv_v;
  std::vector<uint8_t> idx_k;
  std::vector<uint8_t> h_final;
  std::vector<uint8_t> mtp_kv_k;
  std::vector<uint8_t> mtp_kv_v;
  std::vector<uint8_t> mtp_idx_k;
};

constexpr int kLl8MaxRows = 16;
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
};

struct GraphKey {
  int kind = 0;
  int R = 0;
  int n_chains = 0;
  int sparse = 0;
  int want_logits = 0;
  int has_mask = 0;
  bool operator<(const GraphKey& o) const {
    if (kind != o.kind) return kind < o.kind;
    if (R != o.R) return R < o.R;
    if (n_chains != o.n_chains) return n_chains < o.n_chains;
    if (sparse != o.sparse) return sparse < o.sparse;
    if (want_logits != o.want_logits) return want_logits < o.want_logits;
    return has_mask < o.has_mask;
  }
};

struct GraphEntry {
  cudaGraphExec_t exec[kMaxWorld] = {};
};

}  // namespace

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
  bool kv_is_f32 = false;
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
  int s0_end() const { return pp_hybrid ? 1 : tp_end(); }
  bool can_fused_mtp_draft() const {
    return fused_mtp_enabled && mtp_graphs_enabled && gpu_emb_ready && (mtp_mf != nullptr) && !dflash2_sess;
  }
  bool can_fused_mtp_verify() const {
    return fused_mtp_enabled && graphs_enabled && gpu_emb_ready && (mtp_mf != nullptr) && !dflash2_sess &&
           (!pp_hybrid || pp_p2p_handoff);
  }
  bool trace_on = false;
  bool prof_on = false;
  bool emb_inflight = false;
  struct ProfAcc {
    double wide_res = 0, gdp_proj = 0, gdp_ssm = 0, mqa_proj = 0, mqa_attn = 0;
    double dense_ffn = 0, moe_route = 0, moe_shared = 0, moe_vtq = 0, allreduce = 0, lm_head = 0;
    int calls = 0;
    void reset() { *this = {}; }
  } prof{};
  cudaEvent_t prof_e0 = nullptr, prof_e1 = nullptr;
  int ar_parity = 0;
  bool ar_buf_in_use[2] = {false, false};
  bool host_ar_h2d_inflight = false;
  bool all_resident = false;
  bool mtp_all_resident = false;
  bool mtp_graphs_enabled = false;
  bool ll8_enabled = false;
  bool ll8_is_host = false;
  int ll8_pack_mode = 0;  // 0 = FP32, 1 = FP16 pair, 2 = warp-scaled INT16 Q16, 3 = BF16 pair, 4 = LL128_BF16
  int vtq_grouped_min_r = 9;  // R >= vtq_grouped_min_r uses HMMA grouped VTQ kernel (env VX_M5_VTQ_GROUPED_MIN_R)
  bool router_f16 = false;
  bool vtq_prefill_f16 = true;
  bool graphs_enabled = false;
  // S3 Hybrid CPU MoE + Dynamic LFU/LRU VRAM Cache controls & reusable host scratch
  std::unique_ptr<M5CpuMoePool> cpu_moe;
  bool cpu_moe_enabled = true;
  bool cpu_moe_i8 = true;
  bool dynamic_cache_enabled = true;
  bool cache_stats_on = false;
  bool prof_s3_on = false;
  int prefill_cpu_pct = 74;  // auto default overwritten per topology & CPU core count unless VX_M5_PREFILL_CPU_PCT is set
  bool prefill_cpu_pct_explicit = false;
  int prefill_cpu_max_cells = 10500;  // auto cell-count budget per layer (tuned for T=32 decode-once AVX2 CPU MoE!)
  bool prefill_cpu_max_cells_explicit = false;
  static constexpr int kS3HybridMinR = 64;  // keep decode/batch-MTP verify (R < 64) 100% CPU-MoE, hybrid PCIe+CPU for prefill (R >= 64)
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

    void copy_part(int part) const noexcept {
      const int k0 = (part * ob) / total_parts;
      const int k1 = ((part + 1) * ob) / total_parts;
      const size_t ub = moe->up_exp_bytes;
      const size_t db = moe->down_exp_bytes;
      for (int k = k0; k < k1; ++k) {
        const int le = les[k];
        std::memcpy(dst_up + static_cast<size_t>(k) * ub, moe->host_up_raw(le), ub);
        std::memcpy(dst_dn + static_cast<size_t>(k) * db, moe->host_down_raw(le), db);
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
                    uint8_t* h_up, uint8_t* h_dn) noexcept {
      if (n_exp <= 0) return;
      const int n_bg = std::min(static_cast<int>(workers.size()), n_exp - 1);
      if (n_bg <= 0) {
        const size_t ub = m.up_exp_bytes;
        const size_t db = m.down_exp_bytes;
        for (int k = 0; k < n_exp; ++k) {
          const int le = les_ptr[k];
          std::memcpy(h_up + static_cast<size_t>(k) * ub, m.host_up_raw(le), ub);
          std::memcpy(h_dn + static_cast<size_t>(k) * db, m.host_down_raw(le), db);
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
  };
  std::mutex promo_mu;
  std::condition_variable promo_cv;
  std::condition_variable promo_done_cv;
  std::deque<PromoJob> promo_q;
  bool promo_stop = false;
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
  std::vector<uint64_t> s3_st_up, s3_st_dn;
  std::vector<int32_t> s3_st_starts, s3_st_row;
  std::vector<float> s3_st_w;
  uint2* h_ll8_ring = nullptr;
  size_t ll8_stride = 0;
  kern::Ll8Peers8 ll8_peers{};
  int cur_sync_id = 0;
  int ll8_next_slot = 0;
  bool ll8_eager_pending = false;
  std::map<GraphKey, GraphEntry> graph_cache;

  // Host token embedding table (zero VRAM!) & pinned host staging buffers
  const uint8_t* h_tok_embd = nullptr;
  uint8_t* h_tok_embd_pinned = nullptr;        // Optional pinned mapped copy for 1-graph GPU-fused MtpChain+Verify
  bool gpu_emb_ready = false;
  bool fused_mtp_enabled = true;
  uint32_t tok_embd_type = 0;
  uint64_t tok_embd_row_bytes = 0;
  float* h_emb_pinned = nullptr;
  float* h_warmup_emb_pinned = nullptr;      // [kLl8MaxRows * D] dedicated async MTP warmup staging
  int32_t* h_warmup_meta_pinned = nullptr;   // [2 * kLl8MaxRows] dedicated async MTP warmup slot/pos staging
  int32_t* h_mtp_pos_pinned = nullptr;       // [1] pinned start pos for fused MtpChain / MtpChainVerify
  bool warmup_h2d_inflight = false;
  int mask_stride_words = 0;
  int32_t* h_meta_pinned = nullptr;          // [5 * kLl8MaxRows] pinned step metadata (sids/pids/ch_*)
  uint32_t* h_mask_pinned = nullptr;         // [kLl8MaxRows * mask_stride_words] pinned grammar bitmasks
  kern::M5PenaltyDesc* h_pen_pinned = nullptr;  // [kLl8MaxRows] pinned penalty descriptors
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
  int max_verify_chain = kMaxVerifyChainMtp;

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

  void init(bool allow_ep_aux = true) {
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!hp.is_mistral5()) fail("mistral5: model architecture '{}' is not mistral5", hp.arch);
    if (hp.n_layer < 1 || hp.n_layer > 256) {
      fail("mistral5: block_count {} out of supported range [1..256]", hp.n_layer);
    }
    if (static_cast<int>(kinds.size()) != hp.n_layer || static_cast<int>(ffn_kinds.size()) != hp.n_layer) {
      fail("mistral5: layer kind arrays ({}, {}) do not match block_count {}",
           kinds.size(), ffn_kinds.size(), hp.n_layer);
    }

    D = hp.n_embd;
    V = hp.effective_vocab();
    D_lat = hp.moe_latent_dim > 0 ? hp.moe_latent_dim : D;
    E = hp.n_expert > 0 ? hp.n_expert : 512;
    K_top = hp.n_expert_used > 0 ? hp.n_expert_used : 10;
    exp_ff = hp.expert_ff > 0 ? hp.expert_ff : 4096;
    shared_ff = hp.shared_ff > 0 ? hp.shared_ff : 4096;
    dense_ff = hp.dense_ff > 0 ? hp.dense_ff : 12288;
    H_gdp = hp.ssm_dt_rank > 0 ? hp.ssm_dt_rank : 24;
    H_q = hp.n_head > 0 ? hp.n_head : 16;
    idx_H = hp.indexer_heads > 0 ? hp.indexer_heads : 4;
    idx_D = hp.indexer_key_length > 0 ? hp.indexer_key_length : 128;
    idx_topk = hp.indexer_top_k > 0 ? hp.indexer_top_k : 2048;
    rms_eps = hp.rms_eps > 0.0 ? static_cast<float>(hp.rms_eps) : 1e-5f;
    ln_eps = hp.norm_eps > 0.0 ? static_cast<float>(hp.norm_eps) : 1e-6f;
    clamp_c = static_cast<float>(hp.relu_sqr_clamp);
    routed_scale = static_cast<float>(hp.routed_scale);
    max_forget = static_cast<float>(hp.wide_res_max_forget);
    decay_min = static_cast<float>(hp.ssm_decay_min);
    weights_norm = hp.expert_weights_norm;
    bias_in_logits = hp.expert_bias_in_logits;

    if (cfg.exact_mode) cfg.kv_mode = KvMode::F32;
    kv_is_f32 = (cfg.kv_mode == KvMode::F32);
    if (cfg.devices.empty()) cfg.devices = {0};
    W = static_cast<int>(cfg.devices.size());
    if (W < 1 || W > kMaxWorld) fail("mistral5: device count {} out of supported range [1..{}]", W, kMaxWorld);
    cfg.max_requests = std::max(1, cfg.max_requests);
    // Honor logical --max-context >= 2 without silently raising small explicit limits (e.g. 32 -> 64).
    cfg.max_context = std::max(2, cfg.max_context);
    cfg.max_rows = std::max(16, cfg.max_rows);
    cfg.prefill_chunk = std::clamp(cfg.prefill_chunk, 64, 4096);

    const char* trace_env = std::getenv("VX_M5_TRACE");
    trace_on = cfg.trace_layers || (trace_env && *trace_env && std::atoi(trace_env) != 0);
    const char* prof_env = std::getenv("VX_M5_PROF");
    prof_on = (prof_env && *prof_env && std::atoi(prof_env) != 0);
    const auto ll128_opt = parse_m5_auto_nonneg_int_env("VX_M5_LL128", std::getenv("VX_M5_LL128"));
    const char* ll8_fp32_env = std::getenv("VX_M5_LL8_FP32");
    const char* ll8_bf16_env = std::getenv("VX_M5_LL8_BF16");
    const char* ll8_q16_env = std::getenv("VX_M5_LL8_Q16");
    const char* ll8_f16_env = std::getenv("VX_M5_LL8_F16");
    if (!det_mode()) {
      if (ll8_fp32_env && *ll8_fp32_env && std::atoi(ll8_fp32_env) != 0) {
        ll8_pack_mode = 0;
      } else if (ll8_q16_env && *ll8_q16_env && std::atoi(ll8_q16_env) != 0) {
        ll8_pack_mode = 2;
      } else if (ll8_f16_env && *ll8_f16_env && std::atoi(ll8_f16_env) != 0) {
        ll8_pack_mode = 1;
      } else if (ll8_bf16_env && *ll8_bf16_env && std::atoi(ll8_bf16_env) == 0) {
        ll8_pack_mode = 0;
      } else if (ll128_opt.has_value() && *ll128_opt == 0) {
        ll8_pack_mode = 3;
      } else {
        // Default in non-deterministic mode: Volta NVLink 128B LL128_BF16 on 4x NVLink (KL=0.0 vs LL8_BF16,
        // 2.13 B/elem), automatically falling back to Striped Hierarchical LL8_BF16 (8x less PCIe) on hybrid/PCIe!
        ll8_pack_mode = 4;
      }
    } else if (!cfg.exact_mode) {
      // Audit-only deterministic LL8 compressed modes (for reproducible KL comparison vs FP32).
      if (ll128_opt.has_value() && *ll128_opt == 2) {
        ll8_pack_mode = 4;
      } else if (ll8_bf16_env && *ll8_bf16_env && std::atoi(ll8_bf16_env) == 2) {
        ll8_pack_mode = 3;
      } else if (ll8_f16_env && *ll8_f16_env && std::atoi(ll8_f16_env) == 2) {
        ll8_pack_mode = 1;
      }
    }
    if (const char* vgm = std::getenv("VX_M5_VTQ_GROUPED_MIN_R"); vgm && *vgm) {
      vtq_grouped_min_r = std::max(2, std::atoi(vgm));
    }
    fused_mtp_enabled = (parse_m5_tristate_env("VX_M5_FUSED_MTP", std::getenv("VX_M5_FUSED_MTP")) != M5TriState::Off);
    router_f16 = !det_mode() &&
                 (parse_m5_tristate_env("VX_M5_ROUTER_F32", std::getenv("VX_M5_ROUTER_F32")) != M5TriState::On);
    const char* vtq_pf_f16_env = std::getenv("VX_M5_VTQ_PF_F16");
    vtq_prefill_f16 = !det_mode() && !(vtq_pf_f16_env && *vtq_pf_f16_env && std::atoi(vtq_pf_f16_env) == 0);
    cpu_moe_enabled = (parse_m5_tristate_env("VX_M5_CPU_MOE", std::getenv("VX_M5_CPU_MOE")) != M5TriState::Off);
    if (const char* cmi = std::getenv("VX_M5_CPU_MOE_I8"); cmi && *cmi) {
      cpu_moe_i8 = (std::atoi(cmi) != 0);
    }
    dynamic_cache_enabled = (parse_m5_tristate_env("VX_M5_DYN_CACHE", std::getenv("VX_M5_DYN_CACHE")) != M5TriState::Off);
    if (const char* cs = std::getenv("VX_M5_CACHE_STATS"); cs && *cs) {
      cache_stats_on = (std::atoi(cs) != 0);
    }
    if (const char* ps3 = std::getenv("VX_M5_PROF_S3"); ps3 && *ps3) {
      prof_s3_on = (std::atoi(ps3) != 0);
    }
    if (const auto pcp = parse_m5_auto_nonneg_int_env("VX_M5_PREFILL_CPU_PCT", std::getenv("VX_M5_PREFILL_CPU_PCT"))) {
      prefill_cpu_pct = std::clamp(*pcp, 0, 100);
      prefill_cpu_pct_explicit = true;
    }
    if (const auto pmc =
            parse_m5_auto_nonneg_int_env("VX_M5_PREFILL_CPU_MAX_CELLS", std::getenv("VX_M5_PREFILL_CPU_MAX_CELLS"))) {
      prefill_cpu_max_cells = *pmc;
      prefill_cpu_max_cells_explicit = true;
    }

    const unsigned hw = std::thread::hardware_concurrency();
    load_threads = cfg.load_threads > 0 ? cfg.load_threads : static_cast<int>(std::clamp<unsigned>(hw ? hw : 4, 1, 16));

    // Count layer types
    n_gdp = 0;
    n_mqa = 0;
    n_moe = 0;
    int n_dense_cnt = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN) ++n_gdp;
      else ++n_mqa;
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) ++n_moe;
      else if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::DenseReLU2) ++n_dense_cnt;
    }

    // Auto-discover or open MTP sidecar GGUF before validating MTP-dependent kernel bounds.
    // When live DFlash2 is enabled (VX_DFLASH2_MODEL) and --drafter was not explicitly set,
    // skip auto-loading mistral5_mtp (unless VX_M5_KEEP_MTP=1) to save ~380 MB/GPU and skip MTP KV warmup.
    const bool draft_allowed = (cfg.draft_depth > 0 && cfg.drafter_path != "none" && cfg.drafter_path != "off");
    const char* allow_d2_repro_env = std::getenv("VX_M5_ALLOW_D2_REPRO");
    const bool allow_d2_repro = (allow_d2_repro_env && *allow_d2_repro_env && std::atoi(allow_d2_repro_env) != 0);
    d2_want_live = spec::dflash2::live_enabled() && !cfg.exact_mode && (!cfg.reproducible || allow_d2_repro) && draft_allowed;
    const bool d2_want_tap = !d2_want_live && spec::dflash2::tap_dump_enabled();
    const auto d2_model_env = platform::env_utf8("VX_DFLASH2_MODEL");
    const bool d2_is_dmtp_ckpt = d2_want_live && d2_model_env && !d2_model_env->empty() &&
                                 spec::dflash2::checkpoint_is_dmtp(*d2_model_env);
    const char* keep_mtp_env = std::getenv("VX_M5_KEEP_MTP");
    const bool keep_mtp_with_d2 = d2_is_dmtp_ckpt || (keep_mtp_env && *keep_mtp_env && std::atoi(keep_mtp_env) != 0);
    max_verify_chain = (d2_want_live || cfg.draft_depth > 3) ? kMaxVerifyChainD2 : kMaxVerifyChainMtp;

    std::string resolved_mtp;
    if (draft_allowed && (!d2_want_live || !cfg.drafter_path.empty() || keep_mtp_with_d2)) {
      if (!cfg.drafter_path.empty()) {
        resolved_mtp = cfg.drafter_path;
      } else if (!hp.mtp_file.empty() && !mf->shards().empty()) {
        const auto dir = mf->shards()[0].path.parent_path();
        const auto cand = dir / platform::utf8_path(hp.mtp_file);
        if (std::filesystem::exists(cand)) resolved_mtp = platform::path_to_utf8(cand);
      }
      if (!resolved_mtp.empty()) {
        try {
          auto opened = std::make_unique<gguf::ModelFiles>(gguf::ModelFiles::open(platform::utf8_path(resolved_mtp)));
          const auto* ma = opened->kv("general.architecture");
          if (ma && ma->as_string() == "mistral5_mtp") {
            mtp_mf = std::move(opened);
          } else {
            std::fprintf(stderr, "mistral5: note: ignoring drafter '%s' (arch is not mistral5_mtp)\n",
                         resolved_mtp.c_str());
            resolved_mtp.clear();
          }
        } catch (const std::exception& e) {
          std::fprintf(stderr, "mistral5: note: could not open MTP drafter '%s': %s\n",
                       resolved_mtp.c_str(), e.what());
          resolved_mtp.clear();
        }
      }
    }

    // Validate all model metadata bounds against fixed CUDA kernel array & sharding assumptions (P1-04)
    if (D < 4 || (D % 4) != 0) fail("mistral5: embedding_length {} must be >= 4 and divisible by 4", D);
    if (V < W) fail("mistral5: vocab size {} must be >= device count {}", V, W);
    if (hp.hc_count != 3) {
      fail("mistral5: unsupported wide_residual.stream_count={} (supported: 3)", hp.hc_count);
    }
    if (n_gdp > 0) {
      if (hp.ssm_conv_kernel != 4) {
        fail("mistral5: unsupported ssm.conv_kernel={} (supported: 4)", hp.ssm_conv_kernel);
      }
      if (hp.ssm_state != 128) {
        fail("mistral5: unsupported ssm.state_size={} (supported: 128)", hp.ssm_state);
      }
      if (hp.gdp_householder != 3) {
        fail("mistral5: unsupported gdp.householder_count={} (supported: 3)", hp.gdp_householder);
      }
      if (H_gdp < 1 || H_gdp > 512) {
        fail("mistral5: unsupported ssm.time_step_rank={} (supported: [1..512])", H_gdp);
      }
      if (hp.ssm_group > 0 && hp.ssm_group != H_gdp) {
        fail("mistral5: unsupported ssm.group_count={} (must equal ssm.time_step_rank={})", hp.ssm_group, H_gdp);
      }
      if (hp.ssm_inner > 0 && hp.ssm_inner != H_gdp * 64) {
        fail("mistral5: unsupported ssm.inner_size={} (must equal ssm.time_step_rank * 64 = {})",
             hp.ssm_inner, H_gdp * 64);
      }
      if (H_gdp < W) {
        fail("mistral5: ssm.time_step_rank {} must be >= device count {}", H_gdp, W);
      }
    }
    if (n_mqa > 0 || mtp_mf) {
      if (H_q < 1 || H_q > 32) {
        fail("mistral5: unsupported attention.head_count={} (supported: [1..32])", H_q);
      }
      if (hp.n_head_kv > 1) {
        fail("mistral5: unsupported attention.head_count_kv={} (supported: 1 for MQA)", hp.n_head_kv);
      }
      for (int l = 0; l < static_cast<int>(hp.head_count_kv_arr.size()); ++l) {
        const int kvh = hp.head_count_kv_arr[static_cast<size_t>(l)];
        if (kvh != 0 && kvh != 1) {
          fail("mistral5: layer {} has unsupported attention.head_count_kv={} (supported: 0 or 1)", l, kvh);
        }
      }
      if (hp.key_length != 256 || hp.value_length != 256) {
        fail("mistral5: unsupported MQA key_length={} value_length={} (supported: 256)",
             hp.key_length, hp.value_length);
      }
      if (idx_H < 1 || idx_H > 8) {
        fail("mistral5: unsupported attention.indexer.head_count={} (supported: [1..8])", idx_H);
      }
      if (idx_D != 128) {
        fail("mistral5: unsupported attention.indexer.key_length={} (supported: 128)", idx_D);
      }
      if (idx_topk < 1 || idx_topk > 262144) {
        fail("mistral5: unsupported attention.indexer.top_k={} (supported: [1..262144])", idx_topk);
      }
      if (H_q < W) {
        fail("mistral5: attention.head_count {} must be >= device count {}", H_q, W);
      }
    }
    if (n_dense_cnt > 0) {
      if (dense_ff < 32 || (dense_ff % 32) != 0) {
        fail("mistral5: feed_forward_length {} must be >= 32 and divisible by 32", dense_ff);
      }
      if ((dense_ff / 32) < W) {
        fail("mistral5: feed_forward_length {} too small to shard across {} devices", dense_ff, W);
      }
    }
    if (n_moe > 0 || mtp_mf) {
      if (E < 1 || E > 512) {
        fail("mistral5: unsupported expert_count={} (supported: [1..512])", E);
      }
      if (K_top < 1 || K_top > 32 || K_top > E) {
        fail("mistral5: unsupported expert_used_count={} for expert_count={} (supported: [1..min(32, E)])", K_top, E);
      }
      if (exp_ff < 128 || (exp_ff % 128) != 0) {
        fail("mistral5: expert_feed_forward_length {} must be >= 128 and divisible by 128", exp_ff);
      }
      if (D_lat < 128 || (D_lat % 128) != 0) {
        fail("mistral5: expert_latent_length {} must be >= 128 and divisible by 128", D_lat);
      }
      if (shared_ff < 32 || (shared_ff % 32) != 0) {
        fail("mistral5: expert_shared_feed_forward_length {} must be >= 32 and divisible by 32", shared_ff);
      }
      if ((shared_ff / 32) < W) {
        fail("mistral5: expert_shared_feed_forward_length {} too small to shard across {} devices", shared_ff, W);
      }
      if (E < W) {
        fail("mistral5: expert_count {} must be >= device count {}", E, W);
      }
    }

    // Bind host token_embd table (stays in mmap, zero VRAM)
    const auto* te = find_role(*mf, "", "token_embd");
    if (te->type != static_cast<uint32_t>(GgmlType::F32) && !quant::dequant_supported(te->type)) {
      fail("mistral5: unsupported token_embd type {} ({}) for '{}'", ggml_type_name(te->type), te->type, te->name);
    }
    h_tok_embd = mf->tensor_data(*te);
    tok_embd_type = te->type;
    tok_embd_row_bytes = row_bytes_checked(te->type, D, "token_embd");
    if (static_cast<uint64_t>(V) * tok_embd_row_bytes > te->nbytes) {
      fail("mistral5: token_embd '{}' byte size {} too small for vocab {} x dim {}",
           te->name, te->nbytes, V, D);
    }

    // Probe topology BEFORE initializing ranks so mixed Kx PCIe + Nx NVLink cliques
    // (e.g. 5x 1xPCIe+4xNVLink [4+1], 6x 2xPCIe+4xNVLink [4+2]) automatically engage Asymmetric
    // TP(N)-NVLink + EP(N+K)-Asym (default: PCIe aux GPUs act as zero-overhead parallel Routed-MoE
    // Co-Processors paired 1:1 with NVLink ranks, eliminating all 44 Mixer+Dense PCIe AllReduces and
    // scaling MoE HBM bandwidth across all W GPUs!), OR opt-in 1+(W-1) PP-Hybrid (VX_M5_PP_HYBRID=1 for K==1).
    std::vector<int> dev_order = cfg.devices;
    const bool pp_opt_in = (parse_m5_tristate_env("VX_M5_PP_HYBRID", std::getenv("VX_M5_PP_HYBRID")) == M5TriState::On);
    const M5TriState ep_aux_state = parse_m5_tristate_env("VX_M5_EP_AUX", std::getenv("VX_M5_EP_AUX"));
    ep_aux_explicit_on = (ep_aux_state == M5TriState::On);
    const bool ep_aux_allow = allow_ep_aux && (ep_aux_state != M5TriState::Off);
    if (W >= 3 && (pp_opt_in || ep_aux_allow) && hp.n_layer >= 4) {
      std::vector<std::vector<uint8_t>> nv_adj(static_cast<size_t>(W), std::vector<uint8_t>(static_cast<size_t>(W), 0u));
      for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) {
          if (i == j) continue;
          int can = 0, nat = 0;
          if (cudaDeviceCanAccessPeer(&can, cfg.devices[static_cast<size_t>(i)],
                                      cfg.devices[static_cast<size_t>(j)]) == cudaSuccess &&
              can &&
              cudaDeviceGetP2PAttribute(&nat, cudaDevP2PAttrNativeAtomicSupported,
                                        cfg.devices[static_cast<size_t>(i)],
                                        cfg.devices[static_cast<size_t>(j)]) == cudaSuccess &&
              nat > 0) {
            nv_adj[static_cast<size_t>(i)][static_cast<size_t>(j)] = 1u;
          }
        }
      }
      const M5HybridTopology htopo = detect_m5_nvlink_pcie_hybrid(W, nv_adj);
      if (htopo.valid()) {
        if (pp_opt_in && htopo.pcie_idx.size() == 1 && !d2_want_live && !d2_want_tap) {
          pp_hybrid = true;
          dev_order.clear();
          dev_order.push_back(cfg.devices[static_cast<size_t>(htopo.pcie_idx[0])]);
          for (int idx : htopo.nv_idx) dev_order.push_back(cfg.devices[static_cast<size_t>(idx)]);
          int def_split = (hp.n_layer == 40) ? 8 : std::max(1, hp.n_layer / W);
          if (const char* ps = std::getenv("VX_M5_PP_SPLIT"); ps && *ps) {
            def_split = std::clamp(std::atoi(ps), 1, hp.n_layer - 1);
          }
          pp_split = def_split;
          if (const char* pc = std::getenv("VX_M5_PP_CHUNK"); pc && *pc) {
            pp_prefill_chunk = std::clamp(std::atoi(pc), 64, 4096);
          }
        } else if (ep_aux_allow && n_moe > 0 && E >= W) {
          // Fast-path pre-check: if auto-selected and explicit --expert-vram-gb cannot possibly hold
          // 100% of trunk experts across all W GPUs, skip ep_aux immediately to use standard TP+EP S3.
          bool skip_auto_ep_aux = false;
          if (!ep_aux_explicit_on && cfg.expert_vram_gb >= 0.0) {
            uint64_t total_trunk_exp_bytes = 0;
            for (int l = 0; l < hp.n_layer; ++l) {
              if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
                const std::string pfx = std::format("blk.{}.", l);
                if (const auto* tu = find_role(*mf, pfx, "ffn_up_exps", false)) total_trunk_exp_bytes += tu->nbytes;
                if (const auto* td = find_role(*mf, pfx, "ffn_down_exps", false)) total_trunk_exp_bytes += td->nbytes;
              }
            }
            const double max_cap_bytes = static_cast<double>(W) * cfg.expert_vram_gb * 1e9;
            if (total_trunk_exp_bytes > 0 && max_cap_bytes < static_cast<double>(total_trunk_exp_bytes)) {
              std::fprintf(stderr,
                           "mistral5: note: auto ep_aux skipped (--expert-vram-gb=%.2f x %d GPUs = %.2f GB < %.2f GB trunk experts); "
                           "using standard TP+EP S3 offload\n",
                           cfg.expert_vram_gb, W, max_cap_bytes / 1e9,
                           static_cast<double>(total_trunk_exp_bytes) / 1e9);
              skip_auto_ep_aux = true;
            }
          }
          if (!skip_auto_ep_aux) {
            ep_aux = true;
            ep_aux_count = static_cast<int>(htopo.pcie_idx.size());
            const int n_nv = static_cast<int>(htopo.nv_idx.size());
            dev_order.clear();
            for (int idx : htopo.nv_idx) dev_order.push_back(cfg.devices[static_cast<size_t>(idx)]);
            for (int idx : htopo.pcie_idx) dev_order.push_back(cfg.devices[static_cast<size_t>(idx)]);
            int def_aux = default_m5_ep_aux_exps(E, n_nv, ep_aux_count);
            if (const auto ep_aux_exps_opt =
                    parse_m5_auto_positive_int_env("VX_M5_EP_AUX_EXPS", std::getenv("VX_M5_EP_AUX_EXPS"))) {
              def_aux = *ep_aux_exps_opt;
              ep_aux_exps_explicit = true;
            }
            const int min_aux = ep_aux_count;
            const int max_aux = std::max(ep_aux_count, E - n_nv);
            ep_aux_exps = std::clamp(def_aux, min_aux, max_aux);
            if (ep_aux_exps_explicit && ep_aux_exps != def_aux) {
              std::fprintf(stderr,
                           "mistral5: note: VX_M5_EP_AUX_EXPS=%d clamped to valid range [%d, %d] for %d+%d (E=%d)\n",
                           def_aux, min_aux, max_aux, n_nv, ep_aux_count, E);
            }
          }
        }
      }
    }

    int n_gdp_s0 = 0, n_mqa_s0 = 0;
    if (pp_hybrid) {
      for (int l = 0; l < pp_split; ++l) {
        if (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN) ++n_gdp_s0;
        else ++n_mqa_s0;
      }
    }

    // Initialize CUDA devices, streams, P2P NVLink access
    ranks.resize(static_cast<size_t>(W));
    const int buf_rows = std::max(cfg.max_rows, cfg.prefill_chunk);
    pp_buf_rows = pp_hybrid ? std::min(buf_rows, std::max({pp_prefill_chunk, 1024, cfg.max_rows})) : 0;
    mask_stride_words = (V + 31) >> 5;
    VX_CK_ALLOC(cudaHostAlloc(&h_emb_pinned, static_cast<size_t>(buf_rows) * D * sizeof(float), cudaHostAllocPortable));
    if (pp_hybrid) {
      VX_CK_ALLOC(cudaHostAlloc(&h_emb_pinned_s1, static_cast<size_t>(buf_rows) * D * sizeof(float), cudaHostAllocPortable));
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaHostAlloc(&h_pp_sids[p], static_cast<size_t>(pp_buf_rows) * sizeof(int32_t), cudaHostAllocPortable));
        VX_CK_ALLOC(cudaHostAlloc(&h_pp_pids[p], static_cast<size_t>(pp_buf_rows) * sizeof(int32_t), cudaHostAllocPortable));
        VX_CK_ALLOC(cudaHostAlloc(&h_pp_ch[p], 3 * sizeof(int32_t), cudaHostAllocPortable));
      }
    }
    VX_CK_ALLOC(cudaHostAlloc(&h_warmup_emb_pinned, static_cast<size_t>(kLl8MaxRows) * D * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_warmup_meta_pinned, static_cast<size_t>(2 * kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_mtp_pos_pinned, sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_meta_pinned, static_cast<size_t>(5 * kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_mask_pinned,
                              static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(mask_stride_words) * sizeof(uint32_t),
                              cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_pen_pinned, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5PenaltyDesc),
                              cudaHostAllocPortable));

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      Rk.rank = r;
      Rk.dev = dev_order[static_cast<size_t>(r)];
      Rk.buf_rows = buf_rows;
      if (pp_hybrid) {
        if (r == 0) {
          Rk.stage = 0;
          Rk.s_rank = 0;
          Rk.s_world = 1;
          Rk.layer_beg = 0;
          Rk.layer_end = pp_split;
          Rk.gdp_beg = 0;
          Rk.n_gdp_local = n_gdp_s0;
          Rk.mqa_beg = 0;
          Rk.n_mqa_local = n_mqa_s0;
          Rk.owns_head_and_mtp = false;
        } else {
          Rk.stage = 1;
          Rk.s_rank = r - 1;
          Rk.s_world = W - 1;
          Rk.layer_beg = pp_split;
          Rk.layer_end = hp.n_layer;
          Rk.gdp_beg = n_gdp_s0;
          Rk.n_gdp_local = n_gdp - n_gdp_s0;
          Rk.mqa_beg = n_mqa_s0;
          Rk.n_mqa_local = n_mqa - n_mqa_s0;
          Rk.owns_head_and_mtp = true;
        }
      } else if (ep_aux) {
        const int n_nv = tp_end();
        if (r >= n_nv) {
          const int aux_i = r - n_nv;
          Rk.is_ep_aux = true;
          Rk.ep_owner_rank = aux_i % n_nv;
          Rk.ep_owner_dev = dev_order[static_cast<size_t>(Rk.ep_owner_rank)];
          ranks[static_cast<size_t>(Rk.ep_owner_rank)].owns_ep_aux_peers = true;
          Rk.stage = 0;
          Rk.s_rank = 0;
          Rk.s_world = 1;
          Rk.layer_beg = 0;
          Rk.layer_end = hp.n_layer;
          Rk.gdp_beg = 0;
          Rk.n_gdp_local = 0;
          Rk.mqa_beg = 0;
          Rk.n_mqa_local = 0;
          Rk.owns_head_and_mtp = false;
        } else {
          Rk.is_ep_aux = false;
          Rk.stage = 0;
          Rk.s_rank = r;
          Rk.s_world = n_nv;
          Rk.layer_beg = 0;
          Rk.layer_end = hp.n_layer;
          Rk.gdp_beg = 0;
          Rk.n_gdp_local = n_gdp;
          Rk.mqa_beg = 0;
          Rk.n_mqa_local = n_mqa;
          Rk.owns_head_and_mtp = true;
        }
      } else {
        Rk.stage = 0;
        Rk.s_rank = r;
        Rk.s_world = W;
        Rk.layer_beg = 0;
        Rk.layer_end = hp.n_layer;
        Rk.gdp_beg = 0;
        Rk.n_gdp_local = n_gdp;
        Rk.mqa_beg = 0;
        Rk.n_mqa_local = n_mqa;
        Rk.owns_head_and_mtp = true;
      }
      VX_CK(cudaSetDevice(Rk.dev));
      Rk.dev_initialized = true;
      VX_CK(vx_fd::create_prio_stream(&Rk.stream, true));
      VX_CK(cudaStreamCreateWithFlags(&Rk.copy_stream, cudaStreamNonBlocking));
      VX_CK(cudaStreamCreateWithFlags(&Rk.promo_stream, cudaStreamNonBlocking));
      for (int p = 0; p < 2; ++p) {
        VX_CK(cudaEventCreateWithFlags(&Rk.ar_ready[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.ar_done[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.copy_done[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.stage_free[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.h2d_stage_done[p], cudaEventDisableTiming));
        Rk.h2d_stage_inflight[p] = false;
        VX_CK(cudaEventCreateWithFlags(&Rk.meta_done[p], cudaEventDisableTiming));
        Rk.meta_inflight[p] = false;
        VX_CK(cudaEventCreateWithFlags(&Rk.cpu_h2d_done[p], cudaEventDisableTiming));
        Rk.cpu_h2d_inflight[p] = false;
        VX_CK(cudaEventCreateWithFlags(&Rk.pp_s0_done[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.pp_s1_recv[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.pp_s1_read_done[p], cudaEventDisableTiming));
      }
      Rk.meta_parity = 0;
      Rk.cpu_out_parity = 0;
      VX_CK(cudaEventCreateWithFlags(&Rk.router_ready, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.d2h_ready, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.promo_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.compute_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.emb_done, cudaEventDisableTiming));
      Rk.emb_inflight = false;
      VX_CK(cudaEventCreateWithFlags(&Rk.warmup_h2d_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.host_ar_h2d_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.pp_s1_mtp_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.ep_in_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.ep_out_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.ep_in_ready2, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.ep_out_done2, cudaEventDisableTiming));
      if (!Rk.is_ep_aux) kern::cublas_init(Rk.cublas, Rk.dev, Rk.stream);

      // Compute TP+EP shard slices within this rank's pipeline/TP group (s_rank / s_world)
      if (Rk.is_ep_aux) {
        Rk.h0 = Rk.H_l = Rk.q0 = Rk.Q_l = Rk.f0 = Rk.F_l = Rk.sf0 = Rk.SF_l = Rk.v0 = Rk.V_l = 0;
        const int aux_i = r - ep_aux_beg();
        const int E_tp = E - ep_aux_exps;
        Rk.e0 = E_tp + (aux_i * ep_aux_exps) / ep_aux_count;
        Rk.E_l = E_tp + ((aux_i + 1) * ep_aux_exps) / ep_aux_count - Rk.e0;
      } else {
        const int sr = Rk.s_rank;
        const int sw = Rk.s_world;
        Rk.h0 = (sr * H_gdp) / sw;
        Rk.H_l = ((sr + 1) * H_gdp) / sw - Rk.h0;
        Rk.q0 = (sr * H_q) / sw;
        Rk.Q_l = ((sr + 1) * H_q) / sw - Rk.q0;
        const int f_blks = dense_ff / 32;
        Rk.f0 = ((sr * f_blks) / sw) * 32;
        Rk.F_l = (((sr + 1) * f_blks) / sw) * 32 - Rk.f0;
        const int sf_blks = shared_ff / 32;
        Rk.sf0 = ((sr * sf_blks) / sw) * 32;
        Rk.SF_l = (((sr + 1) * sf_blks) / sw) * 32 - Rk.sf0;
        const int E_tp = ep_aux ? (E - ep_aux_exps) : E;
        Rk.e0 = (sr * E_tp) / sw;
        Rk.E_l = ((sr + 1) * E_tp) / sw - Rk.e0;
        if (Rk.owns_head_and_mtp) {
          Rk.v0 = (sr * V) / sw;
          Rk.V_l = ((sr + 1) * V) / sw - Rk.v0;
        } else {
          Rk.v0 = 0;
          Rk.V_l = 0;
        }
      }
    }

    // Probe and enable P2P access across primary TP group ([s1_beg()..tp_end())!
    const int ar_beg = s1_beg();
    const int ar_end = tp_end();
    const int ar_w = s1_world();
    p2p_all = (ar_w > 1);
    p2p_nvlink = (ar_w > 1);
    p2p_root = ar_beg;
    const M5TriState p2p_state = parse_m5_tristate_env("VX_M5_P2P", std::getenv("VX_M5_P2P"));
    const bool p2p_force_pcie = (p2p_state == M5TriState::On);
    const bool p2p_disabled = (p2p_state == M5TriState::Off);
    if (p2p_disabled) {
      p2p_all = false;
      p2p_nvlink = false;
    }
    int nv_deg_per_rank[kMaxWorld] = {};
    int best_nv_deg = -1;
    if (p2p_all) {
      for (int i = ar_beg; i < ar_end && p2p_all; ++i) {
        int nv_deg = 0;
        for (int j = ar_beg; j < ar_end && p2p_all; ++j) {
          if (i == j) continue;
          int can = 0;
          if (cudaDeviceCanAccessPeer(&can, ranks[static_cast<size_t>(i)].dev, ranks[static_cast<size_t>(j)].dev) !=
                  cudaSuccess ||
              !can) {
            p2p_all = false;
            p2p_nvlink = false;
            break;
          }
          int native_atomic = 0;
          if (cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported,
                                        ranks[static_cast<size_t>(i)].dev,
                                        ranks[static_cast<size_t>(j)].dev) == cudaSuccess &&
              native_atomic > 0) {
            ++nv_deg;
          } else {
            p2p_nvlink = false;
          }
        }
        nv_deg_per_rank[i] = nv_deg;
        if (nv_deg > best_nv_deg) {
          best_nv_deg = nv_deg;
          p2p_root = i;
        }
      }
      if (p2p_all && !p2p_nvlink && !p2p_force_pcie && host_iommu_strict_pcie()) {
        p2p_all = false;
      }
      if (p2p_all) {
        for (int i = ar_beg; i < ar_end && p2p_all; ++i) {
          VX_CK(cudaSetDevice(ranks[static_cast<size_t>(i)].dev));
          for (int j = ar_beg; j < ar_end && p2p_all; ++j) {
            if (i == j) continue;
            const cudaError_t pe = cudaDeviceEnablePeerAccess(ranks[static_cast<size_t>(j)].dev, 0);
            if (pe == cudaErrorPeerAccessAlreadyEnabled) {
              (void)cudaGetLastError();
            } else if (pe != cudaSuccess) {
              (void)cudaGetLastError();
              p2p_all = false;
              p2p_nvlink = false;
            }
          }
        }
      }
    }
    // LL128_BF16 relies on NVLink 2.0 32B-sector write ordering across a verified 4-GPU NVLink clique;
    // downgrade to LL8_BF16 on PCIe P2P or non-4-GPU worlds so load_report matches runtime.
    if (ll8_pack_mode == 4 && !(p2p_nvlink && ar_w == 4)) {
      ll8_pack_mode = 3;
    }
    // Separately probe bidirectional P2P & initialize Direct-PUSH rings for each NVLink-owner <-> PCIe-aux pair!
    if (ep_aux) {
      ep_in_stride = static_cast<size_t>(2 * kLl8MaxRows * K_top + kLl8MaxRows * (D_lat >> 7) * 36 + 64);
      ep_out_stride = static_cast<size_t>(kLl8MaxRows * D_lat + 64);
      const size_t in_bytes = 4ULL * ep_in_stride * sizeof(uint2);
      const size_t out_bytes = 4ULL * ep_out_stride * sizeof(uint2);
      const uint32_t init_ep = 1u;
      for (int r = 0; r < tp_end(); ++r) {
        RankCtx& RO = ranks[static_cast<size_t>(r)];
        if (!RO.owns_ep_aux_peers) continue;
        VX_CK(cudaSetDevice(RO.dev));
        VX_CK_ALLOC(cudaMalloc(&RO.d_ep_epoch, sizeof(uint32_t)));
        VX_CK(cudaMemcpy(RO.d_ep_epoch, &init_ep, sizeof(uint32_t), cudaMemcpyHostToDevice));
      }
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        RankCtx& RA = ranks[static_cast<size_t>(ar)];
        RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
        RA.ep_aux_p2p = false;
        if (!p2p_disabled && (!host_iommu_strict_pcie() || p2p_force_pcie)) {
          int can0a = 0, cana0 = 0;
          if (cudaDeviceCanAccessPeer(&can0a, RO.dev, RA.dev) == cudaSuccess && can0a &&
              cudaDeviceCanAccessPeer(&cana0, RA.dev, RO.dev) == cudaSuccess && cana0) {
            bool ok = true;
            VX_CK(cudaSetDevice(RO.dev));
            cudaError_t pe = cudaDeviceEnablePeerAccess(RA.dev, 0);
            if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
            if (ok) {
              VX_CK(cudaSetDevice(RA.dev));
              pe = cudaDeviceEnablePeerAccess(RO.dev, 0);
              if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
              else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
            }
            RA.ep_aux_p2p = ok;
          }
        }
        VX_CK(cudaSetDevice(RO.dev));
        VX_CK_ALLOC(cudaMalloc(&RA.d_ep_out_f32, static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(float)));
        VX_CK_ALLOC(cudaMalloc(&RA.d_ep_out_f16, static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(__half)));
        VX_CK(cudaEventCreateWithFlags(&RA.ep_owner_in_done, cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&RA.ep_owner_in_done2, cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&RA.ep_owner_out_done, cudaEventDisableTiming));

        VX_CK(cudaSetDevice(RA.dev));
        VX_CK_ALLOC(cudaMalloc(&RA.d_ep_epoch, sizeof(uint32_t)));
        VX_CK(cudaMemcpy(RA.d_ep_epoch, &init_ep, sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (RA.ep_aux_p2p) {
          RA.ep_aux_ring_is_host = false;
          RA.owns_ep_ring = true;
          VX_CK(cudaSetDevice(RA.dev));
          VX_CK_ALLOC(cudaMalloc(&RA.d_ep_in_ring, in_bytes));
          VX_CK(cudaMemset(RA.d_ep_in_ring, 0, in_bytes));
          VX_CK(cudaSetDevice(RO.dev));
          VX_CK_ALLOC(cudaMalloc(&RA.d_ep_out_ring, out_bytes));
          VX_CK(cudaMemset(RA.d_ep_out_ring, 0, out_bytes));
          RA.d_ep_in_ring_tx = RA.d_ep_in_ring;
          RA.d_ep_out_ring_tx = RA.d_ep_out_ring;
        } else {
          cudaDeviceProp p0{}, pa{};
          if (cudaGetDeviceProperties(&p0, RO.dev) != cudaSuccess || !p0.canMapHostMemory ||
              cudaGetDeviceProperties(&pa, RA.dev) != cudaSuccess || !pa.canMapHostMemory) {
            if (!ep_aux_explicit_on) {
              throw EpAuxFallbackSignal{
                  std::format("ep_aux host ring requires canMapHostMemory on GPU {} and GPU {}", RO.dev, RA.dev)};
            }
            fail("mistral5: ep_aux host ring requires canMapHostMemory on GPU {} and GPU {}; set VX_M5_EP_AUX=0",
                 RO.dev, RA.dev);
          }
          RA.ep_aux_ring_is_host = true;
          VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_in_ring, in_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
          VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_out_ring, out_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
          std::memset(RA.h_ep_in_ring, 0, in_bytes);
          std::memset(RA.h_ep_out_ring, 0, out_bytes);
          VX_CK(cudaSetDevice(RA.dev));
          void* dp_in_ra = nullptr;
          void* dp_out_ra = nullptr;
          VX_CK(cudaHostGetDevicePointer(&dp_in_ra, RA.h_ep_in_ring, 0));
          VX_CK(cudaHostGetDevicePointer(&dp_out_ra, RA.h_ep_out_ring, 0));
          RA.d_ep_in_ring = static_cast<uint2*>(dp_in_ra);
          RA.d_ep_out_ring_tx = static_cast<uint2*>(dp_out_ra);
          VX_CK(cudaSetDevice(RO.dev));
          void* dp_in_ro = nullptr;
          void* dp_out_ro = nullptr;
          VX_CK(cudaHostGetDevicePointer(&dp_in_ro, RA.h_ep_in_ring, 0));
          VX_CK(cudaHostGetDevicePointer(&dp_out_ro, RA.h_ep_out_ring, 0));
          RA.d_ep_in_ring_tx = static_cast<uint2*>(dp_in_ro);
          RA.d_ep_out_ring = static_cast<uint2*>(dp_out_ro);
          RA.owns_ep_ring = false;
          VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_top_ids, static_cast<size_t>(buf_rows) * K_top * sizeof(int32_t), cudaHostAllocPortable));
          VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_top_w, static_cast<size_t>(buf_rows) * K_top * sizeof(float), cudaHostAllocPortable));
          const size_t max_z_in_b = std::max(
              static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(float),
              static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat >> 7) * sizeof(kern::VtqAct128));
          VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_z_in, max_z_in_b, cudaHostAllocPortable));
          VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_z_out, static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(float), cudaHostAllocPortable));
        }
      }
    }
    // Separately probe bidirectional P2P handoff between Stage 0 (ranks[0]) and Stage 1 lead (ranks[1]).
    pp_p2p_handoff = false;
    if (pp_hybrid && !p2p_disabled && (!host_iommu_strict_pcie() || p2p_force_pcie)) {
      int can01 = 0, can10 = 0;
      if (cudaDeviceCanAccessPeer(&can01, ranks[0].dev, ranks[1].dev) == cudaSuccess && can01 &&
          cudaDeviceCanAccessPeer(&can10, ranks[1].dev, ranks[0].dev) == cudaSuccess && can10) {
        bool ok = true;
        VX_CK(cudaSetDevice(ranks[0].dev));
        cudaError_t pe = cudaDeviceEnablePeerAccess(ranks[1].dev, 0);
        if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
        if (ok) {
          VX_CK(cudaSetDevice(ranks[1].dev));
          pe = cudaDeviceEnablePeerAccess(ranks[0].dev, 0);
          if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
          else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
        }
        pp_p2p_handoff = ok;
      }
    }
    if (pp_hybrid && !pp_p2p_handoff) {
      const size_t pp_bytes = static_cast<size_t>(pp_buf_rows) * 3ULL * static_cast<size_t>(D) * sizeof(float);
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaHostAlloc(&h_pp_streams[p], pp_bytes, cudaHostAllocPortable));
      }
    }

    // Load dense weights, allocate per-slot states & scratch, then load routed VTQ experts with S3 VRAM/RAM split.
    uint64_t total_exp_bytes_all = 0;
    uint64_t total_res_bytes_all = 0;
    bool any_offload = false;

    for (int r = 0; r < W; ++r) {
      load_rank_dense_and_scratch(ranks[static_cast<size_t>(r)]);
    }

    // Initialize Zero-Fence LL8 Direct-PUSH AllReduce rings (NVLink P2P VRAM or Mapped Host-RAM for PCIe/mixed!)
    if (fused_mtp_enabled && mtp_mf &&
        (tok_embd_type == static_cast<uint32_t>(GgmlType::Q8_0) ||
         tok_embd_type == static_cast<uint32_t>(GgmlType::F16) ||
         tok_embd_type == static_cast<uint32_t>(GgmlType::BF16) ||
         tok_embd_type == static_cast<uint32_t>(GgmlType::F32))) {
      bool all_map = true;
      for (int r = 0; r < ar_end; ++r) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) != cudaSuccess || !prop.canMapHostMemory) {
          all_map = false;
        }
      }
      const size_t total_emb_bytes = static_cast<size_t>(V) * static_cast<size_t>(tok_embd_row_bytes);
      if (all_map && cudaHostAlloc(&h_tok_embd_pinned, total_emb_bytes,
                                   cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
        std::memcpy(h_tok_embd_pinned, h_tok_embd, total_emb_bytes);
        bool dev_ok = true;
        for (int r = 0; r < ar_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          void* dp = nullptr;
          if (cudaHostGetDevicePointer(&dp, h_tok_embd_pinned, 0) != cudaSuccess || !dp) {
            (void)cudaGetLastError();
            dev_ok = false;
            break;
          }
          Rk.d_tok_embd = static_cast<const uint8_t*>(dp);
        }
        if (dev_ok) {
          gpu_emb_ready = true;
        } else {
          for (int r = 0; r < ar_end; ++r) ranks[static_cast<size_t>(r)].d_tok_embd = nullptr;
          cudaFreeHost(h_tok_embd_pinned);
          h_tok_embd_pinned = nullptr;
        }
      } else {
        (void)cudaGetLastError();
      }
    }
    const char* ll8_env = std::getenv("VX_M5_LL8");
    const bool ll8_want = (ar_w > 1) && !(ll8_env && *ll8_env && std::atoi(ll8_env) == 0);
    if (ll8_want) {
      ll8_stride = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(D_lat + D);
      const size_t ring_bytes = 4ULL * static_cast<size_t>(ar_w) * ll8_stride * sizeof(uint2);
      if (p2p_all) {
        ll8_enabled = true;
        ll8_is_host = false;
        for (int r = ar_beg; r < ar_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK_ALLOC(cudaMalloc(&Rk.d_ll8_ring, ring_bytes));
          Rk.owns_ll8_ring = true;
          VX_CK(cudaMemset(Rk.d_ll8_ring, 0, ring_bytes));
          ll8_peers.ptr[Rk.s_rank] = Rk.d_ll8_ring;
        }
        const char* hier_env = std::getenv("VX_M5_LL8_HIER");
        const int hier_mode = (hier_env && *hier_env) ? std::atoi(hier_env) : 1;
        if (!pp_hybrid && !ep_aux && ar_w >= 3 && best_nv_deg >= 1 && hier_mode != 0 && (!p2p_nvlink || hier_mode >= 2)) {
          int nb = 0;
          for (int r = ar_beg; r < ar_end; ++r) {
            if (nv_deg_per_rank[r] == best_nv_deg) {
              ll8_peers.bridges[nb++] = static_cast<uint8_t>(ranks[static_cast<size_t>(r)].s_rank);
            }
          }
          if (nb >= 2 && (nb < ar_w || hier_mode >= 2)) {
            ll8_peers.n_bridge = nb;
          }
        }
      } else {
        bool all_map = true;
        for (int r = ar_beg; r < ar_end; ++r) {
          cudaDeviceProp prop{};
          if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) != cudaSuccess || !prop.canMapHostMemory) {
            all_map = false;
          }
        }
        if (all_map && cudaHostAlloc(&h_ll8_ring, ring_bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
          std::memset(h_ll8_ring, 0, ring_bytes);
          ll8_enabled = true;
          ll8_is_host = true;
          for (int r = ar_beg; r < ar_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            void* dev_p = nullptr;
            VX_CK(cudaHostGetDevicePointer(&dev_p, h_ll8_ring, 0));
            Rk.d_ll8_ring = static_cast<uint2*>(dev_p);
            Rk.owns_ll8_ring = false;
            ll8_peers.ptr[Rk.s_rank] = Rk.d_ll8_ring;
          }
        } else {
          (void)cudaGetLastError();
        }
      }
    }

    // Initialize DFlash2 block-diffusion session (and/or D2TAP02 tap buffer) BEFORE loading routed experts
    // so co-resident mode automatically accounts for DFlash2 VRAM inside load_rank_experts().
    if (d2_want_live || d2_want_tap) {
      d2_tap_row_layers = spec::dflash2::tap_dump_enabled() ? (spec::dflash2::kNumTapLayers + 1)
                                                            : spec::dflash2::kNumTapLayers;
      d_dflash2_tap_buf = spec::dflash2::alloc_tap_buffer(ranks[0].dev, buf_rows, D);
      std::vector<int> d2_peers;
      if (p2p_all) {
        for (int r = ar_beg; r < ar_end; ++r) d2_peers.push_back(ranks[static_cast<size_t>(r)].dev);
      } else {
        d2_peers.push_back(ranks[0].dev);
      }
      dflash2_sess = spec::dflash2::create_session(
          *mf, ranks[0].dev, D, V, cfg.max_requests, cfg.max_context, hp.n_layer,
          /*target_offload=*/false, d2_peers, /*model_hint_override=*/{}, static_cast<int>(d2_peers.size()));
      if (dflash2_sess) {
        d2_tap_cfg = spec::dflash2::session_tap_config(dflash2_sess);
        d2_active = d2_want_live;
        d2_tap_only = d2_want_tap;
      } else if (d_dflash2_tap_buf) {
        spec::dflash2::free_tap_buffer(ranks[0].dev, d_dflash2_tap_buf);
        d_dflash2_tap_buf = nullptr;
      }
    }

    // Dynamic VRAM-aware ep_aux_exps balancing + auto-fallback verification:
    // If NVLink ranks are tighter than default (e.g. --mode exact, long --ctx, or high --max-requests)
    // while PCIe aux has spare VRAM, shift trunk experts onto PCIe aux. If 100% trunk residency still
    // cannot fit across all W GPUs, transparently fall back to standard TP+EP S3 offload unless the
    // user explicitly forced VX_M5_EP_AUX=1.
    if (ep_aux) {
      uint64_t bytes_per_trunk_exp = 0;
      for (int l = 0; l < hp.n_layer; ++l) {
        if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
          const MoeLayerWeights& m0 = ranks[0].layers[static_cast<size_t>(l)].moe;
          bytes_per_trunk_exp += static_cast<uint64_t>(m0.up_exp_bytes + m0.down_exp_bytes);
        }
      }
      if (bytes_per_trunk_exp > 0) {
        auto rank_exp_budget = [&](const RankCtx& Rk) -> uint64_t {
          VX_CK(cudaSetDevice(Rk.dev));
          size_t vf = 0, vt = 0;
          VX_CK(cudaMemGetInfo(&vf, &vt));
          const uint64_t lazy_res_b = static_cast<uint64_t>(lazy_prefill_scratch_reserve_bytes(Rk));
          const uint64_t margin_b = static_cast<uint64_t>(std::max(0.25, cfg.vram_margin_gb) * 1e9) + lazy_res_b;
          uint64_t b = (vf > margin_b) ? (vf - margin_b) : 0ULL;
          if (cfg.expert_vram_gb >= 0.0) {
            b = std::min(b, static_cast<uint64_t>(cfg.expert_vram_gb * 1e9));
          }
          if (Rk.mtp.loaded) {
            const uint64_t mtp_b =
                static_cast<uint64_t>(Rk.mtp.moe.E_l) * (Rk.mtp.moe.up_exp_bytes + Rk.mtp.moe.down_exp_bytes);
            b = (b > mtp_b) ? (b - mtp_b) : 0ULL;
          }
          return b;
        };
        int min_nv_cap = E;
        for (int r = ar_beg; r < ar_end; ++r) {
          const uint64_t b = rank_exp_budget(ranks[static_cast<size_t>(r)]);
          min_nv_cap = std::min(min_nv_cap, static_cast<int>(b / bytes_per_trunk_exp));
        }
        std::vector<int> aux_caps(static_cast<size_t>(ep_aux_count), 0);
        int64_t total_aux_cap = 0;
        for (int a = 0; a < ep_aux_count; ++a) {
          const RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg() + a)];
          aux_caps[static_cast<size_t>(a)] = static_cast<int>(rank_exp_budget(RA) / bytes_per_trunk_exp);
          total_aux_cap += aux_caps[static_cast<size_t>(a)];
        }
        const M5EpAuxShardPlan splan =
            plan_m5_ep_aux_shards(E, ar_w, min_nv_cap, aux_caps, ep_aux_exps, ep_aux_exps_explicit);
        if (!splan.nv_e0.empty() && !splan.aux_e0.empty()) {
          ep_aux_exps = splan.total_aux_exps;
          for (int r = 0; r < ar_w; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(ar_beg + r)];
            Rk.e0 = splan.nv_e0[static_cast<size_t>(r)];
            Rk.E_l = splan.nv_el[static_cast<size_t>(r)];
            for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
              if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
                Rk.layers[static_cast<size_t>(l)].moe.e0 = Rk.e0;
                Rk.layers[static_cast<size_t>(l)].moe.E_l = Rk.E_l;
              }
            }
          }
          for (int a = 0; a < ep_aux_count; ++a) {
            RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg() + a)];
            RA.e0 = splan.aux_e0[static_cast<size_t>(a)];
            RA.E_l = splan.aux_el[static_cast<size_t>(a)];
            for (int l = RA.layer_beg; l < RA.layer_end; ++l) {
              if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
                RA.layers[static_cast<size_t>(l)].moe.e0 = RA.e0;
                RA.layers[static_cast<size_t>(l)].moe.E_l = RA.E_l;
              }
            }
          }
        }
        if (!splan.fits && !ep_aux_explicit_on) {
          throw EpAuxFallbackSignal{
              std::format("auto ep_aux {}+{} requires {}/{} resident experts on NVLink/aux GPUs (VRAM capacity {}/{})",
                          ar_w, ep_aux_count, splan.nv_max_exps, ep_aux_exps, min_nv_cap, total_aux_cap)};
        }
      }
    }

    for (int r = 0; r < W; ++r) {
      uint64_t rank_exp = 0, rank_res = 0;
      load_rank_experts(ranks[static_cast<size_t>(r)], rank_exp, rank_res);
      total_exp_bytes_all += rank_exp;
      total_res_bytes_all += rank_res;
      if (rank_res < rank_exp) any_offload = true;
    }

    if (ep_aux) {
      for (int r = 0; r < W; ++r) {
        const RankCtx& Rk = ranks[static_cast<size_t>(r)];
        for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
          if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
            const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
            if (m.n_res < m.E_l) {
              if (!ep_aux_explicit_on) {
                throw EpAuxFallbackSignal{
                    std::format("auto ep_aux GPU {} layer {} fit {}/{} experts (aux_exps={})",
                                Rk.dev, l, m.n_res, m.E_l, ep_aux_exps)};
              }
              fail("mistral5: ep_aux requires 100% resident trunk experts (GPU {} layer {} fit {}/{} with aux_exps={}); "
                   "reduce --ctx/--slots or set VX_M5_EP_AUX=0 for S3 offload",
                   Rk.dev, l, m.n_res, m.E_l, ep_aux_exps);
            }
          }
        }
      }
    }

    if (any_offload) {
      if (cpu_moe_enabled) {
        if (!cpu_moe) {
          cpu_moe = std::make_unique<M5CpuMoePool>(detect_cuda_gpu_numa_node(ranks[0].dev));
        }
        const size_t z_buf_bytes = static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(float);
        const int leads[2] = {0, pp_hybrid ? s1_beg() : -1};
        for (int li = 0; li < 2; ++li) {
          if (leads[li] < 0) continue;
          RankCtx& RL = ranks[static_cast<size_t>(leads[li])];
          VX_CK(cudaSetDevice(RL.dev));
          VX_CK_ALLOC(cudaMalloc(&RL.d_cpu_z_out, z_buf_bytes));
          VX_CK_ALLOC(cudaHostAlloc(&RL.h_cpu_z_in, z_buf_bytes, cudaHostAllocPortable));
          VX_CK_ALLOC(cudaHostAlloc(&RL.h_cpu_z_out[0], z_buf_bytes, cudaHostAllocPortable));
          VX_CK_ALLOC(cudaHostAlloc(&RL.h_cpu_z_out[1], z_buf_bytes, cudaHostAllocPortable));
        }
        s3_cpu_runner.start();
      }
      s3_copy_pool.start(3, cpu_moe ? cpu_moe->reserved_cpus() : std::vector<int>{});
      start_promo_worker();
    }

    all_resident = !any_offload;
    mtp_all_resident = (mtp_mf != nullptr);
    for (int r = s1_beg(); r < tp_end() && mtp_all_resident; ++r) {
      const MoeLayerWeights& mm = ranks[static_cast<size_t>(r)].mtp.moe;
      if (mm.n_res < mm.E_l) mtp_all_resident = false;
    }
    const bool graph_want = (parse_m5_tristate_env("VX_M5_GRAPH", std::getenv("VX_M5_GRAPH")) != M5TriState::Off);
    const bool stage1_graph_ok = (s1_world() == 1 || ll8_enabled);
    graphs_enabled = graph_want && all_resident && !trace_on && !prof_on && !cfg.exact_mode && stage1_graph_ok;
    mtp_graphs_enabled =
        graph_want && mtp_all_resident && !trace_on && !prof_on && !cfg.exact_mode && stage1_graph_ok;
    if (prof_on) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(s1_beg())].dev));
      VX_CK(cudaEventCreate(&prof_e0));
      VX_CK(cudaEventCreate(&prof_e1));
    }

    slots.resize(static_cast<size_t>(cfg.max_requests));

    // Populate EngineInfo
    st.load_s = ms_since(t_load0) * 1e-3;
    info.n_vocab = V;
    info.n_layer = hp.n_layer;
    info.n_embd = D;
    info.max_requests = cfg.max_requests;
    info.max_context = cfg.max_context;
    info.max_rows = cfg.max_rows;
    info.world_size = W;
    info.has_mtp = (mtp_mf != nullptr);
    info.mtp_depth = info.has_mtp ? std::clamp(cfg.draft_depth, 0, 15) : 0;
    info.has_dflash2 = d2_active;
    info.is_dmtp = d2_active && info.has_mtp && dflash2_sess && spec::dflash2::is_dmtp(dflash2_sess);
    int d2_blk = info.is_dmtp ? 8 : 16;
    if (const char* bs = std::getenv("VX_DFLASH2_BLOCK"); bs && *bs) {
      d2_blk = std::clamp(std::atoi(bs), 2, 16);
    }
    info.dflash2_block = d2_active ? d2_blk : 0;
    info.drafter_path = d2_active
                            ? (platform::env_utf8("VX_DFLASH2_MODEL").value_or(resolved_mtp))
                            : resolved_mtp;
    info.offloading = any_offload;
    info.tp_ep = (W > 1);
    info.p2p_nvlink = p2p_nvlink;
    info.expert_residency = total_exp_bytes_all > 0
                                ? static_cast<double>(total_res_bytes_all) / static_cast<double>(total_exp_bytes_all)
                                : 1.0;
    if (dflash2_sess) {
      spec::dflash2::set_offload_coverage(dflash2_sess, info.expert_residency);
    }
    info.kv_mode = cfg.kv_mode;
    const uint64_t kv_elem_b = kv_is_f32 ? 4ULL : 2ULL;
    const uint64_t mqa_layers_tot = static_cast<uint64_t>(n_mqa + (info.has_mtp ? 1 : 0));
    info.kv_bytes_per_token = mqa_layers_tot * (2ULL * 256ULL + 128ULL) * kv_elem_b;
    info.snapshot_bytes = static_cast<uint64_t>(n_gdp) *
                          (static_cast<uint64_t>(H_gdp) * 64ULL * 128ULL + 3ULL * static_cast<uint64_t>(H_gdp) * 704ULL) *
                          sizeof(float);

    std::string devs_s;
    for (int i = 0; i < W; ++i) {
      if (i) devs_s += ",";
      devs_s += std::to_string(ranks[static_cast<size_t>(i)].dev);
    }
    const char* fused_mtp_tag = can_fused_mtp_verify() ? "on" : (can_fused_mtp_draft() ? "draft" : "off");
    const std::string draft_tag = info.is_dmtp
                                      ? std::format("dmtp(B={}+mtp={})", info.dflash2_block, info.mtp_depth)
                                      : (d2_active
                                             ? std::format("dflash2(B={}{})", info.dflash2_block,
                                                           info.has_mtp ? std::format("+mtp={}", info.mtp_depth) : "")
                                             : (info.has_mtp ? std::format("depth={}(fused={})", info.mtp_depth, fused_mtp_tag)
                                                             : std::string("off")));
    const char* ll8_sfx = (ll8_pack_mode == 4)
                              ? ((p2p_nvlink && s1_world() == 4) ? "-ll128-bf16" : "-bf16")
                              : ((ll8_pack_mode == 3)
                                     ? "-bf16"
                                     : ((ll8_pack_mode == 2) ? "-q16" : (ll8_pack_mode == 1 ? "-f16" : "")));
    const char* ll8_hier_sfx = (!ll8_is_host && ll8_peers.n_bridge > 0) ? "-hier" : "";
    const std::string ll8_tag = ll8_enabled
                                    ? std::format("{}{}{}", ll8_is_host ? "host" : (p2p_nvlink ? "nvlink" : "p2p"),
                                                  ll8_hier_sfx, ll8_sfx)
                                    : std::string("off");
    std::string pp_tag;
    if (pp_hybrid) {
      pp_tag = std::format(", pp=1+{}(split={},mc={},handoff={})",
                           s1_world(), pp_split, pp_prefill_chunk, pp_p2p_handoff ? "p2p" : "pinned");
    } else if (ep_aux) {
      int p2p_cnt = 0;
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        if (ranks[static_cast<size_t>(ar)].ep_aux_p2p) ++p2p_cnt;
      }
      const std::string p2p_s = (p2p_cnt == 0)
                                    ? std::string("host")
                                    : ((ep_aux_count == 1) ? std::string("1")
                                                           : std::format("{}/{}", p2p_cnt, ep_aux_count));
      pp_tag = std::format(", ep_aux={}+{}(aux_exps={},p2p={})",
                           s1_world(), ep_aux_count, ep_aux_exps, p2p_s);
    }
    std::string s3_tag;
    if (any_offload) {
      if (cpu_moe) {
        std::string ns;
        const auto& nn = cpu_moe->numa_nodes();
        for (size_t i = 0; i < nn.size(); ++i) {
          if (i) ns += ",";
          ns += std::to_string(nn[i]);
        }
        const int banner_pf_pct = prefill_cpu_pct_explicit
                                      ? prefill_cpu_pct
                                      : static_cast<int>(std::lround(
                                            static_cast<double>((s1_world() <= 1) ? 74 : 60) *
                                            std::clamp(static_cast<double>(cpu_moe->num_threads()) / 60.0, 0.25, 1.0)));
        s3_tag = std::format(", s3_cpu={}t(numa=[{}],i8={},pf={}%), cache={}, mtp_res={}",
                             cpu_moe->num_threads(), ns, (cpu_moe_i8 && !cfg.exact_mode) ? 1 : 0, banner_pf_pct,
                             (dynamic_cache_enabled && !det_mode()) ? "lfu+lru" : "static",
                             mtp_all_resident ? (mtp_graphs_enabled ? "100%+graph" : "100%") : "offload");
      } else {
        s3_tag = std::format(", s3_cpu=off, cache={}, mtp_res={}",
                             (dynamic_cache_enabled && !det_mode()) ? "lfu+lru" : "static",
                             mtp_all_resident ? (mtp_graphs_enabled ? "100%+graph" : "100%") : "offload");
      }
    }
    info.load_report = std::format(
        "mistral5: loaded {} layers ({} GDP + {} MQA/DSA, {} MoE + {} Dense + {} None) on {} GPU(s) [{}] "
        "(p2p={}, ll8={}, graph={}, kv={}, exact={}, experts={:.1f}% VRAM [{:.2f}/{:.2f} GB], mtp={}{}{}) in {:.2f} s\n",
        hp.n_layer, n_gdp, n_mqa, n_moe, hp.n_dense_ffn_layer, hp.n_mixer_only_layer,
        W, devs_s, p2p_nvlink ? "nvlink" : (p2p_all ? "pcie" : (W > 1 ? "host" : "single")),
        ll8_tag,
        graphs_enabled ? "on" : (mtp_graphs_enabled ? "mtp-only" : "off"),
        kv_mode_name(cfg.kv_mode), cfg.exact_mode ? "on" : "off",
        100.0 * info.expert_residency,
        static_cast<double>(total_res_bytes_all) / 1e9,
        static_cast<double>(total_exp_bytes_all) / 1e9,
        draft_tag,
        pp_tag,
        s3_tag,
        st.load_s);
  }

  void invalidate_graph_cache() {
    if (graph_cache.empty()) return;
    int saved_dev = -1;
    const bool has_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);
    for (size_t r = 0; r < ranks.size(); ++r) {
      if (ranks[r].dev_initialized && ranks[r].stream) {
        (void)cudaSetDevice(ranks[r].dev);
        (void)cudaStreamSynchronize(ranks[r].stream);
      }
    }
    for (auto& [k, e] : graph_cache) {
      (void)k;
      for (size_t r = 0; r < ranks.size() && r < static_cast<size_t>(kMaxWorld); ++r) {
        if (e.exec[r]) {
          if (ranks[r].dev_initialized) (void)cudaSetDevice(ranks[r].dev);
          cudaGraphExecDestroy(e.exec[r]);
          e.exec[r] = nullptr;
        }
      }
    }
    graph_cache.clear();
    warmup_h2d_inflight = false;
    if (has_saved) (void)cudaSetDevice(saved_dev);
  }

  ~Impl() {
    invalidate_graph_cache();
    bool tap_safe_free = true;
    if (dflash2_sess) {
      tap_safe_free = spec::dflash2::destroy_session(dflash2_sess);
      dflash2_sess = nullptr;
    }
    if (d_dflash2_tap_buf && tap_safe_free && !ranks.empty() && ranks[0].dev_initialized) {
      spec::dflash2::free_tap_buffer(ranks[0].dev, d_dflash2_tap_buf);
      d_dflash2_tap_buf = nullptr;
    }
    if (prof_e0 || prof_e1) {
      const int pr = s1_beg();
      if (static_cast<size_t>(pr) < ranks.size() && ranks[static_cast<size_t>(pr)].dev_initialized) {
        (void)cudaSetDevice(ranks[static_cast<size_t>(pr)].dev);
      }
      if (prof_e0) {
        cudaEventDestroy(prof_e0);
        prof_e0 = nullptr;
      }
      if (prof_e1) {
        cudaEventDestroy(prof_e1);
        prof_e1 = nullptr;
      }
    }
    if (cache_stats_on && (s3_cache_hits + s3_cache_misses) > 0) {
      const double tot = static_cast<double>(s3_cache_hits + s3_cache_misses);
      std::fprintf(stderr,
                   "[m5-s3-cache] hits=%llu misses=%llu hit_rate=%.2f%% promos=%llu\n",
                   static_cast<unsigned long long>(s3_cache_hits),
                   static_cast<unsigned long long>(s3_cache_misses),
                   100.0 * static_cast<double>(s3_cache_hits) / tot,
                   static_cast<unsigned long long>(s3_cache_promos));
    }
    stop_promo_worker();
    s3_cpu_runner.shutdown();
    s3_copy_pool.shutdown();
    if (prof_s3_on && s3_prof.calls > 0) {
      const double n = static_cast<double>(s3_prof.calls);
      std::fprintf(stderr,
                   "[m5-s3-prof calls=%llu] per_layer_ms: d2h=%.3f hits_enq=%.3f cpu=%.3f stage_copy=%.3f ar=%.3f promo=%.3f (tot=%.3f ms/layer)\n",
                   static_cast<unsigned long long>(s3_prof.calls),
                   s3_prof.d2h_ms / n, s3_prof.hits_enq_ms / n, s3_prof.cpu_ms / n,
                   s3_prof.stage_copy_ms / n, s3_prof.ar_ms / n, s3_prof.promo_ms / n,
                   (s3_prof.d2h_ms + s3_prof.hits_enq_ms + s3_prof.cpu_ms + s3_prof.stage_copy_ms + s3_prof.ar_ms + s3_prof.promo_ms) / n);
    }
    for (auto& Rk : ranks) {
      if (Rk.dev_initialized) {
        (void)cudaSetDevice(Rk.dev);
        (void)cudaDeviceSynchronize();
      }
    }
    // Free owner-device ep_aux resources on their exact owning CUDA devices before per-rank teardown.
    for (auto& Rk : ranks) {
      if (Rk.is_ep_aux && Rk.ep_owner_dev >= 0) {
        (void)cudaSetDevice(Rk.ep_owner_dev);
        if (Rk.owns_ep_ring) free_dev(reinterpret_cast<void*&>(Rk.d_ep_out_ring));
        else Rk.d_ep_out_ring = nullptr;
        free_dev(reinterpret_cast<void*&>(Rk.d_ep_out_f32));
        free_dev(reinterpret_cast<void*&>(Rk.d_ep_out_f16));
        if (Rk.ep_owner_in_done) { cudaEventDestroy(Rk.ep_owner_in_done); Rk.ep_owner_in_done = nullptr; }
        if (Rk.ep_owner_in_done2) { cudaEventDestroy(Rk.ep_owner_in_done2); Rk.ep_owner_in_done2 = nullptr; }
        if (Rk.ep_owner_out_done) { cudaEventDestroy(Rk.ep_owner_out_done); Rk.ep_owner_out_done = nullptr; }
      }
    }
    for (auto& Rk : ranks) destroy_rank(Rk);
    cpu_moe.reset();
    if (h_ll8_ring) {
      cudaFreeHost(h_ll8_ring);
      h_ll8_ring = nullptr;
    }
    if (h_emb_pinned) {
      cudaFreeHost(h_emb_pinned);
      h_emb_pinned = nullptr;
    }
    if (h_emb_pinned_s1) {
      cudaFreeHost(h_emb_pinned_s1);
      h_emb_pinned_s1 = nullptr;
    }
    for (int p = 0; p < 2; ++p) {
      if (h_pp_streams[p]) { cudaFreeHost(h_pp_streams[p]); h_pp_streams[p] = nullptr; }
      if (h_pp_sids[p]) { cudaFreeHost(h_pp_sids[p]); h_pp_sids[p] = nullptr; }
      if (h_pp_pids[p]) { cudaFreeHost(h_pp_pids[p]); h_pp_pids[p] = nullptr; }
      if (h_pp_ch[p]) { cudaFreeHost(h_pp_ch[p]); h_pp_ch[p] = nullptr; }
    }
    if (h_warmup_emb_pinned) {
      cudaFreeHost(h_warmup_emb_pinned);
      h_warmup_emb_pinned = nullptr;
    }
    if (h_warmup_meta_pinned) {
      cudaFreeHost(h_warmup_meta_pinned);
      h_warmup_meta_pinned = nullptr;
    }
    if (h_mtp_pos_pinned) {
      cudaFreeHost(h_mtp_pos_pinned);
      h_mtp_pos_pinned = nullptr;
    }
    if (h_tok_embd_pinned) {
      cudaFreeHost(h_tok_embd_pinned);
      h_tok_embd_pinned = nullptr;
    }
    if (h_meta_pinned) {
      cudaFreeHost(h_meta_pinned);
      h_meta_pinned = nullptr;
    }
    if (h_mask_pinned) {
      cudaFreeHost(h_mask_pinned);
      h_mask_pinned = nullptr;
    }
    if (h_pen_pinned) {
      cudaFreeHost(h_pen_pinned);
      h_pen_pinned = nullptr;
    }
    (void)cudaGetLastError();
  }

  void destroy_rank(RankCtx& Rk) {
    if (!Rk.dev_initialized) return;
    (void)cudaSetDevice(Rk.dev);
    (void)cudaDeviceSynchronize();
    kern::cublas_destroy(Rk.cublas);

    auto free_mqa = [&](MqaLayerWeights& m) {
      free_dev(reinterpret_cast<void*&>(m.attn_norm));
      free_dev_mat(m.attn_q);
      free_dev_mat(m.attn_k);
      free_dev_mat(m.attn_v);
      free_dev_mat(m.attn_output);
      free_dev_mat(m.idx_q_b);
      free_dev_mat(m.idx_k);
      free_dev_mat(m.idx_proj);
      free_dev(reinterpret_cast<void*&>(m.idx_q_norm_w));
      free_dev(reinterpret_cast<void*&>(m.idx_q_norm_b));
      free_dev(reinterpret_cast<void*&>(m.idx_k_norm_w));
      free_dev(reinterpret_cast<void*&>(m.idx_k_norm_b));
    };
    auto free_moe = [&](MoeLayerWeights& m) {
      free_dev(reinterpret_cast<void*&>(m.ffn_norm));
      free_dev(reinterpret_cast<void*&>(m.sc_norm));
      free_dev_mat(m.gate_inp);
      free_dev(reinterpret_cast<void*&>(m.exp_bias));
      free_dev_mat(m.routed_down);
      free_dev(reinterpret_cast<void*&>(m.routed_norm));
      free_dev_mat(m.routed_up);
      free_dev_mat(m.sh_up);
      free_dev_mat(m.sh_down);
      free_dev(reinterpret_cast<void*&>(m.d_up_slab));
      free_dev(reinterpret_cast<void*&>(m.d_down_slab));
      if (m.h_up_raw) {
        M5CpuMoePool::free_numa_interleaved(m.h_up_raw, m.h_up_raw_bytes);
        m.h_up_raw = nullptr;
        m.h_up_raw_bytes = 0;
      }
      if (m.h_down_raw) {
        M5CpuMoePool::free_numa_interleaved(m.h_down_raw, m.h_down_raw_bytes);
        m.h_down_raw = nullptr;
        m.h_down_raw_bytes = 0;
      }
      m.vram_slot.clear();
      m.slot_exp.clear();
      m.exp_hits.clear();
      m.exp_last_used.clear();
      m.cache_tick = 0;
    };

    for (auto& lw : Rk.layers) {
      free_dev(reinterpret_cast<void*&>(lw.gdp.attn_norm));
      free_dev_mat(lw.gdp.qkv_w);
      free_dev_mat(lw.gdp.attn_q);
      free_dev_mat(lw.gdp.attn_k);
      free_dev_mat(lw.gdp.attn_v);
      free_dev_mat(lw.gdp.attn_gate);
      free_dev_mat(lw.gdp.ssm_out);
      free_dev_mat(lw.gdp.ab_w);
      free_dev_mat(lw.gdp.ssm_alpha);
      free_dev_mat(lw.gdp.ssm_beta);
      free_dev(reinterpret_cast<void*&>(lw.gdp.conv_w));
      free_dev(reinterpret_cast<void*&>(lw.gdp.ssm_a));
      free_dev(reinterpret_cast<void*&>(lw.gdp.dt_bias));
      free_dev(reinterpret_cast<void*&>(lw.gdp.ssm_norm));
      free_mqa(lw.mqa);
      free_dev(reinterpret_cast<void*&>(lw.dense.ffn_norm));
      free_dev_mat(lw.dense.ffn_up);
      free_dev_mat(lw.dense.ffn_down);
      free_moe(lw.moe);
    }
    free_dev(reinterpret_cast<void*&>(Rk.output_norm));
    free_dev_mat(Rk.lm_head);
    free_dev(reinterpret_cast<void*&>(Rk.mtp.norm_e));
    free_dev(reinterpret_cast<void*&>(Rk.mtp.norm_h));
    free_dev_mat(Rk.mtp.proj);
    free_mqa(Rk.mtp.mqa);
    free_moe(Rk.mtp.moe);
    free_dev(reinterpret_cast<void*&>(Rk.mtp.final_norm));
    Rk.mtp.loaded = false;

    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_S));
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_conv));
    free_dev(Rk.d_kv_k);
    free_dev(Rk.d_kv_v);
    free_dev(Rk.d_idx_k);
    free_dev(reinterpret_cast<void*&>(Rk.d_slot_h_final));
    free_dev(reinterpret_cast<void*&>(Rk.d_slot_h_mtp));
    free_dev(Rk.d_mtp_kv_k);
    free_dev(Rk.d_mtp_kv_v);
    free_dev(Rk.d_mtp_idx_k);
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_S_ver));
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_conv_ver));
    free_dev(reinterpret_cast<void*&>(Rk.d_h_final_ver));

    free_dev(reinterpret_cast<void*&>(Rk.d_emb));
    free_dev(reinterpret_cast<void*&>(Rk.d_streams));
    free_dev(reinterpret_cast<void*&>(Rk.d_x_mix));
    free_dev(reinterpret_cast<void*&>(Rk.d_x_sc));
    free_dev(reinterpret_cast<void*&>(Rk.d_x_ffn));
    free_dev(reinterpret_cast<void*&>(Rk.d_qkv));
    free_dev(reinterpret_cast<void*&>(Rk.d_qkv_conv));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_gate));
    free_dev(reinterpret_cast<void*&>(Rk.d_a_buf));
    free_dev(reinterpret_cast<void*&>(Rk.d_b_buf));
    free_dev(reinterpret_cast<void*&>(Rk.d_u_gdp));
    free_dev(reinterpret_cast<void*&>(Rk.d_q_mqa));
    free_dev(reinterpret_cast<void*&>(Rk.d_k_mqa));
    free_dev(reinterpret_cast<void*&>(Rk.d_v_mqa));
    free_dev(reinterpret_cast<void*&>(Rk.d_attn_out));
    free_dev(reinterpret_cast<void*&>(Rk.d_k_idx_raw));
    free_dev(reinterpret_cast<void*&>(Rk.d_k_idx));
    free_dev(reinterpret_cast<void*&>(Rk.d_q_ln));
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_q));
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_w));
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_scores));
    Rk.idx_scores_cap = 0;
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_topk));
    Rk.idx_topk_cap = 0;
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_scores_graph));
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_topk_graph));
    free_dev(reinterpret_cast<void*&>(Rk.d_split_attn));
    free_dev(reinterpret_cast<void*&>(Rk.d_ff_h));
    free_dev(reinterpret_cast<void*&>(Rk.d_router_logits));
    free_dev(reinterpret_cast<void*&>(Rk.d_top_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_top_w));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_in));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_norm));
    free_dev(reinterpret_cast<void*&>(Rk.d_u_routed));
    free_dev(reinterpret_cast<void*&>(Rk.d_h_final));
    free_dev(reinterpret_cast<void*&>(Rk.d_mtp_cat));
    free_dev(reinterpret_cast<void*&>(Rk.d_mtp_x));
    free_dev(reinterpret_cast<void*&>(Rk.d_mtp_res));
    free_dev(reinterpret_cast<void*&>(Rk.d_ar_buf));
    for (int p = 0; p < 2; ++p) {
      free_dev(reinterpret_cast<void*&>(Rk.d_ar_f16[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_ar_f32[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_stage_up[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_stage_down[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_stage_raw_up[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_stage_raw_down[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_pp_streams[p]));
    }
    free_dev(reinterpret_cast<void*&>(Rk.d_promo_raw_up));
    free_dev(reinterpret_cast<void*&>(Rk.d_promo_raw_down));
    free_dev(reinterpret_cast<void*&>(Rk.d_cpu_z_out));
    Rk.promo_inflight = false;
    Rk.promo_moe = nullptr;
    Rk.promo_le = -1;
    Rk.promo_slot = -1;
    free_dev(Rk.d_q8_x);
    free_dev(reinterpret_cast<void*&>(Rk.d_wy_ws));
    Rk.wy_ws_floats = 0;
    free_dev(reinterpret_cast<void*&>(Rk.d_z_xq));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_rot_f32));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_rot_f16));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_h));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_hq));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_h_rot));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_h_rot_f16));
    Rk.vtq_f16_tried = false;
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_out));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_ptrs_up));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_ptrs_down));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_starts));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_row));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_w));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_counts));
    if (Rk.owns_ll8_ring) free_dev(reinterpret_cast<void*&>(Rk.d_ll8_ring));
    else Rk.d_ll8_ring = nullptr;
    Rk.owns_ll8_ring = false;
    free_dev(reinterpret_cast<void*&>(Rk.d_ll8_epoch));
    if (Rk.owns_ep_ring) {
      free_dev(reinterpret_cast<void*&>(Rk.d_ep_in_ring));
    } else {
      Rk.d_ep_in_ring = nullptr;
    }
    Rk.d_ep_out_ring = nullptr;
    Rk.d_ep_in_ring_tx = nullptr;
    Rk.d_ep_out_ring_tx = nullptr;
    Rk.owns_ep_ring = false;
    free_dev(reinterpret_cast<void*&>(Rk.d_ep_epoch));
    Rk.d_ep_out_f32 = nullptr;
    Rk.d_ep_out_f16 = nullptr;
    if (Rk.h_ep_in_ring) { cudaFreeHost(Rk.h_ep_in_ring); Rk.h_ep_in_ring = nullptr; }
    if (Rk.h_ep_out_ring) { cudaFreeHost(Rk.h_ep_out_ring); Rk.h_ep_out_ring = nullptr; }
    if (Rk.h_ep_top_ids) { cudaFreeHost(Rk.h_ep_top_ids); Rk.h_ep_top_ids = nullptr; }
    if (Rk.h_ep_top_w) { cudaFreeHost(Rk.h_ep_top_w); Rk.h_ep_top_w = nullptr; }
    if (Rk.h_ep_z_in) { cudaFreeHost(Rk.h_ep_z_in); Rk.h_ep_z_in = nullptr; }
    if (Rk.h_ep_z_out) { cudaFreeHost(Rk.h_ep_z_out); Rk.h_ep_z_out = nullptr; }
    free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_val));
    free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_idx));
    free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_zsum));
    free_dev(reinterpret_cast<void*&>(Rk.d_slot_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_pos_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_chain_slots));
    free_dev(reinterpret_cast<void*&>(Rk.d_chain_offs));
    free_dev(reinterpret_cast<void*&>(Rk.d_chain_lens));
    free_dev(reinterpret_cast<void*&>(Rk.d_emb_ver));
    free_dev(reinterpret_cast<void*&>(Rk.d_mtp_pos_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_mtp_chain_toks));
    free_dev(reinterpret_cast<void*&>(Rk.d_mtp_chain_probs));
    Rk.d_tok_embd = nullptr;
    free_dev(reinterpret_cast<void*&>(Rk.d_logits));
    free_dev(reinterpret_cast<void*&>(Rk.d_argmax_val));
    free_dev(reinterpret_cast<void*&>(Rk.d_argmax_idx));
    free_dev(reinterpret_cast<void*&>(Rk.d_argmax_zsum));
    free_dev(reinterpret_cast<void*&>(Rk.d_mask_words));
    free_dev(reinterpret_cast<void*&>(Rk.d_pen_desc));
    free_dev(reinterpret_cast<void*&>(Rk.d_topk_vals));
    free_dev(reinterpret_cast<void*&>(Rk.d_topk_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_topk_cnt));
    free_dev(reinterpret_cast<void*&>(Rk.d_trace7));

    if (Rk.h_top_ids) { cudaFreeHost(Rk.h_top_ids); Rk.h_top_ids = nullptr; }
    if (Rk.h_top_w) { cudaFreeHost(Rk.h_top_w); Rk.h_top_w = nullptr; }
    if (Rk.h_ar_buf) { cudaFreeHost(Rk.h_ar_buf); Rk.h_ar_buf = nullptr; }
    if (Rk.h_argmax_val) { cudaFreeHost(Rk.h_argmax_val); Rk.h_argmax_val = nullptr; }
    if (Rk.h_argmax_idx) { cudaFreeHost(Rk.h_argmax_idx); Rk.h_argmax_idx = nullptr; }
    if (Rk.h_argmax_zsum) { cudaFreeHost(Rk.h_argmax_zsum); Rk.h_argmax_zsum = nullptr; }
    if (Rk.h_mtp_chain_toks) { cudaFreeHost(Rk.h_mtp_chain_toks); Rk.h_mtp_chain_toks = nullptr; }
    if (Rk.h_mtp_chain_probs) { cudaFreeHost(Rk.h_mtp_chain_probs); Rk.h_mtp_chain_probs = nullptr; }
    if (Rk.h_topk_vals) { cudaFreeHost(Rk.h_topk_vals); Rk.h_topk_vals = nullptr; }
    if (Rk.h_topk_ids) { cudaFreeHost(Rk.h_topk_ids); Rk.h_topk_ids = nullptr; }
    if (Rk.h_topk_cnt) { cudaFreeHost(Rk.h_topk_cnt); Rk.h_topk_cnt = nullptr; }
    for (int p = 0; p < 2; ++p) {
      if (Rk.h_exp_ptrs_up[p]) { cudaFreeHost(Rk.h_exp_ptrs_up[p]); Rk.h_exp_ptrs_up[p] = nullptr; }
      if (Rk.h_exp_ptrs_down[p]) { cudaFreeHost(Rk.h_exp_ptrs_down[p]); Rk.h_exp_ptrs_down[p] = nullptr; }
      if (Rk.h_exp_starts[p]) { cudaFreeHost(Rk.h_exp_starts[p]); Rk.h_exp_starts[p] = nullptr; }
      if (Rk.h_exp_cell_row[p]) { cudaFreeHost(Rk.h_exp_cell_row[p]); Rk.h_exp_cell_row[p] = nullptr; }
      if (Rk.h_exp_cell_w[p]) { cudaFreeHost(Rk.h_exp_cell_w[p]); Rk.h_exp_cell_w[p] = nullptr; }
      if (Rk.h_stage_raw_up[p]) { cudaFreeHost(Rk.h_stage_raw_up[p]); Rk.h_stage_raw_up[p] = nullptr; }
      if (Rk.h_stage_raw_down[p]) { cudaFreeHost(Rk.h_stage_raw_down[p]); Rk.h_stage_raw_down[p] = nullptr; }
      if (Rk.h_cpu_z_out[p]) { cudaFreeHost(Rk.h_cpu_z_out[p]); Rk.h_cpu_z_out[p] = nullptr; }
      if (Rk.ar_ready[p]) { cudaEventDestroy(Rk.ar_ready[p]); Rk.ar_ready[p] = nullptr; }
      if (Rk.ar_done[p]) { cudaEventDestroy(Rk.ar_done[p]); Rk.ar_done[p] = nullptr; }
      if (Rk.copy_done[p]) { cudaEventDestroy(Rk.copy_done[p]); Rk.copy_done[p] = nullptr; }
      if (Rk.stage_free[p]) { cudaEventDestroy(Rk.stage_free[p]); Rk.stage_free[p] = nullptr; }
      if (Rk.h2d_stage_done[p]) { cudaEventDestroy(Rk.h2d_stage_done[p]); Rk.h2d_stage_done[p] = nullptr; }
      Rk.h2d_stage_inflight[p] = false;
      if (Rk.meta_done[p]) { cudaEventDestroy(Rk.meta_done[p]); Rk.meta_done[p] = nullptr; }
      Rk.meta_inflight[p] = false;
      if (Rk.cpu_h2d_done[p]) { cudaEventDestroy(Rk.cpu_h2d_done[p]); Rk.cpu_h2d_done[p] = nullptr; }
      Rk.cpu_h2d_inflight[p] = false;
      if (Rk.pp_s0_done[p]) { cudaEventDestroy(Rk.pp_s0_done[p]); Rk.pp_s0_done[p] = nullptr; }
      if (Rk.pp_s1_recv[p]) { cudaEventDestroy(Rk.pp_s1_recv[p]); Rk.pp_s1_recv[p] = nullptr; }
      if (Rk.pp_s1_read_done[p]) { cudaEventDestroy(Rk.pp_s1_read_done[p]); Rk.pp_s1_read_done[p] = nullptr; }
    }
    if (Rk.pp_s1_mtp_done) { cudaEventDestroy(Rk.pp_s1_mtp_done); Rk.pp_s1_mtp_done = nullptr; }
    if (Rk.ep_in_done) { cudaEventDestroy(Rk.ep_in_done); Rk.ep_in_done = nullptr; }
    if (Rk.ep_out_done) { cudaEventDestroy(Rk.ep_out_done); Rk.ep_out_done = nullptr; }
    if (Rk.ep_in_ready2) { cudaEventDestroy(Rk.ep_in_ready2); Rk.ep_in_ready2 = nullptr; }
    if (Rk.ep_out_done2) { cudaEventDestroy(Rk.ep_out_done2); Rk.ep_out_done2 = nullptr; }
    if (Rk.h_promo_raw_up) { cudaFreeHost(Rk.h_promo_raw_up); Rk.h_promo_raw_up = nullptr; }
    if (Rk.h_promo_raw_down) { cudaFreeHost(Rk.h_promo_raw_down); Rk.h_promo_raw_down = nullptr; }
    if (Rk.h_cpu_z_in) { cudaFreeHost(Rk.h_cpu_z_in); Rk.h_cpu_z_in = nullptr; }
    if (Rk.router_ready) { cudaEventDestroy(Rk.router_ready); Rk.router_ready = nullptr; }
    if (Rk.d2h_ready) { cudaEventDestroy(Rk.d2h_ready); Rk.d2h_ready = nullptr; }
    if (Rk.promo_done) { cudaEventDestroy(Rk.promo_done); Rk.promo_done = nullptr; }
    if (Rk.compute_done) { cudaEventDestroy(Rk.compute_done); Rk.compute_done = nullptr; }
    if (Rk.emb_done) { cudaEventDestroy(Rk.emb_done); Rk.emb_done = nullptr; }
    if (Rk.warmup_h2d_done) { cudaEventDestroy(Rk.warmup_h2d_done); Rk.warmup_h2d_done = nullptr; }
    if (Rk.host_ar_h2d_done) { cudaEventDestroy(Rk.host_ar_h2d_done); Rk.host_ar_h2d_done = nullptr; }
    if (Rk.stream) { cudaStreamDestroy(Rk.stream); Rk.stream = nullptr; }
    if (Rk.copy_stream) { cudaStreamDestroy(Rk.copy_stream); Rk.copy_stream = nullptr; }
    if (Rk.promo_stream) { cudaStreamDestroy(Rk.promo_stream); Rk.promo_stream = nullptr; }
    Rk.dev_initialized = false;
    (void)cudaGetLastError();
  }

  void load_mqa_block(const gguf::ModelFiles& src_mf, const std::string& pfx,
                      const RankCtx& Rk, MqaLayerWeights& m) {
    m.attn_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "attn_norm"), 0, D);
    m.attn_q = upload_row_slice(src_mf, find_role(src_mf, pfx, "attn_q"), Rk.q0 * 256, Rk.Q_l * 256, D, "attn_q");
    m.attn_k = upload_row_slice(src_mf, find_role(src_mf, pfx, "attn_k"), 0, 256, D, "attn_k");
    m.attn_v = upload_row_slice(src_mf, find_role(src_mf, pfx, "attn_v"), 0, 256, D, "attn_v");
    m.attn_output = upload_col_slice(src_mf, find_role(src_mf, pfx, "attn_output"),
                                     Rk.q0 * 256, Rk.Q_l * 256, H_q * 256, D, "attn_output");
    m.idx_q_b = upload_row_slice(src_mf, find_role(src_mf, pfx, "indexer.attn_q_b"),
                                 0, idx_H * idx_D, D, "indexer.attn_q_b");
    m.idx_k = upload_row_slice(src_mf, find_role(src_mf, pfx, "indexer.attn_k"),
                               0, idx_D, D, "indexer.attn_k");
    m.idx_proj = upload_row_slice(src_mf, find_role(src_mf, pfx, "indexer.proj"),
                                  0, idx_H, D, "indexer.proj");
    if (const auto* t = find_role_any(src_mf, pfx, {"indexer.q_norm", "indexer.attn_q_norm"}, false)) {
      m.idx_q_norm_w = upload_f32_tensor(src_mf, t, 0, D);
    }
    if (const auto* t = find_role_any(src_mf, pfx, {"indexer.q_norm.bias", "indexer.attn_q_norm.bias"}, false)) {
      m.idx_q_norm_b = upload_f32_tensor(src_mf, t, 0, D);
    }
    if (const auto* t = find_role_any(src_mf, pfx, {"indexer.k_norm", "indexer.attn_k_norm"}, false)) {
      m.idx_k_norm_w = upload_f32_tensor(src_mf, t, 0, idx_D);
    }
    if (const auto* t = find_role_any(src_mf, pfx, {"indexer.k_norm.bias", "indexer.attn_k_norm.bias"}, false)) {
      m.idx_k_norm_b = upload_f32_tensor(src_mf, t, 0, idx_D);
    }
  }

  void load_moe_dense_part(const gguf::ModelFiles& src_mf, const std::string& pfx,
                           const RankCtx& Rk, MoeLayerWeights& m, bool is_mtp = false) {
    if (!Rk.is_ep_aux) {
      m.ffn_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_norm"), 0, D);
      m.sc_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_shortcut_norm"), 0, D);
      m.gate_inp = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_gate_inp"), 0, E, D, "ffn_gate_inp",
                                    load_threads, router_f16);
      if (const auto* tb = find_role_any(src_mf, pfx, {"exp_probs_b.bias", "ffn_exp_probs_b.bias"}, false)) {
        m.exp_bias = upload_f32_tensor(src_mf, tb, 0, E);
      }
      m.routed_down = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_routed_down"), 0, D_lat, D, "ffn_routed_down");
      m.routed_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_routed_norm"), 0, D_lat);
      m.routed_up = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_routed_up"), 0, D, D_lat, "ffn_routed_up");
      m.sh_up = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_up_shexp"), Rk.sf0, Rk.SF_l, D, "ffn_up_shexp");
      m.sh_down = upload_col_slice(src_mf, find_role(src_mf, pfx, "ffn_down_shexp"),
                                   Rk.sf0, Rk.SF_l, shared_ff, D, "ffn_down_shexp");
    }
    const auto* tu = find_role(src_mf, pfx, "ffn_up_exps");
    const auto* td = find_role(src_mf, pfx, "ffn_down_exps");
    if (!quant::vtq::is_vtq(static_cast<int>(tu->type)) || !quant::vtq::is_vtq(static_cast<int>(td->type))) {
      fail("mistral5: routed experts must be VTQ types 64..69 (got up={}, down={})",
           ggml_type_name(tu->type), ggml_type_name(td->type));
    }
    m.vtype_up = static_cast<int>(tu->type);
    m.vtype_down = static_cast<int>(td->type);
    m.up_exp_bytes = static_cast<size_t>(exp_ff) * static_cast<size_t>(D_lat >> 7) *
                     static_cast<size_t>(quant::vtq::block_bytes(m.vtype_up));
    m.down_exp_bytes = static_cast<size_t>(D_lat) * static_cast<size_t>(exp_ff >> 7) *
                       static_cast<size_t>(quant::vtq::block_bytes(m.vtype_down));
    if (static_cast<uint64_t>(E) * static_cast<uint64_t>(m.up_exp_bytes) > tu->nbytes) {
      fail("mistral5: routed expert tensor '{}' byte size {} too small for {} experts", tu->name, tu->nbytes, E);
    }
    if (static_cast<uint64_t>(E) * static_cast<uint64_t>(m.down_exp_bytes) > td->nbytes) {
      fail("mistral5: routed expert tensor '{}' byte size {} too small for {} experts", td->name, td->nbytes, E);
    }
    if (is_mtp && ep_aux) {
      // Keep 100% of MTP blk.0 experts on NVLink clique (ZERO PCIe during MTP drafting!)
      m.e0 = (Rk.s_rank * E) / Rk.s_world;
      m.E_l = ((Rk.s_rank + 1) * E) / Rk.s_world - m.e0;
    } else {
      m.e0 = Rk.e0;
      m.E_l = Rk.E_l;
    }
  }

  void load_rank_dense_and_scratch(RankCtx& Rk) {
    VX_CK(cudaSetDevice(Rk.dev));
    Rk.layers.resize(static_cast<size_t>(hp.n_layer));
    if (Rk.is_ep_aux) {
      // Pure Routed-MoE Co-Processor rank: ZERO dense weights, ZERO GDP/MQA/KV/LM/MTP!
      for (int l = 0; l < hp.n_layer; ++l) {
        LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        lw.is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
        lw.ffn_kind = ffn_kinds[static_cast<size_t>(l)];
        if (lw.ffn_kind == model::FfnKind::MoE) {
          load_moe_dense_part(*mf, std::format("blk.{}.", l), Rk, lw.moe, false);
        }
      }
      const int br = Rk.buf_rows;
      if (mtp_mf || d2_want_live) {
        const int chain_cap = (max_verify_chain > 4) ? (W >= 4 ? 4 : (W >= 2 ? 2 : 1)) : 8;
        Rk.max_ver_chains = std::min(cfg.max_requests, chain_cap);
      }
      VX_CK_ALLOC(cudaMalloc(&Rk.d_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_top_w, static_cast<size_t>(br) * K_top * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_buf, static_cast<size_t>(br) * D_lat * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f16[0], static_cast<size_t>(br) * D_lat * sizeof(__half)));
      const int cap_limit = (br > 1024 && W >= 4) ? 20480 : 10240;
      Rk.max_cells_cap = std::min(br * K_top, cap_limit);
      Rk.det_cells_cap = std::min(Rk.max_cells_cap, 64 * K_top);
      VX_CK_ALLOC(cudaMalloc(&Rk.d_z_xq, static_cast<size_t>(br) * (D_lat >> 7) * sizeof(kern::VtqAct128)));
      if (cfg.exact_mode) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_z_rot_f32, static_cast<size_t>(br) * D_lat * sizeof(float)));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h_rot, static_cast<size_t>(Rk.max_cells_cap) * exp_ff * sizeof(float)));
      }
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h, static_cast<size_t>(Rk.max_cells_cap) * exp_ff * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_hq, static_cast<size_t>(Rk.max_cells_cap) * (exp_ff >> 7) * sizeof(kern::VtqAct128)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_out, static_cast<size_t>(Rk.det_cells_cap) * D_lat * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_up, static_cast<size_t>(E) * sizeof(uint64_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_down, static_cast<size_t>(E) * sizeof(uint64_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_starts, static_cast<size_t>(E + 1) * sizeof(int32_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_row, static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_w, static_cast<size_t>(Rk.max_cells_cap) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_counts, 2 * sizeof(int32_t)));
      return;
    }
    int gdp_i = 0, mqa_i = 0;

    for (int l = 0; l < hp.n_layer; ++l) {
      LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
      lw.is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
      lw.ffn_kind = ffn_kinds[static_cast<size_t>(l)];
      if (l < Rk.layer_beg || l >= Rk.layer_end) continue;
      const std::string pfx = std::format("blk.{}.", l);
      lw.mixer_idx = lw.is_gdp ? gdp_i++ : mqa_i++;
      lw.attn_wr = precompute_wide_res(*mf, pfx, "attn", max_forget);

      if (lw.is_gdp) {
        GdpLayerWeights& g = lw.gdp;
        g.attn_norm = upload_f32_tensor(*mf, find_role(*mf, pfx, "attn_norm"), 0, D);
        const auto* tq = find_role(*mf, pfx, "attn_q");
        const auto* tk = find_role(*mf, pfx, "attn_k");
        const auto* tv = find_role(*mf, pfx, "attn_v");
        const auto* tg = find_role(*mf, pfx, "attn_gate");
        require_linear_type(tq, "gdp attn_q");
        require_linear_type(tk, "gdp attn_k");
        require_linear_type(tv, "gdp attn_v");
        require_linear_type(tg, "gdp attn_gate");
        if (tq->type == tk->type && tq->type == tv->type) {
          g.qkv_fused = true;
          g.qkv_gate_fused = (tq->type == tg->type);
          const uint64_t rb = row_bytes_checked(tq->type, D, "gdp_qkv");
          if (static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 128ULL * rb > tq->nbytes ||
              static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 384ULL * rb > tk->nbytes ||
              static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 192ULL * rb > tv->nbytes ||
              (g.qkv_gate_fused && static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 64ULL * rb > tg->nbytes)) {
            fail("mistral5: GDP QKV/gate tensor byte size too small in layer {}", l);
          }
          const size_t q_b = static_cast<size_t>(Rk.H_l * 128) * static_cast<size_t>(rb);
          const size_t k_b = static_cast<size_t>(Rk.H_l * 384) * static_cast<size_t>(rb);
          const size_t v_b = static_cast<size_t>(Rk.H_l * 192) * static_cast<size_t>(rb);
          const size_t g_b = g.qkv_gate_fused ? static_cast<size_t>(Rk.H_l * 64) * static_cast<size_t>(rb) : 0ULL;
          g.qkv_w.type = tq->type;
          g.qkv_w.rows = Rk.H_l * (g.qkv_gate_fused ? 768 : 704);
          g.qkv_w.cols = D;
          g.qkv_w.bytes = q_b + k_b + v_b + g_b;
          if (tq->type == static_cast<uint32_t>(GgmlType::Q8_0) && (D & 127) == 0) {
            std::vector<uint8_t> raw(g.qkv_w.bytes), q8s(g.qkv_w.bytes);
            std::memcpy(raw.data(), mf->tensor_data(*tq) + static_cast<size_t>(Rk.h0 * 128) * static_cast<size_t>(rb), q_b);
            std::memcpy(raw.data() + q_b, mf->tensor_data(*tk) + static_cast<size_t>(Rk.h0 * 384) * static_cast<size_t>(rb), k_b);
            std::memcpy(raw.data() + q_b + k_b, mf->tensor_data(*tv) + static_cast<size_t>(Rk.h0 * 192) * static_cast<size_t>(rb), v_b);
            if (g.qkv_gate_fused) {
              std::memcpy(raw.data() + q_b + k_b + v_b,
                          mf->tensor_data(*tg) + static_cast<size_t>(Rk.h0 * 64) * static_cast<size_t>(rb), g_b);
            }
            pack_q8_0_to_q8s(raw.data(), q8s.data(), g.qkv_w.rows, D, load_threads);
            VX_CK_ALLOC(cudaMalloc(&g.qkv_w.ptr, g.qkv_w.bytes));
            VX_CK(cudaMemcpy(g.qkv_w.ptr, q8s.data(), g.qkv_w.bytes, cudaMemcpyHostToDevice));
            g.qkv_w.type = kern::kM5TypeQ8S;
          } else {
            VX_CK_ALLOC(cudaMalloc(&g.qkv_w.ptr, g.qkv_w.bytes));
            uint8_t* dst = static_cast<uint8_t*>(g.qkv_w.ptr);
            VX_CK(cudaMemcpy(dst, mf->tensor_data(*tq) + static_cast<size_t>(Rk.h0 * 128) * static_cast<size_t>(rb),
                             q_b, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(dst + q_b, mf->tensor_data(*tk) + static_cast<size_t>(Rk.h0 * 384) * static_cast<size_t>(rb),
                             k_b, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(dst + q_b + k_b, mf->tensor_data(*tv) + static_cast<size_t>(Rk.h0 * 192) * static_cast<size_t>(rb),
                             v_b, cudaMemcpyHostToDevice));
            if (g.qkv_gate_fused) {
              VX_CK(cudaMemcpy(dst + q_b + k_b + v_b,
                               mf->tensor_data(*tg) + static_cast<size_t>(Rk.h0 * 64) * static_cast<size_t>(rb),
                               g_b, cudaMemcpyHostToDevice));
            }
          }
        } else {
          g.qkv_fused = false;
          g.qkv_gate_fused = false;
          g.attn_q = upload_row_slice(*mf, tq, Rk.h0 * 128, Rk.H_l * 128, D, "attn_q");
          g.attn_k = upload_row_slice(*mf, tk, Rk.h0 * 384, Rk.H_l * 384, D, "attn_k");
          g.attn_v = upload_row_slice(*mf, tv, Rk.h0 * 192, Rk.H_l * 192, D, "attn_v");
        }
        if (!g.qkv_gate_fused) {
          g.attn_gate = upload_row_slice(*mf, tg, Rk.h0 * 64, Rk.H_l * 64, D, "attn_gate");
        }
        g.ssm_out = upload_col_slice(*mf, find_role(*mf, pfx, "ssm_out"),
                                     Rk.h0 * 64, Rk.H_l * 64, H_gdp * 64, D, "ssm_out");
        const auto* ta = find_role(*mf, pfx, "ssm_alpha");
        const auto* tb = find_role(*mf, pfx, "ssm_beta");
        require_linear_type(ta, "gdp ssm_alpha");
        require_linear_type(tb, "gdp ssm_beta");
        if (ta->type == tb->type) {
          g.ab_fused = true;
          const uint64_t rb = row_bytes_checked(ta->type, D, "gdp_ab");
          if (static_cast<uint64_t>(Rk.h0 + Rk.H_l) * rb > ta->nbytes ||
              static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 3ULL * rb > tb->nbytes) {
            fail("mistral5: GDP alpha/beta tensor byte size too small in layer {}", l);
          }
          const size_t a_b = static_cast<size_t>(Rk.H_l) * static_cast<size_t>(rb);
          const size_t b_b = static_cast<size_t>(Rk.H_l * 3) * static_cast<size_t>(rb);
          g.ab_w.type = ta->type;
          g.ab_w.rows = Rk.H_l * 4;
          g.ab_w.cols = D;
          g.ab_w.bytes = a_b + b_b;
          if (ta->type == static_cast<uint32_t>(GgmlType::Q8_0) && (D & 127) == 0) {
            std::vector<uint8_t> raw(g.ab_w.bytes), q8s(g.ab_w.bytes);
            std::memcpy(raw.data(), mf->tensor_data(*ta) + static_cast<size_t>(Rk.h0) * static_cast<size_t>(rb), a_b);
            std::memcpy(raw.data() + a_b, mf->tensor_data(*tb) + static_cast<size_t>(Rk.h0 * 3) * static_cast<size_t>(rb), b_b);
            pack_q8_0_to_q8s(raw.data(), q8s.data(), g.ab_w.rows, D, load_threads);
            VX_CK_ALLOC(cudaMalloc(&g.ab_w.ptr, g.ab_w.bytes));
            VX_CK(cudaMemcpy(g.ab_w.ptr, q8s.data(), g.ab_w.bytes, cudaMemcpyHostToDevice));
            g.ab_w.type = kern::kM5TypeQ8S;
          } else {
            VX_CK_ALLOC(cudaMalloc(&g.ab_w.ptr, g.ab_w.bytes));
            uint8_t* dst = static_cast<uint8_t*>(g.ab_w.ptr);
            VX_CK(cudaMemcpy(dst, mf->tensor_data(*ta) + static_cast<size_t>(Rk.h0) * static_cast<size_t>(rb),
                             a_b, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(dst + a_b, mf->tensor_data(*tb) + static_cast<size_t>(Rk.h0 * 3) * static_cast<size_t>(rb),
                             b_b, cudaMemcpyHostToDevice));
          }
        } else {
          g.ab_fused = false;
          g.ssm_alpha = upload_row_slice(*mf, ta, Rk.h0, Rk.H_l, D, "ssm_alpha");
          g.ssm_beta = upload_row_slice(*mf, tb, Rk.h0 * 3, Rk.H_l * 3, D, "ssm_beta");
        }

        // Shard conv1d weights [4, 16896] into [4, H_l * 704] matching [q_local, k_local, v_local]
        const auto* tc = find_role(*mf, pfx, "ssm_conv1d");
        const auto conv_full = dequant_tensor_f32_host(*mf, tc);
        const int full_C = H_gdp * 704;
        if (conv_full.size() < static_cast<size_t>(full_C) * 4) {
          fail("mistral5: '{}' has {} elements, expected at least {}", tc->name, conv_full.size(),
               static_cast<size_t>(full_C) * 4);
        }
        std::vector<float> conv_local(static_cast<size_t>(Rk.H_l * 704) * 4, 0.0f);
        const bool transposed = (tc->shape.size() >= 2 && tc->shape[0] != 4 && tc->shape[1] == 4);
        auto get_cw = [&](int ch, int k) -> float {
          return transposed ? conv_full[static_cast<size_t>(k) * full_C + ch]
                            : conv_full[static_cast<size_t>(ch) * 4 + k];
        };
        int dst_c = 0;
        for (int i = 0; i < Rk.H_l * 128; ++i, ++dst_c)
          for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(Rk.h0 * 128 + i, k);
        for (int i = 0; i < Rk.H_l * 384; ++i, ++dst_c)
          for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(H_gdp * 128 + Rk.h0 * 384 + i, k);
        for (int i = 0; i < Rk.H_l * 192; ++i, ++dst_c)
          for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(H_gdp * 512 + Rk.h0 * 192 + i, k);
        g.conv_w = upload_f32_slice(conv_local, 0, static_cast<int>(conv_local.size()));

        g.ssm_a = upload_f32_tensor(*mf, find_role(*mf, pfx, "ssm_a"), Rk.h0, Rk.H_l);
        g.dt_bias = upload_f32_tensor(*mf, find_role(*mf, pfx, "ssm_dt.bias"), Rk.h0, Rk.H_l);
        const auto* tsn = find_role(*mf, pfx, "ssm_norm");
        const auto sn_full = dequant_tensor_f32_host(*mf, tsn);
        if (static_cast<int>(sn_full.size()) == 64) {
          std::vector<float> sn_rep(static_cast<size_t>(Rk.H_l) * 64);
          for (int h = 0; h < Rk.H_l; ++h)
            std::memcpy(sn_rep.data() + static_cast<size_t>(h) * 64, sn_full.data(), 64 * sizeof(float));
          g.ssm_norm = upload_f32_slice(sn_rep, 0, Rk.H_l * 64);
        } else if (sn_full.size() >= static_cast<size_t>(H_gdp) * 64) {
          g.ssm_norm = upload_f32_slice(sn_full, Rk.h0 * 64, Rk.H_l * 64);
        } else {
          fail("mistral5: '{}' has {} elements, expected 64 or {}", tsn->name, sn_full.size(), H_gdp * 64);
        }
      } else {
        load_mqa_block(*mf, pfx, Rk, lw.mqa);
      }

      if (lw.ffn_kind == model::FfnKind::DenseReLU2) {
        lw.ffn_wr = precompute_wide_res(*mf, pfx, "ffn", max_forget);
        lw.dense.ffn_norm = upload_f32_tensor(*mf, find_role(*mf, pfx, "ffn_norm"), 0, D);
        lw.dense.ffn_up = upload_row_slice(*mf, find_role(*mf, pfx, "ffn_up"), Rk.f0, Rk.F_l, D, "ffn_up");
        lw.dense.ffn_down = upload_col_slice(*mf, find_role(*mf, pfx, "ffn_down"),
                                             Rk.f0, Rk.F_l, dense_ff, D, "ffn_down");
      } else if (lw.ffn_kind == model::FfnKind::MoE) {
        lw.ffn_wr = precompute_wide_res(*mf, pfx, "ffn", max_forget);
        const auto sc_raw = dequant_tensor_f32_host(*mf, find_role(*mf, pfx, "ffn_shortcut_wide_res_read"));
        if (sc_raw.size() < 3) fail("mistral5: '{}ffn_shortcut_wide_res_read' has {} elements, expected >= 3", pfx, sc_raw.size());
        for (int s = 0; s < 3; ++s) lw.sc_read_w[s] = host_sigmoid(sc_raw[static_cast<size_t>(s)]);
        load_moe_dense_part(*mf, pfx, Rk, lw.moe);
      }
    }

    // Global readout, vocab-sharded LM head, and optional MTP sidecar (Stage 1 / owns_head_and_mtp ONLY!)
    if (Rk.owns_head_and_mtp) {
      Rk.output_norm = upload_f32_tensor(*mf, find_role(*mf, "", "output_norm"), 0, D);
      const auto ro_raw = dequant_tensor_f32_host(*mf, find_role(*mf, "", "wide_res_readout"));
      if (ro_raw.size() < 3) fail("mistral5: 'wide_res_readout' has {} elements, expected >= 3", ro_raw.size());
      for (int s = 0; s < 3; ++s) Rk.readout_w[s] = host_sigmoid(ro_raw[static_cast<size_t>(s)]);
      const auto* t_out = find_role(*mf, "", "output", false);
      if (!t_out) t_out = find_role(*mf, "", "token_embd");
      Rk.lm_head = upload_row_slice(*mf, t_out, Rk.v0, Rk.V_l, D, "output");

      if (mtp_mf) {
        Rk.mtp.loaded = true;
        Rk.mtp.norm_e = upload_f32_tensor(*mtp_mf, find_role(*mtp_mf, "", "mtp.norm_e"), 0, D);
        Rk.mtp.norm_h = upload_f32_tensor(*mtp_mf, find_role(*mtp_mf, "", "mtp.norm_h"), 0, D);
        Rk.mtp.proj = upload_row_slice(*mtp_mf, find_role(*mtp_mf, "", "mtp.proj"), 0, D, 2 * D, "mtp.proj");
        load_mqa_block(*mtp_mf, "mtp.blk.0.", Rk, Rk.mtp.mqa);
        load_moe_dense_part(*mtp_mf, "mtp.blk.0.", Rk, Rk.mtp.moe, true);
        Rk.mtp.final_norm = upload_f32_tensor(*mtp_mf, find_role_any(*mtp_mf, "", {"mtp.norm", "output_norm"}), 0, D);
      }
    }

    // Allocate per-slot state pools (sized to this stage's local GDP/MQA layers!)
    const size_t kv_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);
    if (Rk.n_gdp_local > 0) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_S, static_cast<size_t>(cfg.max_requests) * Rk.n_gdp_local * Rk.H_l * 64 * 128 * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_conv, static_cast<size_t>(cfg.max_requests) * Rk.n_gdp_local * 3 * Rk.H_l * 704 * sizeof(float)));
    }
    if (Rk.n_mqa_local > 0) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_k, static_cast<size_t>(cfg.max_requests) * Rk.n_mqa_local * cfg.max_context * 256 * kv_eb));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_v, static_cast<size_t>(cfg.max_requests) * Rk.n_mqa_local * cfg.max_context * 256 * kv_eb));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_k, static_cast<size_t>(cfg.max_requests) * Rk.n_mqa_local * cfg.max_context * 128 * kv_eb));
    }
    if (Rk.owns_head_and_mtp) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_h_final, static_cast<size_t>(cfg.max_requests) * D * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_h_mtp, static_cast<size_t>(cfg.max_requests) * D * sizeof(float)));
      if (mtp_mf) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_k, static_cast<size_t>(cfg.max_requests) * cfg.max_context * 256 * kv_eb));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_v, static_cast<size_t>(cfg.max_requests) * cfg.max_context * 256 * kv_eb));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_idx_k, static_cast<size_t>(cfg.max_requests) * cfg.max_context * 128 * kv_eb));
      }
    }
    if (mtp_mf || d2_want_live) {
      // Speculative verify temporary state snapshots (sized for max_ver_chains * max_verify_chain).
      const int chain_cap = (max_verify_chain > 4) ? (W >= 4 ? 4 : (W >= 2 ? 2 : 1)) : 8;
      Rk.max_ver_chains = std::min(cfg.max_requests, chain_cap);
      if (Rk.n_gdp_local > 0) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_S_ver,
                               static_cast<size_t>(Rk.max_ver_chains) * max_verify_chain * Rk.n_gdp_local * Rk.H_l * 64 * 128 * sizeof(float)));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_conv_ver,
                               static_cast<size_t>(Rk.max_ver_chains) * max_verify_chain * Rk.n_gdp_local * 3 * Rk.H_l * 704 * sizeof(float)));
      }
      if (Rk.owns_head_and_mtp) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_h_final_ver,
                               static_cast<size_t>(Rk.max_ver_chains) * max_verify_chain * D * sizeof(float)));
      }
    }

    // Allocate activation scratch buffers
    const int br = Rk.buf_rows;
    VX_CK_ALLOC(cudaMalloc(&Rk.d_emb, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_streams, static_cast<size_t>(br) * 3 * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_x_mix, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_x_sc, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_x_ffn, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_qkv, static_cast<size_t>(br) * Rk.H_l * 704 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_qkv_conv, static_cast<size_t>(br) * Rk.H_l * 704 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_gate, static_cast<size_t>(br) * Rk.H_l * 64 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_a_buf, static_cast<size_t>(br) * Rk.H_l * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_b_buf, static_cast<size_t>(br) * Rk.H_l * 3 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_u_gdp, static_cast<size_t>(br) * Rk.H_l * 64 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_q_mqa, static_cast<size_t>(br) * Rk.Q_l * 256 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_k_mqa, static_cast<size_t>(br) * 256 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_v_mqa, static_cast<size_t>(br) * 256 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_attn_out, static_cast<size_t>(br) * Rk.Q_l * 256 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_k_idx_raw, static_cast<size_t>(br) * idx_D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_k_idx, static_cast<size_t>(br) * idx_D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_q_ln, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_q, static_cast<size_t>(br) * idx_H * idx_D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_w, static_cast<size_t>(br) * idx_H * sizeof(float)));
    // Pre-allocate fixed-address graph-only DSA scratch for kLl8MaxRows when sparse attention can trigger (P1-01).
    if ((Rk.n_mqa_local > 0 || (Rk.owns_head_and_mtp && mtp_mf)) && cfg.max_context > idx_topk) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_scores_graph,
                             static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(cfg.max_context) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_topk_graph,
                             static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(idx_topk) * sizeof(int32_t)));
    }
    const size_t split_attn_slots = std::max<size_t>(static_cast<size_t>(std::max(cfg.max_rows, 64)) * 16ULL,
                                                     static_cast<size_t>(br));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_split_attn, split_attn_slots * static_cast<size_t>(Rk.Q_l) * 258ULL * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ff_h, static_cast<size_t>(br) * std::max(Rk.F_l, Rk.SF_l) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_router_logits, static_cast<size_t>(br) * E * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_top_w, static_cast<size_t>(br) * K_top * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_in, static_cast<size_t>(br) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_norm, static_cast<size_t>(br) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_u_routed, static_cast<size_t>(br) * D * sizeof(float)));
    if (Rk.owns_head_and_mtp) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_h_final, static_cast<size_t>(br) * D * sizeof(float)));
      if (mtp_mf) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_cat, static_cast<size_t>(br) * 2 * D * sizeof(float)));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_x, static_cast<size_t>(br) * D * sizeof(float)));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_res, static_cast<size_t>(br) * D * sizeof(float)));
      }
    }
    if (pp_hybrid && (Rk.rank == 0 || Rk.rank == s1_beg())) {
      const size_t pp_bytes = static_cast<size_t>(pp_buf_rows) * 3ULL * static_cast<size_t>(D) * sizeof(float);
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_pp_streams[p], pp_bytes));
      }
    }
    const size_t ar_elems = static_cast<size_t>(br) * (D_lat + D);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_buf, ar_elems * sizeof(float)));
    if (Rk.s_world > 1) {
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f16[p], ar_elems * sizeof(__half)));
        if (cfg.exact_mode || cfg.reproducible) {
          VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f32[p], ar_elems * sizeof(float)));
        }
      }
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_ar_buf, ar_elems * sizeof(float), cudaHostAllocPortable));
    }
    const int max_k_q8 = std::max({D, Rk.F_l, Rk.SF_l, Rk.Q_l * 256, 2 * D});
    VX_CK_ALLOC(cudaMalloc(&Rk.d_q8_x, static_cast<size_t>(br) * static_cast<size_t>((max_k_q8 + 31) / 32) * 36));

    // MoE grouped VTQ scratch: 10240 cells for chunk<=1024 or PP-Hybrid micro-chunks, 20480 for chunk=2048 on 4+ GPUs
    const int cap_limit = (!pp_hybrid && br > 1024 && Rk.s_world >= 4) ? 20480 : 10240;
    Rk.max_cells_cap = std::min(br * K_top, cap_limit);
    Rk.det_cells_cap = std::min(Rk.max_cells_cap, 64 * K_top);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_xq, static_cast<size_t>(br) * (D_lat >> 7) * sizeof(kern::VtqAct128)));
    if (cfg.exact_mode) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_z_rot_f32, static_cast<size_t>(br) * D_lat * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h_rot, static_cast<size_t>(Rk.max_cells_cap) * exp_ff * sizeof(float)));
    }
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h, static_cast<size_t>(Rk.max_cells_cap) * exp_ff * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_hq, static_cast<size_t>(Rk.max_cells_cap) * (exp_ff >> 7) * sizeof(kern::VtqAct128)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_out, static_cast<size_t>(Rk.det_cells_cap) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_up, static_cast<size_t>(E) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_down, static_cast<size_t>(E) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_starts, static_cast<size_t>(E + 1) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_row, static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_w, static_cast<size_t>(Rk.max_cells_cap) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_counts, 2 * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ll8_epoch, sizeof(uint32_t)));
    const uint32_t init_ll8_epoch = 1u;
    VX_CK(cudaMemcpy(Rk.d_ll8_epoch, &init_ll8_epoch, sizeof(uint32_t), cudaMemcpyHostToDevice));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_val, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_idx, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_zsum, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(float)));

    VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_ids, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_pos_ids, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_slots, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_offs, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_lens, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_emb_ver, static_cast<size_t>(kLl8MaxRows) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_pos_ids, sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_chain_toks, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_chain_probs, static_cast<size_t>(kLl8MaxRows) * sizeof(float)));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_mtp_chain_toks, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_mtp_chain_probs, static_cast<size_t>(kLl8MaxRows) * sizeof(float), cudaHostAllocPortable));

    // Logits & zero-copy GPU Top-K / grammar / penalty scratch (Stage 1 / owns_head_and_mtp ONLY!)
    if (Rk.owns_head_and_mtp) {
      Rk.logits_rows_cap = std::min(br, 16);
      VX_CK_ALLOC(cudaMalloc(&Rk.d_logits, static_cast<size_t>(Rk.logits_rows_cap) * Rk.V_l * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_val, static_cast<size_t>(br) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_idx, static_cast<size_t>(br) * sizeof(int32_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_zsum, static_cast<size_t>(br) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mask_words,
                             static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(mask_stride_words) * sizeof(uint32_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_pen_desc, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5PenaltyDesc)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_vals, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_ids, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_cnt, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
    }
    VX_CK_ALLOC(cudaMalloc(&Rk.d_trace7, 7 * sizeof(float)));

    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_w, static_cast<size_t>(br) * K_top * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_val, static_cast<size_t>(br) * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_idx, static_cast<size_t>(br) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_zsum, static_cast<size_t>(br) * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_vals, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_ids, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_cnt, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    for (int p = 0; p < 2; ++p) {
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ptrs_up[p], static_cast<size_t>(E) * sizeof(uint64_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ptrs_down[p], static_cast<size_t>(E) * sizeof(uint64_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_starts[p], static_cast<size_t>(E + 1) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_row[p], static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_w[p], static_cast<size_t>(Rk.max_cells_cap) * sizeof(float), cudaHostAllocPortable));
    }
  }

  void swizzle_experts_parallel(const gguf::ModelFiles& src_mf, const std::string& pfx,
                                MoeLayerWeights& m, int le_beg, int le_count,
                                uint8_t* dst_up, uint8_t* dst_down) {
    if (le_count <= 0) return;
    const auto* tu = find_role(src_mf, pfx, "ffn_up_exps");
    const auto* td = find_role(src_mf, pfx, "ffn_down_exps");
    const uint8_t* src_up_base = src_mf.tensor_data(*tu);
    const uint8_t* src_dn_base = src_mf.tensor_data(*td);
    const int nt = std::min(load_threads, le_count);
    auto worker = [&](int tid) {
      for (int i = tid; i < le_count; i += nt) {
        const int ge = m.e0 + le_beg + i;
        const uint8_t* su = src_up_base + static_cast<size_t>(ge) * m.up_exp_bytes;
        const uint8_t* sd = src_dn_base + static_cast<size_t>(ge) * m.down_exp_bytes;
        uint8_t* du = dst_up + static_cast<size_t>(i) * m.up_exp_bytes;
        uint8_t* dd = dst_down + static_cast<size_t>(i) * m.down_exp_bytes;
        const int nb_up = D_lat >> 7;
        const int nb_dn = exp_ff >> 7;
        const int64_t rs_up = static_cast<int64_t>(nb_up) * quant::vtq::block_bytes(m.vtype_up);
        const int64_t rs_dn = static_cast<int64_t>(nb_dn) * quant::vtq::block_bytes(m.vtype_down);
        quant::vtq::pack_vtq_matrix_qp(m.vtype_up, su, rs_up, du, exp_ff, nb_up);
        quant::vtq::pack_vtq_matrix_qp(m.vtype_down, sd, rs_dn, dd, D_lat, nb_dn);
      }
    };
    run_parallel_slices(nt, [&](int tid, int /*n*/) { worker(tid); });
  }

  void copy_experts_raw_parallel(const gguf::ModelFiles& src_mf, const std::string& pfx,
                                 const MoeLayerWeights& m, uint8_t* dst_up, uint8_t* dst_down) {
    if (m.E_l <= 0) return;
    const auto* tu = find_role(src_mf, pfx, "ffn_up_exps");
    const auto* td = find_role(src_mf, pfx, "ffn_down_exps");
    const uint8_t* src_up = src_mf.tensor_data(*tu) + static_cast<size_t>(m.e0) * m.up_exp_bytes;
    const uint8_t* src_dn = src_mf.tensor_data(*td) + static_cast<size_t>(m.e0) * m.down_exp_bytes;
    const int nt = std::min(load_threads, m.E_l);
    auto worker = [&](int tid, int n) {
      const int e_beg = (tid * m.E_l) / n;
      const int e_end = ((tid + 1) * m.E_l) / n;
      if (e_beg >= e_end) return;
      const size_t cnt = static_cast<size_t>(e_end - e_beg);
      std::memcpy(dst_up + static_cast<size_t>(e_beg) * m.up_exp_bytes,
                  src_up + static_cast<size_t>(e_beg) * m.up_exp_bytes,
                  cnt * m.up_exp_bytes);
      std::memcpy(dst_down + static_cast<size_t>(e_beg) * m.down_exp_bytes,
                  src_dn + static_cast<size_t>(e_beg) * m.down_exp_bytes,
                  cnt * m.down_exp_bytes);
    };
    run_parallel_slices(nt, worker);
  }

  void start_promo_worker() {
    if (promo_thread.joinable()) return;
    promo_stop = false;
    for (int r = 0; r < kMaxWorld; ++r) {
      promo_gpu_recorded[r].store(false, std::memory_order_relaxed);
      promo_err[r].store(0, std::memory_order_relaxed);
    }
    promo_thread = std::thread([this] {
      while (true) {
        PromoJob job{};
        {
          std::unique_lock<std::mutex> lk(promo_mu);
          promo_cv.wait(lk, [&] { return promo_stop || !promo_q.empty(); });
          if (promo_stop && promo_q.empty()) break;
          job = promo_q.front();
          promo_q.pop_front();
        }
        RankCtx& Rk = ranks[static_cast<size_t>(job.rank)];
        MoeLayerWeights& m = *job.moe;
        cudaError_t ce = cudaSuccess;
        try {
          std::memcpy(Rk.h_promo_raw_up, m.host_up_raw(job.cand_le), m.up_exp_bytes);
          std::memcpy(Rk.h_promo_raw_down, m.host_down_raw(job.cand_le), m.down_exp_bytes);
          ce = cudaSetDevice(Rk.dev);
          if (ce == cudaSuccess) ce = cudaStreamWaitEvent(Rk.promo_stream, Rk.compute_done, 0);
          if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(Rk.d_promo_raw_up, Rk.h_promo_raw_up, m.up_exp_bytes,
                                 cudaMemcpyHostToDevice, Rk.promo_stream);
          }
          if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(Rk.d_promo_raw_down, Rk.h_promo_raw_down, m.down_exp_bytes,
                                 cudaMemcpyHostToDevice, Rk.promo_stream);
          }
          if (ce == cudaSuccess) {
            uint8_t* dst_up = m.d_up_slab + static_cast<size_t>(job.vic_slot) * m.up_exp_bytes;
            uint8_t* dst_dn = m.d_down_slab + static_cast<size_t>(job.vic_slot) * m.down_exp_bytes;
            kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_up, Rk.d_promo_raw_up, dst_up, exp_ff, D_lat, Rk.promo_stream);
            kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_down, Rk.d_promo_raw_down, dst_dn, D_lat, exp_ff, Rk.promo_stream);
            ce = cudaGetLastError();
          }
          if (ce == cudaSuccess) ce = cudaEventRecord(Rk.promo_done, Rk.promo_stream);
        } catch (...) {
          ce = cudaErrorUnknown;
        }
        if (ce != cudaSuccess) promo_err[job.rank].store(static_cast<int>(ce), std::memory_order_release);
        {
          std::lock_guard<std::mutex> lk(promo_mu);
          promo_gpu_recorded[job.rank].store(true, std::memory_order_release);
        }
        promo_done_cv.notify_all();
      }
    });
  }

  void stop_promo_worker() {
    if (!promo_thread.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(promo_mu);
      promo_stop = true;
    }
    promo_cv.notify_all();
    promo_thread.join();
  }

  void reap_rank_promo(RankCtx& Rk, bool block) {
    if (!Rk.promo_inflight) return;
    if (!promo_gpu_recorded[Rk.rank].load(std::memory_order_acquire)) {
      if (!block) return;
      std::unique_lock<std::mutex> lk(promo_mu);
      promo_done_cv.wait(lk, [&] { return promo_gpu_recorded[Rk.rank].load(std::memory_order_acquire) || promo_stop; });
    }
    const int err_i = promo_err[Rk.rank].exchange(0, std::memory_order_acq_rel);
    if (err_i != 0) {
      Rk.promo_inflight = false;
      Rk.promo_moe = nullptr;
      Rk.promo_le = -1;
      Rk.promo_slot = -1;
      promo_gpu_recorded[Rk.rank].store(false, std::memory_order_release);
      VX_CK(static_cast<cudaError_t>(err_i));
    }
    VX_CK(cudaSetDevice(Rk.dev));
    if (block) {
      VX_CK(cudaEventSynchronize(Rk.promo_done));
    } else {
      const cudaError_t q = cudaEventQuery(Rk.promo_done);
      if (q == cudaErrorNotReady) return;
      VX_CK(q);
    }
    if (Rk.promo_moe && Rk.promo_le >= 0 && Rk.promo_slot >= 0) {
      Rk.promo_moe->vram_slot[static_cast<size_t>(Rk.promo_le)] = Rk.promo_slot;
      Rk.promo_moe->slot_exp[static_cast<size_t>(Rk.promo_slot)] = Rk.promo_le;
      ++s3_cache_promos;
    }
    Rk.promo_inflight = false;
    Rk.promo_moe = nullptr;
    Rk.promo_le = -1;
    Rk.promo_slot = -1;
    promo_gpu_recorded[Rk.rank].store(false, std::memory_order_relaxed);
  }

  void load_rank_experts(RankCtx& Rk, uint64_t& out_total_bytes, uint64_t& out_res_bytes) {
    VX_CK(cudaSetDevice(Rk.dev));
    struct MoeRef {
      const gguf::ModelFiles* src_mf;
      std::string pfx;
      MoeLayerWeights* m;
      bool is_mtp;
    };
    std::vector<MoeRef> refs;
    for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
        refs.push_back({mf, std::format("blk.{}.", l), &Rk.layers[static_cast<size_t>(l)].moe, false});
      }
    }
    int mtp_ref_idx = -1;
    if (Rk.mtp.loaded) {
      mtp_ref_idx = static_cast<int>(refs.size());
      refs.push_back({mtp_mf.get(), "mtp.blk.0.", &Rk.mtp.moe, true});
    }
    if (refs.empty()) return;

    size_t max_up_b = 0, max_dn_b = 0;
    uint64_t total_need = 0;
    for (const auto& rf : refs) {
      max_up_b = std::max(max_up_b, rf.m->up_exp_bytes);
      max_dn_b = std::max(max_dn_b, rf.m->down_exp_bytes);
      total_need += static_cast<uint64_t>(rf.m->E_l) * (rf.m->up_exp_bytes + rf.m->down_exp_bytes);
    }
    out_total_bytes = total_need;

    size_t vram_free = 0, vram_total = 0;
    VX_CK(cudaMemGetInfo(&vram_free, &vram_total));
    const uint64_t lazy_res_b = static_cast<uint64_t>(lazy_prefill_scratch_reserve_bytes(Rk));
    const uint64_t margin_b = static_cast<uint64_t>(std::max(0.25, cfg.vram_margin_gb) * 1e9) + lazy_res_b;
    uint64_t budget = (vram_free > margin_b) ? (vram_free - margin_b) : 0ULL;
    if (cfg.expert_vram_gb >= 0.0) {
      const uint64_t cap = static_cast<uint64_t>(cfg.expert_vram_gb * 1e9);
      budget = std::min(budget, cap);
    }

    const bool need_offload = (total_need > budget);
    if (need_offload) {
      if (cpu_moe_enabled && !cpu_moe) {
        cpu_moe = std::make_unique<M5CpuMoePool>(detect_cuda_gpu_numa_node(ranks[0].dev));
      }
      // Double-buffered raw+swizzled staging pool for S3 prefill streaming (2 x 8 experts = ~104 MB VRAM)
      // + 1-expert dedicated async promotion buffer (~3.24 MB VRAM) + rank 0 d_cpu_z_out reserve!
      int per_buf = 8;
      while (per_buf > 2 &&
             static_cast<uint64_t>(4 * per_buf + 1) * (max_up_b + max_dn_b) > std::max<uint64_t>(budget / 4, 32ULL << 20)) {
        per_buf /= 2;
      }
      Rk.stage_slots_per_buf = per_buf;
      const uint64_t cpu_z_res =
          (Rk.rank == 0 || (pp_hybrid && Rk.rank == s1_beg()))
              ? (static_cast<uint64_t>(Rk.buf_rows) * static_cast<uint64_t>(D_lat) * sizeof(float))
              : 0ULL;
      const uint64_t stage_b =
          static_cast<uint64_t>(4 * per_buf + 1) * (max_up_b + max_dn_b) + cpu_z_res;
      for (int p = 0; p < 2; ++p) {
        const size_t sb_u = static_cast<size_t>(per_buf) * max_up_b;
        const size_t sb_d = static_cast<size_t>(per_buf) * max_dn_b;
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_up[p], sb_u));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_down[p], sb_d));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_raw_up[p], sb_u));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_raw_down[p], sb_d));
        // Write-Combined pinned staging bypasses CPU cache RFO traffic (~2x higher streaming write BW!).
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_raw_up[p], sb_u, cudaHostAllocPortable | cudaHostAllocWriteCombined));
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_raw_down[p], sb_d, cudaHostAllocPortable | cudaHostAllocWriteCombined));
      }
      VX_CK_ALLOC(cudaMalloc(&Rk.d_promo_raw_up, max_up_b));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_promo_raw_down, max_dn_b));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_promo_raw_up, max_up_b, cudaHostAllocPortable | cudaHostAllocWriteCombined));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_promo_raw_down, max_dn_b, cudaHostAllocPortable | cudaHostAllocWriteCombined));
      budget = (budget > stage_b) ? (budget - stage_b) : 0ULL;
    }

    // Distribute VRAM expert budget across all MoE layers:
    // Prioritize 100% VRAM residency for MTP blk.0 first (enabling 1-Graph GPU-Fused 3-step MTP drafting
    // even while trunk MoE layers are S3-offloaded!), then distribute remaining VRAM uniformly across trunk layers.
    const uint64_t per_exp_pair = max_up_b + max_dn_b;
    const int n_refs = static_cast<int>(refs.size());
    std::vector<int> res_per_ref(static_cast<size_t>(n_refs), 0);
    if (!need_offload) {
      for (int i = 0; i < n_refs; ++i) res_per_ref[static_cast<size_t>(i)] = refs[static_cast<size_t>(i)].m->E_l;
    } else {
      uint64_t rem_budget = budget;
      int n_trunk = n_refs;
      if (mtp_ref_idx >= 0) {
        const MoeLayerWeights& mm = *refs[static_cast<size_t>(mtp_ref_idx)].m;
        const uint64_t mtp_need = static_cast<uint64_t>(mm.E_l) * (mm.up_exp_bytes + mm.down_exp_bytes);
        if (rem_budget >= mtp_need + (2ULL << 30)) {
          res_per_ref[static_cast<size_t>(mtp_ref_idx)] = mm.E_l;
          rem_budget -= mtp_need;
          --n_trunk;
        }
      }
      const uint64_t slots_avail = (per_exp_pair > 0 && n_trunk > 0) ? (rem_budget / per_exp_pair) : 0ULL;
      const int base = (n_trunk > 0) ? static_cast<int>(slots_avail / static_cast<uint64_t>(n_trunk)) : 0;
      const int extra = (n_trunk > 0) ? static_cast<int>(slots_avail % static_cast<uint64_t>(n_trunk)) : 0;
      int ti = 0;
      for (int i = 0; i < n_refs; ++i) {
        if (i == mtp_ref_idx && res_per_ref[static_cast<size_t>(i)] > 0) continue;
        const int want = base + (ti < extra ? 1 : 0);
        res_per_ref[static_cast<size_t>(i)] = std::min(refs[static_cast<size_t>(i)].m->E_l, want);
        ++ti;
      }
    }

    // Temporary host staging buffer for parallel Quadpair swizzle before GPU upload
    std::vector<uint8_t> tmp_up;
    std::vector<uint8_t> tmp_dn;
    const std::vector<int> empty_nodes;
    const std::vector<int>& numa_nodes = cpu_moe ? cpu_moe->numa_nodes() : empty_nodes;

    out_res_bytes = 0;
    for (int i = 0; i < n_refs; ++i) {
      MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
      m.n_res = res_per_ref[static_cast<size_t>(i)];
      const int n_off = m.E_l - m.n_res;

      if (m.n_res > 0) {
        const size_t ub = static_cast<size_t>(m.n_res) * m.up_exp_bytes;
        const size_t db = static_cast<size_t>(m.n_res) * m.down_exp_bytes;
        tmp_up.resize(ub);
        tmp_dn.resize(db);
        swizzle_experts_parallel(*refs[static_cast<size_t>(i)].src_mf, refs[static_cast<size_t>(i)].pfx,
                                 m, 0, m.n_res, tmp_up.data(), tmp_dn.data());
        VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, ub));
        VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, db));
        VX_CK(cudaMemcpy(m.d_up_slab, tmp_up.data(), ub, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(m.d_down_slab, tmp_dn.data(), db, cudaMemcpyHostToDevice));
        out_res_bytes += ub + db;
      }
      if (n_off > 0) {
        // Initialize dynamic LFU+LRU cache tables and copy ALL E_l canonical raw VTQ experts
        // into NUMA-interleaved 2MB hugepage host RAM (zero 58s cudaHostAlloc stall, 150+ GB/s DDR4!).
        m.vram_slot.assign(static_cast<size_t>(m.E_l), -1);
        m.slot_exp.assign(static_cast<size_t>(m.n_res), -1);
        m.exp_hits.assign(static_cast<size_t>(m.E_l), 0u);
        m.exp_last_used.assign(static_cast<size_t>(m.E_l), 0u);
        m.cache_tick = 0;
        for (int le = 0; le < m.n_res; ++le) {
          m.vram_slot[static_cast<size_t>(le)] = le;
          m.slot_exp[static_cast<size_t>(le)] = le;
        }
        m.h_up_raw_bytes = static_cast<size_t>(m.E_l) * m.up_exp_bytes;
        m.h_down_raw_bytes = static_cast<size_t>(m.E_l) * m.down_exp_bytes;
        m.h_up_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_up_raw_bytes, numa_nodes);
        m.h_down_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_down_raw_bytes, numa_nodes);
        copy_experts_raw_parallel(*refs[static_cast<size_t>(i)].src_mf, refs[static_cast<size_t>(i)].pfx,
                                  m, m.h_up_raw, m.h_down_raw);
      }
    }
  }

  void prof_begin() {
    if (!prof_on) return;
    const int pr = s1_beg();
    VX_CK(cudaSetDevice(ranks[static_cast<size_t>(pr)].dev));
    VX_CK(cudaEventRecord(prof_e0, ranks[static_cast<size_t>(pr)].stream));
  }
  void prof_end(double& dst_ms) {
    if (!prof_on) return;
    const int pr = s1_beg();
    VX_CK(cudaSetDevice(ranks[static_cast<size_t>(pr)].dev));
    VX_CK(cudaEventRecord(prof_e1, ranks[static_cast<size_t>(pr)].stream));
    VX_CK(cudaEventSynchronize(prof_e1));
    float ms = 0.0f;
    VX_CK(cudaEventElapsedTime(&ms, prof_e0, prof_e1));
    dst_ms += static_cast<double>(ms);
  }
  void prof_print(const char* tag) {
    if (!prof_on || prof.calls <= 0) return;
    const double d = static_cast<double>(prof.calls);
    const double tot = (prof.wide_res + prof.gdp_proj + prof.gdp_ssm + prof.mqa_proj + prof.mqa_attn +
                        prof.dense_ffn + prof.moe_route + prof.moe_shared + prof.moe_vtq + prof.allreduce + prof.lm_head) / d;
    std::printf("[m5-prof %-8s n=%d] tot=%.3fms | wide=%.3f gdp_p=%.3f gdp_s=%.3f mqa_p=%.3f mqa_a=%.3f "
                "dense=%.3f moe_r=%.3f moe_sh=%.3f moe_vtq=%.3f ar=%.3f lm=%.3f\n",
                tag, prof.calls, tot,
                prof.wide_res / d, prof.gdp_proj / d, prof.gdp_ssm / d, prof.mqa_proj / d, prof.mqa_attn / d,
                prof.dense_ffn / d, prof.moe_route / d, prof.moe_shared / d, prof.moe_vtq / d,
                prof.allreduce / d, prof.lm_head / d);
    std::fflush(stdout);
    prof.reset();
  }

  bool det_mode() const { return cfg.exact_mode || cfg.reproducible; }

  // ---- Unified LL8 Eligibility & Pass-Boundary Epoch Management (P1-06) ----
  bool can_use_ll8(int64_t n_elems) const {
    return ll8_enabled && n_elems > 0 && static_cast<size_t>(n_elems) <= ll8_stride;
  }

  void begin_ll8_pass() {
    if (!ll8_enabled) return;
    cur_sync_id = ll8_next_slot;
    const int r_end = tp_end();
    for (int r = s1_beg(); r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
    }
  }

  // ---- Multi-GPU AllReduce on RankCtx::d_ar_buf (n_elems contiguous floats) ----
  // In pp_hybrid mode: stage_id == 0 is single-GPU (0 AllReduce!); stage_id == 1 runs over [s1_beg()..tp_end()).
  // In ep_aux mode: runs strictly over the NVLink TP clique [0..tp_end()), excluding the PCIe MoE aux rank!
  void allreduce_ar_buf(int64_t n_elems, bool force_f32 = false, int stage_id = 1) {
    if (pp_hybrid && stage_id == 0) return;
    const int r_beg = s1_beg();
    const int r_end = tp_end();
    const int sw = s1_world();
    if (sw <= 1 || n_elems <= 0) return;
    prof_begin();
    if (can_use_ll8(n_elems)) {
      if (cur_sync_id >= 256) {
        begin_ll8_pass();
      }
      const int sid = cur_sync_id++;
      ll8_next_slot = (sid + 1) & 3;
      ll8_eager_pending = true;
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_ll8_allreduce(ll8_peers, Rk.s_rank, sw, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                      Rk.d_ar_buf, n_elems, Rk.stream, force_f32 ? 0 : ll8_pack_mode);
      }
      prof_end(prof.allreduce);
      return;
    }
    const bool use_f32 = force_f32 || cfg.exact_mode || cfg.reproducible;
    const int p = ar_parity;
    ar_parity ^= 1;

    if (p2p_all) {
      const bool use_1root = (!p2p_nvlink && sw >= 4);
      kern::PeerPtrs8 peers{};
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (ar_buf_in_use[p]) {
          if (use_1root && r != p2p_root) {
            VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(p2p_root)].ar_done[p], 0));
          } else {
            for (int o = r_beg; o < r_end; ++o) {
              if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_done[p], 0));
            }
          }
        }
        if (use_f32) {
          if (!Rk.d_ar_f32[p]) {
            const size_t max_e = static_cast<size_t>(Rk.buf_rows) * (D_lat + D);
            VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f32[p], max_e * sizeof(float)));
          }
          VX_CK(cudaMemcpyAsync(Rk.d_ar_f32[p], Rk.d_ar_buf, static_cast<size_t>(n_elems) * sizeof(float),
                                cudaMemcpyDeviceToDevice, Rk.stream));
          peers.ptr[Rk.s_rank] = Rk.d_ar_f32[p];
        } else {
          kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[p], n_elems, Rk.stream);
          peers.ptr[Rk.s_rank] = Rk.d_ar_f16[p];
        }
        VX_CK(cudaEventRecord(Rk.ar_ready[p], Rk.stream));
      }
      if (use_1root) {
        RankCtx& Root = ranks[static_cast<size_t>(p2p_root)];
        VX_CK(cudaSetDevice(Root.dev));
        for (int o = r_beg; o < r_end; ++o) {
          if (o != p2p_root) VX_CK(cudaStreamWaitEvent(Root.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
        }
        if (use_f32) {
          kern::launch_m5_p2p_allreduce_f32(peers, Root.s_rank, sw, Root.d_ar_buf, n_elems, Root.stream);
          VX_CK(cudaMemcpyAsync(Root.d_ar_f32[p], Root.d_ar_buf, static_cast<size_t>(n_elems) * sizeof(float),
                                cudaMemcpyDeviceToDevice, Root.stream));
        } else {
          kern::launch_m5_p2p_allreduce_f16_root(peers, sw, Root.d_ar_buf, Root.d_ar_f16[p], n_elems, Root.stream);
        }
        VX_CK(cudaEventRecord(Root.ar_done[p], Root.stream));

        kern::PeerPtrs8 bcast_peer{};
        bcast_peer.ptr[0] = use_f32 ? static_cast<const void*>(Root.d_ar_f32[p])
                                    : static_cast<const void*>(Root.d_ar_f16[p]);
        for (int r = r_beg; r < r_end; ++r) {
          if (r == p2p_root) continue;
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaStreamWaitEvent(Rk.stream, Root.ar_done[p], 0));
          if (use_f32) {
            kern::launch_m5_p2p_allreduce_f32(bcast_peer, 0, 1, Rk.d_ar_buf, n_elems, Rk.stream);
          } else {
            kern::launch_m5_p2p_allreduce_f16(bcast_peer, 0, 1, Rk.d_ar_buf, n_elems, Rk.stream);
          }
          VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
        }
        ar_buf_in_use[p] = true;
        prof_end(prof.allreduce);
        return;
      }

      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int o = r_beg; o < r_end; ++o) {
          if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
        }
        if (use_f32) {
          kern::launch_m5_p2p_allreduce_f32(peers, Rk.s_rank, sw, Rk.d_ar_buf, n_elems, Rk.stream);
        } else {
          kern::launch_m5_p2p_allreduce_f16(peers, Rk.s_rank, sw, Rk.d_ar_buf, n_elems, Rk.stream);
        }
        VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
      }
      ar_buf_in_use[p] = true;
      prof_end(prof.allreduce);
      return;
    }

    // IOMMU-safe Host-pinned AllReduce (PCIe-only / mixed topologies)
    if (host_ar_h2d_inflight) {
      for (int r = r_beg; r < r_end; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].host_ar_h2d_done));
      }
      host_ar_h2d_inflight = false;
    }

    if (!use_f32) {
      const size_t bytes16 = static_cast<size_t>(n_elems) * sizeof(uint16_t);
      uint16_t* bufs16[kMaxWorld] = {};
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[0], n_elems, Rk.stream);
        VX_CK(cudaMemcpyAsync(Rk.h_ar_buf, Rk.d_ar_f16[0], bytes16, cudaMemcpyDeviceToHost, Rk.stream));
        bufs16[Rk.s_rank] = reinterpret_cast<uint16_t*>(Rk.h_ar_buf);
      }
      for (int r = r_beg; r < r_end; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
      m5_host_allreduce_f16(bufs16, sw, n_elems, load_threads);
      host_ar_h2d_inflight = true;
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_ar_f16[0], bufs16[0], bytes16, cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaEventRecord(Rk.host_ar_h2d_done, Rk.stream));
        kern::PeerPtrs8 bp{};
        bp.ptr[0] = Rk.d_ar_f16[0];
        kern::launch_m5_p2p_allreduce_f16(bp, 0, 1, Rk.d_ar_buf, n_elems, Rk.stream);
      }
      prof_end(prof.allreduce);
      return;
    }

    const size_t bytes = static_cast<size_t>(n_elems) * sizeof(float);
    float* bufs32[kMaxWorld] = {};
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.h_ar_buf, Rk.d_ar_buf, bytes, cudaMemcpyDeviceToHost, Rk.stream));
      bufs32[Rk.s_rank] = Rk.h_ar_buf;
    }
    for (int r = r_beg; r < r_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    m5_host_allreduce_f32(bufs32, sw, n_elems, load_threads);
    host_ar_h2d_inflight = true;
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_ar_buf, bufs32[0], bytes, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.host_ar_h2d_done, Rk.stream));
    }
    prof_end(prof.allreduce);
  }

  void gather_embeddings_to_gpus(const std::vector<int32_t>& tokens, int r_beg = 0, int r_end = -1,
                                 bool use_s1_buf = false) {
    if (r_end < 0) r_end = tp_end();
    const bool s1_buf = use_s1_buf && (h_emb_pinned_s1 != nullptr);
    float* emb_host = s1_buf ? h_emb_pinned_s1 : h_emb_pinned;
    // Wait ONLY on ranks that previously read this host buffer!
    const int sync_beg = s1_buf ? s1_beg() : 0;
    const int sync_end = (pp_hybrid && !s1_buf) ? s0_end() : tp_end();
    for (int r = sync_beg; r < sync_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      if (Rk.emb_inflight) {
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaEventSynchronize(Rk.emb_done));
        Rk.emb_inflight = false;
      }
    }
    const int R = static_cast<int>(tokens.size());
    auto work = [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        int32_t tok = tokens[static_cast<size_t>(r)];
        if (tok < 0 || tok >= V) tok = 0;
        const uint8_t* row_p = h_tok_embd + static_cast<size_t>(tok) * static_cast<size_t>(tok_embd_row_bytes);
        float* dst = emb_host + static_cast<size_t>(r) * D;
        if (tok_embd_type == static_cast<uint32_t>(GgmlType::F32)) {
          std::memcpy(dst, row_p, static_cast<size_t>(D) * sizeof(float));
        } else {
          quant::dequant_row(tok_embd_type, row_p, dst, D);
        }
      }
    };
    if (R >= 64 && load_threads > 1) {
      const int nt = std::min(load_threads, R / 32);
      run_parallel_slices(nt, [&](int t, int n) {
        work((t * R) / n, ((t + 1) * R) / n);
      });
    } else {
      work(0, R);
    }
    const size_t bytes = static_cast<size_t>(R) * D * sizeof(float);
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_emb, emb_host, bytes, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.emb_done, Rk.stream));
      Rk.emb_inflight = true;
    }
    emb_inflight = true;
  }

  // ---- Zero-Sync PP Stage 0 -> Stage 1 Handoff (1x PCIe Push + 3x NVLink Fanout!) ----
  // Non-pipelined direct handoff (used by Decode, Verify, MtpChainVerify, and single-chunk Prefill).
  void handoff_s0_to_s1_direct(int R) {
    if (!pp_hybrid || R <= 0) return;
    RankCtx& R0 = ranks[0];
    RankCtx& R1 = ranks[1];
    const int slice_cap = std::max(1, pp_buf_rows);
    for (int row0 = 0; row0 < R; row0 += slice_cap) {
      const int rb = std::min(slice_cap, R - row0);
      const size_t off_f = static_cast<size_t>(row0) * 3ULL * static_cast<size_t>(D);
      const size_t bytes = static_cast<size_t>(rb) * 3ULL * static_cast<size_t>(D) * sizeof(float);
      if (pp_p2p_handoff) {
        VX_CK(cudaSetDevice(R0.dev));
        if (pp_s1_read_inflight[0]) {
          for (int r = 1; r < W; ++r) {
            VX_CK(cudaStreamWaitEvent(R0.stream, ranks[static_cast<size_t>(r)].pp_s1_read_done[0], 0));
          }
        }
        VX_CK(cudaMemcpyPeerAsync(R1.d_pp_streams[0], R1.dev, R0.d_streams + off_f, R0.dev, bytes, R0.stream));
        VX_CK(cudaEventRecord(R0.pp_s1_recv[0], R0.stream));
      } else {
        VX_CK(cudaSetDevice(R0.dev));
        if (pp_s1_read_inflight[0]) {
          VX_CK(cudaStreamWaitEvent(R0.stream, R1.pp_s1_recv[0], 0));
        }
        VX_CK(cudaMemcpyAsync(h_pp_streams[0], R0.d_streams + off_f, bytes, cudaMemcpyDeviceToHost, R0.stream));
        VX_CK(cudaEventRecord(R0.pp_s0_done[0], R0.stream));
        VX_CK(cudaSetDevice(R1.dev));
        VX_CK(cudaStreamWaitEvent(R1.copy_stream, R0.pp_s0_done[0], 0));
        if (pp_s1_read_inflight[0]) {
          for (int r = 1; r < W; ++r) {
            VX_CK(cudaStreamWaitEvent(R1.copy_stream, ranks[static_cast<size_t>(r)].pp_s1_read_done[0], 0));
          }
        }
        VX_CK(cudaMemcpyAsync(R1.d_pp_streams[0], h_pp_streams[0], bytes, cudaMemcpyHostToDevice, R1.copy_stream));
        VX_CK(cudaEventRecord(R1.pp_s1_recv[0], R1.copy_stream));
      }
      cudaEvent_t recv_ev = pp_p2p_handoff ? R0.pp_s1_recv[0] : R1.pp_s1_recv[0];
      for (int r = 1; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaStreamWaitEvent(Rk.stream, recv_ev, 0));
        if (r == 1) {
          VX_CK(cudaMemcpyAsync(R1.d_streams + off_f, R1.d_pp_streams[0], bytes,
                                cudaMemcpyDeviceToDevice, R1.stream));
        } else {
          VX_CK(cudaMemcpyPeerAsync(Rk.d_streams + off_f, Rk.dev, R1.d_pp_streams[0], R1.dev, bytes, Rk.stream));
        }
        VX_CK(cudaEventRecord(Rk.pp_s1_read_done[0], Rk.stream));
      }
      pp_s1_read_inflight[0] = true;
    }
  }

  // Double-buffered pipelined handoff on async copy_stream (overlaps R0 compute[k+1] || PCIe[k] || Stage 1 compute[k-1]!).
  void handoff_s0_to_s1_pipe(int R, int b, bool b_s0_used) {
    RankCtx& R0 = ranks[0];
    RankCtx& R1 = ranks[1];
    const size_t bytes = static_cast<size_t>(R) * 3ULL * static_cast<size_t>(D) * sizeof(float);
    // 1. Copy R0.d_streams -> R0.d_pp_streams[b] (0.02 ms local HBM D2D) so R0.stream immediately moves on to chunk k+1!
    VX_CK(cudaSetDevice(R0.dev));
    if (b_s0_used) {
      VX_CK(cudaStreamWaitEvent(R0.stream, R0.pp_s1_recv[b], 0));
    }
    VX_CK(cudaMemcpyAsync(R0.d_pp_streams[b], R0.d_streams, bytes, cudaMemcpyDeviceToDevice, R0.stream));
    VX_CK(cudaEventRecord(R0.pp_s0_done[b], R0.stream));

    // 2. Async PCIe transfer R0.d_pp_streams[b] -> R1.d_pp_streams[b] on copy_stream!
    if (pp_p2p_handoff) {
      VX_CK(cudaSetDevice(R0.dev));
      VX_CK(cudaStreamWaitEvent(R0.copy_stream, R0.pp_s0_done[b], 0));
      if (pp_s1_read_inflight[b]) {
        for (int r = 1; r < W; ++r) {
          VX_CK(cudaStreamWaitEvent(R0.copy_stream, ranks[static_cast<size_t>(r)].pp_s1_read_done[b], 0));
        }
      }
      VX_CK(cudaMemcpyPeerAsync(R1.d_pp_streams[b], R1.dev, R0.d_pp_streams[b], R0.dev, bytes, R0.copy_stream));
      VX_CK(cudaEventRecord(R0.pp_s1_recv[b], R0.copy_stream));
    } else {
      VX_CK(cudaSetDevice(R0.dev));
      VX_CK(cudaStreamWaitEvent(R0.copy_stream, R0.pp_s0_done[b], 0));
      if (pp_s1_read_inflight[b]) {
        VX_CK(cudaStreamWaitEvent(R0.copy_stream, R1.pp_s1_recv[b], 0));
      }
      VX_CK(cudaMemcpyAsync(h_pp_streams[b], R0.d_pp_streams[b], bytes, cudaMemcpyDeviceToHost, R0.copy_stream));
      VX_CK(cudaEventRecord(R0.pp_s1_recv[b], R0.copy_stream));

      VX_CK(cudaSetDevice(R1.dev));
      VX_CK(cudaStreamWaitEvent(R1.copy_stream, R0.pp_s1_recv[b], 0));
      if (pp_s1_read_inflight[b]) {
        for (int r = 1; r < W; ++r) {
          VX_CK(cudaStreamWaitEvent(R1.copy_stream, ranks[static_cast<size_t>(r)].pp_s1_read_done[b], 0));
        }
      }
      VX_CK(cudaMemcpyAsync(R1.d_pp_streams[b], h_pp_streams[b], bytes, cudaMemcpyHostToDevice, R1.copy_stream));
      VX_CK(cudaEventRecord(R1.pp_s1_recv[b], R1.copy_stream));
    }

    // 3. Stage 1 NVLink fanout R1.d_pp_streams[b] -> Rk.d_streams (r = 1..W-1)
    cudaEvent_t recv_ev = pp_p2p_handoff ? R0.pp_s1_recv[b] : R1.pp_s1_recv[b];
    for (int r = 1; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamWaitEvent(Rk.stream, recv_ev, 0));
      if (r == 1) {
        VX_CK(cudaMemcpyAsync(R1.d_streams, R1.d_pp_streams[b], bytes, cudaMemcpyDeviceToDevice, R1.stream));
      } else {
        VX_CK(cudaMemcpyPeerAsync(Rk.d_streams, Rk.dev, R1.d_pp_streams[b], R1.dev, bytes, Rk.stream));
      }
      VX_CK(cudaEventRecord(Rk.pp_s1_read_done[b], Rk.stream));
    }
    pp_s1_read_inflight[b] = true;
  }

  void ensure_dsa_graph_scratch(RankCtx& Rk) {
    VX_CK(cudaSetDevice(Rk.dev));
    if (!Rk.d_idx_scores_graph) {
      const size_t n = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(cfg.max_context);
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_scores_graph, n * sizeof(float)));
    }
    if (!Rk.d_idx_topk_graph) {
      const size_t n = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(idx_topk);
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_topk_graph, n * sizeof(int32_t)));
    }
  }

  void ensure_dsa_scratch(RankCtx& Rk, int R) {
    const size_t need_scores = static_cast<size_t>(R) * static_cast<size_t>(cfg.max_context);
    const size_t need_idx = static_cast<size_t>(R) * static_cast<size_t>(idx_topk);
    const bool grow_scores = (!Rk.d_idx_scores || Rk.idx_scores_cap < need_scores);
    const bool grow_idx = (!Rk.d_idx_topk || Rk.idx_topk_cap < need_idx);
    if (!grow_scores && !grow_idx) return;
    invalidate_graph_cache();
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    if (grow_scores) {
      free_dev(reinterpret_cast<void*&>(Rk.d_idx_scores));
      Rk.idx_scores_cap = 0;
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_scores, need_scores * sizeof(float)));
      Rk.idx_scores_cap = need_scores;
    }
    if (grow_idx) {
      free_dev(reinterpret_cast<void*&>(Rk.d_idx_topk));
      Rk.idx_topk_cap = 0;
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_topk, need_idx * sizeof(int32_t)));
      Rk.idx_topk_cap = need_idx;
    }
  }

  void ensure_wy_scratch(RankCtx& Rk, int T) {
    const size_t need = kern::m5_gdp_wy_workspace_floats(T, Rk.H_l);
    if (Rk.d_wy_ws && Rk.wy_ws_floats >= need) return;
    invalidate_graph_cache();
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    free_dev(reinterpret_cast<void*&>(Rk.d_wy_ws));
    Rk.wy_ws_floats = 0;
    VX_CK_ALLOC(cudaMalloc(&Rk.d_wy_ws, need * sizeof(float)));
    Rk.wy_ws_floats = need;
  }

  size_t lazy_prefill_scratch_reserve_bytes(const RankCtx& Rk) const {
    if (Rk.is_ep_aux) return 0;
    size_t reserve = 0;
    const int eff_pf_rows = pp_hybrid ? std::min(Rk.buf_rows, pp_buf_rows) : Rk.buf_rows;
    if ((Rk.n_mqa_local > 0 || (Rk.owns_head_and_mtp && mtp_mf)) && cfg.max_context > idx_topk) {
      const size_t max_scores = static_cast<size_t>(eff_pf_rows) * static_cast<size_t>(cfg.max_context);
      if (max_scores > Rk.idx_scores_cap) {
        reserve += (max_scores - Rk.idx_scores_cap) * sizeof(float);
      }
      const size_t max_topk = static_cast<size_t>(eff_pf_rows) * static_cast<size_t>(idx_topk);
      if (max_topk > Rk.idx_topk_cap) {
        reserve += (max_topk - Rk.idx_topk_cap) * sizeof(int32_t);
      }
      if (!Rk.d_idx_scores_graph) {
        reserve += static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(cfg.max_context) * sizeof(float);
      }
      if (!Rk.d_idx_topk_graph) {
        reserve += static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(idx_topk) * sizeof(int32_t);
      }
    }
    if (Rk.n_gdp_local > 0) {
      const size_t max_wy = kern::m5_gdp_wy_workspace_floats(eff_pf_rows, Rk.H_l);
      if (max_wy > Rk.wy_ws_floats) {
        reserve += (max_wy - Rk.wy_ws_floats) * sizeof(float);
      }
    }
    return reserve;
  }

  bool ensure_vtq_f16_scratch(RankCtx& Rk) {
    if (Rk.d_z_rot_f16 && Rk.d_exp_h_rot_f16) return true;
    if (Rk.vtq_f16_tried) return false;
    Rk.vtq_f16_tried = true;
    VX_CK(cudaSetDevice(Rk.dev));
    const size_t z_bytes = static_cast<size_t>(Rk.buf_rows) * static_cast<size_t>(D_lat) * sizeof(__half);
    const size_t h_bytes = static_cast<size_t>(Rk.max_cells_cap) * static_cast<size_t>(exp_ff) * sizeof(__half);
    // Reserve unallocated lazy prefill/DSA/WY scratch so optional FP16 VTQ never starves later sparse chunks.
    const size_t reserve = (128ULL << 20) + lazy_prefill_scratch_reserve_bytes(Rk);
    size_t vfree = 0, vtot = 0;
    if (cudaMemGetInfo(&vfree, &vtot) != cudaSuccess || vfree < z_bytes + h_bytes + reserve) {
      (void)cudaGetLastError();
      return false;
    }
    if (cudaMalloc(&Rk.d_z_rot_f16, z_bytes) != cudaSuccess ||
        cudaMalloc(&Rk.d_exp_h_rot_f16, h_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      free_dev(reinterpret_cast<void*&>(Rk.d_z_rot_f16));
      free_dev(reinterpret_cast<void*&>(Rk.d_exp_h_rot_f16));
      return false;
    }
    return true;
  }

  // ---- Shared Sparse MQA + DSA Block (used by both trunk layers and MTP blk.0!) ----
  void run_mqa_dsa(int R, int max_kv_len, bool is_prefill_single, int pf_slot, int pf_pos0,
                   int n_kv_layers_unused, int kv_l, bool is_mtp, int r_beg = 0, int r_end = -1,
                   int stage_id = 1) {
    (void)n_kv_layers_unused;
    if (r_end < 0) r_end = tp_end();
    const bool need_sparse = (max_kv_len > idx_topk);
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MqaLayerWeights& m = is_mtp ? Rk.mtp.mqa : Rk.layers[static_cast<size_t>(kv_l)].mqa;
      const int eff_kv_l = is_mtp ? 0 : Rk.layers[static_cast<size_t>(kv_l)].mixer_idx;
      const int n_kv_layers = is_mtp ? 1 : Rk.n_mqa_local;
      void* kv_k_pool = is_mtp ? Rk.d_mtp_kv_k : Rk.d_kv_k;
      void* kv_v_pool = is_mtp ? Rk.d_mtp_kv_v : Rk.d_kv_v;
      void* idx_k_pool = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;

      if (prof_on && r == s1_beg()) prof_begin();
      const bool det = det_mode();
      kern::launch_m5_linear(&Rk.cublas, m.attn_q.type, m.attn_q.ptr, Rk.d_x_mix, Rk.d_q_mqa,
                             R, Rk.Q_l * 256, D, D, Rk.Q_l * 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.attn_k.type, m.attn_k.ptr, Rk.d_x_mix, Rk.d_k_mqa,
                             R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.attn_v.type, m.attn_v.ptr, Rk.d_x_mix, Rk.d_v_mqa,
                             R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.idx_k.type, m.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                             R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                                Rk.d_k_idx, R, idx_D, Rk.stream);
      if (prof_on && r == s1_beg()) prof_end(prof.mqa_proj);

      if (prof_on && r == s1_beg()) prof_begin();
      kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                                kv_k_pool, kv_v_pool, idx_k_pool,
                                Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                                kv_is_f32, Rk.stream);

      const int32_t* sparse_ptr = nullptr;
      if (need_sparse) {
        ensure_dsa_scratch(Rk, R);
        kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                                  Rk.d_q_ln, R, D, Rk.stream);
        kern::launch_m5_linear(&Rk.cublas, m.idx_q_b.type, m.idx_q_b.ptr, Rk.d_q_ln, Rk.d_idx_q,
                               R, idx_H * idx_D, D, D, idx_H * idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
        kern::launch_m5_linear(&Rk.cublas, m.idx_proj.type, m.idx_proj.ptr, Rk.d_x_mix, Rk.d_idx_w,
                               R, idx_H, D, D, idx_H, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
        kern::launch_m5_dsa_topk(Rk.d_idx_q, Rk.d_idx_w, idx_k_pool,
                                 Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                                 idx_H, idx_D, idx_topk, kv_is_f32,
                                 Rk.d_idx_scores, Rk.d_idx_topk, Rk.stream,
                                 det, is_prefill_single, max_kv_len);
        sparse_ptr = Rk.d_idx_topk;
      }

      if (is_prefill_single && R > 64 && !det) {
        const size_t kv_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);
        const size_t slot_off = (static_cast<size_t>(pf_slot) * n_kv_layers + eff_kv_l) * cfg.max_context * 256 * kv_eb;
        kern::launch_m5_mqa_prefill(Rk.d_q_mqa,
                                    static_cast<const uint8_t*>(kv_k_pool) + slot_off,
                                    static_cast<const uint8_t*>(kv_v_pool) + slot_off,
                                    sparse_ptr, idx_topk, R, pf_pos0, Rk.Q_l, kv_is_f32,
                                    Rk.d_attn_out, Rk.stream);
      } else {
        kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_k_pool, kv_v_pool,
                                   Rk.d_slot_ids, Rk.d_pos_ids, sparse_ptr, idx_topk,
                                   R, Rk.Q_l, cfg.max_context, n_kv_layers, eff_kv_l,
                                   max_kv_len, kv_is_f32, Rk.d_split_attn, Rk.d_attn_out, Rk.stream,
                                   det ? 1 : 0);
      }
      if (prof_on && r == s1_beg()) prof_end(prof.mqa_attn);

      if (prof_on && r == s1_beg()) prof_begin();
      kern::launch_m5_linear(&Rk.cublas, m.attn_output.type, m.attn_output.ptr, Rk.d_attn_out, Rk.d_ar_buf,
                             R, D, Rk.Q_l * 256, Rk.Q_l * 256, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      if (prof_on && r == s1_beg()) prof_end(prof.mqa_proj);
    }
    allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
  }

  // ---- Single-Rank 100% GPU-Side Resident MoE (ZERO Host Sync, CUDA-Graph Safe!) ----
  void enqueue_resident_moe_routed_chunk(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                         int r0, int rb, bool use_det) {
    const float* x_sc_sub = Rk.d_x_sc + static_cast<size_t>(r0) * D;
    float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;

    if (prof_on && r == s1_beg()) prof_begin();
    kern::launch_m5_linear(&Rk.cublas, m.gate_inp.type, m.gate_inp.ptr, x_sc_sub, Rk.d_router_logits,
                           rb, E, D, D, E, false, cfg.exact_mode, use_det, nullptr, Rk.stream);
    kern::launch_m5_router_topk_bucket_resident(
        Rk.d_router_logits, m.exp_bias, rb, E, K_top,
        bias_in_logits, weights_norm, routed_scale,
        m.e0, m.E_l, D_lat,
        m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
        Rk.d_top_ids, Rk.d_top_w,
        Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
        Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, ar_sub, Rk.stream);
    if (prof_on && r == s1_beg()) prof_end(prof.moe_route);

    if (prof_on && r == s1_beg()) prof_begin();
    kern::launch_m5_linear(&Rk.cublas, m.routed_down.type, m.routed_down.ptr, x_sc_sub, Rk.d_z_in,
                           rb, D_lat, D, D, D_lat, false, cfg.exact_mode, use_det, Rk.d_q8_x, Rk.stream);
    const int ng_max = std::min(rb * K_top, m.E_l);
    const int cells_max = rb * K_top;
    const bool use_pf_f16 = !use_det && vtq_prefill_f16 && (rb >= 64) && ensure_vtq_f16_scratch(Rk);
    if (use_pf_f16) {
      kern::launch_m5_moe_vtq_rot_f16(Rk.d_z_in, Rk.d_z_rot_f16, rb, D_lat, false, 0.0f, Rk.stream);
      kern::launch_m5_moe_vtq_up_f16(m.vtype_up, ng_max, D_lat, exp_ff,
                                     Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                     Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts);
      kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, cells_max, exp_ff, true, clamp_c,
                                      Rk.stream, Rk.d_exp_counts);
      kern::launch_m5_moe_vtq_down_f16(m.vtype_down, ng_max, exp_ff, D_lat, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_h_rot_f16, ar_sub, Rk.stream, Rk.d_exp_counts);
    } else {
      const void* z_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_vtq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, rb, D_lat, false, 0.0f, Rk.stream);
        z_act = Rk.d_z_rot_f32;
      } else {
        kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, rb, D_lat, Rk.stream);
        z_act = Rk.d_z_xq;
      }

      // In reproducible mode (use_det && !exact_mode), always use m5_vtq_decode_kernel<KS=1>
      // (direct_dot for all nc, AtomicOut=false) so per-cell accumulation never switches between
      // dp4a (nc <= 2) and HMMA (nc >= 3) when batch size changes!
      const bool decode_fast = use_det || (rb < vtq_grouped_min_r);
      kern::launch_m5_moe_vtq_up(m.vtype_up, ng_max, D_lat, exp_ff, cfg.exact_mode,
                                 Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                 z_act, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast);
      const void* h_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, cells_max, exp_ff, true, clamp_c,
                                        Rk.stream, Rk.d_exp_counts);
        h_act = Rk.d_exp_h_rot;
      } else {
        kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, exp_ff, clamp_c,
                                                Rk.stream, Rk.d_exp_counts);
        h_act = Rk.d_exp_hq;
      }
      if (use_det) {
        kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, false,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast);
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                         ar_sub, Rk.stream, Rk.d_exp_counts);
      } else {
        kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, true,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, ar_sub, Rk.stream, Rk.d_exp_counts, decode_fast);
      }
    }
    if (prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
  }

  void enqueue_resident_moe_vtq_body(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                     int r0, int rb, bool use_det, bool use_pf_f16) {
    float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;
    const int ng_max = std::min(rb * K_top, m.E_l);
    const int cells_max = rb * K_top;
    if (use_pf_f16) {
      kern::launch_m5_moe_vtq_up_f16(m.vtype_up, ng_max, D_lat, exp_ff,
                                     Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                     Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts);
      kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, cells_max, exp_ff, true, clamp_c,
                                      Rk.stream, Rk.d_exp_counts);
      kern::launch_m5_moe_vtq_down_f16(m.vtype_down, ng_max, exp_ff, D_lat, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_h_rot_f16, ar_sub, Rk.stream, Rk.d_exp_counts);
    } else {
      const void* z_act = cfg.exact_mode ? static_cast<const void*>(Rk.d_z_rot_f32)
                                         : static_cast<const void*>(Rk.d_z_xq);
      const bool decode_fast = use_det || (rb < vtq_grouped_min_r);
      kern::launch_m5_moe_vtq_up(m.vtype_up, ng_max, D_lat, exp_ff, cfg.exact_mode,
                                 Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                 z_act, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast);
      const void* h_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, cells_max, exp_ff, true, clamp_c,
                                        Rk.stream, Rk.d_exp_counts);
        h_act = Rk.d_exp_h_rot;
      } else {
        kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, exp_ff, clamp_c,
                                                Rk.stream, Rk.d_exp_counts);
        h_act = Rk.d_exp_hq;
      }
      if (use_det) {
        kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, false,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast);
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                         ar_sub, Rk.stream, Rk.d_exp_counts);
      } else {
        kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, true,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, ar_sub, Rk.stream, Rk.d_exp_counts, decode_fast);
      }
    }
    (void)r;
  }

  void enqueue_resident_moe_rank(int r, int R, int layer_idx, bool is_mtp, bool use_ll8, int& sync_id,
                                 int ep_sid = -1) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const bool det_reduce = cfg.exact_mode || cfg.reproducible;
    const bool use_ep_aux_ring = (ep_aux && !is_mtp && use_ll8 && ep_sid >= 0);

    if (use_ep_aux_ring) {
      // Overlap-first order for Asymmetric TP4-NVLink + EP5-Asym (CUDA Graph):
      // 1) Router + routed_down + quant_act FIRST, immediately waking PCIe aux GPU via 7.5 KB Direct-PUSH!
      // 2) Run Shared Expert + local 100-expert VTQ while PCIe aux executes its 112-expert shard in parallel!
      // 3) Fold PCIe aux exact FP32 z_out (0 us wait!) -> 4x NVLink LL128_BF16 AllReduce!
      static_assert(sizeof(kern::VtqAct128) == 36 * sizeof(uint32_t), "VtqAct128 u32 stride mismatch");
      kern::launch_m5_linear(&Rk.cublas, m.gate_inp.type, m.gate_inp.ptr, Rk.d_x_sc, Rk.d_router_logits,
                             R, E, D, D, E, false, cfg.exact_mode, det_reduce, nullptr, Rk.stream);
      kern::launch_m5_router_topk_bucket_resident(
          Rk.d_router_logits, m.exp_bias, R, E, K_top,
          bias_in_logits, weights_norm, routed_scale,
          m.e0, m.E_l, D_lat,
          m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
          Rk.d_top_ids, Rk.d_top_w,
          Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
          Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.d_ar_buf, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.routed_down.type, m.routed_down.ptr, Rk.d_x_sc, Rk.d_z_in,
                             R, D_lat, D, D, D_lat, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
      if (Rk.owns_ep_aux_peers) {
        for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
          const RankCtx& RA = ranks[static_cast<size_t>(ar)];
          if (RA.ep_owner_rank != r) continue;
          kern::launch_m5_ep_aux_push_in(RA.d_ep_in_ring_tx,
                                         Rk.d_ep_epoch, ep_sid, ep_in_stride,
                                         Rk.d_top_ids, Rk.d_top_w, Rk.d_z_xq,
                                         R * K_top, R * (D_lat >> 7) * 36, Rk.stream);
        }
      }
      // Shared Expert (hidden completely behind PCIe aux MoE!)
      kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                             R, Rk.SF_l, D, D, Rk.SF_l, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                             R, D, Rk.SF_l, Rk.SF_l, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
      // Local routed VTQ experts (also overlapped with PCIe aux MoE!)
      enqueue_resident_moe_vtq_body(Rk, m, r, 0, R, det_reduce, false);
      if (Rk.owns_ep_aux_peers) {
        for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
          const RankCtx& RA = ranks[static_cast<size_t>(ar)];
          if (RA.ep_owner_rank != r) continue;
          kern::launch_m5_ep_aux_recv_add(RA.d_ep_out_ring, RA.ep_aux_ring_is_host,
                                          Rk.d_ep_epoch, ep_sid, ep_out_stride,
                                          Rk.d_ar_buf, R * D_lat, /*pack_bf16=*/false, Rk.stream);
        }
      }
    } else {
      // 1. Shared Expert (writes directly to d_ar_buf + R * D_lat)
      if (prof_on && r == s1_beg()) prof_begin();
      kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                             R, Rk.SF_l, D, D, Rk.SF_l, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                             R, D, Rk.SF_l, Rk.SF_l, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
      if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);

      // 2. Routed Experts: slice cleanly whenever R * K_top exceeds scratch capacity (fixes chunk=2048 host-sync!)
      //    and keep <= 64-row sub-batches in reproducible/exact mode (P1-09)!
      if (det_reduce && (R > 64 || R * K_top > Rk.det_cells_cap)) {
        const int row_step = std::max(1, std::min(64, Rk.det_cells_cap / K_top));
        for (int r0 = 0; r0 < R; r0 += row_step) {
          const int rb = std::min(row_step, R - r0);
          enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, true);
        }
      } else if (!det_reduce && R * K_top > Rk.max_cells_cap) {
        const int row_step = std::max(1, Rk.max_cells_cap / K_top);
        for (int r0 = 0; r0 < R; r0 += row_step) {
          const int rb = std::min(row_step, R - r0);
          enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, false);
        }
      } else {
        enqueue_resident_moe_routed_chunk(Rk, m, r, 0, R, det_reduce);
      }
    }

    // 3. Combined AllReduce of [z_out_partial (R*768) | u_shared_partial (R*3072)] + routed_norm + routed_up (if inline!)
    if (use_ll8) {
      if (Rk.s_world > 1) {
        if (sync_id >= 256) {
          kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
          sync_id = 0;
        }
        const int sid = sync_id++;
        kern::launch_m5_ll8_allreduce(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                      Rk.d_ar_buf, static_cast<int64_t>(R) * (D_lat + D), Rk.stream, ll8_pack_mode);
      }
      kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.routed_up.type, m.routed_up.ptr, Rk.d_z_norm, Rk.d_u_routed,
                             R, D, D_lat, D_lat, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
    }
  }

  // ---- Shared Latent Shortcut MoE (used by both trunk MoE layers and MTP blk.0!) ----
  // Produces d_u_routed [R, D] and u_shared at d_ar_buf + R * D_lat [R, D] on all ranks in [r_beg, r_end).
  void run_latent_moe(int R, int layer_idx, bool is_mtp, int r_beg = 0, int r_end = -1, int stage_id = 1) {
    if (r_end < 0) r_end = tp_end();
    const bool det_reduce = cfg.exact_mode || cfg.reproducible;
    const bool use_ep_aux = (ep_aux && !is_mtp);
    // Fast Path: 100% GPU-side resident MoE (ZERO host sync, ZERO heap allocs, ZERO H2D copies!)
    bool layer_all_res = true;
    for (int r = r_beg; r < r_end; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const bool fits_cells = det_reduce ? (K_top <= Rk.det_cells_cap) : (K_top <= Rk.max_cells_cap);
      if (m.n_res < m.E_l || !fits_cells) {
        layer_all_res = false;
        break;
      }
    }
    if (layer_all_res && use_ep_aux) {
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        const RankCtx& RA = ranks[static_cast<size_t>(ar)];
        const MoeLayerWeights& m_aux = RA.layers[static_cast<size_t>(layer_idx)].moe;
        const bool fits_aux = det_reduce ? (K_top <= RA.det_cells_cap) : (K_top <= RA.max_cells_cap);
        if (m_aux.n_res < m_aux.E_l || !fits_aux) {
          layer_all_res = false;
          break;
        }
      }
    }
    if (layer_all_res) {
      st.expert_cells += static_cast<uint64_t>(R) * K_top;
      if (use_ep_aux) {
        // Async Parallel Prefill / Exact / Reproducible Path for Asymmetric TP(N)-NVLink + EP(N+K)-Asym:
        // Each NVLink owner rank (e.g. R0->Aux0, R1->Aux1 on 4+2) computes router + routed_down + z_act FIRST,
        // dispatches async P2P/pinned copy in parallel on its copy_stream, and overlaps all K PCIe aux GPUs
        // 100% behind Nx NVLink Shared+Local MoE!
        int min_det_cap = 64 * K_top;
        int min_max_cap = std::numeric_limits<int>::max();
        bool all_aux_p2p = true;
        for (int r = r_beg; r < r_end; ++r) {
          min_det_cap = std::min(min_det_cap, ranks[static_cast<size_t>(r)].det_cells_cap);
          min_max_cap = std::min(min_max_cap, ranks[static_cast<size_t>(r)].max_cells_cap);
        }
        for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
          const RankCtx& RA = ranks[static_cast<size_t>(ar)];
          min_det_cap = std::min(min_det_cap, RA.det_cells_cap);
          min_max_cap = std::min(min_max_cap, RA.max_cells_cap);
          if (!RA.ep_aux_p2p) all_aux_p2p = false;
        }
        const int row_step = det_reduce ? std::max(1, min_det_cap / K_top) : std::max(1, min_max_cap / K_top);
        for (int r0 = 0; r0 < R; r0 += row_step) {
          const int rb = std::min(row_step, R - r0);
          bool aux_pf_f16 = !det_reduce && vtq_prefill_f16 && (rb >= 64);
          if (aux_pf_f16) {
            for (int r = r_beg; r < r_end && aux_pf_f16; ++r) {
              if (ranks[static_cast<size_t>(r)].owns_ep_aux_peers) {
                aux_pf_f16 = ensure_vtq_f16_scratch(ranks[static_cast<size_t>(r)]);
              }
            }
            for (int ar = ep_aux_beg(); ar < ep_aux_end() && aux_pf_f16; ++ar) {
              aux_pf_f16 = ensure_vtq_f16_scratch(ranks[static_cast<size_t>(ar)]);
            }
          }
          const bool aux_out_f16 = !det_reduce && (rb >= 64);
          const bool use_2slice_pipe = (all_aux_p2p && aux_pf_f16 && aux_out_f16 && rb >= 256);

          if (use_2slice_pipe) {
            // 2-Slice Async P2P Prefill Pipeline across all K PCIe aux GPUs in parallel!
            const int half = std::max(64, (rb / 2) & ~31);
            const int rem = rb - half;
            const size_t ids0_b = static_cast<size_t>(half) * K_top * sizeof(int32_t);
            const size_t w0_b = static_cast<size_t>(half) * K_top * sizeof(float);
            const size_t z0_b = static_cast<size_t>(half) * static_cast<size_t>(D_lat) * sizeof(__half);
            const size_t ids1_b = static_cast<size_t>(rem) * K_top * sizeof(int32_t);
            const size_t w1_b = static_cast<size_t>(rem) * K_top * sizeof(float);
            const size_t z1_b = static_cast<size_t>(rem) * static_cast<size_t>(D_lat) * sizeof(__half);

            // Slice 0 on all NVLink owner ranks -> immediate parallel P2P kick to all K aux GPUs!
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& RO = ranks[static_cast<size_t>(r)];
              if (!RO.owns_ep_aux_peers) continue;
              const MoeLayerWeights& m_o = RO.layers[static_cast<size_t>(layer_idx)].moe;
              const float* x_sc_sub = RO.d_x_sc + static_cast<size_t>(r0) * D;
              VX_CK(cudaSetDevice(RO.dev));
              if (prof_on && r == s1_beg()) prof_begin();
              kern::launch_m5_linear(&RO.cublas, m_o.gate_inp.type, m_o.gate_inp.ptr, x_sc_sub, RO.d_router_logits,
                                     half, E, D, D, E, false, false, false, nullptr, RO.stream);
              kern::launch_m5_router_topk(RO.d_router_logits, m_o.exp_bias, half, E, K_top,
                                          bias_in_logits, weights_norm, routed_scale,
                                          RO.d_top_ids, RO.d_top_w, RO.stream);
              kern::launch_m5_linear(&RO.cublas, m_o.routed_down.type, m_o.routed_down.ptr, x_sc_sub, RO.d_z_in,
                                     half, D_lat, D, D, D_lat, false, false, false, RO.d_q8_x, RO.stream);
              kern::launch_m5_moe_vtq_rot_f16(RO.d_z_in, RO.d_z_rot_f16, half, D_lat, false, 0.0f, RO.stream);
              VX_CK(cudaEventRecord(RO.router_ready, RO.stream));
              VX_CK(cudaStreamWaitEvent(RO.copy_stream, RO.router_ready, 0));
              for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
                RankCtx& RA = ranks[static_cast<size_t>(ar)];
                if (RA.ep_owner_rank != r) continue;
                VX_CK(cudaMemcpyPeerAsync(RA.d_top_ids, RA.dev, RO.d_top_ids, RO.dev, ids0_b, RO.copy_stream));
                VX_CK(cudaMemcpyPeerAsync(RA.d_top_w, RA.dev, RO.d_top_w, RO.dev, w0_b, RO.copy_stream));
                VX_CK(cudaMemcpyPeerAsync(RA.d_z_rot_f16, RA.dev, RO.d_z_rot_f16, RO.dev, z0_b, RO.copy_stream));
                VX_CK(cudaEventRecord(RA.ep_owner_in_done, RO.copy_stream));
              }
            }

            // Slice 1 on all NVLink owner ranks (overlapped with Slice 0 P2P!)
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& RO = ranks[static_cast<size_t>(r)];
              if (!RO.owns_ep_aux_peers) continue;
              const MoeLayerWeights& m_o = RO.layers[static_cast<size_t>(layer_idx)].moe;
              const float* x_sc_s1 = RO.d_x_sc + static_cast<size_t>(r0 + half) * D;
              VX_CK(cudaSetDevice(RO.dev));
              kern::launch_m5_linear(&RO.cublas, m_o.gate_inp.type, m_o.gate_inp.ptr, x_sc_s1, RO.d_router_logits,
                                     rem, E, D, D, E, false, false, false, nullptr, RO.stream);
              kern::launch_m5_router_topk(RO.d_router_logits, m_o.exp_bias, rem, E, K_top,
                                          bias_in_logits, weights_norm, routed_scale,
                                          RO.d_top_ids + static_cast<size_t>(half) * K_top,
                                          RO.d_top_w + static_cast<size_t>(half) * K_top, RO.stream);
              kern::launch_m5_linear(&RO.cublas, m_o.routed_down.type, m_o.routed_down.ptr, x_sc_s1, RO.d_z_in,
                                     rem, D_lat, D, D, D_lat, false, false, false, RO.d_q8_x, RO.stream);
              kern::launch_m5_moe_vtq_rot_f16(RO.d_z_in, RO.d_z_rot_f16 + static_cast<size_t>(half) * D_lat,
                                              rem, D_lat, false, 0.0f, RO.stream);
              VX_CK(cudaEventRecord(RO.ep_in_ready2, RO.stream));
              if (prof_on && r == s1_beg()) prof_end(prof.moe_route);
              VX_CK(cudaStreamWaitEvent(RO.copy_stream, RO.ep_in_ready2, 0));
              for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
                RankCtx& RA = ranks[static_cast<size_t>(ar)];
                if (RA.ep_owner_rank != r) continue;
                VX_CK(cudaMemcpyPeerAsync(RA.d_top_ids + static_cast<size_t>(half) * K_top, RA.dev,
                                          RO.d_top_ids + static_cast<size_t>(half) * K_top, RO.dev, ids1_b, RO.copy_stream));
                VX_CK(cudaMemcpyPeerAsync(RA.d_top_w + static_cast<size_t>(half) * K_top, RA.dev,
                                          RO.d_top_w + static_cast<size_t>(half) * K_top, RO.dev, w1_b, RO.copy_stream));
                VX_CK(cudaMemcpyPeerAsync(RA.d_z_rot_f16 + static_cast<size_t>(half) * D_lat, RA.dev,
                                          RO.d_z_rot_f16 + static_cast<size_t>(half) * D_lat, RO.dev, z1_b, RO.copy_stream));
                VX_CK(cudaEventRecord(RA.ep_owner_in_done2, RO.copy_stream));
              }
            }

            // Launch Slice 0 + Slice 1 on ALL K PCIe aux GPUs in parallel!
            for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
              RankCtx& RA = ranks[static_cast<size_t>(ar)];
              RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
              const MoeLayerWeights& m_aux = RA.layers[static_cast<size_t>(layer_idx)].moe;
              VX_CK(cudaSetDevice(RA.dev));
              VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_owner_in_done, 0));
              VX_CK(cudaMemsetAsync(RA.d_ar_buf, 0, static_cast<size_t>(half) * static_cast<size_t>(D_lat) * sizeof(float), RA.stream));
              kern::launch_m5_moe_bucket_resident(
                  RA.d_top_ids, RA.d_top_w, half, K_top, m_aux.e0, m_aux.E_l,
                  m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
                  RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
                  RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream);
              {
                const int ng0 = std::min(half * K_top, m_aux.E_l);
                kern::launch_m5_moe_vtq_up_f16(m_aux.vtype_up, ng0, D_lat, exp_ff,
                                               RA.d_exp_ptrs_up, RA.d_exp_starts, RA.d_exp_cell_row,
                                               RA.d_z_rot_f16, RA.d_exp_h, RA.stream, RA.d_exp_counts);
                kern::launch_m5_moe_vtq_rot_f16(RA.d_exp_h, RA.d_exp_h_rot_f16, half * K_top, exp_ff, true, clamp_c,
                                                RA.stream, RA.d_exp_counts);
                kern::launch_m5_moe_vtq_down_f16(m_aux.vtype_down, ng0, exp_ff, D_lat, true,
                                                 RA.d_exp_ptrs_down, RA.d_exp_starts, RA.d_exp_cell_row, RA.d_exp_cell_w,
                                                 RA.d_exp_h_rot_f16, RA.d_ar_buf, RA.stream, RA.d_exp_counts);
              }
              kern::launch_m5_f32_to_f16(RA.d_ar_buf, RA.d_ar_f16[0], static_cast<int64_t>(half) * D_lat, RA.stream);
              VX_CK(cudaEventRecord(RA.compute_done, RA.stream));
              VX_CK(cudaStreamWaitEvent(RA.copy_stream, RA.compute_done, 0));
              VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f16, RO.dev, RA.d_ar_f16[0], RA.dev, z0_b, RA.copy_stream));
              VX_CK(cudaEventRecord(RA.ep_out_done, RA.copy_stream));

              VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_owner_in_done2, 0));
              VX_CK(cudaMemsetAsync(RA.d_ar_buf + static_cast<size_t>(half) * D_lat, 0,
                                    static_cast<size_t>(rem) * static_cast<size_t>(D_lat) * sizeof(float), RA.stream));
              kern::launch_m5_moe_bucket_resident(
                  RA.d_top_ids + static_cast<size_t>(half) * K_top,
                  RA.d_top_w + static_cast<size_t>(half) * K_top, rem, K_top, m_aux.e0, m_aux.E_l,
                  m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
                  RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
                  RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream);
              {
                const int ng1 = std::min(rem * K_top, m_aux.E_l);
                kern::launch_m5_moe_vtq_up_f16(m_aux.vtype_up, ng1, D_lat, exp_ff,
                                               RA.d_exp_ptrs_up, RA.d_exp_starts, RA.d_exp_cell_row,
                                               RA.d_z_rot_f16 + static_cast<size_t>(half) * D_lat,
                                               RA.d_exp_h, RA.stream, RA.d_exp_counts);
                kern::launch_m5_moe_vtq_rot_f16(RA.d_exp_h, RA.d_exp_h_rot_f16, rem * K_top, exp_ff, true, clamp_c,
                                                RA.stream, RA.d_exp_counts);
                kern::launch_m5_moe_vtq_down_f16(m_aux.vtype_down, ng1, exp_ff, D_lat, true,
                                                 RA.d_exp_ptrs_down, RA.d_exp_starts, RA.d_exp_cell_row, RA.d_exp_cell_w,
                                                 RA.d_exp_h_rot_f16, RA.d_ar_buf + static_cast<size_t>(half) * D_lat,
                                                 RA.stream, RA.d_exp_counts);
              }
              kern::launch_m5_f32_to_f16(RA.d_ar_buf + static_cast<size_t>(half) * D_lat,
                                         RA.d_ar_f16[0] + static_cast<size_t>(half) * D_lat,
                                         static_cast<int64_t>(rem) * D_lat, RA.stream);
              VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f16 + static_cast<size_t>(half) * D_lat, RO.dev,
                                        RA.d_ar_f16[0] + static_cast<size_t>(half) * D_lat, RA.dev, z1_b, RA.stream));
              VX_CK(cudaEventRecord(RA.ep_out_done2, RA.stream));
            }

            // Phase C: Shared Expert + full-batch local VTQ on NVLink clique (100% overlapped with all K aux GPUs!)
            if (r0 == 0) {
              for (int r = r_beg; r < r_end; ++r) {
                RankCtx& Rk = ranks[static_cast<size_t>(r)];
                VX_CK(cudaSetDevice(Rk.dev));
                const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
                if (prof_on && r == s1_beg()) prof_begin();
                kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                                       R, Rk.SF_l, D, D, Rk.SF_l, false, false, false, Rk.d_q8_x, Rk.stream);
                kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
                kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h,
                                       Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                                       R, D, Rk.SF_l, Rk.SF_l, D, false, false, false, Rk.d_q8_x, Rk.stream);
                if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);
              }
            }
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
              if (Rk.owns_ep_aux_peers) {
                float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;
                if (prof_on && r == s1_beg()) prof_begin();
                VX_CK(cudaMemsetAsync(ar_sub, 0, static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float), Rk.stream));
                kern::launch_m5_moe_bucket_resident(
                    Rk.d_top_ids, Rk.d_top_w, rb, K_top, m.e0, m.E_l,
                    m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
                    Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                    Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.stream);
                enqueue_resident_moe_vtq_body(Rk, m, r, r0, rb, false, true);
                if (prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
              } else {
                enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, false);
              }
            }
            // Phase D: Fold each aux GPU's return into its owning NVLink rank's d_ar_buf in parallel!
            for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
              RankCtx& RA = ranks[static_cast<size_t>(ar)];
              RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
              float* ar_sub = RO.d_ar_buf + static_cast<size_t>(r0) * D_lat;
              VX_CK(cudaSetDevice(RO.dev));
              VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_out_done, 0));
              VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_out_done2, 0));
              kern::launch_m5_add_f16_inplace(ar_sub, RA.d_ep_out_f16, static_cast<int64_t>(rb) * D_lat, RO.stream);
            }
            continue;
          }

          // Phase A: All NVLink owner ranks compute router + topk_bucket + routed_down + z_act FIRST
          // and kick async P2P/host-staged transfers to their owned PCIe aux GPUs!
          const size_t ids_b = static_cast<size_t>(rb) * K_top * sizeof(int32_t);
          const size_t w_b = static_cast<size_t>(rb) * K_top * sizeof(float);
          const size_t z_b = aux_pf_f16
                                 ? (static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(__half))
                                 : (cfg.exact_mode
                                        ? (static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float))
                                        : (static_cast<size_t>(rb) * static_cast<size_t>(D_lat >> 7) * sizeof(kern::VtqAct128)));
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& RO = ranks[static_cast<size_t>(r)];
            if (!RO.owns_ep_aux_peers) continue;
            const MoeLayerWeights& m_o = RO.layers[static_cast<size_t>(layer_idx)].moe;
            const float* x_sc_sub = RO.d_x_sc + static_cast<size_t>(r0) * D;
            float* ar_sub = RO.d_ar_buf + static_cast<size_t>(r0) * D_lat;
            VX_CK(cudaSetDevice(RO.dev));
            if (prof_on && r == s1_beg()) prof_begin();
            kern::launch_m5_linear(&RO.cublas, m_o.gate_inp.type, m_o.gate_inp.ptr, x_sc_sub, RO.d_router_logits,
                                   rb, E, D, D, E, false, cfg.exact_mode, det_reduce, nullptr, RO.stream);
            kern::launch_m5_router_topk_bucket_resident(
                RO.d_router_logits, m_o.exp_bias, rb, E, K_top,
                bias_in_logits, weights_norm, routed_scale,
                m_o.e0, m_o.E_l, D_lat,
                m_o.d_up_slab, m_o.up_exp_bytes, m_o.d_down_slab, m_o.down_exp_bytes,
                RO.d_top_ids, RO.d_top_w,
                RO.d_exp_ptrs_up, RO.d_exp_ptrs_down, RO.d_exp_starts,
                RO.d_exp_cell_row, RO.d_exp_cell_w, RO.d_exp_counts, ar_sub, RO.stream);
            if (prof_on && r == s1_beg()) prof_end(prof.moe_route);
            kern::launch_m5_linear(&RO.cublas, m_o.routed_down.type, m_o.routed_down.ptr, x_sc_sub, RO.d_z_in,
                                   rb, D_lat, D, D, D_lat, false, cfg.exact_mode, det_reduce, RO.d_q8_x, RO.stream);
            if (aux_pf_f16) {
              kern::launch_m5_moe_vtq_rot_f16(RO.d_z_in, RO.d_z_rot_f16, rb, D_lat, false, 0.0f, RO.stream);
            } else if (cfg.exact_mode) {
              kern::launch_m5_moe_vtq_rot_f32(RO.d_z_in, RO.d_z_rot_f32, rb, D_lat, false, 0.0f, RO.stream);
            } else {
              kern::launch_m5_moe_vtq_quant_act(RO.d_z_in, RO.d_z_xq, rb, D_lat, RO.stream);
            }
            VX_CK(cudaEventRecord(RO.router_ready, RO.stream));
            const void* src_z = aux_pf_f16 ? static_cast<const void*>(RO.d_z_rot_f16)
                                           : (cfg.exact_mode ? static_cast<const void*>(RO.d_z_rot_f32)
                                                             : static_cast<const void*>(RO.d_z_xq));
            VX_CK(cudaStreamWaitEvent(RO.copy_stream, RO.router_ready, 0));
            for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
              RankCtx& RA = ranks[static_cast<size_t>(ar)];
              if (RA.ep_owner_rank != r) continue;
              void* dst_z = aux_pf_f16 ? static_cast<void*>(RA.d_z_rot_f16)
                                       : (cfg.exact_mode ? static_cast<void*>(RA.d_z_rot_f32)
                                                         : static_cast<void*>(RA.d_z_xq));
              VX_CK(cudaSetDevice(RO.dev));
              if (RA.ep_aux_p2p) {
                VX_CK(cudaMemcpyPeerAsync(RA.d_top_ids, RA.dev, RO.d_top_ids, RO.dev, ids_b, RO.copy_stream));
                VX_CK(cudaMemcpyPeerAsync(RA.d_top_w, RA.dev, RO.d_top_w, RO.dev, w_b, RO.copy_stream));
                VX_CK(cudaMemcpyPeerAsync(dst_z, RA.dev, src_z, RO.dev, z_b, RO.copy_stream));
                VX_CK(cudaEventRecord(RA.ep_owner_in_done, RO.copy_stream));
              } else {
                VX_CK(cudaMemcpyAsync(RA.h_ep_top_ids, RO.d_top_ids, ids_b, cudaMemcpyDeviceToHost, RO.copy_stream));
                VX_CK(cudaMemcpyAsync(RA.h_ep_top_w, RO.d_top_w, w_b, cudaMemcpyDeviceToHost, RO.copy_stream));
                VX_CK(cudaMemcpyAsync(RA.h_ep_z_in, src_z, z_b, cudaMemcpyDeviceToHost, RO.copy_stream));
                VX_CK(cudaEventRecord(RA.ep_owner_in_done, RO.copy_stream));
                VX_CK(cudaSetDevice(RA.dev));
                VX_CK(cudaStreamWaitEvent(RA.copy_stream, RA.ep_owner_in_done, 0));
                VX_CK(cudaMemcpyAsync(RA.d_top_ids, RA.h_ep_top_ids, ids_b, cudaMemcpyHostToDevice, RA.copy_stream));
                VX_CK(cudaMemcpyAsync(RA.d_top_w, RA.h_ep_top_w, w_b, cudaMemcpyHostToDevice, RA.copy_stream));
                VX_CK(cudaMemcpyAsync(dst_z, RA.h_ep_z_in, z_b, cudaMemcpyHostToDevice, RA.copy_stream));
                VX_CK(cudaEventRecord(RA.ep_in_done, RA.copy_stream));
              }
            }
          }

          // Phase B: Launch MoE compute + async return on all K PCIe aux GPUs in parallel!
          for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
            RankCtx& RA = ranks[static_cast<size_t>(ar)];
            RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
            const MoeLayerWeights& m_aux = RA.layers[static_cast<size_t>(layer_idx)].moe;
            VX_CK(cudaSetDevice(RA.dev));
            VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_aux_p2p ? RA.ep_owner_in_done : RA.ep_in_done, 0));
            VX_CK(cudaMemsetAsync(RA.d_ar_buf, 0, static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float), RA.stream));
            kern::launch_m5_moe_bucket_resident(
                RA.d_top_ids, RA.d_top_w, rb, K_top, m_aux.e0, m_aux.E_l,
                m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
                RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
                RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream);
            enqueue_resident_moe_vtq_body(RA, m_aux, ar, 0, rb, det_reduce, aux_pf_f16);
            if (aux_out_f16) {
              const size_t out_b = static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(__half);
              kern::launch_m5_f32_to_f16(RA.d_ar_buf, RA.d_ar_f16[0], static_cast<int64_t>(rb) * D_lat, RA.stream);
              if (RA.ep_aux_p2p) {
                VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f16, RO.dev, RA.d_ar_f16[0], RA.dev, out_b, RA.stream));
                VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
              } else {
                VX_CK(cudaMemcpyAsync(RA.h_ep_z_out, RA.d_ar_f16[0], out_b, cudaMemcpyDeviceToHost, RA.stream));
                VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
                VX_CK(cudaSetDevice(RO.dev));
                VX_CK(cudaStreamWaitEvent(RO.copy_stream, RA.ep_out_done, 0));
                VX_CK(cudaMemcpyAsync(RA.d_ep_out_f16, RA.h_ep_z_out, out_b, cudaMemcpyHostToDevice, RO.copy_stream));
                VX_CK(cudaEventRecord(RA.ep_owner_out_done, RO.copy_stream));
              }
            } else {
              const size_t out_b = static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float);
              if (RA.ep_aux_p2p) {
                VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f32, RO.dev, RA.d_ar_buf, RA.dev, out_b, RA.stream));
                VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
              } else {
                VX_CK(cudaMemcpyAsync(RA.h_ep_z_out, RA.d_ar_buf, out_b, cudaMemcpyDeviceToHost, RA.stream));
                VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
                VX_CK(cudaSetDevice(RO.dev));
                VX_CK(cudaStreamWaitEvent(RO.copy_stream, RA.ep_out_done, 0));
                VX_CK(cudaMemcpyAsync(RA.d_ep_out_f32, RA.h_ep_z_out, out_b, cudaMemcpyHostToDevice, RO.copy_stream));
                VX_CK(cudaEventRecord(RA.ep_owner_out_done, RO.copy_stream));
              }
            }
          }

          // Phase C: In parallel with aux GPUs, execute Shared Expert (on r0 == 0) + local routed experts on NVLink clique!
          if (r0 == 0) {
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
              if (prof_on && r == s1_beg()) prof_begin();
              kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                                     R, Rk.SF_l, D, D, Rk.SF_l, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
              kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
              kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h,
                                     Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                                     R, D, Rk.SF_l, Rk.SF_l, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
              if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);
            }
          }
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
            if (Rk.owns_ep_aux_peers) {
              if (prof_on && r == s1_beg()) prof_begin();
              enqueue_resident_moe_vtq_body(Rk, m, r, r0, rb, det_reduce, aux_pf_f16);
              if (prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
            } else {
              enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, det_reduce);
            }
          }

          // Phase D: Fold each aux GPU's z_out into its owning NVLink rank's d_ar_buf + r0 * D_lat!
          for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
            RankCtx& RA = ranks[static_cast<size_t>(ar)];
            RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
            float* ar_sub = RO.d_ar_buf + static_cast<size_t>(r0) * D_lat;
            VX_CK(cudaSetDevice(RO.dev));
            VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_aux_p2p ? RA.ep_out_done : RA.ep_owner_out_done, 0));
            if (aux_out_f16) {
              kern::launch_m5_add_f16_inplace(ar_sub, RA.d_ep_out_f16, static_cast<int64_t>(rb) * D_lat, RO.stream);
            } else {
              kern::launch_m5_add_inplace(ar_sub, RA.d_ep_out_f32, static_cast<int64_t>(rb) * D_lat, RO.stream);
            }
          }
        }
      } else {
        for (int r = r_beg; r < r_end; ++r) {
          VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
          int dummy_sid = 0;
          enqueue_resident_moe_rank(r, R, layer_idx, is_mtp, false, dummy_sid);
        }
      }
      allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D), false, stage_id);
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (prof_on && r == s1_beg()) prof_begin();
        const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
        kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
        kern::launch_m5_linear(&Rk.cublas, m.routed_up.type, m.routed_up.ptr, Rk.d_z_norm, Rk.d_u_routed,
                               R, D, D_lat, D_lat, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
        if (prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
      }
      return;
    }

    if (use_ep_aux) {
      fail("mistral5: ep_aux requires 100% resident trunk experts (layer {} offloaded); set VX_M5_EP_AUX=0 for offloaded hybrid mode",
           layer_idx);
    }

    // S3 Offload Hybrid CPU+GPU + Dynamic LFU/LRU VRAM Cache Path:
    RankCtx& RL = ranks[static_cast<size_t>(r_beg)];
    const bool has_cpu_pool =
        (cpu_moe_enabled && cpu_moe != nullptr && RL.d_cpu_z_out != nullptr && RL.h_cpu_z_in != nullptr);
    const bool cpu_all_misses = has_cpu_pool && (det_reduce || R < kS3HybridMinR);
    const bool cpu_hybrid_prefill = has_cpu_pool && !det_reduce && (R >= kS3HybridMinR) && (prefill_cpu_pct > 0);
    const bool need_cpu_z_in = cpu_all_misses || cpu_hybrid_prefill;
    const bool allow_promo = dynamic_cache_enabled && !det_reduce && (R < kS3HybridMinR);

    // Step 1: Launch router + (if CPU MoE active) routed_down FIRST on stage lead rank RL, then enqueue non-blocking
    // tiny D2H on RL.copy_stream so GPU immediately moves on to Shared Expert while D2H flies!
    const size_t z_out_bytes = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float);
    {
      VX_CK(cudaSetDevice(RL.dev));
      const MoeLayerWeights& m0 = is_mtp ? RL.mtp.moe : RL.layers[static_cast<size_t>(layer_idx)].moe;
      if (prof_on && r_beg == s1_beg()) prof_begin();
      kern::launch_m5_linear(&RL.cublas, m0.gate_inp.type, m0.gate_inp.ptr, RL.d_x_sc, RL.d_router_logits,
                             R, E, D, D, E, false, cfg.exact_mode, det_reduce, nullptr, RL.stream);
      kern::launch_m5_router_topk(RL.d_router_logits, m0.exp_bias, R, E, K_top,
                                  bias_in_logits, weights_norm, routed_scale,
                                  RL.d_top_ids, RL.d_top_w, RL.stream);
      if (need_cpu_z_in) {
        kern::launch_m5_linear(&RL.cublas, m0.routed_down.type, m0.routed_down.ptr, RL.d_x_sc, RL.d_z_in,
                               R, D_lat, D, D, D_lat, false, cfg.exact_mode, det_reduce, RL.d_q8_x, RL.stream);
      }
      if (prof_on && r_beg == s1_beg()) prof_end(prof.moe_route);
      VX_CK(cudaEventRecord(RL.router_ready, RL.stream));
      VX_CK(cudaStreamWaitEvent(RL.copy_stream, RL.router_ready, 0));
      VX_CK(cudaMemcpyAsync(RL.h_top_ids, RL.d_top_ids, static_cast<size_t>(R) * K_top * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, RL.copy_stream));
      VX_CK(cudaMemcpyAsync(RL.h_top_w, RL.d_top_w, static_cast<size_t>(R) * K_top * sizeof(float),
                            cudaMemcpyDeviceToHost, RL.copy_stream));
      if (need_cpu_z_in) {
        VX_CK(cudaMemcpyAsync(RL.h_cpu_z_in, RL.d_z_in, z_out_bytes,
                              cudaMemcpyDeviceToHost, RL.copy_stream));
      }
      VX_CK(cudaEventRecord(RL.d2h_ready, RL.copy_stream));
    }

    // Step 2 (ZERO SYNC): While RL.copy_stream transfers top_ids/top_w/z_in, enqueue Shared Expert +
    // routed_down (ranks > r_beg) + z_in quantization on ALL stage ranks' compute streams!
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;

      if (prof_on && r == s1_beg()) prof_begin();
      VX_CK(cudaMemsetAsync(Rk.d_ar_buf, 0, z_out_bytes, Rk.stream));
      kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                             R, Rk.SF_l, D, D, Rk.SF_l, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                             R, D, Rk.SF_l, Rk.SF_l, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
      if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);

      if (r > r_beg || !need_cpu_z_in) {
        kern::launch_m5_linear(&Rk.cublas, m.routed_down.type, m.routed_down.ptr, Rk.d_x_sc, Rk.d_z_in,
                               R, D_lat, D, D, D_lat, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
      }
      const bool use_pf_f16_r = !det_reduce && vtq_prefill_f16 && (R >= 64) && ensure_vtq_f16_scratch(Rk);
      if (use_pf_f16_r) {
        kern::launch_m5_moe_vtq_rot_f16(Rk.d_z_in, Rk.d_z_rot_f16, R, D_lat, false, 0.0f, Rk.stream);
      } else if (cfg.exact_mode) {
        kern::launch_m5_moe_vtq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, R, D_lat, false, 0.0f, Rk.stream);
      } else {
        kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
      }
    }

    // Step 3: Wait ONLY for RL.d2h_ready (NOT RL.stream!) so GPU keeps executing Shared Expert!
    const auto s3_t0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    VX_CK(cudaSetDevice(RL.dev));
    VX_CK(cudaEventSynchronize(RL.d2h_ready));
    const auto s3_t1 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_s3_on) {
      s3_prof.d2h_ms += std::chrono::duration<double, std::milli>(s3_t1 - s3_t0).count();
      ++s3_prof.calls;
    }
    const int32_t* top_ids = RL.h_top_ids;
    const float* top_w = RL.h_top_w;
    st.expert_cells += static_cast<uint64_t>(R) * K_top;

    // Step 4: Reap completed background promotions + zero-allocation host bucketing + immediate GPU VRAM-hit launch!
    const bool decode_fast = det_reduce || (R < vtq_grouped_min_r);

    auto exec_vtq_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                              const std::vector<uint64_t>& p_up, const std::vector<uint64_t>& p_dn,
                              const std::vector<int32_t>& starts, const std::vector<int32_t>& crow,
                              const std::vector<float>& cw, int ng, int n_cells) {
      if (ng <= 0 || n_cells <= 0) return;
      const int batch_cells_cap = det_reduce ? Rk.det_cells_cap : Rk.max_cells_cap;
      const bool use_pf_f16 = !det_reduce && vtq_prefill_f16 && (R >= 64) && Rk.d_z_rot_f16 && Rk.d_exp_h_rot_f16;
      const void* z_act = cfg.exact_mode ? static_cast<const void*>(Rk.d_z_rot_f32)
                                         : static_cast<const void*>(Rk.d_z_xq);

      auto run_sub_batch = [&](int sub_ng, int sub_cells) {
        if (use_pf_f16) {
          kern::launch_m5_moe_vtq_up_f16(m.vtype_up, sub_ng, D_lat, exp_ff,
                                         Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                         Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream);
          kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, sub_cells, exp_ff, true, clamp_c, Rk.stream);
          kern::launch_m5_moe_vtq_down_f16(m.vtype_down, sub_ng, exp_ff, D_lat, true,
                                           Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                           Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream);
          return;
        }
        kern::launch_m5_moe_vtq_up(m.vtype_up, sub_ng, D_lat, exp_ff, cfg.exact_mode,
                                   Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                   z_act, Rk.d_exp_h, Rk.stream, nullptr, decode_fast);
        const void* h_act = nullptr;
        if (cfg.exact_mode) {
          kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, sub_cells, exp_ff, true, clamp_c, Rk.stream);
          h_act = Rk.d_exp_h_rot;
        } else {
          kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, sub_cells, exp_ff, clamp_c, Rk.stream);
          h_act = Rk.d_exp_hq;
        }
        if (det_reduce) {
          kern::launch_m5_moe_vtq_down(m.vtype_down, sub_ng, exp_ff, D_lat, cfg.exact_mode, false,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       h_act, Rk.d_exp_cell_out, Rk.stream, nullptr, decode_fast);
          kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, sub_cells, R, D_lat,
                                           Rk.d_ar_buf, Rk.stream);
        } else {
          kern::launch_m5_moe_vtq_down(m.vtype_down, sub_ng, exp_ff, D_lat, cfg.exact_mode, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       h_act, Rk.d_ar_buf, Rk.stream, nullptr, decode_fast);
        }
      };

      int g0 = 0;
      while (g0 < ng) {
        int g1 = g0;
        const int c_base = starts[static_cast<size_t>(g0)];
        while (g1 < ng && (starts[static_cast<size_t>(g1 + 1)] - c_base) <= batch_cells_cap) ++g1;
        if (g1 == g0) {
          const int c_end = starts[static_cast<size_t>(g0 + 1)];
          for (int cb = c_base; cb < c_end; cb += batch_cells_cap) {
            const int cn = std::min(batch_cells_cap, c_end - cb);
            const int mp = Rk.meta_parity;
            Rk.meta_parity ^= 1;
            if (Rk.meta_inflight[mp]) {
              VX_CK(cudaEventSynchronize(Rk.meta_done[mp]));
              Rk.meta_inflight[mp] = false;
            }
            Rk.h_exp_ptrs_up[mp][0] = p_up[static_cast<size_t>(g0)];
            Rk.h_exp_ptrs_down[mp][0] = p_dn[static_cast<size_t>(g0)];
            Rk.h_exp_starts[mp][0] = 0;
            Rk.h_exp_starts[mp][1] = cn;
            std::memcpy(Rk.h_exp_cell_row[mp], crow.data() + cb, static_cast<size_t>(cn) * sizeof(int32_t));
            std::memcpy(Rk.h_exp_cell_w[mp], cw.data() + cb, static_cast<size_t>(cn) * sizeof(float));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_up, Rk.h_exp_ptrs_up[mp], sizeof(uint64_t), cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_down, Rk.h_exp_ptrs_down[mp], sizeof(uint64_t), cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, Rk.h_exp_starts[mp], 2 * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, Rk.h_exp_cell_row[mp], static_cast<size_t>(cn) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, Rk.h_exp_cell_w[mp], static_cast<size_t>(cn) * sizeof(float),
                                  cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaEventRecord(Rk.meta_done[mp], Rk.stream));
            Rk.meta_inflight[mp] = true;
            run_sub_batch(1, cn);
          }
          g0 = g0 + 1;
          continue;
        }

        const int sub_ng = g1 - g0;
        const int sub_cells = starts[static_cast<size_t>(g1)] - c_base;
        const int mp = Rk.meta_parity;
        Rk.meta_parity ^= 1;
        if (Rk.meta_inflight[mp]) {
          VX_CK(cudaEventSynchronize(Rk.meta_done[mp]));
          Rk.meta_inflight[mp] = false;
        }
        std::memcpy(Rk.h_exp_ptrs_up[mp], p_up.data() + g0, static_cast<size_t>(sub_ng) * sizeof(uint64_t));
        std::memcpy(Rk.h_exp_ptrs_down[mp], p_dn.data() + g0, static_cast<size_t>(sub_ng) * sizeof(uint64_t));
        for (int i = 0; i <= sub_ng; ++i) Rk.h_exp_starts[mp][i] = starts[static_cast<size_t>(g0 + i)] - c_base;
        std::memcpy(Rk.h_exp_cell_row[mp], crow.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(int32_t));
        std::memcpy(Rk.h_exp_cell_w[mp], cw.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(float));

        VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_up, Rk.h_exp_ptrs_up[mp], static_cast<size_t>(sub_ng) * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_down, Rk.h_exp_ptrs_down[mp], static_cast<size_t>(sub_ng) * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, Rk.h_exp_starts[mp], static_cast<size_t>(sub_ng + 1) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, Rk.h_exp_cell_row[mp], static_cast<size_t>(sub_cells) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, Rk.h_exp_cell_w[mp], static_cast<size_t>(sub_cells) * sizeof(float),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaEventRecord(Rk.meta_done[mp], Rk.stream));
        Rk.meta_inflight[mp] = true;

        run_sub_batch(sub_ng, sub_cells);
        g0 = g1;
      }
    };

    // Bucket assignments by global expert id [0..E) once on host (reusable vectors, zero allocs!)
    const int n_tot_cells = R * K_top;
    s3_e_cnt.assign(static_cast<size_t>(E), 0);
    for (int i = 0; i < n_tot_cells; ++i) {
      const int32_t e = top_ids[i];
      if (e >= 0 && e < E) ++s3_e_cnt[static_cast<size_t>(e)];
    }
    s3_e_off.resize(static_cast<size_t>(E + 1));
    s3_e_off[0] = 0;
    for (int e = 0; e < E; ++e) {
      s3_e_off[static_cast<size_t>(e + 1)] = s3_e_off[static_cast<size_t>(e)] + s3_e_cnt[static_cast<size_t>(e)];
    }
    s3_cur_pos = s3_e_off;
    s3_all_row.resize(static_cast<size_t>(n_tot_cells));
    s3_all_w.resize(static_cast<size_t>(n_tot_cells));
    for (int row = 0; row < R; ++row) {
      for (int k = 0; k < K_top; ++k) {
        const int idx = row * K_top + k;
        const int32_t e = top_ids[idx];
        if (e >= 0 && e < E) {
          const int32_t p = s3_cur_pos[static_cast<size_t>(e)]++;
          s3_all_row[static_cast<size_t>(p)] = row;
          s3_all_w[static_cast<size_t>(p)] = top_w[idx];
        }
      }
    }

    // Reap completed async promotions (non-blocking during decode/verify, blocking before prefill/det).
    for (int r = r_beg; r < r_end; ++r) {
      reap_rank_promo(ranks[static_cast<size_t>(r)], !allow_promo);
    }

    std::vector<int> rank_off_les[kMaxWorld];
    int promo_cand_le[kMaxWorld];
    int promo_vic_slot[kMaxWorld];
    for (int r = r_beg; r < r_end; ++r) {
      promo_cand_le[r] = -1;
      promo_vic_slot[r] = -1;
    }

    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const bool has_cache = !m.vram_slot.empty();
      if (has_cache) {
        ++m.cache_tick;
        if (allow_promo && (m.cache_tick & 4095u) == 0u) {
          for (int le = 0; le < m.E_l; ++le) m.exp_hits[static_cast<size_t>(le)] >>= 1;
        }
      }

      s3_res_up.clear();
      s3_res_dn.clear();
      s3_res_st.clear();
      s3_res_st.push_back(0);
      s3_res_row.clear();
      s3_res_w.clear();
      if (allow_promo && has_cache) s3_active_le.assign(static_cast<size_t>(m.E_l), 0u);

      for (int le = 0; le < m.E_l; ++le) {
        const int ge = m.e0 + le;
        const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
        if (cnt == 0) continue;
        if (has_cache) {
          m.exp_hits[static_cast<size_t>(le)] += 1u;
          m.exp_last_used[static_cast<size_t>(le)] = m.cache_tick;
          if (allow_promo) s3_active_le[static_cast<size_t>(le)] = 1u;
        }
        if (const uint8_t* du = m.dev_up(le)) {
          s3_cache_hits += static_cast<uint64_t>(cnt);
          s3_res_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
          s3_res_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m.dev_down(le))));
          const int b = s3_e_off[static_cast<size_t>(ge)];
          for (int i = 0; i < cnt; ++i) {
            s3_res_row.push_back(s3_all_row[static_cast<size_t>(b + i)]);
            s3_res_w.push_back(s3_all_w[static_cast<size_t>(b + i)]);
          }
          s3_res_st.push_back(static_cast<int32_t>(s3_res_row.size()));
        } else {
          s3_cache_misses += static_cast<uint64_t>(cnt);
          rank_off_les[r].push_back(le);
        }
      }

      // Immediately dispatch VRAM-hit experts onto GPU stream BEFORE CPU MoE runs (full GPU/CPU overlap!)
      if (!s3_res_up.empty()) {
        exec_vtq_batch(Rk, m, s3_res_up, s3_res_dn, s3_res_st, s3_res_row, s3_res_w,
                       static_cast<int>(s3_res_up.size()), static_cast<int>(s3_res_row.size()));
      }

      // Select at most 1 LFU+LRU promotion candidate for async background copy AFTER CPU MoE finishes.
      if (allow_promo && has_cache && m.n_res > 0 && !Rk.promo_inflight && !rank_off_les[r].empty()) {
        int best_le = -1;
        uint32_t best_hits = 0;
        int best_cnt = 0;
        for (int le : rank_off_les[r]) {
          const uint32_t h = m.exp_hits[static_cast<size_t>(le)];
          const int c = s3_e_cnt[static_cast<size_t>(m.e0 + le)];
          if (best_le < 0 || h > best_hits || (h == best_hits && c > best_cnt)) {
            best_le = le;
            best_hits = h;
            best_cnt = c;
          }
        }
        int vic_slot = -1;
        bool vic_empty = false;
        uint32_t vic_hits = std::numeric_limits<uint32_t>::max();
        uint64_t vic_lru = std::numeric_limits<uint64_t>::max();
        for (int s = 0; s < m.n_res; ++s) {
          const int oe = m.slot_exp[static_cast<size_t>(s)];
          if (oe < 0) {
            vic_slot = s;
            vic_empty = true;
            vic_hits = 0u;
            break;
          }
          if (s3_active_le[static_cast<size_t>(oe)]) continue;
          const uint32_t oh = m.exp_hits[static_cast<size_t>(oe)];
          const uint64_t ol = m.exp_last_used[static_cast<size_t>(oe)];
          if (vic_slot < 0 || oh < vic_hits || (oh == vic_hits && ol < vic_lru)) {
            vic_slot = s;
            vic_hits = oh;
            vic_lru = ol;
          }
        }
        const uint32_t promo_thresh = vic_empty ? 1u : ((vic_hits == 0u) ? 2u : (vic_hits + std::max<uint32_t>(3u, vic_hits / 2u)));
        if (best_le >= 0 && vic_slot >= 0 && best_hits >= promo_thresh) {
          promo_cand_le[r] = best_le;
          promo_vic_slot[r] = vic_slot;
          VX_CK(cudaEventRecord(Rk.compute_done, Rk.stream));
        }
      }
    }
    const auto s3_t2 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_s3_on) s3_prof.hits_enq_ms += std::chrono::duration<double, std::milli>(s3_t2 - s3_t1).count();

    // Step 5: Execute all VRAM-missed experts via AVX2 CPU MoE (decode/verify & det) OR Hybrid CPU+PCIe (prefill)!
    if (cpu_all_misses) {
      s3_cpu_tasks.clear();
      for (int r = r_beg; r < r_end; ++r) {
        const RankCtx& Rk = ranks[static_cast<size_t>(r)];
        const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
        for (int le : rank_off_les[r]) {
          const int ge = m.e0 + le;
          const int b = s3_e_off[static_cast<size_t>(ge)];
          const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
          s3_cpu_tasks.push_back({m.host_up_raw(le), m.host_down_raw(le), m.vtype_up, m.vtype_down, b, b + cnt});
          st.expert_misses += 1;
          st.expert_miss_bytes += static_cast<uint64_t>(m.up_exp_bytes + m.down_exp_bytes);
        }
      }
      if (!s3_cpu_tasks.empty()) {
        const int cp = RL.cpu_out_parity;
        RL.cpu_out_parity ^= 1;
        if (RL.cpu_h2d_inflight[cp]) {
          VX_CK(cudaSetDevice(RL.dev));
          VX_CK(cudaEventSynchronize(RL.cpu_h2d_done[cp]));
          RL.cpu_h2d_inflight[cp] = false;
        }
        const bool use_i8 = cpu_moe_i8 && !cfg.exact_mode;
        const auto s3_tc0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        cpu_moe->execute(s3_cpu_tasks.data(), static_cast<int>(s3_cpu_tasks.size()),
                         s3_all_row.data(), s3_all_w.data(), RL.h_cpu_z_in,
                         R, D_lat, exp_ff, clamp_c, use_i8, det_reduce, RL.h_cpu_z_out[cp]);
        if (prof_s3_on) s3_prof.cpu_ms += ms_since(s3_tc0);
        VX_CK(cudaSetDevice(RL.dev));
        VX_CK(cudaMemcpyAsync(RL.d_cpu_z_out, RL.h_cpu_z_out[cp], z_out_bytes,
                              cudaMemcpyHostToDevice, RL.stream));
        VX_CK(cudaEventRecord(RL.cpu_h2d_done[cp], RL.stream));
        RL.cpu_h2d_inflight[cp] = true;
        kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
      }
    } else {
      std::vector<int> gpu_off_les[kMaxWorld];
      s3_cpu_tasks.clear();
      if (cpu_hybrid_prefill) {
        struct MissItem {
          int r;
          int le;
          int ge;
          int cnt;
        };
        std::vector<MissItem> all_miss;
        for (int r = r_beg; r < r_end; ++r) {
          const RankCtx& Rk = ranks[static_cast<size_t>(r)];
          const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          for (int le : rank_off_les[r]) {
            const int ge = m.e0 + le;
            all_miss.push_back({r, le, ge, s3_e_cnt[static_cast<size_t>(ge)]});
          }
        }
        std::sort(all_miss.begin(), all_miss.end(), [](const MissItem& a, const MissItem& b) {
          return a.cnt < b.cnt || (a.cnt == b.cnt && a.ge < b.ge);
        });
        const int n_miss = static_cast<int>(all_miss.size());
        // Empirically balanced topology- & CPU-core-scaled hybrid split for T=32 decode-once AVX2 CPU MoE:
        // - 60-core dual-socket: 1x PCIe -> 74% (max 10,500 cells); 2x Pure PCIe -> 60% (max 7,500 cells).
        // Scales linearly down on smaller hosts so CPU never bottlenecks GPU PCIe streaming.
        const int sw = r_end - r_beg;
        const double cpu_scale =
            std::clamp(static_cast<double>(cpu_moe ? cpu_moe->num_threads() : 0) / 60.0, 0.25, 1.0);
        const int auto_base_pct = (sw <= 1) ? 74 : 60;
        const int eff_cpu_pct = prefill_cpu_pct_explicit
                                    ? prefill_cpu_pct
                                    : std::clamp(static_cast<int>(std::lround(auto_base_pct * cpu_scale)), 0, 100);
        const int eff_max_cells =
            prefill_cpu_max_cells_explicit
                ? prefill_cpu_max_cells
                : std::max(1, static_cast<int>(std::lround(((sw <= 1) ? 10500.0 : 7500.0) * cpu_scale)));
        const int n_cpu_pct = std::clamp((n_miss * eff_cpu_pct + 50) / 100, 0, n_miss);
        int n_cpu = 0;
        if (prefill_cpu_pct_explicit && !prefill_cpu_max_cells_explicit) {
          n_cpu = n_cpu_pct;
        } else {
          int acc_cells = 0;
          while (n_cpu < n_cpu_pct &&
                 (acc_cells == 0 || acc_cells + all_miss[static_cast<size_t>(n_cpu)].cnt <= eff_max_cells)) {
            if (eff_max_cells <= 0) break;
            acc_cells += all_miss[static_cast<size_t>(n_cpu)].cnt;
            ++n_cpu;
          }
        }
        for (int i = 0; i < n_cpu; ++i) {
          const auto& it = all_miss[static_cast<size_t>(i)];
          const RankCtx& Rk = ranks[static_cast<size_t>(it.r)];
          const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          const int b = s3_e_off[static_cast<size_t>(it.ge)];
          s3_cpu_tasks.push_back({m.host_up_raw(it.le), m.host_down_raw(it.le), m.vtype_up, m.vtype_down, b, b + it.cnt});
          st.expert_misses += 1;
          st.expert_miss_bytes += static_cast<uint64_t>(m.up_exp_bytes + m.down_exp_bytes);
        }
        // Push GPU-assigned experts in DESCENDING cell-count order so the heaviest HMMA batches run FIRST
        // and overlap 100% with subsequent PCIe H2D transfers (eliminating end-of-layer GPU compute tails!).
        for (int i = n_miss - 1; i >= n_cpu; --i) {
          gpu_off_les[all_miss[static_cast<size_t>(i)].r].push_back(all_miss[static_cast<size_t>(i)].le);
        }
      } else {
        for (int r = r_beg; r < r_end; ++r) gpu_off_les[r] = std::move(rank_off_les[r]);
      }

      int cpu_cp = -1;
      bool cpu_ran = false;
      struct AsyncCpuGuard {
        S3CpuAsyncRunner* runner = nullptr;
        bool active = false;
        ~AsyncCpuGuard() {
          if (active && runner) runner->wait_no_throw();
        }
      } cpu_wait_guard{&s3_cpu_runner, false};
      if (!s3_cpu_tasks.empty()) {
        cpu_cp = RL.cpu_out_parity;
        RL.cpu_out_parity ^= 1;
        if (RL.cpu_h2d_inflight[cpu_cp]) {
          VX_CK(cudaSetDevice(RL.dev));
          VX_CK(cudaEventSynchronize(RL.cpu_h2d_done[cpu_cp]));
          RL.cpu_h2d_inflight[cpu_cp] = false;
        }
        const bool use_i8 = cpu_moe_i8 && !cfg.exact_mode;
        S3CpuAsyncRunner::Job cj{};
        cj.pool = cpu_moe.get();
        cj.tasks = s3_cpu_tasks.data();
        cj.n_tasks = static_cast<int>(s3_cpu_tasks.size());
        cj.cell_rows = s3_all_row.data();
        cj.cell_w = s3_all_w.data();
        cj.z_in = RL.h_cpu_z_in;
        cj.R = R;
        cj.D_lat = D_lat;
        cj.exp_ff = exp_ff;
        cj.clamp_c = clamp_c;
        cj.use_i8 = use_i8;
        cj.det_reduce = det_reduce;
        cj.z_out = RL.h_cpu_z_out[cpu_cp];
        cpu_ran = true;
        cpu_wait_guard.active = true;
        s3_cpu_runner.submit(cj);
      }

      int off_pos[kMaxWorld] = {};
      int buf_idx[kMaxWorld] = {};
      for (int r = r_beg; r < r_end; ++r) {
        const MoeLayerWeights& m = is_mtp ? ranks[static_cast<size_t>(r)].mtp.moe
                                          : ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(layer_idx)].moe;
        st.expert_misses += static_cast<uint64_t>(gpu_off_les[r].size());
        st.expert_miss_bytes += static_cast<uint64_t>(gpu_off_les[r].size()) * (m.up_exp_bytes + m.down_exp_bytes);
      }
      while (true) {
        bool any_work = false;
        for (int r = r_beg; r < r_end; ++r) {
          const int n_off = static_cast<int>(gpu_off_les[r].size());
          if (off_pos[r] >= n_off) continue;
          any_work = true;
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          const int cap = std::max(1, Rk.stage_slots_per_buf);
          const int o0 = off_pos[r];
          const int ob = std::min(cap, n_off - o0);
          const int b = buf_idx[r];
          VX_CK(cudaSetDevice(Rk.dev));
          if (Rk.h2d_stage_inflight[b]) {
            VX_CK(cudaEventSynchronize(Rk.h2d_stage_done[b]));
            Rk.h2d_stage_inflight[b] = false;
          }
          s3_st_up.clear();
          s3_st_dn.clear();
          s3_st_starts.clear();
          s3_st_starts.push_back(0);
          s3_st_row.clear();
          s3_st_w.clear();
          const auto s3_ts0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          s3_copy_pool.copy_batch(gpu_off_les[r].data() + o0, ob, m, Rk.h_stage_raw_up[b], Rk.h_stage_raw_down[b]);
          if (prof_s3_on) s3_prof.stage_copy_ms += ms_since(s3_ts0);
          for (int k = 0; k < ob; ++k) {
            const int le = gpu_off_les[r][static_cast<size_t>(o0 + k)];
            uint8_t* du = Rk.d_stage_up[b] + static_cast<size_t>(k) * m.up_exp_bytes;
            uint8_t* dd = Rk.d_stage_down[b] + static_cast<size_t>(k) * m.down_exp_bytes;
            s3_st_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
            s3_st_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dd)));
            const int ge = m.e0 + le;
            const int cb = s3_e_off[static_cast<size_t>(ge)];
            const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              s3_st_row.push_back(s3_all_row[static_cast<size_t>(cb + i)]);
              s3_st_w.push_back(s3_all_w[static_cast<size_t>(cb + i)]);
            }
            s3_st_starts.push_back(static_cast<int32_t>(s3_st_row.size()));
          }
          // Keep copy_stream 100% pure PCIe H2D DMA: wait for prior swizzle to release d_stage_raw[b],
          // stream H2D, then run swizzle + VTQ compute back-to-back on compute stream!
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[b], 0));
          VX_CK(cudaMemcpyAsync(Rk.d_stage_raw_up[b], Rk.h_stage_raw_up[b],
                                static_cast<size_t>(ob) * m.up_exp_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
          VX_CK(cudaMemcpyAsync(Rk.d_stage_raw_down[b], Rk.h_stage_raw_down[b],
                                static_cast<size_t>(ob) * m.down_exp_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
          VX_CK(cudaEventRecord(Rk.h2d_stage_done[b], Rk.copy_stream));
          Rk.h2d_stage_inflight[b] = true;
          VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.h2d_stage_done[b], 0));
          for (int k = 0; k < ob; ++k) {
            const uint8_t* su = Rk.d_stage_raw_up[b] + static_cast<size_t>(k) * m.up_exp_bytes;
            const uint8_t* sd = Rk.d_stage_raw_down[b] + static_cast<size_t>(k) * m.down_exp_bytes;
            uint8_t* du = Rk.d_stage_up[b] + static_cast<size_t>(k) * m.up_exp_bytes;
            uint8_t* dd = Rk.d_stage_down[b] + static_cast<size_t>(k) * m.down_exp_bytes;
            kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_up, su, du, exp_ff, D_lat, Rk.stream);
            kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_down, sd, dd, D_lat, exp_ff, Rk.stream);
          }
          VX_CK(cudaEventRecord(Rk.stage_free[b], Rk.stream));
          exec_vtq_batch(Rk, m, s3_st_up, s3_st_dn, s3_st_starts, s3_st_row, s3_st_w,
                         ob, static_cast<int>(s3_st_row.size()));
          off_pos[r] += ob;
          buf_idx[r] ^= 1;
        }
        if (!any_work) break;
      }

      if (cpu_ran) {
        cpu_wait_guard.active = false;
        const auto s3_tc0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        s3_cpu_runner.wait_and_rethrow();
        if (prof_s3_on) s3_prof.cpu_ms += ms_since(s3_tc0);
        VX_CK(cudaSetDevice(RL.dev));
        VX_CK(cudaMemcpyAsync(RL.d_cpu_z_out, RL.h_cpu_z_out[cpu_cp], z_out_bytes,
                              cudaMemcpyHostToDevice, RL.stream));
        VX_CK(cudaEventRecord(RL.cpu_h2d_done[cpu_cp], RL.stream));
        RL.cpu_h2d_inflight[cpu_cp] = true;
        kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
      }
    }

    // Step 6: ONE combined AllReduce of [z_out_partial (R*768) | u_shared_partial (R*3072)] + routed_norm + routed_up!
    const auto s3_ta0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D), false, stage_id);
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.routed_up.type, m.routed_up.ptr, Rk.d_z_norm, Rk.d_u_routed,
                             R, D, D_lat, D_lat, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
    }
    if (prof_s3_on) s3_prof.ar_ms += ms_since(s3_ta0);

    // Step 7: Enqueue non-blocking async hot-expert promotion onto persistent background promo_thread
    const auto s3_tp0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool queued_any = false;
    for (int r = r_beg; r < r_end; ++r) {
      const int cand_le = promo_cand_le[r];
      const int vic_slot = promo_vic_slot[r];
      if (cand_le < 0 || vic_slot < 0) continue;
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const int old_exp = m.slot_exp[static_cast<size_t>(vic_slot)];
      if (old_exp >= 0) m.vram_slot[static_cast<size_t>(old_exp)] = -1;
      m.slot_exp[static_cast<size_t>(vic_slot)] = -1;
      Rk.promo_inflight = true;
      Rk.promo_moe = &m;
      Rk.promo_le = cand_le;
      Rk.promo_slot = vic_slot;
      promo_gpu_recorded[r].store(false, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(promo_mu);
        promo_q.push_back({r, &m, cand_le, vic_slot});
      }
      queued_any = true;
    }
    if (queued_any) promo_cv.notify_one();
    if (prof_s3_on) s3_prof.promo_ms += ms_since(s3_tp0);
  }

  // ---- Zero-Copy GPU Shape Helpers (Grammar Bitmask + <=64 Penalties + Global Top-K Merge) ----
  void prepare_gpu_shapes(const LogitShapeRow* shapes, int R, int row_off, bool& any_mask, bool& any_pen) {
    any_mask = false;
    any_pen = false;
    if (!shapes || R <= 0) return;
    for (int i = 0; i < R; ++i) {
      const LogitShapeRow& sh = shapes[row_off + i];
      if (sh.has_mask()) any_mask = true;
      if (sh.has_penalties()) any_pen = true;
    }
    if (any_mask) {
      for (int i = 0; i < R; ++i) {
        uint32_t* dst = h_mask_pinned + static_cast<size_t>(i) * static_cast<size_t>(mask_stride_words);
        const LogitShapeRow& sh = shapes[row_off + i];
        if (sh.has_mask()) {
          const size_t copy_w = std::min(sh.mask_words.size(), static_cast<size_t>(mask_stride_words));
          std::memcpy(dst, sh.mask_words.data(), copy_w * sizeof(uint32_t));
          if (copy_w < static_cast<size_t>(mask_stride_words)) {
            std::memset(dst + copy_w, 0, (static_cast<size_t>(mask_stride_words) - copy_w) * sizeof(uint32_t));
          }
        } else {
          std::memset(dst, 0xFF, static_cast<size_t>(mask_stride_words) * sizeof(uint32_t));
        }
      }
    }
    if (any_pen) {
      for (int i = 0; i < R; ++i) {
        kern::M5PenaltyDesc& d = h_pen_pinned[i];
        d = {};
        const LogitShapeRow& sh = shapes[row_off + i];
        if (sh.has_penalties()) {
          const int n = static_cast<int>(std::min<size_t>({sh.pen_ids.size(), sh.pen_cnts.size(), 64}));
          d.n = n;
          d.repeat_penalty = sh.repeat_penalty;
          d.presence_penalty = sh.presence_penalty;
          d.frequency_penalty = sh.frequency_penalty;
          for (int k = 0; k < n; ++k) {
            d.ids[k] = sh.pen_ids[static_cast<size_t>(k)];
            d.cnts[k] = sh.pen_cnts[static_cast<size_t>(k)];
          }
        }
      }
    }
  }

  void upload_rank_mask_slice(RankCtx& Rk, int R) {
    if (R <= 0 || Rk.V_l <= 0) return;
    const int w_beg = Rk.v0 >> 5;
    const int w_end = ((Rk.v0 + Rk.V_l - 1) >> 5) + 1;
    const int w_cnt = std::max(0, std::min(mask_stride_words, w_end) - w_beg);
    if (w_cnt <= 0) return;
    if (R == 1 || w_cnt == mask_stride_words) {
      VX_CK(cudaMemcpyAsync(Rk.d_mask_words + w_beg, h_mask_pinned + w_beg,
                            static_cast<size_t>(R == 1 ? w_cnt : R * mask_stride_words) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
    } else {
      for (int i = 0; i < R; ++i) {
        const size_t off = static_cast<size_t>(i) * static_cast<size_t>(mask_stride_words) + static_cast<size_t>(w_beg);
        VX_CK(cudaMemcpyAsync(Rk.d_mask_words + off, h_mask_pinned + off,
                              static_cast<size_t>(w_cnt) * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
    }
  }

  void merge_global_topk_rows(int R, int K_fetch, int K_out, int row_off,
                              std::vector<TopKRow>& topk_out, std::vector<int32_t>& argmax_out) {
    const int r_beg = s1_beg();
    const int r_end = tp_end();
    std::vector<std::pair<float, int32_t>> buf;
    buf.reserve(static_cast<size_t>(s1_world()) * static_cast<size_t>(K_fetch));
    for (int i = 0; i < R; ++i) {
      buf.clear();
      for (int r = r_beg; r < r_end; ++r) {
        const RankCtx& Rk = ranks[static_cast<size_t>(r)];
        const int cnt = std::clamp(Rk.h_topk_cnt[i], 0, K_fetch);
        const float* vr = Rk.h_topk_vals + static_cast<size_t>(i) * static_cast<size_t>(K_fetch);
        const int32_t* ir = Rk.h_topk_ids + static_cast<size_t>(i) * static_cast<size_t>(K_fetch);
        for (int k = 0; k < cnt; ++k) {
          buf.emplace_back(vr[k], ir[k]);
        }
      }
      auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
      };
      const int keep = std::min<int>(K_out, static_cast<int>(buf.size()));
      if (keep < static_cast<int>(buf.size())) {
        std::partial_sort(buf.begin(), buf.begin() + keep, buf.end(), cmp);
        buf.resize(static_cast<size_t>(keep));
      } else {
        std::sort(buf.begin(), buf.end(), cmp);
      }
      TopKRow& dst = topk_out[static_cast<size_t>(row_off + i)];
      dst.vals.resize(static_cast<size_t>(keep));
      dst.ids.resize(static_cast<size_t>(keep));
      for (int k = 0; k < keep; ++k) {
        dst.vals[static_cast<size_t>(k)] = buf[static_cast<size_t>(k)].first;
        dst.ids[static_cast<size_t>(k)] = buf[static_cast<size_t>(k)].second;
      }
      argmax_out[static_cast<size_t>(row_off + i)] = (keep > 0) ? dst.ids[0] : -1;
    }
  }

  // ---- Distributed Vocab-Sharded LM Head + Argmax / Shaped Top-K / Optional Full Logits Gather ----
  void run_lm_head(const float* const* h_in_per_rank, int n_rows, bool want_logits,
                   std::vector<int32_t>& argmax_out, std::vector<std::vector<float>>* logits_out,
                   int top_k = 0, const LogitShapeRow* shapes = nullptr,
                   std::vector<TopKRow>* topk_out = nullptr,
                   std::vector<float>* argmax_prob_out = nullptr) {
    argmax_out.assign(static_cast<size_t>(n_rows), -1);
    if (argmax_prob_out) argmax_prob_out->assign(static_cast<size_t>(n_rows), 1.0f);
    if (want_logits && logits_out) {
      logits_out->resize(static_cast<size_t>(n_rows));
      for (int i = 0; i < n_rows; ++i) (*logits_out)[static_cast<size_t>(i)].resize(static_cast<size_t>(V));
    }
    const int eff_topk = (!want_logits && top_k > 0 && topk_out != nullptr) ? std::min(top_k, kMaxGpuTopK) : 0;
    if (eff_topk > 0) topk_out->resize(static_cast<size_t>(n_rows));

    const int r_beg = s1_beg();
    const int r_end = tp_end();
    const bool det = det_mode();
    const int chunk_cap = std::min(ranks[static_cast<size_t>(r_beg)].logits_rows_cap, kLl8MaxRows);
    for (int r0 = 0; r0 < n_rows; r0 += chunk_cap) {
      const int rb = std::min(chunk_cap, n_rows - r0);
      bool any_mask = false, any_pen = false;
      if (!want_logits && shapes) prepare_gpu_shapes(shapes, rb, r0, any_mask, any_pen);
      const bool need_topk_or_pen = !want_logits && (eff_topk > 0 || any_pen);

      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (any_mask) upload_rank_mask_slice(Rk, rb);
        if (any_pen) {
          VX_CK(cudaMemcpyAsync(Rk.d_pen_desc, h_pen_pinned,
                                static_cast<size_t>(rb) * sizeof(kern::M5PenaltyDesc),
                                cudaMemcpyHostToDevice, Rk.stream));
        }
        if (prof_on && r == r_beg) prof_begin();
        const float* h_ptr = h_in_per_rank[r] + static_cast<size_t>(r0) * D;
        const uint32_t* mw = any_mask ? Rk.d_mask_words : nullptr;
        const int ms = any_mask ? mask_stride_words : 0;
        if (!want_logits && !need_topk_or_pen && Rk.lm_head.type == kern::kM5TypeQ8S && rb <= kLl8MaxRows &&
            kern::launch_m5_lm_head_q8s_argmax(Rk.lm_head.ptr, h_ptr, rb, Rk.V_l, Rk.v0, D,
                                               Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                               Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms,
                                               Rk.d_lm_blk_zsum, Rk.d_argmax_zsum)) {
          // Fused Q8S LM head + (optional masked) argmax + 0ms online softmax Z!
        } else {
          kern::launch_m5_linear(&Rk.cublas, Rk.lm_head.type, Rk.lm_head.ptr, h_ptr, Rk.d_logits,
                                 rb, Rk.V_l, D, D, Rk.V_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          if (any_pen) {
            kern::launch_m5_apply_logit_penalties(Rk.d_logits, rb, Rk.V_l, Rk.v0, Rk.d_pen_desc, Rk.stream);
          }
          if (eff_topk > 0) {
            kern::launch_m5_logits_topk(Rk.d_logits, rb, Rk.V_l, Rk.v0, eff_topk, mw, ms,
                                        Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream);
          } else {
            kern::launch_m5_argmax(Rk.d_logits, rb, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                   Rk.stream, mw, ms, Rk.d_argmax_zsum);
          }
        }
        if (prof_on && r == r_beg) prof_end(prof.lm_head);
        if (eff_topk > 0) {
          VX_CK(cudaMemcpyAsync(Rk.h_topk_vals, Rk.d_topk_vals,
                                static_cast<size_t>(rb) * static_cast<size_t>(eff_topk) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_topk_ids, Rk.d_topk_ids,
                                static_cast<size_t>(rb) * static_cast<size_t>(eff_topk) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_topk_cnt, Rk.d_topk_cnt,
                                static_cast<size_t>(rb) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
        } else {
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(rb) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(rb) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_zsum, Rk.d_argmax_zsum, static_cast<size_t>(rb) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
        }
        if (want_logits && logits_out) {
          for (int i = 0; i < rb; ++i) {
            float* dst = (*logits_out)[static_cast<size_t>(r0 + i)].data() + Rk.v0;
            VX_CK(cudaMemcpyAsync(dst, Rk.d_logits + static_cast<size_t>(i) * Rk.V_l,
                                  static_cast<size_t>(Rk.V_l) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
          }
        }
      }
      for (int r = r_beg; r < r_end; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
      ll8_eager_pending = false;
      if (eff_topk > 0) {
        merge_global_topk_rows(rb, eff_topk, eff_topk, r0, *topk_out, argmax_out);
      } else {
        for (int i = 0; i < rb; ++i) {
          float best_v = -std::numeric_limits<float>::infinity();
          int32_t best_id = V;
          for (int r = r_beg; r < r_end; ++r) {
            const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
            const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
            if (id >= 0 && (best_id >= V || v > best_v || (v == best_v && id < best_id))) {
              best_v = v;
              best_id = id;
            }
          }
          argmax_out[static_cast<size_t>(r0 + i)] = (best_id < V) ? best_id : -1;
          if (argmax_prob_out && best_id < V && std::isfinite(best_v)) {
            double z_tot = 0.0;
            for (int r = r_beg; r < r_end; ++r) {
              const float rv = ranks[static_cast<size_t>(r)].h_argmax_val[i];
              const int32_t rid = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
              const float rz = ranks[static_cast<size_t>(r)].h_argmax_zsum[i];
              if (rid >= 0 && std::isfinite(rv) && rz > 0.0f) {
                z_tot += static_cast<double>(rz) * std::exp(static_cast<double>(rv - best_v));
              }
            }
            (*argmax_prob_out)[static_cast<size_t>(r0 + i)] =
                (z_tot > 0.0 && std::isfinite(z_tot)) ? static_cast<float>(std::clamp(1.0 / z_tot, 0.0, 1.0)) : 1.0f;
          }
        }
      }
    }
  }

  void trace_streams_row0(const char* tag, int stage_id = 0) {
    if (!trace_on) return;
    RankCtx& RL = ranks[static_cast<size_t>((pp_hybrid && stage_id == 1) ? s1_beg() : 0)];
    VX_CK(cudaSetDevice(RL.dev));
    kern::launch_m5_stream_trace(RL.d_streams, D, RL.d_trace7, RL.stream);
    float h7[7] = {};
    VX_CK(cudaMemcpyAsync(h7, RL.d_trace7, sizeof(h7), cudaMemcpyDeviceToHost, RL.stream));
    VX_CK(cudaStreamSynchronize(RL.stream));
    std::printf("[m5-trace] %-7s s_l2=[%.4f, %.4f, %.4f] s0_head4=[%.6f, %.6f, %.6f, %.6f]\n",
                tag, h7[0], h7[1], h7[2], h7[3], h7[4], h7[5], h7[6]);
    std::fflush(stdout);
  }

  // Emits WideResWrite(wr, u1, u2) fused with next_l's input [Dual]Read_RMSNorm (or plain write at Stage 0 boundary,
  // or final readout if next_l == n_layer).
  void enqueue_wide_res_write_and_next(RankCtx& Rk, const WideResWeights& wr,
                                       const float* u1, const float* u2,
                                       int next_l, int R) {
    if (next_l < Rk.layer_end) {
      const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
      const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
      if (nlw.ffn_kind == model::FfnKind::MoE) {
        kern::launch_m5_wide_res_write_dual_read_rmsnorm(
            Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
            nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm,
            rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
      } else {
        kern::launch_m5_wide_res_write_read_rmsnorm(
            Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
            rms_eps, Rk.d_x_mix, R, D, Rk.stream);
      }
    } else if (next_l < hp.n_layer) {
      // End of Stage 0 (next_l == pp_split): commit wide residual into d_streams for PP handoff!
      kern::launch_m5_wide_res_write(
          Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2, R, D, Rk.stream);
    } else {
      kern::launch_m5_wide_res_write_read_rmsnorm(
          Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
          Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm,
          rms_eps, Rk.d_h_final, R, D, Rk.stream);
    }
  }

  // ---- MTP KV-Only Warmup (CUDA-Graph-accelerated for commit_chains & decode, eager fallback for prefill!) ----
  void mtp_warmup_kv_pairs_graph(FastPassKind gkind, const std::vector<int32_t>& tokens,
                                 const std::vector<int32_t>& slot_ids,
                                 const std::vector<int32_t>& mtp_pos_ids) {
    const int R = static_cast<int>(tokens.size());
    if (!mtp_mf || R <= 0) return;
    const int r_beg = s1_beg();
    const int r_end = tp_end();
    if (warmup_h2d_inflight) {
      for (int r = r_beg; r < r_end; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].warmup_h2d_done));
      }
      warmup_h2d_inflight = false;
    }
    const GraphKey key{static_cast<int>(gkind), R, 0, 0, 0, 0};
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
      GraphEntry entry{};
      const bool det = det_mode();
      try {
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaStreamSynchronize(Rk.stream));
          VX_CK(cudaStreamBeginCapture(Rk.stream, cudaStreamCaptureModeThreadLocal));
          cudaGraph_t g = nullptr;
          try {
            const float* h_prev = Rk.d_h_final_ver;
            if (gkind == FastPassKind::MtpWarmupSlot) {
              kern::launch_m5_gather_rows(Rk.d_slot_h_final, Rk.d_slot_ids, Rk.d_h_final, R, D, Rk.stream);
              h_prev = Rk.d_h_final;
            }
            kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, h_prev, Rk.mtp.norm_h,
                                            rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                                   R, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.attn_k.type, Rk.mtp.mqa.attn_k.ptr, Rk.d_x_mix, Rk.d_k_mqa,
                                   R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.attn_v.type, Rk.mtp.mqa.attn_v.ptr, Rk.d_x_mix, Rk.d_v_mqa,
                                   R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.idx_k.type, Rk.mtp.mqa.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                                   R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_layernorm(Rk.d_k_idx_raw, Rk.mtp.mqa.idx_k_norm_w, Rk.mtp.mqa.idx_k_norm_b, ln_eps,
                                      Rk.d_k_idx, R, idx_D, Rk.stream);
            kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                                      Rk.d_mtp_kv_k, Rk.d_mtp_kv_v, Rk.d_mtp_idx_k,
                                      Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, 1, 0, kv_is_f32, Rk.stream);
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
      } catch (...) {
        for (int r = r_beg; r < r_end; ++r) {
          if (entry.exec[r]) {
            (void)cudaSetDevice(ranks[static_cast<size_t>(r)].dev);
            cudaGraphExecDestroy(entry.exec[r]);
            entry.exec[r] = nullptr;
          }
        }
        throw;
      }
      it = graph_cache.emplace(key, entry).first;
    }

    for (int i = 0; i < R; ++i) {
      int32_t tok = tokens[static_cast<size_t>(i)];
      if (tok < 0 || tok >= V) tok = 0;
      const uint8_t* row_p = h_tok_embd + static_cast<size_t>(tok) * static_cast<size_t>(tok_embd_row_bytes);
      float* dst = h_warmup_emb_pinned + static_cast<size_t>(i) * D;
      if (tok_embd_type == static_cast<uint32_t>(GgmlType::F32)) {
        std::memcpy(dst, row_p, static_cast<size_t>(D) * sizeof(float));
      } else {
        quant::dequant_row(tok_embd_type, row_p, dst, D);
      }
    }
    int32_t* wm_sids = h_warmup_meta_pinned;
    int32_t* wm_pids = h_warmup_meta_pinned + kLl8MaxRows;
    std::memcpy(wm_sids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    std::memcpy(wm_pids, mtp_pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    const size_t emb_bytes = static_cast<size_t>(R) * D * sizeof(float);
    const GraphEntry& entry = it->second;
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_emb, h_warmup_emb_pinned, emb_bytes, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, wm_sids, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, wm_pids, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.warmup_h2d_done, Rk.stream));
      VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
    }
    warmup_h2d_inflight = true;
  }

  void mtp_warmup_kv_pairs(const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& slot_ids,
                           const std::vector<int32_t>& mtp_pos_ids,
                           const float* const* h_prev_per_rank) {
    if (!mtp_mf || tokens.empty()) return;
    const int R = static_cast<int>(tokens.size());
    const int r_beg = s1_beg();
    const int r_end = tp_end();
    gather_embeddings_to_gpus(tokens, r_beg, r_end, pp_hybrid);
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, mtp_pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      const bool det = det_mode();
      kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, h_prev_per_rank[r], Rk.mtp.norm_h,
                                      rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                             R, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.attn_k.type, Rk.mtp.mqa.attn_k.ptr, Rk.d_x_mix, Rk.d_k_mqa,
                             R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.attn_v.type, Rk.mtp.mqa.attn_v.ptr, Rk.d_x_mix, Rk.d_v_mqa,
                             R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.idx_k.type, Rk.mtp.mqa.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                             R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_layernorm(Rk.d_k_idx_raw, Rk.mtp.mqa.idx_k_norm_w, Rk.mtp.mqa.idx_k_norm_b, ln_eps,
                                Rk.d_k_idx, R, idx_D, Rk.stream);
      kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                                Rk.d_mtp_kv_k, Rk.d_mtp_kv_v, Rk.d_mtp_idx_k,
                                Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, 1, 0, kv_is_f32, Rk.stream);
    }
  }

  // ---- Unified Trunk Forward Pass (Stage-aware: supports both single-stage TP+EP and 1+4 PP-Hybrid!) ----
  enum class RunMode { Decode, Verify, Prefill };

  // Executes trunk layers [l_beg, l_end) on ranks [r_beg, r_end) (assumes d_streams and metadata are already ready!).
  void run_trunk_stage_body(int stage_id, RunMode mode, int R, int max_kv_len, int n_chains,
                            int pf_slot, int pf_pos0) {
    const int r_beg = (pp_hybrid && stage_id == 1) ? 1 : 0;
    const int r_end = (pp_hybrid && stage_id == 0) ? 1 : tp_end();
    const int l_beg = ranks[static_cast<size_t>(r_beg)].layer_beg;
    const int l_end = ranks[static_cast<size_t>(r_beg)].layer_end;
    const bool is_final_stage = ranks[static_cast<size_t>(r_beg)].owns_head_and_mtp;
    const int prof_r = s1_beg();

    bool next_attn_ready = false;
    bool final_ready = false;
    for (int l = l_beg; l < l_end; ++l) {
      const bool is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
      const model::FfnKind fk = ffn_kinds[static_cast<size_t>(l)];

      // 1. Wide Residual Reader(s) from streams_pre (skipped when fused with previous layer's WideResWrite!)
      if (!next_attn_ready) {
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == prof_r) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;
          if (fk == model::FfnKind::MoE) {
            kern::launch_m5_wide_res_dual_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                lw.sc_read_w[0], lw.sc_read_w[1], lw.sc_read_w[2], lw.moe.sc_norm,
                rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
          } else {
            kern::launch_m5_wide_res_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                rms_eps, Rk.d_x_mix, R, D, Rk.stream);
          }
          if (prof_on && r == prof_r) prof_end(prof.wide_res);
        }
      }
      next_attn_ready = false;

      // 2. Mixer (GDP or Sparse MQA+DSA)
      const bool det = det_mode();
      if (is_gdp) {
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const GdpLayerWeights& g = lw.gdp;
          const int conv_C = Rk.H_l * 704;

          if (prof_on && r == prof_r) prof_begin();
          if (g.qkv_gate_fused) {
            kern::launch_m5_linear_split2(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix,
                                          Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
                                          R, conv_C, Rk.H_l * 768, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          } else {
            if (g.qkv_fused) {
              kern::launch_m5_linear(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix, Rk.d_qkv,
                                     R, conv_C, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            } else {
              kern::launch_m5_linear(&Rk.cublas, g.attn_q.type, g.attn_q.ptr, Rk.d_x_mix, Rk.d_qkv,
                                     R, Rk.H_l * 128, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
              kern::launch_m5_linear(&Rk.cublas, g.attn_k.type, g.attn_k.ptr, Rk.d_x_mix, Rk.d_qkv + Rk.H_l * 128,
                                     R, Rk.H_l * 384, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
              kern::launch_m5_linear(&Rk.cublas, g.attn_v.type, g.attn_v.ptr, Rk.d_x_mix, Rk.d_qkv + Rk.H_l * 512,
                                     R, Rk.H_l * 192, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            }
            kern::launch_m5_linear(&Rk.cublas, g.attn_gate.type, g.attn_gate.ptr, Rk.d_x_mix, Rk.d_z_gate,
                                   R, Rk.H_l * 64, D, D, Rk.H_l * 64, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          }
          if (g.ab_fused) {
            kern::launch_m5_linear_split2(&Rk.cublas, g.ab_w.type, g.ab_w.ptr, Rk.d_x_mix,
                                          Rk.d_a_buf, Rk.H_l, Rk.d_b_buf, Rk.H_l * 3,
                                          R, Rk.H_l, Rk.H_l * 4, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          } else {
            kern::launch_m5_linear(&Rk.cublas, g.ssm_alpha.type, g.ssm_alpha.ptr, Rk.d_x_mix, Rk.d_a_buf,
                                   R, Rk.H_l, D, D, Rk.H_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, g.ssm_beta.type, g.ssm_beta.ptr, Rk.d_x_mix, Rk.d_b_buf,
                                   R, Rk.H_l * 3, D, D, Rk.H_l * 3, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          }
          if (prof_on && r == prof_r) prof_end(prof.gdp_proj);

          if (prof_on && r == prof_r) prof_begin();
          if (mode == RunMode::Decode) {
            kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                            Rk.n_gdp_local, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, 1, Rk.n_gdp_local, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R);
          } else if (mode == RunMode::Verify) {
            kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_conv_ver,
                                            Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, conv_C,
                                            Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, Rk.d_gdp_S_ver, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, false, Rk.d_u_gdp, Rk.stream, R);
          } else {  // Prefill (single slot pf_slot, R tokens)
            float* conv_slot = Rk.d_gdp_conv + (static_cast<size_t>(pf_slot) * Rk.n_gdp_local + lw.mixer_idx) * 3 * conv_C;
            kern::launch_m5_gdp_conv_prefill(Rk.d_qkv, g.conv_w, conv_slot, R, conv_C, Rk.d_qkv_conv, Rk.stream);
            if (R > 8 && !det) {
              ensure_wy_scratch(Rk, R);
              float* S_slot = Rk.d_gdp_S + (static_cast<size_t>(pf_slot) * Rk.n_gdp_local + lw.mixer_idx) * Rk.H_l * 64 * 128;
              kern::launch_m5_gdp_prefill_wy(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                             g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min,
                                             R, Rk.H_l, S_slot, Rk.d_wy_ws, Rk.d_u_gdp, Rk.stream);
            } else {
              kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                              g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                              Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                              1, R, Rk.n_gdp_local, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R);
            }
          }
          if (prof_on && r == prof_r) prof_end(prof.gdp_ssm);

          if (prof_on && r == prof_r) prof_begin();
          kern::launch_m5_linear(&Rk.cublas, g.ssm_out.type, g.ssm_out.ptr, Rk.d_u_gdp, Rk.d_ar_buf,
                                 R, D, Rk.H_l * 64, Rk.H_l * 64, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          if (prof_on && r == prof_r) prof_end(prof.gdp_proj);
        }
        allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
      } else {
        run_mqa_dsa(R, max_kv_len, mode == RunMode::Prefill, pf_slot, pf_pos0, 0, l, false, r_beg, r_end, stage_id);
      }

      // 3. Mixer Wide Residual Writer fused with FFN Reader (or next layer / boundary / final readout if FfnKind::None!)
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (prof_on && r == prof_r) prof_begin();
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        if (fk == model::FfnKind::DenseReLU2) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        } else if (fk == model::FfnKind::MoE) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        } else {
          enqueue_wide_res_write_and_next(Rk, lw.attn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
        }
        if (prof_on && r == prof_r) prof_end(prof.wide_res);
      }
      if (fk == model::FfnKind::None) {
        if (l + 1 < l_end) next_attn_ready = true;
        else if (l + 1 == hp.n_layer) final_ready = true;
      }

      // 4. FFN (None, DenseReLU2, or Latent Shortcut MoE)
      if (fk == model::FfnKind::DenseReLU2) {
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == prof_r) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          kern::launch_m5_linear(&Rk.cublas, lw.dense.ffn_up.type, lw.dense.ffn_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                                 R, Rk.F_l, D, D, Rk.F_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.F_l, clamp_c, Rk.stream);
          kern::launch_m5_linear(&Rk.cublas, lw.dense.ffn_down.type, lw.dense.ffn_down.ptr, Rk.d_ff_h, Rk.d_ar_buf,
                                 R, D, Rk.F_l, Rk.F_l, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          if (prof_on && r == prof_r) prof_end(prof.dense_ffn);
        }
        allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == prof_r) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
          if (prof_on && r == prof_r) prof_end(prof.wide_res);
        }
        if (l + 1 < l_end) next_attn_ready = true;
        else if (l + 1 == hp.n_layer) final_ready = true;
      } else if (fk == model::FfnKind::MoE) {
        run_latent_moe(R, l, false, r_beg, r_end, stage_id);
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == prof_r) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
          if (prof_on && r == prof_r) prof_end(prof.wide_res);
        }
        if (l + 1 < l_end) next_attn_ready = true;
        else if (l + 1 == hp.n_layer) final_ready = true;
      }

      if (!pp_hybrid && dflash2_sess && d_dflash2_tap_buf && l < hp.n_layer - 1) {
        const int tslot = d2_tap_slot_for_layer(l);
        if (tslot >= 0) {
          RankCtx& R0 = ranks[0];
          VX_CK(cudaSetDevice(R0.dev));
          kern::launch_m5_tap_readout_f16(R0.d_streams, R0.readout_w[0], R0.readout_w[1], R0.readout_w[2],
                                          d_dflash2_tap_buf, tslot, d2_tap_row_layers, R, D, R0.stream);
          if (tslot == spec::dflash2::kNumTapLayers - 1 && mode == RunMode::Verify) {
            spec::dflash2::enqueue_l45_signal(dflash2_sess, R0.stream);
          }
        }
      }

      if (trace_on) {
        const std::string tag = std::format("blk.{}", l);
        trace_streams_row0(tag.c_str(), stage_id);
      }
    }

    // 5. Final Readout -> d_h_final [R, D] (ONLY on final stage; skipped when fused with last layer's WideResWrite!)
    if (is_final_stage) {
      if (!final_ready) {
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                                Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
        }
      }
      if (!pp_hybrid && dflash2_sess && d_dflash2_tap_buf) {
        RankCtx& R0 = ranks[0];
        const int final_slot = d2_tap_slot_for_layer(hp.n_layer - 1);
        if (final_slot >= 0) {
          VX_CK(cudaSetDevice(R0.dev));
          kern::launch_m5_tap_copy_f16(R0.d_h_final, d_dflash2_tap_buf, final_slot,
                                       d2_tap_row_layers, R, D, R0.stream);
          if (final_slot == spec::dflash2::kNumTapLayers - 1 && mode == RunMode::Verify) {
            spec::dflash2::enqueue_l45_signal(dflash2_sess, R0.stream);
          }
        }
        if (d2_tap_row_layers > spec::dflash2::kNumTapLayers) {
          VX_CK(cudaSetDevice(R0.dev));
          kern::launch_m5_tap_copy_f16(R0.d_h_final, d_dflash2_tap_buf, spec::dflash2::kNumTapLayers,
                                       d2_tap_row_layers, R, D, R0.stream);
        }
      }
      if (prof_on) {
        prof.calls += 1;
        if (mode == RunMode::Prefill || prof.calls >= 8) {
          const char* tag = (mode == RunMode::Prefill) ? "prefill" : (mode == RunMode::Verify ? "verify" : "decode");
          prof_print(tag);
        }
      }
    }
  }

  void run_trunk_chunk(RunMode mode, const std::vector<int32_t>& tokens,
                       const std::vector<int32_t>& slot_ids, const std::vector<int32_t>& pos_ids,
                       const std::vector<int32_t>& chain_slots, const std::vector<int32_t>& chain_offs,
                       const std::vector<int32_t>& chain_lens, int pf_slot, int pf_pos0) {
    const int R = static_cast<int>(tokens.size());
    int max_kv_len = 1;
    for (int32_t p : pos_ids) max_kv_len = std::max(max_kv_len, p + 1);

    gather_embeddings_to_gpus(tokens, 0, s0_end(), false);

    const int n_chains = static_cast<int>(chain_slots.size());
    const int r_tp_end = tp_end();
    begin_ll8_pass();
    for (int r = 0; r < r_tp_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      if (n_chains > 0) {
        VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, chain_slots.data(), static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, chain_offs.data(), static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, chain_lens.data(), static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      if (!pp_hybrid || r == 0) {
        kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
      }
    }
    trace_streams_row0("embed", 0);

    if (!pp_hybrid) {
      run_trunk_stage_body(0, mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
    } else {
      run_trunk_stage_body(0, mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
      handoff_s0_to_s1_direct(R);
      run_trunk_stage_body(1, mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
    }
  }

  // ---- Slot Lifecycle ----
  int open_slot() {
    for (int s = 0; s < cfg.max_requests; ++s) {
      if (!slots[static_cast<size_t>(s)].active) {
        slots[static_cast<size_t>(s)] = {true, 0, 0, 0, false};
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          if (Rk.n_gdp_local <= 0) continue;
          VX_CK(cudaSetDevice(Rk.dev));
          const size_t s_bytes = static_cast<size_t>(Rk.n_gdp_local) * Rk.H_l * 64 * 128 * sizeof(float);
          const size_t c_bytes = static_cast<size_t>(Rk.n_gdp_local) * 3 * Rk.H_l * 704 * sizeof(float);
          VX_CK(cudaMemsetAsync(Rk.d_gdp_S + static_cast<size_t>(s) * Rk.n_gdp_local * Rk.H_l * 64 * 128, 0, s_bytes, Rk.stream));
          VX_CK(cudaMemsetAsync(Rk.d_gdp_conv + static_cast<size_t>(s) * Rk.n_gdp_local * 3 * Rk.H_l * 704, 0, c_bytes, Rk.stream));
        }
        if (dflash2_sess) spec::dflash2::reset_req(dflash2_sess, s);
        return s;
      }
    }
    return -1;
  }

  void close_slot(int slot) {
    if (slot >= 0 && slot < cfg.max_requests) {
      slots[static_cast<size_t>(slot)] = {false, 0, 0, 0, false};
      if (dflash2_sess) spec::dflash2::reset_req(dflash2_sess, slot);
    }
  }

  // ---- Prefill ----
  void prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
               std::vector<float>* logits_out, int32_t* argmax_out,
               bool want_all_logits, std::vector<std::vector<float>>* all_logits_out) {
    if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
      fail_request(slot, "mistral5: invalid slot {}", slot);
    }
    if (tokens.empty()) return;
    SlotMeta& sm = slots[static_cast<size_t>(slot)];
    if (sm.pos + static_cast<int>(tokens.size()) > cfg.max_context) {
      fail_request(slot, "mistral5: prompt exceeds max_context ({} + {} > {})", sm.pos, tokens.size(), cfg.max_context);
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (want_all_logits && all_logits_out) all_logits_out->clear();

    const int n_tot = static_cast<int>(tokens.size());
    const int r_s1 = s1_beg();
    int32_t last_am = -1;

    // 2-Stage Double-Buffered Pipelined Prefill for True 1+4 PP-Hybrid:
    // Stage 0 (PCIe GPU 0) processes micro-chunk k+1 in parallel while Stage 1 (4x NVLink) processes micro-chunk k!
    const int pp_mc = pp_hybrid ? std::min({cfg.prefill_chunk, pp_prefill_chunk, pp_buf_rows}) : 0;
    if (pp_hybrid && !want_all_logits && n_tot > pp_mc) {
      int k_idx = 0;
      for (int c0 = 0; c0 < n_tot; c0 += pp_mc, ++k_idx) {
        const int cb = std::min(pp_mc, n_tot - c0);
        const bool is_last_chunk = (c0 + cb == n_tot);
        const int pos0 = sm.pos;
        const int b = k_idx & 1;

        // Wait until Stage 1 finished reading parity `b` from 2 chunks ago (fires at chunk k-2's START -> 0ms stall!).
        if (pp_s1_read_inflight[b]) {
          for (int r = r_s1; r < W; ++r) {
            VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
            VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].pp_s1_read_done[b]));
          }
          pp_s1_read_inflight[b] = false;
        }

        std::vector<int32_t> c_toks(tokens.begin() + c0, tokens.begin() + c0 + cb);
        for (int i = 0; i < cb; ++i) {
          h_pp_sids[b][i] = slot;
          h_pp_pids[b][i] = pos0 + i;
        }
        h_pp_ch[b][0] = slot;
        h_pp_ch[b][1] = 0;
        h_pp_ch[b][2] = cb;
        const int max_kv_len = pos0 + cb;

        // 1. Stage 0 (GPU 0): embeddings + pinned metadata + layers [0..pp_split)
        gather_embeddings_to_gpus(c_toks, 0, 1, false);
        {
          RankCtx& R0 = ranks[0];
          VX_CK(cudaSetDevice(R0.dev));
          VX_CK(cudaMemcpyAsync(R0.d_slot_ids, h_pp_sids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, R0.stream));
          VX_CK(cudaMemcpyAsync(R0.d_pos_ids, h_pp_pids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, R0.stream));
          VX_CK(cudaMemcpyAsync(R0.d_chain_slots, h_pp_ch[b] + 0, sizeof(int32_t), cudaMemcpyHostToDevice, R0.stream));
          VX_CK(cudaMemcpyAsync(R0.d_chain_offs, h_pp_ch[b] + 1, sizeof(int32_t), cudaMemcpyHostToDevice, R0.stream));
          VX_CK(cudaMemcpyAsync(R0.d_chain_lens, h_pp_ch[b] + 2, sizeof(int32_t), cudaMemcpyHostToDevice, R0.stream));
          kern::launch_m5_init_streams(R0.d_emb, R0.d_streams, cb, D, R0.stream);
        }
        run_trunk_stage_body(0, RunMode::Prefill, cb, max_kv_len, 1, slot, pos0);

        // 2. Stage 1 pre-chunk MTP warmup (if MTP loaded and previous chunk produced h_final)
        if (mtp_mf && sm.has_h_final && pos0 > 0) {
          const float* h_prevs[kMaxWorld] = {};
          for (int r = r_s1; r < W; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(slot) * D;
          }
          mtp_warmup_kv_pairs({c_toks[0]}, {slot}, {pos0 - 1}, h_prevs);
        }

        // 3. Stage 1 pinned metadata upload BEFORE handoff_s0_to_s1_pipe records pp_s1_read_done[b]!
        begin_ll8_pass();
        for (int r = r_s1; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, h_pp_sids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, h_pp_pids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, h_pp_ch[b] + 0, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, h_pp_ch[b] + 1, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, h_pp_ch[b] + 2, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        }

        // 4. Async double-buffered Stage 0 -> Stage 1 PCIe push + 3x NVLink fanout!
        handoff_s0_to_s1_pipe(cb, b, k_idx >= 2);

        // 5. Stage 1 (4x NVLink): layers [pp_split..n_layer) + Final Readout!
        run_trunk_stage_body(1, RunMode::Prefill, cb, max_kv_len, 1, slot, pos0);

        if (mtp_mf && cb > 1) {
          std::vector<int32_t> mt(c_toks.begin() + 1, c_toks.end());
          std::vector<int32_t> ms(static_cast<size_t>(cb - 1), slot);
          std::vector<int32_t> mp(static_cast<size_t>(cb - 1));
          for (int i = 0; i < cb - 1; ++i) mp[static_cast<size_t>(i)] = pos0 + i;
          const float* h_prevs[kMaxWorld] = {};
          for (int r = r_s1; r < W; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final;
          mtp_warmup_kv_pairs(mt, ms, mp, h_prevs);
        }

        if (mtp_mf || is_last_chunk) {
          for (int r = r_s1; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                                  Rk.d_h_final + static_cast<size_t>(cb - 1) * D,
                                  static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
          }
        }
        sm.pos += cb;
        sm.mtp_kv_pos = std::max(0, sm.pos - 1);
        sm.has_h_final = true;

        if (is_last_chunk && (want_last_logits || argmax_out != nullptr)) {
          const float* h_ptrs[kMaxWorld] = {};
          for (int r = r_s1; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final + static_cast<size_t>(cb - 1) * D;
          std::vector<int32_t> ams;
          std::vector<std::vector<float>> last_lg;
          run_lm_head(h_ptrs, 1, want_last_logits, ams, want_last_logits ? &last_lg : nullptr);
          last_am = ams[0];
          if (want_last_logits && logits_out) *logits_out = std::move(last_lg[0]);
        }
      }
      if (argmax_out) *argmax_out = last_am;
      st.prefill_tokens += static_cast<uint64_t>(n_tot);
      st.prefill_ms += ms_since(t0);
      return;
    }

    const int chunk = pp_hybrid ? std::min(cfg.prefill_chunk, pp_buf_rows) : cfg.prefill_chunk;
    const int r_end = tp_end();
    for (int c0 = 0; c0 < n_tot; c0 += chunk) {
      const int cb = std::min(chunk, n_tot - c0);
      const bool is_last_chunk = (c0 + cb == n_tot);
      const int pos0 = sm.pos;

      std::vector<int32_t> c_toks(tokens.begin() + c0, tokens.begin() + c0 + cb);
      std::vector<int32_t> c_slots(static_cast<size_t>(cb), slot);
      std::vector<int32_t> c_pos(static_cast<size_t>(cb));
      for (int i = 0; i < cb; ++i) c_pos[static_cast<size_t>(i)] = pos0 + i;
      const std::vector<int32_t> ch_s{slot}, ch_o{0}, ch_l{cb};

      // If MTP loaded and slot already had a previous h_final (from earlier chunk), warm up MTP KV for (c_toks[0], prev_h_final) at pos0 - 1!
      if (mtp_mf && sm.has_h_final && pos0 > 0) {
        const float* h_prevs[kMaxWorld] = {};
        for (int r = r_s1; r < r_end; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(slot) * D;
        mtp_warmup_kv_pairs({c_toks[0]}, {slot}, {pos0 - 1}, h_prevs);
      }

      if (dflash2_sess) spec::dflash2::on_window_disarm(dflash2_sess, false);
      run_trunk_chunk(RunMode::Prefill, c_toks, c_slots, c_pos, ch_s, ch_o, ch_l, slot, pos0);
      if (dflash2_sess && d_dflash2_tap_buf) {
        spec::dflash2::on_commit(dflash2_sess, slot, d_dflash2_tap_buf,
                                 nullptr, c_pos.data(), c_toks.data(), cb,
                                 /*is_prefill=*/true, ranks[0].stream);
      }

      // Warm up MTP KV for pairs (c_toks[1..cb-1], d_h_final[0..cb-2]) at positions pos0 .. pos0 + cb - 2!
      if (mtp_mf && cb > 1) {
        std::vector<int32_t> mt(c_toks.begin() + 1, c_toks.end());
        std::vector<int32_t> ms(static_cast<size_t>(cb - 1), slot);
        std::vector<int32_t> mp(static_cast<size_t>(cb - 1));
        for (int i = 0; i < cb - 1; ++i) mp[static_cast<size_t>(i)] = pos0 + i;
        const float* h_prevs[kMaxWorld] = {};
        for (int r = r_s1; r < r_end; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final;
        mtp_warmup_kv_pairs(mt, ms, mp, h_prevs);
      }

      // Save last token's h_final into slot.d_slot_h_final
      for (int r = r_s1; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                              Rk.d_h_final + static_cast<size_t>(cb - 1) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }
      sm.pos += cb;
      sm.mtp_kv_pos = std::max(0, sm.pos - 1);
      sm.has_h_final = true;

      if (want_all_logits && all_logits_out) {
        const float* h_ptrs[kMaxWorld] = {};
        for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
        std::vector<int32_t> ams;
        std::vector<std::vector<float>> chunk_lg;
        run_lm_head(h_ptrs, cb, true, ams, &chunk_lg);
        last_am = ams.back();
        for (auto& row_lg : chunk_lg) all_logits_out->push_back(std::move(row_lg));
        if (is_last_chunk && want_last_logits && logits_out && !all_logits_out->empty()) {
          *logits_out = all_logits_out->back();
        }
      } else if (is_last_chunk && (want_last_logits || argmax_out != nullptr)) {
        const float* h_ptrs[kMaxWorld] = {};
        for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final + static_cast<size_t>(cb - 1) * D;
        std::vector<int32_t> ams;
        std::vector<std::vector<float>> last_lg;
        run_lm_head(h_ptrs, 1, want_last_logits, ams, want_last_logits ? &last_lg : nullptr);
        last_am = ams[0];
        if (want_last_logits && logits_out) *logits_out = std::move(last_lg[0]);
      }
    }

    if (argmax_out) *argmax_out = last_am;
    st.prefill_tokens += static_cast<uint64_t>(n_tot);
    st.prefill_ms += ms_since(t0);
  }

  // ---- Per-Rank Full Fast Forward Pass (ZERO Host Syncs, 100% CUDA-Graph Capturable!) ----
  void enqueue_mqa_dsa_rank(int r, int R, bool need_sparse, int n_kv_layers, int kv_l, bool is_mtp,
                            const int32_t* pos_ids_override = nullptr) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const int32_t* pids = pos_ids_override ? pos_ids_override : Rk.d_pos_ids;
    const MqaLayerWeights& m = is_mtp ? Rk.mtp.mqa : Rk.layers[static_cast<size_t>(kv_l)].mqa;
    const int eff_kv_l = is_mtp ? 0 : Rk.layers[static_cast<size_t>(kv_l)].mixer_idx;
    void* kv_k_pool = is_mtp ? Rk.d_mtp_kv_k : Rk.d_kv_k;
    void* kv_v_pool = is_mtp ? Rk.d_mtp_kv_v : Rk.d_kv_v;
    void* idx_k_pool = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;

    const bool det = det_mode();
    kern::launch_m5_linear(&Rk.cublas, m.attn_q.type, m.attn_q.ptr, Rk.d_x_mix, Rk.d_q_mqa,
                           R, Rk.Q_l * 256, D, D, Rk.Q_l * 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.attn_k.type, m.attn_k.ptr, Rk.d_x_mix, Rk.d_k_mqa,
                           R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.attn_v.type, m.attn_v.ptr, Rk.d_x_mix, Rk.d_v_mqa,
                           R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.idx_k.type, m.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                           R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                              Rk.d_k_idx, R, idx_D, Rk.stream);
    kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                              kv_k_pool, kv_v_pool, idx_k_pool,
                              Rk.d_slot_ids, pids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                              kv_is_f32, Rk.stream);

    const int32_t* sparse_ptr = nullptr;
    if (need_sparse) {
      kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                                Rk.d_q_ln, R, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.idx_q_b.type, m.idx_q_b.ptr, Rk.d_q_ln, Rk.d_idx_q,
                             R, idx_H * idx_D, D, D, idx_H * idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.idx_proj.type, m.idx_proj.ptr, Rk.d_x_mix, Rk.d_idx_w,
                             R, idx_H, D, D, idx_H, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_dsa_topk(Rk.d_idx_q, Rk.d_idx_w, idx_k_pool,
                               Rk.d_slot_ids, pids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                               idx_H, idx_D, idx_topk, kv_is_f32,
                               Rk.d_idx_scores_graph, Rk.d_idx_topk_graph, Rk.stream);
      sparse_ptr = Rk.d_idx_topk_graph;
    }

    // Fixed split count (1 in reproducible/exact mode; 8 when sparse or >= 1024, 4 otherwise -> graph-invariant!)
    const int fixed_sp = det ? 1 : (need_sparse ? 8 : 4);
    kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_k_pool, kv_v_pool,
                               Rk.d_slot_ids, pids, sparse_ptr, idx_topk,
                               R, Rk.Q_l, cfg.max_context, n_kv_layers, eff_kv_l,
                               idx_topk, kv_is_f32, Rk.d_split_attn, Rk.d_attn_out, Rk.stream, fixed_sp);
    kern::launch_m5_linear(&Rk.cublas, m.attn_output.type, m.attn_output.ptr, Rk.d_attn_out, Rk.d_ar_buf,
                           R, D, Rk.Q_l * 256, Rk.Q_l * 256, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
  }

  void enqueue_mtp_single_step_rank(int r, int R, bool use_trunk_h, bool need_sparse,
                                    const int32_t* pos_ids_override, int& sync_id) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const bool det = det_mode();
    const float* h_pool = use_trunk_h ? Rk.d_slot_h_final : Rk.d_slot_h_mtp;
    kern::launch_m5_gather_rows(h_pool, Rk.d_slot_ids, Rk.d_h_final, R, D, Rk.stream);
    kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, Rk.d_h_final, Rk.mtp.norm_h,
                                    rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                           R, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);

    enqueue_mqa_dsa_rank(r, R, need_sparse, 1, 0, true, pos_ids_override);
    if (Rk.s_world > 1) {
      if (sync_id >= 256) {
        kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
        sync_id = 0;
      }
      const int sid = sync_id++;
      kern::launch_m5_ll8_allreduce(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                    Rk.d_ar_buf, static_cast<int64_t>(R) * D, Rk.stream, ll8_pack_mode);
    }

    kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(R) * D, Rk.stream);
    kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
    kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, R, D, Rk.stream);

    enqueue_resident_moe_rank(r, R, 0, true, true, sync_id);

    const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
    kern::launch_m5_add2(Rk.d_mtp_x, Rk.d_mtp_res, Rk.d_u_routed, u_sh, static_cast<int64_t>(R) * D, Rk.stream);
    kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.final_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
    kern::launch_m5_scatter_rows(Rk.d_h_final, Rk.d_slot_ids, Rk.d_slot_h_mtp, R, D, Rk.stream);
  }

  void enqueue_fast_pass_rank(int r, FastPassKind kind, int R, int n_chains, bool need_sparse,
                              bool want_logits, bool has_mask) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const bool det = det_mode();
    if (Rk.is_ep_aux) {
      // Dedicated CUDA-Graph loop for PCIe Routed-MoE Co-Processor rank (Decode, Verify, MtpChainVerify).
      // Spins on 7.5 KB Direct-PUSH ring from ranks[0], computes its 112/512 routed experts in parallel with
      // 4x NVLink Shared+Local MoE, and pushes back exact FP32 z_out!
      static_assert(sizeof(kern::VtqAct128) == 36 * sizeof(uint32_t), "VtqAct128 u32 stride mismatch");
      kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
      const int n_cells = R * K_top;
      const int n_xq_u32 = R * (D_lat >> 7) * 36;
      const bool decode_fast = det || (R < vtq_grouped_min_r);
      int ep_sid = 0;
      for (int l = 0; l < hp.n_layer; ++l) {
        if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
        if (ep_sid >= 256) {
          kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
          ep_sid = 0;
        }
        const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
        const int ng_max = std::min(n_cells, m.E_l);
        kern::launch_m5_ep_aux_recv_in(Rk.d_ep_in_ring, Rk.ep_aux_ring_is_host,
                                       Rk.d_ep_epoch, ep_sid, ep_in_stride,
                                       Rk.d_top_ids, Rk.d_top_w, Rk.d_z_xq,
                                       n_cells, n_xq_u32, Rk.d_ar_buf, R * D_lat, Rk.stream);
        kern::launch_m5_moe_bucket_resident(
            Rk.d_top_ids, Rk.d_top_w, R, K_top, m.e0, m.E_l,
            m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
            Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
            Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.stream);
        kern::launch_m5_moe_vtq_up(m.vtype_up, ng_max, D_lat, exp_ff, cfg.exact_mode,
                                   Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                   Rk.d_z_xq, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast);
        kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, n_cells, exp_ff, clamp_c,
                                                Rk.stream, Rk.d_exp_counts);
        if (det) {
          kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, false,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_hq, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast);
          kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, n_cells, R, D_lat,
                                           Rk.d_ar_buf, Rk.stream, Rk.d_exp_counts);
        } else {
          kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_hq, Rk.d_ar_buf, Rk.stream, Rk.d_exp_counts, decode_fast);
        }
        kern::launch_m5_ep_aux_push_out(Rk.d_ep_out_ring_tx, Rk.d_ep_epoch, ep_sid, ep_out_stride,
                                        Rk.d_ar_buf, R * D_lat, /*pack_bf16=*/false, Rk.stream);
        ++ep_sid;
      }
      return;
    }
    int sync_id = 0;
    if (Rk.s_world > 1) kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);

    if (kind == FastPassKind::MtpChain) {
      const int depth = R;
      const bool write_emb_ver = want_logits;  // Reuse want_logits flag for PP-Hybrid MtpChain->Verify Graph A!
      for (int s = 0; s < depth; ++s) {
        enqueue_mtp_single_step_rank(r, 1, s == 0, need_sparse, Rk.d_mtp_pos_ids, sync_id);
        if (Rk.lm_head.type == kern::kM5TypeQ8S &&
            kern::launch_m5_lm_head_q8s_argmax(Rk.lm_head.ptr, Rk.d_h_final, 1, Rk.V_l, Rk.v0, D,
                                               Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                               Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, nullptr, 0,
                                               Rk.d_lm_blk_zsum, Rk.d_argmax_zsum)) {
        } else {
          kern::launch_m5_linear(&Rk.cublas, Rk.lm_head.type, Rk.lm_head.ptr, Rk.d_h_final, Rk.d_logits,
                                 1, Rk.V_l, D, D, Rk.V_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          kern::launch_m5_argmax(Rk.d_logits, 1, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                 Rk.stream, nullptr, 0, Rk.d_argmax_zsum);
        }
        int bsid = 0;
        if (Rk.s_world > 1) {
          if (sync_id >= 256) {
            kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
            sync_id = 0;
          }
          bsid = sync_id++;
        }
        const bool has_next = (s + 1 < depth);
        float* emb_ver_dst = (write_emb_ver && Rk.s_rank == 0) ? (Rk.d_emb_ver + static_cast<size_t>(s + 1) * D) : nullptr;
        kern::launch_m5_ll8_mtp_step_bridge(
            ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, bsid, ll8_stride,
            Rk.d_argmax_val, Rk.d_argmax_idx, Rk.d_argmax_zsum,
            s, has_next, Rk.d_mtp_chain_toks, Rk.d_mtp_chain_probs, Rk.d_mtp_pos_ids,
            Rk.d_tok_embd, tok_embd_type, static_cast<size_t>(tok_embd_row_bytes), V, D,
            has_next ? Rk.d_emb : nullptr, emb_ver_dst, Rk.stream);
      }
      if (Rk.s_rank == 0) {
        VX_CK(cudaMemcpyAsync(Rk.h_mtp_chain_toks, Rk.d_mtp_chain_toks,
                              static_cast<size_t>(depth) * sizeof(int32_t), cudaMemcpyDeviceToHost, Rk.stream));
        if (!write_emb_ver) {
          VX_CK(cudaMemcpyAsync(Rk.h_mtp_chain_probs, Rk.d_mtp_chain_probs,
                                static_cast<size_t>(depth) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
        }
      }
      return;
    }

    if (kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf) {
      enqueue_mtp_single_step_rank(r, R, kind == FastPassKind::MtpTrunk, need_sparse, nullptr, sync_id);
    } else {
      const bool is_fused_mv = (!pp_hybrid && kind == FastPassKind::MtpChainVerify);
      const bool is_verify = (kind == FastPassKind::Verify || kind == FastPassKind::MtpChainVerify);
      const int eff_n_chains = (kind == FastPassKind::MtpChainVerify) ? 1 : n_chains;
      if (is_fused_mv) {
        const int depth = R - 1;
        for (int s = 0; s < depth; ++s) {
          enqueue_mtp_single_step_rank(r, 1, s == 0, need_sparse, Rk.d_mtp_pos_ids, sync_id);
          if (Rk.lm_head.type == kern::kM5TypeQ8S &&
              kern::launch_m5_lm_head_q8s_argmax(Rk.lm_head.ptr, Rk.d_h_final, 1, Rk.V_l, Rk.v0, D,
                                                 Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                                 Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, nullptr, 0,
                                                 Rk.d_lm_blk_zsum, Rk.d_argmax_zsum)) {
          } else {
            kern::launch_m5_linear(&Rk.cublas, Rk.lm_head.type, Rk.lm_head.ptr, Rk.d_h_final, Rk.d_logits,
                                   1, Rk.V_l, D, D, Rk.V_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_argmax(Rk.d_logits, 1, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                   Rk.stream, nullptr, 0, Rk.d_argmax_zsum);
          }
          int bsid = 0;
          if (Rk.s_world > 1) {
            if (sync_id >= 256) {
              kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
              sync_id = 0;
            }
            bsid = sync_id++;
          }
          const bool has_next = (s + 1 < depth);
          kern::launch_m5_ll8_mtp_step_bridge(
              ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, bsid, ll8_stride,
              Rk.d_argmax_val, Rk.d_argmax_idx, Rk.d_argmax_zsum,
              s, has_next, Rk.d_mtp_chain_toks, Rk.d_mtp_chain_probs, Rk.d_mtp_pos_ids,
              Rk.d_tok_embd, tok_embd_type, static_cast<size_t>(tok_embd_row_bytes), V, D,
              has_next ? Rk.d_emb : nullptr, Rk.d_emb_ver + static_cast<size_t>(s + 1) * D, Rk.stream);
        }
      }
      if (!pp_hybrid || Rk.stage == 0) {
        kern::launch_m5_init_streams(is_fused_mv ? Rk.d_emb_ver : Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
      }

      int ep_sid = 0;
      if (ep_aux && Rk.owns_ep_aux_peers) {
        kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
      }
      bool next_attn_ready = false;
      bool final_ready = false;
      for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const bool is_gdp = lw.is_gdp;
        const model::FfnKind fk = lw.ffn_kind;
        const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;

        if (!next_attn_ready) {
          if (fk == model::FfnKind::MoE) {
            kern::launch_m5_wide_res_dual_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                lw.sc_read_w[0], lw.sc_read_w[1], lw.sc_read_w[2], lw.moe.sc_norm,
                rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
          } else {
            kern::launch_m5_wide_res_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                rms_eps, Rk.d_x_mix, R, D, Rk.stream);
          }
        }
        next_attn_ready = false;

        if (is_gdp) {
          const GdpLayerWeights& g = lw.gdp;
          const int conv_C = Rk.H_l * 704;
          if (g.qkv_gate_fused) {
            kern::launch_m5_linear_split2(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix,
                                          Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
                                          R, conv_C, Rk.H_l * 768, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          } else {
            if (g.qkv_fused) {
              kern::launch_m5_linear(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix, Rk.d_qkv,
                                     R, conv_C, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            } else {
              kern::launch_m5_linear(&Rk.cublas, g.attn_q.type, g.attn_q.ptr, Rk.d_x_mix, Rk.d_qkv,
                                     R, Rk.H_l * 128, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
              kern::launch_m5_linear(&Rk.cublas, g.attn_k.type, g.attn_k.ptr, Rk.d_x_mix, Rk.d_qkv + Rk.H_l * 128,
                                     R, Rk.H_l * 384, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
              kern::launch_m5_linear(&Rk.cublas, g.attn_v.type, g.attn_v.ptr, Rk.d_x_mix, Rk.d_qkv + Rk.H_l * 512,
                                     R, Rk.H_l * 192, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            }
            kern::launch_m5_linear(&Rk.cublas, g.attn_gate.type, g.attn_gate.ptr, Rk.d_x_mix, Rk.d_z_gate,
                                   R, Rk.H_l * 64, D, D, Rk.H_l * 64, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          }
          if (g.ab_fused) {
            kern::launch_m5_linear_split2(&Rk.cublas, g.ab_w.type, g.ab_w.ptr, Rk.d_x_mix,
                                          Rk.d_a_buf, Rk.H_l, Rk.d_b_buf, Rk.H_l * 3,
                                          R, Rk.H_l, Rk.H_l * 4, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          } else {
            kern::launch_m5_linear(&Rk.cublas, g.ssm_alpha.type, g.ssm_alpha.ptr, Rk.d_x_mix, Rk.d_a_buf,
                                   R, Rk.H_l, D, D, Rk.H_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, g.ssm_beta.type, g.ssm_beta.ptr, Rk.d_x_mix, Rk.d_b_buf,
                                   R, Rk.H_l * 3, D, D, Rk.H_l * 3, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          }
          if (!is_verify) {
            kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                            Rk.n_gdp_local, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            eff_n_chains, 1, Rk.n_gdp_local, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R);
          } else {
            kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_conv_ver,
                                            Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            eff_n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, conv_C,
                                            Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, Rk.d_gdp_S_ver, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            eff_n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, false, Rk.d_u_gdp, Rk.stream, R);
          }
          kern::launch_m5_linear(&Rk.cublas, g.ssm_out.type, g.ssm_out.ptr, Rk.d_u_gdp, Rk.d_ar_buf,
                                 R, D, Rk.H_l * 64, Rk.H_l * 64, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
        } else {
          enqueue_mqa_dsa_rank(r, R, need_sparse, Rk.n_mqa_local, l, false);
        }

        // Fused LL8 AllReduce + WideResWrite (s_world > 1) OR Fused WideResWrite + Next Read (s_world == 1)!
        bool ffn_in_ready = false;
        if (Rk.s_world > 1) {
          if (sync_id >= 256) {
            kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
            sync_id = 0;
          }
          const int sid = sync_id++;
          kern::launch_m5_ll8_allreduce_wide_res_write(
              ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
              Rk.d_ar_buf, Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              R, D, Rk.stream, ll8_pack_mode);
        } else if (fk == model::FfnKind::DenseReLU2) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          ffn_in_ready = true;
        } else if (fk == model::FfnKind::MoE) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          ffn_in_ready = true;
        } else {
          enqueue_wide_res_write_and_next(Rk, lw.attn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
          if (l + 1 < Rk.layer_end) next_attn_ready = true;
          else if (l + 1 == hp.n_layer) final_ready = true;
        }

        if (fk == model::FfnKind::DenseReLU2) {
          if (!ffn_in_ready) {
            kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                  lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                                                  lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          }
          kern::launch_m5_linear(&Rk.cublas, lw.dense.ffn_up.type, lw.dense.ffn_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                                 R, Rk.F_l, D, D, Rk.F_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.F_l, clamp_c, Rk.stream);
          kern::launch_m5_linear(&Rk.cublas, lw.dense.ffn_down.type, lw.dense.ffn_down.ptr, Rk.d_ff_h, Rk.d_ar_buf,
                                 R, D, Rk.F_l, Rk.F_l, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          if (Rk.s_world > 1) {
            if (sync_id >= 256) {
              kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
                lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
                R, D, Rk.stream, ll8_pack_mode);
          } else {
            enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
            if (l + 1 < Rk.layer_end) next_attn_ready = true;
            else if (l + 1 == hp.n_layer) final_ready = true;
          }
        } else if (fk == model::FfnKind::MoE) {
          if (!ffn_in_ready) {
            kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                  lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                                                  lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          }
          int cur_ep_sid = -1;
          if (ep_aux) {
            if (ep_sid >= 256) {
              if (Rk.owns_ep_aux_peers) kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
              ep_sid = 0;
            }
            cur_ep_sid = ep_sid++;
          }
          enqueue_resident_moe_rank(r, R, l, false, true, sync_id, cur_ep_sid);
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
          if (l + 1 < Rk.layer_end) next_attn_ready = true;
          else if (l + 1 == hp.n_layer) final_ready = true;
        }
        if (!pp_hybrid && r == 0 && dflash2_sess && d_dflash2_tap_buf && l < hp.n_layer - 1) {
          const int tslot = d2_tap_slot_for_layer(l);
          if (tslot >= 0) {
            kern::launch_m5_tap_readout_f16(Rk.d_streams, Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                            d_dflash2_tap_buf, tslot, d2_tap_row_layers, R, D, Rk.stream);
            if (tslot == spec::dflash2::kNumTapLayers - 1 && is_verify) {
              spec::dflash2::enqueue_l45_signal(dflash2_sess, Rk.stream);
            }
          }
        }
      }

      // Stage 0 in pp_hybrid terminates right after committing d_streams for layer pp_split - 1!
      if (!Rk.owns_head_and_mtp) return;

      if (!final_ready) {
        kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                              Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                              Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
      }
      if (!pp_hybrid && r == 0 && dflash2_sess && d_dflash2_tap_buf) {
        const int final_slot = d2_tap_slot_for_layer(hp.n_layer - 1);
        if (final_slot >= 0) {
          kern::launch_m5_tap_copy_f16(Rk.d_h_final, d_dflash2_tap_buf, final_slot,
                                       d2_tap_row_layers, R, D, Rk.stream);
          if (final_slot == spec::dflash2::kNumTapLayers - 1 && is_verify) {
            spec::dflash2::enqueue_l45_signal(dflash2_sess, Rk.stream);
          }
        }
        if (d2_tap_row_layers > spec::dflash2::kNumTapLayers) {
          kern::launch_m5_tap_copy_f16(Rk.d_h_final, d_dflash2_tap_buf, spec::dflash2::kNumTapLayers,
                                       d2_tap_row_layers, R, D, Rk.stream);
        }
      }
      if (is_verify) {
        VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
      } else {
        kern::launch_m5_scatter_rows(Rk.d_h_final, Rk.d_slot_ids, Rk.d_slot_h_final, R, D, Rk.stream);
      }
    }

    // Vocab-sharded LM head + argmax (or in-graph Top-K for fused MtpChainVerify Relaxed!) + pinned D2H
    if (kind == FastPassKind::MtpChainVerify && want_logits && n_chains > 0) {
      const int eff_tk = n_chains;
      kern::launch_m5_linear(&Rk.cublas, Rk.lm_head.type, Rk.lm_head.ptr, Rk.d_h_final, Rk.d_logits,
                             R, Rk.V_l, D, D, Rk.V_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_logits_topk(Rk.d_logits, R, Rk.V_l, Rk.v0, eff_tk, nullptr, 0,
                                  Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream);
      VX_CK(cudaMemcpyAsync(Rk.h_topk_vals, Rk.d_topk_vals,
                            static_cast<size_t>(R) * static_cast<size_t>(eff_tk) * sizeof(float),
                            cudaMemcpyDeviceToHost, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.h_topk_ids, Rk.d_topk_ids,
                            static_cast<size_t>(R) * static_cast<size_t>(eff_tk) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.h_topk_cnt, Rk.d_topk_cnt,
                            static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, Rk.stream));
      if (!pp_hybrid && Rk.s_rank == 0) {
        VX_CK(cudaMemcpyAsync(Rk.h_mtp_chain_toks, Rk.d_mtp_chain_toks,
                              static_cast<size_t>(R - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, Rk.stream));
      }
      return;
    }

    const uint32_t* mw = has_mask ? Rk.d_mask_words : nullptr;
    const int ms = has_mask ? mask_stride_words : 0;
    if (!want_logits && Rk.lm_head.type == kern::kM5TypeQ8S &&
        kern::launch_m5_lm_head_q8s_argmax(Rk.lm_head.ptr, Rk.d_h_final, R, Rk.V_l, Rk.v0, D,
                                           Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                           Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms,
                                           Rk.d_lm_blk_zsum, Rk.d_argmax_zsum)) {
      // Handled by fused Q8S LM head + (optional masked) argmax + 0ms online softmax Z!
    } else {
      kern::launch_m5_linear(&Rk.cublas, Rk.lm_head.type, Rk.lm_head.ptr, Rk.d_h_final, Rk.d_logits,
                             R, Rk.V_l, D, D, Rk.V_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_argmax(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                             Rk.stream, mw, ms, Rk.d_argmax_zsum);
    }
    VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(R) * sizeof(float),
                          cudaMemcpyDeviceToHost, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.h_argmax_zsum, Rk.d_argmax_zsum, static_cast<size_t>(R) * sizeof(float),
                          cudaMemcpyDeviceToHost, Rk.stream));
    if (kind == FastPassKind::MtpChainVerify && !pp_hybrid && Rk.s_rank == 0) {
      VX_CK(cudaMemcpyAsync(Rk.h_mtp_chain_toks, Rk.d_mtp_chain_toks,
                            static_cast<size_t>(R - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, Rk.stream));
    }
  }

  void run_fast_graph_pass(FastPassKind kind, const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& sids, const std::vector<int32_t>& pids,
                           const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                           const std::vector<int32_t>& ch_lens, int max_kv_len, bool want_logits,
                           std::vector<int32_t>& argmax_out, std::vector<std::vector<float>>* logits_out,
                           int top_k = 0, const LogitShapeRow* shapes = nullptr,
                           std::vector<TopKRow>* topk_out = nullptr,
                           std::vector<float>* argmax_prob_out = nullptr) {
    const int R = static_cast<int>(tokens.size());
    const int n_chains = static_cast<int>(ch_slots.size());
    const bool need_sparse = (max_kv_len > idx_topk);
    const bool is_mtp_only = (kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf);
    const int r_s1 = s1_beg();
    const int r_tp_end = tp_end();
    const int cap_beg = (pp_hybrid && is_mtp_only) ? r_s1 : 0;
    const int cap_end = (ep_aux && is_mtp_only) ? r_tp_end : W;

    if (need_sparse) {
      for (int r = cap_beg; r < r_tp_end; ++r) {
        if (ranks[static_cast<size_t>(r)].n_mqa_local > 0 || (ranks[static_cast<size_t>(r)].owns_head_and_mtp && mtp_mf)) {
          ensure_dsa_graph_scratch(ranks[static_cast<size_t>(r)]);
        }
      }
    }

    if (ll8_eager_pending) {
      for (int r = r_s1; r < r_tp_end; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
      ll8_eager_pending = false;
    }

    bool any_mask = false, any_pen = false;
    if (!want_logits && shapes) prepare_gpu_shapes(shapes, R, 0, any_mask, any_pen);
    const int eff_topk = (!want_logits && top_k > 0 && topk_out != nullptr) ? std::min(top_k, kMaxGpuTopK) : 0;
    const bool need_epilogue = !want_logits && (eff_topk > 0 || any_pen);
    const bool graph_want_logits = want_logits || need_epilogue;
    const bool graph_has_mask = (!graph_want_logits && any_mask);

    const GraphKey key{static_cast<int>(kind), R, n_chains, need_sparse ? 1 : 0,
                       graph_want_logits ? 1 : 0, graph_has_mask ? 1 : 0};
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
      GraphEntry entry{};
      try {
        for (int r = cap_beg; r < cap_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaStreamSynchronize(Rk.stream));
          VX_CK(cudaStreamBeginCapture(Rk.stream, cudaStreamCaptureModeThreadLocal));
          cudaGraph_t g = nullptr;
          try {
            enqueue_fast_pass_rank(r, kind, R, n_chains, need_sparse, graph_want_logits, graph_has_mask);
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
      } catch (...) {
        for (int r = cap_beg; r < cap_end; ++r) {
          if (entry.exec[r]) {
            (void)cudaSetDevice(ranks[static_cast<size_t>(r)].dev);
            cudaGraphExecDestroy(entry.exec[r]);
            entry.exec[r] = nullptr;
          }
        }
        throw;
      }
      it = graph_cache.emplace(key, entry).first;
    }

    // 1. Async pinned H2D of tiny step metadata, embeddings, and (when masked) per-rank vocab bitmask slice
    gather_embeddings_to_gpus(tokens, is_mtp_only ? r_s1 : 0, is_mtp_only ? r_tp_end : s0_end(), is_mtp_only && pp_hybrid);
    int32_t* hm_sids = h_meta_pinned;
    int32_t* hm_pids = h_meta_pinned + kLl8MaxRows;
    int32_t* hm_csl = h_meta_pinned + 2 * kLl8MaxRows;
    int32_t* hm_cof = h_meta_pinned + 3 * kLl8MaxRows;
    int32_t* hm_cln = h_meta_pinned + 4 * kLl8MaxRows;
    std::memcpy(hm_sids, sids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    std::memcpy(hm_pids, pids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    if (n_chains > 0) {
      std::memcpy(hm_csl, ch_slots.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
      std::memcpy(hm_cof, ch_offs.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
      std::memcpy(hm_cln, ch_lens.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
    }
    for (int r = cap_beg; r < r_tp_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, hm_sids, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, hm_pids, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      if (n_chains > 0) {
        VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, hm_csl, static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, hm_cof, static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, hm_cln, static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      if (graph_has_mask && Rk.owns_head_and_mtp) upload_rank_mask_slice(Rk, R);
    }

    // 2. Launch per-rank CUDA Graphs (with zero-sync P2P Stage 0 -> Stage 1 handoff in pp_hybrid mode!)
    const GraphEntry& entry = it->second;
    if (pp_hybrid && !is_mtp_only) {
      VX_CK(cudaSetDevice(ranks[0].dev));
      VX_CK(cudaGraphLaunch(entry.exec[0], ranks[0].stream));
      handoff_s0_to_s1_direct(R);
      for (int r = r_s1; r < r_tp_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
      }
    } else {
      for (int r = cap_beg; r < cap_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
      }
    }

    // 2b. For DMTP pass-0 (MtpTrunk), stage post-final_norm MTP hidden state asynchronously onto aux GPU
    if (kind == FastPassKind::MtpTrunk && info.is_dmtp && dflash2_sess) {
      if (R == 1) {
        (void)spec::dflash2::capture_dmtp_hidden(dflash2_sess, sids[0], ranks[0].d_h_final, D, ranks[0].stream);
      } else {
        for (int i = 0; i < R; ++i) {
          (void)spec::dflash2::capture_dmtp_hidden_slot(
              dflash2_sess, sids[static_cast<size_t>(i)],
              ranks[0].d_h_final + static_cast<size_t>(i) * D, D, ranks[0].stream);
        }
      }
    }

    // 3. Optional zero-copy GPU penalty + Top-K/argmax epilogue OR full logits D2H (Stage 1 / TP ranks ONLY!)
    if (need_epilogue) {
      for (int r = r_s1; r < r_tp_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (any_pen) {
          VX_CK(cudaMemcpyAsync(Rk.d_pen_desc, h_pen_pinned,
                                static_cast<size_t>(R) * sizeof(kern::M5PenaltyDesc),
                                cudaMemcpyHostToDevice, Rk.stream));
          kern::launch_m5_apply_logit_penalties(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_pen_desc, Rk.stream);
        }
        if (any_mask) upload_rank_mask_slice(Rk, R);
        const uint32_t* mw = any_mask ? Rk.d_mask_words : nullptr;
        const int ms = any_mask ? mask_stride_words : 0;
        if (eff_topk > 0) {
          kern::launch_m5_logits_topk(Rk.d_logits, R, Rk.V_l, Rk.v0, eff_topk, mw, ms,
                                      Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream);
          VX_CK(cudaMemcpyAsync(Rk.h_topk_vals, Rk.d_topk_vals,
                                static_cast<size_t>(R) * static_cast<size_t>(eff_topk) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_topk_ids, Rk.d_topk_ids,
                                static_cast<size_t>(R) * static_cast<size_t>(eff_topk) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_topk_cnt, Rk.d_topk_cnt,
                                static_cast<size_t>(R) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
        } else {
          kern::launch_m5_argmax(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                 Rk.stream, mw, ms, Rk.d_argmax_zsum);
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(R) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(R) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_zsum, Rk.d_argmax_zsum, static_cast<size_t>(R) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
        }
      }
    } else if (want_logits && logits_out) {
      logits_out->resize(static_cast<size_t>(R));
      for (int i = 0; i < R; ++i) (*logits_out)[static_cast<size_t>(i)].resize(static_cast<size_t>(V));
      for (int r = r_s1; r < r_tp_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int i = 0; i < R; ++i) {
          float* dst = (*logits_out)[static_cast<size_t>(i)].data() + Rk.v0;
          VX_CK(cudaMemcpyAsync(dst, Rk.d_logits + static_cast<size_t>(i) * Rk.V_l,
                                static_cast<size_t>(Rk.V_l) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
        }
      }
    }

    // 4. Synchronize active ranks & merge global Top-K / argmax
    for (int r = cap_beg; r < cap_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamSynchronize(Rk.stream));
      Rk.emb_inflight = false;
    }
    emb_inflight = false;
    st.expert_cells += static_cast<uint64_t>(R) * K_top *
                       static_cast<uint64_t>(is_mtp_only ? 1 : n_moe);

    argmax_out.assign(static_cast<size_t>(R), -1);
    if (argmax_prob_out) argmax_prob_out->assign(static_cast<size_t>(R), 1.0f);
    if (eff_topk > 0) {
      topk_out->resize(static_cast<size_t>(R));
      merge_global_topk_rows(R, eff_topk, eff_topk, 0, *topk_out, argmax_out);
    } else {
      for (int i = 0; i < R; ++i) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = V;
        for (int r = r_s1; r < r_tp_end; ++r) {
          const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
          const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
          if (id >= 0 && (best_id >= V || v > best_v || (v == best_v && id < best_id))) {
            best_v = v;
            best_id = id;
          }
        }
        argmax_out[static_cast<size_t>(i)] = (best_id < V) ? best_id : -1;
        if (argmax_prob_out && best_id < V && std::isfinite(best_v)) {
          double z_tot = 0.0;
          for (int r = r_s1; r < r_tp_end; ++r) {
            const float rv = ranks[static_cast<size_t>(r)].h_argmax_val[i];
            const int32_t rid = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
            const float rz = ranks[static_cast<size_t>(r)].h_argmax_zsum[i];
            if (rid >= 0 && std::isfinite(rv) && rz > 0.0f) {
              z_tot += static_cast<double>(rz) * std::exp(static_cast<double>(rv - best_v));
            }
          }
          (*argmax_prob_out)[static_cast<size_t>(i)] =
              (z_tot > 0.0 && std::isfinite(z_tot)) ? static_cast<float>(std::clamp(1.0 / z_tot, 0.0, 1.0)) : 1.0f;
        }
      }
    }
  }

  // ---- Standard Batched Decode (1 token per slot, commits immediately) ----
  void decode_batch(const std::vector<StepRowIn>& rows, StepOut& out) {
    out.argmax.clear();
    out.logits.clear();
    out.topk.clear();
    if (rows.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int R = static_cast<int>(rows.size());
    if (R > ranks[0].buf_rows) fail("mistral5: decode_batch rows {} exceeds buf_rows {}", R, ranks[0].buf_rows);
    std::vector<int32_t> tokens(static_cast<size_t>(R));
    std::vector<int32_t> sids(static_cast<size_t>(R));
    std::vector<int32_t> pids(static_cast<size_t>(R));
    std::vector<int32_t> offs(static_cast<size_t>(R));
    std::vector<int32_t> lens(static_cast<size_t>(R), 1);
    std::vector<LogitShapeRow> shapes(static_cast<size_t>(R));
    bool any_logits = false;
    bool any_shape = false;
    int max_topk = 0;

    for (int i = 0; i < R; ++i) {
      const int sl = rows[static_cast<size_t>(i)].slot;
      if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
        fail_request(sl, "mistral5: invalid slot {}", sl);
      }
      if (slots[static_cast<size_t>(sl)].pos >= cfg.max_context) {
        fail_request(sl, "mistral5: slot {} reached max_context {}", sl, cfg.max_context);
      }
      tokens[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].token;
      sids[static_cast<size_t>(i)] = sl;
      pids[static_cast<size_t>(i)] = slots[static_cast<size_t>(sl)].pos;
      offs[static_cast<size_t>(i)] = i;
      if (rows[static_cast<size_t>(i)].want_logits) any_logits = true;
      if (rows[static_cast<size_t>(i)].top_k > 0) max_topk = std::max(max_topk, rows[static_cast<size_t>(i)].top_k);
      if (rows[static_cast<size_t>(i)].shape.has_mask() || rows[static_cast<size_t>(i)].shape.has_penalties()) {
        any_shape = true;
        shapes[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].shape;
      }
    }
    const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
    const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? shapes.data() : nullptr;

    // Keep MTP KV synchronized on non-speculative decode steps
    if (mtp_mf) {
      std::vector<int32_t> wt, ws, wp;
      for (int i = 0; i < R; ++i) {
        const int sl = sids[static_cast<size_t>(i)];
        if (slots[static_cast<size_t>(sl)].has_h_final && pids[static_cast<size_t>(i)] > 0) {
          wt.push_back(tokens[static_cast<size_t>(i)]);
          ws.push_back(sl);
          wp.push_back(pids[static_cast<size_t>(i)] - 1);
        }
      }
      if (!wt.empty()) {
        if (mtp_graphs_enabled && static_cast<int>(wt.size()) <= kLl8MaxRows) {
          mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupSlot, wt, ws, wp);
        } else {
          const int r_s1 = s1_beg();
          const int r_end = tp_end();
          for (size_t i = 0; i < wt.size(); ++i) {
            const int sl = ws[i];
            const float* h_prevs[kMaxWorld] = {};
            for (int r = r_s1; r < r_end; ++r) {
              h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
            }
            mtp_warmup_kv_pairs({wt[i]}, {sl}, {wp[i]}, h_prevs);
          }
        }
      }
    }

    if (dflash2_sess) spec::dflash2::on_window_disarm(dflash2_sess, false);

    int min_cells_cap = std::min(ranks[0].max_cells_cap, ranks[static_cast<size_t>(s1_beg())].max_cells_cap);
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      min_cells_cap = std::min(min_cells_cap, ranks[static_cast<size_t>(ar)].max_cells_cap);
    }
    if (graphs_enabled && R <= kLl8MaxRows && R * K_top <= min_cells_cap) {
      int max_kv_len = 1;
      for (int32_t p : pids) max_kv_len = std::max(max_kv_len, p + 1);
      std::vector<std::vector<float>> all_lg;
      run_fast_graph_pass(FastPassKind::Decode, tokens, sids, pids, sids, offs, lens, max_kv_len,
                          any_logits, out.argmax, any_logits ? &all_lg : nullptr,
                          eff_topk, shapes_ptr, eff_topk > 0 ? &out.topk : nullptr);
      for (int i = 0; i < R; ++i) {
        SlotMeta& sm = slots[static_cast<size_t>(sids[static_cast<size_t>(i)])];
        sm.pos += 1;
        sm.mtp_kv_pos = std::max(0, sm.pos - 1);
        sm.has_h_final = true;
      }
      if (any_logits) {
        out.logits.resize(static_cast<size_t>(R));
        for (int i = 0; i < R; ++i) {
          if (rows[static_cast<size_t>(i)].want_logits) out.logits[static_cast<size_t>(i)] = std::move(all_lg[static_cast<size_t>(i)]);
        }
      }
    } else {
      run_trunk_chunk(RunMode::Decode, tokens, sids, pids, sids, offs, lens, -1, 0);

      // Save h_final per slot and advance positions (Stage 1 / TP ranks ONLY!)
      const int r_s1 = s1_beg();
      const int r_end = tp_end();
      for (int r = r_s1; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int i = 0; i < R; ++i) {
          VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                                Rk.d_h_final + static_cast<size_t>(i) * D,
                                static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        }
      }
      for (int i = 0; i < R; ++i) {
        SlotMeta& sm = slots[static_cast<size_t>(sids[static_cast<size_t>(i)])];
        sm.pos += 1;
        sm.mtp_kv_pos = std::max(0, sm.pos - 1);
        sm.has_h_final = true;
      }

      const float* h_ptrs[kMaxWorld] = {};
      for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
      std::vector<std::vector<float>> all_lg;
      run_lm_head(h_ptrs, R, any_logits, out.argmax, any_logits ? &all_lg : nullptr,
                  eff_topk, shapes_ptr, eff_topk > 0 ? &out.topk : nullptr);
      if (any_logits) {
        out.logits.resize(static_cast<size_t>(R));
        for (int i = 0; i < R; ++i) {
          if (rows[static_cast<size_t>(i)].want_logits) out.logits[static_cast<size_t>(i)] = std::move(all_lg[static_cast<size_t>(i)]);
        }
      }
    }

    if (dflash2_sess && d_dflash2_tap_buf) {
      if (R == 1) {
        spec::dflash2::on_commit(dflash2_sess, sids[0], d_dflash2_tap_buf,
                                 nullptr, pids.data(), tokens.data(), 1,
                                 /*is_prefill=*/false, ranks[0].stream);
      } else {
        std::vector<int> row_idx(static_cast<size_t>(R));
        std::vector<spec::dflash2::CommitItem> citems(static_cast<size_t>(R));
        for (int i = 0; i < R; ++i) {
          row_idx[static_cast<size_t>(i)] = i;
          citems[static_cast<size_t>(i)] = {sids[static_cast<size_t>(i)], &row_idx[static_cast<size_t>(i)],
                                            &pids[static_cast<size_t>(i)], &tokens[static_cast<size_t>(i)], 1};
        }
        spec::dflash2::on_commit_batch(dflash2_sess, d_dflash2_tap_buf, citems.data(), R,
                                       /*is_prefill=*/false, ranks[0].stream);
      }
    }

    st.decode_tokens += static_cast<uint64_t>(R);
    st.decode_windows += 1;
    st.decode_ms += ms_since(t0);
  }

  // ---- Native MTP Single-Stream Draft Step ----
  void mtp_draft_batch_impl(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                            bool use_trunk_h, bool want_logits, int top_k,
                            const LogitShapeRow* shapes,
                            std::vector<std::vector<float>>* logits_out,
                            std::vector<TopKRow>* topk_out,
                            std::vector<int32_t>& argmax_out,
                            std::vector<float>* argmax_prob_out = nullptr) {
    if (!mtp_mf || req_slots.empty()) return;
    const int B = static_cast<int>(req_slots.size());
    std::vector<int32_t> sids(static_cast<size_t>(B));
    std::vector<int32_t> pids(static_cast<size_t>(B));
    int max_kv_len = 1;
    for (int i = 0; i < B; ++i) {
      const int sl = req_slots[static_cast<size_t>(i)];
      SlotMeta& sm = slots[static_cast<size_t>(sl)];
      const int mp = use_trunk_h ? (sm.pos - 1) : sm.mtp_draft_pos;
      sm.mtp_draft_pos = mp + 1;
      if (use_trunk_h) sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
      sids[static_cast<size_t>(i)] = sl;
      pids[static_cast<size_t>(i)] = mp;
      max_kv_len = std::max(max_kv_len, mp + 1);
    }

    const int r_s1 = s1_beg();
    const int r_end = tp_end();
    if (mtp_graphs_enabled && B <= kLl8MaxRows && B * K_top <= ranks[static_cast<size_t>(r_s1)].max_cells_cap) {
      const std::vector<int32_t> empty_v;
      run_fast_graph_pass(use_trunk_h ? FastPassKind::MtpTrunk : FastPassKind::MtpSelf,
                          tokens, sids, pids, empty_v, empty_v, empty_v, max_kv_len,
                          want_logits, argmax_out, want_logits ? logits_out : nullptr,
                          want_logits ? 0 : top_k, want_logits ? nullptr : shapes,
                          (!want_logits && top_k > 0) ? topk_out : nullptr,
                          (!want_logits && top_k == 0) ? argmax_prob_out : nullptr);
      return;
    }

    begin_ll8_pass();

    gather_embeddings_to_gpus(tokens, r_s1, r_end, pp_hybrid);

    for (int r = r_s1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, sids.data(), static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pids.data(), static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      // Gather h_prev per slot into d_h_final scratch
      const float* h_pool = use_trunk_h ? Rk.d_slot_h_final : Rk.d_slot_h_mtp;
      for (int i = 0; i < B; ++i) {
        VX_CK(cudaMemcpyAsync(Rk.d_h_final + static_cast<size_t>(i) * D,
                              h_pool + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }
      kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, Rk.d_h_final, Rk.mtp.norm_h,
                                      rms_eps, Rk.d_mtp_cat, B, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                             B, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det_mode(), Rk.d_q8_x, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, B, D, Rk.stream);
    }

    run_mqa_dsa(B, max_kv_len, false, -1, 0, 1, 0, true, r_s1, r_end, 1);

    for (int r = r_s1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(B) * D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, B, D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, B, D, Rk.stream);
    }

    run_latent_moe(B, 0, true, r_s1, r_end, 1);

    for (int r = r_s1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(B) * D_lat;
      kern::launch_m5_add2(Rk.d_mtp_x, Rk.d_mtp_res, Rk.d_u_routed, u_sh, static_cast<int64_t>(B) * D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.final_norm, rms_eps, Rk.d_h_final, B, D, Rk.stream);
      for (int i = 0; i < B; ++i) {
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_mtp + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                              Rk.d_h_final + static_cast<size_t>(i) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }
    }

    if (use_trunk_h && info.is_dmtp && dflash2_sess) {
      if (B == 1) {
        (void)spec::dflash2::capture_dmtp_hidden(dflash2_sess, sids[0], ranks[0].d_h_final, D, ranks[0].stream);
      } else {
        for (int i = 0; i < B; ++i) {
          (void)spec::dflash2::capture_dmtp_hidden_slot(
              dflash2_sess, sids[static_cast<size_t>(i)],
              ranks[0].d_h_final + static_cast<size_t>(i) * D, D, ranks[0].stream);
        }
      }
    }

    const float* h_ptrs[kMaxWorld] = {};
    for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
    run_lm_head(h_ptrs, B, want_logits, argmax_out, want_logits ? logits_out : nullptr,
                want_logits ? 0 : top_k, want_logits ? nullptr : shapes,
                (!want_logits && top_k > 0) ? topk_out : nullptr,
                (!want_logits && top_k == 0) ? argmax_prob_out : nullptr);
  }

  void mtp_draft_batch(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                       bool use_trunk_h, bool want_logits,
                       std::vector<std::vector<float>>& logits_out,
                       std::vector<int32_t>& argmax_out,
                       std::vector<float>* argmax_prob_out = nullptr) {
    mtp_draft_batch_impl(req_slots, tokens, use_trunk_h, want_logits, 0, nullptr,
                         want_logits ? &logits_out : nullptr, nullptr, argmax_out, argmax_prob_out);
  }

  void mtp_draft_batch_shaped(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                              bool use_trunk_h, int top_k,
                              const std::vector<LogitShapeRow>& shapes,
                              std::vector<TopKRow>& topk_out,
                              std::vector<int32_t>& argmax_out,
                              std::vector<float>* argmax_prob_out = nullptr) {
    const LogitShapeRow* sp = (shapes.size() == req_slots.size()) ? shapes.data() : nullptr;
    mtp_draft_batch_impl(req_slots, tokens, use_trunk_h, false, top_k, sp,
                         nullptr, top_k > 0 ? &topk_out : nullptr, argmax_out, argmax_prob_out);
  }

  // ---- 1-Graph GPU-Fused K-Step Greedy MTP Drafting (ZERO inter-step CPU sync/H2D!) ----
  bool mtp_draft_chain_greedy(int sl, int32_t root_token, int depth,
                              std::vector<int32_t>& draft_toks_out,
                              std::vector<float>* draft_probs_out = nullptr) {
    if (!can_fused_mtp_draft()) return false;
    if (depth < 1 || depth > kLl8MaxRows - 1) return false;
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) return false;
    SlotMeta& sm = slots[static_cast<size_t>(sl)];
    const int mp0 = sm.pos - 1;
    if (mp0 < 0 || mp0 + depth >= cfg.max_context) return false;
    const bool need_sparse = (mp0 + depth > idx_topk);
    if (need_sparse && mp0 < idx_topk) return false;  // Single boundary step falls back to host loop.

    const int r_s1 = s1_beg();
    const int r_end = tp_end();
    if (need_sparse) {
      for (int r = r_s1; r < r_end; ++r) ensure_dsa_graph_scratch(ranks[static_cast<size_t>(r)]);
    }
    if (ll8_eager_pending) {
      for (int r = r_s1; r < r_end; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
      ll8_eager_pending = false;
    }

    const GraphKey key{static_cast<int>(FastPassKind::MtpChain), depth, 0, need_sparse ? 1 : 0, 0, 0};
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
      GraphEntry entry{};
      try {
        for (int r = r_s1; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaStreamSynchronize(Rk.stream));
          VX_CK(cudaStreamBeginCapture(Rk.stream, cudaStreamCaptureModeThreadLocal));
          cudaGraph_t g = nullptr;
          try {
            enqueue_fast_pass_rank(r, FastPassKind::MtpChain, depth, 0, need_sparse, false, false);
            VX_CK(cudaStreamEndCapture(Rk.stream, &g));
            VX_CK(cudaGraphInstantiate(&entry.exec[r], g, nullptr, nullptr, 0));
            VX_CK(cudaGraphDestroy(g));
            g = nullptr;
          } catch (...) {
            if (g) cudaGraphDestroy(g);
            else {
              cudaGraph_t tmp_g = nullptr;
              if (cudaStreamEndCapture(Rk.stream, &tmp_g) == cudaSuccess && tmp_g) cudaGraphDestroy(tmp_g);
              (void)cudaGetLastError();
            }
            throw;
          }
        }
      } catch (...) {
        for (int r = r_s1; r < r_end; ++r) {
          if (entry.exec[r]) {
            (void)cudaSetDevice(ranks[static_cast<size_t>(r)].dev);
            cudaGraphExecDestroy(entry.exec[r]);
            entry.exec[r] = nullptr;
          }
        }
        throw;
      }
      it = graph_cache.emplace(key, entry).first;
    }

    gather_embeddings_to_gpus({root_token}, r_s1, r_end, pp_hybrid);
    h_meta_pinned[0] = sl;
    h_mtp_pos_pinned[0] = mp0;
    const GraphEntry& entry = it->second;
    for (int r = r_s1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, h_meta_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_mtp_pos_ids, h_mtp_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
    }
    for (int r = r_s1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamSynchronize(Rk.stream));
      Rk.emb_inflight = false;
    }
    emb_inflight = false;
    sm.mtp_draft_pos = mp0 + depth;
    sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
    st.expert_cells += static_cast<uint64_t>(depth) * K_top;

    draft_toks_out.resize(static_cast<size_t>(depth));
    for (int s = 0; s < depth; ++s) draft_toks_out[static_cast<size_t>(s)] = ranks[static_cast<size_t>(r_s1)].h_mtp_chain_toks[s];
    if (draft_probs_out) {
      draft_probs_out->resize(static_cast<size_t>(depth));
      for (int s = 0; s < depth; ++s) (*draft_probs_out)[static_cast<size_t>(s)] = ranks[static_cast<size_t>(r_s1)].h_mtp_chain_probs[s];
    }
    return true;
  }

  // ---- 1-Graph GPU-Fused K-Step Greedy MTP + Target Verify (LITERALLY 1 CPU sync per round!) ----
  bool mtp_chain_and_verify_greedy(int sl, int32_t root_token, int depth, int verify_top_k,
                                   std::vector<int32_t>& draft_toks_out, ChainVerifyOut& vout) {
    if (!can_fused_mtp_verify()) return false;
    const int R_ver = depth + 1;
    const int r_s1 = s1_beg();
    const int r_tp_end = tp_end();
    int min_cells_cap = std::min(ranks[0].max_cells_cap, ranks[static_cast<size_t>(r_s1)].max_cells_cap);
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      min_cells_cap = std::min(min_cells_cap, ranks[static_cast<size_t>(ar)].max_cells_cap);
    }
    if (depth < 1 || R_ver > kLl8MaxRows || R_ver > max_verify_chain) return false;
    if (R_ver * K_top > min_cells_cap) return false;
    if (verify_top_k < 0 || verify_top_k > kMaxGpuTopK) return false;
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) return false;
    SlotMeta& sm = slots[static_cast<size_t>(sl)];
    const int old_pos = sm.pos;
    const int mp0 = old_pos - 1;
    if (mp0 < 0 || old_pos + R_ver > cfg.max_context) return false;
    const bool need_sparse = (old_pos + R_ver > idx_topk);
    if (need_sparse && mp0 < idx_topk) return false;  // Single boundary step at pos~idx_topk falls back cleanly.

    const auto t0 = std::chrono::steady_clock::now();
    if (need_sparse) {
      for (int r = 0; r < r_tp_end; ++r) {
        if (ranks[static_cast<size_t>(r)].n_mqa_local > 0 || (ranks[static_cast<size_t>(r)].owns_head_and_mtp && mtp_mf)) {
          ensure_dsa_graph_scratch(ranks[static_cast<size_t>(r)]);
        }
      }
    }
    if (ll8_eager_pending) {
      for (int r = r_s1; r < r_tp_end; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
      ll8_eager_pending = false;
    }

    auto ensure_graph_range = [&](const GraphKey& key, int c_beg, int c_end, FastPassKind gkind, int gR,
                                  int gn_ch, bool gwant_lg) -> const GraphEntry& {
      auto it = graph_cache.find(key);
      if (it == graph_cache.end()) {
        GraphEntry entry{};
        try {
          for (int r = c_beg; r < c_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaStreamSynchronize(Rk.stream));
            VX_CK(cudaStreamBeginCapture(Rk.stream, cudaStreamCaptureModeThreadLocal));
            cudaGraph_t g = nullptr;
            try {
              enqueue_fast_pass_rank(r, gkind, gR, gn_ch, need_sparse, gwant_lg, false);
              VX_CK(cudaStreamEndCapture(Rk.stream, &g));
              VX_CK(cudaGraphInstantiate(&entry.exec[r], g, nullptr, nullptr, 0));
              VX_CK(cudaGraphDestroy(g));
              g = nullptr;
            } catch (...) {
              if (g) cudaGraphDestroy(g);
              else {
                cudaGraph_t tmp_g = nullptr;
                if (cudaStreamEndCapture(Rk.stream, &tmp_g) == cudaSuccess && tmp_g) cudaGraphDestroy(tmp_g);
                (void)cudaGetLastError();
              }
              throw;
            }
          }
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
        it = graph_cache.emplace(key, entry).first;
      }
      return it->second;
    };

    const bool want_topk = (verify_top_k > 0);
    const GraphEntry* entry_mtp = nullptr;
    if (pp_hybrid) {
      const GraphKey key_a{static_cast<int>(FastPassKind::MtpChain), depth, 0, need_sparse ? 1 : 0, 1, 0};
      entry_mtp = &ensure_graph_range(key_a, r_s1, W, FastPassKind::MtpChain, depth, 0, true);
    }
    const GraphKey key{static_cast<int>(FastPassKind::MtpChainVerify), R_ver, want_topk ? verify_top_k : 0,
                       need_sparse ? 1 : 0, want_topk ? 1 : 0, 0};
    const GraphEntry& entry = ensure_graph_range(key, 0, W, FastPassKind::MtpChainVerify, R_ver,
                                                 want_topk ? verify_top_k : 0, want_topk);

    // Upload ONLY root_token embedding (12 KB) + tiny metadata (TP ranks ONLY; ep_aux uses Direct-PUSH ring)!
    for (int r = 0; r < r_tp_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      if (Rk.emb_inflight) {
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaEventSynchronize(Rk.emb_done));
        Rk.emb_inflight = false;
      }
    }
    emb_inflight = false;
    int32_t rt = (root_token >= 0 && root_token < V) ? root_token : 0;
    const uint8_t* row_p = h_tok_embd + static_cast<size_t>(rt) * static_cast<size_t>(tok_embd_row_bytes);
    if (tok_embd_type == static_cast<uint32_t>(GgmlType::F32)) {
      std::memcpy(h_emb_pinned, row_p, static_cast<size_t>(D) * sizeof(float));
    } else {
      quant::dequant_row(tok_embd_type, row_p, h_emb_pinned, D);
    }

    int32_t* hm_sids = h_meta_pinned;
    int32_t* hm_pids = h_meta_pinned + kLl8MaxRows;
    int32_t* hm_csl = h_meta_pinned + 2 * kLl8MaxRows;
    int32_t* hm_cof = h_meta_pinned + 3 * kLl8MaxRows;
    int32_t* hm_cln = h_meta_pinned + 4 * kLl8MaxRows;
    for (int i = 0; i < R_ver; ++i) {
      hm_sids[i] = sl;
      hm_pids[i] = old_pos + i;
    }
    hm_csl[0] = sl;
    hm_cof[0] = 0;
    hm_cln[0] = R_ver;
    h_mtp_pos_pinned[0] = mp0;

    const size_t emb1_bytes = static_cast<size_t>(D) * sizeof(float);
    for (int r = 0; r < r_tp_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_emb, h_emb_pinned, emb1_bytes, cudaMemcpyHostToDevice, Rk.stream));
      if (!pp_hybrid) {
        VX_CK(cudaMemcpyAsync(Rk.d_emb_ver, h_emb_pinned, emb1_bytes, cudaMemcpyHostToDevice, Rk.stream));
      }
      VX_CK(cudaEventRecord(Rk.emb_done, Rk.stream));
      Rk.emb_inflight = true;
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, hm_sids, static_cast<size_t>(R_ver) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, hm_pids, static_cast<size_t>(R_ver) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, hm_csl, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, hm_cof, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, hm_cln, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      if (!pp_hybrid || Rk.owns_head_and_mtp) {
        VX_CK(cudaMemcpyAsync(Rk.d_mtp_pos_ids, h_mtp_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      }
    }

    if (pp_hybrid) {
      // Zero-sync 1+4 PP-Hybrid round: Stage 1 MtpChain -> 36KB P2P emb -> Stage 0 Verify -> 144KB P2P -> Stage 1 Verify!
      for (int r = r_s1; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(entry_mtp->exec[r], Rk.stream));
      }
      RankCtx& R0 = ranks[0];
      RankCtx& R1 = ranks[1];
      VX_CK(cudaSetDevice(R1.dev));
      VX_CK(cudaEventRecord(R1.pp_s1_mtp_done, R1.stream));

      VX_CK(cudaSetDevice(R0.dev));
      VX_CK(cudaStreamWaitEvent(R0.stream, R1.pp_s1_mtp_done, 0));
      VX_CK(cudaMemcpyPeerAsync(R0.d_emb + static_cast<size_t>(D), R0.dev,
                                R1.d_emb_ver + static_cast<size_t>(D), R1.dev,
                                static_cast<size_t>(depth) * static_cast<size_t>(D) * sizeof(float), R0.stream));
      VX_CK(cudaGraphLaunch(entry.exec[0], R0.stream));
      handoff_s0_to_s1_direct(R_ver);
      for (int r = r_s1; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
      }
    } else {
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
      }
    }

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamSynchronize(Rk.stream));
      Rk.emb_inflight = false;
    }
    emb_inflight = false;

    last_ver_offs.assign(1, 0);
    sm.mtp_draft_pos = mp0 + depth;
    sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
    draft_toks_out.resize(static_cast<size_t>(depth));
    for (int s = 0; s < depth; ++s) draft_toks_out[static_cast<size_t>(s)] = ranks[static_cast<size_t>(r_s1)].h_mtp_chain_toks[s];

    vout = {};
    vout.argmax.assign(static_cast<size_t>(R_ver), -1);
    if (want_topk) {
      vout.topk.resize(static_cast<size_t>(R_ver));
      merge_global_topk_rows(R_ver, verify_top_k, verify_top_k, 0, vout.topk, vout.argmax);
    } else {
      for (int i = 0; i < R_ver; ++i) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = V;
        for (int r = r_s1; r < r_tp_end; ++r) {
          const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
          const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
          if (id >= 0 && (best_id >= V || v > best_v || (v == best_v && id < best_id))) {
            best_v = v;
            best_id = id;
          }
        }
        vout.argmax[static_cast<size_t>(i)] = (best_id < V) ? best_id : -1;
      }
    }

    const double tot_ms = ms_since(t0);
    st.expert_cells += static_cast<uint64_t>(depth + R_ver * n_moe) * K_top;
    st.decode_windows += 1;
    st.mtp_windows += 1;
    st.decode_ms += tot_ms;
    return true;
  }

  // ---- Batched Target Verification of Speculative Chains (Without Mutating Live GDP State!) ----
  void verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out) {
    out.clear();
    if (chains.empty()) return;
    if (!mtp_mf && !d2_active) fail("mistral5: verify_chains called without drafter loaded");
    const auto t0 = std::chrono::steady_clock::now();

    const int n_ch = static_cast<int>(chains.size());
    if (n_ch > ranks[0].max_ver_chains) {
      fail("mistral5: verify_chains count {} exceeds max_ver_chains {}", n_ch, ranks[0].max_ver_chains);
    }

    std::vector<int32_t> tokens, sids, pids, ch_slots, ch_offs, ch_lens;
    std::vector<LogitShapeRow> all_shapes;
    bool any_logits = false;
    bool any_shape = false;
    int max_topk = 0;
    for (int ci = 0; ci < n_ch; ++ci) {
      const auto& ch = chains[static_cast<size_t>(ci)];
      const int sl = ch.slot;
      const int cl = static_cast<int>(ch.tokens.size());
      if (cl < 1 || cl > max_verify_chain) fail("mistral5: invalid verify chain len {}", cl);
      if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
        fail_request(sl, "mistral5: invalid slot {}", sl);
      }
      if (slots[static_cast<size_t>(sl)].pos + cl > cfg.max_context) {
        fail_request(sl, "mistral5: verify chain exceeds max_context");
      }
      ch_slots.push_back(sl);
      ch_offs.push_back(static_cast<int32_t>(tokens.size()));
      ch_lens.push_back(cl);
      for (int t = 0; t < cl; ++t) {
        tokens.push_back(ch.tokens[static_cast<size_t>(t)]);
        sids.push_back(sl);
        pids.push_back(slots[static_cast<size_t>(sl)].pos + t);
        if (static_cast<int>(ch.shapes.size()) == cl) {
          const auto& sh = ch.shapes[static_cast<size_t>(t)];
          if (sh.has_mask() || sh.has_penalties()) any_shape = true;
          all_shapes.push_back(sh);
        } else {
          all_shapes.emplace_back();
        }
      }
      if (ch.want_logits) any_logits = true;
      if (ch.top_k > 0) max_topk = std::max(max_topk, ch.top_k);
    }

    last_ver_slots = ch_slots;
    last_ver_offs = ch_offs;
    last_ver_lens = ch_lens;

    const int R = static_cast<int>(tokens.size());
    if (R > ranks[0].buf_rows) fail("mistral5: verify_chains rows {} exceeds buf_rows {}", R, ranks[0].buf_rows);
    const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
    const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? all_shapes.data() : nullptr;

    if (dflash2_sess && d_dflash2_tap_buf) {
      if (n_ch == 1 && R <= 16) {
        spec::dflash2::on_window_begin(dflash2_sess, ch_slots[0], d_dflash2_tap_buf, pids[0], R,
                                       tokens.data(), pids.data(), -1, 0.0f, chains[0].is_relaxed, true);
      } else {
        spec::dflash2::on_window_disarm(dflash2_sess, false);
      }
    }

    std::vector<int32_t> all_am;
    std::vector<std::vector<float>> all_lg;
    std::vector<TopKRow> all_tk;

    const int r_s1 = s1_beg();
    const int r_end = tp_end();
    int min_cells_cap = std::min(ranks[0].max_cells_cap, ranks[static_cast<size_t>(r_s1)].max_cells_cap);
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      min_cells_cap = std::min(min_cells_cap, ranks[static_cast<size_t>(ar)].max_cells_cap);
    }
    if (graphs_enabled && R <= kLl8MaxRows && R * K_top <= min_cells_cap) {
      int max_kv_len = 1;
      for (int32_t p : pids) max_kv_len = std::max(max_kv_len, p + 1);
      run_fast_graph_pass(FastPassKind::Verify, tokens, sids, pids, ch_slots, ch_offs, ch_lens,
                          max_kv_len, any_logits, all_am, any_logits ? &all_lg : nullptr,
                          eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
    } else {
      run_trunk_chunk(RunMode::Verify, tokens, sids, pids, ch_slots, ch_offs, ch_lens, -1, 0);

      // Save d_h_final -> d_h_final_ver for commit_chains (Stage 1 / TP ranks ONLY!)
      for (int r = r_s1; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
      }

      const float* h_ptrs[kMaxWorld] = {};
      for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
      run_lm_head(h_ptrs, R, any_logits, all_am, any_logits ? &all_lg : nullptr,
                  eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
    }

    out.resize(static_cast<size_t>(n_ch));
    for (int ci = 0; ci < n_ch; ++ci) {
      const int off = ch_offs[static_cast<size_t>(ci)];
      const int cl = ch_lens[static_cast<size_t>(ci)];
      out[static_cast<size_t>(ci)].argmax.assign(all_am.begin() + off, all_am.begin() + off + cl);
      if (chains[static_cast<size_t>(ci)].want_logits) {
        out[static_cast<size_t>(ci)].logits.resize(static_cast<size_t>(cl));
        for (int t = 0; t < cl; ++t) {
          out[static_cast<size_t>(ci)].logits[static_cast<size_t>(t)] = std::move(all_lg[static_cast<size_t>(off + t)]);
        }
      } else if (eff_topk > 0 && chains[static_cast<size_t>(ci)].top_k > 0) {
        out[static_cast<size_t>(ci)].topk.resize(static_cast<size_t>(cl));
        for (int t = 0; t < cl; ++t) {
          out[static_cast<size_t>(ci)].topk[static_cast<size_t>(t)] = std::move(all_tk[static_cast<size_t>(off + t)]);
        }
      }
    }

    const double ver_ms = ms_since(t0);
    if (dflash2_sess && R >= 2) {
      spec::dflash2::observe_verify_ms(dflash2_sess, n_ch, R, ver_ms, R);
    }
    st.decode_windows += 1;
    st.mtp_windows += 1;
    st.decode_ms += ver_ms;
  }

  // ---- Exact GDP/Conv/KV/MTP Commit & Rollback ----
  void commit_chains(const std::vector<ChainCommitIn>& commits) {
    if (commits.size() > last_ver_offs.size()) {
      fail("mistral5: commit_chains count {} exceeds last verified chains {}", commits.size(), last_ver_offs.size());
    }
    for (size_t ci = 0; ci < commits.size(); ++ci) {
      const auto& cm = commits[ci];
      if (cm.slot < 0 || cm.slot >= cfg.max_requests || !slots[static_cast<size_t>(cm.slot)].active) {
        fail("mistral5: commit_chains invalid or inactive slot {}", cm.slot);
      }
      const int max_acc = std::min<int>(static_cast<int>(cm.tokens.size()), max_verify_chain);
      if (cm.n_accept_total < 1 || cm.n_accept_total > max_acc) {
        fail("mistral5: commit_chains invalid n_accept_total={} (allowed [1..{}])", cm.n_accept_total, max_acc);
      }
    }
    if (dflash2_sess && d_dflash2_tap_buf && !commits.empty()) {
      if (commits.size() == 1) {
        const auto& cm = commits[0];
        const int sl = cm.slot;
        const int n_acc = cm.n_accept_total;
        const int row_off = last_ver_offs[0];
        const int old_pos = slots[static_cast<size_t>(sl)].pos;
        std::vector<int> rows_i(static_cast<size_t>(n_acc));
        std::vector<int> pos_i(static_cast<size_t>(n_acc));
        for (int j = 0; j < n_acc; ++j) {
          rows_i[static_cast<size_t>(j)] = row_off + j;
          pos_i[static_cast<size_t>(j)] = old_pos + j;
        }
        spec::dflash2::on_commit(dflash2_sess, sl, d_dflash2_tap_buf,
                                 row_off == 0 ? nullptr : rows_i.data(),
                                 pos_i.data(), cm.tokens.data(), n_acc,
                                 /*is_prefill=*/false, ranks[0].stream);
        if (cm.bonus_token >= 0) {
          spec::dflash2::on_bonus_token(dflash2_sess, sl, old_pos + n_acc, cm.bonus_token);
        }
      } else {
        std::vector<std::vector<int>> rows_v(commits.size());
        std::vector<std::vector<int>> pos_v(commits.size());
        std::vector<spec::dflash2::CommitItem> citems(commits.size());
        for (size_t ci = 0; ci < commits.size(); ++ci) {
          const auto& cm = commits[ci];
          const int sl = cm.slot;
          const int n_acc = cm.n_accept_total;
          const int row_off = last_ver_offs[ci];
          const int old_pos = slots[static_cast<size_t>(sl)].pos;
          rows_v[ci].resize(static_cast<size_t>(n_acc));
          pos_v[ci].resize(static_cast<size_t>(n_acc));
          for (int j = 0; j < n_acc; ++j) {
            rows_v[ci][static_cast<size_t>(j)] = row_off + j;
            pos_v[ci][static_cast<size_t>(j)] = old_pos + j;
          }
          citems[ci] = {sl, rows_v[ci].data(), pos_v[ci].data(), cm.tokens.data(), n_acc};
        }
        spec::dflash2::on_commit_batch(dflash2_sess, d_dflash2_tap_buf, citems.data(),
                                       static_cast<int>(citems.size()),
                                       /*is_prefill=*/false, ranks[0].stream);
      }
    }

    for (size_t ci = 0; ci < commits.size(); ++ci) {
      const auto& cm = commits[ci];
      const int sl = cm.slot;
      const int n_acc = cm.n_accept_total;
      const int step_idx = n_acc - 1;  // [0 .. cl-1]
      const int row_off = last_ver_offs[ci];
      SlotMeta& sm = slots[static_cast<size_t>(sl)];
      const int old_pos = sm.pos;

      // 0. If draft step 0 was skipped (e.g. lossless Grammar Jump), backfill MTP KV at old_pos - 1
      //    using the still-intact committed d_slot_h_final BEFORE overwriting it below!
      const int r_s1 = s1_beg();
      const int r_end = tp_end();
      if (mtp_mf && old_pos > 0 && sm.mtp_kv_pos < old_pos && !cm.tokens.empty()) {
        if (mtp_graphs_enabled) {
          mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupSlot, {cm.tokens[0]}, {sl}, {old_pos - 1});
        } else {
          const float* h_prevs[kMaxWorld] = {};
          for (int r = r_s1; r < r_end; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
          }
          mtp_warmup_kv_pairs({cm.tokens[0]}, {sl}, {old_pos - 1}, h_prevs);
        }
      }

      // 1. Copy exact post-accept GDP S & conv state from verify buffer into live slot state!
      for (int r = 0; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (Rk.n_gdp_local > 0) {
          const size_t s_slot_elems = static_cast<size_t>(Rk.n_gdp_local) * Rk.H_l * 64 * 128;
          const size_t c_slot_elems = static_cast<size_t>(Rk.n_gdp_local) * 3 * Rk.H_l * 704;
          const size_t ver_idx = ci * static_cast<size_t>(max_verify_chain) + static_cast<size_t>(step_idx);
          VX_CK(cudaMemcpyAsync(Rk.d_gdp_S + static_cast<size_t>(sl) * s_slot_elems,
                                Rk.d_gdp_S_ver + ver_idx * s_slot_elems,
                                s_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_gdp_conv + static_cast<size_t>(sl) * c_slot_elems,
                                Rk.d_gdp_conv_ver + ver_idx * c_slot_elems,
                                c_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        }
        if (Rk.owns_head_and_mtp) {
          VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(sl) * D,
                                Rk.d_h_final_ver + static_cast<size_t>(row_off + step_idx) * D,
                                static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        }
      }

      // 2. Refresh MTP KV positions [old_pos .. old_pos + n_acc - 2] using EXACT trunk h_final_ver[0..n_acc-2]!
      // (Position old_pos - 1 was already written either in draft step 0 or in step 0 above!)
      if (mtp_mf && n_acc > 1) {
        std::vector<int32_t> mt, ms, mp;
        for (int j = 1; j < n_acc; ++j) {
          mt.push_back(cm.tokens[static_cast<size_t>(j)]);
          ms.push_back(sl);
          mp.push_back(old_pos + j - 1);
        }
        if (mtp_graphs_enabled && row_off == 0 && static_cast<int>(mt.size()) <= kLl8MaxRows) {
          mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupVer, mt, ms, mp);
        } else {
          const float* h_prevs[kMaxWorld] = {};
          for (int r = r_s1; r < r_end; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final_ver + static_cast<size_t>(row_off) * D;
          }
          mtp_warmup_kv_pairs(mt, ms, mp, h_prevs);
        }
      }

      sm.pos = old_pos + n_acc;
      sm.mtp_kv_pos = std::max(0, sm.pos - 1);
      sm.has_h_final = true;
      st.decode_tokens += static_cast<uint64_t>(n_acc);
      st.mtp_drafted += static_cast<uint64_t>(std::max<int>(0, static_cast<int>(cm.tokens.size()) - 1));
      st.mtp_accepted += static_cast<uint64_t>(std::max<int>(0, n_acc - 1));
    }
  }

  // ---- Host-RAM Slot Snapshots / Restore ----
  int64_t snapshot_slot(int slot) {
    if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) return -1;
    const SlotMeta& sm = slots[static_cast<size_t>(slot)];
    HostSnapshot hs;
    hs.pos = sm.pos;
    hs.has_h_final = sm.has_h_final;
    hs.gdp_S.resize(static_cast<size_t>(W));
    hs.gdp_conv.resize(static_cast<size_t>(W));
    const size_t kv_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamSynchronize(Rk.stream));
      if (Rk.n_gdp_local <= 0) continue;
      const size_t sb = static_cast<size_t>(Rk.n_gdp_local) * Rk.H_l * 64 * 128 * sizeof(float);
      const size_t cb = static_cast<size_t>(Rk.n_gdp_local) * 3 * Rk.H_l * 704 * sizeof(float);
      hs.gdp_S[static_cast<size_t>(r)].resize(sb);
      hs.gdp_conv[static_cast<size_t>(r)].resize(cb);
      VX_CK(cudaMemcpy(hs.gdp_S[static_cast<size_t>(r)].data(),
                       Rk.d_gdp_S + static_cast<size_t>(slot) * Rk.n_gdp_local * Rk.H_l * 64 * 128, sb, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hs.gdp_conv[static_cast<size_t>(r)].data(),
                       Rk.d_gdp_conv + static_cast<size_t>(slot) * Rk.n_gdp_local * 3 * Rk.H_l * 704, cb, cudaMemcpyDeviceToHost));
    }
    // KV / Indexer (stage-aware for PP-Hybrid!) & h_final / MTP KV (Stage 1 lead)
    {
      RankCtx& RS1 = ranks[static_cast<size_t>(s1_beg())];
      VX_CK(cudaSetDevice(RS1.dev));
      hs.h_final.resize(static_cast<size_t>(D) * sizeof(float));
      VX_CK(cudaMemcpy(hs.h_final.data(), RS1.d_slot_h_final + static_cast<size_t>(slot) * D,
                       hs.h_final.size(), cudaMemcpyDeviceToHost));
      if (sm.pos > 0) {
        const size_t per_l_kv = static_cast<size_t>(sm.pos) * 256 * kv_eb;
        const size_t per_l_ix = static_cast<size_t>(sm.pos) * 128 * kv_eb;
        hs.kv_k.resize(static_cast<size_t>(n_mqa) * per_l_kv);
        hs.kv_v.resize(static_cast<size_t>(n_mqa) * per_l_kv);
        hs.idx_k.resize(static_cast<size_t>(n_mqa) * per_l_ix);
        for (int ql = 0; ql < n_mqa; ++ql) {
          const bool in_s0 = pp_hybrid && (ql < ranks[0].n_mqa_local);
          const RankCtx& Rsrc = in_s0 ? ranks[0] : RS1;
          const int lql = ql - Rsrc.mqa_beg;
          VX_CK(cudaSetDevice(Rsrc.dev));
          const size_t off_kv = (static_cast<size_t>(slot) * Rsrc.n_mqa_local + lql) * cfg.max_context * 256 * kv_eb;
          const size_t off_ix = (static_cast<size_t>(slot) * Rsrc.n_mqa_local + lql) * cfg.max_context * 128 * kv_eb;
          VX_CK(cudaMemcpy(hs.kv_k.data() + static_cast<size_t>(ql) * per_l_kv,
                           static_cast<const uint8_t*>(Rsrc.d_kv_k) + off_kv, per_l_kv, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hs.kv_v.data() + static_cast<size_t>(ql) * per_l_kv,
                           static_cast<const uint8_t*>(Rsrc.d_kv_v) + off_kv, per_l_kv, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hs.idx_k.data() + static_cast<size_t>(ql) * per_l_ix,
                           static_cast<const uint8_t*>(Rsrc.d_idx_k) + off_ix, per_l_ix, cudaMemcpyDeviceToHost));
        }
        if (mtp_mf && sm.pos > 1) {
          VX_CK(cudaSetDevice(RS1.dev));
          const size_t mkv = static_cast<size_t>(sm.pos - 1) * 256 * kv_eb;
          const size_t mix = static_cast<size_t>(sm.pos - 1) * 128 * kv_eb;
          hs.mtp_kv_k.resize(mkv);
          hs.mtp_kv_v.resize(mkv);
          hs.mtp_idx_k.resize(mix);
          const size_t okv = static_cast<size_t>(slot) * cfg.max_context * 256 * kv_eb;
          const size_t oix = static_cast<size_t>(slot) * cfg.max_context * 128 * kv_eb;
          VX_CK(cudaMemcpy(hs.mtp_kv_k.data(), static_cast<const uint8_t*>(RS1.d_mtp_kv_k) + okv, mkv, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hs.mtp_kv_v.data(), static_cast<const uint8_t*>(RS1.d_mtp_kv_v) + okv, mkv, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hs.mtp_idx_k.data(), static_cast<const uint8_t*>(RS1.d_mtp_idx_k) + oix, mix, cudaMemcpyDeviceToHost));
        }
      }
    }
    const int64_t id = next_snap_id++;
    snaps.emplace(id, std::move(hs));
    return id;
  }

  bool restore_slot(int64_t snap_id, int slot) {
    auto it = snaps.find(snap_id);
    if (it == snaps.end() || slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
      return false;
    }
    const HostSnapshot& hs = it->second;
    const size_t kv_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      if (Rk.n_gdp_local > 0) {
        VX_CK(cudaMemcpyAsync(Rk.d_gdp_S + static_cast<size_t>(slot) * Rk.n_gdp_local * Rk.H_l * 64 * 128,
                              hs.gdp_S[static_cast<size_t>(r)].data(), hs.gdp_S[static_cast<size_t>(r)].size(),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_gdp_conv + static_cast<size_t>(slot) * Rk.n_gdp_local * 3 * Rk.H_l * 704,
                              hs.gdp_conv[static_cast<size_t>(r)].data(), hs.gdp_conv[static_cast<size_t>(r)].size(),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      if (Rk.owns_head_and_mtp) {
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                              hs.h_final.data(), hs.h_final.size(), cudaMemcpyHostToDevice, Rk.stream));
      }
      if (hs.pos > 0) {
        const size_t per_l_kv = static_cast<size_t>(hs.pos) * 256 * kv_eb;
        const size_t per_l_ix = static_cast<size_t>(hs.pos) * 128 * kv_eb;
        for (int lql = 0; lql < Rk.n_mqa_local; ++lql) {
          const int ql = Rk.mqa_beg + lql;
          const size_t off_kv = (static_cast<size_t>(slot) * Rk.n_mqa_local + lql) * cfg.max_context * 256 * kv_eb;
          const size_t off_ix = (static_cast<size_t>(slot) * Rk.n_mqa_local + lql) * cfg.max_context * 128 * kv_eb;
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_k) + off_kv,
                                hs.kv_k.data() + static_cast<size_t>(ql) * per_l_kv, per_l_kv,
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_v) + off_kv,
                                hs.kv_v.data() + static_cast<size_t>(ql) * per_l_kv, per_l_kv,
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_idx_k) + off_ix,
                                hs.idx_k.data() + static_cast<size_t>(ql) * per_l_ix, per_l_ix,
                                cudaMemcpyHostToDevice, Rk.stream));
        }
        if (Rk.owns_head_and_mtp && mtp_mf && !hs.mtp_kv_k.empty()) {
          const size_t okv = static_cast<size_t>(slot) * cfg.max_context * 256 * kv_eb;
          const size_t oix = static_cast<size_t>(slot) * cfg.max_context * 128 * kv_eb;
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_k) + okv, hs.mtp_kv_k.data(), hs.mtp_kv_k.size(),
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_v) + okv, hs.mtp_kv_v.data(), hs.mtp_kv_v.size(),
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_idx_k) + oix, hs.mtp_idx_k.data(), hs.mtp_idx_k.size(),
                                cudaMemcpyHostToDevice, Rk.stream));
        }
      }
    }
    slots[static_cast<size_t>(slot)].pos = hs.pos;
    slots[static_cast<size_t>(slot)].mtp_kv_pos = std::max(0, hs.pos - 1);
    slots[static_cast<size_t>(slot)].has_h_final = hs.has_h_final;
    if (dflash2_sess && hs.pos > 0) spec::dflash2::invalidate_req(dflash2_sess, slot);
    return true;
  }

  bool dflash2_draft_batch(const std::vector<DFlash2DraftReq>& reqs,
                           std::vector<std::vector<int32_t>>& out_tokens,
                           std::vector<std::vector<float>>& out_q,
                           std::vector<uint8_t>& out_handled,
                           std::vector<std::vector<int32_t>>* out_topi) {
    out_tokens.assign(reqs.size(), {});
    out_q.assign(reqs.size(), {});
    out_handled.assign(reqs.size(), 0);
    if (out_topi) out_topi->assign(reqs.size(), {});
    if (!d2_active || !dflash2_sess || reqs.empty()) return false;

    std::vector<spec::dflash2::DraftReq> d2r(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
      const auto& r = reqs[i];
      auto& o = d2r[i];
      o.req = r.slot;
      o.root_token = r.root_token;
      o.root_pos = (r.slot >= 0 && r.slot < cfg.max_requests) ? slots[static_cast<size_t>(r.slot)].pos : 0;
      const int lim = std::min(r.max_draft, std::max(0, max_verify_chain - 1));
      o.max_draft = lim;
      o.burst_max_draft = lim;
      o.hist = r.hist;
      o.hist_len = r.hist_len;
      o.eos_token = r.eos_token;
      o.allow_suffix = r.allow_suffix;
      o.prose_now = r.prose_now;
      o.relax_on = r.relax_on;
      o.greedy_unshaped = r.greedy_unshaped;
      o.has_grammar = r.has_grammar;
    }
    double dms = 0.0;
    return spec::dflash2::propose_standalone_batch(
        dflash2_sess, d2r, out_tokens, out_q, out_handled, &dms, out_topi,
        /*out_branches0=*/nullptr, max_verify_chain, /*max_save_branches=*/0);
  }

  float dmtp_min_t1_p(bool is_relaxed) const {
    return (info.is_dmtp && dflash2_sess) ? spec::dflash2::dmtp_min_t1_p(dflash2_sess, is_relaxed) : 1.0f;
  }

  void dmtp_note_skip_low_t1() {
    if (dflash2_sess) spec::dflash2::note_dmtp_skip_low_t1(dflash2_sess);
  }

  bool dmtp_kick_async(int slot, int32_t root_token, int32_t t1_token) {
    if (!info.is_dmtp || !dflash2_sess || slot < 0 || slot >= cfg.max_requests) return false;
    return spec::dflash2::kick_dmtp_async(dflash2_sess, slot, root_token,
                                          slots[static_cast<size_t>(slot)].pos, t1_token);
  }

  bool dmtp_propose_chain(int slot, int32_t root_token, int32_t t1_token, float t1_prob,
                          int cap, int32_t eos_token, bool is_relaxed,
                          std::vector<int32_t>& out_ext_tokens,
                          std::vector<float>& out_ext_q,
                          std::vector<int32_t>* out_topi,
                          bool return_all_raw) {
    if (!info.is_dmtp || !dflash2_sess || slot < 0 || slot >= cfg.max_requests) return false;
    const int eff_cap = std::min(cap, std::max(0, max_verify_chain - 1));
    double dms = 0.0;
    return spec::dflash2::propose_dmtp_chain(
        dflash2_sess, slot, root_token, slots[static_cast<size_t>(slot)].pos,
        t1_token, t1_prob, eff_cap, eos_token, is_relaxed,
        out_ext_tokens, out_ext_q, &dms,
        /*out_branches=*/nullptr, max_verify_chain, /*max_save_branches=*/0,
        /*verify_buckets=*/nullptr, out_topi, return_all_raw);
  }

  // Offline teacher-forced 1-layer Native MTP replay over existing D2TAP02 files -> paired MTPHID1 (.mtphid)
  int replay_mtphid_from_d2tap_list(const std::string& list_path) {
    if (!mtp_mf) fail("mistral5 mtphid-replay: mistral5_mtp sidecar is not loaded");
    std::ifstream lf(platform::utf8_path(list_path));
    if (!lf.good()) fail("mistral5 mtphid-replay: cannot open list '{}'", list_path);
    std::vector<std::string> files;
    for (std::string line; std::getline(lf, line);) {
      while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
      if (!line.empty()) files.push_back(line);
    }
    if (files.empty()) fail("mistral5 mtphid-replay: empty file list '{}'", list_path);

    const int r_s1 = s1_beg();
    const int r_end = tp_end();
    const int sl = open_slot();
    if (sl < 0) fail("mistral5 mtphid-replay: no free slot");
    struct ReplaySlotGuard {
      Impl* self;
      int slot;
      ~ReplaySlotGuard() {
        if (slot >= 0) self->close_slot(slot);
      }
    } slot_guard{this, sl};
    int chunk_cap = std::min({cfg.prefill_chunk, ranks[static_cast<size_t>(r_s1)].buf_rows, 256});
    if (ranks[static_cast<size_t>(r_s1)].max_cells_cap > 0) {
      chunk_cap = std::min(chunk_cap, std::max(1, ranks[static_cast<size_t>(r_s1)].max_cells_cap / std::max(1, K_top)));
    }

    auto run_mtp_forward = [&](const std::vector<int32_t>& tokens,
                               const std::vector<float>& aligned_final,
                               int n_rows, int max_chunk,
                               std::vector<float>& out_h_f32) {
      out_h_f32.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(D));
      std::vector<int32_t> c_toks, c_sids, c_pids;
      for (int c0 = 0; c0 < n_rows; c0 += max_chunk) {
        const int cb = std::min(max_chunk, n_rows - c0);
        c_toks.resize(static_cast<size_t>(cb));
        c_sids.assign(static_cast<size_t>(cb), sl);
        c_pids.resize(static_cast<size_t>(cb));
        for (int j = 0; j < cb; ++j) {
          c_toks[static_cast<size_t>(j)] = tokens[static_cast<size_t>(c0 + j + 1)];
          c_pids[static_cast<size_t>(j)] = c0 + j;
        }
        const float* h_src = aligned_final.data() + static_cast<size_t>(c0) * static_cast<size_t>(D);
        begin_ll8_pass();
        gather_embeddings_to_gpus(c_toks, r_s1, r_end, pp_hybrid);
        for (int r = r_s1; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, c_sids.data(), static_cast<size_t>(cb) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, c_pids.data(), static_cast<size_t>(cb) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_h_final, h_src, static_cast<size_t>(cb) * static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyHostToDevice, Rk.stream));
          const bool det = det_mode();
          kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, Rk.d_h_final, Rk.mtp.norm_h,
                                          rms_eps, Rk.d_mtp_cat, cb, D, Rk.stream);
          kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                                 cb, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, cb, D, Rk.stream);
        }
        run_mqa_dsa(cb, c0 + cb, /*is_prefill_single=*/(cb > 1), sl, c0, 1, 0, /*is_mtp=*/true, r_s1, r_end, 1);
        for (int r = r_s1; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(cb) * D, Rk.stream);
          kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, cb, D, Rk.stream);
          kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, cb, D, Rk.stream);
        }
        run_latent_moe(cb, 0, /*is_mtp=*/true, r_s1, r_end, 1);
        for (int r = r_s1; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(cb) * D_lat;
          kern::launch_m5_add2(Rk.d_mtp_x, Rk.d_mtp_res, Rk.d_u_routed, u_sh, static_cast<int64_t>(cb) * D, Rk.stream);
          kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.final_norm, rms_eps, Rk.d_h_final, cb, D, Rk.stream);
        }
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r_s1)].dev));
        VX_CK(cudaMemcpyAsync(out_h_f32.data() + static_cast<size_t>(c0) * static_cast<size_t>(D),
                              ranks[static_cast<size_t>(r_s1)].d_h_final, static_cast<size_t>(cb) * static_cast<size_t>(D) * sizeof(float),
                              cudaMemcpyDeviceToHost, ranks[static_cast<size_t>(r_s1)].stream));
        for (int r = r_s1; r < r_end; ++r) {
          VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
          VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
        }
      }
    };

    const auto t0 = std::chrono::steady_clock::now();
    int done_files = 0;
    int skip_files = 0;
    uint64_t total_rows_done = 0;
    bool verified_first = false;

    for (size_t fi = 0; fi < files.size(); ++fi) {
      const std::string& p = files[fi];
      if (p.size() <= 6 || p.compare(p.size() - 6, 6, ".d2tap") != 0) {
        ++skip_files;
        continue;
      }
      const std::string mp = p.substr(0, p.size() - 6) + ".mtphid";
      std::ifstream f(platform::utf8_path(p), std::ios::binary);
      if (!f.good()) { ++skip_files; continue; }
      char magic[8] = {};
      int32_t hdr[6] = {};
      f.read(magic, 8);
      f.read(reinterpret_cast<char*>(hdr), 24);
      if (!f.good() || std::memcmp(magic, "D2TAP02", 7) != 0) { ++skip_files; continue; }
      const int fH = hdr[0];
      const int nlayers = hdr[1];
      const int prompt_len = hdr[2];
      const int total_taps = hdr[3];
      const int total_tokens = hdr[4];
      if (fH != D || nlayers < 6 || nlayers > 64 || total_taps < 2 || total_tokens < 3 ||
          total_taps > 1'000'000 || total_tokens > 1'000'000 || prompt_len < 0 || prompt_len > total_tokens) {
        ++skip_files;
        continue;
      }

      std::vector<int32_t> tokens(static_cast<size_t>(total_tokens));
      std::vector<int32_t> tap_pos(static_cast<size_t>(total_taps));
      std::vector<uint16_t> taps_raw(static_cast<size_t>(total_taps) * static_cast<size_t>(nlayers) * static_cast<size_t>(D));
      f.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
      f.read(reinterpret_cast<char*>(tap_pos.data()), static_cast<std::streamsize>(tap_pos.size() * sizeof(int32_t)));
      f.read(reinterpret_cast<char*>(taps_raw.data()), static_cast<std::streamsize>(taps_raw.size() * sizeof(uint16_t)));
      if (!f.good()) { ++skip_files; continue; }

      int max_pos = -1;
      for (int i = 0; i < total_taps; ++i) {
        const int pos = tap_pos[static_cast<size_t>(i)];
        if (pos < 0) {
          fail("mistral5 mtphid-replay: '{}' contains negative tap_pos[{}]={}", p, i, pos);
        }
        max_pos = std::max(max_pos, pos);
      }
      const int max_allowed_rows = cfg.max_context - 1;
      if (total_taps > max_allowed_rows || max_pos >= max_allowed_rows) {
        fail("mistral5 mtphid-replay: '{}' has total_taps={} (max_pos={}) exceeding max_context-1={}; "
             "pass --ctx {} or higher (refusing to truncate output)",
             p, total_taps, max_pos, max_allowed_rows, std::max(total_taps, max_pos + 1) + 1);
      }

      const int l_cap = max_pos + 1;
      std::vector<uint8_t> seen(static_cast<size_t>(l_cap), 0);
      std::vector<float> aligned_final(static_cast<size_t>(l_cap) * static_cast<size_t>(D), 0.0f);
      for (int i = 0; i < total_taps; ++i) {
        const int pos = tap_pos[static_cast<size_t>(i)];
        const uint16_t* src = taps_raw.data() +
            (static_cast<size_t>(i) * static_cast<size_t>(nlayers) + 5ULL) * static_cast<size_t>(D);
        float* dst = aligned_final.data() + static_cast<size_t>(pos) * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d) {
          __half hv;
          std::memcpy(&hv, src + d, sizeof(uint16_t));
          dst[d] = __half2float(hv);
        }
        seen[static_cast<size_t>(pos)] = 1;
      }
      int l_valid = 0;
      while (l_valid < l_cap && seen[static_cast<size_t>(l_valid)]) ++l_valid;
      if (l_valid < l_cap) {
        fail("mistral5 mtphid-replay: '{}' has non-contiguous tap positions (first gap at pos {} of {})",
             p, l_valid, l_cap);
      }
      const int n_rows = std::min(l_valid, total_tokens - 1);
      if (n_rows < 4) { ++skip_files; continue; }
      if (prompt_len > n_rows + 1) {
        fail("mistral5 mtphid-replay: '{}' has prompt_len={} > n_rows+1={} (refusing to write inconsistent header)",
             p, prompt_len, n_rows + 1);
      }

      std::vector<float> h_chunked;
      run_mtp_forward(tokens, aligned_final, n_rows, chunk_cap, h_chunked);

      // Built-in bit-exact & T1-alignment self-check on the first valid file!
      if (!verified_first) {
        verified_first = true;
        const int n_chk = std::min(n_rows, 96);
        std::vector<float> h_seq;
        run_mtp_forward(tokens, aligned_final, n_chk, 1, h_seq);
        double dot = 0.0, na = 0.0, nb = 0.0, max_ad = 0.0;
        for (size_t i = 0; i < h_seq.size(); ++i) {
          const double a = h_chunked[i], b = h_seq[i];
          dot += a * b;
          na += a * a;
          nb += b * b;
          max_ad = std::max(max_ad, std::fabs(a - b));
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        // Also verify MTP LM-head T1 accuracy over generation tokens (proves 0 off-by-one!)
        const int g0 = std::max(0, std::min(prompt_len, n_rows - 2));
        const int g1 = std::min(n_rows - 1, total_tokens - 2);
        int t1_hits = 0, t1_tot = 0;
        if (g1 > g0) {
          const int ng = std::min(g1 - g0, ranks[static_cast<size_t>(r_s1)].logits_rows_cap);
          for (int r = r_s1; r < r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaMemcpyAsync(Rk.d_h_final, h_chunked.data() + static_cast<size_t>(g0) * static_cast<size_t>(D),
                                  static_cast<size_t>(ng) * static_cast<size_t>(D) * sizeof(float),
                                  cudaMemcpyHostToDevice, Rk.stream));
          }
          const float* h_ptrs[kMaxWorld] = {};
          for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
          std::vector<int32_t> am;
          run_lm_head(h_ptrs, ng, false, am, nullptr);
          for (int j = 0; j < ng; ++j) {
            if (am[static_cast<size_t>(j)] == tokens[static_cast<size_t>(g0 + j + 2)]) ++t1_hits;
            ++t1_tot;
          }
        }
        std::printf("mistral5 mtphid-replay SELF-CHECK (file0=%s, n_rows=%d, chk=%d): "
                    "chunk_vs_seq cos=%.6f max_abs=%.4e | MTP_T1_acc=%d/%d (%.1f%%)\n",
                    p.c_str(), n_rows, n_chk, cos_sim, max_ad,
                    t1_hits, t1_tot, t1_tot > 0 ? 100.0 * t1_hits / t1_tot : 0.0);
        std::fflush(stdout);
        if (cos_sim < 0.999) {
          fail("mistral5 mtphid-replay: chunk_vs_seq cos_sim={} < 0.999!", cos_sim);
        }
      }

      std::vector<uint8_t> m_valid(static_cast<size_t>(n_rows), 1);
      std::vector<uint16_t> m_hid(static_cast<size_t>(n_rows) * static_cast<size_t>(D));
      for (size_t i = 0; i < m_hid.size(); ++i) {
        const __half hv = __float2half_rn(h_chunked[i]);
        std::memcpy(m_hid.data() + i, &hv, sizeof(uint16_t));
      }

      // Atomic write via same-directory temp file + strict flush/close/size verification so
      // partial writes or ENOSPC never corrupt or overwrite an existing .mtphid file.
      const std::filesystem::path dst_path = platform::utf8_path(mp);
      const std::filesystem::path tmp_path = platform::utf8_path(mp + ".tmp");
      const uint64_t expected_bytes =
          8ULL + 16ULL + static_cast<uint64_t>(m_valid.size()) + static_cast<uint64_t>(m_hid.size()) * sizeof(uint16_t);
      auto cleanup_tmp = [&]() noexcept {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
      };
      {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out.good()) {
          cleanup_tmp();
          fail("mistral5 mtphid-replay: cannot open temp output '{}'", mp + ".tmp");
        }
        const char mmagic[8] = {'M', 'T', 'P', 'H', 'I', 'D', '1', '\0'};
        const int32_t mhdr[4] = {D, n_rows, n_rows, prompt_len};
        out.write(mmagic, 8);
        out.write(reinterpret_cast<const char*>(mhdr), 16);
        out.write(reinterpret_cast<const char*>(m_valid.data()), static_cast<std::streamsize>(m_valid.size()));
        out.write(reinterpret_cast<const char*>(m_hid.data()),
                  static_cast<std::streamsize>(m_hid.size() * sizeof(uint16_t)));
        out.flush();
        const bool write_ok = out.good();
        out.close();
        if (!write_ok || out.fail()) {
          cleanup_tmp();
          fail("mistral5 mtphid-replay: failed writing/closing '{}'", mp + ".tmp");
        }
      }
      std::error_code fs_ec;
      const uint64_t actual_bytes = std::filesystem::file_size(tmp_path, fs_ec);
      if (fs_ec || actual_bytes != expected_bytes) {
        cleanup_tmp();
        fail("mistral5 mtphid-replay: size mismatch on '{}' (wrote {} bytes, expected {})",
             mp + ".tmp", fs_ec ? 0ULL : actual_bytes, expected_bytes);
      }
      std::filesystem::rename(tmp_path, dst_path, fs_ec);
      if (fs_ec) {
        cleanup_tmp();
        fail("mistral5 mtphid-replay: atomic rename '{}' -> '{}' failed: {}",
             mp + ".tmp", mp, fs_ec.message());
      }
      ++done_files;
      total_rows_done += static_cast<uint64_t>(n_rows);
      if (done_files % 250 == 0 || fi + 1 == files.size()) {
        const double el = ms_since(t0) * 1e-3;
        std::printf("mistral5 mtphid-replay: %d/%zu files (%llu rows, skipped=%d) in %.1fs (%.0f tok/s)\n",
                    done_files, files.size(), static_cast<unsigned long long>(total_rows_done),
                    skip_files, el, el > 0.0 ? static_cast<double>(total_rows_done) / el : 0.0);
        std::fflush(stdout);
      }
    }
    return 0;
  }

  int run_kcheck() {
    if (const auto rlist = platform::env_utf8("VX_M5_REPLAY_MTPHID_LIST"); rlist && !rlist->empty()) {
      return replay_mtphid_from_d2tap_list(*rlist);
    }
    auto count_bit_diffs = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs) -> size_t {
      max_abs = 0.0;
      const size_t n = std::min(a.size(), b.size());
      size_t diffs = (a.size() == b.size()) ? 0 : std::max(a.size(), b.size()) - n;
      for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(uint32_t));
        std::memcpy(&ub, &b[i], sizeof(uint32_t));
        if (ua != ub) ++diffs;
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
      }
      return diffs;
    };

    // 1. End-to-end smoke & consistency check: compare 4-token chunk prefill vs 4 single-token decodes!
    const std::vector<int32_t> toks = {1, 22177, 1309, 1032};
    const int s_dec = open_slot();
    const int s_pf = open_slot();
    if (s_dec < 0 || s_pf < 0) fail("mistral5 kcheck: need at least 2 slots");

    std::vector<float> lg_dec, lg_pf;
    int32_t am_dec = -1, am_pf = -1;
    for (size_t i = 0; i < toks.size(); ++i) {
      StepOut so;
      decode_batch({{s_dec, toks[i], i + 1 == toks.size()}}, so);
      am_dec = so.argmax[0];
      if (i + 1 == toks.size()) lg_dec = std::move(so.logits[0]);
    }
    prefill(s_pf, toks, true, &lg_pf, &am_pf, false, nullptr);

    double max_diff = 0.0;
    const size_t bit_diffs_4 = count_bit_diffs(lg_dec, lg_pf, max_diff);
    double m_dec = -1e30, m_pf = -1e30;
    for (size_t i = 0; i < lg_dec.size(); ++i) {
      m_dec = std::max(m_dec, static_cast<double>(lg_dec[i]));
      m_pf = std::max(m_pf, static_cast<double>(lg_pf[i]));
    }
    double z_dec = 0.0, z_pf = 0.0;
    for (size_t i = 0; i < lg_dec.size(); ++i) {
      z_dec += std::exp(static_cast<double>(lg_dec[i]) - m_dec);
      z_pf += std::exp(static_cast<double>(lg_pf[i]) - m_pf);
    }
    const double lzd = std::log(z_dec) + m_dec;
    const double lzp = std::log(z_pf) + m_pf;
    double kl = 0.0;
    for (size_t i = 0; i < lg_dec.size(); ++i) {
      const double lp = static_cast<double>(lg_dec[i]) - lzd;
      const double lq = static_cast<double>(lg_pf[i]) - lzp;
      const double p = std::exp(lp);
      if (p > 1e-12) kl += p * (lp - lq);
    }
    std::printf("mistral5 kcheck: 4-tok decode vs prefill: argmax_dec=%d argmax_pf=%d bit_diffs=%zu max_abs_diff=%.4e kl=%.4e\n",
                am_dec, am_pf, bit_diffs_4, max_diff, kl);
    close_slot(s_dec);
    close_slot(s_pf);

    // In exact/reproducible modes, require bit-identical logits (bit_diffs == 0).
    // In default mode, non-deterministic KS=4 Split-K atomicAdd + FP16 VTQ prefill rounding (~1e-6)
    // can flip a single near-tie in the 512-expert MoE router (measured KL ~1.6e-4, argmax identical),
    // so match vx-prefill --decode-check's KL < 1e-3 gate plus bounded max_abs_diff < 0.5.
    bool ok = (am_dec == am_pf) &&
              (det_mode() ? (bit_diffs_4 == 0) : (kl < 1e-3 && max_diff < 0.5));

    // 2. Reproducible/Exact batch-size invariance gates (P1-09):
    //    (a) 65-row vs 69-row identical prefix prefill row[64] bitwise invariance (crosses 64-row MoE chunk & KS/R_BLK boundaries)
    //    (b) Single-request (R=1) vs multi-request (R=2..3, mixed positions) batched decode bitwise invariance
    if (det_mode()) {
      if (cfg.max_context >= 69) {
        const int32_t tok_mod = std::max(2, std::min(V - 1, 32000));
        std::vector<int32_t> toks69(69);
        toks69[0] = 1;
        for (int i = 1; i < 69; ++i) toks69[static_cast<size_t>(i)] = 1 + ((i * 997 + 13) % tok_mod);
        std::vector<int32_t> toks65(toks69.begin(), toks69.begin() + 65);

        const int s65 = open_slot();
        const int s69 = open_slot();
        if (s65 < 0 || s69 < 0) fail("mistral5 kcheck: need at least 2 slots for 65-vs-69 invariance check");
        std::vector<float> lg65;
        int32_t am65 = -1;
        prefill(s65, toks65, true, &lg65, &am65, false, nullptr);
        std::vector<std::vector<float>> all69;
        prefill(s69, toks69, false, nullptr, nullptr, true, &all69);
        double max_d65 = 0.0;
        const size_t diff_65_69 =
            (all69.size() > 64) ? count_bit_diffs(lg65, all69[64], max_d65) : static_cast<size_t>(V);
        std::printf("mistral5 kcheck: reproducible 65-vs-69 prefix row[64]: bit_diffs=%zu max_abs_diff=%.4e\n",
                    diff_65_69, max_d65);
        close_slot(s65);
        close_slot(s69);
        if (diff_65_69 != 0) ok = false;
      }

      const int multi_r = std::min(3, cfg.max_requests);
      if (multi_r >= 2 && cfg.max_context >= 16) {
        std::vector<int> mslots;
        mslots.reserve(static_cast<size_t>(multi_r));
        for (int m = 0; m < multi_r; ++m) {
          const int sl = open_slot();
          if (sl < 0) fail("mistral5 kcheck: failed to open slot for multi-request invariance check");
          mslots.push_back(sl);
        }
        // Offset sibling slots to distinct positions before concurrent batched decode with toks[0..3]
        prefill(mslots[1], {1, 500, 1200, 2345}, false, nullptr, nullptr, false, nullptr);
        if (multi_r >= 3) {
          prefill(mslots[2], {1, 888, 999, 1001, 2002, 3003}, false, nullptr, nullptr, false, nullptr);
        }
        std::vector<float> lg_multi;
        int32_t am_multi = -1;
        for (size_t i = 0; i < toks.size(); ++i) {
          std::vector<StepRowIn> batch;
          batch.push_back({mslots[0], toks[i], i + 1 == toks.size()});
          batch.push_back({mslots[1], static_cast<int32_t>(300 + i), false});
          if (multi_r >= 3) batch.push_back({mslots[2], static_cast<int32_t>(700 + i), false});
          StepOut so;
          decode_batch(batch, so);
          am_multi = so.argmax[0];
          if (i + 1 == toks.size()) lg_multi = std::move(so.logits[0]);
        }
        double max_dm = 0.0;
        const size_t diff_multi = count_bit_diffs(lg_dec, lg_multi, max_dm);
        std::printf("mistral5 kcheck: reproducible R=1 vs R=%d mixed-pos decode: argmax=%d bit_diffs=%zu max_abs_diff=%.4e\n",
                    multi_r, am_multi, diff_multi, max_dm);
        for (int sl : mslots) close_slot(sl);
        if (diff_multi != 0 || am_multi != am_dec) ok = false;
      }
    }
    return ok ? 0 : 2;
  }
};

// ---- Mistral5Engine Pimpl forwarding ----

Mistral5Engine::Mistral5Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Mistral5Config& cfg) {
  try {
    impl_ = std::make_unique<Impl>(mf, mb, cfg);
    impl_->init(/*allow_ep_aux=*/true);
  } catch (const Impl::EpAuxFallbackSignal& sig) {
    std::fprintf(stderr, "mistral5: note: %s; falling back to standard TP+EP S3 offload\n", sig.reason.c_str());
    impl_.reset();
    impl_ = std::make_unique<Impl>(mf, mb, cfg);
    impl_->init(/*allow_ep_aux=*/false);
  } catch (const vx::ResourceExhaustedError& oom) {
    if (!impl_ || !impl_->ep_aux || impl_->ep_aux_explicit_on) throw;
    std::fprintf(stderr,
                 "mistral5: note: auto ep_aux initialization ran out of VRAM (%s); "
                 "falling back to standard TP+EP S3 offload\n",
                 oom.what());
    impl_.reset();
    impl_ = std::make_unique<Impl>(mf, mb, cfg);
    impl_->init(/*allow_ep_aux=*/false);
  }
}

Mistral5Engine::~Mistral5Engine() = default;

const EngineInfo& Mistral5Engine::info() const { return impl_->info; }
EngineStats Mistral5Engine::stats() const { return impl_->st; }
void Mistral5Engine::reset_stats() {
  const double ls = impl_->st.load_s;
  impl_->st = {};
  impl_->st.load_s = ls;
}

int Mistral5Engine::open_slot() { return impl_->open_slot(); }
void Mistral5Engine::close_slot(int slot) { impl_->close_slot(slot); }
int Mistral5Engine::position(int slot) const {
  if (slot < 0 || slot >= impl_->cfg.max_requests) return 0;
  return impl_->slots[static_cast<size_t>(slot)].pos;
}

void Mistral5Engine::prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
                             std::vector<float>* logits_out, int32_t* argmax_out,
                             bool want_all_logits, std::vector<std::vector<float>>* all_logits_out) {
  impl_->prefill(slot, tokens, want_last_logits, logits_out, argmax_out, want_all_logits, all_logits_out);
}

void Mistral5Engine::decode_batch(const std::vector<StepRowIn>& rows, StepOut& out) {
  impl_->decode_batch(rows, out);
}

bool Mistral5Engine::can_draft(int slot) const {
  if (!impl_->d2_active && (!impl_->mtp_mf || impl_->info.mtp_depth <= 0)) return false;
  if (slot < 0 || slot >= impl_->cfg.max_requests) return false;
  const auto& sm = impl_->slots[static_cast<size_t>(slot)];
  return sm.active && sm.has_h_final && sm.pos > 0;
}

bool Mistral5Engine::has_dflash2() const { return impl_->d2_active; }
bool Mistral5Engine::has_dmtp() const { return impl_->info.is_dmtp; }

int Mistral5Engine::max_verify_chains() const {
  return impl_->ranks.empty() ? 0 : impl_->ranks[static_cast<size_t>(impl_->s1_beg())].max_ver_chains;
}

float Mistral5Engine::dmtp_min_t1_p(bool is_relaxed) const {
  return impl_->dmtp_min_t1_p(is_relaxed);
}

void Mistral5Engine::dmtp_note_skip_low_t1() {
  impl_->dmtp_note_skip_low_t1();
}

bool Mistral5Engine::dmtp_kick_async(int slot, int32_t root_token, int32_t t1_token) {
  return impl_->dmtp_kick_async(slot, root_token, t1_token);
}

bool Mistral5Engine::dmtp_propose_chain(int slot, int32_t root_token, int32_t t1_token, float t1_prob,
                                        int cap, int32_t eos_token, bool is_relaxed,
                                        std::vector<int32_t>& out_ext_tokens,
                                        std::vector<float>& out_ext_q,
                                        std::vector<int32_t>* out_topi,
                                        bool return_all_raw) {
  return impl_->dmtp_propose_chain(slot, root_token, t1_token, t1_prob, cap, eos_token, is_relaxed,
                                   out_ext_tokens, out_ext_q, out_topi, return_all_raw);
}

bool Mistral5Engine::dflash2_draft_batch(const std::vector<DFlash2DraftReq>& reqs,
                                         std::vector<std::vector<int32_t>>& out_tokens,
                                         std::vector<std::vector<float>>& out_q,
                                         std::vector<uint8_t>& out_handled,
                                         std::vector<std::vector<int32_t>>* out_topi) {
  return impl_->dflash2_draft_batch(reqs, out_tokens, out_q, out_handled, out_topi);
}

std::string Mistral5Engine::dflash2_stats_report() const {
  return impl_->dflash2_sess ? spec::dflash2::stats_report(impl_->dflash2_sess) : std::string{};
}

void Mistral5Engine::mtp_draft_batch(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                                     bool use_trunk_h, bool want_logits,
                                     std::vector<std::vector<float>>& logits_out,
                                     std::vector<int32_t>& argmax_out,
                                     std::vector<float>* argmax_prob_out) {
  impl_->mtp_draft_batch(slots, tokens, use_trunk_h, want_logits, logits_out, argmax_out, argmax_prob_out);
}

void Mistral5Engine::mtp_draft_batch_shaped(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                                            bool use_trunk_h, int top_k,
                                            const std::vector<LogitShapeRow>& shapes,
                                            std::vector<TopKRow>& topk_out,
                                            std::vector<int32_t>& argmax_out,
                                            std::vector<float>* argmax_prob_out) {
  impl_->mtp_draft_batch_shaped(slots, tokens, use_trunk_h, top_k, shapes, topk_out, argmax_out, argmax_prob_out);
}

bool Mistral5Engine::mtp_draft_chain_greedy(int slot, int32_t root_token, int depth,
                                            std::vector<int32_t>& draft_toks_out,
                                            std::vector<float>* draft_probs_out) {
  return impl_->mtp_draft_chain_greedy(slot, root_token, depth, draft_toks_out, draft_probs_out);
}

bool Mistral5Engine::mtp_chain_and_verify_greedy(int slot, int32_t root_token, int depth, int verify_top_k,
                                                 std::vector<int32_t>& draft_toks_out, ChainVerifyOut& vout) {
  return impl_->mtp_chain_and_verify_greedy(slot, root_token, depth, verify_top_k, draft_toks_out, vout);
}

void Mistral5Engine::verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out) {
  impl_->verify_chains(chains, out);
}

void Mistral5Engine::commit_chains(const std::vector<ChainCommitIn>& commits) {
  impl_->commit_chains(commits);
}

int64_t Mistral5Engine::snapshot_slot(int slot) { return impl_->snapshot_slot(slot); }
bool Mistral5Engine::restore_slot(int64_t snap_id, int slot) { return impl_->restore_slot(snap_id, slot); }
void Mistral5Engine::drop_snapshot(int64_t snap_id) { impl_->snaps.erase(snap_id); }
int Mistral5Engine::snapshot_position(int64_t snap_id) const {
  auto it = impl_->snaps.find(snap_id);
  return it == impl_->snaps.end() ? -1 : it->second.pos;
}
int Mistral5Engine::run_kcheck() { return impl_->run_kcheck(); }

}  // namespace vx::mistral5
