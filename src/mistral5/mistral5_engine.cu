// Mistral 5 / NemoChonk Ampere sm_80/sm_86 native execution engine (multi-GPU TP+EP, S3 VRAM/RAM routed expert offload,
// native mma.m16n8k16 WY GDP + FlashAttention NoPE MQA + DSA topk=2048 prefill, and native mistral5_mtp depth=3).
#include "mistral5/mistral5_engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER)
#include <immintrin.h>
#endif

#include "arch/rank_route.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"
#include "gpu/engine.h"
#include "plan/super_chunk_policy.h"
#include "kern/kcommon.cuh"
#include "mistral5/mistral5_collective_plan.h"
#include "mistral5/mistral5_fitq1.cuh"
#include "mistral5/mistral5_fitq1_cpu.h"
#include "mistral5/mistral5_mxfp4_cpu.h"
#include "mistral5/mistral5_kernels.cuh"
#include "model/qwen4exp.h"
#include "multi/asym_expert_map.h"
#include "multi/exec_topology.h"
#include "multi/peer_link_policy.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#if defined(CX_ARCH_PACK_BLACKWELL)
#include "arch/blackwell/bw_mistral5_sm120.h"
#endif
#if defined(CX_ARCH_PACK_HOPPER)
#include "arch/hopper/hopper_kernels.h"
#include "arch/hopper/hopper_m5_mxfp4_sm90.cuh"
#endif

namespace vx::mistral5::kern {
// Hopper Cycle 6+ kernel extensions defined in src/mistral5/mistral5_kernels.cu (zero edits to unowned headers).
bool m5_hopper_fuse_q8_enabled();
bool m5_hopper_moe_r1_enabled();
bool m5_hopper_moe_atomic_r1_enabled();
bool m5_q8_dp4a_active_for_r(int R);
void m5_hopper_prewarm_q8_smem(int dev, cudaStream_t s);
void launch_m5_linear_preq8(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                            int R, int M, int K, int ld_x, int ld_y, bool add_to_y, bool exact_mode,
                            bool det_mode, void* q8_x_scratch, cudaStream_t s);
void launch_m5_linear_split2_preq8(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                                   float* Y1, int ld_y1, float* Y2, int ld_y2,
                                   int R, int split_m, int M, int K, int ld_x,
                                   bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s);
bool launch_m5_lm_head_q8_0_argmax_preq8(const void* W, const float* X, int R, int V_local, int v0, int K,
                                         bool exact_mode, void* q8_x_scratch,
                                         float* blk_val_scratch, int32_t* blk_idx_scratch,
                                         float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                         const uint32_t* mask_words = nullptr, int mask_stride_words = 0,
                                         float* blk_lse_scratch = nullptr, float* sum_exp_out = nullptr);
void launch_m5_wide_res_read_rmsnorm_q8(const float* streams, float r0, float r1, float r2,
                                        const float* norm_w, float eps, float* out, void* out_q8,
                                        int R, int D, cudaStream_t s);
void launch_m5_wide_res_write_read_rmsnorm_q8(float* streams,
                                              float ret0, float ret1, float ret2,
                                              float wr0, float wr1, float wr2,
                                              const float* u1, const float* u2,
                                              float r0, float r1, float r2, const float* norm_w,
                                              float eps, float* out, void* out_q8, int R, int D, cudaStream_t s);
void launch_m5_wide_res_write_dual_read_rmsnorm_q8(float* streams,
                                                   float ret0, float ret1, float ret2,
                                                   float wr0, float wr1, float wr2,
                                                   const float* u1, const float* u2,
                                                   float r0_a, float r1_a, float r2_a, const float* nw_a,
                                                   float r0_b, float r1_b, float r2_b, const float* nw_b,
                                                   float eps, float* out_a, float* out_b,
                                                   void* out_q8_a, int R, int D, cudaStream_t s);
void launch_m5_rmsnorm_q8(const float* x, const float* norm_w, float eps, float* out, void* out_q8,
                          int R, int D, cudaStream_t s);
void launch_m5_clamped_relu2_q8(float* x, void* out_q8, int64_t n, float clamp_c, cudaStream_t s);
void launch_m5_gdp_chain_fused_q8(const float* qkv_conv, const float* z_in,
                                  const float* a_in, const float* b_in,
                                  const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                                  float rms_eps, float decay_min, int H_l,
                                  float* S_live_pool, float* ver_replay_pool,
                                  const int32_t* chain_slots, const int32_t* chain_offs,
                                  const int32_t* chain_lens, int n_chains, int max_chain_len,
                                  int n_gdp_layers, int gdp_l, bool write_live,
                                  float* u_out, void* u_q8_out, cudaStream_t s, int R_total);
bool launch_m5_hopper_moe_mxfp4_r1(int ng_max, int K_lat, int exp_ff, float clamp_c, bool atomic_out,
                                   const uint64_t* ptr_up, const uint64_t* ptr_down,
                                   const int* starts, const int* cell_row, const float* cell_w,
                                   const void* z_q8, void* exp_hq, float* down_dst,
                                   const int* d_counts, cudaStream_t s);
}  // namespace vx::mistral5::kern

namespace vx::mistral5 {
namespace {

constexpr int kMaxWorld = 8;
constexpr int kMaxVerifyChain = 12;

inline double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline float host_sigmoid(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

inline void m5_cpu_pause() {
#if defined(_MSC_VER)
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#else
  std::this_thread::yield();
#endif
}

// Low-latency host poll on a GPU-published monotonic uint32 sequence counter in cacheable mapped pinned RAM.
// Flushes Windows WDDM command submission immediately and guards against async CUDA errors / deadlocks.
inline void wait_mapped_flag(const volatile uint32_t* h_flag, uint32_t expected, cudaStream_t s) {
  auto reached = [&]() -> bool {
    const uint32_t cur = *h_flag;
    return static_cast<int32_t>(cur - expected) >= 0;
  };
  if (reached()) {
    std::atomic_thread_fence(std::memory_order_acquire);
    return;
  }
  cudaError_t q = cudaStreamQuery(s);
  if (q != cudaSuccess && q != cudaErrorNotReady) VX_CK(q);
  uint32_t spins = 0;
  while (!reached()) {
    if ((++spins & 4095u) == 0u) {
      q = cudaStreamQuery(s);
      if (q != cudaSuccess && q != cudaErrorNotReady) VX_CK(q);
      if (q == cudaSuccess) {
        std::atomic_thread_fence(std::memory_order_acquire);
        if (reached()) return;
        fail("mistral5: mapped handoff flag stalled (expected={}, got={})", expected,
             static_cast<uint32_t>(*h_flag));
      }
    }
    if (spins < 16384u) m5_cpu_pause();
    else std::this_thread::yield();
  }
  std::atomic_thread_fence(std::memory_order_acquire);
}

// Flush Windows WDDM user-mode command buffer immediately before host waits or concurrent CPU work
// (zero-cost no-op on Linux).
inline void flush_wddm_stream(cudaStream_t s) {
#ifdef _WIN32
  cudaError_t q = cudaStreamQuery(s);
  if (q != cudaSuccess && q != cudaErrorNotReady) VX_CK(q);
#else
  (void)s;
#endif
}

template <typename Fn>
void run_parallel_range(int nt, int begin, int end, Fn&& fn) {
  const int cnt = end - begin;
  if (cnt <= 0) return;
  if (nt <= 1) {
    fn(begin, end);
    return;
  }
  std::vector<std::thread> ths;
  ths.reserve(static_cast<size_t>(nt));
  std::mutex err_mu;
  std::exception_ptr err;
  for (int t = 0; t < nt; ++t) {
    const int a = begin + (t * cnt) / nt;
    const int b = begin + ((t + 1) * cnt) / nt;
    ths.emplace_back([&, a, b]() {
      try {
        fn(a, b);
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!err) err = std::current_exception();
      }
    });
  }
  for (auto& th : ths) th.join();
  if (err) std::rethrow_exception(err);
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
  return kern::is_supported_m5_ggml_type(type);
}

bool is_supported_routed_expert_type(uint32_t type) {
  return quant::fitq::is_fitq(static_cast<int>(type)) ||
         kern::is_supported_m5_ggml_type(type);
}

bool std_moe_uses_q8_act(uint32_t type) {
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_m5_fp4_native_active(type)) return false;
#endif
  return type == static_cast<uint32_t>(GgmlType::Q8_0) ||
         type == static_cast<uint32_t>(GgmlType::MXFP4);
}

size_t expert_matrix_bytes(uint32_t type, int rows, int cols, const char* what) {
  if (quant::fitq::is_fitq(static_cast<int>(type)) && (cols & 127) != 0) {
    fail("mistral5: FITQ routed expert '{}' cols={} must be divisible by 128", what, cols);
  }
  const auto rb = ggml_tensor_bytes(type, static_cast<uint64_t>(cols));
  if (!rb || *rb == 0) {
    fail("mistral5: unsupported routed expert type {} or unaligned cols {} for {}",
         ggml_type_name(type), cols, what);
  }
  return static_cast<size_t>(rows) * static_cast<size_t>(*rb);
}

void require_linear_type(const gguf::TensorInfo* t, const char* what) {
  if (!t) fail("mistral5: null tensor pointer for {}", what);
  if (!is_supported_linear_ggml_type(t->type)) {
    fail("mistral5: unsupported linear weight type {} ({}) for tensor '{}' ({})",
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
  void* f16_ptr = nullptr;  // optional non-owning pre-dequantized FP16 shadow inside RankCtx::d_dense_f16_pool
  uint32_t type = 0;
  int rows = 0;
  int cols = 0;
  size_t bytes = 0;
  // Native Morrowmake FITQ 1.0 fields (zero-cost when fitq1_kind == 0)
  uint8_t fitq1_kind = 0;  // 0 = GGUF/exact, 1 = FITQ1 packed (t2..t6), 2 = FITQ1 plain8
  uint8_t fitq1_code = 0;  // fitq1::CodeId (1..7)
  float fitq1_unit = 0.0f;
  int32_t fitq1_c256 = 0;
  int fitq1_rot_in = 1;
  int fitq1_rot_out = 1;
  uint16_t* fitq1_s_row = nullptr;
  uint32_t* fitq1_out_signs = nullptr;
  const uint32_t* fitq1_sign_in = nullptr;
  uint32_t* fitq1_sign_in_owned = nullptr;
};

void free_dev(void*& p) {
  if (p) {
    cudaFree(p);
    p = nullptr;
  }
}

void free_dev_mat(DevMatrix& m) {
  free_dev(m.ptr);
  free_dev(reinterpret_cast<void*&>(m.fitq1_s_row));
  free_dev(reinterpret_cast<void*&>(m.fitq1_out_signs));
  free_dev(reinterpret_cast<void*&>(m.fitq1_sign_in_owned));
  m = {};
}

constexpr size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }

std::vector<uint32_t> extract_sign_bits_slice(const uint32_t* src, int bit0, int nbits) {
  const int nwords = (nbits + 31) >> 5;
  std::vector<uint32_t> out(static_cast<size_t>(nwords), 0u);
  if (!src || nbits <= 0) return out;
  if ((bit0 & 31) == 0) {
    std::memcpy(out.data(), src + (bit0 >> 5), static_cast<size_t>(nwords) * sizeof(uint32_t));
    const int rem = nbits & 31;
    if (rem != 0) out.back() &= ((1u << rem) - 1u);
    return out;
  }
  for (int i = 0; i < nbits; ++i) {
    const int sb = bit0 + i;
    if ((src[sb >> 5] >> (sb & 31)) & 1u) {
      out[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
    }
  }
  return out;
}

std::vector<float> decode_fitq1_f32_host(const fitq::FitqFile& ff, const std::string& name) {
  const auto& rec = ff.require(name);
  std::vector<float> out;
  if (rec.kind == fitq::StorageKind::Exact) {
    fitq::decode_exact_f32(ff, rec, out);
  } else {
    fail("mistral5 fitq1: expected exact tensor for '{}', got {}", name, fitq::storage_kind_name(rec.kind));
  }
  return out;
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

// Upstream llama.cpp "nemochonk" GGUF (conversion/nemochonk.py:_reorder_updates) stores GDP attn_k, attn_v,
// ssm_beta, and ssm_conv1d (k/v slices) in step-major [step=0..2][head=0..H_gdp-1][rows_per_step] order,
// whereas Mistral 5 kernels expect head-major [head=h0..h0+H_l-1][step=0..2][rows_per_step].
void copy_gdp_step_major_to_head_major(const uint8_t* src, uint8_t* dst,
                                       int H_gdp, int h0, int H_l,
                                       int rows_per_step, size_t row_bytes) {
  const size_t blk_bytes = static_cast<size_t>(rows_per_step) * row_bytes;
  for (int lh = 0; lh < H_l; ++lh) {
    const int gh = h0 + lh;
    for (int p = 0; p < 3; ++p) {
      const size_t src_off = static_cast<size_t>(p * H_gdp + gh) * blk_bytes;
      const size_t dst_off = static_cast<size_t>(lh * 3 + p) * blk_bytes;
      std::memcpy(dst + dst_off, src + src_off, blk_bytes);
    }
  }
}

DevMatrix upload_gdp_step_major_slice(const gguf::ModelFiles& mf, const gguf::TensorInfo* t,
                                      int H_gdp, int h0, int H_l, int rows_per_step, int cols,
                                      const char* what) {
  require_linear_type(t, what);
  if ((cols & 3) != 0) {
    fail("mistral5: linear weight '{}' ({}) cols={} must be divisible by 4", t->name, what, cols);
  }
  const uint64_t rb = row_bytes_checked(t->type, cols, what);
  const uint64_t total_rows = static_cast<uint64_t>(H_gdp) * 3ULL * static_cast<uint64_t>(rows_per_step);
  if (h0 < 0 || H_l <= 0 || h0 + H_l > H_gdp || total_rows * rb > t->nbytes) {
    fail("mistral5: tensor '{}' ({}) byte size {} too small for step-major [3, {}, {}] x cols {}",
         t->name, what, t->nbytes, H_gdp, rows_per_step, cols);
  }
  DevMatrix m;
  m.type = t->type;
  m.rows = H_l * 3 * rows_per_step;
  m.cols = cols;
  m.bytes = static_cast<size_t>(m.rows) * static_cast<size_t>(rb);
  std::vector<uint8_t> tmp(m.bytes);
  copy_gdp_step_major_to_head_major(mf.tensor_data(*t), tmp.data(),
                                    H_gdp, h0, H_l, rows_per_step, static_cast<size_t>(rb));
  VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
  try {
    VX_CK(cudaMemcpy(m.ptr, tmp.data(), m.bytes, cudaMemcpyHostToDevice));
  } catch (...) {
    free_dev(m.ptr);
    throw;
  }
  return m;
}

DevMatrix upload_row_slice(const gguf::ModelFiles& mf, const gguf::TensorInfo* t,
                           int r0, int nr, int cols, const char* what, int /*n_threads*/ = 4,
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
  std::vector<uint16_t> f16_tmp;
  const void* h_src = src;
  if (convert_f32_to_f16 && t->type == static_cast<uint32_t>(GgmlType::F32)) {
    const size_t n_elem = static_cast<size_t>(nr) * static_cast<size_t>(cols);
    f16_tmp.resize(n_elem);
    const float* fsrc = reinterpret_cast<const float*>(src);
    for (size_t i = 0; i < n_elem; ++i) f16_tmp[i] = host_f32_to_f16(fsrc[i]);
    m.bytes = n_elem * sizeof(uint16_t);
    m.type = static_cast<uint32_t>(GgmlType::F16);
    h_src = f16_tmp.data();
  }
  VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
  try {
    VX_CK(cudaMemcpy(m.ptr, h_src, m.bytes, cudaMemcpyHostToDevice));
  } catch (...) {
    free_dev(m.ptr);
    throw;
  }
  return m;
}

DevMatrix upload_col_slice(const gguf::ModelFiles& mf, const gguf::TensorInfo* t,
                           int c0, int nc, int total_cols, int rows, const char* what, int /*n_threads*/ = 4) {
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
  VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
  try {
    VX_CK(cudaMemcpy(m.ptr, tmp.data(), m.bytes, cudaMemcpyHostToDevice));
  } catch (...) {
    free_dev(m.ptr);
    throw;
  }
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
  if (const auto* tr = find_role(mf, prefix, base + "_wide_res_read", false)) {
    const auto r_raw = dequant_tensor_f32_host(mf, tr);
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
  // Upstream llama.cpp "nemochonk" GGUF stores pre-computed HC weights (read=sigmoid, write=2*sigmoid,
  // mix=diag(1 - max_forget*sigmoid(-ret)) as 3x3 matrix).
  const auto r_raw = dequant_tensor_f32_host(mf, find_role(mf, prefix, "hc_" + base + "_read"));
  const auto w_raw = dequant_tensor_f32_host(mf, find_role(mf, prefix, "hc_" + base + "_write"));
  const auto m_raw = dequant_tensor_f32_host(mf, find_role(mf, prefix, "hc_" + base + "_mix"));
  if (r_raw.size() < 3 || w_raw.size() < 3 || (m_raw.size() != 3 && m_raw.size() < 9)) {
    fail("mistral5: nemochonk HC tensors '{}hc_{}_*' invalid sizes ({}, {}, {})",
         prefix, base, r_raw.size(), w_raw.size(), m_raw.size());
  }
  for (int s = 0; s < 3; ++s) {
    w.read_w[s] = r_raw[static_cast<size_t>(s)];
    w.write_w[s] = w_raw[static_cast<size_t>(s)];
    w.ret_w[s] = (m_raw.size() >= 9) ? m_raw[static_cast<size_t>(s * 3 + s)] : m_raw[static_cast<size_t>(s)];
  }
  return w;
}

WideResWeights precompute_wide_res_fitq1(const fitq::FitqFile& ff, const std::string& prefix,
                                         const std::string& conn, float max_forget) {
  WideResWeights w;
  const auto r_raw = decode_fitq1_f32_host(ff, prefix + conn + ".reader.read_logit");
  const auto w_raw = decode_fitq1_f32_host(ff, prefix + conn + ".writer.write_logit");
  const auto ret_raw = decode_fitq1_f32_host(ff, prefix + conn + ".writer.discount.retention_logit");
  if (r_raw.size() < 3 || w_raw.size() < 3 || ret_raw.size() < 3) {
    fail("mistral5 fitq1: wide_res tensors '{}{}.*' must have at least 3 elements (got {}, {}, {})",
         prefix, conn, r_raw.size(), w_raw.size(), ret_raw.size());
  }
  for (int s = 0; s < 3; ++s) {
    w.read_w[s] = host_sigmoid(r_raw[static_cast<size_t>(s)]);
    w.write_w[s] = 2.0f * host_sigmoid(w_raw[static_cast<size_t>(s)]);
    w.ret_w[s] = 1.0f - max_forget * host_sigmoid(-ret_raw[static_cast<size_t>(s)]);
  }
  return w;
}

float* upload_fitq1_f32_tensor(const fitq::FitqFile& ff, const std::string& name, int off = 0, int count = -1) {
  const auto v = decode_fitq1_f32_host(ff, name);
  if (count < 0) count = static_cast<int>(v.size()) - off;
  if (off < 0 || count <= 0 || static_cast<size_t>(off) + static_cast<size_t>(count) > v.size()) {
    fail("mistral5 fitq1: tensor '{}' has {} elements, cannot slice [{}..{})", name, v.size(), off, off + count);
  }
  return upload_f32_slice(v, off, count);
}

// Fast zero-dependency parser for optional Morrowmake fitq_stats.json activation counts `n`.
// Returns flat [n_layer * E] popularity counts (all 0 if file missing or unreadable).
std::vector<uint64_t> parse_fitq1_expert_popularity(const std::filesystem::path& stats_path,
                                                    const std::string& lpfx, const std::string& epfx,
                                                    int n_layer, int E) {
  std::vector<uint64_t> pop(static_cast<size_t>(n_layer) * static_cast<size_t>(E), 0ULL);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(stats_path, ec) || ec) return pop;
  const uint64_t fsz = std::filesystem::file_size(stats_path, ec);
  if (ec || fsz == 0 || fsz > (64ULL << 20)) return pop;
  std::ifstream in(stats_path, std::ios::binary);
  if (!in) return pop;
  std::string buf(static_cast<size_t>(fsz), '\0');
  if (!in.read(buf.data(), static_cast<std::streamsize>(fsz))) return pop;

  const std::string key_head = "\"" + lpfx;
  const std::string mid = "." + epfx + ".";
  const std::string tail = ".down\":{";
  size_t pos = 0;
  while ((pos = buf.find(key_head, pos)) != std::string::npos) {
    pos += key_head.size();
    size_t p = pos;
    int L = 0;
    bool has_l = false;
    while (p < buf.size() && buf[p] >= '0' && buf[p] <= '9') {
      L = L * 10 + (buf[p] - '0');
      has_l = true;
      ++p;
      if (L >= n_layer) break;
    }
    if (!has_l || L < 0 || L >= n_layer) continue;
    if (p + mid.size() > buf.size() || buf.compare(p, mid.size(), mid) != 0) continue;
    p += mid.size();
    int ei = 0;
    bool has_e = false;
    while (p < buf.size() && buf[p] >= '0' && buf[p] <= '9') {
      ei = ei * 10 + (buf[p] - '0');
      has_e = true;
      ++p;
      if (ei >= E) break;
    }
    if (!has_e || ei < 0 || ei >= E) continue;
    if (p + tail.size() > buf.size() || buf.compare(p, tail.size(), tail) != 0) continue;
    const size_t obj_beg = p + tail.size();
    const size_t obj_end = buf.find('}', obj_beg);
    if (obj_end == std::string::npos) break;
    const size_t n_pos = buf.find("\"n\":", obj_beg);
    if (n_pos != std::string::npos && n_pos < obj_end) {
      size_t q = n_pos + 4;
      while (q < obj_end && (buf[q] == ' ' || buf[q] == '\t')) ++q;
      uint64_t cnt = 0;
      while (q < obj_end && buf[q] >= '0' && buf[q] <= '9') {
        cnt = cnt * 10ULL + static_cast<uint64_t>(buf[q] - '0');
        ++q;
      }
      pop[static_cast<size_t>(L) * static_cast<size_t>(E) + static_cast<size_t>(ei)] = cnt;
    }
    pos = obj_end + 1;
  }
  return pop;
}

// Per-layer routed expert weights on one rank (EP slice [e0, e1)).
struct MoeLayerWeights {
  struct Fitq1ExpMeta {
    uint8_t code = 0;
    float unit = 0.0f;
    int32_t c256 = 0;
    uint16_t rot_in = 1;
    uint16_t rot_out = 1;
    size_t blob_bytes = 0;
    size_t off_s_row = 0;
    size_t off_out_signs = 0;
    size_t off_sign_in = 0;
    size_t slab_off = 0;
  };

  float* ffn_norm = nullptr;
  float* sc_norm = nullptr;
  DevMatrix gate_inp;     // [512, D] F32/BF16/F16
  float* exp_bias = nullptr;  // [512] F32
  DevMatrix routed_down;  // [768, D] Q8_0 or FITQ1 plain8/packed
  float* routed_norm = nullptr;  // [768] F32
  DevMatrix routed_up;    // [D, 768] Q8_0 or FITQ1 plain8/packed
  DevMatrix sh_up;        // [SF_l, D] Q8_0 or FITQ1 packed
  DevMatrix sh_down;      // [D, SF_l] Q8_0 or FITQ1 packed

  bool is_fitq1 = false;
  const uint32_t* fitq1_up_sign_in = nullptr;
  int fitq1_up_rot_in = 1;
  int fitq1_up_uniform_rot_out = 0; // >0 when all local up experts share identical rot_out (enables fused inv_rot128!)
  int fitq1_dn_uniform_rot_in = 0;  // >0 when all local down experts share identical rot_in (trims dynamic SMEM!)
  bool fitq1_dn_has_rot1 = false;   // true if any local down expert has rot_in <= 1 (FORMAT.md §9.2 requires A16)
  std::vector<Fitq1ExpMeta> fitq1_up_meta;
  std::vector<Fitq1ExpMeta> fitq1_dn_meta;
  std::vector<const fitq::TensorRecord*> fitq1_up_recs;
  std::vector<const fitq::TensorRecord*> fitq1_dn_recs;
  std::vector<const fitq::TensorRecord*> fitq1_dn_srecs;
  fitq1::Fitq1ExpertDesc* d_fitq1_all_up = nullptr;
  fitq1::Fitq1ExpertDesc* d_fitq1_all_dn = nullptr;

  uint32_t ftype_up = 0;
  uint32_t ftype_down = 0;
  uint32_t host_ftype_up = 0;        // Pack #5J-B: host cold W_up format (VTQ_T2/T2P5 when AsymT2Q2, else ftype_up)
  bool h_dn_is_nm = false;           // Pack #5J-A: true when h_down_slab is Neuron-Major MXFP4_NM [eff_ff, D_lat]
  size_t up_exp_bytes = 0;
  size_t down_exp_bytes = 0;
  bool is_ragged = false;            // Mistral 5 Flash-422B per-expert ragged ffn_exp_ff
  int layer_max_ff = 0;
  std::vector<int32_t> exp_ff_all;   // [n_expert]: per-expert intermediate size (0 = pruned dead expert)
  std::vector<uint64_t> gguf_up_off; // [n_expert+1]: cumulative byte offsets in GGUF ffn_up_exps
  std::vector<uint64_t> gguf_dn_off; // [n_expert+1]: cumulative byte offsets in GGUF ffn_down_exps
  std::vector<size_t> v_up_off;      // [E_l]: local VRAM offset for resident ragged experts
  std::vector<size_t> v_dn_off;      // [E_l]: local VRAM offset for resident ragged experts
  int32_t* d_exp_ff_loc = nullptr;   // [E_l]: GPU per-local-expert ff for resident ragged bucketing
  uint64_t* d_up_off_loc = nullptr;  // [E_l]: GPU per-local-expert up slab byte offset
  uint64_t* d_dn_off_loc = nullptr;  // [E_l]: GPU per-local-expert down slab byte offset
  int n_expert = 0;
  int exp_ff = 0;
  int e0 = 0;
  int E_l = 0;
  int n_res = 0;          // static prefix [0, n_res) or dynamic LRU slot count when lru_enabled
  uint8_t* d_up_slab = nullptr;
  uint8_t* d_down_slab = nullptr;
  uint8_t* h_up_slab = nullptr;
  uint8_t* h_down_slab = nullptr;
  uint8_t* h_up_res_slab = nullptr;  // Pack #5J-B: unrotated Q2opt_g128 dW_up residual (CPU-only, unpinned)
  size_t h_up_alloc_bytes = 0;
  size_t h_down_alloc_bytes = 0;
  size_t h_up_res_alloc_bytes = 0;
  bool h_pinned = false;
  bool h_owned = false;
  bool h_mmap_reg = false;
  bool h_up_res_mmap = false;

  // Dynamic zero-copy LRU VRAM expert cache (active for partially resident FITQ 1.0 layers: 0 < n_res < E_l)
  bool lru_enabled = false;
  std::vector<int32_t> slot_of_exp;  // [E_l]: VRAM slot in [0..n_res) or -1 if currently offloaded
  std::vector<int32_t> exp_of_slot;  // [n_res]: local expert le occupying VRAM slot s
  std::vector<uint64_t> slot_lru;    // [n_res]: last-access tick of VRAM slot s
  uint64_t lru_clock = 0;
  uint64_t verify_step = 0;
  std::vector<uint64_t> verify_miss_tick;  // [E_l]: last verify_step where le had a 1-off draft miss
  struct MissBurstState {
    float fast_ema = 0.0f;
    float slow_ema = 0.0f;
    bool seeded = false;
    void observe(float misses) {
      if (!seeded) {
        fast_ema = misses;
        slow_ema = misses;
        seeded = true;
      } else {
        fast_ema = 0.35f * misses + 0.65f * fast_ema;
        slow_ema = 0.08f * misses + 0.92f * slow_ema;
      }
    }
    bool in_burst() const {
      return seeded && fast_ema > std::max(3.0f, slow_ema * 1.45f);
    }
  } miss_burst;
  std::vector<size_t> h_off_up;      // [E_l]: byte offset in h_up_slab, or SIZE_MAX if not stored in h_up_slab
  std::vector<size_t> h_off_dn;      // [E_l]: byte offset in h_down_slab, or SIZE_MAX if not stored in h_down_slab
  std::vector<size_t> h_up_bytes;    // [E_l]: optional per-expert host W_up byte size (when host_ftype_up != ftype_up)
  std::vector<size_t> h_off_up_res;  // [E_l]: byte offset in h_up_res_slab, or SIZE_MAX
  std::vector<float> h_dn_norms;     // flattened per-neuron ||W_dn[:, j]||_2 for Pack #5J scoring
  std::vector<size_t> h_dn_norm_off; // [E_l]: float offset in h_dn_norms, or SIZE_MAX

  size_t exp_up_bytes_loc(int le) const {
    if (!is_ragged) return up_exp_bytes;
    const size_t ge = static_cast<size_t>(e0 + le);
    return static_cast<size_t>(gguf_up_off[ge + 1] - gguf_up_off[ge]);
  }
  size_t host_up_bytes_loc(int le) const {
    if (!h_up_bytes.empty()) return h_up_bytes[static_cast<size_t>(le)];
    return exp_up_bytes_loc(le);
  }
  size_t exp_dn_bytes_loc(int le) const {
    if (!is_ragged) return down_exp_bytes;
    const size_t ge = static_cast<size_t>(e0 + le);
    return static_cast<size_t>(gguf_dn_off[ge + 1] - gguf_dn_off[ge]);
  }
  int32_t exp_ff_loc(int le, int fallback_ff) const {
    if (!is_ragged || static_cast<size_t>(e0 + le) >= exp_ff_all.size()) return fallback_ff;
    return exp_ff_all[static_cast<size_t>(e0 + le)];
  }
  const uint8_t* dev_up(int le) const {
    if (!d_up_slab) return nullptr;
    if (is_ragged && exp_ff_all[static_cast<size_t>(e0 + le)] <= 0) return nullptr;
    if (lru_enabled) {
      const int32_t s = slot_of_exp[static_cast<size_t>(le)];
      return (s >= 0) ? (d_up_slab + static_cast<size_t>(s) * up_exp_bytes) : nullptr;
    }
    if (le >= n_res) return nullptr;
    if (is_ragged) return d_up_slab + v_up_off[static_cast<size_t>(le)];
    return is_fitq1 ? (d_up_slab + fitq1_up_meta[static_cast<size_t>(le)].slab_off)
                    : (d_up_slab + static_cast<size_t>(le) * up_exp_bytes);
  }
  const uint8_t* dev_down(int le) const {
    if (!d_down_slab) return nullptr;
    if (is_ragged && exp_ff_all[static_cast<size_t>(e0 + le)] <= 0) return nullptr;
    if (lru_enabled) {
      const int32_t s = slot_of_exp[static_cast<size_t>(le)];
      return (s >= 0) ? (d_down_slab + static_cast<size_t>(s) * down_exp_bytes) : nullptr;
    }
    if (le >= n_res) return nullptr;
    if (is_ragged) return d_down_slab + v_dn_off[static_cast<size_t>(le)];
    return is_fitq1 ? (d_down_slab + fitq1_dn_meta[static_cast<size_t>(le)].slab_off)
                    : (d_down_slab + static_cast<size_t>(le) * down_exp_bytes);
  }
  const uint8_t* host_up(int le) const {
    if (!h_up_slab) return nullptr;
    if (is_ragged && exp_ff_all[static_cast<size_t>(e0 + le)] <= 0) return nullptr;
    if (!h_off_up.empty()) {
      const size_t off = h_off_up[static_cast<size_t>(le)];
      return (off != std::numeric_limits<size_t>::max()) ? (h_up_slab + off) : nullptr;
    }
    if (le < n_res) return nullptr;
    return is_fitq1 ? (h_up_slab + fitq1_up_meta[static_cast<size_t>(le)].slab_off)
                    : (h_up_slab + static_cast<size_t>(le - n_res) * up_exp_bytes);
  }
  const uint8_t* host_down(int le) const {
    if (!h_down_slab) return nullptr;
    if (is_ragged && exp_ff_all[static_cast<size_t>(e0 + le)] <= 0) return nullptr;
    if (!h_off_dn.empty()) {
      const size_t off = h_off_dn[static_cast<size_t>(le)];
      return (off != std::numeric_limits<size_t>::max()) ? (h_down_slab + off) : nullptr;
    }
    if (le < n_res) return nullptr;
    return is_fitq1 ? (h_down_slab + fitq1_dn_meta[static_cast<size_t>(le)].slab_off)
                    : (h_down_slab + static_cast<size_t>(le - n_res) * down_exp_bytes);
  }
  const uint8_t* host_up_res(int le) const {
    if (!h_up_res_slab || h_off_up_res.empty()) return nullptr;
    const size_t off = h_off_up_res[static_cast<size_t>(le)];
    return (off != std::numeric_limits<size_t>::max()) ? (h_up_res_slab + off) : nullptr;
  }
  const float* host_dn_norm(int le) const {
    if (h_dn_norms.empty() || h_dn_norm_off.empty()) return nullptr;
    const size_t off = h_dn_norm_off[static_cast<size_t>(le)];
    return (off != std::numeric_limits<size_t>::max()) ? (h_dn_norms.data() + off) : nullptr;
  }
};

fitq1::Fitq1ExpertDesc make_fitq1_exp_desc(const MoeLayerWeights::Fitq1ExpMeta& em,
                                           const uint8_t* dev_base,
                                           const uint32_t* shared_sign_in) {
  fitq1::Fitq1ExpertDesc d{};
  d.streams = reinterpret_cast<const uint32_t*>(dev_base);
  d.s_row = reinterpret_cast<const uint16_t*>(dev_base + em.off_s_row);
  d.out_signs = (em.rot_out > 1 && em.off_out_signs > 0)
                    ? reinterpret_cast<const uint32_t*>(dev_base + em.off_out_signs)
                    : nullptr;
  if (em.rot_in > 1) {
    d.sign_in = (em.off_sign_in > 0) ? reinterpret_cast<const uint32_t*>(dev_base + em.off_sign_in)
                                     : shared_sign_in;
  }
  d.unit = em.unit;
  d.c256 = em.c256;
  d.code = em.code;
  d.rot_in = em.rot_in;
  d.rot_out = em.rot_out;
  return d;
}

void pack_fitq1_expert_blob(const fitq::FitqFile& ff, const fitq::TensorRecord& rec,
                            const fitq::TensorRecord* sign_in_rec,
                            const MoeLayerWeights::Fitq1ExpMeta& em, uint8_t* dst) {
  std::memcpy(dst, ff.part_data(rec.streams), static_cast<size_t>(rec.streams.nbytes));
  std::memcpy(dst + em.off_s_row, ff.part_data(rec.s_row), static_cast<size_t>(rec.s_row.nbytes));
  if (em.rot_out > 1 && rec.has_out_signs) {
    std::memcpy(dst + em.off_out_signs, ff.part_data(rec.out_signs), static_cast<size_t>(rec.out_signs.nbytes));
  }
  if (em.off_sign_in > 0 && sign_in_rec && sign_in_rec->has_bits) {
    std::memcpy(dst + em.off_sign_in, ff.part_data(sign_in_rec->bits), static_cast<size_t>(sign_in_rec->bits.nbytes));
  }
}

fitq1_cpu::HostExpertDesc make_fitq1_host_exp_desc(const fitq::FitqFile& ff, const MoeLayerWeights& m, int le) {
  const size_t ule = static_cast<size_t>(le);
  const auto& mu = m.fitq1_up_meta[ule];
  const auto& md = m.fitq1_dn_meta[ule];
  fitq1_cpu::HostExpertDesc d{};
  if (const uint8_t* hu = m.host_up(le)) {
    d.up_streams = reinterpret_cast<const uint32_t*>(hu);
    d.up_s_row = reinterpret_cast<const uint16_t*>(hu + mu.off_s_row);
    d.up_out_signs = (mu.rot_out > 1 && mu.off_out_signs > 0)
                         ? reinterpret_cast<const uint32_t*>(hu + mu.off_out_signs)
                         : nullptr;
  } else {
    const auto& rec = *m.fitq1_up_recs[ule];
    d.up_streams = reinterpret_cast<const uint32_t*>(ff.part_data(rec.streams));
    d.up_s_row = reinterpret_cast<const uint16_t*>(ff.part_data(rec.s_row));
    d.up_out_signs = (mu.rot_out > 1 && rec.has_out_signs)
                         ? reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs))
                         : nullptr;
  }
  d.up_unit = mu.unit;
  d.up_c256 = mu.c256;
  d.up_code = mu.code;
  d.up_rot_out = mu.rot_out;

  if (const uint8_t* hd = m.host_down(le)) {
    d.dn_streams = reinterpret_cast<const uint32_t*>(hd);
    d.dn_s_row = reinterpret_cast<const uint16_t*>(hd + md.off_s_row);
    d.dn_out_signs = (md.rot_out > 1 && md.off_out_signs > 0)
                         ? reinterpret_cast<const uint32_t*>(hd + md.off_out_signs)
                         : nullptr;
    d.dn_sign_in = (md.rot_in > 1 && md.off_sign_in > 0)
                       ? reinterpret_cast<const uint32_t*>(hd + md.off_sign_in)
                       : nullptr;
  } else {
    const auto& rec = *m.fitq1_dn_recs[ule];
    const auto* srec = m.fitq1_dn_srecs[ule];
    d.dn_streams = reinterpret_cast<const uint32_t*>(ff.part_data(rec.streams));
    d.dn_s_row = reinterpret_cast<const uint16_t*>(ff.part_data(rec.s_row));
    d.dn_out_signs = (md.rot_out > 1 && rec.has_out_signs)
                         ? reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs))
                         : nullptr;
    d.dn_sign_in = (md.rot_in > 1 && srec && srec->has_bits)
                       ? reinterpret_cast<const uint32_t*>(ff.part_data(srec->bits))
                       : nullptr;
  }
  d.dn_unit = md.unit;
  d.dn_c256 = md.c256;
  d.dn_code = md.code;
  d.dn_rot_in = md.rot_in;
  d.dn_rot_out = md.rot_out;
  return d;
}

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
  int cc_major = 0;
  bool dev_initialized = false;
  cudaStream_t stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  static constexpr int kArDmaChunks = 8;
  cudaEvent_t ar_ready[2] = {};
  cudaEvent_t ar_done[2] = {};
  cudaEvent_t ar_f16_conv[2] = {};
  cudaEvent_t ar_ch_d2h[2][kArDmaChunks] = {};
  cudaEvent_t copy_done[2] = {};
  cudaEvent_t stage_free[2] = {};
  cudaEvent_t emb_done = nullptr;
  cudaEvent_t warmup_h2d_done = nullptr;
  cudaEvent_t router_done = nullptr;
  cudaEvent_t z_rot_done = nullptr;
  cudaEvent_t z_d2h_done = nullptr;
  cudaEvent_t cpu_z_h2d_done = nullptr;
  cudaEvent_t lru_compute_done = nullptr;  // orders copy_stream LRU victim overwrites after prior Rk.stream GEMMs
  cudaEvent_t moe_t0 = nullptr;  // timing-enabled for zero-sync GPU/CPU split feedback
  cudaEvent_t moe_t1 = nullptr;
  bool moe_timing_pending = false;
  int moe_timing_bucket = 0;  // 0 = AR (R==1), 1 = verify (2<=R<=8), 2 = prefill (R>8)
  double moe_timing_cpu_ms = 0.0;
  kern::CublasCtx cublas{};
  void* d_dense_f16_pool = nullptr;
  size_t dense_f16_pool_bytes = 0;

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
  struct DraftLmQ4 {
    int V_draft = 0;       // fixed total rows = V_base + V_dyn_cap (CUDA-Graph safe!)
    int V_base = 0;        // static shortlist rows [0 .. V_base)
    int V_dyn_cap = 0;     // per-slot dynamic tail capacity [V_base .. V_draft)
    int owner_slot = -1;   // slot currently materialized in GPU dynamic tail (-1 = cleared / all -1)
    int owner_synced_len = 0;
    uint8_t* d_q4 = nullptr;      // [V_draft, D/2]
    uint16_t* d_sblk = nullptr;   // [V_draft, D/32]
    int32_t* d_ids = nullptr;     // [V_draft] global IDs in [v0, v0 + V_l), or -1 for empty tail slots
    int32_t* h_sync_ids = nullptr;// [V_dyn_cap] pinned host staging buffer for async per-slot tail sync
    std::vector<uint8_t> in_base; // [V_l] 1 iff global id (v0 + loc) is in static shortlist [0..V_base)
    std::vector<DraftDynRing> slot_dyn;   // [max_requests] per-slot isolated out-of-base FIFO ring (<= V_dyn_cap)
    std::vector<uint8_t> slot_dyn_dirty;  // [max_requests] 1 if FIFO wrapped or restored -> full slot resync
  } draft_lm;
  MtpWeights mtp;

  // Per-slot state pools
  bool kv_in_ram = false;
  void* h_kv_k_ram = nullptr;
  void* h_kv_v_ram = nullptr;
  void* h_kv_k_scale_ram = nullptr;
  void* h_kv_v_scale_ram = nullptr;
  void* h_idx_k_ram = nullptr;
  void* h_mtp_kv_k_ram = nullptr;
  void* h_mtp_kv_v_ram = nullptr;
  void* h_mtp_kv_k_scale_ram = nullptr;
  void* h_mtp_kv_v_scale_ram = nullptr;
  void* h_mtp_idx_k_ram = nullptr;
  float* d_gdp_S = nullptr;         // [max_req, n_gdp, H_l, 64, 128]
  float* d_gdp_conv = nullptr;      // [max_req, n_gdp, 3, H_l * 704]
  void* d_kv_k = nullptr;           // [max_req, n_mqa, max_ctx, 256] (7-mode KvMode)
  void* d_kv_v = nullptr;           // [max_req, n_mqa, max_ctx, 256]
  void* d_kv_k_scale = nullptr;     // optional scale pool for Int8 / K8V4 / Q4
  void* d_kv_v_scale = nullptr;     // optional scale pool for Int8 / K16V8 / K8V4 / Q4
  void* d_idx_k = nullptr;          // [max_req, n_mqa, max_ctx, 128] (F32 when KvMode::F32, else F16)
  float* d_slot_h_final = nullptr;  // [max_req, D]
  float* d_slot_h_mtp = nullptr;    // [max_req, D]
  void* d_mtp_kv_k = nullptr;       // [max_req, 1, max_ctx, 256]
  void* d_mtp_kv_v = nullptr;       // [max_req, 1, max_ctx, 256]
  void* d_mtp_kv_k_scale = nullptr;
  void* d_mtp_kv_v_scale = nullptr;
  void* d_mtp_idx_k = nullptr;      // [max_req, 1, max_ctx, 128]

  // Speculative verify temporary state pools (compact replay: 14.2x smaller than full S snapshot!)
  int max_ver_chains = 0;
  float* d_gdp_ver_replay = nullptr;  // [max_ver_chains, kMaxVerifyChain, n_gdp, H_l, kGdpReplayFloats]
  float* d_gdp_qkv_ver = nullptr;     // [max_ver_chains, kMaxVerifyChain, n_gdp, H_l * 704]
  float* d_h_final_ver = nullptr;     // [max_ver_chains * kMaxVerifyChain, D]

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
  int dsa_scores_rows_cap = 0;         // bounded tile rows for d_idx_scores (pre-allocated before expert load)
  float* d_idx_scores = nullptr;       // [dsa_scores_rows_cap, max_ctx] fixed-address pre-allocated DSA scores
  int32_t* d_idx_topk = nullptr;       // [buf_rows, idx_topk] fixed-address pre-allocated DSA topk
  size_t split_attn_slots = 0;         // allocated [R * n_splits] capacity of d_split_attn
  float* d_split_attn = nullptr;       // [split_attn_slots, Q_l, 258]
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
  __half* d_ar_peer_f16 = nullptr;  // [buf_rows, D_lat + D] peer staging VRAM for full-duplex chunked DMA AR (W==2, !p2p)
  __half* h_ar_f16[2] = {};         // [buf_rows, D_lat + D] mapped pinned host FP16 for zero-sync PCIe prefill AR
  const void* d_host_ar_f16_peer[2][kMaxWorld] = {};  // device-mapped pointers to every rank's h_ar_f16[p]
  float* d_ar_f32[2] = {};          // [buf_rows, D_lat + D]
  void* d_q8_x = nullptr;           // [buf_rows, max_K / 32 * 36]
  float* d_wy_ws = nullptr;         // GDP WY workspace (allocated lazily on first prefill)
  size_t wy_ws_floats = 0;

  // MoE execution scratch (FitqAct128 = 144 B/128 elems == 4 x 36 B Q8_0 act blocks!)
  kern::FitqAct128* d_z_xq = nullptr;  // [buf_rows, D_lat / 128]
  float* d_z_rot_f32 = nullptr;        // [buf_rows, D_lat] (exact mode)
  float* d_exp_h = nullptr;            // [max_batch_cells, exp_ff]
  kern::FitqAct128* d_exp_hq = nullptr; // [max_batch_cells, exp_ff / 128]
  float* d_exp_h_rot = nullptr;       // [max_batch_cells, exp_ff] (exact mode)
  float* d_exp_cell_out = nullptr;    // [det_cells_cap, D_lat]
  int32_t* d_exp_all_cell_row = nullptr;  // [det_cells_cap]
  int32_t* d_exp_cell_order = nullptr;    // [det_cells_cap]
  static constexpr int kOrderedMetaSlots = 4;
  int32_t* h_exp_all_cell_row[kOrderedMetaSlots] = {};  // pinned ring-buffer for zero-stall ordered reduce H2D
  int32_t* h_exp_cell_order[kOrderedMetaSlots] = {};
  int ordered_meta_slot = 0;
  int max_cells_cap = 0;
  int det_cells_cap = 0;
  uint64_t* d_exp_ptrs_up = nullptr;
  uint64_t* d_exp_ptrs_down = nullptr;
  bool exp_ptrs_aligned4 = false;     // set by upload_gguf_meta_async for the batch now in d_exp_ptrs_up/down
  int32_t* d_exp_starts = nullptr;
  int32_t* d_exp_cell_row = nullptr;
  float* d_exp_cell_w = nullptr;
  int32_t* d_exp_counts = nullptr;    // [2] = {ng, n_cells} (GPU-side resident MoE!)
  int32_t* d_exp_ff_active = nullptr; // [max_E]: per-active-expert ff for ragged Flash-422B MoE Up/Down

  // Zero-fence LL8 Direct-PUSH AllReduce ring & epoch counter
  uint2* d_ll8_ring = nullptr;        // [4][W][ll8_stride] (VRAM if p2p_all, mapped host ptr if host ring)
  bool owns_ll8_ring = false;
  uint32_t* d_ll8_epoch = nullptr;    // [1] monotonically incremented inside graph / pass
  kern::M5RowBar* d_row_bars = nullptr;  // [kLl8MaxRows] self-resetting multi-CTA RowBar for Pillar 2C fusion

  // Fused Q8_0 / Plain8 / Q4 LM head argmax Stage-1 block scratch ([16, 1024])
  float* d_lm_blk_val = nullptr;
  int32_t* d_lm_blk_idx = nullptr;
  float* d_lm_blk_se = nullptr;

  // S3 Offload double-buffered staging slots in VRAM (only allocated when offloading active)
  int stage_slots_per_buf = 0;
  uint8_t* d_stage_up[2] = {};
  uint8_t* d_stage_down[2] = {};
  uint8_t* d_stage_down_tr = nullptr;  // Pack #5J-A: GDDR7 on-the-fly MXFP4_NM -> MXFP4_Row transpose scratch
  uint8_t* h_stage_up[2] = {};    // Optional pinned host bounce buffers for zero-duplicate FITQ 1.0 mmap offload
  uint8_t* h_stage_down[2] = {};

  // Native FITQ 1.0 per-rank resources (allocated only when mf->is_fitq())
  std::map<std::string, uint32_t*> d_fitq1_signs;
  fitq1::Fitq1ActScratch fitq1_act{};
  fitq1::Fitq1ExpertDesc* d_fitq1_act_up = nullptr;
  fitq1::Fitq1ExpertDesc* d_fitq1_act_dn = nullptr;
  int8_t* d_fitq1_z_i8 = nullptr;
  float* d_fitq1_z_scale = nullptr;
  int32_t* d_fitq1_z_sum = nullptr;
  int8_t* d_fitq1_exp_i8 = nullptr;
  float* d_fitq1_exp_scale = nullptr;
  int32_t* d_fitq1_exp_sum = nullptr;
  float* d_fitq1_cell_tmp = nullptr;

  // Pinned host metadata ring for zero-stall async FITQ 1.0 & GGUF MoE descriptor/cell uploads (power of two: slots wrap
  // with a mask). Super-chunk layers upload several batches per rank; a full ring blocks the shared launch thread.
  static constexpr int kMetaSlots = 32;
  fitq1::Fitq1ExpertDesc* h_fitq1_act_up[kMetaSlots] = {};
  fitq1::Fitq1ExpertDesc* h_fitq1_act_dn[kMetaSlots] = {};
  uint64_t* h_exp_ptrs_up[kMetaSlots] = {};
  uint64_t* h_exp_ptrs_down[kMetaSlots] = {};
  int32_t* h_exp_ff_active[kMetaSlots] = {};
  int32_t* h_exp_starts[kMetaSlots] = {};
  int32_t* h_exp_cell_row[kMetaSlots] = {};
  float* h_exp_cell_w[kMetaSlots] = {};
  cudaEvent_t meta_h2d_done[kMetaSlots] = {};
  bool meta_h2d_inflight[kMetaSlots] = {};
  int fitq1_meta_slot = 0;

  // Small metadata, logits, and zero-copy GPU Top-K / grammar / penalty buffers
  int32_t* d_slot_ids = nullptr;
  int32_t* d_pos_ids = nullptr;
  int32_t* d_chain_slots = nullptr;
  int32_t* d_chain_offs = nullptr;
  int32_t* d_chain_lens = nullptr;
  float* d_logits = nullptr;        // [logits_rows_cap, V_l]
  int logits_rows_cap = 0;
  float* d_argmax_val = nullptr;    // [buf_rows]
  int32_t* d_argmax_idx = nullptr;  // [buf_rows]
  float* d_argmax_se = nullptr;     // [buf_rows] (1-pass online sum_exp for zero-sync draft confidence)
  uint32_t* d_mask_words = nullptr;         // [kLl8MaxRows, mask_stride_words]
  kern::M5PenaltyDesc* d_pen_desc = nullptr;  // [kLl8MaxRows]
  float* d_topk_vals = nullptr;             // [kLl8MaxRows, kMaxGpuTopK]
  int32_t* d_topk_ids = nullptr;            // [kLl8MaxRows, kMaxGpuTopK]
  int32_t* d_topk_cnt = nullptr;            // [kLl8MaxRows]
  int32_t* d_temp_probe_tok = nullptr;      // [kLl8MaxRows]
  double* d_temp_max = nullptr;             // [kLl8MaxRows]
  double* d_temp_se = nullptr;              // [kLl8MaxRows]
  float* d_temp_pval = nullptr;             // [kLl8MaxRows]
  float* d_trace7 = nullptr;        // [7]

  // Pinned host buffers for low-latency H2D/D2H
  int32_t* h_top_ids = nullptr;
  float* h_top_w = nullptr;
  float* h_ar_buf = nullptr;
  float* h_argmax_val = nullptr;
  int32_t* h_argmax_idx = nullptr;
  float* h_argmax_se = nullptr;
  float* h_topk_vals = nullptr;
  int32_t* h_topk_ids = nullptr;
  int32_t* h_topk_cnt = nullptr;
  int32_t* h_temp_probe_tok = nullptr;
  double* h_temp_max = nullptr;
  double* h_temp_se = nullptr;
  float* h_temp_pval = nullptr;
  float* h_logits_row_pinned = nullptr;     // [V_l] 1-row pinned bounce for exact T>0 stop-node fetch
  // Optional VRAM-resident Layer-First super-chunk prefill buffers (allocated ONLY when offloading in non-det mode!)
  int super_rows_cap = 0;           // 0 when disabled (0 bytes on 100%-resident GPUs or exact/reproducible!)
  int8_t* d_super_z_i8 = nullptr;   // [super_rows_cap, D_lat] (FITQ 1.0)
  float* d_super_z_scale = nullptr; // [super_rows_cap] (FITQ 1.0)
  int32_t* d_super_z_sum = nullptr; // [super_rows_cap] (FITQ 1.0)
  float* d_super_z_in = nullptr;    // [super_rows_cap, D_lat] (GGUF native VTQ/FP4)
  float* d_super_z_out = nullptr;   // [super_rows_cap, D_lat]
  kern::FitqAct128* d_super_z_xq = nullptr; // [super_rows_cap, D_lat / 128] (GGUF MXFP4/Q8_0 int8 activations)

  // Optional pinned host buffers for FITQ 1.0 & GGUF MXFP4 hybrid GPU+CPU offload (allocated ONLY when offloading!)
  int8_t* h_cpu_z_i8 = nullptr;     // [max(buf_rows, super_rows_cap), D_lat]
  float* h_cpu_z_scale = nullptr;   // [max(buf_rows, super_rows_cap)]
  int32_t* h_cpu_z_sum = nullptr;   // [max(buf_rows, super_rows_cap)]
  float* h_cpu_z_in = nullptr;      // [buf_rows, D_lat] (GGUF MXFP4 CPU hybrid FP32 input)
  float* h_cpu_z_out = nullptr;     // [max(buf_rows, super_rows_cap), D_lat]
  float* h_cpu_cell_out = nullptr;  // [det_cells_cap, D_lat] for lock-free ascending-le GPU+CPU reduction

  // Zero-copy cacheable mapped pinned GPU<->CPU handoff state (NO WriteCombined so CPU reads stay cached!)
  bool can_map_host = false;
  bool mapped_handoff_ok = false;
  bool mapped_z_handoff_ok = false;
  bool z_d2h_pending = false;
  int32_t* d_top_ids_mapped = nullptr;
  float* d_top_w_mapped = nullptr;
  uint32_t* h_router_flag = nullptr;
  uint32_t* d_router_flag = nullptr;
  uint32_t* d_router_seq = nullptr;
  uint32_t router_seq_expected = 0;
  uint32_t* h_z_flag = nullptr;
  uint32_t* d_z_flag = nullptr;
  uint32_t* d_z_seq = nullptr;
  uint32_t z_seq_expected = 0;
  int8_t* d_cpu_z_i8_mapped = nullptr;
  float* d_cpu_z_scale_mapped = nullptr;
  int32_t* d_cpu_z_sum_mapped = nullptr;
  float* d_cpu_z_out_mapped = nullptr;
  float* d_cpu_cell_out_mapped = nullptr;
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
  // Per-rank flat copies of live slot state (GDP S, conv, KV K/V + scales, Idx K, h_final, MTP KV + scales)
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
  std::vector<DraftDynRing> draft_dyn;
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
};

struct GraphKey {
  int kind = 0;
  int R = 0;
  int n_chains = 0;
  int sparse = 0;
  int want_logits = 0;
  int has_mask = 0;
  int draft_q4 = 0;
  bool operator<(const GraphKey& o) const {
    if (kind != o.kind) return kind < o.kind;
    if (R != o.R) return R < o.R;
    if (n_chains != o.n_chains) return n_chains < o.n_chains;
    if (sparse != o.sparse) return sparse < o.sparse;
    if (want_logits != o.want_logits) return want_logits < o.want_logits;
    if (has_mask != o.has_mask) return has_mask < o.has_mask;
    return draft_q4 < o.draft_q4;
  }
};

struct GraphEntry {
  cudaGraphExec_t exec[kMaxWorld] = {};
  bool used_draft_lm[kMaxWorld] = {};
};

struct ScPrelaunchState {
  bool active = false;
  bool router_mapped = false;
  uint32_t router_seq = 0;
  std::vector<uint8_t> hyb;
  std::vector<uint8_t> t0;
  std::vector<uint8_t> z_mapped;
  std::vector<uint32_t> z_seq;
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
  int mtp_E = 0;
  int max_E = 512;
  int K_top = 10;
  int exp_ff = 4096;
  int mtp_exp_ff = 0;
  int max_exp_ff = 4096;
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
  KvMode mtp_kv_mode = KvMode::F16;
  bool p2p_all = false;
  bool p2p_nvlink = false;
  int p2p_root = 0;
  bool trace_on = false;
  bool prof_on = false;
  bool emb_inflight = false;
  bool low_vram = false;
  struct ProfAcc {
    double wide_res = 0, gdp_proj = 0, gdp_ssm = 0, mqa_proj = 0, mqa_attn = 0;
    double dense_ffn = 0, moe_route = 0, moe_shared = 0, moe_exp = 0, allreduce = 0, lm_head = 0;
    int calls = 0;
    void reset() { *this = {}; }
  } prof{};
  cudaEvent_t prof_e0 = nullptr, prof_e1 = nullptr;
  int ar_parity = 0;
  bool ar_buf_in_use[2] = {false, false};
  bool host_ar_f16_ready = false;
  bool host_ar_bcast_inflight = false;
  bool all_resident = false;
  int super_chunk_cap = 0;
  bool super_needs_q8 = false;      // some trunk MoE layer consumes int8 activations (std_moe_uses_q8_act)
  bool cpu_hybrid_enabled = false;
  bool overlap_sc_enabled = true;
  std::unique_ptr<fitq1_cpu::Fitq1CpuPool> cpu_pool;
  bool mxfp4_cpu_hybrid_enabled = false;
  std::unique_ptr<mxfp4_cpu::Mxfp4CpuPool> mxfp4_cpu_pool;
  // Pack #5J-A/B runtime controls (all OFF by default for 100% Baseline Pack #5H reproducibility)
  bool pack5j_nm_down = false;
  bool pack5j_asym_t2q2 = false;
  int pack5j_asym_up_type = static_cast<int>(GgmlType::VTQ_T2);
  int pack5j_asym_edge_layers = 2;
  int pack5j_up_res_pct = 15;
  float pack5j_dn_tau = 0.0f;
  int pack5j_dn_topk_pct = 0;
  bool pack5j_sparsity_prof = false;
  bool mxfp4_cpu_q8_up = false;
  bool shared_ddr5_lock = false;
  bool super_gguf_cpu_enabled = false;
  double super_gguf_cpu_override = -1.0;
  bool moe_diag = false;
  uint64_t moe_diag_calls = 0;
  double moe_diag_zd2h_ms = 0.0;
  double moe_diag_cpu_ms = 0.0;
  uint64_t moe_diag_n_cpu = 0, moe_diag_n_gpu = 0, moe_diag_n_res = 0;
  bool l2_persist_active = false;
  double dec_cpu_frac_override = -1.0;
  double dec1_cpu_frac = 0.78;
  double decv_cpu_frac = 0.78;
  double dec16_cpu_frac = 0.45;
  double pf_cpu_frac = 0.72;
  double super_cpu_frac_lo = 0.42;  // Layer-first super-chunk 2K < S <= 8K
  double super_cpu_frac_hi = 0.18;  // Layer-first super-chunk S > 8K
  bool ll8_enabled = false;
  bool ll8_is_host = false;
  M5P2pPolicy ll8_f16_policy = M5P2pPolicy::Auto;
  bool ll8_use_f16 = false;
  bool ll8_use_fp8 = false;
  bool ll16_fused_env = true;
  multi::ExecTopologyDesc tp_topo{};  // Probed TP topology for Pillar 2C adaptive fused collectives
  bool use_asym_ep = false;
  std::vector<double> ep_weights;
  bool router_f16 = false;
  bool fitq1_force_a16 = false;
  bool graphs_enabled = false;
  bool mtp_graphs_enabled = false;
  bool draft_lm_enabled = false;
  int draft_lm_total_v = 0;
  int draft_lm_dyn_v = 0;
  uint2* h_ll8_ring = nullptr;
  size_t ll8_stride = 0;
  kern::Ll8Peers8 ll8_peers{};
  int cur_sync_id = 0;
  int ll8_next_slot = 0;
  bool ll8_eager_pending = false;
  std::map<GraphKey, GraphEntry> graph_cache;

  // Host token embedding table (zero VRAM!) & pinned host staging buffers
  const uint8_t* h_tok_embd = nullptr;
  uint32_t tok_embd_type = 0;
  uint64_t tok_embd_row_bytes = 0;
  const fitq::TensorRecord* fitq_tok_embd = nullptr;
  float* h_emb_pinned = nullptr;
  float* h_warmup_emb_pinned = nullptr;        // [kLl8MaxRows * D] dedicated async MTP warmup staging
  int32_t* h_warmup_meta_pinned = nullptr;     // [2 * kLl8MaxRows] dedicated async MTP warmup slot/pos staging
  bool warmup_h2d_inflight = false;
  int mask_stride_words = 0;
  int32_t* h_meta_pinned = nullptr;            // [5 * kLl8MaxRows] pinned step metadata (sids/pids/ch_*)
  uint32_t* h_mask_pinned = nullptr;           // [kLl8MaxRows * mask_stride_words] pinned grammar bitmasks
  kern::M5PenaltyDesc* h_pen_pinned = nullptr;  // [kLl8MaxRows] pinned penalty descriptors
  int load_threads = 4;

  // Optional sidecar MTP file
  std::unique_ptr<gguf::ModelFiles> mtp_mf;
  std::string mtp_blk_pfx = "mtp.blk.0.";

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

  void init() {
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
    // Single-layer MTP MQA KV stays F16 (or F32 in exact mode), matching Mistral 5 params.json fp8_kv_cache=false.
    mtp_kv_mode = kv_is_f32 ? KvMode::F32 : KvMode::F16;
    if (const char* e = std::getenv("VX_M5_MTP_KV"); e && *e) {
      const std::string v(e);
      if (kv_is_f32 || (v != "f16" && v != "i8")) fail("mistral5: VX_M5_MTP_KV='{}' (expected f16 or i8, not with f32 KV)", v);
      if (v == "i8") {
        mtp_kv_mode = KvMode::Int8;
        std::fprintf(stderr, "mistral5: MTP KV i8\n");
      }
    }
    if (!kern::m5_moe_tc_enabled()) std::fprintf(stderr, "mistral5: MoE tensor cores off\n");
    if (!kern::m5_dsa_select_split_enabled()) std::fprintf(stderr, "mistral5: DSA select single block\n");
    if (cfg.devices.empty()) cfg.devices = {0};
    W = static_cast<int>(cfg.devices.size());
    if (W < 1 || W > kMaxWorld) fail("mistral5: device count {} out of supported range [1..{}]", W, kMaxWorld);
    cfg.max_requests = std::max(1, cfg.max_requests);
    cfg.max_context = std::max(64, cfg.max_context);
    cfg.max_rows = std::max(16, cfg.max_rows);
    cfg.prefill_chunk = std::clamp(cfg.prefill_chunk, 64, 4096);

    const char* trace_env = std::getenv("VX_M5_TRACE");
    trace_on = cfg.trace_layers || (trace_env && *trace_env && std::atoi(trace_env) != 0);
    const char* prof_env = std::getenv("VX_M5_PROF");
    prof_on = (prof_env && *prof_env && std::atoi(prof_env) != 0);
    ll8_f16_policy = parse_m5_ll8_f16_env(std::getenv("VX_M5_LL8_F16"));
    ll8_use_f16 = m5_resolve_ll8_f16(ll8_f16_policy, false, det_mode());
    const char* ll16_f_env = std::getenv("VX_M5_LL16_FUSED");
    ll16_fused_env = !(ll16_f_env && *ll16_f_env && std::atoi(ll16_f_env) == 0);
    const char* router_f32_env = std::getenv("VX_M5_ROUTER_F32");
    router_f16 = !det_mode() && !(router_f32_env && *router_f32_env && std::atoi(router_f32_env) != 0);
    fitq1_force_a16 = mf->is_fitq() && mf->fitq() && (mf->fitq()->activation_route() == "a16");

    // Pack #5J-A / #5J-B runtime controls (disabled in exact/reproducible mode)
    if (const char* e = std::getenv("VX_M5_MOE_DIAG"); e && *e && std::atoi(e) != 0) {
      moe_diag = true;
    }
    if (!det_mode()) {
      {
        const char* q8u = std::getenv("VX_M5_CPU_Q8_UP");
        mxfp4_cpu_q8_up = !(q8u && *q8u && std::atoi(q8u) == 0);
      }
#if defined(CX_ARCH_PACK_BLACKWELL) || defined(CX_ARCH_PACK_HOPPER)
      // Default-enable Pack #5J-A Neuron-Major exact ReLU^2 ZeroSkip on Blackwell & Hopper (overridable via VX_M5_NM_DOWN=0).
      {
        int dev0_cc_maj = 0;
        (void)cudaDeviceGetAttribute(&dev0_cc_maj, cudaDevAttrComputeCapabilityMajor, cfg.devices[0]);
        if (dev0_cc_maj >= 9) {
          pack5j_nm_down = true;
        }
      }
#if defined(CX_ARCH_PACK_BLACKWELL)
      if (const char* e = std::getenv("VX_M5_ASYM_T2Q2"); e && *e && std::atoi(e) != 0) {
        pack5j_asym_t2q2 = true;
        pack5j_nm_down = true;
      }
#endif
      if (const char* e = std::getenv("VX_M5_NM_DOWN"); e && *e) {
        pack5j_nm_down = (std::atoi(e) != 0);
      }
#if defined(CX_ARCH_PACK_BLACKWELL)
      if (const char* e = std::getenv("VX_M5_ASYM_UP_TIER"); e && *e) {
        std::string s(e);
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (s == "t2p5" || s == "vtq_t2p5" || s == "65") {
          pack5j_asym_up_type = static_cast<int>(GgmlType::VTQ_T2P5);
        }
      }
      if (const char* e = std::getenv("VX_M5_ASYM_EDGE_LAYERS"); e && *e) {
        pack5j_asym_edge_layers = std::max(0, std::atoi(e));
      }
#endif
#endif
      if (const char* e = std::getenv("VX_M5_UP_RES_PCT"); e && *e) {
        pack5j_up_res_pct = std::clamp(std::atoi(e), 0, 100);
      }
      if (const char* e = std::getenv("VX_M5_DN_TAU"); e && *e) {
        pack5j_dn_tau = std::max(0.0f, static_cast<float>(std::atof(e)));
      }
      if (const char* e = std::getenv("VX_M5_DN_TOPK_PCT"); e && *e) {
        pack5j_dn_topk_pct = std::clamp(std::atoi(e), 0, 100);
      }
      if (const char* e = std::getenv("VX_M5_SPARSITY_PROF"); e && *e && std::atoi(e) != 0) {
        pack5j_sparsity_prof = true;
      }
      if (const char* e = std::getenv("VX_M5_DEC_CPU_FRAC"); e && *e) {
        dec_cpu_frac_override = std::clamp(std::atof(e), 0.0, 1.0);
      }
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

    // Auto-discover or open MTP sidecar GGUF before validating MTP-dependent kernel bounds
    std::string resolved_mtp;
    if (cfg.draft_depth > 0 && cfg.drafter_path != "none" && cfg.drafter_path != "off") {
      auto try_open_mtp = [&](const std::filesystem::path& p, bool warn_on_fail) -> bool {
        try {
          auto opened = std::make_unique<gguf::ModelFiles>(gguf::ModelFiles::open(p));
          const auto* ma = opened->kv("general.architecture");
          if (ma && ma->as_string() == "mistral5_mtp") {
            mtp_mf = std::move(opened);
            mtp_blk_pfx = "mtp.blk.0.";
            resolved_mtp = platform::path_to_utf8(p);
            return true;
          }
          if (ma && ma->as_string() == "nemochonk") {
            const auto* npl = opened->kv("nemochonk.nextn_predict_layers");
            if (npl && npl->is_int() && npl->as_int() >= 1) {
              std::string found_pfx = std::format("blk.{}.", hp.n_layer);
              if (!find_role(*opened, found_pfx, "nextn.eh_proj", false)) {
                for (const auto* t : opened->tensors()) {
                  const size_t pos = t->name.find(".nextn.eh_proj");
                  if (pos != std::string::npos && t->name.rfind("blk.", 0) == 0) {
                    found_pfx = t->name.substr(0, pos + 1);
                    break;
                  }
                }
              }
              mtp_mf = std::move(opened);
              mtp_blk_pfx = std::move(found_pfx);
              resolved_mtp = platform::path_to_utf8(p);
              return true;
            }
          }
          if (warn_on_fail) {
            std::fprintf(stderr, "mistral5: note: ignoring drafter '%s' (arch is not mistral5_mtp or nemochonk nextn)\n",
                         platform::path_to_utf8(p).c_str());
          }
        } catch (const std::exception& e) {
          if (warn_on_fail) {
            std::fprintf(stderr, "mistral5: note: could not open MTP drafter '%s': %s\n",
                         platform::path_to_utf8(p).c_str(), e.what());
          }
        }
        return false;
      };

      std::set<std::string> verified_mtp_keys;
      auto verify_fitq_single_path = [&](const std::filesystem::path& p) {
        if (!mf->is_fitq() || !mf->fitq()) return;
        (void)mf->fitq()->verify_used_source_path(p, &verified_mtp_keys);
      };
      auto verify_fitq_companion_path = [&](const std::filesystem::path& p) {
        verify_fitq_single_path(p);
        // If p is a split GGUF shard ("<stem>-DDDDD-of-NNNNN.gguf"), also verify sibling shards before opening
        // so a header-corrupted sibling shard registered in meta.source_files is never silently skipped.
        const std::string fn = platform::path_to_utf8(p.filename());
        if (fn.size() > 20 && fn.ends_with(".gguf")) {
          const size_t n = fn.size();
          const bool fmt_ok = (fn[n - 20] == '-') && (fn.compare(n - 14, 4, "-of-") == 0);
          bool digits_ok = fmt_ok;
          for (size_t i = n - 19; digits_ok && i < n - 14; ++i) digits_ok = std::isdigit(static_cast<unsigned char>(fn[i])) != 0;
          for (size_t i = n - 10; digits_ok && i < n - 5; ++i) digits_ok = std::isdigit(static_cast<unsigned char>(fn[i])) != 0;
          if (digits_ok) {
            const int count = std::stoi(fn.substr(n - 10, 5));
            const std::string stem = fn.substr(0, n - 20);
            for (int k = 1; k <= count && k <= 256; ++k) {
              char tail[32];
              std::snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", k, count);
              verify_fitq_single_path(p.parent_path() / platform::utf8_path(stem + tail));
            }
          }
        }
      };

      if (!cfg.drafter_path.empty()) {
        const auto cand = platform::utf8_path(cfg.drafter_path);
        verify_fitq_companion_path(cand);
        (void)try_open_mtp(cand, true);
      } else if (!hp.mtp_file.empty() && !mf->shards().empty()) {
        const auto dir = mf->shards()[0].path.parent_path();
        const auto cand = dir / platform::utf8_path(hp.mtp_file);
        std::error_code ec;
        if (std::filesystem::is_regular_file(cand, ec) && !ec) {
          verify_fitq_companion_path(cand);
          (void)try_open_mtp(cand, true);
        }
      } else if (mf->is_fitq() && mf->fitq()) {
        // Deterministic FITQ 1.0 folder auto-discovery: prefer mtp.gguf, then sorted *mtp*.gguf
        std::vector<std::filesystem::path> cands;
        std::error_code ec;
        for (const auto& ent : std::filesystem::directory_iterator(mf->fitq()->folder(), ec)) {
          if (ec) break;
          if (!ent.is_regular_file(ec) || ec) continue;
          const auto p = ent.path();
          std::string fname = platform::path_to_utf8(p.filename());
          for (char& ch : fname) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (fname.size() > 5 && fname.ends_with(".gguf") && fname.find("mtp") != std::string::npos) {
            cands.push_back(p);
          }
        }
        std::sort(cands.begin(), cands.end(), [](const std::filesystem::path& a, const std::filesystem::path& b) {
          std::string fa = platform::path_to_utf8(a.filename());
          std::string fb = platform::path_to_utf8(b.filename());
          for (char& ch : fa) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          for (char& ch : fb) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          const bool ae = (fa == "mtp.gguf");
          const bool be = (fb == "mtp.gguf");
          if (ae != be) return ae;
          return fa < fb;
        });
        for (const auto& p : cands) {
          verify_fitq_companion_path(p);
          if (try_open_mtp(p, false)) break;
        }
      }

      // Verify ALL shards of the selected MTP GGUF (single or split shards, explicit or auto-discovered)
      // that reside inside the FITQ model folder (propagating integrity errors outside any catch).
      if (mtp_mf && mf->is_fitq() && mf->fitq()) {
        for (const auto& sh : mtp_mf->shards()) {
          verify_fitq_companion_path(sh.path);
        }
      }
    }

    // Inspect optional MTP sidecar expert count & hidden width upfront (allows REAP trunk E != MTP E and pruned/ragged exp_ff).
    mtp_E = 0;
    mtp_exp_ff = 0;
    if (mtp_mf) {
      if (const auto* teff = find_role(*mtp_mf, mtp_blk_pfx, "ffn_exp_ff", false);
          teff && teff->type == static_cast<uint32_t>(GgmlType::I32) && teff->n_elems > 0 && teff->n_elems <= 512 &&
          teff->nbytes >= teff->n_elems * sizeof(int32_t)) {
        mtp_E = static_cast<int>(teff->n_elems);
        std::vector<int32_t> eff_v(static_cast<size_t>(mtp_E));
        std::memcpy(eff_v.data(), mtp_mf->tensor_data(*teff), eff_v.size() * sizeof(int32_t));
        for (int32_t v : eff_v) mtp_exp_ff = std::max(mtp_exp_ff, static_cast<int>(v));
      }
      if (const auto* tu = find_role(*mtp_mf, mtp_blk_pfx, "ffn_up_exps", false)) {
        if (mtp_E <= 0 && tu->shape.size() >= 3 && tu->shape[2] > 0) mtp_E = static_cast<int>(tu->shape[2]);
        if (mtp_exp_ff <= 0 && tu->shape.size() >= 3 && tu->shape[1] > 0) mtp_exp_ff = static_cast<int>(tu->shape[1]);
      }
      if (mtp_E <= 0) {
        if (const auto* tg = find_role(*mtp_mf, mtp_blk_pfx, "ffn_gate_inp", false)) {
          if (tg->shape.size() >= 2 && tg->shape[1] > 0) mtp_E = static_cast<int>(tg->shape[1]);
        }
      }
      if (mtp_E <= 0) mtp_E = E;
      if (mtp_exp_ff <= 0) mtp_exp_ff = exp_ff;
      if (mtp_E < 1 || mtp_E > 512) {
        fail("mistral5: unsupported MTP expert_count={} (supported: [1..512])", mtp_E);
      }
      if (K_top > mtp_E) {
        fail("mistral5: expert_used_count={} exceeds MTP expert_count={}", K_top, mtp_E);
      }
      if (mtp_E < W) {
        fail("mistral5: MTP expert_count={} must be >= device count {}", mtp_E, W);
      }
      if (mtp_exp_ff < 64 || (mtp_exp_ff % 64) != 0) {
        fail("mistral5: MTP expert_feed_forward_length={} must be >= 64 and divisible by 64", mtp_exp_ff);
      }
    }
    max_E = std::max(E, mtp_E);
    max_exp_ff = std::max(exp_ff, mtp_exp_ff);
    for (int eff : hp.exp_ff_lengths) {
      if (eff > 0) {
        if (eff < 64 || (eff % 64) != 0) {
          fail("mistral5: per-layer expert_feed_forward_length={} must be >= 64 and divisible by 64", eff);
        }
        max_exp_ff = std::max(max_exp_ff, eff);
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
      if (exp_ff < 64 || (exp_ff % 64) != 0) {
        fail("mistral5: expert_feed_forward_length {} must be >= 64 and divisible by 64", exp_ff);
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
    if (mf->is_fitq()) {
      const auto& ff = *mf->fitq();
      const std::string emb_name = ff.names().embedding.empty() ? "tok_embeddings.weight" : ff.names().embedding;
      fitq_tok_embd = &ff.require(emb_name);
      if (fitq_tok_embd->shape.size() != 2 || fitq_tok_embd->shape[0] < V || fitq_tok_embd->shape[1] != D) {
        fail("mistral5 fitq1: embedding '{}' shape invalid for vocab={} dim={}", emb_name, V, D);
      }
      if (fitq_tok_embd->kind == fitq::StorageKind::Int8Row) {
        if (!fitq_tok_embd->has_u8 || !fitq_tok_embd->has_scale) {
          fail("mistral5 fitq1: Int8Row embedding '{}' missing required u8/scale parts", emb_name);
        }
      } else if (fitq_tok_embd->kind == fitq::StorageKind::PackedRow) {
        if (!fitq_tok_embd->has_streams || !fitq_tok_embd->has_scale) {
          fail("mistral5 fitq1: PackedRow embedding '{}' missing required streams/scale parts", emb_name);
        }
      } else if (fitq_tok_embd->kind == fitq::StorageKind::Exact) {
        if (fitq_tok_embd->dtype != fitq::ExactDtype::F32 &&
            fitq_tok_embd->dtype != fitq::ExactDtype::BF16 &&
            fitq_tok_embd->dtype != fitq::ExactDtype::F16) {
          fail("mistral5 fitq1: unsupported exact embedding dtype '{}' for '{}' (supported: f32, bf16, f16)",
               fitq::exact_dtype_name(fitq_tok_embd->dtype), emb_name);
        }
        const uint64_t need_b = static_cast<uint64_t>(V) * static_cast<uint64_t>(D) *
                                fitq::exact_dtype_bytes(fitq_tok_embd->dtype);
        if (!fitq_tok_embd->has_data || fitq_tok_embd->data.nbytes < need_b) {
          fail("mistral5 fitq1: exact embedding '{}' data too small ({} < {})",
               emb_name, fitq_tok_embd->has_data ? fitq_tok_embd->data.nbytes : 0ULL, need_b);
        }
      } else {
        fail("mistral5 fitq1: unsupported embedding storage kind '{}' for '{}'",
             fitq::storage_kind_name(fitq_tok_embd->kind), emb_name);
      }
    } else {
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
    }

    // Detect low-VRAM devices (<= 14 GiB, e.g. RTX 3060 12 GB / 3070 8 GB / 3080 10 GB) to scale scratch leanly.
    size_t min_vram_total = std::numeric_limits<size_t>::max();
    for (int r = 0; r < W; ++r) {
      VX_CK(cudaSetDevice(cfg.devices[static_cast<size_t>(r)]));
      size_t vf = 0, vt = 0;
      if (cudaMemGetInfo(&vf, &vt) == cudaSuccess && vt > 0) {
        min_vram_total = std::min(min_vram_total, vt);
      } else {
        (void)cudaGetLastError();
      }
    }
    low_vram = (min_vram_total <= (14ULL << 30));
    if (low_vram && !cfg.prefill_chunk_explicit) {
      // 8 GB GPUs stay at 256 to maximize VRAM residency; 10-14 GB GPUs use 512 (+97 MB) to halve prefill sweeps.
      const int auto_chunk = (min_vram_total <= (9ULL << 30)) ? 256 : 512;
      cfg.prefill_chunk = std::min(cfg.prefill_chunk, auto_chunk);
    } else if (!low_vram && !cfg.prefill_chunk_explicit && min_vram_total >= (64ULL << 30) && cfg.prefill_chunk < 4096) {
      // High-VRAM (>= 64 GiB, e.g. H100 80GB): chunk=4096 fills BM=64 WGMMA expert tiles (~80 tok/expert) and cuts MoE sweeps 4x!
      cfg.prefill_chunk = 4096;
    }

    // Initialize CUDA devices, streams, P2P NVLink access
    ranks.resize(static_cast<size_t>(W));
    const int buf_rows = std::max({cfg.max_rows, cfg.prefill_chunk, kMaxVerifyChain});
    mask_stride_words = (V + 31) >> 5;
    VX_CK_ALLOC(cudaHostAlloc(&h_emb_pinned, static_cast<size_t>(buf_rows) * D * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_warmup_emb_pinned, static_cast<size_t>(kLl8MaxRows) * D * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_warmup_meta_pinned, static_cast<size_t>(2 * kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_meta_pinned, static_cast<size_t>(5 * kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_mask_pinned,
                              static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(mask_stride_words) * sizeof(uint32_t),
                              cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_pen_pinned, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5PenaltyDesc),
                              cudaHostAllocPortable));

    // Heterogeneous-aware AsymmetricExpertMap across ranks:
    // homogeneous GPUs keep exact uniform `(r * E) / W`; heterogeneous GPUs (mixed VRAM/arch)
    // or explicit `VX_GPU_SHARE` automatically distribute experts by VRAM x compute capacity.
    std::vector<uint64_t> rk_free_vram(static_cast<size_t>(W), 0);
    std::vector<double> rk_speed(static_cast<size_t>(W), 1.0);
    std::vector<vx::arch::RankRoute> rk_routes;
    rk_routes.reserve(static_cast<size_t>(W));
    uint64_t min_vram_ep = UINT64_MAX, max_vram_ep = 0;
    double min_spd_ep = 1e9, max_spd_ep = 0.0;
    for (int r = 0; r < W; ++r) {
      const int dev = cfg.devices[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(dev));
      size_t free_b = 0, tot_b = 0;
      (void)cudaMemGetInfo(&free_b, &tot_b);
      const auto dinfo = vx::gpu::query_device_exec_info(dev);
      cudaDeviceProp prop{};
      std::string dname;
      if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) dname = prop.name;
      (void)cudaGetLastError();
      ranks[static_cast<size_t>(r)].cc_major = dinfo.cc_major;
      rk_free_vram[static_cast<size_t>(r)] = static_cast<uint64_t>(free_b > 0 ? free_b : tot_b);
      const double spd = static_cast<double>(std::max(1, dinfo.sm_count)) *
                         (dinfo.cc >= 120 ? 1.8 : (dinfo.cc >= 89 ? 1.35 : (dinfo.cc >= 80 ? 1.0 : (dinfo.cc >= 75 ? 0.90 : 0.75))));
      rk_speed[static_cast<size_t>(r)] = spd;
      min_vram_ep = std::min(min_vram_ep, static_cast<uint64_t>(tot_b));
      max_vram_ep = std::max(max_vram_ep, static_cast<uint64_t>(tot_b));
      min_spd_ep = std::min(min_spd_ep, spd);
      max_spd_ep = std::max(max_spd_ep, spd);
      rk_routes.push_back(vx::arch::resolve_rank_route(
          vx::arch::ModelFamily::Mistral5, r, dev,
          dinfo.cc_major, dinfo.cc_minor, dinfo.sm_count, dinfo.max_optin_smem,
          static_cast<uint64_t>(tot_b), /*vram_bw_gbs=*/0.0, dname));
    }
    std::vector<double> env_share;
    if (const char* gs = std::getenv("VX_GPU_SHARE"); gs && *gs) {
      std::string s(gs);
      size_t pos = 0;
      while (pos < s.size()) {
        const size_t sep = s.find_first_of(",:", pos);
        const std::string tok = (sep == std::string::npos) ? s.substr(pos) : s.substr(pos, sep - pos);
        if (!tok.empty()) {
          const double v = std::atof(tok.c_str());
          if (std::isfinite(v) && v > 0.0) env_share.push_back(v);
        }
        if (sep == std::string::npos) break;
        pos = sep + 1;
      }
    }
    use_asym_ep = (W > 1) &&
                  (env_share.size() == static_cast<size_t>(W) ||
                   (max_vram_ep > 0 && static_cast<double>(min_vram_ep) < 0.85 * static_cast<double>(max_vram_ep)) ||
                   (max_spd_ep > 0.0 && min_spd_ep < 0.85 * max_spd_ep));
    ep_weights.assign(static_cast<size_t>(W), 1.0 / static_cast<double>(W));
    if (use_asym_ep) {
      ep_weights = vx::multi::compute_vram_capped_expert_weights(
          rk_free_vram, rk_speed, /*total_expert_bytes=*/0,
          env_share.size() == static_cast<size_t>(W) ? env_share : std::vector<double>{});
    }
    const auto exp_map = vx::multi::build_asymmetric_expert_map(
        E, ep_weights, /*popularity_order=*/{}, /*peer_tier_mode=*/false, /*min_per_rank=*/1);

    // VX_M5_DENSE_SHARE=a:b[:...] (one integer 1..16 per rank, in --stages order) skews the GDP heads, dense FFN and
    // shared-expert FFN. MQA heads, vocab and experts are not affected. Unset keeps the even split.
    std::vector<int> dense_share;
    if (const char* ds = std::getenv("VX_M5_DENSE_SHARE"); ds && *ds) {
      const char* p = ds;
      for (bool more = true; more;) {
        int v = 0, nd = 0;
        for (; *p >= '0' && *p <= '9' && nd < 3; ++p, ++nd) v = v * 10 + (*p - '0');
        more = (*p == ':');
        if (nd == 0 || v < 1 || v > 16 || (!more && *p != '\0')) {
          fail("mistral5: VX_M5_DENSE_SHARE={}: expected {} integers in [1, 16] joined by ':'", ds, W);
        }
        dense_share.push_back(v);
        if (more) ++p;
      }
      if (dense_share.size() != static_cast<size_t>(W)) {
        fail("mistral5: VX_M5_DENSE_SHARE={}: expected {} integers in [1, 16] joined by ':'", ds, W);
      }
    }
    const int* const dense_w = dense_share.empty() ? nullptr : dense_share.data();
    const int base_ff_unit = dense_w ? 64 : 32;  // skewed cuts stay on the 64-row tiles of the Q8_0 IMMA kernel
    int gdp_col_unit = 64;
    int ff_unit = base_ff_unit;
    int sff_unit = base_ff_unit;
    bool has_dense_ffn = false;
    bool has_moe_shexp = false;
    if (W > 1) {
      auto scan_col_units = [&](const gguf::ModelFiles& src_mf, bool scan_gdp_and_dense) {
        if (src_mf.is_fitq()) {
          if (scan_gdp_and_dense) {
            gdp_col_unit = std::lcm(gdp_col_unit, 128);
            ff_unit = std::lcm(ff_unit, 128);
            has_dense_ffn = has_dense_ffn || (dense_ff > 0);
          }
          sff_unit = std::lcm(sff_unit, 128);
          has_moe_shexp = has_moe_shexp || (shared_ff > 0);
          return;
        }
        for (const auto* t : src_mf.tensors()) {
          if (!t) continue;
          std::string_view nm = t->name;
          if (nm.ends_with(".weight")) nm.remove_suffix(7);
          if (scan_gdp_and_dense && (nm.ends_with(".ssm_out") || nm.ends_with(".attn_output"))) {
            gdp_col_unit = m5_col_slice_unit(gdp_col_unit, t->type, false);
          } else if (scan_gdp_and_dense && nm.ends_with(".ffn_down")) {
            has_dense_ffn = true;
            ff_unit = m5_col_slice_unit(ff_unit, t->type, false);
          } else if (nm.ends_with(".ffn_down_shexp")) {
            has_moe_shexp = true;
            sff_unit = m5_col_slice_unit(sff_unit, t->type, false);
          }
        }
      };
      scan_col_units(*mf, /*scan_gdp_and_dense=*/true);
      if (mtp_mf) scan_col_units(*mtp_mf, /*scan_gdp_and_dense=*/false);
    }
    const int gdp_head_unit = std::max(1, gdp_col_unit / 64);
    if (W > 1) {
      const bool gdp_bad = (H_gdp % gdp_head_unit != 0) || (H_gdp / gdp_head_unit < W);
      const bool ff_bad = has_dense_ffn && (dense_ff % ff_unit != 0 || dense_ff / ff_unit < W);
      const bool sff_bad = has_moe_shexp && (shared_ff % sff_unit != 0 || shared_ff / sff_unit < W);
      if (dense_w && (gdp_bad || ff_bad || sff_bad)) {
        fail("mistral5: VX_M5_DENSE_SHARE={}: cannot split GDP heads {} (unit {}), FFN {} (unit {}), shared FFN {} (unit {}) over {} GPUs",
             std::getenv("VX_M5_DENSE_SHARE"), H_gdp, gdp_head_unit, dense_ff, ff_unit, shared_ff, sff_unit, W);
      }
      if (!dense_w && (gdp_bad || ff_bad || sff_bad)) {
        fail("mistral5: cannot split GDP heads {} (unit {}), FFN {} (unit {}), shared FFN {} (unit {}) over {} GPUs",
             H_gdp, gdp_head_unit, dense_ff, ff_unit, shared_ff, sff_unit, W);
      }
    }
    const std::vector<int> h_cuts = (W > 1) ? compute_m5_tp_cuts(H_gdp / gdp_head_unit, W, dense_w) : std::vector<int>{0, H_gdp};
    const std::vector<int> f_cuts =
        (W > 1 && has_dense_ffn) ? compute_m5_tp_cuts(dense_ff / ff_unit, W, dense_w) : std::vector<int>{0, dense_ff};
    const std::vector<int> sf_cuts =
        (W > 1 && has_moe_shexp) ? compute_m5_tp_cuts(shared_ff / sff_unit, W, dense_w) : std::vector<int>{0, shared_ff};

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      Rk.rank = r;
      Rk.dev = cfg.devices[static_cast<size_t>(r)];
      Rk.buf_rows = buf_rows;
      VX_CK(cudaSetDevice(Rk.dev));
      Rk.dev_initialized = true;
      VX_CK(vx_fd::create_prio_stream(&Rk.stream, true));
      VX_CK(cudaStreamCreateWithFlags(&Rk.copy_stream, cudaStreamNonBlocking));
      for (int p = 0; p < 2; ++p) {
        VX_CK(cudaEventCreateWithFlags(&Rk.ar_ready[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.ar_done[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.ar_f16_conv[p], cudaEventDisableTiming));
        for (int c = 0; c < RankCtx::kArDmaChunks; ++c) {
          VX_CK(cudaEventCreateWithFlags(&Rk.ar_ch_d2h[p][c], cudaEventDisableTiming));
        }
        VX_CK(cudaEventCreateWithFlags(&Rk.copy_done[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.stage_free[p], cudaEventDisableTiming));
      }
      for (int ms = 0; ms < RankCtx::kMetaSlots; ++ms) {
        VX_CK(cudaEventCreateWithFlags(&Rk.meta_h2d_done[ms], cudaEventDisableTiming));
      }
      VX_CK(cudaEventCreateWithFlags(&Rk.emb_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.warmup_h2d_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.router_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.z_rot_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.z_d2h_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.cpu_z_h2d_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.lru_compute_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreate(&Rk.moe_t0));
      VX_CK(cudaEventCreate(&Rk.moe_t1));
      kern::cublas_init(Rk.cublas, Rk.dev, Rk.stream);

      // Compute TP+EP shard slices
      const int eff_h_u = (W > 1) ? gdp_head_unit : 1;
      Rk.h0 = h_cuts[static_cast<size_t>(r)] * eff_h_u;
      Rk.H_l = h_cuts[static_cast<size_t>(r + 1)] * eff_h_u - Rk.h0;
      Rk.q0 = (r * H_q) / W;
      Rk.Q_l = ((r + 1) * H_q) / W - Rk.q0;
      if (W > 1 && has_dense_ffn) {
        Rk.f0 = f_cuts[static_cast<size_t>(r)] * ff_unit;
        Rk.F_l = f_cuts[static_cast<size_t>(r + 1)] * ff_unit - Rk.f0;
      } else {
        Rk.f0 = (r == 0) ? 0 : dense_ff;
        Rk.F_l = (r == 0) ? dense_ff : 0;
      }
      if (W > 1 && has_moe_shexp) {
        Rk.sf0 = sf_cuts[static_cast<size_t>(r)] * sff_unit;
        Rk.SF_l = sf_cuts[static_cast<size_t>(r + 1)] * sff_unit - Rk.sf0;
      } else {
        Rk.sf0 = (r == 0) ? 0 : shared_ff;
        Rk.SF_l = (r == 0) ? shared_ff : 0;
      }
      Rk.e0 = exp_map.rank_offsets[static_cast<size_t>(r)];
      Rk.E_l = exp_map.rank_counts[static_cast<size_t>(r)];
      Rk.v0 = (r * V) / W;
      Rk.V_l = ((r + 1) * V) / W - Rk.v0;
    }
    {
      std::string gdp, ffn, sffn;
      for (const RankCtx& Rk : ranks) {
        const char* sep = Rk.rank ? ":" : "";
        gdp += sep + std::to_string(Rk.H_l);
        ffn += sep + std::to_string(Rk.F_l);
        sffn += sep + std::to_string(Rk.SF_l);
      }
      std::fprintf(stderr, "mistral5: dense share GDP heads %s, FFN %s, shared FFN %s\n", gdp.c_str(), ffn.c_str(),
                   sffn.c_str());
    }

    // Probe and enable P2P access across all pairs if W > 1; distinguish true NVLink vs PCIe P2P!
    // Default-safe IOMMU policy: only enable direct BAR1 P2P / VRAM LL8 when ALL pairs have native NVLink
    // (cudaDevP2PAttrNativeAtomicSupported == 1), because PCIe P2P BAR1 writes can trigger AMD-Vi/VT-d
    // IO_PAGE_FAULT hangs when host IOMMU translation is active. Non-NVLink/mixed topologies use
    // IOMMU-safe mapped host-RAM LL8 (`ll8=host`) unless the user explicitly opts in via VX_M5_P2P=1.
    p2p_all = (W > 1);
    p2p_nvlink = (W > 1);
    p2p_root = 0;
    const M5P2pPolicy p2p_policy = parse_m5_p2p_env(std::getenv("VX_M5_P2P"));
    const bool p2p_force_pcie = (p2p_policy == M5P2pPolicy::ForceOn);
    if (p2p_policy == M5P2pPolicy::ForceOff) {
      p2p_all = false;
      p2p_nvlink = false;
    }
    if (p2p_all) {
      int best_nv_deg = -1;
      for (int i = 0; i < W && p2p_all; ++i) {
        int nv_deg = 0;
        for (int j = 0; j < W && p2p_all; ++j) {
          if (i == j) continue;
          const auto dec = vx::multi::probe_live_pair_link(
              ranks[static_cast<size_t>(i)].dev,
              ranks[static_cast<size_t>(j)].dev,
              p2p_force_pcie,
              p2p_policy == M5P2pPolicy::ForceOff,
              det_mode());
          if (!dec.allow_bar1_p2p) {
            p2p_all = false;
            p2p_nvlink = false;
            break;
          }
          if (dec.is_nvlink) {
            ++nv_deg;
          } else {
            p2p_nvlink = false;
          }
        }
        if (nv_deg > best_nv_deg) {
          best_nv_deg = nv_deg;
          p2p_root = i;
        }
      }
      if (p2p_all && !p2p_nvlink && !p2p_force_pcie) {
        p2p_all = false;
      }
      if (p2p_all) {
        for (int i = 0; i < W && p2p_all; ++i) {
          VX_CK(cudaSetDevice(ranks[static_cast<size_t>(i)].dev));
          for (int j = 0; j < W && p2p_all; ++j) {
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

    // Load dense weights, allocate per-slot states & scratch, then load routed experts with S3 VRAM/RAM split.
    uint64_t total_exp_bytes_all = 0;
    uint64_t total_res_bytes_all = 0;
    bool any_offload = false;

    for (int r = 0; r < W; ++r) {
      load_rank_dense_and_scratch(ranks[static_cast<size_t>(r)]);
    }

    // Initialize Zero-Fence LL8 Direct-PUSH AllReduce rings (NVLink P2P VRAM or Mapped Host-RAM for PCIe/mixed!)
    const char* ll8_env = std::getenv("VX_M5_LL8");
    const bool ll8_want = (W > 1) && !(ll8_env && *ll8_env && std::atoi(ll8_env) == 0);
    if (ll8_want) {
      ll8_stride = (static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(D_lat + D) + 3ULL) & ~3ULL;
      const size_t ring_bytes = 4ULL * static_cast<size_t>(W) * ll8_stride * sizeof(uint2);
      const size_t ring_total_bytes = ring_bytes + kern::kM5Ll8WrapBarBytes;
      if (p2p_all) {
        ll8_enabled = true;
        ll8_is_host = false;
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK_ALLOC(cudaMalloc(&Rk.d_ll8_ring, ring_total_bytes));
          Rk.owns_ll8_ring = true;
          VX_CK(cudaMemset(Rk.d_ll8_ring, 0, ring_total_bytes));
          ll8_peers.ptr[r] = Rk.d_ll8_ring;
        }
      } else {
        bool all_map = true;
        for (int r = 0; r < W; ++r) {
          cudaDeviceProp prop{};
          if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) != cudaSuccess || !prop.canMapHostMemory) {
            all_map = false;
          }
        }
        if (all_map && cudaHostAlloc(&h_ll8_ring, ring_total_bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
          std::memset(h_ll8_ring, 0, ring_total_bytes);
          ll8_enabled = true;
          ll8_is_host = true;
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            void* dev_p = nullptr;
            VX_CK(cudaHostGetDevicePointer(&dev_p, h_ll8_ring, 0));
            Rk.d_ll8_ring = static_cast<uint2*>(dev_p);
            Rk.owns_ll8_ring = false;
            ll8_peers.ptr[r] = Rk.d_ll8_ring;
          }
        } else {
          (void)cudaGetLastError();
        }
      }
    }
    // Auto-enable coalesced LL128-F16 on PCIe host rings in non-deterministic mode (3.75x less PCIe traffic!).
    // NVLink VRAM rings keep FP32 by default unless VX_M5_LL8_F16=1; exact/reproducible strictly stay FP32.
    ll8_use_f16 = m5_resolve_ll8_f16(ll8_f16_policy, ll8_is_host, det_mode());

    // Populate TP ExecTopologyDesc for Pillar 2C topology-adaptive fused LL16/LL8-BF16 collectives.
    tp_topo = {};
    tp_topo.rank = 0;
    tp_topo.world = W;
    {
      int min_sm = 0;
      int min_cc = 80;
      for (int r = 0; r < W; ++r) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) == cudaSuccess) {
          const int sm = prop.multiProcessorCount;
          const int cc = prop.major * 10 + prop.minor;
          min_sm = (min_sm == 0) ? sm : std::min(min_sm, sm);
          min_cc = (r == 0) ? cc : std::min(min_cc, cc);
        }
      }
      tp_topo.sm_count = (min_sm > 0) ? min_sm : 80;
      tp_topo.arch_cc = min_cc;
      if (W <= 1) {
        tp_topo.link_kind = multi::CommLinkKind::SingleGpu;
      } else if (p2p_nvlink && p2p_all && !ll8_is_host) {
        tp_topo.link_kind = multi::CommLinkKind::NvLinkMesh;
      } else if (p2p_all && !ll8_is_host) {
        tp_topo.link_kind = multi::CommLinkKind::PcieP2P;
      } else {
        tp_topo.link_kind = multi::CommLinkKind::HostMailbox;
      }
    }
    {
      const char* fp8_env = std::getenv("VX_M5_LL128_FP8");
      const bool want_fp8 = (fp8_env && *fp8_env && std::atoi(fp8_env) != 0);
      ll8_use_fp8 = ll8_is_host && ll8_use_f16 && !det_mode() && (tp_topo.arch_cc >= 89) && want_fp8;
      if (const char* sge = std::getenv("VX_M5_SUPER_GGUF_CPU"); sge && *sge) {
        super_gguf_cpu_enabled = (std::atoi(sge) != 0);
      }
      if (const char* sgf = std::getenv("VX_M5_SUPER_GGUF_CPU_FRAC"); sgf && *sgf) {
        super_gguf_cpu_override = std::clamp(std::atof(sgf), 0.0, 0.90);
      }
    }

    // Zero-Sync Mapped-Host FP16 Prefill AllReduce (PCIe / no-P2P, non-deterministic):
    // Eliminates 100% of host cudaStreamSynchronize stalls & single-threaded CPU sums during multi-GPU prefill,
    // while honoring VX_M5_LL8=0 so VX_M5_P2P=0 + VX_M5_LL8=0 strictly falls back to host-pinned FP32 AllReduce.
    if (m5_resolve_mapped_host_ar_f16(W, ll8_want, p2p_all, det_mode())) {
      bool all_map = true;
      for (int r = 0; r < W; ++r) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) != cudaSuccess || !prop.canMapHostMemory) {
          all_map = false;
        }
      }
      if (all_map) {
        const size_t ar_elems = static_cast<size_t>(ranks[0].buf_rows) * static_cast<size_t>(D_lat + D);
        bool ok = true;
        for (int r = 0; r < W && ok; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          for (int p = 0; p < 2 && ok; ++p) {
            if (cudaHostAlloc(&Rk.h_ar_f16[p], ar_elems * sizeof(__half),
                              cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
              ok = false;
              (void)cudaGetLastError();
            }
          }
        }
        for (int r = 0; r < W && ok; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          for (int p = 0; p < 2 && ok; ++p) {
            for (int o = 0; o < W && ok; ++o) {
              void* dp = nullptr;
              if (cudaHostGetDevicePointer(&dp, ranks[static_cast<size_t>(o)].h_ar_f16[p], 0) != cudaSuccess) {
                ok = false;
                (void)cudaGetLastError();
              } else {
                Rk.d_host_ar_f16_peer[p][o] = dp;
              }
            }
          }
        }
        if (ok) {
          host_ar_f16_ready = true;
          if (W == 2) {
            bool peer_ok = true;
            for (int r = 0; r < W && peer_ok; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              if (cudaMalloc(&Rk.d_ar_peer_f16, ar_elems * sizeof(__half)) != cudaSuccess) {
                peer_ok = false;
                (void)cudaGetLastError();
              }
            }
            if (!peer_ok) {
              for (int r = 0; r < W; ++r) {
                RankCtx& Rk = ranks[static_cast<size_t>(r)];
                if (Rk.d_ar_peer_f16) {
                  VX_CK(cudaSetDevice(Rk.dev));
                  (void)cudaFree(Rk.d_ar_peer_f16);
                  Rk.d_ar_peer_f16 = nullptr;
                }
              }
            }
          }
        } else {
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            for (int p = 0; p < 2; ++p) {
              if (Rk.h_ar_f16[p]) { cudaFreeHost(Rk.h_ar_f16[p]); Rk.h_ar_f16[p] = nullptr; }
              for (int o = 0; o < W; ++o) Rk.d_host_ar_f16_peer[p][o] = nullptr;
            }
          }
        }
      }
    }

    // Determine common Layer-First super-chunk capacity across all ranks BEFORE allocating any rank's super-chunk
    // buffers so asymmetric multi-GPU setups (where any rank is 100%-resident) waste zero VRAM!
    // Enabled for FITQ 1.0 AND GGUF (VTQ / MXFP4 / NVFP4 / Q8_0) MoE trunks!
    bool all_trunk_super_ok = true;
    super_needs_q8 = false;
    for (int r = 0; r < W && all_trunk_super_ok; ++r) {
      for (int l = 0; l < hp.n_layer; ++l) {
        const LayerWeights& lw = ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(l)];
        if (lw.ffn_kind != model::FfnKind::MoE) continue;
        if (mf->is_fitq()) {
          if (!lw.moe.is_fitq1) { all_trunk_super_ok = false; break; }
        } else {
          if (quant::fitq::is_fitq(static_cast<int>(lw.moe.ftype_up)) ||
              quant::fitq::is_fitq(static_cast<int>(lw.moe.ftype_down))) {
            all_trunk_super_ok = false;
            break;
          }
          if (std_moe_uses_q8_act(lw.moe.ftype_up) ||
              (lw.moe.host_ftype_up != 0 && std_moe_uses_q8_act(lw.moe.host_ftype_up))) {
            super_needs_q8 = true;
          }
        }
      }
    }
    int planned_super = 0;
    if (all_trunk_super_ok && !det_mode() && !trace_on) {
      int min_cand = std::numeric_limits<int>::max();
      for (int r = 0; r < W; ++r) {
        min_cand = std::min(min_cand, plan_rank_super_chunk_cap(ranks[static_cast<size_t>(r)]));
      }
      if (min_cand >= 2 * cfg.prefill_chunk && min_cand < std::numeric_limits<int>::max()) {
        planned_super = min_cand;
      }
    }

    const auto mi_world = platform::memory_info();
    uint64_t world_avail_ram = mi_world.available;
    if (mi_world.commit_avail > 0) world_avail_ram = std::min(world_avail_ram, mi_world.commit_avail);

    bool any_mmap_offload = false;
    for (int r = 0; r < W; ++r) {
      uint64_t rank_exp = 0, rank_res = 0;
      bool rank_off = false, rank_mmap = false;
      load_rank_experts(ranks[static_cast<size_t>(r)], planned_super, world_avail_ram, rank_exp, rank_res, rank_off, rank_mmap);
      total_exp_bytes_all += rank_exp;
      total_res_bytes_all += rank_res;
      if (rank_off || rank_res < rank_exp) any_offload = true;
      if (rank_mmap) any_mmap_offload = true;
    }
    // Hopper sm_90a Pre-Dequantized FP16 Dense Weight Shadow Pool:
    // Eliminates repeated Q8_0->FP16 dequantization (19.3% on C=16 TTFT, 4.5% on PF 16K) and upgrades
    // R >= 8 dense Q8_0 projections from dp4a (17.9%) to CUDA-Graph-safe FP16 cuBLAS Tensor Core WGMMA,
    // while keeping compact Q8_0 weights for R <= 7 (zero M=1 regression) and requiring >= 6 GiB free VRAM headroom!
    {
      static const bool env_hop_dense_f16 = []() {
        if (const char* e = std::getenv("VX_M5_HOPPER_DENSE_F16"); e && *e) return std::atoi(e) != 0;
        return true;
      }();
      if (env_hop_dense_f16 && !cfg.exact_mode && !det_mode()) {
        for (int r = 0; r < W; ++r) {
          auto& Rk = ranks[static_cast<size_t>(r)];
          if (Rk.cc_major != 9 || !Rk.cublas.usable) continue;
          std::vector<DevMatrix*> q8_mats;
          q8_mats.reserve(512);
          int max_k_mat = D;
          auto consider = [&](DevMatrix& dm) {
            if (dm.fitq1_kind == 0 && dm.ptr != nullptr &&
                dm.type == static_cast<uint32_t>(GgmlType::Q8_0) &&
                dm.rows > 0 && dm.cols > 0 && (dm.cols & 31) == 0) {
              q8_mats.push_back(&dm);
              if (dm.cols > max_k_mat) max_k_mat = dm.cols;
            }
          };
          for (auto& lw : Rk.layers) {
            if (lw.is_gdp) {
              consider(lw.gdp.qkv_w);
              consider(lw.gdp.attn_q);
              consider(lw.gdp.attn_k);
              consider(lw.gdp.attn_v);
              consider(lw.gdp.attn_gate);
              consider(lw.gdp.ssm_out);
              consider(lw.gdp.ab_w);
              consider(lw.gdp.ssm_alpha);
              consider(lw.gdp.ssm_beta);
            } else {
              consider(lw.mqa.attn_q);
              consider(lw.mqa.attn_k);
              consider(lw.mqa.attn_v);
              consider(lw.mqa.attn_output);
              consider(lw.mqa.idx_q_b);
              consider(lw.mqa.idx_k);
              consider(lw.mqa.idx_proj);
            }
            if (lw.ffn_kind == model::FfnKind::DenseReLU2) {
              consider(lw.dense.ffn_up);
              consider(lw.dense.ffn_down);
            } else if (lw.ffn_kind == model::FfnKind::MoE) {
              consider(lw.moe.gate_inp);
              consider(lw.moe.routed_down);
              consider(lw.moe.routed_up);
              consider(lw.moe.sh_up);
              consider(lw.moe.sh_down);
            }
          }
          if (Rk.mtp.loaded) {
            consider(Rk.mtp.proj);
            consider(Rk.mtp.mqa.attn_q);
            consider(Rk.mtp.mqa.attn_k);
            consider(Rk.mtp.mqa.attn_v);
            consider(Rk.mtp.mqa.attn_output);
            consider(Rk.mtp.mqa.idx_q_b);
            consider(Rk.mtp.mqa.idx_k);
            consider(Rk.mtp.mqa.idx_proj);
            consider(Rk.mtp.moe.gate_inp);
            consider(Rk.mtp.moe.routed_down);
            consider(Rk.mtp.moe.routed_up);
            consider(Rk.mtp.moe.sh_up);
            consider(Rk.mtp.moe.sh_down);
          }
          if (q8_mats.empty()) continue;
          auto align256_m = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
          size_t total_f16_bytes = 0;
          for (DevMatrix* dm : q8_mats) {
            total_f16_bytes = align256_m(total_f16_bytes + static_cast<size_t>(dm->rows) * static_cast<size_t>(dm->cols) * sizeof(__half));
          }
          if (cudaSetDevice(Rk.dev) != cudaSuccess) continue;
          size_t free_b = 0, tot_b = 0;
          if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < total_f16_bytes + (6ULL << 30)) {
            (void)cudaGetLastError();
            continue;
          }
          const size_t graph_r = static_cast<size_t>(std::max(64, cfg.max_requests));
          kern::cublas_alloc_graph_x(Rk.cublas, graph_r * static_cast<size_t>(max_k_mat));
          if (cudaMalloc(&Rk.d_dense_f16_pool, total_f16_bytes) != cudaSuccess || Rk.d_dense_f16_pool == nullptr) {
            (void)cudaGetLastError();
            Rk.d_dense_f16_pool = nullptr;
            Rk.dense_f16_pool_bytes = 0;
            continue;
          }
          Rk.dense_f16_pool_bytes = total_f16_bytes;
          size_t off = 0;
          auto* pool_base = static_cast<uint8_t*>(Rk.d_dense_f16_pool);
          for (DevMatrix* dm : q8_mats) {
            __half* dst = reinterpret_cast<__half*>(pool_base + off);
            kern::launch_m5_deq_q8_0_to_f16(dm->ptr, dst, dm->rows, dm->cols, Rk.stream);
            dm->f16_ptr = dst;
            off = align256_m(off + static_cast<size_t>(dm->rows) * static_cast<size_t>(dm->cols) * sizeof(__half));
          }
          (void)cudaStreamSynchronize(Rk.stream);
        }
      }
    }
    // Evict duplicate OS page-cache pages after pinned host slabs are populated (prevents 192-256 GB host RAM
    // double-residency OOM on offloaded 422B FITQ models!). When 100% VRAM-resident with ample free host RAM,
    // preserve warm OS page cache so subsequent loads finish in seconds instead of re-reading 150 GB from disk.
    if (mf->is_fitq() && mf->fitq()) {
      const auto& ff = *mf->fitq();
      bool want_drop = any_offload;
      if (!want_drop) {
        const auto mi_post = platform::memory_info();
        want_drop = (mi_post.available < (32ULL << 30));
      }
      if (const char* dc = std::getenv("VX_M5_DROP_CACHE"); dc && *dc) {
        want_drop = (std::atoi(dc) != 0);
      }
      if (want_drop) {
        ff.mapped_file().drop_cache(!any_mmap_offload);
      }
      if (any_mmap_offload) {
        ff.mapped_file().advise_random();
      }
    }

    all_resident = !any_offload;
    if (planned_super > 0) {
      int min_super = std::numeric_limits<int>::max();
      for (int r = 0; r < W; ++r) {
        min_super = std::min(min_super, ranks[static_cast<size_t>(r)].super_rows_cap);
      }
      if (min_super > cfg.prefill_chunk && min_super < std::numeric_limits<int>::max()) {
        super_chunk_cap = min_super;
      } else {
        // Another rank OOMed super-chunk allocation: reclaim unused super-chunk buffers from ranks that succeeded.
        uint64_t stream_row_b = 0, row_b = 0;
        compute_super_chunk_row_bytes(stream_row_b, row_b);
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          if (Rk.super_rows_cap <= 0) continue;
          VX_CK(cudaSetDevice(Rk.dev));
          free_dev(reinterpret_cast<void*&>(Rk.d_super_z_i8));
          free_dev(reinterpret_cast<void*&>(Rk.d_super_z_scale));
          free_dev(reinterpret_cast<void*&>(Rk.d_super_z_sum));
          free_dev(reinterpret_cast<void*&>(Rk.d_super_z_in));
          free_dev(reinterpret_cast<void*&>(Rk.d_super_z_out));
          free_dev(reinterpret_cast<void*&>(Rk.d_super_z_xq));
          const size_t base_stream_b = static_cast<size_t>(Rk.buf_rows) * static_cast<size_t>(stream_row_b);
          float* shrunk = nullptr;
          if (cudaMalloc(&shrunk, base_stream_b) == cudaSuccess) {
            free_dev(reinterpret_cast<void*&>(Rk.d_streams));
            Rk.d_streams = shrunk;
          } else {
            (void)cudaGetLastError();
          }
          Rk.super_rows_cap = 0;
        }
      }
    }
    // Clean-Room A9: L2 Persistence pinning hot GDP recurrent state `d_gdp_S` (A100 40 MiB / H100 50 MiB / H200 60 MiB / Blackwell 96 MiB)
    // so MoE weight streaming never evicts recurrent states out of L2 (opt-out: VX_M5_L2_PERSIST=0).
    {
      const char* l2e = std::getenv("VX_M5_L2_PERSIST");
      const bool want_l2 = !(l2e && *l2e && std::atoi(l2e) == 0);
      if (want_l2 && n_gdp > 0) {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          if (!Rk.d_gdp_S) continue;
          VX_CK(cudaSetDevice(Rk.dev));
          cudaDeviceProp prop{};
          if (cudaGetDeviceProperties(&prop, Rk.dev) == cudaSuccess &&
              prop.l2CacheSize >= 40 * 1024 * 1024 && prop.persistingL2CacheMaxSize > 0) {
            const size_t gdp_b = static_cast<size_t>(cfg.max_requests) * static_cast<size_t>(n_gdp) *
                                 static_cast<size_t>(Rk.H_l) * 64ULL * 128ULL * sizeof(float);
            const size_t persist_cap = std::min<size_t>(static_cast<size_t>(prop.persistingL2CacheMaxSize),
                                                        48ULL * 1024ULL * 1024ULL);
            const size_t win_b = std::min<size_t>(std::min<size_t>(gdp_b, persist_cap),
                                                  static_cast<size_t>(prop.accessPolicyMaxWindowSize));
            if (win_b >= 1024ULL * 1024ULL &&
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, win_b) == cudaSuccess) {
              cudaStreamAttrValue attr{};
              attr.accessPolicyWindow.base_ptr = static_cast<void*>(Rk.d_gdp_S);
              attr.accessPolicyWindow.num_bytes = win_b;
              attr.accessPolicyWindow.hitRatio = 1.0f;
              attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
              attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
              if (cudaStreamSetAttribute(Rk.stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                l2_persist_active = true;
              } else {
                (void)cudaGetLastError();
              }
            } else {
              (void)cudaGetLastError();
            }
          }
        }
      }
    }
    {
      overlap_sc_enabled = true;
      if (const char* ov = std::getenv("VX_M5_OVERLAP_SC"); ov && *ov) {
        std::string s(ov);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "0" || s == "off" || s == "false") overlap_sc_enabled = false;
      }
      // Enable hybrid GPU + CPU AVX2 / AVX-512 VNNI FITQ 1.0 MoE offload ONLY when offloading is active in non-deterministic mode!
      // Zero threads and zero pinned host scratch are allocated on 100%-resident GPUs or exact/reproducible modes.
      const char* hyb_env = std::getenv("VX_M5_CPU_HYBRID");
      bool want_hyb = true;
      bool force_hyb = false;
      if (hyb_env && *hyb_env) {
        std::string s(hyb_env);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "0" || s == "off" || s == "false") want_hyb = false;
        else if (s == "1" || s == "on" || s == "true") force_hyb = true;
      }
      if (any_offload && !cfg.exact_mode && !fitq1_force_a16 && !cfg.reproducible &&
          (mf->is_fitq() || (mtp_mf && mtp_mf->is_fitq())) && want_hyb) {
        const auto isa = fitq1_cpu::select_cpu_isa();
        const int n_thr = fitq1_cpu::default_cpu_threads();
        if (force_hyb || (isa != fitq1_cpu::CpuIsa::Scalar && n_thr >= 2)) {
          cpu_pool = std::make_unique<fitq1_cpu::Fitq1CpuPool>(n_thr, isa);
          cpu_hybrid_enabled = true;
          dec1_cpu_frac = (n_thr >= 12) ? 0.84 : (n_thr >= 6 ? 0.65 : 0.40);
          decv_cpu_frac = (n_thr >= 12) ? 0.84 : (n_thr >= 6 ? 0.65 : 0.45);
          pf_cpu_frac = (n_thr >= 16) ? 0.72 : (n_thr >= 8 ? 0.55 : 0.40);
          super_cpu_frac_lo = (n_thr >= 16) ? 0.42 : (n_thr >= 8 ? 0.30 : 0.18);
          super_cpu_frac_hi = (n_thr >= 16) ? 0.14 : (n_thr >= 8 ? 0.10 : 0.06);
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            const int cpu_rows = std::max(Rk.buf_rows, Rk.super_rows_cap);
            VX_CK(cudaSetDevice(Rk.dev));
            const unsigned hflags = cudaHostAllocPortable | (Rk.can_map_host ? cudaHostAllocMapped : 0u);
            VX_CK_ALLOC(cudaHostAlloc(&Rk.h_cpu_z_i8, static_cast<size_t>(cpu_rows) * static_cast<size_t>(D_lat), hflags));
            VX_CK_ALLOC(cudaHostAlloc(&Rk.h_cpu_z_scale, static_cast<size_t>(cpu_rows) * sizeof(float), hflags));
            VX_CK_ALLOC(cudaHostAlloc(&Rk.h_cpu_z_sum, static_cast<size_t>(cpu_rows) * sizeof(int32_t), hflags));
            VX_CK_ALLOC(cudaHostAlloc(&Rk.h_cpu_z_out,
                                      static_cast<size_t>(cpu_rows) * static_cast<size_t>(D_lat) * sizeof(float),
                                      hflags));
            VX_CK_ALLOC(cudaHostAlloc(&Rk.h_cpu_cell_out,
                                      static_cast<size_t>(Rk.det_cells_cap) * static_cast<size_t>(D_lat) * sizeof(float),
                                      hflags));
            if (Rk.can_map_host) {
              void *p_i8 = nullptr, *p_sc = nullptr, *p_su = nullptr, *p_zo = nullptr, *p_co = nullptr;
              if (cudaHostGetDevicePointer(&p_i8, Rk.h_cpu_z_i8, 0) == cudaSuccess &&
                  cudaHostGetDevicePointer(&p_sc, Rk.h_cpu_z_scale, 0) == cudaSuccess &&
                  cudaHostGetDevicePointer(&p_su, Rk.h_cpu_z_sum, 0) == cudaSuccess &&
                  cudaHostGetDevicePointer(&p_zo, Rk.h_cpu_z_out, 0) == cudaSuccess &&
                  cudaHostGetDevicePointer(&p_co, Rk.h_cpu_cell_out, 0) == cudaSuccess) {
                Rk.d_cpu_z_i8_mapped = static_cast<int8_t*>(p_i8);
                Rk.d_cpu_z_scale_mapped = static_cast<float*>(p_sc);
                Rk.d_cpu_z_sum_mapped = static_cast<int32_t*>(p_su);
                Rk.d_cpu_z_out_mapped = static_cast<float*>(p_zo);
                Rk.d_cpu_cell_out_mapped = static_cast<float*>(p_co);
                Rk.mapped_z_handoff_ok = Rk.mapped_handoff_ok;
              } else {
                (void)cudaGetLastError();
              }
            }
          }
        }
      } else if (any_offload && !cfg.exact_mode && !cfg.reproducible && want_hyb) {
        auto is_cpu_pool_type = [](uint32_t t) -> bool {
          return t == static_cast<uint32_t>(GgmlType::MXFP4) || quant::vtq::is_vtq(static_cast<int>(t));
        };
        bool has_cpu_pool_offload = false;
        for (int r = 0; r < W && !has_cpu_pool_offload; ++r) {
          const RankCtx& Rk = ranks[static_cast<size_t>(r)];
          for (int l = 0; l < hp.n_layer; ++l) {
            const auto& lw = Rk.layers[static_cast<size_t>(l)];
            if (lw.ffn_kind == model::FfnKind::MoE && lw.moe.n_res < lw.moe.E_l &&
                is_cpu_pool_type(lw.moe.host_ftype_up ? lw.moe.host_ftype_up : lw.moe.ftype_up) &&
                is_cpu_pool_type(lw.moe.ftype_down)) {
              has_cpu_pool_offload = true;
              break;
            }
          }
        }
        if (has_cpu_pool_offload) {
          const auto isa = fitq1_cpu::select_cpu_isa();
          const int n_thr = fitq1_cpu::default_cpu_threads(/*include_e_cores=*/true);
          if (force_hyb || (isa != fitq1_cpu::CpuIsa::Scalar && n_thr >= 2)) {
            mxfp4_cpu_pool = std::make_unique<mxfp4_cpu::Mxfp4CpuPool>(n_thr, isa);
            mxfp4_cpu_hybrid_enabled = true;
            if (dec_cpu_frac_override >= 0.0) {
              dec1_cpu_frac = dec_cpu_frac_override;
              decv_cpu_frac = dec_cpu_frac_override;
              dec16_cpu_frac = dec_cpu_frac_override;
            } else if (pack5j_asym_t2q2 || pack5j_nm_down) {
              // Shared-DDR5 ZeroSkip Amplification: CPU NM1 reads only ~0.59x DDR5 bytes vs 1.0x PCIe H2D!
              dec1_cpu_frac = (n_thr >= 16) ? 1.00 : (n_thr >= 12 ? 0.85 : 0.55);
              decv_cpu_frac = (n_thr >= 16) ? 1.00 : (n_thr >= 12 ? 0.65 : 0.40);
              dec16_cpu_frac = (n_thr >= 48) ? 0.75 : (n_thr >= 16 ? 0.55 : 0.35);
            } else {
              dec1_cpu_frac = (n_thr >= 48) ? 0.72 : (n_thr >= 20 ? 0.65 : (n_thr >= 12 ? 0.50 : 0.35));
              decv_cpu_frac = (n_thr >= 48) ? 0.62 : (n_thr >= 20 ? 0.55 : (n_thr >= 12 ? 0.40 : 0.25));
              dec16_cpu_frac = (n_thr >= 48) ? 0.55 : (n_thr >= 20 ? 0.40 : 0.25);
            }
            {
              const char* lke = std::getenv("VX_M5_SHARED_DDR5_LOCK");
              const bool want_lk = !(lke && *lke && std::atoi(lke) == 0);
              shared_ddr5_lock = want_lk && (dec_cpu_frac_override < 0.0) &&
                                 (pack5j_nm_down || pack5j_asym_t2q2) && (n_thr >= 16);
            }
            for (int r = 0; r < W; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              const unsigned hflags = cudaHostAllocPortable | (Rk.can_map_host ? cudaHostAllocMapped : 0u);
              const int cpu_rows = (r == 0) ? std::max(Rk.buf_rows, Rk.super_rows_cap) : Rk.buf_rows;
              VX_CK_ALLOC(cudaHostAlloc(&Rk.h_cpu_z_in,
                                        static_cast<size_t>(cpu_rows) * static_cast<size_t>(D_lat) * sizeof(float),
                                        cudaHostAllocPortable));
              VX_CK_ALLOC(cudaHostAlloc(&Rk.h_cpu_z_out,
                                        static_cast<size_t>(cpu_rows) * static_cast<size_t>(D_lat) * sizeof(float),
                                        hflags));
              if (Rk.can_map_host) {
                void* p_zo = nullptr;
                if (cudaHostGetDevicePointer(&p_zo, Rk.h_cpu_z_out, 0) == cudaSuccess) {
                  Rk.d_cpu_z_out_mapped = static_cast<float*>(p_zo);
                } else {
                  (void)cudaGetLastError();
                }
              }
            }
          }
        }
      }
    }
    bool any_wddm = false;
#ifdef _WIN32
    for (int r = 0; r < W; ++r) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) == cudaSuccess && prop.tccDriver == 0) {
        any_wddm = true;
      }
    }
#endif
    const char* graph_env = std::getenv("VX_M5_GRAPH");
    const bool graph_want = !(graph_env && *graph_env && std::atoi(graph_env) == 0);
    const bool graph_force = (graph_env && *graph_env && std::atoi(graph_env) > 0);
    graphs_enabled = graph_want && all_resident && !trace_on && !prof_on && !cfg.exact_mode && (W == 1 || ll8_enabled);
    if (mf->is_fitq() && !cfg.exact_mode && !det_mode()) {
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        fitq1::prewarm_splitk_scratch(Rk.stream);
      }
    }
    bool mtp_all_res = (mtp_mf != nullptr);
    for (int r = 0; r < W && mtp_all_res; ++r) {
      const auto& mm = ranks[static_cast<size_t>(r)].mtp.moe;
      if (mm.n_res < mm.E_l) mtp_all_res = false;
    }
    // On Windows WDDM when offloading (!all_resident), CUDA Graph instantiation for the 1-layer MTP
    // sidecar triggers WDDM VRAM paging and graph<->eager context stalls (+5s cold TTFT, ~2x slower cold
    // decode); keep eager MTP by default on WDDM offload unless explicitly forced via VX_M5_GRAPH=1.
    const bool mtp_graph_ok = (!any_wddm || all_resident || graph_force);
    mtp_graphs_enabled = graph_want && mtp_graph_ok && mtp_all_res && !trace_on && !prof_on && !cfg.exact_mode &&
                         (W == 1 || ll8_enabled);
    if (prof_on) {
      VX_CK(cudaSetDevice(ranks[0].dev));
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
    info.super_chunk_cap = super_chunk_cap;
    info.world_size = W;
    info.has_mtp = (mtp_mf != nullptr);
    info.draft_lm_enabled = draft_lm_enabled;
    info.num_experts = E;
    info.experts_per_tok = K_top;
    info.mtp_depth = info.has_mtp ? std::min(cfg.draft_depth, hp.mtp_depth > 0 ? hp.mtp_depth : 3) : 0;
    info.drafter_path = resolved_mtp;
    info.offloading = any_offload;
    info.tp_ep = (W > 1);
    info.p2p_nvlink = p2p_nvlink;
    info.expert_residency = total_exp_bytes_all > 0
                                ? static_cast<double>(total_res_bytes_all) / static_cast<double>(total_exp_bytes_all)
                                : 1.0;
    info.kv_mode = cfg.kv_mode;
    const uint64_t idx_elem_b = kv_is_f32 ? 4ULL : 2ULL;
    const uint64_t per_tok_kv_b =
        kv_k_span_bytes(cfg.kv_mode, 256ULL) + kv_v_span_bytes(cfg.kv_mode, 256ULL) +
        kv_k_scale_span_bytes(cfg.kv_mode, 256ULL) + kv_v_scale_span_bytes(cfg.kv_mode, 256ULL) +
        128ULL * idx_elem_b;
    const uint64_t per_tok_mtp_kv_b =
        kv_k_span_bytes(mtp_kv_mode, 256ULL) + kv_v_span_bytes(mtp_kv_mode, 256ULL) +
        kv_k_scale_span_bytes(mtp_kv_mode, 256ULL) + kv_v_scale_span_bytes(mtp_kv_mode, 256ULL) +
        128ULL * idx_elem_b;
    info.kv_bytes_per_token = static_cast<uint64_t>(n_mqa) * per_tok_kv_b +
                              (info.has_mtp ? per_tok_mtp_kv_b : 0ULL);
    info.snapshot_bytes = static_cast<uint64_t>(n_gdp) *
                          (static_cast<uint64_t>(H_gdp) * 64ULL * 128ULL + 3ULL * static_cast<uint64_t>(H_gdp) * 704ULL) *
                          sizeof(float);

    std::string devs_s;
    for (int i = 0; i < W; ++i) {
      if (i) devs_s += ",";
      devs_s += std::to_string(cfg.devices[static_cast<size_t>(i)]);
    }
    info.load_report = std::format(
        "mistral5: loaded {} layers ({} GDP + {} MQA/DSA, {} MoE + {} Dense + {} None) on {} GPU(s) [{}] "
        "(p2p={}, ll8={}, graph={}, kv={}, exact={}, experts={:.1f}% VRAM [{:.2f}/{:.2f} GB]{}{}, mtp={}) in {:.2f} s\n",
        hp.n_layer, n_gdp, n_mqa, n_moe, hp.n_dense_ffn_layer, hp.n_mixer_only_layer,
        W, devs_s, p2p_nvlink ? "nvlink" : (p2p_all ? "pcie" : (W > 1 ? "host" : "single")),
        ll8_enabled ? (ll8_is_host ? (ll8_use_f16 ? "host-ll128-f16" : "host")
                                   : (p2p_nvlink ? (ll8_use_f16 ? "nvlink-f16" : "nvlink")
                                                 : (ll8_use_f16 ? "p2p-f16" : "p2p")))
                    : "off",
        graphs_enabled ? "on" : (mtp_graphs_enabled ? "mtp" : "off"),
        kv_mode_name(cfg.kv_mode), cfg.exact_mode ? "on" : "off",
        100.0 * info.expert_residency,
        static_cast<double>(total_res_bytes_all) / 1e9,
        static_cast<double>(total_exp_bytes_all) / 1e9,
        cpu_hybrid_enabled
            ? std::format(", cpu_hybrid={}x{}", cpu_pool->num_threads(), fitq1_cpu::cpu_isa_name(cpu_pool->isa()))
            : (mxfp4_cpu_hybrid_enabled
                   ? std::format(", cpu_moe={}x{}{}", mxfp4_cpu_pool->num_threads(),
                                 mxfp4_cpu_pool->detail_isa_name(),
                                 pack5j_asym_t2q2
                                     ? std::format("+asym_{}_q2({}%)+nm(tau={:.3g},k={}%)",
                                                   pack5j_asym_up_type == static_cast<int>(GgmlType::VTQ_T2P5) ? "t2p5" : "t2",
                                                   pack5j_up_res_pct, pack5j_dn_tau, pack5j_dn_topk_pct)
                                     : (pack5j_nm_down
                                            ? std::format("+nm_zeroskip(tau={:.3g},k={}%)",
                                                          pack5j_dn_tau, pack5j_dn_topk_pct)
                                            : std::string()))
                   : std::string()),
        super_chunk_cap > 0 ? std::format(", super_chunk={}", super_chunk_cap) : std::string(),
        info.has_mtp
            ? (draft_lm_enabled
                   ? (draft_lm_dyn_v > 0
                          ? std::format("depth={},q4lm={}+{}", info.mtp_depth, draft_lm_total_v, draft_lm_dyn_v)
                          : std::format("depth={},q4lm={}", info.mtp_depth, draft_lm_total_v))
                   : std::format("depth={}", info.mtp_depth))
            : std::string("off"),
        st.load_s);
    if (!rk_routes.empty()) {
      const auto cs = vx::arch::summarize_cluster_routes(std::move(rk_routes));
      const char* link_lbl = p2p_nvlink ? "NvLinkP2P" : (p2p_all ? "PcieP2P(opt-in)" : (W > 1 ? "MappedHostZeroSync" : "single-GPU"));
      info.load_report += cs.format_report(W > 1 ? (use_asym_ep ? "asym_tp_ep" : "tp_ep") : "single", link_lbl);
    }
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
    if (pack5j_sparsity_prof && mxfp4_cpu_pool) {
      const auto sp = mxfp4_cpu_pool->sparsity_stats();
      if (sp.total_neurons > 0) {
        const double inv = 100.0 / static_cast<double>(sp.total_neurons);
        std::fprintf(stderr,
                     "[m5-sparsity] total_neurons=%llu exact_zero=%.2f%% dn_skipped=%.2f%% up_q2_refined=%.2f%%\n",
                     static_cast<unsigned long long>(sp.total_neurons),
                     static_cast<double>(sp.exact_zero_neurons) * inv,
                     static_cast<double>(sp.skipped_dn_neurons) * inv,
                     static_cast<double>(sp.refined_up_neurons) * inv);
      }
    }
    cpu_pool.reset();
    mxfp4_cpu_pool.reset();
    invalidate_graph_cache();
    if (prof_e0 || prof_e1) {
      if (!ranks.empty() && ranks[0].dev_initialized) {
        (void)cudaSetDevice(ranks[0].dev);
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
    for (auto& Rk : ranks) destroy_rank(Rk);
    if (h_ll8_ring) {
      cudaFreeHost(h_ll8_ring);
      h_ll8_ring = nullptr;
    }
    if (h_emb_pinned) {
      cudaFreeHost(h_emb_pinned);
      h_emb_pinned = nullptr;
    }
    if (h_warmup_emb_pinned) {
      cudaFreeHost(h_warmup_emb_pinned);
      h_warmup_emb_pinned = nullptr;
    }
    if (h_warmup_meta_pinned) {
      cudaFreeHost(h_warmup_meta_pinned);
      h_warmup_meta_pinned = nullptr;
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
      free_dev(reinterpret_cast<void*&>(m.d_fitq1_all_up));
      free_dev(reinterpret_cast<void*&>(m.d_fitq1_all_dn));
      free_dev(reinterpret_cast<void*&>(m.d_exp_ff_loc));
      free_dev(reinterpret_cast<void*&>(m.d_up_off_loc));
      free_dev(reinterpret_cast<void*&>(m.d_dn_off_loc));
      free_dev(reinterpret_cast<void*&>(m.d_up_slab));
      free_dev(reinterpret_cast<void*&>(m.d_down_slab));
      if (m.h_up_slab) {
        if (m.h_owned) {
#if defined(__linux__)
          if (m.h_mmap_reg) {
            if (m.h_pinned) (void)cudaHostUnregister(m.h_up_slab);
            if (m.h_up_alloc_bytes > 0) munmap(m.h_up_slab, m.h_up_alloc_bytes);
          } else
#endif
          if (m.h_pinned) cudaFreeHost(m.h_up_slab);
          else platform::free_aligned_bytes(m.h_up_slab);
        }
        m.h_up_slab = nullptr;
      }
      if (m.h_down_slab) {
        if (m.h_owned) {
#if defined(__linux__)
          if (m.h_mmap_reg) {
            if (m.h_pinned) (void)cudaHostUnregister(m.h_down_slab);
            if (m.h_down_alloc_bytes > 0) munmap(m.h_down_slab, m.h_down_alloc_bytes);
          } else
#endif
          if (m.h_pinned) cudaFreeHost(m.h_down_slab);
          else platform::free_aligned_bytes(m.h_down_slab);
        }
        m.h_down_slab = nullptr;
      }
      if (m.h_up_res_slab) {
#if defined(__linux__)
        if (m.h_up_res_mmap) {
          if (m.h_up_res_alloc_bytes > 0) munmap(m.h_up_res_slab, m.h_up_res_alloc_bytes);
        } else
#endif
        platform::free_aligned_bytes(m.h_up_res_slab);
        m.h_up_res_slab = nullptr;
      }
      m.h_up_alloc_bytes = 0;
      m.h_down_alloc_bytes = 0;
      m.h_up_res_alloc_bytes = 0;
      m.h_pinned = false;
      m.h_owned = false;
      m.h_mmap_reg = false;
      m.h_up_res_mmap = false;
      m.h_dn_is_nm = false;
      m.h_dn_norms.clear();
      m.h_dn_norm_off.clear();
      m.h_off_up_res.clear();
      m.h_up_bytes.clear();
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
    free_dev(reinterpret_cast<void*&>(Rk.draft_lm.d_q4));
    free_dev(reinterpret_cast<void*&>(Rk.draft_lm.d_sblk));
    free_dev(reinterpret_cast<void*&>(Rk.draft_lm.d_ids));
    if (Rk.draft_lm.h_sync_ids) {
      cudaFreeHost(Rk.draft_lm.h_sync_ids);
      Rk.draft_lm.h_sync_ids = nullptr;
    }
    Rk.draft_lm.V_draft = 0;
    Rk.draft_lm.V_base = 0;
    Rk.draft_lm.V_dyn_cap = 0;
    Rk.draft_lm.owner_slot = -1;
    Rk.draft_lm.owner_synced_len = 0;
    Rk.draft_lm.in_base.clear();
    Rk.draft_lm.slot_dyn.clear();
    Rk.draft_lm.slot_dyn_dirty.clear();
    free_dev(reinterpret_cast<void*&>(Rk.mtp.norm_e));
    free_dev(reinterpret_cast<void*&>(Rk.mtp.norm_h));
    free_dev_mat(Rk.mtp.proj);
    free_mqa(Rk.mtp.mqa);
    free_moe(Rk.mtp.moe);
    free_dev(reinterpret_cast<void*&>(Rk.mtp.final_norm));
    Rk.mtp.loaded = false;

    if (l2_persist_active && Rk.stream) {
      cudaStreamAttrValue attr{};
      attr.accessPolicyWindow.num_bytes = 0;
      (void)cudaStreamSetAttribute(Rk.stream, cudaStreamAttributeAccessPolicyWindow, &attr);
      (void)cudaCtxResetPersistingL2Cache();
      (void)cudaGetLastError();
    }
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_S));
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_conv));
    if (Rk.kv_in_ram) {
      auto free_host = [](void*& hp, void*& dp) {
        if (hp) { cudaFreeHost(hp); hp = nullptr; }
        dp = nullptr;
      };
      free_host(Rk.h_kv_k_ram, Rk.d_kv_k);
      free_host(Rk.h_kv_v_ram, Rk.d_kv_v);
      free_host(Rk.h_kv_k_scale_ram, Rk.d_kv_k_scale);
      free_host(Rk.h_kv_v_scale_ram, Rk.d_kv_v_scale);
      free_host(Rk.h_idx_k_ram, Rk.d_idx_k);
      free_host(Rk.h_mtp_kv_k_ram, Rk.d_mtp_kv_k);
      free_host(Rk.h_mtp_kv_v_ram, Rk.d_mtp_kv_v);
      free_host(Rk.h_mtp_kv_k_scale_ram, Rk.d_mtp_kv_k_scale);
      free_host(Rk.h_mtp_kv_v_scale_ram, Rk.d_mtp_kv_v_scale);
      free_host(Rk.h_mtp_idx_k_ram, Rk.d_mtp_idx_k);
      Rk.kv_in_ram = false;
    } else {
      free_dev(Rk.d_kv_k);
      free_dev(Rk.d_kv_v);
      free_dev(Rk.d_kv_k_scale);
      free_dev(Rk.d_kv_v_scale);
      free_dev(Rk.d_idx_k);
      free_dev(Rk.d_mtp_kv_k);
      free_dev(Rk.d_mtp_kv_v);
      free_dev(Rk.d_mtp_kv_k_scale);
      free_dev(Rk.d_mtp_kv_v_scale);
      free_dev(Rk.d_mtp_idx_k);
    }
    free_dev(reinterpret_cast<void*&>(Rk.d_slot_h_final));
    free_dev(reinterpret_cast<void*&>(Rk.d_slot_h_mtp));
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_ver_replay));
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_qkv_ver));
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
    Rk.dsa_scores_rows_cap = 0;
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_topk));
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
    free_dev(Rk.d_dense_f16_pool);
    Rk.dense_f16_pool_bytes = 0;
    free_dev(reinterpret_cast<void*&>(Rk.d_ar_peer_f16));
    for (int p = 0; p < 2; ++p) {
      free_dev(reinterpret_cast<void*&>(Rk.d_ar_f16[p]));
      if (Rk.h_ar_f16[p]) { cudaFreeHost(Rk.h_ar_f16[p]); Rk.h_ar_f16[p] = nullptr; }
      for (int o = 0; o < kMaxWorld; ++o) Rk.d_host_ar_f16_peer[p][o] = nullptr;
      free_dev(reinterpret_cast<void*&>(Rk.d_ar_f32[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_stage_up[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_stage_down[p]));
      if (Rk.h_stage_up[p]) { cudaFreeHost(Rk.h_stage_up[p]); Rk.h_stage_up[p] = nullptr; }
      if (Rk.h_stage_down[p]) { cudaFreeHost(Rk.h_stage_down[p]); Rk.h_stage_down[p] = nullptr; }
    }
    free_dev(reinterpret_cast<void*&>(Rk.d_stage_down_tr));
    for (int ms = 0; ms < RankCtx::kMetaSlots; ++ms) {
      if (Rk.h_fitq1_act_up[ms]) { cudaFreeHost(Rk.h_fitq1_act_up[ms]); Rk.h_fitq1_act_up[ms] = nullptr; }
      if (Rk.h_fitq1_act_dn[ms]) { cudaFreeHost(Rk.h_fitq1_act_dn[ms]); Rk.h_fitq1_act_dn[ms] = nullptr; }
      if (Rk.h_exp_ptrs_up[ms]) { cudaFreeHost(Rk.h_exp_ptrs_up[ms]); Rk.h_exp_ptrs_up[ms] = nullptr; }
      if (Rk.h_exp_ptrs_down[ms]) { cudaFreeHost(Rk.h_exp_ptrs_down[ms]); Rk.h_exp_ptrs_down[ms] = nullptr; }
      if (Rk.h_exp_ff_active[ms]) { cudaFreeHost(Rk.h_exp_ff_active[ms]); Rk.h_exp_ff_active[ms] = nullptr; }
      if (Rk.h_exp_starts[ms]) { cudaFreeHost(Rk.h_exp_starts[ms]); Rk.h_exp_starts[ms] = nullptr; }
      if (Rk.h_exp_cell_row[ms]) { cudaFreeHost(Rk.h_exp_cell_row[ms]); Rk.h_exp_cell_row[ms] = nullptr; }
      if (Rk.h_exp_cell_w[ms]) { cudaFreeHost(Rk.h_exp_cell_w[ms]); Rk.h_exp_cell_w[ms] = nullptr; }
      if (Rk.meta_h2d_done[ms]) { cudaEventDestroy(Rk.meta_h2d_done[ms]); Rk.meta_h2d_done[ms] = nullptr; }
      Rk.meta_h2d_inflight[ms] = false;
    }
    for (auto& kv : Rk.d_fitq1_signs) {
      free_dev(reinterpret_cast<void*&>(kv.second));
    }
    Rk.d_fitq1_signs.clear();
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.x_i8));
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.x_scale));
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.x_sum));
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.x_rot_f32));
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.y_tmp));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_act_up));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_act_dn));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_z_i8));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_z_scale));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_z_sum));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_exp_i8));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_exp_scale));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_exp_sum));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_cell_tmp));
    free_dev(reinterpret_cast<void*&>(Rk.d_super_z_i8));
    free_dev(reinterpret_cast<void*&>(Rk.d_super_z_scale));
    free_dev(reinterpret_cast<void*&>(Rk.d_super_z_sum));
    free_dev(reinterpret_cast<void*&>(Rk.d_super_z_in));
    free_dev(reinterpret_cast<void*&>(Rk.d_super_z_out));
    free_dev(reinterpret_cast<void*&>(Rk.d_super_z_xq));
    Rk.super_rows_cap = 0;
    free_dev(Rk.d_q8_x);
    free_dev(reinterpret_cast<void*&>(Rk.d_wy_ws));
    Rk.wy_ws_floats = 0;
    free_dev(reinterpret_cast<void*&>(Rk.d_z_xq));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_rot_f32));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_h));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_hq));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_h_rot));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_out));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_all_cell_row));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_order));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_ptrs_up));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_ptrs_down));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_starts));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_row));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_w));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_counts));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_ff_active));
    if (Rk.owns_ll8_ring) free_dev(reinterpret_cast<void*&>(Rk.d_ll8_ring));
    else Rk.d_ll8_ring = nullptr;
    Rk.owns_ll8_ring = false;
    free_dev(reinterpret_cast<void*&>(Rk.d_ll8_epoch));
    free_dev(reinterpret_cast<void*&>(Rk.d_row_bars));
    free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_val));
    free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_idx));
    free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_se));
    free_dev(reinterpret_cast<void*&>(Rk.d_slot_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_pos_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_chain_slots));
    free_dev(reinterpret_cast<void*&>(Rk.d_chain_offs));
    free_dev(reinterpret_cast<void*&>(Rk.d_chain_lens));
    free_dev(reinterpret_cast<void*&>(Rk.d_logits));
    free_dev(reinterpret_cast<void*&>(Rk.d_argmax_val));
    free_dev(reinterpret_cast<void*&>(Rk.d_argmax_idx));
    free_dev(reinterpret_cast<void*&>(Rk.d_argmax_se));
    free_dev(reinterpret_cast<void*&>(Rk.d_mask_words));
    free_dev(reinterpret_cast<void*&>(Rk.d_pen_desc));
    free_dev(reinterpret_cast<void*&>(Rk.d_topk_vals));
    free_dev(reinterpret_cast<void*&>(Rk.d_topk_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_topk_cnt));
    free_dev(reinterpret_cast<void*&>(Rk.d_temp_probe_tok));
    free_dev(reinterpret_cast<void*&>(Rk.d_temp_max));
    free_dev(reinterpret_cast<void*&>(Rk.d_temp_se));
    free_dev(reinterpret_cast<void*&>(Rk.d_temp_pval));
    free_dev(reinterpret_cast<void*&>(Rk.d_trace7));

    if (Rk.h_top_ids) { cudaFreeHost(Rk.h_top_ids); Rk.h_top_ids = nullptr; }
    if (Rk.h_top_w) { cudaFreeHost(Rk.h_top_w); Rk.h_top_w = nullptr; }
    if (Rk.h_ar_buf) { cudaFreeHost(Rk.h_ar_buf); Rk.h_ar_buf = nullptr; }
    if (Rk.h_argmax_val) { cudaFreeHost(Rk.h_argmax_val); Rk.h_argmax_val = nullptr; }
    if (Rk.h_argmax_idx) { cudaFreeHost(Rk.h_argmax_idx); Rk.h_argmax_idx = nullptr; }
    if (Rk.h_argmax_se) { cudaFreeHost(Rk.h_argmax_se); Rk.h_argmax_se = nullptr; }
    if (Rk.h_topk_vals) { cudaFreeHost(Rk.h_topk_vals); Rk.h_topk_vals = nullptr; }
    if (Rk.h_topk_ids) { cudaFreeHost(Rk.h_topk_ids); Rk.h_topk_ids = nullptr; }
    if (Rk.h_topk_cnt) { cudaFreeHost(Rk.h_topk_cnt); Rk.h_topk_cnt = nullptr; }
    if (Rk.h_temp_probe_tok) { cudaFreeHost(Rk.h_temp_probe_tok); Rk.h_temp_probe_tok = nullptr; }
    if (Rk.h_temp_max) { cudaFreeHost(Rk.h_temp_max); Rk.h_temp_max = nullptr; }
    if (Rk.h_temp_se) { cudaFreeHost(Rk.h_temp_se); Rk.h_temp_se = nullptr; }
    if (Rk.h_temp_pval) { cudaFreeHost(Rk.h_temp_pval); Rk.h_temp_pval = nullptr; }
    if (Rk.h_logits_row_pinned) { cudaFreeHost(Rk.h_logits_row_pinned); Rk.h_logits_row_pinned = nullptr; }
    if (Rk.h_cpu_z_i8) { cudaFreeHost(Rk.h_cpu_z_i8); Rk.h_cpu_z_i8 = nullptr; }
    if (Rk.h_cpu_z_scale) { cudaFreeHost(Rk.h_cpu_z_scale); Rk.h_cpu_z_scale = nullptr; }
    if (Rk.h_cpu_z_sum) { cudaFreeHost(Rk.h_cpu_z_sum); Rk.h_cpu_z_sum = nullptr; }
    if (Rk.h_cpu_z_in) { cudaFreeHost(Rk.h_cpu_z_in); Rk.h_cpu_z_in = nullptr; }
    if (Rk.h_cpu_z_out) { cudaFreeHost(Rk.h_cpu_z_out); Rk.h_cpu_z_out = nullptr; }
    if (Rk.h_cpu_cell_out) { cudaFreeHost(Rk.h_cpu_cell_out); Rk.h_cpu_cell_out = nullptr; }
    if (Rk.h_router_flag) { cudaFreeHost(Rk.h_router_flag); Rk.h_router_flag = nullptr; }
    if (Rk.h_z_flag) { cudaFreeHost(Rk.h_z_flag); Rk.h_z_flag = nullptr; }
    free_dev(reinterpret_cast<void*&>(Rk.d_router_seq));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_seq));
    Rk.d_top_ids_mapped = nullptr;
    Rk.d_top_w_mapped = nullptr;
    Rk.d_router_flag = nullptr;
    Rk.d_z_flag = nullptr;
    Rk.d_cpu_z_i8_mapped = nullptr;
    Rk.d_cpu_z_scale_mapped = nullptr;
    Rk.d_cpu_z_sum_mapped = nullptr;
    Rk.d_cpu_z_out_mapped = nullptr;
    Rk.d_cpu_cell_out_mapped = nullptr;
    Rk.can_map_host = false;
    Rk.mapped_handoff_ok = false;
    Rk.mapped_z_handoff_ok = false;
    Rk.z_d2h_pending = false;
    for (int os = 0; os < RankCtx::kOrderedMetaSlots; ++os) {
      if (Rk.h_exp_all_cell_row[os]) { cudaFreeHost(Rk.h_exp_all_cell_row[os]); Rk.h_exp_all_cell_row[os] = nullptr; }
      if (Rk.h_exp_cell_order[os]) { cudaFreeHost(Rk.h_exp_cell_order[os]); Rk.h_exp_cell_order[os] = nullptr; }
    }
    for (int p = 0; p < 2; ++p) {
      if (Rk.ar_ready[p]) { cudaEventDestroy(Rk.ar_ready[p]); Rk.ar_ready[p] = nullptr; }
      if (Rk.ar_done[p]) { cudaEventDestroy(Rk.ar_done[p]); Rk.ar_done[p] = nullptr; }
      if (Rk.ar_f16_conv[p]) { cudaEventDestroy(Rk.ar_f16_conv[p]); Rk.ar_f16_conv[p] = nullptr; }
      for (int c = 0; c < RankCtx::kArDmaChunks; ++c) {
        if (Rk.ar_ch_d2h[p][c]) { cudaEventDestroy(Rk.ar_ch_d2h[p][c]); Rk.ar_ch_d2h[p][c] = nullptr; }
      }
      if (Rk.copy_done[p]) { cudaEventDestroy(Rk.copy_done[p]); Rk.copy_done[p] = nullptr; }
      if (Rk.stage_free[p]) { cudaEventDestroy(Rk.stage_free[p]); Rk.stage_free[p] = nullptr; }
    }
    if (Rk.emb_done) { cudaEventDestroy(Rk.emb_done); Rk.emb_done = nullptr; }
    if (Rk.warmup_h2d_done) { cudaEventDestroy(Rk.warmup_h2d_done); Rk.warmup_h2d_done = nullptr; }
    if (Rk.router_done) { cudaEventDestroy(Rk.router_done); Rk.router_done = nullptr; }
    if (Rk.z_rot_done) { cudaEventDestroy(Rk.z_rot_done); Rk.z_rot_done = nullptr; }
    if (Rk.z_d2h_done) { cudaEventDestroy(Rk.z_d2h_done); Rk.z_d2h_done = nullptr; }
    if (Rk.cpu_z_h2d_done) { cudaEventDestroy(Rk.cpu_z_h2d_done); Rk.cpu_z_h2d_done = nullptr; }
    if (Rk.lru_compute_done) { cudaEventDestroy(Rk.lru_compute_done); Rk.lru_compute_done = nullptr; }
    if (Rk.moe_t0) { cudaEventDestroy(Rk.moe_t0); Rk.moe_t0 = nullptr; }
    if (Rk.moe_t1) { cudaEventDestroy(Rk.moe_t1); Rk.moe_t1 = nullptr; }
    if (Rk.stream) { cudaStreamDestroy(Rk.stream); Rk.stream = nullptr; }
    if (Rk.copy_stream) { cudaStreamDestroy(Rk.copy_stream); Rk.copy_stream = nullptr; }
    Rk.dev_initialized = false;
    (void)cudaGetLastError();
  }

  const uint32_t* get_or_upload_fitq1_signs(const fitq::FitqFile& ff, RankCtx& Rk, const std::string& sign_name) {
    if (sign_name.empty()) return nullptr;
    auto it = Rk.d_fitq1_signs.find(sign_name);
    if (it != Rk.d_fitq1_signs.end()) return it->second;
    const auto& srec = ff.require(sign_name);
    if (srec.kind != fitq::StorageKind::Signs || !srec.has_bits) {
      fail("mistral5 fitq1: sign record '{}' is not a valid signs tensor", sign_name);
    }
    uint32_t* d = nullptr;
    const size_t nb = static_cast<size_t>(srec.bits.nbytes);
    VX_CK_ALLOC(cudaMalloc(&d, nb));
    try {
      VX_CK(cudaMemcpy(d, ff.part_data(srec.bits), nb, cudaMemcpyHostToDevice));
    } catch (...) {
      free_dev(reinterpret_cast<void*&>(d));
      throw;
    }
    Rk.d_fitq1_signs.emplace(sign_name, d);
    return d;
  }

  DevMatrix upload_f32_host_mat(const float* data, int nr, int nc, bool to_f16) {
    DevMatrix m;
    m.rows = nr;
    m.cols = nc;
    const size_t n_elem = static_cast<size_t>(nr) * static_cast<size_t>(nc);
    if (to_f16) {
      std::vector<uint16_t> h16(n_elem);
      for (size_t i = 0; i < n_elem; ++i) h16[i] = host_f32_to_f16(data[i]);
      m.type = static_cast<uint32_t>(GgmlType::F16);
      m.bytes = n_elem * sizeof(uint16_t);
      VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
      try {
        VX_CK(cudaMemcpy(m.ptr, h16.data(), m.bytes, cudaMemcpyHostToDevice));
      } catch (...) {
        free_dev_mat(m);
        throw;
      }
    } else {
      m.type = static_cast<uint32_t>(GgmlType::F32);
      m.bytes = n_elem * sizeof(float);
      VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
      try {
        VX_CK(cudaMemcpy(m.ptr, data, m.bytes, cudaMemcpyHostToDevice));
      } catch (...) {
        free_dev_mat(m);
        throw;
      }
    }
    return m;
  }

  DevMatrix upload_fitq1_row_slice(const fitq::FitqFile& ff, RankCtx& Rk, const std::string& name,
                                   int r0, int nr, int cols, const char* what,
                                   bool convert_f32_to_f16 = false) {
    const auto& rec = ff.require(name);
    if (rec.shape.size() != 2 || rec.shape[0] < static_cast<int64_t>(r0 + nr) ||
        rec.shape[1] != static_cast<int64_t>(cols)) {
      fail("mistral5 fitq1: tensor '{}' ({}) shape invalid for rows [{}..{}) x cols {}",
           name, what, r0, r0 + nr, cols);
    }
    if ((cols & 3) != 0) {
      fail("mistral5 fitq1: tensor '{}' ({}) cols={} must be divisible by 4", name, what, cols);
    }

    if (rec.kind == fitq::StorageKind::Exact) {
      if (rec.dtype == fitq::ExactDtype::F16 || rec.dtype == fitq::ExactDtype::BF16 ||
          rec.dtype == fitq::ExactDtype::F32) {
        const size_t eb = fitq::exact_dtype_bytes(rec.dtype);
        const uint8_t* src = ff.part_data(rec.data) + static_cast<size_t>(r0) * static_cast<size_t>(cols) * eb;
        if (convert_f32_to_f16 && rec.dtype == fitq::ExactDtype::F32) {
          return upload_f32_host_mat(reinterpret_cast<const float*>(src), nr, cols, true);
        }
        DevMatrix m;
        m.rows = nr;
        m.cols = cols;
        m.type = (rec.dtype == fitq::ExactDtype::F16)
                     ? static_cast<uint32_t>(GgmlType::F16)
                     : ((rec.dtype == fitq::ExactDtype::BF16) ? static_cast<uint32_t>(GgmlType::BF16)
                                                              : static_cast<uint32_t>(GgmlType::F32));
        m.bytes = static_cast<size_t>(nr) * static_cast<size_t>(cols) * eb;
        VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
        try {
          VX_CK(cudaMemcpy(m.ptr, src, m.bytes, cudaMemcpyHostToDevice));
        } catch (...) {
          free_dev_mat(m);
          throw;
        }
        return m;
      }
      std::vector<float> full;
      fitq::decode_exact_f32(ff, rec, full);
      return upload_f32_host_mat(full.data() + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                                 nr, cols, convert_f32_to_f16);
    }

    if (rec.kind != fitq::StorageKind::Packed && rec.kind != fitq::StorageKind::Plain8) {
      fail("mistral5 fitq1: unsupported linear storage kind '{}' for '{}' ({})",
           fitq::storage_kind_name(rec.kind), name, what);
    }

    const bool is_packed = (rec.kind == fitq::StorageKind::Packed);
    const bool aligned = (r0 % rec.rot_out == 0) && (nr % rec.rot_out == 0) &&
                         (rec.rot_in <= 4096) && (rec.rot_out <= 4096) &&
                         (!is_packed || (((r0 & 15) == 0) && ((nr & 15) == 0) && ((cols & 15) == 0)));
    if (aligned) {
      DevMatrix m;
      m.rows = nr;
      m.cols = cols;
      m.fitq1_kind = is_packed ? 1 : 2;
      m.fitq1_rot_in = rec.rot_in;
      m.fitq1_rot_out = rec.rot_out;
      if (rec.rot_in > 1) {
        m.fitq1_sign_in = get_or_upload_fitq1_signs(ff, Rk, rec.sign_in);
      }
      try {
        const size_t sr_bytes = static_cast<size_t>(nr) * sizeof(uint16_t);
        VX_CK_ALLOC(cudaMalloc(&m.fitq1_s_row, sr_bytes));
        VX_CK(cudaMemcpy(m.fitq1_s_row,
                         ff.part_data(rec.s_row) + static_cast<size_t>(r0) * sizeof(uint16_t),
                         sr_bytes, cudaMemcpyHostToDevice));
        if (rec.rot_out > 1 && rec.has_out_signs) {
          const auto os = extract_sign_bits_slice(
              reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs)), r0, nr);
          VX_CK_ALLOC(cudaMalloc(&m.fitq1_out_signs, os.size() * sizeof(uint32_t)));
          VX_CK(cudaMemcpy(m.fitq1_out_signs, os.data(), os.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        if (is_packed) {
          const auto* cs = fitq::code_spec(rec.code);
          if (!cs) fail("mistral5 fitq1: invalid code for '{}'", name);
          m.fitq1_code = static_cast<uint8_t>(rec.code);
          m.fitq1_unit = rec.unit;
          m.fitq1_c256 = cs->c256;
          const size_t tc_n = static_cast<size_t>(cols >> 4);
          const size_t tr0 = static_cast<size_t>(r0 >> 4);
          const size_t tr_n = static_cast<size_t>(nr >> 4);
          const size_t tile_row_bytes = tc_n * static_cast<size_t>(cs->W) * sizeof(uint32_t);
          m.bytes = tr_n * tile_row_bytes;
          VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
          VX_CK(cudaMemcpy(m.ptr, ff.part_data(rec.streams) + tr0 * tile_row_bytes,
                           m.bytes, cudaMemcpyHostToDevice));
        } else {
          m.bytes = static_cast<size_t>(nr) * static_cast<size_t>(cols);
          VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
          VX_CK(cudaMemcpy(m.ptr, ff.part_data(rec.u8) + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                           m.bytes, cudaMemcpyHostToDevice));
        }
      } catch (...) {
        free_dev_mat(m);
        throw;
      }
      return m;
    }

    // Fallback when TP row sharding splits a rot_out Hadamard block (e.g. odd H_l on W=8): exact unrotate to F16/F32.
    const int64_t N_full = rec.shape[0];
    std::vector<float> w_rot(static_cast<size_t>(N_full) * static_cast<size_t>(cols));
    if (is_packed) fitq::decode_packed_rotated_f32(ff, rec, w_rot.data());
    else fitq::decode_plain8_rotated_f32(ff, rec, w_rot.data());
    const uint32_t* sig_in = nullptr;
    if (rec.rot_in > 1) sig_in = reinterpret_cast<const uint32_t*>(ff.part_data(ff.require(rec.sign_in).bits));
    const uint32_t* sig_out = (rec.rot_out > 1 && rec.has_out_signs)
                                  ? reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs))
                                  : nullptr;
    std::vector<float> w_orig(w_rot.size());
    fitq::unrotate_matrix_f32(w_rot.data(), N_full, cols, sig_in, rec.rot_in, sig_out, rec.rot_out, w_orig.data());
    return upload_f32_host_mat(w_orig.data() + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                               nr, cols, !cfg.exact_mode);
  }

  DevMatrix upload_fitq1_col_slice(const fitq::FitqFile& ff, RankCtx& Rk, const std::string& name,
                                   int c0, int nc, int total_cols, int rows, const char* what) {
    if (c0 == 0 && nc == total_cols) {
      return upload_fitq1_row_slice(ff, Rk, name, 0, rows, total_cols, what);
    }
    const auto& rec = ff.require(name);
    if (rec.shape.size() != 2 || rec.shape[0] != static_cast<int64_t>(rows) ||
        rec.shape[1] != static_cast<int64_t>(total_cols) || c0 < 0 || nc <= 0 || c0 + nc > total_cols) {
      fail("mistral5 fitq1: tensor '{}' ({}) shape invalid for {} rows x cols [{}..{}) of {}",
           name, what, rows, c0, c0 + nc, total_cols);
    }
    if ((nc & 3) != 0) {
      fail("mistral5 fitq1: tensor '{}' ({}) slice cols={} must be divisible by 4", name, what, nc);
    }

    if (rec.kind == fitq::StorageKind::Exact) {
      if (rec.dtype == fitq::ExactDtype::F16 || rec.dtype == fitq::ExactDtype::BF16 ||
          rec.dtype == fitq::ExactDtype::F32) {
        const size_t eb = fitq::exact_dtype_bytes(rec.dtype);
        const uint8_t* src = ff.part_data(rec.data);
        const size_t full_rb = static_cast<size_t>(total_cols) * eb;
        const size_t slice_rb = static_cast<size_t>(nc) * eb;
        const size_t off_b = static_cast<size_t>(c0) * eb;
        std::vector<uint8_t> tmp(static_cast<size_t>(rows) * slice_rb);
        for (int r = 0; r < rows; ++r) {
          std::memcpy(tmp.data() + static_cast<size_t>(r) * slice_rb,
                      src + static_cast<size_t>(r) * full_rb + off_b, slice_rb);
        }
        DevMatrix m;
        m.rows = rows;
        m.cols = nc;
        m.type = (rec.dtype == fitq::ExactDtype::F16)
                     ? static_cast<uint32_t>(GgmlType::F16)
                     : ((rec.dtype == fitq::ExactDtype::BF16) ? static_cast<uint32_t>(GgmlType::BF16)
                                                              : static_cast<uint32_t>(GgmlType::F32));
        m.bytes = tmp.size();
        VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
        try {
          VX_CK(cudaMemcpy(m.ptr, tmp.data(), m.bytes, cudaMemcpyHostToDevice));
        } catch (...) {
          free_dev_mat(m);
          throw;
        }
        return m;
      }
      std::vector<float> full;
      fitq::decode_exact_f32(ff, rec, full);
      std::vector<float> sl(static_cast<size_t>(rows) * static_cast<size_t>(nc));
      for (int r = 0; r < rows; ++r) {
        std::memcpy(sl.data() + static_cast<size_t>(r) * static_cast<size_t>(nc),
                    full.data() + static_cast<size_t>(r) * static_cast<size_t>(total_cols) + c0,
                    static_cast<size_t>(nc) * sizeof(float));
      }
      return upload_f32_host_mat(sl.data(), rows, nc, false);
    }

    if (rec.kind != fitq::StorageKind::Packed && rec.kind != fitq::StorageKind::Plain8) {
      fail("mistral5 fitq1: unsupported linear storage kind '{}' for '{}' ({})",
           fitq::storage_kind_name(rec.kind), name, what);
    }

    const bool is_packed = (rec.kind == fitq::StorageKind::Packed);
    const bool aligned = (c0 % rec.rot_in == 0) && (nc % rec.rot_in == 0) &&
                         (rec.rot_in <= 4096) && (rec.rot_out <= 4096) &&
                         (!is_packed || (((c0 & 15) == 0) && ((nc & 15) == 0) && ((rows & 15) == 0)));
    if (aligned) {
      DevMatrix m;
      m.rows = rows;
      m.cols = nc;
      m.fitq1_kind = is_packed ? 1 : 2;
      m.fitq1_rot_in = rec.rot_in;
      m.fitq1_rot_out = rec.rot_out;
      try {
        if (rec.rot_in > 1) {
          const auto& srec = ff.require(rec.sign_in);
          const auto si = extract_sign_bits_slice(
              reinterpret_cast<const uint32_t*>(ff.part_data(srec.bits)), c0, nc);
          VX_CK_ALLOC(cudaMalloc(&m.fitq1_sign_in_owned, si.size() * sizeof(uint32_t)));
          VX_CK(cudaMemcpy(m.fitq1_sign_in_owned, si.data(), si.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
          m.fitq1_sign_in = m.fitq1_sign_in_owned;
        }
        const size_t sr_bytes = static_cast<size_t>(rows) * sizeof(uint16_t);
        VX_CK_ALLOC(cudaMalloc(&m.fitq1_s_row, sr_bytes));
        VX_CK(cudaMemcpy(m.fitq1_s_row, ff.part_data(rec.s_row), sr_bytes, cudaMemcpyHostToDevice));
        if (rec.rot_out > 1 && rec.has_out_signs) {
          const size_t os_bytes = static_cast<size_t>(rec.out_signs.nbytes);
          VX_CK_ALLOC(cudaMalloc(&m.fitq1_out_signs, os_bytes));
          VX_CK(cudaMemcpy(m.fitq1_out_signs, ff.part_data(rec.out_signs), os_bytes, cudaMemcpyHostToDevice));
        }
        if (is_packed) {
          const auto* cs = fitq::code_spec(rec.code);
          if (!cs) fail("mistral5 fitq1: invalid code for '{}'", name);
          m.fitq1_code = static_cast<uint8_t>(rec.code);
          m.fitq1_unit = rec.unit;
          m.fitq1_c256 = cs->c256;
          const size_t tr_n = static_cast<size_t>(rows >> 4);
          const size_t tc_tot = static_cast<size_t>(total_cols >> 4);
          const size_t tc0 = static_cast<size_t>(c0 >> 4);
          const size_t tc_sl = static_cast<size_t>(nc >> 4);
          const size_t tile_b = static_cast<size_t>(cs->W) * sizeof(uint32_t);
          const size_t full_tr_b = tc_tot * tile_b;
          const size_t sl_tr_b = tc_sl * tile_b;
          std::vector<uint8_t> tmp(tr_n * sl_tr_b);
          const uint8_t* src = ff.part_data(rec.streams);
          for (size_t tr = 0; tr < tr_n; ++tr) {
            std::memcpy(tmp.data() + tr * sl_tr_b, src + tr * full_tr_b + tc0 * tile_b, sl_tr_b);
          }
          m.bytes = tmp.size();
          VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
          VX_CK(cudaMemcpy(m.ptr, tmp.data(), m.bytes, cudaMemcpyHostToDevice));
        } else {
          std::vector<uint8_t> tmp(static_cast<size_t>(rows) * static_cast<size_t>(nc));
          const uint8_t* src = ff.part_data(rec.u8);
          for (int r = 0; r < rows; ++r) {
            std::memcpy(tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(nc),
                        src + static_cast<size_t>(r) * static_cast<size_t>(total_cols) + c0,
                        static_cast<size_t>(nc));
          }
          m.bytes = tmp.size();
          VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
          VX_CK(cudaMemcpy(m.ptr, tmp.data(), m.bytes, cudaMemcpyHostToDevice));
        }
      } catch (...) {
        free_dev_mat(m);
        throw;
      }
      return m;
    }

    // Fallback when TP col sharding splits a rot_in Hadamard block (e.g. W=2 on tp_div=1 GDP wo): exact unrotate.
    std::vector<float> w_rot(static_cast<size_t>(rows) * static_cast<size_t>(total_cols));
    if (is_packed) fitq::decode_packed_rotated_f32(ff, rec, w_rot.data());
    else fitq::decode_plain8_rotated_f32(ff, rec, w_rot.data());
    const uint32_t* sig_in = nullptr;
    if (rec.rot_in > 1) sig_in = reinterpret_cast<const uint32_t*>(ff.part_data(ff.require(rec.sign_in).bits));
    const uint32_t* sig_out = (rec.rot_out > 1 && rec.has_out_signs)
                                  ? reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs))
                                  : nullptr;
    std::vector<float> w_orig(w_rot.size());
    fitq::unrotate_matrix_f32(w_rot.data(), rows, total_cols, sig_in, rec.rot_in, sig_out, rec.rot_out, w_orig.data());
    std::vector<float> sl(static_cast<size_t>(rows) * static_cast<size_t>(nc));
    for (int r = 0; r < rows; ++r) {
      std::memcpy(sl.data() + static_cast<size_t>(r) * static_cast<size_t>(nc),
                  w_orig.data() + static_cast<size_t>(r) * static_cast<size_t>(total_cols) + c0,
                  static_cast<size_t>(nc) * sizeof(float));
    }
    return upload_f32_host_mat(sl.data(), rows, nc, !cfg.exact_mode);
  }

  void load_mqa_block_fitq1(const fitq::FitqFile& ff, const std::string& pfx,
                            RankCtx& Rk, MqaLayerWeights& m) {
    m.attn_norm = upload_fitq1_f32_tensor(ff, pfx + "attention_norm.weight", 0, D);
    m.attn_q = upload_fitq1_row_slice(ff, Rk, pfx + "attention.wq.weight", Rk.q0 * 256, Rk.Q_l * 256, D, "mqa.wq");
    m.attn_k = upload_fitq1_row_slice(ff, Rk, pfx + "attention.wk.weight", 0, 256, D, "mqa.wk");
    m.attn_v = upload_fitq1_row_slice(ff, Rk, pfx + "attention.wv.weight", 0, 256, D, "mqa.wv");
    m.attn_output = upload_fitq1_col_slice(ff, Rk, pfx + "attention.wo.weight",
                                           Rk.q0 * 256, Rk.Q_l * 256, H_q * 256, D, "mqa.wo");
    m.idx_q_b = upload_fitq1_row_slice(ff, Rk, pfx + "attention.indexer.wq_b.weight",
                                       0, idx_H * idx_D, D, "indexer.wq_b");
    m.idx_k = upload_fitq1_row_slice(ff, Rk, pfx + "attention.indexer.wk.weight",
                                     0, idx_D, D, "indexer.wk");
    m.idx_proj = upload_fitq1_row_slice(ff, Rk, pfx + "attention.indexer.weights_proj.weight",
                                        0, idx_H, D, "indexer.weights_proj");
    m.idx_q_norm_w = upload_fitq1_f32_tensor(ff, pfx + "attention.indexer.q_input_norm.weight", 0, D);
    if (ff.find(pfx + "attention.indexer.q_input_norm.bias")) {
      m.idx_q_norm_b = upload_fitq1_f32_tensor(ff, pfx + "attention.indexer.q_input_norm.bias", 0, D);
    }
    m.idx_k_norm_w = upload_fitq1_f32_tensor(ff, pfx + "attention.indexer.k_norm.weight", 0, idx_D);
    if (ff.find(pfx + "attention.indexer.k_norm.bias")) {
      m.idx_k_norm_b = upload_fitq1_f32_tensor(ff, pfx + "attention.indexer.k_norm.bias", 0, idx_D);
    }
  }

  void load_moe_dense_part_fitq1(const fitq::FitqFile& ff, const std::string& pfx,
                                 const std::string& epfx, RankCtx& Rk, MoeLayerWeights& m) {
    m.is_fitq1 = true;
    m.n_expert = E;
    m.exp_ff = exp_ff;
    m.ffn_norm = upload_fitq1_f32_tensor(ff, pfx + "ffn_norm.weight", 0, D);
    m.sc_norm = upload_fitq1_f32_tensor(ff, pfx + "shortcut_moe_pre_norm.weight", 0, D);
    m.gate_inp = upload_fitq1_row_slice(ff, Rk, pfx + "gate.weight", 0, m.n_expert, D, "gate", router_f16);
    if (ff.find(pfx + "router_biases")) {
      m.exp_bias = upload_fitq1_f32_tensor(ff, pfx + "router_biases", 0, m.n_expert);
    }
    m.routed_down = upload_fitq1_row_slice(ff, Rk, pfx + "routed_expert_down_proj.weight",
                                           0, D_lat, D, "routed_down");
    m.routed_norm = upload_fitq1_f32_tensor(ff, pfx + "routed_expert_norm.weight", 0, D_lat);
    m.routed_up = upload_fitq1_row_slice(ff, Rk, pfx + "routed_expert_up_proj.weight",
                                         0, D, D_lat, "routed_up");
    m.sh_up = upload_fitq1_row_slice(ff, Rk, pfx + "shared_experts.w1.weight", Rk.sf0, Rk.SF_l, D, "sh_up");
    m.sh_down = upload_fitq1_col_slice(ff, Rk, pfx + "shared_experts.w2.weight",
                                       Rk.sf0, Rk.SF_l, shared_ff, D, "sh_down");

    m.e0 = Rk.e0;
    m.E_l = Rk.E_l;
    m.fitq1_up_meta.resize(static_cast<size_t>(m.E_l));
    m.fitq1_dn_meta.resize(static_cast<size_t>(m.E_l));
    m.fitq1_up_recs.resize(static_cast<size_t>(m.E_l), nullptr);
    m.fitq1_dn_recs.resize(static_cast<size_t>(m.E_l), nullptr);
    m.fitq1_dn_srecs.resize(static_cast<size_t>(m.E_l), nullptr);
    m.up_exp_bytes = 0;
    m.down_exp_bytes = 0;

    std::string shared_up_sign;
    for (int le = 0; le < m.E_l; ++le) {
      const int ge = m.e0 + le;
      const std::string ep = pfx + epfx + "." + std::to_string(ge) + ".";
      const std::string uname = ff.find(ep + "gate_up") ? (ep + "gate_up") : (ep + "gate_up.weight");
      const std::string dname = ff.find(ep + "down") ? (ep + "down") : (ep + "down.weight");
      const fitq::TensorRecord* ru = &ff.require(uname);
      const fitq::TensorRecord* rd = &ff.require(dname);

      if (ru->kind != fitq::StorageKind::Packed || rd->kind != fitq::StorageKind::Packed) {
        fail("mistral5 fitq1: routed expert '{}{{gate_up,down}}' must use packed storage (got {}, {})",
             ep, fitq::storage_kind_name(ru->kind), fitq::storage_kind_name(rd->kind));
      }
      if (!ru->has_streams || !ru->has_s_row || !rd->has_streams || !rd->has_s_row) {
        fail("mistral5 fitq1: routed expert '{}{{gate_up,down}}' missing required streams/s_row parts", ep);
      }
      if (le == 0 && ru->shape.size() == 2 && ru->shape[0] > 0) {
        const int eff = static_cast<int>(ru->shape[0]);
        if (eff < 64 || (eff % 64) != 0 || eff > max_exp_ff) {
          fail("mistral5 fitq1: routed expert '{}' width={} invalid (must be in [128..{}] and divisible by 128)",
               ep, eff, max_exp_ff);
        }
        m.exp_ff = eff;
      }
      if (ru->shape.size() != 2 || ru->shape[0] != m.exp_ff || ru->shape[1] != D_lat ||
          rd->shape.size() != 2 || rd->shape[0] != D_lat || rd->shape[1] != m.exp_ff) {
        fail("mistral5 fitq1: routed expert '{}' shape mismatch (expected up=[{},{}], down=[{},{}])",
             ep, m.exp_ff, D_lat, D_lat, m.exp_ff);
      }
      if (ru->rot_out > 128 || rd->rot_out > 128 || ru->rot_in > 4096 || rd->rot_in > 4096) {
        fail("mistral5 fitq1: routed expert '{}' unsupported rot_in/rot_out ({}/{} , {}/{})",
             ep, ru->rot_in, ru->rot_out, rd->rot_in, rd->rot_out);
      }
      const auto* csu = fitq::code_spec(ru->code);
      const auto* csd = fitq::code_spec(rd->code);
      if (!csu || !csd) fail("mistral5 fitq1: invalid code spec in routed expert '{}'", ep);

      if (le == 0) {
        shared_up_sign = ru->sign_in;
        m.fitq1_up_rot_in = ru->rot_in;
        if (ru->rot_in > 1) m.fitq1_up_sign_in = get_or_upload_fitq1_signs(ff, Rk, shared_up_sign);
      } else if (ru->rot_in != m.fitq1_up_rot_in || ru->sign_in != shared_up_sign) {
        fail("mistral5 fitq1: routed expert '{}' gate_up must share layer input rotation group ('{}', rot_in={})",
             ep, shared_up_sign, m.fitq1_up_rot_in);
      }

      MoeLayerWeights::Fitq1ExpMeta mu{};
      mu.code = static_cast<uint8_t>(ru->code);
      mu.unit = ru->unit;
      mu.c256 = csu->c256;
      mu.rot_in = static_cast<uint16_t>(ru->rot_in);
      mu.rot_out = static_cast<uint16_t>(ru->rot_out);
      size_t off = align64(static_cast<size_t>(ru->streams.nbytes));
      mu.off_s_row = off;
      off += align64(static_cast<size_t>(ru->s_row.nbytes));
      if (ru->rot_out > 1 && ru->has_out_signs) {
        mu.off_out_signs = off;
        off += align64(static_cast<size_t>(ru->out_signs.nbytes));
      }
      mu.blob_bytes = off;
      m.fitq1_up_meta[static_cast<size_t>(le)] = mu;
      m.fitq1_up_recs[static_cast<size_t>(le)] = ru;
      m.up_exp_bytes = std::max(m.up_exp_bytes, mu.blob_bytes);
      if (le == 0) {
        m.fitq1_up_uniform_rot_out = ru->rot_out;
      } else if (m.fitq1_up_uniform_rot_out != ru->rot_out) {
        m.fitq1_up_uniform_rot_out = 0;
      }

      MoeLayerWeights::Fitq1ExpMeta md{};
      md.code = static_cast<uint8_t>(rd->code);
      md.unit = rd->unit;
      md.c256 = csd->c256;
      md.rot_in = static_cast<uint16_t>(rd->rot_in);
      md.rot_out = static_cast<uint16_t>(rd->rot_out);
      off = align64(static_cast<size_t>(rd->streams.nbytes));
      md.off_s_row = off;
      off += align64(static_cast<size_t>(rd->s_row.nbytes));
      if (rd->rot_out > 1 && rd->has_out_signs) {
        md.off_out_signs = off;
        off += align64(static_cast<size_t>(rd->out_signs.nbytes));
      }
      const fitq::TensorRecord* dsrec = nullptr;
      if (rd->rot_in > 1) {
        dsrec = &ff.require(rd->sign_in);
        if (dsrec->kind != fitq::StorageKind::Signs || !dsrec->has_bits) {
          fail("mistral5 fitq1: invalid down sign_in '{}' for expert '{}'", rd->sign_in, ep);
        }
        md.off_sign_in = off;
        off += align64(static_cast<size_t>(dsrec->bits.nbytes));
      }
      md.blob_bytes = off;
      m.fitq1_dn_meta[static_cast<size_t>(le)] = md;
      m.fitq1_dn_recs[static_cast<size_t>(le)] = rd;
      m.fitq1_dn_srecs[static_cast<size_t>(le)] = dsrec;
      m.down_exp_bytes = std::max(m.down_exp_bytes, md.blob_bytes);
      if (rd->rot_in <= 1) m.fitq1_dn_has_rot1 = true;
      if (le == 0) {
        m.fitq1_dn_uniform_rot_in = rd->rot_in;
      } else if (m.fitq1_dn_uniform_rot_in != rd->rot_in) {
        m.fitq1_dn_uniform_rot_in = 0;
      }
    }
  }

  bool fitq1_mat_uses_a16(const DevMatrix& mat) const noexcept {
    // FORMAT.md §9.2: matrices with rot_in == 1 MUST use the A16 (FP32) route even on the A8 route.
    return cfg.exact_mode || fitq1_force_a16 || (mat.fitq1_rot_in <= 1);
  }

  void prepare_fitq1_input(RankCtx& Rk, const DevMatrix& mat, const float* x, int R,
                           bool apply_relu2 = false) {
    if (mat.fitq1_kind == 0) return;
    if (fitq1_mat_uses_a16(mat)) {
      fitq1::launch_m5_fitq1_rot_f32(x, mat.fitq1_sign_in, R, mat.cols, mat.fitq1_rot_in,
                                     apply_relu2, clamp_c, Rk.fitq1_act.x_rot_f32, Rk.stream);
    } else {
      fitq1::launch_m5_fitq1_rot_a8(x, mat.fitq1_sign_in, R, mat.cols, mat.fitq1_rot_in,
                                    apply_relu2, clamp_c,
                                    Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum,
                                    Rk.fitq1_act.x_rot_f32, Rk.stream);
    }
  }

  void build_draft_lm_rows(RankCtx& Rk, const int32_t* d_ids, int count, int dst_row0) {
    if (count <= 0) return;
    uint8_t* dst_q4 = Rk.draft_lm.d_q4 + static_cast<size_t>(dst_row0) * static_cast<size_t>(D >> 1);
    uint16_t* dst_sb = Rk.draft_lm.d_sblk + static_cast<size_t>(dst_row0) * static_cast<size_t>(D >> 5);
    if (Rk.lm_head.fitq1_kind == 2) {
      fitq1::launch_m5_fitq1_build_q4_draft_lm(
          static_cast<const uint8_t*>(Rk.lm_head.ptr), Rk.lm_head.fitq1_s_row,
          d_ids, count, Rk.v0, D, dst_q4, dst_sb, Rk.stream);
    } else {
      fitq1::launch_m5_q8_0_build_q4_draft_lm(
          static_cast<const uint8_t*>(Rk.lm_head.ptr),
          d_ids, count, Rk.v0, D, dst_q4, dst_sb, Rk.stream);
    }
  }

  void prepare_draft_lm_input(RankCtx& Rk, const float* x, int R) {
    if (Rk.lm_head.fitq1_kind != 0) {
      prepare_fitq1_input(Rk, Rk.lm_head, x, R, false);
    } else {
      fitq1::launch_m5_q4_draft_quant_x(x, R, D, Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.stream);
    }
  }

  void run_linear_mat(RankCtx& Rk, const DevMatrix& mat, const float* x, float* y,
                      int R, int M, int K, int ld_x, int ld_y, bool add_to_y, bool det,
                      bool reuse_fitq1_input = false, bool allow_q8_act = true,
                      bool x_q8_ready = false) {
    if (mat.fitq1_kind == 1) {
      if (!reuse_fitq1_input) prepare_fitq1_input(Rk, mat, x, R, false);
      const bool use_a16 = fitq1_mat_uses_a16(mat);
      fitq1::launch_m5_fitq1_packed_linear(
          mat.fitq1_code, static_cast<const uint32_t*>(mat.ptr), mat.fitq1_s_row,
          mat.fitq1_out_signs, mat.fitq1_unit, mat.fitq1_c256, mat.fitq1_rot_out,
          Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
          R, M, K, ld_y, add_to_y, use_a16, det, y, Rk.fitq1_act.y_tmp, Rk.stream);
    } else if (mat.fitq1_kind == 2) {
      if (!reuse_fitq1_input) prepare_fitq1_input(Rk, mat, x, R, false);
      const bool use_a16 = fitq1_mat_uses_a16(mat);
      fitq1::launch_m5_fitq1_plain8_linear(
          static_cast<const uint8_t*>(mat.ptr), mat.fitq1_s_row,
          mat.fitq1_out_signs, mat.fitq1_rot_out,
          Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
          R, M, K, ld_y, add_to_y, use_a16, det, y, Rk.fitq1_act.y_tmp, Rk.stream);
    } else if (mat.fitq1_kind == 0 && mat.f16_ptr != nullptr && !cfg.exact_mode && !det && R >= 8) {
      kern::launch_m5_linear(&Rk.cublas, static_cast<uint32_t>(GgmlType::F16), mat.f16_ptr, x, y,
                             R, M, K, ld_x, ld_y, add_to_y, false, false, nullptr, Rk.stream);
    } else if (x_q8_ready && allow_q8_act && !cfg.exact_mode && !det && kern::m5_q8_dp4a_active_for_r(R) &&
               mat.type == static_cast<uint32_t>(GgmlType::Q8_0) && Rk.d_q8_x != nullptr) {
      kern::launch_m5_linear_preq8(&Rk.cublas, mat.type, mat.ptr, x, y,
                                   R, M, K, ld_x, ld_y, add_to_y, cfg.exact_mode, det,
                                   Rk.d_q8_x, Rk.stream);
    } else {
      kern::launch_m5_linear(&Rk.cublas, mat.type, mat.ptr, x, y,
                             R, M, K, ld_x, ld_y, add_to_y, cfg.exact_mode, det,
                             allow_q8_act ? Rk.d_q8_x : nullptr, Rk.stream);
    }
  }

  void decode_token_embedding_row(int32_t tok, float* dst) const {
    if (tok < 0 || tok >= V) tok = 0;
    if (fitq_tok_embd) {
      const auto& ff = *mf->fitq();
      if (fitq_tok_embd->kind == fitq::StorageKind::Int8Row) {
        fitq::decode_int8row_row_f32(ff, *fitq_tok_embd, tok, dst);
      } else if (fitq_tok_embd->kind == fitq::StorageKind::PackedRow) {
        fitq::decode_packedrow_row_f32(ff, *fitq_tok_embd, tok, dst);
      } else {
        const size_t eb = fitq::exact_dtype_bytes(fitq_tok_embd->dtype);
        const uint8_t* p = ff.part_data(fitq_tok_embd->data) + static_cast<size_t>(tok) * static_cast<size_t>(D) * eb;
        if (fitq_tok_embd->dtype == fitq::ExactDtype::F32) {
          std::memcpy(dst, p, static_cast<size_t>(D) * sizeof(float));
        } else if (fitq_tok_embd->dtype == fitq::ExactDtype::BF16) {
          const uint16_t* bp = reinterpret_cast<const uint16_t*>(p);
          for (int i = 0; i < D; ++i) dst[i] = fitq::bf16_bits_to_f32(bp[i]);
        } else if (fitq_tok_embd->dtype == fitq::ExactDtype::F16) {
          const uint16_t* fp = reinterpret_cast<const uint16_t*>(p);
          for (int i = 0; i < D; ++i) dst[i] = fitq::f16_bits_to_f32(fp[i]);
        } else {
          fail("mistral5 fitq1: unsupported exact tok_embeddings dtype {}",
               fitq::exact_dtype_name(fitq_tok_embd->dtype));
        }
      }
      return;
    }
    const uint8_t* row_p = h_tok_embd + static_cast<size_t>(tok) * static_cast<size_t>(tok_embd_row_bytes);
    if (tok_embd_type == static_cast<uint32_t>(GgmlType::F32)) {
      std::memcpy(dst, row_p, static_cast<size_t>(D) * sizeof(float));
    } else {
      quant::dequant_row(tok_embd_type, row_p, dst, D);
    }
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
                           const RankCtx& Rk, MoeLayerWeights& m) {
    const auto* tu = find_role(src_mf, pfx, "ffn_up_exps");
    const auto* td = find_role(src_mf, pfx, "ffn_down_exps");
    const auto* tg = find_role(src_mf, pfx, "ffn_gate_inp");
    if (!is_supported_routed_expert_type(tu->type) || !is_supported_routed_expert_type(td->type)) {
      fail("mistral5: unsupported routed expert types (got up={}, down={}); supported: FITQ_T2..T5 (58..63), MXFP4 (39), Q8_0, BF16, F16, F32",
           ggml_type_name(tu->type), ggml_type_name(td->type));
    }
    const auto* teff = find_role(src_mf, pfx, "ffn_exp_ff", false);
    int layer_E = (tu->shape.size() >= 3 && tu->shape[2] > 0)
                      ? static_cast<int>(tu->shape[2])
                      : ((tg->shape.size() >= 2 && tg->shape[1] > 0) ? static_cast<int>(tg->shape[1]) : E);
    if (teff && teff->n_elems > 0 && tu->shape.size() < 3) {
      layer_E = static_cast<int>(teff->n_elems);
    }
    if (layer_E < W || layer_E > max_E) {
      fail("mistral5: '{}' expert_count={} out of valid range [{}..{}]", tu->name, layer_E, W, max_E);
    }
    m.n_expert = layer_E;
    m.ffn_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_norm"), 0, D);
    if (const auto* tsc = find_role_any(src_mf, pfx, {"ffn_shortcut_norm", "ffn_pre_exp_norm"}, false)) {
      m.sc_norm = upload_f32_tensor(src_mf, tsc, 0, D);
    } else {
      m.sc_norm = nullptr;
    }
    m.gate_inp = upload_row_slice(src_mf, tg, 0, m.n_expert, D, "ffn_gate_inp",
                                  load_threads, router_f16);
    if (const auto* tb = find_role_any(src_mf, pfx, {"exp_probs_b.bias", "ffn_exp_probs_b.bias"}, false)) {
      m.exp_bias = upload_f32_tensor(src_mf, tb, 0, m.n_expert);
    }
    m.routed_down = upload_row_slice(src_mf, find_role_any(src_mf, pfx, {"ffn_routed_down", "ffn_latent_down"}),
                                     0, D_lat, D, "ffn_routed_down");
    m.routed_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_routed_norm"), 0, D_lat);
    m.routed_up = upload_row_slice(src_mf, find_role_any(src_mf, pfx, {"ffn_routed_up", "ffn_latent_up"}),
                                   0, D, D_lat, "ffn_routed_up");
    m.sh_up = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_up_shexp"), Rk.sf0, Rk.SF_l, D, "ffn_up_shexp");
    m.sh_down = upload_col_slice(src_mf, find_role(src_mf, pfx, "ffn_down_shexp"),
                                 Rk.sf0, Rk.SF_l, shared_ff, D, "ffn_down_shexp");
    m.ftype_up = tu->type;
    m.ftype_down = td->type;
    m.host_ftype_up = tu->type;
    if (teff) {
      if (teff->type != static_cast<uint32_t>(GgmlType::I32) ||
          teff->n_elems != static_cast<uint64_t>(m.n_expert) ||
          teff->nbytes < static_cast<uint64_t>(m.n_expert) * sizeof(int32_t)) {
        fail("mistral5: '{}' must be I32[{}] (got {} elems={})",
             teff->name, m.n_expert, ggml_type_name(teff->type), teff->n_elems);
      }
      m.exp_ff_all.resize(static_cast<size_t>(m.n_expert));
      std::memcpy(m.exp_ff_all.data(), src_mf.tensor_data(*teff),
                  static_cast<size_t>(m.n_expert) * sizeof(int32_t));
      m.gguf_up_off.assign(static_cast<size_t>(m.n_expert + 1), 0ULL);
      m.gguf_dn_off.assign(static_cast<size_t>(m.n_expert + 1), 0ULL);
      int min_ff = std::numeric_limits<int>::max();
      int max_ff = 0;
      size_t max_ub = 0, max_db = 0;
      const bool fp4_exp =
          (m.ftype_up == static_cast<uint32_t>(GgmlType::MXFP4) ||
           m.ftype_up == static_cast<uint32_t>(GgmlType::GGML_NVFP4) ||
           m.ftype_up == static_cast<uint32_t>(GgmlType::NVFP4)) &&
          (m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) ||
           m.ftype_down == static_cast<uint32_t>(GgmlType::GGML_NVFP4) ||
           m.ftype_down == static_cast<uint32_t>(GgmlType::NVFP4));
      const int align_ff = fp4_exp ? 64 : 128;
      for (int e = 0; e < m.n_expert; ++e) {
        const int32_t ffe = m.exp_ff_all[static_cast<size_t>(e)];
        if (ffe < 0 || ffe > max_exp_ff || (ffe % align_ff) != 0) {
          fail("mistral5: '{}'[{}] = {} must be in [0..{}] and divisible by {}",
               teff->name, e, ffe, max_exp_ff, align_ff);
        }
        min_ff = std::min(min_ff, static_cast<int>(ffe));
        max_ff = std::max(max_ff, static_cast<int>(ffe));
        const size_t ub = (ffe > 0) ? expert_matrix_bytes(m.ftype_up, ffe, D_lat, "ffn_up_exps") : 0ULL;
        const size_t db = (ffe > 0) ? expert_matrix_bytes(m.ftype_down, D_lat, ffe, "ffn_down_exps") : 0ULL;
        max_ub = std::max(max_ub, ub);
        max_db = std::max(max_db, db);
        m.gguf_up_off[static_cast<size_t>(e + 1)] = m.gguf_up_off[static_cast<size_t>(e)] + ub;
        m.gguf_dn_off[static_cast<size_t>(e + 1)] = m.gguf_dn_off[static_cast<size_t>(e)] + db;
      }
      m.layer_max_ff = max_ff;
      m.exp_ff = (max_ff > 0) ? max_ff : exp_ff;
      m.is_ragged = (min_ff != max_ff) || (min_ff == 0) || (max_ff != exp_ff);
      m.up_exp_bytes = max_ub;
      m.down_exp_bytes = max_db;
      if (m.gguf_up_off[static_cast<size_t>(m.n_expert)] > tu->nbytes) {
        fail("mistral5: ragged routed expert tensor '{}' byte size {} < expected {}",
             tu->name, tu->nbytes, m.gguf_up_off[static_cast<size_t>(m.n_expert)]);
      }
      if (m.gguf_dn_off[static_cast<size_t>(m.n_expert)] > td->nbytes) {
        fail("mistral5: ragged routed expert tensor '{}' byte size {} < expected {}",
             td->name, td->nbytes, m.gguf_dn_off[static_cast<size_t>(m.n_expert)]);
      }
    } else {
      const bool fp4_exp =
          (m.ftype_up == static_cast<uint32_t>(GgmlType::MXFP4) ||
           m.ftype_up == static_cast<uint32_t>(GgmlType::GGML_NVFP4) ||
           m.ftype_up == static_cast<uint32_t>(GgmlType::NVFP4)) &&
          (m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) ||
           m.ftype_down == static_cast<uint32_t>(GgmlType::GGML_NVFP4) ||
           m.ftype_down == static_cast<uint32_t>(GgmlType::NVFP4));
      const int align_ff = fp4_exp ? 64 : 128;
      int layer_eff = (tu->shape.size() >= 2 && tu->shape[1] > 0) ? static_cast<int>(tu->shape[1]) : exp_ff;
      if (layer_eff < align_ff || (layer_eff % align_ff) != 0 || layer_eff > max_exp_ff) {
        fail("mistral5: '{}' expert_feed_forward_length={} out of valid range [{}..{}] ({}-aligned)",
             tu->name, layer_eff, align_ff, max_exp_ff, align_ff);
      }
      m.layer_max_ff = layer_eff;
      m.exp_ff = layer_eff;
      m.is_ragged = false;
      m.up_exp_bytes = expert_matrix_bytes(m.ftype_up, m.exp_ff, D_lat, "ffn_up_exps");
      m.down_exp_bytes = expert_matrix_bytes(m.ftype_down, D_lat, m.exp_ff, "ffn_down_exps");
      if (static_cast<uint64_t>(m.n_expert) * static_cast<uint64_t>(m.up_exp_bytes) > tu->nbytes) {
        fail("mistral5: routed expert tensor '{}' byte size {} too small for {} experts", tu->name, tu->nbytes, m.n_expert);
      }
      if (static_cast<uint64_t>(m.n_expert) * static_cast<uint64_t>(m.down_exp_bytes) > td->nbytes) {
        fail("mistral5: routed expert tensor '{}' byte size {} too small for {} experts", td->name, td->nbytes, m.n_expert);
      }
    }
    if (m.n_expert == E) {
      m.e0 = Rk.e0;
      m.E_l = Rk.E_l;
    } else if (use_asym_ep && static_cast<int>(ep_weights.size()) == W) {
      const auto layer_map = vx::multi::build_asymmetric_expert_map(
          m.n_expert, ep_weights, /*popularity_order=*/{}, /*peer_tier_mode=*/false, /*min_per_rank=*/1);
      m.e0 = layer_map.rank_offsets[static_cast<size_t>(Rk.rank)];
      m.E_l = layer_map.rank_counts[static_cast<size_t>(Rk.rank)];
    } else {
      m.e0 = (Rk.rank * m.n_expert) / W;
      m.E_l = ((Rk.rank + 1) * m.n_expert) / W - m.e0;
    }
  }

  void load_rank_dense_and_scratch(RankCtx& Rk) {
    VX_CK(cudaSetDevice(Rk.dev));
    Rk.layers.resize(static_cast<size_t>(hp.n_layer));
    int gdp_i = 0, mqa_i = 0;

    if (mf->is_fitq()) {
      const auto& ff = *mf->fitq();
      const std::string lpfx = ff.names().layers;
      const std::string epfx = ff.names().experts;

      for (int l = 0; l < hp.n_layer; ++l) {
        LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const std::string p = lpfx + std::to_string(l) + ".";
        lw.is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
        lw.mixer_idx = lw.is_gdp ? gdp_i++ : mqa_i++;
        lw.ffn_kind = ffn_kinds[static_cast<size_t>(l)];
        lw.attn_wr = precompute_wide_res_fitq1(ff, p, "attention_connection", max_forget);

        if (lw.is_gdp) {
          GdpLayerWeights& g = lw.gdp;
          g.attn_norm = upload_fitq1_f32_tensor(ff, p + "attention_norm.weight", 0, D);
          g.qkv_fused = false;
          g.qkv_gate_fused = false;
          const auto& rq = ff.require(p + "attention.wq.weight");
          const auto& rk = ff.require(p + "attention.wk.weight");
          const auto& rv = ff.require(p + "attention.wv.weight");
          const auto& rg = ff.require(p + "attention.wo_gate.weight");
          const int rq0 = Rk.h0 * 128, nrq = Rk.H_l * 128;
          const int rk0 = Rk.h0 * 384, nrk = Rk.H_l * 384;
          const int rv0 = Rk.h0 * 192, nrv = Rk.H_l * 192;
          const int rg0 = Rk.h0 * 64,  nrg = Rk.H_l * 64;
          const bool common_fuse_qkvg =
              rq.has_s_row && rk.has_s_row && rv.has_s_row && rg.has_s_row &&
              rq.shape.size() == 2 && rk.shape.size() == 2 && rv.shape.size() == 2 && rg.shape.size() == 2 &&
              rq.shape[1] == D && rk.shape[1] == D && rv.shape[1] == D && rg.shape[1] == D &&
              rq.shape[0] >= rq0 + nrq && rk.shape[0] >= rk0 + nrk &&
              rv.shape[0] >= rv0 + nrv && rg.shape[0] >= rg0 + nrg &&
              rq.rot_in == rk.rot_in && rq.rot_in == rv.rot_in && rq.rot_in == rg.rot_in &&
              rq.sign_in == rk.sign_in && rq.sign_in == rv.sign_in && rq.sign_in == rg.sign_in &&
              rq.rot_out == rk.rot_out && rq.rot_out == rv.rot_out && rq.rot_out == rg.rot_out &&
              rq.has_out_signs == rk.has_out_signs && rq.has_out_signs == rv.has_out_signs &&
              rq.has_out_signs == rg.has_out_signs &&
              rq.rot_in <= 4096 && rq.rot_out <= 4096 && ((D & 15) == 0) &&
              ((rq0 & 15) == 0) && ((rk0 & 15) == 0) && ((rv0 & 15) == 0) && ((rg0 & 15) == 0) &&
              ((nrq & 31) == 0) && ((nrk & 31) == 0) && ((nrv & 31) == 0) && ((nrg & 31) == 0) &&
              (rq0 % rq.rot_out == 0) && (nrq % rq.rot_out == 0) &&
              (rk0 % rq.rot_out == 0) && (nrk % rq.rot_out == 0) &&
              (rv0 % rq.rot_out == 0) && (nrv % rq.rot_out == 0) &&
              (rg0 % rq.rot_out == 0) && (nrg % rq.rot_out == 0);
          const bool can_fuse_qkvg_packed =
              common_fuse_qkvg &&
              rq.kind == fitq::StorageKind::Packed && rk.kind == fitq::StorageKind::Packed &&
              rv.kind == fitq::StorageKind::Packed && rg.kind == fitq::StorageKind::Packed &&
              rq.has_streams && rk.has_streams && rv.has_streams && rg.has_streams &&
              rq.code == rk.code && rq.code == rv.code && rq.code == rg.code &&
              rq.unit == rk.unit && rq.unit == rv.unit && rq.unit == rg.unit;
          const bool can_fuse_qkvg_plain8 =
              common_fuse_qkvg &&
              rq.kind == fitq::StorageKind::Plain8 && rk.kind == fitq::StorageKind::Plain8 &&
              rv.kind == fitq::StorageKind::Plain8 && rg.kind == fitq::StorageKind::Plain8 &&
              rq.has_u8 && rk.has_u8 && rv.has_u8 && rg.has_u8;
          if (can_fuse_qkvg_packed || can_fuse_qkvg_plain8) {
            const fitq::CodeSpec* cs = nullptr;
            size_t tile_row_bytes_chk = 0;
            if (can_fuse_qkvg_packed) {
              cs = fitq::code_spec(rq.code);
              if (!cs) fail("mistral5 fitq1: invalid code for GDP qkv+gate in layer {}", l);
              tile_row_bytes_chk = static_cast<size_t>(D >> 4) * static_cast<size_t>(cs->W) * sizeof(uint32_t);
            }
            auto check_part_bounds = [&](const fitq::TensorRecord& rec, int r0_s, int nr_s, const char* nm) {
              const uint64_t end_row = static_cast<uint64_t>(r0_s + nr_s);
              if (end_row * sizeof(uint16_t) > rec.s_row.nbytes) {
                fail("mistral5 fitq1: GDP {} s_row byte size too small in layer {}", nm, l);
              }
              if (can_fuse_qkvg_packed) {
                if ((end_row >> 4) * tile_row_bytes_chk > rec.streams.nbytes) {
                  fail("mistral5 fitq1: GDP {} streams byte size too small in layer {}", nm, l);
                }
              } else {
                if (end_row * static_cast<uint64_t>(D) > rec.u8.nbytes) {
                  fail("mistral5 fitq1: GDP {} u8 byte size too small in layer {}", nm, l);
                }
              }
              if (rec.rot_out > 1 && rec.has_out_signs &&
                  ((end_row + 31ULL) / 32ULL) * sizeof(uint32_t) > rec.out_signs.nbytes) {
                fail("mistral5 fitq1: GDP {} out_signs byte size too small in layer {}", nm, l);
              }
            };
            check_part_bounds(rq, rq0, nrq, "wq");
            check_part_bounds(rk, rk0, nrk, "wk");
            check_part_bounds(rv, rv0, nrv, "wv");
            check_part_bounds(rg, rg0, nrg, "wo_gate");
            g.qkv_fused = true;
            g.qkv_gate_fused = true;
            DevMatrix& qm = g.qkv_w;
            qm.rows = nrq + nrk + nrv + nrg;
            qm.cols = D;
            qm.fitq1_kind = can_fuse_qkvg_packed ? 1 : 2;
            if (can_fuse_qkvg_packed) {
              qm.fitq1_code = static_cast<uint8_t>(rq.code);
              qm.fitq1_unit = rq.unit;
              qm.fitq1_c256 = cs->c256;
            }
            qm.fitq1_rot_in = rq.rot_in;
            qm.fitq1_rot_out = rq.rot_out;
            if (rq.rot_in > 1) qm.fitq1_sign_in = get_or_upload_fitq1_signs(ff, Rk, rq.sign_in);
            try {
              // Concatenate s_row [nrq + nrk + nrv + nrg]
              std::vector<uint16_t> sr_all(static_cast<size_t>(qm.rows));
              auto copy_sr = [&](const fitq::TensorRecord& rec, int r0_s, int nr_s, size_t dst_off) {
                std::memcpy(sr_all.data() + dst_off,
                            ff.part_data(rec.s_row) + static_cast<size_t>(r0_s) * sizeof(uint16_t),
                            static_cast<size_t>(nr_s) * sizeof(uint16_t));
              };
              copy_sr(rq, rq0, nrq, 0);
              copy_sr(rk, rk0, nrk, static_cast<size_t>(nrq));
              copy_sr(rv, rv0, nrv, static_cast<size_t>(nrq + nrk));
              copy_sr(rg, rg0, nrg, static_cast<size_t>(nrq + nrk + nrv));
              VX_CK_ALLOC(cudaMalloc(&qm.fitq1_s_row, sr_all.size() * sizeof(uint16_t)));
              VX_CK(cudaMemcpy(qm.fitq1_s_row, sr_all.data(), sr_all.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

              // Concatenate out_signs bit-slices (all nr_* are multiples of 32 -> exact word-aligned append!)
              if (rq.rot_out > 1 && rq.has_out_signs) {
                std::vector<uint32_t> os_all;
                os_all.reserve(static_cast<size_t>(qm.rows >> 5));
                auto append_os = [&](const fitq::TensorRecord& rec, int r0_s, int nr_s) {
                  const auto sl = extract_sign_bits_slice(
                      reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs)), r0_s, nr_s);
                  os_all.insert(os_all.end(), sl.begin(), sl.end());
                };
                append_os(rq, rq0, nrq);
                append_os(rk, rk0, nrk);
                append_os(rv, rv0, nrv);
                append_os(rg, rg0, nrg);
                VX_CK_ALLOC(cudaMalloc(&qm.fitq1_out_signs, os_all.size() * sizeof(uint32_t)));
                VX_CK(cudaMemcpy(qm.fitq1_out_signs, os_all.data(), os_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
              }

              if (can_fuse_qkvg_packed) {
                // Concatenate packed 16x16 tile streams
                const size_t tile_row_bytes = tile_row_bytes_chk;
                const size_t bq = static_cast<size_t>(nrq >> 4) * tile_row_bytes;
                const size_t bk = static_cast<size_t>(nrk >> 4) * tile_row_bytes;
                const size_t bv = static_cast<size_t>(nrv >> 4) * tile_row_bytes;
                const size_t bg = static_cast<size_t>(nrg >> 4) * tile_row_bytes;
                qm.bytes = bq + bk + bv + bg;
                VX_CK_ALLOC(cudaMalloc(&qm.ptr, qm.bytes));
                uint8_t* dst = static_cast<uint8_t*>(qm.ptr);
                VX_CK(cudaMemcpy(dst, ff.part_data(rq.streams) + static_cast<size_t>(rq0 >> 4) * tile_row_bytes,
                                 bq, cudaMemcpyHostToDevice));
                VX_CK(cudaMemcpy(dst + bq, ff.part_data(rk.streams) + static_cast<size_t>(rk0 >> 4) * tile_row_bytes,
                                 bk, cudaMemcpyHostToDevice));
                VX_CK(cudaMemcpy(dst + bq + bk, ff.part_data(rv.streams) + static_cast<size_t>(rv0 >> 4) * tile_row_bytes,
                                 bv, cudaMemcpyHostToDevice));
                VX_CK(cudaMemcpy(dst + bq + bk + bv, ff.part_data(rg.streams) + static_cast<size_t>(rg0 >> 4) * tile_row_bytes,
                                 bg, cudaMemcpyHostToDevice));
              } else {
                // Concatenate plain8 u8 row slices
                const size_t bq = static_cast<size_t>(nrq) * static_cast<size_t>(D);
                const size_t bk = static_cast<size_t>(nrk) * static_cast<size_t>(D);
                const size_t bv = static_cast<size_t>(nrv) * static_cast<size_t>(D);
                const size_t bg = static_cast<size_t>(nrg) * static_cast<size_t>(D);
                qm.bytes = bq + bk + bv + bg;
                VX_CK_ALLOC(cudaMalloc(&qm.ptr, qm.bytes));
                uint8_t* dst = static_cast<uint8_t*>(qm.ptr);
                VX_CK(cudaMemcpy(dst, ff.part_data(rq.u8) + static_cast<size_t>(rq0) * static_cast<size_t>(D),
                                 bq, cudaMemcpyHostToDevice));
                VX_CK(cudaMemcpy(dst + bq, ff.part_data(rk.u8) + static_cast<size_t>(rk0) * static_cast<size_t>(D),
                                 bk, cudaMemcpyHostToDevice));
                VX_CK(cudaMemcpy(dst + bq + bk, ff.part_data(rv.u8) + static_cast<size_t>(rv0) * static_cast<size_t>(D),
                                 bv, cudaMemcpyHostToDevice));
                VX_CK(cudaMemcpy(dst + bq + bk + bv, ff.part_data(rg.u8) + static_cast<size_t>(rg0) * static_cast<size_t>(D),
                                 bg, cudaMemcpyHostToDevice));
              }
            } catch (...) {
              free_dev_mat(qm);
              throw;
            }
          } else {
            g.attn_q = upload_fitq1_row_slice(ff, Rk, p + "attention.wq.weight", rq0, nrq, D, "gdp.wq");
            g.attn_k = upload_fitq1_row_slice(ff, Rk, p + "attention.wk.weight", rk0, nrk, D, "gdp.wk");
            g.attn_v = upload_fitq1_row_slice(ff, Rk, p + "attention.wv.weight", rv0, nrv, D, "gdp.wv");
            g.attn_gate = upload_fitq1_row_slice(ff, Rk, p + "attention.wo_gate.weight", rg0, nrg, D, "gdp.wo_gate");
          }
          g.ssm_out = upload_fitq1_col_slice(ff, Rk, p + "attention.wo.weight",
                                             Rk.h0 * 64, Rk.H_l * 64, H_gdp * 64, D, "gdp.wo");

          const auto& ta = ff.require(p + "attention.w_decay.weight");
          const auto& tb = ff.require(p + "attention.w_beta.weight");
          if (ta.kind == fitq::StorageKind::Exact && tb.kind == fitq::StorageKind::Exact &&
              ta.dtype == tb.dtype && ta.has_data && tb.has_data &&
              (ta.dtype == fitq::ExactDtype::F16 || ta.dtype == fitq::ExactDtype::BF16 || ta.dtype == fitq::ExactDtype::F32)) {
            if (ta.shape.size() != 2 || ta.shape[0] != H_gdp || ta.shape[1] != D ||
                tb.shape.size() != 2 || tb.shape[0] != H_gdp * 3 || tb.shape[1] != D) {
              fail("mistral5 fitq1: GDP w_decay/w_beta shape mismatch in layer {} (expected [{},{}] and [{},{}])",
                   l, H_gdp, D, H_gdp * 3, D);
            }
            const size_t eb = fitq::exact_dtype_bytes(ta.dtype);
            const size_t rb = static_cast<size_t>(D) * eb;
            const uint64_t need_a = static_cast<uint64_t>(Rk.h0 + Rk.H_l) * rb;
            const uint64_t need_b = static_cast<uint64_t>((Rk.h0 + Rk.H_l) * 3) * rb;
            if (need_a > ta.data.nbytes || need_b > tb.data.nbytes) {
              fail("mistral5 fitq1: GDP w_decay/w_beta data size too small in layer {}", l);
            }
            g.ab_fused = true;
            const size_t a_b = static_cast<size_t>(Rk.H_l) * rb;
            const size_t b_b = static_cast<size_t>(Rk.H_l * 3) * rb;
            g.ab_w.type = (ta.dtype == fitq::ExactDtype::F16)
                              ? static_cast<uint32_t>(GgmlType::F16)
                              : ((ta.dtype == fitq::ExactDtype::BF16) ? static_cast<uint32_t>(GgmlType::BF16)
                                                                      : static_cast<uint32_t>(GgmlType::F32));
            g.ab_w.rows = Rk.H_l * 4;
            g.ab_w.cols = D;
            g.ab_w.bytes = a_b + b_b;
            VX_CK_ALLOC(cudaMalloc(&g.ab_w.ptr, g.ab_w.bytes));
            uint8_t* dst = static_cast<uint8_t*>(g.ab_w.ptr);
            VX_CK(cudaMemcpy(dst, ff.part_data(ta.data) + static_cast<size_t>(Rk.h0) * rb, a_b, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(dst + a_b, ff.part_data(tb.data) + static_cast<size_t>(Rk.h0 * 3) * rb, b_b, cudaMemcpyHostToDevice));
          } else {
            g.ab_fused = false;
            g.ssm_alpha = upload_fitq1_row_slice(ff, Rk, p + "attention.w_decay.weight", Rk.h0, Rk.H_l, D, "gdp.w_decay");
            g.ssm_beta = upload_fitq1_row_slice(ff, Rk, p + "attention.w_beta.weight", Rk.h0 * 3, Rk.H_l * 3, D, "gdp.w_beta");
          }

          // Concatenate separate q_conv1d, k_conv1d, v_conv1d [C, 4] into local [H_l * 704, 4]
          const auto cq = decode_fitq1_f32_host(ff, p + "attention.q_conv1d.weight");
          const auto ck = decode_fitq1_f32_host(ff, p + "attention.k_conv1d.weight");
          const auto cv = decode_fitq1_f32_host(ff, p + "attention.v_conv1d.weight");
          if (cq.size() < static_cast<size_t>(H_gdp * 128) * 4 ||
              ck.size() < static_cast<size_t>(H_gdp * 384) * 4 ||
              cv.size() < static_cast<size_t>(H_gdp * 192) * 4) {
            fail("mistral5 fitq1: GDP conv1d weight size too small in layer {}", l);
          }
          std::vector<float> conv_local(static_cast<size_t>(Rk.H_l * 704) * 4, 0.0f);
          float* dst_c = conv_local.data();
          const size_t qn = static_cast<size_t>(Rk.H_l * 128) * 4;
          const size_t kn = static_cast<size_t>(Rk.H_l * 384) * 4;
          const size_t vn = static_cast<size_t>(Rk.H_l * 192) * 4;
          std::memcpy(dst_c, cq.data() + static_cast<size_t>(Rk.h0 * 128) * 4, qn * sizeof(float));
          std::memcpy(dst_c + qn, ck.data() + static_cast<size_t>(Rk.h0 * 384) * 4, kn * sizeof(float));
          std::memcpy(dst_c + qn + kn, cv.data() + static_cast<size_t>(Rk.h0 * 192) * 4, vn * sizeof(float));
          g.conv_w = upload_f32_slice(conv_local, 0, static_cast<int>(conv_local.size()));

          // CRITICAL: FITQ 1.0 stores raw A_log; engine kernel expects ssm_a = -exp(A_log)
          auto a_log = decode_fitq1_f32_host(ff, p + "attention.decay.A_log");
          if (a_log.size() < static_cast<size_t>(H_gdp)) {
            fail("mistral5 fitq1: '{}attention.decay.A_log' has {} elems, expected >= {}", p, a_log.size(), H_gdp);
          }
          for (float& v : a_log) v = -std::exp(v);
          g.ssm_a = upload_f32_slice(a_log, Rk.h0, Rk.H_l);
          g.dt_bias = upload_fitq1_f32_tensor(ff, p + "attention.decay.dt_bias", Rk.h0, Rk.H_l);
          const auto sn_full = decode_fitq1_f32_host(ff, p + "attention.o_norm.weight");
          if (static_cast<int>(sn_full.size()) == 64) {
            std::vector<float> sn_rep(static_cast<size_t>(Rk.H_l) * 64);
            for (int h = 0; h < Rk.H_l; ++h) {
              std::memcpy(sn_rep.data() + static_cast<size_t>(h) * 64, sn_full.data(), 64 * sizeof(float));
            }
            g.ssm_norm = upload_f32_slice(sn_rep, 0, Rk.H_l * 64);
          } else if (sn_full.size() >= static_cast<size_t>(H_gdp) * 64) {
            g.ssm_norm = upload_f32_slice(sn_full, Rk.h0 * 64, Rk.H_l * 64);
          } else {
            fail("mistral5 fitq1: '{}attention.o_norm.weight' has {} elements, expected 64 or {}",
                 p, sn_full.size(), H_gdp * 64);
          }
        } else {
          load_mqa_block_fitq1(ff, p, Rk, lw.mqa);
        }

        if (lw.ffn_kind == model::FfnKind::DenseReLU2) {
          lw.ffn_wr = precompute_wide_res_fitq1(ff, p, "ffn_connection", max_forget);
          lw.dense.ffn_norm = upload_fitq1_f32_tensor(ff, p + "ffn_norm.weight", 0, D);
          lw.dense.ffn_up = upload_fitq1_row_slice(ff, Rk, p + "ffn.ffn.w1.weight", Rk.f0, Rk.F_l, D, "ffn.w1");
          lw.dense.ffn_down = upload_fitq1_col_slice(ff, Rk, p + "ffn.ffn.w2.weight",
                                                     Rk.f0, Rk.F_l, dense_ff, D, "ffn.w2");
        } else if (lw.ffn_kind == model::FfnKind::MoE) {
          lw.ffn_wr = precompute_wide_res_fitq1(ff, p, "ffn_connection", max_forget);
          const auto sc_raw = decode_fitq1_f32_host(ff, p + "shortcut_moe_reader.read_logit");
          if (sc_raw.size() < 3) {
            fail("mistral5 fitq1: '{}shortcut_moe_reader.read_logit' has {} elements, expected >= 3", p, sc_raw.size());
          }
          for (int s = 0; s < 3; ++s) lw.sc_read_w[s] = host_sigmoid(sc_raw[static_cast<size_t>(s)]);
          load_moe_dense_part_fitq1(ff, p, epfx, Rk, lw.moe);
        }
      }

      Rk.output_norm = upload_fitq1_f32_tensor(ff, "norm.weight", 0, D);
      const auto ro_raw = decode_fitq1_f32_host(ff, "wide_residual_readout.read_logit");
      if (ro_raw.size() < 3) fail("mistral5 fitq1: 'wide_residual_readout.read_logit' has {} elements, expected >= 3", ro_raw.size());
      for (int s = 0; s < 3; ++s) Rk.readout_w[s] = host_sigmoid(ro_raw[static_cast<size_t>(s)]);
      const std::string head_name = ff.names().head.empty() ? "output.weight" : ff.names().head;
      Rk.lm_head = upload_fitq1_row_slice(ff, Rk, head_name, Rk.v0, Rk.V_l, D, "output");
    } else {
      for (int l = 0; l < hp.n_layer; ++l) {
        LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const std::string pfx = std::format("blk.{}.", l);
        lw.is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
        lw.mixer_idx = lw.is_gdp ? gdp_i++ : mqa_i++;
        lw.ffn_kind = ffn_kinds[static_cast<size_t>(l)];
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
          const bool gdp_step_major = (hp.arch == "nemochonk");
          if (tq->type == tk->type && tq->type == tv->type) {
            g.qkv_fused = true;
            g.qkv_gate_fused = (tq->type == tg->type);
            const uint64_t rb = row_bytes_checked(tq->type, D, "gdp_qkv");
            const uint64_t k_need_h = gdp_step_major ? static_cast<uint64_t>(H_gdp)
                                                     : static_cast<uint64_t>(Rk.h0 + Rk.H_l);
            if (static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 128ULL * rb > tq->nbytes ||
                k_need_h * 384ULL * rb > tk->nbytes ||
                k_need_h * 192ULL * rb > tv->nbytes ||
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
            VX_CK_ALLOC(cudaMalloc(&g.qkv_w.ptr, g.qkv_w.bytes));
            uint8_t* dst = static_cast<uint8_t*>(g.qkv_w.ptr);
            VX_CK(cudaMemcpy(dst, mf->tensor_data(*tq) + static_cast<size_t>(Rk.h0 * 128) * static_cast<size_t>(rb),
                             q_b, cudaMemcpyHostToDevice));
            if (gdp_step_major) {
              std::vector<uint8_t> k_tmp(k_b);
              copy_gdp_step_major_to_head_major(mf->tensor_data(*tk), k_tmp.data(),
                                                H_gdp, Rk.h0, Rk.H_l, 128, static_cast<size_t>(rb));
              VX_CK(cudaMemcpy(dst + q_b, k_tmp.data(), k_b, cudaMemcpyHostToDevice));
              std::vector<uint8_t> v_tmp(v_b);
              copy_gdp_step_major_to_head_major(mf->tensor_data(*tv), v_tmp.data(),
                                                H_gdp, Rk.h0, Rk.H_l, 64, static_cast<size_t>(rb));
              VX_CK(cudaMemcpy(dst + q_b + k_b, v_tmp.data(), v_b, cudaMemcpyHostToDevice));
            } else {
              VX_CK(cudaMemcpy(dst + q_b, mf->tensor_data(*tk) + static_cast<size_t>(Rk.h0 * 384) * static_cast<size_t>(rb),
                               k_b, cudaMemcpyHostToDevice));
              VX_CK(cudaMemcpy(dst + q_b + k_b, mf->tensor_data(*tv) + static_cast<size_t>(Rk.h0 * 192) * static_cast<size_t>(rb),
                               v_b, cudaMemcpyHostToDevice));
            }
            if (g.qkv_gate_fused) {
              VX_CK(cudaMemcpy(dst + q_b + k_b + v_b,
                               mf->tensor_data(*tg) + static_cast<size_t>(Rk.h0 * 64) * static_cast<size_t>(rb),
                               g_b, cudaMemcpyHostToDevice));
            }
          } else {
            g.qkv_fused = false;
            g.qkv_gate_fused = false;
            g.attn_q = upload_row_slice(*mf, tq, Rk.h0 * 128, Rk.H_l * 128, D, "attn_q");
            g.attn_k = gdp_step_major
                           ? upload_gdp_step_major_slice(*mf, tk, H_gdp, Rk.h0, Rk.H_l, 128, D, "attn_k")
                           : upload_row_slice(*mf, tk, Rk.h0 * 384, Rk.H_l * 384, D, "attn_k");
            g.attn_v = gdp_step_major
                           ? upload_gdp_step_major_slice(*mf, tv, H_gdp, Rk.h0, Rk.H_l, 64, D, "attn_v")
                           : upload_row_slice(*mf, tv, Rk.h0 * 192, Rk.H_l * 192, D, "attn_v");
          }
          if (!g.qkv_gate_fused) {
            g.attn_gate = upload_row_slice(*mf, tg, Rk.h0 * 64, Rk.H_l * 64, D, "attn_gate");
          }
          g.ssm_out = upload_col_slice(*mf, find_role_any(*mf, pfx, {"ssm_out", "attn_output"}),
                                       Rk.h0 * 64, Rk.H_l * 64, H_gdp * 64, D, "ssm_out");
          const auto* ta = find_role(*mf, pfx, "ssm_alpha");
          const auto* tb = find_role(*mf, pfx, "ssm_beta");
          require_linear_type(ta, "gdp ssm_alpha");
          require_linear_type(tb, "gdp ssm_beta");
          if (ta->type == tb->type) {
            g.ab_fused = true;
            const uint64_t rb = row_bytes_checked(ta->type, D, "gdp_ab");
            const uint64_t b_need_h = gdp_step_major ? static_cast<uint64_t>(H_gdp)
                                                     : static_cast<uint64_t>(Rk.h0 + Rk.H_l);
            if (static_cast<uint64_t>(Rk.h0 + Rk.H_l) * rb > ta->nbytes ||
                b_need_h * 3ULL * rb > tb->nbytes) {
              fail("mistral5: GDP alpha/beta tensor byte size too small in layer {}", l);
            }
            const size_t a_b = static_cast<size_t>(Rk.H_l) * static_cast<size_t>(rb);
            const size_t b_b = static_cast<size_t>(Rk.H_l * 3) * static_cast<size_t>(rb);
            g.ab_w.type = ta->type;
            g.ab_w.rows = Rk.H_l * 4;
            g.ab_w.cols = D;
            g.ab_w.bytes = a_b + b_b;
            VX_CK_ALLOC(cudaMalloc(&g.ab_w.ptr, g.ab_w.bytes));
            uint8_t* dst = static_cast<uint8_t*>(g.ab_w.ptr);
            VX_CK(cudaMemcpy(dst, mf->tensor_data(*ta) + static_cast<size_t>(Rk.h0) * static_cast<size_t>(rb),
                             a_b, cudaMemcpyHostToDevice));
            if (gdp_step_major) {
              std::vector<uint8_t> b_tmp(b_b);
              copy_gdp_step_major_to_head_major(mf->tensor_data(*tb), b_tmp.data(),
                                                H_gdp, Rk.h0, Rk.H_l, 1, static_cast<size_t>(rb));
              VX_CK(cudaMemcpy(dst + a_b, b_tmp.data(), b_b, cudaMemcpyHostToDevice));
            } else {
              VX_CK(cudaMemcpy(dst + a_b, mf->tensor_data(*tb) + static_cast<size_t>(Rk.h0 * 3) * static_cast<size_t>(rb),
                               b_b, cudaMemcpyHostToDevice));
            }
          } else {
            g.ab_fused = false;
            g.ssm_alpha = upload_row_slice(*mf, ta, Rk.h0, Rk.H_l, D, "ssm_alpha");
            g.ssm_beta = gdp_step_major
                             ? upload_gdp_step_major_slice(*mf, tb, H_gdp, Rk.h0, Rk.H_l, 1, D, "ssm_beta")
                             : upload_row_slice(*mf, tb, Rk.h0 * 3, Rk.H_l * 3, D, "ssm_beta");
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
          if (gdp_step_major) {
            for (int lh = 0; lh < Rk.H_l; ++lh) {
              const int gh = Rk.h0 + lh;
              for (int p = 0; p < 3; ++p) {
                const int src_base = H_gdp * 128 + (p * H_gdp + gh) * 128;
                for (int d = 0; d < 128; ++d, ++dst_c)
                  for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(src_base + d, k);
              }
            }
            for (int lh = 0; lh < Rk.H_l; ++lh) {
              const int gh = Rk.h0 + lh;
              for (int p = 0; p < 3; ++p) {
                const int src_base = H_gdp * 512 + (p * H_gdp + gh) * 64;
                for (int d = 0; d < 64; ++d, ++dst_c)
                  for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(src_base + d, k);
              }
            }
          } else {
            for (int i = 0; i < Rk.H_l * 384; ++i, ++dst_c)
              for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(H_gdp * 128 + Rk.h0 * 384 + i, k);
            for (int i = 0; i < Rk.H_l * 192; ++i, ++dst_c)
              for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(H_gdp * 512 + Rk.h0 * 192 + i, k);
          }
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
          if (const auto* tsc_r = find_role(*mf, pfx, "ffn_shortcut_wide_res_read", false)) {
            const auto sc_raw = dequant_tensor_f32_host(*mf, tsc_r);
            if (sc_raw.size() < 3) fail("mistral5: '{}ffn_shortcut_wide_res_read' has {} elements, expected >= 3", pfx, sc_raw.size());
            for (int s = 0; s < 3; ++s) lw.sc_read_w[s] = host_sigmoid(sc_raw[static_cast<size_t>(s)]);
          } else {
            const auto sc_raw = dequant_tensor_f32_host(*mf, find_role(*mf, pfx, "hc_moe_read"));
            if (sc_raw.size() < 3) fail("mistral5: '{}hc_moe_read' has {} elements, expected >= 3", pfx, sc_raw.size());
            for (int s = 0; s < 3; ++s) lw.sc_read_w[s] = sc_raw[static_cast<size_t>(s)];
          }
          load_moe_dense_part(*mf, pfx, Rk, lw.moe);
          if (!lw.moe.sc_norm) {
            fail("mistral5: trunk MoE layer {} missing ffn_shortcut_norm / ffn_pre_exp_norm", l);
          }
        }
      }

      // Global readout & vocab-sharded LM head
      Rk.output_norm = upload_f32_tensor(*mf, find_role(*mf, "", "output_norm"), 0, D);
      if (const auto* tro = find_role(*mf, "", "wide_res_readout", false)) {
        const auto ro_raw = dequant_tensor_f32_host(*mf, tro);
        if (ro_raw.size() < 3) fail("mistral5: 'wide_res_readout' has {} elements, expected >= 3", ro_raw.size());
        for (int s = 0; s < 3; ++s) Rk.readout_w[s] = host_sigmoid(ro_raw[static_cast<size_t>(s)]);
      } else {
        const auto ro_raw = dequant_tensor_f32_host(*mf, find_role(*mf, "", "hc_head_read"));
        if (ro_raw.size() < 3) fail("mistral5: 'hc_head_read' has {} elements, expected >= 3", ro_raw.size());
        for (int s = 0; s < 3; ++s) Rk.readout_w[s] = ro_raw[static_cast<size_t>(s)];
      }
      const auto* t_out = find_role(*mf, "", "output", false);
      if (!t_out) t_out = find_role(*mf, "", "token_embd");
      Rk.lm_head = upload_row_slice(*mf, t_out, Rk.v0, Rk.V_l, D, "output");
    }

    // Optional Draft-Only Group-32 Q4 Shortlist LM Head (ONLY for MTP drafting; target verify ALWAYS uses full lm_head!)
    {
      const char* dl_env = std::getenv("VX_M5_DRAFT_LM_Q4");
      int dl_mode = -1;  // -1 = auto, 0 = off, 1 = on
      if (dl_env && *dl_env) {
        std::string ds(dl_env);
        for (char& ch : ds) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (ds == "0" || ds == "off" || ds == "false") dl_mode = 0;
        else if (ds == "1" || ds == "on" || ds == "true") dl_mode = 1;
      }
      // Pack #5L: Support compact Q4 draft LM shortlist for BOTH FITQ-1.0 Plain8 AND GGML Q8_0 LM heads!
      // Cuts Mistral 5 Flash 422B draft LM HBM read 9.5x (1.61 GB -> 170 MB) while keeping target verify 100% full.
      const bool lm_supports_q4_draft =
          ((Rk.lm_head.fitq1_kind == 2) && (Rk.lm_head.fitq1_rot_out == 1) && !fitq1_mat_uses_a16(Rk.lm_head)) ||
          ((Rk.lm_head.fitq1_kind == 0) && (Rk.lm_head.type == static_cast<uint32_t>(GgmlType::Q8_0)));
      const bool can_q4_draft = (mtp_mf != nullptr) && !det_mode() && (dl_mode != 0) &&
                                lm_supports_q4_draft &&
                                ((D & 31) == 0) && (D <= 8192) &&
                                (dl_mode == 1 || V >= 65536);
      if (can_q4_draft) {
        const int target_v = std::min(V, (low_vram || D >= 5120) ? 49152 : 65536);
        std::vector<int32_t> local_ids;
        local_ids.reserve(static_cast<size_t>(target_v / std::max(1, W) + 256));
        if (!cfg.draft_vocab_ids.empty()) {
          const int take = std::min(target_v, static_cast<int>(cfg.draft_vocab_ids.size()));
          for (int i = 0; i < take; ++i) {
            const int32_t gid = cfg.draft_vocab_ids[static_cast<size_t>(i)];
            if (gid >= Rk.v0 && gid < Rk.v0 + Rk.V_l) local_ids.push_back(gid);
          }
          std::sort(local_ids.begin(), local_ids.end());
          local_ids.erase(std::unique(local_ids.begin(), local_ids.end()), local_ids.end());
        } else {
          const int hi = std::min(target_v, Rk.v0 + Rk.V_l);
          for (int gid = Rk.v0; gid < hi; ++gid) local_ids.push_back(gid);
        }
        const int v_base = static_cast<int>(local_ids.size());
        const int local_missing = std::max(0, Rk.V_l - v_base);
        const int dyn_total = std::min(2048, std::max(0, V - target_v));
        const int dyn_cap = (local_missing > 0 && dyn_total > 0)
                                ? std::min(local_missing, std::max(256, (dyn_total + W - 1) / W))
                                : 0;
        Rk.draft_lm.V_base = v_base;
        Rk.draft_lm.V_dyn_cap = dyn_cap;
        Rk.draft_lm.V_draft = v_base + dyn_cap;
        Rk.draft_lm.owner_slot = -1;
        Rk.draft_lm.owner_synced_len = 0;
        Rk.draft_lm.in_base.assign(static_cast<size_t>(Rk.V_l), 0u);
        for (int32_t gid : local_ids) {
          Rk.draft_lm.in_base[static_cast<size_t>(gid - Rk.v0)] = 1u;
        }
        Rk.draft_lm.slot_dyn.assign(static_cast<size_t>(cfg.max_requests), DraftDynRing{});
        Rk.draft_lm.slot_dyn_dirty.assign(static_cast<size_t>(cfg.max_requests), 0u);
        local_ids.resize(static_cast<size_t>(Rk.draft_lm.V_draft), -1);
        if (Rk.draft_lm.V_draft > 0) {
          VX_CK_ALLOC(cudaMalloc(&Rk.draft_lm.d_ids, static_cast<size_t>(Rk.draft_lm.V_draft) * sizeof(int32_t)));
          VX_CK_ALLOC(cudaMalloc(&Rk.draft_lm.d_q4,
                                 static_cast<size_t>(Rk.draft_lm.V_draft) * static_cast<size_t>(D >> 1)));
          VX_CK_ALLOC(cudaMalloc(&Rk.draft_lm.d_sblk,
                                 static_cast<size_t>(Rk.draft_lm.V_draft) * static_cast<size_t>(D >> 5) * sizeof(uint16_t)));
          if (Rk.draft_lm.V_dyn_cap > 0) {
            VX_CK_ALLOC(cudaHostAlloc(&Rk.draft_lm.h_sync_ids,
                                      static_cast<size_t>(Rk.draft_lm.V_dyn_cap) * sizeof(int32_t),
                                      cudaHostAllocPortable));
            std::fill_n(Rk.draft_lm.h_sync_ids, Rk.draft_lm.V_dyn_cap, -1);
          }
          VX_CK(cudaMemcpyAsync(Rk.draft_lm.d_ids, local_ids.data(),
                                static_cast<size_t>(Rk.draft_lm.V_draft) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, Rk.stream));
          build_draft_lm_rows(Rk, Rk.draft_lm.d_ids, Rk.draft_lm.V_base, 0);
          VX_CK(cudaStreamSynchronize(Rk.stream));
        }
        if (Rk.rank == 0) {
          draft_lm_enabled = true;
          draft_lm_total_v = target_v;
        }
        draft_lm_dyn_v += dyn_cap;
      }
    }

    // Optional MTP sidecar dense weights
    if (mtp_mf) {
      Rk.mtp.loaded = true;
      const std::string k_en = mtp_blk_pfx + "nextn.enorm";
      const std::string k_hn = mtp_blk_pfx + "nextn.hnorm";
      const std::string k_eh = mtp_blk_pfx + "nextn.eh_proj";
      const std::string k_shn = mtp_blk_pfx + "nextn.shared_head_norm";
      Rk.mtp.norm_e = upload_f32_tensor(
          *mtp_mf, find_role_any(*mtp_mf, "", {"mtp.norm_e", k_en.c_str()}), 0, D);
      Rk.mtp.norm_h = upload_f32_tensor(
          *mtp_mf, find_role_any(*mtp_mf, "", {"mtp.norm_h", k_hn.c_str()}), 0, D);
      Rk.mtp.proj = upload_row_slice(
          *mtp_mf, find_role_any(*mtp_mf, "", {"mtp.proj", k_eh.c_str()}), 0, D, 2 * D, "mtp.proj");
      load_mqa_block(*mtp_mf, mtp_blk_pfx, Rk, Rk.mtp.mqa);
      load_moe_dense_part(*mtp_mf, mtp_blk_pfx, Rk, Rk.mtp.moe);
      Rk.mtp.final_norm = upload_f32_tensor(
          *mtp_mf, find_role_any(*mtp_mf, "", {"mtp.norm", k_shn.c_str(), "output_norm"}), 0, D);
    }

    // Allocate per-slot state pools (7-mode KvMode: F32, F16, K32V16, Int8, K16V8, K8V4, Q4; VRAM or zero-copy RAM KV)
    const size_t idx_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);
    const size_t kv_tot_elems = static_cast<size_t>(cfg.max_requests) * n_mqa * cfg.max_context * 256ULL;
    const size_t kv_k_b = kv_k_span_bytes(cfg.kv_mode, kv_tot_elems);
    const size_t kv_v_b = kv_v_span_bytes(cfg.kv_mode, kv_tot_elems);
    const size_t kv_k_scale_b = kv_k_scale_span_bytes(cfg.kv_mode, kv_tot_elems);
    const size_t kv_v_scale_b = kv_v_scale_span_bytes(cfg.kv_mode, kv_tot_elems);
    const size_t idx_k_b = static_cast<size_t>(cfg.max_requests) * n_mqa * cfg.max_context * 128ULL * idx_eb;
    const size_t mtp_kv_elems = mtp_mf ? (static_cast<size_t>(cfg.max_requests) * cfg.max_context * 256ULL) : 0ULL;
    const size_t mtp_k_b = mtp_mf ? kv_k_span_bytes(mtp_kv_mode, mtp_kv_elems) : 0ULL;
    const size_t mtp_v_b = mtp_mf ? kv_v_span_bytes(mtp_kv_mode, mtp_kv_elems) : 0ULL;
    const size_t mtp_ks_b = mtp_mf ? kv_k_scale_span_bytes(mtp_kv_mode, mtp_kv_elems) : 0ULL;
    const size_t mtp_vs_b = mtp_mf ? kv_v_scale_span_bytes(mtp_kv_mode, mtp_kv_elems) : 0ULL;
    const size_t mtp_ix_b = mtp_mf ? (static_cast<size_t>(cfg.max_requests) * cfg.max_context * 128ULL * idx_eb) : 0ULL;
    const size_t total_kv_b = kv_k_b + kv_v_b + kv_k_scale_b + kv_v_scale_b + idx_k_b +
                              mtp_k_b + mtp_v_b + mtp_ks_b + mtp_vs_b + mtp_ix_b;

    VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_S, static_cast<size_t>(cfg.max_requests) * n_gdp * Rk.H_l * 64 * 128 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_conv, static_cast<size_t>(cfg.max_requests) * n_gdp * 3 * Rk.H_l * 704 * sizeof(float)));

    const KvRamPolicy eff_kvr = resolve_effective_kv_ram_policy(cfg.kv_ram_policy, cfg.kv_ram);
    bool use_ram_kv = (eff_kvr == KvRamPolicy::ForceOn);
    const bool ram_kv_disallowed = (eff_kvr == KvRamPolicy::ForceOff);
    if (!use_ram_kv && !ram_kv_disallowed) {
      size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
        // Auto-spill MQA KV to mapped pinned RAM if keeping it in VRAM leaves < 1.25 GiB for activations & experts.
        if (free_b < total_kv_b + (1280ULL << 20)) {
          use_ram_kv = true;
          if (Rk.rank == 0) {
            std::fprintf(stderr, "mistral5: [KV-RAM] auto-spilling %.1f MiB MQA KV cache to zero-copy pinned host RAM (free VRAM %.2f GiB)\n",
                         static_cast<double>(total_kv_b) / (1024.0 * 1024.0),
                         static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
          }
        }
      }
    }
    auto alloc_kv_buf = [&](void*& host_out, void*& dev_out, size_t bytes) {
      if (bytes == 0) return;
      if (use_ram_kv) {
        VX_CK_ALLOC(cudaHostAlloc(&host_out, bytes, cudaHostAllocPortable | cudaHostAllocMapped));
        VX_CK(cudaHostGetDevicePointer(&dev_out, host_out, 0));
      } else {
        VX_CK_ALLOC(cudaMalloc(&dev_out, bytes));
      }
    };
    Rk.kv_in_ram = use_ram_kv;
    alloc_kv_buf(Rk.h_kv_k_ram, Rk.d_kv_k, kv_k_b);
    alloc_kv_buf(Rk.h_kv_v_ram, Rk.d_kv_v, kv_v_b);
    alloc_kv_buf(Rk.h_kv_k_scale_ram, Rk.d_kv_k_scale, kv_k_scale_b);
    alloc_kv_buf(Rk.h_kv_v_scale_ram, Rk.d_kv_v_scale, kv_v_scale_b);
    alloc_kv_buf(Rk.h_idx_k_ram, Rk.d_idx_k, idx_k_b);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_h_final, static_cast<size_t>(cfg.max_requests) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_h_mtp, static_cast<size_t>(cfg.max_requests) * D * sizeof(float)));
    if (mtp_mf) {
      alloc_kv_buf(Rk.h_mtp_kv_k_ram, Rk.d_mtp_kv_k, mtp_k_b);
      alloc_kv_buf(Rk.h_mtp_kv_v_ram, Rk.d_mtp_kv_v, mtp_v_b);
      alloc_kv_buf(Rk.h_mtp_kv_k_scale_ram, Rk.d_mtp_kv_k_scale, mtp_ks_b);
      alloc_kv_buf(Rk.h_mtp_kv_v_scale_ram, Rk.d_mtp_kv_v_scale, mtp_vs_b);
      alloc_kv_buf(Rk.h_mtp_idx_k_ram, Rk.d_mtp_idx_k, mtp_ix_b);
      // Speculative verify temporary state pools (compact 580-float replay saves ~79-630 MB while enabling chains up to 12!)
      Rk.max_ver_chains = std::max(1, std::min({cfg.max_requests, low_vram ? 1 : 8, std::max(1, Rk.buf_rows / kMaxVerifyChain)}));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_ver_replay,
                             static_cast<size_t>(Rk.max_ver_chains) * kMaxVerifyChain * n_gdp * Rk.H_l * kern::kGdpReplayFloats * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_qkv_ver,
                             static_cast<size_t>(Rk.max_ver_chains) * kMaxVerifyChain * n_gdp * Rk.H_l * 704 * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_h_final_ver,
                             static_cast<size_t>(Rk.max_ver_chains) * kMaxVerifyChain * D * sizeof(float)));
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
    // Pre-allocate bounded tiled DSA sparse scratch and WY GDP workspace BEFORE auto expert VRAM budgeting
    // so long-context prefill/decode never fails with mid-run cudaMalloc OOM.
    if ((n_mqa > 0 || mtp_mf) && cfg.max_context > idx_topk) {
      const auto dsa_ws = plan::mistral5_dsa_ws_shape(cfg.max_context, br, idx_topk);
      Rk.dsa_scores_rows_cap = dsa_ws.tile_rows;
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_scores, dsa_ws.scores_bytes));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_topk, dsa_ws.topk_bytes));
    }
    if (n_gdp > 0 && br > 8 && !det_mode()) {
      const size_t wy_n = kern::m5_gdp_wy_workspace_floats(br, Rk.H_l);
      VX_CK_ALLOC(cudaMalloc(&Rk.d_wy_ws, wy_n * sizeof(float)));
      Rk.wy_ws_floats = wy_n;
    }
    const int max_ver_rows = std::max(0, Rk.max_ver_chains * kMaxVerifyChain);
    const int max_dec_rows = std::max({cfg.max_rows, 64, max_ver_rows});
    Rk.split_attn_slots = std::max<size_t>(static_cast<size_t>(max_dec_rows) * 16ULL,
                                           static_cast<size_t>(br));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_split_attn, Rk.split_attn_slots * static_cast<size_t>(Rk.Q_l) * 258ULL * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ff_h, static_cast<size_t>(br) * std::max(Rk.F_l, Rk.SF_l) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_router_logits, static_cast<size_t>(br) * max_E * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_top_w, static_cast<size_t>(br) * K_top * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_in, static_cast<size_t>(br) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_norm, static_cast<size_t>(br) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_u_routed, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_h_final, static_cast<size_t>(br) * D * sizeof(float)));
    if (mtp_mf) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_cat, static_cast<size_t>(br) * 2 * D * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_x, static_cast<size_t>(br) * D * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_res, static_cast<size_t>(br) * D * sizeof(float)));
    }
    const size_t ar_elems = static_cast<size_t>(br) * (D_lat + D);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_buf, ar_elems * sizeof(float)));
    if (W > 1) {
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f16[p], ar_elems * sizeof(__half)));
        if (cfg.exact_mode || cfg.reproducible) {
          VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f32[p], ar_elems * sizeof(float)));
        }
      }
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_ar_buf, ar_elems * sizeof(float), cudaHostAllocPortable));
    }
    if (!mf->is_fitq() || mtp_mf) {
      const int max_k_q8 = std::max({D, D_lat, Rk.F_l, Rk.SF_l, Rk.Q_l * 256, Rk.H_l * 64, 2 * D});
      VX_CK_ALLOC(cudaMalloc(&Rk.d_q8_x, static_cast<size_t>(br) * static_cast<size_t>((max_k_q8 + 31) / 32) * 36));
    }

    // MoE grouped FITQ-128 / FITQ 1.0 / standard GGUF scratch (lean cell_tmp lets FITQ 1.0 use 4096-cell batches!).
    size_t cap_vf = 0, cap_vt = 0;
    (void)cudaMemGetInfo(&cap_vf, &cap_vt);
    const bool big_vram_m5 = (!low_vram && cap_vt >= (64ULL << 30));
    const int cap_limit = low_vram ? (mf->is_fitq() ? 4096 : 2560)
                                   : ((br >= 2048 && big_vram_m5) ? 40960
                                      : ((br > 1024 && W >= 4) ? 20480 : 10240));
    Rk.max_cells_cap = std::min(br * K_top, cap_limit);
    Rk.det_cells_cap = std::min(Rk.max_cells_cap, 64 * K_top);
    if (!mf->is_fitq() || mtp_mf) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_z_xq, static_cast<size_t>(br) * (D_lat >> 7) * sizeof(kern::FitqAct128)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_hq, static_cast<size_t>(Rk.max_cells_cap) * ((max_exp_ff + 127) >> 7) * sizeof(kern::FitqAct128)));
    }
    bool any_fitq1_rot1 = false;
    if (mf->is_fitq() && mf->fitq()) {
      for (const auto& rec : mf->fitq()->records()) {
        if ((rec.kind == fitq::StorageKind::Packed || rec.kind == fitq::StorageKind::Plain8) && rec.rot_in <= 1) {
          any_fitq1_rot1 = true;
          break;
        }
      }
    }
    const bool need_fitq1_a16 = cfg.exact_mode || fitq1_force_a16 || any_fitq1_rot1;
    if (need_fitq1_a16 || (mf->is_fitq() && D_lat > 8192)) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_z_rot_f32, static_cast<size_t>(br) * D_lat * sizeof(float)));
    }
    if (need_fitq1_a16 || (mf->is_fitq() && max_exp_ff > 8192)) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h_rot, static_cast<size_t>(Rk.max_cells_cap) * max_exp_ff * sizeof(float)));
    }
    if (mf->is_fitq()) {
      const int max_k_fitq1 = std::max({D, D_lat, Rk.F_l, Rk.SF_l, Rk.Q_l * 256, Rk.H_l * 64, 2 * D});
      VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_i8, static_cast<size_t>(br) * static_cast<size_t>(max_k_fitq1)));
      VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_scale, static_cast<size_t>(br) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_sum, static_cast<size_t>(br) * sizeof(int32_t)));
      if (need_fitq1_a16 || max_k_fitq1 > 8192) {
        VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_rot_f32,
                               static_cast<size_t>(br) * static_cast<size_t>(max_k_fitq1) * sizeof(float)));
      }
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_act_up, static_cast<size_t>(max_E) * sizeof(fitq1::Fitq1ExpertDesc)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_act_dn, static_cast<size_t>(max_E) * sizeof(fitq1::Fitq1ExpertDesc)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_z_i8, static_cast<size_t>(br) * static_cast<size_t>(D_lat)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_z_scale, static_cast<size_t>(br) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_z_sum, static_cast<size_t>(br) * sizeof(int32_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_exp_i8, static_cast<size_t>(Rk.max_cells_cap) * static_cast<size_t>(max_exp_ff)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_exp_scale, static_cast<size_t>(Rk.max_cells_cap) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_exp_sum, static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t)));
      // Fused 128x64 & 128x128 MoE IMMA kernels (sm_75+) never touch d_fitq1_cell_tmp when !need_fitq1_a16 && !reproducible && (D_lat%128==0).
      const bool rk_sm80_ok = vx::gpu::device_arch_traits(Rk.dev).cc >= 75;
      const int cell_tmp_cap =
          (!rk_sm80_ok || need_fitq1_a16 || cfg.reproducible || (D_lat & 127) != 0) ? Rk.max_cells_cap : Rk.det_cells_cap;
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_cell_tmp,
                             static_cast<size_t>(cell_tmp_cap) * static_cast<size_t>(D_lat) * sizeof(float)));
      for (int ms = 0; ms < RankCtx::kMetaSlots; ++ms) {
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_fitq1_act_up[ms], static_cast<size_t>(max_E) * sizeof(fitq1::Fitq1ExpertDesc),
                                  cudaHostAllocPortable));
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_fitq1_act_dn[ms], static_cast<size_t>(max_E) * sizeof(fitq1::Fitq1ExpertDesc),
                                  cudaHostAllocPortable));
      }
    } else if (draft_lm_enabled || Rk.draft_lm.d_q4 != nullptr) {
      // Pack #5L: Compact INT8 activation scratch for GGML Q8_0-backed Q4 MTP draft LM head (~96 KB).
      VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_i8, static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(D)));
      VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_scale, static_cast<size_t>(kLl8MaxRows) * sizeof(float)));
    }
    // Pack #5A: kMetaSlots-entry pinned host metadata ring for ALL models (zero-stall async H2D for FITQ1 & GGUF MoE!)
    for (int ms = 0; ms < RankCtx::kMetaSlots; ++ms) {
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ptrs_up[ms], static_cast<size_t>(max_E) * sizeof(uint64_t),
                                cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ptrs_down[ms], static_cast<size_t>(max_E) * sizeof(uint64_t),
                                cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ff_active[ms], static_cast<size_t>(max_E) * sizeof(int32_t),
                                cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_starts[ms], static_cast<size_t>(max_E + 1) * sizeof(int32_t),
                                cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_row[ms], static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t),
                                cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_w[ms], static_cast<size_t>(Rk.max_cells_cap) * sizeof(float),
                                cudaHostAllocPortable));
      Rk.meta_h2d_inflight[ms] = false;
    }
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h, static_cast<size_t>(Rk.max_cells_cap) * max_exp_ff * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_out, static_cast<size_t>(Rk.det_cells_cap) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_all_cell_row, static_cast<size_t>(Rk.det_cells_cap) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_order, static_cast<size_t>(Rk.det_cells_cap) * sizeof(int32_t)));
    for (int os = 0; os < RankCtx::kOrderedMetaSlots; ++os) {
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_all_cell_row[os],
                                static_cast<size_t>(Rk.det_cells_cap) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_order[os],
                                static_cast<size_t>(Rk.det_cells_cap) * sizeof(int32_t), cudaHostAllocPortable));
    }
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_up, static_cast<size_t>(max_E) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_down, static_cast<size_t>(max_E) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_starts, static_cast<size_t>(max_E + 1) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_row, static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_w, static_cast<size_t>(Rk.max_cells_cap) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_counts, 2 * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ff_active, static_cast<size_t>(max_E) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ll8_epoch, sizeof(uint32_t)));
    const uint32_t init_ll8_epoch = 1u;
    VX_CK(cudaMemcpy(Rk.d_ll8_epoch, &init_ll8_epoch, sizeof(uint32_t), cudaMemcpyHostToDevice));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_row_bars, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5RowBar)));
    VX_CK(cudaMemset(Rk.d_row_bars, 0, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5RowBar)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_val, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_idx, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_se, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(float)));

    VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_ids, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_pos_ids, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_slots, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_offs, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_lens, static_cast<size_t>(br) * sizeof(int32_t)));

    // Logits & zero-copy GPU Top-K / grammar / penalty scratch (lean on <= 14 GiB GPUs)
    Rk.logits_rows_cap = std::min(br, low_vram ? 4 : 16);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_logits, static_cast<size_t>(Rk.logits_rows_cap) * Rk.V_l * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_val, static_cast<size_t>(br) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_idx, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_se, static_cast<size_t>(br) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mask_words,
                           static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(mask_stride_words) * sizeof(uint32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_pen_desc, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5PenaltyDesc)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_vals, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_ids, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_cnt, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_temp_probe_tok, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_temp_max, static_cast<size_t>(kLl8MaxRows) * sizeof(double)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_temp_se, static_cast<size_t>(kLl8MaxRows) * sizeof(double)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_temp_pval, static_cast<size_t>(kLl8MaxRows) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_trace7, 7 * sizeof(float)));
    kern::m5_hopper_prewarm_q8_smem(Rk.dev, Rk.stream);

    cudaDeviceProp map_prop{};
    Rk.can_map_host =
        (cudaGetDeviceProperties(&map_prop, Rk.dev) == cudaSuccess && map_prop.canMapHostMemory != 0);
    const unsigned top_hflags = cudaHostAllocPortable | (Rk.can_map_host ? cudaHostAllocMapped : 0u);
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t), top_hflags));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_w, static_cast<size_t>(br) * K_top * sizeof(float), top_hflags));
    if (Rk.can_map_host) {
      void *p_ids = nullptr, *p_w = nullptr, *p_rf = nullptr, *p_zf = nullptr;
      if (cudaHostAlloc(&Rk.h_router_flag, 64, top_hflags) == cudaSuccess &&
          cudaHostAlloc(&Rk.h_z_flag, 64, top_hflags) == cudaSuccess &&
          cudaMalloc(&Rk.d_router_seq, sizeof(uint32_t)) == cudaSuccess &&
          cudaMalloc(&Rk.d_z_seq, sizeof(uint32_t)) == cudaSuccess &&
          cudaMemset(Rk.d_router_seq, 0, sizeof(uint32_t)) == cudaSuccess &&
          cudaMemset(Rk.d_z_seq, 0, sizeof(uint32_t)) == cudaSuccess &&
          cudaHostGetDevicePointer(&p_ids, Rk.h_top_ids, 0) == cudaSuccess &&
          cudaHostGetDevicePointer(&p_w, Rk.h_top_w, 0) == cudaSuccess &&
          cudaHostGetDevicePointer(&p_rf, Rk.h_router_flag, 0) == cudaSuccess &&
          cudaHostGetDevicePointer(&p_zf, Rk.h_z_flag, 0) == cudaSuccess) {
        std::memset(Rk.h_router_flag, 0, 64);
        std::memset(Rk.h_z_flag, 0, 64);
        Rk.d_top_ids_mapped = static_cast<int32_t*>(p_ids);
        Rk.d_top_w_mapped = static_cast<float*>(p_w);
        Rk.d_router_flag = static_cast<uint32_t*>(p_rf);
        Rk.d_z_flag = static_cast<uint32_t*>(p_zf);
        Rk.router_seq_expected = 0;
        Rk.z_seq_expected = 0;
        Rk.mapped_handoff_ok = true;
      } else {
        (void)cudaGetLastError();
        if (Rk.h_router_flag) { cudaFreeHost(Rk.h_router_flag); Rk.h_router_flag = nullptr; }
        if (Rk.h_z_flag) { cudaFreeHost(Rk.h_z_flag); Rk.h_z_flag = nullptr; }
        free_dev(reinterpret_cast<void*&>(Rk.d_router_seq));
        free_dev(reinterpret_cast<void*&>(Rk.d_z_seq));
        Rk.mapped_handoff_ok = false;
      }
    }
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_val, static_cast<size_t>(br) * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_idx, static_cast<size_t>(br) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_se, static_cast<size_t>(br) * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_vals, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_ids, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_cnt, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_temp_probe_tok, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_temp_max, static_cast<size_t>(kLl8MaxRows) * sizeof(double), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_temp_se, static_cast<size_t>(kLl8MaxRows) * sizeof(double), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_temp_pval, static_cast<size_t>(kLl8MaxRows) * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_logits_row_pinned, static_cast<size_t>(Rk.V_l) * sizeof(float), cudaHostAllocPortable));
  }

  void compute_rank_vram_budget(const RankCtx& Rk, uint64_t& out_vram_free,
                                uint64_t& out_margin_b, uint64_t& out_budget) const {
    VX_CK(cudaSetDevice(Rk.dev));
    size_t vram_free = 0, vram_total = 0;
    VX_CK(cudaMemGetInfo(&vram_free, &vram_total));
    uint64_t margin_b = static_cast<uint64_t>(std::max(0.25, cfg.vram_margin_gb) * 1e9);
#if defined(CX_ARCH_PACK_BLACKWELL) || defined(CX_ARCH_PACK_HOPPER)
    if (!cfg.vram_margin_explicit) {
      int cc_maj = 0;
      (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, Rk.dev);
      if (cc_maj >= 9) {
        // Pack #5G / Hopper sm_90a: Reserve >= 640 MiB headroom on Hopper & Blackwell so cuBLAS Hopper WGMMA
        // (w_f16/x_f16) and Blackwell MXFP8/FP4 scratch allocations NEVER silently OOM and fall back to slow IMMA!
        margin_b = std::max<uint64_t>(margin_b, 640ULL << 20);
      }
    }
#endif
#ifdef _WIN32
    if (vram_total > 0) {
      int is_tcc = 0;
      if (cudaDeviceGetAttribute(&is_tcc, cudaDevAttrTccDriver, Rk.dev) == cudaSuccess && is_tcc == 0) {
        const size_t raw_free = vram_free;
        const size_t dev_used = (vram_total > raw_free) ? (vram_total - raw_free) : 0;
        const size_t wddm_cap = gpu::wddm_proc_cap_bytes(vram_total, false);
        const size_t cap_left = (wddm_cap > dev_used) ? (wddm_cap - dev_used) : 0;
        vram_free = std::min(vram_free, cap_left);
        char pci_bus[32] = {};
        if (cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), Rk.dev) == cudaSuccess) {
          const uint64_t nvml_free = plan::nvml_phys_free_bytes_for_pci(pci_bus);
          if (nvml_free > 0) vram_free = std::min<size_t>(vram_free, static_cast<size_t>(nvml_free));
        }
        const uint64_t wddm_clamped = (raw_free > vram_free) ? static_cast<uint64_t>(raw_free - vram_free) : 0ULL;
        if (!cfg.vram_margin_explicit) {
          // Windows WDDM enforces a per-process dedicated GPU memory budget (~85-90% of VRAM minus DWM); credit
          // wddm_clamped already removed by wddm_proc_cap/NVML down to a post-allocation floor (>= 256 MiB) so we
          // neither double-deduct nor demote lm_head/GDP weights to Shared GPU Memory over PCIe.
          uint64_t post_floor = 256ULL << 20;
          if (const char* s_pm = std::getenv("VX_WDDM_POST_MARGIN_MB"); s_pm && *s_pm) {
            const double pm = std::atof(s_pm);
            if (std::isfinite(pm) && pm > 0.0 && pm <= 1e6) post_floor = static_cast<uint64_t>(pm * 1e6);
          }
          const uint64_t wddm_min =
              std::min<uint64_t>(1150ULL << 20, std::max<uint64_t>(800ULL << 20, vram_total / 12ULL));
          const uint64_t target_margin = std::max(margin_b, wddm_min);
          margin_b = (target_margin > wddm_clamped) ? std::max(post_floor, target_margin - wddm_clamped) : post_floor;
        }
      } else {
        (void)cudaGetLastError();
      }
    }
#endif
    // Part of the margin (not only of the budget) so the explicit super-chunk cap leaves it free as well.
    if (Rk.rank == 0) margin_b += static_cast<uint64_t>(cfg.vision_reserve_mb) << 20;
    uint64_t budget = (vram_free > margin_b) ? (vram_free - margin_b) : 0ULL;
    if (cfg.expert_vram_gb >= 0.0) {
      const uint64_t cap = static_cast<uint64_t>(cfg.expert_vram_gb * 1e9);
      budget = std::min(budget, cap);
    }
    out_vram_free = static_cast<uint64_t>(vram_free);
    out_margin_b = margin_b;
    out_budget = budget;
  }

  void compute_rank_expert_totals(const RankCtx& Rk, uint64_t& out_total_need,
                                  size_t& out_max_up_b, size_t& out_max_dn_b) const {
    out_total_need = 0;
    out_max_up_b = 0;
    out_max_dn_b = 0;
    auto acc_moe = [&](const MoeLayerWeights& m) {
      out_max_up_b = std::max(out_max_up_b, m.up_exp_bytes);
      out_max_dn_b = std::max(out_max_dn_b, m.down_exp_bytes);
      if (m.is_fitq1) {
        for (int le = 0; le < m.E_l; ++le) {
          out_total_need += m.fitq1_up_meta[static_cast<size_t>(le)].blob_bytes +
                            m.fitq1_dn_meta[static_cast<size_t>(le)].blob_bytes;
        }
      } else if (m.is_ragged && m.gguf_up_off.size() > static_cast<size_t>(m.e0 + m.E_l) &&
                 m.gguf_dn_off.size() > static_cast<size_t>(m.e0 + m.E_l)) {
        out_total_need += (m.gguf_up_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_up_off[static_cast<size_t>(m.e0)]) +
                          (m.gguf_dn_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_dn_off[static_cast<size_t>(m.e0)]);
      } else {
        out_total_need += static_cast<uint64_t>(m.E_l) * (m.up_exp_bytes + m.down_exp_bytes);
      }
    };
    for (int l = 0; l < hp.n_layer; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
        acc_moe(Rk.layers[static_cast<size_t>(l)].moe);
      }
    }
    if (Rk.mtp.loaded) acc_moe(Rk.mtp.moe);
  }

  int compute_rank_stage_slots(uint64_t budget, size_t max_up_b, size_t max_dn_b,
                               uint64_t& out_stage_bytes) const {
    int per_buf = low_vram ? 8 : 16;
    while (per_buf > 2 &&
           static_cast<uint64_t>(2 * per_buf) * (max_up_b + max_dn_b) > std::max<uint64_t>(budget / 4, 32ULL << 20)) {
      per_buf /= 2;
    }
    out_stage_bytes = static_cast<uint64_t>(2 * per_buf) * (max_up_b + max_dn_b);
    return per_buf;
  }

  void compute_super_chunk_row_bytes(uint64_t& out_stream_row_b, uint64_t& out_total_row_b) const {
    out_stream_row_b = static_cast<uint64_t>(3 * D) * sizeof(float);
    const uint64_t z_row_b = mf->is_fitq()
                                 ? (static_cast<uint64_t>(D_lat) * (sizeof(int8_t) + sizeof(float)) +
                                    sizeof(float) + sizeof(int32_t))
                                 : (static_cast<uint64_t>(D_lat) * 2ULL * sizeof(float) +
                                    (super_needs_q8 ? static_cast<uint64_t>(D_lat >> 7) * sizeof(kern::FitqAct128) : 0ULL));
    out_total_row_b = out_stream_row_b + z_row_b;
  }

  int plan_rank_super_chunk_cap(const RankCtx& Rk) const {
    if (det_mode() || fitq1_force_a16 || trace_on || cfg.max_context <= Rk.buf_rows) return 0;
    for (const auto& lw : Rk.layers) {
      if (lw.ffn_kind == model::FfnKind::MoE && lw.moe.is_fitq1 &&
          (lw.moe.fitq1_up_rot_in <= 1 || lw.moe.fitq1_dn_has_rot1)) {
        return 0;
      }
    }
    uint64_t total_need = 0;
    size_t max_up_b = 0, max_dn_b = 0;
    compute_rank_expert_totals(Rk, total_need, max_up_b, max_dn_b);
    if (total_need == 0) return 0;
    uint64_t vram_free = 0, margin_b = 0, budget = 0;
    compute_rank_vram_budget(Rk, vram_free, margin_b, budget);

    int env_super = -1;  // -1 = auto, 0 = disabled, >0 = explicit row cap
    if (const char* se = std::getenv("VX_M5_SUPER_CHUNK"); se && *se) {
      std::string ss(se);
      for (char& c : ss) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      if (ss == "0" || ss == "off" || ss == "false") env_super = 0;
      else if (ss != "auto") {
        const int v = std::atoi(se);
        env_super = (v > 0) ? v : 0;
      }
    }
    if (env_super == 0) return 0;

    const int br = Rk.buf_rows;
    uint64_t stream_row_b = 0, row_b = 0;
    compute_super_chunk_row_bytes(stream_row_b, row_b);
    const uint64_t existing_stream_b = static_cast<uint64_t>(br) * stream_row_b;
    const int align_step = std::max(1, std::min(cfg.prefill_chunk, 512));

    // 100%-resident MoE rank with ample VRAM slack: unlock Layer-First SuperChunk-Auto strictly inside
    // slack minus 768 MiB cushion so 100% VRAM residency & CUDA Graphs are untouched while 4K..32K prefill
    // amortizes expert weight reads across M_ridge * E / K_top tokens!
    if (total_need <= budget) {
      const uint64_t slack = budget - total_need;
      constexpr uint64_t kResReserve = 768ULL << 20;
      if (slack <= kResReserve) return 0;
      const uint64_t free_for_super = slack - kResReserve;
      const uint64_t avail_cap = (env_super > 0)
                                     ? free_for_super
                                     : std::min<uint64_t>(free_for_super, 3072ULL << 20);
      const int hard_max = std::min(cfg.max_context, (env_super > 0) ? std::min(env_super, 32768) : 32768);
      int vram_cand = static_cast<int>(std::min<uint64_t>(
          static_cast<uint64_t>(hard_max), (avail_cap + existing_stream_b) / std::max<uint64_t>(1ULL, row_b)));
      vram_cand = (vram_cand / align_step) * align_step;
      if (env_super > 0 || mf->is_fitq()) {
        return (vram_cand >= 2 * cfg.prefill_chunk && vram_cand > br) ? vram_cand : 0;
      }
      cudaDeviceProp rp{};
      (void)cudaGetDeviceProperties(&rp, Rk.dev);
      vx::plan::SuperChunkPlanInput sc_in{};
      sc_in.cc_major = rp.major;
      sc_in.cc_minor = rp.minor;
      sc_in.sm_count = rp.multiProcessorCount;
      sc_in.vram_total_bytes = static_cast<uint64_t>(rp.totalGlobalMem);
      sc_in.vram_free_bytes = free_for_super;
      sc_in.integrated = (rp.integrated != 0);
      sc_in.weight_bpw = 4.5;
      sc_in.n_experts = std::max(1, hp.n_expert);
      sc_in.top_k = std::max(1, hp.n_expert_used);
      sc_in.min_chunk = std::max(1024, 2 * cfg.prefill_chunk);
      sc_in.max_chunk = hard_max;
      sc_in.vram_max_chunk = vram_cand;
      sc_in.align = align_step;
      const int cand = vx::plan::plan_moe_super_chunk(sc_in).chunk;
      return (cand >= 2 * cfg.prefill_chunk && cand > br) ? cand : 0;
    }

    uint64_t stage_b = 0;
    (void)compute_rank_stage_slots(budget, max_up_b, max_dn_b, stage_b);
    const uint64_t rem_budget = (budget > stage_b) ? (budget - stage_b) : 0ULL;
    // Pack #5A+: Scale auto super-chunk VRAM cap to 1600 MiB on heavy-offload (>50% RAM) models like
    // Flash-422B (D=6144, row_b ~86 KB) so 16K prefill sweeps 210 GB offloaded experts ONCE instead of 3x!
    const uint64_t auto_super_cap = (total_need > 2ULL * rem_budget) ? (1600ULL << 20) : (760ULL << 20);
    uint64_t auto_cap = std::min<uint64_t>((rem_budget * 17ULL) / 100ULL, auto_super_cap);
    // Pack #5A + C5-4: 16896 default ceiling for <=16K; unlock 32768 single-sweep when max_context > 16896
    // and offload > 2x budget (e.g. Flash-422B on 2x32 GB: cuts 32K PCIe MoE streaming in HALF at 0 B cost for <=16K!).
    int auto_hard_max = 16896;
    if (env_super < 0 && cfg.max_context > 16896 && total_need > rem_budget * 2ULL && rem_budget >= (5ULL << 30)) {
      const uint64_t cap_pct = (total_need > rem_budget * 6ULL) ? 40ULL : 22ULL;
      auto_cap = std::min<uint64_t>((rem_budget * cap_pct) / 100ULL, 3000ULL << 20);
      auto_hard_max = 32768;
    } else if (env_super < 0 && total_need > rem_budget * 6ULL) {
      auto_cap = std::min<uint64_t>((rem_budget * 32ULL) / 100ULL, 1280ULL << 20);
    }
    uint64_t avail_cap = (env_super > 0)
                             ? ((vram_free > margin_b + stage_b) ? (vram_free - margin_b - stage_b) : 0ULL)
                             : auto_cap;
    if (env_super < 0 && total_need > rem_budget) {
      const uint64_t offload_b = total_need - rem_budget;
      // On high-residency (>75% VRAM) setups (e.g. 2x3090 at 93-98% VRAM), keep super-chunk lean so
      // we do not evict hundreds of MB of hot experts just to cache a tiny ~10-20 expert offload tail!
      if (offload_b * 4ULL < total_need) {
        avail_cap = std::min<uint64_t>(avail_cap, std::min<uint64_t>(offload_b / 4ULL, 200ULL << 20));
      }
    }
    const int hard_max = std::min(cfg.max_context, (env_super > 0) ? std::min(env_super, 32768) : auto_hard_max);
    int cand = static_cast<int>(std::min<uint64_t>(
        static_cast<uint64_t>(hard_max), (avail_cap + existing_stream_b) / std::max<uint64_t>(1ULL, row_b)));
    cand = (cand / align_step) * align_step;
    return (cand >= 2 * cfg.prefill_chunk && cand > br) ? cand : 0;
  }

  void load_rank_experts(RankCtx& Rk, int target_super_cap, uint64_t world_avail_ram,
                         uint64_t& out_total_bytes, uint64_t& out_res_bytes,
                         bool& out_any_offload, bool& out_use_mmap_offload) {
    VX_CK(cudaSetDevice(Rk.dev));
    struct MoeRef {
      const gguf::ModelFiles* src_mf;
      std::string pfx;
      MoeLayerWeights* m;
      int layer_idx;
      int moe_idx;
      bool is_mtp;
    };
    std::vector<MoeRef> refs;
    int moe_seq = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
        refs.push_back({mf, std::format("blk.{}.", l), &Rk.layers[static_cast<size_t>(l)].moe, l, moe_seq++, false});
      }
    }
    if (Rk.mtp.loaded) {
      refs.push_back({mtp_mf.get(), mtp_blk_pfx, &Rk.mtp.moe, -1, -1, true});
    }
    out_total_bytes = 0;
    out_res_bytes = 0;
    out_any_offload = false;
    out_use_mmap_offload = false;
    if (refs.empty()) return;

    size_t max_up_b = 0, max_dn_b = 0;
    uint64_t total_need = 0;
    compute_rank_expert_totals(Rk, total_need, max_up_b, max_dn_b);
    out_total_bytes = total_need;

    uint64_t vram_free = 0, margin_b = 0, budget = 0;
    compute_rank_vram_budget(Rk, vram_free, margin_b, budget);

    const bool need_offload = (total_need > budget);
    if (need_offload) {
      // Double-buffered staging pool for S3 pulls (leaner 2x8 cap on <= 14 GiB GPUs to maximize VRAM expert residency)
      uint64_t stage_b = 0;
      const int per_buf = compute_rank_stage_slots(budget, max_up_b, max_dn_b, stage_b);
      Rk.stage_slots_per_buf = per_buf;
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_up[p], static_cast<size_t>(per_buf) * max_up_b));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_down[p], static_cast<size_t>(per_buf) * max_dn_b));
      }
      if (pack5j_nm_down && max_dn_b > 0) {
        const size_t tr_b = static_cast<size_t>(per_buf) * max_dn_b;
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_down_tr, tr_b));
        stage_b += tr_b;
      }
      budget = (budget > stage_b) ? (budget - stage_b) : 0ULL;
    }

    // Dynamic Layer-First Super-Chunk Prefill reservation (ONLY when common target_super_cap > buf_rows!).
    // On 100%-resident ranks (!need_offload), strictly enforce >= 512 MiB slack above total_need so
    // zero experts are ever evicted and CUDA Graphs remain enabled.
    const int br = Rk.buf_rows;
    if (target_super_cap >= 2 * cfg.prefill_chunk && target_super_cap > br &&
        !det_mode() && !trace_on) {
      const int cand = target_super_cap;
      uint64_t stream_row_b = 0, row_b = 0;
      compute_super_chunk_row_bytes(stream_row_b, row_b);
      const uint64_t existing_stream_b = static_cast<uint64_t>(br) * stream_row_b;
      const uint64_t net_b = static_cast<uint64_t>(cand) * row_b - existing_stream_b;
      if (need_offload || budget >= total_need + net_b + (512ULL << 20)) {
        float* new_streams = nullptr;
        int8_t* new_zi8 = nullptr;
        float* new_zsc = nullptr;
        int32_t* new_zsu = nullptr;
        float* new_zin = nullptr;
        float* new_zout = nullptr;
        kern::FitqAct128* new_zxq = nullptr;
        cudaError_t ce = cudaSuccess;
        if (mf->is_fitq()) {
          ce = cudaMalloc(&new_zi8, static_cast<size_t>(cand) * static_cast<size_t>(D_lat));
          if (ce == cudaSuccess) ce = cudaMalloc(&new_zsc, static_cast<size_t>(cand) * sizeof(float));
          if (ce == cudaSuccess) ce = cudaMalloc(&new_zsu, static_cast<size_t>(cand) * sizeof(int32_t));
        } else {
          ce = cudaMalloc(&new_zin, static_cast<size_t>(cand) * static_cast<size_t>(D_lat) * sizeof(float));
          if (ce == cudaSuccess && super_needs_q8) {
            ce = cudaMalloc(&new_zxq, static_cast<size_t>(cand) * static_cast<size_t>(D_lat >> 7) * sizeof(kern::FitqAct128));
          }
        }
        if (ce == cudaSuccess) {
          ce = cudaMalloc(&new_zout, static_cast<size_t>(cand) * static_cast<size_t>(D_lat) * sizeof(float));
        }
        if (ce == cudaSuccess) {
          // Temporarily free old [br, 3, D] d_streams before allocating [cand, 3, D]; fall back cleanly on OOM.
          free_dev(reinterpret_cast<void*&>(Rk.d_streams));
          ce = cudaMalloc(&new_streams, static_cast<size_t>(cand) * stream_row_b);
          if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            free_dev(reinterpret_cast<void*&>(new_zi8));
            free_dev(reinterpret_cast<void*&>(new_zsc));
            free_dev(reinterpret_cast<void*&>(new_zsu));
            free_dev(reinterpret_cast<void*&>(new_zin));
            free_dev(reinterpret_cast<void*&>(new_zout));
            free_dev(reinterpret_cast<void*&>(new_zxq));
            VX_CK_ALLOC(cudaMalloc(&Rk.d_streams, existing_stream_b));
          }
        }
        if (ce == cudaSuccess) {
          Rk.d_streams = new_streams;
          Rk.d_super_z_i8 = new_zi8;
          Rk.d_super_z_scale = new_zsc;
          Rk.d_super_z_sum = new_zsu;
          Rk.d_super_z_in = new_zin;
          Rk.d_super_z_out = new_zout;
          Rk.d_super_z_xq = new_zxq;
          Rk.super_rows_cap = cand;
          if (Rk.rank == 0) {
            Rk.d_top_ids_mapped = nullptr;
            Rk.d_top_w_mapped = nullptr;
            if (Rk.h_top_ids) { cudaFreeHost(Rk.h_top_ids); Rk.h_top_ids = nullptr; }
            if (Rk.h_top_w) { cudaFreeHost(Rk.h_top_w); Rk.h_top_w = nullptr; }
            const unsigned top_hflags = cudaHostAllocPortable | (Rk.can_map_host ? cudaHostAllocMapped : 0u);
            VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_ids, static_cast<size_t>(cand) * K_top * sizeof(int32_t), top_hflags));
            VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_w, static_cast<size_t>(cand) * K_top * sizeof(float), top_hflags));
            if (Rk.can_map_host) {
              void *p_ids = nullptr, *p_w = nullptr;
              if (cudaHostGetDevicePointer(&p_ids, Rk.h_top_ids, 0) == cudaSuccess &&
                  cudaHostGetDevicePointer(&p_w, Rk.h_top_w, 0) == cudaSuccess) {
                Rk.d_top_ids_mapped = static_cast<int32_t*>(p_ids);
                Rk.d_top_w_mapped = static_cast<float*>(p_w);
              } else {
                (void)cudaGetLastError();
                Rk.mapped_handoff_ok = false;
              }
            }
          }
          budget = (budget > net_b) ? (budget - net_b) : 0ULL;
        } else {
          (void)cudaGetLastError();
          free_dev(reinterpret_cast<void*&>(new_zi8));
          free_dev(reinterpret_cast<void*&>(new_zsc));
          free_dev(reinterpret_cast<void*&>(new_zsu));
          free_dev(reinterpret_cast<void*&>(new_zin));
          free_dev(reinterpret_cast<void*&>(new_zout));
          free_dev(reinterpret_cast<void*&>(new_zxq));
        }
      }
    }

    // Pre-load optional fitq_stats.json popularity counts BEFORE VRAM slot budgeting so pruned heterogeneous layers
    // (e.g., Flash-422B exp_ff=1792..7168) and skewed layers allocate VRAM slots by popularity-per-byte!
    const int n_refs = static_cast<int>(refs.size());
    std::vector<uint64_t> fitq1_pop;
    bool any_fitq1_ref = false;
    for (int i = 0; i < n_refs; ++i) {
      if (refs[static_cast<size_t>(i)].m->is_fitq1) { any_fitq1_ref = true; break; }
    }
    if (need_offload && any_fitq1_ref && mf->is_fitq() && mf->fitq()) {
      const auto& ff = *mf->fitq();
      ff.verify_used_source_file("fitq_stats.json");
      fitq1_pop = parse_fitq1_expert_popularity(
          ff.folder() / "fitq_stats.json", ff.names().layers, ff.names().experts, hp.n_layer, E);
    }

    // Build per-layer hot-first expert ordering and normalized layer probability sums before VRAM & RAM budgeting.
    std::vector<std::vector<int>> ref_order(static_cast<size_t>(n_refs));
    std::vector<double> layer_pop_sum(static_cast<size_t>(n_refs), 0.0);
    if (need_offload) {
      for (int i = 0; i < n_refs; ++i) {
        const auto& rf = refs[static_cast<size_t>(i)];
        const MoeLayerWeights& m = *rf.m;
        if (!m.is_fitq1) continue;
        auto& ord = ref_order[static_cast<size_t>(i)];
        ord.resize(static_cast<size_t>(m.E_l));
        std::iota(ord.begin(), ord.end(), 0);
        if (!fitq1_pop.empty() && rf.layer_idx >= 0 && rf.layer_idx < hp.n_layer) {
          const uint64_t* lpop = fitq1_pop.data() + static_cast<size_t>(rf.layer_idx) * static_cast<size_t>(E);
          double lsum = 0.0;
          for (int le = 0; le < m.E_l; ++le) lsum += static_cast<double>(lpop[static_cast<size_t>(m.e0 + le)]);
          layer_pop_sum[static_cast<size_t>(i)] = lsum;
          std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
            return lpop[static_cast<size_t>(m.e0 + a)] > lpop[static_cast<size_t>(m.e0 + b)];
          });
        }
      }
    }
    auto expert_norm_prob = [&](int ref_i, int le) -> double {
      const auto& rf = refs[static_cast<size_t>(ref_i)];
      const MoeLayerWeights& m = *rf.m;
      const double lsum = layer_pop_sum[static_cast<size_t>(ref_i)];
      if (lsum > 0.0 && !fitq1_pop.empty() && rf.layer_idx >= 0 && rf.layer_idx < hp.n_layer) {
        const uint64_t* lpop = fitq1_pop.data() + static_cast<size_t>(rf.layer_idx) * static_cast<size_t>(E);
        return static_cast<double>(lpop[static_cast<size_t>(m.e0 + le)]) / lsum;
      }
      return 1.0 / static_cast<double>(std::max(1, m.E_l));
    };

    // Distribute VRAM expert budget: prioritize 100% VRAM residency for the single MTP layer first (when it fits
    // within 75% of budget), then greedily pack highest (normalized_popularity / slot_stride_bytes) slots across layers!
    std::vector<int> res_per_ref(static_cast<size_t>(n_refs), 0);
    if (!need_offload) {
      for (int i = 0; i < n_refs; ++i) res_per_ref[static_cast<size_t>(i)] = refs[static_cast<size_t>(i)].m->E_l;
    } else {
      uint64_t rem = budget;
      for (int i = 0; i < n_refs; ++i) {
        if (!refs[static_cast<size_t>(i)].is_mtp) continue;
        const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
        const uint64_t mtp_need =
            (m.is_ragged && m.gguf_up_off.size() > static_cast<size_t>(m.e0 + m.E_l) &&
             m.gguf_dn_off.size() > static_cast<size_t>(m.e0 + m.E_l))
                ? ((m.gguf_up_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_up_off[static_cast<size_t>(m.e0)]) +
                   (m.gguf_dn_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_dn_off[static_cast<size_t>(m.e0)]))
                : (static_cast<uint64_t>(m.E_l) * (m.up_exp_bytes + m.down_exp_bytes));
        if (mtp_need <= (rem * 3ULL) / 4ULL) {
          res_per_ref[static_cast<size_t>(i)] = m.E_l;
          rem -= mtp_need;
        }
      }
      // Clean-Room Cycle 5: Symmetric Whole-Layer Compact Ragged VRAM Budgeter!
      // When a ragged GGUF layer is 100% resident (res_per_ref[i] == m.E_l), load_rank_experts allocates
      // a compact ragged slab (sum of actual pruned exp_ff bytes) instead of uniform max_ff slots.
      // Sort by GLOBAL compact layer bytes so ALL TP/EP ranks pick the EXACT same full-resident layers
      // -> 100% GPU-only fast path with zero CPU barriers on every packed layer!
      {
        struct RagLayerCand {
          int ref_idx;
          uint64_t global_b;
          uint64_t local_b;
        };
        std::vector<RagLayerCand> rcands;
        for (int i = 0; i < n_refs; ++i) {
          if (refs[static_cast<size_t>(i)].is_mtp || res_per_ref[static_cast<size_t>(i)] > 0) continue;
          const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
          if (!m.is_ragged || m.is_fitq1) continue;
          const size_t e_tot = static_cast<size_t>(m.n_expert);
          if (m.gguf_up_off.size() <= static_cast<size_t>(m.e0 + m.E_l) ||
              m.gguf_dn_off.size() <= static_cast<size_t>(m.e0 + m.E_l) ||
              m.gguf_up_off.size() <= e_tot || m.gguf_dn_off.size() <= e_tot) {
            continue;
          }
          const uint64_t loc_b =
              (m.gguf_up_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_up_off[static_cast<size_t>(m.e0)]) +
              (m.gguf_dn_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_dn_off[static_cast<size_t>(m.e0)]);
          const uint64_t glob_b = m.gguf_up_off[e_tot] + m.gguf_dn_off[e_tot];
          if (loc_b > 0) rcands.push_back({i, glob_b, loc_b + (2ULL << 20)});
        }
        std::stable_sort(rcands.begin(), rcands.end(), [](const RagLayerCand& a, const RagLayerCand& b) {
          if (a.global_b != b.global_b) return a.global_b < b.global_b;
          return a.ref_idx < b.ref_idx;
        });
        for (const auto& c : rcands) {
          if (c.local_b <= rem) {
            res_per_ref[static_cast<size_t>(c.ref_idx)] = refs[static_cast<size_t>(c.ref_idx)].m->E_l;
            rem -= c.local_b;
          }
        }
      }
      while (true) {
        int best_i = -1;
        double best_score = -1.0;
        int best_cur = std::numeric_limits<int>::max();
        for (int i = 0; i < n_refs; ++i) {
          const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
          const int cur = res_per_ref[static_cast<size_t>(i)];
          if (cur >= m.E_l) continue;
          // Use uniform slot stride (up_exp_bytes + down_exp_bytes) for dynamic LRU swap safety!
          const uint64_t need = m.up_exp_bytes + m.down_exp_bytes;
          if (need == 0 || need > rem) continue;
          const int le = (m.is_fitq1 && !ref_order[static_cast<size_t>(i)].empty())
                             ? ref_order[static_cast<size_t>(i)][static_cast<size_t>(cur)]
                             : cur;
          const double score = expert_norm_prob(i, le) / static_cast<double>(need);
          if (best_i < 0 || score > best_score * (1.0 + 1e-12) ||
              (std::fabs(score - best_score) <= best_score * 1e-12 && cur < best_cur)) {
            best_i = i;
            best_score = score;
            best_cur = cur;
          }
        }
        if (best_i < 0) break;
        const MoeLayerWeights& bm = *refs[static_cast<size_t>(best_i)].m;
        rem -= (bm.up_exp_bytes + bm.down_exp_bytes);
        res_per_ref[static_cast<size_t>(best_i)] += 1;
      }
    }

    bool has_partial_fitq1 = false;
    const char* gguf_lru_env = std::getenv("VX_M5_GGUF_LRU");
    const bool gguf_lru_want =
        !cfg.exact_mode && !cfg.reproducible &&
        !(gguf_lru_env && *gguf_lru_env && std::atoi(gguf_lru_env) == 0);
    auto ref_wants_nm = [&](const MoeRef& rf) -> bool {
      return pack5j_nm_down && !rf.is_mtp && !rf.m->is_fitq1 &&
             rf.m->ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) && (D_lat % 32 == 0);
    };
    auto ref_wants_asym = [&](const MoeRef& rf) -> bool {
      return pack5j_asym_t2q2 && ref_wants_nm(rf) &&
             rf.m->ftype_up == static_cast<uint32_t>(GgmlType::MXFP4) && (D_lat % 128 == 0) &&
             rf.moe_idx >= pack5j_asym_edge_layers && rf.moe_idx < (n_moe - pack5j_asym_edge_layers);
    };
    uint64_t total_offload_bytes = 0;
    uint64_t total_lru_res_bytes = 0;
    for (int i = 0; i < n_refs; ++i) {
      const auto& rf = refs[static_cast<size_t>(i)];
      const MoeLayerWeights& m = *rf.m;
      const int n_res_i = res_per_ref[static_cast<size_t>(i)];
      if (n_res_i < m.E_l) out_any_offload = true;
      if (m.is_fitq1 && n_res_i < m.E_l) {
        has_partial_fitq1 = true;
        const auto& ord = ref_order[static_cast<size_t>(i)];
        for (int k = 0; k < n_res_i; ++k) {
          const size_t ule = static_cast<size_t>(ord[static_cast<size_t>(k)]);
          total_lru_res_bytes += m.fitq1_up_meta[ule].blob_bytes + m.fitq1_dn_meta[ule].blob_bytes;
        }
        for (int k = n_res_i; k < m.E_l; ++k) {
          const size_t ule = static_cast<size_t>(ord[static_cast<size_t>(k)]);
          total_offload_bytes += m.fitq1_up_meta[ule].blob_bytes + m.fitq1_dn_meta[ule].blob_bytes;
        }
      } else if (n_res_i < m.E_l) {
        const bool wants_asym = ref_wants_asym(rf);
        const int gguf_lru_min = std::max(8, K_top);
        const bool use_glru = gguf_lru_want && !wants_asym && n_res_i >= gguf_lru_min;
        uint64_t up_b = 0, dn_b = 0;
        if (m.is_ragged) {
          const size_t s_beg = static_cast<size_t>(m.e0 + (use_glru ? 0 : n_res_i));
          const size_t s_end = static_cast<size_t>(m.e0 + m.E_l);
          up_b = m.gguf_up_off[s_end] - m.gguf_up_off[s_beg];
          dn_b = m.gguf_dn_off[s_end] - m.gguf_dn_off[s_beg];
        } else {
          const uint64_t cnt_u = static_cast<uint64_t>(use_glru ? m.E_l : (m.E_l - n_res_i));
          up_b = cnt_u * m.up_exp_bytes;
          dn_b = cnt_u * m.down_exp_bytes;
        }
        // In Pack #5J-B (AsymT2Q2), W_up pinned DMA shrinks from 68 B/128 (MXFP4) to vtq_bb (34 B T2 / 42 B T2P5);
        // Q2opt residual (r_buf) is CPU-only unpinned anonymous RAM and needs zero pinned DMA budget.
        if (wants_asym) {
          const uint64_t vbb = static_cast<uint64_t>(quant::vtq::block_bytes(pack5j_asym_up_type));
          up_b = (up_b * vbb + 67ULL) / 68ULL;
        }
        total_offload_bytes += up_b + dn_b;
      }
    }

    // Always allocate small pinned host bounce buffers when ANY layer (FITQ 1.0 or GGUF) offloads,
    // so unpinned mmap layers NEVER fall back to synchronous pageable H2D!
    if ((has_partial_fitq1 || out_any_offload) && !Rk.h_stage_up[0] && max_up_b > 0 && max_dn_b > 0) {
      const int per_buf = std::max(1, Rk.stage_slots_per_buf);
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_up[p], static_cast<size_t>(per_buf) * max_up_b, cudaHostAllocPortable));
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_down[p], static_cast<size_t>(per_buf) * max_dn_b, cudaHostAllocPortable));
      }
    }

    auto pack_fitq1_range = [&](const fitq::FitqFile& ff, const MoeLayerWeights& m, int le0, int le1,
                                uint8_t* dst_u, uint8_t* dst_d) {
      const int cnt = le1 - le0;
      const int nt = std::min(std::min(load_threads, 16), cnt / 16);
      run_parallel_range(nt, le0, le1, [&](int a, int b) {
        for (int le = a; le < b; ++le) {
          const size_t ule = static_cast<size_t>(le);
          pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, m.fitq1_up_meta[ule],
                                 dst_u + m.fitq1_up_meta[ule].slab_off);
          pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], m.fitq1_dn_meta[ule],
                                 dst_d + m.fitq1_dn_meta[ule].slab_off);
        }
      });
    };

    auto pack_fitq1_indexed = [&](const fitq::FitqFile& ff, const MoeLayerWeights& m,
                                  const std::vector<int>& ord, int k0, int k1, bool uniform_slots,
                                  uint8_t* dst_u, uint8_t* dst_d) {
      const int cnt = k1 - k0;
      const int nt = std::min(std::min(load_threads, 8), cnt / 16);
      run_parallel_range(nt, k0, k1, [&](int a, int b) {
        for (int k = a; k < b; ++k) {
          const int le = ord[static_cast<size_t>(k)];
          const size_t ule = static_cast<size_t>(le);
          const size_t ou = uniform_slots ? (static_cast<size_t>(k - k0) * m.up_exp_bytes) : m.h_off_up[ule];
          const size_t od = uniform_slots ? (static_cast<size_t>(k - k0) * m.down_exp_bytes) : m.h_off_dn[ule];
          pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, m.fitq1_up_meta[ule], dst_u + ou);
          pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], m.fitq1_dn_meta[ule], dst_d + od);
        }
      });
    };

    // Reusable pinned host staging slab for fast 100%-resident FITQ 1.0 VRAM upload (avoids 136 GB vector zero-init + pageable bounce).
    struct PinnedSlabGuard {
      uint8_t* ptr = nullptr;
      size_t cap = 0;
      bool is_pinned = false;
      void ensure(size_t need) {
        if (need <= cap) return;
        release();
        if (cudaHostAlloc(&ptr, need, cudaHostAllocPortable) == cudaSuccess) {
          cap = need;
          is_pinned = true;
        } else {
          (void)cudaGetLastError();
          ptr = new uint8_t[need];
          cap = need;
          is_pinned = false;
        }
      }
      void release() {
        if (!ptr) return;
        if (is_pinned) cudaFreeHost(ptr);
        else delete[] ptr;
        ptr = nullptr;
        cap = 0;
        is_pinned = false;
      }
      ~PinnedSlabGuard() { release(); }
    } fitq1_u_stage, fitq1_d_stage;

    // Pass 1: Allocate and upload all VRAM-resident expert slabs first so post-VRAM host memory_info()
    // accurately reflects WDDM VRAM backing & resident working set before sizing pinned host RAM slabs.
    out_res_bytes = 0;
    for (int i = 0; i < n_refs; ++i) {
      const auto& rf = refs[static_cast<size_t>(i)];
      MoeLayerWeights& m = *rf.m;
      m.n_res = res_per_ref[static_cast<size_t>(i)];
      const int n_off = m.E_l - m.n_res;

      if (m.is_fitq1) {
        const auto& ff = *rf.src_mf->fitq();
        if (m.n_res > 0 && n_off > 0) {
          const auto& ord = ref_order[static_cast<size_t>(i)];
          m.lru_enabled = true;
          m.slot_of_exp.assign(static_cast<size_t>(m.E_l), -1);
          m.exp_of_slot.assign(static_cast<size_t>(m.n_res), -1);
          m.slot_lru.assign(static_cast<size_t>(m.n_res), 0ULL);
          m.h_off_up.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
          m.h_off_dn.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
          m.lru_clock = static_cast<uint64_t>(m.n_res);
          m.verify_step = 0ULL;
          m.verify_miss_tick.assign(static_cast<size_t>(m.E_l), 0ULL);

          uint64_t actual_res_b = 0;
          for (int s = 0; s < m.n_res; ++s) {
            const int le = ord[static_cast<size_t>(s)];
            m.slot_of_exp[static_cast<size_t>(le)] = s;
            m.exp_of_slot[static_cast<size_t>(s)] = le;
            m.slot_lru[static_cast<size_t>(s)] = static_cast<uint64_t>(m.n_res - s);
            actual_res_b += m.fitq1_up_meta[static_cast<size_t>(le)].blob_bytes +
                            m.fitq1_dn_meta[static_cast<size_t>(le)].blob_bytes;
          }
          const size_t v_ub = static_cast<size_t>(m.n_res) * m.up_exp_bytes;
          const size_t v_db = static_cast<size_t>(m.n_res) * m.down_exp_bytes;
          std::vector<uint8_t> h_u(v_ub), h_d(v_db);
          pack_fitq1_indexed(ff, m, ord, 0, m.n_res, true, h_u.data(), h_d.data());
          VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, v_ub));
          VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, v_db));
          VX_CK(cudaMemcpy(m.d_up_slab, h_u.data(), v_ub, cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(m.d_down_slab, h_d.data(), v_db, cudaMemcpyHostToDevice));
          out_res_bytes += actual_res_b;
          continue;
        }

        if (m.n_res > 0) {
          size_t ub = 0, db = 0;
          for (int le = 0; le < m.n_res; ++le) {
            m.fitq1_up_meta[static_cast<size_t>(le)].slab_off = ub;
            m.fitq1_dn_meta[static_cast<size_t>(le)].slab_off = db;
            ub += m.fitq1_up_meta[static_cast<size_t>(le)].blob_bytes;
            db += m.fitq1_dn_meta[static_cast<size_t>(le)].blob_bytes;
          }
          fitq1_u_stage.ensure(ub);
          fitq1_d_stage.ensure(db);
          pack_fitq1_range(ff, m, 0, m.n_res, fitq1_u_stage.ptr, fitq1_d_stage.ptr);
          VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, ub));
          VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, db));
          VX_CK(cudaMemcpyAsync(m.d_up_slab, fitq1_u_stage.ptr, ub, cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(m.d_down_slab, fitq1_d_stage.ptr, db, cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaStreamSynchronize(Rk.stream));
          out_res_bytes += ub + db;

          if (m.n_res == m.E_l) {
            std::vector<fitq1::Fitq1ExpertDesc> du(static_cast<size_t>(m.E_l));
            std::vector<fitq1::Fitq1ExpertDesc> dd(static_cast<size_t>(m.E_l));
            for (int le = 0; le < m.E_l; ++le) {
              const size_t ule = static_cast<size_t>(le);
              du[ule] = make_fitq1_exp_desc(m.fitq1_up_meta[ule], m.dev_up(le), m.fitq1_up_sign_in);
              dd[ule] = make_fitq1_exp_desc(m.fitq1_dn_meta[ule], m.dev_down(le), nullptr);
            }
            VX_CK_ALLOC(cudaMalloc(&m.d_fitq1_all_up, du.size() * sizeof(fitq1::Fitq1ExpertDesc)));
            VX_CK_ALLOC(cudaMalloc(&m.d_fitq1_all_dn, dd.size() * sizeof(fitq1::Fitq1ExpertDesc)));
            VX_CK(cudaMemcpy(m.d_fitq1_all_up, du.data(), du.size() * sizeof(fitq1::Fitq1ExpertDesc), cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(m.d_fitq1_all_dn, dd.data(), dd.size() * sizeof(fitq1::Fitq1ExpertDesc), cudaMemcpyHostToDevice));
          }
        }
        continue;
      }

      const auto* tu = find_role(*rf.src_mf, rf.pfx, "ffn_up_exps");
      const auto* td = find_role(*rf.src_mf, rf.pfx, "ffn_down_exps");
      const uint8_t* src_up_base = rf.src_mf->tensor_data(*tu);
      const uint8_t* src_dn_base = rf.src_mf->tensor_data(*td);

      if (m.n_res > 0) {
        if (m.is_ragged) {
          int n_alive_loc = 0;
          for (int le = 0; le < m.E_l; ++le) {
            if (m.exp_ff_all[static_cast<size_t>(m.e0 + le)] > 0) ++n_alive_loc;
          }
          const int gguf_lru_min = std::max(8, K_top);
          const bool ragged_lru =
              gguf_lru_want && !ref_wants_asym(rf) && m.n_res >= gguf_lru_min && n_off > 0 && n_alive_loc > m.n_res;
          if (ragged_lru) {
            // Pack #5F-RaggedLRU: Uniform max-stride VRAM slots enable dynamic hot-expert LRU promotion on
            // dead-neuron-pruned ragged GGUF layers (e.g. BX-NemoChonk-Flash-422B-Pruned-MXFP4)!
            const size_t ub = static_cast<size_t>(m.n_res) * m.up_exp_bytes;
            const size_t db = static_cast<size_t>(m.n_res) * m.down_exp_bytes;
            std::vector<uint8_t> h_u(ub, 0u);
            std::vector<uint8_t> h_d(db, 0u);
            m.lru_enabled = true;
            m.slot_of_exp.assign(static_cast<size_t>(m.E_l), -1);
            m.exp_of_slot.assign(static_cast<size_t>(m.n_res), -1);
            m.slot_lru.assign(static_cast<size_t>(m.n_res), 0ULL);
            m.verify_step = 0ULL;
            m.verify_miss_tick.assign(static_cast<size_t>(m.E_l), 0ULL);
            m.lru_clock = static_cast<uint64_t>(m.n_res);
            int s = 0;
            for (int le = 0; le < m.E_l && s < m.n_res; ++le) {
              const size_t ge = static_cast<size_t>(m.e0 + le);
              if (m.exp_ff_all[ge] <= 0) continue;
              const size_t e_ub = static_cast<size_t>(m.gguf_up_off[ge + 1] - m.gguf_up_off[ge]);
              const size_t e_db = static_cast<size_t>(m.gguf_dn_off[ge + 1] - m.gguf_dn_off[ge]);
              if (e_ub > 0) {
                std::memcpy(h_u.data() + static_cast<size_t>(s) * m.up_exp_bytes,
                            src_up_base + m.gguf_up_off[ge], e_ub);
              }
              if (e_db > 0) {
                std::memcpy(h_d.data() + static_cast<size_t>(s) * m.down_exp_bytes,
                            src_dn_base + m.gguf_dn_off[ge], e_db);
              }
              m.slot_of_exp[static_cast<size_t>(le)] = s;
              m.exp_of_slot[static_cast<size_t>(s)] = le;
              m.slot_lru[static_cast<size_t>(s)] = static_cast<uint64_t>(m.n_res - s);
              ++s;
            }
            if (ub > 0) {
              VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, ub));
              VX_CK(cudaMemcpy(m.d_up_slab, h_u.data(), ub, cudaMemcpyHostToDevice));
            }
            if (db > 0) {
              VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, db));
              VX_CK(cudaMemcpy(m.d_down_slab, h_d.data(), db, cudaMemcpyHostToDevice));
            }
            out_res_bytes += ub + db;
          } else {
            const uint64_t base_u = m.gguf_up_off[static_cast<size_t>(m.e0)];
            const uint64_t base_d = m.gguf_dn_off[static_cast<size_t>(m.e0)];
            const size_t ub = static_cast<size_t>(m.gguf_up_off[static_cast<size_t>(m.e0 + m.n_res)] - base_u);
            const size_t db = static_cast<size_t>(m.gguf_dn_off[static_cast<size_t>(m.e0 + m.n_res)] - base_d);
            m.v_up_off.assign(static_cast<size_t>(m.E_l), 0ULL);
            m.v_dn_off.assign(static_cast<size_t>(m.E_l), 0ULL);
            std::vector<uint64_t> up_off_u64(static_cast<size_t>(m.E_l), 0ULL);
            std::vector<uint64_t> dn_off_u64(static_cast<size_t>(m.E_l), 0ULL);
            std::vector<int32_t> eff_loc(static_cast<size_t>(m.E_l), 0);
            for (int le = 0; le < m.n_res; ++le) {
              const size_t ge = static_cast<size_t>(m.e0 + le);
              m.v_up_off[static_cast<size_t>(le)] = static_cast<size_t>(m.gguf_up_off[ge] - base_u);
              m.v_dn_off[static_cast<size_t>(le)] = static_cast<size_t>(m.gguf_dn_off[ge] - base_d);
              up_off_u64[static_cast<size_t>(le)] = m.gguf_up_off[ge] - base_u;
              dn_off_u64[static_cast<size_t>(le)] = m.gguf_dn_off[ge] - base_d;
              eff_loc[static_cast<size_t>(le)] = m.exp_ff_all[ge];
            }
            if (ub > 0) {
              VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, ub));
              VX_CK(cudaMemcpy(m.d_up_slab, src_up_base + base_u, ub, cudaMemcpyHostToDevice));
            }
            if (db > 0) {
              VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, db));
              VX_CK(cudaMemcpy(m.d_down_slab, src_dn_base + base_d, db, cudaMemcpyHostToDevice));
            }
            if (m.n_res == m.E_l) {
              VX_CK_ALLOC(cudaMalloc(&m.d_exp_ff_loc, eff_loc.size() * sizeof(int32_t)));
              VX_CK_ALLOC(cudaMalloc(&m.d_up_off_loc, up_off_u64.size() * sizeof(uint64_t)));
              VX_CK_ALLOC(cudaMalloc(&m.d_dn_off_loc, dn_off_u64.size() * sizeof(uint64_t)));
              VX_CK(cudaMemcpy(m.d_exp_ff_loc, eff_loc.data(), eff_loc.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
              VX_CK(cudaMemcpy(m.d_up_off_loc, up_off_u64.data(), up_off_u64.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
              VX_CK(cudaMemcpy(m.d_dn_off_loc, dn_off_u64.data(), dn_off_u64.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
            }
            out_res_bytes += ub + db;
          }
        } else {
          const size_t ub = static_cast<size_t>(m.n_res) * m.up_exp_bytes;
          const size_t db = static_cast<size_t>(m.n_res) * m.down_exp_bytes;
          const uint8_t* su = src_up_base + static_cast<size_t>(m.e0) * m.up_exp_bytes;
          const uint8_t* sd = src_dn_base + static_cast<size_t>(m.e0) * m.down_exp_bytes;
          VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, ub));
          VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, db));
          VX_CK(cudaMemcpy(m.d_up_slab, su, ub, cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(m.d_down_slab, sd, db, cudaMemcpyHostToDevice));
          out_res_bytes += ub + db;
          const int gguf_lru_min = std::max(8, K_top);
          if (gguf_lru_want && !ref_wants_asym(rf) && m.n_res >= gguf_lru_min && n_off > 0) {
            m.lru_enabled = true;
            m.slot_of_exp.assign(static_cast<size_t>(m.E_l), -1);
            m.exp_of_slot.assign(static_cast<size_t>(m.n_res), -1);
            m.slot_lru.assign(static_cast<size_t>(m.n_res), 0ULL);
            m.verify_step = 0ULL;
            m.verify_miss_tick.assign(static_cast<size_t>(m.E_l), 0ULL);
            m.lru_clock = static_cast<uint64_t>(m.n_res);
            for (int s = 0; s < m.n_res; ++s) {
              m.slot_of_exp[static_cast<size_t>(s)] = s;
              m.exp_of_slot[static_cast<size_t>(s)] = s;
              m.slot_lru[static_cast<size_t>(s)] = static_cast<uint64_t>(m.n_res - s);
            }
          }
        }
      }
    }
    fitq1_u_stage.release();
    fitq1_d_stage.release();

    // Use pre-pinning world post-VRAM host RAM availability so all TP/EP ranks get symmetric pinned budgets!
    const auto mi = platform::memory_info();
    uint64_t live_avail = mi.available;
    if (mi.commit_avail > 0) live_avail = std::min(live_avail, mi.commit_avail);
    const uint64_t avail_ram = (world_avail_ram > 0) ? world_avail_ram : live_avail;
#ifdef _WIN32
    // Windows WDDM enforces NonPagedPool / commit limits on cudaHostAlloc (~60-65% safe cap).
    uint64_t pin_headroom = 10ULL << 30;
    uint64_t pin_pct = 60ULL;
    uint64_t part_headroom = 12ULL << 30;
    uint64_t part_pct = 65ULL;
#else
    // Linux servers with >= 128 GiB RAM (e.g. 256 GB host + 194 GB Flash-422B 4.25bpw) can pin up to 82%
    // with >= 24 GiB headroom once periodic drop_cache() prevents file page-cache double-residency!
    const bool large_linux_ram = (avail_ram >= (128ULL << 30));
    uint64_t pin_headroom = large_linux_ram ? (24ULL << 30) : (10ULL << 30);
    uint64_t pin_pct = large_linux_ram ? 82ULL : 72ULL;
    uint64_t part_headroom = large_linux_ram ? (24ULL << 30) : (12ULL << 30);
    uint64_t part_pct = large_linux_ram ? 80ULL : 70ULL;
#endif
    if (const char* ps = std::getenv("VX_M5_PIN_PCT"); ps && *ps) {
      const int v = std::atoi(ps);
      if (v >= 1 && v <= 90) {
        pin_pct = static_cast<uint64_t>(v);
        part_pct = static_cast<uint64_t>(v);
      }
    }
    const uint64_t pinned_budget =
        (avail_ram > pin_headroom)
            ? std::min<uint64_t>((avail_ram * pin_pct) / uint64_t{100}, avail_ram - pin_headroom)
            : 0ULL;

    const char* mmap_env = std::getenv("VX_M5_MMAP_OFFLOAD");
    const bool force_mmap = (mmap_env && *mmap_env && std::atoi(mmap_env) != 0);
    bool use_mmap_offload = force_mmap;
    if (!force_mmap && total_offload_bytes > 0) {
      const uint64_t world_offload = total_offload_bytes * static_cast<uint64_t>(W);
      if (world_offload > pinned_budget) {
        use_mmap_offload = true;
      }
    }
    out_use_mmap_offload = use_mmap_offload;
    const bool pin_all_fitq1_lru =
        !use_mmap_offload && has_partial_fitq1 && total_lru_res_bytes > 0 &&
        ((total_offload_bytes + total_lru_res_bytes) * static_cast<uint64_t>(W) <= pinned_budget);

    // Partial Pinned Host RAM Tier for large FITQ 1.0 models (includes BOTH n_res > 0 AND n_res == 0 layers!):
    // Measured AFTER VRAM allocation so WDDM backing is already accounted for; leaves headroom
    // for OS + unpinned mmap page cache to prevent SSD page-fault thrashing.
    std::vector<int> fitq1_pin_end(static_cast<size_t>(n_refs), 0);
    bool partial_pin_from_zero = false;
    for (int i = 0; i < n_refs; ++i) {
      const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
      const int n_res_i = res_per_ref[static_cast<size_t>(i)];
      if (m.is_fitq1 && n_res_i < m.E_l) {
        fitq1_pin_end[static_cast<size_t>(i)] = use_mmap_offload ? n_res_i : m.E_l;
      }
    }
    if (use_mmap_offload && !force_mmap && has_partial_fitq1) {
      const uint64_t partial_budget =
          (avail_ram > part_headroom)
              ? std::min<uint64_t>((avail_ram * part_pct) / uint64_t{100}, avail_ram - part_headroom)
              : 0ULL;
      uint64_t pin_rem = partial_budget / static_cast<uint64_t>(std::max(1, W));
      // Mirror initial-VRAM top-hot experts too only when >= 10 GiB still remains for offloaded experts
      // (e.g., >= 96-128 GB RAM hosts); on tighter 64 GB hosts dedicate 100% of partial_budget to offloaded hits.
      if (total_lru_res_bytes > 0 && pin_rem > total_lru_res_bytes + (10ULL << 30)) {
        partial_pin_from_zero = true;
        pin_rem -= total_lru_res_bytes;
      }
      // Greedily pin highest (normalized_popularity / blob_bytes) offloaded experts across ALL layers (incl. n_res==0!).
      while (pin_rem > 0) {
        int best_i = -1;
        double best_score = -1.0;
        int best_k = std::numeric_limits<int>::max();
        uint64_t best_need = 0;
        for (int i = 0; i < n_refs; ++i) {
          const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
          const int n_res_i = res_per_ref[static_cast<size_t>(i)];
          if (!m.is_fitq1 || n_res_i >= m.E_l) continue;
          const int k = fitq1_pin_end[static_cast<size_t>(i)];
          if (k >= m.E_l) continue;
          const int le = ref_order[static_cast<size_t>(i)][static_cast<size_t>(k)];
          const size_t ule = static_cast<size_t>(le);
          const uint64_t need = m.fitq1_up_meta[ule].blob_bytes + m.fitq1_dn_meta[ule].blob_bytes;
          if (need == 0 || need > pin_rem) continue;
          const double score = expert_norm_prob(i, le) / static_cast<double>(need);
          if (best_i < 0 || score > best_score * (1.0 + 1e-12) ||
              (std::fabs(score - best_score) <= best_score * 1e-12 && k < best_k)) {
            best_i = i;
            best_score = score;
            best_k = k;
            best_need = need;
          }
        }
        if (best_i < 0) break;
        pin_rem -= best_need;
        fitq1_pin_end[static_cast<size_t>(best_i)] += 1;
      }
    }

    // Partial Pinned Host RAM Tier for GGUF offload: avoids all-or-nothing 0%-pinned cliff on large models!
    uint64_t gguf_pin_rem = 0ULL;
    if (!force_mmap) {
      if (!use_mmap_offload) {
        gguf_pin_rem = std::numeric_limits<uint64_t>::max();
      } else {
        const uint64_t g_eff_pct = std::max<uint64_t>(part_pct, 88ULL);
        const uint64_t g_eff_head = std::min<uint64_t>(part_headroom, 18ULL << 30);
        const uint64_t g_part_budget =
            (avail_ram > g_eff_head)
                ? std::min<uint64_t>((avail_ram * g_eff_pct) / uint64_t{100}, avail_ram - g_eff_head)
                : 0ULL;
        const uint64_t per_rank_cap = g_part_budget / static_cast<uint64_t>(std::max(1, W));
        const uint64_t live_safe = (live_avail > (16ULL << 30)) ? (live_avail - (16ULL << 30)) : 0ULL;
        gguf_pin_rem = std::min(per_rank_cap, live_safe);
      }
    }
    int gguf_pin_layers = 0;
    int gguf_unpin_layers = 0;
    uint64_t gguf_pin_bytes = 0;
    uint64_t gguf_unpin_bytes = 0;

    // Pack #5J reusable small GPU + pinned host load-time conversion scratch (~160 MB, freed right after Pass 2!).
    struct Pack5jConvScratch {
      int dn_batch = 0;
      size_t dn_slot_b = 0;
      int dn_ss_stride = 0;
      uint8_t* d_dn_src = nullptr;
      uint8_t* d_dn_dst = nullptr;
      float* d_dn_ss = nullptr;
      uint8_t* h_dn_src = nullptr;
      uint8_t* h_dn_dst = nullptr;
      float* h_dn_ss = nullptr;
      int up_chunk_rows = 0;
      uint8_t* d_up_src = nullptr;
      float* d_w_f32 = nullptr;
      float* d_w_rot = nullptr;
      uint8_t* d_up_vtq = nullptr;
      uint8_t* d_up_q2 = nullptr;
      uint8_t* h_up_src = nullptr;
      uint8_t* h_up_vtq = nullptr;
      uint8_t* h_up_q2 = nullptr;
      ~Pack5jConvScratch() {
        free_dev(reinterpret_cast<void*&>(d_dn_src));
        free_dev(reinterpret_cast<void*&>(d_dn_dst));
        free_dev(reinterpret_cast<void*&>(d_dn_ss));
        if (h_dn_src) { cudaFreeHost(h_dn_src); h_dn_src = nullptr; }
        if (h_dn_dst) { cudaFreeHost(h_dn_dst); h_dn_dst = nullptr; }
        if (h_dn_ss)  { cudaFreeHost(h_dn_ss);  h_dn_ss  = nullptr; }
        free_dev(reinterpret_cast<void*&>(d_up_src));
        free_dev(reinterpret_cast<void*&>(d_w_f32));
        free_dev(reinterpret_cast<void*&>(d_w_rot));
        free_dev(reinterpret_cast<void*&>(d_up_vtq));
        free_dev(reinterpret_cast<void*&>(d_up_q2));
        if (h_up_src) { cudaFreeHost(h_up_src); h_up_src = nullptr; }
        if (h_up_vtq) { cudaFreeHost(h_up_vtq); h_up_vtq = nullptr; }
        if (h_up_q2)  { cudaFreeHost(h_up_q2);  h_up_q2  = nullptr; }
      }
    } p5j_sc;
#if defined(CX_ARCH_PACK_BLACKWELL) || defined(CX_ARCH_PACK_HOPPER)
    if (pack5j_nm_down && max_dn_b > 0) {
      const int ss_s = std::max(exp_ff, 32768);
      for (int nb : {32, 16, 8, 4, 1}) {
        const size_t tot_b = static_cast<size_t>(nb) * max_dn_b;
        const size_t ss_b = static_cast<size_t>(nb) * static_cast<size_t>(ss_s) * sizeof(float);
        if (cudaMalloc(&p5j_sc.d_dn_src, tot_b) == cudaSuccess &&
            cudaMalloc(&p5j_sc.d_dn_dst, tot_b) == cudaSuccess &&
            cudaMalloc(&p5j_sc.d_dn_ss, ss_b) == cudaSuccess) {
          p5j_sc.dn_batch = nb;
          p5j_sc.dn_slot_b = max_dn_b;
          p5j_sc.dn_ss_stride = ss_s;
          // Optional pinned host staging for full PCIe load-time DMA (falls back safely if unavailable).
          if (cudaHostAlloc(&p5j_sc.h_dn_src, tot_b, cudaHostAllocPortable) != cudaSuccess ||
              cudaHostAlloc(&p5j_sc.h_dn_dst, tot_b, cudaHostAllocPortable) != cudaSuccess ||
              cudaHostAlloc(&p5j_sc.h_dn_ss, ss_b, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            if (p5j_sc.h_dn_src) { cudaFreeHost(p5j_sc.h_dn_src); p5j_sc.h_dn_src = nullptr; }
            if (p5j_sc.h_dn_dst) { cudaFreeHost(p5j_sc.h_dn_dst); p5j_sc.h_dn_dst = nullptr; }
            if (p5j_sc.h_dn_ss)  { cudaFreeHost(p5j_sc.h_dn_ss);  p5j_sc.h_dn_ss  = nullptr; }
          }
          break;
        }
        (void)cudaGetLastError();
        free_dev(reinterpret_cast<void*&>(p5j_sc.d_dn_src));
        free_dev(reinterpret_cast<void*&>(p5j_sc.d_dn_dst));
        free_dev(reinterpret_cast<void*&>(p5j_sc.d_dn_ss));
      }
    }
#endif
#if defined(CX_ARCH_PACK_BLACKWELL)
    if (pack5j_asym_t2q2 && (D_lat % 128) == 0) {
      for (int cr : {32768, 16384, 8192, 4096, 2048}) {
        const size_t n_el = static_cast<size_t>(cr) * static_cast<size_t>(D_lat);
        const size_t src_b = static_cast<size_t>(cr) * static_cast<size_t>(D_lat >> 5) * 17ULL;
        const size_t vtq_b = static_cast<size_t>(cr) * static_cast<size_t>(D_lat >> 7) * 42ULL;
        const size_t q2_b  = static_cast<size_t>(cr) * static_cast<size_t>(D_lat >> 7) * 34ULL;
        if (cudaMalloc(&p5j_sc.d_up_src, src_b) == cudaSuccess &&
            cudaMalloc(&p5j_sc.d_w_f32, n_el * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&p5j_sc.d_w_rot, n_el * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&p5j_sc.d_up_vtq, vtq_b) == cudaSuccess &&
            cudaMalloc(&p5j_sc.d_up_q2, q2_b) == cudaSuccess) {
          p5j_sc.up_chunk_rows = cr;
          if (cudaHostAlloc(&p5j_sc.h_up_src, src_b, cudaHostAllocPortable) != cudaSuccess ||
              cudaHostAlloc(&p5j_sc.h_up_vtq, vtq_b, cudaHostAllocPortable) != cudaSuccess ||
              cudaHostAlloc(&p5j_sc.h_up_q2, q2_b, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            if (p5j_sc.h_up_src) { cudaFreeHost(p5j_sc.h_up_src); p5j_sc.h_up_src = nullptr; }
            if (p5j_sc.h_up_vtq) { cudaFreeHost(p5j_sc.h_up_vtq); p5j_sc.h_up_vtq = nullptr; }
            if (p5j_sc.h_up_q2)  { cudaFreeHost(p5j_sc.h_up_q2);  p5j_sc.h_up_q2  = nullptr; }
          }
          break;
        }
        (void)cudaGetLastError();
        free_dev(reinterpret_cast<void*&>(p5j_sc.d_up_src));
        free_dev(reinterpret_cast<void*&>(p5j_sc.d_w_f32));
        free_dev(reinterpret_cast<void*&>(p5j_sc.d_w_rot));
        free_dev(reinterpret_cast<void*&>(p5j_sc.d_up_vtq));
        free_dev(reinterpret_cast<void*&>(p5j_sc.d_up_q2));
      }
    }
#endif

    // Pass 2: Allocate and populate pinned host slabs for offloaded experts within post-VRAM RAM budget.
    // On Linux, flush OS file page cache before and every 16 GiB pinned so large models (e.g. 194 GB on 256 GB
    // cgroup v2 containers) never hit double-residency OOM while allocating cudaHostAlloc slabs.
#ifndef _WIN32
    if (has_partial_fitq1 && total_offload_bytes > (32ULL << 30) && mf && mf->is_fitq()) {
      mf->fitq()->mapped_file().drop_cache(!use_mmap_offload);
    }
    uint64_t pinned_since_drop = 0;
#endif
    int p5j_nm_layers = 0;
    int p5j_asym_layers = 0;
    uint64_t p5j_pin_bytes = 0;
    uint64_t p5j_unpin_bytes = 0;
    uint64_t p5j_res_bytes = 0;
    const auto p5j_t0 = std::chrono::steady_clock::now();
#if defined(__linux__)
    auto linux_page_size = []() noexcept -> size_t {
      static const size_t pg = []() -> size_t {
        const long v = ::sysconf(_SC_PAGESIZE);
        return (v > 0 && (v & (v - 1)) == 0) ? static_cast<size_t>(v) : size_t{4096};
      }();
      return pg;
    };
    auto drop_src_pages = [&](const uint8_t* p, size_t n) noexcept {
      const uintptr_t pg = static_cast<uintptr_t>(linux_page_size());
      if (!p || n < pg) return;
      const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
      const uintptr_t a0 = (addr + pg - 1u) & ~(pg - 1u);
      const uintptr_t a1 = (addr + static_cast<uintptr_t>(n)) & ~(pg - 1u);
      if (a1 > a0) (void)::madvise(reinterpret_cast<void*>(a0), static_cast<size_t>(a1 - a0), MADV_DONTNEED);
    };
#endif
    for (int i = 0; i < n_refs; ++i) {
      const auto& rf = refs[static_cast<size_t>(i)];
      MoeLayerWeights& m = *rf.m;
      const int n_off = m.E_l - m.n_res;

      if (m.is_fitq1) {
        if (n_off <= 0) continue;
        const auto& ff = *rf.src_mf->fitq();
        const auto& ord = ref_order[static_cast<size_t>(i)];
        bool pinned_ok = false;
        size_t layer_pinned_b = 0;
        const int pin_end = fitq1_pin_end[static_cast<size_t>(i)];
        if (pin_end > m.n_res) {
          auto try_pin_range = [&](int k0, int k1) -> bool {
            m.h_off_up.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
            m.h_off_dn.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
            size_t h_ub = 0, h_db = 0;
            for (int k = k0; k < k1; ++k) {
              const size_t ule = static_cast<size_t>(ord[static_cast<size_t>(k)]);
              m.h_off_up[ule] = h_ub;
              m.h_off_dn[ule] = h_db;
              h_ub += m.fitq1_up_meta[ule].blob_bytes;
              h_db += m.fitq1_dn_meta[ule].blob_bytes;
            }
            const cudaError_t e1 = cudaHostAlloc(&m.h_up_slab, h_ub, cudaHostAllocPortable);
            const cudaError_t e2 = (e1 == cudaSuccess) ? cudaHostAlloc(&m.h_down_slab, h_db, cudaHostAllocPortable) : e1;
            if (e1 == cudaSuccess && e2 == cudaSuccess) {
              pack_fitq1_indexed(ff, m, ord, k0, k1, false, m.h_up_slab, m.h_down_slab);
              m.h_pinned = true;
              m.h_owned = true;
              layer_pinned_b = h_ub + h_db;
              return true;
            }
            (void)cudaGetLastError();
            if (m.h_up_slab) { cudaFreeHost(m.h_up_slab); m.h_up_slab = nullptr; }
            if (m.h_down_slab) { cudaFreeHost(m.h_down_slab); m.h_down_slab = nullptr; }
            return false;
          };
          const bool want_pin_zero =
              (m.n_res == 0) || (pin_all_fitq1_lru && pin_end == m.E_l) || (use_mmap_offload && partial_pin_from_zero);
          if (want_pin_zero) pinned_ok = try_pin_range(0, pin_end);
          if (!pinned_ok && m.n_res > 0) pinned_ok = try_pin_range(m.n_res, pin_end);
        }
        if (pinned_ok) {
#ifndef _WIN32
          pinned_since_drop += layer_pinned_b;
          if (pinned_since_drop >= (16ULL << 30)) {
            ff.mapped_file().drop_cache(!use_mmap_offload);
            pinned_since_drop = 0;
          }
#else
          (void)layer_pinned_b;
#endif
        } else {
          m.h_off_up.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
          m.h_off_dn.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
          m.h_up_slab = nullptr;
          m.h_down_slab = nullptr;
          m.h_pinned = false;
          m.h_owned = false;
        }
        continue;
      }

      const auto* tu = find_role(*rf.src_mf, rf.pfx, "ffn_up_exps");
      const auto* td = find_role(*rf.src_mf, rf.pfx, "ffn_down_exps");
      const uint8_t* src_up_base = rf.src_mf->tensor_data(*tu);
      const uint8_t* src_dn_base = rf.src_mf->tensor_data(*td);
#if defined(__linux__)
      if (m.n_res > 0 && !m.lru_enabled) {
        // Reclaim completed mmap PTEs for Pass 1 VRAM-resident experts (both n_off == 0 layers and
        // the static [e0, e0 + n_res) prefix when !lru_enabled) so host RSS does not bloat on low-RAM boxes.
        if (m.is_ragged) {
          const uint64_t bu = m.gguf_up_off[static_cast<size_t>(m.e0)];
          const uint64_t bd = m.gguf_dn_off[static_cast<size_t>(m.e0)];
          const size_t ru = static_cast<size_t>(m.gguf_up_off[static_cast<size_t>(m.e0 + m.n_res)] - bu);
          const size_t rd = static_cast<size_t>(m.gguf_dn_off[static_cast<size_t>(m.e0 + m.n_res)] - bd);
          drop_src_pages(src_up_base + bu, ru);
          drop_src_pages(src_dn_base + bd, rd);
        } else {
          drop_src_pages(src_up_base + static_cast<size_t>(m.e0) * m.up_exp_bytes,
                         static_cast<size_t>(m.n_res) * m.up_exp_bytes);
          drop_src_pages(src_dn_base + static_cast<size_t>(m.e0) * m.down_exp_bytes,
                         static_cast<size_t>(m.n_res) * m.down_exp_bytes);
        }
      }
#endif
      if (n_off > 0) {
        const int h_beg = m.lru_enabled ? 0 : m.n_res;
        const bool do_nm = ref_wants_nm(rf);
        const bool do_asym = ref_wants_asym(rf) && (p5j_sc.up_chunk_rows > 0);
        size_t ub = 0, db = 0;
        const uint8_t* su = nullptr;
        const uint8_t* sd = nullptr;
        if (m.is_ragged) {
          const uint64_t base_u = m.gguf_up_off[static_cast<size_t>(m.e0 + h_beg)];
          const uint64_t base_d = m.gguf_dn_off[static_cast<size_t>(m.e0 + h_beg)];
          ub = static_cast<size_t>(m.gguf_up_off[static_cast<size_t>(m.e0 + m.E_l)] - base_u);
          db = static_cast<size_t>(m.gguf_dn_off[static_cast<size_t>(m.e0 + m.E_l)] - base_d);
          su = src_up_base + base_u;
          sd = src_dn_base + base_d;
          m.h_off_up.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
          m.h_off_dn.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
          for (int le = h_beg; le < m.E_l; ++le) {
            const size_t ge = static_cast<size_t>(m.e0 + le);
            m.h_off_up[static_cast<size_t>(le)] = static_cast<size_t>(m.gguf_up_off[ge] - base_u);
            m.h_off_dn[static_cast<size_t>(le)] = static_cast<size_t>(m.gguf_dn_off[ge] - base_d);
          }
        } else if (m.lru_enabled) {
          ub = static_cast<size_t>(m.E_l) * m.up_exp_bytes;
          db = static_cast<size_t>(m.E_l) * m.down_exp_bytes;
          su = src_up_base + static_cast<size_t>(m.e0) * m.up_exp_bytes;
          sd = src_dn_base + static_cast<size_t>(m.e0) * m.down_exp_bytes;
          m.h_off_up.resize(static_cast<size_t>(m.E_l));
          m.h_off_dn.resize(static_cast<size_t>(m.E_l));
          for (int le = 0; le < m.E_l; ++le) {
            m.h_off_up[static_cast<size_t>(le)] = static_cast<size_t>(le) * m.up_exp_bytes;
            m.h_off_dn[static_cast<size_t>(le)] = static_cast<size_t>(le) * m.down_exp_bytes;
          }
        } else {
          ub = static_cast<size_t>(n_off) * m.up_exp_bytes;
          db = static_cast<size_t>(n_off) * m.down_exp_bytes;
          su = src_up_base + static_cast<size_t>(m.e0 + m.n_res) * m.up_exp_bytes;
          sd = src_dn_base + static_cast<size_t>(m.e0 + m.n_res) * m.down_exp_bytes;
        }

        auto par_copy = [&](uint8_t* dst, const uint8_t* src, size_t nbytes, bool drop_mmap_src = false) {
          (void)drop_mmap_src;
          if (nbytes == 0) return;
          constexpr size_t kChunk = 1ULL << 20;
          const int n_chunks = static_cast<int>((nbytes + kChunk - 1) / kChunk);
          const int nt = std::min(std::max(1, fitq1_cpu::default_cpu_threads(true)), std::min(32, n_chunks));
          if (nt <= 1) {
            std::memcpy(dst, src, nbytes);
#if defined(__linux__)
            if (drop_mmap_src) drop_src_pages(src, nbytes);
#endif
            return;
          }
          run_parallel_range(nt, 0, n_chunks, [&](int a, int b) {
            const size_t off = static_cast<size_t>(a) * kChunk;
            const size_t end = std::min(nbytes, static_cast<size_t>(b) * kChunk);
            if (end > off) {
              std::memcpy(dst + off, src + off, end - off);
#if defined(__linux__)
              // Strictly inward page-aligned drop on this thread's completed slice only (never touches boundary pages).
              if (drop_mmap_src) drop_src_pages(src + off, end - off);
#endif
            }
          });
#if defined(__linux__)
          // Mop up any full pages straddling parallel chunk boundaries once all workers have joined.
          if (drop_mmap_src) drop_src_pages(src, nbytes);
#endif
        };
#if defined(__linux__)
        auto linux_nohuge_mmap = [&](size_t nbytes, size_t& out_ab) -> uint8_t* {
          const size_t pg = linux_page_size();
          const size_t ab = (nbytes + pg - 1u) & ~(pg - 1u);
          void* p = mmap(nullptr, ab, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
          if (p == MAP_FAILED) return nullptr;
          static const bool force_nohuge = []() {
            if (const char* e = std::getenv("VX_THP"); e && *e) {
              if (*e == '0') return true;
              if (*e == '1') return false;
            }
            std::ifstream df("/sys/kernel/mm/transparent_hugepage/defrag");
            std::string line;
            if (std::getline(df, line)) {
              return line.find("[madvise]") != std::string::npos || line.find("[always]") != std::string::npos;
            }
            return false;
          }();
          if (force_nohuge || ab > (256ULL << 20)) madvise(p, ab, MADV_NOHUGEPAGE);
          out_ab = ab;
          return static_cast<uint8_t*>(p);
        };
#endif

        // Pack #5J-A / #5J-B: Zero-Extra-RAM On-GPU Load-Time Synthesis (MXFP4_NM + optional VTQ_T2/T2P5 + Q2opt!)
        if (do_nm && ub > 0 && db > 0) {
          // 1. Precompute host byte layouts for Up (VTQ_T2/T2P5 + Q2opt when do_asym, else verbatim MXFP4) & Down (NM)
          const int vtq_bb = do_asym ? quant::vtq::block_bytes(pack5j_asym_up_type) : 0;
          const size_t vtq_row_b = do_asym ? (static_cast<size_t>(D_lat >> 7) * static_cast<size_t>(vtq_bb)) : 0ULL;
          const size_t q2_row_b  = do_asym ? (static_cast<size_t>(D_lat >> 7) * 34ULL) : 0ULL;
#if defined(CX_ARCH_PACK_BLACKWELL)
          const size_t mxfp4_up_rb = static_cast<size_t>(D_lat >> 5) * 17ULL;
#endif

          size_t ub_dst = ub;
          size_t ub_q2 = 0;
          size_t tot_norm_f = 0;
          m.h_dn_norm_off.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
          if (!m.is_ragged && !m.lru_enabled) {
            m.h_off_dn.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
            for (int le = h_beg; le < m.E_l; ++le) {
              m.h_off_dn[static_cast<size_t>(le)] = static_cast<size_t>(le - h_beg) * m.down_exp_bytes;
            }
          }
          if (do_asym) {
            ub_dst = 0;
            m.h_off_up.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
            m.h_up_bytes.assign(static_cast<size_t>(m.E_l), 0ULL);
            m.h_off_up_res.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
            for (int le = h_beg; le < m.E_l; ++le) {
              const int ffe = m.exp_ff_loc(le, exp_ff);
              if (ffe <= 0) continue;
              m.h_off_up[static_cast<size_t>(le)] = ub_dst;
              m.h_up_bytes[static_cast<size_t>(le)] = static_cast<size_t>(ffe) * vtq_row_b;
              m.h_off_up_res[static_cast<size_t>(le)] = ub_q2;
              ub_dst += static_cast<size_t>(ffe) * vtq_row_b;
              ub_q2 += static_cast<size_t>(ffe) * q2_row_b;
            }
          }
          for (int le = h_beg; le < m.E_l; ++le) {
            const int ffe = m.exp_ff_loc(le, exp_ff);
            if (ffe <= 0) continue;
            m.h_dn_norm_off[static_cast<size_t>(le)] = tot_norm_f;
            tot_norm_f += static_cast<size_t>(ffe);
          }
          m.h_dn_norms.assign(tot_norm_f, 1.0f);

          uint8_t* u_buf = nullptr;
          uint8_t* d_buf = nullptr;
          uint8_t* r_buf = nullptr;
          size_t u_ab = 0, d_ab = 0, r_ab = 0;
          bool u_mmap = false, d_pinned = false;
#if defined(__linux__)
          u_buf = linux_nohuge_mmap(ub_dst, u_ab);
          d_buf = u_buf ? linux_nohuge_mmap(db, d_ab) : nullptr;
          if (do_asym && u_buf && d_buf) r_buf = linux_nohuge_mmap(ub_q2, r_ab);
          u_mmap = (u_buf != nullptr && d_buf != nullptr && (!do_asym || r_buf != nullptr));
          if (!u_mmap) {
            if (u_buf) { munmap(u_buf, u_ab); u_buf = nullptr; }
            if (d_buf) { munmap(d_buf, d_ab); d_buf = nullptr; }
            if (r_buf) { munmap(r_buf, r_ab); r_buf = nullptr; }
          }
#endif
          if (!u_mmap) {
            u_buf = static_cast<uint8_t*>(platform::aligned_bytes(ub_dst, 64));
            d_buf = static_cast<uint8_t*>(platform::aligned_bytes(db, 64));
            if (do_asym) r_buf = static_cast<uint8_t*>(platform::aligned_bytes(ub_q2, 64));
          }

          // 2. Populate W_up (Asym VTQ_T2/T2P5 + Q2opt on GPU in flat 8192-row pinned chunks, or verbatim copy)
          if (do_asym) {
#if defined(CX_ARCH_PACK_BLACKWELL)
            const size_t tot_up_rows = ub / mxfp4_up_rb;
            const bool use_up_pin = (p5j_sc.h_up_src && p5j_sc.h_up_vtq && p5j_sc.h_up_q2);
            for (size_t r0 = 0; r0 < tot_up_rows; r0 += static_cast<size_t>(p5j_sc.up_chunk_rows)) {
              const int rc = static_cast<int>(std::min<size_t>(static_cast<size_t>(p5j_sc.up_chunk_rows), tot_up_rows - r0));
              const size_t s_bytes = static_cast<size_t>(rc) * mxfp4_up_rb;
              const size_t v_bytes = static_cast<size_t>(rc) * vtq_row_b;
              const size_t q_bytes = static_cast<size_t>(rc) * q2_row_b;
              const uint8_t* h_in = su + r0 * mxfp4_up_rb;
              uint8_t* h_v = u_buf + r0 * vtq_row_b;
              uint8_t* h_q = r_buf + r0 * q2_row_b;
              if (use_up_pin) {
                par_copy(p5j_sc.h_up_src, h_in, s_bytes, true);
                VX_CK(cudaMemcpyAsync(p5j_sc.d_up_src, p5j_sc.h_up_src, s_bytes, cudaMemcpyHostToDevice, Rk.stream));
                vx::arch::blackwell::bw_m5_mxfp4_to_vtq_q2opt(
                    p5j_sc.d_up_src, rc, D_lat, pack5j_asym_up_type,
                    p5j_sc.d_up_vtq, p5j_sc.d_up_q2, p5j_sc.d_w_f32, p5j_sc.d_w_rot, Rk.stream);
                VX_CK(cudaMemcpyAsync(p5j_sc.h_up_vtq, p5j_sc.d_up_vtq, v_bytes, cudaMemcpyDeviceToHost, Rk.stream));
                VX_CK(cudaMemcpyAsync(p5j_sc.h_up_q2, p5j_sc.d_up_q2, q_bytes, cudaMemcpyDeviceToHost, Rk.stream));
                VX_CK(cudaStreamSynchronize(Rk.stream));
                par_copy(h_v, p5j_sc.h_up_vtq, v_bytes);
                par_copy(h_q, p5j_sc.h_up_q2, q_bytes);
              } else {
                VX_CK(cudaMemcpyAsync(p5j_sc.d_up_src, h_in, s_bytes, cudaMemcpyHostToDevice, Rk.stream));
                vx::arch::blackwell::bw_m5_mxfp4_to_vtq_q2opt(
                    p5j_sc.d_up_src, rc, D_lat, pack5j_asym_up_type,
                    p5j_sc.d_up_vtq, p5j_sc.d_up_q2, p5j_sc.d_w_f32, p5j_sc.d_w_rot, Rk.stream);
                VX_CK(cudaMemcpyAsync(h_v, p5j_sc.d_up_vtq, v_bytes, cudaMemcpyDeviceToHost, Rk.stream));
                VX_CK(cudaMemcpyAsync(h_q, p5j_sc.d_up_q2, q_bytes, cudaMemcpyDeviceToHost, Rk.stream));
                VX_CK(cudaStreamSynchronize(Rk.stream));
#if defined(__linux__)
                drop_src_pages(h_in, s_bytes);
#endif
              }
            }
            m.host_ftype_up = static_cast<uint32_t>(pack5j_asym_up_type);
#endif
          } else {
            par_copy(u_buf, su, ub, true);
          }
#if defined(__linux__)
          drop_src_pages(su, ub);
#endif

          // 3. Populate W_dn as Neuron-Major MXFP4_NM [eff_ff, D_lat] + exact ||W_dn[:, j]||_2 norms!
          // Batches up to 8 experts per GPU sync over pinned host staging for full 54 GB/s PCIe 5.0 load speed!
          std::vector<float> tmp_ss(static_cast<size_t>(std::max(exp_ff, 32768)));
          std::vector<int> dn_les;
          dn_les.reserve(static_cast<size_t>(m.E_l - h_beg));
          for (int le = h_beg; le < m.E_l; ++le) {
            if (m.exp_ff_loc(le, exp_ff) > 0) dn_les.push_back(le);
          }
#if defined(CX_ARCH_PACK_BLACKWELL) || defined(CX_ARCH_PACK_HOPPER)
          const bool gpu_dn_ok = (p5j_sc.dn_batch > 0 && p5j_sc.d_dn_src && p5j_sc.d_dn_dst && p5j_sc.d_dn_ss);
          const bool pin_dn_ok = (gpu_dn_ok && p5j_sc.h_dn_src && p5j_sc.h_dn_dst && p5j_sc.h_dn_ss);
          if (gpu_dn_ok) {
            const size_t n_dn = dn_les.size();
            const int cp_nt = std::min(std::max(1, fitq1_cpu::default_cpu_threads(true)), 32);
            for (size_t b0 = 0; b0 < n_dn; b0 += static_cast<size_t>(p5j_sc.dn_batch)) {
              const size_t bn = std::min<size_t>(static_cast<size_t>(p5j_sc.dn_batch), n_dn - b0);
              if (pin_dn_ok) {
                run_parallel_range(std::min(cp_nt, static_cast<int>(bn)), 0, static_cast<int>(bn), [&](int ka, int kb) {
                  for (int k = ka; k < kb; ++k) {
                    const int le = dn_les[b0 + static_cast<size_t>(k)];
                    const size_t e_db = m.exp_dn_bytes_loc(le);
                    const uint8_t* src_e = m.is_ragged
                                               ? (src_dn_base + m.gguf_dn_off[static_cast<size_t>(m.e0 + le)])
                                               : (src_dn_base + static_cast<size_t>(m.e0 + le) * m.down_exp_bytes);
                    std::memcpy(p5j_sc.h_dn_src + static_cast<size_t>(k) * p5j_sc.dn_slot_b, src_e, e_db);
#if defined(__linux__)
                    drop_src_pages(src_e, e_db);
#endif
                  }
                });
              }
              for (size_t k = 0; k < bn; ++k) {
                const int le = dn_les[b0 + k];
                const int ffe = m.exp_ff_loc(le, exp_ff);
                const size_t e_db = m.exp_dn_bytes_loc(le);
                const uint8_t* src_e = m.is_ragged
                                           ? (src_dn_base + m.gguf_dn_off[static_cast<size_t>(m.e0 + le)])
                                           : (src_dn_base + static_cast<size_t>(m.e0 + le) * m.down_exp_bytes);
                uint8_t* d_s = p5j_sc.d_dn_src + k * p5j_sc.dn_slot_b;
                uint8_t* d_d = p5j_sc.d_dn_dst + k * p5j_sc.dn_slot_b;
                float* d_ss  = p5j_sc.d_dn_ss  + k * static_cast<size_t>(p5j_sc.dn_ss_stride);
                if (pin_dn_ok) {
                  uint8_t* h_s = p5j_sc.h_dn_src + k * p5j_sc.dn_slot_b;
                  VX_CK(cudaMemcpyAsync(d_s, h_s, e_db, cudaMemcpyHostToDevice, Rk.stream));
                } else {
                  VX_CK(cudaMemcpyAsync(d_s, src_e, e_db, cudaMemcpyHostToDevice, Rk.stream));
                }
                VX_CK(cudaMemsetAsync(d_ss, 0, static_cast<size_t>(ffe) * sizeof(float), Rk.stream));
#if defined(CX_ARCH_PACK_BLACKWELL)
                if (Rk.cc_major >= 10) {
                  vx::arch::blackwell::bw_m5_mxfp4_transpose_nm(d_s, D_lat, ffe, d_d, d_ss, Rk.stream);
                } else
#endif
                {
                  kern::launch_m5_mxfp4_transpose_nm(d_s, D_lat, ffe, d_d, d_ss, Rk.stream);
                }
                if (pin_dn_ok) {
                  uint8_t* h_d = p5j_sc.h_dn_dst + k * p5j_sc.dn_slot_b;
                  float* h_ss  = p5j_sc.h_dn_ss  + k * static_cast<size_t>(p5j_sc.dn_ss_stride);
                  VX_CK(cudaMemcpyAsync(h_d, d_d, e_db, cudaMemcpyDeviceToHost, Rk.stream));
                  VX_CK(cudaMemcpyAsync(h_ss, d_ss, static_cast<size_t>(ffe) * sizeof(float),
                                        cudaMemcpyDeviceToHost, Rk.stream));
                } else {
                  uint8_t* dst_e = d_buf + m.h_off_dn[static_cast<size_t>(le)];
                  VX_CK(cudaMemcpyAsync(dst_e, d_d, e_db, cudaMemcpyDeviceToHost, Rk.stream));
                  VX_CK(cudaMemcpyAsync(tmp_ss.data(), d_ss, static_cast<size_t>(ffe) * sizeof(float),
                                        cudaMemcpyDeviceToHost, Rk.stream));
                  VX_CK(cudaStreamSynchronize(Rk.stream));
                  float* norm_e = m.h_dn_norms.data() + m.h_dn_norm_off[static_cast<size_t>(le)];
                  for (int j = 0; j < ffe; ++j) norm_e[j] = std::sqrt(std::max(0.0f, tmp_ss[static_cast<size_t>(j)]));
                }
              }
              if (pin_dn_ok) {
                VX_CK(cudaStreamSynchronize(Rk.stream));
                run_parallel_range(std::min(cp_nt, static_cast<int>(bn)), 0, static_cast<int>(bn), [&](int ka, int kb) {
                  for (int k = ka; k < kb; ++k) {
                    const int le = dn_les[b0 + static_cast<size_t>(k)];
                    const int ffe = m.exp_ff_loc(le, exp_ff);
                    const size_t e_db = m.exp_dn_bytes_loc(le);
                    uint8_t* dst_e = d_buf + m.h_off_dn[static_cast<size_t>(le)];
                    float* norm_e = m.h_dn_norms.data() + m.h_dn_norm_off[static_cast<size_t>(le)];
                    std::memcpy(dst_e, p5j_sc.h_dn_dst + static_cast<size_t>(k) * p5j_sc.dn_slot_b, e_db);
                    const float* h_ss = p5j_sc.h_dn_ss + static_cast<size_t>(k) * static_cast<size_t>(p5j_sc.dn_ss_stride);
                    for (int j = 0; j < ffe; ++j) norm_e[j] = std::sqrt(std::max(0.0f, h_ss[j]));
                  }
                });
              }
            }
          } else
#endif
          {
            run_parallel_range(std::min(load_threads, 16), 0, static_cast<int>(dn_les.size()), [&](int a, int b) {
              for (int idx = a; idx < b; ++idx) {
                const int le = dn_les[static_cast<size_t>(idx)];
                const int ffe = m.exp_ff_loc(le, exp_ff);
                const uint8_t* src_e = m.is_ragged
                                           ? (src_dn_base + m.gguf_dn_off[static_cast<size_t>(m.e0 + le)])
                                           : (src_dn_base + static_cast<size_t>(m.e0 + le) * m.down_exp_bytes);
                uint8_t* dst_e = d_buf + m.h_off_dn[static_cast<size_t>(le)];
                float* norm_e = m.h_dn_norms.data() + m.h_dn_norm_off[static_cast<size_t>(le)];
                mxfp4_cpu::transpose_mxfp4_row_to_nm(src_e, D_lat, ffe, dst_e, norm_e);
#if defined(__linux__)
                drop_src_pages(src_e, m.exp_dn_bytes_loc(le));
#endif
              }
            });
          }
#if defined(__linux__)
          drop_src_pages(sd, db);
          const uint64_t nm_need = static_cast<uint64_t>(u_ab) + static_cast<uint64_t>(d_ab);
          if (u_mmap && !force_mmap && nm_need <= gguf_pin_rem) {
            const cudaError_t r1 = cudaHostRegister(u_buf, u_ab, cudaHostRegisterPortable);
            const cudaError_t r2 = (r1 == cudaSuccess) ? cudaHostRegister(d_buf, d_ab, cudaHostRegisterPortable) : r1;
            if (r1 == cudaSuccess && r2 == cudaSuccess) {
              d_pinned = true;
              if (gguf_pin_rem != std::numeric_limits<uint64_t>::max()) gguf_pin_rem -= nm_need;
            } else {
              (void)cudaGetLastError();
              if (r1 == cudaSuccess) (void)cudaHostUnregister(u_buf);
            }
          }
#endif
          m.h_up_slab = u_buf;
          m.h_down_slab = d_buf;
          m.h_up_res_slab = r_buf;
          m.h_up_alloc_bytes = u_mmap ? u_ab : ub_dst;
          m.h_down_alloc_bytes = u_mmap ? d_ab : db;
          m.h_up_res_alloc_bytes = (do_asym && u_mmap) ? r_ab : ub_q2;
          m.h_pinned = d_pinned;
          m.h_owned = true;
          m.h_mmap_reg = u_mmap;
          m.h_up_res_mmap = (do_asym && u_mmap);
          m.h_dn_is_nm = true;
          ++p5j_nm_layers;
          if (do_asym) ++p5j_asym_layers;
          if (d_pinned) p5j_pin_bytes += m.h_up_alloc_bytes + m.h_down_alloc_bytes;
          else p5j_unpin_bytes += m.h_up_alloc_bytes + m.h_down_alloc_bytes;
          p5j_res_bytes += m.h_up_res_alloc_bytes;
          continue;
        }

        bool pinned_ok = false;
        const uint64_t g_need = static_cast<uint64_t>(ub) + static_cast<uint64_t>(db);
        if (!force_mmap && ub > 0 && db > 0 && g_need <= gguf_pin_rem) {
          // Pack #5A+/5D: Parallel multi-thread copy + Linux MADV_NOHUGEPAGE + cudaHostRegister
          // avoids synchronous kernel THP direct-compaction storms (208s -> ~20s on 215 GB Flash-422B!).
#if defined(__linux__)
          size_t u_ab = 0, d_ab = 0;
          uint8_t* u_map = linux_nohuge_mmap(ub, u_ab);
          uint8_t* d_map = u_map ? linux_nohuge_mmap(db, d_ab) : nullptr;
          if (u_map && d_map) {
            par_copy(u_map, su, ub, true);
            par_copy(d_map, sd, db, true);
            const cudaError_t r1 = cudaHostRegister(u_map, u_ab, cudaHostRegisterPortable);
            const cudaError_t r2 = (r1 == cudaSuccess) ? cudaHostRegister(d_map, d_ab, cudaHostRegisterPortable) : r1;
            if (r1 == cudaSuccess && r2 == cudaSuccess) {
              m.h_up_slab = u_map;
              m.h_down_slab = d_map;
              m.h_up_alloc_bytes = u_ab;
              m.h_down_alloc_bytes = d_ab;
              m.h_pinned = true;
              m.h_owned = true;
              m.h_mmap_reg = true;
              pinned_ok = true;
            } else {
              (void)cudaGetLastError();
              if (r1 == cudaSuccess) (void)cudaHostUnregister(u_map);
              munmap(u_map, u_ab);
              munmap(d_map, d_ab);
            }
          } else {
            if (u_map) munmap(u_map, u_ab);
            if (d_map) munmap(d_map, d_ab);
          }
#endif
          if (!pinned_ok) {
            const cudaError_t e1 = cudaHostAlloc(&m.h_up_slab, ub, cudaHostAllocPortable);
            const cudaError_t e2 = (e1 == cudaSuccess) ? cudaHostAlloc(&m.h_down_slab, db, cudaHostAllocPortable) : e1;
            if (e1 == cudaSuccess && e2 == cudaSuccess) {
              par_copy(m.h_up_slab, su, ub, true);
              par_copy(m.h_down_slab, sd, db, true);
              m.h_pinned = true;
              m.h_owned = true;
              m.h_mmap_reg = false;
              pinned_ok = true;
            } else {
              (void)cudaGetLastError();
              if (m.h_up_slab) { cudaFreeHost(m.h_up_slab); m.h_up_slab = nullptr; }
              if (m.h_down_slab) { cudaFreeHost(m.h_down_slab); m.h_down_slab = nullptr; }
            }
          }
        }
        if (pinned_ok) {
          const uint64_t used_b = (m.h_up_alloc_bytes + m.h_down_alloc_bytes > 0)
                                      ? (m.h_up_alloc_bytes + m.h_down_alloc_bytes)
                                      : g_need;
          if (gguf_pin_rem != std::numeric_limits<uint64_t>::max()) {
            gguf_pin_rem = (gguf_pin_rem > used_b) ? (gguf_pin_rem - used_b) : 0ULL;
          }
          ++gguf_pin_layers;
          gguf_pin_bytes += used_b;
        } else {
          // Zero-copy mmap fallback: canonical GGUF FITQ-128 / standard GGUF needs zero host duplication!
          m.h_up_slab = const_cast<uint8_t*>(su);
          m.h_down_slab = const_cast<uint8_t*>(sd);
          m.h_pinned = false;
          m.h_owned = false;
          ++gguf_unpin_layers;
          gguf_unpin_bytes += static_cast<uint64_t>(ub) + static_cast<uint64_t>(db);
        }
      }
    }
    if ((gguf_pin_layers > 0 || gguf_unpin_layers > 0) && Rk.rank == 0) {
      std::fprintf(stderr,
                   "mistral5: [GGUF-HOST-TIER] rank0 pinned=%d/%d layers (%.2f GB pinned, %.2f GB mmap+bounce, world_avail=%.2f GB)\n",
                   gguf_pin_layers, gguf_pin_layers + gguf_unpin_layers,
                   static_cast<double>(gguf_pin_bytes) / 1e9,
                   static_cast<double>(gguf_unpin_bytes) / 1e9,
                   static_cast<double>(avail_ram) / 1e9);
    }
    if (p5j_nm_layers > 0 && Rk.rank == 0) {
      const double p5j_sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - p5j_t0).count();
      const char* tier_s =
          (pack5j_asym_up_type == static_cast<int>(GgmlType::VTQ_T2P5)) ? "VTQ_T2P5" : "VTQ_T2";
      std::fprintf(
          stderr,
          "[m5-pack5j] nm_layers=%d asym_layers=%d (edge=%d, up=%s, res_pct=%d%%, dn_tau=%.4g, dn_topk=%d%%) "
          "pinned=%.2fGB unpin=%.2fGB q2res=%.2fGB conv=%.2fs\n",
          p5j_nm_layers, p5j_asym_layers, pack5j_asym_edge_layers, tier_s,
          pack5j_up_res_pct, pack5j_dn_tau, pack5j_dn_topk_pct,
          static_cast<double>(p5j_pin_bytes) / 1e9,
          static_cast<double>(p5j_unpin_bytes) / 1e9,
          static_cast<double>(p5j_res_bytes) / 1e9,
          p5j_sec);
    }
  }

  void prof_begin() {
    if (!prof_on) return;
    VX_CK(cudaSetDevice(ranks[0].dev));
    VX_CK(cudaEventRecord(prof_e0, ranks[0].stream));
  }
  void prof_end(double& dst_ms) {
    if (!prof_on) return;
    VX_CK(cudaSetDevice(ranks[0].dev));
    VX_CK(cudaEventRecord(prof_e1, ranks[0].stream));
    VX_CK(cudaEventSynchronize(prof_e1));
    float ms = 0.0f;
    VX_CK(cudaEventElapsedTime(&ms, prof_e0, prof_e1));
    dst_ms += static_cast<double>(ms);
  }
  void prof_print(const char* tag) {
    if (!prof_on || prof.calls <= 0) return;
    const double d = static_cast<double>(prof.calls);
    const double tot = (prof.wide_res + prof.gdp_proj + prof.gdp_ssm + prof.mqa_proj + prof.mqa_attn +
                        prof.dense_ffn + prof.moe_route + prof.moe_shared + prof.moe_exp + prof.allreduce + prof.lm_head) / d;
    std::printf("[m5-prof %-8s n=%d] tot=%.3fms | wide=%.3f gdp_p=%.3f gdp_s=%.3f mqa_p=%.3f mqa_a=%.3f "
                "dense=%.3f moe_r=%.3f moe_sh=%.3f moe_exp=%.3f ar=%.3f lm=%.3f\n",
                tag, prof.calls, tot,
                prof.wide_res / d, prof.gdp_proj / d, prof.gdp_ssm / d, prof.mqa_proj / d, prof.mqa_attn / d,
                prof.dense_ffn / d, prof.moe_route / d, prof.moe_shared / d, prof.moe_exp / d,
                prof.allreduce / d, prof.lm_head / d);
    std::fflush(stdout);
    prof.reset();
  }

  bool det_mode() const { return cfg.exact_mode || cfg.reproducible; }

  // ---- Unified LL8 Eligibility & Pass-Boundary Epoch Management (P1-06) ----
  bool can_use_ll8(int64_t n_elems) const {
    return ll8_enabled && n_elems > 0 && static_cast<size_t>(n_elems) <= ll8_stride;
  }

  M5CollectivePlan plan_fused_ar(M5CollectiveOp op, int R) const {
    const int64_t need = (op == M5CollectiveOp::MoeRoutedNorm)
                             ? (static_cast<int64_t>(R) * (D_lat + D))
                             : (static_cast<int64_t>(R) * D);
    if (!can_use_ll8(need) || (ll8_stride & 3ULL) != 0ULL) {
      M5CollectivePlan fb{};
      fb.mode = (tp_topo.world <= 1) ? M5FusedArMode::BypassSingleGpu : M5FusedArMode::FallbackUnfused;
      return fb;
    }
    const int eff_pack_mode = (ll8_f16_policy == M5P2pPolicy::ForceOff) ? 0 : (p2p_nvlink ? 4 : 3);
    return plan_m5_fused_collective(tp_topo, op, R, D, D_lat, ll8_enabled, ll8_is_host,
                                    eff_pack_mode, det_mode(), /*has_hier=*/false, ll16_fused_env,
                                    /*force_ll8=*/false, /*allow_tail_ll16=*/p2p_nvlink, ll8_stride);
  }

  void begin_ll8_pass() {
    if (!ll8_enabled) return;
    cur_sync_id = ll8_next_slot;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
    }
  }

  bool try_eager_fused_ar_wide_res_to_ffn(int l, int R) {
    if (W <= 1 || R <= 0 || R > kLl8MaxRows) return false;
    const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R);
    if (!plan.is_fused()) return false;
    prof_begin();
    if (cur_sync_id >= 256) begin_ll8_pass();
    const int sid = cur_sync_id++;
    ll8_next_slot = (sid + 1) & 3;
    ll8_eager_pending = true;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
      const float* fnw = (lw.ffn_kind == model::FfnKind::DenseReLU2) ? lw.dense.ffn_norm : lw.moe.ffn_norm;
      kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
          ll8_peers, r, W, plan.use_ll16_bf16,
          Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_streams,
          lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
          lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
          lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2], fnw, Rk.d_x_ffn,
          0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
    }
    prof_end(prof.allreduce);
    return true;
  }

  bool try_eager_fused_ar_wide_res_to_next(int l, bool is_ffn_wr, int R) {
    if (W <= 1 || R <= 0 || R > kLl8MaxRows) return false;
    const int next_l = l + 1;
    const bool next_is_moe = (next_l < hp.n_layer) && (ffn_kinds[static_cast<size_t>(next_l)] == model::FfnKind::MoE);
    const M5CollectivePlan plan = plan_fused_ar(
        next_is_moe ? M5CollectiveOp::WideResDualNorm : M5CollectiveOp::WideResSingleNorm, R);
    if (!plan.is_fused()) return false;
    prof_begin();
    if (cur_sync_id >= 256) begin_ll8_pass();
    const int sid = cur_sync_id++;
    ll8_next_slot = (sid + 1) & 3;
    ll8_eager_pending = true;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
      const WideResWeights& wr = is_ffn_wr ? lw.ffn_wr : lw.attn_wr;
      if (next_l < hp.n_layer) {
        const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
        const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
        if (next_is_moe) {
          kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
              ll8_peers, r, W, plan.use_ll16_bf16,
              Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
              Rk.d_ar_buf, Rk.d_streams,
              wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
              wr.write_w[0], wr.write_w[1], wr.write_w[2],
              nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
              nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm, Rk.d_x_sc,
              rms_eps, R, D, Rk.stream);
        } else {
          kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
              ll8_peers, r, W, plan.use_ll16_bf16,
              Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
              Rk.d_ar_buf, Rk.d_streams,
              wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
              wr.write_w[0], wr.write_w[1], wr.write_w[2],
              nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
              0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
        }
      } else {
        kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
            ll8_peers, r, W, plan.use_ll16_bf16,
            Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
            Rk.d_ar_buf, Rk.d_streams,
            wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2],
            Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm, Rk.d_h_final,
            0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
      }
    }
    prof_end(prof.allreduce);
    return true;
  }

  bool try_eager_fused_ar_moe_routed_norm(int layer_idx, bool is_mtp, int R) {
    if (W <= 1 || R <= 0 || R > kLl8MaxRows) return false;
    const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::MoeRoutedNorm, R);
    if (!plan.is_fused()) return false;
    prof_begin();
    if (cur_sync_id >= 256) begin_ll8_pass();
    const int sid = cur_sync_id++;
    ll8_next_slot = (sid + 1) & 3;
    ll8_eager_pending = true;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      kern::launch_m5_ll16_bf16_ar_moe_routed_norm(
          ll8_peers, r, W, plan.use_ll16_bf16,
          Rk.d_ll8_epoch, sid, ll8_stride, plan.ctas_per_row,
          Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, D, Rk.stream);
    }
    prof_end(prof.allreduce);
    return true;
  }

  bool try_eager_fused_ar_mtp_add2_norm(int R) {
    if (W <= 1 || R <= 0 || R > kLl8MaxRows || !ranks[0].mtp.moe.sc_norm) return false;
    const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::MtpAdd2RmsNorm, R);
    if (!plan.is_fused()) return false;
    prof_begin();
    if (cur_sync_id >= 256) begin_ll8_pass();
    const int sid = cur_sync_id++;
    ll8_next_slot = (sid + 1) & 3;
    ll8_eager_pending = true;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_ll16_bf16_ar_add2_rmsnorm(
          ll8_peers, r, W, plan.use_ll16_bf16,
          Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_mtp_x, Rk.d_mtp_res,
          Rk.mtp.moe.ffn_norm, Rk.d_x_ffn,
          Rk.mtp.moe.sc_norm, Rk.d_x_sc, rms_eps, R, D, Rk.stream);
    }
    prof_end(prof.allreduce);
    return true;
  }

  bool enqueue_rank_fused_ar_wide_res_to_ffn(int r, RankCtx& Rk, const LayerWeights& lw, int R, int& sync_id) {
    if (W <= 1) return false;
    const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R);
    if (!plan.is_fused()) return false;
    if (sync_id >= 256) {
      kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
      sync_id = 0;
    }
    const int sid = sync_id++;
    const float* fnw = (lw.ffn_kind == model::FfnKind::DenseReLU2) ? lw.dense.ffn_norm : lw.moe.ffn_norm;
    kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
        ll8_peers, r, W, plan.use_ll16_bf16,
        Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
        Rk.d_ar_buf, Rk.d_streams,
        lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
        lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
        lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2], fnw, Rk.d_x_ffn,
        0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
    return true;
  }

  bool enqueue_rank_fused_ar_wide_res_to_next(int r, RankCtx& Rk, const WideResWeights& wr, int next_l, int R, int& sync_id) {
    if (W <= 1) return false;
    const bool next_is_moe = (next_l < hp.n_layer) &&
                             (Rk.layers[static_cast<size_t>(next_l)].ffn_kind == model::FfnKind::MoE);
    const M5CollectivePlan plan = plan_fused_ar(
        next_is_moe ? M5CollectiveOp::WideResDualNorm : M5CollectiveOp::WideResSingleNorm, R);
    if (!plan.is_fused()) return false;
    if (sync_id >= 256) {
      kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
      sync_id = 0;
    }
    const int sid = sync_id++;
    if (next_l < hp.n_layer) {
      const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
      const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
      if (next_is_moe) {
        kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
            ll8_peers, r, W, plan.use_ll16_bf16,
            Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
            Rk.d_ar_buf, Rk.d_streams,
            wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2],
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
            nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm, Rk.d_x_sc,
            rms_eps, R, D, Rk.stream);
      } else {
        kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
            ll8_peers, r, W, plan.use_ll16_bf16,
            Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
            Rk.d_ar_buf, Rk.d_streams,
            wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2],
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
            0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
      }
    } else {
      kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
          ll8_peers, r, W, plan.use_ll16_bf16,
          Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_streams,
          wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2],
          Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm, Rk.d_h_final,
          0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
    }
    return true;
  }

  // ---- Multi-GPU AllReduce on RankCtx::d_ar_buf (n_elems contiguous floats) ----
  void allreduce_ar_buf(int64_t n_elems, bool force_f32 = false) {
    if (W <= 1 || n_elems <= 0) return;
    prof_begin();
    if (can_use_ll8(n_elems)) {
      if (cur_sync_id >= 256) {
        begin_ll8_pass();
      }
      const int sid = cur_sync_id++;
      ll8_next_slot = (sid + 1) & 3;
      ll8_eager_pending = true;
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_ll8_allreduce(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                      Rk.d_ar_buf, n_elems, Rk.stream, ll8_use_f16 && !force_f32,
                                      ll8_use_fp8 && !force_f32);
      }
      prof_end(prof.allreduce);
      return;
    }
    const bool use_f32 = force_f32 || cfg.exact_mode || cfg.reproducible;
    const int p = ar_parity;
    ar_parity ^= 1;

    if (p2p_all) {
      const bool use_1root = (!p2p_nvlink && W >= 4);
      kern::PeerPtrs8 peers{};
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        // Double-buffered ping-pong barrier: only wait for peers to finish reading parity `p` from TWO AllReduces ago!
        if (ar_buf_in_use[p]) {
          if (use_1root && r != p2p_root) {
            VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(p2p_root)].ar_done[p], 0));
          } else {
            for (int o = 0; o < W; ++o) {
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
          peers.ptr[r] = Rk.d_ar_f32[p];
        } else {
          kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[p], n_elems, Rk.stream);
          peers.ptr[r] = Rk.d_ar_f16[p];
        }
        VX_CK(cudaEventRecord(Rk.ar_ready[p], Rk.stream));
      }
      if (use_1root) {
        // Mixed PCIe+NVLink topology (when explicitly opted in via VX_M5_P2P=1):
        // 1-Root Reduce on p2p_root (inside NVLink clique!) + Broadcast cuts cross-PCIe traffic by 4.5x!
        RankCtx& Root = ranks[static_cast<size_t>(p2p_root)];
        VX_CK(cudaSetDevice(Root.dev));
        for (int o = 0; o < W; ++o) {
          if (o != p2p_root) VX_CK(cudaStreamWaitEvent(Root.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
        }
        if (use_f32) {
          kern::launch_m5_p2p_allreduce_f32(peers, p2p_root, W, Root.d_ar_buf, n_elems, Root.stream);
          VX_CK(cudaMemcpyAsync(Root.d_ar_f32[p], Root.d_ar_buf, static_cast<size_t>(n_elems) * sizeof(float),
                                cudaMemcpyDeviceToDevice, Root.stream));
        } else {
          // Fused FP16 reduce + round-back so Root and non-root ranks consume 100% bit-identical values (P1-07).
          kern::launch_m5_p2p_allreduce_f16_root(peers, W, Root.d_ar_buf, Root.d_ar_f16[p], n_elems, Root.stream);
        }
        VX_CK(cudaEventRecord(Root.ar_done[p], Root.stream));

        kern::PeerPtrs8 bcast_peer{};
        bcast_peer.ptr[0] = use_f32 ? static_cast<const void*>(Root.d_ar_f32[p])
                                    : static_cast<const void*>(Root.d_ar_f16[p]);
        for (int r = 0; r < W; ++r) {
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

      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int o = 0; o < W; ++o) {
          if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
        }
        if (use_f32) {
          kern::launch_m5_p2p_allreduce_f32(peers, r, W, Rk.d_ar_buf, n_elems, Rk.stream);
        } else {
          kern::launch_m5_p2p_allreduce_f16(peers, r, W, Rk.d_ar_buf, n_elems, Rk.stream);
        }
        VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
      }
      ar_buf_in_use[p] = true;
      prof_end(prof.allreduce);
      return;
    }

    // Zero-Sync Mapped-Host FP16 Prefill AllReduce (PCIe / no-P2P, non-deterministic):
    // Each GPU converts F32->FP16 in VRAM, DMAs FP16 to mapped host RAM, waits peers via GPU event (zero host sync!),
    // then reads own data from local VRAM + peers from mapped host RAM via 128-bit coherent ld.global.cv.v4.u32!
    if (!use_f32 && host_ar_f16_ready) {
      // Full-Duplex Chunked DMA-Staged Prefill AllReduce (W == 2, !p2p_all):
      // copy_stream pushes D2H chunks while stream simultaneously pulls peer H2D chunks in the opposite
      // PCIe direction (full-duplex ~59 GB/s!) and reduces 100% in local GDDR7 (~1,600 GB/s) instead of
      // slow ~4 GB/s SM zero-copy PCIe reads!
      if (W == 2 && n_elems >= 32768 && ranks[0].d_ar_peer_f16 != nullptr && ranks[1].d_ar_peer_f16 != nullptr) {
        const int n_ch = (n_elems >= 262144) ? RankCtx::kArDmaChunks : 4;
        const int64_t ch_step = ((n_elems + n_ch - 1) / n_ch + 7) & ~int64_t(7);
        int64_t ch_off[RankCtx::kArDmaChunks];
        int64_t ch_cnt[RankCtx::kArDmaChunks];
        int actual_ch = 0;
        for (int c = 0; c < n_ch; ++c) {
          const int64_t o = static_cast<int64_t>(c) * ch_step;
          if (o >= n_elems) break;
          ch_off[actual_ch] = o;
          ch_cnt[actual_ch] = std::min(ch_step, n_elems - o);
          ++actual_ch;
        }
        for (int r = 0; r < 2; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (ar_buf_in_use[p]) {
            VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(r ^ 1)].ar_done[p], 0));
          }
          kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[p], n_elems, Rk.stream);
          VX_CK(cudaEventRecord(Rk.ar_f16_conv[p], Rk.stream));
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.ar_f16_conv[p], 0));
          for (int c = 0; c < actual_ch; ++c) {
            VX_CK(cudaMemcpyAsync(Rk.h_ar_f16[p] + ch_off[c], Rk.d_ar_f16[p] + ch_off[c],
                                  static_cast<size_t>(ch_cnt[c]) * sizeof(__half),
                                  cudaMemcpyDeviceToHost, Rk.copy_stream));
            VX_CK(cudaEventRecord(Rk.ar_ch_d2h[p][c], Rk.copy_stream));
          }
        }
        for (int r = 0; r < 2; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          RankCtx& Peer = ranks[static_cast<size_t>(r ^ 1)];
          VX_CK(cudaSetDevice(Rk.dev));
          for (int c = 0; c < actual_ch; ++c) {
            VX_CK(cudaStreamWaitEvent(Rk.stream, Peer.ar_ch_d2h[p][c], 0));
            VX_CK(cudaMemcpyAsync(Rk.d_ar_peer_f16 + ch_off[c], Peer.h_ar_f16[p] + ch_off[c],
                                  static_cast<size_t>(ch_cnt[c]) * sizeof(__half),
                                  cudaMemcpyHostToDevice, Rk.stream));
          }
          kern::PeerPtrs8 peers{};
          peers.ptr[r] = Rk.d_ar_f16[p];
          peers.ptr[r ^ 1] = Rk.d_ar_peer_f16;
          kern::launch_m5_p2p_allreduce_f16(peers, r, 2, Rk.d_ar_buf, n_elems, Rk.stream);
          VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.ar_ch_d2h[p][actual_ch - 1], 0));
          VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
        }
        ar_buf_in_use[p] = true;
        prof_end(prof.allreduce);
        return;
      }
      const size_t f16_bytes = static_cast<size_t>(n_elems) * sizeof(__half);
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (ar_buf_in_use[p]) {
          for (int o = 0; o < W; ++o) {
            if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_done[p], 0));
          }
        }
        kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[p], n_elems, Rk.stream);
        VX_CK(cudaMemcpyAsync(Rk.h_ar_f16[p], Rk.d_ar_f16[p], f16_bytes, cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaEventRecord(Rk.ar_ready[p], Rk.stream));
      }
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::PeerPtrs8 peers{};
        for (int o = 0; o < W; ++o) {
          if (o == r) {
            peers.ptr[o] = Rk.d_ar_f16[p];
          } else {
            VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
            peers.ptr[o] = Rk.d_host_ar_f16_peer[p][o];
          }
        }
        kern::launch_m5_p2p_allreduce_f16(peers, r, W, Rk.d_ar_buf, n_elems, Rk.stream);
        VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
      }
      ar_buf_in_use[p] = true;
      prof_end(prof.allreduce);
      return;
    }

    // Host-pinned FP32 fallback AllReduce (PCIe-only exact/reproducible, or non-mappable host)
    const size_t bytes = static_cast<size_t>(n_elems) * sizeof(float);
    if (host_ar_bcast_inflight) {
      // Wait for every peer rank [1..W-1] to finish reading `ranks[0].h_ar_buf` from the previous
      // host broadcast before rank 0's next D2H overwrites `ranks[0].h_ar_buf`.
      VX_CK(cudaSetDevice(ranks[0].dev));
      for (int o = 1; o < W; ++o) {
        VX_CK(cudaStreamWaitEvent(ranks[0].stream, ranks[static_cast<size_t>(o)].ar_done[0], 0));
      }
      host_ar_bcast_inflight = false;
    }
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.h_ar_buf, Rk.d_ar_buf, bytes, cudaMemcpyDeviceToHost, Rk.stream));
    }
    for (int r = 0; r < W; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    float* acc = ranks[0].h_ar_buf;
    const int sum_nt = (n_elems >= 65536 && n_elems <= static_cast<int64_t>(std::numeric_limits<int>::max()))
                           ? std::min(load_threads, 8)
                           : 1;
    if (sum_nt > 1) {
      run_parallel_range(sum_nt, 0, static_cast<int>(n_elems), [&](int a, int b) {
        for (int i = a; i < b; ++i) acc[i] = 0.0f + acc[i];
        for (int r = 1; r < W; ++r) {
          const float* src = ranks[static_cast<size_t>(r)].h_ar_buf;
          for (int i = a; i < b; ++i) acc[i] += src[i];
        }
      });
    } else {
      for (int64_t i = 0; i < n_elems; ++i) acc[i] = 0.0f + acc[i];
      for (int r = 1; r < W; ++r) {
        const float* src = ranks[static_cast<size_t>(r)].h_ar_buf;
        for (int64_t i = 0; i < n_elems; ++i) acc[i] += src[i];
      }
    }
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_ar_buf, acc, bytes, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.ar_done[0], Rk.stream));
    }
    host_ar_bcast_inflight = true;
    prof_end(prof.allreduce);
  }

  bool same_fitq1_input(const DevMatrix& a, const DevMatrix& b) const {
    return a.fitq1_kind != 0 && b.fitq1_kind != 0 &&
           a.cols == b.cols && a.fitq1_rot_in == b.fitq1_rot_in &&
           a.fitq1_sign_in == b.fitq1_sign_in;
  }

  void run_gdp_projs(RankCtx& Rk, const GdpLayerWeights& g, int R, int conv_C, bool det,
                     bool x_q8_ready = false) {
    const bool r_q8_ok = kern::m5_q8_dp4a_active_for_r(R);
    bool q8_mix_ready = x_q8_ready && !det && !cfg.exact_mode && r_q8_ok && (Rk.d_q8_x != nullptr);
    if (g.qkv_gate_fused) {
      if (g.qkv_w.fitq1_kind == 1) {
        prepare_fitq1_input(Rk, g.qkv_w, Rk.d_x_mix, R, false);
        const bool use_a16 = fitq1_mat_uses_a16(g.qkv_w);
        fitq1::launch_m5_fitq1_packed_linear_split2(
            g.qkv_w.fitq1_code, static_cast<const uint32_t*>(g.qkv_w.ptr), g.qkv_w.fitq1_s_row,
            g.qkv_w.fitq1_out_signs, g.qkv_w.fitq1_unit, g.qkv_w.fitq1_c256, g.qkv_w.fitq1_rot_out,
            Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
            R, conv_C, Rk.H_l * 768, D, Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
            use_a16, det, Rk.stream);
      } else if (g.qkv_w.fitq1_kind == 2) {
        prepare_fitq1_input(Rk, g.qkv_w, Rk.d_x_mix, R, false);
        const bool use_a16 = fitq1_mat_uses_a16(g.qkv_w);
        fitq1::launch_m5_fitq1_plain8_linear_split2(
            static_cast<const uint8_t*>(g.qkv_w.ptr), g.qkv_w.fitq1_s_row,
            g.qkv_w.fitq1_out_signs, g.qkv_w.fitq1_rot_out,
            Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
            R, conv_C, Rk.H_l * 768, D, Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
            use_a16, det, Rk.stream);
      } else {
        bool bw_qkvg_done = false;
#if defined(CX_ARCH_PACK_BLACKWELL)
        if (!cfg.exact_mode && !det &&
            vx::arch::blackwell::bw_m5_q8_mxfp8_prefill_active(g.qkv_w.type, R, D, det)) {
          const size_t q8_rb = static_cast<size_t>(D >> 5) * 34ULL;
          const uint8_t* w_base = static_cast<const uint8_t*>(g.qkv_w.ptr);
          const uint8_t* w_gate = w_base + static_cast<size_t>(conv_C) * q8_rb;
          if (vx::arch::blackwell::bw_m5_try_linear(g.qkv_w.type, w_base, Rk.d_x_mix, Rk.d_qkv,
                                                    R, conv_C, D, D, conv_C, false, false, false, Rk.stream) &&
              vx::arch::blackwell::bw_m5_try_linear(g.qkv_w.type, w_gate, Rk.d_x_mix, Rk.d_z_gate,
                                                    R, Rk.H_l * 64, D, D, Rk.H_l * 64, false, false, false, Rk.stream)) {
            bw_qkvg_done = true;
          }
        }
#endif
        if (!bw_qkvg_done) {
          if (g.qkv_w.f16_ptr != nullptr && !cfg.exact_mode && !det && R >= 8) {
            kern::launch_m5_linear_split2(&Rk.cublas, static_cast<uint32_t>(GgmlType::F16), g.qkv_w.f16_ptr, Rk.d_x_mix,
                                          Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
                                          R, conv_C, Rk.H_l * 768, D, D, false, false, nullptr, Rk.stream);
          } else if (q8_mix_ready && g.qkv_w.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
            kern::launch_m5_linear_split2_preq8(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix,
                                                Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
                                                R, conv_C, Rk.H_l * 768, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
          } else {
            kern::launch_m5_linear_split2(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix,
                                          Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
                                          R, conv_C, Rk.H_l * 768, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            if (!det && !cfg.exact_mode && r_q8_ok && Rk.d_q8_x != nullptr &&
                g.qkv_w.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
              q8_mix_ready = true;
            }
          }
        }
      }
    } else {
      const DevMatrix* last_in = nullptr;
      auto run_mix_q8 = [&](const DevMatrix& mat, float* y, int M, int ldy, bool reuse_f1) {
        run_linear_mat(Rk, mat, Rk.d_x_mix, y, R, M, D, D, ldy, false, det, reuse_f1, true, q8_mix_ready);
        if (!det && !cfg.exact_mode && r_q8_ok && Rk.d_q8_x != nullptr &&
            mat.fitq1_kind == 0 && mat.type == static_cast<uint32_t>(GgmlType::Q8_0) &&
            !(mat.f16_ptr != nullptr && R >= 8)) {
          q8_mix_ready = true;
        }
      };
      if (g.qkv_fused) {
        run_mix_q8(g.qkv_w, Rk.d_qkv, conv_C, conv_C, false);
      } else {
        run_mix_q8(g.attn_q, Rk.d_qkv, Rk.H_l * 128, conv_C, false);
        if (g.attn_q.fitq1_kind != 0) last_in = &g.attn_q;
        const bool rk = last_in && same_fitq1_input(*last_in, g.attn_k);
        run_mix_q8(g.attn_k, Rk.d_qkv + Rk.H_l * 128, Rk.H_l * 384, conv_C, rk);
        if (g.attn_k.fitq1_kind != 0) last_in = &g.attn_k;
        const bool rv = last_in && same_fitq1_input(*last_in, g.attn_v);
        run_mix_q8(g.attn_v, Rk.d_qkv + Rk.H_l * 512, Rk.H_l * 192, conv_C, rv);
        if (g.attn_v.fitq1_kind != 0) last_in = &g.attn_v;
      }
      const bool rg = last_in && same_fitq1_input(*last_in, g.attn_gate);
      run_mix_q8(g.attn_gate, Rk.d_z_gate, Rk.H_l * 64, Rk.H_l * 64, rg);
    }
    if (g.ab_fused) {
      if (g.ab_w.f16_ptr != nullptr && !cfg.exact_mode && !det && R >= 8) {
        kern::launch_m5_linear_split2(&Rk.cublas, static_cast<uint32_t>(GgmlType::F16), g.ab_w.f16_ptr, Rk.d_x_mix,
                                      Rk.d_a_buf, Rk.H_l, Rk.d_b_buf, Rk.H_l * 3,
                                      R, Rk.H_l, Rk.H_l * 4, D, D, false, false, nullptr, Rk.stream);
      } else if (q8_mix_ready && g.ab_w.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
        kern::launch_m5_linear_split2_preq8(&Rk.cublas, g.ab_w.type, g.ab_w.ptr, Rk.d_x_mix,
                                            Rk.d_a_buf, Rk.H_l, Rk.d_b_buf, Rk.H_l * 3,
                                            R, Rk.H_l, Rk.H_l * 4, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      } else {
        kern::launch_m5_linear_split2(&Rk.cublas, g.ab_w.type, g.ab_w.ptr, Rk.d_x_mix,
                                      Rk.d_a_buf, Rk.H_l, Rk.d_b_buf, Rk.H_l * 3,
                                      R, Rk.H_l, Rk.H_l * 4, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      }
    } else {
      run_linear_mat(Rk, g.ssm_alpha, Rk.d_x_mix, Rk.d_a_buf, R, Rk.H_l, D, D, Rk.H_l, false, det, false, true, q8_mix_ready);
      if (!det && !cfg.exact_mode && r_q8_ok && Rk.d_q8_x != nullptr &&
          g.ssm_alpha.fitq1_kind == 0 && g.ssm_alpha.type == static_cast<uint32_t>(GgmlType::Q8_0) &&
          !(g.ssm_alpha.f16_ptr != nullptr && R >= 8)) {
        q8_mix_ready = true;
      }
      run_linear_mat(Rk, g.ssm_beta, Rk.d_x_mix, Rk.d_b_buf, R, Rk.H_l * 3, D, D, Rk.H_l * 3, false, det, false, true, q8_mix_ready);
    }
  }

  void run_clamped_mlp(RankCtx& Rk, const DevMatrix& up, const DevMatrix& down,
                       const float* x_in, float* y_out, int R, int inter, bool det,
                       bool x_q8_ready = false) {
    run_linear_mat(Rk, up, x_in, Rk.d_ff_h, R, inter, D, D, inter, false, det, false, true, x_q8_ready);
    if (down.fitq1_kind != 0) {
      prepare_fitq1_input(Rk, down, Rk.d_ff_h, R, /*apply_relu2=*/true);
      run_linear_mat(Rk, down, Rk.d_ff_h, y_out, R, D, inter, inter, D, false, det, /*reuse_fitq1_input=*/true);
    } else if (!det && !cfg.exact_mode && kern::m5_q8_dp4a_active_for_r(R) && Rk.d_q8_x != nullptr &&
               down.type == static_cast<uint32_t>(GgmlType::Q8_0) &&
               !(down.f16_ptr != nullptr && R >= 8) &&
               kern::m5_hopper_fuse_q8_enabled() && ((static_cast<int64_t>(R) * inter) & 31) == 0) {
      kern::launch_m5_clamped_relu2_q8(Rk.d_ff_h, Rk.d_q8_x, static_cast<int64_t>(R) * inter, clamp_c, Rk.stream);
      run_linear_mat(Rk, down, Rk.d_ff_h, y_out, R, D, inter, inter, D, false, det, false, true, /*x_q8_ready=*/true);
    } else {
      kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * inter, clamp_c, Rk.stream);
      run_linear_mat(Rk, down, Rk.d_ff_h, y_out, R, D, inter, inter, D, false, det);
    }
  }

  void gather_embeddings_to_gpus(const std::vector<int32_t>& tokens,
                                 const std::vector<vision::VisionSpan>* vision_spans = nullptr,
                                 int chunk_tok_off = 0) {
    if (emb_inflight) {
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].emb_done));
      }
      emb_inflight = false;
    }
    const int R = static_cast<int>(tokens.size());
    const int nt = (R >= 64 && load_threads > 1) ? std::min(load_threads, R / 32) : 1;
    run_parallel_range(nt, 0, R, [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        decode_token_embedding_row(tokens[static_cast<size_t>(r)], h_emb_pinned + static_cast<size_t>(r) * D);
      }
    });
    if (vision_spans && !vision_spans->empty()) {
      for (const auto& sp : *vision_spans) {
        if (!sp.embeds || sp.n_tokens <= 0) continue;
        if (sp.hidden_dim != D) {
          fail("mistral5: vision embedding hidden_dim {} != model embedding_length {}", sp.hidden_dim, D);
        }
        const int ov_beg = std::max(chunk_tok_off, sp.token_offset);
        const int ov_end = std::min(chunk_tok_off + R, sp.token_offset + sp.n_tokens);
        if (ov_beg >= ov_end) continue;
        const int64_t src_tok0 = static_cast<int64_t>(sp.embed_offset) + static_cast<int64_t>(ov_beg - sp.token_offset);
        const int64_t cnt = static_cast<int64_t>(ov_end - ov_beg);
        if (src_tok0 < 0 || static_cast<size_t>(src_tok0 + cnt) * static_cast<size_t>(D) > sp.embeds->size()) {
          fail("mistral5: vision span embedding slice out of bounds (off={}, cnt={}, total={})",
               src_tok0, cnt, sp.embeds->size() / static_cast<size_t>(D));
        }
        std::memcpy(h_emb_pinned + static_cast<size_t>(ov_beg - chunk_tok_off) * static_cast<size_t>(D),
                    sp.embeds->data() + static_cast<size_t>(src_tok0) * static_cast<size_t>(D),
                    static_cast<size_t>(cnt) * static_cast<size_t>(D) * sizeof(float));
      }
    }
    const size_t bytes = static_cast<size_t>(R) * D * sizeof(float);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_emb, h_emb_pinned, bytes, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.emb_done, Rk.stream));
    }
    emb_inflight = true;
  }

  void enqueue_dsa_topk_tiled(RankCtx& Rk, int R, const void* idx_k_pool, int n_kv_layers, int eff_kv_l,
                              bool det = false, bool single_slot_prefill = false, int max_kv_len = 0) {
    if (R <= 0) return;
    if (!Rk.d_idx_scores || !Rk.d_idx_topk || Rk.dsa_scores_rows_cap <= 0 || R > Rk.buf_rows) {
      fail("mistral5: DSA sparse scratch not pre-allocated for R={} (buf_rows={}, max_context={})",
           R, Rk.buf_rows, cfg.max_context);
    }
    int nr = 0;
    for (int r0 = 0; r0 < R; r0 += nr) {
      // More rows per pass only when this very pass runs the compact-stride scorer: every other kernel strides the
      // score buffer by max_context and must keep the allocated row count.
      auto score_stride = [&](int rows) {
        return kern::m5_dsa_prefill_score_stride(rows, cfg.max_context, idx_H, idx_D, kv_is_f32,
                                                 det, single_slot_prefill, max_kv_len);
      };
      int stride = score_stride(R - r0);
      nr = std::min(plan::mistral5_dsa_rows_for_stride(Rk.dsa_scores_rows_cap, cfg.max_context, stride), R - r0);
      if (stride > 0 && score_stride(nr) == 0) {
        stride = 0;
        nr = std::min(Rk.dsa_scores_rows_cap, R - r0);
      }
      kern::launch_m5_dsa_topk(
          Rk.d_idx_q + static_cast<size_t>(r0) * idx_H * idx_D,
          Rk.d_idx_w + static_cast<size_t>(r0) * idx_H,
          idx_k_pool,
          Rk.d_slot_ids + r0, Rk.d_pos_ids + r0,
          nr, cfg.max_context, n_kv_layers, eff_kv_l,
          idx_H, idx_D, idx_topk, kv_is_f32,
          Rk.d_idx_scores,
          Rk.d_idx_topk + static_cast<size_t>(r0) * idx_topk,
          Rk.stream, det, single_slot_prefill, max_kv_len, stride,
          static_cast<size_t>(Rk.dsa_scores_rows_cap) * static_cast<size_t>(cfg.max_context));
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

  bool can_use_fused_lm_argmax(int R, bool want_logits) const {
    if (want_logits || R <= 0 || R > kLl8MaxRows || (D & 31) != 0) return false;
    for (int r = 0; r < W; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      if (Rk.V_l <= 0) return false;
      const bool q8_ok = (Rk.lm_head.fitq1_kind == 0 && Rk.lm_head.type == static_cast<uint32_t>(GgmlType::Q8_0));
      const bool p8_ok = (Rk.lm_head.fitq1_kind == 2 && Rk.lm_head.fitq1_rot_out == 1 && (D & 15) == 0);
      if (!q8_ok && !p8_ok) return false;
    }
    return true;
  }

  bool can_use_fast_graph(int R, bool want_logits, int eff_topk = 0, bool any_pen = false,
                          bool is_mtp = false) const {
    if (!(is_mtp ? mtp_graphs_enabled : graphs_enabled) || R < 1 || R > kLl8MaxRows) return false;
    if (R * K_top > ranks[0].max_cells_cap) return false;
    const bool need_logits_buf = want_logits || (eff_topk > 0) || any_pen;
    if (need_logits_buf || !can_use_fused_lm_argmax(R, false)) {
      for (int r = 0; r < W; ++r) {
        if (R > ranks[static_cast<size_t>(r)].logits_rows_cap) return false;
      }
    }
    return true;
  }

  // ---- Shared Sparse MQA + DSA Block (used by both trunk layers and MTP blk.0!) ----
  void run_mqa_dsa(int R, int max_kv_len, bool is_prefill_single, int pf_slot, int pf_pos0,
                   int n_kv_layers, int kv_l, bool is_mtp, bool skip_ar = false) {
    const bool need_sparse = (max_kv_len > idx_topk);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MqaLayerWeights& m = is_mtp ? Rk.mtp.mqa : Rk.layers[static_cast<size_t>(kv_l)].mqa;
      const int eff_kv_l = is_mtp ? 0 : Rk.layers[static_cast<size_t>(kv_l)].mixer_idx;
      void* kv_k_pool = is_mtp ? Rk.d_mtp_kv_k : Rk.d_kv_k;
      void* kv_v_pool = is_mtp ? Rk.d_mtp_kv_v : Rk.d_kv_v;
      void* kv_ks_pool = is_mtp ? Rk.d_mtp_kv_k_scale : Rk.d_kv_k_scale;
      void* kv_vs_pool = is_mtp ? Rk.d_mtp_kv_v_scale : Rk.d_kv_v_scale;
      void* idx_k_pool = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;

      if (prof_on && r == 0) prof_begin();
      const bool det = det_mode();
      const DevMatrix* last_in = nullptr;
      run_linear_mat(Rk, m.attn_q, Rk.d_x_mix, Rk.d_q_mqa, R, Rk.Q_l * 256, D, D, Rk.Q_l * 256, false, det, false);
      if (m.attn_q.fitq1_kind != 0) last_in = &m.attn_q;
      const bool rk = last_in && same_fitq1_input(*last_in, m.attn_k);
      run_linear_mat(Rk, m.attn_k, Rk.d_x_mix, Rk.d_k_mqa, R, 256, D, D, 256, false, det, rk);
      if (m.attn_k.fitq1_kind != 0) last_in = &m.attn_k;
      const bool rv = last_in && same_fitq1_input(*last_in, m.attn_v);
      run_linear_mat(Rk, m.attn_v, Rk.d_x_mix, Rk.d_v_mqa, R, 256, D, D, 256, false, det, rv);
      if (m.attn_v.fitq1_kind != 0) last_in = &m.attn_v;
      const bool rix = last_in && same_fitq1_input(*last_in, m.idx_k);
      run_linear_mat(Rk, m.idx_k, Rk.d_x_mix, Rk.d_k_idx_raw, R, idx_D, D, D, idx_D, false, det, rix);
      kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                                Rk.d_k_idx, R, idx_D, Rk.stream);
      if (prof_on && r == 0) prof_end(prof.mqa_proj);

      if (prof_on && r == 0) prof_begin();
      const KvMode eff_kv_mode = is_mtp ? mtp_kv_mode : cfg.kv_mode;
      kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                                kv_k_pool, kv_v_pool, idx_k_pool,
                                Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                                eff_kv_mode, Rk.stream, kv_ks_pool, kv_vs_pool);

      const int32_t* sparse_ptr = nullptr;
      if (need_sparse) {
        kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                                  Rk.d_q_ln, R, D, Rk.stream);
        run_linear_mat(Rk, m.idx_q_b, Rk.d_q_ln, Rk.d_idx_q, R, idx_H * idx_D, D, D, idx_H * idx_D, false, det);
        run_linear_mat(Rk, m.idx_proj, Rk.d_x_mix, Rk.d_idx_w, R, idx_H, D, D, idx_H, false, det);
        enqueue_dsa_topk_tiled(Rk, R, idx_k_pool, n_kv_layers, eff_kv_l, det, is_prefill_single, max_kv_len);
        sparse_ptr = Rk.d_idx_topk;
      }

      if (is_prefill_single && R > 64 && !det) {
        const size_t slot_elems = (static_cast<size_t>(pf_slot) * n_kv_layers + eff_kv_l) * cfg.max_context * 256ULL;
        const size_t k_off = kv_k_span_bytes(eff_kv_mode, slot_elems);
        const size_t v_off = kv_v_span_bytes(eff_kv_mode, slot_elems);
        const size_t ks_off = kv_k_scale_span_bytes(eff_kv_mode, slot_elems);
        const size_t vs_off = kv_v_scale_span_bytes(eff_kv_mode, slot_elems);
        const void* ks_slot = kv_ks_pool ? (static_cast<const uint8_t*>(kv_ks_pool) + ks_off) : nullptr;
        const void* vs_slot = kv_vs_pool ? (static_cast<const uint8_t*>(kv_vs_pool) + vs_off) : nullptr;
        kern::launch_m5_mqa_prefill(Rk.d_q_mqa,
                                    static_cast<const uint8_t*>(kv_k_pool) + k_off,
                                    static_cast<const uint8_t*>(kv_v_pool) + v_off,
                                    sparse_ptr, idx_topk, R, pf_pos0, Rk.Q_l, eff_kv_mode,
                                    Rk.d_attn_out, Rk.stream, ks_slot, vs_slot);
      } else {
        kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_k_pool, kv_v_pool,
                                   Rk.d_slot_ids, Rk.d_pos_ids, sparse_ptr, idx_topk,
                                   R, Rk.Q_l, cfg.max_context, n_kv_layers, eff_kv_l,
                                   max_kv_len, eff_kv_mode, Rk.d_split_attn, Rk.d_attn_out, Rk.stream,
                                   det ? 1 : 0, kv_ks_pool, kv_vs_pool, Rk.split_attn_slots);
      }
      if (prof_on && r == 0) prof_end(prof.mqa_attn);

      if (prof_on && r == 0) prof_begin();
      run_linear_mat(Rk, m.attn_output, Rk.d_attn_out, Rk.d_ar_buf, R, D, Rk.Q_l * 256, Rk.Q_l * 256, D, false, det);
      if (prof_on && r == 0) prof_end(prof.mqa_proj);
    }
    if (!skip_ar) {
      allreduce_ar_buf(static_cast<int64_t>(R) * D);
    }
  }

  // ---- Single-Rank 100% GPU-Side Resident MoE (ZERO Host Sync, CUDA-Graph Safe!) ----
  void enqueue_resident_moe_routed_chunk(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                         int r0, int rb, bool use_det) {
    const int layer_E = m.n_expert;
    const int layer_eff = m.exp_ff;
    const float* x_sc_sub = Rk.d_x_sc + static_cast<size_t>(r0) * D;
    float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;

    if (prof_on && r == 0) prof_begin();
    run_linear_mat(Rk, m.gate_inp, x_sc_sub, Rk.d_router_logits, rb, layer_E, D, D, layer_E, false, use_det, false, false);
    if (m.is_fitq1) {
      fitq1::launch_m5_fitq1_router_topk_bucket_resident(
          Rk.d_router_logits, m.exp_bias, rb, layer_E, K_top,
          bias_in_logits, weights_norm, routed_scale,
          m.e0, m.E_l, D_lat,
          m.d_fitq1_all_up, m.d_fitq1_all_dn,
          Rk.d_top_ids, Rk.d_top_w,
          Rk.d_fitq1_act_up, Rk.d_fitq1_act_dn, Rk.d_exp_starts,
          Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, ar_sub, Rk.stream);
    } else {
      kern::launch_m5_router_topk_bucket_resident(
          Rk.d_router_logits, m.exp_bias, rb, layer_E, K_top,
          bias_in_logits, weights_norm, routed_scale,
          m.e0, m.E_l, D_lat,
          m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
          Rk.d_top_ids, Rk.d_top_w,
          Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
          Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, ar_sub, Rk.stream,
          m.is_ragged ? m.d_up_off_loc : nullptr,
          m.is_ragged ? m.d_dn_off_loc : nullptr,
          m.is_ragged ? m.d_exp_ff_loc : nullptr,
          m.is_ragged ? Rk.d_exp_ff_active : nullptr);
    }
    if (prof_on && r == 0) prof_end(prof.moe_route);

    if (prof_on && r == 0) prof_begin();
    run_linear_mat(Rk, m.routed_down, x_sc_sub, Rk.d_z_in, rb, D_lat, D, D, D_lat, false, use_det);
    const int ng_max = std::min(rb * K_top, m.E_l);
    const int cells_max = rb * K_top;
    const bool decode_fast = use_det || (rb <= 8);
    const bool cell_reduce = use_det || (rb <= 8 && cells_max <= Rk.det_cells_cap);
    float* down_dst = cell_reduce ? Rk.d_exp_cell_out : ar_sub;
    const bool atomic_out = !cell_reduce;

    if (m.is_fitq1) {
      const bool up_a16 = cfg.exact_mode || fitq1_force_a16 || (m.fitq1_up_rot_in <= 1);
      const bool dn_a16 = cfg.exact_mode || fitq1_force_a16 || m.fitq1_dn_has_rot1;
      const int est_cpe = (layer_E > 0) ? ((rb * K_top) / layer_E) : 0;
      const bool fuse_up_invrot = decode_fast && !up_a16 && !dn_a16 &&
                                  (m.fitq1_up_uniform_rot_out == 128) && ((layer_eff & 127) == 0);
      if (up_a16) {
        fitq1::launch_m5_fitq1_rot_f32(Rk.d_z_in, m.fitq1_up_sign_in, rb, D_lat, m.fitq1_up_rot_in,
                                       false, 0.0f, Rk.d_z_rot_f32, Rk.stream);
      } else {
        fitq1::launch_m5_fitq1_rot_a8(Rk.d_z_in, m.fitq1_up_sign_in, rb, D_lat, m.fitq1_up_rot_in,
                                      false, 0.0f, Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum,
                                      Rk.d_z_rot_f32, Rk.stream);
      }
      fitq1::launch_m5_fitq1_moe_up(
          ng_max, cells_max, D_lat, layer_eff, up_a16, use_det, decode_fast,
          Rk.d_fitq1_act_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
          Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum, Rk.d_z_rot_f32,
          Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, est_cpe, fuse_up_invrot);
      if (dn_a16) {
        fitq1::launch_m5_fitq1_moe_rot_f32(
            Rk.d_exp_h, Rk.d_fitq1_act_dn, Rk.d_exp_starts, ng_max, cells_max, layer_eff,
            true, clamp_c, Rk.d_exp_h_rot, Rk.stream, Rk.d_exp_counts);
      } else {
        fitq1::launch_m5_fitq1_moe_rot_a8(
            Rk.d_exp_h, Rk.d_fitq1_act_dn, Rk.d_exp_starts, ng_max, cells_max, layer_eff,
            true, clamp_c, Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum,
            Rk.d_exp_h_rot, Rk.stream, Rk.d_exp_counts, m.fitq1_dn_uniform_rot_in,
            fuse_up_invrot ? Rk.d_fitq1_act_up : nullptr);
      }
      const bool want_fused_reduce = cell_reduce && !dn_a16 && decode_fast && (rb <= 8) && ((D_lat & 127) == 0);
      bool did_fused_reduce = false;
      fitq1::launch_m5_fitq1_moe_down(
          ng_max, cells_max, layer_eff, D_lat, dn_a16, use_det, atomic_out, decode_fast,
          Rk.d_fitq1_act_dn, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
          Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum, Rk.d_exp_h_rot,
          Rk.d_fitq1_cell_tmp, want_fused_reduce ? ar_sub : down_dst, Rk.stream, Rk.d_exp_counts,
          est_cpe, want_fused_reduce ? rb : 0, &did_fused_reduce);
      if (cell_reduce && !did_fused_reduce) {
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                         ar_sub, Rk.stream, Rk.d_exp_counts);
      }
      if (prof_on && r == 0) prof_end(prof.moe_exp);
      return;
    }

    const bool up_fitq = quant::fitq::is_fitq(static_cast<int>(m.ftype_up));
    const bool dn_fitq = quant::fitq::is_fitq(static_cast<int>(m.ftype_down));

    // Hopper Cycle 6 R=1 Fused MXFP4 MoE Decode Fast Path:
    // 8-lane Up+ReLU^2+Q8 directly into d_exp_hq + Streaming Down (with optional fused atomicAdd into ar_sub)!
    if (!use_det && !cfg.exact_mode && rb == 1 && !m.is_ragged &&
        m.ftype_up == static_cast<uint32_t>(GgmlType::MXFP4) &&
        m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) &&
        Rk.d_z_xq != nullptr && Rk.d_exp_hq != nullptr && kern::m5_hopper_moe_r1_enabled()) {
      kern::launch_m5_moe_q8_quant_act(Rk.d_z_in, Rk.d_z_xq, 1, D_lat, false, 0.0f, Rk.stream);
      const bool hop_atomic = kern::m5_hopper_moe_atomic_r1_enabled();
      float* hop_dst = hop_atomic ? ar_sub : Rk.d_exp_cell_out;
      if (kern::launch_m5_hopper_moe_mxfp4_r1(
              ng_max, D_lat, layer_eff, clamp_c, hop_atomic,
              Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
              Rk.d_z_xq, Rk.d_exp_hq, hop_dst, Rk.d_exp_counts, Rk.stream)) {
        if (!hop_atomic) {
          kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, 1, D_lat,
                                           ar_sub, Rk.stream, Rk.d_exp_counts);
        }
        if (prof_on && r == 0) prof_end(prof.moe_exp);
        return;
      }
    }

    if (up_fitq) {
      const void* z_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_fitq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, rb, D_lat, false, 0.0f, Rk.stream);
        z_act = Rk.d_z_rot_f32;
      } else {
        kern::launch_m5_moe_fitq_quant_act(Rk.d_z_in, Rk.d_z_xq, rb, D_lat, Rk.stream);
        z_act = Rk.d_z_xq;
      }
      kern::launch_m5_moe_fitq_up(static_cast<int>(m.ftype_up), ng_max, D_lat, layer_eff, cfg.exact_mode,
                                  Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                  z_act, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast);
    } else {
      bool hop_up_done = false;
#if defined(CX_ARCH_PACK_HOPPER)
      if (!use_det && kern::m5_moe_tc_enabled() &&
          m.ftype_up == static_cast<uint32_t>(GgmlType::MXFP4) && rb >= 32 && Rk.d_z_xq != nullptr) {
        hop_up_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_up_2wg(
            ng_max, D_lat, layer_eff,
            Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
            m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_z_in, Rk.d_z_xq, Rk.d_exp_h, layer_eff,
            Rk.stream, Rk.d_exp_counts, rb, cells_max);
        if (!hop_up_done) {
          hop_up_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_up(
              ng_max, D_lat, layer_eff,
              Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
              m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_z_in, Rk.d_z_xq, Rk.d_exp_h, layer_eff,
              Rk.stream, Rk.d_exp_counts, rb, cells_max);
        }
      }
#endif
      if (!hop_up_done) {
        const void* z_q8 = nullptr;
        if (std_moe_uses_q8_act(m.ftype_up) && !cfg.exact_mode) {
          kern::launch_m5_moe_q8_quant_act(Rk.d_z_in, Rk.d_z_xq, rb, D_lat, false, 0.0f, Rk.stream);
          z_q8 = Rk.d_z_xq;
        }
        kern::launch_m5_moe_std_up(m.ftype_up, ng_max, D_lat, layer_eff, cfg.exact_mode,
                                   Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                   Rk.d_z_in, z_q8, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts,
                                   m.is_ragged ? Rk.d_exp_ff_active : nullptr, layer_eff, rb);
      }
    }

    if (dn_fitq) {
      const void* h_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_fitq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, cells_max, layer_eff, true, clamp_c,
                                         Rk.stream, Rk.d_exp_counts);
        h_act = Rk.d_exp_h_rot;
      } else {
        kern::launch_m5_moe_fitq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, layer_eff, clamp_c,
                                                 Rk.stream, Rk.d_exp_counts);
        h_act = Rk.d_exp_hq;
      }
      kern::launch_m5_moe_fitq_down(static_cast<int>(m.ftype_down), ng_max, layer_eff, D_lat, cfg.exact_mode, atomic_out,
                                    Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                    h_act, down_dst, Rk.stream, Rk.d_exp_counts, decode_fast);
    } else {
      bool hop_dn_done = false;
#if defined(CX_ARCH_PACK_HOPPER)
      if (!use_det && kern::m5_moe_tc_enabled() &&
          m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) && rb >= 32 && Rk.d_exp_hq != nullptr) {
        hop_dn_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_down_2wg(
            ng_max, layer_eff, D_lat, atomic_out,
            Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
            m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_exp_h, Rk.d_exp_hq, layer_eff, down_dst,
            Rk.stream, Rk.d_exp_counts, rb, cells_max, /*fuse_relu2=*/true, clamp_c);
        if (!hop_dn_done) {
          hop_dn_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_down(
              ng_max, layer_eff, D_lat, atomic_out,
              Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
              m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_exp_h, Rk.d_exp_hq, layer_eff, down_dst,
              Rk.stream, Rk.d_exp_counts, rb, cells_max, /*fuse_relu2=*/true, clamp_c);
        }
      }
#endif
      if (!hop_dn_done) {
        const void* h_q8 = nullptr;
        if (std_moe_uses_q8_act(m.ftype_down) && !cfg.exact_mode) {
          kern::launch_m5_moe_q8_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, layer_eff, true, clamp_c,
                                           Rk.stream, Rk.d_exp_counts);
          h_q8 = Rk.d_exp_hq;
        } else {
          kern::launch_m5_clamped_relu2_counted(Rk.d_exp_h, cells_max, layer_eff, clamp_c, Rk.stream, Rk.d_exp_counts);
        }
        kern::launch_m5_moe_std_down(m.ftype_down, ng_max, layer_eff, D_lat, cfg.exact_mode, atomic_out,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     Rk.d_exp_h, h_q8, down_dst, Rk.stream, Rk.d_exp_counts,
                                     m.is_ragged ? Rk.d_exp_ff_active : nullptr, layer_eff, rb);
      }
    }
    if (cell_reduce) {
      kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                       ar_sub, Rk.stream, Rk.d_exp_counts);
    }
    if (prof_on && r == 0) prof_end(prof.moe_exp);
  }

  void enqueue_resident_moe_rank(int r, int R, int layer_idx, bool is_mtp, bool use_ll8, int& sync_id,
                                 bool ffn_q8_ready = false) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const bool det_reduce = cfg.exact_mode || cfg.reproducible;

    // 1. Shared Expert (writes directly to d_ar_buf + R * D_lat)
    if (prof_on && r == 0) prof_begin();
    run_clamped_mlp(Rk, m.sh_up, m.sh_down, Rk.d_x_ffn, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                    R, Rk.SF_l, det_reduce, ffn_q8_ready);
    if (prof_on && r == 0) prof_end(prof.moe_shared);

    // 2. Routed Experts: slice cleanly whenever R * K_top exceeds scratch capacity (zero host-sync on chunk=2048!)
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

    // 3. Combined AllReduce of [z_out_partial (R*768) | u_shared_partial (R*3072)] + routed_norm + routed_up (if inline!)
    if (use_ll8) {
      bool norm_fused = false;
      if (W > 1) {
        if (sync_id >= 256) {
          kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
          sync_id = 0;
        }
        const int sid = sync_id++;
        const M5CollectivePlan moe_plan = plan_fused_ar(M5CollectiveOp::MoeRoutedNorm, R);
        if (moe_plan.is_fused()) {
          kern::launch_m5_ll16_bf16_ar_moe_routed_norm(
              ll8_peers, r, W, moe_plan.use_ll16_bf16,
              Rk.d_ll8_epoch, sid, ll8_stride, moe_plan.ctas_per_row,
              Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, D, Rk.stream);
          norm_fused = true;
        } else {
          kern::launch_m5_ll8_allreduce(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                        Rk.d_ar_buf, static_cast<int64_t>(R) * (D_lat + D), Rk.stream, ll8_use_f16, ll8_use_fp8);
        }
      }
      bool routed_q8_ready = false;
      if (!norm_fused) {
        if (!det_reduce && !cfg.exact_mode && kern::m5_q8_dp4a_active_for_r(R) && Rk.d_q8_x != nullptr &&
            (D_lat & 31) == 0 && D_lat <= 8192 &&
            m.routed_up.fitq1_kind == 0 && m.routed_up.type == static_cast<uint32_t>(GgmlType::Q8_0) &&
            kern::m5_hopper_fuse_q8_enabled()) {
          kern::launch_m5_rmsnorm_q8(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, Rk.d_q8_x, R, D_lat, Rk.stream);
          routed_q8_ready = true;
        } else {
          kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
        }
      }
      run_linear_mat(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D, D_lat, D_lat, D, false, det_reduce,
                     false, true, routed_q8_ready);
    }
  }

  // ---- Closed-Loop GPU vs CPU AVX2 Hybrid Split Controller (zero extra sync!) ----
  void upload_fitq1_meta_async(RankCtx& Rk,
                               const fitq1::Fitq1ExpertDesc* up_src, const fitq1::Fitq1ExpertDesc* dn_src,
                               const int32_t* st_src, const int32_t* row_src, const float* w_src,
                               int ng, int n_cells) {
    if (ng < 0 || ng > E || n_cells < 0 || n_cells > Rk.max_cells_cap) {
      fail("mistral5: upload_fitq1_meta_async out-of-bounds (ng={}, E={}, n_cells={}, cap={})",
           ng, E, n_cells, Rk.max_cells_cap);
    }
    const size_t b_up = static_cast<size_t>(ng) * sizeof(fitq1::Fitq1ExpertDesc);
    const size_t b_st = static_cast<size_t>(ng + 1) * sizeof(int32_t);
    const size_t b_row = static_cast<size_t>(n_cells) * sizeof(int32_t);
    const size_t b_w = static_cast<size_t>(n_cells) * sizeof(float);
    if (Rk.h_fitq1_act_up[0]) {
      const int slot = Rk.fitq1_meta_slot;
      Rk.fitq1_meta_slot = (slot + 1) & (RankCtx::kMetaSlots - 1);
      if (Rk.meta_h2d_inflight[slot]) {
        VX_CK(cudaEventSynchronize(Rk.meta_h2d_done[slot]));
        Rk.meta_h2d_inflight[slot] = false;
      }
      std::memcpy(Rk.h_fitq1_act_up[slot], up_src, b_up);
      std::memcpy(Rk.h_fitq1_act_dn[slot], dn_src, b_up);
      std::memcpy(Rk.h_exp_starts[slot], st_src, b_st);
      std::memcpy(Rk.h_exp_cell_row[slot], row_src, b_row);
      std::memcpy(Rk.h_exp_cell_w[slot], w_src, b_w);
      VX_CK(cudaMemcpyAsync(Rk.d_fitq1_act_up, Rk.h_fitq1_act_up[slot], b_up, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_fitq1_act_dn, Rk.h_fitq1_act_dn[slot], b_up, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, Rk.h_exp_starts[slot], b_st, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, Rk.h_exp_cell_row[slot], b_row, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, Rk.h_exp_cell_w[slot], b_w, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.meta_h2d_done[slot], Rk.stream));
      Rk.meta_h2d_inflight[slot] = true;
      return;
    }
    VX_CK(cudaMemcpyAsync(Rk.d_fitq1_act_up, up_src, b_up, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_fitq1_act_dn, dn_src, b_up, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, st_src, b_st, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, row_src, b_row, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, w_src, b_w, cudaMemcpyHostToDevice, Rk.stream));
  }

  // Pack #5A: Zero-stall kMetaSlots-entry pinned host metadata ring upload for GGUF (VTQ & MXFP4) MoE batches.
  void upload_gguf_meta_async(RankCtx& Rk,
                              const uint64_t* up_src, const uint64_t* dn_src,
                              const int32_t* st_src, const int32_t* row_src, const float* w_src,
                              const int32_t* eff_src, int ng, int n_cells) {
    if (ng < 0 || ng > E || n_cells < 0 || n_cells > Rk.max_cells_cap) {
      fail("mistral5: upload_gguf_meta_async out-of-bounds (ng={}, E={}, n_cells={}, cap={})",
           ng, E, n_cells, Rk.max_cells_cap);
    }
    uint64_t low_bits = 0;
    for (int i = 0; i < ng; ++i) low_bits |= up_src[i] | dn_src[i];
    Rk.exp_ptrs_aligned4 = (low_bits & 3) == 0;
    const size_t b_ptr = static_cast<size_t>(ng) * sizeof(uint64_t);
    const size_t b_st = static_cast<size_t>(ng + 1) * sizeof(int32_t);
    const size_t b_row = static_cast<size_t>(n_cells) * sizeof(int32_t);
    const size_t b_w = static_cast<size_t>(n_cells) * sizeof(float);
    const size_t b_eff = static_cast<size_t>(ng) * sizeof(int32_t);
    if (Rk.h_exp_ptrs_up[0]) {
      const int slot = Rk.fitq1_meta_slot;
      Rk.fitq1_meta_slot = (slot + 1) & (RankCtx::kMetaSlots - 1);
      if (Rk.meta_h2d_inflight[slot]) {
        VX_CK(cudaEventSynchronize(Rk.meta_h2d_done[slot]));
        Rk.meta_h2d_inflight[slot] = false;
      }
      std::memcpy(Rk.h_exp_ptrs_up[slot], up_src, b_ptr);
      std::memcpy(Rk.h_exp_ptrs_down[slot], dn_src, b_ptr);
      std::memcpy(Rk.h_exp_starts[slot], st_src, b_st);
      std::memcpy(Rk.h_exp_cell_row[slot], row_src, b_row);
      std::memcpy(Rk.h_exp_cell_w[slot], w_src, b_w);
      if (eff_src) std::memcpy(Rk.h_exp_ff_active[slot], eff_src, b_eff);
      VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_up, Rk.h_exp_ptrs_up[slot], b_ptr, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_down, Rk.h_exp_ptrs_down[slot], b_ptr, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, Rk.h_exp_starts[slot], b_st, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, Rk.h_exp_cell_row[slot], b_row, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, Rk.h_exp_cell_w[slot], b_w, cudaMemcpyHostToDevice, Rk.stream));
      if (eff_src) {
        VX_CK(cudaMemcpyAsync(Rk.d_exp_ff_active, Rk.h_exp_ff_active[slot], b_eff, cudaMemcpyHostToDevice, Rk.stream));
      }
      VX_CK(cudaEventRecord(Rk.meta_h2d_done[slot], Rk.stream));
      Rk.meta_h2d_inflight[slot] = true;
      return;
    }
    VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_up, up_src, b_ptr, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_down, dn_src, b_ptr, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, st_src, b_st, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, row_src, b_row, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, w_src, b_w, cudaMemcpyHostToDevice, Rk.stream));
    if (eff_src) {
      VX_CK(cudaMemcpyAsync(Rk.d_exp_ff_active, eff_src, b_eff, cudaMemcpyHostToDevice, Rk.stream));
    }
  }

  void consume_moe_timing(RankCtx& Rk) {
    if (!Rk.moe_timing_pending || cudaEventQuery(Rk.moe_t1) != cudaSuccess) return;
    float gpu_ms = 0.0f;
    if (cudaEventElapsedTime(&gpu_ms, Rk.moe_t0, Rk.moe_t1) == cudaSuccess) {
      const double denom = std::max(0.5, static_cast<double>(gpu_ms) + Rk.moe_timing_cpu_ms);
      const double err = (static_cast<double>(gpu_ms) - Rk.moe_timing_cpu_ms) / denom;
      double& frac = (Rk.moe_timing_bucket == 5)
                         ? dec16_cpu_frac
                         : ((Rk.moe_timing_bucket == 4)
                                ? super_cpu_frac_hi
                                : ((Rk.moe_timing_bucket == 3)
                                       ? super_cpu_frac_lo
                                       : ((Rk.moe_timing_bucket == 2)
                                              ? pf_cpu_frac
                                              : ((Rk.moe_timing_bucket == 1) ? decv_cpu_frac : dec1_cpu_frac))));
      const double gain = ((Rk.moe_timing_bucket == 3 || Rk.moe_timing_bucket == 4) && std::abs(err) > 0.35)
                              ? 0.25
                              : ((std::abs(err) > 0.25) ? 0.22 : 0.15);
      if ((dec_cpu_frac_override >= 0.0 && (Rk.moe_timing_bucket <= 1 || Rk.moe_timing_bucket == 5)) ||
          (shared_ddr5_lock && Rk.moe_timing_bucket <= 1)) {
        Rk.moe_timing_pending = false;
        return;
      }
      const double lo = (Rk.moe_timing_bucket == 3 || Rk.moe_timing_bucket == 4) ? 0.03 : 0.05;
      const double hi = (Rk.moe_timing_bucket == 4) ? 0.28
                        : ((Rk.moe_timing_bucket == 3) ? 0.60
                           : ((Rk.moe_timing_bucket == 5) ? 0.88 : 1.00));
      frac = std::clamp(frac + gain * err, lo, hi);
    } else {
      (void)cudaGetLastError();
    }
    Rk.moe_timing_pending = false;
  }

  // ---- Shared Decode/Verify LRU Admission Planner with Per-Layer MissBurstBudget ----
  void plan_lru_decode_misses(MoeLayerWeights& m, int R, const std::vector<int>& act_les,
                              const std::vector<int32_t>& e_cnt, const std::vector<int32_t>& e_off,
                              const std::vector<int32_t>& all_row,
                              std::vector<uint8_t>& pinned, std::vector<int>& hit_les,
                              std::vector<int>& miss_les, std::vector<int>& promote_les,
                              std::vector<int>& stage_les) const {
    if (R > 1) ++m.verify_step;
    pinned.assign(static_cast<size_t>(m.n_res), 0u);
    int n_pinned = 0;
    hit_les.clear();
    miss_les.clear();
    hit_les.reserve(act_les.size());
    miss_les.reserve(act_les.size());
    for (int le : act_les) {
      const int32_t s = m.slot_of_exp[static_cast<size_t>(le)];
      if (s >= 0) {
        pinned[static_cast<size_t>(s)] = 1u;
        ++n_pinned;
        m.slot_lru[static_cast<size_t>(s)] = ++m.lru_clock;
        hit_les.push_back(le);
      } else {
        miss_les.push_back(le);
      }
    }
    m.miss_burst.observe(static_cast<float>(miss_les.size()));
    const int max_promote = std::max(0, m.n_res - n_pinned);
    const int steady_cap = std::clamp(m.n_res / 8, 2, 8);
    const int burst_cap = std::clamp(m.n_res / 2, 8, 24);
    const int promote_budget = std::min(max_promote, m.miss_burst.in_burst() ? burst_cap : steady_cap);

    struct AdmitCand {
      int le;
      int cnt;
      bool has_row0;
      bool recently_seen;
      bool is_pinned;
    };
    std::vector<AdmitCand> cands;
    cands.reserve(miss_les.size());
    promote_les.clear();
    stage_les.clear();
    stage_les.reserve(miss_les.size());
    const bool low_res_verify = (R > 1) && (m.n_res * 4 < m.E_l);
    const int min_cnt_promo = low_res_verify ? std::max(3, (R + 1) / 2) : 2;
    const uint64_t recur_win = low_res_verify ? 2ULL : 4ULL;
    for (int le : miss_les) {
      const int ge = m.e0 + le;
      const int cnt = e_cnt[static_cast<size_t>(ge)];
      const bool has_row0 = (all_row[static_cast<size_t>(e_off[static_cast<size_t>(ge)])] == 0);
      const uint64_t prev = m.verify_miss_tick[static_cast<size_t>(le)];
      const bool recently_seen = (prev != 0ULL && (m.verify_step - prev) <= recur_win);
      const bool should_promote = (R == 1) || has_row0 || (cnt >= min_cnt_promo) || recently_seen;
      if (should_promote) {
        cands.push_back({le, cnt, has_row0, recently_seen, m.host_up(le) != nullptr});
      } else {
        if (R > 1) m.verify_miss_tick[static_cast<size_t>(le)] = m.verify_step;
        stage_les.push_back(le);
      }
    }
    std::stable_sort(cands.begin(), cands.end(), [](const AdmitCand& a, const AdmitCand& b) {
      const bool ma = (a.cnt >= 2), mb = (b.cnt >= 2);
      if (ma != mb) return ma > mb;
      if (a.has_row0 != b.has_row0) return a.has_row0 > b.has_row0;
      if (a.cnt != b.cnt) return a.cnt > b.cnt;
      if (a.recently_seen != b.recently_seen) return a.recently_seen > b.recently_seen;
      return a.is_pinned > b.is_pinned;
    });
    const int take = std::min(promote_budget, static_cast<int>(cands.size()));
    promote_les.reserve(static_cast<size_t>(take));
    for (int i = 0; i < take; ++i) {
      const int le = cands[static_cast<size_t>(i)].le;
      m.verify_miss_tick[static_cast<size_t>(le)] = 0ULL;
      promote_les.push_back(le);
    }
    for (int i = take; i < static_cast<int>(cands.size()); ++i) {
      const int le = cands[static_cast<size_t>(i)].le;
      if (R > 1) m.verify_miss_tick[static_cast<size_t>(le)] = m.verify_step;
      stage_les.push_back(le);
    }
  }

  // ---- Zero-Extra-DMA Prompt-Seeded VRAM LRU Cache Planner (used by BOTH regular & super-chunk prefill!) ----
  // Updates LRU timestamps on resident hits and redirects up to seed_cap hottest GPU-streamed offloaded experts
  // directly into evicted cold VRAM slots during the existing prefill sweep (ZERO extra PCIe bytes!).
  void plan_prefill_lru_seed(MoeLayerWeights& m, int n_tokens,
                             const std::vector<int>& res_les,
                             const std::vector<int>& gpu_off_les,
                             const std::vector<int32_t>& e_cnt,
                             std::vector<int>& out_victims,
                             bool& out_has_promotes) const {
    out_victims.assign(gpu_off_les.size(), -1);
    out_has_promotes = false;
    if (!m.lru_enabled || m.n_res <= 0) return;

    std::vector<uint8_t> pinned(static_cast<size_t>(m.n_res), 0u);
    int n_pinned = 0;
    std::vector<std::pair<int, int>> hit_slots;
    hit_slots.reserve(res_les.size());
    for (int le : res_les) {
      const int32_t s = m.slot_of_exp[static_cast<size_t>(le)];
      if (s >= 0 && s < m.n_res && !pinned[static_cast<size_t>(s)]) {
        pinned[static_cast<size_t>(s)] = 1u;
        ++n_pinned;
        hit_slots.push_back({e_cnt[static_cast<size_t>(m.e0 + le)], s});
      }
    }
    // Touch resident prompt hits in ascending token-count order so hottest prompt hits get the newest LRU ticks.
    std::stable_sort(hit_slots.begin(), hit_slots.end(),
                     [](const std::pair<int, int>& a, const std::pair<int, int>& b) { return a.first < b.first; });
    for (const auto& [cnt, s] : hit_slots) {
      (void)cnt;
      m.slot_lru[static_cast<size_t>(s)] = ++m.lru_clock;
    }

    const int unpinned = std::max(0, m.n_res - n_pinned);
    const int seed_cap = std::min(unpinned, (n_tokens >= 1024) ? ((3 * m.n_res) / 4) : std::max(8, m.n_res / 2));
    if (seed_cap <= 0 || gpu_off_les.empty()) return;

    const int min_cnt = (n_tokens >= 256) ? 2 : 1;
    std::vector<std::pair<int, size_t>> cands;
    cands.reserve(gpu_off_les.size());
    for (size_t i = 0; i < gpu_off_les.size(); ++i) {
      const int cnt = e_cnt[static_cast<size_t>(m.e0 + gpu_off_les[i])];
      if (cnt >= min_cnt) cands.push_back({cnt, i});
    }
    if (cands.empty()) return;
    std::stable_sort(cands.begin(), cands.end(),
                     [](const std::pair<int, size_t>& a, const std::pair<int, size_t>& b) {
                       return a.first > b.first;
                     });
    const int take = std::min(seed_cap, static_cast<int>(cands.size()));
    cands.resize(static_cast<size_t>(take));
    // Assign LRU ticks in ascending count order so the #1 hottest prompt expert survives longest into decode!
    std::reverse(cands.begin(), cands.end());
    for (const auto& [cnt, idx] : cands) {
      (void)cnt;
      int victim = -1;
      uint64_t best_t = std::numeric_limits<uint64_t>::max();
      for (int s = 0; s < m.n_res; ++s) {
        if (!pinned[static_cast<size_t>(s)] && m.slot_lru[static_cast<size_t>(s)] < best_t) {
          best_t = m.slot_lru[static_cast<size_t>(s)];
          victim = s;
        }
      }
      if (victim < 0) break;
      const int le = gpu_off_les[idx];
      const int32_t old_le = m.exp_of_slot[static_cast<size_t>(victim)];
      if (old_le >= 0) m.slot_of_exp[static_cast<size_t>(old_le)] = -1;
      m.exp_of_slot[static_cast<size_t>(victim)] = le;
      m.slot_of_exp[static_cast<size_t>(le)] = victim;
      m.slot_lru[static_cast<size_t>(victim)] = ++m.lru_clock;
      pinned[static_cast<size_t>(victim)] = 1u;
      out_victims[idx] = victim;
      out_has_promotes = true;
    }
  }

  // ---- Shortcut-MoE Cross-Stage Prelaunch (overlaps router/z_d2h/CPU-MoE/PCIe-DMA with GDP/MQA!) ----
  bool can_prelaunch_sc_moe(int layer_idx) const {
    if (!overlap_sc_enabled || det_mode() || trace_on || layer_idx < 0 || layer_idx >= hp.n_layer) return false;
    // Skip prelaunch on 100%-resident layers so they stay on the zero-sync GPU-side resident fast path.
    for (int r = 0; r < W; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      if (m.n_res < m.E_l || K_top > Rk.max_cells_cap) return true;
    }
    return false;
  }

  // Shared router + z_a8 handoff helpers (single source of truth for prelaunch_shortcut_moe & run_latent_moe).
  // Enforces strict cross-stream ordering whenever switching from copy_stream D2H -> stream mapped publish!
  void publish_router_handoff(RankCtx& R0, int R, bool& out_mapped, uint32_t& out_seq) {
    if (R <= kMaxVerifyChain && R0.mapped_handoff_ok) {
      kern::launch_m5_publish_router_mapped(
          R0.d_top_ids, R0.d_top_w, R0.d_top_ids_mapped, R0.d_top_w_mapped,
          R0.d_router_seq, R0.d_router_flag, R * K_top, R0.stream);
      out_mapped = true;
      out_seq = ++R0.router_seq_expected;
    } else {
      VX_CK(cudaMemcpyAsync(R0.h_top_ids, R0.d_top_ids, static_cast<size_t>(R) * K_top * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, R0.stream));
      VX_CK(cudaMemcpyAsync(R0.h_top_w, R0.d_top_w, static_cast<size_t>(R) * K_top * sizeof(float),
                            cudaMemcpyDeviceToHost, R0.stream));
      VX_CK(cudaEventRecord(R0.router_done, R0.stream));
      out_mapped = false;
      out_seq = 0u;
    }
  }

  void publish_z_a8_handoff(RankCtx& Rk, int r, int R, bool use_hyb, bool early_t0_ok, bool record_z_rot_if_not_mapped,
                            uint8_t& out_mapped, uint32_t& out_seq, uint8_t& out_t0) {
    const bool use_z_mapped = use_hyb && (R <= kMaxVerifyChain) && Rk.mapped_z_handoff_ok;
    if (use_z_mapped) {
      if (Rk.z_d2h_pending) {
        VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.z_d2h_done, 0));
        Rk.z_d2h_pending = false;
      }
      kern::launch_m5_publish_z_a8_mapped(
          Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum,
          Rk.d_cpu_z_i8_mapped, Rk.d_cpu_z_scale_mapped, Rk.d_cpu_z_sum_mapped,
          Rk.d_z_seq, Rk.d_z_flag, R, D_lat, Rk.stream);
      out_mapped = 1u;
      out_seq = ++Rk.z_seq_expected;
      if (record_z_rot_if_not_mapped && r > 0) VX_CK(cudaEventRecord(Rk.z_rot_done, Rk.stream));
      if (early_t0_ok && !Rk.moe_timing_pending) {
        VX_CK(cudaEventRecord(Rk.moe_t0, Rk.stream));
        out_t0 = 1u;
      }
    } else {
      if (record_z_rot_if_not_mapped || use_hyb) VX_CK(cudaEventRecord(Rk.z_rot_done, Rk.stream));
      if (use_hyb) {
        if (early_t0_ok && !Rk.moe_timing_pending) {
          VX_CK(cudaEventRecord(Rk.moe_t0, Rk.stream));
          out_t0 = 1u;
        }
        VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
        VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_i8, Rk.d_fitq1_z_i8, static_cast<size_t>(R) * static_cast<size_t>(D_lat),
                              cudaMemcpyDeviceToHost, Rk.copy_stream));
        VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_scale, Rk.d_fitq1_z_scale, static_cast<size_t>(R) * sizeof(float),
                              cudaMemcpyDeviceToHost, Rk.copy_stream));
        VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_sum, Rk.d_fitq1_z_sum, static_cast<size_t>(R) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, Rk.copy_stream));
        VX_CK(cudaEventRecord(Rk.z_d2h_done, Rk.copy_stream));
        Rk.z_d2h_pending = true;
      }
    }
  }

  void prelaunch_shortcut_moe(int R, int layer_idx, ScPrelaunchState& out) {
    out.active = true;
    out.router_mapped = false;
    out.router_seq = 0;
    out.hyb.assign(static_cast<size_t>(W), 0u);
    out.t0.assign(static_cast<size_t>(W), 0u);
    out.z_mapped.assign(static_cast<size_t>(W), 0u);
    out.z_seq.assign(static_cast<size_t>(W), 0u);
    const bool det_reduce = cfg.exact_mode || cfg.reproducible;
    const int layer_E = ranks[0].layers[static_cast<size_t>(layer_idx)].moe.n_expert;
    {
      RankCtx& R0 = ranks[0];
      VX_CK(cudaSetDevice(R0.dev));
      const MoeLayerWeights& m0 = R0.layers[static_cast<size_t>(layer_idx)].moe;
      run_linear_mat(R0, m0.gate_inp, R0.d_x_sc, R0.d_router_logits, R, layer_E, D, D, layer_E, false, det_reduce, false, false);
      kern::launch_m5_router_topk(R0.d_router_logits, m0.exp_bias, R, layer_E, K_top,
                                  bias_in_logits, weights_norm, routed_scale,
                                  R0.d_top_ids, R0.d_top_w, R0.stream);
      publish_router_handoff(R0, R, out.router_mapped, out.router_seq);
    }

    const bool step_cpu_hybrid = cpu_hybrid_enabled && !cfg.exact_mode && !det_reduce;
    const bool early_t0_ok = (W == 1 || p2p_all) && !prof_on;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const bool up_a16 = cfg.exact_mode || fitq1_force_a16 || (m.fitq1_up_rot_in <= 1);
      const bool dn_a16 = cfg.exact_mode || fitq1_force_a16 || m.fitq1_dn_has_rot1;
      const bool use_hyb = step_cpu_hybrid && m.is_fitq1 && !up_a16 && !dn_a16 && (m.n_res < m.E_l);
      out.hyb[static_cast<size_t>(r)] = use_hyb ? 1u : 0u;
      if (use_hyb) consume_moe_timing(Rk);

      run_linear_mat(Rk, m.routed_down, Rk.d_x_sc, Rk.d_z_in, R, D_lat, D, D, D_lat, false, det_reduce);
      if (m.is_fitq1) {
        if (up_a16) {
          fitq1::launch_m5_fitq1_rot_f32(Rk.d_z_in, m.fitq1_up_sign_in, R, D_lat, m.fitq1_up_rot_in,
                                         false, 0.0f, Rk.d_z_rot_f32, Rk.stream);
        } else {
          fitq1::launch_m5_fitq1_rot_a8(Rk.d_z_in, m.fitq1_up_sign_in, R, D_lat, m.fitq1_up_rot_in,
                                        false, 0.0f, Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum,
                                        Rk.d_z_rot_f32, Rk.stream);
        }
      } else if (quant::fitq::is_fitq(static_cast<int>(m.ftype_up))) {
        if (cfg.exact_mode) {
          kern::launch_m5_moe_fitq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, R, D_lat, false, 0.0f, Rk.stream);
        } else {
          kern::launch_m5_moe_fitq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
        }
      } else if (std_moe_uses_q8_act(m.ftype_up) && !cfg.exact_mode) {
        kern::launch_m5_moe_q8_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, false, 0.0f, Rk.stream);
      }

      publish_z_a8_handoff(Rk, r, R, use_hyb, early_t0_ok, /*record_z_rot_if_not_mapped=*/true,
                           out.z_mapped[static_cast<size_t>(r)], out.z_seq[static_cast<size_t>(r)],
                           out.t0[static_cast<size_t>(r)]);
      if (!use_hyb && mxfp4_cpu_hybrid_enabled && !cfg.exact_mode && !det_reduce && R <= 32 &&
          !m.is_fitq1 && (m.n_res < m.E_l) && (r == 0 || W == 1)) {
        const uint32_t h_up_ft = m.host_ftype_up ? m.host_ftype_up : m.ftype_up;
        if ((h_up_ft == static_cast<uint32_t>(GgmlType::MXFP4) || quant::vtq::is_vtq(static_cast<int>(h_up_ft))) &&
            (m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) || quant::vtq::is_vtq(static_cast<int>(m.ftype_down)))) {
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
          VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_in, Rk.d_z_in,
                                static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.copy_stream));
          VX_CK(cudaEventRecord(Rk.z_d2h_done, Rk.copy_stream));
          Rk.z_d2h_pending = true;
        }
      }
    }
    if (out.router_mapped) {
      for (int r = 0; r < W; ++r) {
        if (r == 0 || out.z_mapped[static_cast<size_t>(r)]) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          flush_wddm_stream(Rk.stream);
        }
      }
    }
  }

  // ---- Shared Latent Shortcut MoE (used by both trunk MoE layers and MTP blk.0!) ----
  // Produces d_u_routed [R, D] and u_shared at d_ar_buf + R * D_lat [R, D] on all ranks.
  void run_latent_moe(int R, int layer_idx, bool is_mtp,
                      const ScPrelaunchState* sc_pre = nullptr) {
    const bool sc_prelaunched = (sc_pre != nullptr && sc_pre->active);
    const bool det_reduce = cfg.exact_mode || cfg.reproducible;
    // Fast Path: 100% GPU-side resident MoE (ZERO host sync, ZERO heap allocs, ZERO H2D copies!)
    bool layer_all_res = !sc_prelaunched;
    for (int r = 0; layer_all_res && r < W; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const bool fits_cells = det_reduce ? (K_top <= Rk.det_cells_cap) : (K_top <= Rk.max_cells_cap);
      if (m.n_res < m.E_l || !fits_cells) {
        layer_all_res = false;
        break;
      }
    }
    if (layer_all_res) {
      st.expert_cells += static_cast<uint64_t>(R) * K_top;
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        int dummy_sid = 0;
        enqueue_resident_moe_rank(r, R, layer_idx, is_mtp, false, dummy_sid);
      }
      const bool moe_norm_fused = try_eager_fused_ar_moe_routed_norm(layer_idx, is_mtp, R);
      if (!moe_norm_fused) {
        allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D));
      }
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (prof_on && r == 0) prof_begin();
        const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
        if (!moe_norm_fused) {
          kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
        }
        run_linear_mat(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D, D_lat, D_lat, D, false, det_reduce);
        if (prof_on && r == 0) prof_end(prof.moe_exp);
      }
      return;
    }

    // S3 Offload / Overflow Host-Orchestrated Fallback Path:
    // Step 1: Router on rank 0 (skipped if already launched before GDP/MQA via prelaunch_shortcut_moe!)
    const int layer_E = (is_mtp ? ranks[0].mtp.moe : ranks[0].layers[static_cast<size_t>(layer_idx)].moe).n_expert;
    bool router_mapped = sc_prelaunched ? sc_pre->router_mapped : false;
    uint32_t router_seq = sc_prelaunched ? sc_pre->router_seq : 0u;
    if (!sc_prelaunched) {
      RankCtx& R0 = ranks[0];
      VX_CK(cudaSetDevice(R0.dev));
      const MoeLayerWeights& m0 = is_mtp ? R0.mtp.moe : R0.layers[static_cast<size_t>(layer_idx)].moe;
      run_linear_mat(R0, m0.gate_inp, R0.d_x_sc, R0.d_router_logits, R, layer_E, D, D, layer_E, false, det_reduce, false, false);
      kern::launch_m5_router_topk(R0.d_router_logits, m0.exp_bias, R, layer_E, K_top,
                                  bias_in_logits, weights_norm, routed_scale,
                                  R0.d_top_ids, R0.d_top_w, R0.stream);
      publish_router_handoff(R0, R, router_mapped, router_seq);
    }

    // Step 2: While router D2H completes on rank 0, enqueue shared expert (+ routed_down/z_in quant if not prelaunched)!
    const bool step_cpu_hybrid = cpu_hybrid_enabled && !cfg.exact_mode && !det_reduce;
    const bool step_mxfp4_hybrid = mxfp4_cpu_hybrid_enabled && !cfg.exact_mode && !det_reduce && R <= 32;
    std::vector<uint8_t> rank_cpu_hybrid_arr(static_cast<size_t>(W), 0u);
    std::vector<uint8_t> rank_mxfp4_hybrid_arr(static_cast<size_t>(W), 0u);
    std::vector<uint8_t> rank_t0_rec(static_cast<size_t>(W), 0u);
    std::vector<uint8_t> rank_z_mapped(static_cast<size_t>(W), 0u);
    std::vector<uint32_t> rank_z_seq(static_cast<size_t>(W), 0u);
    const size_t z_out_bytes = static_cast<size_t>(R) * D_lat * sizeof(float);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const bool up_a16 = cfg.exact_mode || fitq1_force_a16 || (m.fitq1_up_rot_in <= 1);
      const bool dn_a16 = cfg.exact_mode || fitq1_force_a16 || m.fitq1_dn_has_rot1;
      const bool use_hyb = sc_prelaunched
                               ? (sc_pre->hyb[static_cast<size_t>(r)] != 0u)
                               : (step_cpu_hybrid && m.is_fitq1 && !up_a16 && !dn_a16 && (m.n_res < m.E_l));
      const uint32_t h_up_ft = m.host_ftype_up ? m.host_ftype_up : m.ftype_up;
      const bool use_mxfp4_hyb =
          step_mxfp4_hybrid && !m.is_fitq1 && (m.n_res < m.E_l) &&
          (h_up_ft == static_cast<uint32_t>(GgmlType::MXFP4) || quant::vtq::is_vtq(static_cast<int>(h_up_ft))) &&
          (m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) || quant::vtq::is_vtq(static_cast<int>(m.ftype_down)));
      rank_cpu_hybrid_arr[static_cast<size_t>(r)] = use_hyb ? 1u : 0u;
      rank_mxfp4_hybrid_arr[static_cast<size_t>(r)] = use_mxfp4_hyb ? 1u : 0u;
      if (sc_prelaunched) {
        rank_t0_rec[static_cast<size_t>(r)] = sc_pre->t0[static_cast<size_t>(r)];
        rank_z_mapped[static_cast<size_t>(r)] = sc_pre->z_mapped[static_cast<size_t>(r)];
        rank_z_seq[static_cast<size_t>(r)] = sc_pre->z_seq[static_cast<size_t>(r)];
      }

      // Consume completed timing from previous hybrid MoE layer (zero extra sync!)
      if ((!sc_prelaunched && use_hyb) || use_mxfp4_hyb) consume_moe_timing(Rk);

      // Zero z_out_partial at d_ar_buf[0 .. R*D_lat)
      VX_CK(cudaMemsetAsync(Rk.d_ar_buf, 0, z_out_bytes, Rk.stream));

      if (sc_prelaunched) {
        if (use_mxfp4_hyb) {
          if (!rank_t0_rec[static_cast<size_t>(r)] && !Rk.moe_timing_pending) {
            VX_CK(cudaEventRecord(Rk.moe_t0, Rk.stream));
            rank_t0_rec[static_cast<size_t>(r)] = 1u;
          }
          if (!Rk.z_d2h_pending) {
            VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
            if (r == 0 || W == 1) {
              VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_in, Rk.d_z_in, z_out_bytes, cudaMemcpyDeviceToHost, Rk.copy_stream));
              VX_CK(cudaEventRecord(Rk.z_d2h_done, Rk.copy_stream));
              Rk.z_d2h_pending = true;
            }
          }
        } else if (use_hyb && !rank_t0_rec[static_cast<size_t>(r)] && !Rk.moe_timing_pending) {
          VX_CK(cudaEventRecord(Rk.moe_t0, Rk.stream));
          rank_t0_rec[static_cast<size_t>(r)] = 1u;
        }
        run_clamped_mlp(Rk, m.sh_up, m.sh_down, Rk.d_x_ffn, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                        R, Rk.SF_l, det_reduce);
        continue;
      }

      if (use_hyb) {
        // Latent bottleneck projection z_in [R, D_lat] + A8 rotation FIRST -> zero-copy mapped / async D2H to CPU workers!
        run_linear_mat(Rk, m.routed_down, Rk.d_x_sc, Rk.d_z_in, R, D_lat, D, D, D_lat, false, det_reduce);
        fitq1::launch_m5_fitq1_rot_a8(Rk.d_z_in, m.fitq1_up_sign_in, R, D_lat, m.fitq1_up_rot_in,
                                      false, 0.0f, Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum,
                                      Rk.d_z_rot_f32, Rk.stream);
        publish_z_a8_handoff(Rk, r, R, /*use_hyb=*/true, /*early_t0_ok=*/true, /*record_z_rot_if_not_mapped=*/false,
                             rank_z_mapped[static_cast<size_t>(r)], rank_z_seq[static_cast<size_t>(r)],
                             rank_t0_rec[static_cast<size_t>(r)]);

        // Shared expert overlaps 100% with z_i8 D2H + CPU worker execution!
        run_clamped_mlp(Rk, m.sh_up, m.sh_down, Rk.d_x_ffn, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                        R, Rk.SF_l, det_reduce);
        continue;
      }

      if (use_mxfp4_hyb) {
        // Pack #5C: Run routed_down FIRST -> async D2H of FP32 d_z_in overlaps 100% with Shared Expert!
        run_linear_mat(Rk, m.routed_down, Rk.d_x_sc, Rk.d_z_in, R, D_lat, D, D, D_lat, false, det_reduce);
        VX_CK(cudaEventRecord(Rk.z_rot_done, Rk.stream));
        if (!Rk.moe_timing_pending) {
          VX_CK(cudaEventRecord(Rk.moe_t0, Rk.stream));
          rank_t0_rec[static_cast<size_t>(r)] = 1u;
        }
        VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
        if (r == 0 || W == 1) {
          VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_in, Rk.d_z_in, z_out_bytes, cudaMemcpyDeviceToHost, Rk.copy_stream));
          VX_CK(cudaEventRecord(Rk.z_d2h_done, Rk.copy_stream));
          Rk.z_d2h_pending = true;
        }
        if (std_moe_uses_q8_act(m.ftype_up)) {
          kern::launch_m5_moe_q8_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, false, 0.0f, Rk.stream);
        }
        run_clamped_mlp(Rk, m.sh_up, m.sh_down, Rk.d_x_ffn, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                        R, Rk.SF_l, det_reduce);
        continue;
      }

      // Shared expert -> writes directly to d_ar_buf + R * D_lat (contiguous for 1 combined AllReduce!)
      run_clamped_mlp(Rk, m.sh_up, m.sh_down, Rk.d_x_ffn, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                      R, Rk.SF_l, det_reduce);

      // Latent bottleneck projection z_in [R, D_lat] + quantize/rotate once for all active routed experts
      run_linear_mat(Rk, m.routed_down, Rk.d_x_sc, Rk.d_z_in, R, D_lat, D, D, D_lat, false, det_reduce);
      if (!m.is_fitq1 && m.lru_enabled) {
        VX_CK(cudaEventRecord(Rk.z_rot_done, Rk.stream));
      }
      if (m.is_fitq1) {
        if (up_a16) {
          fitq1::launch_m5_fitq1_rot_f32(Rk.d_z_in, m.fitq1_up_sign_in, R, D_lat, m.fitq1_up_rot_in,
                                         false, 0.0f, Rk.d_z_rot_f32, Rk.stream);
        } else {
          fitq1::launch_m5_fitq1_rot_a8(Rk.d_z_in, m.fitq1_up_sign_in, R, D_lat, m.fitq1_up_rot_in,
                                        false, 0.0f, Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum,
                                        Rk.d_z_rot_f32, Rk.stream);
        }
      } else if (quant::fitq::is_fitq(static_cast<int>(m.ftype_up))) {
        if (cfg.exact_mode) {
          kern::launch_m5_moe_fitq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, R, D_lat, false, 0.0f, Rk.stream);
        } else {
          kern::launch_m5_moe_fitq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
        }
      } else if (std_moe_uses_q8_act(m.ftype_up) && !cfg.exact_mode) {
        kern::launch_m5_moe_q8_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, false, 0.0f, Rk.stream);
      }
    }

    // Sync ONLY router handoff (zero-copy mapped spin when R <= kMaxVerifyChain, event sync on prefill!)
    VX_CK(cudaSetDevice(ranks[0].dev));
    if (router_mapped) {
      wait_mapped_flag(ranks[0].h_router_flag, router_seq, ranks[0].stream);
    } else {
      VX_CK(cudaEventSynchronize(ranks[0].router_done));
    }
    const int32_t* top_ids = ranks[0].h_top_ids;
    const float* top_w = ranks[0].h_top_w;
    st.expert_cells += static_cast<uint64_t>(R) * K_top;

    // Step 3: Build per-rank expert buckets (splitting resident vs offloaded) and execute Up -> ReLU2 -> Down!
    const bool decode_fast = det_reduce || (R <= kMaxVerifyChain);
    const bool cell_reduce_r = det_reduce || (R <= kMaxVerifyChain);

    auto launch_moe_sub_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                                    int sub_ng, int sub_cells, bool dfast,
                                    float* deferred_cell_dst = nullptr,
                                    uint32_t override_ftype_up = 0,
                                    bool dn_is_nm = false) {
      const int layer_eff = m.exp_ff;
      const bool cell_reduce = (deferred_cell_dst == nullptr) && cell_reduce_r && (sub_cells <= Rk.det_cells_cap);
      float* down_dst = deferred_cell_dst ? deferred_cell_dst : (cell_reduce ? Rk.d_exp_cell_out : Rk.d_ar_buf);
      const bool atomic_out = (deferred_cell_dst == nullptr) && !cell_reduce;
      if (m.is_fitq1) {
        const bool up_a16 = cfg.exact_mode || fitq1_force_a16 || (m.fitq1_up_rot_in <= 1);
        const bool dn_a16 = cfg.exact_mode || fitq1_force_a16 || m.fitq1_dn_has_rot1;
        fitq1::launch_m5_fitq1_moe_up(
            sub_ng, sub_cells, D_lat, layer_eff, up_a16, det_reduce, dfast,
            Rk.d_fitq1_act_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
            Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum, Rk.d_z_rot_f32,
            Rk.d_exp_h, Rk.stream);
        if (dn_a16) {
          fitq1::launch_m5_fitq1_moe_rot_f32(
              Rk.d_exp_h, Rk.d_fitq1_act_dn, Rk.d_exp_starts, sub_ng, sub_cells, layer_eff,
              true, clamp_c, Rk.d_exp_h_rot, Rk.stream);
        } else {
          fitq1::launch_m5_fitq1_moe_rot_a8(
              Rk.d_exp_h, Rk.d_fitq1_act_dn, Rk.d_exp_starts, sub_ng, sub_cells, layer_eff,
              true, clamp_c, Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum,
              Rk.d_exp_h_rot, Rk.stream, nullptr, m.fitq1_dn_uniform_rot_in);
        }
        fitq1::launch_m5_fitq1_moe_down(
            sub_ng, sub_cells, layer_eff, D_lat, dn_a16, det_reduce, atomic_out, dfast,
            Rk.d_fitq1_act_dn, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
            Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum, Rk.d_exp_h_rot,
            Rk.d_fitq1_cell_tmp, down_dst, Rk.stream);
        if (cell_reduce) {
          kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, sub_cells, R, D_lat,
                                           Rk.d_ar_buf, Rk.stream);
        }
        return;
      }

      const uint32_t eff_ftype_up = override_ftype_up ? override_ftype_up : m.ftype_up;
      const bool up_fitq = quant::fitq::is_fitq(static_cast<int>(eff_ftype_up));
      const bool dn_fitq = quant::fitq::is_fitq(static_cast<int>(m.ftype_down));
      if (up_fitq) {
        const void* z_act = cfg.exact_mode ? static_cast<const void*>(Rk.d_z_rot_f32)
                                           : static_cast<const void*>(Rk.d_z_xq);
        kern::launch_m5_moe_fitq_up(static_cast<int>(eff_ftype_up), sub_ng, D_lat, layer_eff, cfg.exact_mode,
                                    Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                    z_act, Rk.d_exp_h, Rk.stream, nullptr, dfast);
      } else {
        bool hop_up_done = false;
#if defined(CX_ARCH_PACK_HOPPER)
        if (!det_reduce && kern::m5_moe_tc_enabled() &&
            eff_ftype_up == static_cast<uint32_t>(GgmlType::MXFP4) && R >= 32 && Rk.d_z_xq != nullptr) {
          hop_up_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_up_2wg(
              sub_ng, D_lat, layer_eff,
              Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
              m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_z_in, Rk.d_z_xq, Rk.d_exp_h, layer_eff,
              Rk.stream, nullptr, R, sub_cells);
          if (!hop_up_done) {
            hop_up_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_up(
                sub_ng, D_lat, layer_eff,
                Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_z_in, Rk.d_z_xq, Rk.d_exp_h, layer_eff,
                Rk.stream, nullptr, R, sub_cells);
          }
        }
#endif
        if (!hop_up_done) {
          const void* z_q8 = (std_moe_uses_q8_act(eff_ftype_up) && !cfg.exact_mode)
                                 ? static_cast<const void*>(Rk.d_z_xq)
                                 : nullptr;
          kern::launch_m5_moe_std_up(eff_ftype_up, sub_ng, D_lat, layer_eff, cfg.exact_mode,
                                     Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                     Rk.d_z_in, z_q8, Rk.d_exp_h, Rk.stream, nullptr,
                                     m.is_ragged ? Rk.d_exp_ff_active : nullptr, layer_eff, R, sub_cells,
                                     !det_reduce && Rk.exp_ptrs_aligned4);
        }
      }

      if (dn_fitq) {
        const void* h_act = nullptr;
        if (cfg.exact_mode) {
          kern::launch_m5_moe_fitq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, sub_cells, layer_eff, true, clamp_c, Rk.stream);
          h_act = Rk.d_exp_h_rot;
        } else {
          kern::launch_m5_moe_fitq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, sub_cells, layer_eff, clamp_c, Rk.stream);
          h_act = Rk.d_exp_hq;
        }
        kern::launch_m5_moe_fitq_down(static_cast<int>(m.ftype_down), sub_ng, layer_eff, D_lat, cfg.exact_mode, atomic_out,
                                      Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                      h_act, down_dst, Rk.stream, nullptr, dfast);
      } else {
        bool fused_dn_done = false;
#if defined(CX_ARCH_PACK_BLACKWELL)
        if (!cfg.exact_mode && !std_moe_uses_q8_act(m.ftype_down)) {
          if (dn_is_nm) {
            fused_dn_done = vx::arch::blackwell::bw_m5_try_moe_nm_down(
                sub_ng, layer_eff, D_lat, false, atomic_out,
                Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_exp_h, layer_eff, down_dst,
                Rk.stream, R, /*fuse_relu2=*/true, clamp_c);
          } else {
            fused_dn_done = vx::arch::blackwell::bw_m5_try_moe_down(
                m.ftype_down, sub_ng, layer_eff, D_lat, false, atomic_out,
                Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_exp_h, layer_eff, down_dst,
                Rk.stream, nullptr, R, sub_cells, /*fuse_relu2=*/true, clamp_c);
          }
        }
#else
        (void)dn_is_nm;
#endif
#if defined(CX_ARCH_PACK_HOPPER)
        if (!fused_dn_done && !det_reduce && kern::m5_moe_tc_enabled() &&
            m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) && R >= 32 && Rk.d_exp_hq != nullptr) {
          fused_dn_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_down_2wg(
              sub_ng, layer_eff, D_lat, atomic_out,
              Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
              m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_exp_h, Rk.d_exp_hq, layer_eff, down_dst,
              Rk.stream, nullptr, R, sub_cells, /*fuse_relu2=*/true, clamp_c);
          if (!fused_dn_done) {
            fused_dn_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_down(
                sub_ng, layer_eff, D_lat, atomic_out,
                Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_exp_h, Rk.d_exp_hq, layer_eff, down_dst,
                Rk.stream, nullptr, R, sub_cells, /*fuse_relu2=*/true, clamp_c);
          }
        }
#endif
        if (!fused_dn_done) {
          const void* h_q8 = nullptr;
          if (std_moe_uses_q8_act(m.ftype_down) && !cfg.exact_mode) {
            kern::launch_m5_moe_q8_quant_act(Rk.d_exp_h, Rk.d_exp_hq, sub_cells, layer_eff, true, clamp_c, Rk.stream);
            h_q8 = Rk.d_exp_hq;
          } else {
            kern::launch_m5_clamped_relu2_inplace(Rk.d_exp_h, static_cast<int64_t>(sub_cells) * layer_eff, clamp_c, Rk.stream);
          }
          kern::launch_m5_moe_std_down(m.ftype_down, sub_ng, layer_eff, D_lat, cfg.exact_mode, atomic_out,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_h, h_q8, down_dst, Rk.stream, nullptr,
                                       m.is_ragged ? Rk.d_exp_ff_active : nullptr, layer_eff, R, sub_cells,
                                       Rk.exp_ptrs_aligned4);
        }
      }
      if (cell_reduce) {
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, sub_cells, R, D_lat,
                                         Rk.d_ar_buf, Rk.stream);
      }
    };

    // Helper to execute a batch of already-in-VRAM GGUF expert pointers (in chunks of batch_cells_cap)
    auto exec_exp_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                              const std::vector<uint64_t>& p_up, const std::vector<uint64_t>& p_dn,
                              const std::vector<int32_t>& starts, const std::vector<int32_t>& crow,
                              const std::vector<float>& cw, int ng, int n_cells,
                              const std::vector<int32_t>* eff_opt = nullptr,
                              uint32_t override_ftype_up = 0,
                              bool dn_is_nm = false) {
      if (ng <= 0 || n_cells <= 0) return;
      const int batch_cells_cap = cell_reduce_r ? Rk.det_cells_cap : Rk.max_cells_cap;
      int g0 = 0;
      while (g0 < ng) {
        int g1 = g0;
        const int c_base = starts[static_cast<size_t>(g0)];
        while (g1 < ng && (starts[static_cast<size_t>(g1 + 1)] - c_base) <= batch_cells_cap) ++g1;
        if (g1 == g0) {
          const int c_end = starts[static_cast<size_t>(g0 + 1)];
          for (int cb = c_base; cb < c_end; cb += batch_cells_cap) {
            const int cn = std::min(batch_cells_cap, c_end - cb);
            const int32_t sub_st[2] = {0, cn};
            const uint64_t su = p_up[static_cast<size_t>(g0)];
            const uint64_t sd = p_dn[static_cast<size_t>(g0)];
            const int32_t ffe = (eff_opt && !eff_opt->empty()) ? (*eff_opt)[static_cast<size_t>(g0)] : 0;
            upload_gguf_meta_async(Rk, &su, &sd, sub_st, crow.data() + cb, cw.data() + cb,
                                   (eff_opt && !eff_opt->empty()) ? &ffe : nullptr, 1, cn);
            launch_moe_sub_batch(Rk, m, 1, cn, decode_fast, nullptr, override_ftype_up, dn_is_nm);
          }
          g0 = g0 + 1;
          continue;
        }

        const int sub_ng = g1 - g0;
        const int sub_cells = starts[static_cast<size_t>(g1)] - c_base;
        std::vector<int32_t> rel_st(static_cast<size_t>(sub_ng + 1));
        for (int i = 0; i <= sub_ng; ++i) rel_st[static_cast<size_t>(i)] = starts[static_cast<size_t>(g0 + i)] - c_base;

        upload_gguf_meta_async(Rk, p_up.data() + g0, p_dn.data() + g0, rel_st.data(),
                               crow.data() + c_base, cw.data() + c_base,
                               (eff_opt && !eff_opt->empty()) ? (eff_opt->data() + g0) : nullptr, sub_ng, sub_cells);
        launch_moe_sub_batch(Rk, m, sub_ng, sub_cells, decode_fast, nullptr, override_ftype_up, dn_is_nm);
        g0 = g1;
      }
    };

    // Helper to execute a batch of already-in-VRAM FITQ 1.0 expert descriptors (in chunks of batch_cells_cap)
    auto exec_fitq1_exp_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                                    const std::vector<fitq1::Fitq1ExpertDesc>& d_up,
                                    const std::vector<fitq1::Fitq1ExpertDesc>& d_dn,
                                    const std::vector<int32_t>& starts, const std::vector<int32_t>& crow,
                                    const std::vector<float>& cw, int ng, int n_cells,
                                    float* deferred_cell_dst = nullptr) {
      if (ng <= 0 || n_cells <= 0) return;
      const int batch_cells_cap = (deferred_cell_dst != nullptr || cell_reduce_r) ? Rk.det_cells_cap : Rk.max_cells_cap;
      int g0 = 0;
      while (g0 < ng) {
        int g1 = g0;
        const int c_base = starts[static_cast<size_t>(g0)];
        while (g1 < ng && (starts[static_cast<size_t>(g1 + 1)] - c_base) <= batch_cells_cap) ++g1;
        if (g1 == g0) {
          const int c_end = starts[static_cast<size_t>(g0 + 1)];
          for (int cb = c_base; cb < c_end; cb += batch_cells_cap) {
            const int cn = std::min(batch_cells_cap, c_end - cb);
            const int32_t sub_st[2] = {0, cn};
            upload_fitq1_meta_async(Rk, &d_up[static_cast<size_t>(g0)], &d_dn[static_cast<size_t>(g0)],
                                    sub_st, crow.data() + cb, cw.data() + cb, 1, cn);
            float* dst_p = deferred_cell_dst ? (deferred_cell_dst + static_cast<size_t>(cb) * D_lat) : nullptr;
            launch_moe_sub_batch(Rk, m, 1, cn, decode_fast, dst_p);
          }
          g0 = g0 + 1;
          continue;
        }

        const int sub_ng = g1 - g0;
        const int sub_cells = starts[static_cast<size_t>(g1)] - c_base;
        std::vector<int32_t> rel_st(static_cast<size_t>(sub_ng + 1));
        for (int i = 0; i <= sub_ng; ++i) rel_st[static_cast<size_t>(i)] = starts[static_cast<size_t>(g0 + i)] - c_base;

        upload_fitq1_meta_async(Rk, d_up.data() + g0, d_dn.data() + g0,
                                rel_st.data(), crow.data() + c_base, cw.data() + c_base, sub_ng, sub_cells);
        float* dst_p = deferred_cell_dst ? (deferred_cell_dst + static_cast<size_t>(c_base) * D_lat) : nullptr;
        launch_moe_sub_batch(Rk, m, sub_ng, sub_cells, decode_fast, dst_p);
        g0 = g1;
      }
    };

    // Bucket assignments by global expert id [0..layer_E) once on host
    std::vector<int32_t> e_cnt(static_cast<size_t>(layer_E), 0);
    for (int i = 0; i < R * K_top; ++i) {
      const int32_t e = top_ids[i];
      if (e >= 0 && e < layer_E) ++e_cnt[static_cast<size_t>(e)];
    }
    std::vector<int32_t> e_off(static_cast<size_t>(layer_E + 1), 0);
    for (int e = 0; e < layer_E; ++e) e_off[static_cast<size_t>(e + 1)] = e_off[static_cast<size_t>(e)] + e_cnt[static_cast<size_t>(e)];
    std::vector<int32_t> cur_pos = e_off;
    std::vector<int32_t> all_row(static_cast<size_t>(R * K_top));
    std::vector<float> all_w(static_cast<size_t>(R * K_top));
    for (int r = 0; r < R; ++r) {
      for (int k = 0; k < K_top; ++k) {
        const int idx = r * K_top + k;
        const int32_t e = top_ids[idx];
        if (e >= 0 && e < layer_E) {
          const int32_t p = cur_pos[static_cast<size_t>(e)]++;
          all_row[static_cast<size_t>(p)] = r;
          all_w[static_cast<size_t>(p)] = top_w[idx];
        }
      }
    }

    // Fast Parallel Multi-Rank FITQ 1.0 LRU Decode/Verify Path (W > 1, R <= kMaxVerifyChain, non-det):
    // Launches Chunk-0 miss DMA + resident hits on ALL ranks concurrently, round-robins miss chunks across GPUs,
    // and bypasses CPU sync on high-residency (>=80% VRAM) ranks with <= 4 misses (hidden completely behind hits!).
    bool handled_parallel_lru = false;
    if (W > 1 && R <= kMaxVerifyChain && !det_reduce) {
      std::vector<std::vector<int>> par_act_les(static_cast<size_t>(W));
      std::vector<int> par_tot_cells(static_cast<size_t>(W), 0);
      bool all_par_ok = true;
      for (int r = 0; r < W; ++r) {
        const RankCtx& Rk = ranks[static_cast<size_t>(r)];
        const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
        if (!m.is_fitq1 || !m.lru_enabled) {
          all_par_ok = false;
          break;
        }
        auto& al = par_act_les[static_cast<size_t>(r)];
        al.reserve(static_cast<size_t>(std::min(R * K_top, m.E_l)));
        int tc = 0;
        for (int le = 0; le < m.E_l; ++le) {
          const int cnt = e_cnt[static_cast<size_t>(m.e0 + le)];
          if (cnt > 0) {
            al.push_back(le);
            tc += cnt;
          }
        }
        if (tc > Rk.det_cells_cap) {
          all_par_ok = false;
          break;
        }
        par_tot_cells[static_cast<size_t>(r)] = tc;
      }
      if (all_par_ok) {
        handled_parallel_lru = true;
        const auto& ff = is_mtp ? *mtp_mf->fitq() : *mf->fitq();
        struct ParOrderedCollector {
          bool enabled = false;
          int storage_off = 0;
          int host_cell_base = -1;
          std::vector<int32_t> le_cell_base;
          std::vector<int32_t> all_crow_storage;
          void init(bool en, int E_l, int total_cells) {
            enabled = en;
            storage_off = 0;
            host_cell_base = -1;
            if (enabled) {
              le_cell_base.assign(static_cast<size_t>(E_l), -1);
              all_crow_storage.reserve(static_cast<size_t>(total_cells));
            }
          }
          float* record_batch(const std::vector<int>& les, const std::vector<int32_t>& st,
                              const std::vector<int32_t>& crow, float* d_cell_base, int D_lat_v) {
            if (!enabled) return nullptr;
            const int base_off = storage_off;
            for (size_t i = 0; i < les.size(); ++i) {
              const int le = les[i];
              const int cnt = st[i + 1] - st[i];
              le_cell_base[static_cast<size_t>(le)] = storage_off;
              for (int k = 0; k < cnt; ++k) all_crow_storage.push_back(crow[static_cast<size_t>(st[i] + k)]);
              storage_off += cnt;
            }
            return d_cell_base + static_cast<size_t>(base_off) * static_cast<size_t>(D_lat_v);
          }
        };
        struct ParMissJob {
          int le;
          int victim;
        };
        struct ParChunkBatch {
          std::vector<fitq1::Fitq1ExpertDesc> up, dn;
          std::vector<int32_t> st, crow;
          std::vector<float> cw;
          std::vector<int> les;
          bool uses_d_stage = false;
        };
        struct ParRankState {
          bool rec_t0 = false;
          int chunk_sz = 1;
          int n_miss = 0;
          int cur_c0 = 0;
          int buf = 0;
          ParOrderedCollector ordered;
          std::vector<ParMissJob> miss_jobs;
          ParChunkBatch cur_cb;
          std::vector<int> cpu_les;
          std::vector<fitq1_cpu::HostExpertDesc> cpu_descs;
          std::vector<int32_t> cpu_st;
          std::vector<int32_t> cpu_row;
          std::vector<float> cpu_w;
        };
        struct ParCpuGuard {
          fitq1_cpu::Fitq1CpuPool* pool = nullptr;
          bool active = false;
          double wait() {
            if (!active || !pool) return 0.0;
            active = false;
            return pool->wait();
          }
          ~ParCpuGuard() {
            if (active && pool) (void)pool->wait();
          }
        };

        std::vector<ParRankState> drs(static_cast<size_t>(W));
        ParCpuGuard cpu_guard{cpu_pool.get(), false};

        auto enqueue_par_miss = [&](int r, int c0, int c1, int buf) -> ParChunkBatch {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          const auto& miss_jobs = drs[static_cast<size_t>(r)].miss_jobs;
          ParChunkBatch cb;
          const int cnt_j = c1 - c0;
          cb.up.reserve(static_cast<size_t>(cnt_j));
          cb.dn.reserve(static_cast<size_t>(cnt_j));
          cb.les.reserve(static_cast<size_t>(cnt_j));
          cb.st.reserve(static_cast<size_t>(cnt_j + 1));
          cb.st.push_back(0);
          for (int j = c0; j < c1; ++j) {
            if (miss_jobs[static_cast<size_t>(j)].victim < 0) {
              cb.uses_d_stage = true;
              break;
            }
          }
          if (cb.uses_d_stage) VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf], 0));
          bool synced_bounce = false;
          int stage_k = 0, bounce_k = 0;
          for (int j = c0; j < c1; ++j) {
            const ParMissJob& mj = miss_jobs[static_cast<size_t>(j)];
            const size_t ule = static_cast<size_t>(mj.le);
            const auto& mu = m.fitq1_up_meta[ule];
            const auto& md = m.fitq1_dn_meta[ule];
            st.expert_miss_bytes += static_cast<uint64_t>(mu.blob_bytes + md.blob_bytes);
            uint8_t* du = (mj.victim >= 0)
                              ? (m.d_up_slab + static_cast<size_t>(mj.victim) * m.up_exp_bytes)
                              : (Rk.d_stage_up[buf] + static_cast<size_t>(stage_k) * m.up_exp_bytes);
            uint8_t* dd = (mj.victim >= 0)
                              ? (m.d_down_slab + static_cast<size_t>(mj.victim) * m.down_exp_bytes)
                              : (Rk.d_stage_down[buf] + static_cast<size_t>(stage_k) * m.down_exp_bytes);
            if (mj.victim < 0) ++stage_k;
            const uint8_t* hu_src = m.host_up(mj.le);
            const uint8_t* hd_src = m.host_down(mj.le);
            if (hu_src && hd_src) {
              VX_CK(cudaMemcpyAsync(du, hu_src, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              VX_CK(cudaMemcpyAsync(dd, hd_src, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
            } else {
              if (!synced_bounce) {
                VX_CK(cudaEventSynchronize(Rk.copy_done[buf]));
                synced_bounce = true;
              }
              uint8_t* hu = Rk.h_stage_up[buf] + static_cast<size_t>(bounce_k) * m.up_exp_bytes;
              uint8_t* hd = Rk.h_stage_down[buf] + static_cast<size_t>(bounce_k) * m.down_exp_bytes;
              pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, mu, hu);
              pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], md, hd);
              VX_CK(cudaMemcpyAsync(du, hu, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              VX_CK(cudaMemcpyAsync(dd, hd, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              ++bounce_k;
            }
            cb.up.push_back(make_fitq1_exp_desc(mu, du, m.fitq1_up_sign_in));
            cb.dn.push_back(make_fitq1_exp_desc(md, dd, nullptr));
            cb.les.push_back(mj.le);
            const int ge = m.e0 + mj.le;
            const int b = e_off[static_cast<size_t>(ge)];
            const int cnt = e_cnt[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              cb.crow.push_back(all_row[static_cast<size_t>(b + i)]);
              cb.cw.push_back(all_w[static_cast<size_t>(b + i)]);
            }
            cb.st.push_back(static_cast<int32_t>(cb.crow.size()));
          }
          VX_CK(cudaEventRecord(Rk.copy_done[buf], Rk.copy_stream));
          return cb;
        };

        // Phase 1: Partition LRU hits/misses + launch Chunk-0 DMA & resident hits on ALL ranks concurrently!
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          ParRankState& dr = drs[static_cast<size_t>(r)];
          const auto& act_les = par_act_les[static_cast<size_t>(r)];
          const int total_layer_cells = par_tot_cells[static_cast<size_t>(r)];
          const bool rank_cpu_hybrid = (rank_cpu_hybrid_arr[static_cast<size_t>(r)] != 0u);
          dr.rec_t0 = (rank_t0_rec[static_cast<size_t>(r)] != 0u);
          dr.ordered.init(cell_reduce_r && total_layer_cells > 0, m.E_l, total_layer_cells);

          std::vector<uint8_t> pinned;
          std::vector<int> hit_les, miss_les, promote_les, stage_les;
          plan_lru_decode_misses(m, R, act_les, e_cnt, e_off, all_row,
                                 pinned, hit_les, miss_les, promote_les, stage_les);
          const bool gpu_direct_small = (m.n_res * 5 >= m.E_l * 4) && (static_cast<int>(miss_les.size()) <= 4);
          if (gpu_direct_small) {
            dr.rec_t0 = false;
          } else if (rank_cpu_hybrid && !miss_les.empty()) {
            struct PrioMiss {
              int le;
              bool want_promote;
              int cnt;
              bool is_pinned;
              bool has_row0;
            };
            std::vector<PrioMiss> pm;
            pm.reserve(promote_les.size() + stage_les.size());
            for (int le : promote_les) {
              const int ge = m.e0 + le;
              pm.push_back({le, true, e_cnt[static_cast<size_t>(ge)], m.host_up(le) != nullptr,
                            all_row[static_cast<size_t>(e_off[static_cast<size_t>(ge)])] == 0});
            }
            for (int le : stage_les) {
              const int ge = m.e0 + le;
              pm.push_back({le, false, e_cnt[static_cast<size_t>(ge)], m.host_up(le) != nullptr,
                            all_row[static_cast<size_t>(e_off[static_cast<size_t>(ge)])] == 0});
            }
            std::stable_sort(pm.begin(), pm.end(), [](const PrioMiss& a, const PrioMiss& b) {
              if (a.want_promote != b.want_promote) return a.want_promote > b.want_promote;
              if (a.cnt != b.cnt) return a.cnt > b.cnt;
              if (a.is_pinned != b.is_pinned) return a.is_pinned > b.is_pinned;
              return a.has_row0 > b.has_row0;
            });
            const double split_f = (R == 1) ? dec1_cpu_frac : decv_cpu_frac;
            const int n_tot = static_cast<int>(pm.size());
            const int n_cpu = std::clamp(static_cast<int>(std::llround(static_cast<double>(n_tot) * split_f)), 0, n_tot);
            const int n_gpu = n_tot - n_cpu;
            promote_les.clear();
            stage_les.clear();
            for (int i = 0; i < n_gpu; ++i) {
              if (pm[static_cast<size_t>(i)].want_promote) promote_les.push_back(pm[static_cast<size_t>(i)].le);
              else stage_les.push_back(pm[static_cast<size_t>(i)].le);
            }
            dr.cpu_les.reserve(static_cast<size_t>(n_cpu));
            for (int i = n_gpu; i < n_tot; ++i) dr.cpu_les.push_back(pm[static_cast<size_t>(i)].le);
          }

          dr.miss_jobs.reserve(promote_les.size() + stage_les.size());
          for (int le : promote_les) {
            int victim = -1;
            uint64_t best_t = std::numeric_limits<uint64_t>::max();
            for (int s = 0; s < m.n_res; ++s) {
              if (!pinned[static_cast<size_t>(s)] && m.slot_lru[static_cast<size_t>(s)] < best_t) {
                best_t = m.slot_lru[static_cast<size_t>(s)];
                victim = s;
              }
            }
            if (victim < 0) fail("mistral5 fitq1: LRU cache internal error (no unpinned victim slot)");
            const int32_t old_le = m.exp_of_slot[static_cast<size_t>(victim)];
            if (old_le >= 0) m.slot_of_exp[static_cast<size_t>(old_le)] = -1;
            m.exp_of_slot[static_cast<size_t>(victim)] = le;
            m.slot_of_exp[static_cast<size_t>(le)] = victim;
            m.slot_lru[static_cast<size_t>(victim)] = ++m.lru_clock;
            pinned[static_cast<size_t>(victim)] = 1u;
            dr.miss_jobs.push_back({le, victim});
          }
          for (int le : stage_les) dr.miss_jobs.push_back({le, -1});

          dr.n_miss = static_cast<int>(dr.miss_jobs.size());
          dr.chunk_sz = std::min(std::max(1, Rk.stage_slots_per_buf), 4);
          st.expert_misses += static_cast<uint64_t>(dr.n_miss);
          if (!promote_les.empty()) {
            // Ensure prior layers on Rk.stream finish reading evicted resident VRAM slots before copy_stream overwrites them.
            // On r == 0 when router_mapped, h_router_flag already guarantees prior MoE GEMMs completed before publish_router_mapped!
            if (r == 0 && router_mapped) {
              // Prior reads on R0.stream already completed before h_router_flag was observed!
            } else if (sc_prelaunched) {
              VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
            } else {
              VX_CK(cudaEventRecord(Rk.lru_compute_done, Rk.stream));
              VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.lru_compute_done, 0));
            }
          }
          if (dr.n_miss > 0) {
            dr.cur_cb = enqueue_par_miss(r, 0, std::min(dr.chunk_sz, dr.n_miss), 0);
          }
          if (!hit_les.empty()) {
            std::vector<fitq1::Fitq1ExpertDesc> h_up, h_dn;
            std::vector<int32_t> h_st{0}, h_r;
            std::vector<float> h_wt;
            h_up.reserve(hit_les.size());
            h_dn.reserve(hit_les.size());
            for (int le : hit_les) {
              const size_t ule = static_cast<size_t>(le);
              h_up.push_back(make_fitq1_exp_desc(m.fitq1_up_meta[ule], m.dev_up(le), m.fitq1_up_sign_in));
              h_dn.push_back(make_fitq1_exp_desc(m.fitq1_dn_meta[ule], m.dev_down(le), nullptr));
              const int ge = m.e0 + le;
              const int b = e_off[static_cast<size_t>(ge)];
              const int cnt = e_cnt[static_cast<size_t>(ge)];
              for (int i = 0; i < cnt; ++i) {
                h_r.push_back(all_row[static_cast<size_t>(b + i)]);
                h_wt.push_back(all_w[static_cast<size_t>(b + i)]);
              }
              h_st.push_back(static_cast<int32_t>(h_r.size()));
            }
            float* dst_p = dr.ordered.record_batch(hit_les, h_st, h_r, Rk.d_exp_cell_out, D_lat);
            exec_fitq1_exp_batch(Rk, m, h_up, h_dn, h_st, h_r, h_wt,
                                 static_cast<int>(h_up.size()), static_cast<int>(h_r.size()), dst_p);
          }
        }

        // Phase 1.5: Submit first rank's CPU batch (if any) while ALL GPUs execute resident hits & miss DMA!
        int active_cpu_rank = -1;
        auto submit_par_cpu = [&](int r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          ParRankState& dr = drs[static_cast<size_t>(r)];
          dr.cpu_descs.reserve(dr.cpu_les.size());
          dr.cpu_st.reserve(dr.cpu_les.size() + 1);
          dr.cpu_st.push_back(0);
          for (int le : dr.cpu_les) {
            dr.cpu_descs.push_back(make_fitq1_host_exp_desc(ff, m, le));
            const int ge = m.e0 + le;
            const int b = e_off[static_cast<size_t>(ge)];
            const int cnt = e_cnt[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              dr.cpu_row.push_back(all_row[static_cast<size_t>(b + i)]);
              dr.cpu_w.push_back(all_w[static_cast<size_t>(b + i)]);
            }
            dr.cpu_st.push_back(static_cast<int32_t>(dr.cpu_row.size()));
          }
          st.expert_misses += static_cast<uint64_t>(dr.cpu_les.size());
          VX_CK(cudaSetDevice(Rk.dev));
          if (rank_z_mapped[static_cast<size_t>(r)] != 0u) {
            wait_mapped_flag(Rk.h_z_flag, rank_z_seq[static_cast<size_t>(r)], Rk.stream);
          } else {
            VX_CK(cudaEventSynchronize(Rk.z_d2h_done));
            Rk.z_d2h_pending = false;
          }
          fitq1_cpu::BatchJob cjob{};
          cjob.experts = dr.cpu_descs.data();
          cjob.n_experts = static_cast<int>(dr.cpu_descs.size());
          cjob.starts = dr.cpu_st.data();
          cjob.cell_row = dr.cpu_row.data();
          cjob.cell_w = dr.cpu_w.data();
          cjob.n_cells = static_cast<int>(dr.cpu_row.size());
          cjob.z_i8 = Rk.h_cpu_z_i8;
          cjob.z_scale = Rk.h_cpu_z_scale;
          cjob.z_sum = Rk.h_cpu_z_sum;
          cjob.R = R;
          cjob.D_lat = D_lat;
          cjob.exp_ff = m.exp_ff;
          cjob.clamp_c = clamp_c;
          cjob.z_out = dr.ordered.enabled ? nullptr : Rk.h_cpu_z_out;
          cjob.cell_out = dr.ordered.enabled ? Rk.h_cpu_cell_out : nullptr;
          cpu_pool->submit(cjob);
          cpu_guard.active = true;
          active_cpu_rank = r;
        };
        for (int r = 0; r < W; ++r) {
          if (!drs[static_cast<size_t>(r)].cpu_les.empty()) {
            submit_par_cpu(r);
            break;
          }
        }

        // Phase 2: Round-robin miss chunks across ALL ranks concurrently!
        for (;;) {
          bool any_more = false;
          for (int r = 0; r < W; ++r) {
            ParRankState& dr = drs[static_cast<size_t>(r)];
            if (dr.cur_c0 >= dr.n_miss) continue;
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
            VX_CK(cudaSetDevice(Rk.dev));
            const int next_c0 = dr.cur_c0 + dr.chunk_sz;
            ParChunkBatch next_cb;
            if (next_c0 < dr.n_miss) {
              next_cb = enqueue_par_miss(r, next_c0, std::min(next_c0 + dr.chunk_sz, dr.n_miss), dr.buf ^ 1);
            }
            VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[dr.buf], 0));
            float* dst_p = dr.ordered.record_batch(dr.cur_cb.les, dr.cur_cb.st, dr.cur_cb.crow, Rk.d_exp_cell_out, D_lat);
            exec_fitq1_exp_batch(Rk, m, dr.cur_cb.up, dr.cur_cb.dn, dr.cur_cb.st, dr.cur_cb.crow, dr.cur_cb.cw,
                                 static_cast<int>(dr.cur_cb.up.size()), static_cast<int>(dr.cur_cb.crow.size()), dst_p);
            if (dr.cur_cb.uses_d_stage) VX_CK(cudaEventRecord(Rk.stage_free[dr.buf], Rk.stream));
            dr.cur_cb = std::move(next_cb);
            dr.cur_c0 = next_c0;
            dr.buf ^= 1;
            if (dr.cur_c0 < dr.n_miss) any_more = true;
          }
          if (!any_more) break;
        }

        // Phase 3: Record GPU timing, flush WDDM streams, join CPU batches, and launch ordered cell reduction on ALL ranks!
        const int t_bkt = (R == 1) ? 0 : 1;
        for (int r = 0; r < W; ++r) {
          ParRankState& dr = drs[static_cast<size_t>(r)];
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          if (dr.rec_t0 && (!dr.cpu_les.empty() || dr.n_miss > 0)) {
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaEventRecord(Rk.moe_t1, Rk.stream));
          }
          if (active_cpu_rank >= 0) {
            VX_CK(cudaSetDevice(Rk.dev));
            flush_wddm_stream(Rk.copy_stream);
            flush_wddm_stream(Rk.stream);
          }
        }
        while (active_cpu_rank >= 0) {
          const int r = active_cpu_rank;
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          ParRankState& dr = drs[static_cast<size_t>(r)];
          const double t_cpu_ms = cpu_guard.wait();
          VX_CK(cudaSetDevice(Rk.dev));
          if (dr.rec_t0) {
            Rk.moe_timing_pending = true;
            Rk.moe_timing_bucket = t_bkt;
            Rk.moe_timing_cpu_ms = t_cpu_ms;
          }
          if (dr.ordered.enabled) {
            if (Rk.d_cpu_cell_out_mapped != nullptr) {
              dr.ordered.host_cell_base = dr.ordered.storage_off;
              (void)dr.ordered.record_batch(dr.cpu_les, dr.cpu_st, dr.cpu_row, Rk.d_exp_cell_out, D_lat);
            } else {
              float* dst_p = dr.ordered.record_batch(dr.cpu_les, dr.cpu_st, dr.cpu_row, Rk.d_exp_cell_out, D_lat);
              const size_t cpu_cell_bytes = dr.cpu_row.size() * static_cast<size_t>(D_lat) * sizeof(float);
              VX_CK(cudaMemcpyAsync(dst_p, Rk.h_cpu_cell_out, cpu_cell_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              VX_CK(cudaEventRecord(Rk.cpu_z_h2d_done, Rk.copy_stream));
              VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.cpu_z_h2d_done, 0));
            }
          } else if (R <= kMaxVerifyChain && Rk.d_cpu_z_out_mapped != nullptr) {
            kern::launch_m5_add_inplace(Rk.d_ar_buf, Rk.d_cpu_z_out_mapped, static_cast<int64_t>(R) * D_lat, Rk.stream, true);
          } else {
            VX_CK(cudaMemcpyAsync(Rk.d_z_norm, Rk.h_cpu_z_out, z_out_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
            VX_CK(cudaEventRecord(Rk.cpu_z_h2d_done, Rk.copy_stream));
            VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.cpu_z_h2d_done, 0));
            kern::launch_m5_add_inplace(Rk.d_ar_buf, Rk.d_z_norm, static_cast<int64_t>(R) * D_lat, Rk.stream);
          }
          active_cpu_rank = -1;
          for (int nr = r + 1; nr < W; ++nr) {
            if (!drs[static_cast<size_t>(nr)].cpu_les.empty()) {
              submit_par_cpu(nr);
              break;
            }
          }
        }
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          ParRankState& dr = drs[static_cast<size_t>(r)];
          if (dr.rec_t0 && dr.cpu_les.empty() && dr.n_miss > 0) {
            Rk.moe_timing_pending = true;
            Rk.moe_timing_bucket = t_bkt;
            Rk.moe_timing_cpu_ms = 0.0;
          }
          if (dr.ordered.enabled && dr.ordered.storage_off > 0) {
            const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
            VX_CK(cudaSetDevice(Rk.dev));
            std::vector<int32_t> cell_order;
            cell_order.reserve(static_cast<size_t>(dr.ordered.storage_off));
            for (int le : par_act_les[static_cast<size_t>(r)]) {
              const int base = dr.ordered.le_cell_base[static_cast<size_t>(le)];
              if (base < 0) continue;
              const int cnt = e_cnt[static_cast<size_t>(m.e0 + le)];
              for (int i = 0; i < cnt; ++i) cell_order.push_back(base + i);
            }
            const int os = Rk.ordered_meta_slot;
            Rk.ordered_meta_slot = (os + 1) % RankCtx::kOrderedMetaSlots;
            const size_t ord_bytes = static_cast<size_t>(dr.ordered.storage_off) * sizeof(int32_t);
            std::memcpy(Rk.h_exp_all_cell_row[os], dr.ordered.all_crow_storage.data(), ord_bytes);
            std::memcpy(Rk.h_exp_cell_order[os], cell_order.data(), ord_bytes);
            VX_CK(cudaMemcpyAsync(Rk.d_exp_all_cell_row, Rk.h_exp_all_cell_row[os], ord_bytes,
                                  cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_order, Rk.h_exp_cell_order[os], ord_bytes,
                                  cudaMemcpyHostToDevice, Rk.stream));
            const float* host_cptr = (dr.ordered.host_cell_base >= 0) ? Rk.d_cpu_cell_out_mapped : nullptr;
            const int host_cbase = (dr.ordered.host_cell_base >= 0) ? dr.ordered.host_cell_base : 0;
            kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_all_cell_row, dr.ordered.storage_off, R, D_lat,
                                             Rk.d_ar_buf, Rk.stream, nullptr, Rk.d_exp_cell_order,
                                             host_cptr, host_cbase);
          }
        }
      }
    }

    // True Parallel Multi-GPU GGUF Offload + Combined Single-Pass MXFP4 CPU Hybrid + Pinned Bounce Buffers (W > 1)!
    // Eliminates Rank 0 -> Rank 1 serialization so all GPUs stream PCIe concurrently while all CPU cores run 1 BatchJob!
    if (!handled_parallel_lru && W > 1) {
      bool all_gguf = true;
      for (int r = 0; r < W; ++r) {
        const MoeLayerWeights& mr = is_mtp ? ranks[static_cast<size_t>(r)].mtp.moe
                                           : ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(layer_idx)].moe;
        if (mr.is_fitq1) { all_gguf = false; break; }
      }
      if (all_gguf) {
        handled_parallel_lru = true;
        struct ParGgufChunk {
          std::vector<uint64_t> up, dn;
          std::vector<uint8_t*> nm_src, nm_dst;
          std::vector<int32_t> nm_ff;
          std::vector<int32_t> starts, row, eff;
          std::vector<float> w;
          bool dn_is_nm = false;
        };
        struct ParGgufRank {
          std::vector<uint64_t> res_up, res_dn;
          std::vector<int32_t> res_st{0}, res_row, res_eff;
          std::vector<float> res_w;
          std::vector<int> gpu_off_les;
          std::vector<int> gpu_victims;
          int eff_cap = 1;
          int n_off = 0;
          size_t gpu_off_bytes = 0;
          int cur_o0 = 0;
          int buf_idx = 0;
          uint32_t off_ftype_up = 0;
          bool any_promoted = false;
          bool use_mxfp4_hyb = false;
          bool rec_t0 = false;
          ParGgufChunk cur_sb;
        };
        struct ParMxfp4CpuGuard {
          mxfp4_cpu::Mxfp4CpuPool* pool = nullptr;
          bool active = false;
          double wait() {
            if (!active || !pool) return 0.0;
            active = false;
            return pool->wait();
          }
          ~ParMxfp4CpuGuard() {
            if (active && pool) (void)pool->wait();
          }
        };

        std::vector<ParGgufRank> grs(static_cast<size_t>(W));
        std::vector<mxfp4_cpu::HostMxfp4ExpertDesc> cpu_descs;
        std::vector<int32_t> cpu_st{0}, cpu_row;
        std::vector<float> cpu_w;
        auto to_cpu_fmt = [](uint32_t ft, bool is_nm) -> mxfp4_cpu::CpuWeightFmt {
          if (ft == static_cast<uint32_t>(GgmlType::MXFP4)) {
            return is_nm ? mxfp4_cpu::CpuWeightFmt::Mxfp4Nm : mxfp4_cpu::CpuWeightFmt::Mxfp4Row;
          }
          return static_cast<mxfp4_cpu::CpuWeightFmt>(ft);
        };

        // Phase 1a: Collect resident hits + eligible CPU-offload misses across ALL ranks
        std::vector<std::vector<uint8_t>> gguf_pinned_all(static_cast<size_t>(W));
        std::vector<int> gguf_n_pinned_all(static_cast<size_t>(W), 0);
        std::vector<uint8_t> gguf_lru_active_all(static_cast<size_t>(W), 0u);
        std::vector<std::vector<int>> elig_cpu_all(static_cast<size_t>(W));
        int total_elig = 0;
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          ParGgufRank& gr = grs[static_cast<size_t>(r)];
          gr.use_mxfp4_hyb = (rank_mxfp4_hybrid_arr[static_cast<size_t>(r)] != 0u);
          gr.rec_t0 = (rank_t0_rec[static_cast<size_t>(r)] != 0u);
          gr.off_ftype_up = m.host_ftype_up ? m.host_ftype_up : m.ftype_up;

          const bool gguf_lru_active = m.lru_enabled && (R <= kMaxVerifyChain) && !det_reduce;
          gguf_lru_active_all[static_cast<size_t>(r)] = gguf_lru_active ? 1u : 0u;
          auto& gguf_pinned = gguf_pinned_all[static_cast<size_t>(r)];
          if (gguf_lru_active) {
            if (R > 1) ++m.verify_step;
            gguf_pinned.assign(static_cast<size_t>(m.n_res), 0u);
          }
          std::vector<int> off_les;
          for (int le = 0; le < m.E_l; ++le) {
            const int ge = m.e0 + le;
            const int cnt = e_cnt[static_cast<size_t>(ge)];
            if (cnt == 0) continue;
            if (m.is_ragged && m.exp_ff_loc(le, m.exp_ff) <= 0) continue;
            if (const uint8_t* du = m.dev_up(le)) {
              if (gguf_lru_active) {
                const int32_t s = m.slot_of_exp[static_cast<size_t>(le)];
                if (s >= 0 && s < m.n_res) {
                  gguf_pinned[static_cast<size_t>(s)] = 1u;
                  ++gguf_n_pinned_all[static_cast<size_t>(r)];
                  m.slot_lru[static_cast<size_t>(s)] = ++m.lru_clock;
                }
              }
              gr.res_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
              gr.res_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m.dev_down(le))));
              if (m.is_ragged) gr.res_eff.push_back(m.exp_ff_loc(le, m.exp_ff));
              const int b = e_off[static_cast<size_t>(ge)];
              for (int i = 0; i < cnt; ++i) {
                gr.res_row.push_back(all_row[static_cast<size_t>(b + i)]);
                gr.res_w.push_back(all_w[static_cast<size_t>(b + i)]);
              }
              gr.res_st.push_back(static_cast<int32_t>(gr.res_row.size()));
            } else {
              off_les.push_back(le);
            }
          }
          if (gr.use_mxfp4_hyb && !off_les.empty()) {
            auto& elig = elig_cpu_all[static_cast<size_t>(r)];
            for (int le : off_les) {
              if (m.host_up(le) != nullptr && m.host_down(le) != nullptr) {
                elig.push_back(le);
              } else {
                gr.gpu_off_les.push_back(le);
                gr.gpu_off_bytes += m.host_up_bytes_loc(le) + m.exp_dn_bytes_loc(le);
              }
            }
            std::stable_sort(elig.begin(), elig.end(), [&](int a, int b) {
              const int ca = e_cnt[static_cast<size_t>(m.e0 + a)];
              const int cb = e_cnt[static_cast<size_t>(m.e0 + b)];
              if (ca != cb) return ca > cb;
              return m.exp_ff_loc(a, exp_ff) > m.exp_ff_loc(b, exp_ff);
            });
            total_elig += static_cast<int>(elig.size());
          } else {
            for (int le : off_les) {
              gr.gpu_off_les.push_back(le);
              gr.gpu_off_bytes += m.host_up_bytes_loc(le) + m.exp_dn_bytes_loc(le);
            }
          }
        }

        // Phase 1b: Rank-Skew-Aware Cross-Rank GPU/CPU Split!
        // Assigns GPU misses greedily to whichever rank has MINIMUM gpu_off_bytes so all GPUs finish
        // PCIe H2D together (eliminating AllReduce skew spin-waits!), and sends the rest to ONE CPU batch!
        if (total_elig > 0) {
          const double split_f = (R == 1) ? dec1_cpu_frac : ((R <= 8) ? decv_cpu_frac : dec16_cpu_frac);
          const int n_cpu_total = std::clamp(static_cast<int>(std::llround(static_cast<double>(total_elig) * split_f)),
                                             0, total_elig);
          const int n_gpu_total = total_elig - n_cpu_total;
          std::vector<size_t> cur_idx(static_cast<size_t>(W), 0);
          for (int g = 0; g < n_gpu_total; ++g) {
            int best_r = -1;
            size_t best_bytes = std::numeric_limits<size_t>::max();
            int best_cnt = -1;
            int best_ff = -1;
            for (int r = 0; r < W; ++r) {
              const auto& elig = elig_cpu_all[static_cast<size_t>(r)];
              if (cur_idx[static_cast<size_t>(r)] >= elig.size()) continue;
              const RankCtx& Rk = ranks[static_cast<size_t>(r)];
              const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
              const int le = elig[cur_idx[static_cast<size_t>(r)]];
              const int cnt = e_cnt[static_cast<size_t>(m.e0 + le)];
              const int ffe = m.exp_ff_loc(le, exp_ff);
              const size_t cur_b = grs[static_cast<size_t>(r)].gpu_off_bytes;
              if (best_r < 0 || cur_b < best_bytes ||
                  (cur_b == best_bytes && (cnt > best_cnt || (cnt == best_cnt && ffe > best_ff)))) {
                best_r = r;
                best_bytes = cur_b;
                best_cnt = cnt;
                best_ff = ffe;
              }
            }
            if (best_r < 0) break;
            const RankCtx& Rk = ranks[static_cast<size_t>(best_r)];
            const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
            const int le = elig_cpu_all[static_cast<size_t>(best_r)][cur_idx[static_cast<size_t>(best_r)]++];
            grs[static_cast<size_t>(best_r)].gpu_off_les.push_back(le);
            grs[static_cast<size_t>(best_r)].gpu_off_bytes += m.host_up_bytes_loc(le) + m.exp_dn_bytes_loc(le);
          }
          for (int r = 0; r < W; ++r) {
            const RankCtx& Rk = ranks[static_cast<size_t>(r)];
            const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
            const ParGgufRank& gr = grs[static_cast<size_t>(r)];
            const auto& elig = elig_cpu_all[static_cast<size_t>(r)];
            if (cur_idx[static_cast<size_t>(r)] < elig.size()) {
              const auto up_fmt = to_cpu_fmt(gr.off_ftype_up, false);
              const auto dn_fmt = to_cpu_fmt(m.ftype_down, m.h_dn_is_nm);
              for (size_t i = cur_idx[static_cast<size_t>(r)]; i < elig.size(); ++i) {
                const int le = elig[i];
                mxfp4_cpu::HostMxfp4ExpertDesc desc{};
                desc.up_ptr = m.host_up(le);
                desc.dn_ptr = m.host_down(le);
                desc.eff_ff = m.exp_ff_loc(le, exp_ff);
                desc.up_fmt = up_fmt;
                desc.dn_fmt = dn_fmt;
                desc.up_res_q2_ptr = m.host_up_res(le);
                desc.dn_norm_ptr = m.host_dn_norm(le);
                cpu_descs.push_back(desc);
                const int ge = m.e0 + le;
                const int b = e_off[static_cast<size_t>(ge)];
                const int cnt = e_cnt[static_cast<size_t>(ge)];
                for (int k = 0; k < cnt; ++k) {
                  cpu_row.push_back(all_row[static_cast<size_t>(b + k)]);
                  cpu_w.push_back(all_w[static_cast<size_t>(b + k)]);
                }
                cpu_st.push_back(static_cast<int32_t>(cpu_row.size()));
              }
              st.expert_misses += static_cast<uint64_t>(elig.size() - cur_idx[static_cast<size_t>(r)]);
            }
          }
        }

        // Phase 1c: Plan per-rank LRU victims & streaming capacities
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          ParGgufRank& gr = grs[static_cast<size_t>(r)];
          const bool gguf_lru_active = (gguf_lru_active_all[static_cast<size_t>(r)] != 0u);
          auto& gguf_pinned = gguf_pinned_all[static_cast<size_t>(r)];
          const int gguf_n_pinned = gguf_n_pinned_all[static_cast<size_t>(r)];
          gr.gpu_victims.assign(gr.gpu_off_les.size(), -1);
          if (gguf_lru_active && !gr.gpu_off_les.empty()) {
            const int max_promote = std::max(0, m.n_res - gguf_n_pinned);
            const bool low_res_verify = (R > 1) && (m.n_res * 4 < m.E_l);
            const int min_cnt_promo = low_res_verify ? std::max(3, (R + 1) / 2) : 2;
            const uint64_t recur_win = low_res_verify ? 2ULL : 4ULL;
            int n_promoted = 0;
            for (size_t idx = 0; idx < gr.gpu_off_les.size(); ++idx) {
              const int le = gr.gpu_off_les[idx];
              const int ge = m.e0 + le;
              const int cnt = e_cnt[static_cast<size_t>(ge)];
              const bool has_row0 = (all_row[static_cast<size_t>(e_off[static_cast<size_t>(ge)])] == 0);
              bool should_promote = (R == 1) || has_row0 || (cnt >= min_cnt_promo);
              if (!should_promote) {
                const uint64_t prev = m.verify_miss_tick[static_cast<size_t>(le)];
                if (prev != 0ULL && (m.verify_step - prev) <= recur_win) should_promote = true;
              }
              if (should_promote && n_promoted < max_promote) {
                int victim = -1;
                uint64_t best_t = std::numeric_limits<uint64_t>::max();
                for (int s = 0; s < m.n_res; ++s) {
                  if (!gguf_pinned[static_cast<size_t>(s)] && m.slot_lru[static_cast<size_t>(s)] < best_t) {
                    best_t = m.slot_lru[static_cast<size_t>(s)];
                    victim = s;
                  }
                }
                if (victim >= 0) {
                  m.verify_miss_tick[static_cast<size_t>(le)] = 0ULL;
                  const int32_t old_le = m.exp_of_slot[static_cast<size_t>(victim)];
                  if (old_le >= 0) m.slot_of_exp[static_cast<size_t>(old_le)] = -1;
                  m.exp_of_slot[static_cast<size_t>(victim)] = le;
                  m.slot_of_exp[static_cast<size_t>(le)] = victim;
                  m.slot_lru[static_cast<size_t>(victim)] = ++m.lru_clock;
                  gguf_pinned[static_cast<size_t>(victim)] = 1u;
                  gr.gpu_victims[idx] = victim;
                  ++n_promoted;
                  gr.any_promoted = true;
                }
              } else if (R > 1) {
                m.verify_miss_tick[static_cast<size_t>(le)] = m.verify_step;
              }
            }
          }
          const int cap = std::max(1, Rk.stage_slots_per_buf);
          gr.n_off = static_cast<int>(gr.gpu_off_les.size());
          gr.eff_cap = (R <= 2 && gr.n_off > 2) ? std::min(cap, 2) : cap;
        }

        // Phase 2: Submit ONE combined CPU hybrid batch covering ALL ranks using rank 0's replicated d_z_in!
        ParMxfp4CpuGuard mxfp4_guard{mxfp4_cpu_pool.get(), false};
        double diag_zd2h_ms = 0.0;
        if (!cpu_descs.empty()) {
          VX_CK(cudaSetDevice(ranks[0].dev));
          const auto t_zd0 = moe_diag ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          VX_CK(cudaEventSynchronize(ranks[0].z_d2h_done));
          if (moe_diag) {
            diag_zd2h_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_zd0).count();
          }
          ranks[0].z_d2h_pending = false;
          mxfp4_cpu::BatchJob cjob{};
          cjob.experts = cpu_descs.data();
          cjob.n_experts = static_cast<int>(cpu_descs.size());
          cjob.starts = cpu_st.data();
          cjob.cell_row = cpu_row.data();
          cjob.cell_w = cpu_w.data();
          cjob.n_cells = static_cast<int>(cpu_row.size());
          cjob.z_in = ranks[0].h_cpu_z_in;
          cjob.R = R;
          cjob.D_lat = D_lat;
          cjob.clamp_c = clamp_c;
          cjob.z_out = ranks[0].h_cpu_z_out;
          cjob.up_res_topk_pct = pack5j_up_res_pct;
          cjob.dn_skip_tau = pack5j_dn_tau;
          cjob.dn_topk_pct = pack5j_dn_topk_pct;
          cjob.collect_sparsity = pack5j_sparsity_prof;
          cjob.fast_q8_up = mxfp4_cpu_q8_up && (R == 1 || R >= 16);
          mxfp4_cpu_pool->submit(cjob);
          mxfp4_guard.active = true;
        }

        auto enqueue_par_gguf_chunk = [&](int r, int o0, int ob, int buf_idx) -> ParGgufChunk {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          const ParGgufRank& gr = grs[static_cast<size_t>(r)];
          ParGgufChunk sb;
          sb.up.reserve(static_cast<size_t>(ob));
          sb.dn.reserve(static_cast<size_t>(ob));
          sb.starts.reserve(static_cast<size_t>(ob + 1));
          sb.starts.push_back(0);
#if defined(CX_ARCH_PACK_BLACKWELL)
          const bool direct_nm_gpu = m.h_dn_is_nm && (R <= 4) && !cfg.exact_mode && !det_reduce && !cell_reduce_r &&
                                     (m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4));
#else
          const bool direct_nm_gpu = false;
#endif
          sb.dn_is_nm = direct_nm_gpu;
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf_idx], 0));
          const bool need_bounce = (!m.h_pinned && Rk.h_stage_up[buf_idx] != nullptr && Rk.h_stage_down[buf_idx] != nullptr);
          if (need_bounce) {
            VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
          }
          for (int k = 0; k < ob; ++k) {
            const int le = gr.gpu_off_les[static_cast<size_t>(o0 + k)];
            const int victim = gr.gpu_victims[static_cast<size_t>(o0 + k)];
            const size_t ub = m.host_up_bytes_loc(le);
            const size_t db = m.exp_dn_bytes_loc(le);
            st.expert_miss_bytes += static_cast<uint64_t>(ub + db);
            uint8_t* du = (victim >= 0) ? (m.d_up_slab + static_cast<size_t>(victim) * m.up_exp_bytes)
                                        : (Rk.d_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes);
            uint8_t* dd_stage = Rk.d_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
            uint8_t* dd_final = (victim >= 0) ? (m.d_down_slab + static_cast<size_t>(victim) * m.down_exp_bytes)
                                              : (m.h_dn_is_nm ? (Rk.d_stage_down_tr + static_cast<size_t>(k) * m.down_exp_bytes)
                                                              : dd_stage);
            const uint8_t* src_u = m.host_up(le);
            const uint8_t* src_d = m.host_down(le);
            if (need_bounce) {
              uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
              uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
              std::memcpy(hu, src_u, ub);
              std::memcpy(hd, src_d, db);
              src_u = hu;
              src_d = hd;
            }
            VX_CK(cudaMemcpyAsync(du, src_u, ub, cudaMemcpyHostToDevice, Rk.copy_stream));
            if (m.h_dn_is_nm) {
              VX_CK(cudaMemcpyAsync(dd_stage, src_d, db, cudaMemcpyHostToDevice, Rk.copy_stream));
              if (!direct_nm_gpu || victim >= 0) {
                sb.nm_src.push_back(dd_stage);
                sb.nm_dst.push_back(dd_final);
                sb.nm_ff.push_back(m.exp_ff_loc(le, m.exp_ff));
              }
            } else {
              VX_CK(cudaMemcpyAsync(dd_final, src_d, db, cudaMemcpyHostToDevice, Rk.copy_stream));
            }
            sb.up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
            sb.dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(direct_nm_gpu ? dd_stage : dd_final)));
            if (m.is_ragged) sb.eff.push_back(m.exp_ff_loc(le, m.exp_ff));
            const int ge = m.e0 + le;
            const int b = e_off[static_cast<size_t>(ge)];
            const int cnt = e_cnt[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              sb.row.push_back(all_row[static_cast<size_t>(b + i)]);
              sb.w.push_back(all_w[static_cast<size_t>(b + i)]);
            }
            sb.starts.push_back(static_cast<int32_t>(sb.row.size()));
          }
          VX_CK(cudaEventRecord(Rk.copy_done[buf_idx], Rk.copy_stream));
          return sb;
        };

        // Phase 3: Kick off Chunk-0 DMA + VRAM hits across ALL GPUs concurrently!
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          ParGgufRank& gr = grs[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (gr.any_promoted && !gr.use_mxfp4_hyb) {
            VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
          }
          if (gr.n_off > 0) {
            st.expert_misses += static_cast<uint64_t>(gr.n_off);
            gr.cur_sb = enqueue_par_gguf_chunk(r, 0, std::min(gr.eff_cap, gr.n_off), 0);
          }
          if (!gr.res_up.empty()) {
            exec_exp_batch(Rk, m, gr.res_up, gr.res_dn, gr.res_st, gr.res_row, gr.res_w,
                           static_cast<int>(gr.res_up.size()), static_cast<int>(gr.res_row.size()),
                           m.is_ragged ? &gr.res_eff : nullptr, m.ftype_up);
          }
        }

        // Phase 4: Interleave double-buffered miss chunks across ALL GPUs concurrently!
        bool any_left = true;
        while (any_left) {
          any_left = false;
          for (int r = 0; r < W; ++r) {
            ParGgufRank& gr = grs[static_cast<size_t>(r)];
            if (gr.cur_o0 >= gr.n_off) continue;
            any_left = true;
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
            VX_CK(cudaSetDevice(Rk.dev));
            const int next_o0 = gr.cur_o0 + gr.eff_cap;
            ParGgufChunk next_sb;
            if (next_o0 < gr.n_off) {
              next_sb = enqueue_par_gguf_chunk(r, next_o0, std::min(gr.eff_cap, gr.n_off - next_o0), gr.buf_idx ^ 1);
            }
            VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[gr.buf_idx], 0));
            if (m.h_dn_is_nm && !gr.cur_sb.nm_src.empty()) {
#if defined(CX_ARCH_PACK_BLACKWELL)
              if (Rk.cc_major >= 10) {
                for (size_t k = 0; k < gr.cur_sb.nm_src.size(); ++k) {
                  vx::arch::blackwell::bw_m5_mxfp4_transpose_nm(
                      gr.cur_sb.nm_src[k], gr.cur_sb.nm_ff[k], D_lat, gr.cur_sb.nm_dst[k], nullptr, Rk.stream);
                }
              } else
#endif
              {
                kern::launch_m5_mxfp4_transpose_nm_batch(
                    gr.cur_sb.nm_src.data(), gr.cur_sb.nm_dst.data(), gr.cur_sb.nm_ff.data(),
                    D_lat, static_cast<int>(gr.cur_sb.nm_src.size()), Rk.stream);
              }
            }
            exec_exp_batch(Rk, m, gr.cur_sb.up, gr.cur_sb.dn, gr.cur_sb.starts, gr.cur_sb.row, gr.cur_sb.w,
                           static_cast<int>(gr.cur_sb.up.size()), static_cast<int>(gr.cur_sb.row.size()),
                           m.is_ragged ? &gr.cur_sb.eff : nullptr, gr.off_ftype_up, gr.cur_sb.dn_is_nm);
            VX_CK(cudaEventRecord(Rk.stage_free[gr.buf_idx], Rk.stream));
            gr.cur_sb = std::move(next_sb);
            gr.buf_idx ^= 1;
            gr.cur_o0 = next_o0;
          }
        }

        // Phase 5: Wait ONCE for combined CPU hybrid batch & accumulate into rank 0 (Step 4 AllReduce broadcasts sum!)
        int timing_r = 0;
        for (int r = 1; r < W; ++r) {
          if (grs[static_cast<size_t>(r)].rec_t0 &&
              grs[static_cast<size_t>(r)].gpu_off_bytes > grs[static_cast<size_t>(timing_r)].gpu_off_bytes) {
            timing_r = r;
          }
        }
        const int timing_bucket = (R == 1) ? 0 : ((R <= 8) ? 1 : 5);
        if (mxfp4_guard.active) {
          if (grs[static_cast<size_t>(timing_r)].rec_t0) {
            VX_CK(cudaSetDevice(ranks[static_cast<size_t>(timing_r)].dev));
            VX_CK(cudaEventRecord(ranks[static_cast<size_t>(timing_r)].moe_t1, ranks[static_cast<size_t>(timing_r)].stream));
          }
          const double t_cpu_ms = mxfp4_guard.wait();
          if (moe_diag) {
            ++moe_diag_calls;
            moe_diag_zd2h_ms += diag_zd2h_ms;
            moe_diag_cpu_ms += t_cpu_ms;
            moe_diag_n_cpu += static_cast<uint64_t>(cpu_descs.size());
            for (int r = 0; r < W; ++r) {
              moe_diag_n_gpu += static_cast<uint64_t>(grs[static_cast<size_t>(r)].n_off);
              moe_diag_n_res += static_cast<uint64_t>(grs[static_cast<size_t>(r)].res_up.size());
            }
            if ((moe_diag_calls % 360ULL) == 0ULL) {
              std::fprintf(stderr,
                           "[m5-moe-diag] R=%d calls=%llu avg_zd2h=%.3fms avg_cpu=%.3fms (36L=%.2fms) "
                           "avg_res=%.1f avg_cpu_e=%.1f avg_gpu_e=%.1f frac(d1=%.2f,dv=%.2f,d16=%.2f) fp8_ar=%d l2p=%d\n",
                           R, static_cast<unsigned long long>(moe_diag_calls),
                           moe_diag_zd2h_ms / static_cast<double>(moe_diag_calls),
                           moe_diag_cpu_ms / static_cast<double>(moe_diag_calls),
                           36.0 * (moe_diag_cpu_ms / static_cast<double>(moe_diag_calls)),
                           static_cast<double>(moe_diag_n_res) / static_cast<double>(moe_diag_calls),
                           static_cast<double>(moe_diag_n_cpu) / static_cast<double>(moe_diag_calls),
                           static_cast<double>(moe_diag_n_gpu) / static_cast<double>(moe_diag_calls),
                           dec1_cpu_frac, decv_cpu_frac, dec16_cpu_frac, ll8_use_fp8 ? 1 : 0,
                           l2_persist_active ? 1 : 0);
            }
          }
          if (grs[static_cast<size_t>(timing_r)].rec_t0) {
            RankCtx& Rt = ranks[static_cast<size_t>(timing_r)];
            Rt.moe_timing_pending = true;
            Rt.moe_timing_bucket = timing_bucket;
            Rt.moe_timing_cpu_ms = t_cpu_ms;
          }
          RankCtx& R0 = ranks[0];
          VX_CK(cudaSetDevice(R0.dev));
          if (R <= 16 && R0.d_cpu_z_out_mapped != nullptr) {
            kern::launch_m5_add_inplace(R0.d_ar_buf, R0.d_cpu_z_out_mapped, static_cast<int64_t>(R) * D_lat, R0.stream, true);
          } else {
            VX_CK(cudaMemcpyAsync(R0.d_z_norm, R0.h_cpu_z_out, z_out_bytes, cudaMemcpyHostToDevice, R0.stream));
            kern::launch_m5_add_inplace(R0.d_ar_buf, R0.d_z_norm, static_cast<int64_t>(R) * D_lat, R0.stream);
          }
        } else if (grs[static_cast<size_t>(timing_r)].rec_t0 && grs[static_cast<size_t>(timing_r)].n_off > 0) {
          RankCtx& Rt = ranks[static_cast<size_t>(timing_r)];
          VX_CK(cudaSetDevice(Rt.dev));
          VX_CK(cudaEventRecord(Rt.moe_t1, Rt.stream));
          Rt.moe_timing_pending = true;
          Rt.moe_timing_bucket = timing_bucket;
          Rt.moe_timing_cpu_ms = 0.0;
        }
      }
    }

    for (int r = 0; !handled_parallel_lru && r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;

      if (m.is_fitq1) {
        const auto& ff = is_mtp ? *mtp_mf->fitq() : *mf->fitq();
        const bool rank_cpu_hybrid = (rank_cpu_hybrid_arr[static_cast<size_t>(r)] != 0u);
        bool rec_t0 = (rank_t0_rec[static_cast<size_t>(r)] != 0u);

        std::vector<int> act_les;
        act_les.reserve(static_cast<size_t>(std::min(R * K_top, m.E_l)));
        int total_layer_cells = 0;
        for (int le = 0; le < m.E_l; ++le) {
          const int cnt = e_cnt[static_cast<size_t>(m.e0 + le)];
          if (cnt > 0) {
            act_les.push_back(le);
            total_layer_cells += cnt;
          }
        }

        // Shared ascending-le ordered cell collector used by BOTH LRU decode and 0%-residency/fallback paths
        // whenever R <= 8 (or det_reduce within det_cells_cap), guaranteeing bit-exact GPU+CPU parity at 0..99% VRAM!
        struct OrderedCellCollector {
          bool enabled = false;
          int storage_off = 0;
          int host_cell_base = -1;
          std::vector<int32_t> le_cell_base;
          std::vector<int32_t> all_crow_storage;

          OrderedCellCollector(bool en, int E_l, int total_cells) : enabled(en) {
            if (enabled) {
              le_cell_base.assign(static_cast<size_t>(E_l), -1);
              all_crow_storage.reserve(static_cast<size_t>(total_cells));
            }
          }

          float* record_batch(const std::vector<int>& les, const std::vector<int32_t>& st,
                              const std::vector<int32_t>& crow, float* d_cell_base, int D_lat_v) {
            if (!enabled) return nullptr;
            const int base_off = storage_off;
            for (size_t i = 0; i < les.size(); ++i) {
              const int le = les[i];
              const int cnt = st[i + 1] - st[i];
              le_cell_base[static_cast<size_t>(le)] = storage_off;
              for (int k = 0; k < cnt; ++k) {
                all_crow_storage.push_back(crow[static_cast<size_t>(st[i] + k)]);
              }
              storage_off += cnt;
            }
            return d_cell_base + static_cast<size_t>(base_off) * static_cast<size_t>(D_lat_v);
          }
        };

        const bool can_ordered_reduce =
            cell_reduce_r && (total_layer_cells > 0) && (total_layer_cells <= Rk.det_cells_cap);

        auto finalize_ordered_reduce = [&](const OrderedCellCollector& oc) {
          if (!oc.enabled || oc.storage_off <= 0) return;
          std::vector<int32_t> cell_order;
          cell_order.reserve(static_cast<size_t>(oc.storage_off));
          for (int le : act_les) {
            const int base = oc.le_cell_base[static_cast<size_t>(le)];
            if (base < 0) continue;
            const int cnt = e_cnt[static_cast<size_t>(m.e0 + le)];
            for (int i = 0; i < cnt; ++i) cell_order.push_back(base + i);
          }
          const int os = Rk.ordered_meta_slot;
          Rk.ordered_meta_slot = (os + 1) % RankCtx::kOrderedMetaSlots;
          const size_t ord_bytes = static_cast<size_t>(oc.storage_off) * sizeof(int32_t);
          std::memcpy(Rk.h_exp_all_cell_row[os], oc.all_crow_storage.data(), ord_bytes);
          std::memcpy(Rk.h_exp_cell_order[os], cell_order.data(), ord_bytes);
          VX_CK(cudaMemcpyAsync(Rk.d_exp_all_cell_row, Rk.h_exp_all_cell_row[os], ord_bytes,
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_order, Rk.h_exp_cell_order[os], ord_bytes,
                                cudaMemcpyHostToDevice, Rk.stream));
          const float* host_cptr = (oc.host_cell_base >= 0) ? Rk.d_cpu_cell_out_mapped : nullptr;
          const int host_cbase = (oc.host_cell_base >= 0) ? oc.host_cell_base : 0;
          kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_all_cell_row, oc.storage_off, R, D_lat,
                                           Rk.d_ar_buf, Rk.stream, nullptr, Rk.d_exp_cell_order,
                                           host_cptr, host_cbase);
        };

        // Shared RAII CPU AVX2 hybrid batch submission & join helper (identical cell_out/z_out handling across
        // LRU decode, 0%-residency fallback, and prefill; guard declared LAST so wait() runs before vector free!).
        struct CpuJobGuard {
          fitq1_cpu::Fitq1CpuPool* pool = nullptr;
          bool active = false;
          double wait() {
            if (!active || !pool) return 0.0;
            active = false;
            return pool->wait();
          }
          ~CpuJobGuard() {
            if (active && pool) (void)pool->wait();
          }
        };
        struct CpuHybridBatch {
          std::vector<int> les;
          std::vector<fitq1_cpu::HostExpertDesc> descs;
          std::vector<int32_t> st;
          std::vector<int32_t> row;
          std::vector<float> w;
          CpuJobGuard guard;
          explicit CpuHybridBatch(fitq1_cpu::Fitq1CpuPool* p) : guard{p, false} {}
        };

        auto submit_cpu_batch = [&](CpuHybridBatch& cb, std::vector<int>&& cpu_les_in, bool use_cell_out) {
          if (cpu_les_in.empty()) return;
          cb.les = std::move(cpu_les_in);
          cb.descs.reserve(cb.les.size());
          cb.st.reserve(cb.les.size() + 1);
          cb.st.push_back(0);
          for (int le : cb.les) {
            cb.descs.push_back(make_fitq1_host_exp_desc(ff, m, le));
            const int ge = m.e0 + le;
            const int b = e_off[static_cast<size_t>(ge)];
            const int cnt = e_cnt[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              cb.row.push_back(all_row[static_cast<size_t>(b + i)]);
              cb.w.push_back(all_w[static_cast<size_t>(b + i)]);
            }
            cb.st.push_back(static_cast<int32_t>(cb.row.size()));
          }
          st.expert_misses += static_cast<uint64_t>(cb.les.size());
          if (rank_z_mapped[static_cast<size_t>(r)] != 0u) {
            wait_mapped_flag(Rk.h_z_flag, rank_z_seq[static_cast<size_t>(r)], Rk.stream);
          } else {
            VX_CK(cudaEventSynchronize(Rk.z_d2h_done));
            Rk.z_d2h_pending = false;
          }
          fitq1_cpu::BatchJob cjob{};
          cjob.experts = cb.descs.data();
          cjob.n_experts = static_cast<int>(cb.descs.size());
          cjob.starts = cb.st.data();
          cjob.cell_row = cb.row.data();
          cjob.cell_w = cb.w.data();
          cjob.n_cells = static_cast<int>(cb.row.size());
          cjob.z_i8 = Rk.h_cpu_z_i8;
          cjob.z_scale = Rk.h_cpu_z_scale;
          cjob.z_sum = Rk.h_cpu_z_sum;
          cjob.R = R;
          cjob.D_lat = D_lat;
          cjob.exp_ff = m.exp_ff;
          cjob.clamp_c = clamp_c;
          if (use_cell_out) {
            cjob.z_out = nullptr;
            cjob.cell_out = Rk.h_cpu_cell_out;
          } else {
            cjob.z_out = Rk.h_cpu_z_out;
            cjob.cell_out = nullptr;
          }
          cpu_pool->submit(cjob);
          cb.guard.active = true;
        };

        auto join_cpu_batch = [&](CpuHybridBatch& cb, OrderedCellCollector& oc, int timing_bucket,
                                  bool gpu_had_misses) {
          if (cb.guard.active) {
            if (rec_t0) VX_CK(cudaEventRecord(Rk.moe_t1, Rk.stream));
            flush_wddm_stream(Rk.copy_stream);
            flush_wddm_stream(Rk.stream);
            const double t_cpu_ms = cb.guard.wait();
            if (rec_t0) {
              Rk.moe_timing_pending = true;
              Rk.moe_timing_bucket = timing_bucket;
              Rk.moe_timing_cpu_ms = t_cpu_ms;
            }
            if (oc.enabled) {
              if (Rk.d_cpu_cell_out_mapped != nullptr) {
                oc.host_cell_base = oc.storage_off;
                (void)oc.record_batch(cb.les, cb.st, cb.row, Rk.d_exp_cell_out, D_lat);
              } else {
                float* dst_p = oc.record_batch(cb.les, cb.st, cb.row, Rk.d_exp_cell_out, D_lat);
                const size_t cpu_cell_bytes = cb.row.size() * static_cast<size_t>(D_lat) * sizeof(float);
                VX_CK(cudaMemcpyAsync(dst_p, Rk.h_cpu_cell_out, cpu_cell_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                VX_CK(cudaEventRecord(Rk.cpu_z_h2d_done, Rk.copy_stream));
                VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.cpu_z_h2d_done, 0));
              }
            } else if (R <= kMaxVerifyChain && Rk.d_cpu_z_out_mapped != nullptr) {
              kern::launch_m5_add_inplace(Rk.d_ar_buf, Rk.d_cpu_z_out_mapped, static_cast<int64_t>(R) * D_lat, Rk.stream, true);
            } else {
              VX_CK(cudaMemcpyAsync(Rk.d_z_norm, Rk.h_cpu_z_out, z_out_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              VX_CK(cudaEventRecord(Rk.cpu_z_h2d_done, Rk.copy_stream));
              VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.cpu_z_h2d_done, 0));
              kern::launch_m5_add_inplace(Rk.d_ar_buf, Rk.d_z_norm, static_cast<int64_t>(R) * D_lat, Rk.stream);
            }
          } else if (rec_t0 && gpu_had_misses) {
            VX_CK(cudaEventRecord(Rk.moe_t1, Rk.stream));
            Rk.moe_timing_pending = true;
            Rk.moe_timing_bucket = timing_bucket;
            Rk.moe_timing_cpu_ms = 0.0;
          }
        };

        // Fast Decode/Verify Zero-Copy Dynamic LRU VRAM Promotion Path (R <= kMaxVerifyChain):
        // - R == 1 (AR decode): promotes misses into evicted cold VRAM slots.
        // - R > 1 (speculative verify, including long Suffix Decoding chains up to 12): 2-hit admission filter
        //   (promote if row 0, cnt >= 2, or seen again within 4 verify steps); 1-off draft misses stream through d_stage!
        // - Hybrid GPU+CPU AVX2 mode (rank_cpu_hybrid): splits misses via adaptive dec_cpu_frac; hottest misses
        //   promote/stream on GPU while CPU AVX2 workers execute the remaining misses directly from host RAM!
        // - Deterministic mode (det_reduce): pure GPU strict ascending-le ordered reduction -> bit_diffs=0!
        if (R <= kMaxVerifyChain && m.lru_enabled) {
          std::vector<uint8_t> pinned;
          std::vector<int> hit_les, miss_les, promote_les, stage_les;
          plan_lru_decode_misses(m, R, act_les, e_cnt, e_off, all_row,
                                 pinned, hit_les, miss_les, promote_les, stage_les);

          const int cap = std::max(1, Rk.stage_slots_per_buf);

          // Fast overlapped streaming pipeline with BIT-EXACT ascending-le ordered reduction (and optional CPU hybrid)!
          if (!det_reduce || can_ordered_reduce) {
            OrderedCellCollector ordered(can_ordered_reduce, m.E_l, total_layer_cells);
            // Optional GPU+CPU miss split for decode/verify: hottest misses promote/stream on GPU while
            // CPU AVX2 workers execute the remaining misses concurrently directly from host RAM!
            std::vector<int> cpu_les;
            const bool gpu_direct_small = (m.n_res * 5 >= m.E_l * 4) && (static_cast<int>(miss_les.size()) <= 4);
            if (gpu_direct_small) {
              rec_t0 = false;
            } else if (rank_cpu_hybrid && !miss_les.empty()) {
              struct PrioMiss {
                int le;
                bool want_promote;
                int cnt;
                bool is_pinned;
                bool has_row0;
              };
              std::vector<PrioMiss> pm;
              pm.reserve(promote_les.size() + stage_les.size());
              for (int le : promote_les) {
                const int ge = m.e0 + le;
                pm.push_back({le, true, e_cnt[static_cast<size_t>(ge)], m.host_up(le) != nullptr,
                              all_row[static_cast<size_t>(e_off[static_cast<size_t>(ge)])] == 0});
              }
              for (int le : stage_les) {
                const int ge = m.e0 + le;
                pm.push_back({le, false, e_cnt[static_cast<size_t>(ge)], m.host_up(le) != nullptr,
                              all_row[static_cast<size_t>(e_off[static_cast<size_t>(ge)])] == 0});
              }
              std::stable_sort(pm.begin(), pm.end(), [](const PrioMiss& a, const PrioMiss& b) {
                if (a.want_promote != b.want_promote) return a.want_promote > b.want_promote;
                if (a.cnt != b.cnt) return a.cnt > b.cnt;
                if (a.is_pinned != b.is_pinned) return a.is_pinned > b.is_pinned;
                return a.has_row0 > b.has_row0;
              });
              const double split_f = (R == 1) ? dec1_cpu_frac : decv_cpu_frac;
              const int n_tot = static_cast<int>(pm.size());
              const int n_cpu = std::clamp(static_cast<int>(std::llround(static_cast<double>(n_tot) * split_f)),
                                           0, n_tot);
              const int n_gpu = n_tot - n_cpu;
              promote_les.clear();
              stage_les.clear();
              for (int i = 0; i < n_gpu; ++i) {
                if (pm[static_cast<size_t>(i)].want_promote) promote_les.push_back(pm[static_cast<size_t>(i)].le);
                else stage_les.push_back(pm[static_cast<size_t>(i)].le);
              }
              cpu_les.reserve(static_cast<size_t>(n_cpu));
              for (int i = n_gpu; i < n_tot; ++i) cpu_les.push_back(pm[static_cast<size_t>(i)].le);
            }

            // Launch CPU AVX2 hybrid workers IMMEDIATELY once z_i8 D2H completes (CPU handles ~80% of misses on critical path!).
            CpuHybridBatch cpu_batch(cpu_pool.get());
            submit_cpu_batch(cpu_batch, std::move(cpu_les), ordered.enabled);

            struct MissJob {
              int le;
              int victim;  // >= 0 -> promote into d_up/down_slab[victim]; < 0 -> stream via d_stage[buf]
            };
            std::vector<MissJob> miss_jobs;
            miss_jobs.reserve(promote_les.size() + stage_les.size());
            for (int le : promote_les) {
              int victim = -1;
              uint64_t best_t = std::numeric_limits<uint64_t>::max();
              for (int s = 0; s < m.n_res; ++s) {
                if (!pinned[static_cast<size_t>(s)] && m.slot_lru[static_cast<size_t>(s)] < best_t) {
                  best_t = m.slot_lru[static_cast<size_t>(s)];
                  victim = s;
                }
              }
              if (victim < 0) fail("mistral5 fitq1: LRU cache internal error (no unpinned victim slot)");
              const int32_t old_le = m.exp_of_slot[static_cast<size_t>(victim)];
              if (old_le >= 0) m.slot_of_exp[static_cast<size_t>(old_le)] = -1;
              m.exp_of_slot[static_cast<size_t>(victim)] = le;
              m.slot_of_exp[static_cast<size_t>(le)] = victim;
              m.slot_lru[static_cast<size_t>(victim)] = ++m.lru_clock;
              pinned[static_cast<size_t>(victim)] = 1u;
              miss_jobs.push_back({le, victim});
            }
            for (int le : stage_les) {
              miss_jobs.push_back({le, -1});
            }

            const int n_miss = static_cast<int>(miss_jobs.size());
            const int chunk_sz = std::min(cap, 4);
            st.expert_misses += static_cast<uint64_t>(n_miss);

            struct ChunkBatch {
              std::vector<fitq1::Fitq1ExpertDesc> up;
              std::vector<fitq1::Fitq1ExpertDesc> dn;
              std::vector<int32_t> st;
              std::vector<int32_t> crow;
              std::vector<float> cw;
              std::vector<int> les;
              bool uses_d_stage = false;
            };

            auto enqueue_miss_chunk = [&](int c0, int c1, int buf) -> ChunkBatch {
              ChunkBatch cb;
              const int cnt_j = c1 - c0;
              cb.up.reserve(static_cast<size_t>(cnt_j));
              cb.dn.reserve(static_cast<size_t>(cnt_j));
              cb.les.reserve(static_cast<size_t>(cnt_j));
              cb.st.reserve(static_cast<size_t>(cnt_j + 1));
              cb.st.push_back(0);
              for (int j = c0; j < c1; ++j) {
                if (miss_jobs[static_cast<size_t>(j)].victim < 0) {
                  cb.uses_d_stage = true;
                  break;
                }
              }
              if (cb.uses_d_stage) {
                VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf], 0));
              }
              bool synced_bounce = false;
              int stage_k = 0;
              int bounce_k = 0;
              for (int j = c0; j < c1; ++j) {
                const MissJob& mj = miss_jobs[static_cast<size_t>(j)];
                const size_t ule = static_cast<size_t>(mj.le);
                const auto& mu = m.fitq1_up_meta[ule];
                const auto& md = m.fitq1_dn_meta[ule];
                st.expert_miss_bytes += static_cast<uint64_t>(mu.blob_bytes + md.blob_bytes);
                uint8_t* du = (mj.victim >= 0)
                                  ? (m.d_up_slab + static_cast<size_t>(mj.victim) * m.up_exp_bytes)
                                  : (Rk.d_stage_up[buf] + static_cast<size_t>(stage_k) * m.up_exp_bytes);
                uint8_t* dd = (mj.victim >= 0)
                                  ? (m.d_down_slab + static_cast<size_t>(mj.victim) * m.down_exp_bytes)
                                  : (Rk.d_stage_down[buf] + static_cast<size_t>(stage_k) * m.down_exp_bytes);
                if (mj.victim < 0) ++stage_k;

                const uint8_t* hu_src = m.host_up(mj.le);
                const uint8_t* hd_src = m.host_down(mj.le);
                if (hu_src && hd_src) {
                  VX_CK(cudaMemcpyAsync(du, hu_src, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                  VX_CK(cudaMemcpyAsync(dd, hd_src, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                } else {
                  if (!synced_bounce) {
                    VX_CK(cudaEventSynchronize(Rk.copy_done[buf]));
                    synced_bounce = true;
                  }
                  uint8_t* hu = Rk.h_stage_up[buf] + static_cast<size_t>(bounce_k) * m.up_exp_bytes;
                  uint8_t* hd = Rk.h_stage_down[buf] + static_cast<size_t>(bounce_k) * m.down_exp_bytes;
                  pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, mu, hu);
                  pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], md, hd);
                  VX_CK(cudaMemcpyAsync(du, hu, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                  VX_CK(cudaMemcpyAsync(dd, hd, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                  ++bounce_k;
                }

                cb.up.push_back(make_fitq1_exp_desc(mu, du, m.fitq1_up_sign_in));
                cb.dn.push_back(make_fitq1_exp_desc(md, dd, nullptr));
                cb.les.push_back(mj.le);
                const int ge = m.e0 + mj.le;
                const int b = e_off[static_cast<size_t>(ge)];
                const int cnt = e_cnt[static_cast<size_t>(ge)];
                for (int i = 0; i < cnt; ++i) {
                  cb.crow.push_back(all_row[static_cast<size_t>(b + i)]);
                  cb.cw.push_back(all_w[static_cast<size_t>(b + i)]);
                }
                cb.st.push_back(static_cast<int32_t>(cb.crow.size()));
              }
              VX_CK(cudaEventRecord(Rk.copy_done[buf], Rk.copy_stream));
              return cb;
            };

            // 1. Kick off Chunk 0 DMA on copy_stream IMMEDIATELY (overlaps with GDP/MQA + shared expert + hit_les compute!)
            if (!promote_les.empty()) {
              if (r == 0 && router_mapped) {
                // Prior reads on R0.stream already completed before h_router_flag was observed!
              } else if (sc_prelaunched) {
                VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
              } else {
                VX_CK(cudaEventRecord(Rk.lru_compute_done, Rk.stream));
                VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.lru_compute_done, 0));
              }
            }
            ChunkBatch cur_cb;
            if (n_miss > 0) {
              cur_cb = enqueue_miss_chunk(0, std::min(chunk_sz, n_miss), 0);
            }

            // 2. Execute ALL resident hits immediately on Rk.stream with ZERO wait on copy_stream!
            if (!hit_les.empty()) {
              std::vector<fitq1::Fitq1ExpertDesc> h_up, h_dn;
              std::vector<int32_t> h_st{0}, h_r;
              std::vector<float> h_wt;
              h_up.reserve(hit_les.size());
              h_dn.reserve(hit_les.size());
              for (int le : hit_les) {
                const size_t ule = static_cast<size_t>(le);
                h_up.push_back(make_fitq1_exp_desc(m.fitq1_up_meta[ule], m.dev_up(le), m.fitq1_up_sign_in));
                h_dn.push_back(make_fitq1_exp_desc(m.fitq1_dn_meta[ule], m.dev_down(le), nullptr));
                const int ge = m.e0 + le;
                const int b = e_off[static_cast<size_t>(ge)];
                const int cnt = e_cnt[static_cast<size_t>(ge)];
                for (int i = 0; i < cnt; ++i) {
                  h_r.push_back(all_row[static_cast<size_t>(b + i)]);
                  h_wt.push_back(all_w[static_cast<size_t>(b + i)]);
                }
                h_st.push_back(static_cast<int32_t>(h_r.size()));
              }
              float* dst_p = ordered.record_batch(hit_les, h_st, h_r, Rk.d_exp_cell_out, D_lat);
              exec_fitq1_exp_batch(Rk, m, h_up, h_dn, h_st, h_r, h_wt,
                                   static_cast<int>(h_up.size()), static_cast<int>(h_r.size()), dst_p);
            }

            // 3. Double-buffered miss pipeline: pre-enqueue next chunk DMA while executing current chunk on Rk.stream!
            int buf = 0;
            for (int c0 = 0; c0 < n_miss; c0 += chunk_sz) {
              const int next_c0 = c0 + chunk_sz;
              ChunkBatch next_cb;
              if (next_c0 < n_miss) {
                next_cb = enqueue_miss_chunk(next_c0, std::min(next_c0 + chunk_sz, n_miss), buf ^ 1);
              }
              VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[buf], 0));
              float* dst_p = ordered.record_batch(cur_cb.les, cur_cb.st, cur_cb.crow, Rk.d_exp_cell_out, D_lat);
              exec_fitq1_exp_batch(Rk, m, cur_cb.up, cur_cb.dn, cur_cb.st, cur_cb.crow, cur_cb.cw,
                                   static_cast<int>(cur_cb.up.size()), static_cast<int>(cur_cb.crow.size()), dst_p);
              if (cur_cb.uses_d_stage) {
                VX_CK(cudaEventRecord(Rk.stage_free[buf], Rk.stream));
              }
              cur_cb = std::move(next_cb);
              buf ^= 1;
            }

            // 4. Join CPU AVX2 workers and perform SINGLE bit-exact ascending-le reduction over ALL GPU + CPU cells!
            join_cpu_batch(cpu_batch, ordered, (R == 1) ? 0 : 1, n_miss > 0);
            finalize_ordered_reduce(ordered);
            continue;
          }

          const bool single_batch = (static_cast<int>(stage_les.size()) <= cap);
          const bool need_dma = !promote_les.empty() || (single_batch && !stage_les.empty());

          std::vector<int> stage_slot;
          if (single_batch && !stage_les.empty()) {
            stage_slot.assign(static_cast<size_t>(m.E_l), -1);
          }

          if (need_dma) {
            st.expert_misses += static_cast<uint64_t>(promote_les.size() + (single_batch ? stage_les.size() : 0u));
            VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[0], 0));
            if (!promote_les.empty()) {
              if (r == 0 && router_mapped) {
                // Prior reads on R0.stream already completed before h_router_flag was observed!
              } else if (sc_prelaunched) {
                VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
              } else {
                VX_CK(cudaEventRecord(Rk.lru_compute_done, Rk.stream));
                VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.lru_compute_done, 0));
              }
            }
            int bounce_buf = 0;
            int bounce_used = 0;
            bool synced_buf[2] = {false, false};
            auto dma_fitq1_expert = [&](int le, uint8_t* du, uint8_t* dd) {
              const size_t ule = static_cast<size_t>(le);
              const auto& mu = m.fitq1_up_meta[ule];
              const auto& md = m.fitq1_dn_meta[ule];
              st.expert_miss_bytes += static_cast<uint64_t>(mu.blob_bytes + md.blob_bytes);
              const uint8_t* hu_src = m.host_up(le);
              const uint8_t* hd_src = m.host_down(le);
              if (hu_src && hd_src) {
                VX_CK(cudaMemcpyAsync(du, hu_src, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                VX_CK(cudaMemcpyAsync(dd, hd_src, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              } else {
                if (!synced_buf[bounce_buf]) {
                  VX_CK(cudaEventSynchronize(Rk.copy_done[bounce_buf]));
                  synced_buf[bounce_buf] = true;
                }
                uint8_t* hu = Rk.h_stage_up[bounce_buf] + static_cast<size_t>(bounce_used) * m.up_exp_bytes;
                uint8_t* hd = Rk.h_stage_down[bounce_buf] + static_cast<size_t>(bounce_used) * m.down_exp_bytes;
                pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, mu, hu);
                pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], md, hd);
                VX_CK(cudaMemcpyAsync(du, hu, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                VX_CK(cudaMemcpyAsync(dd, hd, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                ++bounce_used;
                if (bounce_used == cap) {
                  VX_CK(cudaEventRecord(Rk.copy_done[bounce_buf], Rk.copy_stream));
                  bounce_buf ^= 1;
                  bounce_used = 0;
                  synced_buf[bounce_buf] = false;
                }
              }
            };

            for (int le : promote_les) {
              // Pick least-recently-used unpinned VRAM slot
              int victim = -1;
              uint64_t best_t = std::numeric_limits<uint64_t>::max();
              for (int s = 0; s < m.n_res; ++s) {
                if (!pinned[static_cast<size_t>(s)] && m.slot_lru[static_cast<size_t>(s)] < best_t) {
                  best_t = m.slot_lru[static_cast<size_t>(s)];
                  victim = s;
                }
              }
              if (victim < 0) fail("mistral5 fitq1: LRU cache internal error (no unpinned victim slot)");
              const int32_t old_le = m.exp_of_slot[static_cast<size_t>(victim)];
              if (old_le >= 0) m.slot_of_exp[static_cast<size_t>(old_le)] = -1;
              m.exp_of_slot[static_cast<size_t>(victim)] = le;
              m.slot_of_exp[static_cast<size_t>(le)] = victim;
              m.slot_lru[static_cast<size_t>(victim)] = ++m.lru_clock;
              pinned[static_cast<size_t>(victim)] = 1u;
              uint8_t* du = m.d_up_slab + static_cast<size_t>(victim) * m.up_exp_bytes;
              uint8_t* dd = m.d_down_slab + static_cast<size_t>(victim) * m.down_exp_bytes;
              dma_fitq1_expert(le, du, dd);
            }

            if (single_batch) {
              for (size_t k = 0; k < stage_les.size(); ++k) {
                const int le = stage_les[k];
                stage_slot[static_cast<size_t>(le)] = static_cast<int>(k);
                uint8_t* du = Rk.d_stage_up[0] + k * m.up_exp_bytes;
                uint8_t* dd = Rk.d_stage_down[0] + k * m.down_exp_bytes;
                dma_fitq1_expert(le, du, dd);
              }
            }

            VX_CK(cudaEventRecord(Rk.copy_done[bounce_buf], Rk.copy_stream));
            VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[bounce_buf], 0));
          }

          if (single_batch) {
            if (!act_les.empty()) {
              std::vector<fitq1::Fitq1ExpertDesc> all_up, all_dn;
              std::vector<int32_t> all_st{0}, all_r;
              std::vector<float> all_wt;
              all_up.reserve(act_les.size());
              all_dn.reserve(act_les.size());
              for (int le : act_les) {
                const size_t ule = static_cast<size_t>(le);
                const uint8_t* du = m.dev_up(le);
                const uint8_t* dd = m.dev_down(le);
                if (!du) {
                  const int sk = stage_slot[ule];
                  du = Rk.d_stage_up[0] + static_cast<size_t>(sk) * m.up_exp_bytes;
                  dd = Rk.d_stage_down[0] + static_cast<size_t>(sk) * m.down_exp_bytes;
                }
                all_up.push_back(make_fitq1_exp_desc(m.fitq1_up_meta[ule], du, m.fitq1_up_sign_in));
                all_dn.push_back(make_fitq1_exp_desc(m.fitq1_dn_meta[ule], dd, nullptr));
                const int ge = m.e0 + le;
                const int b = e_off[static_cast<size_t>(ge)];
                const int cnt = e_cnt[static_cast<size_t>(ge)];
                for (int i = 0; i < cnt; ++i) {
                  all_r.push_back(all_row[static_cast<size_t>(b + i)]);
                  all_wt.push_back(all_w[static_cast<size_t>(b + i)]);
                }
                all_st.push_back(static_cast<int32_t>(all_r.size()));
              }
              exec_fitq1_exp_batch(Rk, m, all_up, all_dn, all_st, all_r, all_wt,
                                   static_cast<int>(all_up.size()), static_cast<int>(all_r.size()));
              VX_CK(cudaEventRecord(Rk.stage_free[0], Rk.stream));
            }
            continue;
          }
        }

        // Deterministic Prefill Path when LRU scattered resident slots (strict ascending-le order -> bit_diffs=0!)
        if (det_reduce && m.lru_enabled) {
          const int cap = std::max(1, Rk.stage_slots_per_buf);
          int buf_idx = 0;
          size_t idx = 0;
          while (idx < act_les.size()) {
            std::vector<fitq1::Fitq1ExpertDesc> ch_up, ch_dn;
            std::vector<int32_t> ch_st{0}, ch_row;
            std::vector<float> ch_w;
            int staged = 0;
            bool waited_stage = false;
            bool synced_bounce = false;
            while (idx < act_les.size()) {
              const int le = act_les[idx];
              const size_t ule = static_cast<size_t>(le);
              const uint8_t* du = m.dev_up(le);
              const uint8_t* dd = m.dev_down(le);
              if (!du) {
                if (staged >= cap) break;
                if (!waited_stage) {
                  VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf_idx], 0));
                  waited_stage = true;
                }
                const auto& mu = m.fitq1_up_meta[ule];
                const auto& md = m.fitq1_dn_meta[ule];
                st.expert_misses += 1;
                st.expert_miss_bytes += static_cast<uint64_t>(mu.blob_bytes + md.blob_bytes);
                uint8_t* dst_u = Rk.d_stage_up[buf_idx] + static_cast<size_t>(staged) * m.up_exp_bytes;
                uint8_t* dst_d = Rk.d_stage_down[buf_idx] + static_cast<size_t>(staged) * m.down_exp_bytes;
                const uint8_t* hu_src = m.host_up(le);
                const uint8_t* hd_src = m.host_down(le);
                if (hu_src && hd_src) {
                  VX_CK(cudaMemcpyAsync(dst_u, hu_src, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                  VX_CK(cudaMemcpyAsync(dst_d, hd_src, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                } else {
                  if (!synced_bounce) {
                    VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
                    synced_bounce = true;
                  }
                  uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(staged) * m.up_exp_bytes;
                  uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(staged) * m.down_exp_bytes;
                  pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, mu, hu);
                  pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], md, hd);
                  VX_CK(cudaMemcpyAsync(dst_u, hu, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                  VX_CK(cudaMemcpyAsync(dst_d, hd, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                }
                du = dst_u;
                dd = dst_d;
                ++staged;
              }
              ch_up.push_back(make_fitq1_exp_desc(m.fitq1_up_meta[ule], du, m.fitq1_up_sign_in));
              ch_dn.push_back(make_fitq1_exp_desc(m.fitq1_dn_meta[ule], dd, nullptr));
              const int ge = m.e0 + le;
              const int b = e_off[static_cast<size_t>(ge)];
              const int cnt = e_cnt[static_cast<size_t>(ge)];
              for (int i = 0; i < cnt; ++i) {
                ch_row.push_back(all_row[static_cast<size_t>(b + i)]);
                ch_w.push_back(all_w[static_cast<size_t>(b + i)]);
              }
              ch_st.push_back(static_cast<int32_t>(ch_row.size()));
              ++idx;
            }
            if (staged > 0) {
              VX_CK(cudaEventRecord(Rk.copy_done[buf_idx], Rk.copy_stream));
              VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[buf_idx], 0));
            }
            exec_fitq1_exp_batch(Rk, m, ch_up, ch_dn, ch_st, ch_row, ch_w,
                                 static_cast<int>(ch_up.size()), static_cast<int>(ch_row.size()));
            if (staged > 0) {
              VX_CK(cudaEventRecord(Rk.stage_free[buf_idx], Rk.stream));
              buf_idx ^= 1;
            }
          }
          VX_CK(cudaEventRecord(Rk.stage_free[0], Rk.stream));
          continue;
        }

        // Fast Non-Polluting Prefill / Fallback Path (also handles 0%-residency full-offload decode with bit-exact
        // ascending-le ordered reduction via OrderedCellCollector + CpuHybridBatch!).
        OrderedCellCollector ordered(can_ordered_reduce, m.E_l, total_layer_cells);
        std::vector<fitq1::Fitq1ExpertDesc> res_up, res_dn;
        std::vector<int32_t> res_st{0}, res_row;
        std::vector<float> res_w;
        std::vector<int> res_les;
        std::vector<int> off_les;

        for (int le : act_les) {
          const int ge = m.e0 + le;
          const int cnt = e_cnt[static_cast<size_t>(ge)];
          if (const uint8_t* du = m.dev_up(le)) {
            const size_t ule = static_cast<size_t>(le);
            res_up.push_back(make_fitq1_exp_desc(m.fitq1_up_meta[ule], du, m.fitq1_up_sign_in));
            res_dn.push_back(make_fitq1_exp_desc(m.fitq1_dn_meta[ule], m.dev_down(le), nullptr));
            res_les.push_back(le);
            const int b = e_off[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              res_row.push_back(all_row[static_cast<size_t>(b + i)]);
              res_w.push_back(all_w[static_cast<size_t>(b + i)]);
            }
            res_st.push_back(static_cast<int32_t>(res_row.size()));
          } else {
            off_les.push_back(le);
          }
        }

        std::vector<int> gpu_off_les;
        std::vector<int> cpu_off_les;
        if (rank_cpu_hybrid && !off_les.empty()) {
          // Pinned-affinity cost routing: GPU prefers heavy + zero-copy pinned experts (zero mmap bounce stall),
          // while CPU reads unpinned mmap directly with zero bounce copy and runs LPT descending by token count!
          std::stable_sort(off_les.begin(), off_les.end(), [&](int a, int b) {
            const int ca = e_cnt[static_cast<size_t>(m.e0 + a)];
            const int cb = e_cnt[static_cast<size_t>(m.e0 + b)];
            const int sa = ca * (m.host_up(a) != nullptr ? 2 : 1);
            const int sb = cb * (m.host_up(b) != nullptr ? 2 : 1);
            if (sa != sb) return sa > sb;
            return ca > cb;
          });
          const double split_f = (R > 8) ? pf_cpu_frac : ((R == 1) ? dec1_cpu_frac : decv_cpu_frac);
          const int n_tot = static_cast<int>(off_les.size());
          const int n_cpu = std::clamp(static_cast<int>(std::llround(static_cast<double>(n_tot) * split_f)), 0, n_tot);
          const int n_gpu = n_tot - n_cpu;
          gpu_off_les.assign(off_les.begin(), off_les.begin() + n_gpu);
          cpu_off_les.assign(off_les.begin() + n_gpu, off_les.end());
          std::stable_sort(cpu_off_les.begin(), cpu_off_les.end(), [&](int a, int b) {
            return e_cnt[static_cast<size_t>(m.e0 + a)] > e_cnt[static_cast<size_t>(m.e0 + b)];
          });
        } else {
          gpu_off_les = std::move(off_les);
        }

        // Zero-Extra-DMA Prompt-Seeded VRAM LRU (regular prefill R > kMaxVerifyChain, non-det):
        // Redirects up to seed_cap hottest GPU-streamed prompt experts directly into cold VRAM slots during the sweep!
        std::vector<int> gpu_off_victim;
        bool has_seed_promotes = false;
        if (m.lru_enabled && !det_reduce && R > kMaxVerifyChain) {
          plan_prefill_lru_seed(m, R, res_les, gpu_off_les, e_cnt, gpu_off_victim, has_seed_promotes);
        }

        // 1. Submit CPU offloaded experts IMMEDIATELY (overlaps with Shared Expert + resident hits + GPU offloaded!)
        CpuHybridBatch cpu_batch(cpu_pool.get());
        submit_cpu_batch(cpu_batch, std::move(cpu_off_les), ordered.enabled);

        struct PfStageBatch {
          std::vector<fitq1::Fitq1ExpertDesc> up, dn;
          std::vector<int32_t> st, crow;
          std::vector<float> cw;
          std::vector<int> les;
          bool uses_d_stage = false;
        };
        const int cap = std::max(1, Rk.stage_slots_per_buf);
        const int n_off = static_cast<int>(gpu_off_les.size());
        const int eff_cap = (R <= 2 && n_off > 2) ? std::min(cap, 2) : cap;
        auto enqueue_pf_chunk = [&](int o0, int ob, int buf_idx) -> PfStageBatch {
          PfStageBatch sb;
          sb.up.reserve(static_cast<size_t>(ob));
          sb.dn.reserve(static_cast<size_t>(ob));
          sb.les.reserve(static_cast<size_t>(ob));
          sb.st.reserve(static_cast<size_t>(ob + 1));
          sb.st.push_back(0);
          for (int k = 0; k < ob; ++k) {
            const size_t gi = static_cast<size_t>(o0 + k);
            if (gi >= gpu_off_victim.size() || gpu_off_victim[gi] < 0) {
              sb.uses_d_stage = true;
              break;
            }
          }
          if (sb.uses_d_stage) {
            VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf_idx], 0));
          }
          bool synced_bounce = false;
          std::vector<int> unp_ks;
          uint64_t unp_bytes = 0;
          for (int k = 0; k < ob; ++k) {
            const int le = gpu_off_les[static_cast<size_t>(o0 + k)];
            if (!m.host_up(le) || !m.host_down(le)) {
              const size_t ule = static_cast<size_t>(le);
              unp_ks.push_back(k);
              unp_bytes += static_cast<uint64_t>(m.fitq1_up_meta[ule].blob_bytes + m.fitq1_dn_meta[ule].blob_bytes);
            }
          }
          const bool par_pack = (unp_ks.size() >= 2 && unp_bytes >= (4ULL << 20));
          if (par_pack) {
            VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
            synced_bounce = true;
            const int n_unp = static_cast<int>(unp_ks.size());
            const int pack_nt = std::min(4, n_unp);
            run_parallel_range(pack_nt, 0, n_unp, [&](int a, int b) {
              for (int idx = a; idx < b; ++idx) {
                const int k = unp_ks[static_cast<size_t>(idx)];
                const int le = gpu_off_les[static_cast<size_t>(o0 + k)];
                const size_t ule = static_cast<size_t>(le);
                uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
                uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
                pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, m.fitq1_up_meta[ule], hu);
                pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], m.fitq1_dn_meta[ule], hd);
              }
            });
          }
          int stage_k = 0;
          for (int k = 0; k < ob; ++k) {
            const size_t gi = static_cast<size_t>(o0 + k);
            const int le = gpu_off_les[gi];
            const int victim = (gi < gpu_off_victim.size()) ? gpu_off_victim[gi] : -1;
            const size_t ule = static_cast<size_t>(le);
            const auto& mu = m.fitq1_up_meta[ule];
            const auto& md = m.fitq1_dn_meta[ule];
            st.expert_miss_bytes += static_cast<uint64_t>(mu.blob_bytes + md.blob_bytes);
            uint8_t* du = (victim >= 0)
                              ? (m.d_up_slab + static_cast<size_t>(victim) * m.up_exp_bytes)
                              : (Rk.d_stage_up[buf_idx] + static_cast<size_t>(stage_k) * m.up_exp_bytes);
            uint8_t* dd = (victim >= 0)
                              ? (m.d_down_slab + static_cast<size_t>(victim) * m.down_exp_bytes)
                              : (Rk.d_stage_down[buf_idx] + static_cast<size_t>(stage_k) * m.down_exp_bytes);
            if (victim < 0) ++stage_k;
            const uint8_t* hu_src = m.host_up(le);
            const uint8_t* hd_src = m.host_down(le);
            if (hu_src && hd_src) {
              VX_CK(cudaMemcpyAsync(du, hu_src, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              VX_CK(cudaMemcpyAsync(dd, hd_src, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
            } else {
              uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
              uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
              if (!par_pack) {
                if (!synced_bounce) {
                  VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
                  synced_bounce = true;
                }
                pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, mu, hu);
                pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], md, hd);
              }
              VX_CK(cudaMemcpyAsync(du, hu, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              VX_CK(cudaMemcpyAsync(dd, hd, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
            }
            sb.up.push_back(make_fitq1_exp_desc(mu, du, m.fitq1_up_sign_in));
            sb.dn.push_back(make_fitq1_exp_desc(md, dd, nullptr));
            sb.les.push_back(le);
            const int ge = m.e0 + le;
            const int b = e_off[static_cast<size_t>(ge)];
            const int cnt = e_cnt[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              sb.crow.push_back(all_row[static_cast<size_t>(b + i)]);
              sb.cw.push_back(all_w[static_cast<size_t>(b + i)]);
            }
            sb.st.push_back(static_cast<int32_t>(sb.crow.size()));
          }
          VX_CK(cudaEventRecord(Rk.copy_done[buf_idx], Rk.copy_stream));
          return sb;
        };

        // 2. Kick off Chunk 0 GPU DMA immediately (overlaps with Shared Expert + resident hits!)
        if (has_seed_promotes) {
          if (sc_prelaunched) {
            VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
          } else {
            VX_CK(cudaEventRecord(Rk.lru_compute_done, Rk.stream));
            VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.lru_compute_done, 0));
          }
        }
        PfStageBatch cur_sb;
        if (n_off > 0) {
          st.expert_misses += static_cast<uint64_t>(n_off);
          cur_sb = enqueue_pf_chunk(0, std::min(eff_cap, n_off), 0);
        }

        // 3. Execute all VRAM-resident hits on Rk.stream immediately!
        if (!res_up.empty()) {
          float* dst_p = ordered.record_batch(res_les, res_st, res_row, Rk.d_exp_cell_out, D_lat);
          exec_fitq1_exp_batch(Rk, m, res_up, res_dn, res_st, res_row, res_w,
                               static_cast<int>(res_up.size()), static_cast<int>(res_row.size()), dst_p);
          if (m.lru_enabled && n_off == 0) VX_CK(cudaEventRecord(Rk.stage_free[0], Rk.stream));
        }

        // 4. Double-buffered lookahead loop over GPU offloaded chunks:
        //    Launch cur_sb compute FIRST so GPU stays 100% busy while host packs & enqueues next_sb DMA!
        int buf_idx = 0;
        for (int o0 = 0; o0 < n_off; o0 += eff_cap) {
          VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[buf_idx], 0));
          float* dst_p = ordered.record_batch(cur_sb.les, cur_sb.st, cur_sb.crow, Rk.d_exp_cell_out, D_lat);
          exec_fitq1_exp_batch(Rk, m, cur_sb.up, cur_sb.dn, cur_sb.st, cur_sb.crow, cur_sb.cw,
                               static_cast<int>(cur_sb.up.size()), static_cast<int>(cur_sb.crow.size()), dst_p);
          if (cur_sb.uses_d_stage) {
            VX_CK(cudaEventRecord(Rk.stage_free[buf_idx], Rk.stream));
          }
          const int next_o0 = o0 + eff_cap;
          PfStageBatch next_sb;
          if (next_o0 < n_off) {
            next_sb = enqueue_pf_chunk(next_o0, std::min(eff_cap, n_off - next_o0), buf_idx ^ 1);
          }
          cur_sb = std::move(next_sb);
          buf_idx ^= 1;
        }

        // 5. Join CPU AVX2 workers, record closed-loop timing, and finalize ordered/additive reduction!
        join_cpu_batch(cpu_batch, ordered, (R > 8) ? 2 : ((R == 1) ? 0 : 1), n_off > 0);
        finalize_ordered_reduce(ordered);
        continue;
      }

      // Resident experts batch (GGUF) — Pack #5D-3 supports zero-extra-PCIe dynamic hot-expert LRU promotion!
      const bool gguf_lru_active = m.lru_enabled && (R <= kMaxVerifyChain) && !det_reduce;
      std::vector<uint8_t> gguf_pinned;
      int gguf_n_pinned = 0;
      if (gguf_lru_active) {
        if (R > 1) ++m.verify_step;
        gguf_pinned.assign(static_cast<size_t>(m.n_res), 0u);
      }

      std::vector<uint64_t> res_up, res_dn;
      std::vector<int32_t> res_st{0}, res_row, res_eff;
      std::vector<float> res_w;
      std::vector<int> off_les;

      for (int le = 0; le < m.E_l; ++le) {
        const int ge = m.e0 + le;
        const int cnt = e_cnt[static_cast<size_t>(ge)];
        if (cnt == 0) continue;
        if (m.is_ragged && m.exp_ff_loc(le, m.exp_ff) <= 0) continue;
        if (const uint8_t* du = m.dev_up(le)) {
          if (gguf_lru_active) {
            const int32_t s = m.slot_of_exp[static_cast<size_t>(le)];
            if (s >= 0 && s < m.n_res) {
              gguf_pinned[static_cast<size_t>(s)] = 1u;
              ++gguf_n_pinned;
              m.slot_lru[static_cast<size_t>(s)] = ++m.lru_clock;
            }
          }
          res_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
          res_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m.dev_down(le))));
          if (m.is_ragged) res_eff.push_back(m.exp_ff_loc(le, m.exp_ff));
          const int b = e_off[static_cast<size_t>(ge)];
          for (int i = 0; i < cnt; ++i) {
            res_row.push_back(all_row[static_cast<size_t>(b + i)]);
            res_w.push_back(all_w[static_cast<size_t>(b + i)]);
          }
          res_st.push_back(static_cast<int32_t>(res_row.size()));
        } else {
          off_les.push_back(le);
        }
      }

      // Pack #5C: Zero-copy AVX2/FMA MXFP4 CPU hybrid offload for offloaded GGUF MXFP4 decode/MTP (R <= 8)!
      // Splits offloaded misses between GPU PCIe double-buffered DMA and host DDR5 CPU workers with closed-loop balancing!
      struct Mxfp4CpuGuard {
        mxfp4_cpu::Mxfp4CpuPool* pool = nullptr;
        bool active = false;
        double wait() {
          if (!active || !pool) return 0.0;
          active = false;
          return pool->wait();
        }
        ~Mxfp4CpuGuard() {
          if (active && pool) (void)pool->wait();
        }
      };
      const bool use_mxfp4_hyb = (rank_mxfp4_hybrid_arr[static_cast<size_t>(r)] != 0u);
      const bool rec_t0 = (rank_t0_rec[static_cast<size_t>(r)] != 0u);
      std::vector<int> gpu_off_les;
      std::vector<int> cpu_off_les;
      if (use_mxfp4_hyb && !off_les.empty()) {
        std::vector<int> elig_cpu;
        for (int le : off_les) {
          if (m.host_up(le) != nullptr && m.host_down(le) != nullptr) elig_cpu.push_back(le);
          else gpu_off_les.push_back(le);
        }
        // GPU prefers highest token-count / largest eff_ff experts (better PCIe amortization); CPU executes the rest!
        std::stable_sort(elig_cpu.begin(), elig_cpu.end(), [&](int a, int b) {
          const int ca = e_cnt[static_cast<size_t>(m.e0 + a)];
          const int cb = e_cnt[static_cast<size_t>(m.e0 + b)];
          if (ca != cb) return ca > cb;
          return m.exp_ff_loc(a, exp_ff) > m.exp_ff_loc(b, exp_ff);
        });
        const double split_f = (R == 1) ? dec1_cpu_frac : decv_cpu_frac;
        const int n_elig = static_cast<int>(elig_cpu.size());
        const int n_cpu = std::clamp(static_cast<int>(std::llround(static_cast<double>(n_elig) * split_f)), 0, n_elig);
        const int n_gpu_elig = n_elig - n_cpu;
        gpu_off_les.insert(gpu_off_les.end(), elig_cpu.begin(), elig_cpu.begin() + n_gpu_elig);
        cpu_off_les.assign(elig_cpu.begin() + n_gpu_elig, elig_cpu.end());
      } else {
        gpu_off_les = std::move(off_les);
      }

      Mxfp4CpuGuard mxfp4_guard{mxfp4_cpu_pool.get(), false};
      std::vector<mxfp4_cpu::HostMxfp4ExpertDesc> mxfp4_descs;
      std::vector<int32_t> mxfp4_st, mxfp4_row;
      std::vector<float> mxfp4_w;
      if (!cpu_off_les.empty()) {
        auto to_cpu_fmt = [](uint32_t ft, bool is_nm) -> mxfp4_cpu::CpuWeightFmt {
          if (ft == static_cast<uint32_t>(GgmlType::MXFP4)) {
            return is_nm ? mxfp4_cpu::CpuWeightFmt::Mxfp4Nm : mxfp4_cpu::CpuWeightFmt::Mxfp4Row;
          }
          return static_cast<mxfp4_cpu::CpuWeightFmt>(ft);
        };
        const uint32_t h_up_ft = m.host_ftype_up ? m.host_ftype_up : m.ftype_up;
        const auto up_fmt = to_cpu_fmt(h_up_ft, false);
        const auto dn_fmt = to_cpu_fmt(m.ftype_down, m.h_dn_is_nm);
        mxfp4_descs.reserve(cpu_off_les.size());
        mxfp4_st.reserve(cpu_off_les.size() + 1);
        mxfp4_st.push_back(0);
        for (int le : cpu_off_les) {
          mxfp4_cpu::HostMxfp4ExpertDesc desc{};
          desc.up_ptr = m.host_up(le);
          desc.dn_ptr = m.host_down(le);
          desc.eff_ff = m.exp_ff_loc(le, exp_ff);
          desc.up_fmt = up_fmt;
          desc.dn_fmt = dn_fmt;
          desc.up_res_q2_ptr = m.host_up_res(le);
          desc.dn_norm_ptr = m.host_dn_norm(le);
          mxfp4_descs.push_back(desc);
          const int ge = m.e0 + le;
          const int b = e_off[static_cast<size_t>(ge)];
          const int cnt = e_cnt[static_cast<size_t>(ge)];
          for (int i = 0; i < cnt; ++i) {
            mxfp4_row.push_back(all_row[static_cast<size_t>(b + i)]);
            mxfp4_w.push_back(all_w[static_cast<size_t>(b + i)]);
          }
          mxfp4_st.push_back(static_cast<int32_t>(mxfp4_row.size()));
        }
        st.expert_misses += static_cast<uint64_t>(cpu_off_les.size());
        VX_CK(cudaEventSynchronize(Rk.z_d2h_done));
        mxfp4_cpu::BatchJob cjob{};
        cjob.experts = mxfp4_descs.data();
        cjob.n_experts = static_cast<int>(mxfp4_descs.size());
        cjob.starts = mxfp4_st.data();
        cjob.cell_row = mxfp4_row.data();
        cjob.cell_w = mxfp4_w.data();
        cjob.n_cells = static_cast<int>(mxfp4_row.size());
        cjob.z_in = Rk.h_cpu_z_in;
        cjob.R = R;
        cjob.D_lat = D_lat;
        cjob.clamp_c = clamp_c;
        cjob.z_out = Rk.h_cpu_z_out;
        cjob.up_res_topk_pct = pack5j_up_res_pct;
        cjob.dn_skip_tau = pack5j_dn_tau;
        cjob.dn_topk_pct = pack5j_dn_topk_pct;
        cjob.collect_sparsity = pack5j_sparsity_prof;
        cjob.fast_q8_up = mxfp4_cpu_q8_up && (R == 1 || R >= 16);
        mxfp4_cpu_pool->submit(cjob);
        mxfp4_guard.active = true;
      }

      // Pack #5D-3: Assign zero-extra-PCIe direct LRU VRAM victim slots for qualifying GPU misses!
      std::vector<int> gpu_victims(gpu_off_les.size(), -1);
      bool any_gguf_promoted = false;
      if (gguf_lru_active && !gpu_off_les.empty()) {
        const int max_promote = std::max(0, m.n_res - gguf_n_pinned);
        const bool low_res_verify = (R > 1) && (m.n_res * 4 < m.E_l);
        const int min_cnt_promo = low_res_verify ? std::max(3, (R + 1) / 2) : 2;
        const uint64_t recur_win = low_res_verify ? 2ULL : 4ULL;
        int n_promoted = 0;
        for (size_t idx = 0; idx < gpu_off_les.size(); ++idx) {
          const int le = gpu_off_les[idx];
          const int ge = m.e0 + le;
          const int cnt = e_cnt[static_cast<size_t>(ge)];
          const bool has_row0 = (all_row[static_cast<size_t>(e_off[static_cast<size_t>(ge)])] == 0);
          bool should_promote = (R == 1) || has_row0 || (cnt >= min_cnt_promo);
          if (!should_promote) {
            const uint64_t prev = m.verify_miss_tick[static_cast<size_t>(le)];
            if (prev != 0ULL && (m.verify_step - prev) <= recur_win) should_promote = true;
          }
          if (should_promote && n_promoted < max_promote) {
            int victim = -1;
            uint64_t best_t = std::numeric_limits<uint64_t>::max();
            for (int s = 0; s < m.n_res; ++s) {
              if (!gguf_pinned[static_cast<size_t>(s)] && m.slot_lru[static_cast<size_t>(s)] < best_t) {
                best_t = m.slot_lru[static_cast<size_t>(s)];
                victim = s;
              }
            }
            if (victim >= 0) {
              m.verify_miss_tick[static_cast<size_t>(le)] = 0ULL;
              const int32_t old_le = m.exp_of_slot[static_cast<size_t>(victim)];
              if (old_le >= 0) m.slot_of_exp[static_cast<size_t>(old_le)] = -1;
              m.exp_of_slot[static_cast<size_t>(victim)] = le;
              m.slot_of_exp[static_cast<size_t>(le)] = victim;
              m.slot_lru[static_cast<size_t>(victim)] = ++m.lru_clock;
              gguf_pinned[static_cast<size_t>(victim)] = 1u;
              gpu_victims[idx] = victim;
              ++n_promoted;
              any_gguf_promoted = true;
            }
          } else if (R > 1) {
            m.verify_miss_tick[static_cast<size_t>(le)] = m.verify_step;
          }
        }
        if (any_gguf_promoted && !use_mxfp4_hyb) {
          // Ensure previous step's kernels on Rk.stream finished reading evicted LRU VRAM slots before overwriting.
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
        }
      }

      // Pack #4D: TRUE double-buffered lookahead DMA for GGUF S3 offloaded experts!
      // Kick off Chunk-0 DMA BEFORE executing resident hits so PCIe 5.0 transfers overlap with resident compute,
      // then pre-enqueue next chunk DMA on buf^1 WHILE GPU executes cur chunk on buf!
      struct GgufStageBatch {
        std::vector<uint64_t> up, dn;
        std::vector<uint8_t*> nm_src, nm_dst;
        std::vector<int32_t> nm_ff;
        std::vector<int32_t> starts, row, eff;
        std::vector<float> w;
        bool dn_is_nm = false;
      };
      const int cap = std::max(1, Rk.stage_slots_per_buf);
      const int n_off = static_cast<int>(gpu_off_les.size());
      const int eff_cap = (R <= 2 && n_off > 2) ? std::min(cap, 2) : cap;
      const uint32_t off_ftype_up = m.host_ftype_up ? m.host_ftype_up : m.ftype_up;
      auto enqueue_gguf_chunk = [&](int o0, int ob, int buf_idx) -> GgufStageBatch {
        GgufStageBatch sb;
        sb.up.reserve(static_cast<size_t>(ob));
        sb.dn.reserve(static_cast<size_t>(ob));
        sb.starts.reserve(static_cast<size_t>(ob + 1));
        sb.starts.push_back(0);
#if defined(CX_ARCH_PACK_BLACKWELL)
        const bool direct_nm_gpu = m.h_dn_is_nm && (R <= 4) && !cfg.exact_mode && !det_reduce && !cell_reduce_r &&
                                   (m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4));
#else
        const bool direct_nm_gpu = false;
#endif
        sb.dn_is_nm = direct_nm_gpu;
        VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf_idx], 0));
        const bool need_bounce = (!m.h_pinned && Rk.h_stage_up[buf_idx] != nullptr && Rk.h_stage_down[buf_idx] != nullptr);
        if (need_bounce) {
          VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
        }
        for (int k = 0; k < ob; ++k) {
          const int le = gpu_off_les[static_cast<size_t>(o0 + k)];
          const int victim = gpu_victims[static_cast<size_t>(o0 + k)];
          const size_t ub = m.host_up_bytes_loc(le);
          const size_t db = m.exp_dn_bytes_loc(le);
          st.expert_miss_bytes += static_cast<uint64_t>(ub + db);
          uint8_t* du = (victim >= 0) ? (m.d_up_slab + static_cast<size_t>(victim) * m.up_exp_bytes)
                                      : (Rk.d_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes);
          uint8_t* dd_stage = Rk.d_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
          uint8_t* dd_final = (victim >= 0) ? (m.d_down_slab + static_cast<size_t>(victim) * m.down_exp_bytes)
                                            : (m.h_dn_is_nm ? (Rk.d_stage_down_tr + static_cast<size_t>(k) * m.down_exp_bytes)
                                                            : dd_stage);
          const uint8_t* src_u = m.host_up(le);
          const uint8_t* src_d = m.host_down(le);
          if (need_bounce) {
            uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
            uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
            std::memcpy(hu, src_u, ub);
            std::memcpy(hd, src_d, db);
            src_u = hu;
            src_d = hd;
          }
          VX_CK(cudaMemcpyAsync(du, src_u, ub, cudaMemcpyHostToDevice, Rk.copy_stream));
          if (m.h_dn_is_nm) {
            VX_CK(cudaMemcpyAsync(dd_stage, src_d, db, cudaMemcpyHostToDevice, Rk.copy_stream));
            if (!direct_nm_gpu || victim >= 0) {
              sb.nm_src.push_back(dd_stage);
              sb.nm_dst.push_back(dd_final);
              sb.nm_ff.push_back(m.exp_ff_loc(le, m.exp_ff));
            }
          } else {
            VX_CK(cudaMemcpyAsync(dd_final, src_d, db, cudaMemcpyHostToDevice, Rk.copy_stream));
          }
          sb.up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
          sb.dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(direct_nm_gpu ? dd_stage : dd_final)));
          if (m.is_ragged) sb.eff.push_back(m.exp_ff_loc(le, m.exp_ff));
          const int ge = m.e0 + le;
          const int b = e_off[static_cast<size_t>(ge)];
          const int cnt = e_cnt[static_cast<size_t>(ge)];
          for (int i = 0; i < cnt; ++i) {
            sb.row.push_back(all_row[static_cast<size_t>(b + i)]);
            sb.w.push_back(all_w[static_cast<size_t>(b + i)]);
          }
          sb.starts.push_back(static_cast<int32_t>(sb.row.size()));
        }
        VX_CK(cudaEventRecord(Rk.copy_done[buf_idx], Rk.copy_stream));
        return sb;
      };

      GgufStageBatch cur_sb;
      if (n_off > 0) {
        st.expert_misses += static_cast<uint64_t>(n_off);
        cur_sb = enqueue_gguf_chunk(0, std::min(eff_cap, n_off), 0);
      }

      if (!res_up.empty()) {
        exec_exp_batch(Rk, m, res_up, res_dn, res_st, res_row, res_w,
                       static_cast<int>(res_up.size()), static_cast<int>(res_row.size()),
                       m.is_ragged ? &res_eff : nullptr, m.ftype_up);
      }

      if (n_off > 0) {
        int buf_idx = 0;
        for (int o0 = 0; o0 < n_off; o0 += eff_cap) {
          const int next_o0 = o0 + eff_cap;
          GgufStageBatch next_sb;
          if (next_o0 < n_off) {
            next_sb = enqueue_gguf_chunk(next_o0, std::min(eff_cap, n_off - next_o0), buf_idx ^ 1);
          }
          VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[buf_idx], 0));
          if (m.h_dn_is_nm && !cur_sb.nm_src.empty()) {
#if defined(CX_ARCH_PACK_BLACKWELL)
            if (Rk.cc_major >= 10) {
              for (size_t k = 0; k < cur_sb.nm_src.size(); ++k) {
                vx::arch::blackwell::bw_m5_mxfp4_transpose_nm(
                    cur_sb.nm_src[k], cur_sb.nm_ff[k], D_lat, cur_sb.nm_dst[k], nullptr, Rk.stream);
              }
            } else
#endif
            {
              kern::launch_m5_mxfp4_transpose_nm_batch(
                  cur_sb.nm_src.data(), cur_sb.nm_dst.data(), cur_sb.nm_ff.data(),
                  D_lat, static_cast<int>(cur_sb.nm_src.size()), Rk.stream);
            }
          }
          exec_exp_batch(Rk, m, cur_sb.up, cur_sb.dn, cur_sb.starts, cur_sb.row, cur_sb.w,
                         static_cast<int>(cur_sb.up.size()), static_cast<int>(cur_sb.row.size()),
                         m.is_ragged ? &cur_sb.eff : nullptr, off_ftype_up, cur_sb.dn_is_nm);
          VX_CK(cudaEventRecord(Rk.stage_free[buf_idx], Rk.stream));
          cur_sb = std::move(next_sb);
          buf_idx ^= 1;
        }
      }

      if (mxfp4_guard.active) {
        if (rec_t0) VX_CK(cudaEventRecord(Rk.moe_t1, Rk.stream));
        const double t_cpu_ms = mxfp4_guard.wait();
        if (rec_t0) {
          Rk.moe_timing_pending = true;
          Rk.moe_timing_bucket = (R == 1) ? 0 : 1;
          Rk.moe_timing_cpu_ms = t_cpu_ms;
        }
        if (R <= 16 && Rk.d_cpu_z_out_mapped != nullptr) {
          kern::launch_m5_add_inplace(Rk.d_ar_buf, Rk.d_cpu_z_out_mapped, static_cast<int64_t>(R) * D_lat, Rk.stream, true);
        } else {
          VX_CK(cudaMemcpyAsync(Rk.d_z_norm, Rk.h_cpu_z_out, z_out_bytes, cudaMemcpyHostToDevice, Rk.stream));
          kern::launch_m5_add_inplace(Rk.d_ar_buf, Rk.d_z_norm, static_cast<int64_t>(R) * D_lat, Rk.stream);
        }
      } else if (rec_t0 && n_off > 0) {
        VX_CK(cudaEventRecord(Rk.moe_t1, Rk.stream));
        Rk.moe_timing_pending = true;
        Rk.moe_timing_bucket = (R == 1) ? 0 : 1;
        Rk.moe_timing_cpu_ms = 0.0;
      }
    }

    // Drain any unconsumed copy_stream z_a8 D2H onto Rk.stream (zero host sync) so a subsequent
    // R <= kMaxVerifyChain mapped publish on Rk.stream can never race with an all-VRAM-hit prefill D2H.
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      if (Rk.z_d2h_pending) {
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.z_d2h_done, 0));
        Rk.z_d2h_pending = false;
      }
    }

    // Step 4: ONE combined AllReduce of [z_out_partial (R*768) | u_shared_partial (R*3072)]!
    allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D));

    // Step 5: z_norm = RMSNorm(z_out, ffn_routed_norm) -> u_routed = ffn_routed_up @ z_norm
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
      run_linear_mat(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D, D_lat, D_lat, D, false, det_reduce);
    }
  }

  // ---- Layer-First Super-Chunk Routed FITQ 1.0 MoE Pass (1 PCIe sweep across up to S=16K tokens!) ----
  // Consumes R0.h_top_ids/w [S, K_top] (synced via R0.router_done), Rk.d_super_z_i8/scale/sum [S, D_lat],
  // and (when hybrid) Rk.h_cpu_z_* (synced via Rk.z_d2h_done), accumulating each rank's partial z_out into
  // Rk.d_super_z_out [S, D_lat]. Shared expert + AllReduce + routed_up + WideResWrite follow in Phase C!
  void run_latent_moe_super(int S, int layer_idx, const std::vector<uint8_t>& rank_use_hyb) {
    const auto prof_t0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_on) {
      VX_CK(cudaSetDevice(ranks[0].dev));
      VX_CK(cudaStreamSynchronize(ranks[0].stream));
    }

    // 1. Wait ONLY for rank-0 router D2H (already in flight from Phase A micro-chunks!)
    VX_CK(cudaSetDevice(ranks[0].dev));
    VX_CK(cudaEventSynchronize(ranks[0].router_done));
    const int32_t* top_ids = ranks[0].h_top_ids;
    const float* top_w = ranks[0].h_top_w;
    st.expert_cells += static_cast<uint64_t>(S) * K_top;

    // 2. Counting-sort S * K_top routing cells by global expert id [0..layer_E) once on host
    const MoeLayerWeights& m0_sup = ranks[0].layers[static_cast<size_t>(layer_idx)].moe;
    const int layer_E = m0_sup.n_expert;
    const int layer_eff = m0_sup.exp_ff;
    const int total_cells = S * K_top;
    std::vector<int32_t> e_cnt(static_cast<size_t>(layer_E), 0);
    for (int i = 0; i < total_cells; ++i) {
      const int32_t e = top_ids[i];
      if (e >= 0 && e < layer_E) ++e_cnt[static_cast<size_t>(e)];
    }
    std::vector<int32_t> e_off(static_cast<size_t>(layer_E + 1), 0);
    for (int e = 0; e < layer_E; ++e) {
      e_off[static_cast<size_t>(e + 1)] = e_off[static_cast<size_t>(e)] + e_cnt[static_cast<size_t>(e)];
    }
    std::vector<int32_t> cur_pos = e_off;
    std::vector<int32_t> all_row(static_cast<size_t>(total_cells));
    std::vector<float> all_w(static_cast<size_t>(total_cells));
    for (int tok = 0; tok < S; ++tok) {
      for (int k = 0; k < K_top; ++k) {
        const int idx = tok * K_top + k;
        const int32_t e = top_ids[idx];
        if (e >= 0 && e < layer_E) {
          const int32_t p = cur_pos[static_cast<size_t>(e)]++;
          all_row[static_cast<size_t>(p)] = tok;
          all_w[static_cast<size_t>(p)] = top_w[idx];
        }
      }
    }

    if (!mf->is_fitq()) {
      // Pack #4D: Layer-First Super-Chunk GGUF (VTQ & MXFP4, uniform & ragged) single-sweep MoE!
      const size_t super_z_bytes = static_cast<size_t>(S) * static_cast<size_t>(D_lat) * sizeof(float);
      double dbg_up_ms = 0.0, dbg_relu_ms = 0.0, dbg_dn_ms = 0.0;
      int dbg_sub_calls = 0;
      auto launch_gguf_super_sub = [&](RankCtx& Rk, const MoeLayerWeights& m, int sub_ng, int sub_cells,
                                       uint32_t eff_ftype_up) {
        const int lay_ff = (m.is_ragged && m.layer_max_ff > 0 && m.layer_max_ff <= m.exp_ff) ? m.layer_max_ff : m.exp_ff;
        if (prof_on && Rk.rank == 0) {
          ++dbg_sub_calls;
          prof_begin();
        }
        bool hop_up_done = false;
#if defined(CX_ARCH_PACK_HOPPER)
        if (kern::m5_moe_tc_enabled() &&
            eff_ftype_up == static_cast<uint32_t>(GgmlType::MXFP4) && S >= 32 && Rk.d_super_z_xq != nullptr) {
          hop_up_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_up_2wg(
              sub_ng, D_lat, lay_ff,
              Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
              m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_super_z_in, Rk.d_super_z_xq, Rk.d_exp_h, lay_ff,
              Rk.stream, nullptr, S, sub_cells);
          if (!hop_up_done) {
            hop_up_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_up(
                sub_ng, D_lat, lay_ff,
                Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_super_z_in, Rk.d_super_z_xq, Rk.d_exp_h, lay_ff,
                Rk.stream, nullptr, S, sub_cells);
          }
        }
#endif
        if (!hop_up_done) {
          kern::launch_m5_moe_std_up(eff_ftype_up, sub_ng, D_lat, lay_ff, false,
                                     Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                     Rk.d_super_z_in, std_moe_uses_q8_act(eff_ftype_up) ? Rk.d_super_z_xq : nullptr,
                                     Rk.d_exp_h, Rk.stream, nullptr,
                                     m.is_ragged ? Rk.d_exp_ff_active : nullptr, lay_ff, S, sub_cells,
                                     Rk.exp_ptrs_aligned4);
        }
        if (prof_on && Rk.rank == 0) {
          prof_end(dbg_up_ms);
          prof_begin();
        }
        bool fused_dn_done = false;
#if defined(CX_ARCH_PACK_BLACKWELL)
        fused_dn_done = !std_moe_uses_q8_act(m.ftype_down) && vx::arch::blackwell::bw_m5_try_moe_down(
            m.ftype_down, sub_ng, lay_ff, D_lat, false, true,
            Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
            m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_exp_h, lay_ff, Rk.d_super_z_out,
            Rk.stream, nullptr, S, sub_cells, /*fuse_relu2=*/true, clamp_c);
#endif
#if defined(CX_ARCH_PACK_HOPPER)
        if (!fused_dn_done && kern::m5_moe_tc_enabled() &&
            m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) && S >= 32 && Rk.d_exp_hq != nullptr) {
          fused_dn_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_down_2wg(
              sub_ng, lay_ff, D_lat, true,
              Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
              m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_exp_h, Rk.d_exp_hq, lay_ff, Rk.d_super_z_out,
              Rk.stream, nullptr, S, sub_cells, /*fuse_relu2=*/true, clamp_c);
          if (!fused_dn_done) {
            fused_dn_done = vx::arch::hopper::hopper_launch_m5_moe_mxfp4_down(
                sub_ng, lay_ff, D_lat, true,
                Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                m.is_ragged ? Rk.d_exp_ff_active : nullptr, Rk.d_exp_h, Rk.d_exp_hq, lay_ff, Rk.d_super_z_out,
                Rk.stream, nullptr, S, sub_cells, /*fuse_relu2=*/true, clamp_c);
          }
        }
#endif
        if (fused_dn_done) {
          if (prof_on && Rk.rank == 0) prof_end(dbg_dn_ms);
        } else {
          const void* h_q8 = nullptr;
          if (std_moe_uses_q8_act(m.ftype_down)) {
            kern::launch_m5_moe_q8_quant_act(Rk.d_exp_h, Rk.d_exp_hq, sub_cells, lay_ff, true, clamp_c, Rk.stream);
            h_q8 = Rk.d_exp_hq;
          } else {
            kern::launch_m5_clamped_relu2_inplace(Rk.d_exp_h, static_cast<int64_t>(sub_cells) * lay_ff, clamp_c, Rk.stream);
          }
          if (prof_on && Rk.rank == 0) {
            prof_end(dbg_relu_ms);
            prof_begin();
          }
          kern::launch_m5_moe_std_down(m.ftype_down, sub_ng, lay_ff, D_lat, false, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_h, h_q8, Rk.d_super_z_out, Rk.stream, nullptr,
                                       m.is_ragged ? Rk.d_exp_ff_active : nullptr, lay_ff, S, sub_cells,
                                       Rk.exp_ptrs_aligned4);
          if (prof_on && Rk.rank == 0) prof_end(dbg_dn_ms);
        }
      };
      auto exec_gguf_super_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                                       const std::vector<uint64_t>& p_up, const std::vector<uint64_t>& p_dn,
                                       const std::vector<int32_t>& starts, const std::vector<int32_t>& crow,
                                       const std::vector<float>& cw, int ng, int n_cells,
                                       const std::vector<int32_t>* eff_opt,
                                       uint32_t eff_ftype_up) {
        if (ng <= 0 || n_cells <= 0) return;
        const int batch_cells_cap = Rk.max_cells_cap;
        int g0 = 0;
        while (g0 < ng) {
          int g1 = g0;
          const int c_base = starts[static_cast<size_t>(g0)];
          while (g1 < ng && (starts[static_cast<size_t>(g1 + 1)] - c_base) <= batch_cells_cap) ++g1;
          if (g1 == g0) {
            const int c_end = starts[static_cast<size_t>(g0 + 1)];
            for (int cb = c_base; cb < c_end; cb += batch_cells_cap) {
              const int cn = std::min(batch_cells_cap, c_end - cb);
              const int32_t sub_st[2] = {0, cn};
              const uint64_t su = p_up[static_cast<size_t>(g0)];
              const uint64_t sd = p_dn[static_cast<size_t>(g0)];
              const int32_t ffe = (eff_opt && !eff_opt->empty()) ? (*eff_opt)[static_cast<size_t>(g0)] : 0;
              upload_gguf_meta_async(Rk, &su, &sd, sub_st, crow.data() + cb, cw.data() + cb,
                                     (eff_opt && !eff_opt->empty()) ? &ffe : nullptr, 1, cn);
              launch_gguf_super_sub(Rk, m, 1, cn, eff_ftype_up);
            }
            g0 = g0 + 1;
            continue;
          }
          const int sub_ng = g1 - g0;
          const int sub_cells = starts[static_cast<size_t>(g1)] - c_base;
          std::vector<int32_t> rel_st(static_cast<size_t>(sub_ng + 1));
          for (int i = 0; i <= sub_ng; ++i) rel_st[static_cast<size_t>(i)] = starts[static_cast<size_t>(g0 + i)] - c_base;
          upload_gguf_meta_async(Rk, p_up.data() + g0, p_dn.data() + g0, rel_st.data(),
                                 crow.data() + c_base, cw.data() + c_base,
                                 (eff_opt && !eff_opt->empty()) ? (eff_opt->data() + g0) : nullptr, sub_ng, sub_cells);
          launch_gguf_super_sub(Rk, m, sub_ng, sub_cells, eff_ftype_up);
          g0 = g1;
        }
      };

      struct GgufSuperBatch {
        std::vector<uint64_t> up, dn;
        std::vector<uint8_t*> nm_src, nm_dst;
        std::vector<int32_t> nm_ff;
        std::vector<int32_t> st, crow, eff;
        std::vector<float> cw;
      };
      struct GgufSuperRank {
        std::vector<uint64_t> res_up, res_dn;
        std::vector<int32_t> res_st{0}, res_row, res_eff;
        std::vector<float> res_w;
        std::vector<int> off_les;
        int cap = 1;
        int n_off = 0;
        int cur_o0 = 0;
        int buf_idx = 0;
        uint32_t off_ftype_up = 0;
        GgufSuperBatch cur_sb;
      };
#if defined(CX_ARCH_PACK_BLACKWELL)
      struct BwUpPrequantAllGuard {
        std::vector<int> devs;
        ~BwUpPrequantAllGuard() {
          for (int d : devs) {
            if (cudaSetDevice(d) == cudaSuccess) vx::arch::blackwell::bw_m5_clear_moe_up_x();
          }
        }
      } up_prequant_guard;
      up_prequant_guard.devs.reserve(static_cast<size_t>(W));
      for (int r = 0; r < W; ++r) up_prequant_guard.devs.push_back(ranks[static_cast<size_t>(r)].dev);
#endif
      std::vector<GgufSuperRank> gsrs(static_cast<size_t>(W));
      auto enqueue_super_chunk = [&](int r, int o0, int ob, int buf_idx) -> GgufSuperBatch {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
        const GgufSuperRank& gsr = gsrs[static_cast<size_t>(r)];
        GgufSuperBatch sb;
        sb.up.reserve(static_cast<size_t>(ob));
        sb.dn.reserve(static_cast<size_t>(ob));
        sb.st.reserve(static_cast<size_t>(ob + 1));
        sb.st.push_back(0);
        VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf_idx], 0));
        const bool need_bounce = (!m.h_pinned && Rk.h_stage_up[buf_idx] != nullptr && Rk.h_stage_down[buf_idx] != nullptr);
        if (need_bounce) {
          VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
        }
        for (int k = 0; k < ob; ++k) {
          const int le = gsr.off_les[static_cast<size_t>(o0 + k)];
          const size_t ub = m.host_up_bytes_loc(le);
          const size_t db = m.exp_dn_bytes_loc(le);
          st.expert_miss_bytes += static_cast<uint64_t>(ub + db);
          uint8_t* du = Rk.d_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
          uint8_t* dd_stage = Rk.d_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
          uint8_t* dd_final = m.h_dn_is_nm
                                  ? (Rk.d_stage_down_tr + static_cast<size_t>(k) * m.down_exp_bytes)
                                  : dd_stage;
          const uint8_t* src_u = m.host_up(le);
          const uint8_t* src_d = m.host_down(le);
          if (need_bounce) {
            uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
            uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
            std::memcpy(hu, src_u, ub);
            std::memcpy(hd, src_d, db);
            src_u = hu;
            src_d = hd;
          }
          VX_CK(cudaMemcpyAsync(du, src_u, ub, cudaMemcpyHostToDevice, Rk.copy_stream));
          VX_CK(cudaMemcpyAsync(dd_stage, src_d, db, cudaMemcpyHostToDevice, Rk.copy_stream));
          if (m.h_dn_is_nm) {
            sb.nm_src.push_back(dd_stage);
            sb.nm_dst.push_back(dd_final);
            sb.nm_ff.push_back(m.exp_ff_loc(le, exp_ff));
          }
          sb.up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
          sb.dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dd_final)));
          if (m.is_ragged) sb.eff.push_back(m.exp_ff_loc(le, exp_ff));
          const int ge = m.e0 + le;
          const int b = e_off[static_cast<size_t>(ge)];
          const int cnt = e_cnt[static_cast<size_t>(ge)];
          for (int i = 0; i < cnt; ++i) {
            sb.crow.push_back(all_row[static_cast<size_t>(b + i)]);
            sb.cw.push_back(all_w[static_cast<size_t>(b + i)]);
          }
          sb.st.push_back(static_cast<int32_t>(sb.crow.size()));
        }
        VX_CK(cudaEventRecord(Rk.copy_done[buf_idx], Rk.copy_stream));
        return sb;
      };

      // Clean-Room CPU+GPU Hybrid GGUF Super-Chunk Prefill (S <= 8192):
      // Splits smallest-ec offloaded tail experts across ALL ranks to Mxfp4CpuPool (1x8 AVX-VNNI + NM1 ZeroSkip)
      // concurrently with 2x GPU PCIe H2D + Blackwell mma.m16n8k64 TC!
      const double sg_frac = (super_gguf_cpu_override >= 0.0)
                                 ? super_gguf_cpu_override
                                 : ((S <= 4096) ? 0.38 : ((S <= 8192) ? 0.12 : 0.0));
      const bool use_super_mxfp4_cpu =
          super_gguf_cpu_enabled && mxfp4_cpu_hybrid_enabled && mxfp4_cpu_pool &&
          !cfg.exact_mode && !det_mode() && (sg_frac > 0.0) &&
          (ranks[0].h_cpu_z_in != nullptr) && (ranks[0].h_cpu_z_out != nullptr) &&
          (S <= std::max(ranks[0].buf_rows, ranks[0].super_rows_cap));

      struct SuperMxfp4Guard {
        mxfp4_cpu::Mxfp4CpuPool* pool = nullptr;
        bool active = false;
        double wait() {
          if (!active || !pool) return 0.0;
          active = false;
          return pool->wait();
        }
        ~SuperMxfp4Guard() {
          if (active && pool) (void)pool->wait();
        }
      } super_cpu_guard{mxfp4_cpu_pool.get(), false};

      std::vector<mxfp4_cpu::HostMxfp4ExpertDesc> scpu_descs;
      std::vector<int32_t> scpu_st{0}, scpu_row;
      std::vector<float> scpu_w;
      auto to_scpu_fmt = [](uint32_t ft, bool is_nm) -> mxfp4_cpu::CpuWeightFmt {
        if (ft == static_cast<uint32_t>(GgmlType::MXFP4)) {
          return is_nm ? mxfp4_cpu::CpuWeightFmt::Mxfp4Nm : mxfp4_cpu::CpuWeightFmt::Mxfp4Row;
        }
        return static_cast<mxfp4_cpu::CpuWeightFmt>(ft);
      };

      // Pass 1a: Collect resident hits and split offloaded experts between GPU (large-ec) and CPU (small-ec)!
      struct SuperCand {
        int r;
        int le;
        int cnt;
        int ffe;
      };
      std::vector<SuperCand> cpu_cands;
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
        GgufSuperRank& gsr = gsrs[static_cast<size_t>(r)];
        VX_CK(cudaMemsetAsync(Rk.d_super_z_out, 0, super_z_bytes, Rk.stream));
        if (r == 0 && use_super_mxfp4_cpu) {
          VX_CK(cudaEventRecord(Rk.z_rot_done, Rk.stream));
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
          VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_in, Rk.d_super_z_in, super_z_bytes, cudaMemcpyDeviceToHost, Rk.copy_stream));
          VX_CK(cudaEventRecord(Rk.z_d2h_done, Rk.copy_stream));
        }
        gsr.off_les.reserve(static_cast<size_t>(m.E_l));
        const uint32_t h_up_ft = m.host_ftype_up ? m.host_ftype_up : m.ftype_up;
        const bool rank_cpu_ok =
            use_super_mxfp4_cpu &&
            (h_up_ft == static_cast<uint32_t>(GgmlType::MXFP4) || quant::vtq::is_vtq(static_cast<int>(h_up_ft))) &&
            (m.ftype_down == static_cast<uint32_t>(GgmlType::MXFP4) || quant::vtq::is_vtq(static_cast<int>(m.ftype_down)));
        for (int le = 0; le < m.E_l; ++le) {
          const int ge = m.e0 + le;
          const int cnt = e_cnt[static_cast<size_t>(ge)];
          if (cnt <= 0) continue;
          const int ffe = m.is_ragged ? m.exp_ff_loc(le, exp_ff) : m.exp_ff;
          if (m.is_ragged && ffe <= 0) continue;
          if (const uint8_t* du = m.dev_up(le)) {
            gsr.res_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
            gsr.res_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m.dev_down(le))));
            if (m.is_ragged) gsr.res_eff.push_back(ffe);
            const int b = e_off[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              gsr.res_row.push_back(all_row[static_cast<size_t>(b + i)]);
              gsr.res_w.push_back(all_w[static_cast<size_t>(b + i)]);
            }
            gsr.res_st.push_back(static_cast<int32_t>(gsr.res_row.size()));
          } else if (rank_cpu_ok && m.host_up(le) != nullptr && m.host_down(le) != nullptr) {
            cpu_cands.push_back({r, le, cnt, ffe});
          } else {
            gsr.off_les.push_back(le);
          }
        }
      }

      if (!cpu_cands.empty()) {
        // Ascending token count `cnt`: smallest-ec experts run fastest on CPU (1x8 AVX-VNNI + NM1 ZeroSkip),
        // largest-ec experts get maximum weight reuse on 2x RTX 5090 mma.m16n8k64 Tensor Cores!
        std::stable_sort(cpu_cands.begin(), cpu_cands.end(), [](const SuperCand& a, const SuperCand& b) {
          if (a.cnt != b.cnt) return a.cnt < b.cnt;
          return a.ffe < b.ffe;
        });
        const int max_cpu_ec = (S <= 4096) ? 64 : 40;
        const int target_cpu = static_cast<int>(std::llround(static_cast<double>(cpu_cands.size()) * sg_frac));
        int n_cpu_sel = 0;
        for (size_t i = 0; i < cpu_cands.size(); ++i) {
          const SuperCand& sc = cpu_cands[i];
          if (n_cpu_sel < target_cpu && sc.cnt <= max_cpu_ec) {
            const RankCtx& Rk = ranks[static_cast<size_t>(sc.r)];
            const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
            const uint32_t h_up_ft = m.host_ftype_up ? m.host_ftype_up : m.ftype_up;
            mxfp4_cpu::HostMxfp4ExpertDesc desc{};
            desc.up_ptr = m.host_up(sc.le);
            desc.dn_ptr = m.host_down(sc.le);
            desc.eff_ff = sc.ffe;
            desc.up_fmt = to_scpu_fmt(h_up_ft, false);
            desc.dn_fmt = to_scpu_fmt(m.ftype_down, m.h_dn_is_nm);
            desc.up_res_q2_ptr = m.host_up_res(sc.le);
            desc.dn_norm_ptr = m.host_dn_norm(sc.le);
            scpu_descs.push_back(desc);
            const int ge = m.e0 + sc.le;
            const int b = e_off[static_cast<size_t>(ge)];
            for (int k = 0; k < sc.cnt; ++k) {
              scpu_row.push_back(all_row[static_cast<size_t>(b + k)]);
              scpu_w.push_back(all_w[static_cast<size_t>(b + k)]);
            }
            scpu_st.push_back(static_cast<int32_t>(scpu_row.size()));
            ++n_cpu_sel;
          } else {
            gsrs[static_cast<size_t>(sc.r)].off_les.push_back(sc.le);
          }
        }
      }

      // Pass 1b: Kick off Chunk-0 DMA + prequant + resident hits across ALL ranks concurrently!
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
        GgufSuperRank& gsr = gsrs[static_cast<size_t>(r)];
        gsr.cap = std::max(1, Rk.stage_slots_per_buf);
        gsr.n_off = static_cast<int>(gsr.off_les.size());
        gsr.off_ftype_up = m.host_ftype_up ? m.host_ftype_up : m.ftype_up;
        if (gsr.n_off > 0) {
          st.expert_misses += static_cast<uint64_t>(gsr.n_off);
          gsr.cur_sb = enqueue_super_chunk(r, 0, std::min(gsr.cap, gsr.n_off), 0);
        }
        // Quantize the whole super-chunk input once; every resident and staged MXFP4/Q8_0 batch of this layer reuses it.
        if ((!gsr.res_up.empty() && std_moe_uses_q8_act(m.ftype_up)) ||
            (gsr.n_off > 0 && std_moe_uses_q8_act(gsr.off_ftype_up))) {
          kern::launch_m5_moe_q8_quant_act(Rk.d_super_z_in, Rk.d_super_z_xq, S, D_lat, false, 0.0f, Rk.stream);
        }
#if defined(CX_ARCH_PACK_BLACKWELL)
        if (!gsr.res_up.empty()) {
          vx::arch::blackwell::bw_m5_prequant_moe_up_x(m.ftype_up, Rk.d_super_z_in, S, D_lat, Rk.stream);
        }
#endif
        if (!gsr.res_up.empty()) {
          exec_gguf_super_batch(Rk, m, gsr.res_up, gsr.res_dn, gsr.res_st, gsr.res_row, gsr.res_w,
                                static_cast<int>(gsr.res_up.size()), static_cast<int>(gsr.res_row.size()),
                                m.is_ragged ? &gsr.res_eff : nullptr, m.ftype_up);
        }
#if defined(CX_ARCH_PACK_BLACKWELL)
        if (gsr.n_off > 0 && (gsr.res_up.empty() || gsr.off_ftype_up != m.ftype_up)) {
          vx::arch::blackwell::bw_m5_prequant_moe_up_x(gsr.off_ftype_up, Rk.d_super_z_in, S, D_lat, Rk.stream);
        }
#endif
      }

      // Pass 1c: Submit ONE combined CPU hybrid batch covering BOTH ranks' small-ec experts!
      if (!scpu_descs.empty()) {
        VX_CK(cudaSetDevice(ranks[0].dev));
        VX_CK(cudaEventSynchronize(ranks[0].z_d2h_done));
        mxfp4_cpu::BatchJob cjob{};
        cjob.experts = scpu_descs.data();
        cjob.n_experts = static_cast<int>(scpu_descs.size());
        cjob.starts = scpu_st.data();
        cjob.cell_row = scpu_row.data();
        cjob.cell_w = scpu_w.data();
        cjob.n_cells = static_cast<int>(scpu_row.size());
        cjob.z_in = ranks[0].h_cpu_z_in;
        cjob.R = S;
        cjob.D_lat = D_lat;
        cjob.clamp_c = clamp_c;
        cjob.z_out = ranks[0].h_cpu_z_out;
        cjob.up_res_topk_pct = pack5j_up_res_pct;
        cjob.dn_skip_tau = pack5j_dn_tau;
        cjob.dn_topk_pct = pack5j_dn_topk_pct;
        cjob.collect_sparsity = pack5j_sparsity_prof;
        cjob.fast_q8_up = mxfp4_cpu_q8_up;
        mxfp4_cpu_pool->submit(cjob);
        super_cpu_guard.active = true;
      }

      // Pass 2: Round-robin offloaded super-chunks across ALL ranks concurrently (full W * PCIe BW)!
      bool any_left = true;
      while (any_left) {
        any_left = false;
        for (int r = 0; r < W; ++r) {
          GgufSuperRank& gsr = gsrs[static_cast<size_t>(r)];
          if (gsr.cur_o0 >= gsr.n_off) continue;
          any_left = true;
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
          VX_CK(cudaSetDevice(Rk.dev));
          const int next_o0 = gsr.cur_o0 + gsr.cap;
          GgufSuperBatch next_sb;
          if (next_o0 < gsr.n_off) {
            next_sb = enqueue_super_chunk(r, next_o0, std::min(gsr.cap, gsr.n_off - next_o0), gsr.buf_idx ^ 1);
          }
          VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[gsr.buf_idx], 0));
          if (m.h_dn_is_nm && !gsr.cur_sb.nm_src.empty()) {
#if defined(CX_ARCH_PACK_BLACKWELL)
            if (Rk.cc_major >= 10) {
              for (size_t k = 0; k < gsr.cur_sb.nm_src.size(); ++k) {
                vx::arch::blackwell::bw_m5_mxfp4_transpose_nm(
                    gsr.cur_sb.nm_src[k], gsr.cur_sb.nm_ff[k], D_lat, gsr.cur_sb.nm_dst[k], nullptr, Rk.stream);
              }
            } else
#endif
            {
              kern::launch_m5_mxfp4_transpose_nm_batch(
                  gsr.cur_sb.nm_src.data(), gsr.cur_sb.nm_dst.data(), gsr.cur_sb.nm_ff.data(),
                  D_lat, static_cast<int>(gsr.cur_sb.nm_src.size()), Rk.stream);
            }
          }
          exec_gguf_super_batch(Rk, m, gsr.cur_sb.up, gsr.cur_sb.dn, gsr.cur_sb.st, gsr.cur_sb.crow, gsr.cur_sb.cw,
                                static_cast<int>(gsr.cur_sb.up.size()), static_cast<int>(gsr.cur_sb.crow.size()),
                                m.is_ragged ? &gsr.cur_sb.eff : nullptr, gsr.off_ftype_up);
          VX_CK(cudaEventRecord(Rk.stage_free[gsr.buf_idx], Rk.stream));
          gsr.cur_sb = std::move(next_sb);
          gsr.buf_idx ^= 1;
          gsr.cur_o0 = next_o0;
        }
      }

      // Pass 3: Join combined CPU super-chunk batch and accumulate into rank 0 (AllReduce broadcasts sum in Phase C!)
      if (super_cpu_guard.active) {
        (void)super_cpu_guard.wait();
        RankCtx& R0 = ranks[0];
        VX_CK(cudaSetDevice(R0.dev));
        for (int row0 = 0; row0 < S; row0 += R0.buf_rows) {
          const int rb = std::min(R0.buf_rows, S - row0);
          const size_t off = static_cast<size_t>(row0) * static_cast<size_t>(D_lat);
          const size_t n_el = static_cast<size_t>(rb) * static_cast<size_t>(D_lat);
          VX_CK(cudaMemcpyAsync(R0.d_z_norm, R0.h_cpu_z_out + off, n_el * sizeof(float),
                                cudaMemcpyHostToDevice, R0.stream));
          kern::launch_m5_add_inplace(R0.d_super_z_out + off, R0.d_z_norm, static_cast<int64_t>(n_el), R0.stream);
        }
      }
      if (prof_on) {
        VX_CK(cudaSetDevice(ranks[0].dev));
        VX_CK(cudaStreamSynchronize(ranks[0].stream));
        const double wall_ms = ms_since(prof_t0);
        prof.moe_exp += wall_ms;
        if (layer_idx == 1 || layer_idx == 20) {
          int max_ec = 0, act_e = 0;
          for (int e = 0; e < E; ++e) {
            if (e_cnt[static_cast<size_t>(e)] > 0) ++act_e;
            max_ec = std::max(max_ec, static_cast<int>(e_cnt[static_cast<size_t>(e)]));
          }
          std::fprintf(stderr,
                       "[m5-prof moe_super L=%d S=%d] wall=%.1fms up=%.1fms relu=%.1fms dn=%.1fms "
                       "(sub_calls=%d act_e=%d/%d max_ec=%d)\n",
                       layer_idx, S, wall_ms, dbg_up_ms, dbg_relu_ms, dbg_dn_ms, dbg_sub_calls, act_e, E, max_ec);
        }
      }
      return;
    }

    auto launch_super_sub = [&](RankCtx& Rk, int sub_ng, int sub_cells, int dn_rot_in,
                                const fitq1::Fitq1ExpertDesc* h_up_opt = nullptr,
                                const fitq1::Fitq1ExpertDesc* h_dn_opt = nullptr,
                                const int32_t* h_st_opt = nullptr) {
      fitq1::launch_m5_fitq1_moe_up(
          sub_ng, sub_cells, D_lat, layer_eff, false, false, false,
          Rk.d_fitq1_act_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
          Rk.d_super_z_i8, Rk.d_super_z_scale, Rk.d_super_z_sum, nullptr,
          Rk.d_exp_h, Rk.stream, nullptr, 0, false, h_up_opt, h_st_opt);
      fitq1::launch_m5_fitq1_moe_rot_a8(
          Rk.d_exp_h, Rk.d_fitq1_act_dn, Rk.d_exp_starts, sub_ng, sub_cells, layer_eff,
          true, clamp_c, Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum,
          Rk.d_exp_h_rot, Rk.stream, nullptr, dn_rot_in);
      fitq1::launch_m5_fitq1_moe_down(
          sub_ng, sub_cells, layer_eff, D_lat, false, false, true, false,
          Rk.d_fitq1_act_dn, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
          Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum, Rk.d_exp_h_rot,
          Rk.d_fitq1_cell_tmp, Rk.d_super_z_out, Rk.stream, nullptr, 0, 0, nullptr, h_dn_opt, h_st_opt);
    };

    auto exec_super_batch = [&](RankCtx& Rk, int dn_rot_in,
                                const std::vector<fitq1::Fitq1ExpertDesc>& d_up,
                                const std::vector<fitq1::Fitq1ExpertDesc>& d_dn,
                                const std::vector<int32_t>& starts, const std::vector<int32_t>& crow,
                                const std::vector<float>& cw, int ng, int n_cells) {
      if (ng <= 0 || n_cells <= 0) return;
      const int batch_cells_cap = Rk.max_cells_cap;
      int g0 = 0;
      while (g0 < ng) {
        int g1 = g0;
        const int c_base = starts[static_cast<size_t>(g0)];
        while (g1 < ng && (starts[static_cast<size_t>(g1 + 1)] - c_base) <= batch_cells_cap) ++g1;
        if (g1 == g0) {
          const int c_end = starts[static_cast<size_t>(g0 + 1)];
          for (int cb = c_base; cb < c_end; cb += batch_cells_cap) {
            const int cn = std::min(batch_cells_cap, c_end - cb);
            const int32_t sub_st[2] = {0, cn};
            upload_fitq1_meta_async(Rk, &d_up[static_cast<size_t>(g0)], &d_dn[static_cast<size_t>(g0)],
                                    sub_st, crow.data() + cb, cw.data() + cb, 1, cn);
            launch_super_sub(Rk, 1, cn, dn_rot_in,
                             &d_up[static_cast<size_t>(g0)], &d_dn[static_cast<size_t>(g0)], sub_st);
          }
          g0 = g0 + 1;
          continue;
        }
        const int sub_ng = g1 - g0;
        const int sub_cells = starts[static_cast<size_t>(g1)] - c_base;
        std::vector<int32_t> rel_st(static_cast<size_t>(sub_ng + 1));
        for (int i = 0; i <= sub_ng; ++i) {
          rel_st[static_cast<size_t>(i)] = starts[static_cast<size_t>(g0 + i)] - c_base;
        }
        upload_fitq1_meta_async(Rk, d_up.data() + g0, d_dn.data() + g0,
                                rel_st.data(), crow.data() + c_base, cw.data() + c_base, sub_ng, sub_cells);
        launch_super_sub(Rk, sub_ng, sub_cells, dn_rot_in, d_up.data() + g0, d_dn.data() + g0, rel_st.data());
        g0 = g1;
      }
    };

    const auto& ff = *mf->fitq();
    const int t_bucket = (S <= 2048) ? 2 : ((S <= 8192) ? 3 : 4);
    const size_t super_z_bytes = static_cast<size_t>(S) * static_cast<size_t>(D_lat) * sizeof(float);

    struct SuperStageBatch {
      std::vector<fitq1::Fitq1ExpertDesc> up, dn;
      std::vector<int32_t> st, crow;
      std::vector<float> cw;
      bool uses_d_stage = false;
    };
    struct SuperRankState {
      bool rec_t0 = false;
      int cap = 1;
      int n_off = 0;
      int cur_o0 = 0;
      int buf_idx = 0;
      int dn_rot_in = 0;
      int res_g0 = 0;
      std::vector<fitq1::Fitq1ExpertDesc> res_up, res_dn;
      std::vector<int32_t> res_st, res_row;
      std::vector<float> res_w;
      std::vector<int> gpu_off_les;
      std::vector<int> gpu_off_victim;
      std::vector<int> cpu_off_les;
      std::vector<fitq1_cpu::HostExpertDesc> cpu_descs;
      std::vector<int32_t> cpu_st;
      std::vector<int32_t> cpu_row;
      std::vector<float> cpu_w;
      SuperStageBatch cur_sb;
    };
    struct SuperCpuGuard {
      fitq1_cpu::Fitq1CpuPool* pool = nullptr;
      bool active = false;
      double wait() {
        if (!active || !pool) return 0.0;
        active = false;
        return pool->wait();
      }
      ~SuperCpuGuard() {
        if (active && pool) (void)pool->wait();
      }
    };

    // Guard declared AFTER rs so CPU workers always join before descriptor/cell vectors are destroyed!
    std::vector<SuperRankState> rs(static_cast<size_t>(W));
    SuperCpuGuard cpu_guard{cpu_pool.get(), false};

    auto enqueue_super_chunk = [&](int r, int o0, int ob, int buf_idx) -> SuperStageBatch {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const auto& gpu_off_les = rs[static_cast<size_t>(r)].gpu_off_les;
      const auto& gpu_off_victim = rs[static_cast<size_t>(r)].gpu_off_victim;
      SuperStageBatch sb;
      sb.up.reserve(static_cast<size_t>(ob));
      sb.dn.reserve(static_cast<size_t>(ob));
      sb.st.reserve(static_cast<size_t>(ob + 1));
      sb.st.push_back(0);
      for (int k = 0; k < ob; ++k) {
        const size_t gi = static_cast<size_t>(o0 + k);
        if (gi >= gpu_off_victim.size() || gpu_off_victim[gi] < 0) {
          sb.uses_d_stage = true;
          break;
        }
      }
      if (sb.uses_d_stage) {
        VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf_idx], 0));
      }
      bool synced_bounce = false;
      std::vector<int> unp_ks;
      uint64_t unp_bytes = 0;
      for (int k = 0; k < ob; ++k) {
        const int le = gpu_off_les[static_cast<size_t>(o0 + k)];
        if (!m.host_up(le) || !m.host_down(le)) {
          const size_t ule = static_cast<size_t>(le);
          unp_ks.push_back(k);
          unp_bytes += static_cast<uint64_t>(m.fitq1_up_meta[ule].blob_bytes + m.fitq1_dn_meta[ule].blob_bytes);
        }
      }
      const bool par_pack = (unp_ks.size() >= 2 && unp_bytes >= (4ULL << 20));
      if (par_pack) {
        VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
        synced_bounce = true;
        const int n_unp = static_cast<int>(unp_ks.size());
        const int pack_nt = std::min(4, n_unp);
        run_parallel_range(pack_nt, 0, n_unp, [&](int a, int b) {
          for (int idx = a; idx < b; ++idx) {
            const int k = unp_ks[static_cast<size_t>(idx)];
            const int le = gpu_off_les[static_cast<size_t>(o0 + k)];
            const size_t ule = static_cast<size_t>(le);
            uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
            uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
            pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, m.fitq1_up_meta[ule], hu);
            pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], m.fitq1_dn_meta[ule], hd);
          }
        });
      }
      int stage_k = 0;
      for (int k = 0; k < ob; ++k) {
        const size_t gi = static_cast<size_t>(o0 + k);
        const int le = gpu_off_les[gi];
        const int victim = (gi < gpu_off_victim.size()) ? gpu_off_victim[gi] : -1;
        const size_t ule = static_cast<size_t>(le);
        const auto& mu = m.fitq1_up_meta[ule];
        const auto& md = m.fitq1_dn_meta[ule];
        st.expert_miss_bytes += static_cast<uint64_t>(mu.blob_bytes + md.blob_bytes);
        uint8_t* du = (victim >= 0)
                          ? (m.d_up_slab + static_cast<size_t>(victim) * m.up_exp_bytes)
                          : (Rk.d_stage_up[buf_idx] + static_cast<size_t>(stage_k) * m.up_exp_bytes);
        uint8_t* dd = (victim >= 0)
                          ? (m.d_down_slab + static_cast<size_t>(victim) * m.down_exp_bytes)
                          : (Rk.d_stage_down[buf_idx] + static_cast<size_t>(stage_k) * m.down_exp_bytes);
        if (victim < 0) ++stage_k;
        const uint8_t* hu_src = m.host_up(le);
        const uint8_t* hd_src = m.host_down(le);
        if (hu_src && hd_src) {
          VX_CK(cudaMemcpyAsync(du, hu_src, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
          VX_CK(cudaMemcpyAsync(dd, hd_src, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
        } else {
          uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
          uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
          if (!par_pack) {
            if (!synced_bounce) {
              VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
              synced_bounce = true;
            }
            pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, mu, hu);
            pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], md, hd);
          }
          VX_CK(cudaMemcpyAsync(du, hu, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
          VX_CK(cudaMemcpyAsync(dd, hd, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
        }
        sb.up.push_back(make_fitq1_exp_desc(mu, du, m.fitq1_up_sign_in));
        sb.dn.push_back(make_fitq1_exp_desc(md, dd, nullptr));
        const int ge = m.e0 + le;
        const int b = e_off[static_cast<size_t>(ge)];
        const int cnt = e_cnt[static_cast<size_t>(ge)];
        for (int i = 0; i < cnt; ++i) {
          sb.crow.push_back(all_row[static_cast<size_t>(b + i)]);
          sb.cw.push_back(all_w[static_cast<size_t>(b + i)]);
        }
        sb.st.push_back(static_cast<int32_t>(sb.crow.size()));
      }
      VX_CK(cudaEventRecord(Rk.copy_done[buf_idx], Rk.copy_stream));
      return sb;
    };

    // Phase 1: Partition ALL ranks, kick off Chunk-0 DMA & launch VRAM-resident hits across ALL GPUs concurrently!
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      SuperRankState& srs = rs[static_cast<size_t>(r)];
      srs.dn_rot_in = m.fitq1_dn_uniform_rot_in;
      srs.cap = std::max(1, Rk.stage_slots_per_buf);
      const bool rank_cpu_hybrid = (rank_use_hyb[static_cast<size_t>(r)] != 0u);

      if (rank_cpu_hybrid) consume_moe_timing(Rk);
      srs.rec_t0 = rank_cpu_hybrid && !Rk.moe_timing_pending;

      VX_CK(cudaMemsetAsync(Rk.d_super_z_out, 0, super_z_bytes, Rk.stream));
      if (srs.rec_t0) VX_CK(cudaEventRecord(Rk.moe_t0, Rk.stream));

      std::vector<fitq1::Fitq1ExpertDesc> res_up, res_dn;
      std::vector<int32_t> res_st{0}, res_row;
      std::vector<float> res_w;
      std::vector<int> res_les;
      std::vector<int> off_les;
      off_les.reserve(static_cast<size_t>(m.E_l));

      for (int le = 0; le < m.E_l; ++le) {
        const int ge = m.e0 + le;
        const int cnt = e_cnt[static_cast<size_t>(ge)];
        if (cnt <= 0) continue;
        if (const uint8_t* du = m.dev_up(le)) {
          const size_t ule = static_cast<size_t>(le);
          res_up.push_back(make_fitq1_exp_desc(m.fitq1_up_meta[ule], du, m.fitq1_up_sign_in));
          res_dn.push_back(make_fitq1_exp_desc(m.fitq1_dn_meta[ule], m.dev_down(le), nullptr));
          res_les.push_back(le);
          const int b = e_off[static_cast<size_t>(ge)];
          for (int i = 0; i < cnt; ++i) {
            res_row.push_back(all_row[static_cast<size_t>(b + i)]);
            res_w.push_back(all_w[static_cast<size_t>(b + i)]);
          }
          res_st.push_back(static_cast<int32_t>(res_row.size()));
        } else {
          off_les.push_back(le);
        }
      }

      // Offload-aware CPU hybrid gate: when <= 32 experts are offloaded (e.g. high-residency 2x3090),
      // GPU streams them in ~1.5 ms — faster than waking CPU AVX2 across 4K..16K tokens!
      if (rank_cpu_hybrid && off_les.size() > 32) {
        std::stable_sort(off_les.begin(), off_les.end(), [&](int a, int b) {
          const int ca = e_cnt[static_cast<size_t>(m.e0 + a)];
          const int cb = e_cnt[static_cast<size_t>(m.e0 + b)];
          const int sa = ca * (m.host_up(a) != nullptr ? 2 : 1);
          const int sb = cb * (m.host_up(b) != nullptr ? 2 : 1);
          if (sa != sb) return sa > sb;
          return ca > cb;
        });
        const double split_f = (t_bucket == 2)
                                   ? pf_cpu_frac
                                   : ((t_bucket == 3) ? super_cpu_frac_lo : super_cpu_frac_hi);
        const int n_tot = static_cast<int>(off_les.size());
        const int n_cpu = std::clamp(static_cast<int>(std::llround(static_cast<double>(n_tot) * split_f)), 0, n_tot);
        const int n_gpu = n_tot - n_cpu;
        srs.gpu_off_les.assign(off_les.begin(), off_les.begin() + n_gpu);
        srs.cpu_off_les.assign(off_les.begin() + n_gpu, off_les.end());
        std::stable_sort(srs.cpu_off_les.begin(), srs.cpu_off_les.end(), [&](int a, int b) {
          return e_cnt[static_cast<size_t>(m.e0 + a)] > e_cnt[static_cast<size_t>(m.e0 + b)];
        });
      } else {
        if (off_les.size() <= 32) srs.rec_t0 = false;
        srs.gpu_off_les = std::move(off_les);
      }

      // Zero-Extra-DMA Prompt-Seeded VRAM LRU during Layer-First Super-Chunk prefill sweep!
      bool has_seed_promotes = false;
      if (m.lru_enabled && !det_mode()) {
        plan_prefill_lru_seed(m, S, res_les, srs.gpu_off_les, e_cnt, srs.gpu_off_victim, has_seed_promotes);
        if (has_seed_promotes) {
          VX_CK(cudaEventRecord(Rk.lru_compute_done, Rk.stream));
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.lru_compute_done, 0));
        }
      }

      srs.n_off = static_cast<int>(srs.gpu_off_les.size());
      if (srs.n_off > 0) {
        st.expert_misses += static_cast<uint64_t>(srs.n_off);
        srs.cur_sb = enqueue_super_chunk(r, 0, std::min(srs.cap, srs.n_off), 0);
      }
      srs.res_up = std::move(res_up);
      srs.res_dn = std::move(res_dn);
      srs.res_st = std::move(res_st);
      srs.res_row = std::move(res_row);
      srs.res_w = std::move(res_w);
      srs.res_g0 = 0;
    }

    // Round-robin resident sub-batch dispatch across ALL GPUs concurrently (prevents a full kMetaSlots ring on
    // Rank 0 from stalling Rank 1 during 100%-resident 16K/32K super-chunk sweeps!).
    for (;;) {
      bool any_res = false;
      for (int r = 0; r < W; ++r) {
        SuperRankState& srs = rs[static_cast<size_t>(r)];
        const int ng_tot = static_cast<int>(srs.res_up.size());
        if (srs.res_g0 >= ng_tot) continue;
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const int batch_cells_cap = Rk.max_cells_cap;
        const int g0 = srs.res_g0;
        int g1 = g0;
        const int c_base = srs.res_st[static_cast<size_t>(g0)];
        while (g1 < ng_tot && (srs.res_st[static_cast<size_t>(g1 + 1)] - c_base) <= batch_cells_cap) ++g1;
        if (g1 == g0) {
          const int c_end = srs.res_st[static_cast<size_t>(g0 + 1)];
          for (int cb = c_base; cb < c_end; cb += batch_cells_cap) {
            const int cn = std::min(batch_cells_cap, c_end - cb);
            const int32_t sub_st[2] = {0, cn};
            upload_fitq1_meta_async(Rk, &srs.res_up[static_cast<size_t>(g0)], &srs.res_dn[static_cast<size_t>(g0)],
                                    sub_st, srs.res_row.data() + cb, srs.res_w.data() + cb, 1, cn);
            launch_super_sub(Rk, 1, cn, srs.dn_rot_in,
                             &srs.res_up[static_cast<size_t>(g0)], &srs.res_dn[static_cast<size_t>(g0)], sub_st);
          }
          srs.res_g0 = g0 + 1;
        } else {
          const int sub_ng = g1 - g0;
          const int sub_cells = srs.res_st[static_cast<size_t>(g1)] - c_base;
          std::vector<int32_t> rel_st(static_cast<size_t>(sub_ng + 1));
          for (int i = 0; i <= sub_ng; ++i) {
            rel_st[static_cast<size_t>(i)] = srs.res_st[static_cast<size_t>(g0 + i)] - c_base;
          }
          upload_fitq1_meta_async(Rk, srs.res_up.data() + g0, srs.res_dn.data() + g0,
                                  rel_st.data(), srs.res_row.data() + c_base, srs.res_w.data() + c_base,
                                  sub_ng, sub_cells);
          launch_super_sub(Rk, sub_ng, sub_cells, srs.dn_rot_in,
                           srs.res_up.data() + g0, srs.res_dn.data() + g0, rel_st.data());
          srs.res_g0 = g1;
        }
        if (srs.res_g0 < ng_tot) {
          any_res = true;
        } else {
          MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
          if (m.lru_enabled && srs.n_off == 0) VX_CK(cudaEventRecord(Rk.stage_free[0], Rk.stream));
        }
      }
      if (!any_res) break;
    }

    // Phase 1.5: Submit first rank's CPU batch (if any) to overlap with ALL GPUs' resident + offloaded execution!
    int active_cpu_rank = -1;
    auto submit_super_cpu = [&](int r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      SuperRankState& srs = rs[static_cast<size_t>(r)];
      srs.cpu_descs.reserve(srs.cpu_off_les.size());
      srs.cpu_st.reserve(srs.cpu_off_les.size() + 1);
      srs.cpu_st.push_back(0);
      for (int le : srs.cpu_off_les) {
        srs.cpu_descs.push_back(make_fitq1_host_exp_desc(ff, m, le));
        const int ge = m.e0 + le;
        const int b = e_off[static_cast<size_t>(ge)];
        const int cnt = e_cnt[static_cast<size_t>(ge)];
        for (int i = 0; i < cnt; ++i) {
          srs.cpu_row.push_back(all_row[static_cast<size_t>(b + i)]);
          srs.cpu_w.push_back(all_w[static_cast<size_t>(b + i)]);
        }
        srs.cpu_st.push_back(static_cast<int32_t>(srs.cpu_row.size()));
      }
      st.expert_misses += static_cast<uint64_t>(srs.cpu_off_les.size());
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaEventSynchronize(Rk.z_d2h_done));
      Rk.z_d2h_pending = false;
      fitq1_cpu::BatchJob cjob{};
      cjob.experts = srs.cpu_descs.data();
      cjob.n_experts = static_cast<int>(srs.cpu_descs.size());
      cjob.starts = srs.cpu_st.data();
      cjob.cell_row = srs.cpu_row.data();
      cjob.cell_w = srs.cpu_w.data();
      cjob.n_cells = static_cast<int>(srs.cpu_row.size());
      cjob.z_i8 = Rk.h_cpu_z_i8;
      cjob.z_scale = Rk.h_cpu_z_scale;
      cjob.z_sum = Rk.h_cpu_z_sum;
      cjob.R = S;
      cjob.D_lat = D_lat;
      cjob.exp_ff = m.exp_ff;
      cjob.clamp_c = clamp_c;
      cjob.z_out = Rk.h_cpu_z_out;
      cjob.cell_out = nullptr;
      cpu_pool->submit(cjob);
      cpu_guard.active = true;
      active_cpu_rank = r;
    };
    for (int r = 0; r < W; ++r) {
      if (!rs[static_cast<size_t>(r)].cpu_off_les.empty()) {
        submit_super_cpu(r);
        break;
      }
    }

    // Phase 2: Interleaved double-buffered offloaded GPU chunks across ALL ranks concurrently!
    for (;;) {
      bool any_more = false;
      for (int r = 0; r < W; ++r) {
        SuperRankState& srs = rs[static_cast<size_t>(r)];
        if (srs.cur_o0 >= srs.n_off) continue;
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[srs.buf_idx], 0));
        exec_super_batch(Rk, srs.dn_rot_in, srs.cur_sb.up, srs.cur_sb.dn, srs.cur_sb.st, srs.cur_sb.crow, srs.cur_sb.cw,
                         static_cast<int>(srs.cur_sb.up.size()), static_cast<int>(srs.cur_sb.crow.size()));
        if (srs.cur_sb.uses_d_stage) {
          VX_CK(cudaEventRecord(Rk.stage_free[srs.buf_idx], Rk.stream));
        }
        const int next_o0 = srs.cur_o0 + srs.cap;
        SuperStageBatch next_sb;
        if (next_o0 < srs.n_off) {
          next_sb = enqueue_super_chunk(r, next_o0, std::min(srs.cap, srs.n_off - next_o0), srs.buf_idx ^ 1);
        }
        srs.cur_sb = std::move(next_sb);
        srs.cur_o0 = next_o0;
        srs.buf_idx ^= 1;
        if (srs.cur_o0 < srs.n_off) any_more = true;
      }
      if (!any_more) break;
    }

    // Phase 3: Record GPU timing, drain CPU jobs, and accumulate h_cpu_z_out -> d_super_z_out!
    for (int r = 0; r < W; ++r) {
      SuperRankState& srs = rs[static_cast<size_t>(r)];
      if (srs.rec_t0 && (!srs.cpu_off_les.empty() || srs.n_off > 0)) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaEventRecord(Rk.moe_t1, Rk.stream));
      }
    }
    while (active_cpu_rank >= 0) {
      const int r = active_cpu_rank;
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      SuperRankState& srs = rs[static_cast<size_t>(r)];
      const double t_cpu_ms = cpu_guard.wait();
      VX_CK(cudaSetDevice(Rk.dev));
      if (srs.rec_t0) {
        Rk.moe_timing_pending = true;
        Rk.moe_timing_bucket = t_bucket;
        Rk.moe_timing_cpu_ms = t_cpu_ms;
      }
      for (int row0 = 0; row0 < S; row0 += Rk.buf_rows) {
        const int rb = std::min(Rk.buf_rows, S - row0);
        const size_t off = static_cast<size_t>(row0) * static_cast<size_t>(D_lat);
        const size_t n_el = static_cast<size_t>(rb) * static_cast<size_t>(D_lat);
        VX_CK(cudaMemcpyAsync(Rk.d_z_norm, Rk.h_cpu_z_out + off, n_el * sizeof(float),
                              cudaMemcpyHostToDevice, Rk.stream));
        kern::launch_m5_add_inplace(Rk.d_super_z_out + off, Rk.d_z_norm, static_cast<int64_t>(n_el), Rk.stream);
      }
      active_cpu_rank = -1;
      for (int nr = r + 1; nr < W; ++nr) {
        if (!rs[static_cast<size_t>(nr)].cpu_off_les.empty()) {
          submit_super_cpu(nr);
          break;
        }
      }
    }
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      SuperRankState& srs = rs[static_cast<size_t>(r)];
      if (srs.rec_t0 && srs.cpu_off_les.empty() && srs.n_off > 0) {
        Rk.moe_timing_pending = true;
        Rk.moe_timing_bucket = t_bucket;
        Rk.moe_timing_cpu_ms = 0.0;
      }
      if (Rk.z_d2h_pending) {
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.z_d2h_done, 0));
        Rk.z_d2h_pending = false;
      }
    }

    if (prof_on) {
      VX_CK(cudaSetDevice(ranks[0].dev));
      VX_CK(cudaStreamSynchronize(ranks[0].stream));
      prof.moe_exp += ms_since(prof_t0);
    }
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
    std::vector<std::pair<float, int32_t>> buf;
    buf.reserve(static_cast<size_t>(W) * static_cast<size_t>(K_fetch));
    for (int i = 0; i < R; ++i) {
      buf.clear();
      for (int r = 0; r < W; ++r) {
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
                   std::vector<TopKRow>* topk_out = nullptr, bool is_mtp_draft = false,
                   std::vector<float>* conf_out = nullptr) {
    argmax_out.assign(static_cast<size_t>(n_rows), -1);
    if (conf_out) conf_out->assign(static_cast<size_t>(n_rows), 0.0f);
    if (want_logits && logits_out) {
      logits_out->resize(static_cast<size_t>(n_rows));
      for (int i = 0; i < n_rows; ++i) (*logits_out)[static_cast<size_t>(i)].resize(static_cast<size_t>(V));
    }
    const int eff_topk = (!want_logits && top_k > 0 && topk_out != nullptr) ? std::min(top_k, kMaxGpuTopK) : 0;
    if (eff_topk > 0) topk_out->resize(static_cast<size_t>(n_rows));

    const bool det = det_mode();
    const bool want_se = (conf_out != nullptr && eff_topk == 0);
    bool any_pen_all = false;
    if (!want_logits && shapes) {
      for (int i = 0; i < n_rows; ++i) {
        if (shapes[i].has_penalties()) { any_pen_all = true; break; }
      }
    }
    const bool fused_only = !want_logits && eff_topk == 0 && !any_pen_all &&
                            ((is_mtp_draft && draft_lm_enabled) || can_use_fused_lm_argmax(1, false));
    const int chunk_cap = fused_only ? kLl8MaxRows : std::min(ranks[0].logits_rows_cap, kLl8MaxRows);
    for (int r0 = 0; r0 < n_rows; r0 += chunk_cap) {
      const int rb = std::min(chunk_cap, n_rows - r0);
      bool any_mask = false, any_pen = false;
      if (!want_logits && shapes) prepare_gpu_shapes(shapes, rb, r0, any_mask, any_pen);
      const bool need_topk_or_pen = !want_logits && (eff_topk > 0 || any_pen);
      const bool use_draft_q4 = is_mtp_draft && draft_lm_enabled && !want_logits && !any_pen && (rb <= kLl8MaxRows);

      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (any_mask) upload_rank_mask_slice(Rk, rb);
        if (any_pen) {
          VX_CK(cudaMemcpyAsync(Rk.d_pen_desc, h_pen_pinned,
                                static_cast<size_t>(rb) * sizeof(kern::M5PenaltyDesc),
                                cudaMemcpyHostToDevice, Rk.stream));
        }
        if (prof_on && r == 0) prof_begin();
        const float* h_ptr = h_in_per_rank[r] + static_cast<size_t>(r0) * D;
        const uint32_t* mw = any_mask ? Rk.d_mask_words : nullptr;
        const int ms = any_mask ? mask_stride_words : 0;
        float* blk_se = want_se ? Rk.d_lm_blk_se : nullptr;
        float* arg_se = want_se ? Rk.d_argmax_se : nullptr;
        bool fused_lm_ok = false;
        if (use_draft_q4) {
          prepare_draft_lm_input(Rk, h_ptr, rb);
          if (eff_topk > 0) {
            fused_lm_ok = fitq1::launch_m5_fitq1_q4_draft_lm_logits(
                Rk.draft_lm.d_q4, Rk.draft_lm.d_sblk, Rk.draft_lm.d_ids,
                Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale,
                rb, Rk.draft_lm.V_draft, D, Rk.d_logits, Rk.stream);
            if (fused_lm_ok) {
              kern::launch_m5_logits_topk(Rk.d_logits, rb, Rk.draft_lm.V_draft, Rk.v0, eff_topk, mw, ms,
                                          Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream, Rk.draft_lm.d_ids);
            }
          } else {
            fused_lm_ok = fitq1::launch_m5_fitq1_q4_draft_lm_argmax(
                Rk.draft_lm.d_q4, Rk.draft_lm.d_sblk, Rk.draft_lm.d_ids,
                Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, rb, Rk.draft_lm.V_draft, D,
                Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream,
                mw, ms, blk_se, arg_se);
          }
        }
        if (!fused_lm_ok && !want_logits && !need_topk_or_pen && rb <= kLl8MaxRows) {
          if (Rk.lm_head.fitq1_kind == 0 && Rk.lm_head.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
            fused_lm_ok = kern::launch_m5_lm_head_q8_0_argmax(
                Rk.lm_head.ptr, h_ptr, rb, Rk.V_l, Rk.v0, D, cfg.exact_mode, Rk.d_q8_x,
                Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream,
                mw, ms, blk_se, arg_se);
          } else if (Rk.lm_head.fitq1_kind == 2 && Rk.lm_head.fitq1_rot_out == 1 && (D & 15) == 0) {
            prepare_fitq1_input(Rk, Rk.lm_head, h_ptr, rb, false);
            const bool lm_a16 = fitq1_mat_uses_a16(Rk.lm_head);
            fused_lm_ok = fitq1::launch_m5_fitq1_plain8_lm_argmax(
                static_cast<const uint8_t*>(Rk.lm_head.ptr), Rk.lm_head.fitq1_s_row,
                Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
                rb, Rk.V_l, Rk.v0, D, lm_a16,
                Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream,
                mw, ms, blk_se, arg_se);
          }
        }
        if (!fused_lm_ok) {
          run_linear_mat(Rk, Rk.lm_head, h_ptr, Rk.d_logits, rb, Rk.V_l, D, D, Rk.V_l, false, det);
          if (any_pen) {
            kern::launch_m5_apply_logit_penalties(Rk.d_logits, rb, Rk.V_l, Rk.v0, Rk.d_pen_desc, Rk.stream);
          }
          if (eff_topk > 0) {
            kern::launch_m5_logits_topk(Rk.d_logits, rb, Rk.V_l, Rk.v0, eff_topk, mw, ms,
                                        Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream);
          } else {
            kern::launch_m5_argmax(Rk.d_logits, rb, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                   Rk.stream, mw, ms, arg_se);
          }
        }
        if (prof_on && r == 0) prof_end(prof.lm_head);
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
          if (want_se) {
            VX_CK(cudaMemcpyAsync(Rk.h_argmax_se, Rk.d_argmax_se, static_cast<size_t>(rb) * sizeof(float),
                                  cudaMemcpyDeviceToHost, Rk.stream));
          }
        }
        if (want_logits && logits_out) {
          for (int i = 0; i < rb; ++i) {
            float* dst = (*logits_out)[static_cast<size_t>(r0 + i)].data() + Rk.v0;
            VX_CK(cudaMemcpyAsync(dst, Rk.d_logits + static_cast<size_t>(i) * Rk.V_l,
                                  static_cast<size_t>(Rk.V_l) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
          }
        }
      }
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
      ll8_eager_pending = false;
      if (eff_topk > 0) {
        merge_global_topk_rows(rb, eff_topk, eff_topk, r0, *topk_out, argmax_out);
        if (conf_out) {
          for (int i = 0; i < rb; ++i) {
            const TopKRow& tk = (*topk_out)[static_cast<size_t>(r0 + i)];
            if (!tk.vals.empty() && std::isfinite(tk.vals[0])) {
              double z = 0.0;
              const double v0 = static_cast<double>(tk.vals[0]);
              for (float fv : tk.vals) {
                if (std::isfinite(fv)) z += std::exp(static_cast<double>(fv) - v0);
              }
              (*conf_out)[static_cast<size_t>(r0 + i)] =
                  (std::isfinite(z) && z >= 1.0) ? static_cast<float>(std::clamp(1.0 / z, 0.0, 1.0)) : 0.0f;
            }
          }
        }
      } else {
        for (int i = 0; i < rb; ++i) {
          float best_v = -std::numeric_limits<float>::infinity();
          int32_t best_id = V;
          for (int r = 0; r < W; ++r) {
            const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
            const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
            if (id >= 0 && (best_id >= V || v > best_v || (v == best_v && id < best_id))) {
              best_v = v;
              best_id = id;
            }
          }
          argmax_out[static_cast<size_t>(r0 + i)] = (best_id < V) ? best_id : -1;
          if (conf_out) {
            double z_sum = 0.0;
            if (best_id < V && std::isfinite(best_v)) {
              for (int r = 0; r < W; ++r) {
                const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
                const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
                const float se = ranks[static_cast<size_t>(r)].h_argmax_se[i];
                if (id >= 0 && std::isfinite(v) && std::isfinite(se) && se > 0.0f) {
                  z_sum += static_cast<double>(se) * std::exp(static_cast<double>(v) - static_cast<double>(best_v));
                }
              }
            }
            (*conf_out)[static_cast<size_t>(r0 + i)] =
                (best_id < V && std::isfinite(z_sum) && z_sum >= 1.0)
                    ? static_cast<float>(std::clamp(1.0 / z_sum, 0.0, 1.0))
                    : 0.0f;
          }
        }
      }
    }
  }

  void trace_streams_row0(const char* tag) {
    if (!trace_on) return;
    RankCtx& R0 = ranks[0];
    VX_CK(cudaSetDevice(R0.dev));
    kern::launch_m5_stream_trace(R0.d_streams, D, R0.d_trace7, R0.stream);
    float h7[7] = {};
    VX_CK(cudaMemcpyAsync(h7, R0.d_trace7, sizeof(h7), cudaMemcpyDeviceToHost, R0.stream));
    VX_CK(cudaStreamSynchronize(R0.stream));
    std::printf("[m5-trace] %-7s s_l2=[%.4f, %.4f, %.4f] s0_head4=[%.6f, %.6f, %.6f, %.6f]\n",
                tag, h7[0], h7[1], h7[2], h7[3], h7[4], h7[5], h7[6]);
    std::fflush(stdout);
  }

  // Emits WideResWrite(wr, u1, u2) fused with next_l's input [Dual]Read_RMSNorm (or final readout if next_l == n_layer).
  void enqueue_wide_res_write_and_next(RankCtx& Rk, const WideResWeights& wr,
                                       const float* u1, const float* u2,
                                       int next_l, int R, bool* out_next_q8_ready = nullptr) {
    if (out_next_q8_ready) *out_next_q8_ready = false;
    const bool allow_fuse_q8 = (out_next_q8_ready != nullptr) && !det_mode() && !cfg.exact_mode &&
                               kern::m5_q8_dp4a_active_for_r(R) && ((D & 31) == 0) && (D <= 8192) &&
                               (Rk.d_q8_x != nullptr) && kern::m5_hopper_fuse_q8_enabled();
    if (next_l < hp.n_layer) {
      const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
      const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
      const DevMatrix& next_first = nlw.is_gdp ? (nlw.gdp.qkv_gate_fused || nlw.gdp.qkv_fused ? nlw.gdp.qkv_w : nlw.gdp.attn_q)
                                               : nlw.mqa.attn_q;
      const bool next_is_q8 = allow_fuse_q8 && next_first.fitq1_kind == 0 &&
                              next_first.type == static_cast<uint32_t>(GgmlType::Q8_0);
      if (nlw.ffn_kind == model::FfnKind::MoE) {
        if (next_is_q8) {
          kern::launch_m5_wide_res_write_dual_read_rmsnorm_q8(
              Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
              wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
              nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
              nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm,
              rms_eps, Rk.d_x_mix, Rk.d_x_sc, Rk.d_q8_x, R, D, Rk.stream);
          *out_next_q8_ready = true;
        } else {
          kern::launch_m5_wide_res_write_dual_read_rmsnorm(
              Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
              wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
              nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
              nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm,
              rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
        }
      } else {
        if (next_is_q8) {
          kern::launch_m5_wide_res_write_read_rmsnorm_q8(
              Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
              wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
              nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
              rms_eps, Rk.d_x_mix, Rk.d_q8_x, R, D, Rk.stream);
          *out_next_q8_ready = true;
        } else {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
              wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
              nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
              rms_eps, Rk.d_x_mix, R, D, Rk.stream);
        }
      }
    } else {
      const bool lm_is_q8 = allow_fuse_q8 && Rk.lm_head.fitq1_kind == 0 &&
                            Rk.lm_head.type == static_cast<uint32_t>(GgmlType::Q8_0);
      if (lm_is_q8) {
        kern::launch_m5_wide_res_write_read_rmsnorm_q8(
            Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
            Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm,
            rms_eps, Rk.d_h_final, Rk.d_q8_x, R, D, Rk.stream);
        *out_next_q8_ready = true;
      } else {
        kern::launch_m5_wide_res_write_read_rmsnorm(
            Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
            Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm,
            rms_eps, Rk.d_h_final, R, D, Rk.stream);
      }
    }
  }

  // ---- MTP KV-Only Warmup (CUDA-Graph-accelerated for commit_chains & decode, eager fallback for prefill!) ----
  void mtp_warmup_kv_pairs_graph(FastPassKind gkind, const std::vector<int32_t>& tokens,
                                 const std::vector<int32_t>& slot_ids,
                                 const std::vector<int32_t>& mtp_pos_ids) {
    const int R = static_cast<int>(tokens.size());
    if (!mtp_mf || R <= 0) return;
    if (warmup_h2d_inflight) {
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].warmup_h2d_done));
      }
      warmup_h2d_inflight = false;
    }
    const GraphKey key{static_cast<int>(gkind), R, 0, 0, 0, 0, 0};
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
      GraphEntry entry{};
      const bool det = det_mode();
      try {
        for (int r = 0; r < W; ++r) {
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
                                      Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, 1, 0, mtp_kv_mode, Rk.stream,
                                      Rk.d_mtp_kv_k_scale, Rk.d_mtp_kv_v_scale);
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
        for (int r = 0; r < W; ++r) {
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
      decode_token_embedding_row(tokens[static_cast<size_t>(i)], h_warmup_emb_pinned + static_cast<size_t>(i) * D);
    }
    int32_t* wm_sids = h_warmup_meta_pinned;
    int32_t* wm_pids = h_warmup_meta_pinned + kLl8MaxRows;
    std::memcpy(wm_sids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    std::memcpy(wm_pids, mtp_pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    const size_t emb_bytes = static_cast<size_t>(R) * D * sizeof(float);
    const GraphEntry& entry = it->second;
    for (int r = 0; r < W; ++r) {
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
                           const float* const* h_prev_per_rank,
                           const std::vector<vision::VisionSpan>* vision_spans = nullptr,
                           int tok_off = 0) {
    if (!mtp_mf || tokens.empty()) return;
    const int R = static_cast<int>(tokens.size());
    gather_embeddings_to_gpus(tokens, vision_spans, tok_off);
    for (int r = 0; r < W; ++r) {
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
                                Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, 1, 0, mtp_kv_mode, Rk.stream,
                                Rk.d_mtp_kv_k_scale, Rk.d_mtp_kv_v_scale);
    }
  }

  // ---- Unified Trunk Forward Pass (Decode, Verify, or Prefill chunk) ----
  enum class RunMode { Decode, Verify, Prefill };

  void run_trunk_chunk(RunMode mode, const std::vector<int32_t>& tokens,
                       const std::vector<int32_t>& slot_ids, const std::vector<int32_t>& pos_ids,
                       const std::vector<int32_t>& chain_slots, const std::vector<int32_t>& chain_offs,
                       const std::vector<int32_t>& chain_lens, int pf_slot, int pf_pos0,
                       const std::vector<vision::VisionSpan>* vision_spans = nullptr,
                       int tok_off = 0) {
    const int R = static_cast<int>(tokens.size());
    int max_kv_len = 1;
    for (int32_t p : pos_ids) max_kv_len = std::max(max_kv_len, p + 1);

    gather_embeddings_to_gpus(tokens, vision_spans, tok_off);

    const int n_chains = static_cast<int>(chain_slots.size());
    begin_ll8_pass();
    for (int r = 0; r < W; ++r) {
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
      kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
    }
    trace_streams_row0("embed");

    bool next_attn_ready = false;
    bool final_ready = false;
    for (int l = 0; l < hp.n_layer; ++l) {
      const bool is_gdp = ranks[0].layers[static_cast<size_t>(l)].is_gdp;
      const model::FfnKind fk = ranks[0].layers[static_cast<size_t>(l)].ffn_kind;

      // 1. Wide Residual Reader(s) from streams_pre (skipped when fused with previous layer's WideResWrite!)
      if (!next_attn_ready) {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == 0) prof_begin();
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
          if (prof_on && r == 0) prof_end(prof.wide_res);
        }
      }
      next_attn_ready = false;

      // 1.5 Shortcut-MoE Prelaunch: d_x_sc is already ready BEFORE GDP/MQA!
      // Launching router + routed_down + rot_a8 + z_d2h here overlaps CPU-Hybrid MoE AND PCIe miss DMA
      // with the entire GDP/MQA mixer + WideResWriteRead + Shared Expert!
      ScPrelaunchState sc_pre{};
      if (fk == model::FfnKind::MoE && can_prelaunch_sc_moe(l)) {
        prelaunch_shortcut_moe(R, l, sc_pre);
      }

      // 2. Mixer (GDP or Sparse MQA+DSA)
      const bool det = det_mode();
      const bool eager_mixer_can_fuse =
          (W > 1) && (R <= kLl8MaxRows) &&
          ((fk != model::FfnKind::None)
               ? plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R).is_fused()
               : plan_fused_ar((l + 1 < hp.n_layer && ffn_kinds[static_cast<size_t>(l + 1)] == model::FfnKind::MoE)
                                   ? M5CollectiveOp::WideResDualNorm
                                   : M5CollectiveOp::WideResSingleNorm,
                               R).is_fused());
      if (is_gdp) {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const GdpLayerWeights& g = lw.gdp;
          const int conv_C = Rk.H_l * 704;

          if (prof_on && r == 0) prof_begin();
          run_gdp_projs(Rk, g, R, conv_C, det);
          if (prof_on && r == 0) prof_end(prof.gdp_proj);

          if (prof_on && r == 0) prof_begin();
          if (mode == RunMode::Decode) {
            kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                            n_gdp, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, 1, n_gdp, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R);
          } else if (mode == RunMode::Verify) {
            kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_qkv_ver,
                                            Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, kMaxVerifyChain, n_gdp, lw.mixer_idx, conv_C,
                                            Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, Rk.d_gdp_ver_replay, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, kMaxVerifyChain, n_gdp, lw.mixer_idx, false, Rk.d_u_gdp, Rk.stream, R);
          } else {  // Prefill (single slot pf_slot, R tokens)
            float* conv_slot = Rk.d_gdp_conv + (static_cast<size_t>(pf_slot) * n_gdp + lw.mixer_idx) * 3 * conv_C;
            kern::launch_m5_gdp_conv_prefill(Rk.d_qkv, g.conv_w, conv_slot, R, conv_C, Rk.d_qkv_conv, Rk.stream);
            if (R > 8 && !det && kern::m5_gdp_wy_tc_supported()) {
              ensure_wy_scratch(Rk, R);
              float* S_slot = Rk.d_gdp_S + (static_cast<size_t>(pf_slot) * n_gdp + lw.mixer_idx) * Rk.H_l * 64 * 128;
              kern::launch_m5_gdp_prefill_wy(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                             g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min,
                                             R, Rk.H_l, S_slot, Rk.d_wy_ws, Rk.d_u_gdp, Rk.stream);
            } else {
              kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                              g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                              Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                              1, R, n_gdp, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R);
            }
          }
          if (prof_on && r == 0) prof_end(prof.gdp_ssm);

          if (prof_on && r == 0) prof_begin();
          run_linear_mat(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, D, Rk.H_l * 64, Rk.H_l * 64, D, false, det);
          if (prof_on && r == 0) prof_end(prof.gdp_proj);
        }
        if (!eager_mixer_can_fuse) {
          allreduce_ar_buf(static_cast<int64_t>(R) * D);
        }
      } else {
        run_mqa_dsa(R, max_kv_len, mode == RunMode::Prefill, pf_slot, pf_pos0, n_mqa, l, false,
                    /*skip_ar=*/eager_mixer_can_fuse);
      }

      // 3. Mixer Wide Residual Writer fused with FFN Reader (or next layer / final readout if FfnKind::None!)
      bool mixer_fused_done = false;
      if (eager_mixer_can_fuse) {
        mixer_fused_done = (fk != model::FfnKind::None)
                               ? try_eager_fused_ar_wide_res_to_ffn(l, R)
                               : try_eager_fused_ar_wide_res_to_next(l, false, R);
        if (!mixer_fused_done) {
          allreduce_ar_buf(static_cast<int64_t>(R) * D);
        }
      }
      if (!mixer_fused_done) {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == 0) prof_begin();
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
          if (prof_on && r == 0) prof_end(prof.wide_res);
        }
      }
      if (fk == model::FfnKind::None) {
        if (l + 1 < hp.n_layer) next_attn_ready = true;
        else final_ready = true;
      }

      // 4. FFN (None, DenseReLU2, or Latent Shortcut MoE)
      if (fk == model::FfnKind::DenseReLU2) {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == 0) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          run_clamped_mlp(Rk, lw.dense.ffn_up, lw.dense.ffn_down, Rk.d_x_ffn, Rk.d_ar_buf, R, Rk.F_l, det);
          if (prof_on && r == 0) prof_end(prof.dense_ffn);
        }
        if (!try_eager_fused_ar_wide_res_to_next(l, true, R)) {
          allreduce_ar_buf(static_cast<int64_t>(R) * D);
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            if (prof_on && r == 0) prof_begin();
            const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
            enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
            if (prof_on && r == 0) prof_end(prof.wide_res);
          }
        }
        if (l + 1 < hp.n_layer) next_attn_ready = true;
        else final_ready = true;
      } else if (fk == model::FfnKind::MoE) {
        run_latent_moe(R, l, false, sc_pre.active ? &sc_pre : nullptr);
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == 0) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
          if (prof_on && r == 0) prof_end(prof.wide_res);
        }
        if (l + 1 < hp.n_layer) next_attn_ready = true;
        else final_ready = true;
      }

      if (trace_on) {
        const std::string tag = std::format("blk.{}", l);
        trace_streams_row0(tag.c_str());
      }
    }

    // 5. Final Readout -> d_h_final [R, D] (skipped when already fused with last layer's WideResWrite!)
    if (!final_ready) {
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                              Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                              Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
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

  // ---- Zero-PCIe-Overhead VRAM-Resident Layer-First Super-Chunk Trunk Prefill ----
  // Processes S <= super_chunk_cap tokens (up to 16K) layer-by-layer with WideRes d_streams[S, 3, D]
  // resident in VRAM: each MoE layer sweeps offloaded experts ONCE across all S tokens (cutting PCIe
  // traffic 2x-16x!) while Mixer/Dense/Shared micro-chunks reuse all existing [buf_rows] scratch buffers.
  // Leaves final WideRes streams in Rk.d_streams [0..S, 3, D] for fast last-token or micro-chunk readout.
  void run_trunk_prefill_layer_first(int pf_slot, int pf_pos0, const std::vector<int32_t>& tokens,
                                     const std::vector<vision::VisionSpan>* vision_spans = nullptr,
                                     int tok_off = 0) {
    const int S = static_cast<int>(tokens.size());
    if (S <= 0) return;
    const int chunk = cfg.prefill_chunk;
    const bool step_cpu_hybrid = cpu_hybrid_enabled && !det_mode();

    // Pre-build reusable slot/position arrays (zero per-layer allocations)
    std::vector<int32_t> slot_buf(static_cast<size_t>(std::min(chunk, S)), pf_slot);
    std::vector<int32_t> pos_buf(static_cast<size_t>(S));
    for (int i = 0; i < S; ++i) pos_buf[static_cast<size_t>(i)] = pf_pos0 + i;

    begin_ll8_pass();

    // 0. Initialize d_streams[0..S, 3, D] in micro-chunks using existing [buf_rows, D] d_emb
    for (int m0 = 0; m0 < S; m0 += chunk) {
      const int mb = std::min(chunk, S - m0);
      std::vector<int32_t> c_toks(tokens.begin() + m0, tokens.begin() + m0 + mb);
      gather_embeddings_to_gpus(c_toks, vision_spans, tok_off + m0);
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams + static_cast<size_t>(m0) * 3 * D, mb, D, Rk.stream);
      }
    }

    // 1. Layer-first forward pass across all trunk layers
    // Helper: runs Phase C (Shared Expert + combined AllReduce + routed_up) for MoE layer `prev_l` on micro-chunk [m0, m0+mb).
    auto run_moe_phase_c_prep = [&](int prev_l, int m0, int mb) {
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const LayerWeights& plw = Rk.layers[static_cast<size_t>(prev_l)];
        const MoeLayerWeights& pm = plw.moe;
        float* d_s = Rk.d_streams + static_cast<size_t>(m0) * 3 * D;

        if (prof_on && r == 0) prof_begin();
        kern::launch_m5_wide_res_read_rmsnorm(
            d_s,
            plw.ffn_wr.read_w[0], plw.ffn_wr.read_w[1], plw.ffn_wr.read_w[2],
            pm.ffn_norm, rms_eps, Rk.d_x_ffn, mb, D, Rk.stream);
        if (prof_on && r == 0) prof_end(prof.wide_res);

        if (prof_on && r == 0) prof_begin();
        run_clamped_mlp(Rk, pm.sh_up, pm.sh_down, Rk.d_x_ffn, Rk.d_ar_buf + static_cast<size_t>(mb) * D_lat,
                        mb, Rk.SF_l, false);
        if (prof_on && r == 0) prof_end(prof.moe_shared);

        if (W > 1) {
          VX_CK(cudaMemcpyAsync(Rk.d_ar_buf,
                                Rk.d_super_z_out + static_cast<size_t>(m0) * static_cast<size_t>(D_lat),
                                static_cast<size_t>(mb) * static_cast<size_t>(D_lat) * sizeof(float),
                                cudaMemcpyDeviceToDevice, Rk.stream));
        }
      }
      if (W > 1) {
        allreduce_ar_buf(static_cast<int64_t>(mb) * (D_lat + D));
      }
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const MoeLayerWeights& pm = Rk.layers[static_cast<size_t>(prev_l)].moe;
        const float* z_ptr = (W > 1)
                                 ? Rk.d_ar_buf
                                 : (Rk.d_super_z_out + static_cast<size_t>(m0) * static_cast<size_t>(D_lat));
        if (prof_on && r == 0) prof_begin();
        kern::launch_m5_rmsnorm(z_ptr, pm.routed_norm, rms_eps, Rk.d_z_norm, mb, D_lat, Rk.stream);
        run_linear_mat(Rk, pm.routed_up, Rk.d_z_norm, Rk.d_u_routed, mb, D, D_lat, D_lat, D, false, false);
        if (prof_on && r == 0) prof_end(prof.moe_exp);
      }
    };

    std::vector<uint8_t> rank_use_hyb(static_cast<size_t>(W), 0u);
    int prev_moe_layer = -1;
    for (int l = 0; l < hp.n_layer; ++l) {
      const bool is_gdp = ranks[0].layers[static_cast<size_t>(l)].is_gdp;
      const model::FfnKind fk = ranks[0].layers[static_cast<size_t>(l)].ffn_kind;
      if (fk == model::FfnKind::MoE) {
        for (int r = 0; r < W; ++r) {
          const MoeLayerWeights& m = ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(l)].moe;
          rank_use_hyb[static_cast<size_t>(r)] = (step_cpu_hybrid && m.is_fitq1 && m.n_res < m.E_l) ? 1u : 0u;
        }
      }

      // Phase A: Micro-chunk [fused Phase C(prev_moe_layer) -> WideResWrite+Read] + Mixer + Router/z_i8 + Dense FFN
      for (int m0 = 0; m0 < S; m0 += chunk) {
        const int mb = std::min(chunk, S - m0);
        const int pos0 = pf_pos0 + m0;
        const bool is_last_mc = (m0 + mb == S);

        // If the preceding layer was MoE, finish its Phase C now and fuse its WideResWrite into this layer's A1 read!
        if (prev_moe_layer >= 0) {
          run_moe_phase_c_prep(prev_moe_layer, m0, mb);
        }

        // Upload micro-chunk metadata when consumed by MQA+DSA or GDP chain kernel (mb <= 8 or sm_<75 fallback)
        {
          const int32_t ch_s = pf_slot, ch_o = 0, ch_l = mb;
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            if (!is_gdp) {
              VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, slot_buf.data(), static_cast<size_t>(mb) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, Rk.stream));
              VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pos_buf.data() + m0, static_cast<size_t>(mb) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, Rk.stream));
            } else if (mb <= 8 || !kern::m5_gdp_wy_tc_supported()) {
              VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, &ch_s, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
              VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, &ch_o, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
              VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, &ch_l, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
            }
          }
        }

        // A1. [Optional fused prev MoE WideResWrite] + Read streams_pre -> d_x_mix (+ d_x_sc, router_topk, routed_down, rot_a8 & async D2H)
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;
          float* d_s = Rk.d_streams + static_cast<size_t>(m0) * 3 * D;

          if (prof_on && r == 0) prof_begin();
          if (prev_moe_layer >= 0) {
            const WideResWeights& pwr = Rk.layers[static_cast<size_t>(prev_moe_layer)].ffn_wr;
            const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(mb) * D_lat;
            if (fk == model::FfnKind::MoE) {
              kern::launch_m5_wide_res_write_dual_read_rmsnorm(
                  d_s,
                  pwr.ret_w[0], pwr.ret_w[1], pwr.ret_w[2],
                  pwr.write_w[0], pwr.write_w[1], pwr.write_w[2],
                  Rk.d_u_routed, u_sh,
                  lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                  lw.sc_read_w[0], lw.sc_read_w[1], lw.sc_read_w[2], lw.moe.sc_norm,
                  rms_eps, Rk.d_x_mix, Rk.d_x_sc, mb, D, Rk.stream);
            } else {
              kern::launch_m5_wide_res_write_read_rmsnorm(
                  d_s,
                  pwr.ret_w[0], pwr.ret_w[1], pwr.ret_w[2],
                  pwr.write_w[0], pwr.write_w[1], pwr.write_w[2],
                  Rk.d_u_routed, u_sh,
                  lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                  rms_eps, Rk.d_x_mix, mb, D, Rk.stream);
            }
          } else if (fk == model::FfnKind::MoE) {
            kern::launch_m5_wide_res_dual_read_rmsnorm(
                d_s,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                lw.sc_read_w[0], lw.sc_read_w[1], lw.sc_read_w[2], lw.moe.sc_norm,
                rms_eps, Rk.d_x_mix, Rk.d_x_sc, mb, D, Rk.stream);
          } else {
            kern::launch_m5_wide_res_read_rmsnorm(
                d_s,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                rms_eps, Rk.d_x_mix, mb, D, Rk.stream);
          }
          if (prof_on && r == 0) prof_end(prof.wide_res);

          if (fk == model::FfnKind::MoE) {
            const MoeLayerWeights& m = lw.moe;
            if (r == 0) {
              if (prof_on) prof_begin();
              run_linear_mat(Rk, m.gate_inp, Rk.d_x_sc, Rk.d_router_logits, mb, m.n_expert, D, D, m.n_expert, false, false, false, false);
              kern::launch_m5_router_topk(Rk.d_router_logits, m.exp_bias, mb, m.n_expert, K_top,
                                          bias_in_logits, weights_norm, routed_scale,
                                          Rk.d_top_ids, Rk.d_top_w, Rk.stream);
              VX_CK(cudaMemcpyAsync(Rk.h_top_ids + static_cast<size_t>(m0) * K_top, Rk.d_top_ids,
                                    static_cast<size_t>(mb) * K_top * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, Rk.stream));
              VX_CK(cudaMemcpyAsync(Rk.h_top_w + static_cast<size_t>(m0) * K_top, Rk.d_top_w,
                                    static_cast<size_t>(mb) * K_top * sizeof(float),
                                    cudaMemcpyDeviceToHost, Rk.stream));
              if (is_last_mc) VX_CK(cudaEventRecord(Rk.router_done, Rk.stream));
              if (prof_on) prof_end(prof.moe_route);
            }

            if (prof_on && r == 0) prof_begin();
            if (m.is_fitq1) {
              run_linear_mat(Rk, m.routed_down, Rk.d_x_sc, Rk.d_z_in, mb, D_lat, D, D, D_lat, false, false);
              int8_t* zi8_dst = Rk.d_super_z_i8 + static_cast<size_t>(m0) * static_cast<size_t>(D_lat);
              float* zsc_dst = Rk.d_super_z_scale + m0;
              int32_t* zsu_dst = Rk.d_super_z_sum + m0;
              fitq1::launch_m5_fitq1_rot_a8(Rk.d_z_in, m.fitq1_up_sign_in, mb, D_lat, m.fitq1_up_rot_in,
                                            false, 0.0f, zi8_dst, zsc_dst, zsu_dst, Rk.d_z_rot_f32, Rk.stream);
              if (rank_use_hyb[static_cast<size_t>(r)] != 0u) {
                VX_CK(cudaEventRecord(Rk.z_rot_done, Rk.stream));
                VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.z_rot_done, 0));
                VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_i8 + static_cast<size_t>(m0) * static_cast<size_t>(D_lat), zi8_dst,
                                      static_cast<size_t>(mb) * static_cast<size_t>(D_lat),
                                      cudaMemcpyDeviceToHost, Rk.copy_stream));
                VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_scale + m0, zsc_dst, static_cast<size_t>(mb) * sizeof(float),
                                      cudaMemcpyDeviceToHost, Rk.copy_stream));
                VX_CK(cudaMemcpyAsync(Rk.h_cpu_z_sum + m0, zsu_dst, static_cast<size_t>(mb) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, Rk.copy_stream));
                VX_CK(cudaEventRecord(Rk.z_d2h_done, Rk.copy_stream));
                Rk.z_d2h_pending = true;
              }
            } else {
              float* zin_dst = Rk.d_super_z_in + static_cast<size_t>(m0) * static_cast<size_t>(D_lat);
              run_linear_mat(Rk, m.routed_down, Rk.d_x_sc, zin_dst, mb, D_lat, D, D, D_lat, false, false);
            }
            if (prof_on && r == 0) prof_end(prof.moe_exp);
          }
        }

        // A2. Mixer (GDP or MQA+DSA)
        if (is_gdp) {
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
            const GdpLayerWeights& g = lw.gdp;
            const int conv_C = Rk.H_l * 704;

            if (prof_on && r == 0) prof_begin();
            run_gdp_projs(Rk, g, mb, conv_C, false);
            if (prof_on && r == 0) prof_end(prof.gdp_proj);

            if (prof_on && r == 0) prof_begin();
            float* conv_slot = Rk.d_gdp_conv + (static_cast<size_t>(pf_slot) * n_gdp + lw.mixer_idx) * 3 * conv_C;
            kern::launch_m5_gdp_conv_prefill(Rk.d_qkv, g.conv_w, conv_slot, mb, conv_C, Rk.d_qkv_conv, Rk.stream);
            if (mb > 8 && kern::m5_gdp_wy_tc_supported()) {
              ensure_wy_scratch(Rk, mb);
              float* S_slot = Rk.d_gdp_S + (static_cast<size_t>(pf_slot) * n_gdp + lw.mixer_idx) * Rk.H_l * 64 * 128;
              kern::launch_m5_gdp_prefill_wy(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                             g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min,
                                             mb, Rk.H_l, S_slot, Rk.d_wy_ws, Rk.d_u_gdp, Rk.stream);
            } else {
              kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                              g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                              Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                              1, mb, n_gdp, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, mb);
            }
            if (prof_on && r == 0) prof_end(prof.gdp_ssm);

            if (prof_on && r == 0) prof_begin();
            run_linear_mat(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, mb, D, Rk.H_l * 64, Rk.H_l * 64, D, false, false);
            if (prof_on && r == 0) prof_end(prof.gdp_proj);
          }
          allreduce_ar_buf(static_cast<int64_t>(mb) * D);
        } else {
          run_mqa_dsa(mb, pos0 + mb, true, pf_slot, pos0, n_mqa, l, false);
        }

        // A3. Mixer WideResWrite (+ DenseReLU2 FFN inline when present!)
        if (fk == model::FfnKind::DenseReLU2) {
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
            float* d_s = Rk.d_streams + static_cast<size_t>(m0) * 3 * D;
            if (prof_on && r == 0) prof_begin();
            kern::launch_m5_wide_res_write_read_rmsnorm(
                d_s,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                Rk.d_ar_buf, nullptr,
                lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, mb, D, Rk.stream);
            if (prof_on && r == 0) prof_end(prof.wide_res);
            if (prof_on && r == 0) prof_begin();
            run_clamped_mlp(Rk, lw.dense.ffn_up, lw.dense.ffn_down, Rk.d_x_ffn, Rk.d_ar_buf, mb, Rk.F_l, false);
            if (prof_on && r == 0) prof_end(prof.dense_ffn);
          }
          allreduce_ar_buf(static_cast<int64_t>(mb) * D);
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
            float* d_s = Rk.d_streams + static_cast<size_t>(m0) * 3 * D;
            if (prof_on && r == 0) prof_begin();
            kern::launch_m5_wide_res_write(
                d_s,
                lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
                lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
                Rk.d_ar_buf, nullptr, mb, D, Rk.stream);
            if (prof_on && r == 0) prof_end(prof.wide_res);
          }
        } else {
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
            float* d_s = Rk.d_streams + static_cast<size_t>(m0) * 3 * D;
            if (prof_on && r == 0) prof_begin();
            kern::launch_m5_wide_res_write(
                d_s,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                Rk.d_ar_buf, nullptr, mb, D, Rk.stream);
            if (prof_on && r == 0) prof_end(prof.wide_res);
          }
        }
      }

      prev_moe_layer = -1;
      if (fk != model::FfnKind::MoE) continue;

      // Phase B: ONE single super-chunk Routed MoE sweep across ALL S tokens!
      // Phase C is fused directly into the next layer's Phase A1 (or flushed below if this is the final layer).
      run_latent_moe_super(S, l, rank_use_hyb);
      prev_moe_layer = l;
    }

    if (prev_moe_layer >= 0) {
      for (int m0 = 0; m0 < S; m0 += chunk) {
        const int mb = std::min(chunk, S - m0);
        run_moe_phase_c_prep(prev_moe_layer, m0, mb);
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const WideResWeights& pwr = Rk.layers[static_cast<size_t>(prev_moe_layer)].ffn_wr;
          float* d_s = Rk.d_streams + static_cast<size_t>(m0) * 3 * D;
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(mb) * D_lat;
          if (prof_on && r == 0) prof_begin();
          kern::launch_m5_wide_res_write(
              d_s,
              pwr.ret_w[0], pwr.ret_w[1], pwr.ret_w[2],
              pwr.write_w[0], pwr.write_w[1], pwr.write_w[2],
              Rk.d_u_routed, u_sh, mb, D, Rk.stream);
          if (prof_on && r == 0) prof_end(prof.wide_res);
        }
      }
    }

    if (prof_on) {
      prof.calls += 1;
      prof_print("pf_super");
    }
  }

  // ---- Slot Lifecycle ----
  int open_slot() {
    for (int s = 0; s < cfg.max_requests; ++s) {
      if (!slots[static_cast<size_t>(s)].active) {
        slots[static_cast<size_t>(s)] = {true, 0, 0, 0, false};
        reset_slot_draft_lm(s);
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const size_t s_bytes = static_cast<size_t>(n_gdp) * Rk.H_l * 64 * 128 * sizeof(float);
          const size_t c_bytes = static_cast<size_t>(n_gdp) * 3 * Rk.H_l * 704 * sizeof(float);
          VX_CK(cudaMemsetAsync(Rk.d_gdp_S + static_cast<size_t>(s) * n_gdp * Rk.H_l * 64 * 128, 0, s_bytes, Rk.stream));
          VX_CK(cudaMemsetAsync(Rk.d_gdp_conv + static_cast<size_t>(s) * n_gdp * 3 * Rk.H_l * 704, 0, c_bytes, Rk.stream));
        }
        return s;
      }
    }
    return -1;
  }

  void close_slot(int slot) {
    if (slot >= 0 && slot < cfg.max_requests) {
      slots[static_cast<size_t>(slot)] = {false, 0, 0, 0, false};
      reset_slot_draft_lm(slot);
    }
  }

  // ---- Per-Slot Isolated Dynamic Q4 Draft LM Tail (<10 us on switch, 0 us steady, 100% CUDA Graph safe!) ----
  void clear_draft_lm_dyn_tail(RankCtx& Rk) {
    auto& dl = Rk.draft_lm;
    if (dl.V_dyn_cap <= 0 || !dl.d_ids) return;
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemsetAsync(dl.d_ids + dl.V_base, 0xFF,
                          static_cast<size_t>(dl.V_dyn_cap) * sizeof(int32_t), Rk.stream));
    dl.owner_slot = -1;
    dl.owner_synced_len = 0;
  }

  void reset_slot_draft_lm(int slot) {
    if (!draft_lm_enabled || slot < 0 || slot >= cfg.max_requests) return;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      auto& dl = Rk.draft_lm;
      if (dl.V_dyn_cap <= 0 || static_cast<size_t>(slot) >= dl.slot_dyn.size()) continue;
      dl.slot_dyn[static_cast<size_t>(slot)].clear();
      dl.slot_dyn_dirty[static_cast<size_t>(slot)] = 0u;
      if (dl.owner_slot == slot) {
        clear_draft_lm_dyn_tail(Rk);
      }
    }
  }

  void record_slot_draft_lm_tokens(int slot, const int32_t* toks, size_t n) {
    if (!draft_lm_enabled || !toks || n == 0 || slot < 0 || slot >= cfg.max_requests) return;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      auto& dl = Rk.draft_lm;
      if (dl.V_dyn_cap <= 0 || static_cast<size_t>(slot) >= dl.slot_dyn.size()) continue;
      if (dl.slot_dyn[static_cast<size_t>(slot)].record(toks, n, Rk.v0, Rk.V_l, dl.in_base, dl.V_dyn_cap)) {
        dl.slot_dyn_dirty[static_cast<size_t>(slot)] = 1u;
      }
    }
  }

  void sync_draft_lm_for_slots(const std::vector<int>& req_slots) {
    if (!draft_lm_enabled || req_slots.empty()) return;
    int single_slot = req_slots[0];
    for (size_t i = 1; i < req_slots.size(); ++i) {
      if (req_slots[i] != single_slot) {
        single_slot = -1;
        break;
      }
    }
    if (single_slot < 0 || single_slot >= cfg.max_requests) {
      // Multi-slot concurrent batch: clear dynamic tail so all slots use only the static request-independent V_base!
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        if (Rk.draft_lm.owner_slot != -1) clear_draft_lm_dyn_tail(Rk);
      }
      return;
    }
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      auto& dl = Rk.draft_lm;
      if (dl.V_dyn_cap <= 0 || !dl.d_ids || !dl.d_q4 || !dl.d_sblk) continue;
      const auto& sd = dl.slot_dyn[static_cast<size_t>(single_slot)].ids;
      const int cur_len = static_cast<int>(sd.size());
      if (dl.owner_slot == single_slot && !dl.slot_dyn_dirty[static_cast<size_t>(single_slot)]) {
        if (dl.owner_synced_len == cur_len) continue;  // 0-us steady state!
        if (dl.owner_synced_len < cur_len) {
          const int off = dl.owner_synced_len;
          const int len = cur_len - off;
          const int row0 = dl.V_base + off;
          VX_CK(cudaSetDevice(Rk.dev));
          std::memcpy(dl.h_sync_ids + off, sd.data() + off, static_cast<size_t>(len) * sizeof(int32_t));
          VX_CK(cudaMemcpyAsync(dl.d_ids + row0, dl.h_sync_ids + off,
                                static_cast<size_t>(len) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, Rk.stream));
          build_draft_lm_rows(Rk, dl.d_ids + row0, len, row0);
          dl.owner_synced_len = cur_len;
          continue;
        }
      }
      if (cur_len == 0) {
        if (dl.owner_slot != -1) clear_draft_lm_dyn_tail(Rk);
        dl.slot_dyn_dirty[static_cast<size_t>(single_slot)] = 0u;
        continue;
      }
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamSynchronize(Rk.stream));
      std::fill_n(dl.h_sync_ids, dl.V_dyn_cap, -1);
      std::memcpy(dl.h_sync_ids, sd.data(), static_cast<size_t>(cur_len) * sizeof(int32_t));
      VX_CK(cudaMemcpyAsync(dl.d_ids + dl.V_base, dl.h_sync_ids,
                            static_cast<size_t>(dl.V_dyn_cap) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      build_draft_lm_rows(Rk, dl.d_ids + dl.V_base, cur_len, dl.V_base);
      dl.owner_slot = single_slot;
      dl.owner_synced_len = cur_len;
      dl.slot_dyn_dirty[static_cast<size_t>(single_slot)] = 0u;
    }
  }

  // ---- Prefill ----
  void prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
               std::vector<float>* logits_out, int32_t* argmax_out,
               bool want_all_logits, std::vector<std::vector<float>>* all_logits_out,
               const std::function<bool()>& cancel_fn = {},
               const std::vector<vision::VisionSpan>* vision_spans = nullptr) {
    if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
      fail_request(slot, "mistral5: invalid slot {}", slot);
    }
    if (tokens.empty()) return;
    SlotMeta& sm = slots[static_cast<size_t>(slot)];
    if (sm.pos + static_cast<int>(tokens.size()) > cfg.max_context) {
      fail_request(slot, "mistral5: prompt exceeds max_context ({} + {} > {})", sm.pos, tokens.size(), cfg.max_context);
    }
    record_slot_draft_lm_tokens(slot, tokens.data(), tokens.size());

    const auto t0 = std::chrono::steady_clock::now();
    if (want_all_logits && all_logits_out) all_logits_out->clear();

    const int n_tot = static_cast<int>(tokens.size());
    const int chunk = cfg.prefill_chunk;
    int32_t last_am = -1;

    // Shared regular-chunk helper (single source of truth for regular prefill and layer-first tail chunks).
    auto run_regular_prefill_chunk = [&](int c0, int cb, bool is_last) {
      const int pos0 = sm.pos;
      std::vector<int32_t> c_toks(tokens.begin() + c0, tokens.begin() + c0 + cb);
      std::vector<int32_t> c_slots(static_cast<size_t>(cb), slot);
      std::vector<int32_t> c_pos(static_cast<size_t>(cb));
      for (int i = 0; i < cb; ++i) c_pos[static_cast<size_t>(i)] = pos0 + i;
      const std::vector<int32_t> ch_s{slot}, ch_o{0}, ch_l{cb};

      // If MTP loaded and slot already had a previous h_final (from earlier chunk), warm up MTP KV for (c_toks[0], prev_h_final) at pos0 - 1!
      if (mtp_mf && sm.has_h_final && pos0 > 0) {
        const float* h_prevs[kMaxWorld] = {};
        for (int r = 0; r < W; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(slot) * D;
        mtp_warmup_kv_pairs({c_toks[0]}, {slot}, {pos0 - 1}, h_prevs, vision_spans, c0);
      }

      run_trunk_chunk(RunMode::Prefill, c_toks, c_slots, c_pos, ch_s, ch_o, ch_l, slot, pos0, vision_spans, c0);

      // Warm up MTP KV for pairs (c_toks[1..cb-1], d_h_final[0..cb-2]) at positions pos0 .. pos0 + cb - 2!
      if (mtp_mf && cb > 1) {
        std::vector<int32_t> mt(c_toks.begin() + 1, c_toks.end());
        std::vector<int32_t> ms(static_cast<size_t>(cb - 1), slot);
        std::vector<int32_t> mp(static_cast<size_t>(cb - 1));
        for (int i = 0; i < cb - 1; ++i) mp[static_cast<size_t>(i)] = pos0 + i;
        const float* h_prevs[kMaxWorld] = {};
        for (int r = 0; r < W; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final;
        mtp_warmup_kv_pairs(mt, ms, mp, h_prevs, vision_spans, c0 + 1);
      }

      // Save last token's h_final into slot.d_slot_h_final
      for (int r = 0; r < W; ++r) {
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
        for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
        std::vector<int32_t> ams;
        std::vector<std::vector<float>> chunk_lg;
        run_lm_head(h_ptrs, cb, true, ams, &chunk_lg);
        last_am = ams.back();
        for (auto& row_lg : chunk_lg) all_logits_out->push_back(std::move(row_lg));
        if (is_last && want_last_logits && logits_out && !all_logits_out->empty()) {
          *logits_out = all_logits_out->back();
        }
      } else if (is_last && (want_last_logits || argmax_out != nullptr)) {
        const float* h_ptrs[kMaxWorld] = {};
        for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final + static_cast<size_t>(cb - 1) * D;
        std::vector<int32_t> ams;
        std::vector<std::vector<float>> last_lg;
        run_lm_head(h_ptrs, 1, want_last_logits, ams, want_last_logits ? &last_lg : nullptr);
        last_am = ams[0];
        if (want_last_logits && logits_out) *logits_out = std::move(last_lg[0]);
      }
    };

    const bool use_layer_first = (super_chunk_cap > chunk && !det_mode() && !trace_on && n_tot > chunk);
    if (use_layer_first) {
      int processed = 0;
      for (int s0 = 0; s0 < n_tot; s0 += super_chunk_cap) {
        if (cancel_fn && cancel_fn()) break;
        const int sb = std::min(super_chunk_cap, n_tot - s0);
        const bool is_last_super = (s0 + sb == n_tot);

        if (sb <= chunk) {
          run_regular_prefill_chunk(s0, sb, is_last_super);
          processed += sb;
          continue;
        }

        const int pos0 = sm.pos;
        std::vector<int32_t> s_toks(tokens.begin() + s0, tokens.begin() + s0 + sb);
        if (mtp_mf && sm.has_h_final && pos0 > 0) {
          const float* h_prevs[kMaxWorld] = {};
          for (int r = 0; r < W; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(slot) * D;
          mtp_warmup_kv_pairs({s_toks[0]}, {slot}, {pos0 - 1}, h_prevs, vision_spans, s0);
        }

        run_trunk_prefill_layer_first(slot, pos0, s_toks, vision_spans, s0);

        const bool need_full_readout = (mtp_mf != nullptr) || (want_all_logits && all_logits_out != nullptr);
        if (!need_full_readout) {
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            kern::launch_m5_wide_res_read_rmsnorm(
                Rk.d_streams + static_cast<size_t>(sb - 1) * 3 * D,
                Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                Rk.output_norm, rms_eps, Rk.d_h_final, 1, D, Rk.stream);
            VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D, Rk.d_h_final,
                                  static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
          }
          sm.pos += sb;
          sm.mtp_kv_pos = std::max(0, sm.pos - 1);
          sm.has_h_final = true;

          if (is_last_super && (want_last_logits || argmax_out != nullptr)) {
            const float* h_ptrs[kMaxWorld] = {};
            for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
            std::vector<int32_t> ams;
            std::vector<std::vector<float>> last_lg;
            run_lm_head(h_ptrs, 1, want_last_logits, ams, want_last_logits ? &last_lg : nullptr);
            last_am = ams[0];
            if (want_last_logits && logits_out) *logits_out = std::move(last_lg[0]);
          }
        } else {
          for (int m0 = 0; m0 < sb; m0 += chunk) {
            const int mb = std::min(chunk, sb - m0);
            for (int r = 0; r < W; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              kern::launch_m5_wide_res_read_rmsnorm(
                  Rk.d_streams + static_cast<size_t>(m0) * 3 * D,
                  Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                  Rk.output_norm, rms_eps, Rk.d_h_final, mb, D, Rk.stream);
            }
            if (mtp_mf) {
              if (m0 > 0) {
                const float* h_prevs[kMaxWorld] = {};
                for (int r = 0; r < W; ++r) {
                  h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(slot) * D;
                }
                mtp_warmup_kv_pairs({s_toks[static_cast<size_t>(m0)]}, {slot}, {pos0 + m0 - 1}, h_prevs, vision_spans, s0 + m0);
              }
              if (mb > 1) {
                std::vector<int32_t> mt(s_toks.begin() + m0 + 1, s_toks.begin() + m0 + mb);
                std::vector<int32_t> ms(static_cast<size_t>(mb - 1), slot);
                std::vector<int32_t> mp(static_cast<size_t>(mb - 1));
                for (int i = 0; i < mb - 1; ++i) mp[static_cast<size_t>(i)] = pos0 + m0 + i;
                const float* h_prevs[kMaxWorld] = {};
                for (int r = 0; r < W; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final;
                mtp_warmup_kv_pairs(mt, ms, mp, h_prevs, vision_spans, s0 + m0 + 1);
              }
            }
            for (int r = 0; r < W; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                                    Rk.d_h_final + static_cast<size_t>(mb - 1) * D,
                                    static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
            }
            if (want_all_logits && all_logits_out) {
              const float* h_ptrs[kMaxWorld] = {};
              for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
              std::vector<int32_t> ams;
              std::vector<std::vector<float>> chunk_lg;
              run_lm_head(h_ptrs, mb, true, ams, &chunk_lg);
              last_am = ams.back();
              for (auto& row_lg : chunk_lg) all_logits_out->push_back(std::move(row_lg));
            }
          }
          sm.pos += sb;
          sm.mtp_kv_pos = std::max(0, sm.pos - 1);
          sm.has_h_final = true;

          if (is_last_super) {
            if (want_all_logits && all_logits_out) {
              if (want_last_logits && logits_out && !all_logits_out->empty()) {
                *logits_out = all_logits_out->back();
              }
            } else if (want_last_logits || argmax_out != nullptr) {
              const float* h_ptrs[kMaxWorld] = {};
              for (int r = 0; r < W; ++r) {
                h_ptrs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(slot) * D;
              }
              std::vector<int32_t> ams;
              std::vector<std::vector<float>> last_lg;
              run_lm_head(h_ptrs, 1, want_last_logits, ams, want_last_logits ? &last_lg : nullptr);
              last_am = ams[0];
              if (want_last_logits && logits_out) *logits_out = std::move(last_lg[0]);
            }
          }
        }
        processed += sb;
      }

      if (argmax_out) *argmax_out = last_am;
      st.prefill_tokens += static_cast<uint64_t>(processed);
      st.prefill_ms += ms_since(t0);
      return;
    }

    int processed = 0;
    for (int c0 = 0; c0 < n_tot; c0 += chunk) {
      if (cancel_fn && cancel_fn()) break;
      const int cb = std::min(chunk, n_tot - c0);
      run_regular_prefill_chunk(c0, cb, c0 + cb == n_tot);
      processed += cb;
    }

    if (argmax_out) *argmax_out = last_am;
    st.prefill_tokens += static_cast<uint64_t>(processed);
    st.prefill_ms += ms_since(t0);
  }

  void embed(const std::vector<int32_t>& tokens, std::vector<float>& out) {
    out.clear();
    if (tokens.empty()) return;
    const int sl = open_slot();
    if (sl < 0) fail_resource(-1, "mistral5: no free slot for embeddings");
    struct SlotGuard {
      Impl* self;
      int slot;
      ~SlotGuard() { self->close_slot(slot); }
    } sg{this, sl};
    prefill(sl, tokens, false, nullptr, nullptr, false, nullptr);
    out.resize(static_cast<size_t>(D));
    RankCtx& R0 = ranks[0];
    VX_CK(cudaSetDevice(R0.dev));
    VX_CK(cudaMemcpyAsync(out.data(), R0.d_slot_h_final + static_cast<size_t>(sl) * D,
                          static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToHost, R0.stream));
    VX_CK(cudaStreamSynchronize(R0.stream));
    double norm2 = 0.0;
    for (float v : out) norm2 += static_cast<double>(v) * static_cast<double>(v);
    if (norm2 > 0.0) {
      const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
      for (float& v : out) v *= inv;
    }
  }

  // ---- Per-Rank Full Fast Forward Pass (ZERO Host Syncs, 100% CUDA-Graph Capturable!) ----
  void enqueue_mqa_dsa_rank(int r, int R, bool need_sparse, int n_kv_layers, int kv_l, bool is_mtp,
                            bool x_q8_ready = false) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MqaLayerWeights& m = is_mtp ? Rk.mtp.mqa : Rk.layers[static_cast<size_t>(kv_l)].mqa;
    const int eff_kv_l = is_mtp ? 0 : Rk.layers[static_cast<size_t>(kv_l)].mixer_idx;
    void* kv_k_pool = is_mtp ? Rk.d_mtp_kv_k : Rk.d_kv_k;
    void* kv_v_pool = is_mtp ? Rk.d_mtp_kv_v : Rk.d_kv_v;
    void* kv_ks_pool = is_mtp ? Rk.d_mtp_kv_k_scale : Rk.d_kv_k_scale;
    void* kv_vs_pool = is_mtp ? Rk.d_mtp_kv_v_scale : Rk.d_kv_v_scale;
    void* idx_k_pool = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;

    const bool det = det_mode();
    const DevMatrix* last_in = nullptr;
    const bool r_q8_ok = kern::m5_q8_dp4a_active_for_r(R);
    bool q8_mix_ready = x_q8_ready && !det && !cfg.exact_mode && r_q8_ok && (Rk.d_q8_x != nullptr);
    auto mark_q8 = [&](const DevMatrix& mat) {
      if (!det && !cfg.exact_mode && r_q8_ok && Rk.d_q8_x != nullptr &&
          mat.fitq1_kind == 0 && mat.type == static_cast<uint32_t>(GgmlType::Q8_0) &&
          !(mat.f16_ptr != nullptr && R >= 8)) {
        q8_mix_ready = true;
      }
    };
    run_linear_mat(Rk, m.attn_q, Rk.d_x_mix, Rk.d_q_mqa, R, Rk.Q_l * 256, D, D, Rk.Q_l * 256, false, det, false, true, q8_mix_ready);
    mark_q8(m.attn_q);
    if (m.attn_q.fitq1_kind != 0) last_in = &m.attn_q;
    const bool rk = last_in && same_fitq1_input(*last_in, m.attn_k);
    run_linear_mat(Rk, m.attn_k, Rk.d_x_mix, Rk.d_k_mqa, R, 256, D, D, 256, false, det, rk, true, q8_mix_ready);
    mark_q8(m.attn_k);
    if (m.attn_k.fitq1_kind != 0) last_in = &m.attn_k;
    const bool rv = last_in && same_fitq1_input(*last_in, m.attn_v);
    run_linear_mat(Rk, m.attn_v, Rk.d_x_mix, Rk.d_v_mqa, R, 256, D, D, 256, false, det, rv, true, q8_mix_ready);
    mark_q8(m.attn_v);
    if (m.attn_v.fitq1_kind != 0) last_in = &m.attn_v;
    const bool rix = last_in && same_fitq1_input(*last_in, m.idx_k);
    run_linear_mat(Rk, m.idx_k, Rk.d_x_mix, Rk.d_k_idx_raw, R, idx_D, D, D, idx_D, false, det, rix, true, q8_mix_ready);
    kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                              Rk.d_k_idx, R, idx_D, Rk.stream);
    const KvMode eff_kv_mode = is_mtp ? mtp_kv_mode : cfg.kv_mode;
    kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                              kv_k_pool, kv_v_pool, idx_k_pool,
                              Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                              eff_kv_mode, Rk.stream, kv_ks_pool, kv_vs_pool);

    const int32_t* sparse_ptr = nullptr;
    if (need_sparse) {
      kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                                Rk.d_q_ln, R, D, Rk.stream);
      run_linear_mat(Rk, m.idx_q_b, Rk.d_q_ln, Rk.d_idx_q, R, idx_H * idx_D, D, D, idx_H * idx_D, false, det);
      run_linear_mat(Rk, m.idx_proj, Rk.d_x_mix, Rk.d_idx_w, R, idx_H, D, D, idx_H, false, det);
      enqueue_dsa_topk_tiled(Rk, R, idx_k_pool, n_kv_layers, eff_kv_l, det, false, 0);
      sparse_ptr = Rk.d_idx_topk;
    }

    // Fixed split count (1 in reproducible/exact mode; 8 when sparse or >= 1024, 4 otherwise -> graph-invariant!)
    const int fixed_sp = det ? 1 : (need_sparse ? 8 : 4);
    kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_k_pool, kv_v_pool,
                               Rk.d_slot_ids, Rk.d_pos_ids, sparse_ptr, idx_topk,
                               R, Rk.Q_l, cfg.max_context, n_kv_layers, eff_kv_l,
                               idx_topk, eff_kv_mode, Rk.d_split_attn, Rk.d_attn_out, Rk.stream, fixed_sp,
                               kv_ks_pool, kv_vs_pool, Rk.split_attn_slots);
    run_linear_mat(Rk, m.attn_output, Rk.d_attn_out, Rk.d_ar_buf, R, D, Rk.Q_l * 256, Rk.Q_l * 256, D, false, det);
  }

  void enqueue_fast_pass_rank(int r, FastPassKind kind, int R, int n_chains, bool need_sparse,
                              bool want_logits, bool has_mask, bool use_draft_q4,
                              bool* out_used_draft_lm = nullptr) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const bool det = det_mode();
    int sync_id = 0;
    bool final_q8_ready = false;
    if (W > 1) kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);

    if (kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf) {
      const float* h_pool = (kind == FastPassKind::MtpTrunk) ? Rk.d_slot_h_final : Rk.d_slot_h_mtp;
      kern::launch_m5_gather_rows(h_pool, Rk.d_slot_ids, Rk.d_h_final, R, D, Rk.stream);
      kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, Rk.d_h_final, Rk.mtp.norm_h,
                                      rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                             R, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);

      enqueue_mqa_dsa_rank(r, R, need_sparse, 1, 0, true);
      const M5CollectivePlan mtp_ar_plan =
          (W > 1) ? plan_fused_ar(M5CollectiveOp::MtpAdd2RmsNorm, R) : M5CollectivePlan{};
      if (W > 1 && Rk.mtp.moe.sc_norm != nullptr && mtp_ar_plan.is_fused()) {
        if (sync_id >= 256) {
          kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
          sync_id = 0;
        }
        const int sid = sync_id++;
        kern::launch_m5_ll16_bf16_ar_add2_rmsnorm(
            ll8_peers, r, W, mtp_ar_plan.use_ll16_bf16,
            Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, mtp_ar_plan.ctas_per_row,
            Rk.d_ar_buf, Rk.d_mtp_x, Rk.d_mtp_res,
            Rk.mtp.moe.ffn_norm, Rk.d_x_ffn,
            Rk.mtp.moe.sc_norm, Rk.d_x_sc, rms_eps, R, D, Rk.stream);
      } else {
        if (W > 1) {
          if (sync_id >= 256) {
            kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
            sync_id = 0;
          }
          const int sid = sync_id++;
          kern::launch_m5_ll8_allreduce(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                        Rk.d_ar_buf, static_cast<int64_t>(R) * D, Rk.stream, ll8_use_f16, ll8_use_fp8);
        }

        kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(R) * D, Rk.stream);
        kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        if (Rk.mtp.moe.sc_norm) {
          kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, R, D, Rk.stream);
        } else {
          VX_CK(cudaMemcpyAsync(Rk.d_x_sc, Rk.d_x_ffn, static_cast<size_t>(R) * D * sizeof(float),
                                cudaMemcpyDeviceToDevice, Rk.stream));
        }
      }

      enqueue_resident_moe_rank(r, R, 0, true, true, sync_id);

      const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
      kern::launch_m5_add2(Rk.d_mtp_x, Rk.d_mtp_res, Rk.d_u_routed, u_sh, static_cast<int64_t>(R) * D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.final_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
      kern::launch_m5_scatter_rows(Rk.d_h_final, Rk.d_slot_ids, Rk.d_slot_h_mtp, R, D, Rk.stream);
    } else {
      const bool is_verify = (kind == FastPassKind::Verify);
      const bool fuse_q8_ok = !det && !cfg.exact_mode && kern::m5_q8_dp4a_active_for_r(R) && ((D & 31) == 0) && (D <= 8192) &&
                              (Rk.d_q8_x != nullptr) && kern::m5_hopper_fuse_q8_enabled();
      kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);

      bool next_attn_ready = false;
      bool final_ready = false;
      bool mix_q8_ready = false;
      for (int l = 0; l < hp.n_layer; ++l) {
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const bool is_gdp = lw.is_gdp;
        const model::FfnKind fk = lw.ffn_kind;
        const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;

        if (!next_attn_ready) {
          mix_q8_ready = false;
          if (fk == model::FfnKind::MoE) {
            kern::launch_m5_wide_res_dual_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                lw.sc_read_w[0], lw.sc_read_w[1], lw.sc_read_w[2], lw.moe.sc_norm,
                rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
          } else {
            const DevMatrix& first_mat = is_gdp ? (lw.gdp.qkv_gate_fused || lw.gdp.qkv_fused ? lw.gdp.qkv_w : lw.gdp.attn_q)
                                                : lw.mqa.attn_q;
            if (fuse_q8_ok && first_mat.fitq1_kind == 0 && first_mat.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
              kern::launch_m5_wide_res_read_rmsnorm_q8(
                  Rk.d_streams,
                  lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                  rms_eps, Rk.d_x_mix, Rk.d_q8_x, R, D, Rk.stream);
              mix_q8_ready = true;
            } else {
              kern::launch_m5_wide_res_read_rmsnorm(
                  Rk.d_streams,
                  lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                  rms_eps, Rk.d_x_mix, R, D, Rk.stream);
            }
          }
        }
        next_attn_ready = false;

        if (is_gdp) {
          const GdpLayerWeights& g = lw.gdp;
          const int conv_C = Rk.H_l * 704;
          run_gdp_projs(Rk, g, R, conv_C, det, mix_q8_ready);
          bool ssm_out_q8_ready = false;
          const bool want_gdp_q8 = fuse_q8_ok && g.ssm_out.fitq1_kind == 0 &&
                                   g.ssm_out.type == static_cast<uint32_t>(GgmlType::Q8_0);
          if (!is_verify) {
            kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                            n_gdp, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
            if (want_gdp_q8) {
              kern::launch_m5_gdp_chain_fused_q8(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                                 g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                                 Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                                 n_chains, 1, n_gdp, lw.mixer_idx, true, Rk.d_u_gdp, Rk.d_q8_x, Rk.stream, R);
              ssm_out_q8_ready = true;
            } else {
              kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                              g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                              Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                              n_chains, 1, n_gdp, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R);
            }
          } else {
            kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_qkv_ver,
                                            Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, kMaxVerifyChain, n_gdp, lw.mixer_idx, conv_C,
                                            Rk.d_qkv_conv, Rk.stream);
            if (want_gdp_q8) {
              kern::launch_m5_gdp_chain_fused_q8(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                                 g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                                 Rk.d_gdp_S, Rk.d_gdp_ver_replay, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                                 n_chains, kMaxVerifyChain, n_gdp, lw.mixer_idx, false, Rk.d_u_gdp, Rk.d_q8_x, Rk.stream, R);
              ssm_out_q8_ready = true;
            } else {
              kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                              g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                              Rk.d_gdp_S, Rk.d_gdp_ver_replay, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                              n_chains, kMaxVerifyChain, n_gdp, lw.mixer_idx, false, Rk.d_u_gdp, Rk.stream, R);
            }
          }
          run_linear_mat(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, D, Rk.H_l * 64, Rk.H_l * 64, D, false, det,
                         false, true, ssm_out_q8_ready);
        } else {
          enqueue_mqa_dsa_rank(r, R, need_sparse, n_mqa, l, false, mix_q8_ready);
        }
        mix_q8_ready = false;

        // Pillar 2C: Full Fused LL16/LL8-BF16 AR + WideResWrite + [Dual]ReadRMSNorm (or fallback LL8)!
        bool ffn_in_ready = false;
        bool ffn_q8_ready = false;
        if (W > 1) {
          if (fk == model::FfnKind::DenseReLU2 || fk == model::FfnKind::MoE) {
            if (enqueue_rank_fused_ar_wide_res_to_ffn(r, Rk, lw, R, sync_id)) {
              ffn_in_ready = true;
            } else {
              if (sync_id >= 256) {
                kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
                sync_id = 0;
              }
              const int sid = sync_id++;
              kern::launch_m5_ll8_allreduce_wide_res_write(
                  ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                  Rk.d_ar_buf, Rk.d_streams,
                  lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                  lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                  R, D, Rk.stream, ll8_use_f16, ll8_use_fp8);
            }
          } else {
            if (enqueue_rank_fused_ar_wide_res_to_next(r, Rk, lw.attn_wr, l + 1, R, sync_id)) {
              if (l + 1 < hp.n_layer) next_attn_ready = true;
              else final_ready = true;
            } else {
              if (sync_id >= 256) {
                kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
                sync_id = 0;
              }
              const int sid = sync_id++;
              kern::launch_m5_ll8_allreduce_wide_res_write(
                  ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                  Rk.d_ar_buf, Rk.d_streams,
                  lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                  lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                  R, D, Rk.stream, ll8_use_f16, ll8_use_fp8);
            }
          }
        } else if (fk == model::FfnKind::DenseReLU2) {
          if (fuse_q8_ok && lw.dense.ffn_up.fitq1_kind == 0 &&
              lw.dense.ffn_up.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
            kern::launch_m5_wide_res_write_read_rmsnorm_q8(
                Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                Rk.d_ar_buf, nullptr,
                lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, Rk.d_q8_x, R, D, Rk.stream);
            ffn_q8_ready = true;
          } else {
            kern::launch_m5_wide_res_write_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                Rk.d_ar_buf, nullptr,
                lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          }
          ffn_in_ready = true;
        } else if (fk == model::FfnKind::MoE) {
          if (fuse_q8_ok && lw.moe.sh_up.fitq1_kind == 0 &&
              lw.moe.sh_up.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
            kern::launch_m5_wide_res_write_read_rmsnorm_q8(
                Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                Rk.d_ar_buf, nullptr,
                lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, Rk.d_q8_x, R, D, Rk.stream);
            ffn_q8_ready = true;
          } else {
            kern::launch_m5_wide_res_write_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                Rk.d_ar_buf, nullptr,
                lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          }
          ffn_in_ready = true;
        } else {
          enqueue_wide_res_write_and_next(Rk, lw.attn_wr, Rk.d_ar_buf, nullptr, l + 1, R,
                                          (l + 1 < hp.n_layer) ? &mix_q8_ready : &final_q8_ready);
          if (l + 1 < hp.n_layer) next_attn_ready = true;
          else final_ready = true;
        }

        if (fk == model::FfnKind::DenseReLU2) {
          if (!ffn_in_ready) {
            kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                  lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                                                  lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          }
          run_clamped_mlp(Rk, lw.dense.ffn_up, lw.dense.ffn_down, Rk.d_x_ffn, Rk.d_ar_buf, R, Rk.F_l, det, ffn_q8_ready);
          if (W > 1) {
            if (enqueue_rank_fused_ar_wide_res_to_next(r, Rk, lw.ffn_wr, l + 1, R, sync_id)) {
              if (l + 1 < hp.n_layer) next_attn_ready = true;
              else final_ready = true;
            } else {
              if (sync_id >= 256) {
                kern::launch_m5_bump_ll8_epoch(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
                sync_id = 0;
              }
              const int sid = sync_id++;
              kern::launch_m5_ll8_allreduce_wide_res_write(
                  ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                  Rk.d_ar_buf, Rk.d_streams,
                  lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
                  lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
                  R, D, Rk.stream, ll8_use_f16, ll8_use_fp8);
            }
          } else {
            enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R,
                                            (l + 1 < hp.n_layer) ? &mix_q8_ready : &final_q8_ready);
            if (l + 1 < hp.n_layer) next_attn_ready = true;
            else final_ready = true;
          }
        } else if (fk == model::FfnKind::MoE) {
          if (!ffn_in_ready) {
            kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                  lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                                                  lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          }
          enqueue_resident_moe_rank(r, R, l, false, true, sync_id, ffn_q8_ready);
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R,
                                          (l + 1 < hp.n_layer) ? &mix_q8_ready : &final_q8_ready);
          if (l + 1 < hp.n_layer) next_attn_ready = true;
          else final_ready = true;
        }
      }

      if (!final_ready) {
        if (fuse_q8_ok && Rk.lm_head.fitq1_kind == 0 && Rk.lm_head.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
          kern::launch_m5_wide_res_read_rmsnorm_q8(Rk.d_streams,
                                                   Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                                   Rk.output_norm, rms_eps, Rk.d_h_final, Rk.d_q8_x, R, D, Rk.stream);
          final_q8_ready = true;
        } else {
          kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                                Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
        }
      }
      if (is_verify) {
        VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
      } else {
        kern::launch_m5_scatter_rows(Rk.d_h_final, Rk.d_slot_ids, Rk.d_slot_h_final, R, D, Rk.stream);
      }
    }

    // Vocab-sharded LM head + argmax (or Q4 draft shortlist for MTP passes) + pinned D2H
    const uint32_t* mw = has_mask ? Rk.d_mask_words : nullptr;
    const int ms = has_mask ? mask_stride_words : 0;
    const bool is_mtp_pass = (kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf);
    float* blk_se = is_mtp_pass ? Rk.d_lm_blk_se : nullptr;
    float* arg_se = is_mtp_pass ? Rk.d_argmax_se : nullptr;
    const bool lm_preq8_ok = final_q8_ready;
    bool fused_lm_ok = false;
    bool used_draft_lm = false;
    if (use_draft_q4) {
      prepare_draft_lm_input(Rk, Rk.d_h_final, R);
      if (want_logits) {
        if (R > Rk.logits_rows_cap) {
          fail("mistral5: internal error: graph pass rows {} exceeds d_logits capacity {}", R, Rk.logits_rows_cap);
        }
        fused_lm_ok = fitq1::launch_m5_fitq1_q4_draft_lm_logits(
            Rk.draft_lm.d_q4, Rk.draft_lm.d_sblk, Rk.draft_lm.d_ids,
            Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale,
            R, Rk.draft_lm.V_draft, D, Rk.d_logits, Rk.stream);
      } else {
        fused_lm_ok = fitq1::launch_m5_fitq1_q4_draft_lm_argmax(
            Rk.draft_lm.d_q4, Rk.draft_lm.d_sblk, Rk.draft_lm.d_ids,
            Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, R, Rk.draft_lm.V_draft, D,
            Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream,
            mw, ms, blk_se, arg_se);
      }
      used_draft_lm = fused_lm_ok;
    }
    if (!fused_lm_ok && can_use_fused_lm_argmax(R, want_logits)) {
      if (Rk.lm_head.fitq1_kind == 0 && Rk.lm_head.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
        if (lm_preq8_ok) {
          fused_lm_ok = kern::launch_m5_lm_head_q8_0_argmax_preq8(
              Rk.lm_head.ptr, Rk.d_h_final, R, Rk.V_l, Rk.v0, D, cfg.exact_mode, Rk.d_q8_x,
              Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream,
              mw, ms, blk_se, arg_se);
        } else {
          fused_lm_ok = kern::launch_m5_lm_head_q8_0_argmax(
              Rk.lm_head.ptr, Rk.d_h_final, R, Rk.V_l, Rk.v0, D, cfg.exact_mode, Rk.d_q8_x,
              Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream,
              mw, ms, blk_se, arg_se);
        }
      } else if (Rk.lm_head.fitq1_kind == 2 && Rk.lm_head.fitq1_rot_out == 1 && (D & 15) == 0) {
        prepare_fitq1_input(Rk, Rk.lm_head, Rk.d_h_final, R, false);
        const bool lm_a16 = fitq1_mat_uses_a16(Rk.lm_head);
        fused_lm_ok = fitq1::launch_m5_fitq1_plain8_lm_argmax(
            static_cast<const uint8_t*>(Rk.lm_head.ptr), Rk.lm_head.fitq1_s_row,
            Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
            R, Rk.V_l, Rk.v0, D, lm_a16,
            Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream,
            mw, ms, blk_se, arg_se);
      }
    }
    if (!fused_lm_ok) {
      if (R > Rk.logits_rows_cap) {
        fail("mistral5: internal error: graph pass rows {} exceeds d_logits capacity {}", R, Rk.logits_rows_cap);
      }
      run_linear_mat(Rk, Rk.lm_head, Rk.d_h_final, Rk.d_logits, R, Rk.V_l, D, D, Rk.V_l, false, det);
      kern::launch_m5_argmax(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                             Rk.stream, mw, ms, arg_se);
    }
    if (out_used_draft_lm) *out_used_draft_lm = used_draft_lm;
    if (!(used_draft_lm && want_logits)) {
      VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(R) * sizeof(float),
                            cudaMemcpyDeviceToHost, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, Rk.stream));
      if (is_mtp_pass) {
        VX_CK(cudaMemcpyAsync(Rk.h_argmax_se, Rk.d_argmax_se, static_cast<size_t>(R) * sizeof(float),
                              cudaMemcpyDeviceToHost, Rk.stream));
      }
    }
  }

  void run_fast_graph_pass(FastPassKind kind, const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& sids, const std::vector<int32_t>& pids,
                           const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                           const std::vector<int32_t>& ch_lens, int max_kv_len, bool want_logits,
                           std::vector<int32_t>& argmax_out, std::vector<std::vector<float>>* logits_out,
                           int top_k = 0, const LogitShapeRow* shapes = nullptr,
                           std::vector<TopKRow>* topk_out = nullptr,
                           std::vector<float>* conf_out = nullptr,
                           float temp_inv = 0.0f, const int32_t* temp_probe_toks = nullptr,
                           std::vector<double>* temp_prob_out = nullptr,
                           std::vector<double>* temp_max_out = nullptr,
                           std::vector<double>* temp_zsum_out = nullptr) {
    const int R = static_cast<int>(tokens.size());
    const int n_chains = static_cast<int>(ch_slots.size());
    const bool need_sparse = (max_kv_len > idx_topk);

    if (ll8_eager_pending) {
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
      ll8_eager_pending = false;
    }

    bool any_mask = false, any_pen = false;
    if (!want_logits && shapes) prepare_gpu_shapes(shapes, R, 0, any_mask, any_pen);
    const int eff_topk = (!want_logits && top_k > 0 && topk_out != nullptr) ? std::min(top_k, kMaxGpuTopK) : 0;
    const bool use_temp_stats = (!want_logits && eff_topk == 0 && !any_mask && !any_pen &&
                                 temp_inv > 0.0f && temp_probe_toks != nullptr && temp_prob_out != nullptr);
    const bool is_mtp_pass = (kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf);
    const bool use_draft_q4 = is_mtp_pass && draft_lm_enabled && !want_logits && !any_pen && !use_temp_stats;
    const bool need_epilogue = !want_logits && (eff_topk > 0 || any_pen);
    const bool graph_want_logits = want_logits || need_epilogue || use_temp_stats;
    const bool graph_has_mask = (!graph_want_logits && any_mask);

    const GraphKey key{static_cast<int>(kind), R, n_chains, need_sparse ? 1 : 0,
                       graph_want_logits ? 1 : 0, graph_has_mask ? 1 : 0, use_draft_q4 ? 1 : 0};
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
      GraphEntry entry{};
      try {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaStreamSynchronize(Rk.stream));
          VX_CK(cudaStreamBeginCapture(Rk.stream, cudaStreamCaptureModeThreadLocal));
          cudaGraph_t g = nullptr;
          try {
            enqueue_fast_pass_rank(r, kind, R, n_chains, need_sparse, graph_want_logits, graph_has_mask,
                                   use_draft_q4, &entry.used_draft_lm[r]);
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
        for (int r = 0; r < W; ++r) {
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
    gather_embeddings_to_gpus(tokens);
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
    for (int r = 0; r < W; ++r) {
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
      if (graph_has_mask) upload_rank_mask_slice(Rk, R);
    }

    // 2. Launch per-rank CUDA Graphs concurrently across all GPUs!
    const GraphEntry& entry = it->second;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
    }

    // 3. Optional zero-copy GPU penalty + Top-K/argmax epilogue OR full logits D2H
    if (need_epilogue) {
      for (int r = 0; r < W; ++r) {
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
          const bool draft_lm_here = entry.used_draft_lm[r];
          kern::launch_m5_logits_topk(Rk.d_logits, R, draft_lm_here ? Rk.draft_lm.V_draft : Rk.V_l, Rk.v0,
                                      eff_topk, mw, ms, Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream,
                                      draft_lm_here ? Rk.draft_lm.d_ids : nullptr);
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
          float* ep_se = (conf_out != nullptr) ? Rk.d_argmax_se : nullptr;
          kern::launch_m5_argmax(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                 Rk.stream, mw, ms, ep_se);
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(R) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(R) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
          if (ep_se) {
            VX_CK(cudaMemcpyAsync(Rk.h_argmax_se, Rk.d_argmax_se, static_cast<size_t>(R) * sizeof(float),
                                  cudaMemcpyDeviceToHost, Rk.stream));
          }
        }
      }
    } else if (use_temp_stats) {
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        std::memcpy(Rk.h_temp_probe_tok, temp_probe_toks, static_cast<size_t>(R) * sizeof(int32_t));
        VX_CK(cudaMemcpyAsync(Rk.d_temp_probe_tok, Rk.h_temp_probe_tok,
                              static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        kern::launch_m5_temp_verify_stats(Rk.d_logits, R, Rk.V_l, Rk.v0, temp_inv, Rk.d_temp_probe_tok,
                                          Rk.d_temp_max, Rk.d_temp_se, Rk.d_temp_pval, Rk.stream);
        VX_CK(cudaMemcpyAsync(Rk.h_temp_max, Rk.d_temp_max, static_cast<size_t>(R) * sizeof(double),
                              cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_temp_se, Rk.d_temp_se, static_cast<size_t>(R) * sizeof(double),
                              cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_temp_pval, Rk.d_temp_pval, static_cast<size_t>(R) * sizeof(float),
                              cudaMemcpyDeviceToHost, Rk.stream));
      }
    } else if (want_logits && logits_out) {
      logits_out->resize(static_cast<size_t>(R));
      for (int i = 0; i < R; ++i) (*logits_out)[static_cast<size_t>(i)].resize(static_cast<size_t>(V));
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int i = 0; i < R; ++i) {
          float* dst = (*logits_out)[static_cast<size_t>(i)].data() + Rk.v0;
          VX_CK(cudaMemcpyAsync(dst, Rk.d_logits + static_cast<size_t>(i) * Rk.V_l,
                                static_cast<size_t>(Rk.V_l) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
        }
      }
    }

    // 4. Synchronize all ranks & merge global Top-K / argmax (+ optional softmax confidence)
    for (int r = 0; r < W; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    emb_inflight = false;
    st.expert_cells += static_cast<uint64_t>(R) * K_top *
                       static_cast<uint64_t>((kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf) ? 1 : n_moe);

    if (use_temp_stats) {
      temp_prob_out->assign(static_cast<size_t>(R), 0.0);
      if (temp_max_out) temp_max_out->assign(static_cast<size_t>(R), -std::numeric_limits<double>::infinity());
      if (temp_zsum_out) temp_zsum_out->assign(static_cast<size_t>(R), 0.0);
      for (int i = 0; i < R; ++i) {
        double gmax = -1.7976931348623157e+308;
        for (int r = 0; r < W; ++r) {
          const double rm = ranks[static_cast<size_t>(r)].h_temp_max[i];
          if (rm > gmax) gmax = rm;
        }
        double gzsum = 0.0;
        float pval = -std::numeric_limits<float>::infinity();
        const int32_t pt = temp_probe_toks[i];
        for (int r = 0; r < W; ++r) {
          const RankCtx& Rk = ranks[static_cast<size_t>(r)];
          const double rm = Rk.h_temp_max[i];
          const double rse = Rk.h_temp_se[i];
          if (rm > -1e300 && std::isfinite(rse) && rse > 0.0) {
            gzsum += rse * std::exp(rm - gmax);
          }
          if (pt >= Rk.v0 && pt < Rk.v0 + Rk.V_l) {
            pval = Rk.h_temp_pval[i];
          }
        }
        if (temp_max_out) (*temp_max_out)[static_cast<size_t>(i)] = gmax;
        if (temp_zsum_out) (*temp_zsum_out)[static_cast<size_t>(i)] = gzsum;
        if (pt >= 0 && std::isfinite(pval) && gzsum > 0.0 && gmax > -1e300) {
          (*temp_prob_out)[static_cast<size_t>(i)] =
              std::exp(static_cast<double>(pval * temp_inv) - gmax) / gzsum;
        }
      }
    }
    argmax_out.assign(static_cast<size_t>(R), -1);
    if (conf_out) conf_out->assign(static_cast<size_t>(R), 0.0f);
    if (eff_topk > 0) {
      topk_out->resize(static_cast<size_t>(R));
      merge_global_topk_rows(R, eff_topk, eff_topk, 0, *topk_out, argmax_out);
      if (conf_out) {
        for (int i = 0; i < R; ++i) {
          const TopKRow& tk = (*topk_out)[static_cast<size_t>(i)];
          if (!tk.vals.empty() && std::isfinite(tk.vals[0])) {
            double z = 0.0;
            const double v0 = static_cast<double>(tk.vals[0]);
            for (float fv : tk.vals) {
              if (std::isfinite(fv)) z += std::exp(static_cast<double>(fv) - v0);
            }
            (*conf_out)[static_cast<size_t>(i)] =
                (std::isfinite(z) && z >= 1.0) ? static_cast<float>(std::clamp(1.0 / z, 0.0, 1.0)) : 0.0f;
          }
        }
      }
    } else {
      for (int i = 0; i < R; ++i) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = V;
        for (int r = 0; r < W; ++r) {
          const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
          const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
          if (id >= 0 && (best_id >= V || v > best_v || (v == best_v && id < best_id))) {
            best_v = v;
            best_id = id;
          }
        }
        argmax_out[static_cast<size_t>(i)] = (best_id < V) ? best_id : -1;
        if (conf_out && is_mtp_pass) {
          double z_sum = 0.0;
          if (best_id < V && std::isfinite(best_v)) {
            for (int r = 0; r < W; ++r) {
              const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
              const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
              const float se = ranks[static_cast<size_t>(r)].h_argmax_se[i];
              if (id >= 0 && std::isfinite(v) && std::isfinite(se) && se > 0.0f) {
                z_sum += static_cast<double>(se) * std::exp(static_cast<double>(v) - static_cast<double>(best_v));
              }
            }
          }
          (*conf_out)[static_cast<size_t>(i)] =
              (best_id < V && std::isfinite(z_sum) && z_sum >= 1.0)
                  ? static_cast<float>(std::clamp(1.0 / z_sum, 0.0, 1.0))
                  : 0.0f;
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
    bool any_pen = false;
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
      if (rows[static_cast<size_t>(i)].want_logits) {
        any_logits = true;
      } else {
        if (rows[static_cast<size_t>(i)].top_k > 0) max_topk = std::max(max_topk, rows[static_cast<size_t>(i)].top_k);
        if (rows[static_cast<size_t>(i)].shape.has_mask() || rows[static_cast<size_t>(i)].shape.has_penalties()) {
          any_shape = true;
          if (rows[static_cast<size_t>(i)].shape.has_penalties()) any_pen = true;
          shapes[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].shape;
        }
      }
    }
    const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
    const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? shapes.data() : nullptr;

    auto finalize_decode_outputs = [&](std::vector<std::vector<float>>& all_lg) {
      if (any_logits) {
        out.logits.resize(static_cast<size_t>(R));
        if (max_topk > 0) out.topk.resize(static_cast<size_t>(R));
        for (int i = 0; i < R; ++i) {
          const size_t ui = static_cast<size_t>(i);
          if (rows[ui].want_logits) {
            out.logits[ui] = std::move(all_lg[ui]);
          } else if (rows[ui].top_k > 0 || shapes[ui].has_mask() || shapes[ui].has_penalties()) {
            apply_host_shape_and_topk_row(all_lg[ui].data(), V, shapes[ui], rows[ui].top_k,
                                          out.argmax[ui], rows[ui].top_k > 0 ? &out.topk[ui] : nullptr);
          }
        }
      } else if (eff_topk > 0) {
        for (int i = 0; i < R; ++i) {
          const size_t ui = static_cast<size_t>(i);
          const int req_k = std::min(rows[ui].top_k, kMaxGpuTopK);
          if (req_k <= 0) {
            out.topk[ui].vals.clear();
            out.topk[ui].ids.clear();
          } else if (static_cast<int>(out.topk[ui].ids.size()) > req_k) {
            out.topk[ui].ids.resize(static_cast<size_t>(req_k));
            out.topk[ui].vals.resize(static_cast<size_t>(req_k));
          }
        }
      }
    };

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
          for (size_t i = 0; i < wt.size(); ++i) {
            const int sl = ws[i];
            const float* h_prevs[kMaxWorld] = {};
            for (int r = 0; r < W; ++r) {
              h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
            }
            mtp_warmup_kv_pairs({wt[i]}, {sl}, {wp[i]}, h_prevs);
          }
        }
      }
    }

    if (can_use_fast_graph(R, any_logits, eff_topk, !any_logits && any_pen)) {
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
      finalize_decode_outputs(all_lg);
    } else {
      run_trunk_chunk(RunMode::Decode, tokens, sids, pids, sids, offs, lens, -1, 0);

      // Save h_final per slot and advance positions
      for (int r = 0; r < W; ++r) {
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
      for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
      std::vector<std::vector<float>> all_lg;
      run_lm_head(h_ptrs, R, any_logits, out.argmax, any_logits ? &all_lg : nullptr,
                  eff_topk, shapes_ptr, eff_topk > 0 ? &out.topk : nullptr);
      finalize_decode_outputs(all_lg);
    }

    for (int i = 0; i < R; ++i) {
      record_slot_draft_lm_tokens(sids[static_cast<size_t>(i)], &tokens[static_cast<size_t>(i)], 1);
      if (static_cast<size_t>(i) < out.argmax.size() && out.argmax[static_cast<size_t>(i)] >= 0) {
        record_slot_draft_lm_tokens(sids[static_cast<size_t>(i)], &out.argmax[static_cast<size_t>(i)], 1);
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
                            std::vector<float>* conf_out = nullptr) {
    if (!mtp_mf || req_slots.empty()) {
      if (conf_out) conf_out->clear();
      return;
    }
    const int B = static_cast<int>(req_slots.size());
    if (tokens.size() != req_slots.size()) {
      fail("mistral5: mtp_draft_batch token count {} != slot count {}", tokens.size(), req_slots.size());
    }
    if (B > ranks[0].buf_rows) {
      fail("mistral5: mtp_draft_batch B={} exceeds buf_rows={}", B, ranks[0].buf_rows);
    }
    std::vector<int32_t> sids(static_cast<size_t>(B));
    std::vector<int32_t> pids(static_cast<size_t>(B));
    int max_kv_len = 1;
    bool any_pen = false;
    for (int i = 0; i < B; ++i) {
      const int sl = req_slots[static_cast<size_t>(i)];
      if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
        fail("mistral5: mtp_draft_batch invalid or inactive slot {}", sl);
      }
      SlotMeta& sm = slots[static_cast<size_t>(sl)];
      const int mp = use_trunk_h ? (sm.pos - 1) : sm.mtp_draft_pos;
      if (mp < 0 || mp >= cfg.max_context) {
        fail("mistral5: mtp_draft_batch position {} out of range [0, {}) for slot {}", mp, cfg.max_context, sl);
      }
      sm.mtp_draft_pos = mp + 1;
      if (use_trunk_h) sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
      sids[static_cast<size_t>(i)] = sl;
      pids[static_cast<size_t>(i)] = mp;
      max_kv_len = std::max(max_kv_len, mp + 1);
      if (!want_logits && shapes && shapes[i].has_penalties()) any_pen = true;
    }
    const int eff_topk = want_logits ? 0 : std::min(top_k, kMaxGpuTopK);
    if (draft_lm_enabled && !want_logits && !any_pen) {
      sync_draft_lm_for_slots(req_slots);
    }

    if (can_use_fast_graph(B, want_logits, eff_topk, any_pen, /*is_mtp=*/true)) {
      const std::vector<int32_t> empty_v;
      run_fast_graph_pass(use_trunk_h ? FastPassKind::MtpTrunk : FastPassKind::MtpSelf,
                          tokens, sids, pids, empty_v, empty_v, empty_v, max_kv_len,
                          want_logits, argmax_out, want_logits ? logits_out : nullptr,
                          eff_topk, want_logits ? nullptr : shapes,
                          eff_topk > 0 ? topk_out : nullptr, conf_out);
      return;
    }

    begin_ll8_pass();

    gather_embeddings_to_gpus(tokens);

    for (int r = 0; r < W; ++r) {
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

    const bool mtp_ar_can_fuse =
        (W > 1) && (B <= kLl8MaxRows) && (ranks[0].mtp.moe.sc_norm != nullptr) &&
        plan_fused_ar(M5CollectiveOp::MtpAdd2RmsNorm, B).is_fused();
    run_mqa_dsa(B, max_kv_len, false, -1, 0, 1, 0, true, /*skip_ar=*/mtp_ar_can_fuse);

    bool mtp_fused_done = false;
    if (mtp_ar_can_fuse) {
      mtp_fused_done = try_eager_fused_ar_mtp_add2_norm(B);
      if (!mtp_fused_done) {
        allreduce_ar_buf(static_cast<int64_t>(B) * D);
      }
    }
    if (!mtp_fused_done) {
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(B) * D, Rk.stream);
        kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, B, D, Rk.stream);
        if (Rk.mtp.moe.sc_norm) {
          kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, B, D, Rk.stream);
        } else {
          VX_CK(cudaMemcpyAsync(Rk.d_x_sc, Rk.d_x_ffn, static_cast<size_t>(B) * D * sizeof(float),
                                cudaMemcpyDeviceToDevice, Rk.stream));
        }
      }
    }

    run_latent_moe(B, 0, true);

    for (int r = 0; r < W; ++r) {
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

    const float* h_ptrs[kMaxWorld] = {};
    for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
    run_lm_head(h_ptrs, B, want_logits, argmax_out, want_logits ? logits_out : nullptr,
                eff_topk, want_logits ? nullptr : shapes,
                eff_topk > 0 ? topk_out : nullptr, /*is_mtp_draft=*/true, conf_out);
  }

  void mtp_draft_batch(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                       bool use_trunk_h, bool want_logits,
                       std::vector<std::vector<float>>& logits_out,
                       std::vector<int32_t>& argmax_out,
                       std::vector<float>* conf_out = nullptr) {
    mtp_draft_batch_impl(req_slots, tokens, use_trunk_h, want_logits, 0, nullptr,
                         want_logits ? &logits_out : nullptr, nullptr, argmax_out, conf_out);
  }

  void mtp_draft_batch_shaped(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                              bool use_trunk_h, int top_k,
                              const std::vector<LogitShapeRow>& shapes,
                              std::vector<TopKRow>& topk_out,
                              std::vector<int32_t>& argmax_out,
                              std::vector<float>* conf_out = nullptr) {
    const LogitShapeRow* sp = (shapes.size() == req_slots.size()) ? shapes.data() : nullptr;
    mtp_draft_batch_impl(req_slots, tokens, use_trunk_h, false, top_k, sp,
                         nullptr, top_k > 0 ? &topk_out : nullptr, argmax_out, conf_out);
  }

  // ---- Batched Target Verification of Speculative Chains (Without Mutating Live GDP State!) ----
  void verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out) {
    out.clear();
    if (chains.empty()) return;
    if (!mtp_mf) fail("mistral5: verify_chains called without MTP drafter loaded");
    const auto t0 = std::chrono::steady_clock::now();

    const int n_ch = static_cast<int>(chains.size());
    if (n_ch > ranks[0].max_ver_chains) {
      fail("mistral5: verify_chains count {} exceeds max_ver_chains {}", n_ch, ranks[0].max_ver_chains);
    }

    std::vector<int32_t> tokens, sids, pids, ch_slots, ch_offs, ch_lens;
    std::vector<LogitShapeRow> all_shapes;
    std::vector<int32_t> all_probe_toks;
    bool any_logits = false;
    bool any_shape = false;
    bool any_pen = false;
    int max_topk = 0;
    float common_temp_inv = 0.0f;
    bool all_same_temp = (n_ch > 0);
    for (int ci = 0; ci < n_ch; ++ci) {
      const auto& ch = chains[static_cast<size_t>(ci)];
      const int sl = ch.slot;
      const int cl = static_cast<int>(ch.tokens.size());
      if (cl < 1 || cl > kMaxVerifyChain) fail("mistral5: invalid verify chain len {}", cl);
      if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
        fail_request(sl, "mistral5: invalid slot {}", sl);
      }
      if (slots[static_cast<size_t>(sl)].pos + cl > cfg.max_context) {
        fail_request(sl, "mistral5: verify chain exceeds max_context");
      }
      ch_slots.push_back(sl);
      ch_offs.push_back(static_cast<int32_t>(tokens.size()));
      ch_lens.push_back(cl);
      const bool ch_temp_ok = (!ch.want_logits && ch.top_k == 0 && ch.shapes.empty() &&
                               ch.temp_inv > 0.0f && static_cast<int>(ch.temp_probe_toks.size()) == cl);
      if (!ch_temp_ok) {
        all_same_temp = false;
      } else if (ci == 0) {
        common_temp_inv = ch.temp_inv;
      } else if (ch.temp_inv != common_temp_inv) {
        all_same_temp = false;
      }
      for (int t = 0; t < cl; ++t) {
        tokens.push_back(ch.tokens[static_cast<size_t>(t)]);
        sids.push_back(sl);
        pids.push_back(slots[static_cast<size_t>(sl)].pos + t);
        all_probe_toks.push_back(ch_temp_ok ? ch.temp_probe_toks[static_cast<size_t>(t)] : -1);
        if (!ch.want_logits && static_cast<int>(ch.shapes.size()) == cl) {
          const auto& sh = ch.shapes[static_cast<size_t>(t)];
          if (sh.has_mask() || sh.has_penalties()) any_shape = true;
          if (sh.has_penalties()) any_pen = true;
          all_shapes.push_back(sh);
        } else {
          all_shapes.emplace_back();
        }
      }
      if (ch.want_logits) {
        any_logits = true;
      } else if (ch.top_k > 0) {
        max_topk = std::max(max_topk, ch.top_k);
      }
    }

    last_ver_slots = ch_slots;
    last_ver_offs = ch_offs;
    last_ver_lens = ch_lens;

    const int R = static_cast<int>(tokens.size());
    if (R > ranks[0].buf_rows) fail("mistral5: verify_chains rows {} exceeds buf_rows {}", R, ranks[0].buf_rows);
    const bool want_temp_fast = all_same_temp && common_temp_inv > 0.0f && !any_logits && max_topk == 0 && !any_shape &&
                                R <= ranks[0].logits_rows_cap &&
                                can_use_fast_graph(R, true, 0, false);
    if (!want_temp_fast && all_same_temp && common_temp_inv > 0.0f) {
      any_logits = true;  // safe fallback when graph is unavailable
    }
    const int eff_topk = (any_logits || want_temp_fast) ? 0 : std::min(max_topk, kMaxGpuTopK);
    const LogitShapeRow* shapes_ptr = (!any_logits && !want_temp_fast && any_shape) ? all_shapes.data() : nullptr;

    std::vector<int32_t> all_am;
    std::vector<std::vector<float>> all_lg;
    std::vector<TopKRow> all_tk;
    std::vector<double> all_tprob, all_tmax, all_tzsum;
    if (want_temp_fast) {
      int max_kv_len = 1;
      for (int32_t p : pids) max_kv_len = std::max(max_kv_len, p + 1);
      run_fast_graph_pass(FastPassKind::Verify, tokens, sids, pids, ch_slots, ch_offs, ch_lens,
                          max_kv_len, false, all_am, nullptr,
                          0, nullptr, nullptr, nullptr,
                          common_temp_inv, all_probe_toks.data(), &all_tprob, &all_tmax, &all_tzsum);
    } else if (can_use_fast_graph(R, any_logits, eff_topk, !any_logits && any_pen)) {
      int max_kv_len = 1;
      for (int32_t p : pids) max_kv_len = std::max(max_kv_len, p + 1);
      run_fast_graph_pass(FastPassKind::Verify, tokens, sids, pids, ch_slots, ch_offs, ch_lens,
                          max_kv_len, any_logits, all_am, any_logits ? &all_lg : nullptr,
                          eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
    } else {
      run_trunk_chunk(RunMode::Verify, tokens, sids, pids, ch_slots, ch_offs, ch_lens, -1, 0);

      // Save d_h_final -> d_h_final_ver for commit_chains
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
      }

      const float* h_ptrs[kMaxWorld] = {};
      for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
      run_lm_head(h_ptrs, R, any_logits, all_am, any_logits ? &all_lg : nullptr,
                  eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
    }

    out.resize(static_cast<size_t>(n_ch));
    for (int ci = 0; ci < n_ch; ++ci) {
      const auto& ch = chains[static_cast<size_t>(ci)];
      const int off = ch_offs[static_cast<size_t>(ci)];
      const int cl = ch_lens[static_cast<size_t>(ci)];
      out[static_cast<size_t>(ci)].argmax.assign(all_am.begin() + off, all_am.begin() + off + cl);
      if (want_temp_fast) {
        out[static_cast<size_t>(ci)].temp_probe_prob.assign(all_tprob.begin() + off, all_tprob.begin() + off + cl);
        out[static_cast<size_t>(ci)].temp_row_max.assign(all_tmax.begin() + off, all_tmax.begin() + off + cl);
        out[static_cast<size_t>(ci)].temp_row_zsum.assign(all_tzsum.begin() + off, all_tzsum.begin() + off + cl);
      } else if (ch.want_logits || (all_same_temp && common_temp_inv > 0.0f)) {
        out[static_cast<size_t>(ci)].logits.resize(static_cast<size_t>(cl));
        for (int t = 0; t < cl; ++t) {
          out[static_cast<size_t>(ci)].logits[static_cast<size_t>(t)] = std::move(all_lg[static_cast<size_t>(off + t)]);
        }
      } else if (any_logits) {
        const bool need_tk = (ch.top_k > 0);
        if (need_tk) out[static_cast<size_t>(ci)].topk.resize(static_cast<size_t>(cl));
        for (int t = 0; t < cl; ++t) {
          const size_t ri = static_cast<size_t>(off + t);
          if (need_tk || all_shapes[ri].has_mask() || all_shapes[ri].has_penalties()) {
            apply_host_shape_and_topk_row(all_lg[ri].data(), V, all_shapes[ri], ch.top_k,
                                          out[static_cast<size_t>(ci)].argmax[static_cast<size_t>(t)],
                                          need_tk ? &out[static_cast<size_t>(ci)].topk[static_cast<size_t>(t)] : nullptr);
          }
        }
      } else if (eff_topk > 0 && ch.top_k > 0) {
        const int req_k = std::min(ch.top_k, kMaxGpuTopK);
        out[static_cast<size_t>(ci)].topk.resize(static_cast<size_t>(cl));
        for (int t = 0; t < cl; ++t) {
          TopKRow tk = std::move(all_tk[static_cast<size_t>(off + t)]);
          if (static_cast<int>(tk.ids.size()) > req_k) {
            tk.ids.resize(static_cast<size_t>(req_k));
            tk.vals.resize(static_cast<size_t>(req_k));
          }
          out[static_cast<size_t>(ci)].topk[static_cast<size_t>(t)] = std::move(tk);
        }
      }
    }

    st.decode_windows += 1;
    st.mtp_windows += 1;
    st.decode_ms += ms_since(t0);
  }

  void fetch_last_verify_row_logits(int chain_idx, int row_in_chain, std::vector<float>& logits_out) {
    if (chain_idx < 0 || static_cast<size_t>(chain_idx) >= last_ver_offs.size() ||
        row_in_chain < 0 || row_in_chain >= last_ver_lens[static_cast<size_t>(chain_idx)]) {
      fail("mistral5: fetch_last_verify_row_logits out of bounds ({}, {})", chain_idx, row_in_chain);
    }
    const int row = last_ver_offs[static_cast<size_t>(chain_idx)] + row_in_chain;
    logits_out.resize(static_cast<size_t>(V));
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.h_logits_row_pinned, Rk.d_logits + static_cast<size_t>(row) * Rk.V_l,
                            static_cast<size_t>(Rk.V_l) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
    }
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamSynchronize(Rk.stream));
      std::memcpy(logits_out.data() + Rk.v0, Rk.h_logits_row_pinned, static_cast<size_t>(Rk.V_l) * sizeof(float));
    }
  }

  // ---- Exact GDP/Conv/KV/MTP Commit & Rollback ----
  void commit_chains(const std::vector<ChainCommitIn>& commits) {
    if (commits.size() > last_ver_offs.size()) {
      fail("mistral5: commit_chains count {} exceeds verified chains {}", commits.size(), last_ver_offs.size());
    }
    for (size_t ci = 0; ci < commits.size(); ++ci) {
      const auto& cm = commits[ci];
      const int sl = cm.slot;
      const int n_acc = cm.n_accept_total;
      if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
        fail("mistral5: commit_chains invalid or inactive slot {}", sl);
      }
      if (n_acc < 1 || n_acc > kMaxVerifyChain || n_acc > static_cast<int>(cm.tokens.size())) {
        fail("mistral5: commit_chains invalid n_accept_total={} (tokens={})", n_acc, cm.tokens.size());
      }
      const int step_idx = n_acc - 1;  // [0 .. cl-1]
      const int row_off = last_ver_offs[ci];
      SlotMeta& sm = slots[static_cast<size_t>(sl)];
      const int old_pos = sm.pos;
      if (old_pos + n_acc > cfg.max_context) {
        fail("mistral5: commit_chains position {} + {} exceeds max_context {}", old_pos, n_acc, cfg.max_context);
      }

      // 0. If draft step 0 was skipped (e.g. lossless Grammar Jump), backfill MTP KV at old_pos - 1
      //    using the still-intact committed d_slot_h_final BEFORE overwriting it below!
      if (mtp_mf && old_pos > 0 && sm.mtp_kv_pos < old_pos && !cm.tokens.empty()) {
        if (mtp_graphs_enabled) {
          mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupSlot, {cm.tokens[0]}, {sl}, {old_pos - 1});
        } else {
          const float* h_prevs[kMaxWorld] = {};
          for (int r = 0; r < W; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
          }
          mtp_warmup_kv_pairs({cm.tokens[0]}, {sl}, {old_pos - 1}, h_prevs);
        }
      }

      // 1. Replay exact post-accept GDP S & conv state into live slot state (2 launches across all 32 GDP layers!).
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (n_gdp > 0) {
          kern::launch_m5_gdp_commit_replay(Rk.d_gdp_S, Rk.d_gdp_ver_replay, sl, static_cast<int>(ci),
                                            n_acc, kMaxVerifyChain, n_gdp, Rk.H_l, Rk.stream);
          kern::launch_m5_gdp_conv_commit(Rk.d_gdp_conv, Rk.d_gdp_qkv_ver, sl, static_cast<int>(ci),
                                          n_acc, kMaxVerifyChain, n_gdp, Rk.H_l * 704, Rk.stream);
        }
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(sl) * D,
                              Rk.d_h_final_ver + static_cast<size_t>(row_off + step_idx) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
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
          for (int r = 0; r < W; ++r) {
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
    if (draft_lm_enabled && !commits.empty()) {
      for (const auto& cm : commits) {
        const int take = std::min<int>(std::max(0, cm.n_accept_total), static_cast<int>(cm.tokens.size()));
        if (take > 0) record_slot_draft_lm_tokens(cm.slot, cm.tokens.data(), static_cast<size_t>(take));
      }
    }
  }

  // ---- Host-RAM Slot Snapshots / Restore (Supports All 7 KvModes + Scales!) ----
  int64_t snapshot_slot(int slot) {
    if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) return -1;
    const SlotMeta& sm = slots[static_cast<size_t>(slot)];
    HostSnapshot hs;
    hs.pos = sm.pos;
    hs.has_h_final = sm.has_h_final;
    hs.gdp_S.resize(static_cast<size_t>(W));
    hs.gdp_conv.resize(static_cast<size_t>(W));
    hs.draft_dyn.resize(static_cast<size_t>(W));
    const size_t idx_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      if (draft_lm_enabled && static_cast<size_t>(slot) < Rk.draft_lm.slot_dyn.size()) {
        hs.draft_dyn[static_cast<size_t>(r)] = Rk.draft_lm.slot_dyn[static_cast<size_t>(slot)];
      }
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamSynchronize(Rk.stream));
      const size_t sb = static_cast<size_t>(n_gdp) * Rk.H_l * 64 * 128 * sizeof(float);
      const size_t cb = static_cast<size_t>(n_gdp) * 3 * Rk.H_l * 704 * sizeof(float);
      hs.gdp_S[static_cast<size_t>(r)].resize(sb);
      hs.gdp_conv[static_cast<size_t>(r)].resize(cb);
      VX_CK(cudaMemcpy(hs.gdp_S[static_cast<size_t>(r)].data(),
                       Rk.d_gdp_S + static_cast<size_t>(slot) * n_gdp * Rk.H_l * 64 * 128, sb, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hs.gdp_conv[static_cast<size_t>(r)].data(),
                       Rk.d_gdp_conv + static_cast<size_t>(slot) * n_gdp * 3 * Rk.H_l * 704, cb, cudaMemcpyDeviceToHost));
    }
    // KV / Indexer / h_final are identical across ranks -> capture from rank 0
    {
      RankCtx& R0 = ranks[0];
      VX_CK(cudaSetDevice(R0.dev));
      hs.h_final.resize(static_cast<size_t>(D) * sizeof(float));
      VX_CK(cudaMemcpy(hs.h_final.data(), R0.d_slot_h_final + static_cast<size_t>(slot) * D,
                       hs.h_final.size(), cudaMemcpyDeviceToHost));
      if (sm.pos > 0) {
        const size_t row_elems = static_cast<size_t>(sm.pos) * 256ULL;
        const size_t per_l_k = kv_k_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_v = kv_v_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_ks = kv_k_scale_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_vs = kv_v_scale_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_ix = static_cast<size_t>(sm.pos) * 128ULL * idx_eb;
        hs.kv_k.resize(static_cast<size_t>(n_mqa) * per_l_k);
        hs.kv_v.resize(static_cast<size_t>(n_mqa) * per_l_v);
        if (per_l_ks > 0) hs.kv_k_scale.resize(static_cast<size_t>(n_mqa) * per_l_ks);
        if (per_l_vs > 0) hs.kv_v_scale.resize(static_cast<size_t>(n_mqa) * per_l_vs);
        hs.idx_k.resize(static_cast<size_t>(n_mqa) * per_l_ix);
        for (int ql = 0; ql < n_mqa; ++ql) {
          const size_t base_elems = (static_cast<size_t>(slot) * n_mqa + ql) * cfg.max_context * 256ULL;
          const size_t off_k = kv_k_span_bytes(cfg.kv_mode, base_elems);
          const size_t off_v = kv_v_span_bytes(cfg.kv_mode, base_elems);
          const size_t off_ix = (static_cast<size_t>(slot) * n_mqa + ql) * cfg.max_context * 128ULL * idx_eb;
          VX_CK(cudaMemcpy(hs.kv_k.data() + static_cast<size_t>(ql) * per_l_k,
                           static_cast<const uint8_t*>(R0.d_kv_k) + off_k, per_l_k, cudaMemcpyDefault));
          VX_CK(cudaMemcpy(hs.kv_v.data() + static_cast<size_t>(ql) * per_l_v,
                           static_cast<const uint8_t*>(R0.d_kv_v) + off_v, per_l_v, cudaMemcpyDefault));
          if (per_l_ks > 0 && R0.d_kv_k_scale) {
            const size_t off_ks = kv_k_scale_span_bytes(cfg.kv_mode, base_elems);
            VX_CK(cudaMemcpy(hs.kv_k_scale.data() + static_cast<size_t>(ql) * per_l_ks,
                             static_cast<const uint8_t*>(R0.d_kv_k_scale) + off_ks, per_l_ks, cudaMemcpyDefault));
          }
          if (per_l_vs > 0 && R0.d_kv_v_scale) {
            const size_t off_vs = kv_v_scale_span_bytes(cfg.kv_mode, base_elems);
            VX_CK(cudaMemcpy(hs.kv_v_scale.data() + static_cast<size_t>(ql) * per_l_vs,
                             static_cast<const uint8_t*>(R0.d_kv_v_scale) + off_vs, per_l_vs, cudaMemcpyDefault));
          }
          VX_CK(cudaMemcpy(hs.idx_k.data() + static_cast<size_t>(ql) * per_l_ix,
                           static_cast<const uint8_t*>(R0.d_idx_k) + off_ix, per_l_ix, cudaMemcpyDefault));
        }
        if (mtp_mf && sm.pos > 1) {
          const size_t mtp_elems = static_cast<size_t>(sm.pos - 1) * 256ULL;
          const size_t mk = kv_k_span_bytes(mtp_kv_mode, mtp_elems);
          const size_t mv = kv_v_span_bytes(mtp_kv_mode, mtp_elems);
          const size_t mks = kv_k_scale_span_bytes(mtp_kv_mode, mtp_elems);
          const size_t mvs = kv_v_scale_span_bytes(mtp_kv_mode, mtp_elems);
          const size_t mix = static_cast<size_t>(sm.pos - 1) * 128ULL * idx_eb;
          hs.mtp_kv_k.resize(mk);
          hs.mtp_kv_v.resize(mv);
          if (mks > 0) hs.mtp_kv_k_scale.resize(mks);
          if (mvs > 0) hs.mtp_kv_v_scale.resize(mvs);
          hs.mtp_idx_k.resize(mix);
          const size_t mbase = static_cast<size_t>(slot) * cfg.max_context * 256ULL;
          const size_t oix = static_cast<size_t>(slot) * cfg.max_context * 128ULL * idx_eb;
          VX_CK(cudaMemcpy(hs.mtp_kv_k.data(), static_cast<const uint8_t*>(R0.d_mtp_kv_k) + kv_k_span_bytes(mtp_kv_mode, mbase),
                           mk, cudaMemcpyDefault));
          VX_CK(cudaMemcpy(hs.mtp_kv_v.data(), static_cast<const uint8_t*>(R0.d_mtp_kv_v) + kv_v_span_bytes(mtp_kv_mode, mbase),
                           mv, cudaMemcpyDefault));
          if (mks > 0 && R0.d_mtp_kv_k_scale) {
            VX_CK(cudaMemcpy(hs.mtp_kv_k_scale.data(),
                             static_cast<const uint8_t*>(R0.d_mtp_kv_k_scale) + kv_k_scale_span_bytes(mtp_kv_mode, mbase),
                             mks, cudaMemcpyDefault));
          }
          if (mvs > 0 && R0.d_mtp_kv_v_scale) {
            VX_CK(cudaMemcpy(hs.mtp_kv_v_scale.data(),
                             static_cast<const uint8_t*>(R0.d_mtp_kv_v_scale) + kv_v_scale_span_bytes(mtp_kv_mode, mbase),
                             mvs, cudaMemcpyDefault));
          }
          VX_CK(cudaMemcpy(hs.mtp_idx_k.data(), static_cast<const uint8_t*>(R0.d_mtp_idx_k) + oix, mix, cudaMemcpyDefault));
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
    const size_t idx_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_gdp_S + static_cast<size_t>(slot) * n_gdp * Rk.H_l * 64 * 128,
                            hs.gdp_S[static_cast<size_t>(r)].data(), hs.gdp_S[static_cast<size_t>(r)].size(),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_gdp_conv + static_cast<size_t>(slot) * n_gdp * 3 * Rk.H_l * 704,
                            hs.gdp_conv[static_cast<size_t>(r)].data(), hs.gdp_conv[static_cast<size_t>(r)].size(),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                            hs.h_final.data(), hs.h_final.size(), cudaMemcpyHostToDevice, Rk.stream));
      if (hs.pos > 0) {
        const size_t row_elems = static_cast<size_t>(hs.pos) * 256ULL;
        const size_t per_l_k = kv_k_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_v = kv_v_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_ks = kv_k_scale_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_vs = kv_v_scale_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_ix = static_cast<size_t>(hs.pos) * 128ULL * idx_eb;
        for (int ql = 0; ql < n_mqa; ++ql) {
          const size_t base_elems = (static_cast<size_t>(slot) * n_mqa + ql) * cfg.max_context * 256ULL;
          const size_t off_k = kv_k_span_bytes(cfg.kv_mode, base_elems);
          const size_t off_v = kv_v_span_bytes(cfg.kv_mode, base_elems);
          const size_t off_ix = (static_cast<size_t>(slot) * n_mqa + ql) * cfg.max_context * 128ULL * idx_eb;
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_k) + off_k,
                                hs.kv_k.data() + static_cast<size_t>(ql) * per_l_k, per_l_k,
                                cudaMemcpyDefault, Rk.stream));
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_v) + off_v,
                                hs.kv_v.data() + static_cast<size_t>(ql) * per_l_v, per_l_v,
                                cudaMemcpyDefault, Rk.stream));
          if (per_l_ks > 0 && Rk.d_kv_k_scale && !hs.kv_k_scale.empty()) {
            const size_t off_ks = kv_k_scale_span_bytes(cfg.kv_mode, base_elems);
            VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_k_scale) + off_ks,
                                  hs.kv_k_scale.data() + static_cast<size_t>(ql) * per_l_ks, per_l_ks,
                                  cudaMemcpyDefault, Rk.stream));
          }
          if (per_l_vs > 0 && Rk.d_kv_v_scale && !hs.kv_v_scale.empty()) {
            const size_t off_vs = kv_v_scale_span_bytes(cfg.kv_mode, base_elems);
            VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_v_scale) + off_vs,
                                  hs.kv_v_scale.data() + static_cast<size_t>(ql) * per_l_vs, per_l_vs,
                                  cudaMemcpyDefault, Rk.stream));
          }
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_idx_k) + off_ix,
                                hs.idx_k.data() + static_cast<size_t>(ql) * per_l_ix, per_l_ix,
                                cudaMemcpyDefault, Rk.stream));
        }
        if (mtp_mf && !hs.mtp_kv_k.empty()) {
          const size_t mbase = static_cast<size_t>(slot) * cfg.max_context * 256ULL;
          const size_t oix = static_cast<size_t>(slot) * cfg.max_context * 128ULL * idx_eb;
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_k) + kv_k_span_bytes(mtp_kv_mode, mbase),
                                hs.mtp_kv_k.data(), hs.mtp_kv_k.size(), cudaMemcpyDefault, Rk.stream));
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_v) + kv_v_span_bytes(mtp_kv_mode, mbase),
                                hs.mtp_kv_v.data(), hs.mtp_kv_v.size(), cudaMemcpyDefault, Rk.stream));
          if (Rk.d_mtp_kv_k_scale && !hs.mtp_kv_k_scale.empty()) {
            VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_k_scale) + kv_k_scale_span_bytes(mtp_kv_mode, mbase),
                                  hs.mtp_kv_k_scale.data(), hs.mtp_kv_k_scale.size(), cudaMemcpyDefault, Rk.stream));
          }
          if (Rk.d_mtp_kv_v_scale && !hs.mtp_kv_v_scale.empty()) {
            VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_v_scale) + kv_v_scale_span_bytes(mtp_kv_mode, mbase),
                                  hs.mtp_kv_v_scale.data(), hs.mtp_kv_v_scale.size(), cudaMemcpyDefault, Rk.stream));
          }
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_idx_k) + oix, hs.mtp_idx_k.data(), hs.mtp_idx_k.size(),
                                cudaMemcpyDefault, Rk.stream));
        }
      }
    }
    slots[static_cast<size_t>(slot)].pos = hs.pos;
    if (draft_lm_enabled) {
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        auto& dl = Rk.draft_lm;
        if (dl.V_dyn_cap <= 0 || static_cast<size_t>(slot) >= dl.slot_dyn.size()) continue;
        if (static_cast<size_t>(r) < hs.draft_dyn.size()) {
          dl.slot_dyn[static_cast<size_t>(slot)] = hs.draft_dyn[static_cast<size_t>(r)];
          int& cur = dl.slot_dyn[static_cast<size_t>(slot)].cursor;
          if (cur < 0 || cur >= dl.V_dyn_cap) cur = 0;
        } else {
          dl.slot_dyn[static_cast<size_t>(slot)].clear();
        }
        dl.slot_dyn_dirty[static_cast<size_t>(slot)] = 1u;
        if (dl.owner_slot == slot) clear_draft_lm_dyn_tail(Rk);
      }
    }
    slots[static_cast<size_t>(slot)].mtp_kv_pos = std::max(0, hs.pos - 1);
    slots[static_cast<size_t>(slot)].has_h_final = hs.has_h_final;
    return true;
  }

  int run_kcheck() {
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

    auto kl_div = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
      double ma = -1e30, mb = -1e30;
      for (size_t i = 0; i < a.size(); ++i) {
        ma = std::max(ma, static_cast<double>(a[i]));
        mb = std::max(mb, static_cast<double>(b[i]));
      }
      double za = 0.0, zb = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        za += std::exp(static_cast<double>(a[i]) - ma);
        zb += std::exp(static_cast<double>(b[i]) - mb);
      }
      const double lza = std::log(za) + ma;
      const double lzb = std::log(zb) + mb;
      double kl = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        const double lp = static_cast<double>(a[i]) - lza;
        const double lq = static_cast<double>(b[i]) - lzb;
        const double p = std::exp(lp);
        if (p > 1e-12) kl += p * (lp - lq);
      }
      return kl;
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
    const double kl = kl_div(lg_dec, lg_pf);
    std::printf("mistral5 kcheck: 4-tok decode vs prefill: argmax_dec=%d argmax_pf=%d bit_diffs=%zu max_abs_diff=%.4e kl=%.4e\n",
                am_dec, am_pf, bit_diffs_4, max_diff, kl);
    close_slot(s_dec);
    close_slot(s_pf);

    bool ok = (am_dec == am_pf) &&
              (det_mode() ? (bit_diffs_4 == 0) : (max_diff < 1e-2 && kl < 1e-4));

    // 1b. Layer-first super-chunk prefill vs the regular chunked path on the same tokens (VX_M5_KCHECK_LF_TOKS, default
    //     3000). The 512-vs-500 pair measures how much the chunk size alone moves the logits.
    int kLfToks = 3000;
    if (const char* e = std::getenv("VX_M5_KCHECK_LF_TOKS"); e && *e) {
      char* end = nullptr;
      const long v = std::strtol(e, &end, 10);
      if (*end != '\0' || v < 1024 || v > 32768) {
        fail("mistral5: VX_M5_KCHECK_LF_TOKS={}: expected an integer in [1024, 32768]", e);
      }
      kLfToks = static_cast<int>(v);
    }
    if (super_chunk_cap > cfg.prefill_chunk && !det_mode() && !trace_on && cfg.max_context >= kLfToks) {
      const int32_t tok_mod = std::max(2, std::min(V - 1, 32000));
      std::vector<int32_t> lf_toks(static_cast<size_t>(kLfToks));
      lf_toks[0] = 1;
      for (int i = 1; i < kLfToks; ++i) {
        lf_toks[static_cast<size_t>(i)] = 1 + static_cast<int32_t>((static_cast<int64_t>(i) * i * 31 + i * 997 + 13) % tok_mod);
      }
      auto run_steps = [&](int step, std::vector<float>& lg) -> int32_t {
        const int sl = open_slot();
        if (sl < 0) fail("mistral5 kcheck: need a free slot for the layer-first check");
        int32_t am = -1;
        for (int i = 0; i < kLfToks; i += step) {
          const int e = std::min(kLfToks, i + step);
          const bool last = (e == kLfToks);
          prefill(sl, std::vector<int32_t>(lf_toks.begin() + i, lf_toks.begin() + e), last, last ? &lg : nullptr,
                  last ? &am : nullptr, false, nullptr);
        }
        close_slot(sl);
        return am;
      };
      // Steps never exceed prefill_chunk, so runs 2 and 3 stay on the regular path.
      const int step_reg = std::min(512, cfg.prefill_chunk);
      const int step_ref = std::max(1, step_reg - 12);
      std::vector<float> lg_lf, lg_reg, lg_ref;
      const int32_t am_lf = run_steps(kLfToks, lg_lf);
      // Raw float32 logits of the super-chunk run, so runs with different splits can be compared offline.
      if (const char* f = std::getenv("VX_M5_KCHECK_LOGITS"); f && *f) {
        std::ofstream os(f, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(lg_lf.data()), static_cast<std::streamsize>(lg_lf.size() * sizeof(float)));
        os.close();
        if (!os) fail("mistral5: VX_M5_KCHECK_LOGITS={}: write failed", f);
      }
      const int32_t am_reg = run_steps(step_reg, lg_reg);
      const int32_t am_ref = run_steps(step_ref, lg_ref);
      const double kl_lf = kl_div(lg_lf, lg_reg);
      const double kl_ref = kl_div(lg_ref, lg_reg);
      const bool lf_ok = (am_lf == am_reg) && (kl_lf <= std::max(1e-4, 4.0 * kl_ref));
      std::printf("mistral5 kcheck: layer-first vs regular: %s argmax_lf=%d argmax_%d=%d argmax_%d=%d kl=%.4e kl_ref=%.4e n=%d\n",
                  lf_ok ? "ok" : "FAIL", am_lf, step_reg, am_reg, step_ref, am_ref, kl_lf, kl_ref, kLfToks);
      if (!lf_ok) ok = false;
    }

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

Mistral5Engine::Mistral5Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Mistral5Config& cfg)
    : impl_(std::make_unique<Impl>(mf, mb, cfg)) {
  impl_->init();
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
                             bool want_all_logits, std::vector<std::vector<float>>* all_logits_out,
                             const std::function<bool()>& cancel_fn,
                             const std::vector<vision::VisionSpan>* vision_spans) {
  impl_->prefill(slot, tokens, want_last_logits, logits_out, argmax_out, want_all_logits, all_logits_out, cancel_fn,
                 vision_spans);
}

void Mistral5Engine::embed(const std::vector<int32_t>& tokens, std::vector<float>& out) {
  impl_->embed(tokens, out);
}

void Mistral5Engine::decode_batch(const std::vector<StepRowIn>& rows, StepOut& out) {
  impl_->decode_batch(rows, out);
}

bool Mistral5Engine::can_draft(int slot) const {
  if (!impl_->mtp_mf || impl_->info.mtp_depth <= 0) return false;
  if (slot < 0 || slot >= impl_->cfg.max_requests) return false;
  const auto& sm = impl_->slots[static_cast<size_t>(slot)];
  return sm.active && sm.has_h_final && sm.pos > 0;
}

int Mistral5Engine::max_verify_chains() const {
  return impl_->ranks.empty() ? 0 : impl_->ranks[0].max_ver_chains;
}

int Mistral5Engine::max_verify_chain_len() const {
  return kMaxVerifyChain;
}

void Mistral5Engine::mtp_draft_batch(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                                     bool use_trunk_h, bool want_logits,
                                     std::vector<std::vector<float>>& logits_out,
                                     std::vector<int32_t>& argmax_out,
                                     std::vector<float>* conf_out) {
  impl_->mtp_draft_batch(slots, tokens, use_trunk_h, want_logits, logits_out, argmax_out, conf_out);
}

void Mistral5Engine::mtp_draft_batch_shaped(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                                            bool use_trunk_h, int top_k,
                                            const std::vector<LogitShapeRow>& shapes,
                                            std::vector<TopKRow>& topk_out,
                                            std::vector<int32_t>& argmax_out,
                                            std::vector<float>* conf_out) {
  impl_->mtp_draft_batch_shaped(slots, tokens, use_trunk_h, top_k, shapes, topk_out, argmax_out, conf_out);
}

void Mistral5Engine::verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out) {
  impl_->verify_chains(chains, out);
}

void Mistral5Engine::fetch_last_verify_row_logits(int chain_idx, int row_in_chain, std::vector<float>& logits_out) {
  impl_->fetch_last_verify_row_logits(chain_idx, row_in_chain, logits_out);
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

int run_synthetic_kcheck(int dev) {
  int f = kern::run_synthetic_kcheck(dev);
  f += fitq1::run_fitq1_synthetic_kcheck(dev);
  return f;
}

}  // namespace vx::mistral5
